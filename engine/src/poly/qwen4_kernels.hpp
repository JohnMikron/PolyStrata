// src/poly/qwen4_kernels.hpp - CUDA/HIP kernels for Qwen4 (general.architecture == "qwen4exp").
//
// Pure CUDA/HIP C++ (no CUDA-only inline PTX) so CUDA and wave32 HIP build the same sources.
// Every decode kernel reads positions from `at` on the device when given so layers stay CUDA Graph capturable.
#pragma once

#include "poly_tree.hpp"
#include "strata/poly/kernels.hpp"

#include <cstddef>
#include <cstdint>
#if defined(STRATA_GPU_METAL)
#include <string>
#endif

namespace strata::poly {

// ---- 1. Fused Gated Residual (Hyper-Connection, arbitrary n_embd, hc, hc_lr) ----

/// Per-stream RMSNorm over [rows, hc, n_embd] with weights w_norm [hc * n_embd].
/// When xq != nullptr (requires n_embd % 32 == 0), also quantizes xn to Q8_1 blocks in the same launch.
/// When i8m_xq != nullptr (and xq == nullptr, n_embd == 2048), also writes i8m_quantize4-format activations into i8m_xq.
void q4_gr_norm_quant(const float* r, const float* w_norm, float* xn, void* xq,
                      int n_embd, int hc, int rows, float eps, void* stream
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
                      , void* i8m_xq = nullptr, void* xn_f16 = nullptr, int gr_xn_stride = 0
#endif
);

#if defined(STRATA_GPU_SYCL) || defined(STRATA_GPU_METAL)
/// The byte offset of the halves Mmq::quantize() writes in its buffer for rows x cols.
size_t mmq_halves_at(int64_t rows, int64_t cols);
/// q4_gr_norm_quant() without Q8_1, xn also written as Mmq::quantize(xn, ...) of rows x (hc * n_embd) writes it into mq
/// (the same halves), for the prompt's product of xn.  With inv: xn's floats are not written, each row's 1 / rms goes to
/// inv[row * hc + stream] for q4_gr_gate_mean_r().
void q4_gr_norm_half(const float* r, const float* w_norm, float* xn, void* mq, int n_embd, int hc, int rows, float eps,
                     void* stream, float* inv = nullptr);
/// q4_gr_write_norm_quant() the same way.
void q4_gr_write_norm_half(float* r, const float* block_out, const float* prev_inject, const float* w_norm, float* xn,
                           void* mq, int n_embd, int hc, int rows, float eps, void* stream, float* inv = nullptr);
/// q4_gr_gate_mean_quant() with xn made again from r, the norm's inv and w_norm (r * inv * w_norm, gr_norm's products):
/// the same values as from the xn q4_gr_norm_half() would have written.  4 streams.
void q4_gr_gate_mean_r(const float* r, const float* inv, const float* w_norm, const float* gate, float* mixed,
                       void* mixed_xq, int n_embd, int hc, int rows, void* stream);
#endif

/// Residual scatter write in place on r [rows, hc * n_embd]:
///   r[t, c, d] += block_out[t, d] * (2.0f * sigmoid(inject[t, c] / hc)).
void q4_gr_write(float* r, const float* block_out, const float* inject,
                 int n_embd, int hc, int rows, void* stream);

#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
/// Doorbell immediate + deferred merge for Qwen4 Hyper-Connections: adds immediate misses into fo_ (same layer)
/// and scatters deferred previous-layer misses directly into r_ using prev_inj (that layer's saved hc_ffn weights),
/// bypassing current-layer shared gating (sg_) and current-layer gr_inj_ffn_.
void bell_add_q4_defer(const ExpertBell* bell, uint32_t* seq, const float* hy_imm, float* fo,
                       const float* hy_def0, const float* hy_def1, float* r, const float* prev_inj,
                       int n_embd, int hc, int rows, void* stream);
#endif

/// Fused residual write of the previous sub-layer + per-stream RMSNorm of the next sub-layer + optional Q8_1 or i8m quant.
/// Updates r in place, writes xn [rows, hc * n_embd], and (when xq != nullptr) Q8_1 blocks of xn into xq.
void q4_gr_write_norm_quant(float* r, const float* block_out, const float* prev_inject,
                            const float* w_norm, float* xn, void* xq,
                            int n_embd, int hc, int rows, float eps, void* stream
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
                            , void* i8m_xq = nullptr, void* xn_f16 = nullptr, int gr_xn_stride = 0
#endif
);

#if defined(STRATA_USE_HIP) || defined(__HIPCC__)
/// Fused SwiGLU with symmetric clamp writing FP16 directly (eliminates FP32 h_ + f32_to_f16 round-trip on HIP prefill).
void q4_swiglu_clamp_f16(const float* gate, const float* up, void* out_f16, int n, float limit, void* stream);

/// Fused attention output sigmoid gating writing FP16 directly (eliminates in-place att_ + f32_to_f16 round-trip).
void q4_mul_sigmoid_f16(const float* att, const float* qg, void* out_f16,
                        int head_dim, int n_head, int rows, void* stream);

/// HIP prefill Target 4: Deferred attention residual combine + per-stream RMSNorm -> FP16 gr_xn (with padded stride).
/// Reads FP32 or BF16 residual (`res_in`), adds `block_out * 2*sigmoid(prev_inject/hc)` in registers WITHOUT writing the
/// residual back to HBM, and writes ONLY FP16 `xn_f16` with token row stride `gr_xn_stride` (halves; 0 -> hc * n_embd).
void q4_hip_hc_combine_f16_defer(const void* res_in, bool res_in_bf16, int r16_stride,
                                 const float* block_out, const float* prev_inject,
                                 const float* w_norm, void* xn_f16, int gr_xn_stride,
                                 int n_embd, int hc, int rows, float eps, void* stream);

/// HIP prefill Target 4: Fused MoE FP16 weighted combine + gated shared expert + optional deferred prior (attention)
/// residual update + MoE residual update -> FP32 or BF16 residual (`res_out`) + optional next-layer RMSNorm -> FP16 `xn_f16`.
/// When `w_norm != nullptr && xn_f16 != nullptr`, writes next-layer FP16 `xn_f16` with row stride `gr_xn_stride`.
void q4_hip_hc_combine_moe_f16(const void* res_in, bool res_in_bf16, int r16_in_stride,
                               void* res_out, bool res_out_bf16, int r16_out_stride,
                               const float* prior_out, const float* prior_inject,
                               const void* dx_f16, const float* weights,
                               const float* sh_out, const float* sh_gate,
                               const float* moe_inject,
                               const float* w_norm, void* xn_f16, int gr_xn_stride,
                               int n_embd, int n_used, int hc, int rows, float eps, void* stream,
                               const uint16_t* sh_out_npu_tiled = nullptr);

/// Expands BF16 residual (`src16`, token stride `r16_stride` halves) back into contiguous FP32 `dst32` [rows, hc, n_embd].
void q4_hip_expand_res16(const uint16_t* src16, float* dst32,
                         int n_embd, int hc, int rows, int r16_stride, void* stream);
#endif

#if defined(STRATA_POLY_HIP_F16_WMMA)
/// Cross-TU bridge (defined in qwen4.cpp, called from Engine::moe_rows in engine.cpp) for deferred HIP F16 MoE combine
/// and 5C-3 Shared Expert side-stream overlap.
/// Returns true iff Qwen4 has an active deferred shared-expert gate for `n` rows and accepts deferral of `dx_` + `d_w`.
bool q4_hip_try_defer_moe_f16(const void* engine_key, int n, const float* d_w,
                              const uint16_t* sh_out_npu_tiled = nullptr);
/// Flushes any deferred shared-expert sigmoid gate onto `fo` before falling back to unfused moe_sum / hip_moe_sum_f16.
void q4_hip_flush_deferred_sh_gate(const void* engine_key, float* fo, int n_embd, int n, void* stream);
/// Returns and clears any deferred shared-expert sigmoid gate pointer (`sg_`) for `n` rows without launching mul_sigmoid.
const float* q4_hip_take_deferred_sh_gate(const void* engine_key, int n);
/// Claims Qwen4's pre-computed fused `sh_gate_inp` (`sg_`) for 5C-3 Shared Expert side-stream overlap on `side_st_`.
/// Sets `*out_sh_gate = sg_` and arms Target 4 RES16 deferral if eligible; returns false if ineligible or opt-out.
bool q4_hip_claim_async_shexp(const void* engine_key, int n, const float** out_sh_gate);
#endif

/// Splits merged down+inject projection output [rows, hc_lr + hc] into:
///   lo[t, k]     = silu(in[t, k] / hc),   k in [0, hc_lr)
///   inject[t, c] = in[t, hc_lr + c],      c in [0, hc)
/// When lo_xq != nullptr (requires hc_lr % 32 == 0), also quantizes lo to Q8_1 blocks in the same launch.
/// lo_bf16 (optional): lo again in BF16, round to nearest even, for q4_gr_up_mean_tc.
void q4_gr_split_silu_quant(const float* lo_inj, float* lo, void* lo_xq, float* inject,
                            int hc_lr, int hc, int rows, void* stream, uint16_t* lo_bf16 = nullptr);

/// In-place silu(lo / hc) over [rows, hc_lr], with optional fused Q8_1 quantization into lo_xq.
void q4_gr_silu_quant(float* lo, void* lo_xq, int hc_lr, int hc, int rows, void* stream, uint16_t* lo_bf16 = nullptr);

/// Gated stream mean over [rows, hc, n_embd]:
///   mixed[t, d] = (1 / hc) * sum_c xn[t, c, d] * sigmoid(gate[t, c, d]).
/// When mixed_xq != nullptr (requires n_embd % 32 == 0), also quantizes mixed to Q8_1 blocks in the same launch.
void q4_gr_gate_mean_quant(const float* xn, const float* gate, float* mixed, void* mixed_xq,
                           int n_embd, int hc, int rows, void* stream);
/// q4_gr_[write_]norm_quant (block_out set: the write first) that also writes each row's inverse RMS to rs[rows * hc]
/// for q4_gr_up_mean_tc; xn may be nullptr (not written).  xq optional; the same bits.
void q4_gr_norm_rs_quant(float* r, const float* block_out, const float* prev_inject, const float* w_norm,
                         float* rs, float* xn, void* xq, int n_embd, int hc, int rows, float eps, void* stream);
/// The up projection (whole, BF16: wup [hc * n_embd][k]) and the gated stream mean (q4_gr_gate_mean_quant, with xn
/// recomputed from r, rs and w_norm) in one kernel for a prompt batch (sm_80+ CUDA, hc 4): the gate is never written.
/// lo: silu's rows in BF16 (the lo_bf16 of the silu calls above).  False, nothing launched, where it does not apply.
bool q4_gr_up_mean_tc(const uint16_t* lo, const uint16_t* wup, const float* r, const float* rs, const float* w_norm,
                      float* mixed, void* mixed_xq, int n, int n_embd, int hc, int k, void* stream);

// ---- 2. PLE N-gram Engram (blk.1) ----

/// Fused PLE gating and pre-conv normalization over [rows, hc, n_embd]:
///   1) grouped RMSNorm on ple_k (w_norm_key) and hidden r (w_norm_query)
///   2) per-stream dot s = dot(k, q) / sqrt(n_embd), gate = sigmoid(sgn(s) * sqrt(max(|s|, 1e-6)))
///   3) gated[t, c, d] = ple_v[t, d] * gate[t, c]
///   4) conv_in = grouped RMSNorm(gated, w_norm_conv)
void q4_ple_gate_norm(const float* ple_k, const float* ple_v, const float* hidden,
                      const float* w_norm_key, const float* w_norm_query, const float* w_norm_conv,
                      float* gated, float* conv_in, int n_embd, int hc, int rows, float eps, void* stream);

/// Dilated causal depthwise conv1d (kernel=conv_k, dilation=dil, hist=(conv_k-1)*dil) + SiLU + residual add:
///   hidden += gated + silu(conv1d(conv_in, hist, w_conv)),
/// and advances hist [D, hist_len] (oldest-first per channel). Supports window snapshots via snap / stride / snaps.
void q4_ple_conv_res(const float* conv_in, const float* gated, const float* w_conv,
                     float* hist, float* hidden, int channels, int conv_k, int dil, int rows,
                     void* stream, void* snap = nullptr, size_t stride = 0, unsigned snaps = 0,
                     int snap_fmt = 0, uint32_t* snap_ovf = nullptr);

/// Commit row mapping for read-only verify (linear 0..n_keep-1 when path==nullptr, or tree path idx[0..n_keep-1]).
using Q4CommitPath = PolyCommitPath;

/// Per-layer read-only GDN verify descriptor (zero writes to live past/state during verify).
struct Q4GdnRoLayer {
    float* past;      ///< [conv_dim * 3] live conv state
    float* state;     ///< [v_heads * s_dim * s_dim] live GDN state
    float* raw_qkv;   ///< [max_rows, conv_dim] pre-conv raw inputs stashed during RO verify
    float* qkv;       ///< [max_rows, conv_dim] post-conv/L2 QKV stashed during RO verify
    float* alpha;     ///< [max_rows, v_heads] decay stashed during RO verify
    float* beta;      ///< [max_rows, v_heads] share stashed during RO verify
};

/// Read-only PLE dilated causal conv1d + SiLU + residual add: never mutates `hist`; stashes `conv_in` into `ro_in`.
void q4_ple_conv_res_ro(const float* conv_in, const float* gated, const float* w_conv,
                        const float* hist, float* ro_in, float* hidden,
                        int channels, int conv_k, int dil, int rows, void* stream);

/// Commits `n_keep` accepted PLE rows (linear 0..n_keep-1 or `path->idx[0..n_keep-1]`) into `hist`.
void q4_ple_hist_commit(const float* ro_in, float* hist, int channels, int conv_k, int dil,
                        int n_keep, const Q4CommitPath* path, void* stream);

#if defined(STRATA_GPU_METAL)
/// Multi-sequence read-only PLE verify descriptor (up to 64 contiguous sequence runs).
struct Q4PleRoSeqs {
    static constexpr int kMaxSeqs = 64;
    int n = 0;
    int first[kMaxSeqs]{};
    int rows[kMaxSeqs]{};
    float* hist[kMaxSeqs]{};
};

/// One sequence copy-on-commit item for multi-sequence RO-PLE commit.
struct Q4PleCommitItem {
    float* hist;
    const float* ro_in;
    int32_t n_keep;
    int32_t _pad;
};
/// Multi-sequence read-only GDN verify descriptor (up to 64 contiguous sequence runs).
struct Q4GdnRoSeqs {
    static constexpr int kMaxSeqs = 64;
    int n = 0;
    int first[kMaxSeqs]{};
    int rows[kMaxSeqs]{};
    float* past[kMaxSeqs]{};
    float* state[kMaxSeqs]{};
};
/// One (layer, sequence) copy-on-commit item for multi-sequence RO-GDN commit.
struct Q4GdnRoCommitItem {
    float* past;
    float* state;
    const float* raw_qkv;
    const float* qkv;
    const float* alpha;
    const float* beta;
    int32_t n_keep;
    int32_t _pad;
};

/// Multi-sequence read-only PLE dilated causal conv1d + SiLU + residual add: never mutates `segs.hist[i]`;
/// stashes `conv_in` into `ro_in` for copy-on-commit via `q4_ple_hist_commit_seqs`.
void q4_ple_conv_res_ro_seqs(const float* conv_in, const float* gated, const float* w_conv,
                             const Q4PleRoSeqs& segs, float* ro_in, float* hidden,
                             int channels, int conv_k, int dil, int total_rows, void* stream);

/// Single-launch multi-sequence copy-on-commit of PLE conv history across `n_items` sequences.
void q4_ple_hist_commit_seqs(const Q4PleCommitItem* items, int n_items,
                             int channels, int conv_k, int dil, void* stream);

/// Tree-aware multi-sequence read-only PLE verify descriptor (B <= 8 per sequence, up to 64 sequences).
struct Q4PleRoSeqsTree {
    Q4PleRoSeqs base{};
    const PolyTreeSpec* d_trees = nullptr;
    int tree_idx[Q4PleRoSeqs::kMaxSeqs]{};
};

/// Tree-aware multi-sequence read-only PLE dilated causal conv1d + SiLU + residual add.
/// Never mutates `segs.base.hist[i]`; stashes `conv_in` into `ro_in`.
void q4_ple_conv_res_ro_seqs_tree(const float* conv_in, const float* gated, const float* w_conv,
                                  const Q4PleRoSeqsTree& segs, float* ro_in, float* hidden,
                                  int channels, int conv_k, int dil, int total_rows, void* stream);
#endif

#if !defined(STRATA_GPU_SYCL)
/// Per-layer KV pointers for single-launch tree KV compaction in keep().
struct Q4KvCompactLayer {
    void* k_primary;  ///< keys (FP16) / k_codes (Q8_0/Q4_0) / k_nvfp4 (NVFP4)
    void* v_primary;  ///< vals (FP16) / v_codes (Q8_0/Q4_0) / v_nvfp4 (NVFP4)
    void* k_aux;      ///< k_scales (Q8_0/Q4_0)
    void* v_aux;      ///< v_scales (Q8_0/Q4_0)
    void* k_q4;       ///< k_q4 (Q4_0 only)
    void* v_q4;       ///< v_q4 (Q4_0 only)
};

/// Tree-aware read-only PLE dilated causal conv1d + SiLU + residual add (reads ancestor topology from `d_tree`).
void q4_ple_conv_res_ro_tree(const float* conv_in, const float* gated, const float* w_conv,
                             const float* hist, float* ro_in, float* hidden,
                             const PolyTreeSpec* d_tree, int channels, int conv_k, int dil, int rows, void* stream);

/// Builds dense ancestor sel_ids / sel_count for B<=8 tree verify (short/medium context pos + rows <= sel_cap).
void q4_tree_build_dense_sel(const PolyTreeSpec* d_tree, int32_t* sel_ids, int sel_cap, int32_t* sel_count,
                             int64_t pos, int rows, void* stream, const long long* at = nullptr);

#if defined(STRATA_GPU_METAL)
/// Tree16-aware read-only PLE dilated causal conv1d + SiLU + residual add (reads PolyTreeSpec16::ple_anc / anc).
void q4_ple_conv_res_ro_tree16(const float* conv_in, const float* gated, const float* w_conv,
                               const float* hist, float* ro_in, float* hidden,
                               const PolyTreeSpec16* d_tree, int channels, int conv_k, int dil, int rows, void* stream);

/// Builds dense ancestor sel_ids / sel_count for B<=16 solo tree verify (short/medium context pos + rows <= sel_cap).
void q4_tree16_build_dense_sel(const PolyTreeSpec16* d_tree, int32_t* sel_ids, int sel_cap, int32_t* sel_count,
                               int64_t pos, int rows, void* stream, const long long* at = nullptr);

/// Single-seq Tree16 QSA indexer stash & speculative block pooling:
/// copies idx_kraw -> ro_kraw_dst without mutating idx_raw_ring, computes speculative pooled block vectors
/// in spec_pool_dst (when non-null) for nodes completing an idx_block along their ancestor path,
/// and optionally writes per-row logical (pos + depth[u], turn0 + depth[u]) pairs into tree_at_out.
void q4_tree16_idx_stash_pool(const float* idx_kraw, const float* w_k_norm, const float* idx_raw_ring,
                              float* ro_kraw_dst, float* spec_pool_dst, const PolyTreeSpec16* d_tree,
                              long long* tree_at_out, int idx_dim, int idx_block, int n_rot, float theta_scale,
                              int64_t pos, int64_t turn0, int rows, float eps, void* stream,
                              const long long* at = nullptr);

/// Single-seq Tree16 speculative QSA indexer block scoring for blocks >= pos / idx_block.
/// Supports both FP32 (score_is_u16 == false, float* score) and monotonic-U16 (score_is_u16 == true, uint16_t* score)
/// matching encode_qsa_score_u16() bit-for-bit, masking non-ancestor / future speculative blocks.
void q4_tree16_qsa_score_spec(const float* idx_q, const float* spec_pool, void* score,
                              const PolyTreeSpec16* d_tree, int score_stride, int max_blocks,
                              int idx_heads, int idx_dim, int idx_block, int64_t pos, int rows,
                              bool score_is_u16, void* stream, const long long* at = nullptr);

/// Single-seq Tree16 QSA sel_ids remapper: keeps committed positions (< pos) unchanged, remaps speculative
/// positions p in [pos, pos + depth[u]] to pos + anc[u][p - pos], and compacts out any out-of-depth slots.
void q4_tree16_remap_sel_ids(int32_t* sel_ids, int32_t* sel_count, const PolyTreeSpec16* d_tree,
                             int sel_cap, int64_t pos, int rows, void* stream, const long long* at = nullptr);

/// Single-seq Tree16 QSA indexer commit: copies accepted path.idx[0..n_keep-1] rows from ro_kraw_src
/// into idx_raw_ring and updates idx_pool (FP32 or FP16 when pool_f16 == true) for newly completed blocks.
void q4_tree16_idx_commit(const float* ro_kraw_src, const float* w_k_norm, float* idx_raw_ring,
                          void* idx_pool, bool pool_f16, int idx_dim, int idx_block, int n_rot,
                          float theta_scale, float eps, int64_t pos0, int64_t turn0, int n_keep,
                          Q4CommitPath path, void* stream, int32_t pfx_blocks = 0);

/// Host-table variant of q4_gdn_commit_all_layers for bound_ != 0 (commits into the bound sequence's state
/// without mutating seq-0's device table d_gdn_ro_; supports n_keep <= 16 Q4CommitPath).
void q4_gdn_commit_all_layers_host(const Q4GdnRoLayer* h_layers, int n_layers,
                                   int s_dim, int v_heads, int k_heads, int n_keep,
                                   const Q4CommitPath* path, void* stream, bool state_bf16 = false);
#endif

/// Single-launch KV compaction across all attention layers for accepted tree branch `path.idx[0..n_keep-1]`.
/// kv_mode: 0=FP16, 1=Q8_0, 2=NVFP4, 3=Q4_0.
void q4_kv_compact_all_layers(const Q4KvCompactLayer* d_layers, int n_layers, int kv_mode,
                              int n_kv, int head_dim, size_t q8_rs, int64_t pos0, int n_keep,
                              Q4CommitPath path, void* stream
#if defined(STRATA_GPU_METAL)
                              , int64_t pfx_len = 0
#endif
                              );

/// In-place forward row compaction: dst[step] = src[path.idx[step]] for step = 1..n_keep-1 (safe since idx[step] >= step).
void q4_compact_rows_f32(float* buf, size_t row_floats, int n_keep, Q4CommitPath path, void* stream);

#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
/// Pre-capture dynamic SMEM opt-in for QSA v3 verify_attn kernels on Blackwell sm_120+.
void q4_qsa_v3_warmup(int dev);
#endif
#endif

/// Multi-sequence variant of q4_ple_conv_res for Engine::step().
void q4_ple_conv_res_seqs(const float* conv_in, const float* gated, const float* w_conv,
                          const SeqStates& seqs, float* hidden, int channels, int conv_k, int dil, void* stream);

// ---- 3. QSA Indexer & Sparse GQA Attention ----

#if defined(STRATA_GPU_METAL)
/// Immutable read-only prefix plane pointers for 2-segment CoW Q8_0 KV caches (Metal only).
struct Kvq8Pfx {
    const int8_t* codes = nullptr;
    const uint16_t* scales = nullptr;
};

/// Optional immutable read-only prefix segment descriptor for 2-segment CoW Q8_0/NVFP4 KV/indexer kernels (Metal only).
/// Invariant: pfx_len >= 0, and for QSA layers pfx_len % idx_block == 0 with pfx_blocks = pfx_len / idx_block.
/// Logical row `cell < pfx_len` reads from `k`/`v` (Q8_0) or `k_nvfp4`/`v_nvfp4` (NVFP4); `cell >= pfx_len` reads
/// from `sfx` at `cell - pfx_len`.
/// Logical block `b < pfx_blocks` reads from `idx_pool` (`float*` or `uint16_t*`); `b >= pfx_blocks` reads `sfx` at `b - pfx_blocks`.
struct QsaKv2Seg {
    Kvq8Pfx k;
    Kvq8Pfx v;
    const uint8_t* k_nvfp4 = nullptr;
    const uint8_t* v_nvfp4 = nullptr;
    const void* idx_pool = nullptr;
    int32_t pfx_len = 0;
    int32_t pfx_blocks = 0;
};

/// Metal-only 2-segment-safe variant of `store_q8_at`: reads logical row `row = *at + t`;
/// skips writing when `pfx_len > 0 && row < pfx_len`, otherwise writes `sfx` at `(row - pfx_len)` (or `% ring` if `ring > 0`).
void store_q8_at_pfx(const float* x, int8_t* codes, uint16_t* scales, int n, const long long* at,
                     int rows, int ring, int64_t pfx_len, void* stream, size_t rs = 0);
#endif

/// Stores raw indexer keys [rows, idx_dim] into the raw ring idx_raw_ring, and for every position
/// completing a block of idx_block tokens computes:
///   pooled[b] = IMRoPE(RMSNorm(mean(raw[4b..4b+3]), w_k_norm, eps), first_member_pos).
/// When `at` is non-null, reads {pos, turn} from device `at` (CUDA Graph capturable).
/// When `block_axes` is non-null (image prompts), uses block_axes[t*3 + axis] for token t completing a block.
void q4_idx_store_pool(const float* idx_kraw, const float* w_k_norm, float* idx_raw_ring, float* idx_pool,
                       int idx_dim, int idx_block, int n_rot, float theta_scale, int sections,
                       int64_t pos, int64_t turn0, int rows, float eps, void* stream,
                       const long long* at = nullptr, const int32_t* block_axes = nullptr
#if defined(STRATA_GPU_METAL)
                       , int32_t pfx_blocks = 0
#endif
                       );

/// Multi-sequence variant of q4_idx_store_pool for Engine::step().
struct Q4IdxSeqs {
#if defined(STRATA_GPU_METAL)
    static constexpr int kMax = 64;
#else
    static constexpr int kMax = 32;
#endif
    float* raw_ring[kMax] = {};
    float* pool[kMax] = {};
};
void q4_idx_store_pool_seqs(const float* idx_kraw, const float* w_k_norm, const Q4IdxSeqs& seqs,
                            const long long* at, int idx_dim, int idx_block, int n_rot, float theta_scale,
                            int sections, int rows, float eps, void* stream
#if defined(STRATA_GPU_METAL)
                            , const int32_t* pfx_blocks = nullptr
#endif
                            );

/// Computes Metal `score_` workspace size in floats for Qwen4.
/// Metal dense attention uses online softmax (attend_split_floats() == 0) and never reads `score_`, so only
/// QSA/NVFP4 split-K partial buffers (<= 16 rows) and QSA score buffers require space: temporary `scratch_batch_`
/// (`is_batch_scratch == true`, freed at `end_read()`) sizes up to 512 rows capped at 64 MiB (floor 64 rows to
/// preserve 64-row MPP prefill tiles and avoid micro-chunk dispatch overhead), while permanently resident
/// `scratch_few_` (`is_batch_scratch == false`) sizes for decode/RO-burst windows (max(16, window) * max_blocks).
inline size_t q4_metal_score_floats(int max_context, int n_head, int head_dim, int window,
                                    int qsa_sel_cap, int min_idx_block, bool basinkv_on, bool nvfp4_kv,
                                    bool is_batch_scratch) {
    if (basinkv_on || max_context <= 0 || n_head <= 0 || head_dim <= 0) return 0;
    const size_t qsa_chunks = qsa_sel_cap > 0 ? size_t((qsa_sel_cap + 63) / 64) : 0;
    const size_t qsa_part_sf = qsa_chunks > 0 ? size_t(16) * size_t(n_head) * qsa_chunks * size_t(head_dim + 2) : 0;
    const size_t nvfp4_part_sf = nvfp4_kv ? size_t(16) * size_t(n_head) * size_t(32) * size_t(head_dim + 2) : 0;
    const int qsa_blk = min_idx_block > 0 ? min_idx_block : 4;
    const size_t max_blocks = size_t((int64_t(max_context) + int64_t(qsa_blk) - 1) / int64_t(qsa_blk));
    int min_rows = 16;
    if (is_batch_scratch) {
        constexpr size_t kBatchCapFloats = size_t(16) << 20;  // 64 MiB temporary prefill score cap
        const size_t fit = max_blocks > 0 ? (kBatchCapFloats / max_blocks) : size_t(512);
        const int fit_rows = fit < size_t(512) ? int(fit) : 512;
        min_rows = fit_rows > 64 ? fit_rows : 64;
    }
    const int score_rows = window > min_rows ? window : min_rows;
    const size_t qsa_score_min = qsa_sel_cap > 0 ? size_t(score_rows) * max_blocks : 0;
    const size_t best_part = qsa_part_sf > nvfp4_part_sf ? qsa_part_sf : nvfp4_part_sf;
    return qsa_score_min > best_part ? qsa_score_min : best_part;
}

/// Scores complete pooled blocks b in [0, max_blocks) for `rows` queries idx_q [rows, idx_heads, idx_dim]:
///   score[t, b] = (b < (p+1)/idx_block) ? (1/sqrt(idx_dim)) * sum_h relu(dot(idx_q[t, h], idx_pool[b])) : -inf.
void q4_qsa_score(const float* idx_q, const float* idx_pool, float* score, int score_stride,
                  int max_blocks, int idx_heads, int idx_dim, int idx_block,
                  int64_t pos, int rows, void* stream, const long long* at = nullptr
#if defined(STRATA_GPU_METAL)
                  , const QsaKv2Seg* pfx = nullptr, bool uniform_committed = false
#endif
                  );

/// Exact radix top-k selection of top_blocks complete blocks (ascending block index tie-breaking, emitted in
/// ascending order) + incomplete tail positions (p+1)%idx_block -> sel_ids [rows, sel_cap] and sel_count [rows].
/// When (p+1)/idx_block <= top_blocks, emits 0..p directly.
/// When sel_mask != nullptr && mask_words > 0, also emits a compact per-query block bitmask [rows, mask_words]
/// (skipping sel_ids global scatter when sel_ids == nullptr).
void q4_qsa_topk(const float* score, int score_stride, int32_t* sel_ids, int sel_cap, int32_t* sel_count,
                 int top_blocks, int idx_block, int64_t pos, int rows, void* stream,
                 const long long* at = nullptr
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
                 , uint32_t* sel_mask = nullptr, int mask_words = 0
#endif
);

/// Sparse GQA attention over sel_ids [rows, sel_cap] (sel_count [rows] valid cells per token).
/// Supports FP16 caches (keys/vals) or Q8_0 caches (kq8/vq8 with codes != nullptr; also used by Q4_0 via Q8 unpack).
/// Uses split-K chunked decode + merge when rows <= 16 and part_buf fits, else single-pass batched online softmax.
/// `ring` > 0 indexes cache rows modulo `ring` (for resident ring caches when all selected cells lie in VRAM).
void q4_qsa_attend(const float* q, const uint16_t* keys, const uint16_t* vals, Kvq8 kq8, Kvq8 vq8,
                   const int32_t* sel_ids, int sel_cap, const int32_t* sel_count,
                   float* out, float* part_buf, size_t part_floats,
                   int dim, int n_head, int n_kv, int rows, float scale, int ring, void* stream
#if defined(STRATA_GPU_METAL)
                   , const QsaKv2Seg* pfx = nullptr
#endif
                   );
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
/// Split-K sparse GQA decode attention with fused sigmoid output gate (`qg`) and Q8_1 quantization (`q8_out`).
/// Supports FP16 or Q8_0 KV caches when `rows <= 16` and `part_buf` fits; returns false (nothing launched) otherwise.
bool q4_qsa_attend_gated_try(const float* q, const uint16_t* keys, const uint16_t* vals, Kvq8 kq8, Kvq8 vq8,
                             const int32_t* sel_ids, int sel_cap, const int32_t* sel_count,
                             float* out, const float* qg, void* q8_out, float* part_buf, size_t part_floats,
                             int dim, int n_head, int n_kv, int rows, float scale, int ring, void* stream);
#if defined(STRATA_USE_HIP) || defined(__HIPCC__)
/// HIP Wave32 online-softmax tiled dense FP16 GQA decode attention (dim == 256, G == 8) with optional fused gate+Q8_1.
bool q4_hip_dense_attend_gated_try(const float* q, const uint16_t* keys, const uint16_t* vals,
                                   long long pos, const long long* at, int max_cells,
                                   float* out, const float* qg, void* q8_out, float* part_buf, size_t part_floats,
                                   int dim, int n_head, int n_kv, int rows, float scale, void* stream);
#endif

/// Single-launch fused QSA/FP16-KV attention prep:
///   head_norm_rope(Q) + head_norm_rope(K)->FP16 keys + FP16 vals store + optional head_norm_rope(idx_Q).
/// Reads KV row from `(at ? at[0] : pos) + tok` and RoPE turn from `(at ? at[1] : first) + tok`.
void q4_attn_prep_f16(const float* qg, const float* kraw, const float* v,
                      const float* w_q_norm, const float* w_k_norm,
                      float* q_out, uint16_t* keys, uint16_t* vals,
                      const float* idx_qraw, const float* w_idx_q_norm, float* idx_q_out,
                      int dim, int n_head, int n_kv, int idx_heads, int idx_dim,
                      int n_rot, float theta_scale, int64_t pos, int64_t first, int rows,
                      float eps, void* stream, const long long* at = nullptr);
#endif
/// A K/V cache's rows as up to four planes: K codes or values, K scales, V codes or values, V scales.  Plane i of row r
/// is rb[i] bytes at p[i] + r * rb[i]; a plane of 0 bytes is not there (FP16 and NVFP4 keep K and V in planes 0 and 2).
struct KvRows {
    const uint8_t* p[4] = {};
};
/// The bytes of each plane of a row of the rows gathered into (and of the VRAM ring), and q4: > 0 where pinned RAM
/// holds Q4_0 rows of q4 bytes (K in plane 0, V in plane 2) for a Q8_0 ring; a cell read from there is written as the
/// Q8_0 codes and scales dequant_q4_to_q8() makes of it.  q4_mask selects which sides are Q4_0 in host RAM: bit 0 = K,
/// bit 1 = V (0 defaults to both 0x3 for backward compatibility; 0x2 = k8v4 where K is Q8_0 and V is Q4_0).
struct KvRowSize {
    int rb[4] = {};
    int q4 = 0;
    uint8_t q4_mask = 0;
};
/// The cells sel_ids [rows, sel_cap] select (sel_count [rows] each) copied into row `cell` of `dst` (its pointers are
/// written to): from `dev`, a ring of `ring` rows, for cells >= ring_lo, else from `host` (device pointers to pinned
/// RAM).  A cell copies once per `epoch` (stamp [cells] holds the last epoch each cell was copied in).
void q4_qsa_gather(const int32_t* sel_ids, int sel_cap, const int32_t* sel_count, int rows, uint32_t* stamp,
                   uint32_t epoch, long long ring_lo, int ring, KvRows dev, KvRows host, KvRows dst, KvRowSize sz,
                   void* stream);
/// A layer's cache of the cells older than the ring that a token's attend read from pinned RAM: `rows` rows in `buf`
/// (rows as the gather's `dst`), cell_slot [cells] (the slot a cell was given) and slot_cell [rows] (the cell a slot
/// holds, -1 none) agree for a cell it holds.  clock and added are one counter each on the card.  rows 0: none.
struct QsaMissCache {
    KvRows buf;
    int32_t* cell_slot = nullptr;
    int32_t* slot_cell = nullptr;
    uint32_t* clock = nullptr;
    uint32_t* added = nullptr;
    int rows = 0;
};
/// As q4_qsa_gather(), into row t * sel_cap + j of `dst` for each selected cell, no stamps: `slots` [rows, sel_cap]
/// gets those rows, the ids an attend over `dst` reads (rows * sel_cap rows of dst).  With `mc`, a cell older than the
/// ring comes from that cache where it holds it, and the cells read from RAM are added to it (once a call: `stamp`
/// and `epoch`, as q4_qsa_gather()'s).
void q4_qsa_gather_slots(const int32_t* sel_ids, int sel_cap, const int32_t* sel_count, int rows, long long ring_lo,
                         int ring, KvRows dev, KvRows host, KvRows dst, int32_t* slots, KvRowSize sz, void* stream,
                         const QsaMissCache* mc = nullptr, uint32_t* stamp = nullptr, uint32_t epoch = 0);
/// For tests: false makes q4_qsa_attend() take the general batch kernel for eight query heads a KV head too, the
/// code the eight-head instance stands in for, so the two can be compared bit for bit (default true).
void q4_qsa_attend_g8(bool on);
void q4_qsa_score_tiled(bool on);   // the tiled prompt kernel (default) or the warp-per-block one, for tests

#if !defined(STRATA_GPU_SYCL)
/// Native FP16 idx_pool variants (clamps pooled keys to [-65504, 65504] before FP16 store; halves
/// idx_pool VRAM & scoring bandwidth on Metal and opt-in CUDA/HIP STRATA_POLY_IDX_POOL_FP16=1).
void q4_idx_store_pool_f16(const float* idx_kraw, const float* w_k_norm, float* idx_raw_ring, uint16_t* idx_pool_f16,
                           int idx_dim, int idx_block, int n_rot, float theta_scale, int sections,
                           int64_t pos, int64_t turn0, int rows, float eps, void* stream,
                           const long long* at = nullptr, const int32_t* block_axes = nullptr
#if defined(STRATA_GPU_METAL)
                           , int32_t pfx_blocks = 0
#endif
                           );

struct Q4IdxSeqsF16 {
#if defined(STRATA_GPU_METAL)
    static constexpr int kMax = 64;
#else
    static constexpr int kMax = 32;
#endif
    float* raw_ring[kMax] = {};
    uint16_t* pool[kMax] = {};
};
void q4_idx_store_pool_seqs_f16(const float* idx_kraw, const float* w_k_norm, const Q4IdxSeqsF16& seqs,
                                const long long* at, int idx_dim, int idx_block, int n_rot, float theta_scale,
                                int sections, int rows, float eps, void* stream
#if defined(STRATA_GPU_METAL)
                                , const int32_t* pfx_blocks = nullptr
#endif
                                );

void q4_qsa_score_f16(const float* idx_q, const uint16_t* idx_pool_f16, float* score, int score_stride,
                      int max_blocks, int idx_heads, int idx_dim, int idx_block,
                      int64_t pos, int rows, void* stream, const long long* at = nullptr
#if defined(STRATA_GPU_METAL)
                      , const QsaKv2Seg* pfx = nullptr, bool uniform_committed = false
#endif
                      );
#if !defined(STRATA_GPU_METAL)
void q4_qsa_score_f16_tiled(bool on);   // tiled/decode fast paths (default) vs warp-per-block generic, for tests
#endif
#endif

// ---- 4. MTP (blk.40) Input Fusion ----

/// Builds eh_proj input [rows * hc, 2 * n_embd] from token embeddings e [rows, n_embd] and trunk residual
/// h [rows, hc * n_embd]: row (t * hc + c) = [rms_norm(e[t], w_enorm) | rms_norm(h[t, c], w_hnorm[c])].
void q4_mtp_eh_concat(const float* e, const float* h, const float* w_enorm, const float* w_hnorm,
                      float* eh_in, int n_embd, int hc, int rows, float eps, void* stream);

/// Splits a row-major [rows, na + nb] matrix into contiguous [rows, na] (out_a) and [rows, nb] (out_b).
void q4_split_2d(const float* in, float* out_a, float* out_b, int na, int nb, int rows, void* stream);

// ---- 5. Fused GDN Decode (conv4+SiLU+L2+gates, register state update, strided sigmoid output+Q8_1) ----

/// Fused Qwen4 GDN decode path for merged qkv_gate [rows, conv_dim + d_inner] and beta_alpha [rows, 2 * v_heads]:
/// replaces 2x q4_split_2d + conv4_silu + gdn_norm + gdn_gates + gdn_state + gdn_out + Q8_1 quant (8 launches -> 3).
/// When out_xq != nullptr (requires d_inner % 32 == 0), writes Q8_1 blocks of `out` into out_xq for B.wo.
void q4_gdn_decode_fused(const float* qkv_gate, const float* beta_alpha, const float* conv_w,
                         float* past, float* qkv_tmp, float* alpha_tmp, float* beta_tmp,
                         const float* dt, const float* a, float* state, const float* o_norm,
                         float* out, void* out_xq, int s_dim, int v_heads, int k_heads, int rows,
                         float eps, void* stream, void* snap_past = nullptr, void* snap_state = nullptr,
                         size_t stride = 0, unsigned snaps = 0,
                         int snap_fmt = 0, uint32_t* snap_ovf = nullptr
#if defined(STRATA_GPU_METAL)
                         , bool state_bf16 = false
#elif defined(STRATA_USE_HIP) || defined(__HIPCC__)
                         , unsigned* pair_cnt = nullptr
#endif
);

/// Read-only fused GDN verify: 0-ULP identical math to q4_gdn_decode_fused, but never mutates `past` or `state`
/// and writes zero snapshots; stashes raw_qkv, qkv, alpha, beta into per-layer RO buffers for single-launch commit.
void q4_gdn_decode_fused_ro(const float* qkv_gate, const float* beta_alpha, const float* conv_w,
                            const float* past, float* ro_raw_qkv, float* ro_qkv, float* ro_alpha, float* ro_beta,
                            const float* dt, const float* a, const float* state, const float* o_norm,
                            float* out, void* out_xq, int s_dim, int v_heads, int k_heads, int rows,
                            float eps, void* stream
#if defined(STRATA_GPU_METAL)
                            , bool state_bf16 = false
#endif
);

/// Single-launch commit of all GDN layers' `past` and `state` after `n_keep` accepted rows
/// (linear 0..n_keep-1 when `path == nullptr`, or `path->idx[0..n_keep-1]` when `path != nullptr`).
void q4_gdn_commit_all_layers(const Q4GdnRoLayer* d_layers, int n_layers,
                              int s_dim, int v_heads, int k_heads, int n_keep,
                              const Q4CommitPath* path, void* stream
#if defined(STRATA_GPU_METAL)
                              , bool state_bf16 = false
#endif
);

#if !defined(STRATA_GPU_SYCL)
/// Tree-aware read-only fused GDN verify (B<=8 pre-order DFS tree in `d_tree`, 6 KiB static SMEM branch checkpoints).
void q4_gdn_decode_fused_ro_tree(const float* qkv_gate, const float* beta_alpha, const float* conv_w,
                                 const float* past, float* ro_raw_qkv, float* ro_qkv, float* ro_alpha, float* ro_beta,
                                 const float* dt, const float* a, const float* state, const float* o_norm,
                                 float* out, void* out_xq, const PolyTreeSpec* d_tree,
                                 int s_dim, int v_heads, int k_heads, int rows, float eps, void* stream
#if defined(STRATA_GPU_METAL)
                                 , bool state_bf16 = false
#endif
);
#endif

#if defined(STRATA_GPU_METAL)
/// Tree16-aware read-only fused GDN verify (B<=16 pre-order DFS tree in `d_tree`).
void q4_gdn_decode_fused_ro_tree16(const float* qkv_gate, const float* beta_alpha, const float* conv_w,
                                   const float* past, float* ro_raw_qkv, float* ro_qkv, float* ro_alpha, float* ro_beta,
                                   const float* dt, const float* a, const float* state, const float* o_norm,
                                   float* out, void* out_xq, const PolyTreeSpec16* d_tree,
                                   int s_dim, int v_heads, int k_heads, int rows, float eps, void* stream,
                                   bool state_bf16 = false);

/// Opt-in BF16 recurrent state (`S.s` stored as BF16, FP32 compute) variants of Metal GDN prefill/step kernels.
void metal_gdn_step_sigmoid_bf16(float* qkv, float* alpha, float* beta, const float* dt, const float* a,
                                 float* state, const float* z, const float* norm, float* out,
                                 int dim, int heads, int keys, int rows, float eps, void* stream,
                                 void* snap = nullptr, size_t stride = 0, unsigned snaps = 0,
                                 int snap_fmt = 0, uint32_t* snap_ovf = nullptr);
void metal_gdn_step_sigmoid_strided_bf16(float* qkv, float* alpha, float* beta, int ab_stride,
                                         const float* dt, const float* a, float* state,
                                         const float* z, int z_stride, const float* norm,
                                         float* out, void* out_h, int dim, int heads, int keys,
                                         int rows, float eps, void* stream,
                                         void* snap = nullptr, size_t stride = 0, unsigned snaps = 0,
                                         int snap_fmt = 0, uint32_t* snap_ovf = nullptr);
bool metal_gdn_conv4_step_sigmoid_strided_bf16_try(
    const float* proj, int x_stride, float* conv_state, const float* conv_w,
    float* alpha, float* beta, int ab_stride, const float* dt, const float* a,
    float* state, const float* z, int z_stride, const float* norm,
    float* out, void* out_h, int dim, int heads, int keys, int rows, float eps, void* stream);
void metal_gdn_step_seqs_sigmoid_bf16(float* qkv, float* alpha, float* beta, const float* dt, const float* a,
                                      const SeqStates& seqs, const float* z, const float* norm, float* out,
                                      int dim, int heads, int keys, int rows, float eps, void* stream);
#endif

#if !defined(STRATA_GPU_METAL)
/// Multi-sequence variant of q4_gdn_decode_fused for Engine::step() (replaces 2x q4_split_2d + conv4_silu_seqs +
/// gdn_step_seqs_sigmoid + B.wo Q8_1 quant: 8 launches -> 3 launches across all sequences in one pass).
void q4_gdn_decode_fused_seqs(const float* qkv_gate, const float* beta_alpha, const float* conv_w,
                              const SeqStates& seqs_conv, float* qkv_tmp, float* alpha_tmp, float* beta_tmp,
                              const float* dt, const float* a, const SeqStates& seqs_gdn, const float* o_norm,
                              float* out, void* out_xq, int s_dim, int v_heads, int k_heads, int rows,
                              float eps, void* stream);
#endif

#if defined(STRATA_GPU_METAL)
/// Fused shared-expert scalar gate + in-place scale: for each row t in [0, rows), computes
/// s = sigmoid(dot(w_gate, xn[t])) and scales fo[t, :] *= s in one launch.
void q4_shexp_gate_mul(const float* w_gate, const float* xn, float* fo, int n_embd, int rows, void* stream);

/// Fused GR up-projection + sigmoid gate + hc-stream mean + optional Q8_1 quantization on Metal:
/// replaces lin(w_up, gr_lo, gr_gate, rows, q_up) + q4_gr_gate_mean_quant(gr_xn, gr_gate, out, out_xq, ...).
/// Supported for hc == 4, hc_lr == 256, rows in 1..8, n_embd % 32 == 0, w_type in {Q6_K (14), Q8_0 (8), Q4_K (12)}.
/// Returns true if launched, false to fall back to separate lin + q4_gr_gate_mean_quant.
bool q4_gr_up_gate_mean_quant(const void* w_up, int w_type, const void* lo_q8, const float* gr_xn,
                              float* out, void* out_xq, int n_embd, int hc, int hc_lr, int rows, void* stream);
#else
// ---- 6. CUDA/HIP Fused MoE & GR Acceleration Kernels ----

/// Fused SwiGLU clamp + Q8_1 quantization directly into q8 (separate gate [rows, n] and up [rows, n]; n % 32 == 0).
/// Bitwise identical to swiglu_clamp(gate, up, h, rows * n, limit) followed by native_quantize_q8_1(h, q8, rows * n, 1).
void q4_swiglu_clamp_q8_1(const float* gate, const float* up, void* q8, int n, int rows, float limit, void* stream);
#endif

/// Fused GR down(+inject) GEMV + split + SiLU(/hc) + optional Q8_1 quantization of lo (rows in 1..8).
/// CUDA/HIP supports Q8_0 (8), Q6_K (14, hc_dim % 256 == 0), and BF16 (30, hc_dim % 8 == 0).
/// Metal supports Q8_0 (8), Q4_K (12, hc_dim % 256 == 0), and Q6_K (14, hc_dim % 256 == 0), lock- and fence-free.
/// On CUDA/HIP, when lo_xq != nullptr, q8_cnt must point to >= (hc_lr / 32) zero-initialized uint32 counters.
/// On Metal, q8_cnt is unused (lo_xq is quantized via a follow-up fence-free launch when non-null).
/// Returns false (nothing launched) if the weight type or geometry is outside the fused fast path.
bool q4_gr_down_silu_quant(int w_type, const void* w, const void* xn_xq, const float* xn_f32,
                           float* lo, void* lo_xq, float* inject, unsigned* q8_cnt,
                           int hc_dim, int hc_lr, int hc, bool has_inject, int rows, void* stream);

/// Fused GR up GEMV + sigmoid gate + stream mean + optional Q8_1 quantization of mixed (rows in 1..8).
/// Eliminates the [rows, hc * n_embd] gr_gate_ DRAM round-trip and separate gate_mean launch.
/// CUDA/HIP supports Q6_K (14, hc_lr % 256 == 0), Q8_0 (8, hc_lr % 32 == 0), and BF16 (30, hc_lr % 8 == 0);
/// when mixed_xq != nullptr on CUDA/HIP, q8_cnt must point to >= (n_embd / 32) zero-initialized uint32 counters.
/// Metal supports hc == 4, hc_lr == 256, n_embd % 32 == 0, w_type in {Q6_K (14), Q8_0 (8), Q4_K (12)},
/// preferring direct FP32 lo_f32 when non-null (eliminating lo Q8_1 quantization) and falling back to lo_xq;
/// q8_cnt is unused on Metal.
/// Returns false (nothing launched) if the weight type or geometry is outside the fused fast path.
bool q4_gr_up_gate_mean_quant(int w_type, const void* w_up, const void* lo_xq, const float* lo_f32,
                              const float* xn, float* mixed, void* mixed_xq, unsigned* q8_cnt,
                              int n_embd, int hc, int hc_lr, int rows, void* stream);

/// Fused attention output gate (att * sigmoid(qg + head_dim)) + Q8_1 quantization directly into q8 for B.wo.
/// Bitwise identical to mul_sigmoid(att, qg + head_dim, head_dim, rows * n_head, 2 * head_dim, false) followed by
/// native_quantize_q8_1(att, q8, n_head * head_dim, rows).
void q4_mul_sigmoid_q8_1(const float* att, const float* qg, void* q8, int head_dim, int n_head, int rows, void* stream);

/// Optional fused MoE combine inputs absorbed into `q4_gr_fused_read` (Metal, rows == 1, apply == true):
/// computes `fo[i] = sh_fo[i] * sigmoid(sg[0]) + sum_{k=0..n_used-1} moe_w[k] * moe_d[k, i]` on the fly
/// inside `q4_gr_fused_down`, materializing `fo` into `block_out` for `q4_gr_fused_up` behind the existing barrier.
struct Q4GrMoeCombine {
    const float* sh_fo = nullptr;
    const float* sg = nullptr;
    const float* moe_d = nullptr;
    const float* moe_w = nullptr;
    int n_used = 0;
};

#if defined(STRATA_GPU_METAL)
/// Metal-only multi-sequence mutable GDN descriptor (up to 64 sequences; leaves upstream engine/include SeqStates at 32).
struct Q4GdnMutSeqs {
    static constexpr int kMaxSeqs = 64;
    int n = 0;
    int first[kMaxSeqs]{};
    int rows[kMaxSeqs]{};
    float* past[kMaxSeqs]{};
    float* state[kMaxSeqs]{};
    void* snap_past[kMaxSeqs]{};
    void* snap_state[kMaxSeqs]{};
    int snap_fmt = 0;
    uint32_t* snap_ovf = nullptr;
};

/// Multi-sequence fused Qwen4 GDN decode path for Engine::step() (1..32 sequences via SeqStates, s_dim == 128):
/// replaces 2x q4_split_2d + per-sequence conv4_silu/gdn_step_sigmoid + separate Q8_1 quantization (3 launches total).
/// When out_xq != nullptr (requires v_heads * s_dim % 32 == 0), writes Q8_1 blocks of `out` into out_xq for B.wo.
void q4_gdn_decode_fused_seqs(const float* qkv_gate, const float* beta_alpha, const float* conv_w,
                              const SeqStates& conv, float* qkv_tmp, float* alpha_tmp, float* beta_tmp,
                              const float* dt, const float* a_vec, const SeqStates& delta, const float* o_norm,
                              float* out, void* out_xq, int s_dim, int v_heads, int k_heads, int total_rows,
                              float eps, void* stream, size_t stride = 0, bool state_bf16 = false);

/// Multi-sequence fused Qwen4 GDN decode path for up to 64 sequences (Metal-only).
void q4_gdn_decode_fused_seqs_64(const float* qkv_gate, const float* beta_alpha, const float* conv_w,
                                 const Q4GdnMutSeqs& segs, float* qkv_tmp, float* alpha_tmp, float* beta_tmp,
                                 const float* dt, const float* a_vec, const float* o_norm,
                                 float* out, void* out_xq, int s_dim, int v_heads, int k_heads, int total_rows,
                                 float eps, void* stream, size_t stride = 0, bool state_bf16 = false);

/// Multi-sequence read-only fused GDN verify for concurrent batch DFlash2 (`Engine::step_windows()`):
/// 0-ULP identical math to `q4_gdn_decode_fused_ro` across `segs.n` contiguous sequence runs (up to 64 sequences).
/// Never mutates `segs.past[i]` or `segs.state[i]`; stashes raw_qkv, qkv, alpha, beta for copy-on-commit.
void q4_gdn_decode_fused_ro_seqs(const float* qkv_gate, const float* beta_alpha, const float* conv_w,
                                 const Q4GdnRoSeqs& segs, float* ro_raw_qkv, float* ro_qkv,
                                 float* ro_alpha, float* ro_beta, const float* dt, const float* a_vec,
                                 const float* o_norm, float* out, void* out_xq,
                                 int s_dim, int v_heads, int k_heads, int total_rows,
                                 float eps, void* stream, bool state_bf16 = false);

/// Tree-aware multi-sequence read-only GDN verify descriptor (B <= 8 per sequence, up to 64 sequences).
struct Q4GdnRoSeqsTree {
    Q4GdnRoSeqs base{};
    const PolyTreeSpec* d_trees = nullptr;
    int tree_idx[Q4GdnRoSeqs::kMaxSeqs]{};
};

/// Generic Metal tree-aware multi-sequence read-only fused GDN verify (B <= 8 per sequence, up to 64 sequences).
void q4_gdn_decode_fused_ro_seqs_tree(const float* qkv_gate, const float* beta_alpha, const float* conv_w,
                                      const Q4GdnRoSeqsTree& segs, float* ro_raw_qkv, float* ro_qkv,
                                      float* ro_alpha, float* ro_beta, const float* dt, const float* a_vec,
                                      const float* o_norm, float* out, void* out_xq,
                                      int s_dim, int v_heads, int k_heads, int total_rows,
                                      float eps, void* stream, bool state_bf16 = false);

/// Single-launch multi-sequence copy-on-commit of GDN `past` and `state` across `n_items` (layer, seq) items.
/// Items with `n_keep <= 0` are skipped.
void q4_gdn_commit_all_layers_seqs(const Q4GdnRoCommitItem* items, int n_items,
                                   int s_dim, int v_heads, int k_heads, void* stream,
                                   bool state_bf16 = false);

/// Multi-sequence B<=8 mini-tree descriptor (up to 64 contiguous segments, each rows <= 8).
/// `at` is a device pointer to `[total_rows * 2]` int64 pairs where `at[2 * first[si]]` is the dynamic
/// `pos0` and `at[2 * first[si] + 1]` is the dynamic `turn0` of segment `si` (root node 0 is at depth 0).
struct Q4TreeSeqsDesc {
    static constexpr int kMaxSeqs = 64;
    int n_seqs = 0;
    int first[kMaxSeqs]{};
    int rows[kMaxSeqs]{};
    int tree_idx[kMaxSeqs]{};
    const long long* at = nullptr;
    const PolyTreeSpec* d_trees = nullptr;
};

/// Multi-sequence dense ancestor `sel_ids` / `sel_count` builder for B<=8 mini-tree verify.
void q4_tree_build_dense_sel_seqs(const Q4TreeSeqsDesc& desc, int32_t* sel_ids, int sel_cap,
                                  int32_t* sel_count, int total_rows, void* stream);

/// Multi-sequence read-only QSA indexer stash + speculative block pooling for B<=8 mini-tree verify.
/// `idx_raw_rings` holds `desc.n_seqs` pointers (one per segment). `spec_pool_dst` may be nullptr.
void q4_tree_idx_stash_pool_seqs(const float* idx_kraw, const float* w_k_norm, const float* const* idx_raw_rings,
                                 float* ro_kraw_dst, float* spec_pool_dst, const Q4TreeSeqsDesc& desc,
                                 int idx_dim, int idx_block, int n_rot, float theta_scale, int sections,
                                 int total_rows, float eps, void* stream);

/// Multi-sequence speculative block scoring overlay for B<=8 mini-tree verify.
void q4_tree_qsa_score_spec_seqs(const float* idx_q, const float* spec_pool, float* score,
                                 const Q4TreeSeqsDesc& desc, int score_stride, int max_blocks,
                                 int idx_heads, int idx_dim, int idx_block, int total_rows, void* stream);

/// Multi-sequence speculative tail ancestor remap on `sel_ids` for B<=8 mini-tree verify.
void q4_tree_remap_sel_ids_seqs(int32_t* sel_ids, const int32_t* sel_count, const Q4TreeSeqsDesc& desc,
                                int sel_cap, int total_rows, void* stream);

/// Path-aware multi-sequence GDN commit item (`path_packed` byte `step` in 0..7, `n_keep <= 8`).
struct Q4GdnRoCommitPathItem {
    float* past;
    float* state;
    const float* raw_qkv;
    const float* qkv;
    const float* alpha;
    const float* beta;
    uint64_t path_packed;
    int32_t n_keep;
    int32_t _pad;
};
static_assert(sizeof(Q4GdnRoCommitPathItem) == 64, "Q4GdnRoCommitPathItem size mismatch");

/// Single-launch path-aware multi-sequence copy-on-commit of GDN `past` and `state`.
void q4_gdn_commit_all_layers_seqs_path(const Q4GdnRoCommitPathItem* items, int n_items,
                                        int s_dim, int v_heads, int k_heads, void* stream,
                                        bool state_bf16 = false);

/// Path-aware multi-sequence PLE history commit item (`path_packed` byte `step` in 0..7, `n_keep <= 8`).
struct Q4PleCommitPathItem {
    float* hist;
    const float* ro_in;
    uint64_t path_packed;
    int32_t n_keep;
    int32_t _pad;
};
static_assert(sizeof(Q4PleCommitPathItem) == 32, "Q4PleCommitPathItem size mismatch");

/// Single-launch path-aware multi-sequence copy-on-commit of PLE conv history.
void q4_ple_hist_commit_seqs_path(const Q4PleCommitPathItem* items, int n_items,
                                  int channels, int conv_k, int dil, void* stream);

/// Path-aware multi-sequence in-place KV compaction item (`kv_mode`: 0=FP16, 1=Q8_0, 3=Q4_0).
/// Guards 2-segment CoW prefix slabs (`pos0 < pfx_len` skipped; suffix indexed at `pos0 - pfx_len`).
struct Q4KvCompactSeqItem {
    void* k_primary;
    void* v_primary;
    void* k_aux;
    void* v_aux;
    void* k_q4;
    void* v_q4;
    int64_t pos0;
    int64_t pfx_len;
    uint64_t path_packed;
    int32_t n_keep;
    int32_t _pad;
};
static_assert(sizeof(Q4KvCompactSeqItem) == 80, "Q4KvCompactSeqItem size mismatch");

/// Single-launch path-aware multi-sequence KV compaction across `(layer, seq)` items.
void q4_kv_compact_seqs_path(const Q4KvCompactSeqItem* items, int n_items, int kv_mode,
                             int n_kv, int head_dim, size_t q8_rs, void* stream);

/// Path-aware multi-sequence QSA indexer commit item (`n_keep <= 8`, `n_keep <= kIdxRawRing - idx_block`).
/// Guards 2-segment CoW prefix blocks (`b < pfx_blocks` never written; suffix indexed at `b - pfx_blocks`).
struct Q4QsaCommitSeqPathItem {
    const float* kraw_src;
    const float* w_k_norm;
    float* idx_raw_ring;
    void* idx_pool;
    int64_t pos0;
    int64_t turn0;
    uint64_t path_packed;
    int32_t idx_block;
    int32_t pfx_blocks;
    int32_t n_keep;
    int32_t _pad;
};
static_assert(sizeof(Q4QsaCommitSeqPathItem) == 72, "Q4QsaCommitSeqPathItem size mismatch");

/// Single-launch path-aware multi-sequence QSA indexer commit across `(layer, seq)` items (FP32 or FP16 idx_pool).
void q4_qsa_idx_commit_seqs_path(const Q4QsaCommitSeqPathItem* items, int n_items,
                                 int idx_dim, int n_rot, float theta_scale, int sections,
                                 float eps, void* stream, bool pool_f16 = false);

/// Path-aware multi-sequence in-place FP32 row compaction item (supports interior pointers).
struct Q4RowCompactSeqItem {
    float* row_base;
    uint64_t path_packed;
    int32_t n_keep;
    int32_t _pad;
};
static_assert(sizeof(Q4RowCompactSeqItem) == 24, "Q4RowCompactSeqItem size mismatch");

/// Single-launch path-aware multi-sequence in-place FP32 row compaction (`dst[step] = src[path[step]]`).
void q4_compact_rows_seqs_f32(const Q4RowCompactSeqItem* items, int n_items,
                              size_t row_floats, void* stream);

/// Fused shared-expert scalar gate + in-place scale: for each row t in [0, rows), computes
/// s = sigmoid(dot(w_gate, xn[t])) and scales fo[t, :] *= s in one launch.
void q4_shexp_gate_mul(const float* w_gate, const float* xn, float* fo, int n_embd, int rows, void* stream);

/// Legacy Metal overload taking quantized Q8_1 lo directly (forwards to the unified overload above).
bool q4_gr_up_gate_mean_quant(const void* w_up, int w_type, const void* lo_q8, const float* gr_xn,
                              float* out, void* out_xq, int n_embd, int hc, int hc_lr, int rows, void* stream);

/// Returns true iff STRATA_METAL_GR_FUSED=1 is set in the environment (cached once).
bool q4_metal_gr_fused_enabled() noexcept;

/// Returns true iff STRATA_METAL_PARALLEL_WAVES=1 is set (default 0, opt-in).
bool q4_metal_parallel_waves_enabled() noexcept;

/// Returns true iff STRATA_METAL_FUSED_EPILOGUE=1 is set (default 0, opt-in).
bool q4_metal_fused_epilogue_enabled() noexcept;

/// Metal decode optimization toggles (0 = off, 1 = force on):
/// - STRATA_METAL_GR_V2: single-pass FP32 GR norm_stage_f + pipelined down_direct + 4-stream-parallel up_v2 (rows == 1;
///   unset = autotune && m5_decode).
/// - STRATA_METAL_QSA_TOPK_SMALL: register-cached parallel QSA top-K for score_stride <= 4096
///   (unset = autotune && m5_decode).
/// - STRATA_METAL_QSA_MERGE_GATE_Q8: fuse QSA split-attend merge + sigmoid gate + Q8_1 quantization
///   (unset = autotune && (m5_decode || verified Apple9 M4 tier)).
bool q4_metal_gr_v2_enabled() noexcept;
bool q4_metal_qsa_topk_small_enabled() noexcept;
bool q4_metal_qsa_merge_gate_q8_enabled() noexcept;

/// Test overrides (-1 = env default, 0 = force off, 1 = force on).
void set_gr_v2_for_test(int mode) noexcept;
void set_qsa_topk_small_for_test(int mode) noexcept;
void set_qsa_merge_gate_q8_for_test(int mode) noexcept;

/// Workspace sizes (in floats) required for `part_buf` and `ssg_buf` in `q4_gr_fused_read`
/// for up to `max_rows` (<= 8; chunks of up to 4 reuse the same scratch).
struct Q4GrFusedScratch {
    size_t part_floats = 0;
    size_t ssg_floats = 0;
};
Q4GrFusedScratch q4_gr_fused_scratch_size(int n_embd, int hc, int hc_lr, int max_rows = 8) noexcept;

/// Opt-in fully fused 2-kernel Metal Gated Residual read (and optional preceding residual write):
/// eliminates standalone q4_gr_norm_quant / q4_gr_write_norm_quant launches and gr_xn_ / q8_ round-trips.
/// Supports rows in 1..8 (chunked in groups of up to 4), hc == 4, hc_lr == 256, n_embd > 0 && (n_embd % 32) == 0
/// (and (n_embd % 256) == 0 when w_down_type or separate w_inj_type is Q4_K or Q6_K),
/// and weight GGML types Q4_K (12), Q8_0 (8), Q6_K (14), BF16 (30), F16 (1).
/// Returns true if launched, false if the caller should fall back to the stock GR path.
bool q4_gr_fused_read(int w_down_type, const void* w_down,
                      int w_inj_type, const void* w_inj,
                      bool has_inject,
                      int w_up_type, const void* w_up,
                      float* r_io,
                      const float* block_out,
                      const float* prev_inject,
                      const float* w_norm,
                      float* out_mixed,
                      void* out_xq,
                      float* out_inj,
                      float* part_buf,
                      float* ssg_buf,
                      int n_embd, int hc, int hc_lr, int rows, float eps,
                      void* stream,
                      const Q4GrMoeCombine* moe_combine = nullptr);

/// Apple10 Metal 4 fused GR up-projection + sigmoid + hc-stream mean (prefill, rows >= 32, hc == 4, hc_lr == 256,
/// n_embd % 64 == 0): eliminates the [rows, 4 * n_embd] FP32 gr_gate_ DRAM round-trip.
/// Supports all quantized w_up formats (via layer_dq_cache FP16 dequant), F16 (type 1), and BF16 (type 30).
/// Returns true if launched, false to fall back to separate lin(w.up) + q4_gr_gate_mean_r.
bool q4_gr_up_mean_mpp_try(int w_type, const void* w_up, const float* gr_lo,
                           const float* r, const float* gr_inv, const float* w_norm,
                           float* out_mixed, int n_embd, int hc, int hc_lr, int rows, void* stream);

/// Fused Router logits [rows, n_expert] (F32 or BF16 weights) + Shared-Expert scalar gate [rows] (F32 weights)
/// in a single Metal dispatch (eliminating standalone q4_shexp_gate_mul).
void q4_router_plus_shgate(const void* w_gate, bool gate_is_bf16, const float* w_sh_gate,
                           const float* xn, float* rl_out, float* sg_out,
                           int n_embd, int n_expert, int rows, void* stream);

/// Fused QSA split-attend + merge + sigmoid gate + Q8_1 quantization (optional FP32 `out` when non-null).
/// Returns true if launched via either the Union-MPP split path or standard split path; false to fall back unfused.
bool q4_qsa_attend_gated_try(const float* q, const uint16_t* keys, const uint16_t* vals, Kvq8 kq8, Kvq8 vq8,
                             const int32_t* sel_ids, int sel_cap, const int32_t* sel_count,
                             float* out, const float* qg, void* q8, float* part_buf, size_t part_floats,
                             int dim, int n_head, int n_kv, int rows, float scale, int ring, void* stream,
                             const QsaKv2Seg* pfx = nullptr);

/// Fused Metal 4 MPP conv4+SiLU + Q/K L2-norm + FP16 pack + chunked WY GDN prefill scan (dim == 128, rows >= 64).
/// Eliminates standalone conv4_silu_strided (and the FP32 qkv_ DRAM round-trip) when Metal 4 GDN MPP is active.
/// Returns true if launched, false to fall back to separate conv4_silu_strided + gdn_step_sigmoid_strided.
bool gdn_conv4_step_sigmoid_strided_try(
    const float* proj, int x_stride, float* conv_state, const float* conv_w,
    float* alpha, float* beta, int ab_stride, const float* dt, const float* a,
    float* state, const float* z, int z_stride, const float* norm,
    float* out, void* out_h, int dim, int heads, int keys, int rows, float eps, void* stream);

/// Fused QSA split-attend + merge + sigmoid gate + Q8_1 quantization over native NVFP4-G16 KV pools.
/// Returns true if launched via the split path; false to fall back unfused.
bool q4_qsa_attend_nvfp4_gated_try(const float* q, const uint8_t* k_nvfp4, const uint8_t* v_nvfp4,
                                   const int32_t* sel_ids, int sel_cap, const int32_t* sel_count,
                                   float* out, const float* qg, void* q8, float* part_buf, size_t part_floats,
                                   int dim, int n_head, int n_kv, int rows, float scale, int ring, void* stream,
                                   const QsaKv2Seg* pfx = nullptr);

/// Release uncaptured QsaMppStore scratch at end_read() (STRATA_METAL_QSA_TOPK_PART_RELEASE; default ON on
/// verified Apple9 M4 when STRATA_METAL_AUTOTUNE is enabled, default OFF on Apple10 and unmeasured Apple9/older
/// tiers; =0 disables, =1 forces). Never frees buffers that were touched during graph capture.
bool q4_metal_qsa_topk_part_release_enabled() noexcept;
void set_qsa_topk_part_release_for_test(int mode) noexcept;
void metal_qsa_topk_part_release_scratch(void* stream);

/// Opt-in Metal 4 64x64 monotonic-uint16 QSA indexer score + top-K (STRATA_METAL_QSA_SCORE_V3=1, default OFF).
bool q4_metal_qsa_score_v3_enabled() noexcept;
void set_qsa_score_v3_for_test(int mode) noexcept;
bool q4_qsa_score_v3_u16_ready(bool f16_idx);
bool q4_qsa_score_v3_u16(const float* idx_q, const void* idx_pool, bool pool_f16, uint16_t* score_u16,
                         int score_stride, int max_blocks, int idx_heads, int idx_dim, int idx_block,
                         int64_t pos, int rows, void* stream, const long long* at = nullptr,
                         bool uniform_committed = false, void* idx_qh_scratch = nullptr,
                         size_t idx_qh_scratch_bytes = 0);
bool q4_qsa_topk_v3_u16(const uint16_t* score_u16, int score_stride, int32_t* sel_ids, int sel_cap,
                        int32_t* sel_count, int top_blocks, int idx_block, int64_t pos, int rows,
                        void* stream, const long long* at = nullptr, bool per_row_at = false);

namespace metal_detail {
const std::string& qsa_mpp_source();
bool q4_qsa_score_v3_raw(const float* idx_q, const void* idx_pool, bool pool_f16, void* score_out,
                         int score_stride, int max_blocks, int idx_heads, int idx_dim, int idx_block,
                         int64_t pos, int rows, void* stream, const long long* at = nullptr,
                         bool uniform_committed = false, void* idx_qh_scratch = nullptr,
                         size_t idx_qh_scratch_bytes = 0, int force_path = 0);
bool q4_qsa_attend_v3_raw(const float* q, const uint16_t* keys, const uint16_t* vals, Kvq8 kq8, Kvq8 vq8,
                          const int32_t* sel_ids, int sel_cap, const int32_t* sel_count,
                          float* out, float* part_buf, size_t part_floats,
                          int dim, int n_head, int n_kv, int rows, float scale, int ring, void* stream);
bool q4_qsa_attend_v3_nvfp4_raw(const float* q, const uint8_t* k_nvfp4, const uint8_t* v_nvfp4,
                                const int32_t* sel_ids, int sel_cap, const int32_t* sel_count,
                                float* out, float* part_buf, size_t part_floats,
                                int dim, int n_head, int n_kv, int rows, float scale, int ring, void* stream);
void set_qsa_prefill_v3_for_test(int mode) noexcept;
void set_qsa_prefill_v3_fast_for_test(int mode) noexcept;
bool q4_qsa_prefill_v3_enabled() noexcept;
bool q4_qsa_prefill_v3_fast_enabled() noexcept;
bool qsa_score_v4_enabled() noexcept;
void set_qsa_score_v4_for_test(int mode) noexcept;
size_t q4_qsa_mpp_store_bytes() noexcept;
size_t q4_qsa_mpp_k_store_bytes() noexcept;
size_t q4_qsa_topk_part_scratch_bytes() noexcept;
void q4_qsa_mpp_reset_capture_pin_for_test() noexcept;
}  // namespace metal_detail
#else
/// Test override for STRATA_POLY_GR_FAST (opt-in float4 MoE combine + fence-free GR + Q4_K/Q5_K GR):
/// -1 = read STRATA_POLY_GR_FAST env (default OFF), 0 = force OFF, 1 = force ON.
void q4_gr_fast_override(int mode);

/// CUDA sm_80+ Split-K INT8 Tensor Core (m16n8k32) Q8_0 GR down(+inject) + deterministic reduce + SiLU(/hc) +
/// inline Q8_1 quantization (rows in 1..16, eliminates separate q4_gr_quant_lo_pdl launch).
/// `splitk_scratch` must hold at least `8 * (hc_lr + hc) * rows` floats (e.g. `gr_gate_`, which is dead during down).
/// Returns false (nothing launched) if unsupported on this GPU/geometry.
bool q4_gr_down_q8_mma(const void* w, const void* xn_xq,
                       float* lo, void* lo_xq, float* inject, float* splitk_scratch, size_t scratch_floats,
                       int hc_dim, int hc_lr, int hc, bool has_inject, int rows, void* stream);

// ---- 7. Opt-in Looped Qwen4 Cross-Pass Bridge Kernels (v3 & Open-Channel v4 delta_rms_match) ----

/// Prepares HCWorkspaceEntry inputs for [rows, hc, n_embd]:
///   ns[t, c] = rms_norm(s_prev[t, c], w_norm_s[c], eps)
///   na[t, c] = rms_norm(anchor[t, c], w_norm_a[c], eps)
///   cat_in[t, 0..hc*n_embd-1] = ns[t], cat_in[t, hc*n_embd..2*hc*n_embd-1] = na[t]
///   stats[(t*hc+c)*2 + 0] = rms(anchor[t, c])
///   stats[(t*hc+c)*2 + 1] = s_hat_mul_ref_rms ? rms(anchor[t, c]) : rms(anchor[t, c]) / rms(ns[t, c])
void q4_loop_entry_prep(const float* anchor, const float* s_prev,
                        const float* w_norm_s, const float* w_norm_a,
                        float* cat_in, float* stats,
                        int n_embd, int hc, int rows, float eps, bool s_hat_mul_ref_rms, void* stream);

/// Combines HCWorkspaceEntry low-rank projection output `delta` [rows, hc * n_embd] with `anchor` and `ns` (first half
/// of `cat_in`):
///   s_hat = ns * stats[1]
///   delta_eff = delta_rms_match ? delta * (stats[0] / rms(delta)) : delta
///   out = anchor + gs_tanh * (s_hat - anchor) + gm_eff * delta_eff
void q4_loop_entry_combine(const float* anchor, const float* cat_in, const float* delta, const float* stats,
                           const float* gs_tanh, const float* gm_eff, float* out,
                           int n_embd, int hc, int rows, float eps, bool delta_rms_match, void* stream);

/// Applies HCCrossPassMixer low-rank residual bridge in place on `x_io` [rows, hc * n_embd]:
///   delta_eff = delta_rms_match ? delta * (rms(x_io) / rms(delta)) : delta
///   x_io = one_plus_dk_eff * x_io + gamma_eff * delta_eff
void q4_loop_mixer_combine(float* x_io, const float* delta,
                           const float* one_plus_dk_eff, const float* gamma_eff,
                           int n_embd, int hc, int rows, float eps, bool delta_rms_match, void* stream);

/// Applies optional inference-time LoopCD-Hidden extrapolation in place on `s_final` [rows, hc * n_embd]:
///   ext = s_final + omega * (s_final - s_ref)
///   s_final = rms_match(ext, s_final)   (per-stream [n_embd] when per_stream=true, else global [hc*n_embd])
void q4_loop_cd_hidden(float* s_final, const float* s_ref, float omega,
                       int n_embd, int hc, int rows, bool per_stream, float eps, void* stream);
#endif

/// Fused MoE combine + GR tail write + optional DFlash2 HC mean tap (CUDA/HIP and Metal):
///   1) fo_i = fo[t, i] * sigmoid(sg[t]) + sum_k (w[t,k] * down_scale[ids[t,k]]) * d[t,k,i]
///   2) r[t, c, i] = fmaf(fo_i, 2 * sigmoid(inject[t, c] / hc), r[t, c, i])  for c = 0..hc-1
///   3) if tap_out != nullptr: tap_out[t * tap_stride + i] = mean_c r[t, c, i]
/// Bit-for-bit identical to mul_sigmoid + expert_weights + moe_sum + q4_gr_write (+ tap_hc_mean).
void q4_moe_combine_gr_write(float* r, const float* fo, const float* sg, const float* d,
                             const float* w, const float* down_scale, const int32_t* ids,
                             const float* inject, float* tap_out, int64_t tap_stride,
                             int n_embd, int n_used, int hc, int rows, void* stream);

#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
/// Fused MoE combine + GR tail write + next-layer per-stream RMSNorm + optional Q8_1 quantization:
/// eliminates the separate q4_moe_combine_gr_write launch and full r_ DRAM round-trip at every inter-layer boundary
/// during decode (rows <= 16), keeping 0-ULP parity with q4_moe_combine_gr_write + q4_gr_norm_quant.
void q4_moe_combine_gr_write_norm_quant(float* r, const float* fo, const float* sg, const float* d,
                                        const float* w, const float* down_scale, const int32_t* ids,
                                        const float* prev_inject, const float* w_norm,
                                        float* xn, void* xq,
                                        int n_embd, int n_used, int hc, int rows, float eps, void* stream);
#endif

#if !defined(STRATA_GPU_METAL)
// ---- The MTP draft head screened by a 2-bit copy of the output matrix (CUDA, HIP; qwen4.cu) ----

/// Bytes of the 2-bit copy of n_rows rows of 2,048 (640 a row).
size_t q4_head2_bytes(int64_t n_rows);
/// Bytes of the scratch q4_head2_pick() / q4_head2_pick_batch() takes for up to `max_rows` batched queries.
size_t q4_head2_scratch_bytes(int64_t n_rows, int max_rows = 1);
/// The copy of n_rows Q6_K rows of n_in (2,048) values: 2-bit levels, an FP16 scale a 32 values.
void q4_head2_pack(const void* head_q6k, int n_in, int64_t n_rows, void* copy, void* stream);
/// The guess for the head's input x (2,048 floats): every row scored from the copy, the ones within 5 of the best
/// (64 at most) from the Q6_K rows, the best of those into *out with its softmax probability, the other rows at
/// their copy's scores.  *out may be mapped host memory.
void q4_head2_pick(const void* copy, const void* head_q6k, const float* x, int64_t n_rows, void* scratch,
                   Likeliest* out, void* stream);
/// Batched variant: reads the 2-bit table ONCE across `n_batch` (1..8) input vectors x[n_batch, 2048].
void q4_head2_pick_batch(const void* copy, const void* head_q6k, const float* x, int64_t n_rows, int n_batch,
                         void* scratch, Likeliest* out, void* stream);
#endif

// ---- 8. Native Unrotated NVFP4-G16 KV Cache Kernels (--kv nvfp4, SM80+ CUDA & Metal; qwen4.cu / metal qwen4.cpp) ----

/// Quantize `rows` K and V vectors [rows, n_kv, head_dim] into native NVFP4-G16 KV pools starting at row `pos`
/// (or wrapped modulo `ring` when `ring > 0`). Per-head stride is head_dim/2 + head_dim/16 bytes (144 B at HD=256).
/// On Metal, `prefix_len > 0` activates 2-segment CoW suffix addressing: rows `< prefix_len` are skipped and
/// rows `>= prefix_len` are written to `row - prefix_len` (or `(row - prefix_len) % ring`).
void q4_kv_store_nvfp4(const float* k, const float* v, uint8_t* k_nvfp4, uint8_t* v_nvfp4,
                       int n_kv, int head_dim, int64_t pos, int rows, void* stream, int ring = 0
#if defined(STRATA_GPU_METAL)
                       , int64_t prefix_len = 0
#endif
                       );

/// CUDA Graph / multi-batch variant of q4_kv_store_nvfp4 reading the starting row from device `*at`.
void q4_kv_store_nvfp4_at(const float* k, const float* v, uint8_t* k_nvfp4, uint8_t* v_nvfp4,
                          int n_kv, int head_dim, const long long* at, int rows, int ring, void* stream
#if defined(STRATA_GPU_METAL)
                          , int64_t prefix_len = 0
#endif
                          );

/// Sparse QSA GQA attention directly over native NVFP4-G16 K/V pools.
/// Uses split-K fused decode when rows <= 16 and part_buf fits, FP16 MMA/Tensor Core prompt attention
/// (exact E2M1 x UE4M3 -> FP16) when rows > 16 and dim == 256, and fused SIMT batch fallback otherwise.
void q4_qsa_attend_nvfp4(const float* q, const uint8_t* k_nvfp4, const uint8_t* v_nvfp4,
                         const int32_t* sel_ids, int sel_cap, const int32_t* sel_count,
                         float* out, float* part_buf, size_t part_floats,
                         int dim, int n_head, int n_kv, int rows, float scale, int ring, void* stream
#if defined(STRATA_GPU_METAL)
                         , const QsaKv2Seg* pfx = nullptr
#endif
                         );

/// For tests: false forces q4_qsa_attend_nvfp4() (and on Metal, q4_attend_nvfp4()) to take the fused SIMT batch
/// kernel instead of the FP16 MMA/Tensor Core prompt kernel so the two can be compared against each other and FP64
/// (default true).
void q4_qsa_attend_nvfp4_tc(bool on);

/// Dense causal (or `whole`) GQA attention directly over native NVFP4-G16 K/V pools.
/// Supports CUDA Graph capture (`at != nullptr` with `room`), ring wrap (`ring > 0`), and streaming piece merge
/// (`ml_out != nullptr`, writing natural-log {max, sum} pairs compatible with merge_attn_piece()).
void q4_attend_nvfp4(const float* q, const uint8_t* k_nvfp4, const uint8_t* v_nvfp4,
                     int64_t pos, int rows, float* out, float* part_buf, size_t part_floats,
                     int dim, int n_head, int n_kv, float scale, void* stream,
                     bool whole = false, const long long* at = nullptr, int room = 0,
                     int ring = 0, float* ml_out = nullptr
#if defined(STRATA_GPU_METAL)
                     , const QsaKv2Seg* pfx = nullptr
#endif
                     );

#if !defined(STRATA_GPU_METAL)
// ---- 9. Opt-in Batched FP16 KV Append (STRATA_POLY_BATCH_KV_F16=1, ported from upstream 744b5d74b) ----

/// True when STRATA_POLY_BATCH_KV_F16=1 is set (default OFF).
bool q4_batch_kv_f16_enabled();

/// Batched 2D-grid FP16 K+V append for `rows` contiguous tokens in one launch.
/// Bitwise identical to `store_f16` / `store_f16_at` for both K and V (using `__float2half`).
/// - When `at != nullptr`, reads base position from device `*at` (CUDA Graph capturable); else uses `pos`.
/// - When `ring > 0`, VRAM destination row is `(base_pos + t) % ring`; caller ensures `rows <= ring`.
/// - When `h_keys != nullptr` and `h_vals != nullptr` (CUDA UVA pinned host pools), writes linear row `base_pos + t`
///   to host pools in the same launch.
void q4_kv_append_f16_steps(uint16_t* keys, uint16_t* vals, const float* k, const float* v,
                            int kv_stride, int64_t pos, int rows, int ring, void* stream,
                            const long long* at = nullptr,
                            uint16_t* h_keys = nullptr, uint16_t* h_vals = nullptr);

/// Multi-sequence FP16 K+V append table for Qwen4::attn_rows (--batch step).
struct Q4KvF16Seqs {
    static constexpr int kMax = 32;
    uint16_t* keys[kMax] = {};
    uint16_t* vals[kMax] = {};
};

/// Batched 2D-grid FP16 K+V append across `rows` (<= 32) multi-sequence rows in one launch.
/// Row `t` reads its destination row index from `at[2 * t]` (Engine::at_ layout `{pos, turn}`)
/// and writes K/V to `seqs.keys[t]` / `seqs.vals[t]` at row `at[2 * t]`.
void q4_kv_append_f16_seqs(const float* k, const float* v, const Q4KvF16Seqs& seqs,
                           const long long* at, int kv_stride, int rows, void* stream);

// ---- 10. MTP Leviathan Top-16 Logits Sampler & MEGA_GRAPH Verify->Draft Chaining ----

/// Scratch bytes required for `q4_mtp_logits_topk16_sample` (64 blocks * 16 pairs * 8 B = 8 KiB).
size_t q4_mtp_logits_topk16_scratch_bytes();

/// Exact GPU top-16 extraction + Philox4x32 ("MTPQ") softmax draw from full `logits[n_vocab]` (optionally remapped
/// through `idx_map[n_vocab]`). Writes sampled token & probability into `*out` and exact top-16 proposal into
/// `out_q_ids[16]` / `out_q_p[16]`. Output pointers may be mapped pinned host memory.
void q4_mtp_logits_topk16_sample(const float* logits, const int32_t* idx_map, int64_t n_vocab,
                                 float draw_temp, uint64_t seed, uint64_t counter,
                                 void* scratch, Likeliest* out, int32_t* out_q_ids, float* out_q_p,
                                 void* stream);

/// Candidate token IDs submitted to `Engine::window()` for GPU-side greedy verify->draft metadata update.
struct Q4MegaTokens {
    int32_t tok[8] = {};
};

/// 1-block GPU kernel run on the verify stream right after `likeliest_rows` computes `w_pick[0..t-1]`.
/// Computes greedy acceptance count `right`, next anchor token `w_pick[right].token`, and `next_s = pos0 + right + 1`,
/// writing DFlash2's 32-int `df2_d_meta` directly on GPU so `DFlash2Drafter::draft_launch_mega` runs with 0 host sync.
void q4_mega_accept_df2(const Likeliest* w_pick, Q4MegaTokens cand, int t, int64_t pos0,
                        int32_t epoch, int32_t mask_id, int block_size,
                        int32_t* df2_d_meta, void* stream);
#endif

#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
// ---- 9. Opt-in CUDA SM80+ QSA v3 Warp-Specialized TC Attention & TC verify_attn (STRATA_QSA_V3=1; qwen4_qsa_tc.cu) ----

/// Returns true when STRATA_QSA_V3 is enabled (default OFF).
bool q4_qsa_v3_enabled();

/// Test override for STRATA_QSA_V3: -1 = read env, 0 = force off, 1 = on (verify_attn + prompt warp), 2 = attn_chunk_v2.
void q4_qsa_v3_override(int mode);

/// Opt-in v3 sparse QSA attention over FP16, Kvq8, or unrotated NVFP4-G16 pools with optional fused sigmoid gate
/// (`qg != nullptr`) and fused Q8_1 quantization (`q8_out != nullptr`). Returns true if launched, false to fall back.
bool q4_qsa_attend_v3(const float* q, const uint16_t* keys, const uint16_t* vals, Kvq8 kq8, Kvq8 vq8,
                      const uint8_t* k_nvfp4, const uint8_t* v_nvfp4,
                      const int32_t* sel_ids, int sel_cap, const int32_t* sel_count,
                      float* out, float* part_buf, size_t part_floats,
                      int dim, int n_head, int n_kv, int rows, float scale, int ring, void* stream,
                      const float* qg = nullptr, void* q8_out = nullptr, int kv_len_hint = 0);

/// Opt-in v3 warp-specialized TC dense causal prompt attention directly over unrotated NVFP4-G16 K/V pools
/// (replaces fattn_nvfp4's FP16 scratch materialization when STRATA_QSA_V3=1, with optional fused gate + Q8_1).
bool q4_fattn_nvfp4_v3(const float* q, const uint8_t* k_nvfp4, const uint8_t* v_nvfp4, int64_t pos, int n,
                       float* out, int dim, int n_head, int n_kv, float scale, void* stream,
                       const float* qg = nullptr, void* q8_out = nullptr);

// ---- 10. Opt-in CUDA SM80+ NInfer-Style Fused Chunk-16 GDN Prompt Recurrence (STRATA_POLY_GDN_PROMPT=1) ----

/// Returns true when STRATA_POLY_GDN_PROMPT is enabled (default OFF).
bool q4_gdn_prompt_enabled();

/// Test override for STRATA_POLY_GDN_PROMPT: -1 = read env, 0 = force off, 1 = force on.
void q4_gdn_prompt_override(int mode);

/// Scratch workspace bytes required by q4_gdn_prompt_fused() for `rows` tokens and `v_heads` value heads.
size_t q4_gdn_prompt_work_bytes(int rows, int v_heads);

/// Fused chunk-16 GDN prompt recurrence (4-tap conv1d+SiLU + L2 norm + BF16/TF32 MMA chunk recurrence +
/// conv hist update + gated output RMSNorm). Reads strided qkv/z/alpha/beta directly (skipping split_2d)
/// and updates PolyStrata's state[v_heads, s_dim, s_dim] in place. Returns true if launched, false to fall back.
bool q4_gdn_prompt_fused(const float* qkv_in, int qkv_stride, const float* z_in, int z_stride,
                         const float* alpha_in, const float* beta_in, int ab_stride,
                         const float* conv_w, float* hist, const float* dt, const float* ssm_a,
                         float* state, const float* o_norm, float* out,
                         float* gate_tmp, float* beta_tmp, void* work, size_t work_bytes,
                         int s_dim, int v_heads, int k_heads, int rows, float eps,
                         bool sigmoid_gate, void* stream);

// ---- 11. Opt-in CUDA SM80+ QSA Select V2 (TC Scoring, Partitioned Prompt Top-K, Cluster/Reg Decode Top-K) ----

/// Returns true when STRATA_QSA_SELECT_V2 is enabled (default OFF).
bool q4_qsa_select_v2_enabled();

/// Test override for STRATA_QSA_SELECT_V2: -1 = read env, 0 = off, 1 = BF16 TC + cluster/reg,
/// 2 = 3xTF32 TC + cluster/reg, 3 = BF16 TC + force non-cluster reg/wide decode top-k.
void q4_qsa_select_v2_override(int mode);

/// Opt-in QSA block scorer: register-resident decode (rows <= 8) or BF16 / 3xTF32 TC prompt scorer (rows > 8).
/// Returns true if launched, false to fall back to stock q4_qsa_score.
bool q4_qsa_score_v2(const float* idx_q, const float* idx_pool, float* score, int score_stride,
                     int max_blocks, int idx_heads, int idx_dim, int idx_block,
                     int64_t pos, int rows, void* stream, const long long* at = nullptr);

/// Opt-in QSA top-k selector: partitioned 4096-block prompt top-k (rows > 16), sm_90+ 8-CTA cluster decode top-k,
/// and sm_89 1024-thread per-warp histogram register/wide decode top-k. Returns true if launched, false to fall back.
bool q4_qsa_topk_v2(const float* score, int score_stride, int32_t* sel_ids, int sel_cap, int32_t* sel_count,
                    int top_blocks, int idx_block, int64_t pos, int rows, void* stream,
                    const long long* at = nullptr);
/// Pre-allocate per-device partitioned prompt top-k scratch at model load (#573) to avoid hot-path cudaMalloc/cudaFree.
void q4_qsa_select_prealloc(int dev, int max_context, int idx_block, int max_rows);
#elif defined(STRATA_USE_HIP) || defined(__HIPCC__)
// ---- 9. AMD RDNA3 / RDNA3.5 / RDNA4 (gfx11/gfx12) Wave32 WMMA QSA & GDN Prompt Kernels ----

/// True when gfx11/gfx12 WMMA QSA kernels are active (default ON on gfx11/gfx12, opt-out STRATA_QSA_HIP_WMMA=0).
bool q4_qsa_hip_wmma_enabled();
void q4_qsa_hip_wmma_override(int mode);

/// 3-way BF16 split WMMA QSA block scorer (idx_dim=128, idx_heads=4|8, rows>=16).
bool q4_qsa_score_hip(const float* idx_q, const float* idx_pool, float* score, int score_stride,
                      int max_blocks, int idx_heads, int idx_dim, int idx_block,
                      int64_t pos, int rows, void* stream, const long long* at = nullptr);

/// FP16 WMMA sparse GQA prompt attention (dim=256, G=8, rows>16) over FP16 or Q8_0 (g32) KV caches.
bool q4_qsa_attend_hip(const float* q, const uint16_t* keys, const uint16_t* vals, Kvq8 kq8, Kvq8 vq8,
                       const int32_t* sel_ids, int sel_cap, const int32_t* sel_count,
                       float* out, int dim, int n_head, int n_kv, int rows, float scale, int ring, void* stream);

/// 4-query x 8-head packed FP16 WMMA sparse QSA attention (idx_block=4..32, dim=256, G=8, FP16 or Q8_0 KV)
/// with optional fused output gate (att *= sigmoid(qg_gate)), compact block bitmask (`sel_mask`), and direct
/// padded FP16 output (`out_f16`, row stride `out_f16_stride`).
bool q4_qsa_attend_packed_hip(const float* q, const uint16_t* keys, const uint16_t* vals, Kvq8 kq8, Kvq8 vq8,
                              const int32_t* sel_ids, int sel_cap, const int32_t* sel_count,
                              float* out, int dim, int n_head, int n_kv, int rows, float scale, int idx_block,
                              const float* qg_gate, void* stream,
                              const uint32_t* sel_mask = nullptr, int mask_words = 0, int64_t pos = 0,
                              void* out_f16 = nullptr, int out_f16_stride = 0,
                              const uint16_t* qg_npu_tiled = nullptr, int qg_npu_row_off = 0);

/// 4-query x 8-head packed FP16 WMMA dense causal prompt attention (dim=256, G=8, FP16 or Q8_0 KV)
/// with optional fused output gate (att *= sigmoid(qg_gate)) and direct padded FP16 output (`out_f16`);
/// replaces rocBLAS attend_batch on gfx11.
bool q4_dense_attend_hip(const float* q, const uint16_t* keys, const uint16_t* vals, Kvq8 kq8, Kvq8 vq8,
                         int64_t pos, int rows, float* out, int dim, int n_head, int n_kv, float scale,
                         const float* qg_gate, void* stream,
                         void* out_f16 = nullptr, int out_f16_stride = 0,
                         const uint16_t* qg_npu_tiled = nullptr, int qg_npu_row_off = 0);

/// True when gfx11/gfx12 WMMA chunk-16 GDN prompt recurrence is active (default ON, opt-out STRATA_POLY_GDN_PROMPT=0).
bool q4_gdn_prompt_enabled();
void q4_gdn_prompt_override(int mode);
size_t q4_gdn_prompt_work_bytes(int rows, int v_heads);

/// Fused chunk-16 WMMA GDN prompt recurrence on gfx11/gfx12 (reuses dead qkv_ as scratch, 0 extra VRAM).
bool q4_gdn_prompt_fused(const float* qkv_in, int qkv_stride, const float* z_in, int z_stride,
                         const float* alpha_in, const float* beta_in, int ab_stride,
                         const float* conv_w, float* hist, const float* dt, const float* ssm_a,
                         float* state, const float* o_norm, float* out,
                         float* gate_tmp, float* beta_tmp, void* work, size_t work_bytes,
                         int s_dim, int v_heads, int k_heads, int rows, float eps,
                         bool sigmoid_gate, void* stream);

/// Direct clamped FP16 output variant of q4_gdn_prompt_fused() on gfx11/gfx12: writes [rows, out_stride_h]
/// FP16 directly into `out_f16` (for hip_f16_wmma_dense(B.wo)), eliminating f32_to_f16_vec4_kernel and
/// halving GDN output DRAM writes. `out_stride_h == 0` uses contiguous `v_heads * s_dim` (must be multiple of 4).
bool q4_gdn_prompt_fused_f16(const float* qkv_in, int qkv_stride, const float* z_in, int z_stride,
                             const float* alpha_in, const float* beta_in, int ab_stride,
                             const float* conv_w, float* hist, const float* dt, const float* ssm_a,
                             float* state, const float* o_norm, void* out_f16, int out_stride_h,
                             int s_dim, int v_heads, int k_heads, int rows, float eps,
                             bool sigmoid_gate, void* stream, const uint16_t* z_npu_tiled = nullptr,
                             int z_npu_row_off = 0);
#endif

#if !defined(STRATA_GPU_METAL)
// ---- 12. Multi-Segment Single-Launch Concurrent Batch Windows (STRATA_POLY_MULTI_SEG_ATTN, Basalt 9dab096b/de2a5a0b) ----

enum QsaSegKvMode : int {
    kQsaSegFp16  = 0,
    kQsaSegQ8_0  = 1,
    kQsaSegNvfp4 = 2,
    kQsaSegQ4_0  = 3,
    kQsaSegK8V4  = 4,
};

/// Per-sequence device descriptor for one attention layer's KV & QSA indexer pools.
/// Pre-allocated once at load (`Qwen4::on_loaded()`) so CUDA Graph capture requires zero per-step malloc/H2D.
struct alignas(16) QsaSegSlot {
    void*   k_primary   = nullptr;   ///< fp16: keys (uint16_t*); q8_0: k_codes (int8_t*); nvfp4: k_nvfp4; q4_0: k_q4
    void*   v_primary   = nullptr;   ///< fp16: vals (uint16_t*); q8_0: v_codes (int8_t*); nvfp4: v_nvfp4; q4_0: v_q4
    void*   k_aux       = nullptr;   ///< q8_0 / q4_0: k_scales (uint16_t*); else nullptr
    void*   v_aux       = nullptr;   ///< q8_0 / q4_0: v_scales (uint16_t*); else nullptr
    int8_t* k_q8_shadow = nullptr;   ///< q4_0 only: unpacked k_codes (int8_t*) kept coherent with k_q4
    int8_t* v_q8_shadow = nullptr;   ///< q4_0 only: unpacked v_codes (int8_t*) kept coherent with v_q4
    float*  idx_pool    = nullptr;   ///< QSA pooled indexer keys [max_blocks, idx_dim] (nullptr if !idx)
    float*  idx_raw_ring = nullptr;  ///< QSA raw key ring [kIdxRawRing, idx_dim] (nullptr if !idx)
};

static constexpr int kQsaSegMaxRows = 64;

/// By-value query-row -> sequence-slot mapping for multi-segment batch kernels (CUDA Graph safe).
struct QsaSegRowMap {
    uint8_t slot[kQsaSegMaxRows] = {};
};

/// Multi-sequence descriptor for fused GDN decode across concurrent batch slots (1 or 2 rows per seq + optional snap).
struct Q4GdnSegs {
    static constexpr int kMax = 32;
    int    n_segs = 0;
    int    first[kMax] = {};
    int    rows[kMax] = {};
    float* past[kMax] = {};
    float* state[kMax] = {};
    float* snap_past[kMax] = {};
    float* snap_state[kMax] = {};
};

/// Returns true when STRATA_POLY_MULTI_SEG_ATTN is active (default ON on CUDA SM80+, =0 rolls back to per-slot loop).
bool q4_multi_seg_attn_enabled();

/// Test override for STRATA_POLY_MULTI_SEG_ATTN: -1 = read env, 0 = force off, 1 = force on.
void q4_multi_seg_attn_override(int mode);

/// Pre-initializes dynamic SMEM attributes (> 32 KiB for Blackwell sm_120) BEFORE CUDA Graph capture.
void q4_seg_attn_warmup(int dev);

/// Single-launch multi-sequence QSA indexer raw ring write & block-mean pool across up to kQsaSegMaxRows rows.
void q4_idx_store_pool_seg(const float* idx_kraw, const float* w_k_norm, const QsaSegSlot* d_slots,
                           QsaSegRowMap row_map, const long long* at, int idx_dim, int idx_block, int n_rot,
                           float theta_scale, int sections, int rows, float eps, void* stream);

/// Single-launch multi-sequence K+V scatter store covering ALL 4 KV formats (fp16, q8_0, nvfp4, q4_0+q8_shadow)
/// across up to kQsaSegMaxRows rows, reading each row's destination position from `at[2 * r]`.
void q4_kv_store_seg(const float* k, const float* v, const QsaSegSlot* d_slots, QsaSegRowMap row_map,
                     const long long* at, int kv_mode, int n_kv, int head_dim, size_t q8_rs, int rows,
                     void* stream);

/// Single-launch multi-sequence fused FP16 attention prep across `rows` heterogeneous slots:
///   head_norm_rope_rows(Q) + head_norm_rope_rows(K)->FP16 slot keys + FP16 slot vals store + optional idx_Q RoPE.
/// Reads per-row KV position from `at[2 * tok]` and RoPE turn from `at[2 * tok + 1]`.
void q4_attn_prep_f16_seg(const float* qg, const float* kraw, const float* v,
                          const float* w_q_norm, const float* w_k_norm,
                          float* q_out, const QsaSegSlot* d_slots, QsaSegRowMap row_map,
                          const long long* at,
                          const float* idx_qraw, const float* w_idx_q_norm, float* idx_q_out,
                          int dim, int n_head, int n_kv, int idx_heads, int idx_dim,
                          int n_rot, float theta_scale, int rows, float eps, void* stream);

/// Single-launch multi-sequence QSA indexer block scoring across `rows` heterogeneous slots.
/// Rows with `(at[2*r] + 1) / idx_block <= top_blocks` skip scoring cleanly (dense short rows in mixed batches).
void q4_qsa_score_seg(const float* idx_q, const QsaSegSlot* d_slots, QsaSegRowMap row_map,
                      const long long* at, float* score, int score_stride, int max_blocks,
                      int top_blocks, int idx_heads, int idx_dim, int idx_block, int rows, void* stream);

/// Single-launch multi-sequence QSA radix top-K selection across `rows` heterogeneous slots reading `at[2 * qi]`.
/// Short rows (`nv <= top_blocks`) emit `0..pos` directly; long rows emit exact ascending top-K blocks + tail.
void q4_qsa_topk_seg(const float* score, int score_stride, int32_t* sel_ids, int sel_cap, int32_t* sel_count,
                     int top_blocks, int idx_block, const long long* at, int rows, void* stream);

/// Single-launch multi-segment concurrent batch attention over `QsaSegSlot` for ALL 4 KV formats
/// (fp16, q8_0, nvfp4, q4_0), supporting both dense causal (`sparse == false`) and sparse QSA (`sparse == true`),
/// with optional fused sigmoid gate (`qg != nullptr`) and fused Q8_1 quantization (`q8_out != nullptr`).
/// Returns true if launched, false to fall back to per-slot loop.
bool q4_seg_attend(const float* q, const QsaSegSlot* d_slots, QsaSegRowMap row_map,
                   const long long* at, const int32_t* sel_ids, int sel_cap, const int32_t* sel_count,
                   float* out, float* part_buf, size_t part_floats,
                   int kv_mode, bool sparse, int max_kv_cells, int dim, int n_head, int n_kv,
                   size_t q8_rs, int rows, float scale, void* stream,
                   const float* qg = nullptr, void* q8_out = nullptr);

/// Generic (arbitrary head_dim / pre-SM80 / HIP) single-launch multi-segment attention fallback.
bool q4_seg_attend_generic(const float* q, const QsaSegSlot* d_slots, QsaSegRowMap row_map,
                           const long long* at, const int32_t* sel_ids, int sel_cap, const int32_t* sel_count,
                           float* out, int kv_mode, bool sparse, int dim, int n_head, int n_kv,
                           size_t q8_rs, int rows, float scale, void* stream,
                           const float* qg = nullptr, void* q8_out = nullptr);

/// Fused multi-sequence GDN decode for concurrent batch steps (up to 32 sequences, 1 or 2 rows/seq + optional snap).
/// Replaces 2x q4_split_2d + conv4_silu_seqs + gdn_step_seqs_sigmoid + Q8_1 quant (7 launches -> 3 launches).
void q4_gdn_decode_fused_seqs(const float* qkv_gate, const float* beta_alpha, const float* conv_w,
                              const Q4GdnSegs& segs, float* qkv_tmp, float* alpha_tmp, float* beta_tmp,
                              const float* dt, const float* a, const float* o_norm,
                              float* out, void* out_xq, int s_dim, int v_heads, int k_heads, int total_rows,
                              float eps, void* stream);

/// Per-layer read-only stash descriptor for multi-slot batch speculative verify (Engine::step_batch).
struct Q4BatchGdnRoLayer {
    size_t past_off = 0;       ///< float offset of S.past from Engine::state_
    size_t state_off = 0;      ///< float offset of S.s from Engine::state_
    float* raw_qkv = nullptr;  ///< [max_rows, conv_dim]
    float* qkv = nullptr;      ///< [max_rows, conv_dim]
    float* alpha = nullptr;    ///< [max_rows, v_heads]
    float* beta = nullptr;     ///< [max_rows, v_heads]
};

/// Per-sequence commit metadata for single-launch multi-slot GDN & PLE commit (keep[sg] == 0 skips pad slots).
struct Q4BatchCommitSegs {
    static constexpr int kMax = 32;
    int n_segs = 0;
    int first[kMax] = {};
    int keep[kMax] = {};
    float* state_base[kMax] = {};
};

/// By-value row gather map for compacting committed batch verify tap rows into DFlash2Drafter::batch_taps().
struct Q4TapGatherMap {
    static constexpr int kMax = 64;
    int n_rows = 0;
    int src_row[kMax] = {};
};

/// Read-only multi-sequence fused GDN verify (never mutates per-slot past/state; stashes raw_qkv/qkv/alpha/beta).
void q4_gdn_decode_fused_seqs_ro(const float* qkv_gate, const float* beta_alpha, const float* conv_w,
                                 const Q4GdnSegs& segs, float* ro_raw_qkv, float* ro_qkv, float* ro_alpha,
                                 float* ro_beta, const float* dt, const float* a, const float* o_norm,
                                 float* out, void* out_xq, int s_dim, int v_heads, int k_heads, int total_rows,
                                 float eps, void* stream);

/// Single-launch commit of ALL GDN layers across ALL batch segments with exact per-segment keep[sg] (0 = no-op).
void q4_gdn_commit_segs_all_layers(const Q4BatchGdnRoLayer* d_layers, int n_layers, const Q4BatchCommitSegs& segs,
                                   int s_dim, int v_heads, int k_heads, void* stream);

/// Read-only multi-sequence PLE dilated causal conv + SiLU + residual add (never mutates per-slot ple_hist).
void q4_ple_conv_res_segs_ro(const float* conv_in, const float* gated, const float* w_conv, const SeqStates& seqs,
                             float* ro_in, float* hidden, int channels, int conv_k, int dil, void* stream);

/// Single-launch commit of PLE conv history across ALL batch segments with exact per-segment keep[sg] (0 = no-op).
void q4_ple_hist_commit_segs(const float* ro_in, size_t ple_hist_off, const Q4BatchCommitSegs& segs,
                             int channels, int conv_k, int dil, void* stream);

/// Compact committed batch verify tap rows from `step_taps` into contiguous `dst_taps` in one launch.
void q4_gather_batch_df2_taps(const float* step_taps, float* dst_taps, const Q4TapGatherMap& map,
                              int tap_floats, void* stream);
#else
struct Q4MetalKvSeqs {
    static constexpr int kMax = 32;
    int n_rows = 0;
    int is_q8 = 0;
    int is_nvfp4 = 0;   ///< mutually exclusive with is_q8 (1 = native NVFP4-G16 K/V in k_data/v_data)
    void* k_data[kMax] = {};
    void* k_scales[kMax] = {};
    void* v_data[kMax] = {};
    void* v_scales[kMax] = {};
    const void* pfx_k_data[kMax] = {};
    const void* pfx_k_scales[kMax] = {};
    const void* pfx_v_data[kMax] = {};
    const void* pfx_v_scales[kMax] = {};
    int32_t pfx_len[kMax] = {};
};

/// True when batched multi-sequence NVFP4 attention on Metal is enabled (STRATA_METAL_BATCH_NVFP4, default ON; =0 disables).
bool q4_metal_batch_nvfp4_enabled() noexcept;

/// Single-launch multi-sequence K+V scatter store on Metal (FP16, Q8_0, or NVFP4-G16, up to 32 rows).
/// `head_dim` is required when `seqs.is_nvfp4 != 0`.
void q4_kv_store_seqs_metal(const float* k, const float* v, const Q4MetalKvSeqs& seqs, const long long* at,
                            int kv_elems, void* stream, int head_dim = 0);

/// Single-launch multi-sequence vectorized GQA-4 split-K attention (head_dim == 256) + fused sigmoid gate & Q8_1 quant.
bool q4_attend_seqs_256_metal(const float* q, const Q4MetalKvSeqs& seqs, const long long* at, int max_room,
                              float* out, const float* qg, void* q8_out, int n_head, int n_kv, float scale,
                              void* stream);

/// Single-launch multi-sequence QSA block scoring (up to 32 rows across sequences; per-row pool[t] and at[2*t]).
void q4_qsa_score_seqs_metal(const float* idx_q, const float* const* pools, float* score, int score_stride,
                             int max_blocks, int idx_heads, int idx_dim, int idx_block, const long long* at,
                             int rows, void* stream,
                             const float* const* pfx_pools = nullptr, const int32_t* pfx_blocks = nullptr,
                             const int32_t* max_blocks_row = nullptr);

void q4_qsa_score_seqs_metal_f16(const float* idx_q, const uint16_t* const* pools, float* score, int score_stride,
                                 int max_blocks, int idx_heads, int idx_dim, int idx_block, const long long* at,
                                 int rows, void* stream,
                                 const uint16_t* const* pfx_pools = nullptr, const int32_t* pfx_blocks = nullptr,
                                 const int32_t* max_blocks_row = nullptr);

/// Single-launch multi-sequence exact radix top-K selection (reads per-row position from at[2*t]).
void q4_qsa_topk_seqs_metal(const float* score, int score_stride, int32_t* sel_ids, int sel_cap, int32_t* sel_count,
                            int top_blocks, int idx_block, const long long* at, int rows, void* stream);

/// Single-launch multi-sequence vectorized GQA-4 split-K sparse/mixed QSA attention (head_dim == 256)
/// + fused sigmoid output gate & optional Q8_1 quantization (up to 32 rows across sequences).
bool q4_attend_seqs_256_qsa_metal(const float* q, const Q4MetalKvSeqs& seqs, const int32_t* sel_ids, int sel_cap,
                                  const int32_t* sel_count, int max_sel, float* out, const float* qg, void* q8_out,
                                  int n_head, int n_kv, float scale, void* stream);

/// Multi-sequence read-only fused GDN verify (up to 16 sequences, total_rows <= gdn_ro_max_rows):
/// 0-ULP identical math to q4_gdn_decode_fused_seqs, never mutates past/state, stashes raw_qkv/qkv/alpha/beta.
void q4_gdn_decode_fused_seqs_ro(const float* qkv_gate, const float* beta_alpha, const float* conv_w,
                                 const SeqStates& conv, float* ro_raw_qkv, float* ro_qkv, float* ro_alpha,
                                 float* ro_beta, const float* dt, const float* a, const SeqStates& delta,
                                 const float* o_norm, float* out, void* out_xq, int s_dim, int v_heads, int k_heads,
                                 int total_rows, float eps, void* stream, bool state_bf16 = false);

/// Per-layer metadata for single-launch multi-sequence RO-GDN commit across all GDN layers and active sequences.
struct Q4GdnRoSeqLayer {
    uint64_t past_off = 0;   ///< float offset of S.past from sequence's state_ base
    uint64_t state_off = 0;  ///< float offset of S.s from sequence's state_ base
    float* raw_qkv = nullptr;
    float* qkv = nullptr;
    float* alpha = nullptr;
    float* beta = nullptr;
};

/// Single-launch commit of all GDN layers' past & state across `n_seqs` active sequences (1..16),
/// advancing sequence `si` by `keep[si]` accepted rows starting at stash row `first[si]`.
void q4_gdn_commit_seqs_all_layers(const Q4GdnRoSeqLayer* h_layers, int n_layers, float* const* seq_states,
                                   const int* first, const int* keep, int n_seqs,
                                   int s_dim, int v_heads, int k_heads, void* stream,
                                   bool state_bf16 = false);

/// Opt-in Apple10 QSA decode suite toggles (ALL default OFF / 0).
bool metal_qsa_a10_fast_enabled() noexcept;
void metal_qsa_a10_fast_set_override(int v) noexcept;
bool metal_qsa_a10_fexp_enabled() noexcept;
void metal_qsa_a10_fexp_set_override(int v) noexcept;
bool metal_qsa_a10_merge_v2_enabled() noexcept;
void metal_qsa_a10_merge_v2_set_override(int v) noexcept;
bool metal_qsa_a10_cow_enabled() noexcept;
void metal_qsa_a10_cow_set_override(int v) noexcept;
bool metal_qsa_seqs_split_boost_enabled() noexcept;
void metal_qsa_seqs_split_boost_set_override(int v) noexcept;
bool metal_qsa_decode_shared_pfx_enabled() noexcept;
void metal_qsa_decode_shared_pfx_set_override(int v) noexcept;

/// Vectorized 0-TGSM 0-barrier NVFP4-G16 QSA decode attend toggle
/// (STRATA_METAL_QSA_NVFP4_FAST: 0 = off, 1 = on, unset = autotune && verified Apple9 M4 tier).
bool metal_qsa_nvfp4_fast_enabled() noexcept;
void metal_qsa_nvfp4_fast_set_override(int v) noexcept;

/// Cross-chip parallel decode QSA top-K toggle
/// (STRATA_METAL_QSA_TOPK_DECODE_PAR: 0 = off, 1 = on, unset = autotune && verified Apple9 M4 tier).
bool q4_metal_qsa_topk_decode_par_enabled() noexcept;
void set_qsa_topk_decode_par_for_test(int mode) noexcept;
/// Pre-allocate and zero the 128 KiB QSA_TOPK_DECODE_PAR histogram scratch outside Metal ICB capture.
void q4_metal_qsa_topk_dp_prewarm(void* stream);

/// 0-TGSM register-resident 2-row SIMT FP16 QSA indexer score toggle (rows == 2, idx_heads == 4, idx_dim == 128)
/// (STRATA_METAL_QSA_SCORE_SIMT_R: 0 = off, 1 = on, unset = autotune && verified Apple9 M4 tier).
bool q4_metal_qsa_score_simt_r_enabled() noexcept;
void q4_metal_qsa_score_simt_r_set_override(int v) noexcept;

/// Opt-in Apple10 1-dispatch U16 QSA decode score + 2-stage U16 top-K toggle (STRATA_METAL_QSA_DECODE_U16, default OFF / 0).
bool q4_metal_qsa_decode_u16_enabled() noexcept;
void set_qsa_decode_u16_for_test(int mode) noexcept;

/// Unified pre-check verifying all combined Score + TopK constraints before launching U16 decode score.
bool q4_qsa_decode_u16_supported(int score_stride, int max_blocks, int idx_heads, int idx_dim,
                                 int idx_block, int top_blocks, int rows) noexcept;

/// Opt-in Apple10 1-dispatch FP16-index -> U16 QSA decode score (max_blocks > 16384 only).
bool q4_qsa_score_decode_u16(const float* idx_q, const uint16_t* idx_pool_f16, uint16_t* score_u16,
                             int score_stride, int max_blocks, int idx_heads, int idx_dim, int idx_block,
                             int64_t pos, int rows, void* stream, const long long* at = nullptr,
                             bool uniform_committed = false);

/// Opt-in Apple10 2-stage 8-bank Zero-Bitset U16 QSA decode top-K (score_stride > 16384 only).
bool q4_qsa_topk_decode_u16(const uint16_t* score_u16, int score_stride, int32_t* sel_ids, int sel_cap,
                            int32_t* sel_count, int top_blocks, int idx_block, int64_t pos, int rows,
                            void* stream, const long long* at = nullptr, bool per_row_at = false);

/// POD descriptor for multi-segment shared-prefix QSA scoring (up to 16 segments, 32 total rows).
struct QsaA10SharedPfxScoreDesc {
    static constexpr int kMaxSegs = 16;
    static constexpr int kMaxRows = 32;
    const void* pfx_idx_pool = nullptr;
    int32_t pfx_blocks = 0;
    int32_t n_segs = 0;
    int32_t total_rows = 0;
    int32_t uniform_committed = 0;
    const void* sfx_idx_pool[kMaxSegs]{};
    const long long* seg_at[kMaxSegs]{};
    int64_t seg_pos[kMaxSegs]{};
    int32_t seg_first[kMaxSegs]{};
    int32_t seg_rows[kMaxSegs]{};
};

/// Opt-in Apple10 shared-prefix single-tile QSA score (FP16 or FP32 idx_pool, optional suffix segments).
bool q4_qsa_a10_score_shared_pfx(const float* idx_q, const QsaA10SharedPfxScoreDesc& desc,
                                 float* score, int score_stride, int max_blocks,
                                 int idx_heads, int idx_dim, int idx_block,
                                 bool f16_idx, void* stream);

/// Opt-in Apple10 multi-sequence QSA attend (Q8_0 or FP16, dim == 256, up to 32 rows).
bool q4_qsa_a10_attend_seqs(const float* q, const Q4MetalKvSeqs& seqs,
                            const int32_t* sel_ids, int sel_cap, const int32_t* sel_count,
                            const float* qg, void* out_xh, float* out_f32, void* q8_out,
                            float* part_buf, size_t part_floats,
                            int dim, int n_head, int n_kv, float scale, void* stream);

/// Pre-compile enabled QSA decode pipelines (no-op when disabled; 0 GPU bytes).
void q4_qsa_a10_warm_pipelines();
#endif

// ---- 10. Opt-in host-resident attention K/V with a VRAM block cache (--kv-block-cache N; qwen4_hostkv.cu, CUDA only) ----

/// One plane of a K/V row: the layer's VRAM array (the ring's rows first, then the cache's, then the bypass's) and the pinned
/// mirror (device-readable, one row per cell), `row_bytes` a row, a multiple of 16.  Q8_0 has four planes (K codes, V codes, K
/// scales, V scales), FP16 and NVFP4 two (K, V).
struct Q4HkPlane {
    uint8_t* dev = nullptr;
    const uint8_t* host = nullptr;
    int row_bytes = 0;        ///< a row of the VRAM array (the pinned mirror's too, unless `conv`)
    /// 0: the mirror's row is copied.  1 / 2: the mirror holds Q4_0 rows (`host_row_bytes`) and the VRAM array the Q8_0 codes / scales
    /// of the same rows, converted as dequant_q4_to_q8() does (codes = nibble - 8, scale copied): a Q4_0 cache's ring is Q8_0.
    int conv = 0;
    int host_row_bytes = 0;
};

/// One attention layer's cache: 32-way sets of 4-cell blocks, an entry being (age << 32) | (block + 1), 0 = empty.  The VRAM
/// arrays hold `ring` resident rows first, then the cache's slots * 4 rows, then the bypass slots' rows; the mirror holds every
/// row in pinned memory (device-readable).
struct Q4HkLayer {
    uint64_t* ent = nullptr;                                   ///< [slots]
    Q4HkPlane plane[4];
    int n_planes = 0;
};

/// A recorded Q4_0 step: the `rows` Q4_0 rows of K and V in `stage_k` / `stage_v` (row i is the cell *at + i, or pos + i) go to the pinned
/// Q4_0 mirror at their cell and, as Q8_0, into the ring at cell % ring.  `kvw` = n_kv * head_dim.
void q4_hk_q4_store(const block_q4_0* stage_k, const block_q4_0* stage_v, const long long* at, long long pos, int rows, int ring,
                    int kvw, int8_t* k_codes, uint16_t* k_scales, int8_t* v_codes, uint16_t* v_scales, uint8_t* h_k_q4,
                    uint8_t* h_v_q4, void* stream);

/// Scratch the layers share (one stream): `mark` has an int per block of the context (zero between calls); `miss_blk` and
/// `miss_slot` hold `miss_cap` ints; `counters` holds 16 ints, all zero before q4_hk_reset_counters(): see qwen4_hostkv.cu.
struct Q4HkScratch {
    int32_t* mark = nullptr;
    int32_t* miss_blk = nullptr;
    int32_t* miss_slot = nullptr;
    int32_t* counters = nullptr;
    int miss_cap = 0;
};

/// Rewrites `rows` rows of selected cell ids (sel_cap ints a row, sel_count[row] used) into rows of the layer's VRAM arrays:
/// a cell at or after ring_lo is in the ring (cell % ring); any other cell's 4-cell block comes from the cache, a miss being
/// copied from the mirror first.  The cache's clock and counters are on the card (see q4_hk_totals() for the run's totals).  A call that
/// needs more bypass slots than it has (or more distinct blocks than `miss_cap`) traps: a wrong K/V row is never attended to; the
/// caller keeps `rows` within what the cache and its bypass hold (rows * (sel_cap / 4 + 2) <= slots / 2 + bypass).
void q4_hk_translate(const int32_t* sel_ids, int sel_cap, const int32_t* sel_count, int rows, int32_t* out_ids,
                     long long ring_lo, const long long* at, int n_call, int slack, int ring, int slots, int bypass,
                     const Q4HkLayer& L, const Q4HkScratch& S, void* stream);
/// `ring_lo`: the oldest cell the ring holds.  With `at` (the device's position of the call's first token, for a recorded
/// graph) it is max(0, *at + n_call - ring + slack) instead.  The clock of the cache's ages is on the card (ticked a call).
/// The newest `rows` rows from the ring (where the store put them) to the pinned mirror, from position *at (or `pos`).
void q4_hk_mirror(const Q4HkLayer& L, const long long* at, long long pos, int rows, int ring, void* stream);
/// out = *at + off, on the card.
void q4_hk_at_add(const long long* at, int off, long long* out, void* stream);
/// Sets the scratch for the first call: empty counters, clock 1 (the run's totals stay).
void q4_hk_reset_counters(const Q4HkScratch& S, void* stream);
/// Blocks missed, bypass slots used and calls over the whole run (waits for the device).
void q4_hk_totals(const Q4HkScratch& S, unsigned long long* misses, unsigned long long* bypassed, unsigned long long* calls);
/// Empties a layer's cache (a sequence switch, a prompt-cache load, a truncation).
void q4_hk_clear(uint64_t* ent, int slots, void* stream);
bool q4_hk_supported();

/// One plane of a shared multi-sequence host-KV layer (--batch > 0 + --kv-block-cache):
/// `dev` holds [seq0_ring | ... | seqK_ring | shared_cache | bypass] contiguously in VRAM, while
/// `host_chunks` is a fixed-address device pointer table [max_chunks] of 8192-row pinned host chunks.
struct Q4HkChunkedPlane {
    uint8_t* dev = nullptr;
    uint8_t* const* host_chunks = nullptr;
    int row_bytes = 0;
    int host_row_bytes = 0;
    int conv = 0;
};

/// One attention layer's shared multi-sequence block cache: 32-way set-associative 64-bit entries
/// `(age << 32) | (epoch << 20) | (blk + 1)` with device-side epoch pointer for CUDA Graph safety.
struct Q4HkSharedLayer {
    uint64_t* ent = nullptr;
    int n_planes = 0;
    Q4HkChunkedPlane plane[4];
};

/// Multi-sequence shared block-cache translation: ring cells map to `ring_base + (cell % ring)`;
/// cold blocks hit/insert in `[cache_base, cache_base + 4 * (slots + bypass))` tagged by `*d_epoch`.
void q4_hk_translate_shared(const int32_t* sel_ids, int sel_cap, const int32_t* sel_count, int rows, int32_t* out_ids,
                            long long ring_lo, const long long* at, int n_call, int slack, int ring, int ring_base,
                            int cache_base, int slots, int bypass, const uint32_t* d_epoch, const Q4HkSharedLayer& L,
                            const Q4HkScratch& S, void* stream);

/// Mirrors `rows` newest rows from `ring_base + (cell % ring)` into the sequence's 8192-row chunked pinned mirror.
void q4_hk_mirror_chunked(const Q4HkSharedLayer& L, const long long* at, long long pos, int rows, int ring,
                          int ring_base, void* stream);

/// Stores `rows` Q4_0 rows from `stage_k`/`stage_v` into the sequence's chunked pinned Q4_0 mirror and as Q8_0
/// into `ring_base + (cell % ring)`.
void q4_hk_q4_store_chunked(const block_q4_0* stage_k, const block_q4_0* stage_v, const long long* at, long long pos,
                            int rows, int ring, int ring_base, int kvw, int8_t* k_codes, uint16_t* k_scales,
                            int8_t* v_codes, uint16_t* v_scales, uint8_t* const* h_k_q4_chunks,
                            uint8_t* const* h_v_q4_chunks, void* stream);

/// Updates one sequence's device-side epoch word in stream order (zero host lifetime hazard, graph-safe).
void q4_hk_set_epoch(uint32_t* d_epoch, uint32_t val, void* stream);

#if defined(STRATA_GPU_METAL)
/// Stage 1 of Metal hybrid file-backed host-KV block cache: probes 32-way set-associative `ent`, records misses in
/// `S.miss_blk`, claims cache/bypass slots into `S.miss_slot`, synchronizes `stream`, checks overflow/error flags,
/// and returns the number of missing 4-row blocks `n_miss` for the host to fill from the cold file.
/// If `overflow_out` is non-null and bypass/claim capacity overflows, cleans `S.mark` + `ent`, sets `*overflow_out = true`,
/// and returns -1 so callers can retry with a smaller row slice.
int q4_hk_probe_claim(const int32_t* sel_ids, int sel_cap, const int32_t* sel_count, int rows, int32_t* out_ids,
                      long long ring_lo, const long long* at, int n_call, int slack, int ring, int slots, int bypass,
                      uint64_t* ent, const Q4HkScratch& S, void* stream, bool* overflow_out = nullptr);

/// Stage 2 of Metal hybrid file-backed host-KV block cache: resolves `-2` entries in `out_ids` using `S.mark` and
/// `S.miss_slot`, clears `S.mark` for missed blocks, zeros next parity counters, and updates totals & clock.
/// Passing `n_miss == 0` skips the resolve pass and runs a minimal 1-threadgroup counter/clock update.
void q4_hk_resolve_unmark(const int32_t* sel_ids, int sel_cap, const int32_t* sel_count, int rows, int32_t* out_ids,
                          int ring, const Q4HkScratch& S, void* stream, int n_miss = -1);
#endif

#if defined(STRATA_USE_HIP) || defined(__HIPCC__)
/// Fused 1-launch HIP Wave32 BF16 Router (256 rows) + SharedExpert Gate (1 row) + GL2-coherent Softmax + Top-K
/// (+ optional inline PolyMoeGroups dedup into grp_out for rows=2..8, eliminating 40 poly_moe_group_kernel launches).
bool q4_hip_router_bf16_shgate_route(const void* w_gate, const void* w_sh, const float* x,
                                     float* rl, float* sg, int32_t* ids, float* w_out,
                                     unsigned* done_cnt, int n_in, int n_used, int rows, void* stream,
                                     void* grp_out = nullptr);

/// Opt-in / default-ON 1-launch cooperative HIP Wave32 Fused HC Mixer (n_embd=2048, hc=4, hc_lr=256, Q8_0, rows=1..8).
/// Fuses Combine (0=none, 1=block_out, 2=MoE combine) + Per-Stream RMSNorm + Q8_1 + hc_down(+inject) + SiLU + hc_up +
/// Sigmoid Mix + optional output Q8_1 into 1 single 80-CTA cooperative launch (eliminates 160 launches/tok + 64-CTA tail).
bool q4_hip_hc_mix_fused_enabled() noexcept;
bool q4_hip_hc_mix_fused(int combine_mode,
                         const void* w_down, bool has_inject, const void* w_up,
                         const float* w_norm, float* r_io,
                         const float* block_out, const float* prev_inj,
                         const float* fo, const float* sg, const float* moe_d, const float* moe_w,
                         const float* down_scale, const int32_t* moe_ids, int n_used,
                         float* gr_xn, void* gr_xq, float* part_buf,
                         float* out_mixed, void* out_xq, float* out_inj,
                         unsigned* sync_st, int n_embd, int hc, int hc_lr, int rows, float eps,
                         void* stream, int w_type = 8);
#endif

}  // namespace strata::poly
