// src/poly/qwen4.hpp - Qwen4 MoE (llama.cpp architecture "qwen4exp").
//
// Hyper-connections (hc parallel residual streams, default 4) with gated residual read/write around every token mixer
// and MoE FFN, and a final output_hc_* mixer in place of output_norm.  Hybrid layers: 3/4 Gated Delta Net (sigmoid
// output gate) + 1/4 Query-Sparse Attention (QSA, block-4 mean-pooled indexer selecting top-512 blocks + tail).
// Optional Per-Layer Embedding (PLE) n-gram engram on blk.1 (table mapped on host, or with --ple-direct its rows read
// straight from disk through the Direct n-gram row reader with a ~100 MB row cache; lookup + H2D prefetched in
// begin_step() before blk.0).  Optional 1-layer 4-stream MTP draft block (blk.40) reading raw trunk residual.
#pragma once

#include "basinkv.hpp"
#include "batch_df2_buckets.hpp"
#include "dflash2_poly.hpp"
#include "dmtp_poly.hpp"
#include "engine.hpp"
#include "gdn_mma_control.hpp"
#include "hk_chunked_mirror.hpp"
#include "kv_cold_io_pool.hpp"
#include "kv_cold_layout.hpp"
#include "ple_global_prefetch.hpp"
#include "ple_warmer.hpp"
#include "qwen4_kernels.hpp"
#include "qwen4_kv_nvfp4.hpp"
#include "qwen4_loop.hpp"
#include "strata/ngram/ple_reader.hpp"
#if !defined(STRATA_GPU_METAL)
#include "qwen4_kernels.hpp"
#include "qwen4_lm_head_sm120.hpp"
#endif

#include <array>
#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <thread>
#include <deque>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace strata::poly {

struct QsaSegSlot;

class Qwen4 final : public Engine {
    friend struct DraftHeadTestAccess;
    friend struct PleGlobalPrefetchTestAccess;
    friend struct Qwen4RaceTestAccess;
    friend struct Qwen4RoVerifyTestAccess;
    friend struct MultiSeqBindTestAccess;
#if defined(STRATA_GPU_METAL)
    friend struct BatchMtpChainTestAccess;
#endif
public:
    ~Qwen4() override;
    void prompt_begins(const int32_t* tokens, int64_t pos0, int64_t total_n) override;
    size_t card_row_bytes() const override;
    std::string row_format_tag() const override;
    void save_card_rows(int64_t first, int64_t n, uint8_t* dst) override;
    void load_card_rows(const uint8_t* src, int64_t from, int64_t count, int64_t first, int64_t n) override;
    bool sees() const override { return true; }
    bool card_cache_bias() const override { return true; }
    /// Policy for --ple-direct async read-ahead (mode: -1=off, 0=auto, +1=on).
    /// On Windows (#508), auto enables read-ahead only when 100% of experts are VRAM-cached
    /// so PLE reads never contend with partial-cache expert streaming.
    static constexpr bool ple_ahead_for(int mode, bool all_experts_cached, bool is_windows) noexcept {
        if (mode < 0) return false;
        if (mode > 0) return true;
        return !is_windows || all_experts_cached;
    }
#if defined(STRATA_GPU_METAL)
    bool batch_df2_active() const override;
    void draft_batch_slots(const int* seqs, const int32_t* anchors, int n, int max_drafts,
                           int32_t* out_toks, float* out_probs) override;
#elif !defined(STRATA_GPU_SYCL)
    static bool cuda_idx_pool_fp16_enabled() noexcept;
    static void cuda_idx_pool_fp16_override(int mode) noexcept;
#endif
    PleTableStats ple_table_stats() const override;
    HostKvCacheStats host_kv_cache_stats(bool allow_sync = true) override;

protected:
    using Engine::draft_rows;

    void load_geometry() override;
    void load_layer(int il) override;
    Want shexp_want() const override { return dense_type_ ? kGuessMat : kAnyMat; }
    Want head_want() const override { return (dense_type_ && dense_requant_head_) ? kGuessMat : kAnyMat; }
    void begin_pass() override;
    void check_draft_block() override;
    void load_drafter() override;
#if !defined(STRATA_GPU_METAL)
    void curated_head(float* logits, int rows);
#endif
    void load_block_drafter() override;
    bool own_blocks() const override { return df2_ != nullptr || dmtp_ != nullptr; }
    bool df2_needs_seed() const override;
    int draft_block_cap() const override {
        if (dmtp_) return std::min(opt_.window, dmtp_->block_size());
        return df2_ ? std::min(opt_.window, df2_->block_size()) : opt_.window;
    }
    bool can_fuse_draft() const override;
    bool fuse_draft_after_window(const int32_t* w, int t) override;
    void on_fused_draft_synced() override;
    bool can_draft_extend() const override;
    bool solo_df2_chain_tuned() const override;
    int draft_extend(int32_t anchor2, int offset, int32_t* toks, float* probs) override;
    bool is_dmtp_active() const override { return dmtp_ != nullptr; }
#if !defined(STRATA_GPU_METAL)
    void finish_fused_draft() override;
    void clear_fused_draft() override;
#endif
    bool ro_verify_supported() const override;
    bool ro_verify_active(int t) const override;
    void alloc_ro_verify() override;
    void commit_ro_verify(int n) override;
    bool batch_df2_configured() const override;
    int batch_window_rows_cap() const override;
    bool ro_step_verify_supported() const override;
    void ensure_ro_step_verify() override;
    void ensure_ro_step_mini_tree() override;
    void prepare_batch_mini_trees(const int* seqs, const PolyTreeSpec* trees, int n) override;
    void fill_batch_kv_at(const long long* kv_at_host, int total_rows) override;
    void commit_ro_step_verify(const int* seqs, const int32_t* tokens, const int* tok_off, const int* counts,
                               const int64_t* pos0, const int* kept, int n,
                               const PolyCommitPath* paths = nullptr) override;
    bool supports_batch_df2() const override;
    bool draft_batch_blocks(const int* seqs, const int32_t* anchors, int n,
                            int32_t* drafts_out, float* probs_out, int stride, int* counts_out,
                            int max_drafts_cap = 0) override;
    bool supports_batch_mini_tree() const override;
    int batch_mini_tree_m() const override;
    int batch_mini_tree_width() const override;
    bool draft_batch_mini_trees(const int* seqs, const int32_t* anchors, int n,
                                int32_t* drafts_out, float* probs_out, int stride, int* counts_out,
                                PolyTreeSpec* trees_out, int max_drafts_cap = 0) override;
    int batch_df2_max_rows() const override;
    int batch_df2_block_size() const override;
    bool batch_df2_slot_ready(int seq) const override;
    bool draft_batch_df2(const int* seqs, const int32_t* anchors, const int64_t* pos0, const int* n_new, int n,
                         int max_drafts, int32_t* out_drafts, float* out_probs, bool use_step_taps = false,
                         const int* step_first = nullptr) override;
    bool step_ro_verify_supported() const override;
    void alloc_step_ro_verify() override;
    void commit_step_ro_verify(const int* seqs, const int* first, const int* kept, const int32_t* tokens,
                               const int64_t* pos0, int n) override;
#if !defined(STRATA_GPU_SYCL)   // SYCL: no tree verify yet (its kernels have no SYCL code)
    bool tree_verify_supported() const override;
    const PolyTreeSpec* block_tree() const override;
    bool tree_verify_active(int t) const override;
    float tree_depth_decay() const override { return std::clamp(tree_decay_, 0.50f, 1.0f); }
    void prepare_tree_verify(const PolyTreeSpec& tree) override;
    void commit_ro_verify_tree(int n, const PolyCommitPath& path) override;
#endif
#if defined(STRATA_GPU_METAL)
    bool tree16_verify_supported() const override;
    int tree16_window_cap() const override;
    const PolyTreeSpec16* block_tree16() const override;
    bool tree16_verify_active(int t) const override;
    void prepare_tree16_verify(const PolyTreeSpec16& tree) override;
#endif
    void guess_block(int32_t token) override;
    void on_trunk_done(int64_t pos0, int n) override;
    void on_eval_done(int64_t pos0, int n) override;
    void on_read_done(int64_t pos0, int n) override;
    void on_co_read_begin(int lead, int64_t lead_pos0, int lead_n, const CoRead* co, int n_co) override;
    void on_co_read_done() override;
    void on_co_read_abort() override;
    void on_end_read() override;
    void on_state_saved(const uint8_t* state, size_t bytes, int64_t pos) override;
    void on_state_loaded(const uint8_t* state, size_t bytes, int64_t pos) override;
#if defined(STRATA_GPU_METAL)
    size_t metal_end_read_scratch_bytes() const noexcept override;
    void release_metal_end_read_scratch() override;
#endif
    void set_prompt_end_hint(int64_t end_pos) override { prompt_end_hint_ = end_pos; }
    void on_keep(int64_t pos0, int n) override;
    void on_keep_replay(bool active) override;
    void on_reset() override;
    void on_eval_abort() override;
    void on_cover(int64_t end) override;
    bool supports_batch_hostkv() const noexcept override {
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
        return true;
#else
        return false;
#endif
    }
    void kv_layout_changed() override;
    void kv_to_host(int64_t pos) override;
    void restore_whole_from_host(int64_t pos);
    using Engine::on_before_step;
    void on_before_step(const int* seqs, int n, bool with_guesses) override;
    void on_after_step(const int* seqs, const int64_t* pos0, int n) override;
    void on_step_abort() override;
    bool step_captures_taps() const override;
    void on_before_step_windows(const int* seqs, int n) override;
    void on_step_windows_launched(const int* seqs, const int64_t* pos0, const int* counts, int n) override;
    void on_keep_step(const int* seqs, const int64_t* pos0, const int* tok_off, const int* kept, int n,
                      const PolyCommitPath* paths = nullptr) override;
    void on_abandon_step() override;
    void on_drop_recordings() override;
    void on_keep_truncate(int64_t new_pos, int kept, int win) override;
    void on_after_keep(int64_t new_pos) override;
    bool can_record(int n) const override;
    bool can_direct_bell(int n) const override;
    void on_before_direct_bell(const int* seqs, int n, int tokens_per_seq = 2) override;
    void on_before_capture() override;
    void on_end_capture() override;
    void on_graph_launch() override;
    void on_whole_window_graph_launch() override;
    void on_loaded() override;
#if defined(STRATA_GPU_METAL)
    bool head_slices_aligned_8() const override {
        return !(mtp_head_rows_ > 0 && !mtp_dvocab_ && (mtp_head_rows_ % 8) != 0) &&
               !(dmtp_slice_rows_ > 0 && (dmtp_slice_rows_ % 8) != 0) &&
               !(df2_slice_rows_ > 0 && (df2_slice_rows_ % 8) != 0);
    }
#endif
    size_t shrink_arch_host_ram(size_t target_bytes) override;
    bool has_output_norm() const override { return false; }
    int draft_h_floats() const override { return hc_dim_; }
    bool draft_h_from_residual() const override { return true; }
    bool supports_batch_draft() const override { return true; }
    bool supports_snap16() const override { return true; }
    void draft_rows(const int32_t* tokens, int first, int n) override;
    void draft_step(int32_t token, int i) override;
    void draft_rows_of(const Row* rows, const int32_t* tokens, int n, Likeliest* out,
                       float* out_h = nullptr) override;
    bool try_mtp_chain_draft(int32_t token, int i, float* prob, int32_t* out_tok) override;
    size_t recurrent_floats() const override;
    void init_state_layout() override;
    size_t recurrent_device_floats() const override;
    bool compact_gdn_state_bf16() const override { return gdn_state_bf16_; }
    void unpack_saved_state(uint8_t* raw_dst) const override;
    void pack_load_state(const uint8_t* raw_src, uint8_t* dev_dst) const override;
    bool snaps_spread() const override { return !full_snaps_; }
    bool bells() const override {
#if defined(STRATA_GPU_METAL)
        return true;
#else
        return bells_on_;
#endif
    }
    bool bell_optin() const override { return bells_on_; }
    bool bell_early_ring() const override { return bells_on_; }
    bool whole_pdl() const override { return true; }
    bool card_route_supported() const override { return true; }
    bool router_rows_to_host(int n) const override {
#if defined(STRATA_GPU_METAL)
        if ((q4_metal_parallel_waves_enabled() || q4_metal_fused_epilogue_enabled()) &&
            step_parallel_wave_active(n) && !bell_ && all_cached() && !opt_.dump && opt_.profile.empty()) {
            return false;
        }
        if (q4_metal_fused_epilogue_enabled()) return !(whole_rec_ && !bell_ && all_cached());
        return !(whole_rec_ && (bells_on_ || ((full_graph_enabled() || mtp_chain_rec_) && !bell_)));
#else
        if (bell_) return false;
        if (whole_rec_ && (bells_on_ || ((full_graph_enabled() || mtp_chain_rec_) && !bell_))) return false;
#if !defined(STRATA_GPU_SYCL)
        if (all_card_routed_ && all_cached() && !split_ && !opt_.dump && !ecard_ && !in_read_ && !block_pass_ &&
            d_slots_ != nullptr && card_routes() && n < moe_stage_min_rows() &&
            n * n_used_ <= card_rows())
            return false;
#else
        (void) n;
#endif
        return true;
#endif
    }
    bool prepare_step_host_only(const int32_t* tokens, int n, const void** h_extra, void** d_extra,
                                int* extra_words) override;
    bool window_full_graph_ready() const override {
        return df2_row_off_ == 0 && (!df2_ || !df2_ring_dirty_);
    }
    bool can_read_with_logits() const noexcept override {
        return Engine::can_read_with_logits() && (!dmtp_ || dmtp_l39_slot_ < 0);
    }
    bool supports_in_pass_mark(int call_rows, int mark_row) const noexcept override;
    bool router_bf16() const override { return true; }
    bool plain_router() const override { return ahead_slots_ > 0; }
    void router_scores(const Layer& L, int n) override;
    int guess_vocab() const override { return 131072; }
    size_t extra_bytes() const override;
    void save_extra_only(uint8_t* dst) override;
    size_t host_extra_bytes() const override;
    void save_layer(int il, int64_t pos, uint8_t* dst) override;
    void load_extra(const uint8_t* src, int64_t pos) override;
    void restore_extra_only(const uint8_t* src, int64_t pos) override;
#if defined(STRATA_GPU_SYCL)
    bool can_burst_window() const override { return false; }   // as Engine's on SYCL: a burst's rows are a prompt's
#else
    bool can_burst_window() const override { return !basinkv_on() && !loop_on(); }
#endif
    void on_burst_rollback() override;
    void alloc_caches() override;
    void assign_scratch() override;
#if !defined(STRATA_USE_HIP)
    bool scratch_layouts() const override { return true; }
#endif
    int widest() const override;
    int streams() const override { return hc_; }
    void reset_call() override;
    void reset_step_wave_state() override;
    void begin_step(const int32_t* tokens, int n) override;
#if defined(STRATA_GPU_METAL)
    bool pick_guess(Likeliest* out) override;   // --draft-vocab-file: the curated rows' result mapped back to its token
    void draft_head_indexed(int m, float* logits);   // m rows of xn_ through output_'s curated rows (mtp_dvocab_)
#else
    bool pick_guess(Likeliest* out) override;   // 2-bit shortlist screen / head2 / Leviathan MTP sampler; not on Metal
    void on_draft_picked(int i) override;       // publishes MTP stochastic top-16 slot into dflash2_draw_context()
    void prepare_lm_head() override;            // q8_planes in-place repack + opt-in SM120 bit-plane LM head
    bool bitplane_picks_ready() const override { return lm_head_sm120_ != nullptr; }
    bool try_bitplane_picks(const float* h, int rows, Likeliest* out) override;
#endif
    void read_begins(const int32_t* tokens, int n) override;   // --ple-direct's prompt read-ahead
    void on_copy_seq(int from, int to) override;
    void on_bind(int prev, int next) override;
    bool supports_cow_prefix() const override;
    uint64_t capture_cow_prefix(int64_t len) override;
    bool prepare_save_rows(int64_t end) override;
    std::vector<int32_t> take_lost_blocks() override;
    bool mount_cow_prefix(uint64_t id, int64_t len) override;
    bool has_cow_prefix(uint64_t id) const override;
    size_t cow_prefix_bytes(uint64_t id) const override;
    void release_cow_prefix(uint64_t id) override;
#if defined(STRATA_GPU_METAL)
    bool supports_kv_cow_prefix() const override;
    int64_t kv_cow_idx_block() const override;
    int64_t kv_cow_min_len() const override;
    void sync_kv_stream_for_cow() override;
    bool export_kv_cow_row_spans(uint64_t id, int64_t at, size_t piece_rows,
                                 std::vector<KvCowRawSpan>& out,
                                 std::vector<uint8_t>& aux_out) const override;
#endif
    void reserve_cold(const int* seqs, const int* tokens, int n) override;
    bool supports_moe_agg() const override { return true; }
    int agg_tail_state_floats() const override { return hc_; }
    float* agg_tail_state_ptr() override { return gr_inj_ffn_; }
    bool agg_can_defer_tail(int il) const override;
    void agg_set_deferred_tail(bool active, const float* tail_state) override;
    void layer_head(Layer& L, int il, int n) override;
    bool layer_head_pack(Layer& L, int il, const Pack& pk, float* pack_r) override;
    void layer_tail(Layer& L, int il, int n) override;
    bool can_defer_step(int il) const override;
    void apply_deferred(int prev_il, int prev_pass, int cur_il, const float* def, int n) override;
#if !defined(STRATA_GPU_METAL)
    void bell_apply_deferred(int prev_il, int prev_pass, int cur_il, int n) override;
#else
    void metal_bell_apply_deferred(int bell_slot, int bell_prev_slot, int prev_il, int n) override;
#endif
    int next_layer(int il) override;
    int current_pass() const override { return pass_; }
    bool reads_by_layer() const override { return !loop_on(); }
    bool tail_by_rows() const override { return loop_on(); }
    bool whole_step_rec() const override { return true; }
    int carry_rows() const override;
    void carry_at(float* at) override;
    float* carried(int i) override;
    void save_run(int il, int64_t pos, uint8_t* dst) override;
    void prefetch_layer(int il, int n) override;
    void output_rows(int first, int rows, float* h) override;
    void route(int il, const float* logits, int32_t token, int* ids, float* w, float* tmp) const override;
    void slots_moved() override;
    bool route_card(int il, int n, int32_t* ids, float* w) override;
    size_t direct_file_bytes() const override { return (ple_direct_ ? ple_table_bytes_ : 0) + gg_shadowed_ple_bytes_; }
    size_t extra_file_bytes() const override { return ple_gg_bytes_; }
    uint64_t subsystem_vram_bytes() const override {
        uint64_t total = 0;
        for (const auto& p : basinkvs_) {
            if (p) total = vram_saturating_add(total, p->vram_bytes());
        }
        if (df2_) total = vram_saturating_add(total, df2_->vram_bytes());
        if (dmtp_) total = vram_saturating_add(total, dmtp_->vram_bytes());
        return total;
    }
    bool moe_sum_later(int n) const override {
#if defined(STRATA_GPU_METAL)
        return q4_metal_fused_epilogue_enabled() && opt_.metal_optimize && all_layers_moe_combine_ok_ &&
               (whole_rec_ || step_parallel_wave_active(n)) && !mtp_chain_rec_ && !bell_ && all_cached() &&
               !opt_.dump && !basinkv_on() && snap_bits_ == 0 && !gelu_ && !(situ_beta_ > 0.f) &&
               sh_fo_ != nullptr && sg_ != nullptr && n >= 1 && n <= 31;
#elif defined(STRATA_USE_HIP)
        return whole_rec_ && !mtp_chain_rec_ && !bell_ && !rows_of_ && !opt_.dump && n >= 1 &&
               n < moe_stage_min_rows();
#else
        return whole_rec_ && !mtp_chain_rec_ && !bell_ && !rows_of_ && !opt_.dump && n >= 1 && n <= 31;
#endif
    }
#if defined(STRATA_GPU_METAL)
    bool allow_planar_q8_tensor(const std::string& name) const override;
    void maybe_repack_planar_q8_k8() override;
    bool moe_parallel_wave(Layer& L, int il, int n) override;
#endif
    void moe_shared(const Layer& L, int il, int n) override;
    void block_attend(int64_t pos, int n) override;
    void block_rows(int64_t pos, int n) override;
    bool on_zero_draft_gap_custom(int64_t from, int64_t to) override;
    void on_zero_draft_gap(int64_t from, int64_t to) override;
    int head_key(int il, int n) const override;
    int tail_key(int il, int n) const override;
    bool batch_heads() const override { return true; }
    bool rows_snaps() const override { return true; }
    int64_t turn(int64_t row) const override;
    void shift_rows(ptrdiff_t by) override;

private:
    static constexpr int kPleRing = 32;
#if defined(STRATA_GPU_METAL)
    static constexpr int kIdxRawRing = 128;   // covers wide-M RO burst verify up to M=64 without wraparound overwrite
#else
    static constexpr int kIdxRawRing = 32;
#endif
    static constexpr int kKvStageRows = 8192;
    static constexpr int kDf2Ring = DFlash2Drafter::kRing;
    static constexpr int kDf2StageRows = 64;

    struct GrWeights {
        Dev norm;
        Dev down_inject;   ///< merged [hc_dim, hc_lr + hc] when present
        Dev down;          ///< split [hc_dim, hc_lr]
        Dev up;            ///< [hc_lr, hc_dim]
        Dev inject;        ///< split [hc_dim, hc] (null on output_hc / nextn.hc_head)
    };

    struct Block {
        bool gdn = false;
        bool has_ple = false;
        int idx_block = 0;         ///< compress ratio (4) for QSA layers, 0 for dense/GDN

        GrWeights hc_attn, hc_ffn;
        Dev wo;
        Dev sh_gate_inp;

        // Gated Delta Net weights (shared across all loop passes)
        Dev wqkv_gate;             ///< merged [n_embd, conv_dim + d_inner] when present
        Dev wqkv, wz;              ///< split fallback
        Dev beta_alpha;            ///< merged [n_embd, 2 * v_heads] (beta FIRST, alpha SECOND)
        Dev alpha, beta;           ///< split fallback
        Dev conv, dt, a, o_norm;

        // PLE (Prelude only, never looped)
        Dev ple_key, ple_value, ple_norm_key, ple_norm_query, ple_norm_conv, ple_conv1d;
        float* ple_hist = nullptr; ///< ple_hist_len * hc_dim in state_

        // QSA / full attention weights (shared across all loop passes)
        Dev wq, wk, wv, q_norm, k_norm;
        Dev idx_q_proj, idx_k_proj, idx_q_norm, idx_k_norm;
    };

    /// Mutable recurrent / KV / QSA / BasinKV state for one `(layer, pass)` application.
    /// When looping is off (`!loop_on()`), `slots_[il]` corresponds 1:1 with `blocks_[il]`.
    struct CacheSlot {
        int il = 0;
        int pass = 0;
        size_t extra_off = 0;      ///< byte offset in extra_bytes() for incomplete raw indexer tail

        // GDN state
        float* past = nullptr;     ///< 3 * conv_dim in state_
        float* s = nullptr;        ///< v_heads * s_dim * s_dim (FP32) or half that in float-units (BF16) in state_
        size_t logical_past_off = 0;  ///< float offset of past in logical FP32 checkpoint buffer
        size_t logical_s_off = 0;     ///< float offset of S.s in logical FP32 checkpoint buffer

        // QSA / full attention state
        float* idx_raw_ring = nullptr;   ///< seq_alloc: 32 * idx_dim floats
        float* idx_pool = nullptr;       ///< kv_alloc: idx_dim floats per idx_block rows (FP32)
        uint16_t* idx_pool_f16 = nullptr;///< kv_alloc: idx_dim FP16 halves per idx_block rows (Metal default)
        uint16_t* keys = nullptr;
        uint16_t* vals = nullptr;
        int8_t*   k_codes = nullptr;
        uint16_t* k_scales = nullptr;
        int8_t*   v_codes = nullptr;
        uint16_t* v_scales = nullptr;
        block_q4_0* k_q4 = nullptr;
        block_q4_0* v_q4 = nullptr;
        uint8_t*    k_nvfp4 = nullptr;
        uint8_t*    v_nvfp4 = nullptr;

        // --kv-resident pinned host copies
        uint16_t*   h_keys = nullptr;
        uint16_t*   h_vals = nullptr;
        int8_t*     h_k_codes = nullptr;
        uint16_t*   h_k_scales = nullptr;
        int8_t*     h_v_codes = nullptr;
        uint16_t*   h_v_scales = nullptr;
        block_q4_0* h_k_q4 = nullptr;
        block_q4_0* h_v_q4 = nullptr;
        uint8_t*    h_k_nvfp4 = nullptr;
        uint8_t*    h_v_nvfp4 = nullptr;
        uint64_t* hk_ent = nullptr;   ///< --kv-block-cache: this layer's cache entries (seq_alloc, or shared dmalloc in batch host-KV)
        int hk_mirror_slot = -1;      ///< --batch > 0 + --kv-block-cache: slot index in hk_mirror_
#if defined(STRATA_GPU_METAL)
        int kv_cold_layer = -1;       ///< index into kv_cold_fd_ (0..n_kv_cold_layers_-1), -1 if none
        int64_t kv_dirty_lo = 0;      ///< [kv_dirty_lo, kv_dirty_hi) in ring not yet flushed to kv_cold_fd_
        int64_t kv_dirty_hi = 0;
        int64_t kv_cold_written_hi = 0; ///< high-water mark of rows materialized in kv_cold_fd_
#endif
        int next_attn_slot = -1;
        int basin_layer = -1;
        int seg_idx = -1;
        int gdn_ro_idx = -1;
        int qsa_ro_idx = -1;
#if defined(STRATA_GPU_METAL)
        size_t kc_buf_idx = SIZE_MAX;
        size_t ks_buf_idx = SIZE_MAX;
        size_t vc_buf_idx = SIZE_MAX;
        size_t vs_buf_idx = SIZE_MAX;
        size_t knv4_buf_idx = SIZE_MAX;
        size_t vnv4_buf_idx = SIZE_MAX;
        size_t idx_pool_buf_idx = SIZE_MAX;
#endif
    };

    /// The planes of a layer's K/V rows for the active KV format: VRAM array, pinned mirror and row bytes
    void hk_planes(const CacheSlot& S, Q4HkLayer& L) const;
    bool hk_rows_ok() const {   // every plane's row is a multiple of 16 bytes
        const size_t kv_stride = (size_t) n_kv_ * head_dim_;
        if (codes_read()) return kv_stride % 16 == 0 && (kv_stride / 32 * 2) % 16 == 0;
        if (nvfp4_kv()) return nvfp4_row_bytes() % 16 == 0;
        return (kv_stride * 2) % 16 == 0;
    }
    /// QSA attention through the block cache for `m` rows of a call of n tokens from `pos` (`at`: the device's position while recorded)
    /// Returns false only when `overflow_out` is set on Metal (bypass/claim capacity overflowed, caller retries with fewer rows).
    bool hk_attend(CacheSlot& S, const float* q, float* out, int m, int64_t pos, int n, const long long* at,
                   const int32_t* sel_ids = nullptr, const int32_t* sel_count = nullptr,
                   const float* qg_sub = nullptr, void* q8_sub = nullptr, bool* gated_done = nullptr,
                   bool* overflow_out = nullptr,
                   const std::function<void(bool do_submit)>* after_claim = nullptr);
    /// A recorded step's K/V rows into the ring and the pinned mirror, from the device's position
    void store_hk(CacheSlot& S, int n);
    void hk_init_state();
    /// Multi-sequence shared host-KV helpers (--batch > 0 + --kv-block-cache on CUDA/HIP)
    void hk_shared_planes(const CacheSlot& S, int seq, Q4HkSharedLayer& L) const;
    void ensure_hk_host_mirror(int seq, int64_t end_rows);
    void bump_hk_epoch(int seq);
    void store_hk_seq(CacheSlot& S, int seq, const long long* at, int64_t pos, int n, const float* ks, const float* vs);
    void hk_attend_seq(CacheSlot& S, int seq, const float* q, float* out, int m, int64_t pos, int n,
                       const long long* at, const int32_t* sel_ids = nullptr, const int32_t* sel_count = nullptr);
    void start_kv_stage_dma_seq(const CacheSlot& S, int seq, int buf, int64_t row0, int m, bool wait_store);
    void attn_stream_qsa_batch(Block& B, CacheSlot& S, int seq, int64_t pos, int n, const float* q, float* out,
                               const float* idx_q = nullptr, const void* idx_pool = nullptr);
    void restore_ring_range_batch(const CacheSlot& S, int seq, int64_t r_lo, int64_t r_hi, bool sync_q4 = true);
    /// the rows a translate call can take: each may miss every block it selects
    int hk_rows_per_call() const {
        return std::max(1, std::min(kHkRows, (hk_cache() / 2 + opt_.kv_block_bypass) / (qsa_sel_cap_ / 4 + 2)));
    }
    bool hk_layer(const Block& B) const { return hostkv_on() && B.idx_block > 0; }   // the block cache serves this layer
    bool hk_recordable(const Block& B, int n) const {   // ... and a step of n rows can be part of a recorded graph
#if defined(STRATA_GPU_METAL)
        (void) B;
        (void) n;
        return false;   // Metal hybrid block cache runs CPU pread between GPU Stage 1 and Stage 2
#else
        return hk_layer(B) && n <= kHkRows && hk_ids_ != nullptr;
#endif
    }

    /// Opt-in Looped Qwen4 sidecar weights resident in VRAM (~22.8 MB for Qwen4-35B-A3B).
    struct LoopDev {
        Dev entry_norm_s, entry_norm_a;   ///< F32 [hc_dim] (+1 folded)
        Dev entry_a, entry_b;             ///< BF16 [entry_rank, 2*hc_dim], [hc_dim, entry_rank]
        struct MixerDev {
            int layer_id = -1;
            Dev norm;                     ///< F32 [hc_dim] (+1 folded)
            Dev mix_a, mix_b;             ///< BF16 [mixer_rank, hc_dim], [hc_dim, mixer_rank]
        };
        std::vector<MixerDev> mixers;
        struct PassDev {
            Dev gs_tanh, gm_eff;          ///< F32 [hc_dim]
            struct MixerGateDev {
                Dev gamma_eff, one_plus_dkappa_eff;  ///< F32 [hc_dim]
            };
            std::vector<MixerGateDev> mixer_gates;
        };
        std::vector<PassDev> passes;      ///< index p - 1 for extra pass p = 1..loop_n_pass_-1
    };

    struct KvStage {
        uint16_t*   keys = nullptr;
        uint16_t*   vals = nullptr;
        int8_t*     k_codes = nullptr;
        uint16_t*   k_scales = nullptr;
        int8_t*     v_codes = nullptr;
        uint16_t*   v_scales = nullptr;
        block_q4_0* k_q4 = nullptr;
        block_q4_0* v_q4 = nullptr;
        uint8_t*    k_nvfp4 = nullptr;
        uint8_t*    v_nvfp4 = nullptr;
    };

    bool basinkv_on() const { return opt_.basinkv; }
    /// --basinkv-qsa: BasinKV selects trunk blocks with the model's own QSA indexer instead of Quest/Sphere.
    bool basinkv_qsa_on() const { return opt_.basinkv && opt_.basinkv_qsa; }
    /// True when layer `il` uses Qwen4's own QSA indexer under BasinKV (excludes the MTP draft block `blk.40`).
    bool layer_uses_basinkv_qsa(int il) const {
        return basinkv_qsa_on() && il >= 0 && il < n_layer_ && il < (int) blocks_.size() &&
               blocks_[(size_t) il].idx_block > 0;
    }
    bool nvfp4_kv() const { return opt_.kv_format == KvFmt::kNvfp4; }
    /// The KV formats the block cache serves: Q8_0, Q4_0, K8V4 (a Q8_0 ring over Q8_0 K + Q4_0 V rows in RAM), FP16 and NVFP4
    bool hk_format() const {
        return opt_.kv_format == KvFmt::kQ8_0 || opt_.kv_format == KvFmt::kQ4_0 || opt_.kv_format == KvFmt::kK8V4 ||
               opt_.kv_format == KvFmt::kFp16 || nvfp4_kv();
    }
    size_t nvfp4_row_bytes() const { return kv_nvfp4_bytes_per_row(n_kv_, head_dim_); }
    /// Rows of the VRAM arrays that --kv-block-cache gives the block cache and its bypass (counted in opt_.kv_resident).
    int kv_cache_rows() const { return opt_.kv_block_cache > 0 ? 4 * (opt_.kv_block_cache + opt_.kv_block_bypass) : 0; }
    /// --kv-block-cache's size also while --kv-block-stage-above keeps the cache whole (opt_.kv_block_cache is 0 then)
    int hk_cache() const { return kv_staged_ ? kv_stage_cache_ : opt_.kv_block_cache; }
    int kv_ring() const {
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
        if (opt_.batch > 0 && opt_.kv_block_cache > 0) {
            return opt_.kv_resident > 0 && opt_.kv_resident < opt_.max_context ? opt_.kv_resident : 0;
        }
#endif
        const int r = opt_.kv_resident - kv_cache_rows();
        return opt_.kv_resident > 0 && opt_.kv_resident < opt_.max_context && r > 0 ? r : 0;
    }
    /// The ring the attention arrays are laid out for: --kv-block-stage-above allocates them as a ring's (per layer, and the pinned
    /// rows) though kv_ring() is 0, the plain whole-cache path, until demote_kv()
    int kv_ring_alloc() const { return kv_staged_ ? opt_.max_context : kv_ring(); }
    /// --kv-block-cache: QSA decode reads cold cells through a VRAM block cache (qwen4_hostkv.cu / Metal file-backed), not a host gather.
    bool hostkv_planned() const {   // the block cache's arrays exist (also while --kv-block-stage-above keeps the cache whole)
#if defined(STRATA_GPU_SYCL)
        return false;
#elif defined(STRATA_GPU_METAL)
        if (kv_cow_pfx_ || !kv_cow_slabs_.empty()) return false;
        return hk_cache() > 0 && kv_ring_alloc() > 0 && hk_format() && opt_.kv_format != KvFmt::kQ4_0 && opt_.kv_format != KvFmt::kK8V4;
#else
        return hk_cache() > 0 && kv_ring_alloc() > 0 && hk_format();
#endif
    }
    bool hostkv_on() const {
#if defined(STRATA_GPU_SYCL)
        return false;
#elif defined(STRATA_GPU_METAL)
        if (kv_cow_pfx_ || !kv_cow_slabs_.empty()) return false;
        return hk_cache() > 0 && kv_ring() > 0 && hk_format() && opt_.kv_format != KvFmt::kQ4_0 && opt_.kv_format != KvFmt::kK8V4;
#else
        return hk_cache() > 0 && kv_ring() > 0 && hk_format();
#endif
    }
    bool batch_hostkv_on() const noexcept {
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
        return opt_.batch > 0 && hostkv_on();
#else
        return false;
#endif
    }
    int hk_n_seq() const noexcept { return std::max(1, opt_.batch + 1); }
    int hk_cache_base() const noexcept { return hk_n_seq() * kv_ring(); }
    bool metal_file_hostkv() const {
#if defined(STRATA_GPU_METAL)
        return !kv_cow_pfx_ && kv_cow_slabs_.empty() && hostkv_planned();
#else
        return false;
#endif
    }
    int kv_stage_rows() const {
        const int r = kv_ring();
        return r > 0 ? (r < kKvStageRows ? r : kKvStageRows) : 0;
    }
    bool codes_read() const {
        return opt_.kv_format == KvFmt::kQ8_0 || opt_.kv_format == KvFmt::kQ4_0 || opt_.kv_format == KvFmt::kK8V4;
    }
    int qsa_top_blocks(int idx_block) const { return idx_block > 0 ? idx_top_k_ / idx_block : 0; }
    int qsa_dense_limit(int idx_block) const { return idx_block > 0 ? (qsa_top_blocks(idx_block) + 1) * idx_block - 1 : 0; }

    bool loop_on() const { return loop_n_pass_ > 1; }
    bool loop_needs_s_ref() const { return loop_on() && loop_cd_omega_ != 0.f && loop_cd_ref_first_; }
    int pass_of(int il) const {
        return (loop_on() && il >= loop_core_start_ && il < loop_core_end_) ? pass_ : 0;
    }
    int slot_of(int il, int pass) const {
        if (pass <= 0) return il;
        return (int) blocks_.size() + (pass - 1) * (loop_core_end_ - loop_core_start_) + (il - loop_core_start_);
    }
    CacheSlot& active_slot(int il) { return slots_[(size_t) slot_of(il, pass_of(il))]; }
    const CacheSlot& active_slot(int il) const { return slots_[(size_t) slot_of(il, pass_of(il))]; }
    int loop_carry_blocks() const;
    void upload_loop_adapter();
    void apply_loop_entry(int pass, int n);
    void apply_loop_mixer(int pass, int mi, const float* m_src, int n);
    void save_slots(int il, int pass, int64_t pos, uint8_t* dst);
    void save_ple_state_at(const Block& B, int64_t pos, uint8_t* dst);
    void save_gdn_state_at(const CacheSlot& S, uint8_t* dst);
    void save_qsa_idx_state_at(const Block& B, const CacheSlot& S, int64_t pos, uint8_t* dst);

    GrWeights load_gr(int il, const char* prefix, bool need_inject);
    Dev load_hc_norm(const TensorInfo* t, const std::string& name);
    void gr_read(const GrWeights& w, const float* r_in, float* out_mixed, void* out_xq, float* out_inj, int n,
                 void** out_xh = nullptr, bool use_cached_part_ss = false);
    void gr_read_after_write(const GrWeights& w, float* r_io, const float* block_out, const float* prev_inj,
                             float* out_mixed, void* out_xq, float* out_inj, int n,
                             const Q4GrMoeCombine* moe_combine = nullptr, void** out_xh = nullptr);
    /// A prompt batch's HC up projection and gate mean as one kernel (q4_gr_up_mean_tc): the FP32 gate is never
    /// written.  The norm before it wrote gr_inv_; false, nothing done, where it does not apply.
    /// rs / w_norm: in place of gr_inv_ and the norm's weights (--hc-fp8's path passes xn as r, and ones).
    bool gr_up_fused(const GrWeights& w, const float* r, float* out_mixed, void* out_xq, int n,
                     const float* rs = nullptr, const float* w_norm = nullptr);
    bool gr_up_fusable(const GrWeights& w, int n) const;
    bool try_gr_fused(const GrWeights& w, float* r_io, const float* block_out, const float* prev_inj,
                      float* out_mixed, void* out_xq, float* out_inj, int n,
                      const Q4GrMoeCombine* moe_combine = nullptr);
    bool try_gr_hc_fp8(const GrWeights& w, float* r_io, const float* block_out, const float* prev_inj,
                       float* out_mixed, void* out_xq, float* out_inj, int n);
#if defined(STRATA_GPU_METAL)
    bool try_gr_a10(const GrWeights& w, float* r_io, const float* block_out, const float* prev_inj,
                    float* out_mixed, void* out_xq, float* out_inj, int n, void** out_xh = nullptr,
                    bool use_cached_part_ss = false);
    bool can_sh_gu_swiglu_q8(const Layer& L, int il, int n) const;
    bool can_sh_lin_pair_wave(const Layer& L, int il, int n) const;
    bool step_parallel_wave_active(int n) const;
    bool can_moe_parallel_wave(const Layer& L, int il, int n) const;
    bool can_moe_a10(const Layer& L, int il, int n) const;
    bool a10_ffn_skips_xq(const Layer& L, int il, int n) const;
    bool launch_sh_gu_swiglu_q8(const Layer& L, int il, int n);
    void router_scores_wave(const Layer& L, int n, const void* x_h);
#endif
    // r_xn (SYCL): xn is not in memory; the gate mean makes it again from r_xn, gr_inv_ and w.norm.  r_fused (CUDA):
    // a prompt batch's up projection and gate mean as one kernel (gr_up_fused()), the norm having written gr_inv_.
    void gr_finish(const GrWeights& w, bool q_first, float* out_mixed, void* out_xq, float* out_inj, int n,
                   const float* r_xn = nullptr, const float* r_fused = nullptr,
                   bool i8m_first_ready = false, bool gr_f16_ready = false);
#if defined(STRATA_GPU_SYCL) || defined(STRATA_GPU_METAL)
    int gr_half_type(const Dev& w, int n) const;
    bool gr_no_xn(const GrWeights& w) const;
#endif
    float* gr_inv_ = nullptr;   ///< the GR norm's 1 / rms a row and stream (gr_no_xn() on SYCL/Metal, gr_up_fused() on CUDA)

    void prepare_ple(const int32_t* tokens, int n, bool async_stream, bool direct_metal = false,
                     bool upload_gpu = true);
    /// The direct PLE reader's rows of `token` at `pos`, the verify window's token at pos - pos_, asked for while
    /// the guesses after it are drafted: the reads land in the reader's row cache, and the window's own read in
    /// prepare_ple() takes them from there.  Rows only; nothing the model computes changes.
    void ple_read_ahead(int32_t token, int64_t pos);
    /// Waits for the reads ple_read_ahead() asked for (before the window's own read, and before the reader closes).
    void ple_drain_ahead();
    /// A prompt's rows read ahead (read_begins()): the chunks from ple_pr_next_ up to `to` (positions) asked for.
    void ple_prompt_issue(int64_t to);
    /// Waits for the prompt chunks that start before `end` (all of them: INT64_MAX).
    void ple_prompt_drain(int64_t end);
    /// Waits for every read ahead and forgets the prompt's (on_reset(), or a read that is not the call's).
    void ple_ahead_reset();
    /// Opt-in prompt-wide PLE dedup + single-window ascending-LBA batching + heavy-hitter cache (STRATA_PLE_GLOBAL_PREFETCH=1).
    PleHashConfig ple_hash_config() const noexcept;
    int ple_window_stride() const;
    std::unique_ptr<PleWindowJob> build_and_issue_ple_window_slice(int64_t p0, const int32_t* norm_tokens, int n,
                                                                   const std::array<int32_t, 8>& prev_ctx, int seq);
    std::unique_ptr<PleWindowJob> build_and_issue_ple_prompt_window(int64_t p0, int64_t p1);
    bool collect_ple_window(PleWindowJob& win, std::string& err);
    void maybe_issue_next_ple_window();
    void ple_global_reset(bool emit_stats);
    bool ple_ahead_active() const {
#ifdef _WIN32
        constexpr bool kIsWin = true;
#else
        constexpr bool kIsWin = false;
#endif
        return ple_ahead_for(ple_ahead_mode_, all_cached(), kIsWin);
    }
    void ple(Block& B, int n);
    void gdn(Block& B, CacheSlot& S, int n);
    void attn(Block& B, CacheSlot& S, int il, int64_t pos, int n);
    void attn_rows(Block& B, CacheSlot& S, int il, int n, bool store_only = false);
    void attn_store(Block& B, CacheSlot& S, int64_t pos, int n, bool kv_proj_done = false, bool k_rope_done = false);
    void idx_store_pool(Block& B, CacheSlot& S, int64_t pos, int n);
    bool lin_mixed(const Dev* const* ws, float* const* ys, int count, int n, const void* xh_in = nullptr);
    void start_ple_warmer();
    void stop_ple_warmer();
    size_t drop_ple_pages(size_t target_bytes = SIZE_MAX);
    void store_ring(CacheSlot& S, int64_t pos, int n, const float* ks, const float* vs);
    void attn_run_stream(Block& B, CacheSlot& S, int slot_idx, int64_t pos, int n);
    void attn_stream_dense(CacheSlot& S, int slot_idx, int64_t pos, int n, const float* q, float* out, int seq = -1);
    void attn_stream_qsa(Block& B, CacheSlot& S, int slot_idx, int64_t pos, int n, const float* q, float* out,
                         const float* idx_q = nullptr, const void* idx_pool = nullptr,
                         const float* qg_sub = nullptr, void* q8_sub = nullptr, bool* gated_done = nullptr);
    void attn_basinkv(Block& B, CacheSlot& S, int il, int64_t pos, int n);
    void attn_basinkv_exact(CacheSlot& S, int64_t pos, int n, const float* q, float* out);
    bool attn_basinkv_qsa_prefill(Block& B, CacheSlot& S, int64_t pos, int n, const float* q, float* out);
    void basin_qsa_select(Block& B, CacheSlot& S, int64_t pos, int n, int cap = -1, bool idx_q_ready = false);
    void attn_piece(const float* q, const uint16_t* kc, const uint16_t* vc, Kvq8 kq8, Kvq8 vq8, int64_t pos, int n,
                    bool whole, float* out, float* ml_out, bool fd);
    void start_kv_stage_dma(const CacheSlot& S, int buf, int64_t row0, int m, bool wait_store = false);
    void sync_hot_ring(int64_t pos);
    /// Zeroes stale K/V rows and indexer blocks at/above `pos` after restore_extra_only() (cold restore only).
    int clear_stale_kv_at_restore(int64_t pos);  // 0, or the cudaError_t that failed
    void turn_of(int64_t row, int32_t* thw) const;
    const int32_t* turns(int64_t pos, int n, int64_t* first);
    const int32_t* block_turns(int64_t pos, int n, int idx_block);
    void draft_input_q4(const int32_t* tokens, int64_t row, const float* h, int n, bool synced_metal = false);
    void validate_draft_head_options();
    void flush_df2_pending();
    void upload_df2_ring(int64_t pos0, int64_t n);
    bool load_dmtp_drafter(const std::string& dir);
    void dmtp_record_prompt_tap(const float* src_f32_dev, int slot, int64_t p0, int n);
    void flush_dmtp_pending();
    void upload_dmtp_ring(int64_t pos0, int64_t n);
    void ensure_df2_owner_for_pos(int64_t pos0);
    bool fuse_sh_gate(const Layer& L, int il, int n) const;
    bool idx_pool_fp16() const noexcept {
#if defined(STRATA_GPU_METAL)
        return opt_.metal_optimize && metal_idx_pool_fp16_enabled();
#elif !defined(STRATA_GPU_SYCL)
        return cuda_idx_pool_fp16_enabled();
#else
        return false;
#endif
    }
    static bool has_idx_pool(const CacheSlot& S) noexcept {
        return S.idx_pool != nullptr || S.idx_pool_f16 != nullptr;
    }
    static void* idx_pool_ptr(const CacheSlot& S) noexcept {
        return S.idx_pool_f16 ? static_cast<void*>(S.idx_pool_f16) : static_cast<void*>(S.idx_pool);
    }
    size_t idx_pool_block_bytes() const noexcept {
        return (size_t) idx_dim_ * (idx_pool_fp16() ? sizeof(uint16_t) : sizeof(float));
    }
    void idx_store_pool_raw(const float* idx_kraw, const float* w_k_norm, float* idx_raw_ring, void* idx_pool,
                            int idx_block, int64_t pos, int64_t turn0, int rows,
                            const long long* at = nullptr, const int32_t* block_axes = nullptr
#if defined(STRATA_GPU_METAL)
                            , int32_t pfx_blocks = 0
#endif
                            ) const;
    void qsa_score_pool(const float* idx_q, const void* pool_base, float* score, int score_stride,
                        int max_blocks, int idx_block, int64_t pos, int rows, const long long* at = nullptr
#if defined(STRATA_GPU_METAL)
                        , const QsaKv2Seg* pfx = nullptr, bool uniform_committed = false
#endif
                        ) const;
#if defined(STRATA_GPU_METAL)
    static bool metal_idx_pool_fp16_enabled() noexcept;
    static bool metal_kv_cold_interleave_enabled() noexcept;
    static bool metal_gpu_ple_enabled() noexcept;
    static bool metal_mtp_chain_enabled() noexcept;
    static int metal_mtp_chain_k() noexcept;
    static bool metal_df2_fuse_next_enabled() noexcept;
    static bool kv_cow_env_enabled() noexcept;
    static int metal_kv_cold_io_threads() noexcept;
    static bool metal_qsa_hk_qkv_overlap_enabled() noexcept;
    bool kv_cow_eligible_at_alloc() const noexcept;
    int64_t uniform_qsa_idx_block() const noexcept;
    QsaKv2Seg kv2seg_of(int seq, const CacheSlot& S) const noexcept;
    static const QsaKv2Seg* kv2seg_ptr(const QsaKv2Seg& seg) noexcept { return seg.pfx_len > 0 ? &seg : nullptr; }
    void drop_qwen4_metal_graphs();
#endif

    std::vector<Block> blocks_;
    std::vector<CacheSlot> slots_;
    std::vector<bool> rec_layers_;
    std::vector<int> compress_ratios_;
    GrWeights out_hc_;
    GrWeights d_hc_head_;

    // Hyper-connection geometry
    int hc_ = 4, hc_lr_ = 256, hc_dim_ = 0;

    // Attention & QSA indexer geometry
    int n_head_ = 0, n_kv_ = 0, head_dim_ = 0, n_rot_ = 0;
    float theta_scale_ = 0.f, attn_scale_ = 0.f;
    int sections_ = 1;
    int idx_heads_ = 0, idx_dim_ = 0, idx_top_k_ = 0;
    int qsa_sel_cap_ = 0;

    // GDN geometry
    int s_dim_ = 0, k_heads_ = 0, v_heads_ = 0, d_inner_ = 0, conv_dim_ = 0;
    int n_gdn_ = 0, n_attn_ = 0, n_qsa_ = 0;
    int n_gdn_slots_ = 0, n_attn_slots_ = 0, n_qsa_slots_ = 0;
    size_t kv_rs_ = 0;
    int8_t* kv_codes_slab_ = nullptr;    ///< the Q8_0 ring==0 slab of all layers' codes (kv_rs_ bytes a row)
    uint16_t* kv_scales_slab_ = nullptr; ///< its matching scales slab
    size_t extra_bytes_ = 0;
    size_t ple_extra_off_ = 0;
    size_t ple_logical_off_ = 0;
    bool gdn_state_bf16_ = false;
    GdnMmaControl gdn_mma_;
    int chunk_ = 1;

    // PLE geometry & host mmap table
    bool has_ple_ = false;
    int ple_layer_ = -1;
    int ple_ngram_ = 3, ple_per_gram_ = 8, ple_n_heads_ = 0, ple_head_dim_ = 0, ple_dim_ = 0;
    int ple_conv_k_ = 4, ple_dil_ = 3, ple_hist_len_ = 9;
    int32_t ple_eos_ = 0, ple_img_ = 0;
    std::vector<uint64_t> ple_mult_, ple_offsets_, ple_vocab_sizes_;
    const uint8_t* ple_table_ = nullptr;   ///< the mapped table, only when the rows are not read from disk
    uint32_t ple_type_ = 0;
    size_t ple_row_bytes_ = 0;
    uint64_t ple_table_rows_ = 0;
    size_t ple_table_bytes_ = 0;   ///< the table's bytes in its file
    uint8_t* h_ple_raw_ = nullptr;   ///< pinned [rows_, ple_n_heads_ * ple_row_bytes_] of rows the reader collected
    std::unique_ptr<strata::GgufFile> ple_gg_;   ///< external PLE table GGUF (--ple-gguf); null when read from gg_
    size_t ple_gg_bytes_ = 0;                    ///< file_size() of ple_gg_ (0 when null)
    size_t gg_shadowed_ple_bytes_ = 0;           ///< unused per_layer_token_embd bytes inside gg_ when --ple-gguf overrides it
    static constexpr int kPleAhead = 8;                          ///< a window's tokens read ahead at most
    std::vector<uint8_t> ple_ahead_raw_;                         ///< kPleAhead tokens' rows, the reads' landing place
    strata::ngram::PleReader::Ticket ple_ahead_tk_[kPleAhead];   ///< the reads ple_read_ahead() has out
    int32_t ple_ahead_tok_[kPleAhead] = {};                      ///< the window's tokens read ahead, from pos_
    int ple_ahead_n_ = 0;                                        ///< tickets out
    int ple_ahead_next_ = 0;                                     ///< the window's next token to read ahead
    int ple_ahead_mode_ = 0;                                     ///< STRATA_QWEN4_PLE_AHEAD: -1=off, 0=auto, +1=on
    struct PleChunk {
        int64_t p0 = 0;                           ///< its first position
        strata::ngram::PleReader::Ticket tk;
        std::vector<uint8_t> raw;                 ///< the reads' landing place
    };
    static constexpr int kPleChunk = 1024;        ///< a prompt's tokens a chunk of reads (read_begins())
    static constexpr int kPleAheadToks = 4096;    ///< a prompt's tokens asked for ahead of the call being read
    std::deque<PleChunk> ple_pr_;                 ///< a prompt's chunks asked for and not yet waited for (a deque: the
                                                  ///< reader writes into their `raw` while more are added)
    std::vector<int32_t> ple_pr_tok_;             ///< the read's tokens (images as ple_img_), from ple_pr_pos0_
    int64_t ple_pr_pos0_ = 0, ple_pr_next_ = 0;   ///< the read's first position, and the next one to ask for
    int ple_pr_seq_ = -1;                         ///< the sequence the read is for (bound_ at read_begins())
    std::unordered_set<uint32_t> ple_pr_asked_;   ///< the rows the read's chunks asked for (each asked once a read)
    bool ple_global_prefetch_enabled_ = false;    ///< opt-in STRATA_PLE_GLOBAL_PREFETCH=1 (default ON on <= 18 GiB Metal --ple-direct)
    int ple_prompt_hot_mib_ = kPleDefaultPromptHotMib;   ///< STRATA_PLE_PROMPT_HOT_MIB (0..512, default 32)
    PleGlobalPrefetchState ple_global_;           ///< prompt-wide PLE window jobs & hot cache (destroyed AFTER ple_reader_)
    /// Last of the PLE members, so that it is destroyed first: its I/O thread stops before the landing places above
    /// (ple_ahead_raw_, ple_pr_, ple_global_) are freed.
    std::unique_ptr<strata::ngram::PleReader> ple_reader_;   ///< rows straight from disk (--ple-direct); null when mapped
    bool ple_direct_ = false;        ///< the reader is open; ple_table_ stays null with it
    void* head2_ = nullptr;          ///< the output matrix's 2-bit copy for the draft block's guesses (pick_guess())
    void* head2_scratch_ = nullptr;
    int head2_rows_ = 0;
#if !defined(STRATA_GPU_METAL)
    Q4BitplaneHead* lm_head_sm120_ = nullptr;   ///< opt-in 4-bit bit-plane LM head (STRATA_POLY_LM_HEAD_SM120=1)
#endif
    std::string draft_vocab_file_;   ///< opt-in curated draft vocabulary path (--draft-vocab-file / STRATA_QWEN4_DRAFT_VOCAB_FILE)
    std::vector<int32_t> draft_vocab_ids_;   ///< validated int32 token IDs from draft_vocab_file_ (empty = off)
    bool draft_head_q4_ = false;     ///< opt-in 4-bit (Q4_0) draft LM head (--draft-head-q4 / STRATA_QWEN4_DRAFT_HEAD_Q4=1)
    int32_t* mtp_dvocab_ = nullptr;  ///< device token-id remap table for curated MTP draft vocab
    void* mtp_head_q4_ = nullptr;    ///< planar Q4_0 copy of MTP draft head
    void* mtp_head_q4_act_ = nullptr;///< planar Q8_0 activation scratch for MTP Q4_0 draft head
    void* mtp_head_sub_ = nullptr;   ///< gathered fallback for formats/backends without indexed row reads
    int mtp_head_rows_ = 0;          ///< active row count for the optional draft head
    std::vector<std::array<int32_t, kPleRing>> ple_ring_;
    std::vector<int64_t> ple_idx_;
    float* h_ple_emb_ = nullptr;   ///< pinned [rows_, ple_dim_]
    void* ple_stream_ = nullptr;
    void* ev_ple_ = nullptr;
    void* ev_ple_used_ = nullptr;   ///< #573: recorded on st_ after ple_emb_/d_ple_ctx_ read; waited on by ple_stream_ before overwrite
    bool ple_used_recorded_ = false;
    bool ple_graph_used_ = false;
    int ple_prepared_rows_ = 0;
    bool ple_inflight_ = false;
    bool ple_wait_needed_ = false;
    bool gr_deferred_write_ = false;
    bool gr_deferred_moe_combine_ = false;
    const float* gr_deferred_inj_ptr_ = nullptr;
    bool gr_part_ss_valid_ = false;
    int gr_part_ss_rows_ = 0;
    int sh_gu_mode_ = 0;               // 0=none, 1=sh_q8_ ready (fused ids_gu_swiglu), 2=g_/u_ ready (lin_pair)
    void* attn_xh_ = nullptr;          // cached FP16 xn_ passed from gr_a10(hc_attn) to gdn()/attn()
    bool attn_xq_skipped_ = false;     // true when hc_attn skipped Q8_1 quantization for dense_a10 / dense_simt_k8
    void* ffn_xh_ = nullptr;           // cached FP16 xn_ passed from gr_a10(hc_ffn) / Wave 1 (sh_gu) to Wave 3 (moe_a10_gu)
    bool ffn_xq_skipped_ = false;      // true when gr_read_after_write(hc_ffn) skipped Q8_1 quantization for moe_a10
    bool all_layers_moe_combine_ok_ = false;
    PleWarmer ple_warmer_;
    std::unique_ptr<Workers> ple_workers_;   ///< PLE row-gather pool: faults the table at a higher queue depth
    int prev_b6_rows_ = -1;

    // Image rotary axes
    int32_t* axes_ = nullptr;
    int32_t* blk_axes_ = nullptr;
    std::vector<int32_t> h_axes_, h_blk_axes_;
    int32_t* h_axes_pin_[2] = {nullptr, nullptr};
    int32_t* h_blk_axes_pin_[2] = {nullptr, nullptr};
    void* ev_axes_[2] = {nullptr, nullptr};
    void* ev_blk_axes_[2] = {nullptr, nullptr};
    bool ev_axes_armed_[2] = {false, false};
    bool ev_blk_axes_armed_[2] = {false, false};
    int axes_slot_ = 0;
    int blk_axes_slot_ = 0;
    int64_t axes_pos_ = -1;
    int axes_n_ = 0;
    uint64_t axes_set_ = 0;

    // Device scratch
    float *gr_xn_ = nullptr, *gr_lo_inj_ = nullptr, *gr_lo_ = nullptr, *gr_gate_ = nullptr;
    float *gr_inj_attn_ = nullptr, *gr_inj_ffn_ = nullptr, *gr_inj_def_ = nullptr, *d_def_ = nullptr;
    uint16_t* gr_lob_ = nullptr;    ///< a prompt batch's HC read: silu's rows in BF16 for q4_gr_up_mean_tc
    uint16_t* gr_wup_ = nullptr;    ///< ... the up projection in BF16 (dequant_bf16 a call)
    float *gr_one_rs_ = nullptr, *gr_one_w_ = nullptr;   ///< ones, for gr_up_fused() after --hc-fp8's norm
    unsigned* gr_q8_cnt_ = nullptr;
    unsigned* hip_gdn_pair_cnt_ = nullptr;
    int hip_routed_layer_ = -1;
    int hip_routed_rows_ = 0;
    void* gr_lo_q8_ = nullptr;
    float *gr_fused_part_ = nullptr, *gr_fused_ssg_ = nullptr;
    float* hc_fp8_part_ = nullptr;
    unsigned* hc_fp8_cnt_ = nullptr;
    void* hc_fp8_lo_q8_ = nullptr;
    void* sh_q8_ = nullptr;
    float* sh_fo_ = nullptr;
    const void** d_sh_tables_ = nullptr;
    int32_t* d_sh_zero_ids_ = nullptr;
    float *ple_emb_ = nullptr, *ple_k_ = nullptr, *ple_v_ = nullptr, *ple_gated_ = nullptr, *ple_conv_in_ = nullptr;
    float *qkv_gate_ = nullptr, *proj_ = nullptr, *qkv_ = nullptr, *z_ = nullptr;
    float *beta_alpha_ = nullptr, *alpha_ = nullptr, *beta_ = nullptr, *gated_ = nullptr;
    float *qg_ = nullptr, *q_ = nullptr, *kraw_ = nullptr, *k_ = nullptr, *v_ = nullptr, *att_ = nullptr;
    float *idx_qraw_ = nullptr, *idx_q_ = nullptr, *idx_kraw_ = nullptr;
    int32_t *qsa_sel_ids_ = nullptr, *qsa_sel_count_ = nullptr;
    float *score_ = nullptr, *awork_ = nullptr, *q8w_ = nullptr, *sg_ = nullptr;
    float* cache_b_ = nullptr;   ///< --cache-bias: each layer's pick bias for the card (slots_moved())
    float* prefill_cache_b_ = nullptr;   ///< --prefill-cache-bias: each layer's pick bias for short prefill (slots_moved())
    size_t score_floats_ = 0, work_halves_ = 0;
    bool fattn_ = false, fdec_ = false;
    int64_t fdec_from_ = 0;

    // --kv-resident streaming state
    KvStage kv_stage_[2];
    void* kv_stream_ = nullptr;
    void* kv_ev_[2] = {nullptr, nullptr};
    void* kv_use_ev_[2] = {nullptr, nullptr};
    void* kv_store_ev_ = nullptr;
    int prefetched_il_ = -1;
    int prefetched_m_ = 0;
    float* part_out_ = nullptr;
    float* part_ml_ = nullptr;
    block_q4_0* q4_stage_k_ = nullptr;
    block_q4_0* q4_stage_v_ = nullptr;
    int q4_stage_srows_ = 0;
    int32_t* h_sel_ids_ = nullptr;
    // --kv-block-cache (hostkv_on()): shared scratch of q4_hk_translate(), the translated ids, and the last call's counters
    Q4HkScratch hk_scratch_;
    long long* hk_at_off_ = nullptr;     ///< device positions of the later pieces of a recorded call that the cache takes in pieces
    int32_t* hk_ids_ = nullptr;          ///< [kHkRows * qsa_sel_cap_]
    std::vector<uint8_t> hk_ready_seq_;  ///< per-sequence flag: S.hk_ent has been emptied since seq_alloc()
    bool hk_counters_init_ = false;      ///< shared hk_scratch_.counters clock initialized to 1 once
    bool hk_shared_cleared_ = false;     ///< batch host-KV: shared S.hk_ent tables zeroed once
    HkChunkedMirror hk_mirror_;          ///< batch host-KV: lazy 8192-row chunked pinned host mirrors per (seq, slot, plane)
    HkEpochTable hk_epochs_;             ///< batch host-KV: monotonic per-sequence epoch tags (1..4095)
    uint32_t* d_seq_epoch_ = nullptr;    ///< batch host-KV: fixed-address device epoch array [n_seq] (graph-safe)
    bool hk_ready_cur() const noexcept {
        return bound_ >= 0 && (size_t) bound_ < hk_ready_seq_.size() && hk_ready_seq_[(size_t) bound_] != 0;
    }
    static constexpr int kHkRows = 32;
    // A window of guessed tokens writes its rows into the ring before it is checked; the ones that are turned down leave
    // the oldest cells of the ring overwritten. The cells that close to the ring's old end come from the pinned rows.
    static constexpr int kHkSlack = 64;                         ///< cells at the ring's old end that are read from the pinned rows (the engine's windows are at most 8)
    void hk_clear_all();                                       ///< empties every layer's cache
#if defined(STRATA_GPU_METAL)
    // Unlinked sparse temp file backing cold KV rows on Metal (0 anonymous RSS, 0 GPU residency; clean UBC page cache
    // with F_RDAHEAD=0 by default, or opt-in F_NOCACHE=1 via STRATA_METAL_KV_COLD_NOCACHE=1; compact row-interleaved
    // [K_row, V_row] layout + 16 KiB VM-page gap coalescing controlled by STRATA_METAL_KV_COLD_INTERLEAVE).
    int kv_cold_fd_ = -1;
    bool kv_cold_nocache_ = false;
    mutable bool kv_cold_dirty_fsync_ = false;
    int n_kv_cold_layers_ = 0;
    KvColdLayout kv_cold_layout_;
    int64_t kv_cold_file_bytes_ = 0;
    std::unique_ptr<KvColdIoPool> hk_io_pool_;
    int hk_io_pool_threads_ = 0;
    void kv_cold_open(int n_layers);
    void kv_cold_close() noexcept;
    int64_t kv_cold_offset(int cold_layer_idx, int plane, int64_t row) const noexcept;
    void kv_cold_pread(void* dst, size_t len, int64_t off) const;
    void kv_cold_pwrite(const void* src, size_t len, int64_t off) const;
    void kv_cold_read_interleaved(int cold_layer_idx, int64_t row0, int64_t n_rows,
                                  uint8_t* const* plane_dst) const;
    void kv_cold_write_interleaved(int cold_layer_idx, int64_t row0, int64_t n_rows,
                                   const uint8_t* const* plane_src) const;
    void kv_cold_flush_slot(CacheSlot& S, bool already_synced = false);
    void kv_cold_flush_all(bool already_synced = false);
    void kv_cold_restore_ring_range(const CacheSlot& S, int64_t r_lo, int64_t r_hi) const;
    void kv_cold_zero_rows(const CacheSlot& S, int64_t from, int64_t to) const;
#endif
    int32_t* h_sel_count_ = nullptr;
    void* h_qsa_k_ = nullptr;
    void* h_qsa_v_ = nullptr;
    void* h_qsa_ks_ = nullptr;
    void* h_qsa_vs_ = nullptr;
    // --kv-resident / --kv-block-cache (CUDA, and HIP on a 32-lane card for --kv-block-cache): a prompt read's QSA
    // layers past the VRAM ring gather the cells their tokens select, each once per layer and call, into staging arrays
    // a row a cell, from the ring where it still holds them and from pinned RAM through its device mapping, all on the
    // card, and attend a chunk of tokens at once.  The arrays are VRAM the expert cache lends the read (lend_map()).
    // A row is up to four planes (qsa_plane_bytes(): K, K scales, V, V scales; FP16 and NVFP4 have no scale planes),
    // as the ring holds it: Q4_0 rows from RAM become Q8_0.
    Mapped qsa_gm_[4];
    uint32_t* qsa_stamp_ = nullptr;
    uint32_t qsa_epoch_ = 0;
    bool qsa_gather_on() const;
    mutable int qsa_warp_ = 0;   ///< HIP: the card's warp size (0 = not asked yet, -1 = unknown)
    size_t qsa_plane_bytes(int plane) const;
    size_t qsa_row_bytes() const { return qsa_plane_bytes(0) + qsa_plane_bytes(1) + qsa_plane_bytes(2) + qsa_plane_bytes(3); }
    bool qsa_host_rows(const CacheSlot& S) const { return S.h_k_codes || S.h_k_q4 || S.h_keys || S.h_k_nvfp4; }
    bool qsa_gather_rows(int64_t cells);
    bool qsa_gather_fits(int64_t cells) const;
    // ... and the other calls past the ring (a token's, a window's): each token's cells into rows of their own
    // (qsa_slot_ tokens at a time), qsa_slot_ids_ the attend's ids.
    uint8_t* qsa_slot_buf_[4] = {};   ///< by plane
    int32_t* qsa_slot_ids_ = nullptr;
    int qsa_slot_ = 0;
    // A streamed QSA layer's cache of cells older than the ring that its tokens read from RAM (q4_qsa_gather_slots()),
    // so that a step reads from RAM only the cells no earlier step did: qsa_mc_rows_ rows a layer (by slot of slots_;
    // 4096).  Cells below qsa_mc_hi_ may be in it; a rewind below that clears it.
    struct QsaCache {
        uint8_t* buf[4] = {};   ///< by plane
        int32_t* cell_slot = nullptr;
        int32_t* slot_cell = nullptr;
    };
    std::vector<QsaCache> qsa_mc_;
    uint32_t* qsa_mc_ctr_ = nullptr;   ///< [2 * slots]: each layer's clock and the call's count of cells added
    int qsa_mc_rows_ = 0;
    int64_t qsa_mc_hi_ = 0;
    int qsa_mc_seq_ = -1;
    void qsa_mc_clear();

    // Opt-in BasinKV per-sequence sparse KV-cache offload & lookahead prefetch (--basinkv)
    std::shared_ptr<BasinKvBlockStore> basin_store_;   ///< --basinkv-pool-mib: the shared cold-block pool, else null
    // --basinkv-pool-mib + --basinkv-qsa: the trunk QSA pooled block keys of each CoW prefix snapshot, which live
    // outside BasinKV (S.idx_pool), keyed by the store's snapshot id
    struct QsaCowLayer {
        size_t slot = 0;           ///< index into slots_
        int idx_block = 0;
        std::vector<uint8_t> keys; ///< blocks [0, prefix_len / idx_block) of S.idx_pool
    };
    struct QsaCowSnapshot {
        int64_t prefix_len = 0;
        std::vector<QsaCowLayer> layers;
        size_t bytes = 0;
    };
    std::unordered_map<uint64_t, QsaCowSnapshot> qsa_cow_snaps_;
    void prune_qsa_cow_orphans();   ///< drops the keys of snapshots the store no longer has
    std::vector<std::unique_ptr<BasinKvPool>> basinkvs_;
    BasinKvPool* basinkv_of(int seq) const noexcept {
        return (seq >= 0 && (size_t) seq < basinkvs_.size()) ? basinkvs_[(size_t) seq].get() : nullptr;
    }
    BasinKvPool* basinkv_cur() const noexcept { return basinkv_of(bound()); }
    uint16_t* basin_stage_k_ = nullptr;
    uint16_t* basin_stage_v_ = nullptr;
    int basin_stage_rows_ = 0;
    bool in_keep_replay_ = false;
    // --basinkv-qsa: block selection from the model's own QSA indexer (trunk layers only; per-layer reduced score
    // planes live inside BasinKvPool so background selection across layers never aliases)
    float* basin_qsa_buf_ = nullptr;   ///< [max_context / min_idx_block] one QSA score per index block, device (st_ only)
    int basin_bscore_blocks_ = 0;
    float* basin_qsa_probe_q_ = nullptr;       ///< [8, idx_heads_, idx_dim_] opt-in QSA-sparse BasinKV prefill probes
    float* basin_qsa_probe_scores_ = nullptr;  ///< [8, max_qsa_blocks] opt-in QSA-sparse BasinKV prefill scores
    int32_t* basin_qsa_sel_blks_ = nullptr;    ///< [basin_stage_rows_ / block_size] selected past block IDs (device)
    int32_t* h_basin_qsa_sel_blks_ = nullptr;  ///< pinned staging buffer for basin_qsa_sel_blks_ H2D (#573)
    int basin_qsa_sel_blks_cap_ = 0;
    int basin_qsa_max_blocks_ = 0;

    // Optional external DFlash2 speculative block drafter (--draft-model / --dflash2)
    std::unique_ptr<DFlash2Drafter> df2_;
    std::vector<int> df2_tap_slot_;
    bool df2_tap_block_input_ = false;
    float* h_df2_ring_ = nullptr;
    float* d_df2_ring_ = nullptr;   ///< Metal UMA device pointer aliasing h_df2_ring_ (0 extra RAM)
    static bool compact_idx_save_enabled() noexcept;
    bool compact_idx_slot(const Block& B) const noexcept;
    bool any_compact_idx_slot() const noexcept;
    float* d_df2_stage_ = nullptr;
    float* d_df2_backup_ = nullptr;
    void* ev_df2_tap_ = nullptr;
    int64_t df2_pending_pos0_ = 0;
    int df2_pending_n_ = 0;
    int64_t df2_early_pos0_ = 0;
    int df2_early_n_ = 0;
    int64_t df2_fused_pos0_ = 0;
    int df2_fused_n_ = 0;
    int df2_row_off_ = 0;
    bool df2_early_commit_ = false;
    bool df2_l36_ev_ready_ = false;
    bool df2_in_replay_ = false;
    bool df2_ring_dirty_ = false;
    int64_t prompt_end_hint_ = -1;
    int64_t df2_ring_start_ = -1;
    int64_t df2_ring_end_ = 0;
    int64_t dmtp_ring_start_ = -1;
    int64_t dmtp_ring_end_ = 0;
    int df2_owner_seq_ = -1;        ///< Hybrid DFlash2: seq owning df2_'s KV ring (-1 = unowned)
    int64_t df2_synced_pos_ = -1;   ///< Hybrid DFlash2: pos through which owner seq's taps are synced (-1 = stale)
    int64_t df2_warm_tokens_ = 0;   ///< Hybrid DFlash2: contiguous warm context tokens in df2_'s ring

#if defined(STRATA_GPU_METAL)
    static constexpr int kDf2MultiTapRows = 32;
    struct Df2SlotState {
        int64_t synced_pos = -1;
        int64_t warm_tokens = 0;
        int pending_row0 = 0;
        int pending_n = 0;
        int64_t pending_pos0 = 0;
        bool pending_from_multi = false;
    };
    bool df2_multi_on_ = false;
    float* d_df2_multi_taps_ = nullptr;
    void* ev_df2_multi_tap_ = nullptr;
    std::vector<Df2SlotState> df2_slots_;
    int df2_landing_owner_ = -1;
    void ensure_df2_slot_for_pos(int seq, int64_t pos0);
    void flush_df2_landing(int only_seq = -1);
    void flush_df2_multi_taps(int only_seq = -1);
    void on_before_step_multi() override;
    void on_keep_step_multi(const int* seqs, const int64_t* pos0, const int* first,
                            const int* kept, const int* rows, int n_seqs) override;

    // Concurrent multi-sequence DFlash2 state (opt-in STRATA_POLY_BATCH_DF2=1 on Metal, all-cached opt_.batch > 0).
    struct Df2SeqState {
        int64_t synced_pos = -1;
        int64_t warm_tokens = 0;
        int64_t pending_pos0 = 0;
        int pending_n = 0;
        int pending_row_off = 0;
        bool pending_from_batch = false;
    };
    std::vector<Df2SeqState> df2_seqs_;
    float* df2_batch_landing_ = nullptr;
    struct CoDf2Entry {
        int seq = -1;
        int64_t start_pos = 0;
        int64_t end_pos = 0;
        int64_t keep_start = 0;
        int64_t keep_n = 0;
        size_t row_base = 0;
    };
    std::vector<CoDf2Entry> co_df2_seqs_;
    float* co_df2_h_buf_ = nullptr;
    float* co_df2_d_buf_ = nullptr;
    float* co_df2_dev_buf_ = nullptr;
    size_t co_df2_dev_cap_rows_ = 0;
    bool co_df2_active_ = false;
    bool co_df2_deferred_upload_ = false;
    bool df2_step_capture_ = false;
    bool df2_tap_ev_pre_recorded_ = false;
    struct BatchEarlyCommitState {
        bool active = false;
        int n = 0;
        int seqs[DFlash2Drafter::kMaxBatchReqs] = {};
        int64_t pos0[DFlash2Drafter::kMaxBatchReqs] = {};
        int counts[DFlash2Drafter::kMaxBatchReqs] = {};
    } df2_batch_early_{};
    static bool bco_df2_taps_enabled() noexcept;
    static int64_t bco_df2_tail_len() noexcept;
    static bool metal_solo_df2_chain_enabled() noexcept;
    static bool pack_qsa_par_enabled() noexcept;
    static bool batch_df2_enabled() noexcept;
    static bool df2_batch_early_commit_enabled() noexcept;
    static bool batch_mini_tree_enabled() noexcept;
    static int batch_mini_tree_m_env() noexcept;
    static int batch_mini_tree_width_env() noexcept;
    bool metal_win_batch_df2_active() const;
    void invalidate_df2_batch_early();
    void ensure_df2_seqs();
    void ensure_win_df2_slot_for_pos(int s, int64_t pos0);
    void flush_df2_seq_pending(int s);
    void flush_df2_all_pending(bool only_solo, bool only_batch);
    void upload_df2_ring_slot(int s, int64_t pos0, int64_t n);
    void record_co_read_df2_tap(int seq, int64_t p0, int m, int tap_slot, const float* src, bool is_hc_mean);
    void release_co_df2_buf();
    void free_co_df2_dev_buf();
    void launch_co_df2_deferred_async();
#endif
    // Opt-in DMTP speculative drafter (STRATA_POLY_DMTP_DIR, co-loaded with native MTP)
    static constexpr int kDmtpStageRows = 256;
    static constexpr int kDmtpUploadRows = 64;
    std::unique_ptr<DmtpDrafter> dmtp_;
    std::vector<int> dmtp_next_tap_slot_;   ///< il -> tap slot (for tap_layer + 1 < n_layer_)
    int dmtp_l39_slot_ = -1;                ///< tap slot for final output_hc (tap_layer == n_layer_ - 1)
    float* d_dmtp_h_mtp_ = nullptr;         ///< device [n_embd_] pre-head MTP hidden state
    Likeliest* d_dmtp_t1_ = nullptr;        ///< device Likeliest {token, prob} for T1
    float* d_dmtp_backup_ = nullptr;        ///< device backup of landing() across keep() replay
    uint16_t* d_dmtp_bf16_stage_ = nullptr; ///< device [kDmtpStageRows, n_embd_] BF16 prompt tap conversion buffer
    uint16_t* d_dmtp_bf16_upload_ = nullptr;///< device [kDmtpUploadRows, n_taps * n_embd_] BF16 upload staging
    std::vector<uint16_t> h_dmtp_ring_;     ///< lazy host BF16 ring [dmtp_ring_cap_, n_taps * n_embd_]
    int64_t dmtp_ring_cap_ = 0;
    void* ev_dmtp_tap_ = nullptr;
    void* ev_mtp_done_ = nullptr;
    int64_t dmtp_pending_pos0_ = 0;
    int dmtp_pending_n_ = 0;
    int64_t dmtp_early_pos0_ = 0;
    int dmtp_early_n_ = 0;
    int64_t dmtp_win_pos0_ = 0;
    int dmtp_win_n_ = 0;
    int dmtp_row_off_ = 0;
    bool dmtp_early_commit_ = false;
    bool dmtp_in_replay_ = false;
    bool dmtp_ring_dirty_ = false;
    bool dmtp_in_window_out_ = false;
    int dmtp_conf_cut_mode_ = 1;            ///< STRATA_POLY_DMTP_CONF_CUT=0|1|auto (default 1: 0.65x cutoff)
    DmtpConfAdapt dmtp_conf_adapt_;
    int32_t dmtp_last_anchor_ = -1;
    int dmtp_last_offered_ = 0;
    int32_t dmtp_last_toks_[DmtpDrafter::kMaxDrafts] = {};
    float dmtp_last_probs_[DmtpDrafter::kMaxDrafts] = {};

    // Shared by the CUDA/HIP and Metal-test-host builds of qwen4.cpp (the
    // definition is unguarded), unlike the screen/MEGA_GRAPH state below.
    bool mat_uses_q8_1(const Dev& d, int n) const noexcept;
#if defined(STRATA_GPU_METAL)
    bool a10_can_fuse_list(const Dev* const* ws, int count, int n) const noexcept;
    bool a10_attn_skips_xq(const Block& B, int n) const noexcept;
#endif

#if !defined(STRATA_GPU_METAL)
    // W2-A: single shared 2-bit DraftHeadScreen table (shared across MTP, DMTP, and DFlash2 — 0 duplicate VRAM)
    // plus MTP Leviathan top-16 sampler scratch and opt-in STRATA_POLY_MEGA_GRAPH=1 verify->draft event chaining.
    void repack_q8_planes();
    bool ensure_shared_draft_screen(int64_t n_rows);
    void ensure_mtp_leviathan_scratch();
    void* shared_screen_table_ = nullptr;
    int32_t* shared_screen_dvocab_ = nullptr;
    int64_t shared_screen_rows_ = 0;
    bool mtp_screen_active_ = false;
    void* mtp_screen_scratch_ = nullptr;
    float* mtp_top_val_ = nullptr;
    int32_t* mtp_top_tok_ = nullptr;
    void* mtp_topk_scratch_ = nullptr;
    int32_t* d_mtp_q_ids_ = nullptr;
    float* d_mtp_q_p_ = nullptr;
    int32_t* h_mtp_q_ids_ = nullptr;
    float* h_mtp_q_p_ = nullptr;
    int mtp_draw_slot_ = 0;
    bool mtp_drew_stochastic_ = false;
    int64_t mtp_logits_rows_ = 0;
    bool mega_graph_ = false;
    void* d_tok_embd_ = nullptr;
    int32_t* h_tok_one_ = nullptr;
    int32_t* d_tok_one_ = nullptr;
    void* ev_mega_verify_ = nullptr;
    bool df2_mega_inflight_ = false;
    QsaSegSlot* d_seg_slots_ = nullptr;
    int seg_slot_stride_ = 0;
#endif
    bool ro_verify_en_ = true;
    bool ro_verify_explicit_ = false;
    int gdn_ro_count_ = 0;
    int gdn_ro_max_rows_ = 0;
    bool batch_ro_step_logged_ = false;
    float* gdn_ro_buf_ = nullptr;
    Q4GdnRoLayer* d_gdn_ro_ = nullptr;
    std::vector<Q4GdnRoLayer> h_gdn_ro_;
#if defined(STRATA_GPU_METAL)
    std::vector<Q4GdnRoSeqLayer> h_gdn_ro_seq_;
    bool ro_verify_seqs_active(int total_rows) const override;
    void commit_ro_verify_seqs(const int* seqs, const int* first, const int* keep, int n_seqs) override;
#endif
    float* ple_ro_in_ = nullptr;
#if !defined(STRATA_GPU_SYCL)   // SYCL: no tree verify yet
    void refresh_kv_compact_table();
    bool tree_en_ = false;
    bool tree_force_ = false;
    float tree_temp_ = 1.0f;
    float tree_decay_ = 0.96f;
    int tree_width_ = 4;
    int64_t tree_dense_limit_ = 0;
    PolyTreeSpec* d_tree_ = nullptr;
    PolyTreeSpec* h_tree_pin_ = nullptr;
    Q4KvCompactLayer* d_kv_compact_ = nullptr;
    std::vector<Q4KvCompactLayer> kv_compact_host_;
    int kv_compact_count_ = 0;
    float* qsa_ro_kraw_ = nullptr;
    float* qsa_tree_spec_pool_ = nullptr;
    int qsa_max_idx_block_ = 0;
    int qsa_ro_count_ = 0;
    int qsa_ro_max_rows_ = 8;
    PolyTreeSpec* d_batch_trees_ = nullptr;
    long long* d_kv_at_ = nullptr;
    std::vector<PolyTreeSpec> batch_tree_hosts_;
#if defined(STRATA_GPU_METAL)
    bool tree16_en_ = false;
    bool tree16_layers_ok_ = false;
    bool tree16_has_dense_only_attn_ = false;
    int tree16_max_nodes_ = 0;
    int tree16_width_ = 3;
    float tree16_temp_ = 1.0f;
    float tree16_decay_ = 0.96f;
    PolyTreeSpec16* d_tree16_ = nullptr;
    PolyTreeSpec16* h_tree16_pin_ = nullptr;
    long long* d_tree_at_ = nullptr;
    void stash_tree16_idx_kraw(const Block& B, const CacheSlot& S, bool use_qsa, int64_t pos, int64_t first,
                               int n, const long long* at);
#endif
#endif
    bool bells_on_ = false;
    bool all_card_routed_ = false;        ///< opt-in STRATA_QWEN4_BELL=1: GPU doorbell for partial-VRAM spill
    bool full_snaps_ = false;

#if defined(STRATA_GPU_METAL)
    void prewarm_metal_qsa_topk_dp();
    // Zero-copy GPU PLE (STRATA_METAL_GPU_PLE=1, >=32 GiB unified memory)
    const void* d_ple_table_ = nullptr;
    uint64_t* d_ple_mult_ = nullptr;
    uint64_t* d_ple_offsets_ = nullptr;
    uint64_t* d_ple_vocab_sizes_ = nullptr;
    int32_t* d_ple_ctx_ = nullptr;
    int32_t* h_ple_ctx_ = nullptr;

    // GPU-chained MTP (STRATA_METAL_MTP_CHAIN=1) + graph-captured draft_rows_of()
    int32_t* d_mtp_tok_ = nullptr;
    Likeliest* d_mtp_block_ = nullptr;
    long long* d_mtp_at_ = nullptr;
    std::map<std::vector<int>, void*> mtp_chain_graphs_;
    std::map<std::vector<int>, void*> draft_rows_graphs_;
    std::map<void*, uint64_t> draft_rows_graph_used_;
    uint64_t draft_rows_graph_clock_ = 0;
    int mtp_chain_n_ = 0;
    int64_t mtp_chain_pos_ = -1;
    int mtp_chain_bound_ = -1;
    int64_t dmtp_slice_rows_ = 0;
    int64_t df2_slice_rows_ = 0;
#endif
    bool mtp_chain_rec_ = false;

    // Opt-in Looped Qwen4 state (--loop-adapter)
    std::unique_ptr<Qwen4LoopHostWeights> loop_host_;
    LoopDev loop_dev_;
    int loop_core_start_ = 0;
    int loop_core_end_ = 0;
    int loop_n_pass_ = 1;
    int loop_entry_rank_ = 0;
    int loop_mixer_rank_ = 0;
    bool loop_mixer_core_exit_ = true;
    bool loop_s_hat_mul_ref_rms_ = false;
    bool loop_delta_rms_match_ = false;
    float loop_cd_omega_ = 0.f;
    bool loop_cd_ref_first_ = true;
    bool loop_cd_per_stream_ = true;
    int pass_ = 0;
    std::vector<int> loop_mixer_slot_;        ///< per layer: index into loop_dev_.mixers, or -1
    float *loop_anchor_ = nullptr, *loop_anchor_home_ = nullptr;
    float *loop_s_prev_ = nullptr, *loop_s_prev_home_ = nullptr;
    float *loop_s_ref_ = nullptr, *loop_s_ref_home_ = nullptr;
    std::vector<float*> loop_taps_, loop_taps_home_;
    std::vector<float*> loop_next_taps_, loop_next_taps_home_;
    float *loop_cat_ = nullptr, *loop_lo_ = nullptr, *loop_delta_ = nullptr, *loop_stats_ = nullptr;

    // Opt-in load-time dense weight requantization (--dense-requant)
    uint32_t dense_type_ = 0;
    bool dense_requant_head_ = false;

    // Native multi-concurrency Batched DFlash2 & multi-slot RO verify (CUDA/HIP; 0 env vars)
#if defined(STRATA_USE_HIP)
    static constexpr int kBatchRoMaxRows = 64;   ///< HIP all-cached whole-step graph supports up to 64 rows
#else
    static constexpr int kBatchRoMaxRows = 31;   ///< strictly < kStageRows (32) for whole-step CUDA graph capture
#endif
    bool batch_df2_on_ = false;
    float* batch_gdn_ro_buf_ = nullptr;
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
    std::vector<Q4BatchGdnRoLayer> h_batch_gdn_ro_;
    Q4BatchGdnRoLayer* d_batch_gdn_ro_ = nullptr;
#endif
    int batch_gdn_ro_count_ = 0;
    float* batch_ple_ro_in_ = nullptr;
    float* d_batch_df2_step_taps_ = nullptr;
    std::vector<int64_t> df2_slot_synced_pos_;
    std::vector<int64_t> df2_slot_warm_tokens_;
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
    struct Df2RingSnap {
        uint64_t key = 0;
        int64_t pos = -1;
        int64_t warm_tokens = 0;
        int32_t epoch = 1;
        uint64_t stamp = 0;
        std::vector<uint8_t> buf;
    };
    static constexpr size_t kDf2RingCacheMax = 4;
    std::vector<Df2RingSnap> df2_ring_cache_;
    uint64_t df2_ring_cache_clock_ = 0;
#endif
};

}  // namespace strata::poly
