// src/poly/basinkv.hpp - BasinKV sparse KV-cache offload & lookahead prefetch for strata-poly.
//
// Architecture and algorithms are based on BasinKV (Zellige AI, Apache-2.0) and the OasisKV
// lookahead-prefetch architecture (Xiao, Cho, et al., arXiv:2608.08097, 2026), implemented natively
// for strata-poly's row-major NHD FP16 attention caches ([row, H_kv, D]).
//
// Core design invariants:
//   1. Fixed GPU Hot Slab: each managed full-attention layer owns a static FP16 NHD buffer of
//      `W * B` rows (`W = sink_blocks + sparse_blocks + local_blocks`, default `B = 16`, `W = 128`
//      -> 2,048 tokens).
//   2. Short-context bit-identicality: while `seq_len <= W * B`, logical block `b` maps 1:1 to
//      slot `b` (flat row `t = b * B + off`), so unmodified attend() / fdec_f16() / fattn_f16()
//      produce bit-identical outputs to dense FP16 KV caches.
//   3. Zero-hole sparse steady state (`seq_len > W * B`): slots `[0, sink)` hold fixed sink blocks,
//      `[sink, lstart)` hold per-KV-head top-K sparse blocks, `[lstart, W - 1)` hold the local ring
//      of `local - 1` most recently sealed blocks, and slot `W - 1` holds the open tail block with
//      `open_valid = (seq_len - 1) % B + 1` contiguous valid rows at the end.  Every row in
//      `[0, (W - 1) * B + open_valid)` is valid with zero holes, so strata-poly's unmodified
//      attend() and fdec_f16() run directly without an attention mask.
//   4. Compressed GPU block summary index (full history):
//        - Quest INT8 (default): outward-rounded min/max bounds with 1-ULP IEEE-754 guard and
//          dimension-aware radius weight alpha (0.25 for D >= 256 partial-RoPE, 1.0 below).
//        - SphereIndex INT4: randomized Walsh-Hadamard rotated INT4 centroid + FP32 scale +
//          FP16 (r_rope, r_nope) subspace Euclidean radii (`D/2 + 8` B/block).
//   5. Pinned host RAM cold KV tier (UVA zero-copy with automatic non-UVA staging fallback):
//        - INT8 (default): per-token symmetric INT8 + FP32 scale.
//        - WHT-INT4: per-token orthonormal randomized WHT + symmetric INT4 + FP32 scale.
//   6. CUDA-graph-capturable single-token decode: dynamic kernels read device-side position/step
//      scalars, early-exit on non-boundary steps, update `d_eff_pos` for attend()/fdec_f16(), and
//      fork/join the background lookahead stream cleanly inside captured graphs.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace strata::poly {

/// Thrown when the paged shared cold-block pool (BasinKvBlockStore) cannot supply a block, even after
/// evicting least-recently-used CoW prefix snapshots. Callers treat it like a full KV cache.
struct BasinKvPoolExhausted : public std::runtime_error {
    using std::runtime_error::runtime_error;
};

/// A GPU commit found the paged pool empty and dropped a sealed block: the rows of the sequences in
/// `seqs` (the tags their pools were given with BasinKvPool::set_seq_tag()) are lost and those
/// sequences must start again empty. Other sequences are intact. `before_change` is true when it was
/// reported before the operation that saw it changed any state (a reservation).
struct BasinKvBlockLost : public std::runtime_error {
    std::vector<int32_t> seqs;
    bool before_change = false;
    explicit BasinKvBlockLost(std::vector<int32_t> lost, bool before = false)
        : std::runtime_error("BasinKV paged cold pool lost a block of a sequence during GPU decode (a reservation "
                             "was too small); that sequence starts again"),
          seqs(std::move(lost)), before_change(before) {}
};

enum class BasinIndexMode : int32_t {
    kQuestInt8  = 0,  ///< Shrunk-Box INT8 Quest index (2*D + 8 B/block)
    kSphereInt4 = 1,  ///< Fused INT4 WHT SphereIndex (D/2 + 8 B/block, D in {64,128,192,256,320,512})
};

enum class BasinHostQuant : int32_t {
    kInt8    = 0,  ///< Per-token symmetric INT8 host KV (D bytes + FP32 scale per vector)
    kWhtInt4 = 1,  ///< Per-token randomized WHT + symmetric INT4 host KV (D/2 bytes + FP32 scale)
};

enum class BasinHotQuant : int32_t {
    kF16  = 0,  ///< Native FP16 GPU hot slab (default, byte-identical to baseline)
    kQ8_0 = 1,  ///< Opt-in Q8_0 GPU hot slab (32-elem symmetric INT8 + FP16 scale, matches Kvq8)
};

enum class BasinGqaReduce : int32_t {
    kMax  = 0,  ///< Max over G = H_q / H_kv query heads sharing a KV head (default)
    kMean = 1,  ///< Mean over G query heads sharing a KV head
};

struct BasinKvConfig {
    int32_t n_layers       = 0;        ///< Number of managed full-attention layers
    int32_t n_head_q       = 0;        ///< Query heads H_q (divisible by n_head_kv)
    int32_t n_head_kv      = 0;        ///< KV heads H_kv
    int32_t head_dim       = 0;        ///< Head dimension D
    int32_t rope_dim       = -1;       ///< Rotary dimensions in [0, head_dim]; < 0 defaults to head_dim
    int32_t block_size     = 16;       ///< Tokens per logical KV block B
    int32_t sink_blocks    = 4;        ///< Always-resident sink blocks [0, sink_blocks)
    int32_t sparse_blocks  = 112;      ///< Per-head dynamic sparse slots [sink_blocks, lstart)
    int32_t local_blocks   = 12;       ///< Local window: (local_blocks - 1) ring + 1 open tail
    int32_t max_seq_len    = 8192;     ///< Maximum logical sequence length in tokens
    int32_t transfer_cap   = 8;        ///< Max cold blocks admitted per KV head per step (1..64)
    float   quest_alpha    = -1.0f;    ///< Shrunk-Box radius weight in [0, 1]; < 0 => auto (0.25 if D>=256 else 1.0)
    float   sphere_beta    = 0.10f;    ///< SphereIndex subspace radius weight beta >= 0
    BasinIndexMode index_mode = BasinIndexMode::kQuestInt8;
    BasinHostQuant host_quant = BasinHostQuant::kInt8;
    BasinHotQuant  hot_quant  = BasinHotQuant::kF16;
    BasinGqaReduce gqa_reduce = BasinGqaReduce::kMax;
    bool    successor_cofetch = true;  ///< 1-hop successor co-fetch (prevents block-boundary induction splits)
    bool    disable_uva       = false; ///< Force non-UVA staging fallback (for testing or restricted containers)
    bool    external_scores   = false; ///< Pre-allocate per-layer `[H_kv, max_blocks]` external score buffers (for --basinkv-qsa)
    /// First layer that keeps its block summary index (Quest/Sphere) in GPU memory. Layers below it
    /// are scored externally (`--basinkv-qsa` trunk layers), never read the summary, so the pool does
    /// not allocate it for them. 0 (default) = every layer keeps it, i.e. byte-identical to before.
    int32_t summary_first_layer = 0;
    int32_t device_id         = 0;     ///< GPU device index
    uint64_t wht_seed         = 2026ULL;

    bool hot_is_q8() const noexcept { return hot_quant == BasinHotQuant::kQ8_0; }
    int32_t resident_blocks() const noexcept { return sink_blocks + sparse_blocks + local_blocks; }
    int32_t local_slot_start() const noexcept { return sink_blocks + sparse_blocks; }
    int32_t tail_slot() const noexcept { return resident_blocks() - 1; }
    int32_t resident_tokens() const noexcept { return resident_blocks() * block_size; }
    int32_t max_blocks() const noexcept {
        if (block_size <= 0 || max_seq_len <= 0) return 0;
        const int64_t m = (static_cast<int64_t>(max_seq_len) + block_size - 1) / block_size;
        return m > INT32_MAX ? INT32_MAX : static_cast<int32_t>(m);
    }
    int32_t gqa_group() const noexcept { return n_head_kv > 0 ? (n_head_q / n_head_kv) : 0; }
    int32_t host_kv_dim() const noexcept { return host_quant == BasinHostQuant::kWhtInt4 ? (head_dim / 2) : head_dim; }
    float   effective_alpha() const noexcept {
        if (quest_alpha >= 0.0f) return quest_alpha;
        return head_dim >= 256 ? 0.25f : 1.0f;
    }
    /// Bytes of one physical cold block in the paged pool: K and V codes plus FP32 scales for all KV heads.
    size_t  phys_block_bytes() const noexcept {
        if (n_head_kv <= 0 || head_dim <= 0 || block_size <= 0) return 0u;
        return 2u * static_cast<size_t>(n_head_kv) * static_cast<size_t>(block_size) *
               (static_cast<size_t>(host_kv_dim()) + sizeof(float));
    }
    int32_t effective_rope_dim() const noexcept {
        if (rope_dim < 0 || rope_dim > head_dim) return head_dim;
        return rope_dim;
    }
    /// True when layer `l` owns a block summary index. False for externally scored layers
    /// (`--basinkv-qsa` trunk): their seal kernels skip the summary write and `launch_score` refuses.
    bool layer_has_summary(int32_t l) const noexcept {
        return l >= summary_first_layer;
    }
};

struct BasinKvFootprint {
    size_t gpu_hot_kv_bytes  = 0;
    size_t gpu_index_bytes   = 0;
    size_t gpu_meta_bytes    = 0;
    size_t gpu_total_bytes   = 0;
    size_t host_pinned_bytes = 0;
};

/// Partition a requested `resident_tokens` budget (multiple of 256, >= 256) into
/// (sink_blocks, sparse_blocks, local_blocks) at `block_size` (default 16).
void basinkv_partition_window(int32_t resident_tokens, int32_t block_size,
                              int32_t& sink_blocks, int32_t& sparse_blocks, int32_t& local_blocks);

/// Validate a BasinKvConfig; throws std::invalid_argument on invalid geometry or options.
void basinkv_validate_config(const BasinKvConfig& cfg);

/// Analytical GPU and pinned host memory footprint (usable before init()).
BasinKvFootprint basinkv_estimate_footprint(const BasinKvConfig& cfg) noexcept;

/// Footprint of one pool. With `paged`, the cold tier lives in a shared BasinKvBlockStore, so
/// `host_pinned_bytes` is 0 and the per-layer block table and flush staging block are added to GPU meta.
BasinKvFootprint basinkv_estimate_footprint(const BasinKvConfig& cfg, bool paged) noexcept;

/// Parse a `--basinkv-pool-mib` value: "0", "off" or "none" -> 0 (static, the default), "auto" -> -1,
/// a positive integer -> that many MiB. Throws std::invalid_argument otherwise.
int64_t basinkv_parse_pool_mib(const std::string& value);

/// Physical block capacity of a paged shared cold-block pool for `n_seqs` sequences of geometry `cfg`.
/// `pool_blocks > 0` sets it directly (tests); else `pool_mib` > 0 is a MiB cap, -1 is auto
/// (1.5x one sequence's full cold tier, clamped to [256, 512] MiB). Never more than the static total.
/// Throws std::invalid_argument when the cap is below the usable floor (L * min(M, W + 4) blocks).
int32_t basinkv_resolve_pool_blocks(const BasinKvConfig& cfg, int32_t n_seqs, int64_t pool_mib,
                                    int32_t pool_blocks = 0);

/// True for head dimensions supported by SphereIndex INT4 / WHT-INT4 ({64, 128, 192, 256, 320, 512}).
bool basinkv_wht_dim_supported(int32_t head_dim) noexcept;

/// Reduce a `[n_qsa_blocks]` per-indexer-block score plane (the model's own QSA indexer output: one scalar
/// per `idx_block` tokens, already summed over its query heads) onto this pool's `ratio * idx_block` blocks:
/// `out[h, b] = max(qsa[b*ratio .. b*ratio+ratio))` for every KV head `h`.
/// `ratio` = pool block_size / model idx_block (e.g. 16 / 4 = 4). CUDA/HIP/Metal.
void basinkv_qsa_reduce_blocks(const float* qsa_scores, int32_t n_qsa_blocks, float* out,
                               int32_t n_out_blocks, int32_t out_stride, int32_t ratio,
                               int32_t n_kv, void* stream = nullptr);

/// Deterministic SplitMix64 +/-1.0f WHT sign vector generator.
void basinkv_generate_wht_signs(int32_t head_dim, uint64_t seed, std::vector<float>& out);

/// Bytes per logical token row for one BasinKV layer in native packed host format:
///   [k_q (H_kv * hd bytes) | v_q (H_kv * hd bytes) | k_scale (H_kv * float) | v_scale (H_kv * float)]
/// where hd = (host_quant == kWhtInt4) ? (head_dim / 2) : head_dim.
size_t basinkv_packed_row_bytes(int32_t n_head_kv, int32_t head_dim, BasinHostQuant host_quant) noexcept;

/// CPU-side exact quantization of one FP16 KV head vector (`D` IEEE-754 half bits) into native
/// BasinKV host format (symmetric INT8 or orthonormal WHT-INT4), matching the GPU kernels.
/// Used for <= B - 1 unsealed open-tail rows during export_rows_packed / import_rows_packed.
void basinkv_quantize_vec_f16_int8(const uint16_t* src_f16, int32_t head_dim,
                                   int8_t* dst_q, float* out_scale) noexcept;
void basinkv_quantize_vec_f16_wht4(const uint16_t* src_f16, const float* wht_signs, int32_t head_dim,
                                   uint8_t* dst_packed, float* out_scale) noexcept;

/// Parse index mode string ("quest" or "sphere"); throws std::invalid_argument on unknown value.
BasinIndexMode basinkv_parse_index_mode(const std::string& name);

/// Parse host quant mode string ("int8" or "wht_int4"); throws std::invalid_argument on unknown value.
BasinHostQuant basinkv_parse_host_quant(const std::string& name);

/// Parse GPU hot-slab quant mode string ("fp16" or "q8_0"); throws std::invalid_argument on unknown value.
BasinHotQuant basinkv_parse_hot_quant(const std::string& name);

const char* basinkv_index_mode_name(BasinIndexMode mode) noexcept;
const char* basinkv_host_quant_name(BasinHostQuant mode) noexcept;
const char* basinkv_hot_quant_name(BasinHotQuant mode) noexcept;

/// CPU helpers for converting small open-tail slices between FP16 and Q8_0 (32-elem symmetric INT8 + FP16 scale).
void basinkv_dequant_q8_rows_to_f16(const int8_t* codes, const uint16_t* scales, int32_t n_rows,
                                    int32_t n_head_kv, int32_t head_dim, uint16_t* dst_f16) noexcept;
void basinkv_quantize_f16_rows_to_q8(const uint16_t* src_f16, int32_t n_rows, int32_t n_head_kv,
                                     int32_t head_dim, int8_t* dst_codes, uint16_t* dst_scales) noexcept;

/// True when this build includes the GPU implementation (CUDA, HIP, or Metal).
bool basinkv_gpu_available() noexcept;

class BasinKvPool;

/// Opt-in paged shared cold-block pool (CUDA and Metal). One store per model holds the
/// cold host KV tier of every sequence as refcounted physical blocks; each per-sequence BasinKvPool
/// attached to it keeps a per-layer logical-to-physical block table. Copying a sequence shares blocks
/// (copy-on-write) and CoW prefix snapshots keep blocks alive without copying them. Engine thread only.
class BasinKvBlockStore {
public:
    struct Accounting {
        int32_t capacity      = 0;
        int32_t free_blocks   = 0;
        int32_t used_blocks   = 0;
        int32_t total_refs    = 0;
        int32_t seq_refs      = 0;
        int32_t prefix_refs   = 0;
        int32_t live_prefixes = 0;
        bool    oom_flag      = false;
        bool    consistent    = false;
    };

    /// `geom` gives the block geometry (n_layers, n_head_kv, head_dim, block_size, host_quant,
    /// max_seq_len, resident window, device_id). Throws std::invalid_argument on a too-small pool and
    /// std::runtime_error when this backend has no paged store.
    static std::shared_ptr<BasinKvBlockStore> create(const BasinKvConfig& geom, int32_t n_seqs,
                                                     int64_t pool_mib, int32_t pool_blocks = 0);
    ~BasinKvBlockStore();
    BasinKvBlockStore(const BasinKvBlockStore&) = delete;
    BasinKvBlockStore& operator=(const BasinKvBlockStore&) = delete;

    int32_t capacity_blocks() const noexcept;
    /// Free physical blocks (synchronizes if a GPU allocation ran since the last sync).
    int32_t free_blocks(void* stream = nullptr);
    /// Host bytes of the physical block pool.
    size_t  host_bytes() const noexcept;
    /// Promise `blocks` free blocks to work about to be launched. Uses the free count from the last
    /// sync minus earlier promises; only when that is short it syncs, then evicts LRU prefix
    /// snapshots. Throws BasinKvPoolExhausted when still short (or when `allow_sync` is false and a
    /// sync would be needed). Never changes sequence state.
    void reserve(int32_t blocks, void* stream = nullptr, bool allow_sync = true);
#if !defined(STRATA_GPU_METAL)
    /// Synchronizing aggregate reserve for a set of attached pools advancing to `ends[i]` rows:
    /// accounts for existing exclusive partial mappings and for shared mappings that become exclusive
    /// (zero-block reuse) upon LRU snapshot eviction before deciding whether eviction suffices.
    void reserve_for_pools(const std::vector<BasinKvPool*>& pools, const std::vector<int32_t>& ends,
                           void* stream = nullptr);
#endif

    bool   has_prefix(uint64_t id) const noexcept;
    /// Host RAM held by a CoW snapshot (hot slab copy, index copy, page tables); 0 for an unknown id.
    size_t prefix_bytes(uint64_t id) const noexcept;
    /// Drop a CoW snapshot and its block references. No-op for an unknown id.
    void   release_prefix(uint64_t id, void* stream = nullptr);
    bool   evict_lru_prefix(void* stream = nullptr);
    /// Test hook: the `n`-th eager decode commit from now that needs a fresh block finds the pool empty
    /// (as an undersized reservation would), so its pool reports BasinKvBlockLost. 0 = off.
    void   test_fail_commit_after(int32_t n, int32_t only_tag = -1) noexcept;
    /// The sequences (tags) whose blocks were lost and not yet reported: the pools' flags as they stand
    /// (no sync; a commit still in flight is reported later) plus those put aside with defer_lost().
    /// Clears both.
    std::vector<int32_t> take_lost() noexcept;
    /// Put lost sequences aside for take_lost() (a BasinKvBlockLost that did not concern its caller).
    void   defer_lost(const std::vector<int32_t>& seqs);
    /// Refcounts recomputed from every attached pool's block tables and every snapshot.
    Accounting verify(void* stream = nullptr);

    struct Impl;
    Impl* impl() const noexcept { return impl_.get(); }

private:
    BasinKvBlockStore();
    std::unique_ptr<Impl> impl_;
};

/// Multi-layer BasinKV GPU Hot-Slab + Compressed Block Index + Pinned Host KV Pool.
/// Hot slabs are FP16 row-major NHD `[W * B, H_kv, D]`, matching strata-poly's attend() and fdec_f16().
class BasinKvPool {
public:
    BasinKvPool();
    ~BasinKvPool();

    BasinKvPool(const BasinKvPool&) = delete;
    BasinKvPool& operator=(const BasinKvPool&) = delete;

    void init(const BasinKvConfig& cfg);
    /// Paged init: the cold tier lives in `store` (nullptr = same as init(cfg)). CUDA and Metal.
    void init(const BasinKvConfig& cfg, std::shared_ptr<BasinKvBlockStore> store);
    void destroy();

    bool is_paged() const noexcept;
    const std::shared_ptr<BasinKvBlockStore>& store() const noexcept;
    /// Upper bound of new physical blocks this pool may take to append `tokens` more tokens on every
    /// layer (exact from host lengths; L * ceil(tokens / B) + L when device lengths are not synced).
    /// 0 when not paged.
    int32_t blocks_needed(int32_t tokens) const noexcept;
    /// Upper bound of new physical blocks this pool may take for every layer (including one that lags,
    /// such as an MTP layer padded to the position) to reach `end_len` rows, plus a copy of a shared
    /// open block per layer. 0 when not paged.
    int32_t blocks_needed_to(int32_t end_len) const noexcept;
    /// The tag BasinKvBlockLost reports for this pool (the model's sequence index).
    void set_seq_tag(int32_t tag) noexcept;
    int32_t seq_tag() const noexcept;
    /// Paged only: snapshot this sequence's state (block references, hot slab, index, page tables)
    /// as a CoW prefix of `prefix_len` tokens. Returns the snapshot id (0 when not paged).
    uint64_t capture_prefix_cow(int32_t prefix_len, void* main_stream = nullptr);
    /// Paged only: replace this sequence's state with snapshot `id`, truncated to
    /// min(target_len, prefix_len) when target_len >= 0. False for an unknown id or a foreign store.
    bool mount_prefix_cow(uint64_t id, int32_t target_len = -1, void* main_stream = nullptr);
    /// Test helper: logical-to-physical block table of `layer` (all -1 when not paged).
    void read_block_table(int32_t layer, std::vector<int32_t>& table, void* main_stream = nullptr);
#if !defined(STRATA_GPU_METAL)
    /// Paged only: preflight capacity across ALL layers before a multi-layer packed import of rows
    /// [first, first + count) (plus optional zero-padding on `pad_layer` up to `first`). Accounts
    /// for per-layer truncation drops, snapshot eviction reuse, and active promises; throws
    /// BasinKvPoolExhausted before mutating any layer.
    void preflight_import_all_layers(int32_t first, int32_t count, int32_t pad_layer = -1,
                                     void* main_stream = nullptr);
#endif

    bool is_initialized() const noexcept;
    bool is_using_uva() const noexcept;
    const BasinKvConfig& config() const noexcept;
    BasinKvFootprint footprint() const noexcept;
    /// Live GPU VRAM bytes owned by this pool (0 when uninitialized).
    uint64_t vram_bytes() const noexcept;

    /// Reset all layers (or one layer) to seq_len = 0, step = 0.
    void reset_all(void* main_stream = nullptr);
    void reset_layer(int32_t layer, void* main_stream = nullptr);

    /// Truncate all layers (or one layer) back to logical length `new_seq_len`.
    /// Preserves host KV & GPU index for `[0, new_seq_len)`, re-seeds hot slabs and page tables,
    /// and maintains the zero-hole invariant.
    void truncate_all(int32_t new_seq_len, void* main_stream = nullptr);
    void truncate_layer(int32_t layer, int32_t new_seq_len, void* main_stream = nullptr);

    /// FP16 NHD `[W * B, H_kv, D]` GPU hot-slab pointers for `layer` (nullptr when `hot_quant() == kQ8_0`).
    uint16_t* hot_k(int32_t layer) const noexcept;
    uint16_t* hot_v(int32_t layer) const noexcept;

    /// Q8_0 GPU hot-slab pointers for `layer` matching `Kvq8` (`[W * B, H_kv, D]` INT8 codes +
    /// `[W * B, H_kv, D / 32]` FP16 scales; nullptr when `hot_quant() == kF16`).
    BasinHotQuant hot_quant() const noexcept;
    int8_t*   hot_k_q8(int32_t layer) const noexcept;
    int8_t*   hot_v_q8(int32_t layer) const noexcept;
    uint16_t* hot_k_scale(int32_t layer) const noexcept;
    uint16_t* hot_v_scale(int32_t layer) const noexcept;

    /// Device-side effective position for attend()/fdec_f16() inside CUDA Graphs:
    /// `*d_eff_pos = (pos < W * B) ? pos : ((W - 1) * B + (pos % B))`.
    const long long* d_eff_pos(int32_t layer) const noexcept;

    /// Device-side page table `[H_kv, W]` mapping `(kv_head, slot)` -> logical block ID.
    const int32_t* d_gpu_to_cpu(int32_t layer) const noexcept;

    /// Effective attention position on host for eager attend()/fdec_f16() at logical `pos`.
    int64_t effective_pos(int64_t pos) const noexcept;

    int32_t seq_len(int32_t layer) const noexcept;
    int32_t resident_tokens() const noexcept;

    /// Stream-ordered join of any pending background lookahead for `layer` onto `main_stream`.
    void wait_layer_ready(int32_t layer, void* main_stream = nullptr);

    /// Stream-ordered join of all pending lookaheads onto `main_stream` (before graph capture/launch).
    void join_all_pending(void* main_stream);

    /// Join forked background stream back into `main_stream` inside a CUDA graph capture before EndCapture.
    void join_bg_in_capture(void* main_stream);

    /// Mark device-side sequence counters dirty when launching a cached CUDA graph replay.
    void mark_device_state_dirty() noexcept;

    /// Synchronize host-side `seq_len`/`step` mirrors from device scalars if dirty.
    void sync_host_state(void* main_stream = nullptr);

    /// Finish deferred Metal prefill before graph capture or replay. The kernels handle pre-rotated tails.
    void prepare_for_graph(void* main_stream = nullptr);

    /// Host-blocking sync of the background lookahead stream (diagnostics / teardown / tests).
    void sync_background();

    /// Streaming chunked prefill: appends `n_tokens` FP32 NHD `[n_tokens, H_kv, D]` starting at
    /// `start_pos`. Auto-truncates if `start_pos < layer.seq_len`. Flushes all newly completed
    /// blocks to pinned host KV, seals their GPU index, and updates the GPU hot slab.
    /// When `defer_hot_rebuild` is true (intermediate multi-pack prefill chunks past `W * B`),
    /// skips `rebuild_hot_slab_for_len()` while keeping cold blocks and open-tail rows valid for
    /// exact `materialize_range_f16()` attention until the final pack rebuilds the hot slab once.
    void append_prefill_chunk_f32(int32_t layer, const float* k_f32, const float* v_f32,
                                  int32_t start_pos, int32_t n_tokens, void* main_stream = nullptr,
                                  bool defer_hot_rebuild = false);

    /// Reconstruct logical rows `[row0, row0 + count)` into contiguous FP16 NHD GPU buffers
    /// `dst_k_f16` / `dst_v_f16` (`[count, H_kv, D]`) from pinned host KV + any open-tail rows
    /// in the hot slab. Used for exact chunked prefill online softmax.
    void materialize_range_f16(int32_t layer, int32_t row0, int32_t count,
                               uint16_t* dst_k_f16, uint16_t* dst_v_f16, void* main_stream = nullptr);

    /// Reconstruct selected flushed logical blocks `block_ids_dev[0 .. n_blocks)` (device memory,
    /// each block ID in `[0, seq_len / block_size)`) into contiguous FP16 NHD GPU buffers
    /// `dst_k_f16` / `dst_v_f16` (`[n_blocks * block_size, H_kv, D]`).
    void materialize_blocks_f16(int32_t layer, const int32_t* block_ids_dev, int32_t n_blocks,
                                uint16_t* dst_k_f16, uint16_t* dst_v_f16, void* main_stream = nullptr);

    /// Eager single-token decode append from FP32 `[H_kv, D]`. Auto-truncates if `pos < seq_len`.
    void append_decode_token_f32(int32_t layer, const float* k_f32, const float* v_f32,
                                 int32_t pos, void* main_stream = nullptr);

    /// Per-layer external score plane `[H_kv, max_blocks]` (device memory, non-null when `cfg.external_scores`).
    /// Callers must join `wait_layer_ready(layer, main_stream)` before writing to this buffer.
    float* external_scores_buffer(int32_t layer) const noexcept;

    /// Eager asynchronous lookahead on background stream from FP32 query `[H_q, D]`.
    /// `seq_len_back` (default 0) excludes trailing speculative rows appended after the anchor row
    /// when computing eligible blocks and the short-context threshold `eff_seq_len <= W * B`.
    void submit_lookahead_f32(int32_t layer, const float* q_f32, void* main_stream = nullptr,
                              int32_t cap_override = -1, int32_t seq_len_back = 0);

    /// Asynchronous lookahead driven by an externally computed `[H_kv, max_blocks]` score plane
    /// (device memory, e.g. the model's own QSA indexer reduced onto this pool's block size).
    /// The scores must be ready on `main_stream`; when `scores_dev != external_scores_buffer(layer)`,
    /// they are staged asynchronously on `main_stream` into this layer's private buffer so subsequent
    /// layers on `main_stream` can never race with `bg_stream`.
    void submit_select_from_scores(int32_t layer, const float* scores_dev, void* main_stream = nullptr,
                                   int32_t cap_override = -1, int32_t seq_len_back = 0);

    /// CUDA-graph-capturable single-token decode append (requires `is_using_uva()`).
    /// If `d_pos_ptr != nullptr`, reads logical position from `*d_pos_ptr`; otherwise reads `*d_seq_len`.
    /// Updates `*d_seq_len = pos + 1` and `*d_eff_pos`.
    void append_decode_token_graph_f32(int32_t layer, const float* k_f32, const float* v_f32,
                                       const long long* d_pos_ptr, void* main_stream = nullptr);

    /// CUDA-graph-capturable lookahead (requires `is_using_uva()`). Forks `bg_stream_` inside capture;
    /// caller MUST call `join_bg_in_capture(main_stream)` before `cudaStreamEndCapture`.
    /// `seq_len_back` (default 0) subtracts trailing speculative rows from `*d_seq_len` inside the
    /// scoring and top-k kernels so anchor lookahead can overlap after speculative rows attend.
    void submit_lookahead_graph_f32(int32_t layer, const float* q_f32, void* main_stream = nullptr,
                                    int32_t cap_override = -1, int32_t seq_len_back = 0);

    /// Conversation cache / session snapshot helpers (FP16 NHD rows on host).
    void export_rows_f16(int32_t layer, int32_t first, int32_t count,
                         uint16_t* dst_k_host, uint16_t* dst_v_host, void* main_stream = nullptr);
    void import_rows_f16(int32_t layer, const uint16_t* src_k_host, const uint16_t* src_v_host,
                         int32_t first, int32_t count, void* main_stream = nullptr);

    /// Zero-pad `layer` from its current `seq_len` up to `target_seq_len` (no-op if `seq_len >= target_seq_len`).
    /// Used when batched `Engine::step()` advances main attention layers without running an embedded MTP draft layer,
    /// matching native flat KV caches where unwritten draft-layer rows in `[old_seq_len, target_seq_len)` are zeros.
    void pad_zeros_to(int32_t layer, int32_t target_seq_len, void* main_stream = nullptr);

    /// Clone all managed layers' hot slabs, GPU block indices, page tables, scalars, and flushed
    /// pinned-host KV blocks from `src` into this pool (for multi-sequence `Engine::copy_seq()`).
    void copy_from(const BasinKvPool& src, void* main_stream = nullptr);

    /// Native packed host-tier conversation cache / session snapshot helpers.
    /// Row-major layout: `count` contiguous rows of `packed_row_bytes()` bytes:
    ///   [k_q (H_kv * hd) | v_q (H_kv * hd) | k_scale (H_kv * float) | v_scale (H_kv * float)].
    size_t packed_row_bytes() const noexcept;
    void export_rows_packed(int32_t layer, int32_t first, int32_t count,
                            uint8_t* dst_host, void* main_stream = nullptr);
    void import_rows_packed(int32_t layer, const uint8_t* src_host,
                            int32_t first, int32_t count, void* main_stream = nullptr);

    // ---- Test & diagnostic helpers ----
    void score_layer_f32(int32_t layer, const float* q_f32, float* scores_out_dev, void* stream = nullptr);
    void run_select_from_scores(int32_t layer, const float* scores_dev,
                                int32_t elig_start, int32_t elig_end, int64_t step,
                                int32_t cap_override = -1, void* stream = nullptr);
    void read_page_tables(int32_t layer, std::vector<int32_t>& gpu_to_cpu,
                          std::vector<int32_t>& cpu_to_gpu, void* stream = nullptr);
    void read_quest_index(int32_t layer, std::vector<int8_t>& k_min, std::vector<int8_t>& k_max,
                          std::vector<float>& k_min_scale, std::vector<float>& k_max_scale,
                          void* stream = nullptr);
    void read_sphere_index(int32_t layer, std::vector<uint8_t>& packed, std::vector<float>& scale,
                           std::vector<uint16_t>& radii_f16, void* stream = nullptr);
    uint64_t read_admitted_count(int32_t layer, void* stream = nullptr);

private:
    // Paged only: snapshot the whole current state, recorded as a prefix of `prefix_len` tokens.
    uint64_t capture_raw_cow(int32_t prefix_len, void* main_stream);
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace strata::poly
