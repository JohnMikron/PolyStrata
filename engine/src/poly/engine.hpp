// src/poly/engine.hpp - the engine that runs a model from its GGUF.
//
// The engine reads the GGUF in place, in one file or in the numbered files of a split one.  Everything but the
// routed experts goes to VRAM; as many routed experts as fit go there too, and the rest are computed on the CPU
// from the mapped file while the GPU does its share.
//
// Engine is what every architecture shares.  An architecture is a class derived from it (glm5next.hpp, qwen35.hpp,
// gemma4.hpp) that reads the model's shape, loads a layer's weights and composes a layer from the kernels;
// Engine::open() picks it by the file's general.architecture.
//
// On several cards (Options::layer_split) each card has an engine of its own for a run of the layers, with their
// weights, caches, state and expert cache, and the last one has the output and the draft block.  The first one is
// the one the caller holds: it runs its layers, hands the rows of the residual on to the next one through host
// memory, and the next one goes on from them.
#pragma once

#include "checkpoint_dtype.hpp"
#include "cpu_experts.hpp"
#include "host_res_alloc.hpp"
#include "metal_balanced_budget.hpp"
#if defined(STRATA_GPU_METAL)
#include "../../metal/src/poly/online_tune.hpp"
#endif
#if defined(STRATA_GPU_METAL) && defined(STRATA_HAS_METAL_SME)
#include "cpu_experts_sme.hpp"
#endif
#include "poly_tree.hpp"
#include "strata/poly/kernels.hpp"
#include "strata/poly/vram_budget.hpp"
#include "wddm_hysteresis.hpp"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <exception>
#include <functional>
#include <map>
#include <unordered_map>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace strata {
struct TensorInfo;
struct MetaValue;
class GgufFile;
}

namespace strata::poly {

class Shards;
class DenseTc;
struct Likeliest;
struct ColdLutMapping;
struct ColdLutLayer;
struct PoolClassPlan;
enum class LinuxNumaReason : int;
#if defined(STRATA_GPU_METAL)
void clear_dense_i8_prequant() noexcept;
#endif

/// The attention caches could not grow to the rows asked for (balanced Metal: not memory enough beside the experts).
/// The rows they hold are as they were, so a caller can end the answers that needed more and go on.
struct KvFull : std::runtime_error {
    using std::runtime_error::runtime_error;
};

/// The attention caches' storing format, opt-in via --kv.  q8_0 is ggml's blocks (one fp16 scale a 32-value
/// block of int8 codes) and reads them back element by element; int8 is the same rule with the codes and the
/// deltas in two arrays, which a reader can take four codes to a load, and int8k keeps only the keys' side
/// quantized.  q8_0 is qwen35moe's; int8 and int8k are Gemma 4's - the two readers are not the same arithmetic,
/// so a model has one or the other rather than a choice between them.  Auto is resolved from model
/// geometry before allocation on Metal; other backends default to fp16.  q4_0 is 4-bit block_q4_0.  fp8 is Inkling
/// 2's: E4M3 codes and a float scale a head and row.  nvfp4 is Qwen4's native unrotated NVFP4-G16 (E2M1 4-bit values
/// + per-16 UE4M3 scales, 576 B/cell, SM80+ CUDA).  k8v4 is Qwen4's asymmetric format on CUDA/HIP: keys at q8_0
/// and values at q4_0 (~25% smaller pinned host RAM and block-cache transfers than q8_0).
enum class KvFmt { kAuto = -1, kFp16 = 0, kQ8_0 = 1, kInt8 = 2, kInt8K = 3, kQ4_0 = 4, kFp8 = 5, kNvfp4 = 6, kK8V4 = 7 };

/// Recurrent rollback snapshot precision (opt-in via --snap-dtype).
enum class SnapDtype : uint8_t { kF32 = 0, kFP16 = 1, kBF16 = 2 };

/// Batch speculative decoding policy (opt-in via --batch-mtp [on|off|auto]).
enum class BatchMtpMode : uint8_t { kOff = 0, kOn = 1, kAuto = 2 };
inline const char* kv_fmt_name(KvFmt fmt) noexcept {
    switch (fmt) {
        case KvFmt::kFp16: return "fp16";
        case KvFmt::kQ8_0: return "q8_0";
        case KvFmt::kQ4_0: return "q4_0";
        case KvFmt::kFp8: return "fp8";
        case KvFmt::kInt8: return "int8";
        case KvFmt::kInt8K: return "int8k";
        case KvFmt::kNvfp4: return "nvfp4";
        case KvFmt::kK8V4: return "k8v4";
        default: return "fp16";
    }
}

/// Validates Metal file-backed `--kv-block-cache` options (called from `Engine::open()` and unit tests).
/// Enforces a 32-way set-associative block cache (`>= 32`, multiple of 32), non-negative bypass, positive `kv_resident`,
/// supported KV formats (`nvfp4`, `q8_0`, `fp16`), and at least `2 * kHkSlack` (128) hot ring rows when offloading.
inline void validate_metal_kv_block_cache_options(int max_context, int kv_resident, int kv_block_cache,
                                                  int kv_block_bypass, KvFmt fmt) {
    if (kv_block_cache < 32 || (kv_block_cache % 32) != 0)
        throw std::runtime_error("--kv-block-cache on Metal must be a positive multiple of 32");
    if (kv_block_bypass < 0)
        throw std::runtime_error("--kv-block-cache on Metal requires kv_block_bypass >= 0");
    if (kv_resident <= 0)
        throw std::runtime_error("--kv-block-cache on Metal requires --kv-resident > 0 (ring + block cache rows)");
    if (fmt != KvFmt::kNvfp4 && fmt != KvFmt::kQ8_0 && fmt != KvFmt::kFp16)
        throw std::runtime_error("--kv-block-cache on Metal needs --kv nvfp4, q8_0 or fp16");
    if (kv_resident < max_context) {
        const int64_t min_resident = 4LL * ((int64_t) kv_block_cache + (int64_t) kv_block_bypass) + 128;
        if ((int64_t) kv_resident < min_resident)
            throw std::runtime_error("--kv-resident (" + std::to_string(kv_resident) +
                                     ") is too small for --kv-block-cache " + std::to_string(kv_block_cache) +
                                     " + bypass " + std::to_string(kv_block_bypass) +
                                     " on Metal (need >= " + std::to_string(min_resident) +
                                     " rows for >= 128 ring rows + block cache)");
    }
}

struct Options {
#if defined(STRATA_GPU_METAL)
    bool metal_optimize = true;
    bool metal_balanced = true;
#endif
    std::string model;
    std::vector<std::string> shards;  ///< --shard PATH (repeatable): further GGUF files of the
                                      ///< model, for renamed or metadata-stripped splits

    // control vector (--control-vector*): applied after each layer's FFN write, llama.cpp-compatible
    std::vector<std::pair<std::string, float>> cvec_files;  ///< file:scale (repeatable / comma-separated)
    int cvec_first = 0, cvec_last = -1;   ///< steered layers, inclusive (0/-1 = all)
    int cvec_mode = 1;                    ///< 0 = project, 1 = add
    int cvec_single = -1;                 ///< --cvec-dir single:L

    int max_context = 8192;
    int threads = 0;              ///< 0: the CPUs this process may use
    std::string pin_workers;      ///< the CPU threads' CPUs: "" or "off" none (the system places them), "auto"
                                  ///< (worker_cpu_order()), or a list such as "2,4,6-9" (STRATA_POLY_PIN_WORKERS,
                                  ///< --pin-workers; Linux)
    int vram_reserve_mib = -1;    ///< left free after the expert cache is filled; below 0: by the card's size
    int max_vram_mib = 0;         ///< opt-in per-model VRAM ceiling in MiB (--max-vram-mib / STRATA_MAX_VRAM_MIB); 0: off
    bool vram_pool = false;       ///< one pool of VRAM claimed at load, kept for the whole run: the expert cache and the
                                  ///< attention caches trade pieces of it and nothing is given back to the card; the
                                  ///< reserve above is then the margin left outside it (needs VMM)
    bool vram_physical = false;   ///< opt-in (--vram-physical / STRATA_VRAM_PHYSICAL=1, also the older
                                  ///< --vram-pool-physical / STRATA_VRAM_POOL_PHYSICAL=1): size the expert cache, the
                                  ///< pool and the runtime guard from the card's physical free VRAM (NVML on Windows
                                  ///< NVIDIA) and ignore the Windows OS DXGI budget; for GPUs that drive no display
    bool disable_wddm_cliff_cap = false; ///< opt-in: do not learn or apply the persistent WDDM cliff cap
    std::string profile;          ///< expert use counts; orders the expert cache, and save_profile() adds to it
    bool gpu_experts = true;
    bool dump = false;            ///< print a checksum of every stage, for comparing against llama.cpp
    // A prompt batch.  More tokens a call and a larger staging buffer read a prompt faster, and both take VRAM
    // that the expert cache, and so decoding, does without.
    int prompt_batch = 1024;      ///< prompt tokens one eval() takes; the scratch is about 1.4 MiB of VRAM a token
    bool prompt_batch_explicit = false; ///< true when --prompt-batch was explicitly passed on the CLI
    int stage_mib = 0;            ///< the buffer the experts that are not cached pass through, never more than a
                                  ///< layer's experts take; 0: 128 where a read can widen it (stage_read_mib) on
                                  ///< CUDA, else 2048, about what a layer of Q2_K experts leaves out of the cache
    bool stage_fit = false;           ///< Metal whole-layer stage auto-fit (default ON on Metal with metal_optimize &
                                      ///< autotune; --stage-fit / --no-stage-fit / STRATA_METAL_STAGE_FIT; explicit
                                      ///< --stage-mib N always overrides)
    bool stage_fit_explicit = false;  ///< true when --stage-fit or --no-stage-fit was explicitly passed on the CLI
    bool moe_agg = false;             ///< Metal whole-layer token-aggregated streaming MoE (default ON on Metal with
                                      ///< metal_optimize & autotune; --moe-agg / --no-moe-agg / STRATA_METAL_MOE_AGG)
    bool moe_agg_explicit = false;    ///< true when --moe-agg or --no-moe-agg was explicitly passed on the CLI
    int stage_read_mib = -1;      ///< a read of several calls: the staging buffer grows to this, at most what a
                                  ///< layer's experts take, with VRAM the expert cache lends it until the read is
                                  ///< done (end_read()), so that each layer's experts are copied once a read, not
                                  ///< once a call; 0 (or no more than stage_mib): never; below 0: 2048 with the
                                  ///< 128 MiB default of stage_mib, else never
    bool stage_ring = false;      ///< a prompt batch's staged experts go through the staging buffer's two halves in turn:
                                  ///< the copy of a round (and of the next layer's first) goes on while the round before
                                  ///< it is multiplied, where one buffer holds the card until a layer's rounds are done
                                  ///< (on with Metal optimization, --stage-ring 0|1 overrides both environment settings)
    bool stage_ring_explicit = false; ///< distinguish --stage-ring 0 from the automatic Metal default
    bool stage_next = false;      ///< with stage_ring, in a read of one or two calls: the staging buffer is two layers
                                  ///< wide while the read lasts, and a layer's experts go to one half while the next
                                  ///< layer's are copied into the other, so the bus does not wait for the host to
                                  ///< reach the next layer (STRATA_POLY_STAGE_NEXT=1, --stage-next 1; off: as before).
                                  ///< Without stage_ring: a read's layer copies the next layer's experts that go
                                  ///< ahead behind its last call, from two pinned buffers a thread fills meanwhile
                                  ///< where the experts have no pinned copy (Engine::next_copy())
    int stage_ahead = 1024;       ///< from this many tokens, a call routes to most of a layer's experts, and the
                                  ///< ones that are not cached start their copy before the layer has routed; in a
                                  ///< read of several calls and this many tokens every call does; 0: never.  Under
                                  ///< it a call copies only the experts it routes to, which with 8 GB of VRAM was
                                  ///< the faster of the two up to about 1,000 tokens
    float cpu_share = -1;         ///< of the experts outside VRAM that such a call routes to, the share the CPU
                                  ///< computes while the others are copied: the ones the fewest tokens chose;
                                  ///< below 0: as the two took the time between them; 0: none
    int expert_swaps = -1;        ///< experts on their way into the cache at a time while an answer is written, each
                                  ///< to the slot of one the answer uses less; 0: the cache stays as it was loaded;
                                  ///< -1: Engine::default_swaps() (64; Inkling 2: 128 on CUDA/HIP)
    bool swap_adaptive = false;   ///< opt-in: throttle follow() expert swap bursts by available host RAM to avoid
                                  ///< unified-memory swap stalls (--swap-adaptive / STRATA_METAL_SWAP_ADAPTIVE=1)
    int64_t ram_experts_mib = -2; ///< the memory this process holds for the experts outside VRAM, answer or not:
                                  ///< the ones used most lately are read into it from the files; the others are left
                                  ///< to the file cache, which gives them to whatever needs the memory, and come back
                                  ///< from it or the disk when a token routes to them.  -1: all of them; below
                                  ///< that, all of them when they fit in the RAM that is free, else a budget
    bool pool_uncached = false;   ///< opt-in (--pool-uncached / STRATA_POOL_UNCACHED=1): read cold experts into the
                                  ///< bounded RAM pool bypassing the OS file cache (F_NOCACHE on macOS, O_DIRECT on
                                  ///< Linux). Give the pool the budget left after LUT weights, with no GGUF mmap kept.
    bool lock_experts = false;    ///< the experts outside VRAM kept in RAM, so the system cannot give it to another
                                  ///< program: copied into the pinned mirror (Engine::build_mirror()), or where there
                                  ///< is none, their pages in the file locked (Linux: up to ulimit -l)
    bool cold_lut = false;        ///< repack RAM-resident cold experts to T-MAC bit-plane LUT format (--cold-lut)
    std::string cold_lut_cache;   ///< empty uses STRATA_COLD_LUT_CACHE, then auto; or off / a sidecar file path
    bool cold_q2_lut = false;     ///< quantize and repack RAM-resident cold experts to 2-bit T-MAC LUT (--cold-q2-lut)
    bool stay_near = true;       ///< with several NUMA nodes, keep the CPU threads on the one that holds the experts
    bool graphs = true;           ///< a token's fixed launches are recorded once, a CUDA graph a layer, and replayed
    bool kv_grow = true;          ///< the attention caches get VRAM as the sequence grows, where the card can map it
                                  ///< so; false: for the whole context at load, as the expert cache gets the rest
    int kv_resident = 0;          ///< attention-cache cells kept resident in VRAM (--kv-resident N); 0 = all of them (default)
    int kv_block_cache = 0;       ///< Qwen4, CUDA or HIP, --kv q8_0: slots of a VRAM cache of 4-cell blocks of the pinned K/V that QSA
                                  ///< selects (--kv-block-cache [N], a multiple of 32, default 4096); 0 = none (default).  kv_resident
                                  ///< (the ring, which main.cpp sets to 4096 for it) then counts the cache's and the bypass's rows
                                  ///< too (main.cpp adds them); Qwen4::kv_ring() takes them off.
    int kv_block_bypass = 512;    ///< slots refilled every call for blocks whose set is full (an engine option; no command-line flag)
    int kv_stage_above = 0;       ///< --kv-block-stage-above N (with --kv-block-cache): a prompt is read with the whole attention cache in VRAM
                                  ///< and, when it ends at N tokens or more, its rows are copied to pinned RAM and the cache is cut to the
                                  ///< ring + block cache; 0 = off (default)
    bool basinkv = false;         ///< opt-in BasinKV sparse KV offload & lookahead prefetch (--basinkv / --kv-sparse)
    int basinkv_resident = 2048;  ///< BasinKV GPU hot-slab budget in tokens (multiple of 256, >= 256; --basinkv-resident N)
    int basinkv_cap = 8;          ///< BasinKV max cold blocks admitted per KV head per step (1..64; --basinkv-cap N)
    std::string basinkv_index = "quest";    ///< BasinKV GPU block summary index: "quest" or "sphere" (--basinkv-index)
    std::string basinkv_kv_quant = "int8";  ///< BasinKV pinned host KV format: "int8" or "wht_int4" (--basinkv-kv-quant)
    std::string basinkv_hot_quant = "fp16"; ///< BasinKV GPU hot-slab format: "fp16" (default) or "q8_0" (--basinkv-hot-quant)
    float basinkv_alpha = -1.f;   ///< BasinKV Quest shrunk-box radius weight in [0, 1]; < 0: auto (0.25 if D>=256 else 1.0)
    float basinkv_beta = 0.10f;   ///< BasinKV SphereIndex subspace radius weight beta >= 0 (--basinkv-beta)
    bool basinkv_qsa = false;     ///< BasinKV block selection from the model's own QSA indexer instead of Quest/Sphere
                                  ///< (--basinkv-qsa, qwen4exp); keeps the learned indexer resident and scores blocks with it
    int64_t basinkv_pool_mib = 0; ///< BasinKV paged shared cold-block pool: 0 = off (static per-sequence cold tier),
                                  ///< -1 = auto, > 0 = MiB cap (--basinkv-pool-mib, --basinkv-paged = auto). CUDA/Metal.
    /// 1 = --ple-direct: a qwen4exp PLE n-gram table read row by row from disk through the Direct row reader (the
    /// Flash Next engine's own, F_NOCACHE on macOS); 0 (--ple-mmap) = the table is mapped on host, as before; -1 =
    /// auto (STRATA_PLE_DIRECT=auto): direct when host RAM < table + 8 GiB.  0 is the default, 1 on SYCL: mapped,
    /// the table's speed there followed how much of its 10.7 GB the page cache kept (an Arc B390 4K prompt at 628 to
    /// 1185 tokens/s mapped, 1120 to 1175 direct, the same logits bits).
#if defined(STRATA_GPU_SYCL)
    int ple_direct = 1;
#else
    int ple_direct = 0;
#endif
    bool ple_direct_explicit = false; ///< true when --ple-direct / --ple-mmap or STRATA_PLE_DIRECT was explicitly set
    std::string ple_gguf;         ///< --ple-gguf PATH (opt-in, qwen4exp): take per_layer_token_embd.weight from this
                                  ///< GGUF instead of the model's shards (format and width read from the file)
    bool freeze_experts = false;  ///< the experts' split held still for the whole run, as STRATA_FREEZE_EXPERTS=1
#if defined(STRATA_GPU_METAL)
    KvFmt kv_format = KvFmt::kAuto;   ///< Q8 for compatible Qwen35MoE geometry, otherwise fp16
#else
    KvFmt kv_format = KvFmt::kFp16;   ///< the K and V caches' format; fp16 by default (byte-identical path)
#endif
    int window = 0;               ///< the most tokens window() takes: the known one and guesses after it; 1: none;
                                  ///< 0: 8, or 4 where every guess keeps a copy of the recurrent state
    int partial_window = 0;       ///< --partial-window: 0 (off) or 2..8, the window a partial-cache Metal start takes
                                  ///< in place of metal_auto_window()'s 2 (wide_cap.hpp); explicit --window wins
    bool draft = true;            ///< run the block that guesses ahead, when there is one and window is above 1
    int draft_vocab = -1;         ///< the guesses come from the vocabulary's first this many tokens; 0: all of it;
                                  ///< -1: as many as the architecture's vocabulary has in order of use (guess_vocab())
    std::string draft_vocab_file; ///< opt-in curated draft vocabulary file (raw little-endian int32 token IDs, e.g.
                                  ///< terminal/data/draft_vocab.bin; qwen4exp); empty = off (byte-identical default)
    bool draft_head_q4 = false;   ///< opt-in 4-bit (Q4_0) draft LM head copy (qwen4exp, CUDA/HIP; target head untouched)
    std::string draft_model;      ///< a file of the same model to take that block from, when the model's has none;
                                  ///< for an architecture that guesses with a model of its own, that model's file
    std::string dmtp_dir;         ///< opt-in Qwen4 DMTP drafter directory (--dmtp PATH / STRATA_POLY_DMTP_DIR); empty = off
    std::string dmtp_weights;     ///< DMTP weight format (--dmtp-weights auto|nvfp4|q8|bf16 / STRATA_POLY_DMTP_WEIGHTS)
    int dmtp_full_window = -1;    ///< DMTP layer-4 full-attention window (--dmtp-full-window N / STRATA_POLY_DMTP_FULL_WINDOW); -1 = auto, 0 = uncapped
    float dmtp_conf_cut = -1.f;   ///< DMTP cumulative confidence cutoff base (--dmtp-conf-cut F / STRATA_POLY_DMTP_CONF_CUT); <0 = auto (0.35), 0 = off
    float dflash2_conf_cut = -2.f; ///< DFlash2 cumulative confidence cutoff (--dflash2-conf-cut F|auto|off / STRATA_POLY_DF2_CONF_CUT); -2 = unset (default off), -1 = auto, 0 = off, (0,1] = explicit threshold
    int tail_skip = 0;            ///< a routed expert outside VRAM that every token of a call ranks this far down or
                                  ///< further (the router's first choice is 0) is left out (--tail-skip,
                                  ///< STRATA_ROUTE_TAIL_SKIP); 0: none is
    int defer_rank = -1;          ///< opt-in Expert Deferral (--defer-rank, STRATA_DEFER_RANK): a routed expert outside
                                  ///< VRAM whose min rank across the decode/verify call (per sequence for independent
                                  ///< Inkling 2 steps) is >= defer_rank is computed
                                  ///< asynchronously on the CPU while the card advances and merged at the next MoE step
                                  ///< (-1: off, byte-identical; >=0 approximate overlap, rank 0 defers all CPU misses
                                  ///< which can affect strict JSON/tool formatting at low VRAM; last MoE step never defers)
    int route_top = 0;            ///< a token's routed experts from this place on (the router's first choice is 0) are
                                  ///< left out, in VRAM or not, where the host routes (--route-top); 0: none is
    float skip_weight = 0;        ///< in place of tail_skip: a routed expert outside VRAM whose router weight is under
                                  ///< this share of its token's experts' weight, for every token of the call, is left
                                  ///< out (--skip-weight); 0: tail_skip decides
    float prefill_skip_weight = -1.f; ///< opt-in prefill tail-cold pruning threshold (--prefill-skip-weight): -1 (default)
                                      ///< inherits skip_weight when pbias is active; 0 disables prefill pruning; (0, 1)
                                      ///< prunes cold experts at rank >= 2 on ALL batched prefills
    float gpu_skip_weight = 0.0f; ///< opt-in GPU-native pruning (--gpu-skip-weight, STRATA_GPU_SKIP_WEIGHT): drop
                                  ///< experts whose normalized routing weight rel_w < gpu_skip_weight (subject to
                                  ///< gpu_skip_min), in [0, 1); 0: off
    int gpu_route_top = 0;        ///< opt-in GPU-native pruning (--gpu-route-top, STRATA_GPU_ROUTE_TOP): cap kept
                                  ///< experts to top N in poly_route (0: off)
    int gpu_skip_min = 2;         ///< minimum experts always kept per token when gpu_skip_weight > 0 (--gpu-skip-min,
                                  ///< STRATA_GPU_SKIP_MIN; >= 1, default 2)
    bool tail_renorm = false;     ///< opt-in weight renormalization (--tail-renorm, STRATA_TAIL_RENORM=1): renormalize
                                  ///< remaining kept experts' weights after pruning to preserve original routing energy
    std::string attn_requant;     ///< Inkling 2: its attention's six matrices quantized again to this type at load
                                  ///< (q4_0, q5_0, q5_k, q6_k or iq4_nl; --attn-requant); empty: the file's types
    std::string dense_requant;    ///< Qwen4: opt-in load-time dense weight requantization (q4_k, q4_0, q5_0, q5_k or
                                  ///< iq4_nl, with optional +head suffix; --dense-requant); empty: the file's types
    bool loop_bf16 = false;       ///< Inkling 2: its loop controllers' matrices in BF16, not the file's F32 (--loop-bf16)
    float loopcd_hidden = 0.f;    ///< Inkling 2 & Looped Qwen4: optional LoopCD-Hidden extrapolation weight at loop exit, 0..1 (0 = off)
    bool loopcd_set = false;      ///< true when --loopcd-hidden was explicitly supplied (lets 0 override adapter default)
    std::string loop_adapter;     ///< Qwen4: opt-in Looped Qwen4 sidecar path (dir or .safetensors; empty = off)
    int loop_passes = 0;          ///< Qwen4: override loop pass count T (--loop-passes / --loop-depth; 0 = adapter default)
    std::string loopcd_ref;       ///< Qwen4: LoopCD-Hidden reference ("first" or "prev"; empty = adapter default)
    int prompt_int8 = -1;         ///< Inkling 2 / Gemma 4 / Qwen4: prompt products on int8 tensor cores, as on Ampere,
                                  ///< on Turing and AMD's RDNA3 / RDNA4 (gemm_iq_i8_turing()); -1: the default (Turing
                                  ///< off, AMD on); 1: --prompt-int8; 0: --no-prompt-int8, the halves and BLAS
    float cache_bias = 0;         ///< a token's few-at-a-time routing adds this to the score of each expert in VRAM
                                  ///< before it picks its experts; their weights stay the router's own
                                  ///< (--cache-bias, qwen35moe and inkling2_loop, route_cached()); 0: the router's own
                                  ///< picks
    float prefill_cache_bias = 0.f;      ///< opt-in short-increment prefill cache bias added to VRAM-resident experts
                                         ///< when total unread prompt tokens <= prefill_cache_bias_max (--prefill-cache-bias)
    int prefill_cache_bias_max = 256;    ///< max unread prompt tokens for prefill_cache_bias (0 = unlimited, or
                                         ///< kPrefillBiasMinTokens..kPrefillBiasMaxTokens; --prefill-cache-bias-max)
    bool prefill_prefetch = false;       ///< opt-in async page prefetch advisory for cold prefill experts (--prefill-prefetch)
    bool cold_expert_prefetch = false;   ///< opt-in whole-expert mmap prefetch before CPU expert calls (--cold-expert-prefetch)
    int cache_bias_from_rank = 0; ///< opt-in rank-gated --cache-bias (--cache-bias-from-rank K): keep Top-K [0..K-1]
                                  ///< completely unbiased and apply cache/consensus bias only to tail slots k >= K;
                                  ///< 0: legacy flat --cache-bias on all slots (default, byte-identical)
    float consensus_bias = 0;     ///< opt-in two-pass batch-consensus routing (--consensus-bias F): in multi-row
                                  ///< step() (R >= 2, !in_step_guesses_), bias tail slots k >= cache_bias_from_rank
                                  ///< toward VRAM U C_forced (cold experts forced by any row's unbiased Top-K); 0: off
    int expert_gpu = -1;          ///< Inkling 2: a second CUDA device (this process's number) for the routed experts
                                  ///< the first card has no room for (--expert-gpu, expert_card.hpp); -1: none
    int expert_gpu_reserve_mib = -1;   ///< VRAM that card keeps free beside them (--expert-gpu-reserve-mib); -1: 512
    std::string layer_split;      ///< the layers across the CUDA devices this process sees, in their order: "auto"
                                  ///< (by each card's free VRAM) or the first layer of each later card ("20,30");
                                  ///< empty, or one device: the current card alone
    int batch = 0;                ///< sequences beside the first, each with a state and caches of its own (bind(),
                                  ///< step()); 0: one sequence
    bool batch_mtp = false;       ///< step() takes a guess beside each sequence's token (steps_guesses())
    BatchMtpMode batch_mtp_mode = BatchMtpMode::kOff;   ///< --batch-mtp off|on|auto (off: default)
    int batch_mtp_max_seqs = 2;   ///< max active seqs speculating in partial-cache --batch-mtp auto
    float batch_mtp_min_hit = 0.60f;    ///< min decode VRAM expert hit EMA for partial-cache --batch-mtp auto
    SnapDtype snap_dtype = SnapDtype::kF32;   ///< rollback snapshot dtype (--snap-dtype f32|fp16|bf16)
    float draft_cache_boost = 1.0f;     ///< VRAM cache priority multiplier for MTP draft layer (--draft-cache-boost)
    bool draft_cache_boost_explicit = false; ///< true when --draft-cache-boost or STRATA_DRAFT_CACHE_BOOST was set
    CheckpointDtype checkpoint_dtype = CheckpointDtype::kF32;   ///< host checkpoint state dtype (--checkpoint-dtype f32|bf16|q8_0)
    bool all_logits = false;      ///< size wlogits_ / Mmq::work for sliced eval_all_logits()
    bool hc_fp8 = false;          ///< opt-in Qwen4 row-scaled FP8 E4M3 Hyper-Connection rows (--hc-fp8 / STRATA_POLY_HC_FP8=1)
    std::vector<int> stage_vram_pool_mib; ///< optional per-stage VRAM pool caps (MiB) for --layer-split elastic KV
    uint64_t host_min_free_bytes = 0;     ///< soft free-RAM floor (bytes) applied during load/mirror auto-budgeting (0 = default)
    int64_t conversation_cache_mib = 0;   ///< reserved host RAM for --conversation-cache-mib (for load-time RAM admission)
};

/// A thing a model's file may call by other names than the engine does: converters differ.
struct Names {
    const char* name;
    const char* other[2];
};

/// A tensor in VRAM in its GGUF form.  n_in is the contiguous axis.
struct Dev {
    void* p = nullptr;
    uint32_t type = 0;
    int n_in = 0, n_out = 0;
    float scale = 1.0f;   ///< on the product: an NVFP4 matrix's global scale (Engine::global_scale())
    bool planar = false;  ///< Metal opt-in: repacked in-place to 128-bit aligned Planar Q8_0 (STRATA_METAL_PLANAR_Q8=1)
};

/// What a layer has in every architecture.  Its attention's weights, and a dense FFN's, are the architecture's.
struct Layer {
    bool moe = false;
    bool mmq = false;     ///< the card has MMQ tiles for its routed experts' types (Engine::batched())
    bool fixed = false;   ///< one token's launches can be recorded and replayed for the next ones (eval()): they
                          ///< are the same for every token, or read the position on the card (Engine::at_)
    Dev attn_norm, ffn_norm;   ///< the norms ahead of the attention and of the FFN
    // MoE
    Dev gate_inp, sh_gate, sh_up, sh_down;
    const uint8_t* exp_gate = nullptr;  ///< n_expert experts back to back, in the mapped file
    const uint8_t* exp_up = nullptr;
    const uint8_t* exp_down = nullptr;
    uint32_t gu_type = 0, d_type = 0;
    size_t gu_bytes = 0, d_bytes = 0;  ///< one expert's gate (or up), and its down
    size_t gu_stride = 0;              ///< from an expert's gate to the next one's: twice gu_bytes in a file that
                                       ///< keeps an expert's gate and up in one tensor
    // up's own format (issue 103: IsValorum's NanoPlus files quantize gate and up differently); in every other file
    // these equal gu_type, gu_bytes and gu_stride, and nothing about the layer changes
    uint32_t u_type = 0;
    size_t u_bytes = 0, u_stride = 0;
    bool mixed() const { return u_type != gu_type; }
    size_t gu2() const { return gu_bytes + u_bytes; }   ///< an expert's gate and up: where its down starts in a slot
    /// True when each expert's gate and up weights are contiguous in one interleaved tensor (ffn_gate_up_exps.weight).
    bool fused_gate_up() const noexcept {
        return exp_gate != nullptr && gu_bytes > 0 && u_bytes > 0 && exp_up == exp_gate + gu_bytes &&
               u_stride == gu_stride && gu_stride >= gu_bytes && gu_stride - gu_bytes >= u_bytes;
    }
    size_t gu_step = 0;   ///< from a staged expert's gate|up to the next one's: gu2(), and in a mixed layer whole
                          ///< blocks of both types, since MMQ takes the stride in blocks (Mmq::mul)
    // NVFP4 experts converted from NVIDIA's checkpoints: each expert's global scale of gate, up and down (the
    // GGUF's ffn_*_exps.scale), on the card and here; none in any other file
    Dev s_gate, s_up, s_down;
    std::vector<float> h_s_gate, h_s_up, h_s_down;
    std::vector<uint8_t*> slot;        ///< per expert: gate | up | down in VRAM, or null
    size_t slot_bytes = 0;             ///< from a slot of the layer to the one behind it: whole blocks of both types
    std::vector<int32_t> ahead;        ///< experts a full prompt batch stages before it routes
    int trade = -1;                    ///< layers with the same number can take each other's slots: same size
    int8_t card = -1;                  ///< a few tokens' experts routed and found on the card (moe_card()): 1 yes,
                                       ///< 0 no (the architecture routes this layer on the host), -1 not tried
    // What a call of a few tokens hands the card, recorded (Engine::run()): by the call's tokens, and the head
    // also by Engine::head_key()
    std::vector<void*> heads;          ///< up to the router
    std::vector<void*> shared;         ///< the shared expert
    std::vector<void*> tail;           ///< after the experts
    std::vector<void*> card_moe;       ///< the routed experts, routed on the card (moe_card())
    /// the head of step()'s rows in one call (Engine::batch_heads()): by the rows, their sequences and head keys
    std::map<std::vector<int>, void*> rows_heads;
    /// the tail of step()'s rows in one call, where it reads them too (Engine::tail_by_rows()): by the rows, their
    /// sequences and the tail key
    std::map<std::vector<int>, void*> rows_tails;
    bool mxfp8_slots = false;          ///< opt-in STRATA_POLY_MXFP8_EXPERTS=1: cached Q8_0 slots hold MXFP8 on sm_120a
    size_t mxfp8_gu_bytes = 0;         ///< MXFP8 byte size of one expert's gate (or up) matrix
    size_t mxfp8_d_bytes = 0;          ///< MXFP8 byte size of one expert's down matrix
    bool planar_q6_n8 = false;         ///< opt-in STRATA_METAL_PLANAR_Q6K: cached Q6_K down slots hold TileQ6K_N8
#if defined(STRATA_GPU_METAL)
    void** metal_d_slots = nullptr;    ///< per-layer expert pointer table (n_expert_ entries) for narrow Metal indirect residency
#endif
};

/// A routed expert is run from the VRAM cache or on the CPU when tokens come a few at a time, as an answer's do
/// (gpu_experts, cpu_experts), and in a prompt batch from the cache or the staging buffer (batch_*).
struct Stats {
    int64_t tokens = 0, gpu_experts = 0, cpu_experts = 0, batch_cached = 0, batch_staged = 0;
    int64_t swapped_experts = 0;   ///< experts that took a cached one's slot (follow())
    int64_t tail_experts = 0;      ///< a token's experts left out by Options::tail_skip
    int64_t deferred_experts = 0;  ///< CPU-missed experts deferred to the next MoE step by Options::defer_rank
    int64_t multi_bell_serves = 0; ///< multi-row step() mailboxes served with CPU misses, including graph replays
    int64_t multi_bell_deferred = 0; ///< of those, mailboxes with deferred CPU work
    int64_t ahead_sent = 0, ahead_used = 0;   ///< experts uploaded ahead of their layer (vram_ahead()), and run so
    int64_t warm_pin_swaps = 0;   ///< promotions uploaded directly from the bounded pinned subset
    int64_t tmac_cpu_experts = 0;  ///< CPU experts computed through T-MAC bit-plane LUT kernels
    int64_t htod_bytes = 0;        ///< expert weight bytes transferred host-to-device (staging, ahead, swaps)
    int64_t htod_count = 0;        ///< number of expert HtoD transfer batches/uploads
    double cpu_ms = 0, route_wait_ms = 0, stage_wait_ms = 0;
};

struct PleTableStats {
    bool active = false;
    uint64_t requests = 0;
    uint64_t cache_hits = 0;
    uint64_t reads = 0;
    uint64_t bytes = 0;
    double wait_ms = 0.0;
};

struct HostKvCacheStats {
    bool active = false;
    uint64_t calls = 0;
    uint64_t missed = 0;
    uint64_t bypassed = 0;
    int selected_max = 0;
};

/// The most likely token of n logits: the first of the largest.
int most_likely(const float* logits, int n);

/// Compile-time and runtime ABI layout fingerprint shared across engine.cpp, main.cpp, and every Engine subclass TU.
/// Prevents stale incremental objects compiled against an older engine.hpp from silently linking with shifted
/// Options/Engine fields or wrong vtable slots (issues #439, #448, #492).
/// Bump kPolyEngineAbiRev whenever virtual methods on Engine or same-size fields in Options/Engine are reordered.
constexpr uint32_t kPolyEngineAbiRev = 57;

struct PolyOptionsAbiLayout {
    size_t opt_size;
    size_t kv_off;
    size_t draft_off;
    size_t draft_model_off;
    size_t attn_requant_off;
    size_t batch_off;
};

struct PolyEngineAbiLayout {
    PolyOptionsAbiLayout opt;
    size_t layer_size;
    size_t stats_size;
    size_t eng_size;
    size_t eng_opt_off;
    size_t eng_dg_off;
    size_t eng_split_off;
};

class Engine;

template <size_t OptSize, uint32_t Rev>
void verify_poly_options_abi(const PolyOptionsAbiLayout& tu_layout, const char* tu_name);

template <size_t OptSize, size_t LayerSize, size_t StatsSize, size_t EngSize, uint32_t Rev>
void verify_poly_engine_abi(const Engine* self, const PolyEngineAbiLayout& tu_layout, const char* tu_name);

inline PolyOptionsAbiLayout poly_options_abi_layout(const Options& o) noexcept {
    const char* const base = reinterpret_cast<const char*>(&o);
    return {
        sizeof(Options),
        static_cast<size_t>(reinterpret_cast<const char*>(&o.kv_format) - base),
        static_cast<size_t>(reinterpret_cast<const char*>(&o.draft) - base),
        static_cast<size_t>(reinterpret_cast<const char*>(&o.draft_model) - base),
        static_cast<size_t>(reinterpret_cast<const char*>(&o.attn_requant) - base),
        static_cast<size_t>(reinterpret_cast<const char*>(&o.batch) - base),
    };
}

inline void check_options_abi(const Options& o, const char* tu_name) {
    verify_poly_options_abi<sizeof(Options), kPolyEngineAbiRev>(poly_options_abi_layout(o), tu_name);
}

class Mmq;
class ExpertCard;

#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_SYCL)
/// Attach an explicit workspace to a cuBLAS handle (called after cublasSetStream under STRATA_POLY_TRIM_STACK=1).
void blas_set_workspace(void* blas, void* ws, size_t bytes);
#endif
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
/// Pack n FP32 recurrent-state values into BF16 (round-to-nearest-even) for rollback snapshots.
void f32_to_bf16(const float* x, uint16_t* out, size_t n, void* stream);
/// Pack n FP32 recurrent-state values into IEEE FP16, clamping and flagging *ovf on >65504 or non-finite values.
void f32_to_f16_snap(const float* x, uint16_t* out, size_t n, uint32_t* ovf, void* stream);
#endif

/// A piece of Engine's pinned mirror of the experts outside VRAM: the process's own memory pinned by
/// cudaHostRegister(), or cudaMallocHost()'s.
struct MirrorPiece {
    uint8_t* base = nullptr;
    size_t bytes = 0;
    bool registered = false;
};

/// A picture in a sequence: n rows that stand where n tokens would, each the vision encoder's output for a patch,
/// as wide as a token's embedding.  The patches come line after line, nx to a line.
struct Image {
    int64_t at = 0;   ///< the sequence's row its first one takes
    int n = 0, nx = 0;
    const float* rows = nullptr;
};

/// Per-stage elastic KV capacity ceiling reported at startup for --layer-split runs (Basalt 10959cc1).
struct StageKvCeiling {
    int stage = 0;
    int device = 0;
    int lo_layer = 0;
    int hi_layer = 0;
    int64_t max_tokens = 0;         ///< max total KV tokens this stage can back across all sequences
    int64_t coordinated_tokens = 0; ///< minimum max_tokens across all stages in the split pipeline
    size_t kv_bytes_for_coord = 0;  ///< KV VRAM bytes this stage needs for coordinated_tokens
    size_t spare_bytes = 0;         ///< elastic VRAM headroom (pool + evictable expert cache + free) on this stage
    size_t row_bytes = 0;           ///< bytes per KV row on this stage across all attention layers
};

class Engine {
public:
    Engine();
    virtual ~Engine();
    Engine(const Engine&) = delete;
    Engine& operator=(const Engine&) = delete;

    /// The engine of the architecture the model file names, loaded.  Throws std::runtime_error, as do eval and
    /// the other calls that touch the device.
    static std::unique_ptr<Engine> open(const Options& o);
    void load(const Options& o);

    int n_vocab() const { return n_vocab_; }
    virtual int unpadded_vocab() const { return next_ ? next_->unpadded_vocab() : n_vocab_; }
    /// The rows of the output a guess is picked from.  A guess that is never right costs a window's place and no
    /// token, so the rare tokens may be left out, where the vocabulary has the common ones first.
    int draft_rows() const {
        const int v = opt_.draft_vocab >= 0 ? opt_.draft_vocab : guess_vocab();
        return v > 0 ? std::min(v, n_vocab_) : n_vocab_;
    }
    int n_embd() const { return n_embd_; }
    int max_context() const { return opt_.max_context; }
    /// --basinkv-pool-mib / --basinkv-paged: the BasinKV cold blocks come from one pool shared by all sequences.
    bool basinkv_paged() const { return opt_.basinkv && opt_.basinkv_pool_mib != 0; }
    int threads() const { return workers_ ? workers_->threads() : 0; }
    /// fn(0..n-1) on the CPU threads, returning when all are done (Workers::run()); fn must not throw.
    void on_threads(int n, const std::function<void(int)>& fn) {
        if (workers_) workers_->run(n, fn);
        else for (int i = 0; i < n; ++i) fn(i);
    }
    /// The NUMA node the CPU threads were kept on, why it was chosen, and the share of the experts' pages it holds; -1: no node chosen.
    int numa_node() const { return node_; }
    LinuxNumaReason numa_reason() const { return node_reason_; }
    double numa_share() const { return node_share_; }
    int64_t pos() const { return pos_; }
    int64_t meta_u(const char* key, int64_t fallback) const;
    /// The mapped bytes of each of the model's files, the one with the metadata first; {nullptr, 0} for a file
    /// without tensors.
    std::vector<std::pair<const uint8_t*, size_t>> model_views() const;
    /// --kv as load() settled it, as a number: a session file is bound to it.
    int kv_format() const { return (int) opt_.kv_format; }
    /// What --kv asked for, in the two short forms an architecture's code reads: the int8 codes/delta cache
    /// (both sides, or the keys' side alone under int8k).
    bool int8() const { return opt_.kv_format == KvFmt::kInt8 || opt_.kv_format == KvFmt::kInt8K; }
    bool int8k() const { return opt_.kv_format == KvFmt::kInt8K; }

    /// Forget the sequence.
    void reset();
    /// STRATA_FREEZE_EXPERTS: lift the freeze for the caller's own cache change (the serve VRAM
    /// resize); refreeze_experts() puts it back, and the resized cache is what every request reads.
    void unfreeze_experts();
    void refreeze_experts();
    /// The most tokens one eval() takes.
    int max_rows() const { return rows_; }
    /// Per-stage elastic KV ceilings (tokens + MiB) across all split stages (or single stage if unsplit).
    std::vector<StageKvCeiling> kv_ceilings() const;
    int stage_count() const;
    int stage_cached_experts(int stage) const;
    int stage_total_experts(int stage) const;
    bool stage_bell_active(int stage, int n = 1) const;
    int64_t stage_swapped_experts(int stage) const;
    int64_t stage_kv_rows(int stage) const;
    size_t stage_vpool_bytes(int stage) const;
    size_t stage_arena_bytes(int stage) const;
    int mtp_bounce_cap_rows() const { return h_mtp_bounce_rows_; }
    int mtp_bounce_last_rows() const { return mtp_bounce_last_rows_; }
    int64_t mtp_bounce_total_rows() const { return mtp_bounce_total_rows_; }
    int pass_rows_allocated() const { return h_pass_rows_; }
    /// Feed n tokens from position pos().  With want_logits, logits() then holds the scores of the token after the
    /// last one.
    void eval(const int32_t* tokens, int n, bool want_logits);
    void eval_all_logits(const int32_t* tokens, int n,
                         const std::function<void(int off, int count, const float* block)>& on_slice);
    const float* logits() const { return next_ ? next_->logits() : h_logits_; }
    /// Feed n tokens of a prompt, none of them a picture's row, as eval() without logits would in calls of
    /// max_rows(): the same tokens a call.  With experts outside the cache it is faster than those calls, the
    /// more the more of them n is; under stage_ahead tokens it makes those calls.  The result is the calls' own
    /// bit for bit, but for a call of fewer than stage_ahead tokens beside others: its experts' sums are split as a
    /// larger call's, not as on its own.
    ///
    /// A mark is a place inside the read where the caller would have stopped between two calls: `at` of the
    /// read's tokens come before it.  The calls end there as they would have, and `state`, when it is not null,
    /// gets what save_state() gives at that place.  The marks rise, each above 0 and below n.
    struct Mark {
        int at;
        uint8_t* state;
    };
    int max_read() const { return read_rows_; }
    /// `turn`, when given, is asked each time the read's tokens are through one more layer (or, where the read
    /// is its calls one by one, through one more call), with how many of how many that is.  False gives the read
    /// up: read() returns false, and what the engine holds from pos() on is spoiled, its recurrent state and a
    /// window layer's rows among it.  The caller goes back to a state saved before (load_state()) or resets.
    ///
    /// `co`: prompts (or uncached suffixes from `start_pos`) of other sequences read in the same pass (Strata's BCO):
    /// each sequence must already be positioned at `start_pos` (0 after reset(), or a shared prefix copied via
    /// copy_seq()).  Their calls go through each layer beside the read's own, so the experts a layer copies through
    /// VRAM serve them all, and through the routed experts together (layer_pack()).  Text only, one card, and a
    /// read longer than a call (co_reads()).  Their sequences are at `start_pos + n` after a successful read, or
    /// reset cleanly if the read is canceled or fails mid-way.
    struct CoRead {
        int seq;
        const int32_t* tokens;
        int n;
        int64_t start_pos = 0;
    };
    bool co_reads() const { return !next_ && !split_ && read_rows_ > rows_ && reads_by_layer(); }
    /// True when `read(..., want_last_logits=true)` can evaluate the prompt's last token inside the final
    /// prefill batch and produce next-token FP32 logits directly without splitting out a separate `eval(1, true)`.
    virtual bool can_read_with_logits() const noexcept {
#if defined(STRATA_GPU_METAL)
        return !next_ && !split_ && all_cached() && !(opt_.moe_agg && supports_moe_agg());
#else
        return !next_ && !split_ && all_cached();
#endif
    }
    /// True when a short trailing segment after `mark_row` (e.g. 5-token chat `turn_at` header) can be merged
    /// into a single `call_rows` prefill pass with an in-pass recurrent-state snapshot at `mark_row` (avoiding a
    /// full second 40-layer pass over all model weights).
    virtual bool supports_in_pass_mark(int call_rows, int mark_row) const noexcept {
        (void) call_rows;
        (void) mark_row;
        return false;
    }
    bool read(const int32_t* tokens, int n, const Mark* marks = nullptr, int n_marks = 0,
              const std::function<bool(int, int)>* turn = nullptr, const CoRead* co = nullptr, int n_co = 0,
              bool want_last_logits = false);
    /// Pre-grow the bound sequence's attention caches once for a prompt reaching `end` rows before a multi-chunk
    /// read() loop (Metal balanced + kv_grow only; no-op elsewhere or when `end` is out of range or already covered).
    void prepare_prompt_kv(int64_t end);
    /// The prompt's reads are done: the expert cache takes back what Options::stage_read_mib lent the staging
    /// buffer, and balanced Metal releases temporary prefill buffers and optionally reclaims/warm-reseeds VRAM.
    /// window() and step() do it too, if the caller has not.  Pass allow_refill=false on paths about to
    /// yield or reset (e.g. cancel / BYIELD / error cleanup) so Metal skips reloading expert slabs from disk.
    void end_read(bool allow_refill = true);
    /// Synchronize the compute stream across this card and any later layer-split stages.
    void sync_stream(const char* what = "sync");
    bool stage_fit() const {
#if defined(STRATA_GPU_METAL)
        return opt_.metal_balanced && opt_.stage_fit && opt_.stage_mib <= 0;
#else
        return false;
#endif
    }
    bool metal_kv_grow_balanced() const {
#if defined(STRATA_GPU_METAL)
        return opt_.metal_balanced && opt_.kv_grow;
#else
        return false;
#endif
    }
    bool moe_agg() const {
#if defined(STRATA_GPU_METAL)
        return opt_.moe_agg;
#else
        return false;
#endif
    }
    static size_t metal_stage_fit_bytes(size_t step_max, size_t down_max, int target_cold, bool ring,
                                        size_t min_bytes, size_t cap_bytes) noexcept;
    static int metal_stage_fit_target(int cold, int n_expert, bool small_ram, bool ring) noexcept;
    static size_t metal_ring_half_bytes(size_t stage_bytes) noexcept;
    static int metal_ring_half_for_layer(size_t half_bytes, size_t step, size_t down) noexcept;
    static constexpr size_t kDefaultReadBytes = size_t(2048) << 20;   ///< matches runtime.hpp's kReadBytes
    static size_t compute_metal_read_bytes_cap(const char* env_raw, uint64_t total_ram_bytes,
                                               size_t default_read_bytes = kDefaultReadBytes,
                                               bool is_apple10 = false);
    static int compute_read_rows(int rows, int max_context, size_t r_bytes, size_t read_bytes_cap) noexcept;
    static int parse_stage_uncached_env(const char* raw);
    static bool compute_stage_uncached(int env_mode, bool has_nocache, bool is_unified_metal, bool all_cached,
                                       bool lock_experts, bool has_ram_pool, size_t outside_bytes,
                                       size_t ram_avail, size_t ram_headroom) noexcept;
    static size_t compute_metal_cover_shrink_target(size_t held_bytes, size_t room, size_t peak,
                                                    size_t min_cut, size_t budget_target) noexcept;
    struct MetalCoverGrowthItem {
        size_t old_capacity = 0;
        size_t new_capacity = 0;
    };
    struct MetalCoverSequentialPlan {
        size_t peak_bytes = 0;
        size_t net_delta_bytes = 0;
        size_t transient_freed_bytes = 0;
    };
    static MetalCoverSequentialPlan compute_metal_cover_sequential_peak(
        const std::vector<MetalCoverGrowthItem>& items);
    static bool parse_metal_basinkv_qsa_prefill_env(const char* raw);
    static int compute_metal_agg_rr_cap(int base_rr_cap, int win_rows, int n_used,
                                        uint64_t total_ram_bytes, size_t avail_bytes,
                                        bool all_cached, size_t bytes_per_row) noexcept;
    static int compute_metal_moe_i8_rr_cap(int wide_rr_cap, int base_rr_cap, size_t dq_max,
                                           int64_t n_embd, int64_t n_ff_exp, int64_t gu_rows) noexcept;
    static bool prefer_metal_agg_over_mpp(int all_tokens, uint64_t total_ram_bytes,
                                          bool is_apple10, bool moe_mpp_explicit, bool autotune_on) noexcept;
    static int effective_metal_agg_window(int configured_window, bool explicit_env, bool all_cached,
                                          uint64_t total_ram_bytes, bool is_apple10, bool autotune_on) noexcept;
    static int default_metal_moe_dq_min_rows(int configured_min_rows, bool explicit_env, bool all_cached,
                                             uint64_t total_ram_bytes, bool is_apple10, bool autotune_on,
                                             int win_tokens) noexcept;
    static constexpr int kDraftWarmExperts = 16;
    static double compute_unprofiled_draft_seed(std::vector<double> trunk_values);
    static double compute_draft_candidate_value(double raw_used, size_t bytes, int e, double draft_boost,
                                                bool explicit_boost, bool has_prior, bool draft_unprofiled,
                                                double draft_seed_value) noexcept;
#if defined(STRATA_GPU_METAL)
    static uint64_t metal_system_ram_bytes();
    static bool parse_metal_bool_env(const char* raw, const char* name);
    static int parse_metal_end_read_stage_free_env(const char* raw);
    static int parse_metal_end_read_unclamp_env(const char* raw);
    static int parse_metal_end_read_reseed_env(const char* raw);
    static int parse_metal_end_read_reseed_max_env(const char* raw);
    static int parse_metal_pool_reseed_inplace_env(const char* raw);
    static int parse_metal_moe_agg_window_env(const char* raw, uint64_t total_ram_bytes);
    static int parse_metal_moe_agg_window_env(const char* raw);
    struct AggWindow {
        int p0 = 0;
        int p1 = 0;
        int tokens = 0;
    };
    static bool metal_agg_defer_gr_enabled() noexcept;
    static std::vector<AggWindow> partition_agg_windows(const int* pack_m, int n_packs, int max_window);
    static bool should_agg_win_outer(bool agg_base_ok, bool has_next, bool has_pass, bool all_cached_now,
                                     size_t n_windows, bool has_agg_win, bool has_defer_layer,
                                     bool defer_gr_enabled) noexcept;
#endif
    /// Optional hint from caller before a multi-chunk prompt read loop giving the total target prompt length,
    /// allowing sliding-window drafters (DFlash2/DMTP) to skip D2H/context work for tokens outside the final window.
    virtual void set_prompt_end_hint(int64_t end_pos) { (void) end_pos; }
    /// Optional whole-prompt lookahead hook called before a chunked read() loop with the unread prompt slice
    /// `[pos0 .. pos0 + total_n)`, enabling prompt-wide PLE deduplication and cross-window async prefetch.
    virtual void prompt_begins(const int32_t* tokens, int64_t pos0, int64_t total_n) {
        if (next_) next_->prompt_begins(tokens, pos0, total_n);
    }

    /// Whether the architecture reads pictures.
    virtual bool sees() const { return false; }
    /// The pictures of the sequence, in its order, in place of the ones set before.  eval() reads a row that lies
    /// in one from the picture and not from its token, so their rows must stay where they are while tokens are
    /// read.  A sequence that is come back to must get the pictures it was read with.
    void images(const Image* im, int n);
    /// Of m rows from row `at`, how many the next eval() takes.  An architecture whose pictures' rows see each
    /// other takes a picture in a call of its own, which can be more than m.
    virtual int64_t whole(int64_t at, int64_t m) const { (void) at; return m; }

    /// Guessed tokens.  window() feeds t tokens from pos(): the first is the one that is known, each of the others a
    /// guess at what follows the one before it.  logits_of(i) then holds the scores of the token after the i-th, so
    /// the guesses can be checked, and keep(n) makes the first n tokens part of the sequence and forgets the rest.
    /// What a kept token computed is what eval() would have computed for it.
    int max_window() const { return opt_.window; }
    /// --partial-window widened this start's window (wide_cap.hpp): the draft block's guesses then go through WideCap.
    bool partial_window_on() const { return partial_window_on_; }
    void window(const int32_t* tokens, int t, const PolyTreeSpec* tree = nullptr,
                const PolyTreeSpec16* tree16 = nullptr);
    const float* logits_of(int i) const {
        return next_ ? next_->logits_of(i) : (wlogits_host_ ? wlogits_host_ : h_wlogits_) + (size_t) i * n_vocab_;
    }
    /// The next step() leaves its rows' most likely tokens (picked()) on the host in place of their scores, which
    /// stay on the card: the scores of 8 rows of Qwen3.6 are 7.9 MB to copy and to search on the host.  On one card;
    /// a step() takes it back.  picked() is the token either way.
    void step_picks(bool keep_logits = false) {
        step_picks_ = !next_;
        step_picks_keep_logits_ = !next_ && keep_logits;
    }
    int32_t picked(int i) const;
    /// On-demand host-readable logits for row `i` after a picks-only window() / step() / burst_window() called with
    /// keep_logits=true (lock-free zero-copy on Metal UMA; mutex-serialized single-row D2H copy on discrete GPUs).
    const float* logits_of_picked(int i) const;
    /// On-demand host-readable logits after a picks-only single-token eval() called with keep_logits=true
    /// (lock-free zero-copy on Metal UMA; mutex-serialized D2H copy on discrete GPUs).
    const float* logits_picked() const;
    /// The same for the next eval() of one token with its logits, or the next window(): picked(i) is row i's most
    /// likely token, and logits() / logits_of() are not copied to the host (Inkling 2's 201,024 scores are 0.8 MB to
    /// copy and to search a token).  On a layer split the last card picks: it has the logits.
    void eval_picks(bool keep_logits = false) {
        if (next_) next_->eval_picks(keep_logits);
        else {
            eval_picks_ = true;
            eval_picks_keep_logits_ = keep_logits;
        }
    }
    void keep(int n, const PolyCommitPath* path = nullptr);

    /// Opt-in AIMD burst lookup verification (STRATA_POLY_LOOKUP_AIMD=1): verifies up to `max_burst_window()`
    /// tokens (up to 64 when prompt buffers are resident, 15 when VMM-lent) in a single batched forward pass,
    /// evaluating LM head slices of `wlogits_rows_` and stopping immediately when `on_slice(off, count)` returns false.
    /// Zero extra VRAM allocated. Must be followed by `burst_keep(accepted_n)`.
    int max_burst_window() const;
    /// SYCL: no burst.  Its rows go through run() as a prompt's do, whose products and attention add in another order
    /// than a token's alone or a window's: the tokens it keeps would differ in their last bits from the same tokens
    /// without guesses (strata-poly's rule on SYCL: guesses change the speed, never the bits).
#if defined(STRATA_GPU_SYCL)
    virtual bool can_burst_window() const { return false; }
#else
    virtual bool can_burst_window() const { return !next_ && !split_; }
#endif
    void burst_window(const int32_t* tokens, int t, bool picks,
                      const std::function<bool(int off, int count)>& on_slice, bool keep_logits = false);
    void burst_keep(int n);

    /// Some files carry a block that guesses ahead: one layer that takes a token and the model's output for the
    /// token before it, and gives what the model would likely say after the token.  drafts(): it is there and runs.
    /// draft(token, 0, &p) takes the token at pos(), picked and not fed yet, and returns the guess at the one after
    /// it; draft(guess, i, &p) for i = 1, 2, ... then guesses on from the i-th guess, with the block's own output
    /// in the model's place.  p is the probability the block gives what it returns.  pos() + i must be inside the
    /// context.  logits() is left alone.  An architecture may guess with a small model of its own instead of a
    /// block (draft_step()); the calls are the same.  A model trained to guess a block of tokens at once may guess
    /// them itself (block_mask(), under STRATA_BLOCK_GUESS=1): draft(token, 0, &p) makes a window's guesses in one
    /// call, and the calls after it return them, whatever guess they are given.  It does so only while the card holds
    /// every expert: the block runs the whole model, and with experts on the CPU it cost more than its right guesses
    /// saved (Clover on an 8 GB laptop wrote 57.7 tokens/s after a 32K prompt with its guesses, 61.6 without).
    bool drafts() const { return next_ ? next_->drafts() : draft_ || (block_guess_ && (own_blocks() || all_cached())); }
    /// The guesses of a window come out of draft(token, 0, &p) together: asking for one more costs nothing.
    bool guesses_at_once() const { return next_ ? next_->guesses_at_once() : block_guess_; }
    /// True when the active model family supplies its own block drafter (e.g. DFlash2), independent of all_cached().
    bool has_own_blocks() const { return next_ ? next_->has_own_blocks() : own_blocks(); }
    /// True when an active bit-plane LM head fast path is ready for exact greedy argmax picks.
    bool has_bitplane_picks() const { return next_ ? next_->has_bitplane_picks() : bitplane_picks_ready(); }
    /// Opt-in Hybrid DFlash2 (active=1 DFlash2 / active>=2 --batch-mtp) via STRATA_POLY_HYBRID_DF2=1.
    bool hybrid_df2_active() const { return !next_ && !split_ && hybrid_df2_enabled() && own_blocks(); }
    /// Native multi-concurrency batched DFlash2 speculative decoding (Metal step_multi or CUDA step_batch).
    virtual bool batch_df2_active() const { return !next_ && !split_ && supports_batch_df2(); }
    virtual bool supports_batch_df2() const { return false; }
    virtual int batch_df2_max_rows() const { return 0; }
    virtual int batch_df2_block_size() const { return 0; }
    virtual bool batch_df2_slot_ready(int seq) const {
        (void) seq;
        return false;
    }
    virtual bool draft_batch_df2(const int* seqs, const int32_t* anchors, const int64_t* pos0, const int* n_new, int n,
                                 int max_drafts, int32_t* out_drafts, float* out_probs, bool use_step_taps = false,
                                 const int* step_first = nullptr) {
        (void) seqs;
        (void) anchors;
        (void) pos0;
        (void) n_new;
        (void) n;
        (void) max_drafts;
        (void) out_drafts;
        (void) out_probs;
        (void) use_step_taps;
        (void) step_first;
        return false;
    }
    /// Multi-row concurrent batch verify step (for native Batched DFlash2).
    /// Feeds `row_counts[i]` tokens for `seqs[i]` contiguously in `tokens`; optional `pad_mask[i] != 0` marks
    /// a fixed-graph dummy pad slot (settled with kept[i] = 0). Must be followed by keep_step_batch().
    void step_batch(const int* seqs, const int32_t* tokens, const int* row_counts, int n,
                    const uint8_t* pad_mask = nullptr);
    /// Commit `kept[i] in [0..row_counts[i]]` tokens per sequence from the pending step_batch() call.
    void keep_step_batch(const int* kept);
    /// True when the bound sequence's external block drafter needs a 1-token eval() seed before block drafting.
    virtual bool df2_needs_seed() const { return false; }
    /// Ask the next greedy window() (with eval_picks()) to fuse GPU accept + draft block before its single sync.
    void fuse_draft_next() { fuse_draft_ = true; }
    virtual bool can_fuse_draft() const { return false; }
    virtual int draft_block_cap() const { return opt_.window; }
    /// True when the active block drafter supports self-speculative 2nd-block extension (Wave 2A: B=8 -> B=15).
    virtual bool can_draft_extend() const { return false; }
    /// True when opt-in Metal solo DFlash2 2-block chaining calibration is active (STRATA_METAL_SOLO_DF2_CHAIN=1).
    virtual bool solo_df2_chain_tuned() const { return false; }
    /// Default dcut minimum marginal slope (fraction of one_ per extra token) when STRATA_POLY_DCUT_MIN_SLOPE is unset.
    double default_dcut_min_slope() const noexcept;
    /// Effective DFlash2 cumulative confidence cutoff (0 = off, (0, 1] = threshold).
    /// Explicit CLI (--dflash2-conf-cut) wins over STRATA_POLY_DF2_CONF_CUT; default off.
    float effective_dflash2_conf_cut() const noexcept;
    /// Extend the last Block 1 draft from `anchor2` at position `pos() + offset` into `toks`/`probs`.
    /// Returns number of additional drafted tokens written (0 if unsupported/unavailable).
    virtual int draft_extend(int32_t /*anchor2*/, int /*offset*/, int32_t* /*toks*/, float* /*probs*/) { return 0; }
    /// True when DMTP drafter is active (already applies its own adaptive confidence cut inside guess_block()).
    virtual bool is_dmtp_active() const { return false; }
    bool fused_draft_ready() const { return fused_draft_ready_; }
    virtual void finish_fused_draft() {}
    virtual void clear_fused_draft() { fused_draft_ready_ = false; }
    /// True when the engine supports B<=8 lossless greedy tree verify (Lattice-DDTree).
    virtual bool tree_verify_supported() const { return false; }
    bool can_tree_verify(int t) const { return tree_verify_active(t); }
    /// Active depth-decay factor applied by the drafter's tree selector (for spine conditional prob recovery).
    virtual float tree_depth_decay() const { return 0.96f; }
    /// Non-null when the last guess_block() produced a B<=8 tree topology eligible for tree verify.
    virtual const PolyTreeSpec* block_tree() const { return nullptr; }
    /// True when the engine supports B<=16 Metal Apple10 solo speculative tree verify (STRATA_METAL_TREE_VERIFY=1).
    virtual bool tree16_verify_supported() const { return false; }
    /// Target verify bucket size (0 when OFF/Apple9, else 8/12/16) for sizing h_block_/wlogits_rows_.
    virtual int tree16_window_cap() const { return 0; }
    bool can_tree16_verify(int t) const { return tree16_verify_active(t); }
    /// Non-null when the last guess_block() produced a B<=16 tree topology eligible for Metal Apple10 solo tree verify.
    virtual const PolyTreeSpec16* block_tree16() const { return nullptr; }
    /// Request-level gate updated before draft() so T>0 / XGrammar / Leviathan / OOM-fallback requests stay linear.
    void set_tree16_request_allowed(bool allow) { tree16_request_allowed_ = allow; }
    int block_drafts() const { return block_n_; }
    int32_t block_token(int i) const { return h_block_[i].token; }
    float block_prob(int i) const { return h_block_[i].prob; }
    /// Test only: the calls read()'s layer-major path gave the draft block's rows (draft_rows()) on the card that has
    /// the block, since load.  Two or more in one read are back-to-back refills of its pinned input rows.
    int64_t read_draft_calls_for_test() const { return next_ ? next_->read_draft_calls_for_test() : read_draft_calls_; }
    int32_t draft(int32_t token, int i, float* prob);
    /// Whether a call since the last time this was asked recorded launches for replaying, which takes far longer
    /// than the call does afterwards: its time says nothing of the calls to come.
    bool took_record() {
        const bool later = next_ && next_->took_record();
        return std::exchange(recorded_, false) || later;
    }

    // A sequence's state, to leave the sequence and come back to it.  The recurrent layers have a state that
    // every token changes.  Each token also leaves a row in the attention caches, which stays as it was written.
    // On several cards: the first card's part, then the next one's.
    CheckpointDtype checkpoint_dtype() const { return opt_.checkpoint_dtype; }
    bool checkpoint_bf16() const { return opt_.checkpoint_dtype == CheckpointDtype::kBF16; }
    bool checkpoint_packed() const { return opt_.checkpoint_dtype != CheckpointDtype::kF32; }
    size_t state_bytes() const { return card_state_bytes() + (next_ ? next_->state_bytes() : 0); }
    /// Raw GPU-staged checkpoint state size (FP32 recurrent state + verbatim extra_bytes()), summed across cards.
    /// Equals state_bytes() under default kF32; read() / read_groups() always write raw_state_bytes() into marks.
    size_t raw_state_bytes() const { return card_raw_state_bytes() + (next_ ? next_->raw_state_bytes() : 0); }
    size_t row_bytes() const { return card_row_bytes() + (next_ ? next_->row_bytes() : 0); }
    virtual std::string row_format_tag() const { return next_ ? next_->row_format_tag() : std::string{}; }
    /// The bytes of the mapped files that the cards' expert caches hold, on every card.
    size_t cached_file_bytes() const;
    size_t covering(int pct) const;
    /// The recurrent state at pos(), state_bytes() long.
    void save_state(uint8_t* dst);
    /// Compact raw_state_bytes() (written by read()/read_groups()) into each card's idle h_state_ scratch,
    /// allowing Conversations::read() to release the raw blob before allocating the smaller state_bytes() blob.
    /// Must only be called when no read() / behind_states copy is active (in_read_ == false, Settle completed).
    void pack_state_stage(const uint8_t* raw);
    /// Copy the compacted state_bytes() staged by pack_state_stage() into dst.
    void pack_state_take(uint8_t* dst) const;
    /// Back to position `pos` with the recurrent state it had there.  The rows before pos must be the sequence's.
    /// With `src == nullptr` (live rewind to `pos <= pos()`), rewinds directly without restoring a snapshot when
    /// `pos >= live_trim_floor()`.
    void load_state(const uint8_t* src, int64_t pos);
    /// Earliest token position `at <= pos()` to which the currently live bound sequence can be rewound
    /// directly without a saved checkpoint (0 for pure stateless KV; INT64_MAX when live rewind is unsupported,
    /// e.g. recurrent GDN/SSM models or when the SWA ring has overwritten older rows).
    virtual int64_t live_trim_floor() const {
        const int64_t local = card_state_bytes() == 0 ? 0 : INT64_MAX;
        return next_ ? std::max(local, next_->live_trim_floor()) : local;
    }
    /// The rows of positions [first, first + n), n * row_bytes() long: layer after layer, a layer's rows together.
    void save_rows(int64_t first, int64_t n, uint8_t* dst);
    /// Rows [first, first + n) out of what save_rows wrote for [from, from + count).
    void load_rows(const uint8_t* src, int64_t from, int64_t count, int64_t first, int64_t n);

    const Stats& stats() const;
    virtual PleTableStats ple_table_stats() const {
        return next_ ? next_->ple_table_stats() : PleTableStats{};
    }
    virtual HostKvCacheStats host_kv_cache_stats(bool allow_sync = true) {
        return next_ ? next_->host_kv_cache_stats(allow_sync) : HostKvCacheStats{};
    }
    /// Between requests, and once after the load: of the experts the card has, the pages of the half used most
    /// lately leave this process's working set (after the load only under Options::ram_experts_mib), and so do the
    /// CPU's experts' under Options::ram_experts_mib and cuBLAS's pages; the pinned memory only a long prompt needs
    /// is given back.
    void trim();
#if defined(STRATA_GPU_METAL)
    /// Prime one-token serve graphs before accepting requests.
    void warmup_serve_graphs();
    /// Resolve effective Metal prompt_batch from options, small-RAM cap, hw_topo, and STRATA_METAL_AUTOTUNE.
    static int resolve_metal_prompt_batch(const Options& opt, size_t small_ram_cap) noexcept;
#endif
    static constexpr int kBatchBlockRing = 1024;            ///< per-seq ring rows when --batch > 0 combines with --kv-block-cache
    static constexpr int kPrefillBiasMinTokens = 32;        ///< matches runtime.hpp's kStageRows
    static constexpr int kPrefillBiasMaxTokens = 1048576;   ///< upper bound for --prefill-cache-bias-max (0 = unlimited)
    float prefill_cache_bias() const { return opt_.prefill_cache_bias; }
    int prefill_cache_bias_max() const { return opt_.prefill_cache_bias_max; }
    float prefill_skip_weight() const { return opt_.prefill_skip_weight; }
    bool prefill_prefetch() const { return opt_.prefill_prefetch; }
    bool cold_expert_prefetch() const { return cold_expert_prefetch_; }

    /// Request-level unread prompt token scope for opt-in short-increment prefill cache bias (propagates to next_).
    void set_prefill_request_tokens(int n) {
        prefill_request_tokens_ = n > 0 ? n : 0;
        if (next_) next_->set_prefill_request_tokens(prefill_request_tokens_);
    }
    int prefill_request_tokens() const { return prefill_request_tokens_; }
    struct PrefillScope {
        Engine& e;
        int prev;
        PrefillScope(Engine& eng, int n) : e(eng), prev(eng.prefill_request_tokens()) {
            e.set_prefill_request_tokens(n);
        }
        ~PrefillScope() { e.set_prefill_request_tokens(prev); }
        PrefillScope(const PrefillScope&) = delete;
        PrefillScope& operator=(const PrefillScope&) = delete;
    };

    int cached_experts() const { return cached_ + (next_ ? next_->cached_experts() : 0); }
    /// The RAM held for the experts outside VRAM, in MiB, as load() settled Options::ram_experts_mib (-1: all of
    /// them), and those experts' GiB.
    int64_t ram_experts_mib() const { return opt_.ram_experts_mib; }
    bool pool_uncached() const { return pool_uncached_; }
    size_t pool_mib() const { return pool_bytes_ >> 20; }
    double outside_gib() const { return double(outside_bytes_) / double(1ull << 30); }
    bool cold_lut_file_backed() const { return cold_lut_mapped_ != nullptr; }
    bool cold_lut_active() const { return cold_lut_mapped_ || !cold_lut_entries_.empty(); }
    int cold_lut_experts() const { return cold_lut_count_; }
    double cold_lut_gib() const { return double(cold_lut_bytes_) / double(1ull << 30); }
    double cold_lut_orig_gib() const { return double(cold_lut_orig_bytes_) / double(1ull << 30); }
    double cold_lut_repack_s() const { return cold_lut_repack_s_; }
    bool cold_lut_q2() const { return opt_.cold_q2_lut; }
    bool tail_renorm() const { return opt_.tail_renorm; }
    int n_expert() const noexcept { return n_expert_; }
    int n_used() const noexcept { return n_used_; }
    int total_experts() const { return n_moe_ * n_expert_ + (next_ ? next_->total_experts() : 0); }
    double cached_gib() const { return double(exp_at_) / double(1ull << 30) + (next_ ? next_->cached_gib() : 0); }
    /// The cache as load() filled it, which is as large as resize_cache() makes it again.
    int full_experts() const { return full_cached_ + (next_ ? next_->full_experts() : 0); }
    double full_gib() const { return double(full_bytes_) / double(1ull << 30) + (next_ ? next_->full_gib() : 0); }
    /// The VRAM the cache was last sized to leave free, and what is free now, in MiB: on several cards, the
    /// first card's reserve and the least that one of them has free.
    int reserve_mib() const { return reserve_mib_; }
    int64_t vram_free_mib() const;
    int64_t vram_used_mib() const;
    int64_t vram_total_mib() const;
    /// Normalized PCI bus IDs ("domain:bus:dev.fn", comma-separated across split cards) of the GPUs this engine uses;
    /// empty on backends without PCI bus IDs (Metal/SYCL) or when unavailable.
    std::string gpu_pci_bus_ids() const;
    /// Reclaimable RAM on small balanced Metal hosts, system availability elsewhere.
    std::optional<uint64_t> effective_host_avail_bytes() const;
    /// The expert cache sized again, to leave `mib` of VRAM free (below 0: what load() left), and filled with the
    /// experts used most so far.  Without VMM it gets no larger than load() made it.  Between calls that feed
    /// tokens: the experts it gives up are computed on the CPU from then on, as any expert outside it.
    void resize_cache(int mib);
    /// Between requests: the cache gives up VRAM when little is free, and (when allow_grow is true) takes VRAM that
    /// came free (see the definition for how much stays free).  True when it changed.
    bool mind_vram(bool allow_grow = true);
    /// Idle-window preemptible cache recovery: on Metal, loads up to max_slabs per call while should_yield() is false
    /// (rate-limited to 1 s); no-op returning false on non-Metal backends.
    bool mind_vram_idle(const std::function<bool()>& should_yield, int max_slabs = 1);
    /// Mid-operation emergency unified-memory rebalance: on balanced Metal, forwards to
    /// metal_mind_memory(allow_grow, mid_gen) (throttled and emergency-only when mid_gen=true);
    /// no-op returning false on non-Metal backends.
    bool rebalance_memory(bool allow_grow = false, bool mid_gen = true);
    /// At a request's start, the engine at the furthest point of its `end` tokens it could come back to: the
    /// attention caches give back the rows past `end` that the request before did not reach either.  One long
    /// request leaves them grown, and the expert cache would stay that much smaller for every request after it.
    /// Returns the bytes given back, which mind_vram() hands to the expert cache.
    size_t trim_kv(int64_t end);
    /// --kv-block-stage-above: the attention cache is whole in VRAM while a prompt is read; demote_kv() cuts it to the ring and the
    /// block cache once the prompt has ended at kv_stage_above tokens or more, promote_kv() maps it whole again.
    bool kv_staged() const { return kv_staged_; }
    bool kv_demoted() const { return kv_demoted_; }
    void demote_kv(bool force = false);   // force: whatever the prompt's length (the cache does not fit any more)
    bool promote_kv();   // false: the card cannot map the whole cache, the cut layout stays
    /// Releases KV VRAM/buffers of a reset sequence (pos() == 0, win_ == 0) across all cards, returning bytes freed.
    size_t release_kv();
    /// Pre-size the bound sequence's growing KV cache for up to `end` rows (+ kv_ahead() headroom) in one step.
    void reserve_kv(int64_t end) {
        if (end <= 0) return;
        const int64_t want = std::min<int64_t>(end, opt_.max_context);
        if (!pass_ && next_ && split_elastic_) cover_all(want);
        else cover(want);
    }
    void save_profile() const;
    /// Runtime host RAM floor enforcement: updates minimum free host RAM target (recursively across split cards)
    /// and proactively shrinks releasable host buffers (h_marks_, h_res_, unlocked kept_ / cold mmap pages, images).
    void set_host_min_free_bytes(uint64_t bytes);
    /// Metal: a warning on stderr when --ram-experts-mib -1 maps more cold experts than tight unified memory holds
    /// beside the host RAM floor.  Only a warning; nothing changes.
    void warn_host_ram_config() const;
    void note_host_ram_ok();
    size_t shrink_host_ram(size_t target_bytes = SIZE_MAX);
    /// Optional host-RAM reclaim callback invoked by balanced Metal KV growth when headroom is tight
    /// (e.g. evicting parked conversations and auto-captured shared prefixes). Takes target deficit bytes
    /// and returns exact host heap bytes freed. Must never call back into Engine.
    using HostReclaimHook = std::function<size_t(size_t)>;
    void set_host_reclaim_hook(HostReclaimHook hook);
    /// Optional KV VRAM reclaim callback invoked before shrinking the GPU expert cache when growing KV
    /// (e.g. evicting idle GPU-resident conversations). Takes target deficit bytes, the primary sequence index to
    /// protect (`-1` when none beyond active guards), and an optional array of active multi-seq participants to
    /// protect; returns total KV bytes freed across the pipeline. Re-entrancy is guarded by `in_kv_reclaim_hook_`.
    using KvReclaimHook =
        std::function<size_t(size_t need_bytes, int protect_seq, const int* extra_protect, int n_extra_protect)>;
    void set_kv_reclaim_hook(KvReclaimHook hook);
    /// Optional paged BasinKV cold-pool reclaim callback invoked 1-by-1 when `reserve_cold_all()` hits `KvFull`.
    /// Takes the primary sequence index to protect (`-1` when none beyond active guards) and an optional array of
    /// active multi-seq participants to protect; returning `1` if an idle GPU sequence was evicted or `0` when none
    /// remain. Re-entrancy is guarded by `in_kv_reclaim_hook_`.
    using PagedKvReclaimHook = std::function<size_t(int protect_seq, const int* extra_protect, int n_extra_protect)>;
    void set_paged_kv_reclaim_hook(PagedKvReclaimHook hook);
    bool uses_mapped_cold_experts() const { return soft_mmap_ || (next_ && next_->uses_mapped_cold_experts()); }
    static int metal_auto_window(int default_window, bool has_recurrent, bool partial_cache, bool auto_enabled) {
        return (auto_enabled && has_recurrent && partial_cache && default_window > 2) ? 2 : default_window;
    }

    /// Options::batch + 1 sequences, each with its own position, recurrent state, attention rows and pictures.  One
    /// is bound at a time, and every call above but step() is the bound one's.  bind(s) leaves the bound one as it
    /// is and goes on with sequence s where it was left.  Not between window() and keep().
    int sequences() const { return (int) seqs_.size(); }
    int bound() const { return bound_; }
    void bind(int s);
    /// One token for each of n sequences, together: tokens[i] fed to sequence seqs[i] at its position, as eval()
    /// with logits would on its own.  logits_of(i) then holds the scores of what follows tokens[i].  The sequences
    /// differ; none of them has pictures past its position.  The bound sequence stays bound.
    void step(const int* seqs, const int32_t* tokens, int n);
    /// step() with guesses (Options::batch_mtp, after Basalt's and Strata's --batch-mtp): where guesses[i] is a token,
    /// it goes into sequence seqs[i] after tokens[i], at the next position, as a window's second token.  The rows
    /// are each sequence's in turn, its token and then its guess, and logits_of(r) holds row r's scores.  Each
    /// sequence's model output rows are left for its draft block.  The positions stay where they were until
    /// keep_step().
    void step(const int* seqs, const int32_t* tokens, int n, const int32_t* guesses);
    /// After step() with guesses or step_windows(): sequence seqs[i] of that step keeps kept[i] of its rows,
    /// as keep() keeps a window's, and its draft block's rows for them are written.
    void keep_step(const int* kept, const PolyCommitPath* paths = nullptr);
    /// draft(tokens[i], 0, &p) for each sequence seqs[i] at its position, in one pass of the draft block: the
    /// guesses for step() with guesses.
    void draft_many(const int* seqs, const int32_t* tokens, int n, int32_t* guesses);
    /// Draft up to `max_depth` chained speculative tokens per sequence in `seqs[0..n)` using the embedded draft block.
    /// Hop 0 always emits one token per eligible sequence (matching draft_many()); hops j >= 1 continue while
    /// cumulative draft probability >= min_cum_prob (or unconditionally when min_cum_prob <= 0.0f).
    void draft_many_chain(const int* seqs, const int32_t* tokens, int n, int max_depth,
                          int32_t* out_drafts_flat, int* out_n_drafts, int stride,
                          float min_cum_prob = 0.35f);
    /// Draft up to `max_drafts` speculative tokens per sequence in `seqs[0..n)` in one batched drafter pass.
    virtual void draft_batch_slots(const int* seqs, const int32_t* anchors, int n, int max_drafts,
                                   int32_t* out_toks, float* out_probs) {
        (void) seqs;
        (void) anchors;
        (void) n;
        (void) max_drafts;
        (void) out_toks;
        (void) out_probs;
    }
    /// Concurrent multi-draft verify step: each sequence `seqs[i]` submits `tokens[i]` followed by `n_drafts[i]`
    /// draft tokens (`drafts_flat[i * draft_stride + 0..n_drafts[i]-1]`) using read-only recurrent verification.
    /// Settle with keep_step_multi().
    void step_multi(const int* seqs, const int32_t* tokens, int n, const int32_t* drafts_flat,
                    const int* n_drafts, int draft_stride);
    /// Settle a pending step_multi() call: sequence `i` keeps `kept[i]` rows (`1..1+n_drafts[i]`).
    void keep_step_multi(const int* kept);
    /// Whether step() takes guesses: Options::batch_mtp, a draft block, one card, and an architecture whose
    /// step() rows can leave the recurrent state after a row (rows_snaps()).
    bool steps_guesses() const;
    /// Whether step_multi() / keep_step_multi() supports native chained multi-way MTP on this engine.
    bool steps_multi_mtp() const;
    /// Active native batch MTP chain depth (1 = default legacy k=1; 2..3 = opt-in Metal chained multi-way MTP).
    int batch_mtp_chain_k() const;
    /// Cumulative probability cutoff for chained batch MTP hops j >= 1 (0.0 disables pruning; default 0.35).
    float batch_mtp_chain_min_prob() const noexcept { return metal_batch_mtp_min_prob_; }
    static int parse_metal_batch_mtp_k_env(const char* raw) noexcept;
    static float parse_metal_batch_mtp_min_prob_env(const char* raw) noexcept;
    static int prune_batch_mtp_chain_probs(const float* probs, int max_depth, float min_cum_prob) noexcept;
    /// Whether step_windows() is supported: unified varlen read-only verify across multiple sequences (batch DFlash2).
    bool steps_windows() const;
    /// Maximum aggregate rows accepted by one step_windows() call (capped by decode/logits/card_rows budgets).
    int step_windows_max_rows() const;
    /// Unified varlen multi-sequence read-only speculative verify: sequence seqs[i] receives counts[i] (1..8)
    /// contiguous tokens starting at its current position, with sum(counts) <= step_windows_max_rows().
    /// Recurrent state (GDN/PLE) is never mutated during verify; call keep_step(kept, paths) to commit accepted rows.
    void step_windows(const int* seqs, const int32_t* tokens, const int* counts, int n,
                      const PolyTreeSpec* trees = nullptr);
    /// Whether the most recent step_windows() call recorded a new graph (for cost models excluding capture spikes).
    bool last_step_recorded() const noexcept { return last_step_recorded_; }
    /// Graph-recording CPU time (ms) spent inside the most recent step_windows() call (0.0 on cache hit).
    double last_step_record_ms() const noexcept { return last_step_record_ms_; }
    /// Single-launch multi-sequence DFlash2 block draft across `n` sequences (anchor tokens `anchors[0..n-1]`).
    /// Writes up to `stride` tokens/probs per sequence at `drafts_out + i * stride` / `probs_out + i * stride`,
    /// and sets `counts_out[i]` to the number of drafted tokens for sequence `i` (0 if skipped).
    virtual bool draft_batch_blocks(const int* seqs, const int32_t* anchors, int n,
                                    int32_t* drafts_out, float* probs_out, int stride, int* counts_out,
                                    int max_drafts_cap = 0) {
        (void) seqs;
        (void) anchors;
        (void) n;
        (void) drafts_out;
        (void) probs_out;
        (void) stride;
        (void) counts_out;
        (void) max_drafts_cap;
        return false;
    }
    /// True when opt-in multi-sequence mini-tree verify is enabled and supported (batch DFlash2).
    virtual bool supports_batch_mini_tree() const { return false; }
    virtual int batch_mini_tree_m() const { return 0; }
    virtual int batch_mini_tree_width() const { return 0; }
    virtual bool draft_batch_mini_trees(const int* seqs, const int32_t* anchors, int n,
                                        int32_t* drafts_out, float* probs_out, int stride, int* counts_out,
                                        PolyTreeSpec* trees_out, int max_drafts_cap = 0) {
        (void) seqs;
        (void) anchors;
        (void) n;
        (void) drafts_out;
        (void) probs_out;
        (void) stride;
        (void) counts_out;
        (void) trees_out;
        (void) max_drafts_cap;
        return false;
    }
    /// The most rows a step() takes as decode rows: from kStageRows on a call goes the way of a prompt batch, whose
    /// kernels round otherwise, and a sequence's tokens would no longer be the ones it gets alone.
    int step_rows_alone() const;
    /// Sequence `to` becomes what sequence `from` is: its position, state, rows and pictures, copied on the card.
    void copy_seq(int from, int to);
    /// Batched variant of copy_seq(): pre-reserves KV for every destination in `dsts` and enqueues all D2D copies
    /// asynchronously on st_ with a single final synchronization (STRATA_METAL_COPY_SEQ_BATCH=1 on Metal, default OFF).
    void copy_seq_many(int from, const std::vector<int>& dsts);
    static bool metal_copy_seq_batch_enabled() noexcept;
    /// Whether Metal's MTLSharedEvent doorbell (which adds deferred CPU expert sums directly into fo_)
    /// is valid for this architecture when --defer-rank >= 0.
    virtual bool metal_bell_defer_ok() const { return true; }
    /// Core Engine layout as compiled into engine.cpp (for check_tu_abi() cross-TU verification).
    PolyEngineAbiLayout core_abi_layout() const noexcept;
    /// True on CUDA GPUs with compute capability < 8.0 (e.g. Turing sm_75, which lack SM80+ Tensor-Core
    /// multi-row MMA verify and bitplane LM-head kernels); always false on Metal / HIP / SYCL.
    bool is_pre_sm80() const noexcept;
    /// Default MTP speculative window for Session::configure_spec():
    /// explicit req_mtp_window > 0 always wins (clamped to [1, most]); otherwise Qwen4 widens to 8 on
    /// SM80+/Metal/HIP/SYCL when most >= 8, while pre-SM80 CUDA (Turing sm_75) stays at block_window (4).
    static int resolve_mtp_window(int req_mtp_window, int most, int block_window,
                                  bool is_qwen4, bool pre_sm80) noexcept {
        if (req_mtp_window > 0) return std::clamp(req_mtp_window, 1, std::max(1, most));
        const bool wide_mtp_ok = is_qwen4 && most >= 8 && !pre_sm80;
        return std::min(most, wide_mtp_ok ? 8 : block_window);
    }
    /// Whether DraftPolicy should enable the flat all-cached verify cost prior (kShapeAllCached):
    /// true only when all routed experts are resident in VRAM and the GPU is not pre-SM80 CUDA.
    static bool should_use_all_cached_policy(int cached_experts, int total_experts, bool pre_sm80) noexcept {
        return total_experts > 0 && cached_experts >= total_experts && !pre_sm80;
    }
    /// Parse opt-in STRATA_POLY_INSTANT_SAM15 mode:
    /// 0 = greedy only (default; also returned for unset, empty, or invalid input),
    /// 1 = also allow sampled instant SAM M=15 when all routed experts are cached on non-pre-SM80 GPUs,
    /// 2 = allow sampled instant SAM M=15 unconditionally for benchmarking/ablation.
    static int parse_instant_sam15_env(const char* v) noexcept {
        if (!v) return 0;
        const auto is_ws = [](char c) noexcept {
            return c == ' ' || c == '\t' || c == '\r' || c == '\n';
        };
        while (*v && is_ws(*v)) ++v;
        if (!*v) return 0;
        if (v[0] != '1' && v[0] != '2') return 0;
        const int mode = v[0] - '0';
        for (const char* p = v + 1; *p; ++p) {
            if (!is_ws(*p)) return 0;
        }
        return mode;
    }
    /// Whether instant SAM M=15 burst is permitted for the given mode, sampling temperature, and cache state.
    /// Greedy (temperature <= 0) is always permitted regardless of mode; sampled decode requires opt-in mode 1
    /// (all routed experts cached on non-pre-SM80 GPUs) or mode 2 (unconditional).
    static bool should_allow_instant_sam15(int mode, float temperature,
                                           int cached_experts, int total_experts, bool pre_sm80) noexcept {
        if (temperature <= 0.0f) return true;
        if (mode == 2) return true;
        if (mode == 1) return should_use_all_cached_policy(cached_experts, total_experts, pre_sm80);
        return false;
    }
    /// Whether this architecture's route_card() applies Options::cache_bias on the card (via slots_moved()),
    /// allowing bell_on() and picks_like_alone() when --cache-bias > 0.
    virtual bool card_cache_bias() const { return false; }
    /// Detailed breakdown of post-cache VRAM allocations charged before sizing the GPU expert cache (#1461).
    struct PostCacheVramBreakdown {
        size_t graphs = 0;   ///< solo/window CUDA graphs (~48 MiB)
        size_t draft = 0;    ///< drafter graph headroom (~32 MiB)
        size_t batch = 0;    ///< batched step graphs (~64 MiB)
        size_t dmtp = 0;     ///< post-cache DMTP estimate (0 if already pre-allocated before fill_expert_cache)
        size_t screen = 0;   ///< post-cache DraftHeadScreen estimate (0 if already pre-allocated)
        size_t stage = 0;    ///< narrow staging buffer if mmq_ && !stage_ && !pool_on_
        size_t extra = 0;    ///< STRATA_POLY_EXTRA_VRAM_MIB integration hook
        size_t total() const noexcept { return graphs + draft + batch + dmtp + screen + stage + extra; }
    };
    virtual PostCacheVramBreakdown post_cache_vram_breakdown() const;
    /// Estimated post-cache VRAM allocations (narrow staging buffer, solo/draft/batch CUDA graphs, plus
    /// STRATA_POLY_EXTRA_VRAM_MIB integration hook) charged before sizing the GPU expert cache (#1461 / 096440a1).
    virtual size_t post_cache_vram_bytes() const;
    /// Diagnostic counters for overlapped adaptive swap ranking (W1-D).
    int64_t async_swap_rank_hits() const noexcept { return async_rank_hits_; }
    int64_t async_swap_rank_misses() const noexcept { return async_rank_misses_; }
    /// Opt-in paged BasinKV (--basinkv-pool-mib): copy-on-write prefix snapshots of the bound sequence's
    /// attention rows. A snapshot holds block references in the model's shared cold-block pool, not row bytes.
    /// Defaults: unsupported, every call a no-op.
    virtual bool supports_cow_prefix() const { return false; }
    /// Snapshot rows [0, len) of the bound sequence; 0 when unsupported.
    virtual uint64_t capture_cow_prefix(int64_t len) { (void) len; return 0; }
    /// Replace the bound sequence's rows with snapshot `id` cut to `len` rows; false when the snapshot is gone.
    virtual bool mount_cow_prefix(uint64_t id, int64_t len) { (void) id; (void) len; return false; }
    virtual bool has_cow_prefix(uint64_t id) const { (void) id; return false; }
    virtual size_t cow_prefix_bytes(uint64_t id) const { (void) id; return 0; }
    virtual void release_cow_prefix(uint64_t id) { (void) id; }
    /// After a failed step()/keep_step()/window()/keep() whose sequences are about to be reset: forget the step's
    /// rows that keep_step() would settle (step_seqs_, step_rows_, step_snap_idx_) and the window keep() would settle
    /// (win_), on every card. Nothing else; the caller resets those sequences next.
    void abandon_pending();
    /// Opt-in paged BasinKV: the sequences whose cold blocks were lost and not yet reported (no sync). Default none.
    virtual std::vector<int32_t> take_lost_blocks() { return {}; }
    /// take_lost_blocks() of this card and every card after it, each sequence once.
    std::vector<int32_t> take_lost_all() {
        std::vector<int32_t> out = take_lost_blocks();
        if (next_)
            for (int32_t q : next_->take_lost_all())
                if (std::find(out.begin(), out.end(), q) == out.end()) out.push_back(q);
        return out;
    }
    /// Opt-in paged BasinKV: promise the blocks that saving rows [0, end) of the bound sequence may take (a pad
    /// of the MTP layer, a tail flush); false when the pool cannot give them. Default: nothing to promise.
    virtual bool prepare_save_rows(int64_t end) { (void) end; return true; }
    /// Opt-in Metal 2-segment CoW Q8_0 KV prefix slabs (STRATA_METAL_KV_COW=1, default OFF).
    /// Separate from BasinKV's cow_prefix API above so BasinKV and Metal KV CoW never interfere.
    virtual bool supports_kv_cow_prefix() const { return false; }
    virtual int64_t kv_cow_idx_block() const { return 0; }
    virtual int64_t kv_cow_min_len() const { return 0; }
    uint64_t capture_kv_cow_prefix(int64_t at, int64_t tail_end, uint8_t* tail_dst);
    uint64_t capture_kv_cow_prefix_keep_live(int64_t at);
    size_t kv_cow_capture_bytes() const noexcept;
    bool mount_kv_cow_prefix(uint64_t id, int64_t len);
    bool has_kv_cow_prefix(uint64_t id) const;
    size_t kv_cow_prefix_bytes(uint64_t id) const;
    size_t kv_cow_total_prefix_bytes() const;
    bool retain_kv_cow_prefix(uint64_t id) noexcept;
    void release_kv_cow_prefix(uint64_t id) noexcept;
    uint64_t kv_cow_bound_id() const noexcept;
    int64_t kv_cow_bound_len() const noexcept;
    struct KvCowRawSpan {
        const uint8_t* ptr = nullptr;  ///< nullptr means `len` zero bytes (unless aux_off != SIZE_MAX)
        size_t len = 0;
        size_t aux_off = SIZE_MAX;     ///< when != SIZE_MAX, reads aux_out.data() + aux_off
    };
    virtual bool export_kv_cow_row_spans(uint64_t id, int64_t at, size_t piece_rows,
                                         std::vector<KvCowRawSpan>& out,
                                         std::vector<uint8_t>& aux_out) const {
        (void) id;
        (void) at;
        (void) piece_rows;
        (void) out;
        (void) aux_out;
        return false;
    }

protected:
    /// Verifies that the caller's translation unit agrees with engine.cpp on Options/Engine sizes and key offsets.
    void check_tu_abi(const char* tu_name) const;
    // ---- what an architecture supplies ----
    /// The model's shape from its metadata: load_shape() for what every architecture has, then its own.
    virtual void load_geometry() = 0;
    /// A layer's weights, to VRAM (upload()) or as places in the mapped file (load_moe()).  load() runs the layers
    /// through twice: begin_pass() is called before each.
    virtual void load_layer(int il) = 0;
    virtual void begin_pass() {}
    /// Throws when the draft block is not one the architecture runs.
    virtual void check_draft_block() {}
    /// The weights of what guesses ahead, to VRAM.  The engine's own: the draft block's parts beside its layer.
    virtual void load_drafter();
    /// Optional external block drafter (e.g. DFlash2) loaded after dense weights and output_ are resident, before
    /// block_guess_ and fill_expert_cache().
    virtual void load_block_drafter() {}
    /// Lifecycle hooks for external block drafters that track target hidden-state taps across calls.
    virtual void on_trunk_done(int64_t pos0, int n) { (void) pos0; (void) n; }
    virtual void on_eval_done(int64_t pos0, int n) { (void) pos0; (void) n; }
    virtual void on_read_done(int64_t pos0, int n) { (void) pos0; (void) n; }
    virtual void on_co_read_begin(int lead, int64_t lead_pos0, int lead_n, const CoRead* co, int n_co) {
        (void) lead;
        (void) lead_pos0;
        (void) lead_n;
        (void) co;
        (void) n_co;
    }
    virtual void on_co_read_done() {}
    virtual void on_co_read_abort() {}
    virtual void on_end_read() {}
    /// Lifecycle hooks for model-owned drafter side-caches keyed by the saved card state buffer & position.
    virtual void on_state_saved(const uint8_t* state, size_t bytes, int64_t pos) {
        (void) state;
        (void) bytes;
        (void) pos;
    }
    virtual void on_state_loaded(const uint8_t* state, size_t bytes, int64_t pos) {
        (void) state;
        (void) bytes;
        (void) pos;
    }
#if defined(STRATA_GPU_METAL)
    virtual size_t metal_end_read_scratch_bytes() const noexcept { return 0; }
    virtual void release_metal_end_read_scratch() {}
#endif
    virtual void on_keep(int64_t pos0, int n) { (void) pos0; (void) n; }
    virtual void on_keep_replay(bool active) { (void) active; }
    virtual void on_reset() {}
    virtual void on_eval_abort() {}
    /// Called by cover_rows() on bound_ whenever rows up to `end` are requested outside map-only pre-mapping.
    virtual void on_cover(int64_t end) { (void) end; }
    /// Whether this architecture/backend supports --batch > 0 combined with --kv-block-cache.
    virtual bool supports_batch_hostkv() const noexcept { return false; }
    /// kv_demoted_ changed: the rows of the VRAM arrays take the other layout, refilled from the pinned rows
    virtual void kv_layout_changed() {}
    /// demote_kv(), before the layout changes: the pinned rows get every cell of the attention arrays (the cache is whole in VRAM)
    virtual void kv_to_host(int64_t pos) { (void) pos; }
    /// Every recording dropped: the launches of the next calls are recorded again (the layers' plan changed)
    void drop_all_recordings();
    virtual void on_before_step(const int* seqs, int n) {
        (void) seqs;
        (void) n;
    }
    virtual void on_before_step(const int* seqs, int n, bool with_guesses) {
        (void) with_guesses;
        on_before_step(seqs, n);
    }
    virtual void on_after_step(const int* seqs, const int64_t* pos0, int n) {
        (void) seqs;
        (void) pos0;
        (void) n;
    }
    virtual void on_step_abort() {}
    virtual bool step_captures_taps() const { return false; }
    virtual void on_before_step_windows(const int* seqs, int n) { (void) seqs; (void) n; }
    virtual void on_step_windows_launched(const int* seqs, const int64_t* pos0, const int* counts, int n) {
        (void) seqs;
        (void) pos0;
        (void) counts;
        (void) n;
    }
    virtual void on_keep_step(const int* seqs, const int64_t* pos0, const int* tok_off, const int* kept, int n,
                              const PolyCommitPath* paths = nullptr) {
        (void) seqs;
        (void) pos0;
        (void) tok_off;
        (void) kept;
        (void) n;
        (void) paths;
    }
    virtual void on_abandon_step() {}
    virtual void on_drop_recordings() {}
    /// Whether the model has a top-level output_norm.weight tensor (false for Qwen4, which uses output_hc_*).
    virtual bool has_output_norm() const { return true; }
    /// Width in floats of one row stored in hn_ for the draft block (n_embd_ by default; hc * n_embd_ for Qwen4).
    virtual int draft_h_floats() const { return n_embd_; }
    /// True when the draft block reads the raw trunk residual r_ (before output_rows) instead of output_rows().
    virtual bool draft_h_from_residual() const { return false; }
    /// True when the architecture overrides draft_rows_of() for multi-sequence --batch-mtp (e.g. Qwen4 4-stream MTP).
    virtual bool supports_batch_draft() const { return false; }
    /// True when the architecture supports 16-bit (FP16/BF16) rollback snapshots via --snap-dtype.
    virtual bool supports_snap16() const { return false; }
    /// One guess (draft()): the token through what guesses ahead, its scores into logits_.  hn_'s first row is the
    /// model's output for the token before pos(); the second is this step's to leave and the next step's to read.
    /// The engine's own runs the draft block.
    virtual void draft_step(int32_t token, int i);
    /// After draft_step(): the guess and its probability into *out (mapped host memory) on the stream, true where the
    /// architecture picks them itself (and draft_step() left logits_ alone); false: likeliest() over logits_.
    virtual bool pick_guess(Likeliest* out) { (void) out; return false; }
    /// Called immediately after `sync_st("draft")` in Engine::draft() so stochastic MTP can publish slot `i` to dctx.
    virtual void on_draft_picked(int i) { (void) i; }
    /// Optional post-dense-upload hook (before alloc() / fill_expert_cache()) to build architecture-specific LM head
    /// views (e.g., opt-in STRATA_POLY_LM_HEAD_SM120=1 bit-plane head for Qwen4).
    virtual void prepare_lm_head() {}
    virtual bool bitplane_picks_ready() const { return false; }
    /// Opt-in exact greedy argmax fast path for eval_picks() / window() / step_picks(). Writes `{token, 1.0f}` into
    /// `out[0..rows-1]` (device memory) on `st_` without materializing full logits. Returns false to fall back to
    /// standard `lin(output_, ...) + finish_logits(...) + likeliest_rows(...)`.
    virtual bool try_bitplane_picks(const float* h, int rows, Likeliest* out) {
        (void) h; (void) rows; (void) out; return false;
    }
    /// The floats of every recurrent layer's state together.  They are state_'s first.
    virtual size_t recurrent_floats() const = 0;
    /// Called once in Engine::alloc() after final geometry is known and before recurrent_device_floats() is read.
    virtual void init_state_layout() {}
    /// Device-resident float-unit count of recurrent state (equals recurrent_floats() unless compact BF16 GDN state is active).
    virtual size_t recurrent_device_floats() const { return recurrent_floats(); }
    /// Whether GDN S.s matrices are stored in BF16 inside state_ while checkpoints stay logical FP32.
    virtual bool compact_gdn_state_bf16() const { return false; }
    /// Converts compact BF16 GDN S.s regions inside a logical-sized raw checkpoint buffer to FP32 in-place.
    virtual void unpack_saved_state(uint8_t* raw_dst) const { (void) raw_dst; }
    /// Packs logical FP32 checkpoint buffer `raw_src` into compact device layout `dev_dst` (must support raw_src == dev_dst).
    virtual void pack_load_state(const uint8_t* raw_src, uint8_t* dev_dst) const { (void) raw_src; (void) dev_dst; }
    /// Whether the recurrent layers leave their state after any tokens of a call, and not only after its first
    /// ones.  A window then takes more tokens than it has places for their states (snap_tokens()).
    virtual bool snaps_spread() const { return false; }
    /// How many of the vocabulary's first tokens hold nearly every token an answer writes; 0: the order says
    /// nothing of that.
    virtual int guess_vocab() const { return 0; }
    /// The token a model trained to guess a block of tokens at once fills the block with after the known one
    /// (guess_block()); -1: the model is not.  Its layers then run a call of block_pass_ as that block.
    virtual int block_mask() const { return -1; }
    /// In a call of block_pass_: what is done to the n tokens' scores at layer il's router, together, before each
    /// token is routed (route()).
    virtual void route_block(int il, float* scores, int n) { (void) il, (void) scores, (void) n; }
    /// The layers' places in state_, and the attention's caches: a row a position.  Only for the layers this
    /// engine runs (runs()).
    virtual void alloc_caches() = 0;
    /// What row_bytes(), save_rows() and load_rows() are for the layers this engine runs.
    virtual size_t card_row_bytes() const = 0;
    virtual void save_card_rows(int64_t first, int64_t n, uint8_t* dst) = 0;
    virtual void load_card_rows(const uint8_t* src, int64_t from, int64_t count, int64_t first, int64_t n) = 0;
    /// The scratch of the architecture's own kernels, a fbuf() each, for buf_rows_ tokens.  Called twice: the first
    /// time only counts.  With two layouts (scratch_layouts()) it is called again at each change of layout, and must
    /// do nothing but give the buffers their places.
    virtual void assign_scratch() = 0;
    /// Whether assign_scratch() may be called again with other buf_rows_, so that the scratch has a layout for a
    /// few tokens and one for a prompt's batch (use_scratch()).
    virtual bool scratch_layouts() const { return false; }
    /// The widest input lin() gets, beside the model's width and the FFNs'.
    virtual int widest() const = 0;
    /// The copies of a token's embedding a layer's input starts from.
    virtual int streams() const = 0;
    /// Clear any per-call state before run(), step(), or read_groups() starts (or unwinds).
    virtual void reset_call() {}
    /// Clear transient parallel-wave / fused-epilogue state when a contiguous step wave pass exits or unwinds.
    virtual void reset_step_wave_state() {}
    /// Optional host hook called in run() and step() after r_ (and at_) upload, before any layer or CUDA Graph launch.
    virtual void begin_step(const int32_t* tokens, int n) { (void) tokens; (void) n; }
    /// Called before any forward pass (eval, full-graph eval/window, burst_window, step/step_multi/step_batch,
    /// read/BCO co-read) writes tokens up to `end_pos` (exclusive) into `seq`'s attention/ring caches, including
    /// speculative draft rows that keep() may later discard.
    virtual void on_seq_write(int seq, int64_t end_pos) { (void) seq; (void) end_pos; }
    /// A read's tokens, all of them, before its first call (read(), one sequence at pos_): an architecture may start
    /// fetching what the calls will need of them.
    virtual void read_begins(const int32_t* tokens, int n) { (void) tokens; (void) n; }
    /// Optional hook called by copy_seq() to duplicate any architecture-private per-sequence host state.
    virtual void on_copy_seq(int from, int to) { (void) from; (void) to; }
    /// Called after hold() switches bound_ from `prev` to `next` (prev != next).
    virtual void on_bind(int prev, int next) { (void) prev; (void) next; }
    /// Promise the paged cold pool the blocks that appending tokens[i] tokens to seqs[i] may take, before any
    /// state changes; throws KvFull (rows preserved) when they cannot be had. No-op without a paged pool.
    virtual void reserve_cold(const int* seqs, const int* tokens, int n) { (void) seqs; (void) tokens; (void) n; }
    /// The position of sequence `s` (the bound one's is pos_).
    int64_t seq_pos(int s) const { return s == bound_ ? pos_ : seqs_[(size_t) s].pos; }
    /// reserve_cold() on this card and every card after it.
    void reserve_cold_all(const int* seqs, const int* tokens, int n) {
        reserve_cold(seqs, tokens, n);
        if (next_) next_->reserve_cold_all(seqs, tokens, n);
    }
    /// Optional architecture lifecycle hooks (no-op by default; used by opt-in BasinKV).
    virtual void on_keep_truncate(int64_t new_pos, int kept, int win) { (void) new_pos, (void) kept, (void) win; }
    virtual void on_after_keep(int64_t new_pos) { (void) new_pos; }
    virtual bool can_record(int n) const { (void) n; return true; }
    /// Whether a call of n rows may take metal_bell_direct() (KV ring or image rows opt out; BasinKV UVA opts in).
    virtual bool can_direct_bell(int n) const { (void) n; return false; }
    virtual void on_before_direct_bell(const int* seqs, int n, int tokens_per_seq = 2) {
        (void) seqs;
        (void) n;
        (void) tokens_per_seq;
    }
    bool metal_bell_in_pass() const {
#if defined(STRATA_GPU_METAL)
        return metal_bell_active_slots_ > 0 || direct_bell_pass_;
#else
        return false;
#endif
    }
    virtual void on_before_capture() {}
    virtual void on_end_capture() {}
    virtual void on_graph_launch() {}
    virtual void on_whole_window_graph_launch() { on_graph_launch(); }
    /// Optional hook called after load() finishes sizing expert caches, RAM expert budgets, cold LUTs and mirrors.
    virtual void on_loaded() {}
    /// Available physical host RAM in bytes (cgroup-aware on Linux; 0 if unavailable).
    size_t host_ram_available() const;
    /// Total physical host RAM in bytes (0 if unavailable).
    uint64_t host_ram_total() const;
    /// Estimated bytes of cold routed experts still to be faulted into RAM after load() (summed across split cards).
    size_t pending_cold_expert_ram_bytes() const;
    /// Reserved host RAM budget for parked conversations in bytes (from Options::conversation_cache_mib).
    size_t conversation_cache_ram_bytes() const;
    /// Optional architecture hook called by shrink_host_ram() to stop background mmap warmers and
    /// release architecture-owned mapped host pages (e.g. Qwen4's mmap'd PLE table).
    virtual size_t shrink_arch_host_ram(size_t target_bytes) { (void) target_bytes; return 0; }
    /// A layer from its input to its router's copy (a layer without routed experts: to its end).
    virtual void layer_head(Layer& L, int il, int n) = 0;
    /// The routed experts' sum (fo_) into the layer's output.
    virtual void layer_tail(Layer& L, int il, int n) = 0;
    /// The layer a call runs after layer il's tail: the next one, unless the architecture runs some of its layers
    /// more than once a token (a looped core).  hi_ or more ends the call's layers.
    virtual int next_layer(int il) { return il + 1; }
    /// Whether layer il's current run may defer rank >= defer_rank CPU-missed experts to the next MoE step.
    /// The last MoE step of a pass must always return false.
    virtual bool can_defer_step(int il) const;
    /// Current loop pass index (0 for non-looped architectures), paired with layer index when deferring.
    virtual int current_pass() const { return 0; }
    /// Merge deferred CPU expert output `def` (n * n_embd floats, pinned) from (prev_il, prev_pass) at cur_il.
    virtual void apply_deferred(int prev_il, int prev_pass, int cur_il, const float* def, int n);
#if !defined(STRATA_GPU_METAL)
    /// Doorbell merge at cur_il: waits for previous deferred share (seq[2]) and current immediate share (seq[1]),
    /// merges both, and advances seq[2] = seq[3], seq[3] = 0, seq[1] = 0.
    virtual void bell_apply_deferred(int prev_il, int prev_pass, int cur_il, int n);
#else
    /// Metal doorbell merge after waiting for bell_slot: adds current immediate misses into fo_ and merges
    /// previous slot's deferred misses when bell_prev_slot >= 0.
    virtual void metal_bell_apply_deferred(int bell_slot, int bell_prev_slot, int prev_il, int n);
#endif
    /// Whether read() may take a prompt's calls through a layer together before the next layer.  Not where a call's
    /// layers keep rows of their own between them, or do not run in order.
    virtual bool reads_by_layer() const { return true; }
    /// Whether this architecture supports whole-layer token-aggregated streaming MoE prefill (--moe-agg).
    virtual bool supports_moe_agg() const { return false; }
    /// Per-token scratch floats preserved from layer_head() to layer_tail() across Phase B (e.g. Qwen4 gr_inj_ffn_).
    virtual int agg_tail_state_floats() const { return 0; }
    virtual float* agg_tail_state_ptr() { return nullptr; }
    /// Whether window-outer moe_agg prefill may defer layer `il`'s layer_tail() into layer `il + 1`'s layer_head().
    virtual bool agg_can_defer_tail(int /*il*/) const { return false; }
    /// Arm or disarm a deferred layer_tail() residual write for the upcoming layer_head() call.
    virtual void agg_set_deferred_tail(bool /*active*/, const float* /*tail_state*/) {}
    /// Where the staging buffer cannot be lent (ROCm on Linux), whether load() may size it to what the filled cache
    /// leaves out of a layer (trim_stage()) in place of a whole layer.
    virtual bool trims_stage() const { return false; }
    /// Rows a token keeps of its own from one layer run to the next beside its rows of r_ (Inkling 2's residual
    /// streams).  Where there are any, read() takes a group of calls through each layer run, in the order next_layer()
    /// gives, with the group's rows and these on the card (read_groups()).  carry_at() points the architecture's
    /// buffers of them at a call's: carry_rows() blocks of rows_ rows each from `at`, or back at its own with null.
    virtual int carry_rows() const { return 0; }
    virtual void carry_at(float* at) { (void) at; }
    /// The architecture's block i of those rows as they are now (carry_at()), rows_ rows.  On a layer split they cross
    /// to the next card beside the rows of r_ (carry_out(), carry_in()).
    virtual float* carried(int i) { (void) i; return nullptr; }
    /// A token's experts outside VRAM may go to the host's threads through the doorbell (h_bell_): the architecture
    /// routes on the card (route_card()) and sums a token's experts in moe_card() when moe_sum_later() is false.
    virtual bool bells() const { return false; }
    /// Opt-in doorbell path (e.g. STRATA_QWEN4_BELL=1): allows bounded pool_ under doorbell with wait hooks.
    virtual bool bell_optin() const { return false; }
    /// Ring the doorbell ahead of moe_shared() so CPU cold experts overlap both moe_shared() and GPU routed experts.
    virtual bool bell_early_ring() const { return false; }
    /// Bytes of the model's files the architecture reads straight from disk, with no page cache (Qwen4's PLE n-gram
    /// table through the Direct reader): they are not RAM the files need, which fill_expert_cache()'s reserve counts.
    virtual size_t direct_file_bytes() const { return 0; }
    /// Bytes of external architecture-owned files outside gg_/dg_ (e.g. Qwen4's --ple-gguf), so fill_expert_cache()
    /// accounts for them in RAM-tightness checks.
    virtual size_t extra_file_bytes() const { return 0; }
    /// Live GPU VRAM bytes owned by architecture-specific subsystems outside dmalloc() (e.g. BasinKV pools and
    /// DFlash2/DMTP drafters), included in engine_ledger_vram_bytes() so --max-vram-mib stays accurate without DXGI.
    virtual uint64_t subsystem_vram_bytes() const { return 0; }
    /// follow(): the tokens over which an expert's recent uses halve (kSwapHalf for every family but Inkling 2).
    virtual int swap_half() const;
    /// Options::expert_swaps when it is not given (-1): the uploads on their way into the cache at a time.
    virtual int default_swaps() const { return 64; }
    /// What save_layer() writes of layer il that its run under way changes: all of it where a layer runs once a token.
    virtual void save_run(int il, int64_t pos, uint8_t* dst) { save_layer(il, pos, dst); }
    /// Optional host hook called before layer_head (including when layer_head is graph-replayed).
    virtual void prefetch_layer(int il, int n) { (void) il; (void) n; }
    /// The model's output for `rows` tokens from row `first` of the call, normed: what the output matrix takes.
    virtual void output_rows(int first, int rows, float* h) = 0;
    /// Optional fused path: compute `output_rows(first, rows, h)` and populate `xq_out` with Q8_1 blocks of `h` when
    /// supported. Returns `xq_out` if populated, else `nullptr`.
    virtual const void* output_rows_q8(int first, int rows, float* h, void* xq_out) {
        (void) xq_out;
        output_rows(first, rows, h);
        return nullptr;
    }
    /// A token's experts and their weights from its scores at layer il's router.  `token` is the token the row is
    /// for, or -1 where it has none (a picture's row, the draft block).  tmp: 2 * n_expert_ floats of scratch.  A
    /// prompt batch's tokens are routed by several threads at once: it changes nothing of the engine's.
    virtual void route(int il, const float* logits, int32_t token, int* ids, float* w, float* tmp) const = 0;
    /// route() with Options::cache_bias, for a token that comes a few at a time (moe()): the experts in VRAM (L.slot)
    /// are favored by F, and the weights stay the router's own.  The engine's is qwen35moe's: F on the scores, and the
    /// picks weighed as a softmax of their own scores.
    virtual void route_cached(const Layer& L, int il, const float* scores, int32_t token, int* ids, float* w,
                              float* tmp);
    bool prefill_bias_active(int n) const;
    bool moe_rows_ahead(int n) const;
    bool read_cross_layer_prefetch(int all) const;
    void sync_prefill_bias();
    void route_prefill_cached(const Layer& L, int il, const float* scores, int32_t token, float bias, int* ids,
                              float* w, float* tmp, float* biased_buf) const;
    float effective_prefill_skip_weight(bool pbias) const noexcept;
    int64_t prune_prefill_tail_cold(const Layer& L, int il, int n, int32_t* ids, float* w,
                                    float threshold = -1.f) const;
    void prefetch_expert_pages(const Layer& L, const int32_t* experts, int m) const;
    void prefetch_layer_cold_experts(int il) const;
    std::vector<std::pair<const uint8_t*, size_t>> win_cold_expert_spans(int target_il) const;
    bool win_prefill_read_ahead_on() const;
    void win_release_cold_layer_pages(int il) const;
    int wddm_prefill_kick_ms() const noexcept;
    void refresh_wddm_prefill_kick_env() noexcept;
    void wddm_wait_with_kick(std::mutex& m, std::condition_variable& cv, const std::atomic<bool>& done,
                             const char* what) const;
    void maybe_prefetch_cpu_experts(const Layer& L, const CpuExpert* host, int n_host) const;
    /// Whether two-pass batch-consensus routing is active for layer `il` and `n` decode rows (Contract S1: never in
    /// speculative guess steps `in_step_guesses_`, block passes, draft layer `il >= n_layer_`, prefill, or `all_cached()`).
    bool consensus_routing_active(int il, int n) const noexcept;
    /// Two-pass host batch-consensus routing matching GPU route_rows_consensus().
    void route_consensus(const Layer& L, const float* scores_base, int m, int* ids_of, float* w_of, int stride);
    /// Unified host routing helper for moe() and moe_defer(): reuses GPU step_ids_ when present, else runs two-pass
    /// consensus routing when active, else rank-gated/flat route_cached() or unbiased route().
    void route_host_batch(const Layer& L, int il, int at, int m, bool allow_spread, int* ids_of, float* w_of,
                          int stride);
    /// card_moe() has put a new set of experts in VRAM on the card (d_slots_), before the call's launches.
    virtual void slots_moved() {}
    /// A prompt batch's routing on the card: n tokens' experts and weights from their scores in rl_, n_used_ a token
    /// into ids and w (on the card), what route() gives them up to the last bits of a weight.  False: the host routes.
    /// moe_card() routes a few tokens with it too (n < kStageRows), where --cache-bias applies as in route_cached().
    virtual bool route_card(int il, int n, int32_t* ids, float* w) {
        (void) il, (void) n, (void) ids, (void) w;
        return false;
    }
    /// Per-expert post-routing scale applied inside route() (e.g. Gemma 4 escale), or null when none.
    /// Used by host pruning/renormalization in moe()/moe_defer() to evaluate relative weights and
    /// tail renormalization on pre-scale probabilities, matching GPU poly_route().
    virtual const float* expert_route_scale(int il) const { (void) il; return nullptr; }
    /// Device copy of expert_route_scale() for the doorbell kernels (bell_ring/bell_ring_defer --tail-renorm).
    virtual const float* expert_route_scale_dev(int il) const { (void) il; return nullptr; }
    /// Helper for route_card() overrides: forwards to route_rows(), passing GPU pruning options and telemetry only
    /// during moe_card() decode/verify when opt-in pruning is enabled.
    void route_rows_card(int n, int gate, float in_scale, const float* bias, const float* escale,
                         bool norm, float w_scale, int32_t* ids, float* w, int bias_from_rank = 0);
    /// The shared expert, into fo_.  It runs on the GPU while the host routes.
    virtual void moe_shared(const Layer& L, int il, int n) = 0;
    /// False: run() launches moe_shared() as it is where it replays a layer's other launches (Layer::shared stays
    /// empty), for a family whose shared expert is a launch or two that a graph launch costs the host more than.
    virtual bool shared_recorded() const { return true; }
    /// True: moe_card() leaves the routed experts' sum (d_ weighted by d_wts_, onto fo_) of a call of n tokens to the
    /// family, which folds it into what follows (Inkling 2's layer_tail()), and sets moe_left_.  The weights are then
    /// still to be multiplied by moe_left_scale_[id] where that is set (expert_weights()'s product).
    virtual bool moe_sum_later(int n) const {
        (void) n;
        return false;
    }
    bool moe_left_ = false;
    const float* moe_left_scale_ = nullptr;
    /// Opt-in single whole-model graph for full-VRAM decode/window (STRATA_POLY_FULL_GRAPH=1, default OFF on Metal/HIP/SYCL).
    static bool full_graph_enabled() noexcept;
    /// Opt-in prefill speedup & Windows pinned-mirror fast path (STRATA_POLY_PREFILL_FAST=1, default OFF).
    static bool prefill_fast_enabled() noexcept;
    /// Opt-in Hybrid DFlash2 (active=1 DFlash2 / active>=2 --batch-mtp, STRATA_POLY_HYBRID_DF2=1, default OFF).
    static bool hybrid_df2_enabled() noexcept;
    /// Whether Engine::load_shape() should load the model's embedded MTP draft block.
    /// When an external block drafter (e.g. --dflash2) is configured:
    /// - if native CUDA/HIP batched DFlash2 will serve --batch > 0 (`native_batch_df2`), skip embedded MTP so
    ///   `guessing` stays false and step_batch() runs by default;
    /// - if --layer-split or --batch > 0 disables DFlash2 (neither hybrid nor native_batch_df2), fall back to
    ///   embedded MTP rather than dropping all speculation;
    /// - if hybrid DFlash2 is active under --batch > 0, load embedded MTP only when --batch-mtp is enabled.
    static bool should_load_embedded_draft(bool draft, int window, bool ext_block_drafter, bool split, int batch,
                                           bool hybrid_df2, bool batch_mtp, bool native_batch_df2 = false) noexcept {
        if (!draft || window == 1) return false;
        if (!ext_block_drafter) return true;
        if (native_batch_df2) return false;
        if (split || (batch > 0 && !hybrid_df2)) return true;
        return hybrid_df2 && batch > 0 && !split && batch_mtp;
    }
#if defined(STRATA_GPU_METAL)
    /// Opt-in zero-copy GPU token_embd gather on >=32 GiB Metal Macs (STRATA_METAL_GPU_EMBED=1, default OFF).
    static bool metal_gpu_embed_enabled() noexcept;
    /// Opt-in batch overlap: pre-record ev_df2_tap_ before keep_step commit + async commit submit
    /// + extend st_host_srcs_idle_ across step_windows()/keep_step() (STRATA_METAL_BATCH_OVERLAP=1, default OFF).
    static bool metal_batch_overlap_enabled() noexcept;
    bool metal_zero_blit_picks() const noexcept;
#endif
    /// True: route_card() always succeeds for this architecture, so full-VRAM passes may pre-arm Layer::card=1
    /// before token 0 instead of recording throwaway per-layer graphs.
    virtual bool card_route_supported() const { return false; }
    /// Opt-in host-only step preparation (no eager H2D copy or event record) for single whole-model graph capture.
    /// Returns true when the architecture populated any host-pinned buffer (*h_extra -> *d_extra, *extra_words 32-bit
    /// words) to be uploaded inside the captured graph via copy3; false falls back to the standard eval() path.
    virtual bool prepare_step_host_only(const int32_t* tokens, int n, const void** h_extra, void** d_extra,
                                        int* extra_words) {
        (void) tokens;
        (void) n;
        (void) h_extra;
        (void) d_extra;
        (void) extra_words;
        return false;
    }
    /// Architecture readiness guard for try_window_full_graph() (e.g. Qwen4 asserts df2_row_off_ == 0).
    virtual bool window_full_graph_ready() const { return true; }
    /// False: nothing on the host reads this call's router scores and experts' input (h_rl_, h_x_), so moe_router()
    /// leaves them on the card.
    virtual bool router_rows_to_host(int n) const {
        (void) n;
        return true;
    }
    bool whole_rec_ = false;         ///< a call's whole pass is being recorded (head, experts and tail of every layer)
    bool whole_chunk_end_ = false;   ///< last layer run of a split whole-pass chunk (blocks cross-layer fusion)
    bool step_wave_pass_ = false;    ///< contiguous single-pass step()/step_multi()/step_windows() calling moe_parallel_wave() without per-layer graph splits
#if defined(STRATA_GPU_METAL)
    bool planar_q8_ok_ = false;
    int planar_repack_tensors_ = 0;
    size_t planar_repack_bytes_ = 0;
    bool output_planar_q6_n8_ = false;
    int saved_expert_swaps_ = -1;
    virtual bool head_slices_aligned_8() const { return true; }
    void maybe_repack_planar_q6k(bool allow_head = true);
    virtual void maybe_repack_planar_q8_k8() {}
    /// Opt-in per architecture: returns true if a dense Q8_0 tensor `name` may be repacked to Planar Q8_0 at load.
    virtual bool allow_planar_q8_tensor(const std::string& name) const {
        (void) name;
        return false;
    }
    /// Opt-in per architecture: run moe_shared() + moe_card() as concurrent ParallelScope waves inside whole_rec_.
    /// Returning false falls through to stock moe_shared() + moe_card().
    virtual bool moe_parallel_wave(Layer& L, int il, int n) {
        (void) L, (void) il, (void) n;
        return false;
    }
#endif
    /// The scores of a layer's router for n tokens, into rl_.  The engine's own: the router's matrix times the
    /// experts' input (xn_).
    virtual void router_scores(const Layer& L, int n);
    /// router_scores() is lin(gate_inp) on xn_ with xq_: moe_router() may run it beside the next layer's
    virtual bool plain_router() const { return true; }
    /// The router (ffn_gate_inp) goes to VRAM as BF16 when its F32 values are all BF16 ones (upload()'s kExactBF16):
    /// lin() widens BF16 exactly and sums as for F32, so the same scores from half the bytes.  false (the default):
    /// as its file has it.
    virtual bool router_bf16() const { return false; }
    /// What is done to `rows` rows of logits on the card before they are copied out.
    virtual void finish_logits(float* logits, int rows) { (void) logits, (void) rows; }
    /// What a token's embedding is multiplied by on its way in.
    virtual float embed_scale() const { return 1.f; }
    /// What a sequence has beside its recurrent state and its rows, in bytes: it is saved and brought back with
    /// the state (save_state(), load_state()).  load_extra() gets the position the state is for.
    virtual size_t extra_bytes() const { return 0; }
    virtual void save_extra_only(uint8_t* dst) {
        (void) dst;
        if (extra_bytes() > 0) {
            throw std::logic_error(
                "save_extra_only: architecture reports extra_bytes() > 0 without overriding save_extra_only()");
        }
    }
    /// Whether a non-RO `burst_window(tokens, t)` at `pos_` may overwrite any extra_bytes() slot needed on rollback
    /// (or needs `restore_extra_only()` side effects on rollback). Conservative default: true when `extra_bytes() > 0`.
    virtual bool burst_needs_extra(int t) const {
        (void) t;
        return extra_bytes() > 0;
    }
    virtual void load_extra(const uint8_t* src, int64_t pos) { (void) src, (void) pos; }
    virtual void restore_extra_only(const uint8_t* src, int64_t pos) { load_extra(src, pos); }
    virtual void on_burst_rollback() {}
    /// Layer il's part of what save_state() writes, to its place in dst: the layer's recurrent state, and what
    /// extra_bytes() counts for it, as they are once the layer has run every token before `pos`.  The card is
    /// done with the layer when this is called.  save_state() is this for every layer; read() calls it for a
    /// layer when the layer gets to a checkpoint, which is before the layers after it do.
    virtual void save_layer(int il, int64_t pos, uint8_t* dst) = 0;
    /// The draft block's attention for n tokens from position `pos`.  xn_ and xq_ hold its normed input; ao_ gets
    /// its output, and the tokens leave their rows in its caches.  block_rows() only leaves the rows.
    virtual void block_attend(int64_t pos, int n) { (void) pos, (void) n; }
    virtual void block_rows(int64_t pos, int n) { (void) pos, (void) n; }
    /// Which recording of a layer's head fits n tokens from pos().  Launches that are sized by the rows they read
    /// are recorded once for each size (room()), and the architecture numbers the sizes from 0.
    virtual int head_key(int il, int n) const { (void) il, (void) n; return 0; }
    /// The same for a layer's tail, whose recording is one for every size unless the architecture has several (a
    /// layer that runs more than once a token, each time with a state of its own).
    virtual int tail_key(int il, int n) const { (void) il, (void) n; return 0; }
    /// Above 0: a call's whole pass (run()) is recorded as two graphs, the first of this many layers' runs, so that
    /// the card starts on it while the host launches the second.
    virtual int whole_first_layers() const { return 0; }
    /// True: a call's whole pass is recorded with programmatic dependent launches (pdl.hpp, pdl_scope()): a kernel
    /// launched with launch_pdl() starts while the one before it ends, and waits for it in pdl_wait().
    virtual bool whole_pdl() const { return false; }
    /// False: a token's layers (run() of one token) are recorded and replayed only while its experts are routed on
    /// the card (card_routes(): its whole pass can be one recording), and are otherwise launched one by one.  Windows
    /// and step()'s rows keep their recordings.
    virtual bool layer_records() const { return true; }
    /// layer_head() takes step()'s rows in one call: the products for every row at once, and each row's recurrent
    /// state and attention rows from its own sequence (rows_of_, seq_state(), seq_buf()), its position from at_.
    /// Otherwise step() runs the head a row at a time, with the row's sequence bound.
    virtual bool batch_heads() const { return false; }
    /// With batch_heads(): layer_tail() takes step()'s rows too (rows_of_ set), for a recurrent state of each row's
    /// own sequence after the experts (Inkling 2's convolution of the experts' sum).  step() then records a tail by
    /// its rows' sequences, as a head, and does not split the rows into halves.
    virtual bool tail_by_rows() const { return false; }
    /// True: inside step()/step_batch() whole-pass recording, set whole_rec_ = true so fused layer-tail epilogues
    /// (e.g. moe_sum_later() / q4_moe_combine_gr_write) fire across the recorded multi-sequence graph.
    virtual bool whole_step_rec() const { return tail_by_rows(); }
    /// The architecture's step() rows leave the recurrent state after a row at Row::snap (step() with guesses).
    virtual bool rows_snaps() const { return false; }
    virtual bool step_ro_verify_supported() const { return false; }
    virtual void alloc_step_ro_verify() {}
    virtual void commit_step_ro_verify(const int* seqs, const int* first, const int* kept, const int32_t* tokens,
                                       const int64_t* pos0, int n) {
        (void) seqs;
        (void) first;
        (void) kept;
        (void) tokens;
        (void) pos0;
        (void) n;
    }
    /// While step() runs a head in one call: each row's sequence and position, row after row; else null.  snap: for
    /// the first of a sequence's two rows, where every recurrent layer leaves the state after it (at its place in
    /// state_, as a window's snapshots), for keep_step() to go back to; else null.
    struct Row {
        int seq;
        int64_t pos;
        float* snap = nullptr;
    };
    const Row* rows_of_ = nullptr;
    int n_rows_of_ = 0;
    const int* step_launch_seqs_ = nullptr;
    int step_launch_n_ = 0;
    /// p, a place in the bound sequence's recurrent state, at the same place in sequence s's.
    float* seq_state(int s, const float* p) const;
    /// p, a place in one of the bound sequence's buffers (kv_alloc(), seq_alloc()), at the same place in s's.
    void* seq_buf(int s, const void* p) const;
    /// The rotary position of a row of text: its place in the sequence, unless pictures before it took fewer
    /// positions than rows.
    virtual int64_t turn(int64_t row) const { return row; }
    /// The buffers that hold a row a token, and pos(), moved `by` rows on (back, when negative): a call for one
    /// token then works in the place of another row of a window (run()).  An architecture adds its own buffers
    /// that a layer's head leaves for the layer's tail.
    virtual void shift_rows(ptrdiff_t by);
    /// The tokens of a window of t that leave the recurrent state as it is after them, a bit a token.
    unsigned snap_tokens(int t) const;
    /// The other names of a tensor or a metadata key in the files of this architecture, or null.
    virtual const Names* tensor_alias(const char* name) const { (void) name; return nullptr; }
    virtual const Names* meta_alias(const char* key) const { (void) key; return nullptr; }

    // ---- what it builds on ----
    /// Whether layer il is this engine's: one of [lo_, hi_), or the draft block on the card that ends the model.
    bool runs(int il) const { return il >= lo_ && (il < hi_ || hi_ == n_layer_); }
    size_t card_raw_state_bytes() const { return state_n_ * sizeof(float) + extra_bytes(); }
    size_t card_state_data_bytes() const {
        return checkpoint_state_data_bytes(state_n_, opt_.checkpoint_dtype);
    }
    size_t card_state_bytes() const { return card_state_data_bytes() + extra_bytes(); }
    /// Non-Metal host heap caches owned by this architecture (e.g. Qwen4 PleReader row cache) that count toward
    /// process physical footprint but are not tracked by MTLDevice::currentAllocatedSize().
    virtual size_t host_extra_bytes() const { return 0; }
    /// Every expert of this engine's layers is in its cache.
    bool all_cached() const { return cached_ == n_moe_ * n_expert_; }
    BatchMtpMode effective_batch_mtp_mode() const {
        if (opt_.batch_mtp_mode != BatchMtpMode::kOff) return opt_.batch_mtp_mode;
        return opt_.batch_mtp ? BatchMtpMode::kOn : BatchMtpMode::kOff;
    }
    bool batch_mtp_enabled() const { return effective_batch_mtp_mode() != BatchMtpMode::kOff; }
    /// Adaptive gate for --batch-mtp auto: returns true when draft_many() should run the draft layer for `active_seqs`.
    bool should_draft_step(int active_seqs);
    void record_gate_step_stats(int64_t d_gpu, int64_t d_cpu, double d_cpu_ms, double step_ms);
    void record_gate_accept(int offered, int accepted);
    size_t snap_elem_bytes() const { return snap_dtype_ == SnapDtype::kF32 ? sizeof(float) : sizeof(uint16_t); }
    void* snap_ptr(void* base, size_t elem_off) const {
        return base ? static_cast<uint8_t*>(base) + elem_off * snap_elem_bytes() : nullptr;
    }
    void save_snap(void* dst, const float* src, size_t n);
    void restore_snap(float* dst, const void* src, size_t n);
    void check_snap_overflow_and_fallback();
    /// The rows a call of n tokens leaves in r_, to h (pinned) for the next card's engine, which goes on from them.
    void hand_on(int64_t pos, int n, float* h);
    float* pass_rows(int n);
    /// The carried rows (carry_rows()) of a call's n tokens to h, behind their rows of r_ there, for the next card;
    /// and on that card, the ones of its call of n tokens from row `from` of what the card before handed on.
    void carry_out(float* h, int n);
    void carry_in(int64_t from, int n);
    /// kGuessMat: quantized again to guess_type_ (Q4_0, Q5_0, Q4_K, Q5_K, Q6_K or IQ4_NL), for a matrix only guesses
    /// are made with (or opt-in --attn-requant / --dense-requant).  Never upsizes a tensor that is already the same
    /// size or smaller.
    /// kExactBF16: an F32 tensor all of whose values are BF16 ones (exact_bf16()) goes to VRAM as BF16, the same
    /// values in half the bytes; any other as kAnyMat.
    /// kHcFp8: opt-in row-scaled FP8 E4M3 Hyper-Connection rows (--hc-fp8 / STRATA_POLY_HC_FP8=1) on CUDA SM89+;
    /// quantizes eligible F32/F16/BF16/Q8_0 HC matrices at load time before fill_expert_cache() to reclaim VRAM.
    enum Want { kF32, kFloatMat, kAnyMat, kGuessMat, kExactBF16, kHcFp8 };
    bool hc_fp8_active() const noexcept { return hc_fp8_on_; }
    /// Upload preference for MoE shared expert projections (load_moe()) and LM head (load()).
    virtual Want shexp_want() const { return kAnyMat; }
    virtual Want head_want() const { return kAnyMat; }
    /// Parse a --dense-requant spec ("q4_k", "q4_0", "q5_0", "q5_k", "iq4_nl", with optional "+head" suffix,
    /// case-insensitive).  Returns false on invalid syntax.
    static bool parse_dense_requant(const std::string& spec, uint32_t& type_out, bool& head_out) {
        std::string s = spec;
        for (char& c : s)
            if (c >= 'A' && c <= 'Z') c = (char) (c - 'A' + 'a');
        head_out = false;
        if (s.size() > 5 && s.compare(s.size() - 5, 5, "+head") == 0) {
            head_out = true;
            s.resize(s.size() - 5);
        }
        if (s == "q4_0") type_out = 2;
        else if (s == "q5_0") type_out = 6;
        else if (s == "q4_k") type_out = 12;
        else if (s == "q5_k") type_out = 13;
        else if (s == "iq4_nl") type_out = 20;
        else {
            type_out = 0;
            head_out = false;
            return false;
        }
        return true;
    }
    /// The tensor is F32 and every value of it is a BF16 one (its low 16 bits are zero).
    bool exact_bf16(const TensorInfo* t) const;
    uint32_t guess_type_ = 2;   ///< kTypeQ4_0
    int requant_tensors_ = 0;
    size_t requant_saved_bytes_ = 0;
    Dev upload(const TensorInfo* t, const std::string& name, int64_t n_in, int64_t n_out, Want want,
               float (*fix)(float) = nullptr);
    Dev upload_as(const TensorInfo* t, const std::string& name, int64_t n_in, int64_t n_out, Want want,
                  float (*fix)(float));
    float global_scale(const TensorInfo& t) const;
    const TensorInfo* tensor(int il, const char* name) const;
    const TensorInfo* tensor_in(const Shards& source, int il, const char* name) const;
    const Shards& home(const TensorInfo& t) const;
    const MetaValue* meta_in(const Shards& g, const char* key) const;
    /// A number of the model's shape, which its file must have.
    int shape_i(const char* key) const;
    float shape_f(const char* key) const;
    void load_shape();
    void read_expert_weights(const Shards& source, int il, Layer& L) const;
    void load_moe(int il, bool shared = true);
    void alloc();
    void shared_scratch();
    float* draft_input(const int32_t* tokens, int64_t row, const float* h, int n);
    virtual void draft_rows(const int32_t* tokens, int first, int n);
    void zero_draft_gap(int64_t from, int64_t to);
    void heal_draft_gap();
    /// Optional architecture override that handles the full draft-gap zeroing (ring + cold store + auxiliary buffers).
    /// Returning true skips `Engine::zero_draft_gap()`'s linear buffer loop and `on_zero_draft_gap()`.
    virtual bool on_zero_draft_gap_custom(int64_t from, int64_t to) {
        (void) from;
        (void) to;
        return false;
    }
    virtual void on_zero_draft_gap(int64_t from, int64_t to) {
        (void) from;
        (void) to;
    }
    /// A window's guesses after `token` into h_block_ (block_n_ of them): the model's own layers over a block of
    /// block_mask() rows, or the family's drafter (own_blocks()).
    virtual void guess_block(int32_t token);
    /// True: the family guesses blocks itself (guess_block()), with --window above 1.
    virtual bool own_blocks() const { return false; }
    /// Single-sync verify+draft hook invoked inside greedy window() after likeliest_rows and before sync.
    virtual bool fuse_draft_after_window(const int32_t* w, int t) {
        (void) w;
        (void) t;
        return false;
    }
    /// Called immediately after window() synchronizes st_ when fuse_draft_after_window() returned true.
    virtual void on_fused_draft_synced() {}
    /// Opt-in GPU-chained MTP hook invoked from draft(token, i, &prob) when draft_ && !block_guess_.
    virtual bool try_mtp_chain_draft(int32_t token, int i, float* prob, int32_t* out_tok) {
        (void) token;
        (void) i;
        (void) prob;
        (void) out_tok;
        return false;
    }
    /// True: recurrent layers support read-only verify (zero snapshot writes during window() + single-launch commit
    /// in keep()), so alloc() only needs 1 snapshot slot for burst_window() and keep() never replays the model.
    virtual bool ro_verify_supported() const { return false; }
    virtual bool ro_verify_active(int t) const {
        (void) t;
        return false;
    }
    virtual void alloc_ro_verify() {}
    virtual void commit_ro_verify(int n) { (void) n; }
    /// True when concurrent Batch DFlash2 policy is configured (Metal with STRATA_POLY_BATCH_DF2=1),
    /// so load_shape() can skip loading the unused embedded MTP block (blk.40).
    virtual bool batch_df2_configured() const { return false; }
    /// Extra decode/logits/card_rows row budget reserved in alloc() for batch DFlash2 step_windows() (0 when off).
    virtual int batch_window_rows_cap() const { return 0; }
    /// True when the architecture supports copy-on-commit multi-sequence RO-GDN/PLE verify in step_windows().
    virtual bool ro_step_verify_supported() const { return false; }
    /// Lazily allocates multi-sequence RO verify scratch on first step_windows() (0 bytes when unused).
    virtual void ensure_ro_step_verify() {}
    virtual void ensure_ro_step_mini_tree() {}
    virtual void prepare_batch_mini_trees(const int* seqs, const PolyTreeSpec* trees, int n) {
        (void) seqs;
        (void) trees;
        (void) n;
    }
    virtual void fill_batch_kv_at(const long long* kv_at_host, int total_rows) {
        (void) kv_at_host;
        (void) total_rows;
    }
    /// Single-launch copy-on-commit of GDN/PLE states for all sequences verified by the pending step_windows().
    virtual void commit_ro_step_verify(const int* seqs, const int32_t* tokens, const int* tok_off, const int* counts,
                                       const int64_t* pos0, const int* kept, int n,
                                       const PolyCommitPath* paths = nullptr) {
        (void) seqs;
        (void) tokens;
        (void) tok_off;
        (void) counts;
        (void) pos0;
        (void) kept;
        (void) n;
        (void) paths;
    }
    virtual bool tree_verify_active(int t) const {
        (void) t;
        return false;
    }
    virtual void prepare_tree_verify(const PolyTreeSpec& tree) { (void) tree; }
    virtual bool tree16_verify_active(int t) const {
        (void) t;
        return false;
    }
    virtual void prepare_tree16_verify(const PolyTreeSpec16& tree) { (void) tree; }
    virtual void commit_ro_verify_tree(int n, const PolyCommitPath& path) {
        (void) n;
        (void) path;
    }
    virtual bool ro_verify_seqs_active(int total_rows) const {
        (void) total_rows;
        return false;
    }
    virtual void commit_ro_verify_seqs(const int* seqs, const int* first, const int* keep, int n_seqs) {
        (void) seqs;
        (void) first;
        (void) keep;
        (void) n_seqs;
    }
    virtual void on_before_step_multi() {}
    virtual void on_keep_step_multi(const int* seqs, const int64_t* pos0, const int* first,
                                    const int* kept, const int* rows, int n_seqs) {
        (void) seqs;
        (void) pos0;
        (void) first;
        (void) kept;
        (void) rows;
        (void) n_seqs;
    }
    const Image* image_at(int64_t row) const;
    void check_image_rows(int64_t pos, int n) const;
    bool input(int32_t token, int64_t row, float* dst) const;
    void embed_rows(const int32_t* tokens, int64_t pos, int n, float* rows) const;
    void lin(const Dev& w, const float* x, float* y, int n, const void* xq = nullptr, int rows_per_x = 0);
    void lin_half(const Dev& w, const float* x, float* y, int n, const void* x_h, int rows_per_x = 0);
    /// lin(w1 -> y1) and lin(w2 -> y2) of one input, in one launch where the two are Q8_0 of one shape.
    void lin_pair(const Dev& w1, const Dev& w2, const float* x, float* y1, float* y2, int n, const void* xq,
                  bool xq_is_half = false, const void* xh_in = nullptr);
    void lin_raw(const Dev& w, const float* x, float* y, int n, const void* xq, int rows_per_x, bool xq_is_half = false);
    /// Fused residual add (optional) + RMS norm + projection input quantization (FP16 into mqx_ on Metal prefill,
    /// else Q8_1 into xq_q8). Returns the populated input buffer (or nullptr) and sets xq_is_half accordingly.
    const void* norm_proj_in(float* r, const float* add, const float* w, float* xn, void* xq_q8,
                             bool& xq_is_half, int n, float eps = -1.0f);
    /// Member wrapper over `strata::poly::rms_norm()` that invalidates `hip_xn_f16_rows_` whenever `y == xn_`.
    void rms_norm(const float* x, const float* w, float* y, int n, int rows, float eps, void* stream,
                  int y_stride = 0) {
        if (y == xn_) clear_hip_xn_f16();
        strata::poly::rms_norm(x, w, y, n, rows, eps, stream, y_stride);
    }
    /// Replay a recorded graph on `st_` and invalidate host-side `hip_xn_f16_rows_` since replay mutates GPU buffers.
    void launch_graph(void* g, const char* what);
    /// Fused dense FFN: Metal decode uses 2-launch dense_gu_{swiglu,geglu}_q8 + down; Metal prefill uses
    /// lin_pair + {swiglu_clamp_half,geglu_half} into mqx_ + lin_half(down); safe fallback elsewhere.
    void dense_ffn_fused(const Dev& gate, const Dev& up, const Dev& down, const float* x, const void* xq,
                         bool xq_is_half, float* y, int n, bool gelu = false, float clamp = 0.0f);
    /// Products of one x, nothing writing x between them: in the scope a prompt's lin() quantizes x once for the
    /// products of one type (SYCL: Mmq::quantize() writes the same halves each time, so the same bits).  Scopes nest.
    /// STRATA_SYCL_QUANTIZE_ONCE=0: each product quantizes x, as before.
    struct SameX {
        Engine& e;
        explicit SameX(Engine& en) : e(en) {
            if (e.same_x_++ == 0) e.drop_held_x();
        }
        ~SameX() {
            if (--e.same_x_ == 0) e.drop_held_x();
        }
        SameX(const SameX&) = delete;
        SameX& operator=(const SameX&) = delete;
    };
    static bool quantize_once();
#if defined(STRATA_GPU_METAL)
    uint64_t held_x_epoch() noexcept;
    void invalidate_held_x_epoch() noexcept;
#endif
    void drop_held_x(bool clear_prequant = true) noexcept {
        held_x_ = nullptr;
        held_xq_ = nullptr;
#if defined(STRATA_GPU_METAL)
        a10_held_x_ = nullptr;
        a10_held_xh_ = nullptr;
        a10_held_cols_ = 0;
        a10_held_n_ = 0;
        if (held_x_epoch_) invalidate_held_x_epoch();
        if (clear_prequant) clear_dense_i8_prequant();
#else
        (void) clear_prequant;
#endif
    }
    /// Target F16 row stride (halves) for cached `xn_` in `mqx_`: pads 2048 -> 2080 (+32 halves = +64 B) on
    /// gfx1151 to break 4 KiB power-of-2 pitch aliasing while leaving room for piggybacked small inputs (e.g. 512).
    int hip_xn_f16_target_stride(int n) const noexcept {
        if (n <= 0 || mqx_ == nullptr) return n_embd_;
        return (n_embd_ == 2048 && (size_t) n * (size_t) (2080 + 512) * sizeof(uint16_t) <= mqx_bytes_)
                   ? 2080
                   : n_embd_;
    }
    void clear_hip_xn_f16() noexcept {
        hip_xn_f16_rows_ = 0;
        hip_xn_f16_stride_ = 0;
    }
    /// Auxiliary side-stream fork/join helpers (for Shared Expert & GDN beta_alpha overlap on HIP).
    void side_fork();
    void side_join();
    void side_join_nothrow() noexcept;
    void flush_hip_sh_side();
    struct SideJoinGuard {
        Engine& e;
        bool active = false;
        void join() {
            if (!active) return;
            active = false;
            e.side_join();
        }
        ~SideJoinGuard() noexcept {
            if (!active) return;
            active = false;
            e.side_join_nothrow();
        }
    };
    /// Invalidate both SameX cached quantized input (`held_xq_`) and piggybacked HIP F16 `xn_` cache
    /// (`hip_xn_f16_rows_` / `hip_xn_f16_stride_`) before overwriting `mqx_`.
    void invalidate_mqx() noexcept {
        drop_held_x();
        clear_hip_xn_f16();
    }
    /// In a SameX scope: held_xq_ (default mqx_) holds x's n rows of cols as Mmq::quantize() writes them for a product of type.
    void hold_x(const float* x, int64_t cols, int n, int type, const void* xh = nullptr) {
        if (same_x_ == 0) return;
        // Preserve fresh DenseI8XCache prequant written immediately before hold_x() (e.g. q4_gr_*norm_half):
        // SameX entry/exit still clears prequant_pending via default drop_held_x(), and every mqx_ writer
        // clears or commits prequant_pending for the buffer it writes.
        drop_held_x(/*clear_prequant=*/false);
        held_x_ = x, held_xq_ = xh ? xh : mqx_, held_cols_ = cols, held_n_ = n, held_type_ = type;
    }
    const void* prepare_half_x(const float* x, int64_t cols, int n, bool require_mm_rows = true);
#if defined(STRATA_GPU_METAL)
    const void* prepare_a10_half_x(const float* x, int ni, int n);
#endif
    /// The layer's ExpertScales for rows of the experts ids[r] (on the card), or none.
    ExpertScales expert_scales(const Layer& L, const int32_t* ids = nullptr) const;
    void fill_expert_cache();
    /// --expert-gpu: the second card takes the experts fill_expert_cache() left out (expert_card.cpp).
    void fill_expert_card();
    void ensure_stage();
    void stage_pins();   ///< h_stage_, once an expert is staged
    void start_swaps();
    void plan_ahead(Layer& L, int il);
    void run(const int32_t* tokens, int n);
    bool try_eval_full_graph(const int32_t* tokens, bool picks, bool keep_logits);
    bool try_window_full_graph(const int32_t* tokens, int t, bool picks, bool want_fuse, const PolyTreeSpec* tree,
                               bool keep_logits, const PolyTreeSpec16* tree16 = nullptr);
    bool pick_way(int t);
    void took_way(int t, double ms);
    void layer(int il, int n);
    void save_last(uint8_t* dst);
    void moe_router(const Layer& L, int n);
    bool moe(Layer& L, int il, int n, const std::function<void()>* first = nullptr);
    struct DeferState {
        bool active = false;
        int prev_il = -1;
        int prev_pass = 0;
        int rows = 0;
        int slot = 0;
        int gu_type = 0, u_type = 0, d_type = 0;
        float limit = 0.f;
        std::vector<CpuExpert> jobs;
        std::vector<float> x_copy;
        std::vector<uint8_t> late;
        std::vector<size_t> pinned_slots;
        std::function<void(int)> wait;
        std::function<void()> task;   ///< kept alive until defer_aside_->finish() (Aside::start stores &fn)
        double cpu_ms = 0.0;
    };
    bool moe_defer(Layer& L, int il, int n, bool allow_defer_cur, DeferState& pending,
                   const std::function<void()>* apply_prev = nullptr);
    void defer_finish(DeferState& pending);
    bool card_moe(int n);
    bool moe_card_ring(Layer& L, int il, int n, bool defer_active = false, bool defer_cur = false);
    bool moe_card(Layer& L, int il, int n, bool defer_active = false, int prev_il = -1, int prev_pass = 0,
                  bool defer_cur = false, bool pre_rung = false);
    /// Minimum token count for batched GPU MoE (moe_rows()). On Metal, non-step/window/block prompts above
    /// kMetalBellMaxRows (16) when partial-cache — or above max(1, card_rows() / n_used_) when all_cached() and
    /// metal_autotune_enabled() — enter moe_rows() directly instead of falling through to host-synced Engine::moe(),
    /// while keeping decode windows, batch step(), and block passes at kStageRows (32).
    int moe_stage_min_rows() const;
    /// Whether n tokens take layer L's routed experts as a prompt batch, through MMQ (moe_rows()), and not a few at
    /// a time (moe()).
    bool batched(const Layer& L, int n) const;
    /// The routed experts' rows a call routed on the card has room for (d_): a window of a model that guesses its
    /// own block, or kSumRows.  The others keep kSumRows, whose windows past it are routed on the host as before.
    int card_rows() const;
    /// Far-fetch / staging floor row budget (stays bounded by opt_.window * n_used_ on partial-VRAM offload).
    int far_rows() const;
    void moe_add(int n);
    // record(): null when the card has no VRAM for the recording even after drop_recordings(); `work` has then run
    // unrecorded (run_direct()), unless `run_if_not` is false, when the caller runs it with run_direct() itself.
    template <class F>
    void* record(F&& work, bool run_if_not = true);
    template <class F>
    void run_direct(F&& work);
    /// cudaGraphInstantiate, with VRAM given back first when the card has none for it (the step recordings, then
    /// drop_recordings()); null when it still has none.  Its graph stays the caller's to destroy.
    void* instantiate(void* graph);
    /// record()'s recordings made before this call are destroyed, and made again where they are next needed.
    size_t drop_recordings();
    /// At a call's start, after a recording the card had no VRAM for: the expert cache gives up a piece for them.
    void graph_room();
    // step()'s recordings where the tails take the rows (tail_by_rows(): Inkling 2).  They are keyed by the rows'
    // sequences and rooms, so slots that come and go make more of them for as long as the engine runs: at most
    // step_cap_ are held, the least recently launched dropped first (trim_step_graphs()), and a recording the card has
    // no memory for runs unrecorded (record_step()).  The other families' step() records as before.
    bool step_replay(std::map<std::vector<int>, void*>& in, const std::vector<int>& key, const std::function<void()>& work);
    void* record_step(const std::function<void()>& work);
    void trim_step_graphs(size_t keep, bool all);
    void moe_rows(Layer& L, int il, int n);
    void stage(const Layer& L, const int32_t* experts, int m, void* stream, bool alone = false, size_t at = 0);
    void ring_stage(const Layer& L, const int32_t* experts, int m, void* stream, bool alone, unsigned slot);
    void stage_rest(const Layer& L, const int32_t* experts, const std::vector<int>& which, int m, void* stream,
                    bool alone, size_t at = 0);
    bool stage_ring_enabled() const noexcept { return opt_.stage_ring || metal_stage_ring_; }
    bool ring_plan(int* half);
    bool ring_plan_for(const Layer& L, int* half);
    void drop_ring_next();
    void reset_call_state();
    bool metal_widem_verify_on() const noexcept;
#if defined(STRATA_GPU_METAL)
    struct StepWaveGuard {
        Engine& e;
        bool prev = false;
        bool active = false;
        StepWaveGuard(Engine& eng, bool en) : e(eng), prev(eng.step_wave_pass_), active(en) {
            if (active) {
                e.reset_step_wave_state();
                e.step_wave_pass_ = true;
            }
        }
        ~StepWaveGuard() {
            if (!active) return;
            e.step_wave_pass_ = prev;
            e.moe_left_ = false;
            e.moe_left_scale_ = nullptr;
            try { e.reset_step_wave_state(); } catch (...) {}
        }
    };
#endif
#if defined(STRATA_GPU_METAL)
    static int parse_metal_moe_dq_min_rows_env(const char* raw);
    void fit_metal_stage();
    struct MetalStageJob {
        const Layer* L = nullptr;
        int il = -1;
        unsigned slot = 0;
        std::vector<int32_t> experts;
        void* wait_ev = nullptr;
    };
    struct MetalStageHalf {
        int il = -1;
        std::vector<int32_t> experts;
        bool matches(int layer_il, const int32_t* ex, int m) const {
            return il == layer_il && (int) experts.size() == m && std::equal(experts.begin(), experts.end(), ex);
        }
        void clear() {
            il = -1;
            experts.clear();
        }
    };
    void metal_stage_loop();
    void metal_stage_launch(const Layer& L, int il, const int32_t* ex, int m, unsigned slot);
    void metal_stage_wait(unsigned slot);
    void metal_stage_drain();
    void metal_stage_clear_halves();
    void metal_stage_stop();
    static constexpr int kMaxAggWindow = 8192;
    int agg_max_window() const;
    void ensure_agg_buffers(int win_rows, int tail_floats);
    void ensure_agg_cpu_buffer(int win_rows);
    void free_agg_work() noexcept;
    void free_agg_buffers() noexcept;
    size_t agg_buffers_bytes() const noexcept;
    void moe_rows_agg(Layer& L, int il, int n, int next_moe_il, int mid_tokens = 0);
#endif
    // The pinned mirror (build_mirror()): the routed experts the card does not hold, in pinned host memory in a
    // card slot's layout.
    void build_mirror();
    const uint8_t* mirror(int il, int e) const {
        return mirror_of_.empty() ? nullptr : mirror_of_[(size_t) il * (size_t) n_expert_ + (size_t) e];
    }
    uint8_t* mirror_take(int il);             ///< a spare slot of the layer's size, or null
    void lock_queue(int il, int e);           ///< Options::lock_experts: for lock_loop() to copy into the mirror
    void lock_loop();
    void lock_settle();                       ///< the copies lock_loop() has made, the mirror's now
    /// Options::lock_experts: an expert grow_cache() brings back keeps its copy in the mirror.  Those are mostly the
    /// experts the next long read takes from the cache again (widen_stage(), take_prompt()), which then go with no copy
    /// back from the card: given back, the copies held every 4,833-token read of Qwen3.6 UD-Q3_K_M on a 4090 2-3%
    /// under the default's.
    bool refills_mirror() const { return opt_.lock_experts; }
    void mirror_give(int il, int e);          ///< the expert is on the card: its slot is a spare again
    void mirror_keep(int il, int e, const uint8_t* vram);   ///< the expert leaves the card: its slot copied back
    GatherPiece* gather_slot();
    void vram_ahead(int j, int n, size_t part);
    const uint8_t* ahead_of(int il, int e, unsigned& read);
    bool up_busy() const;   ///< up_ has uploads ahead still to copy (up_last_)
    void mind_memory();
    void follow(int written);
    void follow_loop();
    void embed(int32_t token, float* dst) const;
    void dbg(const char* name, int il, const float* dev, int n);
    float* fbuf(size_t n);
    int room(int n) const;
    int room_key(int n) const;
    void* dmalloc(size_t bytes, const char* what);
    /// `live`: memory that the card and the host read and write while a kernel runs (the doorbell): on HIP
    /// coherent (hipHostMallocCoherent), so the card never reads it from a cache; on CUDA all pinned memory is.
    void* hmalloc(size_t bytes, const char* what, bool live = false);
    void hfree(void* p);
    void alloc_h_res(int need_rows, size_t r_bytes);
    void free_h_res() noexcept;
    std::vector<uint8_t> ram_keep(const std::vector<float>* lately = nullptr) const;
    bool read_file(uint8_t* dst, const uint8_t* src, size_t n, bool copy = false, bool uncached = false) const;
    /// A write into VRAM, on st_.  Every one of them goes through these two or is an async call on a stream of
    /// its own: see the note on h2d() in engine.cpp.
    void h2d(void* dst, const void* src, size_t bytes);
    void zero_vram(void* dst, size_t bytes);
    /// An attention cache for alloc_caches(): `bytes` for every `per` rows, with addresses for the whole context
    /// and VRAM for the rows the sequence has reached (cover()).
    void* kv_alloc(size_t bytes, int per);
    /// As kv_alloc(), for a buffer that must reach the whole sequence even where the other attention arrays are cut to a ring
    /// (Qwen4's QSA indexer pool, --kv-block-stage-above): it grows with cover(), whatever kv_resident says, and trim_kv() leaves it.
    void* kv_alloc_lazy(size_t bytes, int per);
    /// Zeroes rows [row0, row1) of a cache whose first row is `p` on st_'s stream (no synchronize): `row_bytes` is
    /// a row (for a kv_alloc_lazy() pool, its `per`-row block).  A buffer in a kv_alloc()/kv_alloc_lazy() reservation
    /// takes its stride and row count from the reservation and only its mapped rows are touched; the rest is left
    /// alone and counted in skipped_rows.  Every memset is checked; the first error is logged with `what` and returned.
    int kv_zero_rows(const void* p, size_t row_bytes, int64_t row0, int64_t row1, const char* what,
                     int64_t* skipped_rows = nullptr);  // 0, or the cudaError_t that failed
    void cover_lazy(int64_t end);
    /// A buffer of the sequence's own that does not grow with it, such as a window layer's ring of rows.
    void* seq_alloc(size_t bytes, const char* what);
    bool alloc_for_draft_ = false;
    struct DraftAllocGuard {
        bool& flag;
        bool prev;
        explicit DraftAllocGuard(bool& f, bool on = true) : flag(f), prev(f) { flag = on; }
        ~DraftAllocGuard() { flag = prev; }
    };
#if defined(STRATA_GPU_METAL)
    bool alloc_for_kv_cow_ = false;
    struct KvCowAllocGuard {
        bool& flag;
        bool prev;
        explicit KvCowAllocGuard(bool& f, bool on = true) : flag(f), prev(f) { flag = on; }
        ~KvCowAllocGuard() { flag = prev; }
    };
    struct KvCowBufView {
        const void* pfx = nullptr;
        void* sfx = nullptr;
        size_t sfx_cap = 0;
        int32_t pfx_len = 0;
        int32_t pfx_blocks = 0;
    };
    struct PfxSlab {
        uint64_t id = 0;
        int64_t pfx_len = 0;
        int64_t pfx_blocks = 0;
        int64_t backing_rows = 0;
        int32_t idx_block = 0;
        size_t bytes = 0;
        int cache_refs = 0;
        int seq_refs = 0;
        std::vector<void*> p;
        std::vector<size_t> cap;
    };
    virtual void sync_kv_stream_for_cow() {}
    size_t kv_cow_next_buf_idx() const noexcept { return again_ != SIZE_MAX ? again_ : bufs_.size(); }
    int64_t seq_kv_cow_pfx_len(int s) const noexcept;
    int64_t seq_kv_cow_pfx_blocks(int s) const noexcept;
    KvCowBufView kv_cow_buf_view(int s, size_t buf_idx) const noexcept;
    void materialize_bound_kv_cow_prefix(int64_t keep_pos);
#endif
    /// VRAM in every attention cache for the rows below `end`, before a call writes them.
    void cover(int64_t end);
    void cover_rows(int64_t end);   // cover() without --kv-block-stage-above's fall-back
    size_t kv_unmapped_bytes(int64_t rows);   // what cover_rows() maps for `rows` rows beyond what is mapped
    /// cover() for rows whose cold blocks are not written here (copy_seq(), a CoW mount): no paged BasinKV promise.
    void cover_pages(int64_t end);

    // VRAM mapped onto addresses reserved for the most it can be, a piece at a time (CUDA's virtual memory
    // management): it grows and shrinks at its end and keeps its address, which recorded launches hold.
    struct Mapped {
        unsigned long long base = 0;   ///< a CUdeviceptr
        size_t reserved = 0, mapped = 0;
        size_t piece0 = 0;    ///< the piece size an equal-piece cache kept when it was cut to nothing
        bool equal = false;   ///< its pieces are all of one size even where the other reservations' are not (the expert cache)
        std::vector<std::pair<unsigned long long, size_t>> pieces;   ///< allocation handles and their bytes, in order
    };
    struct Kv : Mapped {
        size_t bytes = 0;   ///< for every `per` rows
        int per = 1;
    };
    void vmm_reserve(Mapped& m, size_t bytes);
    void vmm_map(Mapped& m, size_t bytes, size_t piece, const char* what);
    size_t wddm_clamp_free_bytes(size_t free_b) const;
    size_t wddm_shared_guard_tax_bytes() const;
    size_t linux_hip_uma_clamp_free(size_t free_b, bool log = false) const;
    size_t hip_uma_guard_free_bytes(size_t free_b, bool log = false) const;
    size_t vmm_map_wddm_guarded(Mapped& m, size_t target_bytes, size_t piece, size_t margin_bytes, const char* what,
                                bool zero_pieces, size_t cliff_margin_bytes = 0);
    void vmm_unmap(Mapped& m, size_t bytes);
    void vmm_settle();
    void vmm_free(Mapped& m);
    /// The pool (Options::vram_pool): handles of pg_ bytes, claimed once, that the maps take from and the unmaps give to.
    void vpool_claim(size_t bytes);
    bool vpool_claim_to_budget(size_t margin, size_t limit, size_t& claimed);
    bool vpool_release(size_t target_bytes, size_t* released_out = nullptr);
    size_t vpool_bytes() const { return vpool_.size() * pg_; }
    size_t kv_step_bytes() const;
    size_t total_kv_mapped_bytes() const;
    size_t pool_bytes_total() const;
    void track_dev_alloc(void* ptr, size_t bytes);
    void untrack_dev_alloc(void* ptr);
    void clear_tracked_dev_allocs();
    uint64_t engine_ledger_vram_bytes() const;
    uint64_t engine_vram_used_bytes(const VramBudgetSnapshot* snap = nullptr) const;
    size_t projected_step_kv_bytes(const int* seqs, int n, const int32_t* guesses,
                                   const int* multi_n_drafts = nullptr) const;
    size_t projected_step_windows_kv_bytes(const int* seqs, const int* counts, int n) const;
    void step_impl(const int* seqs, const int32_t* tokens, int n, const int32_t* guesses,
                   const int32_t* multi_drafts, const int* multi_n_drafts, int multi_stride);
    VramBudgetConfig vram_budget_config() const;
    VramBudgetSnapshot query_vram_snapshot(size_t extra_need_bytes, bool force);
    bool ensure_vram_for_kv(size_t more, bool allow_reclaim, int protect_seq = -2
#if defined(STRATA_GPU_METAL)
                            , MetalPendingFreeSnapshot* persist_pending = nullptr
#endif
    );
    void shrink_cache(size_t bytes);
    int grow_cache(size_t bytes, bool later = false);
    /// Chunked hipMalloc expert slabs (in-place O(delta) shrink & delta grow without VMM readdress penalties)
    /// plus opt-in GPU-mapped zero-copy Shared UMA slabs and batched Win32 O_DIRECT pinned staging uploads.
    struct ExpSlab {
        uint8_t* ptr = nullptr;    ///< device-accessible base pointer
        void* host_ptr = nullptr;  ///< host base pointer when shared_host==true (hipHostFree)
        size_t cap = 0;            ///< usable bytes (excluding trailing 256B kTail guard)
        size_t alloc = 0;          ///< total allocated bytes
        size_t used = 0;           ///< occupied bytes inside this slab
        bool shared_host = false;
    };
    struct ExpertUploadItem {
        int il = 0;
        int e = 0;
        uint8_t* dst = nullptr;
        size_t slot_bytes = 0;
    };
    bool slab_experts_enabled() const;
    bool used_direct_expert_upload() const;
    size_t expert_cache_bytes() const { return slab_experts_enabled() ? slab_total_cap() : arena_.mapped; }
    size_t slab_total_cap() const;
    size_t slab_total_alloc() const;
    size_t slab_total_used() const;
    size_t shared_slab_total_alloc() const;
    size_t shared_slab_total_used() const;
    void set_direct_uploaded(int il, int e, bool v);
    void free_exp_slabs();
    void free_shared_exp_slabs(bool sync = true);
    void upload_experts_batched(const std::vector<ExpertUploadItem>& items, bool allow_drop_pages);
    void slab_shrink_to(size_t target_bytes);
    int slab_grow_to(size_t target_bytes);
    int fill_shared_uma_experts();
    /// The buffers only a prompt's calls use (alloc()): mapped apart, and the expert cache's between prompts.
    Mapped prompt_map_;
    size_t prompt_bytes_ = 0;
    size_t prompt_cut_ = 0;
    int prompt_cap_rows_ = 0;
    int prompt_q_max_ = 256;
    bool prompt_mixed_tiles_ = false;
    bool prompt_init_mapped_ = false;
    bool prompt_lends_ = false, prompt_lent_ = false;
    /// The prompt products' work memory (Mmq::give()) where the prompt's buffers are lent: lent with them, and
    /// from the start (alloc()).
    Mapped work_map_;
    size_t work_bytes_ = 0;
    /// What take_prompt()'s cut of the expert cache gave up beyond the work memory's share (whole pieces).
    size_t work_over_ = 0;
    bool work_lent_ = false;
    size_t layout_prompt_buffers(int cap_rows, bool assign);
    size_t reclaimable_cache_headroom();
    void take_prompt(int need_rows = 0);
    void lend_prompt();
    /// The scratch in two layouts (scratch_layouts()): one for a call of fewer than kStageRows tokens, which stays,
    /// and one for a prompt's batch, which is part of prompt_map_ and lent with it.  use_scratch(true) gives the
    /// buffers their places in the prompt's, use_scratch(false) in the other.  Recordings are made and replayed
    /// with the few tokens' layout only.
    bool two_scratch_ = false, prompt_scratch_ = false;
    float* scratch_few_ = nullptr;
    float* scratch_batch_ = nullptr;
    void use_scratch(bool batch);
#if defined(STRATA_GPU_METAL)
    static bool metal_skip_unused_mmq_enabled() noexcept;
    static bool metal_scratch_shrink_enabled(bool* explicit_on = nullptr) noexcept;
    std::atomic<bool> metal_moe_mmq_deferred_{false};
    bool metal_moe_mmq_mixed_ = false;
    bool metal_moe_mmq_has_mqx_ = false;
    std::atomic<bool> metal_moe_mmq_captured_{false};
    void* metal_moe_mmq_base_ = nullptr;
    size_t metal_moe_mmq_total_ = 0;
    size_t metal_moe_mmq_at_[7] = {};
    std::mutex metal_moe_mmq_mu_;
    void dfree_tracked(void*& p);
    void ensure_metal_moe_mmq_buffers();
    void ensure_metal_mqx_buffer();
    void release_metal_moe_mmq_buffers();
    bool metal_scratch_shrink_eligible_ = false;
    bool metal_scratch_is_few_ = false;
    size_t metal_scratch_batch_floats_ = 0;
    size_t metal_scratch_few_floats_ = 0;
    virtual void* metal_alloc_scratch(size_t bytes) { return dmalloc(bytes, "scratch"); }
    void refresh_metal_logits_host() noexcept;
    void metal_proactive_prompt_headroom(size_t need_bytes);
    void shrink_metal_scratch_to_few();
    void regrow_metal_scratch_to_batch(size_t extra_need_bytes = 0);
#endif
    void fill_now();
    void widen_stage(bool two_layers = false);
    void narrow_stage();
    void trim_stage();
    void resize_card_cache(int mib);   ///< resize_cache() and mind_vram() for this engine's card
    bool mind_card_vram(bool allow_grow = true, bool mid_gen = false);
    /// demote_kv(): on HIP a claimed pool holds the VRAM a cut gave back (the card and Windows count it as used already), and
    /// mind_card_vram()'s pressure answer may not grow the expert cache into it: this does, as that function's own growth from the pool.
    int grow_from_pool();
    size_t trim_card_kv(int64_t end);
    size_t release_card_kv();
    int64_t kv_rows_for(int64_t end) const;   ///< the rows cover() maps for `end`
    size_t kv_bytes_needed_for(int64_t end) const;   ///< additional VRAM bytes needed to map `kv_` for `end` rows
    int64_t kv_grow() const;    ///< cover()'s step: kKvGrow, or kKvGrowBatch with batch slots off Metal
    int64_t kv_ahead() const;   ///< and the rows it maps past the call's
    void held_is_budget();
    void settle_swaps();
    virtual void clear_arch_graphs() {}
    /// Additional external reserve requested above the startup reserve via VRAM <mib>.
    /// Propagated into balanced Metal's small_cap (process-local) and > 24 GiB pre-launch host_reserve
    /// without double-deducting an already-resident external process on system-wide host availability.
    static size_t metal_external_reserve_bytes(int vram_reserve_mib, int asked_reserve_mib) noexcept;
    static size_t metal_effective_small_cap(size_t small_cap, size_t external_reserve_bytes) noexcept;
    static size_t metal_effective_host_reserve(size_t base_host_reserve,
                                               size_t external_reserve_bytes,
                                               size_t small_cap = SIZE_MAX,
                                               bool for_runtime_mind = false) noexcept;
    size_t metal_external_reserve_bytes() const noexcept;
#if defined(STRATA_GPU_METAL)
    using MetalVmStats = MetalVmSample;
    static std::optional<uint64_t> metal_small_ram_avail_from_vm(
        std::optional<uint64_t> file_backed_avail,
        uint64_t total_ram,
        uint64_t wired_bytes,
        uint64_t reclaimable_bytes,
        uint64_t compressor_bytes = 0,
        uint64_t swap_used_bytes = 0,
        uint32_t pressure_level = 0);
    static size_t metal_small_ram_cap_for(uint64_t total_ram, uint64_t swap_used_bytes,
                                          bool swap_growing = false,
                                          uint32_t pressure_level = 0,
                                          bool severe_swap_thrash = false) noexcept;
    static bool metal_swap_is_growing(const MetalVmStats& vm, uint64_t prev_swap_bytes,
                                      uint64_t low_swap_bytes,
                                      uint64_t prev_swapout_bytes = UINT64_MAX) noexcept;
    static bool metal_pool_reseed_allowed(
        bool rekeep_backed_off,
        size_t avail_bytes,
        size_t host_min_free_bytes,
        uint64_t total_ram,
        const MetalVmStats& vm,
        uint64_t prev_swap_bytes,
        uint64_t low_swap_bytes,
        const char** reason_out = nullptr,
        uint64_t prev_swapout_bytes = UINT64_MAX,
        bool in_place = false) noexcept;
    virtual MetalVmStats metal_vm_stats() const;
    virtual uint64_t metal_now_ms() const;
    virtual uint32_t metal_end_read_settle_sleep_ms() const noexcept { return 50; }
    void metal_refresh_vm_baseline(const MetalVmStats* fallback = nullptr);
    bool metal_predict_partial_cache() const;
    virtual std::optional<uint64_t> metal_host_available() const;
    virtual std::optional<uint64_t> metal_small_ram_host_avail() const;
    std::optional<uint64_t> metal_host_avail_for_budget(size_t small_cap) const;
    virtual uint64_t metal_host_total_bytes() const;
    virtual size_t metal_current_allocated_bytes() const;
    size_t metal_host_reserve() const;
    size_t metal_small_ram_cap() const;
    size_t metal_host_footprint_bytes() const;
    size_t metal_planned_pool_bytes() const;
    int64_t metal_auto_ram_experts_mib(size_t budget_bytes) const;
    int default_stage_mib(bool lend) const;
    struct MetalHeadroomBreakdown {
        size_t room = SIZE_MAX;
        size_t vram_room = SIZE_MAX;
        std::optional<uint64_t> avail;
        size_t host_reserve = 0;
        size_t cap_room = SIZE_MAX;
    };
    MetalHeadroomBreakdown metal_host_headroom_breakdown();
    size_t metal_host_headroom();
    void metal_invalidate_graphs();
    void metal_sync_memory();
    void metal_cover(int64_t end);
    struct MetalExpertSlab {
        uint8_t* base = nullptr;   // device ptr from dmalloc
        size_t capacity = 0;       // allocated bytes (includes kTail)
        size_t used = 0;           // bump cursor (<= capacity - kTail)
    };
    static size_t metal_slab_bytes_cfg() noexcept;
    int metal_slab_index_of(const uint8_t* p, size_t need_bytes = 1) const noexcept;
    bool metal_ptr_in_slabs(const uint8_t* p, size_t need_bytes = 1) const noexcept {
        return metal_slab_index_of(p, need_bytes) >= 0;
    }
    void metal_register_slab_indirect();
    void metal_release_all_slabs();
    size_t metal_compute_target_cache_bytes(bool for_runtime_mind, bool force_refill_cushion = false);
    size_t metal_shrink_cache(size_t target_bytes);
    int metal_grow_cache(size_t target_bytes, int max_slabs = 0,
                         const std::function<bool()>& should_yield = {});
    virtual void metal_resize_cache(size_t limit);
    bool metal_mind_memory(bool allow_grow = true, bool mid_gen = false, int max_slabs = 0,
                           const std::function<bool()>& should_yield = {});
    bool metal_end_read_stage_free_enabled() const noexcept;
    size_t release_metal_temp_stage();
    bool metal_end_read_unclamp_enabled() const noexcept;
    bool metal_end_read_reseed_enabled() const noexcept;
    bool metal_end_read_swap_reclaim_enabled() const noexcept;
    bool metal_pool_reseed_inplace_enabled() const noexcept;
    void clear_end_read_prompt_use() noexcept;
    int metal_end_read_reseed();
    std::vector<MetalExpertSlab> metal_slabs_;
    std::vector<std::vector<uint8_t*>> metal_free_slots_; // indexed by L.trade (size class), recycled empty slots inside kept slabs
    size_t metal_cache_limit_ = SIZE_MAX;
    size_t metal_cache_bytes_ = 0;
    size_t metal_warm_bytes_ = 0;
    unsigned metal_growth_samples_ = 0;
    uint64_t metal_swap_prev_bytes_ = UINT64_MAX;
    uint64_t metal_swap_low_bytes_ = UINT64_MAX;
    uint64_t metal_swapout_prev_bytes_ = UINT64_MAX;
    uint64_t metal_swapout_window_base_bytes_ = UINT64_MAX;
    int metal_calm_swap_samples_ = 0;
    uint64_t metal_calm_swap_last_ms_ = UINT64_MAX;
    uint64_t metal_last_mid_poll_ms_ = UINT64_MAX;
    uint64_t metal_last_shrink_ms_ = UINT64_MAX;
    uint64_t metal_last_grow_ms_ = UINT64_MAX;
    uint64_t metal_last_idle_poll_ms_ = UINT64_MAX;
    uint64_t metal_last_growth_sample_ms_ = UINT64_MAX;
    MetalPendingFreeSnapshot metal_pending_free_{};
    bool metal_host_warning_ = false;
    bool metal_small_cap_logged_ = false;
    int metal_whole_chunk_ = 0;
    int metal_end_read_stage_free_env_ = -1;
    bool metal_stage_temp_released_ = false;
    bool in_ensure_stage_ = false;
    bool metal_prompt_active_ = false;
    size_t metal_prompt_shrunk_bytes_ = 0;
    int metal_end_read_unclamp_env_ = -1;
    int metal_end_read_reseed_env_ = -1;
    int metal_end_read_reseed_max_ = kMetalEndReadReseedDefaultMax;
    int metal_pool_reseed_inplace_env_ = -1;
    std::vector<float> end_read_prompt_use_;
    int64_t end_read_prompt_rows_ = 0;
    int64_t metal_end_read_reseed_swaps_ = 0;
    struct StageCopyItem {
        int32_t expert = 0;
        int32_t j = 0;
    };
    static bool parse_metal_stage_sort_env(const char* raw);
    static int parse_metal_stagers_env(const char* raw);
    void metal_stage_copy(const Layer& L, int il, const int32_t* experts, int m, uint8_t* dst, Workers& pool,
                          std::vector<StageCopyItem>& scratch_order) const;
    bool metal_stage_sort_ = false;
    int metal_stagers_ = 4;
    mutable std::vector<StageCopyItem> stage_order_;
#if defined(STRATA_GPU_METAL)
    struct MetalNoCopyConsumer {
        const void** out_ptr = nullptr;
        const uint8_t* host_ptr = nullptr;
    };
    struct MetalNoCopySpan {
        const uint8_t* shard_base = nullptr;
        size_t shard_size = 0;
        void* reg_base = nullptr;
        size_t reg_len = 0;
        uintptr_t dev_base = 0;
        std::vector<MetalNoCopyConsumer> consumers;
    };
    std::vector<MetalNoCopySpan> metal_nocopy_spans_;
    bool metal_register_nocopy(const void** out_ptr, const uint8_t* ptr, size_t payload_bytes, size_t min_free_bytes,
                               const char* what);
    void metal_unregister_all_nocopy();
    const void* d_tok_embd_ = nullptr;   ///< zero-copy GPU view of token_embd.weight (STRATA_METAL_GPU_EMBED=1)
    int32_t* d_tok_ids_ = nullptr;       ///< device token IDs for GPU gather / fused window accept
    int32_t* h_tok_ids_ = nullptr;       ///< pinned token IDs staging buffer
#endif
#if defined(STRATA_GPU_METAL) && defined(STRATA_HAS_METAL_SME)
    struct SmePrefillEnv {
        bool enabled = false;
        bool auto_mode = false;
        bool long_prefill = false;
        float share = 0.25f;
        int min_rows = 24;
        bool fp32 = false;
        int disk_exp_cap = 16;
        int max_req_tokens = 1024;
    };
    static bool metal_cpu_has_sme();
    static SmePrefillEnv parse_sme_prefill_env(const char* en, bool has_sme,
                                               const char* sh, const char* mr, const char* f32,
                                               const char* lng = nullptr,
                                               const char* disk_cap = nullptr,
                                               const char* max_req = nullptr);
    static SmePrefillEnv read_sme_prefill_env();
    bool sme_prefill_eligible_for(const SmePrefillEnv& cfg, int n, bool pbias, bool ahead,
                                  int gu_type, int u_type, int d_type) const noexcept;
    int select_sme_prefill_experts(const Layer& L, int il, const SmePrefillEnv& sme_env, int rr, int n_ahead);
    std::unique_ptr<SmePrefillRunner> sme_runner_;
    std::vector<uint8_t> on_sme_;
    std::vector<uint8_t> sme_in_ahead_;
    std::vector<uint8_t> sme_expert_buf_;
    std::vector<int32_t> sme_cand_, sme_experts_, sme_off_, sme_cur_, sme_tok_rows_;
    std::vector<float> sme_tok_weights_;
    std::vector<SmeExpertJob> sme_jobs_;
#endif
#endif

    Options opt_;
    std::unique_ptr<Shards> gg_;
    std::unique_ptr<Shards> dg_;      ///< Options::draft_model, while the draft block is read from it
    const Shards* block_ = nullptr;   ///< the file the draft block is in: gg_ or dg_
    std::shared_ptr<Workers> workers_;   ///< on several cards, one for all of them: they take turns
    std::unique_ptr<Aside> aside_;       ///< hands the card a call's cached experts while the workers do the CPU's
    std::unique_ptr<Aside> defer_aside_; ///< runs deferred CPU experts asynchronously while the card advances to next layer
#if !defined(STRATA_GPU_METAL)
    std::unique_ptr<Aside> bell_aside_; ///< answers the doorbell's rings beside the caller (bell_serve_aside())
#endif
#if !defined(STRATA_GPU_METAL)
    std::unique_ptr<ExpertCard> ecard_;  ///< --expert-gpu's card, or null
#endif
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
    std::unique_ptr<DenseTc> dense_tc_;  ///< STRATA_POLY_DENSE_TC=1: BF16 TC GEMM for dense prefill
#endif
    int node_ = -1;
    LinuxNumaReason node_reason_{};
    // A layer split (open()).  The layers of the model are [lo_, hi_) here, and the engine of the next card has
    // the ones after.  A later card's engine reads its first layer's input from pass_, which the one before wrote:
    // a row of the residual a position, from pass_at_.
    int lo_ = 0, hi_ = 0;
    int end_ = -1;                        ///< what open() asked for hi_; -1: the model's end
    bool split_ = false;                  ///< one of several engines: a call sets its card first
    std::vector<int> split_devices_;      ///< device IDs participating in a --layer-split chain (set on the first card)
    std::unique_ptr<Engine> next_;
    int64_t read_draft_calls_ = 0;               ///< read_draft_calls_for_test()
    const float* pass_ = nullptr;
    int64_t pass_at_ = 0;
    int pass_n_ = 0;                      ///< the rows the card before handed on at pass_ (carry_in())
    float* h_pass_ = nullptr;             ///< pinned; h_pass_rows_ tokens' rows
    int h_pass_rows_ = 0;
    mutable Stats all_stats_;             ///< stats() of every card's engine together
    double node_share_ = 0;
    std::thread mapper_;                  ///< reads the experts' pages once after load, so they are mapped
    std::atomic<bool> mapper_done_{true}; ///< false while mapper_ is running; trim() defers trim_dropped_slot_ latch until true
    std::vector<MirrorPiece> mirror_blocks_;        ///< the mirror's pinned memory
    std::vector<uint8_t*> mirror_of_;               ///< per (layer, expert): its slot in the mirror, or null
    std::vector<std::vector<uint8_t*>> mirror_spare_;   ///< per trade class: free slots
    std::vector<size_t> mirror_stride_;             ///< per trade class: a slot's bytes
    bool mirror_registered_ = false;                ///< the pieces are cudaHostRegister()'s, not cudaMallocHost()'s
    // Options::lock_experts: lock_loop()'s thread, the experts asked of it (layer * n_expert + expert) and the copies
    // it has made, with their slots, under lock_m_; lock_done_n_ is lock_done_'s size, for lock_settle() to look at
    // without the lock.  lock_blocks_ are the thread's pinned pieces, freed once it is joined.  lock_idle_: no request
    // under way (trim() to the next read() or run()), when the thread copies.  lock_asked_, the main thread's: per
    // (layer, expert), asked of the thread and not settled yet.
    std::vector<uint8_t> lock_asked_;
    std::thread lock_thread_;
    std::mutex lock_m_;
    std::condition_variable lock_cv_;
    bool lock_quit_ = false;
    std::atomic<bool> lock_idle_{false};
    std::vector<int64_t> lock_want_;
    std::vector<std::pair<int64_t, uint8_t*>> lock_done_;
    std::atomic<int> lock_done_n_{0};
    std::vector<MirrorPiece> lock_blocks_;
    GatherPiece* gather_ring_ = nullptr;            ///< pinned piece lists of the gathers, taking turns
    void* gather_ev_[8] = {};                       ///< per list: marks the card's read of it
    int gather_at_ = 0;
    std::vector<int> stage_rest_;                   ///< stage()'s experts the mirror lacks: their places
    // While an answer is written the staging buffer is idle.  vram_ahead() uploads the next MoE layer's guessed
    // experts that the card lacks into it from the mirror, a group of slots a call, while the CPU computes this
    // layer's; that layer's call runs on the card the ones that have arrived (ahead_of()).
    struct Ahead {
        static constexpr int kSlots = 16;
        int il = -1;           ///< the layer the group's experts are of; -1: none
        int n = 0;
        uint32_t here = 0;     ///< the uploads known to have arrived, a bit each
        int32_t e[kSlots];
        void* up = nullptr;    ///< marks their uploads, on up_
        void* arrived[kSlots] = {};   ///< marks each one's upload, on up_
        void* read = nullptr;  ///< marks the launches of the last call that read them, on st_
    };
    static constexpr int kAheadGroups = 6, kAheadGuesses = 4;
    Ahead ahead_[kAheadGroups + 1];   ///< and last, the misses a call uploads for itself (moe())
    int ahead_turn_ = 0, ahead_slots_ = 0;
    void* up_last_ = nullptr;   ///< the `up` of the last uploads ahead put on up_
    size_t ahead_stride_ = 0;
    std::atomic<bool> map_quit_{false};
    /// Options::lock_experts without the mirror: the experts whose pages are locked (layer * n_expert + expert), first
    /// by mapper_, then by relock() between requests once mapper_ is done (locks_ready_)
    std::vector<uint8_t> locked_;
    std::atomic<bool> locks_ready_{false};
    void lock_outside(const std::vector<std::pair<int, int>>& outside);
    void relock();
    void* st_ = nullptr;   ///< the stream everything but the staging ahead runs on
    bool freeze_experts_ = false;            ///< STRATA_FREEZE_EXPERTS: the experts' split is frozen
                                             ///< for the engine's whole run (see Engine::load())
    bool freeze_experts_asked_ = false;      ///< the env was set: refreeze_experts() puts it back after the
                                             ///< serve VRAM resize lifted it (unfreeze_experts())
    int expert_cap_ = -1;                    ///< STRATA_GPU_EXPERTS: the expert cache holds this many, for the run
    void* blas_ = nullptr; ///< cuBLAS on st_
    void* blas_ws_ = nullptr;        ///< explicit cuBLAS workspace (STRATA_POLY_TRIM_STACK=1)
    size_t blas_ws_bytes_ = 0;
    bool trim_stack_ = false;        ///< STRATA_POLY_TRIM_STACK=1: stack limit + cuBLAS workspace + WDDM tax + PCIe probe + GraphLru
    bool async_return_ = false;      ///< STRATA_POLY_ASYNC_RETURN=1: async post-prefill loan return on up_
    double h2d_gbps_ = 0.0;          ///< startup H2D bandwidth probe (GB/s; 0 if unprobed)
    void* ev_ = nullptr;   ///< marks the router's copy to the host: ev_row_'s first, or a window's row's own
    void* ev_row_[8] = {}; ///< one for each token a window can have
    std::vector<void*> dev_allocs_, host_allocs_;
    std::unordered_map<void*, size_t> dev_alloc_sizes_;
    uint64_t dev_alloc_bytes_ = 0;      ///< live bytes tracked across dev_allocs_
    bool max_vram_exceeded_warned_ = false;
    std::vector<void*> graphs_;   ///< every recorded graph, to destroy
    std::map<std::vector<int>, void*> passes_;   ///< a call's layers recorded as one (run()): by its tokens and
                                                 ///< every layer's head_key()
    std::map<std::vector<int>, uint64_t> pass_used_;   ///< LRU timestamp per passes_ key (GraphLru cap)
    uint64_t pass_clock_ = 0;
    size_t pass_graph_cap_ = 0;                        ///< 0: unbounded; >0: bounded GraphLru cap on passes_
    bool graph_stats_ = false;                         ///< STRATA_POLY_GRAPH_STATS=1: log pass-graph hit/evict stats
    int64_t pass_hits_ = 0;
    int64_t pass_captures_ = 0;
    int64_t pass_evictions_ = 0;
    double pass_capture_ms_ = 0.0;
    double pass_evict_ms_ = 0.0;
    void evict_pass_graphs(size_t max_keep);
    double probe_h2d_gbps();
    std::map<std::vector<int>, void*> full_eval_passes_;     ///< STRATA_POLY_FULL_GRAPH=1: single-graph eval(1)
    std::map<std::vector<int>, void*> full_window_passes_;   ///< STRATA_POLY_FULL_GRAPH=1: single-graph window(t)
    bool full_graph_synced_ = false;                         ///< true only immediately after full_*_passes_ sync
#if defined(STRATA_GPU_METAL)
    /// True iff no in-flight command on st_ reads host/UMA input staging buffers (h_r_, h_cpu_, h_tok_ids_, h_at_,
    /// d_tok_ids_, at_, r_); used when STRATA_METAL_BATCH_OVERLAP=1 is enabled across step_windows()/keep_step().
    bool st_host_srcs_idle_ = false;
#endif
    /// step()'s layers and logits recorded as one: by its rows, each row's sequence, guess and head_key()s
    std::map<std::vector<int>, void*> step_passes_;
    /// step_replay()'s recordings: the step that last launched each one (step_no_)
    std::map<void*, uint64_t> step_used_;
    uint64_t step_no_ = 0;          ///< step()s so far
    uint64_t step_rec_retry_ = 0;   ///< after a recording the card had no memory for: none before this step
    uint64_t step_tries_ = 0;       ///< record_step()'s instantiations (STRATA_POLY_STEP_RECORD_FAIL)
    size_t step_cap_ = 0;           ///< the most step_used_ holds (STRATA_POLY_STEP_GRAPHS; 0 until the first)
    size_t step_bytes_ = 0;         ///< what cudaMemGetInfo() lost to them before the first drop (for the log)
    size_t step_made_ = 0, step_dropped_ = 0, step_unrecorded_ = 0, step_logged_ = 0;
    bool in_step_ = false;          ///< inside step(): record() keeps this step's step recordings
    bool independent_rows_ = false;  ///< Inkling step() keeps per-sequence expert scheduling
    bool independent_step_rows() const { return independent_rows_ && in_step_ && !in_step_guesses_; }
    bool map_only_ = false;   ///< cover() maps rows ahead of any write (start-up): no paged BasinKV promise
    bool in_step_guesses_ = false;  ///< inside step() with at least one active speculative guess (guesses[i] >= 0); disables --consensus-bias
    /// record()'s recordings: the call (rec_call_) that made each one.  drop_recordings() keeps that call's.
    std::map<void*, uint64_t> rec_made_;
    uint64_t rec_call_ = 0;         ///< run()s and step()s so far
    uint64_t rec_tries_ = 0;        ///< record()'s instantiations (STRATA_POLY_RECORD_FAIL, STRATA_POLY_RECORD_DROP)
    int rec_off_ = 0;               ///< calls left that record nothing: the card had no VRAM, and graph_room() none
    int rec_room_mib_ = 0;          ///< what graph_room() took from the expert cache; mind_card_vram() keeps it free
    bool rec_short_ = false;        ///< a recording found no VRAM in this call: graph_room() at the next one
    bool direct_ = false;           ///< run_direct() is running a recording's launches unrecorded
    size_t rec_dropped_ = 0, rec_unrecorded_ = 0;
    void* tail_ = nullptr;        ///< one token's launches from the last layer to the logits, recorded
    void* tail_picks_ = nullptr;  ///< the same, the most likely token in place of the logits (eval_picks())
    void* tail_picks_logits_ = nullptr;   ///< eval_picks(true): materializes logits_ alongside GPU argmax
    // A recorded launch cannot be given the position as an argument: it reads it here when it runs.  eval() writes
    // the token's place in the sequence and its rotary position before it replays the layers.
    long long* at_ = nullptr;     ///< on the card: {pos(), turn(pos())}, and the same for a window's later tokens
    long long* h_at_ = nullptr;   ///< pinned (two ping-pong halves of h_at_stride_ elements)
    size_t h_at_stride_ = 0;
    bool recording_ = false;      ///< a layer's launches are being recorded: positions are read from at_
    bool recorded_ = false;       ///< took_record()

    // geometry
    int n_embd_ = 0, n_layer_ = 0, n_vocab_ = 0;
    int n_ff_ = 0;            ///< a dense FFN's width, in the architectures that have one
    int n_expert_ = 0, n_used_ = 0, n_ff_exp_ = 0, n_ff_shexp_ = 0, n_moe_ = 0;
    int rows_ = 1;            ///< tokens the scratch is sized for
    int read_rows_ = 1;       ///< the most tokens read() takes
    // read()'s calls between two layers: r_ holds two calls' rows, and with more calls than that the others'
    // wait in host memory, copied out and in beside the card's work on the call between
    struct Call {
        int at, m, mark;      ///< its first row among the read's (co-reads' after its own), how many, the mark it ends at
        int seq;              ///< its sequence (bound_ for the read's own)
        int64_t pos;          ///< its first token's place in that sequence
        const int32_t* tok;   ///< and its tokens
        int in_pass_mark = -1; ///< optional trailing mark captured in-pass inside this call (`-1`: none)
        int in_pass_row = 0;   ///< row offset within `m` where `in_pass_mark` state is snapshotted
    };
    std::vector<Call> calls_;
    // With co-reads, calls go through a layer's routed experts together while their rows fit the scratch
    // (layer_pack()), and the calls are between two layers as a pack: calls first..first+n-1, its rows at..at+m-1
    struct Pack {
        int first, n, at, m;
    };
    std::vector<Pack> packs_;
    std::vector<int32_t> pack_tok_;   ///< the read's tokens, co-reads' after its own: a pack's for the routing
    void layer_pack(int il, const Pack& p, float* rows);
    /// Optional architecture override to batch sequence-independent projections (GR/dense) across all calls in a pack.
    /// Returns true if the pack's layer_head work (including router when L.moe && !batched(L, pk.m)) is complete.
    virtual bool layer_head_pack(Layer& L, int il, const Pack& pk, float* pack_r) {
        (void) L;
        (void) il;
        (void) pk;
        (void) pack_r;
        return false;
    }
    bool read_groups(const Mark* marks, int n_marks, const std::function<bool(int, int)>* turn, int n);
    Mapped carry_map_;           ///< read_groups()'s calls' rows: VRAM the expert cache lends a read (carry_take())
    size_t carry_cut_ = 0;       ///< what the cache gave up for it, which it takes back (carry_give())
    bool carry_lent_ = false;
    float* carry_take(size_t bytes, size_t most);
    void carry_give();
    /// VRAM the expert cache lends a read for a model's own buffer: `m` mapped to `bytes` (reserved to `most` on the
    /// first call), cut from the cache where the card has not that much free.  end_read() gives every one back
    /// (lend_give()).  False where it cannot be mapped (no VMM, split cards, a full card).
    bool lend_map(Mapped& m, size_t bytes, size_t most, const char* what);
    void lend_give();
    std::vector<Mapped*> lent_maps_;
    size_t lend_cut_ = 0;
    HostResBuffer h_res_buf_; ///< read()'s host residual rows: pinned first, pageable fallback when pinning fails
    void* rs_ = nullptr;      ///< the stream of those copies
    void* ev_in_[2] = {};     ///< marks a call's rows in each half of r_
    void* ev_out_[2] = {};    ///< marks the card done with a call in each half
    float rms_eps_ = 0;
    bool gelu_ = false;       ///< the routed experts' activation: GELU of the gate, else SiLU within the layer's limits
    /// above 0: the routed experts' activation is SiTU, beta * tanh(gate / beta) * sigmoid(gate) * lb * tanh(up / lb)
    float situ_beta_ = 0, situ_lb_ = 0;
    /// the file's ffn_gate_up_exps.scale is each expert's scale of its joined gate and up product, whatever the
    /// experts' type, and ffn_down_exps.scale of its down product (load_moe())
    bool joined_scales_ = false;
    /// the cached experts' slots launches may take the kernels that keep more lanes busy (kernels::MmvqSlots::lanes):
    /// the same bits.  Inkling 2 and Qwen4, where they were measured.
    bool lane_slots_ = false;
    /// moe_card() fuses swiglu_clamp_rows with Q8_1 quantization directly into q8_ (bitwise native_quantize_q8_1).
    bool swiglu_q8_ = false;
    std::vector<float> clamp_exp_, clamp_shexp_;   ///< a layer's SwiGLU limits: the routed experts', the shared one's
    /// a prompt batch's products go through guard_half_sums(): the model's activations can sum past a half's range
    /// in a block.  Off for the models whose sums stay in range: it cost LFM2.5 4% of a 30K prompt's read on a 5090.
    bool half_sum_guard_ = false;
    /// In a read of several calls, moe_rows() hands the card a call's row tables by a kernel that reads them from
    /// pinned memory (copy2()), not by a copy: the copies to the card go one after the other, and a call's tables
    /// (about 100 KB) waited behind the layer's experts on their way to the staging buffer.  Inkling 2's on CUDA
    /// unless STRATA_INK_KERNEL_TABLES=0, else off.
    bool kernel_tables_ = false;

    std::vector<Layer> layers_;   ///< the model's, and after them the draft block
    Dev out_norm_, output_;
    bool draft_ = false;
    bool block_layer_ = false;    ///< what guesses ahead is a block after the model's layers (layers_' last)
    bool block_guess_ = false;    ///< the model guesses a window's tokens itself, in a block (block_mask())
    bool block_pass_ = false;     ///< the call under way is that block: its tokens see each other, no state changes
    Likeliest* h_block_ = nullptr;   ///< the block's guesses and their probabilities, pinned
    int block_n_ = 0;                ///< how many it holds
    bool fuse_draft_ = false;        ///< fuse GPU accept + draft block inside the next greedy window()
    bool fused_draft_ready_ = false; ///< true when the last window() fused a draft block into h_block_
    Dev d_proj_, d_enorm_, d_hnorm_, d_head_;   ///< the draft block's input projection and norms, and its output norm
    const uint8_t* tok_embd_ = nullptr;   ///< the token table in the mapped file, tok_row_ bytes a token
    size_t tok_row_ = 0;
    uint32_t tok_type_ = 0;

    uint8_t* dense_ = nullptr;   ///< the dense weights' arena
    size_t dense_bytes_ = 0, dense_at_ = 0;
    uint8_t* exp_ = nullptr;     ///< the routed experts' arena (or first slab ptr when exp_slabs_ is active)
    size_t exp_at_ = 0;
    std::vector<ExpSlab> exp_slabs_;        ///< chunked 512 MiB Dedicated VRAM slabs for O(delta) shrink/grow
    std::vector<ExpSlab> shared_exp_slabs_; ///< opt-in zero-copy hipHostMallocMapped Shared UMA overflow slabs
    std::vector<uint8_t> direct_uploaded_expert_; ///< per (il, e): 1 iff currently cached via cache-bypassing Direct I/O
    Mapped arena_;               ///< its VRAM, when the card maps VRAM a piece at a time
    bool vmm_ = false;           ///< it does; without that every cache is as large as it can get from the start
    bool pool_on_ = false;       ///< Options::vram_pool, with VMM
    bool pool_claimed_ = false;  ///< fill_expert_cache() has claimed the pool
    bool vpool_renewed_ = false; ///< --vram-physical: the pool's unmappable handles were made again once (vmm_map())
    bool vram_physical_ = false; ///< --vram-physical: ignore the Windows DXGI budget; sizing reads NVML where it answers
    bool vram_physical_owned_ = false; ///< this Engine incremented vram_physical_owners() for process-global NVML reader
    size_t pg_ = 0;              ///< the pool's handle size
    size_t pool_cap_bytes_ = 0;  ///< max pool budget at load for recovery after external pressure
    std::vector<unsigned long long> vpool_;   ///< the pool's handles that are not mapped
    int device_ = 0;
    bool luid_valid_ = false;
    uint8_t luid_[8] = {};
    VramBudgetRateLimiter vram_limiter_;
    int64_t vram_last_mid_poll_ms_ = -1;
    DxgiReclaimTracker dxgi_reclaim_;
    uint64_t wddm_cliff_cap_ = 0;  ///< proven highest DXGI local usage before WDDM budget snap-collapse (0 = unknown)
    WddmCacheHysteresis wddm_hyst_; ///< WDDM post-shrink grow damping and stale cliff-cap recovery
    uint64_t wddm_cliff_peak_b_ = 0;  ///< pre-collapse DXGI budget when wddm_cliff_cap_ was learned (0 = unknown)
    bool wddm_small_gpu_ = false;  ///< <= 10 GiB Windows WDDM GPU (tighter batch/runtime reserve accounting)
    int wddm_prefill_kick_env_ = -1;  ///< parsed STRATA_POLY_WDDM_PREFILL_KICK_MS (-1 = auto, 0 = off, >0 = poll ms)
    size_t grain_ = 0;           ///< what the card maps VRAM in
    std::vector<Kv> kv_;         ///< the attention caches that grow with the sequence
    std::vector<Kv> kv_lazy_;    ///< kv_alloc_lazy()'s
    int64_t kv_rows_ = 0;        ///< the rows they have VRAM for
    int64_t kv_reach_ = 0;       ///< the furthest row cover() was asked for since the last trim_kv()
    // The sequences (bind()).  The bound one's are the members above and below (pos_, kv_, state_ ...); the
    // others wait in seqs_, with what alloc_caches() gave them and the launches recorded with their buffers.
    struct Buf {
        void* p = nullptr;
        size_t bytes = 0;   ///< a kv_alloc() buffer's for every `per` rows; a seq_alloc() one's, all of it
        int per = 0;        ///< 0: seq_alloc()'s
        int64_t max_rows = 0; ///< row capacity of a growing buffer (0 => opt_.max_context)
#if defined(STRATA_GPU_METAL)
        size_t capacity = 0; ///< allocated bytes, distinct from the logical context's address range
        bool kv_cow = false; ///< Q8_0 KV plane / QSA idx_pool eligible for 2-segment CoW prefix freezing
#endif
        bool draft = false; ///< draft-block buffer (il == n_layer_); cleared on undrafted batch->solo recovery
    };
    struct Seq {
        int64_t pos = 0, draft_pos = 0, kv_rows = 0, kv_reach = 0, ahead_pos = -1;
        int32_t ahead_tok = 0;
        float* state = nullptr;
        std::vector<Kv> kv;
        std::vector<Kv> kv_lazy;
        std::vector<Buf> bufs;
#if defined(STRATA_GPU_METAL)
        std::shared_ptr<PfxSlab> kv_cow_pfx;
        int64_t kv_cow_pfx_len = 0;
        int64_t kv_cow_pfx_blocks = 0;
#endif
        std::vector<Image> images;
        std::vector<std::vector<void*>> heads;   ///< Layer::heads, by layer
        std::map<std::vector<int>, void*> passes;
        std::map<std::vector<int>, uint64_t> pass_used;
        std::map<std::vector<int>, void*> full_eval_passes;
        std::map<std::vector<int>, void*> full_window_passes;
        void* tail = nullptr;
        void* tail_picks = nullptr;
        void* tail_picks_logits = nullptr;
        // A sequence's own fp16 twin of its int8 caches (Gemma 4's --kv int8), and the halves of it that have
        // VRAM behind them.  The twin is a sequence's: a batch gives every row its own sequence, and the twin is
        // where that sequence's prompt batch reads, so the twin belongs with the sequence's other members.
        Mapped twin_k, twin_v;
        size_t twin_mapped = 0;
    };
    std::vector<Seq> seqs_;      ///< the bound one's place holds nothing while it is bound
    int bound_ = 0;
    std::vector<Buf> bufs_;      ///< the bound sequence's: what kv_alloc() and seq_alloc() gave it, in that order
    size_t again_ = SIZE_MAX;    ///< while alloc_caches() points at the bound sequence's buffers again: the next one
    // The bound sequence's fp16 twin of its int8 caches (Gemma 4's --kv int8): the addresses for the whole and
    // the VRAM behind them.  A sequence's own, since a batch gives every row its own sequence.
    Mapped twin_k_, twin_v_;
    size_t twin_mapped_ = 0;
    void park_bound();
    void take_bound(int s);
    void hold(int s);   ///< bind() on this card alone
#if defined(STRATA_GPU_METAL)
    std::shared_ptr<PfxSlab> kv_cow_pfx_;
    int64_t kv_cow_pfx_len_ = 0;
    int64_t kv_cow_pfx_blocks_ = 0;
    std::unordered_map<uint64_t, std::shared_ptr<PfxSlab>> kv_cow_slabs_;
    uint64_t kv_cow_next_id_ = 1;
    size_t kv_cow_live_bytes_ = 0;
    int64_t metal_kv_cow_sfx_rows_cap() const noexcept;
    int64_t metal_all_per_rows_cap() const noexcept;
    void free_kv_cow_slab(PfxSlab& slab) noexcept;
    void detach_bound_kv_cow_pfx() noexcept;
    bool attach_bound_kv_cow_pfx(const std::shared_ptr<PfxSlab>& slab, int64_t pfx_len, int64_t pfx_blocks) noexcept;
    void handle_kv_cow_pos_change(int64_t pos);
    bool validate_kv_cow_bufs(int64_t tail_end, int64_t check_align_at) const noexcept;
    std::shared_ptr<PfxSlab> init_kv_cow_slab(int64_t at, int64_t idx_blk, int64_t backing_rows);
#endif
    size_t other_rows() const;
    size_t budget_ = 0;          ///< their VRAM and the expert cache's together, as the cache was filled
    int asked_reserve_mib_ = -1; ///< Options::vram_reserve_mib as load() got it
    int reserve_mib_ = 0;        ///< what the cache was sized to leave free
    bool ram_tight_ = false;     ///< the machine's RAM is within 5 GiB of the model's files (fill_expert_cache())
    int minds_ = 0;              ///< mind_vram()'s calls
    int full_cached_ = 0;        ///< the cache as load() filled it: its experts and their bytes
    size_t full_bytes_ = 0;
    float* scratch_ = nullptr;
    size_t scratch_at_ = 0;
    int buf_rows_ = 1;           ///< the tokens the scratch's layout is for: rows_, or fewer (use_scratch())
    float* state_ = nullptr;     ///< every recurrent layer's state; with a draft block, hn_'s first row
    size_t state_n_ = 0, rec_n_ = 0;   ///< all of it, and the recurrent layers' part
    size_t state_dev_n_ = 0, rec_dev_n_ = 0;   ///< compact device float-unit counts (alloc, copy, reset, snap_)
    // The draft block reads the model's output for the token before each of its tokens.  Row 0 is the output of
    // the last token of the sequence, and the outputs of the tokens of the call under way follow it.
    float* hn_ = nullptr;
    Likeliest* h_guess_ = nullptr;   ///< a guess and its probability, pinned
    int32_t win_tok_[16] = {};          ///< the window's tokens, for keep()
    int64_t ahead_pos_ = -1;            ///< draft() has left the block's row of this position as its token leaves it,
    int32_t ahead_tok_ = 0;             ///< which is this one
    float* snap_ = nullptr;      ///< window(): the recurrent state after tokens of it (snap_tokens()), snap_stride_ apart
    int snap_places_ = 0;        ///< how many states it holds
    float* snap_at_ = nullptr;   ///< where the call under way leaves the first of its states
    unsigned snap_bits_ = 0;     ///< the tokens of the call under way that leave their state, a bit a token
    bool windowed_ = false;      ///< the call under way is a window's
    SnapDtype snap_dtype_ = SnapDtype::kF32;   ///< active rollback snapshot format (may auto-fallback FP16 -> BF16)
    size_t snap_stride_ = 0;     ///< elements per snapshot slot (equals rec_n_ for F32, 16-aligned for FP16/BF16)
    size_t snap_alloc_bytes_ = 0;///< total unified snapshot buffer bytes allocated in alloc()
    bool partial_window_on_ = false;  ///< --partial-window took this start's window above metal_auto_window()'s
    int step_snap_slots_ = 0;    ///< max concurrent speculating sequences supported by step_snap_
    uint32_t* d_snap_ovf_ = nullptr;  ///< device pointer for FP16 snapshot overflow / non-finite flag
    uint32_t* h_snap_ovf_ = nullptr;  ///< host-visible zero-copy view of d_snap_ovf_
    uint64_t snap_ovf_fallbacks_ = 0; ///< count of FP16 -> BF16 snapshot overflow fallbacks
    bool ro_verify_ = false;     ///< the call under way is a read-only verify window (no recurrent state mutation)
    bool win_ro_verify_ = false; ///< pending window() used ro_verify_ and awaits commit_ro_verify() in keep()
    bool ro_step_verify_ = false;       ///< the call under way is a multi-sequence RO verify step_windows()
    bool ro_step_verify_tree_ = false;  ///< step_windows() is running with non-linear mini-trees
    bool step_win_ro_verify_ = false;   ///< pending step_windows() used ro_step_verify_ and awaits keep_step()
    bool step_win_ro_verify_tree_ = false; ///< pending step_windows() used mini-trees and awaits keep_step(kept, paths)
    std::vector<PolyTreeSpec> step_trees_; ///< pending mini-trees for keep_step() commit validation
    bool last_step_recorded_ = false;   ///< most recent step_windows() recorded a new graph
    double last_step_record_ms_ = 0.0;  ///< graph-recording CPU ms spent inside most recent step_windows()
    double last_record_call_ms_ = 0.0;  ///< CPU ms spent inside the latest record() / record_step() instantiation
    bool step_ro_verify_ = false;    ///< the call under way is a multi-slot RO verify step_batch()
    bool in_step_batch_df2_ = false; ///< active during step_batch() so Qwen4 records DFlash2 taps into step buffer
    std::vector<int> step_batch_seqs_, step_batch_rows_, step_batch_first_;
    std::vector<int32_t> step_batch_tok_;
    std::vector<int64_t> step_batch_pos0_;
    std::vector<uint8_t> step_batch_pad_;
    bool tree_verify_ = false;   ///< the call under way is a tree verify window (implies ro_verify_)
    bool win_tree_verify_ = false; ///< pending window() used tree_verify_ and awaits commit_ro_verify_tree() in keep()
    bool tree16_verify_ = false; ///< the call under way is a B<=16 Metal Apple10 solo tree verify window
    bool win_tree16_verify_ = false; ///< pending window() used tree16_verify_
    bool tree16_request_allowed_ = true; ///< per-request gate: false for T>0, active grammar, Leviathan, or OOM fallback
    PolyTreeSpec cur_tree_{};    ///< host copy of active B<=8 tree topology during window()
    PolyTreeSpec16 cur_tree16_{}; ///< host copy of active B<=16 tree topology during window()
    // step() with guesses: shared rollback buffer (aliased with snap_ when both are present)
    float* step_snap_ = nullptr;
    float* step_h_ = nullptr;           ///< draft_many() and keep_step(): the rows' model outputs, gathered
    int step_h_rows_ = 0;               ///< allocated rows in step_h_
    float* step_chain_h_ = nullptr;     ///< draft_many_chain(): per-hop post-block hidden states for continuing seqs
    Likeliest* h_guesses_ = nullptr;    ///< draft_many()'s guesses, pinned
    Likeliest *d_picks_ = nullptr, *h_picks_ = nullptr;   ///< step_picks()'s, on the card and pinned
    int d_picks_rows_ = 0;                                ///< allocated rows in d_picks_ / h_picks_
    bool step_picks_ = false, picks_ = false;            ///< asked for the next step(); what the last one left
    bool eval_picks_ = false;                            ///< asked for the next eval()
    bool step_picks_keep_logits_ = false, eval_picks_keep_logits_ = false, picks_has_logits_ = false;
    virtual void draft_rows_of(const Row* rows, const int32_t* tokens, int n, Likeliest* out,
                               float* out_h = nullptr);
    std::vector<int> step_seqs_, step_rows_, step_snap_idx_;   ///< the sequences of the step, row counts, and snap slots
    std::vector<int> step_first_;                              ///< row offset per sequence in step_multi()
    std::vector<int64_t> step_pos0_;                           ///< start pos per sequence in step_multi()
    bool step_multi_ro_verify_ = false;                        ///< pending step_multi() awaits keep_step_multi()
    bool step_multi_has_mtp_ = false;                          ///< pending step_multi() captured native MTP hn_ / step_tok_
    int metal_batch_mtp_k_ = 1;                                ///< STRATA_METAL_BATCH_MTP_K (1 = default legacy; 2..3 = chained)
    float metal_batch_mtp_min_prob_ = 0.35f;                   ///< STRATA_METAL_BATCH_MTP_MIN_PROB (0.0 disables pruning)
    std::vector<int32_t> step_tok_;            ///< step() tokens/guesses, step_multi() native MTP tokens, or step_windows() flat verified tokens
    std::vector<int> step_win_tok_off_;        ///< step_windows() prefix offsets into step_tok_ per sequence
    std::vector<int64_t> step_win_pos0_;       ///< step_windows() starting pos_ per sequence
    int win_ = 0;                ///< the tokens of the window that keep() has not settled yet
    int burst_n_ = 0;            ///< active AIMD burst lookup window tokens awaiting burst_keep()
    bool burst_ro_verify_ = false; ///< pending burst_window() used ro_verify_ (zero-replay burst_keep)
    std::vector<int32_t> burst_tok_;
    std::vector<uint8_t> burst_extra_;
    // A window with experts on the CPU goes through the layers whole, or in two halves one behind the other
    // (run()).  Which takes less time depends on the card, on the CPU and on how many of the experts the cache
    // has, so each way's time is kept for each window size (pick_way(), took_way()).
    struct Way {
        double ms = 0;           ///< what a window took this way, the later ones counting for more
        int n = 0;               ///< how many were timed
    };
    Way way_[2][9];              ///< [in halves][the window's tokens]
    int way_calls_[9] = {};      ///< windows of each size since the way behind had one
    int way_backoff_[9] = {};    ///< the way behind waits kWayAgain << this many windows of the size
    bool halves_ = false;        ///< the way of the window under way
    float *wlogits_ = nullptr, *h_wlogits_ = nullptr;   ///< a window's logits, token after token: VRAM and pinned
    const float* wlogits_host_ = nullptr;               ///< host-readable wlogits_ view (Metal UMA or h_wlogits_)
    const float* logits_host_ = nullptr;                ///< host-readable logits_ view (Metal UMA or h_logits_)
    int wlogits_rows_ = 0;
    mutable std::mutex fallback_logits_mu_;             ///< serializes on-demand D2H logits copy on discrete GPUs
    uint8_t* h_state_ = nullptr;   ///< pinned: save_state()'s way to its caller's memory, and read()'s checkpoints'
    void* ev_saved_ = nullptr;     ///< marks read()'s copy of a checkpoint's state into one of them
    size_t h_state_bytes_ = 0;
    std::vector<uint8_t*> h_marks_;   ///< pinned: read()'s checkpoints' states after the first (mark_buffers())
    size_t h_mark_bytes_ = 0;         ///< the size of each of them
    size_t marks_wanted_ = 0;         ///< the most checkpoints after the first that a read has had
    bool in_read_ = false;            ///< true while Engine::read() / read_groups() holds staged mark pointers
    bool in_co_read_ = false;         ///< true while Engine::read() runs multi-sequence co-reads (n_co > 0)
    int in_pass_mark_row_ = 0;        ///< > 0 while eval() captures an in-pass recurrent-state checkpoint at this row
    uint8_t* in_pass_mark_dst_ = nullptr; ///< staging/destination buffer for in-pass save_layer() + save_last()
    const Pack* active_pack_ = nullptr; ///< active Pack while Engine::layer_pack() runs (for co-read output taps)
#if defined(__linux__) && defined(STRATA_USE_HIP)
    std::vector<std::pair<const uint8_t*, size_t>> uma_uploaded_;  ///< mmap'd tensor ranges already copied to iGPU VRAM
    void drop_uma_uploaded_pages(bool include_cached_experts);
#endif
    bool slots_table_dirty_ = true;   ///< true whenever L.slot changed since last d_slots_ upload in card_moe()
    bool host_pages_dropped_ = false; ///< latch preventing repeated drop_pages() spam when kept_ is empty
    std::vector<uint8_t> host_dropped_; ///< per (layer, expert): pages dropped by gradual shrink_host_ram()
    void clear_host_dropped(int il, size_t e) {
        if (il < 0 || e >= (size_t) n_expert_ || host_dropped_.empty()) return;
        const size_t x = (size_t) il * (size_t) n_expert_ + e;
        if (x < host_dropped_.size() && host_dropped_[x]) {
            host_dropped_[x] = 0;
            host_pages_dropped_ = false;
        }
    }
    std::vector<const uint8_t*> trim_dropped_slot_; ///< per (layer, expert): L.slot pointer whose mmap pages trim() already dropped
    uint64_t trim_drop_calls_ = 0;                  ///< count of expert_bytes(..., drop_pages) calls in trim()
    void invalidate_trim_dropped(int il, int e) noexcept {
        if (il < 0 || e < 0 || e >= n_expert_ || trim_dropped_slot_.empty()) return;
        const size_t x = (size_t) il * (size_t) n_expert_ + (size_t) e;
        if (x < trim_dropped_slot_.size()) trim_dropped_slot_[x] = nullptr;
    }
    uint64_t host_min_free_bytes_ = uint64_t(2560) << 20;   ///< target free host RAM headroom for F2 shrink / mark_buffers
    HostReclaimHook host_reclaim_hook_;
    void copy_parallel(const uint8_t* from, uint8_t* to, size_t bytes) const;
    void pack_card_state(const uint8_t* raw, uint8_t* dst) const;
    void save_raw_state(uint8_t* dst);
    void state_out(const uint8_t* from, uint8_t* to);
    std::vector<uint8_t*> stage_marks(const Mark* marks, int n_marks);
    void mark_buffers();
    int cached_ = 0;

    // device scratch: a layer's input streams, one stream, the normed input, the attention's and the FFN's output
    float *r_ = nullptr, *cur_ = nullptr, *xn_ = nullptr, *ao_ = nullptr, *fo_ = nullptr;
    float* wf_ = nullptr;      ///< the largest BF16 matrix as floats: lin() multiplies a prompt batch by cuBLAS
    size_t bf16_max_ = 0;      ///< that matrix's values
    std::vector<Dev> mats_;    ///< the quantized matrices upload() put in VRAM, lin()'s (alloc() makes room for them)
    float *g_ = nullptr, *u_ = nullptr, *h_ = nullptr, *d_ = nullptr, *rl_ = nullptr,
          *logits_ = nullptr;
    void *xq_ = nullptr, *q8_ = nullptr;

    // pinned host buffers
    float *h_r_ = nullptr, *h_rl_ = nullptr, *h_x_ = nullptr, *h_cpu_ = nullptr, *h_logits_ = nullptr;
    // Expert Deferral (--defer-rank >= 0): ping-pong host buffers for deferred inputs (doorbell) and outputs (both paths)
    float *h_x_def_[2] = {}, *h_cpu_def_[2] = {};
    int defer_slot_ = 0;
    bool eval_wants_logits_ = false;   ///< eval(want_logits) context for gating decode-only deferral on n == 1
    const std::function<bool(int, int)>* eval_abort_ = nullptr;   ///< optional layer-boundary abort callback during read() chunk eval
    bool eval_aborted_ = false;                                    ///< true when the latest eval()/run() returned early on abort

    // A prompt batch's MoE (moe_rows).  A row is a token and one of the experts it routes to.
    std::unique_ptr<Mmq> mmq_;   ///< null when the card has no MMQ tile for the experts' types
    float *gu_ = nullptr, *hx_ = nullptr, *dx_ = nullptr;   ///< the rows' gate|up, hidden and down values
    float* hf_ = nullptr;   ///< the power of two a row was divided by for its half sums (guard_half_sums())
    void *mq_ = nullptr, *mq2_ = nullptr;                   ///< the rows quantized for the two products
    void* mqu_ = nullptr;   ///< the rows quantized for up's product, in a layer whose up is not gate's type
    void* mqx_ = nullptr;                                   ///< lin()'s tokens quantized for a product
    int same_x_ = 0;                                        ///< SameX scopes open
    const float* held_x_ = nullptr;                         ///< in a SameX scope: the x held_xq_ holds, its shape and type
    const void* held_xq_ = nullptr;                         ///< quantized/fp16 buffer holding held_x_ (mqx_ or pack_xq)
    int64_t held_cols_ = 0;
    int held_n_ = 0, held_type_ = -1;
#if defined(STRATA_GPU_METAL)
    uint64_t held_x_epoch_ = 0;  ///< Unique while mqx_ holds the same activation across dense INT8 projections.
    const float* a10_held_x_ = nullptr;
    const void* a10_held_xh_ = nullptr;
    int64_t a10_held_cols_ = 0;
    int a10_held_n_ = 0;
#endif
    size_t mqx_bytes_ = 0;
    int32_t *tab_ = nullptr, *h_tab_ = nullptr;   ///< a layer's row tables, in VRAM and pinned
    int32_t* iota_ = nullptr;                     ///< 0, 1, 2, ...
    int32_t *d_ex_ = nullptr, *h_ex_ = nullptr;   ///< a prompt batch's rows' experts (ExpertScales), in VRAM and pinned
    int32_t* d_ids_ = nullptr;                    ///< a batch's experts and weights when it routes on the card
    float* d_wts_ = nullptr;
    uint32_t* d_skip_cnt_ = nullptr;              ///< GPU pruning telemetry [skipped, total] (allocated only when active)
    bool route_card_prune_ = false;               ///< true only around Metal MoE card routing
    void* d_grp_ = nullptr;                       ///< GPU expert dedup table for multi-token moe_card()
    int hip_grp_ready_layer_ = -1;                ///< layer whose d_grp_ was already built by fused HIP router
    int hip_grp_ready_rows_ = 0;                  ///< row count matching hip_grp_ready_layer_
    int32_t* h_ids_ = nullptr;                    ///< pinned: the experts, back from the card
    float* h_wts_ = nullptr;                      ///< pinned: their weights, for step()'s and window()'s rows (bells())
    /// While moe() takes several rows: their picks from the card (h_ids_, h_wts_), as a token alone routes there
    const int32_t* step_ids_ = nullptr;
    void** d_slots_ = nullptr;                    ///< every layer's L.slot on the card, n_expert_ a layer (moe_card())
    std::vector<void*> h_slots_;                  ///< what d_slots_ holds
    const void* const* layer_d_slots(int il) const noexcept {
#if defined(STRATA_GPU_METAL)
        if (il >= 0 && (size_t) il < layers_.size() && layers_[(size_t) il].metal_d_slots)
            return layers_[(size_t) il].metal_d_slots;
#endif
        return d_slots_ + (size_t) il * (size_t) n_expert_;
    }
    // card_far_: with most experts cached, a few tokens route on the card even so (card_moe()), and a call's experts
    // the card lacks are copied from their mirror slots into the staging buffer by the card first (moe_card())
    bool card_far_ = false;
    void** d_far_ = nullptr;                      ///< per (layer, expert): its mirror slot where L.slot is null
    std::vector<void*> h_far_;                    ///< what d_far_ holds
    void** d_tab_ = nullptr;                      ///< a call's table: the layer's slots and its staged experts
    FarFetch* d_fetch_ = nullptr;
    int* d_nfetch_ = nullptr;
    int32_t* d_use_ = nullptr;                    ///< per (layer, expert): picks of calls routed on the card
    std::vector<int32_t> h_use_;
    bool card_routes() const { return all_cached() || card_far_; }
    // The doorbell (bells()): a token routed on the card with experts outside VRAM.  moe_card() rings h_bell_ with the
    // ones the card lacks and multiplies the others, their misses reading zero_slot_ (d_zslots_); the host's threads
    // compute the misses (bell_serve()) while the card goes on, and the card adds their sum (bell_add()) before the
    // layer's tail.  No host wait inside the token, so its layers are one recording.
    ExpertBell* h_bell_ = nullptr;                ///< pinned, the card's and the host's
    ExpertBell* h_bell2_ = nullptr;               ///< second doorbell chunk for 129..256 jobs (32 rows x 8 experts)
    uint32_t* d_bell_seq_ = nullptr;              ///< the card's rings so far, and the ring of the layer under way
    uint32_t* d_bell_seq2_ = nullptr;             ///< sequence counters for h_bell2_
    uint32_t bell_seen_ = 0;                      ///< the last ring the host answered
    uint32_t bell_seen2_ = 0;                     ///< the last ring answered on h_bell2_
    int bell_chunk_rows_ = 0;                     ///< rows handled by h_bell_ when dual-bell (h_bell2_) is active
    static constexpr int kBellMaxRows = 32;       ///< max rows routed on device-planned doorbell (32 x 8 = 256)
    static constexpr int kBellMaxJobs = 2 * kBellJobs;   ///< 256 multi-row doorbell entries (Basalt ca12ae66)
    int bell_cap_jobs_ = kBellJobs;               ///< active multi-row doorbell job cap (STRATA_POLY_BELL_CAP; default 128, opt-in up to 256)
    bool bell_cap_explicit_ = false;              ///< true when STRATA_POLY_BELL_CAP was explicitly configured
    bool bell_retain_ = true;                     ///< STRATA_POLY_BELL_RETAIN: keep GPU doorbell after KV eviction
    bool started_all_cached_ = false;             ///< true when fill_expert_cache() at load cached 100% of experts
    bool bell_evict_logged_ = false;              ///< logs once on first all_cached() -> partial-VRAM transition
    void** d_zslots_ = nullptr;                   ///< d_slots_ with zero_slot_ for every expert outside VRAM
    uint8_t* zero_slot_ = nullptr;                ///< an expert of zeros: a miss's products are 0 on the card
    void* ev_bell_ = nullptr;
    bool bell_ = false;                           ///< this call rings (run())
    bool bell_defer_ = false;                     ///< this call uses deferred doorbell slots (dslot[0..1], ack_def)
    bool bell_multi_ = false;                     ///< STRATA_POLY_BELL_MULTI=1: allow multi-row GPU doorbell
#if !defined(STRATA_GPU_METAL)
    bool bell_thread_ = false;                    ///< STRATA_POLY_BELL_THREAD=1: answer doorbell rings on bell_aside_ (#688)
#endif
    bool bell_counts_ = false;                    ///< a call since follow() last read d_use_ rang: picks to read
    bool bell_pending_ = false;                   ///< a doorbell ring is queued on st_ and awaiting bell_serve() (#419)
    virtual bool bell_on(int n) const;
    bool bell_pending() const noexcept { return bell_pending_; }
    /// Drain any pending doorbell rings on st_ before synchronizing the compute stream (#419).
    void sync_st(const char* what);
    // Where a token alone routes on the card (the doorbell), rows the host takes are routed there too (route_card(),
    // step_ids_): the host's route() need not round the gates like the card's.  The first: whether a token alone is
    // routed on the card at all; the second: whether layer L is (moe_card() would find its kernels).
    bool picks_like_alone() const;
    bool picks_like_alone(const Layer& L) const;
    std::function<void(int)> make_pool_wait(const Layer& WL, int wil, const CpuExpert* jobs);
    void run_cpu_experts_pool(const Layer& L, int il, CpuExpert* host, int n_host, int rows, const float* hx,
                              float* out);
    void bell_serve();
#if !defined(STRATA_GPU_METAL)
    void bell_serve_aside(); ///< bell_serve() with the rings answered on bell_aside_ (STRATA_POLY_BELL_THREAD=1)
#endif
    bool bell_job(uint32_t seq);
    bool bell_job_one(ExpertBell* bell, uint32_t seq, const float* hx, float* hcpu);
    void bell_job_defer(uint32_t seq);
    void bell_unwind();
    void invalidate_card_moe_graphs();
#if defined(STRATA_GPU_METAL)
    MetalBellSlot* d_metal_bell_ = nullptr;       ///< per MoE visit: shared GPU/CPU doorbell slot (dmalloc + host_view)
    MetalBellSlot* h_metal_bell_ = nullptr;       ///< gpu::host_view(d_metal_bell_)
    int32_t* d_bell_ids_ = nullptr;               ///< GPU-filtered expert picks (-1 = miss/skip)
    float* d_bell_x_[2] = {};                     ///< ping-pong GPU->CPU normed input (dmalloc + host_view)
    float* h_bell_x_[2] = {};
    float* d_bell_cpu_ = nullptr;                 ///< CPU->GPU immediate missed experts sum (dmalloc + host_view)
    float* h_bell_cpu_ = nullptr;
    float* d_bell_cpu_def_[2] = {};               ///< ping-pong CPU->GPU deferred missed experts sum (dmalloc + host_view)
    float* h_bell_cpu_def_[2] = {};
    int metal_bell_slots_ = 0;                    ///< allocated MetalBellSlot capacity
    int metal_bell_slot_ = -1;                    ///< >= 0 when metal_bell_ring_layer() already ran before moe_shared()
    int metal_bell_prev_slot_ = -1;               ///< previous MoE slot to merge deferred CPU sum from (-1 = none)
    int metal_bell_active_slots_ = 0;             ///< active doorbell slots in current submitted pass
    uint64_t metal_bell_base_ = 0;                ///< MTLSharedEvent base value of current pass
    bool metal_bell_ready_ = false;               ///< bells() + STRATA_POLY_BELL!=0 + all MoE layers supported
    bool draft_bell_pending_ = false;             ///< draft_step() encoded a 1-slot Metal doorbell pass awaiting submit + bell_serve()
    std::map<void*, std::pair<int, int>> metal_bell_chunk_slots_; ///< chunk GraphExec -> [slot_begin, slot_end)
    bool metal_bell_cache_ok() const;
    int metal_bell_chunk_size() const;
    bool metal_route_card(Layer& L, int il, int n);
    bool metal_bell_ring_layer(Layer& L, int il, int n, int slot_idx, bool defer_cur = false);
    void metal_bell_serve_range(int start_slot, int end_slot);
    static bool metal_bell_direct_enabled() noexcept;
    static bool metal_bell_card_rows_enabled() noexcept;
    /// Direct-chunked Metal Doorbell (default on unless STRATA_METAL_BELL_DIRECT=0): a call that is not recorded whole
    /// (--no-graphs, BasinKV QSA, or warmup tokens) with the doorbell and --defer-rank sends MoE layers in chunks of
    /// metal_bell_chunk_size() through the slots instead of one submit and wait a layer.  False with nothing queued
    /// where it does not apply.  head(il) and tail(il) run a layer's head and tail, last() after the last layer.
    bool metal_bell_direct(int n, const int* seqs, int n_seqs, int tokens_per_seq,
                           const std::function<void(Layer&, int)>& head,
                           const std::function<void(Layer&, int)>& tail, const std::function<void()>& last);
    bool direct_bell_pass_ = false;               ///< metal_bell_direct() is encoding: moe_router() leaves the host copy
#endif
    uint8_t* stage_ = nullptr;                    ///< experts that are not cached, on their way through VRAM
    uint8_t* h_stage_[2] = {};                    ///< pinned; filled in turn
    void* ev_stage_[2] = {};                      ///< marks the upload out of each
    void* up_ = nullptr;                          ///< the stream of the uploads that start before the routing
    void* ev_ahead_ = nullptr;                    ///< marks the last of them
    void* ev_free_ = nullptr;                     ///< marks a layer's last read of the staging buffer
    void* ev_wddm_kick_ = nullptr;                ///< polled via cudaEventQuery during Windows WDDM prefill waits
    void* ev_slot_free_[2] = {};                  ///< stage_ring: marks the last read of each half of the buffer
    void* ev_slot_ready_[2] = {};                 ///< stage_ring: marks the copy that filled each half
    size_t ring_stride_ = 0, ring_for_ = 0;       ///< stage_ring: a half's bytes, for the stage_bytes_ they were made for
    int ring_half_ = 0;                           ///< stage_ring: the experts a half holds (0: too few for it)
    unsigned ring_seq_ = 0;                       ///< stage_ring: the rounds so far, the half of the next is its parity
    bool ring_staging_ = false;                   ///< stage_ring: stage() is filling a half for the ring
    int ring_il_ = -1;                            ///< stage_ring: the layer whose experts the two halves hold, or -1: the last call
                                                  ///< copied them all ahead and nothing else, so the next call of it finds them
    std::vector<int32_t> ring_ahead_;             ///< stage_ring: those experts, in the halves' order
    unsigned ring_held_base_ = 0;                 ///< stage_ring: the half the first of them is in, by parity
    bool metal_stage_ring_ = false;               ///< Metal UMA ping-pong staging ring (defaults on with Metal optimization)
#if defined(STRATA_GPU_METAL)
    // Metal async double-buffered stage_ worker state (uses stagers_, never workers_).
    std::mutex mstage_mu_;
    std::condition_variable mstage_cv_;
    std::thread mstage_thread_;
    bool mstage_started_ = false;
    bool mstage_quit_ = false;
    std::deque<MetalStageJob> mstage_q_;
    int mstage_slot_pending_[2] = {0, 0};
    std::exception_ptr mstage_err_;
    MetalStageHalf mstage_half_[2];               ///< main thread only: experts resident/in-flight in each half
    bool mstage_ev_recorded_[2] = {false, false}; ///< main thread only: ev_slot_free_[slot] pending GPU completion
    bool mstage_need_ev_free_ = false;            ///< main thread only: non-ring moe_rows() used stage_ since last sync
    int read_next_moe_il_ = -1;                   ///< main thread only: next MoE layer for cross-layer pre-staging on last pack
    std::vector<StageCopyItem> mstage_order_;     ///< mstage_thread_ only: scratch sort order for metal_stage_copy()
    bool metal_dq_cache_used_ = false;
    bool layer_major_read_ = false;               ///< residuals must be written before the next pack reuses scratch
    bool agg_layer_head_ = false;                 ///< Phase A routes even a short tail into the window's tables
    int metal_moe_dq_min_rows_ = 0;               ///< opt-in STRATA_METAL_MOE_DQ_MIN_ROWS (>= 0, default 0 = off)
    bool metal_moe_dq_explicit_ = false;          ///< true when STRATA_METAL_MOE_DQ_MIN_ROWS was explicitly set in env
    metal_detail::OnlineTwoWayBandit moe_dq_bandit_;   ///< in-situ EMA bandit for MOE_DQ vs poly_mm on >=16c all-cached
#if defined(STRATA_HAS_METAL_SME)
    metal_detail::OnlineTwoWayBandit sme_share_bandit_; ///< in-situ EMA bandit for SME_SHARE (0.0 vs 0.30) under SME_LONG
#endif
    int metal_moe_agg_window_ = kMaxAggWindow;    ///< opt-in STRATA_METAL_MOE_AGG_WINDOW (default 8192; auto or 4096..32768 step 1024)
    bool metal_moe_agg_window_explicit_ = false;  ///< true when STRATA_METAL_MOE_AGG_WINDOW was explicitly set in env
    size_t metal_stage_fit_cap_ = 0;              ///< balanced Metal arena/4 cap computed in fill_expert_cache() for --stage-fit
    // Whole-layer token-aggregated streaming MoE buffers (--moe-agg / STRATA_METAL_MOE_AGG=1), lazily allocated.
    void* ev_agg_mid_ = nullptr;                  ///< midpoint event in Phase A to overlap CPU routing with GPU Phase A
    int agg_rows_ = 0;
    size_t agg_tab_bytes_ = 0;
    int agg_tail_floats_ = 0;
    uint8_t* agg_h_xq_ = nullptr;
    uint8_t* agg_d_xq_ = nullptr;
    float* agg_fo_ = nullptr;
    float* agg_tail_ = nullptr;
    float* agg_h_rl_ = nullptr;
    float* agg_d_rl_ = nullptr;
    uint8_t* agg_h_tab_ = nullptr;
    uint8_t* agg_d_tab_ = nullptr;
    int agg_cpu_rows_ = 0;
    float* agg_h_cpu_ = nullptr;
    float* agg_d_cpu_ = nullptr;
    void* agg_work_ = nullptr;                    ///< headroom-gated wider scratch slab on >=32 GiB all-cached Macs
    size_t agg_work_bytes_ = 0;
    int agg_rr_cap_ = 0;
    bool agg_work_tried_ = false;
    float* agg_gu_ = nullptr;
    float* agg_hx_ = nullptr;
    float* agg_dx_ = nullptr;
    void* agg_mq_ = nullptr;
    void* agg_mq2_ = nullptr;
    int32_t* agg_iota_ = nullptr;
    std::vector<int32_t> agg_ids_;
    std::vector<float> agg_wts_;
    std::vector<uint32_t> agg_tok_mark_;
    std::vector<int32_t> agg_tok_pos_;
    uint32_t agg_tok_epoch_ = 0;
    std::vector<int32_t> agg_row_tok_;
    std::vector<float> agg_row_w_;
    std::vector<int32_t> agg_exp_off_;
    std::vector<int32_t> agg_exp_cnt_;
    std::vector<int32_t> agg_csr_tok_;
    std::vector<int32_t> agg_csr_cnt_;
    std::vector<int32_t> agg_csr_cur_;
    std::vector<int32_t> agg_sub_ex_;
    std::vector<int32_t> agg_sub_off_;
    std::vector<int32_t> agg_sub_len_;
    std::vector<int64_t> agg_sub_at_;
#endif
    int ring_next_il_ = -1;                       ///< stage_ring: the next layer whose experts are on their way into a
                                                  ///< half (Options::stage_next), or -1
    std::vector<int32_t> ring_next_ahead_;        ///< stage_ring: those experts, in their order
    unsigned ring_next_base_ = 0;                 ///< stage_ring: the half their first round goes to, by parity
    int ring_next_rounds_ = 0;                    ///< stage_ring: their rounds (1 or 2)
    bool ring_last_call_ = false;                 ///< stage_ring: this call is the layer's last in the read
    size_t stage_wide1_ = 0;                      ///< stage_ring: a read's width for one layer (STRATA_POLY_STAGE_NEXT's fallback)
    bool stage_two_ = false;                      ///< stage_ring: the read widened the buffer to two layers (widen_stage())
    bool ring_next_read_ = false;                 ///< stage_ring: a read whose layers may copy the next one's experts
    // --stage-next without the ring (next_copy()): a layer's last call of a read copies the next layer's experts that go
    // ahead (plan_ahead()) into the staging buffer on the upload stream, and the next layer's first call finds them there.
    // Without a pinned copy of the experts (HIP, Windows) a thread gathers them meanwhile into a pinned buffer of two.
    friend struct StageNextTestAccess;
    friend struct InklingBellTestAccess;
    friend struct ColdLutTestAccess;
    friend struct MetalElasticReserveTestAccess;
    friend struct SaveExtraOnlyTestAccess;
    friend struct BatchMtpChainTestAccess;
    friend struct MultiSeqBindTestAccess;
    bool next_read_ = false;                      ///< a read whose layers' last calls may copy the next one's experts
    uint8_t* next_pin_[2] = {nullptr, nullptr};   ///< the gathered experts, as the staging buffer lays them out
    size_t next_pin_bytes_ = 0;
    void* next_ev_[2] = {nullptr, nullptr};       ///< the card's copy out of a buffer is done
    int next_il_[2] = {-1, -1};                   ///< the layer a buffer is gathered for, or -1
    std::vector<int32_t> next_ex_[2];             ///< its experts, in plan_ahead()'s order
    std::thread next_th_[2];                      ///< the gathers
    bool next_ok_[2] = {false, false};            ///< true when next_th_[b] completed without CUDA/host error
    int next_up_il_ = -1;                         ///< the layer whose experts the upload stream copies into the buffer
    void next_gather(int b, int il);
    void next_join(int b) noexcept { if (next_th_[b].joinable()) next_th_[b].join(); }
    void drop_next_gather() noexcept;
    void free_next_pin() noexcept;
    void next_copy(int il, int j);
    void* ev_hr_ = nullptr;                       ///< marks the card's last read of h_r_/h_at_/h_tok_ids_ slot 0 by run()/draft_input()/draft_rows_of()
    void* ev_hr_alt_ = nullptr;                   ///< marks the card's last read of h_r_ slot 1 by ping-pong draft_rows_of()
    // Adaptive hit-rate-gated batch speculation state (--batch-mtp auto, updated strictly during decode step()/keep_step()).
    double hit_ema_ = 1.0;          ///< decode-only VRAM expert hit rate EMA
    double accept_ema_ = 0.5;       ///< speculative acceptance rate EMA
    double cpu_ratio_ema_ = 0.0;    ///< decode CPU expert wall time / step wall time EMA
    bool auto_draft_on_ = true;     ///< current hysteresis gate state for partial-cache --batch-mtp auto
    int gate_hold_ = 0;             ///< hysteresis cooldown steps remaining before next state flip
    int gate_off_steps_ = 0;        ///< consecutive skipped steps while off (triggers periodic 1-step re-probe)
    int gate_samples_ = 0;          ///< decode step() samples recorded into hit_ema_/cpu_ratio_ema_
    int gate_accept_samples_ = 0;   ///< keep_step() samples with offered > 0 recorded into accept_ema_
    uint64_t gate_skip_steps_ = 0;  ///< diagnostic counter: draft_many() calls cleanly skipped by gate
    uint64_t gate_draft_steps_ = 0; ///< diagnostic counter: draft_many() calls that ran drafting
    int hr_slot_ = 0;                             ///< next ping-pong slot (0 or 1) for draft_rows_of()
    int staged_il_ = -1;                          ///< the layer whose experts the buffer holds for its next call, or -1
    std::vector<int32_t> staged_;                 ///< those experts, in the buffer's order: one round of the layer's
    double ahead_ms_ = 0, route_ms_ = 0;          ///< what that layer's copy ahead took, and the card to its routing
    bool shared_ahead_ = false;                   ///< read() runs several calls: each copies ahead, whatever its size
    size_t stage_bytes_ = 0, chunk_bytes_ = 0;
    Mapped stage_map_;                            ///< stage_'s VRAM when it can grow for a read (stage_read_mib)
    size_t stage_narrow_ = 0, stage_wide_ = 0;    ///< stage_bytes_ outside a read and inside one
    bool stage_lent_ = false;                     ///< the expert cache has lent the buffer VRAM (widen_stage())
    bool stage_trims_ = false;                    ///< stage_map_ in pieces that trim_stage() cuts after the fill
    size_t stage_full_ = 0;                       ///< its size before the cut, mapped again for resize_cache()
    size_t stage_cut_ = 0;                        ///< what the cache gave up for it, which it takes back
    int stage_turn_ = 0;
    std::vector<int32_t> ids_, count_, first_, group_, round_, round_row_;
    std::vector<int> staged_tiles_;   ///< STRATA_POLY_STAGED_TILES: the rows that end a size class of staged experts
    std::vector<float> route_tmp_;   ///< route()'s scratch, a share for each host thread
    std::vector<float> bias_rl_;     ///< one token's scores or pick bias with Options::cache_bias (route_cached())
    int prefill_request_tokens_ = 0; ///< request-level unread prompt tokens for opt-in prefill_cache_bias
    bool prefill_more_packs_ = false; ///< true in single-seq Engine::read() on intermediate packs before the final pack
    std::vector<uint8_t> prefill_slot_mask_; ///< last uploaded L.slot residency mask for prefill_cache_bias
    std::vector<float> prefill_bias_tmp_;    ///< per-worker scratch for route_prefill_cached()
    struct Run {
        int c, j, m, most;   ///< the rows' class, its first cached expert and how many, the most rows one has
    };
    std::vector<Run> runs_;        ///< a layer's launches over cached experts whose slots lie one behind the other
    // A model's engine may have a prompt batch's cached experts multiplied in a launch for each class of rows, the
    // slots found by their offsets (Mmq::mul_at()), in place of a launch for each run of slots that lie one behind
    // the other and each class (Inkling 2 on Turing by default, not with --no-prompt-int8; STRATA_POLY_EXPERT_TILES=0
    // turns it off).  The int8 products only, whose rows do not depend on the launch: the same numbers in fewer
    // launches.
    bool expert_tiles_ = false;
    bool metal_mul_at_ = false;   ///< collapse non-contiguous cached slots into one launch per class
#if defined(STRATA_GPU_METAL)
    bool metal_zero_copy_res_ = false;
    size_t q8_bytes_ = 0;
    bool metal_step_moe_card() const;
    void pool_drain();
#endif
    int64_t *d_slot_at_ = nullptr, *h_slot_at_ = nullptr;   ///< the cached experts' offsets, VRAM and pinned
    uint32_t *d_f16_tiles_ = nullptr, *h_f16_tiles_ = nullptr;   ///< HIP F16 WMMA MoE tile descriptors (g | (tb << 16))
    int f16_tiles_cap_ = 0;
    int hip_xn_f16_rows_ = 0;            ///< >0 iff mqx_[0..rows*hip_xn_f16_stride_) holds valid F16 copy of xn_
    int hip_xn_f16_stride_ = 0;          ///< F16 row stride (halves) of cached xn_ in mqx_ (e.g. 2080 or n_embd_)
    std::vector<int32_t> chan_;    ///< a layer's cached experts in the order of their slots
    std::vector<uint8_t> sent_;
    // A call that copies only the experts it routes to leaves some of those outside VRAM to the CPU (moe_rows()).
    std::vector<uint8_t> on_cpu_;  ///< per expert of the layer: the CPU's
    std::vector<int32_t> spare_;   ///< the layer's routed experts outside VRAM, the fewest tokens' first
    std::vector<CpuExpert> host_;  ///< their uses, by token
    double share_[5] = {0.25, 0.25, 0.25, 0.25, 0.25};   ///< the CPU's share of spare_, by the call's tokens:
                                                         ///< under 64, from 64, 128, 256 and 512
    std::unique_ptr<Workers> stagers_;   ///< fill the staging buffers meanwhile

    // The cache follows what is written (follow()).  It is filled for the average answer; while one is written,
    // the experts it keeps routing to and the cache lacks are copied over the cached ones it uses least, by a
    // thread and a stream of their own.
    struct Swap;
    struct Pick {
        int il = -1, e = 0;
        float recent = 0;
        int64_t prior = 0;
    };
    std::unique_ptr<Swap[]> swap_;   ///< the experts on their way, opt_.expert_swaps at most
    int n_swap_ = 0, n_trade_ = 0;
    size_t slot_max_ = 0;            ///< the largest expert of the cache
    void* swap_st_ = nullptr;        ///< the stream of their uploads
    void* side_st_ = nullptr;        ///< non-blocking auxiliary compute stream (Shared Expert / GDN overlap)
    void* ev_side_fork_ = nullptr;   ///< st_ -> side_st_ dependency event
    void* ev_side_done_ = nullptr;   ///< side_st_ -> st_ join event
    bool hip_sh_side_pending_ = false;  ///< SharedExpert running concurrently on side_st_ during decode moe_card
    std::atomic<int64_t> swap_htod_bytes_{0};
    std::atomic<int64_t> swap_htod_count_{0};
    // A fixed, packed host subset. Entries are immutable until the follower has joined.
    std::vector<const uint8_t*> warm_pin_;
    size_t warm_pin_bytes_ = 0;
    std::atomic<int64_t> warm_pin_swaps_{0};
    int warm_half_ = 0, warm_trades_ = 0;   ///< zero keeps the model defaults
    void init_warm_swaps();
    friend struct WarmPinTestAccess;
    std::thread follower_;
    static constexpr int kSwapPins = 2;
    uint8_t* swap_pin_[kSwapPins] = {};   ///< the follower's pinned buffers (follow_loop())
    void* swap_pin_ev_[kSwapPins] = {};   ///< each one's last upload
    struct Refill {
        int il, e;
        uint8_t* slot;
    };
    std::vector<Refill> refill_;   ///< empty slots of the cache the follower is to fill (grow_cache(later))
    // STRATA_POLY_ASYNC_RETURN=1: post-prefill loan return in usage-sorted batches on up_ with blocking-sync events.
    static constexpr size_t kLoanReturnBatch = 64;
    struct LoanEntry {
        int il = 0;
        int e = 0;
        uint8_t* slot = nullptr;
        const uint8_t* mirror = nullptr;
    };
    struct AsyncLoanReturn {
        std::vector<LoanEntry> entries;
        std::vector<void*> events;        ///< cudaEvent_t (DisableTiming | BlockingSync), one per batch
        std::atomic<size_t> recorded{0};  ///< batches whose copy & event record are queued on up_
        std::atomic<bool> done{false};    ///< worker thread finished submitting all batches (or failed)
        size_t landed = 0;
        size_t published = 0;
        std::string copy_error;
        std::thread worker;
        bool active() const { return !entries.empty(); }
    } loan_ret_;
    uint8_t* loan_pin_[2] = {nullptr, nullptr};
    size_t loan_pin_bytes_ = 0;
    void* loan_pin_ev_[2] = {nullptr, nullptr};
    void begin_async_loan_return(std::vector<LoanEntry> entries);
    void copy_loan_batches();
    void finish_async_loan_return(bool wait);
    /// with Options::ram_experts_mib: the CPU's experts read through the mapping, whose pages stay in the working set
    /// (ram_keep()). On Windows a soft budget lets the mapped pages outside this set go first.
    std::vector<uint8_t> kept_;
    size_t outside_bytes_ = 0;   ///< the routed experts the card does not have, after load()
    const Engine* split_root_ = nullptr;   ///< stage 0 root for cross-stage host RAM accounting in --layer-split
    bool soft_mmap_ = false;   ///< Windows budget for mapped hot experts. The cold tail can leave the working set.
    bool win_cold_pass_warmed_ = false;   ///< true after a full Windows prefill pass warmed all cold layers into Standby
    bool mapped_expert(int il, size_t e) const;
    bool stage_expert_uncached(int il, size_t e) const noexcept;
    void trim_mapped_experts(bool hot, uint64_t target_free);
    void trim_soft_budget(uint64_t target_free);
    bool bounded_pinned_ = false;   ///< --lock-experts combined with --ram-experts-mib >= 0
    std::vector<std::pair<void*, uint64_t>> pinned_host_ranges_;   ///< host buffers locked via lock_resident_ranges()
    void rekeep();
    struct FileView {
        const uint8_t* base;
        size_t bytes;
        std::string path;
    };
    std::vector<FileView> views_;   ///< the mapped files, for read_file()
    // With Options::ram_experts_mib, the experts outside kept_ that an answer gives the CPU: read from the files into
    // slots of this memory (gate | up | down, as a card's slot).  Through the mapping they stayed in the working set
    // until trim(), and a long answer brought nearly all back.  kept_ and the slots fill the budget from the load
    // on, so the working set stays where the load left it.
    std::unique_ptr<uint8_t[]> pool_;
    uint8_t* pool_base_ = nullptr;        ///< 4 KiB-aligned base inside pool_ for direct-landed reads
    bool win_direct_mirror_ = false;      ///< true when cache-less Windows direct pinned mirror is active
    bool auto_profile_loaded_ = false;    ///< true when built-in qwen4exp-40x256.prof was auto-loaded
    bool post_cache_budget_ = true;       ///< STRATA_POLY_POST_CACHE_BUDGET (default ON)
    size_t extra_vram_bytes_ = 0;         ///< STRATA_POLY_EXTRA_VRAM_MIB integration hook
    size_t pre_alloc_dmtp_bytes_ = 0;     ///< VRAM already allocated for DMTP before fill_expert_cache()
    size_t pre_alloc_screen_bytes_ = 0;   ///< VRAM already allocated for DraftHeadScreen before fill_expert_cache()
    bool async_swap_ = true;              ///< STRATA_POLY_ASYNC_SWAP (default ON: single-scan + overlapped ranker)
    struct SwapPair {
        int in_il = -1, in_e = 0, out_il = -1, out_e = 0;
        float gain = 0.f;
    };
    struct AsyncRank;
    std::unique_ptr<AsyncRank> async_rank_;
    int64_t async_rank_hits_ = 0;
    int64_t async_rank_misses_ = 0;
    int async_rank_last_written_ = 0;     ///< last decode step/window/eval written count for async ranker prediction
    void start_async_ranker();
    void stop_async_ranker();
    void kick_async_rank(int predicted_written);
    bool take_async_rank(int written, int n_free, std::vector<SwapPair>& out);
    bool draft_has_moe() const noexcept;
    bool needs_fold_use() const noexcept;
    bool queue_fold_use();
    void finish_fold_use(bool queued);
    void rank_swaps_fast(const std::vector<float>& recent, const std::vector<uint8_t>& resident,
                         const std::vector<uint8_t>& coming, int n_free, std::vector<SwapPair>& out);
    bool should_win_direct_mirror() const;
    // The slots come in a size for each size of expert, side by side, each size with its share of the budget and a
    // clock of its own.  Every slot the size of the largest one, Qwen3.6's 6 GiB held 3263 of its experts where
    // their own sizes held 4625: one of its 41 layers has experts of 1.88 MiB, 37 of 1.30.
    struct PoolSize {
        size_t bytes;   ///< a slot's, in whole cache lines
        size_t at;      ///< where the first one starts in pool_
        size_t first;   ///< its number
        size_t n;
        size_t hand;    ///< pool_victim()'s, within these
        size_t nprot;   ///< of these, held (pool_prot_)
        size_t prot_max;
    };
    std::vector<PoolSize> pool_sizes_;
    std::vector<uint8_t> pool_size_of_;   ///< per layer: its experts' place in pool_sizes_
    bool ram_experts_all_asked_ = false;  ///< --ram-experts-mib -1 given, not settled by the automatic pool
    size_t pool_bytes_ = 0;               ///< of Options::ram_experts_mib, what the GGUF slots take
    bool pool_uncached_ = false;          ///< cgroup limit or opt-in --pool-uncached: read_file() bypasses OS file cache
    bool stage_uncached_ = false;         ///< cyclic-scan uncached cold-expert prefill staging (F_NOCACHE / O_DIRECT)
    int stage_uncached_env_ = -1;         ///< STRATA_POLY_STAGE_UNCACHED (-1=auto, 0=off, 1=on)
    bool cold_expert_prefetch_ = false;   ///< resolved opt_.cold_expert_prefetch or STRATA_POLY_COLD_EXPERT_PREFETCH
    uint8_t* pool_at(size_t v) const;
    size_t pool_slot_of(int il, const uint8_t* p) const;
    std::vector<uint8_t> pool_pin_;     ///< per slot: an upload to the card copies it (follow_loop())
    const uint8_t* pool_has(int il, int e) const;
    std::vector<int32_t> pool_of_;      ///< per (layer, expert): its slot, or -1
    std::vector<int64_t> pool_who_;     ///< per slot: layer * n_expert + expert, or -1
    std::vector<uint64_t> pool_tick_;   ///< per slot: the call that used it last
    std::vector<uint8_t> pool_ref_;     ///< per slot: used since pool_victim()'s hand came by
    // An expert read into a slot (missed, or read ahead) is on trial until a later call uses it, which holds it
    // (pool_prot_).  The clock takes the trial slots it comes to, and passes the held ones that were used since
    // it last came by; one that was not goes back on trial while more than prot_max of its size are held.  With every
    // slot alike, the reads ahead that went unused (a third of them) pushed out experts later tokens used.  One clock
    // whose reads ahead come in unmarked missed half as often with all the budget in slots, but the file cache kept a
    // second copy of what the slots held and pushed out what they did not: the laptop read 7.5 GiB from its disk in
    // an answer's 35 seconds, where kept_'s pages through the mapping are the file cache's own.
    std::vector<uint8_t> pool_prot_;
    size_t pool_victim(int il);
    uint64_t pool_now_ = 0;
    struct PoolRead {
        size_t e;
        int32_t s;
        bool ok;
    };
    std::vector<PoolRead> pool_reads_;   ///< pool_take()'s experts to read into their slots now
    void pool_take(const Layer& L, int il, CpuExpert* host, int n);
    void pool_read(const Layer& L, PoolRead& r);
    void pool_fill();
    int first_moe_layer() const;
    // The prompt's own uses of each expert since trim() (moe_rows()), and its rows: after a long one, the answer's
    // first call has the slots take the experts it used most (pool_reseed()).
    std::vector<float> prompt_use_;
    int64_t prompt_rows_ = 0;
    bool rekeep_backed_off_ = false;
    const char* rekeep_backoff_reason_ = nullptr;
    uint64_t pool_reseed_skips_ = 0;
    size_t last_pool_reseed_fills_ = 0;
    size_t last_pool_reseed_bytes_ = 0;
    void pool_reseed();
    // Read ahead: moe_router() also scores the next MoE layer's router on this layer's input (on the card, copied to
    // h_ahead_ before ev_, a part of a window apiece, as ev_row_; a head recorded as a graph copies it too), and
    // moe() hands that layer's likeliest experts that the CPU would read from the files to pool_threads_ before
    // this layer's are computed.
    // A slot being read is pool_state_ 1 (2: the read failed); its layer's call waits for it.
    int prefetch_k_ = 0;   ///< the next MoE layer's guessed top k
    float* ahead_dev_ = nullptr;
    float* h_ahead_ = nullptr;
    std::unique_ptr<std::atomic<uint8_t>[]> pool_state_;
    struct PoolJob {   ///< a piece of an expert's read into its slot, or with s = kTouch / kDrop pages of the mapping
        uint8_t* dst;
        const uint8_t* src;
        size_t n;
        int32_t s;
    };
    static constexpr int32_t kTouch = -1, kDrop = -2;
    std::deque<PoolJob> pool_jobs_;
    /// kTouch / kDrop jobs, taken when pool_jobs_ is empty: in the first answer after the load the cache traded
    /// 2,700 experts, and their page work ahead of the reads held the reads a call waited for up
    std::deque<PoolJob> pool_pages_;
    std::unique_ptr<std::atomic<int>[]> pool_pending_;      ///< per slot: its pieces not read yet
    std::unique_ptr<std::atomic<uint8_t>[]> pool_failed_;   ///< per slot: a piece of it failed
    void pool_enqueue_locked(const Layer& L, size_t e, int32_t s, bool first);
    void pool_queue(const Layer& L, size_t e, int32_t s);
    void pool_queue_reads(const Layer& L);
    std::mutex pool_m_;
    std::atomic<int> pool_n_{0};   ///< the jobs in pool_jobs_ and pool_pages_, which pool_loop() spins on
    std::condition_variable pool_cv_;
    bool pool_quit_ = false;
    std::vector<std::thread> pool_threads_;
    void pool_ahead(int j, int n, size_t part, int k);
    void pool_loop();
    void pool_run(const PoolJob& job);
    bool pool_help();
    void plan_pool_sizes(size_t want, const std::vector<size_t>& outside_bytes_cls,
                         const std::vector<size_t>& outside_cnt_cls, size_t& slots_out, size_t& bytes_out);
    static int adaptive_swap_trade_cap(int base_cap, std::optional<uint64_t> avail_bytes,
                                       uint64_t min_free_bytes, int in_flight) noexcept;
    float effective_draft_cache_boost() const noexcept;
    std::optional<uint64_t> swap_avail_cached_;
    std::chrono::steady_clock::time_point swap_avail_at_{};
    bool swap_avail_valid_ = false;
    std::mutex swap_m_;
    std::condition_variable swap_cv_;
    bool swap_quit_ = false;
    std::string swap_error_;         ///< why the thread stopped; follow() throws it
    std::vector<float> recent_;      ///< per (layer, expert): its uses by written tokens, halved every swap_half()
    std::vector<uint8_t> coming_;    ///< per (layer, expert): on its way into the cache
    std::vector<Pick> in_, out_;     ///< per trade number: the experts to bring in, and the ones to give up
    std::vector<size_t> trade_at_;   ///< per trade number: how many of its pairs follow() has taken

    int64_t pos_ = 0;
    bool kv_staged_ = false, kv_demoted_ = false;   ///< --kv-block-stage-above
    bool kv_promoting_ = false;                     ///< promote_kv() is mapping the cache whole: cover() must not cut it again
    int kv_stage_resident_ = 0, kv_stage_cache_ = 0;   ///< what --kv-resident and --kv-block-cache asked, kept while the cache is whole
    int kv_stage_init_resident_ = 0, kv_stage_init_cache_ = 0;   ///< original staged layout before tight-VRAM fallback
    int64_t draft_pos_ = 0;              ///< rows written into the draft block's caches (< pos_ after undrafted step())
    const int32_t* tok_ = nullptr;       ///< the tokens of the call under way, a row each as h_rl_ has them (route())
    std::vector<Image> images_;          ///< the sequence's pictures, by row
    uint64_t images_set_ = 0;            ///< counts images(): what was derived from an earlier list is stale
    std::vector<int64_t> use_, prior_;   ///< routed count per (layer, expert): this run, and the profile's
    Stats stats_;
    bool stream_stage_ = false;         ///< opt-in streaming CPU stores into the existing expert upload buffers

    // T-MAC bit-plane LUT store for RAM-resident cold experts (--cold-lut / --cold-q2-lut).
    struct ColdLutEntry {
        const uint8_t* gate = nullptr;
        const uint8_t* up = nullptr;
        const uint8_t* down = nullptr;
        strata::quant::TmacFormat gu_fmt{};
        strata::quant::TmacFormat u_fmt{};
        strata::quant::TmacFormat d_fmt{};
    };
    std::unique_ptr<uint8_t[]> cold_lut_buf_;
    std::string cold_lut_split_draft_; // on earlier cards, the last card's draft GGUF for the shared cache
    std::unique_ptr<ColdLutMapping> cold_lut_mapped_;
    std::vector<ColdLutLayer> cold_lut_layers_;
    std::vector<uint8_t> cold_lut_preferred_, cold_lut_touched_, cold_lut_locked_;
    size_t cold_lut_reserved_ = 0; // share of ram_experts_mib already assigned to LUT weights
    std::vector<ColdLutEntry> cold_lut_entries_;
    int cold_lut_count_ = 0;
    size_t cold_lut_bytes_ = 0;
    size_t cold_lut_orig_bytes_ = 0;
    double cold_lut_repack_s_ = 0.0;
    void pin_cold_buffers();
    void build_cold_lut(size_t budget_bytes = SIZE_MAX, const std::vector<std::pair<int, int>>* only_experts = nullptr);
    bool has_cold_lut(int il, int e) const;
    bool attach_cold_lut(int il, int e, CpuExpert& ce);

    // Opt-in row-scaled FP8 E4M3 Hyper-Connection rows (--hc-fp8 / STRATA_POLY_HC_FP8=1, CUDA SM89+).
    bool hc_fp8_on_ = false;
    int hc_fp8_count_ = 0;
    size_t hc_fp8_orig_bytes_ = 0;
    size_t hc_fp8_packed_bytes_ = 0;

    // Opt-in Blackwell sm_120a MXFP8 routed experts (STRATA_POLY_MXFP8_EXPERTS=1, Q8_0 cached experts only).
    bool mxfp8_experts_on_ = false;
    int32_t* mxfp8_blk_off_ = nullptr;
    unsigned long long* mxfp8_blobs_ = nullptr;
    unsigned long long* h_mxfp8_blobs_ = nullptr;
    void* mxfp8_dec_x_ = nullptr;
    void* mxfp8_dec_h_ = nullptr;

    // Layer-split elastic KV, split adaptive swaps, and bounded pinned MTP row bounce (STRATA_POLY_SPLIT_ELASTIC=1).
    bool split_elastic_ = true;
    size_t stage_pool_bytes_ = 0;
    float* h_mtp_bounce_ = nullptr;
    int h_mtp_bounce_rows_ = 0;
    int mtp_bounce_last_rows_ = 0;
    int64_t mtp_bounce_total_rows_ = 0;
    bool has_draft_stage() const;
    bool swaps_in_flight() const;
    float* pass_rows_for(int n, bool mtp_window);
    void cover_all(int64_t end);
    void fold_stage_use_and_rank(int written);
    StageKvCeiling kv_ceiling_card(int stage_idx, int64_t cap_tokens = -1) const;
    const Engine* stage_at(int stage) const;
    bool in_kv_reclaim_hook() const noexcept { return in_kv_reclaim_hook_; }

private:
    struct KvReclaimScope;
    struct ActiveProtectScope;
    Engine* root_ = this;
    KvReclaimHook kv_reclaim_hook_;
    PagedKvReclaimHook paged_kv_reclaim_hook_;
    bool in_kv_reclaim_hook_ = false;
    size_t stage_kv_reclaimed_bytes_ = 0;
    std::vector<int> active_protect_seqs_;
    Engine& pipeline_root() noexcept { return root_ ? *root_ : *this; }
    const Engine& pipeline_root() const noexcept { return root_ ? *root_ : *this; }
    bool has_kv_reclaim_hook() const noexcept { return (bool) pipeline_root().kv_reclaim_hook_; }
    size_t invoke_kv_reclaim_hook(size_t need_bytes, int protect_seq);
    void reserve_cold_all_with_reclaim(const int* seqs, const int* tokens, int n, int protect_seq);
    void recompute_outside_bytes() noexcept;
    void refresh_stage_uncached(size_t ram_avail = 0, size_t ram_headroom = 0);
    void activate_cold_pool(size_t slots, size_t alloc_bytes,
                            const std::vector<PoolClassPlan>* commit_classes = nullptr);
    bool init_unbounded_cold_pool(bool lazy);
#if defined(STRATA_GPU_METAL)
    void clear_metal_slots_indirect(bool no_throw = false);
    void upload_metal_layer_d_slots(bool include_draft);
    void register_metal_layer_d_slots(bool include_draft);
#endif
};

extern template void verify_poly_options_abi<sizeof(Options), kPolyEngineAbiRev>(const PolyOptionsAbiLayout&,
                                                                                 const char*);
extern template void verify_poly_engine_abi<sizeof(Options), sizeof(Layer), sizeof(Stats), sizeof(Engine),
                                            kPolyEngineAbiRev>(const Engine*, const PolyEngineAbiLayout&, const char*);

inline void Engine::check_tu_abi(const char* tu_name) const {
    const char* const base = reinterpret_cast<const char*>(this);
    const PolyEngineAbiLayout layout{
        poly_options_abi_layout(opt_),
        sizeof(Layer),
        sizeof(Stats),
        sizeof(Engine),
        static_cast<size_t>(reinterpret_cast<const char*>(&opt_) - base),
        static_cast<size_t>(reinterpret_cast<const char*>(&dg_) - base),
        static_cast<size_t>(reinterpret_cast<const char*>(&split_) - base),
    };
    verify_poly_engine_abi<sizeof(Options), sizeof(Layer), sizeof(Stats), sizeof(Engine), kPolyEngineAbiRev>(
        this, layout, tu_name);
}

}  // namespace strata::poly
