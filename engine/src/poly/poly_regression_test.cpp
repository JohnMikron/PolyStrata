// src/poly/poly_regression_test.cpp - regression tests for strata-poly:
//   * #448: Gemma 4 loads and runs both WITH a gemma4-assistant --draft-model (no false nextn.eh_proj.weight
//     error) and WITHOUT --draft-model (no segfault), plus cross-TU ABI layout parity.
//   * #492 / #439: Inkling 2 Mini accepts default launch (batch=0 with --attn-requant q5_k --loop-bf16 --tail-skip 4),
//     --batch 1, --batch 15, and all supported --kv formats (fp16, q8_0, and fp8/q4_0 where ink_kv8_ok()), while
//     rejecting --batch 16 with the expected message.
//   * #483 / #418: route_rows() never emits sentinel expert id n_expert on degenerate all-NaN / all--inf rows.
//
// Builds tiny synthetic GGUF v3 files in a temporary directory and deletes them on exit; no model downloads needed.
// Exit 0: all checks passed; 77: no GPU device available.
#include "basinkv.hpp"
#include "engine.hpp"
#include "guesses.hpp"
#include "basinkv_paged.hpp"
#include "runtime.hpp"
#include "inkling2_bell_test.hpp"
#include "fattn.hpp"
#include "qwen4.hpp"
#include "qwen4_kernels.hpp"
#include "qwen4_kv_nvfp4.hpp"
#include "sampler.hpp"
#include "inkling2_kernels.hpp"
#include "vram_physical.hpp"
#include "strata/poly/cpu_topology.hpp"
#include "strata/poly/kernels.hpp"
#include "poly_stack_limit_decl.hpp"

#include <cuda_runtime.h>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <psapi.h>
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace strata::poly {
struct DraftHeadTestAccess {
    static bool indexed(const Qwen4& engine) {
        return engine.mtp_dvocab_ && !engine.mtp_head_sub_ && !engine.mtp_head_q4_;
    }
};

struct Qwen4RoVerifyTestAccess {
    static bool ro_verify_supported(const Qwen4& e) { return e.ro_verify_supported(); }
    static bool ro_verify_active(const Qwen4& e, int t) { return e.ro_verify_active(t); }
    static bool has_d_gdn_ro(const Qwen4& e) { return e.d_gdn_ro_ != nullptr; }
    static bool all_cached(const Qwen4& e) { return e.all_cached(); }
    static int snap_places(const Qwen4& e) { return e.snap_places_; }
    static size_t forced_ro_reserve_margin(const Qwen4& e) {
        const size_t res_bytes = e.reserve_mib_ > 0 ? (size_t(e.reserve_mib_) << 20) : 0u;
        return std::max<size_t>(size_t(128) << 20, res_bytes) + e.post_cache_vram_breakdown().total();
    }
    static bool batch_df2_allowed() { return poly_batch_df2_enabled() || Qwen4::hybrid_df2_enabled(); }
    static bool commit_ro_verify_rejects_invalid_bound(Qwen4& e) {
        const int saved = e.bound_;
        e.bound_ = e.sequences();
        bool threw = false;
        try {
            e.commit_ro_verify(1);
        } catch (const std::logic_error&) {
            threw = true;
        }
        e.bound_ = saved;
        return threw;
    }
#if !defined(STRATA_GPU_SYCL)
    static bool tree_verify_supported(const Qwen4& e) { return e.tree_verify_supported(); }
    static bool tree_verify_active(const Qwen4& e, int t) { return e.tree_verify_active(t); }
    static bool has_d_tree(const Qwen4& e) { return e.d_tree_ != nullptr; }
    static bool has_df2(const Qwen4& e) { return e.df2_ != nullptr; }
    static bool df2_tree_mode(const Qwen4& e) { return e.df2_ != nullptr && e.df2_->tree_mode(); }
    static bool commit_ro_verify_tree_rejects_invalid_bound(Qwen4& e, const PolyCommitPath& path) {
        const int saved = e.bound_;
        e.bound_ = e.sequences();
        bool threw = false;
        try {
            e.commit_ro_verify_tree(1, path);
        } catch (const std::logic_error&) {
            threw = true;
        }
        e.bound_ = saved;
        return threw;
    }
#endif
};

struct MultiSeqBindTestAccess {
    static void drop_all_recordings(Engine& engine) {
        engine.drop_all_recordings();
    }
    static bool ro_verify_supported(const Engine& engine) {
        return engine.ro_verify_supported();
    }
    static bool ro_verify_active(const Engine& engine, int t) {
        return engine.ro_verify_active(t);
    }
    static bool full_window_passes_cleared(const Engine& engine) {
        if (!engine.full_window_passes_.empty()) return false;
        for (const Engine::Seq& q : engine.seqs_) {
            if (!q.full_window_passes.empty()) return false;
        }
        return true;
    }
    static void set_prefetched_il(Qwen4& q4, int il) {
        q4.prefetched_il_ = il;
    }
    static int prefetched_il(const Qwen4& q4) {
        return q4.prefetched_il_;
    }
};

struct MetalElasticReserveTestAccess {
    static void set_reserves(Engine& engine, int asked_reserve_mib, int vram_reserve_mib) {
        engine.asked_reserve_mib_ = asked_reserve_mib;
        engine.opt_.vram_reserve_mib = vram_reserve_mib;
    }
    static void apply_vram_command(Engine& engine, int mib) {
        // Matches resize_card_cache(): bare VRAM (-1) restores asked_reserve_mib_.
        engine.opt_.vram_reserve_mib = mib < 0 ? engine.asked_reserve_mib_ : mib;
    }
    static size_t external_reserve_bytes(const Engine& engine) {
        return engine.metal_external_reserve_bytes();
    }
    static size_t effective_small_cap(size_t small_cap, size_t ext) {
        return Engine::metal_effective_small_cap(small_cap, ext);
    }
    static size_t effective_host_reserve(size_t host_reserve,
                                         size_t ext,
                                         size_t small_cap = SIZE_MAX,
                                         bool for_runtime_mind = false) {
        return Engine::metal_effective_host_reserve(host_reserve, ext, small_cap, for_runtime_mind);
    }
};
}

#if !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_GPU_METAL)
namespace strata::poly {
struct WarmPinTestAccess {
    static bool packed(Engine& engine, int expected) {
        // The fixed expert cap gives the fixture a deterministic partial placement and disables its follower.
        // Exercise the production packing and RAM selection for that placement without moving any live slots.
        if (!engine.warm_pin_.empty() || engine.opt_.expert_swaps != 0) return false;
        engine.opt_.expert_swaps = 1;
        engine.init_warm_swaps();
        engine.opt_.expert_swaps = 0;
        const auto keep = engine.ram_keep();
        size_t count = 0, bytes = 0;
        for (size_t i = 0; i < engine.warm_pin_.size(); ++i) {
            const uint8_t* p = engine.warm_pin_[i];
            if (!p) continue;
            const Layer& L = engine.layers_[i / engine.n_expert_];
            const size_t e = i % engine.n_expert_;
            if (L.slot[e] || keep[i] ||
                std::memcmp(p, L.exp_gate + e * L.gu_stride, L.gu_bytes) ||
                std::memcmp(p + L.gu_bytes, L.exp_up + e * L.u_stride, L.u_bytes) ||
                std::memcmp(p + L.gu2(), L.exp_down + e * L.d_bytes, L.d_bytes)) return false;
            ++count;
            bytes += (L.gu2() + L.d_bytes + 63) & ~size_t(63);
        }
        return count == size_t(expected) && bytes == engine.warm_pin_bytes_ &&
               bytes + engine.pool_bytes_ + engine.cold_lut_reserved_ <= (size_t(engine.opt_.ram_experts_mib) << 20);
    }
};
}
#endif

namespace {

using namespace strata::poly;
using test::GgufBuilder;
using test::ScopedEnv;
using test::TempDir;
using test::write_synthetic_inkling2_nonzero_iq3s;
namespace fs = std::filesystem;

int checks = 0;
int failed = 0;

void expect(bool ok, const char* what) {
    ++checks;
    if (!ok) {
        ++failed;
        std::fprintf(stderr, "FAIL: %s\n", what);
    } else {
        std::printf("PASS: %s\n", what);
    }
}

void write_synthetic_gemma4(const fs::path& model_path, const fs::path& draft_path) {
    constexpr uint32_t kLayers = 2, kEmbd = 64, kVocab = 64, kFf = 64, kFfExp = 64;
    constexpr uint32_t kExp = 4, kUsed = 2, kHead = 2, kKv = 1, kDim = 64, kWin = 16;

    GgufBuilder m;
    m.add_str("general.architecture", "gemma4");
    m.add_u32("gemma4.block_count", kLayers);
    m.add_u32("gemma4.embedding_length", kEmbd);
    m.add_u32("gemma4.vocab_size", kVocab);
    m.add_f32("gemma4.attention.layer_norm_rms_epsilon", 1e-6f);
    m.add_u32("gemma4.expert_count", kExp);
    m.add_u32("gemma4.expert_used_count", kUsed);
    m.add_u32("gemma4.expert_feed_forward_length", kFfExp);
    m.add_u32("gemma4.attention.sliding_window", kWin);
    m.add_u32("gemma4.attention.key_length", kDim);
    m.add_u32("gemma4.attention.value_length", kDim);
    m.add_u32("gemma4.attention.key_length_swa", kDim);
    m.add_u32("gemma4.attention.value_length_swa", kDim);
    m.add_f32("gemma4.rope.freq_base", 1000000.0f);
    m.add_f32("gemma4.rope.freq_base_swa", 10000.0f);
    m.add_u32_arr("gemma4.attention.sliding_window_pattern", {1u, 0u});
    m.add_u32_arr("gemma4.attention.head_count", {kHead, kHead});
    m.add_u32_arr("gemma4.attention.head_count_kv", {kKv, kKv});

    m.add_q8_0_tensor("token_embd.weight", {kEmbd, kVocab});
    m.add_f32_tensor("output_norm.weight", {kEmbd}, 1.0f);
    m.add_f32_tensor("rope_freqs.weight", {kDim / 2}, 1.0f);
    for (uint32_t il = 0; il < kLayers; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        m.add_f32_tensor(p + "attn_norm.weight", {kEmbd}, 1.0f);
        m.add_q8_0_tensor(p + "attn_q.weight", {kEmbd, kHead * kDim});
        m.add_q8_0_tensor(p + "attn_k.weight", {kEmbd, kKv * kDim});
        m.add_q8_0_tensor(p + "attn_v.weight", {kEmbd, kKv * kDim});
        m.add_q8_0_tensor(p + "attn_output.weight", {kHead * kDim, kEmbd});
        m.add_f32_tensor(p + "attn_q_norm.weight", {kDim}, 1.0f);
        m.add_f32_tensor(p + "attn_k_norm.weight", {kDim}, 1.0f);
        m.add_f32_tensor(p + "post_attention_norm.weight", {kEmbd}, 1.0f);
        m.add_f32_tensor(p + "ffn_norm.weight", {kEmbd}, 1.0f);
        m.add_q8_0_tensor(p + "ffn_gate.weight", {kEmbd, kFf});
        m.add_q8_0_tensor(p + "ffn_up.weight", {kEmbd, kFf});
        m.add_q8_0_tensor(p + "ffn_down.weight", {kFf, kEmbd});
        m.add_f32_tensor(p + "post_ffw_norm.weight", {kEmbd}, 1.0f);
        m.add_f32_tensor(p + "ffn_gate_inp.weight", {kEmbd, kExp}, 0.0f);
        m.add_f32_tensor(p + "ffn_gate_inp.scale", {kEmbd}, 1.0f);
        m.add_f32_tensor(p + "post_ffw_norm_1.weight", {kEmbd}, 1.0f);
        m.add_f32_tensor(p + "pre_ffw_norm_2.weight", {kEmbd}, 1.0f);
        m.add_f32_tensor(p + "post_ffw_norm_2.weight", {kEmbd}, 1.0f);
        m.add_q8_0_tensor(p + "ffn_gate_up_exps.weight", {kEmbd, 2 * kFfExp, kExp});
        m.add_q8_0_tensor(p + "ffn_down_exps.weight", {kFfExp, kEmbd, kExp});
    }
    m.write(model_path);

    // Matching 1-layer gemma4-assistant draft GGUF (no blk.N.nextn.eh_proj.weight tensor!).
    GgufBuilder d;
    d.add_str("general.architecture", "gemma4-assistant");
    d.add_u32("gemma4-assistant.block_count", 1u);
    d.add_u32("gemma4-assistant.embedding_length", kEmbd);
    d.add_u32("gemma4-assistant.embedding_length_out", kEmbd);
    d.add_u32("gemma4-assistant.feed_forward_length", kFf);
    d.add_f32("gemma4-assistant.attention.layer_norm_rms_epsilon", 1e-6f);
    d.add_u32("gemma4-assistant.attention.sliding_window", kWin);
    d.add_u32("gemma4-assistant.attention.key_length", kDim);
    d.add_u32("gemma4-assistant.attention.key_length_swa", kDim);
    d.add_f32("gemma4-assistant.rope.freq_base", 1000000.0f);
    d.add_f32("gemma4-assistant.rope.freq_base_swa", 10000.0f);
    d.add_u32_arr("gemma4-assistant.attention.sliding_window_pattern", {1u});
    d.add_u32_arr("gemma4-assistant.attention.head_count", {kHead});
    d.add_u32_arr("gemma4-assistant.attention.head_count_kv", {kKv});

    d.add_q8_0_tensor("nextn.pre_projection.weight", {2 * kEmbd, kEmbd});
    d.add_q8_0_tensor("nextn.post_projection.weight", {kEmbd, kEmbd});
    d.add_f32_tensor("output_norm.weight", {kEmbd}, 1.0f);
    d.add_q8_0_tensor("token_embd.weight", {kEmbd, kVocab});
    d.add_f32_tensor("blk.0.attn_norm.weight", {kEmbd}, 1.0f);
    d.add_q8_0_tensor("blk.0.attn_q.weight", {kEmbd, kHead * kDim});
    d.add_q8_0_tensor("blk.0.attn_output.weight", {kHead * kDim, kEmbd});
    d.add_f32_tensor("blk.0.attn_q_norm.weight", {kDim}, 1.0f);
    d.add_f32_tensor("blk.0.post_attention_norm.weight", {kEmbd}, 1.0f);
    d.add_f32_tensor("blk.0.ffn_norm.weight", {kEmbd}, 1.0f);
    d.add_q8_0_tensor("blk.0.ffn_gate.weight", {kEmbd, kFf});
    d.add_q8_0_tensor("blk.0.ffn_up.weight", {kEmbd, kFf});
    d.add_q8_0_tensor("blk.0.ffn_down.weight", {kFf, kEmbd});
    d.add_f32_tensor("blk.0.post_ffw_norm.weight", {kEmbd}, 1.0f);
    d.write(draft_path);
}

void write_synthetic_inkling2(const fs::path& model_path, bool mixed_odd_quant = false) {
    constexpr uint32_t kLayers = 3, kEmbd = 256, kVocab = 64, kFfExp = 256;
    const uint32_t kExp = mixed_odd_quant ? 3u : 4u;
    constexpr uint32_t kUsed = 2, kHead = 2, kKv = 1, kDim = 128, kRel = 16;
    constexpr uint32_t kTaps = 4, kWin = 16, kRank = 32;
    const uint32_t swa[kLayers] = {1u, 1u, 0u};

    GgufBuilder m;
    m.add_str("general.architecture", "inkling2_loop");
    m.add_u32("inkling2_loop.block_count", kLayers);
    m.add_u32("inkling2_loop.embedding_length", kEmbd);
    m.add_u32("inkling2_loop.vocab_size", kVocab);
    m.add_f32("inkling2_loop.attention.layer_norm_rms_epsilon", 1e-6f);
    m.add_u32("inkling2_loop.expert_count", kExp);
    m.add_u32("inkling2_loop.expert_used_count", kUsed);
    m.add_u32("inkling2_loop.expert_feed_forward_length", kFfExp);
    m.add_u32("inkling2_loop.attention.head_count", kHead);
    m.add_u32("inkling2_loop.attention.head_count_kv", kKv);
    m.add_u32("inkling2_loop.attention.key_length", kDim);
    m.add_u32("inkling2_loop.attention.value_length", kDim);
    m.add_u32("inkling2_loop.attention.relative_length", kRel);
    m.add_f32("inkling2_loop.attention.qk_clip", 1.0f);
    m.add_f32("inkling2_loop.attention.relative_clip", 1.0f);
    m.add_u32("inkling2_loop.attention.log_scale_floor", 1u);
    m.add_f32("inkling2_loop.attention.log_scale_alpha", 0.0f);
    m.add_u32("inkling2_loop.attention.sliding_window", kWin);
    m.add_u32("inkling2_loop.shortconv.l_cache", kTaps);
    m.add_u32("inkling2_loop.attn_res.block_size", 1u);
    m.add_f32("inkling2_loop.activation.situ_beta", 1.0f);
    m.add_f32("inkling2_loop.activation.situ_linear_beta", 0.0f);
    m.add_u32("inkling2_loop.loop.start", 1u);
    m.add_u32("inkling2_loop.loop.end", 2u);
    m.add_u32("inkling2_loop.loop.count", 2u);
    m.add_u32("inkling2_loop.loop.gate_rank", kRank);
    m.add_u32_arr("inkling2_loop.attention.sliding_window_pattern", {swa[0], swa[1], swa[2]});

    m.add_q8_0_tensor("token_embd.weight", {kEmbd, kVocab});
    m.add_f32_tensor("token_embd_norm.weight", {kEmbd}, 1.0f);
    m.add_f32_tensor("output_res_query.weight", {kEmbd}, 0.0f);
    m.add_f32_tensor("output_norm.weight", {kEmbd}, 1.0f);

    const char* ctrl_names[4] = {"q", "k", "v", "ffn"};
    for (uint32_t il = 0; il < kLayers; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        const uint32_t hq = kHead * kDim;
        const uint32_t kv = kKv * kDim;
        m.add_q8_0_tensor(p + "attn_q.weight", {kEmbd, hq});
        m.add_q8_0_tensor(p + "attn_k.weight", {kEmbd, kv});
        m.add_q8_0_tensor(p + "attn_v.weight", {kEmbd, kv});
        m.add_q8_0_tensor(p + "attn_output.weight", {hq, kEmbd});
        m.add_q8_0_tensor(p + "attn_gate.weight", {kEmbd, hq});
        m.add_q8_0_tensor(p + "attn_rel.weight", {kEmbd, kRel * kHead});
        m.add_q8_0_tensor(p + "attn_sink_proj.weight", {kEmbd, kHead});
        m.add_f32_tensor(p + "attn_q_clip.weight", {kDim, kHead}, 1.0f);
        m.add_f32_tensor(p + "attn_rel_clip.weight", {kRel, kHead}, 1.0f);
        m.add_f32_tensor(p + "attn_rel_bias.weight", {kRel, kWin}, 0.0f);
        m.add_f32_tensor(p + "attn_k_conv.weight", {kTaps, kv}, 0.0f);
        m.add_f32_tensor(p + "attn_v_conv.weight", {kTaps, kv}, 0.0f);
        m.add_f32_tensor(p + "attn_post_conv.weight", {kTaps, kEmbd}, 0.0f);
        m.add_f32_tensor(p + "ffn_post_conv.weight", {kTaps, kEmbd}, 0.0f);
        if (swa[il]) {
            m.add_f32_tensor(p + "attn_norm.weight", {kEmbd}, 1.0f);
        } else {
            m.add_f32_tensor(p + "attn_q_inp_norm.weight", {kEmbd}, 1.0f);
            m.add_f32_tensor(p + "attn_k_inp_norm.weight", {kEmbd}, 1.0f);
            m.add_f32_tensor(p + "attn_v_inp_norm.weight", {kEmbd}, 1.0f);
            m.add_q8_0_tensor(p + "attn_k_conv_proj.weight", {kEmbd, kTaps * kKv});
            m.add_q8_0_tensor(p + "attn_v_conv_proj.weight", {kEmbd, kTaps * kKv});
        }
        if (il > 0) m.add_f32_tensor(p + "attn_res_query.weight", {kEmbd, swa[il] ? 1u : 3u}, 0.0f);
        m.add_f32_tensor(p + "ffn_res_query.weight", {kEmbd}, 0.0f);
        m.add_f32_tensor(p + "ffn_norm.weight", {kEmbd}, 1.0f);
        if (il >= 1u && il < 2u) {
            m.add_f32_tensor(p + "loop_msg_query.weight", {kEmbd, 4u}, 0.0f);
            for (const char* cn : ctrl_names) {
                const std::string pre = p + "loop_" + cn + "_ctrl_";
                m.add_f32_tensor(pre + "down.weight", {2 * kEmbd, kRank}, 0.0f);
                m.add_f32_tensor(pre + "gain.weight", {kRank, kEmbd}, 0.0f);
                m.add_f32_tensor(pre + "forget.weight", {kRank, kEmbd}, 0.0f);
            }
        }
        m.add_f32_tensor(p + "ffn_gate_inp.weight", {kEmbd, kExp}, 0.0f);
        if (mixed_odd_quant && il == 0) {
            // IQ2_S (type 22: 82 B/256) + IQ3_XXS (type 18: 98 B/256):
            // With 8-byte LCM (16072), slot_bytes = 80360 (%16 == 8); 3 odd slots shift Layer 1 (Q4_K) to 8 mod 16.
            // With 16-byte LCM (32144), slot_bytes = 96432 (%16 == 0) so every layer stays 16-byte aligned (#495, #507).
            m.add_quant_tensor(p + "ffn_gate_up_exps.weight", 22u, 256u, 82u, {kEmbd, 2 * kFfExp, kExp});
            m.add_quant_tensor(p + "ffn_down_exps.weight", 18u, 256u, 98u, {kFfExp, kEmbd, kExp});
        } else if (mixed_odd_quant) {
            // Q4_K (type 12: 144 B/256, RB%16==0): i8_mma.cuh uses 16-byte cp.async.cg.shared.global on mat base.
            m.add_quant_tensor(p + "ffn_gate_up_exps.weight", 12u, 256u, 144u, {kEmbd, 2 * kFfExp, kExp});
            m.add_quant_tensor(p + "ffn_down_exps.weight", 12u, 256u, 144u, {kFfExp, kEmbd, kExp});
        } else {
            m.add_q8_0_tensor(p + "ffn_gate_up_exps.weight", {kEmbd, 2 * kFfExp, kExp});
            m.add_q8_0_tensor(p + "ffn_down_exps.weight", {kFfExp, kEmbd, kExp});
        }
    }
    m.write(model_path);
}

void write_synthetic_qwen4_nvfp4(const fs::path& model_path, uint32_t idx_top_k = 16, bool with_draft = false,
                                 uint32_t idx_dim = 64, bool omit_vocab_meta = false, bool pad_4d = false) {
    constexpr uint32_t kTrunk = 2, kEmbd = 256, kVocab = 64, kHc = 4, kHcLr = 64, kHcDim = kHc * kEmbd;
    const uint32_t kLayers = with_draft ? (kTrunk + 1u) : kTrunk;
    constexpr uint32_t kExp = 4, kUsed = 2, kFfExp = 64, kFfSh = 64;
    constexpr uint32_t kHead = 16, kKv = 2, kDim = 256, kRot = 64;
    constexpr uint32_t kSDim = 64, kKHeads = 2, kVHeads = 4, kDInner = kVHeads * kSDim;
    constexpr uint32_t kConvDim = 2 * kKHeads * kSDim + kDInner, kConv = 4;
    const uint32_t kIdxHeads = 4, kIdxDim = idx_dim, kIdxTopK = idx_top_k;   // (a larger top-k: the attention reads more blocks a step)

    GgufBuilder m;
    m.add_str("general.architecture", "qwen4exp");
    m.add_u32("qwen4exp.block_count", kLayers);
    if (with_draft) m.add_u32("qwen4exp.nextn_predict_layers", 1u);
    m.add_u32("qwen4exp.embedding_length", kEmbd);
    if (!omit_vocab_meta) m.add_u32("qwen4exp.vocab_size", kVocab);
    m.add_f32("qwen4exp.attention.layer_norm_rms_epsilon", 1e-6f);
    m.add_u32("qwen4exp.expert_count", kExp);
    m.add_u32("qwen4exp.expert_used_count", kUsed);
    m.add_u32("qwen4exp.expert_feed_forward_length", kFfExp);
    m.add_u32("qwen4exp.expert_shared_feed_forward_length", kFfSh);
    m.add_u32("qwen4exp.hyper_connection.count", kHc);
    m.add_u32("qwen4exp.hyper_connection.low_rank", kHcLr);
    m.add_u32("qwen4exp.attention.head_count", kHead);
    m.add_u32("qwen4exp.attention.head_count_kv", kKv);
    m.add_u32("qwen4exp.attention.key_length", kDim);
    m.add_u32("qwen4exp.attention.value_length", kDim);
    m.add_u32("qwen4exp.rope.dimension_count", kRot);
    m.add_f32("qwen4exp.rope.freq_base", 10000000.0f);
    m.add_u32("qwen4exp.ssm.state_size", kSDim);
    m.add_u32("qwen4exp.ssm.group_count", kKHeads);
    m.add_u32("qwen4exp.ssm.time_step_rank", kVHeads);
    m.add_u32("qwen4exp.ssm.inner_size", kDInner);
    m.add_u32("qwen4exp.ssm.conv_kernel", kConv);
    if (with_draft) {
        m.add_u32_arr("qwen4exp.attention.recurrent_layers", {1u, 0u, 0u});
        m.add_u32_arr("qwen4exp.attention.compress_ratios", {0u, 4u, 0u});
    } else {
        m.add_u32_arr("qwen4exp.attention.recurrent_layers", {1u, 0u});
        m.add_u32_arr("qwen4exp.attention.compress_ratios", {0u, 4u});
    }
    m.add_u32("qwen4exp.attention.indexer.head_count", kIdxHeads);
    m.add_u32("qwen4exp.attention.indexer.key_length", kIdxDim);
    m.add_u32("qwen4exp.attention.indexer.top_k", kIdxTopK);

    uint32_t seed = 100;
    m.add_q8_0_tensor("token_embd.weight", {kEmbd, kVocab}, ++seed);
    m.add_q8_0_tensor("output.weight", {kEmbd, kVocab}, ++seed);
    m.add_f32_tensor("output_hc_norm.weight", {kHcDim}, 1.0f);
    m.add_q8_0_tensor("output_hc_down.weight", {kHcDim, kHcLr}, ++seed);
    m.add_q8_0_tensor("output_hc_up.weight", {kHcLr, kHcDim}, ++seed);

    for (uint32_t il = 0; il < kLayers; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        m.add_f32_tensor(p + "hc_attn_norm.weight", {kHcDim}, 1.0f);
        m.add_q8_0_tensor(p + "hc_attn_down.weight", {kHcDim, kHcLr}, ++seed);
        m.add_q8_0_tensor(p + "hc_attn_inject.weight", {kHcDim, kHc}, ++seed);
        m.add_q8_0_tensor(p + "hc_attn_up.weight", {kHcLr, kHcDim}, ++seed);
        m.add_f32_tensor(p + "hc_ffn_norm.weight", {kHcDim}, 1.0f);
        m.add_q8_0_tensor(p + "hc_ffn_down.weight", {kHcDim, kHcLr}, ++seed);
        m.add_q8_0_tensor(p + "hc_ffn_inject.weight", {kHcDim, kHc}, ++seed);
        m.add_q8_0_tensor(p + "hc_ffn_up.weight", {kHcLr, kHcDim}, ++seed);
        if (il == 0) {
            m.add_q8_0_tensor(p + "attn_qkv.weight", {kEmbd, kConvDim}, ++seed);
            m.add_q8_0_tensor(p + "attn_gate.weight", {kEmbd, kDInner}, ++seed);
            m.add_q8_0_tensor(p + "ssm_alpha.weight", {kEmbd, kVHeads}, ++seed);
            m.add_q8_0_tensor(p + "ssm_beta.weight", {kEmbd, kVHeads}, ++seed);
            m.add_f32_tensor(p + "ssm_conv1d.weight", {kConv, kConvDim}, 0.1f);
            m.add_f32_tensor(p + "ssm_dt.bias", {kVHeads}, 0.0f);
            m.add_f32_tensor(p + "ssm_a", {kVHeads}, -0.5f);
            m.add_f32_tensor(p + "ssm_norm.weight", {kSDim}, 1.0f);
            m.add_q8_0_tensor(p + "ssm_out.weight", {kDInner, kEmbd}, ++seed);
        } else {
            m.add_q8_0_tensor(p + "attn_q.weight", {kEmbd, 2 * kHead * kDim}, ++seed);
            m.add_q8_0_tensor(p + "attn_k.weight", {kEmbd, kKv * kDim}, ++seed);
            m.add_q8_0_tensor(p + "attn_v.weight", {kEmbd, kKv * kDim}, ++seed);
            m.add_f32_tensor(p + "attn_q_norm.weight", {kDim}, 1.0f);
            m.add_f32_tensor(p + "attn_k_norm.weight", {kDim}, 1.0f);
            m.add_q8_0_tensor(p + "attn_output.weight", {kHead * kDim, kEmbd}, ++seed);
            if (il == 1) {
                m.add_q8_0_tensor(p + "indexer.q_proj.weight", {kEmbd, kIdxHeads * kIdxDim}, ++seed);
                m.add_q8_0_tensor(p + "indexer.k_proj.weight", {kEmbd, kIdxDim}, ++seed);
                m.add_f32_tensor(p + "indexer.q_norm.weight", {kIdxDim}, 1.0f);
                m.add_f32_tensor(p + "indexer.k_norm.weight", {kIdxDim}, 1.0f);
            }
        }
        m.add_f32_tensor(p + "ffn_gate_inp.weight", {kEmbd, kExp}, 0.01f);
        m.add_f32_tensor(p + "ffn_gate_inp_shexp.weight", {kEmbd}, 0.01f);
        m.add_q8_0_tensor(p + "ffn_gate_shexp.weight", {kEmbd, kFfSh}, ++seed);
        m.add_q8_0_tensor(p + "ffn_up_shexp.weight", {kEmbd, kFfSh}, ++seed);
        m.add_q8_0_tensor(p + "ffn_down_shexp.weight", {kFfSh, kEmbd}, ++seed);
        m.add_q8_0_tensor(p + "ffn_gate_up_exps.weight", {kEmbd, 2 * kFfExp, kExp}, ++seed);
        m.add_q8_0_tensor(p + "ffn_down_exps.weight", {kFfExp, kEmbd, kExp}, ++seed);
    }
    if (with_draft) {
        const std::string mp = "blk." + std::to_string(kTrunk) + ".";
        m.add_q8_0_tensor(mp + "nextn.eh_proj.weight", {2u * kEmbd, kEmbd}, ++seed);
        m.add_f32_tensor(mp + "nextn.enorm.weight", {kEmbd}, 1.0f);
        m.add_f32_tensor(mp + "nextn.hnorm.weight", {kHcDim}, 1.0f);
        m.add_f32_tensor(mp + "nextn.hc_head_norm.weight", {kHcDim}, 1.0f);
        m.add_q8_0_tensor(mp + "nextn.hc_head_down.weight", {kHcDim, kHcLr}, ++seed);
        m.add_q8_0_tensor(mp + "nextn.hc_head_up.weight", {kHcLr, kHcDim}, ++seed);
    }
    m.write(model_path, pad_4d);
}

// Synthetic Qwen4 with s_dim == 128 and merged attn_qkv_gate + ssm_beta_alpha to exercise q4_gdn_decode_fused(_seqs),
// multi-token BasinKV window(2..4) CUDA Graph capture, and R=2 halved step() parity.
void write_synthetic_qwen4_s128(const fs::path& model_path) {
    constexpr uint32_t kLayers = 2, kEmbd = 256, kVocab = 64, kHc = 4, kHcLr = 64, kHcDim = kHc * kEmbd;
    constexpr uint32_t kExp = 8, kUsed = 2, kFfExp = 64, kFfSh = 64;
    constexpr uint32_t kHead = 4, kKv = 2, kDim = 128, kRot = 64;
    constexpr uint32_t kSDim = 128, kKHeads = 2, kVHeads = 4, kDInner = kVHeads * kSDim;
    constexpr uint32_t kConvDim = 2 * kKHeads * kSDim + kDInner, kConv = 4;
    constexpr uint32_t kIdxHeads = 4, kIdxDim = 128, kIdxTopK = 16;

    GgufBuilder m;
    m.add_str("general.architecture", "qwen4exp");
    m.add_u32("qwen4exp.block_count", kLayers);
    m.add_u32("qwen4exp.embedding_length", kEmbd);
    m.add_u32("qwen4exp.vocab_size", kVocab);
    m.add_f32("qwen4exp.attention.layer_norm_rms_epsilon", 1e-6f);
    m.add_u32("qwen4exp.expert_count", kExp);
    m.add_u32("qwen4exp.expert_used_count", kUsed);
    m.add_u32("qwen4exp.expert_feed_forward_length", kFfExp);
    m.add_u32("qwen4exp.expert_shared_feed_forward_length", kFfSh);
    m.add_u32("qwen4exp.hyper_connection.count", kHc);
    m.add_u32("qwen4exp.hyper_connection.low_rank", kHcLr);
    m.add_u32("qwen4exp.attention.head_count", kHead);
    m.add_u32("qwen4exp.attention.head_count_kv", kKv);
    m.add_u32("qwen4exp.attention.key_length", kDim);
    m.add_u32("qwen4exp.attention.value_length", kDim);
    m.add_u32("qwen4exp.rope.dimension_count", kRot);
    m.add_f32("qwen4exp.rope.freq_base", 10000000.0f);
    m.add_u32("qwen4exp.ssm.state_size", kSDim);
    m.add_u32("qwen4exp.ssm.group_count", kKHeads);
    m.add_u32("qwen4exp.ssm.time_step_rank", kVHeads);
    m.add_u32("qwen4exp.ssm.inner_size", kDInner);
    m.add_u32("qwen4exp.ssm.conv_kernel", kConv);
    m.add_u32_arr("qwen4exp.attention.recurrent_layers", {1u, 0u});
    m.add_u32_arr("qwen4exp.attention.compress_ratios", {0u, 4u});
    m.add_u32("qwen4exp.attention.indexer.head_count", kIdxHeads);
    m.add_u32("qwen4exp.attention.indexer.key_length", kIdxDim);
    m.add_u32("qwen4exp.attention.indexer.top_k", kIdxTopK);

    uint32_t seed = 300;
    m.add_q8_0_tensor("token_embd.weight", {kEmbd, kVocab}, ++seed);
    m.add_q8_0_tensor("output.weight", {kEmbd, kVocab}, ++seed);
    m.add_f32_tensor("output_hc_norm.weight", {kHcDim}, 1.0f);
    m.add_q8_0_tensor("output_hc_down.weight", {kHcDim, kHcLr}, ++seed);
    m.add_q8_0_tensor("output_hc_up.weight", {kHcLr, kHcDim}, ++seed);

    for (uint32_t il = 0; il < kLayers; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        m.add_f32_tensor(p + "hc_attn_norm.weight", {kHcDim}, 1.0f);
        m.add_q8_0_tensor(p + "hc_attn_down_inject.weight", {kHcDim, kHcLr + kHc}, ++seed);
        m.add_q8_0_tensor(p + "hc_attn_up.weight", {kHcLr, kHcDim}, ++seed);
        m.add_f32_tensor(p + "hc_ffn_norm.weight", {kHcDim}, 1.0f);
        m.add_q8_0_tensor(p + "hc_ffn_down_inject.weight", {kHcDim, kHcLr + kHc}, ++seed);
        m.add_q8_0_tensor(p + "hc_ffn_up.weight", {kHcLr, kHcDim}, ++seed);
        if (il == 0) {
            m.add_q8_0_tensor(p + "attn_qkv_gate.weight", {kEmbd, kConvDim + kDInner}, ++seed);
            m.add_q8_0_tensor(p + "ssm_beta_alpha.weight", {kEmbd, 2 * kVHeads}, ++seed);
            m.add_f32_tensor(p + "ssm_conv1d.weight", {kConv, kConvDim}, 0.1f);
            m.add_f32_tensor(p + "ssm_dt.bias", {kVHeads}, 0.0f);
            m.add_f32_tensor(p + "ssm_a", {kVHeads}, -0.5f);
            m.add_f32_tensor(p + "ssm_norm.weight", {kSDim}, 1.0f);
            m.add_q8_0_tensor(p + "ssm_out.weight", {kDInner, kEmbd}, ++seed);
        } else {
            m.add_q8_0_tensor(p + "attn_q.weight", {kEmbd, 2 * kHead * kDim}, ++seed);
            m.add_q8_0_tensor(p + "attn_k.weight", {kEmbd, kKv * kDim}, ++seed);
            m.add_q8_0_tensor(p + "attn_v.weight", {kEmbd, kKv * kDim}, ++seed);
            m.add_f32_tensor(p + "attn_q_norm.weight", {kDim}, 1.0f);
            m.add_f32_tensor(p + "attn_k_norm.weight", {kDim}, 1.0f);
            m.add_q8_0_tensor(p + "attn_output.weight", {kHead * kDim, kEmbd}, ++seed);
            m.add_q8_0_tensor(p + "indexer.q_proj.weight", {kEmbd, kIdxHeads * kIdxDim}, ++seed);
            m.add_q8_0_tensor(p + "indexer.k_proj.weight", {kEmbd, kIdxDim}, ++seed);
            m.add_f32_tensor(p + "indexer.q_norm.weight", {kIdxDim}, 1.0f);
            m.add_f32_tensor(p + "indexer.k_norm.weight", {kIdxDim}, 1.0f);
        }
        m.add_f32_tensor(p + "ffn_gate_inp.weight", {kEmbd, kExp}, 0.02f);
        m.add_f32_tensor(p + "ffn_gate_inp_shexp.weight", {kEmbd}, 0.01f);
        m.add_q8_0_tensor(p + "ffn_gate_shexp.weight", {kEmbd, kFfSh}, ++seed);
        m.add_q8_0_tensor(p + "ffn_up_shexp.weight", {kEmbd, kFfSh}, ++seed);
        m.add_q8_0_tensor(p + "ffn_down_shexp.weight", {kFfSh, kEmbd}, ++seed);
        m.add_q8_0_tensor(p + "ffn_gate_up_exps.weight", {kEmbd, 2 * kFfExp, kExp}, ++seed);
        m.add_q8_0_tensor(p + "ffn_down_exps.weight", {kFfExp, kEmbd, kExp}, ++seed);
    }
    m.write(model_path);
}

void write_synthetic_qwen4_draft(const fs::path& model_path) {
    constexpr uint32_t kTrunk = 1, kNextn = 1, kAll = kTrunk + kNextn;
    constexpr uint32_t kEmbd = 256, kVocab = 512, kHc = 4, kHcDim = kHc * kEmbd, kHcLr = 64;
    constexpr uint32_t kExp = 4, kUsed = 2, kFfExp = 64, kFfShexp = 64;
    constexpr uint32_t kHead = 2, kKv = 1, kDim = 64;

    GgufBuilder m;
    m.add_str("general.architecture", "qwen4exp");
    m.add_u32("qwen4exp.block_count", kAll);
    m.add_u32("qwen4exp.nextn_predict_layers", kNextn);
    m.add_u32("qwen4exp.embedding_length", kEmbd);
    m.add_u32("qwen4exp.vocab_size", kVocab);
    m.add_f32("qwen4exp.attention.layer_norm_rms_epsilon", 1e-6f);
    m.add_u32("qwen4exp.hyper_connection.count", kHc);
    m.add_u32("qwen4exp.hyper_connection.low_rank", kHcLr);
    m.add_u32("qwen4exp.expert_count", kExp);
    m.add_u32("qwen4exp.expert_used_count", kUsed);
    m.add_u32("qwen4exp.expert_feed_forward_length", kFfExp);
    m.add_u32("qwen4exp.expert_shared_feed_forward_length", kFfShexp);
    m.add_u32("qwen4exp.attention.head_count", kHead);
    m.add_u32("qwen4exp.attention.head_count_kv", kKv);
    m.add_u32("qwen4exp.attention.key_length", kDim);
    m.add_u32("qwen4exp.attention.value_length", kDim);
    m.add_f32("qwen4exp.rope.freq_base", 10000000.0f);
    m.add_u32("qwen4exp.ssm.conv_kernel", 4u);
    m.add_u32("qwen4exp.ssm.state_size", 32u);
    m.add_u32("qwen4exp.ssm.group_count", 1u);
    m.add_u32("qwen4exp.ssm.time_step_rank", 1u);
    m.add_u32("qwen4exp.ssm.inner_size", 32u);
    m.add_u32_arr("qwen4exp.attention.recurrent_layers", {0u, 0u});
    m.add_u32_arr("qwen4exp.attention.compress_ratios", {0u, 0u});

    // Non-zero constant-pattern token embeddings so hidden state entering output.weight is strictly non-zero and
    // aligned with planted rows 17 (strongest overall) and 411 (second strongest, in upper vocab).
    std::vector<float> emb((size_t) kVocab * kEmbd, 0.25f);
    m.add_f32_tensor_data("token_embd.weight", {kEmbd, kVocab}, emb);

    std::vector<float> out_w((size_t) kVocab * kEmbd, 0.0f);
    for (uint32_t i = 0; i < kEmbd; ++i) {
        out_w[(size_t) 17 * kEmbd + i] = 2.0f;    // global winner when full/prefix vocab is active
        out_w[(size_t) 411 * kEmbd + i] = 1.25f;  // high-ID winner when 17 is absent & curated vocab includes 411
        out_w[(size_t) 5 * kEmbd + i] = 0.40f;    // low-ID runner-up
    }
    m.add_f32_tensor_data("output.weight", {kEmbd, kVocab}, out_w);

    auto add_gr = [&](const std::string& prefix, bool need_inject) {
        m.add_f32_tensor(prefix + "_norm.weight", {kHcDim}, 1.0f);
        m.add_f32_tensor(prefix + "_down.weight", {kHcDim, kHcLr}, 0.0f);
        m.add_f32_tensor(prefix + "_up.weight", {kHcLr, kHcDim}, 0.0f);
        if (need_inject) m.add_f32_tensor(prefix + "_inject.weight", {kHcDim, kHc}, 0.0f);
    };
    add_gr("output_hc", false);

    for (uint32_t il = 0; il < kAll; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        add_gr(p + "hc_attn", true);
        add_gr(p + "hc_ffn", true);
        m.add_q8_0_tensor(p + "attn_q.weight", {kEmbd, 2u * kHead * kDim});
        m.add_q8_0_tensor(p + "attn_k.weight", {kEmbd, kKv * kDim});
        m.add_q8_0_tensor(p + "attn_v.weight", {kEmbd, kKv * kDim});
        m.add_f32_tensor(p + "attn_q_norm.weight", {kDim}, 1.0f);
        m.add_f32_tensor(p + "attn_k_norm.weight", {kDim}, 1.0f);
        m.add_q8_0_tensor(p + "attn_output.weight", {kHead * kDim, kEmbd});
        m.add_f32_tensor(p + "ffn_gate_inp.weight", {kEmbd, kExp}, 0.0f);
        m.add_f32_tensor(p + "ffn_gate_inp_shexp.weight", {kEmbd}, 0.0f);
        m.add_q8_0_tensor(p + "ffn_gate_shexp.weight", {kEmbd, kFfShexp});
        m.add_q8_0_tensor(p + "ffn_up_shexp.weight", {kEmbd, kFfShexp});
        m.add_q8_0_tensor(p + "ffn_down_shexp.weight", {kFfShexp, kEmbd});
        m.add_q8_0_tensor(p + "ffn_gate_up_exps.weight", {kEmbd, 2u * kFfExp, kExp});
        m.add_q8_0_tensor(p + "ffn_down_exps.weight", {kFfExp, kEmbd, kExp});
    }
    // Embedded MTP tensors on blk.1: identity-like projection from token embedding half so r_ carries positive signal
    const std::string mp = "blk." + std::to_string(kTrunk) + ".";
    std::vector<float> eh((size_t) kEmbd * (2u * kEmbd), 0.0f);
    for (uint32_t i = 0; i < kEmbd; ++i) eh[(size_t) i * (2u * kEmbd) + i] = 1.0f;
    m.add_f32_tensor_data(mp + "nextn.eh_proj.weight", {2u * kEmbd, kEmbd}, eh);
    m.add_f32_tensor(mp + "nextn.enorm.weight", {kEmbd}, 1.0f);
    m.add_f32_tensor(mp + "nextn.hnorm.weight", {kHcDim}, 1.0f);
    add_gr(mp + "nextn.hc_head", false);
    m.write(model_path);
}

void write_synthetic_qwen35_draft(const fs::path& model_path) {
    constexpr uint32_t kTrunk = 2, kNextn = 1, kAll = kTrunk + kNextn;
    constexpr uint32_t kEmbd = 128, kVocab = 256;
    constexpr uint32_t kExp = 4, kUsed = 2, kFfExp = 64, kFfShexp = 64;
    constexpr uint32_t kHead = 4, kKv = 2, kDim = 64, kRot = 64;
    constexpr uint32_t kSDim = 32, kKHeads = 2, kVHeads = 4, kDInner = kVHeads * kSDim;
    constexpr uint32_t kConvDim = 2 * kKHeads * kSDim + kDInner, kConv = 4;

    GgufBuilder m;
    m.add_str("general.architecture", "qwen35moe");
    m.add_u32("qwen35moe.block_count", kAll);
    m.add_u32("qwen35moe.nextn_predict_layers", kNextn);
    m.add_u32("qwen35moe.embedding_length", kEmbd);
    m.add_u32("qwen35moe.vocab_size", kVocab);
    m.add_f32("qwen35moe.attention.layer_norm_rms_epsilon", 1e-6f);
    m.add_u32("qwen35moe.expert_count", kExp);
    m.add_u32("qwen35moe.expert_used_count", kUsed);
    m.add_u32("qwen35moe.expert_feed_forward_length", kFfExp);
    m.add_u32("qwen35moe.expert_shared_feed_forward_length", kFfShexp);
    m.add_u32("qwen35moe.attention.head_count", kHead);
    m.add_u32("qwen35moe.attention.head_count_kv", kKv);
    m.add_u32("qwen35moe.attention.key_length", kDim);
    m.add_u32("qwen35moe.attention.value_length", kDim);
    m.add_u32("qwen35moe.rope.dimension_count", kRot);
    m.add_u32_arr("qwen35moe.rope.dimension_sections", {16u, 16u, 16u, 0u});
    m.add_f32("qwen35moe.rope.freq_base", 1000000.0f);
    m.add_u32("qwen35moe.ssm.state_size", kSDim);
    m.add_u32("qwen35moe.ssm.group_count", kKHeads);
    m.add_u32("qwen35moe.ssm.time_step_rank", kVHeads);
    m.add_u32("qwen35moe.ssm.inner_size", kDInner);
    m.add_u32("qwen35moe.ssm.conv_kernel", kConv);

    uint32_t seed = 700;
    m.add_q8_0_tensor("token_embd.weight", {kEmbd, kVocab}, ++seed);
    m.add_f32_tensor("output_norm.weight", {kEmbd}, 1.0f);
    m.add_q8_0_tensor("output.weight", {kEmbd, kVocab}, ++seed);

    for (uint32_t il = 0; il < kAll; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        m.add_f32_tensor(p + "attn_norm.weight", {kEmbd}, 1.0f);
        m.add_f32_tensor(p + "post_attention_norm.weight", {kEmbd}, 1.0f);
        if (il == 0) {
            m.add_q8_0_tensor(p + "attn_qkv.weight", {kEmbd, kConvDim}, ++seed);
            m.add_q8_0_tensor(p + "attn_gate.weight", {kEmbd, kDInner}, ++seed);
            m.add_f32_tensor(p + "ssm_conv1d.weight", {kConv, kConvDim}, 0.1f);
            m.add_f32_tensor(p + "ssm_dt.bias", {kVHeads}, 0.0f);
            m.add_f32_tensor(p + "ssm_a", {kVHeads}, -0.5f);
            m.add_q8_0_tensor(p + "ssm_alpha.weight", {kEmbd, kVHeads}, ++seed);
            m.add_q8_0_tensor(p + "ssm_beta.weight", {kEmbd, kVHeads}, ++seed);
            m.add_f32_tensor(p + "ssm_norm.weight", {kSDim}, 1.0f);
            m.add_q8_0_tensor(p + "ssm_out.weight", {kDInner, kEmbd}, ++seed);
        } else {
            m.add_q8_0_tensor(p + "attn_q.weight", {kEmbd, 2u * kHead * kDim}, ++seed);
            m.add_q8_0_tensor(p + "attn_k.weight", {kEmbd, kKv * kDim}, ++seed);
            m.add_q8_0_tensor(p + "attn_v.weight", {kEmbd, kKv * kDim}, ++seed);
            m.add_f32_tensor(p + "attn_q_norm.weight", {kDim}, 1.0f);
            m.add_f32_tensor(p + "attn_k_norm.weight", {kDim}, 1.0f);
            m.add_q8_0_tensor(p + "attn_output.weight", {kHead * kDim, kEmbd}, ++seed);
        }
        m.add_f32_tensor(p + "ffn_gate_inp.weight", {kEmbd, kExp}, 0.01f);
        m.add_f32_tensor(p + "ffn_gate_inp_shexp.weight", {kEmbd}, 0.01f);
        m.add_q8_0_tensor(p + "ffn_gate_shexp.weight", {kEmbd, kFfShexp}, ++seed);
        m.add_q8_0_tensor(p + "ffn_up_shexp.weight", {kEmbd, kFfShexp}, ++seed);
        m.add_q8_0_tensor(p + "ffn_down_shexp.weight", {kFfShexp, kEmbd}, ++seed);
        m.add_q8_0_tensor(p + "ffn_gate_up_exps.weight", {kEmbd, 2u * kFfExp, kExp}, ++seed);
        m.add_q8_0_tensor(p + "ffn_down_exps.weight", {kFfExp, kEmbd, kExp}, ++seed);
    }
    const std::string mp = "blk." + std::to_string(kTrunk) + ".";
    m.add_q8_0_tensor(mp + "nextn.eh_proj.weight", {2u * kEmbd, kEmbd}, ++seed);
    m.add_f32_tensor(mp + "nextn.enorm.weight", {kEmbd}, 1.0f);
    m.add_f32_tensor(mp + "nextn.hnorm.weight", {kEmbd}, 1.0f);
    m.add_f32_tensor(mp + "nextn.shared_head_norm.weight", {kEmbd}, 1.0f);
    m.write(model_path);
}

}  // namespace

namespace strata::poly {
struct ColdLutTestAccess {
    static bool trim_with_locks(Engine& eng) {
        if (!eng.cold_lut_file_backed() || !eng.bounded_pinned_) return false;
        if (eng.pinned_host_ranges_.empty() && !eng.pool_) {
            // On a low-memory test machine the automatic headroom clamp may select zero.
            // Exercise the same pin and trim paths with a single tiny synthetic expert.
            eng.cold_lut_preferred_[0] = 1;
            eng.pin_cold_buffers();
        }
        std::vector<uint8_t> locked;
        for (int il = 0; il < (int) eng.layers_.size(); ++il) {
            for (int e = 0; e < eng.n_expert_; ++e) {
                CpuExpert expert{};
                if (!eng.attach_cold_lut(il, e, expert)) return false;
                const uintptr_t p = (uintptr_t) expert.tmac_gate;
                locked.push_back(std::any_of(eng.pinned_host_ranges_.begin(), eng.pinned_host_ranges_.end(),
                    [p](const auto& r) { return p >= (uintptr_t) r.first && p - (uintptr_t) r.first < r.second; }));
            }
        }
        std::fprintf(stderr, "cold LUT fixture: %zu experts locked by the OS\n",
                     (size_t) std::count(locked.begin(), locked.end(), uint8_t(1)));
        eng.shrink_host_ram();
        return eng.cold_lut_touched_ == locked;
    }

    static bool swap_cpu_and_gpu(Engine& eng) {
        // STRATA_GPU_EXPERTS gives the fixture two slots and normally freezes them.
        // Re-enable production swaps, and force exactly one cold expert above the threshold.
        eng.opt_.expert_swaps = 16;
        eng.freeze_experts_ = false;
        eng.start_swaps();
        if (!eng.n_swap_) return false;
        std::vector<std::pair<int, int>> resident;
        int incoming_layer = -1, incoming = -1;
        for (int il = 0; il < (int) eng.layers_.size(); ++il) {
            const auto& l = eng.layers_[(size_t) il];
            if (l.trade < 0) continue;
            for (int e = 0; e < eng.n_expert_; ++e) {
                if (l.slot[(size_t) e]) {
                    if (eng.has_cold_lut(il, e)) return false;
                    resident.emplace_back(il, e);
                } else if (incoming < 0 && eng.has_cold_lut(il, e)) {
                    incoming_layer = il;
                    incoming = e;
                }
            }
        }
        if (resident.size() != 2 || incoming < 0) return false;
        eng.recent_[(size_t) incoming_layer * eng.n_expert_ + incoming] = 100.f;
        eng.follow(1);
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (!eng.stats_.swapped_experts && std::chrono::steady_clock::now() < deadline) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
            eng.follow(0);
        }
        if (!eng.stats_.swapped_experts || eng.has_cold_lut(incoming_layer, incoming)) return false;
        for (auto [il, e] : resident) {
            CpuExpert expert{};
            if (eng.attach_cold_lut(il, e, expert)) return expert.tmac_gate && expert.tmac_up && expert.tmac_down;
        }
        return false;
    }
};

struct StageNextTestAccess {
    static bool check_negative_expert_swaps_no_throw(Engine& e) {
        const int saved_swaps = e.opt_.expert_swaps;
        const int saved_cached = e.cached_;
        if (e.swap_) return false;
        e.opt_.expert_swaps = -1;
        if (e.cached_ == 0) e.cached_ = 1;
        bool ok = false;
        try {
            // Regression for #816: start_swaps() and shrink_cache() must treat expert_swaps == -1 (auto)
            // as "not yet resolved" rather than casting -1 to size_t (std::bad_array_new_length).
            e.start_swaps();
            ok = (e.swap_ == nullptr && e.n_swap_ == 0);
        } catch (...) {
            ok = false;
        }
        e.opt_.expert_swaps = saved_swaps;
        e.cached_ = saved_cached;
        return ok;
    }

    static bool check_should_load_embedded_draft() {
        using E = Engine;
        if (E::should_load_embedded_draft(/*draft=*/false, 8, false, false, 0, false, false)) return false;
        if (E::should_load_embedded_draft(/*draft=*/true, 1, false, false, 0, false, false)) return false;
        if (!E::should_load_embedded_draft(/*draft=*/true, 8, false, false, 0, false, false)) return false;
        // Solo DFlash2 skips embedded MTP.
        if (E::should_load_embedded_draft(/*draft=*/true, 8, /*ext=*/true, /*split=*/false, /*batch=*/0, false, false))
            return false;
        // --dflash2 + --batch > 0 (without hybrid_df2 or native_batch_df2) disables DFlash2 -> MUST fall back to embedded MTP.
        if (!E::should_load_embedded_draft(/*draft=*/true, 8, /*ext=*/true, /*split=*/false, /*batch=*/4, false, false,
                                           /*native_batch_df2=*/false))
            return false;
        if (!E::should_load_embedded_draft(/*draft=*/true, 8, /*ext=*/true, /*split=*/false, /*batch=*/4, false, true,
                                           /*native_batch_df2=*/false))
            return false;
        // Native CUDA batched DFlash2 (--dflash2 + --batch > 0 on Qwen4 with default batch-mtp auto/off) MUST skip
        // embedded MTP so guessing stays false and step_batch() runs instead of being bypassed.
        if (E::should_load_embedded_draft(/*draft=*/true, 8, /*ext=*/true, /*split=*/false, /*batch=*/4, false, true,
                                          /*native_batch_df2=*/true))
            return false;
        if (E::should_load_embedded_draft(/*draft=*/true, 8, /*ext=*/true, /*split=*/false, /*batch=*/4, false, false,
                                          /*native_batch_df2=*/true))
            return false;
        // --dflash2 + --layer-split disables DFlash2 -> MUST fall back to embedded MTP.
        if (!E::should_load_embedded_draft(/*draft=*/true, 8, /*ext=*/true, /*split=*/true, /*batch=*/0, false, false))
            return false;
        if (!E::should_load_embedded_draft(/*draft=*/true, 8, /*ext=*/true, /*split=*/true, /*batch=*/4, true, false))
            return false;
        // Hybrid DFlash2 under --batch > 0 keeps embedded MTP only when --batch-mtp is enabled.
        if (!E::should_load_embedded_draft(/*draft=*/true, 8, /*ext=*/true, /*split=*/false, /*batch=*/4, true, true))
            return false;
        if (E::should_load_embedded_draft(/*draft=*/true, 8, /*ext=*/true, /*split=*/false, /*batch=*/4, true, false))
            return false;
        return true;
    }

    static bool check_pre_sm80_spec_policy() {
        using E = Engine;
        // #818: Turing (sm_75, pre_sm80=true) keeps default Qwen4 mtp_window at kBlockWindow (4)
        // and disables DraftPolicy::set_all_cached(), while SM80+ / Metal / HIP / SYCL (pre_sm80=false)
        // stay unchanged at window=8 and all_cached=true.
        if (E::resolve_mtp_window(/*req=*/0, /*most=*/8, /*block=*/4, /*qwen4=*/true, /*pre_sm80=*/true) != 4)
            return false;
        if (E::resolve_mtp_window(/*req=*/0, /*most=*/8, /*block=*/4, /*qwen4=*/true, /*pre_sm80=*/false) != 8)
            return false;
        // Explicit --mtp-window / STRATA_POLY_MTP_WINDOW always wins (clamped to [1, most]) on all GPUs.
        if (E::resolve_mtp_window(/*req=*/8, /*most=*/8, /*block=*/4, /*qwen4=*/true, /*pre_sm80=*/true) != 8)
            return false;
        if (E::resolve_mtp_window(/*req=*/12, /*most=*/8, /*block=*/4, /*qwen4=*/true, /*pre_sm80=*/true) != 8)
            return false;
        if (E::resolve_mtp_window(/*req=*/4, /*most=*/8, /*block=*/4, /*qwen4=*/true, /*pre_sm80=*/false) != 4)
            return false;
        // Non-Qwen4 and narrow max window stay at min(most, block_window) on all GPUs.
        if (E::resolve_mtp_window(/*req=*/0, /*most=*/8, /*block=*/4, /*qwen4=*/false, /*pre_sm80=*/false) != 4)
            return false;
        if (E::resolve_mtp_window(/*req=*/0, /*most=*/8, /*block=*/4, /*qwen4=*/false, /*pre_sm80=*/true) != 4)
            return false;
        if (E::resolve_mtp_window(/*req=*/0, /*most=*/2, /*block=*/4, /*qwen4=*/true, /*pre_sm80=*/false) != 2)
            return false;
        // DraftPolicy all_cached gating: disabled on pre-SM80 CUDA, enabled when all experts resident on SM80+/non-CUDA.
        if (E::should_use_all_cached_policy(/*cached=*/10496, /*total=*/10496, /*pre_sm80=*/true)) return false;
        if (!E::should_use_all_cached_policy(/*cached=*/10496, /*total=*/10496, /*pre_sm80=*/false)) return false;
        if (E::should_use_all_cached_policy(/*cached=*/10000, /*total=*/10496, /*pre_sm80=*/false)) return false;
        if (E::should_use_all_cached_policy(/*cached=*/0, /*total=*/0, /*pre_sm80=*/false)) return false;
        return true;
    }

    static bool check_instant_sam15_policy() {
        using E = Engine;
        // parse_instant_sam15_env: strict {1, 2} with optional ASCII whitespace; all else fails closed to 0.
        if (E::parse_instant_sam15_env(nullptr) != 0) return false;
        if (E::parse_instant_sam15_env("") != 0) return false;
        if (E::parse_instant_sam15_env("   \t\r\n") != 0) return false;
        if (E::parse_instant_sam15_env("0") != 0) return false;
        if (E::parse_instant_sam15_env("1") != 1) return false;
        if (E::parse_instant_sam15_env("2") != 2) return false;
        if (E::parse_instant_sam15_env(" 1 ") != 1) return false;
        if (E::parse_instant_sam15_env("\t2\n") != 2) return false;
        if (E::parse_instant_sam15_env("\r 1\t\n") != 1) return false;
        if (E::parse_instant_sam15_env("-1") != 0) return false;
        if (E::parse_instant_sam15_env("3") != 0) return false;
        if (E::parse_instant_sam15_env("10") != 0) return false;
        if (E::parse_instant_sam15_env("1a") != 0) return false;
        if (E::parse_instant_sam15_env("1abc") != 0) return false;
        if (E::parse_instant_sam15_env("true") != 0) return false;
        if (E::parse_instant_sam15_env("abc") != 0) return false;

        // Greedy (temperature <= 0): always permitted regardless of mode or cache/arch state.
        for (float temp : {0.0f, -0.1f}) {
            for (int mode : {0, 1, 2, -1}) {
                if (!E::should_allow_instant_sam15(mode, temp, /*cached=*/10496, /*total=*/10496, /*pre_sm80=*/false))
                    return false;
                if (!E::should_allow_instant_sam15(mode, temp, /*cached=*/10000, /*total=*/10496, /*pre_sm80=*/true))
                    return false;
                if (!E::should_allow_instant_sam15(mode, temp, /*cached=*/0, /*total=*/0, /*pre_sm80=*/true))
                    return false;
            }
        }

        // Sampled decode (temperature > 0 or NaN):
        const float qnan = std::numeric_limits<float>::quiet_NaN();
        for (float temp : {0.6f, qnan}) {
            // Mode 0 (default): always false even when all-cached and non-pre-SM80.
            if (E::should_allow_instant_sam15(/*mode=*/0, temp, /*cached=*/10496, /*total=*/10496, /*pre_sm80=*/false))
                return false;
            // Mode 1 (opt-in all-cached non-pre-SM80): true iff cached >= total > 0 && !pre_sm80.
            if (!E::should_allow_instant_sam15(/*mode=*/1, temp, /*cached=*/10496, /*total=*/10496, /*pre_sm80=*/false))
                return false;
            if (!E::should_allow_instant_sam15(/*mode=*/1, temp, /*cached=*/10500, /*total=*/10496, /*pre_sm80=*/false))
                return false;
            if (E::should_allow_instant_sam15(/*mode=*/1, temp, /*cached=*/10000, /*total=*/10496, /*pre_sm80=*/false))
                return false;
            if (E::should_allow_instant_sam15(/*mode=*/1, temp, /*cached=*/10496, /*total=*/10496, /*pre_sm80=*/true))
                return false;
            if (E::should_allow_instant_sam15(/*mode=*/1, temp, /*cached=*/0, /*total=*/0, /*pre_sm80=*/false))
                return false;
            // Mode 2 (opt-in unconditional): always true even on partial VRAM, pre-SM80, or total == 0.
            if (!E::should_allow_instant_sam15(/*mode=*/2, temp, /*cached=*/10496, /*total=*/10496, /*pre_sm80=*/false))
                return false;
            if (!E::should_allow_instant_sam15(/*mode=*/2, temp, /*cached=*/10000, /*total=*/10496, /*pre_sm80=*/false))
                return false;
            if (!E::should_allow_instant_sam15(/*mode=*/2, temp, /*cached=*/10496, /*total=*/10496, /*pre_sm80=*/true))
                return false;
            if (!E::should_allow_instant_sam15(/*mode=*/2, temp, /*cached=*/0, /*total=*/0, /*pre_sm80=*/true))
                return false;
            // Invalid modes fail closed to false.
            for (int bad_mode : {-1, 3}) {
                if (E::should_allow_instant_sam15(bad_mode, temp, /*cached=*/10496, /*total=*/10496, /*pre_sm80=*/false))
                    return false;
            }
        }
        return true;
    }

    static bool check_wddm_prefill_kick_policy(Engine& e) {
        const bool saved_small = e.wddm_small_gpu_;
        const int saved_cached = e.cached_;
        const int saved_kick_env = e.wddm_prefill_kick_env_;
        const int total_exp = e.n_moe_ * e.n_expert_;
        bool ok = total_exp > 0;
        if (ok) {
            test::ScopedEnv kick_auto("STRATA_POLY_WDDM_PREFILL_KICK_MS", nullptr);
            e.refresh_wddm_prefill_kick_env();
            e.wddm_small_gpu_ = true;
            e.cached_ = 0;
            ok = ok && (e.wddm_prefill_kick_ms() == 4);
            e.wddm_small_gpu_ = false;
            ok = ok && (e.wddm_prefill_kick_ms() == 0);
            e.wddm_small_gpu_ = true;
            e.cached_ = total_exp;
            ok = ok && (e.wddm_prefill_kick_ms() == 0);

            {
                test::ScopedEnv kick_off("STRATA_POLY_WDDM_PREFILL_KICK_MS", "0");
#if defined(_WIN32) && !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_SYCL)
                e.refresh_wddm_prefill_kick_env();
#else
                e.wddm_prefill_kick_env_ = 0;
#endif
                e.wddm_small_gpu_ = true;
                e.cached_ = 0;
                ok = ok && (e.wddm_prefill_kick_ms() == 0);
            }
            {
                test::ScopedEnv kick_12("STRATA_POLY_WDDM_PREFILL_KICK_MS", "12");
#if defined(_WIN32) && !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_SYCL)
                e.refresh_wddm_prefill_kick_env();
#else
                e.wddm_prefill_kick_env_ = 12;
#endif
                e.wddm_small_gpu_ = false;
                e.cached_ = total_exp;
                ok = ok && (e.wddm_prefill_kick_ms() == 12);
            }
        }
        e.wddm_small_gpu_ = saved_small;
        e.cached_ = saved_cached;
        e.wddm_prefill_kick_env_ = saved_kick_env;
        return ok;
    }

    static bool check_all_cached_resize_preserves_cache(Engine& e, int32_t tok) {
        if (!e.all_cached()) return false;
        e.reset();
        e.eval(&tok, 1, true);
        std::vector<float> ref(e.logits(), e.logits() + e.n_vocab());
        const uint8_t* const exp_before = e.exp_;
        const auto pieces_before = e.arena_.pieces;
        const size_t budget_before = e.budget_;
        const int orig_reserve = e.reserve_mib();
        const int64_t post_mib = (int64_t) (e.post_cache_vram_breakdown().total() >> 20);
        const int64_t free_before = e.vram_free_mib();
        const bool roomy = free_before >= 512 + post_mib + 64;

        // Clear slots_table_dirty_ before resize_cache(): the slow path unconditionally sets it to true.
        e.slots_table_dirty_ = false;
        e.resize_cache(512);
        if (!e.all_cached()) return false;
#if !defined(STRATA_GPU_METAL)
        const size_t budget_512 = e.budget_;
        if (roomy) {
            if (exp_before == nullptr || e.exp_ != exp_before) return false;
            if (e.slots_table_dirty_) return false;
            if (e.vmm_ && e.arena_.pieces != pieces_before) return false;
            if (e.reserve_mib() != 512) return false;
            if (e.vmm_ && !e.pool_on_ && budget_before > 0) {
                if (!(budget_512 >= e.arena_.mapped && budget_512 < budget_before)) return false;
            }
        }
#else
        (void) roomy;
        (void) exp_before;
        (void) pieces_before;
        (void) budget_before;
#endif
        e.resize_cache(-1);
        if (!e.all_cached()) return false;
#if !defined(STRATA_GPU_METAL)
        if (roomy) {
            if (e.exp_ != exp_before) return false;
            if (e.slots_table_dirty_) return false;
            if (e.vmm_ && e.arena_.pieces != pieces_before) return false;
            if (e.reserve_mib() != orig_reserve) return false;
            if (e.vmm_ && !e.pool_on_ && budget_before > 0) {
                if (!(e.budget_ >= e.arena_.mapped && e.budget_ > budget_512)) return false;
            }
        }
#else
        (void) orig_reserve;
#endif
        e.reset();
        e.eval(&tok, 1, true);
        const float* got = e.logits();
        for (int i = 0; i < e.n_vocab(); ++i) {
            if (!(std::fabs(got[i] - ref[(size_t) i]) <= 1e-5f)) return false;
        }
        return cudaGetLastError() == cudaSuccess;
    }

    static bool check_all_cached_skips_swap_ranker(Engine& e, int32_t tok) {
        if (!e.all_cached() || e.opt_.expert_swaps <= 0) return false;
        if (e.swap_ != nullptr || e.n_swap_ != 0) return false;
        e.reset();
        e.eval(&tok, 1, true);
        e.follow(1);
        if (e.swap_ != nullptr || e.n_swap_ != 0 || e.async_rank_misses_ != 0) return false;

        // Simulate an engine that started swaps while partial and later reached all_cached() with empty refill_:
        // follow(1) must return early without incrementing async_rank_misses_ or dispatching swaps.
        const int saved_cached = e.cached_;
        if (saved_cached <= 1) return false;
        e.cached_ = saved_cached - 1;
        e.start_swaps();
        const bool started = (e.swap_ != nullptr && e.n_swap_ > 0);
        e.cached_ = saved_cached;
        if (!started || !e.all_cached() || !e.refill_.empty()) return false;
        const int64_t misses_before = e.async_rank_misses_;
        const int64_t swaps_before = e.stats_.swapped_experts;
        e.follow(1);
        e.follow(1);
        return e.async_rank_misses_ == misses_before && e.stats_.swapped_experts == swaps_before &&
               !e.swaps_in_flight() && cudaGetLastError() == cudaSuccess;
    }

    static bool check_grow_cache_starts_swaps_after_full_evict(Engine& e) {
        if (!e.all_cached() || e.opt_.expert_swaps <= 0 || e.swap_ != nullptr || e.n_swap_ != 0) return false;
        if (!e.vmm_ || !e.exp_ || e.arena_.mapped == 0 || e.total_experts() < 2) return true;
        size_t one_slot = 0;
        for (const auto& L : e.layers_) {
            if (L.trade >= 0 && L.slot_bytes > 0) {
                one_slot = L.slot_bytes;
                break;
            }
        }
        const size_t full_mapped = e.arena_.mapped;
        if (one_slot == 0 || full_mapped <= kTail + one_slot + 256) return true;
        // Evict all experts (cached_ == 0 -> shrink_cache() keeps swap_ == nullptr).
        e.shrink_cache(full_mapped);
        if (e.cached_ != 0 || e.swap_ != nullptr || e.n_swap_ != 0) return false;
        // Leave room for exactly 1 expert in arena_ so grow_cache() refills partially and must start swaps.
        e.exp_at_ = (full_mapped - kTail - one_slot) & ~size_t(255);
        const int added = e.grow_cache(full_mapped);
        return added == 1 && e.cached_ == 1 && !e.all_cached() && e.swap_ != nullptr && e.n_swap_ > 0 &&
               cudaGetLastError() == cudaSuccess;
    }

    static size_t cold_pool_readers(const Engine& e) { return e.pool_threads_.size(); }
#ifdef _WIN32
    static bool check_soft_budget(Engine& e) {
        if (!e.soft_mmap_ || e.pool_ || e.pool_bytes_ || !e.pool_threads_.empty()) return false;
        if (e.mapper_.joinable()) e.mapper_.join();
        // Pick an interior page in a hot and a cold expert. QueryWorkingSetEx only inspects residency.
        SYSTEM_INFO sys{};
        GetSystemInfo(&sys);
        const size_t page = sys.dwPageSize;
        const uint8_t* pages[2]{};
        for (size_t il = 0; il < e.layers_.size(); ++il) {
            const Layer& l = e.layers_[il];
            if (!l.moe || l.d_bytes < 2 * page) continue;
            for (size_t ex = 0; ex < (size_t) e.n_expert_; ++ex) {
                if (l.slot[ex]) continue;
                if (!e.mapped_expert((int) il, ex)) return false;
                pages[e.kept_[il * (size_t) e.n_expert_ + ex]] = l.exp_down + ex * l.d_bytes + page;
            }
        }
        if (!pages[0] || !pages[1]) return false;
        auto resident = [](const uint8_t* p) {
            PSAPI_WORKING_SET_EX_INFORMATION info{};
            info.VirtualAddress = (void*) p;
            return QueryWorkingSetEx(GetCurrentProcess(), &info, sizeof(info)) && info.VirtualAttributes.Valid;
        };
        for (const uint8_t* p : pages) (void) *static_cast<const volatile uint8_t*>(p);
        e.trim();
        if (resident(pages[0]) || !resident(pages[1])) return false;
        (void) *static_cast<const volatile uint8_t*>(pages[0]);
        e.set_host_min_free_bytes(1);
        e.trim_soft_budget(UINT64_MAX);   // prefill wants more room, but the floor itself is satisfied
        if (resident(pages[0]) || !resident(pages[1])) return false;
        const auto kept = e.kept_;
        e.set_host_min_free_bytes(UINT64_MAX);
        for (int pass = 0; pass < 2; ++pass) {
            for (const uint8_t* p : pages) (void) *static_cast<const volatile uint8_t*>(p);
            e.shrink_host_ram();
            if (resident(pages[0]) || resident(pages[1]) || e.kept_ != kept) return false;
        }
        return true;
    }
#endif
    static size_t next_pin_bytes(const Engine& e) { return e.next_pin_bytes_; }
    static bool pin_freed(const Engine& e) {
        return e.next_pin_bytes_ == 0 && e.next_pin_[0] == nullptr && e.next_pin_[1] == nullptr;
    }
    static bool clean_after_read(const Engine& e) {
        return !e.next_read_ && e.next_up_il_ == -1 && e.next_il_[0] == -1 && e.next_il_[1] == -1 &&
               !e.next_th_[0].joinable() && !e.next_th_[1].joinable();
    }
    static bool start_gather(Engine& e, int b, int il) {
        if (il < 0 || il >= (int) e.layers_.size() || !e.next_pin_[b]) return false;
        Layer& L = e.layers_[(size_t) il];
        e.plan_ahead(L, il);
        if (L.ahead.empty()) return false;
        e.next_join(b);
        e.next_ex_[b].assign(L.ahead.begin(), L.ahead.end());
        e.next_gather(b, il);
        return e.next_il_[b] == il;
    }
    static bool test_drop_invalidates_gather(Engine& e, int j) {
        const int b = j & 1;
        if (!start_gather(e, b, j)) return false;
        e.drop_ring_next();
        return e.next_il_[b] == -1 && e.next_ex_[b].empty() && !e.next_th_[b].joinable() && e.next_up_il_ == -1;
    }
    static bool test_shrink_oob_guard(Engine& e, int il, int j) {
        const int b = j & 1;
        if (!start_gather(e, b, j)) return false;
        e.next_join(b);
        if (!e.next_ok_[b] || e.next_ex_[b].empty()) return false;
        const size_t saved = e.stage_bytes_;
        e.stage_bytes_ = 1;  // strictly smaller than down_at + m * LJ.d_bytes + kTail
        e.next_copy(il, j);
        e.stage_bytes_ = saved;
        return e.next_il_[b] == -1 && e.next_ex_[b].empty() && e.next_up_il_ == -1 &&
               cudaGetLastError() == cudaSuccess;
    }
    // #507/#573 regression: when async loan return finishes transitioning !all_cached() -> all_cached(),
    // slots_table_dirty_ MUST be set so card_moe() refreshes d_slots_ instead of keeping stale nullptr slots.
    static bool test_async_loan_all_cached_dirty(Engine& e, int32_t tok, const std::vector<float>& ref_logits) {
#if defined(STRATA_GPU_METAL)
        (void) e; (void) tok; (void) ref_logits;
        return true;
#else
        if (!e.all_cached() || !e.d_slots_ || !e.up_) return false;
        int il = -1;
        for (int l = e.lo_; l < e.hi_; ++l) {
            if (e.layers_[(size_t) l].moe) { il = l; break; }
        }
        if (il < 0) return false;
        Layer& L = e.layers_[(size_t) il];
        const size_t ne = (size_t) e.n_expert_;
        std::vector<Engine::LoanEntry> entries;
        entries.reserve(ne);
        if (e.coming_.size() < e.layers_.size() * ne) e.coming_.assign(e.layers_.size() * ne, 0);
        for (int ex = 0; ex < e.n_expert_; ++ex) {
            uint8_t* slot = L.slot[(size_t) ex];
            if (!slot) return false;
            entries.push_back({il, ex, slot, e.mirror(il, ex)});
            L.slot[(size_t) ex] = nullptr;
            e.coming_[(size_t) il * ne + (size_t) ex] = 1;
            --e.cached_;
        }
        e.slots_table_dirty_ = true;
        // Run card_moe(1) while !all_cached() (temporarily clearing started_all_cached_ and card_far_ so bell_on(1)
        // is true ONLY for the slot table upload, without launching any doorbell kernel) so d_slots_ gets nullptr
        // for layer `il` and slots_table_dirty_ clears to false.
        if (!e.h_bell_) return false;
        const bool prev_started = e.started_all_cached_;
        const bool prev_far = e.card_far_;
        e.started_all_cached_ = false;
        e.card_far_ = false;
        const bool uploaded_partial = e.card_moe(1);
        e.started_all_cached_ = prev_started;
        e.card_far_ = prev_far;
        if (!uploaded_partial || e.slots_table_dirty_) return false;
        // Return all evicted experts via async loan return -> transitions back to all_cached().
        e.begin_async_loan_return(std::move(entries));
        e.finish_async_loan_return(true);
        if (!e.all_cached() || !e.slots_table_dirty_) return false;
        // Now card_moe(1) MUST refresh d_slots_ (non-null pointers) and eval() must match ref_logits bit-exact.
        if (!e.card_moe(1)) return false;
        std::vector<void*> dev_slots(ne, nullptr);
        if (cudaMemcpy(dev_slots.data(), e.d_slots_ + (size_t) il * ne, ne * sizeof(void*),
                       cudaMemcpyDeviceToHost) != cudaSuccess)
            return false;
        for (size_t ex = 0; ex < ne; ++ex)
            if (dev_slots[ex] != L.slot[ex] || dev_slots[ex] == nullptr) return false;
        e.reset();
        e.eval(&tok, 1, true);
        std::vector<float> got(e.logits(), e.logits() + e.n_vocab());
        return cudaGetLastError() == cudaSuccess && got == ref_logits;
#endif
    }
    // #573-B regression: CUDA_LAUNCH_BLOCKING=1 must disable GPU doorbell allocation and bell_on().
    static bool test_launch_blocking_disables_bell(const Engine& e) {
#if defined(STRATA_GPU_METAL)
        (void) e;
        return true;
#else
        return !e.h_bell_ && !e.bell_on(1);
#endif
    }
    static bool bell_thread_enabled(const Engine& e) {
#if defined(STRATA_GPU_METAL)
        (void) e;
        return false;
#else
        return e.bell_thread_;
#endif
    }
    static bool bell_thread_used(const Engine& e) {
#if defined(STRATA_GPU_METAL)
        (void) e;
        return false;
#else
        return e.bell_aside_ != nullptr;
#endif
    }
    // #800 regression:
    //   1) Options::host_min_free_bytes propagates into Engine::host_min_free_bytes_ at open().
    //   2) shrink_host_ram(SIZE_MAX) skips experts backed by pinned mirror_of_ and initializes host_dropped_
    //      on the emergency path so consecutive calls return 0 instead of repeating false releases.
    static bool test_host_min_free_and_shrink_idempotent(Engine& e, uint64_t expected_floor) {
        if (e.host_min_free_bytes_ != expected_floor) return false;
        int il = -1;
        for (int l = e.lo_; l < e.hi_; ++l) {
            if (e.layers_[(size_t) l].moe && e.n_expert_ >= 2) { il = l; break; }
        }
        if (il < 0) return false;
        Layer& L = e.layers_[(size_t) il];
        const size_t ne = (size_t) e.n_expert_;
        const size_t total = e.layers_.size() * ne;

        // Save state we temporarily adjust.
        uint8_t* saved_s0 = L.slot[0];
        uint8_t* saved_s1 = L.slot[1];
        const auto saved_mirror = e.mirror_of_;
        const auto saved_dropped = e.host_dropped_;
        const bool saved_pages_dropped = e.host_pages_dropped_;
        const bool saved_soft = e.soft_mmap_;
        const bool saved_bp = e.bounded_pinned_;
        const auto saved_kept = e.kept_;

        uint8_t dummy_mirror_byte = 0;
        L.slot[0] = nullptr;
        L.slot[1] = nullptr;
        e.soft_mmap_ = false;
        e.bounded_pinned_ = false;
        e.kept_.clear();
        e.host_dropped_.clear();
        e.host_pages_dropped_ = false;
        e.mirror_of_.assign(total, nullptr);
        // Expert 1 is in pinned mirror_of_; expert 0 is not.
        e.mirror_of_[(size_t) il * ne + 1] = &dummy_mirror_byte;

        const size_t one_expert_bytes = L.gu_stride + (L.gu_stride == L.gu_bytes ? L.u_stride : 0) + L.d_bytes;
        const size_t first = e.shrink_host_ram(SIZE_MAX);
        const size_t second = e.shrink_host_ram(SIZE_MAX);
        const bool dropped_marked =
            e.host_dropped_.size() == total && e.host_dropped_[(size_t) il * ne + 0] == 1 &&
            e.host_dropped_[(size_t) il * ne + 1] == 0;

        // Restore cleanly.
        L.slot[0] = saved_s0;
        L.slot[1] = saved_s1;
        e.mirror_of_ = saved_mirror;
        e.host_dropped_ = saved_dropped;
        e.host_pages_dropped_ = saved_pages_dropped;
        e.soft_mmap_ = saved_soft;
        e.bounded_pinned_ = saved_bp;
        e.kept_ = saved_kept;

        return first == one_expert_bytes && second == 0 && dropped_marked;
    }

    // #573 regression 1: mirror_give() must drain st_ and swap_st_ (in addition to up_) before returning a pinned
    // mirror buffer to mirror_spare_, preventing host-side overwrite / reuse WAR races.
    static bool test_mirror_give_war_sync(Engine& e) {
#if defined(STRATA_GPU_METAL)
        (void) e;
        return true;
#else
        int il = -1;
        for (int l = e.lo_; l < e.hi_; ++l) {
            if (e.layers_[(size_t) l].moe && e.layers_[(size_t) l].trade >= 0 && e.n_expert_ >= 1) { il = l; break; }
        }
        if (il < 0 || !e.st_) return false;
        const int c = e.layers_[(size_t) il].trade;
        const size_t ne = (size_t) e.n_expert_;
        const size_t total = e.layers_.size() * ne;
        constexpr size_t kCopyBytes = size_t(1) << 20;

        uint8_t* h_mir = nullptr;
        uint8_t* d_st = nullptr;
        uint8_t* d_swap = nullptr;
        cudaEvent_t ev_st = nullptr;
        cudaEvent_t ev_swap = nullptr;
        cudaStream_t temp_swap_st = nullptr;

        const auto saved_mirror_of = e.mirror_of_;
        const auto saved_mirror_spare = e.mirror_spare_;
        void* const saved_swap_st = e.swap_st_;

        bool ok = false;
        do {
            if (cudaMallocHost((void**) &h_mir, kCopyBytes) != cudaSuccess) break;
            if (cudaMalloc((void**) &d_st, kCopyBytes) != cudaSuccess) break;
            if (cudaMalloc((void**) &d_swap, kCopyBytes) != cudaSuccess) break;
            if (cudaEventCreateWithFlags(&ev_st, cudaEventDisableTiming) != cudaSuccess) break;
            if (cudaEventCreateWithFlags(&ev_swap, cudaEventDisableTiming) != cudaSuccess) break;
            if (!e.swap_st_) {
                if (cudaStreamCreateWithFlags(&temp_swap_st, cudaStreamNonBlocking) != cudaSuccess) break;
                e.swap_st_ = temp_swap_st;
            }

            std::memset(h_mir, 0x55, kCopyBytes);
            e.mirror_of_.assign(total, nullptr);
            if (e.mirror_spare_.size() <= (size_t) c) e.mirror_spare_.resize((size_t) c + 1);
            const size_t spare_before = e.mirror_spare_[(size_t) c].size();
            e.mirror_of_[(size_t) il * ne + 0] = h_mir;

            // Queue back-to-back async reads of h_mir on BOTH st_ and swap_st_.
            bool queued = true;
            for (int r = 0; r < 64; ++r) {
                if (cudaMemcpyAsync(d_st, h_mir, kCopyBytes, cudaMemcpyHostToDevice, (cudaStream_t) e.st_) != cudaSuccess ||
                    cudaMemcpyAsync(d_swap, h_mir, kCopyBytes, cudaMemcpyHostToDevice, (cudaStream_t) e.swap_st_) != cudaSuccess) {
                    queued = false;
                    break;
                }
            }
            if (!queued) break;
            if (cudaEventRecord(ev_st, (cudaStream_t) e.st_) != cudaSuccess) break;
            if (cudaEventRecord(ev_swap, (cudaStream_t) e.swap_st_) != cudaSuccess) break;

            // mirror_give() must synchronously drain st_, up_, and swap_st_ before releasing h_mir.
            e.mirror_give(il, 0);

            const bool st_done = (cudaEventQuery(ev_st) == cudaSuccess);
            const bool swap_done = (cudaEventQuery(ev_swap) == cudaSuccess);
            const bool returned = (e.mirror_of_[(size_t) il * ne + 0] == nullptr) &&
                                  (e.mirror_spare_[(size_t) c].size() == spare_before + 1) &&
                                  (e.mirror_spare_[(size_t) c].back() == h_mir);

            // Immediately clobber h_mir after mirror_give(); device buffers must still hold 0x55 (no WAR race).
            std::memset(h_mir, 0xAA, kCopyBytes);
            std::vector<uint8_t> check_st(kCopyBytes, 0), check_swap(kCopyBytes, 0);
            const bool rb_ok =
                cudaMemcpy(check_st.data(), d_st, kCopyBytes, cudaMemcpyDeviceToHost) == cudaSuccess &&
                cudaMemcpy(check_swap.data(), d_swap, kCopyBytes, cudaMemcpyDeviceToHost) == cudaSuccess;
            bool bytes_ok = rb_ok;
            for (size_t i = 0; bytes_ok && i < kCopyBytes; i += 4096) {
                if (check_st[i] != 0x55 || check_swap[i] != 0x55) bytes_ok = false;
            }
            ok = st_done && swap_done && returned && bytes_ok && (cudaGetLastError() == cudaSuccess);
        } while (false);

        e.swap_st_ = saved_swap_st;
        e.mirror_of_ = saved_mirror_of;
        e.mirror_spare_ = saved_mirror_spare;
        if (temp_swap_st) {
            cudaStreamSynchronize(temp_swap_st);
            cudaStreamDestroy(temp_swap_st);
        }
        if (ev_st) cudaEventDestroy(ev_st);
        if (ev_swap) cudaEventDestroy(ev_swap);
        if (d_st) cudaFree(d_st);
        if (d_swap) cudaFree(d_swap);
        if (h_mir) cudaFreeHost(h_mir);
        return ok;
#endif
    }

    // #573 regression 3: follow() dispatch_pair must record s->freed on st_ and set s->wait_freed even when
    // card_far_ == false (and no mirror spare), preventing swap_st_ H2D from overwriting an evicted slot while
    // st_ still has in-flight reads from it.
    static bool test_follow_slot_freed_event_card_far_false(Engine& e) {
#if defined(STRATA_GPU_METAL)
        (void) e;
        return true;
#else
        // Unfreeze STRATA_GPU_EXPERTS cap (which sets freeze_experts_=true and opt_.expert_swaps=0 at load)
        // and force card_far_ = false + empty mirror_of_ so follow() dispatches a real swap.
        e.freeze_experts_ = false;
        if (e.opt_.expert_swaps <= 0) e.opt_.expert_swaps = 2;
        if (!e.swap_) e.start_swaps();
        if (!e.swap_ || e.n_swap_ <= 0 || !e.st_ || !e.swap_st_ || e.all_cached()) return false;
        int il = -1, out_e = -1, in_e = -1;
        for (int l = e.lo_; l < e.hi_ && il < 0; ++l) {
            const Layer& L = e.layers_[(size_t) l];
            if (!L.moe || L.trade < 0 || L.slot_bytes == 0) continue;
            int r = -1, u = -1;
            for (int ex = 0; ex < e.n_expert_; ++ex) {
                if (L.slot[(size_t) ex] && r < 0) r = ex;
                if (!L.slot[(size_t) ex] && u < 0) u = ex;
            }
            if (r >= 0 && u >= 0) { il = l; out_e = r; in_e = u; }
        }
        if (il < 0) return false;
        Layer& L = e.layers_[(size_t) il];
        const size_t ne = (size_t) e.n_expert_;
        const size_t sb = L.slot_bytes;
        uint8_t* const orig_slot = L.slot[(size_t) out_e];

        e.card_far_ = false;
        e.mirror_of_.clear();
        e.async_swap_ = false;
        e.recent_.assign(e.layers_.size() * ne, 0.f);
        e.use_.assign(e.layers_.size() * ne, 0);
        if (!e.prior_.empty()) e.prior_.assign(e.layers_.size() * ne, 0);
        e.coming_.assign(e.layers_.size() * ne, 0);
        // Make (il, out_e) the unique coldest resident expert and (il, in_e) the unique hot unresident expert.
        for (size_t l = 0; l < e.layers_.size(); ++l) {
            const Layer& LL = e.layers_[l];
            if (LL.trade < 0) continue;
            for (size_t ex = 0; ex < ne; ++ex)
                if (LL.slot[ex]) e.recent_[l * ne + ex] = 50.f;
        }
        e.recent_[(size_t) il * ne + (size_t) in_e] = 1000.f;
        e.recent_[(size_t) il * ne + (size_t) out_e] = 0.f;

        uint8_t* d_verify = nullptr;
        uint8_t* d_busy_a = nullptr;
        uint8_t* d_busy_b = nullptr;
        constexpr size_t kBusyBytes = size_t(4) << 20;
        bool ok = false;
        do {
            if (cudaMalloc((void**) &d_verify, sb) != cudaSuccess) break;
            if (cudaMalloc((void**) &d_busy_a, kBusyBytes) != cudaSuccess) break;
            if (cudaMalloc((void**) &d_busy_b, kBusyBytes) != cudaSuccess) break;

            // Fill evicted slot with 0x5A before queuing work on st_.
            if (cudaMemsetAsync(orig_slot, 0x5A, sb, (cudaStream_t) e.st_) != cudaSuccess) break;
            if (cudaStreamSynchronize((cudaStream_t) e.st_) != cudaSuccess) break;

            // Busy-pad st_ then read orig_slot into d_verify on st_.
            for (int r = 0; r < 64; ++r) {
                if (cudaMemcpyAsync(d_busy_b, d_busy_a, kBusyBytes, cudaMemcpyDeviceToDevice, (cudaStream_t) e.st_) != cudaSuccess)
                    break;
            }
            if (cudaMemcpyAsync(d_verify, orig_slot, sb, cudaMemcpyDeviceToDevice, (cudaStream_t) e.st_) != cudaSuccess) break;

            // Evict out_e and schedule H2D of in_e into orig_slot on swap_st_ while st_ is still busy.
            e.follow(1);
            if (L.slot[(size_t) out_e] != nullptr) break;  // must have dispatched the swap

            // Drain both streams and complete the swap.
            if (cudaStreamSynchronize((cudaStream_t) e.st_) != cudaSuccess) break;
            for (int tries = 0; tries < 500 && e.swaps_in_flight(); ++tries) {
                e.follow(0);
                std::this_thread::sleep_for(std::chrono::milliseconds(2));
            }
            e.follow(0);

            std::vector<uint8_t> got_verify(sb, 0);
            if (cudaMemcpy(got_verify.data(), d_verify, sb, cudaMemcpyDeviceToHost) != cudaSuccess) break;
            bool verify_intact = true;
            for (size_t i = 0; i < sb; ++i) {
                if (got_verify[i] != 0x5A) { verify_intact = false; break; }
            }
            ok = verify_intact && (L.slot[(size_t) in_e] == orig_slot) && (cudaGetLastError() == cudaSuccess);
        } while (false);

        if (d_verify) cudaFree(d_verify);
        if (d_busy_a) cudaFree(d_busy_a);
        if (d_busy_b) cudaFree(d_busy_b);
        return ok;
#endif
    }
};

struct Qwen4RaceTestAccess {
    // #573 regression 2: Qwen4::ple() records ev_ple_used_ on st_ and prepare_ple(async_stream=true) waits on it
    // on ple_stream_ before overwriting ple_emb_ / d_ple_ctx_, matching synchronous execution bit-exact.
    static bool test_ple_async_war_event(Qwen4& q_async, Qwen4& q_sync) {
        if (!q_async.has_ple_ || !q_async.ev_ple_used_ || !q_async.ple_stream_) return false;
        if (!q_sync.has_ple_) return false;
        // Disable async ple_stream_ on the reference instance to force synchronous st_ uploads.
        void* const saved_sync_stream = q_sync.ple_stream_;
        q_sync.ple_stream_ = nullptr;

        std::vector<int32_t> chunk(32);
        bool ok = true;
        for (int c = 0; c < 4 && ok; ++c) {
            for (int i = 0; i < 32; ++i) chunk[(size_t) i] = (int32_t) ((c * 31 + i * 7 + 1) % 64);
            q_async.eval(chunk.data(), 32, true);
            q_sync.eval(chunk.data(), 32, true);
            if (!q_async.ple_used_recorded_) ok = false;
            const int V = q_async.n_vocab();
            for (int v = 0; ok && v < V; ++v) {
                if (q_async.logits()[v] != q_sync.logits()[v]) ok = false;
            }
        }
        // Verify graph-launch -> next async prepare_ple() transition also records ev_ple_used_ on st_ and clears flag.
        if (ok) {
            q_async.on_graph_launch();
            if (!q_async.ple_graph_used_) ok = false;
            q_async.prepare_ple(chunk.data(), 32, /*async_stream=*/true, /*direct_metal=*/false, /*upload_gpu=*/true);
            if (q_async.ple_graph_used_ || !q_async.ple_used_recorded_) ok = false;
            if (cudaStreamSynchronize((cudaStream_t) q_async.ple_stream_) != cudaSuccess) ok = false;
        }
        q_sync.ple_stream_ = saved_sync_stream;
        return ok && cudaGetLastError() == cudaSuccess;
    }
};
}  // namespace strata::poly

int main() {
    // 1. Cross-TU ABI layout parity & mismatch detection (#439, #448, #492).
    {
        Options o;
        expect(o.batch == 0 && o.kv_format == KvFmt::kFp16 && o.draft && !o.basinkv &&
               o.dmtp_dir.empty() && o.dmtp_weights.empty() && o.dmtp_full_window == -1 && o.dmtp_conf_cut < 0.f &&
               o.dflash2_conf_cut == -2.f,
               "Options defaults: batch=0, kv=fp16, draft=true, basinkv=false, dmtp=off, dflash2_conf_cut=-2");
        {
            bool valid = false;
            expect(parse_df2_conf_cut_env(nullptr, &valid) == 0.f && valid &&
                   parse_df2_conf_cut_env("", &valid) == 0.f && valid &&
                   parse_df2_conf_cut_env("off", &valid) == 0.f && valid &&
                   parse_df2_conf_cut_env("0", &valid) == 0.f && valid &&
                   parse_df2_conf_cut_env("auto", &valid) == -1.f && valid &&
                   parse_df2_conf_cut_env("ON", &valid) == -1.f && valid &&
                   std::fabs(parse_df2_conf_cut_env("0.55", &valid) - 0.55f) < 1e-6f && valid &&
                   parse_df2_conf_cut_env("-0.1", &valid) == 0.f && !valid &&
                   parse_df2_conf_cut_env("1.5", &valid) == 0.f && !valid &&
                   parse_df2_conf_cut_env("invalid", &valid) == 0.f && !valid,
                   "parse_df2_conf_cut_env handles default-off, auto, float, and invalid values");
            expect(std::fabs(resolve_df2_conf_cut_auto(10, false) - 0.55f) < 1e-6f &&
                   std::fabs(resolve_df2_conf_cut_auto(20, true) - 0.50f) < 1e-6f &&
                   std::fabs(resolve_df2_conf_cut_auto(32, true) - 0.35f) < 1e-6f &&
                   resolve_df2_conf_cut_auto(64, true) == 0.f &&
                   resolve_df2_conf_cut_auto(0, true) == 0.f,
                   "resolve_df2_conf_cut_auto maps partial-cache and GPU core tiers cleanly");
            Qwen4 eng;
            {
                ScopedEnv sc("STRATA_POLY_DF2_CONF_CUT", nullptr);
                expect(eng.effective_dflash2_conf_cut() == 0.f,
                       "effective_dflash2_conf_cut defaults OFF when CLI and env are unset");
            }
            {
                ScopedEnv sc("STRATA_POLY_DF2_CONF_CUT", "0.50");
                expect(std::fabs(eng.effective_dflash2_conf_cut() - 0.50f) < 1e-6f,
                       "effective_dflash2_conf_cut honors STRATA_POLY_DF2_CONF_CUT float");
            }
            {
                ScopedEnv sc("STRATA_POLY_DF2_CONF_CUT", "bad_val");
                expect(eng.effective_dflash2_conf_cut() == 0.f,
                       "effective_dflash2_conf_cut fails closed to 0.f on invalid env");
            }
        }
        bool ok = true;
        try {
            check_options_abi(o, "poly_regression_test");
        } catch (const std::exception& e) {
            std::fprintf(stderr, "  unexpected ABI error: %s\n", e.what());
            ok = false;
        }
        expect(ok, "check_options_abi matches engine.cpp");

        // Simulate the exact +0x58 shifted layout seen in the corrupted v0.2.20-poly.10 incremental binary.
        PolyOptionsAbiLayout shifted = poly_options_abi_layout(o);
        shifted.batch_off -= 0x58;
        bool caught = false;
        try {
            verify_poly_options_abi<sizeof(Options), kPolyEngineAbiRev>(shifted, "stale_inkling2_sim");
        } catch (const std::logic_error& e) {
            caught = std::string(e.what()).find("ABI mismatch") != std::string::npos;
        }
        expect(caught, "verify_poly_options_abi rejects shifted Options offsets");
    }

    // 1b. Balanced Metal external reserve deduction under <= 24 GiB small_cap (VRAM <base+elastic> and bare VRAM).
    {
        constexpr size_t MiB = size_t(1) << 20;
        constexpr size_t cap_16g = size_t(7864) * MiB;
        constexpr size_t cap_24g = size_t(11796) * MiB;
        constexpr size_t host_res_16g = size_t(1536) * MiB;

        Qwen4 eng;
        // Default startup (asked_reserve_mib_ = -1 -> base 256 MiB): zero external reserve.
        MetalElasticReserveTestAccess::set_reserves(eng, -1, -1);
        size_t ext = MetalElasticReserveTestAccess::external_reserve_bytes(eng);
        expect(ext == 0 &&
               MetalElasticReserveTestAccess::effective_small_cap(cap_16g, ext) == cap_16g &&
               MetalElasticReserveTestAccess::effective_host_reserve(host_res_16g, ext) == host_res_16g,
               "metal_external_reserve_bytes is 0 at default startup (-1)");

        // Elastic vision asks VRAM 1280 (base 256 + 1024 MiB) -> eff_small_cap drops by 1024 MiB,
        // <= 24 GiB host_reserve stays un-inflated (no double-deduction), > 24 GiB pre-launch adds 1024 MiB.
        MetalElasticReserveTestAccess::apply_vram_command(eng, 1280);
        ext = MetalElasticReserveTestAccess::external_reserve_bytes(eng);
        expect(ext == size_t(1024) * MiB &&
               MetalElasticReserveTestAccess::effective_small_cap(cap_16g, ext) == cap_16g - size_t(1024) * MiB &&
               MetalElasticReserveTestAccess::effective_small_cap(cap_24g, ext) == cap_24g - size_t(1024) * MiB &&
               MetalElasticReserveTestAccess::effective_host_reserve(host_res_16g, ext, cap_16g, false) == host_res_16g &&
               MetalElasticReserveTestAccess::effective_host_reserve(host_res_16g, ext, SIZE_MAX, false) == host_res_16g + size_t(1024) * MiB &&
               MetalElasticReserveTestAccess::effective_host_reserve(host_res_16g, ext, SIZE_MAX, true) == host_res_16g,
               "metal_external_reserve_bytes deducts 1024 MiB from small_cap without double-deducting <=24 GiB or runtime host_reserve");

        // Bare VRAM (-1) restores opt_.vram_reserve_mib = asked_reserve_mib_ -> ext returns to 0 and small_cap restores.
        MetalElasticReserveTestAccess::apply_vram_command(eng, -1);
        ext = MetalElasticReserveTestAccess::external_reserve_bytes(eng);
        expect(ext == 0 &&
               MetalElasticReserveTestAccess::effective_small_cap(cap_16g, ext) == cap_16g &&
               MetalElasticReserveTestAccess::effective_host_reserve(host_res_16g, ext) == host_res_16g,
               "bare VRAM resets external reserve to 0 and restores small_cap");

        // Explicit startup reserve (512 MiB): base is 512 MiB; VRAM 1536 deducts 1024 MiB; bare VRAM restores to 512 (ext == 0).
        MetalElasticReserveTestAccess::set_reserves(eng, 512, 512);
        const size_t ext_start_512 = MetalElasticReserveTestAccess::external_reserve_bytes(eng);
        MetalElasticReserveTestAccess::apply_vram_command(eng, 1536);
        const size_t ext_active_512 = MetalElasticReserveTestAccess::external_reserve_bytes(eng);
        MetalElasticReserveTestAccess::apply_vram_command(eng, -1);
        const size_t ext_restored_512 = MetalElasticReserveTestAccess::external_reserve_bytes(eng);
        expect(ext_start_512 == 0 && ext_active_512 == size_t(1024) * MiB && ext_restored_512 == 0,
               "explicit --vram-reserve-mib 512 keeps base=512, deducts delta on VRAM 1536, restores on bare VRAM");

        // Sub-256 startup reserve (0 or 128 MiB) floors base at 256 MiB; > 24 GiB SIZE_MAX stays uncapped; huge ext floors at 0.
        MetalElasticReserveTestAccess::set_reserves(eng, 0, 0);
        const size_t ext_zero_start = MetalElasticReserveTestAccess::external_reserve_bytes(eng);
        MetalElasticReserveTestAccess::apply_vram_command(eng, 1280);
        const size_t ext_zero_active = MetalElasticReserveTestAccess::external_reserve_bytes(eng);
        expect(ext_zero_start == 0 && ext_zero_active == size_t(1024) * MiB &&
               MetalElasticReserveTestAccess::effective_small_cap(SIZE_MAX, ext_zero_active) == SIZE_MAX &&
               MetalElasticReserveTestAccess::effective_small_cap(size_t(512) * MiB, size_t(1024) * MiB) == 0 &&
               MetalElasticReserveTestAccess::effective_host_reserve(SIZE_MAX - 1024, 4096) == SIZE_MAX,
               "metal external reserve handles sub-256 floor, uncapped >24 GiB Macs, zero floor, and overflow saturation");
    }

    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev <= 0) {
        std::printf("no GPU device; skipping GPU regression checks (%d host checks, %d failed)\n", checks, failed);
        return failed ? 1 : 77;
    }

    TempDir tmp;
    const fs::path gemma_path = tmp.path / "gemma4.gguf";
    const fs::path gemma_draft_path = tmp.path / "gemma4_assistant.gguf";
    const fs::path inkling_path = tmp.path / "inkling2.gguf";
    write_synthetic_gemma4(gemma_path, gemma_draft_path);
    write_synthetic_inkling2(inkling_path);

    // 2. #448: Gemma 4 WITH gemma4-assistant draft AND WITHOUT draft.
    {
        Options o;
        o.model = gemma_path.string();
        o.draft_model = gemma_draft_path.string();
        o.max_context = 64;
        o.prompt_batch = 32;
        o.graphs = false;
        o.kv_grow = false;
        bool ok = false;
        try {
            auto eng = Engine::open(o);
            const int32_t toks[2] = {1, 2};
            eng->eval(toks, 2, true);
            float prob = 0.f;
            const int32_t g = eng->draft(3, 0, &prob);
            ok = eng->drafts() && g >= 0 && g < eng->n_vocab();
        } catch (const std::exception& e) {
            std::fprintf(stderr, "  Gemma 4 + gemma4-assistant failed: %s\n", e.what());
        }
        expect(ok, "#448: Gemma 4 loads and drafts with gemma4-assistant (no nextn.eh_proj error)");
    }
    {
        Options o;
        o.model = gemma_path.string();
        o.max_context = 64;
        o.prompt_batch = 32;
        o.graphs = false;
        o.kv_grow = false;
        bool ok = false;
        try {
            auto eng = Engine::open(o);
            const int32_t toks[2] = {1, 2};
            eng->eval(toks, 2, true);
            const int32_t pick = most_likely(eng->logits(), eng->n_vocab());
            ok = !eng->drafts() && pick >= 0 && pick < eng->n_vocab();
        } catch (const std::exception& e) {
            std::fprintf(stderr, "  Gemma 4 no-draft failed: %s\n", e.what());
        }
        expect(ok, "#448: Gemma 4 loads and evaluates without --draft-model (no segfault)");
    }
    // 2b. #805: --no-draft (o.draft=false) must override --draft-model / --dflash2 / --dmtp and reserve 0 draft VRAM.
    {
        Options o;
        o.model = gemma_path.string();
        o.draft = false;
        o.draft_model = gemma_draft_path.string();
        o.dmtp_dir = (tmp.path / "nonexistent_dmtp_dir").string();
        o.max_context = 64;
        o.prompt_batch = 32;
        o.graphs = true;
        o.kv_grow = false;
        bool ok = false;
        try {
            auto eng = Engine::open(o);
            const auto bd = eng->post_cache_vram_breakdown();
            const int32_t toks[2] = {1, 2};
            eng->eval(toks, 2, true);
            const int32_t pick = most_likely(eng->logits(), eng->n_vocab());
            ok = !eng->drafts() && bd.draft == 0 && pick >= 0 && pick < eng->n_vocab();
            if (!ok) {
                std::fprintf(stderr, "  #805 no-draft+draft-model mismatch: drafts=%d bd.draft=%zu pick=%d\n",
                             eng->drafts() ? 1 : 0, bd.draft, pick);
            }
        } catch (const std::exception& e) {
            std::fprintf(stderr, "  #805 no-draft+draft-model threw: %s\n", e.what());
        }
        expect(ok, "#805: --no-draft overrides --draft-model/--dmtp and reserves 0 draft VRAM");
    }
    {
        Options o;
        o.model = gemma_path.string();
        o.draft = false;
        o.draft_model = (tmp.path / "nonexistent_drafter.gguf").string();
        o.dmtp_dir = (tmp.path / "nonexistent_dmtp_dir").string();
        o.max_context = 64;
        o.prompt_batch = 32;
        o.graphs = false;
        o.kv_grow = false;
        bool ok = false;
        try {
            auto eng = Engine::open(o);
            ok = !eng->drafts() && eng->post_cache_vram_breakdown().draft == 0;
        } catch (const std::exception& e) {
            std::fprintf(stderr, "  #805 no-draft+nonexistent drafter threw: %s\n", e.what());
        }
        expect(ok, "#805: --no-draft skips opening nonexistent --draft-model / --dmtp paths");
    }
    {
        Options o;
        o.model = gemma_path.string();
        o.draft = true;
        o.draft_model = gemma_draft_path.string();
        o.max_context = 64;
        o.prompt_batch = 32;
        o.graphs = true;
        o.kv_grow = false;
        bool ok = false;
        try {
            auto eng = Engine::open(o);
            const auto bd = eng->post_cache_vram_breakdown();
            ok = eng->drafts() && bd.draft == (size_t(32) << 20);
        } catch (const std::exception& e) {
            std::fprintf(stderr, "  #805 draft+graphs threw: %s\n", e.what());
        }
        expect(ok, "#805: Gemma 4 with draft=true + graphs=true reserves 32 MiB draft graph headroom");
    }

    // 3. #492 / #439: Inkling 2 Mini default launch (no --batch), --batch 1, --batch 15, invalid --batch 16, and --kv.
    const bool fp8_supported = ink_kv8_ok();
    const KvFmt default_kv = fp8_supported ? KvFmt::kFp8 : KvFmt::kFp16;
    auto make_ink_opts = [&](int batch, KvFmt kv) {
        Options o;
        o.model = inkling_path.string();
        o.max_context = 64;
        o.prompt_batch = 32;
        o.graphs = false;
        o.kv_grow = false;
        o.attn_requant = "q5_k";
        o.loop_bf16 = true;
        o.tail_skip = 4;
        o.batch = batch;
        o.kv_format = kv;
        return o;
    };

    {
        bool ok = false;
        try {
            auto eng = Engine::open(make_ink_opts(0, default_kv));
            const int32_t toks[2] = {1, 2};
            eng->eval(toks, 2, true);
            ok = eng->sequences() == 1;
        } catch (const std::exception& e) {
            std::fprintf(stderr, "  Inkling 2 default launch failed: %s\n", e.what());
        }
        expect(ok, "#492/#439: Inkling 2 default launch (batch=0, attn-requant=q5_k, loop-bf16, tail-skip=4) succeeds");
    }
    {
        bool ok = false;
        try {
            auto eng = Engine::open(make_ink_opts(1, default_kv));
            ok = eng->sequences() == 2;
        } catch (const std::exception& e) {
            std::fprintf(stderr, "  Inkling 2 --batch 1 failed: %s\n", e.what());
        }
        expect(ok, "#492: Inkling 2 --batch 1 succeeds (sequences == 2)");
    }
    {
        bool ok = false;
        try {
            auto eng = Engine::open(make_ink_opts(15, KvFmt::kFp16));
            ok = eng->sequences() == 16;
        } catch (const std::exception& e) {
            std::fprintf(stderr, "  Inkling 2 --batch 15 failed: %s\n", e.what());
        }
        expect(ok, "#492: Inkling 2 --batch 15 succeeds (sequences == 16)");
    }
    {
        bool rejected = false;
        try {
            (void) Engine::open(make_ink_opts(16, KvFmt::kFp16));
        } catch (const std::exception& e) {
            rejected = std::string(e.what()).find("Inkling 2 takes up to 15 sequences beside the first (--batch 1 to 15)") !=
                       std::string::npos;
            if (!rejected) std::fprintf(stderr, "  Inkling 2 --batch 16 unexpected error: %s\n", e.what());
        }
        expect(rejected, "#492: Inkling 2 --batch 16 is rejected with expected message");
    }
    {
        bool all_kv_ok = true;
        std::vector<KvFmt> fmts = {KvFmt::kFp16, KvFmt::kQ8_0};
        if (fp8_supported) {
            fmts.push_back(KvFmt::kFp8);
            fmts.push_back(KvFmt::kQ4_0);
        }
        for (KvFmt fmt : fmts) {
            try {
                auto eng = Engine::open(make_ink_opts(0, fmt));
                if (eng->kv_format() != (int) fmt) all_kv_ok = false;
            } catch (const std::exception& e) {
                std::fprintf(stderr, "  Inkling 2 --kv %d failed: %s\n", (int) fmt, e.what());
                all_kv_ok = false;
            }
        }
        expect(all_kv_ok, "#439: Inkling 2 accepts supported --kv formats (fp16, q8_0, and fp8/q4_0 on Ampere+)");
    }
#if !defined(STRATA_GPU_METAL)
    // WDDM --vram-pool ensure_vram_for_kv accounting (no double-counting of unmapped vpool_ handles already charged
    // in dxgi_usage_bytes) + live 2-sequence --vram-pool KV growth past initial cover(1).
    {
        bool ok = false;
        try {
            // Windows 11 8 GB WDDM scenario (7,131 MiB DXGI budget, 6,620 MiB DXGI usage including 386 MiB of arena_
            // handles just unmapped into vpool_, 256 MiB runtime shrink reserve, growing KV by 384 MiB):
            // ext_more = 384 - min(386, 384) = 0, spare vpool = 2 MiB -> satisfies can_cover_need without false KvFull,
            // whereas genuine external shortfall (only 128 MiB in vpool_, ext_more = 256 MiB -> 6620 + 256 + 256 =
            // 7132 > 7131) still triggers ShrinkAndFree.
            constexpr uint64_t kMiB = uint64_t(1) << 20;
            VramBudgetConfig wcfg{};
            wcfg.wddm_active = true;
            wcfg.reserve_bytes = 256 * kMiB;
            wcfg.grow_reserve_bytes = 512 * kMiB;
            wcfg.wddm_floor_bytes = 256 * kMiB;
            wcfg.arena_hysteresis_bytes = 64 * kMiB;

            const uint64_t more_b = 384 * kMiB;
            const uint64_t have_b = 386 * kMiB;
            const uint64_t from_pool_b = std::min(have_b, more_b);
            VramBudgetSnapshot s_covered{};
            s_covered.dxgi_valid = true;
            s_covered.dxgi_budget_bytes = 7131 * kMiB;
            s_covered.dxgi_usage_bytes = 6620 * kMiB;
            s_covered.cuda_free_bytes = 1100 * kMiB;
            s_covered.vpool_bytes = have_b - from_pool_b;
            s_covered.extra_need_bytes = more_b - from_pool_b;
            const VramPressureDecision d_covered = evaluate_vram_budget(wcfg, s_covered);

            const uint64_t short_have_b = 128 * kMiB;
            const uint64_t short_from_b = std::min(short_have_b, more_b);
            VramBudgetSnapshot s_short = s_covered;
            s_short.vpool_bytes = short_have_b - short_from_b;
            s_short.extra_need_bytes = more_b - short_from_b;
            const VramPressureDecision d_short = evaluate_vram_budget(wcfg, s_short);

            // Live 2-sequence --vram-pool VMM KV growth across read() + step() on Inkling 2 (kHead=8, kKv=4, kExp=8,
            // max_context=8192 so kv_alloc uses VMM kv_grow and read(400) grows past initial cover(1)=256 rows).
            const fs::path ink_vpool_path = tmp.path / "inkling2_vpool_kv.gguf";
            {
                constexpr uint32_t kL = 3, kE = 256, kV = 64, kFf = 256, kEx = 8, kU = 4, kH = 8, kKv = 4, kD = 128;
                constexpr uint32_t kRel = 16, kTaps = 4, kWin = 16, kRank = 32;
                const uint32_t swa[kL] = {1u, 1u, 0u};
                GgufBuilder m;
                m.add_str("general.architecture", "inkling2_loop");
                m.add_u32("inkling2_loop.block_count", kL);
                m.add_u32("inkling2_loop.embedding_length", kE);
                m.add_u32("inkling2_loop.vocab_size", kV);
                m.add_f32("inkling2_loop.attention.layer_norm_rms_epsilon", 1e-6f);
                m.add_u32("inkling2_loop.expert_count", kEx);
                m.add_u32("inkling2_loop.expert_used_count", kU);
                m.add_u32("inkling2_loop.expert_feed_forward_length", kFf);
                m.add_u32("inkling2_loop.attention.head_count", kH);
                m.add_u32("inkling2_loop.attention.head_count_kv", kKv);
                m.add_u32("inkling2_loop.attention.key_length", kD);
                m.add_u32("inkling2_loop.attention.value_length", kD);
                m.add_u32("inkling2_loop.attention.relative_length", kRel);
                m.add_f32("inkling2_loop.attention.qk_clip", 1.0f);
                m.add_f32("inkling2_loop.attention.relative_clip", 1.0f);
                m.add_u32("inkling2_loop.attention.log_scale_floor", 1u);
                m.add_f32("inkling2_loop.attention.log_scale_alpha", 0.0f);
                m.add_u32("inkling2_loop.attention.sliding_window", kWin);
                m.add_u32("inkling2_loop.shortconv.l_cache", kTaps);
                m.add_u32("inkling2_loop.attn_res.block_size", 1u);
                m.add_f32("inkling2_loop.activation.situ_beta", 1.0f);
                m.add_f32("inkling2_loop.activation.situ_linear_beta", 0.0f);
                m.add_u32("inkling2_loop.loop.start", 1u);
                m.add_u32("inkling2_loop.loop.end", 2u);
                m.add_u32("inkling2_loop.loop.count", 2u);
                m.add_u32("inkling2_loop.loop.gate_rank", kRank);
                m.add_u32_arr("inkling2_loop.attention.sliding_window_pattern", {swa[0], swa[1], swa[2]});
                m.add_q8_0_tensor("token_embd.weight", {kE, kV}, 0x101u);
                m.add_q8_0_tensor("output.weight", {kE, kV}, 0x202u);
                m.add_f32_tensor("token_embd_norm.weight", {kE}, 1.0f);
                m.add_f32_tensor("output_res_query.weight", {kE}, 0.0f);
                m.add_f32_tensor("output_norm.weight", {kE}, 1.0f);
                const char* ctrl_names[4] = {"q", "k", "v", "ffn"};
                for (uint32_t il = 0; il < kL; ++il) {
                    const std::string p = "blk." + std::to_string(il) + ".";
                    const uint32_t hq = kH * kD, kv = kKv * kD, sd = 0x1000u + il * 31u;
                    m.add_q8_0_tensor(p + "attn_q.weight", {kE, hq}, sd + 1u);
                    m.add_q8_0_tensor(p + "attn_k.weight", {kE, kv}, sd + 2u);
                    m.add_q8_0_tensor(p + "attn_v.weight", {kE, kv}, sd + 3u);
                    m.add_q8_0_tensor(p + "attn_output.weight", {hq, kE}, sd + 4u);
                    m.add_q8_0_tensor(p + "attn_gate.weight", {kE, hq}, sd + 5u);
                    m.add_q8_0_tensor(p + "attn_rel.weight", {kE, kRel * kH}, sd + 6u);
                    m.add_q8_0_tensor(p + "attn_sink_proj.weight", {kE, kH}, sd + 7u);
                    m.add_f32_tensor(p + "attn_q_clip.weight", {kD, kH}, 1.0f);
                    m.add_f32_tensor(p + "attn_rel_clip.weight", {kRel, kH}, 1.0f);
                    m.add_f32_tensor(p + "attn_rel_bias.weight", {kRel, kWin}, 0.0f);
                    m.add_f32_tensor(p + "attn_k_conv.weight", {kTaps, kv}, 0.0f);
                    m.add_f32_tensor(p + "attn_v_conv.weight", {kTaps, kv}, 0.0f);
                    m.add_f32_tensor(p + "attn_post_conv.weight", {kTaps, kE}, 0.0f);
                    m.add_f32_tensor(p + "ffn_post_conv.weight", {kTaps, kE}, 0.0f);
                    if (swa[il]) {
                        m.add_f32_tensor(p + "attn_norm.weight", {kE}, 1.0f);
                    } else {
                        m.add_f32_tensor(p + "attn_q_inp_norm.weight", {kE}, 1.0f);
                        m.add_f32_tensor(p + "attn_k_inp_norm.weight", {kE}, 1.0f);
                        m.add_f32_tensor(p + "attn_v_inp_norm.weight", {kE}, 1.0f);
                        m.add_q8_0_tensor(p + "attn_k_conv_proj.weight", {kE, kTaps * kKv}, sd + 8u);
                        m.add_q8_0_tensor(p + "attn_v_conv_proj.weight", {kE, kTaps * kKv}, sd + 9u);
                    }
                    if (il > 0) m.add_f32_tensor(p + "attn_res_query.weight", {kE, swa[il] ? 1u : 3u}, 0.0f);
                    m.add_f32_tensor(p + "ffn_res_query.weight", {kE}, 0.0f);
                    m.add_f32_tensor(p + "ffn_norm.weight", {kE}, 1.0f);
                    if (il >= 1u && il < 2u) {
                        m.add_f32_tensor(p + "loop_msg_query.weight", {kE, 4u}, 0.0f);
                        for (const char* cn : ctrl_names) {
                            const std::string pre = p + "loop_" + cn + "_ctrl_";
                            m.add_f32_tensor(pre + "down.weight", {2 * kE, kRank}, 0.0f);
                            m.add_f32_tensor(pre + "gain.weight", {kRank, kE}, 0.0f);
                            m.add_f32_tensor(pre + "forget.weight", {kRank, kE}, 0.0f);
                        }
                    }
                    m.add_f32_tensor(p + "ffn_gate_inp.weight", {kE, kEx}, 0.0f);
                    m.add_q8_0_tensor(p + "ffn_gate_up_exps.weight", {kE, 2 * kFf, kEx}, sd + 10u);
                    m.add_q8_0_tensor(p + "ffn_down_exps.weight", {kFf, kE, kEx}, sd + 11u);
                }
                m.write(ink_vpool_path);
            }

            Options o;
            o.model = ink_vpool_path.string();
            o.max_context = 8192;
            o.prompt_batch = 512;
            o.graphs = true;
            o.kv_grow = true;
            o.vram_pool = true;
            o.vram_reserve_mib = 512;
            o.ram_experts_mib = -1;
            o.threads = 4;
            o.batch = 2;
            o.kv_format = default_kv;

            std::vector<int32_t> long_a(400), long_b(400);
            for (size_t i = 0; i < long_a.size(); ++i) long_a[i] = (int32_t) ((i * 3 + 1) % 60);
            for (size_t i = 0; i < long_b.size(); ++i) long_b[i] = (int32_t) ((i * 5 + 2) % 60);
            const int32_t dec_a[4] = {4, 12, 20, 28};
            const int32_t dec_b[4] = {6, 13, 22, 31};

            auto eng = Engine::open(o);
            eng->bind(1);
            eng->reset();
            const bool ra = eng->read(long_a.data(), (int) long_a.size());
            eng->end_read();
            eng->bind(2);
            eng->reset();
            const bool rb = eng->read(long_b.data(), (int) long_b.size());
            eng->end_read();
            const int seqs[2] = {1, 2};
            for (int s = 0; s < 4; ++s) {
                const int32_t feed[2] = {dec_a[s], dec_b[s]};
                eng->step(seqs, feed, 2);
            }
            bool finite_out = ra && rb;
            for (int r = 0; r < 2; ++r)
                for (int v = 0; v < eng->n_vocab(); ++v)
                    finite_out = finite_out && std::isfinite(eng->logits_of(r)[v]);
            ok = d_covered.can_cover_need && d_covered.action != VramPressureAction::ShrinkAndFree &&
                 !d_short.can_cover_need && d_short.action == VramPressureAction::ShrinkAndFree &&
                 finite_out && cudaGetLastError() == cudaSuccess;
        } catch (const std::exception& e) {
            std::fprintf(stderr, "  Inkling2 vram-pool KV growth test threw: %s\n", e.what());
        }
        expect(ok, "Inkling 2 --vram-pool WDDM vpool_ KV growth accounting & 2-seq KV growth succeed");
    }
#endif

    // 4. #483 / #418: route_rows() never emits sentinel n_expert=128 on all-NaN logits.
    {
        constexpr int kE = 128, kU = 8;
        const float qnan = std::numeric_limits<float>::quiet_NaN();
        std::vector<float> lg(kE, qnan), bias(kE, 0.f);
        float *d_lg = nullptr, *d_b = nullptr, *d_w = nullptr;
        int32_t* d_ids = nullptr;
        cudaMalloc(&d_lg, lg.size() * sizeof(float));
        cudaMalloc(&d_b, bias.size() * sizeof(float));
        cudaMalloc(&d_w, kU * sizeof(float));
        cudaMalloc(&d_ids, kU * sizeof(int32_t));
        cudaMemcpy(d_lg, lg.data(), lg.size() * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_b, bias.data(), bias.size() * sizeof(float), cudaMemcpyHostToDevice);
        route_rows(d_lg, kE, kU, 1, 1, 1.f, d_b, nullptr, true, 8.f, d_ids, d_w, nullptr);
        std::vector<int32_t> ids(kU, -1);
        std::vector<float> w(kU, -1.f);
        cudaMemcpy(ids.data(), d_ids, ids.size() * sizeof(int32_t), cudaMemcpyDeviceToHost);
        cudaMemcpy(w.data(), d_w, w.size() * sizeof(float), cudaMemcpyDeviceToHost);
        cudaFree(d_lg), cudaFree(d_b), cudaFree(d_w), cudaFree(d_ids);
        bool ok = cudaGetLastError() == cudaSuccess;
        std::vector<uint8_t> seen(kE, 0);
        for (int k = 0; k < kU; ++k) {
            const int id = ids[(size_t) k];
            ok = ok && id >= 0 && id < kE && !seen[(size_t) id] && w[(size_t) k] == 0.0f;
            if (id >= 0 && id < kE) seen[(size_t) id] = 1;
        }
        expect(ok, "#483/#418: route_rows on all-NaN Inkling 2 logits emits valid distinct ids with w=0, never sentinel n_expert");
    }

    // 5. #436: logit_bias parsing, Sampler::greedy() opt-out, hard exclusion (<= -100), soft bias, and penalty ordering.
    {
        std::vector<std::pair<int32_t, float>> lb;
        expect(parse_logit_bias("", lb) && lb.empty(), "#436: empty logit_bias parses cleanly");
        expect(parse_logit_bias("9419:-100,42:2.5,0:-3.25", lb) && lb.size() == 3 &&
                   lb[0].first == 9419 && lb[0].second == -100.f &&
                   lb[1].first == 42 && lb[1].second == 2.5f &&
                   lb[2].first == 0 && lb[2].second == -3.25f,
               "#436: valid logit_bias list parses exact (id, bias) pairs");
        expect(!parse_logit_bias("9419", lb) && !parse_logit_bias("-1:1.0", lb) &&
                   !parse_logit_bias("10:nan", lb) && !parse_logit_bias("10:1.0,", lb) &&
                   !parse_logit_bias("abc:1.0", lb),
               "#436: malformed logit_bias strings are rejected");

        Sampling s;
        expect(Sampler::greedy(s), "#436: Sampler::greedy() stays true when logit_bias is empty (zero overhead)");
        s.logit_bias = {{2, -100.f}};
        expect(!Sampler::greedy(s), "#436: Sampler::greedy() turns off card_picks when logit_bias is non-empty");

        Sampler sampler;
        std::mt19937_64 rng(7);
        const std::vector<float> logits = {1.0f, 3.0f, 5.0f, 2.0f};
        std::vector<float> orig = logits;
        const std::vector<int32_t> hist = {};

        // Unbiased greedy picks token 2 (logit 5.0)
        Sampling s0;
        expect(sampler.pick(logits.data(), 4, s0, hist, rng) == 2, "#436: unbiased greedy picks token 2");
        // Hard ban token 2 (-100 -> -INFINITY) picks token 1 (logit 3.0)
        expect(sampler.pick(logits.data(), 4, s, hist, rng) == 1, "#436: -100 hard exclusion bans token 2 -> picks 1");
        // Soft positive bias (+4.5 on token 0 -> 5.5 > 5.0) picks token 0, raw logits untouched
        Sampling s_pos;
        s_pos.logit_bias = {{0, 4.5f}};
        expect(sampler.pick(logits.data(), 4, s_pos, hist, rng) == 0 && logits == orig,
               "#436: positive bias boosts token 0 without mutating raw logits");
        // Temperature > 0 sampling respects -100 ban (never draws banned token across 64 draws)
        Sampling s_temp;
        s_temp.temperature = 1.0f;
        s_temp.top_k = 0;
        s_temp.logit_bias = {{2, -100.f}, {1, -100.f}};
        bool banned_drawn = false;
        for (int i = 0; i < 64; ++i) {
            const int tok = sampler.pick(logits.data(), 4, s_temp, hist, rng);
            if (tok == 1 || tok == 2) banned_drawn = true;
        }
        expect(!banned_drawn, "#436: temperature sampling never draws -100 excluded tokens");
        // Out-of-range token ID in logit_bias is safely ignored
        Sampling s_oob;
        s_oob.logit_bias = {{999999, -100.f}, {2, -3.5f}};
        expect(sampler.pick(logits.data(), 4, s_oob, hist, rng) == 1,
               "#436: out-of-range bias ID ignored and soft negative bias (-3.5) demotes token 2 below token 1");
        // All-banned top_k subset with temperature > 0 must fall back cleanly (no NaN/UB in softmax)
        Sampling s_all_ban;
        s_all_ban.temperature = 1.0f;
        s_all_ban.top_k = 2;
        s_all_ban.logit_bias = {{0, -100.f}, {1, -100.f}, {2, -100.f}, {3, -100.f}};
        bool valid_all_ban = true;
        for (int i = 0; i < 16; ++i) {
            const int tok = sampler.pick(logits.data(), 4, s_all_ban, hist, rng);
            if (tok < 0 || tok >= 4) valid_all_ban = false;
        }
        expect(valid_all_ban, "#436: all-banned softmax falls back cleanly without NaN/UB");
    }

    // 6. #507: Inkling 2 chunked online-softmax BasinKV prefill (ink_attend_chunk) exactness & end-to-end long prefill.
    {
        auto f32_to_f16 = [](float x) -> uint16_t {
            uint32_t u = 0;
            std::memcpy(&u, &x, 4);
            const uint32_t sign = (u >> 16) & 0x8000u;
            const int exp = (int) ((u >> 23) & 0xFFu) - 127 + 15;
            uint32_t mant = u & 0x7FFFFFu;
            if (exp <= 0) return (uint16_t) sign;
            if (exp >= 31) return (uint16_t) (sign | 0x7C00u);
            return (uint16_t) (sign | ((uint32_t) exp << 10) | ((mant + 0x1000u) >> 13));
        };
        auto f16_to_f32 = [](uint16_t h) -> float {
            const uint32_t sign = (uint32_t) (h & 0x8000u) << 16;
            const uint32_t exp = (h >> 10) & 0x1Fu;
            const uint32_t mant = h & 0x3FFu;
            uint32_t u = sign;
            if (exp == 0) {
                if (mant != 0) {
                    float f = std::ldexp((float) mant, -24);
                    return (h & 0x8000u) ? -f : f;
                }
            } else if (exp == 31) {
                u |= 0x7F800000u | (mant << 13);
            } else {
                u |= ((exp + 112u) << 23) | (mant << 13);
            }
            float f = 0.0f;
            std::memcpy(&f, &u, 4);
            return f;
        };

        // 6a. Multi-chunk ink_attend_chunk() against FP64 reference for both n=25 (Ampere+ tensor-core fast path)
        //     and n=7 (warp fallback path), with non-multiple total_kv=205, chunk_size=64, rel_bias, sink, and gate.
        auto check_chunked = [&](int n_rows, int64_t pos, float tol) -> bool {
            constexpr int kHead = 6, kKv = 2, kDim = 128, kRel = 16, kExt = 96, kChunk = 64;
            const int64_t total_kv = pos + n_rows;
            const float scale = 1.0f / std::sqrt((float) kDim);
            auto det = [](int64_t idx, float amp) -> float {
                const uint64_t h = (uint64_t) idx * 6364136223846793005ULL + 1442695040888963407ULL;
                return amp * ((float) ((int) ((h >> 33) & 0xFFFFu) - 32768) / 32768.0f);
            };
            std::vector<float> hq((size_t) n_rows * kHead * kDim);
            std::vector<float> hr((size_t) n_rows * kHead * kRel);
            std::vector<float> hsink((size_t) n_rows * kHead);
            std::vector<float> hgate((size_t) n_rows * kHead * kDim);
            std::vector<float> hrb((size_t) kExt * kRel);
            std::vector<uint16_t> hk((size_t) total_kv * kKv * kDim);
            std::vector<uint16_t> hv((size_t) total_kv * kKv * kDim);
            for (size_t i = 0; i < hq.size(); ++i) hq[i] = det((int64_t) i + 1, 0.8f);
            for (size_t i = 0; i < hr.size(); ++i) hr[i] = det((int64_t) i + 100001, 0.5f);
            for (size_t i = 0; i < hsink.size(); ++i) hsink[i] = det((int64_t) i + 200001, 1.5f);
            for (size_t i = 0; i < hgate.size(); ++i) hgate[i] = det((int64_t) i + 300001, 1.2f);
            for (size_t i = 0; i < hrb.size(); ++i) hrb[i] = det((int64_t) i + 400001, 0.4f);
            for (size_t i = 0; i < hk.size(); ++i) hk[i] = f32_to_f16(det((int64_t) i + 500001, 0.8f));
            for (size_t i = 0; i < hv.size(); ++i) hv[i] = f32_to_f16(det((int64_t) i + 900001, 0.8f));

            // FP64 reference matching Inkling 2 attention (with virtual score-0 sink term and output sigmoid gate).
            std::vector<float> ref(hq.size(), 0.0f);
            const int per = kHead / kKv;
            for (int t = 0; t < n_rows; ++t) {
                const int64_t own = pos + t;
                for (int h = 0; h < kHead; ++h) {
                    const int g = h / per;
                    const size_t th = (size_t) t * kHead + h;
                    std::vector<double> sc((size_t) own + 1, 0.0);
                    double mx = 0.0;   // virtual sink term has score 0
                    for (int64_t key = 0; key <= own; ++key) {
                        double dot = 0.0;
                        for (int d = 0; d < kDim; ++d)
                            dot += (double) hq[th * kDim + d] * (double) f16_to_f32(hk[((size_t) key * kKv + g) * kDim + d]);
                        dot *= (double) scale;
                        const int64_t dist = own - key;
                        if (dist < kExt) {
                            for (int q = 0; q < kRel; ++q)
                                dot += (double) hr[th * kRel + q] * (double) hrb[(size_t) dist * kRel + q];
                        }
                        dot -= (double) hsink[th];
                        sc[(size_t) key] = dot;
                        if (dot > mx) mx = dot;
                    }
                    double denom = std::exp(0.0 - mx);
                    std::vector<double> acc(kDim, 0.0);
                    for (int64_t key = 0; key <= own; ++key) {
                        const double w = std::exp(sc[(size_t) key] - mx);
                        denom += w;
                        for (int d = 0; d < kDim; ++d)
                            acc[(size_t) d] += w * (double) f16_to_f32(hv[((size_t) key * kKv + g) * kDim + d]);
                    }
                    for (int d = 0; d < kDim; ++d) {
                        const double sg = 1.0 / (1.0 + std::exp(-(double) hgate[th * kDim + d]));
                        ref[th * kDim + d] = (float) ((acc[(size_t) d] / denom) * sg);
                    }
                }
            }

            float *dq = nullptr, *dr = nullptr, *dsink = nullptr, *dgate = nullptr, *drb = nullptr;
            float *dout = nullptr, *dml = nullptr;
            uint16_t *dk = nullptr, *dv = nullptr;
            const size_t chunk_kv = (size_t) kChunk * kKv * kDim * sizeof(uint16_t);
            cudaMalloc(&dq, hq.size() * sizeof(float));
            cudaMalloc(&dr, hr.size() * sizeof(float));
            cudaMalloc(&dsink, hsink.size() * sizeof(float));
            cudaMalloc(&dgate, hgate.size() * sizeof(float));
            cudaMalloc(&drb, hrb.size() * sizeof(float));
            cudaMalloc(&dout, hq.size() * sizeof(float));
            cudaMalloc(&dml, 2 * (size_t) n_rows * kHead * sizeof(float));
            cudaMalloc(&dk, chunk_kv);
            cudaMalloc(&dv, chunk_kv);
            cudaMemcpy(dq, hq.data(), hq.size() * sizeof(float), cudaMemcpyHostToDevice);
            cudaMemcpy(dr, hr.data(), hr.size() * sizeof(float), cudaMemcpyHostToDevice);
            cudaMemcpy(dsink, hsink.data(), hsink.size() * sizeof(float), cudaMemcpyHostToDevice);
            cudaMemcpy(dgate, hgate.data(), hgate.size() * sizeof(float), cudaMemcpyHostToDevice);
            cudaMemcpy(drb, hrb.data(), hrb.size() * sizeof(float), cudaMemcpyHostToDevice);

            for (int64_t r0 = 0; r0 < total_kv; r0 += kChunk) {
                const int m = (int) std::min<int64_t>(total_kv - r0, kChunk);
                const size_t bytes = (size_t) m * kKv * kDim * sizeof(uint16_t);
                cudaMemcpy(dk, hk.data() + (size_t) r0 * kKv * kDim, bytes, cudaMemcpyHostToDevice);
                cudaMemcpy(dv, hv.data() + (size_t) r0 * kKv * kDim, bytes, cudaMemcpyHostToDevice);
                InkAttn a;
                a.q = dq;
                a.r = dr;
                a.sink = dsink;
                a.keys = dk;
                a.vals = dv;
                a.rel_bias = drb;
                a.gate = dgate;
                a.out = dout;
                a.pos = pos;
                a.rows = n_rows;
                a.n_head = kHead;
                a.n_kv = kKv;
                a.dim = kDim;
                a.n_rel = kRel;
                a.extent = kExt;
                a.scale = scale;
                a.chunk_ml = dml;
                a.chunk_start = r0;
                a.chunk_end = r0 + m;
                a.chunk_first = (r0 == 0);
                a.chunk_last = (r0 + m >= total_kv);
                ink_attend_chunk(a, nullptr);
            }
            std::vector<float> got(hq.size(), 0.0f);
            cudaMemcpy(got.data(), dout, got.size() * sizeof(float), cudaMemcpyDeviceToHost);
            const cudaError_t cerr = cudaDeviceSynchronize();
            cudaFree(dq), cudaFree(dr), cudaFree(dsink), cudaFree(dgate), cudaFree(drb);
            cudaFree(dout), cudaFree(dml), cudaFree(dk), cudaFree(dv);
            if (cerr != cudaSuccess) return false;
            float max_err = 0.0f;
            for (size_t i = 0; i < got.size(); ++i) {
                if (!std::isfinite(got[i])) return false;
                max_err = std::max(max_err, std::fabs(got[i] - ref[i]));
            }
            if (max_err > tol)
                std::fprintf(stderr, "  ink_attend_chunk(n=%d, pos=%lld) max_err=%g > tol=%g\n",
                             n_rows, (long long) pos, max_err, tol);
            return max_err <= tol;
        };
        expect(check_chunked(25, 180, 1e-2f),
               "#507: ink_attend_chunk (n=25 fast path, 4 chunks, tail=13) matches FP64 reference");
        expect(check_chunked(7, 198, 2e-3f),
               "#507: ink_attend_chunk (n=7 warp fallback, 4 chunks, tail=13) matches FP64 reference");

        // 6b. End-to-end synthetic Inkling 2 with --basinkv (wht_int4) crossing resident_tokens with both
        //     batch prefill (n=32), small-chunk long prefill (n=7 < kStageRows), and single-token decode.
        bool e2e_ok = false;
        try {
            Options o = make_ink_opts(0, KvFmt::kFp16);
            o.max_context = 512;
            o.prompt_batch = 32;
            o.basinkv = true;
            o.basinkv_resident = 256;
            o.basinkv_cap = 4;
            o.basinkv_kv_quant = "wht_int4";
            auto eng = Engine::open(o);
            std::vector<int32_t> prompt(260);
            for (size_t i = 0; i < prompt.size(); ++i) prompt[i] = (int32_t) (i % 64);
            // Cross resident=256 in 32-token batches (long_prefill batch path)
            for (size_t at = 0; at < prompt.size(); at += 32) {
                const int m = (int) std::min<size_t>(32, prompt.size() - at);
                eng->eval(prompt.data() + at, m, false);
            }
            // Small chunk (1 < n < kStageRows) past resident=256 (previously risked score_n_ overflow & mid-run shrink)
            const int32_t tail7[7] = {3, 5, 7, 11, 13, 17, 19};
            eng->eval(tail7, 7, false);
            // Single-token decode step
            const int32_t dec = 23;
            eng->eval(&dec, 1, true);
            const float* lg = eng->logits();
            bool finite = lg != nullptr;
            for (int v = 0; finite && v < eng->n_vocab(); ++v) finite = std::isfinite(lg[v]);
            e2e_ok = finite && cudaGetLastError() == cudaSuccess;
        } catch (const std::exception& e) {
            std::fprintf(stderr, "  Inkling 2 BasinKV e2e failed: %s\n", e.what());
        }
        expect(e2e_ok, "#507: Inkling 2 --basinkv (wht_int4) survives batch + small-chunk long prefill + decode");
    }

    // 7. #495 / #507: Mixed-quant MoE expert slots (IQ2_S/IQ3_XXS -> Q4_K, odd 3 experts/layer) must stay 16-byte
    //    aligned in arena_ (so subsequent layers and mul_at / i8_mma.cuh RAW cp.async / gather_pieces stay 16B-aligned),
    //    and dense --kv q4_0 + resize_cache() + trim_kv() stay clean across prefill and decode.
    {
        const fs::path mixed_model = tmp.path / "inkling2-mixed-odd-align.gguf";
        write_synthetic_inkling2(mixed_model, /*mixed_odd_quant=*/true);
        bool align_ok = false;
        uint64_t exp_bytes_0 = 0, exp_bytes_1 = 0;
        try {
            Options o;
            o.model = mixed_model.string();
            o.max_context = 512;
            o.prompt_batch = 32;
            o.prompt_int8 = 1;
            o.kv_format = ink_kv8_ok() ? KvFmt::kQ4_0 : KvFmt::kFp16;
            o.draft = false;
            o.threads = 2;
            o.vram_reserve_mib = 0;
            auto eng = Engine::open(o);
            // double has 53-bit exact mantissa and 2^30 is an exact power of 2, so exp_at_ round-trips bit-exact here.
            exp_bytes_0 = (uint64_t) std::llround(eng->cached_gib() * double(1ull << 30));
            std::vector<int32_t> prompt(96);
            for (size_t i = 0; i < prompt.size(); ++i) prompt[i] = (int32_t) (i % 64);
            // Multi-batch prefill exercises moe_rows() -> i8_mma.cuh (Q4_K at Layer 1/2 after 3 odd IQ2_S/IQ3_XXS slots)
            for (size_t at = 0; at < prompt.size(); at += 32) {
                eng->eval(prompt.data() + at, 32, false);
            }
            const int32_t dec1 = 7;
            eng->eval(&dec1, 1, true);
            const float* lg1 = eng->logits();
            bool ok1 = lg1 != nullptr;
            for (int v = 0; ok1 && v < eng->n_vocab(); ++v) ok1 = std::isfinite(lg1[v]);
            // Exercise resize_cache() + trim_kv() + second batch prefill + decode
            eng->resize_cache(0);
            exp_bytes_1 = (uint64_t) std::llround(eng->cached_gib() * double(1ull << 30));
            eng->reset();
            (void) eng->trim_kv(32);
            eng->eval(prompt.data(), 32, false);
            const int32_t dec2 = 11;
            eng->eval(&dec2, 1, true);
            const float* lg2 = eng->logits();
            bool ok2 = lg2 != nullptr;
            for (int v = 0; ok2 && v < eng->n_vocab(); ++v) ok2 = std::isfinite(lg2[v]);
            align_ok = exp_bytes_0 > 0 && (exp_bytes_0 % 16) == 0 && exp_bytes_1 > 0 && (exp_bytes_1 % 16) == 0 &&
                       ok1 && ok2 && cudaGetLastError() == cudaSuccess;
            if (!align_ok)
                std::fprintf(stderr, "  exp_bytes_0=%llu (mod16=%llu) exp_bytes_1=%llu (mod16=%llu)\n",
                             (unsigned long long) exp_bytes_0, (unsigned long long) (exp_bytes_0 % 16),
                             (unsigned long long) exp_bytes_1, (unsigned long long) (exp_bytes_1 % 16));
        } catch (const std::exception& e) {
            std::fprintf(stderr, "  #495/#507 mixed-quant odd-slot alignment test failed: %s\n", e.what());
        }
        expect(align_ok, "#495/#507: odd IQ2_S/IQ3_XXS slots + Q4_K i8_mma + dense kv_q4_0 + resize_cache stay 16B-aligned");
    }

    // 8. Qwen4 native NVFP4-G16 KV cache (--kv nvfp4): fail-fast checks, fattn_nvfp4 TC prefill parity vs FP64,
    //    and synthetic Qwen4 E2E (dense + QSA + multi-turn + CUDA graphs + --batch 2 + --kv-resident + snapshots).
    {
        const fs::path qwen4_path = tmp.path / "qwen4.gguf";
        write_synthetic_qwen4_nvfp4(qwen4_path);
        const fs::path qwen4_wide_path = tmp.path / "qwen4_wide.gguf";
        write_synthetic_qwen4_nvfp4(qwen4_wide_path, 512);   // every block of the context is read a step: a rewound conversation's cached blocks are read again

#if !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_GPU_METAL)
        {
            ScopedEnv cap("STRATA_GPU_EXPERTS", "1"), pin("STRATA_POLY_WARM_PIN_MIB", "1");
            Options o;
            o.model = qwen4_path.string();
            o.max_context = 128;
            o.prompt_batch = 32;
            o.batch = 2;
            o.threads = 2;
            for (int mib : {0, 16}) {
                o.ram_experts_mib = mib;
                auto eng = Engine::open(o);
                expect(WarmPinTestAccess::packed(*eng, mib ? 7 : 0),
                       mib ? "warm promotions: all packed gate/up/down bytes match the mapped source"
                           : "warm promotions: a zero host budget disables the pinned subset");
            }
        }
#endif

        // Fail-fast: non-Qwen4 models must reject --kv nvfp4 clearly.
        for (const auto& [label, path] : std::vector<std::pair<const char*, fs::path>>{
                 {"Gemma 4", gemma_path}, {"Inkling 2", inkling_path}}) {
            Options o;
            o.model = path.string();
            o.max_context = 64;
            o.kv_format = KvFmt::kNvfp4;
            bool rejected = false;
            try {
                (void) Engine::open(o);
            } catch (const std::exception& e) {
                rejected = std::string(e.what()).find("--kv nvfp4") != std::string::npos &&
                           std::string(e.what()).find("Qwen4") != std::string::npos;
            }
            expect(rejected, (std::string("NVFP4 KV: non-Qwen4 model rejected cleanly (") + label + ")").c_str());
        }

        // Fail-fast: --basinkv combined with --kv nvfp4 must be rejected clearly.
        {
            Options o;
            o.model = qwen4_path.string();
            o.max_context = 64;
            o.basinkv = true;
            o.kv_format = KvFmt::kNvfp4;
            bool rejected = false;
            try {
                (void) Engine::open(o);
            } catch (const std::exception& e) {
                rejected = std::string(e.what()).find("--basinkv") != std::string::npos;
            }
            expect(rejected, "NVFP4 KV: --basinkv + --kv nvfp4 rejected cleanly");
        }

#if defined(STRATA_GPU_METAL)
        // Metal supports Qwen4 --kv nvfp4 natively (verified by poly_qwen4_kv_nvfp4_parity).
        bool is_cuda_sm80 = false;
        {
            Options o;
            o.model = qwen4_path.string();
            o.max_context = 64;
            o.kv_format = KvFmt::kNvfp4;
            bool opened = false;
            try {
                auto eng = Engine::open(o);
                opened = eng && eng->kv_format() == (int) KvFmt::kNvfp4;
            } catch (const std::exception&) {
                opened = false;
            }
            expect(opened, "NVFP4 KV: Apple Silicon Metal opens Qwen4 --kv nvfp4 cleanly");
        }
        if (is_cuda_sm80) {
#else
        bool is_cuda_sm80 = false;
#if !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_SYCL)
        int dev = 0, major = 0;
        if (cudaGetDevice(&dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess && major >= 8) {
            is_cuda_sm80 = true;
        }
#endif
        if (!is_cuda_sm80) {
            // Non-CUDA/non-Metal (HIP/SYCL) or pre-SM80 CUDA must also fail fast cleanly on Qwen4 --kv nvfp4.
            Options o;
            o.model = qwen4_path.string();
            o.max_context = 64;
            o.kv_format = KvFmt::kNvfp4;
            bool rejected = false;
            try {
                (void) Engine::open(o);
            } catch (const std::exception& e) {
                rejected = std::string(e.what()).find("SM80") != std::string::npos;
            }
            expect(rejected, "NVFP4 KV: non-SM80 / non-CUDA backend fails fast cleanly");
        } else {
#endif
            // 8a. fattn_nvfp4() SM80+ FP16 Tensor Core dense prefill parity vs FP64 across non-16-multiple lengths
            {
                constexpr int kDim = 256, kHeads = 16, kKv = 2, kG = kHeads / kKv, kTotal = 77;
                const size_t head_b = kv_nvfp4_bytes_per_head(kDim);
                const size_t row_b = kv_nvfp4_bytes_per_row(kKv, kDim);
                std::mt19937 rng(20261206);
                std::normal_distribution<float> nd(0.0f, 1.0f);
                std::vector<float> h_K((size_t) kTotal * kKv * kDim), h_V((size_t) kTotal * kKv * kDim);
                for (float& x : h_K) x = nd(rng);
                for (float& x : h_V) x = nd(rng);
                std::vector<uint8_t> h_knv((size_t) kTotal * row_b), h_vnv((size_t) kTotal * row_b);
                std::vector<float> deq_k(h_K.size()), deq_v(h_V.size());
                for (int t = 0; t < kTotal; ++t) {
                    for (int h = 0; h < kKv; ++h) {
                        const size_t fo = ((size_t) t * kKv + h) * kDim;
                        const size_t bo = ((size_t) t * kKv + h) * head_b;
                        kv_nvfp4_quantize_head_host(h_K.data() + fo, kDim, h_knv.data() + bo);
                        kv_nvfp4_quantize_head_host(h_V.data() + fo, kDim, h_vnv.data() + bo);
                        kv_nvfp4_dequantize_head_host(h_knv.data() + bo, kDim, deq_k.data() + fo);
                        kv_nvfp4_dequantize_head_host(h_vnv.data() + bo, kDim, deq_v.data() + fo);
                    }
                }
                uint8_t *d_k = nullptr, *d_v = nullptr;
                float *d_scratch = nullptr;
                const size_t scr_f = size_t(4) << 20;
                cudaMalloc(&d_k, h_knv.size());
                cudaMalloc(&d_v, h_vnv.size());
                cudaMalloc(&d_scratch, scr_f * sizeof(float));
                cudaMemcpy(d_k, h_knv.data(), h_knv.size(), cudaMemcpyHostToDevice);
                cudaMemcpy(d_v, h_vnv.data(), h_vnv.size(), cudaMemcpyHostToDevice);

                const float scale = 1.0f / std::sqrt((float) kDim);
                const std::pair<int, int> spans[3] = {{0, 19}, {19, 23}, {42, 35}};  // multi-turn non-16-multiple
                bool fattn_ok = true;
                for (auto [p0, n] : spans) {
                    std::vector<float> h_Q((size_t) n * kHeads * kDim);
                    for (float& x : h_Q) x = nd(rng) * 0.5f;
                    float *d_q = nullptr, *d_out = nullptr;
                    cudaMalloc(&d_q, h_Q.size() * 4);
                    cudaMalloc(&d_out, h_Q.size() * 4);
                    cudaMemcpy(d_q, h_Q.data(), h_Q.size() * 4, cudaMemcpyHostToDevice);
                    cudaMemset(d_out, 0, h_Q.size() * 4);
                    const bool ran = fattn_nvfp4(d_q, d_k, d_v, p0, n, d_out, kDim, kHeads, kKv, scale,
                                                 d_scratch, scr_f, nullptr);
                    cudaDeviceSynchronize();
                    std::vector<float> got(h_Q.size());
                    cudaMemcpy(got.data(), d_out, got.size() * 4, cudaMemcpyDeviceToHost);
                    cudaFree(d_q);
                    cudaFree(d_out);
                    if (!ran) { fattn_ok = false; break; }
                    double md = 0.0, max_ref = 1.0;
                    for (int qi = 0; qi < n; ++qi) {
                        const int nv = p0 + qi + 1;
                        for (int h = 0; h < kHeads; ++h) {
                            const int kvh = h / kG;
                            std::vector<double> sc((size_t) nv);
                            double mx = -1e300;
                            for (int c = 0; c < nv; ++c) {
                                double dot = 0.0;
                                for (int d = 0; d < kDim; ++d)
                                    dot += (double) h_Q[((size_t) qi * kHeads + h) * kDim + d] *
                                           (double) deq_k[((size_t) c * kKv + kvh) * kDim + d];
                                sc[(size_t) c] = dot * (double) scale;
                                mx = std::max(mx, sc[(size_t) c]);
                            }
                            double ls = 0.0;
                            for (int c = 0; c < nv; ++c) { sc[(size_t) c] = std::exp(sc[(size_t) c] - mx); ls += sc[(size_t) c]; }
                            for (int d = 0; d < kDim; ++d) {
                                double acc = 0.0;
                                for (int c = 0; c < nv; ++c)
                                    acc += sc[(size_t) c] * (double) deq_v[((size_t) c * kKv + kvh) * kDim + d];
                                const double r = acc / ls;
                                max_ref = std::max(max_ref, std::fabs(r));
                                md = std::max(md, std::fabs((double) got[((size_t) qi * kHeads + h) * kDim + d] - r));
                            }
                        }
                    }
                    if (md > 7.5e-3 * max_ref || !std::isfinite(md)) {
                        std::fprintf(stderr, "  fattn_nvfp4 pos=%d n=%d md=%.3e max_ref=%.3e\n", p0, n, md, max_ref);
                        fattn_ok = false;
                    }
                }
                cudaFree(d_k); cudaFree(d_v); cudaFree(d_scratch);
                expect(fattn_ok, "NVFP4 KV: fattn_nvfp4 SM80+ FP16 TC prefill matches FP64 (multi-turn non-16 lengths)");
            }

            // 8b. Synthetic Qwen4 E2E with --kv nvfp4 (dense + QSA + multi-turn + CUDA graphs + snapshot + --batch + --kv-resident)
            {
                auto make_q4_opts = [&](KvFmt fmt, int batch = 0, int resident = 0, bool graphs = true) {
                    Options o;
                    o.model = qwen4_path.string();
                    o.max_context = 128;
                    o.prompt_batch = 64;
                    o.graphs = graphs;
                    o.kv_grow = (resident == 0);
                    o.kv_resident = resident;
                    o.batch = batch;
                    o.kv_format = fmt;
                    return o;
                };
                std::vector<int32_t> prompt(23);
                for (int i = 0; i < 23; ++i) prompt[(size_t) i] = (i * 7 + 3) % 64;
                std::vector<int32_t> turn2(11);
                for (int i = 0; i < 11; ++i) turn2[(size_t) i] = (i * 5 + 11) % 64;
                const int32_t dec_toks[3] = {17, 29, 41};

                // Single sequence: prefill (23 -> QSA), multi-turn continuation (11), 3x single-token decode (graphs on)
                std::vector<float> logits_nvfp4_end;
                bool single_ok = false;
                try {
                    auto eng = Engine::open(make_q4_opts(KvFmt::kNvfp4, 0, 0, true));
                    // 1 QSA attention layer: 576 B KV + 64*4 B idx_pool = 832 B/row
                    const bool row_ok = eng->kv_format() == (int) KvFmt::kNvfp4 && eng->row_bytes() == (576 + 256);
                    eng->eval(prompt.data(), (int) prompt.size(), true);
                    // Save snapshot at pos 23 before turn 2
                    std::vector<uint8_t> snap_rows((size_t) 23 * eng->row_bytes());
                    std::vector<uint8_t> snap_state(eng->state_bytes());
                    eng->save_rows(0, 23, snap_rows.data());
                    eng->save_state(snap_state.data());

                    eng->eval(turn2.data(), (int) turn2.size(), true);
                    for (int32_t tok : dec_toks) eng->eval(&tok, 1, true);
                    logits_nvfp4_end.assign(eng->logits(), eng->logits() + eng->n_vocab());
                    bool finite = !logits_nvfp4_end.empty();
                    for (float v : logits_nvfp4_end) finite = finite && std::isfinite(v);

                    // Restore snapshot at pos 23 and replay turn 2 + dec_toks -> exact match!
                    eng->reset();
                    eng->load_rows(snap_rows.data(), 0, 23, 0, 23);
                    eng->load_state(snap_state.data(), 23);
                    eng->eval(turn2.data(), (int) turn2.size(), true);
                    for (int32_t tok : dec_toks) eng->eval(&tok, 1, true);
                    double snap_md = 0.0;
                    for (int v = 0; v < eng->n_vocab(); ++v)
                        snap_md = std::max(snap_md, std::fabs((double) eng->logits()[v] - (double) logits_nvfp4_end[(size_t) v]));
                    single_ok = row_ok && finite && snap_md < 1e-4;
                } catch (const std::exception& e) {
                    std::fprintf(stderr, "  Qwen4 --kv nvfp4 single/snapshot failed: %s\n", e.what());
                }
                expect(single_ok, "NVFP4 KV: Qwen4 E2E (576 B/cell, dense+QSA, multi-turn, CUDA graphs, snapshot restore)");

                // --batch 2 multi-sequence decode with --kv nvfp4
                bool batch_ok = false;
                try {
                    auto eng = Engine::open(make_q4_opts(KvFmt::kNvfp4, 2, 0, false));
                    eng->bind(0);
                    eng->eval(prompt.data(), (int) prompt.size(), true);
                    eng->eval(turn2.data(), (int) turn2.size(), true);
                    eng->bind(1);
                    eng->eval(prompt.data(), (int) prompt.size(), true);
                    eng->eval(turn2.data(), (int) turn2.size(), true);
                    for (int32_t tok : dec_toks) {
                        const int seqs[2] = {0, 1};
                        const int32_t toks[2] = {tok, tok};
                        eng->step(seqs, toks, 2);
                    }
                    double md = 0.0;
                    const float* l0 = eng->logits_of(0);
                    const float* l1 = eng->logits_of(1);
                    for (int v = 0; v < eng->n_vocab(); ++v) {
                        md = std::max(md, std::fabs((double) l0[v] - (double) logits_nvfp4_end[(size_t) v]));
                        md = std::max(md, std::fabs((double) l1[v] - (double) logits_nvfp4_end[(size_t) v]));
                    }
                    batch_ok = eng->sequences() == 3 && std::isfinite(md) && md < 1e-3;
                } catch (const std::exception& e) {
                    std::fprintf(stderr, "  Qwen4 --kv nvfp4 --batch 2 failed: %s\n", e.what());
                }
                expect(batch_ok, "NVFP4 KV: Qwen4 --batch 2 multi-sequence matches single-sequence logits");

                // --kv-resident 24 streaming across ring wraparound (23 + 11 + 3 = 37 > 24)
                bool stream_ok = false;
                try {
                    auto eng = Engine::open(make_q4_opts(KvFmt::kNvfp4, 0, 24, false));
                    eng->eval(prompt.data(), (int) prompt.size(), true);
                    eng->eval(turn2.data(), (int) turn2.size(), true);
                    for (int32_t tok : dec_toks) eng->eval(&tok, 1, true);
                    double md = 0.0;
                    for (int v = 0; v < eng->n_vocab(); ++v)
                        md = std::max(md, std::fabs((double) eng->logits()[v] - (double) logits_nvfp4_end[(size_t) v]));
                    stream_ok = std::isfinite(md) && md < 1e-3;
                } catch (const std::exception& e) {
                    std::fprintf(stderr, "  Qwen4 --kv nvfp4 --kv-resident 24 failed: %s\n", e.what());
                }
                expect(stream_ok, "NVFP4 KV: Qwen4 --kv-resident 24 ring streaming matches resident logits");

                // --kv-resident 24, each KV format: the cells gathered on the card (a read's gather once a layer and call, a token's
                // gather into rows of its own, the cache of older cells) match the resident cache, also after a rewind
                // (load_state + load_rows) that rewrites cells the cache of older cells held, continued through eval()
                // rather than read().
                {
                    // 20 tokens decoded past 70 put cells from 40 on behind the ring (90 - 24) into the cache of older
                    // cells; alt runs past the ring from the rewind (40 + 40 > 40 + 24), so those cells, rewritten,
                    // are behind it again: a cache the rewind left in place would give the old ones
                    std::vector<int32_t> long_p(70), alt(40), dec2(20);
                    for (int i = 0; i < 70; ++i) long_p[(size_t) i] = (i * 11 + 5) % 64;
                    for (int i = 0; i < 40; ++i) alt[(size_t) i] = (i * 13 + 7) % 64;
                    for (int i = 0; i < 20; ++i) dec2[(size_t) i] = (i * 17 + 3) % 64;
                    const int n_after = 6;
                    auto scenario = [&](KvFmt fmt, int resident, std::vector<float>& mid, std::vector<float>& end) {
                        Options o = make_q4_opts(fmt, 0, resident, false);
                        o.kv_grow = true;   // --kv-resident streams only a growing cache (Engine drops it otherwise)
                        auto eng = Engine::open(o);
                        if (!eng->read(long_p.data(), 40)) return false;
                        std::vector<uint8_t> rows((size_t) 40 * eng->row_bytes()), st(eng->state_bytes());
                        eng->save_rows(0, 40, rows.data());
                        eng->save_state(st.data());
                        if (!eng->read(long_p.data() + 40, 30)) return false;
                        for (int32_t tok : dec2) eng->eval(&tok, 1, true);
                        mid.assign(eng->logits(), eng->logits() + eng->n_vocab());
                        eng->load_state(st.data(), 40);
                        eng->load_rows(rows.data(), 0, 40, 0, 40);
                        eng->eval(alt.data(), (int) alt.size(), false);
                        for (int i = 0; i < n_after; ++i) eng->eval(&dec2[(size_t) i], 1, true);
                        end.assign(eng->logits(), eng->logits() + eng->n_vocab());
                        return eng->pos() == 40 + (int64_t) alt.size() + n_after;
                    };
                    auto maxdiff = [](const std::vector<float>& a, const std::vector<float>& b) {
                        double md = a.size() == b.size() && !a.empty() ? 0.0 : INFINITY;
                        for (size_t v = 0; v < a.size() && v < b.size(); ++v)
                            md = std::max(md, std::fabs((double) a[v] - (double) b[v]));
                        return md;
                    };
                    const std::pair<KvFmt, const char*> fmts[] = {
                        {KvFmt::kQ8_0, "Q8_0"}, {KvFmt::kQ4_0, "Q4_0"}, {KvFmt::kK8V4, "K8V4"}, {KvFmt::kFp16, "FP16"}, {KvFmt::kNvfp4, "NVFP4"}};
                    for (const auto& [fmt, name] : fmts) {
                        std::vector<float> rm, re, gm, ge;
                        bool ran = false;
                        double d_m = INFINITY, d_e = INFINITY;
                        try {
                            ran = scenario(fmt, 0, rm, re) && scenario(fmt, 24, gm, ge);
                            d_m = maxdiff(rm, gm), d_e = maxdiff(re, ge);
                        } catch (const std::exception& e) {
                            std::fprintf(stderr, "  Qwen4 %s --kv-resident 24 QSA gather failed: %s\n", name, e.what());
                        }
                        std::fprintf(stderr, "  %s QSA gather vs resident: %.3e / %.3e\n", name, d_m, d_e);
                        // the gathered cells are the resident cache's bytes in the same order, through the same
                        // attend kernel: bit-exact
                        const std::string what = std::string(name) + " KV: Qwen4 --kv-resident 24 QSA gather on the "
                                                 "card matches resident logits bit-exact, also after a rewind through eval()";
                        expect(ran && d_m == 0.0 && d_e == 0.0, what.c_str());
                    }
                }

                // Default-off (--kv fp16) path remains deterministic and unaffected
                bool fp16_ok = false;
                try {
                    auto e1 = Engine::open(make_q4_opts(KvFmt::kFp16, 0, 0, true));
                    e1->eval(prompt.data(), (int) prompt.size(), true);
                    e1->eval(dec_toks, 1, true);
                    std::vector<float> a(e1->logits(), e1->logits() + e1->n_vocab());
                    auto e2 = Engine::open(make_q4_opts(KvFmt::kFp16, 0, 0, true));
                    e2->eval(prompt.data(), (int) prompt.size(), true);
                    e2->eval(dec_toks, 1, true);
                    std::vector<float> b(e2->logits(), e2->logits() + e2->n_vocab());
                    fp16_ok = (a == b) && !a.empty() && std::isfinite(a[0]);
                } catch (const std::exception& e) {
                    std::fprintf(stderr, "  Qwen4 default FP16 check failed: %s\n", e.what());
                }
                expect(fp16_ok, "NVFP4 KV: default-off (--kv fp16) path stays bit-exact deterministic");
            }

            // 8c. Synthetic Qwen4 with the attention cache in RAM (--kv-resident --kv-block-cache [--kv-block-stage-above]) against the
            //     resident q8_0 cache.  Staged: the logits are the resident cache's bit for bit before and after the cut, across a
            //     promote and across a reset.  Not staged (the prompt is read through the cut cache): the usual tolerance.
            {
                constexpr int kRing = 128, kCache = 32, kBypass = 16;
                struct HkFmt { KvFmt fmt; const char* name; };
                auto make_hk_opts = [&](bool cache, int stage_above, KvFmt fmt) {
                    Options o;
                    o.model = qwen4_path.string();
                    o.max_context = 512;
                    o.prompt_batch = 64;
                    o.graphs = true;
                    o.kv_grow = true;
                    o.kv_format = fmt;
                    if (cache) {
                        o.kv_resident = kRing + 4 * (kCache + kBypass);
                        o.kv_block_cache = kCache;
                        o.kv_block_bypass = kBypass;
                        o.kv_stage_above = stage_above;
                    }
                    return o;
                };
                // (a call takes at most prompt_batch tokens: a prompt goes in in pieces, the last one asking for the logits)
                const auto feed = [](Engine& e, const int32_t* ids, int n) {
                    for (int off = 0; off < n; off += 64) e.eval(ids + off, std::min(64, n - off), off + 64 >= n);
                };
                std::vector<int32_t> long_prompt(300);
                for (int i = 0; i < 300; ++i) long_prompt[(size_t) i] = (i * 7 + 3) % 64;
                std::vector<int32_t> dec(12);
                for (int i = 0; i < 12; ++i) dec[(size_t) i] = (i * 13 + 5) % 64;
                const auto maxdiff = [](const float* a, const std::vector<float>& b) {
                    double md = 0.0;
                    for (size_t v = 0; v < b.size(); ++v) md = std::max(md, std::fabs((double) a[v] - (double) b[v]));
                    return md;
                };
                // Bit for bit is checked with the default-on fused attention kernel (STRATA_QSA_V3) off, the way the other parity
                // checks roll the default-on switches back: the plain path's fused gate and quantize epilogue rounds differently
                // from the cut path's (separate) gate, which is a property of that switch, not of the cache (qwen4_test's
                // hk_translate_bits checks the cache's kernels against the same kernels with the switch on).
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_SYCL)
                q4_qsa_v3_override(0);
#endif
                for (const HkFmt& F : {HkFmt{KvFmt::kQ8_0, "q8_0"}, HkFmt{KvFmt::kFp16, "fp16"}, HkFmt{KvFmt::kNvfp4, "nvfp4"}, HkFmt{KvFmt::kQ4_0, "q4_0"}, HkFmt{KvFmt::kK8V4, "k8v4"}}) {
                const std::string P = std::string("Host-KV cache (") + F.name + "): ";
                std::vector<float> ref_prompt, ref_5, ref_12;
                bool ref_ok = false;
                try {
                    auto eng = Engine::open(make_hk_opts(false, 0, F.fmt));
                    feed(*eng, long_prompt.data(), (int) long_prompt.size());
                    ref_prompt.assign(eng->logits(), eng->logits() + eng->n_vocab());
                    for (int i = 0; i < 12; ++i) {
                        eng->eval(&dec[(size_t) i], 1, true);
                        if (i == 4) ref_5.assign(eng->logits(), eng->logits() + eng->n_vocab());
                    }
                    ref_12.assign(eng->logits(), eng->logits() + eng->n_vocab());
                    ref_ok = !ref_12.empty() && std::isfinite(ref_12[0]) && std::isfinite(ref_prompt[0]);
                } catch (const std::exception& e) {
                    std::fprintf(stderr, "  Qwen4 resident reference failed: %s\n", e.what());
                }
                expect(ref_ok, (P + "Qwen4 resident reference runs (300-token prompt past 19 tokens of QSA, 12 decodes)").c_str());

                bool whole_ok = false, cut_ok = false, ring_ok = false, promote_ok = false, reset_ok = false, recut_ok = false;
                double d_whole = -1, d_ring = -1, d_promote = -1, d_reset = -1, d_recut = -1;
                try {
                    auto eng = Engine::open(make_hk_opts(true, 100, F.fmt));
                    feed(*eng, long_prompt.data(), (int) long_prompt.size());
                    d_whole = maxdiff(eng->logits(), ref_prompt);
                    whole_ok = d_whole <= 1e-6 && !eng->kv_demoted();   // below the cut the plain path: the same logits
                    eng->demote_kv();
                    cut_ok = eng->kv_demoted();                          // 300 tokens >= 100: cut (the ring is 128: cold cells exist)
                    for (int i = 0; i < 5; ++i) eng->eval(&dec[(size_t) i], 1, true);
                    d_ring = maxdiff(eng->logits(), ref_5);
                    ring_ok = d_ring <= 1e-6;                            // decoding through the ring and the block cache, in graphs
                    eng->promote_kv();
                    promote_ok = !eng->kv_demoted();
                    for (int i = 5; i < 12; ++i) eng->eval(&dec[(size_t) i], 1, true);
                    d_promote = maxdiff(eng->logits(), ref_12);
                    promote_ok = promote_ok && d_promote <= 1e-6;        // the cache whole again from the pinned rows
                    eng->reset();                                        // a new conversation
                    feed(*eng, long_prompt.data(), (int) long_prompt.size());
                    d_reset = maxdiff(eng->logits(), ref_prompt);
                    reset_ok = d_reset <= 1e-6 && !eng->kv_demoted();
                    eng->demote_kv();
                    for (int i = 0; i < 12; ++i) eng->eval(&dec[(size_t) i], 1, true);
                    d_recut = maxdiff(eng->logits(), ref_12);
                    recut_ok = eng->kv_demoted() && d_recut <= 1e-6;
                } catch (const std::exception& e) {
                    std::fprintf(stderr, "  Qwen4 --kv-block-stage-above failed: %s\n", e.what());
                }
                expect(whole_ok, (P + "--kv-block-stage-above reads a prompt with the cache whole: the resident cache's logits").c_str());
                expect(cut_ok, (P + "--kv-block-stage-above cuts the cache once the prompt has ended at N tokens or more").c_str());
                expect(ring_ok, (P + "decoding on the ring and the block cache (graphs) gives the resident cache's logits bit for bit").c_str());
                expect(promote_ok, (P + "promote_kv() maps the cache whole again from the pinned rows: the same logits").c_str());
                expect(reset_ok, (P + "a new conversation reads its prompt with the cache whole again").c_str());
                expect(recut_ok, (P + "cut again after a reset: the same logits as the resident cache").c_str());
                if (!(whole_ok && ring_ok && promote_ok && reset_ok && recut_ok))
                    std::fprintf(stderr, "  max |dlogit|: prompt %g, ring %g, promote %g, reset %g, recut %g\n", d_whole, d_ring, d_promote, d_reset, d_recut);

                // Not staged: the prompt is read through the cut cache (the gather path), so the arithmetic of its attention differs a
                // little; the decodes that follow run on the block cache.
                bool cold_ok = false;
                double d_cold = -1;
                try {
                    auto eng = Engine::open(make_hk_opts(true, 0, F.fmt));
                    feed(*eng, long_prompt.data(), (int) long_prompt.size());
                    for (int i = 0; i < 12; ++i) eng->eval(&dec[(size_t) i], 1, true);
                    d_cold = maxdiff(eng->logits(), ref_12);
                    cold_ok = std::isfinite(d_cold) && d_cold < 1e-3;
                } catch (const std::exception& e) {
                    std::fprintf(stderr, "  Qwen4 --kv-block-cache (not staged) failed: %s\n", e.what());
                }
                expect(cold_ok, (P + "--kv-block-cache without staging matches the resident cache's logits within 1e-3").c_str());
                if (!cold_ok) std::fprintf(stderr, "  max |dlogit| %g\n", d_cold);

                if (F.fmt == KvFmt::kQ8_0) {
                // Refused combinations
                bool fmt_refused = false, nocache_stage_ok = false;
                try {
                    Engine::open(make_hk_opts(true, 100, KvFmt::kInt8));
                } catch (const std::exception&) { fmt_refused = true; }
                try {   // --kv-block-stage-above without a block cache is a plain run
                    Options o = make_hk_opts(false, 0, F.fmt);
                    o.kv_stage_above = 100;
                    auto eng = Engine::open(o);
                    feed(*eng, long_prompt.data(), (int) long_prompt.size());
                    eng->demote_kv();
                    nocache_stage_ok = !eng->kv_demoted() && maxdiff(eng->logits(), ref_prompt) <= 1e-6;
                } catch (const std::exception& e) {
                    std::fprintf(stderr, "  Qwen4 --kv-block-stage-above without a cache failed: %s\n", e.what());
                }
                expect(fmt_refused, (P + "--kv-block-cache with --kv int8 is refused").c_str());
                expect(nocache_stage_ok, (P + "--kv-block-stage-above without --kv-block-cache changes nothing").c_str());

                }

                // A ring rebuilt at the cut in several chunks: 3,000 tokens in a 2,048-row ring leave the position off the ring's
                // start, so the rows of the pinned cache come back in two pieces (1,096 and 952 rows) through the one Q4_0 stage
                // buffer of a Q4_0 cache.  (Found with real weights: a 6K prompt in a 4,096-row ring gave other tokens than the
                // resident cache because the second copy overwrote the stage before the first piece was converted.)
                {
                    bool chunks_ok = false;
                    double d_chunks = -1;
                    try {
                        constexpr int kBigRing = 2048, kBigPrompt = 3000;
                        std::vector<int32_t> big(kBigPrompt);
                        for (int i = 0; i < kBigPrompt; ++i) big[(size_t) i] = (i * 7 + 3) % 64;
                        const auto big_opts = [&](bool cache) {
                            Options o = make_hk_opts(cache, 100, F.fmt);
                            o.max_context = 4096;
                            if (cache) o.kv_resident = kBigRing + 4 * (kCache + kBypass);
                            return o;
                        };
                        std::vector<float> want;
                        {
                            auto ref = Engine::open(big_opts(false));
                            feed(*ref, big.data(), kBigPrompt);
                            for (int i = 0; i < 12; ++i) ref->eval(&dec[(size_t) i], 1, true);
                            want.assign(ref->logits(), ref->logits() + ref->n_vocab());
                        }
                        auto eng = Engine::open(big_opts(true));
                        feed(*eng, big.data(), kBigPrompt);
                        eng->demote_kv();
                        for (int i = 0; i < 12; ++i) eng->eval(&dec[(size_t) i], 1, true);
                        d_chunks = maxdiff(eng->logits(), want);
                        chunks_ok = eng->kv_demoted() && d_chunks <= 1e-6;
                    } catch (const std::exception& e) {
                        std::fprintf(stderr, "  Qwen4 host-KV multi-chunk ring rebuild failed: %s\n", e.what());
                    }
                    expect(chunks_ok, (P + "a ring rebuilt at the cut in several chunks (3,000 tokens, 2,048-row ring) gives the resident cache's logits").c_str());
                    if (!chunks_ok) std::fprintf(stderr, "  multi-chunk ring: max |dlogit| %g\n", d_chunks);
                }

                // A conversation rewound with load_state() (no rows loaded: the new tokens overwrite the cells) must not read a block that
                // was cached before the rewind.  Both engines do the same: read 24 tokens, decode 280 (cells 24..239 go cold and blocks of
                // them are cached), rewind to 24, decode 280 other tokens (every cell after 24 changes), decode 60 more (the rewritten
                // cells are cold again and are read through the cache).
                const auto rewind_run = [&](bool cache) {
                    Options ro = make_hk_opts(cache, 10, F.fmt);
                    ro.model = qwen4_wide_path.string();
                    ro.max_context = 1024;
                    if (cache) {   // room for the blocks of a whole step (up to ~90 cold ones) in the cache and its bypass
                        ro.kv_block_cache = 128;
                        ro.kv_block_bypass = 32;
                        ro.kv_resident = kRing + 4 * (128 + 32);
                    }
                    auto eng = Engine::open(ro);
                    feed(*eng, long_prompt.data(), 24);
                    if (cache) eng->demote_kv();
                    std::vector<uint8_t> snap(eng->state_bytes());
                    eng->save_state(snap.data());
                    for (int i = 0; i < 280; ++i) {
                        const int32_t t = (i * 13 + 5) % 64;
                        eng->eval(&t, 1, true);
                    }
                    eng->load_state(snap.data(), 24);
                    for (int i = 0; i < 280; ++i) {
                        const int32_t t = (i * 17 + 9 + i / 7) % 64;
                        eng->eval(&t, 1, true);
                    }
                    for (int i = 0; i < 60; ++i) {
                        const int32_t t = (i * 11 + 2) % 64;
                        eng->eval(&t, 1, true);
                    }
                    return std::vector<float>(eng->logits(), eng->logits() + eng->n_vocab());
                };
                bool rewind_ok = false;
                double d_rewind = -1;
                try {
                    const std::vector<float> a = rewind_run(false);
                    const std::vector<float> b = rewind_run(true);
                    d_rewind = maxdiff(b.data(), a);
                    rewind_ok = !a.empty() && std::isfinite(a[0]) && d_rewind <= 1e-4;
                } catch (const std::exception& e) {
                    std::fprintf(stderr, "  Qwen4 host-KV rewind failed: %s\n", e.what());
                }
                expect(rewind_ok, (P + "a conversation rewound with load_state() gives the resident cache's logits").c_str());
                if (!rewind_ok) std::fprintf(stderr, "  rewind: max |dlogit| %g\n", d_rewind);
                }

#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_SYCL)
                q4_qsa_v3_override(-1);
#endif
            }
        }
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
        // 8e. Opt-in CUDA/HIP native FP16 QSA indexer idx_pool (STRATA_POLY_IDX_POOL_FP16=1, idx_dim=128):
        //     solo --kv nvfp4 (SM80+) / q8_0 --kv-block-cache (prefill + decode + park/restore card-row round-trip +
        //     FP32->FP16 cross-restore) and --batch 2 concurrent step (exercising d_seg_slots_ guard + seqs_f16).
        {
            const fs::path qwen4_idx128_path = tmp.path / "qwen4_idx128.gguf";
            write_synthetic_qwen4_nvfp4(qwen4_idx128_path, 16, 128);
            struct CudaIdxF16Guard {
                explicit CudaIdxF16Guard(int mode) { Qwen4::cuda_idx_pool_fp16_override(mode); }
                ~CudaIdxF16Guard() { Qwen4::cuda_idx_pool_fp16_override(-1); }
            };
            const KvFmt fmt = is_cuda_sm80 ? KvFmt::kNvfp4 : KvFmt::kQ8_0;
            constexpr int kRing = 128, kCache = 32, kBypass = 16;
            auto make_idx16_opts = [&](bool block_cache, int batch, bool graphs) {
                Options o;
                o.model = qwen4_idx128_path.string();
                o.max_context = 512;
                o.prompt_batch = 64;
                o.graphs = graphs;
                o.kv_grow = true;
                o.batch = batch;
                o.kv_format = fmt;
                if (block_cache) {
                    o.kv_resident = kRing + 4 * (kCache + kBypass);
                    o.kv_block_cache = kCache;
                    o.kv_block_bypass = kBypass;
                    o.kv_stage_above = 0;
                }
                return o;
            };
            auto feed = [](Engine& e, const int32_t* ids, int n) {
                for (int off = 0; off < n; off += 64) e.eval(ids + off, std::min(64, n - off), off + 64 >= n);
            };
            auto maxdiff = [](const float* a, const std::vector<float>& b) {
                double md = 0.0;
                for (size_t v = 0; v < b.size(); ++v) md = std::max(md, std::fabs((double) a[v] - (double) b[v]));
                return md;
            };
            auto all_finite = [](const std::vector<float>& v) {
                if (v.empty()) return false;
                for (float x : v) if (!std::isfinite(x)) return false;
                return true;
            };

            std::vector<int32_t> prompt_hk(160);
            for (int i = 0; i < 160; ++i) prompt_hk[(size_t) i] = (i * 7 + 3) % 64;
            const int32_t dec_toks[4] = {17, 29, 41, 13};

            // Default OFF check before overriding
            expect(!Qwen4::cuda_idx_pool_fp16_enabled() ||
                   (std::getenv("STRATA_POLY_IDX_POOL_FP16") && std::getenv("STRATA_POLY_IDX_POOL_FP16")[0] == '1'),
                   "QSA idx_pool FP16: default OFF when STRATA_POLY_IDX_POOL_FP16 is unset");

            bool solo_ok = false, cross_ok = false, batch_ok = false;
            double d_snap = -1.0, d_cross = -1.0, d_vs_f32 = -1.0, d_batch_solo = -1.0, d_batch_pair = -1.0;
            try {
                // FP32 baseline with --kv-block-cache
                size_t rb_f32 = 0;
                std::vector<uint8_t> f32_rows, f32_state;
                std::vector<float> logits_f32;
                {
                    CudaIdxF16Guard g(0);
                    auto eng = Engine::open(make_idx16_opts(/*block_cache=*/true, /*batch=*/0, /*graphs=*/true));
                    rb_f32 = eng->row_bytes();
                    feed(*eng, prompt_hk.data(), (int) prompt_hk.size());
                    f32_rows.resize(prompt_hk.size() * rb_f32);
                    f32_state.resize(eng->state_bytes());
                    eng->save_rows(0, (int64_t) prompt_hk.size(), f32_rows.data());
                    eng->save_state(f32_state.data());
                    for (int32_t tok : dec_toks) eng->eval(&tok, 1, true);
                    logits_f32.assign(eng->logits(), eng->logits() + eng->n_vocab());
                }

                // FP16 candidate: solo --kv-block-cache + park/restore + FP32->FP16 cross-restore
                {
                    CudaIdxF16Guard g(1);
                    const char* cidx_env = std::getenv("STRATA_POLY_COMPACT_IDX_SAVE");
                    const bool compact_idx_on = (cidx_env && cidx_env[0] == '1');
                    auto eng = Engine::open(make_idx16_opts(/*block_cache=*/true, /*batch=*/0, /*graphs=*/true));
                    const bool rb_match = (eng->row_bytes() == rb_f32);
                    const bool rb_ok = compact_idx_on ? true : rb_match;
                    feed(*eng, prompt_hk.data(), (int) prompt_hk.size());
                    std::vector<uint8_t> f16_rows(prompt_hk.size() * eng->row_bytes());
                    std::vector<uint8_t> f16_state(eng->state_bytes());
                    eng->save_rows(0, (int64_t) prompt_hk.size(), f16_rows.data());
                    eng->save_state(f16_state.data());
                    for (int32_t tok : dec_toks) eng->eval(&tok, 1, true);
                    std::vector<float> logits_f16(eng->logits(), eng->logits() + eng->n_vocab());

                    // Self park/restore round-trip (FP16 -> FP32 card rows -> FP16)
                    eng->reset();
                    eng->load_rows(f16_rows.data(), 0, (int64_t) prompt_hk.size(), 0, (int64_t) prompt_hk.size());
                    eng->load_state(f16_state.data(), (int64_t) prompt_hk.size());
                    for (int32_t tok : dec_toks) eng->eval(&tok, 1, true);
                    d_snap = maxdiff(eng->logits(), logits_f16);

                    // Cross-mode restore: FP32 saved card rows -> FP16 engine (skipped if STRATA_POLY_COMPACT_IDX_SAVE=1
                    // produced compact FP32 row width, which intentionally differs from non-compact FP16 row width).
                    if (rb_match) {
                        eng->reset();
                        eng->load_rows(f32_rows.data(), 0, (int64_t) prompt_hk.size(), 0, (int64_t) prompt_hk.size());
                        eng->load_state(f32_state.data(), (int64_t) prompt_hk.size());
                        for (int32_t tok : dec_toks) eng->eval(&tok, 1, true);
                        d_cross = maxdiff(eng->logits(), logits_f16);
                        cross_ok = std::isfinite(d_cross) && d_cross < 1e-4;
                    } else {
                        cross_ok = compact_idx_on;
                    }

                    d_vs_f32 = maxdiff(logits_f16.data(), logits_f32);
                    solo_ok = rb_ok && all_finite(logits_f32) && all_finite(logits_f16) &&
                              std::isfinite(d_snap) && d_snap < 1e-4 &&
                              std::isfinite(d_vs_f32) && d_vs_f32 < 0.5;
                }

                // FP16 candidate: --batch 2 concurrent step (ring == 0, exercises d_seg_slots_ guard + seqs_f16)
                {
                    CudaIdxF16Guard g(1);
                    std::vector<int32_t> p48(48);
                    for (int i = 0; i < 48; ++i) p48[(size_t) i] = (i * 11 + 5) % 64;
                    std::vector<float> solo_r0;
                    {
                        auto solo = Engine::open(make_idx16_opts(/*block_cache=*/false, /*batch=*/0, /*graphs=*/false));
                        solo->eval(p48.data(), (int) p48.size(), true);
                        for (int32_t tok : dec_toks) solo->eval(&tok, 1, true);
                        solo_r0.assign(solo->logits(), solo->logits() + solo->n_vocab());
                    }
                    auto eng = Engine::open(make_idx16_opts(/*block_cache=*/false, /*batch=*/2, /*graphs=*/false));
                    eng->bind(0);
                    eng->eval(p48.data(), (int) p48.size(), true);
                    eng->bind(1);
                    eng->eval(p48.data(), (int) p48.size(), true);
                    for (int32_t tok : dec_toks) {
                        const int seqs[2] = {0, 1};
                        const int32_t toks[2] = {tok, tok};
                        eng->step(seqs, toks, 2);
                    }
                    std::vector<float> l0(eng->logits_of(0), eng->logits_of(0) + eng->n_vocab());
                    std::vector<float> l1(eng->logits_of(1), eng->logits_of(1) + eng->n_vocab());
                    d_batch_solo = std::max(maxdiff(l0.data(), solo_r0), maxdiff(l1.data(), solo_r0));
                    d_batch_pair = maxdiff(l0.data(), l1);
                    batch_ok = all_finite(solo_r0) && all_finite(l0) && all_finite(l1) &&
                               std::isfinite(d_batch_pair) && d_batch_pair < 1e-4 &&
                               std::isfinite(d_batch_solo) && d_batch_solo < 1e-3;
                }
            } catch (const std::exception& e) {
                std::fprintf(stderr, "  8e QSA idx_pool FP16 E2E failed: %s\n", e.what());
            }
            if (!(solo_ok && cross_ok && batch_ok)) {
                std::fprintf(stderr, "  8e diag: d_snap=%.3e d_cross=%.3e d_vs_f32=%.3e d_batch_solo=%.3e d_batch_pair=%.3e\n",
                             d_snap, d_cross, d_vs_f32, d_batch_solo, d_batch_pair);
            }
            expect(solo_ok, "QSA idx_pool FP16: solo block-cache prefill+decode+park/restore matches FP32 card-row contract");
            expect(cross_ok, "QSA idx_pool FP16: FP32 saved card rows restore cleanly into FP16 idx_pool engine");
            expect(batch_ok, "QSA idx_pool FP16: --batch 2 concurrent step matches solo FP16 logits");
        }
#endif
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
        // 8d. Multi-sequence shared host-KV (--batch 2 --kv-block-cache 1024 --batch-mtp, pos > kBatchBlockRing):
        //     greedy parity + close logits vs whole-VRAM baseline across NVFP4 & Q8_0 for staggered decode,
        //     copy_seq + diverge + reset + reuse, park/restore (save_rows/load_rows), in-place load_state rewind
        //     without reset(), and release_kv() + slot reuse.
        {
            const fs::path qwen4_bhk_path = tmp.path / "qwen4_batch_hk.gguf";
            write_synthetic_qwen4_nvfp4(qwen4_bhk_path, /*idx_top_k=*/64, /*with_draft=*/true);
            struct BhkFmt { KvFmt fmt; const char* name; };
            std::vector<BhkFmt> bhk_fmts;
            if (is_cuda_sm80) bhk_fmts.push_back({KvFmt::kNvfp4, "nvfp4"});
            bhk_fmts.push_back({KvFmt::kQ8_0, "q8_0"});

            const auto feed_chunks = [](Engine& e, const std::vector<int32_t>& ids) {
                const int n = (int) ids.size();
                for (int off = 0; off < n; off += 64)
                    e.eval(ids.data() + off, std::min(64, n - off), off + 64 >= n);
            };
            const auto max_logit_diff = [](const std::vector<float>& a, const std::vector<float>& b) {
                double md = 0.0;
                const size_t n = std::min(a.size(), b.size());
                for (size_t i = 0; i < n; ++i) md = std::max(md, std::fabs((double) a[i] - (double) b[i]));
                return md;
            };
            std::vector<int32_t> prompt_a(1152), prompt_b(1100), prompt_c(1088);
            for (size_t i = 0; i < prompt_a.size(); ++i) prompt_a[i] = (int32_t) ((i * 7 + 3) % 64);
            for (size_t i = 0; i < prompt_b.size(); ++i) prompt_b[i] = (int32_t) ((i * 11 + 5) % 64);
            for (size_t i = 0; i < prompt_c.size(); ++i) prompt_c[i] = (int32_t) ((i * 13 + 17) % 64);

            // Helper: run N rounds of staggered 2-seq greedy decode with --batch-mtp (draft_many + step + keep_step).
            struct DecTrace {
                std::vector<int32_t> toks0, toks1;
                std::vector<float> logits0, logits1;
                int64_t pos0 = 0, pos1 = 0;
                bool mtp_active = false;
            };
            const auto run_mtp_rounds = [&](Engine& eng, int32_t next0, int32_t next1, int rounds, DecTrace& tr) {
                const int seqs[2] = {0, 1};
                int32_t cur[2] = {next0, next1};
                tr.mtp_active = eng.steps_guesses();
                for (int r = 0; r < rounds; ++r) {
                    int32_t guesses[2] = {-1, -1};
                    if (tr.mtp_active) eng.draft_many(seqs, cur, 2, guesses);
                    eng.step(seqs, cur, 2, tr.mtp_active ? guesses : nullptr);
                    const int row0_idx = 0;
                    const int row1_idx = (tr.mtp_active && guesses[0] >= 0) ? 2 : 1;
                    const int32_t p0 = most_likely(eng.logits_of(row0_idx), eng.n_vocab());
                    const int32_t p1 = most_likely(eng.logits_of(row1_idx), eng.n_vocab());
                    int kept[2] = {1, 1};
                    int32_t nxt[2] = {p0, p1};
                    tr.toks0.push_back(p0);
                    tr.toks1.push_back(p1);
                    if (tr.mtp_active && guesses[0] >= 0 && p0 == guesses[0]) {
                        kept[0] = 2;
                        nxt[0] = most_likely(eng.logits_of(row0_idx + 1), eng.n_vocab());
                        tr.toks0.push_back(nxt[0]);
                    }
                    if (tr.mtp_active && guesses[1] >= 0 && p1 == guesses[1]) {
                        kept[1] = 2;
                        nxt[1] = most_likely(eng.logits_of(row1_idx + 1), eng.n_vocab());
                        tr.toks1.push_back(nxt[1]);
                    }
                    if (r + 1 == rounds) {
                        const int last0 = row0_idx + (kept[0] - 1);
                        const int last1 = row1_idx + (kept[1] - 1);
                        tr.logits0.assign(eng.logits_of(last0), eng.logits_of(last0) + eng.n_vocab());
                        tr.logits1.assign(eng.logits_of(last1), eng.logits_of(last1) + eng.n_vocab());
                    }
                    if (tr.mtp_active) eng.keep_step(kept);
                    cur[0] = nxt[0];
                    cur[1] = nxt[1];
                }
                eng.bind(0);
                tr.pos0 = eng.pos();
                eng.bind(1);
                tr.pos1 = eng.pos();
                eng.bind(0);
            };

            for (const BhkFmt& F : bhk_fmts) {
                const std::string P = std::string("Batch host-KV (") + F.name + "): ";
                const double tol = (F.fmt == KvFmt::kNvfp4) ? 1e-3 : 5e-3;
                const auto make_bhk_opts = [&](bool hostkv) {
                    Options o;
                    o.model = qwen4_bhk_path.string();
                    o.max_context = 2048;
                    o.prompt_batch = 64;
                    o.batch = 2;
                    o.batch_mtp = true;
                    o.graphs = true;
                    o.kv_grow = true;
                    o.kv_format = F.fmt;
                    if (hostkv) {
                        o.kv_block_cache = 1024;
                        o.kv_resident = Engine::kBatchBlockRing;
                        o.kv_block_bypass = 64;
                        o.kv_stage_above = 0;
                    }
                    return o;
                };

                // 8d-1: Staggered multi-seq decode past kBatchBlockRing with --batch-mtp + CUDA graphs
                {
                    bool ok = false;
                    double d0 = -1.0, d1 = -1.0;
                    try {
                        const auto run = [&](bool hostkv) {
                            DecTrace tr;
                            auto eng = Engine::open(make_bhk_opts(hostkv));
                            eng->bind(0);
                            feed_chunks(*eng, prompt_a);
                            const int32_t t0 = most_likely(eng->logits(), eng->n_vocab());
                            eng->bind(1);
                            feed_chunks(*eng, prompt_b);
                            const int32_t t1 = most_likely(eng->logits(), eng->n_vocab());
                            eng->bind(0);
                            tr.toks0.push_back(t0);
                            tr.toks1.push_back(t1);
                            run_mtp_rounds(*eng, t0, t1, 16, tr);
                            return tr;
                        };
                        const DecTrace ref = run(false);
                        const DecTrace got = run(true);
                        d0 = max_logit_diff(got.logits0, ref.logits0);
                        d1 = max_logit_diff(got.logits1, ref.logits1);
                        ok = got.mtp_active && ref.mtp_active && got.pos0 == ref.pos0 && got.pos1 == ref.pos1 &&
                             got.pos0 > 1152 && got.pos1 > 1100 && got.toks0 == ref.toks0 && got.toks1 == ref.toks1 &&
                             !got.logits0.empty() && std::isfinite(got.logits0[0]) && std::isfinite(got.logits1[0]) &&
                             d0 <= tol && d1 <= tol;
                        if (!ok) {
                            std::fprintf(stderr, "  8d-1 %smismatch: mtp=%d/%d pos0=%lld/%lld pos1=%lld/%lld "
                                                 "toks0=%zu/%zu toks1=%zu/%zu d0=%g d1=%g\n",
                                         P.c_str(), (int) got.mtp_active, (int) ref.mtp_active, (long long) got.pos0,
                                         (long long) ref.pos0, (long long) got.pos1, (long long) ref.pos1,
                                         got.toks0.size(), ref.toks0.size(), got.toks1.size(), ref.toks1.size(), d0, d1);
                        }
                    } catch (const std::exception& e) {
                        std::fprintf(stderr, "  8d-1 %sstaggered decode failed: %s\n", P.c_str(), e.what());
                    }
                    expect(ok, (P + "8d-1 --batch 2 --kv-block-cache 1024 --batch-mtp matches whole-VRAM baseline past ring").c_str());
                }

                // 8d-2: copy_seq(0, 1) + diverge + reset(0) + reuse seq 0 -> zero stale cache cross-contamination
                {
                    bool ok = false;
                    double d0 = -1.0, d1 = -1.0;
                    try {
                        const auto run = [&](bool hostkv) {
                            DecTrace tr;
                            auto eng = Engine::open(make_bhk_opts(hostkv));
                            eng->bind(0);
                            feed_chunks(*eng, prompt_a);
                            eng->copy_seq(0, 1);
                            const int seqs[2] = {0, 1};
                            int32_t last0 = 1, last1 = 29;
                            for (int r = 0; r < 8; ++r) {
                                const int32_t feed_t[2] = {(int32_t) ((r * 3 + 1) % 64), (int32_t) ((r * 5 + 29) % 64)};
                                eng->step(seqs, feed_t, 2);
                                last0 = most_likely(eng->logits_of(0), eng->n_vocab());
                                last1 = most_likely(eng->logits_of(1), eng->n_vocab());
                            }
                            // Reset seq 0 and reuse with completely different prompt > ring; seq 1 remains active.
                            eng->bind(0);
                            eng->reset();
                            feed_chunks(*eng, prompt_c);
                            last0 = most_likely(eng->logits(), eng->n_vocab());
                            tr.toks0.push_back(last0);
                            tr.toks1.push_back(last1);
                            run_mtp_rounds(*eng, last0, last1, 10, tr);
                            return tr;
                        };
                        const DecTrace ref = run(false);
                        const DecTrace got = run(true);
                        d0 = max_logit_diff(got.logits0, ref.logits0);
                        d1 = max_logit_diff(got.logits1, ref.logits1);
                        ok = got.pos0 == ref.pos0 && got.pos1 == ref.pos1 && got.toks0 == ref.toks0 &&
                             got.toks1 == ref.toks1 && !got.logits0.empty() && std::isfinite(got.logits0[0]) &&
                             std::isfinite(got.logits1[0]) && d0 <= tol && d1 <= tol;
                        if (!ok) {
                            std::fprintf(stderr, "  8d-2 %scopy/reset mismatch: pos0=%lld/%lld pos1=%lld/%lld "
                                                 "d0=%g d1=%g\n",
                                         P.c_str(), (long long) got.pos0, (long long) ref.pos0, (long long) got.pos1,
                                         (long long) ref.pos1, d0, d1);
                        }
                    } catch (const std::exception& e) {
                        std::fprintf(stderr, "  8d-2 %scopy_seq/reset failed: %s\n", P.c_str(), e.what());
                    }
                    expect(ok, (P + "8d-2 copy_seq(0,1) + diverge + reset(0) + reuse matches baseline with zero stale cache leak").c_str());
                }

                // 8d-3: save_rows/save_state (park seq 1) + clobber + reset + load_rows/load_state (restore) + continue decode
                {
                    bool ok = false;
                    double d0 = -1.0, d1 = -1.0;
                    try {
                        const auto run = [&](bool hostkv, bool do_park_restore) {
                            DecTrace tr;
                            auto eng = Engine::open(make_bhk_opts(hostkv));
                            eng->bind(0);
                            feed_chunks(*eng, prompt_a);
                            const int32_t t0 = most_likely(eng->logits(), eng->n_vocab());
                            eng->bind(1);
                            feed_chunks(*eng, prompt_b);
                            const int32_t t1 = most_likely(eng->logits(), eng->n_vocab());
                            if (do_park_restore) {
                                const int64_t n1 = eng->pos();
                                std::vector<uint8_t> rows_buf((size_t) n1 * eng->row_bytes());
                                std::vector<uint8_t> state_buf(eng->state_bytes());
                                eng->save_rows(0, n1, rows_buf.data());
                                eng->save_state(state_buf.data());
                                // Clobber seq 1 with unrelated long prompt & decode steps to exercise epoch invalidation.
                                eng->reset();
                                feed_chunks(*eng, prompt_c);
                                for (int r = 0; r < 4; ++r) {
                                    const int32_t ct = (int32_t) ((r * 7 + 2) % 64);
                                    eng->eval(&ct, 1, true);
                                }
                                eng->reset();
                                eng->load_rows(rows_buf.data(), 0, n1, 0, n1);
                                eng->load_state(state_buf.data(), n1);
                            }
                            eng->bind(0);
                            tr.toks0.push_back(t0);
                            tr.toks1.push_back(t1);
                            run_mtp_rounds(*eng, t0, t1, 10, tr);
                            return tr;
                        };
                        const DecTrace ref = run(false, false);
                        const DecTrace got = run(true, true);
                        d0 = max_logit_diff(got.logits0, ref.logits0);
                        d1 = max_logit_diff(got.logits1, ref.logits1);
                        ok = got.pos0 == ref.pos0 && got.pos1 == ref.pos1 && got.toks0 == ref.toks0 &&
                             got.toks1 == ref.toks1 && !got.logits0.empty() && std::isfinite(got.logits0[0]) &&
                             std::isfinite(got.logits1[0]) && d0 <= tol && d1 <= tol;
                        if (!ok) {
                            std::fprintf(stderr, "  8d-3 %spark/restore mismatch: pos0=%lld/%lld pos1=%lld/%lld "
                                                 "d0=%g d1=%g\n",
                                         P.c_str(), (long long) got.pos0, (long long) ref.pos0, (long long) got.pos1,
                                         (long long) ref.pos1, d0, d1);
                        }
                    } catch (const std::exception& e) {
                        std::fprintf(stderr, "  8d-3 %spark/restore failed: %s\n", P.c_str(), e.what());
                    }
                    expect(ok, (P + "8d-3 save_rows/save_state (park) + clobber + load_rows/load_state (restore) matches baseline").c_str());
                }

                // 8d-4: in-place load_state (turn_at rewind) without reset() while sibling seq stays live
                {
                    bool ok = false;
                    double d0 = -1.0, d1 = -1.0;
                    try {
                        const auto run = [&](bool hostkv, bool do_rewind) {
                            DecTrace tr;
                            auto eng = Engine::open(make_bhk_opts(hostkv));
                            eng->bind(0);
                            feed_chunks(*eng, prompt_a);
                            const int64_t rewind_pos = eng->pos();
                            std::vector<uint8_t> snap0(eng->state_bytes());
                            if (do_rewind) eng->save_state(snap0.data());
                            eng->bind(1);
                            feed_chunks(*eng, prompt_b);
                            const int32_t t1 = most_likely(eng->logits(), eng->n_vocab());
                            if (do_rewind) {
                                eng->bind(0);
                                for (int r = 0; r < 40; ++r) {
                                    const int32_t dt = (int32_t) ((r * 19 + 7) % 64);
                                    eng->eval(&dt, 1, true);
                                }
                                // In-place rewind without reset(): must rebuild ring + bump epoch on seq 0 only.
                                eng->load_state(snap0.data(), rewind_pos);
                            }
                            eng->bind(0);
                            int32_t t0 = 0;
                            for (int r = 0; r < 40; ++r) {
                                const int32_t at = (int32_t) ((r * 23 + 11) % 64);
                                eng->eval(&at, 1, true);
                                t0 = most_likely(eng->logits(), eng->n_vocab());
                            }
                            tr.toks0.push_back(t0);
                            tr.toks1.push_back(t1);
                            run_mtp_rounds(*eng, t0, t1, 8, tr);
                            return tr;
                        };
                        const DecTrace ref = run(false, false);
                        const DecTrace got = run(true, true);
                        d0 = max_logit_diff(got.logits0, ref.logits0);
                        d1 = max_logit_diff(got.logits1, ref.logits1);
                        ok = got.pos0 == ref.pos0 && got.pos1 == ref.pos1 && got.toks0 == ref.toks0 &&
                             got.toks1 == ref.toks1 && !got.logits0.empty() && std::isfinite(got.logits0[0]) &&
                             std::isfinite(got.logits1[0]) && d0 <= tol && d1 <= tol;
                        if (!ok) {
                            std::fprintf(stderr, "  8d-4 %sin-place rewind mismatch: pos0=%lld/%lld pos1=%lld/%lld "
                                                 "d0=%g d1=%g\n",
                                         P.c_str(), (long long) got.pos0, (long long) ref.pos0, (long long) got.pos1,
                                         (long long) ref.pos1, d0, d1);
                        }
                    } catch (const std::exception& e) {
                        std::fprintf(stderr, "  8d-4 %sin-place rewind failed: %s\n", P.c_str(), e.what());
                    }
                    expect(ok, (P + "8d-4 in-place load_state rewind without reset() matches baseline with sibling seq live").c_str());
                }

                // 8d-5: reset() + release_kv() on seq 1 + slot reuse while seq 0 stays live
                {
                    bool ok = false;
                    double d0 = -1.0, d1 = -1.0;
                    try {
                        const auto run = [&](bool hostkv, bool do_release) {
                            DecTrace tr;
                            auto eng = Engine::open(make_bhk_opts(hostkv));
                            eng->bind(0);
                            feed_chunks(*eng, prompt_a);
                            const int32_t t0_init = most_likely(eng->logits(), eng->n_vocab());
                            eng->bind(1);
                            feed_chunks(*eng, prompt_b);
                            const int32_t t1_init = most_likely(eng->logits(), eng->n_vocab());
                            const int seqs[2] = {0, 1};
                            int32_t cur[2] = {t0_init, t1_init};
                            for (int r = 0; r < 4; ++r) {
                                eng->step(seqs, cur, 2);
                                cur[0] = most_likely(eng->logits_of(0), eng->n_vocab());
                                cur[1] = most_likely(eng->logits_of(1), eng->n_vocab());
                            }
                            eng->bind(1);
                            eng->reset();
                            if (do_release) (void) eng->release_kv();
                            feed_chunks(*eng, prompt_c);
                            cur[1] = most_likely(eng->logits(), eng->n_vocab());
                            eng->bind(0);
                            tr.toks0.push_back(cur[0]);
                            tr.toks1.push_back(cur[1]);
                            run_mtp_rounds(*eng, cur[0], cur[1], 8, tr);
                            return tr;
                        };
                        const DecTrace ref = run(false, false);
                        const DecTrace got = run(true, true);
                        d0 = max_logit_diff(got.logits0, ref.logits0);
                        d1 = max_logit_diff(got.logits1, ref.logits1);
                        ok = got.pos0 == ref.pos0 && got.pos1 == ref.pos1 && got.toks0 == ref.toks0 &&
                             got.toks1 == ref.toks1 && !got.logits0.empty() && std::isfinite(got.logits0[0]) &&
                             std::isfinite(got.logits1[0]) && d0 <= tol && d1 <= tol;
                        if (!ok) {
                            std::fprintf(stderr, "  8d-5 %srelease_kv reuse mismatch: pos0=%lld/%lld pos1=%lld/%lld "
                                                 "d0=%g d1=%g\n",
                                         P.c_str(), (long long) got.pos0, (long long) ref.pos0, (long long) got.pos1,
                                         (long long) ref.pos1, d0, d1);
                        }
                    } catch (const std::exception& e) {
                        std::fprintf(stderr, "  8d-5 %srelease_kv reuse failed: %s\n", P.c_str(), e.what());
                    }
                    expect(ok, (P + "8d-5 reset() + release_kv() + slot reuse matches baseline with sibling seq live").c_str());
                }
            }
        }
#endif
                // 8b-clear: a conversation restore at pos must zero every K/V row and QSA index block above pos for
                // every KV format (fp16, Q8_0 with its shared slab, Q4_0, NVFP4), without a ring and with
                // --kv-resident 24 under VMM, and the restored prefix must replay the continuation bit-for-bit.
                for (KvFmt fmt : {KvFmt::kFp16, KvFmt::kQ8_0, KvFmt::kQ4_0, KvFmt::kK8V4, KvFmt::kNvfp4}) {
                    if (fmt == KvFmt::kNvfp4 && !is_cuda_sm80) continue;   // NVFP4 needs SM80+; fp16/Q8_0/Q4_0/K8V4 run on Turing
#if defined(STRATA_GPU_METAL) || defined(STRATA_GPU_SYCL)
                    if (fmt == KvFmt::kK8V4) continue;
#endif

                    const char* fname = fmt == KvFmt::kFp16   ? "fp16"
                                        : fmt == KvFmt::kQ8_0 ? "q8_0"
                                        : fmt == KvFmt::kQ4_0 ? "q4_0"
                                        : fmt == KvFmt::kK8V4 ? "k8v4"
                                                              : "nvfp4";
                    std::vector<int32_t> prompt(23), turn2(11);
                    for (size_t i = 0; i < prompt.size(); ++i) prompt[i] = (int32_t) (i % 64);
                    for (size_t i = 0; i < turn2.size(); ++i) turn2[i] = (int32_t) ((i + 7) % 64);
                    std::vector<int32_t> dec_toks = {3, 17, 42};
                    for (int resident : {0, 24}) {
                        std::string label = std::string("Qwen4 restore clear ") + fname +
                                            (resident ? " resident-24" : " resident-0") +
                                            ": restore at pos zeroes K/V rows above pos and replays the continuation";
                        bool ok = false;
                        try {
                            Options o;
                            o.model = qwen4_path.string();
                            // Larger than Metal's kv_rows_for(1) (4096): the restore clear must stop at a plain
                            // cache's recorded capacity rather than memset to max_context (R2-1).
                            o.max_context = 8192;
                            o.prompt_batch = 128;
                            o.graphs = false;
                            o.kv_grow = true;   // VMM path: maps a prefix, and --kv-resident caps the cache
                            o.kv_resident = resident;
                            o.kv_format = fmt;
                            auto eng = Engine::open(o);
                            eng->eval(prompt.data(), (int) prompt.size(), true);
                            std::vector<uint8_t> snap_rows((size_t) 23 * eng->row_bytes());
                            std::vector<uint8_t> snap_state(eng->state_bytes());
                            eng->save_rows(0, 23, snap_rows.data());
                            eng->save_state(snap_state.data());
                            eng->eval(turn2.data(), (int) turn2.size(), true);
                            std::vector<float> ref_logits;
                            for (int32_t tok : dec_toks) eng->eval(&tok, 1, true);
                            ref_logits.assign(eng->logits(), eng->logits() + eng->n_vocab());
                            // Dirty the cache with a retired conversation (long enough to wrap the ring), then restore.
                            eng->reset();
                            std::vector<int32_t> old_conv(70);  // long enough to complete index block 0 (row 63)
                            for (int i = 0; i < 70; ++i) old_conv[(size_t) i] = (i * 13 + 5) % 64;
                            eng->eval(old_conv.data(), (int) old_conv.size(), true);
                            eng->load_rows(snap_rows.data(), 0, 23, 0, 23);
                            eng->load_state(snap_state.data(), 23);
                            // Rows directly above the prefix must read back as zero (all KV bytes; the 64*4 B indexer
                            // tail of a row is only written when a block completes).
                            // save_rows() lays out every slot's K then V rows for the 4 rows, then the indexer tail.
                            const size_t kv_total = 4 * (eng->row_bytes() - 256);
                            cudaDeviceSynchronize();  // save_rows() reads on another stream; wait for the restore clear
                            const size_t rb = eng->row_bytes();
                            std::vector<uint8_t> stale(4 * rb, 0xAA);
                            eng->save_rows(23, 4, stale.data());
                            bool zero_ok = true;
                            for (size_t b = 0; b < kv_total; ++b)
                                if (stale[b] != 0) zero_ok = false;
                            // Index block 0 ended at row 63 of the retired conversation; the restore at 23 reloaded
                            // no block, so its pooled key at the end of row 63 must be zero too.
                            std::vector<uint8_t> chk(64 * rb, 0xAA);
                            eng->save_rows(0, 64, chk.data());
                            const size_t idx_key = 64 * (rb - 256) + 63 * 256;
                            bool idx_zero = true;
                            for (size_t b = 0; b < 256; ++b)
                                if (chk[idx_key + b] != 0) idx_zero = false;
                            zero_ok = zero_ok && idx_zero;
                            // The restored prefix must replay the continuation exactly.
                            eng->eval(turn2.data(), (int) turn2.size(), true);
                            for (int32_t tok : dec_toks) eng->eval(&tok, 1, true);
                            double d = 0.0;
                            bool same = !ref_logits.empty() && (size_t) eng->n_vocab() == ref_logits.size();
                            for (int i = 0; same && i < eng->n_vocab(); ++i)
                                d = std::max(d, std::fabs((double) eng->logits()[i] - (double) ref_logits[(size_t) i]));
                            ok = zero_ok && same && std::isfinite(d) && d <= 1e-5;
                            if (!ok) {
                                size_t nz = 0, first = 0;
                                for (size_t b = 0; b < kv_total; ++b)
                                    if (stale[b] != 0) { if (!nz) first = b; ++nz; }
                                std::fprintf(stderr, "  %s: stale_zero=%d same=%d maxdiff=%g rb=%zu nz=%zu first=%zu val=%02x idxz=%d\n",
                                             label.c_str(), (int) zero_ok, (int) same, d, rb, nz, first,
                                             first < stale.size() ? stale[first] : 0, (int) idx_zero);
                            }
                        } catch (const std::exception& e) {
                            std::fprintf(stderr, "  %s threw: %s\n", label.c_str(), e.what());
                        }
                        expect(ok, label.c_str());
                    }
                }
    }

    // 9. Poly.12 Qwen4 curated draft vocab + 4-bit (Q4_0) draft head: default-OFF bit-exactness, high-ID remapping,
    //    target-head losslessness, and illegal parameter combination fast-fail checks.
    {
        const fs::path q4_path = tmp.path / "qwen4_synth.gguf";
        write_synthetic_qwen4_draft(q4_path);
        const fs::path vocab_cur = tmp.path / "curated_q4.bin";
        const fs::path vocab_dup = tmp.path / "dup_q4.bin";
        const fs::path vocab_oob = tmp.path / "oob_q4.bin";
        auto write_ids = [](const fs::path& p, const std::vector<int32_t>& ids) {
            std::ofstream f(p, std::ios::binary | std::ios::trunc);
            f.write(reinterpret_cast<const char*>(ids.data()), (std::streamsize) (ids.size() * sizeof(int32_t)));
        };
        // Curated subset includes low IDs (including runner-up 5, excluding global winner 17) + high-ID 411
        std::vector<int32_t> cur_ids = {0, 1, 2, 3, 4, 5, 10, 20, 300, 411, 500, 511};
        write_ids(vocab_cur, cur_ids);
        write_ids(vocab_dup, {0, 5, 411, 5});
        write_ids(vocab_oob, {0, 5, 512});

        auto base_q4_opts = [&]() {
            Options o;
            o.model = q4_path.string();
            o.max_context = 64;
            o.prompt_batch = 32;
            o.graphs = false;
            o.kv_grow = false;
            return o;
        };

        // Ensure clean env for baseline checks
        ScopedEnv e_vf("STRATA_QWEN4_DRAFT_VOCAB_FILE", nullptr);
        ScopedEnv e_q4("STRATA_QWEN4_DRAFT_HEAD_Q4", nullptr);
        ScopedEnv e_h2("STRATA_QWEN4_DRAFT_HEAD2", nullptr);
        ScopedEnv e_dv("STRATA_POLY_DF2_VOCAB", nullptr);

        // Exercise the real load and CPU dispatch with a zero, unlocked RAM budget and embedded MTP.
        {
            Options o = base_q4_opts();
            o.gpu_experts = false;
            o.expert_swaps = 16;
            o.batch = 2;
            o.batch_mtp = true;
            o.cold_q2_lut = true;
            o.ram_experts_mib = 0;
            o.cold_lut_cache = "off";
            expect(!Engine::open(o)->cold_lut_active(), "zero unlocked budget allocates no heap LUT");
            o.cold_lut_cache = q4_path.string(); // cannot replace a GGUF, exercise automatic heap fallback
            expect(!Engine::open(o)->cold_lut_active(), "cache failure also observes the zero unlocked heap budget");

            o.cold_lut_cache = (tmp.path / "q4.tmaclut").string();
            std::vector<float> expected;
            for (int run = 0; run < 3; ++run) {
                if (run == 1) o.ram_experts_mib = 1;
                if (run == 2) o.cold_lut_cache = "off";
                auto eng = Engine::open(o);
                expect(eng->cold_lut_active() && eng->cold_lut_experts() == eng->total_experts(),
                       "all trunk and MTP CPU experts have a LUT");
                expect(eng->cold_lut_file_backed() == (run != 2), "requested LUT backing");
                if (run == 1) expect(eng->cold_lut_repack_s() == 0., "changed working-set budget hits same cache");
                const int32_t toks[] = {1, 2};
                eng->eval(toks, 2, true);
                std::vector<float> result(eng->logits(), eng->logits() + eng->n_vocab());
                const int seqs[] = {1, 2};
                const int32_t feed[] = {2, 3};
                for (int seq : seqs) {
                    eng->bind(seq);
                    eng->eval(toks, 1, false);
                }
                eng->bind(0);
                expect(eng->steps_guesses(), "batch MTP is active with cold LUTs");
                int32_t guesses[2];
                eng->draft_many(seqs, feed, 2, guesses);
                eng->step(seqs, feed, 2, guesses);
                for (int row : {0, 2})
                    result.insert(result.end(), eng->logits_of(row), eng->logits_of(row) + eng->n_vocab());
                const int accepted[] = {2, 1};
                eng->keep_step(accepted);
                if (!run) expected = result;
                else expect(result == expected, "mapped, reloaded and heap LUTs produce identical logits");
                expect(eng->stats().tmac_cpu_experts > 0, "CPU dispatch used packed weights");
                if (!run) {
                    eng->shrink_host_ram(); // also retire any staging buffers
                    expect(eng->shrink_host_ram(1) == 0, "idle mapped experts are advised only once");
                    eng->eval(toks, 1, true);
                    expect(eng->shrink_host_ram(1) > 0, "used unlocked mapped LUT pages can be released again");
                }
            }
            o.cold_lut_cache = (tmp.path / "q4.tmaclut").string();
            o.lock_experts = true;
            expect(ColdLutTestAccess::trim_with_locks(*Engine::open(o)),
                   "pressure preserves the mapped experts actually locked by the OS");
            o.lock_experts = false;
            ScopedEnv two_slots("STRATA_GPU_EXPERTS", "2");
            o.gpu_experts = true;
            o.draft = false;
            o.ram_experts_mib = 0;
            auto eng = Engine::open(o);
            expect(eng->cold_lut_file_backed() && eng->cold_lut_repack_s() == 0.,
                   "changing GPU placement and disabling embedded MTP reuses the full cache");
            expect(ColdLutTestAccess::swap_cpu_and_gpu(*eng), "a completed swap moves the outgoing expert onto its mapped LUT");
        }

        // Baseline: --no-draft and default-OFF MTP must produce bit-exact identical target eval logits
        std::vector<float> base_logits;
        int32_t base_pick = -1;
        int32_t base_draft = -1;
        {
            Options o = base_q4_opts();
            o.draft = false;
            auto eng = Engine::open(o);
            const int32_t toks[2] = {1, 2};
            eng->eval(toks, 2, true);
            base_logits.assign(eng->logits(), eng->logits() + eng->n_vocab());
            base_pick = most_likely(base_logits.data(), (int) base_logits.size());
        }
        {
            Options o = base_q4_opts();
            expect(o.draft_vocab_file.empty() && !o.draft_head_q4,
                   "poly.12: draft_vocab_file and draft_head_q4 default OFF");
            auto eng = Engine::open(o);
            const int32_t toks[2] = {1, 2};
            eng->eval(toks, 2, true);
            const bool exact = std::memcmp(eng->logits(), base_logits.data(), base_logits.size() * sizeof(float)) == 0;
            float prob = 0.f;
            base_draft = eng->draft(base_pick, 0, &prob);
            expect(exact && base_pick == 17 && base_draft == 17,
                   "poly.12: default-OFF Qwen4 MTP is bit-exact with --no-draft and drafts token 17");
        }

        // Feature 1 only (--draft-vocab-file): target logits 100% bit-exact, MTP drafts high-ID token 411
        {
            Options o = base_q4_opts();
            o.draft_vocab_file = vocab_cur.string();
            auto eng = Engine::open(o);
#if !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
            expect(DraftHeadTestAccess::indexed(static_cast<const Qwen4&>(*eng)),
                   "CUDA curated MTP allocates only the vocabulary index");
#endif
            const int32_t toks[2] = {1, 2};
            eng->eval(toks, 2, true);
            const bool exact = std::memcmp(eng->logits(), base_logits.data(), base_logits.size() * sizeof(float)) == 0;
            float prob = 0.f;
            const int32_t g = eng->draft(base_pick, 0, &prob);
            expect(exact && g == 411,
                   "poly.12: --draft-vocab-file keeps target logits bit-exact and remaps MTP draft to high-ID 411");
        }

        // Feature 2 only (--draft-head-q4): target logits 100% bit-exact, MTP Q4_0 draft head drafts token 17
        {
            Options o = base_q4_opts();
            o.draft_head_q4 = true;
            auto eng = Engine::open(o);
            const int32_t toks[2] = {1, 2};
            eng->eval(toks, 2, true);
            const bool exact = std::memcmp(eng->logits(), base_logits.data(), base_logits.size() * sizeof(float)) == 0;
            float prob = 0.f;
            const int32_t g = eng->draft(base_pick, 0, &prob);
            expect(exact && g == 17,
                   "poly.12: --draft-head-q4 keeps target logits bit-exact and drafts token 17 via Q4_0 head");
        }

        // Both orthogonal features together (--draft-vocab-file + --draft-head-q4): target bit-exact, drafts 411
        {
            Options o = base_q4_opts();
            o.draft_vocab_file = vocab_cur.string();
            o.draft_head_q4 = true;
            auto eng = Engine::open(o);
            const int32_t toks[2] = {1, 2};
            eng->eval(toks, 2, true);
            const bool exact = std::memcmp(eng->logits(), base_logits.data(), base_logits.size() * sizeof(float)) == 0;
            float prob = 0.f;
            const int32_t g = eng->draft(base_pick, 0, &prob);
            expect(exact && g == 411,
                   "poly.12: --draft-vocab-file + --draft-head-q4 keeps target bit-exact and remaps Q4_0 draft to 411");
        }

        // All three poly.12 Qwen4 features stacked (--kv nvfp4 + --draft-vocab-file + --draft-head-q4 + CUDA graphs)
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_SYCL)
        {
            int dev = 0, major = 0;
            if (cudaGetDevice(&dev) == cudaSuccess &&
                cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess && major >= 8) {
                Options o = base_q4_opts();
                o.graphs = true;
                o.kv_format = KvFmt::kNvfp4;
                o.draft_vocab_file = vocab_cur.string();
                o.draft_head_q4 = true;
                auto eng = Engine::open(o);
                const int32_t toks[2] = {1, 2};
                eng->eval(toks, 2, true);
                const int32_t pick = most_likely(eng->logits(), eng->n_vocab());
                float prob = 0.f;
                const int32_t g0 = eng->draft(pick, 0, &prob);
                const int32_t next_tok = pick;
                eng->eval(&next_tok, 1, true);
                const int32_t g1 = eng->draft(most_likely(eng->logits(), eng->n_vocab()), 0, &prob);
                expect(pick == base_pick && g0 == 411 && g1 == 411 && std::isfinite(eng->logits()[pick]),
                       "poly.12: --kv nvfp4 + --draft-vocab-file + --draft-head-q4 + graphs stack cleanly");
            }
        }
#endif

        // Env var activation parity (STRATA_QWEN4_DRAFT_VOCAB_FILE + STRATA_QWEN4_DRAFT_HEAD_Q4=1)
        {
            ScopedEnv sv("STRATA_QWEN4_DRAFT_VOCAB_FILE", vocab_cur.string().c_str());
            ScopedEnv sq("STRATA_QWEN4_DRAFT_HEAD_Q4", "1");
            Options o = base_q4_opts();
            auto eng = Engine::open(o);
            const int32_t toks[2] = {1, 2};
            eng->eval(toks, 2, true);
            const bool exact = std::memcmp(eng->logits(), base_logits.data(), base_logits.size() * sizeof(float)) == 0;
            float prob = 0.f;
            const int32_t g = eng->draft(base_pick, 0, &prob);
            expect(exact && g == 411,
                   "poly.12: STRATA_QWEN4_DRAFT_VOCAB_FILE + STRATA_QWEN4_DRAFT_HEAD_Q4=1 match CLI behavior");
        }

        // --batch-mtp + --draft-vocab-file + --draft-head-q4: multi-slot draft_many remaps both slots to high-ID 411
        // while keeping target step() logits bit-exact with base_logits.
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
        {
            Options o = base_q4_opts();
            o.batch = 2;
            o.batch_mtp = true;
            o.draft_vocab_file = vocab_cur.string();
            o.draft_head_q4 = true;
            auto eng = Engine::open(o);
            expect(eng->steps_guesses(),
                   "qwen4 batch-mtp: steps_guesses() active with --draft-vocab-file + --draft-head-q4");
            const int32_t p1[1] = {1};
            const int32_t p2[1] = {3};
            eng->bind(1);
            eng->eval(p1, 1, false);
            eng->bind(2);
            eng->eval(p2, 1, false);
            eng->bind(0);
            const int seqs[2] = {1, 2};
            const int32_t feed[2] = {2, 2};
            int32_t guesses[2] = {-1, -1};
            eng->draft_many(seqs, feed, 2, guesses);
            eng->step(seqs, feed, 2, guesses);
            const bool exact1 =
                std::memcmp(eng->logits_of(0), base_logits.data(), base_logits.size() * sizeof(float)) == 0;
            const int kept[2] = {2, 1};
            eng->keep_step(kept);
            eng->bind(1);
            const int64_t pos1 = eng->pos();
            eng->bind(2);
            const int64_t pos2 = eng->pos();
            expect(guesses[0] == 411 && guesses[1] == 411 && exact1 && pos1 == 3 && pos2 == 2,
                   "qwen4 batch-mtp: draft_many remaps to 411 and step/keep_step settle positions cleanly");
        }
#endif

        // Fast-fail illegal parameter combinations
        auto expect_reject = [&](const Options& o, const char* substr, const char* label) {
            bool rejected = false;
            try {
                (void) Engine::open(o);
            } catch (const std::exception& e) {
                rejected = std::string(e.what()).find(substr) != std::string::npos;
                if (!rejected) std::fprintf(stderr, "  unexpected error for %s: %s\n", label, e.what());
            }
            expect(rejected, label);
        };
        {
            Options o = base_q4_opts();
            o.draft_vocab_file = vocab_cur.string();
            o.draft_vocab = 128;
            expect_reject(o, "cannot be combined with --draft-vocab",
                          "poly.12: reject --draft-vocab-file + --draft-vocab");
        }
        {
            ScopedEnv sdv("STRATA_POLY_DF2_VOCAB", "128");
            Options o = base_q4_opts();
            o.draft_vocab_file = vocab_cur.string();
            expect_reject(o, "cannot be combined with STRATA_POLY_DF2_VOCAB",
                          "poly.12: reject --draft-vocab-file + STRATA_POLY_DF2_VOCAB");
        }
        {
            ScopedEnv sh2("STRATA_QWEN4_DRAFT_HEAD2", "1");
            Options o1 = base_q4_opts();
            o1.draft_head_q4 = true;
            expect_reject(o1, "cannot be combined with STRATA_QWEN4_DRAFT_HEAD2=1",
                          "poly.12: reject --draft-head-q4 + STRATA_QWEN4_DRAFT_HEAD2=1");
            Options o2 = base_q4_opts();
            o2.draft_vocab_file = vocab_cur.string();
            expect_reject(o2, "cannot be combined with STRATA_QWEN4_DRAFT_HEAD2=1",
                          "poly.12: reject --draft-vocab-file + STRATA_QWEN4_DRAFT_HEAD2=1");
        }
        {
            ScopedEnv sq("STRATA_QWEN4_DRAFT_HEAD_Q4", "2");
            Options o = base_q4_opts();
            expect_reject(o, "expected 0 or 1", "poly.12: reject invalid STRATA_QWEN4_DRAFT_HEAD_Q4=2");
        }
        {
            Options o1 = base_q4_opts();
            o1.draft_vocab_file = (tmp.path / "does_not_exist.bin").string();
            expect_reject(o1, "cannot open draft vocabulary file", "poly.12: reject missing --draft-vocab-file");
            Options o2 = base_q4_opts();
            o2.draft_vocab_file = vocab_dup.string();
            expect_reject(o2, "duplicate token id", "poly.12: reject duplicate IDs in --draft-vocab-file");
            Options o3 = base_q4_opts();
            o3.draft_vocab_file = vocab_oob.string();
            expect_reject(o3, "out-of-range token id", "poly.12: reject out-of-range IDs in --draft-vocab-file");
        }
        {
            Options o1;
            o1.model = gemma_path.string();
            o1.max_context = 64;
            o1.prompt_batch = 32;
            o1.graphs = false;
            o1.kv_grow = false;
            o1.draft_head_q4 = true;
            expect_reject(o1, "supported only for qwen4exp", "poly.12: reject --draft-head-q4 on non-qwen4exp");
            Options o2 = o1;
            o2.draft_head_q4 = false;
            o2.draft_vocab_file = vocab_cur.string();
            expect_reject(o2, "supported only for qwen4exp", "poly.12: reject --draft-vocab-file on non-qwen4exp");
        }
    }

    // ---- #554: copy_rows_2d / copy_rows_2d_staged_1d parity (ROCm/clr#301 VMM-safe 2D row copies) ----
    {
        // 1. Qwen4 idx_pool geometry: r=4, key_b=512, n=1074 rows (>512 KiB VMM piece size from #554 repro)
        constexpr size_t kWidth = 512, kR = 4, kRows = 1074;
        constexpr size_t kHostPitch = kR * kWidth;
        std::vector<uint8_t> h_src(kRows * kHostPitch, 0xCC);
        for (size_t i = 0; i < kRows; ++i) {
            for (size_t b = 0; b < kWidth; ++b) {
                h_src[i * kHostPitch + b] = static_cast<uint8_t>((i * 131 + b * 17 + 5) & 0xFF);
            }
        }
        void* d_contig = nullptr;
        ck(cudaMalloc(&d_contig, kRows * kWidth), "#554 malloc contig");
        try {
            // H2D strided host -> contiguous device via staged 1D with small 64 KiB cap (forces multi-chunk)
            copy_rows_2d_staged_1d(d_contig, kWidth, h_src.data(), kHostPitch, kWidth, kRows,
                                   cudaMemcpyHostToDevice, "#554 staged h2d", /*stage_max=*/65536);
            // D2H contiguous device -> strided host via native copy_rows_2d and staged 1D (multi-chunk)
            std::vector<uint8_t> h_dst_native(kRows * kHostPitch, 0x5A);
            std::vector<uint8_t> h_dst_staged(kRows * kHostPitch, 0x5A);
            copy_rows_2d(h_dst_native.data(), kHostPitch, d_contig, kWidth, kWidth, kRows,
                         cudaMemcpyDeviceToHost, "#554 native d2h");
            copy_rows_2d_staged_1d(h_dst_staged.data(), kHostPitch, d_contig, kWidth, kWidth, kRows,
                                   cudaMemcpyDeviceToHost, "#554 staged d2h", /*stage_max=*/65536);
            bool idx_ok = (h_dst_native == h_dst_staged);
            for (size_t i = 0; idx_ok && i < kRows; ++i) {
                for (size_t b = 0; b < kWidth; ++b) {
                    if (h_dst_staged[i * kHostPitch + b] != h_src[i * kHostPitch + b]) { idx_ok = false; break; }
                }
                for (size_t b = kWidth; idx_ok && b < kHostPitch; ++b) {
                    if (h_dst_staged[i * kHostPitch + b] != 0x5A) { idx_ok = false; break; }
                }
            }
            expect(idx_ok, "#554: idx_pool (1074x512, host stride 2048) staged 1D H2D/D2H matches native 2D & keeps padding");

            // 2. Interleaved device KV geometry (spitch/dpitch > width): never corrupt inter-row bytes on H2D
            constexpr size_t kKvWidth = 256, kKvDevPitch = 768, kKvRows = 300;
            void* d_strided = nullptr;
            ck(cudaMalloc(&d_strided, kKvRows * kKvDevPitch), "#554 malloc strided");
            try {
                std::vector<uint8_t> d_init(kKvRows * kKvDevPitch, 0xA5);
                ck(cudaMemcpy(d_strided, d_init.data(), d_init.size(), cudaMemcpyHostToDevice), "#554 init strided");
                std::vector<uint8_t> h_kv_in(kKvRows * kKvWidth);
                for (size_t i = 0; i < h_kv_in.size(); ++i) h_kv_in[i] = static_cast<uint8_t>((i * 29 + 3) & 0xFF);
                copy_rows_2d_staged_1d(d_strided, kKvDevPitch, h_kv_in.data(), kKvWidth, kKvWidth, kKvRows,
                                       cudaMemcpyHostToDevice, "#554 strided dev h2d", /*stage_max=*/32768);
                // Verify device inter-row bytes remained untouched (0xA5)
                std::vector<uint8_t> d_readback(kKvRows * kKvDevPitch, 0);
                ck(cudaMemcpy(d_readback.data(), d_strided, d_readback.size(), cudaMemcpyDeviceToHost), "#554 readback");
                bool pad_intact = true;
                for (size_t i = 0; pad_intact && i < kKvRows; ++i) {
                    for (size_t b = 0; b < kKvWidth; ++b) {
                        if (d_readback[i * kKvDevPitch + b] != h_kv_in[i * kKvWidth + b]) { pad_intact = false; break; }
                    }
                    for (size_t b = kKvWidth; pad_intact && b < kKvDevPitch; ++b) {
                        if (d_readback[i * kKvDevPitch + b] != 0xA5) { pad_intact = false; break; }
                    }
                }
                expect(pad_intact, "#554: strided-device H2D writes exact rows and leaves interleaved layer bytes untouched");

                // D2H from strided device via staged 1D (multi-chunk) vs native copy_rows_2d
                std::vector<uint8_t> h_kv_out_native(kKvRows * kKvWidth, 0);
                std::vector<uint8_t> h_kv_out_staged(kKvRows * kKvWidth, 0);
                copy_rows_2d(h_kv_out_native.data(), kKvWidth, d_strided, kKvDevPitch, kKvWidth, kKvRows,
                             cudaMemcpyDeviceToHost, "#554 strided dev native d2h");
                copy_rows_2d_staged_1d(h_kv_out_staged.data(), kKvWidth, d_strided, kKvDevPitch, kKvWidth, kKvRows,
                                       cudaMemcpyDeviceToHost, "#554 strided dev staged d2h", /*stage_max=*/32768);
                expect(h_kv_out_staged == h_kv_in && h_kv_out_native == h_kv_in,
                       "#554: strided-device D2H staged 1D matches native 2D and original rows");

                // 3. Zero-row / zero-width no-op edge cases
                copy_rows_2d(nullptr, kHostPitch, nullptr, kWidth, kWidth, 0, cudaMemcpyDeviceToHost, "#554 noop n=0");
                copy_rows_2d_staged_1d(nullptr, kHostPitch, nullptr, kWidth, 0, kRows, cudaMemcpyHostToDevice, "#554 noop w=0");
                expect(true, "#554: copy_rows_2d zero-size edge cases are safe no-ops");
                cudaFree(d_strided);
            } catch (...) {
                cudaFree(d_strided);
                throw;
            }
            cudaFree(d_contig);
        } catch (...) {
            cudaFree(d_contig);
            throw;
        }
    }

    // 10. Issue #496: opt-in --ple-gguf PATH takes Qwen4's PLE n-gram table (per_layer_token_embd.weight) from a
    //     named GGUF (F32 / BF16 / Q8_0), works with --ple-direct and missing shard-2 splits, and fast-fails cleanly.
    {
        constexpr uint32_t kLayers = 2, kEmbd = 256, kVocab = 64, kHc = 4, kHcLr = 64, kHcDim = kHc * kEmbd;
        constexpr uint32_t kExp = 4, kUsed = 2, kFfExp = 64, kFfSh = 64;
        constexpr uint32_t kHead = 4, kKv = 1, kDim = 64, kRot = 64;
        constexpr uint32_t kSDim = 64, kKHeads = 2, kVHeads = 4, kDInner = kVHeads * kSDim;
        constexpr uint32_t kConvDim = 2 * kKHeads * kSDim + kDInner, kConv = 4;
        constexpr uint32_t kPleNgram = 3, kPlePerGram = 2, kPleHeadDim = 64, kPleConvK = 4, kPleRows = 64;

        auto make_ple_vals = [&](float scale, uint32_t seed) {
            std::vector<float> vals((size_t) kPleRows * kPleHeadDim);
            uint32_t s = seed;
            for (float& x : vals) {
                s = s * 1664525u + 1013904223u;
                x = scale * (float) ((int) ((s >> 24) % 41u) - 20);
            }
            return vals;
        };
        const std::vector<float> ple_f32_a = make_ple_vals(0.05f, 7001u);
        const std::vector<float> ple_bf16_b = make_ple_vals(0.12f, 9007u);

        enum class PleInline { kF32A, kBf16B, kQ8C, kNone };
        auto write_q4_ple_model = [&](const fs::path& path, PleInline mode, uint32_t split_count = 1) {
            GgufBuilder m;
            m.add_str("general.architecture", "qwen4exp");
            if (split_count > 1) {
                m.add_u32("split.no", 0u);
                m.add_u32("split.count", split_count);
            }
            m.add_u32("qwen4exp.block_count", kLayers);
            m.add_u32("qwen4exp.embedding_length", kEmbd);
            m.add_u32("qwen4exp.vocab_size", kVocab);
            m.add_f32("qwen4exp.attention.layer_norm_rms_epsilon", 1e-6f);
            m.add_u32("qwen4exp.expert_count", kExp);
            m.add_u32("qwen4exp.expert_used_count", kUsed);
            m.add_u32("qwen4exp.expert_feed_forward_length", kFfExp);
            m.add_u32("qwen4exp.expert_shared_feed_forward_length", kFfSh);
            m.add_u32("qwen4exp.hyper_connection.count", kHc);
            m.add_u32("qwen4exp.hyper_connection.low_rank", kHcLr);
            m.add_u32("qwen4exp.attention.head_count", kHead);
            m.add_u32("qwen4exp.attention.head_count_kv", kKv);
            m.add_u32("qwen4exp.attention.key_length", kDim);
            m.add_u32("qwen4exp.attention.value_length", kDim);
            m.add_u32("qwen4exp.rope.dimension_count", kRot);
            m.add_f32("qwen4exp.rope.freq_base", 10000000.0f);
            m.add_u32("qwen4exp.ssm.state_size", kSDim);
            m.add_u32("qwen4exp.ssm.group_count", kKHeads);
            m.add_u32("qwen4exp.ssm.time_step_rank", kVHeads);
            m.add_u32("qwen4exp.ssm.inner_size", kDInner);
            m.add_u32("qwen4exp.ssm.conv_kernel", kConv);
            m.add_u32_arr("qwen4exp.attention.recurrent_layers", {1u, 0u});
            m.add_u32_arr("qwen4exp.attention.compress_ratios", {0u, 0u});
            m.add_u32_arr("qwen4exp.ple.layers", {1u});
            m.add_u32("qwen4exp.ple.ngram_size", kPleNgram);
            m.add_u32("qwen4exp.ple.heads_per_ngram", kPlePerGram);
            m.add_u32("qwen4exp.ple.conv_kernel", kPleConvK);
            m.add_u32("qwen4exp.embedding_length_per_layer_input", kPleHeadDim);
            m.add_u32("qwen4exp.ple.eos_token_id", 0u);
            m.add_u32_arr("qwen4exp.ple.layer_multipliers", {131u, 257u, 521u});
            m.add_u32_arr("qwen4exp.ple.head_offsets", {0u, 16u, 32u, 48u});
            m.add_u32_arr("qwen4exp.ple.head_vocab_sizes", {16u, 16u, 16u, 16u});

            uint32_t seed = 300;
            m.add_q8_0_tensor("token_embd.weight", {kEmbd, kVocab}, ++seed);
            m.add_q8_0_tensor("output.weight", {kEmbd, kVocab}, ++seed);
            m.add_f32_tensor("output_hc_norm.weight", {kHcDim}, 1.0f);
            m.add_q8_0_tensor("output_hc_down.weight", {kHcDim, kHcLr}, ++seed);
            m.add_q8_0_tensor("output_hc_up.weight", {kHcLr, kHcDim}, ++seed);
            if (mode == PleInline::kF32A)
                m.add_f32_tensor_data("per_layer_token_embd.weight", {kPleHeadDim, kPleRows}, ple_f32_a);
            else if (mode == PleInline::kBf16B)
                m.add_bf16_tensor_data("per_layer_token_embd.weight", {kPleHeadDim, kPleRows}, ple_bf16_b);
            else if (mode == PleInline::kQ8C)
                m.add_q8_0_tensor("per_layer_token_embd.weight", {kPleHeadDim, kPleRows}, 12345u);

            for (uint32_t il = 0; il < kLayers; ++il) {
                const std::string p = "blk." + std::to_string(il) + ".";
                m.add_f32_tensor(p + "hc_attn_norm.weight", {kHcDim}, 1.0f);
                m.add_q8_0_tensor(p + "hc_attn_down.weight", {kHcDim, kHcLr}, ++seed);
                m.add_q8_0_tensor(p + "hc_attn_inject.weight", {kHcDim, kHc}, ++seed);
                m.add_q8_0_tensor(p + "hc_attn_up.weight", {kHcLr, kHcDim}, ++seed);
                m.add_f32_tensor(p + "hc_ffn_norm.weight", {kHcDim}, 1.0f);
                m.add_q8_0_tensor(p + "hc_ffn_down.weight", {kHcDim, kHcLr}, ++seed);
                m.add_q8_0_tensor(p + "hc_ffn_inject.weight", {kHcDim, kHc}, ++seed);
                m.add_q8_0_tensor(p + "hc_ffn_up.weight", {kHcLr, kHcDim}, ++seed);
                if (il == 1) {
                    m.add_q8_0_tensor(p + "ple_key.weight", {kEmbd, kHcDim}, ++seed);
                    m.add_q8_0_tensor(p + "ple_value.weight", {kEmbd, kEmbd}, ++seed);
                    m.add_f32_tensor(p + "ple_norm_key.weight", {kHcDim}, 1.0f);
                    m.add_f32_tensor(p + "ple_norm_query.weight", {kHcDim}, 1.0f);
                    m.add_f32_tensor(p + "ple_norm_conv.weight", {kHcDim}, 1.0f);
                    m.add_f32_tensor(p + "ple_conv1d.weight", {kPleConvK, kHcDim}, 0.25f);
                }
                if (il == 0) {
                    m.add_q8_0_tensor(p + "attn_qkv.weight", {kEmbd, kConvDim}, ++seed);
                    m.add_q8_0_tensor(p + "attn_gate.weight", {kEmbd, kDInner}, ++seed);
                    m.add_q8_0_tensor(p + "ssm_alpha.weight", {kEmbd, kVHeads}, ++seed);
                    m.add_q8_0_tensor(p + "ssm_beta.weight", {kEmbd, kVHeads}, ++seed);
                    m.add_f32_tensor(p + "ssm_conv1d.weight", {kConv, kConvDim}, 0.1f);
                    m.add_f32_tensor(p + "ssm_dt.bias", {kVHeads}, 0.0f);
                    m.add_f32_tensor(p + "ssm_a", {kVHeads}, -0.5f);
                    m.add_f32_tensor(p + "ssm_norm.weight", {kSDim}, 1.0f);
                    m.add_q8_0_tensor(p + "ssm_out.weight", {kDInner, kEmbd}, ++seed);
                } else {
                    m.add_q8_0_tensor(p + "attn_q.weight", {kEmbd, 2 * kHead * kDim}, ++seed);
                    m.add_q8_0_tensor(p + "attn_k.weight", {kEmbd, kKv * kDim}, ++seed);
                    m.add_q8_0_tensor(p + "attn_v.weight", {kEmbd, kKv * kDim}, ++seed);
                    m.add_f32_tensor(p + "attn_q_norm.weight", {kDim}, 1.0f);
                    m.add_f32_tensor(p + "attn_k_norm.weight", {kDim}, 1.0f);
                    m.add_q8_0_tensor(p + "attn_output.weight", {kHead * kDim, kEmbd}, ++seed);
                }
                m.add_f32_tensor(p + "ffn_gate_inp.weight", {kEmbd, kExp}, 0.01f);
                m.add_f32_tensor(p + "ffn_gate_inp_shexp.weight", {kEmbd}, 0.01f);
                m.add_q8_0_tensor(p + "ffn_gate_shexp.weight", {kEmbd, kFfSh}, ++seed);
                m.add_q8_0_tensor(p + "ffn_up_shexp.weight", {kEmbd, kFfSh}, ++seed);
                m.add_q8_0_tensor(p + "ffn_down_shexp.weight", {kFfSh, kEmbd}, ++seed);
                m.add_q8_0_tensor(p + "ffn_gate_up_exps.weight", {kEmbd, 2 * kFfExp, kExp}, ++seed);
                m.add_q8_0_tensor(p + "ffn_down_exps.weight", {kFfExp, kEmbd, kExp}, ++seed);
            }
            m.write(path);
        };

        const fs::path m_f32 = tmp.path / "q4_ple_inline_f32.gguf";
        const fs::path m_bf16 = tmp.path / "q4_ple_inline_bf16.gguf";
        const fs::path m_q8 = tmp.path / "q4_ple_inline_q8.gguf";
        const fs::path m_split1 = tmp.path / "q4_ple_split-00001-of-00002.gguf";
        const fs::path m_renamed = tmp.path / "q4_ple_renamed_trunk.gguf";
        write_q4_ple_model(m_f32, PleInline::kF32A);
        write_q4_ple_model(m_bf16, PleInline::kBf16B);
        write_q4_ple_model(m_q8, PleInline::kQ8C);
        write_q4_ple_model(m_split1, PleInline::kNone, 2);
        write_q4_ple_model(m_renamed, PleInline::kNone, 2);

        const fs::path ext_f32 = tmp.path / "ple_ext_f32.gguf";
        const fs::path ext_bf16 = tmp.path / "ple_ext_bf16.gguf";
        const fs::path ext_q8 = tmp.path / "ple_ext_q8.gguf";
        const fs::path ext_empty = tmp.path / "ple_ext_empty.gguf";
        const fs::path ext_bad_dim = tmp.path / "ple_ext_bad_dim.gguf";
        const fs::path ext_short = tmp.path / "ple_ext_short.gguf";
        {
            GgufBuilder g;
            g.add_u32("split.no", 1u);
            g.add_u32("split.count", 2u);
            g.add_f32_tensor_data("per_layer_token_embd.weight", {kPleHeadDim, kPleRows}, ple_f32_a);
            g.write(ext_f32);
        }
        {
            GgufBuilder g;
            g.add_u32("split.no", 1u);
            g.add_u32("split.count", 2u);
            g.add_bf16_tensor_data("per_layer_token_embd.weight", {kPleHeadDim, kPleRows}, ple_bf16_b);
            g.write(ext_bf16);
        }
        {
            GgufBuilder g;
            g.add_u32("split.no", 1u);
            g.add_u32("split.count", 2u);
            g.add_q8_0_tensor("per_layer_token_embd.weight", {kPleHeadDim, kPleRows}, 12345u);
            g.write(ext_q8);
        }
        {
            GgufBuilder g;
            g.add_f32_tensor("unrelated.weight", {64, 4}, 1.0f);
            g.write(ext_empty);
        }
        {
            GgufBuilder g;
            g.add_f32_tensor("per_layer_token_embd.weight", {32, kPleRows}, 0.1f);
            g.write(ext_bad_dim);
        }
        {
            GgufBuilder g;
            g.add_f32_tensor("per_layer_token_embd.weight", {kPleHeadDim, 32}, 0.1f);
            g.write(ext_short);
        }

        const int32_t ple_toks[4] = {3, 7, 11, 19};
        auto run_ple = [&](const fs::path& model, const std::string& ple_gguf, bool ple_direct = false) {
            Options o;
            o.model = model.string();
            o.ple_gguf = ple_gguf;
            o.ple_direct = ple_direct;
            o.max_context = 64;
            o.prompt_batch = 32;
            o.graphs = false;
            o.kv_grow = false;
            auto eng = Engine::open(o);
            eng->eval(ple_toks, 4, true);
            std::vector<float> out(eng->logits(), eng->logits() + eng->n_vocab());
            return out;
        };

        const std::vector<float> ref_f32 = run_ple(m_f32, "");
        const std::vector<float> ref_bf16 = run_ple(m_bf16, "");
        const std::vector<float> ref_q8 = run_ple(m_q8, "");
        bool ref_finite = !ref_f32.empty();
        for (float v : ref_f32) ref_finite = ref_finite && std::isfinite(v);
        expect(ref_finite && ref_f32 != ref_bf16 && ref_f32 != ref_q8,
               "#496: synthetic Qwen4-PLE baseline finite and sensitive to PLE table values");

        // Same F32 table via --ple-gguf (with split.no=1/count=2) is bit-exact with inline default
        expect(run_ple(m_f32, ext_f32.string()) == ref_f32,
               "#496: --ple-gguf F32 override matches inline F32 table bit-exact");
        // BF16 and Q8_0 overrides over an existing embedded F32 table match inline BF16/Q8_0 bit-exact
        expect(run_ple(m_f32, ext_bf16.string()) == ref_bf16,
               "#496: --ple-gguf BF16 override replaces embedded table and matches inline BF16 bit-exact");
        expect(run_ple(m_f32, ext_q8.string()) == ref_q8,
               "#496: --ple-gguf Q8_0 override replaces embedded table and matches inline Q8_0 bit-exact");
        // Missing shard-2 of a 2-shard split + renamed 1-of-2 trunk both load cleanly with --ple-gguf
        expect(run_ple(m_split1, ext_bf16.string()) == ref_bf16,
               "#496: --ple-gguf loads 00001-of-00002 trunk when shard 2 is absent from disk");
        expect(run_ple(m_renamed, ext_q8.string()) == ref_q8,
               "#496: --ple-gguf loads renamed 1-of-2 trunk with standalone Q8_0 table");
#if !defined(STRATA_GPU_METAL)
        // --ple-gguf + --ple-direct matches mmap --ple-gguf bit-exact
        expect(run_ple(m_split1, ext_q8.string(), true) == ref_q8,
               "#496: --ple-gguf + --ple-direct matches mmap Q8_0 table bit-exact");
#endif

        // Fast-fail rejections (missing shard 2 without --ple-gguf, bad --ple-gguf files, non-PLE / non-Qwen4)
        auto expect_ple_reject = [&](const fs::path& model, const std::string& ple_gguf, const char* substr,
                                     const char* label) {
            Options o;
            o.model = model.string();
            o.ple_gguf = ple_gguf;
            o.max_context = 64;
            o.prompt_batch = 32;
            o.graphs = false;
            o.kv_grow = false;
            bool rejected = false;
            try {
                (void) Engine::open(o);
            } catch (const std::exception& e) {
                rejected = std::string(e.what()).find(substr) != std::string::npos;
                if (!rejected) std::fprintf(stderr, "  unexpected error for %s: %s\n", label, e.what());
            }
            expect(rejected, label);
        };
        expect_ple_reject(m_split1, "", "cannot open", "#496: missing shard 2 still fails without --ple-gguf");
        expect_ple_reject(m_f32, (tmp.path / "no_such_ple.gguf").string(), "cannot open",
                          "#496: reject missing --ple-gguf file");
        expect_ple_reject(m_f32, ext_empty.string(), "per_layer_token_embd.weight",
                          "#496: reject --ple-gguf missing per_layer_token_embd.weight");
        expect_ple_reject(m_f32, ext_bad_dim.string(), "per_layer_token_embd.weight",
                          "#496: reject --ple-gguf wrong ple_head_dim");
        expect_ple_reject(m_f32, ext_short.string(), "exceeds per_layer_token_embd rows",
                          "#496: reject --ple-gguf with too few rows");
        expect_ple_reject(tmp.path / "qwen4_synth.gguf", ext_f32.string(), "no PLE n-gram table",
                          "#496: reject --ple-gguf on Qwen4 model without PLE");
        expect_ple_reject(gemma_path, ext_f32.string(), "supported only for qwen4exp",
                          "#496: reject --ple-gguf on non-qwen4exp model");
    }

    // ---- Qwen4 --batch-mtp: full GDN + PLE + QSA + 4-stream MTP multi-slot speculative decoding ----
    {
        constexpr uint32_t kTrunk = 2, kNextn = 1, kAll = kTrunk + kNextn;
        constexpr uint32_t kEmbd = 256, kVocab = 256, kHc = 4, kHcDim = kHc * kEmbd, kHcLr = 256;
        constexpr uint32_t kExp = 4, kUsed = 2, kFfExp = 256, kFfSh = 256;
        constexpr uint32_t kHead = 4, kKv = 1, kDim = 64, kRot = 64;
        constexpr uint32_t kSDim = 128, kKHeads = 1, kVHeads = 2, kDInner = 256, kConv = 4;
        constexpr uint32_t kConvDim = 2 * kKHeads * kSDim + kDInner;
        constexpr uint32_t kIdxHeads = 2, kIdxDim = 128, kIdxTopK = 8;
        constexpr uint32_t kPleNgram = 3, kPlePerGram = 2, kPleConvK = 4, kPleHeadDim = 64, kPleRows = 64;

        const fs::path q4_bmtp_path = tmp.path / "qwen4_full_batch_mtp.gguf";
        {
            GgufBuilder m;
            m.add_str("general.architecture", "qwen4exp");
            m.add_u32("qwen4exp.block_count", kAll);
            m.add_u32("qwen4exp.nextn_predict_layers", kNextn);
            m.add_u32("qwen4exp.embedding_length", kEmbd);
            m.add_u32("qwen4exp.vocab_size", kVocab);
            m.add_f32("qwen4exp.attention.layer_norm_rms_epsilon", 1e-6f);
            m.add_u32("qwen4exp.expert_count", kExp);
            m.add_u32("qwen4exp.expert_used_count", kUsed);
            m.add_u32("qwen4exp.expert_feed_forward_length", kFfExp);
            m.add_u32("qwen4exp.expert_shared_feed_forward_length", kFfSh);
            m.add_u32("qwen4exp.hyper_connection.count", kHc);
            m.add_u32("qwen4exp.hyper_connection.low_rank", kHcLr);
            m.add_u32("qwen4exp.attention.head_count", kHead);
            m.add_u32("qwen4exp.attention.head_count_kv", kKv);
            m.add_u32("qwen4exp.attention.key_length", kDim);
            m.add_u32("qwen4exp.attention.value_length", kDim);
            m.add_u32("qwen4exp.rope.dimension_count", kRot);
            m.add_f32("qwen4exp.rope.freq_base", 10000000.0f);
            m.add_u32("qwen4exp.ssm.state_size", kSDim);
            m.add_u32("qwen4exp.ssm.group_count", kKHeads);
            m.add_u32("qwen4exp.ssm.time_step_rank", kVHeads);
            m.add_u32("qwen4exp.ssm.inner_size", kDInner);
            m.add_u32("qwen4exp.ssm.conv_kernel", kConv);
            m.add_u32_arr("qwen4exp.attention.recurrent_layers", {1u, 0u, 0u});
            m.add_u32_arr("qwen4exp.attention.compress_ratios", {0u, 4u, 0u});
            m.add_u32("qwen4exp.attention.indexer.head_count", kIdxHeads);
            m.add_u32("qwen4exp.attention.indexer.key_length", kIdxDim);
            m.add_u32("qwen4exp.attention.indexer.top_k", kIdxTopK);
            m.add_u32_arr("qwen4exp.ple.layers", {1u});
            m.add_u32("qwen4exp.ple.ngram_size", kPleNgram);
            m.add_u32("qwen4exp.ple.heads_per_ngram", kPlePerGram);
            m.add_u32("qwen4exp.ple.conv_kernel", kPleConvK);
            m.add_u32("qwen4exp.embedding_length_per_layer_input", kPleHeadDim);
            m.add_u32("qwen4exp.ple.eos_token_id", 0u);
            m.add_u32_arr("qwen4exp.ple.layer_multipliers", {131u, 257u, 521u});
            m.add_u32_arr("qwen4exp.ple.head_offsets", {0u, 16u, 32u, 48u});
            m.add_u32_arr("qwen4exp.ple.head_vocab_sizes", {16u, 16u, 16u, 16u});

            uint32_t seed = 9100;
            m.add_q8_0_tensor("token_embd.weight", {kEmbd, kVocab}, ++seed);
            m.add_q8_0_tensor("output.weight", {kEmbd, kVocab}, ++seed);
            m.add_f32_tensor("output_hc_norm.weight", {kHcDim}, 1.0f);
            m.add_q8_0_tensor("output_hc_down.weight", {kHcDim, kHcLr}, ++seed);
            m.add_q8_0_tensor("output_hc_up.weight", {kHcLr, kHcDim}, ++seed);
            m.add_q8_0_tensor("per_layer_token_embd.weight", {kPleHeadDim, kPleRows}, ++seed);

            for (uint32_t il = 0; il < kAll; ++il) {
                const std::string p = "blk." + std::to_string(il) + ".";
                m.add_f32_tensor(p + "hc_attn_norm.weight", {kHcDim}, 1.0f);
                m.add_q8_0_tensor(p + "hc_attn_down.weight", {kHcDim, kHcLr}, ++seed);
                m.add_q8_0_tensor(p + "hc_attn_inject.weight", {kHcDim, kHc}, ++seed);
                m.add_q8_0_tensor(p + "hc_attn_up.weight", {kHcLr, kHcDim}, ++seed);
                m.add_f32_tensor(p + "hc_ffn_norm.weight", {kHcDim}, 1.0f);
                m.add_q8_0_tensor(p + "hc_ffn_down.weight", {kHcDim, kHcLr}, ++seed);
                m.add_q8_0_tensor(p + "hc_ffn_inject.weight", {kHcDim, kHc}, ++seed);
                m.add_q8_0_tensor(p + "hc_ffn_up.weight", {kHcLr, kHcDim}, ++seed);
                if (il == 1) {
                    m.add_q8_0_tensor(p + "ple_key.weight", {kEmbd, kHcDim}, ++seed);
                    m.add_q8_0_tensor(p + "ple_value.weight", {kEmbd, kEmbd}, ++seed);
                    m.add_f32_tensor(p + "ple_norm_key.weight", {kHcDim}, 1.0f);
                    m.add_f32_tensor(p + "ple_norm_query.weight", {kHcDim}, 1.0f);
                    m.add_f32_tensor(p + "ple_norm_conv.weight", {kHcDim}, 1.0f);
                    m.add_f32_tensor(p + "ple_conv1d.weight", {kPleConvK, kHcDim}, 0.2f);
                    m.add_q8_0_tensor(p + "indexer.q_proj.weight", {kEmbd, kIdxHeads * kIdxDim}, ++seed);
                    m.add_q8_0_tensor(p + "indexer.k_proj.weight", {kEmbd, kIdxDim}, ++seed);
                    m.add_f32_tensor(p + "indexer.q_norm.weight", {kIdxDim}, 1.0f);
                    m.add_f32_tensor(p + "indexer.k_norm.weight", {kIdxDim}, 1.0f);
                }
                if (il == 0) {
                    m.add_q8_0_tensor(p + "attn_qkv.weight", {kEmbd, kConvDim}, ++seed);
                    m.add_q8_0_tensor(p + "attn_gate.weight", {kEmbd, kDInner}, ++seed);
                    m.add_q8_0_tensor(p + "ssm_alpha.weight", {kEmbd, kVHeads}, ++seed);
                    m.add_q8_0_tensor(p + "ssm_beta.weight", {kEmbd, kVHeads}, ++seed);
                    m.add_f32_tensor(p + "ssm_conv1d.weight", {kConv, kConvDim}, 0.15f);
                    m.add_f32_tensor(p + "ssm_dt.bias", {kVHeads}, 0.0f);
                    m.add_f32_tensor(p + "ssm_a", {kVHeads}, -0.4f);
                    m.add_f32_tensor(p + "ssm_norm.weight", {kSDim}, 1.0f);
                    m.add_q8_0_tensor(p + "ssm_out.weight", {kDInner, kEmbd}, ++seed);
                } else {
                    m.add_q8_0_tensor(p + "attn_q.weight", {kEmbd, 2 * kHead * kDim}, ++seed);
                    m.add_q8_0_tensor(p + "attn_k.weight", {kEmbd, kKv * kDim}, ++seed);
                    m.add_q8_0_tensor(p + "attn_v.weight", {kEmbd, kKv * kDim}, ++seed);
                    m.add_f32_tensor(p + "attn_q_norm.weight", {kDim}, 1.0f);
                    m.add_f32_tensor(p + "attn_k_norm.weight", {kDim}, 1.0f);
                    m.add_q8_0_tensor(p + "attn_output.weight", {kHead * kDim, kEmbd}, ++seed);
                }
                m.add_f32_tensor(p + "ffn_gate_inp.weight", {kEmbd, kExp}, 0.02f);
                m.add_f32_tensor(p + "ffn_gate_inp_shexp.weight", {kEmbd}, 0.02f);
                m.add_q8_0_tensor(p + "ffn_gate_shexp.weight", {kEmbd, kFfSh}, ++seed);
                m.add_q8_0_tensor(p + "ffn_up_shexp.weight", {kEmbd, kFfSh}, ++seed);
                m.add_q8_0_tensor(p + "ffn_down_shexp.weight", {kFfSh, kEmbd}, ++seed);
                m.add_q8_0_tensor(p + "ffn_gate_up_exps.weight", {kEmbd, 2 * kFfExp, kExp}, ++seed);
                m.add_q8_0_tensor(p + "ffn_down_exps.weight", {kFfExp, kEmbd, kExp}, ++seed);
            }
            const std::string mp = "blk." + std::to_string(kTrunk) + ".";
            m.add_q8_0_tensor(mp + "nextn.eh_proj.weight", {2 * kEmbd, kEmbd}, ++seed);
            m.add_f32_tensor(mp + "nextn.enorm.weight", {kEmbd}, 1.0f);
            m.add_f32_tensor(mp + "nextn.hnorm.weight", {kHcDim}, 1.0f);
            m.add_f32_tensor(mp + "nextn.hc_head_norm.weight", {kHcDim}, 1.0f);
            m.add_q8_0_tensor(mp + "nextn.hc_head_down.weight", {kHcDim, kHcLr}, ++seed);
            m.add_q8_0_tensor(mp + "nextn.hc_head_up.weight", {kHcLr, kHcDim}, ++seed);
            m.write(q4_bmtp_path);
        }

        // Gating: default OFF, --no-draft OFF, --batch > 0 + --batch-mtp ON
        {
            Options o;
            o.model = q4_bmtp_path.string();
            o.max_context = 64;
            o.prompt_batch = 32;
            o.graphs = false;
            o.kv_grow = false;
            o.batch = 2;
            auto e_off = Engine::open(o);
            expect(!e_off->steps_guesses(), "qwen4 batch-mtp: steps_guesses() is false when --batch-mtp is off");
            o.batch_mtp = true;
            o.draft = false;
            auto e_nodraft = Engine::open(o);
            expect(!e_nodraft->steps_guesses(), "qwen4 batch-mtp: steps_guesses() is false with --no-draft");
        }

        const std::vector<int32_t> prompt_a = {3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43};         // 11 > idx_top_k=8
        const std::vector<int32_t> prompt_b = {5, 9, 13, 17, 21, 25, 29, 33, 37, 41, 45, 49, 53}; // 13 > idx_top_k=8
        constexpr int kWant = 8;

        for (KvFmt kv_fmt : {KvFmt::kFp16, KvFmt::kQ8_0}) {
            auto solo_run = [&](const std::vector<int32_t>& pr, std::vector<int32_t>& out_toks,
                                std::vector<int32_t>& out_drafts) {
                Options o;
                o.model = q4_bmtp_path.string();
                o.max_context = 64;
                o.prompt_batch = 32;
                o.graphs = false;
                o.kv_grow = false;
                o.kv_format = kv_fmt;
                auto eng = Engine::open(o);
                eng->eval(pr.data(), (int) pr.size(), true);
                out_toks.clear();
                out_drafts.clear();
                int32_t next = most_likely(eng->logits(), eng->n_vocab());
                out_toks.push_back(next);
                for (int i = 1; i < kWant; ++i) {
                    float prob = 0.f;
                    out_drafts.push_back(eng->draft(next, 0, &prob));
                    eng->eval(&next, 1, true);
                    next = most_likely(eng->logits(), eng->n_vocab());
                    out_toks.push_back(next);
                }
            };

            std::vector<int32_t> ref_a, ref_b, draft_a, draft_b;
            solo_run(prompt_a, ref_a, draft_a);
            solo_run(prompt_b, ref_b, draft_b);

            for (bool use_graphs : {false, true}) {
                Options o;
                o.model = q4_bmtp_path.string();
                o.max_context = 64;
                o.prompt_batch = 32;
                o.graphs = use_graphs;
                o.kv_grow = false;
                o.kv_format = kv_fmt;
                o.batch = 2;
                o.batch_mtp = true;
                auto eng = Engine::open(o);
                expect(eng->steps_guesses(), "qwen4 batch-mtp: steps_guesses() active");

                std::vector<int32_t> got_a, got_b;
                eng->bind(0);
                eng->eval(prompt_a.data(), (int) prompt_a.size(), true);
                got_a.push_back(most_likely(eng->logits(), eng->n_vocab()));
                eng->copy_seq(0, 1);

                eng->bind(0);
                eng->reset();
                eng->eval(prompt_b.data(), (int) prompt_b.size(), true);
                got_b.push_back(most_likely(eng->logits(), eng->n_vocab()));
                eng->copy_seq(0, 2);

                int round = 0;
                bool first_draft_exact = false;
                bool post_mixed_draft_exact = false;
                while ((int) got_a.size() < kWant || (int) got_b.size() < kWant) {
                    const int seqs[2] = {1, 2};
                    const int32_t feed[2] = {got_a.back(), got_b.back()};
                    int32_t g[2] = {-1, -1};
                    eng->draft_many(seqs, feed, 2, g);
                    if (round == 0) {
                        first_draft_exact = (g[0] == draft_a[0] && g[1] == draft_b[0]);
                    }
                    // Exercise natural draft_many guesses, forced mixed accept/reject ({2,1}, {1,2}), and {1,1}/{2,2}.
                    if (round == 1) {
                        g[0] = ((int) got_a.size() < kWant) ? ref_a[got_a.size()] : g[0];
                        g[1] = (ref_b[std::min<size_t>(got_b.size(), ref_b.size() - 1)] + 1) % (int32_t) kVocab;
                    } else if (round == 2) {
                        g[0] = (ref_a[std::min<size_t>(got_a.size(), ref_a.size() - 1)] + 1) % (int32_t) kVocab;
                        g[1] = ((int) got_b.size() < kWant) ? ref_b[got_b.size()] : g[1];
                    } else if (round == 3 && (int) got_a.size() - 1 < (int) draft_a.size() &&
                               (int) got_b.size() - 1 < (int) draft_b.size()) {
                        post_mixed_draft_exact =
                            (g[0] == draft_a[got_a.size() - 1] && g[1] == draft_b[got_b.size() - 1]);
                    }
                    if (use_graphs) eng->step_picks();
                    eng->step(seqs, feed, 2, g);
                    int kept[2] = {1, 1};
                    int row = 0;
                    for (int s = 0; s < 2; ++s) {
                        std::vector<int32_t>& got = (s == 0) ? got_a : got_b;
                        const int32_t p0 = eng->picked(row);
                        if ((int) got.size() < kWant) got.push_back(p0);
                        if (g[s] >= 0 && p0 == g[s] && (int) got.size() < kWant) {
                            const int32_t p1 = eng->picked(row + 1);
                            got.push_back(p1);
                            kept[s] = 2;
                        }
                        row += (g[s] >= 0) ? 2 : 1;
                    }
                    eng->keep_step(kept);
                    ++round;
                }
                got_a.resize(kWant);
                got_b.resize(kWant);
                const std::string tag = std::string("qwen4 batch-mtp (") +
                                        (kv_fmt == KvFmt::kQ8_0 ? "q8_0" : "fp16") +
                                        (use_graphs ? ", graphs" : ", eager") + ")";
                expect(first_draft_exact, (tag + ": initial draft_many matches solo draft()").c_str());
                expect(post_mixed_draft_exact,
                       (tag + ": draft_many after mixed accept/reject rollbacks matches solo draft()").c_str());
                expect(got_a == ref_a && got_b == ref_b,
                       (tag + ": both concurrent slots match solo greedy generation bit-for-bit").c_str());
            }
        }
    }

    // 11. PR #557: opt-in --basinkv-qsa (multi-layer QSA trunk selection, blk.40 MTP draft guard,
    //     short-context parity, long-context multi-layer async decode, and conversation-cache save/load roundtrip).
#if !defined(STRATA_GPU_METAL)
    {
        constexpr uint32_t kTrunk = 4, kNextn = 1, kAll = kTrunk + kNextn;
        constexpr uint32_t kEmbd = 256, kVocab = 64, kHc = 4, kHcLr = 64, kHcDim = kHc * kEmbd;
        constexpr uint32_t kExp = 4, kUsed = 2, kFfExp = 64, kFfSh = 64;
        constexpr uint32_t kHead = 8, kKv = 2, kDim = 64, kRot = 64;
        constexpr uint32_t kSDim = 64, kKHeads = 2, kVHeads = 4, kDInner = kVHeads * kSDim;
        constexpr uint32_t kConvDim = 2 * kKHeads * kSDim + kDInner, kConv = 4;
        constexpr uint32_t kIdxHeads = 4, kIdxDim = 64, kIdxTopK = 16;

        const fs::path q4_qsa_path = tmp.path / "qwen4_basinkv_qsa.gguf";
        {
            GgufBuilder m;
            m.add_str("general.architecture", "qwen4exp");
            m.add_u32("qwen4exp.block_count", kAll);
            m.add_u32("qwen4exp.nextn_predict_layers", kNextn);
            m.add_u32("qwen4exp.embedding_length", kEmbd);
            m.add_u32("qwen4exp.vocab_size", kVocab);
            m.add_f32("qwen4exp.attention.layer_norm_rms_epsilon", 1e-6f);
            m.add_u32("qwen4exp.expert_count", kExp);
            m.add_u32("qwen4exp.expert_used_count", kUsed);
            m.add_u32("qwen4exp.expert_feed_forward_length", kFfExp);
            m.add_u32("qwen4exp.expert_shared_feed_forward_length", kFfSh);
            m.add_u32("qwen4exp.hyper_connection.count", kHc);
            m.add_u32("qwen4exp.hyper_connection.low_rank", kHcLr);
            m.add_u32("qwen4exp.attention.head_count", kHead);
            m.add_u32("qwen4exp.attention.head_count_kv", kKv);
            m.add_u32("qwen4exp.attention.key_length", kDim);
            m.add_u32("qwen4exp.attention.value_length", kDim);
            m.add_u32("qwen4exp.rope.dimension_count", kRot);
            m.add_f32("qwen4exp.rope.freq_base", 10000000.0f);
            m.add_u32("qwen4exp.ssm.state_size", kSDim);
            m.add_u32("qwen4exp.ssm.group_count", kKHeads);
            m.add_u32("qwen4exp.ssm.time_step_rank", kVHeads);
            m.add_u32("qwen4exp.ssm.inner_size", kDInner);
            m.add_u32("qwen4exp.ssm.conv_kernel", kConv);
            // Trunk: GDN, Full+QSA, GDN, Full+QSA; MTP blk.4: Full with compress_ratios[4]=4 (to test P1 #1 guard!)
            m.add_u32_arr("qwen4exp.attention.recurrent_layers", {1u, 0u, 1u, 0u, 0u});
            m.add_u32_arr("qwen4exp.attention.compress_ratios", {0u, 4u, 0u, 4u, 4u});
            m.add_u32("qwen4exp.attention.indexer.head_count", kIdxHeads);
            m.add_u32("qwen4exp.attention.indexer.key_length", kIdxDim);
            m.add_u32("qwen4exp.attention.indexer.top_k", kIdxTopK);

            uint32_t seed = 5570;
            m.add_q8_0_tensor("token_embd.weight", {kEmbd, kVocab}, ++seed);
            m.add_q8_0_tensor("output.weight", {kEmbd, kVocab}, ++seed);
            m.add_f32_tensor("output_hc_norm.weight", {kHcDim}, 1.0f);
            m.add_q8_0_tensor("output_hc_down.weight", {kHcDim, kHcLr}, ++seed);
            m.add_q8_0_tensor("output_hc_up.weight", {kHcLr, kHcDim}, ++seed);

            for (uint32_t il = 0; il < kAll; ++il) {
                const std::string p = "blk." + std::to_string(il) + ".";
                m.add_f32_tensor(p + "hc_attn_norm.weight", {kHcDim}, 1.0f);
                m.add_q8_0_tensor(p + "hc_attn_down.weight", {kHcDim, kHcLr}, ++seed);
                m.add_q8_0_tensor(p + "hc_attn_inject.weight", {kHcDim, kHc}, ++seed);
                m.add_q8_0_tensor(p + "hc_attn_up.weight", {kHcLr, kHcDim}, ++seed);
                m.add_f32_tensor(p + "hc_ffn_norm.weight", {kHcDim}, 1.0f);
                m.add_q8_0_tensor(p + "hc_ffn_down.weight", {kHcDim, kHcLr}, ++seed);
                m.add_q8_0_tensor(p + "hc_ffn_inject.weight", {kHcDim, kHc}, ++seed);
                m.add_q8_0_tensor(p + "hc_ffn_up.weight", {kHcLr, kHcDim}, ++seed);
                if (il == 0 || il == 2) {
                    m.add_q8_0_tensor(p + "attn_qkv.weight", {kEmbd, kConvDim}, ++seed);
                    m.add_q8_0_tensor(p + "attn_gate.weight", {kEmbd, kDInner}, ++seed);
                    m.add_q8_0_tensor(p + "ssm_alpha.weight", {kEmbd, kVHeads}, ++seed);
                    m.add_q8_0_tensor(p + "ssm_beta.weight", {kEmbd, kVHeads}, ++seed);
                    m.add_f32_tensor(p + "ssm_conv1d.weight", {kConv, kConvDim}, 0.1f);
                    m.add_f32_tensor(p + "ssm_dt.bias", {kVHeads}, 0.0f);
                    m.add_f32_tensor(p + "ssm_a", {kVHeads}, -0.5f);
                    m.add_f32_tensor(p + "ssm_norm.weight", {kSDim}, 1.0f);
                    m.add_q8_0_tensor(p + "ssm_out.weight", {kDInner, kEmbd}, ++seed);
                } else {
                    m.add_q8_0_tensor(p + "attn_q.weight", {kEmbd, 2 * kHead * kDim}, ++seed);
                    m.add_q8_0_tensor(p + "attn_k.weight", {kEmbd, kKv * kDim}, ++seed);
                    m.add_q8_0_tensor(p + "attn_v.weight", {kEmbd, kKv * kDim}, ++seed);
                    m.add_f32_tensor(p + "attn_q_norm.weight", {kDim}, 1.0f);
                    m.add_f32_tensor(p + "attn_k_norm.weight", {kDim}, 1.0f);
                    m.add_q8_0_tensor(p + "attn_output.weight", {kHead * kDim, kEmbd}, ++seed);
                    // Only trunk layers have indexer weights; omitting them on blk.4 proves blk.4 is never loaded
                    // under --basinkv-qsa (P1 #1 guard)!
                    if (il < kTrunk) {
                        m.add_q8_0_tensor(p + "indexer.q_proj.weight", {kEmbd, kIdxHeads * kIdxDim}, ++seed);
                        m.add_q8_0_tensor(p + "indexer.k_proj.weight", {kEmbd, kIdxDim}, ++seed);
                        m.add_f32_tensor(p + "indexer.q_norm.weight", {kIdxDim}, 1.0f);
                        m.add_f32_tensor(p + "indexer.k_norm.weight", {kIdxDim}, 1.0f);
                    }
                }
                m.add_f32_tensor(p + "ffn_gate_inp.weight", {kEmbd, kExp}, 0.01f);
                m.add_f32_tensor(p + "ffn_gate_inp_shexp.weight", {kEmbd}, 0.01f);
                m.add_q8_0_tensor(p + "ffn_gate_shexp.weight", {kEmbd, kFfSh}, ++seed);
                m.add_q8_0_tensor(p + "ffn_up_shexp.weight", {kEmbd, kFfSh}, ++seed);
                m.add_q8_0_tensor(p + "ffn_down_shexp.weight", {kFfSh, kEmbd}, ++seed);
                m.add_q8_0_tensor(p + "ffn_gate_up_exps.weight", {kEmbd, 2 * kFfExp, kExp}, ++seed);
                m.add_q8_0_tensor(p + "ffn_down_exps.weight", {kFfExp, kEmbd, kExp}, ++seed);
            }
            const std::string mp = "blk." + std::to_string(kTrunk) + ".";
            m.add_q8_0_tensor(mp + "nextn.eh_proj.weight", {2 * kEmbd, kEmbd}, ++seed);
            m.add_f32_tensor(mp + "nextn.enorm.weight", {kEmbd}, 1.0f);
            m.add_f32_tensor(mp + "nextn.hnorm.weight", {kHcDim}, 1.0f);
            m.add_f32_tensor(mp + "nextn.hc_head_norm.weight", {kHcDim}, 1.0f);
            m.add_q8_0_tensor(mp + "nextn.hc_head_down.weight", {kHcDim, kHcLr}, ++seed);
            m.add_q8_0_tensor(mp + "nextn.hc_head_up.weight", {kHcLr, kHcDim}, ++seed);
            m.write(q4_qsa_path);
        }

        // 11a. Validation rejects --basinkv-qsa without --basinkv and on non-qwen4exp
        auto expect_qsa_reject = [&](const fs::path& model, bool basinkv, bool qsa, const char* substr,
                                     const char* label) {
            Options o;
            o.model = model.string();
            o.max_context = 512;
            o.prompt_batch = 64;
            o.graphs = false;
            o.kv_grow = false;
            o.draft = false;
            o.basinkv = basinkv;
            o.basinkv_resident = 256;
            o.basinkv_qsa = qsa;
            bool rejected = false;
            try {
                (void) Engine::open(o);
            } catch (const std::exception& e) {
                rejected = std::string(e.what()).find(substr) != std::string::npos;
                if (!rejected) std::fprintf(stderr, "  unexpected error for %s: %s\n", label, e.what());
            }
            expect(rejected, label);
        };
        expect_qsa_reject(q4_qsa_path, false, true, "requires --basinkv",
                          "#557: reject --basinkv-qsa without --basinkv");
        expect_qsa_reject(inkling_path, true, true, "supported only for Qwen4",
                          "#557: reject --basinkv --basinkv-qsa on non-qwen4exp");

        // 11b. Short-context parity (<= 256 resident): default --basinkv vs --basinkv --basinkv-qsa bit-exact
        {
            auto make_opts = [&](bool basinkv, bool qsa, bool draft) {
                Options o;
                o.model = q4_qsa_path.string();
                o.max_context = 512;
                o.prompt_batch = 64;
                o.graphs = false;
                o.kv_grow = false;
                o.draft = draft;
                o.window = draft ? 4 : 1;
                o.basinkv = basinkv;
                o.basinkv_resident = 256;
                o.basinkv_cap = 4;
                o.basinkv_qsa = qsa;
                return o;
            };
            const int32_t short_toks[12] = {1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41, 45};
            auto e_quest = Engine::open(make_opts(true, false, false));
            auto e_qsa = Engine::open(make_opts(true, true, false));
            e_quest->eval(short_toks, 12, true);
            e_qsa->eval(short_toks, 12, true);
            std::vector<float> l_quest(e_quest->logits(), e_quest->logits() + e_quest->n_vocab());
            std::vector<float> l_qsa(e_qsa->logits(), e_qsa->logits() + e_qsa->n_vocab());
            int32_t next_tok = most_likely(l_qsa.data(), (int) l_qsa.size());
            e_quest->eval(&next_tok, 1, true);
            e_qsa->eval(&next_tok, 1, true);
            std::vector<float> l_quest2(e_quest->logits(), e_quest->logits() + e_quest->n_vocab());
            std::vector<float> l_qsa2(e_qsa->logits(), e_qsa->logits() + e_qsa->n_vocab());
            expect(l_quest == l_qsa && l_quest2 == l_qsa2,
                   "#557: short-context --basinkv-qsa matches --basinkv bit-exact");
            expect(e_qsa->row_format_tag().ends_with(":idxq8") && !e_quest->row_format_tag().ends_with(":idxq8"),
                   "#557: only packed QSA index rows carry the :idxq8 format tag");
            const size_t expected_idx_key_b = (kIdxDim % 32 == 0)
                                                  ? ((size_t) (kIdxDim / 32) * sizeof(uint16_t) + (size_t) kIdxDim)
                                                  : ((size_t) kIdxDim * sizeof(float));
            expect(e_qsa->row_bytes() == e_quest->row_bytes() + 2 * expected_idx_key_b,
                   "#557: card_row_bytes() adds trunk-only idx_pool (2 trunk QSA slots, excludes blk.4)");

            // 11c. Long-context (> 256 resident) with BOTH --no-draft and --draft (blk.4 guard + MTP draft/verify)
            //      and conversation-cache save_rows/save_state -> reset -> load_rows/load_state roundtrip (P1 #2)
            for (bool with_draft : {false, true}) {
                auto eng = Engine::open(make_opts(true, true, with_draft));
                std::vector<int32_t> prompt(301);
                for (size_t i = 0; i < prompt.size(); ++i) prompt[i] = (int32_t) ((i * 7 + 3) % kVocab);
                // Prefill in chunks across resident boundary (256)
                for (size_t off = 0; off < prompt.size(); off += 64) {
                    const int m = (int) std::min<size_t>(64, prompt.size() - off);
                    eng->eval(prompt.data() + off, m, off + (size_t) m == prompt.size());
                }
                bool finite_ok = true;
                for (int v = 0; v < eng->n_vocab(); ++v) finite_ok = finite_ok && std::isfinite(eng->logits()[v]);

                // Save conversation rows + state at unaligned pos = 301 (301 % 4 == 1 tests idx_pool + idx_raw_ring!)
                const size_t rb = eng->row_bytes();
                const size_t sb = eng->state_bytes();
                expect(rb > 0 && sb > 0, with_draft ? "#557: card_row_bytes() > 0 with --draft"
                                                    : "#557: card_row_bytes() > 0 with --no-draft");
                std::vector<uint8_t> saved_rows((size_t) prompt.size() * rb);
                std::vector<uint8_t> saved_state(sb);
                eng->save_rows(0, (int64_t) prompt.size(), saved_rows.data());
                eng->save_state(saved_state.data());

                // Run 20 decode steps across multiple block boundaries (301..320); with --draft also draft & verify!
                std::vector<int32_t> gen_orig;
                int32_t tok = most_likely(eng->logits(), eng->n_vocab());
                for (int step = 0; step < 20; ++step) {
                    gen_orig.push_back(tok);
                    const float* step_logits = nullptr;
                    if (with_draft && eng->drafts()) {
                        float prob = 0.f;
                        const int32_t g = eng->draft(tok, 0, &prob);
                        finite_ok = finite_ok && g >= 0 && g < eng->n_vocab();
                        const int32_t win[2] = {tok, g};
                        eng->window(win, 2);
                        step_logits = eng->logits_of(0);
                        const int32_t t0 = most_likely(step_logits, eng->n_vocab());
                        eng->keep(1);
                        tok = t0;
                    } else {
                        eng->eval(&tok, 1, true);
                        step_logits = eng->logits();
                        tok = most_likely(step_logits, eng->n_vocab());
                    }
                    for (int v = 0; v < eng->n_vocab(); ++v) finite_ok = finite_ok && std::isfinite(step_logits[v]);
                }

                // Reset, restore saved conversation rows + state twice, and verify restored continuation across
                // a QSA idx_block boundary (301..305, exercising restored idx_raw_ring tail + idx_pool) is finite
                // and bit-exact deterministic (zero uninitialized memory, P1 #2).
                auto run_restored = [&]() {
                    eng->reset();
                    eng->load_rows(saved_rows.data(), 0, (int64_t) prompt.size(), 0, (int64_t) prompt.size());
                    eng->load_state(saved_state.data(), (int64_t) prompt.size());
                    int32_t t_cur = gen_orig[0];
                    for (int s = 0; s < 5; ++s) {
                        eng->eval(&t_cur, 1, true);
                        t_cur = most_likely(eng->logits(), eng->n_vocab());
                    }
                    return std::vector<float>(eng->logits(), eng->logits() + eng->n_vocab());
                };
                const std::vector<float> r1 = run_restored();
                const std::vector<float> r2 = run_restored();
                bool restore_ok = !r1.empty() && r1 == r2;
                for (float v : r1) restore_ok = restore_ok && std::isfinite(v);

                expect(finite_ok && restore_ok,
                       with_draft ? "#557: long-context --basinkv-qsa + --draft (blk.40 guard) + save/load roundtrip"
                                  : "#557: long-context --basinkv-qsa + --no-draft + save/load roundtrip");
            }
        }
    }
#endif

    // 12. PR #538: opt-in --stage-next 1 without --stage-ring (pinned-gather & mirror paths, bit-exact parity vs
    //     default OFF, mid-read turn cancellation, staging-shrink OOB guard & invalidation, shrink_host_ram() cleanup).
    {
        constexpr uint32_t kTrunk = 4, kEmbd = 256, kVocab = 64, kHc = 4, kHcLr = 64, kHcDim = kHc * kEmbd;
        constexpr uint32_t kExp = 12, kUsed = 2, kFfExp = 128, kFfSh = 64;
        constexpr uint32_t kHead = 8, kKv = 2, kDim = 64, kRot = 64;
        constexpr uint32_t kSDim = 64, kKHeads = 2, kVHeads = 4, kDInner = kVHeads * kSDim;
        constexpr uint32_t kConvDim = 2 * kKHeads * kSDim + kDInner, kConv = 4;

        const fs::path q4_sn_path = tmp.path / "qwen4_stage_next.gguf";
        {
            GgufBuilder m;
            m.add_str("general.architecture", "qwen4exp");
            m.add_u32("qwen4exp.block_count", kTrunk);
            m.add_u32("qwen4exp.embedding_length", kEmbd);
            m.add_u32("qwen4exp.vocab_size", kVocab);
            m.add_f32("qwen4exp.attention.layer_norm_rms_epsilon", 1e-6f);
            m.add_u32("qwen4exp.expert_count", kExp);
            m.add_u32("qwen4exp.expert_used_count", kUsed);
            m.add_u32("qwen4exp.expert_feed_forward_length", kFfExp);
            m.add_u32("qwen4exp.expert_shared_feed_forward_length", kFfSh);
            m.add_u32("qwen4exp.hyper_connection.count", kHc);
            m.add_u32("qwen4exp.hyper_connection.low_rank", kHcLr);
            m.add_u32("qwen4exp.attention.head_count", kHead);
            m.add_u32("qwen4exp.attention.head_count_kv", kKv);
            m.add_u32("qwen4exp.attention.key_length", kDim);
            m.add_u32("qwen4exp.attention.value_length", kDim);
            m.add_u32("qwen4exp.rope.dimension_count", kRot);
            m.add_f32("qwen4exp.rope.freq_base", 10000000.0f);
            m.add_u32("qwen4exp.ssm.state_size", kSDim);
            m.add_u32("qwen4exp.ssm.group_count", kKHeads);
            m.add_u32("qwen4exp.ssm.time_step_rank", kVHeads);
            m.add_u32("qwen4exp.ssm.inner_size", kDInner);
            m.add_u32("qwen4exp.ssm.conv_kernel", kConv);
            m.add_u32_arr("qwen4exp.attention.recurrent_layers", {1u, 0u, 1u, 0u});

            uint32_t seed = 5380;
            m.add_q8_0_tensor("token_embd.weight", {kEmbd, kVocab}, ++seed);
            m.add_q8_0_tensor("output.weight", {kEmbd, kVocab}, ++seed);
            m.add_f32_tensor("output_hc_norm.weight", {kHcDim}, 1.0f);
            m.add_q8_0_tensor("output_hc_down.weight", {kHcDim, kHcLr}, ++seed);
            m.add_q8_0_tensor("output_hc_up.weight", {kHcLr, kHcDim}, ++seed);

            for (uint32_t il = 0; il < kTrunk; ++il) {
                const std::string p = "blk." + std::to_string(il) + ".";
                m.add_f32_tensor(p + "hc_attn_norm.weight", {kHcDim}, 1.0f);
                m.add_q8_0_tensor(p + "hc_attn_down.weight", {kHcDim, kHcLr}, ++seed);
                m.add_q8_0_tensor(p + "hc_attn_inject.weight", {kHcDim, kHc}, ++seed);
                m.add_q8_0_tensor(p + "hc_attn_up.weight", {kHcLr, kHcDim}, ++seed);
                m.add_f32_tensor(p + "hc_ffn_norm.weight", {kHcDim}, 1.0f);
                m.add_q8_0_tensor(p + "hc_ffn_down.weight", {kHcDim, kHcLr}, ++seed);
                m.add_q8_0_tensor(p + "hc_ffn_inject.weight", {kHcDim, kHc}, ++seed);
                m.add_q8_0_tensor(p + "hc_ffn_up.weight", {kHcLr, kHcDim}, ++seed);
                if (il == 0 || il == 2) {
                    m.add_q8_0_tensor(p + "attn_qkv.weight", {kEmbd, kConvDim}, ++seed);
                    m.add_q8_0_tensor(p + "attn_gate.weight", {kEmbd, kDInner}, ++seed);
                    m.add_q8_0_tensor(p + "ssm_alpha.weight", {kEmbd, kVHeads}, ++seed);
                    m.add_q8_0_tensor(p + "ssm_beta.weight", {kEmbd, kVHeads}, ++seed);
                    m.add_f32_tensor(p + "ssm_conv1d.weight", {kConv, kConvDim}, 0.1f);
                    m.add_f32_tensor(p + "ssm_dt.bias", {kVHeads}, 0.0f);
                    m.add_f32_tensor(p + "ssm_a", {kVHeads}, -0.5f);
                    m.add_f32_tensor(p + "ssm_norm.weight", {kSDim}, 1.0f);
                    m.add_q8_0_tensor(p + "ssm_out.weight", {kDInner, kEmbd}, ++seed);
                } else {
                    m.add_q8_0_tensor(p + "attn_q.weight", {kEmbd, 2 * kHead * kDim}, ++seed);
                    m.add_q8_0_tensor(p + "attn_k.weight", {kEmbd, kKv * kDim}, ++seed);
                    m.add_q8_0_tensor(p + "attn_v.weight", {kEmbd, kKv * kDim}, ++seed);
                    m.add_f32_tensor(p + "attn_q_norm.weight", {kDim}, 1.0f);
                    m.add_f32_tensor(p + "attn_k_norm.weight", {kDim}, 1.0f);
                    m.add_q8_0_tensor(p + "attn_output.weight", {kHead * kDim, kEmbd}, ++seed);
                }
                m.add_f32_tensor(p + "ffn_gate_inp.weight", {kEmbd, kExp}, 0.01f);
                m.add_f32_tensor(p + "ffn_gate_inp_shexp.weight", {kEmbd}, 0.01f);
                m.add_q8_0_tensor(p + "ffn_gate_shexp.weight", {kEmbd, kFfSh}, ++seed);
                m.add_q8_0_tensor(p + "ffn_up_shexp.weight", {kEmbd, kFfSh}, ++seed);
                m.add_q8_0_tensor(p + "ffn_down_shexp.weight", {kFfSh, kEmbd}, ++seed);
                m.add_q8_0_tensor(p + "ffn_gate_up_exps.weight", {kEmbd, 2 * kFfExp, kExp}, ++seed);
                m.add_q8_0_tensor(p + "ffn_down_exps.weight", {kFfExp, kEmbd, kExp}, ++seed);
            }
            m.write(q4_sn_path);
        }

        // Hold 0 experts in VRAM cache (while keeping gpu_experts=true so MMQ moe_rows() stages all 12 experts per
        // layer across 3 calls of 32 tokens = 96 tokens).
        ScopedEnv gpu_exps("STRATA_GPU_EXPERTS", "0");
        std::vector<int32_t> prompt(96);
        for (size_t i = 0; i < prompt.size(); ++i) prompt[i] = (int32_t) ((i * 5 + 1) % kVocab);

        auto make_opts = [&](bool stage_next) {
            Options o;
            o.model = q4_sn_path.string();
            o.max_context = 512;
            o.prompt_batch = 32;
            o.stage_ahead = 32;
            o.stage_ring = false;
            o.stage_next = stage_next;
            o.graphs = false;
            o.kv_grow = false;
            o.draft = false;
            o.gpu_experts = true;
            return o;
        };

#if !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_GPU_METAL)
        {
            // The 47 cold experts fill the 1 MiB LUT budget to within less than one raw expert.
            ScopedEnv cap("STRATA_GPU_EXPERTS", "1"), pin("STRATA_POLY_WARM_PIN_MIB", "1");
            Options o = make_opts(false);
            o.batch = 2;
            o.ram_experts_mib = 1;
            o.cold_q2_lut = true;
            for (bool mapped : {false, true}) {
                o.cold_lut_cache = mapped ? (tmp.path / "warm.tmaclut").string() : "off";
                auto eng = Engine::open(o);
                expect(eng->cold_lut_active() && eng->cold_lut_file_backed() == mapped &&
                           WarmPinTestAccess::packed(*eng, 0),
                       mapped ? "warm promotions respect the mapped LUT reservation"
                              : "warm promotions respect the heap LUT allocation");
            }
        }
#endif

        // 12a. Baseline (--stage-next 0, default OFF): read() populates KV/GDN state without logits, then
        //      eval(&tail_tok, 1, true) computes real non-zero logits over the entire 96-token prompt state.
        const int32_t tail_tok = 7;
        auto read_and_logits = [&](Engine& e) {
            std::vector<float> out;
            if (!e.read(prompt.data(), (int) prompt.size())) return out;
            e.eval(&tail_tok, 1, true);
            out.assign(e.logits(), e.logits() + e.n_vocab());
            return out;
        };
        auto finite_nonzero = [](const std::vector<float>& v) {
            if (v.empty()) return false;
            bool any_nz = false;
            for (float x : v) {
                if (!std::isfinite(x)) return false;
                if (x != 0.f) any_nz = true;
            }
            return any_nz;
        };

        std::vector<float> base_logits;
        {
            ScopedEnv no_mirror("STRATA_POLY_MIRROR", "0");
            auto e = Engine::open(make_opts(false));
            base_logits = read_and_logits(*e);
            expect(finite_nonzero(base_logits), "#538: baseline read() + eval() produces finite non-zero logits");
            expect(StageNextTestAccess::pin_freed(*e), "#538: default OFF allocates zero next_pin_ buffers");
        }

        // 12b. --stage-next 1 without mirror (exercises pinned-gather thread path: next_gather + next_pin_ + next_copy)
        {
            ScopedEnv no_mirror("STRATA_POLY_MIRROR", "0");
            auto e = Engine::open(make_opts(true));
            expect(e->read(prompt.data(), (int) prompt.size()), "#538: non-mirror --stage-next 1 read() succeeds");
            expect(StageNextTestAccess::next_pin_bytes(*e) > 0, "#538: non-mirror path actually allocated & used next_pin_");
            expect(StageNextTestAccess::clean_after_read(*e), "#538: non-mirror read() leaves next_* threads/state clean");
            e->eval(&tail_tok, 1, true);
            std::vector<float> l_dec(e->logits(), e->logits() + e->n_vocab());
            expect(l_dec == base_logits, "#538: non-mirror --stage-next 1 read+decode matches default OFF bit-exact");

            // 12d. P0 #3: mid-read turn cancellation joins next_th_ and drains/clears next_up_il_ cleanly
            e->reset();
            std::function<bool(int, int)> cancel_mid = [](int k, int) { return k < 2; };
            expect(!e->read(prompt.data(), (int) prompt.size(), nullptr, 0, &cancel_mid),
                   "#538: mid-read turn cancellation returns false");
            expect(StageNextTestAccess::clean_after_read(*e),
                   "#538: P0 #3 mid-read cancellation joins next_th_ and clears next_up_il_");
            e->reset();
            const std::vector<float> l_after_cancel = read_and_logits(*e);
            expect(l_after_cancel == base_logits, "#538: post-cancel read+decode matches baseline bit-exact");

            // 12e. P0 #1: staging shrink invalidation (drop_ring_next) + next_copy() defensive OOB bounds guard
            expect(StageNextTestAccess::test_drop_invalidates_gather(*e, 1),
                   "#538: P0 #1 drop_ring_next() joins next_th_ and invalidates next_il_/next_ex_/next_up_il_");
            expect(StageNextTestAccess::test_shrink_oob_guard(*e, 0, 1),
                   "#538: P0 #1 next_copy() refuses OOB DMA after staging shrink and clears state");
            e->reset();
            const std::vector<float> l_after_shrink = read_and_logits(*e);
            expect(l_after_shrink == base_logits, "#538: post-shrink read+decode matches baseline bit-exact");

            // 12f. P1 #5: shrink_host_ram() frees next_pin_[0..1], and subsequent read() re-allocates cleanly
            e->shrink_host_ram();
            expect(StageNextTestAccess::pin_freed(*e), "#538: P1 #5 shrink_host_ram() releases next_pin_[0..1]");
            e->reset();
            const std::vector<float> l_after_realloc = read_and_logits(*e);
            expect(l_after_realloc == base_logits && StageNextTestAccess::next_pin_bytes(*e) > 0,
                   "#538: post-realloc read+decode matches baseline bit-exact");
        }

        // 12c. --stage-next 1 with default mirror (exercises mirror stage(..., up_) path on Linux CUDA)
        {
            ScopedEnv env_sn("STRATA_POLY_STAGE_NEXT", "1");
            auto e = Engine::open(make_opts(false));  // enabled via STRATA_POLY_STAGE_NEXT=1
            expect(e->read(prompt.data(), (int) prompt.size()), "#538: mirror/env --stage-next 1 read() succeeds");
            expect(StageNextTestAccess::clean_after_read(*e), "#538: mirror/env read() leaves next_* state clean");
            e->eval(&tail_tok, 1, true);
            std::vector<float> l_dec(e->logits(), e->logits() + e->n_vocab());
            expect(l_dec == base_logits, "#538: mirror/env --stage-next 1 read+decode matches default OFF bit-exact");
        }

        // 13. Qwen4 opt-in multi-row GPU doorbell + early ring + pool_ wait + defer_rank parity
        {
            ScopedEnv gpu_half("STRATA_GPU_EXPERTS", "20");   // 20/48 experts in VRAM, 28/48 on CPU
            auto make_bell_opts = [&](int ram_mib, int defer_rank, bool graphs) {
                Options o;
                o.model = q4_sn_path.string();
                o.max_context = 512;
                o.prompt_batch = 32;
                o.window = 8;
                o.graphs = graphs;
                o.kv_grow = false;
                o.draft = false;
                o.gpu_experts = true;
                o.ram_experts_mib = ram_mib;
                o.defer_rank = defer_rank;
                return o;
            };
            auto max_abs_diff = [](const std::vector<float>& a, const std::vector<float>& b) {
                if (a.size() != b.size()) return 1e9f;
                float mx = 0.f;
                for (size_t i = 0; i < a.size(); ++i) mx = std::max(mx, std::fabs(a[i] - b[i]));
                return mx;
            };
            auto argmax = [](const std::vector<float>& v) {
                return (int) (std::max_element(v.begin(), v.end()) - v.begin());
            };
            const int32_t seq_toks[12] = {3, 7, 11, 15, 2, 9, 14, 21, 4, 8, 12, 19};

            auto run_suite = [&](Engine& e, std::vector<float>& l1, std::vector<float>& l2, std::vector<float>& l8) {
                e.reset();
                // Single-token decode x3 (warms whole graph + replays)
                for (int i = 0; i < 3; ++i) e.eval(&seq_toks[i], 1, true);
                l1.assign(e.logits(), e.logits() + e.n_vocab());
                // Multi-row window n=2 (MTP size) x2
                e.window(seq_toks + 3, 2);
                l2.assign(e.logits_of(1), e.logits_of(1) + e.n_vocab());
                e.keep(2);
                // Multi-row window n=8 (DFlash2 verify size) x2
                e.window(seq_toks + 4, 8);
                l8.assign(e.logits_of(7), e.logits_of(7) + e.n_vocab());
                e.keep(4);
                e.window(seq_toks + 4, 8);
                std::vector<float> l8b(e.logits_of(7), e.logits_of(7) + e.n_vocab());
                l8.insert(l8.end(), l8b.begin(), l8b.end());
            };

            std::vector<float> ref1, ref2, ref8;
            {
                ScopedEnv e1("STRATA_QWEN4_BELL", "0");
                ScopedEnv e2("STRATA_POLY_BELL_MULTI", "0");
                auto e = Engine::open(make_bell_opts(-1, -1, true));
                run_suite(*e, ref1, ref2, ref8);
                expect(finite_nonzero(ref1) && finite_nonzero(ref2) && finite_nonzero(ref8),
                       "P2-B bell: baseline Qwen4 partial-spill logits are finite non-zero");
            }
            // 13a. STRATA_QWEN4_BELL=1 + STRATA_POLY_BELL_MULTI=1 (whole CUDA graph + early ring)
            std::vector<float> b1, b2, b8;
            {
                ScopedEnv e1("STRATA_QWEN4_BELL", "1");
                ScopedEnv e2("STRATA_POLY_BELL_MULTI", "1");
                ScopedEnv bt_unset("STRATA_POLY_BELL_THREAD", nullptr);
                auto e = Engine::open(make_bell_opts(-1, -1, true));
                expect(!StageNextTestAccess::bell_thread_enabled(*e) && !StageNextTestAccess::bell_thread_used(*e),
                       "#688: STRATA_POLY_BELL_THREAD defaults OFF");
                run_suite(*e, b1, b2, b8);
                const float d1 = max_abs_diff(ref1, b1);
                const float d2 = max_abs_diff(ref2, b2);
                const float d8 = max_abs_diff(ref8, b8);
                expect(d1 < 1e-4f && argmax(ref1) == argmax(b1),
                       "P2-B bell: Qwen4 n=1 early-ring doorbell matches baseline");
                expect(d2 < 1e-4f && argmax(ref2) == argmax(b2),
                       "P2-B bell: Qwen4 n=2 multi-row doorbell matches baseline");
                expect(d8 < 1e-4f,
                       "P2-B bell: Qwen4 n=8 multi-row doorbell matches baseline across graph replay");
            }
            // 13b. STRATA_QWEN4_BELL=1 + STRATA_POLY_BELL_MULTI=1 + --ram-experts-mib 1 (soft-mmap on Windows + pool_ fallback)
            {
#ifdef _WIN32
                ScopedEnv uncached("STRATA_POOL_UNCACHED", nullptr);
                {
                    ScopedEnv mapped("STRATA_COLD_POOL", nullptr);
                    ScopedEnv e1("STRATA_QWEN4_BELL", "1");
                    ScopedEnv e2("STRATA_POLY_BELL_MULTI", "1");
                    auto soft = Engine::open(make_bell_opts(1, -1, true));
                    expect(StageNextTestAccess::check_soft_budget(*soft),
                           "Windows mapped cold tail trims before hot pages and can trim refaulted pages again");
                    std::vector<float> s1, s2, s8;
                    run_suite(*soft, s1, s2, s8);
                    expect(max_abs_diff(ref1, s1) < 1e-4f && max_abs_diff(ref2, s2) < 1e-4f &&
                               max_abs_diff(ref8, s8) < 1e-4f,
                           "Windows soft-mmap (--ram-experts-mib 1) matches baseline");
                }
                for (bool via_env : {false, true}) {
                    ScopedEnv mapped("STRATA_COLD_POOL", nullptr);
                    ScopedEnv request("STRATA_POOL_UNCACHED", via_env ? "1" : nullptr);
                    auto opts = make_bell_opts(1, -1, true);
                    opts.pool_uncached = !via_env;
                    auto fallback = Engine::open(opts);
                    expect(!fallback->uses_mapped_cold_experts() && !fallback->pool_uncached() &&
                               StageNextTestAccess::cold_pool_readers(*fallback) > 0,
                           via_env ? "Windows STRATA_POOL_UNCACHED=1 falls back to the cached read pool"
                                   : "Windows --pool-uncached falls back to the cached read pool");
                }
#endif
                ScopedEnv pool("STRATA_COLD_POOL", "1");
                ScopedEnv e1("STRATA_QWEN4_BELL", "1");
                ScopedEnv e2("STRATA_POLY_BELL_MULTI", "1");
                auto e = Engine::open(make_bell_opts(1, -1, true));
                const size_t readers = StageNextTestAccess::cold_pool_readers(*e);
                expect(readers >= 2 && readers <= 4, "bounded cold read pool starts two to four readers");
                std::vector<float> p1, p2, p8;
                run_suite(*e, p1, p2, p8);
                expect(max_abs_diff(ref1, p1) < 1e-4f && max_abs_diff(ref2, p2) < 1e-4f &&
                           max_abs_diff(ref8, p8) < 1e-4f,
                       "P2-B bell: Qwen4 doorbell + pool_ (--ram-experts-mib 1) matches baseline");
            }
            // 13c. STRATA_QWEN4_BELL=1 + STRATA_POLY_BELL_MULTI=1 + --ram-experts-mib 1 + --defer-rank 1 vs non-bell defer
            std::vector<float> dref1, dref2, dref8, dp1, dp2, dp8;
            {
                ScopedEnv pool("STRATA_COLD_POOL", "1");
                {
                    ScopedEnv e1("STRATA_QWEN4_BELL", "0");
                    ScopedEnv e2("STRATA_POLY_BELL_MULTI", "0");
                    auto e = Engine::open(make_bell_opts(-1, 1, true));
                    run_suite(*e, dref1, dref2, dref8);
                }
                ScopedEnv e1("STRATA_QWEN4_BELL", "1");
                ScopedEnv e2("STRATA_POLY_BELL_MULTI", "1");
                ScopedEnv bt_unset("STRATA_POLY_BELL_THREAD", nullptr);
                auto e = Engine::open(make_bell_opts(1, 1, true));
                run_suite(*e, dp1, dp2, dp8);
                expect(max_abs_diff(dref1, dp1) < 1e-4f && max_abs_diff(dref2, dp2) < 1e-4f &&
                           max_abs_diff(dref8, dp8) < 1e-4f,
                       "P2-B bell: Qwen4 doorbell + pool_ + --defer-rank 1 matches non-bell defer baseline");
            }
            // 13d. STRATA_QWEN4_BELL=1 + STRATA_POLY_BELL_MULTI=1 + --defer-rank 0 vs non-bell --defer-rank 0
            {
                std::vector<float> d0ref1, d0ref2, d0ref8;
                {
                    ScopedEnv e1("STRATA_QWEN4_BELL", "0");
                    ScopedEnv e2("STRATA_POLY_BELL_MULTI", "0");
                    auto e = Engine::open(make_bell_opts(-1, 0, true));
                    run_suite(*e, d0ref1, d0ref2, d0ref8);
                }
                ScopedEnv e1("STRATA_QWEN4_BELL", "1");
                ScopedEnv e2("STRATA_POLY_BELL_MULTI", "1");
                auto e = Engine::open(make_bell_opts(1, 0, true));
                std::vector<float> d0p1, d0p2, d0p8;
                run_suite(*e, d0p1, d0p2, d0p8);
                expect(max_abs_diff(d0ref1, d0p1) < 1e-4f && max_abs_diff(d0ref2, d0p2) < 1e-4f &&
                           max_abs_diff(d0ref8, d0p8) < 1e-4f &&
                           argmax(d0ref1) == argmax(d0p1) && argmax(d0ref2) == argmax(d0p2) &&
                           argmax(d0ref8) == argmax(d0p8),
                       "P2-B bell: Qwen4 doorbell + pool_ + --defer-rank 0 (gr_inj_def_) matches non-bell defer");
            }
            // 13d. STRATA_POLY_TRIM_STACK=1 + STRATA_POLY_PASS_GRAPHS=2 + STRATA_POLY_ASYNC_RETURN=1
            {
                ScopedEnv e1("STRATA_QWEN4_BELL", "1");
                ScopedEnv e2("STRATA_POLY_BELL_MULTI", "1");
                ScopedEnv e3("STRATA_POLY_TRIM_STACK", "1");
                ScopedEnv e4("STRATA_POLY_PASS_GRAPHS", "2");
                ScopedEnv e5("STRATA_POLY_ASYNC_RETURN", "1");
                auto e = Engine::open(make_bell_opts(-1, -1, true));
                std::vector<float> t1, t2, t8;
                run_suite(*e, t1, t2, t8);
                expect(max_abs_diff(ref1, t1) < 1e-4f && max_abs_diff(ref2, t2) < 1e-4f &&
                           max_abs_diff(ref8, t8) < 1e-4f,
                       "P2-B vram/lru/async: Qwen4 TRIM_STACK + PASS_GRAPHS=2 + ASYNC_RETURN matches baseline");
            }
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
            // 13e. #688: Qwen4 STRATA_POLY_BELL_THREAD=1 (bell_serve_aside()) bitwise parity across inline, pool_, defer
            {
                {
                    ScopedEnv e1("STRATA_QWEN4_BELL", "1");
                    ScopedEnv e2("STRATA_POLY_BELL_MULTI", "1");
                    ScopedEnv bt("STRATA_POLY_BELL_THREAD", "0");
                    auto e = Engine::open(make_bell_opts(-1, -1, true));
                    std::vector<float> off1, off2, off8;
                    run_suite(*e, off1, off2, off8);
                    expect(!StageNextTestAccess::bell_thread_enabled(*e) &&
                               !StageNextTestAccess::bell_thread_used(*e) &&
                               off1 == b1 && off2 == b2 && off8 == b8,
                           "#688: Qwen4 STRATA_POLY_BELL_THREAD=0 keeps inline bell_serve() path bit-identical");
                }
                {
                    ScopedEnv e1("STRATA_QWEN4_BELL", "1");
                    ScopedEnv e2("STRATA_POLY_BELL_MULTI", "1");
                    ScopedEnv bt("STRATA_POLY_BELL_THREAD", "1");
                    auto e = Engine::open(make_bell_opts(-1, -1, true));
                    std::vector<float> bt1, bt2, bt8;
                    run_suite(*e, bt1, bt2, bt8);
                    expect(StageNextTestAccess::bell_thread_enabled(*e) &&
                               StageNextTestAccess::bell_thread_used(*e) &&
                               bt1 == b1 && bt2 == b2 && bt8 == b8,
                           "#688: Qwen4 STRATA_POLY_BELL_THREAD=1 matches inline bell_serve() bit-exactly (n=1/2/8 + replay)");
                }
                {
                    ScopedEnv pool("STRATA_COLD_POOL", "1");
                    ScopedEnv e1("STRATA_QWEN4_BELL", "1");
                    ScopedEnv e2("STRATA_POLY_BELL_MULTI", "1");
                    ScopedEnv bt("STRATA_POLY_BELL_THREAD", "1");
                    auto e = Engine::open(make_bell_opts(1, -1, true));
                    std::vector<float> tp1, tp2, tp8;
                    run_suite(*e, tp1, tp2, tp8);
                    expect(StageNextTestAccess::bell_thread_used(*e) &&
                               max_abs_diff(ref1, tp1) < 1e-4f && max_abs_diff(ref2, tp2) < 1e-4f &&
                               max_abs_diff(ref8, tp8) < 1e-4f,
                           "#688: Qwen4 STRATA_POLY_BELL_THREAD=1 + pool_ (--ram-experts-mib 1) matches baseline");
                }
                {
                    ScopedEnv pool("STRATA_COLD_POOL", "1");
                    ScopedEnv e1("STRATA_QWEN4_BELL", "1");
                    ScopedEnv e2("STRATA_POLY_BELL_MULTI", "1");
                    ScopedEnv bt("STRATA_POLY_BELL_THREAD", "1");
                    auto e = Engine::open(make_bell_opts(1, 1, true));
                    std::vector<float> td1, td2, td8;
                    run_suite(*e, td1, td2, td8);
                    expect(StageNextTestAccess::bell_thread_enabled(*e) &&
                               StageNextTestAccess::bell_thread_used(*e) &&
                               td1 == dp1 && td2 == dp2 && td8 == dp8,
                           "#688: Qwen4 STRATA_POLY_BELL_THREAD=1 + pool_ + --defer-rank 1 matches inline defer bit-exactly");
                }
            }
#endif
        }
    }

    // 13. #340: Turing opt-in --prompt-int8 / --no-prompt-int8 unlocked for Gemma 4 and Qwen4 (default OFF),
    //     while --attn-requant / --loop-bf16 stay Inkling 2 only and unsupported archs still reject --prompt-int8.
    {
        const fs::path q4_p = tmp.path / "qwen4.gguf";
        // 13a. Gemma 4 accepts --prompt-int8 (1) and --no-prompt-int8 (0) and matches default (-1) on synthetic prefill+decode
        {
            const auto run_g4 = [&](int pi8) {
                Options o;
                o.model = gemma_path.string();
                o.max_context = 64;
                o.prompt_batch = 16;
                o.prompt_int8 = pi8;
                o.draft = false;
                o.threads = 2;
                o.vram_reserve_mib = 0;
                auto e = Engine::open(o);
                const int32_t toks[4] = {1, 2, 3, 4};
                e->eval(toks, 4, true);
                return std::vector<float>(e->logits(), e->logits() + e->n_vocab());
            };
            const std::vector<float> base = run_g4(-1);
            const std::vector<float> on = run_g4(1);
            const std::vector<float> off = run_g4(0);
            bool finite = !base.empty() && on.size() == base.size() && off.size() == base.size();
            float max_diff = 0.0f;
            for (size_t i = 0; finite && i < base.size(); ++i) {
                finite = std::isfinite(base[i]) && std::isfinite(on[i]) && std::isfinite(off[i]);
                max_diff = std::max(max_diff, std::fabs(base[i] - on[i]));
                max_diff = std::max(max_diff, std::fabs(base[i] - off[i]));
            }
            expect(finite && max_diff < 1e-3f, "#340: Gemma 4 accepts --prompt-int8 / --no-prompt-int8 with parity vs default");
        }
        // 13b. Qwen4 accepts --prompt-int8 (1) and --no-prompt-int8 (0) and matches default (-1)
        {
            const auto run_q4 = [&](int pi8) {
                Options o;
                o.model = q4_p.string();
                o.max_context = 64;
                o.prompt_batch = 16;
                o.prompt_int8 = pi8;
                o.draft = false;
                o.threads = 2;
                o.vram_reserve_mib = 0;
                auto e = Engine::open(o);
                const int32_t toks[4] = {1, 2, 3, 4};
                e->eval(toks, 4, true);
                return std::vector<float>(e->logits(), e->logits() + e->n_vocab());
            };
            const std::vector<float> base = run_q4(-1);
            const std::vector<float> on = run_q4(1);
            const std::vector<float> off = run_q4(0);
            bool finite = !base.empty() && on.size() == base.size() && off.size() == base.size();
            float max_diff = 0.0f;
            for (size_t i = 0; finite && i < base.size(); ++i) {
                finite = std::isfinite(base[i]) && std::isfinite(on[i]) && std::isfinite(off[i]);
                max_diff = std::max(max_diff, std::fabs(base[i] - on[i]));
                max_diff = std::max(max_diff, std::fabs(base[i] - off[i]));
            }
            expect(finite && max_diff < 1e-3f, "#340: Qwen4 accepts --prompt-int8 / --no-prompt-int8 with parity vs default");
        }
        // 13c. --attn-requant and --loop-bf16 stay Inkling 2 only on Gemma 4 and Qwen4
        for (const auto& [label, path] : std::vector<std::pair<const char*, fs::path>>{
                 {"Gemma 4", gemma_path}, {"Qwen4", q4_p}}) {
            Options o;
            o.model = path.string();
            o.max_context = 64;
            o.loop_bf16 = true;
            bool rejected = false;
            try {
                (void) Engine::open(o);
            } catch (const std::exception& e) {
                rejected = std::string(e.what()).find("--loop-bf16") != std::string::npos;
            }
            expect(rejected, (std::string("#340: ") + label + " still rejects --loop-bf16").c_str());
        }
        // 13d. Unsupported arch (qwen35moe) still rejects --prompt-int8
        {
            const fs::path q35_stub = tmp.path / "qwen35-stub.gguf";
            GgufBuilder gb;
            gb.add_str("general.architecture", "qwen35moe");
            gb.write(q35_stub);
            Options o;
            o.model = q35_stub.string();
            o.max_context = 64;
            o.prompt_int8 = 1;
            bool rejected = false;
            try {
                (void) Engine::open(o);
            } catch (const std::exception& e) {
                rejected = std::string(e.what()).find("--prompt-int8") != std::string::npos &&
                           std::string(e.what()).find("qwen35moe") != std::string::npos;
            }
            expect(rejected, "#340: unsupported architecture (qwen35moe) still rejects --prompt-int8");
        }
    }

    // ---- Qwen4 --batch-mtp: full GDN + PLE + QSA + 4-stream MTP multi-slot speculative decoding ----
    {
        constexpr uint32_t kTrunk = 2, kNextn = 1, kAll = kTrunk + kNextn;
        constexpr uint32_t kEmbd = 256, kVocab = 256, kHc = 4, kHcDim = kHc * kEmbd, kHcLr = 256;
        constexpr uint32_t kExp = 4, kUsed = 2, kFfExp = 256, kFfSh = 256;
        constexpr uint32_t kHead = 4, kKv = 1, kDim = 64, kRot = 64;
        constexpr uint32_t kSDim = 128, kKHeads = 1, kVHeads = 2, kDInner = 256, kConv = 4;
        constexpr uint32_t kConvDim = 2 * kKHeads * kSDim + kDInner;
        constexpr uint32_t kIdxHeads = 2, kIdxDim = 128, kIdxTopK = 8;
        constexpr uint32_t kPleNgram = 3, kPlePerGram = 2, kPleConvK = 4, kPleHeadDim = 64, kPleRows = 64;

        const fs::path q4_bmtp_path = tmp.path / "qwen4_full_batch_mtp.gguf";
        {
            GgufBuilder m;
            m.add_str("general.architecture", "qwen4exp");
            m.add_u32("qwen4exp.block_count", kAll);
            m.add_u32("qwen4exp.nextn_predict_layers", kNextn);
            m.add_u32("qwen4exp.embedding_length", kEmbd);
            m.add_u32("qwen4exp.vocab_size", kVocab);
            m.add_f32("qwen4exp.attention.layer_norm_rms_epsilon", 1e-6f);
            m.add_u32("qwen4exp.expert_count", kExp);
            m.add_u32("qwen4exp.expert_used_count", kUsed);
            m.add_u32("qwen4exp.expert_feed_forward_length", kFfExp);
            m.add_u32("qwen4exp.expert_shared_feed_forward_length", kFfSh);
            m.add_u32("qwen4exp.hyper_connection.count", kHc);
            m.add_u32("qwen4exp.hyper_connection.low_rank", kHcLr);
            m.add_u32("qwen4exp.attention.head_count", kHead);
            m.add_u32("qwen4exp.attention.head_count_kv", kKv);
            m.add_u32("qwen4exp.attention.key_length", kDim);
            m.add_u32("qwen4exp.attention.value_length", kDim);
            m.add_u32("qwen4exp.rope.dimension_count", kRot);
            m.add_f32("qwen4exp.rope.freq_base", 10000000.0f);
            m.add_u32("qwen4exp.ssm.state_size", kSDim);
            m.add_u32("qwen4exp.ssm.group_count", kKHeads);
            m.add_u32("qwen4exp.ssm.time_step_rank", kVHeads);
            m.add_u32("qwen4exp.ssm.inner_size", kDInner);
            m.add_u32("qwen4exp.ssm.conv_kernel", kConv);
            m.add_u32_arr("qwen4exp.attention.recurrent_layers", {1u, 0u, 0u});
            m.add_u32_arr("qwen4exp.attention.compress_ratios", {0u, 4u, 0u});
            m.add_u32("qwen4exp.attention.indexer.head_count", kIdxHeads);
            m.add_u32("qwen4exp.attention.indexer.key_length", kIdxDim);
            m.add_u32("qwen4exp.attention.indexer.top_k", kIdxTopK);
            m.add_u32_arr("qwen4exp.ple.layers", {1u});
            m.add_u32("qwen4exp.ple.ngram_size", kPleNgram);
            m.add_u32("qwen4exp.ple.heads_per_ngram", kPlePerGram);
            m.add_u32("qwen4exp.ple.conv_kernel", kPleConvK);
            m.add_u32("qwen4exp.embedding_length_per_layer_input", kPleHeadDim);
            m.add_u32("qwen4exp.ple.eos_token_id", 0u);
            m.add_u32_arr("qwen4exp.ple.layer_multipliers", {131u, 257u, 521u});
            m.add_u32_arr("qwen4exp.ple.head_offsets", {0u, 16u, 32u, 48u});
            m.add_u32_arr("qwen4exp.ple.head_vocab_sizes", {16u, 16u, 16u, 16u});

            uint32_t seed = 9100;
            m.add_q8_0_tensor("token_embd.weight", {kEmbd, kVocab}, ++seed);
            m.add_q8_0_tensor("output.weight", {kEmbd, kVocab}, ++seed);
            m.add_f32_tensor("output_hc_norm.weight", {kHcDim}, 1.0f);
            m.add_q8_0_tensor("output_hc_down.weight", {kHcDim, kHcLr}, ++seed);
            m.add_q8_0_tensor("output_hc_up.weight", {kHcLr, kHcDim}, ++seed);
            m.add_q8_0_tensor("per_layer_token_embd.weight", {kPleHeadDim, kPleRows}, ++seed);

            for (uint32_t il = 0; il < kAll; ++il) {
                const std::string p = "blk." + std::to_string(il) + ".";
                m.add_f32_tensor(p + "hc_attn_norm.weight", {kHcDim}, 1.0f);
                m.add_q8_0_tensor(p + "hc_attn_down.weight", {kHcDim, kHcLr}, ++seed);
                m.add_q8_0_tensor(p + "hc_attn_inject.weight", {kHcDim, kHc}, ++seed);
                m.add_q8_0_tensor(p + "hc_attn_up.weight", {kHcLr, kHcDim}, ++seed);
                m.add_f32_tensor(p + "hc_ffn_norm.weight", {kHcDim}, 1.0f);
                m.add_q8_0_tensor(p + "hc_ffn_down.weight", {kHcDim, kHcLr}, ++seed);
                m.add_q8_0_tensor(p + "hc_ffn_inject.weight", {kHcDim, kHc}, ++seed);
                m.add_q8_0_tensor(p + "hc_ffn_up.weight", {kHcLr, kHcDim}, ++seed);
                if (il == 1) {
                    m.add_q8_0_tensor(p + "ple_key.weight", {kEmbd, kHcDim}, ++seed);
                    m.add_q8_0_tensor(p + "ple_value.weight", {kEmbd, kEmbd}, ++seed);
                    m.add_f32_tensor(p + "ple_norm_key.weight", {kHcDim}, 1.0f);
                    m.add_f32_tensor(p + "ple_norm_query.weight", {kHcDim}, 1.0f);
                    m.add_f32_tensor(p + "ple_norm_conv.weight", {kHcDim}, 1.0f);
                    m.add_f32_tensor(p + "ple_conv1d.weight", {kPleConvK, kHcDim}, 0.2f);
                    m.add_q8_0_tensor(p + "indexer.q_proj.weight", {kEmbd, kIdxHeads * kIdxDim}, ++seed);
                    m.add_q8_0_tensor(p + "indexer.k_proj.weight", {kEmbd, kIdxDim}, ++seed);
                    m.add_f32_tensor(p + "indexer.q_norm.weight", {kIdxDim}, 1.0f);
                    m.add_f32_tensor(p + "indexer.k_norm.weight", {kIdxDim}, 1.0f);
                }
                if (il == 0) {
                    m.add_q8_0_tensor(p + "attn_qkv.weight", {kEmbd, kConvDim}, ++seed);
                    m.add_q8_0_tensor(p + "attn_gate.weight", {kEmbd, kDInner}, ++seed);
                    m.add_q8_0_tensor(p + "ssm_alpha.weight", {kEmbd, kVHeads}, ++seed);
                    m.add_q8_0_tensor(p + "ssm_beta.weight", {kEmbd, kVHeads}, ++seed);
                    m.add_f32_tensor(p + "ssm_conv1d.weight", {kConv, kConvDim}, 0.15f);
                    m.add_f32_tensor(p + "ssm_dt.bias", {kVHeads}, 0.0f);
                    m.add_f32_tensor(p + "ssm_a", {kVHeads}, -0.4f);
                    m.add_f32_tensor(p + "ssm_norm.weight", {kSDim}, 1.0f);
                    m.add_q8_0_tensor(p + "ssm_out.weight", {kDInner, kEmbd}, ++seed);
                } else {
                    m.add_q8_0_tensor(p + "attn_q.weight", {kEmbd, 2 * kHead * kDim}, ++seed);
                    m.add_q8_0_tensor(p + "attn_k.weight", {kEmbd, kKv * kDim}, ++seed);
                    m.add_q8_0_tensor(p + "attn_v.weight", {kEmbd, kKv * kDim}, ++seed);
                    m.add_f32_tensor(p + "attn_q_norm.weight", {kDim}, 1.0f);
                    m.add_f32_tensor(p + "attn_k_norm.weight", {kDim}, 1.0f);
                    m.add_q8_0_tensor(p + "attn_output.weight", {kHead * kDim, kEmbd}, ++seed);
                }
                m.add_f32_tensor(p + "ffn_gate_inp.weight", {kEmbd, kExp}, 0.02f);
                m.add_f32_tensor(p + "ffn_gate_inp_shexp.weight", {kEmbd}, 0.02f);
                m.add_q8_0_tensor(p + "ffn_gate_shexp.weight", {kEmbd, kFfSh}, ++seed);
                m.add_q8_0_tensor(p + "ffn_up_shexp.weight", {kEmbd, kFfSh}, ++seed);
                m.add_q8_0_tensor(p + "ffn_down_shexp.weight", {kFfSh, kEmbd}, ++seed);
                m.add_q8_0_tensor(p + "ffn_gate_up_exps.weight", {kEmbd, 2 * kFfExp, kExp}, ++seed);
                m.add_q8_0_tensor(p + "ffn_down_exps.weight", {kFfExp, kEmbd, kExp}, ++seed);
            }
            const std::string mp = "blk." + std::to_string(kTrunk) + ".";
            m.add_q8_0_tensor(mp + "nextn.eh_proj.weight", {2 * kEmbd, kEmbd}, ++seed);
            m.add_f32_tensor(mp + "nextn.enorm.weight", {kEmbd}, 1.0f);
            m.add_f32_tensor(mp + "nextn.hnorm.weight", {kHcDim}, 1.0f);
            m.add_f32_tensor(mp + "nextn.hc_head_norm.weight", {kHcDim}, 1.0f);
            m.add_q8_0_tensor(mp + "nextn.hc_head_down.weight", {kHcDim, kHcLr}, ++seed);
            m.add_q8_0_tensor(mp + "nextn.hc_head_up.weight", {kHcLr, kHcDim}, ++seed);
            m.write(q4_bmtp_path);
        }

        // Gating: default OFF, --no-draft OFF, --batch > 0 + --batch-mtp ON
        {
            Options o;
            o.model = q4_bmtp_path.string();
            o.max_context = 64;
            o.prompt_batch = 32;
            o.graphs = false;
            o.kv_grow = false;
            o.batch = 2;
            auto e_off = Engine::open(o);
            expect(!e_off->steps_guesses(), "qwen4 batch-mtp: steps_guesses() is false when --batch-mtp is off");
            o.batch_mtp = true;
            o.draft = false;
            auto e_nodraft = Engine::open(o);
            expect(!e_nodraft->steps_guesses(), "qwen4 batch-mtp: steps_guesses() is false with --no-draft");
        }

        const std::vector<int32_t> prompt_a = {3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43};         // 11 > idx_top_k=8
        const std::vector<int32_t> prompt_b = {5, 9, 13, 17, 21, 25, 29, 33, 37, 41, 45, 49, 53}; // 13 > idx_top_k=8
        constexpr int kWant = 8;

        for (KvFmt kv_fmt : {KvFmt::kFp16, KvFmt::kQ8_0}) {
            auto solo_run = [&](const std::vector<int32_t>& pr, std::vector<int32_t>& out_toks,
                                std::vector<int32_t>& out_drafts) {
                Options o;
                o.model = q4_bmtp_path.string();
                o.max_context = 64;
                o.prompt_batch = 32;
                o.graphs = false;
                o.kv_grow = false;
                o.kv_format = kv_fmt;
                auto eng = Engine::open(o);
                eng->eval(pr.data(), (int) pr.size(), true);
                out_toks.clear();
                out_drafts.clear();
                int32_t next = most_likely(eng->logits(), eng->n_vocab());
                out_toks.push_back(next);
                for (int i = 1; i < kWant; ++i) {
                    float prob = 0.f;
                    out_drafts.push_back(eng->draft(next, 0, &prob));
                    eng->eval(&next, 1, true);
                    next = most_likely(eng->logits(), eng->n_vocab());
                    out_toks.push_back(next);
                }
            };

            std::vector<int32_t> ref_a, ref_b, draft_a, draft_b;
            solo_run(prompt_a, ref_a, draft_a);
            solo_run(prompt_b, ref_b, draft_b);

            for (bool use_graphs : {false, true}) {
                Options o;
                o.model = q4_bmtp_path.string();
                o.max_context = 64;
                o.prompt_batch = 32;
                o.graphs = use_graphs;
                o.kv_grow = false;
                o.kv_format = kv_fmt;
                o.batch = 2;
                o.batch_mtp = true;
                auto eng = Engine::open(o);
                expect(eng->steps_guesses(), "qwen4 batch-mtp: steps_guesses() active");

                std::vector<int32_t> got_a, got_b;
                eng->bind(0);
                eng->eval(prompt_a.data(), (int) prompt_a.size(), true);
                got_a.push_back(most_likely(eng->logits(), eng->n_vocab()));
                eng->copy_seq(0, 1);

                eng->bind(0);
                eng->reset();
                eng->eval(prompt_b.data(), (int) prompt_b.size(), true);
                got_b.push_back(most_likely(eng->logits(), eng->n_vocab()));
                eng->copy_seq(0, 2);

                int round = 0;
                bool first_draft_exact = false;
                bool post_mixed_draft_exact = false;
                while ((int) got_a.size() < kWant || (int) got_b.size() < kWant) {
                    const int seqs[2] = {1, 2};
                    const int32_t feed[2] = {got_a.back(), got_b.back()};
                    int32_t g[2] = {-1, -1};
                    eng->draft_many(seqs, feed, 2, g);
                    if (round == 0) {
                        first_draft_exact = (g[0] == draft_a[0] && g[1] == draft_b[0]);
                    }
                    // Exercise natural draft_many guesses, forced mixed accept/reject ({2,1}, {1,2}), and {1,1}/{2,2}.
                    if (round == 1) {
                        g[0] = ((int) got_a.size() < kWant) ? ref_a[got_a.size()] : g[0];
                        g[1] = (ref_b[std::min<size_t>(got_b.size(), ref_b.size() - 1)] + 1) % (int32_t) kVocab;
                    } else if (round == 2) {
                        g[0] = (ref_a[std::min<size_t>(got_a.size(), ref_a.size() - 1)] + 1) % (int32_t) kVocab;
                        g[1] = ((int) got_b.size() < kWant) ? ref_b[got_b.size()] : g[1];
                    } else if (round == 3 && (int) got_a.size() - 1 < (int) draft_a.size() &&
                               (int) got_b.size() - 1 < (int) draft_b.size()) {
                        post_mixed_draft_exact =
                            (g[0] == draft_a[got_a.size() - 1] && g[1] == draft_b[got_b.size() - 1]);
                    }
                    if (use_graphs) eng->step_picks();
                    eng->step(seqs, feed, 2, g);
                    int kept[2] = {1, 1};
                    int row = 0;
                    for (int s = 0; s < 2; ++s) {
                        std::vector<int32_t>& got = (s == 0) ? got_a : got_b;
                        const int32_t p0 = eng->picked(row);
                        if ((int) got.size() < kWant) got.push_back(p0);
                        if (g[s] >= 0 && p0 == g[s] && (int) got.size() < kWant) {
                            const int32_t p1 = eng->picked(row + 1);
                            got.push_back(p1);
                            kept[s] = 2;
                        }
                        row += (g[s] >= 0) ? 2 : 1;
                    }
                    eng->keep_step(kept);
                    ++round;
                }
                got_a.resize(kWant);
                got_b.resize(kWant);
                const std::string tag = std::string("qwen4 batch-mtp (") +
                                        (kv_fmt == KvFmt::kQ8_0 ? "q8_0" : "fp16") +
                                        (use_graphs ? ", graphs" : ", eager") + ")";
                expect(first_draft_exact, (tag + ": initial draft_many matches solo draft()").c_str());
                expect(post_mixed_draft_exact,
                       (tag + ": draft_many after mixed accept/reject rollbacks matches solo draft()").c_str());
                expect(got_a == ref_a && got_b == ref_b,
                       (tag + ": both concurrent slots match solo greedy generation bit-for-bit").c_str());
            }
        }

        // Partial-cache --batch-mtp on/auto + --defer-rank 0 + --snap-dtype fp16/bf16 + --draft-cache-boost +
        // win_/step_seqs_ mutual exclusion.
        {
            ScopedEnv partial_gpu("STRATA_GPU_EXPERTS", "2");

            auto run_partial_solo = [&](const std::vector<int32_t>& pr, int defer_rank, float draft_boost) {
                Options o;
                o.model = q4_bmtp_path.string();
                o.max_context = 64;
                o.prompt_batch = 32;
                o.graphs = false;
                o.kv_grow = false;
                o.freeze_experts = true;
                o.defer_rank = defer_rank;
                o.draft_cache_boost = draft_boost;
                auto eng = Engine::open(o);
                eng->eval(pr.data(), (int) pr.size(), true);
                std::vector<int32_t> out;
                int32_t next = most_likely(eng->logits(), eng->n_vocab());
                out.push_back(next);
                for (int i = 1; i < kWant; ++i) {
                    eng->eval(&next, 1, true);
                    next = most_likely(eng->logits(), eng->n_vocab());
                    out.push_back(next);
                }
                return out;
            };


            struct Case {
                const char* name;
                BatchMtpMode mode;
                int defer_rank;
                int max_seqs;
                float min_hit;
                SnapDtype snap_dt;
                float draft_boost;
                bool graphs;
                bool expect_draft;
                bool expect_defer;
            };
            const Case cases[] = {
                {"partial on+defer+fp16+boost eager", BatchMtpMode::kOn, 0, 2, 0.60f, SnapDtype::kFP16, 2.0f, false, true, true},
                {"partial on+defer+bf16 graphs", BatchMtpMode::kOn, 0, 2, 0.60f, SnapDtype::kBF16, 2.0f, true, true, true},
                {"partial auto defer=-1 skips", BatchMtpMode::kAuto, -1, 2, 0.05f, SnapDtype::kFP16, 1.0f, false, false, false},
                {"partial auto max_seqs=1 skips", BatchMtpMode::kAuto, 0, 1, 0.05f, SnapDtype::kFP16, 1.0f, false, false, true},
                {"partial auto max_seqs=2 drafts", BatchMtpMode::kAuto, 0, 2, 0.05f, SnapDtype::kBF16, 2.0f, true, true, true},
            };

            for (const Case& c : cases) {
                Options o;
                o.model = q4_bmtp_path.string();
                o.max_context = 64;
                o.prompt_batch = 32;
                o.graphs = c.graphs;
                o.kv_grow = false;
                o.freeze_experts = true;
                o.batch = 2;
                o.batch_mtp_mode = c.mode;
                o.batch_mtp = c.mode != BatchMtpMode::kOff;
                o.batch_mtp_max_seqs = c.max_seqs;
                o.batch_mtp_min_hit = c.min_hit;
                o.defer_rank = c.defer_rank;
                o.snap_dtype = c.snap_dt;
                o.draft_cache_boost = c.draft_boost;
                auto eng = Engine::open(o);
                expect(eng->steps_guesses(), (std::string("qwen4 ") + c.name + ": steps_guesses() active").c_str());

                std::vector<int32_t> got_a, got_b;
                eng->bind(0);
                eng->eval(prompt_a.data(), (int) prompt_a.size(), true);
                got_a.push_back(most_likely(eng->logits(), eng->n_vocab()));
                eng->copy_seq(0, 1);

                eng->bind(0);
                eng->reset();
                eng->eval(prompt_b.data(), (int) prompt_b.size(), true);
                got_b.push_back(most_likely(eng->logits(), eng->n_vocab()));
                eng->copy_seq(0, 2);

                bool saw_draft = false;
                bool saw_all_skip = true;
                const int64_t def0 = eng->stats().deferred_experts;
                while ((int) got_a.size() < kWant || (int) got_b.size() < kWant) {
                    const int seqs[2] = {1, 2};
                    const int32_t feed[2] = {got_a.back(), got_b.back()};
                    int32_t g[2] = {-1, -1};
                    eng->draft_many(seqs, feed, 2, g);
                    if (g[0] >= 0 || g[1] >= 0) {
                        saw_draft = true;
                        saw_all_skip = false;
                    }
                    if (c.graphs) eng->step_picks();
                    eng->step(seqs, feed, 2, g);
                    int kept[2] = {1, 1};
                    int row = 0;
                    for (int s = 0; s < 2; ++s) {
                        std::vector<int32_t>& got = (s == 0) ? got_a : got_b;
                        const int32_t p0 = eng->picked(row);
                        if ((int) got.size() < kWant) got.push_back(p0);
                        if (g[s] >= 0 && p0 == g[s] && (int) got.size() < kWant) {
                            const int32_t p1 = eng->picked(row + 1);
                            got.push_back(p1);
                            kept[s] = 2;
                        }
                        row += (g[s] >= 0) ? 2 : 1;
                    }
                    eng->keep_step(kept);
                }
                got_a.resize(kWant);
                got_b.resize(kWant);
                const int64_t def_delta = eng->stats().deferred_experts - def0;
                if (c.expect_draft) {
                    expect(saw_draft, (std::string("qwen4 ") + c.name + ": draft_many produced guesses").c_str());
                } else {
                    expect(saw_all_skip, (std::string("qwen4 ") + c.name + ": draft_many cleanly skipped").c_str());
                }
                if (c.expect_defer) {
                    expect(def_delta > 0, (std::string("qwen4 ") + c.name + ": deferred CPU misses in step()").c_str());
                }
                const auto pref_a = run_partial_solo(prompt_a, c.defer_rank, c.draft_boost);
                const auto pref_b = run_partial_solo(prompt_b, c.defer_rank, c.draft_boost);
                expect(got_a == pref_a && got_b == pref_b,
                       (std::string("qwen4 ") + c.name + ": matches solo partial-cache greedy tokens").c_str());
            }

            // Mutual exclusion between window() (win_ > 0) and step() with guesses (!step_seqs_.empty()).
            {
                Options o;
                o.model = q4_bmtp_path.string();
                o.max_context = 64;
                o.prompt_batch = 32;
                o.graphs = false;
                o.kv_grow = false;
                o.batch = 2;
                o.window = 2;
                o.batch_mtp = true;
                auto eng = Engine::open(o);
                eng->bind(0);
                eng->eval(prompt_a.data(), (int) prompt_a.size(), true);
                eng->copy_seq(0, 1);
                eng->bind(0);
                eng->reset();
                eng->eval(prompt_b.data(), (int) prompt_b.size(), true);
                eng->copy_seq(0, 2);

                const int seqs[2] = {1, 2};
                const int32_t feed[2] = {1, 2};
                const int32_t g[2] = {3, 4};
                eng->step(seqs, feed, 2, g);
                bool threw_win = false;
                try {
                    const int32_t w[2] = {1, 2};
                    eng->window(w, 2);
                } catch (const std::logic_error&) {
                    threw_win = true;
                }
                expect(threw_win, "qwen4 batch-mtp: window() throws while step() with guesses is unsettled");
                const int kept[2] = {1, 1};
                eng->keep_step(kept);

                eng->bind(1);
                const int32_t w[2] = {1, 2};
                eng->window(w, 2);
                bool threw_step = false;
                try {
                    eng->step(seqs, feed, 2, g);
                } catch (const std::logic_error&) {
                    threw_step = true;
                }
                expect(threw_step, "qwen4 batch-mtp: step() throws while window() is unsettled");
                eng->keep(1);
            }

            // #507/#573 regression: burst_window() + burst_keep() with --snap-dtype fp16 and bf16 must pack/unpack
            // according to snap_dtype_ instead of copying rec_n_ * sizeof(float) into a half-sized 16-bit buffer.
            {
                const int32_t b_prompt[3] = {1, 2, 3};
                const int32_t b_win[4] = {4, 5, 6, 7};
                const int32_t b_next = 8;
                auto run_burst = [&](SnapDtype dt) {
                    Options o;
                    o.model = q4_bmtp_path.string();
                    o.max_context = 64;
                    o.prompt_batch = 32;
                    o.window = 4;
                    o.graphs = false;
                    o.kv_grow = false;
                    o.draft = true;
                    o.batch = 0;
                    o.snap_dtype = dt;
                    auto eng = Engine::open(o);
                    eng->eval(b_prompt, 3, true);
                    eng->burst_window(b_win, 4, false, nullptr);
                    eng->burst_keep(2);
                    eng->eval(&b_next, 1, true);
                    std::vector<float> out(eng->logits(), eng->logits() + eng->n_vocab());
                    expect(cudaGetLastError() == cudaSuccess, "burst_window/burst_keep snap_dtype: no CUDA error");
                    return out;
                };
                const std::vector<float> ref_b = run_burst(SnapDtype::kF32);
                const std::vector<float> f16_b = run_burst(SnapDtype::kFP16);
                const std::vector<float> bf16_b = run_burst(SnapDtype::kBF16);
                float d_f16 = 0.f, d_bf16 = 0.f;
                for (size_t i = 0; i < ref_b.size(); ++i) {
                    d_f16 = std::max(d_f16, std::fabs(ref_b[i] - f16_b[i]));
                    d_bf16 = std::max(d_bf16, std::fabs(ref_b[i] - bf16_b[i]));
                }
                auto finite_nz = [](const std::vector<float>& v) {
                    bool nz = false;
                    for (float x : v) {
                        if (!std::isfinite(x)) return false;
                        if (x != 0.f) nz = true;
                    }
                    return nz;
                };
                expect(finite_nz(f16_b) && d_f16 < 1e-2f,
                       "#507/#573: burst_window/burst_keep --snap-dtype fp16 matches f32 without buffer overflow");
                expect(finite_nz(bf16_b) && d_bf16 < 5e-2f,
                       "#507/#573: burst_window/burst_keep --snap-dtype bf16 matches f32 without buffer overflow");
            }
        }
    }

    // 14. BasinKV multi-sequence (--basinkv --batch > 0): Qwen4, Qwen35 (incl. --batch-mtp), and Inkling 2
    //     parity against single-sequence execution across linear -> sparse steady state & 16-token block boundaries,
    //     with both CUDA Graphs ON and --no-graphs, plus Engine::copy_seq() cloning.
    if (basinkv_gpu_available()) {
        std::vector<int32_t> p_long(268), p_short(45);
        for (size_t i = 0; i < p_long.size(); ++i) p_long[i] = (int32_t) ((i * 7 + 3) % 60);
        for (size_t i = 0; i < p_short.size(); ++i) p_short[i] = (int32_t) ((i * 11 + 5) % 60);
        const int32_t dec_a[18] = {5, 9, 13, 17, 21, 25, 29, 33, 37, 41, 45, 49, 53, 57, 11, 15, 19, 23};
        const int32_t dec_b[18] = {6, 10, 14, 18, 22, 26, 30, 34, 38, 42, 46, 50, 54, 58, 12, 16, 20, 24};

        auto eval_chunks = [](Engine& eng, const std::vector<int32_t>& p, int chunk) {
            for (size_t at = 0; at < p.size(); at += (size_t) chunk) {
                const int m = (int) std::min<size_t>((size_t) chunk, p.size() - at);
                eng.eval(p.data() + at, m, at + (size_t) m == p.size());
            }
        };

        auto verify_arch_batch = [&](const std::string& label, const fs::path& model_file,
                                     const std::string& kv_quant, bool has_mtp_draft,
                                     bool check_batch_mtp, bool basinkv_qsa = false) {
            auto make_opts = [&](int batch, bool graphs, bool batch_mtp = false) {
                Options o;
                o.model = model_file.string();
                o.max_context = 512;
                o.prompt_batch = 64;
                o.threads = 2;
                o.kv_grow = false;
                o.freeze_experts = true;
                o.cpu_share = 0.0f;
                o.basinkv = true;
                o.basinkv_resident = 256;
                o.basinkv_cap = 4;
                o.basinkv_kv_quant = kv_quant;
                o.basinkv_qsa = basinkv_qsa;
                o.batch = batch;
                o.graphs = graphs;
                o.batch_mtp = batch_mtp;
                o.draft = has_mtp_draft;
                o.window = has_mtp_draft ? 2 : 1;
                return o;
            };

            std::vector<float> ref_long, ref_short;
            try {
                auto eng = Engine::open(make_opts(0, false));
                eng->reset();
                eval_chunks(*eng, p_long, 64);
                for (int32_t t : dec_a) eng->eval(&t, 1, true);
                ref_long.assign(eng->logits(), eng->logits() + eng->n_vocab());

                eng->reset();
                eval_chunks(*eng, p_short, 64);
                for (int32_t t : dec_b) eng->eval(&t, 1, true);
                ref_short.assign(eng->logits(), eng->logits() + eng->n_vocab());
            } catch (const std::exception& e) {
                std::fprintf(stderr, "  BasinKV single-seq ref (%s) failed: %s\n", label.c_str(), e.what());
            }
            expect(!ref_long.empty() && !ref_short.empty(),
                   (label + ": BasinKV single-sequence reference runs cleanly").c_str());
            if (ref_long.empty() || ref_short.empty()) return;

            for (bool graphs : {false, true}) {
                bool ok = false;
                try {
                    auto eng = Engine::open(make_opts(2, graphs));
                    if (eng->sequences() == 1) {
                        // Architecture dropped --batch on this backend (e.g. Inkling 2 on HIP): verify clean fallback
                        eval_chunks(*eng, p_long, 64);
                        for (int32_t t : dec_a) eng->eval(&t, 1, true);
                        double md = 0.0;
                        for (int v = 0; v < eng->n_vocab(); ++v)
                            md = std::max(md, std::fabs((double) eng->logits()[v] - (double) ref_long[(size_t) v]));
                        ok = std::isfinite(md) && md < 1e-3;
                    } else {
                        // Seq 1: long context (> 256 sparse steady state), cloned to Seq 0 via copy_seq(1, 0);
                        // Seq 2: short context (<= 256 linear hot slab). All 3 decode concurrently via step().
                        eng->bind(1);
                        eng->reset();
                        eval_chunks(*eng, p_long, 64);
                        eng->copy_seq(1, 0);

                        eng->bind(2);
                        eng->reset();
                        eval_chunks(*eng, p_short, 64);

                        for (int s = 0; s < 18; ++s) {
                            const int seqs[3] = {0, 1, 2};
                            const int32_t toks[3] = {dec_a[s], dec_a[s], dec_b[s]};
                            eng->step(seqs, toks, 3);
                        }
                        double md0 = 0.0, md1 = 0.0, md2 = 0.0;
                        const float* l0 = eng->logits_of(0);
                        const float* l1 = eng->logits_of(1);
                        const float* l2 = eng->logits_of(2);
                        for (int v = 0; v < eng->n_vocab(); ++v) {
                            md0 = std::max(md0, std::fabs((double) l0[v] - (double) ref_long[(size_t) v]));
                            md1 = std::max(md1, std::fabs((double) l1[v] - (double) ref_long[(size_t) v]));
                            md2 = std::max(md2, std::fabs((double) l2[v] - (double) ref_short[(size_t) v]));
                        }
                        ok = eng->sequences() == 3 && std::isfinite(md0) && std::isfinite(md1) && std::isfinite(md2) &&
                             md0 < 1e-3 && md1 < 1e-3 && md2 < 1e-3 && cudaGetLastError() == cudaSuccess;
                        // When an embedded MTP draft block is present, non-MTP step() skips il == n_layer_;
                        // verify copying a step()-decoded sequence back to seq 0 and running save_rows(),
                        // multi-turn eval()/read(), and draft() zero-pads the MTP BasinKV layer seamlessly.
                        if (ok && has_mtp_draft) {
                            eng->bind(0);
                            eng->copy_seq(1, 0);
                            const int64_t pos_after_step = eng->pos();
                            if (eng->row_bytes() > 0 && pos_after_step > 0) {
                                std::vector<uint8_t> parked((size_t) pos_after_step * eng->row_bytes());
                                eng->save_rows(0, pos_after_step, parked.data());
                            }
                            const int32_t turn2[6] = {3, 5, 7, 11, 13, 17};
                            eng->eval(turn2, 6, true);
                            for (int v = 0; v < eng->n_vocab(); ++v) {
                                if (!std::isfinite(eng->logits()[v])) {
                                    ok = false;
                                    break;
                                }
                            }
                            if (eng->drafts()) {
                                float gprob = 0.f;
                                const int32_t gtok = eng->draft(19, 0, &gprob);
                                ok = ok && gtok >= 0 && gtok < eng->n_vocab() && std::isfinite(gprob);
                            }
                            ok = ok && cudaGetLastError() == cudaSuccess;
                        }
                        if (!ok)
                            std::fprintf(stderr, "  BasinKV batch (%s, graphs=%d) diffs: md0=%g md1=%g md2=%g\n",
                                         label.c_str(), (int) graphs, md0, md1, md2);
                    }
                } catch (const std::exception& e) {
                    std::fprintf(stderr, "  BasinKV batch (%s, graphs=%d) failed: %s\n",
                                 label.c_str(), (int) graphs, e.what());
                }
                expect(ok, (label + (graphs ? ": --basinkv --batch 2 + copy_seq (CUDA graphs) matches single-seq"
                                            : ": --basinkv --batch 2 + copy_seq (--no-graphs) matches single-seq"))
                               .c_str());
            }

            if (check_batch_mtp) {
                bool mtp_ok = false;
                try {
                    auto eng = Engine::open(make_opts(2, true, /*batch_mtp=*/true));
                    if (eng->steps_guesses() && eng->sequences() == 3) {
                        eng->bind(1);
                        eng->reset();
                        eval_chunks(*eng, p_long, 64);
                        eng->bind(2);
                        eng->reset();
                        eval_chunks(*eng, p_short, 64);

                        int idx1 = 0, idx2 = 0;
                        while (idx1 < 18 || idx2 < 18) {
                            if (idx1 < 18 && idx2 < 18) {
                                const int seqs[2] = {1, 2};
                                const int32_t feed[2] = {dec_a[idx1], dec_b[idx2]};
                                int32_t guesses[2] = {-1, -1};
                                eng->draft_many(seqs, feed, 2, guesses);
                                // Exercise both accepted (2 tokens when room >= 2 & even step) and rejected (1 token)
                                const bool acc1 = (idx1 + 1 < 18) && ((idx1 % 2) == 0);
                                const bool acc2 = (idx2 + 1 < 18) && ((idx2 % 3) == 0);
                                guesses[0] = (idx1 + 1 < 18) ? (acc1 ? dec_a[idx1 + 1] : ((dec_a[idx1 + 1] + 1) % 60)) : -1;
                                guesses[1] = (idx2 + 1 < 18) ? (acc2 ? dec_b[idx2 + 1] : ((dec_b[idx2 + 1] + 1) % 60)) : -1;
                                eng->step(seqs, feed, 2, guesses);
                                const int kept[2] = {acc1 ? 2 : 1, acc2 ? 2 : 1};
                                eng->keep_step(kept);
                                idx1 += kept[0];
                                idx2 += kept[1];
                            } else if (idx1 < 18) {
                                const int seqs[1] = {1};
                                const int32_t feed[1] = {dec_a[idx1++]};
                                eng->step(seqs, feed, 1);
                            } else {
                                const int seqs[1] = {2};
                                const int32_t feed[1] = {dec_b[idx2++]};
                                eng->step(seqs, feed, 1);
                            }
                        }
                        // Compare final next-token step against single-seq speculative window() + keep() following
                        // the exact same accept/reject schedule (and verify short-context <= resident is also
                        // exact against 1-token-at-a-time single-seq reference).
                        const int32_t fin_tok = 7;
                        auto run_single_spec = [&](const std::vector<int32_t>& prompt,
                                                   const int32_t* dec,
                                                   int mod_accept) {
                            auto ref_e = Engine::open(make_opts(0, false));
                            ref_e->reset();
                            eval_chunks(*ref_e, prompt, 64);
                            int idx = 0;
                            while (idx < 18) {
                                const bool has_g = (idx + 1 < 18);
                                const bool acc = has_g && ((idx % mod_accept) == 0);
                                if (has_g) {
                                    float dummy_p = 0.0f;
                                    (void) ref_e->draft(dec[idx], 0, &dummy_p);
                                    const int32_t w[2] = {
                                        dec[idx],
                                        acc ? dec[idx + 1] : ((dec[idx + 1] + 1) % 60),
                                    };
                                    ref_e->window(w, 2);
                                    const int k = acc ? 2 : 1;
                                    ref_e->keep(k);
                                    idx += k;
                                } else {
                                    ref_e->eval(&dec[idx], 1, true);
                                    ++idx;
                                }
                            }
                            ref_e->eval(&fin_tok, 1, true);
                            return std::vector<float>(ref_e->logits(), ref_e->logits() + ref_e->n_vocab());
                        };
                        std::vector<float> rl2 = run_single_spec(p_long, dec_a, 2);
                        std::vector<float> rs2 = run_single_spec(p_short, dec_b, 3);

                        // Also check short-context against non-speculative 1-token-at-a-time eval
                        auto ref_1tok = Engine::open(make_opts(0, false));
                        ref_1tok->reset();
                        eval_chunks(*ref_1tok, p_short, 64);
                        for (int32_t t : dec_b) ref_1tok->eval(&t, 1, true);
                        ref_1tok->eval(&fin_tok, 1, true);
                        std::vector<float> rs_1tok(ref_1tok->logits(), ref_1tok->logits() + ref_1tok->n_vocab());

                        const int seqs[2] = {1, 2};
                        const int32_t feed[2] = {fin_tok, fin_tok};
                        eng->step(seqs, feed, 2);
                        double md1 = 0.0, md2 = 0.0, md2_1tok = 0.0;
                        for (int v = 0; v < eng->n_vocab(); ++v) {
                            md1 = std::max(md1, std::fabs((double) eng->logits_of(0)[v] - (double) rl2[(size_t) v]));
                            md2 = std::max(md2, std::fabs((double) eng->logits_of(1)[v] - (double) rs2[(size_t) v]));
                            md2_1tok = std::max(md2_1tok, std::fabs((double) eng->logits_of(1)[v] - (double) rs_1tok[(size_t) v]));
                        }
                        mtp_ok = std::isfinite(md1) && std::isfinite(md2) && std::isfinite(md2_1tok) &&
                                 md1 < 1e-3 && md2 < 1e-3 && md2_1tok < 1e-3 &&
                                 cudaGetLastError() == cudaSuccess;
                        if (!mtp_ok)
                            std::fprintf(stderr, "  BasinKV --batch-mtp (%s) diffs: md1=%g md2=%g md2_1tok=%g\n",
                                         label.c_str(), md1, md2, md2_1tok);
                    }
                } catch (const std::exception& e) {
                    std::fprintf(stderr, "  BasinKV --batch-mtp (%s) failed: %s\n", label.c_str(), e.what());
                }
                expect(mtp_ok, (label + ": --basinkv --batch 2 --batch-mtp accept+reject matches single-seq").c_str());
            }
        };

        const fs::path q4_bkv_path = tmp.path / "qwen4_bkv_batch.gguf";
        write_synthetic_qwen4_draft(q4_bkv_path);
        verify_arch_batch("Qwen4", q4_bkv_path, "wht_int4", true, true);
#if !defined(STRATA_GPU_METAL)
        verify_arch_batch("Qwen4-QSA", tmp.path / "qwen4_basinkv_qsa.gguf", "wht_int4", true, false, true);
#endif

        const fs::path q35_bkv_path = tmp.path / "qwen35_bkv_batch.gguf";
        write_synthetic_qwen35_draft(q35_bkv_path);
        verify_arch_batch("Qwen35", q35_bkv_path, "int8", true, true);

        const fs::path q4_s128_path = tmp.path / "qwen4_s128.gguf";
        write_synthetic_qwen4_s128(q4_s128_path);

        verify_arch_batch("Inkling2", inkling_path, "wht_int4", false, false);

#if !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_SYCL)
        // 14b. Paged shared BasinKV cold-block pool (--basinkv-paged) + CoW prefix capture/mount
        //      + concurrent diverging step() on KV-sensitive Qwen4-s128 (Quest/FP16 & Sphere/Q8Hot), Qwen4-QSA,
        //      and Qwen35, plus tight-capacity --batch-mtp pressure, basinkv_prepare_import() atomicity, and
        //      Inkling2 fail-fast.
        {
            auto verify_paged_cow = [&](const std::string& label, const fs::path& model_file,
                                        const std::string& kv_quant, bool basinkv_qsa,
                                        const std::string& index_mode = "quest",
                                        const std::string& hot_quant = "fp16") {
                auto make_opts = [&](int batch, bool graphs, int64_t pool_mib) {
                    Options o;
                    o.model = model_file.string();
                    o.max_context = 512;
                    o.prompt_batch = 64;
                    o.threads = 2;
                    o.kv_grow = false;
                    o.freeze_experts = true;
                    o.cpu_share = 0.0f;
                    o.basinkv = true;
                    o.basinkv_resident = 256;
                    o.basinkv_cap = 4;
                    o.basinkv_index = index_mode;
                    o.basinkv_kv_quant = kv_quant;
                    o.basinkv_hot_quant = hot_quant;
                    o.basinkv_qsa = basinkv_qsa;
                    o.basinkv_pool_mib = pool_mib;
                    o.batch = batch;
                    o.graphs = graphs;
                    o.draft = false;
                    o.window = 1;
                    return o;
                };
                bool cow_ok = false;
                try {
                    auto argmax_finite = [](const float* p, int n) -> int {
                        int best = 0;
                        if (n <= 0 || !std::isfinite(p[0])) return -1;
                        for (int i = 1; i < n; ++i) {
                            if (!std::isfinite(p[i])) return -1;
                            if (p[i] > p[best]) best = i;
                        }
                        return best;
                    };

                    // Static single-seq references for diverging continuations A and B from shared prefix p_long.
                    std::vector<float> ref_a, ref_b;
                    std::vector<int> ref_tok_a, ref_tok_b;
                    double ref_sep = 0.0;
                    {
                        auto ref = Engine::open(make_opts(0, false, 0));
                        const int V = ref->n_vocab();
                        ref->reset();
                        eval_chunks(*ref, p_long, 64);
                        for (int32_t t : dec_a) {
                            ref->eval(&t, 1, true);
                            ref_tok_a.push_back(argmax_finite(ref->logits(), V));
                        }
                        ref_a.assign(ref->logits(), ref->logits() + V);

                        ref->reset();
                        eval_chunks(*ref, p_long, 64);
                        for (int32_t t : dec_b) {
                            ref->eval(&t, 1, true);
                            ref_tok_b.push_back(argmax_finite(ref->logits(), V));
                        }
                        ref_b.assign(ref->logits(), ref->logits() + V);
                        for (int v = 0; v < V; ++v)
                            ref_sep = std::max(ref_sep, std::fabs((double) ref_a[(size_t) v] - (double) ref_b[(size_t) v]));
                    }

                    // Paged pool with --batch 2: prefill p_long on seq 1, capture CoW prefix, mount on seq 2,
                    // diverge both concurrently with step() (with graphs ON when not QSA), verify token & logit parity.
                    const bool use_graphs = !basinkv_qsa;
                    auto eng = Engine::open(make_opts(2, use_graphs, -1));
                    const bool supports = eng->supports_cow_prefix() && eng->basinkv_paged() && eng->sequences() == 3;
                    if (supports && ref_sep > 1e-2) {
                        eng->bind(1);
                        eng->reset();
                        eval_chunks(*eng, p_long, 64);
                        std::vector<uint8_t> state_buf(eng->state_bytes());
                        if (!state_buf.empty()) eng->save_state(state_buf.data());
                        const int64_t prefix_len = eng->pos();
                        const uint64_t cow_id = eng->capture_cow_prefix(prefix_len);

                        bool mounted = false;
                        if (cow_id != 0 && eng->has_cow_prefix(cow_id) && eng->cow_prefix_bytes(cow_id) > 0) {
                            eng->bind(2);
                            eng->reset();
                            mounted = eng->mount_cow_prefix(cow_id, prefix_len);
                            if (mounted) eng->load_state(state_buf.data(), prefix_len);
                        }
                        if (mounted) {
                            const int V = eng->n_vocab();
                            bool all_toks_match = true;
                            for (int s = 0; s < 18; ++s) {
                                const int seqs[2] = {1, 2};
                                const int32_t toks[2] = {dec_a[s], dec_b[s]};
                                eng->step(seqs, toks, 2);
                                // logits_of(i) is indexed by the i-th entry in `seqs`, not by seq id.
                                const int t0 = argmax_finite(eng->logits_of(0), V);
                                const int t1 = argmax_finite(eng->logits_of(1), V);
                                if (t0 < 0 || t1 < 0 || t0 != ref_tok_a[(size_t) s] || t1 != ref_tok_b[(size_t) s])
                                    all_toks_match = false;
                            }
                            bool all_finite = true;
                            double md1 = 0.0, md2 = 0.0;
                            const float* l0 = eng->logits_of(0);
                            const float* l1 = eng->logits_of(1);
                            for (int v = 0; v < V; ++v) {
                                if (!std::isfinite(l0[v]) || !std::isfinite(ref_a[(size_t) v]) ||
                                    !std::isfinite(l1[v]) || !std::isfinite(ref_b[(size_t) v])) {
                                    all_finite = false;
                                    break;
                                }
                                md1 = std::max(md1, std::fabs((double) l0[v] - (double) ref_a[(size_t) v]));
                                md2 = std::max(md2, std::fabs((double) l1[v] - (double) ref_b[(size_t) v]));
                            }
                            eng->release_cow_prefix(cow_id);
                            cow_ok = !eng->has_cow_prefix(cow_id) && all_toks_match && all_finite &&
                                     md1 < 1e-3 && md2 < 1e-3 && cudaGetLastError() == cudaSuccess;
                            if (!cow_ok)
                                std::fprintf(stderr,
                                             "  paged CoW (%s) diff: sep=%g toks=%d finite=%d md1=%g md2=%g\n",
                                             label.c_str(), ref_sep, (int) all_toks_match, (int) all_finite, md1, md2);
                        }
                    } else if (supports) {
                        std::fprintf(stderr, "  paged CoW (%s): reference sequences not KV-distinguishable (sep=%g)\n",
                                     label.c_str(), ref_sep);
                    }
                } catch (const std::exception& e) {
                    std::fprintf(stderr, "  paged CoW (%s) failed: %s\n", label.c_str(), e.what());
                }
                expect(cow_ok, (label + ": --basinkv-paged CoW prefix capture/mount + concurrent step parity")
                                   .c_str());
            };

            // M5: Use KV-sensitive seeded Q8_0 models (q4_s128_path, q4_qsa_path, q35_bkv_path) and require
            // divergent reference sequences to produce distinguishable logits (ref_sep > 1e-2).
            verify_paged_cow("Qwen4", q4_s128_path, "wht_int4", false);
            verify_paged_cow("Qwen4-Sphere-Q8Hot", q4_s128_path, "wht_int4", false, "sphere", "q8_0");
#if !defined(STRATA_GPU_METAL)
            verify_paged_cow("Qwen4-QSA", tmp.path / "qwen4_basinkv_qsa.gguf", "wht_int4", true);
#endif
            verify_paged_cow("Qwen35", q35_bkv_path, "int8", false);

            // H1/H3: Direct two-layer basinkv_prepare_import() + import_rows_packed() atomicity regression
            // (runs on both CUDA and Metal): pending unflushed decode tail, shared overwrite rejection, and
            // full-capacity exclusive overwrite at zero free blocks.
            {
                bool prep_import_ok = false;
                float *d_k = nullptr, *d_v = nullptr;
                try {
                    BasinKvConfig cfg;
                    cfg.n_layers = 2;
                    cfg.n_head_q = 4;
                    cfg.n_head_kv = 2;
                    cfg.head_dim = 64;
                    cfg.rope_dim = 64;
                    cfg.block_size = 16;
                    cfg.sink_blocks = 2;
                    cfg.sparse_blocks = 10;
                    cfg.local_blocks = 4;
                    cfg.max_seq_len = 256;
                    cfg.transfer_cap = 4;
                    cfg.index_mode = BasinIndexMode::kQuestInt8;
                    cfg.host_quant = BasinHostQuant::kInt8;
                    cfg.hot_quant = BasinHotQuant::kF16;

                    const int32_t kv = cfg.n_head_kv * cfg.head_dim;
                    std::vector<float> hk(static_cast<size_t>(256) * kv), hv(hk.size());
                    std::mt19937 rng(1644);
                    std::normal_distribution<float> nd(0.0f, 0.7f);
                    for (float& x : hk) x = nd(rng);
                    for (float& x : hv) x = nd(rng);
                    if (cudaMalloc(&d_k, hk.size() * sizeof(float)) != cudaSuccess ||
                        cudaMalloc(&d_v, hv.size() * sizeof(float)) != cudaSuccess ||
                        cudaMemcpy(d_k, hk.data(), hk.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
                        cudaMemcpy(d_v, hv.data(), hv.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
                        throw std::runtime_error("cudaMalloc/Memcpy failed in basinkv_prepare_import test");
                    }
                    auto k_at = [&](int32_t t) { return d_k + static_cast<size_t>(t) * kv; };
                    auto v_at = [&](int32_t t) { return d_v + static_cast<size_t>(t) * kv; };

                    // (a) H1 pending unflushed decode tail: Layer 0 = 17 rows (blk 0 sealed), Layer 1 = 16 rows
                    //     via eager decode (blk 0 unflushed). Restore [16, 17) needs 3 blocks -> rejects at 2
                    //     free blocks without mutating Layer 0; succeeds bit-exact at 3 free blocks.
                    auto st_h1 = BasinKvBlockStore::create(cfg, 3, 0, 32);
                    BasinKvPool p_h1, fill_h1, ref_h1;
                    p_h1.init(cfg, st_h1); p_h1.set_seq_tag(0);
                    fill_h1.init(cfg, st_h1); fill_h1.set_seq_tag(1);
                    ref_h1.init(cfg);
                    ref_h1.append_prefill_chunk_f32(0, k_at(0), v_at(0), 0, 17, nullptr);
                    for (int32_t t = 0; t < 17; ++t) ref_h1.append_decode_token_f32(1, k_at(t), v_at(t), t, nullptr);
                    const size_t pb = ref_h1.packed_row_bytes();
                    std::vector<uint8_t> r16_l0(pb), r16_l1(pb), ref_l0(17 * pb), ref_l1(17 * pb);
                    ref_h1.export_rows_packed(0, 16, 1, r16_l0.data(), nullptr);
                    ref_h1.export_rows_packed(1, 16, 1, r16_l1.data(), nullptr);
                    ref_h1.export_rows_packed(0, 0, 17, ref_l0.data(), nullptr);
                    ref_h1.export_rows_packed(1, 0, 17, ref_l1.data(), nullptr);

                    p_h1.append_prefill_chunk_f32(0, k_at(0), v_at(0), 0, 17, nullptr);
                    for (int32_t t = 0; t < 16; ++t) p_h1.append_decode_token_f32(1, k_at(t), v_at(t), t, nullptr);
                    fill_h1.append_prefill_chunk_f32(0, k_at(0), v_at(0), 0, 240, nullptr);   // 15 blocks
                    fill_h1.append_prefill_chunk_f32(1, k_at(0), v_at(0), 0, 224, nullptr);   // 14 blocks -> 2 free
                    bool h1_threw = false;
                    try {
                        basinkv_prepare_import(st_h1.get(), &p_h1, 16, 1, -1, nullptr);
                    } catch (const KvFull&) {
                        h1_threw = true;
                    }
                    const bool h1_intact = h1_threw && p_h1.seq_len(0) == 17 && p_h1.seq_len(1) == 16 &&
                                           st_h1->free_blocks() == 2;
                    fill_h1.truncate_layer(1, 208, nullptr);   // 2 -> 3 free blocks
                    basinkv_prepare_import(st_h1.get(), &p_h1, 16, 1, -1, nullptr);
                    p_h1.import_rows_packed(0, r16_l0.data(), 16, 1, nullptr);
                    p_h1.import_rows_packed(1, r16_l1.data(), 16, 1, nullptr);
                    std::vector<uint8_t> got_l0(17 * pb), got_l1(17 * pb);
                    p_h1.export_rows_packed(0, 0, 17, got_l0.data(), nullptr);
                    p_h1.export_rows_packed(1, 0, 17, got_l1.data(), nullptr);
                    const bool h1_ok = h1_intact && st_h1->free_blocks() == 0 && got_l0 == ref_l0 &&
                                       got_l1 == ref_l1 && st_h1->verify().consistent;

                    // (b) H3 shared overwrite: 2 layers x 48 shared rows, replace [0, 32) needs 4 fresh blocks;
                    //     with 2 free blocks basinkv_prepare_import() MUST throw KvFull before mutating Layer 0.
                    auto st_sh = BasinKvBlockStore::create(cfg, 2, 0, 8);
                    BasinKvPool pa, pb_p;
                    pa.init(cfg, st_sh); pa.set_seq_tag(0);
                    pb_p.init(cfg, st_sh); pb_p.set_seq_tag(1);
                    pa.append_prefill_chunk_f32(0, k_at(0), v_at(0), 0, 48, nullptr);
                    pa.append_prefill_chunk_f32(1, k_at(0), v_at(0), 0, 48, nullptr);
                    pb_p.copy_from(pa, nullptr);
                    bool sh_threw = false;
                    try {
                        basinkv_prepare_import(st_sh.get(), &pa, 0, 32, -1, nullptr);
                    } catch (const KvFull&) {
                        sh_threw = true;
                    }
                    const bool h3_sh_ok = sh_threw && pa.seq_len(0) == 48 && pa.seq_len(1) == 48 &&
                                          st_sh->free_blocks() == 2 && st_sh->verify().consistent;

                    // (c) H3 full-capacity exclusive overwrite: 2 layers x 48 exclusive rows in 6-block pool
                    //     (0 free blocks) replacing [0, 32) MUST succeed because truncation frees 6 >= 4 blocks.
                    auto st_ex = BasinKvBlockStore::create(cfg, 1, 0, 6);
                    BasinKvPool px, ref_new;
                    px.init(cfg, st_ex); px.set_seq_tag(0);
                    ref_new.init(cfg);
                    px.append_prefill_chunk_f32(0, k_at(0), v_at(0), 0, 48, nullptr);
                    px.append_prefill_chunk_f32(1, k_at(0), v_at(0), 0, 48, nullptr);
                    ref_new.append_prefill_chunk_f32(0, k_at(64), v_at(64), 0, 32, nullptr);
                    ref_new.append_prefill_chunk_f32(1, k_at(96), v_at(96), 0, 32, nullptr);
                    std::vector<uint8_t> new_l0(32 * pb), new_l1(32 * pb), px_l0(32 * pb), px_l1(32 * pb);
                    ref_new.export_rows_packed(0, 0, 32, new_l0.data(), nullptr);
                    ref_new.export_rows_packed(1, 0, 32, new_l1.data(), nullptr);
                    const bool ex_full = (st_ex->free_blocks() == 0);
                    basinkv_prepare_import(st_ex.get(), &px, 0, 32, -1, nullptr);
                    px.import_rows_packed(0, new_l0.data(), 0, 32, nullptr);
                    px.import_rows_packed(1, new_l1.data(), 0, 32, nullptr);
                    px.export_rows_packed(0, 0, 32, px_l0.data(), nullptr);
                    px.export_rows_packed(1, 0, 32, px_l1.data(), nullptr);
                    const bool h3_ex_ok = ex_full && px.seq_len(0) == 32 && px.seq_len(1) == 32 &&
                                          px_l0 == new_l0 && px_l1 == new_l1 && st_ex->free_blocks() == 2 &&
                                          st_ex->verify().consistent;

                    // (d) H3 cumulative pending-tail peak ordering: Layer 0 has 32 rows (blk 1 pending),
                    //     Layer 1 has 48 rows (blk 2 pending), 4-block pool (1+2=3 used -> 1 free block).
                    //     Restoring [24, 25) must order releasing truncation before retaining pending truncation
                    //     so it succeeds at 1 free block on both CUDA and Metal.
                    auto st_pk = BasinKvBlockStore::create(cfg, 1, 0, 4);
                    BasinKvPool pk;
                    pk.init(cfg, st_pk); pk.set_seq_tag(0);
                    pk.append_prefill_chunk_f32(0, k_at(0), v_at(0), 0, 16, nullptr);
                    for (int32_t t = 16; t < 32; ++t) pk.append_decode_token_f32(0, k_at(t), v_at(t), t, nullptr);
                    pk.append_prefill_chunk_f32(1, k_at(0), v_at(0), 0, 32, nullptr);
                    for (int32_t t = 32; t < 48; ++t) pk.append_decode_token_f32(1, k_at(t), v_at(t), t, nullptr);
                    const bool pk_setup = (st_pk->free_blocks() == 1);
                    basinkv_prepare_import(st_pk.get(), &pk, 24, 1, -1, nullptr);
                    pk.import_rows_packed(0, r16_l0.data(), 24, 1, nullptr);
                    pk.import_rows_packed(1, r16_l1.data(), 24, 1, nullptr);
                    const bool h3_pk_ok = pk_setup && pk.seq_len(0) == 25 && pk.seq_len(1) == 25 &&
                                          st_pk->free_blocks() == 0 && st_pk->verify().consistent;

                    prep_import_ok = h1_ok && h3_sh_ok && h3_ex_ok && h3_pk_ok;
                    if (!prep_import_ok)
                        std::fprintf(stderr, "  basinkv_prepare_import: h1=%d h3_sh=%d h3_ex=%d h3_pk=%d\n",
                                     (int) h1_ok, (int) h3_sh_ok, (int) h3_ex_ok, (int) h3_pk_ok);
                } catch (const std::exception& e) {
                    std::fprintf(stderr, "  basinkv_prepare_import failed: %s\n", e.what());
                }
                if (d_v) cudaFree(d_v);
                if (d_k) cudaFree(d_k);
                expect(prep_import_ok,
                       "basinkv_prepare_import() pending-tail & shared/exclusive overwrite atomicity");
            }

            // M4: Multi-sequence --batch-mtp + --basinkv-paged under genuine aggregate capacity pressure.
            // On q35_bkv_path (L=2 BasinKV layers, H_kv=2, D=64, B=16, int8 => 4,352 B/block),
            // max_context=4096 with batch=2 has 1,536 static blocks (6.375 MiB), while pool_mib=1 gives
            // exactly 240 physical blocks.
            //   - Insufficient capacity (free=2 < aggregate 4): draft_many() throws KvFull before mutating
            //     either sequence (individually each sequence only needs 2 <= 2!).
            //   - Exact capacity (free=4 == aggregate 4): draft_many() returns valid guesses >= 0,
            //     step(..., guesses) + keep_step({2, 2}) consumes all 240/240 blocks with zero OOM, and
            //     every speculative output row (logits_of(0..3)) matches single-seq window() reference.
            {
                bool bmtp_paged_ok = false;
                try {
                    auto make_bmtp_opts = [&](int batch, bool batch_mtp, bool graphs, int64_t pool_mib) {
                        Options o;
                        o.model = q35_bkv_path.string();
                        o.max_context = 4096;
                        o.prompt_batch = 64;
                        o.threads = 2;
                        o.kv_grow = false;
                        o.freeze_experts = true;
                        o.cpu_share = 0.0f;
                        o.basinkv = true;
                        o.basinkv_resident = 256;
                        o.basinkv_cap = 4;
                        o.basinkv_kv_quant = "int8";
                        o.basinkv_pool_mib = pool_mib;
                        o.batch = batch;
                        o.batch_mtp = batch_mtp;
                        o.graphs = graphs;
                        o.draft = true;
                        o.window = 2;
                        return o;
                    };

                    std::vector<int32_t> p31_a(31), p31_b(31), fill_1872(1872), fill_1856(1856);
                    for (size_t i = 0; i < 31; ++i) {
                        p31_a[i] = (int32_t) ((i * 5 + 1) % 60);
                        p31_b[i] = (int32_t) ((i * 9 + 7) % 60);
                    }
                    for (size_t i = 0; i < fill_1872.size(); ++i) fill_1872[i] = (int32_t) ((i * 13 + 3) % 60);
                    for (size_t i = 0; i < fill_1856.size(); ++i) fill_1856[i] = fill_1872[i];

                    auto eng = Engine::open(make_bmtp_opts(2, true, true, 1));
                    const int V = eng->n_vocab();
                    if (eng->basinkv_paged() && eng->steps_guesses() && eng->sequences() == 3) {
                        // Fill 2 + 2 + 234 = 238 / 240 physical blocks -> exactly 2 free blocks.
                        eng->bind(1); eng->reset(); eval_chunks(*eng, p31_a, 64);
                        eng->bind(2); eng->reset(); eval_chunks(*eng, p31_b, 64);
                        eng->bind(0); eng->reset(); eval_chunks(*eng, fill_1872, 64);

                        const int seqs[2] = {1, 2};
                        const int32_t feed0[2] = {dec_a[0], dec_b[0]};
                        int32_t guesses[2] = {-1, -1};
                        bool rejected_kv_full = false;
                        try {
                            eng->draft_many(seqs, feed0, 2, guesses);
                        } catch (const KvFull&) {
                            rejected_kv_full = true;
                        }
                        eng->bind(1); const int64_t pos1_after_fail = eng->pos();
                        eng->bind(2); const int64_t pos2_after_fail = eng->pos();
                        const bool reject_clean = rejected_kv_full && guesses[0] == -1 && guesses[1] == -1 &&
                                                  pos1_after_fail == 31 && pos2_after_fail == 31 &&
                                                  eng->take_lost_all().empty();

                        // Free 2 blocks on seq 0 (234 -> 232 blocks) => exactly 4 free blocks (exact aggregate need).
                        eng->bind(0); eng->reset(); eval_chunks(*eng, fill_1856, 64);
                        eng->draft_many(seqs, feed0, 2, guesses);
                        const bool drafted_both =
                            guesses[0] >= 0 && guesses[0] < V && guesses[1] >= 0 && guesses[1] < V;

                        bool exact_ok = false;
                        if (reject_clean && drafted_both) {
                            eng->step(seqs, feed0, 2, guesses);
                            const int n_rows = 2 + (guesses[0] >= 0 ? 1 : 0) + (guesses[1] >= 0 ? 1 : 0);
                            const int s2_row = 1 + (guesses[0] >= 0 ? 1 : 0);
                            bool all_finite = (n_rows == 4);
                            for (int r = 0; r < n_rows && all_finite; ++r)
                                for (int v = 0; v < V; ++v)
                                    if (!std::isfinite(eng->logits_of(r)[v])) { all_finite = false; break; }

                            // Capture all 4 speculative output rows before keep_step().
                            std::vector<float> got_r0(eng->logits_of(0), eng->logits_of(0) + V);
                            std::vector<float> got_r1(eng->logits_of(1), eng->logits_of(1) + V);
                            std::vector<float> got_r2(eng->logits_of(s2_row), eng->logits_of(s2_row) + V);
                            std::vector<float> got_r3(eng->logits_of(s2_row + 1), eng->logits_of(s2_row + 1) + V);

                            const int kept_exact[2] = {2, 2};
                            eng->keep_step(kept_exact);
                            eng->bind(1); const int64_t p1_now = eng->pos();
                            eng->bind(2); const int64_t p2_now = eng->pos();

                            // Compare all 4 speculative rows against single-seq non-paged window() reference.
                            auto ref = Engine::open(make_bmtp_opts(0, false, false, 0));
                            auto run_win = [&](const std::vector<int32_t>& prompt, int32_t t0, int32_t t1,
                                               std::vector<float>& o0, std::vector<float>& o1) {
                                ref->reset();
                                eval_chunks(*ref, prompt, 64);
                                const int32_t w[2] = {t0, t1};
                                ref->window(w, 2);
                                o0.assign(ref->logits_of(0), ref->logits_of(0) + V);
                                o1.assign(ref->logits_of(1), ref->logits_of(1) + V);
                                ref->keep(2);
                            };
                            std::vector<float> ref_r0, ref_r1, ref_r2, ref_r3;
                            run_win(p31_a, feed0[0], guesses[0], ref_r0, ref_r1);
                            run_win(p31_b, feed0[1], guesses[1], ref_r2, ref_r3);
                            double md = 0.0, sep12 = 0.0;
                            for (int v = 0; v < V; ++v) {
                                md = std::max(md, std::fabs((double) got_r0[(size_t) v] - (double) ref_r0[(size_t) v]));
                                md = std::max(md, std::fabs((double) got_r1[(size_t) v] - (double) ref_r1[(size_t) v]));
                                md = std::max(md, std::fabs((double) got_r2[(size_t) v] - (double) ref_r2[(size_t) v]));
                                md = std::max(md, std::fabs((double) got_r3[(size_t) v] - (double) ref_r3[(size_t) v]));
                                sep12 = std::max(sep12, std::fabs((double) got_r0[(size_t) v] - (double) got_r2[(size_t) v]));
                            }
                            exact_ok = all_finite && p1_now == 33 && p2_now == 33 && md < 1e-3 && sep12 > 1e-2 &&
                                       eng->take_lost_all().empty();
                            if (!exact_ok)
                                std::fprintf(stderr,
                                             "  paged --batch-mtp exact step: fin=%d p1=%lld p2=%lld md=%g sep=%g\n",
                                             (int) all_finite, (long long) p1_now, (long long) p2_now, md, sep12);
                        }

                        // Reclaim filler seq 0 and exercise mixed accept/reject cycles checking all speculative rows.
                        bool mix_ok = exact_ok;
                        if (mix_ok) {
                            eng->bind(0); eng->reset();
                            for (int step_i = 0; step_i < 4 && mix_ok; ++step_i) {
                                const int32_t feed[2] = {dec_a[(step_i + 2) % 18], dec_b[(step_i + 2) % 18]};
                                int32_t g[2] = {-1, -1};
                                eng->draft_many(seqs, feed, 2, g);
                                if (g[0] < 0 || g[0] >= V || g[1] < 0 || g[1] >= V) { mix_ok = false; break; }
                                eng->step(seqs, feed, 2, g);
                                const int n_rows = 2 + (g[0] >= 0 ? 1 : 0) + (g[1] >= 0 ? 1 : 0);
                                for (int r = 0; r < n_rows && mix_ok; ++r)
                                    for (int v = 0; v < V; ++v)
                                        if (!std::isfinite(eng->logits_of(r)[v])) { mix_ok = false; break; }
                                const int kept[2] = {(step_i % 2 == 0) ? 2 : 1, (step_i % 2 == 0) ? 1 : 2};
                                eng->keep_step(kept);
                            }
                        }
                        // H4: Co-read aggregate reservation in Engine::read(): with 16 free blocks, each 96-token
                        // prompt individually needs 12 <= 16 blocks (6 full blocks x 2 layers), while together they
                        // need 24 > 16 and MUST throw KvFull before modifying either sequence; at 24 free blocks
                        // the exact-capacity co-read succeeds on both sequences.
                        bool coread_ok = false;
                        if (mix_ok && eng->co_reads()) {
                            std::vector<int32_t> p96_a(96), p96_b(96), fill_1792(1792), fill_1728(1728);
                            for (size_t i = 0; i < 96; ++i) {
                                p96_a[i] = (int32_t) ((i * 3 + 2) % 60);
                                p96_b[i] = (int32_t) ((i * 7 + 4) % 60);
                            }
                            for (size_t i = 0; i < fill_1792.size(); ++i) fill_1792[i] = (int32_t) ((i * 11 + 1) % 60);
                            for (size_t i = 0; i < fill_1728.size(); ++i) fill_1728[i] = fill_1792[i];

                            eng->bind(1); eng->reset();
                            eng->bind(2); eng->reset();
                            eng->bind(0); eng->reset(); eval_chunks(*eng, fill_1792, 64); // 224/240 -> 16 free

                            Engine::CoRead co{2, p96_b.data(), (int) p96_b.size()};
                            eng->bind(1);
                            bool co_threw = false;
                            try {
                                eng->read(p96_a.data(), (int) p96_a.size(), nullptr, 0, nullptr, &co, 1);
                            } catch (const KvFull&) {
                                co_threw = true;
                            }
                            eng->bind(1); const int64_t cr1_fail = eng->pos();
                            eng->bind(2); const int64_t cr2_fail = eng->pos();

                            eng->bind(0); eng->reset(); eval_chunks(*eng, fill_1728, 64); // 216/240 -> 24 free
                            eng->bind(1);
                            const bool co_ran =
                                eng->read(p96_a.data(), (int) p96_a.size(), nullptr, 0, nullptr, &co, 1);
                            eng->bind(1); const int64_t cr1_ok = eng->pos();
                            eng->bind(2); const int64_t cr2_ok = eng->pos();
                            coread_ok = co_threw && cr1_fail == 0 && cr2_fail == 0 && co_ran &&
                                        cr1_ok == 96 && cr2_ok == 96 && eng->take_lost_all().empty();
                            if (!coread_ok)
                                std::fprintf(stderr,
                                             "  paged co-read: threw=%d fail=(%lld,%lld) ran=%d ok=(%lld,%lld)\n",
                                             (int) co_threw, (long long) cr1_fail, (long long) cr2_fail,
                                             (int) co_ran, (long long) cr1_ok, (long long) cr2_ok);
                        }

                        // H2: Engine::read() must reject pos + n > max_context BEFORE reserving or touching block tables.
                        bool over_ctx_ok = false;
                        if (mix_ok && coread_ok) {
                            // Use 512-ctx Qwen4-s128 for a fast over-context read() probe (480 + 64 > 512).
                            Options oh2;
                            oh2.model = q4_s128_path.string();
                            oh2.max_context = 512;
                            oh2.prompt_batch = 64;
                            oh2.threads = 2;
                            oh2.kv_grow = false;
                            oh2.freeze_experts = true;
                            oh2.cpu_share = 0.0f;
                            oh2.basinkv = true;
                            oh2.basinkv_resident = 256;
                            oh2.basinkv_cap = 4;
                            oh2.basinkv_kv_quant = "wht_int4";
                            oh2.basinkv_pool_mib = -1;
                            oh2.batch = 0;
                            oh2.graphs = false;
                            oh2.draft = false;
                            oh2.window = 1;
                            auto eh2 = Engine::open(oh2);
                            std::vector<int32_t> p480(480, 5), p64(64, 7);
                            eh2->reset();
                            eval_chunks(*eh2, p480, 64);
                            bool threw_full = false;
                            try {
                                eh2->read(p64.data(), (int) p64.size());
                            } catch (const std::runtime_error& e) {
                                threw_full = std::string(e.what()).find("context is full") != std::string::npos;
                            }
                            over_ctx_ok = threw_full && eh2->pos() == 480 && eh2->take_lost_all().empty();
                        }

                        bmtp_paged_ok = mix_ok && coread_ok && over_ctx_ok && eng->take_lost_all().empty() &&
                                        cudaGetLastError() == cudaSuccess;
                        if (!bmtp_paged_ok)
                            std::fprintf(stderr,
                                         "  paged --batch-mtp: reject=%d draft=%d exact=%d mix=%d coread=%d h2=%d\n",
                                         (int) reject_clean, (int) drafted_both, (int) exact_ok, (int) mix_ok,
                                         (int) coread_ok, (int) over_ctx_ok);
                    }
                } catch (const std::exception& e) {
                    std::fprintf(stderr, "  paged --batch-mtp failed: %s\n", e.what());
                }
                expect(bmtp_paged_ok,
                       "Qwen35: --basinkv-paged --batch-mtp tight-pool aggregate rejection + exact-cap parity");
            }

            // Fail-fast: Inkling 2 must still reject --basinkv-paged cleanly.
            bool ink_rejected = false;
            try {
                Options o;
                o.model = inkling_path.string();
                o.max_context = 512;
                o.prompt_batch = 64;
                o.threads = 2;
                o.basinkv = true;
                o.basinkv_resident = 256;
                o.basinkv_pool_mib = -1;
                (void) Engine::open(o);
            } catch (const std::exception& e) {
                ink_rejected = std::string(e.what()).find("Inkling 2") != std::string::npos;
            }
            expect(ink_rejected, "Inkling 2 rejects --basinkv-paged cleanly");
        }
#endif

        // 13b. Qwen4 s_dim=128 fused GDN multi-seq (q4_gdn_decode_fused_seqs), multi-token BasinKV window(2..4)
        //      CUDA Graph capture across resident_tokens & block boundaries, and multi-chunk differential UVA reseed.
        verify_arch_batch("Qwen4-s128", q4_s128_path, "wht_int4", false, false);

        // 11a. BasinKV multi-token window(2..4) + keep(1..4) CUDA Graphs ON vs --no-graphs parity across
        //      short-context (<= 256), crossing resident_tokens (254 -> 258), and long-context (> 256) block edges.
        {
            auto run_bkv_windows = [&](bool graphs) {
                Options o;
                o.model = q4_s128_path.string();
                o.max_context = 512;
                o.prompt_batch = 64;
                o.threads = 2;
                o.kv_grow = false;
                o.freeze_experts = true;
                o.cpu_share = 0.0f;
                o.basinkv = true;
                o.basinkv_resident = 256;
                o.basinkv_cap = 4;
                o.basinkv_kv_quant = "wht_int4";
                o.window = 4;
                o.graphs = graphs;
                auto eng = Engine::open(o);
                eng->reset();
                // Multi-chunk prefill to pos=250 (short-context), then window(4) + keep(2), window(4) crossing 256!
                std::vector<int32_t> pre(250);
                for (size_t i = 0; i < pre.size(); ++i) pre[i] = (int32_t) ((i * 5 + 1) % 60);
                eval_chunks(*eng, pre, 50);
                const int32_t w_short[4] = {11, 12, 13, 14};
                eng->window(w_short, 4);   // records short-context window(4) graph (250..253 <= 256)
                eng->keep(2);              // pos=252, short-context UVA truncate
                eng->window(w_short, 4);   // replays short-context window(4) graph (252..255 <= 256)
                eng->keep(2);              // pos=254
                const int32_t w_cross[4] = {21, 22, 23, 24};
                eng->window(w_cross, 4);   // crosses resident_tokens (254..257 > 256 -> head_key=30)
                eng->keep(3);              // pos=257 (long-context)
                // Incremental multi-chunk prefill in long context (exercises differential UVA rebuild_hot_slab_for_len)
                std::vector<int32_t> inc(62);
                for (size_t i = 0; i < inc.size(); ++i) inc[i] = (int32_t) ((i * 9 + 7) % 60);
                eval_chunks(*eng, inc, 31);   // pos=319 (1 token before 16-tok block boundary 320)
                for (int step = 0; step < 5; ++step) {
                    const int32_t w_long[4] = {
                        (int32_t) ((step * 3 + 5) % 60),
                        (int32_t) ((step * 3 + 6) % 60),
                        (int32_t) ((step * 3 + 7) % 60),
                        (int32_t) ((step * 3 + 8) % 60),
                    };
                    const int wn = (step % 2 == 0) ? 4 : 3;
                    eng->window(w_long, wn);
                    eng->keep((step % 3) + 1);
                }
                const int32_t fin = 42;
                eng->eval(&fin, 1, true);
                return std::vector<float>(eng->logits(), eng->logits() + eng->n_vocab());
            };
            bool win_ok = false;
            try {
                const std::vector<float> ref_ng = run_bkv_windows(false);
                const std::vector<float> got_gr = run_bkv_windows(true);
                double md = 0.0;
                for (size_t v = 0; v < ref_ng.size(); ++v)
                    md = std::max(md, std::fabs((double) got_gr[v] - (double) ref_ng[v]));
                win_ok = !ref_ng.empty() && std::isfinite(md) && md < 1e-4 && cudaGetLastError() == cudaSuccess;
                if (!win_ok) std::fprintf(stderr, "  Qwen4-s128 BasinKV window(3..4) graph diff: md=%g\n", md);
            } catch (const std::exception& e) {
                std::fprintf(stderr, "  Qwen4-s128 BasinKV window(3..4) graph test failed: %s\n", e.what());
            }
            expect(win_ok, "Qwen4-s128: BasinKV multi-token window(3..4) + keep() CUDA Graphs matches --no-graphs");
        }

        // 11b. Partial-VRAM (!all_cached) Qwen4-s128: short-prefill stage_ring (n=48 < stage_ahead, cpu_share=0 & 0.25),
        //      interleaved eval(48)->step(2)->eval(48)->end_read() prompt-buffer retention, and R=2 halved step() parity.
        {
            std::vector<int32_t> p96(96);
            for (size_t i = 0; i < p96.size(); ++i) p96[i] = (int32_t) ((i * 13 + 3) % 60);

            auto run_offload_ref = [&]() {
                Options o;
                o.model = q4_s128_path.string();
                o.max_context = 256;
                o.prompt_batch = 64;
                o.threads = 2;
                o.gpu_experts = false;
                o.stage_ring = false;
                o.cpu_share = 0.0f;
                o.basinkv = true;
                o.basinkv_resident = 256;
                o.basinkv_cap = 4;
                o.graphs = false;
                auto eng = Engine::open(o);
                eng->reset();
                eng->eval(p96.data(), 48, false);
                eng->eval(p96.data() + 48, 48, true);
                eng->end_read();
                for (int s = 0; s < 10; ++s) eng->eval(&dec_a[s], 1, true);
                return std::vector<float>(eng->logits(), eng->logits() + eng->n_vocab());
            };
            std::vector<float> ref_off;
            try {
                ref_off = run_offload_ref();
            } catch (const std::exception& e) {
                std::fprintf(stderr, "  Qwen4-s128 offload ref failed: %s\n", e.what());
            }

            for (const char* hmode : {"0", "1", ""}) {
                ScopedEnv env_h("STRATA_POLY_STEP_HALVES", hmode[0] ? hmode : nullptr);
                bool off_ok = false;
                try {
                    Options o;
                    o.model = q4_s128_path.string();
                    o.max_context = 256;
                    o.prompt_batch = 64;
                    o.threads = 2;
                    o.gpu_experts = false;
                    o.stage_ring = true;
                    o.cpu_share = (hmode[0] == '0') ? 0.25f : 0.0f;
                    o.basinkv = true;
                    o.basinkv_resident = 256;
                    o.basinkv_cap = 4;
                    o.batch = 2;
                    o.graphs = true;
                    auto eng = Engine::open(o);
                    if (eng->sequences() == 3 && !ref_off.empty()) {
                        // Seq 1 & Seq 2 prefill 96 tokens via 48-tok stage_ring chunks; Seq 0 interleaves BYIELD-style
                        // 48-tok piece -> R=2 step() on {1, 2} -> second 48-tok piece -> end_read().
                        eng->bind(1);
                        eng->reset();
                        eng->eval(p96.data(), 48, false);
                        eng->eval(p96.data() + 48, 48, true);
                        eng->end_read();
                        eng->copy_seq(1, 2);

                        eng->bind(0);
                        eng->reset();
                        eng->eval(p96.data(), 48, false);
                        for (int s = 0; s < 5; ++s) {
                            const int seqs[2] = {1, 2};
                            const int32_t toks[2] = {dec_a[s], dec_a[s]};
                            eng->step(seqs, toks, 2);
                        }
                        eng->bind(0);
                        eng->eval(p96.data() + 48, 48, true);
                        eng->end_read();
                        for (int s = 5; s < 10; ++s) {
                            const int seqs[2] = {1, 2};
                            const int32_t toks[2] = {dec_a[s], dec_a[s]};
                            eng->step(seqs, toks, 2);
                        }
                        double md1 = 0.0, md2 = 0.0;
                        for (int v = 0; v < eng->n_vocab(); ++v) {
                            md1 = std::max(md1, std::fabs((double) eng->logits_of(0)[v] - (double) ref_off[(size_t) v]));
                            md2 = std::max(md2, std::fabs((double) eng->logits_of(1)[v] - (double) ref_off[(size_t) v]));
                        }
                        off_ok = std::isfinite(md1) && std::isfinite(md2) && md1 < 1e-3 && md2 < 1e-3 &&
                                 cudaGetLastError() == cudaSuccess;
                        if (!off_ok)
                            std::fprintf(stderr, "  Qwen4-s128 offload (halves=%s) diffs: md1=%g md2=%g\n",
                                         hmode[0] ? hmode : "auto", md1, md2);
                    }
                } catch (const std::exception& e) {
                    std::fprintf(stderr, "  Qwen4-s128 offload (halves=%s) failed: %s\n",
                                 hmode[0] ? hmode : "auto", e.what());
                }
                expect(off_ok, (std::string("Qwen4-s128 offload stage_ring + BYIELD + R=2 step (halves=") +
                                (hmode[0] ? hmode : "auto") + ") matches single-seq")
                                   .c_str());
            }
        }
    }

    // 13. Inkling 2 (GSQ-IQ3_S + IQ4_NL) partial-VRAM multi-row doorbell, whole-step graph replay,
    //     deferred multi-row f_conv isolation, pool+doorbell, and right-sized VMM prompt lending.
    {
        const fs::path ink_iq3s_path = tmp.path / "inkling2_nonzero_iq3s.gguf";
        write_synthetic_inkling2_nonzero_iq3s(ink_iq3s_path);

#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
#if !defined(STRATA_USE_HIP)
        // 13a-c. With STRATA_POLY_INKLING_BELL_MULTI=1 the shared test requires
        // multi_bell_serves to advance on every decode step, including replays.
        // It also runs with the default gate and with STRATA_POLY_BELL=0.
        const auto check_bell = [&](int cached, int rank, const char* name) {
            bool ok = false;
            try {
                test::inkling_bell::check(ink_iq3s_path.string(), default_kv, cached, rank);
                ok = cudaGetLastError() == cudaSuccess;
            } catch (const std::exception& e) {
                std::fprintf(stderr, "  %s: %s\n", name, e.what());
            }
            expect(ok, name);
        };
        check_bell(10, -1, "13a Inkling 2 partial-VRAM bell matches solo, host and permuted rows");
        check_bell(10, 2, "13b Inkling 2 bell_add_ink_defer_rows matches solo and host with looped layers");
        check_bell(8, -1, "13c Inkling 2 cold pool bell and STRATA_POLY_BELL=nopool match solo");
        {
            bool ok = false;
            try {
                test::inkling_bell::check_bell_thread(ink_iq3s_path.string(), default_kv);
                ok = cudaGetLastError() == cudaSuccess;
            } catch (const std::exception& e) {
                std::fprintf(stderr, "  13c2 bell_thread: %s\n", e.what());
            }
            expect(ok, "13c2 Inkling 2 STRATA_POLY_BELL_THREAD=1 bitwise parity and default-off check (#688)");
        }
#else
        // load_geometry() disables --batch on HIP. Never count a solo run as coverage.
        std::puts("SKIP 13a-c Inkling 2 does not support --batch on HIP");
#endif
#endif

        // 13d. Right-sized VMM prompt lending: short turn (40 tokens -> 256-row bucket) followed by wider turn
        //      (300 tokens -> 512-row bucket, testing live prompt_map_ growth and lend_prompt() reclaim).
        {
            bool ok = false;
            try {
                Options o;
                o.model = ink_iq3s_path.string();
                o.max_context = 1024;
                o.prompt_batch = 1024;
                o.graphs = true;
                o.kv_grow = true;
                o.threads = 4;
                o.batch = 1;
                o.kv_format = default_kv;

                std::vector<int32_t> short_turn(40), wide_turn(300);
                for (size_t i = 0; i < short_turn.size(); ++i) short_turn[i] = (int32_t) ((i * 7 + 3) % 60);
                for (size_t i = 0; i < wide_turn.size(); ++i) wide_turn[i] = (int32_t) ((i * 5 + 1) % 60);

                auto eng = Engine::open(o);
                eng->bind(1);
                eng->reset();
                const bool r1 = eng->read(short_turn.data(), (int) short_turn.size());
                eng->end_read();
                const int s1[1] = {1};
                const int32_t t1 = 17;
                eng->step(s1, &t1, 1);
                // Grow prompt_map_ from 256-row bucket -> 512-row bucket across consecutive evals without end_read()
                eng->eval(short_turn.data(), (int) short_turn.size(), false);
                eng->eval(wide_turn.data(), (int) wide_turn.size(), false);
                eng->end_read();
                const int32_t t2 = 29;
                eng->step(s1, &t2, 1);

                bool all_finite = r1;
                for (int v = 0; v < eng->n_vocab(); ++v)
                    all_finite = all_finite && std::isfinite(eng->logits_of(0)[v]);
                ok = all_finite && cudaGetLastError() == cudaSuccess;
            } catch (const std::exception& e) {
                std::fprintf(stderr, "  Inkling2 right-sized prompt lending test threw: %s\n", e.what());
            }
            expect(ok, "Inkling 2 right-sized prompt_map_ bucket lending (256 -> 512 rows + lend_prompt) succeeds");
        }
        // 14e. PR #611 / --vram-pool resize_cache(): raising reserve physically releases pool handles and lowering
        //      reserve back to -1 reclaims them; and #614 vram_physical_reader() does not leak across engines.
        {
            bool pool_resize_ok = false;
            bool phys_no_leak_ok = false;
            try {
                // Part A: --vram-pool physical release + reclaim via resize_cache().
                {
                    Options o;
                    o.model = ink_iq3s_path.string();
                    o.max_context = 256;
                    o.prompt_batch = 256;
                    o.graphs = false;
                    o.kv_grow = true;
                    o.vram_pool = true;
                    o.vram_reserve_mib = 256;
                    o.threads = 2;
                    o.kv_format = default_kv;

                    auto eng = Engine::open(o);
                    const size_t pool_init = eng->stage_vpool_bytes(0) + eng->stage_arena_bytes(0);
                    const int64_t free_init = eng->vram_free_mib();
                    if (pool_init >= (size_t(256) << 20)) {
                        // Ask for 256 MiB more free VRAM than currently free -> must physically release handles.
                        eng->resize_cache((int) (free_init + 256));
                        const size_t pool_shrunk = eng->stage_vpool_bytes(0) + eng->stage_arena_bytes(0);
                        // Restore startup reserve -> must reclaim handles back into the pool.
                        eng->resize_cache(-1);
                        const size_t pool_restored = eng->stage_vpool_bytes(0) + eng->stage_arena_bytes(0);
                        pool_resize_ok = (pool_shrunk + (size_t(128) << 20) <= pool_init) &&
                                         (pool_restored >= pool_shrunk + (size_t(128) << 20)) &&
                                         cudaGetLastError() == cudaSuccess;
                        if (!pool_resize_ok)
                            std::fprintf(stderr, "  pool resize failed: init=%zu MiB shrunk=%zu MiB restored=%zu MiB\n",
                                         pool_init >> 20, pool_shrunk >> 20, pool_restored >> 20);
                    } else {
                        // VMM unavailable or tiny free VRAM: skip shrinking assertion cleanly if no pool claimed.
                        pool_resize_ok = (cudaGetLastError() == cudaSuccess);
                    }
                }
                // Part B: vram_physical=true followed by vram_physical=false (and a pre-populated stale reader)
                // must never leak vram_physical_reader() into a non-physical engine.
                {
                    auto dummy_reader = +[](size_t& f) -> bool {
                        f = size_t(1234) << 20;
                        return true;
                    };
                    vram_physical_reader().store(dummy_reader, std::memory_order_relaxed);
                    {
                        Options o;
                        o.model = ink_iq3s_path.string();
                        o.max_context = 128;
                        o.prompt_batch = 128;
                        o.graphs = false;
                        o.vram_physical = false;
                        o.threads = 2;
                        o.kv_format = default_kv;
                        auto eng_non_phys = Engine::open(o);
                        phys_no_leak_ok = !vram_physical_on();
                    }
                    {
                        Options o;
                        o.model = ink_iq3s_path.string();
                        o.max_context = 128;
                        o.prompt_batch = 128;
                        o.graphs = false;
                        o.vram_physical = true;
                        o.threads = 2;
                        o.kv_format = default_kv;
                        auto eng_phys = Engine::open(o);
                    }
                    // After eng_phys is destroyed, process-global reader must be cleared.
                    phys_no_leak_ok = phys_no_leak_ok && !vram_physical_on();
                    {
                        Options o;
                        o.model = ink_iq3s_path.string();
                        o.max_context = 128;
                        o.prompt_batch = 128;
                        o.graphs = false;
                        o.vram_physical = false;
                        o.threads = 2;
                        o.kv_format = default_kv;
                        auto eng_after = Engine::open(o);
                        phys_no_leak_ok = phys_no_leak_ok && !vram_physical_on() && cudaGetLastError() == cudaSuccess;
                    }
                }
            } catch (const std::exception& e) {
                std::fprintf(stderr, "  pool resize / vram_physical test threw: %s\n", e.what());
            }
            expect(pool_resize_ok, "PR #611: --vram-pool resize_cache() physically releases and reclaims pool handles");
            expect(phys_no_leak_ok, "#614/#579: vram_physical_reader() does not leak across Engine lifecycles");

            // Issue #717: opt-in cold CPU expert mmap prefetch parity.
            expect(!Options{}.cold_expert_prefetch, "#717: cold_expert_prefetch defaults to off (byte-identical)");

            bool cold_prefetch_ok = false;
            bool cold_prefetch_env_ok = false;
            try {
                ScopedEnv gpu_exps("STRATA_GPU_EXPERTS", "0"), cold_pool("STRATA_COLD_POOL", nullptr),
                    pin("STRATA_POLY_WARM_PIN_MIB", "0"),
                    prefetch_clear("STRATA_POLY_COLD_EXPERT_PREFETCH", nullptr);
                auto run_once = [&](bool prefetch, bool& getter_val) -> std::vector<float> {
                    Options o;
                    o.model = ink_iq3s_path.string();
                    o.max_context = 128;
                    o.prompt_batch = 128;
                    o.graphs = false;
                    o.draft = false;
                    o.threads = 2;
                    o.kv_format = default_kv;
                    o.cold_expert_prefetch = prefetch;
                    auto eng = Engine::open(o);
                    getter_val = eng->cold_expert_prefetch();
                    const int32_t tok = 3;
                    eng->eval(&tok, 1, true);
                    const float* lg = eng->logits();
                    return std::vector<float>(lg, lg + eng->n_vocab());
                };
                bool off_val = true, on_val = false;
                const std::vector<float> lg_off = run_once(false, off_val);
                const std::vector<float> lg_on = run_once(true, on_val);
                cold_prefetch_ok = !off_val && on_val && lg_off.size() == lg_on.size() && !lg_off.empty() &&
                                   std::memcmp(lg_off.data(), lg_on.data(), lg_off.size() * sizeof(float)) == 0 &&
                                   cudaGetLastError() == cudaSuccess;

                // Env var must be re-evaluated on each Engine::load() (no process-wide one-shot cache).
                bool env_on_val = false, env_off_val = true, opt_wins_val = false;
                std::vector<float> lg_env_on;
                {
                    ScopedEnv prefetch_on("STRATA_POLY_COLD_EXPERT_PREFETCH", "1");
                    lg_env_on = run_once(false, env_on_val);
                }
                {
                    ScopedEnv prefetch_off("STRATA_POLY_COLD_EXPERT_PREFETCH", "0");
                    (void) run_once(false, env_off_val);
                    (void) run_once(true, opt_wins_val);
                }
                cold_prefetch_env_ok = env_on_val && !env_off_val && opt_wins_val &&
                                       lg_env_on.size() == lg_off.size() &&
                                       std::memcmp(lg_off.data(), lg_env_on.data(), lg_off.size() * sizeof(float)) == 0 &&
                                       cudaGetLastError() == cudaSuccess;
            } catch (const std::exception& e) {
                std::fprintf(stderr, "  cold_expert_prefetch test threw: %s\n", e.what());
            }
            expect(cold_prefetch_ok, "#717: opt-in cold_expert_prefetch keeps bit-identical cold CPU expert logits");
            expect(cold_prefetch_env_ok,
                   "#717: STRATA_POLY_COLD_EXPERT_PREFETCH toggles cleanly across Engine loads and keeps option precedence");
        }
    }

    // 19. #507/#573 regressions:
    //   19a. STRATA_POLY_TRIM_STACK scan includes strata_kernels (never trims to an undersized 192 B frame).
    //   19b. Async loan return transitioning !all_cached() -> all_cached() marks slots_table_dirty_ and refreshes d_slots_.
    //   19c. q4_qsa_gather_slots / q4_qsa_cache_add_kernel concurrent duplicate + wrap-around eviction + bounds safety.
    {
#if defined(STRATA_POLY_HAS_STACK_LIMIT)
        const size_t max_stack = poly_max_kernel_stack_bytes();
        expect(max_stack == 0 || max_stack >= 384,
               "#507/#573: STRATA_POLY_TRIM_STACK scan includes strata_kernels (>= 384 B when cuobjdump present)");
#endif
        {
            const fs::path q4_sn_path = tmp.path / "qwen4_stage_next.gguf";
            if (fs::exists(q4_sn_path)) {
                ScopedEnv q4_bell("STRATA_QWEN4_BELL", "1");
                ScopedEnv poly_bell("STRATA_POLY_BELL", nullptr);
                ScopedEnv no_far("STRATA_POLY_CARD_FAR", "0");
                ScopedEnv no_cap("STRATA_GPU_EXPERTS", nullptr);
                ScopedEnv async_ret("STRATA_POLY_ASYNC_RETURN", "1");
                Options o;
                o.model = q4_sn_path.string();
                o.max_context = 128;
                o.prompt_batch = 32;
                o.window = 4;
                o.graphs = false;
                o.kv_grow = false;
                o.draft = false;
                o.gpu_experts = true;
                auto eng = Engine::open(o);
                const int32_t tok = 5;
                eng->eval(&tok, 1, true);
                std::vector<float> ref(eng->logits(), eng->logits() + eng->n_vocab());
                expect(StageNextTestAccess::test_async_loan_all_cached_dirty(*eng, tok, ref),
                       "#507/#573: finish_async_loan_return sets slots_table_dirty_ and refreshes d_slots_");
            }
        }
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_SYCL)
        {
            // Exercise q4_qsa_gather_slots + q4_qsa_cache_add_kernel with 8 query rows sharing duplicate cell IDs,
            // wrap-around eviction (mc.rows = 12 < 48 unique old cells), and cache hit readback on a second call.
            constexpr int kRows = 8, kSelCap = 32, kCells = 96, kRing = 16, kMcRows = 12, kRowBytes = 64;
            constexpr long long kRingLo = 64;
            uint8_t *d_dev = nullptr, *d_host = nullptr, *d_dst = nullptr, *d_mc = nullptr;
            int32_t *d_sel = nullptr, *d_cnt = nullptr, *d_slots = nullptr, *d_cell_slot = nullptr, *d_slot_cell = nullptr;
            uint32_t *d_stamp = nullptr, *d_ctr = nullptr;
            auto cleanup = [&] {
                cudaFree(d_dev); cudaFree(d_host); cudaFree(d_dst); cudaFree(d_mc);
                cudaFree(d_sel); cudaFree(d_cnt); cudaFree(d_slots); cudaFree(d_cell_slot); cudaFree(d_slot_cell);
                cudaFree(d_stamp); cudaFree(d_ctr);
            };
            bool qsa_ok = false;
            try {
                if (cudaMalloc(&d_dev, (size_t) kRing * kRowBytes) != cudaSuccess ||
                    cudaMalloc(&d_host, (size_t) kCells * kRowBytes) != cudaSuccess ||
                    cudaMalloc(&d_dst, (size_t) kRows * kSelCap * kRowBytes) != cudaSuccess ||
                    cudaMalloc(&d_mc, (size_t) kMcRows * kRowBytes) != cudaSuccess ||
                    cudaMalloc(&d_sel, (size_t) kRows * kSelCap * sizeof(int32_t)) != cudaSuccess ||
                    cudaMalloc(&d_cnt, (size_t) kRows * sizeof(int32_t)) != cudaSuccess ||
                    cudaMalloc(&d_slots, (size_t) kRows * kSelCap * sizeof(int32_t)) != cudaSuccess ||
                    cudaMalloc(&d_cell_slot, (size_t) kCells * sizeof(int32_t)) != cudaSuccess ||
                    cudaMalloc(&d_slot_cell, (size_t) kMcRows * sizeof(int32_t)) != cudaSuccess ||
                    cudaMalloc(&d_stamp, (size_t) kCells * sizeof(uint32_t)) != cudaSuccess ||
                    cudaMalloc(&d_ctr, 2 * sizeof(uint32_t)) != cudaSuccess)
                    throw std::runtime_error("cudaMalloc failed");

                std::vector<uint8_t> h_host((size_t) kCells * kRowBytes);
                std::vector<uint8_t> h_dev((size_t) kRing * kRowBytes);
                for (int c = 0; c < kCells; ++c)
                    for (int b = 0; b < kRowBytes; ++b)
                        h_host[(size_t) c * kRowBytes + (size_t) b] = (uint8_t) ((c * 13 + b * 7 + 3) & 0xff);
                for (int r = 0; r < kRing; ++r)
                    for (int b = 0; b < kRowBytes; ++b)
                        h_dev[(size_t) r * kRowBytes + (size_t) b] = (uint8_t) ((r * 29 + b * 5 + 11) & 0xff);
                cudaMemcpy(d_host, h_host.data(), h_host.size(), cudaMemcpyHostToDevice);
                cudaMemcpy(d_dev, h_dev.data(), h_dev.size(), cudaMemcpyHostToDevice);
                cudaMemset(d_cell_slot, 0xff, (size_t) kCells * sizeof(int32_t));
                cudaMemset(d_slot_cell, 0xff, (size_t) kMcRows * sizeof(int32_t));
                cudaMemset(d_stamp, 0, (size_t) kCells * sizeof(uint32_t));
                cudaMemset(d_ctr, 0, 2 * sizeof(uint32_t));

                std::vector<int32_t> h_sel((size_t) kRows * kSelCap, 0);
                std::vector<int32_t> h_cnt(kRows, kSelCap);
                for (int t = 0; t < kRows; ++t) {
                    for (int j = 0; j < kSelCap; ++j) {
                        // Heavy overlap across rows + mix of old (< ring_lo) and hot (>= ring_lo) cells.
                        h_sel[(size_t) t * kSelCap + (size_t) j] = (j < 24) ? ((t * 5 + j * 2) % 48) : (64 + ((t + j) % kRing));
                    }
                }
                cudaMemcpy(d_sel, h_sel.data(), h_sel.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
                cudaMemcpy(d_cnt, h_cnt.data(), h_cnt.size() * sizeof(int32_t), cudaMemcpyHostToDevice);

                KvRows r_dev{{d_dev, nullptr, nullptr, nullptr}};
                KvRows r_host{{d_host, nullptr, nullptr, nullptr}};
                KvRows r_dst{{d_dst, nullptr, nullptr, nullptr}};
                KvRowSize sz{{kRowBytes, 0, 0, 0}, 0};
                QsaMissCache mc;
                mc.buf = {{d_mc, nullptr, nullptr, nullptr}};
                mc.cell_slot = d_cell_slot;
                mc.slot_cell = d_slot_cell;
                mc.clock = d_ctr;
                mc.added = d_ctr + 1;
                mc.rows = kMcRows;

                // Call 1: cold miss-cache population with concurrent duplicates + wrap-around eviction.
                q4_qsa_gather_slots(d_sel, kSelCap, d_cnt, kRows, kRingLo, kRing, r_dev, r_host, r_dst, d_slots, sz,
                                    nullptr, &mc, d_stamp, 1u);
                // Call 2: hit + evict + concurrent lookup against populated miss-cache.
                q4_qsa_gather_slots(d_sel, kSelCap, d_cnt, kRows, kRingLo, kRing, r_dev, r_host, r_dst, d_slots, sz,
                                    nullptr, &mc, d_stamp, 2u);
                cudaDeviceSynchronize();

                std::vector<uint8_t> got((size_t) kRows * kSelCap * kRowBytes);
                cudaMemcpy(got.data(), d_dst, got.size(), cudaMemcpyDeviceToHost);
                qsa_ok = (cudaGetLastError() == cudaSuccess);
                for (int t = 0; t < kRows && qsa_ok; ++t) {
                    for (int j = 0; j < kSelCap && qsa_ok; ++j) {
                        const int k = t * kSelCap + j;
                        const int c = h_sel[(size_t) k];
                        const uint8_t* exp_p = (c >= kRingLo)
                                                   ? (h_dev.data() + (size_t) (c % kRing) * kRowBytes)
                                                   : (h_host.data() + (size_t) c * kRowBytes);
                        if (std::memcmp(got.data() + (size_t) k * kRowBytes, exp_p, kRowBytes) != 0) qsa_ok = false;
                    }
                }
            } catch (...) {
                qsa_ok = false;
            }
            cleanup();
            expect(qsa_ok, "#507/#573: q4_qsa_gather_slots / cache_add concurrent eviction matches reference bit-exact");
        }
#endif
    }

    // 20. #573-B (CUDA_LAUNCH_BLOCKING=1 doorbell deadlock) & #800 (host_min_free_bytes + shrink_host_ram idempotency).
    {
        const fs::path q4_sn_path = tmp.path / "qwen4_stage_next.gguf";
        if (fs::exists(q4_sn_path)) {
            ScopedEnv lb("CUDA_LAUNCH_BLOCKING", "1");
            ScopedEnv q4_bell("STRATA_QWEN4_BELL", "1");
            ScopedEnv poly_bell("STRATA_POLY_BELL", nullptr);
            ScopedEnv no_cap("STRATA_GPU_EXPERTS", nullptr);
            Options o;
            o.model = q4_sn_path.string();
            o.max_context = 128;
            o.prompt_batch = 32;
            o.window = 4;
            o.graphs = false;
            o.kv_grow = false;
            o.draft = false;
            o.gpu_experts = true;
            constexpr uint64_t kExpectedFloor = uint64_t(5632) << 20;
            o.host_min_free_bytes = kExpectedFloor;
            auto eng = Engine::open(o);
            const int32_t tok = 5;
            eng->eval(&tok, 1, true);
            expect(StageNextTestAccess::test_launch_blocking_disables_bell(*eng) && cudaGetLastError() == cudaSuccess,
                   "#573-B: CUDA_LAUNCH_BLOCKING=1 auto-disables GPU doorbell without deadlocking eval()");
            expect(StageNextTestAccess::test_host_min_free_and_shrink_idempotent(*eng, kExpectedFloor),
                   "#800: Options::host_min_free_bytes propagates and shrink_host_ram(SIZE_MAX) skips mirror & is idempotent");
            Options o_noswap = o;
            o_noswap.expert_swaps = 0;
            auto eng_noswap = Engine::open(o_noswap);
            expect(StageNextTestAccess::check_negative_expert_swaps_no_throw(*eng_noswap),
                   "#816: start_swaps() with opt_.expert_swaps == -1 (auto) returns cleanly without bad_array_new_length");
            expect(StageNextTestAccess::check_wddm_prefill_kick_policy(*eng),
                   "#904: WDDM prefill kick auto-gates to small partial-cache GPUs and honors STRATA_POLY_WDDM_PREFILL_KICK_MS");
        }
        expect(StageNextTestAccess::check_should_load_embedded_draft(),
               "poly: --dflash2 disabled by --batch > 0 or --layer-split falls back to embedded MTP");
        expect(StageNextTestAccess::check_pre_sm80_spec_policy(),
               "#818: pre-SM80 CUDA keeps Qwen4 default mtp_window=4 and kShape DraftPolicy");
        expect(StageNextTestAccess::check_instant_sam15_policy(),
               "poly: STRATA_POLY_INSTANT_SAM15 parses mode and gates sampled instant SAM M=15 burst");
    }

    // 21. Runtime regressions for all_cached() expert cache lifecycle and PCI bus ID reporting:
    //   21a. all_cached() resize_cache() fast path preserves exp_/handles without unmap/re-upload when reserve is met.
    //   21b. all_cached() skips start_swaps() and follow() ranker spin (zero async_rank_misses_), and grow_cache()
    //        lazily starts swaps after a full eviction into a partial cache.
    //   21c. Engine::gpu_pci_bus_ids() returns normalized PCI BDF(s) on CUDA/HIP and empty on Metal/SYCL.
    {
        const fs::path q4_sn_path = tmp.path / "qwen4_stage_next.gguf";
        if (fs::exists(q4_sn_path)) {
            ScopedEnv no_cap("STRATA_GPU_EXPERTS", nullptr);
            Options o;
            o.model = q4_sn_path.string();
            o.max_context = 128;
            o.prompt_batch = 32;
            o.window = 4;
            o.graphs = false;
            o.kv_grow = false;
            o.draft = false;
            o.gpu_experts = true;
            o.vram_reserve_mib = 256;
            o.expert_swaps = 4;
            auto eng = Engine::open(o);
            const int32_t tok = 5;
            expect(StageNextTestAccess::check_all_cached_resize_preserves_cache(*eng, tok),
                   "poly: all_cached() resize_cache() preserves exp_/handles/slots_table_dirty_, updates reserve_mib/budget_, and matches logits");
            expect(StageNextTestAccess::check_all_cached_skips_swap_ranker(*eng, tok),
                   "poly: all_cached() skips start_swaps() and follow() swap-ranker spin (0 async_rank_misses_)");
            {
                auto eng_evict = Engine::open(o);
                expect(StageNextTestAccess::check_grow_cache_starts_swaps_after_full_evict(*eng_evict),
                       "poly: grow_cache() lazily starts swaps after full eviction (cached_ == 0) into partial cache");
            }
            const std::string pci = eng->gpu_pci_bus_ids();
#if defined(STRATA_GPU_METAL) || defined(STRATA_GPU_SYCL)
            expect(pci.empty(), "poly: gpu_pci_bus_ids() returns empty string on Metal/SYCL");
#else
            bool pci_ok = !pci.empty();
            size_t pos = 0;
            while (pci_ok && pos < pci.size()) {
                const size_t comma = pci.find(',', pos);
                const std::string item = pci.substr(pos, comma == std::string::npos ? std::string::npos : comma - pos);
                if (item.empty() || normalize_pci_sysfs_bdf(item.c_str()) != item) pci_ok = false;
                if (comma == std::string::npos) break;
                pos = comma + 1;
            }
            expect(pci_ok, "poly: gpu_pci_bus_ids() returns normalized PCI BDF list on CUDA/HIP");
#endif
        }
    }

    // 22. Qwen4 unsplit GDN state_: save_state()/load_state(), read() 2048-token checkpoint (save_run/save_slots),
    //     upstream wire-compatible state_bytes()/raw_state_bytes()/row_format_tag(), and STRATA_POLY_GDN_RO_VERIFY=1/0
    //     speculative parity across 3 GDN layers.
    {
        constexpr uint32_t kTrunk = 4, kNextn = 1, kAll = kTrunk + kNextn;
        constexpr uint32_t kEmbd = 256, kVocab = 256, kHc = 4, kHcDim = kHc * kEmbd, kHcLr = 256;
        constexpr uint32_t kExp = 4, kUsed = 2, kFfExp = 256, kFfSh = 256;
        constexpr uint32_t kHead = 4, kKv = 1, kDim = 64, kRot = 64;
        constexpr uint32_t kSDim = 128, kKHeads = 1, kVHeads = 2, kDInner = 256, kConv = 4;
        constexpr uint32_t kConvDim = 2 * kKHeads * kSDim + kDInner;
        constexpr uint32_t kIdxHeads = 2, kIdxDim = 128, kIdxTopK = 8;
        constexpr uint32_t kPleNgram = 3, kPlePerGram = 2, kPleConvK = 4, kPleHeadDim = 64, kPleRows = 64;

        const fs::path q4_gdn_ckpt_path = tmp.path / "qwen4_gdn_state_ckpt.gguf";
        {
            GgufBuilder m;
            m.add_str("general.architecture", "qwen4exp");
            m.add_u32("qwen4exp.block_count", kAll);
            m.add_u32("qwen4exp.nextn_predict_layers", kNextn);
            m.add_u32("qwen4exp.embedding_length", kEmbd);
            m.add_u32("qwen4exp.vocab_size", kVocab);
            m.add_f32("qwen4exp.attention.layer_norm_rms_epsilon", 1e-6f);
            m.add_u32("qwen4exp.expert_count", kExp);
            m.add_u32("qwen4exp.expert_used_count", kUsed);
            m.add_u32("qwen4exp.expert_feed_forward_length", kFfExp);
            m.add_u32("qwen4exp.expert_shared_feed_forward_length", kFfSh);
            m.add_u32("qwen4exp.hyper_connection.count", kHc);
            m.add_u32("qwen4exp.hyper_connection.low_rank", kHcLr);
            m.add_u32("qwen4exp.attention.head_count", kHead);
            m.add_u32("qwen4exp.attention.head_count_kv", kKv);
            m.add_u32("qwen4exp.attention.key_length", kDim);
            m.add_u32("qwen4exp.attention.value_length", kDim);
            m.add_u32("qwen4exp.rope.dimension_count", kRot);
            m.add_f32("qwen4exp.rope.freq_base", 10000000.0f);
            m.add_u32("qwen4exp.ssm.state_size", kSDim);
            m.add_u32("qwen4exp.ssm.group_count", kKHeads);
            m.add_u32("qwen4exp.ssm.time_step_rank", kVHeads);
            m.add_u32("qwen4exp.ssm.inner_size", kDInner);
            m.add_u32("qwen4exp.ssm.conv_kernel", kConv);
            m.add_u32_arr("qwen4exp.attention.recurrent_layers", {1u, 1u, 1u, 0u, 0u});
            m.add_u32_arr("qwen4exp.attention.compress_ratios", {0u, 0u, 0u, 4u, 0u});
            m.add_u32("qwen4exp.attention.indexer.head_count", kIdxHeads);
            m.add_u32("qwen4exp.attention.indexer.key_length", kIdxDim);
            m.add_u32("qwen4exp.attention.indexer.top_k", kIdxTopK);
            m.add_u32_arr("qwen4exp.ple.layers", {3u});
            m.add_u32("qwen4exp.ple.ngram_size", kPleNgram);
            m.add_u32("qwen4exp.ple.heads_per_ngram", kPlePerGram);
            m.add_u32("qwen4exp.ple.conv_kernel", kPleConvK);
            m.add_u32("qwen4exp.embedding_length_per_layer_input", kPleHeadDim);
            m.add_u32("qwen4exp.ple.eos_token_id", 0u);
            m.add_u32_arr("qwen4exp.ple.layer_multipliers", {131u, 257u, 521u});
            m.add_u32_arr("qwen4exp.ple.head_offsets", {0u, 16u, 32u, 48u});
            m.add_u32_arr("qwen4exp.ple.head_vocab_sizes", {16u, 16u, 16u, 16u});

            uint32_t seed = 9500;
            m.add_q8_0_tensor("token_embd.weight", {kEmbd, kVocab}, ++seed);
            m.add_q8_0_tensor("output.weight", {kEmbd, kVocab}, ++seed);
            m.add_f32_tensor("output_hc_norm.weight", {kHcDim}, 1.0f);
            m.add_q8_0_tensor("output_hc_down.weight", {kHcDim, kHcLr}, ++seed);
            m.add_q8_0_tensor("output_hc_up.weight", {kHcLr, kHcDim}, ++seed);
            m.add_q8_0_tensor("per_layer_token_embd.weight", {kPleHeadDim, kPleRows}, ++seed);

            for (uint32_t il = 0; il < kAll; ++il) {
                const std::string p = "blk." + std::to_string(il) + ".";
                m.add_f32_tensor(p + "hc_attn_norm.weight", {kHcDim}, 1.0f);
                m.add_q8_0_tensor(p + "hc_attn_down.weight", {kHcDim, kHcLr}, ++seed);
                m.add_q8_0_tensor(p + "hc_attn_inject.weight", {kHcDim, kHc}, ++seed);
                m.add_q8_0_tensor(p + "hc_attn_up.weight", {kHcLr, kHcDim}, ++seed);
                m.add_f32_tensor(p + "hc_ffn_norm.weight", {kHcDim}, 1.0f);
                m.add_q8_0_tensor(p + "hc_ffn_down.weight", {kHcDim, kHcLr}, ++seed);
                m.add_q8_0_tensor(p + "hc_ffn_inject.weight", {kHcDim, kHc}, ++seed);
                m.add_q8_0_tensor(p + "hc_ffn_up.weight", {kHcLr, kHcDim}, ++seed);
                if (il == 3) {
                    m.add_q8_0_tensor(p + "ple_key.weight", {kEmbd, kHcDim}, ++seed);
                    m.add_q8_0_tensor(p + "ple_value.weight", {kEmbd, kEmbd}, ++seed);
                    m.add_f32_tensor(p + "ple_norm_key.weight", {kHcDim}, 1.0f);
                    m.add_f32_tensor(p + "ple_norm_query.weight", {kHcDim}, 1.0f);
                    m.add_f32_tensor(p + "ple_norm_conv.weight", {kHcDim}, 1.0f);
                    m.add_f32_tensor(p + "ple_conv1d.weight", {kPleConvK, kHcDim}, 0.2f);
                    m.add_q8_0_tensor(p + "indexer.q_proj.weight", {kEmbd, kIdxHeads * kIdxDim}, ++seed);
                    m.add_q8_0_tensor(p + "indexer.k_proj.weight", {kEmbd, kIdxDim}, ++seed);
                    m.add_f32_tensor(p + "indexer.q_norm.weight", {kIdxDim}, 1.0f);
                    m.add_f32_tensor(p + "indexer.k_norm.weight", {kIdxDim}, 1.0f);
                }
                if (il < 3) {
                    m.add_q8_0_tensor(p + "attn_qkv_gate.weight", {kEmbd, kConvDim + kDInner}, ++seed);
                    m.add_q8_0_tensor(p + "ssm_beta_alpha.weight", {kEmbd, 2 * kVHeads}, ++seed);
                    m.add_f32_tensor(p + "ssm_conv1d.weight", {kConv, kConvDim}, 0.15f);
                    m.add_f32_tensor(p + "ssm_dt.bias", {kVHeads}, 0.0f);
                    m.add_f32_tensor(p + "ssm_a", {kVHeads}, -0.4f);
                    m.add_f32_tensor(p + "ssm_norm.weight", {kSDim}, 1.0f);
                    m.add_q8_0_tensor(p + "ssm_out.weight", {kDInner, kEmbd}, ++seed);
                } else {
                    m.add_q8_0_tensor(p + "attn_q.weight", {kEmbd, 2 * kHead * kDim}, ++seed);
                    m.add_q8_0_tensor(p + "attn_k.weight", {kEmbd, kKv * kDim}, ++seed);
                    m.add_q8_0_tensor(p + "attn_v.weight", {kEmbd, kKv * kDim}, ++seed);
                    m.add_f32_tensor(p + "attn_q_norm.weight", {kDim}, 1.0f);
                    m.add_f32_tensor(p + "attn_k_norm.weight", {kDim}, 1.0f);
                    m.add_q8_0_tensor(p + "attn_output.weight", {kHead * kDim, kEmbd}, ++seed);
                }
                m.add_f32_tensor(p + "ffn_gate_inp.weight", {kEmbd, kExp}, 0.02f);
                m.add_f32_tensor(p + "ffn_gate_inp_shexp.weight", {kEmbd}, 0.02f);
                m.add_q8_0_tensor(p + "ffn_gate_shexp.weight", {kEmbd, kFfSh}, ++seed);
                m.add_q8_0_tensor(p + "ffn_up_shexp.weight", {kEmbd, kFfSh}, ++seed);
                m.add_q8_0_tensor(p + "ffn_down_shexp.weight", {kFfSh, kEmbd}, ++seed);
                m.add_q8_0_tensor(p + "ffn_gate_up_exps.weight", {kEmbd, 2 * kFfExp, kExp}, ++seed);
                m.add_q8_0_tensor(p + "ffn_down_exps.weight", {kFfExp, kEmbd, kExp}, ++seed);
            }
            const std::string mp = "blk." + std::to_string(kTrunk) + ".";
            m.add_q8_0_tensor(mp + "nextn.eh_proj.weight", {2 * kEmbd, kEmbd}, ++seed);
            m.add_f32_tensor(mp + "nextn.enorm.weight", {kEmbd}, 1.0f);
            m.add_f32_tensor(mp + "nextn.hnorm.weight", {kHcDim}, 1.0f);
            m.add_f32_tensor(mp + "nextn.hc_head_norm.weight", {kHcDim}, 1.0f);
            m.add_q8_0_tensor(mp + "nextn.hc_head_down.weight", {kHcDim, kHcLr}, ++seed);
            m.add_q8_0_tensor(mp + "nextn.hc_head_up.weight", {kHcLr, kHcDim}, ++seed);
            m.write(q4_gdn_ckpt_path);
        }

        constexpr int kCkpt = 2048;
        constexpr int kSuffix = 64;
        constexpr int kPrompt = kCkpt + kSuffix;
        std::vector<int32_t> prompt((size_t) kPrompt);
        for (int i = 0; i < kPrompt; ++i) prompt[(size_t) i] = (i * 17 + 5) % (int) kVocab;

        auto run_case = [&](const char* ro_val, const char* label, std::vector<float>& out_end_logits) {
            bool ok = false;
            try {
                ScopedEnv env_ro("STRATA_POLY_GDN_RO_VERIFY", ro_val);
                Options o;
                o.model = q4_gdn_ckpt_path.string();
                o.max_context = 2560;
                o.prompt_batch = 512;
                o.graphs = true;
                o.kv_grow = false;
                o.kv_format = KvFmt::kQ8_0;
                auto eng = Engine::open(o);
                constexpr size_t kPleHist = (size_t) (kPleConvK - 1) * kPleNgram;
                constexpr size_t kExpectedRecFloats =
                    size_t(3) * (size_t(3) * kConvDim + (size_t) kVHeads * kSDim * kSDim) + kPleHist * kHcDim;
                constexpr size_t kExpectedStateFloats = kExpectedRecFloats + kHcDim;  // +1 draft_h_floats() for kNextn=1
                constexpr size_t kExpectedExtraBytes =
                    (size_t) (kPleNgram - 1) * sizeof(int32_t) + size_t(4 - 1) * kIdxDim * sizeof(float);
                constexpr size_t kExpectedStateBytes = kExpectedStateFloats * sizeof(float) + kExpectedExtraBytes;
                const bool layout_ok = eng->state_bytes() == kExpectedStateBytes &&
                                       eng->raw_state_bytes() == kExpectedStateBytes &&
                                       eng->row_format_tag().empty();

                std::vector<uint8_t> ckpt_state(eng->state_bytes(), 0);
                std::vector<uint8_t> ckpt_rows((size_t) kCkpt * eng->row_bytes(), 0);
                Engine::Mark mark{kCkpt, ckpt_state.data()};
                const bool read_ok = eng->read(prompt.data(), kPrompt - 1, &mark, 1);
                eng->end_read();
                eng->save_rows(0, kCkpt, ckpt_rows.data());
                eng->eval(&prompt[(size_t) (kPrompt - 1)], 1, true);

                std::vector<int32_t> ref_toks;
                int32_t cur = most_likely(eng->logits(), eng->n_vocab());
                ref_toks.push_back(cur);
                std::vector<float> ref_mid_logits;
                for (int s = 0; s < 4; ++s) {
                    const int32_t w[3] = {cur, (cur + 7) % (int) kVocab, (cur + 13) % (int) kVocab};
                    eng->window(w, 3);
                    const int32_t next0 = most_likely(eng->logits_of(0), eng->n_vocab());
                    const int keep_n = (s % 2 == 0) ? 1 : 2;
                    const float* kept_lg = eng->logits_of(keep_n - 1);
                    const int32_t next_tok = (keep_n == 2) ? most_likely(kept_lg, eng->n_vocab()) : next0;
                    if (s == 3) ref_mid_logits.assign(kept_lg, kept_lg + eng->n_vocab());
                    eng->keep(keep_n);
                    cur = next_tok;
                    ref_toks.push_back(cur);
                }

                const int64_t mid_pos = eng->pos();
                std::vector<uint8_t> mid_state(eng->state_bytes(), 0);
                std::vector<uint8_t> mid_rows((size_t) mid_pos * eng->row_bytes(), 0);
                eng->save_state(mid_state.data());
                eng->save_rows(0, mid_pos, mid_rows.data());

                std::vector<int32_t> post_mid_toks;
                int32_t post_cur = cur;
                for (int s = 0; s < 4; ++s) {
                    eng->eval(&post_cur, 1, true);
                    post_cur = most_likely(eng->logits(), eng->n_vocab());
                    post_mid_toks.push_back(post_cur);
                }
                const std::vector<float> ref_post_mid_logits(eng->logits(), eng->logits() + eng->n_vocab());
                out_end_logits = ref_post_mid_logits;

                // Recovery A: restore from 2048-token read() checkpoint (save_run/save_slots), replay suffix + 4 steps
                eng->reset();
                eng->load_rows(ckpt_rows.data(), 0, kCkpt, 0, kCkpt);
                eng->load_state(ckpt_state.data(), kCkpt);
                const bool suffix_ok = eng->read(prompt.data() + kCkpt, kSuffix - 1);
                eng->end_read();
                eng->eval(&prompt[(size_t) (kPrompt - 1)], 1, true);
                std::vector<int32_t> ckpt_toks;
                int32_t c_cur = most_likely(eng->logits(), eng->n_vocab());
                ckpt_toks.push_back(c_cur);
                std::vector<float> ckpt_mid_logits;
                for (int s = 0; s < 4; ++s) {
                    const int32_t w[3] = {c_cur, (c_cur + 7) % (int) kVocab, (c_cur + 13) % (int) kVocab};
                    eng->window(w, 3);
                    const int32_t next0 = most_likely(eng->logits_of(0), eng->n_vocab());
                    const int keep_n = (s % 2 == 0) ? 1 : 2;
                    const float* kept_lg = eng->logits_of(keep_n - 1);
                    const int32_t next_tok = (keep_n == 2) ? most_likely(kept_lg, eng->n_vocab()) : next0;
                    if (s == 3) ckpt_mid_logits.assign(kept_lg, kept_lg + eng->n_vocab());
                    eng->keep(keep_n);
                    c_cur = next_tok;
                    ckpt_toks.push_back(c_cur);
                }
                double ckpt_md = 0.0;
                for (int v = 0; v < eng->n_vocab(); ++v)
                    ckpt_md = std::max(ckpt_md, std::fabs((double) ckpt_mid_logits[(size_t) v] - (double) ref_mid_logits[(size_t) v]));

                // Recovery B: restore from post-speculative save_state(), replay 4 eval steps -> exact match
                eng->reset();
                eng->load_rows(mid_rows.data(), 0, mid_pos, 0, mid_pos);
                eng->load_state(mid_state.data(), mid_pos);
                std::vector<int32_t> mid_toks;
                int32_t m_cur = cur;
                for (int s = 0; s < 4; ++s) {
                    eng->eval(&m_cur, 1, true);
                    m_cur = most_likely(eng->logits(), eng->n_vocab());
                    mid_toks.push_back(m_cur);
                }
                double mid_md = 0.0;
                for (int v = 0; v < eng->n_vocab(); ++v)
                    mid_md = std::max(mid_md, std::fabs((double) eng->logits()[v] - (double) ref_post_mid_logits[(size_t) v]));

                ok = layout_ok && read_ok && suffix_ok && ckpt_toks == ref_toks && mid_toks == post_mid_toks &&
                     std::isfinite(ckpt_md) && ckpt_md < 1e-3 && std::isfinite(mid_md) && mid_md < 1e-4 &&
                     cudaGetLastError() == cudaSuccess;
                if (!ok) {
                    std::fprintf(stderr,
                                 "  Qwen4 unsplit GDN ckpt (%s) failed: layout=%d (state=%zu raw=%zu exp=%zu tag='%s') "
                                 "read=%d suf=%d ckpt_tok=%d mid_tok=%d ckpt_md=%g mid_md=%g\n",
                                 label, layout_ok ? 1 : 0, eng->state_bytes(), eng->raw_state_bytes(),
                                 kExpectedStateBytes, eng->row_format_tag().c_str(), read_ok ? 1 : 0,
                                 suffix_ok ? 1 : 0, ckpt_toks == ref_toks ? 1 : 0,
                                 mid_toks == post_mid_toks ? 1 : 0, ckpt_md, mid_md);
                }
            } catch (const std::exception& e) {
                std::fprintf(stderr, "  Qwen4 unsplit GDN ckpt (%s) threw: %s\n", label, e.what());
            }
            expect(ok, label);
        };

        std::vector<float> logits_ro_on, logits_ro_off;
        run_case("1", "Qwen4 unsplit GDN state_: 2048-tok read() checkpoint + save/load_state parity (RO_VERIFY=1)", logits_ro_on);
        run_case("0", "Qwen4 unsplit GDN state_: 2048-tok read() checkpoint + save/load_state parity (RO_VERIFY=0)", logits_ro_off);
        double cross_md = 0.0;
        bool cross_ok = !logits_ro_on.empty() && logits_ro_on.size() == logits_ro_off.size();
        if (cross_ok) {
            for (size_t v = 0; v < logits_ro_on.size(); ++v)
                cross_md = std::max(cross_md, std::fabs((double) logits_ro_on[v] - (double) logits_ro_off[v]));
            cross_ok = std::isfinite(cross_md) && cross_md < 1e-3;
        }
        if (!cross_ok) std::fprintf(stderr, "  Qwen4 RO_VERIFY=1 vs 0 cross parity failed: md=%g\n", cross_md);
        expect(cross_ok, "Qwen4 unsplit GDN state_: RO_VERIFY=1 vs RO_VERIFY=0 end-to-end logits parity");
    }

    // 23. Engine::run() -> draft_input() host staging buffer (h_r_) synchronization:
    //     Verify window(8)->keep(4), window(5)->keep(4), window(8)->keep(7) (all exercising from < n
    //     recurrent rollback replay via run() immediately followed by draft_rows() -> draft_input()),
    //     and eval(tokens, 4, false) after draft() (first=1 shift in draft_rows()) match step-by-step
    //     AR eval(..., true) for both graphs=false and graphs=true.
    {
        const fs::path q35_hr_path = tmp.path / "qwen35_keep_replay_hr.gguf";
        write_synthetic_qwen35_draft(q35_hr_path);
        const std::vector<int32_t> prefix = {3, 19, 41, 73};
        const std::vector<int32_t> probes = {5, 27, 61, 103};

        for (bool graphs : {false, true}) {
            bool all_ok = true;
            try {
                ScopedEnv no_cap("STRATA_GPU_EXPERTS", nullptr);
                Options o;
                o.model = q35_hr_path.string();
                o.max_context = 256;
                o.prompt_batch = 64;
                o.window = 8;
                o.threads = 2;
                o.draft = true;
                o.graphs = graphs;
                o.kv_grow = false;
                o.gpu_experts = true;
                o.freeze_experts = true;
                o.cpu_share = 0.0f;

                auto eng = Engine::open(o);
                if (!eng->drafts() || eng->state_bytes() == 0) {
                    all_ok = false;
                } else {
                    struct HrSnap {
                        std::vector<uint8_t> state;
                        std::vector<std::vector<float>> logits;
                        std::vector<int32_t> picks;
                        int32_t draft_tok = -1;
                    };
                    auto capture = [&]() -> HrSnap {
                        HrSnap s;
                        s.state.resize(eng->state_bytes());
                        if (!s.state.empty()) eng->save_state(s.state.data());
                        for (int32_t tok : probes) {
                            eng->eval(&tok, 1, true);
                            std::vector<float> lg(eng->logits(), eng->logits() + eng->n_vocab());
                            s.picks.push_back((int32_t) most_likely(lg.data(), eng->n_vocab()));
                            s.logits.push_back(std::move(lg));
                        }
                        float prob = 0.f;
                        s.draft_tok = eng->draft(s.picks.back(), 0, &prob);
                        return s;
                    };
                    auto run_ar = [&](const std::vector<int32_t>& body) -> HrSnap {
                        eng->bind(0);
                        eng->reset();
                        eng->eval(prefix.data(), (int) prefix.size(), true);
                        for (int32_t tok : body) eng->eval(&tok, 1, true);
                        return capture();
                    };
                    auto check_snap = [&](const char* name, const HrSnap& ref, const HrSnap& got) {
                        float max_st = 0.f, max_lg = 0.f;
                        const size_t nf = ref.state.size() / sizeof(float);
                        for (size_t i = 0; i < nf; ++i) {
                            float fa = 0.f, fb = 0.f;
                            std::memcpy(&fa, ref.state.data() + i * sizeof(float), sizeof(float));
                            std::memcpy(&fb, got.state.data() + i * sizeof(float), sizeof(float));
                            if (!std::isfinite(fa) || !std::isfinite(fb)) { max_st = INFINITY; break; }
                            max_st = std::max(max_st, std::fabs(fa - fb));
                        }
                        for (size_t p = 0; p < ref.logits.size(); ++p) {
                            for (size_t i = 0; i < ref.logits[p].size(); ++i) {
                                if (!std::isfinite(ref.logits[p][i]) || !std::isfinite(got.logits[p][i])) { max_lg = INFINITY; break; }
                                max_lg = std::max(max_lg, std::fabs(ref.logits[p][i] - got.logits[p][i]));
                            }
                        }
                        const bool ok = std::isfinite(max_st) && max_st <= 1e-2f &&
                                        std::isfinite(max_lg) && max_lg <= 2e-2f &&
                                        got.picks == ref.picks && got.draft_tok == ref.draft_tok;
                        if (!ok) {
                            std::fprintf(stderr,
                                         "  run() h_r_ sync (%s, graphs=%d): state=%g logit=%g picks=%d draft=%d\n",
                                         name, (int) graphs, max_st, max_lg,
                                         got.picks == ref.picks ? 1 : 0, got.draft_tok == ref.draft_tok ? 1 : 0);
                            all_ok = false;
                        }
                    };
                    const int nv = eng->n_vocab();
                    auto test_win = [&](const char* name, int wlen, int klen, int rounds, bool prime) {
                        std::vector<int32_t> body;
                        std::vector<std::vector<int32_t>> wins((size_t) rounds);
                        for (int r = 0; r < rounds; ++r) {
                            wins[(size_t) r].resize((size_t) wlen);
                            for (int i = 0; i < wlen; ++i)
                                wins[(size_t) r][(size_t) i] = (int32_t) ((r * 29 + i * 17 + 7) % nv);
                            for (int i = 0; i < klen; ++i) body.push_back(wins[(size_t) r][(size_t) i]);
                        }
                        const HrSnap ref = run_ar(body);
                        eng->bind(0);
                        eng->reset();
                        eng->eval(prefix.data(), (int) prefix.size(), true);
                        for (int r = 0; r < rounds; ++r) {
                            if (prime) {
                                float prob = 0.f;
                                (void) eng->draft(wins[(size_t) r][0], 0, &prob);
                            }
                            eng->window(wins[(size_t) r].data(), wlen);
                            eng->keep(klen);
                        }
                        check_snap(name, ref, capture());
                    };
                    for (bool prime : {false, true}) {
                        test_win(prime ? "win8->keep4 prime=1" : "win8->keep4 prime=0", 8, 4, 3, prime);
                        test_win(prime ? "win5->keep4 prime=1" : "win5->keep4 prime=0", 5, 4, 3, prime);
                        test_win(prime ? "win8->keep7 prime=1" : "win8->keep7 prime=0", 8, 7, 2, prime);
                        std::vector<int32_t> body;
                        std::vector<std::vector<int32_t>> chunks(3);
                        for (int r = 0; r < 3; ++r) {
                            chunks[(size_t) r].resize(4);
                            for (int i = 0; i < 4; ++i)
                                chunks[(size_t) r][(size_t) i] = (int32_t) ((r * 31 + i * 19 + 11) % nv);
                            body.insert(body.end(), chunks[(size_t) r].begin(), chunks[(size_t) r].end());
                        }
                        const HrSnap ref = run_ar(body);
                        eng->bind(0);
                        eng->reset();
                        eng->eval(prefix.data(), (int) prefix.size(), true);
                        for (int r = 0; r < 3; ++r) {
                            if (prime) {
                                float prob = 0.f;
                                (void) eng->draft(chunks[(size_t) r][0], 0, &prob);
                            }
                            eng->eval(chunks[(size_t) r].data(), 4, false);
                        }
                        check_snap(prime ? "eval(4,false) prime=1" : "eval(4,false) prime=0", ref, capture());
                    }
                    all_ok = all_ok && cudaGetLastError() == cudaSuccess;
                }
            } catch (const std::exception& e) {
                std::fprintf(stderr, "  run() h_r_ sync (graphs=%d) threw: %s\n", (int) graphs, e.what());
                all_ok = false;
            }
            expect(all_ok, graphs ? "poly: run()->draft_input() h_r_ sync matches AR (graphs=true)"
                                  : "poly: run()->draft_input() h_r_ sync matches AR (graphs=false)");
        }
    }

    // 24. Multi-sequence Solo bind() + RO-GDN verify isolation + drop_all_recordings() full_window_passes_ safety:
    //     Verify that with batch >= 2 on Qwen4 (s_dim=128), switching bind(0) <-> bind(1) across window() + keep()
    //     preserves exact per-sequence recurrent state and logits vs single-seq baseline in default (post-cache RO ON),
    //     explicit STRATA_POLY_GDN_RO_VERIFY=1, and rollback STRATA_POLY_GDN_RO_VERIFY=0 modes (exercising per-seq
    //     d_gdn_ro_ in commit_ro_verify()), resets singleton prefetch state on_bind(), and survives
    //     drop_all_recordings() followed by another window() + keep().
    {
        const fs::path q4_ms_path = tmp.path / "qwen4_multiseq_bind_ro.gguf";
        write_synthetic_qwen4_s128(q4_ms_path);

        const std::vector<int32_t> p0 = {3, 11, 29, 47, 5, 19};
        const std::vector<int32_t> p1 = {41, 7, 53, 13, 61, 23};
        const int32_t win0[3][4] = {
            {9, 21, 35, 49},
            {15, 27, 43, 57},
            {2, 18, 34, 50},
        };
        const int keep0[3] = {1, 2, 3};
        const int32_t win1[3][4] = {
            {44, 12, 58, 6},
            {31, 55, 8, 24},
            {60, 14, 38, 4},
        };
        const int keep1[3] = {2, 3, 1};
        const int32_t probe0 = 23;
        const int32_t probe1 = 17;
        const int32_t win0_post[4] = {25, 39, 51, 10};
        const int32_t win1_post[4] = {48, 22, 36, 1};
        const int32_t probe0_post = 31;
        const int32_t probe1_post = 59;

        auto make_opts = [&](int batch, bool graphs) {
            Options o;
            o.model = q4_ms_path.string();
            o.max_context = 256;
            o.prompt_batch = 64;
            o.window = 4;
            o.threads = 2;
            o.batch = batch;
            o.draft = false;
            o.graphs = graphs;
            o.kv_grow = false;
            o.gpu_experts = true;
            o.freeze_experts = true;
            o.cpu_share = 0.0f;
            return o;
        };

        auto max_f32_diff = [](const std::vector<float>& a, const std::vector<float>& b) -> double {
            if (a.size() != b.size() || a.empty()) return INFINITY;
            double md = 0.0;
            for (size_t i = 0; i < a.size(); ++i) {
                if (!std::isfinite(a[i]) || !std::isfinite(b[i])) return INFINITY;
                md = std::max(md, std::fabs((double) a[i] - (double) b[i]));
            }
            return md;
        };

        auto max_state_diff = [](const std::vector<uint8_t>& a, const std::vector<uint8_t>& b) -> double {
            if (a.size() != b.size() || a.empty() || (a.size() % sizeof(float)) != 0) return INFINITY;
            const size_t nf = a.size() / sizeof(float);
            double md = 0.0;
            for (size_t i = 0; i < nf; ++i) {
                float fa = 0.f, fb = 0.f;
                std::memcpy(&fa, a.data() + i * sizeof(float), sizeof(float));
                std::memcpy(&fb, b.data() + i * sizeof(float), sizeof(float));
                if (!std::isfinite(fa) || !std::isfinite(fb)) return INFINITY;
                md = std::max(md, std::fabs((double) fa - (double) fb));
            }
            return md;
        };

        struct SeqRef {
            std::vector<uint8_t> state;
            std::vector<float> logits;
            std::vector<uint8_t> post_state;
            std::vector<float> post_logits;
        };

        SeqRef ref0, ref1;
        bool refs_ok = false;
        try {
            ScopedEnv no_cap("STRATA_GPU_EXPERTS", nullptr);
            ScopedEnv env_ro("STRATA_POLY_GDN_RO_VERIFY", nullptr);
            auto ref = Engine::open(make_opts(0, false));
            const int V = ref->n_vocab();
            auto run_ref = [&](const std::vector<int32_t>& prompt, const int32_t wins[3][4], const int keeps[3],
                               int32_t probe, const int32_t post_win[4], int post_keep, int32_t post_probe) -> SeqRef {
                SeqRef out;
                ref->bind(0);
                ref->reset();
                ref->eval(prompt.data(), (int) prompt.size(), false);
                for (int r = 0; r < 3; ++r) {
                    ref->window(wins[r], 4);
                    ref->keep(keeps[r]);
                }
                out.state.resize(ref->state_bytes());
                ref->save_state(out.state.data());
                ref->eval(&probe, 1, true);
                out.logits.assign(ref->logits(), ref->logits() + V);
                ref->window(post_win, 4);
                ref->keep(post_keep);
                out.post_state.resize(ref->state_bytes());
                ref->save_state(out.post_state.data());
                ref->eval(&post_probe, 1, true);
                out.post_logits.assign(ref->logits(), ref->logits() + V);
                return out;
            };
            ref0 = run_ref(p0, win0, keep0, probe0, win0_post, 2, probe0_post);
            ref1 = run_ref(p1, win1, keep1, probe1, win1_post, 3, probe1_post);
            const double logit_sep = max_f32_diff(ref0.logits, ref1.logits);
            const double state_sep = max_state_diff(ref0.state, ref1.state);
            refs_ok = std::isfinite(logit_sep) && logit_sep > 1e-2 && std::isfinite(state_sep) && state_sep > 1e-2 &&
                      cudaGetLastError() == cudaSuccess;
            if (!refs_ok) {
                std::fprintf(stderr, "  qwen4 multiseq bind ref sep too small: logit=%g state=%g\n",
                             logit_sep, state_sep);
            }
        } catch (const std::exception& e) {
            std::fprintf(stderr, "  qwen4 multiseq bind ref threw: %s\n", e.what());
        }

        auto run_multiseq_case = [&](const char* ro_env, const char* label) {
            bool ok = false;
            try {
                ScopedEnv no_cap("STRATA_GPU_EXPERTS", nullptr);
                ScopedEnv env_ro("STRATA_POLY_GDN_RO_VERIFY", ro_env);
                auto eng = Engine::open(make_opts(2, true));
                const int V = eng->n_vocab();
                const bool ro_off = (ro_env != nullptr && ro_env[0] == '0');
                const bool ro_sup = MultiSeqBindTestAccess::ro_verify_supported(*eng);
                const bool ro_act = MultiSeqBindTestAccess::ro_verify_active(*eng, 4);
#if defined(STRATA_GPU_METAL)
                const bool ro_explicit = (ro_env != nullptr && ro_env[0] == '1');
                const bool ro_gate_ok = ro_explicit ? (ro_sup && ro_act) : (ro_off ? (!ro_sup && !ro_act) : true);
#else
                const bool ro_gate_ok = ro_off ? (!ro_sup && !ro_act) : (ro_sup && ro_act);
#endif
                bool bind_hook_ok = true;
                if (auto* q4 = dynamic_cast<Qwen4*>(eng.get())) {
                    eng->bind(0);
                    MultiSeqBindTestAccess::set_prefetched_il(*q4, 1);
                    eng->bind(1);
                    bind_hook_ok = (MultiSeqBindTestAccess::prefetched_il(*q4) == -1);
                }

                eng->bind(0);
                eng->reset();
                eng->eval(p0.data(), (int) p0.size(), false);

                eng->bind(1);
                eng->reset();
                eng->eval(p1.data(), (int) p1.size(), false);

                for (int r = 0; r < 3; ++r) {
                    eng->bind(0);
                    eng->window(win0[r], 4);
                    eng->keep(keep0[r]);

                    eng->bind(1);
                    eng->window(win1[r], 4);
                    eng->keep(keep1[r]);
                }

                eng->bind(0);
                std::vector<uint8_t> st0(eng->state_bytes());
                eng->save_state(st0.data());
                eng->eval(&probe0, 1, true);
                std::vector<float> lg0(eng->logits(), eng->logits() + V);

                eng->bind(1);
                std::vector<uint8_t> st1(eng->state_bytes());
                eng->save_state(st1.data());
                eng->eval(&probe1, 1, true);
                std::vector<float> lg1(eng->logits(), eng->logits() + V);

                // Drop all recordings while bound_ == 1 and seq 0 is parked, then replay window() + keep() on both.
                MultiSeqBindTestAccess::drop_all_recordings(*eng);
#if !defined(STRATA_GPU_METAL)
                const bool dropped_ok = MultiSeqBindTestAccess::full_window_passes_cleared(*eng);
#else
                const bool dropped_ok = true;
#endif
                eng->bind(0);
                eng->window(win0_post, 4);
                eng->keep(2);
                std::vector<uint8_t> post_st0(eng->state_bytes());
                eng->save_state(post_st0.data());
                eng->eval(&probe0_post, 1, true);
                std::vector<float> post_lg0(eng->logits(), eng->logits() + V);

                eng->bind(1);
                eng->window(win1_post, 4);
                eng->keep(3);
                std::vector<uint8_t> post_st1(eng->state_bytes());
                eng->save_state(post_st1.data());
                eng->eval(&probe1_post, 1, true);
                std::vector<float> post_lg1(eng->logits(), eng->logits() + V);

                const double sd0 = max_state_diff(st0, ref0.state);
                const double ld0 = max_f32_diff(lg0, ref0.logits);
                const double sd1 = max_state_diff(st1, ref1.state);
                const double ld1 = max_f32_diff(lg1, ref1.logits);
                const double psd0 = max_state_diff(post_st0, ref0.post_state);
                const double pld0 = max_f32_diff(post_lg0, ref0.post_logits);
                const double psd1 = max_state_diff(post_st1, ref1.post_state);
                const double pld1 = max_f32_diff(post_lg1, ref1.post_logits);

                ok = refs_ok && ro_gate_ok && bind_hook_ok && dropped_ok && eng->sequences() == 3 &&
                     sd0 < 1e-3 && ld0 < 1e-3 && sd1 < 1e-3 && ld1 < 1e-3 &&
                     psd0 < 1e-3 && pld0 < 1e-3 && psd1 < 1e-3 && pld1 < 1e-3 &&
                     cudaGetLastError() == cudaSuccess;
                if (!ok) {
                    std::fprintf(stderr,
                                 "  %s failed: refs=%d ro_gate=%d(sup=%d,act=%d) bind=%d drop=%d "
                                 "s0=(%g,%g) s1=(%g,%g) post0=(%g,%g) post1=(%g,%g)\n",
                                 label, (int) refs_ok, (int) ro_gate_ok, (int) ro_sup, (int) ro_act,
                                 (int) bind_hook_ok, (int) dropped_ok, sd0, ld0, sd1, ld1, psd0, pld0, psd1, pld1);
                }
            } catch (const std::exception& e) {
                std::fprintf(stderr, "  %s threw: %s\n", label, e.what());
            }
            expect(ok, label);
        };

        run_multiseq_case(nullptr, "Qwen4 multiseq bind(0/1) window+keep + drop_all_recordings parity (default)");
        run_multiseq_case("1", "Qwen4 multiseq bind(0/1) window+keep + drop_all_recordings parity (STRATA_POLY_GDN_RO_VERIFY=1)");
        run_multiseq_case("0", "Qwen4 multiseq bind(0/1) window+keep + drop_all_recordings parity (STRATA_POLY_GDN_RO_VERIFY=0)");
    }

    // 25. Qwen4 --batch > 0 Post-Cache Multi-Seq Read-Only GDN Verify + Tree Verify:
    //     (a) Solo (bound_ == 0) window() + keep() parity with RO verify active vs STRATA_POLY_GDN_RO_VERIFY=0 (< 1e-4);
    //     (b) Interleaved multi-slot RO verify isolation: bind(0) -> bind(1) -> step({0,1}) -> bind(0) RO window+keep ->
    //         bind(1) RO window+keep -> verify BOTH seq 0 & seq 1 have ro_verify_active() == true, match single-seq
    //         references (< 1e-4), and commit_ro_verify() rejects invalid out-of-range bound_;
    //     (c) Post-cache partial-VRAM admission (!all_cached() via STRATA_GPU_EXPERTS=2) skips RO verify on all slots by
    //         default (0 experts evicted, baseline snap_places_ preserved) and honors STRATA_POLY_GDN_RO_VERIFY=1 force
    //         when headroom clears reserve_mib_ + post_cache_vram_breakdown();
    //     (d) Tree verify (tree_verify_supported / tree_verify_active on bound_==0 & bound_==1 / df2->tree_mode sync +
    //         branching window(tree) + keep(path) with per-seq KV compaction + zero-thrash draft_batch_df2() round-trip
    //         + !all_cached() skip and tree_mode cleanup).
    {
        ScopedEnv no_cap("STRATA_GPU_EXPERTS", nullptr);
        constexpr uint32_t kTrunk = 4, kNextn = 1, kAll = kTrunk + kNextn;
        constexpr uint32_t kEmbd = 512, kVocab = 256, kHc = 4, kHcDim = kHc * kEmbd, kHcLr = 256;
        constexpr uint32_t kExp = 4, kUsed = 2, kFfExp = 256, kFfSh = 256;
        constexpr uint32_t kHead = 4, kKv = 1, kDim = 64, kRot = 64;
        constexpr uint32_t kSDim = 128, kKHeads = 1, kVHeads = 2, kDInner = 256, kConv = 4;
        constexpr uint32_t kConvDim = 2 * kKHeads * kSDim + kDInner;
        constexpr uint32_t kIdxHeads = 2, kIdxDim = 128, kIdxTopK = 64;
        constexpr uint32_t kPleNgram = 3, kPlePerGram = 2, kPleConvK = 4, kPleHeadDim = 128, kPleRows = 64;

        const fs::path q4_batch_ro_path = tmp.path / "qwen4_batch_solo_ro.gguf";
        {
            GgufBuilder m;
            m.add_str("general.architecture", "qwen4exp");
            m.add_u32("qwen4exp.block_count", kAll);
            m.add_u32("qwen4exp.nextn_predict_layers", kNextn);
            m.add_u32("qwen4exp.embedding_length", kEmbd);
            m.add_u32("qwen4exp.vocab_size", kVocab);
            m.add_f32("qwen4exp.attention.layer_norm_rms_epsilon", 1e-6f);
            m.add_u32("qwen4exp.expert_count", kExp);
            m.add_u32("qwen4exp.expert_used_count", kUsed);
            m.add_u32("qwen4exp.expert_feed_forward_length", kFfExp);
            m.add_u32("qwen4exp.expert_shared_feed_forward_length", kFfSh);
            m.add_u32("qwen4exp.hyper_connection.count", kHc);
            m.add_u32("qwen4exp.hyper_connection.low_rank", kHcLr);
            m.add_u32("qwen4exp.attention.head_count", kHead);
            m.add_u32("qwen4exp.attention.head_count_kv", kKv);
            m.add_u32("qwen4exp.attention.key_length", kDim);
            m.add_u32("qwen4exp.attention.value_length", kDim);
            m.add_u32("qwen4exp.rope.dimension_count", kRot);
            m.add_f32("qwen4exp.rope.freq_base", 10000000.0f);
            m.add_u32("qwen4exp.ssm.state_size", kSDim);
            m.add_u32("qwen4exp.ssm.group_count", kKHeads);
            m.add_u32("qwen4exp.ssm.time_step_rank", kVHeads);
            m.add_u32("qwen4exp.ssm.inner_size", kDInner);
            m.add_u32("qwen4exp.ssm.conv_kernel", kConv);
            m.add_u32_arr("qwen4exp.attention.recurrent_layers", {1u, 1u, 1u, 0u, 0u});
            m.add_u32_arr("qwen4exp.attention.compress_ratios", {0u, 0u, 0u, 4u, 0u});
            m.add_u32("qwen4exp.attention.indexer.head_count", kIdxHeads);
            m.add_u32("qwen4exp.attention.indexer.key_length", kIdxDim);
            m.add_u32("qwen4exp.attention.indexer.top_k", kIdxTopK);
            m.add_u32_arr("qwen4exp.ple.layers", {3u});
            m.add_u32("qwen4exp.ple.ngram_size", kPleNgram);
            m.add_u32("qwen4exp.ple.heads_per_ngram", kPlePerGram);
            m.add_u32("qwen4exp.ple.conv_kernel", kPleConvK);
            m.add_u32("qwen4exp.embedding_length_per_layer_input", kPleHeadDim);
            m.add_u32("qwen4exp.ple.eos_token_id", 0u);
            m.add_u32_arr("qwen4exp.ple.layer_multipliers", {131u, 257u, 521u});
            m.add_u32_arr("qwen4exp.ple.head_offsets", {0u, 16u, 32u, 48u});
            m.add_u32_arr("qwen4exp.ple.head_vocab_sizes", {16u, 16u, 16u, 16u});

            uint32_t seed = 9800;
            m.add_q8_0_tensor("token_embd.weight", {kEmbd, kVocab}, ++seed);
            m.add_q8_0_tensor("output.weight", {kEmbd, kVocab}, ++seed);
            m.add_f32_tensor("output_hc_norm.weight", {kHcDim}, 1.0f);
            m.add_q8_0_tensor("output_hc_down.weight", {kHcDim, kHcLr}, ++seed);
            m.add_q8_0_tensor("output_hc_up.weight", {kHcLr, kHcDim}, ++seed);
            m.add_q8_0_tensor("per_layer_token_embd.weight", {kPleHeadDim, kPleRows}, ++seed);

            for (uint32_t il = 0; il < kAll; ++il) {
                const std::string p = "blk." + std::to_string(il) + ".";
                m.add_f32_tensor(p + "hc_attn_norm.weight", {kHcDim}, 1.0f);
                m.add_q8_0_tensor(p + "hc_attn_down.weight", {kHcDim, kHcLr}, ++seed);
                m.add_q8_0_tensor(p + "hc_attn_inject.weight", {kHcDim, kHc}, ++seed);
                m.add_q8_0_tensor(p + "hc_attn_up.weight", {kHcLr, kHcDim}, ++seed);
                m.add_f32_tensor(p + "hc_ffn_norm.weight", {kHcDim}, 1.0f);
                m.add_q8_0_tensor(p + "hc_ffn_down.weight", {kHcDim, kHcLr}, ++seed);
                m.add_q8_0_tensor(p + "hc_ffn_inject.weight", {kHcDim, kHc}, ++seed);
                m.add_q8_0_tensor(p + "hc_ffn_up.weight", {kHcLr, kHcDim}, ++seed);
                if (il == 3) {
                    m.add_q8_0_tensor(p + "ple_key.weight", {kEmbd, kHcDim}, ++seed);
                    m.add_q8_0_tensor(p + "ple_value.weight", {kEmbd, kEmbd}, ++seed);
                    m.add_f32_tensor(p + "ple_norm_key.weight", {kHcDim}, 1.0f);
                    m.add_f32_tensor(p + "ple_norm_query.weight", {kHcDim}, 1.0f);
                    m.add_f32_tensor(p + "ple_norm_conv.weight", {kHcDim}, 1.0f);
                    m.add_f32_tensor(p + "ple_conv1d.weight", {kPleConvK, kHcDim}, 0.2f);
                    m.add_q8_0_tensor(p + "indexer.q_proj.weight", {kEmbd, kIdxHeads * kIdxDim}, ++seed);
                    m.add_q8_0_tensor(p + "indexer.k_proj.weight", {kEmbd, kIdxDim}, ++seed);
                    m.add_f32_tensor(p + "indexer.q_norm.weight", {kIdxDim}, 1.0f);
                    m.add_f32_tensor(p + "indexer.k_norm.weight", {kIdxDim}, 1.0f);
                }
                if (il < 3) {
                    m.add_q8_0_tensor(p + "attn_qkv_gate.weight", {kEmbd, kConvDim + kDInner}, ++seed);
                    m.add_q8_0_tensor(p + "ssm_beta_alpha.weight", {kEmbd, 2 * kVHeads}, ++seed);
                    m.add_f32_tensor(p + "ssm_conv1d.weight", {kConv, kConvDim}, 0.15f);
                    m.add_f32_tensor(p + "ssm_dt.bias", {kVHeads}, 0.0f);
                    m.add_f32_tensor(p + "ssm_a", {kVHeads}, -0.4f);
                    m.add_f32_tensor(p + "ssm_norm.weight", {kSDim}, 1.0f);
                    m.add_q8_0_tensor(p + "ssm_out.weight", {kDInner, kEmbd}, ++seed);
                } else {
                    m.add_q8_0_tensor(p + "attn_q.weight", {kEmbd, 2 * kHead * kDim}, ++seed);
                    m.add_q8_0_tensor(p + "attn_k.weight", {kEmbd, kKv * kDim}, ++seed);
                    m.add_q8_0_tensor(p + "attn_v.weight", {kEmbd, kKv * kDim}, ++seed);
                    m.add_f32_tensor(p + "attn_q_norm.weight", {kDim}, 1.0f);
                    m.add_f32_tensor(p + "attn_k_norm.weight", {kDim}, 1.0f);
                    m.add_q8_0_tensor(p + "attn_output.weight", {kHead * kDim, kEmbd}, ++seed);
                }
                m.add_f32_tensor(p + "ffn_gate_inp.weight", {kEmbd, kExp}, 0.02f);
                m.add_f32_tensor(p + "ffn_gate_inp_shexp.weight", {kEmbd}, 0.02f);
                m.add_q8_0_tensor(p + "ffn_gate_shexp.weight", {kEmbd, kFfSh}, ++seed);
                m.add_q8_0_tensor(p + "ffn_up_shexp.weight", {kEmbd, kFfSh}, ++seed);
                m.add_q8_0_tensor(p + "ffn_down_shexp.weight", {kFfSh, kEmbd}, ++seed);
                m.add_q8_0_tensor(p + "ffn_gate_up_exps.weight", {kEmbd, 2 * kFfExp, kExp}, ++seed);
                m.add_q8_0_tensor(p + "ffn_down_exps.weight", {kFfExp, kEmbd, kExp}, ++seed);
            }
            const std::string mp = "blk." + std::to_string(kTrunk) + ".";
            m.add_q8_0_tensor(mp + "nextn.eh_proj.weight", {2 * kEmbd, kEmbd}, ++seed);
            m.add_f32_tensor(mp + "nextn.enorm.weight", {kEmbd}, 1.0f);
            m.add_f32_tensor(mp + "nextn.hnorm.weight", {kHcDim}, 1.0f);
            m.add_f32_tensor(mp + "nextn.hc_head_norm.weight", {kHcDim}, 1.0f);
            m.add_q8_0_tensor(mp + "nextn.hc_head_down.weight", {kHcDim, kHcLr}, ++seed);
            m.add_q8_0_tensor(mp + "nextn.hc_head_up.weight", {kHcLr, kHcDim}, ++seed);
            m.write(q4_batch_ro_path);
        }

        auto max_abs_diff = [](const std::vector<float>& a, const std::vector<float>& b) {
            if (a.size() != b.size() || a.empty()) return std::numeric_limits<double>::infinity();
            double md = 0.0;
            for (size_t i = 0; i < a.size(); ++i) {
                if (!std::isfinite(a[i]) || !std::isfinite(b[i])) return std::numeric_limits<double>::infinity();
                md = std::max(md, std::fabs((double) a[i] - (double) b[i]));
            }
            return md;
        };

        auto run_single_seq_ref = [&](const std::vector<int32_t>& toks) {
            ScopedEnv env_ro("STRATA_POLY_GDN_RO_VERIFY", "0");
            Options o;
            o.model = q4_batch_ro_path.string();
            o.max_context = 128;
            o.prompt_batch = 32;
            o.window = 8;
            o.graphs = false;
            o.kv_grow = false;
            o.kv_format = KvFmt::kQ8_0;
            o.batch = 0;
            auto eng = Engine::open(o);
            for (size_t i = 0; i < toks.size(); ++i) {
                eng->eval(&toks[i], 1, i + 1 == toks.size());
            }
            return std::vector<float>(eng->logits(), eng->logits() + eng->n_vocab());
        };

        // 25a. Solo (bound_ == 0) window() + keep() parity under --batch 2: RO verify ON vs STRATA_POLY_GDN_RO_VERIFY=0
        {
            bool ok = false;
            try {
                const std::vector<int32_t> pfx = {5, 17, 43, 91};
                const int32_t w1[5] = {11, 23, 37, 53, 71};
                const int32_t w2[4] = {19, 41, 67, 89};
                const int32_t tail = 101;
                auto run_solo_batch2 = [&](const char* ro_env, bool expect_ro_active, std::vector<float>& out) {
                    ScopedEnv env_ro("STRATA_POLY_GDN_RO_VERIFY", ro_env);
                    Options o;
                    o.model = q4_batch_ro_path.string();
                    o.max_context = 128;
                    o.prompt_batch = 32;
                    o.window = 8;
                    o.graphs = true;
                    o.kv_grow = false;
                    o.kv_format = KvFmt::kQ8_0;
                    o.batch = 2;
                    auto eng = Engine::open(o);
                    auto* q4 = dynamic_cast<Qwen4*>(eng.get());
                    if (!q4) return false;
                    eng->bind(0);
                    const bool sup_ok = Qwen4RoVerifyTestAccess::ro_verify_supported(*q4) == expect_ro_active;
                    const bool act_ok = Qwen4RoVerifyTestAccess::ro_verify_active(*q4, 5) == expect_ro_active;
                    eng->eval(pfx.data(), (int) pfx.size(), true);
                    eng->window(w1, 5);
                    eng->keep(3);
                    eng->window(w2, 4);
                    eng->keep(2);
                    eng->eval(&tail, 1, true);
                    out.assign(eng->logits(), eng->logits() + eng->n_vocab());
                    return sup_ok && act_ok && cudaGetLastError() == cudaSuccess;
                };
#if defined(STRATA_GPU_METAL)
                const char* default_ro_env = "1";
#else
                const char* default_ro_env = nullptr;
#endif
                std::vector<float> lg_on, lg_off;
                const bool on_ok = run_solo_batch2(default_ro_env, true, lg_on);
                const bool off_ok = run_solo_batch2("0", false, lg_off);
                const double md = max_abs_diff(lg_on, lg_off);
                ok = on_ok && off_ok && md < 1e-4;
                if (!ok) {
                    std::fprintf(stderr, "  Qwen4 --batch 2 solo RO verify parity failed: on=%d off=%d md=%g\n",
                                 (int) on_ok, (int) off_ok, md);
                }
            } catch (const std::exception& e) {
                std::fprintf(stderr, "  Qwen4 --batch 2 solo RO verify parity threw: %s\n", e.what());
            }
            expect(ok, "Qwen4 --batch 2: solo bound_==0 RO verify active vs STRATA_POLY_GDN_RO_VERIFY=0 parity (<1e-4)");
        }

        // 25b. Interleaved multi-slot RO verify isolation under --batch 2 (graphs=false and graphs=true):
        //      bind(0) eval -> bind(1) eval -> step({0,1}) -> bind(0) RO window+keep -> bind(1) RO window+keep ->
        //      verify ro_verify_active() is true on BOTH seq 0 and seq 1, both logits match single-seq refs (<1e-4),
        //      and commit_ro_verify() rejects invalid out-of-range bound_.
        {
            const std::vector<int32_t> s0_pfx = {3, 19, 55, 81};
            const std::vector<int32_t> s1_pfx = {12, 44, 77, 131, 203};
            const int32_t step_toks[2] = {29, 63};
            const int32_t s0_win[5] = {7, 31, 61, 97, 127};
            const int32_t s1_win[4] = {15, 47, 83, 149};
            const int32_t s0_tail = 173, s1_tail = 199;

            std::vector<int32_t> s0_full = s0_pfx;
            s0_full.push_back(step_toks[0]);
            s0_full.insert(s0_full.end(), s0_win, s0_win + 3);
            s0_full.push_back(s0_tail);

            std::vector<int32_t> s1_full = s1_pfx;
            s1_full.push_back(step_toks[1]);
            s1_full.insert(s1_full.end(), s1_win, s1_win + 2);
            s1_full.push_back(s1_tail);

            const std::vector<float> ref_s0 = run_single_seq_ref(s0_full);
            const std::vector<float> ref_s1 = run_single_seq_ref(s1_full);

            for (bool graphs : {false, true}) {
                bool ok = false;
                try {
#if defined(STRATA_GPU_METAL)
                    ScopedEnv env_ro("STRATA_POLY_GDN_RO_VERIFY", "1");
#else
                    ScopedEnv env_ro("STRATA_POLY_GDN_RO_VERIFY", nullptr);
#endif
                    Options o;
                    o.model = q4_batch_ro_path.string();
                    o.max_context = 128;
                    o.prompt_batch = 32;
                    o.window = 8;
                    o.graphs = graphs;
                    o.kv_grow = false;
                    o.kv_format = KvFmt::kQ8_0;
                    o.batch = 2;
                    auto eng = Engine::open(o);
                    auto* q4 = dynamic_cast<Qwen4*>(eng.get());
                    if (!q4) throw std::runtime_error("expected Qwen4 engine");

                    eng->bind(0);
                    const bool s0_ro_on = Qwen4RoVerifyTestAccess::ro_verify_active(*q4, 5);
                    eng->eval(s0_pfx.data(), (int) s0_pfx.size(), false);

                    eng->bind(1);
                    const bool s1_ro_on = Qwen4RoVerifyTestAccess::ro_verify_active(*q4, 4);
                    const bool guard_threw = Qwen4RoVerifyTestAccess::commit_ro_verify_rejects_invalid_bound(*q4);
                    eng->eval(s1_pfx.data(), (int) s1_pfx.size(), false);

                    const int seqs[2] = {0, 1};
                    eng->step(seqs, step_toks, 2);

                    eng->bind(0);
                    const bool s0_ro_still_on = Qwen4RoVerifyTestAccess::ro_verify_active(*q4, 5);
                    eng->window(s0_win, 5);
                    eng->keep(3);

                    eng->bind(1);
                    const bool s1_ro_still_on = Qwen4RoVerifyTestAccess::ro_verify_active(*q4, 4);
                    eng->window(s1_win, 4);
                    eng->keep(2);
                    eng->eval(&s1_tail, 1, true);
                    const std::vector<float> got_s1(eng->logits(), eng->logits() + eng->n_vocab());

                    eng->bind(0);
                    eng->eval(&s0_tail, 1, true);
                    const std::vector<float> got_s0(eng->logits(), eng->logits() + eng->n_vocab());

                    const double md0 = max_abs_diff(got_s0, ref_s0);
                    const double md1 = max_abs_diff(got_s1, ref_s1);
                    ok = s0_ro_on && s0_ro_still_on && s1_ro_on && s1_ro_still_on && guard_threw &&
                         md0 < 1e-4 && md1 < 1e-4 && cudaGetLastError() == cudaSuccess;
                    if (!ok) {
                        std::fprintf(stderr,
                                     "  Qwen4 --batch 2 isolation (graphs=%d) failed: s0_ro=%d/%d s1_ro=%d/%d "
                                     "guard=%d md0=%g md1=%g\n",
                                     (int) graphs, (int) s0_ro_on, (int) s0_ro_still_on, (int) s1_ro_on,
                                     (int) s1_ro_still_on, (int) guard_threw, md0, md1);
                    }
                } catch (const std::exception& e) {
                    std::fprintf(stderr, "  Qwen4 --batch 2 isolation (graphs=%d) threw: %s\n", (int) graphs, e.what());
                }
                expect(ok, graphs
                               ? "Qwen4 --batch 2: interleaved seq-0/seq-1 RO verify + step isolation (graphs=true, <1e-4)"
                               : "Qwen4 --batch 2: interleaved seq-0/seq-1 RO verify + step isolation (graphs=false, <1e-4)");
            }
        }

#if !defined(STRATA_GPU_METAL)
        // 25c. Post-cache partial-VRAM admission (!all_cached() via STRATA_GPU_EXPERTS=2) under --batch 2:
        //      default skips RO verify on all slots (0 experts evicted, baseline snap_places_ preserved even with
        //      --batch-mtp off); STRATA_POLY_GDN_RO_VERIFY=1 forces on all slots when headroom clears reserve_mib_
        //      + post_cache_vram_breakdown().
        {
            bool ok_skip = false;
            bool ok_force = false;
            try {
                ScopedEnv cap("STRATA_GPU_EXPERTS", "2");
                {
                    ScopedEnv env_ro("STRATA_POLY_GDN_RO_VERIFY", nullptr);
                    Options o;
                    o.model = q4_batch_ro_path.string();
                    o.max_context = 128;
                    o.prompt_batch = 32;
                    o.window = 8;
                    o.graphs = false;
                    o.kv_grow = false;
                    o.kv_format = KvFmt::kQ8_0;
                    o.batch = 2;
                    o.batch_mtp_mode = BatchMtpMode::kOff;
                    o.batch_mtp = false;
                    auto eng = Engine::open(o);
                    auto* q4 = dynamic_cast<Qwen4*>(eng.get());
                    if (q4) {
                        eng->bind(0);
                        const bool b0_off = !Qwen4RoVerifyTestAccess::ro_verify_active(*q4, 4);
                        eng->bind(1);
                        const bool b1_off = !Qwen4RoVerifyTestAccess::ro_verify_active(*q4, 4);
                        const int sp = Qwen4RoVerifyTestAccess::snap_places(*q4);
                        ok_skip = !Qwen4RoVerifyTestAccess::all_cached(*q4) &&
                                  !Qwen4RoVerifyTestAccess::has_d_gdn_ro(*q4) &&
                                  b0_off && b1_off && sp == kSnapPlaces;
                        if (!ok_skip) {
                            std::fprintf(stderr,
                                         "  Qwen4 --batch 2 partial skip failed: cached=%d gdn_ro=%d b0_off=%d b1_off=%d snap_places=%d\n",
                                         (int) Qwen4RoVerifyTestAccess::all_cached(*q4),
                                         (int) Qwen4RoVerifyTestAccess::has_d_gdn_ro(*q4),
                                         (int) b0_off, (int) b1_off, sp);
                        }
                    }
                }
                {
                    ScopedEnv env_ro("STRATA_POLY_GDN_RO_VERIFY", "1");
                    Options o;
                    o.model = q4_batch_ro_path.string();
                    o.max_context = 128;
                    o.prompt_batch = 32;
                    o.window = 8;
                    o.graphs = false;
                    o.kv_grow = false;
                    o.kv_format = KvFmt::kQ8_0;
                    o.batch = 2;
                    auto eng = Engine::open(o);
                    auto* q4 = dynamic_cast<Qwen4*>(eng.get());
                    if (q4) {
                        size_t free_b = 0, total_b = 0;
                        const size_t need_margin = Qwen4RoVerifyTestAccess::forced_ro_reserve_margin(*q4) + (size_t(64) << 20);
                        const bool has_headroom =
                            cudaMemGetInfo(&free_b, &total_b) == cudaSuccess && free_b >= need_margin;
                        eng->bind(0);
                        const bool b0_ok = !has_headroom ||
                                           (Qwen4RoVerifyTestAccess::has_d_gdn_ro(*q4) &&
                                            Qwen4RoVerifyTestAccess::ro_verify_active(*q4, 4));
                        eng->bind(1);
                        const bool b1_ok = !has_headroom || Qwen4RoVerifyTestAccess::ro_verify_active(*q4, 4);
                        ok_force = !Qwen4RoVerifyTestAccess::all_cached(*q4) && b0_ok && b1_ok;
                    }
                }
            } catch (const std::exception& e) {
                std::fprintf(stderr, "  Qwen4 --batch 2 partial-VRAM admission threw: %s\n", e.what());
            }
            expect(ok_skip, "Qwen4 --batch 2: !all_cached() skips post-cache RO verify on all slots and keeps baseline snap_places_");
            expect(ok_force, "Qwen4 --batch 2: !all_cached() honors STRATA_POLY_GDN_RO_VERIFY=1 across seq 0 and seq 1");
        }
#endif

#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
        // 25d. Tree Verify + DFlash2 tree_mode sync under --batch 2:
        //      - all_cached() + STRATA_POLY_TREE=1: tree_verify_supported/active true on BOTH bound_==0 and bound_==1,
        //        df2->tree_mode() true, branching non-linear window(tree)+keep(path) with per-seq KV compaction
        //        matches single-seq references on BOTH seq 0 and seq 1 (<1e-4), commit_ro_verify_tree() rejects
        //        invalid out-of-range bound_, and solo->draft_batch_df2()->solo preserves df2->tree_mode() cleanly;
        //      - !all_cached() + STRATA_POLY_TREE=1: post-cache skip leaves tree_verify_supported/active false on all
        //        slots AND resets df2->tree_mode() to false cleanly in on_loaded().
        {
            const fs::path df2_dir = tmp.path / "qwen4_batch_solo_df2";
            fs::create_directories(df2_dir);
            {
                auto f32_to_bf16 = [](float f) -> uint16_t {
                    uint32_t u = 0;
                    std::memcpy(&u, &f, 4);
                    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t) ((u >> 16) | 64u);
                    return (uint16_t) ((u + (0x7fffu + ((u >> 16) & 1u))) >> 16);
                };
                struct StT {
                    std::string name;
                    std::vector<int64_t> shape;
                    std::vector<uint16_t> bf16;
                };
                std::vector<StT> tensors;
                uint64_t rng_s = 0x51a7beef12345678ull;
                auto next_u = [&]() -> float {
                    uint64_t z = (rng_s += 0x9e3779b97f4a7c15ull);
                    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
                    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
                    z ^= (z >> 31);
                    return (float) ((z >> 40) * (1.0 / 16777216.0));
                };
                auto add_t = [&](const std::string& name, std::vector<int64_t> shape, float scale, float bias = 0.0f) {
                    int64_t n = 1;
                    for (int64_t d : shape) n *= d;
                    StT t{name, shape, std::vector<uint16_t>((size_t) n)};
                    for (int64_t i = 0; i < n; ++i) {
                        t.bf16[(size_t) i] = f32_to_bf16(bias + (2.0f * next_u() - 1.0f) * scale);
                    }
                    tensors.push_back(std::move(t));
                };

                constexpr int N = (int) kEmbd, I = 512, NH = 4, NKV = 1, HD = 128, V = (int) kVocab, B = 8;
                constexpr int HQ = NH * HD, KV = NKV * HD, TAP_N = 2 * N, DYN_R = 2 * 2 * (N / 16), RANK = 256;
                add_t("fc.weight", {N, TAP_N}, 0.05f);
                add_t("hidden_norm.weight", {N}, 0.05f, 1.0f);
                add_t("norm.weight", {N}, 0.05f, 1.0f);
                add_t("candidate_selector.hidden_projection.weight", {RANK, N}, 0.05f);
                add_t("candidate_selector.predecessor_codebook", {V, RANK}, 0.08f);
                add_t("candidate_selector.successor_codebook", {V, RANK}, 0.08f);
                const std::string p = "layers.0.";
                add_t(p + "input_layernorm.weight", {N}, 0.05f, 1.0f);
                add_t(p + "post_attention_layernorm.weight", {N}, 0.05f, 1.0f);
                add_t(p + "self_attn.q_norm.weight", {HD}, 0.05f, 1.0f);
                add_t(p + "self_attn.k_norm.weight", {HD}, 0.05f, 1.0f);
                add_t(p + "attention_conv.base_kernel", {2, 2, N}, 0.05f, 0.5f);
                add_t(p + "mlp_conv.base_kernel", {2, 2, N}, 0.05f, 0.5f);
                add_t(p + "attention_conv.kernel_projection.weight", {DYN_R, N}, 0.05f);
                add_t(p + "mlp_conv.kernel_projection.weight", {DYN_R, N}, 0.05f);
                add_t(p + "self_attn.q_proj.weight", {HQ, N}, 0.05f);
                add_t(p + "self_attn.k_proj.weight", {KV, N}, 0.05f);
                add_t(p + "self_attn.v_proj.weight", {KV, N}, 0.05f);
                add_t(p + "self_attn.o_proj.weight", {N, HQ}, 0.05f);
                add_t(p + "mlp.gate_proj.weight", {I, N}, 0.05f);
                add_t(p + "mlp.up_proj.weight", {I, N}, 0.05f);
                add_t(p + "mlp.down_proj.weight", {N, I}, 0.05f);

                std::ostringstream hdr;
                hdr << "{";
                uint64_t off = 0;
                for (size_t i = 0; i < tensors.size(); ++i) {
                    const auto& t = tensors[i];
                    const uint64_t bytes = (uint64_t) t.bf16.size() * 2u;
                    if (i) hdr << ",";
                    hdr << "\"" << t.name << "\":{\"dtype\":\"BF16\",\"shape\":[";
                    for (size_t d = 0; d < t.shape.size(); ++d) hdr << (d ? "," : "") << t.shape[d];
                    hdr << "],\"data_offsets\":[" << off << "," << (off + bytes) << "]}";
                    off += bytes;
                }
                hdr << "}";
                std::string hs = hdr.str();
                while ((8 + hs.size()) % 8 != 0) hs.push_back(' ');
                const uint64_t hlen = (uint64_t) hs.size();
                {
                    std::ofstream sf(df2_dir / "model.safetensors", std::ios::binary);
                    sf.write(reinterpret_cast<const char*>(&hlen), 8);
                    sf.write(hs.data(), (std::streamsize) hs.size());
                    for (const auto& t : tensors) {
                        sf.write(reinterpret_cast<const char*>(t.bf16.data()),
                                 (std::streamsize) (t.bf16.size() * 2u));
                    }
                }
                {
                    std::ofstream cf(df2_dir / "config.json");
                    cf << "{\n"
                       << "  \"hidden_size\": " << N << ",\n"
                       << "  \"vocab_size\": " << V << ",\n"
                       << "  \"draft_vocab_size\": " << V << ",\n"
                       << "  \"num_hidden_layers\": 1,\n"
                       << "  \"intermediate_size\": " << I << ",\n"
                       << "  \"rms_norm_eps\": 1e-6,\n"
                       << "  \"num_attention_heads\": " << NH << ",\n"
                       << "  \"num_key_value_heads\": " << NKV << ",\n"
                       << "  \"head_dim\": " << HD << ",\n"
                       << "  \"is_causal\": true,\n"
                       << "  \"sliding_window\": 256,\n"
                       << "  \"use_sliding_window\": true,\n"
                       << "  \"rope_theta\": 10000000.0,\n"
                       << "  \"block_size\": " << B << ",\n"
                       << "  \"dflash_config\": {\n"
                       << "    \"block_size\": " << B << ",\n"
                       << "    \"target_layer_ids\": [0, 2],\n"
                       << "    \"mask_token_id\": 255,\n"
                       << "    \"conv_kernel_size\": 2,\n"
                       << "    \"conv_group_size\": 16,\n"
                       << "    \"selector_rank\": " << RANK << ",\n"
                       << "    \"selector_top_k\": 16,\n"
                       << "    \"output_multiplier\": 1.0,\n"
                       << "    \"final_logit_softcapping\": null\n"
                       << "  }\n"
                       << "}\n";
                }
            }

            // Build branching 5-node tree: root 0 -> branch A (1 -> 2) and branch B (3 -> 4).
            // Commit branch B: path = {0, 3, 4} (non-contiguous indices -> exercises KV compaction + QSA kraw commit).
            const int8_t raw_par[5] = {-1, 0, 1, 0, 3};
            const int32_t raw_tok[5] = {21, 33, 45, 79, 113};
            const float raw_prob[5] = {1.0f, 0.80f, 0.75f, 0.60f, 0.55f};
            PolyTreeSpec tree{};
            int32_t tree_drafts[8] = {};
            rebuild_poly_tree_dfs(5, raw_par, raw_tok, raw_prob, tree, tree_drafts);
            int32_t tree_win[5] = {raw_tok[0], tree_drafts[0], tree_drafts[1], tree_drafts[2], tree_drafts[3]};
            PolyCommitPath commit_path{};
            commit_path.idx[0] = 0;
            commit_path.idx[1] = 3;
            commit_path.idx[2] = 4;

            const std::vector<int32_t> s0_pfx = {6, 28, 64, 118};
            const std::vector<int32_t> s1_pfx = {14, 52, 96, 140};
            const int32_t s1_tree_win[5] = {18, 42, 74, 106, 154};
            const int32_t s0_tail = 187, s1_tail = 211;
            const int32_t tree_win2[5] = {35, 49, 67, 125, 163};
            const int32_t s0_tail2 = 229;

            std::vector<int32_t> s0_ref_toks = s0_pfx;
            s0_ref_toks.push_back(tree_win[0]);
            s0_ref_toks.push_back(tree_win[3]);
            s0_ref_toks.push_back(tree_win[4]);
            s0_ref_toks.push_back(s0_tail);

            std::vector<int32_t> s0_ref_rt_toks = s0_ref_toks;
            s0_ref_rt_toks.push_back(tree_win2[0]);
            s0_ref_rt_toks.push_back(tree_win2[3]);
            s0_ref_rt_toks.push_back(tree_win2[4]);
            s0_ref_rt_toks.push_back(s0_tail2);

            std::vector<int32_t> s1_ref_toks = s1_pfx;
            s1_ref_toks.push_back(s1_tree_win[0]);
            s1_ref_toks.push_back(s1_tree_win[3]);
            s1_ref_toks.push_back(s1_tree_win[4]);
            s1_ref_toks.push_back(s1_tail);

            const std::vector<float> ref_t0 = run_single_seq_ref(s0_ref_toks);
            const std::vector<float> ref_t0_rt = run_single_seq_ref(s0_ref_rt_toks);
            const std::vector<float> ref_t1 = run_single_seq_ref(s1_ref_toks);

            const bool df2_batch_allowed = Qwen4RoVerifyTestAccess::batch_df2_allowed();
            bool ok_tree_all_cached = false;
            bool ok_tree_partial_skip = false;
            try {
                // D1: all_cached() + STRATA_POLY_TREE=1 + --batch 2
                {
                    ScopedEnv env_ro("STRATA_POLY_GDN_RO_VERIFY", nullptr);
                    ScopedEnv env_tree("STRATA_POLY_TREE", "1");
                    Options o;
                    o.model = q4_batch_ro_path.string();
                    o.draft_model = df2_dir.string();
                    o.draft = true;
                    o.max_context = 128;
                    o.prompt_batch = 32;
                    o.window = 8;
                    o.graphs = true;
                    o.kv_grow = false;
                    o.kv_format = KvFmt::kQ8_0;
                    o.batch = 2;
                    auto eng = Engine::open(o);
                    auto* q4 = dynamic_cast<Qwen4*>(eng.get());
                    if (q4 && !df2_batch_allowed) {
                        std::fprintf(stderr,
                                     "  Qwen4 --batch 2 tree verify: STRATA_POLY_BATCH_DF2=0 set in env; verifying "
                                     "non-DF2 RO/tree buffer admission and baseline snap_places_ only\n");
                        eng->bind(0);
                        const bool b0_ok = Qwen4RoVerifyTestAccess::has_d_gdn_ro(*q4) &&
                                           Qwen4RoVerifyTestAccess::has_d_tree(*q4) &&
                                           Qwen4RoVerifyTestAccess::ro_verify_active(*q4, 5) &&
                                           Qwen4RoVerifyTestAccess::snap_places(*q4) >= kSnapPlaces;
                        eng->bind(1);
                        const bool b1_ok = Qwen4RoVerifyTestAccess::ro_verify_active(*q4, 5);
                        ok_tree_all_cached = b0_ok && b1_ok && cudaGetLastError() == cudaSuccess;
                    } else if (q4 && Qwen4RoVerifyTestAccess::has_df2(*q4)) {
                        eng->bind(0);
                        const bool snap_ok = Qwen4RoVerifyTestAccess::snap_places(*q4) >= kSnapPlaces;
                        const bool sup_ok = Qwen4RoVerifyTestAccess::tree_verify_supported(*q4);
                        const bool df2_tm_on = Qwen4RoVerifyTestAccess::df2_tree_mode(*q4);
                        const bool b0_act = Qwen4RoVerifyTestAccess::tree_verify_active(*q4, 5);
                        eng->eval(s0_pfx.data(), (int) s0_pfx.size(), false);

                        eng->bind(1);
                        const bool b1_act = Qwen4RoVerifyTestAccess::tree_verify_active(*q4, 5);
                        const bool tree_guard_threw =
                            Qwen4RoVerifyTestAccess::commit_ro_verify_tree_rejects_invalid_bound(*q4, commit_path);
                        eng->eval(s1_pfx.data(), (int) s1_pfx.size(), false);

                        eng->bind(0);
                        const bool b0_act_after_switch = Qwen4RoVerifyTestAccess::tree_verify_active(*q4, 5);
                        eng->window(tree_win, 5, &tree);
                        eng->keep(3, &commit_path);

                        // Also exercise branching tree verify + per-seq d_kv_compact_ on bound_ == 1.
                        eng->bind(1);
                        const bool b1_act_after_switch = Qwen4RoVerifyTestAccess::tree_verify_active(*q4, 5);
                        eng->window(s1_tree_win, 5, &tree);
                        eng->keep(3, &commit_path);
                        eng->eval(&s1_tail, 1, true);
                        const int64_t s1_pos = eng->pos();
                        const std::vector<float> got_t1(eng->logits(), eng->logits() + eng->n_vocab());

                        eng->bind(0);
                        eng->eval(&s0_tail, 1, true);
                        const std::vector<float> got_t0(eng->logits(), eng->logits() + eng->n_vocab());

                        // Solo tree_mode -> draft_batch_df2() -> solo tree_mode round-trip must succeed WITHOUT
                        // mutating df2->tree_mode() (zero graph teardown) and preserve exact tree verify parity.
                        bool batch_df2_ok = true;
                        bool df2_tm_preserved = Qwen4RoVerifyTestAccess::df2_tree_mode(*q4);
                        if (eng->supports_batch_df2()) {
                            const int bseqs[2] = {0, 1};
                            const int32_t banch[2] = {s0_tail, s1_tail};
                            const int64_t bpos[2] = {eng->pos(), s1_pos};
                            const int bnnew[2] = {0, 0};
                            int32_t out_d[2 * DFlash2Drafter::kMaxDrafts] = {};
                            batch_df2_ok = eng->draft_batch_df2(bseqs, banch, bpos, bnnew, 2, 3, out_d, nullptr);
                            df2_tm_preserved = df2_tm_preserved && Qwen4RoVerifyTestAccess::df2_tree_mode(*q4);
                        }

                        eng->bind(0);
                        const bool b0_act_rt = Qwen4RoVerifyTestAccess::tree_verify_active(*q4, 5);
                        eng->window(tree_win2, 5, &tree);
                        eng->keep(3, &commit_path);
                        eng->eval(&s0_tail2, 1, true);
                        const std::vector<float> got_t0_rt(eng->logits(), eng->logits() + eng->n_vocab());

                        const double md0 = max_abs_diff(got_t0, ref_t0);
                        const double md0_rt = max_abs_diff(got_t0_rt, ref_t0_rt);
                        const double md1 = max_abs_diff(got_t1, ref_t1);
                        ok_tree_all_cached = !tree.is_linear && snap_ok && sup_ok && df2_tm_on && b0_act &&
                                             b0_act_after_switch && b0_act_rt && b1_act && b1_act_after_switch &&
                                             tree_guard_threw && batch_df2_ok && df2_tm_preserved &&
                                             md0 < 1e-4 && md0_rt < 1e-4 && md1 < 1e-4 &&
                                             cudaGetLastError() == cudaSuccess;
                        if (!ok_tree_all_cached) {
                            std::fprintf(stderr,
                                         "  Qwen4 --batch 2 tree verify failed: lin=%d snap=%d sup=%d tm=%d/%d "
                                         "b0=%d/%d/%d b1=%d/%d guard=%d bdf2=%d md0=%g md0_rt=%g md1=%g\n",
                                         (int) tree.is_linear, (int) snap_ok, (int) sup_ok, (int) df2_tm_on,
                                         (int) df2_tm_preserved, (int) b0_act, (int) b0_act_after_switch,
                                         (int) b0_act_rt, (int) b1_act, (int) b1_act_after_switch,
                                         (int) tree_guard_threw, (int) batch_df2_ok, md0, md0_rt, md1);
                        }
                    }
                }
                // D2: !all_cached() + STRATA_POLY_TREE=1 + --batch 2 -> post-cache skip turns off tree_verify & df2 tree_mode
                {
                    ScopedEnv cap("STRATA_GPU_EXPERTS", "2");
                    ScopedEnv env_ro("STRATA_POLY_GDN_RO_VERIFY", nullptr);
                    ScopedEnv env_tree("STRATA_POLY_TREE", "1");
                    Options o;
                    o.model = q4_batch_ro_path.string();
                    o.draft_model = df2_dir.string();
                    o.draft = true;
                    o.max_context = 128;
                    o.prompt_batch = 32;
                    o.window = 8;
                    o.graphs = false;
                    o.kv_grow = false;
                    o.kv_format = KvFmt::kQ8_0;
                    o.batch = 2;
                    auto eng = Engine::open(o);
                    auto* q4 = dynamic_cast<Qwen4*>(eng.get());
                    if (q4 && (!df2_batch_allowed || Qwen4RoVerifyTestAccess::has_df2(*q4))) {
                        eng->bind(0);
                        const bool b0_off = !Qwen4RoVerifyTestAccess::tree_verify_active(*q4, 5);
                        eng->bind(1);
                        const bool b1_off = !Qwen4RoVerifyTestAccess::tree_verify_active(*q4, 5);
                        const bool snap_ok = Qwen4RoVerifyTestAccess::snap_places(*q4) >= kSnapPlaces;
                        ok_tree_partial_skip = !Qwen4RoVerifyTestAccess::all_cached(*q4) && snap_ok &&
                                               !Qwen4RoVerifyTestAccess::has_d_gdn_ro(*q4) &&
                                               !Qwen4RoVerifyTestAccess::has_d_tree(*q4) &&
                                               !Qwen4RoVerifyTestAccess::tree_verify_supported(*q4) &&
                                               b0_off && b1_off &&
                                               !Qwen4RoVerifyTestAccess::df2_tree_mode(*q4);
                        if (!ok_tree_partial_skip) {
                            std::fprintf(stderr,
                                         "  Qwen4 --batch 2 partial tree skip failed: cached=%d snap=%d gdn_ro=%d "
                                         "d_tree=%d sup=%d b0_off=%d b1_off=%d df2_tm=%d\n",
                                         (int) Qwen4RoVerifyTestAccess::all_cached(*q4),
                                         Qwen4RoVerifyTestAccess::snap_places(*q4),
                                         (int) Qwen4RoVerifyTestAccess::has_d_gdn_ro(*q4),
                                         (int) Qwen4RoVerifyTestAccess::has_d_tree(*q4),
                                         (int) Qwen4RoVerifyTestAccess::tree_verify_supported(*q4),
                                         (int) b0_off, (int) b1_off,
                                         (int) Qwen4RoVerifyTestAccess::df2_tree_mode(*q4));
                        }
                    }
                }
            } catch (const std::exception& e) {
                std::fprintf(stderr, "  Qwen4 --batch 2 tree verify test threw: %s\n", e.what());
            }
            expect(ok_tree_all_cached,
                   "Qwen4 --batch 2: tree verify active on bound_==0 & bound_==1, branching keep(path) parity (<1e-4)");
            expect(ok_tree_partial_skip,
                   "Qwen4 --batch 2: !all_cached() skips tree verify on all slots and resets df2->tree_mode() cleanly");
        }
#endif
    }

    // 25. Metadata-only images (rows == nullptr) for KV-cached historical images + Qwen4 async IMRoPE:
    //     * Engine::images() accepts rows == nullptr while still rejecting invalid grid / out-of-order spans.
    //     * Evaluating a row inside an image with rows == nullptr throws "missing embeddings for uncached image"
    //       on both single-threaded (n < 64) and multi-threaded (n >= 64) embed_rows paths without SIGABRT.
    //     * Evaluating tokens AFTER a KV-cached image whose rows were replaced with nullptr produces logits
    //       matching full-rows evaluation (proving IMRoPE parity with metadata-only historical images).
    {
        const fs::path q4_meta_path = tmp.path / "qwen4_meta_images.gguf";
        write_synthetic_qwen4_draft(q4_meta_path);
        bool meta_accept_ok = false;
        bool meta_reject_bad_ok = false;
        bool null_input_throws_ok = false;
        bool null_input_mt_throws_ok = false;
        bool imrope_parity_ok = false;
        try {
            ScopedEnv no_cap("STRATA_GPU_EXPERTS", nullptr);
            Options o;
            o.model = q4_meta_path.string();
            o.max_context = 256;
            o.prompt_batch = 128;
            o.window = 4;
            o.threads = 2;
            o.draft = false;
            o.graphs = false;
            o.kv_grow = false;
            o.gpu_experts = true;
            o.freeze_experts = true;
            o.cpu_share = 0.0f;

            auto eng = Engine::open(o);
            const int n_embd = eng->n_embd();
            const std::vector<float> img_rows((size_t) 4 * (size_t) n_embd, 0.125f);
            const Image meta_im{2, 4, 2, nullptr};
            const Image real_im{2, 4, 2, img_rows.data()};

            // Accept metadata-only image
            eng->images(&meta_im, 1);
            meta_accept_ok = true;

            // Reject invalid grid (n % nx != 0) and out-of-order spans even with rows == nullptr
            bool threw_grid = false, threw_order = false;
            try {
                const Image bad_grid{2, 4, 3, nullptr};
                eng->images(&bad_grid, 1);
            } catch (const std::logic_error&) {
                threw_grid = true;
            }
            try {
                const Image bad_order[2] = {{6, 4, 2, nullptr}, {2, 4, 2, nullptr}};
                eng->images(bad_order, 2);
            } catch (const std::logic_error&) {
                threw_order = true;
            }
            meta_reject_bad_ok = threw_grid && threw_order;

            // Evaluating an uncached image row with rows == nullptr must throw cleanly (single-threaded n < 64)
            eng->reset();
            eng->images(&meta_im, 1);
            const std::vector<int32_t> prefix = {3, 5, -1, -2, -3, -4, 7};
            try {
                eng->eval(prefix.data(), (int) prefix.size(), true);
            } catch (const std::runtime_error& e) {
                null_input_throws_ok = std::strstr(e.what(), "missing embeddings for uncached image") != nullptr;
            }

            // Multi-threaded embed_rows path (n >= 64 with threads == 2) must throw on main thread, never SIGABRT
            eng->reset();
            eng->images(&meta_im, 1);
            std::vector<int32_t> long_prefix(68, 7);
            long_prefix[0] = 3;
            long_prefix[1] = 5;
            long_prefix[2] = -1;
            long_prefix[3] = -2;
            long_prefix[4] = -3;
            long_prefix[5] = -4;
            try {
                eng->eval(long_prefix.data(), (int) long_prefix.size(), true);
            } catch (const std::runtime_error& e) {
                null_input_mt_throws_ok = std::strstr(e.what(), "missing embeddings for uncached image") != nullptr;
            }

            // IMRoPE parity: prefill with real rows, then decode continuation with real rows vs metadata-only rows
            eng->reset();
            eng->images(&real_im, 1);
            eng->eval(prefix.data(), (int) prefix.size(), false);
            const std::vector<int32_t> cont = {11, 13, 17};
            eng->eval(cont.data(), (int) cont.size(), true);
            const std::vector<float> ref_logits(eng->logits(), eng->logits() + eng->n_vocab());

            eng->reset();
            eng->images(&real_im, 1);
            eng->eval(prefix.data(), (int) prefix.size(), false);
            eng->images(&meta_im, 1);
            eng->eval(cont.data(), (int) cont.size(), true);
            const std::vector<float> meta_logits(eng->logits(), eng->logits() + eng->n_vocab());

            double max_diff = 0.0;
            for (size_t i = 0; i < ref_logits.size(); ++i)
                max_diff = std::max(max_diff, std::fabs((double) ref_logits[i] - (double) meta_logits[i]));
            imrope_parity_ok = std::isfinite(max_diff) && max_diff < 1e-4;
            if (!imrope_parity_ok)
                std::fprintf(stderr, "  meta-only image IMRoPE parity failed: max_diff=%g\n", max_diff);
        } catch (const std::exception& e) {
            std::fprintf(stderr, "  meta-only image test threw: %s\n", e.what());
        }
        expect(meta_accept_ok, "Engine::images accepts rows == nullptr");
        expect(meta_reject_bad_ok, "Engine::images rejects bad grid / out-of-order spans with rows == nullptr");
        expect(null_input_throws_ok, "Engine::input throws on uncached rows == nullptr image");
        expect(null_input_mt_throws_ok, "Engine::embed_rows(n>=64) throws catchable error on main thread (no SIGABRT)");
        expect(imrope_parity_ok, "Qwen4 metadata-only historical image IMRoPE parity matches full rows");
    }


    // 22. #841: normalize trailing singleton dimensions (e.g. [cols, rows, 1, 1] -> [cols, rows]) emitted by recent
    //     llama.cpp llama-quantize builds across Inkling-2-Mini, Qwen4 (incl. omitted vocab_size), and --ple-gguf.
    {
        using strata::TensorInfo;
        auto check_norm = [](std::vector<uint64_t> in, const std::vector<uint64_t>& want) {
            TensorInfo t;
            t.name = "t";
            t.shape = std::move(in);
            return normalize_tensor_shape(t).shape == want;
        };
        expect(check_norm({256}, {256}) && check_norm({256, 1, 1, 1}, {256}) &&
                   check_norm({256, 64, 1, 1}, {256, 64}) && check_norm({256, 512, 8, 1}, {256, 512, 8}) &&
                   check_norm({1, 1, 1, 1}, {1}) && check_norm({256, 0, 1, 1}, {256, 0}),
               "#841: normalize_tensor_shape trims trailing singleton dimensions without collapsing 1D or zero dims");

        const fs::path ink_2d = tmp.path / "ink_2d_841.gguf";
        const fs::path ink_4d = tmp.path / "ink_4d_841.gguf";
        write_synthetic_inkling2_nonzero_iq3s(ink_2d, false);
        write_synthetic_inkling2_nonzero_iq3s(ink_4d, true);

        const fs::path q4_novocab_2d = tmp.path / "qwen4_novocab_2d_841.gguf";
        const fs::path q4_novocab_4d = tmp.path / "qwen4_novocab_4d_841.gguf";
        write_synthetic_qwen4_nvfp4(q4_novocab_2d, 16, false, 64, true, false);
        write_synthetic_qwen4_nvfp4(q4_novocab_4d, 16, false, 64, true, true);

        bool ink_4d_ok = false;
        bool q4_4d_ok = false;
        bool ple_4d_ok = false;
        try {
            strata::GgufFile raw_ink(ink_4d.string());
            Shards sh_ink(ink_4d.string());
            const TensorInfo* te_raw = raw_ink.find("token_embd.weight");
            const TensorInfo* te_sh1 = sh_ink.find("token_embd.weight");
            const TensorInfo* te_sh2 = sh_ink.find("token_embd.weight");
            bool shapes_ok = te_raw && te_raw->shape.size() == 4 && te_sh1 && te_sh1 == te_sh2 &&
                             te_sh1->shape == std::vector<uint64_t>({256, 64});
            if (shapes_ok) {
                auto run_model = [&](const fs::path& p) {
                    Options o;
                    o.model = p.string();
                    o.max_context = 64;
                    o.prompt_batch = 64;
                    o.graphs = false;
                    o.draft = false;
                    o.threads = 2;
                    o.kv_format = default_kv;
                    auto eng = Engine::open(o);
                    const int32_t tok = 5;
                    eng->eval(&tok, 1, true);
                    const float* lg = eng->logits();
                    return std::vector<float>(lg, lg + eng->n_vocab());
                };
                const std::vector<float> lg_2d = run_model(ink_2d);
                const std::vector<float> lg_4d = run_model(ink_4d);
                ink_4d_ok = !lg_2d.empty() && lg_2d == lg_4d && cudaGetLastError() == cudaSuccess;
            }
        } catch (const std::exception& e) {
            std::fprintf(stderr, "  #841 inkling2 4D test threw: %s\n", e.what());
        }
        expect(ink_4d_ok, "#841: 4D-padded Inkling-2 GGUF loads and matches 2D logits bit-exact");

        try {
            strata::GgufFile raw_q4(q4_novocab_4d.string());
            Shards sh_q4(q4_novocab_4d.string());
            const TensorInfo* te_raw = raw_q4.find("token_embd.weight");
            const TensorInfo* te_sh = sh_q4.find("token_embd.weight");
            if (te_raw && te_raw->shape.size() == 4 && te_sh && te_sh->shape == std::vector<uint64_t>({256, 64})) {
                auto run_q4 = [&](const fs::path& p) {
                    Options o;
                    o.model = p.string();
                    o.max_context = 64;
                    o.prompt_batch = 32;
                    o.graphs = false;
                    o.draft = false;
                    o.kv_grow = false;
                    o.kv_format = KvFmt::kFp16;
                    auto eng = Engine::open(o);
                    const int32_t tok = 7;
                    eng->eval(&tok, 1, true);
                    const float* lg = eng->logits();
                    return std::vector<float>(lg, lg + eng->n_vocab());
                };
                const std::vector<float> lg_2d = run_q4(q4_novocab_2d);
                const std::vector<float> lg_4d = run_q4(q4_novocab_4d);
                q4_4d_ok = !lg_2d.empty() && lg_2d == lg_4d && cudaGetLastError() == cudaSuccess;
            }
        } catch (const std::exception& e) {
            std::fprintf(stderr, "  #841 qwen4 4D no-vocab test threw: %s\n", e.what());
        }
        expect(q4_4d_ok, "#841: 4D-padded Qwen4 GGUF without vocab_size loads and matches 2D logits bit-exact");

        try {
            const fs::path ple_4d_path = tmp.path / "ple_4d_841.gguf";
            GgufBuilder pg;
            pg.add_f32_tensor("per_layer_token_embd.weight", {256, 16}, 0.25f);
            pg.write(ple_4d_path, true);
            strata::GgufFile ple_gg(ple_4d_path.string());
            const TensorInfo* raw_pt = ple_gg.find("per_layer_token_embd.weight");
            if (raw_pt && raw_pt->shape.size() == 4) {
                const TensorInfo norm_pt = normalize_tensor_shape(*raw_pt);
                ple_4d_ok = norm_pt.shape == std::vector<uint64_t>({256, 16}) &&
                            Shards::tensor_payload(ple_gg, norm_pt) == size_t(256) * 16 * sizeof(float);
            }
        } catch (const std::exception& e) {
            std::fprintf(stderr, "  #841 external PLE 4D test threw: %s\n", e.what());
        }
        expect(ple_4d_ok, "#841: normalize_tensor_shape trims 4D external PLE tensor and preserves payload size");
    }

    // 24. #869: Qwen4 all_cached() router_rows_to_host() skips D2H rl_ -> h_rl_ copy, so host-routed MTP
    //     fallback in draft_step() (!mega_graph_) and draft_rows_of() (--batch-mtp) must copy rl_/xn_ before moe().
    {
        constexpr uint32_t kTrunk = 1, kNextn = 1, kAll = kTrunk + kNextn;
        constexpr uint32_t kEmbd = 256, kVocab = 256, kHc = 4, kHcDim = kHc * kEmbd, kHcLr = 64;
        constexpr uint32_t kExp = 4, kUsed = 2, kFfExp = 64, kFfSh = 64;
        constexpr uint32_t kHead = 2, kKv = 1, kDim = 64;

        const fs::path q4_869_path = tmp.path / "qwen4_mtp_router_869.gguf";
        {
            GgufBuilder m;
            m.add_str("general.architecture", "qwen4exp");
            m.add_u32("qwen4exp.block_count", kAll);
            m.add_u32("qwen4exp.nextn_predict_layers", kNextn);
            m.add_u32("qwen4exp.embedding_length", kEmbd);
            m.add_u32("qwen4exp.vocab_size", kVocab);
            m.add_f32("qwen4exp.attention.layer_norm_rms_epsilon", 1e-6f);
            m.add_u32("qwen4exp.hyper_connection.count", kHc);
            m.add_u32("qwen4exp.hyper_connection.low_rank", kHcLr);
            m.add_u32("qwen4exp.expert_count", kExp);
            m.add_u32("qwen4exp.expert_used_count", kUsed);
            m.add_u32("qwen4exp.expert_feed_forward_length", kFfExp);
            m.add_u32("qwen4exp.expert_shared_feed_forward_length", kFfSh);
            m.add_u32("qwen4exp.attention.head_count", kHead);
            m.add_u32("qwen4exp.attention.head_count_kv", kKv);
            m.add_u32("qwen4exp.attention.key_length", kDim);
            m.add_u32("qwen4exp.attention.value_length", kDim);
            m.add_f32("qwen4exp.rope.freq_base", 10000000.0f);
            m.add_u32("qwen4exp.ssm.conv_kernel", 4u);
            m.add_u32("qwen4exp.ssm.state_size", 32u);
            m.add_u32("qwen4exp.ssm.group_count", 1u);
            m.add_u32("qwen4exp.ssm.time_step_rank", 1u);
            m.add_u32("qwen4exp.ssm.inner_size", 32u);
            m.add_u32_arr("qwen4exp.attention.recurrent_layers", {0u, 0u});
            m.add_u32_arr("qwen4exp.attention.compress_ratios", {0u, 0u});

            std::vector<float> emb((size_t) kVocab * kEmbd, 0.25f);
            for (uint32_t tok = 0; tok < kVocab; ++tok)
                for (uint32_t i = 0; i < kEmbd; ++i)
                    emb[(size_t) tok * kEmbd + i] = 0.25f + 0.02f * (float) ((tok + i) % 7u);
            m.add_f32_tensor_data("token_embd.weight", {kEmbd, kVocab}, emb);

            // Distinct pseudo-random output rows so experts {0, 1} vs {2, 3} produce different top-1 tokens and probs.
            std::vector<float> out_w((size_t) kVocab * kEmbd, 0.0f);
            uint32_t os = 869777u;
            for (size_t i = 0; i < out_w.size(); ++i) {
                os = os * 1664525u + 1013904223u;
                out_w[i] = ((float) ((int) (os >> 24) - 128)) / 256.0f;
            }
            m.add_f32_tensor_data("output.weight", {kEmbd, kVocab}, out_w);

            auto add_gr = [&](const std::string& prefix, bool need_inject) {
                m.add_f32_tensor(prefix + "_norm.weight", {kHcDim}, 1.0f);
                m.add_f32_tensor(prefix + "_down.weight", {kHcDim, kHcLr}, 0.0f);
                m.add_f32_tensor(prefix + "_up.weight", {kHcLr, kHcDim}, 0.0f);
                if (need_inject) m.add_f32_tensor(prefix + "_inject.weight", {kHcDim, kHc}, 0.0f);
            };
            add_gr("output_hc", false);

            uint32_t seed = 86900u;
            for (uint32_t il = 0; il < kAll; ++il) {
                const std::string p = "blk." + std::to_string(il) + ".";
                add_gr(p + "hc_attn", true);
                add_gr(p + "hc_ffn", true);
                m.add_q8_0_tensor(p + "attn_q.weight", {kEmbd, 2u * kHead * kDim}, ++seed);
                m.add_q8_0_tensor(p + "attn_k.weight", {kEmbd, kKv * kDim}, ++seed);
                m.add_q8_0_tensor(p + "attn_v.weight", {kEmbd, kKv * kDim}, ++seed);
                m.add_f32_tensor(p + "attn_q_norm.weight", {kDim}, 1.0f);
                m.add_f32_tensor(p + "attn_k_norm.weight", {kDim}, 1.0f);
                m.add_q8_0_tensor(p + "attn_output.weight", {kHead * kDim, kEmbd}, ++seed);

                // Trunk (blk.0) strongly prefers experts {0, 1}; MTP (blk.1) strongly prefers experts {2, 3}.
                std::vector<float> gate((size_t) kExp * kEmbd, 0.0f);
                for (uint32_t e = 0; e < kExp; ++e) {
                    const float val = (il == 0) ? ((e < 2u) ? 1.5f : -1.5f) : ((e < 2u) ? -2.0f : 2.0f);
                    std::fill(gate.begin() + (ptrdiff_t) e * kEmbd,
                              gate.begin() + (ptrdiff_t) (e + 1u) * kEmbd, val);
                }
                m.add_f32_tensor_data(p + "ffn_gate_inp.weight", {kEmbd, kExp}, gate);
                m.add_f32_tensor(p + "ffn_gate_inp_shexp.weight", {kEmbd}, 0.0f);
                m.add_q8_0_tensor(p + "ffn_gate_shexp.weight", {kEmbd, kFfSh});
                m.add_q8_0_tensor(p + "ffn_up_shexp.weight", {kEmbd, kFfSh});
                m.add_q8_0_tensor(p + "ffn_down_shexp.weight", {kFfSh, kEmbd});
                if (il == 0) {
                    m.add_q8_0_tensor(p + "ffn_gate_up_exps.weight", {kEmbd, 2u * kFfExp, kExp}, ++seed);
                    m.add_q8_0_tensor(p + "ffn_down_exps.weight", {kFfExp, kEmbd, kExp}, ++seed);
                } else {
                    // Distinct seeded Q8_0 routed experts (zero shared expert + small eh_proj) so selecting
                    // {2, 3} vs stale {0, 1} produces unmistakably different MTP hidden states and top-1 tokens.
                    m.add_q8_0_tensor("blk.1.ffn_gate_up_exps.weight", {kEmbd, 2u * kFfExp, kExp}, 869101u);
                    m.add_q8_0_tensor("blk.1.ffn_down_exps.weight", {kFfExp, kEmbd, kExp}, 869202u);
                }
            }
            const std::string mp = "blk." + std::to_string(kTrunk) + ".";
            std::vector<float> eh((size_t) kEmbd * (2u * kEmbd), 0.0f);
            for (uint32_t i = 0; i < kEmbd; ++i) eh[(size_t) i * (2u * kEmbd) + i] = 0.01f;
            m.add_f32_tensor_data(mp + "nextn.eh_proj.weight", {2u * kEmbd, kEmbd}, eh);
            m.add_f32_tensor(mp + "nextn.enorm.weight", {kEmbd}, 1.0f);
            m.add_f32_tensor(mp + "nextn.hnorm.weight", {kHcDim}, 1.0f);
            add_gr(mp + "nextn.hc_head", false);
            m.write(q4_869_path);
        }

        const std::vector<int32_t> pr_a = {3, 7, 11, 15};
        const std::vector<int32_t> pr_b = {5, 9, 13, 17};
        auto run_solo = [&](const char* mega_val, const std::vector<int32_t>& pr, bool& cached_ok,
                            std::vector<float>& trunk_logits, int32_t& t0, float& p0, int32_t& t1, float& p1) {
            ScopedEnv e_mega("STRATA_POLY_MEGA_GRAPH", mega_val);
            Options o;
            o.model = q4_869_path.string();
            o.max_context = 64;
            o.prompt_batch = 32;
            o.graphs = false;
            o.kv_grow = false;
            o.draft = true;
            auto eng = Engine::open(o);
            cached_ok = eng->total_experts() > 0 && eng->cached_experts() >= eng->total_experts();
            eng->eval(pr.data(), (int) pr.size(), true);
            const float* lg = eng->logits();
            trunk_logits.assign(lg, lg + eng->n_vocab());
            const int32_t next = most_likely(lg, eng->n_vocab());
            t0 = eng->draft(next, 0, &p0);
            t1 = eng->draft(t0, 1, &p1);
        };

        bool cached_card_a = false, cached_host_a = false;
        bool cached_card_b = false, cached_host_b = false;
        std::vector<float> lg_card_a, lg_host_a, lg_card_b, lg_host_b;
        int32_t t0_card_a = -1, t1_card_a = -1, t0_host_a = -1, t1_host_a = -1;
        int32_t t0_card_b = -1, t1_card_b = -1, t0_host_b = -1, t1_host_b = -1;
        float p0_card_a = 0.f, p1_card_a = 0.f, p0_host_a = 0.f, p1_host_a = 0.f;
        float p0_card_b = 0.f, p1_card_b = 0.f, p0_host_b = 0.f, p1_host_b = 0.f;
        bool solo_ok = false, batch_ok = false, trunk_ok = false;
        try {
            run_solo("1", pr_a, cached_card_a, lg_card_a, t0_card_a, p0_card_a, t1_card_a, p1_card_a);
            run_solo("0", pr_a, cached_host_a, lg_host_a, t0_host_a, p0_host_a, t1_host_a, p1_host_a);
            run_solo("1", pr_b, cached_card_b, lg_card_b, t0_card_b, p0_card_b, t1_card_b, p1_card_b);
            run_solo("0", pr_b, cached_host_b, lg_host_b, t0_host_b, p0_host_b, t1_host_b, p1_host_b);
            solo_ok = cached_card_a && cached_host_a && cached_card_b && cached_host_b &&
                      t0_host_a == t0_card_a && t1_host_a == t1_card_a &&
                      t0_host_b == t0_card_b && t1_host_b == t1_card_b &&
                      std::fabs(p0_host_a - p0_card_a) < 1e-3f && std::fabs(p1_host_a - p1_card_a) < 1e-3f &&
                      std::fabs(p0_host_b - p0_card_b) < 1e-3f && std::fabs(p1_host_b - p1_card_b) < 1e-3f;
            if (!solo_ok) {
                std::fprintf(stderr,
                             "  #869 solo mismatch: cached=(%d,%d,%d,%d) a=(card %d/%.5f,%d/%.5f host %d/%.5f,%d/%.5f) "
                             "b=(card %d/%.5f,%d/%.5f host %d/%.5f,%d/%.5f)\n",
                             (int) cached_card_a, (int) cached_host_a, (int) cached_card_b, (int) cached_host_b,
                             t0_card_a, p0_card_a, t1_card_a, p1_card_a, t0_host_a, p0_host_a, t1_host_a, p1_host_a,
                             t0_card_b, p0_card_b, t1_card_b, p1_card_b, t0_host_b, p0_host_b, t1_host_b, p1_host_b);
            }
            trunk_ok = !lg_card_a.empty() && lg_card_a == lg_host_a && !lg_card_b.empty() && lg_card_b == lg_host_b &&
                       cudaGetLastError() == cudaSuccess;

            ScopedEnv e_mega("STRATA_POLY_MEGA_GRAPH", "0");
            Options ob;
            ob.model = q4_869_path.string();
            ob.max_context = 64;
            ob.prompt_batch = 32;
            ob.graphs = false;
            ob.kv_grow = false;
            ob.draft = true;
            ob.batch = 2;
            ob.batch_mtp = true;
            auto eng_b = Engine::open(ob);
            eng_b->bind(0);
            eng_b->eval(pr_a.data(), (int) pr_a.size(), true);
            const int32_t next_a = most_likely(eng_b->logits(), eng_b->n_vocab());
            eng_b->copy_seq(0, 1);

            eng_b->bind(0);
            eng_b->reset();
            eng_b->eval(pr_b.data(), (int) pr_b.size(), true);
            const int32_t next_b = most_likely(eng_b->logits(), eng_b->n_vocab());
            eng_b->copy_seq(0, 2);

            const int seqs[2] = {1, 2};
            const int32_t feed[2] = {next_a, next_b};
            int32_t g[2] = {-1, -1};
            eng_b->draft_many(seqs, feed, 2, g);
            batch_ok = eng_b->total_experts() > 0 && eng_b->cached_experts() >= eng_b->total_experts() &&
                       g[0] == t0_card_a && g[1] == t0_card_b &&
                       cudaGetLastError() == cudaSuccess;
            if (!batch_ok) {
                std::fprintf(stderr, "  #869 batch mismatch: cached=%d/%d got=(%d,%d) want=(%d,%d)\n",
                             eng_b->cached_experts(), eng_b->total_experts(), g[0], g[1], t0_card_a, t0_card_b);
            }
        } catch (const std::exception& e) {
            std::fprintf(stderr, "  #869 test threw: %s\n", e.what());
        }
        expect(solo_ok, "#869: all_cached() host-routed Qwen4 draft() matches GPU card-routed draft()");
        expect(batch_ok, "#869: all_cached() host-routed Qwen4 draft_many() matches GPU card-routed draft()");
        expect(trunk_ok, "#869: trunk decode logits match bit-exact across STRATA_POLY_MEGA_GRAPH=0 and 1");
    }

    // 26. #573: Cross-stream synchronization regressions (mirror_give WAR sync, Qwen4 PLE async WAR event,
    //     follow() dispatch_pair unconditional s->freed fence when card_far_ == false).
    {
        const fs::path q4_573_path = tmp.path / "qwen4_573_races.gguf";
        {
            constexpr uint32_t kEmbd = 256, kVocab = 64, kHc = 4, kHcDim = kHc * kEmbd, kHcLr = 64;
            constexpr uint32_t kHead = 4, kKv = 1, kDim = 64, kRot = 64;
            constexpr uint32_t kSDim = 64, kVHeads = 4, kKHeads = 2, kDInner = kVHeads * kSDim;
            constexpr uint32_t kConvDim = 2 * kKHeads * kSDim + kDInner, kConv = 4;
            constexpr uint32_t kFfSh = 128, kFfExp = 64, kExp = 8, kUsed = 2, kLayers = 2;
            constexpr uint32_t kPleNgram = 3, kPlePerGram = 2;
            constexpr uint32_t kPleHeadDim = 64, kPleRows = 64, kPleConvK = 4;

            GgufBuilder m;
            m.add_str("general.architecture", "qwen4exp");
            m.add_u32("qwen4exp.vocab_size", kVocab);
            m.add_u32("qwen4exp.context_length", 256);
            m.add_u32("qwen4exp.embedding_length", kEmbd);
            m.add_u32("qwen4exp.block_count", kLayers);
            m.add_u32("qwen4exp.expert_count", kExp);
            m.add_u32("qwen4exp.expert_used_count", kUsed);
            m.add_u32("qwen4exp.expert_feed_forward_length", kFfExp);
            m.add_u32("qwen4exp.expert_shared_feed_forward_length", kFfSh);
            m.add_u32("qwen4exp.hyper_connection.count", kHc);
            m.add_u32("qwen4exp.hyper_connection.low_rank", kHcLr);
            m.add_f32("qwen4exp.attention.layer_norm_rms_epsilon", 1e-6f);
            m.add_u32("qwen4exp.attention.head_count", kHead);
            m.add_u32("qwen4exp.attention.head_count_kv", kKv);
            m.add_u32("qwen4exp.attention.key_length", kDim);
            m.add_u32("qwen4exp.attention.value_length", kDim);
            m.add_u32("qwen4exp.rope.dimension_count", kRot);
            m.add_f32("qwen4exp.rope.freq_base", 10000000.0f);
            m.add_u32("qwen4exp.ssm.state_size", kSDim);
            m.add_u32("qwen4exp.ssm.group_count", kKHeads);
            m.add_u32("qwen4exp.ssm.time_step_rank", kVHeads);
            m.add_u32("qwen4exp.ssm.inner_size", kDInner);
            m.add_u32("qwen4exp.ssm.conv_kernel", kConv);
            m.add_u32_arr("qwen4exp.attention.recurrent_layers", {1u, 0u});
            m.add_u32_arr("qwen4exp.attention.compress_ratios", {0u, 0u});
            m.add_u32_arr("qwen4exp.ple.layers", {1u});
            m.add_u32("qwen4exp.ple.ngram_size", kPleNgram);
            m.add_u32("qwen4exp.ple.heads_per_ngram", kPlePerGram);
            m.add_u32("qwen4exp.ple.conv_kernel", kPleConvK);
            m.add_u32("qwen4exp.embedding_length_per_layer_input", kPleHeadDim);
            m.add_u32("qwen4exp.ple.eos_token_id", 0u);
            m.add_u32_arr("qwen4exp.ple.layer_multipliers", {131u, 257u, 521u});
            m.add_u32_arr("qwen4exp.ple.head_offsets", {0u, 16u, 32u, 48u});
            m.add_u32_arr("qwen4exp.ple.head_vocab_sizes", {16u, 16u, 16u, 16u});

            uint32_t seed = 573;
            m.add_q8_0_tensor("token_embd.weight", {kEmbd, kVocab}, ++seed);
            m.add_q8_0_tensor("output.weight", {kEmbd, kVocab}, ++seed);
            m.add_f32_tensor("output_hc_norm.weight", {kHcDim}, 1.0f);
            m.add_q8_0_tensor("output_hc_down.weight", {kHcDim, kHcLr}, ++seed);
            m.add_q8_0_tensor("output_hc_up.weight", {kHcLr, kHcDim}, ++seed);
            m.add_q8_0_tensor("per_layer_token_embd.weight", {kPleHeadDim, kPleRows}, ++seed);
            for (uint32_t il = 0; il < kLayers; ++il) {
                const std::string p = "blk." + std::to_string(il) + ".";
                m.add_f32_tensor(p + "hc_attn_norm.weight", {kHcDim}, 1.0f);
                m.add_q8_0_tensor(p + "hc_attn_down.weight", {kHcDim, kHcLr}, ++seed);
                m.add_q8_0_tensor(p + "hc_attn_inject.weight", {kHcDim, kHc}, ++seed);
                m.add_q8_0_tensor(p + "hc_attn_up.weight", {kHcLr, kHcDim}, ++seed);
                m.add_f32_tensor(p + "hc_ffn_norm.weight", {kHcDim}, 1.0f);
                m.add_q8_0_tensor(p + "hc_ffn_down.weight", {kHcDim, kHcLr}, ++seed);
                m.add_q8_0_tensor(p + "hc_ffn_inject.weight", {kHcDim, kHc}, ++seed);
                m.add_q8_0_tensor(p + "hc_ffn_up.weight", {kHcLr, kHcDim}, ++seed);
                if (il == 1) {
                    m.add_q8_0_tensor(p + "ple_key.weight", {kEmbd, kHcDim}, ++seed);
                    m.add_q8_0_tensor(p + "ple_value.weight", {kEmbd, kEmbd}, ++seed);
                    m.add_f32_tensor(p + "ple_norm_key.weight", {kHcDim}, 1.0f);
                    m.add_f32_tensor(p + "ple_norm_query.weight", {kHcDim}, 1.0f);
                    m.add_f32_tensor(p + "ple_norm_conv.weight", {kHcDim}, 1.0f);
                    m.add_f32_tensor(p + "ple_conv1d.weight", {kPleConvK, kHcDim}, 0.25f);
                }
                if (il == 0) {
                    m.add_q8_0_tensor(p + "attn_qkv.weight", {kEmbd, kConvDim}, ++seed);
                    m.add_q8_0_tensor(p + "attn_gate.weight", {kEmbd, kDInner}, ++seed);
                    m.add_q8_0_tensor(p + "ssm_alpha.weight", {kEmbd, kVHeads}, ++seed);
                    m.add_q8_0_tensor(p + "ssm_beta.weight", {kEmbd, kVHeads}, ++seed);
                    m.add_f32_tensor(p + "ssm_conv1d.weight", {kConv, kConvDim}, 0.1f);
                    m.add_f32_tensor(p + "ssm_dt.bias", {kVHeads}, 0.0f);
                    m.add_f32_tensor(p + "ssm_a", {kVHeads}, -0.5f);
                    m.add_f32_tensor(p + "ssm_norm.weight", {kSDim}, 1.0f);
                    m.add_q8_0_tensor(p + "ssm_out.weight", {kDInner, kEmbd}, ++seed);
                } else {
                    m.add_q8_0_tensor(p + "attn_q.weight", {kEmbd, 2 * kHead * kDim}, ++seed);
                    m.add_q8_0_tensor(p + "attn_k.weight", {kEmbd, kKv * kDim}, ++seed);
                    m.add_q8_0_tensor(p + "attn_v.weight", {kEmbd, kKv * kDim}, ++seed);
                    m.add_f32_tensor(p + "attn_q_norm.weight", {kDim}, 1.0f);
                    m.add_f32_tensor(p + "attn_k_norm.weight", {kDim}, 1.0f);
                    m.add_q8_0_tensor(p + "attn_output.weight", {kHead * kDim, kEmbd}, ++seed);
                }
                m.add_f32_tensor(p + "ffn_gate_inp.weight", {kEmbd, kExp}, 0.01f);
                m.add_f32_tensor(p + "ffn_gate_inp_shexp.weight", {kEmbd}, 0.01f);
                m.add_q8_0_tensor(p + "ffn_gate_shexp.weight", {kEmbd, kFfSh}, ++seed);
                m.add_q8_0_tensor(p + "ffn_up_shexp.weight", {kEmbd, kFfSh}, ++seed);
                m.add_q8_0_tensor(p + "ffn_down_shexp.weight", {kFfSh, kEmbd}, ++seed);
                m.add_q8_0_tensor(p + "ffn_gate_up_exps.weight", {kEmbd, 2 * kFfExp, kExp}, ++seed);
                m.add_q8_0_tensor(p + "ffn_down_exps.weight", {kFfExp, kEmbd, kExp}, ++seed);
            }
            m.write(q4_573_path);
        }

        // 26a: test_mirror_give_war_sync & 26b: test_ple_async_war_event
        bool mirror_573_ok = false;
        bool ple_573_ok = false;
        try {
            ScopedEnv no_cap("STRATA_GPU_EXPERTS", nullptr);
            Options o;
            o.model = q4_573_path.string();
            o.max_context = 256;
            o.prompt_batch = 64;
            o.graphs = false;
            o.draft = false;
            o.kv_grow = false;
            o.gpu_experts = true;
            o.expert_swaps = 2;
            auto eng_a = Engine::open(o);
            auto eng_b = Engine::open(o);
            mirror_573_ok = StageNextTestAccess::test_mirror_give_war_sync(*eng_a);
            if (auto* qa = dynamic_cast<Qwen4*>(eng_a.get())) {
                if (auto* qb = dynamic_cast<Qwen4*>(eng_b.get())) {
                    ple_573_ok = Qwen4RaceTestAccess::test_ple_async_war_event(*qa, *qb);
                }
            }
        } catch (const std::exception& e) {
            std::fprintf(stderr, "  #573 mirror/ple test threw: %s\n", e.what());
        }
        expect(mirror_573_ok, "#573: mirror_give() drains st_ and swap_st_ before releasing pinned mirror (no WAR race)");
        expect(ple_573_ok, "#573: Qwen4 PLE ev_ple_used_ fences ple_stream_ behind st_ across async chunks & graph launches");

        // 26c: test_follow_slot_freed_event_card_far_false (partial cache so swap_ is active)
        bool follow_573_ok = false;
        try {
            ScopedEnv cap_exp("STRATA_GPU_EXPERTS", "4");
            Options o;
            o.model = q4_573_path.string();
            o.max_context = 128;
            o.prompt_batch = 32;
            o.graphs = false;
            o.draft = false;
            o.kv_grow = false;
            o.gpu_experts = true;
            o.expert_swaps = 2;
            auto eng_partial = Engine::open(o);
            follow_573_ok = StageNextTestAccess::test_follow_slot_freed_event_card_far_false(*eng_partial);
        } catch (const std::exception& e) {
            std::fprintf(stderr, "  #573 follow swap test threw: %s\n", e.what());
        }
        expect(follow_573_ok, "#573: follow() dispatch_pair fences swap_st_ behind st_ via s->freed even when card_far_=false");
    }

    std::printf("%d checks, %d failed\n", checks, failed);
    return failed ? 1 : 0;
}
