// src/poly/basinkv.cpp - host-side configuration, partitioning, footprint estimation,
// WHT sign generation, and CPU-only stub lifecycle for BasinKV.
#include "basinkv.hpp"

#include <algorithm>
#include <cmath>
#include <climits>
#include <cstring>
#include <stdexcept>
#include <string>

namespace strata::poly {

namespace {

constexpr int32_t kMaxSparseSlots = 2048;
constexpr int32_t kMaxTransferCap = 64;

uint64_t splitmix64_next(uint64_t& state) noexcept {
    uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

// Pure standard C++ IEEE-754 binary16 -> binary32 conversion (normal, subnormal, zero, Inf, NaN).
float f16_bits_to_f32(uint16_t bits) noexcept {
    const uint32_t sign = static_cast<uint32_t>(bits & 0x8000u) << 16;
    const uint32_t exp  = (bits >> 10) & 0x1Fu;
    const uint32_t mant = bits & 0x03FFu;
    uint32_t f32 = 0u;
    if (exp == 0u) {
        if (mant == 0u) {
            f32 = sign;
        } else {
            uint32_t m = mant;
            int32_t e = -14;
            while ((m & 0x0400u) == 0u) {
                m <<= 1;
                --e;
            }
            m &= 0x03FFu;
            const uint32_t f32_exp = static_cast<uint32_t>(e + 127);
            f32 = sign | (f32_exp << 23) | (m << 13);
        }
    } else if (exp == 0x1Fu) {
        f32 = sign | 0x7F800000u | (mant << 13);
        if (mant != 0u) f32 |= 0x00400000u;
    } else {
        const uint32_t f32_exp = exp + (127u - 15u);
        f32 = sign | (f32_exp << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &f32, sizeof(float));
    return out;
}

uint16_t f32_to_f16_bits(float x) noexcept {
    uint32_t u = 0u;
    std::memcpy(&u, &x, sizeof(u));
    const uint32_t sign = (u >> 16) & 0x8000u;
    const uint32_t exp_u = (u >> 23) & 0xFFu;
    uint32_t mant = u & 0x007FFFFFu;
    if (exp_u == 0xFFu) {
        return static_cast<uint16_t>(sign | 0x7C00u | (mant ? (0x0200u | (mant >> 13)) : 0u));
    }
    const int32_t exp = static_cast<int32_t>(exp_u) - 127 + 15;
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mant |= 0x00800000u;
        const int shift = 14 - exp;
        const uint32_t round_bit = 1u << (shift - 1);
        const uint32_t mask = (1u << shift) - 1u;
        const uint32_t rem = mant & mask;
        uint32_t half_m = mant >> shift;
        if (rem > round_bit || (rem == round_bit && (half_m & 1u))) ++half_m;
        return static_cast<uint16_t>(sign | half_m);
    }
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    const uint32_t rem = mant & 0x1FFFu;
    uint32_t half_m = mant >> 13;
    if (rem > 0x1000u || (rem == 0x1000u && (half_m & 1u))) {
        ++half_m;
        if (half_m == 0x0400u) {
            half_m = 0u;
            if (exp + 1 >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
            return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp + 1) << 10));
        }
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | half_m);
}

void fwht_inplace_f32(float* v, int32_t n) noexcept {
    for (int32_t len = 1; len < n; len <<= 1) {
        for (int32_t i = 0; i < n; i += (len << 1)) {
            for (int32_t j = 0; j < len; ++j) {
                const float a = v[i + j];
                const float b = v[i + j + len];
                v[i + j]       = a + b;
                v[i + j + len] = a - b;
            }
        }
    }
}

}  // namespace

bool basinkv_wht_dim_supported(int32_t head_dim) noexcept {
    return head_dim == 64 || head_dim == 128 || head_dim == 192 ||
           head_dim == 256 || head_dim == 320 || head_dim == 512;
}

void basinkv_generate_wht_signs(int32_t head_dim, uint64_t seed, std::vector<float>& out) {
    out.resize(head_dim > 0 ? static_cast<size_t>(head_dim) : 0u);
    uint64_t st = seed;
    for (int32_t d = 0; d < head_dim; ++d) {
        const uint64_t r = splitmix64_next(st);
        out[static_cast<size_t>(d)] = (r & 1ULL) ? -1.0f : 1.0f;
    }
}

size_t basinkv_packed_row_bytes(int32_t n_head_kv, int32_t head_dim, BasinHostQuant host_quant) noexcept {
    if (n_head_kv <= 0 || head_dim <= 0) return 0u;
    const size_t hd = (host_quant == BasinHostQuant::kWhtInt4)
        ? static_cast<size_t>(head_dim / 2)
        : static_cast<size_t>(head_dim);
    return 2u * static_cast<size_t>(n_head_kv) * (hd + sizeof(float));
}

void basinkv_quantize_vec_f16_int8(const uint16_t* src_f16, int32_t head_dim,
                                   int8_t* dst_q, float* out_scale) noexcept {
    if (!src_f16 || !dst_q || !out_scale || head_dim <= 0) return;
    float mk = 0.0f;
    for (int32_t d = 0; d < head_dim; ++d) {
        const float a = std::fabs(f16_bits_to_f32(src_f16[d]));
        if (a > mk) mk = a;
    }
    const float scale = std::fmax(mk / 127.0f, 1e-7f);
    const float inv = 1.0f / scale;
    *out_scale = scale;
    for (int32_t d = 0; d < head_dim; ++d) {
        const float x = f16_bits_to_f32(src_f16[d]);
        const float q = std::fmin(std::fmax(std::rintf(x * inv), -127.0f), 127.0f);
        dst_q[d] = static_cast<int8_t>(static_cast<int>(q));
    }
}

void basinkv_quantize_vec_f16_wht4(const uint16_t* src_f16, const float* wht_signs, int32_t head_dim,
                                   uint8_t* dst_packed, float* out_scale) noexcept {
    if (!src_f16 || !wht_signs || !dst_packed || !out_scale || !basinkv_wht_dim_supported(head_dim)) return;
    float v[512];
    for (int32_t d = 0; d < head_dim; ++d) {
        v[d] = f16_bits_to_f32(src_f16[d]) * wht_signs[d];
    }
    float inv_sqrt = 0.125f;
    if (head_dim == 64 || head_dim == 128 || head_dim == 256 || head_dim == 512) {
        fwht_inplace_f32(v, head_dim);
        inv_sqrt = (head_dim == 512) ? 0.04419417382415922f :
                   (head_dim == 256) ? 0.0625f :
                   (head_dim == 128) ? 0.08838834764831845f :
                                       0.125f;
    } else {
        // 64-element block-diagonal orthonormal FWHT for D in {192, 320}
        for (int32_t off = 0; off < head_dim; off += 64) {
            fwht_inplace_f32(v + off, 64);
        }
        inv_sqrt = 0.125f;
    }
    float lm = 0.0f;
    for (int32_t d = 0; d < head_dim; ++d) {
        v[d] *= inv_sqrt;
        const float a = std::fabs(v[d]);
        if (std::isnan(a) || a > lm) lm = a;
    }
    const float scale = std::fmax(lm / 7.0f, 1e-30f);
    *out_scale = scale;
    const int32_t half_d = head_dim / 2;
    for (int32_t p = 0; p < half_d; ++p) {
        const int q0 = static_cast<int>(std::fmin(std::fmax(std::rintf(v[2 * p] / scale), -7.0f), 7.0f));
        const int q1 = static_cast<int>(std::fmin(std::fmax(std::rintf(v[2 * p + 1] / scale), -7.0f), 7.0f));
        dst_packed[p] = static_cast<uint8_t>(((q0 + 8) & 0xF) | (((q1 + 8) & 0xF) << 4));
    }
}

void basinkv_partition_window(int32_t resident_tokens, int32_t block_size,
                              int32_t& sink_blocks, int32_t& sparse_blocks, int32_t& local_blocks) {
    if (block_size <= 0) block_size = 16;
    if (resident_tokens < 256 || resident_tokens % 256 != 0)
        throw std::invalid_argument("--basinkv-resident must be a positive multiple of 256 (e.g. 2048, 4096)");
    const int32_t W = resident_tokens / block_size;
    if (W < 8)
        throw std::invalid_argument("--basinkv-resident is too small for block_size");
    if (W >= 24) {
        sink_blocks   = 4;
        local_blocks  = 12;
        sparse_blocks = W - sink_blocks - local_blocks;
    } else {
        // Compact window (e.g. 256 tokens -> W = 16 blocks at B = 16): 2 sink + 10 sparse + 4 local
        sink_blocks   = std::min<int32_t>(4, std::max<int32_t>(1, W / 8));
        local_blocks  = std::min<int32_t>(12, std::max<int32_t>(2, W / 4));
        sparse_blocks = W - sink_blocks - local_blocks;
    }
    if (sparse_blocks < 1 || sparse_blocks > kMaxSparseSlots)
        throw std::invalid_argument("--basinkv-resident yields unsupported sparse block count (1..2048)");
}

BasinIndexMode basinkv_parse_index_mode(const std::string& name) {
    if (name == "quest" || name == "quest_int8" || name == "int8") return BasinIndexMode::kQuestInt8;
    if (name == "sphere" || name == "sphere_int4") return BasinIndexMode::kSphereInt4;
    throw std::invalid_argument("--basinkv-index " + name + ": unknown mode (use quest or sphere)");
}

BasinHostQuant basinkv_parse_host_quant(const std::string& name) {
    if (name == "int8") return BasinHostQuant::kInt8;
    if (name == "wht_int4" || name == "wht4") return BasinHostQuant::kWhtInt4;
    throw std::invalid_argument("--basinkv-kv-quant " + name + ": unknown format (use int8 or wht_int4)");
}

BasinHotQuant basinkv_parse_hot_quant(const std::string& name) {
    if (name == "fp16" || name == "f16") return BasinHotQuant::kF16;
    if (name == "q8_0" || name == "q8") return BasinHotQuant::kQ8_0;
    throw std::invalid_argument("--basinkv-hot-quant " + name + ": unknown format (use fp16 or q8_0)");
}

const char* basinkv_index_mode_name(BasinIndexMode mode) noexcept {
    return mode == BasinIndexMode::kSphereInt4 ? "sphere" : "quest";
}

const char* basinkv_host_quant_name(BasinHostQuant mode) noexcept {
    return mode == BasinHostQuant::kWhtInt4 ? "wht_int4" : "int8";
}

const char* basinkv_hot_quant_name(BasinHotQuant mode) noexcept {
    return mode == BasinHotQuant::kQ8_0 ? "q8_0" : "fp16";
}

void basinkv_dequant_q8_rows_to_f16(const int8_t* codes, const uint16_t* scales, int32_t n_rows,
                                    int32_t n_head_kv, int32_t head_dim, uint16_t* dst_f16) noexcept {
    if (!codes || !scales || !dst_f16 || n_rows <= 0 || n_head_kv <= 0 || head_dim <= 0 || (head_dim % 32) != 0)
        return;
    const int64_t n_groups = static_cast<int64_t>(n_rows) * static_cast<int64_t>(n_head_kv) * static_cast<int64_t>(head_dim / 32);
    for (int64_t g = 0; g < n_groups; ++g) {
        const float sc = f16_bits_to_f32(scales[static_cast<size_t>(g)]);
        const int8_t* c = codes + static_cast<size_t>(g) * 32u;
        uint16_t* o = dst_f16 + static_cast<size_t>(g) * 32u;
        for (int j = 0; j < 32; ++j) {
            o[j] = f32_to_f16_bits(static_cast<float>(c[j]) * sc);
        }
    }
}

void basinkv_quantize_f16_rows_to_q8(const uint16_t* src_f16, int32_t n_rows, int32_t n_head_kv,
                                     int32_t head_dim, int8_t* dst_codes, uint16_t* dst_scales) noexcept {
    if (!src_f16 || !dst_codes || !dst_scales || n_rows <= 0 || n_head_kv <= 0 || head_dim <= 0 || (head_dim % 32) != 0)
        return;
    const int64_t n_groups = static_cast<int64_t>(n_rows) * static_cast<int64_t>(n_head_kv) * static_cast<int64_t>(head_dim / 32);
    for (int64_t g = 0; g < n_groups; ++g) {
        const uint16_t* s = src_f16 + static_cast<size_t>(g) * 32u;
        float vals[32];
        float amax = 0.0f;
        for (int j = 0; j < 32; ++j) {
            vals[j] = f16_bits_to_f32(s[j]);
            const float a = std::fabs(vals[j]);
            if (a > amax) amax = a;
        }
        const float d = amax / 127.0f;
        const float inv = (d > 0.0f) ? (1.0f / d) : 0.0f;
        dst_scales[static_cast<size_t>(g)] = f32_to_f16_bits(d);
        int8_t* c = dst_codes + static_cast<size_t>(g) * 32u;
        for (int j = 0; j < 32; ++j) {
            const float q = std::fmin(std::fmax(std::rintf(vals[j] * inv), -127.0f), 127.0f);
            c[j] = static_cast<int8_t>(static_cast<int>(q));
        }
    }
}

void basinkv_validate_config(const BasinKvConfig& cfg) {
    if (cfg.n_layers < 1) throw std::invalid_argument("BasinKV: n_layers must be >= 1");
    if (cfg.n_head_kv < 1 || cfg.n_head_q < cfg.n_head_kv || (cfg.n_head_q % cfg.n_head_kv) != 0)
        throw std::invalid_argument("BasinKV: n_head_q must be a positive multiple of n_head_kv");
    if (cfg.head_dim < 16 || cfg.head_dim > 2048 || (cfg.head_dim % 4) != 0)
        throw std::invalid_argument("BasinKV: head_dim must be a multiple of 4 in [16, 2048]");
    if (cfg.block_size < 1 || cfg.block_size > 256)
        throw std::invalid_argument("BasinKV: block_size must be in [1, 256]");
    if (cfg.sink_blocks < 0)
        throw std::invalid_argument("BasinKV: sink_blocks must be >= 0");
    if (cfg.local_blocks < 2)
        throw std::invalid_argument("BasinKV: local_blocks must be >= 2 (at least 1 ring + 1 tail)");
    if (cfg.sparse_blocks < 0 || cfg.sparse_blocks > kMaxSparseSlots)
        throw std::invalid_argument("BasinKV: sparse_blocks must be in [0, 2048]");
    if (cfg.resident_blocks() < 3)
        throw std::invalid_argument("BasinKV: resident_blocks must be >= 3");
    if (cfg.max_seq_len < cfg.block_size)
        throw std::invalid_argument("BasinKV: max_seq_len must be >= block_size");
    if (cfg.transfer_cap < 1 || cfg.transfer_cap > kMaxTransferCap)
        throw std::invalid_argument("BasinKV: transfer_cap must be in [1, 64]");
    if (cfg.quest_alpha >= 0.0f && (!std::isfinite(cfg.quest_alpha) || cfg.quest_alpha > 1.0f))
        throw std::invalid_argument("BasinKV: quest_alpha must be in [0, 1] or negative (auto)");
    if (!std::isfinite(cfg.sphere_beta) || cfg.sphere_beta < 0.0f)
        throw std::invalid_argument("BasinKV: sphere_beta must be finite and >= 0");
    if ((cfg.index_mode == BasinIndexMode::kSphereInt4 || cfg.host_quant == BasinHostQuant::kWhtInt4) &&
        !basinkv_wht_dim_supported(cfg.head_dim)) {
        throw std::invalid_argument("BasinKV: SphereIndex / WHT-INT4 require head_dim in {64, 128, 192, 256, 320, 512}");
    }
    if (cfg.hot_quant == BasinHotQuant::kQ8_0 && (cfg.head_dim % 32) != 0) {
        throw std::invalid_argument("BasinKV: Q8_0 hot slab requires head_dim to be a multiple of 32");
    }
}

BasinKvFootprint basinkv_estimate_footprint(const BasinKvConfig& cfg) noexcept {
    BasinKvFootprint fp;
    if (cfg.n_layers <= 0 || cfg.n_head_kv <= 0 || cfg.head_dim <= 0 || cfg.block_size <= 0 || cfg.max_seq_len <= 0)
        return fp;
    const size_t L  = static_cast<size_t>(cfg.n_layers);
    const size_t Hq = static_cast<size_t>(cfg.n_head_q);
    const size_t Hk = static_cast<size_t>(cfg.n_head_kv);
    const size_t D  = static_cast<size_t>(cfg.head_dim);
    const size_t B  = static_cast<size_t>(cfg.block_size);
    const size_t W  = static_cast<size_t>(cfg.resident_blocks());
    const size_t M  = static_cast<size_t>(cfg.max_blocks());
    const size_t C  = static_cast<size_t>(cfg.transfer_cap);
    const size_t plan_cap = std::max<size_t>(C, static_cast<size_t>(kMaxTransferCap));

    // GPU hot slab: K and V, [W * B, H_kv, D] per layer in FP16 or Q8_0 (1 B/elem + 2 B/32 elems)
    if (cfg.hot_quant == BasinHotQuant::kQ8_0) {
        const size_t n_groups = D / 32u;
        fp.gpu_hot_kv_bytes = L * 2u * W * B * Hk * (D * sizeof(int8_t) + n_groups * sizeof(uint16_t));
    } else {
        fp.gpu_hot_kv_bytes = L * 2u * W * B * Hk * D * sizeof(uint16_t);
    }

    // GPU block summary index. Only layers at or above `summary_first_layer` keep one: trunk layers
    // under --basinkv-qsa are scored with the model's own indexer and never read the summary.
    const size_t Ls = static_cast<size_t>(std::max<int32_t>(0, L - std::min<int32_t>(L, cfg.summary_first_layer)));
    if (cfg.index_mode == BasinIndexMode::kSphereInt4) {
        fp.gpu_index_bytes = Ls * Hk * M * (D / 2u + sizeof(float) + 2u * sizeof(uint16_t)) + D * sizeof(float);
    } else {
        fp.gpu_index_bytes = Ls * Hk * M * (2u * D + 2u * sizeof(float)) + Ls * 2u * Hk * D * sizeof(float);
    }

    // Metadata: page tables, LRS, transfer plans, q_staging, optional per-layer external scores, scores scratch
    const size_t per_layer_meta =
        Hk * W * (sizeof(int32_t) + sizeof(int64_t)) +             // gpu_to_cpu + last_selected_step
        Hk * M * sizeof(int32_t) +                                 // cpu_to_gpu
        Hk * plan_cap * (2u * sizeof(int32_t) + sizeof(uint8_t)) + // src/dst/valid plan (sized for cap_override <= 64)
        Hq * D * sizeof(float) +                                   // q_staging
        (cfg.external_scores ? Hk * M * sizeof(float) : 0u) +      // per-layer external score plane (--basinkv-qsa)
        64u;                                                       // device scalars
    const size_t shared_meta = Hk * M * sizeof(float);      // shared scores scratch
    fp.gpu_meta_bytes  = L * per_layer_meta + shared_meta;
    fp.gpu_total_bytes = fp.gpu_hot_kv_bytes + fp.gpu_index_bytes + fp.gpu_meta_bytes;

    // Pinned host KV: [H_kv, M, B, host_kv_dim] + scales [H_kv, M, B] for both K and V
    const size_t hd = static_cast<size_t>(cfg.host_kv_dim());
    fp.host_pinned_bytes = L * 2u * Hk * M * B * (hd + sizeof(float));
    return fp;
}

BasinKvFootprint basinkv_estimate_footprint(const BasinKvConfig& cfg, bool paged) noexcept {
    BasinKvFootprint fp = basinkv_estimate_footprint(cfg);
    if (!paged || fp.gpu_total_bytes == 0u) return fp;
    const size_t L  = static_cast<size_t>(cfg.n_layers);
    const size_t M  = static_cast<size_t>(cfg.max_blocks());
    // Cold tier moves to the shared BasinKvBlockStore. Each layer adds its block table [M] and one
    // flush staging block (codes + scales for K and V).
    fp.host_pinned_bytes = 0u;
    fp.gpu_meta_bytes += L * (M * sizeof(int32_t) + cfg.phys_block_bytes());
    fp.gpu_total_bytes = fp.gpu_hot_kv_bytes + fp.gpu_index_bytes + fp.gpu_meta_bytes;
    return fp;
}

int64_t basinkv_parse_pool_mib(const std::string& value) {
    if (value == "auto") return -1;
    if (value == "0" || value == "off" || value == "none") return 0;
    const std::string bad = "--basinkv-pool-mib " + value + ": expected 0, off, auto or a positive number of MiB";
    if (value.empty() || value.size() > 12) throw std::invalid_argument(bad);
    int64_t parsed = 0;
    for (char c : value) {
        if (c < '0' || c > '9') throw std::invalid_argument(bad);
        parsed = parsed * 10 + (c - '0');
    }
    return parsed;
}

int32_t basinkv_resolve_pool_blocks(const BasinKvConfig& cfg, int32_t n_seqs, int64_t pool_mib,
                                    int32_t pool_blocks) {
    const size_t blk_bytes = cfg.phys_block_bytes();
    if (blk_bytes == 0u || n_seqs < 1 || cfg.n_layers < 1 || cfg.max_blocks() < 1)
        throw std::invalid_argument("BasinKV: invalid geometry for paged pool sizing");
    if (pool_blocks < 0) throw std::invalid_argument("BasinKV: pool_blocks must be >= 0");
    if (pool_mib < -1) throw std::invalid_argument("--basinkv-pool-mib must be 0, auto (-1) or a positive MiB count");

    const int64_t S = n_seqs;
    const int64_t L = cfg.n_layers;
    const int64_t M = cfg.max_blocks();
    const int64_t W = cfg.resident_blocks();
    const int64_t static_total = S * L * M;
    const int64_t floor_blks   = std::min<int64_t>(static_total, L * std::min<int64_t>(M, W + 4));

    int64_t cap = 0;
    if (pool_blocks > 0) {
        cap = pool_blocks;
        const int64_t test_floor = std::min<int64_t>(static_total, L * 2);
        if (cap < test_floor)
            throw std::invalid_argument("BasinKV: pool_blocks is below the minimum usable floor (" +
                                        std::to_string(test_floor) + " blocks)");
        cap = std::min<int64_t>(cap, static_total);
    } else if (pool_mib == -1) {
        // Auto: 1.5x one sequence's full cold tier, clamped to [256, 512] MiB, at most the static total.
        const uint64_t one_seq = static_cast<uint64_t>(L) * static_cast<uint64_t>(M) * blk_bytes;
        const uint64_t raw_mib = ((one_seq * 3ULL / 2ULL) + ((1ULL << 20) - 1ULL)) >> 20;
        const uint64_t mib     = std::clamp<uint64_t>(raw_mib, 256ULL, 512ULL);
        cap = static_cast<int64_t>((mib << 20) / blk_bytes);
        cap = std::max<int64_t>(std::min<int64_t>(cap, static_total), floor_blks);
    } else if (pool_mib > 0) {
        if (static_cast<uint64_t>(pool_mib) > (UINT64_MAX >> 21))
            throw std::invalid_argument("--basinkv-pool-mib " + std::to_string(pool_mib) + " is too large");
        cap = static_cast<int64_t>((static_cast<uint64_t>(pool_mib) << 20) / blk_bytes);
        if (cap < floor_blks) {
            const uint64_t min_mib = ((static_cast<uint64_t>(floor_blks) * blk_bytes) + ((1ULL << 20) - 1ULL)) >> 20;
            throw std::invalid_argument("--basinkv-pool-mib " + std::to_string(pool_mib) +
                                        " is too small for this geometry (need at least " +
                                        std::to_string(std::max<uint64_t>(1ULL, min_mib)) + " MiB / " +
                                        std::to_string(floor_blks) + " physical blocks)");
        }
        cap = std::min<int64_t>(cap, static_total);
    } else {
        throw std::invalid_argument("BasinKV: paged pool needs --basinkv-pool-mib auto or a MiB count");
    }
    if (cap < 1 || cap > INT32_MAX)
        throw std::invalid_argument("BasinKV: resolved pool_blocks out of int32 range");
    return static_cast<int32_t>(cap);
}

#if defined(STRATA_BASINKV_HOST_ONLY)
// Host-only stub for CPU-only unit tests (Metal links engine/metal/src/poly/basinkv.cpp;
// CUDA and HIP link engine/src/poly/basinkv.cu).
struct BasinKvPool::Impl {
    BasinKvConfig cfg;
};

bool basinkv_gpu_available() noexcept { return false; }

BasinKvPool::BasinKvPool() : impl_(std::make_unique<Impl>()) {}
BasinKvPool::~BasinKvPool() = default;

void BasinKvPool::init(const BasinKvConfig&) {
    throw std::runtime_error("BasinKV requires a CUDA, HIP, or Metal build");
}
void BasinKvPool::init(const BasinKvConfig& cfg, std::shared_ptr<BasinKvBlockStore> store) {
    if (store) throw std::runtime_error("paged BasinKV requires a CUDA or Metal build");
    init(cfg);
}
void BasinKvPool::destroy() {}
bool BasinKvPool::is_paged() const noexcept { return false; }
const std::shared_ptr<BasinKvBlockStore>& BasinKvPool::store() const noexcept {
    static const std::shared_ptr<BasinKvBlockStore> none;
    return none;
}
int32_t BasinKvPool::blocks_needed(int32_t) const noexcept { return 0; }
int32_t BasinKvPool::blocks_needed_to(int32_t) const noexcept { return 0; }
void BasinKvPool::set_seq_tag(int32_t) noexcept {}
int32_t BasinKvPool::seq_tag() const noexcept { return -1; }
uint64_t BasinKvPool::capture_prefix_cow(int32_t, void*) { return 0; }
bool BasinKvPool::mount_prefix_cow(uint64_t, int32_t, void*) { return false; }
void BasinKvPool::read_block_table(int32_t, std::vector<int32_t>& table, void*) { table.clear(); }
#if !defined(STRATA_GPU_METAL)
void BasinKvPool::preflight_import_all_layers(int32_t, int32_t, int32_t, void*) {}
#endif

struct BasinKvBlockStore::Impl {};
BasinKvBlockStore::BasinKvBlockStore() = default;
BasinKvBlockStore::~BasinKvBlockStore() = default;
std::shared_ptr<BasinKvBlockStore> BasinKvBlockStore::create(const BasinKvConfig&, int32_t, int64_t, int32_t) {
    throw std::runtime_error("paged BasinKV requires a CUDA or Metal build");
}
int32_t BasinKvBlockStore::capacity_blocks() const noexcept { return 0; }
int32_t BasinKvBlockStore::free_blocks(void*) { return 0; }
size_t BasinKvBlockStore::host_bytes() const noexcept { return 0; }
void BasinKvBlockStore::reserve(int32_t, void*, bool) {}
#if !defined(STRATA_GPU_METAL)
void BasinKvBlockStore::reserve_for_pools(const std::vector<BasinKvPool*>&, const std::vector<int32_t>&, void*) {}
#endif
bool BasinKvBlockStore::has_prefix(uint64_t) const noexcept { return false; }
size_t BasinKvBlockStore::prefix_bytes(uint64_t) const noexcept { return 0; }
void BasinKvBlockStore::release_prefix(uint64_t, void*) {}
bool BasinKvBlockStore::evict_lru_prefix(void*) { return false; }
void BasinKvBlockStore::test_fail_commit_after(int32_t, int32_t) noexcept {}
std::vector<int32_t> BasinKvBlockStore::take_lost() noexcept { return {}; }
void BasinKvBlockStore::defer_lost(const std::vector<int32_t>&) {}
BasinKvBlockStore::Accounting BasinKvBlockStore::verify(void*) { return {}; }
bool BasinKvPool::is_initialized() const noexcept { return false; }
bool BasinKvPool::is_using_uva() const noexcept { return false; }
const BasinKvConfig& BasinKvPool::config() const noexcept { return impl_->cfg; }
BasinKvFootprint BasinKvPool::footprint() const noexcept { return {}; }
uint64_t BasinKvPool::vram_bytes() const noexcept { return 0; }
void BasinKvPool::reset_all(void*) {}
void BasinKvPool::reset_layer(int32_t, void*) {}
void BasinKvPool::truncate_all(int32_t, void*) {}
void BasinKvPool::truncate_layer(int32_t, int32_t, void*) {}
uint16_t* BasinKvPool::hot_k(int32_t) const noexcept { return nullptr; }
uint16_t* BasinKvPool::hot_v(int32_t) const noexcept { return nullptr; }
BasinHotQuant BasinKvPool::hot_quant() const noexcept { return impl_ ? impl_->cfg.hot_quant : BasinHotQuant::kF16; }
int8_t*   BasinKvPool::hot_k_q8(int32_t) const noexcept { return nullptr; }
int8_t*   BasinKvPool::hot_v_q8(int32_t) const noexcept { return nullptr; }
uint16_t* BasinKvPool::hot_k_scale(int32_t) const noexcept { return nullptr; }
uint16_t* BasinKvPool::hot_v_scale(int32_t) const noexcept { return nullptr; }
const long long* BasinKvPool::d_eff_pos(int32_t) const noexcept { return nullptr; }
const int32_t* BasinKvPool::d_gpu_to_cpu(int32_t) const noexcept { return nullptr; }
int64_t BasinKvPool::effective_pos(int64_t pos) const noexcept { return pos; }
int32_t BasinKvPool::seq_len(int32_t) const noexcept { return 0; }
int32_t BasinKvPool::resident_tokens() const noexcept { return 0; }
void BasinKvPool::wait_layer_ready(int32_t, void*) {}
void BasinKvPool::join_all_pending(void*) {}
void BasinKvPool::join_bg_in_capture(void*) {}
void BasinKvPool::mark_device_state_dirty() noexcept {}
void BasinKvPool::sync_host_state(void*) {}
void BasinKvPool::prepare_for_graph(void*) {}
void BasinKvPool::sync_background() {}
void BasinKvPool::append_prefill_chunk_f32(int32_t, const float*, const float*, int32_t, int32_t, void*, bool) {
    throw std::runtime_error("BasinKV is not supported on this backend");
}
void BasinKvPool::materialize_range_f16(int32_t, int32_t, int32_t, uint16_t*, uint16_t*, void*) {
    throw std::runtime_error("BasinKV is not supported on this backend");
}
void BasinKvPool::materialize_blocks_f16(int32_t, const int32_t*, int32_t, uint16_t*, uint16_t*, void*) {
    throw std::runtime_error("BasinKV is not supported on this backend");
}
void BasinKvPool::append_decode_token_f32(int32_t, const float*, const float*, int32_t, void*) {
    throw std::runtime_error("BasinKV is not supported on this backend");
}
void BasinKvPool::submit_lookahead_f32(int32_t, const float*, void*, int32_t, int32_t) {
    throw std::runtime_error("BasinKV is not supported on this backend");
}
float* BasinKvPool::external_scores_buffer(int32_t) const noexcept { return nullptr; }
void BasinKvPool::submit_select_from_scores(int32_t, const float*, void*, int32_t, int32_t) {
    throw std::runtime_error("BasinKV is not supported on this backend");
}
void basinkv_qsa_reduce_blocks(const float*, int32_t, float*, int32_t, int32_t, int32_t, int32_t, void*) {
    throw std::runtime_error("BasinKV is not supported on this backend");
}
void BasinKvPool::append_decode_token_graph_f32(int32_t, const float*, const float*, const long long*, void*) {
    throw std::runtime_error("BasinKV is not supported on this backend");
}
void BasinKvPool::submit_lookahead_graph_f32(int32_t, const float*, void*, int32_t, int32_t) {
    throw std::runtime_error("BasinKV is not supported on this backend");
}
void BasinKvPool::export_rows_f16(int32_t, int32_t, int32_t, uint16_t*, uint16_t*, void*) {
    throw std::runtime_error("BasinKV is not supported on this backend");
}
void BasinKvPool::import_rows_f16(int32_t, const uint16_t*, const uint16_t*, int32_t, int32_t, void*) {
    throw std::runtime_error("BasinKV is not supported on this backend");
}
void BasinKvPool::pad_zeros_to(int32_t, int32_t, void*) {
    throw std::runtime_error("BasinKV is not supported on this backend");
}
void BasinKvPool::copy_from(const BasinKvPool&, void*) {
    throw std::runtime_error("BasinKV is not supported on this backend");
}
size_t BasinKvPool::packed_row_bytes() const noexcept {
    return basinkv_packed_row_bytes(impl_->cfg.n_head_kv, impl_->cfg.head_dim, impl_->cfg.host_quant);
}
void BasinKvPool::export_rows_packed(int32_t, int32_t, int32_t, uint8_t*, void*) {
    throw std::runtime_error("BasinKV is not supported on this backend");
}
void BasinKvPool::import_rows_packed(int32_t, const uint8_t*, int32_t, int32_t, void*) {
    throw std::runtime_error("BasinKV is not supported on this backend");
}
void BasinKvPool::score_layer_f32(int32_t, const float*, float*, void*) {
    throw std::runtime_error("BasinKV is not supported on this backend");
}
void BasinKvPool::run_select_from_scores(int32_t, const float*, int32_t, int32_t, int64_t, int32_t, void*) {
    throw std::runtime_error("BasinKV is not supported on this backend");
}
void BasinKvPool::read_page_tables(int32_t, std::vector<int32_t>&, std::vector<int32_t>&, void*) {
    throw std::runtime_error("BasinKV is not supported on this backend");
}
void BasinKvPool::read_quest_index(int32_t, std::vector<int8_t>&, std::vector<int8_t>&,
                                   std::vector<float>&, std::vector<float>&, void*) {
    throw std::runtime_error("BasinKV is not supported on this backend");
}
void BasinKvPool::read_sphere_index(int32_t, std::vector<uint8_t>&, std::vector<float>&,
                                    std::vector<uint16_t>&, void*) {
    throw std::runtime_error("BasinKV is not supported on this backend");
}
uint64_t BasinKvPool::read_admitted_count(int32_t, void*) { return 0; }
#endif

}  // namespace strata::poly
