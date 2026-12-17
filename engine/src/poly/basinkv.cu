// src/poly/basinkv.cu - CUDA / HIP implementation of BasinKV sparse KV offload & lookahead prefetch
// for strata-poly (native row-major NHD FP16 hot slabs, Quest INT8 & SphereIndex INT4 block indices,
// INT8 & WHT-INT4 pinned host KV tiers, fused Radix Top-K + LRS eviction, CUDA-graph-safe decode).
//
// Attribution: clean-room strata-poly implementation inspired by BasinKV (Zellige AI, Apache-2.0)
// and OasisKV (Xiao, Cho, et al., arXiv:2608.08097, 2026).
#include "basinkv.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace strata::poly {
namespace {

constexpr int32_t kMaxSparseSlots = 2048;
constexpr int32_t kMaxTransferCap = 64;
constexpr int32_t kPrefillTile    = 256;   // blocks per non-UVA staging tile

// Strict outward-rounding scale factor: (1 + 2^-20) / 127, paired with 1-ULP IEEE-754 guard.
constexpr float kQuestScaleFactor = static_cast<float>((1.0 + (1.0 / 1048576.0)) / 127.0);

inline void bck(cudaError_t err, const char* what) {
    if (err == cudaSuccess) return;
    cudaGetLastError();
    throw std::runtime_error(std::string("BasinKV: ") + what + ": " + cudaGetErrorString(err));
}

struct ScopedDevice {
    int prev = -1;
    bool switched = false;
    explicit ScopedDevice(int target) {
        if (target < 0) return;
        bck(cudaGetDevice(&prev), "cudaGetDevice");
        if (prev != target) {
            bck(cudaSetDevice(target), "cudaSetDevice");
            switched = true;
        }
    }
    ~ScopedDevice() {
        if (switched && prev >= 0) (void) cudaSetDevice(prev);
    }
    ScopedDevice(const ScopedDevice&) = delete;
    ScopedDevice& operator=(const ScopedDevice&) = delete;
};

inline cudaStream_t to_stream(void* s) noexcept { return static_cast<cudaStream_t>(s); }

// ---- 32-lane logical-warp primitives (CUDA + HIP wave32/wave64 safe) ----

template <typename T>
__device__ __forceinline__ T b_shfl_xor_32(T v, int mask) {
    return __shfl_xor_sync(0xffffffffu, v, mask, 32);
}

template <typename T>
__device__ __forceinline__ T b_shfl_down_32(T v, unsigned int delta) {
    return __shfl_down_sync(0xffffffffu, v, delta, 32);
}

template <typename T>
__device__ __forceinline__ T b_shfl_xor_width(T v, int mask, int width, unsigned int cuda_mask) {
#if defined(STRATA_USE_HIP)
    (void) cuda_mask;
    return __shfl_xor(v, mask, width);
#else
    return __shfl_xor_sync(cuda_mask, v, mask, width);
#endif
}

__device__ __forceinline__ uint32_t b_ballot_32(bool pred) {
#if defined(STRATA_USE_HIP) && defined(__AMDGCN_WAVEFRONT_SIZE) && (__AMDGCN_WAVEFRONT_SIZE == 64)
    return static_cast<uint32_t>(static_cast<unsigned long long>(__ballot(pred)) >> (__lane_id() & 32u));
#else
    return __ballot_sync(0xffffffffu, pred);
#endif
}

__device__ __forceinline__ float warp_sum_f32(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += b_shfl_down_32(v, off);
    return v;
}

__device__ __forceinline__ float warp_max_all_f32(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float o = b_shfl_xor_32(v, off);
        if (isnan(o) || o > v) v = o;
    }
    return v;
}

template <typename T>
__device__ __forceinline__ float to_f32(T x);
template <> __device__ __forceinline__ float to_f32<half>(half x) { return __half2float(x); }
template <> __device__ __forceinline__ float to_f32<float>(float x) { return x; }

template <typename T>
__device__ __forceinline__ float2 load_pair_f32(const T* p) {
    return make_float2(to_f32(p[0]), to_f32(p[1]));
}
template <>
__device__ __forceinline__ float2 load_pair_f32<half>(const half* p) {
    if ((reinterpret_cast<uintptr_t>(p) & 3u) == 0u) return __half22float2(*reinterpret_cast<const half2*>(p));
    return make_float2(__half2float(p[0]), __half2float(p[1]));
}
template <>
__device__ __forceinline__ float2 load_pair_f32<float>(const float* p) {
    if ((reinterpret_cast<uintptr_t>(p) & 7u) == 0u) return *reinterpret_cast<const float2*>(p);
    return make_float2(p[0], p[1]);
}

// ---- In-register orthonormal Walsh-Hadamard Transform across a 32-lane warp ----
// Full-D orthonormal WHT for power-of-2 D in {64, 128, 256, 512};
// 64-element block-diagonal orthonormal WHT for D in {192, 320}.
template <int D_CONST>
__device__ __forceinline__ void warp_wht_inplace(float* v, int lane) {
    constexpr int C = D_CONST / 64;
#pragma unroll
    for (int c = 0; c < C; ++c) {
        float a = v[2 * c], b = v[2 * c + 1];
        v[2 * c]     = a + b;
        v[2 * c + 1] = a - b;
    }
#pragma unroll
    for (int mask = 1; mask < 32; mask <<= 1) {
        const bool hi = (lane & mask) != 0;
#pragma unroll
        for (int i = 0; i < 2 * C; ++i) {
            float x = v[i];
            float o = b_shfl_xor_32(x, mask);
            v[i] = hi ? (o - x) : (x + o);
        }
    }
    if constexpr (D_CONST == 128) {
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            float a = v[r], b = v[2 + r];
            v[r] = a + b;
            v[2 + r] = a - b;
        }
    } else if constexpr (D_CONST == 256) {
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            float a0 = v[r], b0 = v[2 + r];
            v[r] = a0 + b0; v[2 + r] = a0 - b0;
            float a1 = v[4 + r], b1 = v[6 + r];
            v[4 + r] = a1 + b1; v[6 + r] = a1 - b1;
        }
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            float a = v[r], b = v[4 + r];
            v[r] = a + b; v[4 + r] = a - b;
        }
    } else if constexpr (D_CONST == 512) {
#pragma unroll
        for (int base = 0; base < 16; base += 4)
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                float a = v[base + r], b = v[base + 2 + r];
                v[base + r] = a + b; v[base + 2 + r] = a - b;
            }
#pragma unroll
        for (int base = 0; base < 16; base += 8)
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                float a = v[base + r], b = v[base + 4 + r];
                v[base + r] = a + b; v[base + 4 + r] = a - b;
            }
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            float a = v[r], b = v[8 + r];
            v[r] = a + b; v[8 + r] = a - b;
        }
    }
    constexpr float inv_sqrt =
        (D_CONST == 512) ? 0.04419417382415922f :
        (D_CONST == 256) ? 0.0625f :
        (D_CONST == 128) ? 0.08838834764831845f :
                           0.125f;
#pragma unroll
    for (int i = 0; i < 2 * C; ++i) v[i] *= inv_sqrt;
}

__device__ __forceinline__ void unpack_u32_to_8f(uint32_t w, float* dst) {
    dst[0] = static_cast<float>(static_cast<int>((w      ) & 0xFu) - 8);
    dst[1] = static_cast<float>(static_cast<int>((w >>  4) & 0xFu) - 8);
    dst[2] = static_cast<float>(static_cast<int>((w >>  8) & 0xFu) - 8);
    dst[3] = static_cast<float>(static_cast<int>((w >> 12) & 0xFu) - 8);
    dst[4] = static_cast<float>(static_cast<int>((w >> 16) & 0xFu) - 8);
    dst[5] = static_cast<float>(static_cast<int>((w >> 20) & 0xFu) - 8);
    dst[6] = static_cast<float>(static_cast<int>((w >> 24) & 0xFu) - 8);
    dst[7] = static_cast<float>(static_cast<int>((w >> 28) & 0xFu) - 8);
}

// ---- Per-token INT8 and WHT-INT4 quantize/dequantize (1 warp per token) ----

template <typename IN_T>
__device__ __forceinline__ void quantize_token_int8_warp(
    const IN_T* __restrict__ tk, const IN_T* __restrict__ tv,
    int8_t* __restrict__ dtk, int8_t* __restrict__ dtv,
    float* __restrict__ out_sk, float* __restrict__ out_sv,
    int32_t D, int lane
) {
    float mk = 0.0f, mv = 0.0f;
    for (int32_t d = lane; d < D; d += 32) {
        float fk = fabsf(to_f32(tk[d]));
        float fv = fabsf(to_f32(tv[d]));
        if (fk > mk) mk = fk;
        if (fv > mv) mv = fv;
    }
    mk = warp_max_all_f32(mk);
    mv = warp_max_all_f32(mv);
    float sk = fmaxf(__fdiv_rn(mk, 127.0f), 1e-7f);
    float sv = fmaxf(__fdiv_rn(mv, 127.0f), 1e-7f);
    float inv_sk = __fdiv_rn(1.0f, sk);
    float inv_sv = __fdiv_rn(1.0f, sv);
    if (lane == 0) {
        *out_sk = sk;
        *out_sv = sv;
    }
    if ((D & 3) == 0 && (((reinterpret_cast<uintptr_t>(dtk) | reinterpret_cast<uintptr_t>(dtv)) & 3u) == 0u)) {
        int32_t vecs = D >> 2;
        uint32_t* dk4 = reinterpret_cast<uint32_t*>(dtk);
        uint32_t* dv4 = reinterpret_cast<uint32_t*>(dtv);
        for (int32_t v = lane; v < vecs; v += 32) {
            int32_t base = v << 2;
            int8_t ck[4], cv[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                ck[i] = static_cast<int8_t>(fminf(fmaxf(rintf(to_f32(tk[base + i]) * inv_sk), -127.0f), 127.0f));
                cv[i] = static_cast<int8_t>(fminf(fmaxf(rintf(to_f32(tv[base + i]) * inv_sv), -127.0f), 127.0f));
            }
            uint32_t pk = 0u, pv = 0u;
            memcpy(&pk, ck, 4);
            memcpy(&pv, cv, 4);
            dk4[v] = pk;
            dv4[v] = pv;
        }
    } else {
        for (int32_t d = lane; d < D; d += 32) {
            dtk[d] = static_cast<int8_t>(fminf(fmaxf(rintf(to_f32(tk[d]) * inv_sk), -127.0f), 127.0f));
            dtv[d] = static_cast<int8_t>(fminf(fmaxf(rintf(to_f32(tv[d]) * inv_sv), -127.0f), 127.0f));
        }
    }
}

template <typename IN_T, int D_CONST>
__device__ __forceinline__ void quantize_vec_wht4_warp(
    const IN_T* __restrict__ src, const float* __restrict__ signs,
    uint8_t* __restrict__ dst_packed, float* __restrict__ out_scale, int lane
) {
    constexpr int C = D_CONST / 64;
    float v[2 * C];
#pragma unroll
    for (int c = 0; c < C; ++c) {
        int d0 = c * 64 + 2 * lane;
        float2 p = load_pair_f32<IN_T>(src + d0);
        float2 s = load_pair_f32<float>(signs + d0);
        v[2 * c]     = p.x * s.x;
        v[2 * c + 1] = p.y * s.y;
    }
    warp_wht_inplace<D_CONST>(v, lane);
    float lm = 0.0f;
#pragma unroll
    for (int i = 0; i < 2 * C; ++i) {
        float a = fabsf(v[i]);
        if (isnan(a) || a > lm) lm = a;
    }
    float scale = fmaxf(warp_max_all_f32(lm) / 7.0f, 1e-30f);
    if (lane == 0) *out_scale = scale;
#pragma unroll
    for (int c = 0; c < C; ++c) {
        int q0 = static_cast<int>(fminf(fmaxf(rintf(v[2 * c] / scale), -7.0f), 7.0f));
        int q1 = static_cast<int>(fminf(fmaxf(rintf(v[2 * c + 1] / scale), -7.0f), 7.0f));
        dst_packed[c * 32 + lane] = static_cast<uint8_t>(((q0 + 8) & 0xF) | (((q1 + 8) & 0xF) << 4));
    }
}

template <int D_CONST>
__device__ __forceinline__ void dequantize_vec_wht4_to_f16_warp(
    const uint8_t* __restrict__ src_packed, float scale, const float* __restrict__ signs,
    half* __restrict__ dst, int lane
) {
    constexpr int C = D_CONST / 64;
    float v[2 * C];
#pragma unroll
    for (int c = 0; c < C; ++c) {
        uint8_t b = src_packed[c * 32 + lane];
        v[2 * c]     = static_cast<float>(static_cast<int>(b & 0xFu) - 8) * scale;
        v[2 * c + 1] = static_cast<float>(static_cast<int>((b >> 4) & 0xFu) - 8) * scale;
    }
    warp_wht_inplace<D_CONST>(v, lane);
#pragma unroll
    for (int c = 0; c < C; ++c) {
        int d0 = c * 64 + 2 * lane;
        float2 s = load_pair_f32<float>(signs + d0);
        dst[d0]     = __float2half(v[2 * c] * s.x);
        dst[d0 + 1] = __float2half(v[2 * c + 1] * s.y);
    }
}

// ---- Strict outward-rounding Quest INT8 sealer (warp 0 min, warp 1 max) ----

__device__ __forceinline__ void seal_quest_int8_head(
    const float* __restrict__ k_min_f32, const float* __restrict__ k_max_f32,
    int8_t* __restrict__ dst_min, int8_t* __restrict__ dst_max,
    float* __restrict__ dst_smin, float* __restrict__ dst_smax,
    int32_t D, int warp_id, int lane
) {
    if (warp_id == 0) {
        float mx = 0.0f;
        for (int32_t d = lane; d < D; d += 32) {
            float a = fabsf(k_min_f32[d]);
            if (a > mx) mx = a;
        }
        mx = warp_max_all_f32(mx);
        float scale = fmaxf(mx * kQuestScaleFactor, 1e-30f);
        if (lane == 0) *dst_smin = scale;
        for (int32_t d = lane; d < D; d += 32) {
            float x = k_min_f32[d];
            float q = fminf(fmaxf(floorf(__fdiv_rn(x, scale)), -127.0f), 127.0f);
            if (__fmul_rn(q, scale) > x && q > -127.0f) q -= 1.0f;
            dst_min[d] = static_cast<int8_t>(q);
        }
    } else if (warp_id == 1) {
        float mx = 0.0f;
        for (int32_t d = lane; d < D; d += 32) {
            float a = fabsf(k_max_f32[d]);
            if (a > mx) mx = a;
        }
        mx = warp_max_all_f32(mx);
        float scale = fmaxf(mx * kQuestScaleFactor, 1e-30f);
        if (lane == 0) *dst_smax = scale;
        for (int32_t d = lane; d < D; d += 32) {
            float x = k_max_f32[d];
            float q = fminf(fmaxf(ceilf(__fdiv_rn(x, scale)), -127.0f), 127.0f);
            if (__fmul_rn(q, scale) < x && q < 127.0f) q += 1.0f;
            dst_max[d] = static_cast<int8_t>(q);
        }
    }
}

// ---- Warp-level SphereIndex INT4 WHT sealer ----

template <typename T, int D_CONST>
__device__ __forceinline__ void seal_sphere_block_warp(
    const T* __restrict__ k_blk, int64_t tok_stride,
    const float* __restrict__ signs, int32_t B, int32_t rope_dim,
    uint8_t* __restrict__ dst_packed, float* __restrict__ dst_scale, half* __restrict__ dst_radii,
    int lane
) {
    constexpr int C = D_CONST / 64;
    float mu[2 * C];
#pragma unroll
    for (int i = 0; i < 2 * C; ++i) mu[i] = 0.0f;

    for (int32_t t = 0; t < B; ++t) {
        const T* row = k_blk + static_cast<int64_t>(t) * tok_stride;
#pragma unroll
        for (int c = 0; c < C; ++c) {
            int d0 = c * 64 + 2 * lane;
            float2 p = load_pair_f32<T>(row + d0);
            mu[2 * c]     += p.x;
            mu[2 * c + 1] += p.y;
        }
    }
    const float inv_B = 1.0f / static_cast<float>(B);
#pragma unroll
    for (int i = 0; i < 2 * C; ++i) mu[i] *= inv_B;

    float max_sq_rope = 0.0f, max_sq_nope = 0.0f;
    if (B > 1) {
        for (int32_t t = 0; t < B; ++t) {
            const T* row = k_blk + static_cast<int64_t>(t) * tok_stride;
            float sr = 0.0f, sn = 0.0f;
#pragma unroll
            for (int c = 0; c < C; ++c) {
                int d0 = c * 64 + 2 * lane;
                float2 p = load_pair_f32<T>(row + d0);
                float df0 = p.x - mu[2 * c];
                float df1 = p.y - mu[2 * c + 1];
                if (d0 < rope_dim) sr = fmaf(df0, df0, sr);
                else sn = fmaf(df0, df0, sn);
                if (d0 + 1 < rope_dim) sr = fmaf(df1, df1, sr);
                else sn = fmaf(df1, df1, sn);
            }
            sr = warp_sum_f32(sr);
            sn = warp_sum_f32(sn);
            if (lane == 0) {
                if (isnan(sr) || sr > max_sq_rope) max_sq_rope = sr;
                if (isnan(sn) || sn > max_sq_nope) max_sq_nope = sn;
            }
        }
    }
    if (lane == 0) {
        dst_radii[0] = __float2half(fminf(fmaxf(sqrtf(max_sq_rope), 0.0f), 65504.0f));
        dst_radii[1] = __float2half(fminf(fmaxf(sqrtf(max_sq_nope), 0.0f), 65504.0f));
    }

#pragma unroll
    for (int c = 0; c < C; ++c) {
        int d0 = c * 64 + 2 * lane;
        float2 s = load_pair_f32<float>(signs + d0);
        mu[2 * c]     *= s.x;
        mu[2 * c + 1] *= s.y;
    }
    warp_wht_inplace<D_CONST>(mu, lane);
    float lm = 0.0f;
#pragma unroll
    for (int i = 0; i < 2 * C; ++i) {
        float a = fabsf(mu[i]);
        if (isnan(a) || a > lm) lm = a;
    }
    float scale = fmaxf(warp_max_all_f32(lm) / 7.0f, 1e-30f);
    if (lane == 0) *dst_scale = scale;
#pragma unroll
    for (int c = 0; c < C; ++c) {
        int q0 = static_cast<int>(fminf(fmaxf(rintf(mu[2 * c] / scale), -7.0f), 7.0f));
        int q1 = static_cast<int>(fminf(fmaxf(rintf(mu[2 * c + 1] / scale), -7.0f), 7.0f));
        dst_packed[c * 32 + lane] = static_cast<uint8_t>(((q0 + 8) & 0xF) | (((q1 + 8) & 0xF) << 4));
    }
}

// ---- Bijection-preserving page table rebind (single KV head) ----

__device__ __forceinline__ void rebind_slot(
    int32_t* __restrict__ g2c, int32_t* __restrict__ c2g,
    int32_t W, int32_t M, int32_t slot, int32_t new_blk
) {
    if (slot < 0 || slot >= W) return;
    int32_t old_cpu = g2c[slot];
    if (old_cpu >= 0 && old_cpu < M && c2g[old_cpu] == slot) c2g[old_cpu] = -1;
    if (new_blk >= 0 && new_blk < M) {
        int32_t prev_slot = c2g[new_blk];
        if (prev_slot >= 0 && prev_slot < W && prev_slot != slot) g2c[prev_slot] = -1;
        c2g[new_blk] = slot;
    }
    g2c[slot] = new_blk;
}

__host__ __device__ __forceinline__ int32_t canonical_ring_slot(
    int32_t blk, int32_t lstart, int32_t local_blocks
) {
    const int32_t cap = local_blocks - 1;
    if (cap <= 0) return -1;
    int32_t off = (blk - lstart) % cap;
    if (off < 0) off += cap;
    return lstart + off;
}

// ---- Tiny stream-ordered scalar / q-staging kernels ----

__global__ void set_scalars_kernel(int32_t* d_seq_len, int32_t seq_val,
                                   int64_t* d_step, int64_t step_val,
                                   long long* d_eff_pos, long long eff_val) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        if (d_seq_len) *d_seq_len = seq_val;
        if (d_step) *d_step = step_val;
        if (d_eff_pos) *d_eff_pos = eff_val;
    }
}

__global__ void stage_q_and_inc_step_kernel(float* __restrict__ dst_q, const float* __restrict__ src_q,
                                            int32_t n_elems, int64_t* __restrict__ d_step) {
    for (int32_t i = static_cast<int32_t>(threadIdx.x); i < n_elems; i += static_cast<int32_t>(blockDim.x))
        dst_q[i] = src_q[i];
    if (threadIdx.x == 0 && d_step) *d_step = (*d_step) + 1;
}

__global__ void fill_i32_kernel(int32_t* dst, int64_t n, int32_t val) {
    int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = val;
}

// ---- 1. Shrunk-Box Quest INT8 Scorer (Fast Path D in {128, 256} + General Fallback) ----

template <int D_CONST>
__global__ void quest_score_fast_kernel(
    const float* __restrict__ q,             // [H_q, D]
    const int8_t* __restrict__ k_min,        // [H_kv, M, D]
    const int8_t* __restrict__ k_max,        // [H_kv, M, D]
    const float* __restrict__ k_min_scale,   // [H_kv, M]
    const float* __restrict__ k_max_scale,   // [H_kv, M]
    float* __restrict__ scores_out,          // [H_kv, M]
    int32_t H_q, int32_t H_kv, int32_t M, int32_t B, int32_t local_blocks,
    int32_t elig_start, int32_t elig_end, const int32_t* __restrict__ d_seq_len_ptr,
    float alpha, int32_t reduce_mode, int32_t seq_len_back, int32_t resident_tokens
) {
    constexpr int kWarps = 8;
    constexpr int kBlocksPerWarp = 4;
    constexpr int kBlocksPerCta = kWarps * kBlocksPerWarp;
    constexpr int kKW = D_CONST / 32;
    constexpr int kSmemHalf = 2048;

    const int32_t h = static_cast<int32_t>(blockIdx.y);
    const int32_t tile_start = static_cast<int32_t>(blockIdx.x) * kBlocksPerCta;
    if (h >= H_kv || tile_start >= M) return;
    int32_t tile_end = tile_start + kBlocksPerCta;
    if (tile_end > M) tile_end = M;

    const int tid = threadIdx.x;
    float* out_row = scores_out + static_cast<int64_t>(h) * M;
    if (d_seq_len_ptr != nullptr) {
        int32_t sl = *d_seq_len_ptr - seq_len_back;
        if (sl <= resident_tokens) {
            elig_end = 0;
        } else {
            int32_t nb = (sl + B - 1) / B;
            elig_end = nb - local_blocks;
            if (elig_end < 0) elig_end = 0;
            if (elig_end > M) elig_end = M;
        }
    }
    if (tile_start >= elig_end || tile_end <= elig_start) {
        for (int32_t b = tile_start + tid; b < tile_end; b += 256) out_row[b] = -INFINITY;
        return;
    }

    __shared__ __align__(16) float smem_q_hi[kSmemHalf];
    __shared__ __align__(16) float smem_q_lo[kSmemHalf];

    const int32_t G = H_q / H_kv;
    const float c_hi = 0.5f * (1.0f + alpha);
    const float c_lo = 0.5f * (1.0f - alpha);
    const float* q_base = q + static_cast<int64_t>(h) * G * D_CONST;

    const int32_t q_elems = G * D_CONST;
    for (int32_t idx = tid; idx < q_elems; idx += 256) {
        int32_t g = idx / D_CONST;
        int32_t d = idx - g * D_CONST;
        int32_t l = d / kKW;
        int32_t k = d - l * kKW;
        float qf = q_base[idx];
        float qp = isnan(qf) ? qf : (qf > 0.0f ? qf : 0.0f);
        float qn = isnan(qf) ? qf : (qf < 0.0f ? qf : 0.0f);
        int32_t sidx = (g * kKW + k) * 32 + l;
        smem_q_hi[sidx] = c_hi * qp + c_lo * qn;
        smem_q_lo[sidx] = c_hi * qn + c_lo * qp;
    }
    __syncthreads();

    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int8_t* kmin_base = k_min + static_cast<int64_t>(h) * M * D_CONST;
    const int8_t* kmax_base = k_max + static_cast<int64_t>(h) * M * D_CONST;
    const float* smin_base  = k_min_scale + static_cast<int64_t>(h) * M;
    const float* smax_base  = k_max_scale + static_cast<int64_t>(h) * M;
    const float inv_g = 1.0f / static_cast<float>(G);

#pragma unroll 1
    for (int it = 0; it < kBlocksPerWarp; ++it) {
        int32_t b = tile_start + it * kWarps + warp_id;
        if (b >= tile_end) continue;
        if (b < elig_start || b >= elig_end) {
            if (lane == 0) out_row[b] = -INFINITY;
            continue;
        }
        const int8_t* kmn = kmin_base + static_cast<int64_t>(b) * D_CONST;
        const int8_t* kmx = kmax_base + static_cast<int64_t>(b) * D_CONST;
        float s_min = smin_base[b], s_max = smax_base[b];
        float fn[kKW], fx[kKW];
        if constexpr (D_CONST == 256) {
            uint2 vn = reinterpret_cast<const uint2*>(kmn)[lane];
            uint2 vx = reinterpret_cast<const uint2*>(kmx)[lane];
            int8_t cn[8], cx[8];
            memcpy(cn, &vn, 8);
            memcpy(cx, &vx, 8);
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                fn[k] = static_cast<float>(cn[k]) * s_min;
                fx[k] = static_cast<float>(cx[k]) * s_max;
            }
        } else {
            uint32_t vn = reinterpret_cast<const uint32_t*>(kmn)[lane];
            uint32_t vx = reinterpret_cast<const uint32_t*>(kmx)[lane];
            int8_t cn[4], cx[4];
            memcpy(cn, &vn, 4);
            memcpy(cx, &vx, 4);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                fn[k] = static_cast<float>(cn[k]) * s_min;
                fx[k] = static_cast<float>(cx[k]) * s_max;
            }
        }
        float best = (reduce_mode == 0) ? -INFINITY : 0.0f;
        for (int32_t g = 0; g < G; ++g) {
            float acc = 0.0f;
            int32_t base_s = g * kKW * 32 + lane;
#pragma unroll
            for (int k = 0; k < kKW; ++k) {
                acc = fmaf(smem_q_hi[base_s + k * 32], fx[k], acc);
                acc = fmaf(smem_q_lo[base_s + k * 32], fn[k], acc);
            }
            acc = warp_sum_f32(acc);
            if (lane == 0) {
                if (reduce_mode == 0) {
                    if (g == 0 || isnan(acc) || acc > best) best = acc;
                } else {
                    best += acc;
                }
            }
        }
        if (lane == 0) out_row[b] = (reduce_mode == 0) ? best : (best * inv_g);
    }
}

__global__ void quest_score_general_kernel(
    const float* __restrict__ q,
    const int8_t* __restrict__ k_min, const int8_t* __restrict__ k_max,
    const float* __restrict__ k_min_scale, const float* __restrict__ k_max_scale,
    float* __restrict__ scores_out,
    int32_t H_q, int32_t H_kv, int32_t M, int32_t B, int32_t local_blocks, int32_t D,
    int32_t elig_start, int32_t elig_end, const int32_t* __restrict__ d_seq_len_ptr,
    float alpha, int32_t reduce_mode, int32_t seq_len_back, int32_t resident_tokens
) {
    constexpr int kWarps = 8;
    constexpr int kBlocksPerWarp = 4;
    constexpr int kBlocksPerCta = kWarps * kBlocksPerWarp;
    constexpr int kSmemHalf = 2048;

    const int32_t h = static_cast<int32_t>(blockIdx.y);
    const int32_t tile_start = static_cast<int32_t>(blockIdx.x) * kBlocksPerCta;
    if (h >= H_kv || tile_start >= M) return;
    int32_t tile_end = tile_start + kBlocksPerCta;
    if (tile_end > M) tile_end = M;

    const int tid = threadIdx.x;
    float* out_row = scores_out + static_cast<int64_t>(h) * M;
    if (d_seq_len_ptr != nullptr) {
        int32_t sl = *d_seq_len_ptr - seq_len_back;
        if (sl <= resident_tokens) {
            elig_end = 0;
        } else {
            int32_t nb = (sl + B - 1) / B;
            elig_end = nb - local_blocks;
            if (elig_end < 0) elig_end = 0;
            if (elig_end > M) elig_end = M;
        }
    }
    if (tile_start >= elig_end || tile_end <= elig_start) {
        for (int32_t b = tile_start + tid; b < tile_end; b += 256) out_row[b] = -INFINITY;
        return;
    }

    __shared__ __align__(16) float smem_q_hi[kSmemHalf];
    __shared__ __align__(16) float smem_q_lo[kSmemHalf];

    const int32_t G = H_q / H_kv;
    int32_t g_chunk = kSmemHalf / D;
    if (g_chunk > 8) g_chunk = 8;
    if (g_chunk < 1) g_chunk = 1;
    const float c_hi = 0.5f * (1.0f + alpha);
    const float c_lo = 0.5f * (1.0f - alpha);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    const int8_t* kmin_base = k_min + static_cast<int64_t>(h) * M * D;
    const int8_t* kmax_base = k_max + static_cast<int64_t>(h) * M * D;
    const float* smin_base  = k_min_scale + static_cast<int64_t>(h) * M;
    const float* smax_base  = k_max_scale + static_cast<int64_t>(h) * M;
    const float* q_base     = q + static_cast<int64_t>(h) * G * D;

    float out_val[kBlocksPerWarp];
#pragma unroll
    for (int it = 0; it < kBlocksPerWarp; ++it) out_val[it] = (reduce_mode == 0) ? -INFINITY : 0.0f;

    for (int32_t g0 = 0; g0 < G; g0 += g_chunk) {
        int32_t gc = G - g0;
        if (gc > g_chunk) gc = g_chunk;
        int32_t q_elems = gc * D;
        for (int32_t idx = tid; idx < q_elems; idx += 256) {
            float qf = q_base[static_cast<int64_t>(g0) * D + idx];
            float qp = isnan(qf) ? qf : (qf > 0.0f ? qf : 0.0f);
            float qn = isnan(qf) ? qf : (qf < 0.0f ? qf : 0.0f);
            smem_q_hi[idx] = c_hi * qp + c_lo * qn;
            smem_q_lo[idx] = c_hi * qn + c_lo * qp;
        }
        __syncthreads();
#pragma unroll
        for (int it = 0; it < kBlocksPerWarp; ++it) {
            int32_t b = tile_start + it * kWarps + warp_id;
            if (b >= elig_start && b < elig_end) {
                const int8_t* kmn = kmin_base + static_cast<int64_t>(b) * D;
                const int8_t* kmx = kmax_base + static_cast<int64_t>(b) * D;
                float s_min = smin_base[b], s_max = smax_base[b];
                float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
                for (int32_t d = lane; d < D; d += 32) {
                    float fn = static_cast<float>(kmn[d]) * s_min;
                    float fx = static_cast<float>(kmx[d]) * s_max;
#pragma unroll
                    for (int g = 0; g < 8; ++g) {
                        if (g < gc) {
                            float a = acc[g];
                            a = fmaf(smem_q_hi[g * D + d], fx, a);
                            a = fmaf(smem_q_lo[g * D + d], fn, a);
                            acc[g] = a;
                        }
                    }
                }
#pragma unroll
                for (int g = 0; g < 8; ++g) {
                    if (g < gc) {
                        float val = warp_sum_f32(acc[g]);
                        if (lane == 0) {
                            if (reduce_mode == 0) {
                                if ((g0 == 0 && g == 0) || isnan(val) || val > out_val[it]) out_val[it] = val;
                            } else {
                                out_val[it] += val;
                            }
                        }
                    }
                }
            }
        }
        if (g0 + g_chunk < G) __syncthreads();
    }
    if (lane == 0) {
        const float inv_g = 1.0f / static_cast<float>(G);
#pragma unroll
        for (int it = 0; it < kBlocksPerWarp; ++it) {
            int32_t b = tile_start + it * kWarps + warp_id;
            if (b < tile_end) {
                out_row[b] = (b < elig_start || b >= elig_end)
                    ? -INFINITY
                    : ((reduce_mode == 0) ? out_val[it] : (out_val[it] * inv_g));
            }
        }
    }
}

// ---- 1b. Fused SphereIndex INT4 WHT Scorer ----

template <int D_CONST>
__global__ void sphere_score_int4_kernel(
    const float* __restrict__ q,          // [H_q, D]
    const uint8_t* __restrict__ packed,   // [H_kv, M, D/2]
    const float* __restrict__ scale,      // [H_kv, M]
    const half* __restrict__ radii,       // [H_kv, M, 2]
    const float* __restrict__ signs,      // [D]
    float* __restrict__ scores_out,       // [H_kv, M]
    int32_t H_q, int32_t H_kv, int32_t M, int32_t B, int32_t local_blocks, int32_t rope_dim,
    int32_t elig_start, int32_t elig_end, const int32_t* __restrict__ d_seq_len_ptr,
    float beta, int32_t reduce_mode, int32_t seq_len_back, int32_t resident_tokens
) {
    constexpr int NUM_WARPS = 8;
    constexpr int C = D_CONST / 64;
    constexpr int SUBWARP = (D_CONST == 64 || D_CONST == 128) ? 4 : (D_CONST == 512 ? 16 : 8);
    constexpr int SUBWARPS_PER_CTA = NUM_WARPS * (32 / SUBWARP);
    constexpr int BLOCKS_PER_CTA = 64;
    constexpr int ITERS = BLOCKS_PER_CTA / SUBWARPS_PER_CTA;
    constexpr int ELEMS = D_CONST / SUBWARP;
    constexpr int Q_TILE = (D_CONST <= 128) ? 32 : (D_CONST <= 256 ? 16 : (D_CONST == 320 ? 12 : 8));

    const int32_t tile_start = static_cast<int32_t>(blockIdx.x) * BLOCKS_PER_CTA;
    const int32_t h_kv = static_cast<int32_t>(blockIdx.y);
    if (h_kv >= H_kv || tile_start >= M) return;
    int32_t tile_end = tile_start + BLOCKS_PER_CTA;
    if (tile_end > M) tile_end = M;

    const int tid = threadIdx.x;
    float* out_row = scores_out + static_cast<int64_t>(h_kv) * M;
    if (d_seq_len_ptr != nullptr) {
        int32_t sl = *d_seq_len_ptr - seq_len_back;
        if (sl <= resident_tokens) {
            elig_end = 0;
        } else {
            int32_t nb = (sl + B - 1) / B;
            elig_end = nb - local_blocks;
            if (elig_end < 0) elig_end = 0;
            if (elig_end > M) elig_end = M;
        }
    }
    if (tile_start >= elig_end || tile_end <= elig_start) {
        for (int32_t b = tile_start + tid; b < tile_end; b += 256) out_row[b] = -INFINITY;
        return;
    }

    __shared__ float smem_q[Q_TILE * D_CONST];
    __shared__ float smem_qn_rope[Q_TILE];
    __shared__ float smem_qn_nope[Q_TILE];

    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int subwarp_id = tid / SUBWARP;
    const int gl = tid & (SUBWARP - 1);
    const unsigned int sub_mask = ((1u << SUBWARP) - 1u) << ((lane / SUBWARP) * SUBWARP);

    const int32_t G = H_q / H_kv;
    const float inv_g = 1.0f / static_cast<float>(G);
    const bool use_beta = (beta != 0.0f);

    const uint8_t* packed_base = packed + (static_cast<int64_t>(h_kv) * M) * (D_CONST / 2);
    const float* scale_base = scale + static_cast<int64_t>(h_kv) * M;
    const half* radii_base = radii + (static_cast<int64_t>(h_kv) * M) * 2;

    float best[ITERS];
#pragma unroll
    for (int it = 0; it < ITERS; ++it) best[it] = (reduce_mode == 0) ? -INFINITY : 0.0f;

    for (int32_t q0 = 0; q0 < G; q0 += Q_TILE) {
        int q_n = G - q0;
        if (q_n > Q_TILE) q_n = Q_TILE;

        for (int ql = warp_id; ql < q_n; ql += NUM_WARPS) {
            int32_t g = q0 + ql;
            const float* q_vec = q + static_cast<int64_t>(h_kv * G + g) * D_CONST;
            float v[2 * C];
            float sq_r = 0.0f, sq_n = 0.0f;
#pragma unroll
            for (int c = 0; c < C; ++c) {
                int d0 = c * 64 + 2 * lane;
                float2 pq = load_pair_f32<float>(q_vec + d0);
                if (use_beta) {
                    if (d0 < rope_dim) sq_r = fmaf(pq.x, pq.x, sq_r);
                    else sq_n = fmaf(pq.x, pq.x, sq_n);
                    if (d0 + 1 < rope_dim) sq_r = fmaf(pq.y, pq.y, sq_r);
                    else sq_n = fmaf(pq.y, pq.y, sq_n);
                }
                float2 ps = load_pair_f32<float>(signs + d0);
                v[2 * c]     = pq.x * ps.x;
                v[2 * c + 1] = pq.y * ps.y;
            }
            if (use_beta) {
                sq_r = warp_sum_f32(sq_r);
                sq_n = warp_sum_f32(sq_n);
                if (lane == 0) {
                    smem_qn_rope[ql] = sqrtf(sq_r);
                    smem_qn_nope[ql] = sqrtf(sq_n);
                }
            }
            warp_wht_inplace<D_CONST>(v, lane);
            float* sq_dst = smem_q + ql * D_CONST;
#pragma unroll
            for (int c = 0; c < C; ++c) {
                int d0 = c * 64 + 2 * lane;
#pragma unroll
                for (int r = 0; r < 2; ++r) {
                    int d = d0 + r;
                    int dst_gl, dst_k;
                    if constexpr (D_CONST == 64) {
                        dst_gl = d >> 4; dst_k = d & 15;
                    } else if constexpr (D_CONST == 128 || D_CONST == 256 || D_CONST == 512) {
                        dst_gl = d >> 5; dst_k = d & 31;
                    } else {
                        dst_gl = (d >> 3) & 7; dst_k = ((d >> 6) << 3) | (d & 7);
                    }
                    sq_dst[dst_k * SUBWARP + dst_gl] = v[2 * c + r];
                }
            }
        }
        __syncthreads();

#pragma unroll
        for (int it = 0; it < ITERS; ++it) {
            int32_t b = tile_start + it * SUBWARPS_PER_CTA + subwarp_id;
            if (b >= tile_end) continue;
            if (b < elig_start || b >= elig_end) {
                if (q0 == 0 && gl == 0) out_row[b] = -INFINITY;
                continue;
            }
            const uint8_t* p_blk = packed_base + static_cast<int64_t>(b) * (D_CONST / 2);
            float kv[ELEMS];
            if constexpr (D_CONST == 64) {
                uint2 raw;
                memcpy(&raw, p_blk + gl * 8, 8);
                unpack_u32_to_8f(raw.x, kv + 0);
                unpack_u32_to_8f(raw.y, kv + 8);
            } else if constexpr (D_CONST == 128 || D_CONST == 256 || D_CONST == 512) {
                uint4 raw;
                memcpy(&raw, p_blk + gl * 16, 16);
                unpack_u32_to_8f(raw.x, kv + 0);
                unpack_u32_to_8f(raw.y, kv + 8);
                unpack_u32_to_8f(raw.z, kv + 16);
                unpack_u32_to_8f(raw.w, kv + 24);
            } else {
#pragma unroll
                for (int u = 0; u < C; ++u) {
                    uint32_t w;
                    memcpy(&w, p_blk + (u * 8 + gl) * 4, 4);
                    unpack_u32_to_8f(w, kv + u * 8);
                }
            }
            float sc = 0.0f, rr = 0.0f, rn = 0.0f;
            if (gl == 0) {
                sc = scale_base[b];
                if (use_beta) {
                    const half* rp = radii_base + static_cast<int64_t>(b) * 2;
                    rr = __half2float(rp[0]);
                    rn = __half2float(rp[1]);
                }
            }
            float cur = best[it];
            for (int ql = 0; ql < q_n; ++ql) {
                const float* sq_ptr = smem_q + ql * D_CONST + gl;
                float acc = 0.0f;
#pragma unroll
                for (int k = 0; k < ELEMS; ++k) acc = fmaf(sq_ptr[k * SUBWARP], kv[k], acc);
#pragma unroll
                for (int off = SUBWARP >> 1; off > 0; off >>= 1)
                    acc += b_shfl_xor_width(acc, off, SUBWARP, sub_mask);
                if (gl == 0) {
                    float s = acc * sc;
                    if (use_beta) s = fmaf(beta, fmaf(smem_qn_rope[ql], rr, smem_qn_nope[ql] * rn), s);
                    if (reduce_mode == 0) {
                        if ((q0 == 0 && ql == 0) || isnan(s) || s > cur) cur = s;
                    } else {
                        cur += s;
                    }
                }
            }
            best[it] = cur;
        }
        if (q0 + Q_TILE < G) __syncthreads();
    }
#pragma unroll
    for (int it = 0; it < ITERS; ++it) {
        int32_t b = tile_start + it * SUBWARPS_PER_CTA + subwarp_id;
        if (b < tile_end && b >= elig_start && b < elig_end && gl == 0)
            out_row[b] = (reduce_mode == 0) ? best[it] : (best[it] * inv_g);
    }
}

// ---- 2. Fused 1-Launch Radix Top-K + Bitonic Sort + 1-Hop Co-Fetch + LRS Evict + Rebind ----

__device__ __forceinline__ bool valid_score(float sc) {
    return !isnan(sc) && (sc != -INFINITY);
}

__device__ __forceinline__ float effective_score(const float* __restrict__ row, int32_t b,
                                                 int32_t elig_start, bool cofetch) {
    float sc = row[b];
    if (!cofetch || b <= elig_start || !valid_score(sc)) return sc;
    float prev = row[b - 1];
    if (isfinite(prev)) {
        float prop = nextafterf(prev, -INFINITY);
        if (prop > sc) sc = prop;
    }
    return sc;
}

__device__ __forceinline__ uint32_t f32_to_ordered_u32(float f) {
    if (f == 0.0f) f = 0.0f;
    uint32_t bits = 0u;
    memcpy(&bits, &f, 4);
    uint32_t mask = (bits & 0x80000000u) ? 0xffffffffu : 0x80000000u;
    return bits ^ mask;
}

__device__ __forceinline__ bool topk_better(uint32_t ua, int32_t ba, uint32_t ub, int32_t bb) {
    if (ba < 0) return false;
    if (bb < 0) return true;
    return (ua > ub) || (ua == ub && ba < bb);
}

__device__ __forceinline__ bool victim_better(int32_t ar, int32_t ae, int64_t al,
                                              int32_t br, int32_t be, int64_t bl) {
    if (ar < 0) return false;
    if (br < 0) return true;
    if (ae != be) return ae > be;
    if (ae) return ar < br;
    if (al != bl) return al < bl;
    return ar < br;
}

__global__ void topk_evict_rebind_kernel(
    const float* __restrict__ scores,         // [H_kv, M]
    int32_t* __restrict__ gpu_to_cpu,         // [H_kv, W]
    int32_t* __restrict__ cpu_to_gpu,         // [H_kv, M]
    int64_t* __restrict__ last_selected_step, // [H_kv, W]
    int32_t* __restrict__ src_cpu_blocks,     // [H_kv, C]
    int32_t* __restrict__ dst_gpu_slots,      // [H_kv, C]
    uint8_t* __restrict__ admit_valid,        // [H_kv, C]
    uint64_t* __restrict__ admitted_counter,  // [1]
    int32_t H_kv, int32_t M, int32_t W, int32_t B, int32_t local_blocks,
    int32_t sink, int32_t lstart, int32_t elig_start, int32_t elig_end,
    const int32_t* __restrict__ d_seq_len_ptr, const int64_t* __restrict__ d_step_ptr,
    int32_t C, int64_t step, bool successor_cofetch, int32_t seq_len_back = 0
) {
    const int32_t h = static_cast<int32_t>(blockIdx.x);
    if (h >= H_kv) return;

    if (d_seq_len_ptr != nullptr) {
        int32_t sl = *d_seq_len_ptr - seq_len_back;
        if (sl <= W * B) {
            elig_end = 0;
        } else {
            int32_t nb = (sl + B - 1) / B;
            elig_end = nb - local_blocks;
            if (elig_end < 0) elig_end = 0;
            if (elig_end > M) elig_end = M;
        }
    }
    if (d_step_ptr != nullptr) step = *d_step_ptr;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int32_t s_cnt = lstart - sink;

    for (int32_t j = tid; j < C; j += 256) {
        src_cpu_blocks[h * C + j] = -1;
        dst_gpu_slots[h * C + j]  = -1;
        admit_valid[h * C + j]    = 0;
    }

    const int32_t n_elig = elig_end - elig_start;
    if (n_elig <= 0 || s_cnt <= 0) return;

    int32_t K_req = (s_cnt < n_elig) ? s_cnt : n_elig;
    if (K_req > kMaxSparseSlots) K_req = kMaxSparseSlots;

    union SharedStage {
        uint32_t top_u[kMaxSparseSlots];
        int32_t  sparse_g2c[kMaxSparseSlots];
    };
    __shared__ SharedStage s_stage;
    __shared__ int32_t  s_top_blk[kMaxSparseSlots];
    __shared__ int32_t  s_top_slot[kMaxSparseSlots];
    __shared__ int64_t  s_sparse_lrs[kMaxSparseSlots];
    __shared__ uint32_t s_prot[64];
    __shared__ int32_t  s_misses[kMaxTransferCap];
    __shared__ int32_t  s_n_miss, s_best_rel;
    __shared__ int32_t  s_red_rel[8], s_red_empty[8];
    __shared__ int64_t  s_red_lrs[8];
    __shared__ uint32_t s_hist[256];
    __shared__ int32_t  s_warp_gt[8], s_warp_eq[8];
    __shared__ uint32_t s_prefix, s_mask, s_remaining, s_n_greater, s_total_valid;
    __shared__ int32_t  s_gt_off, s_eq_off, s_cgt, s_ceq;

    const float* score_row = scores + static_cast<int64_t>(h) * M;

    // Pass 0 (bits 24..31)
    s_hist[tid] = 0u;
    __syncthreads();
    for (int32_t b = elig_start + tid; b < elig_end; b += 256) {
        float sc = effective_score(score_row, b, elig_start, successor_cofetch);
        if (valid_score(sc)) atomicAdd(&s_hist[f32_to_ordered_u32(sc) >> 24], 1u);
    }
    __syncthreads();

    if (tid == 0) {
        uint32_t tot = 0u;
        for (int bin = 255; bin >= 0; --bin) tot += s_hist[bin];
        s_total_valid = tot;
        s_prefix = 0u; s_mask = 0u; s_n_greater = 0u;
        s_remaining = static_cast<uint32_t>(K_req);
        if (tot > static_cast<uint32_t>(K_req)) {
            uint32_t acc = 0u;
            for (int bin = 255; bin >= 0; --bin) {
                uint32_t cnt = s_hist[bin];
                if (acc + cnt >= static_cast<uint32_t>(K_req)) {
                    s_n_greater = acc;
                    s_remaining = static_cast<uint32_t>(K_req) - acc;
                    s_prefix = static_cast<uint32_t>(bin) << 24;
                    s_mask = 0xff000000u;
                    break;
                }
                acc += cnt;
            }
        }
    }
    __syncthreads();

    const uint32_t total_valid = s_total_valid;
    if (total_valid == 0u) return;

    int32_t K_eff = 0;
    if (total_valid <= static_cast<uint32_t>(K_req)) {
        K_eff = static_cast<int32_t>(total_valid);
        if (tid == 0) s_gt_off = 0;
        __syncthreads();
        for (int32_t base = elig_start; base < elig_end; base += 256) {
            int32_t b = base + tid;
            bool ok = false;
            uint32_t u = 0u;
            if (b < elig_end) {
                float sc = effective_score(score_row, b, elig_start, successor_cofetch);
                if (valid_score(sc)) { ok = true; u = f32_to_ordered_u32(sc); }
            }
            uint32_t wm = b_ballot_32(ok);
            int32_t intra = __popc(wm & ((1u << lane) - 1u));
            if (lane == 0) s_warp_gt[warp_id] = __popc(wm);
            __syncthreads();
            if (tid == 0) {
                int32_t sum = 0;
                for (int w = 0; w < 8; ++w) { int32_t c = s_warp_gt[w]; s_warp_gt[w] = sum; sum += c; }
                s_cgt = s_gt_off;
                s_gt_off += sum;
            }
            __syncthreads();
            if (ok) {
                int32_t dst = s_cgt + s_warp_gt[warp_id] + intra;
                if (dst < K_eff) { s_stage.top_u[dst] = u; s_top_blk[dst] = b; }
            }
            __syncthreads();
        }
    } else {
        K_eff = K_req;
#pragma unroll
        for (int pass = 1; pass < 4; ++pass) {
            int shift = 24 - pass * 8;
            s_hist[tid] = 0u;
            __syncthreads();
            uint32_t cm = s_mask, cp = s_prefix;
            for (int32_t b = elig_start + tid; b < elig_end; b += 256) {
                float sc = effective_score(score_row, b, elig_start, successor_cofetch);
                if (valid_score(sc)) {
                    uint32_t u = f32_to_ordered_u32(sc);
                    if ((u & cm) == cp) atomicAdd(&s_hist[(u >> shift) & 0xffu], 1u);
                }
            }
            __syncthreads();
            if (tid == 0) {
                uint32_t acc = 0u, rem = s_remaining;
                for (int bin = 255; bin >= 0; --bin) {
                    uint32_t cnt = s_hist[bin];
                    if (acc + cnt >= rem) {
                        s_n_greater += acc;
                        s_remaining = rem - acc;
                        s_prefix |= (static_cast<uint32_t>(bin) << shift);
                        s_mask |= (0xffu << shift);
                        break;
                    }
                    acc += cnt;
                }
            }
            __syncthreads();
        }
        const uint32_t thresh = s_prefix;
        const int32_t n_gt = static_cast<int32_t>(s_n_greater);
        const int32_t n_eq_need = K_eff - n_gt;
        if (tid == 0) { s_gt_off = 0; s_eq_off = 0; }
        __syncthreads();
        for (int32_t base = elig_start; base < elig_end; base += 256) {
            int32_t b = base + tid;
            bool is_gt = false, is_eq = false;
            uint32_t u = 0u;
            if (b < elig_end) {
                float sc = effective_score(score_row, b, elig_start, successor_cofetch);
                if (valid_score(sc)) {
                    u = f32_to_ordered_u32(sc);
                    is_gt = (u > thresh);
                    is_eq = (u == thresh);
                }
            }
            uint32_t mg = b_ballot_32(is_gt), me = b_ballot_32(is_eq);
            uint32_t lm = (1u << lane) - 1u;
            int32_t ig = __popc(mg & lm), ie = __popc(me & lm);
            if (lane == 0) { s_warp_gt[warp_id] = __popc(mg); s_warp_eq[warp_id] = __popc(me); }
            __syncthreads();
            if (tid == 0) {
                int32_t sg = 0, se = 0;
                for (int w = 0; w < 8; ++w) {
                    int32_t cg = s_warp_gt[w], ce = s_warp_eq[w];
                    s_warp_gt[w] = sg; s_warp_eq[w] = se;
                    sg += cg; se += ce;
                }
                s_cgt = s_gt_off; s_gt_off += sg;
                s_ceq = s_eq_off; s_eq_off += se;
            }
            __syncthreads();
            if (is_gt) {
                int32_t dst = s_cgt + s_warp_gt[warp_id] + ig;
                if (dst < n_gt) { s_stage.top_u[dst] = u; s_top_blk[dst] = b; }
            }
            if (is_eq) {
                int32_t eqi = s_ceq + s_warp_eq[warp_id] + ie;
                if (eqi < n_eq_need) { int32_t dst = n_gt + eqi; s_stage.top_u[dst] = u; s_top_blk[dst] = b; }
            }
            __syncthreads();
        }
    }

    // Parallel Bitonic Sort: descending score, ascending block id tie-break
    int32_t P = 1;
    while (P < K_eff) P <<= 1;
    for (int32_t i = K_eff + tid; i < P; i += 256) { s_stage.top_u[i] = 0u; s_top_blk[i] = -1; }
    __syncthreads();
    for (int32_t k = 2; k <= P; k <<= 1) {
        for (int32_t j = k >> 1; j > 0; j >>= 1) {
            for (int32_t idx = tid; idx < P; idx += 256) {
                int32_t ixj = idx ^ j;
                if (ixj > idx) {
                    bool asc = ((idx & k) == 0);
                    uint32_t ua = s_stage.top_u[idx], ub = s_stage.top_u[ixj];
                    int32_t  ba = s_top_blk[idx],     bb = s_top_blk[ixj];
                    if (asc ? topk_better(ub, bb, ua, ba) : topk_better(ua, ba, ub, bb)) {
                        s_stage.top_u[idx] = ub; s_top_blk[idx] = bb;
                        s_stage.top_u[ixj] = ua; s_top_blk[ixj] = ba;
                    }
                }
            }
            __syncthreads();
        }
    }

    // Stage sparse page table & LRS into SMEM
    int32_t* g2c = gpu_to_cpu + static_cast<int64_t>(h) * W;
    int32_t* c2g = cpu_to_gpu + static_cast<int64_t>(h) * M;
    int64_t* lrs_row = last_selected_step + static_cast<int64_t>(h) * W;
    for (int32_t rel = tid; rel < s_cnt; rel += 256) {
        s_stage.sparse_g2c[rel] = g2c[sink + rel];
        s_sparse_lrs[rel] = lrs_row[sink + rel];
    }
    int n_words = (s_cnt + 31) >> 5;
    if (n_words > 64) n_words = 64;
    if (tid < n_words) s_prot[tid] = 0u;
    __syncthreads();

    // Protect hits & refresh LRS
    for (int32_t i = tid; i < K_eff; i += 256) {
        int32_t blk = s_top_blk[i];
        int32_t slot = (blk >= 0 && blk < M) ? c2g[blk] : INT32_MIN;
        s_top_slot[i] = slot;
        if (slot >= sink && slot < lstart) {
            int32_t rel = slot - sink;
            if (rel < kMaxSparseSlots) {
                atomicOr(&s_prot[rel >> 5], 1u << (rel & 31));
                s_sparse_lrs[rel] = step;
            }
        }
    }
    __syncthreads();

    if (tid == 0) {
        int32_t max_c = (C < kMaxTransferCap) ? C : kMaxTransferCap;
        int32_t nm = 0;
        for (int32_t i = 0; i < K_eff && nm < max_c; ++i) {
            int32_t slot = s_top_slot[i];
            if (slot < 0 && slot != INT32_MIN) s_misses[nm++] = s_top_blk[i];
        }
        s_n_miss = nm;
    }
    __syncthreads();

    const int32_t n_miss_total = s_n_miss;
    uint64_t admitted_local = 0u;
    for (int32_t j = 0; j < n_miss_total; ++j) {
        int32_t my_rel = -1, my_empty = 0;
        int64_t my_lrs = (1LL << 62);
        for (int32_t rel = tid; rel < s_cnt; rel += 256) {
            if (rel < kMaxSparseSlots && (s_prot[rel >> 5] & (1u << (rel & 31)))) continue;
            int32_t cur_cpu = s_stage.sparse_g2c[rel];
            int32_t ce = (cur_cpu < 0) ? 1 : 0;
            int64_t cl = ce ? 0LL : s_sparse_lrs[rel];
            if (victim_better(rel, ce, cl, my_rel, my_empty, my_lrs)) {
                my_rel = rel; my_empty = ce; my_lrs = cl;
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            int32_t o_rel = b_shfl_down_32(my_rel, off);
            int32_t o_emp = b_shfl_down_32(my_empty, off);
            int64_t o_lrs = static_cast<int64_t>(b_shfl_down_32(static_cast<long long>(my_lrs), off));
            if (victim_better(o_rel, o_emp, o_lrs, my_rel, my_empty, my_lrs)) {
                my_rel = o_rel; my_empty = o_emp; my_lrs = o_lrs;
            }
        }
        if (lane == 0) {
            s_red_rel[warp_id] = my_rel;
            s_red_empty[warp_id] = my_empty;
            s_red_lrs[warp_id] = my_lrs;
        }
        __syncthreads();
        if (tid == 0) {
            int32_t br = -1, be = 0;
            int64_t bl = (1LL << 62);
            for (int w = 0; w < 8; ++w) {
                if (victim_better(s_red_rel[w], s_red_empty[w], s_red_lrs[w], br, be, bl)) {
                    br = s_red_rel[w]; be = s_red_empty[w]; bl = s_red_lrs[w];
                }
            }
            s_best_rel = br;
            if (br >= 0) {
                int32_t best_slot = sink + br;
                if (br < kMaxSparseSlots) s_prot[br >> 5] |= (1u << (br & 31));
                int32_t old_cpu = s_stage.sparse_g2c[br];
                if (old_cpu >= 0 && old_cpu < M) c2g[old_cpu] = -1;
                int32_t new_cpu = s_misses[j];
                s_stage.sparse_g2c[br] = new_cpu;
                c2g[new_cpu] = best_slot;
                s_sparse_lrs[br] = step;
                src_cpu_blocks[h * C + j] = new_cpu;
                dst_gpu_slots[h * C + j]  = best_slot;
                admit_valid[h * C + j]    = 1;
                ++admitted_local;
            }
        }
        __syncthreads();
        if (s_best_rel < 0) break;
    }

    if (tid == 0 && admitted_local > 0u && admitted_counter != nullptr) {
        atomicAdd(reinterpret_cast<unsigned long long*>(admitted_counter),
                  static_cast<unsigned long long>(admitted_local));
    }
    __syncthreads();
    for (int32_t rel = tid; rel < s_cnt; rel += 256) {
        g2c[sink + rel] = s_stage.sparse_g2c[rel];
        lrs_row[sink + rel] = s_sparse_lrs[rel];
    }
}

// ---- 3. Zero-Copy UVA & Staged Host KV -> GPU Hot Slab Gather (NHD FP16) ----

// Cold-tier block index. Static layout [H_kv, M] when `block_table == nullptr` (the default path).
// Paged layout: block-major [P, H_kv] through `block_table[blk]`; -1 when the logical block is unmapped.
__device__ __forceinline__ int64_t bkv_cold_idx(
    const int32_t* __restrict__ block_table, int32_t P,
    int32_t h, int32_t blk, int32_t H_kv, int32_t M
) {
    if (block_table == nullptr) return static_cast<int64_t>(h) * M + blk;
    const int32_t phys = block_table[blk];
    if (phys < 0 || phys >= P) return -1;
    return static_cast<int64_t>(phys) * H_kv + h;
}

__global__ void uva_gather_int8_kernel(
    const int8_t* __restrict__ cpu_k, const int8_t* __restrict__ cpu_v,
    const float* __restrict__ cpu_sk, const float* __restrict__ cpu_sv,
    half* __restrict__ hot_k, half* __restrict__ hot_v,
    const int32_t* __restrict__ src_blks, const int32_t* __restrict__ dst_slots,
    const uint8_t* __restrict__ valid,
    int32_t H_kv, int32_t C, int32_t M, int32_t W, int32_t B, int32_t D,
    const int32_t* __restrict__ block_table, int32_t P
) {
    const int32_t task = static_cast<int32_t>(blockIdx.x);
    if (task >= H_kv * C || !valid[task]) return;
    const int32_t h = task / C;
    const int32_t sb = src_blks[task], ds = dst_slots[task];
    if (h >= H_kv || sb < 0 || sb >= M || ds < 0 || ds >= W) return;

    const int64_t blk_elems = static_cast<int64_t>(B) * D;
    const int64_t src_idx = bkv_cold_idx(block_table, P, h, sb, H_kv, M);
    if (src_idx < 0) return;
    const int8_t* sk_src = cpu_k + src_idx * blk_elems;
    const int8_t* sv_src = cpu_v + src_idx * blk_elems;
    const float* ks_ptr = cpu_sk + src_idx * B;
    const float* vs_ptr = cpu_sv + src_idx * B;

    const int64_t tok_stride = static_cast<int64_t>(H_kv) * D;
    const int64_t dst_base = static_cast<int64_t>(ds) * B * tok_stride + static_cast<int64_t>(h) * D;
    half* dk = hot_k + dst_base;
    half* dv = hot_v + dst_base;

    if ((D & 3) == 0 && (((reinterpret_cast<uintptr_t>(sk_src) | reinterpret_cast<uintptr_t>(sv_src)) & 3u) == 0u)) {
        const int64_t vecs = blk_elems >> 2;
        const uint32_t* k4 = reinterpret_cast<const uint32_t*>(sk_src);
        const uint32_t* v4 = reinterpret_cast<const uint32_t*>(sv_src);
        for (int64_t v = threadIdx.x; v < vecs; v += blockDim.x) {
            int64_t base = v << 2;
            int64_t tok = base / D;
            int64_t d0  = base - tok * D;
            float ks = ks_ptr[tok], vs = vs_ptr[tok];
            uint32_t pk = k4[v], pv = v4[v];
            int8_t ck[4], cv[4];
            memcpy(ck, &pk, 4); memcpy(cv, &pv, 4);
            int64_t off = tok * tok_stride + d0;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                dk[off + i] = __float2half(static_cast<float>(ck[i]) * ks);
                dv[off + i] = __float2half(static_cast<float>(cv[i]) * vs);
            }
        }
    } else {
        for (int64_t idx = threadIdx.x; idx < blk_elems; idx += blockDim.x) {
            int64_t tok = idx / D, d = idx - tok * D;
            int64_t off = tok * tok_stride + d;
            dk[off] = __float2half(static_cast<float>(sk_src[idx]) * ks_ptr[tok]);
            dv[off] = __float2half(static_cast<float>(sv_src[idx]) * vs_ptr[tok]);
        }
    }
}

template <int D_CONST>
__global__ void uva_gather_wht4_kernel(
    const int8_t* __restrict__ cpu_k, const int8_t* __restrict__ cpu_v,
    const float* __restrict__ cpu_sk, const float* __restrict__ cpu_sv,
    const float* __restrict__ signs,
    half* __restrict__ hot_k, half* __restrict__ hot_v,
    const int32_t* __restrict__ src_blks, const int32_t* __restrict__ dst_slots,
    const uint8_t* __restrict__ valid,
    int32_t H_kv, int32_t C, int32_t M, int32_t W, int32_t B,
    const int32_t* __restrict__ block_table, int32_t P
) {
    const int32_t task = static_cast<int32_t>(blockIdx.x);
    if (task >= H_kv * C || !valid[task]) return;
    const int32_t h = task / C;
    const int32_t sb = src_blks[task], ds = dst_slots[task];
    if (h >= H_kv || sb < 0 || sb >= M || ds < 0 || ds >= W) return;

    constexpr int32_t D_HALF = D_CONST / 2;
    const int64_t blk_bytes = static_cast<int64_t>(B) * D_HALF;
    const int64_t src_idx = bkv_cold_idx(block_table, P, h, sb, H_kv, M);
    if (src_idx < 0) return;
    const uint8_t* sk_src = reinterpret_cast<const uint8_t*>(cpu_k) + src_idx * blk_bytes;
    const uint8_t* sv_src = reinterpret_cast<const uint8_t*>(cpu_v) + src_idx * blk_bytes;
    const float* ks_ptr = cpu_sk + src_idx * B;
    const float* vs_ptr = cpu_sv + src_idx * B;

    const int64_t tok_stride = static_cast<int64_t>(H_kv) * D_CONST;
    const int64_t dst_base = static_cast<int64_t>(ds) * B * tok_stride + static_cast<int64_t>(h) * D_CONST;
    half* dk = hot_k + dst_base;
    half* dv = hot_v + dst_base;

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    for (int32_t tok = warp_id; tok < B; tok += 8) {
        dequantize_vec_wht4_to_f16_warp<D_CONST>(sk_src + static_cast<int64_t>(tok) * D_HALF, ks_ptr[tok],
                                                 signs, dk + static_cast<int64_t>(tok) * tok_stride, lane);
        dequantize_vec_wht4_to_f16_warp<D_CONST>(sv_src + static_cast<int64_t>(tok) * D_HALF, vs_ptr[tok],
                                                 signs, dv + static_cast<int64_t>(tok) * tok_stride, lane);
    }
}

// Non-UVA staged gather kernels (reads packed GPU staging buffer [n_valid, B, host_kv_dim])
__global__ void staged_gather_int8_kernel(
    const int8_t* __restrict__ st_k, const int8_t* __restrict__ st_v,
    const float* __restrict__ st_sk, const float* __restrict__ st_sv,
    const int32_t* __restrict__ th, const int32_t* __restrict__ ts,
    half* __restrict__ hot_k, half* __restrict__ hot_v,
    int32_t n_valid, int32_t H_kv, int32_t W, int32_t B, int32_t D
) {
    const int32_t task = static_cast<int32_t>(blockIdx.x);
    if (task >= n_valid) return;
    const int32_t h = th[task], ds = ts[task];
    if (h < 0 || h >= H_kv || ds < 0 || ds >= W) return;

    const int64_t blk_elems = static_cast<int64_t>(B) * D;
    const int8_t* sk_src = st_k + static_cast<int64_t>(task) * blk_elems;
    const int8_t* sv_src = st_v + static_cast<int64_t>(task) * blk_elems;
    const float* ks_ptr = st_sk + static_cast<int64_t>(task) * B;
    const float* vs_ptr = st_sv + static_cast<int64_t>(task) * B;

    const int64_t tok_stride = static_cast<int64_t>(H_kv) * D;
    const int64_t dst_base = static_cast<int64_t>(ds) * B * tok_stride + static_cast<int64_t>(h) * D;
    half* dk = hot_k + dst_base;
    half* dv = hot_v + dst_base;
    for (int64_t idx = threadIdx.x; idx < blk_elems; idx += blockDim.x) {
        int64_t tok = idx / D, d = idx - tok * D;
        int64_t off = tok * tok_stride + d;
        dk[off] = __float2half(static_cast<float>(sk_src[idx]) * ks_ptr[tok]);
        dv[off] = __float2half(static_cast<float>(sv_src[idx]) * vs_ptr[tok]);
    }
}

template <int D_CONST>
__global__ void staged_gather_wht4_kernel(
    const int8_t* __restrict__ st_k, const int8_t* __restrict__ st_v,
    const float* __restrict__ st_sk, const float* __restrict__ st_sv,
    const float* __restrict__ signs,
    const int32_t* __restrict__ th, const int32_t* __restrict__ ts,
    half* __restrict__ hot_k, half* __restrict__ hot_v,
    int32_t n_valid, int32_t H_kv, int32_t W, int32_t B
) {
    const int32_t task = static_cast<int32_t>(blockIdx.x);
    if (task >= n_valid) return;
    const int32_t h = th[task], ds = ts[task];
    if (h < 0 || h >= H_kv || ds < 0 || ds >= W) return;

    constexpr int32_t D_HALF = D_CONST / 2;
    const int64_t blk_bytes = static_cast<int64_t>(B) * D_HALF;
    const uint8_t* sk_src = reinterpret_cast<const uint8_t*>(st_k) + static_cast<int64_t>(task) * blk_bytes;
    const uint8_t* sv_src = reinterpret_cast<const uint8_t*>(st_v) + static_cast<int64_t>(task) * blk_bytes;
    const float* ks_ptr = st_sk + static_cast<int64_t>(task) * B;
    const float* vs_ptr = st_sv + static_cast<int64_t>(task) * B;

    const int64_t tok_stride = static_cast<int64_t>(H_kv) * D_CONST;
    const int64_t dst_base = static_cast<int64_t>(ds) * B * tok_stride + static_cast<int64_t>(h) * D_CONST;
    half* dk = hot_k + dst_base;
    half* dv = hot_v + dst_base;

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    for (int32_t tok = warp_id; tok < B; tok += 8) {
        dequantize_vec_wht4_to_f16_warp<D_CONST>(sk_src + static_cast<int64_t>(tok) * D_HALF, ks_ptr[tok],
                                                 signs, dk + static_cast<int64_t>(tok) * tok_stride, lane);
        dequantize_vec_wht4_to_f16_warp<D_CONST>(sv_src + static_cast<int64_t>(tok) * D_HALF, vs_ptr[tok],
                                                 signs, dv + static_cast<int64_t>(tok) * tok_stride, lane);
    }
}

// ---- 4. 1-Launch Block-Boundary Flush + Ring Rotate + Seal + Zero + Rebind ----
// Handles BOTH linear fill (`new_blk < W`: flush & seal prev_slot = prev_blk, zero new_slot = new_blk, no ring rotate)
// AND sparse steady state (`new_blk >= W`: flush & seal tail_slot = W-1, copy -> ring_slot, zero W-1, rebind).

template <int D_CONST, bool SPHERE, bool WHT4>
__global__ void flush_rotate_seal_kernel(
    half* __restrict__ hot_k, half* __restrict__ hot_v,
    int8_t* __restrict__ cpu_k, int8_t* __restrict__ cpu_v,
    float* __restrict__ cpu_sk, float* __restrict__ cpu_sv,
    int32_t* __restrict__ gpu_to_cpu, int32_t* __restrict__ cpu_to_gpu,
    int64_t* __restrict__ last_selected_step,
    const float* __restrict__ tail_k_min, const float* __restrict__ tail_k_max,
    int8_t* __restrict__ idx_k_min, int8_t* __restrict__ idx_k_max,
    float* __restrict__ idx_smin, float* __restrict__ idx_smax,
    const float* __restrict__ wht_signs,
    uint8_t* __restrict__ sphere_packed, float* __restrict__ sphere_scale, half* __restrict__ sphere_radii,
    int32_t H_kv, int32_t W, int32_t M, int32_t B, int32_t D_runtime, int32_t rope_dim,
    int32_t max_seq_len, int32_t local_blocks, int32_t lstart,
    int32_t cpu_M, int32_t cpu_dst_blk,
    int32_t static_pos, int64_t step,
    const long long* __restrict__ d_pos_ptr,
    const int32_t* __restrict__ d_seq_len_ptr,
    const int64_t* __restrict__ d_step_ptr
) {
    const int32_t h = static_cast<int32_t>(blockIdx.x);
    if (h >= H_kv) return;

    int32_t pos = static_pos;
    if (d_pos_ptr != nullptr) pos = static_cast<int32_t>(*d_pos_ptr);
    else if (d_seq_len_ptr != nullptr) pos = *d_seq_len_ptr;
    if (pos <= 0 || pos >= max_seq_len) return;
    const int32_t new_blk = pos / B;
    if (pos != new_blk * B) return;   // not on a block boundary
    if (d_step_ptr != nullptr) step = *d_step_ptr;

    const int32_t prev_blk  = new_blk - 1;
    const int32_t prev_slot = (new_blk < W) ? prev_blk : (W - 1);
    const int32_t new_slot  = (new_blk < W) ? new_blk  : (W - 1);
    const int32_t ring_slot = (new_blk < W) ? -1 : canonical_ring_slot(prev_blk, lstart, local_blocks);
    const int32_t host_blk  = (cpu_dst_blk >= 0) ? cpu_dst_blk : prev_blk;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int32_t D = (D_CONST > 0) ? D_CONST : D_runtime;
    const int64_t tok_stride = static_cast<int64_t>(H_kv) * D;
    const int64_t slot_stride = static_cast<int64_t>(B) * tok_stride;
    const int64_t head_off = static_cast<int64_t>(h) * D;
    const int64_t blk_elems = static_cast<int64_t>(B) * D;

    // 1) Quantize & flush prev_slot -> pinned host (or non-UVA flush staging at host_blk)
    if (prev_slot >= 0 && prev_slot < W && prev_blk >= 0 && prev_blk < M && host_blk >= 0 && host_blk < cpu_M) {
        const int64_t src_base = static_cast<int64_t>(prev_slot) * slot_stride + head_off;
        const int64_t dst_blk_idx = static_cast<int64_t>(h) * cpu_M + host_blk;
        float* sk_ptr = cpu_sk + dst_blk_idx * B;
        float* sv_ptr = cpu_sv + dst_blk_idx * B;
        if constexpr (WHT4) {
            constexpr int32_t DH = D_CONST / 2;
            uint8_t* dk = reinterpret_cast<uint8_t*>(cpu_k) + dst_blk_idx * (static_cast<int64_t>(B) * DH);
            uint8_t* dv = reinterpret_cast<uint8_t*>(cpu_v) + dst_blk_idx * (static_cast<int64_t>(B) * DH);
            for (int32_t t = warp_id; t < B; t += 8) {
                const half* tk = hot_k + src_base + static_cast<int64_t>(t) * tok_stride;
                const half* tv = hot_v + src_base + static_cast<int64_t>(t) * tok_stride;
                quantize_vec_wht4_warp<half, D_CONST>(tk, wht_signs, dk + static_cast<int64_t>(t) * DH, sk_ptr + t, lane);
                quantize_vec_wht4_warp<half, D_CONST>(tv, wht_signs, dv + static_cast<int64_t>(t) * DH, sv_ptr + t, lane);
            }
        } else {
            int8_t* dk = cpu_k + dst_blk_idx * blk_elems;
            int8_t* dv = cpu_v + dst_blk_idx * blk_elems;
            for (int32_t t = warp_id; t < B; t += 8) {
                const half* tk = hot_k + src_base + static_cast<int64_t>(t) * tok_stride;
                const half* tv = hot_v + src_base + static_cast<int64_t>(t) * tok_stride;
                quantize_token_int8_warp<half>(tk, tv, dk + static_cast<int64_t>(t) * D, dv + static_cast<int64_t>(t) * D,
                                               sk_ptr + t, sv_ptr + t, D, lane);
            }
        }
    }

    // 2) Copy prev_slot -> ring_slot when rotating into local ring
    if (ring_slot >= 0 && ring_slot < W && ring_slot != prev_slot) {
        const int64_t src_base = static_cast<int64_t>(prev_slot) * slot_stride + head_off;
        const int64_t dst_base = static_cast<int64_t>(ring_slot) * slot_stride + head_off;
        for (int64_t idx = tid; idx < blk_elems; idx += 256) {
            int64_t t = idx / D, d = idx - t * D;
            int64_t off = t * tok_stride + d;
            hot_k[dst_base + off] = hot_k[src_base + off];
            hot_v[dst_base + off] = hot_v[src_base + off];
        }
    }

    // 3) Seal completed block into GPU index (BEFORE zeroing new_slot, since prev_slot == new_slot == W-1!)
    if constexpr (SPHERE) {
        // Externally scored layer (--basinkv-qsa trunk): no sphere index to seal.
        if (sphere_packed != nullptr && warp_id == 0 && prev_slot >= 0 && prev_blk >= 0 && prev_blk < M) {
            const int64_t src_base = static_cast<int64_t>(prev_slot) * slot_stride + head_off;
            const int64_t bidx = static_cast<int64_t>(h) * M + prev_blk;
            seal_sphere_block_warp<half, D_CONST>(
                hot_k + src_base, tok_stride, wht_signs, B, rope_dim,
                sphere_packed + bidx * (D_CONST / 2), sphere_scale + bidx, sphere_radii + bidx * 2, lane);
        }
    } else {
        if (prev_blk >= 0 && prev_blk < M && tail_k_min != nullptr && idx_k_min != nullptr) {
            const int64_t bidx = static_cast<int64_t>(h) * M + prev_blk;
            seal_quest_int8_head(
                tail_k_min + static_cast<int64_t>(h) * D, tail_k_max + static_cast<int64_t>(h) * D,
                idx_k_min + bidx * D, idx_k_max + bidx * D,
                idx_smin + bidx, idx_smax + bidx, D, warp_id, lane);
        }
    }

    __syncthreads();

    // 4) Zero new_slot
    if (new_slot >= 0 && new_slot < W) {
        const int64_t dst_base = static_cast<int64_t>(new_slot) * slot_stride + head_off;
        const half zf = __float2half(0.0f);
        for (int64_t idx = tid; idx < blk_elems; idx += 256) {
            int64_t t = idx / D, d = idx - t * D;
            int64_t off = t * tok_stride + d;
            hot_k[dst_base + off] = zf;
            hot_v[dst_base + off] = zf;
        }
    }

    // 5) Rebind page tables (ring first, then new open slot)
    if (tid == 0) {
        int32_t* g2c = gpu_to_cpu + static_cast<int64_t>(h) * W;
        int32_t* c2g = cpu_to_gpu + static_cast<int64_t>(h) * M;
        int64_t* lrs = last_selected_step + static_cast<int64_t>(h) * W;
        if (ring_slot >= 0 && ring_slot < W && prev_blk >= 0 && prev_blk < M) {
            rebind_slot(g2c, c2g, W, M, ring_slot, prev_blk);
            lrs[ring_slot] = step;
        }
        if (new_slot >= 0 && new_slot < W && new_blk >= 0 && new_blk < M) {
            rebind_slot(g2c, c2g, W, M, new_slot, new_blk);
            lrs[new_slot] = step;
        }
    }
}

// ---- 5. Single-Token Decode Append (Dynamic / CUDA-Graph-Safe & Eager) ----
// Grid: (1), Block: (256). Writes hot_k/hot_v using __float2half (bit-identical to store_f16!),
// updates open-tail FP32 extrema (Quest mode), rebinds on off == 0, updates *d_seq_len and *d_eff_pos.
__global__ void append_decode_token_kernel(
    half* __restrict__ hot_k, half* __restrict__ hot_v,
    float* __restrict__ tail_k_min, float* __restrict__ tail_k_max,
    int32_t* __restrict__ gpu_to_cpu, int32_t* __restrict__ cpu_to_gpu,
    int64_t* __restrict__ last_selected_step,
    const float* __restrict__ k_new, const float* __restrict__ v_new,
    const long long* __restrict__ d_pos_ptr,
    int32_t* __restrict__ d_seq_len, const int64_t* __restrict__ d_step_ptr,
    long long* __restrict__ d_eff_pos,
    int32_t static_pos, int64_t static_step,
    int32_t H_kv, int32_t W, int32_t M, int32_t B, int32_t D, int32_t max_seq_len
) {
    int32_t pos = static_pos;
    if (d_pos_ptr != nullptr) pos = static_cast<int32_t>(*d_pos_ptr);
    else if (static_pos < 0 && d_seq_len != nullptr) pos = *d_seq_len;
    if (pos < 0 || pos >= max_seq_len) return;
    int64_t step = (d_step_ptr != nullptr) ? (*d_step_ptr) : static_step;

    const int32_t blk = pos / B;
    const int32_t off = pos - blk * B;
    const int32_t dst_slot = (blk < W) ? blk : (W - 1);
    const int32_t dst_row  = dst_slot * B + off;
    const int64_t total    = static_cast<int64_t>(H_kv) * D;
    const int64_t row_off  = static_cast<int64_t>(dst_row) * total;

    for (int64_t idx = threadIdx.x; idx < total; idx += blockDim.x) {
        const half kv = __float2half(k_new[idx]);
        const half vv = __float2half(v_new[idx]);
        hot_k[row_off + idx] = kv;
        hot_v[row_off + idx] = vv;

        if (tail_k_min != nullptr) {
            const float f = __half2float(kv);
            if (off == 0) {
                tail_k_min[idx] = f;
                tail_k_max[idx] = f;
            } else {
                tail_k_min[idx] = fminf(tail_k_min[idx], f);
                tail_k_max[idx] = fmaxf(tail_k_max[idx], f);
            }
        }
        if (off == 0) {
            int32_t h = static_cast<int32_t>(idx / D);
            int32_t d = static_cast<int32_t>(idx - static_cast<int64_t>(h) * D);
            if (d == 0) {
                rebind_slot(gpu_to_cpu + static_cast<int64_t>(h) * W,
                            cpu_to_gpu + static_cast<int64_t>(h) * M, W, M, dst_slot, blk);
                last_selected_step[static_cast<int64_t>(h) * W + dst_slot] = step;
            }
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        if (d_seq_len) *d_seq_len = pos + 1;
        if (d_eff_pos) *d_eff_pos = static_cast<long long>(dst_row);
    }
}

// ---- 6. Prefill Block Quantize + Index Seal Kernels ----
// Quantize `n_blks` full blocks starting at `blk0` directly from FP32 NHD `[n_tokens, H_kv, D]`
// (token offset `tok0 = blk0 * B - start_pos`, may start mid-block if handled separately; here all
// tokens of each full block lie inside `k_in`/`v_in`, OR come from host/hot_k for boundary block).

template <int D_CONST, bool SPHERE, bool WHT4>
__global__ void prefill_seal_full_blocks_kernel(
    const float* __restrict__ k_in, const float* __restrict__ v_in, // NHD FP32 [n_tok, H_kv, D]
    int8_t* __restrict__ cpu_k, int8_t* __restrict__ cpu_v,
    float* __restrict__ cpu_sk, float* __restrict__ cpu_sv,
    int8_t* __restrict__ idx_k_min, int8_t* __restrict__ idx_k_max,
    float* __restrict__ idx_smin, float* __restrict__ idx_smax,
    const float* __restrict__ wht_signs,
    uint8_t* __restrict__ sphere_packed, float* __restrict__ sphere_scale, half* __restrict__ sphere_radii,
    int32_t H_kv, int32_t M, int32_t cpu_M, int32_t B, int32_t D_runtime, int32_t rope_dim,
    int32_t blk0, int32_t cpu_blk0, int32_t n_blks, int32_t in_tok_offset,
    const int32_t* __restrict__ block_table, int32_t P
) {
    const int32_t bi = static_cast<int32_t>(blockIdx.x);
    const int32_t h  = static_cast<int32_t>(blockIdx.y);
    if (bi >= n_blks || h >= H_kv) return;

    const int32_t blk     = blk0 + bi;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int32_t D = (D_CONST > 0) ? D_CONST : D_runtime;
    const int64_t in_tok_stride = static_cast<int64_t>(H_kv) * D;
    const int64_t in_blk_base = static_cast<int64_t>(in_tok_offset + bi * B) * in_tok_stride + static_cast<int64_t>(h) * D;

    // 1) Quantize each token in block -> host KV (skipped when cpu_k == nullptr for index-only rebuild)
    if (cpu_k != nullptr) {
        const int64_t dst_blk_idx = (block_table != nullptr)
                                        ? bkv_cold_idx(block_table, P, h, blk, H_kv, cpu_M)
                                        : (static_cast<int64_t>(h) * cpu_M + (cpu_blk0 + bi));
        if (dst_blk_idx < 0) return;
        float* sk_ptr = cpu_sk + dst_blk_idx * B;
        float* sv_ptr = cpu_sv + dst_blk_idx * B;
        if constexpr (WHT4) {
            constexpr int32_t DH = D_CONST / 2;
            uint8_t* dk = reinterpret_cast<uint8_t*>(cpu_k) + dst_blk_idx * (static_cast<int64_t>(B) * DH);
            uint8_t* dv = reinterpret_cast<uint8_t*>(cpu_v) + dst_blk_idx * (static_cast<int64_t>(B) * DH);
            for (int32_t t = warp_id; t < B; t += 8) {
                const float* tk = k_in + in_blk_base + static_cast<int64_t>(t) * in_tok_stride;
                const float* tv = v_in + in_blk_base + static_cast<int64_t>(t) * in_tok_stride;
                quantize_vec_wht4_warp<float, D_CONST>(tk, wht_signs, dk + static_cast<int64_t>(t) * DH, sk_ptr + t, lane);
                quantize_vec_wht4_warp<float, D_CONST>(tv, wht_signs, dv + static_cast<int64_t>(t) * DH, sv_ptr + t, lane);
            }
        } else {
            int8_t* dk = cpu_k + dst_blk_idx * (static_cast<int64_t>(B) * D);
            int8_t* dv = cpu_v + dst_blk_idx * (static_cast<int64_t>(B) * D);
            for (int32_t t = warp_id; t < B; t += 8) {
                const float* tk = k_in + in_blk_base + static_cast<int64_t>(t) * in_tok_stride;
                const float* tv = v_in + in_blk_base + static_cast<int64_t>(t) * in_tok_stride;
                quantize_token_int8_warp<float>(tk, tv, dk + static_cast<int64_t>(t) * D, dv + static_cast<int64_t>(t) * D,
                                                sk_ptr + t, sv_ptr + t, D, lane);
            }
        }
    }

    // 2) Seal GPU index for block `blk`
    const int64_t idx_blk = static_cast<int64_t>(h) * M + blk;
    if constexpr (SPHERE) {
        // Externally scored layer (--basinkv-qsa trunk): no sphere index to seal.
        if (sphere_packed != nullptr && warp_id == 0) {
            seal_sphere_block_warp<float, D_CONST>(
                k_in + in_blk_base, in_tok_stride, wht_signs, B, rope_dim,
                sphere_packed + idx_blk * (D_CONST / 2), sphere_scale + idx_blk, sphere_radii + idx_blk * 2, lane);
        }
    } else if (idx_k_min != nullptr) {
        // Compute exact per-dim min/max across B tokens into shared memory, then outward-round into INT8
        extern __shared__ float smem_mm[];
        float* s_min = smem_mm;
        float* s_max = smem_mm + D;
        for (int32_t d = tid; d < D; d += 256) {
            float mn = __half2float(__float2half(k_in[in_blk_base + d]));
            float mx = mn;
            for (int32_t t = 1; t < B; ++t) {
                float f = __half2float(__float2half(k_in[in_blk_base + static_cast<int64_t>(t) * in_tok_stride + d]));
                mn = fminf(mn, f);
                mx = fmaxf(mx, f);
            }
            s_min[d] = mn;
            s_max[d] = mx;
        }
        __syncthreads();
        seal_quest_int8_head(s_min, s_max, idx_k_min + idx_blk * D, idx_k_max + idx_blk * D,
                             idx_smin + idx_blk, idx_smax + idx_blk, D, warp_id, lane);
    }
}

// Seal & quantize ONE full block already sitting in FP16 hot_k/hot_v[src_slot] -> host[host_blk] & index[blk]
template <int D_CONST, bool SPHERE, bool WHT4>
__global__ void seal_hot_slot_block_kernel(
    const half* __restrict__ hot_k, const half* __restrict__ hot_v,
    int8_t* __restrict__ cpu_k, int8_t* __restrict__ cpu_v,
    float* __restrict__ cpu_sk, float* __restrict__ cpu_sv,
    int8_t* __restrict__ idx_k_min, int8_t* __restrict__ idx_k_max,
    float* __restrict__ idx_smin, float* __restrict__ idx_smax,
    const float* __restrict__ wht_signs,
    uint8_t* __restrict__ sphere_packed, float* __restrict__ sphere_scale, half* __restrict__ sphere_radii,
    int32_t H_kv, int32_t M, int32_t cpu_M, int32_t B, int32_t D_runtime, int32_t rope_dim,
    int32_t src_slot, int32_t blk, int32_t host_blk
) {
    const int32_t h = static_cast<int32_t>(blockIdx.x);
    if (h >= H_kv) return;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int32_t D = (D_CONST > 0) ? D_CONST : D_runtime;
    const int64_t tok_stride = static_cast<int64_t>(H_kv) * D;
    const int64_t src_base = static_cast<int64_t>(src_slot) * B * tok_stride + static_cast<int64_t>(h) * D;
    const int64_t dst_blk_idx = static_cast<int64_t>(h) * cpu_M + host_blk;
    float* sk_ptr = cpu_sk + dst_blk_idx * B;
    float* sv_ptr = cpu_sv + dst_blk_idx * B;

    if constexpr (WHT4) {
        constexpr int32_t DH = D_CONST / 2;
        uint8_t* dk = reinterpret_cast<uint8_t*>(cpu_k) + dst_blk_idx * (static_cast<int64_t>(B) * DH);
        uint8_t* dv = reinterpret_cast<uint8_t*>(cpu_v) + dst_blk_idx * (static_cast<int64_t>(B) * DH);
        for (int32_t t = warp_id; t < B; t += 8) {
            const half* tk = hot_k + src_base + static_cast<int64_t>(t) * tok_stride;
            const half* tv = hot_v + src_base + static_cast<int64_t>(t) * tok_stride;
            quantize_vec_wht4_warp<half, D_CONST>(tk, wht_signs, dk + static_cast<int64_t>(t) * DH, sk_ptr + t, lane);
            quantize_vec_wht4_warp<half, D_CONST>(tv, wht_signs, dv + static_cast<int64_t>(t) * DH, sv_ptr + t, lane);
        }
    } else {
        int8_t* dk = cpu_k + dst_blk_idx * (static_cast<int64_t>(B) * D);
        int8_t* dv = cpu_v + dst_blk_idx * (static_cast<int64_t>(B) * D);
        for (int32_t t = warp_id; t < B; t += 8) {
            const half* tk = hot_k + src_base + static_cast<int64_t>(t) * tok_stride;
            const half* tv = hot_v + src_base + static_cast<int64_t>(t) * tok_stride;
            quantize_token_int8_warp<half>(tk, tv, dk + static_cast<int64_t>(t) * D, dv + static_cast<int64_t>(t) * D,
                                           sk_ptr + t, sv_ptr + t, D, lane);
        }
    }

    const int64_t idx_blk = static_cast<int64_t>(h) * M + blk;
    if constexpr (SPHERE) {
        // Externally scored layer (--basinkv-qsa trunk): no sphere index to seal.
        if (sphere_packed != nullptr && warp_id == 0) {
            seal_sphere_block_warp<half, D_CONST>(
                hot_k + src_base, tok_stride, wht_signs, B, rope_dim,
                sphere_packed + idx_blk * (D_CONST / 2), sphere_scale + idx_blk, sphere_radii + idx_blk * 2, lane);
        }
    } else if (idx_k_min != nullptr) {
        extern __shared__ float smem_mm[];
        float* s_min = smem_mm;
        float* s_max = smem_mm + D;
        for (int32_t d = tid; d < D; d += 256) {
            float mn = __half2float(hot_k[src_base + d]);
            float mx = mn;
            for (int32_t t = 1; t < B; ++t) {
                float f = __half2float(hot_k[src_base + static_cast<int64_t>(t) * tok_stride + d]);
                mn = fminf(mn, f);
                mx = fmaxf(mx, f);
            }
            s_min[d] = mn;
            s_max[d] = mx;
        }
        __syncthreads();
        seal_quest_int8_head(s_min, s_max, idx_k_min + idx_blk * D, idx_k_max + idx_blk * D,
                             idx_smin + idx_blk, idx_smax + idx_blk, D, warp_id, lane);
    }
}

// Copy `count` contiguous FP32 NHD rows from `k_in`/`v_in` [in_row0 ..) into FP16 NHD `hot_k`/`hot_v` [dst_row0 ..)
__global__ void copy_f32_to_f16_rows_kernel(
    const float* __restrict__ k_in, const float* __restrict__ v_in,
    half* __restrict__ hot_k, half* __restrict__ hot_v,
    int64_t in_row0, int64_t dst_row0, int32_t count, int32_t row_elems
) {
    const int64_t total = static_cast<int64_t>(count) * row_elems;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int64_t src_i = in_row0 * row_elems + idx;
    const int64_t dst_i = dst_row0 * row_elems + idx;
    hot_k[dst_i] = __float2half(k_in[src_i]);
    hot_v[dst_i] = __float2half(v_in[src_i]);
}

// Recompute exact FP32 tail_k_min / tail_k_max from hot_k[slot][0 .. valid_toks)
__global__ void recompute_tail_extrema_kernel(
    const half* __restrict__ hot_k, float* __restrict__ tail_k_min, float* __restrict__ tail_k_max,
    int32_t H_kv, int32_t B, int32_t D, int32_t slot, int32_t valid_toks
) {
    const int64_t total = static_cast<int64_t>(H_kv) * D;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int32_t h = static_cast<int32_t>(idx / D);
    const int32_t d = static_cast<int32_t>(idx - static_cast<int64_t>(h) * D);
    if (valid_toks <= 0) {
        tail_k_min[idx] = 0.0f;
        tail_k_max[idx] = 0.0f;
        return;
    }
    const int64_t tok_stride = static_cast<int64_t>(H_kv) * D;
    const int64_t base = static_cast<int64_t>(slot) * B * tok_stride + static_cast<int64_t>(h) * D + d;
    float mn = __half2float(hot_k[base]);
    float mx = mn;
    for (int32_t t = 1; t < valid_toks; ++t) {
        float f = __half2float(hot_k[base + static_cast<int64_t>(t) * tok_stride]);
        mn = fminf(mn, f);
        mx = fmaxf(mx, f);
    }
    tail_k_min[idx] = mn;
    tail_k_max[idx] = mx;
}

// Zero `count` rows starting at `dst_row0` in hot_k/hot_v
__global__ void zero_f16_rows_kernel(half* hot_k, half* hot_v, int64_t dst_row0, int32_t count, int32_t row_elems) {
    const int64_t total = static_cast<int64_t>(count) * row_elems;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int64_t dst_i = dst_row0 * row_elems + idx;
    hot_k[dst_i] = __float2half(0.0f);
    hot_v[dst_i] = __float2half(0.0f);
}

// ---- 7. Materialize Logical Range [row0, row0 + count) -> Contiguous NHD FP16 ----
// Dequantizes full-block rows from pinned host KV (INT8 or WHT-INT4) and copies any unsealed
// open-tail rows (`row >= flushed_blks * B`) directly from hot_k/hot_v[tail_slot].

__global__ void materialize_range_int8_kernel(
    const int8_t* __restrict__ cpu_k, const int8_t* __restrict__ cpu_v,
    const float* __restrict__ cpu_sk, const float* __restrict__ cpu_sv,
    const half* __restrict__ hot_k, const half* __restrict__ hot_v,
    half* __restrict__ dst_k, half* __restrict__ dst_v,
    int32_t H_kv, int32_t M, int32_t B, int32_t D,
    int32_t row0, int32_t count, int32_t flushed_rows, int32_t tail_slot,
    const int32_t* __restrict__ block_table, int32_t P
) {
    const int32_t r = static_cast<int32_t>(blockIdx.x);
    const int32_t h = static_cast<int32_t>(blockIdx.y);
    if (r >= count || h >= H_kv) return;
    const int32_t log_row = row0 + r;
    const int64_t dst_off = (static_cast<int64_t>(r) * H_kv + h) * D;

    if (log_row < flushed_rows) {
        const int32_t blk = log_row / B;
        const int32_t off = log_row - blk * B;
        const int64_t bidx = bkv_cold_idx(block_table, P, h, blk, H_kv, M);
        if (bidx < 0) return;
        const int64_t src_base = (bidx * B + off) * D;
        const float ks = cpu_sk[bidx * B + off];
        const float vs = cpu_sv[bidx * B + off];
        for (int32_t d = threadIdx.x; d < D; d += blockDim.x) {
            dst_k[dst_off + d] = __float2half(static_cast<float>(cpu_k[src_base + d]) * ks);
            dst_v[dst_off + d] = __float2half(static_cast<float>(cpu_v[src_base + d]) * vs);
        }
    } else {
        const int32_t off = log_row - flushed_rows;
        const int64_t hot_row = static_cast<int64_t>(tail_slot) * B + off;
        const int64_t src_off = (hot_row * H_kv + h) * D;
        for (int32_t d = threadIdx.x; d < D; d += blockDim.x) {
            dst_k[dst_off + d] = hot_k[src_off + d];
            dst_v[dst_off + d] = hot_v[src_off + d];
        }
    }
}

template <int D_CONST>
__global__ void materialize_range_wht4_kernel(
    const int8_t* __restrict__ cpu_k, const int8_t* __restrict__ cpu_v,
    const float* __restrict__ cpu_sk, const float* __restrict__ cpu_sv,
    const float* __restrict__ signs,
    const half* __restrict__ hot_k, const half* __restrict__ hot_v,
    half* __restrict__ dst_k, half* __restrict__ dst_v,
    int32_t H_kv, int32_t M, int32_t B,
    int32_t row0, int32_t count, int32_t flushed_rows, int32_t tail_slot,
    const int32_t* __restrict__ block_table, int32_t P
) {
    // 1 warp per (row, h) -> 8 warps per block
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int32_t item = static_cast<int32_t>(blockIdx.x) * 8 + warp_id;
    const int32_t total_items = count * H_kv;
    if (item >= total_items) return;
    const int32_t r = item / H_kv;
    const int32_t h = item - r * H_kv;
    const int32_t log_row = row0 + r;
    const int64_t dst_off = static_cast<int64_t>(item) * D_CONST;

    if (log_row < flushed_rows) {
        constexpr int32_t DH = D_CONST / 2;
        const int32_t blk = log_row / B;
        const int32_t off = log_row - blk * B;
        const int64_t bidx = bkv_cold_idx(block_table, P, h, blk, H_kv, M);
        if (bidx < 0) return;
        const int64_t src_base = (bidx * B + off) * DH;
        const uint8_t* sk = reinterpret_cast<const uint8_t*>(cpu_k) + src_base;
        const uint8_t* sv = reinterpret_cast<const uint8_t*>(cpu_v) + src_base;
        dequantize_vec_wht4_to_f16_warp<D_CONST>(sk, cpu_sk[bidx * B + off], signs, dst_k + dst_off, lane);
        dequantize_vec_wht4_to_f16_warp<D_CONST>(sv, cpu_sv[bidx * B + off], signs, dst_v + dst_off, lane);
    } else {
        const int32_t off = log_row - flushed_rows;
        const int64_t hot_row = static_cast<int64_t>(tail_slot) * B + off;
        const int64_t src_off = (hot_row * H_kv + h) * D_CONST;
        for (int32_t d = lane; d < D_CONST; d += 32) {
            dst_k[dst_off + d] = hot_k[src_off + d];
            dst_v[dst_off + d] = hot_v[src_off + d];
        }
    }
}

// Build canonical BasinKV page tables (gpu_to_cpu, cpu_to_gpu, last_selected_step) directly on the GPU
// (1 block of 256 threads per KV head) and mark which resident slots actually need host-KV decompression.
__global__ void rebuild_page_table_uva_kernel(
    int32_t* __restrict__ gpu_to_cpu,
    int32_t* __restrict__ cpu_to_gpu,
    int64_t* __restrict__ last_selected_step,
    int32_t* __restrict__ old_g2c_tmp,
    uint8_t* __restrict__ reseed_dirty,
    int32_t H_kv, int32_t W, int32_t M, int32_t B,
    int32_t sink, int32_t local, int32_t lstart, int32_t tslot,
    int32_t old_seq_len, int32_t new_seq_len, int64_t step,
    bool preserve_sparse, bool allow_diff_skip
) {
    const int32_t h = static_cast<int32_t>(blockIdx.x);
    if (h >= H_kv) return;
    const int32_t tid = static_cast<int32_t>(threadIdx.x);

    int32_t* g_row     = gpu_to_cpu + static_cast<int64_t>(h) * W;
    int32_t* c_row     = cpu_to_gpu + static_cast<int64_t>(h) * M;
    int64_t* lrs_row   = last_selected_step + static_cast<int64_t>(h) * W;
    int32_t* old_g     = old_g2c_tmp + static_cast<int64_t>(h) * W;
    uint8_t* dirty_row = reseed_dirty + static_cast<int64_t>(h) * W;

    for (int32_t s = tid; s < W; s += static_cast<int32_t>(blockDim.x)) {
        old_g[s]   = g_row[s];
        g_row[s]   = -1;
        lrs_row[s] = step;
    }
    for (int32_t b = tid; b < M; b += static_cast<int32_t>(blockDim.x)) {
        c_row[b] = -1;
    }
    __syncthreads();

    const int32_t full_blks = new_seq_len / B;
    const int32_t n_blks    = (new_seq_len + B - 1) / B;
    const int32_t last_blk  = (new_seq_len > 0) ? ((new_seq_len - 1) / B) : -1;

    if (new_seq_len > 0) {
        if (new_seq_len <= W * B) {
            for (int32_t b = tid; b < n_blks; b += static_cast<int32_t>(blockDim.x)) {
                g_row[b] = b;
                c_row[b] = b;
            }
            __syncthreads();
            for (int32_t s = tid; s < W; s += static_cast<int32_t>(blockDim.x)) {
                dirty_row[s] = (s < full_blks) ? 1u : 0u;
            }
            return;
        }

        const int32_t ring_start_blk = last_blk - (local - 1);
        for (int32_t b = tid; b < sink; b += static_cast<int32_t>(blockDim.x)) {
            g_row[b] = b;
            c_row[b] = b;
        }
        const int32_t ring_cnt = last_blk - ring_start_blk;
        for (int32_t i = tid; i < ring_cnt; i += static_cast<int32_t>(blockDim.x)) {
            const int32_t b  = ring_start_blk + i;
            const int32_t rs = canonical_ring_slot(b, lstart, local);
            g_row[rs] = b;
            c_row[b]  = rs;
        }
        if (tid == 0) {
            g_row[tslot]    = last_blk;
            c_row[last_blk] = tslot;
        }
        __syncthreads();

        // Thread 0 performs exact sequential sparse preservation + most-recent eligible backfill (<= 2048 slots)
        if (tid == 0) {
            if (preserve_sparse && old_seq_len > W * B) {
                for (int32_t s = sink; s < lstart; ++s) {
                    const int32_t b = old_g[s];
                    if (b >= sink && b < ring_start_blk && c_row[b] < 0) {
                        g_row[s] = b;
                        c_row[b] = s;
                    }
                }
            }
            int32_t cand = ring_start_blk - 1;
            for (int32_t s = sink; s < lstart; ++s) {
                if (g_row[s] >= 0) continue;
                while (cand >= sink && c_row[cand] >= 0) --cand;
                if (cand >= sink) {
                    g_row[s]    = cand;
                    c_row[cand] = s;
                    --cand;
                }
            }
        }
        __syncthreads();

        for (int32_t s = tid; s < W; s += static_cast<int32_t>(blockDim.x)) {
            const int32_t b = g_row[s];
            const bool valid_full = (b >= 0 && b < full_blks);
            const bool unchanged  = allow_diff_skip && (old_seq_len > W * B) && (s < lstart) && (old_g[s] == b);
            dirty_row[s] = (valid_full && !unchanged) ? 1u : 0u;
        }
    } else {
        for (int32_t s = tid; s < W; s += static_cast<int32_t>(blockDim.x)) {
            dirty_row[s] = 0u;
        }
    }
}

// Re-seed hot slab from host KV according to `gpu_to_cpu[H_kv, W]` (for truncate / prefill / import)
__global__ void reseed_hot_from_host_int8_kernel(
    const int8_t* __restrict__ cpu_k, const int8_t* __restrict__ cpu_v,
    const float* __restrict__ cpu_sk, const float* __restrict__ cpu_sv,
    const int32_t* __restrict__ gpu_to_cpu, const uint8_t* __restrict__ reseed_dirty,
    half* __restrict__ hot_k, half* __restrict__ hot_v,
    int32_t H_kv, int32_t M, int32_t W, int32_t B, int32_t D,
    int32_t flushed_blks,
    const int32_t* __restrict__ block_table, int32_t P
) {
    const int32_t slot = static_cast<int32_t>(blockIdx.x);
    const int32_t h    = static_cast<int32_t>(blockIdx.y);
    if (slot >= W || h >= H_kv) return;
    const int64_t hw = static_cast<int64_t>(h) * W + slot;
    if (reseed_dirty != nullptr && reseed_dirty[hw] == 0u) return;
    const int32_t blk = gpu_to_cpu[hw];
    if (blk < 0 || blk >= flushed_blks) return;

    const int64_t blk_elems = static_cast<int64_t>(B) * D;
    const int64_t bidx = bkv_cold_idx(block_table, P, h, blk, H_kv, M);
    if (bidx < 0) return;
    const int8_t* sk_src = cpu_k + bidx * blk_elems;
    const int8_t* sv_src = cpu_v + bidx * blk_elems;
    const float* ks_ptr = cpu_sk + bidx * B;
    const float* vs_ptr = cpu_sv + bidx * B;

    const int64_t tok_stride = static_cast<int64_t>(H_kv) * D;
    const int64_t dst_base = static_cast<int64_t>(slot) * B * tok_stride + static_cast<int64_t>(h) * D;
    half* dk = hot_k + dst_base;
    half* dv = hot_v + dst_base;
    for (int64_t idx = threadIdx.x; idx < blk_elems; idx += blockDim.x) {
        int64_t tok = idx / D, d = idx - tok * D;
        int64_t off = tok * tok_stride + d;
        dk[off] = __float2half(static_cast<float>(sk_src[idx]) * ks_ptr[tok]);
        dv[off] = __float2half(static_cast<float>(sv_src[idx]) * vs_ptr[tok]);
    }
}

template <int D_CONST>
__global__ void reseed_hot_from_host_wht4_kernel(
    const int8_t* __restrict__ cpu_k, const int8_t* __restrict__ cpu_v,
    const float* __restrict__ cpu_sk, const float* __restrict__ cpu_sv,
    const float* __restrict__ signs, const int32_t* __restrict__ gpu_to_cpu,
    const uint8_t* __restrict__ reseed_dirty,
    half* __restrict__ hot_k, half* __restrict__ hot_v,
    int32_t H_kv, int32_t M, int32_t W, int32_t B, int32_t flushed_blks,
    const int32_t* __restrict__ block_table, int32_t P
) {
    const int32_t slot = static_cast<int32_t>(blockIdx.x);
    const int32_t h    = static_cast<int32_t>(blockIdx.y);
    if (slot >= W || h >= H_kv) return;
    const int64_t hw = static_cast<int64_t>(h) * W + slot;
    if (reseed_dirty != nullptr && reseed_dirty[hw] == 0u) return;
    const int32_t blk = gpu_to_cpu[hw];
    if (blk < 0 || blk >= flushed_blks) return;

    constexpr int32_t DH = D_CONST / 2;
    const int64_t bidx = bkv_cold_idx(block_table, P, h, blk, H_kv, M);
    if (bidx < 0) return;
    const uint8_t* sk_src = reinterpret_cast<const uint8_t*>(cpu_k) + bidx * (static_cast<int64_t>(B) * DH);
    const uint8_t* sv_src = reinterpret_cast<const uint8_t*>(cpu_v) + bidx * (static_cast<int64_t>(B) * DH);
    const float* ks_ptr = cpu_sk + bidx * B;
    const float* vs_ptr = cpu_sv + bidx * B;

    const int64_t tok_stride = static_cast<int64_t>(H_kv) * D_CONST;
    const int64_t dst_base = static_cast<int64_t>(slot) * B * tok_stride + static_cast<int64_t>(h) * D_CONST;
    half* dk = hot_k + dst_base;
    half* dv = hot_v + dst_base;

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    for (int32_t tok = warp_id; tok < B; tok += 8) {
        dequantize_vec_wht4_to_f16_warp<D_CONST>(sk_src + static_cast<int64_t>(tok) * DH, ks_ptr[tok],
                                                 signs, dk + static_cast<int64_t>(tok) * tok_stride, lane);
        dequantize_vec_wht4_to_f16_warp<D_CONST>(sv_src + static_cast<int64_t>(tok) * DH, vs_ptr[tok],
                                                 signs, dv + static_cast<int64_t>(tok) * tok_stride, lane);
    }
}

// Convert FP16 NHD [n_rows, H_kv, D] -> FP32 NHD [n_rows, H_kv, D] (for import_rows_f16)
__global__ void f16_to_f32_kernel(const half* src, float* dst, int64_t n) {
    int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __half2float(src[i]);
}

// ============================================================================
// ---- 8. Opt-in Q8_0 GPU Hot Slab Helpers & Kernels (P2-C) ----
// ============================================================================

__device__ __forceinline__ float2 load_q8_pair_f32(const int8_t* codes, const half* scales, int32_t d0) {
    const float sc = __half2float(scales[d0 >> 5]);
    return make_float2(static_cast<float>(codes[d0]) * sc, static_cast<float>(codes[d0 + 1]) * sc);
}

__device__ __forceinline__ void quantize_token_int8_from_q8_warp(
    const int8_t* __restrict__ tk_c, const half* __restrict__ tk_s,
    const int8_t* __restrict__ tv_c, const half* __restrict__ tv_s,
    int8_t* __restrict__ dtk, int8_t* __restrict__ dtv,
    float* __restrict__ out_sk, float* __restrict__ out_sv,
    int32_t D, int lane
) {
    float mk = 0.0f, mv = 0.0f;
    for (int32_t d = lane; d < D; d += 32) {
        float fk = fabsf(static_cast<float>(tk_c[d]) * __half2float(tk_s[d >> 5]));
        float fv = fabsf(static_cast<float>(tv_c[d]) * __half2float(tv_s[d >> 5]));
        if (fk > mk) mk = fk;
        if (fv > mv) mv = fv;
    }
    mk = warp_max_all_f32(mk);
    mv = warp_max_all_f32(mv);
    float sk = fmaxf(__fdiv_rn(mk, 127.0f), 1e-7f);
    float sv = fmaxf(__fdiv_rn(mv, 127.0f), 1e-7f);
    float inv_sk = __fdiv_rn(1.0f, sk);
    float inv_sv = __fdiv_rn(1.0f, sv);
    if (lane == 0) {
        *out_sk = sk;
        *out_sv = sv;
    }
    for (int32_t d = lane; d < D; d += 32) {
        float fk = static_cast<float>(tk_c[d]) * __half2float(tk_s[d >> 5]);
        float fv = static_cast<float>(tv_c[d]) * __half2float(tv_s[d >> 5]);
        dtk[d] = static_cast<int8_t>(fminf(fmaxf(rintf(fk * inv_sk), -127.0f), 127.0f));
        dtv[d] = static_cast<int8_t>(fminf(fmaxf(rintf(fv * inv_sv), -127.0f), 127.0f));
    }
}

template <int D_CONST>
__device__ __forceinline__ void quantize_vec_wht4_from_q8_warp(
    const int8_t* __restrict__ src_c, const half* __restrict__ src_s,
    const float* __restrict__ signs,
    uint8_t* __restrict__ dst_packed, float* __restrict__ out_scale, int lane
) {
    constexpr int C = D_CONST / 64;
    float v[2 * C];
#pragma unroll
    for (int c = 0; c < C; ++c) {
        int d0 = c * 64 + 2 * lane;
        float2 p = load_q8_pair_f32(src_c, src_s, d0);
        float2 s = load_pair_f32<float>(signs + d0);
        v[2 * c]     = p.x * s.x;
        v[2 * c + 1] = p.y * s.y;
    }
    warp_wht_inplace<D_CONST>(v, lane);
    float lm = 0.0f;
#pragma unroll
    for (int i = 0; i < 2 * C; ++i) {
        float a = fabsf(v[i]);
        if (isnan(a) || a > lm) lm = a;
    }
    float scale = fmaxf(warp_max_all_f32(lm) / 7.0f, 1e-30f);
    if (lane == 0) *out_scale = scale;
#pragma unroll
    for (int c = 0; c < C; ++c) {
        int q0 = static_cast<int>(fminf(fmaxf(rintf(v[2 * c] / scale), -7.0f), 7.0f));
        int q1 = static_cast<int>(fminf(fmaxf(rintf(v[2 * c + 1] / scale), -7.0f), 7.0f));
        dst_packed[c * 32 + lane] = static_cast<uint8_t>(((q0 + 8) & 0xF) | (((q1 + 8) & 0xF) << 4));
    }
}

__device__ __forceinline__ void dequantize_token_int8_to_q8_warp(
    const int8_t* __restrict__ sk_src, const int8_t* __restrict__ sv_src,
    float ks, float vs,
    int8_t* __restrict__ dk_c, half* __restrict__ dk_s,
    int8_t* __restrict__ dv_c, half* __restrict__ dv_s,
    int32_t D, int lane
) {
    const int32_t n_groups = D >> 5;
    for (int32_t g = 0; g < n_groups; ++g) {
        const int32_t d = (g << 5) + lane;
        const float fk = static_cast<float>(sk_src[d]) * ks;
        const float fv = static_cast<float>(sv_src[d]) * vs;
        const float dk = warp_max_all_f32(fabsf(fk)) / 127.0f;
        const float dv = warp_max_all_f32(fabsf(fv)) / 127.0f;
        const float idk = (dk > 0.0f) ? (1.0f / dk) : 0.0f;
        const float idv = (dv > 0.0f) ? (1.0f / dv) : 0.0f;
        dk_c[d] = static_cast<int8_t>(fminf(fmaxf(rintf(fk * idk), -127.0f), 127.0f));
        dv_c[d] = static_cast<int8_t>(fminf(fmaxf(rintf(fv * idv), -127.0f), 127.0f));
        if (lane == 0) {
            dk_s[g] = __float2half(dk);
            dv_s[g] = __float2half(dv);
        }
    }
}

template <int D_CONST>
__device__ __forceinline__ void dequantize_vec_wht4_to_q8_warp(
    const uint8_t* __restrict__ src_packed, float scale, const float* __restrict__ signs,
    int8_t* __restrict__ dst_c, half* __restrict__ dst_s, int lane
) {
    constexpr int C = D_CONST / 64;
    float v[2 * C];
#pragma unroll
    for (int c = 0; c < C; ++c) {
        uint8_t b = src_packed[c * 32 + lane];
        v[2 * c]     = static_cast<float>(static_cast<int>(b & 0xFu) - 8) * scale;
        v[2 * c + 1] = static_cast<float>(static_cast<int>((b >> 4) & 0xFu) - 8) * scale;
    }
    warp_wht_inplace<D_CONST>(v, lane);
#pragma unroll
    for (int c = 0; c < C; ++c) {
        const int32_t d0 = c * 64 + 2 * lane;
        const float2 s = load_pair_f32<float>(signs + d0);
        const float x0 = v[2 * c] * s.x;
        const float x1 = v[2 * c + 1] * s.y;
        float m = fmaxf(fabsf(x0), fabsf(x1));
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            float o = b_shfl_xor_32(m, off);
            if (isnan(o) || o > m) m = o;
        }
        const float d  = m / 127.0f;
        const float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
        dst_c[d0]     = static_cast<int8_t>(fminf(fmaxf(rintf(x0 * id), -127.0f), 127.0f));
        dst_c[d0 + 1] = static_cast<int8_t>(fminf(fmaxf(rintf(x1 * id), -127.0f), 127.0f));
        if ((lane & 15) == 0) {
            dst_s[2 * c + (lane >> 4)] = __float2half(d);
        }
    }
}

template <int D_CONST>
__device__ __forceinline__ void seal_sphere_block_from_q8_warp(
    const int8_t* __restrict__ k_blk_c, const half* __restrict__ k_blk_s,
    int64_t tok_stride, int64_t sc_tok_stride,
    const float* __restrict__ signs, int32_t B, int32_t rope_dim,
    uint8_t* __restrict__ dst_packed, float* __restrict__ dst_scale, half* __restrict__ dst_radii,
    int lane
) {
    constexpr int C = D_CONST / 64;
    float mu[2 * C];
#pragma unroll
    for (int i = 0; i < 2 * C; ++i) mu[i] = 0.0f;

    for (int32_t t = 0; t < B; ++t) {
        const int8_t* row_c = k_blk_c + static_cast<int64_t>(t) * tok_stride;
        const half*   row_s = k_blk_s + static_cast<int64_t>(t) * sc_tok_stride;
#pragma unroll
        for (int c = 0; c < C; ++c) {
            int d0 = c * 64 + 2 * lane;
            float2 p = load_q8_pair_f32(row_c, row_s, d0);
            mu[2 * c]     += p.x;
            mu[2 * c + 1] += p.y;
        }
    }
    const float inv_B = 1.0f / static_cast<float>(B);
#pragma unroll
    for (int i = 0; i < 2 * C; ++i) mu[i] *= inv_B;

    float max_sq_rope = 0.0f, max_sq_nope = 0.0f;
    if (B > 1) {
        for (int32_t t = 0; t < B; ++t) {
            const int8_t* row_c = k_blk_c + static_cast<int64_t>(t) * tok_stride;
            const half*   row_s = k_blk_s + static_cast<int64_t>(t) * sc_tok_stride;
            float sr = 0.0f, sn = 0.0f;
#pragma unroll
            for (int c = 0; c < C; ++c) {
                int d0 = c * 64 + 2 * lane;
                float2 p = load_q8_pair_f32(row_c, row_s, d0);
                float df0 = p.x - mu[2 * c];
                float df1 = p.y - mu[2 * c + 1];
                if (d0 < rope_dim) sr = fmaf(df0, df0, sr);
                else sn = fmaf(df0, df0, sn);
                if (d0 + 1 < rope_dim) sr = fmaf(df1, df1, sr);
                else sn = fmaf(df1, df1, sn);
            }
            sr = warp_sum_f32(sr);
            sn = warp_sum_f32(sn);
            if (lane == 0) {
                if (isnan(sr) || sr > max_sq_rope) max_sq_rope = sr;
                if (isnan(sn) || sn > max_sq_nope) max_sq_nope = sn;
            }
        }
    }
    if (lane == 0) {
        dst_radii[0] = __float2half(fminf(fmaxf(sqrtf(max_sq_rope), 0.0f), 65504.0f));
        dst_radii[1] = __float2half(fminf(fmaxf(sqrtf(max_sq_nope), 0.0f), 65504.0f));
    }

#pragma unroll
    for (int c = 0; c < C; ++c) {
        int d0 = c * 64 + 2 * lane;
        float2 s = load_pair_f32<float>(signs + d0);
        mu[2 * c]     *= s.x;
        mu[2 * c + 1] *= s.y;
    }
    warp_wht_inplace<D_CONST>(mu, lane);
    float lm = 0.0f;
#pragma unroll
    for (int i = 0; i < 2 * C; ++i) {
        float a = fabsf(mu[i]);
        if (isnan(a) || a > lm) lm = a;
    }
    float scale = fmaxf(warp_max_all_f32(lm) / 7.0f, 1e-30f);
    if (lane == 0) *dst_scale = scale;
#pragma unroll
    for (int c = 0; c < C; ++c) {
        int q0 = static_cast<int>(fminf(fmaxf(rintf(mu[2 * c] / scale), -7.0f), 7.0f));
        int q1 = static_cast<int>(fminf(fmaxf(rintf(mu[2 * c + 1] / scale), -7.0f), 7.0f));
        dst_packed[c * 32 + lane] = static_cast<uint8_t>(((q0 + 8) & 0xF) | (((q1 + 8) & 0xF) << 4));
    }
}

template <typename IN_T>
__global__ void copy_to_q8_rows_kernel(
    const IN_T* __restrict__ k_in, const IN_T* __restrict__ v_in,
    int8_t* __restrict__ hot_k_q8, int8_t* __restrict__ hot_v_q8,
    half* __restrict__ hot_k_scale, half* __restrict__ hot_v_scale,
    int64_t in_row0, int64_t dst_row0, int32_t count, int32_t row_elems
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int64_t row_groups = static_cast<int64_t>(row_elems >> 5);
    const int64_t total_groups = static_cast<int64_t>(count) * row_groups;
    const int64_t g = static_cast<int64_t>(blockIdx.x) * 8 + warp_id;
    if (g >= total_groups) return;

    const int64_t src_g = in_row0 * row_groups + g;
    const int64_t dst_g = dst_row0 * row_groups + g;
    const int64_t src_i = (src_g << 5) + lane;
    const int64_t dst_i = (dst_g << 5) + lane;

    const float fk = to_f32(k_in[src_i]);
    const float fv = to_f32(v_in[src_i]);
    const float dk = warp_max_all_f32(fabsf(fk)) / 127.0f;
    const float dv = warp_max_all_f32(fabsf(fv)) / 127.0f;
    const float idk = (dk > 0.0f) ? (1.0f / dk) : 0.0f;
    const float idv = (dv > 0.0f) ? (1.0f / dv) : 0.0f;
    hot_k_q8[dst_i] = static_cast<int8_t>(fminf(fmaxf(rintf(fk * idk), -127.0f), 127.0f));
    hot_v_q8[dst_i] = static_cast<int8_t>(fminf(fmaxf(rintf(fv * idv), -127.0f), 127.0f));
    if (lane == 0) {
        hot_k_scale[dst_g] = __float2half(dk);
        hot_v_scale[dst_g] = __float2half(dv);
    }
}

__global__ void dequant_q8_to_f16_rows_kernel(
    const int8_t* __restrict__ hot_k_q8, const int8_t* __restrict__ hot_v_q8,
    const half* __restrict__ hot_k_scale, const half* __restrict__ hot_v_scale,
    half* __restrict__ dst_k, half* __restrict__ dst_v,
    int64_t src_row0, int64_t dst_row0, int32_t count, int32_t row_elems
) {
    const int64_t total = static_cast<int64_t>(count) * row_elems;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int64_t src_i = src_row0 * row_elems + idx;
    const int64_t dst_i = dst_row0 * row_elems + idx;
    const int64_t src_g = src_i >> 5;
    dst_k[dst_i] = __float2half(static_cast<float>(hot_k_q8[src_i]) * __half2float(hot_k_scale[src_g]));
    dst_v[dst_i] = __float2half(static_cast<float>(hot_v_q8[src_i]) * __half2float(hot_v_scale[src_g]));
}

__global__ void zero_q8_rows_kernel(
    int8_t* hot_k_q8, int8_t* hot_v_q8, half* hot_k_scale, half* hot_v_scale,
    int64_t dst_row0, int32_t count, int32_t row_elems
) {
    const int64_t total = static_cast<int64_t>(count) * row_elems;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int64_t dst_i = dst_row0 * row_elems + idx;
    hot_k_q8[dst_i] = 0;
    hot_v_q8[dst_i] = 0;
    if ((idx & 31) == 0) {
        const int64_t dst_g = dst_i >> 5;
        hot_k_scale[dst_g] = __float2half(0.0f);
        hot_v_scale[dst_g] = __float2half(0.0f);
    }
}

__global__ void recompute_tail_extrema_q8_kernel(
    const int8_t* __restrict__ hot_k_q8, const half* __restrict__ hot_k_scale,
    float* __restrict__ tail_k_min, float* __restrict__ tail_k_max,
    int32_t H_kv, int32_t B, int32_t D, int32_t slot, int32_t valid_toks
) {
    const int64_t total = static_cast<int64_t>(H_kv) * D;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    if (valid_toks <= 0) {
        tail_k_min[idx] = 0.0f;
        tail_k_max[idx] = 0.0f;
        return;
    }
    const int32_t h = static_cast<int32_t>(idx / D);
    const int32_t d = static_cast<int32_t>(idx - static_cast<int64_t>(h) * D);
    const int32_t nb_head = D >> 5;
    const int64_t tok_stride = static_cast<int64_t>(H_kv) * D;
    const int64_t sc_tok_stride = static_cast<int64_t>(H_kv) * nb_head;
    const int64_t base = static_cast<int64_t>(slot) * B * tok_stride + static_cast<int64_t>(h) * D + d;
    const int64_t sc_base = static_cast<int64_t>(slot) * B * sc_tok_stride + static_cast<int64_t>(h) * nb_head + (d >> 5);
    float mn = static_cast<float>(hot_k_q8[base]) * __half2float(hot_k_scale[sc_base]);
    float mx = mn;
    for (int32_t t = 1; t < valid_toks; ++t) {
        float f = static_cast<float>(hot_k_q8[base + static_cast<int64_t>(t) * tok_stride]) *
                  __half2float(hot_k_scale[sc_base + static_cast<int64_t>(t) * sc_tok_stride]);
        mn = fminf(mn, f);
        mx = fmaxf(mx, f);
    }
    tail_k_min[idx] = mn;
    tail_k_max[idx] = mx;
}

__global__ void append_decode_token_q8_kernel(
    int8_t* __restrict__ hot_k_q8, int8_t* __restrict__ hot_v_q8,
    half* __restrict__ hot_k_scale, half* __restrict__ hot_v_scale,
    float* __restrict__ tail_k_min, float* __restrict__ tail_k_max,
    int32_t* __restrict__ gpu_to_cpu, int32_t* __restrict__ cpu_to_gpu,
    int64_t* __restrict__ last_selected_step,
    const float* __restrict__ k_new, const float* __restrict__ v_new,
    const long long* __restrict__ d_pos_ptr,
    int32_t* __restrict__ d_seq_len, const int64_t* __restrict__ d_step_ptr,
    long long* __restrict__ d_eff_pos,
    int32_t static_pos, int64_t static_step,
    int32_t H_kv, int32_t W, int32_t M, int32_t B, int32_t D, int32_t max_seq_len
) {
    int32_t pos = static_pos;
    if (d_pos_ptr != nullptr) pos = static_cast<int32_t>(*d_pos_ptr);
    else if (static_pos < 0 && d_seq_len != nullptr) pos = *d_seq_len;
    if (pos < 0 || pos >= max_seq_len) return;
    int64_t step = (d_step_ptr != nullptr) ? (*d_step_ptr) : static_step;

    const int32_t blk = pos / B;
    const int32_t off = pos - blk * B;
    const int32_t dst_slot = (blk < W) ? blk : (W - 1);
    const int32_t dst_row  = dst_slot * B + off;
    const int64_t total    = static_cast<int64_t>(H_kv) * D;
    const int32_t n_groups = static_cast<int32_t>(total >> 5);
    const int64_t row_off  = static_cast<int64_t>(dst_row) * total;
    const int64_t sc_off   = static_cast<int64_t>(dst_row) * n_groups;

    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int n_warps = blockDim.x >> 5;

    for (int32_t g = warp_id; g < n_groups; g += n_warps) {
        const int64_t idx = (static_cast<int64_t>(g) << 5) + lane;
        const float fk = k_new[idx];
        const float fv = v_new[idx];
        const float dk = warp_max_all_f32(fabsf(fk)) / 127.0f;
        const float dv = warp_max_all_f32(fabsf(fv)) / 127.0f;
        const half  sk = __float2half(dk);
        const half  sv = __float2half(dv);
        const float idk = (dk > 0.0f) ? (1.0f / dk) : 0.0f;
        const float idv = (dv > 0.0f) ? (1.0f / dv) : 0.0f;
        const int8_t ck = static_cast<int8_t>(fminf(fmaxf(rintf(fk * idk), -127.0f), 127.0f));
        const int8_t cv = static_cast<int8_t>(fminf(fmaxf(rintf(fv * idv), -127.0f), 127.0f));
        hot_k_q8[row_off + idx] = ck;
        hot_v_q8[row_off + idx] = cv;
        if (lane == 0) {
            hot_k_scale[sc_off + g] = sk;
            hot_v_scale[sc_off + g] = sv;
        }
        if (tail_k_min != nullptr) {
            const float f = static_cast<float>(ck) * __half2float(sk);
            if (off == 0) {
                tail_k_min[idx] = f;
                tail_k_max[idx] = f;
            } else {
                tail_k_min[idx] = fminf(tail_k_min[idx], f);
                tail_k_max[idx] = fmaxf(tail_k_max[idx], f);
            }
        }
    }
    if (off == 0) {
        for (int32_t h = threadIdx.x; h < H_kv; h += blockDim.x) {
            rebind_slot(gpu_to_cpu + static_cast<int64_t>(h) * W,
                        cpu_to_gpu + static_cast<int64_t>(h) * M, W, M, dst_slot, blk);
            last_selected_step[static_cast<int64_t>(h) * W + dst_slot] = step;
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        if (d_seq_len) *d_seq_len = pos + 1;
        if (d_eff_pos) *d_eff_pos = static_cast<long long>(dst_row);
    }
}

__global__ void uva_gather_int8_q8_kernel(
    const int8_t* __restrict__ cpu_k, const int8_t* __restrict__ cpu_v,
    const float* __restrict__ cpu_sk, const float* __restrict__ cpu_sv,
    int8_t* __restrict__ hot_k_q8, int8_t* __restrict__ hot_v_q8,
    half* __restrict__ hot_k_scale, half* __restrict__ hot_v_scale,
    const int32_t* __restrict__ src_blks, const int32_t* __restrict__ dst_slots,
    const uint8_t* __restrict__ valid,
    int32_t H_kv, int32_t C, int32_t M, int32_t W, int32_t B, int32_t D,
    const int32_t* __restrict__ block_table, int32_t P
) {
    const int32_t task = static_cast<int32_t>(blockIdx.x);
    if (task >= H_kv * C || !valid[task]) return;
    const int32_t h = task / C;
    const int32_t sb = src_blks[task], ds = dst_slots[task];
    if (h >= H_kv || sb < 0 || sb >= M || ds < 0 || ds >= W) return;

    const int64_t blk_elems = static_cast<int64_t>(B) * D;
    const int64_t src_idx = bkv_cold_idx(block_table, P, h, sb, H_kv, M);
    if (src_idx < 0) return;
    const int8_t* sk_src = cpu_k + src_idx * blk_elems;
    const int8_t* sv_src = cpu_v + src_idx * blk_elems;
    const float*  ks_ptr = cpu_sk + src_idx * B;
    const float*  vs_ptr = cpu_sv + src_idx * B;

    const int32_t nb_head = D >> 5;
    const int64_t tok_stride = static_cast<int64_t>(H_kv) * D;
    const int64_t sc_tok_stride = static_cast<int64_t>(H_kv) * nb_head;
    const int64_t dst_base = static_cast<int64_t>(ds) * B * tok_stride + static_cast<int64_t>(h) * D;
    const int64_t sc_dst_base = static_cast<int64_t>(ds) * B * sc_tok_stride + static_cast<int64_t>(h) * nb_head;
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    for (int32_t tok = warp_id; tok < B; tok += 8) {
        dequantize_token_int8_to_q8_warp(
            sk_src + static_cast<int64_t>(tok) * D, sv_src + static_cast<int64_t>(tok) * D,
            ks_ptr[tok], vs_ptr[tok],
            hot_k_q8 + dst_base + static_cast<int64_t>(tok) * tok_stride,
            hot_k_scale + sc_dst_base + static_cast<int64_t>(tok) * sc_tok_stride,
            hot_v_q8 + dst_base + static_cast<int64_t>(tok) * tok_stride,
            hot_v_scale + sc_dst_base + static_cast<int64_t>(tok) * sc_tok_stride, D, lane);
    }
}

template <int D_CONST>
__global__ void uva_gather_wht4_q8_kernel(
    const int8_t* __restrict__ cpu_k, const int8_t* __restrict__ cpu_v,
    const float* __restrict__ cpu_sk, const float* __restrict__ cpu_sv,
    const float* __restrict__ signs,
    int8_t* __restrict__ hot_k_q8, int8_t* __restrict__ hot_v_q8,
    half* __restrict__ hot_k_scale, half* __restrict__ hot_v_scale,
    const int32_t* __restrict__ src_blks, const int32_t* __restrict__ dst_slots,
    const uint8_t* __restrict__ valid,
    int32_t H_kv, int32_t C, int32_t M, int32_t W, int32_t B,
    const int32_t* __restrict__ block_table, int32_t P
) {
    const int32_t task = static_cast<int32_t>(blockIdx.x);
    if (task >= H_kv * C || !valid[task]) return;
    const int32_t h = task / C;
    const int32_t sb = src_blks[task], ds = dst_slots[task];
    if (h >= H_kv || sb < 0 || sb >= M || ds < 0 || ds >= W) return;

    constexpr int32_t D_HALF  = D_CONST / 2;
    constexpr int32_t NB_HEAD = D_CONST / 32;
    const int64_t blk_bytes = static_cast<int64_t>(B) * D_HALF;
    const int64_t src_idx = bkv_cold_idx(block_table, P, h, sb, H_kv, M);
    if (src_idx < 0) return;
    const uint8_t* sk_src = reinterpret_cast<const uint8_t*>(cpu_k) + src_idx * blk_bytes;
    const uint8_t* sv_src = reinterpret_cast<const uint8_t*>(cpu_v) + src_idx * blk_bytes;
    const float*   ks_ptr = cpu_sk + src_idx * B;
    const float*   vs_ptr = cpu_sv + src_idx * B;

    const int64_t tok_stride = static_cast<int64_t>(H_kv) * D_CONST;
    const int64_t sc_tok_stride = static_cast<int64_t>(H_kv) * NB_HEAD;
    const int64_t dst_base = static_cast<int64_t>(ds) * B * tok_stride + static_cast<int64_t>(h) * D_CONST;
    const int64_t sc_dst_base = static_cast<int64_t>(ds) * B * sc_tok_stride + static_cast<int64_t>(h) * NB_HEAD;
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    for (int32_t tok = warp_id; tok < B; tok += 8) {
        dequantize_vec_wht4_to_q8_warp<D_CONST>(
            sk_src + static_cast<int64_t>(tok) * D_HALF, ks_ptr[tok], signs,
            hot_k_q8 + dst_base + static_cast<int64_t>(tok) * tok_stride,
            hot_k_scale + sc_dst_base + static_cast<int64_t>(tok) * sc_tok_stride, lane);
        dequantize_vec_wht4_to_q8_warp<D_CONST>(
            sv_src + static_cast<int64_t>(tok) * D_HALF, vs_ptr[tok], signs,
            hot_v_q8 + dst_base + static_cast<int64_t>(tok) * tok_stride,
            hot_v_scale + sc_dst_base + static_cast<int64_t>(tok) * sc_tok_stride, lane);
    }
}

__global__ void staged_gather_int8_q8_kernel(
    const int8_t* __restrict__ st_k, const int8_t* __restrict__ st_v,
    const float* __restrict__ st_sk, const float* __restrict__ st_sv,
    const int32_t* __restrict__ th, const int32_t* __restrict__ ts,
    int8_t* __restrict__ hot_k_q8, int8_t* __restrict__ hot_v_q8,
    half* __restrict__ hot_k_scale, half* __restrict__ hot_v_scale,
    int32_t n_valid, int32_t H_kv, int32_t W, int32_t B, int32_t D
) {
    const int32_t task = static_cast<int32_t>(blockIdx.x);
    if (task >= n_valid) return;
    const int32_t h = th[task], ds = ts[task];
    if (h < 0 || h >= H_kv || ds < 0 || ds >= W) return;

    const int64_t blk_elems = static_cast<int64_t>(B) * D;
    const int8_t* sk_src = st_k + static_cast<int64_t>(task) * blk_elems;
    const int8_t* sv_src = st_v + static_cast<int64_t>(task) * blk_elems;
    const float*  ks_ptr = st_sk + static_cast<int64_t>(task) * B;
    const float*  vs_ptr = st_sv + static_cast<int64_t>(task) * B;

    const int32_t nb_head = D >> 5;
    const int64_t tok_stride = static_cast<int64_t>(H_kv) * D;
    const int64_t sc_tok_stride = static_cast<int64_t>(H_kv) * nb_head;
    const int64_t dst_base = static_cast<int64_t>(ds) * B * tok_stride + static_cast<int64_t>(h) * D;
    const int64_t sc_dst_base = static_cast<int64_t>(ds) * B * sc_tok_stride + static_cast<int64_t>(h) * nb_head;
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    for (int32_t tok = warp_id; tok < B; tok += 8) {
        dequantize_token_int8_to_q8_warp(
            sk_src + static_cast<int64_t>(tok) * D, sv_src + static_cast<int64_t>(tok) * D,
            ks_ptr[tok], vs_ptr[tok],
            hot_k_q8 + dst_base + static_cast<int64_t>(tok) * tok_stride,
            hot_k_scale + sc_dst_base + static_cast<int64_t>(tok) * sc_tok_stride,
            hot_v_q8 + dst_base + static_cast<int64_t>(tok) * tok_stride,
            hot_v_scale + sc_dst_base + static_cast<int64_t>(tok) * sc_tok_stride, D, lane);
    }
}

template <int D_CONST>
__global__ void staged_gather_wht4_q8_kernel(
    const int8_t* __restrict__ st_k, const int8_t* __restrict__ st_v,
    const float* __restrict__ st_sk, const float* __restrict__ st_sv,
    const float* __restrict__ signs,
    const int32_t* __restrict__ th, const int32_t* __restrict__ ts,
    int8_t* __restrict__ hot_k_q8, int8_t* __restrict__ hot_v_q8,
    half* __restrict__ hot_k_scale, half* __restrict__ hot_v_scale,
    int32_t n_valid, int32_t H_kv, int32_t W, int32_t B
) {
    const int32_t task = static_cast<int32_t>(blockIdx.x);
    if (task >= n_valid) return;
    const int32_t h = th[task], ds = ts[task];
    if (h < 0 || h >= H_kv || ds < 0 || ds >= W) return;

    constexpr int32_t D_HALF  = D_CONST / 2;
    constexpr int32_t NB_HEAD = D_CONST / 32;
    const int64_t blk_bytes = static_cast<int64_t>(B) * D_HALF;
    const uint8_t* sk_src = reinterpret_cast<const uint8_t*>(st_k) + static_cast<int64_t>(task) * blk_bytes;
    const uint8_t* sv_src = reinterpret_cast<const uint8_t*>(st_v) + static_cast<int64_t>(task) * blk_bytes;
    const float*   ks_ptr = st_sk + static_cast<int64_t>(task) * B;
    const float*   vs_ptr = st_sv + static_cast<int64_t>(task) * B;

    const int64_t tok_stride = static_cast<int64_t>(H_kv) * D_CONST;
    const int64_t sc_tok_stride = static_cast<int64_t>(H_kv) * NB_HEAD;
    const int64_t dst_base = static_cast<int64_t>(ds) * B * tok_stride + static_cast<int64_t>(h) * D_CONST;
    const int64_t sc_dst_base = static_cast<int64_t>(ds) * B * sc_tok_stride + static_cast<int64_t>(h) * NB_HEAD;
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    for (int32_t tok = warp_id; tok < B; tok += 8) {
        dequantize_vec_wht4_to_q8_warp<D_CONST>(
            sk_src + static_cast<int64_t>(tok) * D_HALF, ks_ptr[tok], signs,
            hot_k_q8 + dst_base + static_cast<int64_t>(tok) * tok_stride,
            hot_k_scale + sc_dst_base + static_cast<int64_t>(tok) * sc_tok_stride, lane);
        dequantize_vec_wht4_to_q8_warp<D_CONST>(
            sv_src + static_cast<int64_t>(tok) * D_HALF, vs_ptr[tok], signs,
            hot_v_q8 + dst_base + static_cast<int64_t>(tok) * tok_stride,
            hot_v_scale + sc_dst_base + static_cast<int64_t>(tok) * sc_tok_stride, lane);
    }
}

template <int D_CONST, bool SPHERE, bool WHT4>
__global__ void flush_rotate_seal_q8_kernel(
    int8_t* __restrict__ hot_k_q8, int8_t* __restrict__ hot_v_q8,
    half* __restrict__ hot_k_scale, half* __restrict__ hot_v_scale,
    int8_t* __restrict__ cpu_k, int8_t* __restrict__ cpu_v,
    float* __restrict__ cpu_sk, float* __restrict__ cpu_sv,
    int32_t* __restrict__ gpu_to_cpu, int32_t* __restrict__ cpu_to_gpu,
    int64_t* __restrict__ last_selected_step,
    const float* __restrict__ tail_k_min, const float* __restrict__ tail_k_max,
    int8_t* __restrict__ idx_k_min, int8_t* __restrict__ idx_k_max,
    float* __restrict__ idx_smin, float* __restrict__ idx_smax,
    const float* __restrict__ wht_signs,
    uint8_t* __restrict__ sphere_packed, float* __restrict__ sphere_scale, half* __restrict__ sphere_radii,
    int32_t H_kv, int32_t W, int32_t M, int32_t B, int32_t D_runtime, int32_t rope_dim,
    int32_t max_seq_len, int32_t local_blocks, int32_t lstart,
    int32_t cpu_M, int32_t cpu_dst_blk,
    int32_t static_pos, int64_t step,
    const long long* __restrict__ d_pos_ptr,
    const int32_t* __restrict__ d_seq_len_ptr,
    const int64_t* __restrict__ d_step_ptr
) {
    const int32_t h = static_cast<int32_t>(blockIdx.x);
    if (h >= H_kv) return;

    int32_t pos = static_pos;
    if (d_pos_ptr != nullptr) pos = static_cast<int32_t>(*d_pos_ptr);
    else if (d_seq_len_ptr != nullptr) pos = *d_seq_len_ptr;
    if (pos <= 0 || pos >= max_seq_len) return;
    const int32_t new_blk = pos / B;
    if (pos != new_blk * B) return;
    if (d_step_ptr != nullptr) step = *d_step_ptr;

    const int32_t prev_blk  = new_blk - 1;
    const int32_t prev_slot = (new_blk < W) ? prev_blk : (W - 1);
    const int32_t new_slot  = (new_blk < W) ? new_blk  : (W - 1);
    const int32_t ring_slot = (new_blk < W) ? -1 : canonical_ring_slot(prev_blk, lstart, local_blocks);
    const int32_t host_blk  = (cpu_dst_blk >= 0) ? cpu_dst_blk : prev_blk;

    const int tid     = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int32_t D   = (D_CONST > 0) ? D_CONST : D_runtime;
    const int32_t nb_head     = D >> 5;
    const int64_t tok_stride  = static_cast<int64_t>(H_kv) * D;
    const int64_t slot_stride = static_cast<int64_t>(B) * tok_stride;
    const int64_t head_off    = static_cast<int64_t>(h) * D;
    const int64_t blk_elems   = static_cast<int64_t>(B) * D;
    const int64_t sc_tok_stride  = static_cast<int64_t>(H_kv) * nb_head;
    const int64_t sc_slot_stride = static_cast<int64_t>(B) * sc_tok_stride;
    const int64_t sc_head_off    = static_cast<int64_t>(h) * nb_head;
    const int64_t blk_scales     = static_cast<int64_t>(B) * nb_head;

    if (prev_slot >= 0 && prev_slot < W && prev_blk >= 0 && prev_blk < M && host_blk >= 0 && host_blk < cpu_M) {
        const int64_t dst_blk_idx = static_cast<int64_t>(h) * cpu_M + host_blk;
        const int64_t src_base    = static_cast<int64_t>(prev_slot) * slot_stride + head_off;
        const int64_t sc_src_base = static_cast<int64_t>(prev_slot) * sc_slot_stride + sc_head_off;
        float* sk_ptr = cpu_sk + dst_blk_idx * B;
        float* sv_ptr = cpu_sv + dst_blk_idx * B;
        if constexpr (WHT4) {
            constexpr int32_t DH = D_CONST / 2;
            uint8_t* dk = reinterpret_cast<uint8_t*>(cpu_k) + dst_blk_idx * (static_cast<int64_t>(B) * DH);
            uint8_t* dv = reinterpret_cast<uint8_t*>(cpu_v) + dst_blk_idx * (static_cast<int64_t>(B) * DH);
            for (int32_t t = warp_id; t < B; t += 8) {
                quantize_vec_wht4_from_q8_warp<D_CONST>(
                    hot_k_q8 + src_base + static_cast<int64_t>(t) * tok_stride,
                    hot_k_scale + sc_src_base + static_cast<int64_t>(t) * sc_tok_stride,
                    wht_signs, dk + static_cast<int64_t>(t) * DH, sk_ptr + t, lane);
                quantize_vec_wht4_from_q8_warp<D_CONST>(
                    hot_v_q8 + src_base + static_cast<int64_t>(t) * tok_stride,
                    hot_v_scale + sc_src_base + static_cast<int64_t>(t) * sc_tok_stride,
                    wht_signs, dv + static_cast<int64_t>(t) * DH, sv_ptr + t, lane);
            }
        } else {
            int8_t* dk = cpu_k + dst_blk_idx * blk_elems;
            int8_t* dv = cpu_v + dst_blk_idx * blk_elems;
            for (int32_t t = warp_id; t < B; t += 8) {
                quantize_token_int8_from_q8_warp(
                    hot_k_q8 + src_base + static_cast<int64_t>(t) * tok_stride,
                    hot_k_scale + sc_src_base + static_cast<int64_t>(t) * sc_tok_stride,
                    hot_v_q8 + src_base + static_cast<int64_t>(t) * tok_stride,
                    hot_v_scale + sc_src_base + static_cast<int64_t>(t) * sc_tok_stride,
                    dk + static_cast<int64_t>(t) * D, dv + static_cast<int64_t>(t) * D,
                    sk_ptr + t, sv_ptr + t, D, lane);
            }
        }
    }

    if (ring_slot >= 0 && ring_slot < W && ring_slot != prev_slot) {
        const int64_t src_base    = static_cast<int64_t>(prev_slot) * slot_stride + head_off;
        const int64_t dst_base    = static_cast<int64_t>(ring_slot) * slot_stride + head_off;
        const int64_t sc_src_base = static_cast<int64_t>(prev_slot) * sc_slot_stride + sc_head_off;
        const int64_t sc_dst_base = static_cast<int64_t>(ring_slot) * sc_slot_stride + sc_head_off;
        for (int64_t idx = tid; idx < blk_elems; idx += 256) {
            int64_t t = idx / D, d = idx - t * D;
            int64_t off = t * tok_stride + d;
            hot_k_q8[dst_base + off] = hot_k_q8[src_base + off];
            hot_v_q8[dst_base + off] = hot_v_q8[src_base + off];
        }
        for (int64_t idx = tid; idx < blk_scales; idx += 256) {
            int64_t t = idx / nb_head, g = idx - t * nb_head;
            int64_t off = t * sc_tok_stride + g;
            hot_k_scale[sc_dst_base + off] = hot_k_scale[sc_src_base + off];
            hot_v_scale[sc_dst_base + off] = hot_v_scale[sc_src_base + off];
        }
    }

    if constexpr (SPHERE) {
        if (sphere_packed != nullptr && warp_id == 0 && prev_slot >= 0 && prev_blk >= 0 && prev_blk < M) {
            const int64_t src_base    = static_cast<int64_t>(prev_slot) * slot_stride + head_off;
            const int64_t sc_src_base = static_cast<int64_t>(prev_slot) * sc_slot_stride + sc_head_off;
            const int64_t bidx = static_cast<int64_t>(h) * M + prev_blk;
            seal_sphere_block_from_q8_warp<D_CONST>(
                hot_k_q8 + src_base, hot_k_scale + sc_src_base, tok_stride, sc_tok_stride,
                wht_signs, B, rope_dim,
                sphere_packed + bidx * (D_CONST / 2), sphere_scale + bidx, sphere_radii + bidx * 2, lane);
        }
    } else {
        if (prev_blk >= 0 && prev_blk < M && tail_k_min != nullptr && idx_k_min != nullptr) {
            const int64_t bidx = static_cast<int64_t>(h) * M + prev_blk;
            seal_quest_int8_head(
                tail_k_min + static_cast<int64_t>(h) * D, tail_k_max + static_cast<int64_t>(h) * D,
                idx_k_min + bidx * D, idx_k_max + bidx * D,
                idx_smin + bidx, idx_smax + bidx, D, warp_id, lane);
        }
    }

    __syncthreads();

    if (new_slot >= 0 && new_slot < W) {
        const int64_t dst_base    = static_cast<int64_t>(new_slot) * slot_stride + head_off;
        const int64_t sc_dst_base = static_cast<int64_t>(new_slot) * sc_slot_stride + sc_head_off;
        for (int64_t idx = tid; idx < blk_elems; idx += 256) {
            int64_t t = idx / D, d = idx - t * D;
            int64_t off = t * tok_stride + d;
            hot_k_q8[dst_base + off] = 0;
            hot_v_q8[dst_base + off] = 0;
        }
        const half zh = __float2half(0.0f);
        for (int64_t idx = tid; idx < blk_scales; idx += 256) {
            int64_t t = idx / nb_head, g = idx - t * nb_head;
            int64_t off = t * sc_tok_stride + g;
            hot_k_scale[sc_dst_base + off] = zh;
            hot_v_scale[sc_dst_base + off] = zh;
        }
    }

    if (tid == 0) {
        int32_t* g2c = gpu_to_cpu + static_cast<int64_t>(h) * W;
        int32_t* c2g = cpu_to_gpu + static_cast<int64_t>(h) * M;
        int64_t* lrs = last_selected_step + static_cast<int64_t>(h) * W;
        if (ring_slot >= 0 && ring_slot < W && prev_blk >= 0 && prev_blk < M) {
            rebind_slot(g2c, c2g, W, M, ring_slot, prev_blk);
            lrs[ring_slot] = step;
        }
        if (new_slot >= 0 && new_slot < W && new_blk >= 0 && new_blk < M) {
            rebind_slot(g2c, c2g, W, M, new_slot, new_blk);
            lrs[new_slot] = step;
        }
    }
}

template <int D_CONST, bool SPHERE, bool WHT4>
__global__ void seal_hot_slot_block_q8_kernel(
    const int8_t* __restrict__ hot_k_q8, const int8_t* __restrict__ hot_v_q8,
    const half* __restrict__ hot_k_scale, const half* __restrict__ hot_v_scale,
    int8_t* __restrict__ cpu_k, int8_t* __restrict__ cpu_v,
    float* __restrict__ cpu_sk, float* __restrict__ cpu_sv,
    int8_t* __restrict__ idx_k_min, int8_t* __restrict__ idx_k_max,
    float* __restrict__ idx_smin, float* __restrict__ idx_smax,
    const float* __restrict__ wht_signs,
    uint8_t* __restrict__ sphere_packed, float* __restrict__ sphere_scale, half* __restrict__ sphere_radii,
    int32_t H_kv, int32_t M, int32_t cpu_M, int32_t B, int32_t D_runtime, int32_t rope_dim,
    int32_t src_slot, int32_t blk, int32_t host_blk
) {
    const int32_t h = static_cast<int32_t>(blockIdx.x);
    if (h >= H_kv) return;
    const int tid     = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int32_t D   = (D_CONST > 0) ? D_CONST : D_runtime;
    const int32_t nb_head = D >> 5;
    const int64_t tok_stride = static_cast<int64_t>(H_kv) * D;
    const int64_t sc_tok_stride = static_cast<int64_t>(H_kv) * nb_head;
    const int64_t src_base = static_cast<int64_t>(src_slot) * B * tok_stride + static_cast<int64_t>(h) * D;
    const int64_t sc_src_base = static_cast<int64_t>(src_slot) * B * sc_tok_stride + static_cast<int64_t>(h) * nb_head;
    const int64_t dst_blk_idx = static_cast<int64_t>(h) * cpu_M + host_blk;

    float* sk_ptr = cpu_sk + dst_blk_idx * B;
    float* sv_ptr = cpu_sv + dst_blk_idx * B;
    if constexpr (WHT4) {
        constexpr int32_t DH = D_CONST / 2;
        uint8_t* dk = reinterpret_cast<uint8_t*>(cpu_k) + dst_blk_idx * (static_cast<int64_t>(B) * DH);
        uint8_t* dv = reinterpret_cast<uint8_t*>(cpu_v) + dst_blk_idx * (static_cast<int64_t>(B) * DH);
        for (int32_t t = warp_id; t < B; t += 8) {
            quantize_vec_wht4_from_q8_warp<D_CONST>(
                hot_k_q8 + src_base + static_cast<int64_t>(t) * tok_stride,
                hot_k_scale + sc_src_base + static_cast<int64_t>(t) * sc_tok_stride,
                wht_signs, dk + static_cast<int64_t>(t) * DH, sk_ptr + t, lane);
            quantize_vec_wht4_from_q8_warp<D_CONST>(
                hot_v_q8 + src_base + static_cast<int64_t>(t) * tok_stride,
                hot_v_scale + sc_src_base + static_cast<int64_t>(t) * sc_tok_stride,
                wht_signs, dv + static_cast<int64_t>(t) * DH, sv_ptr + t, lane);
        }
    } else {
        int8_t* dk = cpu_k + dst_blk_idx * (static_cast<int64_t>(B) * D);
        int8_t* dv = cpu_v + dst_blk_idx * (static_cast<int64_t>(B) * D);
        for (int32_t t = warp_id; t < B; t += 8) {
            quantize_token_int8_from_q8_warp(
                hot_k_q8 + src_base + static_cast<int64_t>(t) * tok_stride,
                hot_k_scale + sc_src_base + static_cast<int64_t>(t) * sc_tok_stride,
                hot_v_q8 + src_base + static_cast<int64_t>(t) * tok_stride,
                hot_v_scale + sc_src_base + static_cast<int64_t>(t) * sc_tok_stride,
                dk + static_cast<int64_t>(t) * D, dv + static_cast<int64_t>(t) * D,
                sk_ptr + t, sv_ptr + t, D, lane);
        }
    }

    const int64_t idx_blk = static_cast<int64_t>(h) * M + blk;
    if constexpr (SPHERE) {
        if (sphere_packed != nullptr && warp_id == 0) {
            seal_sphere_block_from_q8_warp<D_CONST>(
                hot_k_q8 + src_base, hot_k_scale + sc_src_base, tok_stride, sc_tok_stride,
                wht_signs, B, rope_dim,
                sphere_packed + idx_blk * (D_CONST / 2), sphere_scale + idx_blk, sphere_radii + idx_blk * 2, lane);
        }
    } else if (idx_k_min != nullptr) {
        extern __shared__ float smem_mm[];
        float* s_min = smem_mm;
        float* s_max = smem_mm + D;
        for (int32_t d = tid; d < D; d += 256) {
            const int32_t g = d >> 5;
            float mn = static_cast<float>(hot_k_q8[src_base + d]) * __half2float(hot_k_scale[sc_src_base + g]);
            float mx = mn;
            for (int32_t t = 1; t < B; ++t) {
                float f = static_cast<float>(hot_k_q8[src_base + static_cast<int64_t>(t) * tok_stride + d]) *
                          __half2float(hot_k_scale[sc_src_base + static_cast<int64_t>(t) * sc_tok_stride + g]);
                mn = fminf(mn, f);
                mx = fmaxf(mx, f);
            }
            s_min[d] = mn;
            s_max[d] = mx;
        }
        __syncthreads();
        seal_quest_int8_head(s_min, s_max, idx_k_min + idx_blk * D, idx_k_max + idx_blk * D,
                             idx_smin + idx_blk, idx_smax + idx_blk, D, warp_id, lane);
    }
}

__global__ void materialize_range_int8_q8_kernel(
    const int8_t* __restrict__ cpu_k, const int8_t* __restrict__ cpu_v,
    const float* __restrict__ cpu_sk, const float* __restrict__ cpu_sv,
    const int8_t* __restrict__ hot_k_q8, const int8_t* __restrict__ hot_v_q8,
    const half* __restrict__ hot_k_scale, const half* __restrict__ hot_v_scale,
    half* __restrict__ dst_k, half* __restrict__ dst_v,
    int32_t H_kv, int32_t M, int32_t B, int32_t D,
    int32_t row0, int32_t count, int32_t flushed_rows, int32_t tail_slot,
    const int32_t* __restrict__ block_table, int32_t P
) {
    const int32_t r = static_cast<int32_t>(blockIdx.x);
    const int32_t h = static_cast<int32_t>(blockIdx.y);
    if (r >= count || h >= H_kv) return;
    const int32_t log_row = row0 + r;
    const int64_t dst_off = (static_cast<int64_t>(r) * H_kv + h) * D;

    if (log_row < flushed_rows) {
        const int32_t blk = log_row / B;
        const int32_t off = log_row - blk * B;
        const int64_t bidx = bkv_cold_idx(block_table, P, h, blk, H_kv, M);
        if (bidx < 0) return;
        const int64_t src_base = (bidx * B + off) * D;
        const float ks = cpu_sk[bidx * B + off];
        const float vs = cpu_sv[bidx * B + off];
        for (int32_t d = threadIdx.x; d < D; d += blockDim.x) {
            dst_k[dst_off + d] = __float2half(static_cast<float>(cpu_k[src_base + d]) * ks);
            dst_v[dst_off + d] = __float2half(static_cast<float>(cpu_v[src_base + d]) * vs);
        }
    } else {
        const int32_t off = log_row - flushed_rows;
        const int32_t nb_head = D >> 5;
        const int64_t hot_row = static_cast<int64_t>(tail_slot) * B + off;
        const int64_t src_off = (hot_row * H_kv + h) * D;
        const int64_t sc_off  = (hot_row * H_kv + h) * nb_head;
        for (int32_t d = threadIdx.x; d < D; d += blockDim.x) {
            dst_k[dst_off + d] = __float2half(static_cast<float>(hot_k_q8[src_off + d]) * __half2float(hot_k_scale[sc_off + (d >> 5)]));
            dst_v[dst_off + d] = __float2half(static_cast<float>(hot_v_q8[src_off + d]) * __half2float(hot_v_scale[sc_off + (d >> 5)]));
        }
    }
}

template <int D_CONST>
__global__ void materialize_range_wht4_q8_kernel(
    const int8_t* __restrict__ cpu_k, const int8_t* __restrict__ cpu_v,
    const float* __restrict__ cpu_sk, const float* __restrict__ cpu_sv,
    const float* __restrict__ signs,
    const int8_t* __restrict__ hot_k_q8, const int8_t* __restrict__ hot_v_q8,
    const half* __restrict__ hot_k_scale, const half* __restrict__ hot_v_scale,
    half* __restrict__ dst_k, half* __restrict__ dst_v,
    int32_t H_kv, int32_t M, int32_t B,
    int32_t row0, int32_t count, int32_t flushed_rows, int32_t tail_slot,
    const int32_t* __restrict__ block_table, int32_t P
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int32_t item = static_cast<int32_t>(blockIdx.x) * 8 + warp_id;
    const int32_t total_items = count * H_kv;
    if (item >= total_items) return;
    const int32_t r = item / H_kv;
    const int32_t h = item - r * H_kv;
    const int32_t log_row = row0 + r;
    const int64_t dst_off = static_cast<int64_t>(item) * D_CONST;

    if (log_row < flushed_rows) {
        constexpr int32_t DH = D_CONST / 2;
        const int32_t blk = log_row / B;
        const int32_t off = log_row - blk * B;
        const int64_t bidx = bkv_cold_idx(block_table, P, h, blk, H_kv, M);
        if (bidx < 0) return;
        const int64_t src_base = (bidx * B + off) * DH;
        const uint8_t* sk = reinterpret_cast<const uint8_t*>(cpu_k) + src_base;
        const uint8_t* sv = reinterpret_cast<const uint8_t*>(cpu_v) + src_base;
        dequantize_vec_wht4_to_f16_warp<D_CONST>(sk, cpu_sk[bidx * B + off], signs, dst_k + dst_off, lane);
        dequantize_vec_wht4_to_f16_warp<D_CONST>(sv, cpu_sv[bidx * B + off], signs, dst_v + dst_off, lane);
    } else {
        constexpr int32_t NB_HEAD = D_CONST / 32;
        const int32_t off = log_row - flushed_rows;
        const int64_t hot_row = static_cast<int64_t>(tail_slot) * B + off;
        const int64_t src_off = (hot_row * H_kv + h) * D_CONST;
        const int64_t sc_off  = (hot_row * H_kv + h) * NB_HEAD;
        for (int32_t d = lane; d < D_CONST; d += 32) {
            dst_k[dst_off + d] = __float2half(static_cast<float>(hot_k_q8[src_off + d]) * __half2float(hot_k_scale[sc_off + (d >> 5)]));
            dst_v[dst_off + d] = __float2half(static_cast<float>(hot_v_q8[src_off + d]) * __half2float(hot_v_scale[sc_off + (d >> 5)]));
        }
    }
}

__global__ void reseed_hot_from_host_int8_q8_kernel(
    const int8_t* __restrict__ cpu_k, const int8_t* __restrict__ cpu_v,
    const float* __restrict__ cpu_sk, const float* __restrict__ cpu_sv,
    const int32_t* __restrict__ gpu_to_cpu, const uint8_t* __restrict__ reseed_dirty,
    int8_t* __restrict__ hot_k_q8, int8_t* __restrict__ hot_v_q8,
    half* __restrict__ hot_k_scale, half* __restrict__ hot_v_scale,
    int32_t H_kv, int32_t M, int32_t W, int32_t B, int32_t D,
    int32_t flushed_blks,
    const int32_t* __restrict__ block_table, int32_t P
) {
    const int32_t slot = static_cast<int32_t>(blockIdx.x);
    const int32_t h    = static_cast<int32_t>(blockIdx.y);
    if (slot >= W || h >= H_kv) return;
    const int64_t hw = static_cast<int64_t>(h) * W + slot;
    if (reseed_dirty != nullptr && reseed_dirty[hw] == 0u) return;
    const int32_t blk = gpu_to_cpu[hw];
    if (blk < 0 || blk >= flushed_blks) return;

    const int64_t blk_elems = static_cast<int64_t>(B) * D;
    const int64_t bidx = bkv_cold_idx(block_table, P, h, blk, H_kv, M);
    if (bidx < 0) return;
    const int8_t* sk_src = cpu_k + bidx * blk_elems;
    const int8_t* sv_src = cpu_v + bidx * blk_elems;
    const float*  ks_ptr = cpu_sk + bidx * B;
    const float*  vs_ptr = cpu_sv + bidx * B;

    const int32_t nb_head = D >> 5;
    const int64_t tok_stride = static_cast<int64_t>(H_kv) * D;
    const int64_t sc_tok_stride = static_cast<int64_t>(H_kv) * nb_head;
    const int64_t dst_base = static_cast<int64_t>(slot) * B * tok_stride + static_cast<int64_t>(h) * D;
    const int64_t sc_dst_base = static_cast<int64_t>(slot) * B * sc_tok_stride + static_cast<int64_t>(h) * nb_head;
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    for (int32_t tok = warp_id; tok < B; tok += 8) {
        dequantize_token_int8_to_q8_warp(
            sk_src + static_cast<int64_t>(tok) * D, sv_src + static_cast<int64_t>(tok) * D,
            ks_ptr[tok], vs_ptr[tok],
            hot_k_q8 + dst_base + static_cast<int64_t>(tok) * tok_stride,
            hot_k_scale + sc_dst_base + static_cast<int64_t>(tok) * sc_tok_stride,
            hot_v_q8 + dst_base + static_cast<int64_t>(tok) * tok_stride,
            hot_v_scale + sc_dst_base + static_cast<int64_t>(tok) * sc_tok_stride, D, lane);
    }
}

template <int D_CONST>
__global__ void reseed_hot_from_host_wht4_q8_kernel(
    const int8_t* __restrict__ cpu_k, const int8_t* __restrict__ cpu_v,
    const float* __restrict__ cpu_sk, const float* __restrict__ cpu_sv,
    const float* __restrict__ signs, const int32_t* __restrict__ gpu_to_cpu,
    const uint8_t* __restrict__ reseed_dirty,
    int8_t* __restrict__ hot_k_q8, int8_t* __restrict__ hot_v_q8,
    half* __restrict__ hot_k_scale, half* __restrict__ hot_v_scale,
    int32_t H_kv, int32_t M, int32_t W, int32_t B, int32_t flushed_blks,
    const int32_t* __restrict__ block_table, int32_t P
) {
    const int32_t slot = static_cast<int32_t>(blockIdx.x);
    const int32_t h    = static_cast<int32_t>(blockIdx.y);
    if (slot >= W || h >= H_kv) return;
    const int64_t hw = static_cast<int64_t>(h) * W + slot;
    if (reseed_dirty != nullptr && reseed_dirty[hw] == 0u) return;
    const int32_t blk = gpu_to_cpu[hw];
    if (blk < 0 || blk >= flushed_blks) return;

    constexpr int32_t DH      = D_CONST / 2;
    constexpr int32_t NB_HEAD = D_CONST / 32;
    const int64_t bidx = bkv_cold_idx(block_table, P, h, blk, H_kv, M);
    if (bidx < 0) return;
    const uint8_t* sk_src = reinterpret_cast<const uint8_t*>(cpu_k) + bidx * (static_cast<int64_t>(B) * DH);
    const uint8_t* sv_src = reinterpret_cast<const uint8_t*>(cpu_v) + bidx * (static_cast<int64_t>(B) * DH);
    const float*   ks_ptr = cpu_sk + bidx * B;
    const float*   vs_ptr = cpu_sv + bidx * B;

    const int64_t tok_stride = static_cast<int64_t>(H_kv) * D_CONST;
    const int64_t sc_tok_stride = static_cast<int64_t>(H_kv) * NB_HEAD;
    const int64_t dst_base = static_cast<int64_t>(slot) * B * tok_stride + static_cast<int64_t>(h) * D_CONST;
    const int64_t sc_dst_base = static_cast<int64_t>(slot) * B * sc_tok_stride + static_cast<int64_t>(h) * NB_HEAD;
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    for (int32_t tok = warp_id; tok < B; tok += 8) {
        dequantize_vec_wht4_to_q8_warp<D_CONST>(
            sk_src + static_cast<int64_t>(tok) * DH, ks_ptr[tok], signs,
            hot_k_q8 + dst_base + static_cast<int64_t>(tok) * tok_stride,
            hot_k_scale + sc_dst_base + static_cast<int64_t>(tok) * sc_tok_stride, lane);
        dequantize_vec_wht4_to_q8_warp<D_CONST>(
            sv_src + static_cast<int64_t>(tok) * DH, vs_ptr[tok], signs,
            hot_v_q8 + dst_base + static_cast<int64_t>(tok) * tok_stride,
            hot_v_scale + sc_dst_base + static_cast<int64_t>(tok) * sc_tok_stride, lane);
    }
}

// ---- Paged shared cold-block pool: commit one flushed block ----
// Runs right after flush_rotate_seal[_q8]_kernel that wrote the sealed block into this layer's
// one-block VRAM staging area ([H_kv, B, hd] codes + [H_kv, B] scales, static layout with cpu_M = 1).
// On a block boundary it makes block_table[prev_blk] an exclusively owned physical block (reusing
// it when refcount == 1, else popping free_stack and dropping one reference to the shared block)
// and copies the staging block into the UVA physical block. Early-exits on non-boundary steps.
// All allocator metadata (block_table, free_stack, free_top, refcount, alloc_lock) and the
// monotonic pool_oom counter live in VRAM so atomics never cross PCIe; pool_oom is read back
// asynchronously on the same stream into per-pool pinned host staging (`h_oom_stage`) ordered
// behind a completion event and compared monotonically against host `h_oom_ack` (never cleared on GPU).
__global__ void bkv_paged_commit_block_kernel(
    const int8_t* __restrict__ stg_k, const int8_t* __restrict__ stg_v,
    const float* __restrict__ stg_sk, const float* __restrict__ stg_sv,
    int8_t* __restrict__ pool_k, int8_t* __restrict__ pool_v,
    float* __restrict__ pool_sk, float* __restrict__ pool_sv,
    int32_t* __restrict__ block_table,
    int32_t* __restrict__ free_stack,
    int32_t* __restrict__ free_top,
    int32_t* __restrict__ refcount,
    int32_t* __restrict__ alloc_lock,
    uint32_t* __restrict__ pool_oom,
    const long long* __restrict__ d_pos,
    const int32_t* __restrict__ d_seq_len,
    int32_t static_pos, int32_t B, int32_t M, int32_t max_seq_len, int32_t P,
    int64_t blk_codes, int64_t blk_scales
) {
    __shared__ int32_t s_dst;
    int32_t pos = static_pos;
    if (d_pos != nullptr) pos = static_cast<int32_t>(*d_pos);
    else if (d_seq_len != nullptr) pos = *d_seq_len;
    if (pos <= 0 || pos >= max_seq_len || (pos % B) != 0) return;
    const int32_t prev_blk = pos / B - 1;
    if (prev_blk < 0 || prev_blk >= M) return;

    if (threadIdx.x == 0) {
        int32_t dst = -1;
        while (atomicCAS(alloc_lock, 0, 1) != 0) {}
        __threadfence();
        const int32_t old_phys = atomicAdd(&block_table[prev_blk], 0);
        const bool old_ok = old_phys >= 0 && old_phys < P;
        if (old_ok && atomicAdd(&refcount[old_phys], 0) == 1) {
            dst = old_phys;
        } else {
            const int32_t top = atomicAdd(free_top, 0);
            if (top <= 0) {
                atomicAdd(pool_oom, 1u);
            } else {
                const int32_t new_top = top - 1;
                atomicExch(free_top, new_top);
                dst = atomicAdd(&free_stack[new_top], 0);
                atomicExch(&refcount[dst], 1);
                atomicExch(&block_table[prev_blk], dst);
                if (old_ok) {
                    const int32_t prev_rc = atomicSub(&refcount[old_phys], 1);
                    if (prev_rc == 1) {
                        const int32_t push = atomicAdd(free_top, 1);
                        atomicExch(&free_stack[push], old_phys);
                    }
                }
            }
        }
        __threadfence();
        atomicExch(alloc_lock, 0);
        s_dst = dst;
    }
    __syncthreads();
    const int32_t dst = s_dst;
    if (dst < 0) return;

    const int64_t code_words = blk_codes >> 2;
    const uint32_t* sk = reinterpret_cast<const uint32_t*>(stg_k);
    const uint32_t* sv = reinterpret_cast<const uint32_t*>(stg_v);
    uint32_t* pk = reinterpret_cast<uint32_t*>(pool_k) + static_cast<int64_t>(dst) * code_words;
    uint32_t* pv = reinterpret_cast<uint32_t*>(pool_v) + static_cast<int64_t>(dst) * code_words;
    for (int64_t i = static_cast<int64_t>(threadIdx.x); i < code_words; i += static_cast<int64_t>(blockDim.x)) {
        pk[i] = sk[i];
        pv[i] = sv[i];
    }
    float* psk = pool_sk + static_cast<int64_t>(dst) * blk_scales;
    float* psv = pool_sv + static_cast<int64_t>(dst) * blk_scales;
    for (int64_t i = static_cast<int64_t>(threadIdx.x); i < blk_scales; i += static_cast<int64_t>(blockDim.x)) {
        psk[i] = stg_sk[i];
        psv[i] = stg_sv[i];
    }
}

// ---- Template dispatchers ----

#define DISPATCH_WHT_DIM(D_VAR, FN, ...)                         \
    switch (D_VAR) {                                             \
        case 64:  FN<64>(__VA_ARGS__);  break;                   \
        case 128: FN<128>(__VA_ARGS__); break;                   \
        case 192: FN<192>(__VA_ARGS__); break;                   \
        case 256: FN<256>(__VA_ARGS__); break;                   \
        case 320: FN<320>(__VA_ARGS__); break;                   \
        case 512: FN<512>(__VA_ARGS__); break;                   \
        default: throw std::invalid_argument("BasinKV: unsupported WHT head_dim"); \
    }

struct LayerState {
    // Fixed GPU hot slab: either FP16 NHD [W * B, H_kv, D] OR opt-in Q8_0 (codes + FP16 scales)
    half*   hot_k       = nullptr;
    half*   hot_v       = nullptr;
    int8_t* hot_k_q8    = nullptr;
    int8_t* hot_v_q8    = nullptr;
    half*   hot_k_scale = nullptr;
    half*   hot_v_scale = nullptr;

    // Pinned host KV tier + UVA mapped device pointers
    int8_t* host_k_i8     = nullptr;
    int8_t* host_v_i8     = nullptr;
    float*  host_k_scale  = nullptr;
    float*  host_v_scale  = nullptr;
    int8_t* dev_host_k_i8 = nullptr;
    int8_t* dev_host_v_i8 = nullptr;
    float*  dev_host_sk   = nullptr;
    float*  dev_host_sv   = nullptr;

    // GPU Quest INT8 index
    int8_t* idx_k_min  = nullptr;
    int8_t* idx_k_max  = nullptr;
    float*  idx_smin   = nullptr;
    float*  idx_smax   = nullptr;
    float*  tail_k_min = nullptr;
    float*  tail_k_max = nullptr;

    // GPU SphereIndex INT4
    uint8_t* sphere_packed = nullptr;
    float*   sphere_scale  = nullptr;
    half*    sphere_radii  = nullptr;

    // Device scalars for CUDA-graph-safe decode
    int32_t*   d_seq_len = nullptr;
    int64_t*   d_step    = nullptr;
    long long* d_eff_pos = nullptr;

    // Page tables & transfer plan
    int32_t*  gpu_to_cpu         = nullptr; // [H_kv, W]
    int32_t*  cpu_to_gpu         = nullptr; // [H_kv, M]
    int64_t*  last_selected_step = nullptr; // [H_kv, W]
    int32_t*  old_g2c_tmp        = nullptr; // [H_kv, W] (UVA async page-table rebuild scratch)
    uint8_t*  reseed_dirty       = nullptr; // [H_kv, W] (UVA differential hot-slab reseed mask)
    int32_t*  src_cpu_blocks     = nullptr; // [H_kv, C]
    int32_t*  dst_gpu_slots      = nullptr; // [H_kv, C]
    uint8_t*  admit_valid        = nullptr; // [H_kv, C]
    uint64_t* admitted_counter   = nullptr; // [1]
    float*    q_staging          = nullptr; // [H_q, D]
    float*    ext_scores         = nullptr; // [H_kv, M] per-layer external scores (--basinkv-qsa)

    // Paged mode only (pool attached to a BasinKvBlockStore): logical-to-physical block table [M]
    // (VRAM device copy + pinned host mirror) and a one-block VRAM flush staging area in the static
    // layout [H_kv, 1, B, hd] that bkv_paged_commit_block_kernel copies into the physical block.
    int32_t* d_block_table = nullptr;
    int32_t* h_block_table = nullptr;
    int8_t*  stg_k         = nullptr;
    int8_t*  stg_v         = nullptr;
    float*   stg_sk        = nullptr;
    float*   stg_sv        = nullptr;
    bool     gpu_bt_dirty  = false; // GPU commit may have mutated d_block_table since last sync

    cudaEvent_t q_ready_event = nullptr;
    cudaEvent_t ready_event   = nullptr;
    cudaEvent_t commit_event  = nullptr; // ordered after paged commit + oom staging D2H on main stream
    bool        commit_armed  = false;   // a paged commit + oom staging D2H has not been polled yet
    bool        commit_in_graph = false; // a captured graph includes commit_event for this layer

    int32_t seq_len            = 0;
    int32_t flushed_blks       = 0;
    int32_t host_valid_rows    = 0;
    int64_t step               = 0;
    bool    lookahead_pending  = false;
    bool    device_state_dirty = false;
};

// One layer of a CoW prefix snapshot: everything copy_from() copies, with the cold tier held as
// physical block references instead of bytes. Mounting it reproduces the captured sequence exactly.
struct CowLayerSnap {
    int32_t  seq_len         = 0;
    int32_t  flushed_blks    = 0;
    int32_t  host_valid_rows = 0;
    int64_t  step            = 0;
    uint64_t admitted        = 0;
    int32_t  hot_rows        = 0;
    std::vector<int32_t>  phys;   // [host_blks] physical block per logical block
    std::vector<uint8_t>  hot;    // hot slab rows [0, hot_rows): FP16 K, V or Q8 codes K, V + scales K, V
    std::vector<uint8_t>  index;  // summary index of sealed blocks [0, flushed_blks), per head
    std::vector<int32_t>  g2c, c2g;
    std::vector<int64_t>  lrs;
    std::vector<float>    tail_min, tail_max;
};

struct CowSnapshot {
    uint64_t       lru_tick            = 0;
    int32_t        prefix_len          = 0;
    size_t         bytes               = 0;
    // Complete snapshot layout descriptor (H2: verified before mounting into any pool).
    int32_t        n_layers            = 0;
    int32_t        n_head_kv           = 0;
    int32_t        head_dim            = 0;
    int32_t        rope_dim            = 0;
    int32_t        block_size          = 0;
    int32_t        resident_blocks     = 0;
    int32_t        sink_blocks         = 0;
    int32_t        sparse_blocks       = 0;
    int32_t        local_blocks        = 0;
    int32_t        max_seq_len         = 0;
    int32_t        max_blocks          = 0;
    int32_t        summary_first_layer = 0;
    uint64_t       wht_seed            = 0;
    BasinIndexMode index_mode          = BasinIndexMode::kQuestInt8;
    BasinHostQuant host_quant          = BasinHostQuant::kInt8;
    BasinHotQuant  hot_quant           = BasinHotQuant::kF16;
    std::vector<CowLayerSnap> layers;

    bool layout_matches(const BasinKvConfig& c) const noexcept {
        return n_layers == c.n_layers && n_head_kv == c.n_head_kv && head_dim == c.head_dim &&
               rope_dim == c.effective_rope_dim() && block_size == c.block_size &&
               resident_blocks == c.resident_blocks() && sink_blocks == c.sink_blocks &&
               sparse_blocks == c.sparse_blocks && local_blocks == c.local_blocks &&
               max_seq_len == c.max_seq_len && max_blocks == c.max_blocks() &&
               summary_first_layer == c.summary_first_layer && wht_seed == c.wht_seed &&
               index_mode == c.index_mode && host_quant == c.host_quant && hot_quant == c.hot_quant;
    }
};

// Process-global monotonic CoW snapshot handle generator (M4: prevents cross-store ID collisions).
std::atomic<uint64_t> g_next_cow_snap_id{0};

}  // namespace

struct BasinKvBlockStore::Impl {
    BasinKvConfig geom{};
    int32_t P = 0;
    size_t  blk_codes  = 0;   // H_kv * B * hd bytes per physical block (K or V)
    size_t  blk_scales = 0;   // H_kv * B floats per physical block (K or V)

    // Block-major [P, H_kv, B, hd] codes and [P, H_kv, B] scales (UVA mapped pinned host memory)
    int8_t* host_k  = nullptr;
    int8_t* host_v  = nullptr;
    float*  host_sk = nullptr;
    float*  host_sv = nullptr;
    int8_t* dev_k   = nullptr;
    int8_t* dev_v   = nullptr;
    float*  dev_sk  = nullptr;
    float*  dev_sv  = nullptr;

    // Allocator metadata: VRAM buffers for native GPU atomics + pinned host mirrors synced on host ops.
    int32_t* d_free_stack = nullptr;
    int32_t* d_free_top   = nullptr;
    int32_t* d_refcount   = nullptr;
    int32_t* d_alloc_lock = nullptr;
    int32_t* h_free_stack = nullptr;
    int32_t* h_free_top   = nullptr;
    int32_t* h_refcount   = nullptr;

    bool         dirty               = false; // a commit kernel (or graph replay) ran since last sync
    bool         multi_stream_dirty  = false;
    cudaStream_t dirty_stream        = nullptr;
    bool         has_active_stream   = false; // any cold-tier read/write kernel ran since last fence
    bool         multi_stream_active = false;
    cudaStream_t active_stream       = nullptr;
    bool         host_meta_dirty     = false; // host mutated h_free_stack/h_free_top/h_refcount
    int32_t      free_at_sync        = 0;     // *h_free_top when the store was last known idle
    // Promised blocks. Every reserve() starts an operation: `op_left` is what the current one may still
    // take, `prior` what earlier operations were promised and may still take on the GPU (0 once idle).
    int64_t prior   = 0;
    int64_t op_left = 0;
    int32_t test_fail_after       = 0;
    int32_t test_fail_tag         = -1;
    int32_t test_lease_fail_after = 0;
    std::vector<int32_t> deferred_lost;

    std::unordered_map<uint64_t, CowSnapshot> snaps;
    uint64_t lru_clock = 0;

    // Attached pools: each owns a 4-byte VRAM monotonic OOM loss counter (incremented via native
    // VRAM atomicAdd on GPU, zeroed only once at init() and never cleared on GPU afterwards),
    // a 4-byte pinned host staging slot (`h_oom_stage`) populated by a stream-ordered cudaMemcpyAsync
    // behind each commit and polled only once every armed layer's `commit_event` reports cudaSuccess,
    // a host-side acknowledged counter (`h_oom_ack`) compared monotonically against readbacks, its
    // pure-host `h_oom` latch, its sequence tag, its background lookahead stream, and its layers.
    struct PoolRef {
        BasinKvPool*             pool        = nullptr;
        uint32_t*                d_oom       = nullptr;
        uint32_t*                h_oom_stage = nullptr;
        uint32_t*                h_oom_ack   = nullptr;
        int32_t*                 h_oom       = nullptr;
        const int32_t*           tag         = nullptr;
        cudaStream_t             bg_stream   = nullptr;
        std::vector<LayerState>* layers      = nullptr;
    };
    std::vector<PoolRef> pools;

    static void absorb_oom_count(PoolRef& r, uint32_t seen) noexcept {
        if (!r.h_oom || !r.h_oom_ack) return;
        if (static_cast<int32_t>(seen - *r.h_oom_ack) > 0) {
            *r.h_oom_ack = seen;
            *r.h_oom = 1;
        }
    }

    void touch_stream(cudaStream_t stream) noexcept {
        if (!has_active_stream) {
            has_active_stream = true;
            active_stream = stream;
            multi_stream_active = false;
        } else if (active_stream != stream) {
            multi_stream_active = true;
        }
    }

    void mark_dirty(cudaStream_t stream) noexcept {
        touch_stream(stream);
        if (!dirty) {
            dirty = true;
            dirty_stream = stream;
            multi_stream_dirty = false;
        } else if (dirty_stream != stream) {
            multi_stream_dirty = true;
        }
    }

    // M2: Non-blocking poll of completed stream-ordered OOM readbacks. Only inspects `h_oom_stage`
    // once EVERY armed layer on a pool has completed its `commit_event`, so in-flight commits are
    // never raced and completed device-side block losses are immediately visible to take_lost()/reserve().
    void poll_completed_oom_no_sync() noexcept {
        int prev_dev = -1;
        bool switched = false;
        for (PoolRef& r : pools) {
            if (!r.d_oom || !r.h_oom || !r.h_oom_stage || !r.layers) continue;
            bool any_armed = false;
            for (const LayerState& st : *r.layers) {
                if (st.commit_armed) { any_armed = true; break; }
            }
            if (!any_armed) continue;
            if (!switched && geom.device_id >= 0) {
                if (cudaGetDevice(&prev_dev) == cudaSuccess && prev_dev != geom.device_id) {
                    if (cudaSetDevice(geom.device_id) == cudaSuccess) switched = true;
                }
            }
            bool all_done = true;
            for (const LayerState& st : *r.layers) {
                if (!st.commit_armed) continue;
                if (!st.commit_event || cudaEventQuery(st.commit_event) != cudaSuccess) {
                    all_done = false;
                    break;
                }
            }
            if (!all_done) continue;
            const uint32_t staged = *r.h_oom_stage;
            for (LayerState& st : *r.layers) st.commit_armed = false;
            absorb_oom_count(r, staged);
        }
        if (switched && prev_dev >= 0) (void) cudaSetDevice(prev_dev);
    }

    bool any_lost() noexcept {
        poll_completed_oom_no_sync();
        for (const PoolRef& r : pools)
            if (r.h_oom && *r.h_oom != 0) return true;
        return false;
    }

    // Report (and clear) the flags of pools whose blocks were dropped. Call only when the GPU is idle.
    void throw_if_lost(bool before_change = false) {
        std::vector<int32_t> lost;
        for (const PoolRef& r : pools)
            if (r.h_oom && *r.h_oom != 0) {
                *r.h_oom = 0;
                lost.push_back(r.tag ? *r.tag : -1);
            }
        if (!lost.empty()) throw BasinKvBlockLost(std::move(lost), before_change);
    }

    // Pull GPU-mutated allocator metadata, VRAM OOM flags, and any dirty per-layer block tables back
    // to host mirrors. Caller MUST have synchronized the GPU first.
    void pull_meta_after_sync() {
        if (!dirty) return;
        bck(cudaMemcpy(h_free_top, d_free_top, sizeof(int32_t), cudaMemcpyDeviceToHost), "paged pull free_top");
        bck(cudaMemcpy(h_free_stack, d_free_stack, static_cast<size_t>(P) * sizeof(int32_t), cudaMemcpyDeviceToHost),
            "paged pull free_stack");
        bck(cudaMemcpy(h_refcount, d_refcount, static_cast<size_t>(P) * sizeof(int32_t), cudaMemcpyDeviceToHost),
            "paged pull refcount");
        const size_t bt_bytes = static_cast<size_t>(geom.max_blocks()) * sizeof(int32_t);
        for (PoolRef& r : pools) {
            if (r.d_oom && r.h_oom) {
                uint32_t dev_oom = 0;
                bck(cudaMemcpy(&dev_oom, r.d_oom, sizeof(uint32_t), cudaMemcpyDeviceToHost), "paged pull oom");
                absorb_oom_count(r, dev_oom);
                if (r.h_oom_stage) absorb_oom_count(r, *r.h_oom_stage);
            }
            if (!r.layers) continue;
            for (LayerState& st : *r.layers) {
                st.commit_armed = false;
                if (st.gpu_bt_dirty && st.d_block_table && st.h_block_table) {
                    bck(cudaMemcpy(st.h_block_table, st.d_block_table, bt_bytes, cudaMemcpyDeviceToHost),
                        "paged pull block_table");
                    st.gpu_bt_dirty = false;
                }
            }
        }
    }

    void pull_meta_no_throw() noexcept {
        if (!dirty || !d_free_top || !h_free_top) return;
        (void) cudaMemcpy(h_free_top, d_free_top, sizeof(int32_t), cudaMemcpyDeviceToHost);
        (void) cudaMemcpy(h_free_stack, d_free_stack, static_cast<size_t>(P) * sizeof(int32_t), cudaMemcpyDeviceToHost);
        (void) cudaMemcpy(h_refcount, d_refcount, static_cast<size_t>(P) * sizeof(int32_t), cudaMemcpyDeviceToHost);
        const size_t bt_bytes = static_cast<size_t>(geom.max_blocks()) * sizeof(int32_t);
        for (PoolRef& r : pools) {
            if (r.d_oom && r.h_oom) {
                uint32_t dev_oom = 0;
                if (cudaMemcpy(&dev_oom, r.d_oom, sizeof(uint32_t), cudaMemcpyDeviceToHost) == cudaSuccess)
                    absorb_oom_count(r, dev_oom);
                if (r.h_oom_stage) absorb_oom_count(r, *r.h_oom_stage);
            }
            if (!r.layers) continue;
            for (LayerState& st : *r.layers) {
                st.commit_armed = false;
                if (st.gpu_bt_dirty && st.d_block_table && st.h_block_table) {
                    (void) cudaMemcpy(st.h_block_table, st.d_block_table, bt_bytes, cudaMemcpyDeviceToHost);
                    st.gpu_bt_dirty = false;
                }
            }
        }
    }

    // Upload host-mutated allocator metadata to VRAM and synchronize the transfer stream so every
    // stream (including cudaStreamNonBlocking streams and future CUDA graph captures) observes it.
    void push_meta_if_dirty(cudaStream_t stream) {
        if (!host_meta_dirty) return;
        const int32_t top = std::clamp<int32_t>(*h_free_top, 0, P);
        bck(cudaMemcpyAsync(d_free_top, h_free_top, sizeof(int32_t), cudaMemcpyHostToDevice, stream),
            "paged push free_top");
        if (top > 0) {
            bck(cudaMemcpyAsync(d_free_stack, h_free_stack, static_cast<size_t>(top) * sizeof(int32_t),
                                cudaMemcpyHostToDevice, stream),
                "paged push free_stack");
        }
        bck(cudaMemcpyAsync(d_refcount, h_refcount, static_cast<size_t>(P) * sizeof(int32_t),
                            cudaMemcpyHostToDevice, stream),
            "paged push refcount");
        bck(cudaStreamSynchronize(stream), "paged push meta sync");
        host_meta_dirty = false;
    }

    void push_meta_no_throw() noexcept {
        if (!host_meta_dirty || !d_free_top || !h_free_top) return;
        const int32_t top = std::clamp<int32_t>(*h_free_top, 0, P);
        (void) cudaMemcpy(d_free_top, h_free_top, sizeof(int32_t), cudaMemcpyHostToDevice);
        if (top > 0) {
            (void) cudaMemcpy(d_free_stack, h_free_stack, static_cast<size_t>(top) * sizeof(int32_t),
                              cudaMemcpyHostToDevice);
        }
        (void) cudaMemcpy(d_refcount, h_refcount, static_cast<size_t>(P) * sizeof(int32_t), cudaMemcpyHostToDevice);
        (void) cudaDeviceSynchronize();
        host_meta_dirty = false;
    }

    // The GPU is idle: what it took since the last sync came out of the promises.
    void settle_after_sync() noexcept {
        const int64_t consumed = std::max<int64_t>(0, static_cast<int64_t>(free_at_sync) - *h_free_top);
        op_left = std::max<int64_t>(0, op_left - std::max<int64_t>(0, consumed - prior));
        prior = 0;
        dirty = false;
        multi_stream_dirty = false;
        dirty_stream = nullptr;
        free_at_sync = *h_free_top;
    }

    void sync(cudaStream_t stream, bool throw_on_oom = true) {
        if (dirty) {
            if (!stream || multi_stream_dirty || dirty_stream != stream) {
                bck(cudaDeviceSynchronize(), "paged store sync(device)");
                has_active_stream = false;
                multi_stream_active = false;
                active_stream = nullptr;
            } else {
                bck(cudaStreamSynchronize(stream), "paged store sync(stream)");
            }
            pull_meta_after_sync();
        }
        settle_after_sync();
        if (throw_on_oom) throw_if_lost();
    }

    // Wait for every queued GPU op (main + any tracked cold-tier stream + all attached pools' bg_stream),
    // so no kernel still reads a block table entry or physical block that the host is about to change or free.
    void fence(cudaStream_t stream, bool throw_on_oom = true) {
        const bool need_dev_sync =
            !stream || multi_stream_dirty || multi_stream_active ||
            (dirty && dirty_stream != stream) ||
            (has_active_stream && active_stream != stream);
        if (need_dev_sync) {
            bck(cudaDeviceSynchronize(), "paged store fence(device)");
        } else {
            bck(cudaStreamSynchronize(stream), "paged store fence(stream)");
            for (const PoolRef& r : pools) {
                if (r.bg_stream) bck(cudaStreamSynchronize(r.bg_stream), "paged store fence(bg)");
            }
        }
        has_active_stream = false;
        multi_stream_active = false;
        active_stream = nullptr;
        if (dirty) pull_meta_after_sync();
        settle_after_sync();
        if (throw_on_oom) throw_if_lost();
    }

    void incref(int32_t phys) {
        if (phys < 0 || phys >= P) throw std::out_of_range("BasinKV: incref of an invalid physical block");
        if (h_refcount[phys] <= 0) throw std::logic_error("BasinKV: incref of an unreferenced physical block");
        ++h_refcount[phys];
        host_meta_dirty = true;
    }

    // Caller has synced (store not dirty) and fenced readers of `phys`.
    void decref(int32_t phys) {
        if (phys < 0 || phys >= P) return;
        const int32_t rc = h_refcount[phys];
        if (rc <= 0) throw std::logic_error("BasinKV: physical block refcount underflow");
        h_refcount[phys] = rc - 1;
        if (rc == 1) {
            if (*h_free_top >= P) throw std::logic_error("BasinKV: free stack overflow");
            h_free_stack[(*h_free_top)++] = phys;
        }
        free_at_sync = *h_free_top;
        host_meta_dirty = true;
    }

    void decref_no_throw(int32_t phys) noexcept {
        if (phys < 0 || phys >= P || h_refcount[phys] <= 0) return;
        if (--h_refcount[phys] == 0 && *h_free_top < P) h_free_stack[(*h_free_top)++] = phys;
        free_at_sync = *h_free_top;
        host_meta_dirty = true;
    }

    void drop_snapshot_refs(const CowSnapshot& snap) {
        for (const CowLayerSnap& ls : snap.layers)
            for (int32_t phys : ls.phys) decref(phys);
    }

    int64_t reclaimable_with_all_snaps_synced() const {
        std::unordered_map<int32_t, int32_t> snap_refs;
        for (const auto& kv : snaps)
            for (const CowLayerSnap& ls : kv.second.layers)
                for (int32_t phys : ls.phys) ++snap_refs[phys];
        int64_t reclaimable = *h_free_top;
        for (const auto& pr : snap_refs)
            if (pr.first >= 0 && pr.first < P && h_refcount[pr.first] == pr.second) ++reclaimable;
        return reclaimable;
    }

    bool evict_lru_synced() {
        if (snaps.empty()) return false;
        auto victim = snaps.begin();
        for (auto it = std::next(victim); it != snaps.end(); ++it)
            if (it->second.lru_tick < victim->second.lru_tick) victim = it;
        drop_snapshot_refs(victim->second);
        snaps.erase(victim);
        return true;
    }

    // Pop `count` fresh blocks (refcount 1), evicting LRU snapshots first when short (only if eviction
    // covers the need). All or nothing. Leaves `host_meta_dirty = true` for the caller to push once
    // after updating block tables.
    std::vector<int32_t> lease_raw(int32_t count, cudaStream_t stream, int32_t tag = -1) {
        std::vector<int32_t> out;
        if (count <= 0) return out;
        // Pre-allocate before any state mutation so container allocation failure cannot leave
        // evicted snapshots or decremented op_left behind (M3).
        out.reserve(static_cast<size_t>(count));
        if (test_lease_fail_after > 0 && (test_fail_tag < 0 || test_fail_tag == tag) && --test_lease_fail_after == 0)
            throw BasinKvPoolExhausted("BasinKV paged cold pool exhausted (test hook)");
        sync(stream);
        const int64_t from_promise = std::min<int64_t>(count, op_left);
        const int64_t need_total = static_cast<int64_t>(count) + (op_left - from_promise);
        if (static_cast<int64_t>(*h_free_top) < need_total) {
            if (reclaimable_with_all_snaps_synced() < need_total) {
                throw BasinKvPoolExhausted("BasinKV paged cold pool exhausted: need " + std::to_string(count) +
                                           " blocks, " + std::to_string(*h_free_top) + " free of " +
                                           std::to_string(P) + " (" + std::to_string(op_left - from_promise) +
                                           " promised to work in flight)");
            }
            while (static_cast<int64_t>(*h_free_top) < need_total && evict_lru_synced()) {}
            if (static_cast<int64_t>(*h_free_top) < need_total) {
                push_meta_if_dirty(stream);
                throw BasinKvPoolExhausted("BasinKV paged cold pool exhausted after evicting saved prefixes");
            }
        }
        op_left -= from_promise;
        for (int32_t i = 0; i < count; ++i) {
            const int32_t phys = h_free_stack[--(*h_free_top)];
            h_refcount[phys] = 1;
            out.push_back(phys);
        }
        free_at_sync = *h_free_top;
        host_meta_dirty = true;
        return out;
    }

    // Host copy of rows [0, n_rows) of every head from physical block src to dst.
    void copy_block_rows(int32_t src, int32_t dst, int32_t n_rows) noexcept {
        if (n_rows <= 0 || src < 0 || dst < 0 || src == dst) return;
        const size_t H  = static_cast<size_t>(geom.n_head_kv);
        const size_t B  = static_cast<size_t>(geom.block_size);
        const size_t hd = static_cast<size_t>(geom.host_kv_dim());
        for (size_t h = 0; h < H; ++h) {
            const size_t so = (static_cast<size_t>(src) * H + h) * B;
            const size_t d0 = (static_cast<size_t>(dst) * H + h) * B;
            std::memcpy(host_k + d0 * hd, host_k + so * hd, static_cast<size_t>(n_rows) * hd);
            std::memcpy(host_v + d0 * hd, host_v + so * hd, static_cast<size_t>(n_rows) * hd);
            std::memcpy(host_sk + d0, host_sk + so, static_cast<size_t>(n_rows) * sizeof(float));
            std::memcpy(host_sv + d0, host_sv + so, static_cast<size_t>(n_rows) * sizeof(float));
        }
    }

    void free_all() noexcept {
        if (d_free_stack) cudaFree(d_free_stack);
        if (d_free_top)   cudaFree(d_free_top);
        if (d_refcount)   cudaFree(d_refcount);
        if (d_alloc_lock) cudaFree(d_alloc_lock);
        if (h_free_stack) cudaFreeHost(h_free_stack);
        if (h_free_top)   cudaFreeHost(h_free_top);
        if (h_refcount)   cudaFreeHost(h_refcount);
        if (host_k)       cudaFreeHost(host_k);
        if (host_v)       cudaFreeHost(host_v);
        if (host_sk)      cudaFreeHost(host_sk);
        if (host_sv)      cudaFreeHost(host_sv);
        d_free_stack = d_free_top = d_refcount = d_alloc_lock = nullptr;
        h_free_stack = h_free_top = h_refcount = nullptr;
        host_k = host_v = nullptr;
        host_sk = host_sv = nullptr;
        dev_k = dev_v = nullptr;
        dev_sk = dev_sv = nullptr;
    }
};

struct BasinKvPool::Impl {
    BasinKvConfig cfg{};
    bool initialized = false;
    bool use_uva     = false;
    static constexpr uintptr_t kNoCapture = ~static_cast<uintptr_t>(0);
    std::atomic<uintptr_t> bg_capture_stream{kNoCapture};

    cudaStream_t bg_stream          = nullptr;
    cudaEvent_t  capture_join_event = nullptr;
    std::vector<float> h_wht_signs;
    float*       d_wht_signs        = nullptr; // [D]
    float*       shared_scores      = nullptr; // [H_kv, M]

    // Non-UVA staging buffers (only allocated when !use_uva)
    int8_t*  stage_k_dev  = nullptr;
    int8_t*  stage_v_dev  = nullptr;
    float*   stage_sk_dev = nullptr;
    float*   stage_sv_dev = nullptr;
    int32_t* stage_h_dev  = nullptr;
    int32_t* stage_s_dev  = nullptr;
    int32_t  stage_cap_blks = 0;

    // Pinned host staging for batched dirty scalar D2H readback ([n_layers]).
    int32_t* h_sync_seq_len   = nullptr;
    int64_t* h_sync_step      = nullptr;
    // Lazy reusable scratch buffer for export_rows_f16 / import_rows_f16 / pad_zeros_to
    // (eliminates per-layer WDDM cudaMalloc/cudaFree synchronizations during conv-cache park/restore).
    void*    io_scratch_dev   = nullptr;
    size_t   io_scratch_bytes = 0;

    void* ensure_io_scratch(size_t need) {
        if (need <= io_scratch_bytes && io_scratch_dev != nullptr) return io_scratch_dev;
        if (io_scratch_dev != nullptr) {
            if (bg_stream) (void) cudaStreamSynchronize(bg_stream);
            cudaFree(io_scratch_dev);
            io_scratch_dev = nullptr;
            io_scratch_bytes = 0;
        }
        bck(cudaMalloc(&io_scratch_dev, need), "BasinKV io_scratch_dev");
        io_scratch_bytes = need;
        return io_scratch_dev;
    }

    std::vector<LayerState> layers;

    // Paged mode: the shared cold-block store (nullptr = static per-layer cold tier, the default).
    std::shared_ptr<BasinKvBlockStore> store;
    BasinKvBlockStore::Impl* S              = nullptr;
    uint32_t*                d_oom               = nullptr; // 4-byte VRAM monotonic OOM counter (native GPU atomicAdd)
    uint32_t*                h_oom_stage         = nullptr; // 4-byte pinned host staging for stream-ordered D2H
    uint32_t                 h_oom_ack           = 0;       // host-acknowledged monotonic OOM count
    int32_t                  h_oom               = 0;       // pure-host OOM latch (cleared on report)
    int32_t                  seq_tag             = -1;      // reported in BasinKvBlockLost
    bool                     has_dirty_stream    = false;
    bool                     multi_dirty_stream  = false;
    cudaStream_t             dirty_scalar_stream = nullptr;
    // M1: Per-pool GPU producer stream tracking (covers eager short-context decode, prefill, imports, etc.).
    bool                     has_write_stream    = false;
    bool                     multi_write_stream  = false;
    cudaStream_t             last_write_stream   = nullptr;

    void record_write_stream(cudaStream_t stream) noexcept {
        if (!has_write_stream) {
            has_write_stream = true;
            last_write_stream = stream;
            multi_write_stream = false;
        } else if (last_write_stream != stream) {
            multi_write_stream = true;
        }
    }

    void fence_writers(cudaStream_t stream) {
        if (!has_write_stream) return;
        if (!stream || multi_write_stream || last_write_stream != stream) {
            bck(cudaDeviceSynchronize(), "BasinKV fence_writers(device)");
            has_write_stream = false;
            multi_write_stream = false;
            last_write_stream = nullptr;
        }
    }

    void note_dirty_scalar_stream(cudaStream_t stream) noexcept {
        record_write_stream(stream);
        if (!has_dirty_stream) {
            has_dirty_stream = true;
            dirty_scalar_stream = stream;
            multi_dirty_stream = false;
        } else if (dirty_scalar_stream != stream) {
            multi_dirty_stream = true;
        }
    }

    // Cold-tier base pointers and block index for host-side / device-side access (static or paged layout).
    int8_t*  cold_k(const LayerState& st) const noexcept   { return S ? S->host_k : st.host_k_i8; }
    int8_t*  cold_v(const LayerState& st) const noexcept   { return S ? S->host_v : st.host_v_i8; }
    float*   cold_sk(const LayerState& st) const noexcept  { return S ? S->host_sk : st.host_k_scale; }
    float*   cold_sv(const LayerState& st) const noexcept  { return S ? S->host_sv : st.host_v_scale; }
    int8_t*  cold_dk(const LayerState& st) const noexcept  { return S ? S->dev_k : st.dev_host_k_i8; }
    int8_t*  cold_dv(const LayerState& st) const noexcept  { return S ? S->dev_v : st.dev_host_v_i8; }
    float*   cold_dsk(const LayerState& st) const noexcept { return S ? S->dev_sk : st.dev_host_sk; }
    float*   cold_dsv(const LayerState& st) const noexcept { return S ? S->dev_sv : st.dev_host_sv; }
    const int32_t* bt_arg(const LayerState& st) const noexcept { return S ? st.d_block_table : nullptr; }
    int32_t  bt_cap() const noexcept { return S ? S->P : 0; }

    // Block index into the cold base arrays for (head h, logical block blk); -1 when unmapped (paged).
    int64_t cold_index(const LayerState& st, int32_t h, int32_t blk) const noexcept {
        if (!S) return static_cast<int64_t>(h) * cfg.max_blocks() + blk;
        if (blk < 0 || blk >= cfg.max_blocks()) return -1;
        const int32_t phys = st.h_block_table[blk];
        if (phys < 0 || phys >= S->P) return -1;
        return static_cast<int64_t>(phys) * cfg.n_head_kv + h;
    }
    int64_t cold_index_or_throw(const LayerState& st, int32_t h, int32_t blk) const {
        const int64_t i = cold_index(st, h, blk);
        if (i < 0) throw std::logic_error("BasinKV: paged cold block " + std::to_string(blk) + " is not mapped");
        return i;
    }

    void push_block_table(LayerState& st, int32_t b0, int32_t b1, cudaStream_t stream) {
        if (!S || !st.d_block_table || !st.h_block_table || b0 >= b1) return;
        bck(cudaMemcpyAsync(st.d_block_table + b0, st.h_block_table + b0,
                            static_cast<size_t>(b1 - b0) * sizeof(int32_t), cudaMemcpyHostToDevice, stream),
            "paged push block_table");
    }

    // Make logical block `blk` of `st` an exclusively owned physical block before a write.
    // A shared block is replaced by a fresh one holding a copy of its rows [0, preserve_rows),
    // or reused in place if evicting LRU snapshots makes it exclusive (zero-slack H1/H3).
    int32_t cow_prepare_write_block(LayerState& st, int32_t blk, int32_t preserve_rows, cudaStream_t stream) {
        S->sync(stream);
        const int32_t old = st.h_block_table[blk];
        if (old >= 0 && S->h_refcount[old] == 1) return old;
        if (old >= 0) S->fence(stream); // readers of the shared mapping must finish first
        // H1 CoW reuse: when `old` is shared and free blocks are short, check whether evicting
        // snapshots makes `old` exclusive (`rc == 1`, zero free blocks needed) before giving up.
        const int64_t need_total_1 = 1 + (S->op_left - std::min<int64_t>(1, S->op_left));
        if (old >= 0 && static_cast<int64_t>(*S->h_free_top) < need_total_1 && !S->snaps.empty()) {
            std::unordered_map<int32_t, int32_t> snap_refs;
            for (const auto& kv : S->snaps)
                for (const CowLayerSnap& ls : kv.second.layers)
                    for (int32_t phys : ls.phys) ++snap_refs[phys];
            const int32_t rc_after = S->h_refcount[old] - snap_refs[old];
            int64_t reclaimable = *S->h_free_top;
            for (const auto& pr : snap_refs)
                if (pr.first >= 0 && pr.first < S->P && S->h_refcount[pr.first] == pr.second) ++reclaimable;
            const int32_t need_after = (rc_after > 1) ? 1 : 0;
            const int64_t req_after = (need_after > 0)
                                          ? (static_cast<int64_t>(need_after) +
                                             (S->op_left - std::min<int64_t>(need_after, S->op_left)))
                                          : 0;
            if (reclaimable < req_after) {
                throw BasinKvPoolExhausted("BasinKV paged cold pool exhausted: need 1 block, " +
                                           std::to_string(*S->h_free_top) + " free of " + std::to_string(S->P));
            }
            while (S->h_refcount[old] > 1 && static_cast<int64_t>(*S->h_free_top) < need_total_1 &&
                   S->evict_lru_synced()) {}
            if (S->h_refcount[old] == 1) {
                S->push_meta_if_dirty(stream);
                return old;
            }
        }
        std::vector<int32_t> fresh = S->lease_raw(1, stream, seq_tag);
        const int32_t np = fresh[0];
        // H3: LRU eviction inside lease_raw() may have made `old` exclusively owned already.
        if (old >= 0 && S->h_refcount[old] == 1) {
            S->decref(np);
            S->push_meta_if_dirty(stream);
            return old;
        }
        if (old >= 0) S->copy_block_rows(old, np, preserve_rows);
        st.h_block_table[blk] = np;
        if (old >= 0) S->decref(old);
        push_block_table(st, blk, blk + 1, stream);
        S->push_meta_if_dirty(stream);
        return np;
    }

    // Preflight capacity for an overwrite (`trunc_to_len < st.seq_len`) BEFORE truncating `st`,
    // accounting for blocks that truncation + snapshot eviction can reclaim or make exclusive (H1/H4).
    void preflight_overwrite_range(LayerState& st, int32_t b0, int32_t b1, int32_t trunc_to_len,
                                   cudaStream_t stream) {
        if (!S || b0 >= b1) return;
        S->sync(stream);
        const int32_t B = cfg.block_size;
        const int32_t trunc_keep_blks = (trunc_to_len <= 0)
            ? 0
            : (std::max((trunc_to_len / B) * B, std::min(st.host_valid_rows, trunc_to_len)) + B - 1) / B;
        std::unordered_map<int32_t, int32_t> snap_refs;
        for (const auto& kv : S->snaps)
            for (const CowLayerSnap& ls : kv.second.layers)
                for (int32_t phys : ls.phys) ++snap_refs[phys];
        std::unordered_map<int32_t, int32_t> trunc_refs;
        for (int32_t b = trunc_keep_blks; b < cfg.max_blocks(); ++b) {
            const int32_t phys = st.h_block_table[b];
            if (phys >= 0 && phys < S->P) ++trunc_refs[phys];
        }
        int32_t need_now = 0;
        int32_t need_after_evict = 0;
        for (int32_t b = b0; b < b1; ++b) {
            const int32_t op = (b < trunc_keep_blks) ? st.h_block_table[b] : -1;
            if (op < 0) {
                ++need_now;
                ++need_after_evict;
            } else {
                const int32_t rc_t = S->h_refcount[op] - trunc_refs[op];
                if (rc_t > 1) ++need_now;
                if (rc_t - snap_refs[op] > 1) ++need_after_evict;
            }
        }
        if (need_now == 0) return;
        if (S->test_lease_fail_after > 0 && (S->test_fail_tag < 0 || S->test_fail_tag == seq_tag) &&
            S->test_lease_fail_after == 1) {
            --S->test_lease_fail_after;
            throw BasinKvPoolExhausted("BasinKV paged cold pool exhausted (test hook)");
        }
        std::unordered_map<int32_t, int32_t> extra_refs = snap_refs;
        for (const auto& pr : trunc_refs) extra_refs[pr.first] += pr.second;
        int64_t reclaimable = *S->h_free_top;
        for (const auto& pr : extra_refs)
            if (pr.first >= 0 && pr.first < S->P && S->h_refcount[pr.first] == pr.second) ++reclaimable;
        const int64_t from_promise = std::min<int64_t>(need_after_evict, S->op_left);
        const int64_t need_total =
            (need_after_evict > 0) ? (static_cast<int64_t>(need_after_evict) + (S->op_left - from_promise)) : 0;
        if (reclaimable < need_total) {
            throw BasinKvPoolExhausted("BasinKV paged cold pool exhausted: need " + std::to_string(need_after_evict) +
                                       " blocks, " + std::to_string(*S->h_free_top) + " free of " +
                                       std::to_string(S->P));
        }
    }

    // Map every logical block in [b0, b1) of `st` to an exclusively owned physical block, all or
    // nothing (throws BasinKvPoolExhausted before changing any mapping). The block holding row
    // `preserve_first_row` (if inside the range) keeps its rows below that row when it was shared.
    void prepare_write_range(LayerState& st, int32_t b0, int32_t b1, int32_t preserve_first_row,
                             cudaStream_t stream) {
        if (!S || b0 >= b1) return;
        S->sync(stream);
        auto count_need = [&](bool& any_shared_out) -> int32_t {
            int32_t cnt = 0;
            any_shared_out = false;
            for (int32_t b = b0; b < b1; ++b) {
                const int32_t op = st.h_block_table[b];
                if (op < 0 || S->h_refcount[op] > 1) ++cnt;
                if (op >= 0 && S->h_refcount[op] > 1) any_shared_out = true;
            }
            return cnt;
        };
        bool any_shared = false;
        int32_t need = count_need(any_shared);
        if (need == 0) return;
        if (any_shared) S->fence(stream);
        // H1 CoW reuse: if free blocks are short and snapshots exist, check whether evicting
        // snapshots covers `need_after_evict` (crediting blocks whose refcount drops to 1 and can be
        // reused in place) before evicting any snapshot or calling lease_raw().
        const auto req_for = [&](int32_t n) -> int64_t {
            return (n > 0) ? (static_cast<int64_t>(n) + (S->op_left - std::min<int64_t>(n, S->op_left))) : 0;
        };
        if (static_cast<int64_t>(*S->h_free_top) < req_for(need) && !S->snaps.empty()) {
            std::unordered_map<int32_t, int32_t> snap_refs;
            for (const auto& kv : S->snaps)
                for (const CowLayerSnap& ls : kv.second.layers)
                    for (int32_t phys : ls.phys) ++snap_refs[phys];
            int64_t reclaimable = *S->h_free_top;
            for (const auto& pr : snap_refs)
                if (pr.first >= 0 && pr.first < S->P && S->h_refcount[pr.first] == pr.second) ++reclaimable;
            int32_t need_after = 0;
            for (int32_t b = b0; b < b1; ++b) {
                const int32_t op = st.h_block_table[b];
                if (op < 0 || (S->h_refcount[op] - snap_refs[op]) > 1) ++need_after;
            }
            if (reclaimable < req_for(need_after)) {
                throw BasinKvPoolExhausted("BasinKV paged cold pool exhausted: need " + std::to_string(need_after) +
                                           " blocks, " + std::to_string(*S->h_free_top) + " free of " +
                                           std::to_string(S->P));
            }
            while (need > 0 && static_cast<int64_t>(*S->h_free_top) < req_for(need) && S->evict_lru_synced()) {
                need = count_need(any_shared);
            }
            if (need == 0) {
                S->push_meta_if_dirty(stream);
                return;
            }
        }
        std::vector<int32_t> fresh = S->lease_raw(need, stream, seq_tag);
        size_t li = 0;
        const int32_t B = cfg.block_size;
        for (int32_t b = b0; b < b1; ++b) {
            const int32_t op = st.h_block_table[b];
            if (op >= 0 && S->h_refcount[op] == 1) continue;
            const int32_t np = fresh[li++];
            if (op >= 0 && preserve_first_row > b * B && preserve_first_row < (b + 1) * B)
                S->copy_block_rows(op, np, preserve_first_row - b * B);
            st.h_block_table[b] = np;
            if (op >= 0) S->decref(op);
        }
        // H3: Return any unused fresh blocks when LRU eviction inside lease_raw() made previously
        // shared blocks in [b0, b1) exclusively owned before the assignment pass.
        for (; li < fresh.size(); ++li) S->decref(fresh[li]);
        push_block_table(st, b0, b1, stream);
        S->push_meta_if_dirty(stream);
    }

    // Drop the mappings of logical blocks [first_blk, M) of `st`.
    void release_blocks_from(LayerState& st, int32_t first_blk, cudaStream_t stream, bool throw_on_oom = true) {
        if (!S) return;
        const int32_t M = cfg.max_blocks();
        first_blk = std::max<int32_t>(0, first_blk);
        bool any = st.gpu_bt_dirty;
        for (int32_t b = first_blk; b < M && !any; ++b) any = st.h_block_table[b] >= 0;
        if (!any) return;
        S->fence(stream, throw_on_oom);
        bool changed = false;
        for (int32_t b = first_blk; b < M; ++b) {
            const int32_t phys = st.h_block_table[b];
            if (phys < 0) continue;
            st.h_block_table[b] = -1;
            S->decref(phys);
            changed = true;
        }
        if (changed) {
            push_block_table(st, first_blk, M, stream);
            S->push_meta_if_dirty(stream);
        }
    }

    void dispatch_commit(LayerState& st, int32_t static_pos, const long long* d_pos_ptr,
                         const int32_t* d_seq_len_ptr, cudaStream_t stream) {
        cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
        const bool capturing = (cudaStreamIsCapturing(stream, &cap_st) == cudaSuccess &&
                                cap_st != cudaStreamCaptureStatusNone);
        if (!capturing && S->host_meta_dirty) S->push_meta_if_dirty(stream);
        const int32_t* seq_arg = d_pos_ptr ? nullptr : d_seq_len_ptr;
        auto launch = [&]() {
            bkv_paged_commit_block_kernel<<<1, 256, 0, stream>>>(
                st.stg_k, st.stg_v, st.stg_sk, st.stg_sv,
                S->dev_k, S->dev_v, S->dev_sk, S->dev_sv,
                st.d_block_table, S->d_free_stack, S->d_free_top, S->d_refcount, S->d_alloc_lock,
                d_oom, d_pos_ptr, seq_arg,
                static_pos, cfg.block_size, cfg.max_blocks(), cfg.max_seq_len, S->P,
                static_cast<int64_t>(S->blk_codes), static_cast<int64_t>(S->blk_scales));
            bck(cudaGetLastError(), "bkv_paged_commit_block_kernel");
            // M1/M2: Ordered stream-local D2H readback of monotonic VRAM `d_oom` into pinned
            // `h_oom_stage` (CUDA-Graph capturable) followed by a completion event polled without blocking.
            if (h_oom_stage) {
                bck(cudaMemcpyAsync(h_oom_stage, d_oom, sizeof(uint32_t), cudaMemcpyDeviceToHost, stream),
                    "paged oom stage d2h");
            }
            if (st.commit_event) {
#if !defined(STRATA_USE_HIP) && defined(CUDART_VERSION) && (CUDART_VERSION >= 11010)
                if (capturing) {
                    bck(cudaEventRecordWithFlags(st.commit_event, stream, cudaEventRecordExternal),
                        "paged commit event");
                } else {
                    bck(cudaEventRecord(st.commit_event, stream), "paged commit event");
                }
#else
                if (!capturing) bck(cudaEventRecord(st.commit_event, stream), "paged commit event");
#endif
            }
        };
        // Test hook: this eager commit of an unmapped/shared block sees an empty pool, as a device OOM would.
        if (!capturing && S->test_fail_after > 0 && (S->test_fail_tag < 0 || S->test_fail_tag == seq_tag)) {
            S->sync(stream, /*throw_on_oom=*/false);
            if (stream) bck(cudaStreamSynchronize(stream), "test hook sync");
            else        bck(cudaDeviceSynchronize(), "test hook sync");
            int32_t pos = static_pos;
            if (d_pos_ptr) {
                long long hp = -1;
                bck(cudaMemcpyAsync(&hp, d_pos_ptr, sizeof(long long), cudaMemcpyDeviceToHost, stream), "test hook pos");
                bck(cudaStreamSynchronize(stream), "test hook pos sync");
                pos = static_cast<int32_t>(hp);
            } else if (d_seq_len_ptr) {
                int32_t hs = -1;
                bck(cudaMemcpyAsync(&hs, d_seq_len_ptr, sizeof(int32_t), cudaMemcpyDeviceToHost, stream), "test hook seq_len");
                bck(cudaStreamSynchronize(stream), "test hook seq_len sync");
                pos = hs;
            }
            const int32_t blk = pos / cfg.block_size - 1;
            const int32_t old = (pos > 0 && pos % cfg.block_size == 0 && blk >= 0 && blk < cfg.max_blocks())
                                    ? st.h_block_table[blk] : -2;
            const bool takes = old == -1 || (old >= 0 && S->h_refcount[old] > 1);
            if (takes && --S->test_fail_after == 0) {
                // L2/M1: Order zeroing and restoring d_free_top strictly on `stream` (never default stream),
                // and absorb the monotonic VRAM OOM counter without clearing `d_oom`.
                bck(cudaMemsetAsync(S->d_free_top, 0, sizeof(int32_t), stream), "test hook zero free_top");
                launch();
                bck(cudaMemcpyAsync(S->d_free_top, S->h_free_top, sizeof(int32_t), cudaMemcpyHostToDevice, stream),
                    "test hook restore free_top");
                uint32_t dev_oom = 0;
                bck(cudaMemcpyAsync(&dev_oom, d_oom, sizeof(uint32_t), cudaMemcpyDeviceToHost, stream),
                    "test hook pull oom");
                bck(cudaStreamSynchronize(stream), "test hook post sync");
                if (static_cast<int32_t>(dev_oom - h_oom_ack) > 0) {
                    h_oom_ack = dev_oom;
                    h_oom = 1;
                }
                st.commit_armed = false;
                S->mark_dirty(stream);
                st.gpu_bt_dirty = true;
                return;
            }
        }
        launch();
#if !defined(STRATA_USE_HIP) && defined(CUDART_VERSION) && (CUDART_VERSION >= 11010)
        if (capturing) st.commit_in_graph = true;
        else           st.commit_armed = true;
#else
        if (!capturing) st.commit_armed = true;
#endif
        S->mark_dirty(stream);
        st.gpu_bt_dirty = true;
    }

    void validate_layer(int32_t l) const {
        if (!initialized) throw std::logic_error("BasinKV: pool not initialized");
        if (l < 0 || l >= cfg.n_layers) throw std::out_of_range("BasinKV: layer index out of range");
    }

    bool any_dirty_layers() const noexcept {
        for (const LayerState& st : layers) {
            if (st.device_state_dirty) return true;
        }
        return false;
    }

    void commit_synced_scalars(LayerState& st, int32_t new_seq_len, int64_t new_step) const noexcept {
        const int32_t prev_seq_len = st.seq_len;
        st.seq_len = new_seq_len;
        st.step = new_step;
        if (st.seq_len <= 0) {
            st.flushed_blks = 0;
            st.host_valid_rows = 0;
        } else {
            // Decode flushes block b-1 lazily when token b*B arrives, so after graph decode at seq_len,
            // blocks [0 .. (seq_len - 1) / B) are guaranteed flushed (while prefill may already have
            // flushed up to seq_len / B).
            const int32_t lazy_flushed = (st.seq_len - 1) / cfg.block_size;
            st.flushed_blks = std::min(st.seq_len / cfg.block_size, std::max(st.flushed_blks, lazy_flushed));
            const int32_t min_valid = st.flushed_blks * cfg.block_size;
            // Preserve imported open-tail host_valid_rows when a layer's seq_len did not change during graph replay.
            st.host_valid_rows = (st.seq_len == prev_seq_len)
                                     ? std::min(st.seq_len, std::max(st.host_valid_rows, min_valid))
                                     : min_valid;
        }
        st.lookahead_pending = false;
        st.device_state_dirty = false;
    }

    void enqueue_dirty_scalar_copies(cudaStream_t stream) {
        for (int32_t l = 0; l < cfg.n_layers; ++l) {
            LayerState& st = layers[static_cast<size_t>(l)];
            if (!st.device_state_dirty) continue;
            if (st.lookahead_pending && st.ready_event) {
                bck(cudaStreamWaitEvent(stream, st.ready_event, 0), "sync_all_if_dirty wait ready");
            }
            bck(cudaMemcpyAsync(&h_sync_seq_len[l], st.d_seq_len, sizeof(int32_t), cudaMemcpyDeviceToHost, stream),
                "sync_all_if_dirty d_seq_len");
            bck(cudaMemcpyAsync(&h_sync_step[l], st.d_step, sizeof(int64_t), cudaMemcpyDeviceToHost, stream),
                "sync_all_if_dirty d_step");
        }
    }

    void finish_dirty_scalar_copies() noexcept {
        for (int32_t l = 0; l < cfg.n_layers; ++l) {
            LayerState& st = layers[static_cast<size_t>(l)];
            if (!st.device_state_dirty) continue;
            commit_synced_scalars(st, h_sync_seq_len[l], h_sync_step[l]);
        }
    }

    void sync_all_if_dirty(cudaStream_t stream) {
        if (!any_dirty_layers()) return;
        // M1: If dirty device scalars were produced on another stream (or via graph replay on an
        // untracked stream), synchronize the device BEFORE queueing scalar D2H copies on `stream`.
        if (!stream || multi_dirty_stream || (has_dirty_stream && dirty_scalar_stream != stream)) {
            bck(cudaDeviceSynchronize(), "sync_all_if_dirty(device)");
        }
        enqueue_dirty_scalar_copies(stream);
        bck(cudaStreamSynchronize(stream), "sync_all_if_dirty(main)");
        if (bg_stream) bck(cudaStreamSynchronize(bg_stream), "sync_all_if_dirty(bg)");
        finish_dirty_scalar_copies();
        has_dirty_stream = false;
        multi_dirty_stream = false;
        dirty_scalar_stream = nullptr;
    }

    void sync_layer_if_dirty(int32_t l, cudaStream_t stream) {
        if (!layers[static_cast<size_t>(l)].device_state_dirty) return;
        sync_all_if_dirty(stream);
    }

    // If single-token decode left a completed block at `seq_len % B == 0` unflushed in the hot slab,
    // flush & seal it now so `st.flushed_blks == st.seq_len / B` before prefill, truncate, or materialize.
    void ensure_completed_tail_flushed(LayerState& st, cudaStream_t stream) {
        const int32_t B = cfg.block_size;
        const int32_t W = cfg.resident_blocks();
        if (st.seq_len <= 0 || (st.seq_len % B) != 0) return;
        const int32_t full_blks = st.seq_len / B;
        if (st.flushed_blks >= full_blks) return;
        const int32_t blk = full_blks - 1;
        const int32_t slot = (st.seq_len <= W * B) ? blk : cfg.tail_slot();
        launch_seal_hot_slot(st, slot, blk, stream);
        record_write_stream(stream);
        st.flushed_blks = full_blks;
        st.host_valid_rows = std::max(st.host_valid_rows, st.flushed_blks * B);
    }

    void launch_flush_rotate_seal(LayerState& st, int32_t cpu_M, int32_t cpu_dst_blk,
                                  int8_t* ck, int8_t* cv, float* csk, float* csv,
                                  int32_t static_pos, int64_t step,
                                  const long long* d_pos_ptr, const int32_t* d_seq_len_ptr,
                                  const int64_t* d_step_ptr, cudaStream_t stream) {
        const unsigned grid = static_cast<unsigned>(cfg.n_head_kv);
        const bool is_sphere = cfg.index_mode == BasinIndexMode::kSphereInt4;
        const bool is_wht4   = cfg.host_quant == BasinHostQuant::kWhtInt4;
        const bool is_q8_hot = cfg.hot_is_q8();
        auto call = [&](auto tag_d, auto tag_s, auto tag_w) {
            constexpr int DC = decltype(tag_d)::value;
            constexpr bool SP = decltype(tag_s)::value;
            constexpr bool W4 = decltype(tag_w)::value;
            if (is_q8_hot) {
                flush_rotate_seal_q8_kernel<DC, SP, W4><<<grid, 256, 0, stream>>>(
                    st.hot_k_q8, st.hot_v_q8, st.hot_k_scale, st.hot_v_scale, ck, cv, csk, csv,
                    st.gpu_to_cpu, st.cpu_to_gpu, st.last_selected_step,
                    st.tail_k_min, st.tail_k_max, st.idx_k_min, st.idx_k_max, st.idx_smin, st.idx_smax,
                    d_wht_signs, st.sphere_packed, st.sphere_scale, st.sphere_radii,
                    cfg.n_head_kv, cfg.resident_blocks(), cfg.max_blocks(), cfg.block_size,
                    cfg.head_dim, cfg.effective_rope_dim(), cfg.max_seq_len,
                    cfg.local_blocks, cfg.local_slot_start(),
                    cpu_M, cpu_dst_blk, static_pos, step, d_pos_ptr, d_seq_len_ptr, d_step_ptr);
            } else {
                flush_rotate_seal_kernel<DC, SP, W4><<<grid, 256, 0, stream>>>(
                    st.hot_k, st.hot_v, ck, cv, csk, csv,
                    st.gpu_to_cpu, st.cpu_to_gpu, st.last_selected_step,
                    st.tail_k_min, st.tail_k_max, st.idx_k_min, st.idx_k_max, st.idx_smin, st.idx_smax,
                    d_wht_signs, st.sphere_packed, st.sphere_scale, st.sphere_radii,
                    cfg.n_head_kv, cfg.resident_blocks(), cfg.max_blocks(), cfg.block_size,
                    cfg.head_dim, cfg.effective_rope_dim(), cfg.max_seq_len,
                    cfg.local_blocks, cfg.local_slot_start(),
                    cpu_M, cpu_dst_blk, static_pos, step, d_pos_ptr, d_seq_len_ptr, d_step_ptr);
            }
        };
        if (!is_sphere && !is_wht4) {
            call(std::integral_constant<int, 0>{}, std::false_type{}, std::false_type{});
        } else {
            auto by_dim = [&](auto td) {
                if (is_sphere && is_wht4) call(td, std::true_type{}, std::true_type{});
                else if (is_sphere)       call(td, std::true_type{}, std::false_type{});
                else                      call(td, std::false_type{}, std::true_type{});
            };
            switch (cfg.head_dim) {
                case 64:  by_dim(std::integral_constant<int, 64>{});  break;
                case 128: by_dim(std::integral_constant<int, 128>{}); break;
                case 192: by_dim(std::integral_constant<int, 192>{}); break;
                case 256: by_dim(std::integral_constant<int, 256>{}); break;
                case 320: by_dim(std::integral_constant<int, 320>{}); break;
                case 512: by_dim(std::integral_constant<int, 512>{}); break;
                default: throw std::invalid_argument("BasinKV: unsupported WHT head_dim");
            }
        }
        bck(cudaGetLastError(), "flush_rotate_seal_kernel");
    }

    void launch_score(int32_t l, const float* q_dev, float* out_dev,
                      int32_t elig_start, int32_t elig_end, const int32_t* d_seq_len_ptr,
                      cudaStream_t stream, int32_t seq_len_back = 0) {
        if (cfg.index_mode == BasinIndexMode::kQuestInt8 &&
            layers[static_cast<size_t>(l)].idx_k_min == nullptr)
            throw std::logic_error("BasinKV: launch_score on a layer without a block summary index "
                                   "(it must be scored through submit_select_from_scores)");
        if (cfg.index_mode == BasinIndexMode::kSphereInt4 &&
            layers[static_cast<size_t>(l)].sphere_packed == nullptr)
            throw std::logic_error("BasinKV: launch_score on a layer without a block summary index "
                                   "(it must be scored through submit_select_from_scores)");
        LayerState& st = layers[static_cast<size_t>(l)];
        const int32_t M = cfg.max_blocks();
        const int32_t G = cfg.gqa_group();
        const int32_t rm = static_cast<int32_t>(cfg.gqa_reduce);
        const int32_t back = std::max<int32_t>(0, seq_len_back);
        const int32_t res_tok = cfg.resident_tokens();
        if (cfg.index_mode == BasinIndexMode::kSphereInt4) {
            const dim3 grid(static_cast<unsigned>((M + 63) / 64), static_cast<unsigned>(cfg.n_head_kv));
            auto run = [&](auto td) {
                constexpr int DC = decltype(td)::value;
                sphere_score_int4_kernel<DC><<<grid, 256, 0, stream>>>(
                    q_dev, st.sphere_packed, st.sphere_scale, st.sphere_radii, d_wht_signs, out_dev,
                    cfg.n_head_q, cfg.n_head_kv, M, cfg.block_size, cfg.local_blocks, cfg.effective_rope_dim(),
                    elig_start, elig_end, d_seq_len_ptr, cfg.sphere_beta, rm, back, res_tok);
            };
            switch (cfg.head_dim) {
                case 64:  run(std::integral_constant<int, 64>{});  break;
                case 128: run(std::integral_constant<int, 128>{}); break;
                case 192: run(std::integral_constant<int, 192>{}); break;
                case 256: run(std::integral_constant<int, 256>{}); break;
                case 320: run(std::integral_constant<int, 320>{}); break;
                case 512: run(std::integral_constant<int, 512>{}); break;
                default: throw std::invalid_argument("BasinKV: unsupported SphereIndex head_dim");
            }
            bck(cudaGetLastError(), "sphere_score_int4_kernel");
        } else {
            const dim3 grid(static_cast<unsigned>((M + 31) / 32), static_cast<unsigned>(cfg.n_head_kv));
            const float alpha = cfg.effective_alpha();
            if (cfg.head_dim == 256 && G * 256 <= 2048) {
                quest_score_fast_kernel<256><<<grid, 256, 0, stream>>>(
                    q_dev, st.idx_k_min, st.idx_k_max, st.idx_smin, st.idx_smax, out_dev,
                    cfg.n_head_q, cfg.n_head_kv, M, cfg.block_size, cfg.local_blocks,
                    elig_start, elig_end, d_seq_len_ptr, alpha, rm, back, res_tok);
            } else if (cfg.head_dim == 128 && G * 128 <= 2048) {
                quest_score_fast_kernel<128><<<grid, 256, 0, stream>>>(
                    q_dev, st.idx_k_min, st.idx_k_max, st.idx_smin, st.idx_smax, out_dev,
                    cfg.n_head_q, cfg.n_head_kv, M, cfg.block_size, cfg.local_blocks,
                    elig_start, elig_end, d_seq_len_ptr, alpha, rm, back, res_tok);
            } else {
                quest_score_general_kernel<<<grid, 256, 0, stream>>>(
                    q_dev, st.idx_k_min, st.idx_k_max, st.idx_smin, st.idx_smax, out_dev,
                    cfg.n_head_q, cfg.n_head_kv, M, cfg.block_size, cfg.local_blocks, cfg.head_dim,
                    elig_start, elig_end, d_seq_len_ptr, alpha, rm, back, res_tok);
            }
            bck(cudaGetLastError(), "quest_score_kernel");
        }
    }

    void launch_uva_gather(LayerState& st, int32_t eff_cap, cudaStream_t stream) {
        const unsigned grid = static_cast<unsigned>(cfg.n_head_kv * eff_cap);
        const bool is_q8_hot = cfg.hot_is_q8();
        const int8_t* ck  = cold_dk(st);
        const int8_t* cv  = cold_dv(st);
        const float*  csk = cold_dsk(st);
        const float*  csv = cold_dsv(st);
        const int32_t* bt = bt_arg(st);
        const int32_t  P  = bt_cap();
        if (cfg.host_quant == BasinHostQuant::kWhtInt4) {
            auto run = [&](auto td) {
                constexpr int DC = decltype(td)::value;
                if (is_q8_hot) {
                    uva_gather_wht4_q8_kernel<DC><<<grid, 256, 0, stream>>>(
                        ck, cv, csk, csv, d_wht_signs,
                        st.hot_k_q8, st.hot_v_q8, st.hot_k_scale, st.hot_v_scale,
                        st.src_cpu_blocks, st.dst_gpu_slots, st.admit_valid,
                        cfg.n_head_kv, eff_cap, cfg.max_blocks(), cfg.resident_blocks(), cfg.block_size, bt, P);
                } else {
                    uva_gather_wht4_kernel<DC><<<grid, 256, 0, stream>>>(
                        ck, cv, csk, csv, d_wht_signs,
                        st.hot_k, st.hot_v, st.src_cpu_blocks, st.dst_gpu_slots, st.admit_valid,
                        cfg.n_head_kv, eff_cap, cfg.max_blocks(), cfg.resident_blocks(), cfg.block_size, bt, P);
                }
            };
            switch (cfg.head_dim) {
                case 64:  run(std::integral_constant<int, 64>{});  break;
                case 128: run(std::integral_constant<int, 128>{}); break;
                case 192: run(std::integral_constant<int, 192>{}); break;
                case 256: run(std::integral_constant<int, 256>{}); break;
                case 320: run(std::integral_constant<int, 320>{}); break;
                case 512: run(std::integral_constant<int, 512>{}); break;
                default: throw std::invalid_argument("BasinKV: unsupported WHT-INT4 head_dim");
            }
        } else if (is_q8_hot) {
            uva_gather_int8_q8_kernel<<<grid, 256, 0, stream>>>(
                ck, cv, csk, csv,
                st.hot_k_q8, st.hot_v_q8, st.hot_k_scale, st.hot_v_scale,
                st.src_cpu_blocks, st.dst_gpu_slots, st.admit_valid,
                cfg.n_head_kv, eff_cap, cfg.max_blocks(), cfg.resident_blocks(), cfg.block_size, cfg.head_dim, bt, P);
        } else {
            uva_gather_int8_kernel<<<grid, 256, 0, stream>>>(
                ck, cv, csk, csv,
                st.hot_k, st.hot_v, st.src_cpu_blocks, st.dst_gpu_slots, st.admit_valid,
                cfg.n_head_kv, eff_cap, cfg.max_blocks(), cfg.resident_blocks(), cfg.block_size, cfg.head_dim, bt, P);
        }
        if (S) S->touch_stream(stream);
        bck(cudaGetLastError(), "uva_gather_kernel");
    }

    // Non-UVA synchronous fallback gather (copies transfer plan to host, packs admitted blocks, uploads & dequantizes)
    void run_non_uva_gather(LayerState& st, int32_t eff_cap, cudaStream_t stream) {
        const int32_t total_tasks = cfg.n_head_kv * eff_cap;
        std::vector<int32_t> h_src(static_cast<size_t>(total_tasks));
        std::vector<int32_t> h_dst(static_cast<size_t>(total_tasks));
        std::vector<uint8_t> h_val(static_cast<size_t>(total_tasks));
        bck(cudaMemcpyAsync(h_src.data(), st.src_cpu_blocks, h_src.size() * sizeof(int32_t), cudaMemcpyDeviceToHost, stream), "non-uva src");
        bck(cudaMemcpyAsync(h_dst.data(), st.dst_gpu_slots,  h_dst.size() * sizeof(int32_t), cudaMemcpyDeviceToHost, stream), "non-uva dst");
        bck(cudaMemcpyAsync(h_val.data(), st.admit_valid,    h_val.size() * sizeof(uint8_t), cudaMemcpyDeviceToHost, stream), "non-uva val");
        bck(cudaStreamSynchronize(stream), "non-uva plan sync");

        const int32_t M  = cfg.max_blocks();
        const int32_t W  = cfg.resident_blocks();
        const int32_t B  = cfg.block_size;
        const size_t  hd = static_cast<size_t>(cfg.host_kv_dim());
        const size_t  be = static_cast<size_t>(B) * hd;

        std::vector<int8_t>  pk, pv;
        std::vector<float>   psk, psv;
        std::vector<int32_t> ph, ps;
        for (int32_t t = 0; t < total_tasks; ++t) {
            if (!h_val[static_cast<size_t>(t)]) continue;
            const int32_t h  = t / eff_cap;
            const int32_t sb = h_src[static_cast<size_t>(t)];
            const int32_t ds = h_dst[static_cast<size_t>(t)];
            if (h < 0 || h >= cfg.n_head_kv || sb < 0 || sb >= M || ds < 0 || ds >= W) continue;
            const size_t idx = static_cast<size_t>(h) * static_cast<size_t>(M) + static_cast<size_t>(sb);
            const size_t cur = ph.size();
            pk.resize((cur + 1) * be);
            pv.resize((cur + 1) * be);
            psk.resize((cur + 1) * static_cast<size_t>(B));
            psv.resize((cur + 1) * static_cast<size_t>(B));
            std::memcpy(pk.data() + cur * be, st.host_k_i8 + idx * be, be);
            std::memcpy(pv.data() + cur * be, st.host_v_i8 + idx * be, be);
            std::memcpy(psk.data() + cur * static_cast<size_t>(B), st.host_k_scale + idx * static_cast<size_t>(B), static_cast<size_t>(B) * sizeof(float));
            std::memcpy(psv.data() + cur * static_cast<size_t>(B), st.host_v_scale + idx * static_cast<size_t>(B), static_cast<size_t>(B) * sizeof(float));
            ph.push_back(h);
            ps.push_back(ds);
        }
        const int32_t n_valid = static_cast<int32_t>(ph.size());
        if (n_valid <= 0) return;
        for (int32_t off = 0; off < n_valid; off += stage_cap_blks) {
            const int32_t m = std::min(n_valid - off, stage_cap_blks);
            bck(cudaMemcpyAsync(stage_k_dev,  pk.data() + static_cast<size_t>(off) * be, static_cast<size_t>(m) * be, cudaMemcpyHostToDevice, stream), "non-uva h2d k");
            bck(cudaMemcpyAsync(stage_v_dev,  pv.data() + static_cast<size_t>(off) * be, static_cast<size_t>(m) * be, cudaMemcpyHostToDevice, stream), "non-uva h2d v");
            bck(cudaMemcpyAsync(stage_sk_dev, psk.data() + static_cast<size_t>(off) * B, static_cast<size_t>(m) * B * sizeof(float), cudaMemcpyHostToDevice, stream), "non-uva h2d sk");
            bck(cudaMemcpyAsync(stage_sv_dev, psv.data() + static_cast<size_t>(off) * B, static_cast<size_t>(m) * B * sizeof(float), cudaMemcpyHostToDevice, stream), "non-uva h2d sv");
            bck(cudaMemcpyAsync(stage_h_dev,  ph.data() + off, static_cast<size_t>(m) * sizeof(int32_t), cudaMemcpyHostToDevice, stream), "non-uva h2d h");
            bck(cudaMemcpyAsync(stage_s_dev,  ps.data() + off, static_cast<size_t>(m) * sizeof(int32_t), cudaMemcpyHostToDevice, stream), "non-uva h2d s");
            const bool is_q8_hot = cfg.hot_is_q8();
            if (cfg.host_quant == BasinHostQuant::kWhtInt4) {
                auto run = [&](auto td) {
                    constexpr int DC = decltype(td)::value;
                    if (is_q8_hot) {
                        staged_gather_wht4_q8_kernel<DC><<<static_cast<unsigned>(m), 256, 0, stream>>>(
                            stage_k_dev, stage_v_dev, stage_sk_dev, stage_sv_dev, d_wht_signs,
                            stage_h_dev, stage_s_dev, st.hot_k_q8, st.hot_v_q8, st.hot_k_scale, st.hot_v_scale,
                            m, cfg.n_head_kv, W, B);
                    } else {
                        staged_gather_wht4_kernel<DC><<<static_cast<unsigned>(m), 256, 0, stream>>>(
                            stage_k_dev, stage_v_dev, stage_sk_dev, stage_sv_dev, d_wht_signs,
                            stage_h_dev, stage_s_dev, st.hot_k, st.hot_v, m, cfg.n_head_kv, W, B);
                    }
                };
                switch (cfg.head_dim) {
                    case 64:  run(std::integral_constant<int, 64>{});  break;
                    case 128: run(std::integral_constant<int, 128>{}); break;
                    case 192: run(std::integral_constant<int, 192>{}); break;
                    case 256: run(std::integral_constant<int, 256>{}); break;
                    case 320: run(std::integral_constant<int, 320>{}); break;
                    case 512: run(std::integral_constant<int, 512>{}); break;
                    default: throw std::invalid_argument("BasinKV: unsupported WHT-INT4 head_dim");
                }
            } else if (is_q8_hot) {
                staged_gather_int8_q8_kernel<<<static_cast<unsigned>(m), 256, 0, stream>>>(
                    stage_k_dev, stage_v_dev, stage_sk_dev, stage_sv_dev,
                    stage_h_dev, stage_s_dev, st.hot_k_q8, st.hot_v_q8, st.hot_k_scale, st.hot_v_scale,
                    m, cfg.n_head_kv, W, B, cfg.head_dim);
            } else {
                staged_gather_int8_kernel<<<static_cast<unsigned>(m), 256, 0, stream>>>(
                    stage_k_dev, stage_v_dev, stage_sk_dev, stage_sv_dev,
                    stage_h_dev, stage_s_dev, st.hot_k, st.hot_v, m, cfg.n_head_kv, W, B, cfg.head_dim);
            }
            bck(cudaGetLastError(), "staged_gather_kernel");
            bck(cudaStreamSynchronize(stream), "non-uva chunk sync");
        }
    }

    void launch_seal_prefill_blocks(LayerState& st, const float* k_f32, const float* v_f32,
                                    int32_t blk0, int32_t n_blks, int32_t in_tok_offset, cudaStream_t stream,
                                    bool write_host = true) {
        if (n_blks <= 0) return;
        const bool is_sphere = cfg.index_mode == BasinIndexMode::kSphereInt4;
        const bool is_wht4   = cfg.host_quant == BasinHostQuant::kWhtInt4;
        const size_t smem = is_sphere ? 0u : static_cast<size_t>(2 * cfg.head_dim) * sizeof(float);

        auto dispatch = [&](int8_t* ck, int8_t* cv, float* csk, float* csv, int32_t cpu_M, int32_t b0, int32_t cb0,
                            int32_t nb, int32_t ito, const int32_t* bt, int32_t P) {
            const dim3 grid(static_cast<unsigned>(nb), static_cast<unsigned>(cfg.n_head_kv));
            const float* v_arg = write_host ? v_f32 : nullptr;
            auto call = [&](auto td, auto ts, auto tw) {
                constexpr int DC = decltype(td)::value;
                constexpr bool SP = decltype(ts)::value;
                constexpr bool W4 = decltype(tw)::value;
                prefill_seal_full_blocks_kernel<DC, SP, W4><<<grid, 256, smem, stream>>>(
                    k_f32, v_arg, ck, cv, csk, csv,
                    st.idx_k_min, st.idx_k_max, st.idx_smin, st.idx_smax,
                    d_wht_signs, st.sphere_packed, st.sphere_scale, st.sphere_radii,
                    cfg.n_head_kv, cfg.max_blocks(), cpu_M, cfg.block_size,
                    cfg.head_dim, cfg.effective_rope_dim(), b0, cb0, nb, ito, bt, P);
            };
            if (!is_sphere && !is_wht4) {
                call(std::integral_constant<int, 0>{}, std::false_type{}, std::false_type{});
            } else {
                auto by_dim = [&](auto td) {
                    if (is_sphere && is_wht4) call(td, std::true_type{}, std::true_type{});
                    else if (is_sphere)       call(td, std::true_type{}, std::false_type{});
                    else                      call(td, std::false_type{}, std::true_type{});
                };
                switch (cfg.head_dim) {
                    case 64:  by_dim(std::integral_constant<int, 64>{});  break;
                    case 128: by_dim(std::integral_constant<int, 128>{}); break;
                    case 192: by_dim(std::integral_constant<int, 192>{}); break;
                    case 256: by_dim(std::integral_constant<int, 256>{}); break;
                    case 320: by_dim(std::integral_constant<int, 320>{}); break;
                    case 512: by_dim(std::integral_constant<int, 512>{}); break;
                    default: throw std::invalid_argument("BasinKV: unsupported WHT head_dim");
                }
            }
            bck(cudaGetLastError(), "prefill_seal_full_blocks_kernel");
        };

        if (!write_host) {
            dispatch(nullptr, nullptr, nullptr, nullptr,
                     cfg.max_blocks(), blk0, blk0, n_blks, in_tok_offset, nullptr, 0);
        } else if (use_uva) {
            if (S) S->touch_stream(stream);
            dispatch(cold_dk(st), cold_dv(st), cold_dsk(st), cold_dsv(st),
                     cfg.max_blocks(), blk0, blk0, n_blks, in_tok_offset, bt_arg(st), bt_cap());
        } else {
            const int32_t M = cfg.max_blocks();
            const int32_t B = cfg.block_size;
            const size_t  hd = static_cast<size_t>(cfg.host_kv_dim());
            const size_t  be = static_cast<size_t>(B) * hd;
            const int32_t max_tile = std::max<int32_t>(1, stage_cap_blks / cfg.n_head_kv);
            for (int32_t off = 0; off < n_blks; off += max_tile) {
                const int32_t nb = std::min(n_blks - off, max_tile);
                dispatch(stage_k_dev, stage_v_dev, stage_sk_dev, stage_sv_dev,
                         nb, blk0 + off, 0, nb, in_tok_offset + off * B, nullptr, 0);
                for (int32_t h = 0; h < cfg.n_head_kv; ++h) {
                    const size_t dst_off = static_cast<size_t>(h) * static_cast<size_t>(M) + static_cast<size_t>(blk0 + off);
                    const size_t src_off = static_cast<size_t>(h) * static_cast<size_t>(nb);
                    bck(cudaMemcpyAsync(st.host_k_i8 + dst_off * be, stage_k_dev + src_off * be, static_cast<size_t>(nb) * be, cudaMemcpyDeviceToHost, stream), "non-uva prefill d2h k");
                    bck(cudaMemcpyAsync(st.host_v_i8 + dst_off * be, stage_v_dev + src_off * be, static_cast<size_t>(nb) * be, cudaMemcpyDeviceToHost, stream), "non-uva prefill d2h v");
                    bck(cudaMemcpyAsync(st.host_k_scale + dst_off * B, stage_sk_dev + src_off * B, static_cast<size_t>(nb) * B * sizeof(float), cudaMemcpyDeviceToHost, stream), "non-uva prefill d2h sk");
                    bck(cudaMemcpyAsync(st.host_v_scale + dst_off * B, stage_sv_dev + src_off * B, static_cast<size_t>(nb) * B * sizeof(float), cudaMemcpyDeviceToHost, stream), "non-uva prefill d2h sv");
                }
                bck(cudaStreamSynchronize(stream), "non-uva prefill sync");
            }
        }
    }

    void launch_seal_hot_slot(LayerState& st, int32_t src_slot, int32_t blk, cudaStream_t stream) {
        const bool is_sphere = cfg.index_mode == BasinIndexMode::kSphereInt4;
        const bool is_wht4   = cfg.host_quant == BasinHostQuant::kWhtInt4;
        const bool is_q8_hot = cfg.hot_is_q8();
        const size_t smem = is_sphere ? 0u : static_cast<size_t>(2 * cfg.head_dim) * sizeof(float);

        auto dispatch = [&](int8_t* ck, int8_t* cv, float* csk, float* csv, int32_t cpu_M, int32_t host_blk) {
            const unsigned grid = static_cast<unsigned>(cfg.n_head_kv);
            auto call = [&](auto td, auto ts, auto tw) {
                constexpr int DC = decltype(td)::value;
                constexpr bool SP = decltype(ts)::value;
                constexpr bool W4 = decltype(tw)::value;
                if (is_q8_hot) {
                    seal_hot_slot_block_q8_kernel<DC, SP, W4><<<grid, 256, smem, stream>>>(
                        st.hot_k_q8, st.hot_v_q8, st.hot_k_scale, st.hot_v_scale, ck, cv, csk, csv,
                        st.idx_k_min, st.idx_k_max, st.idx_smin, st.idx_smax,
                        d_wht_signs, st.sphere_packed, st.sphere_scale, st.sphere_radii,
                        cfg.n_head_kv, cfg.max_blocks(), cpu_M, cfg.block_size,
                        cfg.head_dim, cfg.effective_rope_dim(), src_slot, blk, host_blk);
                } else {
                    seal_hot_slot_block_kernel<DC, SP, W4><<<grid, 256, smem, stream>>>(
                        st.hot_k, st.hot_v, ck, cv, csk, csv,
                        st.idx_k_min, st.idx_k_max, st.idx_smin, st.idx_smax,
                        d_wht_signs, st.sphere_packed, st.sphere_scale, st.sphere_radii,
                        cfg.n_head_kv, cfg.max_blocks(), cpu_M, cfg.block_size,
                        cfg.head_dim, cfg.effective_rope_dim(), src_slot, blk, host_blk);
                }
            };
            if (!is_sphere && !is_wht4) {
                call(std::integral_constant<int, 0>{}, std::false_type{}, std::false_type{});
            } else {
                auto by_dim = [&](auto td) {
                    if (is_sphere && is_wht4) call(td, std::true_type{}, std::true_type{});
                    else if (is_sphere)       call(td, std::true_type{}, std::false_type{});
                    else                      call(td, std::false_type{}, std::true_type{});
                };
                switch (cfg.head_dim) {
                    case 64:  by_dim(std::integral_constant<int, 64>{});  break;
                    case 128: by_dim(std::integral_constant<int, 128>{}); break;
                    case 192: by_dim(std::integral_constant<int, 192>{}); break;
                    case 256: by_dim(std::integral_constant<int, 256>{}); break;
                    case 320: by_dim(std::integral_constant<int, 320>{}); break;
                    case 512: by_dim(std::integral_constant<int, 512>{}); break;
                    default: throw std::invalid_argument("BasinKV: unsupported WHT head_dim");
                }
            }
            bck(cudaGetLastError(), "seal_hot_slot_block_kernel");
        };

        if (S) {
            // Paged: seal straight into the exclusively owned physical block (cpu_M = 1, host_blk = 0).
            const int32_t phys = cow_prepare_write_block(st, blk, /*preserve_rows=*/0, stream);
            S->touch_stream(stream);
            dispatch(S->dev_k + static_cast<size_t>(phys) * S->blk_codes,
                     S->dev_v + static_cast<size_t>(phys) * S->blk_codes,
                     S->dev_sk + static_cast<size_t>(phys) * S->blk_scales,
                     S->dev_sv + static_cast<size_t>(phys) * S->blk_scales, 1, 0);
        } else if (use_uva) {
            dispatch(st.dev_host_k_i8, st.dev_host_v_i8, st.dev_host_sk, st.dev_host_sv, cfg.max_blocks(), blk);
        } else {
            dispatch(stage_k_dev, stage_v_dev, stage_sk_dev, stage_sv_dev, 1, 0);
            const int32_t M = cfg.max_blocks();
            const int32_t B = cfg.block_size;
            const size_t  hd = static_cast<size_t>(cfg.host_kv_dim());
            const size_t  be = static_cast<size_t>(B) * hd;
            for (int32_t h = 0; h < cfg.n_head_kv; ++h) {
                const size_t dst_off = static_cast<size_t>(h) * static_cast<size_t>(M) + static_cast<size_t>(blk);
                bck(cudaMemcpyAsync(st.host_k_i8 + dst_off * be, stage_k_dev + static_cast<size_t>(h) * be, be, cudaMemcpyDeviceToHost, stream), "non-uva slot d2h k");
                bck(cudaMemcpyAsync(st.host_v_i8 + dst_off * be, stage_v_dev + static_cast<size_t>(h) * be, be, cudaMemcpyDeviceToHost, stream), "non-uva slot d2h v");
                bck(cudaMemcpyAsync(st.host_k_scale + dst_off * B, stage_sk_dev + static_cast<size_t>(h) * B, static_cast<size_t>(B) * sizeof(float), cudaMemcpyDeviceToHost, stream), "non-uva slot d2h sk");
                bck(cudaMemcpyAsync(st.host_v_scale + dst_off * B, stage_sv_dev + static_cast<size_t>(h) * B, static_cast<size_t>(B) * sizeof(float), cudaMemcpyDeviceToHost, stream), "non-uva slot d2h sv");
            }
            bck(cudaStreamSynchronize(stream), "non-uva slot sync");
        }
    }

    // Re-seed hot slab & page tables from host KV for `new_seq_len` (maintains zero-hole invariant).
    // If `preserve_sparse` is true, keeps already-resident sparse blocks in `[sink, elig_end)` when valid.
    // `preserve_open_tail_from_slot`: if >= 0 and `new_seq_len % B != 0`, preserves open-tail tokens
    // `[0, new_seq_len % B)` already sitting in `hot_k/v[preserve_open_tail_from_slot]`.
    void rebuild_hot_slab_for_len(int32_t l, int32_t new_seq_len, bool preserve_sparse,
                                  int32_t preserve_open_tail_from_slot, cudaStream_t stream,
                                  bool allow_diff_skip = false) {
        LayerState& st = layers[static_cast<size_t>(l)];
        const int32_t H = cfg.n_head_kv;
        const int32_t W = cfg.resident_blocks();
        const int32_t M = cfg.max_blocks();
        const int32_t B = cfg.block_size;
        const int32_t D = cfg.head_dim;
        const int32_t sink   = cfg.sink_blocks;
        const int32_t local  = cfg.local_blocks;
        const int32_t lstart = cfg.local_slot_start();
        const int32_t tslot  = cfg.tail_slot();
        const int32_t row_elems = H * D;

        const int32_t full_blks  = new_seq_len / B;
        const int32_t open_valid = new_seq_len % B;
        const int32_t n_blks     = (new_seq_len + B - 1) / B;
        const int32_t last_blk   = (new_seq_len > 0) ? ((new_seq_len - 1) / B) : -1;
        const int32_t target_tail_slot = (new_seq_len <= W * B) ? last_blk : tslot;
        const bool    is_q8_hot  = cfg.hot_is_q8();
        const int32_t row_scales = row_elems >> 5;

        // Fast zero-sync GPU path when UVA is active: zero cudaStreamSynchronize, zero D2H/H2D copies,
        // zero host allocations, and differential reseed skipping unchanged resident [0, lstart) slots.
        if (use_uva && st.old_g2c_tmp != nullptr && st.reseed_dirty != nullptr) {
            if (open_valid > 0 && preserve_open_tail_from_slot >= 0 && target_tail_slot >= 0 &&
                preserve_open_tail_from_slot != target_tail_slot) {
                const size_t n_h = static_cast<size_t>(open_valid) * static_cast<size_t>(row_elems);
                const size_t src_off = static_cast<size_t>(preserve_open_tail_from_slot) * static_cast<size_t>(B) * static_cast<size_t>(row_elems);
                const size_t dst_off = static_cast<size_t>(target_tail_slot) * static_cast<size_t>(B) * static_cast<size_t>(row_elems);
                if (is_q8_hot) {
                    const size_t n_s = static_cast<size_t>(open_valid) * static_cast<size_t>(row_scales);
                    const size_t sc_src_off = static_cast<size_t>(preserve_open_tail_from_slot) * static_cast<size_t>(B) * static_cast<size_t>(row_scales);
                    const size_t sc_dst_off = static_cast<size_t>(target_tail_slot) * static_cast<size_t>(B) * static_cast<size_t>(row_scales);
                    bck(cudaMemcpyAsync(st.hot_k_q8 + dst_off, st.hot_k_q8 + src_off, n_h, cudaMemcpyDeviceToDevice, stream), "move open tail k_q8");
                    bck(cudaMemcpyAsync(st.hot_v_q8 + dst_off, st.hot_v_q8 + src_off, n_h, cudaMemcpyDeviceToDevice, stream), "move open tail v_q8");
                    bck(cudaMemcpyAsync(st.hot_k_scale + sc_dst_off, st.hot_k_scale + sc_src_off, n_s * sizeof(half), cudaMemcpyDeviceToDevice, stream), "move open tail ks");
                    bck(cudaMemcpyAsync(st.hot_v_scale + sc_dst_off, st.hot_v_scale + sc_src_off, n_s * sizeof(half), cudaMemcpyDeviceToDevice, stream), "move open tail vs");
                } else {
                    bck(cudaMemcpyAsync(st.hot_k + dst_off, st.hot_k + src_off, n_h * sizeof(half), cudaMemcpyDeviceToDevice, stream), "move open tail k");
                    bck(cudaMemcpyAsync(st.hot_v + dst_off, st.hot_v + src_off, n_h * sizeof(half), cudaMemcpyDeviceToDevice, stream), "move open tail v");
                }
            }

            rebuild_page_table_uva_kernel<<<static_cast<unsigned>(H), 256, 0, stream>>>(
                st.gpu_to_cpu, st.cpu_to_gpu, st.last_selected_step,
                st.old_g2c_tmp, st.reseed_dirty,
                H, W, M, B, sink, local, lstart, tslot,
                st.seq_len, new_seq_len, st.step,
                preserve_sparse, allow_diff_skip);
            bck(cudaGetLastError(), "rebuild_page_table_uva_kernel");

            if (full_blks > 0) {
                const dim3 grid(static_cast<unsigned>(W), static_cast<unsigned>(H));
                const int8_t* ck  = cold_dk(st);
                const int8_t* cv  = cold_dv(st);
                const float*  csk = cold_dsk(st);
                const float*  csv = cold_dsv(st);
                const int32_t* bt = bt_arg(st);
                const int32_t  P  = bt_cap();
                if (cfg.host_quant == BasinHostQuant::kWhtInt4) {
                    auto run = [&](auto td) {
                        constexpr int DC = decltype(td)::value;
                        if (is_q8_hot) {
                            reseed_hot_from_host_wht4_q8_kernel<DC><<<grid, 256, 0, stream>>>(
                                ck, cv, csk, csv,
                                d_wht_signs, st.gpu_to_cpu, st.reseed_dirty,
                                st.hot_k_q8, st.hot_v_q8, st.hot_k_scale, st.hot_v_scale, H, M, W, B, full_blks, bt, P);
                        } else {
                            reseed_hot_from_host_wht4_kernel<DC><<<grid, 256, 0, stream>>>(
                                ck, cv, csk, csv,
                                d_wht_signs, st.gpu_to_cpu, st.reseed_dirty, st.hot_k, st.hot_v, H, M, W, B, full_blks, bt, P);
                        }
                    };
                    switch (D) {
                        case 64:  run(std::integral_constant<int, 64>{});  break;
                        case 128: run(std::integral_constant<int, 128>{}); break;
                        case 192: run(std::integral_constant<int, 192>{}); break;
                        case 256: run(std::integral_constant<int, 256>{}); break;
                        case 320: run(std::integral_constant<int, 320>{}); break;
                        case 512: run(std::integral_constant<int, 512>{}); break;
                        default: throw std::invalid_argument("BasinKV: unsupported WHT-INT4 head_dim");
                    }
                } else if (is_q8_hot) {
                    reseed_hot_from_host_int8_q8_kernel<<<grid, 256, 0, stream>>>(
                        ck, cv, csk, csv,
                        st.gpu_to_cpu, st.reseed_dirty,
                        st.hot_k_q8, st.hot_v_q8, st.hot_k_scale, st.hot_v_scale, H, M, W, B, D, full_blks, bt, P);
                } else {
                    reseed_hot_from_host_int8_kernel<<<grid, 256, 0, stream>>>(
                        ck, cv, csk, csv,
                        st.gpu_to_cpu, st.reseed_dirty, st.hot_k, st.hot_v, H, M, W, B, D, full_blks, bt, P);
                }
                if (S) S->touch_stream(stream);
                bck(cudaGetLastError(), "reseed_hot_from_host_kernel(uva)");
            }

            if (open_valid > 0 && target_tail_slot >= 0) {
                const int32_t rem = B - open_valid;
                if (rem > 0) {
                    const int64_t ztot = static_cast<int64_t>(rem) * row_elems;
                    if (is_q8_hot) {
                        zero_q8_rows_kernel<<<static_cast<unsigned>((ztot + 255) / 256), 256, 0, stream>>>(
                            st.hot_k_q8, st.hot_v_q8, st.hot_k_scale, st.hot_v_scale,
                            static_cast<int64_t>(target_tail_slot) * B + open_valid, rem, row_elems);
                        bck(cudaGetLastError(), "zero_q8_rows_kernel");
                    } else {
                        zero_f16_rows_kernel<<<static_cast<unsigned>((ztot + 255) / 256), 256, 0, stream>>>(
                            st.hot_k, st.hot_v, static_cast<int64_t>(target_tail_slot) * B + open_valid, rem, row_elems);
                        bck(cudaGetLastError(), "zero_f16_rows_kernel");
                    }
                }
            }

            if (st.tail_k_min != nullptr) {
                const int32_t valid_in_last = (new_seq_len == 0) ? 0 : (open_valid > 0 ? open_valid : B);
                const int32_t last_slot = (target_tail_slot >= 0) ? target_tail_slot : 0;
                const int64_t tot = static_cast<int64_t>(H) * D;
                if (is_q8_hot) {
                    recompute_tail_extrema_q8_kernel<<<static_cast<unsigned>((tot + 255) / 256), 256, 0, stream>>>(
                        st.hot_k_q8, st.hot_k_scale, st.tail_k_min, st.tail_k_max, H, B, D, last_slot, valid_in_last);
                } else {
                    recompute_tail_extrema_kernel<<<static_cast<unsigned>((tot + 255) / 256), 256, 0, stream>>>(
                        st.hot_k, st.tail_k_min, st.tail_k_max, H, B, D, last_slot, valid_in_last);
                }
                bck(cudaGetLastError(), "recompute_tail_extrema_kernel");
            }

            st.seq_len = new_seq_len;
            st.flushed_blks = full_blks;
            st.host_valid_rows = std::max(full_blks * B, std::min(st.host_valid_rows, new_seq_len));
            const long long eff = new_seq_len > 0
                ? ((new_seq_len - 1 < W * B) ? static_cast<long long>(new_seq_len - 1)
                                             : static_cast<long long>((W - 1) * B + ((new_seq_len - 1) % B)))
                : 0LL;
            set_scalars_kernel<<<1, 1, 0, stream>>>(st.d_seq_len, st.seq_len, st.d_step, st.step, st.d_eff_pos, eff);
            bck(cudaGetLastError(), "set_scalars_kernel(reseed_uva)");
            return;
        }

        // Read existing page table if preserving sparse hits across rollback/prefill
        std::vector<int32_t> old_g2c;
        if (preserve_sparse && new_seq_len > W * B) {
            old_g2c.resize(static_cast<size_t>(H) * static_cast<size_t>(W), -1);
            bck(cudaMemcpyAsync(old_g2c.data(), st.gpu_to_cpu, old_g2c.size() * sizeof(int32_t),
                                cudaMemcpyDeviceToHost, stream), "reseed read g2c");
            bck(cudaStreamSynchronize(stream), "reseed sync g2c");
        }

        std::vector<uint16_t> saved_tail_k, saved_tail_v;
        std::vector<int8_t>   saved_tail_k_q8, saved_tail_v_q8;
        std::vector<uint16_t> saved_tail_ks, saved_tail_vs;
        if (open_valid > 0 && preserve_open_tail_from_slot >= 0) {
            if (is_q8_hot) {
                const size_t n_c = static_cast<size_t>(open_valid) * static_cast<size_t>(row_elems);
                const size_t n_s = static_cast<size_t>(open_valid) * static_cast<size_t>(row_scales);
                saved_tail_k_q8.resize(n_c);
                saved_tail_v_q8.resize(n_c);
                saved_tail_ks.resize(n_s);
                saved_tail_vs.resize(n_s);
                const size_t src_off    = static_cast<size_t>(preserve_open_tail_from_slot) * static_cast<size_t>(B) * static_cast<size_t>(row_elems);
                const size_t sc_src_off = static_cast<size_t>(preserve_open_tail_from_slot) * static_cast<size_t>(B) * static_cast<size_t>(row_scales);
                bck(cudaMemcpyAsync(saved_tail_k_q8.data(), st.hot_k_q8 + src_off, n_c, cudaMemcpyDeviceToHost, stream), "save open tail k_q8");
                bck(cudaMemcpyAsync(saved_tail_v_q8.data(), st.hot_v_q8 + src_off, n_c, cudaMemcpyDeviceToHost, stream), "save open tail v_q8");
                bck(cudaMemcpyAsync(saved_tail_ks.data(), st.hot_k_scale + sc_src_off, n_s * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream), "save open tail ks");
                bck(cudaMemcpyAsync(saved_tail_vs.data(), st.hot_v_scale + sc_src_off, n_s * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream), "save open tail vs");
                bck(cudaStreamSynchronize(stream), "save open tail q8 sync");
            } else {
                const size_t n_h = static_cast<size_t>(open_valid) * static_cast<size_t>(row_elems);
                saved_tail_k.resize(n_h);
                saved_tail_v.resize(n_h);
                const size_t src_off = static_cast<size_t>(preserve_open_tail_from_slot) * static_cast<size_t>(B) * static_cast<size_t>(row_elems);
                bck(cudaMemcpyAsync(saved_tail_k.data(), st.hot_k + src_off, n_h * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream), "save open tail k");
                bck(cudaMemcpyAsync(saved_tail_v.data(), st.hot_v + src_off, n_h * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream), "save open tail v");
                bck(cudaStreamSynchronize(stream), "save open tail sync");
            }
        }

        std::vector<int32_t> g2c(static_cast<size_t>(H) * static_cast<size_t>(W), -1);
        std::vector<int32_t> c2g(static_cast<size_t>(H) * static_cast<size_t>(M), -1);
        std::vector<int64_t> lrs(static_cast<size_t>(H) * static_cast<size_t>(W), st.step);

        if (new_seq_len > 0) {
            if (new_seq_len <= W * B) {
                // Linear 1:1 mapping for short context (bit-identical to dense FP16!)
                for (int32_t h = 0; h < H; ++h) {
                    for (int32_t b = 0; b < n_blks; ++b) {
                        g2c[static_cast<size_t>(h) * W + b] = b;
                        c2g[static_cast<size_t>(h) * M + b] = b;
                    }
                }
            } else {
                // Sparse steady state: zero-hole canonical slot map
                //   [0, sink)          <- sink blocks 0..sink-1
                //   [lstart, W-1)      <- local ring: [last_blk - (local - 1) .. last_blk - 1]
                //   W - 1              <- last_blk (full if new_seq_len % B == 0, else open_valid rows)
                //   [sink, lstart)     <- preserved eligible sparse blocks + backfilled most-recent eligible blocks
                const int32_t ring_start_blk = last_blk - (local - 1);   // > sink + sparse - 1 >= sink
                for (int32_t h = 0; h < H; ++h) {
                    int32_t* g_row = g2c.data() + static_cast<size_t>(h) * W;
                    int32_t* c_row = c2g.data() + static_cast<size_t>(h) * M;
                    for (int32_t b = 0; b < sink; ++b) {
                        g_row[b] = b;
                        c_row[b] = b;
                    }
                    for (int32_t b = ring_start_blk; b < last_blk; ++b) {
                        int32_t rs = canonical_ring_slot(b, lstart, local);
                        g_row[rs] = b;
                        c_row[b]  = rs;
                    }
                    g_row[tslot]    = last_blk;
                    c_row[last_blk] = tslot;

                    // Preserve valid sparse slots first
                    if (!old_g2c.empty()) {
                        const int32_t* og = old_g2c.data() + static_cast<size_t>(h) * W;
                        for (int32_t s = sink; s < lstart; ++s) {
                            int32_t b = og[s];
                            if (b >= sink && b < ring_start_blk && c_row[b] < 0) {
                                g_row[s] = b;
                                c_row[b] = s;
                            }
                        }
                    }
                    // Backfill any unfilled sparse slots with most recent non-resident eligible blocks
                    int32_t cand = ring_start_blk - 1;
                    for (int32_t s = sink; s < lstart; ++s) {
                        if (g_row[s] >= 0) continue;
                        while (cand >= sink && c_row[cand] >= 0) --cand;
                        if (cand >= sink) {
                            g_row[s] = cand;
                            c_row[cand] = s;
                            --cand;
                        }
                    }
                }
            }
        }

        bck(cudaMemcpyAsync(st.gpu_to_cpu, g2c.data(), g2c.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream), "reseed g2c");
        bck(cudaMemcpyAsync(st.cpu_to_gpu, c2g.data(), c2g.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream), "reseed c2g");
        bck(cudaMemcpyAsync(st.last_selected_step, lrs.data(), lrs.size() * sizeof(int64_t), cudaMemcpyHostToDevice, stream), "reseed lrs");

        // Populate all resident full blocks from host KV
        if (full_blks > 0) {
            if (use_uva) {
                const dim3 grid(static_cast<unsigned>(W), static_cast<unsigned>(H));
                const int8_t* ck  = cold_dk(st);
                const int8_t* cv  = cold_dv(st);
                const float*  csk = cold_dsk(st);
                const float*  csv = cold_dsv(st);
                const int32_t* bt = bt_arg(st);
                const int32_t  P  = bt_cap();
                if (cfg.host_quant == BasinHostQuant::kWhtInt4) {
                    auto run = [&](auto td) {
                        constexpr int DC = decltype(td)::value;
                        if (is_q8_hot) {
                            reseed_hot_from_host_wht4_q8_kernel<DC><<<grid, 256, 0, stream>>>(
                                ck, cv, csk, csv,
                                d_wht_signs, st.gpu_to_cpu, nullptr,
                                st.hot_k_q8, st.hot_v_q8, st.hot_k_scale, st.hot_v_scale, H, M, W, B, full_blks, bt, P);
                        } else {
                            reseed_hot_from_host_wht4_kernel<DC><<<grid, 256, 0, stream>>>(
                                ck, cv, csk, csv,
                                d_wht_signs, st.gpu_to_cpu, nullptr, st.hot_k, st.hot_v, H, M, W, B, full_blks, bt, P);
                        }
                    };
                    switch (D) {
                        case 64:  run(std::integral_constant<int, 64>{});  break;
                        case 128: run(std::integral_constant<int, 128>{}); break;
                        case 192: run(std::integral_constant<int, 192>{}); break;
                        case 256: run(std::integral_constant<int, 256>{}); break;
                        case 320: run(std::integral_constant<int, 320>{}); break;
                        case 512: run(std::integral_constant<int, 512>{}); break;
                        default: throw std::invalid_argument("BasinKV: unsupported WHT-INT4 head_dim");
                    }
                } else if (is_q8_hot) {
                    reseed_hot_from_host_int8_q8_kernel<<<grid, 256, 0, stream>>>(
                        ck, cv, csk, csv,
                        st.gpu_to_cpu, nullptr,
                        st.hot_k_q8, st.hot_v_q8, st.hot_k_scale, st.hot_v_scale, H, M, W, B, D, full_blks, bt, P);
                } else {
                    reseed_hot_from_host_int8_kernel<<<grid, 256, 0, stream>>>(
                        ck, cv, csk, csv,
                        st.gpu_to_cpu, nullptr, st.hot_k, st.hot_v, H, M, W, B, D, full_blks, bt, P);
                }
                bck(cudaGetLastError(), "reseed_hot_from_host_kernel");
            } else {
                // Non-UVA: gather all resident full blocks via staging
                const size_t hd = static_cast<size_t>(cfg.host_kv_dim());
                const size_t be = static_cast<size_t>(B) * hd;
                std::vector<int8_t> pk, pv;
                std::vector<float> psk, psv;
                std::vector<int32_t> ph, ps;
                for (int32_t h = 0; h < H; ++h) {
                    for (int32_t s = 0; s < W; ++s) {
                        int32_t blk = g2c[static_cast<size_t>(h) * W + s];
                        if (blk < 0 || blk >= full_blks) continue;
                        const size_t idx = static_cast<size_t>(h) * M + static_cast<size_t>(blk);
                        const size_t cur = ph.size();
                        pk.resize((cur + 1) * be); pv.resize((cur + 1) * be);
                        psk.resize((cur + 1) * B); psv.resize((cur + 1) * B);
                        std::memcpy(pk.data() + cur * be, st.host_k_i8 + idx * be, be);
                        std::memcpy(pv.data() + cur * be, st.host_v_i8 + idx * be, be);
                        std::memcpy(psk.data() + cur * B, st.host_k_scale + idx * B, static_cast<size_t>(B) * sizeof(float));
                        std::memcpy(psv.data() + cur * B, st.host_v_scale + idx * B, static_cast<size_t>(B) * sizeof(float));
                        ph.push_back(h); ps.push_back(s);
                    }
                }
                const int32_t nv = static_cast<int32_t>(ph.size());
                for (int32_t off = 0; off < nv; off += stage_cap_blks) {
                    const int32_t m = std::min(nv - off, stage_cap_blks);
                    bck(cudaMemcpyAsync(stage_k_dev, pk.data() + static_cast<size_t>(off) * be, static_cast<size_t>(m) * be, cudaMemcpyHostToDevice, stream), "reseed stage k");
                    bck(cudaMemcpyAsync(stage_v_dev, pv.data() + static_cast<size_t>(off) * be, static_cast<size_t>(m) * be, cudaMemcpyHostToDevice, stream), "reseed stage v");
                    bck(cudaMemcpyAsync(stage_sk_dev, psk.data() + static_cast<size_t>(off) * B, static_cast<size_t>(m) * B * sizeof(float), cudaMemcpyHostToDevice, stream), "reseed stage sk");
                    bck(cudaMemcpyAsync(stage_sv_dev, psv.data() + static_cast<size_t>(off) * B, static_cast<size_t>(m) * B * sizeof(float), cudaMemcpyHostToDevice, stream), "reseed stage sv");
                    bck(cudaMemcpyAsync(stage_h_dev, ph.data() + off, static_cast<size_t>(m) * sizeof(int32_t), cudaMemcpyHostToDevice, stream), "reseed stage h");
                    bck(cudaMemcpyAsync(stage_s_dev, ps.data() + off, static_cast<size_t>(m) * sizeof(int32_t), cudaMemcpyHostToDevice, stream), "reseed stage s");
                    if (cfg.host_quant == BasinHostQuant::kWhtInt4) {
                        auto run = [&](auto td) {
                            constexpr int DC = decltype(td)::value;
                            if (is_q8_hot) {
                                staged_gather_wht4_q8_kernel<DC><<<static_cast<unsigned>(m), 256, 0, stream>>>(
                                    stage_k_dev, stage_v_dev, stage_sk_dev, stage_sv_dev, d_wht_signs,
                                    stage_h_dev, stage_s_dev, st.hot_k_q8, st.hot_v_q8,
                                    st.hot_k_scale, st.hot_v_scale, m, H, W, B);
                            } else {
                                staged_gather_wht4_kernel<DC><<<static_cast<unsigned>(m), 256, 0, stream>>>(
                                    stage_k_dev, stage_v_dev, stage_sk_dev, stage_sv_dev, d_wht_signs,
                                    stage_h_dev, stage_s_dev, st.hot_k, st.hot_v, m, H, W, B);
                            }
                        };
                        switch (D) {
                            case 64:  run(std::integral_constant<int, 64>{});  break;
                            case 128: run(std::integral_constant<int, 128>{}); break;
                            case 192: run(std::integral_constant<int, 192>{}); break;
                            case 256: run(std::integral_constant<int, 256>{}); break;
                            case 320: run(std::integral_constant<int, 320>{}); break;
                            case 512: run(std::integral_constant<int, 512>{}); break;
                            default: throw std::invalid_argument("BasinKV: unsupported WHT-INT4 head_dim");
                        }
                    } else if (is_q8_hot) {
                        staged_gather_int8_q8_kernel<<<static_cast<unsigned>(m), 256, 0, stream>>>(
                            stage_k_dev, stage_v_dev, stage_sk_dev, stage_sv_dev,
                            stage_h_dev, stage_s_dev, st.hot_k_q8, st.hot_v_q8,
                            st.hot_k_scale, st.hot_v_scale, m, H, W, B, D);
                    } else {
                        staged_gather_int8_kernel<<<static_cast<unsigned>(m), 256, 0, stream>>>(
                            stage_k_dev, stage_v_dev, stage_sk_dev, stage_sv_dev,
                            stage_h_dev, stage_s_dev, st.hot_k, st.hot_v, m, H, W, B, D);
                    }
                    bck(cudaGetLastError(), "reseed staged_gather");
                    bck(cudaStreamSynchronize(stream), "reseed stage sync");
                }
            }
        }

        // Restore unsealed open-tail tokens & zero unused remainder of target_tail_slot
        if (open_valid > 0 && target_tail_slot >= 0) {
            if (is_q8_hot) {
                if (!saved_tail_k_q8.empty()) {
                    const size_t dst_off    = static_cast<size_t>(target_tail_slot) * static_cast<size_t>(B) * static_cast<size_t>(row_elems);
                    const size_t sc_dst_off = static_cast<size_t>(target_tail_slot) * static_cast<size_t>(B) * static_cast<size_t>(row_scales);
                    bck(cudaMemcpyAsync(st.hot_k_q8 + dst_off, saved_tail_k_q8.data(), saved_tail_k_q8.size(), cudaMemcpyHostToDevice, stream), "restore tail k_q8");
                    bck(cudaMemcpyAsync(st.hot_v_q8 + dst_off, saved_tail_v_q8.data(), saved_tail_v_q8.size(), cudaMemcpyHostToDevice, stream), "restore tail v_q8");
                    bck(cudaMemcpyAsync(st.hot_k_scale + sc_dst_off, saved_tail_ks.data(), saved_tail_ks.size() * sizeof(uint16_t), cudaMemcpyHostToDevice, stream), "restore tail ks");
                    bck(cudaMemcpyAsync(st.hot_v_scale + sc_dst_off, saved_tail_vs.data(), saved_tail_vs.size() * sizeof(uint16_t), cudaMemcpyHostToDevice, stream), "restore tail vs");
                    bck(cudaStreamSynchronize(stream), "restore tail q8 sync");
                }
                const int32_t rem = B - open_valid;
                if (rem > 0) {
                    const int64_t ztot = static_cast<int64_t>(rem) * row_elems;
                    zero_q8_rows_kernel<<<static_cast<unsigned>((ztot + 255) / 256), 256, 0, stream>>>(
                        st.hot_k_q8, st.hot_v_q8, st.hot_k_scale, st.hot_v_scale,
                        static_cast<int64_t>(target_tail_slot) * B + open_valid, rem, row_elems);
                    bck(cudaGetLastError(), "zero_q8_rows_kernel");
                }
            } else {
                if (!saved_tail_k.empty()) {
                    const size_t dst_off = static_cast<size_t>(target_tail_slot) * static_cast<size_t>(B) * static_cast<size_t>(row_elems);
                    bck(cudaMemcpyAsync(st.hot_k + dst_off, saved_tail_k.data(), saved_tail_k.size() * sizeof(uint16_t), cudaMemcpyHostToDevice, stream), "restore tail k");
                    bck(cudaMemcpyAsync(st.hot_v + dst_off, saved_tail_v.data(), saved_tail_v.size() * sizeof(uint16_t), cudaMemcpyHostToDevice, stream), "restore tail v");
                }
                const int32_t rem = B - open_valid;
                if (rem > 0) {
                    const int64_t ztot = static_cast<int64_t>(rem) * row_elems;
                    zero_f16_rows_kernel<<<static_cast<unsigned>((ztot + 255) / 256), 256, 0, stream>>>(
                        st.hot_k, st.hot_v, static_cast<int64_t>(target_tail_slot) * B + open_valid, rem, row_elems);
                    bck(cudaGetLastError(), "zero_f16_rows_kernel");
                }
            }
        }

        // Recompute exact FP32 tail_k_min/max for Quest mode on the active last slot
        if (st.tail_k_min != nullptr) {
            const int32_t valid_in_last = (new_seq_len == 0) ? 0 : (open_valid > 0 ? open_valid : B);
            const int32_t last_slot = (target_tail_slot >= 0) ? target_tail_slot : 0;
            const int64_t tot = static_cast<int64_t>(H) * D;
            if (is_q8_hot) {
                recompute_tail_extrema_q8_kernel<<<static_cast<unsigned>((tot + 255) / 256), 256, 0, stream>>>(
                    st.hot_k_q8, st.hot_k_scale, st.tail_k_min, st.tail_k_max, H, B, D, last_slot, valid_in_last);
            } else {
                recompute_tail_extrema_kernel<<<static_cast<unsigned>((tot + 255) / 256), 256, 0, stream>>>(
                    st.hot_k, st.tail_k_min, st.tail_k_max, H, B, D, last_slot, valid_in_last);
            }
            bck(cudaGetLastError(), "recompute_tail_extrema_kernel");
        }

        st.seq_len = new_seq_len;
        st.flushed_blks = full_blks;
        st.host_valid_rows = std::max(full_blks * B, std::min(st.host_valid_rows, new_seq_len));
        const long long eff = new_seq_len > 0
            ? ((new_seq_len - 1 < W * B) ? static_cast<long long>(new_seq_len - 1)
                                         : static_cast<long long>((W - 1) * B + ((new_seq_len - 1) % B)))
            : 0LL;
        set_scalars_kernel<<<1, 1, 0, stream>>>(st.d_seq_len, st.seq_len, st.d_step, st.step, st.d_eff_pos, eff);
        bck(cudaGetLastError(), "set_scalars_kernel(reseed)");
    }

    void launch_materialize_raw(const int8_t* ck, const int8_t* cv, const float* csk, const float* csv,
                                const half* hot_k, const half* hot_v,
                                half* dst_k, half* dst_v,
                                int32_t M_stride, int32_t row0, int32_t count,
                                int32_t flushed_rows, int32_t tail_slot, cudaStream_t ms,
                                const int32_t* bt = nullptr, int32_t P = 0) {
        const int32_t H = cfg.n_head_kv;
        const int32_t B = cfg.block_size;
        const int32_t D = cfg.head_dim;
        if (cfg.host_quant == BasinHostQuant::kWhtInt4) {
            const int64_t items = static_cast<int64_t>(count) * H;
            const unsigned grid = static_cast<unsigned>((items + 7) / 8);
            auto run = [&](auto td) {
                constexpr int DC = decltype(td)::value;
                materialize_range_wht4_kernel<DC><<<grid, 256, 0, ms>>>(
                    ck, cv, csk, csv, d_wht_signs,
                    hot_k, hot_v, dst_k, dst_v,
                    H, M_stride, B, row0, count, flushed_rows, tail_slot, bt, P);
            };
            switch (D) {
                case 64:  run(std::integral_constant<int, 64>{});  break;
                case 128: run(std::integral_constant<int, 128>{}); break;
                case 192: run(std::integral_constant<int, 192>{}); break;
                case 256: run(std::integral_constant<int, 256>{}); break;
                case 320: run(std::integral_constant<int, 320>{}); break;
                case 512: run(std::integral_constant<int, 512>{}); break;
                default: throw std::invalid_argument("BasinKV: unsupported WHT-INT4 head_dim");
            }
        } else {
            const dim3 grid(static_cast<unsigned>(count), static_cast<unsigned>(H));
            materialize_range_int8_kernel<<<grid, 128, 0, ms>>>(
                ck, cv, csk, csv,
                hot_k, hot_v, dst_k, dst_v,
                H, M_stride, B, D, row0, count, flushed_rows, tail_slot, bt, P);
        }
        bck(cudaGetLastError(), "materialize_range_kernel");
    }

    void launch_materialize_raw_q8(const int8_t* ck, const int8_t* cv, const float* csk, const float* csv,
                                   const int8_t* hot_k_q8, const int8_t* hot_v_q8,
                                   const half* hot_k_scale, const half* hot_v_scale,
                                   half* dst_k, half* dst_v,
                                   int32_t M_stride, int32_t row0, int32_t count,
                                   int32_t flushed_rows, int32_t tail_slot, cudaStream_t ms,
                                   const int32_t* bt = nullptr, int32_t P = 0) {
        const int32_t H = cfg.n_head_kv;
        const int32_t B = cfg.block_size;
        const int32_t D = cfg.head_dim;
        if (cfg.host_quant == BasinHostQuant::kWhtInt4) {
            const int64_t items = static_cast<int64_t>(count) * H;
            const unsigned grid = static_cast<unsigned>((items + 7) / 8);
            auto run = [&](auto td) {
                constexpr int DC = decltype(td)::value;
                materialize_range_wht4_q8_kernel<DC><<<grid, 256, 0, ms>>>(
                    ck, cv, csk, csv, d_wht_signs,
                    hot_k_q8, hot_v_q8, hot_k_scale, hot_v_scale, dst_k, dst_v,
                    H, M_stride, B, row0, count, flushed_rows, tail_slot, bt, P);
            };
            switch (D) {
                case 64:  run(std::integral_constant<int, 64>{});  break;
                case 128: run(std::integral_constant<int, 128>{}); break;
                case 192: run(std::integral_constant<int, 192>{}); break;
                case 256: run(std::integral_constant<int, 256>{}); break;
                case 320: run(std::integral_constant<int, 320>{}); break;
                case 512: run(std::integral_constant<int, 512>{}); break;
                default: throw std::invalid_argument("BasinKV: unsupported WHT-INT4 head_dim");
            }
        } else {
            const dim3 grid(static_cast<unsigned>(count), static_cast<unsigned>(H));
            materialize_range_int8_q8_kernel<<<grid, 128, 0, ms>>>(
                ck, cv, csk, csv,
                hot_k_q8, hot_v_q8, hot_k_scale, hot_v_scale, dst_k, dst_v,
                H, M_stride, B, D, row0, count, flushed_rows, tail_slot, bt, P);
        }
        bck(cudaGetLastError(), "materialize_range_q8_kernel");
    }

    void materialize_from_host_to_hot_q8(LayerState& st, int32_t row0, int32_t count,
                                         int64_t dst_hot_row0, cudaStream_t ms) {
        if (count <= 0) return;
        const int32_t row_elems = cfg.n_head_kv * cfg.head_dim;
        const size_t  row_bytes = static_cast<size_t>(row_elems) * sizeof(half);
        const int32_t chunk_cap = std::min<int32_t>(count, 2048);
        half *tmp_k = nullptr, *tmp_v = nullptr;
        try {
            bck(cudaMalloc(&tmp_k, static_cast<size_t>(chunk_cap) * row_bytes), "mat_host_q8 tmp_k");
            bck(cudaMalloc(&tmp_v, static_cast<size_t>(chunk_cap) * row_bytes), "mat_host_q8 tmp_v");
            for (int32_t off = 0; off < count; off += chunk_cap) {
                const int32_t m = std::min(count - off, chunk_cap);
                materialize_from_host_f16(st, row0 + off, m, tmp_k, tmp_v, ms);
                const int64_t total_groups = static_cast<int64_t>(m) * (row_elems >> 5);
                copy_to_q8_rows_kernel<half><<<static_cast<unsigned>((total_groups + 7) / 8), 256, 0, ms>>>(
                    tmp_k, tmp_v, st.hot_k_q8, st.hot_v_q8, st.hot_k_scale, st.hot_v_scale,
                    0, dst_hot_row0 + off, m, row_elems);
                bck(cudaGetLastError(), "copy_to_q8_rows_kernel<half>");
                bck(cudaStreamSynchronize(ms), "mat_host_q8 sync");
            }
        } catch (...) {
            (void) cudaStreamSynchronize(ms);
            if (tmp_v) (void) cudaFree(tmp_v);
            if (tmp_k) (void) cudaFree(tmp_k);
            throw;
        }
        (void) cudaFree(tmp_v);
        (void) cudaFree(tmp_k);
    }

    // Dequantize [row0, row0 + count) unconditionally from st.host_* (never reads st.hot_*).
    void materialize_from_host_f16(const LayerState& st, int32_t row0, int32_t count,
                                   half* dst_k_f16, half* dst_v_f16, cudaStream_t ms) {
        if (count <= 0) return;
        const int32_t H = cfg.n_head_kv;
        const int32_t M = cfg.max_blocks();
        const int32_t B = cfg.block_size;
        const int32_t D = cfg.head_dim;
        if (use_uva) {
            if (S) S->touch_stream(ms);
            launch_materialize_raw(cold_dk(st), cold_dv(st), cold_dsk(st), cold_dsv(st),
                                   nullptr, nullptr, dst_k_f16, dst_v_f16,
                                   M, row0, count, row0 + count, 0, ms, bt_arg(st), bt_cap());
        } else {
            const int32_t row_end = row0 + count;
            const int32_t b0 = row0 / B;
            const int32_t b1 = (row_end + B - 1) / B;
            const size_t  hd = static_cast<size_t>(cfg.host_kv_dim());
            const size_t  be = static_cast<size_t>(B) * hd;
            const int32_t max_tile = std::max<int32_t>(1, stage_cap_blks / H);
            for (int32_t blk = b0; blk < b1; blk += max_tile) {
                const int32_t nb = std::min(b1 - blk, max_tile);
                for (int32_t h = 0; h < H; ++h) {
                    const size_t src_off = static_cast<size_t>(h) * static_cast<size_t>(M) + static_cast<size_t>(blk);
                    const size_t dst_off = static_cast<size_t>(h) * static_cast<size_t>(nb);
                    bck(cudaMemcpyAsync(stage_k_dev + dst_off * be, st.host_k_i8 + src_off * be,
                                        static_cast<size_t>(nb) * be, cudaMemcpyHostToDevice, ms), "non-uva mat_host k");
                    bck(cudaMemcpyAsync(stage_v_dev + dst_off * be, st.host_v_i8 + src_off * be,
                                        static_cast<size_t>(nb) * be, cudaMemcpyHostToDevice, ms), "non-uva mat_host v");
                    bck(cudaMemcpyAsync(stage_sk_dev + dst_off * B, st.host_k_scale + src_off * B,
                                        static_cast<size_t>(nb) * B * sizeof(float), cudaMemcpyHostToDevice, ms), "non-uva mat_host sk");
                    bck(cudaMemcpyAsync(stage_sv_dev + dst_off * B, st.host_v_scale + src_off * B,
                                        static_cast<size_t>(nb) * B * sizeof(float), cudaMemcpyHostToDevice, ms), "non-uva mat_host sv");
                }
                const int32_t tr0 = std::max(row0, blk * B);
                const int32_t tr1 = std::min(row_end, (blk + nb) * B);
                const int32_t tc  = tr1 - tr0;
                const int32_t local_row0  = tr0 - blk * B;
                const int64_t dst_row_off = static_cast<int64_t>(tr0 - row0) * H * D;
                launch_materialize_raw(stage_k_dev, stage_v_dev, stage_sk_dev, stage_sv_dev,
                                       nullptr, nullptr,
                                       dst_k_f16 + dst_row_off, dst_v_f16 + dst_row_off,
                                       nb, local_row0, tc, nb * B, 0, ms);
                bck(cudaStreamSynchronize(ms), "non-uva mat_host sync");
            }
        }
    }
};

bool basinkv_gpu_available() noexcept { return true; }

BasinKvPool::BasinKvPool() : impl_(std::make_unique<Impl>()) {}
BasinKvPool::~BasinKvPool() {
    try { destroy(); } catch (...) {}
}

void BasinKvPool::init(const BasinKvConfig& cfg) { init(cfg, nullptr); }

void BasinKvPool::init(const BasinKvConfig& cfg, std::shared_ptr<BasinKvBlockStore> store) {
    destroy();
    basinkv_validate_config(cfg);
    ScopedDevice dev(cfg.device_id);
    if (store) {
        const BasinKvConfig& g = store->impl()->geom;
        if (cfg.disable_uva)
            throw std::invalid_argument("BasinKV: the paged cold-block pool needs unified memory (disable_uva is not supported)");
        // H2: Validate full snapshot-compatible layout (cold geometry, exact max_seq_len, effective
        // RoPE dim, hot window, hot quant, index mode, summary layout, and WHT seed) so CoW snapshots
        // captured by one pool can safely mount into another.
        if (g.n_layers != cfg.n_layers || g.n_head_kv != cfg.n_head_kv || g.head_dim != cfg.head_dim ||
            g.effective_rope_dim() != cfg.effective_rope_dim() ||
            g.block_size != cfg.block_size || g.host_quant != cfg.host_quant ||
            g.hot_quant != cfg.hot_quant || g.index_mode != cfg.index_mode ||
            g.resident_blocks() != cfg.resident_blocks() || g.sink_blocks != cfg.sink_blocks ||
            g.sparse_blocks != cfg.sparse_blocks || g.local_blocks != cfg.local_blocks ||
            g.max_seq_len != cfg.max_seq_len || g.max_blocks() != cfg.max_blocks() ||
            g.summary_first_layer != cfg.summary_first_layer ||
            g.wht_seed != cfg.wht_seed || g.device_id != cfg.device_id)
            throw std::invalid_argument("BasinKV: pool geometry does not match its paged block store");
    }

    impl_->cfg = cfg;
    const int32_t L  = cfg.n_layers;
    const int32_t Hq = cfg.n_head_q;
    const int32_t Hk = cfg.n_head_kv;
    const int32_t D  = cfg.head_dim;
    const int32_t B  = cfg.block_size;
    const int32_t W  = cfg.resident_blocks();
    const int32_t M  = cfg.max_blocks();
    const int32_t C  = cfg.transfer_cap;
    const int32_t plan_cap = std::max<int32_t>(C, kMaxTransferCap);
    const int32_t hd = cfg.host_kv_dim();

    // Probe UVA capability
    cudaDeviceProp prop{};
    bck(cudaGetDeviceProperties(&prop, cfg.device_id), "cudaGetDeviceProperties");
    const bool paged = static_cast<bool>(store);
    if (paged && prop.canMapHostMemory == 0)
        throw std::runtime_error("BasinKV: paged cold-block pool requires UVA mapped host memory (canMapHostMemory=0)");
    impl_->use_uva = (!cfg.disable_uva) && (prop.canMapHostMemory != 0);

    try {
        bck(cudaStreamCreateWithFlags(&impl_->bg_stream, cudaStreamNonBlocking), "bg_stream");
        bck(cudaEventCreateWithFlags(&impl_->capture_join_event, cudaEventDisableTiming), "capture_join_event");
        if (paged) {
            impl_->store = std::move(store);
            impl_->S = impl_->store->impl();
            impl_->h_oom = 0;
            impl_->h_oom_ack = 0;
            bck(cudaMalloc(&impl_->d_oom, sizeof(uint32_t)), "paged pool oom");
            bck(cudaMemset(impl_->d_oom, 0, sizeof(uint32_t)), "zero paged pool oom");
            bck(cudaHostAlloc(&impl_->h_oom_stage, sizeof(uint32_t), cudaHostAllocPortable), "paged pool oom stage");
            *impl_->h_oom_stage = 0;
            impl_->S->pools.push_back(
                {this, impl_->d_oom, impl_->h_oom_stage, &impl_->h_oom_ack, &impl_->h_oom, &impl_->seq_tag,
                 impl_->bg_stream, &impl_->layers});
        }
        bck(cudaMalloc(&impl_->shared_scores, static_cast<size_t>(Hk) * M * sizeof(float)), "shared_scores");

        if (cfg.index_mode == BasinIndexMode::kSphereInt4 || cfg.host_quant == BasinHostQuant::kWhtInt4) {
            basinkv_generate_wht_signs(D, cfg.wht_seed, impl_->h_wht_signs);
            bck(cudaMalloc(&impl_->d_wht_signs, static_cast<size_t>(D) * sizeof(float)), "d_wht_signs");
            bck(cudaMemcpy(impl_->d_wht_signs, impl_->h_wht_signs.data(), static_cast<size_t>(D) * sizeof(float),
                           cudaMemcpyHostToDevice), "upload d_wht_signs");
        }

        bck(cudaMallocHost(&impl_->h_sync_seq_len, static_cast<size_t>(L) * sizeof(int32_t)), "h_sync_seq_len");
        bck(cudaMallocHost(&impl_->h_sync_step, static_cast<size_t>(L) * sizeof(int64_t)), "h_sync_step");
        impl_->layers.resize(static_cast<size_t>(L));
        const bool   is_q8_hot    = cfg.hot_is_q8();
        const size_t hot_bytes    = static_cast<size_t>(W) * B * Hk * D * sizeof(half);
        const size_t hot_q8_bytes = static_cast<size_t>(W) * B * Hk * D * sizeof(int8_t);
        const size_t hot_sc_bytes = static_cast<size_t>(W) * B * Hk * (D / 32) * sizeof(half);
        const size_t host_kv_bytes = static_cast<size_t>(Hk) * M * B * static_cast<size_t>(hd);
        const size_t host_sc_bytes = static_cast<size_t>(Hk) * M * B * sizeof(float);

        for (int32_t l = 0; l < L; ++l) {
            LayerState& st = impl_->layers[static_cast<size_t>(l)];
            if (is_q8_hot) {
                bck(cudaMalloc(&st.hot_k_q8, hot_q8_bytes), "hot_k_q8");
                bck(cudaMalloc(&st.hot_v_q8, hot_q8_bytes), "hot_v_q8");
                bck(cudaMalloc(&st.hot_k_scale, hot_sc_bytes), "hot_k_scale");
                bck(cudaMalloc(&st.hot_v_scale, hot_sc_bytes), "hot_v_scale");
                bck(cudaMemset(st.hot_k_q8, 0, hot_q8_bytes), "zero hot_k_q8");
                bck(cudaMemset(st.hot_v_q8, 0, hot_q8_bytes), "zero hot_v_q8");
                bck(cudaMemset(st.hot_k_scale, 0, hot_sc_bytes), "zero hot_k_scale");
                bck(cudaMemset(st.hot_v_scale, 0, hot_sc_bytes), "zero hot_v_scale");
            } else {
                bck(cudaMalloc(&st.hot_k, hot_bytes), "hot_k");
                bck(cudaMalloc(&st.hot_v, hot_bytes), "hot_v");
                bck(cudaMemset(st.hot_k, 0, hot_bytes), "zero hot_k");
                bck(cudaMemset(st.hot_v, 0, hot_bytes), "zero hot_v");
            }

            if (paged) {
                const size_t bt_bytes = static_cast<size_t>(M) * sizeof(int32_t);
                bck(cudaMalloc(&st.d_block_table, bt_bytes), "d_block_table");
                bck(cudaMallocHost(&st.h_block_table, bt_bytes), "h_block_table");
                std::fill_n(st.h_block_table, static_cast<size_t>(M), -1);
                bck(cudaMemcpy(st.d_block_table, st.h_block_table, bt_bytes, cudaMemcpyHostToDevice), "init d_block_table");
                st.gpu_bt_dirty = false;
                bck(cudaMalloc(&st.stg_k, impl_->S->blk_codes), "stg_k");
                bck(cudaMalloc(&st.stg_v, impl_->S->blk_codes), "stg_v");
                bck(cudaMalloc(&st.stg_sk, impl_->S->blk_scales * sizeof(float)), "stg_sk");
                bck(cudaMalloc(&st.stg_sv, impl_->S->blk_scales * sizeof(float)), "stg_sv");
                bck(cudaEventCreateWithFlags(&st.commit_event, cudaEventDisableTiming), "commit_event");
                st.commit_armed = false;
                st.commit_in_graph = false;
            } else if (impl_->use_uva) {
                // Allocate pinned host KV tier; fall back cleanly to non-UVA if mapped host alloc fails
                const unsigned flags = cudaHostAllocMapped | cudaHostAllocPortable;
                cudaError_t ek = cudaHostAlloc(&st.host_k_i8, host_kv_bytes, flags);
                cudaError_t ev = (ek == cudaSuccess) ? cudaHostAlloc(&st.host_v_i8, host_kv_bytes, flags) : ek;
                cudaError_t esk = (ev == cudaSuccess) ? cudaHostAlloc(&st.host_k_scale, host_sc_bytes, flags) : ev;
                cudaError_t esv = (esk == cudaSuccess) ? cudaHostAlloc(&st.host_v_scale, host_sc_bytes, flags) : esk;
                if (esv == cudaSuccess) {
                    void *pk = nullptr, *pv = nullptr, *psk = nullptr, *psv = nullptr;
                    ek  = cudaHostGetDevicePointer(&pk, st.host_k_i8, 0);
                    ev  = (ek == cudaSuccess) ? cudaHostGetDevicePointer(&pv, st.host_v_i8, 0) : ek;
                    esk = (ev == cudaSuccess) ? cudaHostGetDevicePointer(&psk, st.host_k_scale, 0) : ev;
                    esv = (esk == cudaSuccess) ? cudaHostGetDevicePointer(&psv, st.host_v_scale, 0) : esk;
                    if (esv == cudaSuccess) {
                        st.dev_host_k_i8 = static_cast<decltype(st.dev_host_k_i8)>(pk);
                        st.dev_host_v_i8 = static_cast<decltype(st.dev_host_v_i8)>(pv);
                        st.dev_host_sk   = static_cast<decltype(st.dev_host_sk)>(psk);
                        st.dev_host_sv   = static_cast<decltype(st.dev_host_sv)>(psv);
                    }
                }
                if (esv != cudaSuccess) {
                    cudaGetLastError();
                    // Fall back to non-UVA across all layers
                    if (st.host_k_i8) { cudaFreeHost(st.host_k_i8); st.host_k_i8 = nullptr; }
                    if (st.host_v_i8) { cudaFreeHost(st.host_v_i8); st.host_v_i8 = nullptr; }
                    if (st.host_k_scale) { cudaFreeHost(st.host_k_scale); st.host_k_scale = nullptr; }
                    if (st.host_v_scale) { cudaFreeHost(st.host_v_scale); st.host_v_scale = nullptr; }
                    st.dev_host_k_i8 = st.dev_host_v_i8 = nullptr;
                    st.dev_host_sk = st.dev_host_sv = nullptr;
                    impl_->use_uva = false;
                }
            }
            if (!paged && !st.host_k_i8) {
                bck(cudaMallocHost(&st.host_k_i8, host_kv_bytes), "host_k_i8");
                bck(cudaMallocHost(&st.host_v_i8, host_kv_bytes), "host_v_i8");
                bck(cudaMallocHost(&st.host_k_scale, host_sc_bytes), "host_k_scale");
                bck(cudaMallocHost(&st.host_v_scale, host_sc_bytes), "host_v_scale");
            }

            // Block summary index: kept only for layers that seal and score with it. Layers below
            // `summary_first_layer` are scored externally (--basinkv-qsa trunk) and never read it, so
            // their seal kernels see null and skip the write. ~16 MiB/layer at 256K context.
            if (cfg.layer_has_summary(l)) {
                if (cfg.index_mode == BasinIndexMode::kSphereInt4) {
                    bck(cudaMalloc(&st.sphere_packed, static_cast<size_t>(Hk) * M * (D / 2)), "sphere_packed");
                    bck(cudaMalloc(&st.sphere_scale,  static_cast<size_t>(Hk) * M * sizeof(float)), "sphere_scale");
                    bck(cudaMalloc(&st.sphere_radii,  static_cast<size_t>(Hk) * M * 2 * sizeof(half)), "sphere_radii");
                } else {
                    bck(cudaMalloc(&st.idx_k_min,  static_cast<size_t>(Hk) * M * D), "idx_k_min");
                    bck(cudaMalloc(&st.idx_k_max,  static_cast<size_t>(Hk) * M * D), "idx_k_max");
                    bck(cudaMalloc(&st.idx_smin,   static_cast<size_t>(Hk) * M * sizeof(float)), "idx_smin");
                    bck(cudaMalloc(&st.idx_smax,   static_cast<size_t>(Hk) * M * sizeof(float)), "idx_smax");
                    bck(cudaMalloc(&st.tail_k_min, static_cast<size_t>(Hk) * D * sizeof(float)), "tail_k_min");
                    bck(cudaMalloc(&st.tail_k_max, static_cast<size_t>(Hk) * D * sizeof(float)), "tail_k_max");
                }
            }

            bck(cudaMalloc(&st.d_seq_len, sizeof(int32_t)), "d_seq_len");
            bck(cudaMalloc(&st.d_step,    sizeof(int64_t)), "d_step");
            bck(cudaMalloc(&st.d_eff_pos, sizeof(long long)), "d_eff_pos");

            bck(cudaMalloc(&st.gpu_to_cpu,         static_cast<size_t>(Hk) * W * sizeof(int32_t)), "gpu_to_cpu");
            bck(cudaMalloc(&st.cpu_to_gpu,         static_cast<size_t>(Hk) * M * sizeof(int32_t)), "cpu_to_gpu");
            bck(cudaMalloc(&st.last_selected_step, static_cast<size_t>(Hk) * W * sizeof(int64_t)), "last_selected_step");
            if (impl_->use_uva) {
                bck(cudaMalloc(&st.old_g2c_tmp,  static_cast<size_t>(Hk) * W * sizeof(int32_t)), "old_g2c_tmp");
                bck(cudaMalloc(&st.reseed_dirty, static_cast<size_t>(Hk) * W * sizeof(uint8_t)), "reseed_dirty");
            }
            bck(cudaMalloc(&st.src_cpu_blocks,     static_cast<size_t>(Hk) * plan_cap * sizeof(int32_t)), "src_cpu_blocks");
            bck(cudaMalloc(&st.dst_gpu_slots,      static_cast<size_t>(Hk) * plan_cap * sizeof(int32_t)), "dst_gpu_slots");
            bck(cudaMalloc(&st.admit_valid,        static_cast<size_t>(Hk) * plan_cap * sizeof(uint8_t)), "admit_valid");
            bck(cudaMalloc(&st.admitted_counter,   sizeof(uint64_t)), "admitted_counter");
            bck(cudaMalloc(&st.q_staging,          static_cast<size_t>(Hq) * D * sizeof(float)), "q_staging");
            if (cfg.external_scores) {
                bck(cudaMalloc(&st.ext_scores, static_cast<size_t>(Hk) * M * sizeof(float)), "ext_scores");
            }

            bck(cudaEventCreateWithFlags(&st.q_ready_event, cudaEventDisableTiming), "q_ready_event");
            bck(cudaEventCreateWithFlags(&st.ready_event,   cudaEventDisableTiming), "ready_event");
        }

        if (!impl_->use_uva) {
            impl_->stage_cap_blks = std::max<int32_t>(Hk * plan_cap, Hk * std::min<int32_t>(kPrefillTile, M));
            const size_t cap = static_cast<size_t>(impl_->stage_cap_blks);
            bck(cudaMalloc(&impl_->stage_k_dev,  cap * B * static_cast<size_t>(hd)), "stage_k_dev");
            bck(cudaMalloc(&impl_->stage_v_dev,  cap * B * static_cast<size_t>(hd)), "stage_v_dev");
            bck(cudaMalloc(&impl_->stage_sk_dev, cap * B * sizeof(float)), "stage_sk_dev");
            bck(cudaMalloc(&impl_->stage_sv_dev, cap * B * sizeof(float)), "stage_sv_dev");
            bck(cudaMalloc(&impl_->stage_h_dev,  cap * sizeof(int32_t)), "stage_h_dev");
            bck(cudaMalloc(&impl_->stage_s_dev,  cap * sizeof(int32_t)), "stage_s_dev");
        }

        impl_->initialized = true;
        reset_all(nullptr);
        bck(cudaDeviceSynchronize(), "BasinKV init sync");
    } catch (...) {
        destroy();
        throw;
    }
}

void BasinKvPool::destroy() {
    if (!impl_) return;
    const bool has_gpu_res = impl_->initialized || impl_->S || impl_->bg_stream || !impl_->layers.empty() || impl_->d_oom;
    int prev_dev = -1;
    bool switched_dev = false;
    if (has_gpu_res && impl_->cfg.device_id >= 0) {
        if (cudaGetDevice(&prev_dev) == cudaSuccess && prev_dev != impl_->cfg.device_id) {
            if (cudaSetDevice(impl_->cfg.device_id) == cudaSuccess) switched_dev = true;
        }
    }
    if (impl_->S) {
        (void) cudaDeviceSynchronize();
        // Return this sequence's block references to the shared store (it outlives the pool).
        BasinKvBlockStore::Impl* S = impl_->S;
        S->pull_meta_no_throw();
        S->settle_after_sync();
        for (auto& st : impl_->layers) {
            if (!st.h_block_table) continue;
            for (int32_t b = 0; b < impl_->cfg.max_blocks(); ++b) {
                S->decref_no_throw(st.h_block_table[b]);
                st.h_block_table[b] = -1;
            }
            st.gpu_bt_dirty = false;
        }
        S->push_meta_no_throw();
        S->pools.erase(std::remove_if(S->pools.begin(), S->pools.end(),
                                      [this](const BasinKvBlockStore::Impl::PoolRef& r) { return r.pool == this; }),
                       S->pools.end());
    } else if (impl_->bg_stream) {
        (void) cudaStreamSynchronize(impl_->bg_stream);
    }
    if (impl_->d_oom) cudaFree(impl_->d_oom);
    impl_->d_oom = nullptr;
    if (impl_->h_oom_stage) cudaFreeHost(impl_->h_oom_stage);
    impl_->h_oom_stage = nullptr;
    impl_->h_oom_ack = 0;
    impl_->h_oom = 0;
    for (auto& st : impl_->layers) {
        if (st.d_block_table) cudaFree(st.d_block_table);
        if (st.h_block_table) cudaFreeHost(st.h_block_table);
        if (st.stg_k) cudaFree(st.stg_k);
        if (st.stg_v) cudaFree(st.stg_v);
        if (st.stg_sk) cudaFree(st.stg_sk);
        if (st.stg_sv) cudaFree(st.stg_sv);
        if (st.hot_k) cudaFree(st.hot_k);
        if (st.hot_v) cudaFree(st.hot_v);
        if (st.hot_k_q8) cudaFree(st.hot_k_q8);
        if (st.hot_v_q8) cudaFree(st.hot_v_q8);
        if (st.hot_k_scale) cudaFree(st.hot_k_scale);
        if (st.hot_v_scale) cudaFree(st.hot_v_scale);
        if (st.host_k_i8) cudaFreeHost(st.host_k_i8);
        if (st.host_v_i8) cudaFreeHost(st.host_v_i8);
        if (st.host_k_scale) cudaFreeHost(st.host_k_scale);
        if (st.host_v_scale) cudaFreeHost(st.host_v_scale);
        if (st.idx_k_min) cudaFree(st.idx_k_min);
        if (st.idx_k_max) cudaFree(st.idx_k_max);
        if (st.idx_smin) cudaFree(st.idx_smin);
        if (st.idx_smax) cudaFree(st.idx_smax);
        if (st.tail_k_min) cudaFree(st.tail_k_min);
        if (st.tail_k_max) cudaFree(st.tail_k_max);
        if (st.sphere_packed) cudaFree(st.sphere_packed);
        if (st.sphere_scale) cudaFree(st.sphere_scale);
        if (st.sphere_radii) cudaFree(st.sphere_radii);
        if (st.d_seq_len) cudaFree(st.d_seq_len);
        if (st.d_step) cudaFree(st.d_step);
        if (st.d_eff_pos) cudaFree(st.d_eff_pos);
        if (st.gpu_to_cpu) cudaFree(st.gpu_to_cpu);
        if (st.cpu_to_gpu) cudaFree(st.cpu_to_gpu);
        if (st.last_selected_step) cudaFree(st.last_selected_step);
        if (st.old_g2c_tmp) cudaFree(st.old_g2c_tmp);
        if (st.reseed_dirty) cudaFree(st.reseed_dirty);
        if (st.src_cpu_blocks) cudaFree(st.src_cpu_blocks);
        if (st.dst_gpu_slots) cudaFree(st.dst_gpu_slots);
        if (st.admit_valid) cudaFree(st.admit_valid);
        if (st.admitted_counter) cudaFree(st.admitted_counter);
        if (st.q_staging) cudaFree(st.q_staging);
        if (st.ext_scores) cudaFree(st.ext_scores);
        if (st.q_ready_event) cudaEventDestroy(st.q_ready_event);
        if (st.ready_event) cudaEventDestroy(st.ready_event);
        if (st.commit_event) cudaEventDestroy(st.commit_event);
    }
    impl_->layers.clear();
    if (impl_->stage_k_dev) { cudaFree(impl_->stage_k_dev); impl_->stage_k_dev = nullptr; }
    if (impl_->stage_v_dev) { cudaFree(impl_->stage_v_dev); impl_->stage_v_dev = nullptr; }
    if (impl_->stage_sk_dev) { cudaFree(impl_->stage_sk_dev); impl_->stage_sk_dev = nullptr; }
    if (impl_->stage_sv_dev) { cudaFree(impl_->stage_sv_dev); impl_->stage_sv_dev = nullptr; }
    if (impl_->stage_h_dev) { cudaFree(impl_->stage_h_dev); impl_->stage_h_dev = nullptr; }
    if (impl_->stage_s_dev) { cudaFree(impl_->stage_s_dev); impl_->stage_s_dev = nullptr; }
    if (impl_->h_sync_seq_len) { cudaFreeHost(impl_->h_sync_seq_len); impl_->h_sync_seq_len = nullptr; }
    if (impl_->h_sync_step) { cudaFreeHost(impl_->h_sync_step); impl_->h_sync_step = nullptr; }
    if (impl_->io_scratch_dev) { cudaFree(impl_->io_scratch_dev); impl_->io_scratch_dev = nullptr; }
    impl_->io_scratch_bytes = 0;
    if (impl_->shared_scores) { cudaFree(impl_->shared_scores); impl_->shared_scores = nullptr; }
    if (impl_->d_wht_signs) { cudaFree(impl_->d_wht_signs); impl_->d_wht_signs = nullptr; }
    impl_->h_wht_signs.clear();
    if (impl_->capture_join_event) { cudaEventDestroy(impl_->capture_join_event); impl_->capture_join_event = nullptr; }
    if (impl_->bg_stream) { cudaStreamDestroy(impl_->bg_stream); impl_->bg_stream = nullptr; }
    impl_->bg_capture_stream.store(Impl::kNoCapture, std::memory_order_release);
    impl_->initialized = false;
    impl_->use_uva = false;
    impl_->has_dirty_stream = false;
    impl_->multi_dirty_stream = false;
    impl_->dirty_scalar_stream = nullptr;
    impl_->has_write_stream = false;
    impl_->multi_write_stream = false;
    impl_->last_write_stream = nullptr;
    impl_->S = nullptr;
    impl_->store.reset();
    if (switched_dev && prev_dev >= 0) (void) cudaSetDevice(prev_dev);
}

bool BasinKvPool::is_initialized() const noexcept { return impl_ && impl_->initialized; }
bool BasinKvPool::is_using_uva() const noexcept { return impl_ && impl_->use_uva; }
const BasinKvConfig& BasinKvPool::config() const noexcept { return impl_->cfg; }
BasinKvFootprint BasinKvPool::footprint() const noexcept {
    return basinkv_estimate_footprint(impl_->cfg, impl_->S != nullptr);
}
uint64_t BasinKvPool::vram_bytes() const noexcept {
    if (!impl_ || !impl_->initialized) return 0;
    const uint64_t base =
        static_cast<uint64_t>(basinkv_estimate_footprint(impl_->cfg, impl_->S != nullptr).gpu_total_bytes);
    const uint64_t scratch = static_cast<uint64_t>(impl_->io_scratch_bytes);
    return (UINT64_MAX - base < scratch) ? UINT64_MAX : (base + scratch);
}
bool BasinKvPool::is_paged() const noexcept { return impl_ && impl_->S != nullptr; }
const std::shared_ptr<BasinKvBlockStore>& BasinKvPool::store() const noexcept { return impl_->store; }

BasinHotQuant BasinKvPool::hot_quant() const noexcept {
    return impl_ ? impl_->cfg.hot_quant : BasinHotQuant::kF16;
}
uint16_t* BasinKvPool::hot_k(int32_t layer) const noexcept {
    return reinterpret_cast<uint16_t*>(impl_->layers[static_cast<size_t>(layer)].hot_k);
}
uint16_t* BasinKvPool::hot_v(int32_t layer) const noexcept {
    return reinterpret_cast<uint16_t*>(impl_->layers[static_cast<size_t>(layer)].hot_v);
}
int8_t* BasinKvPool::hot_k_q8(int32_t layer) const noexcept {
    return impl_->layers[static_cast<size_t>(layer)].hot_k_q8;
}
int8_t* BasinKvPool::hot_v_q8(int32_t layer) const noexcept {
    return impl_->layers[static_cast<size_t>(layer)].hot_v_q8;
}
uint16_t* BasinKvPool::hot_k_scale(int32_t layer) const noexcept {
    return reinterpret_cast<uint16_t*>(impl_->layers[static_cast<size_t>(layer)].hot_k_scale);
}
uint16_t* BasinKvPool::hot_v_scale(int32_t layer) const noexcept {
    return reinterpret_cast<uint16_t*>(impl_->layers[static_cast<size_t>(layer)].hot_v_scale);
}
const long long* BasinKvPool::d_eff_pos(int32_t layer) const noexcept {
    return impl_->layers[static_cast<size_t>(layer)].d_eff_pos;
}
const int32_t* BasinKvPool::d_gpu_to_cpu(int32_t layer) const noexcept {
    return impl_->layers[static_cast<size_t>(layer)].gpu_to_cpu;
}
float* BasinKvPool::external_scores_buffer(int32_t layer) const noexcept {
    if (!impl_ || !impl_->initialized || layer < 0 || layer >= impl_->cfg.n_layers) return nullptr;
    return impl_->layers[static_cast<size_t>(layer)].ext_scores;
}
int64_t BasinKvPool::effective_pos(int64_t pos) const noexcept {
    const int32_t W = impl_->cfg.resident_blocks();
    const int32_t B = impl_->cfg.block_size;
    const int64_t res = static_cast<int64_t>(W) * B;
    return (pos < res) ? pos : (static_cast<int64_t>(W - 1) * B + (pos % B));
}
int32_t BasinKvPool::seq_len(int32_t layer) const noexcept {
    return impl_->layers[static_cast<size_t>(layer)].seq_len;
}
int32_t BasinKvPool::resident_tokens() const noexcept { return impl_->cfg.resident_tokens(); }

void BasinKvPool::wait_layer_ready(int32_t layer, void* main_stream) {
    impl_->validate_layer(layer);
    LayerState& st = impl_->layers[static_cast<size_t>(layer)];
    if (!st.lookahead_pending) return;
    ScopedDevice dev(impl_->cfg.device_id);
    bck(cudaStreamWaitEvent(to_stream(main_stream), st.ready_event, 0), "wait_layer_ready");
    st.lookahead_pending = false;
}

void BasinKvPool::join_all_pending(void* main_stream) {
    if (!impl_->initialized) return;
    ScopedDevice dev(impl_->cfg.device_id);
    for (int32_t l = 0; l < impl_->cfg.n_layers; ++l) {
        if (impl_->layers[static_cast<size_t>(l)].lookahead_pending) {
            bck(cudaStreamWaitEvent(to_stream(main_stream), impl_->layers[static_cast<size_t>(l)].ready_event, 0),
                "join_all_pending");
            impl_->layers[static_cast<size_t>(l)].lookahead_pending = false;
        }
    }
}

void BasinKvPool::join_bg_in_capture(void* main_stream) {
    if (!impl_->initialized) return;
    const uintptr_t cur = impl_->bg_capture_stream.load(std::memory_order_acquire);
    if (cur == Impl::kNoCapture) return;
    ScopedDevice dev(impl_->cfg.device_id);
    bck(cudaEventRecord(impl_->capture_join_event, impl_->bg_stream), "join_bg_in_capture record");
    bck(cudaStreamWaitEvent(to_stream(main_stream), impl_->capture_join_event, 0), "join_bg_in_capture wait");
    impl_->bg_capture_stream.store(Impl::kNoCapture, std::memory_order_release);
}

void BasinKvPool::mark_device_state_dirty() noexcept {
    if (!impl_) return;
    for (auto& st : impl_->layers) {
        st.device_state_dirty = true;
        if (impl_->S) {
            st.gpu_bt_dirty = true;
            if (st.commit_in_graph) st.commit_armed = true;
        }
    }
    impl_->has_dirty_stream = true;
    impl_->multi_dirty_stream = true;
    impl_->has_write_stream = true;
    impl_->multi_write_stream = true;
    if (impl_->S) {
        // A replayed CUDA graph runs bkv_paged_commit_block_kernel on the replay stream.
        impl_->S->dirty = true;
        impl_->S->multi_stream_dirty = true;
        impl_->S->has_active_stream = true;
        impl_->S->multi_stream_active = true;
    }
}

void BasinKvPool::prepare_for_graph(void*) {}

void BasinKvPool::sync_host_state(void* main_stream) {
    if (!impl_->initialized) return;
    ScopedDevice dev(impl_->cfg.device_id);
    impl_->sync_all_if_dirty(to_stream(main_stream));
}

void BasinKvPool::sync_background() {
    if (!impl_->initialized || !impl_->bg_stream) return;
    ScopedDevice dev(impl_->cfg.device_id);
    bck(cudaStreamSynchronize(impl_->bg_stream), "sync_background");
    for (auto& st : impl_->layers) st.lookahead_pending = false;
}

void BasinKvPool::reset_layer(int32_t layer, void* main_stream) {
    impl_->validate_layer(layer);
    ScopedDevice dev(impl_->cfg.device_id);
    cudaStream_t ms = to_stream(main_stream);
    wait_layer_ready(layer, main_stream);
    impl_->fence_writers(ms);
    LayerState& st = impl_->layers[static_cast<size_t>(layer)];

    const int32_t H = impl_->cfg.n_head_kv;
    const int32_t W = impl_->cfg.resident_blocks();
    const int32_t M = impl_->cfg.max_blocks();
    const int32_t B = impl_->cfg.block_size;
    const int32_t D = impl_->cfg.head_dim;

    const int64_t g2c_n = static_cast<int64_t>(H) * W;
    const int64_t c2g_n = static_cast<int64_t>(H) * M;
    impl_->release_blocks_from(st, 0, ms);
    fill_i32_kernel<<<static_cast<unsigned>((g2c_n + 255) / 256), 256, 0, ms>>>(st.gpu_to_cpu, g2c_n, -1);
    fill_i32_kernel<<<static_cast<unsigned>((c2g_n + 255) / 256), 256, 0, ms>>>(st.cpu_to_gpu, c2g_n, -1);
    bck(cudaMemsetAsync(st.last_selected_step, 0, static_cast<size_t>(g2c_n) * sizeof(int64_t), ms), "reset lrs");
    bck(cudaMemsetAsync(st.admitted_counter, 0, sizeof(uint64_t), ms), "reset admitted");
    if (st.tail_k_min) {
        bck(cudaMemsetAsync(st.tail_k_min, 0, static_cast<size_t>(H) * D * sizeof(float), ms), "reset tail_min");
        bck(cudaMemsetAsync(st.tail_k_max, 0, static_cast<size_t>(H) * D * sizeof(float), ms), "reset tail_max");
    }
    if (impl_->cfg.hot_is_q8()) {
        const size_t q8_bytes = static_cast<size_t>(W) * B * H * D;
        const size_t sc_bytes = static_cast<size_t>(W) * B * H * (D / 32) * sizeof(half);
        bck(cudaMemsetAsync(st.hot_k_q8, 0, q8_bytes, ms), "reset hot_k_q8");
        bck(cudaMemsetAsync(st.hot_v_q8, 0, q8_bytes, ms), "reset hot_v_q8");
        bck(cudaMemsetAsync(st.hot_k_scale, 0, sc_bytes, ms), "reset hot_k_scale");
        bck(cudaMemsetAsync(st.hot_v_scale, 0, sc_bytes, ms), "reset hot_v_scale");
    } else {
        bck(cudaMemsetAsync(st.hot_k, 0, static_cast<size_t>(W) * B * H * D * sizeof(half), ms), "reset hot_k");
        bck(cudaMemsetAsync(st.hot_v, 0, static_cast<size_t>(W) * B * H * D * sizeof(half), ms), "reset hot_v");
    }
    set_scalars_kernel<<<1, 1, 0, ms>>>(st.d_seq_len, 0, st.d_step, 0, st.d_eff_pos, 0);
    bck(cudaGetLastError(), "reset_layer kernels");
    impl_->record_write_stream(ms);

    st.seq_len = 0;
    st.flushed_blks = 0;
    st.host_valid_rows = 0;
    st.step = 0;
    st.lookahead_pending = false;
    st.device_state_dirty = false;
}

void BasinKvPool::reset_all(void* main_stream) {
    if (!impl_->initialized) return;
    for (int32_t l = 0; l < impl_->cfg.n_layers; ++l) reset_layer(l, main_stream);
}

void BasinKvPool::truncate_layer(int32_t layer, int32_t new_seq_len, void* main_stream) {
    impl_->validate_layer(layer);
    ScopedDevice dev(impl_->cfg.device_id);
    cudaStream_t ms = to_stream(main_stream);
    wait_layer_ready(layer, main_stream);
    impl_->fence_writers(ms);
    impl_->sync_layer_if_dirty(layer, ms);
    LayerState& st = impl_->layers[static_cast<size_t>(layer)];
    if (new_seq_len <= 0) {
        reset_layer(layer, main_stream);
        return;
    }
    if (new_seq_len >= st.seq_len) return;
    // Only flush a completed pending tail if truncation actually retains rows past `st.flushed_blks * B`
    // (avoid allocating a cold block for a tail that truncation is about to discard, or launching on a no-op).
    if (new_seq_len / impl_->cfg.block_size > st.flushed_blks) {
        impl_->ensure_completed_tail_flushed(st, ms);
    }

    [&] {
    const int32_t B = impl_->cfg.block_size;
    const int32_t W = impl_->cfg.resident_blocks();
    const int32_t H = impl_->cfg.n_head_kv;
    const int32_t D = impl_->cfg.head_dim;
    const int32_t M = impl_->cfg.max_blocks();
    const int32_t row_elems = H * D;
    const int32_t new_full_blks = new_seq_len / B;
    const int32_t new_open      = new_seq_len % B;
    const int32_t old_full_blks = st.flushed_blks;

    // Fast path A: lossless short-context rollback (`st.seq_len <= W * B`).
    // All rows `[0 .. new_seq_len)` already reside untouched in the hot slab -- never
    // overwrite them from quantized host KV, preserving 100% bit-identicality!
    const bool is_q8_hot = impl_->cfg.hot_is_q8();
    if (st.seq_len <= W * B) {
        if (new_open > 0) {
            const int32_t rem = B - new_open;
            const int64_t ztot = static_cast<int64_t>(rem) * row_elems;
            if (is_q8_hot) {
                zero_q8_rows_kernel<<<static_cast<unsigned>((ztot + 255) / 256), 256, 0, ms>>>(
                    st.hot_k_q8, st.hot_v_q8, st.hot_k_scale, st.hot_v_scale,
                    static_cast<int64_t>(new_full_blks) * B + new_open, rem, row_elems);
            } else {
                zero_f16_rows_kernel<<<static_cast<unsigned>((ztot + 255) / 256), 256, 0, ms>>>(
                    st.hot_k, st.hot_v, static_cast<int64_t>(new_full_blks) * B + new_open, rem, row_elems);
            }
            bck(cudaGetLastError(), "truncate(short) zero tail");
        }
        if (impl_->use_uva && st.old_g2c_tmp != nullptr && st.reseed_dirty != nullptr) {
            rebuild_page_table_uva_kernel<<<static_cast<unsigned>(H), 256, 0, ms>>>(
                st.gpu_to_cpu, st.cpu_to_gpu, st.last_selected_step,
                st.old_g2c_tmp, st.reseed_dirty,
                H, W, M, B, impl_->cfg.sink_blocks, impl_->cfg.local_blocks,
                impl_->cfg.local_slot_start(), impl_->cfg.tail_slot(),
                st.seq_len, new_seq_len, st.step, false, false);
            bck(cudaGetLastError(), "truncate(short) rebuild_page_table_uva");
        } else {
            const int32_t n_blks = (new_seq_len + B - 1) / B;
            std::vector<int32_t> g2c(static_cast<size_t>(H) * W, -1);
            std::vector<int32_t> c2g(static_cast<size_t>(H) * M, -1);
            std::vector<int64_t> lrs(static_cast<size_t>(H) * W, st.step);
            for (int32_t h = 0; h < H; ++h) {
                for (int32_t b = 0; b < n_blks; ++b) {
                    g2c[static_cast<size_t>(h) * W + b] = b;
                    c2g[static_cast<size_t>(h) * M + b] = b;
                }
            }
            bck(cudaMemcpyAsync(st.gpu_to_cpu, g2c.data(), g2c.size() * sizeof(int32_t), cudaMemcpyHostToDevice, ms), "trunc short g2c");
            bck(cudaMemcpyAsync(st.cpu_to_gpu, c2g.data(), c2g.size() * sizeof(int32_t), cudaMemcpyHostToDevice, ms), "trunc short c2g");
            bck(cudaMemcpyAsync(st.last_selected_step, lrs.data(), lrs.size() * sizeof(int64_t), cudaMemcpyHostToDevice, ms), "trunc short lrs");
        }
        if (st.tail_k_min != nullptr) {
            const int32_t last_blk = (new_seq_len - 1) / B;
            const int32_t valid_in_last = new_open > 0 ? new_open : B;
            const int64_t tot = static_cast<int64_t>(H) * D;
            if (is_q8_hot) {
                recompute_tail_extrema_q8_kernel<<<static_cast<unsigned>((tot + 255) / 256), 256, 0, ms>>>(
                    st.hot_k_q8, st.hot_k_scale, st.tail_k_min, st.tail_k_max, H, B, D, last_blk, valid_in_last);
            } else {
                recompute_tail_extrema_kernel<<<static_cast<unsigned>((tot + 255) / 256), 256, 0, ms>>>(
                    st.hot_k, st.tail_k_min, st.tail_k_max, H, B, D, last_blk, valid_in_last);
            }
            bck(cudaGetLastError(), "truncate(short) tail extrema");
        }
        st.seq_len = new_seq_len;
        st.flushed_blks = new_full_blks;
        st.host_valid_rows = std::max(new_full_blks * B, std::min(st.host_valid_rows, new_seq_len));
        set_scalars_kernel<<<1, 1, 0, ms>>>(st.d_seq_len, st.seq_len, st.d_step, st.step,
                                            st.d_eff_pos, static_cast<long long>(new_seq_len - 1));
        bck(cudaGetLastError(), "truncate(short) scalars");
        return;
    }

    // Fast path B: long-context intra-tail rollback (same open block, e.g. speculative decode rejection).
    // Sink, sparse, and local ring slots + page tables are already 100% valid -- zero host sync or reseed needed!
    if (new_seq_len > W * B && new_full_blks == old_full_blks && new_open > 0) {
        const int32_t tslot = impl_->cfg.tail_slot();
        const int32_t rem = B - new_open;
        const int64_t ztot = static_cast<int64_t>(rem) * row_elems;
        if (is_q8_hot) {
            zero_q8_rows_kernel<<<static_cast<unsigned>((ztot + 255) / 256), 256, 0, ms>>>(
                st.hot_k_q8, st.hot_v_q8, st.hot_k_scale, st.hot_v_scale,
                static_cast<int64_t>(tslot) * B + new_open, rem, row_elems);
        } else {
            zero_f16_rows_kernel<<<static_cast<unsigned>((ztot + 255) / 256), 256, 0, ms>>>(
                st.hot_k, st.hot_v, static_cast<int64_t>(tslot) * B + new_open, rem, row_elems);
        }
        if (st.tail_k_min != nullptr) {
            const int64_t tot = static_cast<int64_t>(H) * D;
            if (is_q8_hot) {
                recompute_tail_extrema_q8_kernel<<<static_cast<unsigned>((tot + 255) / 256), 256, 0, ms>>>(
                    st.hot_k_q8, st.hot_k_scale, st.tail_k_min, st.tail_k_max, H, B, D, tslot, new_open);
            } else {
                recompute_tail_extrema_kernel<<<static_cast<unsigned>((tot + 255) / 256), 256, 0, ms>>>(
                    st.hot_k, st.tail_k_min, st.tail_k_max, H, B, D, tslot, new_open);
            }
        }
        st.seq_len = new_seq_len;
        st.host_valid_rows = std::max(new_full_blks * B, std::min(st.host_valid_rows, new_seq_len));
        const long long eff = static_cast<long long>(W - 1) * B + (new_open - 1);
        set_scalars_kernel<<<1, 1, 0, ms>>>(st.d_seq_len, st.seq_len, st.d_step, st.step, st.d_eff_pos, eff);
        bck(cudaGetLastError(), "truncate(intra-tail)");
        return;
    }

    // Where do the `new_open` rows of block `new_full_blks` live right now?
    // Case A: `new_full_blks < old_full_blks` => block `new_full_blks` is ALREADY flushed in host KV!
    //         Decompress it via materialize into hot_k/hot_v[target_tail_slot], then re-seed!
    // Case B: `new_full_blks == old_full_blks` => block `new_full_blks` is still the current unsealed open tail!
    int32_t tail_from_slot = -1;
    if (new_open > 0) {
        if (new_full_blks == old_full_blks) {
            tail_from_slot = (st.seq_len <= W * B) ? new_full_blks : impl_->cfg.tail_slot();
        } else {
            // Reconstruct the truncated partial block `[new_full_blks * B .. new_seq_len)` from host KV into tail_slot
            const int32_t dst_slot = (new_seq_len <= W * B) ? new_full_blks : impl_->cfg.tail_slot();
            if (is_q8_hot) {
                impl_->materialize_from_host_to_hot_q8(st, new_full_blks * B, new_open,
                                                       static_cast<int64_t>(dst_slot) * B, ms);
            } else {
                const int64_t dst_off = static_cast<int64_t>(dst_slot) * B * row_elems;
                materialize_range_f16(layer, new_full_blks * B, new_open,
                                      reinterpret_cast<uint16_t*>(st.hot_k + dst_off),
                                      reinterpret_cast<uint16_t*>(st.hot_v + dst_off), main_stream);
            }
            tail_from_slot = dst_slot;
        }
    }
    impl_->rebuild_hot_slab_for_len(layer, new_seq_len, /*preserve_sparse=*/true, tail_from_slot, ms);
    }();
    impl_->record_write_stream(ms);
    // Paged: drop block mappings past the rows the cold tier still holds (after every kernel above
    // that reads them was queued; release_blocks_from fences before freeing).
    if (impl_->S)
        impl_->release_blocks_from(st, (st.host_valid_rows + impl_->cfg.block_size - 1) / impl_->cfg.block_size, ms);
}

void BasinKvPool::truncate_all(int32_t new_seq_len, void* main_stream) {
    if (!impl_->initialized) return;
    for (int32_t l = 0; l < impl_->cfg.n_layers; ++l) truncate_layer(l, new_seq_len, main_stream);
}

void BasinKvPool::append_prefill_chunk_f32(int32_t layer, const float* k_f32, const float* v_f32,
                                           int32_t start_pos, int32_t n_tokens, void* main_stream,
                                           bool defer_hot_rebuild) {
    (void) defer_hot_rebuild;
    impl_->validate_layer(layer);
    if (n_tokens <= 0) return;
    if (!k_f32 || !v_f32) throw std::invalid_argument("BasinKV: null prefill k/v pointer");
    if (start_pos < 0 || start_pos + n_tokens > impl_->cfg.max_seq_len)
        throw std::out_of_range("BasinKV: prefill chunk exceeds max_seq_len");

    ScopedDevice dev(impl_->cfg.device_id);
    cudaStream_t ms = to_stream(main_stream);
    wait_layer_ready(layer, main_stream);
    impl_->fence_writers(ms);
    impl_->sync_layer_if_dirty(layer, ms);

    LayerState& st = impl_->layers[static_cast<size_t>(layer)];
    const int32_t B = impl_->cfg.block_size;
    const int32_t end_pos = start_pos + n_tokens;
    if (start_pos < st.seq_len) {
        // H4: Preflight block capacity before truncating so failed overwrites preserve existing rows.
        impl_->preflight_overwrite_range(st, start_pos / B, end_pos / B, start_pos, ms);
        truncate_layer(layer, start_pos, main_stream);
    } else if (start_pos > st.seq_len) {
        throw std::invalid_argument("BasinKV: non-contiguous prefill chunk (start_pos > seq_len)");
    } else {
        impl_->ensure_completed_tail_flushed(st, ms);
    }

    const int32_t H = impl_->cfg.n_head_kv;
    const int32_t D = impl_->cfg.head_dim;
    const int32_t W = impl_->cfg.resident_blocks();
    const int32_t row_elems = H * D;

    int32_t cur_pos = start_pos;
    int32_t in_off  = 0;

    const bool is_q8_hot = impl_->cfg.hot_is_q8();

    // Paged: map every block this chunk seals before writing anything (all or nothing).
    impl_->prepare_write_range(st, start_pos / B, end_pos / B, -1, ms);

    // 1) If starting mid-block (`cur_pos % B != 0`), finish (or extend) the open tail block in hot slab
    if (cur_pos % B != 0) {
        const int32_t blk = cur_pos / B;
        const int32_t off = cur_pos - blk * B;
        const int32_t take = std::min(n_tokens, B - off);
        const int32_t slot = (blk < W) ? blk : impl_->cfg.tail_slot();
        if (is_q8_hot) {
            const int64_t tg = static_cast<int64_t>(take) * (row_elems >> 5);
            copy_to_q8_rows_kernel<float><<<static_cast<unsigned>((tg + 7) / 8), 256, 0, ms>>>(
                k_f32, v_f32, st.hot_k_q8, st.hot_v_q8, st.hot_k_scale, st.hot_v_scale,
                in_off, static_cast<int64_t>(slot) * B + off, take, row_elems);
            bck(cudaGetLastError(), "copy_to_q8_rows(mid-block)");
        } else {
            const int64_t tot = static_cast<int64_t>(take) * row_elems;
            copy_f32_to_f16_rows_kernel<<<static_cast<unsigned>((tot + 255) / 256), 256, 0, ms>>>(
                k_f32, v_f32, st.hot_k, st.hot_v, in_off, static_cast<int64_t>(slot) * B + off, take, row_elems);
            bck(cudaGetLastError(), "copy_f32_to_f16_rows(mid-block)");
        }
        cur_pos += take;
        in_off  += take;
        if (cur_pos % B == 0) {
            // That open block just completed -> flush to host & seal index!
            impl_->launch_seal_hot_slot(st, slot, blk, ms);
            st.flushed_blks = blk + 1;
            st.host_valid_rows = std::max(st.host_valid_rows, st.flushed_blks * B);
        }
    }

    // 2) Bulk-quantize & seal all complete blocks wholly inside the remaining chunk
    const int32_t rem_full_blks = (end_pos - cur_pos) / B;
    if (rem_full_blks > 0) {
        const int32_t blk0 = cur_pos / B;
        impl_->launch_seal_prefill_blocks(st, k_f32, v_f32, blk0, rem_full_blks, in_off, ms);
        // Fast path when still wholly inside short context (`end_pos <= W * B`): copy FP32 -> hot slab
        // DIRECTLY (no host-tier roundtrip!) so short-context hot slab is bit-identical to dense KV!
        if (end_pos <= W * B) {
            const int32_t copy_rows = rem_full_blks * B;
            if (is_q8_hot) {
                const int64_t tg = static_cast<int64_t>(copy_rows) * (row_elems >> 5);
                copy_to_q8_rows_kernel<float><<<static_cast<unsigned>((tg + 7) / 8), 256, 0, ms>>>(
                    k_f32, v_f32, st.hot_k_q8, st.hot_v_q8, st.hot_k_scale, st.hot_v_scale,
                    in_off, cur_pos, copy_rows, row_elems);
                bck(cudaGetLastError(), "copy_to_q8_rows(short)");
            } else {
                const int64_t tot = static_cast<int64_t>(copy_rows) * row_elems;
                copy_f32_to_f16_rows_kernel<<<static_cast<unsigned>((tot + 255) / 256), 256, 0, ms>>>(
                    k_f32, v_f32, st.hot_k, st.hot_v, in_off, cur_pos, copy_rows, row_elems);
                bck(cudaGetLastError(), "copy_f32_to_f16_rows(short)");
            }
        }
        cur_pos += rem_full_blks * B;
        in_off  += rem_full_blks * B;
        st.flushed_blks = blk0 + rem_full_blks;
        st.host_valid_rows = std::max(st.host_valid_rows, st.flushed_blks * B);
    }

    // 3) Trailing partial open block `[cur_pos .. end_pos)`
    const int32_t tail_rem = end_pos - cur_pos;
    int32_t open_slot = -1;
    if (tail_rem > 0) {
        const int32_t blk = cur_pos / B;
        open_slot = (end_pos <= W * B) ? blk : impl_->cfg.tail_slot();
        if (is_q8_hot) {
            const int64_t tg = static_cast<int64_t>(tail_rem) * (row_elems >> 5);
            copy_to_q8_rows_kernel<float><<<static_cast<unsigned>((tg + 7) / 8), 256, 0, ms>>>(
                k_f32, v_f32, st.hot_k_q8, st.hot_v_q8, st.hot_k_scale, st.hot_v_scale,
                in_off, static_cast<int64_t>(open_slot) * B, tail_rem, row_elems);
            bck(cudaGetLastError(), "copy_to_q8_rows(tail)");
        } else {
            const int64_t tot = static_cast<int64_t>(tail_rem) * row_elems;
            copy_f32_to_f16_rows_kernel<<<static_cast<unsigned>((tot + 255) / 256), 256, 0, ms>>>(
                k_f32, v_f32, st.hot_k, st.hot_v, in_off, static_cast<int64_t>(open_slot) * B, tail_rem, row_elems);
            bck(cudaGetLastError(), "copy_f32_to_f16_rows(tail)");
        }
    }

    // 4) Maintain page tables & hot slab cleanly
    if (end_pos <= W * B) {
        // Short context: hot slab already has direct rows `[0 .. end_pos)` without any host-tier roundtrip!
        // Just update page tables, tail extrema, and device scalars.
        const int32_t M = impl_->cfg.max_blocks();
        if (impl_->use_uva && st.old_g2c_tmp != nullptr && st.reseed_dirty != nullptr) {
            rebuild_page_table_uva_kernel<<<static_cast<unsigned>(H), 256, 0, ms>>>(
                st.gpu_to_cpu, st.cpu_to_gpu, st.last_selected_step,
                st.old_g2c_tmp, st.reseed_dirty,
                H, W, M, B, impl_->cfg.sink_blocks, impl_->cfg.local_blocks,
                impl_->cfg.local_slot_start(), impl_->cfg.tail_slot(),
                st.seq_len, end_pos, st.step, false, false);
            bck(cudaGetLastError(), "rebuild_page_table_uva_kernel(short)");
        } else {
            const int32_t n_blks = (end_pos + B - 1) / B;
            std::vector<int32_t> g2c(static_cast<size_t>(H) * W, -1);
            std::vector<int32_t> c2g(static_cast<size_t>(H) * M, -1);
            std::vector<int64_t> lrs(static_cast<size_t>(H) * W, st.step);
            for (int32_t h = 0; h < H; ++h) {
                for (int32_t b = 0; b < n_blks; ++b) {
                    g2c[static_cast<size_t>(h) * W + b] = b;
                    c2g[static_cast<size_t>(h) * M + b] = b;
                }
            }
            bck(cudaMemcpyAsync(st.gpu_to_cpu, g2c.data(), g2c.size() * sizeof(int32_t), cudaMemcpyHostToDevice, ms), "short g2c");
            bck(cudaMemcpyAsync(st.cpu_to_gpu, c2g.data(), c2g.size() * sizeof(int32_t), cudaMemcpyHostToDevice, ms), "short c2g");
            bck(cudaMemcpyAsync(st.last_selected_step, lrs.data(), lrs.size() * sizeof(int64_t), cudaMemcpyHostToDevice, ms), "short lrs");
        }
        if (st.tail_k_min != nullptr) {
            const int32_t last_blk = (end_pos - 1) / B;
            const int32_t valid_in_last = (end_pos % B == 0) ? B : (end_pos % B);
            const int64_t tot = static_cast<int64_t>(H) * D;
            if (is_q8_hot) {
                recompute_tail_extrema_q8_kernel<<<static_cast<unsigned>((tot + 255) / 256), 256, 0, ms>>>(
                    st.hot_k_q8, st.hot_k_scale, st.tail_k_min, st.tail_k_max, H, B, D, last_blk, valid_in_last);
            } else {
                recompute_tail_extrema_kernel<<<static_cast<unsigned>((tot + 255) / 256), 256, 0, ms>>>(
                    st.hot_k, st.tail_k_min, st.tail_k_max, H, B, D, last_blk, valid_in_last);
            }
            bck(cudaGetLastError(), "recompute_tail_extrema(short)");
        }
        st.seq_len = end_pos;
        set_scalars_kernel<<<1, 1, 0, ms>>>(st.d_seq_len, st.seq_len, st.d_step, st.step,
                                            st.d_eff_pos, static_cast<long long>(end_pos - 1));
        bck(cudaGetLastError(), "set_scalars(short)");
    } else {
        // Long context (> W * B): rebuild canonical zero-hole hot slab (sink + preserved/backfilled sparse + ring + tail)
        impl_->rebuild_hot_slab_for_len(layer, end_pos, /*preserve_sparse=*/true,
                                        (tail_rem > 0) ? open_slot : -1, ms, /*allow_diff_skip=*/true);
    }
    impl_->record_write_stream(ms);
}

void BasinKvPool::materialize_range_f16(int32_t layer, int32_t row0, int32_t count,
                                        uint16_t* dst_k_f16, uint16_t* dst_v_f16, void* main_stream) {
    impl_->validate_layer(layer);
    if (count <= 0) return;
    if (!dst_k_f16 || !dst_v_f16) throw std::invalid_argument("BasinKV: null materialize destination");

    ScopedDevice dev(impl_->cfg.device_id);
    cudaStream_t ms = to_stream(main_stream);
    wait_layer_ready(layer, main_stream);
    impl_->fence_writers(ms);
    impl_->sync_layer_if_dirty(layer, ms);

    LayerState& st = impl_->layers[static_cast<size_t>(layer)];
    if (row0 < 0 || row0 + count > st.seq_len)
        throw std::out_of_range("BasinKV: materialize_range_f16 out of seq_len bounds");
    const int32_t B = impl_->cfg.block_size;
    // H1: Only flush a completed pending tail if the requested range actually reaches past
    // `st.flushed_blks * B` so rollback inside truncate_layer() never allocates a block for a discarded tail.
    if (row0 + count > st.flushed_blks * B) {
        impl_->ensure_completed_tail_flushed(st, ms);
    }

    const int32_t H = impl_->cfg.n_head_kv;
    const int32_t M = impl_->cfg.max_blocks();
    const int32_t D = impl_->cfg.head_dim;
    const int32_t W = impl_->cfg.resident_blocks();
    const int32_t flushed_rows = st.flushed_blks * B;
    const int32_t tail_slot = (st.seq_len <= W * B) ? st.flushed_blks : impl_->cfg.tail_slot();

    const bool is_q8_hot = impl_->cfg.hot_is_q8();
    if (impl_->use_uva) {
        if (impl_->S) impl_->S->touch_stream(ms);
        if (is_q8_hot) {
            impl_->launch_materialize_raw_q8(impl_->cold_dk(st), impl_->cold_dv(st),
                                             impl_->cold_dsk(st), impl_->cold_dsv(st),
                                             st.hot_k_q8, st.hot_v_q8, st.hot_k_scale, st.hot_v_scale,
                                             reinterpret_cast<half*>(dst_k_f16), reinterpret_cast<half*>(dst_v_f16),
                                             M, row0, count, flushed_rows, tail_slot, ms,
                                             impl_->bt_arg(st), impl_->bt_cap());
        } else {
            impl_->launch_materialize_raw(impl_->cold_dk(st), impl_->cold_dv(st),
                                          impl_->cold_dsk(st), impl_->cold_dsv(st),
                                          st.hot_k, st.hot_v, reinterpret_cast<half*>(dst_k_f16),
                                          reinterpret_cast<half*>(dst_v_f16),
                                          M, row0, count, flushed_rows, tail_slot, ms,
                                          impl_->bt_arg(st), impl_->bt_cap());
        }
    } else {
        // Non-UVA fallback: upload needed blocks into staging & dequantize tile-by-tile
        const int32_t row_end = row0 + count;
        const int32_t host_end = std::min(row_end, flushed_rows);
        if (row0 < host_end) {
            const int32_t b0 = row0 / B;
            const int32_t b1 = (host_end + B - 1) / B;
            const size_t hd = static_cast<size_t>(impl_->cfg.host_kv_dim());
            const size_t be = static_cast<size_t>(B) * hd;
            const int32_t max_tile = std::max<int32_t>(1, impl_->stage_cap_blks / H);
            for (int32_t blk = b0; blk < b1; blk += max_tile) {
                const int32_t nb = std::min(b1 - blk, max_tile);
                for (int32_t h = 0; h < H; ++h) {
                    const size_t src_off = static_cast<size_t>(h) * M + static_cast<size_t>(blk);
                    const size_t dst_off = static_cast<size_t>(h) * nb;
                    bck(cudaMemcpyAsync(impl_->stage_k_dev + dst_off * be, st.host_k_i8 + src_off * be, static_cast<size_t>(nb) * be, cudaMemcpyHostToDevice, ms), "non-uva mat k");
                    bck(cudaMemcpyAsync(impl_->stage_v_dev + dst_off * be, st.host_v_i8 + src_off * be, static_cast<size_t>(nb) * be, cudaMemcpyHostToDevice, ms), "non-uva mat v");
                    bck(cudaMemcpyAsync(impl_->stage_sk_dev + dst_off * B, st.host_k_scale + src_off * B, static_cast<size_t>(nb) * B * sizeof(float), cudaMemcpyHostToDevice, ms), "non-uva mat sk");
                    bck(cudaMemcpyAsync(impl_->stage_sv_dev + dst_off * B, st.host_v_scale + src_off * B, static_cast<size_t>(nb) * B * sizeof(float), cudaMemcpyHostToDevice, ms), "non-uva mat sv");
                }
                const int32_t tr0 = std::max(row0, blk * B);
                const int32_t tr1 = std::min(host_end, (blk + nb) * B);
                const int32_t tc  = tr1 - tr0;
                const int32_t local_row0 = tr0 - blk * B;
                const int64_t dst_row_off = static_cast<int64_t>(tr0 - row0) * H * D;
                impl_->launch_materialize_raw(impl_->stage_k_dev, impl_->stage_v_dev,
                                              impl_->stage_sk_dev, impl_->stage_sv_dev,
                                              nullptr, nullptr,
                                              reinterpret_cast<half*>(dst_k_f16) + dst_row_off,
                                              reinterpret_cast<half*>(dst_v_f16) + dst_row_off,
                                              nb, local_row0, tc, nb * B, tail_slot, ms);
                bck(cudaStreamSynchronize(ms), "non-uva mat sync");
            }
        }
        // Any open-tail rows past flushed_rows come directly from the hot slab
        if (row_end > flushed_rows) {
            const int32_t tr0 = std::max(row0, flushed_rows);
            const int32_t tc  = row_end - tr0;
            const int64_t src_row0 = static_cast<int64_t>(tail_slot) * B + (tr0 - flushed_rows);
            const int64_t dst_row0 = static_cast<int64_t>(tr0 - row0);
            if (is_q8_hot) {
                const int64_t tot = static_cast<int64_t>(tc) * H * D;
                dequant_q8_to_f16_rows_kernel<<<static_cast<unsigned>((tot + 255) / 256), 256, 0, ms>>>(
                    st.hot_k_q8, st.hot_v_q8, st.hot_k_scale, st.hot_v_scale,
                    reinterpret_cast<half*>(dst_k_f16), reinterpret_cast<half*>(dst_v_f16),
                    src_row0, dst_row0, tc, H * D);
                bck(cudaGetLastError(), "dequant_q8_to_f16_rows_kernel");
            } else {
                const size_t row_bytes = static_cast<size_t>(H) * D * sizeof(half);
                const size_t src_off = static_cast<size_t>(src_row0) * H * D;
                const size_t dst_off = static_cast<size_t>(dst_row0) * H * D;
                bck(cudaMemcpyAsync(reinterpret_cast<half*>(dst_k_f16) + dst_off, st.hot_k + src_off, static_cast<size_t>(tc) * row_bytes, cudaMemcpyDeviceToDevice, ms), "mat tail k");
                bck(cudaMemcpyAsync(reinterpret_cast<half*>(dst_v_f16) + dst_off, st.hot_v + src_off, static_cast<size_t>(tc) * row_bytes, cudaMemcpyDeviceToDevice, ms), "mat tail v");
            }
        }
    }
}

void BasinKvPool::materialize_blocks_f16(int32_t layer, const int32_t* block_ids_dev, int32_t n_blocks,
                                         uint16_t* dst_k_f16, uint16_t* dst_v_f16, void* main_stream) {
    impl_->validate_layer(layer);
    if (n_blocks <= 0) return;
    if (!block_ids_dev || !dst_k_f16 || !dst_v_f16)
        throw std::invalid_argument("BasinKV: null materialize_blocks_f16 argument");

    ScopedDevice dev(impl_->cfg.device_id);
    cudaStream_t ms = to_stream(main_stream);
    wait_layer_ready(layer, main_stream);
    impl_->fence_writers(ms);
    impl_->sync_layer_if_dirty(layer, ms);

    // Leave lazy tail sealing and paged CoW to materialize_range_f16, only for runs that need it.
    const int32_t complete = impl_->layers[static_cast<size_t>(layer)].seq_len / impl_->cfg.block_size;
    std::vector<int32_t> h_ids(static_cast<size_t>(n_blocks));
    bck(cudaMemcpyAsync(h_ids.data(), block_ids_dev, static_cast<size_t>(n_blocks) * sizeof(int32_t),
                        cudaMemcpyDeviceToHost, ms), "mat_blocks ids d2h");
    bck(cudaStreamSynchronize(ms), "mat_blocks ids sync");

    const int32_t B = impl_->cfg.block_size;
    const size_t blk_elems = static_cast<size_t>(B) * static_cast<size_t>(impl_->cfg.n_head_kv) *
                             static_cast<size_t>(impl_->cfg.head_dim);
    for (int32_t i = 0; i < n_blocks; ) {
        const int32_t b0 = h_ids[static_cast<size_t>(i)];
        if (b0 < 0 || b0 >= complete)
            throw std::out_of_range("BasinKV: materialize_blocks_f16 requires a complete block");
        int32_t run = 1;
        while (i + run < n_blocks && h_ids[static_cast<size_t>(i + run)] == b0 + run &&
               b0 + run < complete) {
            ++run;
        }
        const size_t off = static_cast<size_t>(i) * blk_elems;
        materialize_range_f16(layer, b0 * B, run * B, dst_k_f16 + off, dst_v_f16 + off, main_stream);
        i += run;
    }
}

void BasinKvPool::append_decode_token_f32(int32_t layer, const float* k_f32, const float* v_f32,
                                          int32_t pos, void* main_stream) {
    impl_->validate_layer(layer);
    if (!k_f32 || !v_f32) throw std::invalid_argument("BasinKV: null decode k/v pointer");
    if (pos < 0 || pos >= impl_->cfg.max_seq_len)
        throw std::out_of_range("BasinKV: decode pos out of bounds");

    ScopedDevice dev(impl_->cfg.device_id);
    cudaStream_t ms = to_stream(main_stream);
    wait_layer_ready(layer, main_stream);
    impl_->fence_writers(ms);
    impl_->sync_layer_if_dirty(layer, ms);

    LayerState& st = impl_->layers[static_cast<size_t>(layer)];
    if (pos < st.seq_len) {
        truncate_layer(layer, pos, main_stream);
    } else if (pos > st.seq_len) {
        throw std::invalid_argument("BasinKV: non-contiguous decode append (pos > seq_len)");
    }

    const int32_t B = impl_->cfg.block_size;
    if (pos > 0 && (pos % B) == 0) {
        const int32_t prev_blk = (pos / B) - 1;
        if (impl_->S) {
            // Paged: seal into the staging block, then allocate (CoW if shared) and copy on the GPU,
            // so decode never syncs the host.
            impl_->launch_flush_rotate_seal(st, 1, 0, st.stg_k, st.stg_v, st.stg_sk, st.stg_sv,
                                            pos, st.step, nullptr, nullptr, nullptr, ms);
            impl_->dispatch_commit(st, pos, nullptr, nullptr, ms);
        } else if (impl_->use_uva) {
            impl_->launch_flush_rotate_seal(st, impl_->cfg.max_blocks(), prev_blk,
                                            st.dev_host_k_i8, st.dev_host_v_i8, st.dev_host_sk, st.dev_host_sv,
                                            pos, st.step, nullptr, nullptr, nullptr, ms);
        } else {
            impl_->launch_flush_rotate_seal(st, 1, 0,
                                            impl_->stage_k_dev, impl_->stage_v_dev, impl_->stage_sk_dev, impl_->stage_sv_dev,
                                            pos, st.step, nullptr, nullptr, nullptr, ms);
            const int32_t M = impl_->cfg.max_blocks();
            const size_t hd = static_cast<size_t>(impl_->cfg.host_kv_dim());
            const size_t be = static_cast<size_t>(B) * hd;
            for (int32_t h = 0; h < impl_->cfg.n_head_kv; ++h) {
                const size_t dst_off = static_cast<size_t>(h) * M + static_cast<size_t>(prev_blk);
                bck(cudaMemcpyAsync(st.host_k_i8 + dst_off * be, impl_->stage_k_dev + static_cast<size_t>(h) * be, be, cudaMemcpyDeviceToHost, ms), "non-uva flush k");
                bck(cudaMemcpyAsync(st.host_v_i8 + dst_off * be, impl_->stage_v_dev + static_cast<size_t>(h) * be, be, cudaMemcpyDeviceToHost, ms), "non-uva flush v");
                bck(cudaMemcpyAsync(st.host_k_scale + dst_off * B, impl_->stage_sk_dev + static_cast<size_t>(h) * B, static_cast<size_t>(B) * sizeof(float), cudaMemcpyDeviceToHost, ms), "non-uva flush sk");
                bck(cudaMemcpyAsync(st.host_v_scale + dst_off * B, impl_->stage_sv_dev + static_cast<size_t>(h) * B, static_cast<size_t>(B) * sizeof(float), cudaMemcpyDeviceToHost, ms), "non-uva flush sv");
            }
            bck(cudaStreamSynchronize(ms), "non-uva flush sync");
        }
        st.flushed_blks = prev_blk + 1;
        st.host_valid_rows = std::max(st.host_valid_rows, st.flushed_blks * B);
    }

    if (impl_->cfg.hot_is_q8()) {
        append_decode_token_q8_kernel<<<1, 256, 0, ms>>>(
            st.hot_k_q8, st.hot_v_q8, st.hot_k_scale, st.hot_v_scale, st.tail_k_min, st.tail_k_max,
            st.gpu_to_cpu, st.cpu_to_gpu, st.last_selected_step,
            k_f32, v_f32, nullptr, st.d_seq_len, nullptr, st.d_eff_pos,
            pos, st.step, impl_->cfg.n_head_kv, impl_->cfg.resident_blocks(),
            impl_->cfg.max_blocks(), B, impl_->cfg.head_dim, impl_->cfg.max_seq_len);
    } else {
        append_decode_token_kernel<<<1, 256, 0, ms>>>(
            st.hot_k, st.hot_v, st.tail_k_min, st.tail_k_max,
            st.gpu_to_cpu, st.cpu_to_gpu, st.last_selected_step,
            k_f32, v_f32, nullptr, st.d_seq_len, nullptr, st.d_eff_pos,
            pos, st.step, impl_->cfg.n_head_kv, impl_->cfg.resident_blocks(),
            impl_->cfg.max_blocks(), B, impl_->cfg.head_dim, impl_->cfg.max_seq_len);
    }
    bck(cudaGetLastError(), "append_decode_token_kernel");
    impl_->record_write_stream(ms);
    if (impl_->S) impl_->S->touch_stream(ms);
    st.seq_len = pos + 1;
}

void BasinKvPool::submit_lookahead_f32(int32_t layer, const float* q_f32, void* main_stream, int32_t cap_override,
                                       int32_t seq_len_back) {
    impl_->validate_layer(layer);
    if (!q_f32) throw std::invalid_argument("BasinKV: null lookahead q pointer");
    ScopedDevice dev(impl_->cfg.device_id);
    cudaStream_t ms = to_stream(main_stream);
    wait_layer_ready(layer, main_stream);
    impl_->fence_writers(ms);
    impl_->sync_layer_if_dirty(layer, ms);

    LayerState& st = impl_->layers[static_cast<size_t>(layer)];
    const int32_t eff_cap = (cap_override >= 0) ? std::min<int32_t>(cap_override, kMaxTransferCap)
                                                : std::min<int32_t>(impl_->cfg.transfer_cap, kMaxTransferCap);
    const int32_t q_elems = impl_->cfg.n_head_q * impl_->cfg.head_dim;
    stage_q_and_inc_step_kernel<<<1, 256, 0, ms>>>(st.q_staging, q_f32, q_elems, st.d_step);
    bck(cudaGetLastError(), "stage_q_and_inc_step_kernel");
    impl_->record_write_stream(ms);
    ++st.step;

    const int32_t W = impl_->cfg.resident_blocks();
    const int32_t B = impl_->cfg.block_size;
    const int32_t eff_seq_len = std::max<int32_t>(0, st.seq_len - std::max<int32_t>(0, seq_len_back));
    // Short context (<= W * B): all blocks are already resident linearly -> zero evictions/gathers needed!
    if (eff_seq_len <= W * B || impl_->cfg.sparse_blocks <= 0 || eff_cap <= 0) return;
    // Externally scored layer (--basinkv-qsa trunk) has no Quest/Sphere lookahead to run; its blocks
    // are selected by submit_select_from_scores(). Degrade to "no lookahead" instead of scoring null.
    if (!st.idx_k_min && !st.sphere_packed) return;

    const int32_t nb = (eff_seq_len + B - 1) / B;
    const int32_t elig_start = impl_->cfg.sink_blocks;
    const int32_t elig_end = std::min<int32_t>(impl_->cfg.max_blocks(), std::max<int32_t>(0, nb - impl_->cfg.local_blocks));
    if (elig_end <= elig_start) return;

    bck(cudaEventRecord(st.q_ready_event, ms), "q_ready_event record");
    bck(cudaStreamWaitEvent(impl_->bg_stream, st.q_ready_event, 0), "bg wait q_ready");

    impl_->launch_score(layer, st.q_staging, impl_->shared_scores, elig_start, elig_end, nullptr, impl_->bg_stream);

    topk_evict_rebind_kernel<<<static_cast<unsigned>(impl_->cfg.n_head_kv), 256, 0, impl_->bg_stream>>>(
        impl_->shared_scores, st.gpu_to_cpu, st.cpu_to_gpu, st.last_selected_step,
        st.src_cpu_blocks, st.dst_gpu_slots, st.admit_valid, st.admitted_counter,
        impl_->cfg.n_head_kv, impl_->cfg.max_blocks(), W, B, impl_->cfg.local_blocks,
        impl_->cfg.sink_blocks, impl_->cfg.local_slot_start(), elig_start, elig_end,
        nullptr, nullptr, eff_cap, st.step, impl_->cfg.successor_cofetch);
    bck(cudaGetLastError(), "topk_evict_rebind_kernel");

    if (impl_->use_uva) {
        impl_->launch_uva_gather(st, eff_cap, impl_->bg_stream);
    } else {
        impl_->run_non_uva_gather(st, eff_cap, impl_->bg_stream);
    }
    bck(cudaEventRecord(st.ready_event, impl_->bg_stream), "ready_event record");
    st.lookahead_pending = true;
}

namespace {

// QSA index-block scores -> this pool's block scores, broadcast over the KV heads. The QSA indexer already
// sums its query heads into one scalar per idx_block tokens, so a block only needs the max of the `ratio`
// index blocks that tile it (16 / 4 = 4 for Qwen4).
__global__ void qsa_to_basin_blocks_kernel(const float* __restrict__ qsa, int32_t n_qsa_blocks,
                                           float* __restrict__ out, int32_t n_out_blocks,
                                           int32_t out_stride, int32_t ratio, int32_t n_kv) {
    const int32_t b = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    if (b >= n_out_blocks) return;
    const int64_t lo = static_cast<int64_t>(b) * ratio;
    int64_t hi = lo + ratio;
    if (hi > n_qsa_blocks) hi = n_qsa_blocks;
    float m = -INFINITY;
    for (int64_t i = lo; i < hi; ++i) {
        const float v = qsa[i];
        if (v > m) m = v;
    }
    for (int32_t h = 0; h < n_kv; ++h) out[static_cast<size_t>(h) * out_stride + b] = m;
}

// The lookahead path bumps the pool's device-side step inside stage_q_and_inc_step_kernel; the QSA path stages no
// query, so it writes the same value here instead of leaving the appending kernels one step behind.
__global__ void set_device_step_kernel(int64_t* __restrict__ d_step, int64_t v) {
    if (d_step) *d_step = v;
}

}  // namespace

void basinkv_qsa_reduce_blocks(const float* qsa_scores, int32_t n_qsa_blocks, float* out,
                               int32_t n_out_blocks, int32_t out_stride, int32_t ratio,
                               int32_t n_kv, void* stream) {
    if (!qsa_scores || !out || n_out_blocks <= 0 || n_qsa_blocks <= 0 || ratio <= 0 || n_kv <= 0 ||
        out_stride < n_out_blocks)
        return;
    const int32_t threads = 256;
    const int32_t grid = (n_out_blocks + threads - 1) / threads;
    qsa_to_basin_blocks_kernel<<<static_cast<unsigned>(grid), static_cast<unsigned>(threads), 0,
                                 to_stream(stream)>>>(qsa_scores, n_qsa_blocks, out, n_out_blocks,
                                                      out_stride, ratio, n_kv);
    bck(cudaGetLastError(), "qsa_to_basin_blocks_kernel");
}

void BasinKvPool::submit_select_from_scores(int32_t layer, const float* scores_dev,
                                            void* main_stream, int32_t cap_override, int32_t seq_len_back) {
    impl_->validate_layer(layer);
    if (!scores_dev) throw std::invalid_argument("BasinKV: null score plane for select");
    ScopedDevice dev(impl_->cfg.device_id);
    cudaStream_t ms = to_stream(main_stream);
    wait_layer_ready(layer, main_stream);
    impl_->fence_writers(ms);
    impl_->sync_layer_if_dirty(layer, ms);

    LayerState& st = impl_->layers[static_cast<size_t>(layer)];
    const int32_t eff_cap = (cap_override >= 0) ? std::min<int32_t>(cap_override, kMaxTransferCap)
                                                : std::min<int32_t>(impl_->cfg.transfer_cap, kMaxTransferCap);
    ++st.step;
    if (st.d_step) {
        set_device_step_kernel<<<1, 1, 0, ms>>>(st.d_step, st.step);
        bck(cudaGetLastError(), "set_device_step_kernel(qsa)");
        impl_->record_write_stream(ms);
    }

    const int32_t W = impl_->cfg.resident_blocks();
    const int32_t B = impl_->cfg.block_size;
    const int32_t eff_seq_len = std::max<int32_t>(0, st.seq_len - std::max<int32_t>(0, seq_len_back));
    // Short context (<= W * B): every block is resident linearly, nothing to select or fetch.
    if (eff_seq_len <= W * B || impl_->cfg.sparse_blocks <= 0 || eff_cap <= 0) return;

    const int32_t nb = (eff_seq_len + B - 1) / B;
    const int32_t elig_start = impl_->cfg.sink_blocks;
    const int32_t elig_end = std::min<int32_t>(impl_->cfg.max_blocks(), std::max<int32_t>(0, nb - impl_->cfg.local_blocks));
    if (elig_end <= elig_start) return;

    // Ensure bg_stream reads from a layer-private score plane so subsequent layers on `ms` can never race with it.
    const size_t score_bytes =
        static_cast<size_t>(impl_->cfg.n_head_kv) * static_cast<size_t>(impl_->cfg.max_blocks()) * sizeof(float);
    if (!st.ext_scores) {
        bck(cudaMalloc(&st.ext_scores, score_bytes), "ext_scores");
    }
    if (scores_dev != st.ext_scores) {
        bck(cudaMemcpyAsync(st.ext_scores, scores_dev, score_bytes, cudaMemcpyDeviceToDevice, ms), "copy ext_scores");
    }

    // The score plane is now ready in st.ext_scores on `ms`: order the background select behind it.
    bck(cudaEventRecord(st.q_ready_event, ms), "score_ready_event record");
    bck(cudaStreamWaitEvent(impl_->bg_stream, st.q_ready_event, 0), "bg wait score_ready");

    topk_evict_rebind_kernel<<<static_cast<unsigned>(impl_->cfg.n_head_kv), 256, 0, impl_->bg_stream>>>(
        st.ext_scores, st.gpu_to_cpu, st.cpu_to_gpu, st.last_selected_step,
        st.src_cpu_blocks, st.dst_gpu_slots, st.admit_valid, st.admitted_counter,
        impl_->cfg.n_head_kv, impl_->cfg.max_blocks(), W, B, impl_->cfg.local_blocks,
        impl_->cfg.sink_blocks, impl_->cfg.local_slot_start(), elig_start, elig_end,
        nullptr, nullptr, eff_cap, st.step, impl_->cfg.successor_cofetch);
    bck(cudaGetLastError(), "topk_evict_rebind_kernel(qsa)");

    if (impl_->use_uva) {
        impl_->launch_uva_gather(st, eff_cap, impl_->bg_stream);
    } else {
        impl_->run_non_uva_gather(st, eff_cap, impl_->bg_stream);
    }
    bck(cudaEventRecord(st.ready_event, impl_->bg_stream), "ready_event record");
    st.lookahead_pending = true;
}

void BasinKvPool::append_decode_token_graph_f32(int32_t layer, const float* k_f32, const float* v_f32,
                                                const long long* d_pos_ptr, void* main_stream) {
    impl_->validate_layer(layer);
    if (!impl_->use_uva) throw std::logic_error("BasinKV: CUDA-graph decode requires UVA");
    if (!k_f32 || !v_f32) throw std::invalid_argument("BasinKV: null graph decode k/v pointer");
    ScopedDevice dev(impl_->cfg.device_id);
    cudaStream_t ms = to_stream(main_stream);
    LayerState& st = impl_->layers[static_cast<size_t>(layer)];

    // 1) Fixed-topology block-boundary flush+rotate+seal+zero+rebind (no-op unless pos > 0 && pos % B == 0)
    if (impl_->S) {
        impl_->launch_flush_rotate_seal(st, 1, 0, st.stg_k, st.stg_v, st.stg_sk, st.stg_sv,
                                        -1, 0, d_pos_ptr, st.d_seq_len, st.d_step, ms);
        impl_->dispatch_commit(st, -1, d_pos_ptr, st.d_seq_len, ms);
    } else {
        impl_->launch_flush_rotate_seal(st, impl_->cfg.max_blocks(), -1,
                                        st.dev_host_k_i8, st.dev_host_v_i8, st.dev_host_sk, st.dev_host_sv,
                                        -1, 0, d_pos_ptr, st.d_seq_len, st.d_step, ms);
    }

    // 2) Single-CTA dynamic append + updates *d_seq_len and *d_eff_pos
    if (impl_->cfg.hot_is_q8()) {
        append_decode_token_q8_kernel<<<1, 256, 0, ms>>>(
            st.hot_k_q8, st.hot_v_q8, st.hot_k_scale, st.hot_v_scale, st.tail_k_min, st.tail_k_max,
            st.gpu_to_cpu, st.cpu_to_gpu, st.last_selected_step,
            k_f32, v_f32, d_pos_ptr, st.d_seq_len, st.d_step, st.d_eff_pos,
            -1, 0, impl_->cfg.n_head_kv, impl_->cfg.resident_blocks(),
            impl_->cfg.max_blocks(), impl_->cfg.block_size, impl_->cfg.head_dim, impl_->cfg.max_seq_len);
    } else {
        append_decode_token_kernel<<<1, 256, 0, ms>>>(
            st.hot_k, st.hot_v, st.tail_k_min, st.tail_k_max,
            st.gpu_to_cpu, st.cpu_to_gpu, st.last_selected_step,
            k_f32, v_f32, d_pos_ptr, st.d_seq_len, st.d_step, st.d_eff_pos,
            -1, 0, impl_->cfg.n_head_kv, impl_->cfg.resident_blocks(),
            impl_->cfg.max_blocks(), impl_->cfg.block_size, impl_->cfg.head_dim, impl_->cfg.max_seq_len);
    }
    bck(cudaGetLastError(), "append_decode_token_kernel(graph)");
    st.device_state_dirty = true;
    impl_->note_dirty_scalar_stream(ms);
    if (impl_->S) impl_->S->touch_stream(ms);
}

void BasinKvPool::submit_lookahead_graph_f32(int32_t layer, const float* q_f32, void* main_stream, int32_t cap_override,
                                             int32_t seq_len_back) {
    impl_->validate_layer(layer);
    if (!impl_->use_uva) throw std::logic_error("BasinKV: CUDA-graph lookahead requires UVA");
    if (!q_f32) throw std::invalid_argument("BasinKV: null graph lookahead q pointer");
    ScopedDevice dev(impl_->cfg.device_id);
    cudaStream_t ms = to_stream(main_stream);
    LayerState& st = impl_->layers[static_cast<size_t>(layer)];

    const int32_t eff_cap = (cap_override >= 0) ? std::min<int32_t>(cap_override, kMaxTransferCap)
                                                : std::min<int32_t>(impl_->cfg.transfer_cap, kMaxTransferCap);
    const int32_t back = std::max<int32_t>(0, seq_len_back);
    const int32_t q_elems = impl_->cfg.n_head_q * impl_->cfg.head_dim;
    stage_q_and_inc_step_kernel<<<1, 256, 0, ms>>>(st.q_staging, q_f32, q_elems, st.d_step);
    bck(cudaGetLastError(), "stage_q_and_inc_step_kernel(graph)");
    st.device_state_dirty = true;
    impl_->note_dirty_scalar_stream(ms);

    if (impl_->cfg.sparse_blocks <= 0 || eff_cap <= 0) return;
    // Externally scored layer (--basinkv-qsa trunk): nothing to score here (see submit_lookahead_f32).
    if (!st.idx_k_min && !st.sphere_packed) return;

    // Fork bg_stream inside the CUDA graph capture
    bck(cudaEventRecord(st.q_ready_event, ms), "q_ready_event(graph)");
    bck(cudaStreamWaitEvent(impl_->bg_stream, st.q_ready_event, 0), "bg wait(graph)");
    impl_->bg_capture_stream.store(reinterpret_cast<uintptr_t>(ms), std::memory_order_release);

    impl_->launch_score(layer, st.q_staging, impl_->shared_scores,
                        impl_->cfg.sink_blocks, 0, st.d_seq_len, impl_->bg_stream, back);

    topk_evict_rebind_kernel<<<static_cast<unsigned>(impl_->cfg.n_head_kv), 256, 0, impl_->bg_stream>>>(
        impl_->shared_scores, st.gpu_to_cpu, st.cpu_to_gpu, st.last_selected_step,
        st.src_cpu_blocks, st.dst_gpu_slots, st.admit_valid, st.admitted_counter,
        impl_->cfg.n_head_kv, impl_->cfg.max_blocks(), impl_->cfg.resident_blocks(),
        impl_->cfg.block_size, impl_->cfg.local_blocks, impl_->cfg.sink_blocks,
        impl_->cfg.local_slot_start(), impl_->cfg.sink_blocks, 0,
        st.d_seq_len, st.d_step, eff_cap, 0, impl_->cfg.successor_cofetch, back);
    bck(cudaGetLastError(), "topk_evict_rebind_kernel(graph)");

    impl_->launch_uva_gather(st, eff_cap, impl_->bg_stream);
}

void BasinKvPool::export_rows_f16(int32_t layer, int32_t first, int32_t count,
                                  uint16_t* dst_k_host, uint16_t* dst_v_host, void* main_stream) {
    impl_->validate_layer(layer);
    if (count <= 0) return;
    ScopedDevice dev(impl_->cfg.device_id);
    cudaStream_t ms = to_stream(main_stream);
    wait_layer_ready(layer, main_stream);
    impl_->sync_layer_if_dirty(layer, ms);

    const int32_t row_elems = impl_->cfg.n_head_kv * impl_->cfg.head_dim;
    const size_t row_bytes = static_cast<size_t>(row_elems) * sizeof(uint16_t);
    const int32_t chunk_cap = std::min<int32_t>(count, 2048);
    const size_t chunk_bytes = static_cast<size_t>(chunk_cap) * row_bytes;

    uint8_t* raw = static_cast<uint8_t*>(impl_->ensure_io_scratch(2u * chunk_bytes));
    uint16_t* tmp_k = reinterpret_cast<uint16_t*>(raw);
    uint16_t* tmp_v = reinterpret_cast<uint16_t*>(raw + chunk_bytes);
    for (int32_t off = 0; off < count; off += chunk_cap) {
        const int32_t m = std::min(count - off, chunk_cap);
        materialize_range_f16(layer, first + off, m, tmp_k, tmp_v, main_stream);
        bck(cudaMemcpyAsync(dst_k_host + static_cast<size_t>(off) * row_elems, tmp_k,
                            static_cast<size_t>(m) * row_bytes, cudaMemcpyDeviceToHost, ms), "export d2h k");
        bck(cudaMemcpyAsync(dst_v_host + static_cast<size_t>(off) * row_elems, tmp_v,
                            static_cast<size_t>(m) * row_bytes, cudaMemcpyDeviceToHost, ms), "export d2h v");
        bck(cudaStreamSynchronize(ms), "export sync");
    }
}

void BasinKvPool::import_rows_f16(int32_t layer, const uint16_t* src_k_host, const uint16_t* src_v_host,
                                  int32_t first, int32_t count, void* main_stream) {
    impl_->validate_layer(layer);
    if (count <= 0) return;
    ScopedDevice dev(impl_->cfg.device_id);
    cudaStream_t ms = to_stream(main_stream);
    wait_layer_ready(layer, main_stream);
    impl_->sync_layer_if_dirty(layer, ms);

    const int32_t row_elems = impl_->cfg.n_head_kv * impl_->cfg.head_dim;
    const size_t row_f16_bytes = static_cast<size_t>(row_elems) * sizeof(uint16_t);
    const size_t row_f32_bytes = static_cast<size_t>(row_elems) * sizeof(float);
    const int32_t chunk_cap = std::min<int32_t>(count, 2048);
    const size_t f32_chunk_b = static_cast<size_t>(chunk_cap) * row_f32_bytes;
    const size_t f16_chunk_b = static_cast<size_t>(chunk_cap) * row_f16_bytes;

    uint8_t* raw = static_cast<uint8_t*>(impl_->ensure_io_scratch(2u * f32_chunk_b + 2u * f16_chunk_b));
    float* fk = reinterpret_cast<float*>(raw);
    float* fv = reinterpret_cast<float*>(raw + f32_chunk_b);
    half*  hk = reinterpret_cast<half*>(raw + 2u * f32_chunk_b);
    half*  hv = reinterpret_cast<half*>(raw + 2u * f32_chunk_b + f16_chunk_b);
    for (int32_t off = 0; off < count; off += chunk_cap) {
        const int32_t m = std::min(count - off, chunk_cap);
        const int64_t elems = static_cast<int64_t>(m) * row_elems;
        bck(cudaMemcpyAsync(hk, src_k_host + static_cast<size_t>(off) * row_elems,
                            static_cast<size_t>(m) * row_f16_bytes, cudaMemcpyHostToDevice, ms), "import h2d k");
        bck(cudaMemcpyAsync(hv, src_v_host + static_cast<size_t>(off) * row_elems,
                            static_cast<size_t>(m) * row_f16_bytes, cudaMemcpyHostToDevice, ms), "import h2d v");
        f16_to_f32_kernel<<<static_cast<unsigned>((elems + 255) / 256), 256, 0, ms>>>(hk, fk, elems);
        f16_to_f32_kernel<<<static_cast<unsigned>((elems + 255) / 256), 256, 0, ms>>>(hv, fv, elems);
        bck(cudaGetLastError(), "f16_to_f32_kernel");
        append_prefill_chunk_f32(layer, fk, fv, first + off, m, main_stream);
        bck(cudaStreamSynchronize(ms), "import sync");
    }
}

void BasinKvPool::pad_zeros_to(int32_t layer, int32_t target_seq_len, void* main_stream) {
    impl_->validate_layer(layer);
    if (target_seq_len < 0 || target_seq_len > impl_->cfg.max_seq_len)
        throw std::out_of_range("BasinKV: pad_zeros_to target_seq_len out of range");
    const LayerState& lst = impl_->layers[static_cast<size_t>(layer)];
    if (!lst.device_state_dirty && lst.seq_len >= target_seq_len) return;
    ScopedDevice dev(impl_->cfg.device_id);
    cudaStream_t ms = to_stream(main_stream);
    wait_layer_ready(layer, main_stream);
    impl_->sync_layer_if_dirty(layer, ms);
    const int32_t cur = impl_->layers[static_cast<size_t>(layer)].seq_len;
    if (cur >= target_seq_len) return;

    const int32_t need = target_seq_len - cur;
    const int32_t row_elems = impl_->cfg.n_head_kv * impl_->cfg.head_dim;
    const int32_t chunk_cap = std::min<int32_t>(need, 2048);
    const size_t bytes = static_cast<size_t>(chunk_cap) * static_cast<size_t>(row_elems) * sizeof(float);
    float* z = static_cast<float*>(impl_->ensure_io_scratch(bytes));
    bck(cudaMemsetAsync(z, 0, bytes, ms), "pad_zeros_to memset");
    for (int32_t pos = cur; pos < target_seq_len;) {
        const int32_t m = std::min<int32_t>(target_seq_len - pos, chunk_cap);
        append_prefill_chunk_f32(layer, z, z, pos, m, main_stream);
        pos += m;
    }
}

void BasinKvPool::copy_from(const BasinKvPool& src, void* main_stream) {
    if (&src == this) return;
    if (!impl_->initialized || !src.impl_->initialized)
        throw std::logic_error("BasinKV: copy_from called on uninitialized pool");
    const BasinKvConfig& c = impl_->cfg;
    const BasinKvConfig& sc = src.impl_->cfg;
    if (c.n_layers != sc.n_layers || c.n_head_q != sc.n_head_q || c.n_head_kv != sc.n_head_kv ||
        c.head_dim != sc.head_dim || c.effective_rope_dim() != sc.effective_rope_dim() ||
        c.block_size != sc.block_size || c.resident_blocks() != sc.resident_blocks() ||
        c.sink_blocks != sc.sink_blocks || c.sparse_blocks != sc.sparse_blocks ||
        c.local_blocks != sc.local_blocks || c.max_seq_len != sc.max_seq_len ||
        c.max_blocks() != sc.max_blocks() || c.index_mode != sc.index_mode ||
        c.host_quant != sc.host_quant || c.hot_quant != sc.hot_quant ||
        c.wht_seed != sc.wht_seed || c.device_id != sc.device_id ||
        c.summary_first_layer != sc.summary_first_layer) {
        throw std::invalid_argument("BasinKV: copy_from geometry/mode mismatch");
    }
    if (impl_->S != src.impl_->S)
        throw std::logic_error("BasinKV: copy_from between pools of different paged block stores");

    ScopedDevice dev(c.device_id);
    cudaStream_t ms = to_stream(main_stream);
    const_cast<BasinKvPool&>(src).join_all_pending(main_stream);
    join_all_pending(main_stream);
    // M1: Fence ALL producer streams on both src and dst (including eager short-context decode and
    // cross-stream graph replays) BEFORE reading dirty scalars or copying GPU slabs.
    src.impl_->fence_writers(ms);
    impl_->fence_writers(ms);
    if (impl_->S) {
        impl_->S->fence(ms);
    } else if (src.impl_->any_dirty_layers() &&
               (!ms || src.impl_->multi_dirty_stream ||
                (src.impl_->has_dirty_stream && src.impl_->dirty_scalar_stream != ms))) {
        bck(cudaDeviceSynchronize(), "copy_from pre-sync src device");
    }
    const bool src_dirty = src.impl_->any_dirty_layers();
    if (src_dirty) src.impl_->enqueue_dirty_scalar_copies(ms);
    bck(cudaStreamSynchronize(ms), "copy_from pre-sync main");
    if (src.impl_->bg_stream) bck(cudaStreamSynchronize(src.impl_->bg_stream), "copy_from pre-sync src bg");
    if (impl_->bg_stream) bck(cudaStreamSynchronize(impl_->bg_stream), "copy_from pre-sync dst bg");
    if (src_dirty) {
        src.impl_->finish_dirty_scalar_copies();
        src.impl_->has_dirty_stream = false;
        src.impl_->multi_dirty_stream = false;
        src.impl_->dirty_scalar_stream = nullptr;
    }
    for (LayerState& d : impl_->layers) d.lookahead_pending = false;

    const size_t Hq = static_cast<size_t>(c.n_head_q);
    const size_t Hk = static_cast<size_t>(c.n_head_kv);
    const size_t D  = static_cast<size_t>(c.head_dim);
    const size_t B  = static_cast<size_t>(c.block_size);
    const size_t W  = static_cast<size_t>(c.resident_blocks());
    const size_t M  = static_cast<size_t>(c.max_blocks());
    const size_t hd = static_cast<size_t>(c.host_kv_dim());
    const size_t hot_bytes    = W * B * Hk * D * sizeof(half);
    const size_t hot_q8_bytes = W * B * Hk * D * sizeof(int8_t);
    const size_t hot_sc_bytes = W * B * Hk * (D / 32) * sizeof(half);
    const size_t hm = Hk * M;
    const size_t be = B * hd;

    for (int32_t l = 0; l < c.n_layers; ++l) {
        const LayerState& s = src.impl_->layers[static_cast<size_t>(l)];
        LayerState& d = impl_->layers[static_cast<size_t>(l)];
        if (s.seq_len <= 0) {
            reset_layer(l, main_stream);
            continue;
        }
        if (c.hot_is_q8()) {
            bck(cudaMemcpyAsync(d.hot_k_q8, s.hot_k_q8, hot_q8_bytes, cudaMemcpyDeviceToDevice, ms), "copy_from hot_k_q8");
            bck(cudaMemcpyAsync(d.hot_v_q8, s.hot_v_q8, hot_q8_bytes, cudaMemcpyDeviceToDevice, ms), "copy_from hot_v_q8");
            bck(cudaMemcpyAsync(d.hot_k_scale, s.hot_k_scale, hot_sc_bytes, cudaMemcpyDeviceToDevice, ms), "copy_from hot_k_scale");
            bck(cudaMemcpyAsync(d.hot_v_scale, s.hot_v_scale, hot_sc_bytes, cudaMemcpyDeviceToDevice, ms), "copy_from hot_v_scale");
        } else {
            bck(cudaMemcpyAsync(d.hot_k, s.hot_k, hot_bytes, cudaMemcpyDeviceToDevice, ms), "copy_from hot_k");
            bck(cudaMemcpyAsync(d.hot_v, s.hot_v, hot_bytes, cudaMemcpyDeviceToDevice, ms), "copy_from hot_v");
        }
        if (c.layer_has_summary(l)) {
            if (c.index_mode == BasinIndexMode::kSphereInt4) {
                if (d.sphere_packed && s.sphere_packed) {
                    bck(cudaMemcpyAsync(d.sphere_packed, s.sphere_packed, hm * (D / 2), cudaMemcpyDeviceToDevice, ms),
                        "copy_from sphere_packed");
                    bck(cudaMemcpyAsync(d.sphere_scale, s.sphere_scale, hm * sizeof(float), cudaMemcpyDeviceToDevice, ms),
                        "copy_from sphere_scale");
                    bck(cudaMemcpyAsync(d.sphere_radii, s.sphere_radii, hm * 2 * sizeof(half), cudaMemcpyDeviceToDevice, ms),
                        "copy_from sphere_radii");
                }
            } else if (d.idx_k_min && s.idx_k_min) {
                bck(cudaMemcpyAsync(d.idx_k_min, s.idx_k_min, hm * D, cudaMemcpyDeviceToDevice, ms), "copy_from idx_k_min");
                bck(cudaMemcpyAsync(d.idx_k_max, s.idx_k_max, hm * D, cudaMemcpyDeviceToDevice, ms), "copy_from idx_k_max");
                bck(cudaMemcpyAsync(d.idx_smin, s.idx_smin, hm * sizeof(float), cudaMemcpyDeviceToDevice, ms),
                    "copy_from idx_smin");
                bck(cudaMemcpyAsync(d.idx_smax, s.idx_smax, hm * sizeof(float), cudaMemcpyDeviceToDevice, ms),
                    "copy_from idx_smax");
                bck(cudaMemcpyAsync(d.tail_k_min, s.tail_k_min, Hk * D * sizeof(float), cudaMemcpyDeviceToDevice, ms),
                    "copy_from tail_k_min");
                bck(cudaMemcpyAsync(d.tail_k_max, s.tail_k_max, Hk * D * sizeof(float), cudaMemcpyDeviceToDevice, ms),
                    "copy_from tail_k_max");
            }
        }
        bck(cudaMemcpyAsync(d.d_seq_len, s.d_seq_len, sizeof(int32_t), cudaMemcpyDeviceToDevice, ms),
            "copy_from d_seq_len");
        bck(cudaMemcpyAsync(d.d_step, s.d_step, sizeof(int64_t), cudaMemcpyDeviceToDevice, ms), "copy_from d_step");
        bck(cudaMemcpyAsync(d.d_eff_pos, s.d_eff_pos, sizeof(long long), cudaMemcpyDeviceToDevice, ms),
            "copy_from d_eff_pos");
        bck(cudaMemcpyAsync(d.gpu_to_cpu, s.gpu_to_cpu, Hk * W * sizeof(int32_t), cudaMemcpyDeviceToDevice, ms),
            "copy_from g2c");
        bck(cudaMemcpyAsync(d.cpu_to_gpu, s.cpu_to_gpu, hm * sizeof(int32_t), cudaMemcpyDeviceToDevice, ms),
            "copy_from c2g");
        bck(cudaMemcpyAsync(d.last_selected_step, s.last_selected_step, Hk * W * sizeof(int64_t),
                            cudaMemcpyDeviceToDevice, ms), "copy_from lrs");
        bck(cudaMemcpyAsync(d.admitted_counter, s.admitted_counter, sizeof(uint64_t), cudaMemcpyDeviceToDevice, ms),
            "copy_from admitted");
        bck(cudaMemcpyAsync(d.q_staging, s.q_staging, Hq * D * sizeof(float), cudaMemcpyDeviceToDevice, ms),
            "copy_from q_staging");
        if (s.ext_scores && d.ext_scores) {
            bck(cudaMemcpyAsync(d.ext_scores, s.ext_scores, hm * sizeof(float), cudaMemcpyDeviceToDevice, ms),
                "copy_from ext_scores");
        } else if (d.ext_scores) {
            bck(cudaMemsetAsync(d.ext_scores, 0, hm * sizeof(float), ms), "copy_from zero ext_scores");
        }

        const int32_t fb = std::clamp<int32_t>(s.flushed_blks, 0, c.max_blocks());
        const int32_t host_blks = std::clamp<int32_t>(
            std::max(fb, (s.host_valid_rows + c.block_size - 1) / c.block_size), 0, c.max_blocks());
        if (impl_->S) {
            // Paged: share the source's physical blocks (copy-on-write) instead of copying bytes.
            for (int32_t b = 0; b < c.max_blocks(); ++b) {
                const int32_t old = d.h_block_table[b];
                if (old >= 0) {
                    d.h_block_table[b] = -1;
                    impl_->S->decref(old);
                }
            }
            for (int32_t b = 0; b < host_blks; ++b) {
                const int32_t phys = s.h_block_table[b];
                d.h_block_table[b] = phys;
                if (phys >= 0) impl_->S->incref(phys);
            }
            impl_->push_block_table(d, 0, c.max_blocks(), ms);
        } else if (host_blks > 0) {
            const size_t kv_copy = static_cast<size_t>(host_blks) * be;
            const size_t sc_copy = static_cast<size_t>(host_blks) * B * sizeof(float);
            for (size_t h = 0; h < Hk; ++h) {
                const size_t blk_base = h * M;
                std::memcpy(d.host_k_i8 + blk_base * be, s.host_k_i8 + blk_base * be, kv_copy);
                std::memcpy(d.host_v_i8 + blk_base * be, s.host_v_i8 + blk_base * be, kv_copy);
                std::memcpy(d.host_k_scale + blk_base * B, s.host_k_scale + blk_base * B, sc_copy);
                std::memcpy(d.host_v_scale + blk_base * B, s.host_v_scale + blk_base * B, sc_copy);
            }
        }
        d.seq_len = s.seq_len;
        d.flushed_blks = fb;
        d.host_valid_rows = s.host_valid_rows;
        d.step = s.step;
        d.lookahead_pending = false;
        d.device_state_dirty = false;
    }
    if (impl_->S) impl_->S->push_meta_if_dirty(ms);
    bck(cudaStreamSynchronize(ms), "copy_from post-sync");
    impl_->has_write_stream = false;
    impl_->multi_write_stream = false;
    impl_->last_write_stream = nullptr;
}

size_t BasinKvPool::packed_row_bytes() const noexcept {
    if (!impl_ || !impl_->initialized) return 0u;
    return basinkv_packed_row_bytes(impl_->cfg.n_head_kv, impl_->cfg.head_dim, impl_->cfg.host_quant);
}

void BasinKvPool::export_rows_packed(int32_t layer, int32_t first, int32_t count,
                                     uint8_t* dst_host, void* main_stream) {
    impl_->validate_layer(layer);
    if (count < 0) throw std::out_of_range("BasinKV: export_rows_packed negative count");
    if (count == 0) return;
    if (!dst_host) throw std::invalid_argument("BasinKV: null export_rows_packed destination");

    ScopedDevice dev(impl_->cfg.device_id);
    cudaStream_t ms = to_stream(main_stream);
    wait_layer_ready(layer, main_stream);
    impl_->fence_writers(ms);
    impl_->sync_layer_if_dirty(layer, ms);

    LayerState& st = impl_->layers[static_cast<size_t>(layer)];
    if (first < 0 || first > st.seq_len || count > st.seq_len - first)
        throw std::out_of_range("BasinKV: export_rows_packed out of seq_len bounds");
    // Only flush a completed pending tail when exporting up to the full sequence length (matching
    // basinkv_prepare_save(end)'s block budget). Shorter prefix exports read [0, host_rows) from cold
    // blocks and any remaining rows directly from the hot tail slot without allocating a physical block.
    if (first + count >= st.seq_len) {
        impl_->ensure_completed_tail_flushed(st, ms);
    }

    // M1: Fence ALL active cold-tier writers (including full-block prefill on another stream)
    // before reading UVA mapped host RAM on the CPU.
    if (impl_->S) impl_->S->fence(ms);
    else bck(cudaStreamSynchronize(ms), "export_rows_packed pre-sync");

    const int32_t H = impl_->cfg.n_head_kv;
    const int32_t D = impl_->cfg.head_dim;
    const int32_t B = impl_->cfg.block_size;
    const int32_t W = impl_->cfg.resident_blocks();
    const size_t  hd = static_cast<size_t>(impl_->cfg.host_kv_dim());
    const bool    is_wht4 = (impl_->cfg.host_quant == BasinHostQuant::kWhtInt4);
    const size_t  row_b = basinkv_packed_row_bytes(H, D, impl_->cfg.host_quant);
    const size_t  k_q_off  = 0u;
    const size_t  v_q_off  = static_cast<size_t>(H) * hd;
    const size_t  k_sc_off = 2u * static_cast<size_t>(H) * hd;
    const size_t  v_sc_off = k_sc_off + static_cast<size_t>(H) * sizeof(float);

    const int32_t end_row      = first + count;
    const int32_t flushed_rows = st.flushed_blks * B;
    const int32_t host_rows    = std::min(st.seq_len, std::max(flushed_rows, st.host_valid_rows));
    const int32_t host_end     = std::min(end_row, host_rows);

    const int8_t* ck  = impl_->cold_k(st);
    const int8_t* cv  = impl_->cold_v(st);
    const float*  csk = impl_->cold_sk(st);
    const float*  csv = impl_->cold_sv(st);
    for (int32_t log_row = first; log_row < host_end; ++log_row) {
        const int32_t r   = log_row - first;
        const int32_t blk = log_row / B;
        const int32_t off = log_row - blk * B;
        uint8_t* rp = dst_host + static_cast<size_t>(r) * row_b;
        for (int32_t h = 0; h < H; ++h) {
            const size_t bidx = static_cast<size_t>(impl_->cold_index_or_throw(st, h, blk));
            const size_t ti   = bidx * static_cast<size_t>(B) + static_cast<size_t>(off);
            std::memcpy(rp + k_q_off  + static_cast<size_t>(h) * hd, ck + ti * hd, hd);
            std::memcpy(rp + v_q_off  + static_cast<size_t>(h) * hd, cv + ti * hd, hd);
            std::memcpy(rp + k_sc_off + static_cast<size_t>(h) * sizeof(float), csk + ti, sizeof(float));
            std::memcpy(rp + v_sc_off + static_cast<size_t>(h) * sizeof(float), csv + ti, sizeof(float));
        }
    }

    if (end_row > host_rows) {
        const int32_t tail_begin = std::max(first, host_rows);
        const int32_t tail_cnt   = end_row - tail_begin;
        const int32_t tail_slot  = (st.seq_len <= W * B) ? st.flushed_blks : impl_->cfg.tail_slot();
        const size_t  row_elems  = static_cast<size_t>(H) * static_cast<size_t>(D);
        const size_t  src_row0   = static_cast<size_t>(tail_slot) * static_cast<size_t>(B) +
                                   static_cast<size_t>(tail_begin - flushed_rows);
        const size_t  n_halves   = static_cast<size_t>(tail_cnt) * row_elems;
        std::vector<uint16_t> hk(n_halves);
        std::vector<uint16_t> hv(n_halves);
        if (impl_->cfg.hot_is_q8()) {
            const size_t row_scales = row_elems >> 5;
            const size_t n_sc = static_cast<size_t>(tail_cnt) * row_scales;
            std::vector<int8_t>   qk(n_halves), qv(n_halves);
            std::vector<uint16_t> sk(n_sc), sv(n_sc);
            bck(cudaMemcpyAsync(qk.data(), st.hot_k_q8 + src_row0 * row_elems, n_halves, cudaMemcpyDeviceToHost, ms), "export_packed tail d2h k_q8");
            bck(cudaMemcpyAsync(qv.data(), st.hot_v_q8 + src_row0 * row_elems, n_halves, cudaMemcpyDeviceToHost, ms), "export_packed tail d2h v_q8");
            bck(cudaMemcpyAsync(sk.data(), st.hot_k_scale + src_row0 * row_scales, n_sc * sizeof(uint16_t), cudaMemcpyDeviceToHost, ms), "export_packed tail d2h ks");
            bck(cudaMemcpyAsync(sv.data(), st.hot_v_scale + src_row0 * row_scales, n_sc * sizeof(uint16_t), cudaMemcpyDeviceToHost, ms), "export_packed tail d2h vs");
            bck(cudaStreamSynchronize(ms), "export_packed tail q8 sync");
            basinkv_dequant_q8_rows_to_f16(qk.data(), sk.data(), tail_cnt, H, D, hk.data());
            basinkv_dequant_q8_rows_to_f16(qv.data(), sv.data(), tail_cnt, H, D, hv.data());
        } else {
            bck(cudaMemcpyAsync(hk.data(), st.hot_k + src_row0 * row_elems, n_halves * sizeof(uint16_t),
                                cudaMemcpyDeviceToHost, ms), "export_packed tail d2h k");
            bck(cudaMemcpyAsync(hv.data(), st.hot_v + src_row0 * row_elems, n_halves * sizeof(uint16_t),
                                cudaMemcpyDeviceToHost, ms), "export_packed tail d2h v");
            bck(cudaStreamSynchronize(ms), "export_packed tail sync");
        }

        for (int32_t t = 0; t < tail_cnt; ++t) {
            const int32_t r = (tail_begin + t) - first;
            uint8_t* rp = dst_host + static_cast<size_t>(r) * row_b;
            for (int32_t h = 0; h < H; ++h) {
                const uint16_t* k_src = hk.data() + (static_cast<size_t>(t) * static_cast<size_t>(H) +
                                                     static_cast<size_t>(h)) * static_cast<size_t>(D);
                const uint16_t* v_src = hv.data() + (static_cast<size_t>(t) * static_cast<size_t>(H) +
                                                     static_cast<size_t>(h)) * static_cast<size_t>(D);
                float sk = 0.0f, sv = 0.0f;
                if (is_wht4) {
                    basinkv_quantize_vec_f16_wht4(k_src, impl_->h_wht_signs.data(), D,
                                                  rp + k_q_off + static_cast<size_t>(h) * hd, &sk);
                    basinkv_quantize_vec_f16_wht4(v_src, impl_->h_wht_signs.data(), D,
                                                  rp + v_q_off + static_cast<size_t>(h) * hd, &sv);
                } else {
                    basinkv_quantize_vec_f16_int8(k_src, D,
                                                  reinterpret_cast<int8_t*>(rp + k_q_off + static_cast<size_t>(h) * hd), &sk);
                    basinkv_quantize_vec_f16_int8(v_src, D,
                                                  reinterpret_cast<int8_t*>(rp + v_q_off + static_cast<size_t>(h) * hd), &sv);
                }
                std::memcpy(rp + k_sc_off + static_cast<size_t>(h) * sizeof(float), &sk, sizeof(float));
                std::memcpy(rp + v_sc_off + static_cast<size_t>(h) * sizeof(float), &sv, sizeof(float));
            }
        }
    }
}

void BasinKvPool::import_rows_packed(int32_t layer, const uint8_t* src_host,
                                     int32_t first, int32_t count, void* main_stream) {
    impl_->validate_layer(layer);
    if (count < 0) throw std::out_of_range("BasinKV: import_rows_packed negative count");
    if (count == 0) return;
    if (!src_host) throw std::invalid_argument("BasinKV: null import_rows_packed source");
    if (first < 0 || first > impl_->cfg.max_seq_len || count > impl_->cfg.max_seq_len - first)
        throw std::out_of_range("BasinKV: import_rows_packed exceeds max_seq_len");

    ScopedDevice dev(impl_->cfg.device_id);
    cudaStream_t ms = to_stream(main_stream);
    wait_layer_ready(layer, main_stream);
    impl_->fence_writers(ms);
    impl_->sync_layer_if_dirty(layer, ms);

    LayerState& st = impl_->layers[static_cast<size_t>(layer)];
    const int32_t B = impl_->cfg.block_size;
    const int32_t end_pos = first + count;
    if (first > st.seq_len)
        throw std::invalid_argument("BasinKV: non-contiguous packed import (first > seq_len)");
    if (first < st.seq_len) {
        // H4: Preflight block capacity before truncating so failed overwrites preserve existing rows.
        impl_->preflight_overwrite_range(st, first / B, (end_pos - 1) / B + 1, first, ms);
        truncate_layer(layer, first, main_stream);
    } else {
        impl_->ensure_completed_tail_flushed(st, ms);
    }
    if (impl_->S) impl_->S->fence(ms);
    else bck(cudaStreamSynchronize(ms), "import_rows_packed pre-sync");

    const int32_t H = impl_->cfg.n_head_kv;
    const int32_t D = impl_->cfg.head_dim;
    const int32_t W = impl_->cfg.resident_blocks();
    const int32_t M = impl_->cfg.max_blocks();
    const int32_t row_elems = H * D;
    const size_t  hd = static_cast<size_t>(impl_->cfg.host_kv_dim());
    const bool    is_wht4 = (impl_->cfg.host_quant == BasinHostQuant::kWhtInt4);
    const size_t  row_b = basinkv_packed_row_bytes(H, D, impl_->cfg.host_quant);
    const size_t  k_q_off  = 0u;
    const size_t  v_q_off  = static_cast<size_t>(H) * hd;
    const size_t  k_sc_off = 2u * static_cast<size_t>(H) * hd;
    const size_t  v_sc_off = k_sc_off + static_cast<size_t>(H) * sizeof(float);

    const int32_t start_blk     = first / B;
    const int32_t end_full_blks = end_pos / B;
    const int32_t open_rem      = end_pos % B;

    // Paged: map every touched block exclusively before writing (all or nothing). A shared block at
    // start_blk keeps its valid rows below `first`.
    if (impl_->S) {
        const int32_t keep = std::min(first, std::max(start_blk * B, st.host_valid_rows));
        impl_->prepare_write_range(st, start_blk, (end_pos - 1) / B + 1, keep, ms);
    }
    int8_t* ck  = impl_->cold_k(st);
    int8_t* cv  = impl_->cold_v(st);
    float*  csk = impl_->cold_sk(st);
    float*  csv = impl_->cold_sv(st);

    // Preserve any unsealed open-tail prefix [start_blk * B .. first) not yet in cold tier
    if ((first % B) != 0) {
        const int32_t miss_begin = std::max(start_blk * B, st.host_valid_rows);
        const int32_t miss_cnt   = first - miss_begin;
        if (miss_cnt > 0) {
            const int32_t cur_tail_slot = (st.seq_len <= W * B) ? start_blk : impl_->cfg.tail_slot();
            const size_t  src_row0 = static_cast<size_t>(cur_tail_slot) * static_cast<size_t>(B) +
                                     static_cast<size_t>(miss_begin - start_blk * B);
            const size_t  n_halves = static_cast<size_t>(miss_cnt) * static_cast<size_t>(row_elems);
            std::vector<uint16_t> hk(n_halves);
            std::vector<uint16_t> hv(n_halves);
            if (impl_->cfg.hot_is_q8()) {
                const size_t row_scales = static_cast<size_t>(row_elems >> 5);
                const size_t n_sc = static_cast<size_t>(miss_cnt) * row_scales;
                std::vector<int8_t>   qk(n_halves), qv(n_halves);
                std::vector<uint16_t> sk(n_sc), sv(n_sc);
                bck(cudaMemcpyAsync(qk.data(), st.hot_k_q8 + src_row0 * static_cast<size_t>(row_elems), n_halves, cudaMemcpyDeviceToHost, ms), "import_packed prefix d2h k_q8");
                bck(cudaMemcpyAsync(qv.data(), st.hot_v_q8 + src_row0 * static_cast<size_t>(row_elems), n_halves, cudaMemcpyDeviceToHost, ms), "import_packed prefix d2h v_q8");
                bck(cudaMemcpyAsync(sk.data(), st.hot_k_scale + src_row0 * row_scales, n_sc * sizeof(uint16_t), cudaMemcpyDeviceToHost, ms), "import_packed prefix d2h ks");
                bck(cudaMemcpyAsync(sv.data(), st.hot_v_scale + src_row0 * row_scales, n_sc * sizeof(uint16_t), cudaMemcpyDeviceToHost, ms), "import_packed prefix d2h vs");
                bck(cudaStreamSynchronize(ms), "import_packed prefix q8 sync");
                basinkv_dequant_q8_rows_to_f16(qk.data(), sk.data(), miss_cnt, H, D, hk.data());
                basinkv_dequant_q8_rows_to_f16(qv.data(), sv.data(), miss_cnt, H, D, hv.data());
            } else {
                bck(cudaMemcpyAsync(hk.data(), st.hot_k + src_row0 * static_cast<size_t>(row_elems),
                                    n_halves * sizeof(uint16_t), cudaMemcpyDeviceToHost, ms), "import_packed prefix d2h k");
                bck(cudaMemcpyAsync(hv.data(), st.hot_v + src_row0 * static_cast<size_t>(row_elems),
                                    n_halves * sizeof(uint16_t), cudaMemcpyDeviceToHost, ms), "import_packed prefix d2h v");
                bck(cudaStreamSynchronize(ms), "import_packed prefix sync");
            }

            for (int32_t t = 0; t < miss_cnt; ++t) {
                const int32_t log_row = miss_begin + t;
                const int32_t off = log_row - start_blk * B;
                for (int32_t h = 0; h < H; ++h) {
                    const uint16_t* k_src = hk.data() + (static_cast<size_t>(t) * static_cast<size_t>(H) +
                                                         static_cast<size_t>(h)) * static_cast<size_t>(D);
                    const uint16_t* v_src = hv.data() + (static_cast<size_t>(t) * static_cast<size_t>(H) +
                                                         static_cast<size_t>(h)) * static_cast<size_t>(D);
                    const size_t bidx = static_cast<size_t>(impl_->cold_index_or_throw(st, h, start_blk));
                    const size_t ti   = bidx * static_cast<size_t>(B) + static_cast<size_t>(off);
                    if (is_wht4) {
                        basinkv_quantize_vec_f16_wht4(k_src, impl_->h_wht_signs.data(), D,
                                                      reinterpret_cast<uint8_t*>(ck + ti * hd), csk + ti);
                        basinkv_quantize_vec_f16_wht4(v_src, impl_->h_wht_signs.data(), D,
                                                      reinterpret_cast<uint8_t*>(cv + ti * hd), csv + ti);
                    } else {
                        basinkv_quantize_vec_f16_int8(k_src, D, ck + ti * hd, csk + ti);
                        basinkv_quantize_vec_f16_int8(v_src, D, cv + ti * hd, csv + ti);
                    }
                }
            }
            st.host_valid_rows = first;
        }
    }

    // Scatter all `count` packed rows directly into cold tier (zero double-quantization)
    for (int32_t r = 0; r < count; ++r) {
        const int32_t log_row = first + r;
        const int32_t blk = log_row / B;
        const int32_t off = log_row - blk * B;
        const uint8_t* rp = src_host + static_cast<size_t>(r) * row_b;
        for (int32_t h = 0; h < H; ++h) {
            const size_t bidx = static_cast<size_t>(impl_->cold_index_or_throw(st, h, blk));
            const size_t ti   = bidx * static_cast<size_t>(B) + static_cast<size_t>(off);
            std::memcpy(ck + ti * hd, rp + k_q_off + static_cast<size_t>(h) * hd, hd);
            std::memcpy(cv + ti * hd, rp + v_q_off + static_cast<size_t>(h) * hd, hd);
            std::memcpy(csk + ti, rp + k_sc_off + static_cast<size_t>(h) * sizeof(float), sizeof(float));
            std::memcpy(csv + ti, rp + v_sc_off + static_cast<size_t>(h) * sizeof(float), sizeof(float));
        }
    }

    // Rebuild GPU block summary index (Quest or Sphere) for all newly completed blocks [start_blk .. end_full_blks)
    if (impl_->cfg.layer_has_summary(layer) && end_full_blks > start_blk) {
        const int32_t n_new_blks = end_full_blks - start_blk;
        const int32_t max_chunk_blks = std::max<int32_t>(1, 2048 / B);
        const int32_t chunk_blks = std::min<int32_t>(n_new_blks, max_chunk_blks);
        const size_t  chunk_rows = static_cast<size_t>(chunk_blks) * static_cast<size_t>(B);
        const size_t  f16_bytes  = chunk_rows * static_cast<size_t>(row_elems) * sizeof(half);
        const size_t  f32_bytes  = chunk_rows * static_cast<size_t>(row_elems) * sizeof(float);

        half  *tmp_k_f16 = nullptr, *tmp_v_f16 = nullptr;
        float *tmp_k_f32 = nullptr;
        try {
            bck(cudaMalloc(&tmp_k_f16, f16_bytes), "import_packed tmp_k_f16");
            bck(cudaMalloc(&tmp_v_f16, f16_bytes), "import_packed tmp_v_f16");
            bck(cudaMalloc(&tmp_k_f32, f32_bytes), "import_packed tmp_k_f32");
            for (int32_t blk = start_blk; blk < end_full_blks; blk += chunk_blks) {
                const int32_t nb = std::min(end_full_blks - blk, chunk_blks);
                const int32_t n_rows = nb * B;
                const int64_t elems  = static_cast<int64_t>(n_rows) * row_elems;
                impl_->materialize_from_host_f16(st, blk * B, n_rows, tmp_k_f16, tmp_v_f16, ms);
                f16_to_f32_kernel<<<static_cast<unsigned>((elems + 255) / 256), 256, 0, ms>>>(tmp_k_f16, tmp_k_f32, elems);
                bck(cudaGetLastError(), "import_packed f16_to_f32");
                impl_->launch_seal_prefill_blocks(st, tmp_k_f32, nullptr, blk, nb, 0, ms, /*write_host=*/false);
            }
            bck(cudaStreamSynchronize(ms), "import_packed seal sync");
        } catch (...) {
            (void) cudaStreamSynchronize(ms);
            if (tmp_k_f32) (void) cudaFree(tmp_k_f32);
            if (tmp_v_f16) (void) cudaFree(tmp_v_f16);
            if (tmp_k_f16) (void) cudaFree(tmp_k_f16);
            throw;
        }
        (void) cudaFree(tmp_k_f32);
        (void) cudaFree(tmp_v_f16);
        (void) cudaFree(tmp_k_f16);
    }

    // Update GPU hot slab, page tables, tail extrema, and device scalars
    const bool is_q8_hot = impl_->cfg.hot_is_q8();
    if (end_pos <= W * B) {
        // Case A: short context, 1:1 linear layout (preserve lossless [0 .. first) in hot slab)
        if (is_q8_hot) {
            impl_->materialize_from_host_to_hot_q8(st, first, count, first, ms);
            if (open_rem > 0) {
                const int32_t rem  = B - open_rem;
                const int64_t ztot = static_cast<int64_t>(rem) * row_elems;
                zero_q8_rows_kernel<<<static_cast<unsigned>((ztot + 255) / 256), 256, 0, ms>>>(
                    st.hot_k_q8, st.hot_v_q8, st.hot_k_scale, st.hot_v_scale,
                    static_cast<int64_t>(end_pos), rem, row_elems);
                bck(cudaGetLastError(), "import_packed short zero tail q8");
            }
        } else {
            const size_t dst_off = static_cast<size_t>(first) * static_cast<size_t>(row_elems);
            impl_->materialize_from_host_f16(st, first, count, st.hot_k + dst_off, st.hot_v + dst_off, ms);
            if (open_rem > 0) {
                const int32_t rem  = B - open_rem;
                const int64_t ztot = static_cast<int64_t>(rem) * row_elems;
                zero_f16_rows_kernel<<<static_cast<unsigned>((ztot + 255) / 256), 256, 0, ms>>>(
                    st.hot_k, st.hot_v, static_cast<int64_t>(end_pos), rem, row_elems);
                bck(cudaGetLastError(), "import_packed short zero tail");
            }
        }
        const int32_t n_blks = (end_pos + B - 1) / B;
        std::vector<int32_t> g2c(static_cast<size_t>(H) * W, -1);
        std::vector<int32_t> c2g(static_cast<size_t>(H) * M, -1);
        std::vector<int64_t> lrs(static_cast<size_t>(H) * W, st.step);
        for (int32_t h = 0; h < H; ++h) {
            for (int32_t b = 0; b < n_blks; ++b) {
                g2c[static_cast<size_t>(h) * W + b] = b;
                c2g[static_cast<size_t>(h) * M + b] = b;
            }
        }
        bck(cudaMemcpyAsync(st.gpu_to_cpu, g2c.data(), g2c.size() * sizeof(int32_t), cudaMemcpyHostToDevice, ms), "import_packed short g2c");
        bck(cudaMemcpyAsync(st.cpu_to_gpu, c2g.data(), c2g.size() * sizeof(int32_t), cudaMemcpyHostToDevice, ms), "import_packed short c2g");
        bck(cudaMemcpyAsync(st.last_selected_step, lrs.data(), lrs.size() * sizeof(int64_t), cudaMemcpyHostToDevice, ms), "import_packed short lrs");
        if (st.tail_k_min != nullptr) {
            const int32_t last_blk = (end_pos - 1) / B;
            const int32_t valid_in_last = (open_rem > 0) ? open_rem : B;
            const int64_t tot = static_cast<int64_t>(H) * D;
            if (is_q8_hot) {
                recompute_tail_extrema_q8_kernel<<<static_cast<unsigned>((tot + 255) / 256), 256, 0, ms>>>(
                    st.hot_k_q8, st.hot_k_scale, st.tail_k_min, st.tail_k_max, H, B, D, last_blk, valid_in_last);
            } else {
                recompute_tail_extrema_kernel<<<static_cast<unsigned>((tot + 255) / 256), 256, 0, ms>>>(
                    st.hot_k, st.tail_k_min, st.tail_k_max, H, B, D, last_blk, valid_in_last);
            }
            bck(cudaGetLastError(), "import_packed short tail extrema");
        }
        set_scalars_kernel<<<1, 1, 0, ms>>>(st.d_seq_len, end_pos, st.d_step, st.step,
                                            st.d_eff_pos, static_cast<long long>(end_pos - 1));
        bck(cudaGetLastError(), "import_packed short scalars");
        bck(cudaStreamSynchronize(ms), "import_packed short sync");
        st.seq_len = end_pos;
        st.flushed_blks = end_full_blks;
        st.host_valid_rows = end_pos;
    } else if (st.seq_len > W * B && (first % B) != 0 && start_blk == end_full_blks && open_rem > 0) {
        // Case B: intra-tail sparse extension without completing the open block
        const int32_t tslot = impl_->cfg.tail_slot();
        const int64_t dst_row0 = static_cast<int64_t>(tslot) * B + (first % B);
        const int32_t rem  = B - open_rem;
        const int64_t ztot = static_cast<int64_t>(rem) * row_elems;
        if (is_q8_hot) {
            impl_->materialize_from_host_to_hot_q8(st, first, count, dst_row0, ms);
            zero_q8_rows_kernel<<<static_cast<unsigned>((ztot + 255) / 256), 256, 0, ms>>>(
                st.hot_k_q8, st.hot_v_q8, st.hot_k_scale, st.hot_v_scale,
                static_cast<int64_t>(tslot) * B + open_rem, rem, row_elems);
        } else {
            const size_t dst_off = static_cast<size_t>(dst_row0) * static_cast<size_t>(row_elems);
            impl_->materialize_from_host_f16(st, first, count, st.hot_k + dst_off, st.hot_v + dst_off, ms);
            zero_f16_rows_kernel<<<static_cast<unsigned>((ztot + 255) / 256), 256, 0, ms>>>(
                st.hot_k, st.hot_v, static_cast<int64_t>(tslot) * B + open_rem, rem, row_elems);
        }
        if (st.tail_k_min != nullptr) {
            const int64_t tot = static_cast<int64_t>(H) * D;
            if (is_q8_hot) {
                recompute_tail_extrema_q8_kernel<<<static_cast<unsigned>((tot + 255) / 256), 256, 0, ms>>>(
                    st.hot_k_q8, st.hot_k_scale, st.tail_k_min, st.tail_k_max, H, B, D, tslot, open_rem);
            } else {
                recompute_tail_extrema_kernel<<<static_cast<unsigned>((tot + 255) / 256), 256, 0, ms>>>(
                    st.hot_k, st.tail_k_min, st.tail_k_max, H, B, D, tslot, open_rem);
            }
        }
        const long long eff = static_cast<long long>(W - 1) * B + (open_rem - 1);
        set_scalars_kernel<<<1, 1, 0, ms>>>(st.d_seq_len, end_pos, st.d_step, st.step, st.d_eff_pos, eff);
        bck(cudaGetLastError(), "import_packed intra-tail");
        bck(cudaStreamSynchronize(ms), "import_packed intra-tail sync");
        st.seq_len = end_pos;
        st.host_valid_rows = end_pos;
    } else {
        // Case C: sparse steady state (including crossing W * B or advancing across a block boundary)
        const int32_t tslot = impl_->cfg.tail_slot();
        if (open_rem > 0) {
            if (is_q8_hot) {
                impl_->materialize_from_host_to_hot_q8(st, end_full_blks * B, open_rem,
                                                       static_cast<int64_t>(tslot) * B, ms);
            } else {
                const size_t dst_off = static_cast<size_t>(tslot) * static_cast<size_t>(B) * static_cast<size_t>(row_elems);
                impl_->materialize_from_host_f16(st, end_full_blks * B, open_rem,
                                                 st.hot_k + dst_off, st.hot_v + dst_off, ms);
            }
        }
        impl_->rebuild_hot_slab_for_len(layer, end_pos, /*preserve_sparse=*/true,
                                        (open_rem > 0) ? tslot : -1, ms);
        bck(cudaStreamSynchronize(ms), "import_packed sparse sync");
        st.host_valid_rows = end_pos;
    }
}

// ---- Test & diagnostic helpers ----

void BasinKvPool::score_layer_f32(int32_t layer, const float* q_f32, float* scores_out_dev, void* stream) {
    impl_->validate_layer(layer);
    ScopedDevice dev(impl_->cfg.device_id);
    cudaStream_t s = to_stream(stream);
    wait_layer_ready(layer, stream);
    impl_->sync_layer_if_dirty(layer, s);
    const LayerState& st = impl_->layers[static_cast<size_t>(layer)];
    const int32_t nb = (st.seq_len + impl_->cfg.block_size - 1) / impl_->cfg.block_size;
    const int32_t elig_end = std::min<int32_t>(impl_->cfg.max_blocks(), std::max<int32_t>(0, nb - impl_->cfg.local_blocks));
    impl_->launch_score(layer, q_f32, scores_out_dev, impl_->cfg.sink_blocks, elig_end, nullptr, s);
}

void BasinKvPool::run_select_from_scores(int32_t layer, const float* scores_dev,
                                         int32_t elig_start, int32_t elig_end, int64_t step,
                                         int32_t cap_override, void* stream) {
    impl_->validate_layer(layer);
    ScopedDevice dev(impl_->cfg.device_id);
    cudaStream_t s = to_stream(stream);
    wait_layer_ready(layer, stream);
    LayerState& st = impl_->layers[static_cast<size_t>(layer)];
    const int32_t eff_cap = (cap_override >= 0) ? std::min<int32_t>(cap_override, kMaxTransferCap)
                                                : std::min<int32_t>(impl_->cfg.transfer_cap, kMaxTransferCap);
    topk_evict_rebind_kernel<<<static_cast<unsigned>(impl_->cfg.n_head_kv), 256, 0, s>>>(
        scores_dev, st.gpu_to_cpu, st.cpu_to_gpu, st.last_selected_step,
        st.src_cpu_blocks, st.dst_gpu_slots, st.admit_valid, st.admitted_counter,
        impl_->cfg.n_head_kv, impl_->cfg.max_blocks(), impl_->cfg.resident_blocks(),
        impl_->cfg.block_size, impl_->cfg.local_blocks, impl_->cfg.sink_blocks,
        impl_->cfg.local_slot_start(), elig_start, elig_end,
        nullptr, nullptr, eff_cap, step, impl_->cfg.successor_cofetch);
    bck(cudaGetLastError(), "run_select_from_scores");
}

void BasinKvPool::read_page_tables(int32_t layer, std::vector<int32_t>& gpu_to_cpu,
                                   std::vector<int32_t>& cpu_to_gpu, void* stream) {
    impl_->validate_layer(layer);
    ScopedDevice dev(impl_->cfg.device_id);
    cudaStream_t s = to_stream(stream);
    wait_layer_ready(layer, stream);
    impl_->fence_writers(s);
    const LayerState& st = impl_->layers[static_cast<size_t>(layer)];
    gpu_to_cpu.resize(static_cast<size_t>(impl_->cfg.n_head_kv) * impl_->cfg.resident_blocks());
    cpu_to_gpu.resize(static_cast<size_t>(impl_->cfg.n_head_kv) * impl_->cfg.max_blocks());
    bck(cudaMemcpyAsync(gpu_to_cpu.data(), st.gpu_to_cpu, gpu_to_cpu.size() * sizeof(int32_t), cudaMemcpyDeviceToHost, s), "read g2c");
    bck(cudaMemcpyAsync(cpu_to_gpu.data(), st.cpu_to_gpu, cpu_to_gpu.size() * sizeof(int32_t), cudaMemcpyDeviceToHost, s), "read c2g");
    bck(cudaStreamSynchronize(s), "read_page_tables sync");
}

void BasinKvPool::read_quest_index(int32_t layer, std::vector<int8_t>& k_min, std::vector<int8_t>& k_max,
                                   std::vector<float>& k_min_scale, std::vector<float>& k_max_scale, void* stream) {
    impl_->validate_layer(layer);
    if (impl_->cfg.index_mode != BasinIndexMode::kQuestInt8)
        throw std::logic_error("BasinKV: read_quest_index called in non-Quest mode");
    if (!impl_->layers[static_cast<size_t>(layer)].idx_k_min)
        throw std::logic_error("BasinKV: read_quest_index on a layer without a block summary index");
    ScopedDevice dev(impl_->cfg.device_id);
    cudaStream_t s = to_stream(stream);
    wait_layer_ready(layer, stream);
    impl_->fence_writers(s);
    const LayerState& st = impl_->layers[static_cast<size_t>(layer)];
    const size_t hm = static_cast<size_t>(impl_->cfg.n_head_kv) * impl_->cfg.max_blocks();
    k_min.resize(hm * impl_->cfg.head_dim);
    k_max.resize(hm * impl_->cfg.head_dim);
    k_min_scale.resize(hm);
    k_max_scale.resize(hm);
    bck(cudaMemcpyAsync(k_min.data(), st.idx_k_min, k_min.size(), cudaMemcpyDeviceToHost, s), "read idx_k_min");
    bck(cudaMemcpyAsync(k_max.data(), st.idx_k_max, k_max.size(), cudaMemcpyDeviceToHost, s), "read idx_k_max");
    bck(cudaMemcpyAsync(k_min_scale.data(), st.idx_smin, hm * sizeof(float), cudaMemcpyDeviceToHost, s), "read idx_smin");
    bck(cudaMemcpyAsync(k_max_scale.data(), st.idx_smax, hm * sizeof(float), cudaMemcpyDeviceToHost, s), "read idx_smax");
    bck(cudaStreamSynchronize(s), "read_quest_index sync");
}

void BasinKvPool::read_sphere_index(int32_t layer, std::vector<uint8_t>& packed, std::vector<float>& scale,
                                    std::vector<uint16_t>& radii_f16, void* stream) {
    impl_->validate_layer(layer);
    if (impl_->cfg.index_mode != BasinIndexMode::kSphereInt4)
        throw std::logic_error("BasinKV: read_sphere_index called in non-Sphere mode");
    if (!impl_->layers[static_cast<size_t>(layer)].sphere_packed)
        throw std::logic_error("BasinKV: read_sphere_index on a layer without a block summary index");
    ScopedDevice dev(impl_->cfg.device_id);
    cudaStream_t s = to_stream(stream);
    wait_layer_ready(layer, stream);
    impl_->fence_writers(s);
    const LayerState& st = impl_->layers[static_cast<size_t>(layer)];
    const size_t hm = static_cast<size_t>(impl_->cfg.n_head_kv) * impl_->cfg.max_blocks();
    packed.resize(hm * (impl_->cfg.head_dim / 2));
    scale.resize(hm);
    radii_f16.resize(hm * 2);
    bck(cudaMemcpyAsync(packed.data(), st.sphere_packed, packed.size(), cudaMemcpyDeviceToHost, s), "read sphere_packed");
    bck(cudaMemcpyAsync(scale.data(), st.sphere_scale, hm * sizeof(float), cudaMemcpyDeviceToHost, s), "read sphere_scale");
    bck(cudaMemcpyAsync(radii_f16.data(), st.sphere_radii, hm * 2 * sizeof(uint16_t), cudaMemcpyDeviceToHost, s), "read sphere_radii");
    bck(cudaStreamSynchronize(s), "read_sphere_index sync");
}

uint64_t BasinKvPool::read_admitted_count(int32_t layer, void* stream) {
    impl_->validate_layer(layer);
    ScopedDevice dev(impl_->cfg.device_id);
    cudaStream_t s = to_stream(stream);
    wait_layer_ready(layer, stream);
    impl_->fence_writers(s);
    uint64_t val = 0;
    bck(cudaMemcpyAsync(&val, impl_->layers[static_cast<size_t>(layer)].admitted_counter,
                        sizeof(uint64_t), cudaMemcpyDeviceToHost, s), "read admitted_counter");
    bck(cudaStreamSynchronize(s), "read_admitted_count sync");
    return val;
}

// ---- Paged shared cold-block pool: per-pool API ----

int32_t BasinKvPool::blocks_needed(int32_t tokens) const noexcept {
    if (!impl_ || !impl_->initialized || !impl_->S || tokens <= 0) return 0;
    const int64_t B = impl_->cfg.block_size;
    int64_t need = 0;
    for (const LayerState& st : impl_->layers) {
        if (st.device_state_dirty) {
            need += (tokens + B - 1) / B + 1;
        } else {
            // Block boundaries in [seq_len, seq_len + tokens], excluding 0: covers a pending tail
            // flush, decode flushes and prefill seals.
            const int64_t lo = std::max<int64_t>(st.seq_len, 1);
            const int64_t hi = static_cast<int64_t>(st.seq_len) + tokens;
            need += std::max<int64_t>(0, hi / B - (lo - 1) / B);
        }
    }
    return static_cast<int32_t>(std::min<int64_t>(need, INT32_MAX));
}

int32_t BasinKvPool::blocks_needed_to(int32_t end_len) const noexcept {
    if (!impl_ || !impl_->initialized || !impl_->S || end_len <= 0) return 0;
    const int64_t B = impl_->cfg.block_size;
    const int32_t M = impl_->cfg.max_blocks();
    const int32_t clamped_end = std::min<int32_t>(end_len, impl_->cfg.max_seq_len);
    const BasinKvBlockStore::Impl* S = impl_->S;
    int64_t need = 0;
    for (const LayerState& st : impl_->layers) {
        // Every block boundary a write up to clamped_end can cross on this layer (the host seq_len is a
        // lower bound when the device is ahead, so a lagging layer such as MTP, a pad or a DFlash2/window
        // write is covered), plus one for a shared (CoW) block that a write or boundary re-commit must copy.
        if (!st.device_state_dirty) {
            const int32_t end_full = std::min<int32_t>(M, static_cast<int32_t>(static_cast<int64_t>(clamped_end) / B));
            const int32_t b_start = std::clamp<int32_t>(st.flushed_blks, 0, M);
            // H1: An unflushed partial tail block already exclusively mapped by import_rows_packed()
            // is reused in place rather than allocating a new physical block.
            for (int32_t b = b_start; b < end_full; ++b) {
                const int32_t phys = st.h_block_table ? st.h_block_table[b] : -1;
                if (phys < 0 || phys >= S->P || S->h_refcount[phys] > 1) ++need;
            }
            if (st.h_block_table && st.seq_len > 0 && clamped_end > st.seq_len) {
                const int32_t last = (st.seq_len - 1) / static_cast<int32_t>(B);
                if (last >= 0 && last < M) {
                    const int32_t phys = st.h_block_table[last];
                    const bool shared = phys >= 0 && phys < S->P && S->h_refcount[phys] > 1;
                    if (shared) {
                        if ((st.seq_len % B) != 0) {
                            if (last >= end_full) ++need;
                        } else if (last < st.flushed_blks) {
                            // Decode at pos == st.seq_len re-commits prev_blk = last and CoW-copies it if shared.
                            ++need;
                        }
                    }
                }
            }
        } else {
            const int64_t lo = std::max<int64_t>(st.seq_len, 1);
            const int64_t crosses = std::max<int64_t>(0, static_cast<int64_t>(clamped_end) / B - (lo - 1) / B);
            need += crosses;
            if (st.h_block_table && st.seq_len > 0 && (st.seq_len % B) != 0 && crosses == 0) {
                const int32_t last = (st.seq_len - 1) / static_cast<int32_t>(B);
                if (last >= 0 && last < M) {
                    const int32_t phys = st.h_block_table[last];
                    if (phys >= 0 && phys < S->P && S->h_refcount[phys] > 1) ++need;
                }
            }
        }
    }
    return static_cast<int32_t>(std::min<int64_t>(need, INT32_MAX));
}

void BasinKvPool::preflight_import_all_layers(int32_t first, int32_t count, int32_t pad_layer, void* main_stream) {
    if (!impl_ || !impl_->initialized || !impl_->S || count <= 0) return;
    if (first < 0 || first > impl_->cfg.max_seq_len || count > impl_->cfg.max_seq_len - first)
        throw std::out_of_range("BasinKV: preflight_import_all_layers exceeds max_seq_len");
    ScopedDevice dev(impl_->cfg.device_id);
    cudaStream_t ms = to_stream(main_stream);
    BasinKvBlockStore::Impl* S = impl_->S;
    join_all_pending(main_stream);
    impl_->fence_writers(ms);
    impl_->sync_all_if_dirty(ms);
    S->sync(ms, /*throw_on_oom=*/false);
    S->throw_if_lost(/*before_change=*/true);

    const int32_t B = impl_->cfg.block_size;
    const int32_t M = impl_->cfg.max_blocks();
    const int32_t L = impl_->cfg.n_layers;
    const int32_t end_pos = first + count;
    const int32_t b1 = std::min<int32_t>(M, (end_pos - 1) / B + 1);

    for (int32_t l = 0; l < L; ++l) {
        const LayerState& st = impl_->layers[static_cast<size_t>(l)];
        if (l != pad_layer && first > st.seq_len)
            throw std::invalid_argument("BasinKV: non-contiguous packed import (first > seq_len)");
    }

    std::unordered_map<int32_t, int32_t> snap_refs;
    for (const auto& kv : S->snaps)
        for (const CowLayerSnap& ls : kv.second.layers)
            for (int32_t phys : ls.phys) ++snap_refs[phys];

    std::vector<int32_t> trunc_keep(static_cast<size_t>(L), M);
    std::unordered_map<int32_t, int32_t> trunc_refs;
    for (int32_t l = 0; l < L; ++l) {
        const LayerState& st = impl_->layers[static_cast<size_t>(l)];
        if (first < st.seq_len) {
            const int32_t keep = (first <= 0)
                ? 0
                : (std::max((first / B) * B, std::min(st.host_valid_rows, first)) + B - 1) / B;
            trunc_keep[static_cast<size_t>(l)] = std::clamp<int32_t>(keep, 0, M);
            for (int32_t b = trunc_keep[static_cast<size_t>(l)]; b < M; ++b) {
                const int32_t phys = st.h_block_table[b];
                if (phys >= 0 && phys < S->P) ++trunc_refs[phys];
            }
        }
    }

    const auto lookup = [](const std::unordered_map<int32_t, int32_t>& m, int32_t k) -> int32_t {
        const auto it = m.find(k);
        return it == m.end() ? 0 : it->second;
    };
    int64_t need_now = 0;
    int64_t need_after_evict = 0;
    std::unordered_map<int32_t, int32_t> cow_dec_now;
    std::unordered_map<int32_t, int32_t> cow_dec_evict;
    for (int32_t l = 0; l < L; ++l) {
        const LayerState& st = impl_->layers[static_cast<size_t>(l)];
        int32_t b0 = first / B;
        if (l == pad_layer && st.seq_len < first) {
            // Padding [st.seq_len, first) flushes any pending completed decode tail at st.flushed_blks
            // and seals every completed block up to `first` before importing [first / B, b1).
            b0 = st.flushed_blks;
        } else if (st.seq_len == first && st.seq_len > 0 && (st.seq_len % B) == 0 &&
                   st.flushed_blks < st.seq_len / B) {
            // H1: import_rows_packed() flushes an unflushed completed decode tail block (`first / B - 1`)
            // via ensure_completed_tail_flushed() before importing [first / B, b1).
            b0 = st.flushed_blks;
        }
        b0 = std::clamp<int32_t>(b0, 0, M);
        for (int32_t b = b0; b < b1; ++b) {
            const int32_t op = (b < trunc_keep[static_cast<size_t>(l)]) ? st.h_block_table[b] : -1;
            if (op < 0) {
                ++need_now;
                ++need_after_evict;
            } else {
                const int32_t rc_t = S->h_refcount[op] - lookup(trunc_refs, op);
                if (rc_t - lookup(cow_dec_now, op) > 1) {
                    ++need_now;
                    ++cow_dec_now[op];
                }
                if (rc_t - lookup(snap_refs, op) - lookup(cow_dec_evict, op) > 1) {
                    ++need_after_evict;
                    ++cow_dec_evict[op];
                }
            }
        }
    }
    if (need_now == 0) return;

    std::unordered_map<int32_t, int32_t> extra_refs = snap_refs;
    for (const auto& pr : trunc_refs) extra_refs[pr.first] += pr.second;
    int64_t reclaimable = *S->h_free_top;
    for (const auto& pr : extra_refs)
        if (pr.first >= 0 && pr.first < S->P && S->h_refcount[pr.first] == pr.second) ++reclaimable;
    const int64_t from_promise = std::min<int64_t>(need_after_evict, S->op_left);
    const int64_t need_total = (need_after_evict > 0) ? (need_after_evict + (S->op_left - from_promise)) : 0;
    if (reclaimable < need_total) {
        throw BasinKvPoolExhausted("BasinKV paged cold pool exhausted while restoring rows: need " +
                                   std::to_string(need_after_evict) + " blocks, " +
                                   std::to_string(*S->h_free_top) + " free of " + std::to_string(S->P));
    }
}

int32_t BasinKvPool::seq_tag() const noexcept { return impl_ ? impl_->seq_tag : -1; }

void BasinKvPool::set_seq_tag(int32_t tag) noexcept {
    if (impl_) impl_->seq_tag = tag;
}

uint64_t BasinKvPool::capture_prefix_cow(int32_t prefix_len, void* main_stream) {
    if (!impl_->initialized || !impl_->S) return 0;
    if (prefix_len <= 0 || prefix_len > impl_->cfg.max_seq_len)
        throw std::out_of_range("BasinKV: capture_prefix_cow prefix_len out of range");
    ScopedDevice dev(impl_->cfg.device_id);
    cudaStream_t ms = to_stream(main_stream);
    join_all_pending(main_stream);
    impl_->fence_writers(ms);
    impl_->sync_all_if_dirty(ms);
    // The tail flush below may take blocks: promise them first (throws before any change when short).
    int32_t longest = 0;
    for (const LayerState& st : impl_->layers) longest = std::max(longest, st.seq_len);
    store()->reserve_for_pools({this}, {longest}, main_stream);
    bool longer = false;
    for (const LayerState& st : impl_->layers) longer = longer || st.seq_len > prefix_len;
    if (!longer) return capture_raw_cow(prefix_len, main_stream);
    // The snapshot holds only [0, prefix_len): park the whole sequence in a temporary snapshot, cut it to
    // the prefix, capture that, then put the whole sequence back.
    const uint64_t full = capture_raw_cow(longest, main_stream);
    uint64_t id = 0;
    try {
        truncate_all(prefix_len, main_stream);
        id = capture_raw_cow(prefix_len, main_stream);
    } catch (...) {
        try { mount_prefix_cow(full, -1, main_stream); } catch (...) {}
        store()->release_prefix(full, main_stream);
        throw;
    }
    try {
        mount_prefix_cow(full, -1, main_stream);
    } catch (...) {
        store()->release_prefix(id, main_stream);
        store()->release_prefix(full, main_stream);
        throw;
    }
    store()->release_prefix(full, main_stream);
    return id;
}

uint64_t BasinKvPool::capture_raw_cow(int32_t prefix_len, void* main_stream) {
    ScopedDevice dev(impl_->cfg.device_id);
    cudaStream_t ms = to_stream(main_stream);
    BasinKvBlockStore::Impl* S = impl_->S;
    join_all_pending(main_stream);
    impl_->fence_writers(ms);
    impl_->sync_all_if_dirty(ms);
    for (LayerState& st : impl_->layers) impl_->ensure_completed_tail_flushed(st, ms);
    S->fence(ms);

    const BasinKvConfig& c = impl_->cfg;
    const size_t H = static_cast<size_t>(c.n_head_kv), D = static_cast<size_t>(c.head_dim);
    const size_t W = static_cast<size_t>(c.resident_blocks()), M = static_cast<size_t>(c.max_blocks());
    const int32_t B = c.block_size;
    const size_t row_elems = H * D;
    const bool is_q8 = c.hot_is_q8();
    auto d2h = [&](std::vector<uint8_t>& out, const void* src, size_t bytes) {
        if (bytes == 0) return;
        const size_t at = out.size();
        out.resize(at + bytes);
        bck(cudaMemcpyAsync(out.data() + at, src, bytes, cudaMemcpyDeviceToHost, ms), "cow capture d2h");
    };

    CowSnapshot snap;
    snap.prefix_len = prefix_len;
    snap.n_layers = c.n_layers;
    snap.n_head_kv = c.n_head_kv;
    snap.head_dim = c.head_dim;
    snap.rope_dim = c.effective_rope_dim();
    snap.block_size = c.block_size;
    snap.resident_blocks = c.resident_blocks();
    snap.sink_blocks = c.sink_blocks;
    snap.sparse_blocks = c.sparse_blocks;
    snap.local_blocks = c.local_blocks;
    snap.max_seq_len = c.max_seq_len;
    snap.max_blocks = c.max_blocks();
    snap.summary_first_layer = c.summary_first_layer;
    snap.wht_seed = c.wht_seed;
    snap.index_mode = c.index_mode;
    snap.host_quant = c.host_quant;
    snap.hot_quant = c.hot_quant;
    snap.layers.resize(static_cast<size_t>(c.n_layers));
    for (int32_t l = 0; l < c.n_layers; ++l) {
        const LayerState& st = impl_->layers[static_cast<size_t>(l)];
        CowLayerSnap& ls = snap.layers[static_cast<size_t>(l)];
        ls.seq_len = st.seq_len;
        if (st.seq_len <= 0) continue;
        ls.flushed_blks = st.flushed_blks;
        ls.host_valid_rows = st.host_valid_rows;
        ls.step = st.step;
        const int32_t host_blks = std::clamp<int32_t>(
            std::max(st.flushed_blks, (st.host_valid_rows + B - 1) / B), 0, c.max_blocks());
        ls.phys.reserve(static_cast<size_t>(host_blks));
        for (int32_t b = 0; b < host_blks; ++b) {
            const int32_t phys = st.h_block_table[b];
            if (phys < 0) throw std::logic_error("BasinKV: capture_prefix_cow found an unmapped cold block");
            ls.phys.push_back(phys);
        }
        const int64_t wb = static_cast<int64_t>(W) * B;
        ls.hot_rows = static_cast<int32_t>(st.seq_len <= wb
            ? std::min<int64_t>(wb, ((st.seq_len + B - 1) / B) * static_cast<int64_t>(B)) : wb);
        const size_t hr = static_cast<size_t>(ls.hot_rows);
        if (is_q8) {
            const size_t sc_row = (row_elems / 32) * sizeof(uint16_t);
            ls.hot.reserve(hr * (2u * row_elems + 2u * sc_row));
            d2h(ls.hot, st.hot_k_q8, hr * row_elems);
            d2h(ls.hot, st.hot_v_q8, hr * row_elems);
            d2h(ls.hot, st.hot_k_scale, hr * sc_row);
            d2h(ls.hot, st.hot_v_scale, hr * sc_row);
        } else {
            ls.hot.reserve(hr * 2u * row_elems * sizeof(uint16_t));
            d2h(ls.hot, st.hot_k, hr * row_elems * sizeof(uint16_t));
            d2h(ls.hot, st.hot_v, hr * row_elems * sizeof(uint16_t));
        }
        const size_t fb = static_cast<size_t>(std::max(0, st.flushed_blks));
        if (fb > 0) {
            if (st.idx_k_min) {
                ls.index.reserve(H * fb * (2u * D + 2u * sizeof(float)));
            } else if (st.sphere_packed) {
                ls.index.reserve(H * fb * ((D / 2) + sizeof(float) + 2u * sizeof(uint16_t)));
            }
        }
        for (size_t h = 0; h < H && fb > 0; ++h) {
            const size_t hm = h * M;
            if (st.idx_k_min) {
                d2h(ls.index, st.idx_k_min + hm * D, fb * D);
                d2h(ls.index, st.idx_k_max + hm * D, fb * D);
                d2h(ls.index, st.idx_smin + hm, fb * sizeof(float));
                d2h(ls.index, st.idx_smax + hm, fb * sizeof(float));
            } else if (st.sphere_packed) {
                d2h(ls.index, st.sphere_packed + hm * (D / 2), fb * (D / 2));
                d2h(ls.index, st.sphere_scale + hm, fb * sizeof(float));
                d2h(ls.index, st.sphere_radii + hm * 2, fb * 2 * sizeof(uint16_t));
            }
        }
        ls.g2c.resize(H * W);
        ls.c2g.resize(H * M);
        ls.lrs.resize(H * W);
        bck(cudaMemcpyAsync(ls.g2c.data(), st.gpu_to_cpu, ls.g2c.size() * sizeof(int32_t), cudaMemcpyDeviceToHost, ms), "cow g2c");
        bck(cudaMemcpyAsync(ls.c2g.data(), st.cpu_to_gpu, ls.c2g.size() * sizeof(int32_t), cudaMemcpyDeviceToHost, ms), "cow c2g");
        bck(cudaMemcpyAsync(ls.lrs.data(), st.last_selected_step, ls.lrs.size() * sizeof(int64_t), cudaMemcpyDeviceToHost, ms), "cow lrs");
        bck(cudaMemcpyAsync(&ls.admitted, st.admitted_counter, sizeof(uint64_t), cudaMemcpyDeviceToHost, ms), "cow admitted");
        if (st.tail_k_min) {
            ls.tail_min.resize(H * D);
            ls.tail_max.resize(H * D);
            bck(cudaMemcpyAsync(ls.tail_min.data(), st.tail_k_min, H * D * sizeof(float), cudaMemcpyDeviceToHost, ms), "cow tail_min");
            bck(cudaMemcpyAsync(ls.tail_max.data(), st.tail_k_max, H * D * sizeof(float), cudaMemcpyDeviceToHost, ms), "cow tail_max");
        }
        snap.bytes += ls.hot.size() + ls.index.size() + ls.phys.size() * sizeof(int32_t) +
                      (ls.g2c.size() + ls.c2g.size()) * sizeof(int32_t) + ls.lrs.size() * sizeof(int64_t) +
                      (ls.tail_min.size() + ls.tail_max.size()) * sizeof(float);
    }
    if (ms) bck(cudaStreamSynchronize(ms), "cow capture sync");
    else    bck(cudaDeviceSynchronize(), "cow capture sync");

    // M3 & M4: Allocate the unique ID and insert the map node BEFORE mutating refcounts so any
    // std::bad_alloc during emplace leaves allocator state untouched; roll back cleanly if VRAM push fails.
    const uint64_t id = g_next_cow_snap_id.fetch_add(1, std::memory_order_relaxed) + 1;
    snap.lru_tick = ++S->lru_clock;
    auto [it, inserted] = S->snaps.emplace(id, std::move(snap));
    (void) inserted;
    const CowSnapshot& stored = it->second;
    for (const CowLayerSnap& ls : stored.layers)
        for (int32_t phys : ls.phys) S->incref(phys);
    try {
        S->push_meta_if_dirty(ms);
    } catch (...) {
        for (const CowLayerSnap& ls : stored.layers)
            for (int32_t phys : ls.phys) S->decref_no_throw(phys);
        S->push_meta_no_throw();
        S->snaps.erase(it);
        throw;
    }
    return id;
}

bool BasinKvPool::mount_prefix_cow(uint64_t id, int32_t target_len, void* main_stream) {
    if (!impl_->initialized || !impl_->S || id == 0) return false;
    BasinKvBlockStore::Impl* S = impl_->S;
    auto it = S->snaps.find(id);
    if (it == S->snaps.end()) return false;
    CowSnapshot& snap = it->second;
    if (!snap.layout_matches(impl_->cfg)) return false;
    snap.lru_tick = ++S->lru_clock;

    ScopedDevice dev(impl_->cfg.device_id);
    cudaStream_t ms = to_stream(main_stream);
    join_all_pending(main_stream);
    impl_->fence_writers(ms);
    impl_->sync_all_if_dirty(ms);
    S->fence(ms);

    const BasinKvConfig& c = impl_->cfg;
    const size_t H = static_cast<size_t>(c.n_head_kv), D = static_cast<size_t>(c.head_dim);
    const size_t W = static_cast<size_t>(c.resident_blocks()), M = static_cast<size_t>(c.max_blocks());
    const int32_t B = c.block_size;
    const size_t row_elems = H * D;
    const bool is_q8 = c.hot_is_q8();
    const size_t slab_rows = W * static_cast<size_t>(B);

    for (int32_t l = 0; l < c.n_layers; ++l) {
        LayerState& st = impl_->layers[static_cast<size_t>(l)];
        const CowLayerSnap& ls = snap.layers[static_cast<size_t>(l)];
        if (ls.seq_len <= 0) {
            reset_layer(l, main_stream);
            continue;
        }
        for (int32_t b = 0; b < c.max_blocks(); ++b) {
            const int32_t old = st.h_block_table[b];
            if (old >= 0) {
                st.h_block_table[b] = -1;
                S->decref(old);
            }
        }
        for (size_t b = 0; b < ls.phys.size(); ++b) {
            st.h_block_table[b] = ls.phys[b];
            S->incref(ls.phys[b]);
        }
        impl_->push_block_table(st, 0, c.max_blocks(), ms);
        const uint8_t* src = ls.hot.data();
        const size_t hr = static_cast<size_t>(ls.hot_rows);
        auto h2d = [&](void* dst, size_t bytes) {
            if (bytes == 0) return;
            bck(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, ms), "cow mount h2d");
            src += bytes;
        };
        if (is_q8) {
            const size_t sc_row = (row_elems / 32) * sizeof(uint16_t);
            h2d(st.hot_k_q8, hr * row_elems);
            h2d(st.hot_v_q8, hr * row_elems);
            h2d(st.hot_k_scale, hr * sc_row);
            h2d(st.hot_v_scale, hr * sc_row);
            if (hr < slab_rows) {
                bck(cudaMemsetAsync(st.hot_k_q8 + hr * row_elems, 0, (slab_rows - hr) * row_elems, ms), "cow zero k_q8");
                bck(cudaMemsetAsync(st.hot_v_q8 + hr * row_elems, 0, (slab_rows - hr) * row_elems, ms), "cow zero v_q8");
                bck(cudaMemsetAsync(reinterpret_cast<uint8_t*>(st.hot_k_scale) + hr * sc_row, 0, (slab_rows - hr) * sc_row, ms), "cow zero ks");
                bck(cudaMemsetAsync(reinterpret_cast<uint8_t*>(st.hot_v_scale) + hr * sc_row, 0, (slab_rows - hr) * sc_row, ms), "cow zero vs");
            }
        } else {
            h2d(st.hot_k, hr * row_elems * sizeof(half));
            h2d(st.hot_v, hr * row_elems * sizeof(half));
            if (hr < slab_rows) {
                const size_t rest = (slab_rows - hr) * row_elems * sizeof(half);
                bck(cudaMemsetAsync(st.hot_k + hr * row_elems, 0, rest, ms), "cow zero k");
                bck(cudaMemsetAsync(st.hot_v + hr * row_elems, 0, rest, ms), "cow zero v");
            }
        }
        src = ls.index.data();
        const size_t fb = static_cast<size_t>(std::max(0, ls.flushed_blks));
        for (size_t h = 0; h < H && fb > 0; ++h) {
            const size_t hm = h * M;
            if (st.idx_k_min) {
                h2d(st.idx_k_min + hm * D, fb * D);
                h2d(st.idx_k_max + hm * D, fb * D);
                h2d(st.idx_smin + hm, fb * sizeof(float));
                h2d(st.idx_smax + hm, fb * sizeof(float));
            } else if (st.sphere_packed) {
                h2d(st.sphere_packed + hm * (D / 2), fb * (D / 2));
                h2d(st.sphere_scale + hm, fb * sizeof(float));
                h2d(st.sphere_radii + hm * 2, fb * 2 * sizeof(half));
            }
        }
        bck(cudaMemcpyAsync(st.gpu_to_cpu, ls.g2c.data(), ls.g2c.size() * sizeof(int32_t), cudaMemcpyHostToDevice, ms), "cow mount g2c");
        bck(cudaMemcpyAsync(st.cpu_to_gpu, ls.c2g.data(), ls.c2g.size() * sizeof(int32_t), cudaMemcpyHostToDevice, ms), "cow mount c2g");
        bck(cudaMemcpyAsync(st.last_selected_step, ls.lrs.data(), ls.lrs.size() * sizeof(int64_t), cudaMemcpyHostToDevice, ms), "cow mount lrs");
        bck(cudaMemcpyAsync(st.admitted_counter, &ls.admitted, sizeof(uint64_t), cudaMemcpyHostToDevice, ms), "cow mount admitted");
        if (st.tail_k_min && !ls.tail_min.empty()) {
            bck(cudaMemcpyAsync(st.tail_k_min, ls.tail_min.data(), H * D * sizeof(float), cudaMemcpyHostToDevice, ms), "cow mount tail_min");
            bck(cudaMemcpyAsync(st.tail_k_max, ls.tail_max.data(), H * D * sizeof(float), cudaMemcpyHostToDevice, ms), "cow mount tail_max");
        }
        if (st.ext_scores) bck(cudaMemsetAsync(st.ext_scores, 0, H * M * sizeof(float), ms), "cow mount ext_scores");
        const int64_t wb = static_cast<int64_t>(W) * B;
        const long long eff = (ls.seq_len <= wb) ? static_cast<long long>(ls.seq_len - 1)
                                                 : static_cast<long long>((W - 1) * B + ((ls.seq_len - 1) % B));
        set_scalars_kernel<<<1, 1, 0, ms>>>(st.d_seq_len, ls.seq_len, st.d_step, ls.step, st.d_eff_pos, eff);
        bck(cudaGetLastError(), "cow mount set_scalars");
        st.seq_len = ls.seq_len;
        st.flushed_blks = ls.flushed_blks;
        st.host_valid_rows = ls.host_valid_rows;
        st.step = ls.step;
        st.lookahead_pending = false;
        st.device_state_dirty = false;
    }
    S->push_meta_if_dirty(ms);
    if (ms) bck(cudaStreamSynchronize(ms), "cow mount sync");
    else    bck(cudaDeviceSynchronize(), "cow mount sync");
    impl_->has_write_stream = false;
    impl_->multi_write_stream = false;
    impl_->last_write_stream = nullptr;

    const int32_t keep = (target_len >= 0) ? std::min(target_len, snap.prefix_len) : snap.prefix_len;
    for (int32_t l = 0; l < c.n_layers; ++l)
        if (impl_->layers[static_cast<size_t>(l)].seq_len > keep) truncate_layer(l, keep, main_stream);
    return true;
}

void BasinKvPool::read_block_table(int32_t layer, std::vector<int32_t>& table, void* main_stream) {
    impl_->validate_layer(layer);
    table.assign(static_cast<size_t>(impl_->cfg.max_blocks()), -1);
    if (!impl_->S) return;
    ScopedDevice dev(impl_->cfg.device_id);
    cudaStream_t ms = to_stream(main_stream);
    wait_layer_ready(layer, main_stream);
    const bool need_dev_sync =
        !ms || impl_->S->multi_stream_dirty || impl_->S->multi_stream_active ||
        (impl_->S->dirty && impl_->S->dirty_stream != ms) ||
        (impl_->S->has_active_stream && impl_->S->active_stream != ms);
    if (!need_dev_sync) {
        bck(cudaStreamSynchronize(ms), "read_block_table sync");
    } else {
        bck(cudaDeviceSynchronize(), "read_block_table sync");
    }
    bck(cudaMemcpy(table.data(), impl_->layers[static_cast<size_t>(layer)].d_block_table,
                   table.size() * sizeof(int32_t), cudaMemcpyDeviceToHost), "read_block_table d2h");
}

// ---- Paged shared cold-block pool: the store ----

BasinKvBlockStore::BasinKvBlockStore() : impl_(std::make_unique<Impl>()) {}

BasinKvBlockStore::~BasinKvBlockStore() {
    if (!impl_) return;
    const bool has_res = impl_->host_k || impl_->d_free_stack || impl_->h_free_stack;
    int prev_dev = -1;
    bool switched = false;
    if (has_res && impl_->geom.device_id >= 0) {
        if (cudaGetDevice(&prev_dev) == cudaSuccess && prev_dev != impl_->geom.device_id) {
            if (cudaSetDevice(impl_->geom.device_id) == cudaSuccess) switched = true;
        }
    }
    if (has_res) (void) cudaDeviceSynchronize();
    impl_->snaps.clear();
    impl_->free_all();
    if (switched && prev_dev >= 0) (void) cudaSetDevice(prev_dev);
}

std::shared_ptr<BasinKvBlockStore> BasinKvBlockStore::create(const BasinKvConfig& geom, int32_t n_seqs,
                                                             int64_t pool_mib, int32_t pool_blocks) {
    basinkv_validate_config(geom);
    if (geom.disable_uva)
        throw std::invalid_argument("BasinKV: the paged cold-block pool needs unified memory (disable_uva is not supported)");
    const int32_t P = basinkv_resolve_pool_blocks(geom, n_seqs, pool_mib, pool_blocks);
    ScopedDevice dev(geom.device_id);
    cudaDeviceProp prop{};
    bck(cudaGetDeviceProperties(&prop, geom.device_id), "cudaGetDeviceProperties");
    if (prop.canMapHostMemory == 0)
        throw std::runtime_error("BasinKV: paged cold-block pool requires UVA mapped host memory (canMapHostMemory=0)");

    std::shared_ptr<BasinKvBlockStore> store(new BasinKvBlockStore());
    Impl& S = *store->impl_;
    S.geom = geom;
    S.P = P;
    S.blk_codes  = static_cast<size_t>(geom.n_head_kv) * geom.block_size * static_cast<size_t>(geom.host_kv_dim());
    S.blk_scales = static_cast<size_t>(geom.n_head_kv) * geom.block_size;
    const size_t codes  = static_cast<size_t>(P) * S.blk_codes;
    const size_t scales = static_cast<size_t>(P) * S.blk_scales * sizeof(float);
    const unsigned flags = cudaHostAllocMapped | cudaHostAllocPortable;
    bck(cudaHostAlloc(&S.host_k,  codes,  flags), "paged pool k");
    bck(cudaHostAlloc(&S.host_v,  codes,  flags), "paged pool v");
    bck(cudaHostAlloc(&S.host_sk, scales, flags), "paged pool sk");
    bck(cudaHostAlloc(&S.host_sv, scales, flags), "paged pool sv");
    void *pk = nullptr, *pv = nullptr, *psk = nullptr, *psv = nullptr;
    bck(cudaHostGetDevicePointer(&pk,  S.host_k,  0), "paged pool k view");
    bck(cudaHostGetDevicePointer(&pv,  S.host_v,  0), "paged pool v view");
    bck(cudaHostGetDevicePointer(&psk, S.host_sk, 0), "paged pool sk view");
    bck(cudaHostGetDevicePointer(&psv, S.host_sv, 0), "paged pool sv view");
    S.dev_k  = static_cast<int8_t*>(pk);
    S.dev_v  = static_cast<int8_t*>(pv);
    S.dev_sk = static_cast<float*>(psk);
    S.dev_sv = static_cast<float*>(psv);

    const size_t p_bytes = static_cast<size_t>(P) * sizeof(int32_t);
    bck(cudaMalloc(&S.d_free_stack, p_bytes), "paged free_stack");
    bck(cudaMalloc(&S.d_free_top,   sizeof(int32_t)), "paged free_top");
    bck(cudaMalloc(&S.d_refcount,   p_bytes), "paged refcount");
    bck(cudaMalloc(&S.d_alloc_lock, sizeof(int32_t)), "paged alloc_lock");
    bck(cudaMallocHost(&S.h_free_stack, p_bytes), "paged h_free_stack");
    bck(cudaMallocHost(&S.h_free_top,   sizeof(int32_t)), "paged h_free_top");
    bck(cudaMallocHost(&S.h_refcount,   p_bytes), "paged h_refcount");
    for (int32_t i = 0; i < P; ++i) {
        S.h_free_stack[i] = P - 1 - i;
        S.h_refcount[i] = 0;
    }
    *S.h_free_top = P;
    S.free_at_sync = P;
    bck(cudaMemcpy(S.d_free_stack, S.h_free_stack, p_bytes, cudaMemcpyHostToDevice), "paged init free_stack");
    bck(cudaMemcpy(S.d_free_top,   S.h_free_top,   sizeof(int32_t), cudaMemcpyHostToDevice), "paged init free_top");
    bck(cudaMemcpy(S.d_refcount,   S.h_refcount,   p_bytes, cudaMemcpyHostToDevice), "paged init refcount");
    bck(cudaMemset(S.d_alloc_lock, 0, sizeof(int32_t)), "paged init alloc_lock");

    // Tests only: STRATA_BASINKV_TEST_LOSE_BLOCK=N[:seq] makes the Nth cold-block commit that needs a fresh block
    // (of sequence `seq` only, when given) lose it, as a device-side OOM would.
    // STRATA_BASINKV_TEST_LOSE_BLOCK=LN[:seq] instead makes the Nth host lease throw BasinKvPoolExhausted.
    if (const char* lose = std::getenv("STRATA_BASINKV_TEST_LOSE_BLOCK"); lose && *lose) {
        const bool lease = *lose == 'L';
        const int32_t n = std::atoi(lose + (lease ? 1 : 0));
        const char* colon = std::strchr(lose, ':');
        if (n > 0) {
            store->test_fail_commit_after(lease ? 0 : n, colon ? std::atoi(colon + 1) : -1);
            if (lease) S.test_lease_fail_after = n;
        }
    }
    return store;
}

int32_t BasinKvBlockStore::capacity_blocks() const noexcept { return impl_->P; }

int32_t BasinKvBlockStore::free_blocks(void* stream) {
    ScopedDevice dev(impl_->geom.device_id);
    impl_->sync(to_stream(stream), /*throw_on_oom=*/false);
    return *impl_->h_free_top;
}

size_t BasinKvBlockStore::host_bytes() const noexcept {
    return static_cast<size_t>(impl_->P) * 2u * (impl_->blk_codes + impl_->blk_scales * sizeof(float));
}

void BasinKvBlockStore::reserve(int32_t blocks, void* stream, bool allow_sync) {
    Impl& S = *impl_;
    // A new operation: what the previous one did not take stays promised until the store is idle.
    S.prior += S.op_left;
    S.op_left = 0;
    if (!S.any_lost() && (blocks <= 0 || static_cast<int64_t>(S.free_at_sync) - S.prior >= blocks)) {
        S.op_left = std::max(0, blocks);
        return;
    }
    if (!allow_sync)
        throw BasinKvPoolExhausted("BasinKV paged cold pool: " + std::to_string(blocks) +
                                   " blocks needed and the free count cannot be refreshed here");
    ScopedDevice dev(S.geom.device_id);
    cudaStream_t ms = to_stream(stream);
    // A dropped block is reported before anything else changes.
    S.sync(ms, /*throw_on_oom=*/false);
    S.throw_if_lost(/*before_change=*/true);
    S.prior = 0;
    S.op_left = 0;
    if (blocks <= 0) return;
    if (*S.h_free_top < blocks) {
        // Evict only if evicting every snapshot would cover the need; then only the LRU ones needed.
        if (S.reclaimable_with_all_snaps_synced() < blocks)
            throw BasinKvPoolExhausted("BasinKV paged cold pool exhausted: " + std::to_string(blocks) +
                                       " blocks needed, " + std::to_string(*S.h_free_top) + " free of " +
                                       std::to_string(S.P) + " (raise --basinkv-pool-mib)");
        while (*S.h_free_top < blocks && S.evict_lru_synced()) {}
        S.push_meta_if_dirty(ms);
        if (*S.h_free_top < blocks)
            throw BasinKvPoolExhausted("BasinKV paged cold pool exhausted after evicting saved prefixes");
    }
    S.free_at_sync = *S.h_free_top;
    S.op_left = blocks;
}

void BasinKvBlockStore::reserve_for_pools(const std::vector<BasinKvPool*>& pools, const std::vector<int32_t>& ends,
                                          void* stream) {
    Impl& S = *impl_;
    ScopedDevice dev(S.geom.device_id);
    cudaStream_t ms = to_stream(stream);
    // Sync allocator state and report any lost block before mutating snapshots or promises.
    S.sync(ms, /*throw_on_oom=*/false);
    S.throw_if_lost(/*before_change=*/true);
    for (BasinKvPool* p : pools)
        if (p) p->sync_host_state(stream);
    S.prior = 0;
    S.op_left = 0;

    auto lookup = [](const std::unordered_map<int32_t, int32_t>& m, int32_t k) -> int32_t {
        const auto it = m.find(k);
        return it == m.end() ? 0 : it->second;
    };
    auto compute_need = [&](const std::unordered_map<int32_t, int32_t>* snap_drop) -> int64_t {
        int64_t total = 0;
        // M3: Track per-physical-block CoW reference drops within this aggregate op so k live
        // writers sharing a block of refcount r charge only the writers seeing effective rc > 1
        // (once effective rc drops to 1, the last live writer reuses the original block in place).
        std::unordered_map<int32_t, int32_t> local_dec;
        const size_t n = std::min(pools.size(), ends.size());
        for (size_t i = 0; i < n; ++i) {
            const BasinKvPool* p = pools[i];
            if (!p || !p->is_paged() || p->store().get() != this || ends[i] <= 0) continue;
            const BasinKvConfig& pc = p->config();
            const int64_t B = pc.block_size;
            const int32_t M = pc.max_blocks();
            const int32_t end_len = std::min<int32_t>(ends[i], pc.max_seq_len);
            const int32_t end_full = std::min<int32_t>(M, static_cast<int32_t>(static_cast<int64_t>(end_len) / B));
            for (const Impl::PoolRef& ref : S.pools) {
                if (ref.pool != p || !ref.layers) continue;
                for (const LayerState& st : *ref.layers) {
                    const int32_t b_start = std::clamp<int32_t>(st.flushed_blks, 0, M);
                    for (int32_t b = b_start; b < end_full; ++b) {
                        const int32_t phys = st.h_block_table ? st.h_block_table[b] : -1;
                        if (phys < 0 || phys >= S.P) {
                            ++total;
                        } else {
                            const int32_t rc = S.h_refcount[phys] -
                                               (snap_drop ? lookup(*snap_drop, phys) : 0) -
                                               lookup(local_dec, phys);
                            if (rc > 1) {
                                ++total;
                                ++local_dec[phys];
                            }
                        }
                    }
                    if (st.h_block_table && st.seq_len > 0 && end_len > st.seq_len) {
                        const int32_t last = (st.seq_len - 1) / static_cast<int32_t>(B);
                        if (last >= 0 && last < M) {
                            const int32_t phys = st.h_block_table[last];
                            if (phys >= 0 && phys < S.P) {
                                const bool touches_last =
                                    ((st.seq_len % B) != 0) ? (last >= end_full) : (last < st.flushed_blks);
                                if (touches_last) {
                                    const int32_t rc = S.h_refcount[phys] -
                                                       (snap_drop ? lookup(*snap_drop, phys) : 0) -
                                                       lookup(local_dec, phys);
                                    if (rc > 1) {
                                        ++total;
                                        ++local_dec[phys];
                                    }
                                }
                            }
                        }
                    }
                }
                break;
            }
        }
        return total;
    };

    int64_t need = compute_need(nullptr);
    if (need <= 0) {
        S.free_at_sync = *S.h_free_top;
        return;
    }
    if (static_cast<int64_t>(*S.h_free_top) < need) {
        std::unordered_map<int32_t, int32_t> snap_refs;
        for (const auto& kv : S.snaps)
            for (const CowLayerSnap& ls : kv.second.layers)
                for (int32_t phys : ls.phys) ++snap_refs[phys];
        int64_t reclaimable = *S.h_free_top;
        for (const auto& pr : snap_refs)
            if (pr.first >= 0 && pr.first < S.P && S.h_refcount[pr.first] == pr.second) ++reclaimable;
        const int64_t need_after = compute_need(&snap_refs);
        if (reclaimable < need_after) {
            throw BasinKvPoolExhausted("BasinKV paged cold pool exhausted: " + std::to_string(need_after) +
                                       " blocks needed, " + std::to_string(*S.h_free_top) + " free of " +
                                       std::to_string(S.P) + " (raise --basinkv-pool-mib)");
        }
        while (need > 0 && static_cast<int64_t>(*S.h_free_top) < need && S.evict_lru_synced()) {
            need = compute_need(nullptr);
        }
        S.push_meta_if_dirty(ms);
        if (static_cast<int64_t>(*S.h_free_top) < need)
            throw BasinKvPoolExhausted("BasinKV paged cold pool exhausted after evicting saved prefixes");
    }
    S.free_at_sync = *S.h_free_top;
    S.op_left = need;
}

void BasinKvBlockStore::test_fail_commit_after(int32_t n, int32_t only_tag) noexcept {
    impl_->test_fail_after = n > 0 ? n : 0;
    impl_->test_fail_tag = only_tag;
}

std::vector<int32_t> BasinKvBlockStore::take_lost() noexcept {
    Impl& S = *impl_;
    S.poll_completed_oom_no_sync();
    std::vector<int32_t> out;
    out.swap(S.deferred_lost);
    for (const Impl::PoolRef& r : S.pools)
        if (r.h_oom && *r.h_oom != 0) {
            *r.h_oom = 0;
            const int32_t tag = r.tag ? *r.tag : -1;
            if (std::find(out.begin(), out.end(), tag) == out.end()) out.push_back(tag);
        }
    return out;
}

void BasinKvBlockStore::defer_lost(const std::vector<int32_t>& seqs) {
    for (int32_t q : seqs)
        if (std::find(impl_->deferred_lost.begin(), impl_->deferred_lost.end(), q) == impl_->deferred_lost.end())
            impl_->deferred_lost.push_back(q);
}

bool BasinKvBlockStore::has_prefix(uint64_t id) const noexcept {
    return id != 0 && impl_->snaps.count(id) != 0;
}

size_t BasinKvBlockStore::prefix_bytes(uint64_t id) const noexcept {
    auto it = impl_->snaps.find(id);
    return it == impl_->snaps.end() ? 0u : it->second.bytes;
}

void BasinKvBlockStore::release_prefix(uint64_t id, void* stream) {
    auto it = impl_->snaps.find(id);
    if (id == 0 || it == impl_->snaps.end()) return;
    ScopedDevice dev(impl_->geom.device_id);
    cudaStream_t ms = to_stream(stream);
    impl_->sync(ms, /*throw_on_oom=*/false);
    impl_->drop_snapshot_refs(it->second);
    impl_->snaps.erase(it);
    impl_->push_meta_if_dirty(ms);
}

bool BasinKvBlockStore::evict_lru_prefix(void* stream) {
    ScopedDevice dev(impl_->geom.device_id);
    cudaStream_t ms = to_stream(stream);
    impl_->sync(ms, /*throw_on_oom=*/false);
    const bool evicted = impl_->evict_lru_synced();
    if (evicted) impl_->push_meta_if_dirty(ms);
    return evicted;
}

BasinKvBlockStore::Accounting BasinKvBlockStore::verify(void* stream) {
    Impl& S = *impl_;
    ScopedDevice dev(S.geom.device_id);
    cudaStream_t ms = to_stream(stream);
    if (S.host_meta_dirty) S.push_meta_if_dirty(ms);
    const bool need_dev_sync =
        !ms || S.multi_stream_dirty || S.multi_stream_active ||
        (S.dirty && S.dirty_stream != ms) ||
        (S.has_active_stream && S.active_stream != ms);
    if (need_dev_sync) {
        bck(cudaDeviceSynchronize(), "verify sync(device)");
    } else {
        bck(cudaStreamSynchronize(ms), "verify sync(stream)");
        for (const Impl::PoolRef& r : S.pools) {
            if (r.bg_stream) bck(cudaStreamSynchronize(r.bg_stream), "verify sync(bg)");
        }
    }
    S.has_active_stream = false;
    S.multi_stream_active = false;
    S.active_stream = nullptr;
    // Unconditionally pull device-authoritative metadata & VRAM OOM flags so verify() also checks raw graph replays.
    bck(cudaMemcpy(S.h_free_top, S.d_free_top, sizeof(int32_t), cudaMemcpyDeviceToHost), "verify pull free_top");
    bck(cudaMemcpy(S.h_free_stack, S.d_free_stack, static_cast<size_t>(S.P) * sizeof(int32_t), cudaMemcpyDeviceToHost),
        "verify pull free_stack");
    bck(cudaMemcpy(S.h_refcount, S.d_refcount, static_cast<size_t>(S.P) * sizeof(int32_t), cudaMemcpyDeviceToHost),
        "verify pull refcount");
    const size_t bt_bytes = static_cast<size_t>(S.geom.max_blocks()) * sizeof(int32_t);
    for (Impl::PoolRef& r : S.pools) {
        if (r.d_oom && r.h_oom) {
            uint32_t dev_oom = 0;
            bck(cudaMemcpy(&dev_oom, r.d_oom, sizeof(uint32_t), cudaMemcpyDeviceToHost), "verify pull oom");
            Impl::absorb_oom_count(r, dev_oom);
            if (r.h_oom_stage) Impl::absorb_oom_count(r, *r.h_oom_stage);
        }
        if (!r.layers) continue;
        for (LayerState& st : *r.layers) {
            st.commit_armed = false;
            if (st.d_block_table && st.h_block_table) {
                bck(cudaMemcpy(st.h_block_table, st.d_block_table, bt_bytes, cudaMemcpyDeviceToHost),
                    "verify pull block_table");
                st.gpu_bt_dirty = false;
            }
        }
    }
    S.settle_after_sync();

    Accounting acc;
    const int32_t P = S.P;
    acc.capacity = P;
    acc.free_blocks = *S.h_free_top;
    acc.oom_flag = S.any_lost();
    acc.live_prefixes = static_cast<int32_t>(S.snaps.size());
    bool ok = acc.free_blocks >= 0 && acc.free_blocks <= P;
    std::vector<int32_t> expected(static_cast<size_t>(P), 0);
    std::vector<int32_t> table;
    for (const Impl::PoolRef& ref : S.pools) {
        BasinKvPool* pool = ref.pool;
        for (int32_t l = 0; l < pool->config().n_layers; ++l) {
            pool->read_block_table(l, table, stream);
            for (int32_t phys : table) {
                if (phys == -1) continue;
                if (phys < 0 || phys >= P) { ok = false; continue; }
                ++expected[static_cast<size_t>(phys)];
                ++acc.seq_refs;
            }
        }
    }
    for (const auto& kv : S.snaps) {
        for (const CowLayerSnap& ls : kv.second.layers) {
            for (int32_t phys : ls.phys) {
                if (phys < 0 || phys >= P) { ok = false; continue; }
                ++expected[static_cast<size_t>(phys)];
                ++acc.prefix_refs;
            }
        }
    }
    std::vector<uint8_t> in_free(static_cast<size_t>(P), 0);
    if (ok) {
        for (int32_t i = 0; i < acc.free_blocks; ++i) {
            const int32_t phys = S.h_free_stack[i];
            if (phys < 0 || phys >= P || in_free[static_cast<size_t>(phys)]) ok = false;
            else in_free[static_cast<size_t>(phys)] = 1;
        }
    }
    for (int32_t p = 0; p < P; ++p) {
        const int32_t rc = S.h_refcount[p];
        if (rc != expected[static_cast<size_t>(p)]) ok = false;
        if (rc > 0) {
            ++acc.used_blocks;
            acc.total_refs += rc;
            if (in_free[static_cast<size_t>(p)]) ok = false;
        } else if (rc < 0 || !in_free[static_cast<size_t>(p)]) {
            ok = false;
        }
    }
    if (acc.free_blocks + acc.used_blocks != P) ok = false;
    acc.consistent = ok && !acc.oom_flag;
    return acc;
}

}  // namespace strata::poly
