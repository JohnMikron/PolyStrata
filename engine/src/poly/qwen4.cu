// src/poly/qwen4.cu - CUDA/HIP kernels for Qwen4 (general.architecture == "qwen4exp").
//
// Reference: llama.cpp src/models/qwen4exp.cpp and src/llama-memory-hybrid-idx.cpp.
// Pure CUDA/HIP C++ (no CUDA-only inline PTX) so CUDA and wave32 HIP build identically.
#define STRATA_Q81_FASTMATH_DIV 1
#include "bell.cuh"
#include "moe_grouped.hpp"
#include "qwen4_kernels.hpp"
#if defined(STRATA_POLY_HIP_F16_WMMA) && defined(__linux__)
#include "npu_xdna_linear.hpp"
#endif
#include "draft_head_q4.hpp"
#include "qwen4_kv_nvfp4.hpp"
#include "strata/kernels/dp4a.hpp"
#include "strata/kernels/pdl.hpp"
#include "strata/kernels/q8_1_finite.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cfloat>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace strata::poly {
namespace {

constexpr int WARP = 32;
constexpr int kQsaChunk = 64;
constexpr int kIdxRawRing = 32;

using strata::kernels::launch_pdl;
using strata::kernels::pdl_trigger;
using strata::kernels::pdl_wait;

inline cudaStream_t cs(void* s) { return (cudaStream_t) s; }
inline int grid_div(size_t n, int per) { return (int) ((n + (size_t) per - 1) / (size_t) per); }

void launched(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

__device__ __forceinline__ float q4_sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }

// FP32 -> BF16, round to nearest even; a NaN stays a (quiet) NaN
__device__ __forceinline__ uint16_t q4_bf16_rne(float v) {
    const uint32_t u = __float_as_uint(v);
    if ((u & 0x7f800000u) == 0x7f800000u && (u & 0x007fffffu) != 0u) return (uint16_t) ((u >> 16) | 0x0040u);
    return (uint16_t) ((u + 0x00007fffu + ((u >> 16) & 1u)) >> 16);
}

__device__ __forceinline__ int q4_xor_lane_i(int v, int offset) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__)
    if (offset == 1) return __builtin_amdgcn_mov_dpp(v, 0xB1, 0xF, 0xF, false);
    if (offset == 2) return __builtin_amdgcn_mov_dpp(v, 0x4E, 0xF, 0xF, false);
    if (offset == 4) return __builtin_amdgcn_update_dpp(v, v, 0x164, 0xF, 0xF, false);
    if (offset == 8) return __builtin_amdgcn_update_dpp(v, v, 0x168, 0xF, 0xF, false);
    if (offset == 16) return __builtin_amdgcn_permlanex16(v, v, 0x76543210u, 0xFEDCBA98u, false, false);
    return __shfl_xor_sync(0xffffffffu, v, offset, WARP);
#else
    return __shfl_xor_sync(0xffffffffu, v, offset, WARP);
#endif
}

__device__ __forceinline__ float q4_xor_lane_f(float v, int offset) {
    return __int_as_float(q4_xor_lane_i(__float_as_int(v), offset));
}

__device__ __forceinline__ int q4_shfl_up_i(int v, int delta) {
    return __shfl_up_sync(0xffffffffu, v, delta, WARP);
}

bool q4_hip_is_wave32() {
#if defined(__HIPCC__) || defined(STRATA_USE_HIP)
    static std::atomic<int> w32[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return false;
    }
    int v = w32[dev].load(std::memory_order_relaxed);
    if (v == 0) {
        cudaDeviceProp p{};
        if (cudaGetDeviceProperties(&p, dev) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        v = (p.warpSize == 32) ? 1 : -1;
        w32[dev].store(v, std::memory_order_relaxed);
    }
    return v == 1;
#else
    return true;
#endif
}

__device__ __forceinline__ float warp_sum(float v) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__)
    v += q4_xor_lane_f(v, 1);
    v += q4_xor_lane_f(v, 2);
    v += q4_xor_lane_f(v, 4);
    v += q4_xor_lane_f(v, 8);
    v += q4_xor_lane_f(v, 16);
    return v;
#else
#pragma unroll
    for (int o = WARP / 2; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o, WARP);
    return v;
#endif
}

__device__ __forceinline__ float warp_max(float v) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__)
    v = fmaxf(v, q4_xor_lane_f(v, 1));
    v = fmaxf(v, q4_xor_lane_f(v, 2));
    v = fmaxf(v, q4_xor_lane_f(v, 4));
    v = fmaxf(v, q4_xor_lane_f(v, 8));
    v = fmaxf(v, q4_xor_lane_f(v, 16));
    return v;
#else
#pragma unroll
    for (int o = WARP / 2; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o, WARP));
    return v;
#endif
}

__device__ __forceinline__ float block_sum_128(float v, float* part) {
    const int tid = threadIdx.x;
    const int lane = tid & (WARP - 1);
    const int warp = tid >> 5;
    v = warp_sum(v);
    if (lane == 0) part[warp] = v;
    __syncthreads();
    const float tot = part[0] + part[1] + part[2] + part[3];
    __syncthreads();
    return tot;
}

__device__ __forceinline__ float block_sum_256(float v, float* part) {
    const int tid = threadIdx.x;
    const int lane = tid & (WARP - 1);
    const int warp = tid >> 5;
    v = warp_sum(v);
    if (lane == 0) part[warp] = v;
    __syncthreads();
    float s = (tid < 8) ? part[tid] : 0.0f;
    if (warp == 0) {
        s = warp_sum(s);
        if (lane == 0) part[0] = s;
    }
    __syncthreads();
    const float tot = part[0];
    __syncthreads();
    return tot;
}

struct QB {   // q8_1 block matching native_quantize_q8_1 (36 bytes)
    half2 ds;
    int8_t qs[32];
};
static_assert(sizeof(QB) == 36, "q8_1 block");

struct Q80B {  // GGUF Q8_0 block (34 bytes, 2-byte aligned)
    half d;
    int8_t qs[32];
};
static_assert(sizeof(Q80B) == 34 && alignof(Q80B) == 2 && offsetof(Q80B, qs) == 2, "q8_0 block");

struct Q6KB {  // GGUF Q6_K block (210 bytes, 2-byte aligned)
    uint8_t ql[128];
    uint8_t qh[64];
    int8_t scales[16];
    half d;
};
static_assert(sizeof(Q6KB) == 210 && alignof(Q6KB) == 2 && offsetof(Q6KB, qh) == 128 &&
              offsetof(Q6KB, scales) == 192 && offsetof(Q6KB, d) == 208, "q6_k block");

struct Q4KB {  // GGUF Q4_K block (144 bytes, 2-byte aligned)
    half2 dm;
    uint8_t scales[12];
    uint8_t qs[128];
};
static_assert(sizeof(Q4KB) == 144 && offsetof(Q4KB, scales) == 4 && offsetof(Q4KB, qs) == 16, "q4_k block");

struct Q5KB {  // GGUF Q5_K block (176 bytes, 2-byte aligned)
    half2 dm;
    uint8_t scales[12];
    uint8_t qh[32];
    uint8_t qs[128];
};
static_assert(sizeof(Q5KB) == 176 && offsetof(Q5KB, scales) == 4 &&
              offsetof(Q5KB, qh) == 16 && offsetof(Q5KB, qs) == 48, "q5_k block");

constexpr int kTypeQ8_0_Id = 8;
constexpr int kTypeQ8Planes_Id = 1002;
constexpr int kTypeQ4_K_Id = 12;
constexpr int kTypeQ5_K_Id = 13;
constexpr int kTypeQ6_K_Id = 14;
constexpr int kTypeBF16_Id = 30;

std::atomic<int> g_gr_fast_override{-1};

int q4_device_sm_count() {
    static std::atomic<int> mp_cache[64] = {};   // 0: unqueried, -1: unavailable, >0: SM count
    int dev = -1;
    const cudaError_t derr = cudaGetDevice(&dev);
    if (derr != cudaSuccess || dev < 0) {
        if (derr != cudaSuccess) (void) cudaGetLastError();
        return 0;
    }
    if (dev < 64) {
        int val = mp_cache[dev].load(std::memory_order_relaxed);
        if (val == 0) {
            int attr = 0;
            if (cudaDeviceGetAttribute(&attr, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess) {
                val = attr > 0 ? attr : -1;
            } else {
                (void) cudaGetLastError();
                val = -1;
            }
            mp_cache[dev].store(val, std::memory_order_relaxed);
        }
        return val > 0 ? val : 0;
    }
    int attr = 0;
    if (cudaDeviceGetAttribute(&attr, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess) {
        (void) cudaGetLastError();
        return 0;
    }
    return attr > 0 ? attr : 0;
}

bool q4_device_sm80() {
#if !defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_USE_HIP)
    static std::atomic<int> sm80_cache[64] = {};   // 0: unqueried, 1: <SM80, 2: SM80+
    int dev = -1;
    const cudaError_t derr = cudaGetDevice(&dev);
    if (derr != cudaSuccess || dev < 0) {
        if (derr != cudaSuccess) (void) cudaGetLastError();
        return false;
    }
    if (dev < 64) {
        int c = sm80_cache[dev].load(std::memory_order_relaxed);
        if (c == 0) {
            int major = 0;
            const bool ok = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess;
            if (!ok) (void) cudaGetLastError();
            c = (ok && major >= 8) ? 2 : 1;
            sm80_cache[dev].store(c, std::memory_order_relaxed);
        }
        return c == 2;
    }
    int major = 0;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    return major >= 8;
#else
    return false;
#endif
}

#if !defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_USE_HIP)
/// Per-device SM80+ capability cache for compiled CUDA kernels on mixed-GPU splits (#713).
template <typename KernelFn>
bool q4_kernel_sm80(std::atomic<int> (&cache)[64], KernelFn fn) {
    int dev = -1;
    const cudaError_t derr = cudaGetDevice(&dev);
    if (derr != cudaSuccess || dev < 0) {
        if (derr != cudaSuccess) (void) cudaGetLastError();
        return false;
    }
    auto query = [&]() -> bool {
        cudaFuncAttributes attr{};
        if (cudaFuncGetAttributes(&attr, fn) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        return attr.binaryVersion >= 80 || attr.ptxVersion >= 80;
    };
    if (dev < 64) {
        int c = cache[dev].load(std::memory_order_relaxed);
        if (c == 0) {
            c = query() ? 2 : 1;
            cache[dev].store(c, std::memory_order_relaxed);
        }
        return c == 2;
    }
    return query();
}
#endif

bool q4_gr_fast_active() noexcept {
    const int ov = g_gr_fast_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const int env_mode = [] {
        const char* v = std::getenv("STRATA_POLY_GR_FAST");
        if (v != nullptr && v[0] != '\0') return v[0] != '0' ? 1 : 0;
        return -1;
    }();
    if (env_mode >= 0) return env_mode != 0;
#if !defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_USE_HIP)
    // Low-SM CUDA GPUs (e.g. 26-SM RTX 5060 Laptop) gain +10.9% on AR with 0-ULP parity;
    // high-SM GPUs (SM >= 64, e.g. 114-SM RTX 4090 D) use GR_FUSED instead (-21% MTP if GR_FAST forced).
    const int sm = q4_device_sm_count();
    return sm > 0 && sm < 64;
#else
    // On AMD RDNA HIP GPUs, inline-quant fence-free GR eliminates 160 __threadfence()+atomics
    // and 80 q4_gr_quant_lo_pdl launches per token (opt-out via STRATA_POLY_GR_FAST=0).
    return true;
#endif
}

__device__ __forceinline__ int load_int_b2(const void* x, int i32) {
#if defined(__HIPCC__)
    // RDNA2/3/3.5/4 supports native 2-byte-aligned 32-bit global/flat loads in a single instruction.
    int v;
    __builtin_memcpy(&v, reinterpret_cast<const uint16_t*>(x) + 2 * i32, sizeof(v));
    return v;
#else
    const uint16_t* x16 = reinterpret_cast<const uint16_t*>(x);
    return (int) ((uint32_t) x16[2 * i32 + 0] | ((uint32_t) x16[2 * i32 + 1] << 16));
#endif
}

__device__ __forceinline__ void q4_k_scale_min(const uint8_t* scales8, int bq8_offset, uint16_t aux[2]) {
    const uint16_t* scales = reinterpret_cast<const uint16_t*>(scales8);
    const int j = bq8_offset / 2;
    const int jm = j & 1;
    const uint32_t s0 = scales[jm + 0];
    const uint32_t s2 = scales[jm + 2];
    const uint32_t s4 = scales[jm + 4];
    const uint32_t hi = static_cast<uint32_t>(-static_cast<int32_t>(j >= 2));
    aux[0] = static_cast<uint16_t>(((s0 & 0x3f3fu) & ~hi) | ((((s4 >> 0) & 0x0f0fu) | ((s0 & 0xc0c0u) >> 2)) & hi));
    aux[1] = static_cast<uint16_t>(((s2 & 0x3f3fu) & ~hi) | ((((s4 >> 4) & 0x0f0fu) | ((s2 & 0xc0c0u) >> 2)) & hi));
}

__device__ __forceinline__ float q4_vec_dot_q4k_impl(const int* __restrict__ v, const int* __restrict__ u,
                                                     const uint8_t* __restrict__ sc, const uint8_t* __restrict__ m,
                                                     const half2& dm4, const float* __restrict__ d8) {
    float sumf_d = 0.0f;
    float sumf_m = 0.0f;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int v0i = (v[0] >> (4 * i)) & 0x0F0F0F0F;
        const int v1i = (v[1] >> (4 * i)) & 0x0F0F0F0F;
        const int dot1 = STRATA_DP4A(v1i, u[2 * i + 1], STRATA_DP4A(v0i, u[2 * i + 0], 0));
        const int dot2 = STRATA_DP4A(0x01010101, u[2 * i + 1], STRATA_DP4A(0x01010101, u[2 * i + 0], 0));
        sumf_d += d8[i] * (dot1 * sc[i]);
        sumf_m += d8[i] * (dot2 * m[i]);
    }
    const float2 dm4f = __half22float2(dm4);
    return dm4f.x * sumf_d - dm4f.y * sumf_m;
}

__device__ __forceinline__ float q4_vec_dot_q5k_impl(const int* __restrict__ vl, const int* __restrict__ vh,
                                                     const int* __restrict__ u, const uint8_t* __restrict__ sc,
                                                     const uint8_t* __restrict__ m, const half2& dm5,
                                                     const float* __restrict__ d8) {
    float sumf_d = 0.0f;
    float sumf_m = 0.0f;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int vl0i = (vl[0] >> (4 * i)) & 0x0F0F0F0F;
        const int vl1i = (vl[1] >> (4 * i)) & 0x0F0F0F0F;
        const int vh0i = ((vh[0] >> i) << 4) & 0x10101010;
        const int vh1i = ((vh[1] >> i) << 4) & 0x10101010;
        const int v0i = vl0i | vh0i;
        const int v1i = vl1i | vh1i;
        const int dot1 = STRATA_DP4A(v0i, u[2 * i + 0], STRATA_DP4A(v1i, u[2 * i + 1], 0));
        const int dot2 = STRATA_DP4A(0x01010101, u[2 * i + 0], STRATA_DP4A(0x01010101, u[2 * i + 1], 0));
        sumf_d += d8[i] * (dot1 * sc[i]);
        sumf_m += d8[i] * (dot2 * m[i]);
    }
    const float2 dm5f = __half22float2(dm5);
    return dm5f.x * sumf_d - dm5f.y * sumf_m;
}

// For 4 packed unsigned 6-bit values in [0, 63], returns 4 packed signed int8 values (v - 32).
// Pure bitwise, 0 borrows, identical on CUDA and HIP, bit-exact with __vsubss4(x, 0x20202020).
__device__ __forceinline__ int sub32_u6x4(int x) {
    const uint32_t u = (uint32_t) x ^ 0x20202020u;
    return (int) (u | ((u & 0x20202020u) * 6u));
}

// Quantizes 32 consecutive values held by a full warp into one Q8_1 block.
__device__ __forceinline__ void q8_put(QB* row_q, int elem_idx, float xi) {
    const float amax = warp_max(fabsf(xi));
    const float sum = warp_sum(xi);
    const float d = strata::kernels::q8_1_finite(strata::kernels::q81_div(amax, 127.0f));
    const int8_t q = strata::kernels::q8_1_quant(xi, d, amax);
    row_q[elem_idx >> 5].qs[elem_idx & 31] = q;
    if ((elem_idx & 31) == 0) row_q[elem_idx >> 5].ds = strata::kernels::q8_1_ds(d, sum);
}

__device__ __forceinline__ void* snap_slot_of(void* snap, size_t stride, unsigned snaps, int row, int snap_fmt) {
    if (!snap || row < 0 || row >= 32 || !((snaps >> row) & 1u)) return nullptr;
    const size_t slot_elems = size_t(__popc(snaps & ((1u << row) - 1u))) * stride;
    const size_t eb = (snap_fmt == 0) ? sizeof(float) : sizeof(uint16_t);
    return static_cast<uint8_t*>(snap) + slot_elems * eb;
}

__device__ __forceinline__ uint16_t q4_snap_pack_bf16(float v) {
    uint32_t u = __float_as_uint(v);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return 0x7FC0u;
    u += 0x7FFFu + ((u >> 16u) & 1u);
    return (uint16_t) (u >> 16u);
}

__device__ __forceinline__ uint16_t q4_snap_pack_f16(float v, bool& ovf) {
    if (!(v >= -65504.0f && v <= 65504.0f)) {
        ovf = true;
        v = isnan(v) ? 0.0f : (v > 0.0f ? 65504.0f : -65504.0f);
    }
    return __half_as_ushort(__float2half(v));
}

// ---- 1. Fused Gated Residual Kernels ----

template <bool WRITE_PREV, bool QUANT, bool XN_F16 = false>
__global__ void __launch_bounds__(256)
q4_gr_norm_kernel(float* r, const float* block_out,
                  const float* prev_inject, const float* __restrict__ w_norm,
                  float* xn, QB* xq, void* i8m_xq,
                  int n_embd, int hc, int rows, float eps, float* rs,
                  int gr_xn_stride = 0) {
    // rs (optional): each row's inverse RMS, for q4_gr_up_mean_tc_kernel, which then recomputes xn from r; xn may
    // then be nullptr (not written).  The quantized rows are the same bits either way.
    pdl_trigger();
    pdl_wait();
    __shared__ float part[8];
    const int b = blockIdx.x;
    const int t = b / hc;
    const int c = b - t * hc;
    const int tid = threadIdx.x;
    const size_t row_off = ((size_t) t * hc + c) * n_embd;
    const size_t w_off = (size_t) c * n_embd;
    float* r_row = r + row_off;
    float* xn_row = xn ? (xn + row_off) : nullptr;
    const float* wn = w_norm + w_off;

    float gw = 0.0f;
    const float* bo = nullptr;
    if constexpr (WRITE_PREV) {
        gw = 2.0f * q4_sigmoid(prev_inject[(size_t) t * hc + c] / float(hc));
        bo = block_out + (size_t) t * n_embd;
    }

    float ss = 0.0f;
#if defined(__HIPCC__)
    // Specialized n_embd == 2048 register fast path (2 scalar float4s -> zero local/LDS array spill, 32 B LDS!)
    // Handles BOTH !QUANT (with optional inline i8m_quantize4 / XN_F16) AND QUANT (inline 8-lane sub-warp Q8_1!),
    // as well as optional rs != nullptr (keeping 0-ULP bitwise parity between q4_gr_norm_quant and q4_gr_norm_rs_quant).
    if (n_embd == 2048 && (xn_row != nullptr || rs != nullptr) &&
        ((reinterpret_cast<uintptr_t>(r_row) & 15u) == 0u) &&
        (xn_row == nullptr || ((reinterpret_cast<uintptr_t>(xn_row) & 15u) == 0u)) &&
        (i8m_xq == nullptr || ((reinterpret_cast<uintptr_t>(i8m_xq) & 15u) == 0u)) &&
        ((reinterpret_cast<uintptr_t>(wn) & 15u) == 0u) &&
        (!WRITE_PREV || ((reinterpret_cast<uintptr_t>(bo) & 15u) == 0u))) {
        float4* r4 = reinterpret_cast<float4*>(r_row);
        float4* xn4 = reinterpret_cast<float4*>(xn_row);
        const float4* wn4 = reinterpret_cast<const float4*>(wn);
        const float4* bo4 = WRITE_PREV ? reinterpret_cast<const float4*>(bo) : nullptr;
        float4 v0 = r4[tid];
        float4 v1 = r4[tid + 256];
        if constexpr (WRITE_PREV) {
            const float4 b0 = bo4[tid];
            const float4 b1 = bo4[tid + 256];
            v0.x = fmaf(b0.x, gw, v0.x); v0.y = fmaf(b0.y, gw, v0.y);
            v0.z = fmaf(b0.z, gw, v0.z); v0.w = fmaf(b0.w, gw, v0.w);
            v1.x = fmaf(b1.x, gw, v1.x); v1.y = fmaf(b1.y, gw, v1.y);
            v1.z = fmaf(b1.z, gw, v1.z); v1.w = fmaf(b1.w, gw, v1.w);
            if (!QUANT && (i8m_xq || XN_F16)) {
                typedef float q4_nt_f4 __attribute__((ext_vector_type(4)));
                q4_nt_f4* rnt = reinterpret_cast<q4_nt_f4*>(r4);
                __builtin_nontemporal_store(q4_nt_f4{v0.x, v0.y, v0.z, v0.w}, rnt + tid);
                __builtin_nontemporal_store(q4_nt_f4{v1.x, v1.y, v1.z, v1.w}, rnt + tid + 256);
            } else {
                r4[tid] = v0;
                r4[tid + 256] = v1;
            }
        }
        ss = fmaf(v0.x, v0.x, ss); ss = fmaf(v0.y, v0.y, ss);
        ss = fmaf(v0.z, v0.z, ss); ss = fmaf(v0.w, v0.w, ss);
        ss = fmaf(v1.x, v1.x, ss); ss = fmaf(v1.y, v1.y, ss);
        ss = fmaf(v1.z, v1.z, ss); ss = fmaf(v1.w, v1.w, ss);
        const float total_ss = block_sum_256(ss, part);
        const float inv = rsqrtf(total_ss / 2048.0f + eps);
        if (rs && tid == 0) rs[b] = inv;
        const float4 w0 = __ldg(wn4 + tid);
        const float4 w1 = __ldg(wn4 + tid + 256);
        const float4 x0 = make_float4(v0.x * inv * w0.x, v0.y * inv * w0.y, v0.z * inv * w0.z, v0.w * inv * w0.w);
        const float4 x1 = make_float4(v1.x * inv * w1.x, v1.y * inv * w1.y, v1.z * inv * w1.z, v1.w * inv * w1.w);
        if constexpr (XN_F16) {
            // Write compact FP16 gr_xn into i8m_xq (reusing first half of gr_xn_); keep cacheable for MALL hit!
            // Optional gr_xn_stride (e.g. 8224 halves vs 8192) breaks 16 KiB MALL/DRAM set aliasing on gfx1151.
            constexpr float kHMax = 65504.0f;
            const size_t xh_tok_stride = (gr_xn_stride > 0) ? (size_t) gr_xn_stride : (size_t) hc * (size_t) n_embd;
            const size_t xh_off = (size_t) t * xh_tok_stride + (size_t) c * (size_t) n_embd;
            uint2* xh4 = reinterpret_cast<uint2*>(reinterpret_cast<uint16_t*>(i8m_xq) + xh_off);
            auto pack4 = [&](float4 a) -> uint2 {
                const __half2 h0 = __floats2half2_rn(fminf(fmaxf(a.x, -kHMax), kHMax),
                                                     fminf(fmaxf(a.y, -kHMax), kHMax));
                const __half2 h1 = __floats2half2_rn(fminf(fmaxf(a.z, -kHMax), kHMax),
                                                     fminf(fmaxf(a.w, -kHMax), kHMax));
                uint2 u;
                memcpy(&u.x, &h0, 4);
                memcpy(&u.y, &h1, 4);
                return u;
            };
            xh4[tid] = pack4(x0);
            xh4[tid + 256] = pack4(x1);
            return;
        }
        if (xn4 != nullptr) {
            if (!QUANT && i8m_xq) {
                typedef float q4_nt_f4 __attribute__((ext_vector_type(4)));
                q4_nt_f4* xnt = reinterpret_cast<q4_nt_f4*>(xn4);
                __builtin_nontemporal_store(q4_nt_f4{x0.x, x0.y, x0.z, x0.w}, xnt + tid);
                __builtin_nontemporal_store(q4_nt_f4{x1.x, x1.y, x1.z, x1.w}, xnt + tid + 256);
            } else {
                xn4[tid] = x0;
                xn4[tid + 256] = x1;
            }
        }
        if constexpr (QUANT) {
            // 8-lane sub-warp Q8_1 quantization directly from float4 registers (0-ULP identical to q8_put, 4x coalesced!).
            QB* const xq_row = xq + (size_t) b * 64u;
            const int sl = tid & 7;
            auto emit_q8_4 = [&](float4 x, int blk) {
                float amax = fmaxf(fmaxf(fabsf(x.x), fabsf(x.y)), fmaxf(fabsf(x.z), fabsf(x.w)));
                amax = fmaxf(amax, q4_xor_lane_f(amax, 4));
                amax = fmaxf(amax, q4_xor_lane_f(amax, 2));
                amax = fmaxf(amax, q4_xor_lane_f(amax, 1));
                // Match 32-lane warp_sum(16,8,4,2,1) exact FP32 reduction tree across the 32 elements:
                float s0 = x.x, s1 = x.y, s2 = x.z, s3 = x.w;
                s0 += q4_xor_lane_f(s0, 4); s1 += q4_xor_lane_f(s1, 4);
                s2 += q4_xor_lane_f(s2, 4); s3 += q4_xor_lane_f(s3, 4);
                s0 += q4_xor_lane_f(s0, 2); s1 += q4_xor_lane_f(s1, 2);
                s2 += q4_xor_lane_f(s2, 2); s3 += q4_xor_lane_f(s3, 2);
                s0 += q4_xor_lane_f(s0, 1); s1 += q4_xor_lane_f(s1, 1);
                s2 += q4_xor_lane_f(s2, 1); s3 += q4_xor_lane_f(s3, 1);
                const float sum = (s0 + s2) + (s1 + s3);
                const float d = strata::kernels::q8_1_finite(strata::kernels::q81_div(amax, 127.0f));
                const uint32_t q0 = (uint8_t) strata::kernels::q8_1_quant(x.x, d, amax);
                const uint32_t q1 = (uint8_t) strata::kernels::q8_1_quant(x.y, d, amax);
                const uint32_t q2 = (uint8_t) strata::kernels::q8_1_quant(x.z, d, amax);
                const uint32_t q3 = (uint8_t) strata::kernels::q8_1_quant(x.w, d, amax);
                QB* dst = xq_row + blk;
                reinterpret_cast<uint32_t*>(dst->qs)[sl] = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
                if (sl == 0) dst->ds = strata::kernels::q8_1_ds(d, sum);
            };
            emit_q8_4(x0, tid >> 3);
            emit_q8_4(x1, 32 + (tid >> 3));
            return;
        }
        if (i8m_xq) {
            uint32_t* const q_out = reinterpret_cast<uint32_t*>(i8m_xq);
            float* const d_out = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(i8m_xq) +
                                                          (size_t) rows * (size_t) hc * 2048u);
            float* const ds_out = d_out + (size_t) rows * (size_t) hc * 64u;
            const size_t blk_base = (size_t) b;
            auto emit_i8m4 = [&](float4 x, int i4) {
                float amax = fmaxf(fmaxf(fabsf(x.x), fabsf(x.y)), fmaxf(fabsf(x.z), fabsf(x.w)));
                amax = fmaxf(amax, q4_xor_lane_f(amax, 1));
                amax = fmaxf(amax, q4_xor_lane_f(amax, 2));
                amax = fmaxf(amax, q4_xor_lane_f(amax, 4));
                const float d_inv = 127.0f / amax;
                const int c0 = amax == 0.0f ? 0 : (int) roundf(x.x * d_inv);
                const int c1 = amax == 0.0f ? 0 : (int) roundf(x.y * d_inv);
                const int c2 = amax == 0.0f ? 0 : (int) roundf(x.z * d_inv);
                const int c3 = amax == 0.0f ? 0 : (int) roundf(x.w * d_inv);
                int sum = c0 + c1 + c2 + c3;
#pragma unroll
                for (int o = 4; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
                q_out[blk_base * 512u + (size_t) i4] = (uint32_t) (c0 & 255) | ((uint32_t) (c1 & 255) << 8) |
                                                       ((uint32_t) (c2 & 255) << 16) | ((uint32_t) (c3 & 255) << 24);
                if ((tid & 7) == 0) {
                    const float scale = amax == 0.0f ? 0.0f : 1.0f / d_inv;
                    const size_t b_idx = blk_base * 64u + (size_t) (i4 >> 3);
                    d_out[b_idx] = scale;
                    ds_out[b_idx] = scale * (float) sum;
                }
            };
            emit_i8m4(x0, tid);
            emit_i8m4(x1, tid + 256);
        }
        return;
    }
#endif
    (void) i8m_xq;
    (void) rows;
    (void) gr_xn_stride;
    if (n_embd <= 2048) {
        // Cache each thread's up-to-8 elements in registers (eliminates the second DRAM read of r_row).
        float cached[8];
        int k = 0;
        for (int i = tid; i < n_embd; i += 256, ++k) {
            float v = r_row[i];
            if constexpr (WRITE_PREV) {
                v = fmaf(bo[i], gw, v);
                r_row[i] = v;
            }
            cached[k] = v;
            ss = fmaf(v, v, ss);
        }
        const float total_ss = block_sum_256(ss, part);
        const float inv = rsqrtf(total_ss / float(n_embd) + eps);
        if (rs && tid == 0) rs[b] = inv;
        QB* q_base = nullptr;
        if constexpr (QUANT) {
            q_base = xq + ((size_t) t * hc + c) * (n_embd >> 5);
        }
        k = 0;
        for (int i = tid; i < n_embd; i += 256, ++k) {
            const float xi = cached[k] * inv * __ldg(wn + i);
            if (xn) xn_row[i] = xi;
            if constexpr (QUANT) q8_put(q_base, i, xi);
        }
        return;
    }

    for (int i = tid; i < n_embd; i += 256) {
        float v = r_row[i];
        if constexpr (WRITE_PREV) {
            v = fmaf(bo[i], gw, v);
            r_row[i] = v;
        }
        ss = fmaf(v, v, ss);
    }
    const float total_ss = block_sum_256(ss, part);
    const float inv = rsqrtf(total_ss / float(n_embd) + eps);
    if (rs && tid == 0) rs[b] = inv;

    QB* q_base = nullptr;
    if constexpr (QUANT) {
        q_base = xq + ((size_t) t * hc + c) * (n_embd >> 5);
    }
    for (int i = tid; i < n_embd; i += 256) {
        const float xi = r_row[i] * inv * __ldg(wn + i);
        if (xn) xn_row[i] = xi;
        if constexpr (QUANT) q8_put(q_base, i, xi);
    }
}

__global__ void __launch_bounds__(256)
q4_gr_write_kernel(float* r, const float* block_out,
                   const float* inject, int n_embd, int hc) {
    pdl_trigger();
    pdl_wait();
    const int b = blockIdx.x;
    const int t = b / hc;
    const int c = b - t * hc;
    const float gw = 2.0f * q4_sigmoid(inject[(size_t) t * hc + c] / float(hc));
    float* r_row = r + ((size_t) t * hc + c) * n_embd;
    const float* bo = block_out + (size_t) t * n_embd;
    if ((n_embd & 3) == 0 &&
        ((reinterpret_cast<uintptr_t>(r_row) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(bo) & 15u) == 0u)) {
        const int n4 = n_embd >> 2;
        float4* r4 = reinterpret_cast<float4*>(r_row);
        const float4* bo4 = reinterpret_cast<const float4*>(bo);
        for (int i = threadIdx.x; i < n4; i += 256) {
            float4 v = r4[i];
            const float4 b4 = bo4[i];
            v.x = fmaf(b4.x, gw, v.x);
            v.y = fmaf(b4.y, gw, v.y);
            v.z = fmaf(b4.z, gw, v.z);
            v.w = fmaf(b4.w, gw, v.w);
            r4[i] = v;
        }
        return;
    }
    for (int i = threadIdx.x; i < n_embd; i += 256) {
        r_row[i] = fmaf(bo[i], gw, r_row[i]);
    }
}

template <bool SPLIT, bool QUANT>
__global__ void __launch_bounds__(256)
q4_gr_silu_kernel(const float* __restrict__ in, float* __restrict__ lo, QB* __restrict__ lo_xq,
                  float* __restrict__ inject, int hc_lr, int hc, uint16_t* __restrict__ lob) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const float inv_hc = 1.0f / float(hc);
    const float* src = SPLIT ? (in + (size_t) t * (hc_lr + hc)) : (lo + (size_t) t * hc_lr);
    float* dst = lo + (size_t) t * hc_lr;
    QB* q_dst = QUANT ? (lo_xq + (size_t) t * (hc_lr >> 5)) : nullptr;

    if constexpr (SPLIT) {
        if (tid < hc && inject != nullptr) {
            inject[(size_t) t * hc + tid] = src[hc_lr + tid];
        }
    }
    for (int k0 = 0; k0 < hc_lr; k0 += 256) {
        const int k = k0 + tid;
        if (k < hc_lr) {
            const float v = src[k] * inv_hc;
            const float y = v * q4_sigmoid(v);
            dst[k] = y;
            if (lob) lob[(size_t) t * hc_lr + k] = q4_bf16_rne(y);
            if constexpr (QUANT) q8_put(q_dst, k, y);
        }
    }
}

#if !defined(__HIPCC__)
// The HC read's up projection and gate_mean in one pass, for a prompt batch (hc 4): a CTA computes the gate of 128
// tokens x 32 positions d of each of the 4 streams (BF16 mma.sync, FP32 accumulate, K = hc_lr in chunks of 32) and
// reduces it at once with xn recomputed from r (r * inv * w_norm, as q4_gr_norm_kernel computes it), so the
// n x hc_dim FP32 gate is never written.  lob: silu's rows in BF16; wup: the whole up matrix in BF16.
//
// Bound by the latency of the epilogue's r reads (64 KiB a CTA; 128 registers leave no room to hoist them), so r goes
// through shared memory: quarter tiles (64 tokens x 2 streams), double buffered with cp.async in the main loop's
// space, the first half prefetched into L2 while the gate is computed.  Each output sums its streams in ascending
// order, as q4_gr_gate_mean_kernel does.
template <bool QUANT>
__global__ void __launch_bounds__(256, 2)
q4_gr_up_mean_tc_kernel(const uint16_t* __restrict__ lob, const uint16_t* __restrict__ wup, const float* __restrict__ r,
                        const float* __restrict__ rs, const float* __restrict__ w_norm, float* __restrict__ mixed,
                        QB* __restrict__ mixed_xq, int n, int n_embd, int K) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int H = 4, BM = 128, BD = 32, NC = H * BD, KC = 32, KS = 40;   // KS: smem row stride (halves)
    constexpr int RQS = 72;                                                     // r quarter: token stride (floats)
    __shared__ __align__(16) unsigned char sm[2 * (BM + NC) * KS * 2];          // 40 KiB: 2 stages, then 2 r quarters
    static_assert(2 * 64 * RQS * 4 <= (int) sizeof(sm), "r quarters fit in the main loop's space");
    uint16_t* xs = reinterpret_cast<uint16_t*>(sm);                // [2][BM * KS]
    uint16_t* ws = reinterpret_cast<uint16_t*>(sm) + 2 * BM * KS;  // [2][NC * KS]
    float* rq = reinterpret_cast<float*>(sm);                       // [2][64 * RQS]
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, q = lane & 3;
    const int t0 = blockIdx.y * BM, d0 = blockIdx.x * BD;
    auto cp16 = [](void* s, const void* gp, bool ok) {
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"((uint32_t) __cvta_generic_to_shared(s)),
                     "l"(gp), "r"(ok ? 16 : 0));
    };
    // the epilogue's first half (tokens warp*16 + g: one 128-byte line per token and stream) into L2
    {
        const int tl = tid >> 2, c = tid & 3, t = t0 + (tl >> 3) * 16 + (tl & 7);
        if (t < n) asm volatile("prefetch.global.L2 [%0];" ::"l"(r + ((size_t) t * H + c) * n_embd + d0));
    }
    float acc[16][4];
#pragma unroll
    for (int i = 0; i < 16; ++i) acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.0f;

    auto issue = [&](int s, int k0) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {   // x: 128 rows x 4 x 16 B (rows past n read as zero)
            const int u = tid + i * 256, row = u >> 2, part = u & 3, t = t0 + row;
            cp16(xs + s * BM * KS + row * KS + part * 8, lob + (size_t) (t < n ? t : 0) * K + k0 + part * 8, t < n);
        }
#pragma unroll
        for (int i = 0; i < 2; ++i) {   // w: 128 gate columns (stream c, position d0 + dl) x 4 x 16 B
            const int u = tid + i * 256, col = u >> 2, part = u & 3, c = col / BD, dl = col - c * BD;
            cp16(ws + s * NC * KS + col * KS + part * 8, wup + ((size_t) c * n_embd + d0 + dl) * K + k0 + part * 8, true);
        }
        asm volatile("cp.async.commit_group;\n" ::);
    };
    issue(0, 0);
    int s = 0;
    for (int k0 = 0; k0 < K; k0 += KC) {
        if (k0 + KC < K) {
            issue(s ^ 1, k0 + KC);
            asm volatile("cp.async.wait_group 1;\n" ::);
        } else {
            asm volatile("cp.async.wait_group 0;\n" ::);
        }
        __syncthreads();
        const uint16_t* X = xs + s * BM * KS;
        const uint16_t* W = ws + s * NC * KS;
#pragma unroll
        for (int kk = 0; kk < KC; kk += 16) {
            uint32_t a0, a1, a2, a3;
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
                         : "r"((uint32_t) __cvta_generic_to_shared(X + (warp * 16 + (lane & 15)) * KS + kk + (lane >> 4) * 8)));
#pragma unroll
            for (int nt = 0; nt < 16; nt += 2) {   // two n tiles: matrices (nt, k lo), (nt, k hi), (nt+1, lo), (nt+1, hi)
                uint32_t b00, b01, b10, b11;
                const int m = lane >> 3;
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(b00), "=r"(b01), "=r"(b10), "=r"(b11)
                             : "r"((uint32_t) __cvta_generic_to_shared(W + ((nt + (m >> 1)) * 8 + (lane & 7)) * KS + kk + (m & 1) * 8)));
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, "
                             "{%8,%9}, {%0,%1,%2,%3};\n"
                             : "+f"(acc[nt][0]), "+f"(acc[nt][1]), "+f"(acc[nt][2]), "+f"(acc[nt][3])
                             : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b00), "r"(b01));
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, "
                             "{%8,%9}, {%0,%1,%2,%3};\n"
                             : "+f"(acc[nt + 1][0]), "+f"(acc[nt + 1][1]), "+f"(acc[nt + 1][2]), "+f"(acc[nt + 1][3])
                             : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b10), "r"(b11));
            }
        }
        __syncthreads();
        s ^= 1;
    }

    // acc[c * 4 + dlt][i * 2 + e]: token warp*16 + g + 8i, d = d0 + dlt*8 + 2q + e; a quad (q) holds one q8 block.
    // r quarter qi = (i, stream pair ch): token tl = warp*8 + g at tl * RQS, stream c = 2ch + cc at cc * 32 floats
    auto issue_r = [&](int qi) {
        const int ih = qi >> 1, ch = qi & 1;
        float* buf = rq + (qi & 1) * 64 * RQS;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int u = tid + j * 256, row = u >> 3, part = u & 7, tl = row >> 1, cc = row & 1;
            const int t = t0 + (tl >> 3) * 16 + 8 * ih + (tl & 7);
            cp16(buf + tl * RQS + cc * 32 + part * 4, r + ((size_t) (t < n ? t : 0) * H + ch * 2 + cc) * n_embd + d0 + part * 4, t < n);
        }
        asm volatile("cp.async.commit_group;\n" ::);
    };
    issue_r(0);
    issue_r(1);
    const float inv_hc = 1.0f / float(H);
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int t = t0 + warp * 16 + g + 8 * i;
        const bool ok = t < n;
        float rsv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (ok) {
            const float4 v = __ldg(reinterpret_cast<const float4*>(rs + (size_t) t * H));
            rsv[0] = v.x, rsv[1] = v.y, rsv[2] = v.z, rsv[3] = v.w;
        }
        float a[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) a[j] = 0.0f;
#pragma unroll
        for (int ch = 0; ch < 2; ++ch) {
            const int qi = i * 2 + ch;
            if (qi < 3) asm volatile("cp.async.wait_group 1;\n" ::);
            else asm volatile("cp.async.wait_group 0;\n" ::);
            __syncthreads();
            const float* buf = rq + (qi & 1) * 64 * RQS + (warp * 8 + g) * RQS;
#pragma unroll
            for (int dlt = 0; dlt < 4; ++dlt) {
                const int d = d0 + dlt * 8 + 2 * q;
#pragma unroll
                for (int cc = 0; cc < 2; ++cc) {
                    const int c = ch * 2 + cc;
                    const float2 rv = *reinterpret_cast<const float2*>(buf + cc * 32 + dlt * 8 + 2 * q);
                    const float2 wv = __ldg(reinterpret_cast<const float2*>(w_norm + (size_t) c * n_embd + d));
                    a[dlt * 2] = fmaf(rv.x * rsv[c] * wv.x, q4_sigmoid(acc[c * 4 + dlt][i * 2]), a[dlt * 2]);
                    a[dlt * 2 + 1] = fmaf(rv.y * rsv[c] * wv.y, q4_sigmoid(acc[c * 4 + dlt][i * 2 + 1]), a[dlt * 2 + 1]);
                }
            }
            __syncthreads();
            if (qi + 2 < 4) issue_r(qi + 2);
        }
        float y[8];
        float amax = 0.0f;
#pragma unroll
        for (int dlt = 0; dlt < 4; ++dlt) {
            const float v0 = a[dlt * 2] * inv_hc, v1 = a[dlt * 2 + 1] * inv_hc;
            y[dlt * 2] = v0, y[dlt * 2 + 1] = v1;
            if (ok) *reinterpret_cast<float2*>(mixed + (size_t) t * n_embd + d0 + dlt * 8 + 2 * q) = make_float2(v0, v1);
            amax = fmaxf(amax, fmaxf(fabsf(v0), fabsf(v1)));
        }
        if constexpr (QUANT) {
            // the block sum in warp_sum's order (block element dlt*8 + 2q + e paired across bit 4, 3, 2, 1, then 0),
            // so the block is native_quantize_q8_1's bytes
            float se[2];
#pragma unroll
            for (int e = 0; e < 2; ++e) se[e] = (y[e] + y[4 + e]) + (y[2 + e] + y[6 + e]);
#pragma unroll
            for (int o = 2; o > 0; o >>= 1) {
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
                se[0] += __shfl_xor_sync(0xffffffffu, se[0], o);
                se[1] += __shfl_xor_sync(0xffffffffu, se[1], o);
            }
            const float sum = se[0] + se[1];
            const float dq = strata::kernels::q8_1_finite(strata::kernels::q81_div(amax, 127.0f));
            // this thread's codes are bytes dlt*8 + 2q + {0,1}; 32-bit word dlt*2 + (q >> 1) takes lanes q&~1 and q|1:
            // the even lane stores the words of dlt 0, 1 and the odd lane those of dlt 2, 3
            uint32_t h[4];
#pragma unroll
            for (int dlt = 0; dlt < 4; ++dlt)
                h[dlt] = (uint32_t) (uint8_t) strata::kernels::q8_1_quant(y[dlt * 2], dq, amax) |
                         ((uint32_t) (uint8_t) strata::kernels::q8_1_quant(y[dlt * 2 + 1], dq, amax) << 8);
            const bool odd = q & 1;
            const uint32_t s0 = __shfl_xor_sync(0xffffffffu, odd ? h[0] : h[2], 1);
            const uint32_t s1 = __shfl_xor_sync(0xffffffffu, odd ? h[1] : h[3], 1);
            if (ok) {
                QB* blk = mixed_xq + (size_t) t * (n_embd >> 5) + (d0 >> 5);
                uint32_t* qw = reinterpret_cast<uint32_t*>(blk->qs);
                const int qp = q >> 1;
                if (!odd) qw[qp] = h[0] | (s0 << 16), qw[2 + qp] = h[1] | (s1 << 16);
                else qw[4 + qp] = s0 | (h[2] << 16), qw[6 + qp] = s1 | (h[3] << 16);
                if (q == 0) blk->ds = strata::kernels::q8_1_ds(dq, sum);
            }
        }
    }
#else
    __trap();   // q4_gr_up_mean_tc() launches it only on sm_80+
#endif
}
#endif

__device__ __forceinline__ float q4_sigmoid_fast(float x) {
#if defined(__HIPCC__)
    return 1.0f / (1.0f + __expf(-x));
#else
    return q4_sigmoid(x);
#endif
}

template <bool QUANT, int HC_FIXED = 0>
__global__ void __launch_bounds__(256)
q4_gr_gate_mean_kernel(const float* __restrict__ xn, const float* __restrict__ gate,
                       float* __restrict__ mixed, QB* __restrict__ mixed_xq,
                       int n_embd, int hc) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const int H = HC_FIXED > 0 ? HC_FIXED : hc;
    const float inv_hc = 1.0f / float(H);
    const size_t base = (size_t) t * H * n_embd;
    float* out = mixed + (size_t) t * n_embd;
    QB* q_out = QUANT ? (mixed_xq + (size_t) t * (n_embd >> 5)) : nullptr;

    if (!QUANT && HC_FIXED == 4 && (n_embd & 3) == 0 &&
        ((reinterpret_cast<uintptr_t>(xn) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(gate) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(out) & 15u) == 0u)) {
        const int n4 = n_embd >> 2;
        const size_t base4 = base >> 2;
        const float4* xn4 = reinterpret_cast<const float4*>(xn);
        const float4* gate4 = reinterpret_cast<const float4*>(gate);
        float4* out4 = reinterpret_cast<float4*>(out);
        for (int d4 = tid; d4 < n4; d4 += 256) {
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const size_t idx4 = base4 + (size_t) c * n4 + d4;
                const float4 xv = __ldg(xn4 + idx4);
                const float4 gv = __ldg(gate4 + idx4);
                a0 = fmaf(xv.x, q4_sigmoid_fast(gv.x), a0);
                a1 = fmaf(xv.y, q4_sigmoid_fast(gv.y), a1);
                a2 = fmaf(xv.z, q4_sigmoid_fast(gv.z), a2);
                a3 = fmaf(xv.w, q4_sigmoid_fast(gv.w), a3);
            }
            out4[d4] = make_float4(a0 * inv_hc, a1 * inv_hc, a2 * inv_hc, a3 * inv_hc);
        }
        return;
    }

    for (int d = tid; d < n_embd; d += 256) {
        float acc = 0.0f;
        if constexpr (HC_FIXED > 0) {
#pragma unroll
            for (int c = 0; c < HC_FIXED; ++c) {
                const size_t idx = base + (size_t) c * n_embd + d;
                acc = fmaf(__ldg(xn + idx), q4_sigmoid(__ldg(gate + idx)), acc);
            }
        } else {
            for (int c = 0; c < H; ++c) {
                const size_t idx = base + (size_t) c * n_embd + d;
                acc = fmaf(__ldg(xn + idx), q4_sigmoid(__ldg(gate + idx)), acc);
            }
        }
        const float y = acc * inv_hc;
        out[d] = y;
        if constexpr (QUANT) q8_put(q_out, d, y);
    }
}

// ---- 2. PLE N-gram Engram Kernels ----

__global__ void __launch_bounds__(256)
q4_ple_gate_norm_kernel(const float* __restrict__ ple_k, const float* __restrict__ ple_v,
                        const float* __restrict__ hidden,
                        const float* __restrict__ w_nk, const float* __restrict__ w_nq,
                        const float* __restrict__ w_nc,
                        float* __restrict__ gated, float* __restrict__ conv_in,
                        int n_embd, int hc, float eps) {
    __shared__ float part[8];
    const int b = blockIdx.x;
    const int t = b / hc;
    const int c = b - t * hc;
    const int tid = threadIdx.x;
    const size_t row_off = ((size_t) t * hc + c) * n_embd;
    const size_t w_off = (size_t) c * n_embd;
    const float* kr = ple_k + row_off;
    const float* hr = hidden + row_off;
    const float* vr = ple_v + (size_t) t * n_embd;

    float ssk = 0.0f, ssq = 0.0f;
    for (int d = tid; d < n_embd; d += 256) {
        const float kv = kr[d], hv = hr[d];
        ssk = fmaf(kv, kv, ssk);
        ssq = fmaf(hv, hv, ssq);
    }
    const float inv_k = rsqrtf(block_sum_256(ssk, part) / float(n_embd) + eps);
    const float inv_q = rsqrtf(block_sum_256(ssq, part) / float(n_embd) + eps);

    float dot = 0.0f;
    for (int d = tid; d < n_embd; d += 256) {
        const float kn = kr[d] * inv_k * w_nk[w_off + d];
        const float qn = hr[d] * inv_q * w_nq[w_off + d];
        dot = fmaf(kn, qn, dot);
    }
    const float s = block_sum_256(dot, part) / sqrtf(float(n_embd));
    const float mag = sqrtf(fmaxf(fabsf(s), 1e-6f));
    const float sgn = (s > 0.0f) ? 1.0f : ((s < 0.0f) ? -1.0f : 0.0f);
    const float g = q4_sigmoid(sgn * mag);

    float ssg = 0.0f;
    for (int d = tid; d < n_embd; d += 256) {
        const float gv = vr[d] * g;
        gated[row_off + d] = gv;
        ssg = fmaf(gv, gv, ssg);
    }
    const float inv_g = rsqrtf(block_sum_256(ssg, part) / float(n_embd) + eps);
    for (int d = tid; d < n_embd; d += 256) {
        conv_in[row_off + d] = gated[row_off + d] * inv_g * w_nc[w_off + d];
    }
}

__device__ __forceinline__ void ple_conv_res_body(const float* __restrict__ conv_in, const float* __restrict__ gated,
                                                  const float* __restrict__ w_conv, float* __restrict__ hist,
                                                  float* __restrict__ hidden, int channels, int conv_k, int dil,
                                                  int rows, void* __restrict__ snap, size_t stride, unsigned snaps,
                                                  int snap_fmt, uint32_t* snap_ovf) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    const int hlen = (conv_k - 1) * dil;   // 9 for conv_k=4, dil=3
    float h[16];
    float* hc_ptr = hist + (size_t) c * hlen;
    for (int r = 0; r < hlen; ++r) h[r] = hc_ptr[r];

    const float* wc = w_conv + (size_t) c * conv_k;
    bool ovf = false;
    for (int t = 0; t < rows; ++t) {
        const size_t idx = (size_t) t * channels + c;
        const float x_cur = conv_in[idx];
        float sum = 0.0f;
        for (int k = 0; k < conv_k - 1; ++k) {
            sum = fmaf(h[k * dil], wc[k], sum);
        }
        sum = fmaf(x_cur, wc[conv_k - 1], sum);
        const float act = sum * q4_sigmoid(sum);
        hidden[idx] += gated[idx] + act;

        for (int r = 0; r < hlen - 1; ++r) h[r] = h[r + 1];
        h[hlen - 1] = x_cur;
        if (void* sp = snap_slot_of(snap, stride, snaps, t, snap_fmt)) {
            if (snap_fmt == 0) {
                float* dst = static_cast<float*>(sp) + (size_t) c * hlen;
                for (int r = 0; r < hlen; ++r) dst[r] = h[r];
            } else {
                uint16_t* dst = static_cast<uint16_t*>(sp) + (size_t) c * hlen;
                for (int r = 0; r < hlen; ++r)
                    dst[r] = (snap_fmt == 1) ? q4_snap_pack_f16(h[r], ovf) : q4_snap_pack_bf16(h[r]);
            }
        }
    }
    if (ovf && snap_ovf) atomicOr(snap_ovf, 1u);
    for (int r = 0; r < hlen; ++r) hc_ptr[r] = h[r];
}

__global__ void __launch_bounds__(256)
q4_ple_conv_res_kernel(const float* __restrict__ conv_in, const float* __restrict__ gated,
                       const float* __restrict__ w_conv, float* __restrict__ hist,
                       float* __restrict__ hidden, int channels, int conv_k, int dil, int rows,
                       void* __restrict__ snap, size_t stride, unsigned snaps, int snap_fmt, uint32_t* snap_ovf) {
    ple_conv_res_body(conv_in, gated, w_conv, hist, hidden, channels, conv_k, dil, rows, snap, stride, snaps,
                      snap_fmt, snap_ovf);
}

__global__ void __launch_bounds__(256)
q4_ple_conv_res_seqs_kernel(const float* __restrict__ conv_in, const float* __restrict__ gated,
                            const float* __restrict__ w_conv, const SeqStates seqs,
                            float* __restrict__ hidden, int channels, int conv_k, int dil) {
    const int k = blockIdx.y;
    const size_t off = (size_t) seqs.first[k] * channels;
    ple_conv_res_body(conv_in + off, gated + off, w_conv, seqs.state[k], hidden + off,
                      channels, conv_k, dil, seqs.rows[k], seqs.snap[k], 0, seqs.snap[k] ? 1u : 0u,
                      seqs.snap_fmt, seqs.snap_ovf);
}

// Parallel prefill variant (rows >= 32, no snapshots): 2D grid (grid(channels, 256), rows).
__global__ void __launch_bounds__(256)
q4_ple_conv_res_batch_kernel(const float* __restrict__ conv_in, const float* __restrict__ gated,
                             const float* __restrict__ w_conv, const float* __restrict__ hist,
                             float* __restrict__ hidden, int channels, int conv_k, int dil) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    const int t = blockIdx.y;
    const int hlen = (conv_k - 1) * dil;
    const float* wc = w_conv + (size_t) c * conv_k;
    const float* hc_ptr = hist + (size_t) c * hlen;
    float sum = 0.0f;
    for (int k = 0; k < conv_k; ++k) {
        const int p = t - (conv_k - 1 - k) * dil;
        const float x = (p >= 0) ? conv_in[(size_t) p * channels + c] : hc_ptr[hlen + p];
        sum = fmaf(x, wc[k], sum);
    }
    const size_t idx = (size_t) t * channels + c;
    const float act = sum * q4_sigmoid(sum);
    hidden[idx] += gated[idx] + act;
}

__global__ void __launch_bounds__(256)
q4_ple_hist_update_kernel(const float* __restrict__ conv_in, float* __restrict__ hist,
                          int channels, int hlen, int rows) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    float h[16];
    float* hc_ptr = hist + (size_t) c * hlen;
    for (int r = 0; r < hlen; ++r) {
        const int p = rows - hlen + r;
        h[r] = (p >= 0) ? conv_in[(size_t) p * channels + c] : hc_ptr[rows + r];
    }
    for (int r = 0; r < hlen; ++r) hc_ptr[r] = h[r];
}

#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
// Read-only PLE dilated causal conv1d + SiLU + residual add: never mutates `hist`; stashes `conv_in` into `ro_in`.
__global__ void __launch_bounds__(256)
q4_ple_conv_res_ro_kernel(const float* __restrict__ conv_in, const float* __restrict__ gated,
                          const float* __restrict__ w_conv, const float* __restrict__ hist,
                          float* __restrict__ ro_in, float* __restrict__ hidden,
                          int channels, int conv_k, int dil, int rows) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    const int hlen = (conv_k - 1) * dil;
    float h[16];
    const float* hc_ptr = hist + (size_t) c * hlen;
    for (int r = 0; r < hlen; ++r) h[r] = hc_ptr[r];

    const float* wc = w_conv + (size_t) c * conv_k;
    for (int t = 0; t < rows; ++t) {
        const size_t idx = (size_t) t * channels + c;
        const float x_cur = conv_in[idx];
        ro_in[idx] = x_cur;
        float sum = 0.0f;
        for (int k = 0; k < conv_k - 1; ++k) {
            sum = fmaf(h[k * dil], wc[k], sum);
        }
        sum = fmaf(x_cur, wc[conv_k - 1], sum);
        const float act = sum * q4_sigmoid(sum);
        hidden[idx] += gated[idx] + act;

        for (int r = 0; r < hlen - 1; ++r) h[r] = h[r + 1];
        h[hlen - 1] = x_cur;
    }
}

__global__ void __launch_bounds__(256)
q4_ple_hist_commit_kernel(const float* __restrict__ ro_in, float* __restrict__ hist,
                          int channels, int hlen, int n_keep, Q4CommitPath path, bool use_path) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    float h[16];
    float* hc_ptr = hist + (size_t) c * hlen;
    for (int r = 0; r < hlen; ++r) h[r] = hc_ptr[r];
    for (int step = 0; step < n_keep; ++step) {
        const int row = use_path ? (int) path.idx[step] : step;
        for (int r = 0; r < hlen - 1; ++r) h[r] = h[r + 1];
        h[hlen - 1] = ro_in[(size_t) row * channels + c];
    }
    for (int r = 0; r < hlen; ++r) hc_ptr[r] = h[r];
}

// Tree-aware read-only PLE dilated causal conv1d + SiLU + residual add (B <= 8).
__global__ void __launch_bounds__(256)
q4_ple_conv_res_ro_tree_kernel(const float* __restrict__ conv_in, const float* __restrict__ gated,
                               const float* __restrict__ w_conv, const float* __restrict__ hist,
                               float* __restrict__ ro_in, float* __restrict__ hidden,
                               const PolyTreeSpec* __restrict__ d_tree,
                               int channels, int conv_k, int dil, int rows) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    const int hlen = (conv_k - 1) * dil;
    float h[16];
    float xv[8];
    const float* hc_ptr = hist + (size_t) c * hlen;
    for (int r = 0; r < hlen; ++r) h[r] = hc_ptr[r];
    for (int t = 0; t < rows; ++t) {
        const size_t idx = (size_t) t * channels + c;
        const float x_cur = conv_in[idx];
        xv[t] = x_cur;
        ro_in[idx] = x_cur;
    }
    const float* wc = w_conv + (size_t) c * conv_k;
    for (int t = 0; t < rows; ++t) {
        const int dep = (int) d_tree->depth[t];
        float sum = 0.0f;
        for (int k = 0; k < conv_k - 1; ++k) {
            const int lag = (conv_k - 1 - k) * dil;
            const float tap = (dep >= lag) ? xv[(int) d_tree->anc[t][dep - lag]] : h[hlen + dep - lag];
            sum = fmaf(tap, wc[k], sum);
        }
        sum = fmaf(xv[t], wc[conv_k - 1], sum);
        const size_t idx = (size_t) t * channels + c;
        const float act = sum * q4_sigmoid(sum);
        hidden[idx] += gated[idx] + act;
    }
}

// Dense tree sel_ids / sel_count builder for short/medium context (pos + rows <= sel_cap).
__global__ void __launch_bounds__(256)
q4_tree_build_dense_sel_kernel(const PolyTreeSpec* __restrict__ d_tree, int32_t* __restrict__ sel_ids,
                               int sel_cap, int32_t* __restrict__ sel_count, long long pos,
                               const long long* __restrict__ at) {
    const int b = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;
    const int p0 = (int) (at ? at[0] : pos);
    int32_t* dst = sel_ids + (size_t) b * (size_t) sel_cap;
    for (int k = tid; k < p0; k += 256) dst[k] = k;
    const int dep = (int) d_tree->depth[b];
    if (tid <= dep) {
        dst[p0 + tid] = p0 + (int) d_tree->anc[b][tid];
    }
    if (tid == 0) sel_count[b] = p0 + dep + 1;
}

// Single-launch KV compaction across all attention layers for accepted tree branch path.idx[0..n_keep-1].
// Because pre-order DFS guarantees path.idx[step] >= step, forward copy in step = 1..n_keep-1 is race-free in place.
__global__ void __launch_bounds__(256)
q4_kv_compact_all_layers_kernel(const Q4KvCompactLayer* __restrict__ layers, int kv_mode,
                                int n_kv, int head_dim, size_t q8_rs, size_t nvfp4_row_b, long long pos0, int n_keep,
                                Q4CommitPath path) {
    const Q4KvCompactLayer L = layers[blockIdx.y];
    const int tid = (int) blockIdx.x * (int) blockDim.x + (int) threadIdx.x;
    const size_t stride = (size_t) n_kv * (size_t) head_dim;
    if (kv_mode == 0) {
        // FP16: keys/vals [pos, stride] uint16_t
        if ((size_t) tid >= stride) return;
        uint16_t* kp = static_cast<uint16_t*>(L.k_primary);
        uint16_t* vp = static_cast<uint16_t*>(L.v_primary);
        for (int step = 1; step < n_keep; ++step) {
            const int src = (int) path.idx[step];
            if (src == step) continue;
            kp[(size_t) (pos0 + step) * stride + tid] = kp[(size_t) (pos0 + src) * stride + tid];
            vp[(size_t) (pos0 + step) * stride + tid] = vp[(size_t) (pos0 + src) * stride + tid];
        }
    } else if (kv_mode == 1 || kv_mode == 3) {
        // Q8_0 (or Q4_0's Q8 mirror + Q4 blocks): codes [pos, cs] int8_t, scales [pos, ss] uint16_t
        const size_t cs = q8_rs ? q8_rs : stride;
        const size_t ss = cs >> 5;
        const size_t nb = stride >> 5;
        if ((size_t) tid < stride) {
            int8_t* kc = static_cast<int8_t*>(L.k_primary);
            int8_t* vc = static_cast<int8_t*>(L.v_primary);
            for (int step = 1; step < n_keep; ++step) {
                const int src = (int) path.idx[step];
                if (src == step) continue;
                kc[(size_t) (pos0 + step) * cs + tid] = kc[(size_t) (pos0 + src) * cs + tid];
                vc[(size_t) (pos0 + step) * cs + tid] = vc[(size_t) (pos0 + src) * cs + tid];
            }
        }
        if ((size_t) tid < nb) {
            uint16_t* ks = static_cast<uint16_t*>(L.k_aux);
            uint16_t* vs = static_cast<uint16_t*>(L.v_aux);
            for (int step = 1; step < n_keep; ++step) {
                const int src = (int) path.idx[step];
                if (src == step) continue;
                ks[(size_t) (pos0 + step) * ss + tid] = ks[(size_t) (pos0 + src) * ss + tid];
                vs[(size_t) (pos0 + step) * ss + tid] = vs[(size_t) (pos0 + src) * ss + tid];
            }
            if (kv_mode == 3) {
                if (L.k_q4) {
                    block_q4_0* kq = static_cast<block_q4_0*>(L.k_q4);
                    for (int step = 1; step < n_keep; ++step) {
                        const int src = (int) path.idx[step];
                        if (src == step) continue;
                        kq[(size_t) (pos0 + step) * nb + tid] = kq[(size_t) (pos0 + src) * nb + tid];
                    }
                }
                if (L.v_q4) {
                    block_q4_0* vq = static_cast<block_q4_0*>(L.v_q4);
                    for (int step = 1; step < n_keep; ++step) {
                        const int src = (int) path.idx[step];
                        if (src == step) continue;
                        vq[(size_t) (pos0 + step) * nb + tid] = vq[(size_t) (pos0 + src) * nb + tid];
                    }
                }
            }
        }
    } else if (kv_mode == 2) {
        // NVFP4: bytes per row computed on host
        const size_t row_b = nvfp4_row_b;
        if ((size_t) tid >= row_b) return;
        uint8_t* kp = static_cast<uint8_t*>(L.k_primary);
        uint8_t* vp = static_cast<uint8_t*>(L.v_primary);
        for (int step = 1; step < n_keep; ++step) {
            const int src = (int) path.idx[step];
            if (src == step) continue;
            kp[(size_t) (pos0 + step) * row_b + tid] = kp[(size_t) (pos0 + src) * row_b + tid];
            vp[(size_t) (pos0 + step) * row_b + tid] = vp[(size_t) (pos0 + src) * row_b + tid];
        }
    }
}

__global__ void __launch_bounds__(256)
q4_compact_rows_f32_kernel(float* __restrict__ buf, size_t row_floats, int n_keep, Q4CommitPath path) {
    const size_t i = (size_t) blockIdx.x * (size_t) blockDim.x + (size_t) threadIdx.x;
    if (i >= row_floats) return;
    for (int step = 1; step < n_keep; ++step) {
        const int src = (int) path.idx[step];
        if (src == step) continue;
        buf[(size_t) step * row_floats + i] = buf[(size_t) src * row_floats + i];
    }
}
#endif

// ---- 3. QSA Indexer & Sparse GQA Attention Kernels ----

__device__ __forceinline__ void pool_and_rope_block(
        const float* __restrict__ raw_cur, const float* __restrict__ raw_ring,
        const float* __restrict__ w_k_norm, float* __restrict__ dst_pool,
        int idx_dim, int idx_block, int n_rot, float theta_scale, int sections,
        long long p_end, long long p0, long long turn_first, const int32_t* block_axis3,
        float eps, float* s_vec, float* s_part) {
    const int d = threadIdx.x;
    float sum = 0.0f;
    for (int k = 0; k < idx_block; ++k) {
        const long long pk = p_end - (idx_block - 1 - k);
        const float* src = (pk >= p0)
            ? (raw_cur + (size_t) (pk - p0) * idx_dim)
            : (raw_ring + (size_t) (pk & (kIdxRawRing - 1)) * idx_dim);
        sum += src[d];
    }
    const float m = sum * (1.0f / float(idx_block));
    float ss = m * m;
    const int lane = d & 31, warp = d >> 5;
    ss = warp_sum(ss);
    if (lane == 0) s_part[warp] = ss;
    __syncthreads();
    const int n_warps = idx_dim >> 5;
    float total_ss = 0.0f;
    for (int w = 0; w < n_warps; ++w) total_ss += s_part[w];
    const float inv = rsqrtf(total_ss / float(idx_dim) + eps);
    s_vec[d] = m * inv * w_k_norm[d];
    __syncthreads();

    const int half = n_rot >> 1;
    if (d < half) {
        const float rp = block_axis3 ? float(block_axis3[(d % sections) % 3]) : float(turn_first);
        const float theta = rp * powf(theta_scale, float(d));
        const float c = cosf(theta), s = sinf(theta);
        const float x0 = s_vec[d], x1 = s_vec[d + half];
        dst_pool[d] = x0 * c - x1 * s;
        dst_pool[d + half] = x0 * s + x1 * c;
    } else if (d >= n_rot) {
        dst_pool[d] = s_vec[d];
    }
}

// Small batch (rows <= kIdxRawRing - idx_block): pools completed blocks and writes raw keys to ring in one race-free launch.
__global__ void q4_idx_store_pool_small_kernel(
        const float* __restrict__ idx_kraw, const float* __restrict__ w_k_norm,
        float* __restrict__ idx_raw_ring, float* __restrict__ idx_pool,
        int idx_dim, int idx_block, int n_rot, float theta_scale, int sections,
        long long pos, long long turn0, float eps, const long long* __restrict__ at,
        const int32_t* __restrict__ block_axes) {
    __shared__ float s_vec[256];
    __shared__ float s_part[8];
    const int t = blockIdx.x;
    const int d = threadIdx.x;
    const long long p0 = at ? at[0] : pos;
    const long long t0 = at ? at[1] : turn0;
    const long long p = p0 + t;

    if (p % idx_block == idx_block - 1) {
        const long long b = p / idx_block;
        const long long turn_first = t0 + t - (idx_block - 1);
        const int32_t* ax = block_axes ? (block_axes + (size_t) t * 3) : nullptr;
        pool_and_rope_block(idx_kraw, idx_raw_ring, w_k_norm, idx_pool + (size_t) b * idx_dim,
                            idx_dim, idx_block, n_rot, theta_scale, sections,
                            p, p0, turn_first, ax, eps, s_vec, s_part);
    }
    idx_raw_ring[(size_t) (p & (kIdxRawRing - 1)) * idx_dim + d] = idx_kraw[(size_t) t * idx_dim + d];
}

// Large batch (rows > 12): step 1 pools completed blocks without writing ring; step 2 saves tail to ring.
__global__ void q4_idx_pool_only_kernel(
        const float* __restrict__ idx_kraw, const float* __restrict__ w_k_norm,
        const float* __restrict__ idx_raw_ring, float* __restrict__ idx_pool,
        int idx_dim, int idx_block, int n_rot, float theta_scale, int sections,
        long long pos, long long turn0, float eps, const int32_t* __restrict__ block_axes) {
    __shared__ float s_vec[256];
    __shared__ float s_part[8];
    const int t = blockIdx.x;
    const long long p = pos + t;
    if (p % idx_block != idx_block - 1) return;
    const long long b = p / idx_block;
    const long long turn_first = turn0 + t - (idx_block - 1);
    const int32_t* ax = block_axes ? (block_axes + (size_t) t * 3) : nullptr;
    pool_and_rope_block(idx_kraw, idx_raw_ring, w_k_norm, idx_pool + (size_t) b * idx_dim,
                        idx_dim, idx_block, n_rot, theta_scale, sections,
                        p, pos, turn_first, ax, eps, s_vec, s_part);
}

__global__ void q4_idx_save_tail_kernel(
        const float* __restrict__ idx_kraw, float* __restrict__ idx_raw_ring,
        int idx_dim, int idx_block, long long pos, int rows) {
    const int d = threadIdx.x;
    const int keep = rows < (idx_block - 1) ? rows : (idx_block - 1);
    const int first = rows - keep;
    for (int t = first; t < rows; ++t) {
        const long long p = pos + t;
        idx_raw_ring[(size_t) (p & (kIdxRawRing - 1)) * idx_dim + d] = idx_kraw[(size_t) t * idx_dim + d];
    }
}

__global__ void q4_idx_store_pool_seqs_kernel(
        const float* __restrict__ idx_kraw, const float* __restrict__ w_k_norm,
        const Q4IdxSeqs seqs, const long long* __restrict__ at,
        int idx_dim, int idx_block, int n_rot, float theta_scale, int sections, float eps) {
    __shared__ float s_vec[256];
    __shared__ float s_part[8];
    const int r = blockIdx.x;
    const int d = threadIdx.x;
    const long long p = at[2 * r];
    const long long trn = at[2 * r + 1];
    float* ring = seqs.raw_ring[r];
    // Walk back to the first row of this sequence's contiguous segment so pool_and_rope_block reads all
    // in-flight rows from read-only idx_kraw (zero race with sibling blocks writing raw_ring).
    int r0 = r;
    while (r0 > 0 && seqs.raw_ring[r0 - 1] == ring) --r0;
    const long long p0 = at[2 * r0];
    const float* raw_cur = idx_kraw + (size_t) r0 * idx_dim;

    if (p % idx_block == idx_block - 1) {
        const long long b = p / idx_block;
        const long long turn_first = trn - (idx_block - 1);
        pool_and_rope_block(raw_cur, ring, w_k_norm, seqs.pool[r] + (size_t) b * idx_dim,
                            idx_dim, idx_block, n_rot, theta_scale, sections,
                            p, p0, turn_first, nullptr, eps, s_vec, s_part);
    }
    ring[(size_t) (p & (kIdxRawRing - 1)) * idx_dim + d] = idx_kraw[(size_t) r * idx_dim + d];
}

// Warp-per-block indexer scoring: score[t, b] = (1/sqrt(idx_dim)) * sum_h relu(q[t, h] . pool[b]).
__global__ void __launch_bounds__(256)
q4_qsa_score_kernel(const float* __restrict__ idx_q, const float* __restrict__ idx_pool,
                    float* __restrict__ score, int score_stride, int max_blocks,
                    int idx_heads, int idx_dim, int idx_block, long long pos,
                    const long long* __restrict__ at) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int b = blockIdx.x * 8 + warp;
    const int t = blockIdx.y;
    if (b >= max_blocks) return;

    const long long p = (at ? at[0] : pos) + t;
    const long long nv = (p + 1) / idx_block;
    if (b >= nv) {
        if (lane == 0) score[(size_t) t * score_stride + b] = -INFINITY;
        return;
    }

    const float* kb = idx_pool + (size_t) b * idx_dim;
    const float* qt = idx_q + (size_t) t * idx_heads * idx_dim;
    const float inv_sqrt_d = rsqrtf(float(idx_dim));

    float total = 0.0f;
    if (idx_dim == 128) {
        const float4 k4 = *reinterpret_cast<const float4*>(kb + lane * 4);
        for (int h = 0; h < idx_heads; ++h) {
            const float4 q4 = *reinterpret_cast<const float4*>(qt + h * 128 + lane * 4);
            float d = k4.x * q4.x + k4.y * q4.y + k4.z * q4.z + k4.w * q4.w;
            d = warp_sum(d);
            total += (d > 0.0f ? d : 0.0f);
        }
    } else {
        for (int h = 0; h < idx_heads; ++h) {
            const float* qh = qt + (size_t) h * idx_dim;
            float d = 0.0f;
            for (int i = lane; i < idx_dim; i += WARP) d = fmaf(kb[i], qh[i], d);
            d = warp_sum(d);
            total += (d > 0.0f ? d : 0.0f);
        }
    }
    if (lane == 0) score[(size_t) t * score_stride + b] = total * inv_sqrt_d;
}

// Small-M (rows = 2..15) tiled warp-per-block indexer scoring for idx_dim == 128:
// Reads each 512B idx_pool[b] block ONCE into registers (vs rows x reads in q4_qsa_score_kernel!) and scores
// up to 8 rows per LDS pass with the exact same float4 + warp_sum order (0-ULP bit-exact to q4_qsa_score_kernel).
template <int MAX_R>
__global__ void __launch_bounds__(256)
q4_qsa_score_small_tiled_kernel(const float* __restrict__ idx_q, const float* __restrict__ idx_pool,
                                float* __restrict__ score, int score_stride, int max_blocks,
                                int rows, int idx_heads, int idx_block, long long pos,
                                const long long* __restrict__ at) {
    // Up to MAX_R rows x 4 heads (or 8 heads for MAX_R <= 4) x 128 floats = 16 KiB LDS -> 3 CTAs/CU.
    __shared__ __align__(16) float4 sq[MAX_R * 4][32];
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int b = (int) blockIdx.x * 8 + warp;
    const bool b_valid = (b < max_blocks);
    const long long p0 = at ? at[0] : pos;
    const long long nv_max = (p0 + rows) / idx_block;
    const float inv_sqrt_d = rsqrtf(128.0f);

    float4 k4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (b_valid && b < nv_max) {
        k4 = *reinterpret_cast<const float4*>(idx_pool + (size_t) b * 128u + (size_t) lane * 4u);
    }

    for (int r0 = 0; r0 < rows; r0 += MAX_R) {
        const int rc = min(MAX_R, rows - r0);
        for (int h0 = 0; h0 < idx_heads; h0 += 4) {
            const int hc = min(4, idx_heads - h0);
            const int total_q4 = rc * hc * 32;
            for (int idx = tid; idx < total_q4; idx += 256) {
                const int rh = idx >> 5;
                const int l = idx & 31;
                const int lt = rh / hc;
                const int lh = rh - lt * hc;
                sq[rh][l] = *reinterpret_cast<const float4*>(
                    idx_q + ((size_t) (r0 + lt) * (size_t) idx_heads + (size_t) (h0 + lh)) * 128u + (size_t) l * 4u);
            }
            __syncthreads();
            if (b_valid) {
                for (int lt = 0; lt < rc; ++lt) {
                    const int t = r0 + lt;
                    const long long nv = (p0 + t + 1) / idx_block;
                    if (b >= nv) {
                        if (h0 == 0 && lane == 0) score[(size_t) t * score_stride + b] = -INFINITY;
                        continue;
                    }
                    float total = (h0 == 0) ? 0.0f : score[(size_t) t * score_stride + b];
#pragma unroll
                    for (int lh = 0; lh < 4; ++lh) {
                        if (lh < hc) {
                            const float4 q4 = sq[lt * hc + lh][lane];
                            float d = k4.x * q4.x + k4.y * q4.y + k4.z * q4.z + k4.w * q4.w;
                            d = warp_sum(d);
                            total += (d > 0.0f ? d : 0.0f);
                        }
                    }
                    if (lane == 0) {
                        score[(size_t) t * score_stride + b] =
                            (h0 + hc >= idx_heads) ? (total * inv_sqrt_d) : total;
                    }
                }
            }
            if (h0 + 4 < idx_heads || r0 + MAX_R < rows) __syncthreads();
        }
    }
}

// The same scores for a batch of rows, idx_dim 128 (Qwen4's indexer): a CTA scores 32 rows against 64 pooled blocks
// from shared memory, a thread two rows by four blocks, so a block's 512 bytes are read from memory once a CTA instead
// of once a row. A head's dot product is the 32 four-term partials q4_qsa_score_kernel's lanes form, added in the
// order of its warp_sum (the lane 16 apart first, then 8, 4, 2, 1): the partials are taken in bit-reversed lane order
// and merged as a binary counter merges, so each sum pairs the same two values, and the scores have the same bits.
constexpr int kScT = 32, kScB = 64;
__device__ __forceinline__ int sc_swz(int r, int l) { return ((l ^ r) & 31) * 4; }   // a row's quad l in shared memory

__global__ void __launch_bounds__(256)
q4_qsa_score_tiled_kernel(const float* __restrict__ idx_q, const float* __restrict__ idx_pool,
                          float* __restrict__ score, int score_stride, int max_blocks, int rows, int idx_heads,
                          int idx_dim, int idx_block, long long pos, const long long* __restrict__ at) {
    __shared__ __align__(16) float sk[kScB][128];
    __shared__ __align__(16) float sq[kScT][128];
    const int tid = threadIdx.x;
    const int tx = tid & 15, ty = tid >> 4;
    const int b0 = blockIdx.x * kScB, t0 = blockIdx.y * kScT;
    const long long p0 = at ? at[0] : pos;
    // the pooled blocks this CTA can see: none past the last row's
    const long long nv_last = (p0 + min(t0 + kScT, rows)) / idx_block;
    for (int i = tid; i < kScB * 32; i += 256) {
        const int r = i >> 5, l = i & 31;
        float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
        if (b0 + r < max_blocks && b0 + r < nv_last)
            v = *reinterpret_cast<const float4*>(idx_pool + (size_t) (b0 + r) * 128 + l * 4);
        *reinterpret_cast<float4*>(&sk[r][sc_swz(r, l)]) = v;
    }
    float total[2][4];
#pragma unroll
    for (int a = 0; a < 2; ++a)
#pragma unroll
        for (int c = 0; c < 4; ++c) total[a][c] = 0.0f;

    for (int h = 0; h < idx_heads; ++h) {
        __syncthreads();
        for (int i = tid; i < kScT * 32; i += 256) {
            const int r = i >> 5, l = i & 31;
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
            if (t0 + r < rows)
                v = *reinterpret_cast<const float4*>(idx_q + ((size_t) (t0 + r) * idx_heads + h) * 128 + l * 4);
            *reinterpret_cast<float4*>(&sq[r][sc_swz(r, l)]) = v;
        }
        __syncthreads();
        float st[2][4][5];   // a binary counter's partial sums, by level
#pragma unroll
        for (int j = 0; j < 32; ++j) {
            const int l = ((j & 1) << 4) | ((j & 2) << 2) | (j & 4) | ((j & 8) >> 2) | ((j & 16) >> 4);
            float4 qv[2], kv[4];
#pragma unroll
            for (int a = 0; a < 2; ++a) {
                const int r = ty + 16 * a;
                qv[a] = *reinterpret_cast<const float4*>(&sq[r][sc_swz(r, l)]);
            }
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const int r = tx + 16 * c;
                kv[c] = *reinterpret_cast<const float4*>(&sk[r][sc_swz(r, l)]);
            }
#pragma unroll
            for (int a = 0; a < 2; ++a)
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const float4 k4 = kv[c], q4 = qv[a];
                    float v = k4.x * q4.x + k4.y * q4.y + k4.z * q4.z + k4.w * q4.w;
                    int lvl = 0;
#pragma unroll
                    for (; lvl < 5 && ((j >> lvl) & 1); ++lvl) v = st[a][c][lvl] + v;
                    if (lvl < 5) st[a][c][lvl] = v;
                    else total[a][c] += (v > 0.0f ? v : 0.0f);
                }
        }
    }
    const float inv_sqrt_d = rsqrtf(float(idx_dim));   // the argument, not 128.0f: a constant folds to other bits
#pragma unroll
    for (int a = 0; a < 2; ++a) {
        const int t = t0 + ty + 16 * a;
        if (t >= rows) continue;
        const long long nv = (p0 + t + 1) / idx_block;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const int b = b0 + tx + 16 * c;
            if (b >= max_blocks) continue;
            score[(size_t) t * score_stride + b] = b >= nv ? -INFINITY : total[a][c] * inv_sqrt_d;
        }
    }
}

__device__ __forceinline__ uint32_t order_key(float s) {
    const float v = s + 0.0f;
    if (!(v == v)) return 0u;
    const uint32_t b = __float_as_uint(v);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

// 4-pass 8-bit radix top-k over complete blocks [0, nv), emitting selected cells in ascending order + tail cells.
__global__ void __launch_bounds__(256)
q4_qsa_topk_kernel(const float* __restrict__ score, int score_stride,
                   int32_t* __restrict__ sel_ids, int sel_cap, int32_t* __restrict__ sel_count,
                   int top_blocks, int idx_block, long long pos, const long long* __restrict__ at) {
    __shared__ int hist[256];
    __shared__ int s_a[256], s_b[256];
    __shared__ int s_digit, s_above;

    const int qi = blockIdx.x;
    const int tid = threadIdx.x;
    const long long p = (at ? at[0] : pos) + qi;
    const int n_kv = (int) (p + 1);
    const int nv = n_kv / idx_block;
    const int n_tail = n_kv - nv * idx_block;
    int32_t* out = sel_ids + (size_t) qi * sel_cap;

    if (nv <= top_blocks) {
        if (tid == 0) sel_count[qi] = n_kv;
        for (int j = tid; j < n_kv; j += 256) out[j] = j;
        return;
    }

    const float* sc = score + (size_t) qi * score_stride;
    const int per = (nv + 255) / 256;
    const int b0 = tid * per;
    const int b1 = (b0 + per < nv) ? (b0 + per) : nv;

    uint32_t prefix = 0u;
    int above = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
        hist[tid] = 0;
        __syncthreads();
        const uint32_t hi_mask = (shift == 24) ? 0u : (0xffffffffu << (shift + 8));
        for (int b = b0; b < b1; ++b) {
            const uint32_t k = order_key(sc[b]);
            if ((k & hi_mask) == (prefix & hi_mask)) atomicAdd(&hist[(k >> shift) & 255u], 1);
        }
        __syncthreads();
        if (tid == 0) {
            int cum = above, d = 255;
            for (; d > 0; --d) {
                if (cum + hist[d] >= top_blocks) break;
                cum += hist[d];
            }
            s_digit = d;
            s_above = cum;
        }
        __syncthreads();
        prefix |= (uint32_t) s_digit << shift;
        above = s_above;
        __syncthreads();
    }

    const uint32_t thr = prefix;
    const int eq_budget = top_blocks - above;
    int gt = 0, eq = 0;
    for (int b = b0; b < b1; ++b) {
        const uint32_t k = order_key(sc[b]);
        if (k > thr) ++gt;
        else if (k == thr) ++eq;
    }
    s_a[tid] = gt;
    s_b[tid] = eq;
    __syncthreads();
    if (tid == 0) {
        int ag = 0, ae = 0;
        for (int i = 0; i < 256; ++i) {
            const int g = s_a[i], e = s_b[i];
            s_a[i] = ag;
            s_b[i] = ae;
            ag += g;
            ae += e;
        }
    }
    __syncthreads();
    int my_eq = eq_budget - s_b[tid];
    if (my_eq < 0) my_eq = 0;
    if (my_eq > eq) my_eq = eq;
    const int sel_blocks = gt + my_eq;
    __syncthreads();
    s_a[tid] = sel_blocks;
    __syncthreads();
    if (tid == 0) {
        int a = 0;
        for (int i = 0; i < 256; ++i) {
            const int c = s_a[i];
            s_a[i] = a;
            a += c;
        }
    }
    __syncthreads();
    int wpos = s_a[tid] * idx_block;
    int eq_left = my_eq;
    for (int b = b0; b < b1; ++b) {
        const uint32_t k = order_key(sc[b]);
        if (k > thr) {
            for (int c = 0; c < idx_block; ++c) out[wpos++] = b * idx_block + c;
        } else if (k == thr && eq_left > 0) {
            --eq_left;
            for (int c = 0; c < idx_block; ++c) out[wpos++] = b * idx_block + c;
        }
    }
    if (tid < n_tail) {
        out[top_blocks * idx_block + tid] = nv * idx_block + tid;
    }
    if (tid == 0) sel_count[qi] = top_blocks * idx_block + n_tail;
}

// The same selection as q4_qsa_topk_kernel, with coalesced reads: the four histogram passes take the scores 256 apart
// (a count does not depend on the order it is made in), and one pass writes the selection in rounds of 256 consecutive
// blocks, ranked by a prefix count over the CTA (a warp's ballot, then the warps before it). Blocks above the threshold
// are taken, and of those equal to it the lowest-numbered, as the per-thread ranges of the other kernel take them.
__global__ void __launch_bounds__(256)
q4_qsa_topk_coal_kernel(const float* __restrict__ score, int score_stride,
                        int32_t* __restrict__ sel_ids, int sel_cap, int32_t* __restrict__ sel_count,
                        int top_blocks, int idx_block, long long pos, const long long* __restrict__ at,
                        uint32_t* __restrict__ sel_mask, int mask_words) {
    __shared__ int hist[256];
    __shared__ int s_digit, s_above;
    __shared__ int s_wg[8], s_we[8];

    const int qi = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31, warp = tid >> 5;
    const long long p = (at ? at[0] : pos) + qi;
    const int n_kv = (int) (p + 1);
    const int nv = n_kv / idx_block;
    const int n_tail = n_kv - nv * idx_block;
    int32_t* out = sel_ids ? (sel_ids + (size_t) qi * sel_cap) : nullptr;
    uint32_t* mask = (sel_mask && mask_words > 0) ? (sel_mask + (size_t) qi * (size_t) mask_words) : nullptr;

    if (nv <= top_blocks) {
        if (sel_count && tid == 0) sel_count[qi] = n_kv;
        if (out) {
            for (int j = tid; j < n_kv; j += 256) out[j] = j;
        }
        if (mask) {
            const int total_bits = nv + (n_tail > 0 ? 1 : 0);
            for (int w = tid; w < mask_words; w += 256) {
                const int b0 = w << 5;
                uint32_t v = 0u;
                if (b0 + 32 <= total_bits) {
                    v = 0xffffffffu;
                } else if (b0 < total_bits) {
                    v = (1u << (total_bits - b0)) - 1u;
                }
                mask[w] = v;
            }
        }
        return;
    }

    const float* sc = score + (size_t) qi * score_stride;
    constexpr int kRegMaxRounds = 8;
    uint32_t rk[kRegMaxRounds];
    const bool reg_cached = (nv <= 256 * kRegMaxRounds);
    if (reg_cached) {
#pragma unroll
        for (int r = 0; r < kRegMaxRounds; ++r) {
            const int b = r * 256 + tid;
            if (b < nv) rk[r] = order_key(sc[b]);
        }
    }
    uint32_t prefix = 0u;
    int above = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
        hist[tid] = 0;
        __syncthreads();
        const uint32_t hi_mask = (shift == 24) ? 0u : (0xffffffffu << (shift + 8));
        for (int base = 0, r = 0; base < nv; base += 256, ++r) {
            const int b = base + tid;
            const bool valid = (b < nv);
            const uint32_t k = valid ? (reg_cached ? rk[r] : order_key(sc[b])) : 0u;
            const bool match = valid && ((k & hi_mask) == (prefix & hi_mask));
            const uint32_t bin = (k >> shift) & 255u;
            const unsigned mh = __ballot_sync(0xffffffffu, match);
            if (mh) {
                const int leader = __ffs(mh) - 1;
                const uint32_t b0 = __shfl_sync(0xffffffffu, bin, leader);
                const unsigned same = __ballot_sync(0xffffffffu, match && bin == b0);
                if (lane == leader) atomicAdd(&hist[b0], __popc(same));
                if (match && bin != b0) atomicAdd(&hist[bin], 1);
            }
        }
        __syncthreads();
        const int h = hist[255 - tid];
        int val = h;
#pragma unroll
        for (int o = 1; o < WARP; o <<= 1) {
            const int up = q4_shfl_up_i(val, o);
            if (lane >= o) val += up;
        }
        if (lane == 31) s_wg[warp] = val;
        __syncthreads();
        int w_pref = 0;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (w < warp) w_pref += s_wg[w];
        }
        const int incl_tot = above + w_pref + val;
        const int excl_tot = incl_tot - h;
        if (above >= top_blocks) {
            if (tid == 0) {
                s_digit = 255;
                s_above = above;
            }
        } else if ((excl_tot < top_blocks && incl_tot >= top_blocks) || (tid == 255 && incl_tot < top_blocks)) {
            s_digit = 255 - tid;
            s_above = excl_tot;
        }
        __syncthreads();
        prefix |= (uint32_t) s_digit << shift;
        above = s_above;
        __syncthreads();
    }

    const uint32_t thr = prefix;
    const int eq_budget = top_blocks - above;
    const unsigned lt = (1u << lane) - 1u;
    const int tail_w = nv >> 5;
    const uint32_t tail_bit = (n_tail > 0) ? (1u << (nv & 31)) : 0u;
    int eq_seen = 0, written = 0;
    for (int base = 0, r = 0; base < nv; base += 256, ++r) {
        const int b = base + tid;
        const uint32_t k = b < nv ? (reg_cached ? rk[r] : order_key(sc[b])) : 0u;
        const bool g = b < nv && k > thr;
        const bool e = b < nv && k == thr;
        const unsigned me = __ballot_sync(0xffffffffu, e);
        if (lane == 0) s_we[warp] = __popc(me);
        __syncthreads();
        int e_before = eq_seen, e_round = 0;
        for (int w = 0; w < 8; ++w) {
            e_before += w < warp ? s_we[w] : 0;
            e_round += s_we[w];
        }
        const bool sel = g || (e && e_before + __popc(me & lt) < eq_budget);
        const unsigned ms = __ballot_sync(0xffffffffu, sel);
        if (mask && lane == 0) {
            const int w = (base >> 5) + warp;
            if (w < mask_words) {
                uint32_t mw = ms;
                if (tail_bit != 0u && w == tail_w) mw |= tail_bit;
                mask[w] = mw;
            }
        }
        if (out) {
            if (lane == 0) s_wg[warp] = __popc(ms);
            __syncthreads();
            int s_before = written, s_round = 0;
            for (int w = 0; w < 8; ++w) {
                s_before += w < warp ? s_wg[w] : 0;
                s_round += s_wg[w];
            }
            if (sel) {
                int wpos = (s_before + __popc(ms & lt)) * idx_block;
                for (int c = 0; c < idx_block; ++c) out[wpos++] = b * idx_block + c;
            }
            written += s_round;
        }
        eq_seen += e_round;
        __syncthreads();   // s_we / s_wg are rewritten next round
    }
    if (mask) {
        const int zero_start = ((nv + 255) >> 8) * 8;
        for (int w = zero_start + tid; w < mask_words; w += 256) mask[w] = 0u;
        if (n_tail > 0 && (nv & 255) == 0 && tid == 0 && tail_w < mask_words) {
            mask[tail_w] = 1u;
        }
    }
    if (out && tid < n_tail) {
        out[top_blocks * idx_block + tid] = nv * idx_block + tid;
    }
    if (sel_count && tid == 0) sel_count[qi] = top_blocks * idx_block + n_tail;
}

// Sparse GQA KV loaders (FP16 or Q8_0).
template <bool IS_Q8>
__device__ __forceinline__ void load_k8(const uint16_t* keys, Kvq8 kq8, size_t row, int kvh, int n_kv,
                                        int dim, int d0, float* out8) {
    if constexpr (IS_Q8) {
        const size_t cs = kq8.rs ? kq8.rs : (size_t) n_kv * dim;
        const size_t ss = cs >> 5;
        const int8_t* cp = kq8.codes + row * cs + (size_t) kvh * dim + d0;
        const float sc = __half2float(__ushort_as_half(kq8.scales[row * ss + (size_t) kvh * (dim >> 5) + (d0 >> 5)]));
        const uint2 raw = *reinterpret_cast<const uint2*>(cp);
        const int8_t* b = reinterpret_cast<const int8_t*>(&raw);
#pragma unroll
        for (int j = 0; j < 8; ++j) out8[j] = float(b[j]) * sc;
    } else {
        const uint16_t* kp = keys + row * (size_t) (n_kv * dim) + (size_t) kvh * dim + d0;
        const uint4 raw = *reinterpret_cast<const uint4*>(kp);
        const __half2* h2 = reinterpret_cast<const __half2*>(&raw);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 f = __half22float2(h2[j]);
            out8[2 * j] = f.x;
            out8[2 * j + 1] = f.y;
        }
    }
}

template <bool IS_Q8>
__device__ __forceinline__ float load_v1(const uint16_t* vals, Kvq8 vq8, size_t row, int kvh, int n_kv,
                                         int dim, int d) {
    if constexpr (IS_Q8) {
        const size_t cs = vq8.rs ? vq8.rs : (size_t) n_kv * dim;
        const size_t ss = cs >> 5;
        const int8_t code = vq8.codes[row * cs + (size_t) kvh * dim + d];
        const float sc = __half2float(__ushort_as_half(vq8.scales[row * ss + (size_t) kvh * (dim >> 5) + (d >> 5)]));
        return float(code) * sc;
    } else {
        return __half2float(__ushort_as_half(vals[row * (size_t) (n_kv * dim) + (size_t) kvh * dim + d]));
    }
}

// Split-K chunked sparse GQA decode kernel: grid = (n_chunks, n_kv, rows), block = 256.
template <bool IS_Q8, int G_MAX>
__global__ void __launch_bounds__(256)
q4_qsa_attend_split_kernel(const float* __restrict__ q, const uint16_t* __restrict__ keys,
                           const uint16_t* __restrict__ vals, Kvq8 kq8, Kvq8 vq8,
                           const int32_t* __restrict__ sel_ids, int sel_cap, const int32_t* __restrict__ sel_count,
                           float* __restrict__ part_acc, float* __restrict__ part_m, float* __restrict__ part_l,
                           int n_chunks, int chunk_len, int dim, int n_head, int n_kv, float scale, int ring) {
    __shared__ __align__(16) float sq[G_MAX][256];
    __shared__ float sp[G_MAX][kQsaChunk];
    __shared__ __align__(16) float spt[kQsaChunk][G_MAX];
    __shared__ int scell[kQsaChunk];

    const int chunk = blockIdx.x;
    const int kvh = blockIdx.y;
    const int qi = blockIdx.z;
    const int G = n_head / n_kv;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int n_ids = sel_count[qi];
    const int c0 = chunk * chunk_len;
    const int n_here = min(chunk_len, n_ids - c0);

    const size_t ml_base = ((size_t) qi * n_head + (size_t) kvh * G) * n_chunks + chunk;
    if (n_here <= 0) {
        if (tid < G) {
            part_m[ml_base + (size_t) tid * n_chunks] = -FLT_MAX;
            part_l[ml_base + (size_t) tid * n_chunks] = 0.0f;
        }
        return;
    }

    const float* q_base = q + ((size_t) qi * n_head + (size_t) kvh * G) * dim;
    for (int i = tid; i < G * dim; i += 256) {
        sq[i / dim][i % dim] = q_base[i];
    }
    if (tid < chunk_len) {
        int cell = (tid < n_here) ? sel_ids[(size_t) qi * sel_cap + c0 + tid] : -1;
        if (cell >= 0 && ring > 0) cell %= ring;
        scell[tid] = cell;
    }
    __syncthreads();

#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__)
    __builtin_amdgcn_s_setprio(3);
#endif

    // Phase 1: scores (8 warps across cells; 32 lanes read 8 consecutive dims = 256 dims coalesced).
    if constexpr (!IS_Q8) {
        if (dim == 256) {
            const int d0 = lane * 8;
            const uint16_t* k_head = keys + (size_t) kvh * 256u;
            const size_t kv_str = (size_t) n_kv * 256u;
            int c = warp;
            for (; c + 24 < n_here; c += 32) {
                const int i0 = scell[c], i1 = scell[c + 8], i2 = scell[c + 16], i3 = scell[c + 24];
                uint4 r0{}, r1{}, r2{}, r3{};
                if (i0 >= 0) r0 = *reinterpret_cast<const uint4*>(k_head + (size_t) i0 * kv_str + d0);
                if (i1 >= 0) r1 = *reinterpret_cast<const uint4*>(k_head + (size_t) i1 * kv_str + d0);
                if (i2 >= 0) r2 = *reinterpret_cast<const uint4*>(k_head + (size_t) i2 * kv_str + d0);
                if (i3 >= 0) r3 = *reinterpret_cast<const uint4*>(k_head + (size_t) i3 * kv_str + d0);
                const uint4 rs[4] = {r0, r1, r2, r3};
                const int ids[4] = {i0, i1, i2, i3};
#pragma unroll
                for (int b = 0; b < 4; ++b) {
                    if (ids[b] >= 0) {
                        float k8[8];
                        const __half2* h2 = reinterpret_cast<const __half2*>(&rs[b]);
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const float2 f = __half22float2(h2[j]);
                            k8[2 * j] = f.x;
                            k8[2 * j + 1] = f.y;
                        }
                        for (int h = 0; h < G; ++h) {
                            const float4 qa = *reinterpret_cast<const float4*>(&sq[h][d0]);
                            const float4 qb = *reinterpret_cast<const float4*>(&sq[h][d0 + 4]);
                            const float d = k8[0] * qa.x + k8[1] * qa.y + k8[2] * qa.z + k8[3] * qa.w +
                                            k8[4] * qb.x + k8[5] * qb.y + k8[6] * qb.z + k8[7] * qb.w;
                            const float s = warp_sum(d);
                            if (lane == 0) sp[h][c + b * 8] = s * scale;
                        }
                    } else if (lane == 0) {
                        for (int h = 0; h < G; ++h) sp[h][c + b * 8] = -FLT_MAX;
                    }
                }
            }
            for (; c < n_here; c += 8) {
                const int ci = scell[c];
                if (ci >= 0) {
                    const uint4 raw = *reinterpret_cast<const uint4*>(k_head + (size_t) ci * kv_str + d0);
                    float k8[8];
                    const __half2* h2 = reinterpret_cast<const __half2*>(&raw);
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float2 f = __half22float2(h2[j]);
                        k8[2 * j] = f.x;
                        k8[2 * j + 1] = f.y;
                    }
                    for (int h = 0; h < G; ++h) {
                        const float4 qa = *reinterpret_cast<const float4*>(&sq[h][d0]);
                        const float4 qb = *reinterpret_cast<const float4*>(&sq[h][d0 + 4]);
                        const float d = k8[0] * qa.x + k8[1] * qa.y + k8[2] * qa.z + k8[3] * qa.w +
                                        k8[4] * qb.x + k8[5] * qb.y + k8[6] * qb.z + k8[7] * qb.w;
                        const float s = warp_sum(d);
                        if (lane == 0) sp[h][c] = s * scale;
                    }
                } else if (lane == 0) {
                    for (int h = 0; h < G; ++h) sp[h][c] = -FLT_MAX;
                }
            }
        } else {
            for (int c = warp; c < n_here; c += 8) {
                const size_t row = (size_t) scell[c];
                float dot[G_MAX];
#pragma unroll
                for (int h = 0; h < G_MAX; ++h) dot[h] = 0.0f;
                for (int d0 = lane * 8; d0 < dim; d0 += 256) {
                    float k8[8];
                    load_k8<false>(keys, kq8, row, kvh, n_kv, dim, d0, k8);
                    for (int h = 0; h < G; ++h) {
                        const float4 qa = *reinterpret_cast<const float4*>(&sq[h][d0]);
                        const float4 qb = *reinterpret_cast<const float4*>(&sq[h][d0 + 4]);
                        dot[h] += k8[0] * qa.x + k8[1] * qa.y + k8[2] * qa.z + k8[3] * qa.w +
                                  k8[4] * qb.x + k8[5] * qb.y + k8[6] * qb.z + k8[7] * qb.w;
                    }
                }
                for (int h = 0; h < G; ++h) {
                    const float s = warp_sum(dot[h]);
                    if (lane == 0) sp[h][c] = s * scale;
                }
            }
        }
    } else {
        for (int c = warp; c < n_here; c += 8) {
            const size_t row = (size_t) scell[c];
            float dot[G_MAX];
#pragma unroll
            for (int h = 0; h < G_MAX; ++h) dot[h] = 0.0f;
            for (int d0 = lane * 8; d0 < dim; d0 += 256) {
                float k8[8];
                load_k8<true>(keys, kq8, row, kvh, n_kv, dim, d0, k8);
                for (int h = 0; h < G; ++h) {
                    const float4 qa = *reinterpret_cast<const float4*>(&sq[h][d0]);
                    const float4 qb = *reinterpret_cast<const float4*>(&sq[h][d0 + 4]);
                    dot[h] += k8[0] * qa.x + k8[1] * qa.y + k8[2] * qa.z + k8[3] * qa.w +
                              k8[4] * qb.x + k8[5] * qb.y + k8[6] * qb.z + k8[7] * qb.w;
                }
            }
            for (int h = 0; h < G; ++h) {
                const float s = warp_sum(dot[h]);
                if (lane == 0) sp[h][c] = s * scale;
            }
        }
    }
    __syncthreads();

    // Phase 2: chunk softmax (1 warp per query head), writing transposed spt[c][h] for float4 broadcast in Phase 3.
    for (int h = warp; h < G; h += 8) {
        const float s0 = (lane < n_here) ? sp[h][lane] : -FLT_MAX;
        const float s1 = (lane + 32 < n_here) ? sp[h][lane + 32] : -FLT_MAX;
        const float m = warp_max(fmaxf(s0, s1));
        const float w0 = (lane < n_here && s0 > -FLT_MAX) ? expf(s0 - m) : 0.0f;
        const float w1 = (lane + 32 < n_here && s1 > -FLT_MAX) ? expf(s1 - m) : 0.0f;
        const float l = warp_sum(w0 + w1);
        if (lane < n_here) spt[lane][h] = w0;
        if (lane + 32 < n_here) spt[lane + 32][h] = w1;
        if (lane == 0) {
            part_m[ml_base + (size_t) h * n_chunks] = m;
            part_l[ml_base + (size_t) h * n_chunks] = l;
        }
    }
    __syncthreads();

    // Phase 3: weighted V sum.
    // Fast path for FP16 dim==256 G==8: 8 warps across cells with 128-bit uint4 coalesced V loads (4-cell prefetch),
    // reducing across the 8 warps through dead sq[8][256] (zero extra LDS).
    if constexpr (!IS_Q8 && G_MAX == 8) {
        if (dim == 256 && G == 8) {
            float vacc[8][8];
#pragma unroll
            for (int h = 0; h < 8; ++h) {
#pragma unroll
                for (int j = 0; j < 8; ++j) vacc[h][j] = 0.0f;
            }
            const int d0 = lane * 8;
            const uint16_t* v_head = vals + (size_t) kvh * 256u;
            const size_t kv_str = (size_t) n_kv * 256u;
            int c = warp;
            for (; c + 24 < n_here; c += 32) {
                const int i0 = scell[c], i1 = scell[c + 8], i2 = scell[c + 16], i3 = scell[c + 24];
                uint4 r0{}, r1{}, r2{}, r3{};
                if (i0 >= 0) r0 = *reinterpret_cast<const uint4*>(v_head + (size_t) i0 * kv_str + d0);
                if (i1 >= 0) r1 = *reinterpret_cast<const uint4*>(v_head + (size_t) i1 * kv_str + d0);
                if (i2 >= 0) r2 = *reinterpret_cast<const uint4*>(v_head + (size_t) i2 * kv_str + d0);
                if (i3 >= 0) r3 = *reinterpret_cast<const uint4*>(v_head + (size_t) i3 * kv_str + d0);
                const uint4 rs[4] = {r0, r1, r2, r3};
                const int ids[4] = {i0, i1, i2, i3};
#pragma unroll
                for (int b = 0; b < 4; ++b) {
                    if (ids[b] >= 0) {
                        float v8[8];
                        const __half2* h2 = reinterpret_cast<const __half2*>(&rs[b]);
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const float2 f = __half22float2(h2[j]);
                            v8[2 * j] = f.x;
                            v8[2 * j + 1] = f.y;
                        }
                        const float4 w0 = *reinterpret_cast<const float4*>(&spt[c + b * 8][0]);
                        const float4 w1 = *reinterpret_cast<const float4*>(&spt[c + b * 8][4]);
#pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            const float vj = v8[j];
                            vacc[0][j] = fmaf(w0.x, vj, vacc[0][j]);
                            vacc[1][j] = fmaf(w0.y, vj, vacc[1][j]);
                            vacc[2][j] = fmaf(w0.z, vj, vacc[2][j]);
                            vacc[3][j] = fmaf(w0.w, vj, vacc[3][j]);
                            vacc[4][j] = fmaf(w1.x, vj, vacc[4][j]);
                            vacc[5][j] = fmaf(w1.y, vj, vacc[5][j]);
                            vacc[6][j] = fmaf(w1.z, vj, vacc[6][j]);
                            vacc[7][j] = fmaf(w1.w, vj, vacc[7][j]);
                        }
                    }
                }
            }
            for (; c < n_here; c += 8) {
                const int ci = scell[c];
                if (ci >= 0) {
                    const uint4 raw = *reinterpret_cast<const uint4*>(v_head + (size_t) ci * kv_str + d0);
                    float v8[8];
                    const __half2* h2 = reinterpret_cast<const __half2*>(&raw);
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float2 f = __half22float2(h2[j]);
                        v8[2 * j] = f.x;
                        v8[2 * j + 1] = f.y;
                    }
                    const float4 w0 = *reinterpret_cast<const float4*>(&spt[c][0]);
                    const float4 w1 = *reinterpret_cast<const float4*>(&spt[c][4]);
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const float vj = v8[j];
                        vacc[0][j] = fmaf(w0.x, vj, vacc[0][j]);
                        vacc[1][j] = fmaf(w0.y, vj, vacc[1][j]);
                        vacc[2][j] = fmaf(w0.z, vj, vacc[2][j]);
                        vacc[3][j] = fmaf(w0.w, vj, vacc[3][j]);
                        vacc[4][j] = fmaf(w1.x, vj, vacc[4][j]);
                        vacc[5][j] = fmaf(w1.y, vj, vacc[5][j]);
                        vacc[6][j] = fmaf(w1.z, vj, vacc[6][j]);
                        vacc[7][j] = fmaf(w1.w, vj, vacc[7][j]);
                    }
                }
            }
#pragma unroll
            for (int h = 0; h < 8; ++h) {
                if (h > 0) __syncthreads();
                *reinterpret_cast<float4*>(&sq[warp][d0]) =
                    make_float4(vacc[h][0], vacc[h][1], vacc[h][2], vacc[h][3]);
                *reinterpret_cast<float4*>(&sq[warp][d0 + 4]) =
                    make_float4(vacc[h][4], vacc[h][5], vacc[h][6], vacc[h][7]);
                __syncthreads();
                const float sum = ((sq[0][tid] + sq[1][tid]) + (sq[2][tid] + sq[3][tid])) +
                                  ((sq[4][tid] + sq[5][tid]) + (sq[6][tid] + sq[7][tid]));
                const size_t slot = ((size_t) qi * (size_t) n_head + (size_t) kvh * 8u + (size_t) h) *
                                    (size_t) n_chunks + (size_t) chunk;
                part_acc[slot * 256u + (size_t) tid] = sum;
            }
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__)
            __builtin_amdgcn_s_setprio(0);
#endif
            return;
        }
    }

    if (tid < dim) {
        float acc[G_MAX];
#pragma unroll
        for (int h = 0; h < G_MAX; ++h) acc[h] = 0.0f;
        for (int c = 0; c < n_here; ++c) {
            const float v = load_v1<IS_Q8>(vals, vq8, (size_t) scell[c], kvh, n_kv, dim, tid);
            if ((G & 3) == 0) {
                const float4* p4 = reinterpret_cast<const float4*>(&spt[c][0]);
#pragma unroll
                for (int g4 = 0; g4 < G_MAX / 4; ++g4) {
                    if (g4 * 4 < G) {
                        const float4 w = p4[g4];
                        acc[g4 * 4 + 0] = fmaf(w.x, v, acc[g4 * 4 + 0]);
                        acc[g4 * 4 + 1] = fmaf(w.y, v, acc[g4 * 4 + 1]);
                        acc[g4 * 4 + 2] = fmaf(w.z, v, acc[g4 * 4 + 2]);
                        acc[g4 * 4 + 3] = fmaf(w.w, v, acc[g4 * 4 + 3]);
                    }
                }
            } else {
                for (int h = 0; h < G; ++h) acc[h] = fmaf(spt[c][h], v, acc[h]);
            }
        }
        for (int h = 0; h < G; ++h) {
            const size_t slot = ((size_t) qi * n_head + (size_t) kvh * G + h) * n_chunks + chunk;
            part_acc[slot * dim + tid] = acc[h];
        }
    }
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__)
    __builtin_amdgcn_s_setprio(0);
#endif
}

// Merge partial chunks with optional fused sigmoid gate (qg) and Q8_1 quantization (q8_out):
// grid = (n_head, rows), block = 256.
template <bool GATED>
__global__ void __launch_bounds__(256)
q4_qsa_merge_kernel(const float* __restrict__ part_acc, const float* __restrict__ part_m,
                    const float* __restrict__ part_l, float* __restrict__ out,
                    const float* __restrict__ qg, QB* __restrict__ q8_out,
                    int n_chunks, int dim, int n_head) {
    const int h = blockIdx.x;
    const int qi = blockIdx.y;
    const int d = threadIdx.x;
    if (d >= dim) return;
    const size_t base = ((size_t) qi * n_head + h) * n_chunks;

    float m_max = -FLT_MAX;
    for (int k = 0; k < n_chunks; ++k) {
        const float mk = part_m[base + k];
        if (mk > m_max) m_max = mk;
    }
    float l_sum = 0.0f;
    float acc = 0.0f;
    for (int k = 0; k < n_chunks; ++k) {
        const float lk = part_l[base + k];
        if (lk > 0.0f) {
            const float alpha = expf(part_m[base + k] - m_max);
            l_sum = fmaf(lk, alpha, l_sum);
            acc = fmaf(part_acc[(base + k) * dim + d], alpha, acc);
        }
    }
    float val = (l_sum > 0.0f) ? (acc / l_sum) : 0.0f;
    if constexpr (GATED) {
        if (qg) {
            const size_t base_qg = ((size_t) qi * (size_t) n_head + (size_t) h) * (size_t) (2 * dim) + (size_t) dim;
            val *= q4_sigmoid(qg[base_qg + (size_t) d]);
        }
        if (out) out[((size_t) qi * n_head + h) * dim + d] = val;
        if (q8_out) {
            QB* q_row = q8_out + (size_t) qi * ((size_t) n_head * (size_t) dim >> 5);
            q8_put(q_row, h * dim + d, val);
        }
    } else {
        out[((size_t) qi * n_head + h) * dim + d] = val;
    }
}

#if defined(STRATA_USE_HIP) || defined(__HIPCC__)
// Wave32 HIP online-softmax tiled QSA/dense FP16 attention (dim == 256, G == 8):
// - Stages Q in LDS (sq[G_GROUP][256]) + uses kTile = 256 keys/tile with kBatch = 4 coalesced 16-byte uint4
//   loads in flight per wave, keeping VGPRs low (~64 for G_GROUP=2, ~88 for G_GROUP=4) for high WGP occupancy.
// - Splits across only 4..8 splits (vs 33..40 64-key chunks), cutting part_acc write+read traffic 5x-8.3x
//   and q4_qsa_merge cost 4x-10x. Separate sred_max / sred_sum buffers eliminate LDS WAR races with zero extra barriers.
static bool q4_hip_qsa_tiled_enabled() {
    static const bool on = []() {
        const char* v = std::getenv("STRATA_POLY_HIP_QSA_TILED");
        return !(v && v[0] == '0');
    }();
    return on;
}

static bool q4_hip_is_gfx11() {
    static std::atomic<int> st[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return false;
    }
    const int c = st[dev].load(std::memory_order_relaxed);
    if (c != 0) return c > 0;
    hipDeviceProp_t prop{};
    bool ok = false;
    if (hipGetDeviceProperties(&prop, dev) == hipSuccess) {
        ok = (std::strncmp(prop.gcnArchName, "gfx11", 5) == 0);
    } else {
        (void) cudaGetLastError();
    }
    st[dev].store(ok ? 1 : -1, std::memory_order_relaxed);
    return ok;
}

static int q4_hip_qsa_mq_wmma_mode() {
#if defined(STRATA_WMMA_GFX11)
    static const int env_mode = []() {
        const char* v = std::getenv("STRATA_POLY_HIP_QSA_MQ");
        if (!v || !*v) return 1;  // 1 = multi-segment (SEG) default; 2 = single+multi; 0 = off
        return std::atoi(v);
    }();
    return (env_mode > 0 && q4_hip_is_wave32() && q4_hip_is_gfx11()) ? env_mode : 0;
#else
    return 0;
#endif
}

struct QsaMqGroups {
    static constexpr int kMax = 32;
    uint8_t first[kMax] = {};
    uint8_t count[kMax] = {};
    uint8_t slot[kMax] = {};
    int n_groups = 0;
};

#if defined(STRATA_WMMA_GFX11) && (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || \
    defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__))
#define Q4_QSA_WMMA_GFX11 1
#else
#define Q4_QSA_WMMA_GFX11 0
#endif

#if Q4_QSA_WMMA_GFX11
typedef _Float16 q4_qsa_h16 __attribute__((ext_vector_type(16)));
typedef float q4_qsa_f8 __attribute__((ext_vector_type(8)));

__device__ __forceinline__ q4_qsa_h16 q4_qsa_ld_h16(const _Float16* p) {
    q4_qsa_h16 v;
    __builtin_memcpy(&v, p, 32);
    return v;
}

__device__ __forceinline__ q4_qsa_f8 q4_qsa_wmma_f16(q4_qsa_h16 a, q4_qsa_h16 b, q4_qsa_f8 c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
}
#endif

// Multi-Query Shared-KV RDNA3.5 WMMA Flash-Decoding QSA/Dense FP16 attention (dim == 256, G == 8, BK == 16):
// Processes ALL 8 Q-heads x M_MAX queries (16 or 32 Q rows) of the same slot in ONE KV read pass,
// cutting KV DRAM traffic 4x..8x vs per-query tiled G_GROUP=4!
// Uses exact key-range merge-path partitioning across splits + double-buffered 16-token streaming merge
// (works for ANY idx_block, e.g. Qwen4's idx_block=4 top_blocks=512 at any depth up to 1M!),
// BK=16 keeps LDS < 20 KiB (M_MAX=2 -> 3 WGs/CU) and < 29 KiB (M_MAX=4 -> 2 WGs/CU), and 0-conflict swizzled Vt.
template <int M_MAX, bool SPARSE, bool SEG>
__global__ void __launch_bounds__(M_MAX * 64)
q4_hip_qsa_attend_mq_wmma_kernel(
    const float* __restrict__ q,
    const uint16_t* __restrict__ keys, const uint16_t* __restrict__ vals,
    const QsaSegSlot* __restrict__ d_slots, QsaMqGroups groups, const long long* __restrict__ at,
    long long pos_base,
    const int32_t* __restrict__ sel_ids, int sel_cap, const int32_t* __restrict__ sel_count,
    float* __restrict__ part_acc, float* __restrict__ part_m, float* __restrict__ part_l,
    int n_splits, int n_head, int n_kv, float scale) {
#if Q4_QSA_WMMA_GFX11
    constexpr int kQRows = M_MAX * 8;      // 16 (M_MAX=2) or 32 (M_MAX=4)
    constexpr int kThreads = M_MAX * 64;   // 128 (4 waves) or 256 (8 waves)
    constexpr int kU = 512 / kThreads;     // 4 (M_MAX=2) or 2 (M_MAX=4) uint4 loads/thread for 16x256 f16
    constexpr int AS_H = 264;              // 16B-aligned padded stride for Qs/Ks
    constexpr int VS_H = 18;               // 9-bank odd stride for zero-conflict swizzled uint32 Vt (9 KiB)
    constexpr int PS_H = 24;               // 16B-aligned padded stride for Ps

    __shared__ alignas(16) _Float16 Qs[kQRows * AS_H];
    __shared__ alignas(16) union {
        _Float16 Ks[16 * AS_H];
        float Sc_part[4 * kQRows * 16];
        _Float16 Vt[256 * VS_H];
    } KV;
    __shared__ alignas(16) _Float16 Ps[kQRows * PS_H];
    __shared__ float m_s[kQRows];
    __shared__ float l_s[kQRows];
    __shared__ float corr_s[kQRows];
    __shared__ int s_cur[M_MAX];
    __shared__ int s_end[M_MAX];
    __shared__ int s_next[M_MAX][16];
    __shared__ int s_cell[2][16];
    __shared__ uint8_t s_kmask[2][16];
    __shared__ int s_has_tile[2];

    const int split = (int) blockIdx.x;
    const int kvh = (int) blockIdx.y;
    const int grp = (int) blockIdx.z;
    const int q_base = (int) groups.first[grp];
    const int mc = (int) groups.count[grp];
    const int tid = (int) threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int hi = lane >> 4;
    const int h0 = kvh * 8;
    const int t_base = wave * kU;
    const int d8 = lane;

    const uint16_t* k_head = nullptr;
    const uint16_t* v_head = nullptr;
    if constexpr (SEG) {
        const QsaSegSlot sl = d_slots[groups.slot[grp]];
        k_head = static_cast<const uint16_t*>(sl.k_primary) + (size_t) kvh * 256u;
        v_head = static_cast<const uint16_t*>(sl.v_primary) + (size_t) kvh * 256u;
    } else {
        k_head = keys + (size_t) kvh * 256u;
        v_head = vals + (size_t) kvh * 256u;
    }
    const size_t kv_str = (size_t) n_kv * 256u;

    // 1. Load Qs[kQRows x 256] pre-scaled by `scale` as FP16.
    for (int i = tid; i < kQRows * 64; i += kThreads) {
        const int r = i >> 6;
        const int d4 = i & 63;
        const int m = r >> 3;
        const int g = r & 7;
        float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
        if (m < mc) {
            const int qi = q_base + m;
            v = *reinterpret_cast<const float4*>(
                q + ((size_t) qi * (size_t) n_head + (size_t) (h0 + g)) * 256u + (size_t) d4 * 4u);
        }
        _Float16 h4[4] = {(_Float16) (v.x * scale), (_Float16) (v.y * scale),
                          (_Float16) (v.z * scale), (_Float16) (v.w * scale)};
        *reinterpret_cast<uint2*>(&Qs[r * AS_H + d4 * 4]) = *reinterpret_cast<const uint2*>(h4);
    }
    if (tid < kQRows) {
        m_s[tid] = -INFINITY;
        l_s[tid] = 0.0f;
    }

    // 2. Partition key space across splits (exact disjoint key intervals (lo_key, hi_key] for SPARSE!).
    int max_dense_n = 0;
    int dense_n[M_MAX];
    int total_dense_tiles = 0;
    if constexpr (SPARSE) {
        if (tid < mc) {
            const int m = tid;
            const int L0 = sel_count[q_base];
            const int i0 = (split * L0) / n_splits;
            const int i1 = ((split + 1) * L0) / n_splits;
            const int32_t* ids0 = sel_ids + (size_t) q_base * (size_t) sel_cap;
            const int lo_key = (i0 == 0) ? -1 : ids0[i0 - 1];
            const int hi_key = (split == n_splits - 1) ? 0x7fffffff : ((i1 == 0) ? -1 : ids0[i1 - 1]);
            if (m == 0) {
                s_cur[0] = i0;
                s_end[0] = (split == n_splits - 1) ? L0 : i1;
            } else {
                const int Lm = sel_count[q_base + m];
                const int32_t* idsm = sel_ids + (size_t) (q_base + m) * (size_t) sel_cap;
                // First index with idsm[idx] > lo_key
                int lo = 0, hi_b = Lm;
                while (lo < hi_b) {
                    const int mid = (lo + hi_b) >> 1;
                    if (idsm[mid] <= lo_key) lo = mid + 1;
                    else hi_b = mid;
                }
                const int beg = lo;
                // First index in [beg, Lm] with idsm[idx] > hi_key
                int end = Lm;
                if (hi_key != 0x7fffffff) {
                    lo = beg; hi_b = Lm;
                    while (lo < hi_b) {
                        const int mid = (lo + hi_b) >> 1;
                        if (idsm[mid] <= hi_key) lo = mid + 1;
                        else hi_b = mid;
                    }
                    end = lo;
                }
                s_cur[m] = beg;
                s_end[m] = end;
            }
        }
        __syncthreads();
    } else {
        for (int m = 0; m < M_MAX; ++m) {
            if (m < mc) {
                const int qi = q_base + m;
                const int nk = SEG ? (int) (at[2 * qi] + 1) : (int) ((at ? at[0] : pos_base) + qi + 1);
                dense_n[m] = nk;
                if (nk > max_dense_n) max_dense_n = nk;
            } else {
                dense_n[m] = 0;
            }
        }
        total_dense_tiles = (max_dense_n + 15) >> 4;
        __syncthreads();
    }

    auto prefetch_sel_window = [&]() {
        if constexpr (SPARSE) {
            if (tid < M_MAX * 16) {
                const int m = tid >> 4;
                const int k = tid & 15;
                int v = 0x7fffffff;
                if (m < mc) {
                    const int idx = s_cur[m] + k;
                    if (idx < s_end[m]) {
                        v = sel_ids[(size_t) (q_base + m) * (size_t) sel_cap + (size_t) idx];
                    }
                }
                s_next[m][k] = v;
            }
        }
    };

    auto produce_tile_meta = [&](int buf, int dense_tile_idx) {
        if constexpr (SPARSE) {
            if (wave == 0) {
                bool eq = true;
                int v0 = 0x7fffffff;
                if (lane < 16) {
                    v0 = s_next[0][lane];
#pragma unroll
                    for (int m = 1; m < M_MAX; ++m) {
                        if (m < mc) eq = eq && (s_next[m][lane] == v0);
                    }
                }
                const uint32_t m_eq = (uint32_t) __ballot_sync(0xffffffffu, eq);
                if (m_eq == 0xffffffffu) {
                    // Fast path: all mc queries share identical next-16 token IDs -> 1-cycle parallel emit!
                    const bool valid = (lane < 16) && (v0 != 0x7fffffff);
                    const int cnt = __popc((uint32_t) __ballot_sync(0xffffffffu, valid));
                    if (lane < 16) {
                        s_cell[buf][lane] = valid ? v0 : -1;
                        s_kmask[buf][lane] = valid ? (uint8_t) ((1u << mc) - 1u) : 0u;
                    }
                    if (lane < mc) s_cur[lane] += cnt;
                    if (lane == 0) s_has_tile[buf] = cnt;
                } else if (lane == 0) {
                    int p[M_MAX];
                    int val[M_MAX];
#pragma unroll
                    for (int m = 0; m < M_MAX; ++m) {
                        p[m] = 0;
                        val[m] = s_next[m][0];
                    }
                    int produced = 0;
#pragma unroll 4
                    for (int k = 0; k < 16; ++k) {
                        int min_v = val[0];
#pragma unroll
                        for (int m = 1; m < M_MAX; ++m) {
                            if (val[m] < min_v) min_v = val[m];
                        }
                        if (min_v == 0x7fffffff) {
                            s_cell[buf][k] = -1;
                            s_kmask[buf][k] = 0;
                        } else {
                            uint8_t mask = 0;
#pragma unroll
                            for (int m = 0; m < M_MAX; ++m) {
                                if (val[m] == min_v) {
                                    mask |= (uint8_t) (1u << m);
                                    const int np = ++p[m];
                                    val[m] = (np < 16) ? s_next[m][np] : 0x7fffffff;
                                }
                            }
                            s_cell[buf][k] = min_v;
                            s_kmask[buf][k] = mask;
                            ++produced;
                        }
                    }
#pragma unroll
                    for (int m = 0; m < M_MAX; ++m) {
                        if (m < mc) s_cur[m] += p[m];
                    }
                    s_has_tile[buf] = produced;
                }
            }
        } else {
            if (tid < 16) {
                if (dense_tile_idx < total_dense_tiles) {
                    const int k = (dense_tile_idx << 4) + tid;
                    if (k < max_dense_n) {
                        uint8_t mask = 0;
#pragma unroll
                        for (int m = 0; m < M_MAX; ++m) {
                            if (k < dense_n[m]) mask |= (uint8_t) (1u << m);
                        }
                        s_cell[buf][tid] = k;
                        s_kmask[buf][tid] = mask;
                    } else {
                        s_cell[buf][tid] = -1;
                        s_kmask[buf][tid] = 0;
                    }
                } else {
                    s_cell[buf][tid] = -1;
                    s_kmask[buf][tid] = 0;
                }
            }
            if (tid == 0) s_has_tile[buf] = (dense_tile_idx < total_dense_tiles) ? 1 : 0;
        }
    };

    auto fetch_kv = [&](const uint16_t* base_ptr, uint4 (&reg)[kU], int buf) {
#pragma unroll
        for (int u = 0; u < kU; ++u) {
            const int ci = s_cell[buf][t_base + u];
            reg[u] = (ci >= 0) ? *reinterpret_cast<const uint4*>(base_ptr + (size_t) ci * kv_str + (size_t) d8 * 8u)
                               : make_uint4(0u, 0u, 0u, 0u);
        }
    };

    prefetch_sel_window();
    __syncthreads();
    produce_tile_meta(0, split);
    __syncthreads();

    if (s_has_tile[0] == 0) {
        for (int r = tid; r < mc * 8; r += kThreads) {
            const int m = r >> 3;
            const int g = r & 7;
            const size_t sl = ((size_t) (q_base + m) * (size_t) n_head + (size_t) (h0 + g)) * (size_t) n_splits +
                              (size_t) split;
            part_m[sl] = -FLT_MAX;
            part_l[sl] = 0.0f;
        }
        return;
    }

    const int wave_q = (M_MAX == 4) ? (wave >> 2) : 0;
    const int wave_d4 = wave & 3;
    const int q_tile = wave_q * 16;
    const int d_base = wave_d4 * 64;

    q4_qsa_f8 O[4];
#pragma unroll
    for (int dt = 0; dt < 4; ++dt) O[dt] = q4_qsa_f8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    __builtin_amdgcn_s_setprio(3);

    uint4 kreg[kU], vreg[kU];
    int cur_buf = 0;
    int dense_tile_idx = split;
    fetch_kv(k_head, kreg, cur_buf);

    for (;;) {
        const int nxt_buf = cur_buf ^ 1;
        // Store K tile to LDS, prefetch L1-cached sel_ids window, THEN issue async V load so vreg overlaps Q·K^T!
#pragma unroll
        for (int u = 0; u < kU; ++u) {
            *reinterpret_cast<uint4*>(&KV.Ks[(t_base + u) * AS_H + d8 * 8]) = kreg[u];
        }
        prefetch_sel_window();
        fetch_kv(v_head, vreg, cur_buf);
        __syncthreads();

        // Phase 1: Q·K^T ([kQRows x 256] x [256 x 16]) via 4-way D-split WMMA (only 4 steps/wave)!
        q4_qsa_f8 sc_acc = q4_qsa_f8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int d = 0; d < 64; d += 16) {
            const q4_qsa_h16 qa = q4_qsa_ld_h16(&Qs[(q_tile + l16) * AS_H + d_base + d]);
            const q4_qsa_h16 kb = q4_qsa_ld_h16(&KV.Ks[l16 * AS_H + d_base + d]);
            sc_acc = q4_qsa_wmma_f16(qa, kb, sc_acc);
        }
        __syncthreads();
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int qr = q_tile + 2 * i + hi;
            KV.Sc_part[(wave_d4 * kQRows + qr) * 16 + l16] = sc_acc[i];
        }
        // Merge next tile's 16 unique tokens into double-buffered s_cell[nxt_buf] (zero extra barrier!)
        dense_tile_idx += n_splits;
        produce_tile_meta(nxt_buf, dense_tile_idx);
        __syncthreads();

        // Phase 2: Reduce 4 D-partials + online softmax across 16 keys (8 threads/Q-row -> 2 keys/thread).
        {
            const int qr = tid >> 3;
            const int sub = tid & 7;
            const int m = qr >> 3;
            float v[2];
#pragma unroll
            for (int u = 0; u < 2; ++u) {
                const int kt = sub * 2 + u;
                const bool ok = ((s_kmask[cur_buf][kt] >> m) & 1u) != 0u;
                v[u] = ok ? (KV.Sc_part[(0 * kQRows + qr) * 16 + kt] +
                             KV.Sc_part[(1 * kQRows + qr) * 16 + kt] +
                             KV.Sc_part[(2 * kQRows + qr) * 16 + kt] +
                             KV.Sc_part[(3 * kQRows + qr) * 16 + kt])
                          : -INFINITY;
            }
            float tmax = fmaxf(v[0], v[1]);
            tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, 1, 32));
            tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, 2, 32));
            tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, 4, 32));
            const float m_old = m_s[qr];
            const float mn = fmaxf(m_old, tmax);
            const float corr = (m_old == -INFINITY) ? 0.0f : ((mn == m_old) ? 1.0f : expf(m_old - mn));
            const float p0 = (v[0] == -INFINITY || mn == -INFINITY) ? 0.0f : expf(v[0] - mn);
            const float p1 = (v[1] == -INFINITY || mn == -INFINITY) ? 0.0f : expf(v[1] - mn);
            const _Float16 ph[2] = {(_Float16) p0, (_Float16) p1};
            *reinterpret_cast<uint32_t*>(&Ps[qr * PS_H + sub * 2]) = *reinterpret_cast<const uint32_t*>(ph);
            float psum = p0 + p1;
            psum += __shfl_xor_sync(0xffffffffu, psum, 1, 32);
            psum += __shfl_xor_sync(0xffffffffu, psum, 2, 32);
            psum += __shfl_xor_sync(0xffffffffu, psum, 4, 32);
            if (sub == 0) {
                l_s[qr] = fmaf(l_s[qr], corr, psum);
                m_s[qr] = mn;
                corr_s[qr] = corr;
            }
        }
        __syncthreads();

        // Phase 3: Zero-conflict swizzled uint32 V transpose into KV.Vt + prefetch next K in parallel with P·V!
#pragma unroll
        for (int u = 0; u < kU; u += 2) {
            const int p = (t_base + u) >> 1;
            const int p_swiz = p ^ ((d8 >> 2) & 7);
            uint16_t h0[8], h1[8];
            __builtin_memcpy(h0, &vreg[u], 16);
            __builtin_memcpy(h1, &vreg[u + 1], 16);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const uint32_t pair = (uint32_t) h0[j] | ((uint32_t) h1[j] << 16);
                *reinterpret_cast<uint32_t*>(&KV.Vt[(d8 * 8 + j) * VS_H + p_swiz * 2]) = pair;
            }
        }
        __syncthreads();
        const bool has_next = (s_has_tile[nxt_buf] > 0);
        if (has_next) fetch_kv(k_head, kreg, nxt_buf);

#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float cr = corr_s[q_tile + 2 * i + hi];
#pragma unroll
            for (int dt = 0; dt < 4; ++dt) O[dt][i] *= cr;
        }
        const q4_qsa_h16 pa = q4_qsa_ld_h16(&Ps[(q_tile + l16) * PS_H]);
#pragma unroll
        for (int dt = 0; dt < 4; ++dt) {
            const int d_row = d_base + dt * 16 + l16;
            const int swiz = ((d_base + dt * 16) >> 5) & 7;
            const uint32_t* vrow = reinterpret_cast<const uint32_t*>(&KV.Vt[d_row * VS_H]);
            uint32_t vp[8];
#pragma unroll
            for (int p = 0; p < 8; ++p) vp[p] = vrow[p ^ swiz];
            q4_qsa_h16 vb;
            __builtin_memcpy(&vb, vp, 32);
            O[dt] = q4_qsa_wmma_f16(pa, vb, O[dt]);
        }
        if (!has_next) break;
        cur_buf = nxt_buf;
        __syncthreads();
    }

    __builtin_amdgcn_s_setprio(0);

    // 4. Write split partials directly to part_acc / part_m / part_l (zero extra merge sync!).
    for (int r = tid; r < mc * 8; r += kThreads) {
        const int m = r >> 3;
        const int g = r & 7;
        const size_t sl = ((size_t) (q_base + m) * (size_t) n_head + (size_t) (h0 + g)) * (size_t) n_splits +
                          (size_t) split;
        const float mr = m_s[r];
        part_m[sl] = (mr == -INFINITY) ? -FLT_MAX : mr;
        part_l[sl] = l_s[r];
    }
#pragma unroll
    for (int dt = 0; dt < 4; ++dt) {
        const int col = d_base + dt * 16 + l16;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int qr = q_tile + 2 * i + hi;
            const int m = qr >> 3;
            if (m < mc) {
                const int g = qr & 7;
                const size_t sl = ((size_t) (q_base + m) * (size_t) n_head + (size_t) (h0 + g)) * (size_t) n_splits +
                                  (size_t) split;
                part_acc[sl * 256u + (size_t) col] = O[dt][i];
            }
        }
    }
#else
    (void) q; (void) keys; (void) vals; (void) d_slots; (void) groups; (void) at; (void) pos_base;
    (void) sel_ids; (void) sel_cap; (void) sel_count; (void) part_acc; (void) part_m; (void) part_l;
    (void) n_splits; (void) n_head; (void) n_kv; (void) scale;
    __builtin_trap();
#endif
}

template <bool SPARSE, bool SEG>
static bool q4_hip_launch_qsa_mq_wmma(
    const float* q, const uint16_t* keys, const uint16_t* vals,
    const QsaSegSlot* d_slots, const QsaSegRowMap* row_map, const long long* at, long long pos_base,
    const int32_t* sel_ids, int sel_cap, const int32_t* sel_count,
    float* part_buf, size_t part_floats, int max_kv_cells, int n_head, int n_kv, int rows,
    float scale, int& out_n_splits, cudaStream_t s) {
    const int mq_mode = q4_hip_qsa_mq_wmma_mode();
    // Mode 1 (default): multi-segment (SEG=true) only, where 2..8 distinct KV slots exceed 32 MiB MALL
    // (-1.3..-2.4 ms/round real DRAM win); single-user (SEG=false, 4.19 MiB MALL-resident) stays on FP32 tiled<4>.
    // Mode 2: force single+multi (testing/diagnostics); Mode 0: disabled.
    if (mq_mode <= 0 || (!SEG && mq_mode < 2) || rows < 2) return false;
    if constexpr (SPARSE) {
        if (!sel_ids || !sel_count || sel_cap <= 0 || sel_cap > 2560) return false;
    }
    QsaMqGroups groups{};
    int max_mc = 0;
    if constexpr (SEG) {
        if (!row_map) return false;
        for (int r = 0; r < rows;) {
            const uint8_t sl = row_map->slot[r];
            int len = 1;
            while (r + len < rows && row_map->slot[r + len] == sl) ++len;
            const int n_chunks = (len + 3) >> 2;
            int off = 0;
            for (int c = 0; c < n_chunks; ++c) {
                if (groups.n_groups >= QsaMqGroups::kMax) return false;
                const int rem = len - off;
                const int rem_c = n_chunks - c;
                const int mc = (rem + rem_c - 1) / rem_c;
                const int g = groups.n_groups++;
                groups.first[g] = (uint8_t) (r + off);
                groups.count[g] = (uint8_t) mc;
                groups.slot[g] = sl;
                if (mc > max_mc) max_mc = mc;
                off += mc;
            }
            r += len;
        }
    } else {
        const int n_chunks = (rows + 3) >> 2;
        int off = 0;
        for (int c = 0; c < n_chunks; ++c) {
            if (groups.n_groups >= QsaMqGroups::kMax) return false;
            const int rem = rows - off;
            const int rem_c = n_chunks - c;
            const int mc = (rem + rem_c - 1) / rem_c;
            const int g = groups.n_groups++;
            groups.first[g] = (uint8_t) off;
            groups.count[g] = (uint8_t) mc;
            groups.slot[g] = 0;
            if (mc > max_mc) max_mc = mc;
            off += mc;
        }
    }
    if (max_mc < 2 || groups.n_groups <= 0) return false;

    const int max_tiles = std::max(1, (max_kv_cells + 15) / 16);
    const size_t per_split_f = (size_t) rows * (size_t) n_head * 258u;
    if (part_floats < per_split_f) return false;
    const int cap_splits = (int) std::min<size_t>(40u, part_floats / per_split_f);
    const int target_splits = std::clamp(80 / std::max(1, n_kv * groups.n_groups), 2, 40);
    const int n_splits = std::max(1, std::min({target_splits, max_tiles, cap_splits}));
    const size_t acc_f = (size_t) rows * (size_t) n_head * (size_t) n_splits * 256u;
    const size_t ml_f = (size_t) rows * (size_t) n_head * (size_t) n_splits;
    float* part_acc = part_buf;
    float* part_m = part_buf + acc_f;
    float* part_l = part_m + ml_f;
    const dim3 grid((unsigned) n_splits, (unsigned) n_kv, (unsigned) groups.n_groups);
    if (max_mc <= 2) {
        q4_hip_qsa_attend_mq_wmma_kernel<2, SPARSE, SEG><<<grid, 128, 0, s>>>(
            q, keys, vals, d_slots, groups, at, pos_base, sel_ids, sel_cap, sel_count,
            part_acc, part_m, part_l, n_splits, n_head, n_kv, scale);
    } else {
        q4_hip_qsa_attend_mq_wmma_kernel<4, SPARSE, SEG><<<grid, 256, 0, s>>>(
            q, keys, vals, d_slots, groups, at, pos_base, sel_ids, sel_cap, sel_count,
            part_acc, part_m, part_l, n_splits, n_head, n_kv, scale);
    }
    out_n_splits = n_splits;
    return true;
}

template <int G_GROUP, bool SPARSE, bool SEG>
__global__ void __launch_bounds__(256)
q4_hip_qsa_attend_tiled_kernel(
    const float* __restrict__ q,
    const uint16_t* __restrict__ keys, const uint16_t* __restrict__ vals,
    const QsaSegSlot* __restrict__ d_slots, QsaSegRowMap row_map, const long long* __restrict__ at,
    long long pos_base,
    const int32_t* __restrict__ sel_ids, int sel_cap, const int32_t* __restrict__ sel_count,
    float* __restrict__ part_acc, float* __restrict__ part_m, float* __restrict__ part_l,
    int n_splits, int /*dim*/, int n_head, int n_kv, float scale) {
    __shared__ union {
        struct {
            alignas(16) float sq[G_GROUP][256];
            int scell[256];
            float sp[G_GROUP][256];
            float sred_max[G_GROUP][8];
            float sred_sum[G_GROUP][8];
        } t;
        alignas(16) float red[8][256];
    } smem;

    const int split = (int) blockIdx.x;
    const int qg_idx = (int) blockIdx.y;
    const int qi = (int) blockIdx.z;
    const int h0 = qg_idx * G_GROUP;
    const int G = n_head / n_kv;
    const int kvh = h0 / G;
    const int tid = (int) threadIdx.x;
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int d0 = lane * 8;

    const int n_ids = SPARSE ? sel_count[qi]
                             : (SEG ? (int) (at[2 * qi] + 1) : (int) ((at ? at[0] : pos_base) + qi + 1));
    const size_t ml_base = ((size_t) qi * (size_t) n_head + (size_t) h0) * (size_t) n_splits + (size_t) split;
    if (split * 256 >= n_ids) {
        if (tid < G_GROUP) {
            part_m[ml_base + (size_t) tid * (size_t) n_splits] = -FLT_MAX;
            part_l[ml_base + (size_t) tid * (size_t) n_splits] = 0.0f;
        }
        return;
    }

    const uint16_t* k_head = nullptr;
    const uint16_t* v_head = nullptr;
    if constexpr (SEG) {
        const QsaSegSlot sl = d_slots[row_map.slot[qi]];
        k_head = static_cast<const uint16_t*>(sl.k_primary) + (size_t) kvh * 256u;
        v_head = static_cast<const uint16_t*>(sl.v_primary) + (size_t) kvh * 256u;
    } else {
        k_head = keys + (size_t) kvh * 256u;
        v_head = vals + (size_t) kvh * 256u;
    }
    const size_t kv_str = (size_t) n_kv * 256u;

#pragma unroll
    for (int g = 0; g < G_GROUP; ++g) {
        smem.t.sq[g][tid] = q[((size_t) qi * (size_t) n_head + (size_t) (h0 + g)) * 256u + (size_t) tid];
    }

    float m[G_GROUP];
    float l[G_GROUP];
    float acc[G_GROUP][8];
#pragma unroll
    for (int g = 0; g < G_GROUP; ++g) {
        m[g] = -FLT_MAX;
        l[g] = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[g][j] = 0.0f;
    }

#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__)
    __builtin_amdgcn_s_setprio(3);
#endif

    for (int tile_base = split * 256; tile_base < n_ids; tile_base += n_splits * 256) {
        const int idx = tile_base + tid;
        smem.t.scell[tid] = (idx < n_ids)
                                ? (SPARSE ? sel_ids[(size_t) qi * (size_t) sel_cap + (size_t) idx] : idx)
                                : -1;
        __syncthreads();

        float s_mine[G_GROUP];
#pragma unroll
        for (int g = 0; g < G_GROUP; ++g) s_mine[g] = -FLT_MAX;

        // Phase 1: Q·K scores with 4x coalesced 16B loads in flight per wave.
        const int wbase = wave * 32;
        for (int k0 = 0; k0 < 32; k0 += 4) {
            int ids[4];
            int fallback = -1;
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                ids[b] = smem.t.scell[wbase + k0 + b];
                if (fallback < 0 && ids[b] >= 0) fallback = ids[b];
            }
            if (fallback < 0) continue;
            uint4 rows[4];
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                const int ci = (ids[b] >= 0) ? ids[b] : fallback;
                rows[b] = *reinterpret_cast<const uint4*>(k_head + (size_t) ci * kv_str + (size_t) d0);
            }
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                if (ids[b] >= 0) {
                    float k8[8];
                    const __half2* h2 = reinterpret_cast<const __half2*>(&rows[b]);
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float2 f = __half22float2(h2[j]);
                        k8[2 * j] = f.x;
                        k8[2 * j + 1] = f.y;
                    }
#pragma unroll
                    for (int g = 0; g < G_GROUP; ++g) {
                        const float4 qa = *reinterpret_cast<const float4*>(&smem.t.sq[g][d0]);
                        const float4 qb = *reinterpret_cast<const float4*>(&smem.t.sq[g][d0 + 4]);
                        float dot = qa.x * k8[0];
                        dot = fmaf(qa.y, k8[1], dot);
                        dot = fmaf(qa.z, k8[2], dot);
                        dot = fmaf(qa.w, k8[3], dot);
                        dot = fmaf(qb.x, k8[4], dot);
                        dot = fmaf(qb.y, k8[5], dot);
                        dot = fmaf(qb.z, k8[6], dot);
                        dot = fmaf(qb.w, k8[7], dot);
                        dot = warp_sum(dot);
                        if (lane == k0 + b) s_mine[g] = dot * scale;
                    }
                }
            }
        }

        // Phase 2: Online softmax across the 256-key tile (distinct sred_max / sred_sum = zero WAR race).
        float tile_max[G_GROUP];
#pragma unroll
        for (int g = 0; g < G_GROUP; ++g) {
            const float wm = warp_max(s_mine[g]);
            if (lane == 0) smem.t.sred_max[g][wave] = wm;
        }
        __syncthreads();
#pragma unroll
        for (int g = 0; g < G_GROUP; ++g) {
            float tm = -FLT_MAX;
#pragma unroll
            for (int w = 0; w < 8; ++w) tm = fmaxf(tm, smem.t.sred_max[g][w]);
            tile_max[g] = tm;
        }
        float rescale[G_GROUP];
#pragma unroll
        for (int g = 0; g < G_GROUP; ++g) {
            const float m_new = fmaxf(m[g], tile_max[g]);
            rescale[g] = (m[g] > -FLT_MAX && m_new > -FLT_MAX) ? expf(m[g] - m_new) : 0.0f;
            const float pj = (s_mine[g] > -FLT_MAX && m_new > -FLT_MAX) ? expf(s_mine[g] - m_new) : 0.0f;
            smem.t.sp[g][tid] = pj;
            m[g] = m_new;
            const float ws = warp_sum(pj);
            if (lane == 0) smem.t.sred_sum[g][wave] = ws;
        }
        __syncthreads();
#pragma unroll
        for (int g = 0; g < G_GROUP; ++g) {
            float ts = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) ts += smem.t.sred_sum[g][w];
            l[g] = fmaf(l[g], rescale[g], ts);
#pragma unroll
            for (int j = 0; j < 8; ++j) acc[g][j] *= rescale[g];
        }

        // Phase 3: Weighted V accumulation with 4x coalesced 16B loads in flight per wave.
        for (int k0 = 0; k0 < 32; k0 += 4) {
            int ids[4];
            int fallback = -1;
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                ids[b] = smem.t.scell[wbase + k0 + b];
                if (fallback < 0 && ids[b] >= 0) fallback = ids[b];
            }
            if (fallback < 0) continue;
            uint4 rows[4];
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                const int ci = (ids[b] >= 0) ? ids[b] : fallback;
                rows[b] = *reinterpret_cast<const uint4*>(v_head + (size_t) ci * kv_str + (size_t) d0);
            }
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                if (ids[b] >= 0) {
                    float v8[8];
                    const __half2* h2 = reinterpret_cast<const __half2*>(&rows[b]);
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float2 f = __half22float2(h2[j]);
                        v8[2 * j] = f.x;
                        v8[2 * j + 1] = f.y;
                    }
#pragma unroll
                    for (int g = 0; g < G_GROUP; ++g) {
                        const float w = smem.t.sp[g][wbase + k0 + b];
                        if (w != 0.0f) {
#pragma unroll
                            for (int j = 0; j < 8; ++j) acc[g][j] = fmaf(w, v8[j], acc[g][j]);
                        }
                    }
                }
            }
        }
        __syncthreads();
    }

#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__)
    __builtin_amdgcn_s_setprio(0);
#endif

    // Reduce the 8 wave partials per head through smem.red and write part_acc/part_m/part_l once.
#pragma unroll
    for (int g = 0; g < G_GROUP; ++g) {
        if (g > 0) __syncthreads();
        *reinterpret_cast<float4*>(&smem.red[wave][d0]) =
            make_float4(acc[g][0], acc[g][1], acc[g][2], acc[g][3]);
        *reinterpret_cast<float4*>(&smem.red[wave][d0 + 4]) =
            make_float4(acc[g][4], acc[g][5], acc[g][6], acc[g][7]);
        __syncthreads();
        const float sum = ((smem.red[0][tid] + smem.red[1][tid]) + (smem.red[2][tid] + smem.red[3][tid])) +
                          ((smem.red[4][tid] + smem.red[5][tid]) + (smem.red[6][tid] + smem.red[7][tid]));
        const size_t slot = ((size_t) qi * (size_t) n_head + (size_t) (h0 + g)) * (size_t) n_splits + (size_t) split;
        part_acc[slot * 256u + (size_t) tid] = sum;
        if (tid == 0) {
            part_m[slot] = m[g];
            part_l[slot] = l[g];
        }
    }
}
#endif

// Single-pass batched sparse GQA kernel for prefill (rows > 16): grid = (n_kv, rows), block = 256.
// G8: exactly eight query heads a KV head (Qwen4), the instance with the register path below.
template <bool IS_Q8, int G_MAX, bool G8 = false>
__global__ void __launch_bounds__(256)
q4_qsa_attend_batch_kernel(const float* __restrict__ q, const uint16_t* __restrict__ keys,
                           const uint16_t* __restrict__ vals, Kvq8 kq8, Kvq8 vq8,
                           const int32_t* __restrict__ sel_ids, int sel_cap, const int32_t* __restrict__ sel_count,
                           float* __restrict__ out, int dim, int n_head, int n_kv, float scale, int ring) {
    __shared__ __align__(16) float sq[G_MAX][256];
    __shared__ float sp[G_MAX][kQsaChunk];
    __shared__ __align__(16) float spt[kQsaChunk][G_MAX];  // the chunk's weights by key, for float4 reads in the V sum
    __shared__ int scell[kQsaChunk];
    __shared__ float s_m[G_MAX];
    __shared__ float s_l[G_MAX];
    __shared__ float s_alpha[G_MAX];

    const int kvh = blockIdx.x;
    const int qi = blockIdx.y;
    const int G = n_head / n_kv;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int n_ids = sel_count[qi];

    const float* q_base = q + ((size_t) qi * n_head + (size_t) kvh * G) * dim;
    for (int i = tid; i < G * dim; i += 256) {
        sq[i / dim][i % dim] = q_base[i];
    }
    if (tid < G) {
        s_m[tid] = -FLT_MAX;
        s_l[tid] = 0.0f;
    }
    __syncthreads();

    float acc[G_MAX];
#pragma unroll
    for (int h = 0; h < G_MAX; ++h) acc[h] = 0.0f;

    // Eight query heads a KV head (Qwen4): each lane keeps its eight dimensions of the eight queries in registers
    // instead of reading them from shared memory for every key, and the eight dot products are summed across the warp
    // in one transposed reduction (9 shuffles instead of 40). The pairs added are the ones warp_sum() adds (xor 16, 8,
    // 4, 2, 1), so every score has the same bits.
    static_assert(!G8 || G_MAX == 8, "G8 is the eight-head instance");
    constexpr bool g8 = G8;
    float qr[8][8];
    if constexpr (g8) {
        const int d0 = lane * 8;
#pragma unroll
        for (int h = 0; h < 8; ++h) {
#pragma unroll
            for (int j = 0; j < 8; ++j) qr[h][j] = (d0 < dim) ? sq[h][d0 + j] : 0.0f;
        }
    }

    for (int c0 = 0; c0 < n_ids; c0 += kQsaChunk) {
        const int n_here = min(kQsaChunk, n_ids - c0);
        if (tid < kQsaChunk) {
            int cell = (tid < n_here) ? sel_ids[(size_t) qi * sel_cap + c0 + tid] : -1;
            if (cell >= 0 && ring > 0) cell %= ring;
            scell[tid] = cell;
        }
        __syncthreads();

        if constexpr (g8) {
            for (int c = warp; c < n_here; c += 8) {
                const size_t row = (size_t) scell[c];
                float dot[8];
#pragma unroll
                for (int h = 0; h < 8; ++h) dot[h] = 0.0f;
                const int d0 = lane * 8;
                if (d0 < dim) {
                    float k8[8];
                    load_k8<IS_Q8>(keys, kq8, row, kvh, n_kv, dim, d0, k8);
#pragma unroll
                    for (int h = 0; h < 8; ++h) {
                        dot[h] += k8[0] * qr[h][0] + k8[1] * qr[h][1] + k8[2] * qr[h][2] + k8[3] * qr[h][3] +
                                  k8[4] * qr[h][4] + k8[5] * qr[h][5] + k8[6] * qr[h][6] + k8[7] * qr[h][7];
                    }
                }
                const bool b16 = (lane & 16) != 0;
                float r4[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float keep = b16 ? dot[j + 4] : dot[j];
                    const float send = b16 ? dot[j] : dot[j + 4];
                    r4[j] = keep + __shfl_xor_sync(0xffffffffu, send, 16, WARP);
                }
                const bool b8 = (lane & 8) != 0;
                float r2[2];
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const float keep = b8 ? r4[j + 2] : r4[j];
                    const float send = b8 ? r4[j] : r4[j + 2];
                    r2[j] = keep + __shfl_xor_sync(0xffffffffu, send, 8, WARP);
                }
                const bool b4 = (lane & 4) != 0;
                float t = (b4 ? r2[1] : r2[0]) + __shfl_xor_sync(0xffffffffu, b4 ? r2[0] : r2[1], 4, WARP);
                t += __shfl_xor_sync(0xffffffffu, t, 2, WARP);
                t += __shfl_xor_sync(0xffffffffu, t, 1, WARP);
                if ((lane & 3) == 0) sp[(b4 ? 1 : 0) + (b8 ? 2 : 0) + (b16 ? 4 : 0)][c] = t * scale;
            }
        } else
        for (int c = warp; c < n_here; c += 8) {
            const size_t row = (size_t) scell[c];
            float dot[G_MAX];
#pragma unroll
            for (int h = 0; h < G_MAX; ++h) dot[h] = 0.0f;
            for (int d0 = lane * 8; d0 < dim; d0 += 256) {
                float k8[8];
                load_k8<IS_Q8>(keys, kq8, row, kvh, n_kv, dim, d0, k8);
                for (int h = 0; h < G; ++h) {
                    const float4 qa = *reinterpret_cast<const float4*>(&sq[h][d0]);
                    const float4 qb = *reinterpret_cast<const float4*>(&sq[h][d0 + 4]);
                    dot[h] += k8[0] * qa.x + k8[1] * qa.y + k8[2] * qa.z + k8[3] * qa.w +
                              k8[4] * qb.x + k8[5] * qb.y + k8[6] * qb.z + k8[7] * qb.w;
                }
            }
            for (int h = 0; h < G; ++h) {
                const float s = warp_sum(dot[h]);
                if (lane == 0) sp[h][c] = s * scale;
            }
        }
        __syncthreads();

        for (int h = warp; h < G; h += 8) {
            const float s0 = (lane < n_here) ? sp[h][lane] : -FLT_MAX;
            const float s1 = (lane + 32 < n_here) ? sp[h][lane + 32] : -FLT_MAX;
            const float m_chunk = warp_max(fmaxf(s0, s1));
            const float m_old = s_m[h];
            const float m_new = fmaxf(m_old, m_chunk);
            const float alpha = (m_old > -FLT_MAX * 0.5f) ? expf(m_old - m_new) : 0.0f;
            const float w0 = (lane < n_here) ? expf(s0 - m_new) : 0.0f;
            const float w1 = (lane + 32 < n_here) ? expf(s1 - m_new) : 0.0f;
            const float l_chunk = warp_sum(w0 + w1);
            __syncwarp();
            if (lane < n_here) sp[h][lane] = w0, spt[lane][h] = w0;
            if (lane + 32 < n_here) sp[h][lane + 32] = w1, spt[lane + 32][h] = w1;
            if (lane == 0) {
                s_alpha[h] = alpha;
                s_m[h] = m_new;
                s_l[h] = fmaf(s_l[h], alpha, l_chunk);
            }
        }
        __syncthreads();

        if (tid < dim) {
            for (int h = 0; h < G; ++h) acc[h] *= s_alpha[h];
            if constexpr (g8) {
                for (int c = 0; c < n_here; ++c) {
                    const float v = load_v1<IS_Q8>(vals, vq8, (size_t) scell[c], kvh, n_kv, dim, tid);
                    const float4 wa = *reinterpret_cast<const float4*>(&spt[c][0]);
                    const float4 wb = *reinterpret_cast<const float4*>(&spt[c][4]);
                    acc[0] = fmaf(wa.x, v, acc[0]);
                    acc[1] = fmaf(wa.y, v, acc[1]);
                    acc[2] = fmaf(wa.z, v, acc[2]);
                    acc[3] = fmaf(wa.w, v, acc[3]);
                    acc[4] = fmaf(wb.x, v, acc[4]);
                    acc[5] = fmaf(wb.y, v, acc[5]);
                    acc[6] = fmaf(wb.z, v, acc[6]);
                    acc[7] = fmaf(wb.w, v, acc[7]);
                }
            } else {
                for (int c = 0; c < n_here; ++c) {
                    const float v = load_v1<IS_Q8>(vals, vq8, (size_t) scell[c], kvh, n_kv, dim, tid);
                    for (int h = 0; h < G; ++h) acc[h] = fmaf(sp[h][c], v, acc[h]);
                }
            }
        }
        __syncthreads();
    }

    if (tid < dim) {
        float* o_base = out + ((size_t) qi * n_head + (size_t) kvh * G) * dim;
        for (int h = 0; h < G; ++h) {
            const float l = s_l[h];
            o_base[(size_t) h * dim + tid] = (l > 0.0f) ? (acc[h] / l) : 0.0f;
        }
    }
}

// ---- 4. MTP (blk.40) Input Fusion Kernel ----

__global__ void __launch_bounds__(256)
q4_mtp_eh_concat_kernel(const float* __restrict__ e, const float* __restrict__ h,
                        const float* __restrict__ w_enorm, const float* __restrict__ w_hnorm,
                        float* __restrict__ eh_in, int n_embd, int hc, float eps) {
    __shared__ float part[8];
    const int b = blockIdx.x;
    const int t = b / hc;
    const int c = b - t * hc;
    const int tid = threadIdx.x;
    const float* er = e + (size_t) t * n_embd;
    const float* hr = h + ((size_t) t * hc + c) * n_embd;
    const float* wh = w_hnorm + (size_t) c * n_embd;
    float* dst = eh_in + ((size_t) t * hc + c) * (size_t) (2 * n_embd);

    float sse = 0.0f, ssh = 0.0f;
    for (int d = tid; d < n_embd; d += 256) {
        const float ev = er[d], hv = hr[d];
        sse = fmaf(ev, ev, sse);
        ssh = fmaf(hv, hv, ssh);
    }
    const float inv_e = rsqrtf(block_sum_256(sse, part) / float(n_embd) + eps);
    const float inv_h = rsqrtf(block_sum_256(ssh, part) / float(n_embd) + eps);
    for (int d = tid; d < n_embd; d += 256) {
        dst[d] = er[d] * inv_e * w_enorm[d];
        dst[n_embd + d] = hr[d] * inv_h * wh[d];
    }
}

__global__ void __launch_bounds__(256)
q4_split_2d_kernel(const float* __restrict__ in, float* __restrict__ out_a, float* __restrict__ out_b,
                   int na, int nb, int rows) {
    const int width = na + nb;
    const size_t total = (size_t) rows * width;
    const size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int r = (int) (idx / width);
    const int c = (int) (idx - (size_t) r * width);
    const float v = in[idx];
    if (c < na) out_a[(size_t) r * na + c] = v;
    else out_b[(size_t) r * nb + (c - na)] = v;
}

// ---- 5. Fused GDN Decode Kernels ----

__device__ __forceinline__ float q4_conv4_dot(float s0, float w0, float s1, float w1,
                                              float s2, float w2, float v, float w3) {
#if defined(__HIPCC__)
    // Explicit left-to-right FMA order guarantees 0-ULP parity across 1-launch, 2-launch, and RO-verify HIP kernels.
    return fmaf(v, w3, fmaf(s2, w2, fmaf(s1, w1, s0 * w0)));
#else
    return s0 * w0 + s1 * w1 + s2 * w2 + v * w3;
#endif
}

// Fused conv4+SiLU + Q/K L2 norm + alpha/beta gates directly from strided qkv_gate & beta_alpha.
// Grid: (conv_heads + 1[, n_seq]) blocks, Block: s_dim (128) threads.
__device__ __forceinline__ void q4_gdn_conv_l2_gates_body(
        const float* qkv_gate, const float* beta_alpha, const float* __restrict__ conv_w, float* past,
        float* qkv_out, float* alpha_out, float* beta_out, const float* __restrict__ dt, const float* __restrict__ a,
        int s_dim, int k_heads, int v_heads, int rows, float eps,
        void* snap_past, size_t stride, unsigned snaps, int snap_fmt, uint32_t* snap_ovf) {
    const int conv_heads = 2 * k_heads + v_heads;
    const int b = blockIdx.x;
    const int d = threadIdx.x;

    if (b == conv_heads) {
        // Compute decay (alpha_out) and update share (beta_out) directly from [rows, 2 * v_heads] beta_alpha.
        const int total = rows * v_heads;
        for (int at = d; at < total; at += blockDim.x) {
            const int t = at / v_heads;
            const int h = at - t * v_heads;
            const float* ba = beta_alpha + (size_t) t * (size_t) (2 * v_heads);
            const float raw_b = ba[h];
            const float raw_a = ba[v_heads + h];
            const float g = raw_a + dt[h];
            alpha_out[at] = expf((g > 20.0f ? g : logf(1.0f + expf(g))) * a[h]);
            beta_out[at] = q4_sigmoid(raw_b);
        }
        return;
    }

    __shared__ float part[4];
    const int conv_dim = conv_heads * s_dim;
    const int d_inner = v_heads * s_dim;
    const size_t qg_stride = (size_t) (conv_dim + d_inner);
    const int c = b * s_dim + d;
    const bool is_q = (b < k_heads);
    const bool is_qk = (b < 2 * k_heads);
    const float q_scale = 1.0f / sqrtf(float(s_dim));

    const float* wc = conv_w + (size_t) c * 4;
    const float w0 = wc[0], w1 = wc[1], w2 = wc[2], w3 = wc[3];
    float* st = past + (size_t) c * 3;
    float s0 = st[0], s1 = st[1], s2 = st[2];

    bool ovf = false;
    for (int t = 0; t < rows; ++t) {
        const float v = qkv_gate[(size_t) t * qg_stride + c];
        const float sum = q4_conv4_dot(s0, w0, s1, w1, s2, w2, v, w3);
        s0 = s1;
        s1 = s2;
        s2 = v;
        if (void* sp = snap_slot_of(snap_past, stride, snaps, t, snap_fmt)) {
            if (snap_fmt == 0) {
                float* dst = static_cast<float*>(sp) + (size_t) c * 3;
                dst[0] = s0;
                dst[1] = s1;
                dst[2] = s2;
            } else {
                uint16_t* dst = static_cast<uint16_t*>(sp) + (size_t) c * 3;
                dst[0] = (snap_fmt == 1) ? q4_snap_pack_f16(s0, ovf) : q4_snap_pack_bf16(s0);
                dst[1] = (snap_fmt == 1) ? q4_snap_pack_f16(s1, ovf) : q4_snap_pack_bf16(s1);
                dst[2] = (snap_fmt == 1) ? q4_snap_pack_f16(s2, ovf) : q4_snap_pack_bf16(s2);
            }
        }
        float y = sum * q4_sigmoid(sum);
        if (is_qk) {
            const float ss = block_sum_128(y * y, part);
            y = y / sqrtf(ss + eps);
            if (is_q) y *= q_scale;
        }
        qkv_out[(size_t) t * conv_dim + c] = y;
    }
    if (ovf && snap_ovf) atomicOr(snap_ovf, 1u);
    st[0] = s0;
    st[1] = s1;
    st[2] = s2;
}

__global__ void __launch_bounds__(128)
q4_gdn_conv_l2_gates_kernel(const float* qkv_gate, const float* beta_alpha,
                            const float* __restrict__ conv_w, float* past,
                            float* qkv_out, float* alpha_out, float* beta_out,
                            const float* __restrict__ dt, const float* __restrict__ a,
                            int s_dim, int k_heads, int v_heads, int rows, float eps,
                            void* snap_past, size_t stride, unsigned snaps, int snap_fmt, uint32_t* snap_ovf) {
    pdl_trigger();
    pdl_wait();
    q4_gdn_conv_l2_gates_body(qkv_gate, beta_alpha, conv_w, past, qkv_out, alpha_out, beta_out, dt, a,
                              s_dim, k_heads, v_heads, rows, eps, snap_past, stride, snaps, snap_fmt, snap_ovf);
}

__global__ void __launch_bounds__(128)
q4_gdn_conv_l2_gates_seqs_kernel(const float* qkv_gate, const float* beta_alpha,
                                 const float* __restrict__ conv_w, const SeqStates seqs,
                                 float* qkv_out, float* alpha_out, float* beta_out,
                                 const float* __restrict__ dt, const float* __restrict__ a,
                                 int s_dim, int k_heads, int v_heads, float eps) {
    pdl_trigger();
    pdl_wait();
    const int k = blockIdx.y;
    const size_t row0 = (size_t) seqs.first[k];
    const int seq_rows = seqs.rows[k];
    const size_t conv_dim = (size_t) (2 * k_heads + v_heads) * s_dim;
    const size_t qg_stride = conv_dim + (size_t) v_heads * s_dim;
    q4_gdn_conv_l2_gates_body(qkv_gate + row0 * qg_stride, beta_alpha + row0 * (size_t) (2 * v_heads),
                              conv_w, seqs.state[k], qkv_out + row0 * conv_dim,
                              alpha_out + row0 * (size_t) v_heads, beta_out + row0 * (size_t) v_heads,
                              dt, a, s_dim, k_heads, v_heads, seq_rows, eps,
                              seqs.snap[k], 0, seqs.snap[k] ? 1u : 0u, seqs.snap_fmt, seqs.snap_ovf);
}

// Register-resident double-buffered GDN state update (exact same state layout & math as poly gdn_state_reg_kernel).
template <int PER>
__device__ __forceinline__ void q4_gdn_state_reg_body(
        const float* qkv, const float* decay, const float* share, float* s, float* out,
        int dim, int n_head, int k_heads, int rows, void* snap, size_t stride, unsigned snaps,
        int snap_fmt, uint32_t* snap_ovf) {
    const int per_head = dim / int(blockDim.x / WARP);
    const int h = blockIdx.x / per_head, hk = h % k_heads;
    const int j = (blockIdx.x % per_head) * int(blockDim.x / WARP) + int(threadIdx.x / WARP);
    const int lane = threadIdx.x & (WARP - 1);
    if (j >= dim) return;
    const size_t keys = (size_t) dim * k_heads;
    const size_t d_inner = (size_t) dim * n_head;
    const size_t row_n = 2 * keys + d_inner;
    const size_t mine = ((size_t) h * dim + j) * dim;
    float* col = s + mine;
    float c[PER];
#pragma unroll
    for (int k = 0; k < PER; ++k) c[k] = col[lane + k * WARP];

    float qa[PER], ka[PER], va = 0.0f, da = 0.0f, sa = 0.0f;
    auto fetch = [&](int row, float* q, float* kk, float& v, float& dc, float& sh) {
        const float* x = qkv + (size_t) row * row_n;
#pragma unroll
        for (int k = 0; k < PER; ++k) {
            q[k] = x[(size_t) hk * dim + lane + k * WARP];
            kk[k] = x[keys + (size_t) hk * dim + lane + k * WARP];
        }
        v = x[2 * keys + (size_t) h * dim + j];
        dc = decay[(size_t) row * n_head + h];
        sh = share[(size_t) row * n_head + h];
    };
    if (rows > 0) fetch(0, qa, ka, va, da, sa);
    bool ovf = false;
    for (int row = 0; row < rows; ++row) {
        float qb[PER], kb[PER], vb = 0.0f, db = 0.0f, sb = 0.0f;
        if (row + 1 < rows) fetch(row + 1, qb, kb, vb, db, sb);
        float sk = 0.0f;
#pragma unroll
        for (int k = 0; k < PER; ++k) sk = fmaf(da * c[k], ka[k], sk);
        sk = warp_sum(sk);
        const float delta = (va - sk) * sa;
        float o = 0.0f;
        void* m = snap_slot_of(snap, stride, snaps, row, snap_fmt);
        float* mf = (m && snap_fmt == 0) ? (static_cast<float*>(m) + mine) : nullptr;
        uint16_t* mh = (m && snap_fmt != 0) ? (static_cast<uint16_t*>(m) + mine) : nullptr;
#pragma unroll
        for (int k = 0; k < PER; ++k) {
            const int i = lane + k * WARP;
            const float nv = fmaf(da, c[k], ka[k] * delta);
            c[k] = nv;
#if defined(__CUDA_ARCH__) && !defined(__HIPCC__)
            if (mf) __stcs(mf + i, nv);
            else if (mh) __stcs(mh + i, (snap_fmt == 1) ? q4_snap_pack_f16(nv, ovf) : q4_snap_pack_bf16(nv));
#else
            if (mf) mf[i] = nv;
            else if (mh) mh[i] = (snap_fmt == 1) ? q4_snap_pack_f16(nv, ovf) : q4_snap_pack_bf16(nv);
#endif
            o = fmaf(nv, qa[k], o);
        }
        o = warp_sum(o);
        if (lane == 0) out[(size_t) row * d_inner + (size_t) h * dim + j] = o;
#pragma unroll
        for (int k = 0; k < PER; ++k) qa[k] = qb[k], ka[k] = kb[k];
        va = vb;
        da = db;
        sa = sb;
    }
    if (ovf && snap_ovf) atomicOr(snap_ovf, 1u);
#pragma unroll
    for (int k = 0; k < PER; ++k) col[lane + k * WARP] = c[k];
}

template <int PER>
__global__ void __launch_bounds__(128)
q4_gdn_state_reg_kernel(const float* qkv, const float* decay,
                        const float* share, float* s, float* out,
                        int dim, int n_head, int k_heads, int rows,
                        void* snap, size_t stride, unsigned snaps, int snap_fmt, uint32_t* snap_ovf) {
    pdl_trigger();
    pdl_wait();
    q4_gdn_state_reg_body<PER>(qkv, decay, share, s, out, dim, n_head, k_heads, rows, snap, stride, snaps,
                               snap_fmt, snap_ovf);
}

template <int PER>
__global__ void __launch_bounds__(128)
q4_gdn_state_reg_seqs_kernel(const float* qkv, const float* decay,
                             const float* share, const SeqStates seqs, float* out,
                             int dim, int n_head, int k_heads) {
    pdl_trigger();
    pdl_wait();
    const int k = blockIdx.y;
    const size_t row0 = (size_t) seqs.first[k];
    const size_t row_n = (2 * (size_t) k_heads + n_head) * dim;
    const size_t d_inner = (size_t) dim * n_head;
    q4_gdn_state_reg_body<PER>(qkv + row0 * row_n, decay + row0 * (size_t) n_head, share + row0 * (size_t) n_head,
                               seqs.state[k], out + row0 * d_inner, dim, n_head, k_heads, seqs.rows[k],
                               seqs.snap[k], 0, seqs.snap[k] ? 1u : 0u, seqs.snap_fmt, seqs.snap_ovf);
}

#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
// Read-only fused GDN conv4+SiLU + Q/K L2 norm + alpha/beta gates: never mutates `past`; stashes raw inputs
// (`ro_raw_qkv`) alongside `qkv_out`/`alpha_out`/`beta_out` for single-launch commit in keep().
__global__ void __launch_bounds__(128)
q4_gdn_conv_l2_gates_ro_kernel(const float* __restrict__ qkv_gate, const float* __restrict__ beta_alpha,
                               const float* __restrict__ conv_w, const float* __restrict__ past,
                               float* __restrict__ ro_raw_qkv, float* __restrict__ qkv_out,
                               float* __restrict__ alpha_out, float* __restrict__ beta_out,
                               const float* __restrict__ dt, const float* __restrict__ a,
                               int s_dim, int k_heads, int v_heads, int rows, float eps) {
    pdl_trigger();
    pdl_wait();
    const int conv_heads = 2 * k_heads + v_heads;
    const int b = (int) blockIdx.x;
    const int d = (int) threadIdx.x;

    if (b == conv_heads) {
        const int total = rows * v_heads;
        for (int at = d; at < total; at += (int) blockDim.x) {
            const int t = at / v_heads;
            const int h = at - t * v_heads;
            const float* ba = beta_alpha + (size_t) t * (size_t) (2 * v_heads);
            const float raw_b = ba[h];
            const float raw_a = ba[v_heads + h];
            const float g = raw_a + dt[h];
            alpha_out[at] = expf((g > 20.0f ? g : logf(1.0f + expf(g))) * a[h]);
            beta_out[at] = q4_sigmoid(raw_b);
        }
        return;
    }

    __shared__ float part[4];
    const int conv_dim = conv_heads * s_dim;
    const int d_inner = v_heads * s_dim;
    const size_t qg_stride = (size_t) (conv_dim + d_inner);
    const int c = b * s_dim + d;
    const bool is_q = (b < k_heads);
    const bool is_qk = (b < 2 * k_heads);
    const float q_scale = 1.0f / sqrtf(float(s_dim));

    const float* wc = conv_w + (size_t) c * 4;
    const float w0 = wc[0], w1 = wc[1], w2 = wc[2], w3 = wc[3];
    const float* st = past + (size_t) c * 3;
    float s0 = st[0], s1 = st[1], s2 = st[2];

    for (int t = 0; t < rows; ++t) {
        const float v = qkv_gate[(size_t) t * qg_stride + c];
        ro_raw_qkv[(size_t) t * conv_dim + c] = v;
        const float sum = q4_conv4_dot(s0, w0, s1, w1, s2, w2, v, w3);
        s0 = s1;
        s1 = s2;
        s2 = v;
        float y = sum * q4_sigmoid(sum);
        if (is_qk) {
            const float ss = block_sum_128(y * y, part);
            y = y / sqrtf(ss + eps);
            if (is_q) y *= q_scale;
        }
        qkv_out[(size_t) t * conv_dim + c] = y;
    }
}

// Read-only register-resident GDN state update: 0-ULP identical outputs to q4_gdn_state_reg_kernel,
// but performs zero DRAM writes to live state `s` or snapshots.
template <int PER>
__global__ void __launch_bounds__(128)
q4_gdn_state_reg_ro_kernel(const float* __restrict__ qkv, const float* __restrict__ decay,
                           const float* __restrict__ share, const float* __restrict__ s,
                           float* __restrict__ out, int dim, int n_head, int k_heads, int rows) {
    pdl_trigger();
    pdl_wait();
    const int per_head = dim / int(blockDim.x / WARP);
    const int h = (int) blockIdx.x / per_head, hk = h % k_heads;
    const int j = ((int) blockIdx.x % per_head) * int(blockDim.x / WARP) + int(threadIdx.x / WARP);
    const int lane = (int) threadIdx.x & (WARP - 1);
    if (j >= dim) return;
    const size_t keys = (size_t) dim * k_heads;
    const size_t d_inner = (size_t) dim * n_head;
    const size_t row_n = 2 * keys + d_inner;
    const size_t mine = ((size_t) h * dim + j) * dim;
    const float* col = s + mine;
    float c[PER];
#pragma unroll
    for (int k = 0; k < PER; ++k) c[k] = col[lane + k * WARP];

    float qa[PER], ka[PER], va = 0.0f, da = 0.0f, sa = 0.0f;
    auto fetch = [&](int row, float* q, float* kk, float& v, float& dc, float& sh) {
        const float* x = qkv + (size_t) row * row_n;
#pragma unroll
        for (int k = 0; k < PER; ++k) {
            q[k] = x[(size_t) hk * dim + lane + k * WARP];
            kk[k] = x[keys + (size_t) hk * dim + lane + k * WARP];
        }
        v = x[2 * keys + (size_t) h * dim + j];
        dc = decay[(size_t) row * n_head + h];
        sh = share[(size_t) row * n_head + h];
    };
    if (rows > 0) fetch(0, qa, ka, va, da, sa);
    for (int row = 0; row < rows; ++row) {
        float qb[PER], kb[PER], vb = 0.0f, db = 0.0f, sb = 0.0f;
        if (row + 1 < rows) fetch(row + 1, qb, kb, vb, db, sb);
        float sk = 0.0f;
#pragma unroll
        for (int k = 0; k < PER; ++k) sk = fmaf(da * c[k], ka[k], sk);
        sk = warp_sum(sk);
        const float delta = (va - sk) * sa;
        float o = 0.0f;
#pragma unroll
        for (int k = 0; k < PER; ++k) {
            const float nv = fmaf(da, c[k], ka[k] * delta);
            c[k] = nv;
            o = fmaf(nv, qa[k], o);
        }
        o = warp_sum(o);
        if (lane == 0) out[(size_t) row * d_inner + (size_t) h * dim + j] = o;
#pragma unroll
        for (int k = 0; k < PER; ++k) qa[k] = qb[k], ka[k] = kb[k];
        va = vb;
        da = db;
        sa = sb;
    }
}

// Single-launch commit of ALL GDN layers' `state` and conv `past` for `n_keep` accepted tokens
// (linear rows 0..n_keep-1 when !use_path, or path.idx[0..n_keep-1] when use_path).
template <int PER>
__global__ void __launch_bounds__(128)
q4_gdn_commit_all_layers_kernel(const Q4GdnRoLayer* __restrict__ layers,
                                int dim, int n_head, int k_heads, int n_keep,
                                int state_blocks, Q4CommitPath path, bool use_path) {
    const Q4GdnRoLayer info = layers[blockIdx.y];
    const int bx = (int) blockIdx.x;
    if (bx >= state_blocks) {
        const int conv_heads = 2 * k_heads + n_head;
        const int conv_dim = conv_heads * dim;
        const int cb = bx - state_blocks;
        if (cb >= conv_heads) return;
        const int c = cb * dim + (int) threadIdx.x;
        float* st = info.past + (size_t) c * 3;
        float s0 = st[0], s1 = st[1], s2 = st[2];
        for (int step = 0; step < n_keep; ++step) {
            const int row = use_path ? (int) path.idx[step] : step;
            const float v = info.raw_qkv[(size_t) row * conv_dim + c];
            s0 = s1;
            s1 = s2;
            s2 = v;
        }
        st[0] = s0;
        st[1] = s1;
        st[2] = s2;
        return;
    }
    const int per_head = dim / int(blockDim.x / WARP);
    const int h = bx / per_head, hk = h % k_heads;
    const int j = (bx % per_head) * int(blockDim.x / WARP) + int(threadIdx.x / WARP);
    const int lane = (int) threadIdx.x & (WARP - 1);
    if (j >= dim) return;
    const size_t keys = (size_t) dim * k_heads;
    const size_t d_inner = (size_t) dim * n_head;
    const size_t row_n = 2 * keys + d_inner;
    const size_t mine = ((size_t) h * dim + j) * dim;
    float* col = info.state + mine;
#if defined(__HIPCC__)
    if constexpr (PER == 4 && WARP == 32) {
        float4* col4 = reinterpret_cast<float4*>(col);
        // Coalesced 128-bit temporal load/store: single-slot 62.9 MB GDN state reuses MALL across verify->commit.
        float4 cv = col4[lane];
        for (int step = 0; step < n_keep; ++step) {
            const int row = use_path ? (int) path.idx[step] : step;
            const float* x = info.qkv + (size_t) row * row_n;
            const float4 kv = reinterpret_cast<const float4*>(x + keys + (size_t) hk * (size_t) dim)[lane];
            const float va = x[2 * keys + (size_t) h * (size_t) dim + j];
            const float da = info.alpha[(size_t) row * (size_t) n_head + h];
            const float sa = info.beta[(size_t) row * (size_t) n_head + h];
            float sk = fmaf(da * cv.x, kv.x, fmaf(da * cv.y, kv.y, fmaf(da * cv.z, kv.z, (da * cv.w) * kv.w)));
            sk = warp_sum(sk);
            const float delta = (va - sk) * sa;
            cv = make_float4(fmaf(da, cv.x, kv.x * delta), fmaf(da, cv.y, kv.y * delta),
                             fmaf(da, cv.z, kv.z * delta), fmaf(da, cv.w, kv.w * delta));
        }
        col4[lane] = cv;
        return;
    }
#endif
    float c[PER];
#pragma unroll
    for (int k = 0; k < PER; ++k) c[k] = col[lane + k * WARP];

    for (int step = 0; step < n_keep; ++step) {
        const int row = use_path ? (int) path.idx[step] : step;
        const float* x = info.qkv + (size_t) row * row_n;
        float ka[PER];
#pragma unroll
        for (int k = 0; k < PER; ++k) ka[k] = x[keys + (size_t) hk * dim + lane + k * WARP];
        const float va = x[2 * keys + (size_t) h * dim + j];
        const float da = info.alpha[(size_t) row * n_head + h];
        const float sa = info.beta[(size_t) row * n_head + h];
        float sk = 0.0f;
#pragma unroll
        for (int k = 0; k < PER; ++k) sk = fmaf(da * c[k], ka[k], sk);
        sk = warp_sum(sk);
        const float delta = (va - sk) * sa;
#pragma unroll
        for (int k = 0; k < PER; ++k) c[k] = fmaf(da, c[k], ka[k] * delta);
    }
#pragma unroll
    for (int k = 0; k < PER; ++k) col[lane + k * WARP] = c[k];
}

// Tree-aware read-only fused GDN conv4+SiLU + Q/K L2 norm + alpha/beta gates (B <= 8).
__global__ void __launch_bounds__(128)
q4_gdn_conv_l2_gates_ro_tree_kernel(const float* __restrict__ qkv_gate, const float* __restrict__ beta_alpha,
                                    const float* __restrict__ conv_w, const float* __restrict__ past,
                                    float* __restrict__ ro_raw_qkv, float* __restrict__ qkv_out,
                                    float* __restrict__ alpha_out, float* __restrict__ beta_out,
                                    const float* __restrict__ dt, const float* __restrict__ a,
                                    const PolyTreeSpec* __restrict__ d_tree,
                                    int s_dim, int k_heads, int v_heads, int rows, float eps) {
    pdl_trigger();
    pdl_wait();
    const int conv_heads = 2 * k_heads + v_heads;
    const int b = (int) blockIdx.x;
    const int d = (int) threadIdx.x;

    if (b == conv_heads) {
        const int total = rows * v_heads;
        for (int at = d; at < total; at += (int) blockDim.x) {
            const int t = at / v_heads;
            const int h = at - t * v_heads;
            const float* ba = beta_alpha + (size_t) t * (size_t) (2 * v_heads);
            const float raw_b = ba[h];
            const float raw_a = ba[v_heads + h];
            const float g = raw_a + dt[h];
            alpha_out[at] = expf((g > 20.0f ? g : logf(1.0f + expf(g))) * a[h]);
            beta_out[at] = q4_sigmoid(raw_b);
        }
        return;
    }

    __shared__ float part[4];
    const int conv_dim = conv_heads * s_dim;
    const int d_inner = v_heads * s_dim;
    const size_t qg_stride = (size_t) (conv_dim + d_inner);
    const int c = b * s_dim + d;
    const bool is_q = (b < k_heads);
    const bool is_qk = (b < 2 * k_heads);
    const float q_scale = 1.0f / sqrtf(float(s_dim));

    const float* wc = conv_w + (size_t) c * 4;
    const float w0 = wc[0], w1 = wc[1], w2 = wc[2], w3 = wc[3];
    const float* st = past + (size_t) c * 3;
    const float st0 = st[0], st1 = st[1], st2 = st[2];

    float vr[8];
    for (int t = 0; t < rows; ++t) {
        const float v = qkv_gate[(size_t) t * qg_stride + c];
        vr[t] = v;
        ro_raw_qkv[(size_t) t * conv_dim + c] = v;
    }

    for (int t = 0; t < rows; ++t) {
        const int8_t a0 = d_tree->gdn_anc[t][0];
        const int8_t a1 = d_tree->gdn_anc[t][1];
        const int8_t a2 = d_tree->gdn_anc[t][2];
        const float x0 = (a0 >= 0) ? vr[a0] : (a0 == -3 ? st0 : (a0 == -2 ? st1 : st2));
        const float x1 = (a1 >= 0) ? vr[a1] : (a1 == -2 ? st1 : st2);
        const float x2 = (a2 >= 0) ? vr[a2] : st2;
        const float sum = q4_conv4_dot(x0, w0, x1, w1, x2, w2, vr[t], w3);
        float y = sum * q4_sigmoid(sum);
        if (is_qk) {
            const float ss = block_sum_128(y * y, part);
            y = y / sqrtf(ss + eps);
            if (is_q) y *= q_scale;
        }
        qkv_out[(size_t) t * conv_dim + c] = y;
    }
}

// Tree-aware read-only register-resident GDN state update (B <= 8 pre-order DFS tree).
// Uses 6 KiB static SMEM for thread-private branch checkpoints (up to 3 branching nodes for B<=8; zero barriers!).
template <int PER>
__global__ void __launch_bounds__(128)
q4_gdn_state_reg_ro_tree_kernel(const float* __restrict__ qkv, const float* __restrict__ decay,
                                const float* __restrict__ share, const float* __restrict__ s,
                                float* __restrict__ out, const PolyTreeSpec* __restrict__ d_tree,
                                int dim, int n_head, int k_heads, int rows) {
    pdl_trigger();
    pdl_wait();
    __shared__ float s_branch_c[3][PER][128];
    const int per_head = dim / int(blockDim.x / WARP);
    const int h = (int) blockIdx.x / per_head, hk = h % k_heads;
    const int j = ((int) blockIdx.x % per_head) * int(blockDim.x / WARP) + int(threadIdx.x / WARP);
    const int lane = (int) threadIdx.x & (WARP - 1);
    if (j >= dim) return;
    const size_t keys = (size_t) dim * k_heads;
    const size_t d_inner = (size_t) dim * n_head;
    const size_t row_n = 2 * keys + d_inner;
    const size_t mine = ((size_t) h * dim + j) * dim;
    const float* col = s + mine;
    float c[PER];
#pragma unroll
    for (int k = 0; k < PER; ++k) c[k] = col[lane + k * WARP];

    const bool is_tree = (d_tree != nullptr && !d_tree->is_linear);
    float qa[PER], ka[PER], va = 0.0f, da = 0.0f, sa = 0.0f;
    auto fetch = [&](int row, float* q, float* kk, float& v, float& dc, float& sh) {
        const float* x = qkv + (size_t) row * row_n;
#pragma unroll
        for (int k = 0; k < PER; ++k) {
            q[k] = x[(size_t) hk * dim + lane + k * WARP];
            kk[k] = x[keys + (size_t) hk * dim + lane + k * WARP];
        }
        v = x[2 * keys + (size_t) h * dim + j];
        dc = decay[(size_t) row * n_head + h];
        sh = share[(size_t) row * n_head + h];
    };
    if (rows > 0) fetch(0, qa, ka, va, da, sa);
    for (int row = 0; row < rows; ++row) {
        if (is_tree && row > 0) {
            const int par = (int) d_tree->parent[row];
            if (par != row - 1) {
                const int slot = (int) d_tree->branch_slot[par];
#pragma unroll
                for (int k = 0; k < PER; ++k) c[k] = s_branch_c[slot][k][threadIdx.x];
            }
        }
        float qb[PER], kb[PER], vb = 0.0f, db = 0.0f, sb = 0.0f;
        if (row + 1 < rows) fetch(row + 1, qb, kb, vb, db, sb);
        float sk = 0.0f;
#pragma unroll
        for (int k = 0; k < PER; ++k) sk = fmaf(da * c[k], ka[k], sk);
        sk = warp_sum(sk);
        const float delta = (va - sk) * sa;
        float o = 0.0f;
#pragma unroll
        for (int k = 0; k < PER; ++k) {
            const float nv = fmaf(da, c[k], ka[k] * delta);
            c[k] = nv;
            o = fmaf(nv, qa[k], o);
        }
        o = warp_sum(o);
        if (lane == 0) out[(size_t) row * d_inner + (size_t) h * dim + j] = o;
        if (is_tree) {
            const int bslot = (int) d_tree->branch_slot[row];
            if (bslot >= 0) {
#pragma unroll
                for (int k = 0; k < PER; ++k) s_branch_c[bslot][k][threadIdx.x] = c[k];
            }
        }
#pragma unroll
        for (int k = 0; k < PER; ++k) qa[k] = qb[k], ka[k] = kb[k];
        va = vb;
        da = db;
        sa = sb;
    }
}
#endif

// Fused per-head RMSNorm + strided sigmoid(z) gate + optional Q8_1 quantization directly into out_xq for B.wo.
// Grid: rows * v_heads, Block: s_dim (128 = 4 full warps).
template <bool QUANT>
__global__ void __launch_bounds__(128)
q4_gdn_out_sigmoid_quant_kernel(float* out, const float* qkv_gate,
                                const float* __restrict__ o_norm, QB* out_xq,
                                int s_dim, int v_heads, int conv_dim, float eps) {
    pdl_trigger();
    pdl_wait();
    __shared__ float part[4];
    const int bh = blockIdx.x;
    const int t = bh / v_heads;
    const int h = bh - t * v_heads;
    const int d = threadIdx.x;
    const int d_inner = v_heads * s_dim;
    const size_t qg_stride = (size_t) (conv_dim + d_inner);

    const size_t at = (size_t) bh * s_dim + d;
    const float o = out[at];
    const float os = block_sum_128(o * o, part);
    const float z = qkv_gate[(size_t) t * qg_stride + (size_t) conv_dim + (size_t) h * s_dim + d];
    const float y = o / sqrtf(os / float(s_dim) + eps) * o_norm[d] * q4_sigmoid(z);
    out[at] = y;
    if constexpr (QUANT) {
        QB* q_row = out_xq + (size_t) t * (d_inner >> 5);
        q8_put(q_row, h * s_dim + d, y);
    }
}

#if defined(STRATA_USE_HIP) || defined(__HIPCC__)
// HIP Wave32 1-CTA/head fused GDN state recurrence + output RMSNorm + sigmoid(z) gate + optional Q8_1 quant.
// Grid: (v_heads, n_segs), Block: 256 (8 warps). Requires s_dim == 128, per-seg rows in 1..8, no state snapshots.
// Uses coalesced 128-bit float4 state loads, nontemporal float4 state stores (protects L2/MALL for GEMV weights),
// and pure on-chip LDS handoff (s_out[8][128], 4 KiB) to eliminate q4_gdn_out_sigmoid_quant launch + DRAM round-trip.
// Fused 1-Launch HIP Wave32 GDN Decode (conv4+SiLU+L2 + alpha/beta gates + state recurrence + RMSNorm+SiLU+Q8_1):
// Eliminates q4_gdn_conv_l2_gates(_seqs) launch + qkv_tmp/alpha_tmp/beta_tmp DRAM round-trip (60 -> 30 launches/tok!).
//   SEG_MODE == 0 (C=1): 32 CTAs (1 per value head h), 16-word L2 pair_cnt handshake makes past_qk writeback race-free
//                        with zero spin (CTA hk+16 signals before 12us recurrence, CTA hk writes past_qk at end).
//   SEG_MODE == 1 (C>=2): 16 * n_seq CTAs (1 per (hk, sg) handling h=hk and h=hk+16), ZERO atomics & ZERO extra args!
template <bool QUANT, int SEG_MODE, int MAX_M>
__global__ void __launch_bounds__(256)
q4_hip_gdn_decode_1launch_kernel(const float* __restrict__ qkv_gate, const float* __restrict__ beta_alpha,
                                 const float* __restrict__ conv_w, float* past_single,
                                 const float* __restrict__ dt, const float* __restrict__ a,
                                 float* state_single, const float* __restrict__ o_norm,
                                 const SeqStates seqs_conv, const SeqStates seqs_gdn,
                                 float* __restrict__ out, QB* __restrict__ out_xq,
                                 unsigned* __restrict__ pair_cnt,
                                 int s_dim, int v_heads, int k_heads, int rows_single, float eps) {
    __shared__ float s_q[MAX_M][128];
    __shared__ float s_k[MAX_M][128];
    __shared__ float s_v[MAX_M][128];
    __shared__ float s_out[MAX_M][128];
    __shared__ float s_da[MAX_M];
    __shared__ float s_sa[MAX_M];
    __shared__ float s_part[2][4];

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int half = tid >> 7;
    const int d = tid & 127;
    const int hwarp = (tid >> 5) & 3;

    int r0 = 0;
    int m = rows_single;
    float* past_base = past_single;
    float* st_base = state_single;
    if constexpr (SEG_MODE == 1) {
        const int sg = (int) blockIdx.y;
        r0 = seqs_gdn.first[sg];
        m = seqs_gdn.rows[sg];
        past_base = seqs_conv.state[sg];
        st_base = seqs_gdn.state[sg];
    }
    if (m <= 0) return;

    const int hk = (SEG_MODE == 0) ? ((int) blockIdx.x % k_heads) : (int) blockIdx.x;
    const bool is_hi = (SEG_MODE == 0) && ((int) blockIdx.x >= k_heads);

    const size_t keys = (size_t) 128u * (size_t) k_heads;
    const size_t d_inner = (size_t) 128u * (size_t) v_heads;
    const size_t conv_dim = 2u * keys + d_inner;
    const size_t qg_stride = conv_dim + d_inner;
    const float q_scale = 1.0f / sqrtf(float(s_dim));

    // Step 1: Parallel q[hk] (half==0) + k[hk] (half==1) conv4 + SiLU + L2 norm into LDS.
    const int c_qk = (half * k_heads + hk) * 128 + d;
    const float* wc_qk = conv_w + (size_t) c_qk * 4u;
    const float qw0 = wc_qk[0], qw1 = wc_qk[1], qw2 = wc_qk[2], qw3 = wc_qk[3];
    float* pst_qk = past_base + (size_t) c_qk * 3u;
    float qs0 = pst_qk[0], qs1 = pst_qk[1], qs2 = pst_qk[2];

    for (int lt = 0; lt < m; ++lt) {
        const float v = qkv_gate[(size_t) (r0 + lt) * qg_stride + (size_t) c_qk];
        const float sum = q4_conv4_dot(qs0, qw0, qs1, qw1, qs2, qw2, v, qw3);
        qs0 = qs1;
        qs1 = qs2;
        qs2 = v;
        float y = sum * q4_sigmoid(sum);
        const float ws = warp_sum(y * y);
        if (lane == 0) s_part[half][hwarp] = ws;
        __syncthreads();
        const float ss = s_part[half][0] + s_part[half][1] + s_part[half][2] + s_part[half][3];
        y = y / sqrtf(ss + eps);
        if (half == 0) s_q[lt][d] = y * q_scale;
        else s_k[lt][d] = y;
        if (lt + 1 < m) __syncthreads();
    }
    if constexpr (SEG_MODE == 1) {
        pst_qk[0] = qs0;
        pst_qk[1] = qs1;
        pst_qk[2] = qs2;
    } else if (is_hi) {
        // All threads in CTA hk+k_heads have already consumed pst_qk[0..2] before the __syncthreads() above.
        if (tid == 0) {
            __hip_atomic_store(&pair_cnt[hk], 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        }
    }

    const int n_passes = (SEG_MODE == 0) ? 1 : (v_heads / k_heads);
    const float wn = o_norm[d];

    for (int pass = 0; pass < n_passes; ++pass) {
        const int h = (SEG_MODE == 0) ? (int) blockIdx.x : (hk + pass * k_heads);

        // Step 2: v[h] conv4 + SiLU (half==0) + decay/share gates (half==1, d<m)
        if (half == 0) {
            const int c_v = (2 * k_heads + h) * 128 + d;
            const float* wc_v = conv_w + (size_t) c_v * 4u;
            const float vw0 = wc_v[0], vw1 = wc_v[1], vw2 = wc_v[2], vw3 = wc_v[3];
            float* pst_v = past_base + (size_t) c_v * 3u;
            float vs0 = pst_v[0], vs1 = pst_v[1], vs2 = pst_v[2];
            for (int lt = 0; lt < m; ++lt) {
                const float v = qkv_gate[(size_t) (r0 + lt) * qg_stride + (size_t) c_v];
                const float sum = q4_conv4_dot(vs0, vw0, vs1, vw1, vs2, vw2, v, vw3);
                vs0 = vs1;
                vs1 = vs2;
                vs2 = v;
                s_v[lt][d] = sum * q4_sigmoid(sum);
            }
            pst_v[0] = vs0;
            pst_v[1] = vs1;
            pst_v[2] = vs2;
        } else if (d < m) {
            const float* ba = beta_alpha + (size_t) (r0 + d) * (size_t) (2 * v_heads);
            const float raw_b = ba[h];
            const float raw_a = ba[v_heads + h];
            const float g = raw_a + dt[h];
            s_da[d] = expf((g > 20.0f ? g : logf(1.0f + expf(g))) * a[h]);
            s_sa[d] = q4_sigmoid(raw_b);
        }
        __syncthreads();

        // Step 3: 128x128 float4 state recurrence reading s_q, s_k, s_v, s_da, s_sa directly from LDS.
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__)
        __builtin_amdgcn_s_setprio(3);
#endif
        float* h_state = st_base + (size_t) h * 128u * 128u;
        if (m == 1) {
            const float4 qa = *reinterpret_cast<const float4*>(&s_q[0][lane * 4]);
            const float4 ka = *reinterpret_cast<const float4*>(&s_k[0][lane * 4]);
            const float da = s_da[0];
            const float sa = s_sa[0];
            for (int j = warp; j < 128; j += 16) {
                const int j0 = j;
                const int j1 = j + 8;
                float* col0 = h_state + (size_t) j0 * 128u + (size_t) (lane * 4);
                float* col1 = h_state + (size_t) j1 * 128u + (size_t) (lane * 4);
                const float4 c0 = *reinterpret_cast<const float4*>(col0);
                const float4 c1 = *reinterpret_cast<const float4*>(col1);
                const float va0 = s_v[0][j0];
                const float va1 = s_v[0][j1];

                float sk0 = fmaf(da * c0.x, ka.x, fmaf(da * c0.y, ka.y, fmaf(da * c0.z, ka.z, (da * c0.w) * ka.w)));
                sk0 = warp_sum(sk0);
                const float d0 = (va0 - sk0) * sa;
                const float4 nv0 = make_float4(fmaf(da, c0.x, ka.x * d0), fmaf(da, c0.y, ka.y * d0),
                                               fmaf(da, c0.z, ka.z * d0), fmaf(da, c0.w, ka.w * d0));
                float o0 = fmaf(nv0.x, qa.x, fmaf(nv0.y, qa.y, fmaf(nv0.z, qa.z, nv0.w * qa.w)));
                o0 = warp_sum(o0);
                if (lane == 0) s_out[0][j0] = o0;
                *reinterpret_cast<float4*>(col0) = nv0;

                float sk1 = fmaf(da * c1.x, ka.x, fmaf(da * c1.y, ka.y, fmaf(da * c1.z, ka.z, (da * c1.w) * ka.w)));
                sk1 = warp_sum(sk1);
                const float d1 = (va1 - sk1) * sa;
                const float4 nv1 = make_float4(fmaf(da, c1.x, ka.x * d1), fmaf(da, c1.y, ka.y * d1),
                                               fmaf(da, c1.z, ka.z * d1), fmaf(da, c1.w, ka.w * d1));
                float o1 = fmaf(nv1.x, qa.x, fmaf(nv1.y, qa.y, fmaf(nv1.z, qa.z, nv1.w * qa.w)));
                o1 = warp_sum(o1);
                if (lane == 0) s_out[0][j1] = o1;
                *reinterpret_cast<float4*>(col1) = nv1;
            }
        } else {
            for (int j = warp; j < 128; j += 8) {
                float* col = h_state + (size_t) j * 128u + (size_t) (lane * 4);
                float4 cv = *reinterpret_cast<const float4*>(col);
                for (int lt = 0; lt < m; ++lt) {
                    const float4 qa = *reinterpret_cast<const float4*>(&s_q[lt][lane * 4]);
                    const float4 ka = *reinterpret_cast<const float4*>(&s_k[lt][lane * 4]);
                    const float va = s_v[lt][j];
                    const float da = s_da[lt];
                    const float sa = s_sa[lt];
                    float sk = fmaf(da * cv.x, ka.x, fmaf(da * cv.y, ka.y, fmaf(da * cv.z, ka.z, (da * cv.w) * ka.w)));
                    sk = warp_sum(sk);
                    const float delta = (va - sk) * sa;
                    cv = make_float4(fmaf(da, cv.x, ka.x * delta), fmaf(da, cv.y, ka.y * delta),
                                     fmaf(da, cv.z, ka.z * delta), fmaf(da, cv.w, ka.w * delta));
                    float o = fmaf(cv.x, qa.x, fmaf(cv.y, qa.y, fmaf(cv.z, qa.z, cv.w * qa.w)));
                    o = warp_sum(o);
                    if (lane == 0) s_out[lt][j] = o;
                }
                *reinterpret_cast<float4*>(col) = cv;
            }
        }
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__)
        __builtin_amdgcn_s_setprio(0);
#endif
        __syncthreads();

        // Step 4: RMSNorm + SiLU gate + output + optional Q8_1 quantization.
        for (int lt_base = 0; lt_base < m; lt_base += 2) {
            const int lt = lt_base + half;
            const bool active = (lt < m);
            const float o = active ? s_out[lt][d] : 0.0f;
            const float ws = warp_sum(o * o);
            if (lane == 0) s_part[half][hwarp] = ws;
            __syncthreads();
            if (active) {
                const float os = s_part[half][0] + s_part[half][1] + s_part[half][2] + s_part[half][3];
                const int t = r0 + lt;
                const float z = qkv_gate[(size_t) t * qg_stride + conv_dim + (size_t) h * 128u + (size_t) d];
                const float y = o / sqrtf(os / 128.0f + eps) * wn * q4_sigmoid(z);
                out[((size_t) t * (size_t) v_heads + (size_t) h) * 128u + (size_t) d] = y;
                if constexpr (QUANT) {
                    QB* q_row = out_xq + (size_t) t * (d_inner >> 5);
                    q8_put(q_row, h * 128 + d, y);
                }
            }
            if (lt_base + 2 < m) __syncthreads();
        }
        if (pass + 1 < n_passes) __syncthreads();
    }

    // Step 5 (SEG_MODE == 0, lower head hk only): wait for hk+k_heads (finished reading 11us ago!) and write past_qk.
    if constexpr (SEG_MODE == 0) {
        if (!is_hi) {
            if (tid == 0) {
                while (__hip_atomic_load(&pair_cnt[hk], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) == 0u) {
                    __builtin_amdgcn_s_sleep(1);
                }
                __hip_atomic_store(&pair_cnt[hk], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            }
            __syncthreads();
            pst_qk[0] = qs0;
            pst_qk[1] = qs1;
            pst_qk[2] = qs2;
        }
    }
}

template <bool QUANT, bool RO, int SEG_MODE>
__global__ void __launch_bounds__(256)
q4_gdn_state_out_quant_hip_kernel(const float* __restrict__ qkv, const float* __restrict__ decay,
                                  const float* __restrict__ share, const float* __restrict__ qkv_gate,
                                  const float* __restrict__ o_norm,
                                  float* __restrict__ state_single, const SeqStates seqs_a, const Q4GdnSegs seqs_b,
                                  float* __restrict__ out, QB* __restrict__ out_xq,
                                  int v_heads, int k_heads, int rows_single, float eps) {
    __shared__ float s_out[8][128];
    __shared__ float s_part[2][4];

    const int h = (int) blockIdx.x;
    const int hk = h % k_heads;
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    int r0 = 0;
    int m = rows_single;
    float* st_base = state_single;
    if constexpr (SEG_MODE == 1) {
        const int sg = (int) blockIdx.y;
        r0 = seqs_a.first[sg];
        m = seqs_a.rows[sg];
        st_base = seqs_a.state[sg];
    } else if constexpr (SEG_MODE == 2) {
        const int sg = (int) blockIdx.y;
        r0 = seqs_b.first[sg];
        m = seqs_b.rows[sg];
        st_base = seqs_b.state[sg];
    }
    if (m <= 0) return;

    const size_t keys = (size_t) 128u * (size_t) k_heads;
    const size_t d_inner = (size_t) 128u * (size_t) v_heads;
    const size_t conv_dim = 2 * keys + d_inner;
    const size_t qg_stride = conv_dim + d_inner;

#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__)
    __builtin_amdgcn_s_setprio(3);
#endif

    if (m == 1) {
        const float* x = qkv + (size_t) r0 * conv_dim;
        const float4 qa = *reinterpret_cast<const float4*>(x + (size_t) hk * 128u + (size_t) (lane * 4));
        const float4 ka = *reinterpret_cast<const float4*>(x + keys + (size_t) hk * 128u + (size_t) (lane * 4));
        const float da = decay[(size_t) r0 * (size_t) v_heads + (size_t) h];
        const float sa = share[(size_t) r0 * (size_t) v_heads + (size_t) h];
        const float* v_row = x + 2 * keys + (size_t) h * 128u;
        float* h_state = st_base + (size_t) h * 128u * 128u;
        for (int j = warp; j < 128; j += 16) {
            const int j0 = j;
            const int j1 = j + 8;
            float* col0 = h_state + (size_t) j0 * 128u + (size_t) (lane * 4);
            float* col1 = h_state + (size_t) j1 * 128u + (size_t) (lane * 4);
            const float4 c0 = *reinterpret_cast<const float4*>(col0);
            const float4 c1 = *reinterpret_cast<const float4*>(col1);
            const float va0 = v_row[j0];
            const float va1 = v_row[j1];

            float sk0 = fmaf(da * c0.x, ka.x, fmaf(da * c0.y, ka.y, fmaf(da * c0.z, ka.z, (da * c0.w) * ka.w)));
            sk0 = warp_sum(sk0);
            const float d0 = (va0 - sk0) * sa;
            const float4 nv0 = make_float4(fmaf(da, c0.x, ka.x * d0), fmaf(da, c0.y, ka.y * d0),
                                           fmaf(da, c0.z, ka.z * d0), fmaf(da, c0.w, ka.w * d0));
            float o0 = fmaf(nv0.x, qa.x, fmaf(nv0.y, qa.y, fmaf(nv0.z, qa.z, nv0.w * qa.w)));
            o0 = warp_sum(o0);
            if (lane == 0) s_out[0][j0] = o0;
            if constexpr (!RO) {
                *reinterpret_cast<float4*>(col0) = nv0;
            }

            float sk1 = fmaf(da * c1.x, ka.x, fmaf(da * c1.y, ka.y, fmaf(da * c1.z, ka.z, (da * c1.w) * ka.w)));
            sk1 = warp_sum(sk1);
            const float d1 = (va1 - sk1) * sa;
            const float4 nv1 = make_float4(fmaf(da, c1.x, ka.x * d1), fmaf(da, c1.y, ka.y * d1),
                                           fmaf(da, c1.z, ka.z * d1), fmaf(da, c1.w, ka.w * d1));
            float o1 = fmaf(nv1.x, qa.x, fmaf(nv1.y, qa.y, fmaf(nv1.z, qa.z, nv1.w * qa.w)));
            o1 = warp_sum(o1);
            if (lane == 0) s_out[0][j1] = o1;
            if constexpr (!RO) {
                *reinterpret_cast<float4*>(col1) = nv1;
            }
        }
    } else {
        float* h_state = st_base + (size_t) h * 128u * 128u;
        for (int j = warp; j < 128; j += 8) {
            float* col = h_state + (size_t) j * 128u + (size_t) (lane * 4);
            float4 cv;
#if defined(__HIPCC__)
            if constexpr (RO && SEG_MODE == 2) {
                // Non-temporal streaming read: 503 MB of multi-slot GDN state never reuses in 32 MiB MALL.
                using q4_v4f = float __attribute__((ext_vector_type(4)));
                const q4_v4f v = __builtin_nontemporal_load(reinterpret_cast<const q4_v4f*>(col));
                cv = make_float4(v[0], v[1], v[2], v[3]);
            } else
#endif
            {
                cv = *reinterpret_cast<const float4*>(col);
            }
            for (int lt = 0; lt < m; ++lt) {
                const int row = r0 + lt;
                const float* x = qkv + (size_t) row * conv_dim;
                const float4 qa = *reinterpret_cast<const float4*>(x + (size_t) hk * 128u + (size_t) (lane * 4));
                const float4 ka = *reinterpret_cast<const float4*>(x + keys + (size_t) hk * 128u + (size_t) (lane * 4));
                const float va = x[2 * keys + (size_t) h * 128u + (size_t) j];
                const float da = decay[(size_t) row * (size_t) v_heads + (size_t) h];
                const float sa = share[(size_t) row * (size_t) v_heads + (size_t) h];
                float sk = fmaf(da * cv.x, ka.x, fmaf(da * cv.y, ka.y, fmaf(da * cv.z, ka.z, (da * cv.w) * ka.w)));
                sk = warp_sum(sk);
                const float delta = (va - sk) * sa;
                cv = make_float4(fmaf(da, cv.x, ka.x * delta), fmaf(da, cv.y, ka.y * delta),
                                 fmaf(da, cv.z, ka.z * delta), fmaf(da, cv.w, ka.w * delta));
                float o = fmaf(cv.x, qa.x, fmaf(cv.y, qa.y, fmaf(cv.z, qa.z, cv.w * qa.w)));
                o = warp_sum(o);
                if (lane == 0) s_out[lt][j] = o;
            }
            if constexpr (!RO) {
                *reinterpret_cast<float4*>(col) = cv;
            }
        }
    }
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__)
    __builtin_amdgcn_s_setprio(0);
#endif
    __syncthreads();

    const int half = tid >> 7;
    const int d = tid & 127;
    const int hwarp = (tid >> 5) & 3;
    const float wn = o_norm[d];
    for (int lt_base = 0; lt_base < m; lt_base += 2) {
        const int lt = lt_base + half;
        const bool active = (lt < m);
        const float o = active ? s_out[lt][d] : 0.0f;
        const float ws = warp_sum(o * o);
        if (lane == 0) s_part[half][hwarp] = ws;
        __syncthreads();
        if (active) {
            const float os = s_part[half][0] + s_part[half][1] + s_part[half][2] + s_part[half][3];
            const int t = r0 + lt;
            const float z = qkv_gate[(size_t) t * qg_stride + conv_dim + (size_t) h * 128u + (size_t) d];
            const float y = o / sqrtf(os / 128.0f + eps) * wn * q4_sigmoid(z);
            out[((size_t) t * (size_t) v_heads + (size_t) h) * 128u + (size_t) d] = y;
            if constexpr (QUANT) {
                QB* q_row = out_xq + (size_t) t * (d_inner >> 5);
                q8_put(q_row, h * 128 + d, y);
            }
        }
        if (lt_base + 2 < m) __syncthreads();
    }
}
#endif

// ---- 6. CUDA/HIP Fused MoE & GR Acceleration Kernels ----

__global__ void __launch_bounds__(256)
q4_swiglu_clamp_q8_1_kernel(const float* gate, const float* up,
                            QB* q8, int n, float limit) {
    pdl_trigger();
    pdl_wait();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const size_t idx = (size_t) blockIdx.y * (size_t) n + (size_t) i;
    const float g = fminf(gate[idx], limit);
    const float u = fminf(fmaxf(up[idx], -limit), limit);
    const float h = g / (1.0f + expf(-g)) * u;
    q8_put(q8 + (size_t) blockIdx.y * (size_t) (n >> 5), i, h);
}

// ---- 6B. Fused GR Down(+Inject) + SiLU(/hc) + Q8_1 Quantization ----

template <int MAX_T, bool QUANT>
__device__ __forceinline__ void gr_down_epilogue(float (&acc)[MAX_T], int r, int hc_lr, int hc, int rows,
                                                 float* __restrict__ lo, QB* __restrict__ lo_xq,
                                                 float* __restrict__ inject, unsigned* __restrict__ q8_cnt) {
    // Match native_mmvq's exact reduction order: sum warps 1..3 into warp 0 per lane FIRST, then warp_sum across lanes.
    // This makes Q8_0 and Q6_K down projections bit-for-bit identical to native_mmvq.
    __shared__ float part[3][MAX_T][32];
    __shared__ float s_out[MAX_T];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (warp > 0) {
#pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (t < rows) part[warp - 1][t][lane] = acc[t];
        }
    }
    __syncthreads();

    if (warp == 0) {
#pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (t < rows) {
                float v = acc[t];
                v += part[0][t][lane];
                v += part[1][t][lane];
                v += part[2][t][lane];
                v = warp_sum(v);
                if (lane == 0) s_out[t] = v;
            }
        }
    }
    __syncthreads();

    if (r >= hc_lr) {
        if (tid < rows && inject != nullptr) {
            inject[(size_t) tid * hc + (r - hc_lr)] = s_out[tid];
        }
        return;
    }

    const float inv_hc = 1.0f / float(hc);
    if (tid < rows) {
        const float v = s_out[tid] * inv_hc;
        lo[(size_t) tid * hc_lr + r] = v * q4_sigmoid(v);
    }

    if constexpr (QUANT) {
        __shared__ int is_last;
        __threadfence();
        __syncthreads();
        if (tid == 0) {
            unsigned* c = q8_cnt + (r >> 5);
            is_last = (atomicAdd(c, 1u) == 31u) ? 1 : 0;
            if (is_last) atomicExch(c, 0u);
        }
        __syncthreads();
        if (!is_last) return;
        __threadfence();
        const int g0 = r & ~31;
        for (int t = warp; t < rows; t += 4) {
            const float y = *reinterpret_cast<const volatile float*>(lo + (size_t) t * hc_lr + g0 + lane);
            q8_put(lo_xq + (size_t) t * (hc_lr >> 5), g0 + lane, y);
        }
    }
}

template <int MAX_T, bool PLANES = false>
__device__ __forceinline__ void row_dot(const Q80B* w, int r, const QB* xn_xq,
                                        int hc_dim, int rows, float (&acc)[MAX_T], int n_out = 0) {
    const int tid = threadIdx.x;
    const int nb = hc_dim >> 5;
    const uint8_t* w_bytes = reinterpret_cast<const uint8_t*>(w);
    const Q80B* wrow = w + (size_t) r * nb;
    const uint8_t* wcodes = PLANES ? (w_bytes + (size_t) r * (size_t) hc_dim) : nullptr;
    const uint16_t* wscales = PLANES
        ? (reinterpret_cast<const uint16_t*>(w_bytes + (size_t) n_out * (size_t) hc_dim) + (size_t) r * (size_t) nb)
        : nullptr;

#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__)
    // gfx1151 fast path: 2-block full-128b global_load_b128 load-ahead per thread with wave priority.
    if (nb == 256) {
        using GPtr = const uint8_t __attribute__((address_space(1))) *;
        typedef uint4 gr_u128a2 __attribute__((aligned(2)));
        auto ld16a2 = [](GPtr p) -> uint4 {
            return *(const __attribute__((address_space(1))) gr_u128a2*) p;
        };
        __builtin_amdgcn_s_setprio(3);
        float dw0, dw1;
        uint4 c0a, c0b, c1a, c1b;
        if constexpr (PLANES) {
            dw0 = __half2float(__ushort_as_half(wscales[tid]));
            dw1 = __half2float(__ushort_as_half(wscales[tid + 128]));
            const uint8_t* p0 = wcodes + (size_t) tid * 32u;
            const uint8_t* p1 = p0 + 128u * 32u;
            c0a = *reinterpret_cast<const uint4*>(p0);
            c0b = *reinterpret_cast<const uint4*>(p0 + 16);
            c1a = *reinterpret_cast<const uint4*>(p1);
            c1b = *reinterpret_cast<const uint4*>(p1 + 16);
        } else {
            GPtr p0 = (GPtr) (wrow + tid);
            GPtr p1 = (GPtr) (wrow + tid + 128);
            dw0 = __half2float(*reinterpret_cast<const half __attribute__((address_space(1))) *>(p0));
            c0a = ld16a2(p0 + 2);
            c0b = ld16a2(p0 + 18);
            dw1 = __half2float(*reinterpret_cast<const half __attribute__((address_space(1))) *>(p1));
            c1a = ld16a2(p1 + 2);
            c1b = ld16a2(p1 + 18);
        }
#pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (t < rows) {
                const QB* xb0 = xn_xq + (size_t) t * 256u + tid;
                const QB* xb1 = xb0 + 128;
                uint4 x0a, x0b, x1a, x1b;
                __builtin_memcpy(&x0a, xb0->qs, 16);
                __builtin_memcpy(&x0b, xb0->qs + 16, 16);
                __builtin_memcpy(&x1a, xb1->qs, 16);
                __builtin_memcpy(&x1b, xb1->qs + 16, 16);
                int s0 = STRATA_DP4A((int) c0a.x, (int) x0a.x, 0);
                s0 = STRATA_DP4A((int) c0a.y, (int) x0a.y, s0);
                s0 = STRATA_DP4A((int) c0a.z, (int) x0a.z, s0);
                s0 = STRATA_DP4A((int) c0a.w, (int) x0a.w, s0);
                s0 = STRATA_DP4A((int) c0b.x, (int) x0b.x, s0);
                s0 = STRATA_DP4A((int) c0b.y, (int) x0b.y, s0);
                s0 = STRATA_DP4A((int) c0b.z, (int) x0b.z, s0);
                s0 = STRATA_DP4A((int) c0b.w, (int) x0b.w, s0);
                int s1 = STRATA_DP4A((int) c1a.x, (int) x1a.x, 0);
                s1 = STRATA_DP4A((int) c1a.y, (int) x1a.y, s1);
                s1 = STRATA_DP4A((int) c1a.z, (int) x1a.z, s1);
                s1 = STRATA_DP4A((int) c1a.w, (int) x1a.w, s1);
                s1 = STRATA_DP4A((int) c1b.x, (int) x1b.x, s1);
                s1 = STRATA_DP4A((int) c1b.y, (int) x1b.y, s1);
                s1 = STRATA_DP4A((int) c1b.z, (int) x1b.z, s1);
                s1 = STRATA_DP4A((int) c1b.w, (int) x1b.w, s1);
                acc[t] = fmaf(dw1 * __low2float(xb1->ds), float(s1), dw0 * __low2float(xb0->ds) * float(s0));
            }
        }
        __builtin_amdgcn_s_setprio(0);
        return;
    }
#endif

    const int n_pairs = nb << 2;  // 4 VDR=2 pairs per Q8_0 block (exact small_q8_dot layout)
    for (int p = tid; p < n_pairs; p += 128) {
        const int b = p >> 2;
        const int iqs = (p & 3) << 1;
        int v0, v1;
        float dw;
        if constexpr (PLANES) {
            const int* wc = reinterpret_cast<const int*>(wcodes + (size_t) b * 32u);
            v0 = wc[iqs];
            v1 = wc[iqs + 1];
            dw = __half2float(__ushort_as_half(wscales[b]));
        } else {
            const Q80B* wb = wrow + b;
            v0 = load_int_b2(wb->qs, iqs);
            v1 = load_int_b2(wb->qs, iqs + 1);
            dw = __half2float(wb->d);
        }
#pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (t < rows) {
                const QB* xb = xn_xq + (size_t) t * nb + b;
                const int* xqs = reinterpret_cast<const int*>(xb->qs);
                int sumi = STRATA_DP4A(v0, xqs[iqs], 0);
                sumi = STRATA_DP4A(v1, xqs[iqs + 1], sumi);
                acc[t] += dw * __low2float(xb->ds) * float(sumi);
            }
        }
    }
}


#if !defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_USE_HIP)
// CUDA sm_80+ Split-K INT8 Tensor Core (m16n8k32) Q8_0 GR down(+inject) Stage 1:
// 16 output rows x (8 * NTILES) tokens per CTA, 4 warps = 128 threads, coalesced 4-block double-buffered SMEM staging.
// Writes partial sums to `part[((col * split_k + sk) * n_out) + row]` for deterministic Stage 2 reduce+SiLU+Q8_1.
template <int NTILES>
__global__ void __launch_bounds__(128, 2)
q4_gr_down_q8_mma_splitk_kernel(const Q80B* __restrict__ w, const QB* __restrict__ xn_xq,
                                float* __restrict__ part,
                                int n_out, int hc_dim, int rows, int split_k) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ alignas(16) uint16_t w_s[2][16][4 * 17];
    __shared__ float s_red[4][16][NTILES * 8];

    pdl_wait();

    const int tid = int(threadIdx.x);
    const int wp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int row0 = int(blockIdx.x) * 16;
    const int sk = int(blockIdx.y);
    const int nb = hc_dim >> 5;
    const int chunk_kb = nb / split_k;
    const int k_start = sk * chunk_kb;
    const int k_end = k_start + chunk_kb;

    const int r_ld = tid >> 3;
    const int l8 = tid & 7;
    const int rr_ld = min(row0 + r_ld, n_out - 1);
    auto stage4 = [&](int kb0, int st) {
        const uint16_t* src = reinterpret_cast<const uint16_t*>(w + (size_t) rr_ld * (size_t) nb + (size_t) kb0);
        uint16_t* dst = w_s[st][r_ld];
#pragma unroll
        for (int i = 0; i < 8; ++i) dst[i * 8 + l8] = src[i * 8 + l8];
        if (l8 < 4) dst[64 + l8] = src[64 + l8];
    };

    float acc[NTILES][4];
#pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
        acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
    }

    if (k_start < k_end) {
        stage4(k_start, 0);
        __syncthreads();
    }

    int step = 0;
    for (int kb0 = k_start; kb0 < k_end; kb0 += 4, ++step) {
        const int cur = step & 1;
        const int nxt = cur ^ 1;
        const Q80B* ba = reinterpret_cast<const Q80B*>(w_s[cur][g] + wp * 17);
        const Q80B* bb = reinterpret_cast<const Q80B*>(w_s[cur][g + 8] + wp * 17);
        const uint32_t a0 = uint32_t(load_int_b2(ba->qs, t));
        const uint32_t a2 = uint32_t(load_int_b2(ba->qs, 4 + t));
        const uint32_t a1 = uint32_t(load_int_b2(bb->qs, t));
        const uint32_t a3 = uint32_t(load_int_b2(bb->qs, 4 + t));
        const float da = __half2float(ba->d);
        const float db = __half2float(bb->d);

        if (kb0 + 4 < k_end) stage4(kb0 + 4, nxt);

        const int kbx = kb0 + wp;
#pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
            const int cb = nt * 8;
            const int cg = cb + g;
            const QB* xg = cg < rows ? (xn_xq + (size_t) cg * (size_t) nb + (size_t) kbx) : nullptr;
            const uint32_t b0 = xg ? reinterpret_cast<const uint32_t*>(xg->qs)[t] : 0u;
            const uint32_t b1 = xg ? reinterpret_cast<const uint32_t*>(xg->qs)[4 + t] : 0u;
            int d[4];
            asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
                : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(0));
            const int c0 = min(cb + 2 * t, rows - 1);
            const int c1 = min(cb + 2 * t + 1, rows - 1);
            const float dx0 = __low2float(xn_xq[(size_t) c0 * (size_t) nb + (size_t) kbx].ds);
            const float dx1 = __low2float(xn_xq[(size_t) c1 * (size_t) nb + (size_t) kbx].ds);
            acc[nt][0] = fmaf(da * dx0, float(d[0]), acc[nt][0]);
            acc[nt][1] = fmaf(da * dx1, float(d[1]), acc[nt][1]);
            acc[nt][2] = fmaf(db * dx0, float(d[2]), acc[nt][2]);
            acc[nt][3] = fmaf(db * dx1, float(d[3]), acc[nt][3]);
        }

        if (kb0 + 4 < k_end) __syncthreads();
    }

#pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
        const int cb = nt * 8;
        s_red[wp][g][cb + 2 * t] = acc[nt][0];
        s_red[wp][g][cb + 2 * t + 1] = acc[nt][1];
        s_red[wp][g + 8][cb + 2 * t] = acc[nt][2];
        s_red[wp][g + 8][cb + 2 * t + 1] = acc[nt][3];
    }
    __syncthreads();

    for (int idx = tid; idx < 16 * rows; idx += 128) {
        const int r = idx & 15;
        const int col = idx >> 4;
        const int gr = row0 + r;
        if (gr < n_out) {
            const float s = (s_red[0][r][col] + s_red[1][r][col]) + (s_red[2][r][col] + s_red[3][r][col]);
            part[((size_t) col * (size_t) split_k + (size_t) sk) * (size_t) n_out + (size_t) gr] = s;
        }
    }
    pdl_trigger();
#elif defined(__CUDA_ARCH__)
    __trap();
#else
    (void) w; (void) xn_xq; (void) part; (void) n_out; (void) hc_dim; (void) rows; (void) split_k;
#endif
}
#else
#if defined(__HIP_DEVICE_COMPILE__)
typedef uint4 q4_u128a2 __attribute__((aligned(2)));
__device__ __forceinline__ uint4 q4_ld_g128a2(const uint8_t* p) {
    return *(const __attribute__((address_space(1))) q4_u128a2*) p;
}
__device__ __forceinline__ float q4_ld_f16a2(const uint8_t* p) {
    return __half2float(__ushort_as_half(*(const __attribute__((address_space(1))) uint16_t*) p));
}
#else
__device__ __forceinline__ uint4 q4_ld_g128a2(const uint8_t* p) {
    uint4 v;
    __builtin_memcpy(&v, p, 16);
    return v;
}
__device__ __forceinline__ float q4_ld_f16a2(const uint8_t* p) {
    uint16_t h;
    __builtin_memcpy(&h, p, 2);
    return __half2float(__ushort_as_half(h));
}
#endif
#endif

// Stage 2: deterministic Split-K reduction + SiLU(/hc) + inline Q8_1 quantization of lo (+ inject write).
// 1 warp (32 threads) per 32-row Q8_1 block (plus 1 optional warp for inject rows [hc_lr..hc_lr+hc-1]).
template <bool QUANT>
__global__ void __launch_bounds__(32)
q4_gr_down_reduce_silu_q8_kernel(const float* __restrict__ part,
                                 float* __restrict__ lo, QB* __restrict__ lo_xq,
                                 float* __restrict__ inject,
                                 int n_out, int hc_lr, int hc, int split_k) {
    pdl_trigger();
    pdl_wait();
    const int blk = int(blockIdx.x);
    const int col = int(blockIdx.y);
    const int lane = int(threadIdx.x);
    const int n_lo_blks = hc_lr >> 5;
    const float* pbase = part + (size_t) col * (size_t) split_k * (size_t) n_out;

    if (blk >= n_lo_blks) {
        if (lane < hc && inject != nullptr) {
            const int gr = hc_lr + lane;
            float s = 0.0f;
            for (int sk = 0; sk < split_k; ++sk) s += pbase[(size_t) sk * (size_t) n_out + (size_t) gr];
            inject[(size_t) col * (size_t) hc + (size_t) lane] = s;
        }
        return;
    }

    const int gr = (blk << 5) + lane;
    float s = 0.0f;
    for (int sk = 0; sk < split_k; ++sk) s += pbase[(size_t) sk * (size_t) n_out + (size_t) gr];
    const float v = s * (1.0f / float(hc));
    const float y = v * q4_sigmoid(v);
    lo[(size_t) col * (size_t) hc_lr + (size_t) gr] = y;
    if constexpr (QUANT) {
        q8_put(lo_xq + (size_t) col * (size_t) n_lo_blks, gr, y);
    }
}

template <int MAX_T, bool QUANT, bool PLANES = false>
__global__ void __launch_bounds__(128)
q4_gr_down_q8_kernel(const Q80B* __restrict__ w, const QB* xn_xq,
                     float* lo, QB* lo_xq,
                     float* inject, unsigned* q8_cnt,
                     int n_out, int hc_dim, int hc_lr, int hc, int rows) {
    pdl_trigger();
    pdl_wait();
    const int r = blockIdx.x;
    float acc[MAX_T] = {};
    row_dot<MAX_T, PLANES>(w, r, xn_xq, hc_dim, rows, acc, n_out);
    gr_down_epilogue<MAX_T, QUANT>(acc, r, hc_lr, hc, rows, lo, lo_xq, inject, q8_cnt);
}

template <int MAX_T>
__device__ __forceinline__ void row_dot(const Q6KB* w, int r, const QB* xn_xq,
                                        int hc_dim, int rows, float (&acc)[MAX_T]) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int nb256 = hc_dim >> 8;
    const int nb_q8 = hc_dim >> 5;
    const Q6KB* wrow = w + (size_t) r * nb256;
    const int bq8_offset = 4 * (lane >> 4) + ((lane & 15) >> 3);
    const int scale_offset = 8 * (lane >> 4) + ((lane & 15) >> 2);
    const int vh_shift = 2 * ((lane & 15) >> 3);
    const int q_lane = lane & 7;
    const int qh_i = 8 * (lane >> 4) + q_lane;

    for (int kbx = warp; kbx < nb256; kbx += 4) {
        const Q6KB* wb = wrow + kbx;
        const int vl = load_int_b2(wb->ql, lane);
        const int vh = load_int_b2(wb->qh, qh_i) >> vh_shift;
        const int sc0 = wb->scales[scale_offset];
        const int sc1 = wb->scales[scale_offset + 4];
        const float dw = __half2float(wb->d);
        const int vi0 = sub32_u6x4((vl & 0x0f0f0f0f) | ((vh << 4) & 0x30303030));
        const int vi1 = sub32_u6x4(((vl >> 4) & 0x0f0f0f0f) | (vh & 0x30303030));
        const int b0 = (kbx << 3) + bq8_offset;
        const int b1 = b0 + 2;
#pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (t < rows) {
                const QB* xb0 = xn_xq + (size_t) t * nb_q8 + b0;
                const QB* xb1 = xn_xq + (size_t) t * nb_q8 + b1;
                const int u0 = reinterpret_cast<const int*>(xb0->qs)[q_lane];
                const int u1 = reinterpret_cast<const int*>(xb1->qs)[q_lane];
                const float p0 = __low2float(xb0->ds) * float(STRATA_DP4A(vi0, u0, 0) * sc0);
                const float sumf = fmaf(__low2float(xb1->ds), float(STRATA_DP4A(vi1, u1, 0) * sc1), p0);
                acc[t] += dw * sumf;
            }
        }
    }
}

template <int MAX_T, bool QUANT>
__global__ void __launch_bounds__(128)
q4_gr_down_q6k_kernel(const Q6KB* __restrict__ w, const QB* xn_xq,
                      float* lo, QB* lo_xq,
                      float* inject, unsigned* q8_cnt,
                      int hc_dim, int hc_lr, int hc, int rows) {
    pdl_trigger();
    pdl_wait();
    const int r = blockIdx.x;
    float acc[MAX_T] = {};
    row_dot(w, r, xn_xq, hc_dim, rows, acc);
    gr_down_epilogue<MAX_T, QUANT>(acc, r, hc_lr, hc, rows, lo, lo_xq, inject, q8_cnt);
}

template <int MAX_T, bool QUANT>
__global__ void __launch_bounds__(128)
q4_gr_down_bf16_kernel(const uint16_t* __restrict__ w, const float* xn_f32,
                       float* lo, QB* lo_xq,
                       float* inject, unsigned* q8_cnt,
                       int hc_dim, int hc_lr, int hc, int rows) {
    pdl_trigger();
    pdl_wait();
    const int r = blockIdx.x;
    const int tid = threadIdx.x;
    const int n8 = hc_dim >> 3;
    const uint4* wrow = reinterpret_cast<const uint4*>(w + (size_t) r * hc_dim);
    float acc[MAX_T];
#pragma unroll
    for (int t = 0; t < MAX_T; ++t) acc[t] = 0.0f;

    for (int j = tid; j < n8; j += 128) {
        const uint4 wv = __ldg(wrow + j);
        const float4 wa = make_float4(__uint_as_float(wv.x << 16), __uint_as_float(wv.x & 0xffff0000u),
                                      __uint_as_float(wv.y << 16), __uint_as_float(wv.y & 0xffff0000u));
        const float4 wb = make_float4(__uint_as_float(wv.z << 16), __uint_as_float(wv.z & 0xffff0000u),
                                      __uint_as_float(wv.w << 16), __uint_as_float(wv.w & 0xffff0000u));
#pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (t < rows) {
                const float4* x4 = reinterpret_cast<const float4*>(xn_f32 + (size_t) t * hc_dim + (size_t) j * 8);
                const float4 x0 = x4[0];
                const float4 x1 = x4[1];
                float d = 0.0f;
                d = fmaf(wa.x, x0.x, d); d = fmaf(wa.y, x0.y, d); d = fmaf(wa.z, x0.z, d); d = fmaf(wa.w, x0.w, d);
                d = fmaf(wb.x, x1.x, d); d = fmaf(wb.y, x1.y, d); d = fmaf(wb.z, x1.z, d); d = fmaf(wb.w, x1.w, d);
                acc[t] += d;
            }
        }
    }
    gr_down_epilogue<MAX_T, QUANT>(acc, r, hc_lr, hc, rows, lo, lo_xq, inject, q8_cnt);
}

// Q4_K / Q5_K GR down specializations (matching native_mmvq Q4KTraits/Q5KTraits thread mapping bit-for-bit).
template <int MAX_T>
__device__ __forceinline__ void row_dot(const Q4KB* w, int r, const QB* xn_xq,
                                        int hc_dim, int rows, float (&acc)[MAX_T]) {
    const int tid = threadIdx.x;
    const int nb256 = hc_dim >> 8;
    const int nb_q8 = hc_dim >> 5;
    const Q4KB* wrow = w + (size_t) r * nb256;
    const int bq8_offset = 2 * ((tid & 15) >> 2);
    const int q_lane = tid & 3;

    for (int kbx = (tid >> 4); kbx < nb256; kbx += 8) {
        const Q4KB* wb = wrow + kbx;
        const uint8_t* q4 = wb->qs + 16 * bq8_offset + 4 * q_lane;
        int v[2] = {load_int_b2(q4, 0), load_int_b2(q4, 4)};
        uint16_t aux[2];
        q4_k_scale_min(wb->scales, bq8_offset, aux);
        const uint8_t* sc = reinterpret_cast<const uint8_t*>(aux);
        const uint8_t* m = sc + 2;
        const half2 dm = wb->dm;
        const int b0 = (kbx << 3) + bq8_offset;
#pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (t < rows) {
                int u[4];
                float d8[2];
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const QB* xb = xn_xq + (size_t) t * nb_q8 + b0 + i;
                    d8[i] = __low2float(xb->ds);
                    const int* q8 = reinterpret_cast<const int*>(xb->qs) + q_lane;
                    u[2 * i + 0] = q8[0];
                    u[2 * i + 1] = q8[4];
                }
                acc[t] += q4_vec_dot_q4k_impl(v, u, sc, m, dm, d8);
            }
        }
    }
}

template <int MAX_T, bool QUANT>
__global__ void __launch_bounds__(128)
q4_gr_down_q4k_kernel(const Q4KB* __restrict__ w, const QB* xn_xq_,
                      float* lo_, QB* lo_xq_,
                      float* inject_, unsigned* q8_cnt_,
                      int hc_dim, int hc_lr, int hc, int rows) {
    pdl_trigger();
    pdl_wait();
    const QB* STRATA_PDL_RESTRICT xn_xq = xn_xq_;
    float* __restrict__ lo = lo_;
    QB* __restrict__ lo_xq = lo_xq_;
    float* __restrict__ inject = inject_;
    unsigned* __restrict__ q8_cnt = q8_cnt_;
    const int r = blockIdx.x;
    float acc[MAX_T] = {};
    row_dot(w, r, xn_xq, hc_dim, rows, acc);
    gr_down_epilogue<MAX_T, QUANT>(acc, r, hc_lr, hc, rows, lo, lo_xq, inject, q8_cnt);
}

template <int MAX_T>
__device__ __forceinline__ void row_dot(const Q5KB* w, int r, const QB* xn_xq,
                                        int hc_dim, int rows, float (&acc)[MAX_T]) {
    const int tid = threadIdx.x;
    const int nb256 = hc_dim >> 8;
    const int nb_q8 = hc_dim >> 5;
    const Q5KB* wrow = w + (size_t) r * nb256;
    const int bq8_offset = 2 * ((tid & 15) >> 2);
    const int q_lane = tid & 3;

    for (int kbx = (tid >> 4); kbx < nb256; kbx += 8) {
        const Q5KB* wb = wrow + kbx;
        const uint8_t* ql = wb->qs + 16 * bq8_offset + 4 * q_lane;
        const uint8_t* qh = wb->qh + 4 * q_lane;
        int vl[2] = {load_int_b2(ql, 0), load_int_b2(ql, 4)};
        int vh[2] = {load_int_b2(qh, 0) >> bq8_offset, load_int_b2(qh, 4) >> bq8_offset};
        uint16_t aux[2];
        q4_k_scale_min(wb->scales, bq8_offset, aux);
        const uint8_t* sc = reinterpret_cast<const uint8_t*>(aux);
        const uint8_t* m = sc + 2;
        const half2 dm = wb->dm;
        const int b0 = (kbx << 3) + bq8_offset;
#pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (t < rows) {
                int u[4];
                float d8[2];
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const QB* xb = xn_xq + (size_t) t * nb_q8 + b0 + i;
                    d8[i] = __low2float(xb->ds);
                    const int* q8 = reinterpret_cast<const int*>(xb->qs) + q_lane;
                    u[2 * i + 0] = q8[0];
                    u[2 * i + 1] = q8[4];
                }
                acc[t] += q4_vec_dot_q5k_impl(vl, vh, u, sc, m, dm, d8);
            }
        }
    }
}

template <int MAX_T, bool QUANT>
__global__ void __launch_bounds__(128)
q4_gr_down_q5k_kernel(const Q5KB* __restrict__ w, const QB* xn_xq_,
                      float* lo_, QB* lo_xq_,
                      float* inject_, unsigned* q8_cnt_,
                      int hc_dim, int hc_lr, int hc, int rows) {
    pdl_trigger();
    pdl_wait();
    const QB* STRATA_PDL_RESTRICT xn_xq = xn_xq_;
    float* __restrict__ lo = lo_;
    QB* __restrict__ lo_xq = lo_xq_;
    float* __restrict__ inject = inject_;
    unsigned* __restrict__ q8_cnt = q8_cnt_;
    const int r = blockIdx.x;
    float acc[MAX_T] = {};
    row_dot(w, r, xn_xq, hc_dim, rows, acc);
    gr_down_epilogue<MAX_T, QUANT>(acc, r, hc_lr, hc, rows, lo, lo_xq, inject, q8_cnt);
}

#if !defined(STRATA_HIP_GFX906)
// Each block owns a compact vocabulary row. Only the source row changes. Keep the
// four-warp MMVQ partial sums and reduction order for every activation column.
template <typename W, int COLS>
__global__ void indexed_quant_head(const W* w, const int32_t* ids, const QB* xq, float* y,
                                   int width, int count, int cols) {
    const int row = blockIdx.x;
    float acc[COLS] = {};
    if constexpr (std::is_same_v<W, Q6KB>) {
        if (width == 2048 && cols == COLS) row_dot(w, ids[row], xq, 2048, COLS, acc);
        else row_dot(w, ids[row], xq, width, cols, acc);
    } else {
        row_dot(w, ids[row], xq, width, cols, acc);
    }
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    __shared__ float partial[3][COLS][32];
    if (warp) {
#pragma unroll
        for (int t = 0; t < COLS; ++t) partial[warp - 1][t][lane] = acc[t];
    }
    __syncthreads();
    if (warp == 0) {
#pragma unroll
        for (int t = 0; t < COLS; ++t) {
            if (t < cols) {
#pragma unroll
                for (int k = 0; k < 3; ++k) acc[t] += partial[k][t][lane];
                const float dot = warp_sum(acc[t]);
                if (lane == 0) y[(size_t)t * count + row] = dot;
            }
        }
    }
}

template <typename W>
void indexed_quant(const W* w, const int32_t* ids, const QB* xq, float* y, int width, int count,
                   int cols, cudaStream_t stream) {
    if (cols == 1) indexed_quant_head<W, 1><<<count, 128, 0, stream>>>(w, ids, xq, y, width, count, cols);
    else if (cols == 2) indexed_quant_head<W, 2><<<count, 128, 0, stream>>>(w, ids, xq, y, width, count, cols);
    else if (cols <= 4) indexed_quant_head<W, 4><<<count, 128, 0, stream>>>(w, ids, xq, y, width, count, cols);
    else indexed_quant_head<W, 8><<<count, 128, 0, stream>>>(w, ids, xq, y, width, count, cols);
}
#endif

// Fence-free PDL Q8_1 quantizer for GR down's small L2-resident lo [rows, hc_lr] (eliminates double __threadfence() + atomicAdd).
__global__ void __launch_bounds__(256)
q4_gr_quant_lo_pdl_kernel(const float* lo_, QB* lo_xq_, int hc_lr) {
    pdl_trigger();
    pdl_wait();
    const float* STRATA_PDL_RESTRICT lo = lo_;
    QB* __restrict__ lo_xq = lo_xq_;
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= hc_lr) return;
    const int t = blockIdx.y;
    const float y = lo[(size_t) t * (size_t) hc_lr + (size_t) k];
    q8_put(lo_xq + (size_t) t * (size_t) (hc_lr >> 5), k, y);
}

// ---- 6C. Fused GR Up GEMV + Sigmoid Gate + Stream Mean + Q8_1 Quantization ----
// Each block owns 4 consecutive columns (1 warp/column -> n_embd/4 = 512 blocks, saturating 114-SM 4090 D & 170-SM 5090).
// When QUANT is enabled, every 8 blocks (32 columns = 1 Q8_1 block) synchronize via one self-resetting atomic counter.

template <bool QUANT>
__device__ __forceinline__ void gr_up_quant_tail(float* __restrict__ mixed, QB* __restrict__ mixed_xq,
                                                 unsigned* __restrict__ q8_cnt, int d0, int n_embd, int rows) {
    if constexpr (QUANT) {
        const int tid = threadIdx.x;
        const int warp = tid >> 5;
        const int lane = tid & 31;
        __shared__ int is_last;
        __threadfence();
        __syncthreads();
        if (tid == 0) {
            unsigned* c = q8_cnt + (blockIdx.x >> 3);
            is_last = (atomicAdd(c, 1u) == 7u) ? 1 : 0;
            if (is_last) atomicExch(c, 0u);
        }
        __syncthreads();
        if (!is_last) return;
        __threadfence();
        const int g0 = d0 & ~31;
        for (int t = warp; t < rows; t += 4) {
            const float y = *reinterpret_cast<const volatile float*>(mixed + (size_t) t * n_embd + g0 + lane);
            q8_put(mixed_xq + (size_t) t * (n_embd >> 5), g0 + lane, y);
        }
    }
}

#if !defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_USE_HIP)
// Tensor Core (m16n8k32 INT8) Q6_K GR up-projection + sigmoid gate + stream mean for rows=1..16 (sm_80+).
// NTILES=1 handles rows 1..8 (128 threads, 16 rows/CTA); NTILES=2 handles rows 9..16 (2 N-tiles in one weight read).
// When QUANT is true (used by 32-row CTA wrapper below), fuses Q8_1 quantization directly with zero extra launch.
template <int NTILES>
__global__ void __launch_bounds__(128, 2)
q4_gr_up_q6k_mma_nt_kernel(const Q6KB* __restrict__ w_up, const QB* __restrict__ lo_xq,
                           const float* __restrict__ xn, float* __restrict__ mixed,
                           int n_embd, int hc, int hc_lr, int rows) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ alignas(16) uint8_t w_smem[2][16][216];
    __shared__ float smem[4][16][NTILES * 8];

    pdl_trigger();
    pdl_wait();

    const int tid = int(threadIdx.x);
    const int wp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int hs = wp;
    const int half = hs >> 1;
    const int sub = hs & 1;
    const int bq8_0 = 4 * half + sub;
    const int ql_w0 = 8 * hs + t, ql_w1 = 8 * hs + 4 + t;
    const int qh_w0 = 8 * half + t, qh_w1 = 8 * half + 4 + t;
    const int vh_shift = 2 * sub;
    const int sc_base = 8 * half + 2 * sub;

    const int d0 = int(blockIdx.x) * 16;
    const int nb256 = hc_lr >> 8;
    const int nb_q8 = hc_lr >> 5;

    const int r_ld = tid >> 3;
    const int l8 = tid & 7;
    auto stage_block = [&](int c, int kbx, int stage) {
        const size_t wrow = (size_t) c * (size_t) n_embd + (size_t) (d0 + r_ld);
        const uint16_t* src16 = reinterpret_cast<const uint16_t*>(w_up + wrow * (size_t) nb256 + kbx);
        uint16_t* dst16 = reinterpret_cast<uint16_t*>(w_smem[stage][r_ld]);
#pragma unroll
        for (int i = 0; i < 13; ++i) dst16[i * 8 + l8] = src16[i * 8 + l8];
        if (l8 == 0) dst16[104] = src16[104];
    };

    const int total_steps = hc * nb256;
    if (total_steps > 0) {
        stage_block(0, 0, 0);
        __syncthreads();
    }

    const int er = tid & 15;
    const int ec0 = tid >> 4;
    float mix_reg[NTILES];
#pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) mix_reg[nt] = 0.0f;

    int step = 0;
    for (int c = 0; c < hc; ++c) {
        float acc[NTILES][4];
#pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
            acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
        }
        for (int kbx = 0; kbx < nb256; ++kbx, ++step) {
            const int cur = step & 1;
            const int nxt = cur ^ 1;
            const Q6KB* ba = reinterpret_cast<const Q6KB*>(w_smem[cur][g]);
            const Q6KB* bb = reinterpret_cast<const Q6KB*>(w_smem[cur][g + 8]);
            const int vl_a0 = reinterpret_cast<const int*>(ba->ql)[ql_w0];
            const int vl_a1 = reinterpret_cast<const int*>(ba->ql)[ql_w1];
            const int vh_a0 = reinterpret_cast<const int*>(ba->qh)[qh_w0] >> vh_shift;
            const int vh_a1 = reinterpret_cast<const int*>(ba->qh)[qh_w1] >> vh_shift;
            const int vl_b0 = reinterpret_cast<const int*>(bb->ql)[ql_w0];
            const int vl_b1 = reinterpret_cast<const int*>(bb->ql)[ql_w1];
            const int vh_b0 = reinterpret_cast<const int*>(bb->qh)[qh_w0] >> vh_shift;
            const int vh_b1 = reinterpret_cast<const int*>(bb->qh)[qh_w1] >> vh_shift;

            const uint32_t a0_0 = uint32_t(__vsubss4((vl_a0 & 0x0f0f0f0f) | int((uint32_t(vh_a0) << 4) & 0x30303030u), 0x20202020));
            const uint32_t a2_0 = uint32_t(__vsubss4((vl_a1 & 0x0f0f0f0f) | int((uint32_t(vh_a1) << 4) & 0x30303030u), 0x20202020));
            const uint32_t a1_0 = uint32_t(__vsubss4((vl_b0 & 0x0f0f0f0f) | int((uint32_t(vh_b0) << 4) & 0x30303030u), 0x20202020));
            const uint32_t a3_0 = uint32_t(__vsubss4((vl_b1 & 0x0f0f0f0f) | int((uint32_t(vh_b1) << 4) & 0x30303030u), 0x20202020));

            const uint32_t a0_1 = uint32_t(__vsubss4(((vl_a0 >> 4) & 0x0f0f0f0f) | (vh_a0 & 0x30303030), 0x20202020));
            const uint32_t a2_1 = uint32_t(__vsubss4(((vl_a1 >> 4) & 0x0f0f0f0f) | (vh_a1 & 0x30303030), 0x20202020));
            const uint32_t a1_1 = uint32_t(__vsubss4(((vl_b0 >> 4) & 0x0f0f0f0f) | (vh_b0 & 0x30303030), 0x20202020));
            const uint32_t a3_1 = uint32_t(__vsubss4(((vl_b1 >> 4) & 0x0f0f0f0f) | (vh_b1 & 0x30303030), 0x20202020));

            const float da = __half2float(ba->d);
            const float db = __half2float(bb->d);
            const int sc0_a_lo = ba->scales[sc_base + 0], sc0_a_hi = ba->scales[sc_base + 1];
            const int sc1_a_lo = ba->scales[sc_base + 4], sc1_a_hi = ba->scales[sc_base + 5];
            const int sc0_b_lo = bb->scales[sc_base + 0], sc0_b_hi = bb->scales[sc_base + 1];
            const int sc1_b_lo = bb->scales[sc_base + 4], sc1_b_hi = bb->scales[sc_base + 5];

            if (step + 1 < total_steps) {
                const int nc = (kbx + 1 < nb256) ? c : (c + 1);
                const int nkbx = (kbx + 1 < nb256) ? (kbx + 1) : 0;
                stage_block(nc, nkbx, nxt);
            }

            const int x_blk0 = kbx * 8 + bq8_0;
#pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                const int cb = nt * 8;
                const int cg = cb + g;
                const QB* xg0 = cg < rows ? lo_xq + (size_t) cg * nb_q8 + x_blk0 : nullptr;
                const QB* xg1 = xg0 ? xg0 + 2 : nullptr;
                const uint32_t b0_0 = xg0 ? uint32_t(reinterpret_cast<const int*>(xg0->qs)[t]) : 0u;
                const uint32_t b1_0 = xg0 ? uint32_t(reinterpret_cast<const int*>(xg0->qs)[4 + t]) : 0u;
                const uint32_t b0_1 = xg1 ? uint32_t(reinterpret_cast<const int*>(xg1->qs)[t]) : 0u;
                const uint32_t b1_1 = xg1 ? uint32_t(reinterpret_cast<const int*>(xg1->qs)[4 + t]) : 0u;

                int d0_lo[4], d0_hi[4], d1_lo[4], d1_hi[4];
                asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
                    : "=r"(d0_lo[0]), "=r"(d0_lo[1]), "=r"(d0_lo[2]), "=r"(d0_lo[3])
                    : "r"(a0_0), "r"(a1_0), "r"(0u), "r"(0u), "r"(b0_0), "r"(b1_0), "r"(0));
                asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
                    : "=r"(d0_hi[0]), "=r"(d0_hi[1]), "=r"(d0_hi[2]), "=r"(d0_hi[3])
                    : "r"(0u), "r"(0u), "r"(a2_0), "r"(a3_0), "r"(b0_0), "r"(b1_0), "r"(0));
                asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
                    : "=r"(d1_lo[0]), "=r"(d1_lo[1]), "=r"(d1_lo[2]), "=r"(d1_lo[3])
                    : "r"(a0_1), "r"(a1_1), "r"(0u), "r"(0u), "r"(b0_1), "r"(b1_1), "r"(0));
                asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
                    : "=r"(d1_hi[0]), "=r"(d1_hi[1]), "=r"(d1_hi[2]), "=r"(d1_hi[3])
                    : "r"(0u), "r"(0u), "r"(a2_1), "r"(a3_1), "r"(b0_1), "r"(b1_1), "r"(0));

                const int c0_idx = min(cb + 2 * t, rows - 1);
                const int c1_idx = min(cb + 2 * t + 1, rows - 1);
                const QB* xc0 = lo_xq + (size_t) c0_idx * nb_q8 + x_blk0;
                const QB* xc1 = lo_xq + (size_t) c1_idx * nb_q8 + x_blk0;
                const float d8_0_c0 = __low2float(xc0[0].ds), d8_1_c0 = __low2float(xc0[2].ds);
                const float d8_0_c1 = __low2float(xc1[0].ds), d8_1_c1 = __low2float(xc1[2].ds);

                acc[nt][0] += da * (d8_0_c0 * float(d0_lo[0] * sc0_a_lo + d0_hi[0] * sc0_a_hi) +
                                    d8_1_c0 * float(d1_lo[0] * sc1_a_lo + d1_hi[0] * sc1_a_hi));
                acc[nt][1] += da * (d8_0_c1 * float(d0_lo[1] * sc0_a_lo + d0_hi[1] * sc0_a_hi) +
                                    d8_1_c1 * float(d1_lo[1] * sc1_a_lo + d1_hi[1] * sc1_a_hi));
                acc[nt][2] += db * (d8_0_c0 * float(d0_lo[2] * sc0_b_lo + d0_hi[2] * sc0_b_hi) +
                                    d8_1_c0 * float(d1_lo[2] * sc1_b_lo + d1_hi[2] * sc1_b_hi));
                acc[nt][3] += db * (d8_0_c1 * float(d0_lo[3] * sc0_b_lo + d0_hi[3] * sc0_b_hi) +
                                    d8_1_c1 * float(d1_lo[3] * sc1_b_lo + d1_hi[3] * sc1_b_hi));
            }

            if (kbx + 1 < nb256) __syncthreads();
        }
#pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
            const int cb = nt * 8;
            smem[wp][g][cb + 2 * t] = acc[nt][0];
            smem[wp][g][cb + 2 * t + 1] = acc[nt][1];
            smem[wp][g + 8][cb + 2 * t] = acc[nt][2];
            smem[wp][g + 8][cb + 2 * t + 1] = acc[nt][3];
        }
        __syncthreads();
#pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
            const int ec = nt * 8 + ec0;
            if (ec < rows) {
                const float gv = (smem[0][er][ec] + smem[1][er][ec]) + (smem[2][er][ec] + smem[3][er][ec]);
                const float xv = xn[((size_t) ec * hc + c) * n_embd + (size_t) (d0 + er)];
                mix_reg[nt] = fmaf(xv, q4_sigmoid(gv), mix_reg[nt]);
            }
        }
        if (c + 1 < hc) __syncthreads();
    }

#pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
        const int ec = nt * 8 + ec0;
        if (ec < rows) {
            mixed[(size_t) ec * n_embd + (size_t) (d0 + er)] = mix_reg[nt] * (1.0f / float(hc));
        }
    }
#elif defined(__CUDA_ARCH__)
    __trap();
#else
    (void) w_up; (void) lo_xq; (void) xn; (void) mixed;
    (void) n_embd; (void) hc; (void) hc_lr; (void) rows;
#endif
}
#endif

template <int MAX_T, bool QUANT>
__global__ void __launch_bounds__(128)
q4_gr_up_q6k_kernel(const Q6KB* __restrict__ w_up, const QB* lo_xq,
                    const float* xn, float* mixed, QB* mixed_xq,
                    unsigned* q8_cnt, int n_embd, int hc, int hc_lr, int rows) {
    pdl_trigger();
    pdl_wait();
    __shared__ int s_u[MAX_T][16 * 8];
    __shared__ float s_d8[MAX_T][16];

    const int d0 = blockIdx.x << 2;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int d = d0 + warp;
    const int nb_q8 = hc_lr >> 5;
    const int nb256 = hc_lr >> 8;

    const int total_u = rows * nb_q8 * 8;
    for (int i = tid; i < total_u; i += 128) {
        const int u_per = nb_q8 * 8;
        const int t = i / u_per;
        const int rem = i - t * u_per;
        const int b = rem >> 3;
        const int q = rem & 7;
        const QB* xb = lo_xq + (size_t) t * nb_q8 + b;
        s_u[t][rem] = reinterpret_cast<const int*>(xb->qs)[q];
        if (q == 0) s_d8[t][b] = __low2float(xb->ds);
    }
    __syncthreads();

    const int bq8_offset = 4 * (lane >> 4) + ((lane & 15) >> 3);
    const int scale_offset = 8 * (lane >> 4) + ((lane & 15) >> 2);
    const int vh_shift = 2 * ((lane & 15) >> 3);
    const int q_lane = lane & 7;
    const int qh_i = 8 * (lane >> 4) + q_lane;

    float mix_lane = 0.0f;
    for (int c = 0; c < hc; ++c) {
        const size_t wrow = (size_t) c * n_embd + (size_t) d;
        float acc[MAX_T];
#pragma unroll
        for (int t = 0; t < MAX_T; ++t) acc[t] = 0.0f;
        for (int kbx = 0; kbx < nb256; ++kbx) {
            const Q6KB* wb = w_up + wrow * nb256 + kbx;
            const int vl = load_int_b2(wb->ql, lane);
            const int vh = load_int_b2(wb->qh, qh_i) >> vh_shift;
            const int sc0 = wb->scales[scale_offset];
            const int sc1 = wb->scales[scale_offset + 4];
            const float dw = __half2float(wb->d);
            const int vi0 = sub32_u6x4((vl & 0x0f0f0f0f) | ((vh << 4) & 0x30303030));
            const int vi1 = sub32_u6x4(((vl >> 4) & 0x0f0f0f0f) | (vh & 0x30303030));
            const int b0 = (kbx << 3) + bq8_offset;
            const int b1 = b0 + 2;
#pragma unroll
            for (int t = 0; t < MAX_T; ++t) {
                if (t < rows) {
                    const int u0 = s_u[t][(b0 << 3) + q_lane];
                    const int u1 = s_u[t][(b1 << 3) + q_lane];
                    const float p0 = s_d8[t][b0] * float(STRATA_DP4A(vi0, u0, 0) * sc0);
                    const float sumf = fmaf(s_d8[t][b1], float(STRATA_DP4A(vi1, u1, 0) * sc1), p0);
                    acc[t] += dw * sumf;
                }
            }
        }
        float g_mine = 0.0f;
#pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (t < rows) {
                const float gt = warp_sum(acc[t]);
                if (lane == t) g_mine = gt;
            }
        }
        if (lane < rows) {
            const float xv = xn[((size_t) lane * hc + c) * n_embd + (size_t) d];
            mix_lane = fmaf(xv, q4_sigmoid(g_mine), mix_lane);
        }
    }
    if (lane < rows) {
        mixed[(size_t) lane * n_embd + (size_t) d] = mix_lane * (1.0f / float(hc));
    }
    gr_up_quant_tail<QUANT>(mixed, mixed_xq, q8_cnt, d0, n_embd, rows);
}

// Stage lo into SMEM Q8_1 (s_u, s_d8) either from pre-quantized lo_xq or by quantizing lo_f32 inline
// (0-ULP identical to q8_put, eliminating the standalone q4_gr_quant_lo_pdl kernel launch).
template <int MAX_T, int N_WARPS>
__device__ __forceinline__ void gr_fast_stage_lo(const QB* __restrict__ lo_xq, const float* __restrict__ lo_f32,
                                                 int (&s_u)[MAX_T][16 * 8], float (&s_d8)[MAX_T][16],
                                                 int hc_lr, int rows, int tid, int warp, int lane) {
    const int nb_q8 = hc_lr >> 5;
    if (lo_xq != nullptr) {
        const int total_u = rows * nb_q8 * 8;
        const int u_per = nb_q8 * 8;
        for (int i = tid; i < total_u; i += N_WARPS * 32) {
            const int t = i / u_per;
            const int rem = i - t * u_per;
            const int b = rem >> 3;
            const int q = rem & 7;
            const QB* xb = lo_xq + (size_t) t * nb_q8 + b;
            s_u[t][rem] = reinterpret_cast<const int*>(xb->qs)[q];
            if (q == 0) s_d8[t][b] = __low2float(xb->ds);
        }
    } else {
        const int total_b = rows * nb_q8;
        for (int blk = warp; blk < total_b; blk += N_WARPS) {
            const int t = blk / nb_q8;
            const int b = blk - t * nb_q8;
            const float xi = lo_f32[(size_t) t * hc_lr + (b << 5) + lane];
            const float amax = warp_max(fabsf(xi));
            const float d = strata::kernels::q8_1_finite(strata::kernels::q81_div(amax, 127.0f));
            const int8_t q = strata::kernels::q8_1_quant(xi, d, amax);
            reinterpret_cast<int8_t*>(s_u[t])[(b << 5) + lane] = q;
            if (lane == 0) s_d8[t][b] = __half2float(__float2half(d));
        }
    }
}

template <int MAX_T, bool QUANT>
__global__ void __launch_bounds__(128)
q4_gr_up_q8_kernel(const Q80B* __restrict__ w_up, const QB* lo_xq, const float* lo_f32,
                   const float* xn, float* mixed, QB* mixed_xq,
                   unsigned* q8_cnt, int n_embd, int hc, int hc_lr, int rows) {
    pdl_trigger();
    pdl_wait();
    __shared__ int s_u[MAX_T][16 * 8];
    __shared__ float s_d8[MAX_T][16];

    const int d0 = blockIdx.x << 2;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int d = d0 + warp;
    const int nb_q8 = hc_lr >> 5;
    const int n_pairs = nb_q8 << 2;

#if defined(__HIPCC__) || defined(STRATA_USE_HIP)
    // Qwen4 fast path (hc==4, hc_lr==256): zero SMEM / zero __syncthreads(), direct register lo_xq load,
    // and 4-way unrolled weight prefetch across c=0..3 to hide LPDDR5X latency (0-ULP identical).
    if (lo_xq != nullptr && hc == 4 && hc_lr == 256) {
        const int b = lane >> 2;
        const int iqs = (lane & 3) << 1;
        int u0[MAX_T], u1[MAX_T];
        float d8[MAX_T];
#pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (t < rows) {
                const QB* xb = lo_xq + (size_t) t * 8 + b;
                const int* xqs = reinterpret_cast<const int*>(xb->qs);
                u0[t] = xqs[iqs];
                u1[t] = xqs[iqs + 1];
                d8[t] = __low2float(xb->ds);
            }
        }
        int v0[4], v1[4];
        float dw[4];
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const Q80B* wb = w_up + ((size_t) c * n_embd + (size_t) d) * 8 + b;
            v0[c] = load_int_b2(wb->qs, iqs);
            v1[c] = load_int_b2(wb->qs, iqs + 1);
            dw[c] = __half2float(wb->d);
        }
        float xv[4];
        if (lane < rows) {
#pragma unroll
            for (int c = 0; c < 4; ++c) xv[c] = xn[((size_t) lane * 4 + c) * n_embd + (size_t) d];
        }
        float mix_lane = 0.0f;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            float g_mine = 0.0f;
#pragma unroll
            for (int t = 0; t < MAX_T; ++t) {
                if (t < rows) {
                    int sumi = STRATA_DP4A(v0[c], u0[t], 0);
                    sumi = STRATA_DP4A(v1[c], u1[t], sumi);
                    const float gt = warp_sum(dw[c] * d8[t] * float(sumi));
                    if (lane == t) g_mine = gt;
                }
            }
            if (lane < rows) mix_lane = fmaf(xv[c], q4_sigmoid(g_mine), mix_lane);
        }
        if (lane < rows) mixed[(size_t) lane * n_embd + (size_t) d] = mix_lane * 0.25f;
        gr_up_quant_tail<QUANT>(mixed, mixed_xq, q8_cnt, d0, n_embd, rows);
        return;
    }
#endif

    gr_fast_stage_lo<MAX_T, 4>(lo_xq, lo_f32, s_u, s_d8, hc_lr, rows, tid, warp, lane);
    __syncthreads();

    float mix_lane = 0.0f;
    for (int c = 0; c < hc; ++c) {
        const Q80B* wrow = w_up + ((size_t) c * n_embd + (size_t) d) * nb_q8;
        float acc[MAX_T];
#pragma unroll
        for (int t = 0; t < MAX_T; ++t) acc[t] = 0.0f;
        for (int p = lane; p < n_pairs; p += 32) {
            const int b = p >> 2;
            const int iqs = (p & 3) << 1;
            const Q80B* wb = wrow + b;
            const int v0 = load_int_b2(wb->qs, iqs);
            const int v1 = load_int_b2(wb->qs, iqs + 1);
            const float dw = __half2float(wb->d);
            const int base = (b << 3) + iqs;
#pragma unroll
            for (int t = 0; t < MAX_T; ++t) {
                if (t < rows) {
                    int sumi = STRATA_DP4A(v0, s_u[t][base], 0);
                    sumi = STRATA_DP4A(v1, s_u[t][base + 1], sumi);
                    acc[t] += dw * s_d8[t][b] * float(sumi);
                }
            }
        }
        float g_mine = 0.0f;
#pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (t < rows) {
                const float gt = warp_sum(acc[t]);
                if (lane == t) g_mine = gt;
            }
        }
        if (lane < rows) {
            const float xv = xn[((size_t) lane * hc + c) * n_embd + (size_t) d];
            mix_lane = fmaf(xv, q4_sigmoid(g_mine), mix_lane);
        }
    }
    if (lane < rows) {
        mixed[(size_t) lane * n_embd + (size_t) d] = mix_lane * (1.0f / float(hc));
    }
    gr_up_quant_tail<QUANT>(mixed, mixed_xq, q8_cnt, d0, n_embd, rows);
}

template <int MAX_T, bool QUANT>
__global__ void __launch_bounds__(128)
q4_gr_up_bf16_kernel(const uint16_t* __restrict__ w_up, const float* lo_f32,
                     const float* xn, float* mixed, QB* mixed_xq,
                     unsigned* q8_cnt, int n_embd, int hc, int hc_lr, int rows) {
    pdl_trigger();
    pdl_wait();
    __shared__ __align__(16) float s_lo[MAX_T][512];

    const int d0 = blockIdx.x << 2;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int d = d0 + warp;
    const int n8 = hc_lr >> 3;

    const int total = rows * hc_lr;
    for (int i = tid; i < total; i += 128) {
        const int t = i / hc_lr;
        const int k = i - t * hc_lr;
        s_lo[t][k] = lo_f32[i];
    }
    __syncthreads();

    float mix_lane = 0.0f;
    for (int c = 0; c < hc; ++c) {
        const uint4* wrow = reinterpret_cast<const uint4*>(w_up + ((size_t) c * n_embd + (size_t) d) * hc_lr);
        float acc[MAX_T];
#pragma unroll
        for (int t = 0; t < MAX_T; ++t) acc[t] = 0.0f;
        for (int j = lane; j < n8; j += 32) {
            const uint4 wv = __ldg(wrow + j);
            const float4 wa = make_float4(__uint_as_float(wv.x << 16), __uint_as_float(wv.x & 0xffff0000u),
                                          __uint_as_float(wv.y << 16), __uint_as_float(wv.y & 0xffff0000u));
            const float4 wb = make_float4(__uint_as_float(wv.z << 16), __uint_as_float(wv.z & 0xffff0000u),
                                          __uint_as_float(wv.w << 16), __uint_as_float(wv.w & 0xffff0000u));
#pragma unroll
            for (int t = 0; t < MAX_T; ++t) {
                if (t < rows) {
                    const float4* x4 = reinterpret_cast<const float4*>(&s_lo[t][j * 8]);
                    const float4 x0 = x4[0], x1 = x4[1];
                    float dp = 0.0f;
                    dp = fmaf(wa.x, x0.x, dp); dp = fmaf(wa.y, x0.y, dp); dp = fmaf(wa.z, x0.z, dp); dp = fmaf(wa.w, x0.w, dp);
                    dp = fmaf(wb.x, x1.x, dp); dp = fmaf(wb.y, x1.y, dp); dp = fmaf(wb.z, x1.z, dp); dp = fmaf(wb.w, x1.w, dp);
                    acc[t] += dp;
                }
            }
        }
        float g_mine = 0.0f;
#pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (t < rows) {
                const float gt = warp_sum(acc[t]);
                if (lane == t) g_mine = gt;
            }
        }
        if (lane < rows) {
            const float xv = xn[((size_t) lane * hc + c) * n_embd + (size_t) d];
            mix_lane = fmaf(xv, q4_sigmoid(g_mine), mix_lane);
        }
    }
    if (lane < rows) {
        mixed[(size_t) lane * n_embd + (size_t) d] = mix_lane * (1.0f / float(hc));
    }
    gr_up_quant_tail<QUANT>(mixed, mixed_xq, q8_cnt, d0, n_embd, rows);
}

// ---- 6C-Fast. Fence-Free 32-Column Single-Launch GR Up (STRATA_POLY_GR_FAST=1) ----
// Each CTA owns an entire 32-column Q8_1 block (512 threads = 16 warps), staging lo once and quantizing mixed directly
// from shared memory with ZERO __threadfence(), ZERO global atomicAdd, and ZERO volatile DRAM readback.

template <int MAX_T, bool QUANT>
__global__ void __launch_bounds__(512)
q4_gr_up_q6k_fast_kernel(const Q6KB* __restrict__ w_up, const QB* lo_xq_,
                         const float* xn_, float* mixed_, QB* mixed_xq_,
                         int n_embd, int hc, int hc_lr, int rows) {
    pdl_trigger();
    pdl_wait();
    const QB* STRATA_PDL_RESTRICT lo_xq = lo_xq_;
    const float* STRATA_PDL_RESTRICT xn = xn_;
    float* __restrict__ mixed = mixed_;
    QB* __restrict__ mixed_xq = mixed_xq_;
    __shared__ int s_u[MAX_T][16 * 8];
    __shared__ float s_d8[MAX_T][16];
    __shared__ float s_mix[MAX_T][32];

    const int d0 = blockIdx.x << 5;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int nb_q8 = hc_lr >> 5;
    const int nb256 = hc_lr >> 8;

    const int total_u = rows * nb_q8 * 8;
    for (int i = tid; i < total_u; i += 512) {
        const int u_per = nb_q8 * 8;
        const int t = i / u_per;
        const int rem = i - t * u_per;
        const int b = rem >> 3;
        const int q = rem & 7;
        const QB* xb = lo_xq + (size_t) t * nb_q8 + b;
        s_u[t][rem] = reinterpret_cast<const int*>(xb->qs)[q];
        if (q == 0) s_d8[t][b] = __low2float(xb->ds);
    }
    __syncthreads();

    const int bq8_offset = 4 * (lane >> 4) + ((lane & 15) >> 3);
    const int scale_offset = 8 * (lane >> 4) + ((lane & 15) >> 2);
    const int vh_shift = 2 * ((lane & 15) >> 3);
    const int q_lane = lane & 7;
    const int qh_i = 8 * (lane >> 4) + q_lane;

#pragma unroll
    for (int q = 0; q < 2; ++q) {
        const int col = warp * 2 + q;
        const int d = d0 + col;
        float mix_lane = 0.0f;
        for (int c = 0; c < hc; ++c) {
            const size_t wrow = (size_t) c * n_embd + (size_t) d;
            float acc[MAX_T];
#pragma unroll
            for (int t = 0; t < MAX_T; ++t) acc[t] = 0.0f;
            for (int kbx = 0; kbx < nb256; ++kbx) {
                const Q6KB* wb = w_up + wrow * nb256 + kbx;
                const int vl = load_int_b2(wb->ql, lane);
                const int vh = load_int_b2(wb->qh, qh_i) >> vh_shift;
                const int sc0 = wb->scales[scale_offset];
                const int sc1 = wb->scales[scale_offset + 4];
                const float dw = __half2float(wb->d);
                const int vi0 = sub32_u6x4((vl & 0x0f0f0f0f) | ((vh << 4) & 0x30303030));
                const int vi1 = sub32_u6x4(((vl >> 4) & 0x0f0f0f0f) | (vh & 0x30303030));
                const int b0 = (kbx << 3) + bq8_offset;
                const int b1 = b0 + 2;
#pragma unroll
                for (int t = 0; t < MAX_T; ++t) {
                    if (t < rows) {
                        const int u0 = s_u[t][(b0 << 3) + q_lane];
                        const int u1 = s_u[t][(b1 << 3) + q_lane];
                        const float p0 = s_d8[t][b0] * float(STRATA_DP4A(vi0, u0, 0) * sc0);
                        const float sumf = fmaf(s_d8[t][b1], float(STRATA_DP4A(vi1, u1, 0) * sc1), p0);
                        acc[t] += dw * sumf;
                    }
                }
            }
            float g_mine = 0.0f;
#pragma unroll
            for (int t = 0; t < MAX_T; ++t) {
                if (t < rows) {
                    const float gt = warp_sum(acc[t]);
                    if (lane == t) g_mine = gt;
                }
            }
            if (lane < rows) {
                const float xv = xn[((size_t) lane * hc + c) * n_embd + (size_t) d];
                mix_lane = fmaf(xv, q4_sigmoid(g_mine), mix_lane);
            }
        }
        if (lane < rows) {
            const float mv = mix_lane * (1.0f / float(hc));
            mixed[(size_t) lane * n_embd + (size_t) d] = mv;
            if constexpr (QUANT) s_mix[lane][col] = mv;
        }
    }
    if constexpr (QUANT) {
        __syncthreads();
        if (warp < rows) {
            q8_put(mixed_xq + (size_t) warp * (n_embd >> 5), d0 + lane, s_mix[warp][lane]);
        }
    }
}

#if defined(__HIPCC__) || defined(STRATA_USE_HIP)
// gfx1151 Wave32 1-block-per-lane GR Up+Gate+Mean+Q8_1 (hc==4, hc_lr==256):
//   - Grid = (n_embd / 32, n_tok_tiles), Block = 256 threads (8 waves, 4 cols/wave = 32 cols/CTA -> inline mixed_xq!).
//   - Conflict-free SoA uint4 LDS (s_x0/s_x1) replaces 8 bank-conflicted scalar loads with 2 ds_load_b128.
//   - Splitting rows > 4 across blockIdx.y balances all 40 CUs (128+ CTAs) while w_up (2.23 MB) hits hot in MALL.
template <int MAX_T, bool QUANT, bool PLANES = false>
__global__ void __launch_bounds__(256)
q4_gr_up_q8_w32_fast_kernel(const Q80B* __restrict__ w_up, const QB* lo_xq, const float* lo_f32,
                            const float* xn, float* mixed, QB* mixed_xq,
                            int n_embd, int rows) {
    __shared__ alignas(16) uint4 s_x0[MAX_T][8];
    __shared__ alignas(16) uint4 s_x1[MAX_T][8];
    __shared__ float s_d8[MAX_T][8];
    __shared__ float s_mix[MAX_T][32];

    const int d0 = blockIdx.x << 5;
    const int t_off = int(blockIdx.y) * MAX_T;
    const int nt = min(MAX_T, rows - t_off);
    if (nt <= 0) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    if (lo_xq != nullptr) {
        const int total_b = nt * 8;
        for (int blk = tid; blk < total_b; blk += 256) {
            const int t = blk >> 3;
            const int b = blk & 7;
            const QB* xb = lo_xq + (size_t) (t_off + t) * 8u + b;
            uint4 x0, x1;
            __builtin_memcpy(&x0, xb->qs, 16);
            __builtin_memcpy(&x1, xb->qs + 16, 16);
            s_x0[t][b] = x0;
            s_x1[t][b] = x1;
            s_d8[t][b] = __low2float(xb->ds);
        }
    } else {
        const int total_b = nt * 8;
        for (int blk = warp; blk < total_b; blk += 8) {
            const int t = blk >> 3;
            const int b = blk & 7;
            const float xi = lo_f32[(size_t) (t_off + t) * 256u + (b << 5) + lane];
            const float amax = warp_max(fabsf(xi));
            const float d = strata::kernels::q8_1_finite(strata::kernels::q81_div(amax, 127.0f));
            const int8_t q = strata::kernels::q8_1_quant(xi, d, amax);
            if (lane < 16) reinterpret_cast<int8_t*>(&s_x0[t][b])[lane] = q;
            else reinterpret_cast<int8_t*>(&s_x1[t][b])[lane - 16] = q;
            if (lane == 0) s_d8[t][b] = __half2float(__float2half(d));
        }
    }
    __syncthreads();

#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__)
    __builtin_amdgcn_s_setprio(3);
#endif
    // Coalesced stream-major mapping: all 32 lanes read 4 consecutive rows (1,088 contiguous bytes)
    // of each stream c=0..3 instead of 4 disjoint 557 KB-strided addresses per load instruction.
    const int r_in_w = lane >> 3;  // 0..3 column within wave
    const int b = lane & 7;        // 0..7 Q8_0 block within hc_lr=256
    const int col = warp * 4 + r_in_w;
    const int d = d0 + col;

    float dws[4];
    uint4 ca0s[4], ca1s[4];
    if constexpr (PLANES) {
        const uint8_t* w_bytes = reinterpret_cast<const uint8_t*>(w_up);
        const uint16_t* w_sc = reinterpret_cast<const uint16_t*>(w_bytes + (size_t) 4u * (size_t) n_embd * 256u);
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const size_t rc = (size_t) c * (size_t) n_embd + (size_t) d;
            dws[c] = __half2float(__ushort_as_half(w_sc[rc * 8u + (size_t) b]));
            const uint8_t* pi = w_bytes + rc * 256u + (size_t) b * 32u;
            ca0s[c] = *reinterpret_cast<const uint4*>(pi);
            ca1s[c] = *reinterpret_cast<const uint4*>(pi + 16);
        }
    } else {
        const size_t stream_stride = (size_t) n_embd * 8u * sizeof(Q80B);
        const uint8_t* p0 = reinterpret_cast<const uint8_t*>(w_up + (size_t) d * 8u + (size_t) b);
        const uint8_t* p1 = p0 + stream_stride;
        const uint8_t* p2 = p1 + stream_stride;
        const uint8_t* p3 = p2 + stream_stride;
        dws[0] = q4_ld_f16a2(p0); dws[1] = q4_ld_f16a2(p1); dws[2] = q4_ld_f16a2(p2); dws[3] = q4_ld_f16a2(p3);
        ca0s[0] = q4_ld_g128a2(p0 + 2); ca0s[1] = q4_ld_g128a2(p1 + 2); ca0s[2] = q4_ld_g128a2(p2 + 2); ca0s[3] = q4_ld_g128a2(p3 + 2);
        ca1s[0] = q4_ld_g128a2(p0 + 18); ca1s[1] = q4_ld_g128a2(p1 + 18); ca1s[2] = q4_ld_g128a2(p2 + 18); ca1s[3] = q4_ld_g128a2(p3 + 18);
    }

    auto gr_up_t = [&](int t) {
        const uint4 x0 = s_x0[t][b];
        const uint4 x1 = s_x1[t][b];
        const float d8 = s_d8[t][b];
        const int tg = t_off + t;
        float vs[4];
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const uint4 ca0 = ca0s[c];
            const uint4 ca1 = ca1s[c];
            int sa = STRATA_DP4A((int) ca0.x, (int) x0.x, 0);
            sa = STRATA_DP4A((int) ca0.y, (int) x0.y, sa);
            sa = STRATA_DP4A((int) ca0.z, (int) x0.z, sa);
            sa = STRATA_DP4A((int) ca0.w, (int) x0.w, sa);
            sa = STRATA_DP4A((int) ca1.x, (int) x1.x, sa);
            sa = STRATA_DP4A((int) ca1.y, (int) x1.y, sa);
            sa = STRATA_DP4A((int) ca1.z, (int) x1.z, sa);
            sa = STRATA_DP4A((int) ca1.w, (int) x1.w, sa);
            float fa = dws[c] * d8 * float(sa);
            fa += q4_xor_lane_f(fa, 1); fa += q4_xor_lane_f(fa, 2); fa += q4_xor_lane_f(fa, 4);
            vs[c] = (b == 0) ? (xn[((size_t) tg * 4u + (size_t) c) * (size_t) n_embd + (size_t) d] * q4_sigmoid(fa)) : 0.0f;
        }
        if (b == 0) {
            const float mv = ((vs[0] + vs[1]) + (vs[2] + vs[3])) * 0.25f;
            mixed[(size_t) tg * (size_t) n_embd + (size_t) d] = mv;
            if constexpr (QUANT) {
                s_mix[t][col] = mv;
            }
        }
    };
    if constexpr (MAX_T <= 2) {
#pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (t < nt) gr_up_t(t);
        }
    } else {
#if defined(__HIPCC__)
#pragma unroll 1
#endif
        for (int t = 0; t < nt; ++t) gr_up_t(t);
    }
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__)
    __builtin_amdgcn_s_setprio(0);
#endif
    if constexpr (QUANT) {
        __syncthreads();
        if (warp < nt) {
            q8_put(mixed_xq + (size_t) (t_off + warp) * (n_embd >> 5), d0 + lane, s_mix[warp][lane]);
        }
    }
}

// 128-CTA wave-balanced variant (16 cols/CTA, 128 threads = 4 warps) for rows <= 4 on 40-CU gfx1151:
// eliminates the 64-CTA 40% wave-2 tail waste (128 CTAs = 3.2 CTAs/CU vs 1.6 CTAs/CU) with 4-row overlapped
// weight loads and 2-CTA self-resetting GL2-coherent Q8_1 quantization via q8_cnt[d0 >> 5].
template <int MAX_T, bool QUANT, bool PLANES = false>
__global__ void __launch_bounds__(128)
q4_gr_up_q8_w32_fast16_kernel(const Q80B* __restrict__ w_up, const QB* lo_xq, const float* lo_f32,
                              const float* xn, float* mixed, QB* mixed_xq,
                              unsigned* __restrict__ q8_cnt, int n_embd, int rows) {
    __shared__ alignas(16) uint4 s_x0[MAX_T][8];
    __shared__ alignas(16) uint4 s_x1[MAX_T][8];
    __shared__ float s_d8[MAX_T][8];
    __shared__ bool s_last_pair;

    const int d0 = blockIdx.x << 4;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    if (lo_xq != nullptr) {
        const int total_b = rows * 8;
        for (int blk = tid; blk < total_b; blk += 128) {
            const int t = blk >> 3;
            const int b = blk & 7;
            const QB* xb = lo_xq + (size_t) t * 8u + b;
            uint4 x0, x1;
            __builtin_memcpy(&x0, xb->qs, 16);
            __builtin_memcpy(&x1, xb->qs + 16, 16);
            s_x0[t][b] = x0;
            s_x1[t][b] = x1;
            s_d8[t][b] = __low2float(xb->ds);
        }
    } else {
        const int total_b = rows * 8;
        for (int blk = warp; blk < total_b; blk += 4) {
            const int t = blk >> 3;
            const int b = blk & 7;
            const float xi = lo_f32[(size_t) t * 256u + (b << 5) + lane];
            const float amax = warp_max(fabsf(xi));
            const float d = strata::kernels::q8_1_finite(strata::kernels::q81_div(amax, 127.0f));
            const int8_t q = strata::kernels::q8_1_quant(xi, d, amax);
            if (lane < 16) reinterpret_cast<int8_t*>(&s_x0[t][b])[lane] = q;
            else reinterpret_cast<int8_t*>(&s_x1[t][b])[lane - 16] = q;
            if (lane == 0) s_d8[t][b] = __half2float(__float2half(d));
        }
    }
    __syncthreads();

#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__)
    __builtin_amdgcn_s_setprio(3);
#endif
    const int c = lane >> 3;
    const int b = lane & 7;
    const int col0 = warp * 4;
    const int d_base = d0 + col0;
    float dws[4];
    uint4 ca0s[4], ca1s[4];
    if constexpr (PLANES) {
        const uint8_t* w_bytes = reinterpret_cast<const uint8_t*>(w_up);
        const uint16_t* w_sc = reinterpret_cast<const uint16_t*>(w_bytes + (size_t) 4u * (size_t) n_embd * 256u);
        const size_t r0 = (size_t) c * (size_t) n_embd + (size_t) d_base;
        const uint8_t* p0 = w_bytes + r0 * 256u + (size_t) b * 32u;
        const uint16_t* sc0 = w_sc + r0 * 8u + (size_t) b;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            dws[i] = __half2float(__ushort_as_half(sc0[(size_t) i * 8u]));
            const uint8_t* pi = p0 + (size_t) i * 256u;
            ca0s[i] = *reinterpret_cast<const uint4*>(pi);
            ca1s[i] = *reinterpret_cast<const uint4*>(pi + 16);
        }
    } else {
        const size_t base0 = ((size_t) c * (size_t) n_embd + (size_t) d_base) * 8u + (size_t) b;
        const uint8_t* p0 = reinterpret_cast<const uint8_t*>(w_up + base0);
        const uint8_t* p1 = p0 + 8u * sizeof(Q80B);
        const uint8_t* p2 = p0 + 16u * sizeof(Q80B);
        const uint8_t* p3 = p0 + 24u * sizeof(Q80B);
        dws[0] = q4_ld_f16a2(p0); dws[1] = q4_ld_f16a2(p1); dws[2] = q4_ld_f16a2(p2); dws[3] = q4_ld_f16a2(p3);
        ca0s[0] = q4_ld_g128a2(p0 + 2); ca0s[1] = q4_ld_g128a2(p1 + 2); ca0s[2] = q4_ld_g128a2(p2 + 2); ca0s[3] = q4_ld_g128a2(p3 + 2);
        ca1s[0] = q4_ld_g128a2(p0 + 18); ca1s[1] = q4_ld_g128a2(p1 + 18); ca1s[2] = q4_ld_g128a2(p2 + 18); ca1s[3] = q4_ld_g128a2(p3 + 18);
    }

#pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int da = d_base + p * 2;
        const int db = da + 1;
        const float dwa = dws[p * 2];
        const uint4 ca0 = ca0s[p * 2];
        const uint4 ca1 = ca1s[p * 2];
        const float dwb = dws[p * 2 + 1];
        const uint4 cb0 = ca0s[p * 2 + 1];
        const uint4 cb1 = ca1s[p * 2 + 1];
#pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (t < rows) {
                const uint4 x0 = s_x0[t][b];
                const uint4 x1 = s_x1[t][b];
                const float d8 = s_d8[t][b];
                int sa = STRATA_DP4A((int) ca0.x, (int) x0.x, 0);
                sa = STRATA_DP4A((int) ca0.y, (int) x0.y, sa);
                sa = STRATA_DP4A((int) ca0.z, (int) x0.z, sa);
                sa = STRATA_DP4A((int) ca0.w, (int) x0.w, sa);
                sa = STRATA_DP4A((int) ca1.x, (int) x1.x, sa);
                sa = STRATA_DP4A((int) ca1.y, (int) x1.y, sa);
                sa = STRATA_DP4A((int) ca1.z, (int) x1.z, sa);
                sa = STRATA_DP4A((int) ca1.w, (int) x1.w, sa);
                int sb = STRATA_DP4A((int) cb0.x, (int) x0.x, 0);
                sb = STRATA_DP4A((int) cb0.y, (int) x0.y, sb);
                sb = STRATA_DP4A((int) cb0.z, (int) x0.z, sb);
                sb = STRATA_DP4A((int) cb0.w, (int) x0.w, sb);
                sb = STRATA_DP4A((int) cb1.x, (int) x1.x, sb);
                sb = STRATA_DP4A((int) cb1.y, (int) x1.y, sb);
                sb = STRATA_DP4A((int) cb1.z, (int) x1.z, sb);
                sb = STRATA_DP4A((int) cb1.w, (int) x1.w, sb);

                float fa = dwa * d8 * float(sa);
                float fb = dwb * d8 * float(sb);
                fa += q4_xor_lane_f(fa, 1); fa += q4_xor_lane_f(fa, 2); fa += q4_xor_lane_f(fa, 4);
                fb += q4_xor_lane_f(fb, 1); fb += q4_xor_lane_f(fb, 2); fb += q4_xor_lane_f(fb, 4);

                const size_t x_off = ((size_t) t * 4u + (size_t) c) * (size_t) n_embd + (size_t) da;
                float va = (b == 0) ? (xn[x_off] * q4_sigmoid(fa)) : 0.0f;
                float vb = (b == 0) ? (xn[x_off + 1] * q4_sigmoid(fb)) : 0.0f;
                va += q4_xor_lane_f(va, 8); va += q4_xor_lane_f(va, 16);
                vb += q4_xor_lane_f(vb, 8); vb += q4_xor_lane_f(vb, 16);
                if (lane == 0) {
                    mixed[(size_t) t * (size_t) n_embd + (size_t) da] = va * 0.25f;
                    mixed[(size_t) t * (size_t) n_embd + (size_t) db] = vb * 0.25f;
                }
            }
        }
    }
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__)
    __builtin_amdgcn_s_setprio(0);
#endif
    if constexpr (QUANT) {
        __threadfence();
        __syncthreads();
        if (tid == 0) {
            const int blk = d0 >> 5;
            const unsigned old = atomicAdd(&q8_cnt[blk], 1u);
            s_last_pair = (old == 1u);
            if (old == 1u) atomicExch(&q8_cnt[blk], 0u);
        }
        __syncthreads();
        if (!s_last_pair) return;
        __threadfence();
        if (warp < rows) {
            const int blk_col = (d0 & ~31) + lane;
            const float v = *reinterpret_cast<const volatile float*>(
                &mixed[(size_t) warp * (size_t) n_embd + (size_t) blk_col]);
            q8_put(mixed_xq + (size_t) warp * (n_embd >> 5), blk_col, v);
        }
    }
}

template <int MAX_T, bool PLANES = false>
void launch_gr_up_q8_w32_fast(const void* w_up, const void* lo_xq, const float* lo_f32,
                              const float* xn, float* mixed, void* mixed_xq, unsigned* q8_cnt,
                              int blocks32, int n_embd, int rows, void* stream, int y_tiles = 1) {
    // Keep 32-col CTA (pure on-chip LDS Q8_1 quant, zero inter-CTA L0 coherence risk on RDNA3).
    (void) q8_cnt;
    if (mixed_xq)
        launch_pdl(q4_gr_up_q8_w32_fast_kernel<MAX_T, true, PLANES>, dim3((unsigned) blocks32, (unsigned) y_tiles), dim3(256),
                   0, cs(stream), (const Q80B*) w_up, (const QB*) lo_xq, lo_f32, xn, mixed, (QB*) mixed_xq, n_embd,
                   rows);
    else
        launch_pdl(q4_gr_up_q8_w32_fast_kernel<MAX_T, false, PLANES>, dim3((unsigned) blocks32, (unsigned) y_tiles), dim3(256),
                   0, cs(stream), (const Q80B*) w_up, (const QB*) lo_xq, lo_f32, xn, mixed, (QB*) nullptr, n_embd,
                   rows);
}
#endif

template <int MAX_T, bool QUANT>
__global__ void __launch_bounds__(512)
q4_gr_up_q8_fast_kernel(const Q80B* __restrict__ w_up, const QB* lo_xq_,
                        const float* xn_, float* mixed_, QB* mixed_xq_,
                        int n_embd, int hc, int hc_lr, int rows) {
    pdl_trigger();
    pdl_wait();
    const QB* STRATA_PDL_RESTRICT lo_xq = lo_xq_;
    const float* STRATA_PDL_RESTRICT xn = xn_;
    float* __restrict__ mixed = mixed_;
    QB* __restrict__ mixed_xq = mixed_xq_;
    __shared__ int s_u[MAX_T][16 * 8];
    __shared__ float s_d8[MAX_T][16];
    __shared__ float s_mix[MAX_T][32];

    const int d0 = blockIdx.x << 5;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int nb_q8 = hc_lr >> 5;
    const int n_pairs = nb_q8 << 2;

    const int total_u = rows * nb_q8 * 8;
    for (int i = tid; i < total_u; i += 512) {
        const int u_per = nb_q8 * 8;
        const int t = i / u_per;
        const int rem = i - t * u_per;
        const int b = rem >> 3;
        const int q = rem & 7;
        const QB* xb = lo_xq + (size_t) t * nb_q8 + b;
        s_u[t][rem] = reinterpret_cast<const int*>(xb->qs)[q];
        if (q == 0) s_d8[t][b] = __low2float(xb->ds);
    }
    __syncthreads();

#pragma unroll
    for (int q = 0; q < 2; ++q) {
        const int col = warp * 2 + q;
        const int d = d0 + col;
        float mix_lane = 0.0f;
        for (int c = 0; c < hc; ++c) {
            const Q80B* wrow = w_up + ((size_t) c * n_embd + (size_t) d) * nb_q8;
            float acc[MAX_T];
#pragma unroll
            for (int t = 0; t < MAX_T; ++t) acc[t] = 0.0f;
            for (int p = lane; p < n_pairs; p += 32) {
                const int b = p >> 2;
                const int iqs = (p & 3) << 1;
                const Q80B* wb = wrow + b;
                const int v0 = load_int_b2(wb->qs, iqs);
                const int v1 = load_int_b2(wb->qs, iqs + 1);
                const float dw = __half2float(wb->d);
                const int base = (b << 3) + iqs;
#pragma unroll
                for (int t = 0; t < MAX_T; ++t) {
                    if (t < rows) {
                        int sumi = STRATA_DP4A(v0, s_u[t][base], 0);
                        sumi = STRATA_DP4A(v1, s_u[t][base + 1], sumi);
                        acc[t] += dw * s_d8[t][b] * float(sumi);
                    }
                }
            }
            float g_mine = 0.0f;
#pragma unroll
            for (int t = 0; t < MAX_T; ++t) {
                if (t < rows) {
                    const float gt = warp_sum(acc[t]);
                    if (lane == t) g_mine = gt;
                }
            }
            if (lane < rows) {
                const float xv = xn[((size_t) lane * hc + c) * n_embd + (size_t) d];
                mix_lane = fmaf(xv, q4_sigmoid(g_mine), mix_lane);
            }
        }
        if (lane < rows) {
            const float mv = mix_lane * (1.0f / float(hc));
            mixed[(size_t) lane * n_embd + (size_t) d] = mv;
            if constexpr (QUANT) s_mix[lane][col] = mv;
        }
    }
    if constexpr (QUANT) {
        __syncthreads();
        if (warp < rows) {
            q8_put(mixed_xq + (size_t) warp * (n_embd >> 5), d0 + lane, s_mix[warp][lane]);
        }
    }
}

// Q4_K / Q5_K fence-free 32-column GR up: 32 half-warps of 16 lanes compute all 32 columns in a single pass with 100% active lanes!
template <int MAX_T, bool QUANT>
__global__ void __launch_bounds__(512)
q4_gr_up_q4k_fast_kernel(const Q4KB* __restrict__ w_up, const QB* lo_xq_,
                         const float* xn_, float* mixed_, QB* mixed_xq_,
                         int n_embd, int hc, int hc_lr, int rows) {
    pdl_trigger();
    pdl_wait();
    const QB* STRATA_PDL_RESTRICT lo_xq = lo_xq_;
    const float* STRATA_PDL_RESTRICT xn = xn_;
    float* __restrict__ mixed = mixed_;
    QB* __restrict__ mixed_xq = mixed_xq_;
    __shared__ int s_u[MAX_T][16 * 8];
    __shared__ float s_d8[MAX_T][16];
    __shared__ float s_mix[MAX_T][32];

    const int d0 = blockIdx.x << 5;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int col = tid >> 4;   // 0..31
    const int sl = tid & 15;    // 0..15 within half-warp
    const int d = d0 + col;
    const int nb_q8 = hc_lr >> 5;
    const int nb256 = hc_lr >> 8;

    const int total_u = rows * nb_q8 * 8;
    for (int i = tid; i < total_u; i += 512) {
        const int u_per = nb_q8 * 8;
        const int t = i / u_per;
        const int rem = i - t * u_per;
        const int b = rem >> 3;
        const int q = rem & 7;
        const QB* xb = lo_xq + (size_t) t * nb_q8 + b;
        s_u[t][rem] = reinterpret_cast<const int*>(xb->qs)[q];
        if (q == 0) s_d8[t][b] = __low2float(xb->ds);
    }
    __syncthreads();

    const int bq8_offset = 2 * (sl >> 2);
    const int q_lane = sl & 3;
    float mix_lane = 0.0f;
    for (int c = 0; c < hc; ++c) {
        const size_t wrow = (size_t) c * n_embd + (size_t) d;
        float acc[MAX_T];
#pragma unroll
        for (int t = 0; t < MAX_T; ++t) acc[t] = 0.0f;
        for (int kbx = 0; kbx < nb256; ++kbx) {
            const Q4KB* wb = w_up + wrow * nb256 + kbx;
            const uint8_t* q4 = wb->qs + 16 * bq8_offset + 4 * q_lane;
            int v[2] = {load_int_b2(q4, 0), load_int_b2(q4, 4)};
            uint16_t aux[2];
            q4_k_scale_min(wb->scales, bq8_offset, aux);
            const uint8_t* sc = reinterpret_cast<const uint8_t*>(aux);
            const uint8_t* m = sc + 2;
            const half2 dm = wb->dm;
            const int b0 = (kbx << 3) + bq8_offset;
#pragma unroll
            for (int t = 0; t < MAX_T; ++t) {
                if (t < rows) {
                    int u[4];
                    float d8[2];
#pragma unroll
                    for (int i = 0; i < 2; ++i) {
                        const int bi = b0 + i;
                        d8[i] = s_d8[t][bi];
                        u[2 * i + 0] = s_u[t][(bi << 3) + q_lane];
                        u[2 * i + 1] = s_u[t][(bi << 3) + q_lane + 4];
                    }
                    acc[t] += q4_vec_dot_q4k_impl(v, u, sc, m, dm, d8);
                }
            }
        }
        float g_mine = 0.0f;
#pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (t < rows) {
                float gt = acc[t];
#pragma unroll
                for (int o = 8; o > 0; o >>= 1) gt += __shfl_xor_sync(0xffffffffu, gt, o);
                if (sl == t) g_mine = gt;
            }
        }
        if (sl < rows) {
            const float xv = xn[((size_t) sl * hc + c) * n_embd + (size_t) d];
            mix_lane = fmaf(xv, q4_sigmoid(g_mine), mix_lane);
        }
    }
    if (sl < rows) {
        const float mv = mix_lane * (1.0f / float(hc));
        mixed[(size_t) sl * n_embd + (size_t) d] = mv;
        if constexpr (QUANT) s_mix[sl][col] = mv;
    }
    if constexpr (QUANT) {
        __syncthreads();
        if (warp < rows) {
            q8_put(mixed_xq + (size_t) warp * (n_embd >> 5), d0 + lane, s_mix[warp][lane]);
        }
    }
}

template <int MAX_T, bool QUANT>
__global__ void __launch_bounds__(512)
q4_gr_up_q5k_fast_kernel(const Q5KB* __restrict__ w_up, const QB* lo_xq_,
                         const float* xn_, float* mixed_, QB* mixed_xq_,
                         int n_embd, int hc, int hc_lr, int rows) {
    pdl_trigger();
    pdl_wait();
    const QB* STRATA_PDL_RESTRICT lo_xq = lo_xq_;
    const float* STRATA_PDL_RESTRICT xn = xn_;
    float* __restrict__ mixed = mixed_;
    QB* __restrict__ mixed_xq = mixed_xq_;
    __shared__ int s_u[MAX_T][16 * 8];
    __shared__ float s_d8[MAX_T][16];
    __shared__ float s_mix[MAX_T][32];

    const int d0 = blockIdx.x << 5;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int col = tid >> 4;
    const int sl = tid & 15;
    const int d = d0 + col;
    const int nb_q8 = hc_lr >> 5;
    const int nb256 = hc_lr >> 8;

    const int total_u = rows * nb_q8 * 8;
    for (int i = tid; i < total_u; i += 512) {
        const int u_per = nb_q8 * 8;
        const int t = i / u_per;
        const int rem = i - t * u_per;
        const int b = rem >> 3;
        const int q = rem & 7;
        const QB* xb = lo_xq + (size_t) t * nb_q8 + b;
        s_u[t][rem] = reinterpret_cast<const int*>(xb->qs)[q];
        if (q == 0) s_d8[t][b] = __low2float(xb->ds);
    }
    __syncthreads();

    const int bq8_offset = 2 * (sl >> 2);
    const int q_lane = sl & 3;
    float mix_lane = 0.0f;
    for (int c = 0; c < hc; ++c) {
        const size_t wrow = (size_t) c * n_embd + (size_t) d;
        float acc[MAX_T];
#pragma unroll
        for (int t = 0; t < MAX_T; ++t) acc[t] = 0.0f;
        for (int kbx = 0; kbx < nb256; ++kbx) {
            const Q5KB* wb = w_up + wrow * nb256 + kbx;
            const uint8_t* ql = wb->qs + 16 * bq8_offset + 4 * q_lane;
            const uint8_t* qh = wb->qh + 4 * q_lane;
            int vl[2] = {load_int_b2(ql, 0), load_int_b2(ql, 4)};
            int vh[2] = {load_int_b2(qh, 0) >> bq8_offset, load_int_b2(qh, 4) >> bq8_offset};
            uint16_t aux[2];
            q4_k_scale_min(wb->scales, bq8_offset, aux);
            const uint8_t* sc = reinterpret_cast<const uint8_t*>(aux);
            const uint8_t* m = sc + 2;
            const half2 dm = wb->dm;
            const int b0 = (kbx << 3) + bq8_offset;
#pragma unroll
            for (int t = 0; t < MAX_T; ++t) {
                if (t < rows) {
                    int u[4];
                    float d8[2];
#pragma unroll
                    for (int i = 0; i < 2; ++i) {
                        const int bi = b0 + i;
                        d8[i] = s_d8[t][bi];
                        u[2 * i + 0] = s_u[t][(bi << 3) + q_lane];
                        u[2 * i + 1] = s_u[t][(bi << 3) + q_lane + 4];
                    }
                    acc[t] += q4_vec_dot_q5k_impl(vl, vh, u, sc, m, dm, d8);
                }
            }
        }
        float g_mine = 0.0f;
#pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (t < rows) {
                float gt = acc[t];
#pragma unroll
                for (int o = 8; o > 0; o >>= 1) gt += __shfl_xor_sync(0xffffffffu, gt, o);
                if (sl == t) g_mine = gt;
            }
        }
        if (sl < rows) {
            const float xv = xn[((size_t) sl * hc + c) * n_embd + (size_t) d];
            mix_lane = fmaf(xv, q4_sigmoid(g_mine), mix_lane);
        }
    }
    if (sl < rows) {
        const float mv = mix_lane * (1.0f / float(hc));
        mixed[(size_t) sl * n_embd + (size_t) d] = mv;
        if constexpr (QUANT) s_mix[sl][col] = mv;
    }
    if constexpr (QUANT) {
        __syncthreads();
        if (warp < rows) {
            q8_put(mixed_xq + (size_t) warp * (n_embd >> 5), d0 + lane, s_mix[warp][lane]);
        }
    }
}

template <int MAX_T, bool QUANT>
__global__ void __launch_bounds__(512)
q4_gr_up_bf16_fast_kernel(const uint16_t* __restrict__ w_up, const float* lo_f32_,
                          const float* xn_, float* mixed_, QB* mixed_xq_,
                          int n_embd, int hc, int hc_lr, int rows) {
    pdl_trigger();
    pdl_wait();
    const float* STRATA_PDL_RESTRICT lo_f32 = lo_f32_;
    const float* STRATA_PDL_RESTRICT xn = xn_;
    float* __restrict__ mixed = mixed_;
    QB* __restrict__ mixed_xq = mixed_xq_;
    __shared__ __align__(16) float s_lo[MAX_T][512];
    __shared__ float s_mix[MAX_T][32];

    const int d0 = blockIdx.x << 5;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n8 = hc_lr >> 3;

    const int total = rows * hc_lr;
    for (int i = tid; i < total; i += 512) {
        const int t = i / hc_lr;
        const int k = i - t * hc_lr;
        s_lo[t][k] = lo_f32[i];
    }
    __syncthreads();

#pragma unroll
    for (int q = 0; q < 2; ++q) {
        const int col = warp * 2 + q;
        const int d = d0 + col;
        float mix_lane = 0.0f;
        for (int c = 0; c < hc; ++c) {
            const uint4* wrow = reinterpret_cast<const uint4*>(w_up + ((size_t) c * n_embd + (size_t) d) * hc_lr);
            float acc[MAX_T];
#pragma unroll
            for (int t = 0; t < MAX_T; ++t) acc[t] = 0.0f;
            for (int j = lane; j < n8; j += 32) {
                const uint4 wv = __ldg(wrow + j);
                const float4 wa = make_float4(__uint_as_float(wv.x << 16), __uint_as_float(wv.x & 0xffff0000u),
                                              __uint_as_float(wv.y << 16), __uint_as_float(wv.y & 0xffff0000u));
                const float4 wb = make_float4(__uint_as_float(wv.z << 16), __uint_as_float(wv.z & 0xffff0000u),
                                              __uint_as_float(wv.w << 16), __uint_as_float(wv.w & 0xffff0000u));
#pragma unroll
                for (int t = 0; t < MAX_T; ++t) {
                    if (t < rows) {
                        const float4* x4 = reinterpret_cast<const float4*>(&s_lo[t][j * 8]);
                        const float4 x0 = x4[0], x1 = x4[1];
                        float dp = 0.0f;
                        dp = fmaf(wa.x, x0.x, dp); dp = fmaf(wa.y, x0.y, dp); dp = fmaf(wa.z, x0.z, dp); dp = fmaf(wa.w, x0.w, dp);
                        dp = fmaf(wb.x, x1.x, dp); dp = fmaf(wb.y, x1.y, dp); dp = fmaf(wb.z, x1.z, dp); dp = fmaf(wb.w, x1.w, dp);
                        acc[t] += dp;
                    }
                }
            }
            float g_mine = 0.0f;
#pragma unroll
            for (int t = 0; t < MAX_T; ++t) {
                if (t < rows) {
                    const float gt = warp_sum(acc[t]);
                    if (lane == t) g_mine = gt;
                }
            }
            if (lane < rows) {
                const float xv = xn[((size_t) lane * hc + c) * n_embd + (size_t) d];
                mix_lane = fmaf(xv, q4_sigmoid(g_mine), mix_lane);
            }
        }
        if (lane < rows) {
            const float mv = mix_lane * (1.0f / float(hc));
            mixed[(size_t) lane * n_embd + (size_t) d] = mv;
            if constexpr (QUANT) s_mix[lane][col] = mv;
        }
    }
    if constexpr (QUANT) {
        __syncthreads();
        if (warp < rows) {
            q8_put(mixed_xq + (size_t) warp * (n_embd >> 5), d0 + lane, s_mix[warp][lane]);
        }
    }
}

// ---- 6D. Fused MoE Combine (Shared Gate + Routed Sum) + GR Tail Write (+ Optional DFlash2 Tap) ----

template <bool HAS_TAP>
__global__ void __launch_bounds__(128)
q4_moe_combine_gr_write_kernel(float* r,
                               const float* fo,
                               const float* sg,
                               const float* d,
                               const float* w,
                               const float* __restrict__ down_scale,
                               const int32_t* ids,
                               const float* inject,
                               float* tap_out,
                               int64_t tap_stride,
                               int n_embd, int n_used, int hc) {
    pdl_trigger();
    pdl_wait();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_embd) return;
    const int t = blockIdx.y;
    const size_t first = (size_t) t * (size_t) n_used;

    float fo_i = fo[(size_t) t * (size_t) n_embd + (size_t) i] * q4_sigmoid(sg[t]);
    float s = 0.0f;
    for (int k = 0; k < n_used; ++k) {
        float wk = w[first + k];
        if (down_scale) wk *= down_scale[ids[first + k]];
        s += wk * d[(first + k) * (size_t) n_embd + (size_t) i];
    }
    fo_i += s;

    float tap_s = 0.0f;
    for (int c = 0; c < hc; ++c) {
        const float gw = 2.0f * q4_sigmoid(inject[(size_t) t * (size_t) hc + (size_t) c] / float(hc));
        float* rp = r + ((size_t) t * (size_t) hc + (size_t) c) * (size_t) n_embd + (size_t) i;
        const float rv = fmaf(fo_i, gw, *rp);
        *rp = rv;
        if constexpr (HAS_TAP) tap_s += rv;
    }
    if constexpr (HAS_TAP) {
        tap_out[(size_t) t * (size_t) tap_stride + (size_t) i] = tap_s / float(hc);
    }
}

// Vectorized 128-bit float4 MoE combine + GR tail write + optional DFlash2 tap (STRATA_POLY_GR_FAST=1).
// Bit-for-bit identical to q4_moe_combine_gr_write_kernel (0-ULP).
template <bool HAS_TAP>
__global__ void __launch_bounds__(32)
q4_moe_combine_gr_write_vec4_kernel(float4* r4_,
                                    const float4* fo4_,
                                    const float* sg_,
                                    const float4* d4_,
                                    const float* w_,
                                    const float* __restrict__ down_scale,
                                    const int32_t* ids_,
                                    const float* inject_,
                                    float4* tap4_,
                                    int64_t tap_stride4,
                                    int n4, int n_used, int hc) {
    pdl_trigger();
    pdl_wait();
    float4* STRATA_PDL_RESTRICT r4 = r4_;
    const float4* STRATA_PDL_RESTRICT fo4 = fo4_;
    const float* STRATA_PDL_RESTRICT sg = sg_;
    const float4* STRATA_PDL_RESTRICT d4 = d4_;
    const float* STRATA_PDL_RESTRICT w = w_;
    const int32_t* STRATA_PDL_RESTRICT ids = ids_;
    const float* STRATA_PDL_RESTRICT inject = inject_;
    float4* __restrict__ tap4 = tap4_;

    const int i4 = blockIdx.x * blockDim.x + threadIdx.x;
    if (i4 >= n4) return;
    const int t = blockIdx.y;
    const size_t first = (size_t) t * (size_t) n_used;

    const float g_sh = q4_sigmoid(sg[t]);
    const float4 f0 = fo4[(size_t) t * (size_t) n4 + (size_t) i4];
    float4 fo_v;
    {
#if defined(__HIPCC__)
#pragma clang fp contract(off)
        fo_v = make_float4(f0.x * g_sh, f0.y * g_sh, f0.z * g_sh, f0.w * g_sh);
#else
        fo_v = make_float4(__fmul_rn(f0.x, g_sh), __fmul_rn(f0.y, g_sh), __fmul_rn(f0.z, g_sh), __fmul_rn(f0.w, g_sh));
#endif
    }
    float4 s = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int k = 0; k < n_used; ++k) {
        float wk = w[first + k];
        if (down_scale) wk *= down_scale[ids[first + k]];
        const float4 dk = d4[(first + k) * (size_t) n4 + (size_t) i4];
        s.x = fmaf(wk, dk.x, s.x);
        s.y = fmaf(wk, dk.y, s.y);
        s.z = fmaf(wk, dk.z, s.z);
        s.w = fmaf(wk, dk.w, s.w);
    }
#if defined(__HIPCC__)
    {
#pragma clang fp contract(off)
        fo_v.x += s.x;
        fo_v.y += s.y;
        fo_v.z += s.z;
        fo_v.w += s.w;
    }
#else
    fo_v.x = __fadd_rn(fo_v.x, s.x);
    fo_v.y = __fadd_rn(fo_v.y, s.y);
    fo_v.z = __fadd_rn(fo_v.z, s.z);
    fo_v.w = __fadd_rn(fo_v.w, s.w);
#endif

    const float inv_hc = 1.0f / float(hc);
    float4 tap_s = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int c = 0; c < hc; ++c) {
        const float gw = 2.0f * q4_sigmoid(inject[(size_t) t * (size_t) hc + (size_t) c] / float(hc));
        float4* rp = r4 + ((size_t) t * (size_t) hc + (size_t) c) * (size_t) n4 + (size_t) i4;
        float4 rv = *rp;
        rv.x = fmaf(fo_v.x, gw, rv.x);
        rv.y = fmaf(fo_v.y, gw, rv.y);
        rv.z = fmaf(fo_v.z, gw, rv.z);
        rv.w = fmaf(fo_v.w, gw, rv.w);
        *rp = rv;
        if constexpr (HAS_TAP) {
            tap_s.x += rv.x;
            tap_s.y += rv.y;
            tap_s.z += rv.z;
            tap_s.w += rv.w;
        }
    }
    if constexpr (HAS_TAP) {
        (void) inv_hc;
        tap4[(size_t) t * (size_t) tap_stride4 + (size_t) i4] =
            make_float4(tap_s.x / float(hc), tap_s.y / float(hc), tap_s.z / float(hc), tap_s.w / float(hc));
    }
}

#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
// Fused MoE combine + GR tail write + next-layer per-stream RMSNorm + optional Q8_1 quant (n_embd == 2048).
// Grid = rows * hc, Block = 256. Matches q4_moe_combine_gr_write_vec4_kernel + q4_gr_norm_kernel bit-for-bit (0-ULP).
template <bool QUANT>
__global__ void __launch_bounds__(256)
q4_moe_combine_gr_write_norm_quant_2048_kernel(float* __restrict__ r,
                                               const float* __restrict__ fo,
                                               const float* __restrict__ sg,
                                               const float* __restrict__ d,
                                               const float* __restrict__ w,
                                               const float* __restrict__ down_scale,
                                               const int32_t* __restrict__ ids,
                                               const float* __restrict__ prev_inject,
                                               const float* __restrict__ w_norm,
                                               float* __restrict__ xn,
                                               QB* __restrict__ xq,
                                               int n_used, int hc, float eps) {
    pdl_trigger();
    pdl_wait();
    __shared__ float part[8];
    const int b = (int) blockIdx.x;
    const int t = b / hc;
    const int c = b - t * hc;
    const int tid = (int) threadIdx.x;
    constexpr int n4 = 512;

    const size_t first = (size_t) t * (size_t) n_used;
    const float g_sh = q4_sigmoid(sg[t]);
    const float4* fo4 = reinterpret_cast<const float4*>(fo) + (size_t) t * n4;
    const float4* d4 = reinterpret_cast<const float4*>(d);

    const float4 f0a = fo4[tid];
    const float4 f0b = fo4[tid + 256];
    float4 fo_a, fo_b;
    {
#if defined(__HIPCC__)
#pragma clang fp contract(off)
        fo_a = make_float4(f0a.x * g_sh, f0a.y * g_sh, f0a.z * g_sh, f0a.w * g_sh);
        fo_b = make_float4(f0b.x * g_sh, f0b.y * g_sh, f0b.z * g_sh, f0b.w * g_sh);
#else
        fo_a = make_float4(__fmul_rn(f0a.x, g_sh), __fmul_rn(f0a.y, g_sh), __fmul_rn(f0a.z, g_sh), __fmul_rn(f0a.w, g_sh));
        fo_b = make_float4(__fmul_rn(f0b.x, g_sh), __fmul_rn(f0b.y, g_sh), __fmul_rn(f0b.z, g_sh), __fmul_rn(f0b.w, g_sh));
#endif
    }
    float4 sa = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 sb = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int k = 0; k < n_used; ++k) {
        float wk = w[first + k];
        if (down_scale) wk *= down_scale[ids[first + k]];
        const float4* dk = d4 + (first + k) * (size_t) n4;
        const float4 dka = dk[tid];
        const float4 dkb = dk[tid + 256];
        sa.x = fmaf(wk, dka.x, sa.x); sa.y = fmaf(wk, dka.y, sa.y);
        sa.z = fmaf(wk, dka.z, sa.z); sa.w = fmaf(wk, dka.w, sa.w);
        sb.x = fmaf(wk, dkb.x, sb.x); sb.y = fmaf(wk, dkb.y, sb.y);
        sb.z = fmaf(wk, dkb.z, sb.z); sb.w = fmaf(wk, dkb.w, sb.w);
    }
#if defined(__HIPCC__)
    {
#pragma clang fp contract(off)
        fo_a.x += sa.x; fo_a.y += sa.y; fo_a.z += sa.z; fo_a.w += sa.w;
        fo_b.x += sb.x; fo_b.y += sb.y; fo_b.z += sb.z; fo_b.w += sb.w;
    }
#else
    fo_a.x = __fadd_rn(fo_a.x, sa.x); fo_a.y = __fadd_rn(fo_a.y, sa.y);
    fo_a.z = __fadd_rn(fo_a.z, sa.z); fo_a.w = __fadd_rn(fo_a.w, sa.w);
    fo_b.x = __fadd_rn(fo_b.x, sb.x); fo_b.y = __fadd_rn(fo_b.y, sb.y);
    fo_b.z = __fadd_rn(fo_b.z, sb.z); fo_b.w = __fadd_rn(fo_b.w, sb.w);
#endif

    const float gw = 2.0f * q4_sigmoid(prev_inject[(size_t) t * (size_t) hc + (size_t) c] / float(hc));
    const size_t row_off = ((size_t) t * (size_t) hc + (size_t) c) * 2048u;
    float4* r4 = reinterpret_cast<float4*>(r + row_off);
    float4 v0 = r4[tid];
    float4 v1 = r4[tid + 256];
    v0.x = fmaf(fo_a.x, gw, v0.x); v0.y = fmaf(fo_a.y, gw, v0.y);
    v0.z = fmaf(fo_a.z, gw, v0.z); v0.w = fmaf(fo_a.w, gw, v0.w);
    v1.x = fmaf(fo_b.x, gw, v1.x); v1.y = fmaf(fo_b.y, gw, v1.y);
    v1.z = fmaf(fo_b.z, gw, v1.z); v1.w = fmaf(fo_b.w, gw, v1.w);
    r4[tid] = v0;
    r4[tid + 256] = v1;

    float ss = 0.0f;
    ss = fmaf(v0.x, v0.x, ss); ss = fmaf(v0.y, v0.y, ss);
    ss = fmaf(v0.z, v0.z, ss); ss = fmaf(v0.w, v0.w, ss);
    ss = fmaf(v1.x, v1.x, ss); ss = fmaf(v1.y, v1.y, ss);
    ss = fmaf(v1.z, v1.z, ss); ss = fmaf(v1.w, v1.w, ss);
    const float total_ss = block_sum_256(ss, part);
    const float inv = rsqrtf(total_ss / 2048.0f + eps);

    const float4* wn4 = reinterpret_cast<const float4*>(w_norm + (size_t) c * 2048u);
    const float4 w0 = __ldg(wn4 + tid);
    const float4 w1 = __ldg(wn4 + tid + 256);
    const float4 x0 = make_float4(v0.x * inv * w0.x, v0.y * inv * w0.y, v0.z * inv * w0.z, v0.w * inv * w0.w);
    const float4 x1 = make_float4(v1.x * inv * w1.x, v1.y * inv * w1.y, v1.z * inv * w1.z, v1.w * inv * w1.w);
    if (xn != nullptr) {
        float4* xn4 = reinterpret_cast<float4*>(xn + row_off);
        xn4[tid] = x0;
        xn4[tid + 256] = x1;
    }
    if constexpr (QUANT) {
        QB* const xq_row = xq + (size_t) b * 64u;
        const int sl = tid & 7;
        auto emit_q8_4 = [&](float4 x, int blk) {
            float amax = fmaxf(fmaxf(fabsf(x.x), fabsf(x.y)), fmaxf(fabsf(x.z), fabsf(x.w)));
            amax = fmaxf(amax, q4_xor_lane_f(amax, 4));
            amax = fmaxf(amax, q4_xor_lane_f(amax, 2));
            amax = fmaxf(amax, q4_xor_lane_f(amax, 1));
            float s0 = x.x, s1 = x.y, s2 = x.z, s3 = x.w;
            s0 += q4_xor_lane_f(s0, 4); s1 += q4_xor_lane_f(s1, 4);
            s2 += q4_xor_lane_f(s2, 4); s3 += q4_xor_lane_f(s3, 4);
            s0 += q4_xor_lane_f(s0, 2); s1 += q4_xor_lane_f(s1, 2);
            s2 += q4_xor_lane_f(s2, 2); s3 += q4_xor_lane_f(s3, 2);
            s0 += q4_xor_lane_f(s0, 1); s1 += q4_xor_lane_f(s1, 1);
            s2 += q4_xor_lane_f(s2, 1); s3 += q4_xor_lane_f(s3, 1);
            const float sum = (s0 + s2) + (s1 + s3);
            const float dv = strata::kernels::q8_1_finite(strata::kernels::q81_div(amax, 127.0f));
            const uint32_t q0 = (uint8_t) strata::kernels::q8_1_quant(x.x, dv, amax);
            const uint32_t q1 = (uint8_t) strata::kernels::q8_1_quant(x.y, dv, amax);
            const uint32_t q2 = (uint8_t) strata::kernels::q8_1_quant(x.z, dv, amax);
            const uint32_t q3 = (uint8_t) strata::kernels::q8_1_quant(x.w, dv, amax);
            QB* dst = xq_row + blk;
            reinterpret_cast<uint32_t*>(dst->qs)[sl] = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
            if (sl == 0) dst->ds = strata::kernels::q8_1_ds(dv, sum);
        };
        emit_q8_4(x0, tid >> 3);
        emit_q8_4(x1, 32 + (tid >> 3));
    }
}
#endif

__global__ void __launch_bounds__(256)
q4_mul_sigmoid_q8_1_kernel(const float* att, const float* qg, QB* q8, int head_dim, int n_head) {
    pdl_trigger();
    pdl_wait();
    const int d_inner = n_head * head_dim;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= d_inner) return;
    const int t = blockIdx.y;
    const int h = idx / head_dim;
    const int d = idx - h * head_dim;
    const size_t att_i = (size_t) t * (size_t) d_inner + (size_t) idx;
    const size_t g_i = ((size_t) t * (size_t) n_head + (size_t) h) * (size_t) (2 * head_dim) + (size_t) head_dim + (size_t) d;
    const float y = att[att_i] * q4_sigmoid(qg[g_i]);
    q8_put(q8 + (size_t) t * (size_t) (d_inner >> 5), idx, y);
}

}  // namespace

#if !defined(STRATA_HIP_GFX906)
void q4_draft_head_indexed_gemv(const void* w, uint32_t type, const int32_t* ids, const float* x,
                                const void* xq, float* y, int width, int count, int cols, void* stream) {
    if (!q4_hip_is_wave32())
        throw std::runtime_error("indexed draft head requires warpSize == 32");
    if (cols < 1 || cols > 8) throw std::invalid_argument("indexed draft head expects 1..8 columns");
    const QB* q = static_cast<const QB*>(xq);
    switch (type) {
    case 0: case 1: case 30:
        return q4_draft_head_indexed_float(w, type, ids, x, y, width, count, cols, stream);
    case 8:  indexed_quant(static_cast<const Q80B*>(w), ids, q, y, width, count, cols, cs(stream)); break;
    case 12: indexed_quant(static_cast<const Q4KB*>(w), ids, q, y, width, count, cols, cs(stream)); break;
    case 13: indexed_quant(static_cast<const Q5KB*>(w), ids, q, y, width, count, cols, cs(stream)); break;
    case 14: indexed_quant(static_cast<const Q6KB*>(w), ids, q, y, width, count, cols, cs(stream)); break;
    default: throw std::invalid_argument("unsupported indexed draft head type");
    }
    launched("indexed draft head");
}
#endif

// ---- Host Launch Wrappers ----

void q4_gr_norm_quant(const float* r, const float* w_norm, float* xn, void* xq,
                      int n_embd, int hc, int rows, float eps, void* stream, void* i8m_xq, void* xn_f16,
                      int gr_xn_stride) {
    if (rows <= 0) return;
    if (xq && (n_embd % 32 != 0))
        throw std::invalid_argument("q4_gr_norm_quant: quantized path requires n_embd % 32 == 0");
    if (!xq && (xn_f16 != nullptr || i8m_xq != nullptr)) {
#if !defined(__HIPCC__)
        throw std::invalid_argument("q4_gr_norm_quant: xn_f16/i8m_xq fast path requires HIP");
#else
        void* const fast_out = xn_f16 ? xn_f16 : i8m_xq;
        if (n_embd != 2048 || !xn ||
            ((reinterpret_cast<uintptr_t>(r) & 15u) != 0u) ||
            ((reinterpret_cast<uintptr_t>(xn) & 15u) != 0u) ||
            ((reinterpret_cast<uintptr_t>(w_norm) & 15u) != 0u) ||
            ((reinterpret_cast<uintptr_t>(fast_out) & 15u) != 0u)) {
            throw std::invalid_argument("q4_gr_norm_quant: xn_f16/i8m_xq requires n_embd==2048 and 16B-aligned pointers");
        }
        if (xn_f16 && gr_xn_stride != 0 && (gr_xn_stride < hc * n_embd || (gr_xn_stride & 7) != 0)) {
            throw std::invalid_argument("q4_gr_norm_quant: invalid gr_xn_stride");
        }
#endif
    }
    if (xq) {
        launch_pdl(q4_gr_norm_kernel<false, true>, dim3(rows * hc), dim3(256), 0, cs(stream),
                   const_cast<float*>(r), (const float*) nullptr, (const float*) nullptr, w_norm, xn, (QB*) xq,
                   (void*) nullptr, n_embd, hc, rows, eps, (float*) nullptr, 0);
    } else if (xn_f16 && n_embd == 2048) {
        launch_pdl(q4_gr_norm_kernel<false, false, true>, dim3(rows * hc), dim3(256), 0, cs(stream),
                   const_cast<float*>(r), (const float*) nullptr, (const float*) nullptr, w_norm, xn, (QB*) nullptr,
                   xn_f16, n_embd, hc, rows, eps, (float*) nullptr, gr_xn_stride);
    } else {
        launch_pdl(q4_gr_norm_kernel<false, false>, dim3(rows * hc), dim3(256), 0, cs(stream),
                   const_cast<float*>(r), (const float*) nullptr, (const float*) nullptr, w_norm, xn, (QB*) nullptr,
                   i8m_xq, n_embd, hc, rows, eps, (float*) nullptr, 0);
    }
    launched("q4_gr_norm_quant");
}

void q4_gr_write(float* r, const float* block_out, const float* inject,
                 int n_embd, int hc, int rows, void* stream) {
    if (rows <= 0) return;
    launch_pdl(q4_gr_write_kernel, dim3(rows * hc), dim3(256), 0, cs(stream), r, block_out, inject, n_embd, hc);
    launched("q4_gr_write");
}

void q4_gr_write_norm_quant(float* r, const float* block_out, const float* prev_inject,
                            const float* w_norm, float* xn, void* xq,
                            int n_embd, int hc, int rows, float eps, void* stream, void* i8m_xq, void* xn_f16,
                            int gr_xn_stride) {
    if (rows <= 0) return;
    if (xq && (n_embd % 32 != 0))
        throw std::invalid_argument("q4_gr_write_norm_quant: quantized path requires n_embd % 32 == 0");
    if (!xq && (xn_f16 != nullptr || i8m_xq != nullptr)) {
#if !defined(__HIPCC__)
        throw std::invalid_argument("q4_gr_write_norm_quant: xn_f16/i8m_xq fast path requires HIP");
#else
        void* const fast_out = xn_f16 ? xn_f16 : i8m_xq;
        if (n_embd != 2048 || !xn ||
            ((reinterpret_cast<uintptr_t>(r) & 15u) != 0u) ||
            ((reinterpret_cast<uintptr_t>(block_out) & 15u) != 0u) ||
            ((reinterpret_cast<uintptr_t>(xn) & 15u) != 0u) ||
            ((reinterpret_cast<uintptr_t>(w_norm) & 15u) != 0u) ||
            ((reinterpret_cast<uintptr_t>(fast_out) & 15u) != 0u)) {
            throw std::invalid_argument("q4_gr_write_norm_quant: xn_f16/i8m_xq requires n_embd==2048 and 16B-aligned pointers");
        }
        if (xn_f16 && gr_xn_stride != 0 && (gr_xn_stride < hc * n_embd || (gr_xn_stride & 7) != 0)) {
            throw std::invalid_argument("q4_gr_write_norm_quant: invalid gr_xn_stride");
        }
#endif
    }
    if (xq) {
        launch_pdl(q4_gr_norm_kernel<true, true>, dim3(rows * hc), dim3(256), 0, cs(stream),
                   r, block_out, prev_inject, w_norm, xn, (QB*) xq, (void*) nullptr, n_embd, hc, rows, eps,
                   (float*) nullptr, 0);
    } else if (xn_f16 && n_embd == 2048) {
        launch_pdl(q4_gr_norm_kernel<true, false, true>, dim3(rows * hc), dim3(256), 0, cs(stream),
                   r, block_out, prev_inject, w_norm, xn, (QB*) nullptr, xn_f16, n_embd, hc, rows, eps,
                   (float*) nullptr, gr_xn_stride);
    } else {
        launch_pdl(q4_gr_norm_kernel<true, false>, dim3(rows * hc), dim3(256), 0, cs(stream),
                   r, block_out, prev_inject, w_norm, xn, (QB*) nullptr, i8m_xq, n_embd, hc, rows, eps,
                   (float*) nullptr, 0);
    }
    launched("q4_gr_write_norm_quant");
}

void q4_gr_norm_rs_quant(float* r, const float* block_out, const float* prev_inject, const float* w_norm,
                         float* rs, float* xn, void* xq, int n_embd, int hc, int rows, float eps, void* stream) {
    if (rows <= 0) return;
    if (xq && n_embd % 32 != 0)
        throw std::invalid_argument("q4_gr_norm_rs_quant: quantized path requires n_embd % 32 == 0");
    const dim3 grid(rows * hc), block(256);
    float* bo = const_cast<float*>(block_out);
    if (block_out && xq)
        launch_pdl(q4_gr_norm_kernel<true, true>, grid, block, 0, cs(stream), r, bo, prev_inject, w_norm, xn, (QB*) xq,
                   (void*) nullptr, n_embd, hc, rows, eps, rs, 0);
    else if (block_out)
        launch_pdl(q4_gr_norm_kernel<true, false>, grid, block, 0, cs(stream), r, bo, prev_inject, w_norm, xn,
                   (QB*) nullptr, (void*) nullptr, n_embd, hc, rows, eps, rs, 0);
    else if (xq)
        launch_pdl(q4_gr_norm_kernel<false, true>, grid, block, 0, cs(stream), r, (const float*) nullptr,
                   (const float*) nullptr, w_norm, xn, (QB*) xq, (void*) nullptr, n_embd, hc, rows, eps, rs, 0);
    else
        launch_pdl(q4_gr_norm_kernel<false, false>, grid, block, 0, cs(stream), r, (const float*) nullptr,
                   (const float*) nullptr, w_norm, xn, (QB*) nullptr, (void*) nullptr, n_embd, hc, rows, eps, rs, 0);
    launched("q4_gr_norm_rs_quant");
}

void q4_gr_split_silu_quant(const float* lo_inj, float* lo, void* lo_xq, float* inject,
                            int hc_lr, int hc, int rows, void* stream, uint16_t* lo_bf16) {
    if (rows <= 0) return;
    if (lo_xq && (hc_lr % 32 != 0))
        throw std::invalid_argument("q4_gr_split_silu_quant: quantized path requires hc_lr % 32 == 0");
    if (lo_xq)
        q4_gr_silu_kernel<true, true><<<rows, 256, 0, cs(stream)>>>(lo_inj, lo, (QB*) lo_xq, inject, hc_lr, hc, lo_bf16);
    else
        q4_gr_silu_kernel<true, false><<<rows, 256, 0, cs(stream)>>>(lo_inj, lo, nullptr, inject, hc_lr, hc, lo_bf16);
    launched("q4_gr_split_silu_quant");
}

void q4_gr_silu_quant(float* lo, void* lo_xq, int hc_lr, int hc, int rows, void* stream, uint16_t* lo_bf16) {
    if (rows <= 0) return;
    if (lo_xq && (hc_lr % 32 != 0))
        throw std::invalid_argument("q4_gr_silu_quant: quantized path requires hc_lr % 32 == 0");
    if (lo_xq)
        q4_gr_silu_kernel<false, true><<<rows, 256, 0, cs(stream)>>>(nullptr, lo, (QB*) lo_xq, nullptr, hc_lr, hc, lo_bf16);
    else
        q4_gr_silu_kernel<false, false><<<rows, 256, 0, cs(stream)>>>(nullptr, lo, nullptr, nullptr, hc_lr, hc, lo_bf16);
    launched("q4_gr_silu_quant");
}

void q4_gr_gate_mean_quant(const float* xn, const float* gate, float* mixed, void* mixed_xq,
                           int n_embd, int hc, int rows, void* stream) {
    if (rows <= 0) return;
    if (mixed_xq && (n_embd % 32 != 0))
        throw std::invalid_argument("q4_gr_gate_mean_quant: quantized path requires n_embd % 32 == 0");
    if (mixed_xq) {
        if (hc == 4)
            q4_gr_gate_mean_kernel<true, 4><<<rows, 256, 0, cs(stream)>>>(xn, gate, mixed, (QB*) mixed_xq, n_embd, 4);
        else
            q4_gr_gate_mean_kernel<true, 0><<<rows, 256, 0, cs(stream)>>>(xn, gate, mixed, (QB*) mixed_xq, n_embd, hc);
    } else {
        if (hc == 4)
            q4_gr_gate_mean_kernel<false, 4><<<rows, 256, 0, cs(stream)>>>(xn, gate, mixed, nullptr, n_embd, 4);
        else
            q4_gr_gate_mean_kernel<false, 0><<<rows, 256, 0, cs(stream)>>>(xn, gate, mixed, nullptr, n_embd, hc);
    }
    launched("q4_gr_gate_mean_quant");
}

bool q4_gr_up_mean_tc(const uint16_t* lo, const uint16_t* wup, const float* r, const float* rs, const float* w_norm,
                      float* mixed, void* mixed_xq, int n, int n_embd, int hc, int k, void* stream) {
#if defined(__HIPCC__)
    (void) lo, (void) wup, (void) r, (void) rs, (void) w_norm, (void) mixed, (void) mixed_xq, (void) n, (void) n_embd,
        (void) hc, (void) k, (void) stream;
    return false;
#else
    const auto a16 = [](const void* p) { return ((uintptr_t) p & 15u) == 0; };
    const auto a8 = [](const void* p) { return ((uintptr_t) p & 7u) == 0; };
    if (!q4_device_sm80() || n <= 0 || hc != 4 || n_embd % 32 != 0 || k % 32 != 0 || !lo || !wup || !a16(lo) ||
        !a16(wup) || !a16(r) || !a16(rs) || !a8(w_norm) || !a8(mixed) || ((uintptr_t) mixed_xq & 3u) != 0)
        return false;
    const dim3 grid((unsigned) (n_embd / 32), (unsigned) ((n + 127) / 128));
    if (mixed_xq)
        q4_gr_up_mean_tc_kernel<true><<<grid, 256, 0, cs(stream)>>>(lo, wup, r, rs, w_norm, mixed, (QB*) mixed_xq, n, n_embd, k);
    else
        q4_gr_up_mean_tc_kernel<false><<<grid, 256, 0, cs(stream)>>>(lo, wup, r, rs, w_norm, mixed, nullptr, n, n_embd, k);
    launched("q4_gr_up_mean_tc");
    return true;
#endif
}

void q4_ple_gate_norm(const float* ple_k, const float* ple_v, const float* hidden,
                      const float* w_norm_key, const float* w_norm_query, const float* w_norm_conv,
                      float* gated, float* conv_in, int n_embd, int hc, int rows, float eps, void* stream) {
    if (rows <= 0) return;
    q4_ple_gate_norm_kernel<<<rows * hc, 256, 0, cs(stream)>>>(
        ple_k, ple_v, hidden, w_norm_key, w_norm_query, w_norm_conv, gated, conv_in, n_embd, hc, eps);
    launched("q4_ple_gate_norm");
}

void q4_ple_conv_res(const float* conv_in, const float* gated, const float* w_conv,
                     float* hist, float* hidden, int channels, int conv_k, int dil, int rows,
                     void* stream, void* snap, size_t stride, unsigned snaps, int snap_fmt, uint32_t* snap_ovf) {
    if (rows <= 0) return;
    const int hlen = (conv_k - 1) * dil;
    if (hlen <= 0 || hlen > 16) throw std::invalid_argument("q4_ple_conv_res: hist_len must be 1..16");
    if (rows >= 32 && (!snap || !snaps)) {
        q4_ple_conv_res_batch_kernel<<<dim3(grid_div(channels, 256), rows), 256, 0, cs(stream)>>>(
            conv_in, gated, w_conv, hist, hidden, channels, conv_k, dil);
        q4_ple_hist_update_kernel<<<grid_div(channels, 256), 256, 0, cs(stream)>>>(
            conv_in, hist, channels, hlen, rows);
    } else {
        q4_ple_conv_res_kernel<<<grid_div(channels, 256), 256, 0, cs(stream)>>>(
            conv_in, gated, w_conv, hist, hidden, channels, conv_k, dil, rows, snap, stride, snaps, snap_fmt, snap_ovf);
    }
    launched("q4_ple_conv_res");
}

#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
void q4_ple_conv_res_ro(const float* conv_in, const float* gated, const float* w_conv,
                        const float* hist, float* ro_in, float* hidden,
                        int channels, int conv_k, int dil, int rows, void* stream) {
    if (rows <= 0) return;
    const int hlen = (conv_k - 1) * dil;
    if (hlen <= 0 || hlen > 16) throw std::invalid_argument("q4_ple_conv_res_ro: hist_len must be 1..16");
    q4_ple_conv_res_ro_kernel<<<grid_div(channels, 256), 256, 0, cs(stream)>>>(
        conv_in, gated, w_conv, hist, ro_in, hidden, channels, conv_k, dil, rows);
    launched("q4_ple_conv_res_ro");
}

void q4_ple_hist_commit(const float* ro_in, float* hist, int channels, int conv_k, int dil,
                        int n_keep, const Q4CommitPath* path, void* stream) {
    if (n_keep <= 0) return;
    const int hlen = (conv_k - 1) * dil;
    if (hlen <= 0 || hlen > 16) throw std::invalid_argument("q4_ple_hist_commit: hist_len must be 1..16");
    Q4CommitPath p{};
    if (path) p = *path;
    q4_ple_hist_commit_kernel<<<grid_div(channels, 256), 256, 0, cs(stream)>>>(
        ro_in, hist, channels, hlen, n_keep, p, path != nullptr);
    launched("q4_ple_hist_commit");
}

void q4_ple_conv_res_ro_tree(const float* conv_in, const float* gated, const float* w_conv,
                             const float* hist, float* ro_in, float* hidden,
                             const PolyTreeSpec* d_tree, int channels, int conv_k, int dil, int rows, void* stream) {
    if (rows <= 0) return;
    if (rows > 8) throw std::invalid_argument("q4_ple_conv_res_ro_tree: rows must be 1..8");
    const int hlen = (conv_k - 1) * dil;
    if (hlen <= 0 || hlen > 16) throw std::invalid_argument("q4_ple_conv_res_ro_tree: hist_len must be 1..16");
    q4_ple_conv_res_ro_tree_kernel<<<grid_div(channels, 256), 256, 0, cs(stream)>>>(
        conv_in, gated, w_conv, hist, ro_in, hidden, d_tree, channels, conv_k, dil, rows);
    launched("q4_ple_conv_res_ro_tree");
}

void q4_tree_build_dense_sel(const PolyTreeSpec* d_tree, int32_t* sel_ids, int sel_cap, int32_t* sel_count,
                             int64_t pos, int rows, void* stream, const long long* at) {
    if (rows <= 0) return;
    q4_tree_build_dense_sel_kernel<<<rows, 256, 0, cs(stream)>>>(d_tree, sel_ids, sel_cap, sel_count, (long long) pos, at);
    launched("q4_tree_build_dense_sel");
}

void q4_kv_compact_all_layers(const Q4KvCompactLayer* d_layers, int n_layers, int kv_mode,
                              int n_kv, int head_dim, size_t q8_rs, int64_t pos0, int n_keep,
                              Q4CommitPath path, void* stream) {
    if (n_layers <= 0 || n_keep <= 1) return;
    const size_t nvfp4_row_b = kv_nvfp4_bytes_per_row(n_kv, head_dim);
    const size_t elems = (kv_mode == 2) ? nvfp4_row_b : (size_t) n_kv * (size_t) head_dim;
    q4_kv_compact_all_layers_kernel<<<dim3(grid_div(elems, 256), (unsigned) n_layers), 256, 0, cs(stream)>>>(
        d_layers, kv_mode, n_kv, head_dim, q8_rs, nvfp4_row_b, (long long) pos0, n_keep, path);
    launched("q4_kv_compact_all_layers");
}

void q4_compact_rows_f32(float* buf, size_t row_floats, int n_keep, Q4CommitPath path, void* stream) {
    if (!buf || row_floats == 0 || n_keep <= 1) return;
    q4_compact_rows_f32_kernel<<<grid_div(row_floats, 256), 256, 0, cs(stream)>>>(buf, row_floats, n_keep, path);
    launched("q4_compact_rows_f32");
}
#endif

void q4_ple_conv_res_seqs(const float* conv_in, const float* gated, const float* w_conv,
                          const SeqStates& seqs, float* hidden, int channels, int conv_k, int dil, void* stream) {
    if (seqs.n < 1 || seqs.n > SeqStates::kMax)
        throw std::invalid_argument("q4_ple_conv_res_seqs: 1 to 32 sequences");
    const int hlen = (conv_k - 1) * dil;
    if (hlen <= 0 || hlen > 16) throw std::invalid_argument("q4_ple_conv_res_seqs: hist_len must be 1..16");
    q4_ple_conv_res_seqs_kernel<<<dim3(grid_div(channels, 256), seqs.n), 256, 0, cs(stream)>>>(
        conv_in, gated, w_conv, seqs, hidden, channels, conv_k, dil);
    launched("q4_ple_conv_res_seqs");
}

void q4_idx_store_pool(const float* idx_kraw, const float* w_k_norm, float* idx_raw_ring, float* idx_pool,
                       int idx_dim, int idx_block, int n_rot, float theta_scale, int sections,
                       int64_t pos, int64_t turn0, int rows, float eps, void* stream,
                       const long long* at, const int32_t* block_axes) {
    if (rows <= 0) return;
    if (idx_dim <= 0 || idx_dim > 256 || (idx_dim % WARP) != 0)
        throw std::invalid_argument("q4_idx_store_pool: idx_dim must be a multiple of 32 up to 256");
    if (rows <= kIdxRawRing - idx_block) {
        q4_idx_store_pool_small_kernel<<<rows, idx_dim, 0, cs(stream)>>>(
            idx_kraw, w_k_norm, idx_raw_ring, idx_pool, idx_dim, idx_block, n_rot, theta_scale, sections,
            (long long) pos, (long long) turn0, eps, at, block_axes);
    } else {
        if (at) throw std::invalid_argument("q4_idx_store_pool: device `at` is only for small decode/window rows");
        q4_idx_pool_only_kernel<<<rows, idx_dim, 0, cs(stream)>>>(
            idx_kraw, w_k_norm, idx_raw_ring, idx_pool, idx_dim, idx_block, n_rot, theta_scale, sections,
            (long long) pos, (long long) turn0, eps, block_axes);
        q4_idx_save_tail_kernel<<<1, idx_dim, 0, cs(stream)>>>(
            idx_kraw, idx_raw_ring, idx_dim, idx_block, (long long) pos, rows);
    }
    launched("q4_idx_store_pool");
}

void q4_idx_store_pool_seqs(const float* idx_kraw, const float* w_k_norm, const Q4IdxSeqs& seqs,
                            const long long* at, int idx_dim, int idx_block, int n_rot, float theta_scale,
                            int sections, int rows, float eps, void* stream) {
    if (rows <= 0) return;
    if (rows > Q4IdxSeqs::kMax) throw std::invalid_argument("q4_idx_store_pool_seqs: too many rows");
    if (idx_dim <= 0 || idx_dim > 256 || (idx_dim % WARP) != 0)
        throw std::invalid_argument("q4_idx_store_pool_seqs: bad idx_dim");
    q4_idx_store_pool_seqs_kernel<<<rows, idx_dim, 0, cs(stream)>>>(
        idx_kraw, w_k_norm, seqs, at, idx_dim, idx_block, n_rot, theta_scale, sections, eps);
    launched("q4_idx_store_pool_seqs");
}

namespace {
// q4_qsa_score_tiled(): tests compare the kernels; STRATA_QSA_TILED=0 keeps the warp-per-block scoring kernel and
// the per-thread-range top-k
bool g_qsa_score_tiled = [] { const char* v = std::getenv("STRATA_QSA_TILED"); return !(v && std::atoi(v) == 0); }();
}  // namespace

void q4_qsa_score_tiled(bool on) { g_qsa_score_tiled = on; }

void q4_qsa_score(const float* idx_q, const float* idx_pool, float* score, int score_stride,
                  int max_blocks, int idx_heads, int idx_dim, int idx_block,
                  int64_t pos, int rows, void* stream, const long long* at) {
    if (rows <= 0 || max_blocks <= 0) return;
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
    if (q4_qsa_select_v2_enabled() &&
        q4_qsa_score_v2(idx_q, idx_pool, score, score_stride, max_blocks, idx_heads, idx_dim, idx_block,
                        pos, rows, stream, at)) {
        return;
    }
#elif defined(STRATA_USE_HIP) || defined(__HIPCC__)
    if (g_qsa_score_tiled &&
        q4_qsa_score_hip(idx_q, idx_pool, score, score_stride, max_blocks, idx_heads, idx_dim, idx_block,
                         pos, rows, stream, at)) {
        return;
    }
#endif
    if (g_qsa_score_tiled && idx_dim == 128 && rows >= 16) {
        const dim3 tiles(grid_div(max_blocks, kScB), grid_div(rows, kScT));
        q4_qsa_score_tiled_kernel<<<tiles, 256, 0, cs(stream)>>>(
            idx_q, idx_pool, score, score_stride, max_blocks, rows, idx_heads, idx_dim, idx_block, (long long) pos, at);
        launched("q4_qsa_score");
        return;
    }
    if (g_qsa_score_tiled && idx_dim == 128 && rows >= 2 && rows < 16) {
        const unsigned blocks = (unsigned) grid_div(max_blocks, 8);
        if (rows <= 4) {
            q4_qsa_score_small_tiled_kernel<4><<<blocks, 256, 0, cs(stream)>>>(
                idx_q, idx_pool, score, score_stride, max_blocks, rows, idx_heads, idx_block, (long long) pos, at);
        } else {
            q4_qsa_score_small_tiled_kernel<8><<<blocks, 256, 0, cs(stream)>>>(
                idx_q, idx_pool, score, score_stride, max_blocks, rows, idx_heads, idx_block, (long long) pos, at);
        }
        launched("q4_qsa_score");
        return;
    }
    const dim3 blocks(grid_div(max_blocks, 8), rows);
    q4_qsa_score_kernel<<<blocks, 256, 0, cs(stream)>>>(
        idx_q, idx_pool, score, score_stride, max_blocks, idx_heads, idx_dim, idx_block, (long long) pos, at);
    launched("q4_qsa_score");
}

void q4_qsa_topk(const float* score, int score_stride, int32_t* sel_ids, int sel_cap, int32_t* sel_count,
                 int top_blocks, int idx_block, int64_t pos, int rows, void* stream, const long long* at,
                 uint32_t* sel_mask, int mask_words) {
    if (rows <= 0) return;
    const bool want_mask = (sel_mask != nullptr && mask_words > 0);
    if (!want_mask && sel_ids == nullptr) {
        throw std::invalid_argument("q4_qsa_topk: sel_ids and sel_mask cannot both be null");
    }
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
    if (!want_mask && q4_qsa_select_v2_enabled() &&
        q4_qsa_topk_v2(score, score_stride, sel_ids, sel_cap, sel_count, top_blocks, idx_block, pos, rows, stream,
                       at)) {
        return;
    }
#endif
    if (want_mask || g_qsa_score_tiled) {
        q4_qsa_topk_coal_kernel<<<rows, 256, 0, cs(stream)>>>(
            score, score_stride, sel_ids, sel_cap, sel_count, top_blocks, idx_block, (long long) pos, at,
            want_mask ? sel_mask : nullptr, want_mask ? mask_words : 0);
        launched("q4_qsa_topk");
        return;
    }
    q4_qsa_topk_kernel<<<rows, 256, 0, cs(stream)>>>(
        score, score_stride, sel_ids, sel_cap, sel_count, top_blocks, idx_block, (long long) pos, at);
    launched("q4_qsa_topk");
}

namespace {
__device__ __forceinline__ void qsa_copy_row(uint8_t* dst, const uint8_t* src, int bytes, int lane) {
    if ((bytes & 15) == 0) {
        const uint4* s4 = (const uint4*) src;
        uint4* d4 = (uint4*) dst;
        for (int i = lane; i < (bytes >> 4); i += 32) d4[i] = s4[i];
    } else {
        for (int i = lane; i < bytes; i += 32) dst[i] = src[i];
    }
}

// Row r of `src` into row k of `dst`, by a warp.  q4: src holds Q4_0 rows (K in plane 0, V in plane 2), each written
// as Q8_0 codes and scales exactly as dequant_q4_to_q8_kernel writes them (one Q4_0 block a lane).
__device__ __forceinline__ void qsa_copy_cell(const KvRows& dst, long long k, const KvRows& src, long long r,
                                              const KvRowSize& sz, bool q4, int lane) {
    if (!q4) {
#pragma unroll
        for (int i = 0; i < 4; ++i)
            if (sz.rb[i] > 0) qsa_copy_row((uint8_t*) dst.p[i] + k * sz.rb[i], src.p[i] + r * sz.rb[i], sz.rb[i], lane);
        return;
    }
    const uint8_t q4_mask = sz.q4_mask ? sz.q4_mask : 0x3u;
#pragma unroll
    for (int h = 0; h < 4; h += 2) {
        if ((q4_mask & (1u << (h >> 1))) == 0u) {
            if (sz.rb[h] > 0) qsa_copy_row((uint8_t*) dst.p[h] + k * sz.rb[h], src.p[h] + r * sz.rb[h], sz.rb[h], lane);
            if (sz.rb[h + 1] > 0)
                qsa_copy_row((uint8_t*) dst.p[h + 1] + k * sz.rb[h + 1], src.p[h + 1] + r * sz.rb[h + 1], sz.rb[h + 1], lane);
            continue;
        }
        const uint8_t* in = src.p[h] + r * sz.q4;
        int8_t* codes = (int8_t*) dst.p[h] + k * sz.rb[h];
        uint16_t* scales = (uint16_t*) (dst.p[h + 1] + k * sz.rb[h + 1]);
        const int nb = sz.rb[h + 1] / (int) sizeof(uint16_t);
        for (int b = lane; b < nb; b += 32) {
            const uint8_t* blk = in + (size_t) b * 18;   // block_q4_0: fp16 d, then 16 bytes of nibbles
            scales[b] = (uint16_t) (blk[0] | (blk[1] << 8));
            int8_t* cr = codes + b * 32;
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                const uint8_t byte = blk[2 + j];
                cr[j] = (int8_t) ((int) (byte & 0x0F) - 8);
                cr[j + 16] = (int8_t) ((int) (byte >> 4) - 8);
            }
        }
    }
}

// One warp a selected cell: the first warp to stamp cell c with this epoch copies its K/V row into row c of the
// staging arrays, from the VRAM ring where the ring still holds it (c >= ring_lo), else from the pinned host copy
// through its device mapping.  The warps that find the stamp already set leave it to that one.
__global__ void q4_qsa_gather_kernel(const int32_t* __restrict__ sel_ids, int sel_cap,
                                     const int32_t* __restrict__ sel_count, int rows, uint32_t* __restrict__ stamp,
                                     uint32_t epoch, long long ring_lo, int ring, KvRows dev, KvRows host, KvRows dst,
                                     KvRowSize sz) {
    const long long w = ((long long) blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    const long long t = w / sel_cap;
    const int j = (int) (w - t * sel_cap);
    if (t >= rows || j >= sel_count[t]) return;
    const long long c = sel_ids[t * sel_cap + j];
    uint32_t old = 0;
    if (lane == 0) old = atomicExch(stamp + c, epoch);
    old = __shfl_sync(0xffffffffu, old, 0);
    if (old == epoch) return;
    const bool hit = c >= ring_lo;
    qsa_copy_cell(dst, c, hit ? dev : host, hit ? c % ring : c, sz, !hit && sz.q4 > 0, lane);
}

// One warp a selected cell: row t * sel_cap + j of `dst` takes cell sel_ids[t, j] from the ring (c >= ring_lo), else
// from the layer's cache of older cells where it holds that cell (slot_cell[cell_slot[c]] == c), else from pinned RAM;
// `slots` [t, j] names that row, for the attend that reads `dst` through it.
__global__ void q4_qsa_gather_slots_kernel(const int32_t* __restrict__ sel_ids, int sel_cap,
                                           const int32_t* __restrict__ sel_count, int rows, long long ring_lo,
                                           int ring, KvRows dev, KvRows host, KvRows dst,
                                           int32_t* __restrict__ slots, KvRowSize sz, QsaMissCache mc) {
    const long long w = ((long long) blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    const long long t = w / sel_cap;
    const int j = (int) (w - t * sel_cap);
    if (t >= rows || j >= sel_count[t]) return;
    const long long k = t * sel_cap + j;
    const long long c = sel_ids[k];
    if (c < 0) return;
    const KvRows* src = &host;
    long long r = c;
    bool q4 = sz.q4 > 0;
    if (c >= ring_lo) {
        src = &dev;
        r = c % ring;
        q4 = false;
    } else if (mc.rows > 0) {
        const int s = mc.cell_slot[c];
        if (s >= 0 && s < mc.rows && mc.slot_cell[s] == (int32_t) c) {
            src = &mc.buf;
            r = s;
            q4 = false;
        }
    }
    qsa_copy_cell(dst, k, *src, r, sz, q4, lane);
    if (lane == 0) slots[k] = (int32_t) k;
}

// After the gather: each cell it read from pinned RAM (older than the ring, not in the cache), once a call (the stamp),
// takes the next slot of the layer's cache, copied from the row the gather put it in.  At most mc.rows a call
// (*mc.added counts them, zeroed before), so that no two cells of a call take one slot.
__global__ void q4_qsa_cache_add_kernel(const int32_t* __restrict__ sel_ids, int sel_cap,
                                        const int32_t* __restrict__ sel_count, int rows, long long ring_lo,
                                        uint32_t* __restrict__ stamp, uint32_t epoch, KvRows dst, KvRowSize sz,
                                        QsaMissCache mc) {
    const long long w = ((long long) blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    const long long t = w / sel_cap;
    const int j = (int) (w - t * sel_cap);
    if (t >= rows || j >= sel_count[t]) return;
    const long long k = t * sel_cap + j;
    const long long c = sel_ids[k];
    if (c < 0 || c >= ring_lo) return;
    int s = -1;
    if (lane == 0 && atomicExch(stamp + c, epoch) != epoch) {
        const int cur = atomicOr(mc.cell_slot + c, 0);
        if (!(cur >= 0 && cur < mc.rows && atomicOr(mc.slot_cell + cur, 0) == (int32_t) c)) {
            if (atomicAdd(mc.added, 1u) < (unsigned) mc.rows) {
                s = (int) (atomicAdd(mc.clock, 1u) % (unsigned) mc.rows);
                atomicExch(mc.slot_cell + s, -1);
            }
        }
    }
    s = __shfl_sync(0xffffffffu, s, 0);
    if (s < 0) return;
    qsa_copy_cell(mc.buf, s, dst, k, sz, false, lane);
    __syncwarp();
    __threadfence();
    if (lane == 0) {
        atomicExch(mc.slot_cell + s, (int32_t) c);
        atomicExch(mc.cell_slot + c, s);
    }
}
}  // namespace

void q4_qsa_gather_slots(const int32_t* sel_ids, int sel_cap, const int32_t* sel_count, int rows, long long ring_lo,
                         int ring, KvRows dev, KvRows host, KvRows dst, int32_t* slots, KvRowSize sz, void* stream,
                         const QsaMissCache* mc, uint32_t* stamp, uint32_t epoch) {
    if (rows <= 0 || sel_cap <= 0) return;
    const long long warps = (long long) rows * sel_cap;
    const int threads = 256;
    const unsigned blocks = (unsigned) ((warps * 32 + threads - 1) / threads);
    const QsaMissCache none{};
    const bool cache = mc && mc->rows > 0 && stamp;
    q4_qsa_gather_slots_kernel<<<blocks, threads, 0, cs(stream)>>>(sel_ids, sel_cap, sel_count, rows, ring_lo, ring,
                                                                  dev, host, dst, slots, sz, cache ? *mc : none);
    if (!cache) {
        launched("q4_qsa_gather_slots");
        return;
    }
    (void) cudaMemsetAsync(mc->added, 0, sizeof(uint32_t), cs(stream));   // an error shows in launched()
    q4_qsa_cache_add_kernel<<<blocks, threads, 0, cs(stream)>>>(sel_ids, sel_cap, sel_count, rows, ring_lo, stamp,
                                                               epoch, dst, sz, *mc);
    launched("q4_qsa_gather_slots");
}

void q4_qsa_gather(const int32_t* sel_ids, int sel_cap, const int32_t* sel_count, int rows, uint32_t* stamp,
                   uint32_t epoch, long long ring_lo, int ring, KvRows dev, KvRows host, KvRows dst, KvRowSize sz,
                   void* stream) {
    if (rows <= 0 || sel_cap <= 0) return;
    const long long warps = (long long) rows * sel_cap;
    const int threads = 256;
    const long long blocks = (warps * 32 + threads - 1) / threads;
    q4_qsa_gather_kernel<<<(unsigned) blocks, threads, 0, cs(stream)>>>(sel_ids, sel_cap, sel_count, rows, stamp,
                                                                       epoch, ring_lo, ring, dev, host, dst, sz);
    launched("q4_qsa_gather");
}

namespace {
bool g_qsa_g8 = true;   // q4_qsa_attend_g8(): tests compare the two batch instances
}  // namespace

void q4_qsa_attend_g8(bool on) { g_qsa_g8 = on; }

void q4_qsa_attend(const float* q, const uint16_t* keys, const uint16_t* vals, Kvq8 kq8, Kvq8 vq8,
                   const int32_t* sel_ids, int sel_cap, const int32_t* sel_count,
                   float* out, float* part_buf, size_t part_floats,
                   int dim, int n_head, int n_kv, int rows, float scale, int ring, void* stream) {
    if (rows <= 0) return;
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
    if (q4_qsa_v3_enabled() &&
        q4_qsa_attend_v3(q, keys, vals, kq8, vq8, nullptr, nullptr, sel_ids, sel_cap, sel_count,
                         out, part_buf, part_floats, dim, n_head, n_kv, rows, scale, ring, stream)) {
        return;
    }
#elif defined(STRATA_USE_HIP) || defined(__HIPCC__)
    if (g_qsa_g8 &&
        q4_qsa_attend_hip(q, keys, vals, kq8, vq8, sel_ids, sel_cap, sel_count,
                          out, dim, n_head, n_kv, rows, scale, ring, stream)) {
        return;
    }
#endif
    const int G = n_head / n_kv;
    if (dim <= 0 || dim > 256 || (dim % 32) != 0 || G < 1 || G > 16 || n_head % n_kv != 0)
        throw std::invalid_argument("q4_qsa_attend: unsupported head geometry");
    const bool is_q8 = (kq8.codes != nullptr && vq8.codes != nullptr);
#if defined(STRATA_USE_HIP) || defined(__HIPCC__)
    if (!is_q8 && ring == 0 && dim == 256 && G == 8 && rows <= 16 && part_buf != nullptr &&
        q4_hip_is_wave32() && q4_hip_qsa_tiled_enabled()) {
        int mq_splits = 0;
        if (q4_hip_launch_qsa_mq_wmma<true, false>(
                q, keys, vals, nullptr, nullptr, nullptr, 0ll, sel_ids, sel_cap, sel_count,
                part_buf, part_floats, sel_cap, n_head, n_kv, rows, scale, mq_splits, cs(stream))) {
            const size_t acc_f = (size_t) rows * (size_t) n_head * (size_t) mq_splits * 256u;
            const size_t ml_f = (size_t) rows * (size_t) n_head * (size_t) mq_splits;
            q4_qsa_merge_kernel<false><<<dim3((unsigned) n_head, (unsigned) rows), 256, 0, cs(stream)>>>(
                part_buf, part_buf + acc_f, part_buf + acc_f + ml_f, out, nullptr, nullptr, mq_splits, dim, n_head);
            launched("q4_hip_qsa_attend_mq_wmma");
            return;
        }
        const int g_grp = (rows <= 2) ? 2 : 4;
        const int max_tiles = std::max(1, (sel_cap + 255) / 256);
        const int n_splits = std::min((rows <= 2) ? 8 : 4, max_tiles);
        const size_t acc_f = (size_t) rows * (size_t) n_head * (size_t) n_splits * 256u;
        const size_t ml_f = (size_t) rows * (size_t) n_head * (size_t) n_splits;
        if (part_floats >= acc_f + 2u * ml_f) {
            float* part_acc = part_buf;
            float* part_m = part_buf + acc_f;
            float* part_l = part_m + ml_f;
            const QsaSegRowMap no_map{};
            const dim3 grid((unsigned) n_splits, (unsigned) (n_head / g_grp), (unsigned) rows);
            if (g_grp == 2) {
                q4_hip_qsa_attend_tiled_kernel<2, true, false><<<grid, 256, 0, cs(stream)>>>(
                    q, keys, vals, nullptr, no_map, nullptr, 0ll, sel_ids, sel_cap, sel_count,
                    part_acc, part_m, part_l, n_splits, dim, n_head, n_kv, scale);
            } else {
                q4_hip_qsa_attend_tiled_kernel<4, true, false><<<grid, 256, 0, cs(stream)>>>(
                    q, keys, vals, nullptr, no_map, nullptr, 0ll, sel_ids, sel_cap, sel_count,
                    part_acc, part_m, part_l, n_splits, dim, n_head, n_kv, scale);
            }
            q4_qsa_merge_kernel<false><<<dim3((unsigned) n_head, (unsigned) rows), 256, 0, cs(stream)>>>(
                part_acc, part_m, part_l, out, nullptr, nullptr, n_splits, dim, n_head);
            launched("q4_hip_qsa_attend_tiled");
            return;
        }
    }
#endif
    int chunk_len = kQsaChunk;
    int n_chunks = (sel_cap + chunk_len - 1) / chunk_len;
#if defined(STRATA_USE_HIP) || defined(__HIPCC__)
    // On 40-CU Strix Halo (gfx1151), sel_cap ~ 2051 gives 33*2 = 66 CTAs (1.65 waves -> 35% wave-2 tail waste).
    // Picking 40 chunks (chunk_len = 52) gives 80 CTAs = 2.0 exact waves when part_buf has room.
    if (rows == 1 && n_kv == 2 && sel_cap > 1280 && sel_cap <= 2560 && part_buf != nullptr) {
        const int cand_chunks = 40;
        const int cand_len = (sel_cap + cand_chunks - 1) / cand_chunks;
        const size_t cand_need = (size_t) n_head * (size_t) cand_chunks * (size_t) (dim + 2);
        if (cand_len <= kQsaChunk && part_floats >= cand_need) {
            chunk_len = cand_len;
            n_chunks = cand_chunks;
        }
    }
#endif
    const size_t acc_floats = (size_t) rows * n_head * n_chunks * dim;
    const size_t ml_floats = (size_t) rows * n_head * n_chunks;
    const size_t need_floats = acc_floats + 2 * ml_floats;

    if (rows <= 16 && part_buf != nullptr && part_floats >= need_floats) {
        float* part_acc = part_buf;
        float* part_m = part_buf + acc_floats;
        float* part_l = part_m + ml_floats;
        const dim3 blocks(n_chunks, n_kv, rows);
        if (is_q8) {
            if (G <= 8)
                q4_qsa_attend_split_kernel<true, 8><<<blocks, 256, 0, cs(stream)>>>(
                    q, nullptr, nullptr, kq8, vq8, sel_ids, sel_cap, sel_count,
                    part_acc, part_m, part_l, n_chunks, chunk_len, dim, n_head, n_kv, scale, ring);
            else
                q4_qsa_attend_split_kernel<true, 16><<<blocks, 256, 0, cs(stream)>>>(
                    q, nullptr, nullptr, kq8, vq8, sel_ids, sel_cap, sel_count,
                    part_acc, part_m, part_l, n_chunks, chunk_len, dim, n_head, n_kv, scale, ring);
        } else {
            if (G <= 8)
                q4_qsa_attend_split_kernel<false, 8><<<blocks, 256, 0, cs(stream)>>>(
                    q, keys, vals, Kvq8{}, Kvq8{}, sel_ids, sel_cap, sel_count,
                    part_acc, part_m, part_l, n_chunks, chunk_len, dim, n_head, n_kv, scale, ring);
            else
                q4_qsa_attend_split_kernel<false, 16><<<blocks, 256, 0, cs(stream)>>>(
                    q, keys, vals, Kvq8{}, Kvq8{}, sel_ids, sel_cap, sel_count,
                    part_acc, part_m, part_l, n_chunks, chunk_len, dim, n_head, n_kv, scale, ring);
        }
        q4_qsa_merge_kernel<false><<<dim3(n_head, rows), 256, 0, cs(stream)>>>(
            part_acc, part_m, part_l, out, nullptr, nullptr, n_chunks, dim, n_head);
    } else {
        const dim3 blocks(n_kv, rows);
        if (G == 8 && g_qsa_g8) {
            if (is_q8)
                q4_qsa_attend_batch_kernel<true, 8, true><<<blocks, 256, 0, cs(stream)>>>(
                    q, nullptr, nullptr, kq8, vq8, sel_ids, sel_cap, sel_count,
                    out, dim, n_head, n_kv, scale, ring);
            else
                q4_qsa_attend_batch_kernel<false, 8, true><<<blocks, 256, 0, cs(stream)>>>(
                    q, keys, vals, Kvq8{}, Kvq8{}, sel_ids, sel_cap, sel_count,
                    out, dim, n_head, n_kv, scale, ring);
        } else if (is_q8) {
            if (G <= 8)
                q4_qsa_attend_batch_kernel<true, 8><<<blocks, 256, 0, cs(stream)>>>(
                    q, nullptr, nullptr, kq8, vq8, sel_ids, sel_cap, sel_count,
                    out, dim, n_head, n_kv, scale, ring);
            else
                q4_qsa_attend_batch_kernel<true, 16><<<blocks, 256, 0, cs(stream)>>>(
                    q, nullptr, nullptr, kq8, vq8, sel_ids, sel_cap, sel_count,
                    out, dim, n_head, n_kv, scale, ring);
        } else {
            if (G <= 8)
                q4_qsa_attend_batch_kernel<false, 8><<<blocks, 256, 0, cs(stream)>>>(
                    q, keys, vals, Kvq8{}, Kvq8{}, sel_ids, sel_cap, sel_count,
                    out, dim, n_head, n_kv, scale, ring);
            else
                q4_qsa_attend_batch_kernel<false, 16><<<blocks, 256, 0, cs(stream)>>>(
                    q, keys, vals, Kvq8{}, Kvq8{}, sel_ids, sel_cap, sel_count,
                    out, dim, n_head, n_kv, scale, ring);
        }
    }
    launched("q4_qsa_attend");
}

#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
bool q4_qsa_attend_gated_try(const float* q, const uint16_t* keys, const uint16_t* vals, Kvq8 kq8, Kvq8 vq8,
                             const int32_t* sel_ids, int sel_cap, const int32_t* sel_count,
                             float* out, const float* qg, void* q8_out, float* part_buf, size_t part_floats,
                             int dim, int n_head, int n_kv, int rows, float scale, int ring, void* stream) {
    if (rows <= 0 || rows > 16 || part_buf == nullptr || qg == nullptr) return false;
    if (dim <= 0 || dim > 256 || (dim % 32) != 0 || n_kv <= 0 || n_head % n_kv != 0) return false;
    const int G = n_head / n_kv;
    if (G < 1 || G > 16) return false;
    const bool is_q8 = (kq8.codes != nullptr && vq8.codes != nullptr);
#if defined(STRATA_USE_HIP) || defined(__HIPCC__)
    if (!is_q8 && ring == 0 && dim == 256 && G == 8 &&
        q4_hip_is_wave32() && q4_hip_qsa_tiled_enabled()) {
        int mq_splits = 0;
        if (q4_hip_launch_qsa_mq_wmma<true, false>(
                q, keys, vals, nullptr, nullptr, nullptr, 0ll, sel_ids, sel_cap, sel_count,
                part_buf, part_floats, sel_cap, n_head, n_kv, rows, scale, mq_splits, cs(stream))) {
            const size_t acc_f = (size_t) rows * (size_t) n_head * (size_t) mq_splits * 256u;
            const size_t ml_f = (size_t) rows * (size_t) n_head * (size_t) mq_splits;
            q4_qsa_merge_kernel<true><<<dim3((unsigned) n_head, (unsigned) rows), 256, 0, cs(stream)>>>(
                part_buf, part_buf + acc_f, part_buf + acc_f + ml_f, out, qg, static_cast<QB*>(q8_out),
                mq_splits, dim, n_head);
            launched("q4_hip_qsa_attend_gated_mq_wmma");
            return true;
        }
        const int g_grp = (rows <= 2) ? 2 : 4;
        const int max_tiles = std::max(1, (sel_cap + 255) / 256);
        const int n_splits = std::min((rows <= 2) ? 8 : 4, max_tiles);
        const size_t acc_f = (size_t) rows * (size_t) n_head * (size_t) n_splits * 256u;
        const size_t ml_f = (size_t) rows * (size_t) n_head * (size_t) n_splits;
        if (part_floats >= acc_f + 2u * ml_f) {
            float* part_acc = part_buf;
            float* part_m = part_buf + acc_f;
            float* part_l = part_m + ml_f;
            const QsaSegRowMap no_map{};
            const dim3 grid((unsigned) n_splits, (unsigned) (n_head / g_grp), (unsigned) rows);
            if (g_grp == 2) {
                q4_hip_qsa_attend_tiled_kernel<2, true, false><<<grid, 256, 0, cs(stream)>>>(
                    q, keys, vals, nullptr, no_map, nullptr, 0ll, sel_ids, sel_cap, sel_count,
                    part_acc, part_m, part_l, n_splits, dim, n_head, n_kv, scale);
            } else {
                q4_hip_qsa_attend_tiled_kernel<4, true, false><<<grid, 256, 0, cs(stream)>>>(
                    q, keys, vals, nullptr, no_map, nullptr, 0ll, sel_ids, sel_cap, sel_count,
                    part_acc, part_m, part_l, n_splits, dim, n_head, n_kv, scale);
            }
            q4_qsa_merge_kernel<true><<<dim3((unsigned) n_head, (unsigned) rows), 256, 0, cs(stream)>>>(
                part_acc, part_m, part_l, out, qg, static_cast<QB*>(q8_out), n_splits, dim, n_head);
            launched("q4_hip_qsa_attend_gated_tiled");
            return true;
        }
    }
#endif
    int chunk_len = kQsaChunk;
    int n_chunks = (sel_cap + chunk_len - 1) / chunk_len;
#if defined(STRATA_USE_HIP) || defined(__HIPCC__)
    if (rows == 1 && n_kv == 2 && sel_cap > 1280 && sel_cap <= 2560) {
        const int cand_chunks = 40;
        const int cand_len = (sel_cap + cand_chunks - 1) / cand_chunks;
        const size_t cand_need = (size_t) n_head * (size_t) cand_chunks * (size_t) (dim + 2);
        if (cand_len <= kQsaChunk && part_floats >= cand_need) {
            chunk_len = cand_len;
            n_chunks = cand_chunks;
        }
    }
#endif
    const size_t acc_floats = (size_t) rows * (size_t) n_head * (size_t) n_chunks * (size_t) dim;
    const size_t ml_floats = (size_t) rows * (size_t) n_head * (size_t) n_chunks;
    if (part_floats < acc_floats + 2 * ml_floats) return false;

    float* part_acc = part_buf;
    float* part_m = part_buf + acc_floats;
    float* part_l = part_m + ml_floats;
    const dim3 blocks(n_chunks, n_kv, rows);
    if (is_q8) {
        if (G <= 8)
            q4_qsa_attend_split_kernel<true, 8><<<blocks, 256, 0, cs(stream)>>>(
                q, nullptr, nullptr, kq8, vq8, sel_ids, sel_cap, sel_count,
                part_acc, part_m, part_l, n_chunks, chunk_len, dim, n_head, n_kv, scale, ring);
        else
            q4_qsa_attend_split_kernel<true, 16><<<blocks, 256, 0, cs(stream)>>>(
                q, nullptr, nullptr, kq8, vq8, sel_ids, sel_cap, sel_count,
                part_acc, part_m, part_l, n_chunks, chunk_len, dim, n_head, n_kv, scale, ring);
    } else {
        if (G <= 8)
            q4_qsa_attend_split_kernel<false, 8><<<blocks, 256, 0, cs(stream)>>>(
                q, keys, vals, Kvq8{}, Kvq8{}, sel_ids, sel_cap, sel_count,
                part_acc, part_m, part_l, n_chunks, chunk_len, dim, n_head, n_kv, scale, ring);
        else
            q4_qsa_attend_split_kernel<false, 16><<<blocks, 256, 0, cs(stream)>>>(
                q, keys, vals, Kvq8{}, Kvq8{}, sel_ids, sel_cap, sel_count,
                part_acc, part_m, part_l, n_chunks, chunk_len, dim, n_head, n_kv, scale, ring);
    }
    q4_qsa_merge_kernel<true><<<dim3(n_head, rows), 256, 0, cs(stream)>>>(
        part_acc, part_m, part_l, out, qg, static_cast<QB*>(q8_out), n_chunks, dim, n_head);
    launched("q4_qsa_attend_gated");
    return true;
}

#if defined(STRATA_USE_HIP) || defined(__HIPCC__)
bool q4_hip_dense_attend_gated_try(const float* q, const uint16_t* keys, const uint16_t* vals,
                                   long long pos, const long long* at, int max_cells,
                                   float* out, const float* qg, void* q8_out, float* part_buf, size_t part_floats,
                                   int dim, int n_head, int n_kv, int rows, float scale, void* stream) {
    if (!q4_hip_is_wave32() || !q4_hip_qsa_tiled_enabled()) return false;
    if (rows <= 0 || rows > 16 || !keys || !vals || !part_buf || dim != 256 || n_kv <= 0 || n_head % n_kv != 0)
        return false;
    const int G = n_head / n_kv;
    if (G != 8) return false;
    const int cap = (max_cells > 0) ? max_cells : (int) (pos + rows);
    if (cap <= 0) return false;
    {
        int mq_splits = 0;
        if (q4_hip_launch_qsa_mq_wmma<false, false>(
                q, keys, vals, nullptr, nullptr, at, pos, nullptr, 0, nullptr,
                part_buf, part_floats, cap, n_head, n_kv, rows, scale, mq_splits, cs(stream))) {
            const size_t acc_f = (size_t) rows * (size_t) n_head * (size_t) mq_splits * 256u;
            const size_t ml_f = (size_t) rows * (size_t) n_head * (size_t) mq_splits;
            if (qg != nullptr) {
                q4_qsa_merge_kernel<true><<<dim3((unsigned) n_head, (unsigned) rows), 256, 0, cs(stream)>>>(
                    part_buf, part_buf + acc_f, part_buf + acc_f + ml_f, out, qg, static_cast<QB*>(q8_out),
                    mq_splits, dim, n_head);
            } else {
                q4_qsa_merge_kernel<false><<<dim3((unsigned) n_head, (unsigned) rows), 256, 0, cs(stream)>>>(
                    part_buf, part_buf + acc_f, part_buf + acc_f + ml_f, out, nullptr, nullptr,
                    mq_splits, dim, n_head);
            }
            launched("q4_hip_dense_attend_gated_mq_wmma");
            return true;
        }
    }
    const int g_grp = (rows <= 2) ? 2 : 4;
    const int max_tiles = std::max(1, (cap + 255) / 256);
    const int n_splits = std::min((rows <= 2) ? 8 : 4, max_tiles);
    const size_t acc_f = (size_t) rows * (size_t) n_head * (size_t) n_splits * 256u;
    const size_t ml_f = (size_t) rows * (size_t) n_head * (size_t) n_splits;
    if (part_floats < acc_f + 2u * ml_f) return false;

    float* part_acc = part_buf;
    float* part_m = part_buf + acc_f;
    float* part_l = part_m + ml_f;
    const QsaSegRowMap no_map{};
    const dim3 grid((unsigned) n_splits, (unsigned) (n_head / g_grp), (unsigned) rows);
    if (g_grp == 2) {
        q4_hip_qsa_attend_tiled_kernel<2, false, false><<<grid, 256, 0, cs(stream)>>>(
            q, keys, vals, nullptr, no_map, at, pos, nullptr, 0, nullptr,
            part_acc, part_m, part_l, n_splits, dim, n_head, n_kv, scale);
    } else {
        q4_hip_qsa_attend_tiled_kernel<4, false, false><<<grid, 256, 0, cs(stream)>>>(
            q, keys, vals, nullptr, no_map, at, pos, nullptr, 0, nullptr,
            part_acc, part_m, part_l, n_splits, dim, n_head, n_kv, scale);
    }
    if (qg != nullptr) {
        q4_qsa_merge_kernel<true><<<dim3((unsigned) n_head, (unsigned) rows), 256, 0, cs(stream)>>>(
            part_acc, part_m, part_l, out, qg, static_cast<QB*>(q8_out), n_splits, dim, n_head);
    } else {
        q4_qsa_merge_kernel<false><<<dim3((unsigned) n_head, (unsigned) rows), 256, 0, cs(stream)>>>(
            part_acc, part_m, part_l, out, nullptr, nullptr, n_splits, dim, n_head);
    }
    launched("q4_hip_dense_attend_gated_tiled");
    return true;
}
#endif

namespace {
template <bool SEG>
__global__ void __launch_bounds__(256)
q4_attn_prep_f16_kernel(const float* __restrict__ qg, const float* __restrict__ kraw, const float* __restrict__ v,
                        const float* __restrict__ w_q_norm, const float* __restrict__ w_k_norm,
                        float* __restrict__ q_out, half* __restrict__ keys, half* __restrict__ vals,
                        const QsaSegSlot* __restrict__ d_slots, QsaSegRowMap row_map,
                        const float* __restrict__ idx_qraw, const float* __restrict__ w_idx_q_norm,
                        float* __restrict__ idx_q_out,
                        int dim, int n_head, int n_kv, int idx_heads, int idx_dim,
                        int n_rot, float theta_scale, long long pos, long long first,
                        float eps, const long long* __restrict__ at) {
    __shared__ float part[8];
    const int bx = (int) blockIdx.x;
    const int tok = (int) blockIdx.y;
    const int tid = (int) threadIdx.x;
    const long long dst_row = SEG ? at[2 * tok] : ((at ? at[0] : pos) + tok);
    const float p = SEG ? float(at[2 * tok + 1]) : float((at ? at[1] : first) + tok);
    const int half_rot = n_rot >> 1;

    if (bx < n_head) {
        const float* xr = qg + ((size_t) tok * (size_t) n_head + (size_t) bx) * (size_t) (2 * dim);
        const float xv = (tid < dim) ? xr[tid] : 0.0f;
        const float ss = block_sum_256(xv * xv, part);
        if (tid < dim) {
            const float scale = 1.0f / sqrtf(ss / float(dim) + eps);
            float val;
            if (tid >= n_rot) {
                val = w_q_norm ? (xv * scale * w_q_norm[tid]) : (xv * scale);
            } else {
                const int j = (tid < half_rot) ? tid : (tid - half_rot);
                const float theta = p * powf(theta_scale, float(j));
                const float x0 = w_q_norm ? (xr[j] * scale * w_q_norm[j]) : (xr[j] * scale);
                const float x1 = w_q_norm ? (xr[j + half_rot] * scale * w_q_norm[j + half_rot])
                                          : (xr[j + half_rot] * scale);
                val = (tid < half_rot) ? (x0 * cosf(theta) - x1 * sinf(theta))
                                       : (x0 * sinf(theta) + x1 * cosf(theta));
            }
            q_out[((size_t) tok * (size_t) n_head + (size_t) bx) * (size_t) dim + (size_t) tid] = val;
        }
    } else if (bx < n_head + n_kv) {
        const int kvh = bx - n_head;
        const size_t src_off = ((size_t) tok * (size_t) n_kv + (size_t) kvh) * (size_t) dim;
        const float* xr = kraw + src_off;
        const float xv = (tid < dim) ? xr[tid] : 0.0f;
        const float ss = block_sum_256(xv * xv, part);
        if (tid < dim) {
            const float scale = 1.0f / sqrtf(ss / float(dim) + eps);
            float kval;
            if (tid >= n_rot) {
                kval = w_k_norm ? (xv * scale * w_k_norm[tid]) : (xv * scale);
            } else {
                const int j = (tid < half_rot) ? tid : (tid - half_rot);
                const float theta = p * powf(theta_scale, float(j));
                const float x0 = w_k_norm ? (xr[j] * scale * w_k_norm[j]) : (xr[j] * scale);
                const float x1 = w_k_norm ? (xr[j + half_rot] * scale * w_k_norm[j + half_rot])
                                          : (xr[j + half_rot] * scale);
                kval = (tid < half_rot) ? (x0 * cosf(theta) - x1 * sinf(theta))
                                        : (x0 * sinf(theta) + x1 * cosf(theta));
            }
            const size_t dst_off = ((size_t) dst_row * (size_t) n_kv + (size_t) kvh) * (size_t) dim + (size_t) tid;
            half* k_dst = keys;
            half* v_dst = vals;
            if constexpr (SEG) {
                const QsaSegSlot sl = d_slots[row_map.slot[tok]];
                k_dst = static_cast<half*>(sl.k_primary);
                v_dst = static_cast<half*>(sl.v_primary);
            }
            k_dst[dst_off] = __float2half(kval);
            v_dst[dst_off] = __float2half(v[src_off + (size_t) tid]);
        }
    } else if (idx_qraw != nullptr) {
        const int ih = bx - n_head - n_kv;
        if (ih < idx_heads) {
            const float* xr = idx_qraw + ((size_t) tok * (size_t) idx_heads + (size_t) ih) * (size_t) idx_dim;
            const float xv = (tid < idx_dim) ? xr[tid] : 0.0f;
            const float ss = block_sum_256(xv * xv, part);
            if (tid < idx_dim) {
                const float scale = 1.0f / sqrtf(ss / float(idx_dim) + eps);
                float val;
                if (tid >= n_rot) {
                    val = w_idx_q_norm ? (xv * scale * w_idx_q_norm[tid]) : (xv * scale);
                } else {
                    const int j = (tid < half_rot) ? tid : (tid - half_rot);
                    const float theta = p * powf(theta_scale, float(j));
                    const float x0 = w_idx_q_norm ? (xr[j] * scale * w_idx_q_norm[j]) : (xr[j] * scale);
                    const float x1 = w_idx_q_norm ? (xr[j + half_rot] * scale * w_idx_q_norm[j + half_rot])
                                                  : (xr[j + half_rot] * scale);
                    val = (tid < half_rot) ? (x0 * cosf(theta) - x1 * sinf(theta))
                                           : (x0 * sinf(theta) + x1 * cosf(theta));
                }
                idx_q_out[((size_t) tok * (size_t) idx_heads + (size_t) ih) * (size_t) idx_dim + (size_t) tid] = val;
            }
        }
    }
}
}  // namespace

void q4_attn_prep_f16(const float* qg, const float* kraw, const float* v,
                      const float* w_q_norm, const float* w_k_norm,
                      float* q_out, uint16_t* keys, uint16_t* vals,
                      const float* idx_qraw, const float* w_idx_q_norm, float* idx_q_out,
                      int dim, int n_head, int n_kv, int idx_heads, int idx_dim,
                      int n_rot, float theta_scale, int64_t pos, int64_t first, int rows,
                      float eps, void* stream, const long long* at) {
    if (rows <= 0) return;
    const int bx_total = n_head + n_kv + (idx_qraw ? idx_heads : 0);
    const QsaSegRowMap empty_map{};
    q4_attn_prep_f16_kernel<false><<<dim3((unsigned) bx_total, (unsigned) rows), 256, 0, cs(stream)>>>(
        qg, kraw, v, w_q_norm, w_k_norm, q_out, reinterpret_cast<half*>(keys), reinterpret_cast<half*>(vals),
        nullptr, empty_map, idx_qraw, w_idx_q_norm, idx_q_out,
        dim, n_head, n_kv, idx_heads, idx_dim, n_rot, theta_scale, (long long) pos, (long long) first, eps, at);
    launched("q4_attn_prep_f16");
}

void q4_attn_prep_f16_seg(const float* qg, const float* kraw, const float* v,
                          const float* w_q_norm, const float* w_k_norm,
                          float* q_out, const QsaSegSlot* d_slots, QsaSegRowMap row_map,
                          const long long* at,
                          const float* idx_qraw, const float* w_idx_q_norm, float* idx_q_out,
                          int dim, int n_head, int n_kv, int idx_heads, int idx_dim,
                          int n_rot, float theta_scale, int rows, float eps, void* stream) {
    if (rows <= 0) return;
    const int bx_total = n_head + n_kv + (idx_qraw ? idx_heads : 0);
    q4_attn_prep_f16_kernel<true><<<dim3((unsigned) bx_total, (unsigned) rows), 256, 0, cs(stream)>>>(
        qg, kraw, v, w_q_norm, w_k_norm, q_out, nullptr, nullptr,
        d_slots, row_map, idx_qraw, w_idx_q_norm, idx_q_out,
        dim, n_head, n_kv, idx_heads, idx_dim, n_rot, theta_scale, 0LL, 0LL, eps, at);
    launched("q4_attn_prep_f16_seg");
}
#endif

void q4_mtp_eh_concat(const float* e, const float* h, const float* w_enorm, const float* w_hnorm,
                      float* eh_in, int n_embd, int hc, int rows, float eps, void* stream) {
    if (rows <= 0) return;
    q4_mtp_eh_concat_kernel<<<rows * hc, 256, 0, cs(stream)>>>(
        e, h, w_enorm, w_hnorm, eh_in, n_embd, hc, eps);
    launched("q4_mtp_eh_concat");
}

void q4_split_2d(const float* in, float* out_a, float* out_b, int na, int nb, int rows, void* stream) {
    if (rows <= 0) return;
    const size_t total = (size_t) rows * (na + nb);
    q4_split_2d_kernel<<<grid_div(total, 256), 256, 0, cs(stream)>>>(in, out_a, out_b, na, nb, rows);
    launched("q4_split_2d");
}

#if defined(STRATA_USE_HIP) || defined(__HIPCC__)
static int q4_hip_cu_count() noexcept;
#endif

void q4_gdn_decode_fused(const float* qkv_gate, const float* beta_alpha, const float* conv_w,
                         float* past, float* qkv_tmp, float* alpha_tmp, float* beta_tmp,
                         const float* dt, const float* a, float* state, const float* o_norm,
                         float* out, void* out_xq, int s_dim, int v_heads, int k_heads, int rows,
                         float eps, void* stream, void* snap_past, void* snap_state,
                         size_t stride, unsigned snaps, int snap_fmt, uint32_t* snap_ovf
#if defined(STRATA_USE_HIP) || defined(__HIPCC__)
                         , unsigned* pair_cnt
#endif
) {
    if (rows <= 0) return;
    if (s_dim != 128)
        throw std::invalid_argument("q4_gdn_decode_fused: requires s_dim == 128");
    const int conv_heads = 2 * k_heads + v_heads;
    const int conv_dim = conv_heads * s_dim;
    const unsigned sn_p = snap_past ? snaps : 0u;
    const unsigned sn_s = snap_state ? snaps : 0u;

#if defined(STRATA_USE_HIP) || defined(__HIPCC__)
    static const bool hip_gdn_1launch = []() {
        const char* v = std::getenv("STRATA_POLY_HIP_GDN_1LAUNCH");
        return !(v && v[0] == '0');
    }();
    if (hip_gdn_1launch && pair_cnt && rows >= 1 && rows <= 8 && !snap_past && !snap_state &&
        sn_p == 0u && sn_s == 0u && v_heads == 2 * k_heads && k_heads <= 16 &&
        q4_hip_is_wave32() && q4_hip_cu_count() >= (v_heads / 2)) {
        const SeqStates no_s{};
        if (rows == 1) {
            if (out_xq)
                q4_hip_gdn_decode_1launch_kernel<true, 0, 1><<<dim3((unsigned) v_heads, 1u), 256, 0, cs(stream)>>>(
                    qkv_gate, beta_alpha, conv_w, past, dt, a, state, o_norm, no_s, no_s,
                    out, (QB*) out_xq, pair_cnt, s_dim, v_heads, k_heads, 1, eps);
            else
                q4_hip_gdn_decode_1launch_kernel<false, 0, 1><<<dim3((unsigned) v_heads, 1u), 256, 0, cs(stream)>>>(
                    qkv_gate, beta_alpha, conv_w, past, dt, a, state, o_norm, no_s, no_s,
                    out, (QB*) nullptr, pair_cnt, s_dim, v_heads, k_heads, 1, eps);
        } else {
            if (out_xq)
                q4_hip_gdn_decode_1launch_kernel<true, 0, 8><<<dim3((unsigned) v_heads, 1u), 256, 0, cs(stream)>>>(
                    qkv_gate, beta_alpha, conv_w, past, dt, a, state, o_norm, no_s, no_s,
                    out, (QB*) out_xq, pair_cnt, s_dim, v_heads, k_heads, rows, eps);
            else
                q4_hip_gdn_decode_1launch_kernel<false, 0, 8><<<dim3((unsigned) v_heads, 1u), 256, 0, cs(stream)>>>(
                    qkv_gate, beta_alpha, conv_w, past, dt, a, state, o_norm, no_s, no_s,
                    out, (QB*) nullptr, pair_cnt, s_dim, v_heads, k_heads, rows, eps);
        }
        launched("q4_hip_gdn_decode_1launch");
        return;
    }
#endif

    launch_pdl(q4_gdn_conv_l2_gates_kernel, dim3(conv_heads + 1), dim3(s_dim), 0, cs(stream),
               qkv_gate, beta_alpha, conv_w, past, qkv_tmp, alpha_tmp, beta_tmp, dt, a,
               s_dim, k_heads, v_heads, rows, eps, snap_past, stride, sn_p, snap_fmt, snap_ovf);
    launched("q4_gdn_conv_l2_gates");

#if defined(STRATA_USE_HIP) || defined(__HIPCC__)
    if (rows <= 8 && !snap_state && sn_s == 0u && q4_hip_is_wave32()) {
        const SeqStates no_a{};
        const Q4GdnSegs no_b{};
        if (out_xq)
            q4_gdn_state_out_quant_hip_kernel<true, false, 0><<<dim3((unsigned) v_heads, 1u), 256, 0, cs(stream)>>>(
                qkv_tmp, alpha_tmp, beta_tmp, qkv_gate, o_norm, state, no_a, no_b, out, (QB*) out_xq,
                v_heads, k_heads, rows, eps);
        else
            q4_gdn_state_out_quant_hip_kernel<false, false, 0><<<dim3((unsigned) v_heads, 1u), 256, 0, cs(stream)>>>(
                qkv_tmp, alpha_tmp, beta_tmp, qkv_gate, o_norm, state, no_a, no_b, out, (QB*) nullptr,
                v_heads, k_heads, rows, eps);
        launched("q4_gdn_state_out_quant_hip");
        return;
    }
#endif

    const int columns = std::min(s_dim, 128 / WARP);
    const int blocks = v_heads * ((s_dim + columns - 1) / columns);
    const int threads = columns * WARP;
    launch_pdl(q4_gdn_state_reg_kernel<4>, dim3(blocks), dim3(threads), 0, cs(stream),
               qkv_tmp, alpha_tmp, beta_tmp, state, out, s_dim, v_heads, k_heads, rows, snap_state, stride, sn_s,
               snap_fmt, snap_ovf);
    launched("q4_gdn_state_reg");

    if (out_xq)
        launch_pdl(q4_gdn_out_sigmoid_quant_kernel<true>, dim3(rows * v_heads), dim3(s_dim), 0, cs(stream),
                   out, qkv_gate, o_norm, (QB*) out_xq, s_dim, v_heads, conv_dim, eps);
    else
        launch_pdl(q4_gdn_out_sigmoid_quant_kernel<false>, dim3(rows * v_heads), dim3(s_dim), 0, cs(stream),
                   out, qkv_gate, o_norm, (QB*) nullptr, s_dim, v_heads, conv_dim, eps);
    launched("q4_gdn_out_sigmoid_quant");
}

#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
void q4_gdn_decode_fused_ro(const float* qkv_gate, const float* beta_alpha, const float* conv_w,
                            const float* past, float* ro_raw_qkv, float* ro_qkv, float* ro_alpha, float* ro_beta,
                            const float* dt, const float* a, const float* state, const float* o_norm,
                            float* out, void* out_xq, int s_dim, int v_heads, int k_heads, int rows,
                            float eps, void* stream) {
    if (rows <= 0) return;
    if (s_dim != 128)
        throw std::invalid_argument("q4_gdn_decode_fused_ro: requires s_dim == 128");
    const int conv_heads = 2 * k_heads + v_heads;
    const int conv_dim = conv_heads * s_dim;

    launch_pdl(q4_gdn_conv_l2_gates_ro_kernel, dim3(conv_heads + 1), dim3(s_dim), 0, cs(stream),
               qkv_gate, beta_alpha, conv_w, past, ro_raw_qkv, ro_qkv, ro_alpha, ro_beta, dt, a,
               s_dim, k_heads, v_heads, rows, eps);
    launched("q4_gdn_conv_l2_gates_ro");

#if defined(STRATA_USE_HIP) || defined(__HIPCC__)
    if (rows <= 8 && q4_hip_is_wave32()) {
        const SeqStates no_a{};
        const Q4GdnSegs no_b{};
        if (out_xq)
            q4_gdn_state_out_quant_hip_kernel<true, true, 0><<<dim3((unsigned) v_heads, 1u), 256, 0, cs(stream)>>>(
                ro_qkv, ro_alpha, ro_beta, qkv_gate, o_norm, const_cast<float*>(state), no_a, no_b, out, (QB*) out_xq,
                v_heads, k_heads, rows, eps);
        else
            q4_gdn_state_out_quant_hip_kernel<false, true, 0><<<dim3((unsigned) v_heads, 1u), 256, 0, cs(stream)>>>(
                ro_qkv, ro_alpha, ro_beta, qkv_gate, o_norm, const_cast<float*>(state), no_a, no_b, out, (QB*) nullptr,
                v_heads, k_heads, rows, eps);
        launched("q4_gdn_state_out_quant_hip_ro");
        return;
    }
#endif

    const int columns = std::min(s_dim, 128 / WARP);
    const int blocks = v_heads * ((s_dim + columns - 1) / columns);
    const int threads = columns * WARP;
    launch_pdl(q4_gdn_state_reg_ro_kernel<4>, dim3(blocks), dim3(threads), 0, cs(stream),
               ro_qkv, ro_alpha, ro_beta, state, out, s_dim, v_heads, k_heads, rows);
    launched("q4_gdn_state_reg_ro");

    if (out_xq)
        launch_pdl(q4_gdn_out_sigmoid_quant_kernel<true>, dim3(rows * v_heads), dim3(s_dim), 0, cs(stream),
                   out, qkv_gate, o_norm, (QB*) out_xq, s_dim, v_heads, conv_dim, eps);
    else
        launch_pdl(q4_gdn_out_sigmoid_quant_kernel<false>, dim3(rows * v_heads), dim3(s_dim), 0, cs(stream),
                   out, qkv_gate, o_norm, (QB*) nullptr, s_dim, v_heads, conv_dim, eps);
    launched("q4_gdn_out_sigmoid_quant");
}

void q4_gdn_commit_all_layers(const Q4GdnRoLayer* d_layers, int n_layers,
                              int s_dim, int v_heads, int k_heads, int n_keep,
                              const Q4CommitPath* path, void* stream) {
    if (n_layers <= 0 || n_keep <= 0) return;
    if (s_dim != 128)
        throw std::invalid_argument("q4_gdn_commit_all_layers: requires s_dim == 128");
    const int columns = std::min(s_dim, 128 / WARP);
    const int state_blocks = v_heads * ((s_dim + columns - 1) / columns);
    const int conv_heads = 2 * k_heads + v_heads;
    const int threads = columns * WARP;   // 128 == s_dim
    Q4CommitPath p{};
    if (path) p = *path;
    q4_gdn_commit_all_layers_kernel<4><<<dim3((unsigned) (state_blocks + conv_heads), (unsigned) n_layers),
                                         dim3((unsigned) threads), 0, cs(stream)>>>(
        d_layers, s_dim, v_heads, k_heads, n_keep, state_blocks, p, path != nullptr);
    launched("q4_gdn_commit_all_layers");
}

void q4_gdn_decode_fused_ro_tree(const float* qkv_gate, const float* beta_alpha, const float* conv_w,
                                 const float* past, float* ro_raw_qkv, float* ro_qkv, float* ro_alpha, float* ro_beta,
                                 const float* dt, const float* a, const float* state, const float* o_norm,
                                 float* out, void* out_xq, const PolyTreeSpec* d_tree,
                                 int s_dim, int v_heads, int k_heads, int rows, float eps, void* stream) {
    if (rows <= 0) return;
    if (s_dim != 128 || rows > 8)
        throw std::invalid_argument("q4_gdn_decode_fused_ro_tree: requires s_dim == 128 and rows <= 8");
    const int conv_heads = 2 * k_heads + v_heads;
    const int conv_dim = conv_heads * s_dim;

    launch_pdl(q4_gdn_conv_l2_gates_ro_tree_kernel, dim3(conv_heads + 1), dim3(s_dim), 0, cs(stream),
               qkv_gate, beta_alpha, conv_w, past, ro_raw_qkv, ro_qkv, ro_alpha, ro_beta, dt, a, d_tree,
               s_dim, k_heads, v_heads, rows, eps);
    launched("q4_gdn_conv_l2_gates_ro_tree");

    const int columns = std::min(s_dim, 128 / WARP);
    const int blocks = v_heads * ((s_dim + columns - 1) / columns);
    const int threads = columns * WARP;
    launch_pdl(q4_gdn_state_reg_ro_tree_kernel<4>, dim3(blocks), dim3(threads), 0, cs(stream),
               ro_qkv, ro_alpha, ro_beta, state, out, d_tree, s_dim, v_heads, k_heads, rows);
    launched("q4_gdn_state_reg_ro_tree");

    if (out_xq)
        launch_pdl(q4_gdn_out_sigmoid_quant_kernel<true>, dim3(rows * v_heads), dim3(s_dim), 0, cs(stream),
                   out, qkv_gate, o_norm, (QB*) out_xq, s_dim, v_heads, conv_dim, eps);
    else
        launch_pdl(q4_gdn_out_sigmoid_quant_kernel<false>, dim3(rows * v_heads), dim3(s_dim), 0, cs(stream),
                   out, qkv_gate, o_norm, (QB*) nullptr, s_dim, v_heads, conv_dim, eps);
    launched("q4_gdn_out_sigmoid_quant");
}
#endif

void q4_gdn_decode_fused_seqs(const float* qkv_gate, const float* beta_alpha, const float* conv_w,
                              const SeqStates& seqs_conv, float* qkv_tmp, float* alpha_tmp, float* beta_tmp,
                              const float* dt, const float* a, const SeqStates& seqs_gdn, const float* o_norm,
                              float* out, void* out_xq, int s_dim, int v_heads, int k_heads, int rows,
                              float eps, void* stream) {
    if (rows <= 0) return;
    if (s_dim != 128)
        throw std::invalid_argument("q4_gdn_decode_fused_seqs: requires s_dim == 128");
    if (seqs_conv.n < 1 || seqs_conv.n > SeqStates::kMax || seqs_gdn.n != seqs_conv.n)
        throw std::invalid_argument("q4_gdn_decode_fused_seqs: 1 to 32 sequences");
    const int conv_heads = 2 * k_heads + v_heads;
    const int conv_dim = conv_heads * s_dim;

#if defined(STRATA_USE_HIP) || defined(__HIPCC__)
    static const bool hip_gdn_1launch = []() {
        const char* v = std::getenv("STRATA_POLY_HIP_GDN_1LAUNCH");
        return !(v && v[0] == '0');
    }();
    if (hip_gdn_1launch && seqs_gdn.n >= 2 && v_heads > 0 && k_heads > 0 && (v_heads % k_heads) == 0 &&
        q4_hip_is_wave32()) {
        bool ok_1l = true;
        int max_m = 0;
        for (int k = 0; k < seqs_gdn.n; ++k) {
            if (seqs_gdn.rows[k] > 8 || seqs_gdn.snap[k] != nullptr || seqs_conv.snap[k] != nullptr ||
                seqs_conv.first[k] != seqs_gdn.first[k] || seqs_conv.rows[k] != seqs_gdn.rows[k]) {
                ok_1l = false;
                break;
            }
            if (seqs_gdn.rows[k] > max_m) max_m = seqs_gdn.rows[k];
        }
        if (ok_1l && max_m >= 1) {
            if (max_m == 1) {
                if (out_xq)
                    q4_hip_gdn_decode_1launch_kernel<true, 1, 1><<<
                        dim3((unsigned) k_heads, (unsigned) seqs_gdn.n), 256, 0, cs(stream)>>>(
                        qkv_gate, beta_alpha, conv_w, nullptr, dt, a, nullptr, o_norm, seqs_conv, seqs_gdn,
                        out, (QB*) out_xq, nullptr, s_dim, v_heads, k_heads, 0, eps);
                else
                    q4_hip_gdn_decode_1launch_kernel<false, 1, 1><<<
                        dim3((unsigned) k_heads, (unsigned) seqs_gdn.n), 256, 0, cs(stream)>>>(
                        qkv_gate, beta_alpha, conv_w, nullptr, dt, a, nullptr, o_norm, seqs_conv, seqs_gdn,
                        out, (QB*) nullptr, nullptr, s_dim, v_heads, k_heads, 0, eps);
            } else {
                if (out_xq)
                    q4_hip_gdn_decode_1launch_kernel<true, 1, 8><<<
                        dim3((unsigned) k_heads, (unsigned) seqs_gdn.n), 256, 0, cs(stream)>>>(
                        qkv_gate, beta_alpha, conv_w, nullptr, dt, a, nullptr, o_norm, seqs_conv, seqs_gdn,
                        out, (QB*) out_xq, nullptr, s_dim, v_heads, k_heads, 0, eps);
                else
                    q4_hip_gdn_decode_1launch_kernel<false, 1, 8><<<
                        dim3((unsigned) k_heads, (unsigned) seqs_gdn.n), 256, 0, cs(stream)>>>(
                        qkv_gate, beta_alpha, conv_w, nullptr, dt, a, nullptr, o_norm, seqs_conv, seqs_gdn,
                        out, (QB*) nullptr, nullptr, s_dim, v_heads, k_heads, 0, eps);
            }
            launched("q4_hip_gdn_decode_1launch_seqs");
            return;
        }
    }
#endif

    launch_pdl(q4_gdn_conv_l2_gates_seqs_kernel, dim3((unsigned) (conv_heads + 1), (unsigned) seqs_conv.n),
               dim3((unsigned) s_dim), 0, cs(stream),
               qkv_gate, beta_alpha, conv_w, seqs_conv, qkv_tmp, alpha_tmp, beta_tmp, dt, a,
               s_dim, k_heads, v_heads, eps);
    launched("q4_gdn_conv_l2_gates_seqs");

#if defined(STRATA_USE_HIP) || defined(__HIPCC__)
    if (q4_hip_is_wave32()) {
        bool hip_fused_ok = true;
        for (int k = 0; k < seqs_gdn.n; ++k) {
            if (seqs_gdn.rows[k] > 8 || seqs_gdn.snap[k] != nullptr) {
                hip_fused_ok = false;
                break;
            }
        }
        if (hip_fused_ok) {
            const Q4GdnSegs no_b{};
            if (out_xq)
                q4_gdn_state_out_quant_hip_kernel<true, false, 1><<<
                    dim3((unsigned) v_heads, (unsigned) seqs_gdn.n), 256, 0, cs(stream)>>>(
                    qkv_tmp, alpha_tmp, beta_tmp, qkv_gate, o_norm, nullptr, seqs_gdn, no_b, out, (QB*) out_xq,
                    v_heads, k_heads, 0, eps);
            else
                q4_gdn_state_out_quant_hip_kernel<false, false, 1><<<
                    dim3((unsigned) v_heads, (unsigned) seqs_gdn.n), 256, 0, cs(stream)>>>(
                    qkv_tmp, alpha_tmp, beta_tmp, qkv_gate, o_norm, nullptr, seqs_gdn, no_b, out, (QB*) nullptr,
                    v_heads, k_heads, 0, eps);
            launched("q4_gdn_state_out_quant_hip_seqs");
            return;
        }
    }
#endif

    const int columns = std::min(s_dim, 128 / WARP);
    const int blocks = v_heads * ((s_dim + columns - 1) / columns);
    const int threads = columns * WARP;
    launch_pdl(q4_gdn_state_reg_seqs_kernel<4>, dim3((unsigned) blocks, (unsigned) seqs_gdn.n),
               dim3((unsigned) threads), 0, cs(stream),
               qkv_tmp, alpha_tmp, beta_tmp, seqs_gdn, out, s_dim, v_heads, k_heads);
    launched("q4_gdn_state_reg_seqs");

    if (out_xq)
        launch_pdl(q4_gdn_out_sigmoid_quant_kernel<true>, dim3((unsigned) (rows * v_heads)), dim3((unsigned) s_dim),
                   0, cs(stream), out, qkv_gate, o_norm, (QB*) out_xq, s_dim, v_heads, conv_dim, eps);
    else
        launch_pdl(q4_gdn_out_sigmoid_quant_kernel<false>, dim3((unsigned) (rows * v_heads)), dim3((unsigned) s_dim),
                   0, cs(stream), out, qkv_gate, o_norm, (QB*) nullptr, s_dim, v_heads, conv_dim, eps);
    launched("q4_gdn_out_sigmoid_quant");
}

void q4_swiglu_clamp_q8_1(const float* gate, const float* up, void* q8, int n, int rows, float limit, void* stream) {
    if (rows <= 0) return;
    if (n % 32 != 0) throw std::invalid_argument("q4_swiglu_clamp_q8_1: requires n % 32 == 0");
    launch_pdl(q4_swiglu_clamp_q8_1_kernel, dim3(grid_div(n, 256), rows), dim3(256), 0, cs(stream),
               gate, up, (QB*) q8, n, limit);
    launched("q4_swiglu_clamp_q8_1");
}

template <int MAX_T, bool PLANES = false>
void launch_gr_down_q8(const void* w, const void* xn_xq, float* lo, void* lo_xq, float* inject, unsigned* q8_cnt,
                       int n_out, int hc_dim, int hc_lr, int hc, int rows, void* stream) {
    if (lo_xq) {
        launch_pdl(q4_gr_down_q8_kernel<MAX_T, true, PLANES>, dim3(n_out), dim3(128), 0, cs(stream),
                   (const Q80B*) w, (const QB*) xn_xq, lo, (QB*) lo_xq, inject, q8_cnt, n_out, hc_dim, hc_lr, hc, rows);
    } else {
        launch_pdl(q4_gr_down_q8_kernel<MAX_T, false, PLANES>, dim3(n_out), dim3(128), 0, cs(stream),
                   (const Q80B*) w, (const QB*) xn_xq, lo, (QB*) nullptr, inject, (unsigned*) nullptr, n_out, hc_dim, hc_lr, hc, rows);
    }
}

template <int MAX_T>
void launch_gr_down_q6k(const void* w, const void* xn_xq, float* lo, void* lo_xq, float* inject, unsigned* q8_cnt,
                        int n_out, int hc_dim, int hc_lr, int hc, int rows, void* stream) {
    if (lo_xq)
        launch_pdl(q4_gr_down_q6k_kernel<MAX_T, true>, dim3(n_out), dim3(128), 0, cs(stream),
                   (const Q6KB*) w, (const QB*) xn_xq, lo, (QB*) lo_xq, inject, q8_cnt, hc_dim, hc_lr, hc, rows);
    else
        launch_pdl(q4_gr_down_q6k_kernel<MAX_T, false>, dim3(n_out), dim3(128), 0, cs(stream),
                   (const Q6KB*) w, (const QB*) xn_xq, lo, (QB*) nullptr, inject, (unsigned*) nullptr, hc_dim, hc_lr, hc, rows);
}

template <int MAX_T>
void launch_gr_down_bf16(const void* w, const float* xn_f32, float* lo, void* lo_xq, float* inject, unsigned* q8_cnt,
                         int n_out, int hc_dim, int hc_lr, int hc, int rows, void* stream) {
    if (lo_xq)
        launch_pdl(q4_gr_down_bf16_kernel<MAX_T, true>, dim3(n_out), dim3(128), 0, cs(stream),
                   (const uint16_t*) w, xn_f32, lo, (QB*) lo_xq, inject, q8_cnt, hc_dim, hc_lr, hc, rows);
    else
        launch_pdl(q4_gr_down_bf16_kernel<MAX_T, false>, dim3(n_out), dim3(128), 0, cs(stream),
                   (const uint16_t*) w, xn_f32, lo, (QB*) nullptr, inject, (unsigned*) nullptr, hc_dim, hc_lr, hc, rows);
}

template <int MAX_T>
void launch_gr_up_q6k(const void* w_up, const void* lo_xq, const float* xn, float* mixed, void* mixed_xq,
                      unsigned* q8_cnt, int blocks, int n_embd, int hc, int hc_lr, int rows, void* stream) {
    if (mixed_xq)
        launch_pdl(q4_gr_up_q6k_kernel<MAX_T, true>, dim3(blocks), dim3(128), 0, cs(stream),
                   (const Q6KB*) w_up, (const QB*) lo_xq, xn, mixed, (QB*) mixed_xq, q8_cnt, n_embd, hc, hc_lr, rows);
    else
        launch_pdl(q4_gr_up_q6k_kernel<MAX_T, false>, dim3(blocks), dim3(128), 0, cs(stream),
                   (const Q6KB*) w_up, (const QB*) lo_xq, xn, mixed, (QB*) nullptr, (unsigned*) nullptr, n_embd, hc, hc_lr, rows);
}

template <int MAX_T>
void launch_gr_up_q8(const void* w_up, const void* lo_xq, const float* lo_f32, const float* xn, float* mixed,
                     void* mixed_xq, unsigned* q8_cnt, int blocks, int n_embd, int hc, int hc_lr, int rows,
                     void* stream) {
    if (mixed_xq)
        launch_pdl(q4_gr_up_q8_kernel<MAX_T, true>, dim3(blocks), dim3(128), 0, cs(stream),
                   (const Q80B*) w_up, (const QB*) lo_xq, lo_f32, xn, mixed, (QB*) mixed_xq, q8_cnt, n_embd, hc, hc_lr, rows);
    else
        launch_pdl(q4_gr_up_q8_kernel<MAX_T, false>, dim3(blocks), dim3(128), 0, cs(stream),
                   (const Q80B*) w_up, (const QB*) lo_xq, lo_f32, xn, mixed, (QB*) nullptr, (unsigned*) nullptr, n_embd, hc, hc_lr, rows);
}

template <int MAX_T>
void launch_gr_up_bf16(const void* w_up, const float* lo_f32, const float* xn, float* mixed, void* mixed_xq,
                       unsigned* q8_cnt, int blocks, int n_embd, int hc, int hc_lr, int rows, void* stream) {
    if (mixed_xq)
        launch_pdl(q4_gr_up_bf16_kernel<MAX_T, true>, dim3(blocks), dim3(128), 0, cs(stream),
                   (const uint16_t*) w_up, lo_f32, xn, mixed, (QB*) mixed_xq, q8_cnt, n_embd, hc, hc_lr, rows);
    else
        launch_pdl(q4_gr_up_bf16_kernel<MAX_T, false>, dim3(blocks), dim3(128), 0, cs(stream),
                   (const uint16_t*) w_up, lo_f32, xn, mixed, (QB*) nullptr, (unsigned*) nullptr, n_embd, hc, hc_lr, rows);
}

template <int MAX_T>
void launch_gr_down_q4k(const void* w, const void* xn_xq, float* lo, void* lo_xq, float* inject, unsigned* q8_cnt,
                        int n_out, int hc_dim, int hc_lr, int hc, int rows, void* stream) {
    if (lo_xq)
        launch_pdl(q4_gr_down_q4k_kernel<MAX_T, true>, dim3(n_out), dim3(128), 0, cs(stream),
                   (const Q4KB*) w, (const QB*) xn_xq, lo, (QB*) lo_xq, inject, q8_cnt, hc_dim, hc_lr, hc, rows);
    else
        launch_pdl(q4_gr_down_q4k_kernel<MAX_T, false>, dim3(n_out), dim3(128), 0, cs(stream),
                   (const Q4KB*) w, (const QB*) xn_xq, lo, (QB*) nullptr, inject, (unsigned*) nullptr, hc_dim, hc_lr, hc, rows);
}

template <int MAX_T>
void launch_gr_down_q5k(const void* w, const void* xn_xq, float* lo, void* lo_xq, float* inject, unsigned* q8_cnt,
                        int n_out, int hc_dim, int hc_lr, int hc, int rows, void* stream) {
    if (lo_xq)
        launch_pdl(q4_gr_down_q5k_kernel<MAX_T, true>, dim3(n_out), dim3(128), 0, cs(stream),
                   (const Q5KB*) w, (const QB*) xn_xq, lo, (QB*) lo_xq, inject, q8_cnt, hc_dim, hc_lr, hc, rows);
    else
        launch_pdl(q4_gr_down_q5k_kernel<MAX_T, false>, dim3(n_out), dim3(128), 0, cs(stream),
                   (const Q5KB*) w, (const QB*) xn_xq, lo, (QB*) nullptr, inject, (unsigned*) nullptr, hc_dim, hc_lr, hc, rows);
}

template <int MAX_T>
void launch_gr_up_q6k_fast(const void* w_up, const void* lo_xq, const float* xn, float* mixed, void* mixed_xq,
                           int blocks32, int n_embd, int hc, int hc_lr, int rows, void* stream) {
    if (mixed_xq)
        launch_pdl(q4_gr_up_q6k_fast_kernel<MAX_T, true>, dim3(blocks32), dim3(512), 0, cs(stream),
                   (const Q6KB*) w_up, (const QB*) lo_xq, xn, mixed, (QB*) mixed_xq, n_embd, hc, hc_lr, rows);
    else
        launch_pdl(q4_gr_up_q6k_fast_kernel<MAX_T, false>, dim3(blocks32), dim3(512), 0, cs(stream),
                   (const Q6KB*) w_up, (const QB*) lo_xq, xn, mixed, (QB*) nullptr, n_embd, hc, hc_lr, rows);
}

template <int MAX_T>
void launch_gr_up_q8_fast(const void* w_up, const void* lo_xq, const float* xn, float* mixed, void* mixed_xq,
                          int blocks32, int n_embd, int hc, int hc_lr, int rows, void* stream) {
    if (mixed_xq)
        launch_pdl(q4_gr_up_q8_fast_kernel<MAX_T, true>, dim3(blocks32), dim3(512), 0, cs(stream),
                   (const Q80B*) w_up, (const QB*) lo_xq, xn, mixed, (QB*) mixed_xq, n_embd, hc, hc_lr, rows);
    else
        launch_pdl(q4_gr_up_q8_fast_kernel<MAX_T, false>, dim3(blocks32), dim3(512), 0, cs(stream),
                   (const Q80B*) w_up, (const QB*) lo_xq, xn, mixed, (QB*) nullptr, n_embd, hc, hc_lr, rows);
}

template <int MAX_T>
void launch_gr_up_q4k_fast(const void* w_up, const void* lo_xq, const float* xn, float* mixed, void* mixed_xq,
                           int blocks32, int n_embd, int hc, int hc_lr, int rows, void* stream) {
    if (mixed_xq)
        launch_pdl(q4_gr_up_q4k_fast_kernel<MAX_T, true>, dim3(blocks32), dim3(512), 0, cs(stream),
                   (const Q4KB*) w_up, (const QB*) lo_xq, xn, mixed, (QB*) mixed_xq, n_embd, hc, hc_lr, rows);
    else
        launch_pdl(q4_gr_up_q4k_fast_kernel<MAX_T, false>, dim3(blocks32), dim3(512), 0, cs(stream),
                   (const Q4KB*) w_up, (const QB*) lo_xq, xn, mixed, (QB*) nullptr, n_embd, hc, hc_lr, rows);
}

template <int MAX_T>
void launch_gr_up_q5k_fast(const void* w_up, const void* lo_xq, const float* xn, float* mixed, void* mixed_xq,
                           int blocks32, int n_embd, int hc, int hc_lr, int rows, void* stream) {
    if (mixed_xq)
        launch_pdl(q4_gr_up_q5k_fast_kernel<MAX_T, true>, dim3(blocks32), dim3(512), 0, cs(stream),
                   (const Q5KB*) w_up, (const QB*) lo_xq, xn, mixed, (QB*) mixed_xq, n_embd, hc, hc_lr, rows);
    else
        launch_pdl(q4_gr_up_q5k_fast_kernel<MAX_T, false>, dim3(blocks32), dim3(512), 0, cs(stream),
                   (const Q5KB*) w_up, (const QB*) lo_xq, xn, mixed, (QB*) nullptr, n_embd, hc, hc_lr, rows);
}

template <int MAX_T>
void launch_gr_up_bf16_fast(const void* w_up, const float* lo_f32, const float* xn, float* mixed, void* mixed_xq,
                            int blocks32, int n_embd, int hc, int hc_lr, int rows, void* stream) {
    if (mixed_xq)
        launch_pdl(q4_gr_up_bf16_fast_kernel<MAX_T, true>, dim3(blocks32), dim3(512), 0, cs(stream),
                   (const uint16_t*) w_up, lo_f32, xn, mixed, (QB*) mixed_xq, n_embd, hc, hc_lr, rows);
    else
        launch_pdl(q4_gr_up_bf16_fast_kernel<MAX_T, false>, dim3(blocks32), dim3(512), 0, cs(stream),
                   (const uint16_t*) w_up, lo_f32, xn, mixed, (QB*) nullptr, n_embd, hc, hc_lr, rows);
}

void q4_gr_fast_override(int mode) {
    g_gr_fast_override.store(mode, std::memory_order_relaxed);
}

bool q4_gr_down_q8_mma(const void* w, const void* xn_xq,
                       float* lo, void* lo_xq, float* inject, float* splitk_scratch, size_t scratch_floats,
                       int hc_dim, int hc_lr, int hc, bool has_inject, int rows, void* stream) {
#if !defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_USE_HIP)
    static const bool gr_down_mma_on = [] {
        const char* v = std::getenv("STRATA_POLY_GR_DOWN_MMA");
        return !(v && v[0] == '0');
    }();
    static std::atomic<int> gr_down_mma_cache[64] = {};
    const bool gr_down_mma_sm80 = q4_kernel_sm80(gr_down_mma_cache, q4_gr_down_q8_mma_splitk_kernel<1>);
    const int ov = g_gr_fast_override.load(std::memory_order_relaxed);
    if (!gr_down_mma_on || ov == 0) return false;
    if (!w || !xn_xq || !lo || !splitk_scratch) return false;
    if (rows < 1 || rows > 16 || hc < 1 || hc > 32 || hc_lr <= 0 || (hc_lr % 32) != 0 || hc_dim <= 0 || (hc_dim % 128) != 0)
        return false;
    if (lo_xq != nullptr && lo_xq == xn_xq) return false;
    if (!q4_device_sm80() || !gr_down_mma_sm80) return false;

    const int n_out = has_inject ? (hc_lr + hc) : hc_lr;
    const int nb = hc_dim >> 5;
    int split_k = 1;
    if (nb >= 128 && (nb % 32) == 0 && (size_t) 8 * (size_t) n_out * (size_t) rows <= scratch_floats) split_k = 8;
    else if (nb >= 32 && (nb % 16) == 0 && (size_t) 4 * (size_t) n_out * (size_t) rows <= scratch_floats) split_k = 4;
    else if ((nb % 4) == 0 && (size_t) n_out * (size_t) rows <= scratch_floats) split_k = 1;
    else return false;

    const int n_tiles16 = (n_out + 15) >> 4;
    if (rows <= 8) {
        launch_pdl(q4_gr_down_q8_mma_splitk_kernel<1>, dim3((unsigned) n_tiles16, (unsigned) split_k), dim3(128), 0, cs(stream),
                   (const Q80B*) w, (const QB*) xn_xq, splitk_scratch, n_out, hc_dim, rows, split_k);
    } else {
        launch_pdl(q4_gr_down_q8_mma_splitk_kernel<2>, dim3((unsigned) n_tiles16, (unsigned) split_k), dim3(128), 0, cs(stream),
                   (const Q80B*) w, (const QB*) xn_xq, splitk_scratch, n_out, hc_dim, rows, split_k);
    }
    launched("q4_gr_down_q8_mma_splitk");

    const int n_red_blks = (hc_lr >> 5) + (has_inject ? 1 : 0);
    if (lo_xq != nullptr) {
        launch_pdl(q4_gr_down_reduce_silu_q8_kernel<true>, dim3((unsigned) n_red_blks, (unsigned) rows), dim3(32), 0, cs(stream),
                   splitk_scratch, lo, (QB*) lo_xq, has_inject ? inject : nullptr, n_out, hc_lr, hc, split_k);
    } else {
        launch_pdl(q4_gr_down_reduce_silu_q8_kernel<false>, dim3((unsigned) n_red_blks, (unsigned) rows), dim3(32), 0, cs(stream),
                   splitk_scratch, lo, (QB*) nullptr, has_inject ? inject : nullptr, n_out, hc_lr, hc, split_k);
    }
    launched("q4_gr_down_reduce_silu_q8");
    return true;
#else
    (void) w; (void) xn_xq; (void) lo; (void) lo_xq; (void) inject; (void) splitk_scratch; (void) scratch_floats;
    (void) hc_dim; (void) hc_lr; (void) hc; (void) has_inject; (void) rows; (void) stream;
    return false;
#endif
}

bool q4_gr_down_silu_quant(int w_type, const void* w, const void* xn_xq, const float* xn_f32,
                           float* lo, void* lo_xq, float* inject, unsigned* q8_cnt,
                           int hc_dim, int hc_lr, int hc, bool has_inject, int rows, void* stream) {
    if (rows < 1 || rows > 8 || hc < 1 || hc > 8 || hc_lr <= 0 || (hc_lr % 32) != 0) return false;
#if !defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_USE_HIP)
    static const int gr_fast_env = [] {
        const char* v = std::getenv("STRATA_POLY_GR_FAST");
        if (v && *v) return v[0] != '0' ? 1 : 0;
        return -1;
    }();
    // On high-SM CUDA GPUs (SM >= 64, e.g. RTX 4090 D), rows <= 2 use GR_FUSED while rows >= 3 (speculative verify)
    // benefit strongly from fence-free 256-thread full-block Q8_0 GR down + PDL quant (=0 rolls back).
    const bool fast = q4_gr_fast_active() || (gr_fast_env < 0 && g_gr_fast_override.load(std::memory_order_relaxed) < 0 && rows >= 3);
#else
    const bool fast = q4_gr_fast_active();
#endif
    if (lo_xq != nullptr && (lo_xq == xn_xq || (!fast && q8_cnt == nullptr))) return false;
    const int n_out = has_inject ? (hc_lr + hc) : hc_lr;
    void* const inline_q8 = fast ? nullptr : lo_xq;
    unsigned* const inline_cnt = fast ? nullptr : q8_cnt;

    auto finish_fast_q8 = [&]() {
        if (fast && lo_xq != nullptr) {
            launch_pdl(q4_gr_quant_lo_pdl_kernel, dim3(grid_div(hc_lr, 256), rows), dim3(256), 0, cs(stream),
                       lo, (QB*) lo_xq, hc_lr);
            launched("q4_gr_quant_lo_pdl");
        }
    };

    if (w_type == kTypeQ8_0_Id || w_type == kTypeQ8Planes_Id) {
        if (!xn_xq || (hc_dim % 32) != 0) return false;
        const bool planes = (w_type == kTypeQ8Planes_Id);
        if (planes && ((reinterpret_cast<uintptr_t>(w) & 15u) != 0u)) return false;
        auto go_down = [&]<bool P>() {
            if (rows == 1) launch_gr_down_q8<1, P>(w, xn_xq, lo, inline_q8, inject, inline_cnt, n_out, hc_dim, hc_lr, hc, rows, stream);
            else if (rows <= 2) launch_gr_down_q8<2, P>(w, xn_xq, lo, inline_q8, inject, inline_cnt, n_out, hc_dim, hc_lr, hc, rows, stream);
            else if (rows <= 4) launch_gr_down_q8<4, P>(w, xn_xq, lo, inline_q8, inject, inline_cnt, n_out, hc_dim, hc_lr, hc, rows, stream);
            else launch_gr_down_q8<8, P>(w, xn_xq, lo, inline_q8, inject, inline_cnt, n_out, hc_dim, hc_lr, hc, rows, stream);
        };
        if (planes) go_down.template operator()<true>();
        else go_down.template operator()<false>();
        launched("q4_gr_down_q8");
        finish_fast_q8();
        return true;
    }
    if (w_type == kTypeQ6_K_Id) {
        if (!xn_xq || (hc_dim % 256) != 0) return false;
        if (rows == 1) launch_gr_down_q6k<1>(w, xn_xq, lo, inline_q8, inject, inline_cnt, n_out, hc_dim, hc_lr, hc, rows, stream);
        else if (rows <= 2) launch_gr_down_q6k<2>(w, xn_xq, lo, inline_q8, inject, inline_cnt, n_out, hc_dim, hc_lr, hc, rows, stream);
        else if (rows <= 4) launch_gr_down_q6k<4>(w, xn_xq, lo, inline_q8, inject, inline_cnt, n_out, hc_dim, hc_lr, hc, rows, stream);
        else launch_gr_down_q6k<8>(w, xn_xq, lo, inline_q8, inject, inline_cnt, n_out, hc_dim, hc_lr, hc, rows, stream);
        launched("q4_gr_down_q6k");
        finish_fast_q8();
        return true;
    }
    if (fast && w_type == kTypeQ4_K_Id) {
        if (!xn_xq || (hc_dim % 256) != 0) return false;
        if (rows == 1) launch_gr_down_q4k<1>(w, xn_xq, lo, nullptr, inject, nullptr, n_out, hc_dim, hc_lr, hc, rows, stream);
        else if (rows <= 2) launch_gr_down_q4k<2>(w, xn_xq, lo, nullptr, inject, nullptr, n_out, hc_dim, hc_lr, hc, rows, stream);
        else if (rows <= 4) launch_gr_down_q4k<4>(w, xn_xq, lo, nullptr, inject, nullptr, n_out, hc_dim, hc_lr, hc, rows, stream);
        else launch_gr_down_q4k<8>(w, xn_xq, lo, nullptr, inject, nullptr, n_out, hc_dim, hc_lr, hc, rows, stream);
        launched("q4_gr_down_q4k");
        finish_fast_q8();
        return true;
    }
    if (fast && w_type == kTypeQ5_K_Id) {
        if (!xn_xq || (hc_dim % 256) != 0) return false;
        if (rows == 1) launch_gr_down_q5k<1>(w, xn_xq, lo, nullptr, inject, nullptr, n_out, hc_dim, hc_lr, hc, rows, stream);
        else if (rows <= 2) launch_gr_down_q5k<2>(w, xn_xq, lo, nullptr, inject, nullptr, n_out, hc_dim, hc_lr, hc, rows, stream);
        else if (rows <= 4) launch_gr_down_q5k<4>(w, xn_xq, lo, nullptr, inject, nullptr, n_out, hc_dim, hc_lr, hc, rows, stream);
        else launch_gr_down_q5k<8>(w, xn_xq, lo, nullptr, inject, nullptr, n_out, hc_dim, hc_lr, hc, rows, stream);
        launched("q4_gr_down_q5k");
        finish_fast_q8();
        return true;
    }
    if (w_type == kTypeBF16_Id) {
        if (!xn_f32 || (hc_dim % 8) != 0 || ((((uintptr_t) w | (uintptr_t) xn_f32) & 15u) != 0)) return false;
        if (rows == 1) launch_gr_down_bf16<1>(w, xn_f32, lo, inline_q8, inject, inline_cnt, n_out, hc_dim, hc_lr, hc, rows, stream);
        else if (rows <= 2) launch_gr_down_bf16<2>(w, xn_f32, lo, inline_q8, inject, inline_cnt, n_out, hc_dim, hc_lr, hc, rows, stream);
        else if (rows <= 4) launch_gr_down_bf16<4>(w, xn_f32, lo, inline_q8, inject, inline_cnt, n_out, hc_dim, hc_lr, hc, rows, stream);
        else launch_gr_down_bf16<8>(w, xn_f32, lo, inline_q8, inject, inline_cnt, n_out, hc_dim, hc_lr, hc, rows, stream);
        launched("q4_gr_down_bf16");
        finish_fast_q8();
        return true;
    }
    return false;
}

bool q4_gr_up_gate_mean_quant(int w_type, const void* w_up, const void* lo_xq, const float* lo_f32,
                              const float* xn, float* mixed, void* mixed_xq, unsigned* q8_cnt,
                              int n_embd, int hc, int hc_lr, int rows, void* stream) {
#if defined(__HIPCC__) || defined(STRATA_USE_HIP)
    constexpr int kMaxGrUpRows = 31;
#else
    constexpr int kMaxGrUpRows = 16;
#endif
    if (rows < 1 || rows > kMaxGrUpRows || hc < 1 || hc > 8 || n_embd <= 0 || (n_embd % 4) != 0 || hc_lr <= 0 || hc_lr > 512)
        return false;
#if !defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_USE_HIP)
    static const int gr_up_fast_env = [] {
        const char* v = std::getenv("STRATA_POLY_GR_FAST");
        if (v && *v) return v[0] != '0' ? 1 : 0;
        return -1;
    }();
    const bool fast_base = q4_gr_fast_active() ||
                           (gr_up_fast_env < 0 && g_gr_fast_override.load(std::memory_order_relaxed) < 0 && rows >= 3);
    const bool fast = fast_base && ((n_embd % 32) == 0);
#else
    const bool fast = q4_gr_fast_active() && ((n_embd % 32) == 0);
#endif
    if (mixed_xq != nullptr && ((n_embd % 32) != 0 || (!fast && q8_cnt == nullptr))) return false;
    if (!fast && rows > 8) return false;

    if (fast) {
        const int blocks32 = n_embd >> 5;
        const int blocks4 = n_embd >> 2;
        const bool force_col32 = g_gr_fast_override.load(std::memory_order_relaxed) == 2;
        const bool wide_sm = !force_col32 && (q4_device_sm_count() > blocks32);
        auto finish_fast_mixed_q8 = [&]() {
            if (mixed_xq != nullptr) {
                launch_pdl(q4_gr_quant_lo_pdl_kernel, dim3(grid_div(n_embd, 256), rows), dim3(256), 0, cs(stream),
                           mixed, (QB*) mixed_xq, n_embd);
                launched("q4_gr_quant_mixed_pdl");
            }
        };
        if (w_type == kTypeQ6_K_Id) {
            if (!lo_xq || (hc_lr % 256) != 0) return false;
#if !defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_USE_HIP)
            static const bool gr_mma_on = [] {
                const char* v = std::getenv("STRATA_POLY_GR_MMA");
                return !(v && v[0] == '0');
            }();
            static std::atomic<int> gr_up_mma_cache[64] = {};
            const bool gr_mma_kernel_sm80 = q4_kernel_sm80(gr_up_mma_cache, q4_gr_up_q6k_mma_nt_kernel<1>);
            const int ov = g_gr_fast_override.load(std::memory_order_relaxed);
            if (((gr_mma_on && ov < 0) || ov == 3) && rows >= 3 && rows <= 16 && (n_embd % 16) == 0 &&
                q4_device_sm80() && gr_mma_kernel_sm80) {
                if (rows <= 8) {
                    launch_pdl(q4_gr_up_q6k_mma_nt_kernel<1>, dim3(n_embd >> 4), dim3(128), 0, cs(stream),
                               (const Q6KB*) w_up, (const QB*) lo_xq, xn, mixed, n_embd, hc, hc_lr, rows);
                } else {
                    launch_pdl(q4_gr_up_q6k_mma_nt_kernel<2>, dim3(n_embd >> 4), dim3(128), 0, cs(stream),
                               (const Q6KB*) w_up, (const QB*) lo_xq, xn, mixed, n_embd, hc, hc_lr, rows);
                }
                launched("q4_gr_up_q6k_mma");
                finish_fast_mixed_q8();
                return true;
            }
            if (rows > 8) return false;
#endif
            if (wide_sm) {
                if (rows == 1) launch_gr_up_q6k<1>(w_up, lo_xq, xn, mixed, nullptr, nullptr, blocks4, n_embd, hc, hc_lr, rows, stream);
                else if (rows <= 2) launch_gr_up_q6k<2>(w_up, lo_xq, xn, mixed, nullptr, nullptr, blocks4, n_embd, hc, hc_lr, rows, stream);
                else if (rows <= 4) launch_gr_up_q6k<4>(w_up, lo_xq, xn, mixed, nullptr, nullptr, blocks4, n_embd, hc, hc_lr, rows, stream);
                else launch_gr_up_q6k<8>(w_up, lo_xq, xn, mixed, nullptr, nullptr, blocks4, n_embd, hc, hc_lr, rows, stream);
                launched("q4_gr_up_q6k_nofence");
                finish_fast_mixed_q8();
            } else {
                if (rows == 1) launch_gr_up_q6k_fast<1>(w_up, lo_xq, xn, mixed, mixed_xq, blocks32, n_embd, hc, hc_lr, rows, stream);
                else if (rows <= 2) launch_gr_up_q6k_fast<2>(w_up, lo_xq, xn, mixed, mixed_xq, blocks32, n_embd, hc, hc_lr, rows, stream);
                else if (rows <= 4) launch_gr_up_q6k_fast<4>(w_up, lo_xq, xn, mixed, mixed_xq, blocks32, n_embd, hc, hc_lr, rows, stream);
                else launch_gr_up_q6k_fast<8>(w_up, lo_xq, xn, mixed, mixed_xq, blocks32, n_embd, hc, hc_lr, rows, stream);
                launched("q4_gr_up_q6k_fast");
            }
            return true;
        }
        if (w_type == kTypeQ8_0_Id || w_type == kTypeQ8Planes_Id) {
#if defined(__HIPCC__) || defined(STRATA_USE_HIP)
            const bool planes = (w_type == kTypeQ8Planes_Id);
            if ((!lo_xq && !lo_f32) || (hc_lr % 32) != 0) return false;
            if (planes && ((reinterpret_cast<uintptr_t>(w_up) & 15u) != 0u)) return false;
            if (q4_hip_is_wave32() && hc == 4 && hc_lr == 256 && ((n_embd & 31) == 0)) {
                auto go_up = [&]<bool P>() {
                    if (rows == 1) launch_gr_up_q8_w32_fast<1, P>(w_up, lo_xq, lo_f32, xn, mixed, mixed_xq, q8_cnt, blocks32, n_embd, rows, stream, 1);
                    else if (rows <= 2) launch_gr_up_q8_w32_fast<2, P>(w_up, lo_xq, lo_f32, xn, mixed, mixed_xq, q8_cnt, blocks32, n_embd, rows, stream, 1);
                    else if (rows <= 4) launch_gr_up_q8_w32_fast<4, P>(w_up, lo_xq, lo_f32, xn, mixed, mixed_xq, q8_cnt, blocks32, n_embd, rows, stream, 1);
                    else launch_gr_up_q8_w32_fast<8, P>(w_up, lo_xq, lo_f32, xn, mixed, mixed_xq, q8_cnt, blocks32, n_embd, rows, stream, (rows + 7) >> 3);
                };
                if (planes) go_up.template operator()<true>();
                else go_up.template operator()<false>();
                launched("q4_gr_up_q8_w32_fast");
                return true;
            }
            if (planes) return false;
            if (rows > 8) return false;
            const bool use_wide = !force_col32 || (lo_xq == nullptr);
            if (use_wide) {
                if (rows == 1) launch_gr_up_q8<1>(w_up, lo_xq, lo_f32, xn, mixed, nullptr, nullptr, blocks4, n_embd, hc, hc_lr, rows, stream);
                else if (rows <= 2) launch_gr_up_q8<2>(w_up, lo_xq, lo_f32, xn, mixed, nullptr, nullptr, blocks4, n_embd, hc, hc_lr, rows, stream);
                else if (rows <= 4) launch_gr_up_q8<4>(w_up, lo_xq, lo_f32, xn, mixed, nullptr, nullptr, blocks4, n_embd, hc, hc_lr, rows, stream);
                else launch_gr_up_q8<8>(w_up, lo_xq, lo_f32, xn, mixed, nullptr, nullptr, blocks4, n_embd, hc, hc_lr, rows, stream);
                launched("q4_gr_up_q8_nofence");
                finish_fast_mixed_q8();
            } else {
                if (rows == 1) launch_gr_up_q8_fast<1>(w_up, lo_xq, xn, mixed, mixed_xq, blocks32, n_embd, hc, hc_lr, rows, stream);
                else if (rows <= 2) launch_gr_up_q8_fast<2>(w_up, lo_xq, xn, mixed, mixed_xq, blocks32, n_embd, hc, hc_lr, rows, stream);
                else if (rows <= 4) launch_gr_up_q8_fast<4>(w_up, lo_xq, xn, mixed, mixed_xq, blocks32, n_embd, hc, hc_lr, rows, stream);
                else launch_gr_up_q8_fast<8>(w_up, lo_xq, xn, mixed, mixed_xq, blocks32, n_embd, hc, hc_lr, rows, stream);
                launched("q4_gr_up_q8_fast");
            }
#else
            if (w_type == kTypeQ8Planes_Id) return false;
            if (rows > 8) return false;
            if (!lo_xq || (hc_lr % 32) != 0) return false;
            if (wide_sm) {
                if (rows == 1) launch_gr_up_q8<1>(w_up, lo_xq, nullptr, xn, mixed, nullptr, nullptr, blocks4, n_embd, hc, hc_lr, rows, stream);
                else if (rows <= 2) launch_gr_up_q8<2>(w_up, lo_xq, nullptr, xn, mixed, nullptr, nullptr, blocks4, n_embd, hc, hc_lr, rows, stream);
                else if (rows <= 4) launch_gr_up_q8<4>(w_up, lo_xq, nullptr, xn, mixed, nullptr, nullptr, blocks4, n_embd, hc, hc_lr, rows, stream);
                else launch_gr_up_q8<8>(w_up, lo_xq, nullptr, xn, mixed, nullptr, nullptr, blocks4, n_embd, hc, hc_lr, rows, stream);
                launched("q4_gr_up_q8_nofence");
                finish_fast_mixed_q8();
            } else {
                if (rows == 1) launch_gr_up_q8_fast<1>(w_up, lo_xq, xn, mixed, mixed_xq, blocks32, n_embd, hc, hc_lr, rows, stream);
                else if (rows <= 2) launch_gr_up_q8_fast<2>(w_up, lo_xq, xn, mixed, mixed_xq, blocks32, n_embd, hc, hc_lr, rows, stream);
                else if (rows <= 4) launch_gr_up_q8_fast<4>(w_up, lo_xq, xn, mixed, mixed_xq, blocks32, n_embd, hc, hc_lr, rows, stream);
                else launch_gr_up_q8_fast<8>(w_up, lo_xq, xn, mixed, mixed_xq, blocks32, n_embd, hc, hc_lr, rows, stream);
                launched("q4_gr_up_q8_fast");
            }
#endif
            return true;
        }
        if (w_type == kTypeQ4_K_Id) {
            if (rows > 8) return false;
            if (!lo_xq || (hc_lr % 256) != 0) return false;
            if (rows == 1) launch_gr_up_q4k_fast<1>(w_up, lo_xq, xn, mixed, mixed_xq, blocks32, n_embd, hc, hc_lr, rows, stream);
            else if (rows <= 2) launch_gr_up_q4k_fast<2>(w_up, lo_xq, xn, mixed, mixed_xq, blocks32, n_embd, hc, hc_lr, rows, stream);
            else if (rows <= 4) launch_gr_up_q4k_fast<4>(w_up, lo_xq, xn, mixed, mixed_xq, blocks32, n_embd, hc, hc_lr, rows, stream);
            else launch_gr_up_q4k_fast<8>(w_up, lo_xq, xn, mixed, mixed_xq, blocks32, n_embd, hc, hc_lr, rows, stream);
            launched("q4_gr_up_q4k_fast");
            return true;
        }
        if (w_type == kTypeQ5_K_Id) {
            if (rows > 8) return false;
            if (!lo_xq || (hc_lr % 256) != 0) return false;
            if (rows == 1) launch_gr_up_q5k_fast<1>(w_up, lo_xq, xn, mixed, mixed_xq, blocks32, n_embd, hc, hc_lr, rows, stream);
            else if (rows <= 2) launch_gr_up_q5k_fast<2>(w_up, lo_xq, xn, mixed, mixed_xq, blocks32, n_embd, hc, hc_lr, rows, stream);
            else if (rows <= 4) launch_gr_up_q5k_fast<4>(w_up, lo_xq, xn, mixed, mixed_xq, blocks32, n_embd, hc, hc_lr, rows, stream);
            else launch_gr_up_q5k_fast<8>(w_up, lo_xq, xn, mixed, mixed_xq, blocks32, n_embd, hc, hc_lr, rows, stream);
            launched("q4_gr_up_q5k_fast");
            return true;
        }
        if (w_type == kTypeBF16_Id) {
            if (rows > 8) return false;
            if (!lo_f32 || (hc_lr % 8) != 0 || (((uintptr_t) w_up & 15u) != 0)) return false;
            if (wide_sm) {
                if (rows == 1) launch_gr_up_bf16<1>(w_up, lo_f32, xn, mixed, nullptr, nullptr, blocks4, n_embd, hc, hc_lr, rows, stream);
                else if (rows <= 2) launch_gr_up_bf16<2>(w_up, lo_f32, xn, mixed, nullptr, nullptr, blocks4, n_embd, hc, hc_lr, rows, stream);
                else if (rows <= 4) launch_gr_up_bf16<4>(w_up, lo_f32, xn, mixed, nullptr, nullptr, blocks4, n_embd, hc, hc_lr, rows, stream);
                else launch_gr_up_bf16<8>(w_up, lo_f32, xn, mixed, nullptr, nullptr, blocks4, n_embd, hc, hc_lr, rows, stream);
                launched("q4_gr_up_bf16_nofence");
                finish_fast_mixed_q8();
            } else {
                if (rows == 1) launch_gr_up_bf16_fast<1>(w_up, lo_f32, xn, mixed, mixed_xq, blocks32, n_embd, hc, hc_lr, rows, stream);
                else if (rows <= 2) launch_gr_up_bf16_fast<2>(w_up, lo_f32, xn, mixed, mixed_xq, blocks32, n_embd, hc, hc_lr, rows, stream);
                else if (rows <= 4) launch_gr_up_bf16_fast<4>(w_up, lo_f32, xn, mixed, mixed_xq, blocks32, n_embd, hc, hc_lr, rows, stream);
                else launch_gr_up_bf16_fast<8>(w_up, lo_f32, xn, mixed, mixed_xq, blocks32, n_embd, hc, hc_lr, rows, stream);
                launched("q4_gr_up_bf16_fast");
            }
            return true;
        }
        return false;
    }

    const int blocks = n_embd >> 2;

    if (w_type == kTypeQ6_K_Id) {
        if (!lo_xq || (hc_lr % 256) != 0) return false;
        if (rows == 1) launch_gr_up_q6k<1>(w_up, lo_xq, xn, mixed, mixed_xq, q8_cnt, blocks, n_embd, hc, hc_lr, rows, stream);
        else if (rows <= 2) launch_gr_up_q6k<2>(w_up, lo_xq, xn, mixed, mixed_xq, q8_cnt, blocks, n_embd, hc, hc_lr, rows, stream);
        else if (rows <= 4) launch_gr_up_q6k<4>(w_up, lo_xq, xn, mixed, mixed_xq, q8_cnt, blocks, n_embd, hc, hc_lr, rows, stream);
        else launch_gr_up_q6k<8>(w_up, lo_xq, xn, mixed, mixed_xq, q8_cnt, blocks, n_embd, hc, hc_lr, rows, stream);
        launched("q4_gr_up_q6k");
        return true;
    }
    if (w_type == kTypeQ8_0_Id) {
        if (!lo_xq || (hc_lr % 32) != 0) return false;
        if (rows == 1) launch_gr_up_q8<1>(w_up, lo_xq, nullptr, xn, mixed, mixed_xq, q8_cnt, blocks, n_embd, hc, hc_lr, rows, stream);
        else if (rows <= 2) launch_gr_up_q8<2>(w_up, lo_xq, nullptr, xn, mixed, mixed_xq, q8_cnt, blocks, n_embd, hc, hc_lr, rows, stream);
        else if (rows <= 4) launch_gr_up_q8<4>(w_up, lo_xq, nullptr, xn, mixed, mixed_xq, q8_cnt, blocks, n_embd, hc, hc_lr, rows, stream);
        else launch_gr_up_q8<8>(w_up, lo_xq, nullptr, xn, mixed, mixed_xq, q8_cnt, blocks, n_embd, hc, hc_lr, rows, stream);
        launched("q4_gr_up_q8");
        return true;
    }
    if (w_type == kTypeBF16_Id) {
        if (!lo_f32 || (hc_lr % 8) != 0 || (((uintptr_t) w_up & 15u) != 0)) return false;
        if (rows == 1) launch_gr_up_bf16<1>(w_up, lo_f32, xn, mixed, mixed_xq, q8_cnt, blocks, n_embd, hc, hc_lr, rows, stream);
        else if (rows <= 2) launch_gr_up_bf16<2>(w_up, lo_f32, xn, mixed, mixed_xq, q8_cnt, blocks, n_embd, hc, hc_lr, rows, stream);
        else if (rows <= 4) launch_gr_up_bf16<4>(w_up, lo_f32, xn, mixed, mixed_xq, q8_cnt, blocks, n_embd, hc, hc_lr, rows, stream);
        else launch_gr_up_bf16<8>(w_up, lo_f32, xn, mixed, mixed_xq, q8_cnt, blocks, n_embd, hc, hc_lr, rows, stream);
        launched("q4_gr_up_bf16");
        return true;
    }
    return false;
}

void q4_moe_combine_gr_write(float* r, const float* fo, const float* sg, const float* d,
                             const float* w, const float* down_scale, const int32_t* ids,
                             const float* inject, float* tap_out, int64_t tap_stride,
                             int n_embd, int n_used, int hc, int rows, void* stream) {
    if (rows <= 0) return;
    const bool vec4_ok = q4_gr_fast_active() && (n_embd & 3) == 0 &&
                         ((((uintptr_t) r | (uintptr_t) fo | (uintptr_t) d) & 15u) == 0) &&
                         (tap_out == nullptr || ((((uintptr_t) tap_out) & 15u) == 0 && (tap_stride & 3) == 0));
    if (vec4_ok) {
        const int n4 = n_embd >> 2;
        const dim3 blocks(grid_div(n4, 32), rows);
        if (tap_out != nullptr) {
            launch_pdl(q4_moe_combine_gr_write_vec4_kernel<true>, blocks, dim3(32), 0, cs(stream),
                       reinterpret_cast<float4*>(r), reinterpret_cast<const float4*>(fo), sg,
                       reinterpret_cast<const float4*>(d), w, down_scale, ids, inject,
                       reinterpret_cast<float4*>(tap_out), tap_stride >> 2, n4, n_used, hc);
        } else {
            launch_pdl(q4_moe_combine_gr_write_vec4_kernel<false>, blocks, dim3(32), 0, cs(stream),
                       reinterpret_cast<float4*>(r), reinterpret_cast<const float4*>(fo), sg,
                       reinterpret_cast<const float4*>(d), w, down_scale, ids, inject,
                       (float4*) nullptr, int64_t(0), n4, n_used, hc);
        }
        launched("q4_moe_combine_gr_write_vec4");
        return;
    }
    const dim3 blocks(grid_div(n_embd, 128), rows);
    if (tap_out != nullptr) {
        launch_pdl(q4_moe_combine_gr_write_kernel<true>, blocks, dim3(128), 0, cs(stream),
                   r, fo, sg, d, w, down_scale, ids, inject, tap_out, tap_stride, n_embd, n_used, hc);
    } else {
        launch_pdl(q4_moe_combine_gr_write_kernel<false>, blocks, dim3(128), 0, cs(stream),
                   r, fo, sg, d, w, down_scale, ids, inject, (float*) nullptr, int64_t(0), n_embd, n_used, hc);
    }
    launched("q4_moe_combine_gr_write");
}

#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
void q4_moe_combine_gr_write_norm_quant(float* r, const float* fo, const float* sg, const float* d,
                                        const float* w, const float* down_scale, const int32_t* ids,
                                        const float* prev_inject, const float* w_norm,
                                        float* xn, void* xq,
                                        int n_embd, int n_used, int hc, int rows, float eps, void* stream) {
    if (rows <= 0) return;
    const bool aligned =
        n_embd == 2048 &&
        ((reinterpret_cast<uintptr_t>(r) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(fo) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(d) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(w_norm) & 15u) == 0u) &&
        (xn == nullptr || ((reinterpret_cast<uintptr_t>(xn) & 15u) == 0u));
    if (aligned) {
        if (xq != nullptr) {
            launch_pdl(q4_moe_combine_gr_write_norm_quant_2048_kernel<true>, dim3((unsigned) (rows * hc)), dim3(256),
                       0, cs(stream), r, fo, sg, d, w, down_scale, ids, prev_inject, w_norm, xn, (QB*) xq,
                       n_used, hc, eps);
        } else {
            launch_pdl(q4_moe_combine_gr_write_norm_quant_2048_kernel<false>, dim3((unsigned) (rows * hc)), dim3(256),
                       0, cs(stream), r, fo, sg, d, w, down_scale, ids, prev_inject, w_norm, xn, (QB*) nullptr,
                       n_used, hc, eps);
        }
        launched("q4_moe_combine_gr_write_norm_quant");
        return;
    }
    q4_moe_combine_gr_write(r, fo, sg, d, w, down_scale, ids, prev_inject, nullptr, 0, n_embd, n_used, hc, rows, stream);
    q4_gr_norm_quant(r, w_norm, xn, xq, n_embd, hc, rows, eps, stream);
}
#endif

void q4_mul_sigmoid_q8_1(const float* att, const float* qg, void* q8, int head_dim, int n_head, int rows, void* stream) {
    if (rows <= 0) return;
    const int d_inner = n_head * head_dim;
    if (d_inner % 32 != 0) throw std::invalid_argument("q4_mul_sigmoid_q8_1: requires n_head * head_dim % 32 == 0");
    launch_pdl(q4_mul_sigmoid_q8_1_kernel, dim3(grid_div(d_inner, 256), rows), dim3(256), 0, cs(stream),
               att, qg, (QB*) q8, head_dim, n_head);
    launched("q4_mul_sigmoid_q8_1");
}

namespace {

// ---- 7. Opt-in Looped Qwen4 Cross-Pass Bridge Kernels ----

__global__ void __launch_bounds__(256)
q4_loop_entry_prep_kernel(const float* __restrict__ anchor, const float* __restrict__ s_prev,
                          const float* __restrict__ w_norm_s, const float* __restrict__ w_norm_a,
                          float* __restrict__ cat_in, float* __restrict__ stats,
                          int n_embd, int hc, float eps, int s_hat_mul_ref_rms) {
    pdl_trigger();
    pdl_wait();
    __shared__ float part[8];
    const int b = blockIdx.x;
    const int t = b / hc;
    const int c = b - t * hc;
    const int tid = threadIdx.x;
    const size_t hc_dim = (size_t) hc * (size_t) n_embd;
    const size_t row_off = (size_t) t * hc_dim + (size_t) c * (size_t) n_embd;
    const size_t w_off = (size_t) c * (size_t) n_embd;
    const float* a_row = anchor + row_off;
    const float* s_row = s_prev + row_off;
    const float* ws = w_norm_s + w_off;
    const float* wa = w_norm_a + w_off;
    float* ns_out = cat_in + (size_t) t * (2 * hc_dim) + (size_t) c * (size_t) n_embd;
    float* na_out = ns_out + hc_dim;

    float ss_s = 0.0f, ss_a = 0.0f;
    for (int d = tid; d < n_embd; d += 256) {
        const float sv = s_row[d];
        const float av = a_row[d];
        ss_s += sv * sv;
        ss_a += av * av;
    }
    const float rms_s = sqrtf(block_sum_256(ss_s, part) / float(n_embd) + eps);
    const float rms_a = sqrtf(block_sum_256(ss_a, part) / float(n_embd) + eps);
    const float inv_s = 1.0f / rms_s;
    const float inv_a = 1.0f / rms_a;

    float ss_ns = 0.0f;
    for (int d = tid; d < n_embd; d += 256) {
        const float ns = s_row[d] * inv_s * ws[d];
        const float na = a_row[d] * inv_a * wa[d];
        ns_out[d] = ns;
        na_out[d] = na;
        ss_ns += ns * ns;
    }
    const float rms_ns = sqrtf(block_sum_256(ss_ns, part) / float(n_embd) + eps);
    if (tid == 0) {
        stats[(size_t) b * 2 + 0] = rms_a;
        stats[(size_t) b * 2 + 1] = s_hat_mul_ref_rms ? rms_a : (rms_a / rms_ns);
    }
}

template <bool DELTA_RMS_MATCH>
__global__ void __launch_bounds__(256)
q4_loop_entry_combine_kernel(const float* __restrict__ anchor, const float* __restrict__ cat_in,
                             const float* __restrict__ delta, const float* __restrict__ stats,
                             const float* __restrict__ gs_tanh, const float* __restrict__ gm_eff,
                             float* __restrict__ out,
                             int n_embd, int hc, float eps) {
    pdl_trigger();
    pdl_wait();
    __shared__ float part[8];
    const int b = blockIdx.x;
    const int t = b / hc;
    const int c = b - t * hc;
    const int tid = threadIdx.x;
    const size_t hc_dim = (size_t) hc * (size_t) n_embd;
    const size_t row_off = (size_t) t * hc_dim + (size_t) c * (size_t) n_embd;
    const size_t w_off = (size_t) c * (size_t) n_embd;
    const float* a_row = anchor + row_off;
    const float* ns_row = cat_in + (size_t) t * (2 * hc_dim) + (size_t) c * (size_t) n_embd;
    const float* d_row = delta + row_off;
    const float* gs = gs_tanh + w_off;
    const float* gm = gm_eff + w_off;
    float* o_row = out + row_off;

    const float rms_a = stats[(size_t) b * 2 + 0];
    const float s_hat_scale = stats[(size_t) b * 2 + 1];
    float d_scale = 1.0f;
    if constexpr (DELTA_RMS_MATCH) {
        float ss_d = 0.0f;
        for (int d = tid; d < n_embd; d += 256) {
            const float dv = d_row[d];
            ss_d += dv * dv;
        }
        const float rms_d = sqrtf(block_sum_256(ss_d, part) / float(n_embd) + eps);
        d_scale = rms_a / rms_d;
    }
    for (int d = tid; d < n_embd; d += 256) {
        const float af = a_row[d];
        const float s_hat = ns_row[d] * s_hat_scale;
        const float dv = d_row[d] * d_scale;
        o_row[d] = af + gs[d] * (s_hat - af) + gm[d] * dv;
    }
}

template <bool DELTA_RMS_MATCH>
__global__ void __launch_bounds__(256)
q4_loop_mixer_combine_kernel(float* __restrict__ x_io, const float* __restrict__ delta,
                             const float* __restrict__ one_plus_dk_eff, const float* __restrict__ gamma_eff,
                             int n_embd, int hc, float eps) {
    pdl_trigger();
    pdl_wait();
    __shared__ float part[8];
    const int b = blockIdx.x;
    const int t = b / hc;
    const int c = b - t * hc;
    const int tid = threadIdx.x;
    const size_t hc_dim = (size_t) hc * (size_t) n_embd;
    const size_t row_off = (size_t) t * hc_dim + (size_t) c * (size_t) n_embd;
    const size_t w_off = (size_t) c * (size_t) n_embd;
    float* x_row = x_io + row_off;
    const float* d_row = delta + row_off;
    const float* opdk = one_plus_dk_eff + w_off;
    const float* gam = gamma_eff + w_off;

    float d_scale = 1.0f;
    if constexpr (DELTA_RMS_MATCH) {
        float ss_x = 0.0f, ss_d = 0.0f;
        for (int d = tid; d < n_embd; d += 256) {
            const float xv = x_row[d];
            const float dv = d_row[d];
            ss_x += xv * xv;
            ss_d += dv * dv;
        }
        const float rms_x = sqrtf(block_sum_256(ss_x, part) / float(n_embd) + eps);
        const float rms_d = sqrtf(block_sum_256(ss_d, part) / float(n_embd) + eps);
        d_scale = rms_x / rms_d;
    }
    for (int d = tid; d < n_embd; d += 256) {
        x_row[d] = opdk[d] * x_row[d] + gam[d] * (d_row[d] * d_scale);
    }
}

__global__ void __launch_bounds__(256)
q4_loop_cd_hidden_kernel(float* __restrict__ s_final, const float* __restrict__ s_ref,
                         float omega, int group_w, float eps) {
    pdl_trigger();
    pdl_wait();
    __shared__ float part[8];
    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    const size_t off = (size_t) b * (size_t) group_w;
    float* mf = s_final + off;
    const float* rf = s_ref + off;

    float ss_orig = 0.0f, ss_ext = 0.0f;
    for (int i = tid; i < group_w; i += 256) {
        const float m = mf[i];
        const float e = m + omega * (m - rf[i]);
        ss_orig += m * m;
        ss_ext += e * e;
    }
    const float rms_orig = sqrtf(block_sum_256(ss_orig, part) / float(group_w) + eps);
    const float rms_ext = sqrtf(block_sum_256(ss_ext, part) / float(group_w) + eps);
    const float scale = rms_orig / rms_ext;
    for (int i = tid; i < group_w; i += 256) {
        const float m = mf[i];
        mf[i] = (m + omega * (m - rf[i])) * scale;
    }
}

}  // namespace

void q4_loop_entry_prep(const float* anchor, const float* s_prev,
                        const float* w_norm_s, const float* w_norm_a,
                        float* cat_in, float* stats,
                        int n_embd, int hc, int rows, float eps, bool s_hat_mul_ref_rms, void* stream) {
    if (rows <= 0) return;
    launch_pdl(q4_loop_entry_prep_kernel, dim3(rows * hc), dim3(256), 0, cs(stream),
               anchor, s_prev, w_norm_s, w_norm_a, cat_in, stats, n_embd, hc, eps, s_hat_mul_ref_rms ? 1 : 0);
    launched("q4_loop_entry_prep");
}

void q4_loop_entry_combine(const float* anchor, const float* cat_in, const float* delta, const float* stats,
                           const float* gs_tanh, const float* gm_eff, float* out,
                           int n_embd, int hc, int rows, float eps, bool delta_rms_match, void* stream) {
    if (rows <= 0) return;
    if (delta_rms_match) {
        launch_pdl(q4_loop_entry_combine_kernel<true>, dim3(rows * hc), dim3(256), 0, cs(stream),
                   anchor, cat_in, delta, stats, gs_tanh, gm_eff, out, n_embd, hc, eps);
    } else {
        launch_pdl(q4_loop_entry_combine_kernel<false>, dim3(rows * hc), dim3(256), 0, cs(stream),
                   anchor, cat_in, delta, stats, gs_tanh, gm_eff, out, n_embd, hc, eps);
    }
    launched("q4_loop_entry_combine");
}

void q4_loop_mixer_combine(float* x_io, const float* delta,
                           const float* one_plus_dk_eff, const float* gamma_eff,
                           int n_embd, int hc, int rows, float eps, bool delta_rms_match, void* stream) {
    if (rows <= 0) return;
    if (delta_rms_match) {
        launch_pdl(q4_loop_mixer_combine_kernel<true>, dim3(rows * hc), dim3(256), 0, cs(stream),
                   x_io, delta, one_plus_dk_eff, gamma_eff, n_embd, hc, eps);
    } else {
        launch_pdl(q4_loop_mixer_combine_kernel<false>, dim3(rows * hc), dim3(256), 0, cs(stream),
                   x_io, delta, one_plus_dk_eff, gamma_eff, n_embd, hc, eps);
    }
    launched("q4_loop_mixer_combine");
}

void q4_loop_cd_hidden(float* s_final, const float* s_ref, float omega,
                       int n_embd, int hc, int rows, bool per_stream, float eps, void* stream) {
    if (rows <= 0 || omega == 0.0f) return;
    const int groups = per_stream ? (rows * hc) : rows;
    const int group_w = per_stream ? n_embd : (hc * n_embd);
    launch_pdl(q4_loop_cd_hidden_kernel, dim3(groups), dim3(256), 0, cs(stream),
               s_final, s_ref, omega, group_w, eps);
    launched("q4_loop_cd_hidden");
}

// ---- The MTP draft head screened by a 2-bit copy of the output matrix (q4_head2_*) ----
//
// A guess only has to be the head's most likely token: the window checks it.  The copy holds each Q6_K row of the
// output matrix as 2-bit levels (l - 1.5) * s with an FP16 scale s a 32 values, 640 bytes a row of 2,048 where the
// row has 1,680: every row is scored from it, the rows near the best are scored again from the Q6_K rows, and the
// best of those is the guess.  Its probability is the softmax's, with the other rows at their copies' scores.

namespace {

constexpr int kH2In = 2048;              // the rows' width (a lane takes 64 values)
constexpr int kH2RowCodes = kH2In / 4;   // bytes of 2-bit codes a row
constexpr int kH2RowScales = kH2In / 32; // FP16 scales a row
constexpr int kH2BlockRows = 256;        // rows a score block takes (8 warps of 32)
constexpr int kH2Keep = 4;               // candidates a score block keeps
constexpr int kH2Cand = 64;              // rows scored exactly at most
constexpr float kH2Delta = 5.0f;         // a row is scored exactly when its copy's score is within this of the best

// value i (0 .. 255) of a Q6_K block (210 bytes: ql[128], qh[64], scales[16], d)
__device__ __forceinline__ float h2_q6k(const uint8_t* __restrict__ b, int i) {
    const uint8_t* ql = b;
    const uint8_t* qh = b + 128;
    const int8_t* sc = (const int8_t*) (b + 192);
    const float d = __half2float(__ushort_as_half(*(const unsigned short*) (b + 208)));
    const int half = i >> 7, r = i & 127, quad = r >> 5, l = r & 31;
    ql += half * 64;
    qh += half * 32;
    sc += half * 8;
    const int lo = (quad & 1) ? ql[l + 32] : ql[l];
    const int q = ((quad & 2) ? (lo >> 4) : (lo & 0xF)) | (((qh[l] >> (2 * quad)) & 3) << 4);
    return d * (float) sc[(l >> 4) + 2 * quad] * (float) (q - 32);
}

__device__ __forceinline__ int h2_level(float w, float s) { return min(3, max(0, (int) floorf(w / s + 2.0f))); }

// a thread a 32-value group: the Q6_K group to 2-bit codes and a scale of least squared error among a few, then
// stretched so the copy's dot products keep the row's length
__global__ void q4_head2_pack_kernel(const uint8_t* __restrict__ head, int64_t n_rows, uint8_t* __restrict__ codes,
                                     unsigned short* __restrict__ scales) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_rows * kH2RowScales) return;
    const int64_t row = i / kH2RowScales;
    const int g = (int) (i % kH2RowScales);
    const uint8_t* blk = head + (size_t) row * (kH2In / 256) * 210 + (size_t) (g >> 3) * 210;
    float w[32];
    float amax = 1e-9f;
    for (int l = 0; l < 32; ++l) {
        w[l] = h2_q6k(blk, (g & 7) * 32 + l);
        amax = fmaxf(amax, fabsf(w[l]));
    }
    float best_s = amax / 1.5f, best_e = INFINITY;
    for (int t = 0; t < 6; ++t) {
        const float sc = __half2float(__float2half(amax / 1.5f * (1.0f - 0.1f * (float) t)));
        float e = 0.0f;
        for (int l = 0; l < 32; ++l) {
            const float r = ((float) h2_level(w[l], sc) - 1.5f) * sc - w[l];
            e += r * r;
        }
        if (e < best_e) best_e = e, best_s = sc;
    }
    const float sh = __half2float(__float2half(best_s));
    float ww = 0.0f, wr = 0.0f;
    uint32_t c0 = 0, c1 = 0;
    for (int l = 0; l < 32; ++l) {
        const int lv = h2_level(w[l], sh);
        const float r = ((float) lv - 1.5f) * sh;
        ww += w[l] * w[l];
        wr += w[l] * r;
        if (l < 16) c0 |= (uint32_t) lv << (2 * l);
        else c1 |= (uint32_t) lv << (2 * (l - 16));
    }
    uint32_t* out = (uint32_t*) (codes + (size_t) row * kH2RowCodes + (size_t) g * 8);
    out[0] = c0;
    out[1] = c1;
    scales[(size_t) row * kH2RowScales + g] = __half_as_ushort(__float2half(wr > 0.0f ? sh * sqrtf(ww / wr) : sh));
}

// sum over the 16 values of a code word: levels times x
__device__ __forceinline__ float h2_word(uint32_t c, const float* x) {
    float a = 0.0f;
#pragma unroll
    for (int k = 0; k < 16; ++k) a = fmaf((float) ((c >> (2 * k)) & 3u), x[k], a);
    return a;
}

// 8 warps of 32 rows: a row's copy score by the whole warp, lane j keeping row j's; then each block's best kH2Keep
// and its rows' max and sum of exp(score - max).
// On HIP/RDNA3.5, x[2048] is staged in conflict-free transposed LDS sx[64][33] (8.4 KiB) to drop VGPRs from ~102 to ~38.
__global__ void __launch_bounds__(256) q4_head2_score_kernel(const uint4* __restrict__ codes, const uint32_t* __restrict__ sc2,
                                                             const float* __restrict__ x, int64_t n_rows,
                                                             float* __restrict__ part_val, int32_t* __restrict__ part_idx,
                                                             float2* __restrict__ part_ms) {
    __shared__ float wv[8 * 2];
    __shared__ int wi[8 * 2];
    __shared__ float wm[8], ws[8];
    const int tid = threadIdx.x;
    const int lane = tid & 31, warp = tid >> 5;
#if defined(__HIPCC__)
    __shared__ float sx[64][33];
    for (int i = tid; i < kH2In; i += 256) {
        sx[i & 63][i >> 6] = x[i];
    }
    __syncthreads();
    float gs0 = 0.0f, gs1 = 0.0f;
#pragma unroll
    for (int k = 0; k < 32; ++k) {
        gs0 += sx[k][lane];
        gs1 += sx[32 + k][lane];
    }
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__)
    __builtin_amdgcn_s_setprio(3);
#endif
    const int64_t row0 = (int64_t) blockIdx.x * kH2BlockRows + warp * 32;
    float my = -INFINITY;
    constexpr int U = 2;
    for (int j0 = 0; j0 < 32; j0 += U) {
        if (row0 + j0 >= n_rows) break;
        uint4 c[U];
        uint32_t s[U];
#pragma unroll
        for (int u = 0; u < U; ++u) {
            const int64_t row = min(row0 + j0 + u, n_rows - 1);
            c[u] = codes[(size_t) row * (kH2RowCodes / 16) + lane];
            s[u] = sc2[(size_t) row * (kH2RowScales / 2) + lane];
        }
        float a0[U], a1[U];
#pragma unroll
        for (int u = 0; u < U; ++u) a0[u] = 0.0f, a1[u] = 0.0f;
#pragma unroll 2
        for (int k = 0; k < 16; ++k) {
            const float x0 = sx[k][lane];
            const float x1 = sx[16 + k][lane];
            const float x2 = sx[32 + k][lane];
            const float x3 = sx[48 + k][lane];
            const int sh = 2 * k;
#pragma unroll
            for (int u = 0; u < U; ++u) {
                a0[u] = fmaf((float) ((c[u].x >> sh) & 3u), x0, a0[u]);
                a0[u] = fmaf((float) ((c[u].y >> sh) & 3u), x1, a0[u]);
                a1[u] = fmaf((float) ((c[u].z >> sh) & 3u), x2, a1[u]);
                a1[u] = fmaf((float) ((c[u].w >> sh) & 3u), x3, a1[u]);
            }
        }
#pragma unroll
        for (int u = 0; u < U; ++u) {
            const float s0 = __half2float(__ushort_as_half((unsigned short) (s[u] & 0xFFFFu)));
            const float s1 = __half2float(__ushort_as_half((unsigned short) (s[u] >> 16)));
            float d = s0 * (a0[u] - 1.5f * gs0) + s1 * (a1[u] - 1.5f * gs1);
            d = warp_sum(d);
            if (lane == j0 + u && row0 + j0 + u < n_rows) my = d;
        }
    }
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__)
    __builtin_amdgcn_s_setprio(0);
#endif
#else
    float xr[64];
#pragma unroll
    for (int k = 0; k < 64; ++k) xr[k] = x[64 * lane + k];
    float gs0 = 0.0f, gs1 = 0.0f;
#pragma unroll
    for (int k = 0; k < 32; ++k) gs0 += xr[k], gs1 += xr[32 + k];
    const int64_t row0 = (int64_t) blockIdx.x * kH2BlockRows + warp * 32;
    float my = -INFINITY;
    constexpr int U = 4;   // rows whose loads are out at once
    for (int j0 = 0; j0 < 32; j0 += U) {
        if (row0 + j0 >= n_rows) break;
        uint4 c[U];
        uint32_t s[U];
#pragma unroll
        for (int u = 0; u < U; ++u) {
            const int64_t row = min(row0 + j0 + u, n_rows - 1);   // (a row past the end: scored, not kept)
            c[u] = codes[(size_t) row * (kH2RowCodes / 16) + lane];
            s[u] = sc2[(size_t) row * (kH2RowScales / 2) + lane];
        }
#pragma unroll
        for (int u = 0; u < U; ++u) {
            const float s0 = __half2float(__ushort_as_half((unsigned short) (s[u] & 0xFFFFu)));
            const float s1 = __half2float(__ushort_as_half((unsigned short) (s[u] >> 16)));
            const float a0 = h2_word(c[u].x, xr) + h2_word(c[u].y, xr + 16);
            const float a1 = h2_word(c[u].z, xr + 32) + h2_word(c[u].w, xr + 48);
            float d = s0 * (a0 - 1.5f * gs0) + s1 * (a1 - 1.5f * gs1);
            d = warp_sum(d);
            if (lane == j0 + u && row0 + j0 + u < n_rows) my = d;
        }
    }
#endif
    const int64_t mine = row0 + lane;
    const float m = warp_max(my);
    const float e = my > -INFINITY ? __expf(my - m) : 0.0f;
    const float sum = warp_sum(e);
    // the warp's two best (the lower row of a tie)
    float v = my;
    for (int k = 0; k < 2; ++k) {
        float bv = v;
        int bi = v > -INFINITY ? (int) mine : 0x7fffffff;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = q4_xor_lane_f(bv, o);
            const int oi = q4_xor_lane_i(bi, o);
            if (ov > bv || (ov == bv && oi < bi)) bv = ov, bi = oi;
        }
        if (lane == 0) wv[warp * 2 + k] = bv, wi[warp * 2 + k] = bi;
        if (bi == (int) mine) v = -INFINITY;
    }
    if (lane == 0) wm[warp] = m, ws[warp] = sum;
    __syncthreads();
    if (tid == 0) {
        float M = -INFINITY;
        for (int w = 0; w < 8; ++w) M = fmaxf(M, wm[w]);
        float S = 0.0f;
        for (int w = 0; w < 8; ++w)
            if (wm[w] > -INFINITY) S += ws[w] * __expf(wm[w] - M);
        part_ms[blockIdx.x] = make_float2(M, S);
        for (int k = 0; k < kH2Keep; ++k) {
            int b = -1;
            for (int c = 0; c < 16; ++c)
                if (wi[c] != 0x7fffffff && (b < 0 || wv[c] > wv[b] || (wv[c] == wv[b] && wi[c] < wi[b]))) b = c;
            part_val[(size_t) blockIdx.x * kH2Keep + k] = b >= 0 ? wv[b] : -INFINITY;
            part_idx[(size_t) blockIdx.x * kH2Keep + k] = b >= 0 ? wi[b] : -1;
            if (b >= 0) wi[b] = 0x7fffffff;
        }
    }
}

// Batched 2-bit scorer: reads the 152 MiB 2-bit table ONCE for M (2..8) concurrent queries staged in FP16 LDS.
template <int MAX_B>
__global__ void __launch_bounds__(256) q4_head2_score_batch_kernel(const uint4* __restrict__ codes,
                                                                   const uint32_t* __restrict__ sc2,
                                                                   const float* __restrict__ x, int64_t n_rows,
                                                                   int n_batch, int n_parts,
                                                                   float* __restrict__ part_val,
                                                                   int32_t* __restrict__ part_idx,
                                                                   float2* __restrict__ part_ms) {
    __shared__ __half2 sx[MAX_B][32][33];  // 4.2 KiB per query, 0 LDS bank conflicts across 32 lanes
    __shared__ float wv[8 * 2];
    __shared__ int wi[8 * 2];
    __shared__ float wm[8], ws[8];
    const int tid = threadIdx.x;
    const int lane = tid & 31, warp = tid >> 5;
    for (int b = 0; b < n_batch; ++b) {
        const float* xb = x + (size_t) b * kH2In;
        for (int i = tid; i < kH2In / 2; i += 256) {
            const int l = i >> 5;   // 0..31
            const int p = i & 31;   // 0..31 (pair of floats within lane l's 64 values)
            const float x0 = fminf(fmaxf(xb[2 * i], -65504.0f), 65504.0f);
            const float x1 = fminf(fmaxf(xb[2 * i + 1], -65504.0f), 65504.0f);
            sx[b][p][l] = __floats2half2_rn(x0, x1);
        }
    }
    __syncthreads();
    float gs0[MAX_B], gs1[MAX_B];
#pragma unroll
    for (int b = 0; b < MAX_B; ++b) {
        float g0 = 0.0f, g1 = 0.0f;
        if (b < n_batch) {
#pragma unroll
            for (int p = 0; p < 16; ++p) {
                const float2 f0 = __half22float2(sx[b][p][lane]);
                const float2 f1 = __half22float2(sx[b][16 + p][lane]);
                g0 += f0.x + f0.y;
                g1 += f1.x + f1.y;
            }
        }
        gs0[b] = g0;
        gs1[b] = g1;
    }

#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__)
    __builtin_amdgcn_s_setprio(3);
#endif
    const int64_t row0 = (int64_t) blockIdx.x * kH2BlockRows + warp * 32;
    float my[MAX_B];
#pragma unroll
    for (int b = 0; b < MAX_B; ++b) my[b] = -INFINITY;
    for (int j = 0; j < 32; ++j) {
        if (row0 + j >= n_rows) break;
        const int64_t row = row0 + j;
        const uint4 cv = codes[(size_t) row * (kH2RowCodes / 16) + lane];
        const uint32_t sv = sc2[(size_t) row * (kH2RowScales / 2) + lane];
        const float s0 = __half2float(__ushort_as_half((unsigned short) (sv & 0xFFFFu)));
        const float s1 = __half2float(__ushort_as_half((unsigned short) (sv >> 16)));
        float a0[MAX_B], a1[MAX_B];
#pragma unroll
        for (int b = 0; b < MAX_B; ++b) a0[b] = 0.0f, a1[b] = 0.0f;
#pragma unroll
        for (int p = 0; p < 8; ++p) {
            const int sh = 4 * p;
            const float c0e = (float) ((cv.x >> sh) & 3u), c0o = (float) ((cv.x >> (sh + 2)) & 3u);
            const float c1e = (float) ((cv.y >> sh) & 3u), c1o = (float) ((cv.y >> (sh + 2)) & 3u);
            const float c2e = (float) ((cv.z >> sh) & 3u), c2o = (float) ((cv.z >> (sh + 2)) & 3u);
            const float c3e = (float) ((cv.w >> sh) & 3u), c3o = (float) ((cv.w >> (sh + 2)) & 3u);
#pragma unroll
            for (int b = 0; b < MAX_B; ++b) {
                if (b < n_batch) {
                    const float2 x0 = __half22float2(sx[b][p][lane]);
                    const float2 x1 = __half22float2(sx[b][8 + p][lane]);
                    const float2 x2 = __half22float2(sx[b][16 + p][lane]);
                    const float2 x3 = __half22float2(sx[b][24 + p][lane]);
                    a0[b] = fmaf(c0e, x0.x, fmaf(c0o, x0.y, a0[b]));
                    a0[b] = fmaf(c1e, x1.x, fmaf(c1o, x1.y, a0[b]));
                    a1[b] = fmaf(c2e, x2.x, fmaf(c2o, x2.y, a1[b]));
                    a1[b] = fmaf(c3e, x3.x, fmaf(c3o, x3.y, a1[b]));
                }
            }
        }
#pragma unroll
        for (int b = 0; b < MAX_B; ++b) {
            if (b < n_batch) {
                float d = warp_sum(s0 * (a0[b] - 1.5f * gs0[b]) + s1 * (a1[b] - 1.5f * gs1[b]));
                if (lane == j) my[b] = d;
            }
        }
    }
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__)
    __builtin_amdgcn_s_setprio(0);
#endif
    const int64_t mine = row0 + lane;
    for (int b = 0; b < n_batch; ++b) {
        const float mb = my[b];
        const float m = warp_max(mb);
        const float e = mb > -INFINITY ? __expf(mb - m) : 0.0f;
        const float sum = warp_sum(e);
        float v = mb;
        for (int k = 0; k < 2; ++k) {
            float bv = v;
            int bi = v > -INFINITY ? (int) mine : 0x7fffffff;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                const float ov = q4_xor_lane_f(bv, o);
                const int oi = q4_xor_lane_i(bi, o);
                if (ov > bv || (ov == bv && oi < bi)) bv = ov, bi = oi;
            }
            if (lane == 0) wv[warp * 2 + k] = bv, wi[warp * 2 + k] = bi;
            if (bi == (int) mine) v = -INFINITY;
        }
        if (lane == 0) wm[warp] = m, ws[warp] = sum;
        __syncthreads();
        if (tid == 0) {
            float M = -INFINITY;
            for (int w = 0; w < 8; ++w) M = fmaxf(M, wm[w]);
            float S = 0.0f;
            for (int w = 0; w < 8; ++w)
                if (wm[w] > -INFINITY) S += ws[w] * __expf(wm[w] - M);
            part_ms[(size_t) b * n_parts + blockIdx.x] = make_float2(M, S);
            float* pv = part_val + (size_t) b * n_parts * kH2Keep + (size_t) blockIdx.x * kH2Keep;
            int32_t* pi = part_idx + (size_t) b * n_parts * kH2Keep + (size_t) blockIdx.x * kH2Keep;
            for (int k = 0; k < kH2Keep; ++k) {
                int best = -1;
                for (int c = 0; c < 16; ++c)
                    if (wi[c] != 0x7fffffff &&
                        (best < 0 || wv[c] > wv[best] || (wv[c] == wv[best] && wi[c] < wi[best])))
                        best = c;
                pv[k] = best >= 0 ? wv[best] : -INFINITY;
                pi[k] = best >= 0 ? wi[best] : -1;
                if (best >= 0) wi[best] = 0x7fffffff;
            }
        }
        __syncthreads();
    }
}

// One block of 256 per batch query (blockIdx.x = query index): candidates within kH2Delta of the best copy score
// (at most kH2Cand), scored exactly from the Q6_K rows (a warp a row), the best the guess with its softmax probability.
__global__ void __launch_bounds__(256) q4_head2_final_kernel(const float* __restrict__ part_val_all,
                                                             const int32_t* __restrict__ part_idx_all,
                                                             const float2* __restrict__ part_ms_all, int n_parts,
                                                             const uint8_t* __restrict__ head,
                                                             const float* __restrict__ x_all,
                                                             Likeliest* __restrict__ out_all) {
    const int q = blockIdx.x;
    const float* part_val = part_val_all + (size_t) q * n_parts * kH2Keep;
    const int32_t* part_idx = part_idx_all + (size_t) q * n_parts * kH2Keep;
    const float2* part_ms = part_ms_all + (size_t) q * n_parts;
    const float* x = x_all + (size_t) q * kH2In;
    Likeliest* out = out_all + q;
    __shared__ float xs[kH2In];
    __shared__ float red[8];
    __shared__ float cv[kH2Cand], ev[kH2Cand];
    __shared__ int ci[kH2Cand];
    __shared__ int n_c;
    __shared__ float thr;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    for (int k = tid; k < kH2In; k += 256) xs[k] = x[k];
    // the rows' max and sum
    float M = -INFINITY;
    for (int p = tid; p < n_parts; p += 256) M = fmaxf(M, part_ms[p].x);
    M = warp_max(M);
    if (lane == 0) red[warp] = M;
    __syncthreads();
    M = red[0];
    for (int w = 1; w < 8; ++w) M = fmaxf(M, red[w]);
    __syncthreads();
    float S = 0.0f;
    for (int p = tid; p < n_parts; p += 256)
        if (part_ms[p].x > -INFINITY) S += part_ms[p].y * __expf(part_ms[p].x - M);
    S = warp_sum(S);
    if (lane == 0) red[warp] = S;
    __syncthreads();
    S = 0.0f;
    for (int w = 0; w < 8; ++w) S += red[w];
    // candidates: the copy scores within delta of the best, the delta halved until at most kH2Cand are in it
    const int n_all = n_parts * kH2Keep;
    if (tid == 0) thr = M - kH2Delta;
    __syncthreads();
    for (int tries = 0; tries < 12; ++tries) {
        if (tid == 0) n_c = 0;
        __syncthreads();
        int cnt = 0;
        for (int k = tid; k < n_all; k += 256) cnt += part_idx[k] >= 0 && part_val[k] >= thr;
        atomicAdd(&n_c, cnt);
        __syncthreads();
        const bool ok = n_c <= kH2Cand;
        __syncthreads();
        if (ok) break;
        if (tid == 0) thr = M - (M - thr) * 0.5f;
        __syncthreads();
    }
    if (tid == 0) n_c = 0;
    __syncthreads();
    for (int k = tid; k < n_all; k += 256)
        if (part_idx[k] >= 0 && part_val[k] >= thr) {
            const int at = atomicAdd(&n_c, 1);
            if (at < kH2Cand) ci[at] = part_idx[k], cv[at] = part_val[k];
        }
    __syncthreads();
    const int nc = min(n_c, kH2Cand);
    // exact scores
    for (int c = warp; c < nc; c += 8) {
        const uint8_t* row = head + (size_t) ci[c] * (kH2In / 256) * 210;
        float a = 0.0f;
        for (int i = lane; i < kH2In; i += 32) a = fmaf(h2_q6k(row + (size_t) (i >> 8) * 210, i & 255), xs[i], a);
        a = warp_sum(a);
        if (lane == 0) ev[c] = a;
    }
    __syncthreads();
    if (tid == 0) {
        int b = -1;
        for (int c = 0; c < nc; ++c)
            if (b < 0 || ev[c] > ev[b] || (ev[c] == ev[b] && ci[c] < ci[b])) b = c;
        if (b < 0) {
            out->token = 0;
            out->prob = 0.0f;
        } else {
            const float Mx = fmaxf(M, ev[b]);
            float Z = S * __expf(M - Mx);
            for (int c = 0; c < nc; ++c) Z += __expf(ev[c] - Mx) - __expf(cv[c] - Mx);
            const float top = __expf(ev[b] - Mx);
            out->token = ci[b];
            out->prob = top / fmaxf(Z, top);
        }
    }
}

}  // namespace

size_t q4_head2_bytes(int64_t n_rows) { return (size_t) n_rows * (kH2RowCodes + 2 * kH2RowScales); }

size_t q4_head2_scratch_bytes(int64_t n_rows, int max_rows) {
    const size_t nb = (size_t) ((n_rows + kH2BlockRows - 1) / kH2BlockRows);
    const size_t mr = (size_t) (max_rows > 0 ? max_rows : 1);
    return mr * (nb * kH2Keep * (sizeof(float) + sizeof(int32_t)) + nb * sizeof(float2)) + 64;
}

void q4_head2_pack(const void* head_q6k, int n_in, int64_t n_rows, void* copy, void* stream) {
    if (n_in != kH2In) throw std::logic_error("q4_head2_pack: rows of 2,048");
    uint8_t* codes = (uint8_t*) copy;
    unsigned short* scales = (unsigned short*) (codes + (size_t) n_rows * kH2RowCodes);  // FP16 bits
    const int64_t n = n_rows * kH2RowScales;
    q4_head2_pack_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, cs(stream)>>>((const uint8_t*) head_q6k, n_rows, codes,
                                                                                 scales);
    launched("q4_head2_pack");
}

void q4_head2_pick_batch(const void* copy, const void* head_q6k, const float* x, int64_t n_rows, int n_batch,
                         void* scratch, Likeliest* out, void* stream) {
    if (n_batch <= 0) return;
    const int nb = (int) ((n_rows + kH2BlockRows - 1) / kH2BlockRows);
    const uint8_t* codes = (const uint8_t*) copy;
    const uint32_t* sc2 = (const uint32_t*) (codes + (size_t) n_rows * kH2RowCodes);
    for (int at = 0; at < n_batch; at += 8) {
        const int m = (n_batch - at) < 8 ? (n_batch - at) : 8;
        float2* part_ms = (float2*) scratch;
        float* part_val = (float*) (part_ms + (size_t) m * nb);
        int32_t* part_idx = (int32_t*) (part_val + (size_t) m * nb * kH2Keep);
        const float* x_at = x + (size_t) at * kH2In;
        if (m == 1) {
            q4_head2_score_kernel<<<nb, 256, 0, cs(stream)>>>((const uint4*) codes, sc2, x_at, n_rows,
                                                              part_val, part_idx, part_ms);
            launched("q4_head2_score");
        } else if (m <= 2) {
            q4_head2_score_batch_kernel<2><<<nb, 256, 0, cs(stream)>>>((const uint4*) codes, sc2, x_at, n_rows, m, nb,
                                                                       part_val, part_idx, part_ms);
            launched("q4_head2_score_batch2");
        } else if (m <= 4) {
            q4_head2_score_batch_kernel<4><<<nb, 256, 0, cs(stream)>>>((const uint4*) codes, sc2, x_at, n_rows, m, nb,
                                                                       part_val, part_idx, part_ms);
            launched("q4_head2_score_batch4");
        } else {
            q4_head2_score_batch_kernel<8><<<nb, 256, 0, cs(stream)>>>((const uint4*) codes, sc2, x_at, n_rows, m, nb,
                                                                       part_val, part_idx, part_ms);
            launched("q4_head2_score_batch8");
        }
        q4_head2_final_kernel<<<m, 256, 0, cs(stream)>>>(part_val, part_idx, part_ms, nb, (const uint8_t*) head_q6k,
                                                         x_at, out + at);
        launched("q4_head2_final");
    }
}

void q4_head2_pick(const void* copy, const void* head_q6k, const float* x, int64_t n_rows, void* scratch,
                   Likeliest* out, void* stream) {
    q4_head2_pick_batch(copy, head_q6k, x, n_rows, 1, scratch, out, stream);
}

// ---- 8. Native Unrotated NVFP4-G16 KV Cache Kernels (--kv nvfp4, SM80+ CUDA) ----

namespace {

__global__ void q4_kv_store_nvfp4_kernel(const float* __restrict__ k, const float* __restrict__ v,
                                         uint8_t* __restrict__ k_nvfp4, uint8_t* __restrict__ v_nvfp4,
                                         int n_kv, int head_dim, int64_t pos, const long long* __restrict__ at,
                                         int row_off, int ring) {
    const size_t t = (size_t) blockIdx.x;
    const int h = (int) blockIdx.y;
    const bool is_v = blockIdx.z != 0u;
    const int tid = (int) threadIdx.x;

    const float x = (tid < head_dim)
                        ? (is_v ? v : k)[(t * (size_t) n_kv + (size_t) h) * (size_t) head_dim + (size_t) tid]
                        : 0.0f;
    float amax = fabsf(x);
#pragma unroll
    for (int o = 8; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o, 16));
    const uint8_t sc = kv_nvfp4_f32_to_ue4m3(amax * (1.0f / 6.0f));
    const float sf = kv_nvfp4_ue4m3_to_f32(sc);
    const float inv = sf > 0.0f ? 1.0f / sf : 0.0f;
    const uint8_t q = kv_nvfp4_f32_to_e2m1(x * inv);
    const uint8_t q_hi = (uint8_t) __shfl_xor_sync(0xffffffffu, (uint32_t) q, 1, 16);

    if (tid < head_dim) {
        const long long base_row = at ? *at : (long long) pos;
        long long dst_row = base_row + (long long) row_off + (long long) t;
        if (ring > 0) dst_row %= ring;
        const size_t packed_bytes = (size_t) (head_dim >> 1);
        const size_t head_bytes = packed_bytes + (size_t) (head_dim >> 4);
        uint8_t* dst = (is_v ? v_nvfp4 : k_nvfp4) + ((size_t) dst_row * (size_t) n_kv + (size_t) h) * head_bytes;
        if ((tid & 1) == 0) dst[tid >> 1] = (uint8_t) (q | (q_hi << 4));
        if ((tid & 15) == 0) dst[packed_bytes + (tid >> 4)] = sc;
    }
}

__device__ __forceinline__ void load_k8_nvfp4(const uint8_t* __restrict__ k_nvfp4, size_t row, int kvh, int n_kv,
                                              int dim, int d0, float* out8) {
    const size_t packed_bytes = (size_t) (dim >> 1);
    const size_t head_bytes = packed_bytes + (size_t) (dim >> 4);
    const uint8_t* base = k_nvfp4 + (row * (size_t) n_kv + (size_t) kvh) * head_bytes;
    const float sf = kv_nvfp4_ue4m3_to_f32(__ldg(base + packed_bytes + (d0 >> 4)));
    uint32_t w;
    if ((dim & 63) == 0) {
        w = __ldg(reinterpret_cast<const uint32_t*>(base + (d0 >> 1)));
    } else {
        const uint8_t* p = base + (d0 >> 1);
        w = (uint32_t) __ldg(p) | ((uint32_t) __ldg(p + 1) << 8) |
            ((uint32_t) __ldg(p + 2) << 16) | ((uint32_t) __ldg(p + 3) << 24);
    }
#pragma unroll
    for (int k = 0; k < 8; ++k) out8[k] = kv_nvfp4_e2m1_to_f32((w >> (4 * k)) & 0xFu) * sf;
}

__device__ __forceinline__ float load_v1_nvfp4(const uint8_t* __restrict__ v_nvfp4, size_t row, int kvh, int n_kv,
                                               int dim, int d) {
    const size_t packed_bytes = (size_t) (dim >> 1);
    const size_t head_bytes = packed_bytes + (size_t) (dim >> 4);
    const uint8_t* base = v_nvfp4 + (row * (size_t) n_kv + (size_t) kvh) * head_bytes;
    const float sf = kv_nvfp4_ue4m3_to_f32(__ldg(base + packed_bytes + (d >> 4)));
    const uint8_t byte = __ldg(base + (d >> 1));
    const uint8_t nib = (d & 1) ? (byte >> 4) : (byte & 0xFu);
    return kv_nvfp4_e2m1_to_f32(nib) * sf;
}

// Split-K chunked sparse GQA decode kernel over native NVFP4-G16 KV: grid = (n_chunks, n_kv, rows), block = 256.
template <int G_MAX>
__global__ void __launch_bounds__(256)
q4_qsa_attend_nvfp4_split_kernel(const float* __restrict__ q, const uint8_t* __restrict__ k_nvfp4,
                                 const uint8_t* __restrict__ v_nvfp4, const int32_t* __restrict__ sel_ids,
                                 int sel_cap, const int32_t* __restrict__ sel_count,
                                 float* __restrict__ part_acc, float* __restrict__ part_m, float* __restrict__ part_l,
                                 int n_chunks, int dim, int n_head, int n_kv, float scale, int ring) {
    __shared__ __align__(16) float sq[G_MAX][256];
    __shared__ float sp[G_MAX][kQsaChunk];
    __shared__ __align__(16) float spt[kQsaChunk][G_MAX];
    __shared__ int scell[kQsaChunk];

    const int chunk = blockIdx.x;
    const int kvh = blockIdx.y;
    const int qi = blockIdx.z;
    const int G = n_head / n_kv;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int n_ids = sel_count[qi];
    const int c0 = chunk * kQsaChunk;
    const int n_here = min(kQsaChunk, n_ids - c0);

    const size_t ml_base = ((size_t) qi * n_head + (size_t) kvh * G) * n_chunks + chunk;
    if (n_here <= 0) {
        if (tid < G) {
            part_m[ml_base + (size_t) tid * n_chunks] = -FLT_MAX;
            part_l[ml_base + (size_t) tid * n_chunks] = 0.0f;
        }
        return;
    }

    const float* q_base = q + ((size_t) qi * n_head + (size_t) kvh * G) * dim;
    for (int i = tid; i < G * dim; i += 256) {
        sq[i / dim][i % dim] = q_base[i];
    }
    if (tid < kQsaChunk) {
        int cell = (tid < n_here) ? sel_ids[(size_t) qi * sel_cap + c0 + tid] : -1;
        if (cell >= 0 && ring > 0) cell %= ring;
        scell[tid] = cell;
    }
    __syncthreads();

    for (int c = warp; c < n_here; c += 8) {
        const int cell = scell[c];
        if (cell < 0) {
            if (lane == 0) {
                for (int h = 0; h < G; ++h) sp[h][c] = -FLT_MAX;
            }
            continue;
        }
        const size_t row = (size_t) cell;
        float dot[G_MAX];
#pragma unroll
        for (int h = 0; h < G_MAX; ++h) dot[h] = 0.0f;
        for (int d0 = lane * 8; d0 < dim; d0 += 256) {
            float k8[8];
            load_k8_nvfp4(k_nvfp4, row, kvh, n_kv, dim, d0, k8);
            for (int h = 0; h < G; ++h) {
                const float4 qa = *reinterpret_cast<const float4*>(&sq[h][d0]);
                const float4 qb = *reinterpret_cast<const float4*>(&sq[h][d0 + 4]);
                dot[h] += k8[0] * qa.x + k8[1] * qa.y + k8[2] * qa.z + k8[3] * qa.w +
                          k8[4] * qb.x + k8[5] * qb.y + k8[6] * qb.z + k8[7] * qb.w;
            }
        }
        for (int h = 0; h < G; ++h) {
            const float s = warp_sum(dot[h]);
            if (lane == 0) sp[h][c] = s * scale;
        }
    }
    __syncthreads();

    for (int h = warp; h < G; h += 8) {
        const float s0 = (lane < n_here) ? sp[h][lane] : -FLT_MAX;
        const float s1 = (lane + 32 < n_here) ? sp[h][lane + 32] : -FLT_MAX;
        const float m = warp_max(fmaxf(s0, s1));
        const float w0 = (lane < n_here && s0 > -FLT_MAX * 0.5f) ? expf(s0 - m) : 0.0f;
        const float w1 = (lane + 32 < n_here && s1 > -FLT_MAX * 0.5f) ? expf(s1 - m) : 0.0f;
        const float l = warp_sum(w0 + w1);
        if (lane < n_here) spt[lane][h] = w0;
        if (lane + 32 < n_here) spt[lane + 32][h] = w1;
        if (lane == 0) {
            part_m[ml_base + (size_t) h * n_chunks] = m;
            part_l[ml_base + (size_t) h * n_chunks] = l;
        }
    }
    __syncthreads();

    if (tid < dim) {
        float acc[G_MAX];
#pragma unroll
        for (int h = 0; h < G_MAX; ++h) acc[h] = 0.0f;
        for (int c = 0; c < n_here; ++c) {
            const int cell = scell[c];
            if (cell < 0) continue;
            const float v = load_v1_nvfp4(v_nvfp4, (size_t) cell, kvh, n_kv, dim, tid);
            if ((G & 3) == 0) {
                const float4* p4 = reinterpret_cast<const float4*>(&spt[c][0]);
#pragma unroll
                for (int g4 = 0; g4 < G_MAX / 4; ++g4) {
                    if (g4 * 4 < G) {
                        const float4 w = p4[g4];
                        acc[g4 * 4 + 0] = fmaf(w.x, v, acc[g4 * 4 + 0]);
                        acc[g4 * 4 + 1] = fmaf(w.y, v, acc[g4 * 4 + 1]);
                        acc[g4 * 4 + 2] = fmaf(w.z, v, acc[g4 * 4 + 2]);
                        acc[g4 * 4 + 3] = fmaf(w.w, v, acc[g4 * 4 + 3]);
                    }
                }
            } else {
                for (int h = 0; h < G; ++h) acc[h] = fmaf(spt[c][h], v, acc[h]);
            }
        }
        for (int h = 0; h < G; ++h) {
            const size_t slot = ((size_t) qi * n_head + (size_t) kvh * G + h) * n_chunks + chunk;
            part_acc[slot * dim + tid] = acc[h];
        }
    }
}

// Single-pass batched sparse GQA fallback kernel over NVFP4-G16 KV: grid = (n_kv, rows), block = 256.
template <int G_MAX, bool G8 = false>
__global__ void __launch_bounds__(256)
q4_qsa_attend_nvfp4_batch_kernel(const float* __restrict__ q, const uint8_t* __restrict__ k_nvfp4,
                                 const uint8_t* __restrict__ v_nvfp4, const int32_t* __restrict__ sel_ids,
                                 int sel_cap, const int32_t* __restrict__ sel_count,
                                 float* __restrict__ out, int dim, int n_head, int n_kv, float scale, int ring) {
    __shared__ __align__(16) float sq[G_MAX][256];
    __shared__ float sp[G_MAX][kQsaChunk];
    __shared__ __align__(16) float spt[kQsaChunk][G_MAX];
    __shared__ int scell[kQsaChunk];
    __shared__ float s_m[G_MAX];
    __shared__ float s_l[G_MAX];
    __shared__ float s_alpha[G_MAX];

    const int kvh = blockIdx.x;
    const int qi = blockIdx.y;
    const int G = n_head / n_kv;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int n_ids = sel_count[qi];

    const float* q_base = q + ((size_t) qi * n_head + (size_t) kvh * G) * dim;
    for (int i = tid; i < G * dim; i += 256) sq[i / dim][i % dim] = q_base[i];
    if (tid < G) {
        s_m[tid] = -FLT_MAX;
        s_l[tid] = 0.0f;
    }
    __syncthreads();

    float acc[G_MAX];
#pragma unroll
    for (int h = 0; h < G_MAX; ++h) acc[h] = 0.0f;

    static_assert(!G8 || G_MAX == 8, "G8 is the eight-head instance");
    float qr[8][8];
    if constexpr (G8) {
        const int d0 = lane * 8;
#pragma unroll
        for (int h = 0; h < 8; ++h) {
#pragma unroll
            for (int j = 0; j < 8; ++j) qr[h][j] = (d0 < dim) ? sq[h][d0 + j] : 0.0f;
        }
    }

    for (int c0 = 0; c0 < n_ids; c0 += kQsaChunk) {
        const int n_here = min(kQsaChunk, n_ids - c0);
        if (tid < kQsaChunk) {
            int cell = (tid < n_here) ? sel_ids[(size_t) qi * sel_cap + c0 + tid] : -1;
            if (cell >= 0 && ring > 0) cell %= ring;
            scell[tid] = cell;
        }
        __syncthreads();

        if constexpr (G8) {
            for (int c = warp; c < n_here; c += 8) {
                const int cell = scell[c];
                if (cell < 0) {
                    if ((lane & 3) == 0) {
                        const int h = ((lane & 4) ? 1 : 0) + ((lane & 8) ? 2 : 0) + ((lane & 16) ? 4 : 0);
                        sp[h][c] = -FLT_MAX;
                    }
                    continue;
                }
                const size_t row = (size_t) cell;
                float dot[8];
#pragma unroll
                for (int h = 0; h < 8; ++h) dot[h] = 0.0f;
                const int d0 = lane * 8;
                if (d0 < dim) {
                    float k8[8];
                    load_k8_nvfp4(k_nvfp4, row, kvh, n_kv, dim, d0, k8);
#pragma unroll
                    for (int h = 0; h < 8; ++h) {
                        dot[h] += k8[0] * qr[h][0] + k8[1] * qr[h][1] + k8[2] * qr[h][2] + k8[3] * qr[h][3] +
                                  k8[4] * qr[h][4] + k8[5] * qr[h][5] + k8[6] * qr[h][6] + k8[7] * qr[h][7];
                    }
                }
                const bool b16 = (lane & 16) != 0;
                float r4[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float keep = b16 ? dot[j + 4] : dot[j];
                    const float send = b16 ? dot[j] : dot[j + 4];
                    r4[j] = keep + __shfl_xor_sync(0xffffffffu, send, 16, WARP);
                }
                const bool b8 = (lane & 8) != 0;
                float r2[2];
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const float keep = b8 ? r4[j + 2] : r4[j];
                    const float send = b8 ? r4[j] : r4[j + 2];
                    r2[j] = keep + __shfl_xor_sync(0xffffffffu, send, 8, WARP);
                }
                const bool b4 = (lane & 4) != 0;
                float t = (b4 ? r2[1] : r2[0]) + __shfl_xor_sync(0xffffffffu, b4 ? r2[0] : r2[1], 4, WARP);
                t += __shfl_xor_sync(0xffffffffu, t, 2, WARP);
                t += __shfl_xor_sync(0xffffffffu, t, 1, WARP);
                if ((lane & 3) == 0) sp[(b4 ? 1 : 0) + (b8 ? 2 : 0) + (b16 ? 4 : 0)][c] = t * scale;
            }
        } else {
            for (int c = warp; c < n_here; c += 8) {
                const int cell = scell[c];
                if (cell < 0) {
                    if (lane == 0) {
                        for (int h = 0; h < G; ++h) sp[h][c] = -FLT_MAX;
                    }
                    continue;
                }
                const size_t row = (size_t) cell;
                float dot[G_MAX];
#pragma unroll
                for (int h = 0; h < G_MAX; ++h) dot[h] = 0.0f;
                for (int d0 = lane * 8; d0 < dim; d0 += 256) {
                    float k8[8];
                    load_k8_nvfp4(k_nvfp4, row, kvh, n_kv, dim, d0, k8);
                    for (int h = 0; h < G; ++h) {
                        const float4 qa = *reinterpret_cast<const float4*>(&sq[h][d0]);
                        const float4 qb = *reinterpret_cast<const float4*>(&sq[h][d0 + 4]);
                        dot[h] += k8[0] * qa.x + k8[1] * qa.y + k8[2] * qa.z + k8[3] * qa.w +
                                  k8[4] * qb.x + k8[5] * qb.y + k8[6] * qb.z + k8[7] * qb.w;
                    }
                }
                for (int h = 0; h < G; ++h) {
                    const float s = warp_sum(dot[h]);
                    if (lane == 0) sp[h][c] = s * scale;
                }
            }
        }
        __syncthreads();

        for (int h = warp; h < G; h += 8) {
            const float s0 = (lane < n_here) ? sp[h][lane] : -FLT_MAX;
            const float s1 = (lane + 32 < n_here) ? sp[h][lane + 32] : -FLT_MAX;
            const float m_chunk = warp_max(fmaxf(s0, s1));
            const float m_old = s_m[h];
            const float m_new = fmaxf(m_old, m_chunk);
            const float alpha = (m_old > -FLT_MAX * 0.5f && m_new > -FLT_MAX * 0.5f) ? expf(m_old - m_new) : 0.0f;
            const float w0 = (lane < n_here && s0 > -FLT_MAX * 0.5f) ? expf(s0 - m_new) : 0.0f;
            const float w1 = (lane + 32 < n_here && s1 > -FLT_MAX * 0.5f) ? expf(s1 - m_new) : 0.0f;
            const float l_chunk = warp_sum(w0 + w1);
            __syncwarp();
            if (lane < n_here) sp[h][lane] = w0, spt[lane][h] = w0;
            if (lane + 32 < n_here) sp[h][lane + 32] = w1, spt[lane + 32][h] = w1;
            if (lane == 0) {
                s_alpha[h] = alpha;
                s_m[h] = m_new;
                s_l[h] = fmaf(s_l[h], alpha, l_chunk);
            }
        }
        __syncthreads();

        if (tid < dim) {
            for (int h = 0; h < G; ++h) acc[h] *= s_alpha[h];
            if constexpr (G8) {
                for (int c = 0; c < n_here; ++c) {
                    const int cell = scell[c];
                    if (cell < 0) continue;
                    const float v = load_v1_nvfp4(v_nvfp4, (size_t) cell, kvh, n_kv, dim, tid);
                    const float4 wa = *reinterpret_cast<const float4*>(&spt[c][0]);
                    const float4 wb = *reinterpret_cast<const float4*>(&spt[c][4]);
                    acc[0] = fmaf(wa.x, v, acc[0]);
                    acc[1] = fmaf(wa.y, v, acc[1]);
                    acc[2] = fmaf(wa.z, v, acc[2]);
                    acc[3] = fmaf(wa.w, v, acc[3]);
                    acc[4] = fmaf(wb.x, v, acc[4]);
                    acc[5] = fmaf(wb.y, v, acc[5]);
                    acc[6] = fmaf(wb.z, v, acc[6]);
                    acc[7] = fmaf(wb.w, v, acc[7]);
                }
            } else {
                for (int c = 0; c < n_here; ++c) {
                    const int cell = scell[c];
                    if (cell < 0) continue;
                    const float v = load_v1_nvfp4(v_nvfp4, (size_t) cell, kvh, n_kv, dim, tid);
                    for (int h = 0; h < G; ++h) acc[h] = fmaf(sp[h][c], v, acc[h]);
                }
            }
        }
        __syncthreads();
    }

    if (tid < dim) {
        float* o_base = out + ((size_t) qi * n_head + (size_t) kvh * G) * dim;
        for (int h = 0; h < G; ++h) {
            const float l = s_l[h];
            o_base[(size_t) h * dim + tid] = (l > 0.0f) ? (acc[h] / l) : 0.0f;
        }
    }
}

#if !defined(__HIPCC__) && !defined(STRATA_USE_HIP)
__device__ __forceinline__ void q4_mma16816(float* c, const uint32_t* a, const uint32_t* b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#else
    (void) c; (void) a; (void) b;
    __trap();
#endif
}

__device__ __forceinline__ uint32_t q4_pack_h2(float lo_k, float hi_k) {
    const __half2 h = __floats2half2_rn(lo_k, hi_k);
    return *reinterpret_cast<const uint32_t*>(&h);
}

// SM80+ exact FP16 Tensor Core QSA prompt attention over NVFP4-G16 KV (HD = 256, 1 <= G <= 16).
// Ported from upstream Niko1221/Strata#7983 (KV_MODE == 6): every finite E2M1 * UE4M3 product is exact in IEEE FP16,
// so K and V sub-blocks dequantize straight into shared __half rows (reusing one 16.9 KB kv buffer -> ~35.4 KB total
// smem, fitting 2 blocks/SM on Ampere/Ada/Hopper/Blackwell), with hi+lo FP16 splitting of Q and P (~1e-6 vs FP64).
__global__ void __launch_bounds__(128)
q4_qsa_attend_nvfp4_tc_kernel(const float* __restrict__ q, const uint8_t* __restrict__ k_nvfp4,
                              const uint8_t* __restrict__ v_nvfp4, const int32_t* __restrict__ sel_ids,
                              int sel_cap, const int32_t* __restrict__ sel_count, float* __restrict__ out,
                              int n_head, int n_kv, float scale_log2, int ring) {
    constexpr int HD = 256;
    constexpr int CH = 32;
    constexpr int THREADS = 128;
    constexpr int QS = HD + 8;
    constexpr int SUBS = HD / kKvNvfp4Group;   // 16
    constexpr int PACKED = HD / 2;             // 128
    constexpr int BYTES = PACKED + SUBS;       // 144

    __shared__ __align__(16) struct {
        __half qh[16][QS];
        __half ql[16][QS];
        __half kv[CH][QS];
        float s[16][CH + 1];
        float qmax[4];
        float alpha[16];
        float lsum[16];
        float mrow[16];
        int row[CH];
    } S;

    const int qi = (int) blockIdx.x;
    const int kvh = (int) blockIdx.y;
    const int G = n_head / n_kv;
    q += ((size_t) qi * (size_t) n_head + (size_t) kvh * (size_t) G) * (size_t) HD;
    out += ((size_t) qi * (size_t) n_head + (size_t) kvh * (size_t) G) * (size_t) HD;
    sel_ids += (size_t) qi * (size_t) sel_cap;
    const int n = __ldg(sel_count + qi);

    const int t = (int) threadIdx.x;
    const int lane = t & 31, warp = t >> 5;
    const int gid = lane >> 2, tig = lane & 3;

    // Power-of-two Q rescaling + hi/lo FP16 split (exact scaling, lo stays out of FP16 subnormals).
    float qm = 0.0f;
    for (int i = t; i < G * HD; i += THREADS) qm = fmaxf(qm, fabsf(q[i]));
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) qm = fmaxf(qm, __shfl_xor_sync(0xffffffffu, qm, o));
    if (lane == 0) S.qmax[warp] = qm;
    __syncthreads();
    qm = fmaxf(fmaxf(S.qmax[0], S.qmax[1]), fmaxf(S.qmax[2], S.qmax[3]));
    int qe = 0;
    if (qm > 0.0f) frexpf(qm, &qe);
    const float qup = ldexpf(1.0f, 14 - qe);
    const float qdown = ldexpf(scale_log2, qe - 14);

    for (int i = t; i < 16 * HD; i += THREADS) {
        const int h = i / HD, d = i % HD;
        const float x = h < G ? q[(size_t) h * HD + d] * qup : 0.0f;
        const __half hi = __float2half_rn(x);
        S.qh[h][d] = hi;
        S.ql[h][d] = __float2half_rn(x - __half2float(hi));
    }
    if (t < 16) {
        S.mrow[t] = -INFINITY;
        S.lsum[t] = 0.0f;
    }

    float acc[8][4];
#pragma unroll
    for (int j = 0; j < 8; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.0f;

    for (int c0 = 0; c0 < n; c0 += CH) {
        const int nh = min(CH, n - c0);
        if (t < CH) {
            int r = -1;
            if (t < nh) {
                int cell = __ldg(sel_ids + c0 + t);
                if (cell >= 0 && ring > 0) cell %= ring;
                r = cell;
            }
            S.row[t] = r;
        }
        __syncthreads();

        // Dequantize K sub-blocks straight into exact __half rows in S.kv.
        for (int i = t; i < CH * SUBS; i += THREADS) {
            const int c = i / SUBS, sb = i % SUBS;
            const int r = S.row[c];
            __half* dst = &S.kv[c][sb * kKvNvfp4Group];
            if (r >= 0) {
                const uint8_t* base = k_nvfp4 + ((size_t) r * (size_t) n_kv + (size_t) kvh) * (size_t) BYTES;
                const float sf = kv_nvfp4_ue4m3_to_f32(__ldg(base + PACKED + sb));
                const uint2 raw = __ldg(reinterpret_cast<const uint2*>(base + sb * 8));
                __half2* dst2 = reinterpret_cast<__half2*>(dst);
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const float v0 = kv_nvfp4_e2m1_to_f32((raw.x >> (8 * k)) & 0xFu) * sf;
                    const float v1 = kv_nvfp4_e2m1_to_f32((raw.x >> (8 * k + 4)) & 0xFu) * sf;
                    dst2[k] = __floats2half2_rn(v0, v1);
                }
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const float v0 = kv_nvfp4_e2m1_to_f32((raw.y >> (8 * k)) & 0xFu) * sf;
                    const float v1 = kv_nvfp4_e2m1_to_f32((raw.y >> (8 * k + 4)) & 0xFu) * sf;
                    dst2[4 + k] = __floats2half2_rn(v0, v1);
                }
            } else {
                reinterpret_cast<uint4*>(dst)[0] = make_uint4(0, 0, 0, 0);
                reinterpret_cast<uint4*>(dst)[1] = make_uint4(0, 0, 0, 0);
            }
        }
        __syncthreads();

        // Q K^T: warp w owns cells [8*w, 8*w + 8) across all 256 dims (16 k-steps of m16n8k16).
        {
            const int cb = warp * 8;
            float sc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int k0 = 0; k0 < HD; k0 += 16) {
                uint32_t ah[4], al[4], b[2];
                ah[0] = *reinterpret_cast<const uint32_t*>(&S.qh[gid][k0 + 2 * tig]);
                ah[1] = *reinterpret_cast<const uint32_t*>(&S.qh[gid + 8][k0 + 2 * tig]);
                ah[2] = *reinterpret_cast<const uint32_t*>(&S.qh[gid][k0 + 2 * tig + 8]);
                ah[3] = *reinterpret_cast<const uint32_t*>(&S.qh[gid + 8][k0 + 2 * tig + 8]);
                al[0] = *reinterpret_cast<const uint32_t*>(&S.ql[gid][k0 + 2 * tig]);
                al[1] = *reinterpret_cast<const uint32_t*>(&S.ql[gid + 8][k0 + 2 * tig]);
                al[2] = *reinterpret_cast<const uint32_t*>(&S.ql[gid][k0 + 2 * tig + 8]);
                al[3] = *reinterpret_cast<const uint32_t*>(&S.ql[gid + 8][k0 + 2 * tig + 8]);
                b[0] = *reinterpret_cast<const uint32_t*>(&S.kv[cb + gid][k0 + 2 * tig]);
                b[1] = *reinterpret_cast<const uint32_t*>(&S.kv[cb + gid][k0 + 2 * tig + 8]);
                q4_mma16816(sc, ah, b);
                q4_mma16816(sc, al, b);
            }
            const int c = cb + 2 * tig;
            const bool v0 = c < nh && S.row[c] >= 0;
            const bool v1 = (c + 1) < nh && S.row[c + 1] >= 0;
            S.s[gid][c]         = v0 ? sc[0] * qdown : -INFINITY;
            S.s[gid][c + 1]     = v1 ? sc[1] * qdown : -INFINITY;
            S.s[gid + 8][c]     = v0 ? sc[2] * qdown : -INFINITY;
            S.s[gid + 8][c + 1] = v1 ? sc[3] * qdown : -INFINITY;
        }
        __syncthreads();

        // Online softmax on S.s (16 rows, 8 threads/row, 4 cells/thread).
        {
            constexpr int PER = CH / 8;
            const int r = t >> 3, sub = t & 7;
            float x[PER], mx = -INFINITY;
#pragma unroll
            for (int j = 0; j < PER; ++j) {
                x[j] = S.s[r][sub * PER + j];
                mx = fmaxf(mx, x[j]);
            }
#pragma unroll
            for (int o = 1; o < 8; o <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
            const float m_old = S.mrow[r];
            const float m_new = fmaxf(m_old, mx);
            float sum = 0.0f;
#pragma unroll
            for (int j = 0; j < PER; ++j) {
                const float e = (x[j] == -INFINITY || m_new == -INFINITY) ? 0.0f : exp2f(x[j] - m_new);
                S.s[r][sub * PER + j] = e;
                sum += e;
            }
#pragma unroll
            for (int o = 1; o < 8; o <<= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
            __syncwarp();
            if (sub == 0) {
                const float a = (m_old == -INFINITY || m_new == -INFINITY) ? 0.0f : exp2f(m_old - m_new);
                S.alpha[r] = a;
                S.lsum[r] = fmaf(S.lsum[r], a, sum);
                S.mrow[r] = m_new;
            }
        }

        // Dequantize V sub-blocks straight into exact __half rows in S.kv (independent of S.s / softmax state).
        for (int i = t; i < CH * SUBS; i += THREADS) {
            const int c = i / SUBS, sb = i % SUBS;
            const int r = S.row[c];
            __half* dst = &S.kv[c][sb * kKvNvfp4Group];
            if (r >= 0) {
                const uint8_t* base = v_nvfp4 + ((size_t) r * (size_t) n_kv + (size_t) kvh) * (size_t) BYTES;
                const float sf = kv_nvfp4_ue4m3_to_f32(__ldg(base + PACKED + sb));
                const uint2 raw = __ldg(reinterpret_cast<const uint2*>(base + sb * 8));
                __half2* dst2 = reinterpret_cast<__half2*>(dst);
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const float v0 = kv_nvfp4_e2m1_to_f32((raw.x >> (8 * k)) & 0xFu) * sf;
                    const float v1 = kv_nvfp4_e2m1_to_f32((raw.x >> (8 * k + 4)) & 0xFu) * sf;
                    dst2[k] = __floats2half2_rn(v0, v1);
                }
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const float v0 = kv_nvfp4_e2m1_to_f32((raw.y >> (8 * k)) & 0xFu) * sf;
                    const float v1 = kv_nvfp4_e2m1_to_f32((raw.y >> (8 * k + 4)) & 0xFu) * sf;
                    dst2[4 + k] = __floats2half2_rn(v0, v1);
                }
            } else {
                reinterpret_cast<uint4*>(dst)[0] = make_uint4(0, 0, 0, 0);
                reinterpret_cast<uint4*>(dst)[1] = make_uint4(0, 0, 0, 0);
            }
        }
        __syncthreads();

        // P V: warp w owns output dims [64*w, 64*w + 64), P in [0, 1] scaled by 2^14 for exact hi+lo FP16 MMA.
        {
            constexpr float kPScale = 16384.0f;
            constexpr float kPInv = 1.0f / 16384.0f;
            float tmp[8][4];
#pragma unroll
            for (int j = 0; j < 8; ++j) tmp[j][0] = tmp[j][1] = tmp[j][2] = tmp[j][3] = 0.0f;
#pragma unroll
            for (int ks = 0; ks < CH / 16; ++ks) {
                const int cA = ks * 16 + 2 * tig, cB = cA + 8;
                const float p00 = S.s[gid][cA] * kPScale,     p01 = S.s[gid][cA + 1] * kPScale;
                const float p10 = S.s[gid + 8][cA] * kPScale, p11 = S.s[gid + 8][cA + 1] * kPScale;
                const float p02 = S.s[gid][cB] * kPScale,     p03 = S.s[gid][cB + 1] * kPScale;
                const float p12 = S.s[gid + 8][cB] * kPScale, p13 = S.s[gid + 8][cB + 1] * kPScale;
                uint32_t ah[4], al[4];
                ah[0] = q4_pack_h2(p00, p01);
                ah[1] = q4_pack_h2(p10, p11);
                ah[2] = q4_pack_h2(p02, p03);
                ah[3] = q4_pack_h2(p12, p13);
                {
                    const __half2* h = reinterpret_cast<const __half2*>(ah);
                    float2 f;
                    f = __half22float2(h[0]); al[0] = q4_pack_h2(p00 - f.x, p01 - f.y);
                    f = __half22float2(h[1]); al[1] = q4_pack_h2(p10 - f.x, p11 - f.y);
                    f = __half22float2(h[2]); al[2] = q4_pack_h2(p02 - f.x, p03 - f.y);
                    f = __half22float2(h[3]); al[3] = q4_pack_h2(p12 - f.x, p13 - f.y);
                }
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int d = warp * 64 + j * 8 + gid;
                    const __half2 h0 = __halves2half2(S.kv[cA][d], S.kv[cA + 1][d]);
                    const __half2 h1 = __halves2half2(S.kv[cB][d], S.kv[cB + 1][d]);
                    uint32_t b[2];
                    b[0] = *reinterpret_cast<const uint32_t*>(&h0);
                    b[1] = *reinterpret_cast<const uint32_t*>(&h1);
                    q4_mma16816(tmp[j], ah, b);
                    q4_mma16816(tmp[j], al, b);
                }
            }
            const float a0 = S.alpha[gid], a1 = S.alpha[gid + 8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                acc[j][0] = fmaf(acc[j][0], a0, tmp[j][0] * kPInv);
                acc[j][1] = fmaf(acc[j][1], a0, tmp[j][1] * kPInv);
                acc[j][2] = fmaf(acc[j][2], a1, tmp[j][2] * kPInv);
                acc[j][3] = fmaf(acc[j][3], a1, tmp[j][3] * kPInv);
            }
        }
    }
    __syncthreads();
    const float l0 = S.lsum[gid], l1 = S.lsum[gid + 8];
    const float i0 = l0 > 0.0f ? 1.0f / l0 : 0.0f;
    const float i1 = l1 > 0.0f ? 1.0f / l1 : 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int d = warp * 64 + j * 8 + 2 * tig;
        if (gid < G)
            *reinterpret_cast<float2*>(out + (size_t) gid * HD + d) = make_float2(acc[j][0] * i0, acc[j][1] * i0);
        if (gid + 8 < G)
            *reinterpret_cast<float2*>(out + (size_t) (gid + 8) * HD + d) = make_float2(acc[j][2] * i1, acc[j][3] * i1);
    }
}

bool q4_nvfp4_sm80() {
    int dev = 0, major = 0;
    return cudaGetDevice(&dev) == cudaSuccess &&
           cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess && major >= 8;
}
#endif

// Split-K dense causal/whole GQA kernel over native NVFP4-G16 KV: grid = (n_chunks, n_kv, rows), block = 256.
template <int G_MAX>
__global__ void __launch_bounds__(256)
q4_attend_nvfp4_split_kernel(const float* __restrict__ q, const uint8_t* __restrict__ k_nvfp4,
                             const uint8_t* __restrict__ v_nvfp4, int64_t pos, const long long* __restrict__ at,
                             int rows, bool whole, float* __restrict__ part_acc, float* __restrict__ part_m,
                             float* __restrict__ part_l, int n_chunks, int keys_per_chunk, int dim, int n_head,
                             int n_kv, float scale, int ring) {
    __shared__ __align__(16) float sq[G_MAX][256];
    __shared__ float sp[G_MAX][kQsaChunk];
    __shared__ __align__(16) float spt[kQsaChunk][G_MAX];
    __shared__ float s_m[G_MAX];
    __shared__ float s_l[G_MAX];
    __shared__ float s_alpha[G_MAX];

    const int chunk = blockIdx.x;
    const int kvh = blockIdx.y;
    const int qi = blockIdx.z;
    const int G = n_head / n_kv;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    const long long base_pos = at ? *at : (long long) pos;
    const long long n_valid = whole ? (base_pos + rows) : (base_pos + qi + 1);
    const long long c_start = (long long) chunk * (long long) keys_per_chunk;
    const long long c_end = min(n_valid, c_start + (long long) keys_per_chunk);

    const size_t ml_base = ((size_t) qi * n_head + (size_t) kvh * G) * n_chunks + chunk;
    if (c_start >= c_end) {
        if (tid < G) {
            part_m[ml_base + (size_t) tid * n_chunks] = -INFINITY;
            part_l[ml_base + (size_t) tid * n_chunks] = 0.0f;
        }
        return;
    }

    const float* q_base = q + ((size_t) qi * n_head + (size_t) kvh * G) * dim;
    for (int i = tid; i < G * dim; i += 256) sq[i / dim][i % dim] = q_base[i];
    if (tid < G) {
        s_m[tid] = -INFINITY;
        s_l[tid] = 0.0f;
    }
    __syncthreads();

    float acc[G_MAX];
#pragma unroll
    for (int h = 0; h < G_MAX; ++h) acc[h] = 0.0f;

    for (long long c0 = c_start; c0 < c_end; c0 += kQsaChunk) {
        const int n_here = (int) min((long long) kQsaChunk, c_end - c0);

        for (int c = warp; c < n_here; c += 8) {
            long long cell = c0 + c;
            if (ring > 0) cell %= ring;
            const size_t row = (size_t) cell;
            float dot[G_MAX];
#pragma unroll
            for (int h = 0; h < G_MAX; ++h) dot[h] = 0.0f;
            for (int d0 = lane * 8; d0 < dim; d0 += 256) {
                float k8[8];
                load_k8_nvfp4(k_nvfp4, row, kvh, n_kv, dim, d0, k8);
                for (int h = 0; h < G; ++h) {
                    const float4 qa = *reinterpret_cast<const float4*>(&sq[h][d0]);
                    const float4 qb = *reinterpret_cast<const float4*>(&sq[h][d0 + 4]);
                    dot[h] += k8[0] * qa.x + k8[1] * qa.y + k8[2] * qa.z + k8[3] * qa.w +
                              k8[4] * qb.x + k8[5] * qb.y + k8[6] * qb.z + k8[7] * qb.w;
                }
            }
            for (int h = 0; h < G; ++h) {
                const float s = warp_sum(dot[h]);
                if (lane == 0) sp[h][c] = s * scale;
            }
        }
        __syncthreads();

        for (int h = warp; h < G; h += 8) {
            const float s0 = (lane < n_here) ? sp[h][lane] : -INFINITY;
            const float s1 = (lane + 32 < n_here) ? sp[h][lane + 32] : -INFINITY;
            const float m_chunk = warp_max(fmaxf(s0, s1));
            const float m_old = s_m[h];
            const float m_new = fmaxf(m_old, m_chunk);
            const float alpha = (m_old == -INFINITY || m_new == -INFINITY) ? 0.0f : expf(m_old - m_new);
            const float w0 = (lane < n_here && s0 > -INFINITY) ? expf(s0 - m_new) : 0.0f;
            const float w1 = (lane + 32 < n_here && s1 > -INFINITY) ? expf(s1 - m_new) : 0.0f;
            const float l_chunk = warp_sum(w0 + w1);
            __syncwarp();
            if (lane < n_here) spt[lane][h] = w0;
            if (lane + 32 < n_here) spt[lane + 32][h] = w1;
            if (lane == 0) {
                s_alpha[h] = alpha;
                s_m[h] = m_new;
                s_l[h] = fmaf(s_l[h], alpha, l_chunk);
            }
        }
        __syncthreads();

        if (tid < dim) {
            for (int h = 0; h < G; ++h) acc[h] *= s_alpha[h];
            for (int c = 0; c < n_here; ++c) {
                long long cell = c0 + c;
                if (ring > 0) cell %= ring;
                const float v = load_v1_nvfp4(v_nvfp4, (size_t) cell, kvh, n_kv, dim, tid);
                if ((G & 3) == 0) {
                    const float4* p4 = reinterpret_cast<const float4*>(&spt[c][0]);
#pragma unroll
                    for (int g4 = 0; g4 < G_MAX / 4; ++g4) {
                        if (g4 * 4 < G) {
                            const float4 w = p4[g4];
                            acc[g4 * 4 + 0] = fmaf(w.x, v, acc[g4 * 4 + 0]);
                            acc[g4 * 4 + 1] = fmaf(w.y, v, acc[g4 * 4 + 1]);
                            acc[g4 * 4 + 2] = fmaf(w.z, v, acc[g4 * 4 + 2]);
                            acc[g4 * 4 + 3] = fmaf(w.w, v, acc[g4 * 4 + 3]);
                        }
                    }
                } else {
                    for (int h = 0; h < G; ++h) acc[h] = fmaf(spt[c][h], v, acc[h]);
                }
            }
        }
        __syncthreads();
    }

    if (tid < G) {
        part_m[ml_base + (size_t) tid * n_chunks] = s_m[tid];
        part_l[ml_base + (size_t) tid * n_chunks] = s_l[tid];
    }
    if (tid < dim) {
        for (int h = 0; h < G; ++h) {
            const size_t slot = ((size_t) qi * n_head + (size_t) kvh * G + h) * n_chunks + chunk;
            part_acc[slot * dim + tid] = acc[h];
        }
    }
}

__global__ void __launch_bounds__(256)
q4_attend_nvfp4_merge_kernel(const float* __restrict__ part_acc, const float* __restrict__ part_m,
                             const float* __restrict__ part_l, float* __restrict__ out, float* __restrict__ ml_out,
                             int n_chunks, int dim, int n_head) {
    const int h = blockIdx.x;
    const int qi = blockIdx.y;
    const int d = threadIdx.x;
    if (d >= dim) return;
    const size_t out_row = (size_t) qi * n_head + h;
    const size_t base = out_row * n_chunks;

    float m_max = -INFINITY;
    for (int k = 0; k < n_chunks; ++k) {
        const float mk = part_m[base + k];
        if (mk > m_max) m_max = mk;
    }
    float l_sum = 0.0f;
    float acc = 0.0f;
    for (int k = 0; k < n_chunks; ++k) {
        const float lk = part_l[base + k];
        if (lk > 0.0f && m_max > -INFINITY) {
            const float alpha = expf(part_m[base + k] - m_max);
            l_sum = fmaf(lk, alpha, l_sum);
            acc = fmaf(part_acc[(base + k) * dim + d], alpha, acc);
        }
    }
    if (ml_out && d == 0) {
        ml_out[2 * out_row + 0] = m_max;
        ml_out[2 * out_row + 1] = l_sum;
    }
    out[out_row * dim + d] = (l_sum > 0.0f) ? (acc / l_sum) : 0.0f;
}

// Single-pass batched dense causal/whole GQA kernel over NVFP4-G16 KV: grid = (n_kv, rows), block = 256.
template <int G_MAX, bool G8 = false>
__global__ void __launch_bounds__(256)
q4_attend_nvfp4_batch_kernel(const float* __restrict__ q, const uint8_t* __restrict__ k_nvfp4,
                             const uint8_t* __restrict__ v_nvfp4, int64_t pos, const long long* __restrict__ at,
                             int rows, bool whole, float* __restrict__ out, float* __restrict__ ml_out,
                             int dim, int n_head, int n_kv, float scale, int ring) {
    __shared__ __align__(16) float sq[G_MAX][256];
    __shared__ float sp[G_MAX][kQsaChunk];
    __shared__ __align__(16) float spt[kQsaChunk][G_MAX];
    __shared__ float s_m[G_MAX];
    __shared__ float s_l[G_MAX];
    __shared__ float s_alpha[G_MAX];

    const int kvh = blockIdx.x;
    const int qi = blockIdx.y;
    const int G = n_head / n_kv;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    const long long base_pos = at ? *at : (long long) pos;
    const long long n_valid = whole ? (base_pos + rows) : (base_pos + qi + 1);

    const float* q_base = q + ((size_t) qi * n_head + (size_t) kvh * G) * dim;
    for (int i = tid; i < G * dim; i += 256) sq[i / dim][i % dim] = q_base[i];
    if (tid < G) {
        s_m[tid] = -INFINITY;
        s_l[tid] = 0.0f;
    }
    __syncthreads();

    float acc[G_MAX];
#pragma unroll
    for (int h = 0; h < G_MAX; ++h) acc[h] = 0.0f;

    static_assert(!G8 || G_MAX == 8, "G8 is the eight-head instance");
    float qr[8][8];
    if constexpr (G8) {
        const int d0 = lane * 8;
#pragma unroll
        for (int h = 0; h < 8; ++h) {
#pragma unroll
            for (int j = 0; j < 8; ++j) qr[h][j] = (d0 < dim) ? sq[h][d0 + j] : 0.0f;
        }
    }

    for (long long c0 = 0; c0 < n_valid; c0 += kQsaChunk) {
        const int n_here = (int) min((long long) kQsaChunk, n_valid - c0);

        if constexpr (G8) {
            for (int c = warp; c < n_here; c += 8) {
                long long cell = c0 + c;
                if (ring > 0) cell %= ring;
                const size_t row = (size_t) cell;
                float dot[8];
#pragma unroll
                for (int h = 0; h < 8; ++h) dot[h] = 0.0f;
                const int d0 = lane * 8;
                if (d0 < dim) {
                    float k8[8];
                    load_k8_nvfp4(k_nvfp4, row, kvh, n_kv, dim, d0, k8);
#pragma unroll
                    for (int h = 0; h < 8; ++h) {
                        dot[h] += k8[0] * qr[h][0] + k8[1] * qr[h][1] + k8[2] * qr[h][2] + k8[3] * qr[h][3] +
                                  k8[4] * qr[h][4] + k8[5] * qr[h][5] + k8[6] * qr[h][6] + k8[7] * qr[h][7];
                    }
                }
                const bool b16 = (lane & 16) != 0;
                float r4[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float keep = b16 ? dot[j + 4] : dot[j];
                    const float send = b16 ? dot[j] : dot[j + 4];
                    r4[j] = keep + __shfl_xor_sync(0xffffffffu, send, 16, WARP);
                }
                const bool b8 = (lane & 8) != 0;
                float r2[2];
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const float keep = b8 ? r4[j + 2] : r4[j];
                    const float send = b8 ? r4[j] : r4[j + 2];
                    r2[j] = keep + __shfl_xor_sync(0xffffffffu, send, 8, WARP);
                }
                const bool b4 = (lane & 4) != 0;
                float t = (b4 ? r2[1] : r2[0]) + __shfl_xor_sync(0xffffffffu, b4 ? r2[0] : r2[1], 4, WARP);
                t += __shfl_xor_sync(0xffffffffu, t, 2, WARP);
                t += __shfl_xor_sync(0xffffffffu, t, 1, WARP);
                if ((lane & 3) == 0) sp[(b4 ? 1 : 0) + (b8 ? 2 : 0) + (b16 ? 4 : 0)][c] = t * scale;
            }
        } else {
            for (int c = warp; c < n_here; c += 8) {
                long long cell = c0 + c;
                if (ring > 0) cell %= ring;
                const size_t row = (size_t) cell;
                float dot[G_MAX];
#pragma unroll
                for (int h = 0; h < G_MAX; ++h) dot[h] = 0.0f;
                for (int d0 = lane * 8; d0 < dim; d0 += 256) {
                    float k8[8];
                    load_k8_nvfp4(k_nvfp4, row, kvh, n_kv, dim, d0, k8);
                    for (int h = 0; h < G; ++h) {
                        const float4 qa = *reinterpret_cast<const float4*>(&sq[h][d0]);
                        const float4 qb = *reinterpret_cast<const float4*>(&sq[h][d0 + 4]);
                        dot[h] += k8[0] * qa.x + k8[1] * qa.y + k8[2] * qa.z + k8[3] * qa.w +
                                  k8[4] * qb.x + k8[5] * qb.y + k8[6] * qb.z + k8[7] * qb.w;
                    }
                }
                for (int h = 0; h < G; ++h) {
                    const float s = warp_sum(dot[h]);
                    if (lane == 0) sp[h][c] = s * scale;
                }
            }
        }
        __syncthreads();

        for (int h = warp; h < G; h += 8) {
            const float s0 = (lane < n_here) ? sp[h][lane] : -INFINITY;
            const float s1 = (lane + 32 < n_here) ? sp[h][lane + 32] : -INFINITY;
            const float m_chunk = warp_max(fmaxf(s0, s1));
            const float m_old = s_m[h];
            const float m_new = fmaxf(m_old, m_chunk);
            const float alpha = (m_old == -INFINITY || m_new == -INFINITY) ? 0.0f : expf(m_old - m_new);
            const float w0 = (lane < n_here && s0 > -INFINITY) ? expf(s0 - m_new) : 0.0f;
            const float w1 = (lane + 32 < n_here && s1 > -INFINITY) ? expf(s1 - m_new) : 0.0f;
            const float l_chunk = warp_sum(w0 + w1);
            __syncwarp();
            if (lane < n_here) sp[h][lane] = w0, spt[lane][h] = w0;
            if (lane + 32 < n_here) sp[h][lane + 32] = w1, spt[lane + 32][h] = w1;
            if (lane == 0) {
                s_alpha[h] = alpha;
                s_m[h] = m_new;
                s_l[h] = fmaf(s_l[h], alpha, l_chunk);
            }
        }
        __syncthreads();

        if (tid < dim) {
            for (int h = 0; h < G; ++h) acc[h] *= s_alpha[h];
            if constexpr (G8) {
                for (int c = 0; c < n_here; ++c) {
                    long long cell = c0 + c;
                    if (ring > 0) cell %= ring;
                    const float v = load_v1_nvfp4(v_nvfp4, (size_t) cell, kvh, n_kv, dim, tid);
                    const float4 wa = *reinterpret_cast<const float4*>(&spt[c][0]);
                    const float4 wb = *reinterpret_cast<const float4*>(&spt[c][4]);
                    acc[0] = fmaf(wa.x, v, acc[0]);
                    acc[1] = fmaf(wa.y, v, acc[1]);
                    acc[2] = fmaf(wa.z, v, acc[2]);
                    acc[3] = fmaf(wa.w, v, acc[3]);
                    acc[4] = fmaf(wb.x, v, acc[4]);
                    acc[5] = fmaf(wb.y, v, acc[5]);
                    acc[6] = fmaf(wb.z, v, acc[6]);
                    acc[7] = fmaf(wb.w, v, acc[7]);
                }
            } else {
                for (int c = 0; c < n_here; ++c) {
                    long long cell = c0 + c;
                    if (ring > 0) cell %= ring;
                    const float v = load_v1_nvfp4(v_nvfp4, (size_t) cell, kvh, n_kv, dim, tid);
                    for (int h = 0; h < G; ++h) acc[h] = fmaf(sp[h][c], v, acc[h]);
                }
            }
        }
        __syncthreads();
    }

    if (ml_out && tid < G) {
        const size_t out_row = (size_t) qi * n_head + (size_t) kvh * G + tid;
        ml_out[2 * out_row + 0] = s_m[tid];
        ml_out[2 * out_row + 1] = s_l[tid];
    }
    if (tid < dim) {
        float* o_base = out + ((size_t) qi * n_head + (size_t) kvh * G) * dim;
        for (int h = 0; h < G; ++h) {
            const float l = s_l[h];
            o_base[(size_t) h * dim + tid] = (l > 0.0f) ? (acc[h] / l) : 0.0f;
        }
    }
}

bool g_qsa_nvfp4_tc = true;

}  // namespace

void q4_qsa_attend_nvfp4_tc(bool on) { g_qsa_nvfp4_tc = on; }

void q4_kv_store_nvfp4(const float* k, const float* v, uint8_t* k_nvfp4, uint8_t* v_nvfp4,
                       int n_kv, int head_dim, int64_t pos, int rows, void* stream, int ring) {
    if (rows <= 0) return;
    if (n_kv <= 0 || head_dim <= 0 || head_dim > 1024 || (head_dim % kKvNvfp4Group) != 0)
        throw std::invalid_argument("q4_kv_store_nvfp4: head_dim must be a multiple of 16 up to 1024");
    int row_off = 0;
    if (ring > 0 && rows > ring) {
        row_off = rows - ring;
        const size_t skip = (size_t) row_off * (size_t) n_kv * (size_t) head_dim;
        k += skip;
        if (v) v += skip;
        rows = ring;
    }
    const unsigned planes = (v != nullptr && v_nvfp4 != nullptr) ? 2u : 1u;
    const unsigned bdim = (unsigned) ((head_dim + 31) & ~31);
    const dim3 grid((unsigned) rows, (unsigned) n_kv, planes);
    q4_kv_store_nvfp4_kernel<<<grid, bdim, 0, cs(stream)>>>(k, v, k_nvfp4, v_nvfp4, n_kv, head_dim, pos, nullptr,
                                                            row_off, ring);
    launched("q4_kv_store_nvfp4");
}

void q4_kv_store_nvfp4_at(const float* k, const float* v, uint8_t* k_nvfp4, uint8_t* v_nvfp4,
                          int n_kv, int head_dim, const long long* at, int rows, int ring, void* stream) {
    if (rows <= 0) return;
    if (n_kv <= 0 || head_dim <= 0 || head_dim > 1024 || (head_dim % kKvNvfp4Group) != 0 || !at)
        throw std::invalid_argument("q4_kv_store_nvfp4_at: invalid geometry or null at");
    int row_off = 0;
    if (ring > 0 && rows > ring) {
        row_off = rows - ring;
        const size_t skip = (size_t) row_off * (size_t) n_kv * (size_t) head_dim;
        k += skip;
        if (v) v += skip;
        rows = ring;
    }
    const unsigned planes = (v != nullptr && v_nvfp4 != nullptr) ? 2u : 1u;
    const unsigned bdim = (unsigned) ((head_dim + 31) & ~31);
    const dim3 grid((unsigned) rows, (unsigned) n_kv, planes);
    q4_kv_store_nvfp4_kernel<<<grid, bdim, 0, cs(stream)>>>(k, v, k_nvfp4, v_nvfp4, n_kv, head_dim, 0, at,
                                                            row_off, ring);
    launched("q4_kv_store_nvfp4_at");
}

void q4_qsa_attend_nvfp4(const float* q, const uint8_t* k_nvfp4, const uint8_t* v_nvfp4,
                         const int32_t* sel_ids, int sel_cap, const int32_t* sel_count,
                         float* out, float* part_buf, size_t part_floats,
                         int dim, int n_head, int n_kv, int rows, float scale, int ring, void* stream) {
    if (rows <= 0) return;
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
    if (q4_qsa_v3_enabled() &&
        q4_qsa_attend_v3(q, nullptr, nullptr, Kvq8{}, Kvq8{}, k_nvfp4, v_nvfp4, sel_ids, sel_cap, sel_count,
                         out, part_buf, part_floats, dim, n_head, n_kv, rows, scale, ring, stream)) {
        return;
    }
#endif
    const int G = n_head / n_kv;
    if (dim <= 0 || dim > 256 || (dim % kKvNvfp4Group) != 0 || G < 1 || G > 16 || n_head % n_kv != 0 ||
        !k_nvfp4 || !v_nvfp4)
        throw std::invalid_argument("q4_qsa_attend_nvfp4: unsupported head geometry or null NVFP4 pools");

    const int n_chunks = (sel_cap + kQsaChunk - 1) / kQsaChunk;
    const size_t acc_floats = (size_t) rows * (size_t) n_head * (size_t) n_chunks * (size_t) dim;
    const size_t ml_floats = (size_t) rows * (size_t) n_head * (size_t) n_chunks;
    const size_t need_floats = acc_floats + 2 * ml_floats;

    if (rows <= 16 && n_chunks > 0 && part_buf != nullptr && part_floats >= need_floats) {
        float* part_acc = part_buf;
        float* part_m = part_buf + acc_floats;
        float* part_l = part_m + ml_floats;
        const dim3 blocks(n_chunks, n_kv, rows);
        if (G <= 8)
            q4_qsa_attend_nvfp4_split_kernel<8><<<blocks, 256, 0, cs(stream)>>>(
                q, k_nvfp4, v_nvfp4, sel_ids, sel_cap, sel_count,
                part_acc, part_m, part_l, n_chunks, dim, n_head, n_kv, scale, ring);
        else
            q4_qsa_attend_nvfp4_split_kernel<16><<<blocks, 256, 0, cs(stream)>>>(
                q, k_nvfp4, v_nvfp4, sel_ids, sel_cap, sel_count,
                part_acc, part_m, part_l, n_chunks, dim, n_head, n_kv, scale, ring);
        q4_qsa_merge_kernel<false><<<dim3(n_head, rows), 256, 0, cs(stream)>>>(
            part_acc, part_m, part_l, out, nullptr, nullptr, n_chunks, dim, n_head);
        launched("q4_qsa_attend_nvfp4_split");
        return;
    }

#if !defined(__HIPCC__) && !defined(STRATA_USE_HIP)
    if (g_qsa_nvfp4_tc && dim == 256 && q4_nvfp4_sm80()) {
        const float scale_log2 = scale * 1.4426950408889634f;
        const dim3 blocks((unsigned) rows, (unsigned) n_kv);
        q4_qsa_attend_nvfp4_tc_kernel<<<blocks, 128, 0, cs(stream)>>>(
            q, k_nvfp4, v_nvfp4, sel_ids, sel_cap, sel_count, out, n_head, n_kv, scale_log2, ring);
        launched("q4_qsa_attend_nvfp4_tc");
        return;
    }
#endif

    const dim3 blocks(n_kv, rows);
    if (G == 8 && g_qsa_g8)
        q4_qsa_attend_nvfp4_batch_kernel<8, true><<<blocks, 256, 0, cs(stream)>>>(
            q, k_nvfp4, v_nvfp4, sel_ids, sel_cap, sel_count, out, dim, n_head, n_kv, scale, ring);
    else if (G <= 8)
        q4_qsa_attend_nvfp4_batch_kernel<8, false><<<blocks, 256, 0, cs(stream)>>>(
            q, k_nvfp4, v_nvfp4, sel_ids, sel_cap, sel_count, out, dim, n_head, n_kv, scale, ring);
    else
        q4_qsa_attend_nvfp4_batch_kernel<16, false><<<blocks, 256, 0, cs(stream)>>>(
            q, k_nvfp4, v_nvfp4, sel_ids, sel_cap, sel_count, out, dim, n_head, n_kv, scale, ring);
    launched("q4_qsa_attend_nvfp4_batch");
}

void q4_attend_nvfp4(const float* q, const uint8_t* k_nvfp4, const uint8_t* v_nvfp4,
                     int64_t pos, int rows, float* out, float* part_buf, size_t part_floats,
                     int dim, int n_head, int n_kv, float scale, void* stream,
                     bool whole, const long long* at, int room, int ring, float* ml_out) {
    if (rows <= 0) return;
    const int G = n_head / n_kv;
    if (dim <= 0 || dim > 256 || (dim % kKvNvfp4Group) != 0 || G < 1 || G > 16 || n_head % n_kv != 0 ||
        !k_nvfp4 || !v_nvfp4)
        throw std::invalid_argument("q4_attend_nvfp4: unsupported head geometry or null NVFP4 pools");
    if (at && room < 1)
        throw std::invalid_argument("q4_attend_nvfp4: device position `at` requires room >= 1");

    const int64_t max_keys = at ? (int64_t) room : (pos + (int64_t) rows);
    int keys_per_chunk = kQsaChunk;
    int n_chunks = 0;
    bool use_split = false;
    if (rows <= 16 && part_buf != nullptr && max_keys > 0) {
        while (keys_per_chunk <= 4096) {
            const int64_t nc = (max_keys + keys_per_chunk - 1) / keys_per_chunk;
            if (nc <= 65535) {
                const size_t need = (size_t) rows * (size_t) n_head * (size_t) nc * (size_t) (dim + 2);
                if (need <= part_floats) {
                    n_chunks = (int) nc;
                    use_split = true;
                    break;
                }
            }
            keys_per_chunk <<= 1;
        }
    }

    if (use_split) {
        const size_t acc_floats = (size_t) rows * (size_t) n_head * (size_t) n_chunks * (size_t) dim;
        const size_t ml_floats = (size_t) rows * (size_t) n_head * (size_t) n_chunks;
        float* part_acc = part_buf;
        float* part_m = part_buf + acc_floats;
        float* part_l = part_m + ml_floats;
        const dim3 blocks(n_chunks, n_kv, rows);
        if (G <= 8)
            q4_attend_nvfp4_split_kernel<8><<<blocks, 256, 0, cs(stream)>>>(
                q, k_nvfp4, v_nvfp4, pos, at, rows, whole, part_acc, part_m, part_l,
                n_chunks, keys_per_chunk, dim, n_head, n_kv, scale, ring);
        else
            q4_attend_nvfp4_split_kernel<16><<<blocks, 256, 0, cs(stream)>>>(
                q, k_nvfp4, v_nvfp4, pos, at, rows, whole, part_acc, part_m, part_l,
                n_chunks, keys_per_chunk, dim, n_head, n_kv, scale, ring);
        q4_attend_nvfp4_merge_kernel<<<dim3(n_head, rows), 256, 0, cs(stream)>>>(
            part_acc, part_m, part_l, out, ml_out, n_chunks, dim, n_head);
        launched("q4_attend_nvfp4_split");
        return;
    }

    const dim3 blocks(n_kv, rows);
    if (G == 8 && g_qsa_g8)
        q4_attend_nvfp4_batch_kernel<8, true><<<blocks, 256, 0, cs(stream)>>>(
            q, k_nvfp4, v_nvfp4, pos, at, rows, whole, out, ml_out, dim, n_head, n_kv, scale, ring);
    else if (G <= 8)
        q4_attend_nvfp4_batch_kernel<8, false><<<blocks, 256, 0, cs(stream)>>>(
            q, k_nvfp4, v_nvfp4, pos, at, rows, whole, out, ml_out, dim, n_head, n_kv, scale, ring);
    else
        q4_attend_nvfp4_batch_kernel<16, false><<<blocks, 256, 0, cs(stream)>>>(
            q, k_nvfp4, v_nvfp4, pos, at, rows, whole, out, ml_out, dim, n_head, n_kv, scale, ring);
    launched("q4_attend_nvfp4_batch");
}

// ---- 9. Opt-in Batched FP16 KV Append (STRATA_POLY_BATCH_KV_F16=1, ported from upstream 744b5d74b) ----

bool q4_batch_kv_f16_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_POLY_BATCH_KV_F16");
        return !(v != nullptr && v[0] == '0');
    }();
    return on;
}

__global__ void q4_kv_append_f16_steps_kernel(
        half* __restrict__ keys, half* __restrict__ vals,
        const float* __restrict__ k, const float* __restrict__ v,
        int kv_stride, int64_t pos_base, int ring,
        const long long* __restrict__ at, int t_off,
        half* __restrict__ h_keys, half* __restrict__ h_vals) {
    const int d = (int) blockIdx.x * (int) blockDim.x + (int) threadIdx.x;
    if (d >= kv_stride) return;
    const int t = t_off + (int) blockIdx.y;
    const int64_t p = (at != nullptr ? (int64_t) (*at) : pos_base) + (int64_t) t;
    const int64_t dst_row = (ring > 0) ? (p % ring) : p;
    const size_t src_idx = (size_t) t * (size_t) kv_stride + (size_t) d;
    const size_t dst_idx = (size_t) dst_row * (size_t) kv_stride + (size_t) d;
    const half hk = __float2half(k[src_idx]);
    const half hv = __float2half(v[src_idx]);
    keys[dst_idx] = hk;
    vals[dst_idx] = hv;
    if (h_keys != nullptr && h_vals != nullptr) {
        const size_t h_idx = (size_t) p * (size_t) kv_stride + (size_t) d;
        h_keys[h_idx] = hk;
        h_vals[h_idx] = hv;
    }
}

void q4_kv_append_f16_steps(uint16_t* keys, uint16_t* vals, const float* k, const float* v,
                            int kv_stride, int64_t pos, int rows, int ring, void* stream,
                            const long long* at, uint16_t* h_keys, uint16_t* h_vals) {
    if (rows <= 0 || kv_stride <= 0) return;
    constexpr int kThreads = 256;
    constexpr int kMaxGridY = 32768;
    const unsigned gx = (unsigned) ((kv_stride + kThreads - 1) / kThreads);
    for (int t0 = 0; t0 < rows; t0 += kMaxGridY) {
        const int n_chunk = (rows - t0 < kMaxGridY) ? (rows - t0) : kMaxGridY;
        const dim3 grid(gx, (unsigned) n_chunk);
        q4_kv_append_f16_steps_kernel<<<grid, kThreads, 0, cs(stream)>>>(
            reinterpret_cast<half*>(keys), reinterpret_cast<half*>(vals), k, v,
            kv_stride, pos, ring, at, t0,
            reinterpret_cast<half*>(h_keys), reinterpret_cast<half*>(h_vals));
    }
    launched("q4_kv_append_f16_steps");
}

__global__ void q4_kv_append_f16_seqs_kernel(
        const float* __restrict__ k, const float* __restrict__ v,
        const Q4KvF16Seqs seqs, const long long* __restrict__ at,
        int kv_stride) {
    const int d = (int) blockIdx.x * (int) blockDim.x + (int) threadIdx.x;
    if (d >= kv_stride) return;
    const int t = (int) blockIdx.y;
    const int64_t dst_row = (int64_t) at[2 * t];
    const size_t src_idx = (size_t) t * (size_t) kv_stride + (size_t) d;
    const size_t dst_idx = (size_t) dst_row * (size_t) kv_stride + (size_t) d;
    reinterpret_cast<half*>(seqs.keys[t])[dst_idx] = __float2half(k[src_idx]);
    reinterpret_cast<half*>(seqs.vals[t])[dst_idx] = __float2half(v[src_idx]);
}

void q4_kv_append_f16_seqs(const float* k, const float* v, const Q4KvF16Seqs& seqs,
                           const long long* at, int kv_stride, int rows, void* stream) {
    if (rows <= 0 || kv_stride <= 0) return;
    if (rows > Q4KvF16Seqs::kMax) throw std::invalid_argument("q4_kv_append_f16_seqs: too many rows");
    constexpr int kThreads = 256;
    const dim3 grid((unsigned) ((kv_stride + kThreads - 1) / kThreads), (unsigned) rows);
    q4_kv_append_f16_seqs_kernel<<<grid, kThreads, 0, cs(stream)>>>(k, v, seqs, at, kv_stride);
    launched("q4_kv_append_f16_seqs");
}

// ---- 10. MTP Leviathan Top-16 Logits Sampler & MEGA_GRAPH Verify->Draft Chaining ----

namespace {

constexpr int kMtpTopBlocks = 64;
constexpr int kMtpTopK = 16;

__device__ __forceinline__ bool q4_better_cand(float va, int ia, float vb, int ib) {
    return (va > vb) || (va == vb && ia < ib);
}

template <int OFF>
__device__ __forceinline__ void q4_topk_step3(float& v, int& id, int& who) {
    const float ov = __shfl_xor_sync(0xffffffffu, v, OFF, WARP);
    const int oi = __shfl_xor_sync(0xffffffffu, id, OFF, WARP);
    const int ow = __shfl_xor_sync(0xffffffffu, who, OFF, WARP);
    if (q4_better_cand(ov, oi, v, id)) {
        v = ov;
        id = oi;
        who = ow;
    }
}

__device__ __forceinline__ float q4_mtp_philox_uniform(uint64_t seed, uint64_t counter) {
    uint32_t c0 = (uint32_t) (counter & 0xffffffffull);
    uint32_t c1 = (uint32_t) (counter >> 32);
    uint32_t c2 = 0x4D545051u;  // "MTPQ" stream tag
    uint32_t c3 = 0u;
    uint32_t k0 = (uint32_t) (seed & 0xffffffffull);
    uint32_t k1 = (uint32_t) (seed >> 32);
#pragma unroll
    for (int r = 0; r < 10; ++r) {
        const uint64_t p0 = (uint64_t) c0 * 0xD2511F53ull;
        const uint64_t p1 = (uint64_t) c2 * 0xCD9E8D57ull;
        const uint32_t lo0 = (uint32_t) p0;
        const uint32_t hi0 = (uint32_t) (p0 >> 32);
        const uint32_t lo1 = (uint32_t) p1;
        const uint32_t hi1 = (uint32_t) (p1 >> 32);
        c0 = hi1 ^ c1 ^ k0;
        c1 = lo1;
        c2 = hi0 ^ c3 ^ k1;
        c3 = lo0;
        k0 += 0x9E3779B9u;
        k1 += 0xBB67AE85u;
    }
    return (float) (c0 >> 8) * (1.0f / 16777216.0f);
}

// Zero-local-stack exact per-block top-16 over logits[c0..c1): keeps sorted per-thread top-16 in shared memory
// (256 * 17 * 8 B = 34,816 B <= 48 KiB) so local stack is 0 B.
__global__ void __launch_bounds__(256) q4_mtp_logits_topk16_blocks_kernel(
        const float* __restrict__ logits, int n, float* __restrict__ cval, int32_t* __restrict__ cidx) {
    pdl_wait();
    __shared__ float sv[256][kMtpTopK + 1];
    __shared__ int32_t si[256][kMtpTopK + 1];
    __shared__ float wv[8];
    __shared__ int32_t wi[8], wt[8];

    const int blk = (int) blockIdx.x, tid = (int) threadIdx.x;
    const int lane = tid & 31, warp = tid >> 5;
    const int cs = (n + kMtpTopBlocks - 1) / kMtpTopBlocks;
    const int c0 = blk * cs;
    const int c1 = min(c0 + cs, n);
    const float ninf = __int_as_float(0xff800000);

    for (int j = 0; j < kMtpTopK; ++j) {
        sv[tid][j] = ninf;
        si[tid][j] = 0x7fffffff;
    }

    for (int i = c0 + tid; i < c1; i += 256) {
        float v = logits[i];
        int id = i;
        if (!isfinite(v) || !(v > sv[tid][kMtpTopK - 1])) continue;
        for (int j = 0; j < kMtpTopK; ++j) {
            if (v > sv[tid][j]) {
                const float tv = sv[tid][j];
                const int ti = si[tid][j];
                sv[tid][j] = v;
                si[tid][j] = id;
                v = tv;
                id = ti;
            }
        }
    }

    int head = 0;
    for (int k = 0; k < kMtpTopK; ++k) {
        float v = (head < kMtpTopK) ? sv[tid][head] : ninf;
        int id = (head < kMtpTopK) ? si[tid][head] : 0x7fffffff;
        int who = tid;
        q4_topk_step3<16>(v, id, who);
        q4_topk_step3<8>(v, id, who);
        q4_topk_step3<4>(v, id, who);
        q4_topk_step3<2>(v, id, who);
        q4_topk_step3<1>(v, id, who);
        if (lane == 0) {
            wv[warp] = v;
            wi[warp] = id;
            wt[warp] = who;
        }
        __syncthreads();
        float bv = wv[0];
        int bi = wi[0], bw = wt[0];
        for (int w = 1; w < 8; ++w) {
            if (q4_better_cand(wv[w], wi[w], bv, bi)) {
                bv = wv[w];
                bi = wi[w];
                bw = wt[w];
            }
        }
        if (tid == 0) {
            const int o = blk * kMtpTopK + k;
            cval[o] = bv;
            cidx[o] = (bv > ninf) ? bi : -1;
        }
        if (tid == bw) ++head;
        __syncthreads();
    }
    pdl_trigger();
}

__global__ void __launch_bounds__(256) q4_mtp_logits_topk16_merge_sample_kernel(
        const float* __restrict__ cval, const int32_t* __restrict__ cidx,
        const int32_t* __restrict__ idx_map, float draw_temp, uint64_t seed, uint64_t counter,
        Likeliest* __restrict__ out, int32_t* __restrict__ out_q_ids, float* __restrict__ out_q_p) {
    pdl_wait();
    constexpr int kNC = kMtpTopBlocks * kMtpTopK;
    __shared__ float sv[kNC];
    __shared__ int32_t si[kNC];
    __shared__ float wv[8];
    __shared__ int32_t wi[8], wp[8];
    __shared__ float tv[kMtpTopK];
    __shared__ int32_t tt[kMtpTopK];
    __shared__ float tp[kMtpTopK];

    const int tid = (int) threadIdx.x;
    const float ninf = __int_as_float(0xff800000);
    for (int i = tid; i < kNC; i += 256) {
        sv[i] = cval[i];
        si[i] = cidx[i];
    }
    __syncthreads();

    for (int k = 0; k < kMtpTopK; ++k) {
        float bv = ninf;
        int bi = 0x7fffffff, bp = -1;
        for (int i = tid; i < kNC; i += 256) {
            if (si[i] >= 0 && q4_better_cand(sv[i], si[i], bv, bi)) {
                bv = sv[i];
                bi = si[i];
                bp = i;
            }
        }
        q4_topk_step3<16>(bv, bi, bp);
        q4_topk_step3<8>(bv, bi, bp);
        q4_topk_step3<4>(bv, bi, bp);
        q4_topk_step3<2>(bv, bi, bp);
        q4_topk_step3<1>(bv, bi, bp);
        if ((tid & 31) == 0) {
            wv[tid >> 5] = bv;
            wi[tid >> 5] = bi;
            wp[tid >> 5] = bp;
        }
        __syncthreads();
        if (tid == 0) {
            float v = wv[0];
            int ix = wi[0], p = wp[0];
            for (int w = 1; w < 8; ++w) {
                if (q4_better_cand(wv[w], wi[w], v, ix)) {
                    v = wv[w];
                    ix = wi[w];
                    p = wp[w];
                }
            }
            if (p >= 0) si[p] = -1;
            tv[k] = (p >= 0) ? v : ninf;
            tt[k] = (p >= 0) ? (idx_map ? idx_map[ix] : ix) : -1;
            tp[k] = 0.0f;
        }
        __syncthreads();
    }

    if (tid == 0) {
        int bj = 0;
        float bv = tv[0];
        for (int j = 1; j < kMtpTopK; ++j) {
            if (tv[j] > bv || (tv[j] == bv && tt[j] >= 0 && (tt[bj] < 0 || tt[j] < tt[bj]))) {
                bv = tv[j];
                bj = j;
            }
        }
        int pick = bj;
        float pick_p = 1.0f;
        if (draw_temp > 0.0f && bv > ninf) {
            const float inv_t = 1.0f / draw_temp;
            float zt = 0.0f;
            for (int j = 0; j < kMtpTopK; ++j) {
                const float e = (tv[j] > ninf) ? ((tv[j] == bv) ? 1.0f : __expf((tv[j] - bv) * inv_t)) : 0.0f;
                tp[j] = e;
                zt += e;
            }
            if (zt > 0.0f) {
                const float inv_zt = 1.0f / zt;
                const float u = q4_mtp_philox_uniform(seed, counter);
                float cum = 0.0f;
                int chosen = -1;
                int last_pos = bj;
                for (int j = 0; j < kMtpTopK; ++j) {
                    const float pj = tp[j] * inv_zt;
                    tp[j] = pj;
                    if (pj > 0.0f) {
                        last_pos = j;
                        cum += pj;
                        if (chosen < 0 && u < cum) chosen = j;
                    }
                }
                pick = (chosen >= 0) ? chosen : last_pos;
                pick_p = tp[pick];
            } else {
                tp[bj] = 1.0f;
            }
        } else if (bv > ninf) {
            float z = 0.0f;
            for (int j = 0; j < kMtpTopK; ++j) {
                const float e = (tv[j] > ninf) ? __expf(tv[j] - bv) : 0.0f;
                tp[j] = e;
                z += e;
            }
            const float inv_z = (z > 0.0f) ? (1.0f / z) : 1.0f;
            for (int j = 0; j < kMtpTopK; ++j) tp[j] *= inv_z;
            pick_p = tp[bj];
        }
        if (out) {
            out->token = (tt[pick] >= 0) ? tt[pick] : 0;
            out->prob = pick_p;
        }
        if (out_q_ids && out_q_p) {
            for (int j = 0; j < kMtpTopK; ++j) {
                out_q_ids[j] = tt[j];
                out_q_p[j] = tp[j];
            }
        }
    }
    pdl_trigger();
}

__global__ void __launch_bounds__(32) q4_mega_accept_df2_kernel(
        const Likeliest* __restrict__ w_pick, Q4MegaTokens cand, int t, int64_t pos0,
        int32_t epoch, int32_t mask_id, int block_size, int32_t* __restrict__ df2_d_meta) {
    if (threadIdx.x != 0) return;
    int right = 0;
    while (right + 1 < t && w_pick[right].token == cand.tok[right + 1]) ++right;
    const int32_t anchor = w_pick[right].token;
    const int32_t next_s = (int32_t) (pos0 + right + 1);
    for (int i = 0; i < 8; ++i) df2_d_meta[i] = 0;
    for (int i = 0; i < 8; ++i) df2_d_meta[8 + i] = next_s + i;
    df2_d_meta[16] = anchor;
    df2_d_meta[17] = next_s;
    df2_d_meta[18] = epoch;
    for (int i = 19; i <= 23; ++i) df2_d_meta[i] = 0;
    df2_d_meta[24] = anchor;
    for (int i = 1; i < 8; ++i) df2_d_meta[24 + i] = (i < block_size) ? mask_id : mask_id;
}

}  // namespace

size_t q4_mtp_logits_topk16_scratch_bytes() {
    return (size_t) kMtpTopBlocks * (size_t) kMtpTopK * (sizeof(float) + sizeof(int32_t));
}

void q4_mtp_logits_topk16_sample(const float* logits, const int32_t* idx_map, int64_t n_vocab,
                                 float draw_temp, uint64_t seed, uint64_t counter,
                                 void* scratch, Likeliest* out, int32_t* out_q_ids, float* out_q_p,
                                 void* stream) {
    if (!logits || !scratch || n_vocab <= 0) {
        throw std::invalid_argument("q4_mtp_logits_topk16_sample: invalid args");
    }
    float* cval = static_cast<float*>(scratch);
    int32_t* cidx = reinterpret_cast<int32_t*>(cval + kMtpTopBlocks * kMtpTopK);
    launch_pdl(q4_mtp_logits_topk16_blocks_kernel, dim3(kMtpTopBlocks), dim3(256), 0, cs(stream),
               logits, (int) n_vocab, cval, cidx);
    launch_pdl(q4_mtp_logits_topk16_merge_sample_kernel, dim3(1), dim3(256), 0, cs(stream),
               cval, cidx, idx_map, draw_temp, seed, counter, out, out_q_ids, out_q_p);
    launched("q4_mtp_logits_topk16_sample");
}

void q4_mega_accept_df2(const Likeliest* w_pick, Q4MegaTokens cand, int t, int64_t pos0,
                        int32_t epoch, int32_t mask_id, int block_size,
                        int32_t* df2_d_meta, void* stream) {
    if (!w_pick || !df2_d_meta || t < 1 || t > 8) return;
    q4_mega_accept_df2_kernel<<<1, 32, 0, cs(stream)>>>(
        w_pick, cand, t, pos0, epoch, mask_id, block_size, df2_d_meta);
    launched("q4_mega_accept_df2");
}

// ---- 12. Multi-Segment Single-Launch Concurrent Batch Windows (STRATA_POLY_MULTI_SEG_ATTN) ----

namespace {

__device__ __forceinline__ float q4_seg_q8_clamp_scale(float amax) {
    constexpr float kMaxScale = 515.5f;  // floor_fp16(65504.0f / 127.0f)
    if (!(amax > 0.0f)) return 0.0f;
    return fminf(amax / 127.0f, kMaxScale);
}

__device__ __forceinline__ int8_t q4_seg_q8_quant_rint(float v, float id) {
    if (isnan(v)) return 0;
    float q = rintf(v * id);
    q = fminf(fmaxf(q, -127.0f), 127.0f);
    return (int8_t) q;
}

__device__ __forceinline__ float q4_seg_q8_finite_f32(uint16_t h) {
    const uint16_t clean = (h & 0x7c00u) == 0x7c00u ? 0u : h;
    return __half2float(__ushort_as_half(clean));
}

__global__ void q4_idx_store_pool_seg_kernel(
        const float* __restrict__ idx_kraw, const float* __restrict__ w_k_norm,
        const QsaSegSlot* __restrict__ d_slots, QsaSegRowMap row_map,
        const long long* __restrict__ at,
        int idx_dim, int idx_block, int n_rot, float theta_scale, int sections, float eps) {
    __shared__ float s_vec[256];
    __shared__ float s_part[8];
    const int r = blockIdx.x;
    const int d = threadIdx.x;
    const uint8_t sid = row_map.slot[r];
    const QsaSegSlot sl = d_slots[sid];
    float* ring = sl.idx_raw_ring;
    float* pool = sl.idx_pool;
    const long long p = at[2 * r];
    const long long trn = at[2 * r + 1];

    int r0 = r;
    while (r0 > 0 && row_map.slot[r0 - 1] == sid) --r0;
    const long long p0 = at[2 * r0];
    const float* raw_cur = idx_kraw + (size_t) r0 * (size_t) idx_dim;

    if (p % idx_block == idx_block - 1) {
        const long long b = p / idx_block;
        const long long turn_first = trn - (idx_block - 1);
        pool_and_rope_block(raw_cur, ring, w_k_norm, pool + (size_t) b * (size_t) idx_dim,
                            idx_dim, idx_block, n_rot, theta_scale, sections,
                            p, p0, turn_first, nullptr, eps, s_vec, s_part);
    }
    ring[(size_t) (p & (kIdxRawRing - 1)) * (size_t) idx_dim + (size_t) d] =
        idx_kraw[(size_t) r * (size_t) idx_dim + (size_t) d];
}

__global__ void __launch_bounds__(256)
q4_kv_store_seg_f16_kernel(const float* __restrict__ k, const float* __restrict__ v,
                           const QsaSegSlot* __restrict__ d_slots, QsaSegRowMap row_map,
                           const long long* __restrict__ at, int kv_dim) {
    const int i = (int) blockIdx.x * (int) blockDim.x + (int) threadIdx.x;
    if (i >= kv_dim) return;
    const int r = (int) blockIdx.y;
    const bool is_v = blockIdx.z != 0u;
    const QsaSegSlot sl = d_slots[row_map.slot[r]];
    const long long pos = at[2 * r];
    const float val = (is_v ? v : k)[(size_t) r * (size_t) kv_dim + (size_t) i];
    const half hv = __float2half(val);
    uint16_t* dst = static_cast<uint16_t*>(is_v ? sl.v_primary : sl.k_primary);
    dst[(size_t) pos * (size_t) kv_dim + (size_t) i] = *reinterpret_cast<const uint16_t*>(&hv);
}

__global__ void __launch_bounds__(64)
q4_kv_store_seg_q8_kernel(const float* __restrict__ k, const float* __restrict__ v,
                          const QsaSegSlot* __restrict__ d_slots, QsaSegRowMap row_map,
                          const long long* __restrict__ at, int kv_dim, int nb, size_t rs, int z_off = 0) {
    const int blk = (int) blockIdx.x * (int) blockDim.x + (int) threadIdx.x;
    if (blk >= nb) return;
    const int r = (int) blockIdx.y;
    const bool is_v = ((int) blockIdx.z + z_off) != 0;
    const QsaSegSlot sl = d_slots[row_map.slot[r]];
    const long long pos = at[2 * r];
    const float* xr = (is_v ? v : k) + (size_t) r * (size_t) kv_dim + (size_t) blk * 32;
    float amax = 0.0f;
#pragma unroll
    for (int j = 0; j < 32; ++j) amax = fmaxf(amax, fabsf(xr[j]));
    const float d = q4_seg_q8_clamp_scale(amax);
    const float id = d > 0.0f ? 1.0f / d : 0.0f;
    const half hd = __float2half(d);
    uint16_t* scales = static_cast<uint16_t*>(is_v ? sl.v_aux : sl.k_aux);
    int8_t* codes = static_cast<int8_t*>(is_v ? sl.v_primary : sl.k_primary);
    scales[(size_t) pos * (rs >> 5) + (size_t) blk] = *reinterpret_cast<const uint16_t*>(&hd);
    int8_t* cr = codes + (size_t) pos * rs + (size_t) blk * 32;
#pragma unroll
    for (int j = 0; j < 32; ++j) cr[j] = q4_seg_q8_quant_rint(xr[j], id);
}

__global__ void __launch_bounds__(64)
q4_kv_store_seg_q4_kernel(const float* __restrict__ k, const float* __restrict__ v,
                          const QsaSegSlot* __restrict__ d_slots, QsaSegRowMap row_map,
                          const long long* __restrict__ at, int kv_dim, int nb, int z_off = 0) {
    const int blk = (int) blockIdx.x * (int) blockDim.x + (int) threadIdx.x;
    if (blk >= nb) return;
    const int r = (int) blockIdx.y;
    const bool is_v = ((int) blockIdx.z + z_off) != 0;
    const QsaSegSlot sl = d_slots[row_map.slot[r]];
    const long long pos = at[2 * r];
    const float* xr = (is_v ? v : k) + (size_t) r * (size_t) kv_dim + (size_t) blk * 32;
    float amax = 0.0f, mval = 0.0f;
#pragma unroll
    for (int j = 0; j < 32; ++j) {
        const float val = xr[j];
        const float a = fabsf(val);
        if (a > amax || (a == amax && val > mval)) {
            amax = a;
            mval = val;
        }
    }
    const float d = mval / -8.0f;
    const float id = d != 0.0f ? 1.0f / d : 0.0f;
    // Write block_q4_0::d via a 2-byte aligned uint16_t* store (sizeof(block_q4_0) == 18 is always even).
    // Avoids CUDA 12.4 ptxas miscompiling packed U8 stores of half bits into F2I.U8.F16.TRUNC.NTZ.
    const uint16_t d_bits = __half_as_ushort(__float2half(d));
    block_q4_0* out = static_cast<block_q4_0*>(is_v ? sl.v_primary : sl.k_primary);
    const size_t bidx = (size_t) pos * (size_t) nb + (size_t) blk;
    block_q4_0& b = out[bidx];
    *reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(out) + bidx * sizeof(block_q4_0)) = d_bits;
    int8_t* shadow = is_v ? sl.v_q8_shadow : sl.k_q8_shadow;
    uint16_t* scales = static_cast<uint16_t*>(is_v ? sl.v_aux : sl.k_aux);
    if (scales) scales[(size_t) pos * (size_t) nb + (size_t) blk] = d_bits;
    int8_t* cr = shadow ? (shadow + (size_t) pos * (size_t) kv_dim + (size_t) blk * 32) : nullptr;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        const int q0 = __float2int_rz(xr[j] * id + 8.5f);
        const int q1 = __float2int_rz(xr[j + 16] * id + 8.5f);
        const uint8_t c0 = (uint8_t) (q0 < 0 ? 0 : (q0 > 15 ? 15 : q0));
        const uint8_t c1 = (uint8_t) (q1 < 0 ? 0 : (q1 > 15 ? 15 : q1));
        b.qs[j] = (uint8_t) (c0 | (c1 << 4));
        if (cr) {
            cr[j]      = (int8_t) ((int) c0 - 8);
            cr[j + 16] = (int8_t) ((int) c1 - 8);
        }
    }
}

__global__ void q4_kv_store_seg_nvfp4_kernel(const float* __restrict__ k, const float* __restrict__ v,
                                             const QsaSegSlot* __restrict__ d_slots, QsaSegRowMap row_map,
                                             const long long* __restrict__ at, int n_kv, int head_dim) {
    const size_t r = (size_t) blockIdx.x;
    const int h = (int) blockIdx.y;
    const bool is_v = blockIdx.z != 0u;
    const int tid = (int) threadIdx.x;

    const float x = (tid < head_dim)
                        ? (is_v ? v : k)[(r * (size_t) n_kv + (size_t) h) * (size_t) head_dim + (size_t) tid]
                        : 0.0f;
    float amax = fabsf(x);
#pragma unroll
    for (int o = 8; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o, 16));
    const uint8_t sc = kv_nvfp4_f32_to_ue4m3(amax * (1.0f / 6.0f));
    const float sf = kv_nvfp4_ue4m3_to_f32(sc);
    const float inv = sf > 0.0f ? 1.0f / sf : 0.0f;
    const uint8_t q = kv_nvfp4_f32_to_e2m1(x * inv);
    const uint8_t q_hi = (uint8_t) __shfl_xor_sync(0xffffffffu, (uint32_t) q, 1, 16);

    if (tid < head_dim) {
        const QsaSegSlot sl = d_slots[row_map.slot[r]];
        const long long pos = at[2 * r];
        const size_t packed_bytes = (size_t) (head_dim >> 1);
        const size_t head_bytes = packed_bytes + (size_t) (head_dim >> 4);
        uint8_t* dst = static_cast<uint8_t*>(is_v ? sl.v_primary : sl.k_primary) +
                       ((size_t) pos * (size_t) n_kv + (size_t) h) * head_bytes;
        if ((tid & 1) == 0) dst[tid >> 1] = (uint8_t) (q | (q_hi << 4));
        if ((tid & 15) == 0) dst[packed_bytes + (tid >> 4)] = sc;
    }
}

__global__ void __launch_bounds__(256)
q4_qsa_score_seg_kernel(const float* __restrict__ idx_q, const QsaSegSlot* __restrict__ d_slots,
                        QsaSegRowMap row_map, const long long* __restrict__ at,
                        float* __restrict__ score, int score_stride, int max_blocks,
                        int top_blocks, int idx_heads, int idx_dim, int idx_block) {
    const int warp = (int) threadIdx.x >> 5;
    const int lane = (int) threadIdx.x & 31;
    const int b = (int) blockIdx.x * 8 + warp;
    const int t = (int) blockIdx.y;
    if (b >= max_blocks) return;

    const long long p = at[2 * t];
    const long long nv = (p + 1) / idx_block;
    if (nv <= top_blocks) return;
    if (b >= nv) {
        if (lane == 0) score[(size_t) t * (size_t) score_stride + (size_t) b] = -INFINITY;
        return;
    }

    const float* idx_pool = d_slots[row_map.slot[t]].idx_pool;
    const float* kb = idx_pool + (size_t) b * (size_t) idx_dim;
    const float* qt = idx_q + (size_t) t * (size_t) idx_heads * (size_t) idx_dim;
    const float inv_sqrt_d = rsqrtf(float(idx_dim));

    float total = 0.0f;
    if (idx_dim == 128) {
        const float4 k4 = *reinterpret_cast<const float4*>(kb + lane * 4);
        for (int h = 0; h < idx_heads; ++h) {
            const float4 q4 = *reinterpret_cast<const float4*>(qt + h * 128 + lane * 4);
            float d = k4.x * q4.x + k4.y * q4.y + k4.z * q4.z + k4.w * q4.w;
            d = warp_sum(d);
            total += (d > 0.0f ? d : 0.0f);
        }
    } else {
        for (int h = 0; h < idx_heads; ++h) {
            const float* qh = qt + (size_t) h * (size_t) idx_dim;
            float d = 0.0f;
            for (int i = lane; i < idx_dim; i += WARP) d = fmaf(kb[i], qh[i], d);
            d = warp_sum(d);
            total += (d > 0.0f ? d : 0.0f);
        }
    }
    if (lane == 0) score[(size_t) t * (size_t) score_stride + (size_t) b] = total * inv_sqrt_d;
}

__global__ void __launch_bounds__(256)
q4_qsa_topk_seg_kernel(const float* __restrict__ score, int score_stride,
                       int32_t* __restrict__ sel_ids, int sel_cap, int32_t* __restrict__ sel_count,
                       int top_blocks, int idx_block, const long long* __restrict__ at) {
    __shared__ int hist[256];
    __shared__ int s_digit, s_above;
    __shared__ int s_wg[8], s_we[8];

    const int qi = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;
    const int lane = tid & 31, warp = tid >> 5;
    const long long p = at[2 * qi];
    const int n_kv = (int) (p + 1);
    const int nv = n_kv / idx_block;
    const int n_tail = n_kv - nv * idx_block;
    int32_t* out = sel_ids + (size_t) qi * (size_t) sel_cap;

    if (nv <= top_blocks) {
        if (tid == 0) sel_count[qi] = n_kv;
        for (int j = tid; j < n_kv; j += 256) out[j] = j;
        return;
    }

    const float* sc = score + (size_t) qi * (size_t) score_stride;
    constexpr int kRegMaxRounds = 8;
    uint32_t rk[kRegMaxRounds];
    const bool reg_cached = (nv <= 256 * kRegMaxRounds);
    if (reg_cached) {
#pragma unroll
        for (int r = 0; r < kRegMaxRounds; ++r) {
            const int b = r * 256 + tid;
            if (b < nv) rk[r] = order_key(sc[b]);
        }
    }
    uint32_t prefix = 0u;
    int above = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
        hist[tid] = 0;
        __syncthreads();
        const uint32_t hi_mask = (shift == 24) ? 0u : (0xffffffffu << (shift + 8));
        for (int base = 0, r = 0; base < nv; base += 256, ++r) {
            const int b = base + tid;
            const bool valid = (b < nv);
            const uint32_t k = valid ? (reg_cached ? rk[r] : order_key(sc[b])) : 0u;
            const bool match = valid && ((k & hi_mask) == (prefix & hi_mask));
            const uint32_t bin = (k >> shift) & 255u;
            const unsigned mh = __ballot_sync(0xffffffffu, match);
            if (mh) {
                const int leader = __ffs(mh) - 1;
                const uint32_t b0 = __shfl_sync(0xffffffffu, bin, leader);
                const unsigned same = __ballot_sync(0xffffffffu, match && bin == b0);
                if (lane == leader) atomicAdd(&hist[b0], __popc(same));
                if (match && bin != b0) atomicAdd(&hist[bin], 1);
            }
        }
        __syncthreads();
        const int h = hist[255 - tid];
        int val = h;
#pragma unroll
        for (int o = 1; o < WARP; o <<= 1) {
            const int up = q4_shfl_up_i(val, o);
            if (lane >= o) val += up;
        }
        if (lane == 31) s_wg[warp] = val;
        __syncthreads();
        int w_pref = 0;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (w < warp) w_pref += s_wg[w];
        }
        const int incl_tot = above + w_pref + val;
        const int excl_tot = incl_tot - h;
        if (above >= top_blocks) {
            if (tid == 0) {
                s_digit = 255;
                s_above = above;
            }
        } else if ((excl_tot < top_blocks && incl_tot >= top_blocks) || (tid == 255 && incl_tot < top_blocks)) {
            s_digit = 255 - tid;
            s_above = excl_tot;
        }
        __syncthreads();
        prefix |= (uint32_t) s_digit << shift;
        above = s_above;
        __syncthreads();
    }

    const uint32_t thr = prefix;
    const int eq_budget = top_blocks - above;
    const unsigned lt = (1u << lane) - 1u;
    int eq_seen = 0, written = 0;
    for (int base = 0, r = 0; base < nv; base += 256, ++r) {
        const int b = base + tid;
        const uint32_t k = b < nv ? (reg_cached ? rk[r] : order_key(sc[b])) : 0u;
        const bool g = b < nv && k > thr;
        const bool e = b < nv && k == thr;
        const unsigned me = __ballot_sync(0xffffffffu, e);
        if (lane == 0) s_we[warp] = __popc(me);
        __syncthreads();
        int e_before = eq_seen, e_round = 0;
        for (int w = 0; w < 8; ++w) {
            e_before += w < warp ? s_we[w] : 0;
            e_round += s_we[w];
        }
        const bool sel = g || (e && e_before + __popc(me & lt) < eq_budget);
        const unsigned ms = __ballot_sync(0xffffffffu, sel);
        if (lane == 0) s_wg[warp] = __popc(ms);
        __syncthreads();
        int s_before = written, s_round = 0;
        for (int w = 0; w < 8; ++w) {
            s_before += w < warp ? s_wg[w] : 0;
            s_round += s_wg[w];
        }
        if (sel) {
            int wpos = (s_before + __popc(ms & lt)) * idx_block;
            for (int c = 0; c < idx_block; ++c) out[wpos++] = b * idx_block + c;
        }
        eq_seen += e_round;
        written += s_round;
        __syncthreads();
    }
    if (tid < n_tail) {
        out[top_blocks * idx_block + tid] = nv * idx_block + tid;
    }
    if (tid == 0) sel_count[qi] = top_blocks * idx_block + n_tail;
}

__global__ void __launch_bounds__(128)
q4_gdn_conv_l2_gates_segs_kernel(const float* __restrict__ qkv_gate, const float* __restrict__ beta_alpha,
                                 const float* __restrict__ conv_w, const Q4GdnSegs segs,
                                 float* __restrict__ qkv_out, float* __restrict__ alpha_out, float* __restrict__ beta_out,
                                 const float* __restrict__ dt, const float* __restrict__ a,
                                 int s_dim, int k_heads, int v_heads, float eps) {
    pdl_trigger();
    pdl_wait();
    const int conv_heads = 2 * k_heads + v_heads;
    const int b = (int) blockIdx.x;
    const int sg = (int) blockIdx.y;
    const int d = (int) threadIdx.x;
    const int r0 = segs.first[sg];
    const int m = segs.rows[sg];

    if (b == conv_heads) {
        const int total = m * v_heads;
        for (int at = d; at < total; at += (int) blockDim.x) {
            const int lt = at / v_heads;
            const int h = at - lt * v_heads;
            const int t = r0 + lt;
            const float* ba = beta_alpha + (size_t) t * (size_t) (2 * v_heads);
            const float raw_b = ba[h];
            const float raw_a = ba[v_heads + h];
            const float g = raw_a + dt[h];
            alpha_out[(size_t) t * (size_t) v_heads + (size_t) h] =
                expf((g > 20.0f ? g : logf(1.0f + expf(g))) * a[h]);
            beta_out[(size_t) t * (size_t) v_heads + (size_t) h] = q4_sigmoid(raw_b);
        }
        return;
    }

    __shared__ float part[4];
    const int conv_dim = conv_heads * s_dim;
    const int d_inner = v_heads * s_dim;
    const size_t qg_stride = (size_t) (conv_dim + d_inner);
    const int c = b * s_dim + d;
    const bool is_q = (b < k_heads);
    const bool is_qk = (b < 2 * k_heads);
    const float q_scale = 1.0f / sqrtf(float(s_dim));

    const float* wc = conv_w + (size_t) c * 4;
    const float w0 = wc[0], w1 = wc[1], w2 = wc[2], w3 = wc[3];
    float* st = segs.past[sg] + (size_t) c * 3;
    float* sp = segs.snap_past[sg];
    float s0 = st[0], s1 = st[1], s2 = st[2];

    for (int lt = 0; lt < m; ++lt) {
        const int t = r0 + lt;
        const float v = qkv_gate[(size_t) t * qg_stride + (size_t) c];
        const float sum = q4_conv4_dot(s0, w0, s1, w1, s2, w2, v, w3);
        s0 = s1;
        s1 = s2;
        s2 = v;
        if (lt == 0 && sp) {
            float* dst = sp + (size_t) c * 3;
            dst[0] = s0;
            dst[1] = s1;
            dst[2] = s2;
        }
        float y = sum * q4_sigmoid(sum);
        if (is_qk) {
            const float ss = block_sum_128(y * y, part);
            y = y / sqrtf(ss + eps);
            if (is_q) y *= q_scale;
        }
        qkv_out[(size_t) t * (size_t) conv_dim + (size_t) c] = y;
    }
    st[0] = s0;
    st[1] = s1;
    st[2] = s2;
}

template <int PER>
__global__ void __launch_bounds__(128)
q4_gdn_state_reg_segs_kernel(const float* __restrict__ qkv, const float* __restrict__ decay,
                             const float* __restrict__ share, const Q4GdnSegs segs, float* __restrict__ out,
                             int dim, int n_head, int k_heads) {
    pdl_trigger();
    pdl_wait();
    const int sg = (int) blockIdx.y;
    const int r0 = segs.first[sg];
    const int m = segs.rows[sg];
    const int per_head = dim / int(blockDim.x / WARP);
    const int h = (int) blockIdx.x / per_head, hk = h % k_heads;
    const int j = ((int) blockIdx.x % per_head) * int(blockDim.x / WARP) + int(threadIdx.x / WARP);
    const int lane = (int) threadIdx.x & (WARP - 1);
    if (j >= dim) return;
    const size_t keys = (size_t) dim * (size_t) k_heads;
    const size_t d_inner = (size_t) dim * (size_t) n_head;
    const size_t row_n = 2 * keys + d_inner;
    const size_t mine = ((size_t) h * (size_t) dim + (size_t) j) * (size_t) dim;
    float* col = segs.state[sg] + mine;
    float* snap_base = segs.snap_state[sg];
    float c[PER];
#pragma unroll
    for (int k = 0; k < PER; ++k) c[k] = col[lane + k * WARP];

    float qa[PER], ka[PER], va = 0.0f, da = 0.0f, sa = 0.0f;
    auto fetch = [&](int row, float* q, float* kk, float& v, float& dc, float& sh) {
        const float* x = qkv + (size_t) row * row_n;
#pragma unroll
        for (int k = 0; k < PER; ++k) {
            q[k] = x[(size_t) hk * (size_t) dim + lane + k * WARP];
            kk[k] = x[keys + (size_t) hk * (size_t) dim + lane + k * WARP];
        }
        v = x[2 * keys + (size_t) h * (size_t) dim + j];
        dc = decay[(size_t) row * (size_t) n_head + h];
        sh = share[(size_t) row * (size_t) n_head + h];
    };
    if (m > 0) fetch(r0, qa, ka, va, da, sa);
    for (int lt = 0; lt < m; ++lt) {
        float qb[PER], kb[PER], vb = 0.0f, db = 0.0f, sb = 0.0f;
        if (lt + 1 < m) fetch(r0 + lt + 1, qb, kb, vb, db, sb);
        float sk = 0.0f;
#pragma unroll
        for (int k = 0; k < PER; ++k) sk = fmaf(da * c[k], ka[k], sk);
        sk = warp_sum(sk);
        const float delta = (va - sk) * sa;
        float o = 0.0f;
        float* sn = (lt == 0 && snap_base) ? (snap_base + mine) : nullptr;
#pragma unroll
        for (int k = 0; k < PER; ++k) {
            const int i = lane + k * WARP;
            const float nv = fmaf(da, c[k], ka[k] * delta);
            c[k] = nv;
#if defined(__CUDA_ARCH__) && !defined(__HIPCC__)
            if (sn) __stcs(sn + i, nv);
#else
            if (sn) sn[i] = nv;
#endif
            o = fmaf(nv, qa[k], o);
        }
        o = warp_sum(o);
        if (lane == 0) out[(size_t) (r0 + lt) * d_inner + (size_t) h * (size_t) dim + j] = o;
#pragma unroll
        for (int k = 0; k < PER; ++k) qa[k] = qb[k], ka[k] = kb[k];
        va = vb;
        da = db;
        sa = sb;
    }
#pragma unroll
    for (int k = 0; k < PER; ++k) col[lane + k * WARP] = c[k];
}

template <int KV_MODE>
__device__ __forceinline__ float seg_load_kv_elem(const QsaSegSlot& sl, bool is_v, size_t cell, int kvh, int n_kv,
                                                  int dim, size_t q8_rs, int d) {
    if constexpr (KV_MODE == kQsaSegFp16) {
        const uint16_t* p = static_cast<const uint16_t*>(is_v ? sl.v_primary : sl.k_primary);
        return __half2float(__ushort_as_half(__ldg(p + (cell * (size_t) n_kv + (size_t) kvh) * (size_t) dim + d)));
    } else if constexpr (KV_MODE == kQsaSegQ8_0) {
        const size_t cs = q8_rs ? q8_rs : (size_t) n_kv * (size_t) dim;
        const size_t ss = cs >> 5;
        const int8_t* codes = static_cast<const int8_t*>(is_v ? sl.v_primary : sl.k_primary);
        const uint16_t* sc = static_cast<const uint16_t*>(is_v ? sl.v_aux : sl.k_aux);
        const float s = q4_seg_q8_finite_f32(__ldg(sc + cell * ss + (size_t) kvh * (size_t) (dim >> 5) + (d >> 5)));
        const int8_t c = __ldg(codes + cell * cs + (size_t) kvh * (size_t) dim + d);
        return float(c) * s;
    } else if constexpr (KV_MODE == kQsaSegNvfp4) {
        const uint8_t* p = static_cast<const uint8_t*>(is_v ? sl.v_primary : sl.k_primary);
        return load_v1_nvfp4(p, cell, kvh, n_kv, dim, d);
    } else if constexpr (KV_MODE == kQsaSegK8V4) {
        if (!is_v) {
            const size_t cs = (size_t) n_kv * (size_t) dim;
            const size_t ss = cs >> 5;
            const int8_t* codes = static_cast<const int8_t*>(sl.k_primary);
            const uint16_t* sc = static_cast<const uint16_t*>(sl.k_aux);
            const float s = q4_seg_q8_finite_f32(__ldg(sc + cell * ss + (size_t) kvh * (size_t) (dim >> 5) + (d >> 5)));
            const int8_t c = __ldg(codes + cell * cs + (size_t) kvh * (size_t) dim + d);
            return float(c) * s;
        }
        const int nb_head = dim >> 5;
        const int nb_row = n_kv * nb_head;
        const block_q4_0* p = static_cast<const block_q4_0*>(sl.v_primary);
        const block_q4_0& b = p[cell * (size_t) nb_row + (size_t) kvh * (size_t) nb_head + (size_t) (d >> 5)];
        const float s = q4_seg_q8_finite_f32(b.d);
        const int in_b = d & 31;
        const uint8_t byte = b.qs[in_b & 15];
        const int nib = (in_b < 16) ? (int) (byte & 0x0Fu) : (int) (byte >> 4);
        return float(nib - 8) * s;
    } else {
        const int nb_head = dim >> 5;
        const int nb_row = n_kv * nb_head;
        const block_q4_0* p = static_cast<const block_q4_0*>(is_v ? sl.v_primary : sl.k_primary);
        const block_q4_0& b = p[cell * (size_t) nb_row + (size_t) kvh * (size_t) nb_head + (size_t) (d >> 5)];
        const float s = q4_seg_q8_finite_f32(b.d);
        const int in_b = d & 31;
        const uint8_t byte = b.qs[in_b & 15];
        const int nib = (in_b < 16) ? (int) (byte & 0x0Fu) : (int) (byte >> 4);
        return float(nib - 8) * s;
    }
}

template <int KV_MODE, bool SPARSE>
__global__ void __launch_bounds__(128)
q4_seg_attend_generic_kernel(const float* __restrict__ q, const QsaSegSlot* __restrict__ d_slots,
                             QsaSegRowMap row_map, const long long* __restrict__ at,
                             const int32_t* __restrict__ sel_ids, int sel_cap,
                             const int32_t* __restrict__ sel_count,
                             float* __restrict__ out, const float* __restrict__ qg, QB* __restrict__ q8_out,
                             int dim, int n_head, int n_kv, size_t q8_rs, float scale) {
    __shared__ float s_part[4];
    __shared__ float s_q[512];
    __shared__ float s_acc[512];
    const int h = (int) blockIdx.x;
    const int qi = (int) blockIdx.y;
    const int tid = (int) threadIdx.x;
    const int G = n_head / n_kv;
    const int kvh = h / G;

    const QsaSegSlot sl = d_slots[row_map.slot[qi]];
    const int n_ids = SPARSE ? sel_count[qi] : (int) (at[2 * qi] + 1);
    const int32_t* ids = SPARSE ? (sel_ids + (size_t) qi * (size_t) sel_cap) : nullptr;
    const float* qh = q + ((size_t) qi * (size_t) n_head + (size_t) h) * (size_t) dim;

    for (int d = tid; d < dim; d += 128) {
        s_q[d] = qh[d];
        s_acc[d] = 0.0f;
    }
    __syncthreads();

    float m = -INFINITY;
    float l = 0.0f;
    for (int e = 0; e < n_ids; ++e) {
        const int cell = SPARSE ? ids[e] : e;
        if (cell < 0) continue;
        float dot = 0.0f;
        for (int d = tid; d < dim; d += 128) {
            const float kv = seg_load_kv_elem<KV_MODE>(sl, false, (size_t) cell, kvh, n_kv, dim, q8_rs, d);
            dot = fmaf(s_q[d], kv, dot);
        }
        const float sc = block_sum_128(dot, s_part) * scale;
        const float nm = fmaxf(m, sc);
        const float alpha = (m == -INFINITY) ? 0.0f : expf(m - nm);
        const float p = expf(sc - nm);
        l = l * alpha + p;
        m = nm;
        for (int d = tid; d < dim; d += 128) {
            const float vv = seg_load_kv_elem<KV_MODE>(sl, true, (size_t) cell, kvh, n_kv, dim, q8_rs, d);
            s_acc[d] = fmaf(p, vv, s_acc[d] * alpha);
        }
    }
    __syncthreads();

    const float inv_l = l > 0.0f ? 1.0f / l : 0.0f;
    const size_t base_out = ((size_t) qi * (size_t) n_head + (size_t) h) * (size_t) dim;
    const size_t base_qg = ((size_t) qi * (size_t) n_head + (size_t) h) * (size_t) (2 * dim) + (size_t) dim;
    for (int d = tid; d < dim; d += 128) {
        float val = s_acc[d] * inv_l;
        if (qg) val *= q4_sigmoid(qg[base_qg + (size_t) d]);
        if (out) out[base_out + (size_t) d] = val;
        if (q8_out) {
            QB* q_row = q8_out + (size_t) qi * ((size_t) n_head * (size_t) dim >> 5);
            q8_put(q_row, h * dim + d, val);
        }
    }
}

}  // namespace

void q4_idx_store_pool_seg(const float* idx_kraw, const float* w_k_norm, const QsaSegSlot* d_slots,
                           QsaSegRowMap row_map, const long long* at, int idx_dim, int idx_block, int n_rot,
                           float theta_scale, int sections, int rows, float eps, void* stream) {
    if (rows <= 0) return;
    if (rows > kQsaSegMaxRows || idx_dim <= 0 || idx_dim > 256 || !d_slots || !at)
        throw std::invalid_argument("q4_idx_store_pool_seg: invalid geometry or null pointers");
    q4_idx_store_pool_seg_kernel<<<rows, idx_dim, 0, cs(stream)>>>(
        idx_kraw, w_k_norm, d_slots, row_map, at, idx_dim, idx_block, n_rot, theta_scale, sections, eps);
    launched("q4_idx_store_pool_seg");
}

void q4_kv_store_seg(const float* k, const float* v, const QsaSegSlot* d_slots, QsaSegRowMap row_map,
                     const long long* at, int kv_mode, int n_kv, int head_dim, size_t q8_rs, int rows,
                     void* stream) {
    if (rows <= 0) return;
    if (rows > kQsaSegMaxRows || n_kv <= 0 || head_dim <= 0 || !d_slots || !at)
        throw std::invalid_argument("q4_kv_store_seg: invalid geometry or null pointers");
    const int kv_dim = n_kv * head_dim;
    if (kv_mode == kQsaSegFp16) {
        q4_kv_store_seg_f16_kernel<<<dim3(grid_div(kv_dim, 256), rows, 2), 256, 0, cs(stream)>>>(
            k, v, d_slots, row_map, at, kv_dim);
    } else if (kv_mode == kQsaSegQ8_0) {
        if ((kv_dim & 31) != 0) throw std::invalid_argument("q4_kv_store_seg(q8_0): kv_dim must be multiple of 32");
        const int nb = kv_dim >> 5;
        const size_t rs = q8_rs ? q8_rs : (size_t) kv_dim;
        q4_kv_store_seg_q8_kernel<<<dim3(grid_div(nb, 64), rows, 2), 64, 0, cs(stream)>>>(
            k, v, d_slots, row_map, at, kv_dim, nb, rs);
    } else if (kv_mode == kQsaSegQ4_0) {
        if ((kv_dim & 31) != 0) throw std::invalid_argument("q4_kv_store_seg(q4_0): kv_dim must be multiple of 32");
        const int nb = kv_dim >> 5;
        q4_kv_store_seg_q4_kernel<<<dim3(grid_div(nb, 64), rows, 2), 64, 0, cs(stream)>>>(
            k, v, d_slots, row_map, at, kv_dim, nb);
    } else if (kv_mode == kQsaSegK8V4) {
        if ((kv_dim & 31) != 0) throw std::invalid_argument("q4_kv_store_seg(k8v4): kv_dim must be multiple of 32");
        const int nb = kv_dim >> 5;
        const size_t rs = (size_t) kv_dim;
        q4_kv_store_seg_q8_kernel<<<dim3(grid_div(nb, 64), rows, 1), 64, 0, cs(stream)>>>(
            k, v, d_slots, row_map, at, kv_dim, nb, rs, 0);
        q4_kv_store_seg_q4_kernel<<<dim3(grid_div(nb, 64), rows, 1), 64, 0, cs(stream)>>>(
            k, v, d_slots, row_map, at, kv_dim, nb, 1);
    } else if (kv_mode == kQsaSegNvfp4) {
        if ((head_dim & 15) != 0 || head_dim > 1024)
            throw std::invalid_argument("q4_kv_store_seg(nvfp4): head_dim must be multiple of 16 up to 1024");
        const int bdim = ((head_dim + 31) / 32) * 32;
        q4_kv_store_seg_nvfp4_kernel<<<dim3(rows, n_kv, 2), bdim, 0, cs(stream)>>>(
            k, v, d_slots, row_map, at, n_kv, head_dim);
    } else {
        throw std::invalid_argument("q4_kv_store_seg: unknown kv_mode");
    }
    launched("q4_kv_store_seg");
}

void q4_qsa_score_seg(const float* idx_q, const QsaSegSlot* d_slots, QsaSegRowMap row_map,
                      const long long* at, float* score, int score_stride, int max_blocks,
                      int top_blocks, int idx_heads, int idx_dim, int idx_block, int rows, void* stream) {
    if (rows <= 0 || max_blocks <= 0) return;
    if (rows > kQsaSegMaxRows || !d_slots || !at)
        throw std::invalid_argument("q4_qsa_score_seg: invalid geometry or null pointers");
    const dim3 blocks(grid_div(max_blocks, 8), rows);
    q4_qsa_score_seg_kernel<<<blocks, 256, 0, cs(stream)>>>(
        idx_q, d_slots, row_map, at, score, score_stride, max_blocks, top_blocks, idx_heads, idx_dim, idx_block);
    launched("q4_qsa_score_seg");
}

void q4_qsa_topk_seg(const float* score, int score_stride, int32_t* sel_ids, int sel_cap, int32_t* sel_count,
                     int top_blocks, int idx_block, const long long* at, int rows, void* stream) {
    if (rows <= 0) return;
    if (rows > kQsaSegMaxRows || !at)
        throw std::invalid_argument("q4_qsa_topk_seg: invalid rows or null at");
    q4_qsa_topk_seg_kernel<<<rows, 256, 0, cs(stream)>>>(
        score, score_stride, sel_ids, sel_cap, sel_count, top_blocks, idx_block, at);
    launched("q4_qsa_topk_seg");
}

void q4_gdn_decode_fused_seqs(const float* qkv_gate, const float* beta_alpha, const float* conv_w,
                              const Q4GdnSegs& segs, float* qkv_tmp, float* alpha_tmp, float* beta_tmp,
                              const float* dt, const float* a, const float* o_norm,
                              float* out, void* out_xq, int s_dim, int v_heads, int k_heads, int total_rows,
                              float eps, void* stream) {
    if (total_rows <= 0 || segs.n_segs <= 0) return;
    if (s_dim != 128 || segs.n_segs > Q4GdnSegs::kMax)
        throw std::invalid_argument("q4_gdn_decode_fused_seqs: requires s_dim == 128 and n_segs <= 32");
    const int conv_heads = 2 * k_heads + v_heads;
    const int conv_dim = conv_heads * s_dim;

    launch_pdl(q4_gdn_conv_l2_gates_segs_kernel, dim3(conv_heads + 1, segs.n_segs), dim3(s_dim), 0, cs(stream),
               qkv_gate, beta_alpha, conv_w, segs, qkv_tmp, alpha_tmp, beta_tmp, dt, a,
               s_dim, k_heads, v_heads, eps);
    launched("q4_gdn_conv_l2_gates_segs");

    const int columns = std::min(s_dim, 128 / WARP);
    const int blocks = v_heads * ((s_dim + columns - 1) / columns);
    const int threads = columns * WARP;
#if defined(STRATA_USE_HIP) || defined(__HIPCC__)
    if (q4_hip_is_wave32()) {
        bool hip_fused_ok = true;
        for (int k = 0; k < segs.n_segs; ++k) {
            if (segs.rows[k] > 8 || segs.snap_state[k] != nullptr) {
                hip_fused_ok = false;
                break;
            }
        }
        if (hip_fused_ok) {
            const SeqStates no_a{};
            if (out_xq)
                q4_gdn_state_out_quant_hip_kernel<true, false, 2><<<
                    dim3((unsigned) v_heads, (unsigned) segs.n_segs), 256, 0, cs(stream)>>>(
                    qkv_tmp, alpha_tmp, beta_tmp, qkv_gate, o_norm, nullptr, no_a, segs, out, (QB*) out_xq,
                    v_heads, k_heads, 0, eps);
            else
                q4_gdn_state_out_quant_hip_kernel<false, false, 2><<<
                    dim3((unsigned) v_heads, (unsigned) segs.n_segs), 256, 0, cs(stream)>>>(
                    qkv_tmp, alpha_tmp, beta_tmp, qkv_gate, o_norm, nullptr, no_a, segs, out, (QB*) nullptr,
                    v_heads, k_heads, 0, eps);
            launched("q4_gdn_state_out_quant_hip_segs");
            return;
        }
    }
#endif
    launch_pdl(q4_gdn_state_reg_segs_kernel<4>, dim3(blocks, segs.n_segs), dim3(threads), 0, cs(stream),
               qkv_tmp, alpha_tmp, beta_tmp, segs, out, s_dim, v_heads, k_heads);
    launched("q4_gdn_state_reg_segs");

    if (out_xq)
        launch_pdl(q4_gdn_out_sigmoid_quant_kernel<true>, dim3(total_rows * v_heads), dim3(s_dim), 0, cs(stream),
                   out, qkv_gate, o_norm, (QB*) out_xq, s_dim, v_heads, conv_dim, eps);
    else
        launch_pdl(q4_gdn_out_sigmoid_quant_kernel<false>, dim3(total_rows * v_heads), dim3(s_dim), 0, cs(stream),
                   out, qkv_gate, o_norm, (QB*) nullptr, s_dim, v_heads, conv_dim, eps);
    launched("q4_gdn_out_sigmoid_quant_seqs");
}

namespace {

__global__ void __launch_bounds__(128)
q4_gdn_conv_l2_gates_segs_ro_kernel(const float* __restrict__ qkv_gate, const float* __restrict__ beta_alpha,
                                    const float* __restrict__ conv_w, const Q4GdnSegs segs,
                                    float* __restrict__ ro_raw_qkv, float* __restrict__ qkv_out,
                                    float* __restrict__ alpha_out, float* __restrict__ beta_out,
                                    const float* __restrict__ dt, const float* __restrict__ a,
                                    int s_dim, int k_heads, int v_heads, float eps) {
    pdl_trigger();
    pdl_wait();
    const int conv_heads = 2 * k_heads + v_heads;
    const int b = (int) blockIdx.x;
    const int sg = (int) blockIdx.y;
    const int d = (int) threadIdx.x;
    const int r0 = segs.first[sg];
    const int m = segs.rows[sg];

    if (b == conv_heads) {
        const int total = m * v_heads;
        for (int at = d; at < total; at += (int) blockDim.x) {
            const int lt = at / v_heads;
            const int h = at - lt * v_heads;
            const int t = r0 + lt;
            const float* ba = beta_alpha + (size_t) t * (size_t) (2 * v_heads);
            const float raw_b = ba[h];
            const float raw_a = ba[v_heads + h];
            const float g = raw_a + dt[h];
            alpha_out[(size_t) t * (size_t) v_heads + (size_t) h] =
                expf((g > 20.0f ? g : logf(1.0f + expf(g))) * a[h]);
            beta_out[(size_t) t * (size_t) v_heads + (size_t) h] = q4_sigmoid(raw_b);
        }
        return;
    }

    __shared__ float part[4];
    const int conv_dim = conv_heads * s_dim;
    const int d_inner = v_heads * s_dim;
    const size_t qg_stride = (size_t) (conv_dim + d_inner);
    const int c = b * s_dim + d;
    const bool is_q = (b < k_heads);
    const bool is_qk = (b < 2 * k_heads);
    const float q_scale = 1.0f / sqrtf(float(s_dim));

    const float* wc = conv_w + (size_t) c * 4;
    const float w0 = wc[0], w1 = wc[1], w2 = wc[2], w3 = wc[3];
    const float* st = segs.past[sg] + (size_t) c * 3;
    float s0 = st[0], s1 = st[1], s2 = st[2];

    for (int lt = 0; lt < m; ++lt) {
        const int t = r0 + lt;
        const float v = qkv_gate[(size_t) t * qg_stride + (size_t) c];
        ro_raw_qkv[(size_t) t * (size_t) conv_dim + (size_t) c] = v;
        const float sum = q4_conv4_dot(s0, w0, s1, w1, s2, w2, v, w3);
        s0 = s1;
        s1 = s2;
        s2 = v;
        float y = sum * q4_sigmoid(sum);
        if (is_qk) {
            const float ss = block_sum_128(y * y, part);
            y = y / sqrtf(ss + eps);
            if (is_q) y *= q_scale;
        }
        qkv_out[(size_t) t * (size_t) conv_dim + (size_t) c] = y;
    }
}

template <int PER>
__global__ void __launch_bounds__(128)
q4_gdn_state_reg_segs_ro_kernel(const float* __restrict__ qkv, const float* __restrict__ decay,
                                const float* __restrict__ share, const Q4GdnSegs segs, float* __restrict__ out,
                                int dim, int n_head, int k_heads) {
    pdl_trigger();
    pdl_wait();
    const int sg = (int) blockIdx.y;
    const int r0 = segs.first[sg];
    const int m = segs.rows[sg];
    const int per_head = dim / int(blockDim.x / WARP);
    const int h = (int) blockIdx.x / per_head, hk = h % k_heads;
    const int j = ((int) blockIdx.x % per_head) * int(blockDim.x / WARP) + int(threadIdx.x / WARP);
    const int lane = (int) threadIdx.x & (WARP - 1);
    if (j >= dim) return;
    const size_t keys = (size_t) dim * (size_t) k_heads;
    const size_t d_inner = (size_t) dim * (size_t) n_head;
    const size_t row_n = 2 * keys + d_inner;
    const size_t mine = ((size_t) h * (size_t) dim + (size_t) j) * (size_t) dim;
    const float* col = segs.state[sg] + mine;
    float c[PER];
#pragma unroll
    for (int k = 0; k < PER; ++k) c[k] = col[lane + k * WARP];

    float qa[PER], ka[PER], va = 0.0f, da = 0.0f, sa = 0.0f;
    auto fetch = [&](int row, float* q, float* kk, float& v, float& dc, float& sh) {
        const float* x = qkv + (size_t) row * row_n;
#pragma unroll
        for (int k = 0; k < PER; ++k) {
            q[k] = x[(size_t) hk * (size_t) dim + lane + k * WARP];
            kk[k] = x[keys + (size_t) hk * (size_t) dim + lane + k * WARP];
        }
        v = x[2 * keys + (size_t) h * (size_t) dim + j];
        dc = decay[(size_t) row * (size_t) n_head + h];
        sh = share[(size_t) row * (size_t) n_head + h];
    };
    if (m > 0) fetch(r0, qa, ka, va, da, sa);
    for (int lt = 0; lt < m; ++lt) {
        float qb[PER], kb[PER], vb = 0.0f, db = 0.0f, sb = 0.0f;
        if (lt + 1 < m) fetch(r0 + lt + 1, qb, kb, vb, db, sb);
        float sk = 0.0f;
#pragma unroll
        for (int k = 0; k < PER; ++k) sk = fmaf(da * c[k], ka[k], sk);
        sk = warp_sum(sk);
        const float delta = (va - sk) * sa;
        float o = 0.0f;
#pragma unroll
        for (int k = 0; k < PER; ++k) {
            const float nv = fmaf(da, c[k], ka[k] * delta);
            c[k] = nv;
            o = fmaf(nv, qa[k], o);
        }
        o = warp_sum(o);
        if (lane == 0) out[(size_t) (r0 + lt) * d_inner + (size_t) h * (size_t) dim + j] = o;
#pragma unroll
        for (int k = 0; k < PER; ++k) qa[k] = qb[k], ka[k] = kb[k];
        va = vb;
        da = db;
        sa = sb;
    }
}

template <int PER>
__global__ void __launch_bounds__(128)
q4_gdn_commit_segs_all_layers_kernel(const Q4BatchGdnRoLayer* __restrict__ layers, const Q4BatchCommitSegs segs,
                                     int dim, int n_head, int k_heads, int state_blocks) {
    const int sg = (int) blockIdx.z;
    const int n_keep = segs.keep[sg];
    if (n_keep <= 0) return;
    const int r0 = segs.first[sg];
    const Q4BatchGdnRoLayer info = layers[blockIdx.y];
    float* const sbase = segs.state_base[sg];
    const int bx = (int) blockIdx.x;
    if (bx >= state_blocks) {
        const int conv_heads = 2 * k_heads + n_head;
        const int conv_dim = conv_heads * dim;
        const int cb = bx - state_blocks;
        if (cb >= conv_heads || (int) threadIdx.x >= dim) return;
        const int c = cb * dim + (int) threadIdx.x;
        float* st = sbase + info.past_off + (size_t) c * 3;
        float s0 = st[0], s1 = st[1], s2 = st[2];
        for (int step = 0; step < n_keep; ++step) {
            const float v = info.raw_qkv[(size_t) (r0 + step) * (size_t) conv_dim + (size_t) c];
            s0 = s1;
            s1 = s2;
            s2 = v;
        }
        st[0] = s0;
        st[1] = s1;
        st[2] = s2;
        return;
    }
    const int per_head = dim / int(blockDim.x / WARP);
    const int h = bx / per_head, hk = h % k_heads;
    const int j = (bx % per_head) * int(blockDim.x / WARP) + int(threadIdx.x / WARP);
    const int lane = (int) threadIdx.x & (WARP - 1);
    if (j >= dim) return;
    const size_t keys = (size_t) dim * (size_t) k_heads;
    const size_t d_inner = (size_t) dim * (size_t) n_head;
    const size_t row_n = 2 * keys + d_inner;
    const size_t mine = ((size_t) h * (size_t) dim + (size_t) j) * (size_t) dim;
    float* col = sbase + info.state_off + mine;
#if defined(__HIPCC__)
    if constexpr (PER == 4 && WARP == 32) {
        using q4_v4f = float __attribute__((ext_vector_type(4)));
        q4_v4f* col4 = reinterpret_cast<q4_v4f*>(col);
        // Streaming non-temporal load/store: 503 MB multi-slot GDN commit bypasses 32 MB MALL
        // so concurrent DFlash2 draft_slots weights/KV stay hot in L2/MALL!
        q4_v4f v = __builtin_nontemporal_load(col4 + lane);
        float4 cv = make_float4(v[0], v[1], v[2], v[3]);
        for (int step = 0; step < n_keep; ++step) {
            const int row = r0 + step;
            const float* x = info.qkv + (size_t) row * row_n;
            const float4 kv = reinterpret_cast<const float4*>(x + keys + (size_t) hk * (size_t) dim)[lane];
            const float va = x[2 * keys + (size_t) h * (size_t) dim + j];
            const float da = info.alpha[(size_t) row * (size_t) n_head + h];
            const float sa = info.beta[(size_t) row * (size_t) n_head + h];
            float sk = fmaf(da * cv.x, kv.x, fmaf(da * cv.y, kv.y, fmaf(da * cv.z, kv.z, (da * cv.w) * kv.w)));
            sk = warp_sum(sk);
            const float delta = (va - sk) * sa;
            cv = make_float4(fmaf(da, cv.x, kv.x * delta), fmaf(da, cv.y, kv.y * delta),
                             fmaf(da, cv.z, kv.z * delta), fmaf(da, cv.w, kv.w * delta));
        }
        q4_v4f outv = {cv.x, cv.y, cv.z, cv.w};
        __builtin_nontemporal_store(outv, col4 + lane);
        return;
    }
#endif
    float c[PER];
#pragma unroll
    for (int k = 0; k < PER; ++k) c[k] = col[lane + k * WARP];

    for (int step = 0; step < n_keep; ++step) {
        const int row = r0 + step;
        const float* x = info.qkv + (size_t) row * row_n;
        float ka[PER];
#pragma unroll
        for (int k = 0; k < PER; ++k) ka[k] = x[keys + (size_t) hk * (size_t) dim + lane + k * WARP];
        const float va = x[2 * keys + (size_t) h * (size_t) dim + j];
        const float da = info.alpha[(size_t) row * (size_t) n_head + h];
        const float sa = info.beta[(size_t) row * (size_t) n_head + h];
        float sk = 0.0f;
#pragma unroll
        for (int k = 0; k < PER; ++k) sk = fmaf(da * c[k], ka[k], sk);
        sk = warp_sum(sk);
        const float delta = (va - sk) * sa;
#pragma unroll
        for (int k = 0; k < PER; ++k) c[k] = fmaf(da, c[k], ka[k] * delta);
    }
#pragma unroll
    for (int k = 0; k < PER; ++k) col[lane + k * WARP] = c[k];
}

__global__ void __launch_bounds__(256)
q4_ple_conv_res_segs_ro_kernel(const float* __restrict__ conv_in, const float* __restrict__ gated,
                               const float* __restrict__ w_conv, const SeqStates seqs,
                               float* __restrict__ ro_in, float* __restrict__ hidden,
                               int channels, int conv_k, int dil) {
    const int c = (int) blockIdx.x * (int) blockDim.x + (int) threadIdx.x;
    const int sg = (int) blockIdx.y;
    if (c >= channels || sg >= seqs.n) return;
    const int hlen = (conv_k - 1) * dil;
    float h[16];
    const float* hc_ptr = seqs.state[sg] + (size_t) c * hlen;
    for (int r = 0; r < hlen; ++r) h[r] = hc_ptr[r];

    const float* wc = w_conv + (size_t) c * conv_k;
    const int r0 = seqs.first[sg];
    const int m = seqs.rows[sg];
    for (int lt = 0; lt < m; ++lt) {
        const size_t idx = (size_t) (r0 + lt) * (size_t) channels + (size_t) c;
        const float x_cur = conv_in[idx];
        ro_in[idx] = x_cur;
        float sum = 0.0f;
        for (int k = 0; k < conv_k - 1; ++k) sum = fmaf(h[k * dil], wc[k], sum);
        sum = fmaf(x_cur, wc[conv_k - 1], sum);
        const float act = sum * q4_sigmoid(sum);
        hidden[idx] += gated[idx] + act;
        for (int r = 0; r < hlen - 1; ++r) h[r] = h[r + 1];
        h[hlen - 1] = x_cur;
    }
}

__global__ void __launch_bounds__(256)
q4_ple_hist_commit_segs_kernel(const float* __restrict__ ro_in, size_t ple_hist_off, const Q4BatchCommitSegs segs,
                               int channels, int hlen) {
    const int c = (int) blockIdx.x * (int) blockDim.x + (int) threadIdx.x;
    const int sg = (int) blockIdx.y;
    if (c >= channels || sg >= segs.n_segs) return;
    const int n_keep = segs.keep[sg];
    if (n_keep <= 0) return;
    const int r0 = segs.first[sg];
    float h[16];
    float* hc_ptr = segs.state_base[sg] + ple_hist_off + (size_t) c * hlen;
    for (int r = 0; r < hlen; ++r) h[r] = hc_ptr[r];
    for (int step = 0; step < n_keep; ++step) {
        for (int r = 0; r < hlen - 1; ++r) h[r] = h[r + 1];
        h[hlen - 1] = ro_in[(size_t) (r0 + step) * (size_t) channels + (size_t) c];
    }
    for (int r = 0; r < hlen; ++r) hc_ptr[r] = h[r];
}

__global__ void __launch_bounds__(256)
q4_gather_batch_df2_taps_kernel(const float* __restrict__ step_taps, float* __restrict__ dst_taps,
                                Q4TapGatherMap map, int tap_floats) {
    const int dst_r = (int) blockIdx.x;
    if (dst_r >= map.n_rows) return;
    const int src_r = map.src_row[dst_r];
    const float* src = step_taps + (size_t) src_r * (size_t) tap_floats;
    float* dst = dst_taps + (size_t) dst_r * (size_t) tap_floats;
    for (int i = (int) threadIdx.x; i < tap_floats; i += (int) blockDim.x) dst[i] = src[i];
}

}  // namespace

void q4_gdn_decode_fused_seqs_ro(const float* qkv_gate, const float* beta_alpha, const float* conv_w,
                                 const Q4GdnSegs& segs, float* ro_raw_qkv, float* ro_qkv, float* ro_alpha,
                                 float* ro_beta, const float* dt, const float* a, const float* o_norm,
                                 float* out, void* out_xq, int s_dim, int v_heads, int k_heads, int total_rows,
                                 float eps, void* stream) {
    if (total_rows <= 0 || segs.n_segs <= 0) return;
    if (s_dim != 128 || segs.n_segs > Q4GdnSegs::kMax)
        throw std::invalid_argument("q4_gdn_decode_fused_seqs_ro: requires s_dim == 128 and n_segs <= 32");
    const int conv_heads = 2 * k_heads + v_heads;
    const int conv_dim = conv_heads * s_dim;

    launch_pdl(q4_gdn_conv_l2_gates_segs_ro_kernel, dim3(conv_heads + 1, segs.n_segs), dim3(s_dim), 0, cs(stream),
               qkv_gate, beta_alpha, conv_w, segs, ro_raw_qkv, ro_qkv, ro_alpha, ro_beta, dt, a,
               s_dim, k_heads, v_heads, eps);
    launched("q4_gdn_conv_l2_gates_segs_ro");

#if defined(STRATA_USE_HIP) || defined(__HIPCC__)
    if (q4_hip_is_wave32()) {
        bool hip_fused_ok = true;
        for (int k = 0; k < segs.n_segs; ++k) {
            if (segs.rows[k] > 8) {
                hip_fused_ok = false;
                break;
            }
        }
        if (hip_fused_ok) {
            const SeqStates no_a{};
            if (out_xq)
                q4_gdn_state_out_quant_hip_kernel<true, true, 2><<<
                    dim3((unsigned) v_heads, (unsigned) segs.n_segs), 256, 0, cs(stream)>>>(
                    ro_qkv, ro_alpha, ro_beta, qkv_gate, o_norm, nullptr, no_a, segs, out, (QB*) out_xq,
                    v_heads, k_heads, 0, eps);
            else
                q4_gdn_state_out_quant_hip_kernel<false, true, 2><<<
                    dim3((unsigned) v_heads, (unsigned) segs.n_segs), 256, 0, cs(stream)>>>(
                    ro_qkv, ro_alpha, ro_beta, qkv_gate, o_norm, nullptr, no_a, segs, out, (QB*) nullptr,
                    v_heads, k_heads, 0, eps);
            launched("q4_gdn_state_out_quant_hip_segs_ro");
            return;
        }
    }
#endif

    const int columns = std::min(s_dim, 128 / WARP);
    const int blocks = v_heads * ((s_dim + columns - 1) / columns);
    const int threads = columns * WARP;
    launch_pdl(q4_gdn_state_reg_segs_ro_kernel<4>, dim3(blocks, segs.n_segs), dim3(threads), 0, cs(stream),
               ro_qkv, ro_alpha, ro_beta, segs, out, s_dim, v_heads, k_heads);
    launched("q4_gdn_state_reg_segs_ro");

    if (out_xq)
        launch_pdl(q4_gdn_out_sigmoid_quant_kernel<true>, dim3(total_rows * v_heads), dim3(s_dim), 0, cs(stream),
                   out, qkv_gate, o_norm, (QB*) out_xq, s_dim, v_heads, conv_dim, eps);
    else
        launch_pdl(q4_gdn_out_sigmoid_quant_kernel<false>, dim3(total_rows * v_heads), dim3(s_dim), 0, cs(stream),
                   out, qkv_gate, o_norm, (QB*) nullptr, s_dim, v_heads, conv_dim, eps);
    launched("q4_gdn_out_sigmoid_quant_seqs_ro");
}

void q4_gdn_commit_segs_all_layers(const Q4BatchGdnRoLayer* d_layers, int n_layers, const Q4BatchCommitSegs& segs,
                                   int s_dim, int v_heads, int k_heads, void* stream) {
    if (n_layers <= 0 || segs.n_segs <= 0) return;
    if (s_dim != 128 || segs.n_segs > Q4BatchCommitSegs::kMax)
        throw std::invalid_argument("q4_gdn_commit_segs_all_layers: requires s_dim == 128 and n_segs <= 32");
    const int columns = std::min(s_dim, 128 / WARP);
    const int state_blocks = v_heads * ((s_dim + columns - 1) / columns);
    const int conv_heads = 2 * k_heads + v_heads;
    const int threads = columns * WARP;
    q4_gdn_commit_segs_all_layers_kernel<4><<<dim3((unsigned) (state_blocks + conv_heads), (unsigned) n_layers,
                                                   (unsigned) segs.n_segs),
                                              dim3((unsigned) threads), 0, cs(stream)>>>(
        d_layers, segs, s_dim, v_heads, k_heads, state_blocks);
    launched("q4_gdn_commit_segs_all_layers");
}

void q4_ple_conv_res_segs_ro(const float* conv_in, const float* gated, const float* w_conv, const SeqStates& seqs,
                             float* ro_in, float* hidden, int channels, int conv_k, int dil, void* stream) {
    if (seqs.n <= 0 || channels <= 0) return;
    const int hlen = (conv_k - 1) * dil;
    if (hlen <= 0 || hlen > 16)
        throw std::invalid_argument("q4_ple_conv_res_segs_ro: hist_len must be 1..16");
    q4_ple_conv_res_segs_ro_kernel<<<dim3(grid_div(channels, 256), (unsigned) seqs.n), 256, 0, cs(stream)>>>(
        conv_in, gated, w_conv, seqs, ro_in, hidden, channels, conv_k, dil);
    launched("q4_ple_conv_res_segs_ro");
}

void q4_ple_hist_commit_segs(const float* ro_in, size_t ple_hist_off, const Q4BatchCommitSegs& segs,
                             int channels, int conv_k, int dil, void* stream) {
    if (segs.n_segs <= 0 || channels <= 0) return;
    const int hlen = (conv_k - 1) * dil;
    if (hlen <= 0 || hlen > 16)
        throw std::invalid_argument("q4_ple_hist_commit_segs: hist_len must be 1..16");
    q4_ple_hist_commit_segs_kernel<<<dim3(grid_div(channels, 256), (unsigned) segs.n_segs), 256, 0, cs(stream)>>>(
        ro_in, ple_hist_off, segs, channels, hlen);
    launched("q4_ple_hist_commit_segs");
}

void q4_gather_batch_df2_taps(const float* step_taps, float* dst_taps, const Q4TapGatherMap& map,
                              int tap_floats, void* stream) {
    if (map.n_rows <= 0 || tap_floats <= 0) return;
    q4_gather_batch_df2_taps_kernel<<<(unsigned) map.n_rows, 256, 0, cs(stream)>>>(
        step_taps, dst_taps, map, tap_floats);
    launched("q4_gather_batch_df2_taps");
}

bool q4_seg_attend_generic(const float* q, const QsaSegSlot* d_slots, QsaSegRowMap row_map,
                           const long long* at, const int32_t* sel_ids, int sel_cap, const int32_t* sel_count,
                           float* out, int kv_mode, bool sparse, int dim, int n_head, int n_kv,
                           size_t q8_rs, int rows, float scale, void* stream,
                           const float* qg, void* q8_out) {
    if (rows <= 0 || rows > kQsaSegMaxRows || dim <= 0 || dim > 512 || (dim & 31) != 0 ||
        !q || !d_slots || (!sparse && !at) || (sparse && (!sel_ids || !sel_count)))
        return false;
    const dim3 grid(n_head, rows);
    auto go = [&](auto kv_tag) {
        constexpr int KM = decltype(kv_tag)::value;
        if (sparse) {
            q4_seg_attend_generic_kernel<KM, true><<<grid, 128, 0, cs(stream)>>>(
                q, d_slots, row_map, at, sel_ids, sel_cap, sel_count,
                out, qg, static_cast<QB*>(q8_out), dim, n_head, n_kv, q8_rs, scale);
        } else {
            q4_seg_attend_generic_kernel<KM, false><<<grid, 128, 0, cs(stream)>>>(
                q, d_slots, row_map, at, sel_ids, sel_cap, sel_count,
                out, qg, static_cast<QB*>(q8_out), dim, n_head, n_kv, q8_rs, scale);
        }
    };
    if (kv_mode == kQsaSegFp16) go(std::integral_constant<int, kQsaSegFp16>{});
    else if (kv_mode == kQsaSegQ8_0) go(std::integral_constant<int, kQsaSegQ8_0>{});
    else if (kv_mode == kQsaSegNvfp4) go(std::integral_constant<int, kQsaSegNvfp4>{});
    else if (kv_mode == kQsaSegQ4_0) go(std::integral_constant<int, kQsaSegQ4_0>{});
    else if (kv_mode == kQsaSegK8V4) go(std::integral_constant<int, kQsaSegK8V4>{});
    else return false;
    launched("q4_seg_attend_generic");
    return true;
}

__global__ void bell_add_q4_defer_kernel(const ExpertBell* bell, uint32_t* __restrict__ seq, const float* hy_imm,
                                         float* __restrict__ fo, const float* hy_def0, const float* hy_def1,
                                         float* __restrict__ r, const float* __restrict__ prev_inj,
                                         int n_embd, int hc, int rows) {
    const uint32_t s_imm = seq[1];
    const uint32_t s_def = seq[2];
    if (threadIdx.x == 0) {
        if (s_def != 0) bell_wait_ge(&bell->ack_def, bell, s_def);
        if (s_imm != 0) bell_wait_ge(&bell->ack, bell, s_imm);
    }
    __syncthreads();
    if (s_def != 0 || s_imm != 0) {
        __threadfence_system();
        if (s_imm != 0) {
            const int total = rows * n_embd;
            for (int i = threadIdx.x; i < total; i += blockDim.x) fo[i] += *(volatile const float*) (hy_imm + i);
        }
        if (s_def != 0 && r != nullptr && prev_inj != nullptr) {
            const float* const hd = (s_def & 1u) ? hy_def1 : hy_def0;
            for (int t = 0; t < rows; ++t) {
                float gw[8];
                const int nh = hc <= 8 ? hc : 8;
                for (int c = 0; c < nh; ++c) {
                    gw[c] = 2.0f * q4_sigmoid(prev_inj[(size_t) t * hc + c] / float(hc));
                }
                const float* const bo = hd + (size_t) t * n_embd;
                float* const r_base = r + (size_t) t * hc * n_embd;
                for (int i = threadIdx.x; i < n_embd; i += blockDim.x) {
                    const float d = *(volatile const float*) (bo + i);
                    for (int c = 0; c < nh; ++c) {
                        r_base[(size_t) c * n_embd + i] = fmaf(d, gw[c], r_base[(size_t) c * n_embd + i]);
                    }
                    for (int c = nh; c < hc; ++c) {
                        const float g = 2.0f * q4_sigmoid(prev_inj[(size_t) t * hc + c] / float(hc));
                        r_base[(size_t) c * n_embd + i] = fmaf(d, g, r_base[(size_t) c * n_embd + i]);
                    }
                }
            }
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        seq[2] = seq[3];
        seq[3] = 0;
        seq[1] = 0;
    }
}

void bell_add_q4_defer(const ExpertBell* bell, uint32_t* seq, const float* hy_imm, float* fo,
                       const float* hy_def0, const float* hy_def1, float* r, const float* prev_inj,
                       int n_embd, int hc, int rows, void* stream) {
    if (rows <= 0) return;
    bell_add_q4_defer_kernel<<<1, 512, 0, cs(stream)>>>(bell, seq, hy_imm, fo, hy_def0, hy_def1, r, prev_inj,
                                                       n_embd, hc, rows);
    launched("bell_add_q4_defer");
}

#if defined(STRATA_USE_HIP) || defined(__HIPCC__)
namespace {
std::atomic<int> g_multi_seg_hip_override{-1};

template <int KV_MODE, bool IS_V>
__device__ __forceinline__ void seg_load_kv8_hip(const QsaSegSlot& sl, size_t cell, int kvh, int n_kv,
                                                 int dim, size_t q8_rs, int d0, float* out8) {
    const void* prim = IS_V ? sl.v_primary : sl.k_primary;
    const void* aux = IS_V ? sl.v_aux : sl.k_aux;
    if constexpr (KV_MODE == kQsaSegFp16) {
        const uint16_t* p = static_cast<const uint16_t*>(prim) +
                            (cell * (size_t) n_kv + (size_t) kvh) * (size_t) dim + d0;
        const uint4 raw = *reinterpret_cast<const uint4*>(p);
        const __half2* h2 = reinterpret_cast<const __half2*>(&raw);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 f = __half22float2(h2[j]);
            out8[2 * j] = f.x;
            out8[2 * j + 1] = f.y;
        }
    } else if constexpr (KV_MODE == kQsaSegQ8_0 || (KV_MODE == kQsaSegK8V4 && !IS_V)) {
        const size_t cs = q8_rs ? q8_rs : (size_t) n_kv * (size_t) dim;
        const size_t ss = cs >> 5;
        const int8_t* cp = static_cast<const int8_t*>(prim) + cell * cs + (size_t) kvh * (size_t) dim + d0;
        const uint16_t* sp = static_cast<const uint16_t*>(aux);
        const float sc = q4_seg_q8_finite_f32(__ldg(sp + cell * ss + (size_t) kvh * (size_t) (dim >> 5) + (d0 >> 5)));
        const uint2 raw = *reinterpret_cast<const uint2*>(cp);
        const int8_t* b = reinterpret_cast<const int8_t*>(&raw);
#pragma unroll
        for (int j = 0; j < 8; ++j) out8[j] = float(b[j]) * sc;
    } else if constexpr (KV_MODE == kQsaSegNvfp4) {
        load_k8_nvfp4(static_cast<const uint8_t*>(prim), cell, kvh, n_kv, dim, d0, out8);
    } else {
        const int nb_head = dim >> 5;
        const int nb_row = n_kv * nb_head;
        const block_q4_0* p = static_cast<const block_q4_0*>(prim);
        const block_q4_0& b = p[cell * (size_t) nb_row + (size_t) kvh * (size_t) nb_head + (size_t) (d0 >> 5)];
        const float sc = q4_seg_q8_finite_f32(b.d);
        const int in_b = d0 & 31;
        if (in_b < 16) {
#pragma unroll
            for (int j = 0; j < 8; ++j) out8[j] = float((int) (b.qs[in_b + j] & 0x0Fu) - 8) * sc;
        } else {
            const int base = in_b - 16;
#pragma unroll
            for (int j = 0; j < 8; ++j) out8[j] = float((int) (b.qs[base + j] >> 4) - 8) * sc;
        }
    }
}

__device__ __forceinline__ void seg_unpack_fp16_8(const uint4& raw, float* out8) {
    const __half2* h2 = reinterpret_cast<const __half2*>(&raw);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float2 f = __half22float2(h2[j]);
        out8[2 * j] = f.x;
        out8[2 * j + 1] = f.y;
    }
}

// HIP Wave32 Split-K GQA-grouped multi-segment attention: grid = (n_chunks, n_kv, rows), block = 256.
// Shares each K/V row across all G = n_head / n_kv query heads, preserves q4_qsa_attend_split_kernel's exact
// kQsaChunk=64 reduction order for 0-ULP parity with single-sequence decode, and overlaps 4x K / 8x V loads
// at low VGPR pressure (~48 VGPRs) for high WGP occupancy on gfx1151.
template <int KV_MODE, bool SPARSE, int G_MAX>
__global__ void __launch_bounds__(256)
q4_seg_attend_split_hip_kernel(const float* __restrict__ q, const QsaSegSlot* __restrict__ d_slots,
                               QsaSegRowMap row_map, const long long* __restrict__ at,
                               const int32_t* __restrict__ sel_ids, int sel_cap,
                               const int32_t* __restrict__ sel_count,
                               float* __restrict__ part_acc, float* __restrict__ part_m,
                               float* __restrict__ part_l,
                               int n_chunks, int dim, int n_head, int n_kv, size_t q8_rs, float scale) {
    __shared__ __align__(16) float sq[G_MAX][256];
    __shared__ float sp[G_MAX][kQsaChunk];
    __shared__ __align__(16) float spt[kQsaChunk][G_MAX];
    __shared__ int scell[kQsaChunk];

    const int chunk = (int) blockIdx.x;
    const int kvh = (int) blockIdx.y;
    const int qi = (int) blockIdx.z;
    const int G = n_head / n_kv;
    const int tid = (int) threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    const int n_ids = SPARSE ? sel_count[qi] : (int) (at[2 * qi] + 1);
    const int c0 = chunk * kQsaChunk;
    const int n_here = min(kQsaChunk, n_ids - c0);

    const size_t ml_base = ((size_t) qi * (size_t) n_head + (size_t) kvh * (size_t) G) * (size_t) n_chunks + chunk;
    if (n_here <= 0) {
        if (tid < G) {
            part_m[ml_base + (size_t) tid * (size_t) n_chunks] = -FLT_MAX;
            part_l[ml_base + (size_t) tid * (size_t) n_chunks] = 0.0f;
        }
        return;
    }

    const QsaSegSlot sl = d_slots[row_map.slot[qi]];
    const float* q_base = q + ((size_t) qi * (size_t) n_head + (size_t) kvh * (size_t) G) * (size_t) dim;
    for (int i = tid; i < G * dim; i += 256) {
        sq[i / dim][i % dim] = q_base[i];
    }
    if (tid < kQsaChunk) {
        scell[tid] = (tid < n_here) ? (SPARSE ? sel_ids[(size_t) qi * (size_t) sel_cap + c0 + tid] : (c0 + tid)) : -1;
    }
    __syncthreads();

    const uint16_t* k_f16_head = (KV_MODE == kQsaSegFp16)
                                     ? (static_cast<const uint16_t*>(sl.k_primary) + (size_t) kvh * (size_t) dim)
                                     : nullptr;
    const uint16_t* v_f16_head = (KV_MODE == kQsaSegFp16)
                                     ? (static_cast<const uint16_t*>(sl.v_primary) + (size_t) kvh * (size_t) dim)
                                     : nullptr;
    const size_t kv_stride = (size_t) n_kv * (size_t) dim;

#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__)
    __builtin_amdgcn_s_setprio(3);
#endif

    // Phase 1: Q·K scores (8 warps across cells; 32 lanes read 8 consecutive dims = 256 dims coalesced).
    if (dim == 256) {
        const int d0 = lane * 8;
        int c = warp;
        if constexpr (KV_MODE == kQsaSegFp16) {
            for (; c + 24 < n_here; c += 32) {
                const int id0 = scell[c], id1 = scell[c + 8], id2 = scell[c + 16], id3 = scell[c + 24];
                uint4 r0{}, r1{}, r2{}, r3{};
                if (id0 >= 0) r0 = *reinterpret_cast<const uint4*>(k_f16_head + (size_t) id0 * kv_stride + d0);
                if (id1 >= 0) r1 = *reinterpret_cast<const uint4*>(k_f16_head + (size_t) id1 * kv_stride + d0);
                if (id2 >= 0) r2 = *reinterpret_cast<const uint4*>(k_f16_head + (size_t) id2 * kv_stride + d0);
                if (id3 >= 0) r3 = *reinterpret_cast<const uint4*>(k_f16_head + (size_t) id3 * kv_stride + d0);
                const uint4 rs[4] = {r0, r1, r2, r3};
                const int ids[4] = {id0, id1, id2, id3};
#pragma unroll
                for (int b = 0; b < 4; ++b) {
                    if (ids[b] >= 0) {
                        float k8[8];
                        seg_unpack_fp16_8(rs[b], k8);
                        for (int h = 0; h < G; ++h) {
                            const float4 qa = *reinterpret_cast<const float4*>(&sq[h][d0]);
                            const float4 qb = *reinterpret_cast<const float4*>(&sq[h][d0 + 4]);
                            const float d = k8[0] * qa.x + k8[1] * qa.y + k8[2] * qa.z + k8[3] * qa.w +
                                            k8[4] * qb.x + k8[5] * qb.y + k8[6] * qb.z + k8[7] * qb.w;
                            const float s = warp_sum(d);
                            if (lane == 0) sp[h][c + b * 8] = s * scale;
                        }
                    } else if (lane == 0) {
                        for (int h = 0; h < G; ++h) sp[h][c + b * 8] = -FLT_MAX;
                    }
                }
            }
        }
        for (; c + 8 < n_here; c += 16) {
            const int cell0 = scell[c];
            const int cell1 = scell[c + 8];
            float k8_0[8], k8_1[8];
            if (cell0 >= 0) seg_load_kv8_hip<KV_MODE, false>(sl, (size_t) cell0, kvh, n_kv, 256, q8_rs, d0, k8_0);
            if (cell1 >= 0) seg_load_kv8_hip<KV_MODE, false>(sl, (size_t) cell1, kvh, n_kv, 256, q8_rs, d0, k8_1);
            if (cell0 >= 0) {
                for (int h = 0; h < G; ++h) {
                    const float4 qa = *reinterpret_cast<const float4*>(&sq[h][d0]);
                    const float4 qb = *reinterpret_cast<const float4*>(&sq[h][d0 + 4]);
                    const float d = k8_0[0] * qa.x + k8_0[1] * qa.y + k8_0[2] * qa.z + k8_0[3] * qa.w +
                                    k8_0[4] * qb.x + k8_0[5] * qb.y + k8_0[6] * qb.z + k8_0[7] * qb.w;
                    const float s = warp_sum(d);
                    if (lane == 0) sp[h][c] = s * scale;
                }
            } else if (lane == 0) {
                for (int h = 0; h < G; ++h) sp[h][c] = -FLT_MAX;
            }
            if (cell1 >= 0) {
                for (int h = 0; h < G; ++h) {
                    const float4 qa = *reinterpret_cast<const float4*>(&sq[h][d0]);
                    const float4 qb = *reinterpret_cast<const float4*>(&sq[h][d0 + 4]);
                    const float d = k8_1[0] * qa.x + k8_1[1] * qa.y + k8_1[2] * qa.z + k8_1[3] * qa.w +
                                    k8_1[4] * qb.x + k8_1[5] * qb.y + k8_1[6] * qb.z + k8_1[7] * qb.w;
                    const float s = warp_sum(d);
                    if (lane == 0) sp[h][c + 8] = s * scale;
                }
            } else if (lane == 0) {
                for (int h = 0; h < G; ++h) sp[h][c + 8] = -FLT_MAX;
            }
        }
        for (; c < n_here; c += 8) {
            const int cell = scell[c];
            if (cell < 0) {
                if (lane == 0) {
                    for (int h = 0; h < G; ++h) sp[h][c] = -FLT_MAX;
                }
                continue;
            }
            float k8[8];
            seg_load_kv8_hip<KV_MODE, false>(sl, (size_t) cell, kvh, n_kv, 256, q8_rs, d0, k8);
            for (int h = 0; h < G; ++h) {
                const float4 qa = *reinterpret_cast<const float4*>(&sq[h][d0]);
                const float4 qb = *reinterpret_cast<const float4*>(&sq[h][d0 + 4]);
                const float d = k8[0] * qa.x + k8[1] * qa.y + k8[2] * qa.z + k8[3] * qa.w +
                                k8[4] * qb.x + k8[5] * qb.y + k8[6] * qb.z + k8[7] * qb.w;
                const float s = warp_sum(d);
                if (lane == 0) sp[h][c] = s * scale;
            }
        }
    } else {
        for (int c = warp; c < n_here; c += 8) {
            const int cell = scell[c];
            if (cell < 0) {
                if (lane == 0) {
                    for (int h = 0; h < G; ++h) sp[h][c] = -FLT_MAX;
                }
                continue;
            }
            float dot[G_MAX];
#pragma unroll
            for (int h = 0; h < G_MAX; ++h) dot[h] = 0.0f;
            for (int d0 = lane * 8; d0 < dim; d0 += 256) {
                float k8[8];
                seg_load_kv8_hip<KV_MODE, false>(sl, (size_t) cell, kvh, n_kv, dim, q8_rs, d0, k8);
                for (int h = 0; h < G; ++h) {
                    const float4 qa = *reinterpret_cast<const float4*>(&sq[h][d0]);
                    const float4 qb = *reinterpret_cast<const float4*>(&sq[h][d0 + 4]);
                    dot[h] += k8[0] * qa.x + k8[1] * qa.y + k8[2] * qa.z + k8[3] * qa.w +
                              k8[4] * qb.x + k8[5] * qb.y + k8[6] * qb.z + k8[7] * qb.w;
                }
            }
            for (int h = 0; h < G; ++h) {
                const float s = warp_sum(dot[h]);
                if (lane == 0) sp[h][c] = s * scale;
            }
        }
    }
    __syncthreads();

    // Phase 2: chunk softmax (1 warp per query head), writing transposed spt[c][h] for float4 broadcast in Phase 3.
    for (int h = warp; h < G; h += 8) {
        const float s0 = (lane < n_here) ? sp[h][lane] : -FLT_MAX;
        const float s1 = (lane + 32 < n_here) ? sp[h][lane + 32] : -FLT_MAX;
        const float m = warp_max(fmaxf(s0, s1));
        const float w0 = (lane < n_here && s0 > -FLT_MAX) ? expf(s0 - m) : 0.0f;
        const float w1 = (lane + 32 < n_here && s1 > -FLT_MAX) ? expf(s1 - m) : 0.0f;
        const float l = warp_sum(w0 + w1);
        if (lane < n_here) spt[lane][h] = w0;
        if (lane + 32 < n_here) spt[lane + 32][h] = w1;
        if (lane == 0) {
            part_m[ml_base + (size_t) h * (size_t) n_chunks] = m;
            part_l[ml_base + (size_t) h * (size_t) n_chunks] = l;
        }
    }
    __syncthreads();

    // Phase 3: weighted V sum.
    // Fast path for FP16 dim==256 G==8: 8 warps across cells with 128-bit uint4 coalesced V loads (4-cell prefetch),
    // reducing across warps through dead sq[8][256] (0 extra LDS, exact match to q4_qsa_attend_split_kernel).
    if constexpr (KV_MODE == kQsaSegFp16 && G_MAX == 8) {
        if (dim == 256 && G == 8) {
            float vacc[8][8];
#pragma unroll
            for (int h = 0; h < 8; ++h) {
#pragma unroll
                for (int j = 0; j < 8; ++j) vacc[h][j] = 0.0f;
            }
            const int d0 = lane * 8;
            int c = warp;
            for (; c + 24 < n_here; c += 32) {
                const int i0 = scell[c], i1 = scell[c + 8], i2 = scell[c + 16], i3 = scell[c + 24];
                uint4 r0{}, r1{}, r2{}, r3{};
                if (i0 >= 0) r0 = *reinterpret_cast<const uint4*>(v_f16_head + (size_t) i0 * kv_stride + d0);
                if (i1 >= 0) r1 = *reinterpret_cast<const uint4*>(v_f16_head + (size_t) i1 * kv_stride + d0);
                if (i2 >= 0) r2 = *reinterpret_cast<const uint4*>(v_f16_head + (size_t) i2 * kv_stride + d0);
                if (i3 >= 0) r3 = *reinterpret_cast<const uint4*>(v_f16_head + (size_t) i3 * kv_stride + d0);
                const uint4 rs[4] = {r0, r1, r2, r3};
                const int ids[4] = {i0, i1, i2, i3};
#pragma unroll
                for (int b = 0; b < 4; ++b) {
                    if (ids[b] >= 0) {
                        float v8[8];
                        seg_unpack_fp16_8(rs[b], v8);
                        const float4 w0 = *reinterpret_cast<const float4*>(&spt[c + b * 8][0]);
                        const float4 w1 = *reinterpret_cast<const float4*>(&spt[c + b * 8][4]);
#pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            const float vj = v8[j];
                            vacc[0][j] = fmaf(w0.x, vj, vacc[0][j]);
                            vacc[1][j] = fmaf(w0.y, vj, vacc[1][j]);
                            vacc[2][j] = fmaf(w0.z, vj, vacc[2][j]);
                            vacc[3][j] = fmaf(w0.w, vj, vacc[3][j]);
                            vacc[4][j] = fmaf(w1.x, vj, vacc[4][j]);
                            vacc[5][j] = fmaf(w1.y, vj, vacc[5][j]);
                            vacc[6][j] = fmaf(w1.z, vj, vacc[6][j]);
                            vacc[7][j] = fmaf(w1.w, vj, vacc[7][j]);
                        }
                    }
                }
            }
            for (; c < n_here; c += 8) {
                const int ci = scell[c];
                if (ci >= 0) {
                    const uint4 raw = *reinterpret_cast<const uint4*>(v_f16_head + (size_t) ci * kv_stride + d0);
                    float v8[8];
                    seg_unpack_fp16_8(raw, v8);
                    const float4 w0 = *reinterpret_cast<const float4*>(&spt[c][0]);
                    const float4 w1 = *reinterpret_cast<const float4*>(&spt[c][4]);
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const float vj = v8[j];
                        vacc[0][j] = fmaf(w0.x, vj, vacc[0][j]);
                        vacc[1][j] = fmaf(w0.y, vj, vacc[1][j]);
                        vacc[2][j] = fmaf(w0.z, vj, vacc[2][j]);
                        vacc[3][j] = fmaf(w0.w, vj, vacc[3][j]);
                        vacc[4][j] = fmaf(w1.x, vj, vacc[4][j]);
                        vacc[5][j] = fmaf(w1.y, vj, vacc[5][j]);
                        vacc[6][j] = fmaf(w1.z, vj, vacc[6][j]);
                        vacc[7][j] = fmaf(w1.w, vj, vacc[7][j]);
                    }
                }
            }
#pragma unroll
            for (int h = 0; h < 8; ++h) {
                if (h > 0) __syncthreads();
                *reinterpret_cast<float4*>(&sq[warp][d0]) =
                    make_float4(vacc[h][0], vacc[h][1], vacc[h][2], vacc[h][3]);
                *reinterpret_cast<float4*>(&sq[warp][d0 + 4]) =
                    make_float4(vacc[h][4], vacc[h][5], vacc[h][6], vacc[h][7]);
                __syncthreads();
                const float sum = ((sq[0][tid] + sq[1][tid]) + (sq[2][tid] + sq[3][tid])) +
                                  ((sq[4][tid] + sq[5][tid]) + (sq[6][tid] + sq[7][tid]));
                const size_t slot = ((size_t) qi * (size_t) n_head + (size_t) kvh * 8u + (size_t) h) *
                                    (size_t) n_chunks + (size_t) chunk;
                part_acc[slot * 256u + (size_t) tid] = sum;
            }
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__)
            __builtin_amdgcn_s_setprio(0);
#endif
            return;
        }
    }

    // Phase 3 fallback: 1 thread per output dim d, 8-cell FP16 / 4-cell quant load-ahead.
    if (tid < dim) {
        float acc[G_MAX];
#pragma unroll
        for (int h = 0; h < G_MAX; ++h) acc[h] = 0.0f;
        int c = 0;
        if constexpr (KV_MODE == kQsaSegFp16) {
            for (; c + 7 < n_here; c += 8) {
                uint16_t raw[8];
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const int ci = scell[c + k];
                    raw[k] = (ci >= 0) ? v_f16_head[(size_t) ci * kv_stride + (size_t) tid] : 0u;
                }
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const float v = __half2float(__ushort_as_half(raw[k]));
                    if ((G & 3) == 0) {
                        const float4* p4 = reinterpret_cast<const float4*>(&spt[c + k][0]);
#pragma unroll
                        for (int g4 = 0; g4 < G_MAX / 4; ++g4) {
                            if (g4 * 4 < G) {
                                const float4 w = p4[g4];
                                acc[g4 * 4 + 0] = fmaf(w.x, v, acc[g4 * 4 + 0]);
                                acc[g4 * 4 + 1] = fmaf(w.y, v, acc[g4 * 4 + 1]);
                                acc[g4 * 4 + 2] = fmaf(w.z, v, acc[g4 * 4 + 2]);
                                acc[g4 * 4 + 3] = fmaf(w.w, v, acc[g4 * 4 + 3]);
                            }
                        }
                    } else {
                        for (int h = 0; h < G; ++h) acc[h] = fmaf(spt[c + k][h], v, acc[h]);
                    }
                }
            }
        }
        for (; c + 3 < n_here; c += 4) {
            const int c0i = scell[c + 0], c1i = scell[c + 1], c2i = scell[c + 2], c3i = scell[c + 3];
            const float v0 = (c0i >= 0) ? seg_load_kv_elem<KV_MODE>(sl, true, (size_t) c0i, kvh, n_kv, dim, q8_rs, tid) : 0.0f;
            const float v1 = (c1i >= 0) ? seg_load_kv_elem<KV_MODE>(sl, true, (size_t) c1i, kvh, n_kv, dim, q8_rs, tid) : 0.0f;
            const float v2 = (c2i >= 0) ? seg_load_kv_elem<KV_MODE>(sl, true, (size_t) c2i, kvh, n_kv, dim, q8_rs, tid) : 0.0f;
            const float v3 = (c3i >= 0) ? seg_load_kv_elem<KV_MODE>(sl, true, (size_t) c3i, kvh, n_kv, dim, q8_rs, tid) : 0.0f;
            const float vs[4] = {v0, v1, v2, v3};
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float v = vs[k];
                if ((G & 3) == 0) {
                    const float4* p4 = reinterpret_cast<const float4*>(&spt[c + k][0]);
#pragma unroll
                    for (int g4 = 0; g4 < G_MAX / 4; ++g4) {
                        if (g4 * 4 < G) {
                            const float4 w = p4[g4];
                            acc[g4 * 4 + 0] = fmaf(w.x, v, acc[g4 * 4 + 0]);
                            acc[g4 * 4 + 1] = fmaf(w.y, v, acc[g4 * 4 + 1]);
                            acc[g4 * 4 + 2] = fmaf(w.z, v, acc[g4 * 4 + 2]);
                            acc[g4 * 4 + 3] = fmaf(w.w, v, acc[g4 * 4 + 3]);
                        }
                    }
                } else {
                    for (int h = 0; h < G; ++h) acc[h] = fmaf(spt[c + k][h], v, acc[h]);
                }
            }
        }
        for (; c < n_here; ++c) {
            const int ci = scell[c];
            if (ci < 0) continue;
            const float v = seg_load_kv_elem<KV_MODE>(sl, true, (size_t) ci, kvh, n_kv, dim, q8_rs, tid);
            if ((G & 3) == 0) {
                const float4* p4 = reinterpret_cast<const float4*>(&spt[c][0]);
#pragma unroll
                for (int g4 = 0; g4 < G_MAX / 4; ++g4) {
                    if (g4 * 4 < G) {
                        const float4 w = p4[g4];
                        acc[g4 * 4 + 0] = fmaf(w.x, v, acc[g4 * 4 + 0]);
                        acc[g4 * 4 + 1] = fmaf(w.y, v, acc[g4 * 4 + 1]);
                        acc[g4 * 4 + 2] = fmaf(w.z, v, acc[g4 * 4 + 2]);
                        acc[g4 * 4 + 3] = fmaf(w.w, v, acc[g4 * 4 + 3]);
                    }
                }
            } else {
                for (int h = 0; h < G; ++h) acc[h] = fmaf(spt[c][h], v, acc[h]);
            }
        }
        for (int h = 0; h < G; ++h) {
            const size_t slot = ((size_t) qi * (size_t) n_head + (size_t) kvh * (size_t) G + (size_t) h) *
                                (size_t) n_chunks + (size_t) chunk;
            part_acc[slot * (size_t) dim + tid] = acc[h];
        }
    }
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__)
    __builtin_amdgcn_s_setprio(0);
#endif
}

// Merge partial chunks with optional fused sigmoid gate (qg) and Q8_1 quantization (q8_out).
// Grid = (n_head, rows), block = 256 (dim <= 256, dim % 32 == 0).
__global__ void __launch_bounds__(256)
q4_seg_merge_hip_kernel(const float* __restrict__ part_acc, const float* __restrict__ part_m,
                        const float* __restrict__ part_l, float* __restrict__ out,
                        const float* __restrict__ qg, QB* __restrict__ q8_out,
                        int n_chunks, int dim, int n_head) {
    const int h = (int) blockIdx.x;
    const int qi = (int) blockIdx.y;
    const int d = (int) threadIdx.x;
    if (d >= dim) return;
    const size_t base = ((size_t) qi * (size_t) n_head + (size_t) h) * (size_t) n_chunks;

    float m_max = -FLT_MAX;
    for (int k = 0; k < n_chunks; ++k) {
        const float mk = part_m[base + (size_t) k];
        if (mk > m_max) m_max = mk;
    }
    float l_sum = 0.0f;
    float acc = 0.0f;
    for (int k = 0; k < n_chunks; ++k) {
        const float lk = part_l[base + (size_t) k];
        if (lk > 0.0f) {
            const float alpha = expf(part_m[base + (size_t) k] - m_max);
            l_sum = fmaf(lk, alpha, l_sum);
            acc = fmaf(part_acc[(base + (size_t) k) * (size_t) dim + (size_t) d], alpha, acc);
        }
    }
    float val = (l_sum > 0.0f) ? (acc / l_sum) : 0.0f;
    if (qg) {
        const size_t base_qg = ((size_t) qi * (size_t) n_head + (size_t) h) * (size_t) (2 * dim) + (size_t) dim;
        val *= q4_sigmoid(qg[base_qg + (size_t) d]);
    }
    if (out) {
        out[((size_t) qi * (size_t) n_head + (size_t) h) * (size_t) dim + (size_t) d] = val;
    }
    if (q8_out) {
        QB* q_row = q8_out + (size_t) qi * ((size_t) n_head * (size_t) dim >> 5);
        q8_put(q_row, h * dim + d, val);
    }
}
}  // namespace

bool q4_multi_seg_attn_enabled() {
    const int ov = g_multi_seg_hip_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov > 0;
    static const bool env_on = [] {
        const char* s = std::getenv("STRATA_POLY_MULTI_SEG_ATTN");
        return !(s && s[0] == '0');
    }();
    return env_on;
}

void q4_multi_seg_attn_override(int mode) {
    g_multi_seg_hip_override.store(mode, std::memory_order_relaxed);
}

void q4_seg_attn_warmup(int) {}

bool q4_seg_attend(const float* q, const QsaSegSlot* d_slots, QsaSegRowMap row_map,
                   const long long* at, const int32_t* sel_ids, int sel_cap, const int32_t* sel_count,
                   float* out, float* part_buf, size_t part_floats,
                   int kv_mode, bool sparse, int max_kv_cells, int dim, int n_head, int n_kv,
                   size_t q8_rs, int rows, float scale, void* stream,
                   const float* qg, void* q8_out) {
    if (rows <= 0 || rows > kQsaSegMaxRows || !q || !d_slots) return false;
    if (!sparse && !at) return false;
    if (sparse && (!sel_ids || !sel_count || sel_cap <= 0)) return false;
    if (kv_mode < kQsaSegFp16 || kv_mode > kQsaSegK8V4) return false;
    if (n_kv <= 0 || n_head <= 0 || (n_head % n_kv) != 0) return false;

    const int G = n_head / n_kv;
    if (dim <= 0 || dim > 256 || (dim & 31) != 0 || G < 1 || G > 16 || !part_buf || max_kv_cells <= 0) {
        return q4_seg_attend_generic(q, d_slots, row_map, at, sel_ids, sel_cap, sel_count,
                                     out, kv_mode, sparse, dim, n_head, n_kv, q8_rs, rows, scale, stream, qg, q8_out);
    }

    if (kv_mode == kQsaSegFp16 && dim == 256 && G == 8 && q4_hip_is_wave32() && q4_hip_qsa_tiled_enabled()) {
        if (rows >= 2 && q4_hip_qsa_mq_wmma_mode() > 0) {
            const size_t min_per_row = (size_t) n_head * 2u * 258u;
            if (part_floats >= (size_t) rows * min_per_row) {
                int mq_splits = 0;
                const bool ok = sparse
                    ? q4_hip_launch_qsa_mq_wmma<true, true>(
                          q, nullptr, nullptr, d_slots, &row_map, at, 0ll, sel_ids, sel_cap, sel_count,
                          part_buf, part_floats, max_kv_cells, n_head, n_kv, rows, scale, mq_splits, cs(stream))
                    : q4_hip_launch_qsa_mq_wmma<false, true>(
                          q, nullptr, nullptr, d_slots, &row_map, at, 0ll, sel_ids, sel_cap, sel_count,
                          part_buf, part_floats, max_kv_cells, n_head, n_kv, rows, scale, mq_splits, cs(stream));
                if (ok) {
                    const size_t acc_f = (size_t) rows * (size_t) n_head * (size_t) mq_splits * 256u;
                    const size_t ml_f = (size_t) rows * (size_t) n_head * (size_t) mq_splits;
                    q4_seg_merge_hip_kernel<<<dim3((unsigned) n_head, (unsigned) rows), 256, 0, cs(stream)>>>(
                        part_buf, part_buf + acc_f, part_buf + acc_f + ml_f,
                        out, qg, static_cast<QB*>(q8_out), mq_splits, dim, n_head);
                    launched("q4_hip_seg_attend_mq_wmma");
                    return true;
                }
            }
        }
        const int g_grp = (rows <= 2) ? 2 : 4;
        const int max_tiles = std::max(1, (max_kv_cells + 255) / 256);
        const int n_splits = std::min((rows <= 2) ? 8 : 4, max_tiles);
        const size_t per_row_f = (size_t) n_head * (size_t) n_splits * (size_t) (dim + 2);
        if (part_floats >= per_row_f) {
            const int max_rp = std::max(1, (int) std::min<size_t>((size_t) rows, part_floats / per_row_f));
            const size_t hq = (size_t) n_head * (size_t) dim;
            const size_t q8_rb = (size_t) n_head * (size_t) dim >> 5;
            cudaStream_t s = cs(stream);
            for (int q0 = 0; q0 < rows; q0 += max_rp) {
                const int nr = std::min(rows - q0, max_rp);
                QsaSegRowMap sub_map{};
                for (int r = 0; r < nr; ++r) sub_map.slot[r] = row_map.slot[q0 + r];
                const size_t acc_f = (size_t) nr * (size_t) n_head * (size_t) n_splits * 256u;
                const size_t ml_f = (size_t) nr * (size_t) n_head * (size_t) n_splits;
                float* part_acc = part_buf;
                float* part_m = part_buf + acc_f;
                float* part_l = part_m + ml_f;
                const dim3 grid((unsigned) n_splits, (unsigned) (n_head / g_grp), (unsigned) nr);
                const float* q_p = q + (size_t) q0 * hq;
                const long long* at_p = at ? (at + (size_t) (2 * q0)) : nullptr;
                const int32_t* ids_p = sel_ids ? (sel_ids + (size_t) q0 * (size_t) sel_cap) : nullptr;
                const int32_t* cnt_p = sel_count ? (sel_count + q0) : nullptr;
                if (sparse) {
                    if (g_grp == 2)
                        q4_hip_qsa_attend_tiled_kernel<2, true, true><<<grid, 256, 0, s>>>(
                            q_p, nullptr, nullptr, d_slots, sub_map, at_p, 0ll, ids_p, sel_cap, cnt_p,
                            part_acc, part_m, part_l, n_splits, dim, n_head, n_kv, scale);
                    else
                        q4_hip_qsa_attend_tiled_kernel<4, true, true><<<grid, 256, 0, s>>>(
                            q_p, nullptr, nullptr, d_slots, sub_map, at_p, 0ll, ids_p, sel_cap, cnt_p,
                            part_acc, part_m, part_l, n_splits, dim, n_head, n_kv, scale);
                } else {
                    if (g_grp == 2)
                        q4_hip_qsa_attend_tiled_kernel<2, false, true><<<grid, 256, 0, s>>>(
                            q_p, nullptr, nullptr, d_slots, sub_map, at_p, 0ll, ids_p, sel_cap, cnt_p,
                            part_acc, part_m, part_l, n_splits, dim, n_head, n_kv, scale);
                    else
                        q4_hip_qsa_attend_tiled_kernel<4, false, true><<<grid, 256, 0, s>>>(
                            q_p, nullptr, nullptr, d_slots, sub_map, at_p, 0ll, ids_p, sel_cap, cnt_p,
                            part_acc, part_m, part_l, n_splits, dim, n_head, n_kv, scale);
                }
                q4_seg_merge_hip_kernel<<<dim3((unsigned) n_head, (unsigned) nr), 256, 0, s>>>(
                    part_acc, part_m, part_l,
                    out ? (out + (size_t) q0 * hq) : nullptr,
                    qg ? (qg + (size_t) q0 * 2 * hq) : nullptr,
                    q8_out ? (static_cast<QB*>(q8_out) + (size_t) q0 * q8_rb) : nullptr,
                    n_splits, dim, n_head);
            }
            launched("q4_hip_seg_attend_tiled");
            return true;
        }
    }

    const int n_chunks = std::max(1, (max_kv_cells + kQsaChunk - 1) / kQsaChunk);
    const size_t per_row_floats = (size_t) n_head * (size_t) n_chunks * (size_t) (dim + 2);
    if (part_floats < per_row_floats) {
        return q4_seg_attend_generic(q, d_slots, row_map, at, sel_ids, sel_cap, sel_count,
                                     out, kv_mode, sparse, dim, n_head, n_kv, q8_rs, rows, scale, stream, qg, q8_out);
    }

    const int max_rows_pass = std::max(1, (int) std::min<size_t>((size_t) rows, part_floats / per_row_floats));
    const size_t hq = (size_t) n_head * (size_t) dim;
    const size_t q8_row_blocks = (size_t) n_head * (size_t) dim >> 5;
    cudaStream_t s = cs(stream);

    auto dispatch = [&](auto kv_tag, auto sp_tag, auto g_tag, int nr,
                        const float* q_p, const QsaSegRowMap& sub_map, const long long* at_p,
                        const int32_t* ids_p, const int32_t* cnt_p,
                        float* part_acc, float* part_m, float* part_l) {
        constexpr int KM = decltype(kv_tag)::value;
        constexpr bool SP = decltype(sp_tag)::value;
        constexpr int GM = decltype(g_tag)::value;
        q4_seg_attend_split_hip_kernel<KM, SP, GM><<<dim3((unsigned) n_chunks, (unsigned) n_kv, (unsigned) nr), 256, 0, s>>>(
            q_p, d_slots, sub_map, at_p, ids_p, sel_cap, cnt_p,
            part_acc, part_m, part_l, n_chunks, dim, n_head, n_kv, q8_rs, scale);
    };

    auto launch_split = [&](int nr, const float* q_p, const QsaSegRowMap& sub_map, const long long* at_p,
                            const int32_t* ids_p, const int32_t* cnt_p,
                            float* part_acc, float* part_m, float* part_l) {
        auto by_sp_g = [&](auto kv_tag) {
            if (sparse) {
                if (G <= 8) dispatch(kv_tag, std::true_type{}, std::integral_constant<int, 8>{}, nr, q_p, sub_map, at_p, ids_p, cnt_p, part_acc, part_m, part_l);
                else        dispatch(kv_tag, std::true_type{}, std::integral_constant<int, 16>{}, nr, q_p, sub_map, at_p, ids_p, cnt_p, part_acc, part_m, part_l);
            } else {
                if (G <= 8) dispatch(kv_tag, std::false_type{}, std::integral_constant<int, 8>{}, nr, q_p, sub_map, at_p, ids_p, cnt_p, part_acc, part_m, part_l);
                else        dispatch(kv_tag, std::false_type{}, std::integral_constant<int, 16>{}, nr, q_p, sub_map, at_p, ids_p, cnt_p, part_acc, part_m, part_l);
            }
        };
        if (kv_mode == kQsaSegFp16) by_sp_g(std::integral_constant<int, kQsaSegFp16>{});
        else if (kv_mode == kQsaSegQ8_0) by_sp_g(std::integral_constant<int, kQsaSegQ8_0>{});
        else if (kv_mode == kQsaSegNvfp4) by_sp_g(std::integral_constant<int, kQsaSegNvfp4>{});
        else if (kv_mode == kQsaSegK8V4) by_sp_g(std::integral_constant<int, kQsaSegK8V4>{});
        else by_sp_g(std::integral_constant<int, kQsaSegQ4_0>{});
    };

    for (int q0 = 0; q0 < rows; q0 += max_rows_pass) {
        const int nr = std::min(rows - q0, max_rows_pass);
        QsaSegRowMap sub_map{};
        for (int r = 0; r < nr; ++r) sub_map.slot[r] = row_map.slot[q0 + r];

        const size_t acc_floats = (size_t) nr * (size_t) n_head * (size_t) n_chunks * (size_t) dim;
        const size_t ml_floats = (size_t) nr * (size_t) n_head * (size_t) n_chunks;
        float* part_acc = part_buf;
        float* part_m = part_buf + acc_floats;
        float* part_l = part_m + ml_floats;

        launch_split(nr, q + (size_t) q0 * hq, sub_map, at ? (at + (size_t) (2 * q0)) : nullptr,
                     sel_ids ? (sel_ids + (size_t) q0 * (size_t) sel_cap) : nullptr,
                     sel_count ? (sel_count + q0) : nullptr,
                     part_acc, part_m, part_l);
        q4_seg_merge_hip_kernel<<<dim3((unsigned) n_head, (unsigned) nr), 256, 0, s>>>(
            part_acc, part_m, part_l,
            out ? (out + (size_t) q0 * hq) : nullptr,
            qg ? (qg + (size_t) q0 * 2 * hq) : nullptr,
            q8_out ? (static_cast<QB*>(q8_out) + (size_t) q0 * q8_row_blocks) : nullptr,
            n_chunks, dim, n_head);
    }
    launched("q4_seg_attend_hip");
    return true;
}

// ---- Target 3 & Target 4: HIP F16 Activation Fusions & BF16 HC Residual / Fused MoE Combine ----

namespace {

__device__ __forceinline__ float4 q4_hip_load_res4(const float* p) {
    return *reinterpret_cast<const float4*>(p);
}

__device__ __forceinline__ float4 q4_hip_load_res4(const uint16_t* p) {
    const uint2 u = *reinterpret_cast<const uint2*>(p);
    return make_float4(__uint_as_float(u.x << 16u),
                       __uint_as_float(u.x & 0xFFFF0000u),
                       __uint_as_float(u.y << 16u),
                       __uint_as_float(u.y & 0xFFFF0000u));
}

__device__ __forceinline__ uint2 q4_hip_pack_bf16_4(float4 v) {
    const uint32_t b0 = q4_bf16_rne(v.x);
    const uint32_t b1 = q4_bf16_rne(v.y);
    const uint32_t b2 = q4_bf16_rne(v.z);
    const uint32_t b3 = q4_bf16_rne(v.w);
    return make_uint2(b0 | (b1 << 16u), b2 | (b3 << 16u));
}

template <bool NT>
__device__ __forceinline__ void q4_hip_store_res4(float* p, float4 v) {
    if constexpr (NT) {
        typedef float q4_nt_f4 __attribute__((ext_vector_type(4)));
        __builtin_nontemporal_store(q4_nt_f4{v.x, v.y, v.z, v.w}, reinterpret_cast<q4_nt_f4*>(p));
    } else {
        *reinterpret_cast<float4*>(p) = v;
    }
}

template <bool NT>
__device__ __forceinline__ void q4_hip_store_res4(uint16_t* p, float4 v) {
    const uint2 u = q4_hip_pack_bf16_4(v);
    if constexpr (NT) {
        typedef uint32_t q4_nt_u2 __attribute__((ext_vector_type(2)));
        __builtin_nontemporal_store(q4_nt_u2{u.x, u.y}, reinterpret_cast<q4_nt_u2*>(p));
    } else {
        *reinterpret_cast<uint2*>(p) = u;
    }
}

__device__ __forceinline__ uint2 q4_hip_pack_f16_4(float4 a) {
    constexpr float kHMax = 65504.0f;
    const __half2 h0 = __floats2half2_rn(fminf(fmaxf(a.x, -kHMax), kHMax),
                                         fminf(fmaxf(a.y, -kHMax), kHMax));
    const __half2 h1 = __floats2half2_rn(fminf(fmaxf(a.z, -kHMax), kHMax),
                                         fminf(fmaxf(a.w, -kHMax), kHMax));
    uint2 u;
    memcpy(&u.x, &h0, 4);
    memcpy(&u.y, &h1, 4);
    return u;
}

__device__ __forceinline__ float q4_swiglu_clamp_elem(float g_in, float u_in, float limit) {
    const float g = fminf(g_in, limit);
    const float u = fminf(fmaxf(u_in, -limit), limit);
    return g / (1.0f + expf(-g)) * u;
}

__global__ void __launch_bounds__(256)
q4_swiglu_clamp_f16_vec4_kernel(const float4* __restrict__ gate4,
                                const float4* __restrict__ up4,
                                uint2* __restrict__ out4,
                                int n4, float limit) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= n4) return;
    const float4 gv = gate4[i];
    const float4 uv = up4[i];
    const float4 y = make_float4(q4_swiglu_clamp_elem(gv.x, uv.x, limit),
                                 q4_swiglu_clamp_elem(gv.y, uv.y, limit),
                                 q4_swiglu_clamp_elem(gv.z, uv.z, limit),
                                 q4_swiglu_clamp_elem(gv.w, uv.w, limit));
    out4[i] = q4_hip_pack_f16_4(y);
}

__global__ void __launch_bounds__(256)
q4_swiglu_clamp_f16_scalar_kernel(const float* __restrict__ gate,
                                  const float* __restrict__ up,
                                  __half* __restrict__ out,
                                  int n, float limit) {
    constexpr float kHMax = 65504.0f;
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= n) return;
    const float y = q4_swiglu_clamp_elem(gate[i], up[i], limit);
    out[i] = __float2half(fminf(fmaxf(y, -kHMax), kHMax));
}

__global__ void __launch_bounds__(256)
q4_mul_sigmoid_f16_vec4_kernel(const float4* __restrict__ att4,
                               const float4* __restrict__ qg4,
                               uint2* __restrict__ out4,
                               int hd4, int n_head, int rows) {
    const int t = blockIdx.y;
    const int d_tot = blockIdx.x * 256 + threadIdx.x;
    const int total4 = n_head * hd4;
    if (t >= rows || d_tot >= total4) return;
    const int h = d_tot / hd4;
    const int d4 = d_tot - h * hd4;
    const size_t a_idx = ((size_t) t * (size_t) n_head + (size_t) h) * (size_t) hd4 + (size_t) d4;
    const size_t g_idx = ((size_t) t * (size_t) n_head + (size_t) h) * (size_t) (2 * hd4) + (size_t) hd4 + (size_t) d4;
    const float4 av = att4[a_idx];
    const float4 gv = qg4[g_idx];
    const float4 y = make_float4(av.x * q4_sigmoid(gv.x),
                                 av.y * q4_sigmoid(gv.y),
                                 av.z * q4_sigmoid(gv.z),
                                 av.w * q4_sigmoid(gv.w));
    out4[a_idx] = q4_hip_pack_f16_4(y);
}

__global__ void __launch_bounds__(256)
q4_mul_sigmoid_f16_scalar_kernel(const float* __restrict__ att,
                                 const float* __restrict__ qg,
                                 __half* __restrict__ out,
                                 int head_dim, int n_head, int rows) {
    constexpr float kHMax = 65504.0f;
    const int t = blockIdx.y;
    const int d_tot = blockIdx.x * 256 + threadIdx.x;
    const int total = n_head * head_dim;
    if (t >= rows || d_tot >= total) return;
    const int h = d_tot / head_dim;
    const int d = d_tot - h * head_dim;
    const size_t a_idx = ((size_t) t * (size_t) n_head + (size_t) h) * (size_t) head_dim + (size_t) d;
    const size_t g_idx = ((size_t) t * (size_t) n_head + (size_t) h) * (size_t) (2 * head_dim) + (size_t) head_dim + (size_t) d;
    const float y = att[a_idx] * q4_sigmoid(qg[g_idx]);
    out[a_idx] = __float2half(fminf(fmaxf(y, -kHMax), kHMax));
}

// Deferred attention residual combine + per-stream RMSNorm -> FP16 gr_xn (n_embd == 2048, hc == 4).
// Does NOT write back the residual (left deferred for next HcCombineMoeF16), reads ao_ ONCE across all 4 streams,
// and packs 2 tokens per 512-thread workgroup so both halves share w_norm in L1.
template <typename ResIn, int kHalves = 2>
__global__ void __launch_bounds__(256 * kHalves)
q4_hip_hc_combine_f16_defer_kernel(const ResIn* __restrict__ res_in,
                                   int r16_stride,
                                   const float* __restrict__ block_out,
                                   const float* __restrict__ prev_inject,
                                   const float* __restrict__ w_norm,
                                   uint16_t* __restrict__ xn_f16,
                                   int gr_xn_stride,
                                   int rows,
                                   float eps) {
    __shared__ float sm_part[kHalves][4][8];
    const int tid = threadIdx.x;
    const int tx = tid & 255;
    const int half = tid >> 8;
    const int t = blockIdx.x * kHalves + half;
    const bool tok_live = (t < rows);

    float4 v0[4];
    float4 v1[4];
    float ss[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    if (tok_live) {
        float gw[4];
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            gw[c] = 2.0f * q4_sigmoid(prev_inject[(size_t) t * 4u + (size_t) c] * 0.25f);
        }
        const float4* bo4 = reinterpret_cast<const float4*>(block_out + (size_t) t * 2048u);
        const float4 b0 = bo4[tx];
        const float4 b1 = bo4[tx + 256];
        const size_t r_tok_stride = std::is_same_v<ResIn, uint16_t>
            ? ((r16_stride > 0) ? (size_t) r16_stride : 8192u)
            : 8192u;
        const ResIn* r_tok = res_in + (size_t) t * r_tok_stride;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const ResIn* r_c = r_tok + (size_t) c * 2048u;
            float4 a0 = q4_hip_load_res4(r_c + tx * 4);
            float4 a1 = q4_hip_load_res4(r_c + (tx + 256) * 4);
            a0.x = fmaf(b0.x, gw[c], a0.x); a0.y = fmaf(b0.y, gw[c], a0.y);
            a0.z = fmaf(b0.z, gw[c], a0.z); a0.w = fmaf(b0.w, gw[c], a0.w);
            a1.x = fmaf(b1.x, gw[c], a1.x); a1.y = fmaf(b1.y, gw[c], a1.y);
            a1.z = fmaf(b1.z, gw[c], a1.z); a1.w = fmaf(b1.w, gw[c], a1.w);
            v0[c] = a0;
            v1[c] = a1;
            ss[c] = fmaf(a0.x, a0.x, fmaf(a0.y, a0.y, fmaf(a0.z, a0.z, fmaf(a0.w, a0.w, ss[c]))));
            ss[c] = fmaf(a1.x, a1.x, fmaf(a1.y, a1.y, fmaf(a1.z, a1.z, fmaf(a1.w, a1.w, ss[c]))));
        }
    }

    const int lane = tx & 31;
    const int wave = tx >> 5;
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        const float ws = warp_sum(ss[c]);
        if (lane == 0) sm_part[half][c][wave] = ws;
    }
    __syncthreads();

    if (tok_live) {
        const size_t xn_tok_stride = (gr_xn_stride > 0) ? (size_t) gr_xn_stride : 8192u;
        uint16_t* xn_tok = xn_f16 + (size_t) t * xn_tok_stride;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            float tot = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) tot += sm_part[half][c][w];
            const float inv = rsqrtf(tot / 2048.0f + eps);
            const float4* wn4 = reinterpret_cast<const float4*>(w_norm + (size_t) c * 2048u);
            const float4 w0 = __ldg(wn4 + tx);
            const float4 w1 = __ldg(wn4 + tx + 256);
            const float4 x0 = make_float4(v0[c].x * inv * w0.x, v0[c].y * inv * w0.y,
                                          v0[c].z * inv * w0.z, v0[c].w * inv * w0.w);
            const float4 x1 = make_float4(v1[c].x * inv * w1.x, v1[c].y * inv * w1.y,
                                          v1[c].z * inv * w1.z, v1[c].w * inv * w1.w);
            uint2* xh4 = reinterpret_cast<uint2*>(xn_tok + (size_t) c * 2048u);
            xh4[tx] = q4_hip_pack_f16_4(x0);
            xh4[tx + 256] = q4_hip_pack_f16_4(x1);
        }
    }
}

// Fused MoE FP16 combine + gated shared expert + optional deferred prior (attention) residual + MoE residual update
// -> BF16 or FP32 residual + optional next-layer per-stream RMSNorm -> FP16 gr_xn (n_embd == 2048, hc == 4).
template <bool kNormalize, bool kPrior, typename ResIn, typename ResOut, int kHalves>
__global__ void __launch_bounds__(256 * kHalves)
q4_hip_hc_combine_moe_f16_kernel(const ResIn* __restrict__ res_in,
                                 int r16_in_stride,
                                 ResOut* __restrict__ res_out,
                                 int r16_out_stride,
                                 const float* __restrict__ prior_out,
                                 const float* __restrict__ prior_inject,
                                 const uint2* __restrict__ dx_f16,
                                 const float* __restrict__ weights,
                                 const float* __restrict__ sh_out,
                                 const uint16_t* __restrict__ sh_out_npu_tiled,
                                 const float* __restrict__ sh_gate,
                                 const float* __restrict__ moe_inject,
                                 const float* __restrict__ w_norm,
                                 uint16_t* __restrict__ xn_f16,
                                 int gr_xn_stride,
                                 int n_used,
                                 int rows,
                                 float eps) {
    __shared__ float sm_part[kNormalize ? kHalves : 1][kNormalize ? 4 : 1][kNormalize ? 8 : 1];
    const int tid = threadIdx.x;
    const int tx = tid & 255;
    const int half = (kHalves > 1) ? (tid >> 8) : 0;
    const int t = blockIdx.x * kHalves + half;
    const bool tok_live = (t < rows);

    float4 v[kNormalize ? 4 : 1][kNormalize ? 2 : 1];
    float ss[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    if (tok_live) {
        float mw[4];
        float pw[4];
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            mw[c] = 2.0f * q4_sigmoid(moe_inject[(size_t) t * 4u + (size_t) c] * 0.25f);
            if constexpr (kPrior) {
                pw[c] = 2.0f * q4_sigmoid(prior_inject[(size_t) t * 4u + (size_t) c] * 0.25f);
            }
        }
        const float g_sh = q4_sigmoid(sh_gate[t]);
        const float* wt_row = weights + (size_t) t * (size_t) n_used;
        float wt8[8];
        if (n_used == 8) {
#pragma unroll
            for (int k = 0; k < 8; ++k) wt8[k] = wt_row[k];
        }

        const size_t r_in_stride = std::is_same_v<ResIn, uint16_t>
            ? ((r16_in_stride > 0) ? (size_t) r16_in_stride : 8192u)
            : 8192u;
        const size_t r_out_stride = std::is_same_v<ResOut, uint16_t>
            ? ((r16_out_stride > 0) ? (size_t) r16_out_stride : 8192u)
            : 8192u;
        const ResIn* r_src_tok = res_in + (size_t) t * r_in_stride;
        ResOut* r_dst_tok = res_out + (size_t) t * r_out_stride;
        const float4* prior4 = kPrior ? reinterpret_cast<const float4*>(prior_out + (size_t) t * 2048u) : nullptr;
        const float4* sh4 = (sh_out_npu_tiled == nullptr)
            ? reinterpret_cast<const float4*>(sh_out + (size_t) t * 2048u) : nullptr;
        const uint2* dx_tok = dx_f16 + (size_t) t * (size_t) n_used * 512u;

#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int i4 = tx + j * 256;
            const int e = i4 * 4;

            // Pre-issue residual stream loads before the expert reduction to hide latency.
            float4 r_cur[4];
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                r_cur[c] = q4_hip_load_res4(r_src_tok + (size_t) c * 2048u + (size_t) e);
            }
            float4 pr = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if constexpr (kPrior) {
                pr = prior4[i4];
            }
            const float4 sh =
#if defined(__HIP_DEVICE_COMPILE__) && defined(STRATA_POLY_HIP_F16_WMMA) && defined(__linux__)
                (sh_out_npu_tiled != nullptr) ? npu_xdna_load_bf16_4(sh_out_npu_tiled, t, e) : sh4[i4];
#else
                sh4[i4];
#endif

            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            const uint2* dx_col = dx_tok + i4;
            if (n_used == 8) {
#pragma unroll
                for (int blk = 0; blk < 2; ++blk) {
                    const int k0 = blk * 4;
                    uint2 dv[4];
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        dv[q] = dx_col[(size_t) (k0 + q) * 512u];
                    }
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const float wk = wt8[k0 + q];
                        const float2 f0 = __half22float2(__builtin_bit_cast(__half2, dv[q].x));
                        const float2 f1 = __half22float2(__builtin_bit_cast(__half2, dv[q].y));
                        a0 = fmaf(wk, f0.x, a0);
                        a1 = fmaf(wk, f0.y, a1);
                        a2 = fmaf(wk, f1.x, a2);
                        a3 = fmaf(wk, f1.y, a3);
                    }
                }
            } else {
                for (int k = 0; k < n_used; ++k) {
                    const float wk = wt_row[k];
                    const uint2 dv = dx_col[(size_t) k * 512u];
                    const float2 f0 = __half22float2(__builtin_bit_cast(__half2, dv.x));
                    const float2 f1 = __half22float2(__builtin_bit_cast(__half2, dv.y));
                    a0 = fmaf(wk, f0.x, a0);
                    a1 = fmaf(wk, f0.y, a1);
                    a2 = fmaf(wk, f1.x, a2);
                    a3 = fmaf(wk, f1.y, a3);
                }
            }
            const float4 moe = make_float4(sh.x * g_sh + a0, sh.y * g_sh + a1,
                                           sh.z * g_sh + a2, sh.w * g_sh + a3);

#pragma unroll
            for (int c = 0; c < 4; ++c) {
                float4 rv = r_cur[c];
                if constexpr (kPrior) {
                    rv.x = fmaf(pr.x, pw[c], rv.x);
                    rv.y = fmaf(pr.y, pw[c], rv.y);
                    rv.z = fmaf(pr.z, pw[c], rv.z);
                    rv.w = fmaf(pr.w, pw[c], rv.w);
                }
                rv.x = fmaf(moe.x, mw[c], rv.x);
                rv.y = fmaf(moe.y, mw[c], rv.y);
                rv.z = fmaf(moe.z, mw[c], rv.z);
                rv.w = fmaf(moe.w, mw[c], rv.w);
                q4_hip_store_res4<kNormalize>(r_dst_tok + (size_t) c * 2048u + (size_t) e, rv);
                if constexpr (kNormalize) {
                    v[c][j] = rv;
                    ss[c] = fmaf(rv.x, rv.x, fmaf(rv.y, rv.y, fmaf(rv.z, rv.z, fmaf(rv.w, rv.w, ss[c]))));
                }
            }
        }
    }

    if constexpr (!kNormalize) {
        return;
    }

    const int lane = tx & 31;
    const int wave = tx >> 5;
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        const float ws = warp_sum(ss[c]);
        if (lane == 0) sm_part[half][c][wave] = ws;
    }
    __syncthreads();

    if (tok_live) {
        const size_t xn_tok_stride = (gr_xn_stride > 0) ? (size_t) gr_xn_stride : 8192u;
        uint16_t* xn_tok = xn_f16 + (size_t) t * xn_tok_stride;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            float tot = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) tot += sm_part[half][c][w];
            const float inv = rsqrtf(tot / 2048.0f + eps);
            const float4* wn4 = reinterpret_cast<const float4*>(w_norm + (size_t) c * 2048u);
            const float4 w0 = __ldg(wn4 + tx);
            const float4 w1 = __ldg(wn4 + tx + 256);
            const float4 x0 = make_float4(v[c][0].x * inv * w0.x, v[c][0].y * inv * w0.y,
                                          v[c][0].z * inv * w0.z, v[c][0].w * inv * w0.w);
            const float4 x1 = make_float4(v[c][1].x * inv * w1.x, v[c][1].y * inv * w1.y,
                                          v[c][1].z * inv * w1.z, v[c][1].w * inv * w1.w);
            uint2* xh4 = reinterpret_cast<uint2*>(xn_tok + (size_t) c * 2048u);
            xh4[tx] = q4_hip_pack_f16_4(x0);
            xh4[tx + 256] = q4_hip_pack_f16_4(x1);
        }
    }
}

__global__ void __launch_bounds__(256)
q4_hip_expand_res16_kernel(const uint16_t* __restrict__ src16,
                           float* __restrict__ dst32,
                           int n_embd, int hc, int rows, int r16_stride) {
    const int b = blockIdx.x;
    const int t = b / hc;
    const int c = b - t * hc;
    if (t >= rows) return;
    const size_t s_tok_stride = (r16_stride > 0) ? (size_t) r16_stride : (size_t) hc * (size_t) n_embd;
    const uint16_t* s_row = src16 + (size_t) t * s_tok_stride + (size_t) c * (size_t) n_embd;
    float* d_row = dst32 + ((size_t) t * (size_t) hc + (size_t) c) * (size_t) n_embd;
    const int n4 = n_embd >> 2;
    for (int i = threadIdx.x; i < n4; i += 256) {
        *reinterpret_cast<float4*>(d_row + i * 4) = q4_hip_load_res4(s_row + i * 4);
    }
}

}  // namespace

void q4_swiglu_clamp_f16(const float* gate, const float* up, void* out_f16, int n, float limit, void* stream) {
    if (n <= 0) return;
    const bool vec4 = ((n & 3) == 0) &&
                      ((reinterpret_cast<uintptr_t>(gate) & 15u) == 0u) &&
                      ((reinterpret_cast<uintptr_t>(up) & 15u) == 0u) &&
                      ((reinterpret_cast<uintptr_t>(out_f16) & 7u) == 0u);
    if (vec4) {
        const int n4 = n >> 2;
        q4_swiglu_clamp_f16_vec4_kernel<<<grid_div((size_t) n4, 256), 256, 0, cs(stream)>>>(
            reinterpret_cast<const float4*>(gate), reinterpret_cast<const float4*>(up),
            reinterpret_cast<uint2*>(out_f16), n4, limit);
    } else {
        q4_swiglu_clamp_f16_scalar_kernel<<<grid_div((size_t) n, 256), 256, 0, cs(stream)>>>(
            gate, up, static_cast<__half*>(out_f16), n, limit);
    }
    launched("q4_swiglu_clamp_f16");
}

void q4_mul_sigmoid_f16(const float* att, const float* qg, void* out_f16,
                        int head_dim, int n_head, int rows, void* stream) {
    if (rows <= 0 || head_dim <= 0 || n_head <= 0) return;
    const bool vec4 = ((head_dim & 3) == 0) &&
                      ((reinterpret_cast<uintptr_t>(att) & 15u) == 0u) &&
                      ((reinterpret_cast<uintptr_t>(qg) & 15u) == 0u) &&
                      ((reinterpret_cast<uintptr_t>(out_f16) & 7u) == 0u);
    const size_t row_elems = (size_t) n_head * (size_t) head_dim;
    for (int t0 = 0; t0 < rows; t0 += 65535) {
        const int chunk = std::min(65535, rows - t0);
        const float* att_c = att + (size_t) t0 * row_elems;
        const float* qg_c = qg + (size_t) t0 * (2u * row_elems);
        uint16_t* out_c = static_cast<uint16_t*>(out_f16) + (size_t) t0 * row_elems;
        if (vec4) {
            const int hd4 = head_dim >> 2;
            const int total4 = n_head * hd4;
            q4_mul_sigmoid_f16_vec4_kernel<<<dim3(grid_div((size_t) total4, 256), (unsigned) chunk), 256, 0, cs(stream)>>>(
                reinterpret_cast<const float4*>(att_c), reinterpret_cast<const float4*>(qg_c),
                reinterpret_cast<uint2*>(out_c), hd4, n_head, chunk);
        } else {
            const int total = n_head * head_dim;
            q4_mul_sigmoid_f16_scalar_kernel<<<dim3(grid_div((size_t) total, 256), (unsigned) chunk), 256, 0, cs(stream)>>>(
                att_c, qg_c, reinterpret_cast<__half*>(out_c), head_dim, n_head, chunk);
        }
        launched("q4_mul_sigmoid_f16");
    }
}

void q4_hip_hc_combine_f16_defer(const void* res_in, bool res_in_bf16, int r16_stride,
                                 const float* block_out, const float* prev_inject,
                                 const float* w_norm, void* xn_f16, int gr_xn_stride,
                                 int n_embd, int hc, int rows, float eps, void* stream) {
    if (rows <= 0) return;
    if (n_embd != 2048 || hc != 4 || !res_in || !block_out || !prev_inject || !w_norm || !xn_f16)
        throw std::invalid_argument("q4_hip_hc_combine_f16_defer: requires n_embd==2048, hc==4 and non-null pointers");
    if ((res_in_bf16 ? ((reinterpret_cast<uintptr_t>(res_in) & 7u) != 0u)
                     : ((reinterpret_cast<uintptr_t>(res_in) & 15u) != 0u)) ||
        ((reinterpret_cast<uintptr_t>(block_out) & 15u) != 0u) ||
        ((reinterpret_cast<uintptr_t>(w_norm) & 15u) != 0u) ||
        ((reinterpret_cast<uintptr_t>(xn_f16) & 7u) != 0u)) {
        throw std::invalid_argument("q4_hip_hc_combine_f16_defer: misaligned pointer");
    }
    if (res_in_bf16 && r16_stride != 0 && (r16_stride < 8192 || (r16_stride & 7) != 0))
        throw std::invalid_argument("q4_hip_hc_combine_f16_defer: invalid r16_stride");
    if (gr_xn_stride != 0 && (gr_xn_stride < 8192 || (gr_xn_stride & 7) != 0))
        throw std::invalid_argument("q4_hip_hc_combine_f16_defer: invalid gr_xn_stride");
    constexpr int kHalves = 2;
    const dim3 grid((unsigned) ((rows + kHalves - 1) / kHalves));
    const dim3 block(256 * kHalves);
    if (res_in_bf16) {
        q4_hip_hc_combine_f16_defer_kernel<uint16_t, kHalves><<<grid, block, 0, cs(stream)>>>(
            static_cast<const uint16_t*>(res_in), r16_stride, block_out, prev_inject, w_norm,
            static_cast<uint16_t*>(xn_f16), gr_xn_stride, rows, eps);
    } else {
        q4_hip_hc_combine_f16_defer_kernel<float, kHalves><<<grid, block, 0, cs(stream)>>>(
            static_cast<const float*>(res_in), 0, block_out, prev_inject, w_norm,
            static_cast<uint16_t*>(xn_f16), gr_xn_stride, rows, eps);
    }
    launched("q4_hip_hc_combine_f16_defer");
}

void q4_hip_hc_combine_moe_f16(const void* res_in, bool res_in_bf16, int r16_in_stride,
                               void* res_out, bool res_out_bf16, int r16_out_stride,
                               const float* prior_out, const float* prior_inject,
                               const void* dx_f16, const float* weights,
                               const float* sh_out, const float* sh_gate,
                               const float* moe_inject,
                               const float* w_norm, void* xn_f16, int gr_xn_stride,
                               int n_embd, int n_used, int hc, int rows, float eps, void* stream,
                               const uint16_t* sh_out_npu_tiled) {
    if (rows <= 0) return;
    const bool norm = (w_norm != nullptr && xn_f16 != nullptr);
    const bool prior = (prior_out != nullptr && prior_inject != nullptr);
    if (n_embd != 2048 || hc != 4 || n_used <= 0 || !res_in || !res_out || !dx_f16 || !weights ||
        (!sh_out && !sh_out_npu_tiled) || !sh_gate || !moe_inject) {
        throw std::invalid_argument("q4_hip_hc_combine_moe_f16: invalid args");
    }
    if ((res_in_bf16 ? ((reinterpret_cast<uintptr_t>(res_in) & 7u) != 0u)
                     : ((reinterpret_cast<uintptr_t>(res_in) & 15u) != 0u)) ||
        (res_out_bf16 ? ((reinterpret_cast<uintptr_t>(res_out) & 7u) != 0u)
                      : ((reinterpret_cast<uintptr_t>(res_out) & 15u) != 0u)) ||
        (prior && ((reinterpret_cast<uintptr_t>(prior_out) & 15u) != 0u)) ||
        ((reinterpret_cast<uintptr_t>(dx_f16) & 7u) != 0u) ||
        (!sh_out_npu_tiled && ((reinterpret_cast<uintptr_t>(sh_out) & 15u) != 0u)) ||
        (norm && (((reinterpret_cast<uintptr_t>(w_norm) & 15u) != 0u) ||
                  ((reinterpret_cast<uintptr_t>(xn_f16) & 7u) != 0u)))) {
        throw std::invalid_argument("q4_hip_hc_combine_moe_f16: misaligned pointer");
    }
    if (res_in_bf16 && r16_in_stride != 0 && (r16_in_stride < 8192 || (r16_in_stride & 7) != 0))
        throw std::invalid_argument("q4_hip_hc_combine_moe_f16: invalid r16_in_stride");
    if (res_out_bf16 && r16_out_stride != 0 && (r16_out_stride < 8192 || (r16_out_stride & 7) != 0))
        throw std::invalid_argument("q4_hip_hc_combine_moe_f16: invalid r16_out_stride");
    if (norm && gr_xn_stride != 0 && (gr_xn_stride < 8192 || (gr_xn_stride & 7) != 0))
        throw std::invalid_argument("q4_hip_hc_combine_moe_f16: invalid gr_xn_stride");

    auto dispatch = [&]<bool kNorm, bool kPr, typename InT, typename OutT>() {
        constexpr int kH = kNorm ? 2 : 1;
        const dim3 grid((unsigned) ((rows + kH - 1) / kH));
        const dim3 block(256 * kH);
        q4_hip_hc_combine_moe_f16_kernel<kNorm, kPr, InT, OutT, kH><<<grid, block, 0, cs(stream)>>>(
            static_cast<const InT*>(res_in), r16_in_stride,
            static_cast<OutT*>(res_out), r16_out_stride,
            prior_out, prior_inject,
            reinterpret_cast<const uint2*>(dx_f16), weights,
            sh_out, sh_out_npu_tiled, sh_gate, moe_inject,
            w_norm, static_cast<uint16_t*>(xn_f16), gr_xn_stride,
            n_used, rows, eps);
    };
    auto dispatch_io = [&]<bool kNorm, bool kPr>() {
        if (res_in_bf16) {
            if (res_out_bf16) dispatch.template operator()<kNorm, kPr, uint16_t, uint16_t>();
            else dispatch.template operator()<kNorm, kPr, uint16_t, float>();
        } else {
            if (res_out_bf16) dispatch.template operator()<kNorm, kPr, float, uint16_t>();
            else dispatch.template operator()<kNorm, kPr, float, float>();
        }
    };
    if (norm) {
        if (prior) dispatch_io.template operator()<true, true>();
        else dispatch_io.template operator()<true, false>();
    } else {
        if (prior) dispatch_io.template operator()<false, true>();
        else dispatch_io.template operator()<false, false>();
    }
    launched("q4_hip_hc_combine_moe_f16");
}

void q4_hip_expand_res16(const uint16_t* src16, float* dst32,
                         int n_embd, int hc, int rows, int r16_stride, void* stream) {
    if (rows <= 0) return;
    if ((n_embd & 3) != 0 || !src16 || !dst32 ||
        ((reinterpret_cast<uintptr_t>(src16) & 7u) != 0u) ||
        ((reinterpret_cast<uintptr_t>(dst32) & 15u) != 0u)) {
        throw std::invalid_argument("q4_hip_expand_res16: requires n_embd % 4 == 0 and aligned pointers");
    }
    if (r16_stride != 0 && (r16_stride < hc * n_embd || (r16_stride & 7) != 0))
        throw std::invalid_argument("q4_hip_expand_res16: invalid r16_stride");
    q4_hip_expand_res16_kernel<<<dim3(rows * hc), dim3(256), 0, cs(stream)>>>(
        src16, dst32, n_embd, hc, rows, r16_stride);
    launched("q4_hip_expand_res16");
}

// Fused 1-launch HIP Wave32 BF16 Router (256 rows) + SharedExpert Gate (1 row) + GL2-coherent last-CTA
// 0-barrier Softmax + Top-K. Eliminates separate route_256_softmax launch (40 launches/tok + 40 launch gaps).
template <int MAX_R>
__global__ void __launch_bounds__(128)
q4_hip_router_bf16_shgate_route_kernel(const uint16_t* __restrict__ w_gate,
                                       const uint16_t* __restrict__ w_sh,
                                       const float* __restrict__ x,
                                       float* __restrict__ rl,
                                       float* __restrict__ sg,
                                       int32_t* __restrict__ ids,
                                       float* __restrict__ w_out,
                                       unsigned* __restrict__ done_cnt,
                                       PolyMoeGroups* __restrict__ grp_out,
                                       int n_in, int n_used, int rows) {
    const int tid = (int) threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int blk = (int) blockIdx.x;
    const bool is_sh = (blk == 64);
    if (is_sh && wave > 0) return;

    const int o = is_sh ? 0 : (blk * 4 + wave);
    const uint16_t* wr = (is_sh ? w_sh : (w_gate + (size_t) o * (size_t) n_in));
    const uint4* w8 = reinterpret_cast<const uint4*>(wr);
    const float4* x4 = reinterpret_cast<const float4*>(x);
    const int n8 = n_in >> 3;
    const int stride4 = n_in >> 2;
    const bool pow2 = (n8 >= 128) && ((n8 & (n8 - 1)) == 0);
    const int mask = pow2 ? (n8 - 1) : 0;
    const int rot = pow2 ? (((blk + wave) * 32) & mask) : 0;

    float acc[MAX_R];
#pragma unroll
    for (int t = 0; t < MAX_R; ++t) acc[t] = 0.0f;

#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__)
    __builtin_amdgcn_s_setprio(3);
#endif
    int i = lane;
    for (; i + 96 < n8; i += 128) {
        const int i0 = pow2 ? ((i + 0 + rot) & mask) : (i + 0);
        const int i1 = pow2 ? ((i + 32 + rot) & mask) : (i + 32);
        const int i2 = pow2 ? ((i + 64 + rot) & mask) : (i + 64);
        const int i3 = pow2 ? ((i + 96 + rot) & mask) : (i + 96);
        const uint4 w0 = __ldg(w8 + i0);
        const uint4 w1 = __ldg(w8 + i1);
        const uint4 w2 = __ldg(w8 + i2);
        const uint4 w3 = __ldg(w8 + i3);
        const float a0 = __uint_as_float(w0.x << 16), a1 = __uint_as_float(w0.x & 0xFFFF0000u);
        const float a2 = __uint_as_float(w0.y << 16), a3 = __uint_as_float(w0.y & 0xFFFF0000u);
        const float a4 = __uint_as_float(w0.z << 16), a5 = __uint_as_float(w0.z & 0xFFFF0000u);
        const float a6 = __uint_as_float(w0.w << 16), a7 = __uint_as_float(w0.w & 0xFFFF0000u);
        const float b0 = __uint_as_float(w1.x << 16), b1 = __uint_as_float(w1.x & 0xFFFF0000u);
        const float b2 = __uint_as_float(w1.y << 16), b3 = __uint_as_float(w1.y & 0xFFFF0000u);
        const float b4 = __uint_as_float(w1.z << 16), b5 = __uint_as_float(w1.z & 0xFFFF0000u);
        const float b6 = __uint_as_float(w1.w << 16), b7 = __uint_as_float(w1.w & 0xFFFF0000u);
        const float c0 = __uint_as_float(w2.x << 16), c1 = __uint_as_float(w2.x & 0xFFFF0000u);
        const float c2 = __uint_as_float(w2.y << 16), c3 = __uint_as_float(w2.y & 0xFFFF0000u);
        const float c4 = __uint_as_float(w2.z << 16), c5 = __uint_as_float(w2.z & 0xFFFF0000u);
        const float c6 = __uint_as_float(w2.w << 16), c7 = __uint_as_float(w2.w & 0xFFFF0000u);
        const float d0 = __uint_as_float(w3.x << 16), d1 = __uint_as_float(w3.x & 0xFFFF0000u);
        const float d2 = __uint_as_float(w3.y << 16), d3 = __uint_as_float(w3.y & 0xFFFF0000u);
        const float d4 = __uint_as_float(w3.z << 16), d5 = __uint_as_float(w3.z & 0xFFFF0000u);
        const float d6 = __uint_as_float(w3.w << 16), d7 = __uint_as_float(w3.w & 0xFFFF0000u);
#pragma unroll
        for (int t = 0; t < MAX_R; ++t) {
            if (t < rows) {
                const float4* xt = x4 + (size_t) t * (size_t) stride4;
                const float4 xa0 = xt[2 * i0 + 0], xa1 = xt[2 * i0 + 1];
                const float4 xb0 = xt[2 * i1 + 0], xb1 = xt[2 * i1 + 1];
                const float4 xc0 = xt[2 * i2 + 0], xc1 = xt[2 * i2 + 1];
                const float4 xd0 = xt[2 * i3 + 0], xd1 = xt[2 * i3 + 1];
                float s0 = acc[t], s1 = 0.0f;
                s0 = fmaf(a0, xa0.x, s0); s1 = fmaf(a1, xa0.y, s1); s0 = fmaf(a2, xa0.z, s0); s1 = fmaf(a3, xa0.w, s1);
                s0 = fmaf(a4, xa1.x, s0); s1 = fmaf(a5, xa1.y, s1); s0 = fmaf(a6, xa1.z, s0); s1 = fmaf(a7, xa1.w, s1);
                s0 = fmaf(b0, xb0.x, s0); s1 = fmaf(b1, xb0.y, s1); s0 = fmaf(b2, xb0.z, s0); s1 = fmaf(b3, xb0.w, s1);
                s0 = fmaf(b4, xb1.x, s0); s1 = fmaf(b5, xb1.y, s1); s0 = fmaf(b6, xb1.z, s0); s1 = fmaf(b7, xb1.w, s1);
                s0 = fmaf(c0, xc0.x, s0); s1 = fmaf(c1, xc0.y, s1); s0 = fmaf(c2, xc0.z, s0); s1 = fmaf(c3, xc0.w, s1);
                s0 = fmaf(c4, xc1.x, s0); s1 = fmaf(c5, xc1.y, s1); s0 = fmaf(c6, xc1.z, s0); s1 = fmaf(c7, xc1.w, s1);
                s0 = fmaf(d0, xd0.x, s0); s1 = fmaf(d1, xd0.y, s1); s0 = fmaf(d2, xd0.z, s0); s1 = fmaf(d3, xd0.w, s1);
                s0 = fmaf(d4, xd1.x, s0); s1 = fmaf(d5, xd1.y, s1); s0 = fmaf(d6, xd1.z, s0); s1 = fmaf(d7, xd1.w, s1);
                acc[t] = s0 + s1;
            }
        }
    }
    for (; i < n8; i += 32) {
        const int i0 = pow2 ? ((i + rot) & mask) : i;
        const uint4 wa = __ldg(w8 + i0);
        const float a0 = __uint_as_float(wa.x << 16), a1 = __uint_as_float(wa.x & 0xFFFF0000u);
        const float a2 = __uint_as_float(wa.y << 16), a3 = __uint_as_float(wa.y & 0xFFFF0000u);
        const float a4 = __uint_as_float(wa.z << 16), a5 = __uint_as_float(wa.z & 0xFFFF0000u);
        const float a6 = __uint_as_float(wa.w << 16), a7 = __uint_as_float(wa.w & 0xFFFF0000u);
#pragma unroll
        for (int t = 0; t < MAX_R; ++t) {
            if (t < rows) {
                const float4* xt = x4 + (size_t) t * (size_t) stride4;
                const float4 xa0 = xt[2 * i0 + 0], xa1 = xt[2 * i0 + 1];
                float s = acc[t];
                s = fmaf(a0, xa0.x, s); s = fmaf(a1, xa0.y, s); s = fmaf(a2, xa0.z, s); s = fmaf(a3, xa0.w, s);
                s = fmaf(a4, xa1.x, s); s = fmaf(a5, xa1.y, s); s = fmaf(a6, xa1.z, s); s = fmaf(a7, xa1.w, s);
                acc[t] = s;
            }
        }
    }
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__)
    __builtin_amdgcn_s_setprio(0);
#endif

#pragma unroll
    for (int t = 0; t < MAX_R; ++t) {
        if (t < rows) {
            const float v = warp_sum(acc[t]);
            if (lane == 0) {
                if (is_sh) {
                    sg[t] = v;
                } else {
                    __hip_atomic_store(&rl[(size_t) t * 256u + (size_t) o], v, __ATOMIC_RELAXED,
                                       __HIP_MEMORY_SCOPE_AGENT);
                }
            }
        }
    }
    if (is_sh) return;

    __shared__ int s_last;
    __syncthreads();
    if (tid == 0) {
        const unsigned old = __hip_atomic_fetch_add(done_cnt, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        if (old == 63u) {
            __hip_atomic_store(done_cnt, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            s_last = 1;
        } else {
            s_last = 0;
        }
    }
    __syncthreads();
    if (!s_last) return;

    // Winning 64th CTA: 4 waves run 0-barrier Wave32 softmax + Top-K across all rows directly from GL2!
    __shared__ int32_t s_se[64];
    for (int t = wave; t < rows; t += 4) {
        float* lg = rl + (size_t) t * 256u;
        float raw[8];
        float mx = -INFINITY;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            raw[k] = __hip_atomic_load(&lg[lane + (k << 5)], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            mx = fmaxf(mx, raw[k]);
        }
#pragma unroll
        for (int s = 16; s > 0; s >>= 1) mx = fmaxf(mx, q4_xor_lane_f(mx, s));

        float e[8];
        float sm = 0.0f;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            e[k] = expf(raw[k] - mx);
            sm += e[k];
        }
        const float tot = warp_sum(sm);
        const float inv = 1.0f / tot;
        float pick[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float p = e[k] * inv;
            pick[k] = (p > -INFINITY) ? p : -FLT_MAX;
        }

        float sum = 0.0f;
        float my_w = 0.0f;
        int my_id = 0;
        for (int j = 0; j < n_used; ++j) {
            float bv = pick[0];
            int bi = lane;
#pragma unroll
            for (int k = 1; k < 8; ++k) {
                const float vk = pick[k];
                const int ik = lane + (k << 5);
                if (vk > bv || (vk == bv && ik < bi)) {
                    bv = vk;
                    bi = ik;
                }
            }
#pragma unroll
            for (int s = 16; s > 0; s >>= 1) {
                const float ov = q4_xor_lane_f(bv, s);
                const int oi = q4_xor_lane_i(bi, s);
                if (ov > bv || (ov == bv && oi < bi)) {
                    bv = ov;
                    bi = oi;
                }
            }
            const int at = (bi >= 0 && bi < 256) ? bi : j;
            const float pw = (bv >= 0.0f && isfinite(bv)) ? bv : 0.0f;
            if ((at & 31) == lane) {
                const int slot = at >> 5;
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    if (k == slot) pick[k] = -INFINITY;
                }
            }
            sum += pw;
            if (lane == j) {
                my_w = pw;
                my_id = at;
            }
        }
        if (lane < n_used) {
            const float v = my_w / fmaxf(sum, 6.103515625e-5f);
            const int slot = t * n_used + lane;
            ids[slot] = my_id;
            w_out[slot] = v;
            if constexpr (MAX_R > 1) {
                if (grp_out != nullptr && slot < 64) s_se[slot] = my_id;
            }
        }
    }
    if constexpr (MAX_R > 1) {
        const int count = rows * n_used;
        if (grp_out != nullptr && rows > 1 && count <= 64) {
            __shared__ uint32_t s_mask[2];
            __shared__ uint16_t s_grp[64];
            __shared__ uint16_t s_cnt[64];
            __shared__ uint16_t s_base[64];
            __syncthreads();
            int prev = 0, lead = tid, is_lead = 0;
            const int32_t ex = (tid < count) ? s_se[tid] : -1;
            if (tid < count) {
                for (int k = 0; k < tid; ++k) {
                    if (s_se[k] == ex) {
                        if (prev == 0) lead = k;
                        ++prev;
                    }
                }
                if (prev == 0) {
                    is_lead = 1;
                    lead = tid;
                }
            }
            const uint32_t wm = __ballot_sync(0xffffffffu, is_lead != 0);
            if (wave < 2 && lane == 0) s_mask[wave] = wm;
            __syncthreads();
            const int ng = __popc(s_mask[0]) + __popc(s_mask[1]);
            if (tid == 0) grp_out->n_groups = ng;
            if (is_lead) {
                const uint32_t below = (lane == 0) ? 0u : ((1u << lane) - 1u);
                const int g = (wave == 0 ? 0 : __popc(s_mask[0])) + __popc(s_mask[wave] & below);
                s_grp[tid] = static_cast<uint16_t>(g);
                int cnt = 1;
                for (int k = tid + 1; k < count; ++k) {
                    if (s_se[k] == ex) ++cnt;
                }
                grp_out->grp_expert[g] = ex;
                s_cnt[g] = static_cast<uint16_t>(cnt);
            }
            __syncthreads();
            if (tid == 0) {
                uint16_t acc_g = 0;
                for (int g = 0; g < ng; ++g) {
                    grp_out->grp_start[g] = acc_g;
                    s_base[g] = acc_g;
                    acc_g = static_cast<uint16_t>(acc_g + s_cnt[g]);
                }
                grp_out->grp_start[ng] = acc_g;
            }
            __syncthreads();
            if (tid < count) {
                const int g = static_cast<int>(s_grp[lead]);
                const int pos = static_cast<int>(s_base[g]) + prev;
                grp_out->ent_slot[pos] = static_cast<uint16_t>(tid);
                grp_out->ent_tok[pos] = static_cast<uint16_t>(tid / n_used);
            }
        }
    }
}

bool q4_hip_router_bf16_shgate_route(const void* w_gate, const void* w_sh, const float* x,
                                     float* rl, float* sg, int32_t* ids, float* w_out,
                                     unsigned* done_cnt, int n_in, int n_used, int rows, void* stream,
                                     void* grp_out) {
    if (!q4_hip_is_wave32() || !w_gate || !w_sh || !x || !rl || !sg || !ids || !w_out || !done_cnt) return false;
    if (rows < 1 || rows > 8 || n_used < 1 || n_used > 16 || n_in < 256 || (n_in & 31) != 0) return false;
    if (((reinterpret_cast<uintptr_t>(w_gate) & 15u) != 0u) ||
        ((reinterpret_cast<uintptr_t>(w_sh) & 15u) != 0u) ||
        ((reinterpret_cast<uintptr_t>(x) & 15u) != 0u)) {
        return false;
    }
    const auto* wg = static_cast<const uint16_t*>(w_gate);
    const auto* ws = static_cast<const uint16_t*>(w_sh);
    auto* grp = static_cast<PolyMoeGroups*>(grp_out);
    if (rows == 1)
        q4_hip_router_bf16_shgate_route_kernel<1><<<dim3(65), dim3(128), 0, cs(stream)>>>(
            wg, ws, x, rl, sg, ids, w_out, done_cnt, nullptr, n_in, n_used, 1);
    else if (rows == 2)
        q4_hip_router_bf16_shgate_route_kernel<2><<<dim3(65), dim3(128), 0, cs(stream)>>>(
            wg, ws, x, rl, sg, ids, w_out, done_cnt, grp, n_in, n_used, 2);
    else if (rows <= 4)
        q4_hip_router_bf16_shgate_route_kernel<4><<<dim3(65), dim3(128), 0, cs(stream)>>>(
            wg, ws, x, rl, sg, ids, w_out, done_cnt, grp, n_in, n_used, rows);
    else
        q4_hip_router_bf16_shgate_route_kernel<8><<<dim3(65), dim3(128), 0, cs(stream)>>>(
            wg, ws, x, rl, sg, ids, w_out, done_cnt, grp, n_in, n_used, rows);
    launched("q4_hip_router_bf16_shgate_route");
    return true;
}

// ---- 1-Launch Cooperative HIP Wave32 Fused HC Mixer (80 CTAs x 128 threads, n_embd=2048, hc=4, hc_lr=256, Q8_0) ----
// Eliminates 160 launches/tok (240 -> 80) and fixes the 64-CTA 80% tail ceiling on 40-CU Strix Halo:
//   Phase 1: CTAs 0..4*rows-1 run Combine (none / block_out / MoE) + RMSNorm + write gr_xn & gr_xq (Q8_1).
//   Phase 2: 80 CTAs = 4 streams x 20 CTAs/stream; each CTA stages 1 stream (64 Q8_1 blocks) in LDS once and runs
//            13 exact rows of hc_down(+inject) (1040/80 = 13.000 exact balance!), writing part[t][r][s].
//   Phase 3: All 80 CTAs reduce part -> SiLU(/4) -> LDS lo_xq (288 B/tok), then stream 25-26 cols/CTA of hc_up
//            (98.5% CU balance!), apply sigmoid gate against gr_xn, and write mixed[t, d].
//   Phase 4 (if QUANT): CTAs 0..63 quantize mixed[t, d] -> out_xq (Q8_1).
//   Self-reset: 80th exiting CTA clears sync_st[0..3] = 0 via AGENT-scope ACQ_REL atomic.

static int q4_hip_cu_count() noexcept {
    static const int cus = []() {
        int dev = 0;
        if (cudaGetDevice(&dev) != cudaSuccess || dev < 0) {
            (void) cudaGetLastError();
            return 0;
        }
        cudaDeviceProp p{};
        if (cudaGetDeviceProperties(&p, dev) != cudaSuccess) {
            (void) cudaGetLastError();
            return 0;
        }
        return (p.warpSize == 32) ? p.multiProcessorCount : 0;
    }();
    return cus;
}

bool q4_hip_hc_mix_fused_enabled() noexcept {
    static const bool on = []() {
        const char* v = std::getenv("STRATA_POLY_HIP_HC_FUSED");
        if (v && v[0] == '0') return false;
        return q4_hip_cu_count() >= 20;
    }();
    return on;
}

__device__ __forceinline__ void hip_hc_done(unsigned* cnt) {
    // Release fence drains per-wave stores to GL2 (s_waitcnt_vscnt 0) without flushing GL0/GL1 read caches!
    __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    __syncthreads();
    if (threadIdx.x == 0) {
        __hip_atomic_fetch_add(cnt, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    }
}

__device__ __forceinline__ void hip_hc_wait(unsigned* cnt, unsigned target) {
    if (threadIdx.x == 0) {
        while (__hip_atomic_load(cnt, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) < target) {
            __builtin_amdgcn_s_sleep(1);
        }
    }
    __syncthreads();
    // On RDNA3 WGP mode (256-thread CTA = 8 waves spanning 2 CUs/WGP), threadIdx.x==0's
    // acquire load only invalidates CU 0's private GL0 vector cache; ALL waves must execute
    // an agent-scope acquire fence so CU 1's GL0 never serves stale gr_xq / part_buf / gr_xn!
    __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
    asm volatile("" ::: "memory");
}

__device__ __forceinline__ float hip_hc_block_sum_256(float v, float* part) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    v = warp_sum(v);
    if (lane == 0) part[warp] = v;
    __syncthreads();
    float s = (tid < 8) ? part[tid] : 0.0f;
    if (warp == 0) {
        s = warp_sum(s);
        if (lane == 0) part[0] = s;
    }
    __syncthreads();
    const float tot = part[0];
    __syncthreads();
    return tot;
}

__device__ __forceinline__ int q4_hc_dot32(uint4 c0, uint4 c1, uint4 x0, uint4 x1) {
    int s = STRATA_DP4A((int) c0.x, (int) x0.x, 0);
    s = STRATA_DP4A((int) c0.y, (int) x0.y, s);
    s = STRATA_DP4A((int) c0.z, (int) x0.z, s);
    s = STRATA_DP4A((int) c0.w, (int) x0.w, s);
    s = STRATA_DP4A((int) c1.x, (int) x1.x, s);
    s = STRATA_DP4A((int) c1.y, (int) x1.y, s);
    s = STRATA_DP4A((int) c1.z, (int) x1.z, s);
    s = STRATA_DP4A((int) c1.w, (int) x1.w, s);
    return s;
}

template <int COMBINE_MODE, int MAX_T, bool QUANT, bool PLANES = false>
__global__ void __launch_bounds__(256, 2)
q4_hip_hc_mix_fused_kernel(const void* __restrict__ w_down,
                           const void* __restrict__ w_up,
                           const float* __restrict__ w_norm,
                           float* __restrict__ r_io,
                           const float* __restrict__ block_out,
                           const float* __restrict__ prev_inj,
                           const float* __restrict__ fo,
                           const float* __restrict__ sg,
                           const float* __restrict__ moe_d,
                           const float* __restrict__ moe_w,
                           const float* __restrict__ down_scale,
                           const int32_t* __restrict__ moe_ids,
                           float* __restrict__ gr_xn,
                           QB* __restrict__ gr_xq,
                           float* __restrict__ part_buf,
                           float* __restrict__ out_mixed,
                           QB* __restrict__ out_xq,
                           float* __restrict__ out_inj,
                           unsigned* __restrict__ sync_st,
                           int n_out, int n_used, int rows, float eps) {
    // 80 CTAs x 256 threads (2 CTAs/CU x 8 waves/CTA = 16 waves/CU on 40-CU Strix Halo, 100% co-resident C=1..8).
    // Shared LDS union: Phase 2 stages 64 Q8_1 blocks/tok (2.3 KB * MAX_T, max 18.4 KB at MAX_T=8 -> 36.8 KB/CU <= 64 KB);
    // Phase 3 reuses the exact same memory for 8 Q8_1 blocks/tok + 4-stream column mix staging (vs[MAX_T][4][26]).
    __shared__ union {
        struct {
            alignas(16) uint4 x0[MAX_T][64];
            alignas(16) uint4 x1[MAX_T][64];
            float dx[MAX_T][64];
            float red[5][2][MAX_T];  // 5 half-split rows (rows 8..12), 2 halves each
        } p2;
        struct {
            alignas(16) uint4 x0[MAX_T][8];
            alignas(16) uint4 x1[MAX_T][8];
            float dx[MAX_T][8];
            alignas(16) int8_t qtmp[8][32];
            float vs[MAX_T][4][32];
            float red[8];
        } p3;
    } smem;

    const int cta = static_cast<int>(blockIdx.x);   // 0..79
    const int tid = static_cast<int>(threadIdx.x);  // 0..255
    const int wave = tid >> 5;                      // 0..7
    const int lane = tid & 31;                      // 0..31

    // Precompute Phase 2 (w_down) coordinates so idle CTAs (4*rows..79) issue w_down DRAM loads
    // IN PARALLEL while CTAs 0..4*rows-1 run Phase 1 (hiding ~2.5-3.0 us Phase 1 behind w_down fetch!).
    const int s_id = cta / 20;         // 0..3
    const int u_id = cta - s_id * 20;  // 0..19
    const int r_cta0 = u_id * 13;
    const size_t w_down_row_stride = 256u * sizeof(Q80B);
    const size_t w_down_s_off = (size_t) s_id * 64u * sizeof(Q80B);
    const uint8_t* w_down_u8 = reinterpret_cast<const uint8_t*>(w_down);
    const int ra = r_cta0 + wave;
    const int rb_idx = wave >> 1;
    const int rb_half = wave & 1;
    const int rb = r_cta0 + 8 + rb_idx;
    const int r12 = r_cta0 + 12;
    const int bb = rb_half * 32 + lane;
    const bool has_r12 = (r12 < n_out && wave < 2);

    float dwa0, dwa1, dwb, dwc = 0.0f;
    uint4 ca00, ca01, ca10, ca11, cb0, cb1, cc0{}, cc1{};
    auto load_w_down = [&]() {
        const int ra_c = min(ra, n_out - 1);
        const int rb_c = min(rb, n_out - 1);
        if constexpr (PLANES) {
            const uint16_t* wd_sc = reinterpret_cast<const uint16_t*>(w_down_u8 + (size_t) n_out * 8192u);
            const uint8_t* pa0 = w_down_u8 + (size_t) ra_c * 8192u + (size_t) s_id * 2048u + (size_t) lane * 32u;
            const uint8_t* pa1 = pa0 + 1024u;
            const uint8_t* pb  = w_down_u8 + (size_t) rb_c * 8192u + (size_t) s_id * 2048u + (size_t) bb * 32u;
            dwa0 = __half2float(__ushort_as_half(wd_sc[(size_t) ra_c * 256u + (size_t) s_id * 64u + (size_t) lane]));
            dwa1 = __half2float(__ushort_as_half(wd_sc[(size_t) ra_c * 256u + (size_t) s_id * 64u + 32u + (size_t) lane]));
            dwb  = __half2float(__ushort_as_half(wd_sc[(size_t) rb_c * 256u + (size_t) s_id * 64u + (size_t) bb]));
            ca00 = *reinterpret_cast<const uint4*>(pa0); ca01 = *reinterpret_cast<const uint4*>(pa0 + 16);
            ca10 = *reinterpret_cast<const uint4*>(pa1); ca11 = *reinterpret_cast<const uint4*>(pa1 + 16);
            cb0  = *reinterpret_cast<const uint4*>(pb);  cb1  = *reinterpret_cast<const uint4*>(pb + 16);
            if (has_r12) {
                const uint8_t* pc = w_down_u8 + (size_t) r12 * 8192u + (size_t) s_id * 2048u + (size_t) bb * 32u;
                dwc = __half2float(__ushort_as_half(wd_sc[(size_t) r12 * 256u + (size_t) s_id * 64u + (size_t) bb]));
                cc0 = *reinterpret_cast<const uint4*>(pc);
                cc1 = *reinterpret_cast<const uint4*>(pc + 16);
            }
        } else {
            const uint8_t* pa0 = w_down_u8 + (size_t) ra_c * w_down_row_stride + w_down_s_off + (size_t) lane * sizeof(Q80B);
            const uint8_t* pa1 = pa0 + 32u * sizeof(Q80B);
            const uint8_t* pb  = w_down_u8 + (size_t) rb_c * w_down_row_stride + w_down_s_off + (size_t) bb * sizeof(Q80B);
            dwa0 = q4_ld_f16a2(pa0); dwa1 = q4_ld_f16a2(pa1); dwb = q4_ld_f16a2(pb);
            ca00 = q4_ld_g128a2(pa0 + 2); ca01 = q4_ld_g128a2(pa0 + 18);
            ca10 = q4_ld_g128a2(pa1 + 2); ca11 = q4_ld_g128a2(pa1 + 18);
            cb0  = q4_ld_g128a2(pb  + 2); cb1  = q4_ld_g128a2(pb  + 18);
            if (has_r12) {
                const uint8_t* pc = w_down_u8 + (size_t) r12 * w_down_row_stride + w_down_s_off + (size_t) bb * sizeof(Q80B);
                dwc = q4_ld_f16a2(pc);
                cc0 = q4_ld_g128a2(pc + 2);
                cc1 = q4_ld_g128a2(pc + 18);
            }
        }
    };

    // ---- Phase 1: Combine + Per-Stream RMSNorm + Write gr_xn & gr_xq (overlapped with w_down loads!) ----
    const int n_norm_ctas = rows * 4;
    const int active_norm_ctas = min(n_norm_ctas, 80);
    if (cta < active_norm_ctas) {
        for (int norm_id = cta; norm_id < n_norm_ctas; norm_id += 80) {
        const int t = norm_id >> 2;
        const int c = norm_id & 3;
        const size_t row_off = ((size_t) t * 4u + (size_t) c) * 2048u;
        float4* r4 = reinterpret_cast<float4*>(r_io + row_off);
        float4 v[2];
        v[0] = r4[tid];
        v[1] = r4[tid + 256];

        if constexpr (COMBINE_MODE == 1) {
            const float gw = 2.0f * q4_sigmoid(prev_inj[(size_t) t * 4u + (size_t) c] * 0.25f);
            const float4* bo4 = reinterpret_cast<const float4*>(block_out + (size_t) t * 2048u);
#pragma unroll
            for (int k = 0; k < 2; ++k) {
                const float4 b = bo4[tid + k * 256];
                v[k].x = fmaf(b.x, gw, v[k].x); v[k].y = fmaf(b.y, gw, v[k].y);
                v[k].z = fmaf(b.z, gw, v[k].z); v[k].w = fmaf(b.w, gw, v[k].w);
                r4[tid + k * 256] = v[k];
            }
        } else if constexpr (COMBINE_MODE == 2) {
            const size_t first = (size_t) t * (size_t) n_used;
            const float g_sh = q4_sigmoid(sg[t]);
            const float gw = 2.0f * q4_sigmoid(prev_inj[(size_t) t * 4u + (size_t) c] * 0.25f);
            const float4* fo4 = reinterpret_cast<const float4*>(fo) + (size_t) t * 512u;
            const float4* d4 = reinterpret_cast<const float4*>(moe_d);
            // Stream k=0..1 one float4 at a time to avoid 48-VGPR live ranges in COMBINE_MODE==2.
#pragma unroll
            for (int k = 0; k < 2; ++k) {
                const int off4 = tid + k * 256;
                const float4 f0 = fo4[off4];
                float4 bo;
                {
#pragma clang fp contract(off)
                    bo = make_float4(f0.x * g_sh, f0.y * g_sh, f0.z * g_sh, f0.w * g_sh);
                }
                float4 sa = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                for (int e = 0; e < n_used; ++e) {
                    float wk = moe_w[first + e];
                    if (down_scale) wk *= down_scale[moe_ids[first + e]];
                    const float4 dkv = d4[(first + e) * 512u + (size_t) off4];
                    sa.x = fmaf(wk, dkv.x, sa.x); sa.y = fmaf(wk, dkv.y, sa.y);
                    sa.z = fmaf(wk, dkv.z, sa.z); sa.w = fmaf(wk, dkv.w, sa.w);
                }
                {
#pragma clang fp contract(off)
                    bo.x += sa.x; bo.y += sa.y; bo.z += sa.z; bo.w += sa.w;
                }
                v[k].x = fmaf(bo.x, gw, v[k].x); v[k].y = fmaf(bo.y, gw, v[k].y);
                v[k].z = fmaf(bo.z, gw, v[k].z); v[k].w = fmaf(bo.w, gw, v[k].w);
                r4[off4] = v[k];
            }
        }

        float ss = 0.0f;
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            ss = fmaf(v[k].x, v[k].x, ss); ss = fmaf(v[k].y, v[k].y, ss);
            ss = fmaf(v[k].z, v[k].z, ss); ss = fmaf(v[k].w, v[k].w, ss);
        }
        const float total_ss = hip_hc_block_sum_256(ss, smem.p3.red);
        const float inv = rsqrtf(total_ss * (1.0f / 2048.0f) + eps);

        const float4* wn4 = reinterpret_cast<const float4*>(w_norm + (size_t) c * 2048u);
        float4* xn4 = reinterpret_cast<float4*>(gr_xn + row_off);
        QB* xq_row = gr_xq + (size_t) norm_id * 64u;
        const int sl = tid & 7;
        const int b_base = tid >> 3;  // 0..31

#pragma unroll
        for (int k = 0; k < 2; ++k) {
            const float4 wn = __ldg(wn4 + tid + k * 256);
            const float4 x = make_float4(v[k].x * inv * wn.x, v[k].y * inv * wn.y,
                                         v[k].z * inv * wn.z, v[k].w * inv * wn.w);
            xn4[tid + k * 256] = x;

            float amax = fmaxf(fmaxf(fabsf(x.x), fabsf(x.y)), fmaxf(fabsf(x.z), fabsf(x.w)));
            amax = fmaxf(amax, q4_xor_lane_f(amax, 4));
            amax = fmaxf(amax, q4_xor_lane_f(amax, 2));
            amax = fmaxf(amax, q4_xor_lane_f(amax, 1));
            float s0 = x.x, s1 = x.y, s2 = x.z, s3 = x.w;
            s0 += q4_xor_lane_f(s0, 4); s1 += q4_xor_lane_f(s1, 4);
            s2 += q4_xor_lane_f(s2, 4); s3 += q4_xor_lane_f(s3, 4);
            s0 += q4_xor_lane_f(s0, 2); s1 += q4_xor_lane_f(s1, 2);
            s2 += q4_xor_lane_f(s2, 2); s3 += q4_xor_lane_f(s3, 2);
            s0 += q4_xor_lane_f(s0, 1); s1 += q4_xor_lane_f(s1, 1);
            s2 += q4_xor_lane_f(s2, 1); s3 += q4_xor_lane_f(s3, 1);
            const float sum = (s0 + s2) + (s1 + s3);
            const float dv = strata::kernels::q8_1_finite(strata::kernels::q81_div(amax, 127.0f));
            const uint32_t q0 = (uint8_t) strata::kernels::q8_1_quant(x.x, dv, amax);
            const uint32_t q1 = (uint8_t) strata::kernels::q8_1_quant(x.y, dv, amax);
            const uint32_t q2 = (uint8_t) strata::kernels::q8_1_quant(x.z, dv, amax);
            const uint32_t q3 = (uint8_t) strata::kernels::q8_1_quant(x.w, dv, amax);
            QB* dst = xq_row + b_base + k * 32;
            reinterpret_cast<uint32_t*>(dst->qs)[sl] = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
            if (sl == 0) dst->ds = strata::kernels::q8_1_ds(dv, sum);
        }
        }
        hip_hc_done(&sync_st[0]);
    }
    // Issue w_down loads BEFORE waiting on sync_st[0] so idle CTAs pull 2.26 MB from DRAM during Phase 1!
    load_w_down();
    hip_hc_wait(&sync_st[0], static_cast<unsigned>(active_norm_ctas));

    // ---- Phase 2: hc_down(+inject) [n_out x 8192] Q8_0 (weights loaded ONCE in VGPRs across all rows!) ----
    for (int t0 = 0; t0 < rows; t0 += MAX_T) {
        const int tc = min(MAX_T, rows - t0);
        const int total_s_blks = tc * 64;
        for (int idx = tid; idx < total_s_blks; idx += 256) {
            const int lt = idx >> 6;
            const int b = idx & 63;
            const int t = t0 + lt;
            const QB* xb = gr_xq + ((size_t) t * 4u + (size_t) s_id) * 64u + b;
            uint4 x0, x1;
            __builtin_memcpy(&x0, xb->qs, 16);
            __builtin_memcpy(&x1, xb->qs + 16, 16);
            smem.p2.x0[lt][b] = x0;
            smem.p2.x1[lt][b] = x1;
            smem.p2.dx[lt][b] = __low2float(xb->ds);
        }
        __syncthreads();

#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__)
        __builtin_amdgcn_s_setprio(3);
#endif
        {
            auto do_main = [&](int lt) {
                const int t = t0 + lt;
                const uint4 x0a = smem.p2.x0[lt][lane], x0b = smem.p2.x1[lt][lane];
                const uint4 x1a = smem.p2.x0[lt][lane + 32], x1b = smem.p2.x1[lt][lane + 32];
                const float dx0 = smem.p2.dx[lt][lane], dx1 = smem.p2.dx[lt][lane + 32];
                float va = fmaf(dwa1 * dx1, float(q4_hc_dot32(ca10, ca11, x1a, x1b)),
                                dwa0 * dx0 * float(q4_hc_dot32(ca00, ca01, x0a, x0b)));
                const uint4 xba = rb_half ? x1a : x0a;
                const uint4 xbb = rb_half ? x1b : x0b;
                const float dxb = rb_half ? dx1 : dx0;
                float vb = dwb * dxb * float(q4_hc_dot32(cb0, cb1, xba, xbb));
                va = warp_sum(va);
                vb = warp_sum(vb);
                if (lane == 0) {
                    if (ra < n_out) part_buf[((size_t) t * 260u + (size_t) ra) * 4u + (size_t) s_id] = va;
                    smem.p2.red[rb_idx][rb_half][lt] = vb;
                }
                if (has_r12) {
                    const float vc = warp_sum(dwc * dxb * float(q4_hc_dot32(cc0, cc1, xba, xbb)));
                    if (lane == 0) smem.p2.red[4][wave][lt] = vc;
                }
            };
            if constexpr (MAX_T <= 2) {
#pragma unroll
                for (int lt = 0; lt < MAX_T; ++lt) if (lt < tc) do_main(lt);
            } else {
#pragma unroll 1
                for (int lt = 0; lt < tc; ++lt) do_main(lt);
            }
            __syncthreads();
            const int n_split = 5 * tc;
            if (tid < n_split) {
                const int idx = tid / tc;  // 0..4 -> rows 8..12
                const int lt = tid - idx * tc;
                const int t = t0 + lt;
                const int r = r_cta0 + 8 + idx;
                if (r < n_out) {
                    part_buf[((size_t) t * 260u + (size_t) r) * 4u + (size_t) s_id] =
                        smem.p2.red[idx][0][lt] + smem.p2.red[idx][1][lt];
                }
            }
        }
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__)
        __builtin_amdgcn_s_setprio(0);
#endif
        if (t0 + MAX_T < rows) __syncthreads();
    }
    hip_hc_done(&sync_st[1]);

    // Phase 3 (CTAs 0..63, 32 contiguous cols/CTA = 1 exact Q8_1 block/CTA):
    // Pre-issue ALL 4 coalesced w_up bursts BEFORE waiting on sync_st[1], hiding barrier + SiLU quantize,
    // and quantize out_xq directly in registers without a 3rd global barrier (sync_st[2]) or L2 re-read!
    if (cta < 64) {
        const int col_start = cta << 5;  // 0, 32, ..., 2016
        const int c_w = wave & 3;        // 0..3 stream
        const int h_w = wave >> 2;       // 0 (cols 0..15) or 1 (cols 16..31)
        const int r_in_w = lane >> 3;    // 0..3 consecutive columns
        const int b_up = lane & 7;       // 0..7 Q8_0 block within hc_lr=256
        const int loc_lo = h_w << 4;     // 0 or 16
        const int la = loc_lo + r_in_w;
        const int lb = loc_lo + 4 + r_in_w;
        const int lc = loc_lo + 8 + r_in_w;
        const int ld = loc_lo + 12 + r_in_w;
        const int da = col_start + la;
        const int db = col_start + lb;
        const int dc = col_start + lc;
        const int dd = col_start + ld;
        float udwa, udwb, udwc, udwd;
        uint4 uca0, uca1, ucb0, ucb1, ucc0, ucc1, ucd0, ucd1;
        if constexpr (PLANES) {
            const uint8_t* w_up_u8 = reinterpret_cast<const uint8_t*>(w_up);
            const uint8_t* w_up_stream = w_up_u8 + (size_t) c_w * 2048u * 256u;
            const uint16_t* w_up_sc = reinterpret_cast<const uint16_t*>(w_up_u8 + 8192u * 256u) + (size_t) c_w * 2048u * 8u;
            const uint8_t* pa_u = w_up_stream + ((size_t) da * 8u + (size_t) b_up) * 32u;
            const uint8_t* pb_u = pa_u + 4u * 256u;
            const uint8_t* pc_u = pb_u + 4u * 256u;
            const uint8_t* pd_u = pc_u + 4u * 256u;
            udwa = __half2float(__ushort_as_half(w_up_sc[(size_t) da * 8u + (size_t) b_up]));
            udwb = __half2float(__ushort_as_half(w_up_sc[(size_t) db * 8u + (size_t) b_up]));
            udwc = __half2float(__ushort_as_half(w_up_sc[(size_t) dc * 8u + (size_t) b_up]));
            udwd = __half2float(__ushort_as_half(w_up_sc[(size_t) dd * 8u + (size_t) b_up]));
            uca0 = *reinterpret_cast<const uint4*>(pa_u); uca1 = *reinterpret_cast<const uint4*>(pa_u + 16);
            ucb0 = *reinterpret_cast<const uint4*>(pb_u); ucb1 = *reinterpret_cast<const uint4*>(pb_u + 16);
            ucc0 = *reinterpret_cast<const uint4*>(pc_u); ucc1 = *reinterpret_cast<const uint4*>(pc_u + 16);
            ucd0 = *reinterpret_cast<const uint4*>(pd_u); ucd1 = *reinterpret_cast<const uint4*>(pd_u + 16);
        } else {
            const uint8_t* w_up_stream = reinterpret_cast<const uint8_t*>(w_up) +
                                         (size_t) c_w * 2048u * 8u * sizeof(Q80B);
            const uint8_t* pa_u = w_up_stream + ((size_t) da * 8u + (size_t) b_up) * sizeof(Q80B);
            const uint8_t* pb_u = pa_u + 4u * 8u * sizeof(Q80B);
            const uint8_t* pc_u = pb_u + 4u * 8u * sizeof(Q80B);
            const uint8_t* pd_u = pc_u + 4u * 8u * sizeof(Q80B);
            udwa = q4_ld_f16a2(pa_u); udwb = q4_ld_f16a2(pb_u);
            udwc = q4_ld_f16a2(pc_u); udwd = q4_ld_f16a2(pd_u);
            uca0 = q4_ld_g128a2(pa_u + 2); uca1 = q4_ld_g128a2(pa_u + 18);
            ucb0 = q4_ld_g128a2(pb_u + 2); ucb1 = q4_ld_g128a2(pb_u + 18);
            ucc0 = q4_ld_g128a2(pc_u + 2); ucc1 = q4_ld_g128a2(pc_u + 18);
            ucd0 = q4_ld_g128a2(pd_u + 2); ucd1 = q4_ld_g128a2(pd_u + 18);
        }

        hip_hc_wait(&sync_st[1], 80u);

        // Reduce part -> SiLU(/4) -> LDS lo_xq + COALESCED STREAM-MAJOR hc_up [8192 x 256] -> mixed (+ fused Q8_1)
        if (cta == 0 && wave == 0 && out_inj != nullptr && n_out >= 260) {
            for (int ij = lane; ij < rows * 4; ij += 32) {
                const int t = ij >> 2;
                const int j = ij & 3;
                const float4 p = *reinterpret_cast<const float4*>(part_buf + ((size_t) t * 260u + 256u + (size_t) j) * 4u);
                out_inj[ij] = (p.x + p.y) + (p.z + p.w);
            }
        }
        for (int t0 = 0; t0 < rows; t0 += MAX_T) {
            const int tc = min(MAX_T, rows - t0);
            const int total_lo_blks = tc * 8;
            for (int blk = wave; blk < total_lo_blks; blk += 8) {
                const int lt = blk >> 3;
                const int b = blk & 7;
                const int t = t0 + lt;
                const int r = (b << 5) + lane;
                const float4 p = *reinterpret_cast<const float4*>(part_buf + ((size_t) t * 260u + (size_t) r) * 4u);
                const float v = ((p.x + p.y) + (p.z + p.w)) * 0.25f;
                const float y = v * q4_sigmoid(v);
                const float amax = warp_max(fabsf(y));
                const float d = strata::kernels::q8_1_finite(strata::kernels::q81_div(amax, 127.0f));
                smem.p3.qtmp[wave][lane] = strata::kernels::q8_1_quant(y, d, amax);
                __syncwarp();
                if (lane == 0) {
                    uint4 q0, q1;
                    __builtin_memcpy(&q0, &smem.p3.qtmp[wave][0], 16);
                    __builtin_memcpy(&q1, &smem.p3.qtmp[wave][16], 16);
                    smem.p3.x0[lt][b] = q0;
                    smem.p3.x1[lt][b] = q1;
                    smem.p3.dx[lt][b] = __half2float(__float2half(d));
                }
                __syncwarp();
            }
            __syncthreads();

#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__)
            __builtin_amdgcn_s_setprio(3);
#endif
            {
                auto up_all_t = [&](int lt) {
                    const uint4 x0 = smem.p3.x0[lt][b_up], x1 = smem.p3.x1[lt][b_up];
                    const float d8 = smem.p3.dx[lt][b_up];
                    float fa = udwa * d8 * float(q4_hc_dot32(uca0, uca1, x0, x1));
                    float fb = udwb * d8 * float(q4_hc_dot32(ucb0, ucb1, x0, x1));
                    float fc = udwc * d8 * float(q4_hc_dot32(ucc0, ucc1, x0, x1));
                    float fd = udwd * d8 * float(q4_hc_dot32(ucd0, ucd1, x0, x1));
                    fa += q4_xor_lane_f(fa, 1); fa += q4_xor_lane_f(fa, 2); fa += q4_xor_lane_f(fa, 4);
                    fb += q4_xor_lane_f(fb, 1); fb += q4_xor_lane_f(fb, 2); fb += q4_xor_lane_f(fb, 4);
                    fc += q4_xor_lane_f(fc, 1); fc += q4_xor_lane_f(fc, 2); fc += q4_xor_lane_f(fc, 4);
                    fd += q4_xor_lane_f(fd, 1); fd += q4_xor_lane_f(fd, 2); fd += q4_xor_lane_f(fd, 4);
                    if (b_up == 0) {
                        smem.p3.vs[lt][c_w][la] = q4_sigmoid(fa);
                        smem.p3.vs[lt][c_w][lb] = q4_sigmoid(fb);
                        smem.p3.vs[lt][c_w][lc] = q4_sigmoid(fc);
                        smem.p3.vs[lt][c_w][ld] = q4_sigmoid(fd);
                    }
                };
                if constexpr (MAX_T <= 2) {
#pragma unroll
                    for (int lt = 0; lt < MAX_T; ++lt) if (lt < tc) up_all_t(lt);
                } else {
#pragma unroll 1
                    for (int lt = 0; lt < tc; ++lt) up_all_t(lt);
                }
            }
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__)
            __builtin_amdgcn_s_setprio(0);
#endif
            __syncthreads();
            if (wave < tc) {
                const int t = t0 + wave;
                const int col = col_start + lane;
                const size_t x0 = (size_t) t * 8192u + (size_t) col;
                const float g0 = gr_xn[x0 + 0u] * smem.p3.vs[wave][0][lane];
                const float g1 = gr_xn[x0 + 2048u] * smem.p3.vs[wave][1][lane];
                const float g2 = gr_xn[x0 + 4096u] * smem.p3.vs[wave][2][lane];
                const float g3 = gr_xn[x0 + 6144u] * smem.p3.vs[wave][3][lane];
                const float mv = ((g0 + g1) + (g2 + g3)) * 0.25f;
                out_mixed[(size_t) t * 2048u + (size_t) col] = mv;
                if constexpr (QUANT) {
                    q8_put(out_xq + (size_t) t * 64u, col, mv);
                }
            }
            if (t0 + MAX_T < rows) __syncthreads();
        }
    }

    // Self-resetting cooperative barrier: last exiting CTA zeroes sync_st[0,1,3] for the next call!
    __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    __syncthreads();
    if (tid == 0 && __hip_atomic_fetch_add(&sync_st[3], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) == 79u) {
        __hip_atomic_store(&sync_st[0], 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        __hip_atomic_store(&sync_st[1], 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        __hip_atomic_store(&sync_st[3], 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    }
}

bool q4_hip_hc_mix_fused(int combine_mode,
                         const void* w_down, bool has_inject, const void* w_up,
                         const float* w_norm, float* r_io,
                         const float* block_out, const float* prev_inj,
                         const float* fo, const float* sg, const float* moe_d, const float* moe_w,
                         const float* down_scale, const int32_t* moe_ids, int n_used,
                         float* gr_xn, void* gr_xq, float* part_buf,
                         float* out_mixed, void* out_xq, float* out_inj,
                         unsigned* sync_st, int n_embd, int hc, int hc_lr, int rows, float eps,
                         void* stream, int w_type) {
    if (!q4_hip_hc_mix_fused_enabled() || !q4_hip_is_wave32()) return false;
    if (w_type != kTypeQ8_0_Id && w_type != kTypeQ8Planes_Id) return false;
    const bool planes = (w_type == kTypeQ8Planes_Id);
    if (planes && (((reinterpret_cast<uintptr_t>(w_down) & 15u) != 0u) ||
                   ((reinterpret_cast<uintptr_t>(w_up) & 15u) != 0u))) {
        return false;
    }
    static const int hc_max_rows = []() {
        const char* v = std::getenv("STRATA_POLY_HIP_HC_FUSED_MAX_ROWS");
        return (v && std::atoi(v) > 0) ? std::min(64, std::atoi(v)) : 64;
    }();
    if (n_embd != 2048 || hc != 4 || hc_lr != 256 || rows < 1 || rows > hc_max_rows) return false;
    if (!w_down || !w_up || !w_norm || !r_io || !gr_xn || !gr_xq || !part_buf || !out_mixed || !sync_st) return false;
    if (combine_mode == 1 && (!block_out || !prev_inj)) return false;
    if (combine_mode == 2 && (!fo || !sg || !moe_d || !moe_w || !prev_inj || n_used < 1)) return false;
    if (combine_mode > 0 && has_inject && out_inj == prev_inj) return false;
    if (((reinterpret_cast<uintptr_t>(r_io) & 15u) != 0u) ||
        ((reinterpret_cast<uintptr_t>(w_norm) & 15u) != 0u) ||
        ((reinterpret_cast<uintptr_t>(gr_xn) & 15u) != 0u) ||
        ((reinterpret_cast<uintptr_t>(part_buf) & 15u) != 0u)) {
        return false;
    }
    if (combine_mode == 1 && ((reinterpret_cast<uintptr_t>(block_out) & 15u) != 0u)) return false;
    if (combine_mode == 2 &&
        (((reinterpret_cast<uintptr_t>(fo) & 15u) != 0u) ||
         ((reinterpret_cast<uintptr_t>(moe_d) & 15u) != 0u))) {
        return false;
    }
    const int n_out = has_inject ? 260 : 256;
    auto* gxq = static_cast<QB*>(gr_xq);
    auto* oxq = static_cast<QB*>(out_xq);
    const cudaStream_t st = cs(stream);

    auto launch_mt = [&]<int CM, bool Q, bool P>() {
        if (rows == 1)
            q4_hip_hc_mix_fused_kernel<CM, 1, Q, P><<<dim3(80), dim3(256), 0, st>>>(
                w_down, w_up, w_norm, r_io, block_out, prev_inj, fo, sg, moe_d, moe_w, down_scale, moe_ids,
                gr_xn, gxq, part_buf, out_mixed, oxq, has_inject ? out_inj : nullptr, sync_st, n_out, n_used, 1, eps);
        else if (rows == 2)
            q4_hip_hc_mix_fused_kernel<CM, 2, Q, P><<<dim3(80), dim3(256), 0, st>>>(
                w_down, w_up, w_norm, r_io, block_out, prev_inj, fo, sg, moe_d, moe_w, down_scale, moe_ids,
                gr_xn, gxq, part_buf, out_mixed, oxq, has_inject ? out_inj : nullptr, sync_st, n_out, n_used, 2, eps);
        else if (rows <= 4)
            q4_hip_hc_mix_fused_kernel<CM, 4, Q, P><<<dim3(80), dim3(256), 0, st>>>(
                w_down, w_up, w_norm, r_io, block_out, prev_inj, fo, sg, moe_d, moe_w, down_scale, moe_ids,
                gr_xn, gxq, part_buf, out_mixed, oxq, has_inject ? out_inj : nullptr, sync_st, n_out, n_used, rows, eps);
        else
            q4_hip_hc_mix_fused_kernel<CM, 8, Q, P><<<dim3(80), dim3(256), 0, st>>>(
                w_down, w_up, w_norm, r_io, block_out, prev_inj, fo, sg, moe_d, moe_w, down_scale, moe_ids,
                gr_xn, gxq, part_buf, out_mixed, oxq, has_inject ? out_inj : nullptr, sync_st, n_out, n_used, rows, eps);
    };

    auto launch_qp = [&]<int CM, bool Q>() {
        if (planes) launch_mt.template operator()<CM, Q, true>();
        else launch_mt.template operator()<CM, Q, false>();
    };

    const bool q = (out_xq != nullptr);
    if (combine_mode == 0) {
        if (q) launch_qp.template operator()<0, true>();
        else launch_qp.template operator()<0, false>();
    } else if (combine_mode == 1) {
        if (q) launch_qp.template operator()<1, true>();
        else launch_qp.template operator()<1, false>();
    } else if (combine_mode == 2) {
        if (q) launch_qp.template operator()<2, true>();
        else launch_qp.template operator()<2, false>();
    } else {
        return false;
    }
    launched("q4_hip_hc_mix_fused");
    return true;
}
#endif

}  // namespace strata::poly
