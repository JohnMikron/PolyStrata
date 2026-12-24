// src/poly/qwen4_qsa_tc.cu - Opt-in (STRATA_QSA_V3=1) QSA v3 warp-specialized Tensor Core prompt attention,
// split-K attn_chunk_v2, and Tensor Core verify_attn (G=8, HD=256) for FP16, Q8_0 (Kvq8), and unrotated NVFP4-G16.
//
// Portions of the warp-specialized prompt attention and compact verify attention kernels are adapted from
// Basalt / Infernix (NInfer) under the Apache-2.0 license.
//
// Unlike rotated NVFP4 KV caches, PolyStrata's Qwen4 NVFP4-G16 cache is unrotated (128 packed contiguous-pair E2M1
// bytes + 16 UE4M3 scales = 144 B/head at HD=256), so both prompt_attn_warp_kernel and verify_attn execute directly
// on NVFP4-G16 with zero FWHT-256 overhead and full fused output sigmoid gating + optional Q8_1 quantization.
#define STRATA_Q81_FASTMATH_DIV 1
#include "prefill_q8_gemm.hpp"
#include "qwen4_kernels.hpp"
#include "qwen4_kv_nvfp4.hpp"
#include "strata/kernels/pdl.hpp"
#include "strata/kernels/q8_1_finite.hpp"

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <mutex>
#include <stdexcept>
#include <string>

namespace strata::poly {
namespace {

using strata::kernels::launch_pdl;
using strata::kernels::pdl_trigger;
using strata::kernels::pdl_wait;

inline cudaStream_t cs(void* s) { return (cudaStream_t) s; }

void checked_launch(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

// Default ON on CUDA SM80+ (STRATA_QSA_V3=0 turns OFF, STRATA_QSA_V3=2 forces attn_chunk_v2 for decode).
std::atomic<int> g_qsa_v3_override{-1};
std::atomic<int> g_qsa_union_override{-1};
std::atomic<int> g_qsa_union_cap_override{0};

constexpr int UQ = 8;
constexpr int UHEADS = 8;
constexpr int UWIN = 32768;
constexpr int UWORDS = UWIN / 32;
constexpr int ULIMIT_MAX = 2048;   // PR #1964: raised from 1280 -> 2048
constexpr int UFALLBACK = -1;

struct UnionBlock {
    int id;
    unsigned membership;   // bit 8 * (cell & 3) + query_in_tile
};

struct UnionTile {
    int count;
    unsigned live;
    UnionBlock blocks[ULIMIT_MAX];
};

int qsa_union_mode() {
    const int ov = g_qsa_union_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov > 0 ? 2 : 0;   // override 1 = all 3 KV formats, 0 = off
    static const int env_mode = []() {
        const char* s = std::getenv("STRATA_POLY_QSA_UNION");
        // Default auto (1) on SM80+: enabled for FP16 KV (validated +0.10..+2.00% on RTX 4090 D with KLD <= 2.1e-5);
        // STRATA_POLY_QSA_UNION=1 forces all 3 KV formats (FP16/Q8_0/NVFP4); =0 disables completely.
        if (!s || !s[0]) return 1;
        return s[0] != '0' ? 2 : 0;
    }();
    return env_mode;
}

int qsa_union_cap_limit() {
    const int ov = g_qsa_union_cap_override.load(std::memory_order_relaxed);
    if (ov > 0) return std::min(ov, ULIMIT_MAX);
    static const int env_cap = []() {
        const char* s = std::getenv("STRATA_POLY_QSA_UNION_CAP");
        if (!s || !s[0]) return ULIMIT_MAX;
        const int v = std::atoi(s);
        return v < 1 ? 1 : (v > ULIMIT_MAX ? ULIMIT_MAX : v);
    }();
    return env_cap;
}

int qsa_v3_mode() {
    const int ov = g_qsa_v3_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov;
    static const int env_mode = []() {
        const char* s = std::getenv("STRATA_QSA_V3");
        if (!s || !s[0]) return 1;
        if (s[0] == '0') return 0;
        const int v = std::atoi(s);
        return v > 0 ? v : 1;
    }();
    return env_mode;
}

bool device_is_sm80(int& dev_out) {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    dev_out = dev;
    static std::atomic<int> sm_cache[64];
    int major = sm_cache[dev].load(std::memory_order_relaxed);
    if (major == 0) {
        int attr = 0;
        if (cudaDeviceGetAttribute(&attr, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) return false;
        major = attr > 0 ? attr : -1;
        sm_cache[dev].store(major, std::memory_order_relaxed);
    }
    return major >= 8;
}

bool a16(const void* p) { return (reinterpret_cast<uintptr_t>(p) & 15u) == 0; }

struct QB {   // q8_1 block matching native_quantize_q8_1 (36 bytes)
    half2 ds;
    int8_t qs[32];
};
static_assert(sizeof(QB) == 36, "q8_1 block");

constexpr int HD = 256;
constexpr int TILE = 16;
constexpr int THREADS = 128;
constexpr int NWARP = THREADS / 32;
constexpr int QROW = HD * 2;
constexpr int KROW = HD;
constexpr int NSC_Q8 = HD / 32;            // PolyStrata Kvq8: 8 FP16 scales per 256-dim head (16 bytes)
constexpr int HALF_BYTES_Q8 = TILE * KROW + TILE * (NSC_Q8 * 2);   // 4096 + 256 = 4352 B
constexpr int F16_ROW = HD * 2;
constexpr int F16_TILE_BYTES = TILE * F16_ROW;                      // 8192 B
constexpr int NV4_ROWB = 144;                                       // 128 B packed E2M1 + 16 B UE4M3 scales
constexpr int NV4_RAW_BYTES = TILE * NV4_ROWB;                      // 2304 B
constexpr int NV4_SCALE_BYTES = TILE * 32;                          // 16 decoded FP16 scales per cell = 512 B
constexpr int NVFP4_TILE_BYTES = NV4_RAW_BYTES + NV4_SCALE_BYTES;   // 2816 B
constexpr int NV4_RAW_OFF = 0;
constexpr int NV4_SCALE_OFF = NV4_RAW_BYTES;

constexpr int KV3_FP16 = 0;
constexpr int KV3_Q8 = 1;
constexpr int KV3_NVFP4 = 2;

// ---- Device math & PTX helpers ----

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

__device__ __forceinline__ float neg_inf() { return -__int_as_float(0x7f800000); }

__device__ __forceinline__ float ex2_ftz(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
    return y;
}

// Fast-math sigmoid gate matching Basalt's gate_fast / native_qsa_gate_apply.
__device__ __forceinline__ float gate_fast(float x, float raw) {
    float y;
    asm("{\n\t.reg .f32 t, e, d, r;\n\t"
        "mul.ftz.f32 t, %2, 0fBFB8AA3B;\n\t"
        "ex2.approx.ftz.f32 e, t;\n\t"
        "add.ftz.f32 d, e, 0f3F800000;\n\t"
        "rcp.approx.ftz.f32 r, d;\n\t"
        "mul.ftz.f32 %0, %1, r;\n\t}"
        : "=f"(y)
        : "f"(x), "f"(raw));
    return y;
}

__device__ __forceinline__ void q8_put_warp(QB* row_q, int elem_idx, float xi) {
    const float amax = warp_max(fabsf(xi));
    const float sum = warp_sum(xi);
    const float d = strata::kernels::q8_1_finite(strata::kernels::q81_div(amax, 127.0f));
    const int8_t q = strata::kernels::q8_1_quant(xi, d, amax);
    row_q[elem_idx >> 5].qs[elem_idx & 31] = q;
    if ((elem_idx & 31) == 0) row_q[elem_idx >> 5].ds = strata::kernels::q8_1_ds(d, sum);
}

// INT8 KV finite-scale guard on read (#1999): non-finite FP16 scales (inf/NaN) read as 0.0f so 0 * inf != NaN.
__device__ __forceinline__ uint16_t kv_q8_finite_hbits(uint16_t h) {
    return (h & 0x7c00u) == 0x7c00u ? 0u : h;
}
__device__ __forceinline__ __half kv_q8_finite_half(uint16_t h) {
    return __ushort_as_half(kv_q8_finite_hbits(h));
}
__device__ __forceinline__ __half kv_q8_finite_h(__half h) {
    return kv_q8_finite_half(__half_as_ushort(h));
}
__device__ __forceinline__ float kv_q8_finite_f32(uint16_t h) {
    return __half2float(kv_q8_finite_half(h));
}
__device__ __forceinline__ float kv_q8_finite_hf(__half h) {
    return __half2float(kv_q8_finite_h(h));
}

__device__ __forceinline__ uint32_t pack_h2(float lo, float hi) {
    const __half2 h = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&h);
}

// Exact E2M1x2 -> FP16x2 conversion (low nibble -> low half, high nibble -> high half).
// Uses native Blackwell PTX on sm_120a / sm_121a and a branchless 5-op __byte_perm sequence on sm_80 / sm_89 / sm_90.
// Unpacks via mov.b32 {h0, h1} + mov.b16 {b0, b1} (matching cuda_fp4.hpp): 4x.b8 mov.b32 unpack crashes CUDA 12.8/12.9 ptxas (#693).
__device__ __forceinline__ uint32_t poly_e2m1x2_f16x2(uint32_t byte_val) {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)
    uint32_t out;
    asm("{ .reg .b16 h0, h1; .reg .b8 b0, b1;\n"
        "  mov.b32 {h0, h1}, %1; mov.b16 {b0, b1}, h0;\n"
        "  cvt.rn.f16x2.e2m1x2 %0, b0; }"
        : "=r"(out)
        : "r"(byte_val));
    return out;
#else
    const uint32_t sel = ((byte_val & 7u) << 4) | (((byte_val >> 4) & 7u) << 12);
    return __byte_perm(0x3E3C3800u, 0x46444240u, sel) | ((byte_val & 0x08u) << 12) | ((byte_val & 0x80u) << 24);
#endif
}

__device__ __forceinline__ void poly_e2m1x8_f16x2(uint32_t w, uint32_t (&d)[4]) {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)
    asm("{ .reg .b16 h0, h1; .reg .b8 b0, b1, b2, b3;\n"
        "  mov.b32 {h0, h1}, %4; mov.b16 {b0, b1}, h0; mov.b16 {b2, b3}, h1;\n"
        "  cvt.rn.f16x2.e2m1x2 %0, b0; cvt.rn.f16x2.e2m1x2 %1, b1;\n"
        "  cvt.rn.f16x2.e2m1x2 %2, b2; cvt.rn.f16x2.e2m1x2 %3, b3; }"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(w));
#else
    d[0] = poly_e2m1x2_f16x2(w);
    d[1] = poly_e2m1x2_f16x2(w >> 8);
    d[2] = poly_e2m1x2_f16x2(w >> 16);
    d[3] = poly_e2m1x2_f16x2(w >> 24);
#endif
}

// Exact UE4M3x2 -> FP16x2 conversion matching kv_nvfp4_ue4m3_to_f32 (bytes >= 0x7F map to 0.0f).
__device__ __forceinline__ __half2 poly_ue4m3x2_to_h2(uint32_t db) {
    const uint32_t b0 = db & 0xffu;
    const uint32_t b1 = (db >> 8) & 0xffu;
    const uint32_t clean = (b0 < 0x7Fu ? b0 : 0u) | ((b1 < 0x7Fu ? b1 : 0u) << 8);
    const __half2_raw hr = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) clean, __NV_E4M3);
    return *reinterpret_cast<const __half2*>(&hr);
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ int swz16(int row, int row_bytes, int chunk) {
    return row * row_bytes + ((chunk ^ (row & 7)) << 4);
}
__device__ __forceinline__ unsigned smem_addr(const void* p) {
    return (unsigned) __cvta_generic_to_shared(p);
}
__device__ __forceinline__ void mma16816(float* c, const uint32_t* a, const uint32_t* b) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
__device__ __forceinline__ void mma16816_2(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void ldsm_x4(uint32_t* r, unsigned a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(a));
}
__device__ __forceinline__ void ldsm_x2(uint32_t* r, unsigned a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(r[0]), "=r"(r[1]) : "r"(a));
}
__device__ __forceinline__ void ldsm_x4_t(uint32_t* r, unsigned a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(a));
}
template <int BYTES>
__device__ __forceinline__ void cp_async_zfill(void* smem, const void* gmem, bool valid) {
    const unsigned sa = smem_addr(smem);
    if constexpr (BYTES == 16) {
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(sa), "l"(gmem), "r"(valid ? 16 : 0));
    } else {
        asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;\n" ::"r"(sa), "l"(gmem), "r"(valid ? 8 : 0));
    }
}
__device__ __forceinline__ void cp_async16(void* smem, const void* gmem) {
    const unsigned s = smem_addr(smem);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(s), "l"(gmem));
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
}
__device__ __forceinline__ void cp_async_wait_all() {
    asm volatile("cp.async.commit_group;\ncp.async.wait_group 0;\n" ::);
}
__device__ __forceinline__ void v_wait(int pending) {
    switch (pending) {
        case 0: cp_async_wait<0>(); break;
        case 1: cp_async_wait<1>(); break;
        case 2: cp_async_wait<2>(); break;
        case 3: cp_async_wait<3>(); break;
        case 4: cp_async_wait<4>(); break;
        case 5: cp_async_wait<5>(); break;
        case 6: cp_async_wait<6>(); break;
        default: cp_async_wait<7>(); break;
    }
}
#endif

__device__ __forceinline__ int q_position(int d) {
    const int local = d & 15;
    return (d & ~15) + (((local & 2) != 0 ? 8 : 0) + 2 * (local >> 2) + (local & 1));
}

__device__ __forceinline__ void widen_codes(uint32_t codes, uint32_t& lo, uint32_t& hi) {
    const uint32_t biased = codes ^ 0x80808080u;
    const uint32_t e = __byte_perm(biased, 0x64646464u, 0x5140);
    const uint32_t o = __byte_perm(biased, 0x64646464u, 0x7362);
    const __half2 off = __float2half2_rn(1152.0f);
    const __half2 l = __hsub2(*reinterpret_cast<const __half2*>(&e), off);
    const __half2 h = __hsub2(*reinterpret_cast<const __half2*>(&o), off);
    lo = *reinterpret_cast<const uint32_t*>(&l);
    hi = *reinterpret_cast<const uint32_t*>(&h);
}

__device__ __forceinline__ void decode_v_pair(uint32_t codes, __half2 scales, uint32_t& even, uint32_t& odd) {
    const uint32_t biased = codes ^ 0x80808080u;
    const uint32_t e = __byte_perm(biased, 0x64646464u, 0x4240);
    const uint32_t o = __byte_perm(biased, 0x64646464u, 0x4341);
    const __half2 off = __float2half2_rn(1152.0f);
    const __half2 ve = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&e), off), scales);
    const __half2 vo = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&o), off), scales);
    even = *reinterpret_cast<const uint32_t*>(&ve);
    odd = *reinterpret_cast<const uint32_t*>(&vo);
}

// ============================================================================
// 1. QSA v3 Warp-Specialized TC Prompt Attention (FP16, Kvq8, Unrotated NVFP4)
// ============================================================================

template <int KIND, int G_MAX>
struct Smem3 {
    static constexpr int STAGE = KIND == KV3_FP16 ? F16_TILE_BYTES
                               : KIND == KV3_NVFP4 ? NVFP4_TILE_BYTES
                                                   : HALF_BYTES_Q8;
    static constexpr int PASSES = (KIND == KV3_FP16) ? (G_MAX <= 8 ? 1 : 2)
                                : (KIND == KV3_Q8)   ? (G_MAX <= 8 ? 1 : 2)
                                                     : (G_MAX <= 8 ? 2 : 4);
    static constexpr int OSTRIDE = (KIND == KV3_Q8 && G_MAX > 8) ? (HD / PASSES + 8) : (HD / PASSES + 16);

    alignas(16) unsigned char q[16 * QROW];
    alignas(16) unsigned char stage[NWARP][2][STAGE];
    float qmax[NWARP];
    float mw[NWARP][16];
    float lw[NWARP][16];
};

static_assert(NWARP * 8 * Smem3<KV3_FP16, 8>::OSTRIDE * 4 <= NWARP * 2 * Smem3<KV3_FP16, 8>::STAGE, "fp16 g8 merge");
static_assert(NWARP * 16 * Smem3<KV3_FP16, 16>::OSTRIDE * 4 <= NWARP * 2 * Smem3<KV3_FP16, 16>::STAGE, "fp16 g16 merge");
static_assert(NWARP * 8 * Smem3<KV3_Q8, 8>::OSTRIDE * 4 <= NWARP * 2 * Smem3<KV3_Q8, 8>::STAGE, "q8 g8 merge");
static_assert(NWARP * 16 * Smem3<KV3_Q8, 16>::OSTRIDE * 4 <= NWARP * 2 * Smem3<KV3_Q8, 16>::STAGE, "q8 g16 merge");
static_assert(NWARP * 8 * Smem3<KV3_NVFP4, 8>::OSTRIDE * 4 <= NWARP * 2 * Smem3<KV3_NVFP4, 8>::STAGE, "nvfp4 g8 merge");
static_assert(NWARP * 16 * Smem3<KV3_NVFP4, 16>::OSTRIDE * 4 <= NWARP * 2 * Smem3<KV3_NVFP4, 16>::STAGE, "nvfp4 g16 merge");

struct PromptV3Args {
    const float* q;
    const uint16_t* k_f16;
    const uint16_t* v_f16;
    const int8_t* k_q8;
    const uint16_t* k_sc;
    const int8_t* v_q8;
    const uint16_t* v_sc;
    size_t q8_cs;
    size_t q8_ss;
    const uint8_t* k_nv4;
    const uint8_t* v_nv4;
    const int32_t* sel_ids;
    const int32_t* sel_count;
    int sel_cap;
    int64_t pos0;
    int n_head;
    int n_kv;
    int G;
    int ring;
    float scale_log2;
    float* out;
    const float* qg;
    QB* q8_out;
    const UnionTile* union_tiles;
};

template <int KIND, int G_MAX, bool GATE, bool DENSE>
__global__ void __launch_bounds__(THREADS, KIND == KV3_FP16 ? 1 : 2)
prompt_attn_warp_kernel(PromptV3Args a) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    extern __shared__ __align__(16) unsigned char smem_raw[];
    Smem3<KIND, G_MAX>& S = *reinterpret_cast<Smem3<KIND, G_MAX>*>(smem_raw);
    const int qi = blockIdx.x, kvh = blockIdx.y;
    if constexpr (!DENSE) {
        if (a.union_tiles && a.union_tiles[qi >> 3].count != UFALLBACK) return;
    }
    const int G = a.G;
    const int n_head = a.n_head;
    const int n_kv = a.n_kv;
    const float* q = a.q + ((size_t) qi * n_head + (size_t) kvh * G) * HD;
    float* attn = a.out ? (a.out + ((size_t) qi * n_head + (size_t) kvh * G) * HD) : nullptr;
    const float* qf = nullptr;
    QB* q8_out = nullptr;
    if constexpr (GATE) {
        qf = a.qg + ((size_t) qi * n_head + (size_t) kvh * G) * (2 * HD) + HD;
        if (a.q8_out) q8_out = a.q8_out + (((size_t) qi * n_head + (size_t) kvh * G) * HD) / 32;
    }
    const int32_t* ids = DENSE ? nullptr : (a.sel_ids + (size_t) qi * a.sel_cap);
    const int n = DENSE ? (int) (a.pos0 + qi + 1) : __ldg(a.sel_count + qi);
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int gid = lane >> 2, lid = lane & 3;

    // Power-of-two prescale over all G query heads so FP16 MMA stays out of overflow and subnormals.
    float qm = 0.0f;
    const float4* const qv = reinterpret_cast<const float4*>(q);
    for (int i = t; i < G * (HD / 4); i += THREADS) {
        const float4 v = qv[i];
        qm = fmaxf(qm, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    }
    qm = warp_max(qm);
    if (lane == 0) S.qmax[warp] = qm;
    __syncthreads();
    qm = fmaxf(fmaxf(S.qmax[0], S.qmax[1]), fmaxf(S.qmax[2], S.qmax[3]));
    int qe = 0;
    if (qm > 0.0f) frexpf(qm, &qe);
    const float qup = ldexpf(1.0f, 14 - qe);
    const float qdown = ldexpf(a.scale_log2, qe - 14);

    // Stage Q in SMEM: FP16 and unrotated NVFP4 use natural d order; Q8 uses q_position(d) for ldsm_x2 + widen_codes.
    for (int r = warp; r < 16; r += NWARP) {
#pragma unroll
        for (int k = 0; k < HD / 32; ++k) {
            const int d = lane + 32 * k;
            const int e = (KIND == KV3_Q8) ? q_position(d) : d;
            const float v = r < G ? q[(size_t) r * HD + d] * qup : 0.0f;
            *reinterpret_cast<__half*>(S.q + swz16(r, QROW, e >> 3) + 2 * (e & 7)) = __float2half_rn(v);
        }
    }
    __syncthreads();

    const int n_tiles = (n > 0) ? ((n + TILE - 1) / TILE) : 0;
    unsigned char* stg = &S.stage[warp][0][0];
    const int ring = a.ring;

    auto cell_of = [&](int tile) -> int {
        const int c = tile * TILE + (lane & 15);
        if (c >= n) return -1;
        return DENSE ? c : __ldg(ids + c);
    };

    auto row_of = [&](int cell) -> long long {
        if (cell < 0) return -1LL;
        return ring > 0 ? (long long) (cell % ring) : (long long) cell;
    };

    auto issue_f16 = [&](long long r, const uint16_t* pool, unsigned char* dst) {
#pragma unroll
        for (int row = 0; row < TILE; ++row) {
            const long long rr = __shfl_sync(0xffffffffu, r, row);
            const bool ok = rr >= 0;
            const size_t off = ok ? (((size_t) rr * n_kv + kvh) * HD + lane * 8) : 0;
            cp_async_zfill<16>(dst + swz16(row, F16_ROW, lane), pool + off, ok);
        }
    };

    auto issue_q8 = [&](long long r, const int8_t* codes, const uint16_t* scales, unsigned char* dst) {
        const size_t cs_row = a.q8_cs;
        const size_t ss_row = a.q8_ss;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int row = 2 * j + (lane >> 4), c = lane & 15;
            const long long rr = __shfl_sync(0xffffffffu, r, row);
            const bool ok = rr >= 0;
            const size_t off = ok ? ((size_t) rr * cs_row + (size_t) kvh * HD + c * 16) : 0;
            cp_async_zfill<16>(dst + swz16(row, KROW, c), codes + off, ok);
        }
        if (lane < 16) {
            const bool ok = r >= 0;
            const size_t soff = ok ? ((size_t) r * ss_row + (size_t) kvh * NSC_Q8) : 0;
            cp_async_zfill<16>(dst + TILE * KROW + lane * 16, scales + soff, ok);
        }
    };

    auto issue_nvfp4_raw = [&](long long r, const uint8_t* pool, unsigned char* dst) {
        constexpr int PIECES = TILE * (NV4_ROWB / 16);   // 16 * 9 = 144 16-byte pieces
#pragma unroll
        for (int k = 0; k < (PIECES + 31) / 32; ++k) {
            const int i = lane + 32 * k;
            const int row = min(i, PIECES - 1) / (NV4_ROWB / 16);
            const int pc = i % (NV4_ROWB / 16);
            const long long rr = __shfl_sync(0xffffffffu, r, row);
            if (i < PIECES) {
                const bool ok = rr >= 0;
                const size_t off = ok ? (((size_t) rr * n_kv + kvh) * NV4_ROWB + pc * 16) : 0;
                cp_async_zfill<16>(dst + NV4_RAW_OFF + row * NV4_ROWB + pc * 16, pool + off, ok);
            }
        }
    };

    // PolyStrata NVFP4-G16: bytes [128..143] of each 144-byte row are the 16 contiguous UE4M3 scales.
    auto decode_nvfp4_scales = [&](unsigned char* dst) {
        const uint16_t* const raw16 = reinterpret_cast<const uint16_t*>(dst + NV4_RAW_OFF);
#pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int item = lane + 32 * it;
            const int row = item >> 3, p = item & 7;
            const uint32_t db = raw16[row * (NV4_ROWB / 2) + 64 + p];
            *reinterpret_cast<__half2*>(dst + NV4_SCALE_OFF + row * 32 + 4 * p) = poly_ue4m3x2_to_h2(db);
        }
        __syncwarp();
    };

    float o[16][2][4];
#pragma unroll
    for (int b = 0; b < 16; ++b)
#pragma unroll
        for (int h = 0; h < 2; ++h) o[b][h][0] = o[b][h][1] = o[b][h][2] = o[b][h][3] = 0.0f;
    float m0 = neg_inf(), m1 = neg_inf(), l0 = 0.0f, l1 = 0.0f;

    const int my_tiles = warp < n_tiles ? (n_tiles - warp + NWARP - 1) / NWARP : 0;
    constexpr int VOFF = Smem3<KIND, G_MAX>::STAGE;

    auto issue_k = [&](long long r) {
        if constexpr (KIND == KV3_FP16) issue_f16(r, a.k_f16, stg);
        else if constexpr (KIND == KV3_NVFP4) issue_nvfp4_raw(r, a.k_nv4, stg);
        else issue_q8(r, a.k_q8, a.k_sc, stg);
    };
    auto issue_v = [&](long long r) {
        if constexpr (KIND == KV3_FP16) issue_f16(r, a.v_f16, stg + VOFF);
        else if constexpr (KIND == KV3_NVFP4) issue_nvfp4_raw(r, a.v_nv4, stg + VOFF);
        else issue_q8(r, a.v_q8, a.v_sc, stg + VOFF);
    };

    const int c0 = my_tiles > 0 ? cell_of(warp) : -1;
    const int c1 = my_tiles > 1 ? cell_of(warp + NWARP) : -1;
    int cell_p = my_tiles > 2 ? cell_of(warp + 2 * NWARP) : -1;
    long long r0_row = row_of(c0);
    long long r_a = row_of(c1);
    if (my_tiles > 0) issue_k(r0_row);
    cp_async_commit();
    if (my_tiles > 0) issue_v(r0_row);
    cp_async_commit();

    const int a_mat = lane >> 3, a_row = (lane & 7) + ((a_mat & 1) << 3);
    for (int j = 0; j < my_tiles; ++j) {
        const int tile = warp + j * NWARP;
        const unsigned char* k_s = stg;
        const unsigned char* v_s = stg + VOFF;
        constexpr int SCOFF = (KIND == KV3_NVFP4) ? NV4_SCALE_OFF : TILE * KROW;
        const __half* ksc = (KIND == KV3_FP16) ? nullptr : reinterpret_cast<const __half*>(k_s + SCOFF);
        const __half* vsc = (KIND == KV3_FP16) ? nullptr : reinterpret_cast<const __half*>(v_s + SCOFF);

        cp_async_wait<1>();
        __syncwarp();
        if constexpr (KIND == KV3_NVFP4) decode_nvfp4_scales(stg);

        float score[2][4];
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) score[nt][0] = score[nt][1] = score[nt][2] = score[nt][3] = 0.0f;

        if constexpr (KIND == KV3_FP16) {
            const int k_row = (lane & 7) + ((lane >> 4) << 3), k_half = (lane >> 3) & 1;
#pragma unroll
            for (int kb = 0; kb < HD / 16; ++kb) {
                uint32_t qa[4], kb_reg[4];
                ldsm_x4(qa, smem_addr(S.q + swz16(a_row, QROW, 2 * kb + (a_mat >> 1))));
                ldsm_x4(kb_reg, smem_addr(k_s + swz16(k_row, F16_ROW, 2 * kb + k_half)));
                mma16816(score[0], qa, kb_reg);
                mma16816(score[1], qa, kb_reg + 2);
            }
        } else if constexpr (KIND == KV3_Q8) {
            // PolyStrata Kvq8: 8 scale groups of 32 dims (2 MMA k-steps per scale group).
#pragma unroll
            for (int g = 0; g < NSC_Q8; ++g) {
                float acc[2][4];
#pragma unroll
                for (int nt = 0; nt < 2; ++nt) acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.0f;
#pragma unroll
                for (int kk = 0; kk < 2; ++kk) {
                    const int kb = g * 2 + kk;
                    uint32_t qa[4], rb[2], b[2];
                    ldsm_x4(qa, smem_addr(S.q + swz16(a_row, QROW, 2 * kb + (a_mat >> 1))));
                    ldsm_x2(rb, smem_addr(k_s + swz16(lane & 15, KROW, kb)));
                    widen_codes(rb[0], b[0], b[1]);
                    mma16816(acc[0], qa, b);
                    widen_codes(rb[1], b[0], b[1]);
                    mma16816(acc[1], qa, b);
                }
#pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    const int key = nt * 8 + 2 * lid;
                    const float ks0 = kv_q8_finite_hf(ksc[key * NSC_Q8 + g]);
                    const float ks1 = kv_q8_finite_hf(ksc[(key + 1) * NSC_Q8 + g]);
                    score[nt][0] = fmaf(ks0, acc[nt][0], score[nt][0]);
                    score[nt][1] = fmaf(ks1, acc[nt][1], score[nt][1]);
                    score[nt][2] = fmaf(ks0, acc[nt][2], score[nt][2]);
                    score[nt][3] = fmaf(ks1, acc[nt][3], score[nt][3]);
                }
            }
        } else {
            // Unrotated NVFP4-G16: contiguous-pair layout means byte 8*g + lid holds {2*lid, 2*lid+1} and
            // byte 8*g + lid + 4 holds {2*lid+8, 2*lid+9} directly -- zero __byte_perm, zero q_position permute!
            const int k_row = gid;
            float score_odd[2][4];
#pragma unroll
            for (int nt = 0; nt < 2; ++nt)
                score_odd[nt][0] = score_odd[nt][1] = score_odd[nt][2] = score_odd[nt][3] = 0.0f;
#pragma unroll
            for (int g = 0; g < 16; ++g) {
                uint32_t qa[4];
                ldsm_x4(qa, smem_addr(S.q + swz16(a_row, QROW, 2 * g + (a_mat >> 1))));
                const unsigned char* const r0p = k_s + NV4_RAW_OFF + NV4_ROWB * k_row + 8 * g;
                const unsigned char* const r1p = r0p + NV4_ROWB * 8;
                const uint32_t w = (uint32_t) r0p[lid] | ((uint32_t) r0p[lid + 4] << 8) |
                                   ((uint32_t) r1p[lid] << 16) | ((uint32_t) r1p[lid + 4] << 24);
                uint32_t d[4];
                poly_e2m1x8_f16x2(w, d);
                const __half2 sc0 = __half2half2(ksc[k_row * 16 + g]);
                const __half2 sc1 = __half2half2(ksc[(k_row + 8) * 16 + g]);
                const __half2 h00 = __hmul2(*reinterpret_cast<const __half2*>(&d[0]), sc0);
                const __half2 h01 = __hmul2(*reinterpret_cast<const __half2*>(&d[1]), sc0);
                const __half2 h10 = __hmul2(*reinterpret_cast<const __half2*>(&d[2]), sc1);
                const __half2 h11 = __hmul2(*reinterpret_cast<const __half2*>(&d[3]), sc1);
                const uint32_t b0[2] = {*reinterpret_cast<const uint32_t*>(&h00),
                                        *reinterpret_cast<const uint32_t*>(&h01)};
                const uint32_t b1[2] = {*reinterpret_cast<const uint32_t*>(&h10),
                                        *reinterpret_cast<const uint32_t*>(&h11)};
                if ((g & 1) == 0) {
                    mma16816(score[0], qa, b0);
                    mma16816(score[1], qa, b1);
                } else {
                    mma16816(score_odd[0], qa, b0);
                    mma16816(score_odd[1], qa, b1);
                }
            }
#pragma unroll
            for (int nt = 0; nt < 2; ++nt)
#pragma unroll
                for (int i = 0; i < 4; ++i) score[nt][i] += score_odd[nt][i];
        }

        // K consumed: kick off next tile's K while softmax and P*V run.
        __syncwarp();
        if (j + 1 < my_tiles) issue_k(r_a);
        cp_async_commit();

        // NaN-safe online softmax (log2 domain).
        const float NEG = neg_inf();
        float bm0 = NEG, bm1 = NEG;
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int c = tile * TILE + nt * 8 + 2 * lid;
            score[nt][0] = c < n ? score[nt][0] * qdown : NEG;
            score[nt][1] = c + 1 < n ? score[nt][1] * qdown : NEG;
            score[nt][2] = c < n ? score[nt][2] * qdown : NEG;
            score[nt][3] = c + 1 < n ? score[nt][3] * qdown : NEG;
            bm0 = fmaxf(bm0, fmaxf(score[nt][0], score[nt][1]));
            bm1 = fmaxf(bm1, fmaxf(score[nt][2], score[nt][3]));
        }
#pragma unroll
        for (int x = 1; x < 4; x <<= 1) {
            bm0 = fmaxf(bm0, __shfl_xor_sync(0xffffffffu, bm0, x));
            bm1 = fmaxf(bm1, __shfl_xor_sync(0xffffffffu, bm1, x));
        }
        const float nm0 = fmaxf(m0, bm0), nm1 = fmaxf(m1, bm1);
        const float base0 = nm0 == NEG ? 0.0f : nm0;
        const float base1 = nm1 == NEG ? 0.0f : nm1;
        const float al0 = (m0 == NEG || nm0 == NEG) ? 0.0f : ex2_ftz(m0 - nm0);
        const float al1 = (m1 == NEG || nm1 == NEG) ? 0.0f : ex2_ftz(m1 - nm1);
        m0 = nm0;
        m1 = nm1;

        float pr[2][4], bl0 = 0.0f, bl1 = 0.0f;
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            pr[nt][0] = score[nt][0] == NEG ? 0.0f : ex2_ftz(score[nt][0] - base0);
            pr[nt][1] = score[nt][1] == NEG ? 0.0f : ex2_ftz(score[nt][1] - base0);
            pr[nt][2] = score[nt][2] == NEG ? 0.0f : ex2_ftz(score[nt][2] - base1);
            pr[nt][3] = score[nt][3] == NEG ? 0.0f : ex2_ftz(score[nt][3] - base1);
            bl0 += pr[nt][0] + pr[nt][1];
            bl1 += pr[nt][2] + pr[nt][3];
        }
        l0 = fmaf(l0, al0, bl0);
        l1 = fmaf(l1, al1, bl1);
        if (!__all_sync(0xffffffffu, al0 == 1.0f && al1 == 1.0f)) {
#pragma unroll
            for (int b = 0; b < 16; ++b)
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    o[b][h][0] *= al0;
                    o[b][h][1] *= al0;
                    o[b][h][2] *= al1;
                    o[b][h][3] *= al1;
                }
        }

        if constexpr (KIND == KV3_FP16) {
            uint32_t pa[4];
            pa[0] = pack_h2(pr[0][0], pr[0][1]);
            pa[1] = pack_h2(pr[0][2], pr[0][3]);
            pa[2] = pack_h2(pr[1][0], pr[1][1]);
            pa[3] = pack_h2(pr[1][2], pr[1][3]);
            cp_async_wait<1>();
            __syncwarp();
            const int v_row = (lane & 7) + (((lane >> 3) & 1) << 3), v_half = lane >> 4;
#pragma unroll
            for (int c = 0; c < HD / 8; c += 2) {
                uint32_t r[4];
                ldsm_x4_t(r, smem_addr(v_s + swz16(v_row, F16_ROW, c + v_half)));
                mma16816(o[c / 2][0], pa, r);
                mma16816(o[c / 2][1], pa, r + 2);
            }
        } else if constexpr (KIND == KV3_Q8) {
            cp_async_wait<1>();
            __syncwarp();
            // Scan all 16 * 8 = 128 FP16 scales (4 halves = 2 half2 per lane) to keep code*scale in FP16 range.
            const __half2* vp = reinterpret_cast<const __half2*>(vsc) + 2 * lane;
            const __half2 p0 = vp[0], p1 = vp[1];
            float vmax = fmaxf(fmaxf(fabsf(kv_q8_finite_hf(__low2half(p0))), fabsf(kv_q8_finite_hf(__high2half(p0)))),
                               fmaxf(fabsf(kv_q8_finite_hf(__low2half(p1))), fabsf(kv_q8_finite_hf(__high2half(p1)))));
            vmax = warp_max(vmax);
            int shift = 0;
            while (shift < 14 && ldexpf(vmax, -shift) > 256.0f) ++shift;
            const float up = ldexpf(1.0f, shift);
            uint32_t pa[4];
            pa[0] = pack_h2(pr[0][0] * up, pr[0][1] * up);
            pa[1] = pack_h2(pr[0][2] * up, pr[0][3] * up);
            pa[2] = pack_h2(pr[1][0] * up, pr[1][1] * up);
            pa[3] = pack_h2(pr[1][2] * up, pr[1][3] * up);
            const __half2 down = __float2half2_rn(ldexpf(1.0f, -shift));

            const int key = 2 * lid;
            const int v_row = (lane & 7) + (((lane >> 3) & 1) << 3), v_mat2 = lane >> 4;
#pragma unroll
            for (int db = 0; db < 16; db += 2) {
                uint32_t r[4];
                ldsm_x4_t(r, smem_addr(v_s + swz16(v_row, KROW, db + v_mat2)));
                const int g = db >> 1;   // 32-dim scale group covering chunks db and db+1
                const __half2 s01 = __hmul2(
                    __halves2half2(kv_q8_finite_h(vsc[key * NSC_Q8 + g]), kv_q8_finite_h(vsc[(key + 1) * NSC_Q8 + g])),
                    down);
                const __half2 s89 = __hmul2(__halves2half2(kv_q8_finite_h(vsc[(key + 8) * NSC_Q8 + g]),
                                                           kv_q8_finite_h(vsc[(key + 9) * NSC_Q8 + g])),
                                            down);
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    uint32_t e0, o0, e1, o1;
                    decode_v_pair(r[2 * h], s01, e0, o0);
                    decode_v_pair(r[2 * h + 1], s89, e1, o1);
                    const uint32_t be[2] = {e0, e1}, bo[2] = {o0, o1};
                    mma16816(o[db + h][0], pa, be);
                    mma16816(o[db + h][1], pa, bo);
                }
            }
        } else {
            // Unrotated NVFP4-G16 P*V: |code * scale| <= 6 * 448 = 2688, exact in FP16 with zero shift/vmax scan.
            cp_async_wait<1>();
            __syncwarp();
            decode_nvfp4_scales(stg + VOFF);
            uint32_t pa[4];
            pa[0] = pack_h2(pr[0][0], pr[0][1]);
            pa[1] = pack_h2(pr[0][2], pr[0][3]);
            pa[2] = pack_h2(pr[1][0], pr[1][1]);
            pa[3] = pack_h2(pr[1][2], pr[1][3]);
            const int key = 2 * lid;
#pragma unroll
            for (int g = 0; g < 16; ++g) {
                const unsigned char* const vb = v_s + NV4_RAW_OFF + 8 * g + gid;
                const uint32_t w = (uint32_t) vb[NV4_ROWB * key] | ((uint32_t) vb[NV4_ROWB * (key + 1)] << 8) |
                                   ((uint32_t) vb[NV4_ROWB * (key + 8)] << 16) |
                                   ((uint32_t) vb[NV4_ROWB * (key + 9)] << 24);
                uint32_t d[4];
                poly_e2m1x8_f16x2(w, d);
                const __half2 s01 = __halves2half2(vsc[key * 16 + g], vsc[(key + 1) * 16 + g]);
                const __half2 s89 = __halves2half2(vsc[(key + 8) * 16 + g], vsc[(key + 9) * 16 + g]);
                const uint32_t pe0 = __byte_perm(d[0], d[1], 0x5410u);
                const uint32_t po0 = __byte_perm(d[0], d[1], 0x7632u);
                const uint32_t pe1 = __byte_perm(d[2], d[3], 0x5410u);
                const uint32_t po1 = __byte_perm(d[2], d[3], 0x7632u);
                const __half2 ve0 = __hmul2(*reinterpret_cast<const __half2*>(&pe0), s01);
                const __half2 vo0 = __hmul2(*reinterpret_cast<const __half2*>(&po0), s01);
                const __half2 ve1 = __hmul2(*reinterpret_cast<const __half2*>(&pe1), s89);
                const __half2 vo1 = __hmul2(*reinterpret_cast<const __half2*>(&po1), s89);
                const uint32_t be[2] = {*reinterpret_cast<const uint32_t*>(&ve0),
                                        *reinterpret_cast<const uint32_t*>(&ve1)};
                const uint32_t bo[2] = {*reinterpret_cast<const uint32_t*>(&vo0),
                                        *reinterpret_cast<const uint32_t*>(&vo1)};
                mma16816(o[g][0], pa, be);
                mma16816(o[g][1], pa, bo);
            }
        }

        __syncwarp();
        if (j + 1 < my_tiles) issue_v(r_a);
        cp_async_commit();
        r_a = (j + 2 < my_tiles) ? row_of(cell_p) : -1LL;
        cell_p = (j + 3 < my_tiles) ? cell_of(warp + (j + 3) * NWARP) : -1;
    }
    cp_async_wait<0>();

    // Merge the four warps' partial softmaxes through SMEM.
    if (lid == 0) {
        S.mw[warp][gid] = m0;
        S.mw[warp][gid + 8] = m1;
    }
#pragma unroll
    for (int x = 1; x < 4; x <<= 1) {
        l0 += __shfl_xor_sync(0xffffffffu, l0, x);
        l1 += __shfl_xor_sync(0xffffffffu, l1, x);
    }
    if (lid == 0) {
        S.lw[warp][gid] = l0;
        S.lw[warp][gid + 8] = l1;
    }
    __syncthreads();

    const float NEG_M = neg_inf();
    float M0 = NEG_M, M1 = NEG_M;
#pragma unroll
    for (int w = 0; w < NWARP; ++w) {
        M0 = fmaxf(M0, S.mw[w][gid]);
        M1 = fmaxf(M1, S.mw[w][gid + 8]);
    }
    const float f0 = (m0 == NEG_M || M0 == NEG_M) ? 0.0f : ex2_ftz(m0 - M0);
    const float f1 = (m1 == NEG_M || M1 == NEG_M) ? 0.0f : ex2_ftz(m1 - M1);
    float* mrg = reinterpret_cast<float*>(&S.stage[0][0][0]);
    constexpr int PASSES = Smem3<KIND, G_MAX>::PASSES;
    constexpr int OSTRIDE = Smem3<KIND, G_MAX>::OSTRIDE;
    constexpr int PD = HD / PASSES;
    constexpr int PB = 16 / PASSES;

    const int total_i = G * (PD / 4);
    const int loop_end = (total_i + THREADS - 1) & ~(THREADS - 1);

#pragma unroll
    for (int pass = 0; pass < PASSES; ++pass) {
        if (pass > 0) __syncthreads();
#pragma unroll
        for (int bi = 0; bi < PB; ++bi) {
            const int b = pass * PB + bi;
            float* r0 = mrg + ((size_t) warp * G + gid) * OSTRIDE;
            float* r1 = mrg + ((size_t) warp * G + gid + 8) * OSTRIDE;
            if constexpr (KIND == KV3_FP16) {
                const int dl = 16 * bi + 2 * lid;
                if (gid < G) {
                    *reinterpret_cast<float2*>(r0 + dl) = make_float2(o[b][0][0] * f0, o[b][0][1] * f0);
                    *reinterpret_cast<float2*>(r0 + dl + 8) = make_float2(o[b][1][0] * f0, o[b][1][1] * f0);
                }
                if (gid + 8 < G) {
                    *reinterpret_cast<float2*>(r1 + dl) = make_float2(o[b][0][2] * f1, o[b][0][3] * f1);
                    *reinterpret_cast<float2*>(r1 + dl + 8) = make_float2(o[b][1][2] * f1, o[b][1][3] * f1);
                }
            } else {
                const int dl = 16 * bi + 4 * lid;
                if (gid < G) {
                    *reinterpret_cast<float4*>(r0 + dl) =
                        make_float4(o[b][0][0] * f0, o[b][1][0] * f0, o[b][0][1] * f0, o[b][1][1] * f0);
                }
                if (gid + 8 < G) {
                    *reinterpret_cast<float4*>(r1 + dl) =
                        make_float4(o[b][0][2] * f1, o[b][1][2] * f1, o[b][0][3] * f1, o[b][1][3] * f1);
                }
            }
        }
        __syncthreads();

        for (int i = t; i < loop_end; i += THREADS) {
            float4 out_v = make_float4(0.f, 0.f, 0.f, 0.f);
            int r = 0, d = 0;
            if (i < total_i) {
                r = i / (PD / 4);
                const int dl = (i % (PD / 4)) * 4;
                d = pass * PD + dl;
                float Mr = NEG_M;
#pragma unroll
                for (int w = 0; w < NWARP; ++w) Mr = fmaxf(Mr, S.mw[w][r]);
                float L = 0.0f;
                float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
                for (int w = 0; w < NWARP; ++w) {
                    const float mw = S.mw[w][r];
                    L += (mw == NEG_M || Mr == NEG_M) ? 0.0f : S.lw[w][r] * ex2_ftz(mw - Mr);
                    const float4 v = *reinterpret_cast<const float4*>(mrg + ((size_t) w * G + r) * OSTRIDE + dl);
                    acc.x += v.x;
                    acc.y += v.y;
                    acc.z += v.z;
                    acc.w += v.w;
                }
                const float inv = L > 0.0f ? 1.0f / L : 0.0f;
                out_v = make_float4(acc.x * inv, acc.y * inv, acc.z * inv, acc.w * inv);
                if constexpr (GATE) {
                    const float4 g = *reinterpret_cast<const float4*>(qf + (size_t) r * (2 * HD) + d);
                    out_v = make_float4(gate_fast(out_v.x, g.x), gate_fast(out_v.y, g.y),
                                        gate_fast(out_v.z, g.z), gate_fast(out_v.w, g.w));
                }
                if (attn) *reinterpret_cast<float4*>(attn + (size_t) r * HD + d) = out_v;
            }
            if constexpr (GATE) {
                if (q8_out) {
                    // 8 consecutive lanes hold 8 * float4 = 32 consecutive dims = 1 Q8_1 block.
                    float amax = fmaxf(fmaxf(fabsf(out_v.x), fabsf(out_v.y)),
                                       fmaxf(fabsf(out_v.z), fabsf(out_v.w)));
                    float sum = (out_v.x + out_v.y) + (out_v.z + out_v.w);
#pragma unroll
                    for (int o_s = 4; o_s > 0; o_s >>= 1) {
                        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o_s));
                        sum += __shfl_xor_sync(0xffffffffu, sum, o_s);
                    }
                    if (i < total_i) {
                        const float d_q = strata::kernels::q8_1_finite(strata::kernels::q81_div(amax, 127.0f));
                        QB* qb = q8_out + ((size_t) r * HD + d) / 32;
                        const int sub = (d & 31) >> 2;
                        qb->qs[4 * sub + 0] = strata::kernels::q8_1_quant(out_v.x, d_q, amax);
                        qb->qs[4 * sub + 1] = strata::kernels::q8_1_quant(out_v.y, d_q, amax);
                        qb->qs[4 * sub + 2] = strata::kernels::q8_1_quant(out_v.z, d_q, amax);
                        qb->qs[4 * sub + 3] = strata::kernels::q8_1_quant(out_v.w, d_q, amax);
                        if (sub == 0) qb->ds = strata::kernels::q8_1_ds(d_q, sum);
                    }
                }
            }
        }
    }
#endif
}

// ============================================================================
// 2. Split-K Decode: attn_chunk_v2 + attn_merge_v2 (FP16, Kvq8, Unrotated NVFP4)
// ============================================================================

constexpr int DEC_CHUNK = 64;
constexpr int DEC_THREADS = 256;
constexpr int DEC_WARPS = DEC_THREADS / 32;

template <int KV_MODE, int G_MAX>
struct ChunkSmem {
    static constexpr int ROW = (KV_MODE == 0) ? (HD * 2) : (KV_MODE == 2 || KV_MODE == 3) ? NV4_ROWB : HD;
    static constexpr int NS = (KV_MODE == 1) ? NSC_Q8 : 1;
    alignas(16) unsigned char k[DEC_CHUNK][ROW];
    alignas(16) unsigned char v[DEC_CHUNK][ROW];
    alignas(16) uint16_t ks[DEC_CHUNK][NS];
    alignas(16) uint16_t vs[DEC_CHUNK][NS];
    float sp[G_MAX][DEC_CHUNK];
    alignas(16) float spt[DEC_CHUNK][G_MAX];
    long long row[DEC_CHUNK];
};

struct DecV3Args {
    const float* q;
    const uint16_t* k_f16;
    const uint16_t* v_f16;
    const int8_t* k_q8;
    const uint16_t* k_sc;
    const int8_t* v_q8;
    const uint16_t* v_sc;
    size_t q8_cs;
    size_t q8_ss;
    const uint8_t* k_nv4;
    const uint8_t* v_nv4;
    const int32_t* sel_ids;
    const int32_t* sel_count;
    int sel_cap;
    int n_head;
    int n_kv;
    int G;
    int n_chunks;
    int ring;
    int n_rows;
    long long stride;
    float scale;
    float* scratch;
    float* out;
    const float* qg;
    QB* q8_out;
};

__device__ __forceinline__ float reduce8(const float (&part)[8], int lane) {
    float r4[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const bool hi = (lane & 16) != 0;
        r4[i] = (hi ? part[i + 4] : part[i]) + __shfl_xor_sync(0xffffffffu, hi ? part[i] : part[i + 4], 16);
    }
    float r2[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const bool hi = (lane & 8) != 0;
        r2[i] = (hi ? r4[i + 2] : r4[i]) + __shfl_xor_sync(0xffffffffu, hi ? r4[i] : r4[i + 2], 8);
    }
    const bool hi4 = (lane & 4) != 0;
    float r1 = (hi4 ? r2[1] : r2[0]) + __shfl_xor_sync(0xffffffffu, hi4 ? r2[0] : r2[1], 4);
    r1 += __shfl_xor_sync(0xffffffffu, r1, 2);
    return r1 + __shfl_xor_sync(0xffffffffu, r1, 1);
}

__device__ __forceinline__ float reduce16(const float (&part)[16], int lane) {
    float r8[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const bool hi = (lane & 16) != 0;
        r8[i] = (hi ? part[i + 8] : part[i]) + __shfl_xor_sync(0xffffffffu, hi ? part[i] : part[i + 8], 16);
    }
    float r4[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const bool hi = (lane & 8) != 0;
        r4[i] = (hi ? r8[i + 4] : r8[i]) + __shfl_xor_sync(0xffffffffu, hi ? r8[i] : r8[i + 4], 8);
    }
    float r2[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const bool hi = (lane & 4) != 0;
        r2[i] = (hi ? r4[i + 2] : r4[i]) + __shfl_xor_sync(0xffffffffu, hi ? r4[i] : r4[i + 2], 4);
    }
    const bool hi2 = (lane & 2) != 0;
    const float r1 = (hi2 ? r2[1] : r2[0]) + __shfl_xor_sync(0xffffffffu, hi2 ? r2[0] : r2[1], 2);
    return r1 + __shfl_xor_sync(0xffffffffu, r1, 1);
}

template <int KV_MODE, int G_MAX>
__device__ __forceinline__ void k8_from_chunk(const ChunkSmem<KV_MODE, G_MAX>& sm, int c, int d0, float* out) {
    if constexpr (KV_MODE == 0) {
        const uint4 raw = *reinterpret_cast<const uint4*>(&sm.k[c][d0 * 2]);
        const __half2* h2 = reinterpret_cast<const __half2*>(&raw);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 f = __half22float2(h2[j]);
            out[2 * j] = f.x;
            out[2 * j + 1] = f.y;
        }
    } else if constexpr (KV_MODE == 2) {
        const uint32_t w = *reinterpret_cast<const uint32_t*>(&sm.k[c][d0 >> 1]);
        const uint8_t sb = sm.k[c][128 + (d0 >> 4)];
        const __half2 s2 = __half2half2(__low2half(poly_ue4m3x2_to_h2(sb)));
        uint32_t h[4];
        poly_e2m1x8_f16x2(w, h);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const __half2 prod = __hmul2(*reinterpret_cast<const __half2*>(&h[j]), s2);
            const float2 f = __half22float2(prod);
            out[2 * j] = f.x;
            out[2 * j + 1] = f.y;
        }
    } else if constexpr (KV_MODE == 3) {
        const int blk = d0 >> 5;
        const int in_b = d0 & 31;
        const unsigned char* bp = &sm.k[c][blk * 18];
        const uint16_t db = (uint16_t) bp[0] | ((uint16_t) bp[1] << 8);
        const float sc = kv_q8_finite_f32(db);
        const int qoff = 2 + (in_b & 15);
        const bool hi = (in_b >= 16);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const uint8_t byte = bp[qoff + j];
            const int qv = hi ? (int) (byte >> 4) : (int) (byte & 0x0Fu);
            out[j] = (float) (qv - 8) * sc;
        }
    } else {
        const float sc = kv_q8_finite_f32(sm.ks[c][d0 >> 5]);
        const uint2 raw = *reinterpret_cast<const uint2*>(&sm.k[c][d0]);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const uint32_t word = (j < 4) ? raw.x : raw.y;
            const int8_t code = (int8_t) ((word >> (8 * (j & 3))) & 0xffu);
            out[j] = (float) code * sc;
        }
    }
}

template <int KV_MODE, int G_MAX>
__global__ void __launch_bounds__(DEC_THREADS, (KV_MODE != 0 && G_MAX <= 8) ? 2 : 1)
attn_chunk_v2_kernel(DecV3Args a) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    extern __shared__ __align__(16) unsigned char smem_raw[];
    ChunkSmem<KV_MODE, G_MAX>& sm = *reinterpret_cast<ChunkSmem<KV_MODE, G_MAX>*>(smem_raw);
    pdl_trigger();
    pdl_wait();
    const int chunk = blockIdx.x, kvh = blockIdx.y, qi = blockIdx.z;
    const int G = a.G;
    const int n_kv = a.n_kv;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int c0 = chunk * DEC_CHUNK;
    const int32_t* ids = a.sel_ids + (size_t) qi * a.sel_cap;
    const int cell = (t < DEC_CHUNK && c0 + t < a.sel_cap) ? ids[c0 + t] : -1;
    const int n_ids = a.sel_count[qi];

    const float* q = a.q + ((size_t) qi * a.n_head + (size_t) kvh * G) * HD;
    float qr[G_MAX][8];
#pragma unroll
    for (int h = 0; h < G_MAX; ++h) {
        if (h < G) {
            const float4 qa = *reinterpret_cast<const float4*>(q + (size_t) h * HD + lane * 8);
            const float4 qb = *reinterpret_cast<const float4*>(q + (size_t) h * HD + lane * 8 + 4);
            qr[h][0] = qa.x; qr[h][1] = qa.y; qr[h][2] = qa.z; qr[h][3] = qa.w;
            qr[h][4] = qb.x; qr[h][5] = qb.y; qr[h][6] = qb.z; qr[h][7] = qb.w;
        } else {
#pragma unroll
            for (int e = 0; e < 8; ++e) qr[h][e] = 0.0f;
        }
    }

    const int n_here = min(DEC_CHUNK, n_ids - c0);
    if (n_here <= 0) return;

    float* part_acc = a.scratch + (size_t) qi * (size_t) a.stride;
    float* part_m = part_acc + (size_t) a.n_chunks * a.n_head * HD;
    float* part_l = part_m + (size_t) a.n_chunks * a.n_head;
    const int slot = kvh * a.n_chunks + chunk;

    if (t < DEC_CHUNK) {
        long long r = -1;
        if (t < n_here && cell >= 0) r = a.ring > 0 ? (long long) (cell % a.ring) : (long long) cell;
        sm.row[t] = r;
    }
    __syncthreads();

    constexpr int ROW = ChunkSmem<KV_MODE, G_MAX>::ROW;
    constexpr int PER = ROW / 16;
    for (int i = t; i < DEC_CHUNK * PER; i += DEC_THREADS) {
        const int c = i / PER, j = i % PER;
        const long long r = sm.row[c];
        if (r < 0) {
            *reinterpret_cast<uint4*>(&sm.v[c][j * 16]) = make_uint4(0, 0, 0, 0);
            continue;
        }
        if constexpr (KV_MODE == 0) {
            const size_t off = ((size_t) r * n_kv + kvh) * HD;
            cp_async16(&sm.k[c][j * 16], reinterpret_cast<const unsigned char*>(a.k_f16 + off) + j * 16);
            cp_async16(&sm.v[c][j * 16], reinterpret_cast<const unsigned char*>(a.v_f16 + off) + j * 16);
        } else if constexpr (KV_MODE == 2) {
            const size_t off = ((size_t) r * n_kv + kvh) * NV4_ROWB;
            cp_async16(&sm.k[c][j * 16], a.k_nv4 + off + j * 16);
            cp_async16(&sm.v[c][j * 16], a.v_nv4 + off + j * 16);
        } else {
            const size_t off = (size_t) r * a.q8_cs + (size_t) kvh * HD;
            cp_async16(&sm.k[c][j * 16], a.k_q8 + off + j * 16);
            cp_async16(&sm.v[c][j * 16], a.v_q8 + off + j * 16);
        }
    }
    if constexpr (KV_MODE == 1) {
        if (t < 2 * DEC_CHUNK) {
            const int c = t & (DEC_CHUNK - 1);
            const long long r = sm.row[c];
            if (r >= 0) {
                const size_t soff = (size_t) r * a.q8_ss + (size_t) kvh * NSC_Q8;
                if (t < DEC_CHUNK) cp_async16(&sm.ks[c][0], a.k_sc + soff);
                else cp_async16(&sm.vs[c][0], a.v_sc + soff);
            } else if (t >= DEC_CHUNK) {
                *reinterpret_cast<uint4*>(&sm.vs[c][0]) = make_uint4(0, 0, 0, 0);
            }
        }
    }
    cp_async_wait_all();
    __syncthreads();

    // Scores: two cells per warp pass with reduce-scatter across heads.
    constexpr int NC = 2;
#pragma unroll 1
    for (int i = 0; i < DEC_CHUNK / DEC_WARPS; i += NC) {
        int cc[NC];
        bool ok[NC];
#pragma unroll
        for (int j = 0; j < NC; ++j) {
            cc[j] = warp + DEC_WARPS * (i + j);
            ok[j] = cc[j] < n_here && sm.row[cc[j]] >= 0;
        }
        float kk[NC][8];
#pragma unroll
        for (int j = 0; j < NC; ++j) {
            if (ok[j]) k8_from_chunk<KV_MODE, G_MAX>(sm, cc[j], lane * 8, kk[j]);
            else {
#pragma unroll
                for (int e = 0; e < 8; ++e) kk[j][e] = 0.0f;
            }
        }
        float pp[NC][G_MAX];
#pragma unroll
        for (int h = 0; h < G_MAX; ++h) {
#pragma unroll
            for (int j = 0; j < NC; ++j) {
                pp[j][h] = kk[j][0] * qr[h][0] + kk[j][1] * qr[h][1] + kk[j][2] * qr[h][2] + kk[j][3] * qr[h][3] +
                           kk[j][4] * qr[h][4] + kk[j][5] * qr[h][5] + kk[j][6] * qr[h][6] + kk[j][7] * qr[h][7];
            }
        }
#pragma unroll
        for (int j = 0; j < NC; ++j) {
            if constexpr (G_MAX == 8) {
                const float sj = reduce8(pp[j], lane);
                const int hd = (lane >> 2) & 7;
                if (ok[j]) {
                    if ((lane & 3) == 0 && hd < G) sm.sp[hd][cc[j]] = sj * a.scale;
                } else if (lane < G) {
                    sm.sp[lane][cc[j]] = neg_inf();
                }
            } else {
                const float sj = reduce16(pp[j], lane);
                const int hd = ((lane >> 4) & 1) * 8 + ((lane >> 3) & 1) * 4 + ((lane >> 2) & 1) * 2 +
                               ((lane >> 1) & 1);
                if (ok[j]) {
                    if ((lane & 1) == 0 && hd < G) sm.sp[hd][cc[j]] = sj * a.scale;
                } else if (lane < G) {
                    sm.sp[lane][cc[j]] = neg_inf();
                }
            }
        }
    }
    __syncthreads();

    // Per-head chunk max and exp-sum (NaN-safe).
    {
        const float NEG = neg_inf();
        const bool ok0 = lane < n_here && sm.row[lane] >= 0;
        const bool ok1 = lane + 32 < n_here && sm.row[lane + 32] >= 0;
        for (int pass = 0; pass < (G_MAX + DEC_WARPS - 1) / DEC_WARPS; ++pass) {
            const int h = warp + pass * DEC_WARPS;
            if (h >= G) continue;
            const float x0 = ok0 ? sm.sp[h][lane] : NEG;
            const float x1 = ok1 ? sm.sp[h][lane + 32] : NEG;
            const float m = warp_max(fmaxf(x0, x1));
            const float e0 = (ok0 && m > NEG) ? __expf(x0 - m) : 0.0f;
            const float e1 = (ok1 && m > NEG) ? __expf(x1 - m) : 0.0f;
            sm.spt[lane][h] = e0;
            sm.spt[lane + 32][h] = e1;
            const float l = warp_sum(e0 + e1);
            if (lane == 0) {
                part_m[slot * G + h] = m;
                part_l[slot * G + h] = l;
            }
        }
    }
    __syncthreads();

    if (t >= HD / 2) return;
    float acc[G_MAX][2];
#pragma unroll
    for (int i = 0; i < G_MAX; ++i) acc[i][0] = acc[i][1] = 0.0f;
#pragma unroll 8
    for (int c = 0; c < DEC_CHUNK; ++c) {
        float v0, v1;
        if constexpr (KV_MODE == 0) {
            const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&sm.v[c][t * 4]));
            v0 = f.x;
            v1 = f.y;
        } else if constexpr (KV_MODE == 2) {
            // Contiguous-pair NVFP4-G16: byte t holds elems {2*t, 2*t+1} directly!
            const uint32_t h2 = poly_e2m1x2_f16x2(sm.v[c][t]);
            const __half2 s2 = __half2half2(__low2half(poly_ue4m3x2_to_h2(sm.v[c][128 + (t >> 3)])));
            const float2 f = __half22float2(__hmul2(*reinterpret_cast<const __half2*>(&h2), s2));
            v0 = f.x;
            v1 = f.y;
        } else {
            const float sc = kv_q8_finite_f32(sm.vs[c][t >> 4]);
            const uint16_t raw = *reinterpret_cast<const uint16_t*>(&sm.v[c][t * 2]);
            v0 = (float) (int8_t) (raw & 0xff) * sc;
            v1 = (float) (int8_t) (raw >> 8) * sc;
        }
#pragma unroll
        for (int i = 0; i < G_MAX; ++i) {
            if (i < G) {
                const float wi = sm.spt[c][i];
                acc[i][0] = fmaf(wi, v0, acc[i][0]);
                acc[i][1] = fmaf(wi, v1, acc[i][1]);
            }
        }
    }
#pragma unroll
    for (int i = 0; i < G_MAX; ++i) {
        if (i < G) {
            *reinterpret_cast<float2*>(&part_acc[((size_t) slot * G + i) * HD + 2 * t]) =
                make_float2(acc[i][0], acc[i][1]);
        }
    }
#endif
}

template <bool LOG2_DOMAIN>
__global__ void __launch_bounds__(DEC_THREADS)
qsa_merge_v2_kernel(DecV3Args a, int span_cells) {
    extern __shared__ __align__(16) float msm[];
    float* s_w = msm;
    float* s_l = msm + a.n_chunks;
    __shared__ float s_red[DEC_WARPS];
    pdl_trigger();
    pdl_wait();
    const int h = blockIdx.x, qi = blockIdx.y, d = threadIdx.x;
    const int G = a.G;
    const float* part_acc = a.scratch + (size_t) qi * (size_t) a.stride;
    const float* part_m = part_acc + (size_t) a.n_chunks * a.n_head * HD;
    const float* part_l = part_m + (size_t) a.n_chunks * a.n_head;
    const int n_ids = a.sel_count[qi];
    const int nc = (n_ids > 0) ? min(a.n_chunks, (n_ids + span_cells - 1) / span_cells) : 0;
    const int kvh = h / G, hl = h % G;

    const float NEG = neg_inf();
    float mx = NEG;
    for (int c = d; c < nc; c += DEC_THREADS) {
        const int slot = kvh * a.n_chunks + c;
        const float m = part_m[slot * G + hl];
        const float l = part_l[slot * G + hl];
        s_w[c] = m;
        s_l[c] = l;
        if (l > 0.0f) mx = fmaxf(mx, m);
    }

    constexpr int PRE = 36;
    const float* pa = part_acc + ((size_t) (kvh * a.n_chunks) * G + hl) * HD + d;
    const size_t cs = (size_t) G * HD;
    float xp[PRE];
#pragma unroll
    for (int j = 0; j < PRE; ++j) xp[j] = (j < nc) ? pa[(size_t) j * cs] : 0.0f;

    mx = warp_max(mx);
    if ((d & 31) == 0) s_red[d >> 5] = mx;
    __syncthreads();
    float M = s_red[0];
#pragma unroll
    for (int w = 1; w < DEC_WARPS; ++w) M = fmaxf(M, s_red[w]);

    for (int c = d; c < nc; c += DEC_THREADS) {
        if (s_l[c] > 0.0f && M > NEG && s_w[c] > NEG) {
            s_w[c] = LOG2_DOMAIN ? ex2_ftz(s_w[c] - M) : __expf(s_w[c] - M);
        } else {
            s_w[c] = 0.0f;
        }
    }
    __syncthreads();

    float L = 0.0f, acc = 0.0f;
#pragma unroll
    for (int j = 0; j < PRE; ++j) {
        if (j >= nc) break;
        const float w = s_w[j];
        if (w == 0.0f) continue;
        L = fmaf(s_l[j], w, L);
        acc = fmaf(xp[j], w, acc);
    }
    for (int c = PRE; c < nc; ++c) {
        const float w = s_w[c];
        if (w == 0.0f) continue;
        L = fmaf(s_l[c], w, L);
        acc = fmaf(pa[(size_t) c * cs], w, acc);
    }

    const float o = L > 0.0f ? acc / L : 0.0f;
    const size_t out_idx = ((size_t) qi * a.n_head + h) * HD + d;
    if (a.qg != nullptr) {
        const float raw = a.qg[((size_t) qi * a.n_head + h) * (2 * HD) + HD + d];
        const float gv = gate_fast(o, raw);
        if (a.out != nullptr) a.out[out_idx] = gv;
        if (a.q8_out != nullptr)
            q8_put_warp(a.q8_out + (size_t) qi * ((size_t) a.n_head * HD >> 5), h * HD + d, gv);
    } else if (a.out != nullptr) {
        a.out[out_idx] = o;
    }
}

// ============================================================================
// 3. Tensor Core verify_attn (G=8, HD=256) for FP16, Kvq8, AND Unrotated NVFP4
// ============================================================================

constexpr int VT = 32;
constexpr int VSPAN = 128;
constexpr int VTPS = VSPAN / VT;
constexpr int VROW = HD + 8;   // 264 halves = 528 B (16-byte aligned, bank-conflict-free for ldsm_x4)

template <int KV_MODE, int STG>
struct VSmem;

template <int STG>
struct VSmem<0, STG> {   // FP16: staged directly into bank-free VROW tiles (zero expand)
    alignas(16) __half k_tile[STG][VT][VROW];
    alignas(16) __half v_tile[STG][VT][VROW];
    long long row[VSPAN];
};

template <int STG>
struct VSmem<1, STG> {   // PolyStrata Kvq8: 8 FP16 scales/head + shared FP16 expand tile
    alignas(16) int8_t kc[STG][VT][HD];
    alignas(16) int8_t vc[STG][VT][HD];
    alignas(16) uint16_t ks[STG][VT][NSC_Q8];
    alignas(16) uint16_t vs[STG][VT][NSC_Q8];
    alignas(16) __half tile[VT][VROW];
    long long row[VSPAN];
};

template <int STG>
struct VSmem<2, STG> {   // PolyStrata Unrotated NVFP4-G16: 144 B/head + shared FP16 expand tile
    alignas(16) uint8_t kc[STG][VT][NV4_ROWB];
    alignas(16) uint8_t vc[STG][VT][NV4_ROWB];
    alignas(16) __half tile[VT][VROW];
    long long row[VSPAN];
};

template <int STG>
struct VSmem<3, STG> {   // PolyStrata Q4_0: 8 x 18 B = 144 B/head + shared FP16 expand tile
    alignas(16) uint8_t kc[STG][VT][NV4_ROWB];
    alignas(16) uint8_t vc[STG][VT][NV4_ROWB];
    alignas(16) __half tile[VT][VROW];
    long long row[VSPAN];
};

template <int RP>
struct VCombine {
    float acc[RP][8][HD];
    float m[RP][8];
    float l[RP][8];
};

__device__ __forceinline__ uint4 v_expand8_q8(uint2 packed, __half scale) {
    unsigned out[4];
    const __half2 s2 = __halves2half2(scale, scale);
    const unsigned bias = 0x64806480u;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const unsigned word = (i < 2 ? packed.x : packed.y) ^ 0x80808080u;
        const unsigned bits = __byte_perm(word, 0x64646464u, (i & 1) ? 0x4342 : 0x4140);
        const __half2 codes =
            __hsub2(*reinterpret_cast<const __half2*>(&bits), *reinterpret_cast<const __half2*>(&bias));
        const __half2 value = __hmul2(codes, s2);
        out[i] = *reinterpret_cast<const unsigned*>(&value);
    }
    return make_uint4(out[0], out[1], out[2], out[3]);
}

__device__ __forceinline__ uint4 v_expand8_nv4(uint32_t packed4, uint8_t scale_byte) {
    const __half2 s2 = __half2half2(__low2half(poly_ue4m3x2_to_h2(scale_byte)));
    uint32_t d[4];
    poly_e2m1x8_f16x2(packed4, d);
    unsigned out[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const __half2 v = __hmul2(*reinterpret_cast<const __half2*>(&d[i]), s2);
        out[i] = *reinterpret_cast<const unsigned*>(&v);
    }
    return make_uint4(out[0], out[1], out[2], out[3]);
}

__device__ __forceinline__ uint4 v_expand8_q4(const uint8_t* blk18, int sub) {
    const uint16_t db = (uint16_t) blk18[0] | ((uint16_t) blk18[1] << 8);
    const __half2 s2 = __half2half2(kv_q8_finite_half(db));
    const int qoff = 2 + ((sub & 1) << 3);
    const bool hi = (sub >= 2);
    unsigned out[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint8_t b0 = blk18[qoff + 2 * i];
        const uint8_t b1 = blk18[qoff + 2 * i + 1];
        const int c0 = hi ? ((int) (b0 >> 4) - 8) : ((int) (b0 & 0x0Fu) - 8);
        const int c1 = hi ? ((int) (b1 >> 4) - 8) : ((int) (b1 & 0x0Fu) - 8);
        const __half2 v = __hmul2(__halves2half2(__int2half_rn(c0), __int2half_rn(c1)), s2);
        out[i] = *reinterpret_cast<const unsigned*>(&v);
    }
    return make_uint4(out[0], out[1], out[2], out[3]);
}

// Compact TC verify_attn (G == 8, HD == 256) for FP16 (KV_MODE=0), Kvq8 (KV_MODE=1), and Unrotated NVFP4 (KV_MODE=2).
template <int KV_MODE, int RP, int NW, int STG>
__global__ void __launch_bounds__(32 * NW)
verify_attn_kernel(DecV3Args a) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    static_assert(NW >= 2 * RP && sizeof(VCombine<RP>) <= sizeof(VSmem<KV_MODE, STG>) && STG <= 4,
                  "verify_attn: shape");
    extern __shared__ __align__(16) unsigned char smem_raw[];
    VSmem<KV_MODE, STG>& sm = *reinterpret_cast<VSmem<KV_MODE, STG>*>(smem_raw);
    constexpr int NT = 32 * NW;
    pdl_trigger();
    pdl_wait();

    const int span = blockIdx.x, kvh = blockIdx.y, z = blockIdx.z;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5, gid = lane >> 2, lid = lane & 3;
    const int n_kv = a.n_kv;

    // Sparse QSA rows each have independent sel_ids[z], so each CTA serves row z (nr = 1).
    const int row = z;
    const int n_ids = a.sel_count[row];
    const int e0 = span * VSPAN;
    if (e0 >= n_ids) return;

    const int ntiles = min(VTPS, (n_ids - e0 + VT - 1) / VT);
    const int32_t* ids = a.sel_ids + (size_t) row * a.sel_cap;
    const int g = warp >> 1, w = warp & 1;   // g == 0 warps (w=0,1) run MMA; helper warps assist stage/expand
    const bool live = (g == 0);

    // Load 8 query heads into B operand registers (dims x 8 heads, FP16).
    uint32_t qf[HD / 16][2];
    if (live) {
        const float* q = a.q + ((size_t) row * a.n_head + (size_t) kvh * 8 + gid) * HD + 2 * lid;
#pragma unroll
        for (int k = 0; k < HD / 16; ++k) {
            const float2 x0 = *reinterpret_cast<const float2*>(q + 16 * k);
            const float2 x1 = *reinterpret_cast<const float2*>(q + 16 * k + 8);
            qf[k][0] = pack_h2(x0.x, x0.y);
            qf[k][1] = pack_h2(x1.x, x1.y);
        }
    }

    for (int j = t; j < ntiles * VT; j += NT) {
        const int e = e0 + j;
        long long r = -1;
        if (e < n_ids) {
            const int cell = ids[e];
            if (cell >= 0) r = a.ring > 0 ? (long long) (cell % a.ring) : (long long) cell;
        }
        sm.row[j] = r;
    }

    auto stage = [&](int i, bool key) {
        const long long* rr = sm.row + i * VT;
        if constexpr (KV_MODE == 0) {
            __half(*dst)[VROW] = key ? sm.k_tile[i % STG] : sm.v_tile[i % STG];
            const uint16_t* src = key ? a.k_f16 : a.v_f16;
            for (int j = t; j < VT * (HD / 8); j += NT) {
                const int c = j / (HD / 8), o = j % (HD / 8);
                const long long r = rr[c];
                if (r >= 0) {
                    const size_t off = ((size_t) r * n_kv + kvh) * HD + o * 8;
                    cp_async16(&dst[c][o * 8], src + off);
                } else {
                    *reinterpret_cast<uint4*>(&dst[c][o * 8]) = make_uint4(0, 0, 0, 0);
                }
            }
        } else if constexpr (KV_MODE == 1) {
            int8_t(*dst)[HD] = key ? sm.kc[i % STG] : sm.vc[i % STG];
            uint16_t(*dsc)[NSC_Q8] = key ? sm.ks[i % STG] : sm.vs[i % STG];
            const int8_t* src = key ? a.k_q8 : a.v_q8;
            const uint16_t* ssc = key ? a.k_sc : a.v_sc;
            for (int j = t; j < VT * (HD / 16); j += NT) {
                const int c = j / (HD / 16), o = j % (HD / 16);
                const long long r = rr[c];
                if (r >= 0) {
                    const size_t off = (size_t) r * a.q8_cs + (size_t) kvh * HD + o * 16;
                    cp_async16(&dst[c][o * 16], src + off);
                } else {
                    *reinterpret_cast<uint4*>(&dst[c][o * 16]) = make_uint4(0, 0, 0, 0);
                }
            }
            for (int c = t; c < VT; c += NT) {
                const long long r = rr[c];
                if (r >= 0) {
                    const size_t soff = (size_t) r * a.q8_ss + (size_t) kvh * NSC_Q8;
                    cp_async16(&dsc[c][0], ssc + soff);
                } else {
                    *reinterpret_cast<uint4*>(&dsc[c][0]) = make_uint4(0, 0, 0, 0);
                }
            }
        } else {
            uint8_t(*dst)[NV4_ROWB] = key ? sm.kc[i % STG] : sm.vc[i % STG];
            const uint8_t* src = key ? a.k_nv4 : a.v_nv4;
            constexpr int PER = NV4_ROWB / 16;   // 9 chunks of 16 B per row
            for (int j = t; j < VT * PER; j += NT) {
                const int c = j / PER, o = j % PER;
                const long long r = rr[c];
                if (r >= 0) {
                    const size_t off = ((size_t) r * n_kv + kvh) * NV4_ROWB + o * 16;
                    cp_async16(&dst[c][o * 16], src + off);
                } else {
                    *reinterpret_cast<uint4*>(&dst[c][o * 16]) = make_uint4(0, 0, 0, 0);
                }
            }
        }
    };

    auto expand = [&](int i, bool key) {
        if constexpr (KV_MODE == 1) {
            const int8_t(*src)[HD] = key ? sm.kc[i % STG] : sm.vc[i % STG];
            const uint16_t(*sc)[NSC_Q8] = key ? sm.ks[i % STG] : sm.vs[i % STG];
            for (int j = t; j < VT * (HD / 8); j += NT) {
                const int c = j / (HD / 8), o = j % (HD / 8);
                const uint2 packed = *reinterpret_cast<const uint2*>(&src[c][o * 8]);
                *reinterpret_cast<uint4*>(&sm.tile[c][o * 8]) =
                    v_expand8_q8(packed, kv_q8_finite_half(sc[c][o >> 2]));
            }
        } else if constexpr (KV_MODE == 2) {
            const uint8_t(*src)[NV4_ROWB] = key ? sm.kc[i % STG] : sm.vc[i % STG];
            for (int j = t; j < VT * (HD / 8); j += NT) {
                const int c = j / (HD / 8), o = j % (HD / 8);
                const uint32_t packed4 = *reinterpret_cast<const uint32_t*>(&src[c][o * 4]);
                const uint8_t sb = src[c][128 + (o >> 1)];
                *reinterpret_cast<uint4*>(&sm.tile[c][o * 8]) = v_expand8_nv4(packed4, sb);
            }
        }
    };

    const float scale_log2 = a.scale * 1.4426950408889634f;
    const float NEG = neg_inf();
    float acc[HD / 16][4];
#pragma unroll
    for (int n_i = 0; n_i < HD / 16; ++n_i) acc[n_i][0] = acc[n_i][1] = acc[n_i][2] = acc[n_i][3] = 0.0f;
    float m_run[2] = {NEG, NEG}, l_run[2] = {0.0f, 0.0f};

    __syncthreads();
    const int pro = min(STG, ntiles);
    for (int j = 0; j < pro; ++j) {
        stage(j, true);
        cp_async_commit();
        stage(j, false);
        cp_async_commit();
    }

#pragma unroll 1
    for (int i = 0; i < ntiles; ++i) {
        const int issued = 2 * min(ntiles, STG + i);
        const bool more = (i + STG) < ntiles;
        v_wait(issued - (2 * i + 1));
        __syncthreads();
        if constexpr (KV_MODE != 0) {
            expand(i, true);
            __syncthreads();
            if (more) {
                stage(i + STG, true);
                cp_async_commit();
            }
        }

        const __half(*k_src)[VROW] = [&]() {
            if constexpr (KV_MODE == 0) return sm.k_tile[i % STG];
            else return sm.tile;
        }();

        uint32_t pb[2] = {0u, 0u};
        float al[2] = {1.0f, 1.0f};
        if (live) {
            float sq[4][4] = {};
#pragma unroll
            for (int k = 0; k < HD / 16; ++k) {
                uint32_t af[4];
                ldsm_x4(af, smem_addr(&k_src[w * 16 + (lane & 7) + ((lane >> 3) & 1) * 8][k * 16 + (lane >> 4) * 8]));
                mma16816_2(sq[k & 3], af, qf[k][0], qf[k][1]);
            }
            float sc[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) sc[j] = (sq[0][j] + sq[1][j]) + (sq[2][j] + sq[3][j]);

            const int eb = e0 + i * VT + w * 16 + gid;
            const bool v0 = eb < n_ids && sm.row[i * VT + w * 16 + gid] >= 0;
            const bool v1 = eb + 8 < n_ids && sm.row[i * VT + w * 16 + gid + 8] >= 0;
            const float x0 = v0 ? sc[0] * scale_log2 : NEG;
            const float x1 = v0 ? sc[1] * scale_log2 : NEG;
            const float x2 = v1 ? sc[2] * scale_log2 : NEG;
            const float x3 = v1 ? sc[3] * scale_log2 : NEG;
            float mx0 = fmaxf(x0, x2), mx1 = fmaxf(x1, x3);
#pragma unroll
            for (int o_s = 4; o_s <= 16; o_s <<= 1) {
                mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, o_s));
                mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, o_s));
            }
            const float mn0 = fmaxf(m_run[0], mx0), mn1 = fmaxf(m_run[1], mx1);
            const float b0 = mn0 == NEG ? 0.0f : mn0;
            const float b1 = mn1 == NEG ? 0.0f : mn1;
            al[0] = (m_run[0] == NEG || mn0 == NEG) ? (mn0 == NEG ? 1.0f : 0.0f) : ex2_ftz(m_run[0] - mn0);
            al[1] = (m_run[1] == NEG || mn1 == NEG) ? (mn1 == NEG ? 1.0f : 0.0f) : ex2_ftz(m_run[1] - mn1);
            m_run[0] = mn0;
            m_run[1] = mn1;
            const float p0 = v0 ? ex2_ftz(x0 - b0) : 0.0f;
            const float p1 = v0 ? ex2_ftz(x1 - b1) : 0.0f;
            const float p2 = v1 ? ex2_ftz(x2 - b0) : 0.0f;
            const float p3 = v1 ? ex2_ftz(x3 - b1) : 0.0f;
            l_run[0] = fmaf(l_run[0], al[0], p0 + p2);
            l_run[1] = fmaf(l_run[1], al[1], p1 + p3);

            const uint32_t pk0 = pack_h2(p0, p1), pk1 = pack_h2(p2, p3);
            const int src = lid * 8 + gid / 2;
            const unsigned sel = (gid & 1) ? 0x7632u : 0x5410u;
            pb[0] = __byte_perm(__shfl_sync(0xffffffffu, pk0, src), __shfl_sync(0xffffffffu, pk0, src + 4), sel);
            pb[1] = __byte_perm(__shfl_sync(0xffffffffu, pk1, src), __shfl_sync(0xffffffffu, pk1, src + 4), sel);
        }

        if constexpr (KV_MODE == 0) {
            v_wait(issued - (2 * i + 2));
            __syncthreads();   // k_tile[i % STG] fully consumed, v_tile[i % STG] ready
            if (more) {
                stage(i + STG, true);
                cp_async_commit();
            }
        } else {
            v_wait(issued + (more ? 1 : 0) - (2 * i + 2));
            __syncthreads();
            expand(i, false);
            __syncthreads();
            if (more) {
                stage(i + STG, false);
                cp_async_commit();
            }
        }

        const __half(*v_src)[VROW] = [&]() {
            if constexpr (KV_MODE == 0) return sm.v_tile[i % STG];
            else return sm.tile;
        }();

        if (live) {
#pragma unroll
            for (int n_i = 0; n_i < HD / 16; ++n_i) {
                acc[n_i][0] *= al[0];
                acc[n_i][1] *= al[1];
                acc[n_i][2] *= al[0];
                acc[n_i][3] *= al[1];
                uint32_t af[4];
                ldsm_x4_t(af, smem_addr(&v_src[w * 16 + (lane & 7) + (lane >> 4) * 8]
                                              [n_i * 16 + ((lane >> 3) & 1) * 8]));
                mma16816_2(acc[n_i], af, pb[0], pb[1]);
            }
        }

        if constexpr (KV_MODE == 0) {
            __syncthreads();   // v_tile[i % STG] fully consumed before staging i + STG
            if (more) {
                stage(i + STG, false);
                cp_async_commit();
            }
        }
    }
    cp_async_wait<0>();

    if (live) {
#pragma unroll
        for (int o_s = 4; o_s <= 16; o_s <<= 1) {
            l_run[0] += __shfl_xor_sync(0xffffffffu, l_run[0], o_s);
            l_run[1] += __shfl_xor_sync(0xffffffffu, l_run[1], o_s);
        }
    }

    VCombine<RP>& cb = *reinterpret_cast<VCombine<RP>*>(smem_raw);
    __syncthreads();
    if (live && w == 1) {
#pragma unroll
        for (int n_i = 0; n_i < HD / 16; ++n_i) {
            cb.acc[0][2 * lid][16 * n_i + gid] = acc[n_i][0];
            cb.acc[0][2 * lid + 1][16 * n_i + gid] = acc[n_i][1];
            cb.acc[0][2 * lid][16 * n_i + gid + 8] = acc[n_i][2];
            cb.acc[0][2 * lid + 1][16 * n_i + gid + 8] = acc[n_i][3];
        }
        if (gid == 0) {
            cb.m[0][2 * lid] = m_run[0];
            cb.m[0][2 * lid + 1] = m_run[1];
            cb.l[0][2 * lid] = l_run[0];
            cb.l[0][2 * lid + 1] = l_run[1];
        }
    }
    __syncthreads();
    if (!live || w != 0) return;

    float w0[2], w1[2], mc[2];
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const float m1 = cb.m[0][2 * lid + j], l1 = cb.l[0][2 * lid + j];
        mc[j] = fmaxf(m_run[j], m1);
        w0[j] = (l_run[j] > 0.0f && mc[j] > NEG) ? ex2_ftz(m_run[j] - mc[j]) : 0.0f;
        w1[j] = (l1 > 0.0f && mc[j] > NEG) ? ex2_ftz(m1 - mc[j]) : 0.0f;
        l_run[j] = fmaf(l1, w1[j], l_run[j] * w0[j]);
    }

    float* part_acc = a.scratch + (size_t) row * (size_t) a.stride;
    float* part_m = part_acc + (size_t) a.n_chunks * a.n_head * HD;
    float* part_l = part_m + (size_t) a.n_chunks * a.n_head;
    const int slot = kvh * a.n_chunks + span;
    float* pa = part_acc + (size_t) slot * 8 * HD;
#pragma unroll
    for (int n_i = 0; n_i < HD / 16; ++n_i) {
        pa[(2 * lid) * HD + 16 * n_i + gid] = fmaf(cb.acc[0][2 * lid][16 * n_i + gid], w1[0], acc[n_i][0] * w0[0]);
        pa[(2 * lid + 1) * HD + 16 * n_i + gid] =
            fmaf(cb.acc[0][2 * lid + 1][16 * n_i + gid], w1[1], acc[n_i][1] * w0[1]);
        pa[(2 * lid) * HD + 16 * n_i + gid + 8] =
            fmaf(cb.acc[0][2 * lid][16 * n_i + gid + 8], w1[0], acc[n_i][2] * w0[0]);
        pa[(2 * lid + 1) * HD + 16 * n_i + gid + 8] =
            fmaf(cb.acc[0][2 * lid + 1][16 * n_i + gid + 8], w1[1], acc[n_i][3] * w0[1]);
    }
    if (gid == 0) {
        part_m[slot * 8 + 2 * lid] = mc[0];
        part_m[slot * 8 + 2 * lid + 1] = mc[1];
        part_l[slot * 8 + 2 * lid] = l_run[0];
        part_l[slot * 8 + 2 * lid + 1] = l_run[1];
    }
#endif
}

// ============================================================================
// 4. QSA Prompt Block-Union Attention (ULIMIT = 2048, PR #1964)
//    Eight adjacent queries share one CTA per KV head (G == 8, HD == 256):
//    walks the ascending 4-cell block union once for FP16, Kvq8, or unrotated
//    NVFP4-G16, seamlessly falling back to prompt_attn_warp_kernel per tile
//    whenever the tile's union exceeds `limit` (<= 2048).
// ============================================================================

__device__ __forceinline__ int swz_u(int row, int col) { return col ^ ((row & 7) << 3); }

__global__ void __launch_bounds__(256)
q4_qsa_union_build_kernel(const int32_t* __restrict__ ids, const int32_t* __restrict__ sel_count,
                          int n_q, int sel_cap, int limit, UnionTile* __restrict__ tiles) {
    __shared__ unsigned bits[UWORDS];
    __shared__ int pre[UWORDS];
    __shared__ int wsum[8], wmax[8];

    const int t = static_cast<int>(threadIdx.x);
    const int lane = t & 31;
    const int w = t >> 5;
    const int q = static_cast<int>(blockIdx.x) * UQ + w;
    const int n = (q < n_q) ? __ldg(sel_count + q) : 0;
    const int32_t* my = ids + static_cast<size_t>(q) * sel_cap;
    UnionTile& tile = tiles[blockIdx.x];

    int my_hi = -1;
    for (int i = lane; i < n; i += 32) {
        const int c = __ldg(my + i);
        if (c >= 0) my_hi = max(my_hi, c >> 2);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) my_hi = max(my_hi, __shfl_xor_sync(0xffffffffu, my_hi, o));
    const bool my_live = (my_hi >= 0 && n > 0);
    if (lane == 0) wmax[w] = my_hi;
    __syncthreads();

    int hi = -1;
#pragma unroll
    for (int i = 0; i < 8; ++i) hi = max(hi, wmax[i]);

    int base = 0;
    for (int b0 = 0; b0 <= hi; b0 += UWIN) {
        const int nw = min(UWORDS, ((hi - b0) >> 5) + 1);
        for (int i = t; i < nw; i += 256) bits[i] = 0u;
        __syncthreads();

        for (int i = lane; i < n; i += 32) {
            const int cell = __ldg(my + i);
            if (cell >= 0) {
                const int b = (cell >> 2) - b0;
                if (b >= 0 && b < UWIN) atomicOr(&bits[b >> 5], 1u << (b & 31));
            }
        }
        __syncthreads();

        int c[4], s = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int i = t * 4 + j;
            c[j] = (i < nw) ? __popc(bits[i]) : 0;
            s += c[j];
        }
        int inc = s;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int v = __shfl_up_sync(0xffffffffu, inc, o);
            if (lane >= o) inc += v;
        }
        if (lane == 31) wsum[w] = inc;
        __syncthreads();

        int wb = 0, total = 0;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            wb += (i < w) ? wsum[i] : 0;
            total += wsum[i];
        }
        if (base + total > limit) {
            if (t == 0) {
                tile.count = UFALLBACK;
                tile.live = 0u;
            }
            return;
        }

        int run = base + wb + inc - s;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int i = t * 4 + j;
            if (i < nw) {
                pre[i] = run;
                unsigned m = bits[i];
                int r = run;
                while (m) {
                    const int bit = __ffs(m) - 1;
                    m &= m - 1;
                    if (r < ULIMIT_MAX) tile.blocks[r] = UnionBlock{b0 + i * 32 + bit, 0u};
                    ++r;
                }
            }
            run += c[j];
        }
        __syncthreads();

        for (int i = lane; i < n; i += 32) {
            const int cell = __ldg(my + i);
            if (cell >= 0) {
                const int b = (cell >> 2) - b0;
                if (b >= 0 && b < UWIN) {
                    const int r = pre[b >> 5] + __popc(bits[b >> 5] & ((1u << (b & 31)) - 1u));
                    if (r < ULIMIT_MAX) atomicOr(&tile.blocks[r].membership, 1u << (8 * (cell & 3) + w));
                }
            }
        }
        base += total;
        __syncthreads();
    }

    if (lane == 0) wsum[w] = my_live ? 1 : 0;
    __syncthreads();
    if (t == 0) {
        unsigned m = 0u;
        for (int i = 0; i < 8; ++i) m |= static_cast<unsigned>(wsum[i]) << i;
        tile.count = min(base, ULIMIT_MAX);
        tile.live = m;
    }
}

template <int KIND>
struct UnionSmem {
    static constexpr int N = (KIND == KV3_FP16) ? 32 : 64;   // keys per stage
    union {
        struct {
            alignas(16) uint16_t dec[KIND == KV3_FP16 ? 2 * N * HD : N * HD];
            alignas(16) uint8_t raw[KIND == KV3_Q8 ? N * HD : (KIND == KV3_NVFP4 ? N * NV4_ROWB : 16)];
            alignas(16) uint16_t scales[KIND == KV3_Q8 ? N * NSC_Q8 : 8];
        } c;
        alignas(16) uint16_t queries[UQ * UHEADS * HD];
        alignas(16) float epilogue_buf[UQ * 2 * HD];
    };
    long long rows[N];
    unsigned mask[N / 4];
};

template <int KIND, bool GATE>
__global__ void __launch_bounds__(256, 1)
q4_qsa_prompt_union_kernel(PromptV3Args a, const UnionTile* __restrict__ tiles, int n_q) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    using S = UnionSmem<KIND>;
    constexpr int N = S::N;
    extern __shared__ __align__(16) unsigned char smem_raw[];
    S& s = *reinterpret_cast<S*>(smem_raw);

    const int group = static_cast<int>(gridDim.x) - 1 - static_cast<int>(blockIdx.x);
    const int kvh = static_cast<int>(blockIdx.y);
    const UnionTile& tile = tiles[group];
    const int count = tile.count;
    if (count == UFALLBACK) return;

    const int t = static_cast<int>(threadIdx.x);
    const int lane = t & 31;
    const int warp = t >> 5;
    const int gid = lane >> 2;
    const int lid = lane & 3;
    const int qi = group * UQ + warp;
    const bool live = (qi < n_q) && (((tile.live >> warp) & 1u) != 0u);
    const int n_head = a.n_head;
    const int n_kv = a.n_kv;
    const int ring = a.ring;
    const int end = count * 4;

    // Per-query power-of-two prescale so FP16 MMA stays out of overflow and subnormals.
    float qm = 0.0f;
    const float* q_ptr = (qi < n_q) ? (a.q + (static_cast<size_t>(qi) * n_head + static_cast<size_t>(kvh) * UHEADS) * HD)
                                    : nullptr;
    if (q_ptr) {
        const float4* qv = reinterpret_cast<const float4*>(q_ptr);
#pragma unroll
        for (int it = 0; it < (UHEADS * (HD / 4)) / 32; ++it) {
            const float4 v = __ldg(qv + lane + it * 32);
            qm = fmaxf(qm, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
        }
        qm = warp_max(qm);
    }
    int qe = 0;
    if (qm > 0.0f) frexpf(qm, &qe);
    const float qup = ldexpf(1.0f, 14 - qe);
    const float qdown = ldexpf(a.scale_log2, qe - 14);

    // Each warp stages its own 8 query heads into s.queries[warp*8 .. warp*8+7] and loads B fragments qf[16][2].
    for (int i = lane; i < UHEADS * 32; i += 32) {
        const int h = i >> 5;
        const int d = (i & 31) * 8;
        const int row = warp * UHEADS + h;
        uint4 v = make_uint4(0u, 0u, 0u, 0u);
        if (q_ptr) {
            const float4* src = reinterpret_cast<const float4*>(q_ptr + static_cast<size_t>(h) * HD + d);
            const float4 x = __ldg(src);
            const float4 y = __ldg(src + 1);
            v = make_uint4(pack_h2(x.x * qup, x.y * qup), pack_h2(x.z * qup, x.w * qup),
                           pack_h2(y.x * qup, y.y * qup), pack_h2(y.z * qup, y.w * qup));
        }
        *reinterpret_cast<uint4*>(s.queries + row * HD + swz_u(row, d)) = v;
    }
    __syncwarp();
    uint32_t qf[16][2];
#pragma unroll
    for (int k = 0; k < 16; ++k) {
        const int r = warp * UHEADS + (lane & 7);
        const int d = k * 16 + ((lane >> 3) & 1) * 8;
        ldsm_x2(qf[k], smem_addr(s.queries + r * HD + swz_u(r, d)));
    }
    __syncthreads();

    struct Rows {
        unsigned m;
        long long row[4];
    };
    auto fetch = [&](int start) {
        Rows f{0u, {-1LL, -1LL, -1LL, -1LL}};
        if (t < N / 4) {
            const int e = (start >> 2) + t;
            int id = -1;
            if (e < count) {
                const UnionBlock b = tile.blocks[e];
                id = b.id;
                f.m = b.membership;
            }
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                if (id >= 0 && ((f.m >> (8 * r)) & 0xffu)) {
                    const int cell = id * 4 + r;
                    f.row[r] = ring > 0 ? static_cast<long long>(cell % ring) : static_cast<long long>(cell);
                }
            }
        }
        return f;
    };
    auto publish = [&](const Rows& f) {
        if (t < N / 4) {
            s.mask[t] = f.m;
#pragma unroll
            for (int r = 0; r < 4; ++r) s.rows[t * 4 + r] = f.row[r];
        }
        __syncthreads();
    };

    auto stage = [&](bool key) {
        if constexpr (KIND == KV3_FP16) {
            const uint16_t* pool = key ? a.k_f16 : a.v_f16;
            uint16_t* base = s.c.dec + (key ? 0 : N * HD);
            for (int i = t; i < N * 32; i += 256) {
                const int row = i >> 5;
                const int d = (i & 31) * 8;
                const long long r = s.rows[row];
                const bool ok = r >= 0;
                const size_t off = ok ? ((static_cast<size_t>(r) * n_kv + kvh) * HD + d) : 0u;
                cp_async_zfill<16>(base + row * HD + swz_u(row, d), pool + off, ok);
            }
        } else if constexpr (KIND == KV3_Q8) {
            const int8_t* codes = key ? a.k_q8 : a.v_q8;
            const uint16_t* sc = key ? a.k_sc : a.v_sc;
            for (int i = t; i < N * 16; i += 256) {
                const int row = i >> 4;
                const int c = i & 15;
                const long long r = s.rows[row];
                const bool ok = r >= 0;
                const size_t off = ok ? (static_cast<size_t>(r) * a.q8_cs + static_cast<size_t>(kvh) * HD + c * 16) : 0u;
                cp_async_zfill<16>(s.c.raw + row * HD + c * 16, codes + off, ok);
            }
            if (t < N) {
                const long long r = s.rows[t];
                const bool ok = r >= 0;
                const size_t soff = ok ? (static_cast<size_t>(r) * a.q8_ss + static_cast<size_t>(kvh) * NSC_Q8) : 0u;
                cp_async_zfill<16>(s.c.scales + t * NSC_Q8, sc + soff, ok);
            }
        } else {
            const uint8_t* pool = key ? a.k_nv4 : a.v_nv4;
            constexpr int PER = NV4_ROWB / 16;   // 9 chunks of 16 B per row
            for (int i = t; i < N * PER; i += 256) {
                const int row = i / PER;
                const int pc = i % PER;
                const long long r = s.rows[row];
                const bool ok = r >= 0;
                const size_t off = ok ? ((static_cast<size_t>(r) * n_kv + kvh) * NV4_ROWB + pc * 16) : 0u;
                cp_async_zfill<16>(s.c.raw + row * NV4_ROWB + pc * 16, pool + off, ok);
            }
        }
    };

    auto expand = [&]() {
        if constexpr (KIND == KV3_Q8) {
            for (int i = t; i < N * 32; i += 256) {
                const int row = i >> 5;
                const int d = (i & 31) * 8;
                const uint2 packed = *reinterpret_cast<const uint2*>(s.c.raw + row * HD + d);
                const __half sc = kv_q8_finite_half(s.c.scales[row * NSC_Q8 + (d >> 5)]);
                *reinterpret_cast<uint4*>(s.c.dec + row * HD + swz_u(row, d)) = v_expand8_q8(packed, sc);
            }
            __syncthreads();
        } else if constexpr (KIND == KV3_NVFP4) {
            for (int i = t; i < N * 32; i += 256) {
                const int row = i >> 5;
                const int d = (i & 31) * 8;
                const uint32_t packed4 = *reinterpret_cast<const uint32_t*>(s.c.raw + row * NV4_ROWB + (d >> 1));
                const uint8_t sb = s.c.raw[row * NV4_ROWB + 128 + (d >> 4)];
                *reinterpret_cast<uint4*>(s.c.dec + row * HD + swz_u(row, d)) = v_expand8_nv4(packed4, sb);
            }
            __syncthreads();
        }
    };

    const float NEG = neg_inf();
    float acc[16][4];
#pragma unroll
    for (int n = 0; n < 16; ++n) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.0f;
    float mx[2] = {NEG, NEG};
    float smx[2] = {0.0f, 0.0f};
    float sum[2] = {0.0f, 0.0f};

    Rows ahead{};
    if (end > 0) {
        publish(fetch(0));
        stage(true);
        cp_async_commit();
        ahead = fetch(N);
    }

    for (int start = 0; start < end; start += N) {
        cp_async_wait<0>();
        __syncthreads();
        expand();
        stage(false);
        cp_async_commit();

        const bool mine = live && __any_sync(0xffffffffu, lane < N / 4 && (s.mask[lane] & (0x01010101u << warp)));
        float score[N / 16][4];
#pragma unroll
        for (int n = 0; n < N / 16; ++n) {
            score[n][0] = score[n][1] = score[n][2] = score[n][3] = NEG;
            if (!mine) continue;
            score[n][0] = score[n][1] = score[n][2] = score[n][3] = 0.0f;
#pragma unroll
            for (int k = 0; k < 16; ++k) {
                uint32_t kf[4];
                const int r = n * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
                const int d = k * 16 + (lane >> 4) * 8;
                ldsm_x4(kf, smem_addr(s.c.dec + r * HD + swz_u(r, d)));
                mma16816_2(score[n], kf, qf[k][0], qf[k][1]);
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int r = n * 16 + gid + (j >> 1) * 8;
                if (!(s.mask[r >> 2] & (1u << (8 * (r & 3) + warp)))) score[n][j] = NEG;
            }
        }

        cp_async_wait<0>();
        __syncthreads();
        expand();
        const uint16_t* vs = s.c.dec + (KIND == KV3_FP16 ? N * HD : 0);
        if (start + N < end) {
            publish(ahead);
            stage(true);
            cp_async_commit();
            ahead = fetch(start + 2 * N);
        }

        if (!mine) continue;

        float m[2] = {NEG, NEG};
#pragma unroll
        for (int n = 0; n < N / 16; ++n) {
#pragma unroll
            for (int j = 0; j < 4; ++j) m[j & 1] = fmaxf(m[j & 1], score[n][j]);
        }
        float alpha[2];
#pragma unroll
        for (int h = 0; h < 2; ++h) {
#pragma unroll
            for (int o = 4; o <= 16; o <<= 1) m[h] = fmaxf(m[h], __shfl_xor_sync(0xffffffffu, m[h], o));
            const float prev = mx[h];
            mx[h] = fmaxf(mx[h], m[h]);
            smx[h] = (mx[h] == NEG) ? 0.0f : mx[h] * qdown;
            alpha[h] = (prev == NEG || mx[h] == NEG) ? 0.0f : ex2_ftz(__fmaf_rn(prev, qdown, -smx[h]));
        }

        uint32_t pf[N / 16][2];
        float ts[2] = {0.0f, 0.0f};
#pragma unroll
        for (int n = 0; n < N / 16; ++n) {
            float pr[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                pr[j] = (score[n][j] == NEG) ? 0.0f : ex2_ftz(__fmaf_rn(score[n][j], qdown, -smx[j & 1]));
                ts[j & 1] += pr[j];
            }
            const uint32_t packed[2] = {pack_h2(pr[0], pr[1]), pack_h2(pr[2], pr[3])};
            const int src = lid * 8 + (gid >> 1);
            const unsigned sel = (gid & 1) ? 0x7632u : 0x5410u;
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const uint32_t lo = __shfl_sync(0xffffffffu, packed[j], src);
                const uint32_t hi = __shfl_sync(0xffffffffu, packed[j], src + 4);
                pf[n][j] = __byte_perm(lo, hi, sel);
            }
        }
        sum[0] = __fmaf_rn(sum[0], alpha[0], ts[0]);
        sum[1] = __fmaf_rn(sum[1], alpha[1], ts[1]);

#pragma unroll
        for (int n = 0; n < 16; ++n) {
#pragma unroll
            for (int j = 0; j < 4; ++j) acc[n][j] *= alpha[j & 1];
#pragma unroll
            for (int k = 0; k < N / 16; ++k) {
                uint32_t vf[4];
                const int r = k * 16 + (lane & 7) + (lane >> 4) * 8;
                const int d = n * 16 + ((lane >> 3) & 1) * 8;
                ldsm_x4_t(vf, smem_addr(vs + r * HD + swz_u(r, d)));
                mma16816_2(acc[n], vf, pf[k][0], pf[k][1]);
            }
        }
    }
    cp_async_wait<0>();

    float inv[2] = {0.0f, 0.0f};
    if (live) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            float l = sum[h];
#pragma unroll
            for (int o = 4; o <= 16; o <<= 1) l += __shfl_xor_sync(0xffffffffu, l, o);
            inv[h] = (l > 0.0f) ? (1.0f / l) : 0.0f;
        }
    }

    if constexpr (GATE) {
        if (a.q8_out != nullptr) {
            __syncthreads();
            float* wbuf = s.epilogue_buf + warp * (2 * HD);
#pragma unroll
            for (int hp = 0; hp < UHEADS; hp += 2) {
#pragma unroll
                for (int n = 0; n < 16; ++n) {
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const int lh = 2 * lid + (j & 1);
                        if (lh == hp || lh == hp + 1) {
                            const int d = n * 16 + gid + (j >> 1) * 8;
                            wbuf[(lh - hp) * HD + d] = live ? (acc[n][j] * inv[j & 1]) : 0.0f;
                        }
                    }
                }
                __syncwarp();
                if (qi < n_q) {
#pragma unroll
                    for (int dh = 0; dh < 2; ++dh) {
                        const int h = kvh * UHEADS + hp + dh;
                        const size_t base_out = (static_cast<size_t>(qi) * n_head + h) * HD;
                        const size_t base_qg = (static_cast<size_t>(qi) * n_head + h) * (2 * HD) + HD;
                        QB* row_q = a.q8_out + (base_out >> 5);
#pragma unroll
                        for (int blk = 0; blk < HD / 32; ++blk) {
                            const int d = blk * 32 + lane;
                            const float gv = gate_fast(wbuf[dh * HD + d], a.qg[base_qg + d]);
                            if (a.out) a.out[base_out + d] = gv;
                            q8_put_warp(row_q, d, gv);
                        }
                    }
                }
                __syncwarp();
            }
            return;
        }
    }

    if (qi >= n_q) return;
#pragma unroll
    for (int n = 0; n < 16; ++n) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float x = live ? (acc[n][j] * inv[j & 1]) : 0.0f;
            const float y = __shfl_xor_sync(0xffffffffu, x, 4);
            if (!(gid & 1)) {
                const int h = kvh * UHEADS + lid * 2 + (j & 1);
                const int d = n * 16 + gid + (j >> 1) * 8;
                const size_t at = (static_cast<size_t>(qi) * n_head + h) * HD + d;
                float vx = x, vy = y;
                if constexpr (GATE) {
                    const size_t gat = (static_cast<size_t>(qi) * n_head + h) * (2 * HD) + HD + d;
                    const float2 g = *reinterpret_cast<const float2*>(a.qg + gat);
                    vx = gate_fast(x, g.x);
                    vy = gate_fast(y, g.y);
                }
                if (a.out) *reinterpret_cast<float2*>(a.out + at) = make_float2(vx, vy);
            }
        }
    }
#endif
}

// ---- Dynamic shared memory opt-in helpers ----

template <typename Fn>
bool opt_in_smem_once(int dev, std::atomic<bool> (&done)[64], Fn kernel, size_t bytes, bool prefer_smem = true) {
    if (done[dev].load(std::memory_order_acquire)) return true;
    // Blackwell sm_120 reserves 1 KiB SMEM/CTA: opt in whenever dynamic SMEM exceeds 32 KiB.
    if (bytes > 32 * 1024) {
        if (cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) bytes) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
    }
    if (prefer_smem) {
        cudaFuncSetAttribute(kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaGetLastError();
    }
    done[dev].store(true, std::memory_order_release);
    return true;
}

template <typename Fn>
bool opt_in_smem_grow(int dev, std::atomic<size_t> (&cap_set)[64], Fn kernel, size_t bytes) {
    if (bytes <= 32 * 1024) return true;
    if (bytes <= cap_set[dev].load(std::memory_order_acquire)) return true;
    static std::mutex mu;
    std::lock_guard<std::mutex> lk(mu);
    if (bytes <= cap_set[dev].load(std::memory_order_relaxed)) return true;
    if (cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) bytes) != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    cap_set[dev].store(bytes, std::memory_order_release);
    return true;
}

// ---- Launchers ----

template <int KIND, int G_MAX, bool GATE, bool DENSE>
bool launch_prompt_warp(PromptV3Args a, int rows, int dev, cudaStream_t st) {
    static std::atomic<bool> done[64];
    constexpr size_t bytes = sizeof(Smem3<KIND, G_MAX>);
    if (!opt_in_smem_once(dev, done, prompt_attn_warp_kernel<KIND, G_MAX, GATE, DENSE>, bytes)) return false;
    const size_t hq = (size_t) a.n_head * HD;
    for (int q0 = 0; q0 < rows; q0 += 65535) {
        const int nb = std::min(rows - q0, 65535);
        PromptV3Args sub = a;
        sub.q = a.q + (size_t) q0 * hq;
        if (a.out) sub.out = a.out + (size_t) q0 * hq;
        if (a.qg) sub.qg = a.qg + (size_t) q0 * (2 * hq);
        if (a.q8_out) sub.q8_out = a.q8_out + (size_t) q0 * (hq / 32);
        if (!DENSE) {
            sub.sel_ids = a.sel_ids + (size_t) q0 * a.sel_cap;
            sub.sel_count = a.sel_count + q0;
        } else {
            sub.pos0 = a.pos0 + q0;
        }
        prompt_attn_warp_kernel<KIND, G_MAX, GATE, DENSE>
            <<<dim3((unsigned) nb, (unsigned) a.n_kv), THREADS, bytes, st>>>(sub);
    }
    checked_launch("prompt_attn_warp_kernel");
    return true;
}

template <int KIND, bool GATE>
bool launch_prompt_union_typed(PromptV3Args a, int rows, void* scratch, size_t scratch_bytes, int dev, cudaStream_t st) {
    static std::atomic<bool> done_u[64];
    static std::atomic<bool> done_w[64];
    constexpr size_t u_bytes = sizeof(UnionSmem<KIND>);
    constexpr size_t w_bytes = sizeof(Smem3<KIND, 8>);
    if (!opt_in_smem_once(dev, done_u, q4_qsa_prompt_union_kernel<KIND, GATE>, u_bytes)) return false;
    if (!opt_in_smem_once(dev, done_w, prompt_attn_warp_kernel<KIND, 8, GATE, false>, w_bytes)) return false;

    const uintptr_t raw_addr = reinterpret_cast<uintptr_t>(scratch);
    const uintptr_t aligned_addr = (raw_addr + 255u) & ~uintptr_t(255u);
    const size_t pad = static_cast<size_t>(aligned_addr - raw_addr);
    if (scratch_bytes < pad + sizeof(UnionTile)) return false;
    UnionTile* tiles = reinterpret_cast<UnionTile*>(aligned_addr);
    const int max_groups = static_cast<int>(std::min<size_t>((scratch_bytes - pad) / sizeof(UnionTile), 8191u));
    if (max_groups < 1) return false;
    const int max_chunk_rows = max_groups * UQ;
    const int limit = qsa_union_cap_limit();
    const size_t hq = static_cast<size_t>(a.n_head) * HD;

    for (int q0 = 0; q0 < rows; q0 += max_chunk_rows) {
        const int nb = std::min(rows - q0, max_chunk_rows);
        const int groups = (nb + UQ - 1) / UQ;
        PromptV3Args sub = a;
        sub.q = a.q + static_cast<size_t>(q0) * hq;
        if (a.out) sub.out = a.out + static_cast<size_t>(q0) * hq;
        if (a.qg) sub.qg = a.qg + static_cast<size_t>(q0) * (2 * hq);
        if (a.q8_out) sub.q8_out = a.q8_out + static_cast<size_t>(q0) * (hq / 32);
        sub.sel_ids = a.sel_ids + static_cast<size_t>(q0) * a.sel_cap;
        sub.sel_count = a.sel_count + q0;
        sub.union_tiles = tiles;

        q4_qsa_union_build_kernel<<<static_cast<unsigned>(groups), 256, 0, st>>>(
            sub.sel_ids, sub.sel_count, nb, sub.sel_cap, limit, tiles);
        q4_qsa_prompt_union_kernel<KIND, GATE><<<dim3(static_cast<unsigned>(groups), static_cast<unsigned>(sub.n_kv)),
                                                 256, u_bytes, st>>>(sub, tiles, nb);
        // Overflow tiles (tile.count == UFALLBACK) fall back seamlessly to prompt_attn_warp_kernel.
        prompt_attn_warp_kernel<KIND, 8, GATE, false>
            <<<dim3(static_cast<unsigned>(nb), static_cast<unsigned>(sub.n_kv)), THREADS, w_bytes, st>>>(sub);
    }
    checked_launch("q4_qsa_prompt_union");
    return true;
}

template <int KIND>
bool dispatch_prompt_union(PromptV3Args a, int rows, void* scratch, size_t scratch_bytes, int dev, cudaStream_t st) {
    const bool gate = (a.qg != nullptr);
    return gate ? launch_prompt_union_typed<KIND, true>(a, rows, scratch, scratch_bytes, dev, st)
                : launch_prompt_union_typed<KIND, false>(a, rows, scratch, scratch_bytes, dev, st);
}

template <int KIND, bool DENSE>
bool dispatch_prompt_warp(PromptV3Args a, int rows, int dev, cudaStream_t st) {
    const bool gate = (a.qg != nullptr);
    if (a.G <= 8) {
        return gate ? launch_prompt_warp<KIND, 8, true, DENSE>(a, rows, dev, st)
                    : launch_prompt_warp<KIND, 8, false, DENSE>(a, rows, dev, st);
    }
    return gate ? launch_prompt_warp<KIND, 16, true, DENSE>(a, rows, dev, st)
                : launch_prompt_warp<KIND, 16, false, DENSE>(a, rows, dev, st);
}

template <int KV_MODE>
std::atomic<bool> g_verify_attn_one_done[64]{};
template <int KV_MODE>
std::atomic<bool> g_verify_attn_wide_done[64]{};

template <int KV_MODE>
bool launch_verify_attn(DecV3Args a, int rows, int dev, cudaStream_t st) {
    const int n_spans = (a.sel_cap + VSPAN - 1) / VSPAN;
    if (n_spans <= 0) return false;
    a.n_chunks = n_spans;
    a.n_rows = rows;
    a.stride = (long long) n_spans * a.n_head * (HD + 2);
    const dim3 grid((unsigned) n_spans, (unsigned) a.n_kv, (unsigned) rows);

    if (rows == 1) {
        constexpr int STG_ONE = (KV_MODE == 0) ? 2 : 4;
        constexpr int NW_ONE = 8;
        constexpr size_t bytes = sizeof(VSmem<KV_MODE, STG_ONE>);
        if (!opt_in_smem_once(dev, g_verify_attn_one_done<KV_MODE>, verify_attn_kernel<KV_MODE, 1, NW_ONE, STG_ONE>, bytes))
            return false;
        launch_pdl(verify_attn_kernel<KV_MODE, 1, NW_ONE, STG_ONE>, grid, dim3(32 * NW_ONE), bytes, st, a);
    } else {
        constexpr int RP_WIDE = 2;
        constexpr int NW_WIDE = 4;
        constexpr int STG_WIDE = 1;
        constexpr size_t bytes = sizeof(VSmem<KV_MODE, STG_WIDE>);
        if (!opt_in_smem_once(dev, g_verify_attn_wide_done<KV_MODE>, verify_attn_kernel<KV_MODE, RP_WIDE, NW_WIDE, STG_WIDE>, bytes))
            return false;
        launch_pdl(verify_attn_kernel<KV_MODE, RP_WIDE, NW_WIDE, STG_WIDE>, grid, dim3(32 * NW_WIDE), bytes, st, a);
    }

    const size_t mbytes = (size_t) 2 * (size_t) n_spans * sizeof(float);
    static std::atomic<size_t> mcap[64];
    if (!opt_in_smem_grow(dev, mcap, qsa_merge_v2_kernel<true>, mbytes)) return false;
    launch_pdl(qsa_merge_v2_kernel<true>, dim3((unsigned) a.n_head, (unsigned) rows), dim3(DEC_THREADS), mbytes, st, a,
               VSPAN);
    checked_launch("verify_attn");
    return true;
}

template <int KV_MODE, int G_MAX>
bool launch_chunk_v2(DecV3Args a, int rows, int dev, cudaStream_t st) {
    const int n_chunks = (a.sel_cap + DEC_CHUNK - 1) / DEC_CHUNK;
    if (n_chunks <= 0) return false;
    a.n_chunks = n_chunks;
    a.n_rows = rows;
    a.stride = (long long) n_chunks * a.n_head * (HD + 2);
    constexpr size_t bytes = sizeof(ChunkSmem<KV_MODE, G_MAX>);
    static std::atomic<bool> done[64];
    if (!opt_in_smem_once(dev, done, attn_chunk_v2_kernel<KV_MODE, G_MAX>, bytes)) return false;
    const dim3 grid((unsigned) n_chunks, (unsigned) a.n_kv, (unsigned) rows);
    launch_pdl(attn_chunk_v2_kernel<KV_MODE, G_MAX>, grid, dim3(DEC_THREADS), bytes, st, a);

    const size_t mbytes = (size_t) 2 * (size_t) n_chunks * sizeof(float);
    static std::atomic<size_t> mcap[64];
    if (!opt_in_smem_grow(dev, mcap, qsa_merge_v2_kernel<false>, mbytes)) return false;
    launch_pdl(qsa_merge_v2_kernel<false>, dim3((unsigned) a.n_head, (unsigned) rows), dim3(DEC_THREADS), mbytes, st, a,
               DEC_CHUNK);
    checked_launch("attn_chunk_v2");
    return true;
}

}  // namespace

bool q4_qsa_v3_enabled() { return qsa_v3_mode() > 0; }

void q4_qsa_v3_warmup(int dev) {
    if (dev < 0) {
        if (cudaGetDevice(&dev) != cudaSuccess) {
            (void) cudaGetLastError();
            return;
        }
    }
    if (dev < 0 || dev >= 64) return;
    int prev = dev;
    bool restore = false;
    if (cudaGetDevice(&prev) == cudaSuccess && prev != dev) {
        if (cudaSetDevice(dev) == cudaSuccess) restore = true;
    }
    int dchk = dev;
    if (device_is_sm80(dchk)) {
        (void) opt_in_smem_once(dev, g_verify_attn_one_done<0>, verify_attn_kernel<0, 1, 8, 2>, sizeof(VSmem<0, 2>));
        (void) opt_in_smem_once(dev, g_verify_attn_one_done<1>, verify_attn_kernel<1, 1, 8, 4>, sizeof(VSmem<1, 4>));
        (void) opt_in_smem_once(dev, g_verify_attn_one_done<2>, verify_attn_kernel<2, 1, 8, 4>, sizeof(VSmem<2, 4>));
        (void) opt_in_smem_once(dev, g_verify_attn_wide_done<0>, verify_attn_kernel<0, 2, 4, 1>, sizeof(VSmem<0, 1>));
        (void) opt_in_smem_once(dev, g_verify_attn_wide_done<1>, verify_attn_kernel<1, 2, 4, 1>, sizeof(VSmem<1, 1>));
        (void) opt_in_smem_once(dev, g_verify_attn_wide_done<2>, verify_attn_kernel<2, 2, 4, 1>, sizeof(VSmem<2, 1>));
    }
    if (restore) (void) cudaSetDevice(prev);
}

void q4_qsa_v3_override(int mode) { g_qsa_v3_override.store(mode, std::memory_order_relaxed); }

bool q4_qsa_union_enabled() noexcept { return qsa_union_mode() > 0; }

void q4_qsa_union_override(int mode) noexcept { g_qsa_union_override.store(mode, std::memory_order_relaxed); }

int q4_qsa_union_cap() noexcept { return qsa_union_cap_limit(); }

void q4_qsa_union_set_cap(int cap) noexcept {
    if (cap <= 0) g_qsa_union_cap_override.store(0, std::memory_order_relaxed);
    else g_qsa_union_cap_override.store(std::min(cap, ULIMIT_MAX), std::memory_order_relaxed);
}

bool q4_qsa_attend_v3(const float* q, const uint16_t* keys, const uint16_t* vals, Kvq8 kq8, Kvq8 vq8,
                      const uint8_t* k_nvfp4, const uint8_t* v_nvfp4,
                      const int32_t* sel_ids, int sel_cap, const int32_t* sel_count,
                      float* out, float* part_buf, size_t part_floats,
                      int dim, int n_head, int n_kv, int rows, float scale, int ring, void* stream,
                      const float* qg, void* q8_out, int kv_len_hint) {
    const int mode = qsa_v3_mode();
    if (mode <= 0 || rows <= 0) return false;
    int dev = 0;
    if (!device_is_sm80(dev)) return false;
    if (dim != HD || n_kv <= 0 || n_head <= 0 || (n_head % n_kv) != 0) return false;
    const int G = n_head / n_kv;
    if (G < 1 || G > 16) return false;
    if (!q || !a16(q) || !sel_ids || !sel_count || sel_cap <= 0) return false;
    if (out && !a16(out)) return false;
    if (qg && !a16(qg)) return false;
    if (q8_out && !qg) return false;

    int kv_mode = -1;
    size_t q8_cs = 0, q8_ss = 0;
    if (k_nvfp4 && v_nvfp4) {
        if (!a16(k_nvfp4) || !a16(v_nvfp4)) return false;
        kv_mode = KV3_NVFP4;
    } else if (kq8.codes && vq8.codes) {
        if (!kq8.scales || !vq8.scales || kq8.rs != vq8.rs) return false;
        q8_cs = kq8.rs ? kq8.rs : (size_t) n_kv * HD;
        q8_ss = q8_cs >> 5;
        if ((q8_cs & 15u) != 0 || (q8_ss & 7u) != 0) return false;
        if (!a16(kq8.codes) || !a16(vq8.codes) || !a16(kq8.scales) || !a16(vq8.scales)) return false;
        kv_mode = KV3_Q8;
    } else if (keys && vals) {
        if (!a16(keys) || !a16(vals)) return false;
        kv_mode = KV3_FP16;
    } else {
        return false;
    }

    const cudaStream_t st = cs(stream);

    // Small batch / decode / speculative verify (rows <= 16): split-K TC verify_attn (G==8) or attn_chunk_v2.
    if (rows <= 16 && part_buf != nullptr) {
        DecV3Args da{};
        da.q = q;
        da.k_f16 = keys;
        da.v_f16 = vals;
        da.k_q8 = kq8.codes;
        da.k_sc = kq8.scales;
        da.v_q8 = vq8.codes;
        da.v_sc = vq8.scales;
        da.q8_cs = q8_cs;
        da.q8_ss = q8_ss;
        da.k_nv4 = k_nvfp4;
        da.v_nv4 = v_nvfp4;
        da.sel_ids = sel_ids;
        da.sel_count = sel_count;
        da.sel_cap = sel_cap;
        da.n_head = n_head;
        da.n_kv = n_kv;
        da.G = G;
        da.ring = ring;
        da.scale = scale;
        da.scratch = part_buf;
        da.out = out;
        da.qg = qg;
        da.q8_out = reinterpret_cast<QB*>(q8_out);

        // Prefer TC verify_attn for G == 8 unless STRATA_QSA_V3=2 forces attn_chunk_v2.
        if (G == 8 && mode != 2) {
            const int n_spans = (sel_cap + VSPAN - 1) / VSPAN;
            const size_t need = (size_t) rows * (size_t) n_spans * (size_t) n_head * (size_t) (HD + 2);
            if (part_floats >= need) {
                if (kv_mode == KV3_FP16 && launch_verify_attn<0>(da, rows, dev, st)) return true;
                if (kv_mode == KV3_Q8 && launch_verify_attn<1>(da, rows, dev, st)) return true;
                if (kv_mode == KV3_NVFP4 && launch_verify_attn<2>(da, rows, dev, st)) return true;
            }
        }

        // General split-K attn_chunk_v2 (G != 8 or STRATA_QSA_V3=2).
        const int n_chunks = (sel_cap + DEC_CHUNK - 1) / DEC_CHUNK;
        const size_t need = (size_t) rows * (size_t) n_chunks * (size_t) n_head * (size_t) (HD + 2);
        if (part_floats >= need) {
            if (G <= 8) {
                if (kv_mode == KV3_FP16 && launch_chunk_v2<0, 8>(da, rows, dev, st)) return true;
                if (kv_mode == KV3_Q8 && launch_chunk_v2<1, 8>(da, rows, dev, st)) return true;
                if (kv_mode == KV3_NVFP4 && launch_chunk_v2<2, 8>(da, rows, dev, st)) return true;
            } else {
                if (kv_mode == KV3_FP16 && launch_chunk_v2<0, 16>(da, rows, dev, st)) return true;
                if (kv_mode == KV3_Q8 && launch_chunk_v2<1, 16>(da, rows, dev, st)) return true;
                if (kv_mode == KV3_NVFP4 && launch_chunk_v2<2, 16>(da, rows, dev, st)) return true;
            }
        }
    }

    // Prompt (rows > 16) or scratch-free fallback: warp-specialized TC prompt_attn_warp_kernel.
    PromptV3Args pa{};
    pa.q = q;
    pa.k_f16 = keys;
    pa.v_f16 = vals;
    pa.k_q8 = kq8.codes;
    pa.k_sc = kq8.scales;
    pa.v_q8 = vq8.codes;
    pa.v_sc = vq8.scales;
    pa.q8_cs = q8_cs;
    pa.q8_ss = q8_ss;
    pa.k_nv4 = k_nvfp4;
    pa.v_nv4 = v_nvfp4;
    pa.sel_ids = sel_ids;
    pa.sel_count = sel_count;
    pa.sel_cap = sel_cap;
    pa.n_head = n_head;
    pa.n_kv = n_kv;
    pa.G = G;
    pa.ring = ring;
    pa.scale_log2 = scale * 1.4426950408889634f;
    pa.out = out;
    pa.qg = qg;
    pa.q8_out = reinterpret_cast<QB*>(q8_out);
    pa.union_tiles = nullptr;

    // QSA Prompt Block-Union Attention (STRATA_POLY_QSA_UNION, G == 8, ULIMIT=2048, PR #1964):
    // reuses dead `part_buf` (score_) for UnionTile scratch (0 extra VRAM), falling back per tile to
    // prompt_attn_warp_kernel whenever a tile's block union exceeds ULIMIT.
    // Auto default (mode 1) engages for FP16 KV on short-to-medium contexts (kv_len <= 16384) and full chunks
    // (rows >= 128), where adjacent queries share enough selected blocks for unioning to pay off; at 32K-100K+
    // diverse contexts or short multi-turn resume batches, union overflow + fallback costs +25-30% prefill time.
    // Explicit STRATA_POLY_QSA_UNION=1 (mode 2) forces all 3 KV formats and all lengths.
    const int u_mode = qsa_union_mode();
    const bool auto_union_ok = (kv_mode == KV3_FP16) && (rows >= 128) && (kv_len_hint == 0 || kv_len_hint <= 16384);
    const bool use_union = (u_mode >= 2) || (u_mode == 1 && auto_union_ok);
    if (G == UHEADS && use_union && part_buf != nullptr &&
        part_floats * sizeof(float) >= sizeof(UnionTile) + 256u) {
        const size_t scratch_b = part_floats * sizeof(float);
        if (kv_mode == KV3_FP16 && dispatch_prompt_union<KV3_FP16>(pa, rows, part_buf, scratch_b, dev, st)) return true;
        if (kv_mode == KV3_Q8 && dispatch_prompt_union<KV3_Q8>(pa, rows, part_buf, scratch_b, dev, st)) return true;
        if (kv_mode == KV3_NVFP4 && dispatch_prompt_union<KV3_NVFP4>(pa, rows, part_buf, scratch_b, dev, st))
            return true;
    }

    if (kv_mode == KV3_FP16) return dispatch_prompt_warp<KV3_FP16, false>(pa, rows, dev, st);
    if (kv_mode == KV3_Q8) return dispatch_prompt_warp<KV3_Q8, false>(pa, rows, dev, st);
    return dispatch_prompt_warp<KV3_NVFP4, false>(pa, rows, dev, st);
}

bool q4_fattn_nvfp4_v3(const float* q, const uint8_t* k_nvfp4, const uint8_t* v_nvfp4, int64_t pos, int n,
                       float* out, int dim, int n_head, int n_kv, float scale, void* stream,
                       const float* qg, void* q8_out) {
    if (!q4_qsa_v3_enabled() || n <= 0) return false;
    int dev = 0;
    if (!device_is_sm80(dev)) return false;
    if (dim != HD || n_kv <= 0 || n_head <= 0 || (n_head % n_kv) != 0) return false;
    const int G = n_head / n_kv;
    if (G < 1 || G > 16) return false;
    if (!q || !a16(q) || !k_nvfp4 || !v_nvfp4 || !a16(k_nvfp4) || !a16(v_nvfp4)) return false;
    if (out && !a16(out)) return false;
    if (qg && !a16(qg)) return false;
    if (q8_out && !qg) return false;
    if (pos < 0) return false;

    PromptV3Args pa{};
    pa.q = q;
    pa.k_nv4 = k_nvfp4;
    pa.v_nv4 = v_nvfp4;
    pa.pos0 = pos;
    pa.n_head = n_head;
    pa.n_kv = n_kv;
    pa.G = G;
    pa.ring = 0;
    pa.scale_log2 = scale * 1.4426950408889634f;
    pa.out = out;
    pa.qg = qg;
    pa.q8_out = reinterpret_cast<QB*>(q8_out);

    return dispatch_prompt_warp<KV3_NVFP4, true>(pa, n, dev, cs(stream));
}

// ============================================================================
// 4. Multi-Segment Single-Launch Concurrent Batch Windows (QsaSegSlot, ALL 4 KV formats)
// ============================================================================

namespace {

std::atomic<int> g_multi_seg_override{-1};

struct SegDecArgs {
    const float* q;
    const QsaSegSlot* slots;
    QsaSegRowMap row_map;
    const long long* at;
    const int32_t* sel_ids;
    const int32_t* sel_count;
    size_t q8_cs;
    size_t q8_ss;
    int sel_cap;
    int n_head;
    int n_kv;
    int G;
    int n_chunks;
    int n_rows;
    long long stride;
    float scale;
    float* scratch;
    float* out;
    const float* qg;
    QB* q8_out;
};

template <int KV_MODE, int G_MAX, bool SPARSE>
__global__ void __launch_bounds__(DEC_THREADS, (KV_MODE != 0 && G_MAX <= 8) ? 2 : 1)
attn_chunk_v2_seg_kernel(SegDecArgs a) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    extern __shared__ __align__(16) unsigned char smem_raw[];
    ChunkSmem<KV_MODE, G_MAX>& sm = *reinterpret_cast<ChunkSmem<KV_MODE, G_MAX>*>(smem_raw);
    pdl_trigger();
    pdl_wait();
    const int chunk = (int) blockIdx.x, kvh = (int) blockIdx.y, qi = (int) blockIdx.z;
    const int G = a.G;
    const int n_kv = a.n_kv;
    const int t = (int) threadIdx.x, lane = t & 31, warp = t >> 5;
    const int c0 = chunk * DEC_CHUNK;

    const int n_ids = SPARSE ? a.sel_count[qi] : (int) (a.at[2 * qi] + 1);
    const int n_here = min(DEC_CHUNK, n_ids - c0);
    if (n_here <= 0) return;

    const QsaSegSlot sl = a.slots[a.row_map.slot[qi]];
    const int32_t* ids = SPARSE ? (a.sel_ids + (size_t) qi * (size_t) a.sel_cap) : nullptr;
    const int cell = (t < n_here) ? (SPARSE ? ((c0 + t < a.sel_cap) ? ids[c0 + t] : -1) : (c0 + t)) : -1;

    const float* q = a.q + ((size_t) qi * (size_t) a.n_head + (size_t) kvh * (size_t) G) * HD;
    float qr[G_MAX][8];
#pragma unroll
    for (int h = 0; h < G_MAX; ++h) {
        if (h < G) {
            const float4 qa = *reinterpret_cast<const float4*>(q + (size_t) h * HD + lane * 8);
            const float4 qb = *reinterpret_cast<const float4*>(q + (size_t) h * HD + lane * 8 + 4);
            qr[h][0] = qa.x; qr[h][1] = qa.y; qr[h][2] = qa.z; qr[h][3] = qa.w;
            qr[h][4] = qb.x; qr[h][5] = qb.y; qr[h][6] = qb.z; qr[h][7] = qb.w;
        } else {
#pragma unroll
            for (int e = 0; e < 8; ++e) qr[h][e] = 0.0f;
        }
    }

    float* part_acc = a.scratch + (size_t) qi * (size_t) a.stride;
    float* part_m = part_acc + (size_t) a.n_chunks * (size_t) a.n_head * HD;
    float* part_l = part_m + (size_t) a.n_chunks * (size_t) a.n_head;
    const int slot = kvh * a.n_chunks + chunk;

    if (t < DEC_CHUNK) sm.row[t] = (t < n_here && cell >= 0) ? (long long) cell : -1LL;
    __syncthreads();

    constexpr int ROW = ChunkSmem<KV_MODE, G_MAX>::ROW;
    constexpr int PER = ROW / 16;
    for (int i = t; i < DEC_CHUNK * PER; i += DEC_THREADS) {
        const int c = i / PER, j = i % PER;
        const long long r = sm.row[c];
        if (r < 0) {
            *reinterpret_cast<uint4*>(&sm.v[c][j * 16]) = make_uint4(0, 0, 0, 0);
            continue;
        }
        if constexpr (KV_MODE == 0) {
            const size_t off = ((size_t) r * (size_t) n_kv + (size_t) kvh) * HD;
            const uint16_t* kf = static_cast<const uint16_t*>(sl.k_primary);
            const uint16_t* vf = static_cast<const uint16_t*>(sl.v_primary);
            cp_async16(&sm.k[c][j * 16], reinterpret_cast<const unsigned char*>(kf + off) + j * 16);
            cp_async16(&sm.v[c][j * 16], reinterpret_cast<const unsigned char*>(vf + off) + j * 16);
        } else if constexpr (KV_MODE == 2 || KV_MODE == 3) {
            const size_t off = ((size_t) r * (size_t) n_kv + (size_t) kvh) * NV4_ROWB;
            const uint8_t* kp = static_cast<const uint8_t*>(sl.k_primary);
            const uint8_t* vp = static_cast<const uint8_t*>(sl.v_primary);
            cp_async16(&sm.k[c][j * 16], kp + off + j * 16);
            cp_async16(&sm.v[c][j * 16], vp + off + j * 16);
        } else {
            const size_t off = (size_t) r * a.q8_cs + (size_t) kvh * HD;
            const int8_t* kq = static_cast<const int8_t*>(sl.k_primary);
            const int8_t* vq = static_cast<const int8_t*>(sl.v_primary);
            cp_async16(&sm.k[c][j * 16], kq + off + j * 16);
            cp_async16(&sm.v[c][j * 16], vq + off + j * 16);
        }
    }
    if constexpr (KV_MODE == 1) {
        if (t < 2 * DEC_CHUNK) {
            const int c = t & (DEC_CHUNK - 1);
            const long long r = sm.row[c];
            if (r >= 0) {
                const size_t soff = (size_t) r * a.q8_ss + (size_t) kvh * NSC_Q8;
                const uint16_t* ksc = static_cast<const uint16_t*>(sl.k_aux);
                const uint16_t* vsc = static_cast<const uint16_t*>(sl.v_aux);
                if (t < DEC_CHUNK) cp_async16(&sm.ks[c][0], ksc + soff);
                else cp_async16(&sm.vs[c][0], vsc + soff);
            } else if (t >= DEC_CHUNK) {
                *reinterpret_cast<uint4*>(&sm.vs[c][0]) = make_uint4(0, 0, 0, 0);
            }
        }
    }
    cp_async_wait_all();
    __syncthreads();

    constexpr int NC = 2;
#pragma unroll 1
    for (int i = 0; i < DEC_CHUNK / DEC_WARPS; i += NC) {
        int cc[NC];
        bool ok[NC];
#pragma unroll
        for (int j = 0; j < NC; ++j) {
            cc[j] = warp + DEC_WARPS * (i + j);
            ok[j] = cc[j] < n_here && sm.row[cc[j]] >= 0;
        }
        float kk[NC][8];
#pragma unroll
        for (int j = 0; j < NC; ++j) {
            if (ok[j]) k8_from_chunk<KV_MODE, G_MAX>(sm, cc[j], lane * 8, kk[j]);
            else {
#pragma unroll
                for (int e = 0; e < 8; ++e) kk[j][e] = 0.0f;
            }
        }
        float pp[NC][G_MAX];
#pragma unroll
        for (int h = 0; h < G_MAX; ++h) {
#pragma unroll
            for (int j = 0; j < NC; ++j) {
                pp[j][h] = kk[j][0] * qr[h][0] + kk[j][1] * qr[h][1] + kk[j][2] * qr[h][2] + kk[j][3] * qr[h][3] +
                           kk[j][4] * qr[h][4] + kk[j][5] * qr[h][5] + kk[j][6] * qr[h][6] + kk[j][7] * qr[h][7];
            }
        }
#pragma unroll
        for (int j = 0; j < NC; ++j) {
            if constexpr (G_MAX == 8) {
                const float sj = reduce8(pp[j], lane);
                const int hd = (lane >> 2) & 7;
                if (ok[j]) {
                    if ((lane & 3) == 0 && hd < G) sm.sp[hd][cc[j]] = sj * a.scale;
                } else if (lane < G) {
                    sm.sp[lane][cc[j]] = neg_inf();
                }
            } else {
                const float sj = reduce16(pp[j], lane);
                const int hd = ((lane >> 4) & 1) * 8 + ((lane >> 3) & 1) * 4 + ((lane >> 2) & 1) * 2 +
                               ((lane >> 1) & 1);
                if (ok[j]) {
                    if ((lane & 1) == 0 && hd < G) sm.sp[hd][cc[j]] = sj * a.scale;
                } else if (lane < G) {
                    sm.sp[lane][cc[j]] = neg_inf();
                }
            }
        }
    }
    __syncthreads();

    {
        const float NEG = neg_inf();
        const bool ok0 = lane < n_here && sm.row[lane] >= 0;
        const bool ok1 = lane + 32 < n_here && sm.row[lane + 32] >= 0;
        for (int pass = 0; pass < (G_MAX + DEC_WARPS - 1) / DEC_WARPS; ++pass) {
            const int h = warp + pass * DEC_WARPS;
            if (h >= G) continue;
            const float x0 = ok0 ? sm.sp[h][lane] : NEG;
            const float x1 = ok1 ? sm.sp[h][lane + 32] : NEG;
            const float m = warp_max(fmaxf(x0, x1));
            const float e0 = (ok0 && m > NEG) ? __expf(x0 - m) : 0.0f;
            const float e1 = (ok1 && m > NEG) ? __expf(x1 - m) : 0.0f;
            sm.spt[lane][h] = e0;
            sm.spt[lane + 32][h] = e1;
            const float l = warp_sum(e0 + e1);
            if (lane == 0) {
                part_m[slot * G + h] = m;
                part_l[slot * G + h] = l;
            }
        }
    }
    __syncthreads();

    if (t >= HD / 2) return;
    float acc[G_MAX][2];
#pragma unroll
    for (int i = 0; i < G_MAX; ++i) acc[i][0] = acc[i][1] = 0.0f;
#pragma unroll 8
    for (int c = 0; c < DEC_CHUNK; ++c) {
        float v0, v1;
        if constexpr (KV_MODE == 0) {
            const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&sm.v[c][t * 4]));
            v0 = f.x;
            v1 = f.y;
        } else if constexpr (KV_MODE == 2) {
            const uint32_t h2 = poly_e2m1x2_f16x2(sm.v[c][t]);
            const __half2 s2 = __half2half2(__low2half(poly_ue4m3x2_to_h2(sm.v[c][128 + (t >> 3)])));
            const float2 f = __half22float2(__hmul2(*reinterpret_cast<const __half2*>(&h2), s2));
            v0 = f.x;
            v1 = f.y;
        } else if constexpr (KV_MODE == 3) {
            const int blk = t >> 4;
            const int in_b = (t << 1) & 31;
            const unsigned char* bp = &sm.v[c][blk * 18];
            const uint16_t db = (uint16_t) bp[0] | ((uint16_t) bp[1] << 8);
            const float sc = kv_q8_finite_f32(db);
            const int qoff = 2 + (in_b & 15);
            const uint8_t b0 = bp[qoff];
            const uint8_t b1 = bp[qoff + 1];
            if (in_b < 16) {
                v0 = (float) ((int) (b0 & 0x0Fu) - 8) * sc;
                v1 = (float) ((int) (b1 & 0x0Fu) - 8) * sc;
            } else {
                v0 = (float) ((int) (b0 >> 4) - 8) * sc;
                v1 = (float) ((int) (b1 >> 4) - 8) * sc;
            }
        } else {
            const float sc = kv_q8_finite_f32(sm.vs[c][t >> 4]);
            const uint16_t raw = *reinterpret_cast<const uint16_t*>(&sm.v[c][t * 2]);
            v0 = (float) (int8_t) (raw & 0xff) * sc;
            v1 = (float) (int8_t) (raw >> 8) * sc;
        }
#pragma unroll
        for (int i = 0; i < G_MAX; ++i) {
            if (i < G) {
                const float wi = sm.spt[c][i];
                acc[i][0] = fmaf(wi, v0, acc[i][0]);
                acc[i][1] = fmaf(wi, v1, acc[i][1]);
            }
        }
    }
#pragma unroll
    for (int i = 0; i < G_MAX; ++i) {
        if (i < G) {
            *reinterpret_cast<float2*>(&part_acc[((size_t) slot * G + i) * HD + 2 * t]) =
                make_float2(acc[i][0], acc[i][1]);
        }
    }
#endif
}

template <int KV_MODE, bool SPARSE, int RP, int NW, int STG>
__global__ void __launch_bounds__(32 * NW)
verify_attn_seg_kernel(SegDecArgs a) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    static_assert(NW >= 2 * RP && sizeof(VCombine<RP>) <= sizeof(VSmem<KV_MODE, STG>) && STG <= 4,
                  "verify_attn_seg: shape");
    extern __shared__ __align__(16) unsigned char smem_raw[];
    VSmem<KV_MODE, STG>& sm = *reinterpret_cast<VSmem<KV_MODE, STG>*>(smem_raw);
    constexpr int NT = 32 * NW;
    pdl_trigger();
    pdl_wait();

    const int span = (int) blockIdx.x, kvh = (int) blockIdx.y, row = (int) blockIdx.z;
    const int t = (int) threadIdx.x, lane = t & 31, warp = t >> 5, gid = lane >> 2, lid = lane & 3;
    const int n_kv = a.n_kv;

    const int n_ids = SPARSE ? a.sel_count[row] : (int) (a.at[2 * row] + 1);
    const int e0 = span * VSPAN;
    if (e0 >= n_ids) return;

    const QsaSegSlot sl = a.slots[a.row_map.slot[row]];
    const int ntiles = min(VTPS, (n_ids - e0 + VT - 1) / VT);
    const int32_t* ids = SPARSE ? (a.sel_ids + (size_t) row * (size_t) a.sel_cap) : nullptr;
    const int g = warp >> 1, w = warp & 1;
    const bool live = (g == 0);

    uint32_t qf[HD / 16][2];
    if (live) {
        const float* q = a.q + ((size_t) row * (size_t) a.n_head + (size_t) kvh * 8 + (size_t) gid) * HD + 2 * lid;
#pragma unroll
        for (int k = 0; k < HD / 16; ++k) {
            const float2 x0 = *reinterpret_cast<const float2*>(q + 16 * k);
            const float2 x1 = *reinterpret_cast<const float2*>(q + 16 * k + 8);
            qf[k][0] = pack_h2(x0.x, x0.y);
            qf[k][1] = pack_h2(x1.x, x1.y);
        }
    }

    for (int j = t; j < ntiles * VT; j += NT) {
        const int e = e0 + j;
        long long r = -1;
        if (e < n_ids) {
            const int cell = SPARSE ? ((e < a.sel_cap) ? ids[e] : -1) : e;
            if (cell >= 0) r = (long long) cell;
        }
        sm.row[j] = r;
    }

    auto stage = [&](int i, bool key) {
        const long long* rr = sm.row + i * VT;
        if constexpr (KV_MODE == 0) {
            __half(*dst)[VROW] = key ? sm.k_tile[i % STG] : sm.v_tile[i % STG];
            const uint16_t* src = static_cast<const uint16_t*>(key ? sl.k_primary : sl.v_primary);
            for (int j = t; j < VT * (HD / 8); j += NT) {
                const int c = j / (HD / 8), o = j % (HD / 8);
                const long long r = rr[c];
                if (r >= 0) {
                    const size_t off = ((size_t) r * (size_t) n_kv + (size_t) kvh) * HD + (size_t) o * 8;
                    cp_async16(&dst[c][o * 8], src + off);
                } else {
                    *reinterpret_cast<uint4*>(&dst[c][o * 8]) = make_uint4(0, 0, 0, 0);
                }
            }
        } else if constexpr (KV_MODE == 1) {
            int8_t(*dst)[HD] = key ? sm.kc[i % STG] : sm.vc[i % STG];
            uint16_t(*dsc)[NSC_Q8] = key ? sm.ks[i % STG] : sm.vs[i % STG];
            const int8_t* src = static_cast<const int8_t*>(key ? sl.k_primary : sl.v_primary);
            const uint16_t* ssc = static_cast<const uint16_t*>(key ? sl.k_aux : sl.v_aux);
            for (int j = t; j < VT * (HD / 16); j += NT) {
                const int c = j / (HD / 16), o = j % (HD / 16);
                const long long r = rr[c];
                if (r >= 0) {
                    const size_t off = (size_t) r * a.q8_cs + (size_t) kvh * HD + (size_t) o * 16;
                    cp_async16(&dst[c][o * 16], src + off);
                } else {
                    *reinterpret_cast<uint4*>(&dst[c][o * 16]) = make_uint4(0, 0, 0, 0);
                }
            }
            for (int c = t; c < VT; c += NT) {
                const long long r = rr[c];
                if (r >= 0) {
                    const size_t soff = (size_t) r * a.q8_ss + (size_t) kvh * NSC_Q8;
                    cp_async16(&dsc[c][0], ssc + soff);
                } else {
                    *reinterpret_cast<uint4*>(&dsc[c][0]) = make_uint4(0, 0, 0, 0);
                }
            }
        } else {
            uint8_t(*dst)[NV4_ROWB] = key ? sm.kc[i % STG] : sm.vc[i % STG];
            const uint8_t* src = static_cast<const uint8_t*>(key ? sl.k_primary : sl.v_primary);
            constexpr int PER = NV4_ROWB / 16;
            for (int j = t; j < VT * PER; j += NT) {
                const int c = j / PER, o = j % PER;
                const long long r = rr[c];
                if (r >= 0) {
                    const size_t off = ((size_t) r * (size_t) n_kv + (size_t) kvh) * NV4_ROWB + (size_t) o * 16;
                    cp_async16(&dst[c][o * 16], src + off);
                } else {
                    *reinterpret_cast<uint4*>(&dst[c][o * 16]) = make_uint4(0, 0, 0, 0);
                }
            }
        }
    };

    auto expand = [&](int i, bool key) {
        if constexpr (KV_MODE == 1) {
            const int8_t(*src)[HD] = key ? sm.kc[i % STG] : sm.vc[i % STG];
            const uint16_t(*sc)[NSC_Q8] = key ? sm.ks[i % STG] : sm.vs[i % STG];
            for (int j = t; j < VT * (HD / 8); j += NT) {
                const int c = j / (HD / 8), o = j % (HD / 8);
                const uint2 packed = *reinterpret_cast<const uint2*>(&src[c][o * 8]);
                *reinterpret_cast<uint4*>(&sm.tile[c][o * 8]) =
                    v_expand8_q8(packed, kv_q8_finite_half(sc[c][o >> 2]));
            }
        } else if constexpr (KV_MODE == 2) {
            const uint8_t(*src)[NV4_ROWB] = key ? sm.kc[i % STG] : sm.vc[i % STG];
            for (int j = t; j < VT * (HD / 8); j += NT) {
                const int c = j / (HD / 8), o = j % (HD / 8);
                const uint32_t packed4 = *reinterpret_cast<const uint32_t*>(&src[c][o * 4]);
                const uint8_t sb = src[c][128 + (o >> 1)];
                *reinterpret_cast<uint4*>(&sm.tile[c][o * 8]) = v_expand8_nv4(packed4, sb);
            }
        } else if constexpr (KV_MODE == 3) {
            const uint8_t(*src)[NV4_ROWB] = key ? sm.kc[i % STG] : sm.vc[i % STG];
            for (int j = t; j < VT * (HD / 8); j += NT) {
                const int c = j / (HD / 8), o = j % (HD / 8);
                *reinterpret_cast<uint4*>(&sm.tile[c][o * 8]) = v_expand8_q4(&src[c][(o >> 2) * 18], o & 3);
            }
        }
    };

    const float scale_log2 = a.scale * 1.4426950408889634f;
    const float NEG = neg_inf();
    float acc[HD / 16][4];
#pragma unroll
    for (int n_i = 0; n_i < HD / 16; ++n_i) acc[n_i][0] = acc[n_i][1] = acc[n_i][2] = acc[n_i][3] = 0.0f;
    float m_run[2] = {NEG, NEG}, l_run[2] = {0.0f, 0.0f};

    __syncthreads();
    const int pro = min(STG, ntiles);
    for (int j = 0; j < pro; ++j) {
        stage(j, true);
        cp_async_commit();
        stage(j, false);
        cp_async_commit();
    }

#pragma unroll 1
    for (int i = 0; i < ntiles; ++i) {
        const int issued = 2 * min(ntiles, STG + i);
        const bool more = (i + STG) < ntiles;
        v_wait(issued - (2 * i + 1));
        __syncthreads();
        if constexpr (KV_MODE != 0) {
            expand(i, true);
            __syncthreads();
            if (more) {
                stage(i + STG, true);
                cp_async_commit();
            }
        }

        const __half(*k_src)[VROW] = [&]() {
            if constexpr (KV_MODE == 0) return sm.k_tile[i % STG];
            else return sm.tile;
        }();

        uint32_t pb[2] = {0u, 0u};
        float al[2] = {1.0f, 1.0f};
        if (live) {
            float sq[4][4] = {};
#pragma unroll
            for (int k = 0; k < HD / 16; ++k) {
                uint32_t af[4];
                ldsm_x4(af, smem_addr(&k_src[w * 16 + (lane & 7) + ((lane >> 3) & 1) * 8][k * 16 + (lane >> 4) * 8]));
                mma16816_2(sq[k & 3], af, qf[k][0], qf[k][1]);
            }
            float sc[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) sc[j] = (sq[0][j] + sq[1][j]) + (sq[2][j] + sq[3][j]);

            const int eb = e0 + i * VT + w * 16 + gid;
            const bool v0 = eb < n_ids && sm.row[i * VT + w * 16 + gid] >= 0;
            const bool v1 = eb + 8 < n_ids && sm.row[i * VT + w * 16 + gid + 8] >= 0;
            const float x0 = v0 ? sc[0] * scale_log2 : NEG;
            const float x1 = v0 ? sc[1] * scale_log2 : NEG;
            const float x2 = v1 ? sc[2] * scale_log2 : NEG;
            const float x3 = v1 ? sc[3] * scale_log2 : NEG;
            float mx0 = fmaxf(x0, x2), mx1 = fmaxf(x1, x3);
#pragma unroll
            for (int o_s = 4; o_s <= 16; o_s <<= 1) {
                mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, o_s));
                mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, o_s));
            }
            const float mn0 = fmaxf(m_run[0], mx0), mn1 = fmaxf(m_run[1], mx1);
            const float b0 = mn0 == NEG ? 0.0f : mn0;
            const float b1 = mn1 == NEG ? 0.0f : mn1;
            al[0] = (m_run[0] == NEG || mn0 == NEG) ? (mn0 == NEG ? 1.0f : 0.0f) : ex2_ftz(m_run[0] - mn0);
            al[1] = (m_run[1] == NEG || mn1 == NEG) ? (mn1 == NEG ? 1.0f : 0.0f) : ex2_ftz(m_run[1] - mn1);
            m_run[0] = mn0;
            m_run[1] = mn1;
            const float p0 = v0 ? ex2_ftz(x0 - b0) : 0.0f;
            const float p1 = v0 ? ex2_ftz(x1 - b1) : 0.0f;
            const float p2 = v1 ? ex2_ftz(x2 - b0) : 0.0f;
            const float p3 = v1 ? ex2_ftz(x3 - b1) : 0.0f;
            l_run[0] = fmaf(l_run[0], al[0], p0 + p2);
            l_run[1] = fmaf(l_run[1], al[1], p1 + p3);

            const uint32_t pk0 = pack_h2(p0, p1), pk1 = pack_h2(p2, p3);
            const int src = lid * 8 + gid / 2;
            const unsigned sel = (gid & 1) ? 0x7632u : 0x5410u;
            pb[0] = __byte_perm(__shfl_sync(0xffffffffu, pk0, src), __shfl_sync(0xffffffffu, pk0, src + 4), sel);
            pb[1] = __byte_perm(__shfl_sync(0xffffffffu, pk1, src), __shfl_sync(0xffffffffu, pk1, src + 4), sel);
        }

        if constexpr (KV_MODE == 0) {
            v_wait(issued - (2 * i + 2));
            __syncthreads();
            if (more) {
                stage(i + STG, true);
                cp_async_commit();
            }
        } else {
            v_wait(issued + (more ? 1 : 0) - (2 * i + 2));
            __syncthreads();
            expand(i, false);
            __syncthreads();
            if (more) {
                stage(i + STG, false);
                cp_async_commit();
            }
        }

        const __half(*v_src)[VROW] = [&]() {
            if constexpr (KV_MODE == 0) return sm.v_tile[i % STG];
            else return sm.tile;
        }();

        if (live) {
#pragma unroll
            for (int n_i = 0; n_i < HD / 16; ++n_i) {
                acc[n_i][0] *= al[0];
                acc[n_i][1] *= al[1];
                acc[n_i][2] *= al[0];
                acc[n_i][3] *= al[1];
                uint32_t af[4];
                ldsm_x4_t(af, smem_addr(&v_src[w * 16 + (lane & 7) + (lane >> 4) * 8]
                                              [n_i * 16 + ((lane >> 3) & 1) * 8]));
                mma16816_2(acc[n_i], af, pb[0], pb[1]);
            }
        }

        if constexpr (KV_MODE == 0) {
            __syncthreads();
            if (more) {
                stage(i + STG, false);
                cp_async_commit();
            }
        }
    }
    cp_async_wait<0>();

    if (live) {
#pragma unroll
        for (int o_s = 4; o_s <= 16; o_s <<= 1) {
            l_run[0] += __shfl_xor_sync(0xffffffffu, l_run[0], o_s);
            l_run[1] += __shfl_xor_sync(0xffffffffu, l_run[1], o_s);
        }
    }

    VCombine<RP>& cb = *reinterpret_cast<VCombine<RP>*>(smem_raw);
    __syncthreads();
    if (live && w == 1) {
#pragma unroll
        for (int n_i = 0; n_i < HD / 16; ++n_i) {
            cb.acc[0][2 * lid][16 * n_i + gid] = acc[n_i][0];
            cb.acc[0][2 * lid + 1][16 * n_i + gid] = acc[n_i][1];
            cb.acc[0][2 * lid][16 * n_i + gid + 8] = acc[n_i][2];
            cb.acc[0][2 * lid + 1][16 * n_i + gid + 8] = acc[n_i][3];
        }
        if (gid == 0) {
            cb.m[0][2 * lid] = m_run[0];
            cb.m[0][2 * lid + 1] = m_run[1];
            cb.l[0][2 * lid] = l_run[0];
            cb.l[0][2 * lid + 1] = l_run[1];
        }
    }
    __syncthreads();
    if (!live || w != 0) return;

    float w0[2], w1[2], mc[2];
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const float m1 = cb.m[0][2 * lid + j], l1 = cb.l[0][2 * lid + j];
        mc[j] = fmaxf(m_run[j], m1);
        w0[j] = (l_run[j] > 0.0f && mc[j] > NEG) ? ex2_ftz(m_run[j] - mc[j]) : 0.0f;
        w1[j] = (l1 > 0.0f && mc[j] > NEG) ? ex2_ftz(m1 - mc[j]) : 0.0f;
        l_run[j] = fmaf(l1, w1[j], l_run[j] * w0[j]);
    }

    float* part_acc = a.scratch + (size_t) row * (size_t) a.stride;
    float* part_m = part_acc + (size_t) a.n_chunks * (size_t) a.n_head * HD;
    float* part_l = part_m + (size_t) a.n_chunks * (size_t) a.n_head;
    const int slot = kvh * a.n_chunks + span;
    float* pa = part_acc + (size_t) slot * 8 * HD;
#pragma unroll
    for (int n_i = 0; n_i < HD / 16; ++n_i) {
        pa[(2 * lid) * HD + 16 * n_i + gid] = fmaf(cb.acc[0][2 * lid][16 * n_i + gid], w1[0], acc[n_i][0] * w0[0]);
        pa[(2 * lid + 1) * HD + 16 * n_i + gid] =
            fmaf(cb.acc[0][2 * lid + 1][16 * n_i + gid], w1[1], acc[n_i][1] * w0[1]);
        pa[(2 * lid) * HD + 16 * n_i + gid + 8] =
            fmaf(cb.acc[0][2 * lid][16 * n_i + gid + 8], w1[0], acc[n_i][2] * w0[0]);
        pa[(2 * lid + 1) * HD + 16 * n_i + gid + 8] =
            fmaf(cb.acc[0][2 * lid + 1][16 * n_i + gid + 8], w1[1], acc[n_i][3] * w0[1]);
    }
    if (gid == 0) {
        part_m[slot * 8 + 2 * lid] = mc[0];
        part_m[slot * 8 + 2 * lid + 1] = mc[1];
        part_l[slot * 8 + 2 * lid] = l_run[0];
        part_l[slot * 8 + 2 * lid + 1] = l_run[1];
    }
#endif
}

template <bool SPARSE, bool BASE2>
__global__ void __launch_bounds__(DEC_THREADS)
qsa_merge_seg_kernel(SegDecArgs a, int chunk_size) {
    extern __shared__ __align__(16) float msm[];
    float* s_w = msm;
    float* s_l = msm + a.n_chunks;
    __shared__ float s_red[DEC_WARPS];
    pdl_trigger();
    pdl_wait();
    const int h = (int) blockIdx.x, qi = (int) blockIdx.y, d = (int) threadIdx.x;
    const int G = a.G;
    const float* part_acc = a.scratch + (size_t) qi * (size_t) a.stride;
    const float* part_m = part_acc + (size_t) a.n_chunks * (size_t) a.n_head * HD;
    const float* part_l = part_m + (size_t) a.n_chunks * (size_t) a.n_head;
    const int n_ids = SPARSE ? a.sel_count[qi] : (int) (a.at[2 * qi] + 1);
    const int nc = (n_ids > 0) ? min(a.n_chunks, (n_ids + chunk_size - 1) / chunk_size) : 0;
    const int kvh = h / G, hl = h % G;

    const float NEG = neg_inf();
    float mx = NEG;
    for (int c = d; c < nc; c += DEC_THREADS) {
        const int slot = kvh * a.n_chunks + c;
        const float m = part_m[slot * G + hl];
        const float l = part_l[slot * G + hl];
        s_w[c] = m;
        s_l[c] = l;
        if (l > 0.0f) mx = fmaxf(mx, m);
    }

    constexpr int PRE = 36;
    const float* pa = part_acc + ((size_t) (kvh * a.n_chunks) * (size_t) G + (size_t) hl) * HD + d;
    const size_t cs = (size_t) G * HD;
    float xp[PRE];
#pragma unroll
    for (int j = 0; j < PRE; ++j) xp[j] = (j < nc) ? pa[(size_t) j * cs] : 0.0f;

    mx = warp_max(mx);
    if ((d & 31) == 0) s_red[d >> 5] = mx;
    __syncthreads();
    float M = s_red[0];
#pragma unroll
    for (int w = 1; w < DEC_WARPS; ++w) M = fmaxf(M, s_red[w]);

    for (int c = d; c < nc; c += DEC_THREADS) {
        if (s_l[c] > 0.0f && M > NEG && s_w[c] > NEG) {
            if constexpr (BASE2) s_w[c] = ex2_ftz(s_w[c] - M);
            else s_w[c] = __expf(s_w[c] - M);
        } else {
            s_w[c] = 0.0f;
        }
    }
    __syncthreads();

    float L = 0.0f, acc = 0.0f;
#pragma unroll
    for (int j = 0; j < PRE; ++j) {
        if (j >= nc) break;
        const float w = s_w[j];
        if (w == 0.0f) continue;
        L = fmaf(s_l[j], w, L);
        acc = fmaf(xp[j], w, acc);
    }
    for (int c = PRE; c < nc; ++c) {
        const float w = s_w[c];
        if (w == 0.0f) continue;
        L = fmaf(s_l[c], w, L);
        acc = fmaf(pa[(size_t) c * cs], w, acc);
    }

    const float o = L > 0.0f ? acc / L : 0.0f;
    const size_t out_idx = ((size_t) qi * (size_t) a.n_head + (size_t) h) * HD + d;
    if (a.qg != nullptr) {
        const float raw = a.qg[((size_t) qi * (size_t) a.n_head + (size_t) h) * (2 * HD) + HD + d];
        const float gv = gate_fast(o, raw);
        if (a.out != nullptr) a.out[out_idx] = gv;
        if (a.q8_out != nullptr)
            q8_put_warp(a.q8_out + (size_t) qi * ((size_t) a.n_head * HD >> 5), h * HD + d, gv);
    } else if (a.out != nullptr) {
        a.out[out_idx] = o;
    }
}

template <int KV_MODE, int G_MAX, bool SPARSE>
bool opt_in_seg_chunk(int dev) {
    static std::atomic<bool> done[64];
    constexpr size_t bytes = sizeof(ChunkSmem<KV_MODE, G_MAX>);
    return opt_in_smem_once(dev, done, attn_chunk_v2_seg_kernel<KV_MODE, G_MAX, SPARSE>, bytes, /*prefer_smem=*/true);
}

template <int KV_MODE, bool SPARSE>
bool opt_in_seg_verify(int dev) {
    static std::atomic<bool> done[64];
    constexpr size_t bytes = sizeof(VSmem<KV_MODE, 1>);
    return opt_in_smem_once(dev, done, verify_attn_seg_kernel<KV_MODE, SPARSE, 2, 4, 1>, bytes, /*prefer_smem=*/true);
}

template <bool SPARSE, bool BASE2>
bool opt_in_seg_merge(int dev, size_t mbytes) {
    static std::atomic<size_t> mcap[64];
    return opt_in_smem_grow(dev, mcap, qsa_merge_seg_kernel<SPARSE, BASE2>, mbytes);
}

template <int KV_MODE, int G_MAX, bool SPARSE>
bool launch_seg_chunk_v2(SegDecArgs a, int rows, int dev, cudaStream_t st) {
    constexpr size_t bytes = sizeof(ChunkSmem<KV_MODE, G_MAX>);
    if (!opt_in_seg_chunk<KV_MODE, G_MAX, SPARSE>(dev)) return false;
    const size_t mbytes = 2 * (size_t) a.n_chunks * sizeof(float);
    if (!opt_in_seg_merge<SPARSE, false>(dev, mbytes)) return false;
    const dim3 grid((unsigned) a.n_chunks, (unsigned) a.n_kv, (unsigned) rows);
    launch_pdl(attn_chunk_v2_seg_kernel<KV_MODE, G_MAX, SPARSE>, grid, dim3(DEC_THREADS), bytes, st, a);
    launch_pdl(qsa_merge_seg_kernel<SPARSE, false>, dim3((unsigned) a.n_head, (unsigned) rows), dim3(DEC_THREADS),
               mbytes, st, a, DEC_CHUNK);
    checked_launch("attn_chunk_v2_seg");
    return true;
}

template <int KV_MODE, bool SPARSE>
bool launch_seg_verify(SegDecArgs a, int rows, int dev, cudaStream_t st) {
    constexpr size_t bytes = sizeof(VSmem<KV_MODE, 1>);
    if (!opt_in_seg_verify<KV_MODE, SPARSE>(dev)) return false;
    const size_t mbytes = 2 * (size_t) a.n_chunks * sizeof(float);
    if (!opt_in_seg_merge<SPARSE, true>(dev, mbytes)) return false;
    const dim3 grid((unsigned) a.n_chunks, (unsigned) a.n_kv, (unsigned) rows);
    launch_pdl(verify_attn_seg_kernel<KV_MODE, SPARSE, 2, 4, 1>, grid, dim3(128), bytes, st, a);
    launch_pdl(qsa_merge_seg_kernel<SPARSE, true>, dim3((unsigned) a.n_head, (unsigned) rows), dim3(DEC_THREADS),
               mbytes, st, a, VSPAN);
    checked_launch("verify_attn_seg");
    return true;
}

template <int KV_MODE, bool SPARSE>
bool dispatch_seg_chunk_g(SegDecArgs a, int rows, int dev, cudaStream_t st) {
    if (a.G <= 8) return launch_seg_chunk_v2<KV_MODE, 8, SPARSE>(a, rows, dev, st);
    return launch_seg_chunk_v2<KV_MODE, 16, SPARSE>(a, rows, dev, st);
}

}  // namespace

bool q4_multi_seg_attn_enabled() {
    const int ov = g_multi_seg_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov > 0;
    static const bool env_on = []() {
        const char* s = std::getenv("STRATA_POLY_MULTI_SEG_ATTN");
        if (!s || !s[0]) return true;   // default ON on CUDA SM80+
        return s[0] != '0';
    }();
    if (!env_on) return false;
    int dev = 0;
    return device_is_sm80(dev);
}

void q4_multi_seg_attn_override(int mode) {
    g_multi_seg_override.store(mode, std::memory_order_relaxed);
}

void q4_seg_attn_warmup(int dev) {
    if (dev < 0 || dev >= 64) return;
    int cur = -1;
    if (cudaGetDevice(&cur) != cudaSuccess) {
        cudaGetLastError();
        return;
    }
    int major = 0;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess || major < 8) {
        cudaGetLastError();
        return;
    }
    if (cur != dev) cudaSetDevice(dev);
    // Pre-initialize ALL SMEM attributes (> 32 KiB for Blackwell sm_120) BEFORE CUDA Graph capture!
    (void) opt_in_seg_chunk<0, 8, false>(dev);
    (void) opt_in_seg_chunk<0, 8, true>(dev);
    (void) opt_in_seg_chunk<0, 16, false>(dev);
    (void) opt_in_seg_chunk<0, 16, true>(dev);
    (void) opt_in_seg_chunk<1, 8, false>(dev);
    (void) opt_in_seg_chunk<1, 8, true>(dev);
    (void) opt_in_seg_chunk<1, 16, false>(dev);
    (void) opt_in_seg_chunk<1, 16, true>(dev);
    (void) opt_in_seg_chunk<2, 8, false>(dev);
    (void) opt_in_seg_chunk<2, 8, true>(dev);
    (void) opt_in_seg_chunk<2, 16, false>(dev);
    (void) opt_in_seg_chunk<2, 16, true>(dev);
    (void) opt_in_seg_chunk<3, 8, false>(dev);
    (void) opt_in_seg_chunk<3, 8, true>(dev);
    (void) opt_in_seg_chunk<3, 16, false>(dev);
    (void) opt_in_seg_chunk<3, 16, true>(dev);
    (void) opt_in_seg_verify<0, false>(dev);
    (void) opt_in_seg_verify<0, true>(dev);
    (void) opt_in_seg_verify<1, false>(dev);
    (void) opt_in_seg_verify<1, true>(dev);
    (void) opt_in_seg_verify<2, false>(dev);
    (void) opt_in_seg_verify<2, true>(dev);
    (void) opt_in_seg_verify<3, false>(dev);
    (void) opt_in_seg_verify<3, true>(dev);
    (void) opt_in_seg_merge<false, false>(dev, 64 * 1024);
    (void) opt_in_seg_merge<true, false>(dev, 64 * 1024);
    (void) opt_in_seg_merge<false, true>(dev, 64 * 1024);
    (void) opt_in_seg_merge<true, true>(dev, 64 * 1024);
    if (cur != dev) cudaSetDevice(cur);
}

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
    if (kv_mode == kQsaSegK8V4) {
        return q4_seg_attend_generic(q, d_slots, row_map, at, sel_ids, sel_cap, sel_count,
                                     out, kv_mode, sparse, dim, n_head, n_kv, q8_rs, rows, scale, stream, qg, q8_out);
    }
    if (n_kv <= 0 || n_head <= 0 || (n_head % n_kv) != 0) return false;
    const int G = n_head / n_kv;
    int dev = 0;
    const bool sm80 = device_is_sm80(dev);
    if (!sm80 || dim != HD || G < 1 || G > 16 || !part_buf || max_kv_cells <= 0 ||
        !a16(q) || (out && !a16(out)) || (qg && !a16(qg)) || (q8_out && !qg)) {
        return q4_seg_attend_generic(q, d_slots, row_map, at, sel_ids, sel_cap, sel_count,
                                     out, kv_mode, sparse, dim, n_head, n_kv, q8_rs, rows, scale, stream, qg, q8_out);
    }

    const size_t q8_cs = q8_rs ? q8_rs : (size_t) n_kv * HD;
    const size_t q8_ss = q8_cs >> 5;
    if (kv_mode == kQsaSegQ8_0 && ((q8_cs & 15u) != 0 || ((q8_ss * sizeof(uint16_t)) & 15u) != 0)) {
        return q4_seg_attend_generic(q, d_slots, row_map, at, sel_ids, sel_cap, sel_count,
                                     out, kv_mode, sparse, dim, n_head, n_kv, q8_rs, rows, scale, stream, qg, q8_out);
    }

    // Prefer Tensor Core verify_attn_seg (mma.m16n8k16, VSPAN=128) for G == 8 when STRATA_QSA_V3=1 on sparse QSA
    // or long dense batches (>= 256 cells): 0-ULP bit-exact with single-seq verify_attn_kernel + higher TC throughput.
    const bool use_tc_verify = (G == 8 && qsa_v3_mode() == 1 && (sparse || max_kv_cells >= 256));
    const int chunk_sz = use_tc_verify ? VSPAN : DEC_CHUNK;
    const int n_chunks = std::max(1, (max_kv_cells + chunk_sz - 1) / chunk_sz);
    const size_t stride = (size_t) n_chunks * (size_t) n_head * (size_t) (HD + 2);
    if (part_floats < stride) {
        return q4_seg_attend_generic(q, d_slots, row_map, at, sel_ids, sel_cap, sel_count,
                                     out, kv_mode, sparse, dim, n_head, n_kv, q8_rs, rows, scale, stream, qg, q8_out);
    }

    const int max_rows_pass = std::max(1, (int) std::min<size_t>((size_t) rows, part_floats / stride));
    const size_t hq = (size_t) n_head * HD;
    cudaStream_t st = cs(stream);

    for (int q0 = 0; q0 < rows; q0 += max_rows_pass) {
        const int nr = std::min(rows - q0, max_rows_pass);
        SegDecArgs da{};
        da.q = q + (size_t) q0 * hq;
        da.slots = d_slots;
        for (int r = 0; r < nr; ++r) da.row_map.slot[r] = row_map.slot[q0 + r];
        da.at = at ? (at + (size_t) (2 * q0)) : nullptr;
        da.sel_ids = sel_ids ? (sel_ids + (size_t) q0 * (size_t) sel_cap) : nullptr;
        da.sel_count = sel_count ? (sel_count + q0) : nullptr;
        da.q8_cs = q8_cs;
        da.q8_ss = q8_ss;
        da.sel_cap = sel_cap;
        da.n_head = n_head;
        da.n_kv = n_kv;
        da.G = G;
        da.n_chunks = n_chunks;
        da.n_rows = nr;
        da.stride = (long long) stride;
        da.scale = scale;
        da.scratch = part_buf;
        da.out = out ? (out + (size_t) q0 * hq) : nullptr;
        da.qg = qg ? (qg + (size_t) q0 * (2 * hq)) : nullptr;
        da.q8_out = q8_out ? (reinterpret_cast<QB*>(q8_out) + (size_t) q0 * (hq >> 5)) : nullptr;

        bool ok = false;
        if (use_tc_verify) {
            if (sparse) {
                if (kv_mode == kQsaSegFp16) ok = launch_seg_verify<0, true>(da, nr, dev, st);
                else if (kv_mode == kQsaSegQ8_0) ok = launch_seg_verify<1, true>(da, nr, dev, st);
                else if (kv_mode == kQsaSegNvfp4) ok = launch_seg_verify<2, true>(da, nr, dev, st);
                else ok = launch_seg_verify<3, true>(da, nr, dev, st);
            } else {
                if (kv_mode == kQsaSegFp16) ok = launch_seg_verify<0, false>(da, nr, dev, st);
                else if (kv_mode == kQsaSegQ8_0) ok = launch_seg_verify<1, false>(da, nr, dev, st);
                else if (kv_mode == kQsaSegNvfp4) ok = launch_seg_verify<2, false>(da, nr, dev, st);
                else ok = launch_seg_verify<3, false>(da, nr, dev, st);
            }
        } else if (sparse) {
            if (kv_mode == kQsaSegFp16) ok = dispatch_seg_chunk_g<0, true>(da, nr, dev, st);
            else if (kv_mode == kQsaSegQ8_0) ok = dispatch_seg_chunk_g<1, true>(da, nr, dev, st);
            else if (kv_mode == kQsaSegNvfp4) ok = dispatch_seg_chunk_g<2, true>(da, nr, dev, st);
            else ok = dispatch_seg_chunk_g<3, true>(da, nr, dev, st);
        } else {
            if (kv_mode == kQsaSegFp16) ok = dispatch_seg_chunk_g<0, false>(da, nr, dev, st);
            else if (kv_mode == kQsaSegQ8_0) ok = dispatch_seg_chunk_g<1, false>(da, nr, dev, st);
            else if (kv_mode == kQsaSegNvfp4) ok = dispatch_seg_chunk_g<2, false>(da, nr, dev, st);
            else ok = dispatch_seg_chunk_g<3, false>(da, nr, dev, st);
        }
        if (!ok) return false;
    }
    return true;
}

}  // namespace strata::poly
