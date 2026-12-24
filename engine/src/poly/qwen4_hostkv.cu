// src/poly/qwen4_hostkv.cu - Opt-in Qwen4 host-resident attention K/V with a VRAM block cache (--kv-block-cache N).
//
// With --kv-resident N the attention caches keep only the last N cells in VRAM and every cell in pinned RAM.  QSA's decode
// reads at most 2,051 selected cells a layer, and consecutive steps select mostly the same blocks, so a small VRAM cache of
// 4-cell blocks serves almost every read.  This file keeps that cache on the device: no host gather, no stream sync.
//
// q4_hk_translate() takes the selected cell ids QSA's top-k wrote and rewrites each into a row of the layer's VRAM arrays:
//   a cell in the resident ring           -> cell % ring
//   a cell of a block in the cache        -> ring + 4 * slot + cell % 4
//   a cell of a block that is not (a miss) -> the block is first copied from the pinned mirror into a slot (the least
//                                             recently used way of its 32-way set that this call has not used; if all 32 are
//                                             in use, a bypass slot that is refilled every call), then as above.
// The attend kernels run unchanged on the translated ids (same cells, same order, same bytes: the same output bits).
//
// Entries are one 64-bit word each, (age << 32) | (block + 1), so a claim is one atomicCAS with no window between the tag and
// the age.  CUDA and HIP.  SYCL builds get stubs that throw; Metal builds do not compile this file (the engine does not call it there).
#include "hk_chunked_mirror.hpp"
#include "qwen4_kernels.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <stdexcept>
#include <string>

namespace strata::poly {

#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
namespace {

inline cudaStream_t cs(void* s) { return (cudaStream_t) s; }

void checked(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

constexpr int kWays = 32;

// The scratch's `counters` (16 ints): [0..3] and [4..7] two sets of per-call counters (misses, bypass slots used), the set of the
// clock's parity in use and the other zeroed by the call for the next one; [8..9] misses and [10..11] bypass slots of the whole
// run (64 bits); [12] the clock, kept on the card so that a recorded graph's replays tick it; [13] the clock the running call
// read; [14..15] calls of the whole run (64 bits).
__device__ __forceinline__ uint32_t hk_clock(const int32_t* c) { return *reinterpret_cast<const volatile uint32_t*>(c + 12); }

__device__ __forceinline__ uint32_t ent_tag(uint64_t e) { return (uint32_t) e; }
__device__ __forceinline__ uint32_t ent_age(uint64_t e) { return (uint32_t) (e >> 32); }

// One thread a selected cell.  Ring cells and cache hits are translated here; a miss is recorded once a block.
__global__ void hk_probe_kernel(const int32_t* __restrict__ sel_ids, int sel_cap, const int32_t* __restrict__ sel_count,
                                int32_t* __restrict__ out_ids, long long ring_lo_host, const long long* at, int n_call, int slack,
                                int ring, int sets, uint64_t* ent, int32_t* mark, int32_t* miss_blk, int32_t* counters_base,
                                int miss_cap) {
    const uint32_t clk = hk_clock(counters_base);
    if (blockIdx.x == 0 && blockIdx.y == 0 && threadIdx.x == 0) counters_base[13] = (int32_t) clk;
    int32_t* counters = counters_base + 4 * (clk & 1u);
    unsigned long long* total_miss = reinterpret_cast<unsigned long long*>(counters_base + 8);
    // the newest cells are in the ring: from the device's position when the call is recorded, else the host's
    const long long ring_lo = at ? max(0LL, *at + n_call - ring + slack) : ring_lo_host;
    const int row = blockIdx.y;
    const int n = sel_count[row];
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n) return;
    const int cell = sel_ids[(size_t) row * sel_cap + j];
    int32_t* o = out_ids + (size_t) row * sel_cap + j;
    if (cell < 0) {
        *o = cell;
        return;
    }
    if ((long long) cell >= ring_lo) {
        *o = cell % ring;
        return;
    }
    const int blk = cell >> 2;
    const uint32_t want = (uint32_t) blk + 1u;
    const int set = blk % sets;
    uint64_t* base = ent + (size_t) set * kWays;
    for (int w = 0; w < kWays; ++w) {
        const uint64_t e = base[w];
        if (ent_tag(e) == want) {
            // used by this call: the insert kernel will not take it
            atomicMax((unsigned long long*) &base[w], ((unsigned long long) clk << 32) | want);
            *o = ring + (set * kWays + w) * 4 + (cell & 3);
            return;
        }
    }
    *o = -2;
    if (atomicCAS(&mark[blk], 0, -1) == 0) {
        const int i = atomicAdd(&counters[0], 1);
        atomicAdd(total_miss, 1ull);
        if (i >= miss_cap) __trap();   // more distinct blocks than the scratch holds: stop, never write past it
        miss_blk[i] = blk;
        mark[blk] = i + 1;
    }
}

// One warp: claim a way of `set` (or a bypass slot) with pre-encoded 32-bit `want`. Returns the slot in every lane.
__device__ __forceinline__ int hk_claim_tag(int slots, int bypass, uint32_t clk, uint64_t* ent, int set, uint32_t want,
                                            int32_t* counters, unsigned long long* total_bypass) {
    uint64_t* base = ent + (size_t) set * kWays;
    const int lane = threadIdx.x & 31;
    for (int attempt = 0; attempt < 64; ++attempt) {
        const uint64_t e = base[lane];
        const bool evictable = ent_age(e) < clk;   // empty entries have age 0 and clk >= 1
        unsigned long long key = evictable ? (((unsigned long long) ent_age(e) << 5) | (unsigned) lane) : ~0ull;
        for (int d = 16; d > 0; d >>= 1) {
            const unsigned long long other = __shfl_down_sync(0xffffffffu, key, d);
            key = other < key ? other : key;
        }
        key = __shfl_sync(0xffffffffu, key, 0);
        if (key == ~0ull) {
            int slot = 0;
            if (lane == 0) {
                const int b = atomicAdd(&counters[1], 1);
                if (b >= bypass) __trap();   // no slot left for this call: stop (a wrong K/V row must never be attended to)
                atomicAdd(total_bypass, 1ull);
                slot = slots + b;
            }
            return __shfl_sync(0xffffffffu, slot, 0);
        }
        const int v = (int) (key & 31);
        const unsigned long long old = __shfl_sync(0xffffffffu, (unsigned long long) e, v);
        int won = 0;
        if (lane == v)
            won = atomicCAS((unsigned long long*) &base[v], old, ((unsigned long long) clk << 32) | want) == old;
        won = __shfl_sync(0xffffffffu, won, v);
        if (won) return set * kWays + v;
    }
    if (lane == 0) __trap();   // 64 lost claims in a row: not reachable with a sane cache; stop rather than guess
    return 0;
}

// One warp: claim a way of the block's set (or a bypass slot).  Returns the slot (the same in every lane).
__device__ __forceinline__ int hk_claim(int slots, int sets, int bypass, uint32_t clk, uint64_t* ent, int blk, int32_t* counters,
                                        unsigned long long* total_bypass) {
    return hk_claim_tag(slots, bypass, clk, ent, blk % sets, (uint32_t) blk + 1u, counters, total_bypass);
}

__device__ __forceinline__ void copy_vec16(void* dst, const void* src, size_t bytes, int tid, int nthr) {
    uint4* d = reinterpret_cast<uint4*>(dst);
    const uint4* s = reinterpret_cast<const uint4*>(src);
    for (size_t v = (size_t) tid; v < bytes / 16; v += (size_t) nthr) d[v] = s[v];
}

// One CTA a missing block: its first warp claims a slot, then all of its threads copy the block's 4 cells' K and V codes and
// scales from the pinned mirror into the slot's rows.
__global__ void hk_insert_fill_kernel(int slots, int sets, int bypass, uint64_t* ent, const int32_t* miss_blk,
                                      int32_t* miss_slot, int32_t* counters_base, int ring, Q4HkLayer L) {
    __shared__ int s_slot;
    const uint32_t clk = hk_clock(counters_base);
    int32_t* counters = counters_base + 4 * (clk & 1u);
    unsigned long long* total_bypass = reinterpret_cast<unsigned long long*>(counters_base + 10);
    const int i = blockIdx.x;
    if (i >= counters[0]) return;   // uniform over the block
    if (threadIdx.x < 32) {
        const int slot = hk_claim(slots, sets, bypass, clk, ent, miss_blk[i], counters, total_bypass);
        if (threadIdx.x == 0) {
            miss_slot[i] = slot;
            s_slot = slot;
        }
    }
    __syncthreads();
    const size_t dr = (size_t) ring + (size_t) s_slot * 4, sr = (size_t) miss_blk[i] * 4;
    for (int p = 0; p < L.n_planes; ++p) {
        const int rb = L.plane[p].row_bytes;
        if (L.plane[p].conv == 0) {
            copy_vec16(L.plane[p].dev + dr * rb, L.plane[p].host + sr * rb, (size_t) 4 * rb, threadIdx.x, blockDim.x);
            continue;
        }
        // Q4_0 rows (18 bytes a block: fp16 scale, 16 bytes of nibbles, element j in the low nibble of byte j, j + 16 in the high one)
        // to the ring's Q8_0 rows: as dequant_q4_to_q8() does
        const int hrb = L.plane[p].host_row_bytes;
        if (L.plane[p].conv == 1) {   // codes: rb = kvw
            for (int i = threadIdx.x; i < 4 * rb; i += blockDim.x) {
                const int row = i / rb, el = i % rb, j = el & 31;
                const uint8_t byte = L.plane[p].host[(sr + row) * hrb + (size_t) (el >> 5) * 18 + 2 + (j & 15)];
                reinterpret_cast<int8_t*>(L.plane[p].dev)[(dr + row) * rb + el] = (int8_t) ((int) (j < 16 ? (byte & 0x0F) : (byte >> 4)) - 8);
            }
        } else {   // scales: rb = nb * 2
            const int nb = rb / 2;
            for (int i = threadIdx.x; i < 4 * nb; i += blockDim.x) {
                const int row = i / nb, b = i % nb;
                const uint8_t* blk = L.plane[p].host + (sr + row) * hrb + (size_t) b * 18;
                reinterpret_cast<uint16_t*>(L.plane[p].dev)[(dr + row) * nb + b] = (uint16_t) (blk[0] | (blk[1] << 8));
            }
        }
    }
}

// The cells that missed: their blocks have slots now.
__global__ void hk_resolve_kernel(const int32_t* __restrict__ sel_ids, int sel_cap, const int32_t* __restrict__ sel_count,
                                  int32_t* __restrict__ out_ids, int ring, const int32_t* __restrict__ mark,
                                  const int32_t* __restrict__ miss_slot) {
    const int row = blockIdx.y;
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= sel_count[row]) return;
    int32_t* o = out_ids + (size_t) row * sel_cap + j;
    if (*o != -2) return;
    const int cell = sel_ids[(size_t) row * sel_cap + j];
    *o = ring + miss_slot[mark[cell >> 2] - 1] * 4 + (cell & 3);
}

// The call's marks cleared; the counters of the next call (the other set) zeroed; the clock ticked.
__global__ void hk_unmark_kernel(int32_t* mark, const int32_t* miss_blk, int32_t* counters_base) {
    const uint32_t clk = (uint32_t) counters_base[13];   // what the call's probe kernel read
    const int32_t* counters = counters_base + 4 * (clk & 1u);
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (blockIdx.x == 0) {
        if (threadIdx.x < 4) counters_base[4 * ((clk & 1u) ^ 1u) + threadIdx.x] = 0;
        if (threadIdx.x == 0) {
            counters_base[12] = (int32_t) (clk + 1u);
            *reinterpret_cast<unsigned long long*>(counters_base + 14) += 1ull;
        }
    }
    if (i < counters[0]) mark[miss_blk[i]] = 0;
}

// out = *at + off: the device's position of a later piece of a call that the cache takes in pieces (a recorded graph cannot add on the host).
__global__ void hk_at_add_kernel(const long long* at, int off, long long* out) { *out = *at + off; }

// Sets the scratch for the first call (the totals stay): empty counters, the clock 1.
__global__ void hk_reset_kernel(int32_t* counters_base) {
    const int t = threadIdx.x;
    if (t < 8 || t == 13) counters_base[t] = 0;
    if (t == 12) counters_base[12] = 1;
}

// The newest rows of a recorded step go to the pinned mirror, from the ring where the store put them: a kernel, not a copy, for the
// copy's host address would be fixed in the recording.  One CTA a row.
__global__ void hk_mirror_kernel(const long long* at, long long pos_host, int ring, Q4HkLayer L) {
    const long long cell = (at ? *at : pos_host) + blockIdx.x;
    const size_t r = (size_t) (cell % ring);
    for (int p = 0; p < L.n_planes; ++p) {
        if (L.plane[p].conv != 0) continue;
        const int rb = L.plane[p].row_bytes;
        copy_vec16(const_cast<uint8_t*>(L.plane[p].host) + (size_t) cell * rb, L.plane[p].dev + r * rb, (size_t) rb, threadIdx.x,
                   blockDim.x);   // (the mirror is written here; the fill reads it)
    }
}

// A recorded Q4_0 step.  One CTA a row: the Q4_0 row goes to the pinned mirror at its cell, and as Q8_0 into the ring.
__global__ void hk_q4_store_kernel(const block_q4_0* __restrict__ stage_k, const block_q4_0* __restrict__ stage_v, const long long* at,
                                   long long pos_host, int ring, int kvw, int8_t* k_codes, uint16_t* k_scales, int8_t* v_codes,
                                   uint16_t* v_scales, uint8_t* h_k_q4, uint8_t* h_v_q4) {
    const long long cell = (at ? *at : pos_host) + blockIdx.x;
    const size_t r = (size_t) (cell % ring);
    const int nb = kvw / 32;
    const size_t q4row = (size_t) nb * sizeof(block_q4_0);
    for (int w = 0; w < 2; ++w) {
        const block_q4_0* st_ptr = (w == 0) ? stage_k : stage_v;
        if (!st_ptr) continue;
        const uint8_t* src = reinterpret_cast<const uint8_t*>(st_ptr) + (size_t) blockIdx.x * q4row;
        uint8_t* host = (w == 0 ? h_k_q4 : h_v_q4) + (size_t) cell * q4row;
        int8_t* codes = (w == 0 ? k_codes : v_codes) + r * kvw;
        uint16_t* scales = (w == 0 ? k_scales : v_scales) + r * nb;
        for (int i = threadIdx.x; i < (int) q4row; i += blockDim.x) host[i] = src[i];
        for (int i = threadIdx.x; i < kvw; i += blockDim.x) {
            const int j = i & 31;
            const uint8_t byte = src[(size_t) (i >> 5) * 18 + 2 + (j & 15)];
            codes[i] = (int8_t) ((int) (j < 16 ? (byte & 0x0F) : (byte >> 4)) - 8);
        }
        for (int b = threadIdx.x; b < nb; b += blockDim.x) scales[b] = (uint16_t) (src[(size_t) b * 18] | (src[(size_t) b * 18 + 1] << 8));
    }
}

// Multi-sequence shared block-cache probe: epoch read from device-side `d_epoch` for graph-safe reuse.
__global__ void hk_probe_shared_kernel(const int32_t* __restrict__ sel_ids, int sel_cap,
                                       const int32_t* __restrict__ sel_count, int32_t* __restrict__ out_ids,
                                       long long ring_lo_host, const long long* at, int n_call, int slack,
                                       int ring, int ring_base, int cache_base, int sets, const uint32_t* d_epoch,
                                       uint64_t* ent, int32_t* mark, int32_t* miss_blk, int32_t* counters_base,
                                       int miss_cap) {
    const uint32_t clk = hk_clock(counters_base);
    if (blockIdx.x == 0 && blockIdx.y == 0 && threadIdx.x == 0) counters_base[13] = (int32_t) clk;
    int32_t* counters = counters_base + 4 * (clk & 1u);
    unsigned long long* total_miss = reinterpret_cast<unsigned long long*>(counters_base + 8);
    const long long ring_lo = at ? max(0LL, *at + n_call - ring + slack) : ring_lo_host;
    const int row = blockIdx.y;
    const int n = sel_count[row];
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n) return;
    const int cell = sel_ids[(size_t) row * sel_cap + j];
    int32_t* o = out_ids + (size_t) row * sel_cap + j;
    if (cell < 0) {
        *o = cell;
        return;
    }
    if ((long long) cell >= ring_lo) {
        *o = ring_base + (cell % ring);
        return;
    }
    const int blk = cell >> 2;
    if ((uint32_t) blk >= kHkBlkMask) __trap();
    const uint32_t ep = *d_epoch;
    const uint32_t want = hk_pack_shared_tag(ep, (uint32_t) blk);
    const int set = hk_shared_set((uint32_t) blk, ep, sets);
    uint64_t* base = ent + (size_t) set * kWays;
    for (int w = 0; w < kWays; ++w) {
        const uint64_t e = base[w];
        if (ent_tag(e) == want) {
            atomicMax((unsigned long long*) &base[w], ((unsigned long long) clk << 32) | want);
            *o = cache_base + (set * kWays + w) * 4 + (cell & 3);
            return;
        }
    }
    *o = -2;
    if (atomicCAS(&mark[blk], 0, -1) == 0) {
        const int i = atomicAdd(&counters[0], 1);
        atomicAdd(total_miss, 1ull);
        if (i >= miss_cap) __trap();
        miss_blk[i] = blk;
        mark[blk] = i + 1;
    }
}

// Multi-sequence shared block-cache insert & fill from 8192-row chunked pinned host mirror.
__global__ void hk_insert_fill_shared_kernel(int slots, int sets, int bypass, uint64_t* ent, const int32_t* miss_blk,
                                             int32_t* miss_slot, int32_t* counters_base, int cache_base,
                                             const uint32_t* d_epoch, Q4HkSharedLayer L) {
    __shared__ int s_slot;
    const uint32_t clk = hk_clock(counters_base);
    int32_t* counters = counters_base + 4 * (clk & 1u);
    unsigned long long* total_bypass = reinterpret_cast<unsigned long long*>(counters_base + 10);
    const int i = blockIdx.x;
    if (i >= counters[0]) return;   // uniform over the block
    const int blk = miss_blk[i];
    if (threadIdx.x < 32) {
        const uint32_t ep = *d_epoch;
        const uint32_t want = hk_pack_shared_tag(ep, (uint32_t) blk);
        const int set = hk_shared_set((uint32_t) blk, ep, sets);
        const int slot = hk_claim_tag(slots, bypass, clk, ent, set, want, counters, total_bypass);
        if (threadIdx.x == 0) {
            miss_slot[i] = slot;
            s_slot = slot;
        }
    }
    __syncthreads();
    const size_t dr = (size_t) cache_base + (size_t) s_slot * 4;
    const size_t sr = (size_t) blk * 4;
    const size_t chunk_idx = sr >> kHkChunkShift;
    const size_t row_in_chunk = sr & (size_t) (kHkChunkRows - 1);
    for (int p = 0; p < L.n_planes; ++p) {
        const int rb = L.plane[p].row_bytes;
        const uint8_t* chunk_ptr = L.plane[p].host_chunks[chunk_idx];
        if (L.plane[p].conv == 0) {
            copy_vec16(L.plane[p].dev + dr * rb, chunk_ptr + row_in_chunk * rb, (size_t) 4 * rb, threadIdx.x,
                       blockDim.x);
            continue;
        }
        const int hrb = L.plane[p].host_row_bytes;
        if (L.plane[p].conv == 1) {   // codes: rb = kvw
            for (int t = threadIdx.x; t < 4 * rb; t += blockDim.x) {
                const int row = t / rb, el = t % rb, j = el & 31;
                const uint8_t byte = chunk_ptr[(row_in_chunk + row) * hrb + (size_t) (el >> 5) * 18 + 2 + (j & 15)];
                reinterpret_cast<int8_t*>(L.plane[p].dev)[(dr + row) * rb + el] =
                    (int8_t) ((int) (j < 16 ? (byte & 0x0F) : (byte >> 4)) - 8);
            }
        } else {   // scales: rb = nb * 2
            const int nb = rb / 2;
            for (int t = threadIdx.x; t < 4 * nb; t += blockDim.x) {
                const int row = t / nb, b = t % nb;
                const uint8_t* blk_p = chunk_ptr + (row_in_chunk + row) * hrb + (size_t) b * 18;
                reinterpret_cast<uint16_t*>(L.plane[p].dev)[(dr + row) * nb + b] =
                    (uint16_t) (blk_p[0] | (blk_p[1] << 8));
            }
        }
    }
}

__global__ void hk_resolve_shared_kernel(const int32_t* __restrict__ sel_ids, int sel_cap,
                                         const int32_t* __restrict__ sel_count, int32_t* __restrict__ out_ids,
                                         int cache_base, const int32_t* __restrict__ mark,
                                         const int32_t* __restrict__ miss_slot) {
    const int row = blockIdx.y;
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= sel_count[row]) return;
    int32_t* o = out_ids + (size_t) row * sel_cap + j;
    if (*o != -2) return;
    const int cell = sel_ids[(size_t) row * sel_cap + j];
    *o = cache_base + miss_slot[mark[cell >> 2] - 1] * 4 + (cell & 3);
}

__global__ void hk_mirror_chunked_kernel(const long long* at, long long pos_host, int ring, int ring_base,
                                         Q4HkSharedLayer L) {
    const long long cell = (at ? *at : pos_host) + blockIdx.x;
    const size_t r = (size_t) ring_base + (size_t) (cell % ring);
    const size_t chunk_idx = (size_t) (cell >> kHkChunkShift);
    const size_t row_in_chunk = (size_t) (cell & (kHkChunkRows - 1));
    for (int p = 0; p < L.n_planes; ++p) {
        if (L.plane[p].conv != 0) continue;
        const int rb = L.plane[p].row_bytes;
        uint8_t* dst = L.plane[p].host_chunks[chunk_idx] + row_in_chunk * rb;
        copy_vec16(dst, L.plane[p].dev + r * rb, (size_t) rb, threadIdx.x, blockDim.x);
    }
}

__global__ void hk_q4_store_chunked_kernel(const block_q4_0* __restrict__ stage_k,
                                           const block_q4_0* __restrict__ stage_v, const long long* at,
                                           long long pos_host, int ring, int ring_base, int kvw, int8_t* k_codes,
                                           uint16_t* k_scales, int8_t* v_codes, uint16_t* v_scales,
                                           uint8_t* const* h_k_q4_chunks, uint8_t* const* h_v_q4_chunks) {
    const long long cell = (at ? *at : pos_host) + blockIdx.x;
    const size_t r = (size_t) ring_base + (size_t) (cell % ring);
    const size_t chunk_idx = (size_t) (cell >> kHkChunkShift);
    const size_t row_in_chunk = (size_t) (cell & (kHkChunkRows - 1));
    const int nb = kvw / 32;
    const size_t q4row = (size_t) nb * sizeof(block_q4_0);
    for (int w = 0; w < 2; ++w) {
        const block_q4_0* st_ptr = (w == 0) ? stage_k : stage_v;
        if (!st_ptr) continue;
        const uint8_t* src = reinterpret_cast<const uint8_t*>(st_ptr) + (size_t) blockIdx.x * q4row;
        uint8_t* host = (w == 0 ? h_k_q4_chunks : h_v_q4_chunks)[chunk_idx] + row_in_chunk * q4row;
        int8_t* codes = (w == 0 ? k_codes : v_codes) + r * kvw;
        uint16_t* scales = (w == 0 ? k_scales : v_scales) + r * nb;
        for (int i = threadIdx.x; i < (int) q4row; i += blockDim.x) host[i] = src[i];
        for (int i = threadIdx.x; i < kvw; i += blockDim.x) {
            const int j = i & 31;
            const uint8_t byte = src[(size_t) (i >> 5) * 18 + 2 + (j & 15)];
            codes[i] = (int8_t) ((int) (j < 16 ? (byte & 0x0F) : (byte >> 4)) - 8);
        }
        for (int b = threadIdx.x; b < nb; b += blockDim.x)
            scales[b] = (uint16_t) (src[(size_t) b * 18] | (src[(size_t) b * 18 + 1] << 8));
    }
}

__global__ void hk_set_epoch_kernel(uint32_t* d_epoch, uint32_t val) { *d_epoch = val; }

}  // namespace

void q4_hk_q4_store(const block_q4_0* stage_k, const block_q4_0* stage_v, const long long* at, long long pos, int rows, int ring,
                    int kvw, int8_t* k_codes, uint16_t* k_scales, int8_t* v_codes, uint16_t* v_scales, uint8_t* h_k_q4,
                    uint8_t* h_v_q4, void* stream) {
    if (rows <= 0) return;
    hk_q4_store_kernel<<<rows, 128, 0, cs(stream)>>>(stage_k, stage_v, at, pos, ring, kvw, k_codes, k_scales, v_codes, v_scales, h_k_q4,
                                                     h_v_q4);
    checked("hk_q4_store");
}

void q4_hk_translate(const int32_t* sel_ids, int sel_cap, const int32_t* sel_count, int rows, int32_t* out_ids,
                     long long ring_lo, const long long* at, int n_call, int slack, int ring, int slots, int bypass,
                     const Q4HkLayer& L, const Q4HkScratch& S, void* stream) {
    if (rows <= 0) return;
    bool aligned = L.n_planes >= 1 && L.n_planes <= 4;
    for (int p = 0; aligned && p < L.n_planes; ++p) aligned = L.plane[p].row_bytes > 0 && (L.plane[p].conv != 0 || L.plane[p].row_bytes % 16 == 0);
    if (slots < kWays || slots % kWays != 0 || !aligned)
        throw std::invalid_argument("q4_hk_translate: slots must be a multiple of 32, 1 to 4 planes with rows of a multiple of 16 bytes");
    const int sets = slots / kWays;
    const int max_miss = rows * (sel_cap / 4 + 2);
    if (max_miss > S.miss_cap) throw std::invalid_argument("q4_hk_translate: more rows than the scratch holds");
    cudaStream_t st = cs(stream);
    const dim3 grid((unsigned) ((sel_cap + 255) / 256), (unsigned) rows);
    hk_probe_kernel<<<grid, 256, 0, st>>>(sel_ids, sel_cap, sel_count, out_ids, ring_lo, at, n_call, slack, ring, sets, L.ent, S.mark,
                                          S.miss_blk, S.counters, S.miss_cap);
    checked("hk_probe");
    hk_insert_fill_kernel<<<max_miss, 128, 0, st>>>(slots, sets, bypass, L.ent, S.miss_blk, S.miss_slot, S.counters, ring, L);
    checked("hk_insert_fill");
    hk_resolve_kernel<<<grid, 256, 0, st>>>(sel_ids, sel_cap, sel_count, out_ids, ring, S.mark, S.miss_slot);
    checked("hk_resolve");
    hk_unmark_kernel<<<(max_miss + 255) / 256, 256, 0, st>>>(S.mark, S.miss_blk, S.counters);
    checked("hk_unmark");
}

void q4_hk_mirror(const Q4HkLayer& L, const long long* at, long long pos, int rows, int ring, void* stream) {
    if (rows <= 0) return;
    hk_mirror_kernel<<<rows, 128, 0, cs(stream)>>>(at, pos, ring, L);
    checked("hk_mirror");
}

void q4_hk_at_add(const long long* at, int off, long long* out, void* stream) {
    hk_at_add_kernel<<<1, 1, 0, cs(stream)>>>(at, off, out);
    checked("hk_at_add");
}

void q4_hk_reset_counters(const Q4HkScratch& S, void* stream) {
    hk_reset_kernel<<<1, 16, 0, cs(stream)>>>(S.counters);
    checked("hk_reset");
}

void q4_hk_totals(const Q4HkScratch& S, unsigned long long* misses, unsigned long long* bypassed, unsigned long long* calls) {
    int32_t c[16] = {};
    if (cudaMemcpy(c, S.counters, sizeof(c), cudaMemcpyDeviceToHost) != cudaSuccess) checked("hk totals");
    *misses = *reinterpret_cast<unsigned long long*>(c + 8);
    *bypassed = *reinterpret_cast<unsigned long long*>(c + 10);
    *calls = *reinterpret_cast<unsigned long long*>(c + 14);
}

void q4_hk_clear(uint64_t* ent, int slots, void* stream) {
    if (cudaMemsetAsync(ent, 0, (size_t) slots * sizeof(uint64_t), cs(stream)) != cudaSuccess) checked("hk clear");
}

void q4_hk_translate_shared(const int32_t* sel_ids, int sel_cap, const int32_t* sel_count, int rows, int32_t* out_ids,
                            long long ring_lo, const long long* at, int n_call, int slack, int ring, int ring_base,
                            int cache_base, int slots, int bypass, const uint32_t* d_epoch, const Q4HkSharedLayer& L,
                            const Q4HkScratch& S, void* stream) {
    if (rows <= 0) return;
    bool ok = ring > 0 && ring_base >= 0 && cache_base >= ring_base + ring && slots >= kWays && slots % kWays == 0 &&
              bypass >= 0 && d_epoch != nullptr && L.ent != nullptr && L.n_planes >= 1 && L.n_planes <= 4;
    for (int p = 0; ok && p < L.n_planes; ++p)
        ok = L.plane[p].dev != nullptr && L.plane[p].host_chunks != nullptr && L.plane[p].row_bytes > 0 &&
             (L.plane[p].conv != 0 || L.plane[p].row_bytes % 16 == 0);
    if (!ok)
        throw std::invalid_argument(
            "q4_hk_translate_shared: invalid ring/cache geometry, slots (multiple of 32), or unaligned planes");
    const int sets = slots / kWays;
    const int max_miss = rows * (sel_cap / 4 + 2);
    if (max_miss > S.miss_cap) throw std::invalid_argument("q4_hk_translate_shared: more rows than the scratch holds");
    cudaStream_t st = cs(stream);
    const dim3 grid((unsigned) ((sel_cap + 255) / 256), (unsigned) rows);
    hk_probe_shared_kernel<<<grid, 256, 0, st>>>(sel_ids, sel_cap, sel_count, out_ids, ring_lo, at, n_call, slack, ring,
                                                 ring_base, cache_base, sets, d_epoch, L.ent, S.mark, S.miss_blk,
                                                 S.counters, S.miss_cap);
    checked("hk_probe_shared");
    hk_insert_fill_shared_kernel<<<max_miss, 128, 0, st>>>(slots, sets, bypass, L.ent, S.miss_blk, S.miss_slot,
                                                           S.counters, cache_base, d_epoch, L);
    checked("hk_insert_fill_shared");
    hk_resolve_shared_kernel<<<grid, 256, 0, st>>>(sel_ids, sel_cap, sel_count, out_ids, cache_base, S.mark,
                                                   S.miss_slot);
    checked("hk_resolve_shared");
    hk_unmark_kernel<<<(max_miss + 255) / 256, 256, 0, st>>>(S.mark, S.miss_blk, S.counters);
    checked("hk_unmark");
}

void q4_hk_mirror_chunked(const Q4HkSharedLayer& L, const long long* at, long long pos, int rows, int ring,
                          int ring_base, void* stream) {
    if (rows <= 0) return;
    bool ok = ring > 0 && ring_base >= 0 && L.n_planes >= 1 && L.n_planes <= 4;
    for (int p = 0; ok && p < L.n_planes; ++p)
        ok = L.plane[p].dev != nullptr && L.plane[p].host_chunks != nullptr && L.plane[p].row_bytes > 0 &&
             L.plane[p].row_bytes % 16 == 0;
    if (!ok) throw std::invalid_argument("q4_hk_mirror_chunked: invalid ring or plane alignment");
    hk_mirror_chunked_kernel<<<rows, 128, 0, cs(stream)>>>(at, pos, ring, ring_base, L);
    checked("hk_mirror_chunked");
}

void q4_hk_q4_store_chunked(const block_q4_0* stage_k, const block_q4_0* stage_v, const long long* at, long long pos,
                            int rows, int ring, int ring_base, int kvw, int8_t* k_codes, uint16_t* k_scales,
                            int8_t* v_codes, uint16_t* v_scales, uint8_t* const* h_k_q4_chunks,
                            uint8_t* const* h_v_q4_chunks, void* stream) {
    if (rows <= 0) return;
    hk_q4_store_chunked_kernel<<<rows, 128, 0, cs(stream)>>>(stage_k, stage_v, at, pos, ring, ring_base, kvw, k_codes,
                                                             k_scales, v_codes, v_scales, h_k_q4_chunks, h_v_q4_chunks);
    checked("hk_q4_store_chunked");
}

void q4_hk_set_epoch(uint32_t* d_epoch, uint32_t val, void* stream) {
    hk_set_epoch_kernel<<<1, 1, 0, cs(stream)>>>(d_epoch, val);
    checked("hk_set_epoch");
}

bool q4_hk_supported() { return true; }

#else

void q4_hk_translate(const int32_t*, int, const int32_t*, int, int32_t*, long long, const long long*, int, int, int, int, int,
                     const Q4HkLayer&, const Q4HkScratch&, void*) {
    throw std::runtime_error("--kv-block-cache is supported on CUDA and HIP builds only");
}
void q4_hk_mirror(const Q4HkLayer&, const long long*, long long, int, int, void*) {
    throw std::runtime_error("--kv-block-cache is supported on CUDA and HIP builds only");
}
void q4_hk_at_add(const long long*, int, long long*, void*) { throw std::runtime_error("--kv-block-cache is supported on CUDA and HIP builds only"); }
void q4_hk_reset_counters(const Q4HkScratch&, void*) { throw std::runtime_error("--kv-block-cache is supported on CUDA and HIP builds only"); }
void q4_hk_totals(const Q4HkScratch&, unsigned long long*, unsigned long long*, unsigned long long*) {
    throw std::runtime_error("--kv-block-cache is supported on CUDA and HIP builds only");
}
void q4_hk_clear(uint64_t*, int, void*) { throw std::runtime_error("--kv-block-cache is supported on CUDA and HIP builds only"); }
void q4_hk_q4_store(const block_q4_0*, const block_q4_0*, const long long*, long long, int, int, int, int8_t*, uint16_t*, int8_t*,
                    uint16_t*, uint8_t*, uint8_t*, void*) {
    throw std::runtime_error("--kv-block-cache is supported on CUDA and HIP builds only");
}
void q4_hk_translate_shared(const int32_t*, int, const int32_t*, int, int32_t*, long long, const long long*, int, int,
                            int, int, int, int, int, const uint32_t*, const Q4HkSharedLayer&, const Q4HkScratch&,
                            void*) {
    throw std::runtime_error("--kv-block-cache is supported on CUDA and HIP builds only");
}
void q4_hk_mirror_chunked(const Q4HkSharedLayer&, const long long*, long long, int, int, int, void*) {
    throw std::runtime_error("--kv-block-cache is supported on CUDA and HIP builds only");
}
void q4_hk_q4_store_chunked(const block_q4_0*, const block_q4_0*, const long long*, long long, int, int, int, int,
                            int8_t*, uint16_t*, int8_t*, uint16_t*, uint8_t* const*, uint8_t* const*, void*) {
    throw std::runtime_error("--kv-block-cache is supported on CUDA and HIP builds only");
}
void q4_hk_set_epoch(uint32_t*, uint32_t, void*) {
    throw std::runtime_error("--kv-block-cache is supported on CUDA and HIP builds only");
}
bool q4_hk_supported() { return false; }

#endif

}  // namespace strata::poly
