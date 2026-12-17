// src/poly/basinkv_test.cu - Comprehensive GPU unit tests for BasinKV (CUDA & HIP).
// Exits with code 77 (CTest SKIP) when no GPU is available.
#include "basinkv.hpp"
#include "strata/poly/kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace strata::poly;

namespace {

int g_failures = 0;

void check_cuda(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        std::fprintf(stderr, "CUDA ERROR (%s): %s\n", what, cudaGetErrorString(err));
        std::exit(1);
    }
}

void expect_true(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_failures;
    }
}

template <class Fn>
void expect_throws(Fn&& fn, const char* msg) {
    try {
        fn();
    } catch (const std::exception&) {
        return;
    }
    std::fprintf(stderr, "FAIL (expected exception): %s\n", msg);
    ++g_failures;
}

// Reference orthonormal Walsh-Hadamard transform on host (FP64) matching basinkv.cu's block-64/32 butterfly
void fwht_block_f64(double* v, int n) {
    for (int len = 1; len < n; len <<= 1) {
        for (int i = 0; i < n; i += (len << 1)) {
            for (int j = 0; j < len; ++j) {
                double a = v[i + j];
                double b = v[i + j + len];
                v[i + j] = a + b;
                v[i + j + len] = a - b;
            }
        }
    }
    const double inv = 1.0 / std::sqrt(static_cast<double>(n));
    for (int i = 0; i < n; ++i) v[i] *= inv;
}

void wht_forward_f64(const std::vector<double>& in, const std::vector<float>& signs, std::vector<double>& out) {
    const int D = static_cast<int>(in.size());
    out.resize(D);
    for (int i = 0; i < D; ++i) out[i] = in[i] * static_cast<double>(signs[i]);
    if (D == 64 || D == 128 || D == 256 || D == 512) {
        // Matches basinkv.cu: 64-wide block WHT per tile, OR full power-of-2? Check basinkv.cu!
        // In basinkv.cu, warp WHT runs full power-of-2 for 64/128/256/512 and 64-wide tiles for 192/320.
        fwht_block_f64(out.data(), D);
    } else {
        for (int off = 0; off < D; off += 64) fwht_block_f64(out.data() + off, 64);
    }
}

// Verify strict bijection & valid ranges of page tables
void verify_page_table_invariants(BasinKvPool& pool, int32_t layer, const char* label) {
    const auto& cfg = pool.config();
    const int32_t H = cfg.n_head_kv;
    const int32_t W = cfg.resident_blocks();
    const int32_t M = cfg.max_blocks();
    const int32_t sl = pool.seq_len(layer);
    std::vector<int32_t> g2c, c2g;
    pool.read_page_tables(layer, g2c, c2g);

    for (int32_t h = 0; h < H; ++h) {
        const int32_t* g = g2c.data() + static_cast<size_t>(h) * W;
        const int32_t* c = c2g.data() + static_cast<size_t>(h) * M;
        for (int32_t s = 0; s < W; ++s) {
            int32_t b = g[s];
            if (b != -1) {
                if (b < 0 || b >= M || c[b] != s) {
                    std::fprintf(stderr, "FAIL [%s]: g2c[%d][%d]=%d but c2g[%d][%d]=%d\n",
                                 label, h, s, b, h, b, (b >= 0 && b < M) ? c[b] : -999);
                    ++g_failures;
                    return;
                }
            }
        }
        for (int32_t b = 0; b < M; ++b) {
            int32_t s = c[b];
            if (s != -1) {
                if (s < 0 || s >= W || g[s] != b) {
                    std::fprintf(stderr, "FAIL [%s]: c2g[%d][%d]=%d but g2c[%d][%d]=%d\n",
                                 label, h, b, s, h, s, (s >= 0 && s < W) ? g[s] : -999);
                    ++g_failures;
                    return;
                }
            }
        }
        // Zero-hole check in sparse steady state: every slot 0..W-1 must be occupied!
        if (sl > cfg.resident_tokens()) {
            for (int32_t s = 0; s < W; ++s) {
                if (g[s] < 0) {
                    std::fprintf(stderr, "FAIL [%s]: hole at head=%d slot=%d (seq_len=%d)\n", label, h, s, sl);
                    ++g_failures;
                    return;
                }
            }
            for (int32_t s = 0; s < cfg.sink_blocks; ++s) {
                if (g[s] != s) {
                    std::fprintf(stderr, "FAIL [%s]: sink slot %d corrupted (%d)\n", label, s, g[s]);
                    ++g_failures;
                    return;
                }
            }
        }
    }
}

// ---- Test 1: Quest INT8 outward rounding exactness + Shrunk-Box scoring parity ----
void test_quest_index_and_scoring() {
    std::printf("Test 1: Quest INT8 outward rounding & Shrunk-Box scoring parity...\n");
    for (int D : {128, 256}) {
        for (float alpha : {0.25f, 1.0f}) {
            BasinKvConfig cfg;
            cfg.n_layers = 1;
            cfg.n_head_q = 16;
            cfg.n_head_kv = 2;
            cfg.head_dim = D;
            cfg.block_size = 16;
            cfg.sink_blocks = 2;
            cfg.sparse_blocks = 10;
            cfg.local_blocks = 4;
            cfg.max_seq_len = 512;
            cfg.quest_alpha = alpha;
            cfg.index_mode = BasinIndexMode::kQuestInt8;
            cfg.host_quant = BasinHostQuant::kInt8;

            BasinKvPool pool;
            pool.init(cfg);

            std::mt19937 rng(12345 + D * 7 + (alpha < 0.5f ? 1 : 2));
            std::normal_distribution<float> nd(0.0f, 1.5f);
            const int32_t seq_len = 480;   // 30 full blocks
            const int32_t Hk = cfg.n_head_kv;
            const int32_t Hq = cfg.n_head_q;
            std::vector<float> h_k(static_cast<size_t>(seq_len) * Hk * D);
            std::vector<float> h_v(static_cast<size_t>(seq_len) * Hk * D);
            for (size_t i = 0; i < h_k.size(); ++i) {
                h_k[i] = nd(rng);
                h_v[i] = nd(rng);
            }
            // Inject adversarial values in block 5: near-zero, identical, large magnitude
            for (int t = 0; t < 16; ++t) {
                h_k[static_cast<size_t>(5 * 16 + t) * Hk * D + 0] = 1e-4f;
                h_k[static_cast<size_t>(5 * 16 + t) * Hk * D + 1] = -42.5f;
                h_k[static_cast<size_t>(5 * 16 + t) * Hk * D + 2] = (t == 7) ? 31.25f : -0.001f;
            }

            float *d_k = nullptr, *d_v = nullptr, *d_q = nullptr, *d_scores = nullptr;
            check_cuda(cudaMalloc(&d_k, h_k.size() * sizeof(float)), "t1 dk");
            check_cuda(cudaMalloc(&d_v, h_v.size() * sizeof(float)), "t1 dv");
            check_cuda(cudaMalloc(&d_q, static_cast<size_t>(Hq) * D * sizeof(float)), "t1 dq");
            check_cuda(cudaMalloc(&d_scores, static_cast<size_t>(Hk) * cfg.max_blocks() * sizeof(float)), "t1 ds");
            check_cuda(cudaMemcpy(d_k, h_k.data(), h_k.size() * sizeof(float), cudaMemcpyHostToDevice), "t1 h2d k");
            check_cuda(cudaMemcpy(d_v, h_v.data(), h_v.size() * sizeof(float), cudaMemcpyHostToDevice), "t1 h2d v");

            pool.append_prefill_chunk_f32(0, d_k, d_v, 0, seq_len);
            check_cuda(cudaDeviceSynchronize(), "t1 sync prefill");

            // Read back Quest INT8 bounds and verify STRICT outward rounding vs FP16-rounded K!
            std::vector<int8_t> qmin, qmax;
            std::vector<float> smin, smax;
            pool.read_quest_index(0, qmin, qmax, smin, smax);
            const int32_t M = cfg.max_blocks();
            const int32_t n_blks = seq_len / cfg.block_size;
            int bound_violations = 0;
            for (int32_t h = 0; h < Hk; ++h) {
                for (int32_t b = 0; b < n_blks; ++b) {
                    const int64_t bidx = static_cast<int64_t>(h) * M + b;
                    const float smn = smin[bidx], smx = smax[bidx];
                    for (int32_t d = 0; d < D; ++d) {
                        float mn = std::numeric_limits<float>::infinity();
                        float mx = -std::numeric_limits<float>::infinity();
                        for (int32_t t = 0; t < cfg.block_size; ++t) {
                            float orig = h_k[(static_cast<size_t>(b * cfg.block_size + t) * Hk + h) * D + d];
                            float f16 = __half2float(__float2half(orig));
                            mn = std::min(mn, f16);
                            mx = std::max(mx, f16);
                        }
                        const float rmin = static_cast<float>(qmin[bidx * D + d]) * smn;
                        const float rmax = static_cast<float>(qmax[bidx * D + d]) * smx;
                        if (rmin > mn + 1e-6f || rmax < mx - 1e-6f) ++bound_violations;
                    }
                }
            }
            expect_true(bound_violations == 0, "Quest INT8 outward rounding has zero violations");

            // Score query on GPU and compare against exact FP64 Shrunk-Box reference using the sealed bounds
            std::vector<float> h_q(static_cast<size_t>(Hq) * D);
            for (float& x : h_q) x = nd(rng);
            check_cuda(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice), "t1 h2d q");
            pool.score_layer_f32(0, d_q, d_scores);
            check_cuda(cudaDeviceSynchronize(), "t1 score sync");

            std::vector<float> gpu_scores(static_cast<size_t>(Hk) * M);
            check_cuda(cudaMemcpy(gpu_scores.data(), d_scores, gpu_scores.size() * sizeof(float), cudaMemcpyDeviceToHost), "t1 d2h s");

            const int32_t elig_start = cfg.sink_blocks;
            const int32_t elig_end = n_blks - cfg.local_blocks;
            const int32_t G = Hq / Hk;
            double max_err = 0.0;
            for (int32_t h = 0; h < Hk; ++h) {
                for (int32_t b = elig_start; b < elig_end; ++b) {
                    const int64_t bidx = static_cast<int64_t>(h) * M + b;
                    double best = -std::numeric_limits<double>::infinity();
                    for (int32_t g = 0; g < G; ++g) {
                        const float* qp = h_q.data() + static_cast<size_t>(h * G + g) * D;
                        double acc_max = 0.0, acc_min = 0.0;
                        for (int32_t d = 0; d < D; ++d) {
                            double qv = qp[d];
                            double qa = std::fabs(qv);
                            double wp = 0.5 * (qv + static_cast<double>(alpha) * qa);
                            double wm = 0.5 * (qv - static_cast<double>(alpha) * qa);
                            acc_max += wp * static_cast<double>(qmax[bidx * D + d]);
                            acc_min += wm * static_cast<double>(qmin[bidx * D + d]);
                        }
                        double sc = acc_max * static_cast<double>(smax[bidx]) + acc_min * static_cast<double>(smin[bidx]);
                        best = std::max(best, sc);
                    }
                    double err = std::fabs(static_cast<double>(gpu_scores[bidx]) - best);
                    max_err = std::max(max_err, err);
                }
            }
            expect_true(max_err < 1e-3, "Quest shrunk-box GPU score matches FP64 reference");

            cudaFree(d_scores);
            cudaFree(d_q);
            cudaFree(d_v);
            cudaFree(d_k);
        }
    }
}

// ---- Test 2: SphereIndex INT4 WHT sealing & scoring parity ----
void test_sphere_index_and_scoring() {
    std::printf("Test 2: SphereIndex INT4 WHT sealing & scoring parity (D=64, 128, 256, 512)...\n");
    for (int D : {64, 128, 256, 512}) {
        BasinKvConfig cfg;
        cfg.n_layers = 1;
        cfg.n_head_q = 8;
        cfg.n_head_kv = 2;
        cfg.head_dim = D;
        cfg.rope_dim = std::min(64, D);
        cfg.block_size = 16;
        cfg.sink_blocks = 2;
        cfg.sparse_blocks = 10;
        cfg.local_blocks = 4;
        cfg.max_seq_len = 512;
        cfg.sphere_beta = 0.10f;
        cfg.index_mode = BasinIndexMode::kSphereInt4;
        cfg.host_quant = BasinHostQuant::kWhtInt4;

        BasinKvPool pool;
        pool.init(cfg);

        std::mt19937 rng(777 + D);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        const int32_t seq_len = 480;
        const int32_t Hk = cfg.n_head_kv;
        const int32_t Hq = cfg.n_head_q;
        std::vector<float> h_k(static_cast<size_t>(seq_len) * Hk * D);
        std::vector<float> h_v(static_cast<size_t>(seq_len) * Hk * D);
        for (size_t i = 0; i < h_k.size(); ++i) {
            h_k[i] = nd(rng);
            h_v[i] = nd(rng);
        }
        // Plant an aligned needle block at block 10 so query clearly ranks it #1
        std::vector<float> h_q(static_cast<size_t>(Hq) * D);
        for (float& x : h_q) x = nd(rng);
        for (int32_t h = 0; h < Hk; ++h) {
            for (int32_t t = 0; t < cfg.block_size; ++t) {
                for (int32_t d = 0; d < D; ++d) {
                    h_k[(static_cast<size_t>(10 * cfg.block_size + t) * Hk + h) * D + d] =
                        3.5f * h_q[static_cast<size_t>(h * (Hq / Hk)) * D + d];
                }
            }
        }

        float *d_k = nullptr, *d_v = nullptr, *d_q = nullptr, *d_scores = nullptr;
        check_cuda(cudaMalloc(&d_k, h_k.size() * sizeof(float)), "t2 dk");
        check_cuda(cudaMalloc(&d_v, h_v.size() * sizeof(float)), "t2 dv");
        check_cuda(cudaMalloc(&d_q, h_q.size() * sizeof(float)), "t2 dq");
        check_cuda(cudaMalloc(&d_scores, static_cast<size_t>(Hk) * cfg.max_blocks() * sizeof(float)), "t2 ds");
        check_cuda(cudaMemcpy(d_k, h_k.data(), h_k.size() * sizeof(float), cudaMemcpyHostToDevice), "t2 h2d k");
        check_cuda(cudaMemcpy(d_v, h_v.data(), h_v.size() * sizeof(float), cudaMemcpyHostToDevice), "t2 h2d v");
        check_cuda(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice), "t2 h2d q");

        pool.append_prefill_chunk_f32(0, d_k, d_v, 0, seq_len);
        pool.score_layer_f32(0, d_q, d_scores);
        check_cuda(cudaDeviceSynchronize(), "t2 sync");

        std::vector<uint8_t> packed;
        std::vector<float> scales;
        std::vector<uint16_t> radii_f16;
        pool.read_sphere_index(0, packed, scales, radii_f16);
        std::vector<float> gpu_scores(static_cast<size_t>(Hk) * cfg.max_blocks());
        check_cuda(cudaMemcpy(gpu_scores.data(), d_scores, gpu_scores.size() * sizeof(float), cudaMemcpyDeviceToHost), "t2 d2h");

        // Verify planted needle block 10 is strict argmax on every KV head
        const int32_t M = cfg.max_blocks();
        const int32_t elig_start = cfg.sink_blocks;
        const int32_t elig_end = (seq_len / cfg.block_size) - cfg.local_blocks;
        for (int32_t h = 0; h < Hk; ++h) {
            int32_t best_blk = -1;
            float best_sc = -std::numeric_limits<float>::infinity();
            for (int32_t b = elig_start; b < elig_end; ++b) {
                float sc = gpu_scores[static_cast<size_t>(h) * M + b];
                if (sc > best_sc) { best_sc = sc; best_blk = b; }
            }
            expect_true(best_blk == 10, "SphereIndex ranks planted needle block #1");
        }

        // Verify SphereIndex score matches FP64 reference reconstructed from packed WHT-INT4 centroid + radii
        std::vector<float> signs;
        basinkv_generate_wht_signs(D, cfg.wht_seed, signs);
        const int32_t G = Hq / Hk;
        double max_err = 0.0;
        for (int32_t h = 0; h < Hk; ++h) {
            std::vector<std::vector<double>> q_rot(G);
            std::vector<double> qn_rope(G, 0.0), qn_nope(G, 0.0);
            for (int32_t g = 0; g < G; ++g) {
                std::vector<double> qd(D);
                for (int32_t d = 0; d < D; ++d) {
                    qd[d] = h_q[static_cast<size_t>(h * G + g) * D + d];
                    if (d < cfg.effective_rope_dim()) qn_rope[g] += qd[d] * qd[d];
                    else qn_nope[g] += qd[d] * qd[d];
                }
                qn_rope[g] = std::sqrt(qn_rope[g]);
                qn_nope[g] = std::sqrt(qn_nope[g]);
                wht_forward_f64(qd, signs, q_rot[g]);
            }
            for (int32_t b = elig_start; b < elig_end; ++b) {
                const int64_t bidx = static_cast<int64_t>(h) * M + b;
                const double sc_scale = scales[bidx];
                const double r_rope = __half2float(*reinterpret_cast<const half*>(&radii_f16[bidx * 2 + 0]));
                const double r_nope = __half2float(*reinterpret_cast<const half*>(&radii_f16[bidx * 2 + 1]));
                double best = -std::numeric_limits<double>::infinity();
                for (int32_t g = 0; g < G; ++g) {
                    double dot = 0.0;
                    for (int32_t p = 0; p < D / 2; ++p) {
                        uint8_t byte = packed[bidx * (D / 2) + p];
                        int lo = static_cast<int>(byte & 0x0Fu) - 8;
                        int hi = static_cast<int>((byte >> 4) & 0x0Fu) - 8;
                        dot += q_rot[g][2 * p] * static_cast<double>(lo) + q_rot[g][2 * p + 1] * static_cast<double>(hi);
                    }
                    double val = dot * sc_scale + static_cast<double>(cfg.sphere_beta) * (qn_rope[g] * r_rope + qn_nope[g] * r_nope);
                    best = std::max(best, val);
                }
                max_err = std::max(max_err, std::fabs(static_cast<double>(gpu_scores[bidx]) - best));
            }
        }
        expect_true(max_err < 1e-2, "SphereIndex GPU score matches FP64 WHT-INT4 reference");

        cudaFree(d_scores);
        cudaFree(d_q);
        cudaFree(d_v);
        cudaFree(d_k);
    }
}

// ---- Test 3: Radix Top-K + 1-hop successor co-fetch + LRS eviction + bijection ----
void test_topk_successor_eviction() {
    std::printf("Test 3: Radix Top-K + 1-hop successor co-fetch + LRS eviction + bijection...\n");
    BasinKvConfig cfg;
    cfg.n_layers = 1;
    cfg.n_head_q = 8;
    cfg.n_head_kv = 2;
    cfg.head_dim = 64;
    cfg.block_size = 16;
    cfg.sink_blocks = 2;
    cfg.sparse_blocks = 6;
    cfg.local_blocks = 4;
    cfg.max_seq_len = 1024;
    cfg.transfer_cap = 4;
    cfg.successor_cofetch = true;

    BasinKvPool pool;
    pool.init(cfg);

    // Prefill 640 tokens (40 blocks: sink [0..1], eligible [2..35], local [36..39])
    const int32_t seq_len = 640;
    std::vector<float> zeros(static_cast<size_t>(seq_len) * cfg.n_head_kv * cfg.head_dim, 0.25f);
    float *d_k = nullptr, *d_v = nullptr, *d_scores = nullptr;
    check_cuda(cudaMalloc(&d_k, zeros.size() * sizeof(float)), "t3 dk");
    check_cuda(cudaMalloc(&d_v, zeros.size() * sizeof(float)), "t3 dv");
    check_cuda(cudaMalloc(&d_scores, static_cast<size_t>(cfg.n_head_kv) * cfg.max_blocks() * sizeof(float)), "t3 ds");
    check_cuda(cudaMemcpy(d_k, zeros.data(), zeros.size() * sizeof(float), cudaMemcpyHostToDevice), "t3 h2d k");
    check_cuda(cudaMemcpy(d_v, zeros.data(), zeros.size() * sizeof(float), cudaMemcpyHostToDevice), "t3 h2d v");
    pool.append_prefill_chunk_f32(0, d_k, d_v, 0, seq_len);
    check_cuda(cudaDeviceSynchronize(), "t3 sync");
    verify_page_table_invariants(pool, 0, "t3_after_prefill");

    // Craft scores with NaN, -Inf, ties, and a single huge spike at block 10 (whose successor 11 has low raw score!)
    const int32_t M = cfg.max_blocks();
    std::vector<float> scores(static_cast<size_t>(cfg.n_head_kv) * M, 1.0f);
    for (int32_t h = 0; h < cfg.n_head_kv; ++h) {
        float* row = scores.data() + static_cast<size_t>(h) * M;
        row[5] = std::numeric_limits<float>::quiet_NaN();
        row[6] = -std::numeric_limits<float>::infinity();
        row[10] = 100.0f;   // needle!
        row[11] = -5.0f;    // low raw score, MUST be boosted by 1-hop successor co-fetch to nextafter(100, -inf)!
        row[20] = 50.0f;    // tie pair
        row[21] = -2.0f;    // successor of 20
        row[25] = 50.0f;    // tied with 20
    }
    check_cuda(cudaMemcpy(d_scores, scores.data(), scores.size() * sizeof(float), cudaMemcpyHostToDevice), "t3 h2d sc");

    pool.run_select_from_scores(0, d_scores, 2, 36, /*step=*/10, /*cap_override=*/4);
    check_cuda(cudaDeviceSynchronize(), "t3 select1");
    verify_page_table_invariants(pool, 0, "t3_after_select1");

    std::vector<int32_t> g2c, c2g;
    pool.read_page_tables(0, g2c, c2g);
    for (int32_t h = 0; h < cfg.n_head_kv; ++h) {
        const int32_t* c = c2g.data() + static_cast<size_t>(h) * M;
        expect_true(c[10] >= cfg.sink_blocks && c[10] < cfg.local_slot_start(), "block 10 admitted to sparse");
        expect_true(c[11] >= cfg.sink_blocks && c[11] < cfg.local_slot_start(), "successor block 11 co-fetched to sparse");
        expect_true(c[5] == -1 && c[6] == -1, "NaN and -Inf blocks never admitted");
    }

    // Step 2: protect block 10 & 11, admit new blocks 15 & 16 -> verify 10 & 11 stay resident (LRS protected)
    std::fill(scores.begin(), scores.end(), 0.0f);
    for (int32_t h = 0; h < cfg.n_head_kv; ++h) {
        float* row = scores.data() + static_cast<size_t>(h) * M;
        row[10] = 80.0f;
        row[15] = 90.0f;
    }
    check_cuda(cudaMemcpy(d_scores, scores.data(), scores.size() * sizeof(float), cudaMemcpyHostToDevice), "t3 h2d sc2");
    pool.run_select_from_scores(0, d_scores, 2, 36, /*step=*/20, /*cap_override=*/4);
    check_cuda(cudaDeviceSynchronize(), "t3 select2");
    verify_page_table_invariants(pool, 0, "t3_after_select2");

    pool.read_page_tables(0, g2c, c2g);
    for (int32_t h = 0; h < cfg.n_head_kv; ++h) {
        const int32_t* c = c2g.data() + static_cast<size_t>(h) * M;
        expect_true(c[10] >= cfg.sink_blocks && c[10] < cfg.local_slot_start(), "block 10 protected");
        expect_true(c[11] >= cfg.sink_blocks && c[11] < cfg.local_slot_start(), "block 11 protected");
        expect_true(c[15] >= cfg.sink_blocks && c[15] < cfg.local_slot_start(), "block 15 admitted");
        expect_true(c[16] >= cfg.sink_blocks && c[16] < cfg.local_slot_start(), "successor block 16 admitted");
    }

    cudaFree(d_scores);
    cudaFree(d_v);
    cudaFree(d_k);
}

// ---- Test 4: Short-context (<= resident) 100% BIT-IDENTICAL hot slab & attend() vs dense FP16 ----
void test_short_context_bit_identical() {
    std::printf("Test 4: Short-context 100%% bit-identical parity vs dense FP16 store_f16 + attend()...\n");
    BasinKvConfig cfg;
    cfg.n_layers = 1;
    cfg.n_head_q = 16;
    cfg.n_head_kv = 2;
    cfg.head_dim = 256;
    cfg.block_size = 16;
    cfg.sink_blocks = 2;
    cfg.sparse_blocks = 10;
    cfg.local_blocks = 4;    // W = 16, resident = 256
    cfg.max_seq_len = 1024;

    BasinKvPool pool;
    pool.init(cfg);

    const int32_t Hq = cfg.n_head_q, Hk = cfg.n_head_kv, D = cfg.head_dim;
    const int32_t kv_stride = Hk * D;
    const int32_t prefill_n = 200;
    const int32_t decode_n = 56;   // total = 256 == resident
    const int32_t total_n = prefill_n + decode_n;

    std::mt19937 rng(4242);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> h_k(static_cast<size_t>(total_n) * kv_stride);
    std::vector<float> h_v(static_cast<size_t>(total_n) * kv_stride);
    std::vector<float> h_q(static_cast<size_t>(Hq) * D);
    for (float& x : h_k) x = nd(rng);
    for (float& x : h_v) x = nd(rng);
    for (float& x : h_q) x = nd(rng);

    float *d_k = nullptr, *d_v = nullptr, *d_q = nullptr, *d_score = nullptr, *d_out_dense = nullptr, *d_out_basin = nullptr;
    uint16_t *d_dense_k = nullptr, *d_dense_v = nullptr;
    check_cuda(cudaMalloc(&d_k, h_k.size() * sizeof(float)), "t4 dk");
    check_cuda(cudaMalloc(&d_v, h_v.size() * sizeof(float)), "t4 dv");
    check_cuda(cudaMalloc(&d_q, h_q.size() * sizeof(float)), "t4 dq");
    check_cuda(cudaMalloc(&d_score, static_cast<size_t>(Hq) * total_n * 4 * sizeof(float)), "t4 dscore");
    check_cuda(cudaMalloc(&d_out_dense, h_q.size() * sizeof(float)), "t4 od");
    check_cuda(cudaMalloc(&d_out_basin, h_q.size() * sizeof(float)), "t4 ob");
    check_cuda(cudaMalloc(&d_dense_k, h_k.size() * sizeof(uint16_t)), "t4 ddk");
    check_cuda(cudaMalloc(&d_dense_v, h_v.size() * sizeof(uint16_t)), "t4 ddv");
    check_cuda(cudaMemcpy(d_k, h_k.data(), h_k.size() * sizeof(float), cudaMemcpyHostToDevice), "t4 h2d k");
    check_cuda(cudaMemcpy(d_v, h_v.data(), h_v.size() * sizeof(float), cudaMemcpyHostToDevice), "t4 h2d v");
    check_cuda(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice), "t4 h2d q");

    // Dense FP16 path
    store_f16(d_k, d_dense_k, kv_stride, 0, total_n, nullptr);
    store_f16(d_v, d_dense_v, kv_stride, 0, total_n, nullptr);

    // BasinKV path: prefill 200 + eager single-token decode 56
    pool.append_prefill_chunk_f32(0, d_k, d_v, 0, prefill_n);
    for (int32_t t = 0; t < decode_n; ++t) {
        const size_t off = static_cast<size_t>(prefill_n + t) * kv_stride;
        pool.append_decode_token_f32(0, d_k + off, d_v + off, prefill_n + t);
        pool.submit_lookahead_f32(0, d_q);
    }

    const float scale = 1.0f / std::sqrt(static_cast<float>(D));
    attend(d_q, d_dense_k, d_dense_v, total_n - 1, 1, d_score, 1, d_out_dense, D, Hq, Hk, scale, nullptr);
    attend(d_q, pool.hot_k(0), pool.hot_v(0), pool.effective_pos(total_n - 1), 1, d_score, 1, d_out_basin, D, Hq, Hk,
           scale, nullptr);
    check_cuda(cudaDeviceSynchronize(), "t4 sync");

    // Bit-for-bit hot slab & output comparison
    std::vector<uint16_t> dense_k(h_k.size()), basin_k(h_k.size()), dense_v(h_v.size()), basin_v(h_v.size());
    check_cuda(cudaMemcpy(dense_k.data(), d_dense_k, dense_k.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost), "t4 d2h dk");
    check_cuda(cudaMemcpy(basin_k.data(), pool.hot_k(0), basin_k.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost), "t4 d2h bk");
    check_cuda(cudaMemcpy(dense_v.data(), d_dense_v, dense_v.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost), "t4 d2h dv");
    check_cuda(cudaMemcpy(basin_v.data(), pool.hot_v(0), basin_v.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost), "t4 d2h bv");
    expect_true(dense_k == basin_k, "short-context hot_k is 100% bit-identical to store_f16");
    expect_true(dense_v == basin_v, "short-context hot_v is 100% bit-identical to store_f16");

    std::vector<uint32_t> od(h_q.size()), ob(h_q.size());
    check_cuda(cudaMemcpy(od.data(), d_out_dense, od.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost), "t4 d2h od");
    check_cuda(cudaMemcpy(ob.data(), d_out_basin, ob.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost), "t4 d2h ob");
    expect_true(od == ob, "short-context attend() output is 100% bit-identical to dense FP16");

    cudaFree(d_dense_v);
    cudaFree(d_dense_k);
    cudaFree(d_out_basin);
    cudaFree(d_out_dense);
    cudaFree(d_score);
    cudaFree(d_q);
    cudaFree(d_v);
    cudaFree(d_k);
}

// ---- Test 5: Long-context decode + UVA & non-UVA gather (INT8 & WHT-INT4) ----
void test_long_context_gather(BasinIndexMode idx_mode, BasinHostQuant hq_mode, bool disable_uva) {
    std::printf("Test 5: Long-context gather (idx=%s, host=%s, uva=%s)...\n",
                basinkv_index_mode_name(idx_mode), basinkv_host_quant_name(hq_mode), disable_uva ? "off" : "on");
    BasinKvConfig cfg;
    cfg.n_layers = 1;
    cfg.n_head_q = 16;
    cfg.n_head_kv = 2;
    cfg.head_dim = 256;
    cfg.rope_dim = 64;
    cfg.block_size = 16;
    cfg.sink_blocks = 2;
    cfg.sparse_blocks = 10;
    cfg.local_blocks = 4;    // W = 16 (256 hot tokens)
    cfg.max_seq_len = 1024;
    cfg.transfer_cap = 4;
    cfg.index_mode = idx_mode;
    cfg.host_quant = hq_mode;
    cfg.disable_uva = disable_uva;

    BasinKvPool pool;
    pool.init(cfg);
    if (disable_uva) expect_true(!pool.is_using_uva(), "disable_uva forces staged fallback");

    const int32_t Hq = cfg.n_head_q, Hk = cfg.n_head_kv, D = cfg.head_dim;
    const int32_t kv_stride = Hk * D;
    const int32_t prefill_n = 512;   // 32 blocks (cold eligible = [2..27])
    const int32_t decode_n = 40;     // crosses 2+ block boundaries
    const int32_t total_n = prefill_n + decode_n;

    std::mt19937 rng(9900 + static_cast<int>(idx_mode) * 10 + static_cast<int>(hq_mode) * 3 + (disable_uva ? 1 : 0));
    std::normal_distribution<float> nd(0.0f, 0.7f);
    std::vector<float> h_k(static_cast<size_t>(total_n) * kv_stride);
    std::vector<float> h_v(static_cast<size_t>(total_n) * kv_stride);
    std::vector<float> h_q(static_cast<size_t>(Hq) * D);
    for (float& x : h_k) x = nd(rng);
    for (float& x : h_v) x = nd(rng);
    for (float& x : h_q) x = nd(rng);

    // Plant a strong needle in cold block 8 (tokens 128..143) with known distinct V values
    for (int32_t t = 0; t < cfg.block_size; ++t) {
        for (int32_t h = 0; h < Hk; ++h) {
            for (int32_t d = 0; d < D; ++d) {
                const size_t idx = (static_cast<size_t>(8 * cfg.block_size + t) * Hk + h) * D + d;
                h_k[idx] = 4.0f * h_q[static_cast<size_t>(h * (Hq / Hk)) * D + d];
                h_v[idx] = (d % 2 == 0) ? 1.25f : -0.75f;
            }
        }
    }

    float *d_k = nullptr, *d_v = nullptr, *d_q = nullptr;
    check_cuda(cudaMalloc(&d_k, h_k.size() * sizeof(float)), "t5 dk");
    check_cuda(cudaMalloc(&d_v, h_v.size() * sizeof(float)), "t5 dv");
    check_cuda(cudaMalloc(&d_q, h_q.size() * sizeof(float)), "t5 dq");
    check_cuda(cudaMemcpy(d_k, h_k.data(), h_k.size() * sizeof(float), cudaMemcpyHostToDevice), "t5 h2d k");
    check_cuda(cudaMemcpy(d_v, h_v.data(), h_v.size() * sizeof(float), cudaMemcpyHostToDevice), "t5 h2d v");
    check_cuda(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice), "t5 h2d q");

    pool.append_prefill_chunk_f32(0, d_k, d_v, 0, prefill_n);
    pool.submit_lookahead_f32(0, d_q);

    for (int32_t t = 0; t < decode_n; ++t) {
        const size_t off = static_cast<size_t>(prefill_n + t) * kv_stride;
        pool.append_decode_token_f32(0, d_k + off, d_v + off, prefill_n + t);
        pool.submit_lookahead_f32(0, d_q);
    }
    pool.wait_layer_ready(0);
    check_cuda(cudaDeviceSynchronize(), "t5 sync");
    verify_page_table_invariants(pool, 0, "t5_after_decode");

    // Verify block 8 & successor block 9 are resident in sparse slots AND gathered V matches planted values!
    std::vector<int32_t> g2c, c2g;
    pool.read_page_tables(0, g2c, c2g);
    std::vector<uint16_t> hot_v(static_cast<size_t>(cfg.resident_tokens()) * kv_stride);
    check_cuda(cudaMemcpy(hot_v.data(), pool.hot_v(0), hot_v.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost), "t5 hv");

    const float v_max_tol  = (hq_mode == BasinHostQuant::kWhtInt4) ? 0.55f : 0.03f;
    const float v_rmse_tol = (hq_mode == BasinHostQuant::kWhtInt4) ? 0.18f : 0.01f;
    for (int32_t h = 0; h < Hk; ++h) {
        const int32_t s8 = c2g[static_cast<size_t>(h) * cfg.max_blocks() + 8];
        const int32_t s9 = c2g[static_cast<size_t>(h) * cfg.max_blocks() + 9];
        expect_true(s8 >= cfg.sink_blocks && s8 < cfg.local_slot_start(), "cold needle block 8 gathered to GPU");
        expect_true(s9 >= cfg.sink_blocks && s9 < cfg.local_slot_start(), "needle successor block 9 co-fetched to GPU");
        if (s8 >= 0) {
            float max_v_err = 0.0f;
            double sq_err = 0.0, dot = 0.0, n_got = 0.0, n_ref = 0.0;
            const int64_t total_v = static_cast<int64_t>(cfg.block_size) * D;
            for (int32_t t = 0; t < cfg.block_size; ++t) {
                for (int32_t d = 0; d < D; ++d) {
                    const size_t off = (static_cast<size_t>(s8 * cfg.block_size + t) * Hk + h) * D + d;
                    float got = __half2float(*reinterpret_cast<const half*>(&hot_v[off]));
                    float ref = (d % 2 == 0) ? 1.25f : -0.75f;
                    float diff = got - ref;
                    max_v_err = std::max(max_v_err, std::fabs(diff));
                    sq_err += static_cast<double>(diff) * diff;
                    dot += static_cast<double>(got) * ref;
                    n_got += static_cast<double>(got) * got;
                    n_ref += static_cast<double>(ref) * ref;
                }
            }
            const float rmse = static_cast<float>(std::sqrt(sq_err / static_cast<double>(total_v)));
            const float cos_sim = static_cast<float>(dot / (std::sqrt(n_got) * std::sqrt(n_ref)));
            expect_true(max_v_err < v_max_tol && rmse < v_rmse_tol && cos_sim > 0.985f,
                        "gathered needle V matches original within quant tolerance");
        }
    }

    cudaFree(d_q);
    cudaFree(d_v);
    cudaFree(d_k);
}

// ---- Test 6: CUDA Graph Capture & Multi-Step Replay Across Linear->Sparse & Block Boundaries ----
void test_cuda_graph_replay() {
    std::printf("Test 6: CUDA Graph capture & replay across resident + block boundaries...\n");
    BasinKvConfig cfg;
    cfg.n_layers = 1;
    cfg.n_head_q = 16;
    cfg.n_head_kv = 2;
    cfg.head_dim = 256;
    cfg.rope_dim = 64;
    cfg.block_size = 16;
    cfg.sink_blocks = 2;
    cfg.sparse_blocks = 10;
    cfg.local_blocks = 4;    // W = 16 (256 hot tokens)
    cfg.max_seq_len = 1024;
    cfg.transfer_cap = 4;

    BasinKvPool eager_pool, graph_pool;
    eager_pool.init(cfg);
    graph_pool.init(cfg);
    if (!graph_pool.is_using_uva()) {
        std::printf("  (UVA unavailable on this device; skipping graph capture check)\n");
        return;
    }

    const int32_t Hq = cfg.n_head_q, Hk = cfg.n_head_kv, D = cfg.head_dim;
    const int32_t kv_stride = Hk * D;
    const int32_t prefill_n = 240;   // starts BEFORE resident=256!
    const int32_t steps = 64;        // runs pos=240..303: crosses 256 (linear->sparse!) + 272 + 288!

    std::mt19937 rng(202604);
    std::normal_distribution<float> nd(0.0f, 0.8f);
    std::vector<float> h_k(static_cast<size_t>(prefill_n + steps) * kv_stride);
    std::vector<float> h_v(static_cast<size_t>(prefill_n + steps) * kv_stride);
    std::vector<float> h_q(static_cast<size_t>(steps) * Hq * D);
    for (float& x : h_k) x = nd(rng);
    for (float& x : h_v) x = nd(rng);
    for (float& x : h_q) x = nd(rng);

    cudaStream_t st = nullptr;
    check_cuda(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking), "t6 stream");

    float *d_k = nullptr, *d_v = nullptr, *d_q = nullptr, *d_cur_k = nullptr, *d_cur_v = nullptr, *d_cur_q = nullptr;
    float *d_score = nullptr, *d_out_e = nullptr, *d_out_g = nullptr;
    long long* d_pos = nullptr;
    check_cuda(cudaMalloc(&d_k, h_k.size() * sizeof(float)), "t6 dk");
    check_cuda(cudaMalloc(&d_v, h_v.size() * sizeof(float)), "t6 dv");
    check_cuda(cudaMalloc(&d_q, h_q.size() * sizeof(float)), "t6 dq");
    check_cuda(cudaMalloc(&d_cur_k, kv_stride * sizeof(float)), "t6 dck");
    check_cuda(cudaMalloc(&d_cur_v, kv_stride * sizeof(float)), "t6 dcv");
    check_cuda(cudaMalloc(&d_cur_q, static_cast<size_t>(Hq) * D * sizeof(float)), "t6 dcq");
    check_cuda(cudaMalloc(&d_score, static_cast<size_t>(Hq) * cfg.max_seq_len * 4 * sizeof(float)), "t6 dscore");
    check_cuda(cudaMalloc(&d_out_e, static_cast<size_t>(Hq) * D * sizeof(float)), "t6 oe");
    check_cuda(cudaMalloc(&d_out_g, static_cast<size_t>(Hq) * D * sizeof(float)), "t6 og");
    check_cuda(cudaMalloc(&d_pos, sizeof(long long)), "t6 dpos");

    check_cuda(cudaMemcpy(d_k, h_k.data(), h_k.size() * sizeof(float), cudaMemcpyHostToDevice), "t6 h2d k");
    check_cuda(cudaMemcpy(d_v, h_v.data(), h_v.size() * sizeof(float), cudaMemcpyHostToDevice), "t6 h2d v");
    check_cuda(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice), "t6 h2d q");

    eager_pool.append_prefill_chunk_f32(0, d_k, d_v, 0, prefill_n, st);
    graph_pool.append_prefill_chunk_f32(0, d_k, d_v, 0, prefill_n, st);
    check_cuda(cudaStreamSynchronize(st), "t6 prefill sync");

    // Capture ONE fixed graph for single-token BasinKV decode + attend + lookahead!
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));
    graph_pool.join_all_pending(st);
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    check_cuda(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal), "t6 begin capture");
    graph_pool.append_decode_token_graph_f32(0, d_cur_k, d_cur_v, d_pos, st);
    attend(d_cur_q, graph_pool.hot_k(0), graph_pool.hot_v(0), 0, 1, d_score, 1, d_out_g, D, Hq, Hk, scale, st,
           0, 0, false, graph_pool.d_eff_pos(0), cfg.resident_tokens());
    graph_pool.submit_lookahead_graph_f32(0, d_cur_q, st);
    graph_pool.join_bg_in_capture(st);
    check_cuda(cudaStreamEndCapture(st, &graph), "t6 end capture");
    check_cuda(cudaGraphInstantiateWithFlags(&exec, graph, 0), "t6 instantiate");
    cudaGraphDestroy(graph);

    float max_diff = 0.0f;
    std::vector<float> oe(static_cast<size_t>(Hq) * D), og(static_cast<size_t>(Hq) * D);
    for (int32_t s = 0; s < steps; ++s) {
        const long long pos = prefill_n + s;
        const size_t kv_off = static_cast<size_t>(pos) * kv_stride;
        const size_t q_off = static_cast<size_t>(s) * Hq * D;

        // Eager step
        eager_pool.append_decode_token_f32(0, d_k + kv_off, d_v + kv_off, static_cast<int32_t>(pos), st);
        attend(d_q + q_off, eager_pool.hot_k(0), eager_pool.hot_v(0), eager_pool.effective_pos(pos), 1,
               d_score, 1, d_out_e, D, Hq, Hk, scale, st);
        eager_pool.submit_lookahead_f32(0, d_q + q_off, st);

        // Graph replay step (same graph across all 64 steps, zero re-recording!)
        check_cuda(cudaMemcpyAsync(d_pos, &pos, sizeof(long long), cudaMemcpyHostToDevice, st), "t6 pos");
        check_cuda(cudaMemcpyAsync(d_cur_k, d_k + kv_off, kv_stride * sizeof(float), cudaMemcpyDeviceToDevice, st), "t6 ck");
        check_cuda(cudaMemcpyAsync(d_cur_v, d_v + kv_off, kv_stride * sizeof(float), cudaMemcpyDeviceToDevice, st), "t6 cv");
        check_cuda(cudaMemcpyAsync(d_cur_q, d_q + q_off, static_cast<size_t>(Hq) * D * sizeof(float), cudaMemcpyDeviceToDevice, st), "t6 cq");
        graph_pool.mark_device_state_dirty();
        check_cuda(cudaGraphLaunch(exec, st), "t6 launch");

        check_cuda(cudaMemcpyAsync(oe.data(), d_out_e, oe.size() * sizeof(float), cudaMemcpyDeviceToHost, st), "t6 d2h oe");
        check_cuda(cudaMemcpyAsync(og.data(), d_out_g, og.size() * sizeof(float), cudaMemcpyDeviceToHost, st), "t6 d2h og");
        check_cuda(cudaStreamSynchronize(st), "t6 step sync");
        for (size_t i = 0; i < oe.size(); ++i) max_diff = std::max(max_diff, std::fabs(oe[i] - og[i]));
    }
    expect_true(max_diff < 1e-4f, "CUDA graph replay matches eager decode across linear->sparse & block boundaries");

    graph_pool.sync_host_state(st);
    expect_true(graph_pool.seq_len(0) == prefill_n + steps, "graph_pool seq_len synced accurately");
    verify_page_table_invariants(graph_pool, 0, "t6_graph_final");
    verify_page_table_invariants(eager_pool, 0, "t6_eager_final");

    std::vector<int32_t> eg2c, ec2g, gg2c, gc2g;
    eager_pool.read_page_tables(0, eg2c, ec2g, st);
    graph_pool.read_page_tables(0, gg2c, gc2g, st);
    expect_true(eg2c == gg2c && ec2g == gc2g, "graph replay page tables match eager page tables exactly");

    cudaGraphExecDestroy(exec);
    cudaStreamDestroy(st);
    cudaFree(d_pos);
    cudaFree(d_out_g);
    cudaFree(d_out_e);
    cudaFree(d_score);
    cudaFree(d_cur_q);
    cudaFree(d_cur_v);
    cudaFree(d_cur_k);
    cudaFree(d_q);
    cudaFree(d_v);
    cudaFree(d_k);
}

// ---- Test 7: Materialize, Truncate, Reset, and Export/Import FP16 rows ----
void test_truncate_materialize_export_import() {
    std::printf("Test 7: Materialize, truncate, reset, and export/import FP16 rows...\n");
    BasinKvConfig cfg;
    cfg.n_layers = 2;
    cfg.n_head_q = 8;
    cfg.n_head_kv = 2;
    cfg.head_dim = 128;
    cfg.block_size = 16;
    cfg.sink_blocks = 2;
    cfg.sparse_blocks = 10;
    cfg.local_blocks = 4;    // W = 16 (256 hot tokens)
    cfg.max_seq_len = 1024;

    BasinKvPool pool;
    pool.init(cfg);

    const int32_t Hk = cfg.n_head_kv, D = cfg.head_dim;
    const int32_t kv_stride = Hk * D;
    const int32_t total_n = 407;   // 25 full blocks + 7 open-tail rows

    std::mt19937 rng(55511);
    std::uniform_real_distribution<float> ud(-2.0f, 2.0f);
    std::vector<float> h_k(static_cast<size_t>(total_n) * kv_stride);
    std::vector<float> h_v(static_cast<size_t>(total_n) * kv_stride);
    for (size_t i = 0; i < h_k.size(); ++i) {
        h_k[i] = ud(rng);
        h_v[i] = ud(rng);
    }

    float *d_k = nullptr, *d_v = nullptr;
    uint16_t *d_mk = nullptr, *d_mv = nullptr;
    check_cuda(cudaMalloc(&d_k, h_k.size() * sizeof(float)), "t7 dk");
    check_cuda(cudaMalloc(&d_v, h_v.size() * sizeof(float)), "t7 dv");
    check_cuda(cudaMalloc(&d_mk, h_k.size() * sizeof(uint16_t)), "t7 dmk");
    check_cuda(cudaMalloc(&d_mv, h_v.size() * sizeof(uint16_t)), "t7 dmv");
    check_cuda(cudaMemcpy(d_k, h_k.data(), h_k.size() * sizeof(float), cudaMemcpyHostToDevice), "t7 h2d k");
    check_cuda(cudaMemcpy(d_v, h_v.data(), h_v.size() * sizeof(float), cudaMemcpyHostToDevice), "t7 h2d v");

    for (int32_t l = 0; l < cfg.n_layers; ++l) pool.append_prefill_chunk_f32(l, d_k, d_v, 0, total_n);
    pool.materialize_range_f16(0, 0, total_n, d_mk, d_mv);
    check_cuda(cudaDeviceSynchronize(), "t7 mat sync");

    std::vector<uint16_t> mk(h_k.size()), mv(h_v.size());
    check_cuda(cudaMemcpy(mk.data(), d_mk, mk.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost), "t7 d2h mk");
    check_cuda(cudaMemcpy(mv.data(), d_mv, mv.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost), "t7 d2h mv");
    float max_err = 0.0f;
    for (size_t i = 0; i < h_k.size(); ++i) {
        max_err = std::max(max_err, std::fabs(__half2float(*reinterpret_cast<const half*>(&mk[i])) - h_k[i]));
        max_err = std::max(max_err, std::fabs(__half2float(*reinterpret_cast<const half*>(&mv[i])) - h_v[i]));
    }
    expect_true(max_err < 0.03f, "materialize_range_f16 reconstructs flushed + open-tail rows accurately");

    // Truncate back across multiple flushed blocks to 305 (19 full + 1 open), then decode 25 more tokens
    pool.truncate_all(305);
    expect_true(pool.seq_len(0) == 305 && pool.seq_len(1) == 305, "truncate_all sets seq_len=305");
    verify_page_table_invariants(pool, 0, "t7_after_truncate");
    for (int32_t t = 305; t < 330; ++t) {
        for (int32_t l = 0; l < cfg.n_layers; ++l)
            pool.append_decode_token_f32(l, d_k + static_cast<size_t>(t) * kv_stride,
                                         d_v + static_cast<size_t>(t) * kv_stride, t);
    }
    verify_page_table_invariants(pool, 0, "t7_after_reappend");

    // Export 330 rows -> reset -> import 330 rows -> verify materialized parity!
    std::vector<uint16_t> exp_k(static_cast<size_t>(330) * kv_stride);
    std::vector<uint16_t> exp_v(static_cast<size_t>(330) * kv_stride);
    pool.export_rows_f16(0, 0, 330, exp_k.data(), exp_v.data());
    pool.reset_all();
    expect_true(pool.seq_len(0) == 0, "reset_all clears seq_len");
    pool.import_rows_f16(0, exp_k.data(), exp_v.data(), 0, 330);
    expect_true(pool.seq_len(0) == 330, "import_rows_f16 restores seq_len");
    verify_page_table_invariants(pool, 0, "t7_after_import");

    pool.materialize_range_f16(0, 0, 330, d_mk, d_mv);
    check_cuda(cudaDeviceSynchronize(), "t7 mat2 sync");
    check_cuda(cudaMemcpy(mk.data(), d_mk, static_cast<size_t>(330) * kv_stride * sizeof(uint16_t), cudaMemcpyDeviceToHost), "t7 d2h mk2");
    float imp_err = 0.0f;
    for (size_t i = 0; i < static_cast<size_t>(330) * kv_stride; ++i) {
        imp_err = std::max(imp_err, std::fabs(__half2float(*reinterpret_cast<const half*>(&mk[i])) - h_k[i]));
    }
    expect_true(imp_err < 0.05f, "export -> reset -> import preserves K values accurately");

    cudaFree(d_mv);
    cudaFree(d_mk);
    cudaFree(d_v);
    cudaFree(d_k);
}

// ---- Test 8: Regression test for #444 (cap_override = 64 > cfg.transfer_cap = 8) ----
// Qwen4 / Qwen3.5 prime sparse blocks after long-context prefill chunks via submit_lookahead_f32(..., 64)
// while BasinKvConfig::transfer_cap defaults to 8. Verify zero OOB writes, valid page tables, and exact gather
// for BOTH UVA and non-UVA paths.
void test_cap_override_exceeds_transfer_cap() {
    std::printf("Test 8: Regression #444 cap_override=64 with transfer_cap=8 (UVA & non-UVA)...\n");
    for (bool disable_uva : {false, true}) {
        BasinKvConfig cfg;
        cfg.n_layers = 2;
        cfg.n_head_q = 16;
        cfg.n_head_kv = 2;
        cfg.head_dim = 256;
        cfg.rope_dim = 64;
        cfg.block_size = 16;
        cfg.sink_blocks = 4;
        cfg.sparse_blocks = 112;
        cfg.local_blocks = 12;   // W = 128 (2048 hot tokens, exact Qwen4 defaults)
        cfg.max_seq_len = 8192;  // 512 blocks
        cfg.transfer_cap = 8;    // default cap, strictly smaller than cap_override = 64
        cfg.successor_cofetch = false;
        cfg.index_mode = BasinIndexMode::kQuestInt8;
        cfg.host_quant = BasinHostQuant::kInt8;
        cfg.disable_uva = disable_uva;

        BasinKvPool pool;
        pool.init(cfg);

        const int32_t Hk = cfg.n_head_kv, Hq = cfg.n_head_q, D = cfg.head_dim;
        const int32_t kv_stride = Hk * D;
        const int32_t seq_len = 4096;   // 256 blocks > 128 resident blocks -> > 120 eligible misses!

        std::mt19937 rng(44400 + (disable_uva ? 1 : 0));
        std::normal_distribution<float> nd(0.0f, 0.5f);
        std::vector<float> h_k(static_cast<size_t>(seq_len) * kv_stride);
        std::vector<float> h_v(static_cast<size_t>(seq_len) * kv_stride);
        std::vector<float> h_q(static_cast<size_t>(Hq) * D, 0.0f);
        for (size_t i = 0; i < h_k.size(); ++i) {
            h_k[i] = nd(rng);
            h_v[i] = nd(rng);
        }
        // Plant strong positive signal in 64 cold blocks [10..73] (all evicted after linear backfill)
        // so topk_evict_rebind_kernel admits a full 64 misses per KV head!
        for (int32_t h = 0; h < Hq; ++h) h_q[static_cast<size_t>(h) * D + 0] = 8.0f;
        for (int32_t b = 10; b < 74; ++b) {
            for (int32_t t = 0; t < cfg.block_size; ++t) {
                for (int32_t h = 0; h < Hk; ++h) {
                    const size_t idx = (static_cast<size_t>(b * cfg.block_size + t) * Hk + h) * D;
                    h_k[idx + 0] = 6.0f + 0.01f * static_cast<float>(b);
                    h_v[idx + 0] = static_cast<float>(b);
                }
            }
        }

        float *d_k = nullptr, *d_v = nullptr, *d_q = nullptr, *d_scores = nullptr;
        check_cuda(cudaMalloc(&d_k, h_k.size() * sizeof(float)), "t8 dk");
        check_cuda(cudaMalloc(&d_v, h_v.size() * sizeof(float)), "t8 dv");
        check_cuda(cudaMalloc(&d_q, h_q.size() * sizeof(float)), "t8 dq");
        check_cuda(cudaMalloc(&d_scores, static_cast<size_t>(Hk) * cfg.max_blocks() * sizeof(float)), "t8 ds");
        check_cuda(cudaMemcpy(d_k, h_k.data(), h_k.size() * sizeof(float), cudaMemcpyHostToDevice), "t8 h2d k");
        check_cuda(cudaMemcpy(d_v, h_v.data(), h_v.size() * sizeof(float), cudaMemcpyHostToDevice), "t8 h2d v");
        check_cuda(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice), "t8 h2d q");

        for (int32_t l = 0; l < cfg.n_layers; ++l) {
            pool.append_prefill_chunk_f32(l, d_k, d_v, 0, seq_len);
            pool.submit_lookahead_f32(l, d_q, nullptr, 64);
            pool.wait_layer_ready(l, nullptr);
        }
        check_cuda(cudaDeviceSynchronize(), "t8 lookahead sync");

        for (int32_t l = 0; l < cfg.n_layers; ++l) {
            verify_page_table_invariants(pool, l, disable_uva ? "t8_non_uva_prime64" : "t8_uva_prime64");
            const uint64_t admitted = pool.read_admitted_count(l);
            expect_true(admitted == static_cast<uint64_t>(Hk * 64),
                        "cap_override=64 admits full 64 blocks per KV head without corruption");

            // Verify gathered V values in hot slab match planted block IDs!
            std::vector<int32_t> g2c, c2g;
            pool.read_page_tables(l, g2c, c2g);
            const size_t hot_elems = static_cast<size_t>(cfg.resident_tokens()) * kv_stride;
            std::vector<uint16_t> h_hot_v(hot_elems);
            check_cuda(cudaMemcpy(h_hot_v.data(), pool.hot_v(l), hot_elems * sizeof(uint16_t), cudaMemcpyDeviceToHost),
                       "t8 d2h hot_v");
            int bad_vals = 0;
            for (int32_t h = 0; h < Hk; ++h) {
                for (int32_t b = 10; b < 74; ++b) {
                    const int32_t slot = c2g[static_cast<size_t>(h) * cfg.max_blocks() + b];
                    if (slot < cfg.sink_blocks || slot >= cfg.local_slot_start()) {
                        ++bad_vals;
                        continue;
                    }
                    const size_t hot_idx = (static_cast<size_t>(slot * cfg.block_size) * Hk + h) * D;
                    const float got = __half2float(*reinterpret_cast<const half*>(&h_hot_v[hot_idx]));
                    if (std::fabs(got - static_cast<float>(b)) > 1.0f) ++bad_vals;
                }
            }
            expect_true(bad_vals == 0, "all 64 primed cold blocks gathered exact V data into hot slab");
        }

        // Also exercise run_select_from_scores(..., cap_override = 64) directly
        pool.score_layer_f32(0, d_q, d_scores);
        pool.run_select_from_scores(0, d_scores, cfg.sink_blocks, seq_len / cfg.block_size - cfg.local_blocks, 99, 64);
        check_cuda(cudaDeviceSynchronize(), "t8 select sync");
        verify_page_table_invariants(pool, 0, disable_uva ? "t8_non_uva_select64" : "t8_uva_select64");

        cudaFree(d_scores);
        cudaFree(d_q);
        cudaFree(d_v);
        cudaFree(d_k);
    }
}

// ---- Test 9: PR #557 QSA block reduction & multi-layer async submit_select_from_scores ----
// Verifies:
//   (a) basinkv_qsa_reduce_blocks exact max-reduce over `ratio` QSA blocks per Basin block
//       (ratio=4 for Qwen4's 16/4 and ratio=1), unaligned tail -> -inf, broadcast across Hk,
//       and NaN safety (NaN never poisons finite max; all-NaN -> -inf).
//   (b) Multi-layer async submit_select_from_scores with per-layer external_scores_buffer(l)
//       AND with a single caller-shared scratch buffer across layers (both UVA and non-UVA)
//       has zero cross-stream/cross-layer race and gathers each layer's own planted blocks.
void test_qsa_external_scores_async_multilayer() {
    std::printf("Test 9: QSA block reduction & multi-layer async submit_select_from_scores...\n");
    cudaStream_t st = nullptr;
    check_cuda(cudaStreamCreate(&st), "t9 stream");

    // (a1) Qwen4 ratio=4 (4 QSA 4-token blocks per 16-token Basin block), NaN-safe max + partial/empty tails.
    {
        const int32_t n_qsa = 10;   // covers Basin b=0 (0..3), b=1 (4..7), partial b=2 (8..9), empty b=3,4
        const int32_t n_out = 5;
        const int32_t out_stride = 8;
        const int32_t Hk = 2;
        const float qnan = std::numeric_limits<float>::quiet_NaN();
        std::vector<float> h_qsa = {
            -3.0f, qnan, 2.5f, 1.0f,         // b=0 -> 2.5
            qnan, qnan, qnan, qnan,           // b=1 -> -inf
            -5.0f, -1.25f                     // b=2 (partial tail) -> -1.25; b=3,4 -> -inf
        };
        float *d_qsa = nullptr, *d_out = nullptr;
        check_cuda(cudaMalloc(&d_qsa, h_qsa.size() * sizeof(float)), "t9a1 dqsa");
        check_cuda(cudaMalloc(&d_out, static_cast<size_t>(Hk) * out_stride * sizeof(float)), "t9a1 dout");
        check_cuda(cudaMemcpy(d_qsa, h_qsa.data(), h_qsa.size() * sizeof(float), cudaMemcpyHostToDevice), "t9a1 h2d");
        basinkv_qsa_reduce_blocks(d_qsa, n_qsa, d_out, n_out, out_stride, 4, Hk, st);
        check_cuda(cudaStreamSynchronize(st), "t9a1 sync");
        std::vector<float> h_out(static_cast<size_t>(Hk) * out_stride, 0.0f);
        check_cuda(cudaMemcpy(h_out.data(), d_out, h_out.size() * sizeof(float), cudaMemcpyDeviceToHost), "t9a1 d2h");
        int bad = 0;
        for (int32_t h = 0; h < Hk; ++h) {
            const float* row = h_out.data() + static_cast<size_t>(h) * out_stride;
            if (std::fabs(row[0] - 2.5f) > 1e-6f) ++bad;
            if (!(std::isinf(row[1]) && row[1] < 0.0f)) ++bad;
            if (std::fabs(row[2] - (-1.25f)) > 1e-6f) ++bad;
            if (!(std::isinf(row[3]) && row[3] < 0.0f)) ++bad;
            if (!(std::isinf(row[4]) && row[4] < 0.0f)) ++bad;
        }
        expect_true(bad == 0, "qsa_reduce_blocks ratio=4 computes NaN-safe max, broadcasts to Hk, and pads tail -inf");
        cudaFree(d_out);
        cudaFree(d_qsa);
    }

    // (a2) Ratio=1 (1:1 pass-through + NaN masking + tail -inf).
    {
        const int32_t n_qsa = 4;
        const int32_t n_out = 6;
        const int32_t out_stride = 8;
        const int32_t Hk = 2;
        const float qnan = std::numeric_limits<float>::quiet_NaN();
        std::vector<float> h_qsa = {1.5f, -2.0f, qnan, 4.0f};
        float *d_qsa = nullptr, *d_out = nullptr;
        check_cuda(cudaMalloc(&d_qsa, h_qsa.size() * sizeof(float)), "t9a2 dqsa");
        check_cuda(cudaMalloc(&d_out, static_cast<size_t>(Hk) * out_stride * sizeof(float)), "t9a2 dout");
        check_cuda(cudaMemcpy(d_qsa, h_qsa.data(), h_qsa.size() * sizeof(float), cudaMemcpyHostToDevice), "t9a2 h2d");
        basinkv_qsa_reduce_blocks(d_qsa, n_qsa, d_out, n_out, out_stride, 1, Hk, st);
        check_cuda(cudaStreamSynchronize(st), "t9a2 sync");
        std::vector<float> h_out(static_cast<size_t>(Hk) * out_stride, 0.0f);
        check_cuda(cudaMemcpy(h_out.data(), d_out, h_out.size() * sizeof(float), cudaMemcpyDeviceToHost), "t9a2 d2h");
        int bad = 0;
        for (int32_t h = 0; h < Hk; ++h) {
            const float* row = h_out.data() + static_cast<size_t>(h) * out_stride;
            if (std::fabs(row[0] - 1.5f) > 1e-6f) ++bad;
            if (std::fabs(row[1] - (-2.0f)) > 1e-6f) ++bad;
            if (!(std::isinf(row[2]) && row[2] < 0.0f)) ++bad;
            if (std::fabs(row[3] - 4.0f) > 1e-6f) ++bad;
            if (!(std::isinf(row[4]) && row[4] < 0.0f)) ++bad;
            if (!(std::isinf(row[5]) && row[5] < 0.0f)) ++bad;
        }
        expect_true(bad == 0, "qsa_reduce_blocks ratio=1 copies values, masks NaN, and pads tail -inf");
        cudaFree(d_out);
        cudaFree(d_qsa);
    }

    // (b) Multi-layer async submit_select_from_scores: per-layer external_scores_buffer vs shared caller buffer.
    for (bool disable_uva : {false, true}) {
        for (bool use_shared_caller_buf : {false, true}) {
            BasinKvConfig cfg;
            cfg.n_layers = 4;
            cfg.n_head_q = 8;
            cfg.n_head_kv = 2;
            cfg.head_dim = 128;
            cfg.block_size = 16;
            cfg.sink_blocks = 2;
            cfg.sparse_blocks = 8;
            cfg.local_blocks = 4;    // W = 14 (224 hot tokens)
            cfg.max_seq_len = 1024;  // 64 blocks
            cfg.transfer_cap = 4;
            cfg.successor_cofetch = false;
            cfg.disable_uva = disable_uva;
            cfg.external_scores = !use_shared_caller_buf;  // also tests lazy ext_scores alloc when false

            BasinKvPool pool;
            pool.init(cfg);

            const int32_t L = cfg.n_layers;
            const int32_t Hk = cfg.n_head_kv, D = cfg.head_dim;
            const int32_t kv_stride = Hk * D;
            const int32_t seq_len = 640;   // 40 blocks > 14 resident -> cold eligible [2..35]
            const int32_t n_blocks = seq_len / cfg.block_size;
            const int32_t M = cfg.max_blocks();
            const int32_t ratio = 4;       // 4 QSA 4-token blocks per 16-token Basin block
            const int32_t n_qsa = n_blocks * ratio;  // 160 QSA blocks

            // Each layer l has distinct V values: V[b, h] = 100*l + b.
            std::vector<float> h_k(static_cast<size_t>(seq_len) * kv_stride, 0.25f);
            std::vector<float> h_v(static_cast<size_t>(seq_len) * kv_stride, 0.0f);
            float *d_k = nullptr, *d_v = nullptr;
            check_cuda(cudaMalloc(&d_k, h_k.size() * sizeof(float)), "t9b dk");
            check_cuda(cudaMalloc(&d_v, h_v.size() * sizeof(float)), "t9b dv");
            check_cuda(cudaMemcpy(d_k, h_k.data(), h_k.size() * sizeof(float), cudaMemcpyHostToDevice), "t9b h2d k");

            for (int32_t l = 0; l < L; ++l) {
                for (int32_t b = 0; b < n_blocks; ++b) {
                    const float val = static_cast<float>(100 * l + b);
                    for (int32_t t = 0; t < cfg.block_size; ++t) {
                        for (int32_t h = 0; h < Hk; ++h) {
                            h_v[(static_cast<size_t>(b * cfg.block_size + t) * Hk + h) * D] = val;
                        }
                    }
                }
                check_cuda(cudaMemcpy(d_v, h_v.data(), h_v.size() * sizeof(float), cudaMemcpyHostToDevice), "t9b h2d v");
                pool.append_prefill_chunk_f32(l, d_k, d_v, 0, seq_len, st);
            }
            check_cuda(cudaStreamSynchronize(st), "t9b prefill sync");

            // Pre-upload all 3 rounds x L layers of QSA scores to device so the async loop launches
            // zero host-sync operations and hammers main_stream vs bg_stream back-to-back!
            // Distinct target Basin blocks per layer in rounds 0 & 2: layer l targets [4*(1+l) .. 4*(1+l)+3]
            // ([4..7], [8..11], [12..15], [16..19]), shifted by +16 in round 1 ([20..35] — all cold eligible!).
            constexpr int kRounds = 3;
            std::vector<float> h_qsa_all(static_cast<size_t>(kRounds * L) * n_qsa, -10.0f);
            for (int round = 0; round < kRounds; ++round) {
                for (int32_t l = 0; l < L; ++l) {
                    float* row = h_qsa_all.data() + static_cast<size_t>(round * L + l) * n_qsa;
                    const int32_t base_b = 4 * (1 + l) + (round == 1 ? 16 : 0);
                    for (int32_t k = 0; k < 4; ++k) {
                        // Plant peak in one sub-block inside each target Basin block (varies k%4 to test max-reduce).
                        row[(base_b + k) * ratio + (k % ratio)] = 50.0f + static_cast<float>(k);
                    }
                }
            }
            float* d_qsa_all = nullptr;
            float* d_shared_scores = nullptr;
            check_cuda(cudaMalloc(&d_qsa_all, h_qsa_all.size() * sizeof(float)), "t9b dqsa_all");
            check_cuda(cudaMalloc(&d_shared_scores, static_cast<size_t>(Hk) * M * sizeof(float)), "t9b dshared");
            check_cuda(cudaMemcpy(d_qsa_all, h_qsa_all.data(), h_qsa_all.size() * sizeof(float),
                                  cudaMemcpyHostToDevice), "t9b qsa h2d");

            // Launch 3 back-to-back async rounds across all 4 layers with NO host sync between layers.
            for (int round = 0; round < kRounds; ++round) {
                for (int32_t l = 0; l < L; ++l) {
                    const float* d_qsa = d_qsa_all + static_cast<size_t>(round * L + l) * n_qsa;
                    float* scores_dst = use_shared_caller_buf ? d_shared_scores : pool.external_scores_buffer(l);
                    expect_true(scores_dst != nullptr, "scores buffer is non-null");
                    if (!use_shared_caller_buf) pool.wait_layer_ready(l, st);
                    basinkv_qsa_reduce_blocks(d_qsa, n_qsa, scores_dst, n_blocks, M, ratio, Hk, st);
                    pool.submit_select_from_scores(l, scores_dst, st, 4);
                }
            }
            for (int32_t l = 0; l < L; ++l) pool.wait_layer_ready(l, st);
            check_cuda(cudaStreamSynchronize(st), "t9b final sync");

            // After round 2, every layer l must have its exact 4 disjoint target blocks [4*(1+l)..4*(1+l)+3]
            // resident in hot sparse slots with exact V values = 100*l + b.
            int bad_slots = 0;
            int bad_vals = 0;
            const size_t hot_elems = static_cast<size_t>(cfg.resident_tokens()) * kv_stride;
            std::vector<uint16_t> h_hot_v(hot_elems);
            for (int32_t l = 0; l < L; ++l) {
                verify_page_table_invariants(pool, l, use_shared_caller_buf ? "t9b_shared" : "t9b_per_layer");
                std::vector<int32_t> g2c, c2g;
                pool.read_page_tables(l, g2c, c2g, st);
                check_cuda(cudaMemcpy(h_hot_v.data(), pool.hot_v(l), hot_elems * sizeof(uint16_t),
                                      cudaMemcpyDeviceToHost), "t9b d2h hot_v");
                const int32_t base_b = 4 * (1 + l);
                for (int32_t h = 0; h < Hk; ++h) {
                    for (int32_t b = base_b; b < base_b + 4; ++b) {
                        const int32_t slot = c2g[static_cast<size_t>(h) * M + b];
                        if (slot < cfg.sink_blocks || slot >= cfg.local_slot_start()) {
                            ++bad_slots;
                            continue;
                        }
                        const size_t hot_idx = (static_cast<size_t>(slot * cfg.block_size) * Hk + h) * D;
                        const float got = __half2float(*reinterpret_cast<const half*>(&h_hot_v[hot_idx]));
                        const float want = static_cast<float>(100 * l + b);
                        if (std::fabs(got - want) > 1.0f) ++bad_vals;
                    }
                }
            }
            expect_true(bad_slots == 0 && bad_vals == 0,
                        "all 4 layers asynchronously gathered their own disjoint QSA target blocks without race");

            cudaFree(d_shared_scores);
            cudaFree(d_qsa_all);
            cudaFree(d_v);
            cudaFree(d_k);
        }
    }

    cudaStreamDestroy(st);
}

    // ---- Test 10: externally scored layers keep no block summary index ----
// Verifies:
//   (a) the footprint charges a summary only to layers >= summary_first_layer, and nothing else moves
//   (b) a summary-less layer still seals KV on append (the seal kernels see a null summary and skip
//       the write), so block contents stay correct
//   (c) its Quest lookahead degrades to a no-op instead of scoring a null index
//   (d) score_layer_f32 / read_quest_index refuse such a layer instead of dereferencing null
//   (e) a summary-owning layer above the boundary keeps a readable, populated index
void test_summary_index_skip() {
    std::printf("Test 10: externally scored layers skip the block summary index...\n");
    cudaStream_t st = nullptr;
    check_cuda(cudaStreamCreate(&st), "t10 stream");

    BasinKvConfig cfg;
    cfg.n_layers = 4;
    cfg.n_head_q = 8;
    cfg.n_head_kv = 2;
    cfg.head_dim = 128;
    cfg.block_size = 16;
    cfg.sink_blocks = 2;
    cfg.sparse_blocks = 8;
    cfg.local_blocks = 4;    // W = 14
    cfg.max_seq_len = 1024;  // 64 blocks
    cfg.transfer_cap = 4;
    cfg.successor_cofetch = false;
    cfg.index_mode = BasinIndexMode::kQuestInt8;
    cfg.external_scores = true;  // as under --basinkv-qsa

    const int32_t Hk = cfg.n_head_kv, D = cfg.head_dim;
    const size_t M = static_cast<size_t>(cfg.max_blocks());
    // One layer's Quest summary: idx_k_min + idx_k_max ([Hk, M, D] int8 each) + smin/smax + tail extrema.
    const size_t per_layer_summary =
        static_cast<size_t>(Hk) * M * (2u * static_cast<size_t>(D) + 2u * sizeof(float)) +
        static_cast<size_t>(2) * static_cast<size_t>(Hk) * static_cast<size_t>(D) * sizeof(float);

    // (a) skipping layers 0..1 removes exactly two layers' worth of summary bytes.
    cfg.summary_first_layer = 0;
    const BasinKvFootprint fp_all = basinkv_estimate_footprint(cfg);
    cfg.summary_first_layer = 2;
    const BasinKvFootprint fp_skip = basinkv_estimate_footprint(cfg);
    expect_true(fp_all.gpu_index_bytes == 4u * per_layer_summary,
                "default pool charges one summary per layer");
    expect_true(fp_skip.gpu_index_bytes == 2u * per_layer_summary,
                "summary_first_layer=2 charges only the two summary-owning layers");
    expect_true(fp_all.gpu_hot_kv_bytes == fp_skip.gpu_hot_kv_bytes,
                "skipping the summary leaves the hot KV slab unchanged");
    expect_true(fp_all.gpu_meta_bytes == fp_skip.gpu_meta_bytes,
                "skipping the summary leaves the metadata unchanged");
    expect_true(fp_all.gpu_total_bytes - fp_skip.gpu_total_bytes == 2u * per_layer_summary,
                "the entire saving is the summary index of the skipped layers");

    BasinKvPool pool;
    pool.init(cfg);

    const int32_t L = cfg.n_layers;
    const int32_t kv_stride = Hk * D;
    const int32_t seq_len = 640;   // 40 blocks > 14 resident -> cold blocks exist
    const int32_t n_blocks = seq_len / cfg.block_size;
    // Distinct V per layer and block: V[0] of block b on layer l = 100*l + b.
    std::vector<float> h_k(static_cast<size_t>(seq_len) * kv_stride, 0.25f);
    std::vector<float> h_v(static_cast<size_t>(seq_len) * kv_stride, 0.0f);
    float *d_k = nullptr, *d_v = nullptr;
    check_cuda(cudaMalloc(&d_k, h_k.size() * sizeof(float)), "t10 dk");
    check_cuda(cudaMalloc(&d_v, h_v.size() * sizeof(float)), "t10 dv");
    check_cuda(cudaMemcpy(d_k, h_k.data(), h_k.size() * sizeof(float), cudaMemcpyHostToDevice), "t10 h2d k");
    for (int32_t l = 0; l < L; ++l) {
        for (int32_t b = 0; b < n_blocks; ++b) {
            const float val = static_cast<float>(100 * l + b);
            for (int32_t t = 0; t < cfg.block_size; ++t)
                for (int32_t h = 0; h < Hk; ++h)
                    h_v[(static_cast<size_t>(b * cfg.block_size + t) * Hk + h) * D] = val;
        }
        check_cuda(cudaMemcpy(d_v, h_v.data(), h_v.size() * sizeof(float), cudaMemcpyHostToDevice), "t10 h2d v");
        pool.append_prefill_chunk_f32(l, d_k, d_v, 0, seq_len, st);
    }
    check_cuda(cudaStreamSynchronize(st), "t10 prefill sync");

    // (b) Layer 0 has no summary: its seal kernels must have skipped the summary write and still sealed KV.
    const size_t hot_elems = static_cast<size_t>(cfg.resident_tokens()) * kv_stride;
    std::vector<uint16_t> h_hot(hot_elems, 0);
    check_cuda(cudaMemcpy(h_hot.data(), pool.hot_v(0), hot_elems * sizeof(uint16_t),
                          cudaMemcpyDeviceToHost), "t10 d2h hot_v");
    std::vector<int32_t> g2c0, c2g0;
    pool.read_page_tables(0, g2c0, c2g0, st);
    int bad_vals = 0, checked = 0;
    for (int32_t b = 0; b < n_blocks; ++b) {
        const int32_t slot = c2g0[static_cast<size_t>(b)];
        if (slot < 0 || slot >= cfg.resident_blocks()) continue;
        const size_t hot_idx = (static_cast<size_t>(slot * cfg.block_size) * Hk + 0) * D;
        const float got = __half2float(*reinterpret_cast<const half*>(&h_hot[hot_idx]));
        if (std::fabs(got - static_cast<float>(b)) > 1.0f) ++bad_vals;
        ++checked;
    }
    expect_true(checked > 0, "layer 0 has resident blocks to check after prefill");
    expect_true(bad_vals == 0, "a layer without a summary index still seals KV into the hot slab");

    // (c) Quest lookahead on a summary-less layer must be a no-op, not a null score.
    std::vector<float> h_q(static_cast<size_t>(cfg.n_head_q) * D, 0.05f);
    float *d_q = nullptr, *d_scores = nullptr;
    check_cuda(cudaMalloc(&d_q, h_q.size() * sizeof(float)), "t10 dq");
    check_cuda(cudaMalloc(&d_scores, static_cast<size_t>(Hk) * M * sizeof(float)), "t10 dscores");
    check_cuda(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice), "t10 h2d q");
    {
        std::vector<int32_t> g2c_before, c2g_before;
        pool.read_page_tables(0, g2c_before, c2g_before, st);
        pool.submit_lookahead_f32(0, d_q, st);
        check_cuda(cudaStreamSynchronize(st), "t10 lookahead sync");
        std::vector<int32_t> g2c_after, c2g_after;
        pool.read_page_tables(0, g2c_after, c2g_after, st);
        expect_true(g2c_before == g2c_after && c2g_before == c2g_after,
                    "lookahead on a summary-less layer runs no selection (page tables untouched)");
    }

    // (d) Both summary readers must refuse instead of dereferencing null.
    bool score_threw = false;
    try {
        pool.score_layer_f32(0, d_q, d_scores, st);
    } catch (const std::logic_error&) {
        score_threw = true;
    }
    expect_true(score_threw, "score_layer_f32 refuses a layer without a summary index");

    bool read_threw = false;
    {
        std::vector<int8_t> kmin, kmax;
        std::vector<float> smin, smax;
        try {
            pool.read_quest_index(0, kmin, kmax, smin, smax, st);
        } catch (const std::logic_error&) {
            read_threw = true;
        }
    }
    expect_true(read_threw, "read_quest_index refuses a layer without a summary index");

    // (e) Layer 2 owns a summary (2 >= summary_first_layer) and must still seal and expose it.
    {
        std::vector<int8_t> kmin, kmax;
        std::vector<float> smin, smax;
        bool ok = true;
        try {
            pool.read_quest_index(2, kmin, kmax, smin, smax, st);
        } catch (const std::exception&) {
            ok = false;
        }
        expect_true(ok && !kmin.empty() && kmin.size() == kmax.size() && !smin.empty(),
                    "a summary-owning layer keeps a readable, populated summary index");
        bool finite = true;
        for (float v : smin)
            if (!std::isfinite(v)) finite = false;
        expect_true(finite, "the summary-owning layer's scales seal to finite values");
    }

    cudaFree(d_scores);
    cudaFree(d_q);
    cudaFree(d_v);
    cudaFree(d_k);
    cudaStreamDestroy(st);
}

// SphereIndex (`--basinkv-index sphere`) allocates three per-layer buffers (packed WHT-INT4 key,
// per-block scale, per-block radii). Under --basinkv-qsa those layers are scored externally and never
// read them, so the same summary gate skips the allocation. This test pins the consequence that
// matters: the seal kernels and read_sphere_index must cope with the null plane instead of
// dereferencing it (the quest variant of them is covered by Test 10).
void test_summary_index_skip_sphere() {
    std::printf("Test 11: SphereIndex + external scores skip the block summary index...\n");
    cudaStream_t st = nullptr;
    check_cuda(cudaStreamCreate(&st), "t11 stream");

    BasinKvConfig cfg;
    cfg.n_layers = 4;
    cfg.n_head_q = 8;
    cfg.n_head_kv = 2;
    cfg.head_dim = 128;
    cfg.rope_dim = 64;
    cfg.block_size = 16;
    cfg.sink_blocks = 2;
    cfg.sparse_blocks = 8;
    cfg.local_blocks = 4;    // W = 14
    cfg.max_seq_len = 1024;  // 64 blocks
    cfg.transfer_cap = 4;
    cfg.successor_cofetch = false;
    cfg.sphere_beta = 0.10f;
    cfg.index_mode = BasinIndexMode::kSphereInt4;
    cfg.host_quant = BasinHostQuant::kWhtInt4;
    cfg.external_scores = true;  // as under --basinkv-qsa

    const int32_t Hk = cfg.n_head_kv, D = cfg.head_dim;
    const size_t M = static_cast<size_t>(cfg.max_blocks());
    const size_t per_layer_sphere =
        static_cast<size_t>(Hk) * M * (static_cast<size_t>(D) / 2u + sizeof(float) + 2u * sizeof(uint16_t));
    const size_t tail_extrema = static_cast<size_t>(D) * sizeof(float);

    // (a) footprint charges only the sphere-owning layers.
    cfg.summary_first_layer = 0;
    const BasinKvFootprint fp_all = basinkv_estimate_footprint(cfg);
    cfg.summary_first_layer = 2;
    const BasinKvFootprint fp_skip = basinkv_estimate_footprint(cfg);
    expect_true(fp_all.gpu_index_bytes == 4u * per_layer_sphere + tail_extrema,
                "default sphere pool charges one summary per layer");
    expect_true(fp_skip.gpu_index_bytes == 2u * per_layer_sphere + tail_extrema,
                "summary_first_layer=2 charges only the two sphere-owning layers");
    expect_true(fp_all.gpu_total_bytes - fp_skip.gpu_total_bytes == 2u * per_layer_sphere,
                "the entire sphere-mode saving is the skipped layers' index");

    BasinKvPool pool;
    pool.init(cfg);

    const int32_t L = cfg.n_layers;
    const int32_t kv_stride = Hk * D;
    const int32_t seq_len = 640;   // 40 blocks > 14 resident -> cold blocks and seals
    const int32_t n_blocks = seq_len / cfg.block_size;
    std::vector<float> h_k(static_cast<size_t>(seq_len) * kv_stride, 0.25f);
    std::vector<float> h_v(static_cast<size_t>(seq_len) * kv_stride, 0.0f);
    float *d_k = nullptr, *d_v = nullptr;
    check_cuda(cudaMalloc(&d_k, h_k.size() * sizeof(float)), "t11 dk");
    check_cuda(cudaMalloc(&d_v, h_v.size() * sizeof(float)), "t11 dv");
    check_cuda(cudaMemcpy(d_k, h_k.data(), h_k.size() * sizeof(float), cudaMemcpyHostToDevice), "t11 h2d k");
    for (int32_t l = 0; l < L; ++l) {
        for (int32_t b = 0; b < n_blocks; ++b) {
            const float val = static_cast<float>(100 * l + b);
            for (int32_t t = 0; t < cfg.block_size; ++t)
                for (int32_t h = 0; h < Hk; ++h)
                    h_v[(static_cast<size_t>(b * cfg.block_size + t) * Hk + h) * D] = val;
        }
        check_cuda(cudaMemcpy(d_v, h_v.data(), h_v.size() * sizeof(float), cudaMemcpyHostToDevice), "t11 h2d v");
        // (b) The SPHERE seal kernels run for layer 0 with sphere_packed == nullptr; they must skip
        //     the index write and still seal KV into the hot slab.
        pool.append_prefill_chunk_f32(l, d_k, d_v, 0, seq_len, st);
    }
    check_cuda(cudaStreamSynchronize(st), "t11 prefill sync");

    const size_t hot_elems = static_cast<size_t>(cfg.resident_tokens()) * kv_stride;
    std::vector<uint16_t> h_hot(hot_elems, 0);
    check_cuda(cudaMemcpy(h_hot.data(), pool.hot_v(0), hot_elems * sizeof(uint16_t),
                          cudaMemcpyDeviceToHost), "t11 d2h hot_v");
    std::vector<int32_t> g2c0, c2g0;
    pool.read_page_tables(0, g2c0, c2g0, st);
    int bad_vals = 0, checked = 0;
    for (int32_t b = 0; b < n_blocks; ++b) {
        const int32_t slot = c2g0[static_cast<size_t>(b)];
        if (slot < 0 || slot >= cfg.resident_blocks()) continue;
        const size_t hot_idx = (static_cast<size_t>(slot * cfg.block_size) * Hk + 0) * D;
        const float got = __half2float(*reinterpret_cast<const half*>(&h_hot[hot_idx]));
        if (std::fabs(got - static_cast<float>(b)) > 1.0f) ++bad_vals;
        ++checked;
    }
    expect_true(checked > 0, "sphere layer 0 has resident blocks to check after prefill");
    expect_true(bad_vals == 0, "a sphere layer without an index still seals KV into the hot slab");

    // (c) Sphere lookahead without an index must be a no-op.
    std::vector<float> h_q(static_cast<size_t>(cfg.n_head_q) * D, 0.05f);
    float *d_q = nullptr, *d_scores = nullptr;
    check_cuda(cudaMalloc(&d_q, h_q.size() * sizeof(float)), "t11 dq");
    check_cuda(cudaMalloc(&d_scores, static_cast<size_t>(Hk) * M * sizeof(float)), "t11 dscores");
    check_cuda(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice), "t11 h2d q");
    {
        std::vector<int32_t> g2c_before, c2g_before;
        pool.read_page_tables(0, g2c_before, c2g_before, st);
        pool.submit_lookahead_f32(0, d_q, st);
        check_cuda(cudaStreamSynchronize(st), "t11 lookahead sync");
        std::vector<int32_t> g2c_after, c2g_after;
        pool.read_page_tables(0, g2c_after, c2g_after, st);
        expect_true(g2c_before == g2c_after && c2g_before == c2g_after,
                    "sphere lookahead on an index-less layer runs no selection (page tables untouched)");
    }

    // (d) Both sphere readers must refuse instead of dereferencing null.
    bool score_threw = false;
    try {
        pool.score_layer_f32(0, d_q, d_scores, st);
    } catch (const std::logic_error&) {
        score_threw = true;
    }
    expect_true(score_threw, "sphere score_layer_f32 refuses a layer without an index");

    bool read_threw = false;
    {
        std::vector<uint8_t> packed;
        std::vector<float> scale;
        std::vector<uint16_t> radii;
        try {
            pool.read_sphere_index(0, packed, scale, radii, st);
        } catch (const std::logic_error&) {
            read_threw = true;
        }
    }
    expect_true(read_threw, "read_sphere_index refuses a layer without an index");

    // (e) Layer 2 owns an index and must still expose a readable, finite one.
    {
        std::vector<uint8_t> packed;
        std::vector<float> scale;
        std::vector<uint16_t> radii;
        bool ok = true;
        try {
            pool.read_sphere_index(2, packed, scale, radii, st);
        } catch (const std::exception&) {
            ok = false;
        }
        expect_true(ok && !packed.empty() && packed.size() == M * static_cast<size_t>(Hk) * static_cast<size_t>(D / 2),
                    "an index-owning sphere layer keeps a readable index");
        bool finite = true;
        for (float v : scale)
            if (!std::isfinite(v)) finite = false;
        expect_true(finite, "the sphere-owning layer's scales seal to finite values");
    }

    cudaFree(d_scores);
    cudaFree(d_q);
    cudaFree(d_v);
    cudaFree(d_k);
    cudaStreamDestroy(st);
}

// ---- Test 11: Multi-sequence BasinKvPool::copy_from (short & long sparse steady state + graph decode) ----
void test_copy_from_multi_sequence() {
    std::printf("Test 10: BasinKvPool::copy_from multi-sequence fork & concurrent decode...\n");
    for (int mode_i = 0; mode_i < 2; ++mode_i) {
        BasinKvConfig cfg;
        cfg.n_layers = 2;
        cfg.n_head_q = 8;
        cfg.n_head_kv = 2;
        cfg.head_dim = 128;
        cfg.block_size = 16;
        cfg.sink_blocks = 2;
        cfg.sparse_blocks = 10;
        cfg.local_blocks = 4;    // W = 16 (256 hot tokens)
        cfg.max_seq_len = 1024;
        cfg.transfer_cap = 4;
        cfg.index_mode = mode_i == 0 ? BasinIndexMode::kQuestInt8 : BasinIndexMode::kSphereInt4;
        cfg.host_quant = mode_i == 0 ? BasinHostQuant::kInt8 : BasinHostQuant::kWhtInt4;

        BasinKvPool src_pool, dst_pool;
        src_pool.init(cfg);
        dst_pool.init(cfg);

        const int32_t Hq = cfg.n_head_q, Hk = cfg.n_head_kv, D = cfg.head_dim;
        const int32_t kv_stride = Hk * D, q_stride = Hq * D;
        const int32_t prefill_n = 300;   // > 256 (sparse steady state, open tail = 12)
        const int32_t pre_fork_dec = 6;  // brings seq_len to 306 (crosses block 19 boundary at 304!)
        const int32_t post_fork_dec = 20;
        const int32_t total_n = prefill_n + pre_fork_dec + post_fork_dec;

        std::mt19937 rng(90901u + static_cast<unsigned>(mode_i));
        std::uniform_real_distribution<float> ud(-1.5f, 1.5f);
        std::vector<float> h_k(static_cast<size_t>(total_n) * kv_stride);
        std::vector<float> h_v(static_cast<size_t>(total_n) * kv_stride);
        std::vector<float> h_q(static_cast<size_t>(pre_fork_dec + post_fork_dec) * q_stride);
        for (float& x : h_k) x = ud(rng);
        for (float& x : h_v) x = ud(rng);
        for (float& x : h_q) x = ud(rng);

        float *d_k = nullptr, *d_v = nullptr, *d_q = nullptr, *d_score = nullptr, *d_out_s = nullptr, *d_out_d = nullptr;
        uint16_t *d_mk_s = nullptr, *d_mv_s = nullptr, *d_mk_d = nullptr, *d_mv_d = nullptr;
        check_cuda(cudaMalloc(&d_k, h_k.size() * sizeof(float)), "t9 dk");
        check_cuda(cudaMalloc(&d_v, h_v.size() * sizeof(float)), "t9 dv");
        check_cuda(cudaMalloc(&d_q, h_q.size() * sizeof(float)), "t9 dq");
        check_cuda(cudaMalloc(&d_score, static_cast<size_t>(Hq) * cfg.max_seq_len * sizeof(float)), "t9 dscore");
        check_cuda(cudaMalloc(&d_out_s, static_cast<size_t>(q_stride) * sizeof(float)), "t9 douts");
        check_cuda(cudaMalloc(&d_out_d, static_cast<size_t>(q_stride) * sizeof(float)), "t9 doutd");
        check_cuda(cudaMalloc(&d_mk_s, static_cast<size_t>(total_n) * kv_stride * sizeof(uint16_t)), "t9 mks");
        check_cuda(cudaMalloc(&d_mv_s, static_cast<size_t>(total_n) * kv_stride * sizeof(uint16_t)), "t9 mvs");
        check_cuda(cudaMalloc(&d_mk_d, static_cast<size_t>(total_n) * kv_stride * sizeof(uint16_t)), "t9 mkd");
        check_cuda(cudaMalloc(&d_mv_d, static_cast<size_t>(total_n) * kv_stride * sizeof(uint16_t)), "t9 mvd");
        check_cuda(cudaMemcpy(d_k, h_k.data(), h_k.size() * sizeof(float), cudaMemcpyHostToDevice), "t9 h2d k");
        check_cuda(cudaMemcpy(d_v, h_v.data(), h_v.size() * sizeof(float), cudaMemcpyHostToDevice), "t9 h2d v");
        check_cuda(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice), "t9 h2d q");

        for (int32_t l = 0; l < cfg.n_layers; ++l) {
            src_pool.append_prefill_chunk_f32(l, d_k, d_v, 0, prefill_n);
            src_pool.submit_lookahead_f32(l, d_q);
        }
        for (int32_t s = 0; s < pre_fork_dec; ++s) {
            const int32_t pos = prefill_n + s;
            for (int32_t l = 0; l < cfg.n_layers; ++l) {
                src_pool.append_decode_token_f32(l, d_k + static_cast<size_t>(pos) * kv_stride,
                                                 d_v + static_cast<size_t>(pos) * kv_stride, pos);
                src_pool.submit_lookahead_f32(l, d_q + static_cast<size_t>(s) * q_stride);
            }
        }

        // Clone src_pool -> dst_pool mid-stream
        dst_pool.copy_from(src_pool);
        expect_true(dst_pool.seq_len(0) == prefill_n + pre_fork_dec && dst_pool.seq_len(1) == prefill_n + pre_fork_dec,
                    "copy_from preserves exact seq_len across layers");
        verify_page_table_invariants(dst_pool, 0, "t9_dst_after_copy");

        const int32_t fork_len = prefill_n + pre_fork_dec;
        src_pool.materialize_range_f16(0, 0, fork_len, d_mk_s, d_mv_s);
        dst_pool.materialize_range_f16(0, 0, fork_len, d_mk_d, d_mv_d);
        check_cuda(cudaDeviceSynchronize(), "t9 mat sync");
        std::vector<uint16_t> h_mks(static_cast<size_t>(fork_len) * kv_stride), h_mkd(h_mks.size());
        std::vector<uint16_t> h_mvs(h_mks.size()), h_mvd(h_mks.size());
        check_cuda(cudaMemcpy(h_mks.data(), d_mk_s, h_mks.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost), "t9 mks");
        check_cuda(cudaMemcpy(h_mkd.data(), d_mk_d, h_mkd.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost), "t9 mkd");
        check_cuda(cudaMemcpy(h_mvs.data(), d_mv_s, h_mvs.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost), "t9 mvs");
        check_cuda(cudaMemcpy(h_mvd.data(), d_mv_d, h_mvd.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost), "t9 mvd");
        expect_true(h_mks == h_mkd && h_mvs == h_mvd,
                    "copy_from reproduces bit-exact materialized FP16 KV across flushed + open tail");

        // Advance both pools with identical decode tokens across another block boundary and verify bit-exact parity
        const float scale = 1.0f / std::sqrt(static_cast<float>(D));
        float max_diff = 0.0f;
        std::vector<float> os(q_stride), od(q_stride);
        for (int32_t s = 0; s < post_fork_dec; ++s) {
            const int32_t pos = fork_len + s;
            const float* k_row = d_k + static_cast<size_t>(pos) * kv_stride;
            const float* v_row = d_v + static_cast<size_t>(pos) * kv_stride;
            const float* q_row = d_q + static_cast<size_t>(pre_fork_dec + s) * q_stride;

            src_pool.append_decode_token_f32(0, k_row, v_row, pos);
            attend(q_row, src_pool.hot_k(0), src_pool.hot_v(0), src_pool.effective_pos(pos), 1,
                   d_score, 1, d_out_s, D, Hq, Hk, scale, nullptr);
            src_pool.submit_lookahead_f32(0, q_row);

            dst_pool.append_decode_token_f32(0, k_row, v_row, pos);
            attend(q_row, dst_pool.hot_k(0), dst_pool.hot_v(0), dst_pool.effective_pos(pos), 1,
                   d_score, 1, d_out_d, D, Hq, Hk, scale, nullptr);
            dst_pool.submit_lookahead_f32(0, q_row);

            check_cuda(cudaDeviceSynchronize(), "t9 step sync");
            check_cuda(cudaMemcpy(os.data(), d_out_s, os.size() * sizeof(float), cudaMemcpyDeviceToHost), "t9 os");
            check_cuda(cudaMemcpy(od.data(), d_out_d, od.size() * sizeof(float), cudaMemcpyDeviceToHost), "t9 od");
            for (size_t i = 0; i < os.size(); ++i) max_diff = std::max(max_diff, std::fabs(os[i] - od[i]));
        }
        expect_true(max_diff == 0.0f, "cloned BasinKvPool produces bit-exact decode outputs across block boundaries");

        // Mutating dst_pool (reset) must not affect src_pool
        dst_pool.reset_all();
        expect_true(dst_pool.seq_len(0) == 0 && src_pool.seq_len(0) == total_n,
                    "resetting dst_pool leaves src_pool intact");

        cudaFree(d_mv_d);
        cudaFree(d_mk_d);
        cudaFree(d_mv_s);
        cudaFree(d_mk_s);
        cudaFree(d_out_d);
        cudaFree(d_out_s);
        cudaFree(d_score);
        cudaFree(d_q);
        cudaFree(d_v);
        cudaFree(d_k);
    }
}

// ---- Test 13: Native packed export/import round-trip & zero double-quantization drift ----
void test_packed_roundtrip_and_zero_drift(BasinIndexMode idx_mode, BasinHostQuant hq_mode, bool disable_uva) {
    std::printf("Test 13: Packed export/import round-trip & zero double-quant (idx=%s, host=%s, uva=%s)...\n",
                basinkv_index_mode_name(idx_mode), basinkv_host_quant_name(hq_mode), disable_uva ? "off" : "on");
    const int32_t Hq = 16, Hk = 2, D = 256, B = 16;
    const int32_t kv_stride = Hk * D;
    const size_t expected_row_b = basinkv_packed_row_bytes(Hk, D, hq_mode);

    // 15a: Short context (seq_len = 200 <= W*B=256, non-multiple of B)
    {
        BasinKvConfig cfg;
        cfg.n_layers = 1;
        cfg.n_head_q = Hq;
        cfg.n_head_kv = Hk;
        cfg.head_dim = D;
        cfg.rope_dim = 64;
        cfg.block_size = B;
        cfg.sink_blocks = 2;
        cfg.sparse_blocks = 10;
        cfg.local_blocks = 4; // W = 16 (256 resident)
        cfg.max_seq_len = 512;
        cfg.index_mode = idx_mode;
        cfg.host_quant = hq_mode;
        cfg.disable_uva = disable_uva;

        BasinKvPool src_pool, dst_pool;
        src_pool.init(cfg);
        dst_pool.init(cfg);
        expect_true(src_pool.packed_row_bytes() == expected_row_b, "t15a packed_row_bytes matches helper");

        const int32_t len = 200; // 12 full blocks + 8 open tail
        std::mt19937 rng(1501 + static_cast<int>(idx_mode) * 17 + static_cast<int>(hq_mode) * 5 + (disable_uva ? 1 : 0));
        std::normal_distribution<float> nd(0.0f, 0.8f);
        std::vector<float> h_k(static_cast<size_t>(len) * kv_stride);
        std::vector<float> h_v(static_cast<size_t>(len) * kv_stride);
        std::vector<float> h_q(static_cast<size_t>(Hq) * D);
        for (float& x : h_k) x = nd(rng);
        for (float& x : h_v) x = nd(rng);
        for (float& x : h_q) x = nd(rng);

        float *d_k = nullptr, *d_v = nullptr, *d_q = nullptr, *d_score = nullptr, *d_os = nullptr, *d_od = nullptr;
        uint16_t *d_mk_s = nullptr, *d_mv_s = nullptr, *d_mk_d = nullptr, *d_mv_d = nullptr;
        check_cuda(cudaMalloc(&d_k, h_k.size() * sizeof(float)), "t15a dk");
        check_cuda(cudaMalloc(&d_v, h_v.size() * sizeof(float)), "t15a dv");
        check_cuda(cudaMalloc(&d_q, h_q.size() * sizeof(float)), "t15a dq");
        check_cuda(cudaMalloc(&d_score, static_cast<size_t>(Hq) * cfg.max_seq_len * 4 * sizeof(float)), "t15a dscore");
        check_cuda(cudaMalloc(&d_os, h_q.size() * sizeof(float)), "t15a os");
        check_cuda(cudaMalloc(&d_od, h_q.size() * sizeof(float)), "t15a od");
        check_cuda(cudaMalloc(&d_mk_s, h_k.size() * sizeof(uint16_t)), "t15a mks");
        check_cuda(cudaMalloc(&d_mv_s, h_v.size() * sizeof(uint16_t)), "t15a mvs");
        check_cuda(cudaMalloc(&d_mk_d, h_k.size() * sizeof(uint16_t)), "t15a mkd");
        check_cuda(cudaMalloc(&d_mv_d, h_v.size() * sizeof(uint16_t)), "t15a mvd");
        check_cuda(cudaMemcpy(d_k, h_k.data(), h_k.size() * sizeof(float), cudaMemcpyHostToDevice), "t15a h2d k");
        check_cuda(cudaMemcpy(d_v, h_v.data(), h_v.size() * sizeof(float), cudaMemcpyHostToDevice), "t15a h2d v");
        check_cuda(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice), "t15a h2d q");

        src_pool.append_prefill_chunk_f32(0, d_k, d_v, 0, len);
        std::vector<uint8_t> buf1(static_cast<size_t>(len) * expected_row_b);
        std::vector<uint8_t> buf2(static_cast<size_t>(len) * expected_row_b);
        src_pool.export_rows_packed(0, 0, len, buf1.data());
        dst_pool.import_rows_packed(0, buf1.data(), 0, len);
        dst_pool.export_rows_packed(0, 0, len, buf2.data());
        expect_true(buf1 == buf2, "t15a short context export->import->export is 100% bit-identical (flushed + open tail)");
        expect_true(dst_pool.seq_len(0) == len, "t15a dst seq_len == 200");
        verify_page_table_invariants(dst_pool, 0, "t15a_short");

        src_pool.materialize_range_f16(0, 0, 192, d_mk_s, d_mv_s);
        dst_pool.materialize_range_f16(0, 0, 192, d_mk_d, d_mv_d);
        const float scale = 1.0f / std::sqrt(static_cast<float>(D));
        attend(d_q, src_pool.hot_k(0), src_pool.hot_v(0), src_pool.effective_pos(len - 1), 1, d_score, 1, d_os,
               D, Hq, Hk, scale, nullptr);
        attend(d_q, dst_pool.hot_k(0), dst_pool.hot_v(0), dst_pool.effective_pos(len - 1), 1, d_score, 1, d_od,
               D, Hq, Hk, scale, nullptr);
        check_cuda(cudaDeviceSynchronize(), "t15a sync");

        std::vector<uint16_t> ks(static_cast<size_t>(192) * kv_stride), vs(static_cast<size_t>(192) * kv_stride);
        std::vector<uint16_t> kd(static_cast<size_t>(192) * kv_stride), vd(static_cast<size_t>(192) * kv_stride);
        check_cuda(cudaMemcpy(ks.data(), d_mk_s, ks.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost), "t15a ks");
        check_cuda(cudaMemcpy(vs.data(), d_mv_s, vs.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost), "t15a vs");
        check_cuda(cudaMemcpy(kd.data(), d_mk_d, kd.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost), "t15a kd");
        check_cuda(cudaMemcpy(vd.data(), d_mv_d, vd.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost), "t15a vd");
        expect_true(ks == kd && vs == vd, "t15a flushed materialized K/V 100% bit-identical");

        std::vector<float> os(h_q.size()), od(h_q.size());
        check_cuda(cudaMemcpy(os.data(), d_os, os.size() * sizeof(float), cudaMemcpyDeviceToHost), "t15a os");
        check_cuda(cudaMemcpy(od.data(), d_od, od.size() * sizeof(float), cudaMemcpyDeviceToHost), "t15a od");
        float max_adiff = 0.0f;
        for (size_t i = 0; i < os.size(); ++i) max_adiff = std::max(max_adiff, std::fabs(os[i] - od[i]));
        const float attn_tol = (hq_mode == BasinHostQuant::kWhtInt4) ? 0.35f : 0.03f;
        expect_true(max_adiff < attn_tol, "t15a short context attend() matches within quant tolerance");

        cudaFree(d_mv_d);
        cudaFree(d_mk_d);
        cudaFree(d_mv_s);
        cudaFree(d_mk_s);
        cudaFree(d_od);
        cudaFree(d_os);
        cudaFree(d_score);
        cudaFree(d_q);
        cudaFree(d_v);
        cudaFree(d_k);
    }

    // 15b: Long sparse context (W=128 -> 2048 resident; seq_len=2500 non-multiple and 2560 exact multiple)
    for (int32_t len : {2500, 2560}) {
        BasinKvConfig cfg;
        cfg.n_layers = 1;
        cfg.n_head_q = Hq;
        cfg.n_head_kv = Hk;
        cfg.head_dim = D;
        cfg.rope_dim = 64;
        cfg.block_size = B;
        basinkv_partition_window(2048, B, cfg.sink_blocks, cfg.sparse_blocks, cfg.local_blocks);
        cfg.max_seq_len = 2816;
        cfg.transfer_cap = 8;
        cfg.index_mode = idx_mode;
        cfg.host_quant = hq_mode;
        cfg.disable_uva = disable_uva;

        BasinKvPool src_pool, dst_pool, chunk_pool;
        src_pool.init(cfg);
        dst_pool.init(cfg);
        chunk_pool.init(cfg);

        std::mt19937 rng(1550 + len + static_cast<int>(idx_mode) * 13 + static_cast<int>(hq_mode) * 7 + (disable_uva ? 1 : 0));
        std::normal_distribution<float> nd(0.0f, 0.7f);
        std::vector<float> h_k(static_cast<size_t>(len) * kv_stride);
        std::vector<float> h_v(static_cast<size_t>(len) * kv_stride);
        std::vector<float> h_q(static_cast<size_t>(Hq) * D);
        for (float& x : h_k) x = nd(rng);
        for (float& x : h_v) x = nd(rng);
        for (float& x : h_q) x = nd(rng);

        const int32_t needle_blk = 40;
        for (int32_t t = 0; t < B; ++t) {
            for (int32_t h = 0; h < Hk; ++h) {
                for (int32_t d = 0; d < D; ++d) {
                    const size_t idx = (static_cast<size_t>(needle_blk * B + t) * Hk + h) * D + d;
                    h_k[idx] = 4.0f * h_q[static_cast<size_t>(h * (Hq / Hk)) * D + d];
                    h_v[idx] = (d % 2 == 0) ? 1.5f : -1.0f;
                }
            }
        }

        float *d_k = nullptr, *d_v = nullptr, *d_q = nullptr, *d_sc_s = nullptr, *d_sc_d = nullptr;
        uint16_t *d_mk_s = nullptr, *d_mv_s = nullptr, *d_mk_d = nullptr, *d_mv_d = nullptr;
        check_cuda(cudaMalloc(&d_k, h_k.size() * sizeof(float)), "t15b dk");
        check_cuda(cudaMalloc(&d_v, h_v.size() * sizeof(float)), "t15b dv");
        check_cuda(cudaMalloc(&d_q, h_q.size() * sizeof(float)), "t15b dq");
        check_cuda(cudaMalloc(&d_sc_s, static_cast<size_t>(Hk) * cfg.max_blocks() * sizeof(float)), "t15b scs");
        check_cuda(cudaMalloc(&d_sc_d, static_cast<size_t>(Hk) * cfg.max_blocks() * sizeof(float)), "t15b scd");
        check_cuda(cudaMalloc(&d_mk_s, h_k.size() * sizeof(uint16_t)), "t15b mks");
        check_cuda(cudaMalloc(&d_mv_s, h_v.size() * sizeof(uint16_t)), "t15b mvs");
        check_cuda(cudaMalloc(&d_mk_d, h_k.size() * sizeof(uint16_t)), "t15b mkd");
        check_cuda(cudaMalloc(&d_mv_d, h_v.size() * sizeof(uint16_t)), "t15b mvd");
        check_cuda(cudaMemcpy(d_k, h_k.data(), h_k.size() * sizeof(float), cudaMemcpyHostToDevice), "t15b h2d k");
        check_cuda(cudaMemcpy(d_v, h_v.data(), h_v.size() * sizeof(float), cudaMemcpyHostToDevice), "t15b h2d v");
        check_cuda(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice), "t15b h2d q");

        src_pool.append_prefill_chunk_f32(0, d_k, d_v, 0, len);
        std::vector<uint8_t> buf1(static_cast<size_t>(len) * expected_row_b);
        std::vector<uint8_t> buf2(static_cast<size_t>(len) * expected_row_b);
        std::vector<uint8_t> buf3(static_cast<size_t>(len) * expected_row_b);
        src_pool.export_rows_packed(0, 0, len, buf1.data());

        dst_pool.import_rows_packed(0, buf1.data(), 0, len);
        dst_pool.export_rows_packed(0, 0, len, buf2.data());
        expect_true(buf1 == buf2, "t15b sparse export->import->export is 100% bit-identical");
        expect_true(dst_pool.seq_len(0) == len, "t15b dst seq_len matches");
        verify_page_table_invariants(dst_pool, 0, "t15b_dst");

        for (int32_t off = 0; off < len; off += 1000) {
            const int32_t take = std::min(len - off, 1000);
            chunk_pool.import_rows_packed(0, buf1.data() + static_cast<size_t>(off) * expected_row_b, off, take);
        }
        chunk_pool.export_rows_packed(0, 0, len, buf3.data());
        expect_true(buf1 == buf3, "t15b piecewise chunked import->export is 100% bit-identical");
        verify_page_table_invariants(chunk_pool, 0, "t15b_chunk");

        const int32_t flushed_n = (len / B) * B;
        src_pool.materialize_range_f16(0, 0, flushed_n, d_mk_s, d_mv_s);
        dst_pool.materialize_range_f16(0, 0, flushed_n, d_mk_d, d_mv_d);
        src_pool.score_layer_f32(0, d_q, d_sc_s);
        dst_pool.score_layer_f32(0, d_q, d_sc_d);
        dst_pool.submit_lookahead_f32(0, d_q);
        dst_pool.wait_layer_ready(0);
        dst_pool.sync_background();
        check_cuda(cudaDeviceSynchronize(), "t15b sync");

        std::vector<uint16_t> ks(static_cast<size_t>(flushed_n) * kv_stride), vs(static_cast<size_t>(flushed_n) * kv_stride);
        std::vector<uint16_t> kd(static_cast<size_t>(flushed_n) * kv_stride), vd(static_cast<size_t>(flushed_n) * kv_stride);
        check_cuda(cudaMemcpy(ks.data(), d_mk_s, ks.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost), "t15b ks");
        check_cuda(cudaMemcpy(vs.data(), d_mv_s, vs.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost), "t15b vs");
        check_cuda(cudaMemcpy(kd.data(), d_mk_d, kd.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost), "t15b kd");
        check_cuda(cudaMemcpy(vd.data(), d_mv_d, vd.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost), "t15b vd");
        expect_true(ks == kd && vs == vd, "t15b sparse flushed materialized K/V 100% bit-identical");

        std::vector<float> sc_d(static_cast<size_t>(Hk) * cfg.max_blocks());
        check_cuda(cudaMemcpy(sc_d.data(), d_sc_d, sc_d.size() * sizeof(float), cudaMemcpyDeviceToHost), "t15b scd");
        const int32_t M = cfg.max_blocks();
        const int32_t nb = (len + B - 1) / B;
        const int32_t elig_end = nb - cfg.local_blocks;
        std::vector<int32_t> g2c, c2g;
        dst_pool.read_page_tables(0, g2c, c2g);
        for (int32_t h = 0; h < Hk; ++h) {
            int32_t best_b = -1;
            float best_s = -std::numeric_limits<float>::infinity();
            for (int32_t b = cfg.sink_blocks; b < elig_end; ++b) {
                float s = sc_d[static_cast<size_t>(h) * M + b];
                if (s > best_s) { best_s = s; best_b = b; }
            }
            expect_true(best_b == needle_blk, "t15b rebuilt GPU index ranks planted needle #1");
            const int32_t s40 = c2g[static_cast<size_t>(h) * M + needle_blk];
            const int32_t s41 = c2g[static_cast<size_t>(h) * M + needle_blk + 1];
            expect_true(s40 >= cfg.sink_blocks && s40 < cfg.local_slot_start(), "t15b lookahead admits needle block 40");
            expect_true(s41 >= cfg.sink_blocks && s41 < cfg.local_slot_start(), "t15b lookahead co-fetches block 41");
        }

        cudaFree(d_mv_d);
        cudaFree(d_mk_d);
        cudaFree(d_mv_s);
        cudaFree(d_mk_s);
        cudaFree(d_sc_d);
        cudaFree(d_sc_s);
        cudaFree(d_q);
        cudaFree(d_v);
        cudaFree(d_k);
    }
}

// ---- Test 14: Mid-block unaligned rollback/import, crossing W*B, sparse intra-tail & boundary ----
void test_packed_midblock_unaligned_and_rollback(BasinIndexMode idx_mode, BasinHostQuant hq_mode, bool disable_uva) {
    std::printf("Test 14: Packed mid-block rollback, cross W*B, sparse intra-tail/boundary (idx=%s, host=%s, uva=%s)...\n",
                basinkv_index_mode_name(idx_mode), basinkv_host_quant_name(hq_mode), disable_uva ? "off" : "on");
    BasinKvConfig cfg;
    cfg.n_layers = 1;
    cfg.n_head_q = 8;
    cfg.n_head_kv = 2;
    cfg.head_dim = 128;
    cfg.rope_dim = 64;
    cfg.block_size = 16;
    cfg.sink_blocks = 2;
    cfg.sparse_blocks = 10;
    cfg.local_blocks = 4; // W = 16 (256 resident)
    cfg.max_seq_len = 1024;
    cfg.index_mode = idx_mode;
    cfg.host_quant = hq_mode;
    cfg.disable_uva = disable_uva;

    BasinKvPool src_pool, dst_pool;
    src_pool.init(cfg);
    dst_pool.init(cfg);

    const int32_t Hk = cfg.n_head_kv, D = cfg.head_dim;
    const int32_t kv_stride = Hk * D;
    const size_t row_b = src_pool.packed_row_bytes();
    const int32_t total_n = 500;

    std::mt19937 rng(1601 + static_cast<int>(idx_mode) * 11 + static_cast<int>(hq_mode) * 3 + (disable_uva ? 1 : 0));
    std::normal_distribution<float> nd(0.0f, 0.9f);
    std::vector<float> h_k(static_cast<size_t>(total_n) * kv_stride);
    std::vector<float> h_v(static_cast<size_t>(total_n) * kv_stride);
    std::vector<float> h_ka(static_cast<size_t>(200) * kv_stride);
    std::vector<float> h_va(static_cast<size_t>(200) * kv_stride);
    for (float& x : h_k) x = nd(rng);
    for (float& x : h_v) x = nd(rng);
    for (float& x : h_ka) x = nd(rng);
    for (float& x : h_va) x = nd(rng);

    float *d_k = nullptr, *d_v = nullptr, *d_ka = nullptr, *d_va = nullptr;
    uint16_t *d_mk_s = nullptr, *d_mv_s = nullptr, *d_mk_d = nullptr, *d_mv_d = nullptr;
    check_cuda(cudaMalloc(&d_k, h_k.size() * sizeof(float)), "t16 dk");
    check_cuda(cudaMalloc(&d_v, h_v.size() * sizeof(float)), "t16 dv");
    check_cuda(cudaMalloc(&d_ka, h_ka.size() * sizeof(float)), "t16 dka");
    check_cuda(cudaMalloc(&d_va, h_va.size() * sizeof(float)), "t16 dva");
    check_cuda(cudaMalloc(&d_mk_s, h_k.size() * sizeof(uint16_t)), "t16 mks");
    check_cuda(cudaMalloc(&d_mv_s, h_v.size() * sizeof(uint16_t)), "t16 mvs");
    check_cuda(cudaMalloc(&d_mk_d, h_k.size() * sizeof(uint16_t)), "t16 mkd");
    check_cuda(cudaMalloc(&d_mv_d, h_v.size() * sizeof(uint16_t)), "t16 mvd");
    check_cuda(cudaMemcpy(d_k, h_k.data(), h_k.size() * sizeof(float), cudaMemcpyHostToDevice), "t16 h2d k");
    check_cuda(cudaMemcpy(d_v, h_v.data(), h_v.size() * sizeof(float), cudaMemcpyHostToDevice), "t16 h2d v");
    check_cuda(cudaMemcpy(d_ka, h_ka.data(), h_ka.size() * sizeof(float), cudaMemcpyHostToDevice), "t16 h2d ka");
    check_cuda(cudaMemcpy(d_va, h_va.data(), h_va.size() * sizeof(float), cudaMemcpyHostToDevice), "t16 h2d va");

    src_pool.append_prefill_chunk_f32(0, d_k, d_v, 0, total_n);
    std::vector<uint8_t> src_buf(static_cast<size_t>(total_n) * row_b);
    src_pool.export_rows_packed(0, 0, total_n, src_buf.data());

    // 16a: Short rollback + mid-block unaligned slice
    dst_pool.append_prefill_chunk_f32(0, d_ka, d_va, 0, 200);
    check_cuda(cudaDeviceSynchronize(), "t16a prefill sync");
    std::vector<uint16_t> orig_hot_k13(static_cast<size_t>(13) * kv_stride);
    std::vector<uint16_t> orig_hot_v13(static_cast<size_t>(13) * kv_stride);
    check_cuda(cudaMemcpy(orig_hot_k13.data(), dst_pool.hot_k(0), orig_hot_k13.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost), "t16a hk13");
    check_cuda(cudaMemcpy(orig_hot_v13.data(), dst_pool.hot_v(0), orig_hot_v13.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost), "t16a hv13");

    dst_pool.import_rows_packed(0, src_buf.data() + static_cast<size_t>(13) * row_b, 13, 73);
    expect_true(dst_pool.seq_len(0) == 86, "t16a seq_len == 86");
    verify_page_table_invariants(dst_pool, 0, "t16a_rollback_midblock");

    std::vector<uint16_t> after_hot_k13(static_cast<size_t>(13) * kv_stride);
    std::vector<uint16_t> after_hot_v13(static_cast<size_t>(13) * kv_stride);
    check_cuda(cudaMemcpy(after_hot_k13.data(), dst_pool.hot_k(0), after_hot_k13.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost), "t16a hk13 after");
    check_cuda(cudaMemcpy(after_hot_v13.data(), dst_pool.hot_v(0), after_hot_v13.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost), "t16a hv13 after");
    expect_true(orig_hot_k13 == after_hot_k13 && orig_hot_v13 == after_hot_v13, "t16a lossless short prefix [0..13) preserved bit-identically");

    std::vector<uint8_t> slice_out(static_cast<size_t>(73) * row_b);
    dst_pool.export_rows_packed(0, 13, 73, slice_out.data());
    expect_true(std::memcmp(slice_out.data(), src_buf.data() + static_cast<size_t>(13) * row_b, slice_out.size()) == 0,
                "t16a imported slice [13..86) re-exports 100% bit-identically");

    // 16b: Cross W*B from mid-block (first = 100, count = 400 -> end = 500 > W*B = 256)
    dst_pool.reset_all();
    dst_pool.append_prefill_chunk_f32(0, d_k, d_v, 0, 100);
    dst_pool.import_rows_packed(0, src_buf.data() + static_cast<size_t>(100) * row_b, 100, 400);
    expect_true(dst_pool.seq_len(0) == 500, "t16b seq_len == 500");
    verify_page_table_invariants(dst_pool, 0, "t16b_cross_wb");

    std::vector<uint8_t> out400(static_cast<size_t>(400) * row_b);
    dst_pool.export_rows_packed(0, 100, 400, out400.data());
    expect_true(std::memcmp(out400.data(), src_buf.data() + static_cast<size_t>(100) * row_b, out400.size()) == 0,
                "t16b cross W*B slice [100..500) re-exports 100% bit-identically");

    src_pool.materialize_range_f16(0, 0, 496, d_mk_s, d_mv_s);
    dst_pool.materialize_range_f16(0, 0, 496, d_mk_d, d_mv_d);
    check_cuda(cudaDeviceSynchronize(), "t16b mat sync");
    std::vector<uint16_t> mks(static_cast<size_t>(496) * kv_stride), mkd(static_cast<size_t>(496) * kv_stride);
    std::vector<uint16_t> mvs(static_cast<size_t>(496) * kv_stride), mvd(static_cast<size_t>(496) * kv_stride);
    check_cuda(cudaMemcpy(mks.data(), d_mk_s, mks.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost), "t16b mks");
    check_cuda(cudaMemcpy(mkd.data(), d_mk_d, mkd.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost), "t16b mkd");
    check_cuda(cudaMemcpy(mvs.data(), d_mv_s, mvs.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost), "t16b mvs");
    check_cuda(cudaMemcpy(mvd.data(), d_mv_d, mvd.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost), "t16b mvd");
    expect_true(std::memcmp(mks.data(), mkd.data(), static_cast<size_t>(96) * kv_stride * sizeof(uint16_t)) == 0,
                "t16b [0..96) materialized K bit-identical");
    expect_true(std::memcmp(mks.data() + static_cast<size_t>(100) * kv_stride,
                            mkd.data() + static_cast<size_t>(100) * kv_stride,
                            static_cast<size_t>(396) * kv_stride * sizeof(uint16_t)) == 0,
                "t16b [100..496) materialized K bit-identical");
    float stitch_err = 0.0f;
    for (size_t i = static_cast<size_t>(96) * kv_stride; i < static_cast<size_t>(100) * kv_stride; ++i) {
        stitch_err = std::max(stitch_err, std::fabs(__half2float(*reinterpret_cast<const half*>(&mks[i])) -
                                                    __half2float(*reinterpret_cast<const half*>(&mkd[i]))));
        stitch_err = std::max(stitch_err, std::fabs(__half2float(*reinterpret_cast<const half*>(&mvs[i])) -
                                                    __half2float(*reinterpret_cast<const half*>(&mvd[i]))));
    }
    const float stitch_tol = (hq_mode == BasinHostQuant::kWhtInt4) ? 0.35f : 0.04f;
    expect_true(stitch_err < stitch_tol, "t16b stitched prefix [96..100) accurate");

    // 16c: Sparse intra-tail (Case B), sparse block completion (Case C), and exact sparse boundary start (Case C)
    dst_pool.reset_all();
    dst_pool.append_prefill_chunk_f32(0, d_k, d_v, 0, 402);
    dst_pool.import_rows_packed(0, src_buf.data() + static_cast<size_t>(402) * row_b, 402, 5);
    expect_true(dst_pool.seq_len(0) == 407, "t16c Case B seq_len == 407");
    verify_page_table_invariants(dst_pool, 0, "t16c_caseB_407");
    std::vector<uint8_t> out5(static_cast<size_t>(5) * row_b);
    dst_pool.export_rows_packed(0, 402, 5, out5.data());
    expect_true(std::memcmp(out5.data(), src_buf.data() + static_cast<size_t>(402) * row_b, out5.size()) == 0,
                "t16c Case B [402..407) bit-identical");

    dst_pool.import_rows_packed(0, src_buf.data() + static_cast<size_t>(407) * row_b, 407, 9);
    expect_true(dst_pool.seq_len(0) == 416, "t16c block-complete seq_len == 416");
    verify_page_table_invariants(dst_pool, 0, "t16c_caseC_416");

    dst_pool.import_rows_packed(0, src_buf.data() + static_cast<size_t>(416) * row_b, 416, 5);
    expect_true(dst_pool.seq_len(0) == 421, "t16c exact-boundary start seq_len == 421");
    verify_page_table_invariants(dst_pool, 0, "t16c_caseC_421");
    std::vector<int32_t> g2c, c2g;
    dst_pool.read_page_tables(0, g2c, c2g);
    for (int32_t h = 0; h < Hk; ++h) {
        const int32_t* g = g2c.data() + static_cast<size_t>(h) * cfg.resident_blocks();
        const int32_t* c = c2g.data() + static_cast<size_t>(h) * cfg.max_blocks();
        expect_true(g[cfg.tail_slot()] == 26, "t16c tail_slot rebound to block 26");
        expect_true(c[25] >= cfg.local_slot_start() && c[25] < cfg.tail_slot(), "t16c block 25 rotated into local ring");
    }
    std::vector<uint8_t> out19(static_cast<size_t>(19) * row_b);
    dst_pool.export_rows_packed(0, 402, 19, out19.data());
    expect_true(std::memcmp(out19.data(), src_buf.data() + static_cast<size_t>(402) * row_b, out19.size()) == 0,
                "t16c [402..421) re-exports 100% bit-identically across Case B + Case C transitions");

    cudaFree(d_mv_d);
    cudaFree(d_mk_d);
    cudaFree(d_mv_s);
    cudaFree(d_mk_s);
    cudaFree(d_va);
    cudaFree(d_ka);
    cudaFree(d_v);
    cudaFree(d_k);
}

// ---- Test 15: CPU open-tail quantization parity vs GPU block sealing (INT8 & WHT-INT4 all dims) ----
void test_packed_cpu_gpu_open_tail_parity() {
    std::printf("Test 15: CPU open-tail quantization parity vs GPU sealing (INT8 & WHT-INT4 D=64..512)...\n");
    struct Case { BasinHostQuant hq; int32_t D; };
    const Case cases[] = {
        {BasinHostQuant::kInt8,    128},
        {BasinHostQuant::kInt8,    256},
        {BasinHostQuant::kWhtInt4,  64},
        {BasinHostQuant::kWhtInt4, 128},
        {BasinHostQuant::kWhtInt4, 192},
        {BasinHostQuant::kWhtInt4, 256},
        {BasinHostQuant::kWhtInt4, 320},
        {BasinHostQuant::kWhtInt4, 512},
    };
    for (const Case& c : cases) {
        BasinKvConfig cfg;
        cfg.n_layers = 1;
        cfg.n_head_q = 8;
        cfg.n_head_kv = 2;
        cfg.head_dim = c.D;
        cfg.rope_dim = std::min(64, c.D);
        cfg.block_size = 16;
        cfg.sink_blocks = 2;
        cfg.sparse_blocks = 10;
        cfg.local_blocks = 4;
        cfg.max_seq_len = 512;
        cfg.index_mode = (c.hq == BasinHostQuant::kWhtInt4) ? BasinIndexMode::kSphereInt4 : BasinIndexMode::kQuestInt8;
        cfg.host_quant = c.hq;

        BasinKvPool pool;
        pool.init(cfg);

        const int32_t Hk = cfg.n_head_kv, D = cfg.head_dim;
        const int32_t kv_stride = Hk * D;
        const size_t hd = static_cast<size_t>(cfg.host_kv_dim());
        const size_t row_b = pool.packed_row_bytes();

        std::mt19937 rng(1700 + D + static_cast<int>(c.hq) * 31);
        std::normal_distribution<float> nd(0.0f, 1.2f);
        std::vector<float> h_k(static_cast<size_t>(208) * kv_stride);
        std::vector<float> h_v(static_cast<size_t>(208) * kv_stride);
        for (float& x : h_k) x = nd(rng);
        for (float& x : h_v) x = nd(rng);

        float *d_k = nullptr, *d_v = nullptr;
        check_cuda(cudaMalloc(&d_k, h_k.size() * sizeof(float)), "t17 dk");
        check_cuda(cudaMalloc(&d_v, h_v.size() * sizeof(float)), "t17 dv");
        check_cuda(cudaMemcpy(d_k, h_k.data(), h_k.size() * sizeof(float), cudaMemcpyHostToDevice), "t17 h2d k");
        check_cuda(cudaMemcpy(d_v, h_v.data(), h_v.size() * sizeof(float), cudaMemcpyHostToDevice), "t17 h2d v");

        pool.append_prefill_chunk_f32(0, d_k, d_v, 0, 199);
        std::vector<uint8_t> cpu_packed(static_cast<size_t>(7) * row_b);
        pool.export_rows_packed(0, 192, 7, cpu_packed.data());

        pool.append_prefill_chunk_f32(0, d_k + static_cast<size_t>(199) * kv_stride,
                                      d_v + static_cast<size_t>(199) * kv_stride, 199, 9);
        std::vector<uint8_t> gpu_packed(static_cast<size_t>(7) * row_b);
        pool.export_rows_packed(0, 192, 7, gpu_packed.data());

        const size_t k_sc_off = 2u * static_cast<size_t>(Hk) * hd;
        const size_t v_sc_off = k_sc_off + static_cast<size_t>(Hk) * sizeof(float);
        int max_code_diff = 0;
        float max_scale_rel = 0.0f;
        for (int32_t r = 0; r < 7; ++r) {
            const uint8_t* pc = cpu_packed.data() + static_cast<size_t>(r) * row_b;
            const uint8_t* pg = gpu_packed.data() + static_cast<size_t>(r) * row_b;
            for (int32_t h = 0; h < Hk; ++h) {
                float sc_k = 0.f, sg_k = 0.f, sc_v = 0.f, sg_v = 0.f;
                std::memcpy(&sc_k, pc + k_sc_off + static_cast<size_t>(h) * sizeof(float), sizeof(float));
                std::memcpy(&sg_k, pg + k_sc_off + static_cast<size_t>(h) * sizeof(float), sizeof(float));
                std::memcpy(&sc_v, pc + v_sc_off + static_cast<size_t>(h) * sizeof(float), sizeof(float));
                std::memcpy(&sg_v, pg + v_sc_off + static_cast<size_t>(h) * sizeof(float), sizeof(float));
                max_scale_rel = std::max(max_scale_rel, std::fabs(sc_k - sg_k) / std::max(1e-7f, std::fabs(sg_k)));
                max_scale_rel = std::max(max_scale_rel, std::fabs(sc_v - sg_v) / std::max(1e-7f, std::fabs(sg_v)));
                for (int kv = 0; kv < 2; ++kv) {
                    const size_t qoff = static_cast<size_t>(kv) * static_cast<size_t>(Hk) * hd + static_cast<size_t>(h) * hd;
                    if (c.hq == BasinHostQuant::kWhtInt4) {
                        for (size_t p = 0; p < hd; ++p) {
                            const uint8_t bc = pc[qoff + p], bg = pg[qoff + p];
                            const int lo_c = static_cast<int>(bc & 0xFu), lo_g = static_cast<int>(bg & 0xFu);
                            const int hi_c = static_cast<int>((bc >> 4) & 0xFu), hi_g = static_cast<int>((bg >> 4) & 0xFu);
                            max_code_diff = std::max(max_code_diff, std::abs(lo_c - lo_g));
                            max_code_diff = std::max(max_code_diff, std::abs(hi_c - hi_g));
                        }
                    } else {
                        for (size_t d = 0; d < hd; ++d) {
                            const int qc = static_cast<int>(static_cast<int8_t>(pc[qoff + d]));
                            const int qg = static_cast<int>(static_cast<int8_t>(pg[qoff + d]));
                            max_code_diff = std::max(max_code_diff, std::abs(qc - qg));
                        }
                    }
                }
            }
        }
        expect_true(max_scale_rel < 1e-5f && max_code_diff <= 1,
                    "t17 CPU open-tail quantization matches GPU sealing (<=1 LSB)");

        cudaFree(d_v);
        cudaFree(d_k);
    }
}

// ---- Test 16: Multi-seq packed isolation + error/bounds handling ----
void test_packed_multiseq_isolation_and_errors(BasinIndexMode idx_mode, BasinHostQuant hq_mode) {
    std::printf("Test 16: Multi-seq packed export/import isolation & bounds checks (idx=%s, host=%s)...\n",
                basinkv_index_mode_name(idx_mode), basinkv_host_quant_name(hq_mode));
    BasinKvConfig cfg;
    cfg.n_layers = 2;
    cfg.n_head_q = 8;
    cfg.n_head_kv = 2;
    cfg.head_dim = 128;
    cfg.rope_dim = 64;
    cfg.block_size = 16;
    cfg.sink_blocks = 2;
    cfg.sparse_blocks = 10;
    cfg.local_blocks = 4; // W = 16 (256 resident)
    cfg.max_seq_len = 512;
    cfg.transfer_cap = 4;
    cfg.index_mode = idx_mode;
    cfg.host_quant = hq_mode;

    BasinKvPool pools[3];
    for (int s = 0; s < 3; ++s) pools[s].init(cfg);

    const int32_t Hq = cfg.n_head_q, Hk = cfg.n_head_kv, D = cfg.head_dim, B = cfg.block_size;
    const int32_t kv_stride = Hk * D;
    const size_t row_b = pools[0].packed_row_bytes();
    const int32_t len0 = 150, len1 = 350;

    std::mt19937 rng(1801 + static_cast<int>(idx_mode) * 19 + static_cast<int>(hq_mode) * 7);
    std::normal_distribution<float> nd(0.0f, 0.8f);
    std::vector<float> h_k0[2], h_v0[2], h_k1[2], h_v1[2], h_q(static_cast<size_t>(Hq) * D);
    for (float& x : h_q) x = nd(rng);
    float *d_k0[2]{}, *d_v0[2]{}, *d_k1[2]{}, *d_v1[2]{}, *d_q = nullptr, *d_score = nullptr;
    float *d_sc1 = nullptr, *d_sc2 = nullptr, *d_o1 = nullptr, *d_o2 = nullptr;
    uint16_t *d_mk1 = nullptr, *d_mv1 = nullptr, *d_mk2 = nullptr, *d_mv2 = nullptr;

    check_cuda(cudaMalloc(&d_q, h_q.size() * sizeof(float)), "t18 dq");
    check_cuda(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice), "t18 h2d q");
    check_cuda(cudaMalloc(&d_score, static_cast<size_t>(Hq) * cfg.max_seq_len * 4 * sizeof(float)), "t18 dscore");
    check_cuda(cudaMalloc(&d_sc1, static_cast<size_t>(Hk) * cfg.max_blocks() * sizeof(float)), "t18 sc1");
    check_cuda(cudaMalloc(&d_sc2, static_cast<size_t>(Hk) * cfg.max_blocks() * sizeof(float)), "t18 sc2");
    check_cuda(cudaMalloc(&d_o1, h_q.size() * sizeof(float)), "t18 o1");
    check_cuda(cudaMalloc(&d_o2, h_q.size() * sizeof(float)), "t18 o2");
    check_cuda(cudaMalloc(&d_mk1, static_cast<size_t>(len1) * kv_stride * sizeof(uint16_t)), "t18 mk1");
    check_cuda(cudaMalloc(&d_mv1, static_cast<size_t>(len1) * kv_stride * sizeof(uint16_t)), "t18 mv1");
    check_cuda(cudaMalloc(&d_mk2, static_cast<size_t>(len1) * kv_stride * sizeof(uint16_t)), "t18 mk2");
    check_cuda(cudaMalloc(&d_mv2, static_cast<size_t>(len1) * kv_stride * sizeof(uint16_t)), "t18 mv2");

    for (int32_t l = 0; l < 2; ++l) {
        h_k0[l].resize(static_cast<size_t>(len0) * kv_stride);
        h_v0[l].resize(static_cast<size_t>(len0) * kv_stride);
        h_k1[l].resize(static_cast<size_t>(len1) * kv_stride);
        h_v1[l].resize(static_cast<size_t>(len1) * kv_stride);
        for (float& x : h_k0[l]) x = nd(rng);
        for (float& x : h_v0[l]) x = nd(rng);
        for (float& x : h_k1[l]) x = nd(rng);
        for (float& x : h_v1[l]) x = nd(rng);
        for (int32_t t = 0; t < B; ++t) {
            for (int32_t h = 0; h < Hk; ++h) {
                for (int32_t d = 0; d < D; ++d) {
                    const size_t idx = (static_cast<size_t>(10 * B + t) * Hk + h) * D + d;
                    h_k1[l][idx] = 4.0f * h_q[static_cast<size_t>(h * (Hq / Hk)) * D + d];
                    h_v1[l][idx] = (d % 2 == 0) ? 1.25f : -0.75f;
                }
            }
        }
        check_cuda(cudaMalloc(&d_k0[l], h_k0[l].size() * sizeof(float)), "t18 dk0");
        check_cuda(cudaMalloc(&d_v0[l], h_v0[l].size() * sizeof(float)), "t18 dv0");
        check_cuda(cudaMalloc(&d_k1[l], h_k1[l].size() * sizeof(float)), "t18 dk1");
        check_cuda(cudaMalloc(&d_v1[l], h_v1[l].size() * sizeof(float)), "t18 dv1");
        check_cuda(cudaMemcpy(d_k0[l], h_k0[l].data(), h_k0[l].size() * sizeof(float), cudaMemcpyHostToDevice), "t18 h2d k0");
        check_cuda(cudaMemcpy(d_v0[l], h_v0[l].data(), h_v0[l].size() * sizeof(float), cudaMemcpyHostToDevice), "t18 h2d v0");
        check_cuda(cudaMemcpy(d_k1[l], h_k1[l].data(), h_k1[l].size() * sizeof(float), cudaMemcpyHostToDevice), "t18 h2d k1");
        check_cuda(cudaMemcpy(d_v1[l], h_v1[l].data(), h_v1[l].size() * sizeof(float), cudaMemcpyHostToDevice), "t18 h2d v1");

        pools[0].append_prefill_chunk_f32(l, d_k0[l], d_v0[l], 0, len0);
        pools[1].append_prefill_chunk_f32(l, d_k1[l], d_v1[l], 0, len1);
    }

    std::vector<uint8_t> seq0_before[2], seq0_after[2];
    for (int32_t l = 0; l < 2; ++l) {
        seq0_before[l].resize(static_cast<size_t>(len0) * row_b);
        pools[0].export_rows_packed(l, 0, len0, seq0_before[l].data());
    }

    const float scale = 1.0f / std::sqrt(static_cast<float>(D));
    for (int32_t l = 0; l < 2; ++l) {
        std::vector<uint8_t> buf1(static_cast<size_t>(len1) * row_b);
        std::vector<uint8_t> buf2(static_cast<size_t>(len1) * row_b);
        pools[1].export_rows_packed(l, 0, len1, buf1.data());
        pools[2].import_rows_packed(l, buf1.data(), 0, len1);
        pools[2].export_rows_packed(l, 0, len1, buf2.data());
        expect_true(buf1 == buf2, "t18 seq1->seq2 packed round-trip 100% bit-identical");
        verify_page_table_invariants(pools[0], l, "t18_seq0");
        verify_page_table_invariants(pools[1], l, "t18_seq1");
        verify_page_table_invariants(pools[2], l, "t18_seq2");

        const int32_t flushed = (len1 / B) * B;
        pools[1].materialize_range_f16(l, 0, flushed, d_mk1, d_mv1);
        pools[2].materialize_range_f16(l, 0, flushed, d_mk2, d_mv2);
        pools[1].score_layer_f32(l, d_q, d_sc1);
        pools[2].score_layer_f32(l, d_q, d_sc2);
        attend(d_q, pools[1].hot_k(l), pools[1].hot_v(l), pools[1].effective_pos(len1 - 1), 1, d_score, 1, d_o1,
               D, Hq, Hk, scale, nullptr);
        attend(d_q, pools[2].hot_k(l), pools[2].hot_v(l), pools[1].effective_pos(len1 - 1), 1, d_score, 1, d_o2,
               D, Hq, Hk, scale, nullptr);
        check_cuda(cudaDeviceSynchronize(), "t18 pre-lookahead sync");

        std::vector<int32_t> g1_pre, c1_pre, g2_pre, c2_pre;
        pools[1].read_page_tables(l, g1_pre, c1_pre);
        pools[2].read_page_tables(l, g2_pre, c2_pre);
        expect_true(g1_pre == g2_pre && c1_pre == c2_pre, "t18 seq2 initial page tables match seq1 exactly");

        std::vector<uint16_t> k1(static_cast<size_t>(flushed) * kv_stride), v1(static_cast<size_t>(flushed) * kv_stride);
        std::vector<uint16_t> k2(static_cast<size_t>(flushed) * kv_stride), v2(static_cast<size_t>(flushed) * kv_stride);
        check_cuda(cudaMemcpy(k1.data(), d_mk1, k1.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost), "t18 k1");
        check_cuda(cudaMemcpy(v1.data(), d_mv1, v1.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost), "t18 v1");
        check_cuda(cudaMemcpy(k2.data(), d_mk2, k2.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost), "t18 k2");
        check_cuda(cudaMemcpy(v2.data(), d_mv2, v2.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost), "t18 v2");
        expect_true(k1 == k2 && v1 == v2, "t18 seq2 materialized K/V matches seq1 bit-for-bit");

        std::vector<float> sc1(static_cast<size_t>(Hk) * cfg.max_blocks()), sc2(static_cast<size_t>(Hk) * cfg.max_blocks());
        check_cuda(cudaMemcpy(sc1.data(), d_sc1, sc1.size() * sizeof(float), cudaMemcpyDeviceToHost), "t18 sc1");
        check_cuda(cudaMemcpy(sc2.data(), d_sc2, sc2.size() * sizeof(float), cudaMemcpyDeviceToHost), "t18 sc2");
        float max_sc_rel = 0.0f;
        const int32_t nb = (len1 + B - 1) / B;
        const int32_t elig_end = nb - cfg.local_blocks;
        for (int32_t h = 0; h < Hk; ++h) {
            int32_t best2 = -1;
            float best_s2 = -std::numeric_limits<float>::infinity();
            for (int32_t b = cfg.sink_blocks; b < elig_end; ++b) {
                const size_t bi = static_cast<size_t>(h) * cfg.max_blocks() + b;
                const float rel = std::fabs(sc1[bi] - sc2[bi]) / std::max(1.0f, std::fabs(sc1[bi]));
                max_sc_rel = std::max(max_sc_rel, rel);
                if (sc2[bi] > best_s2) { best_s2 = sc2[bi]; best2 = b; }
            }
            expect_true(best2 == 10, "t18 seq2 rebuilt index ranks planted needle block 10 #1");
        }
        const float sc_rel_tol = (hq_mode == BasinHostQuant::kWhtInt4) ? 0.25f : 0.02f;
        expect_true(max_sc_rel < sc_rel_tol, "t18 seq2 Quest/Sphere index scores match seq1 closely");

        std::vector<float> o1(h_q.size()), o2(h_q.size());
        check_cuda(cudaMemcpy(o1.data(), d_o1, o1.size() * sizeof(float), cudaMemcpyDeviceToHost), "t18 o1");
        check_cuda(cudaMemcpy(o2.data(), d_o2, o2.size() * sizeof(float), cudaMemcpyDeviceToHost), "t18 o2");
        float max_odiff = 0.0f;
        for (size_t i = 0; i < o1.size(); ++i) max_odiff = std::max(max_odiff, std::fabs(o1[i] - o2[i]));
        const float o_tol = (hq_mode == BasinHostQuant::kWhtInt4) ? 0.35f : 0.03f;
        expect_true(max_odiff < o_tol, "t18 seq2 attend() output matches seq1");

        pools[1].submit_lookahead_f32(l, d_q);
        pools[2].submit_lookahead_f32(l, d_q);
        pools[1].wait_layer_ready(l);
        pools[2].wait_layer_ready(l);
        check_cuda(cudaDeviceSynchronize(), "t18 post-lookahead sync");
        std::vector<int32_t> g1_post, c1_post, g2_post, c2_post;
        pools[1].read_page_tables(l, g1_post, c1_post);
        pools[2].read_page_tables(l, g2_post, c2_post);
        for (int32_t h = 0; h < Hk; ++h) {
            const int32_t s10 = c2_post[static_cast<size_t>(h) * cfg.max_blocks() + 10];
            const int32_t s11 = c2_post[static_cast<size_t>(h) * cfg.max_blocks() + 11];
            expect_true(s10 >= cfg.sink_blocks && s10 < cfg.local_slot_start(), "t18 seq2 lookahead admits needle block 10");
            expect_true(s11 >= cfg.sink_blocks && s11 < cfg.local_slot_start(), "t18 seq2 lookahead co-fetches block 11");
        }

        seq0_after[l].resize(static_cast<size_t>(len0) * row_b);
        pools[0].export_rows_packed(l, 0, len0, seq0_after[l].data());
        expect_true(seq0_before[l] == seq0_after[l] && pools[0].seq_len(l) == len0,
                    "t18 seq0 completely untouched by seq1->seq2 packed transfer");
    }

    std::vector<uint8_t> dummy(static_cast<size_t>(16) * row_b, 0u);
    pools[0].export_rows_packed(0, 0, 0, nullptr);
    pools[0].import_rows_packed(0, nullptr, 0, 0);
    expect_throws([&] { pools[0].export_rows_packed(0, 0, -1, dummy.data()); }, "t18 export count < 0 throws");
    expect_throws([&] { pools[0].import_rows_packed(0, dummy.data(), 0, -1); }, "t18 import count < 0 throws");
    expect_throws([&] { pools[0].export_rows_packed(0, 0, 4, nullptr); }, "t18 export nullptr throws");
    expect_throws([&] { pools[0].import_rows_packed(0, nullptr, 0, 4); }, "t18 import nullptr throws");
    expect_throws([&] { pools[0].export_rows_packed(0, -1, 4, dummy.data()); }, "t18 export first < 0 throws");
    expect_throws([&] { pools[0].export_rows_packed(0, len0 - 2, 4, dummy.data()); }, "t18 export past seq_len throws");
    expect_throws([&] { pools[0].import_rows_packed(0, dummy.data(), len0 + 1, 4); }, "t18 import gap (first > seq_len) throws");
    expect_throws([&] { pools[0].import_rows_packed(0, dummy.data(), -1, 4); }, "t18 import first < 0 throws");
    expect_throws([&] { pools[1].import_rows_packed(0, dummy.data(), cfg.max_seq_len - 2, 4); }, "t18 import past max_seq_len throws");

    cudaFree(d_mv2);
    cudaFree(d_mk2);
    cudaFree(d_mv1);
    cudaFree(d_mk1);
    cudaFree(d_o2);
    cudaFree(d_o1);
    cudaFree(d_sc2);
    cudaFree(d_sc1);
    cudaFree(d_score);
    cudaFree(d_q);

    // Also verify packed export/import composes with summary_first_layer (--basinkv-qsa trunk layer 0 has no summary index)
    {
        BasinKvConfig qcfg = cfg;
        qcfg.external_scores = true;
        qcfg.summary_first_layer = 1;
        BasinKvPool qsrc, qdst;
        qsrc.init(qcfg);
        qdst.init(qcfg);
        for (int32_t l = 0; l < 2; ++l) {
            qsrc.append_prefill_chunk_f32(l, d_k1[l], d_v1[l], 0, len1);
            std::vector<uint8_t> qb1(static_cast<size_t>(len1) * row_b);
            std::vector<uint8_t> qb2(static_cast<size_t>(len1) * row_b);
            qsrc.export_rows_packed(l, 0, len1, qb1.data());
            qdst.import_rows_packed(l, qb1.data(), 0, len1);
            qdst.export_rows_packed(l, 0, len1, qb2.data());
            expect_true(qb1 == qb2 && qdst.seq_len(l) == len1,
                        "packed round-trip with summary_first_layer=1 (summaryless layer 0 + summary layer 1)");
            verify_page_table_invariants(qdst, l, "t16_qsa_dst");
        }
    }

    for (int32_t l = 0; l < 2; ++l) {
        cudaFree(d_v1[l]);
        cudaFree(d_k1[l]);
        cudaFree(d_v0[l]);
        cudaFree(d_k0[l]);
    }
}

// ---- Test 17: copy_from after non-block-aligned import_rows_packed (UVA & non-UVA) ----
void test_packed_copy_from_after_import(BasinIndexMode idx_mode, BasinHostQuant hq_mode, bool disable_uva) {
    std::printf("Test 17: copy_from after non-block-aligned import_rows_packed (idx=%s, host=%s, uva=%s)...\n",
                basinkv_index_mode_name(idx_mode), basinkv_host_quant_name(hq_mode), disable_uva ? "off" : "on");
    BasinKvConfig cfg;
    cfg.n_layers = 2;
    cfg.n_head_q = 8;
    cfg.n_head_kv = 2;
    cfg.head_dim = 128;
    cfg.rope_dim = 64;
    cfg.block_size = 16;
    cfg.sink_blocks = 2;
    cfg.sparse_blocks = 10;
    cfg.local_blocks = 4; // W = 16 (256 resident)
    cfg.max_seq_len = 512;
    cfg.index_mode = idx_mode;
    cfg.host_quant = hq_mode;
    cfg.disable_uva = disable_uva;

    BasinKvPool pools[3];
    for (int s = 0; s < 3; ++s) pools[s].init(cfg);

    const int32_t Hk = cfg.n_head_kv, D = cfg.head_dim;
    const int32_t kv_stride = Hk * D;
    const size_t row_b = pools[0].packed_row_bytes();

    std::mt19937 rng(1901 + static_cast<int>(idx_mode) * 17 + static_cast<int>(hq_mode) * 7 + (disable_uva ? 1 : 0));
    std::normal_distribution<float> nd(0.0f, 0.85f);

    for (int32_t len : {201, 350}) {
        for (int s = 0; s < 3; ++s) pools[s].reset_all();
        std::vector<float> h_k[2], h_v[2];
        float *d_k[2]{}, *d_v[2]{};
        std::vector<uint8_t> src_buf[2], s1_buf[2], s2_buf[2], s2_after_reset[2];

        for (int32_t l = 0; l < 2; ++l) {
            h_k[l].resize(static_cast<size_t>(len) * kv_stride);
            h_v[l].resize(static_cast<size_t>(len) * kv_stride);
            for (float& x : h_k[l]) x = nd(rng);
            for (float& x : h_v[l]) x = nd(rng);
            check_cuda(cudaMalloc(&d_k[l], h_k[l].size() * sizeof(float)), "t19 dk");
            check_cuda(cudaMalloc(&d_v[l], h_v[l].size() * sizeof(float)), "t19 dv");
            check_cuda(cudaMemcpy(d_k[l], h_k[l].data(), h_k[l].size() * sizeof(float), cudaMemcpyHostToDevice), "t19 h2d k");
            check_cuda(cudaMemcpy(d_v[l], h_v[l].data(), h_v[l].size() * sizeof(float), cudaMemcpyHostToDevice), "t19 h2d v");

            pools[0].append_prefill_chunk_f32(l, d_k[l], d_v[l], 0, len);
            src_buf[l].resize(static_cast<size_t>(len) * row_b);
            pools[0].export_rows_packed(l, 0, len, src_buf[l].data());
            pools[1].import_rows_packed(l, src_buf[l].data(), 0, len);
        }

        pools[2].copy_from(pools[1]);

        for (int32_t l = 0; l < 2; ++l) {
            expect_true(pools[2].seq_len(l) == len, "t19 copy_from preserves imported non-aligned seq_len");
            verify_page_table_invariants(pools[2], l, "t19_dst");
            s1_buf[l].resize(static_cast<size_t>(len) * row_b);
            s2_buf[l].resize(static_cast<size_t>(len) * row_b);
            pools[1].export_rows_packed(l, 0, len, s1_buf[l].data());
            pools[2].export_rows_packed(l, 0, len, s2_buf[l].data());
            expect_true(s1_buf[l] == src_buf[l] && s2_buf[l] == s1_buf[l],
                        "t19 copy_from after non-aligned packed import is 100% bit-identical (including open tail)");
        }

        pools[1].reset_all();
        for (int32_t l = 0; l < 2; ++l) {
            s2_after_reset[l].resize(static_cast<size_t>(len) * row_b);
            pools[2].export_rows_packed(l, 0, len, s2_after_reset[l].data());
            expect_true(s2_after_reset[l] == src_buf[l], "t19 dst stays bit-identical after resetting src");
            cudaFree(d_v[l]);
            cudaFree(d_k[l]);
        }
    }
}

// ---- Test 18: Graph decode (device_state_dirty=true) directly followed by packed export/import ----
void test_packed_after_dirty_graph_decode(BasinIndexMode idx_mode, BasinHostQuant hq_mode) {
    std::printf("Test 18: Dirty graph decode -> direct export_rows_packed / import_rows_packed (idx=%s, host=%s)...\n",
                basinkv_index_mode_name(idx_mode), basinkv_host_quant_name(hq_mode));
    BasinKvConfig cfg;
    cfg.n_layers = 1;
    cfg.n_head_q = 8;
    cfg.n_head_kv = 2;
    cfg.head_dim = 128;
    cfg.rope_dim = 64;
    cfg.block_size = 16;
    cfg.sink_blocks = 2;
    cfg.sparse_blocks = 10;
    cfg.local_blocks = 4; // W = 16 (256 resident)
    cfg.max_seq_len = 512;
    cfg.transfer_cap = 4;
    cfg.index_mode = idx_mode;
    cfg.host_quant = hq_mode;

    BasinKvPool ref_pool, graph_pool;
    ref_pool.init(cfg);
    graph_pool.init(cfg);
    if (!graph_pool.is_using_uva()) {
        std::printf("  (UVA unavailable on this device; skipping dirty-graph packed check)\n");
        return;
    }

    const int32_t Hq = cfg.n_head_q, Hk = cfg.n_head_kv, D = cfg.head_dim;
    const int32_t kv_stride = Hk * D;
    const size_t row_b = graph_pool.packed_row_bytes();
    const int32_t prefill_n = 248;
    const int32_t steps1 = 25;
    const int32_t steps2 = 5;
    const int32_t total_n = prefill_n + steps1 + steps2;

    std::mt19937 rng(2001 + static_cast<int>(idx_mode) * 13 + static_cast<int>(hq_mode) * 5);
    std::normal_distribution<float> nd(0.0f, 0.8f);
    std::vector<float> h_k(static_cast<size_t>(total_n) * kv_stride);
    std::vector<float> h_v(static_cast<size_t>(total_n) * kv_stride);
    std::vector<float> h_q(static_cast<size_t>(Hq) * D);
    for (float& x : h_k) x = nd(rng);
    for (float& x : h_v) x = nd(rng);
    for (float& x : h_q) x = nd(rng);

    cudaStream_t st = nullptr;
    check_cuda(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking), "t20 stream");

    float *d_k = nullptr, *d_v = nullptr, *d_q = nullptr, *d_ck = nullptr, *d_cv = nullptr;
    long long* d_pos = nullptr;
    check_cuda(cudaMalloc(&d_k, h_k.size() * sizeof(float)), "t20 dk");
    check_cuda(cudaMalloc(&d_v, h_v.size() * sizeof(float)), "t20 dv");
    check_cuda(cudaMalloc(&d_q, h_q.size() * sizeof(float)), "t20 dq");
    check_cuda(cudaMalloc(&d_ck, static_cast<size_t>(kv_stride) * sizeof(float)), "t20 dck");
    check_cuda(cudaMalloc(&d_cv, static_cast<size_t>(kv_stride) * sizeof(float)), "t20 dcv");
    check_cuda(cudaMalloc(&d_pos, sizeof(long long)), "t20 dpos");
    check_cuda(cudaMemcpy(d_k, h_k.data(), h_k.size() * sizeof(float), cudaMemcpyHostToDevice), "t20 h2d k");
    check_cuda(cudaMemcpy(d_v, h_v.data(), h_v.size() * sizeof(float), cudaMemcpyHostToDevice), "t20 h2d v");
    check_cuda(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice), "t20 h2d q");

    ref_pool.append_prefill_chunk_f32(0, d_k, d_v, 0, prefill_n, st);
    graph_pool.append_prefill_chunk_f32(0, d_k, d_v, 0, prefill_n, st);
    check_cuda(cudaStreamSynchronize(st), "t20 prefill sync");

    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    graph_pool.join_all_pending(st);
    check_cuda(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal), "t20 begin capture");
    graph_pool.append_decode_token_graph_f32(0, d_ck, d_cv, d_pos, st);
    graph_pool.submit_lookahead_graph_f32(0, d_q, st);
    graph_pool.join_bg_in_capture(st);
    check_cuda(cudaStreamEndCapture(st, &graph), "t20 end capture");
    check_cuda(cudaGraphInstantiateWithFlags(&exec, graph, 0), "t20 instantiate");
    cudaGraphDestroy(graph);

    auto replay_steps = [&](int32_t begin_pos, int32_t n_steps, bool run_ref) {
        for (int32_t s = 0; s < n_steps; ++s) {
            const long long pos = begin_pos + s;
            const size_t off = static_cast<size_t>(pos) * kv_stride;
            if (run_ref) {
                ref_pool.append_decode_token_f32(0, d_k + off, d_v + off, static_cast<int32_t>(pos), st);
                ref_pool.submit_lookahead_f32(0, d_q, st);
            }
            check_cuda(cudaMemcpyAsync(d_pos, &pos, sizeof(long long), cudaMemcpyHostToDevice, st), "t20 pos");
            check_cuda(cudaMemcpyAsync(d_ck, d_k + off, static_cast<size_t>(kv_stride) * sizeof(float), cudaMemcpyDeviceToDevice, st), "t20 ck");
            check_cuda(cudaMemcpyAsync(d_cv, d_v + off, static_cast<size_t>(kv_stride) * sizeof(float), cudaMemcpyDeviceToDevice, st), "t20 cv");
            graph_pool.mark_device_state_dirty();
            check_cuda(cudaGraphLaunch(exec, st), "t20 launch");
        }
    };

    replay_steps(prefill_n, steps1, /*run_ref=*/true);

    const int32_t len1 = prefill_n + steps1;
    std::vector<uint8_t> buf_ref(static_cast<size_t>(len1) * row_b);
    std::vector<uint8_t> buf_graph(static_cast<size_t>(len1) * row_b);
    ref_pool.export_rows_packed(0, 0, len1, buf_ref.data(), st);
    graph_pool.export_rows_packed(0, 0, len1, buf_graph.data(), st);
    expect_true(graph_pool.seq_len(0) == len1, "t20 export_rows_packed auto-syncs dirty graph seq_len");
    expect_true(buf_graph == buf_ref, "t20 dirty graph export_rows_packed matches eager 100% bit-identically");

    replay_steps(len1, steps2, /*run_ref=*/false);
    graph_pool.import_rows_packed(0, buf_graph.data() + static_cast<size_t>(260) * row_b, 260, 13, st);
    expect_true(graph_pool.seq_len(0) == len1, "t20 import_rows_packed auto-syncs dirty graph and rolls back");
    verify_page_table_invariants(graph_pool, 0, "t20_after_dirty_import");

    std::vector<uint8_t> buf_after(static_cast<size_t>(len1) * row_b);
    graph_pool.export_rows_packed(0, 0, len1, buf_after.data(), st);
    expect_true(buf_after == buf_graph, "t20 re-export after dirty graph import_rows_packed is 100% bit-identical");

    cudaGraphExecDestroy(exec);
    cudaStreamDestroy(st);
    cudaFree(d_pos);
    cudaFree(d_cv);
    cudaFree(d_ck);
    cudaFree(d_q);
    cudaFree(d_v);
    cudaFree(d_k);
}

// ---- Test 19: Interleaved multi-pool CUDA graph replay isolation + batched dirty sync ----
void test_multipool_graph_replay_isolation(BasinIndexMode idx_mode, BasinHostQuant hq_mode) {
    std::printf("Test 19: Multi-pool graph replay isolation & batched dirty sync (idx=%s, host=%s)...\n",
                basinkv_index_mode_name(idx_mode), basinkv_host_quant_name(hq_mode));
    BasinKvConfig cfg;
    cfg.n_layers = 3;
    cfg.n_head_q = 8;
    cfg.n_head_kv = 2;
    cfg.head_dim = 64;
    cfg.rope_dim = 64;
    cfg.block_size = 16;
    cfg.sink_blocks = 2;
    cfg.sparse_blocks = 4;
    cfg.local_blocks = 4; // W = 10 -> 160 resident tokens
    cfg.max_seq_len = 512;
    cfg.transfer_cap = 2;
    cfg.index_mode = idx_mode;
    cfg.host_quant = hq_mode;

    BasinKvPool pool0, pool1, pool2, ref0, ref1;
    pool0.init(cfg);
    pool1.init(cfg);
    pool2.init(cfg);
    ref0.init(cfg);
    ref1.init(cfg);
    expect_true(pool0.is_using_uva() && pool1.is_using_uva(), "t19 pools use UVA");

    const int32_t L = cfg.n_layers;
    const int32_t Hq = cfg.n_head_q, Hk = cfg.n_head_kv, D = cfg.head_dim;
    const int32_t kv_stride = Hk * D;
    const int32_t q_stride = Hq * D;
    const int32_t prefill0 = 170; // already in sparse steady state (> 160)
    const int32_t prefill1 = 152; // crosses 160 resident boundary during graph replay
    const int32_t steps = 20;
    const int32_t total0 = prefill0 + steps + 1; // +1 eager decode token on layer 0
    const int32_t total1 = prefill1 + steps;

    std::mt19937 rng0(19001 + static_cast<int>(idx_mode) * 17 + static_cast<int>(hq_mode) * 7);
    std::mt19937 rng1(29003 + static_cast<int>(idx_mode) * 19 + static_cast<int>(hq_mode) * 11);
    std::normal_distribution<float> nd(0.0f, 0.8f);

    std::vector<float> h_k0(static_cast<size_t>(L) * total0 * kv_stride);
    std::vector<float> h_v0(static_cast<size_t>(L) * total0 * kv_stride);
    std::vector<float> h_q0(static_cast<size_t>(L) * q_stride);
    std::vector<float> h_k1(static_cast<size_t>(L) * total1 * kv_stride);
    std::vector<float> h_v1(static_cast<size_t>(L) * total1 * kv_stride);
    std::vector<float> h_q1(static_cast<size_t>(L) * q_stride);
    for (float& x : h_k0) x = nd(rng0);
    for (float& x : h_v0) x = nd(rng0);
    for (float& x : h_q0) x = nd(rng0);
    for (float& x : h_k1) x = nd(rng1);
    for (float& x : h_v1) x = nd(rng1);
    for (float& x : h_q1) x = nd(rng1);

    cudaStream_t st = nullptr;
    check_cuda(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking), "t19 stream");

    float *d_k0 = nullptr, *d_v0 = nullptr, *d_q0 = nullptr, *d_ck0 = nullptr, *d_cv0 = nullptr;
    float *d_k1 = nullptr, *d_v1 = nullptr, *d_q1 = nullptr, *d_ck1 = nullptr, *d_cv1 = nullptr;
    long long *d_pos0 = nullptr, *d_pos1 = nullptr;
    check_cuda(cudaMalloc(&d_k0, h_k0.size() * sizeof(float)), "t19 dk0");
    check_cuda(cudaMalloc(&d_v0, h_v0.size() * sizeof(float)), "t19 dv0");
    check_cuda(cudaMalloc(&d_q0, h_q0.size() * sizeof(float)), "t19 dq0");
    check_cuda(cudaMalloc(&d_ck0, static_cast<size_t>(L) * kv_stride * sizeof(float)), "t19 dck0");
    check_cuda(cudaMalloc(&d_cv0, static_cast<size_t>(L) * kv_stride * sizeof(float)), "t19 dcv0");
    check_cuda(cudaMalloc(&d_k1, h_k1.size() * sizeof(float)), "t19 dk1");
    check_cuda(cudaMalloc(&d_v1, h_v1.size() * sizeof(float)), "t19 dv1");
    check_cuda(cudaMalloc(&d_q1, h_q1.size() * sizeof(float)), "t19 dq1");
    check_cuda(cudaMalloc(&d_ck1, static_cast<size_t>(L) * kv_stride * sizeof(float)), "t19 dck1");
    check_cuda(cudaMalloc(&d_cv1, static_cast<size_t>(L) * kv_stride * sizeof(float)), "t19 dcv1");
    check_cuda(cudaMalloc(&d_pos0, sizeof(long long)), "t19 dpos0");
    check_cuda(cudaMalloc(&d_pos1, sizeof(long long)), "t19 dpos1");
    check_cuda(cudaMemcpy(d_k0, h_k0.data(), h_k0.size() * sizeof(float), cudaMemcpyHostToDevice), "t19 h2d k0");
    check_cuda(cudaMemcpy(d_v0, h_v0.data(), h_v0.size() * sizeof(float), cudaMemcpyHostToDevice), "t19 h2d v0");
    check_cuda(cudaMemcpy(d_q0, h_q0.data(), h_q0.size() * sizeof(float), cudaMemcpyHostToDevice), "t19 h2d q0");
    check_cuda(cudaMemcpy(d_k1, h_k1.data(), h_k1.size() * sizeof(float), cudaMemcpyHostToDevice), "t19 h2d k1");
    check_cuda(cudaMemcpy(d_v1, h_v1.data(), h_v1.size() * sizeof(float), cudaMemcpyHostToDevice), "t19 h2d v1");
    check_cuda(cudaMemcpy(d_q1, h_q1.data(), h_q1.size() * sizeof(float), cudaMemcpyHostToDevice), "t19 h2d q1");

    for (int32_t l = 0; l < L; ++l) {
        const size_t base0 = static_cast<size_t>(l) * total0 * kv_stride;
        const size_t base1 = static_cast<size_t>(l) * total1 * kv_stride;
        pool0.append_prefill_chunk_f32(l, d_k0 + base0, d_v0 + base0, 0, prefill0, st);
        ref0.append_prefill_chunk_f32(l, d_k0 + base0, d_v0 + base0, 0, prefill0, st);
        pool1.append_prefill_chunk_f32(l, d_k1 + base1, d_v1 + base1, 0, prefill1, st);
        ref1.append_prefill_chunk_f32(l, d_k1 + base1, d_v1 + base1, 0, prefill1, st);
    }
    check_cuda(cudaStreamSynchronize(st), "t19 prefill sync");

    // Capture one combined multi-pool graph interleaved across all layers (mirrors batched Engine::step())
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    pool0.join_all_pending(st);
    pool1.join_all_pending(st);
    check_cuda(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal), "t19 begin capture");
    for (int32_t l = 0; l < L; ++l) {
        const size_t c_off = static_cast<size_t>(l) * kv_stride;
        const size_t q_off = static_cast<size_t>(l) * q_stride;
        pool0.append_decode_token_graph_f32(l, d_ck0 + c_off, d_cv0 + c_off, d_pos0, st);
        pool0.submit_lookahead_graph_f32(l, d_q0 + q_off, st);
        pool1.append_decode_token_graph_f32(l, d_ck1 + c_off, d_cv1 + c_off, d_pos1, st);
        pool1.submit_lookahead_graph_f32(l, d_q1 + q_off, st);
    }
    pool0.join_bg_in_capture(st);
    pool1.join_bg_in_capture(st);
    check_cuda(cudaStreamEndCapture(st, &graph), "t19 end capture");
    check_cuda(cudaGraphInstantiateWithFlags(&exec, graph, 0), "t19 instantiate");
    cudaGraphDestroy(graph);

    for (int32_t s = 0; s < steps; ++s) {
        const long long pos0 = prefill0 + s;
        const long long pos1 = prefill1 + s;
        for (int32_t l = 0; l < L; ++l) {
            const size_t off0 = (static_cast<size_t>(l) * total0 + static_cast<size_t>(pos0)) * kv_stride;
            const size_t off1 = (static_cast<size_t>(l) * total1 + static_cast<size_t>(pos1)) * kv_stride;
            const size_t c_off = static_cast<size_t>(l) * kv_stride;
            const size_t q_off = static_cast<size_t>(l) * q_stride;
            ref0.append_decode_token_f32(l, d_k0 + off0, d_v0 + off0, static_cast<int32_t>(pos0), st);
            ref0.submit_lookahead_f32(l, d_q0 + q_off, st);
            ref1.append_decode_token_f32(l, d_k1 + off1, d_v1 + off1, static_cast<int32_t>(pos1), st);
            ref1.submit_lookahead_f32(l, d_q1 + q_off, st);
            check_cuda(cudaMemcpyAsync(d_ck0 + c_off, d_k0 + off0, static_cast<size_t>(kv_stride) * sizeof(float),
                                       cudaMemcpyDeviceToDevice, st), "t19 ck0");
            check_cuda(cudaMemcpyAsync(d_cv0 + c_off, d_v0 + off0, static_cast<size_t>(kv_stride) * sizeof(float),
                                       cudaMemcpyDeviceToDevice, st), "t19 cv0");
            check_cuda(cudaMemcpyAsync(d_ck1 + c_off, d_k1 + off1, static_cast<size_t>(kv_stride) * sizeof(float),
                                       cudaMemcpyDeviceToDevice, st), "t19 ck1");
            check_cuda(cudaMemcpyAsync(d_cv1 + c_off, d_v1 + off1, static_cast<size_t>(kv_stride) * sizeof(float),
                                       cudaMemcpyDeviceToDevice, st), "t19 cv1");
        }
        check_cuda(cudaMemcpyAsync(d_pos0, &pos0, sizeof(long long), cudaMemcpyHostToDevice, st), "t19 pos0");
        check_cuda(cudaMemcpyAsync(d_pos1, &pos1, sizeof(long long), cudaMemcpyHostToDevice, st), "t19 pos1");
        pool0.join_all_pending(st);
        pool1.join_all_pending(st);
        pool0.mark_device_state_dirty();
        pool1.mark_device_state_dirty();
        check_cuda(cudaGraphLaunch(exec, st), "t19 launch");
    }

    // Eager append on layer 0 of pool0 triggers batched dirty sync across ALL 3 layers in one shot!
    const int32_t extra_pos0 = prefill0 + steps;
    const size_t extra_off0 = static_cast<size_t>(extra_pos0) * kv_stride;
    pool0.append_decode_token_f32(0, d_k0 + extra_off0, d_v0 + extra_off0, extra_pos0, st);
    ref0.append_decode_token_f32(0, d_k0 + extra_off0, d_v0 + extra_off0, extra_pos0, st);
    expect_true(pool0.seq_len(0) == extra_pos0 + 1, "t19 pool0 layer 0 seq_len updated");
    expect_true(pool0.seq_len(1) == prefill0 + steps && pool0.seq_len(2) == prefill0 + steps,
                "t19 batched sync on layer 0 synced dirty layers 1..2 immediately");

    // copy_from while pool1 is STILL dirty (no manual sync_host_state!) uses single batched pre-sync
    pool2.copy_from(pool1, st);
    for (int32_t l = 0; l < L; ++l) {
        expect_true(pool1.seq_len(l) == total1, "t19 pool1 dirty copy_from synced seq_len");
        expect_true(pool2.seq_len(l) == total1, "t19 pool2 copied seq_len from dirty pool1");
    }

    pool0.join_all_pending(st);
    pool1.join_all_pending(st);
    pool2.join_all_pending(st);
    ref0.join_all_pending(st);
    ref1.join_all_pending(st);
    check_cuda(cudaStreamSynchronize(st), "t19 final sync");

    const size_t hot_elems = static_cast<size_t>(cfg.resident_tokens()) * Hk * D;
    const size_t row_b = pool0.packed_row_bytes();
    for (int32_t l = 0; l < L; ++l) {
        verify_page_table_invariants(pool0, l, "t19_pool0");
        verify_page_table_invariants(pool1, l, "t19_pool1");
        verify_page_table_invariants(pool2, l, "t19_pool2");

        std::vector<uint16_t> hk0(hot_elems), hrk0(hot_elems), hv0(hot_elems), hrv0(hot_elems);
        std::vector<uint16_t> hk1(hot_elems), hk2(hot_elems), hrk1(hot_elems);
        check_cuda(cudaMemcpy(hk0.data(), pool0.hot_k(l), hot_elems * sizeof(uint16_t), cudaMemcpyDeviceToHost), "t19 d2h hk0");
        check_cuda(cudaMemcpy(hrk0.data(), ref0.hot_k(l), hot_elems * sizeof(uint16_t), cudaMemcpyDeviceToHost), "t19 d2h hrk0");
        check_cuda(cudaMemcpy(hv0.data(), pool0.hot_v(l), hot_elems * sizeof(uint16_t), cudaMemcpyDeviceToHost), "t19 d2h hv0");
        check_cuda(cudaMemcpy(hrv0.data(), ref0.hot_v(l), hot_elems * sizeof(uint16_t), cudaMemcpyDeviceToHost), "t19 d2h hrv0");
        check_cuda(cudaMemcpy(hk1.data(), pool1.hot_k(l), hot_elems * sizeof(uint16_t), cudaMemcpyDeviceToHost), "t19 d2h hk1");
        check_cuda(cudaMemcpy(hk2.data(), pool2.hot_k(l), hot_elems * sizeof(uint16_t), cudaMemcpyDeviceToHost), "t19 d2h hk2");
        check_cuda(cudaMemcpy(hrk1.data(), ref1.hot_k(l), hot_elems * sizeof(uint16_t), cudaMemcpyDeviceToHost), "t19 d2h hrk1");
        expect_true(hk0 == hrk0 && hv0 == hrv0, "t19 pool0 hot slab matches eager ref0 bit-identically");
        expect_true(hk1 == hrk1 && hk2 == hrk1, "t19 pool1 and pool2 hot slabs match eager ref1 bit-identically");
        expect_true(hk0 != hk1, "t19 pool0 and pool1 remain isolated");

        const int32_t len0 = pool0.seq_len(l);
        std::vector<uint8_t> p0(static_cast<size_t>(len0) * row_b), pr0(static_cast<size_t>(len0) * row_b);
        pool0.export_rows_packed(l, 0, len0, p0.data(), st);
        ref0.export_rows_packed(l, 0, len0, pr0.data(), st);
        expect_true(p0 == pr0, "t19 pool0 packed rows match ref0 bit-identically");

        std::vector<uint8_t> p1(static_cast<size_t>(total1) * row_b), p2(static_cast<size_t>(total1) * row_b),
            pr1(static_cast<size_t>(total1) * row_b);
        pool1.export_rows_packed(l, 0, total1, p1.data(), st);
        pool2.export_rows_packed(l, 0, total1, p2.data(), st);
        ref1.export_rows_packed(l, 0, total1, pr1.data(), st);
        expect_true(p1 == pr1 && p2 == pr1, "t19 pool1 and pool2 packed rows match ref1 bit-identically");
    }

    cudaGraphExecDestroy(exec);
    cudaStreamDestroy(st);
    cudaFree(d_pos1);
    cudaFree(d_pos0);
    cudaFree(d_cv1);
    cudaFree(d_ck1);
    cudaFree(d_q1);
    cudaFree(d_v1);
    cudaFree(d_k1);
    cudaFree(d_cv0);
    cudaFree(d_ck0);
    cudaFree(d_q0);
    cudaFree(d_v0);
    cudaFree(d_k0);
}

// ---- Test 20: Scoped dirty marking & batched multi-layer readback + open-tail preservation ----
void test_scoped_dirty_sync_and_batched_readback() {
    std::printf("Test 20: Scoped dirty sync, batched multi-layer readback & open-tail preservation...\n");
    BasinKvConfig cfg;
    cfg.n_layers = 4;
    cfg.n_head_q = 8;
    cfg.n_head_kv = 2;
    cfg.head_dim = 64;
    cfg.rope_dim = 64;
    cfg.block_size = 16;
    cfg.sink_blocks = 2;
    cfg.sparse_blocks = 4;
    cfg.local_blocks = 4; // W = 10 -> 160 resident tokens
    cfg.max_seq_len = 512;
    cfg.transfer_cap = 2;
    cfg.index_mode = BasinIndexMode::kSphereInt4;
    cfg.host_quant = BasinHostQuant::kWhtInt4;

    BasinKvPool pool0, pool1, pool2, pool3, ref0;
    pool0.init(cfg);
    pool1.init(cfg);
    pool2.init(cfg);
    pool3.init(cfg);
    ref0.init(cfg);

    const int32_t L = cfg.n_layers;
    const int32_t Hq = cfg.n_head_q, Hk = cfg.n_head_kv, D = cfg.head_dim;
    const int32_t kv_stride = Hk * D;
    const int32_t q_stride = Hq * D;
    const int32_t pre0 = 170, pre1 = 165, pre2 = 185; // pre2 has 9-row unaligned open tail
    const int32_t steps = 12;
    const int32_t max_tok = 200;

    std::mt19937 rng(20261211);
    std::normal_distribution<float> nd(0.0f, 0.75f);
    std::vector<float> h_k0(static_cast<size_t>(L) * max_tok * kv_stride);
    std::vector<float> h_v0(static_cast<size_t>(L) * max_tok * kv_stride);
    std::vector<float> h_k1(static_cast<size_t>(L) * max_tok * kv_stride);
    std::vector<float> h_v1(static_cast<size_t>(L) * max_tok * kv_stride);
    std::vector<float> h_k2(static_cast<size_t>(L) * pre2 * kv_stride);
    std::vector<float> h_v2(static_cast<size_t>(L) * pre2 * kv_stride);
    std::vector<float> h_q(static_cast<size_t>(L) * q_stride);
    for (float& x : h_k0) x = nd(rng);
    for (float& x : h_v0) x = nd(rng);
    for (float& x : h_k1) x = nd(rng);
    for (float& x : h_v1) x = nd(rng);
    for (float& x : h_k2) x = nd(rng);
    for (float& x : h_v2) x = nd(rng);
    for (float& x : h_q) x = nd(rng);

    cudaStream_t st = nullptr;
    check_cuda(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking), "t20b stream");

    float *d_k0 = nullptr, *d_v0 = nullptr, *d_k1 = nullptr, *d_v1 = nullptr, *d_k2 = nullptr, *d_v2 = nullptr;
    float *d_q = nullptr, *d_ck0 = nullptr, *d_cv0 = nullptr, *d_ck1 = nullptr, *d_cv1 = nullptr;
    long long *d_pos0 = nullptr, *d_pos1 = nullptr;
    check_cuda(cudaMalloc(&d_k0, h_k0.size() * sizeof(float)), "t20b dk0");
    check_cuda(cudaMalloc(&d_v0, h_v0.size() * sizeof(float)), "t20b dv0");
    check_cuda(cudaMalloc(&d_k1, h_k1.size() * sizeof(float)), "t20b dk1");
    check_cuda(cudaMalloc(&d_v1, h_v1.size() * sizeof(float)), "t20b dv1");
    check_cuda(cudaMalloc(&d_k2, h_k2.size() * sizeof(float)), "t20b dk2");
    check_cuda(cudaMalloc(&d_v2, h_v2.size() * sizeof(float)), "t20b dv2");
    check_cuda(cudaMalloc(&d_q, h_q.size() * sizeof(float)), "t20b dq");
    check_cuda(cudaMalloc(&d_ck0, static_cast<size_t>(L) * kv_stride * sizeof(float)), "t20b dck0");
    check_cuda(cudaMalloc(&d_cv0, static_cast<size_t>(L) * kv_stride * sizeof(float)), "t20b dcv0");
    check_cuda(cudaMalloc(&d_ck1, static_cast<size_t>(L) * kv_stride * sizeof(float)), "t20b dck1");
    check_cuda(cudaMalloc(&d_cv1, static_cast<size_t>(L) * kv_stride * sizeof(float)), "t20b dcv1");
    check_cuda(cudaMalloc(&d_pos0, sizeof(long long)), "t20b dpos0");
    check_cuda(cudaMalloc(&d_pos1, sizeof(long long)), "t20b dpos1");
    check_cuda(cudaMemcpy(d_k0, h_k0.data(), h_k0.size() * sizeof(float), cudaMemcpyHostToDevice), "t20b h2d k0");
    check_cuda(cudaMemcpy(d_v0, h_v0.data(), h_v0.size() * sizeof(float), cudaMemcpyHostToDevice), "t20b h2d v0");
    check_cuda(cudaMemcpy(d_k1, h_k1.data(), h_k1.size() * sizeof(float), cudaMemcpyHostToDevice), "t20b h2d k1");
    check_cuda(cudaMemcpy(d_v1, h_v1.data(), h_v1.size() * sizeof(float), cudaMemcpyHostToDevice), "t20b h2d v1");
    check_cuda(cudaMemcpy(d_k2, h_k2.data(), h_k2.size() * sizeof(float), cudaMemcpyHostToDevice), "t20b h2d k2");
    check_cuda(cudaMemcpy(d_v2, h_v2.data(), h_v2.size() * sizeof(float), cudaMemcpyHostToDevice), "t20b h2d v2");
    check_cuda(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice), "t20b h2d q");

    for (int32_t l = 0; l < L; ++l) {
        const size_t base01 = static_cast<size_t>(l) * max_tok * kv_stride;
        const size_t base2 = static_cast<size_t>(l) * pre2 * kv_stride;
        pool0.append_prefill_chunk_f32(l, d_k0 + base01, d_v0 + base01, 0, pre0, st);
        ref0.append_prefill_chunk_f32(l, d_k0 + base01, d_v0 + base01, 0, pre0, st);
        pool1.append_prefill_chunk_f32(l, d_k1 + base01, d_v1 + base01, 0, pre1, st);
        pool2.append_prefill_chunk_f32(l, d_k2 + base2, d_v2 + base2, 0, pre2, st);
    }
    check_cuda(cudaStreamSynchronize(st), "t20b prefill sync");

    // Snapshot pool2 packed rows before graph replays (and import into pool3 to test unaligned open-tail preservation)
    const size_t row_b = pool2.packed_row_bytes();
    std::vector<std::vector<uint8_t>> snap2(static_cast<size_t>(L));
    for (int32_t l = 0; l < L; ++l) {
        snap2[static_cast<size_t>(l)].resize(static_cast<size_t>(pre2) * row_b);
        pool2.export_rows_packed(l, 0, pre2, snap2[static_cast<size_t>(l)].data(), st);
        pool3.import_rows_packed(l, snap2[static_cast<size_t>(l)].data(), 0, pre2, st);
    }

    // Capture a graph touching ONLY active pools {pool0, pool1} (pool2 is idle)
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    pool0.join_all_pending(st);
    pool1.join_all_pending(st);
    check_cuda(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal), "t20b begin capture");
    for (int32_t l = 0; l < L; ++l) {
        const size_t c_off = static_cast<size_t>(l) * kv_stride;
        const size_t q_off = static_cast<size_t>(l) * q_stride;
        pool0.append_decode_token_graph_f32(l, d_ck0 + c_off, d_cv0 + c_off, d_pos0, st);
        pool0.submit_lookahead_graph_f32(l, d_q + q_off, st);
        pool1.append_decode_token_graph_f32(l, d_ck1 + c_off, d_cv1 + c_off, d_pos1, st);
        pool1.submit_lookahead_graph_f32(l, d_q + q_off, st);
    }
    pool0.join_bg_in_capture(st);
    pool1.join_bg_in_capture(st);
    check_cuda(cudaStreamEndCapture(st, &graph), "t20b end capture");
    check_cuda(cudaGraphInstantiateWithFlags(&exec, graph, 0), "t20b instantiate");
    cudaGraphDestroy(graph);

    for (int32_t s = 0; s < steps; ++s) {
        const long long pos0 = pre0 + s;
        const long long pos1 = pre1 + s;
        for (int32_t l = 0; l < L; ++l) {
            const size_t off0 = (static_cast<size_t>(l) * max_tok + static_cast<size_t>(pos0)) * kv_stride;
            const size_t off1 = (static_cast<size_t>(l) * max_tok + static_cast<size_t>(pos1)) * kv_stride;
            const size_t c_off = static_cast<size_t>(l) * kv_stride;
            const size_t q_off = static_cast<size_t>(l) * q_stride;
            ref0.append_decode_token_f32(l, d_k0 + off0, d_v0 + off0, static_cast<int32_t>(pos0), st);
            ref0.submit_lookahead_f32(l, d_q + q_off, st);
            check_cuda(cudaMemcpyAsync(d_ck0 + c_off, d_k0 + off0, static_cast<size_t>(kv_stride) * sizeof(float),
                                       cudaMemcpyDeviceToDevice, st), "t20b ck0");
            check_cuda(cudaMemcpyAsync(d_cv0 + c_off, d_v0 + off0, static_cast<size_t>(kv_stride) * sizeof(float),
                                       cudaMemcpyDeviceToDevice, st), "t20b cv0");
            check_cuda(cudaMemcpyAsync(d_ck1 + c_off, d_k1 + off1, static_cast<size_t>(kv_stride) * sizeof(float),
                                       cudaMemcpyDeviceToDevice, st), "t20b ck1");
            check_cuda(cudaMemcpyAsync(d_cv1 + c_off, d_v1 + off1, static_cast<size_t>(kv_stride) * sizeof(float),
                                       cudaMemcpyDeviceToDevice, st), "t20b cv1");
        }
        check_cuda(cudaMemcpyAsync(d_pos0, &pos0, sizeof(long long), cudaMemcpyHostToDevice, st), "t20b pos0");
        check_cuda(cudaMemcpyAsync(d_pos1, &pos1, sizeof(long long), cudaMemcpyHostToDevice, st), "t20b pos1");
        // Scoped dirty marking: only active step pools {pool0, pool1} are marked dirty, NOT idle pool2
        pool0.join_all_pending(st);
        pool1.join_all_pending(st);
        pool0.mark_device_state_dirty();
        pool1.mark_device_state_dirty();
        check_cuda(cudaGraphLaunch(exec, st), "t20b launch");
    }

    // Idle pool2 remains clean with exact seq_len while pool0/pool1 still have pre-sync host mirrors
    for (int32_t l = 0; l < L; ++l) {
        expect_true(pool2.seq_len(l) == pre2, "t20b idle pool2 untouched and clean");
        expect_true(pool0.seq_len(l) == pre0, "t20b pool0 host mirror stale until batched sync");
        expect_true(pool1.seq_len(l) == pre1, "t20b pool1 host mirror stale until batched sync");
    }

    // 1. Batched sync_host_state on pool0 updates ALL 4 layers at once
    pool0.sync_host_state(st);
    for (int32_t l = 0; l < L; ++l) {
        expect_true(pool0.seq_len(l) == pre0 + steps, "t20b pool0 batched sync_host_state updated all layers");
        std::vector<uint8_t> g(static_cast<size_t>(pre0 + steps) * row_b),
            r(static_cast<size_t>(pre0 + steps) * row_b);
        pool0.export_rows_packed(l, 0, pre0 + steps, g.data(), st);
        ref0.export_rows_packed(l, 0, pre0 + steps, r.data(), st);
        expect_true(g == r, "t20b pool0 matches ref0 bit-identically across all layers");
    }

    // 2. Single-layer truncate on dirty pool1 auto-syncs ALL 4 layers in one batched readback
    pool1.truncate_layer(0, 170, st);
    expect_true(pool1.seq_len(0) == 170, "t20b pool1 layer 0 truncated to 170");
    for (int32_t l = 1; l < L; ++l) {
        expect_true(pool1.seq_len(l) == pre1 + steps, "t20b pool1 layers 1..3 auto-synced via batched readback");
        verify_page_table_invariants(pool1, l, "t20b_pool1_after_batched_sync");
    }
    verify_page_table_invariants(pool1, 0, "t20b_pool1_l0_truncated");

    // 3. Unaligned open-tail host_valid_rows is preserved across a dirty sync when seq_len did not change
    pool3.mark_device_state_dirty();
    pool3.sync_host_state(st);
    for (int32_t l = 0; l < L; ++l) {
        expect_true(pool3.seq_len(l) == pre2, "t20b pool3 seq_len preserved across dirty sync");
        std::vector<uint8_t> out2(static_cast<size_t>(pre2) * row_b), out3(static_cast<size_t>(pre2) * row_b);
        pool2.export_rows_packed(l, 0, pre2, out2.data(), st);
        pool3.export_rows_packed(l, 0, pre2, out3.data(), st);
        expect_true(out2 == snap2[static_cast<size_t>(l)], "t20b idle pool2 bit-identical after active pool replays");
        expect_true(out3 == snap2[static_cast<size_t>(l)], "t20b pool3 open-tail bit-identical after no-op dirty sync");
    }

    cudaGraphExecDestroy(exec);
    cudaStreamDestroy(st);
    cudaFree(d_pos1);
    cudaFree(d_pos0);
    cudaFree(d_cv1);
    cudaFree(d_ck1);
    cudaFree(d_cv0);
    cudaFree(d_ck0);
    cudaFree(d_q);
    cudaFree(d_v2);
    cudaFree(d_k2);
    cudaFree(d_v1);
    cudaFree(d_k1);
    cudaFree(d_v0);
    cudaFree(d_k0);
}

// ---- Test 21: Q8_0 GPU hot slab short-context parity vs dense store_q8 + attend ----
void test_q8_hot_short_context_parity() {
    std::printf("Test 21: Q8_0 GPU hot slab short-context parity vs dense store_q8 + attend...\n");
    for (int32_t D : {128, 256}) {
        BasinKvConfig f16_cfg;
        f16_cfg.n_layers = 1;
        f16_cfg.n_head_q = 16;
        f16_cfg.n_head_kv = 2;
        f16_cfg.head_dim = D;
        f16_cfg.rope_dim = 64;
        f16_cfg.block_size = 16;
        f16_cfg.sink_blocks = 2;
        f16_cfg.sparse_blocks = 10;
        f16_cfg.local_blocks = 4;
        f16_cfg.max_seq_len = 512;
        f16_cfg.index_mode = BasinIndexMode::kSphereInt4;
        f16_cfg.host_quant = BasinHostQuant::kWhtInt4;
        f16_cfg.hot_quant = BasinHotQuant::kF16;

        BasinKvConfig q8_cfg = f16_cfg;
        q8_cfg.hot_quant = BasinHotQuant::kQ8_0;

        BasinKvPool pool;
        pool.init(q8_cfg);

        expect_true(pool.hot_quant() == BasinHotQuant::kQ8_0, "t21 hot_quant() == kQ8_0");
        expect_true(pool.hot_k(0) == nullptr && pool.hot_v(0) == nullptr, "t21 FP16 hot_k/hot_v null in Q8_0 mode");
        expect_true(pool.hot_k_q8(0) != nullptr && pool.hot_v_q8(0) != nullptr &&
                        pool.hot_k_scale(0) != nullptr && pool.hot_v_scale(0) != nullptr,
                    "t21 Q8_0 hot codes/scales non-null");
        const BasinKvFootprint fp_f16 = basinkv_estimate_footprint(f16_cfg);
        const BasinKvFootprint fp_q8  = pool.footprint();
        expect_true(fp_q8.gpu_hot_kv_bytes * 32ULL == fp_f16.gpu_hot_kv_bytes * 17ULL,
                    "t21 Q8_0 hot slab VRAM is exact 17/32 (-46.875%) of FP16");

        const int32_t Hq = q8_cfg.n_head_q, Hk = q8_cfg.n_head_kv;
        const size_t kv_stride = static_cast<size_t>(Hk) * static_cast<size_t>(D);
        const size_t hq_stride = static_cast<size_t>(Hq) * static_cast<size_t>(D);
        const size_t sc_stride = kv_stride / 32u;
        const int32_t n_prefill = 160;
        const int32_t n_decode = 32;
        const int32_t total = n_prefill + n_decode;

        std::mt19937 rng(2600 + D);
        std::normal_distribution<float> nd(0.0f, 0.9f);
        std::vector<float> h_k(static_cast<size_t>(total) * kv_stride);
        std::vector<float> h_v(static_cast<size_t>(total) * kv_stride);
        std::vector<float> h_q(static_cast<size_t>(total) * hq_stride);
        for (float& x : h_k) x = nd(rng);
        for (float& x : h_v) x = nd(rng);
        for (float& x : h_q) x = nd(rng);

        float *d_k = nullptr, *d_v = nullptr, *d_q = nullptr, *d_score = nullptr;
        float *d_odb = nullptr, *d_odr = nullptr;
        int8_t *d_rk = nullptr, *d_rv = nullptr;
        uint16_t *d_rks = nullptr, *d_rvs = nullptr;
        check_cuda(cudaMalloc(&d_k, h_k.size() * sizeof(float)), "t21 dk");
        check_cuda(cudaMalloc(&d_v, h_v.size() * sizeof(float)), "t21 dv");
        check_cuda(cudaMalloc(&d_q, h_q.size() * sizeof(float)), "t21 dq");
        check_cuda(cudaMalloc(&d_score, static_cast<size_t>(Hq) * static_cast<size_t>(q8_cfg.max_seq_len) * sizeof(float)), "t21 score");
        check_cuda(cudaMalloc(&d_odb, hq_stride * sizeof(float)), "t21 odb");
        check_cuda(cudaMalloc(&d_odr, hq_stride * sizeof(float)), "t21 odr");
        check_cuda(cudaMalloc(&d_rk, static_cast<size_t>(total) * kv_stride * sizeof(int8_t)), "t21 rk");
        check_cuda(cudaMalloc(&d_rv, static_cast<size_t>(total) * kv_stride * sizeof(int8_t)), "t21 rv");
        check_cuda(cudaMalloc(&d_rks, static_cast<size_t>(total) * sc_stride * sizeof(uint16_t)), "t21 rks");
        check_cuda(cudaMalloc(&d_rvs, static_cast<size_t>(total) * sc_stride * sizeof(uint16_t)), "t21 rvs");
        check_cuda(cudaMemcpy(d_k, h_k.data(), h_k.size() * sizeof(float), cudaMemcpyHostToDevice), "t21 h2d k");
        check_cuda(cudaMemcpy(d_v, h_v.data(), h_v.size() * sizeof(float), cudaMemcpyHostToDevice), "t21 h2d v");
        check_cuda(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice), "t21 h2d q");

        const float scale = 1.0f / std::sqrt(static_cast<float>(D));
        const Kvq8 bkv_k{pool.hot_k_q8(0), pool.hot_k_scale(0), kv_stride};
        const Kvq8 bkv_v{pool.hot_v_q8(0), pool.hot_v_scale(0), kv_stride};
        const Kvq8 ref_k{d_rk, d_rks, kv_stride};
        const Kvq8 ref_v{d_rv, d_rvs, kv_stride};

        pool.append_prefill_chunk_f32(0, d_k, d_v, 0, n_prefill);
        store_q8(d_k, d_rk, d_rks, static_cast<int>(kv_stride), 0, n_prefill, nullptr);
        store_q8(d_v, d_rv, d_rvs, static_cast<int>(kv_stride), 0, n_prefill, nullptr);
        for (int32_t pos = n_prefill; pos < total; ++pos) {
            const size_t off = static_cast<size_t>(pos) * kv_stride;
            pool.append_decode_token_f32(0, d_k + off, d_v + off, pos);
            store_q8(d_k + off, d_rk, d_rks, static_cast<int>(kv_stride), pos, 1, nullptr);
            store_q8(d_v + off, d_rv, d_rvs, static_cast<int>(kv_stride), pos, 1, nullptr);
        }
        const float* dq_last = d_q + static_cast<size_t>(total - 1) * hq_stride;
        attend(dq_last, nullptr, nullptr, total - 1, 1, d_score, 1, d_odb, D, Hq, Hk, scale, nullptr,
               0, 0, false, nullptr, 0, 0, bkv_k, bkv_v);
        attend(dq_last, nullptr, nullptr, total - 1, 1, d_score, 1, d_odr, D, Hq, Hk, scale, nullptr,
               0, 0, false, nullptr, 0, 0, ref_k, ref_v);
        check_cuda(cudaDeviceSynchronize(), "t21 sync");

        std::vector<int8_t> bk(static_cast<size_t>(total) * kv_stride), rk(static_cast<size_t>(total) * kv_stride);
        std::vector<int8_t> bv(static_cast<size_t>(total) * kv_stride), rv(static_cast<size_t>(total) * kv_stride);
        std::vector<uint16_t> bks(static_cast<size_t>(total) * sc_stride), rks(static_cast<size_t>(total) * sc_stride);
        std::vector<uint16_t> bvs(static_cast<size_t>(total) * sc_stride), rvs(static_cast<size_t>(total) * sc_stride);
        check_cuda(cudaMemcpy(bk.data(), pool.hot_k_q8(0), bk.size(), cudaMemcpyDeviceToHost), "t21 d2h bk");
        check_cuda(cudaMemcpy(rk.data(), d_rk, rk.size(), cudaMemcpyDeviceToHost), "t21 d2h rk");
        check_cuda(cudaMemcpy(bv.data(), pool.hot_v_q8(0), bv.size(), cudaMemcpyDeviceToHost), "t21 d2h bv");
        check_cuda(cudaMemcpy(rv.data(), d_rv, rv.size(), cudaMemcpyDeviceToHost), "t21 d2h rv");
        check_cuda(cudaMemcpy(bks.data(), pool.hot_k_scale(0), bks.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost), "t21 d2h bks");
        check_cuda(cudaMemcpy(rks.data(), d_rks, rks.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost), "t21 d2h rks");
        check_cuda(cudaMemcpy(bvs.data(), pool.hot_v_scale(0), bvs.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost), "t21 d2h bvs");
        check_cuda(cudaMemcpy(rvs.data(), d_rvs, rvs.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost), "t21 d2h rvs");
        expect_true(bks == rks && bvs == rvs && bk == rk && bv == rv,
                    "t21 Q8_0 hot codes & scales bit-identical to dense store_q8");

        std::vector<float> odb(hq_stride), odr(hq_stride);
        check_cuda(cudaMemcpy(odb.data(), d_odb, odb.size() * sizeof(float), cudaMemcpyDeviceToHost), "t21 d2h odb");
        check_cuda(cudaMemcpy(odr.data(), d_odr, odr.size() * sizeof(float), cudaMemcpyDeviceToHost), "t21 d2h odr");
        float max_dec_diff = 0.0f;
        for (size_t i = 0; i < odb.size(); ++i) max_dec_diff = std::max(max_dec_diff, std::fabs(odb[i] - odr[i]));
        expect_true(max_dec_diff < 1e-5f, "t21 decode attend(Kvq8) matches dense store_q8");

        cudaFree(d_rvs);
        cudaFree(d_rks);
        cudaFree(d_rv);
        cudaFree(d_rk);
        cudaFree(d_odr);
        cudaFree(d_odb);
        cudaFree(d_score);
        cudaFree(d_q);
        cudaFree(d_v);
        cudaFree(d_k);
    }
}

// ---- Test 22: Q8_0 hot slab long-context, copy_from, pad_zeros_to, truncate, graph replay & FP16<->Q8_0 cross-load ----
void test_q8_hot_long_graph_copy_and_crossload(BasinIndexMode idx_mode, BasinHostQuant hq_mode, bool force_staged) {
    std::printf("Test 22: Q8_0 hot slab long-context + copy/pad/truncate + graph + FP16<->Q8_0 cross-load (idx=%s, host=%s, staged=%d)...\n",
                basinkv_index_mode_name(idx_mode), basinkv_host_quant_name(hq_mode), force_staged ? 1 : 0);
    BasinKvConfig q8_cfg;
    q8_cfg.n_layers = 2;
    q8_cfg.n_head_q = 8;
    q8_cfg.n_head_kv = 2;
    q8_cfg.head_dim = 256;
    q8_cfg.rope_dim = 64;
    q8_cfg.block_size = 16;
    q8_cfg.sink_blocks = 2;
    q8_cfg.sparse_blocks = 10;
    q8_cfg.local_blocks = 4; // 256 resident tokens
    q8_cfg.max_seq_len = 1024;
    q8_cfg.transfer_cap = 4;
    q8_cfg.index_mode = idx_mode;
    q8_cfg.host_quant = hq_mode;
    q8_cfg.hot_quant = BasinHotQuant::kQ8_0;
    q8_cfg.disable_uva = force_staged;

    BasinKvConfig f16_cfg = q8_cfg;
    f16_cfg.hot_quant = BasinHotQuant::kF16;

    BasinKvPool q8_pool, q8_eager, q8_copy, f16_pool;
    q8_pool.init(q8_cfg);
    q8_eager.init(q8_cfg);
    q8_copy.init(q8_cfg);
    f16_pool.init(f16_cfg);

    cudaStream_t st = nullptr;
    check_cuda(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking), "t22 stream");

    const int32_t Hq = q8_cfg.n_head_q, Hk = q8_cfg.n_head_kv, D = q8_cfg.head_dim, B = q8_cfg.block_size;
    const size_t kv_stride = static_cast<size_t>(Hk) * static_cast<size_t>(D);
    const size_t hq_stride = static_cast<size_t>(Hq) * static_cast<size_t>(D);
    const int32_t prefill_len = 400;   // 25 full blocks
    const int32_t prefill_open = 407;  // 25 full blocks + 7 open tail rows
    const int32_t dec_steps = 32;
    const int32_t total_len = prefill_open + dec_steps;
    const int32_t needle_blk = 6;
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));

    std::mt19937 rng(2707 + static_cast<int>(idx_mode) * 17 + static_cast<int>(hq_mode) * 7 + (force_staged ? 3 : 0));
    std::normal_distribution<float> nd(0.0f, 0.6f);
    std::vector<float> h_k[2], h_v[2], h_q[2];
    for (int32_t l = 0; l < 2; ++l) {
        h_q[l].resize(static_cast<size_t>(dec_steps + 1) * hq_stride);
        for (float& x : h_q[l]) x = nd(rng);
        h_k[l].resize(static_cast<size_t>(total_len) * kv_stride);
        h_v[l].resize(static_cast<size_t>(total_len) * kv_stride);
        for (float& x : h_k[l]) x = nd(rng);
        for (float& x : h_v[l]) x = nd(rng);
        for (int32_t t = 0; t < B; ++t) {
            for (int32_t h = 0; h < Hk; ++h) {
                for (int32_t d = 0; d < D; ++d) {
                    const size_t idx = (static_cast<size_t>(needle_blk * B + t) * Hk + h) * D + d;
                    h_k[l][idx] = 4.0f * h_q[l][static_cast<size_t>(h * (Hq / Hk)) * D + d];
                    h_v[l][idx] = (d % 2 == 0) ? 1.5f : -1.0f;
                }
            }
        }
    }

    float *d_k[2]{}, *d_v[2]{}, *d_q[2]{};
    float *d_ck[2]{}, *d_cv[2]{}, *d_cq[2]{};
    float *d_og[2]{}, *d_oe[2]{}, *d_of16 = nullptr, *d_sc = nullptr, *d_score = nullptr;
    uint16_t *d_mk0 = nullptr, *d_mv0 = nullptr, *d_mk1 = nullptr, *d_mv1 = nullptr;
    long long* d_pos = nullptr;
    for (int32_t l = 0; l < 2; ++l) {
        check_cuda(cudaMalloc(&d_q[l], h_q[l].size() * sizeof(float)), "t22 dq");
        check_cuda(cudaMemcpy(d_q[l], h_q[l].data(), h_q[l].size() * sizeof(float), cudaMemcpyHostToDevice), "t22 h2d q");
        check_cuda(cudaMalloc(&d_cq[l], hq_stride * sizeof(float)), "t22 dcq");
        check_cuda(cudaMalloc(&d_k[l], h_k[l].size() * sizeof(float)), "t22 dk");
        check_cuda(cudaMalloc(&d_v[l], h_v[l].size() * sizeof(float)), "t22 dv");
        check_cuda(cudaMemcpy(d_k[l], h_k[l].data(), h_k[l].size() * sizeof(float), cudaMemcpyHostToDevice), "t22 h2d k");
        check_cuda(cudaMemcpy(d_v[l], h_v[l].data(), h_v[l].size() * sizeof(float), cudaMemcpyHostToDevice), "t22 h2d v");
        check_cuda(cudaMalloc(&d_ck[l], kv_stride * sizeof(float)), "t22 dck");
        check_cuda(cudaMalloc(&d_cv[l], kv_stride * sizeof(float)), "t22 dcv");
        check_cuda(cudaMalloc(&d_og[l], hq_stride * sizeof(float)), "t22 dog");
        check_cuda(cudaMalloc(&d_oe[l], hq_stride * sizeof(float)), "t22 doe");
    }
    check_cuda(cudaMalloc(&d_pos, sizeof(long long)), "t22 dpos");
    check_cuda(cudaMalloc(&d_of16, hq_stride * sizeof(float)), "t22 dof16");
    check_cuda(cudaMalloc(&d_sc, static_cast<size_t>(Hk) * q8_cfg.max_blocks() * sizeof(float)), "t22 dsc");
    check_cuda(cudaMalloc(&d_score, static_cast<size_t>(Hq) * static_cast<size_t>(q8_cfg.max_seq_len) * sizeof(float)), "t22 score");
    check_cuda(cudaMalloc(&d_mk0, static_cast<size_t>(prefill_open) * kv_stride * sizeof(uint16_t)), "t22 mk0");
    check_cuda(cudaMalloc(&d_mv0, static_cast<size_t>(prefill_open) * kv_stride * sizeof(uint16_t)), "t22 mv0");
    check_cuda(cudaMalloc(&d_mk1, static_cast<size_t>(prefill_open) * kv_stride * sizeof(uint16_t)), "t22 mk1");
    check_cuda(cudaMalloc(&d_mv1, static_cast<size_t>(prefill_open) * kv_stride * sizeof(uint16_t)), "t22 mv1");

    // 1) Two-chunk prefill (199 + 208 = 407) across partial-block seal + resident boundary
    for (int32_t l = 0; l < 2; ++l) {
        q8_pool.append_prefill_chunk_f32(l, d_k[l], d_v[l], 0, 199, st);
        q8_pool.append_prefill_chunk_f32(l, d_k[l] + 199 * kv_stride, d_v[l] + 199 * kv_stride, 199, prefill_open - 199, st);
        q8_eager.append_prefill_chunk_f32(l, d_k[l], d_v[l], 0, 199, st);
        q8_eager.append_prefill_chunk_f32(l, d_k[l] + 199 * kv_stride, d_v[l] + 199 * kv_stride, 199, prefill_open - 199, st);
        f16_pool.append_prefill_chunk_f32(l, d_k[l], d_v[l], 0, 199, st);
        f16_pool.append_prefill_chunk_f32(l, d_k[l] + 199 * kv_stride, d_v[l] + 199 * kv_stride, 199, prefill_open - 199, st);
    }
    check_cuda(cudaStreamSynchronize(st), "t22 prefill sync");
    verify_page_table_invariants(q8_pool, 0, "t22_q8_prefill_l0");
    verify_page_table_invariants(q8_pool, 1, "t22_q8_prefill_l1");

    q8_pool.score_layer_f32(0, d_q[0], d_sc, st);
    for (int32_t l = 0; l < 2; ++l) {
        q8_pool.submit_lookahead_f32(l, d_q[l], st);
        q8_eager.submit_lookahead_f32(l, d_q[l], st);
        f16_pool.submit_lookahead_f32(l, d_q[l], st);
        q8_pool.wait_layer_ready(l, st);
        q8_eager.wait_layer_ready(l, st);
        f16_pool.wait_layer_ready(l, st);
    }
    check_cuda(cudaStreamSynchronize(st), "t22 prefill+lookahead sync");

    std::vector<float> sc_h(static_cast<size_t>(Hk) * q8_cfg.max_blocks());
    check_cuda(cudaMemcpy(sc_h.data(), d_sc, sc_h.size() * sizeof(float), cudaMemcpyDeviceToHost), "t22 d2h sc");
    std::vector<int32_t> g2c, c2g;
    q8_pool.read_page_tables(0, g2c, c2g, st);
    const int32_t M = q8_cfg.max_blocks();
    const int32_t elig_end = ((prefill_open + B - 1) / B) - q8_cfg.local_blocks;
    for (int32_t h = 0; h < Hk; ++h) {
        int32_t best_b = -1;
        float best_s = -std::numeric_limits<float>::infinity();
        for (int32_t b = q8_cfg.sink_blocks; b < elig_end; ++b) {
            const float s = sc_h[static_cast<size_t>(h) * M + b];
            if (s > best_s) { best_s = s; best_b = b; }
        }
        expect_true(best_b == needle_blk, "t22 Q8_0 hot slab ranks planted needle block #1");
        const int32_t s6 = c2g[static_cast<size_t>(h) * M + needle_blk];
        const int32_t s7 = c2g[static_cast<size_t>(h) * M + needle_blk + 1];
        expect_true(s6 >= q8_cfg.sink_blocks && s6 < q8_cfg.local_slot_start(), "t22 Q8_0 lookahead admits needle block 6");
        expect_true(s7 >= q8_cfg.sink_blocks && s7 < q8_cfg.local_slot_start(), "t22 Q8_0 lookahead co-fetches block 7");
    }

    // Compare long-context sparse attention Q8_0 hot slab vs FP16 hot slab -> cosine similarity > 0.999
    {
        const Kvq8 kq{q8_pool.hot_k_q8(0), q8_pool.hot_k_scale(0), kv_stride};
        const Kvq8 vq{q8_pool.hot_v_q8(0), q8_pool.hot_v_scale(0), kv_stride};
        const int64_t epos = q8_pool.effective_pos(prefill_open - 1);
        attend(d_q[0], nullptr, nullptr, epos, 1, d_score, 1, d_oe[0], D, Hq, Hk, scale, st, 0, 0, false, nullptr, 0, 0, kq, vq);
        attend(d_q[0], f16_pool.hot_k(0), f16_pool.hot_v(0), epos, 1, d_score, 1, d_of16, D, Hq, Hk, scale, st);
        check_cuda(cudaStreamSynchronize(st), "t22 q8 vs f16 attn sync");
        std::vector<float> oq(hq_stride), of(hq_stride);
        check_cuda(cudaMemcpy(oq.data(), d_oe[0], oq.size() * sizeof(float), cudaMemcpyDeviceToHost), "t22 d2h oq");
        check_cuda(cudaMemcpy(of.data(), d_of16, of.size() * sizeof(float), cudaMemcpyDeviceToHost), "t22 d2h of");
        double dot = 0.0, nq = 0.0, nf = 0.0;
        for (size_t i = 0; i < oq.size(); ++i) {
            dot += static_cast<double>(oq[i]) * static_cast<double>(of[i]);
            nq  += static_cast<double>(oq[i]) * static_cast<double>(oq[i]);
            nf  += static_cast<double>(of[i]) * static_cast<double>(of[i]);
        }
        const double cos_sim = dot / (std::sqrt(nq) * std::sqrt(nf));
        expect_true(cos_sim > 0.999, "t22 long-context sparse Q8_0 hot attention cosine similarity vs FP16 > 0.999");
    }

    // 2) copy_from (same hot_quant succeeds bit-identically; mismatched hot_quant throws), truncate_all, pad_zeros_to, reset_all
    q8_copy.copy_from(q8_pool, st);
    check_cuda(cudaStreamSynchronize(st), "t22 copy sync");
    expect_true(q8_copy.seq_len(0) == prefill_open && q8_copy.seq_len(1) == prefill_open,
                "t22 Q8_0 copy_from preserves seq_len across layers");
    verify_page_table_invariants(q8_copy, 0, "t22_q8_copy_l0");
    q8_pool.materialize_range_f16(0, 0, prefill_open, d_mk0, d_mv0, st);
    q8_copy.materialize_range_f16(0, 0, prefill_open, d_mk1, d_mv1, st);
    check_cuda(cudaStreamSynchronize(st), "t22 copy mat sync");
    std::vector<uint16_t> mk0(static_cast<size_t>(prefill_open) * kv_stride), mk1(static_cast<size_t>(prefill_open) * kv_stride);
    std::vector<uint16_t> mv0(static_cast<size_t>(prefill_open) * kv_stride), mv1(static_cast<size_t>(prefill_open) * kv_stride);
    check_cuda(cudaMemcpy(mk0.data(), d_mk0, mk0.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost), "t22 mk0");
    check_cuda(cudaMemcpy(mk1.data(), d_mk1, mk1.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost), "t22 mk1");
    check_cuda(cudaMemcpy(mv0.data(), d_mv0, mv0.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost), "t22 mv0");
    check_cuda(cudaMemcpy(mv1.data(), d_mv1, mv1.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost), "t22 mv1");
    expect_true(mk0 == mk1 && mv0 == mv1, "t22 Q8_0 copy_from reproduces bit-identical materialized KV");
    expect_throws([&] { f16_pool.copy_from(q8_pool, st); }, "t22 copy_from rejects mismatched hot_quant");

    // Truncate long -> mid-block (263) -> short (100), then pad_zeros_to across resident boundary (280), then reset_all
    q8_copy.truncate_all(263, st);
    check_cuda(cudaStreamSynchronize(st), "t22 trunc263 sync");
    expect_true(q8_copy.seq_len(0) == 263, "t22 Q8_0 truncate_all(263)");
    verify_page_table_invariants(q8_copy, 0, "t22_q8_trunc263");
    q8_copy.truncate_all(100, st);
    check_cuda(cudaStreamSynchronize(st), "t22 trunc100 sync");
    expect_true(q8_copy.seq_len(0) == 100, "t22 Q8_0 truncate_all(100)");
    verify_page_table_invariants(q8_copy, 0, "t22_q8_trunc100");
    q8_copy.pad_zeros_to(0, 280, st);
    check_cuda(cudaStreamSynchronize(st), "t22 pad280 sync");
    expect_true(q8_copy.seq_len(0) == 280, "t22 Q8_0 pad_zeros_to(280) across resident + block boundaries");
    verify_page_table_invariants(q8_copy, 0, "t22_q8_pad280");
    q8_copy.materialize_range_f16(0, 100, 180, d_mk1, d_mv1, st);
    check_cuda(cudaStreamSynchronize(st), "t22 pad mat sync");
    std::vector<uint16_t> pad_k(static_cast<size_t>(180) * kv_stride), pad_v(static_cast<size_t>(180) * kv_stride);
    check_cuda(cudaMemcpy(pad_k.data(), d_mk1, pad_k.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost), "t22 padk");
    check_cuda(cudaMemcpy(pad_v.data(), d_mv1, pad_v.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost), "t22 padv");
    bool pad_zero_ok = true;
    for (uint16_t h : pad_k) if ((h & 0x7FFFu) != 0u) pad_zero_ok = false;
    for (uint16_t h : pad_v) if ((h & 0x7FFFu) != 0u) pad_zero_ok = false;
    expect_true(pad_zero_ok, "t22 Q8_0 pad_zeros_to produces exact zero materialized rows");
    q8_copy.reset_all(st);
    expect_true(q8_copy.seq_len(0) == 0 && q8_copy.seq_len(1) == 0, "t22 Q8_0 reset_all clears seq_len");

    // 3) 32-step decode across 2 block boundaries (UVA graph replay vs eager; staged eager vs UVA eager)
    float max_step_diff = 0.0f;
    std::vector<float> og(hq_stride), oe(hq_stride);
    if (!force_staged && q8_pool.is_using_uva()) {
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        q8_pool.join_all_pending(st);
        check_cuda(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal), "t22 begin capture");
        for (int32_t l = 0; l < 2; ++l) {
            q8_pool.append_decode_token_graph_f32(l, d_ck[l], d_cv[l], d_pos, st);
            const Kvq8 kq{q8_pool.hot_k_q8(l), q8_pool.hot_k_scale(l), kv_stride};
            const Kvq8 vq{q8_pool.hot_v_q8(l), q8_pool.hot_v_scale(l), kv_stride};
            attend(d_cq[l], nullptr, nullptr, 0, 1, d_score, 1, d_og[l], D, Hq, Hk, scale, st, 0, 0, false,
                   q8_pool.d_eff_pos(l), q8_cfg.resident_tokens(), 0, kq, vq);
            q8_pool.submit_lookahead_graph_f32(l, d_cq[l], st);
        }
        q8_pool.join_bg_in_capture(st);
        check_cuda(cudaStreamEndCapture(st, &graph), "t22 end capture");
        check_cuda(cudaGraphInstantiateWithFlags(&exec, graph, 0), "t22 instantiate");
        cudaGraphDestroy(graph);

        for (int32_t step = 0; step < dec_steps; ++step) {
            const long long pos = prefill_open + step;
            const size_t kv_off = static_cast<size_t>(pos) * kv_stride;
            const size_t q_off = static_cast<size_t>(step + 1) * hq_stride;
            check_cuda(cudaMemcpyAsync(d_pos, &pos, sizeof(long long), cudaMemcpyHostToDevice, st), "t22 pos");
            for (int32_t l = 0; l < 2; ++l) {
                check_cuda(cudaMemcpyAsync(d_ck[l], d_k[l] + kv_off, kv_stride * sizeof(float), cudaMemcpyDeviceToDevice, st), "t22 ck");
                check_cuda(cudaMemcpyAsync(d_cv[l], d_v[l] + kv_off, kv_stride * sizeof(float), cudaMemcpyDeviceToDevice, st), "t22 cv");
                check_cuda(cudaMemcpyAsync(d_cq[l], d_q[l] + q_off, hq_stride * sizeof(float), cudaMemcpyDeviceToDevice, st), "t22 cq");
            }
            q8_pool.mark_device_state_dirty();
            check_cuda(cudaGraphLaunch(exec, st), "t22 graph launch");

            for (int32_t l = 0; l < 2; ++l) {
                q8_eager.append_decode_token_f32(l, d_k[l] + kv_off, d_v[l] + kv_off, static_cast<int32_t>(pos), st);
                const Kvq8 kq{q8_eager.hot_k_q8(l), q8_eager.hot_k_scale(l), kv_stride};
                const Kvq8 vq{q8_eager.hot_v_q8(l), q8_eager.hot_v_scale(l), kv_stride};
                attend(d_q[l] + q_off, nullptr, nullptr, q8_eager.effective_pos(pos), 1, d_score, 1, d_oe[l],
                       D, Hq, Hk, scale, st, 0, 0, false, nullptr, 0, 0, kq, vq);
                q8_eager.submit_lookahead_f32(l, d_q[l] + q_off, st);
            }
            check_cuda(cudaStreamSynchronize(st), "t22 step sync");
            for (int32_t l = 0; l < 2; ++l) {
                check_cuda(cudaMemcpy(og.data(), d_og[l], og.size() * sizeof(float), cudaMemcpyDeviceToHost), "t22 d2h og");
                check_cuda(cudaMemcpy(oe.data(), d_oe[l], oe.size() * sizeof(float), cudaMemcpyDeviceToHost), "t22 d2h oe");
                for (size_t i = 0; i < og.size(); ++i) max_step_diff = std::max(max_step_diff, std::fabs(og[i] - oe[i]));
            }
        }
        cudaGraphExecDestroy(exec);
        q8_pool.sync_host_state(st);
        expect_true(max_step_diff < 1e-4f, "t22 Q8_0 graph 32-step decode matches eager Q8_0");
        expect_true(q8_pool.seq_len(0) == total_len && q8_pool.seq_len(1) == total_len,
                    "t22 Q8_0 graph seq_len synced accurately");
        verify_page_table_invariants(q8_pool, 0, "t22_q8_graph_final_l0");

        // 3b) Also verify single captured graph crossing resident boundary (pos=240..287)
        BasinKvPool q8_cross_g, q8_cross_e;
        q8_cross_g.init(q8_cfg);
        q8_cross_e.init(q8_cfg);
        const int32_t pre240 = 240;
        const int32_t cross_steps = 48;
        q8_cross_g.append_prefill_chunk_f32(0, d_k[0], d_v[0], 0, pre240, st);
        q8_cross_e.append_prefill_chunk_f32(0, d_k[0], d_v[0], 0, pre240, st);
        check_cuda(cudaStreamSynchronize(st), "t22 cross pre240 sync");
        q8_cross_g.join_all_pending(st);
        cudaGraph_t cg = nullptr;
        cudaGraphExec_t cexec = nullptr;
        check_cuda(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal), "t22 cross begin");
        q8_cross_g.append_decode_token_graph_f32(0, d_ck[0], d_cv[0], d_pos, st);
        const Kvq8 ckq{q8_cross_g.hot_k_q8(0), q8_cross_g.hot_k_scale(0), kv_stride};
        const Kvq8 cvq{q8_cross_g.hot_v_q8(0), q8_cross_g.hot_v_scale(0), kv_stride};
        attend(d_cq[0], nullptr, nullptr, 0, 1, d_score, 1, d_og[0], D, Hq, Hk, scale, st, 0, 0, false,
               q8_cross_g.d_eff_pos(0), q8_cfg.resident_tokens(), 0, ckq, cvq);
        q8_cross_g.submit_lookahead_graph_f32(0, d_cq[0], st);
        q8_cross_g.join_bg_in_capture(st);
        check_cuda(cudaStreamEndCapture(st, &cg), "t22 cross end");
        check_cuda(cudaGraphInstantiateWithFlags(&cexec, cg, 0), "t22 cross inst");
        cudaGraphDestroy(cg);
        float max_cross_diff = 0.0f;
        for (int32_t step = 0; step < cross_steps; ++step) {
            const long long pos = pre240 + step;
            const size_t kv_off = static_cast<size_t>(pos) * kv_stride;
            const size_t q_off = static_cast<size_t>(step % dec_steps) * hq_stride;
            check_cuda(cudaMemcpyAsync(d_pos, &pos, sizeof(long long), cudaMemcpyHostToDevice, st), "t22 cpos");
            check_cuda(cudaMemcpyAsync(d_ck[0], d_k[0] + kv_off, kv_stride * sizeof(float), cudaMemcpyDeviceToDevice, st), "t22 cck");
            check_cuda(cudaMemcpyAsync(d_cv[0], d_v[0] + kv_off, kv_stride * sizeof(float), cudaMemcpyDeviceToDevice, st), "t22 ccv");
            check_cuda(cudaMemcpyAsync(d_cq[0], d_q[0] + q_off, hq_stride * sizeof(float), cudaMemcpyDeviceToDevice, st), "t22 ccq");
            q8_cross_g.mark_device_state_dirty();
            check_cuda(cudaGraphLaunch(cexec, st), "t22 claunch");

            q8_cross_e.append_decode_token_f32(0, d_k[0] + kv_off, d_v[0] + kv_off, static_cast<int32_t>(pos), st);
            const Kvq8 ekq{q8_cross_e.hot_k_q8(0), q8_cross_e.hot_k_scale(0), kv_stride};
            const Kvq8 evq{q8_cross_e.hot_v_q8(0), q8_cross_e.hot_v_scale(0), kv_stride};
            attend(d_q[0] + q_off, nullptr, nullptr, q8_cross_e.effective_pos(pos), 1, d_score, 1, d_oe[0],
                   D, Hq, Hk, scale, st, 0, 0, false, nullptr, 0, 0, ekq, evq);
            q8_cross_e.submit_lookahead_f32(0, d_q[0] + q_off, st);
            check_cuda(cudaStreamSynchronize(st), "t22 cross step sync");
            check_cuda(cudaMemcpy(og.data(), d_og[0], og.size() * sizeof(float), cudaMemcpyDeviceToHost), "t22 d2h cog");
            check_cuda(cudaMemcpy(oe.data(), d_oe[0], oe.size() * sizeof(float), cudaMemcpyDeviceToHost), "t22 d2h coe");
            for (size_t i = 0; i < og.size(); ++i) max_cross_diff = std::max(max_cross_diff, std::fabs(og[i] - oe[i]));
        }
        cudaGraphExecDestroy(cexec);
        q8_cross_g.sync_host_state(st);
        expect_true(max_cross_diff < 1e-4f, "t22 Q8_0 graph replay across resident (240->288) + block boundaries matches eager");
        verify_page_table_invariants(q8_cross_g, 0, "t22_q8_cross_final");
    } else if (force_staged) {
        expect_true(!q8_pool.is_using_uva(), "t22 force_staged disables UVA");
        for (int32_t step = 0; step < dec_steps; ++step) {
            const int64_t pos = prefill_open + step;
            const size_t kv_off = static_cast<size_t>(pos) * kv_stride;
            const size_t q_off = static_cast<size_t>(step + 1) * hq_stride;
            for (int32_t l = 0; l < 2; ++l) {
                q8_pool.append_decode_token_f32(l, d_k[l] + kv_off, d_v[l] + kv_off, static_cast<int32_t>(pos), st);
                const Kvq8 kq{q8_pool.hot_k_q8(l), q8_pool.hot_k_scale(l), kv_stride};
                const Kvq8 vq{q8_pool.hot_v_q8(l), q8_pool.hot_v_scale(l), kv_stride};
                attend(d_q[l] + q_off, nullptr, nullptr, q8_pool.effective_pos(pos), 1, d_score, 1, d_og[l],
                       D, Hq, Hk, scale, st, 0, 0, false, nullptr, 0, 0, kq, vq);
                q8_pool.submit_lookahead_f32(l, d_q[l] + q_off, st);

                q8_eager.append_decode_token_f32(l, d_k[l] + kv_off, d_v[l] + kv_off, static_cast<int32_t>(pos), st);
                const Kvq8 ekq{q8_eager.hot_k_q8(l), q8_eager.hot_k_scale(l), kv_stride};
                const Kvq8 evq{q8_eager.hot_v_q8(l), q8_eager.hot_v_scale(l), kv_stride};
                attend(d_q[l] + q_off, nullptr, nullptr, q8_eager.effective_pos(pos), 1, d_score, 1, d_oe[l],
                       D, Hq, Hk, scale, st, 0, 0, false, nullptr, 0, 0, ekq, evq);
                q8_eager.submit_lookahead_f32(l, d_q[l] + q_off, st);
            }
            check_cuda(cudaStreamSynchronize(st), "t22 staged step sync");
            for (int32_t l = 0; l < 2; ++l) {
                check_cuda(cudaMemcpy(og.data(), d_og[l], og.size() * sizeof(float), cudaMemcpyDeviceToHost), "t22 d2h og");
                check_cuda(cudaMemcpy(oe.data(), d_oe[l], oe.size() * sizeof(float), cudaMemcpyDeviceToHost), "t22 d2h oe");
                for (size_t i = 0; i < og.size(); ++i) max_step_diff = std::max(max_step_diff, std::fabs(og[i] - oe[i]));
            }
        }
        expect_true(max_step_diff < 1e-4f, "t22 Q8_0 staged-gather 32-step decode matches reference Q8_0");
    }

    // 4) Cross-load packed compatibility: FP16-hot -> Q8_0-hot and Q8_0-hot -> FP16-hot
    const size_t row_b = f16_pool.packed_row_bytes();
    expect_true(q8_pool.packed_row_bytes() == row_b, "t22 packed_row_bytes identical between FP16 and Q8_0 hot slabs");
    std::vector<uint8_t> f16_packed(static_cast<size_t>(prefill_open) * row_b);
    std::vector<uint8_t> q8_reexport(static_cast<size_t>(prefill_open) * row_b);
    f16_pool.export_rows_packed(0, 0, prefill_open, f16_packed.data(), st);
    q8_copy.import_rows_packed(0, f16_packed.data(), 0, prefill_open, st);
    q8_copy.export_rows_packed(0, 0, prefill_open, q8_reexport.data(), st);
    expect_true(std::memcmp(f16_packed.data(), q8_reexport.data(), static_cast<size_t>(prefill_len) * row_b) == 0,
                "t22 FP16-hot -> Q8_0-hot packed cross-load preserves flushed blocks [0..400) bit-identically");
    q8_copy.score_layer_f32(0, d_q[0], d_sc, st);
    check_cuda(cudaStreamSynchronize(st), "t22 crossload score sync");
    check_cuda(cudaMemcpy(sc_h.data(), d_sc, sc_h.size() * sizeof(float), cudaMemcpyDeviceToHost), "t22 crossload sc");
    for (int32_t h = 0; h < Hk; ++h) {
        int32_t best_b = -1;
        float best_s = -std::numeric_limits<float>::infinity();
        for (int32_t b = q8_cfg.sink_blocks; b < elig_end; ++b) {
            const float s = sc_h[static_cast<size_t>(h) * M + b];
            if (s > best_s) { best_s = s; best_b = b; }
        }
        expect_true(best_b == needle_blk, "t22 FP16->Q8_0 cross-loaded pool ranks needle #1");
    }

    std::vector<uint8_t> q8_src_packed(static_cast<size_t>(prefill_open) * row_b);
    std::vector<uint8_t> f16_reexport(static_cast<size_t>(prefill_open) * row_b);
    q8_pool.export_rows_packed(0, 0, prefill_open, q8_src_packed.data(), st);
    BasinKvPool f16_dst;
    f16_dst.init(f16_cfg);
    f16_dst.import_rows_packed(0, q8_src_packed.data(), 0, prefill_open, st);
    f16_dst.export_rows_packed(0, 0, prefill_open, f16_reexport.data(), st);
    expect_true(std::memcmp(q8_src_packed.data(), f16_reexport.data(), static_cast<size_t>(prefill_len) * row_b) == 0,
                "t22 Q8_0-hot -> FP16-hot packed cross-load preserves flushed blocks [0..400) bit-identically");

    cudaStreamDestroy(st);
    cudaFree(d_mv1);
    cudaFree(d_mk1);
    cudaFree(d_mv0);
    cudaFree(d_mk0);
    cudaFree(d_score);
    cudaFree(d_sc);
    cudaFree(d_of16);
    cudaFree(d_pos);
    for (int32_t l = 0; l < 2; ++l) {
        cudaFree(d_oe[l]);
        cudaFree(d_og[l]);
        cudaFree(d_cv[l]);
        cudaFree(d_ck[l]);
        cudaFree(d_v[l]);
        cudaFree(d_k[l]);
        cudaFree(d_cq[l]);
        cudaFree(d_q[l]);
    }
}

// ---- Test 23: Q8_0 hot slab with --basinkv-qsa (external_scores + summary_first_layer=1) ----
void test_q8_hot_qsa_external_scores(BasinIndexMode idx_mode, BasinHostQuant hq_mode) {
    std::printf("Test 23: Q8_0 hot slab + QSA external_scores & summary_first_layer=1 (idx=%s, host=%s)...\n",
                basinkv_index_mode_name(idx_mode), basinkv_host_quant_name(hq_mode));
    BasinKvConfig cfg;
    cfg.n_layers = 2;
    cfg.n_head_q = 8;
    cfg.n_head_kv = 2;
    cfg.head_dim = 256;
    cfg.rope_dim = 64;
    cfg.block_size = 16;
    cfg.sink_blocks = 2;
    cfg.sparse_blocks = 10;
    cfg.local_blocks = 4; // 256 resident tokens
    cfg.max_seq_len = 1024;
    cfg.transfer_cap = 4;
    cfg.index_mode = idx_mode;
    cfg.host_quant = hq_mode;
    cfg.hot_quant = BasinHotQuant::kQ8_0;
    cfg.external_scores = true;
    cfg.summary_first_layer = 1; // layer 0 skips summary index; layer 1 keeps summary index

    BasinKvPool pool;
    pool.init(cfg);
    expect_true(pool.external_scores_buffer(0) != nullptr, "t23 external_scores_buffer(0) non-null");

    cudaStream_t st = nullptr;
    check_cuda(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking), "t23 stream");

    const int32_t Hq = cfg.n_head_q, Hk = cfg.n_head_kv, D = cfg.head_dim;
    const size_t kv_stride = static_cast<size_t>(Hk) * static_cast<size_t>(D);
    const size_t hq_stride = static_cast<size_t>(Hq) * static_cast<size_t>(D);
    const int32_t prefill_n = 395;
    const int32_t dec_steps = 24;
    const int32_t total = prefill_n + dec_steps;
    const int32_t needle_blk = 7;

    std::mt19937 rng(2300 + static_cast<int>(idx_mode) * 11 + static_cast<int>(hq_mode));
    std::normal_distribution<float> nd(0.0f, 0.7f);
    std::vector<float> h_k(static_cast<size_t>(total) * kv_stride);
    std::vector<float> h_v(static_cast<size_t>(total) * kv_stride);
    std::vector<float> h_q(hq_stride);
    for (float& x : h_k) x = nd(rng);
    for (float& x : h_v) x = nd(rng);
    for (float& x : h_q) x = nd(rng);

    float *d_k = nullptr, *d_v = nullptr, *d_q = nullptr, *d_score = nullptr, *d_out = nullptr;
    check_cuda(cudaMalloc(&d_k, h_k.size() * sizeof(float)), "t23 dk");
    check_cuda(cudaMalloc(&d_v, h_v.size() * sizeof(float)), "t23 dv");
    check_cuda(cudaMalloc(&d_q, h_q.size() * sizeof(float)), "t23 dq");
    check_cuda(cudaMalloc(&d_score, static_cast<size_t>(Hq) * static_cast<size_t>(cfg.max_seq_len) * sizeof(float)), "t23 score");
    check_cuda(cudaMalloc(&d_out, hq_stride * sizeof(float)), "t23 out");
    check_cuda(cudaMemcpy(d_k, h_k.data(), h_k.size() * sizeof(float), cudaMemcpyHostToDevice), "t23 h2d k");
    check_cuda(cudaMemcpy(d_v, h_v.data(), h_v.size() * sizeof(float), cudaMemcpyHostToDevice), "t23 h2d v");
    check_cuda(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice), "t23 h2d q");

    for (int32_t l = 0; l < 2; ++l) pool.append_prefill_chunk_f32(l, d_k, d_v, 0, prefill_n, st);

    // Feed synthetic external scores for layer 0 peaking at needle_blk
    const int32_t M = cfg.max_blocks();
    std::vector<float> h_ext(static_cast<size_t>(Hk) * M, 0.1f);
    for (int32_t h = 0; h < Hk; ++h) h_ext[static_cast<size_t>(h) * M + needle_blk] = 100.0f;
    float* ext_buf = pool.external_scores_buffer(0);
    check_cuda(cudaMemcpyAsync(ext_buf, h_ext.data(), h_ext.size() * sizeof(float), cudaMemcpyHostToDevice, st), "t23 ext");
    pool.submit_select_from_scores(0, ext_buf, st, 4);
    pool.submit_lookahead_f32(1, d_q, st);
    pool.wait_layer_ready(0, st);
    pool.wait_layer_ready(1, st);
    check_cuda(cudaStreamSynchronize(st), "t23 sync1");

    std::vector<int32_t> g2c, c2g;
    pool.read_page_tables(0, g2c, c2g, st);
    for (int32_t h = 0; h < Hk; ++h) {
        const int32_t s = c2g[static_cast<size_t>(h) * M + needle_blk];
        expect_true(s >= cfg.sink_blocks && s < cfg.local_slot_start(),
                    "t23 Q8_0 QSA layer 0 admits externally scored needle block");
    }

    // Decode 24 steps across block boundaries on both layer 0 (no summary) and layer 1 (with summary)
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));
    for (int32_t step = 0; step < dec_steps; ++step) {
        const int32_t pos = prefill_n + step;
        const size_t off = static_cast<size_t>(pos) * kv_stride;
        for (int32_t l = 0; l < 2; ++l) {
            pool.append_decode_token_f32(l, d_k + off, d_v + off, pos, st);
            const Kvq8 kq{pool.hot_k_q8(l), pool.hot_k_scale(l), kv_stride};
            const Kvq8 vq{pool.hot_v_q8(l), pool.hot_v_scale(l), kv_stride};
            attend(d_q, nullptr, nullptr, pool.effective_pos(pos), 1, d_score, 1, d_out, D, Hq, Hk, scale, st,
                   0, 0, false, nullptr, 0, 0, kq, vq);
            if (l == 0) pool.submit_select_from_scores(0, ext_buf, st, 4);
            else pool.submit_lookahead_f32(1, d_q, st);
        }
    }
    check_cuda(cudaStreamSynchronize(st), "t23 dec sync");
    verify_page_table_invariants(pool, 0, "t23_l0_final");
    verify_page_table_invariants(pool, 1, "t23_l1_final");
    std::vector<float> out_h(hq_stride);
    check_cuda(cudaMemcpy(out_h.data(), d_out, out_h.size() * sizeof(float), cudaMemcpyDeviceToHost), "t23 d2h out");
    bool finite_ok = true;
    for (float v : out_h) if (!std::isfinite(v)) finite_ok = false;
    expect_true(finite_ok, "t23 Q8_0 QSA decode attention output finite");

    cudaStreamDestroy(st);
    cudaFree(d_out);
    cudaFree(d_score);
    cudaFree(d_q);
    cudaFree(d_v);
    cudaFree(d_k);
}

// ---- Test 24: seq_len_back anchor isolation (batch-MTP overlap across block & resident boundaries) ----
void test_seq_len_back_anchor_isolation(BasinIndexMode idx_mode, BasinHostQuant hq_mode, BasinHotQuant hot_mode) {
    std::printf("Test 24: seq_len_back anchor isolation (idx=%s, host=%s, hot=%s)...\n",
                basinkv_index_mode_name(idx_mode), basinkv_host_quant_name(hq_mode),
                basinkv_hot_quant_name(hot_mode));
    BasinKvConfig cfg;
    cfg.n_layers = 2;
    cfg.n_head_q = 8;
    cfg.n_head_kv = 2;
    cfg.head_dim = 256;
    cfg.rope_dim = 64;
    cfg.block_size = 16;
    cfg.sink_blocks = 2;
    cfg.sparse_blocks = 10;
    cfg.local_blocks = 4; // W=16, resident=256
    cfg.max_seq_len = 512;
    cfg.transfer_cap = 2;
    cfg.index_mode = idx_mode;
    cfg.host_quant = hq_mode;
    cfg.hot_quant = hot_mode;
    cfg.external_scores = true;

    const int32_t L = cfg.n_layers, Hq = cfg.n_head_q, Hk = cfg.n_head_kv, D = cfg.head_dim;
    const int32_t B = cfg.block_size, M = cfg.max_blocks(), W = cfg.resident_blocks();
    const size_t kv_stride = static_cast<size_t>(Hk) * static_cast<size_t>(D);
    const size_t hq_stride = static_cast<size_t>(Hq) * static_cast<size_t>(D);
    const int32_t prefill_n = 287; // 17*16 + 15: anchor t=0 at 287, speculative guess t=1 at 288 rotates block 14 out!
    const int32_t total_toks = 290;
    const int32_t rotated_blk = 14; // evicted from ring by pos=288; MUST be excluded when seq_len_back=1!
    const int32_t cold_needle_blk = 5;

    std::mt19937 rng(2400 + static_cast<int>(idx_mode) * 17 + static_cast<int>(hq_mode) * 7 + static_cast<int>(hot_mode));
    std::normal_distribution<float> nd(0.0f, 0.25f);
    std::vector<float> h_k(static_cast<size_t>(total_toks) * kv_stride);
    std::vector<float> h_v(static_cast<size_t>(total_toks) * kv_stride);
    std::vector<float> h_q(hq_stride, 0.0f);
    for (float& x : h_k) x = nd(rng);
    for (float& x : h_v) x = nd(rng);
    // Unit query direction + strong keys in rotated_blk (strongest!) and cold_needle_blk (second strongest).
    for (int32_t h = 0; h < Hq; ++h) h_q[static_cast<size_t>(h) * D + 0] = 4.0f;
    for (int32_t t = 0; t < B; ++t) {
        for (int32_t h = 0; h < Hk; ++h) {
            h_k[(static_cast<size_t>(rotated_blk * B + t) * Hk + h) * D + 0] = 12.0f;
            h_k[(static_cast<size_t>(cold_needle_blk * B + t) * Hk + h) * D + 0] = 6.0f;
        }
    }

    cudaStream_t st = nullptr;
    check_cuda(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking), "t24 stream");
    float *d_k = nullptr, *d_v = nullptr, *d_q = nullptr, *d_score = nullptr;
    float *d_out_ref = nullptr, *d_out_g = nullptr, *d_out_e = nullptr;
    long long *d_pos0 = nullptr, *d_pos1 = nullptr;
    check_cuda(cudaMalloc(&d_k, h_k.size() * sizeof(float)), "t24 dk");
    check_cuda(cudaMalloc(&d_v, h_v.size() * sizeof(float)), "t24 dv");
    check_cuda(cudaMalloc(&d_q, h_q.size() * sizeof(float)), "t24 dq");
    check_cuda(cudaMalloc(&d_score, static_cast<size_t>(Hq) * static_cast<size_t>(cfg.max_seq_len) * sizeof(float)), "t24 score");
    check_cuda(cudaMalloc(&d_out_ref, hq_stride * sizeof(float)), "t24 oref");
    check_cuda(cudaMalloc(&d_out_g, hq_stride * sizeof(float)), "t24 og");
    check_cuda(cudaMalloc(&d_out_e, hq_stride * sizeof(float)), "t24 oe");
    check_cuda(cudaMalloc(&d_pos0, sizeof(long long)), "t24 p0");
    check_cuda(cudaMalloc(&d_pos1, sizeof(long long)), "t24 p1");
    check_cuda(cudaMemcpy(d_k, h_k.data(), h_k.size() * sizeof(float), cudaMemcpyHostToDevice), "t24 h2d k");
    check_cuda(cudaMemcpy(d_v, h_v.data(), h_v.size() * sizeof(float), cudaMemcpyHostToDevice), "t24 h2d v");
    check_cuda(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice), "t24 h2d q");

    // Part A: Block boundary pos=287 (anchor) + pos=288 (rejected guess rotating block 14 out of ring).
    BasinKvPool ref, graph_pool, eager_pool;
    ref.init(cfg);
    graph_pool.init(cfg);
    eager_pool.init(cfg);
    for (int32_t l = 0; l < L; ++l) {
        ref.append_prefill_chunk_f32(l, d_k, d_v, 0, prefill_n, st);
        graph_pool.append_prefill_chunk_f32(l, d_k, d_v, 0, prefill_n, st);
        eager_pool.append_prefill_chunk_f32(l, d_k, d_v, 0, prefill_n, st);
    }
    check_cuda(cudaStreamSynchronize(st), "t24 prefill sync");

    const float scale = 1.0f / std::sqrt(static_cast<float>(D));
    const bool is_q8 = cfg.hot_is_q8();
    const long long p0 = prefill_n, p1 = prefill_n + 1;
    check_cuda(cudaMemcpyAsync(d_pos0, &p0, sizeof(long long), cudaMemcpyHostToDevice, st), "t24 p0 h2d");
    check_cuda(cudaMemcpyAsync(d_pos1, &p1, sizeof(long long), cudaMemcpyHostToDevice, st), "t24 p1 h2d");

    // Reference: anchor-only (pos=287) + lookahead(q_0)
    for (int32_t l = 0; l < L; ++l) {
        ref.append_decode_token_f32(l, d_k + static_cast<size_t>(p0) * kv_stride,
                                    d_v + static_cast<size_t>(p0) * kv_stride, static_cast<int32_t>(p0), st);
        ref.submit_lookahead_f32(l, d_q, st);
    }

    // Graph capture: attend t=0 & t=1 FIRST, then anchor-only lookahead with seq_len_back=1 and NO mid-layer join!
    if (graph_pool.is_using_uva()) {
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        graph_pool.join_all_pending(st);
        check_cuda(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal), "t24 begin capture");
        for (int32_t l = 0; l < L; ++l) {
            const Kvq8 kq = is_q8 ? Kvq8{graph_pool.hot_k_q8(l), graph_pool.hot_k_scale(l), kv_stride} : Kvq8{};
            const Kvq8 vq = is_q8 ? Kvq8{graph_pool.hot_v_q8(l), graph_pool.hot_v_scale(l), kv_stride} : Kvq8{};
            uint16_t* hk = is_q8 ? nullptr : graph_pool.hot_k(l);
            uint16_t* hv = is_q8 ? nullptr : graph_pool.hot_v(l);
            graph_pool.append_decode_token_graph_f32(l, d_k + static_cast<size_t>(p0) * kv_stride,
                                                     d_v + static_cast<size_t>(p0) * kv_stride, d_pos0, st);
            attend(d_q, hk, hv, p0, 1, d_score, 1, d_out_g, D, Hq, Hk, scale, st, 0, 0, false,
                   graph_pool.d_eff_pos(l), cfg.resident_tokens(), 0, kq, vq);
            graph_pool.append_decode_token_graph_f32(l, d_k + static_cast<size_t>(p1) * kv_stride,
                                                     d_v + static_cast<size_t>(p1) * kv_stride, d_pos1, st);
            attend(d_q, hk, hv, p1, 1, d_score, 1, d_out_g, D, Hq, Hk, scale, st, 0, 0, false,
                   graph_pool.d_eff_pos(l), cfg.resident_tokens(), 0, kq, vq);
            graph_pool.submit_lookahead_graph_f32(l, d_q, st, -1, /*seq_len_back=*/1);
        }
        graph_pool.join_bg_in_capture(st);
        check_cuda(cudaStreamEndCapture(st, &graph), "t24 end capture");
        check_cuda(cudaGraphInstantiateWithFlags(&exec, graph, 0), "t24 instantiate");
        cudaGraphDestroy(graph);
        graph_pool.mark_device_state_dirty();
        check_cuda(cudaGraphLaunch(exec, st), "t24 launch");
        cudaGraphExecDestroy(exec);
    }

    // Eager: append t=0 & t=1, then submit_lookahead_f32(..., seq_len_back=1)
    for (int32_t l = 0; l < L; ++l) {
        eager_pool.append_decode_token_f32(l, d_k + static_cast<size_t>(p0) * kv_stride,
                                           d_v + static_cast<size_t>(p0) * kv_stride, static_cast<int32_t>(p0), st);
        eager_pool.append_decode_token_f32(l, d_k + static_cast<size_t>(p1) * kv_stride,
                                           d_v + static_cast<size_t>(p1) * kv_stride, static_cast<int32_t>(p1), st);
        eager_pool.submit_lookahead_f32(l, d_q, st, -1, /*seq_len_back=*/1);
    }
    check_cuda(cudaStreamSynchronize(st), "t24 post-step sync");

    // Before rollback: verify rotated_blk (14) was NOT admitted into sparse slots despite highest key score!
    for (int32_t l = 0; l < L; ++l) {
        std::vector<int32_t> eg2c, ec2g, gg2c, gc2g;
        eager_pool.read_page_tables(l, eg2c, ec2g, st);
        if (graph_pool.is_using_uva()) graph_pool.read_page_tables(l, gg2c, gc2g, st);
        for (int32_t h = 0; h < Hk; ++h) {
            expect_true(ec2g[static_cast<size_t>(h) * M + rotated_blk] == -1,
                        "t24 eager seq_len_back=1 excludes rotated block 14");
            if (graph_pool.is_using_uva()) {
                expect_true(gc2g[static_cast<size_t>(h) * M + rotated_blk] == -1,
                            "t24 graph seq_len_back=1 excludes rotated block 14");
            }
        }
        // Rollback rejected guess t=1 -> truncate back to 288 and verify 100% parity with anchor-only ref!
        eager_pool.truncate_layer(l, prefill_n + 1, st);
        if (graph_pool.is_using_uva()) graph_pool.truncate_layer(l, prefill_n + 1, st);
    }
    check_cuda(cudaStreamSynchronize(st), "t24 rollback sync");

    std::vector<float> o_ref(hq_stride), o_g(hq_stride), o_e(hq_stride);
    for (int32_t l = 0; l < L; ++l) {
        std::vector<int32_t> rg2c, rc2g, eg2c, ec2g, gg2c, gc2g;
        ref.read_page_tables(l, rg2c, rc2g, st);
        eager_pool.read_page_tables(l, eg2c, ec2g, st);
        expect_true(eg2c == rg2c && ec2g == rc2g, "t24 eager rollback page tables match anchor-only ref");
        expect_true(eager_pool.read_admitted_count(l, st) == ref.read_admitted_count(l, st),
                    "t24 eager admitted_count matches anchor-only ref");
        if (graph_pool.is_using_uva()) {
            graph_pool.read_page_tables(l, gg2c, gc2g, st);
            expect_true(gg2c == rg2c && gc2g == rc2g, "t24 graph rollback page tables match anchor-only ref");
            expect_true(graph_pool.read_admitted_count(l, st) == ref.read_admitted_count(l, st),
                        "t24 graph admitted_count matches anchor-only ref");
        }
        // Next-step attention output over post-rollback hot slab must match ref!
        const int64_t epos = ref.effective_pos(p0);
        auto run_att = [&](BasinKvPool& p, float* dst) {
            const Kvq8 kq = is_q8 ? Kvq8{p.hot_k_q8(l), p.hot_k_scale(l), kv_stride} : Kvq8{};
            const Kvq8 vq = is_q8 ? Kvq8{p.hot_v_q8(l), p.hot_v_scale(l), kv_stride} : Kvq8{};
            attend(d_q, is_q8 ? nullptr : p.hot_k(l), is_q8 ? nullptr : p.hot_v(l), epos, 1, d_score, 1, dst,
                   D, Hq, Hk, scale, st, 0, 0, false, nullptr, 0, 0, kq, vq);
        };
        run_att(ref, d_out_ref);
        run_att(eager_pool, d_out_e);
        if (graph_pool.is_using_uva()) run_att(graph_pool, d_out_g);
        check_cuda(cudaStreamSynchronize(st), "t24 att sync");
        check_cuda(cudaMemcpy(o_ref.data(), d_out_ref, o_ref.size() * sizeof(float), cudaMemcpyDeviceToHost), "t24 oref");
        check_cuda(cudaMemcpy(o_e.data(), d_out_e, o_e.size() * sizeof(float), cudaMemcpyDeviceToHost), "t24 oe");
        // After a block-boundary rollback (289 -> 288), block 17 was reconstructed from host KV (INT8 / WHT-INT4)
        // whereas unrolled ref kept block 17 in raw hot precision: graph vs eager must match tightly (< 1e-5f),
        // and both stay close to ref (bounded solely by host-KV quant of block 17, with identical page tables).
        const float ref_tol = (hq_mode == BasinHostQuant::kWhtInt4) ? 0.15f : 0.05f;
        float max_e = 0.0f, max_g = 0.0f, max_ge = 0.0f;
        for (size_t k = 0; k < o_ref.size(); ++k) max_e = std::max(max_e, std::fabs(o_e[k] - o_ref[k]));
        expect_true(std::isfinite(max_e) && max_e < ref_tol,
                    "t24 eager post-rollback attention matches anchor-only ref within host-KV quant bound");
        if (graph_pool.is_using_uva()) {
            check_cuda(cudaMemcpy(o_g.data(), d_out_g, o_g.size() * sizeof(float), cudaMemcpyDeviceToHost), "t24 og");
            for (size_t k = 0; k < o_ref.size(); ++k) {
                max_g = std::max(max_g, std::fabs(o_g[k] - o_ref[k]));
                max_ge = std::max(max_ge, std::fabs(o_g[k] - o_e[k]));
            }
            expect_true(std::isfinite(max_g) && max_g < ref_tol,
                        "t24 graph post-rollback attention matches anchor-only ref within host-KV quant bound");
            expect_true(max_ge < 1e-5f, "t24 graph vs eager post-rollback attention exact parity");
        }
    }

    // Part B: Resident boundary pos=255 -> 256 (eff_seq_len == W*B == 256 -> must admit 0 blocks).
    {
        BasinKvPool rg, re;
        rg.init(cfg);
        re.init(cfg);
        const int32_t res_m1 = W * B - 1;
        rg.append_prefill_chunk_f32(0, d_k, d_v, 0, res_m1, st);
        re.append_prefill_chunk_f32(0, d_k, d_v, 0, res_m1, st);
        check_cuda(cudaStreamSynchronize(st), "t24b prefill sync");
        const long long rp0 = res_m1, rp1 = res_m1 + 1;
        check_cuda(cudaMemcpyAsync(d_pos0, &rp0, sizeof(long long), cudaMemcpyHostToDevice, st), "t24b p0");
        check_cuda(cudaMemcpyAsync(d_pos1, &rp1, sizeof(long long), cudaMemcpyHostToDevice, st), "t24b p1");
        re.append_decode_token_f32(0, d_k + static_cast<size_t>(rp0) * kv_stride,
                                   d_v + static_cast<size_t>(rp0) * kv_stride, static_cast<int32_t>(rp0), st);
        re.append_decode_token_f32(0, d_k + static_cast<size_t>(rp1) * kv_stride,
                                   d_v + static_cast<size_t>(rp1) * kv_stride, static_cast<int32_t>(rp1), st);
        re.submit_lookahead_f32(0, d_q, st, -1, /*seq_len_back=*/1);
        if (rg.is_using_uva()) {
            cudaGraph_t graph = nullptr;
            cudaGraphExec_t exec = nullptr;
            rg.join_all_pending(st);
            check_cuda(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal), "t24b begin");
            rg.append_decode_token_graph_f32(0, d_k + static_cast<size_t>(rp0) * kv_stride,
                                             d_v + static_cast<size_t>(rp0) * kv_stride, d_pos0, st);
            rg.append_decode_token_graph_f32(0, d_k + static_cast<size_t>(rp1) * kv_stride,
                                             d_v + static_cast<size_t>(rp1) * kv_stride, d_pos1, st);
            rg.submit_lookahead_graph_f32(0, d_q, st, -1, /*seq_len_back=*/1);
            rg.join_bg_in_capture(st);
            check_cuda(cudaStreamEndCapture(st, &graph), "t24b end");
            check_cuda(cudaGraphInstantiateWithFlags(&exec, graph, 0), "t24b inst");
            cudaGraphDestroy(graph);
            rg.mark_device_state_dirty();
            check_cuda(cudaGraphLaunch(exec, st), "t24b launch");
            cudaGraphExecDestroy(exec);
        }
        check_cuda(cudaStreamSynchronize(st), "t24b sync");
        expect_true(re.read_admitted_count(0, st) == 0, "t24b eager resident-1 boundary admits 0 blocks");
        if (rg.is_using_uva()) {
            expect_true(rg.read_admitted_count(0, st) == 0, "t24b graph resident-1 boundary admits 0 blocks");
        }
    }

    // Part C: submit_select_from_scores(..., seq_len_back=1) at block boundary excludes rotated block 14.
    {
        BasinKvPool qsa_pool;
        qsa_pool.init(cfg);
        qsa_pool.append_prefill_chunk_f32(0, d_k, d_v, 0, prefill_n, st);
        qsa_pool.append_decode_token_f32(0, d_k + static_cast<size_t>(p0) * kv_stride,
                                         d_v + static_cast<size_t>(p0) * kv_stride, static_cast<int32_t>(p0), st);
        qsa_pool.append_decode_token_f32(0, d_k + static_cast<size_t>(p1) * kv_stride,
                                         d_v + static_cast<size_t>(p1) * kv_stride, static_cast<int32_t>(p1), st);
        std::vector<float> h_ext(static_cast<size_t>(Hk) * M, 0.1f);
        for (int32_t h = 0; h < Hk; ++h) {
            h_ext[static_cast<size_t>(h) * M + rotated_blk] = 1000.0f;
            h_ext[static_cast<size_t>(h) * M + cold_needle_blk] = 50.0f;
        }
        float* ext_buf = qsa_pool.external_scores_buffer(0);
        check_cuda(cudaMemcpyAsync(ext_buf, h_ext.data(), h_ext.size() * sizeof(float), cudaMemcpyHostToDevice, st), "t24c ext");
        qsa_pool.submit_select_from_scores(0, ext_buf, st, 2, /*seq_len_back=*/1);
        qsa_pool.wait_layer_ready(0, st);
        check_cuda(cudaStreamSynchronize(st), "t24c sync");
        std::vector<int32_t> g2c, c2g;
        qsa_pool.read_page_tables(0, g2c, c2g, st);
        for (int32_t h = 0; h < Hk; ++h) {
            expect_true(c2g[static_cast<size_t>(h) * M + rotated_blk] == -1,
                        "t24c submit_select_from_scores seq_len_back=1 excludes rotated block 14");
            const int32_t cs = c2g[static_cast<size_t>(h) * M + cold_needle_blk];
            expect_true(cs >= cfg.sink_blocks && cs < cfg.local_slot_start(),
                        "t24c submit_select_from_scores seq_len_back=1 admits cold block 5");
        }
    }

    cudaStreamDestroy(st);
    cudaFree(d_pos1);
    cudaFree(d_pos0);
    cudaFree(d_out_e);
    cudaFree(d_out_g);
    cudaFree(d_out_ref);
    cudaFree(d_score);
    cudaFree(d_q);
    cudaFree(d_v);
    cudaFree(d_k);
}

void test_vram_bytes_lifecycle() {
    BasinKvConfig cfg;
    cfg.n_layers = 2;
    cfg.n_head_q = 4;
    cfg.n_head_kv = 2;
    cfg.head_dim = 64;
    cfg.rope_dim = 64;
    cfg.block_size = 16;
    cfg.sink_blocks = 2;
    cfg.sparse_blocks = 4;
    cfg.local_blocks = 2;
    cfg.max_seq_len = 256;
    cfg.index_mode = BasinIndexMode::kQuestInt8;
    cfg.host_quant = BasinHostQuant::kInt8;
    cfg.hot_quant = BasinHotQuant::kF16;

    BasinKvPool pool;
    expect_true(pool.vram_bytes() == 0u, "t_vram uninitialized pool reports 0");
    pool.init(cfg);
    const BasinKvFootprint fp = pool.footprint();
    expect_true(fp.gpu_total_bytes > 0u, "t_vram footprint gpu_total_bytes > 0");
    expect_true(pool.vram_bytes() == static_cast<uint64_t>(fp.gpu_total_bytes),
                "t_vram initialized pool matches footprint.gpu_total_bytes");
    pool.destroy();
    expect_true(pool.vram_bytes() == 0u, "t_vram destroyed pool reports 0");
}

}  // namespace

int main() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count < 1) {
        std::printf("poly_basinkv_test: no GPU available (skipping)\n");
        return 77;
    }
    cudaDeviceProp prop{};
    check_cuda(cudaGetDeviceProperties(&prop, 0), "getDeviceProperties");
    std::printf("poly_basinkv_test: running on GPU 0 (%s, CC %d.%d)\n", prop.name, prop.major, prop.minor);

    test_quest_index_and_scoring();
    test_sphere_index_and_scoring();
    test_topk_successor_eviction();
    test_short_context_bit_identical();
    test_long_context_gather(BasinIndexMode::kQuestInt8, BasinHostQuant::kInt8, false);
    test_long_context_gather(BasinIndexMode::kSphereInt4, BasinHostQuant::kWhtInt4, false);
    test_long_context_gather(BasinIndexMode::kQuestInt8, BasinHostQuant::kInt8, true);
    test_long_context_gather(BasinIndexMode::kSphereInt4, BasinHostQuant::kWhtInt4, true);
    test_cuda_graph_replay();
    test_truncate_materialize_export_import();
    test_cap_override_exceeds_transfer_cap();
    test_qsa_external_scores_async_multilayer();
    test_summary_index_skip();
    test_summary_index_skip_sphere();
    test_copy_from_multi_sequence();
    test_packed_roundtrip_and_zero_drift(BasinIndexMode::kQuestInt8, BasinHostQuant::kInt8, false);
    test_packed_roundtrip_and_zero_drift(BasinIndexMode::kQuestInt8, BasinHostQuant::kInt8, true);
    test_packed_roundtrip_and_zero_drift(BasinIndexMode::kSphereInt4, BasinHostQuant::kWhtInt4, false);
    test_packed_roundtrip_and_zero_drift(BasinIndexMode::kSphereInt4, BasinHostQuant::kWhtInt4, true);
    test_packed_roundtrip_and_zero_drift(BasinIndexMode::kQuestInt8, BasinHostQuant::kWhtInt4, false);
    test_packed_roundtrip_and_zero_drift(BasinIndexMode::kSphereInt4, BasinHostQuant::kInt8, false);
    test_packed_midblock_unaligned_and_rollback(BasinIndexMode::kQuestInt8, BasinHostQuant::kInt8, false);
    test_packed_midblock_unaligned_and_rollback(BasinIndexMode::kQuestInt8, BasinHostQuant::kInt8, true);
    test_packed_midblock_unaligned_and_rollback(BasinIndexMode::kSphereInt4, BasinHostQuant::kWhtInt4, false);
    test_packed_midblock_unaligned_and_rollback(BasinIndexMode::kSphereInt4, BasinHostQuant::kWhtInt4, true);
    test_packed_cpu_gpu_open_tail_parity();
    test_packed_multiseq_isolation_and_errors(BasinIndexMode::kQuestInt8, BasinHostQuant::kInt8);
    test_packed_multiseq_isolation_and_errors(BasinIndexMode::kSphereInt4, BasinHostQuant::kWhtInt4);
    test_packed_copy_from_after_import(BasinIndexMode::kQuestInt8, BasinHostQuant::kInt8, false);
    test_packed_copy_from_after_import(BasinIndexMode::kQuestInt8, BasinHostQuant::kInt8, true);
    test_packed_copy_from_after_import(BasinIndexMode::kSphereInt4, BasinHostQuant::kWhtInt4, false);
    test_packed_copy_from_after_import(BasinIndexMode::kSphereInt4, BasinHostQuant::kWhtInt4, true);
    test_packed_after_dirty_graph_decode(BasinIndexMode::kQuestInt8, BasinHostQuant::kInt8);
    test_packed_after_dirty_graph_decode(BasinIndexMode::kSphereInt4, BasinHostQuant::kWhtInt4);
    test_multipool_graph_replay_isolation(BasinIndexMode::kQuestInt8, BasinHostQuant::kInt8);
    test_multipool_graph_replay_isolation(BasinIndexMode::kSphereInt4, BasinHostQuant::kWhtInt4);
    test_scoped_dirty_sync_and_batched_readback();
    test_q8_hot_short_context_parity();
    test_q8_hot_long_graph_copy_and_crossload(BasinIndexMode::kQuestInt8, BasinHostQuant::kInt8, false);
    test_q8_hot_long_graph_copy_and_crossload(BasinIndexMode::kSphereInt4, BasinHostQuant::kWhtInt4, false);
    test_q8_hot_long_graph_copy_and_crossload(BasinIndexMode::kQuestInt8, BasinHostQuant::kInt8, true);
    test_q8_hot_long_graph_copy_and_crossload(BasinIndexMode::kSphereInt4, BasinHostQuant::kWhtInt4, true);
    test_q8_hot_qsa_external_scores(BasinIndexMode::kQuestInt8, BasinHostQuant::kInt8);
    test_q8_hot_qsa_external_scores(BasinIndexMode::kSphereInt4, BasinHostQuant::kWhtInt4);
    test_seq_len_back_anchor_isolation(BasinIndexMode::kQuestInt8, BasinHostQuant::kInt8, BasinHotQuant::kF16);
    test_seq_len_back_anchor_isolation(BasinIndexMode::kSphereInt4, BasinHostQuant::kWhtInt4, BasinHotQuant::kQ8_0);
    test_vram_bytes_lifecycle();

    if (g_failures > 0) {
        std::fprintf(stderr, "poly_basinkv_test: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("poly_basinkv_test: ALL PASSED\n");
    return 0;
}
