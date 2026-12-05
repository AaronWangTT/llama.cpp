// Standalone GPU fixture for qwen4.qsa_indexer (direct k-pool lightning indexer bypassing gather_pooled).
// Compares qwen4.qsa_indexer against stock ggml_get_rows(k_table, pool_cells) + ggml_lightning_indexer
// across decode vec (0-ULP bit-exact) and prefill WMMA tiles (FP16 dot-product tolerance), plus guards and --bench.
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-kperf.h"
#include "ggml-qwen4-qsa.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

struct test_cfg {
    const char * name;
    ggml_type    k_type;
    int64_t      n_head;
    int64_t      n_batch;
    int64_t      n_stream;
    int64_t      n_pool;
    int64_t      n_cells;
    bool         bit_exact;
    float        max_tol;
    bool         non_mono_cells;
    uint32_t     seed;
};

static ggml_backend_t open_hip(const char * search_dir, ggml_backend_dev_t * out_dev) {
    ggml_backend_load_all_from_path(search_dir);
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        const auto type = ggml_backend_dev_type(dev);
        if (type == GGML_BACKEND_DEVICE_TYPE_GPU || type == GGML_BACKEND_DEVICE_TYPE_IGPU) {
            if (out_dev) *out_dev = dev;
            return ggml_backend_dev_init(dev, nullptr);
        }
    }
    return nullptr;
}

static bool run_case(ggml_backend_t backend, ggml_backend_dev_t dev, const test_cfg & tc) {
    constexpr int64_t D = 128;
    // Simulate mem_idx storage [2*D, n_cells] where pooled view starts at offset ggml_row_size(k_type, D).
    const int64_t k_storage_ne0 = 2 * D;

    std::mt19937 rng(tc.seed);
    std::uniform_real_distribution<float> dist(-1.5f, 1.5f);
    std::uniform_real_distribution<float> wdist(0.05f, 0.25f);

    std::vector<float> q_host(D * tc.n_head * tc.n_batch * tc.n_stream);
    for (float & v : q_host) v = dist(rng);

    std::vector<float> k_f32(k_storage_ne0 * tc.n_cells);
    for (float & v : k_f32) v = dist(rng);

    std::vector<int32_t> cells_host(tc.n_pool);
    if (tc.non_mono_cells) {
        std::uniform_int_distribution<int32_t> cdist(0, int32_t(tc.n_cells - 1));
        for (int64_t p = 0; p < tc.n_pool; ++p) cells_host[p] = cdist(rng);
    } else {
        for (int64_t p = 0; p < tc.n_pool; ++p) {
            cells_host[p] = int32_t((p * 4 + 3) % tc.n_cells);
        }
    }

    std::vector<float> w_host(tc.n_head * tc.n_batch * tc.n_stream);
    for (float & v : w_host) v = wdist(rng);

    std::vector<ggml_fp16_t> m_host(tc.n_pool * tc.n_batch);
    for (int64_t t = 0; t < tc.n_batch; ++t) {
        for (int64_t p = 0; p < tc.n_pool; ++p) {
            const bool masked = (p > tc.n_pool - 16) && ((p + t) % 3 == 0);
            m_host[t * tc.n_pool + p] = ggml_fp32_to_fp16(masked ? -INFINITY : 0.0f);
        }
    }

    auto make_graph = [&](bool use_direct, ggml_context ** out_ctx, ggml_backend_buffer_t * out_buf,
                          ggml_cgraph ** out_gf, ggml_tensor ** out_dst) -> bool {
        ggml_init_params p = { ggml_tensor_overhead() * 64 + ggml_graph_overhead(), nullptr, true };
        ggml_context * ctx = ggml_init(p);

        ggml_tensor * q       = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, D, tc.n_head, tc.n_batch, tc.n_stream);
        ggml_tensor * k_store = ggml_new_tensor_2d(ctx, tc.k_type, k_storage_ne0, tc.n_cells);
        ggml_tensor * k_pool  = ggml_view_2d(ctx, k_store, D, tc.n_cells, k_store->nb[1], ggml_row_size(tc.k_type, D));
        ggml_tensor * cells   = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, tc.n_pool);
        ggml_tensor * w       = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, tc.n_head, tc.n_batch, 1, tc.n_stream);
        ggml_tensor * m       = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, tc.n_pool, tc.n_batch, 1, 1);

        ggml_tensor * dst = nullptr;
        if (use_direct) {
            dst = ggml_qwen4_try_qsa_indexer(ctx, q, k_pool, cells, w, m);
            if (!dst || !ggml_backend_dev_supports_op(dev, dst)) {
                fprintf(stderr, "FAIL %s: direct op refused!\n", tc.name);
                ggml_free(ctx);
                return false;
            }
        } else {
            ggml_tensor * gathered = ggml_get_rows(ctx, k_pool, cells);
            gathered = ggml_reshape_4d(ctx, gathered, D, 1, tc.n_pool, 1);
            if (tc.n_stream > 1) {
                gathered = ggml_repeat_4d(ctx, gathered, D, 1, tc.n_pool, tc.n_stream);
            }
            dst = ggml_lightning_indexer(ctx, q, gathered, w, m);
        }

        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, dst);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);

        // Quantize k_store on host and upload
        const size_t k_bytes = ggml_nbytes(k_store);
        std::vector<uint8_t> k_raw(k_bytes);
        if (tc.k_type == GGML_TYPE_F32) {
            std::memcpy(k_raw.data(), k_f32.data(), k_bytes);
        } else {
            const auto * traits = ggml_get_type_traits(tc.k_type);
            traits->from_float_ref(k_f32.data(), k_raw.data(), k_f32.size());
        }

        ggml_backend_tensor_set(q,       q_host.data(),     0, ggml_nbytes(q));
        ggml_backend_tensor_set(k_store, k_raw.data(),      0, k_bytes);
        ggml_backend_tensor_set(cells,   cells_host.data(), 0, ggml_nbytes(cells));
        ggml_backend_tensor_set(w,       w_host.data(),     0, ggml_nbytes(w));
        ggml_backend_tensor_set(m,       m_host.data(),     0, ggml_nbytes(m));

        *out_ctx = ctx;
        *out_buf = buf;
        *out_gf  = gf;
        *out_dst = dst;
        return true;
    };

    ggml_context * c0 = nullptr, * c1 = nullptr;
    ggml_backend_buffer_t b0 = nullptr, b1 = nullptr;
    ggml_cgraph * g0 = nullptr, * g1 = nullptr;
    ggml_tensor * d0 = nullptr, * d1 = nullptr;

    if (!make_graph(false, &c0, &b0, &g0, &d0)) return false;
    if (!make_graph(true,  &c1, &b1, &g1, &d1)) {
        ggml_backend_buffer_free(b0); ggml_free(c0);
        return false;
    }

    ggml_backend_graph_compute(backend, g0);
    ggml_backend_graph_compute(backend, g1);

    const size_t n = size_t(tc.n_pool) * tc.n_batch * tc.n_stream;
    std::vector<float> ref(n), got(n);
    ggml_backend_tensor_get(d0, ref.data(), 0, n * sizeof(float));
    ggml_backend_tensor_get(d1, got.data(), 0, n * sizeof(float));

    ggml_backend_buffer_free(b0); ggml_free(c0);
    ggml_backend_buffer_free(b1); ggml_free(c1);

    size_t bit_diffs = 0, inf_mismatch = 0;
    float max_abs = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        uint32_t u0, u1;
        std::memcpy(&u0, &ref[i], 4);
        std::memcpy(&u1, &got[i], 4);
        if (u0 != u1) ++bit_diffs;
        const bool i0 = std::isinf(ref[i]) || std::isnan(ref[i]);
        const bool i1 = std::isinf(got[i]) || std::isnan(got[i]);
        if (i0 != i1 || (i0 && (std::signbit(ref[i]) != std::signbit(got[i])))) {
            ++inf_mismatch;
        } else if (!i0) {
            max_abs = std::max(max_abs, std::fabs(ref[i] - got[i]));
        }
    }

    const bool ok = (inf_mismatch == 0) && (tc.bit_exact ? (bit_diffs == 0) : (max_abs <= tc.max_tol));
    printf("%s %-28s: bit_diffs=%-7zu inf_mis=%zu max_abs=%.3e (ref=%.5f got=%.5f)\n",
           ok ? "PASS" : "FAIL", tc.name, bit_diffs, inf_mismatch, max_abs, ref[0], got[0]);
    return ok;
}

static bool run_guards(ggml_backend_dev_t dev) {
    bool all_ok = true;
    auto check_refused = [&](const char * name, int64_t D, ggml_type kt, ggml_type mt, ggml_type ct) {
        ggml_init_params p = { ggml_tensor_overhead() * 16, nullptr, true };
        ggml_context * ctx = ggml_init(p);
        ggml_tensor * q     = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, D, 4, 8, 1);
        ggml_tensor * k     = ggml_new_tensor_2d(ctx, kt, D, 128);
        ggml_tensor * cells = ggml_new_tensor_1d(ctx, ct, 64);
        ggml_tensor * w     = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 4, 8, 1, 1);
        ggml_tensor * m     = ggml_new_tensor_4d(ctx, mt, 64, 8, 1, 1);
        ggml_tensor * cand  = ggml_qwen4_try_qsa_indexer(ctx, q, k, cells, w, m);
        const bool refused = (cand == nullptr) || !ggml_backend_dev_supports_op(dev, cand);
        printf("%s guard %-24s: %s\n", refused ? "PASS" : "FAIL", name, refused ? "refused cleanly" : "ACCEPTED UNEXPECTEDLY");
        ggml_free(ctx);
        all_ok &= refused;
    };
    check_refused("dim64",        64,  GGML_TYPE_Q8_0, GGML_TYPE_F16, GGML_TYPE_I32);
    check_refused("k_q4_0",       128, GGML_TYPE_Q4_0, GGML_TYPE_F16, GGML_TYPE_I32);
    check_refused("mask_f32",     128, GGML_TYPE_Q8_0, GGML_TYPE_F32, GGML_TYPE_I32);
    check_refused("cells_i64",    128, GGML_TYPE_Q8_0, GGML_TYPE_F16, GGML_TYPE_I64);
    check_refused("dim256",       256, GGML_TYPE_F16,  GGML_TYPE_F16, GGML_TYPE_I32);
    return all_ok;
}

static void run_bench(ggml_backend_t backend, ggml_backend_dev_t dev) {
    printf("\n=== LATENCY SCAN: Stock (gather_pooled + lightning_indexer) vs qwen4.qsa_indexer ===\n");
    printf("%8s %6s %5s | %9s %9s | %7s\n", "n_pool", "T", "K", "Stock(ms)", "Direct(ms)", "Speedup");
    struct bcfg { int64_t n_pool; int64_t T; ggml_type kt; };
    const bcfg cfgs[] = {
        {  8192,    1, GGML_TYPE_Q8_0 },
        {  8192,    4, GGML_TYPE_Q8_0 },
        {  8192,   16, GGML_TYPE_Q8_0 },
        {  8192,   64, GGML_TYPE_Q8_0 },
        {  8192, 1024, GGML_TYPE_Q8_0 },
        { 26240,    1, GGML_TYPE_Q8_0 },
        { 26240,    4, GGML_TYPE_Q8_0 },
        { 26240, 1024, GGML_TYPE_Q8_0 },
        { 50176,    1, GGML_TYPE_Q8_0 },
        { 50176,    4, GGML_TYPE_Q8_0 },
        { 50176,    1, GGML_TYPE_F16  },
        { 50176,    8, GGML_TYPE_Q8_0 },
        { 50176,   15, GGML_TYPE_Q8_0 },
        { 50176,   16, GGML_TYPE_Q8_0 },
        { 50176,   32, GGML_TYPE_Q8_0 },
        { 50176,   48, GGML_TYPE_Q8_0 },
        { 50176,   64, GGML_TYPE_Q8_0 },
        { 50176, 1024, GGML_TYPE_Q8_0 },
    };
    constexpr int64_t D = 128;
    for (const auto & bc : cfgs) {
        const int64_t n_cells = bc.n_pool * 4;
        std::vector<int32_t> cells_h(bc.n_pool);
        for (int64_t p = 0; p < bc.n_pool; ++p) cells_h[p] = int32_t(p * 4 + 3);
        std::vector<ggml_fp16_t> m_h(bc.n_pool * bc.T, ggml_fp32_to_fp16(0.0f));

        auto time_mode = [&](bool direct) -> double {
            ggml_init_params p = { ggml_tensor_overhead() * 32 + ggml_graph_overhead(), nullptr, true };
            ggml_context * ctx = ggml_init(p);
            ggml_tensor * q       = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, D, 4, bc.T, 1);
            ggml_tensor * k_store = ggml_new_tensor_2d(ctx, bc.kt, 2 * D, n_cells);
            ggml_tensor * k_pool  = ggml_view_2d(ctx, k_store, D, n_cells, k_store->nb[1], ggml_row_size(bc.kt, D));
            ggml_tensor * cells   = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, bc.n_pool);
            ggml_tensor * w       = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 4, bc.T, 1, 1);
            ggml_tensor * m       = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, bc.n_pool, bc.T, 1, 1);
            ggml_tensor * dst = direct
                ? ggml_qwen4_try_qsa_indexer(ctx, q, k_pool, cells, w, m)
                : ggml_lightning_indexer(ctx, q, ggml_reshape_3d(ctx, ggml_get_rows(ctx, k_pool, cells), D, 1, bc.n_pool), w, m);
            if (!dst || (direct && !ggml_backend_dev_supports_op(dev, dst))) {
                ggml_free(ctx);
                return -1.0;
            }
            ggml_cgraph * gf = ggml_new_graph(ctx);
            ggml_build_forward_expand(gf, dst);
            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
            ggml_backend_tensor_set(cells, cells_h.data(), 0, ggml_nbytes(cells));
            ggml_backend_tensor_set(m,     m_h.data(),     0, ggml_nbytes(m));

            // Warmup + timed runs
            for (int i = 0; i < 3; ++i) ggml_backend_graph_compute(backend, gf);
            ggml_backend_synchronize(backend);
            const int iters = (bc.T >= 512 && bc.n_pool >= 26240) ? 5 : 15;
            const auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < iters; ++i) ggml_backend_graph_compute(backend, gf);
            ggml_backend_synchronize(backend);
            const auto t1 = std::chrono::steady_clock::now();
            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
            return std::chrono::duration<double, std::milli>(t1 - t0).count() / iters;
        };

        const double ms0 = time_mode(false);
        const double ms1 = time_mode(true);
        printf("%8ld %6ld %5s | %9.3f %9.3f | %6.2fx\n",
               long(bc.n_pool), long(bc.T), ggml_type_name(bc.kt), ms0, ms1, ms0 / ms1);
        fflush(stdout);
    }
}

int main(int argc, char ** argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: hip-qsa-indexer BACKEND_DIR [--bench]\n");
        return 2;
    }
    const bool do_bench = (argc >= 3 && std::strcmp(argv[2], "--bench") == 0);
    ggml_backend_dev_t dev = nullptr;
    ggml_backend_t backend = open_hip(argv[1], &dev);
    if (!backend) {
        fprintf(stderr, "no ROCm/HIP GPU device found\n");
        return 2;
    }

    const test_cfg cases[] = {
        { "vec_q8_T1_8k_exact",      GGML_TYPE_Q8_0, 4,    1, 1,  8192,  32768, true,  0.0f,  false, 101 },
        { "vec_q8_T4_50k_exact",     GGML_TYPE_Q8_0, 4,    4, 1, 50176, 200704, true,  0.0f,  false, 102 },
        { "vec_f16_T1_50k_exact",    GGML_TYPE_F16,  4,    1, 1, 50176, 200704, true,  0.0f,  false, 103 },
        { "vec_bf16_T4_8k_exact",    GGML_TYPE_BF16, 4,    4, 1,  8192,  32768, true,  0.0f,  false, 104 },
        { "vec_f32_T7_4k_exact",     GGML_TYPE_F32,  4,    7, 1,  4096,  16384, true,  0.0f,  true,  105 },
        { "vec_q8_T15_1k_vs_tile",   GGML_TYPE_Q8_0, 4,   15, 1,  1024,   4096, false, 1e-2f, true,  106 },
        { "vec_q8_T4_s2_exact",      GGML_TYPE_Q8_0, 4,    4, 2,  2048,   8192, true,  0.0f,  false, 107 },
        { "wmma32_q8_T16_8k",        GGML_TYPE_Q8_0, 4,   16, 1,  8192,  32768, false, 3e-2f, false, 201 },
        { "wmma32_q8_T31_nonmult",   GGML_TYPE_Q8_0, 4,   31, 1,  1013,   4096, false, 3e-2f, true,  202 },
        { "wmma32_f16_T47_4k",       GGML_TYPE_F16,  4,   47, 1,  4096,  16384, false, 3e-2f, false, 203 },
        { "wmma64_q8_T48_8k",        GGML_TYPE_Q8_0, 4,   48, 1,  8192,  32768, false, 3e-2f, false, 301 },
        { "wmma64_q8_T96_50k",       GGML_TYPE_Q8_0, 4,   96, 1, 50176, 200704, false, 3e-2f, false, 302 },
        { "wmma64_f16_T64_8k",       GGML_TYPE_F16,  4,   64, 1,  8192,  32768, false, 3e-2f, true,  303 },
        { "wmma64_bf16_T65_nonmult", GGML_TYPE_BF16, 4,   65, 1,  2053,   8192, false, 3e-2f, true,  304 },
        { "wmma64_f32_T64_2k",       GGML_TYPE_F32,  4,   64, 1,  2048,   8192, false, 3e-2f, false, 305 },
        { "wmma64_q8_H16_T64",       GGML_TYPE_Q8_0, 16,  64, 1,  2048,   8192, false, 8e-2f, false, 306 },
        { "wmma64_q8_T48_s2",        GGML_TYPE_Q8_0, 4,   48, 2,  2048,   8192, false, 3e-2f, false, 307 },
    };

    ggml_kperf_set_model("qwen4exp");
    const bool wmma_on = ggml_kperf_on(GGML_KPERF_QWEN4_QSA_INDEXER_WMMA);

    bool ok = true;
    for (const auto & tc : cases) {
        if (tc.n_batch >= 8 && !wmma_on) {
            // Confirm lossy WMMA path is refused when GGML_QWEN4_INDEXER_WMMA is not enabled.
            ggml_init_params p = { ggml_tensor_overhead() * 16, nullptr, true };
            ggml_context * ctx = ggml_init(p);
            ggml_tensor * q     = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 128, tc.n_head, tc.n_batch, tc.n_stream);
            ggml_tensor * k     = ggml_new_tensor_2d(ctx, tc.k_type, 128, tc.n_cells);
            ggml_tensor * cells = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, tc.n_pool);
            ggml_tensor * w     = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, tc.n_head, tc.n_batch, 1, tc.n_stream);
            ggml_tensor * m     = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, tc.n_pool, tc.n_batch, 1, tc.n_stream);
            ggml_tensor * cand  = ggml_qwen4_try_qsa_indexer(ctx, q, k, cells, w, m);
            const bool refused  = (cand == nullptr) || !ggml_backend_dev_supports_op(dev, cand);
            printf("%s %-28s: %s (GGML_QWEN4_INDEXER_WMMA off)\n", refused ? "PASS" : "FAIL", tc.name, refused ? "refused cleanly" : "ACCEPTED UNEXPECTEDLY");
            ggml_free(ctx);
            ok &= refused;
            continue;
        }
        ok &= run_case(backend, dev, tc);
    }
    ok &= run_guards(dev);

    if (!ok) {
        fprintf(stderr, "SOME CASES FAILED\n");
        ggml_backend_free(backend);
        return 1;
    }
    printf("ALL 17 + 5 GUARD CASES PASSED\n");
    if (do_bench) {
        run_bench(backend, dev);
    }
    ggml_backend_free(backend);
    return 0;
}
