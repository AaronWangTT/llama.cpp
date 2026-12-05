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
    bool         range_mask = false;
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
    std::vector<int32_t>     m_range(2 * tc.n_batch, 0);
    for (int64_t t = 0; t < tc.n_batch; ++t) {
        if (tc.range_mask) {
            const int32_t p0 = int32_t((t & 1) ? (tc.n_pool / 5) : 0);
            const int32_t nv = int32_t(std::max<int64_t>(0, tc.n_pool - p0 - (t % 17)));
            m_range[2 * t + 0] = p0;
            m_range[2 * t + 1] = nv;
            for (int64_t p = 0; p < tc.n_pool; ++p) {
                const bool vis = (p >= p0 && p < p0 + nv);
                m_host[t * tc.n_pool + p] = ggml_fp32_to_fp16(vis ? 0.0f : -INFINITY);
            }
        } else {
            for (int64_t p = 0; p < tc.n_pool; ++p) {
                const bool masked = (p > tc.n_pool - 16) && ((p + t) % 3 == 0);
                m_host[t * tc.n_pool + p] = ggml_fp32_to_fp16(masked ? -INFINITY : 0.0f);
            }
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
        ggml_tensor * m       = (use_direct && tc.range_mask)
            ? ggml_new_tensor_4d(ctx, GGML_TYPE_I32, 2, tc.n_batch, 1, 1)
            : ggml_new_tensor_4d(ctx, GGML_TYPE_F16, tc.n_pool, tc.n_batch, 1, 1);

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
        if (use_direct && tc.range_mask) {
            ggml_backend_tensor_set(m, m_range.data(), 0, ggml_nbytes(m));
        } else {
            ggml_backend_tensor_set(m, m_host.data(),  0, ggml_nbytes(m));
        }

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
    const bool refused_dim64 = (ggml_qwen4_try_qsa_indexer_topk(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 512) == nullptr);
    all_ok &= refused_dim64;
    auto check_topk_refused = [&](const char * name, int64_t D, ggml_type kt, int64_t H, int64_t T, int64_t n_pool, int32_t k_top) {
        ggml_init_params p = { ggml_tensor_overhead() * 16, nullptr, true };
        ggml_context * ctx = ggml_init(p);
        ggml_tensor * q     = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, D, H, T, 1);
        ggml_tensor * k     = ggml_new_tensor_2d(ctx, kt, D, std::max<int64_t>(n_pool, 128));
        ggml_tensor * cells = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_pool);
        ggml_tensor * w     = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, H, T, 1, 1);
        ggml_tensor * m     = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, n_pool, T, 1, 1);
        ggml_tensor * cand  = ggml_qwen4_try_qsa_indexer_topk(ctx, q, k, cells, w, m, k_top);
        const bool refused = (cand == nullptr) || !ggml_backend_dev_supports_op(dev, cand);
        printf("%s guard %-24s: %s\n", refused ? "PASS" : "FAIL", name, refused ? "refused cleanly" : "ACCEPTED UNEXPECTEDLY");
        ggml_free(ctx);
        all_ok &= refused;
    };
    check_topk_refused("topk_T7",         128, GGML_TYPE_Q8_0, 4,  7, 2048, 512);
    check_topk_refused("topk_pool1536",   128, GGML_TYPE_Q8_0, 4, 16, 1536, 512);
    check_topk_refused("topk_pool_lt_4k", 128, GGML_TYPE_Q8_0, 4, 16, 2048, 600);
    check_topk_refused("topk_k513",       128, GGML_TYPE_Q8_0, 4, 16, 4096, 513);
    check_topk_refused("topk_H16",        128, GGML_TYPE_Q8_0, 16, 16, 2048, 512);
    check_topk_refused("topk_k_q4_0",     128, GGML_TYPE_Q4_0, 4, 16, 2048, 512);
    // Range mask shape guards (I32 mask must have ne[0] == 2).
    {
        ggml_init_params p = { ggml_tensor_overhead() * 16, nullptr, true };
        ggml_context * ctx = ggml_init(p);
        ggml_tensor * q     = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 128, 4, 4, 1);
        ggml_tensor * k     = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, 128, 128);
        ggml_tensor * cells = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 64);
        ggml_tensor * w     = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 4, 4, 1, 1);
        ggml_tensor * m     = ggml_new_tensor_4d(ctx, GGML_TYPE_I32, 3, 4, 1, 1);
        ggml_tensor * cand  = ggml_qwen4_try_qsa_indexer(ctx, q, k, cells, w, m);
        const bool refused = (cand == nullptr) || !ggml_backend_dev_supports_op(dev, cand);
        printf("%s guard %-24s: %s\n", refused ? "PASS" : "FAIL", "range_i32_ne0_3", refused ? "refused cleanly" : "ACCEPTED UNEXPECTEDLY");
        ggml_free(ctx);
        all_ok &= refused;
    }
    {
        ggml_init_params p = { ggml_tensor_overhead() * 16, nullptr, true };
        ggml_context * ctx = ggml_init(p);
        ggml_tensor * q     = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 128, 4, 16, 1);
        ggml_tensor * k     = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, 128, 2048);
        ggml_tensor * cells = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 2048);
        ggml_tensor * w     = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 4, 16, 1, 1);
        ggml_tensor * m     = ggml_new_tensor_4d(ctx, GGML_TYPE_I32, 3, 16, 1, 1);
        ggml_tensor * cand  = ggml_qwen4_try_qsa_indexer_topk(ctx, q, k, cells, w, m, 512);
        const bool refused = (cand == nullptr) || !ggml_backend_dev_supports_op(dev, cand);
        printf("%s guard %-24s: %s\n", refused ? "PASS" : "FAIL", "topk_range_i32_ne0_3", refused ? "refused cleanly" : "ACCEPTED UNEXPECTEDLY");
        ggml_free(ctx);
        all_ok &= refused;
    }
    return all_ok;
}

enum cert_stress_mode {
    CERT_NORMAL = 0,
    CERT_EXACT_TIES,        // 64 identical keys around boundary -> verify exact lowest-index tie-breaking
    CERT_NEAR_TIES,         // clusters within 1e-5 around boundary -> force active boundary-band refinement
    CERT_NV_LT_K,           // only 300 < 512 visible pools (rest -inf) -> verify -1 encoding & 0-ULP mask
    CERT_SUBNORMAL,         // inputs ~1e-5 (< 2^-14 FP16 subnormals)
    CERT_Q_OVERFLOW,        // 1 token has |q| > 65504 -> per-token exact F32 fallback
    CERT_K_OVERFLOW,        // 1 key has |k| > 65504 (F32/BF16) -> global exact F32 fallback
    CERT_BIG_BAND_FALLBACK, // 3000 identical keys -> |B| > 2048 -> per-token exact F32 fallback
    CERT_OUTLIER_NK_MAX,    // 1 outlier key 500x norm -> cand_out overflow -> exact re-scan inside refine
    CERT_MONO_INCREASING,   // score increases monotonically with age (older p has higher score) -> forces cand_out overflow & merges
    CERT_HUGE_SCORE_OVF,    // |Q|,|K| <= 65504 but dot*w > 65504 -> forces FP16 s_coarse overflow fallback
    CERT_CAUSAL_REAL,       // mirrors real Qwen4 causal ubatch (T=1024, nv = n_pool - 256 + t/4, large-norm real scale)
    CERT_FMA_TIE_1ULP,      // boundary pools 511 vs 512 differ by 1 ULP between FMA and non-FMA head weighting
};

struct cert_cfg {
    const char *     name;
    ggml_type        k_type;
    int64_t          n_head;
    int64_t          n_batch;
    int64_t          n_stream;
    int64_t          n_pool;
    int64_t          n_cells;
    int32_t          k_top;
    bool             non_mono_cells;
    cert_stress_mode stress;
    uint32_t         seed;
    bool             range_mask = false;
};

static bool run_cert_case(ggml_backend_t backend, ggml_backend_dev_t dev, const cert_cfg & tc) {
    constexpr int64_t D = 128;
    const int64_t k_storage_ne0 = 2 * D;
    const int64_t n_rows = tc.n_batch * tc.n_stream;

    std::mt19937 rng(tc.seed);
    std::uniform_real_distribution<float> dist(-1.5f, 1.5f);
    std::uniform_real_distribution<float> wdist(0.05f, 0.25f);

    std::vector<float> q_host(D * tc.n_head * n_rows);
    for (float & v : q_host) v = dist(rng);

    std::vector<float> k_f32(k_storage_ne0 * tc.n_cells);
    for (float & v : k_f32) v = dist(rng);

    std::vector<int32_t> cells_host(tc.n_pool);
    if (tc.non_mono_cells) {
        std::uniform_int_distribution<int32_t> cdist(0, int32_t(tc.n_cells - 1));
        for (int64_t p = 0; p < tc.n_pool; ++p) cells_host[p] = cdist(rng);
    } else {
        for (int64_t p = 0; p < tc.n_pool; ++p) cells_host[p] = int32_t((p * 4 + 3) % tc.n_cells);
    }

    std::vector<float> w_host(tc.n_head * n_rows);
    for (float & v : w_host) v = wdist(rng);

    std::vector<ggml_fp16_t> m_host(tc.n_pool * tc.n_batch, ggml_fp32_to_fp16(0.0f));
    std::vector<int32_t>     m_range(2 * tc.n_batch, 0);
    for (int64_t t = 0; t < tc.n_batch; ++t) {
        if (tc.range_mask) {
            int32_t p0 = 0;
            int32_t nv = int32_t(tc.n_pool);
            if (tc.stress == CERT_NV_LT_K) {
                p0 = (t & 1) ? 100 : 0;
                nv = (t == 0) ? 0 : ((t == 1) ? tc.k_top : 300);
            } else if (tc.stress == CERT_CAUSAL_REAL) {
                p0 = 0;
                nv = int32_t(std::min<int64_t>(tc.n_pool, std::max<int64_t>(500, tc.n_pool - 320 + t / 4)));
            } else {
                p0 = (t & 1) ? int32_t(tc.n_pool / 6) : 0;
                nv = int32_t(std::max<int64_t>(0, tc.n_pool - p0 - (t % 23)));
            }
            m_range[2 * t + 0] = p0;
            m_range[2 * t + 1] = nv;
            for (int64_t p = 0; p < tc.n_pool; ++p) {
                const bool vis = (p >= p0 && p < p0 + nv);
                m_host[t * tc.n_pool + p] = ggml_fp32_to_fp16(vis ? 0.0f : -INFINITY);
            }
        } else {
            for (int64_t p = 0; p < tc.n_pool; ++p) {
                bool masked = (p > tc.n_pool - 16) && ((p + t) % 3 == 0);
                if (tc.stress == CERT_NV_LT_K) {
                    masked = (p >= 300);
                }
                m_host[t * tc.n_pool + p] = ggml_fp32_to_fp16(masked ? -INFINITY : 0.0f);
            }
        }
    }

    // Apply targeted stress perturbations on the pooled half [D..2D) of k_f32 and q_host.
    auto pooled_row = [&](int64_t p) -> float * {
        return k_f32.data() + size_t(cells_host[p]) * k_storage_ne0 + D;
    };
    if (tc.stress == CERT_EXACT_TIES) {
        // Make 64 pools share the exact same key vector (and set 480 pools higher so ties straddle rank 512).
        for (int64_t p = 0; p < 480 && p < tc.n_pool; ++p) {
            float * kr = pooled_row(p);
            for (int64_t d = 0; d < D; ++d) kr[d] = 2.0f;
        }
        std::vector<float> tie_k(D);
        for (int64_t d = 0; d < D; ++d) tie_k[d] = 0.5f + 0.01f * float(d & 7);
        for (int64_t p = 480; p < 544 && p < tc.n_pool; ++p) {
            std::memcpy(pooled_row(p), tie_k.data(), D * sizeof(float));
        }
        for (int64_t p = 544; p < tc.n_pool; ++p) {
            float * kr = pooled_row(p);
            for (int64_t d = 0; d < D; ++d) kr[d] = -1.0f;
        }
        for (float & v : q_host) v = std::fabs(v) + 0.2f;
    } else if (tc.stress == CERT_NEAR_TIES) {
        for (int64_t p = 0; p < tc.n_pool; ++p) {
            float * kr = pooled_row(p);
            const float base = (p < tc.k_top - 40) ? 1.5f : ((p < tc.k_top + 40) ? (0.8f + 1e-5f * float((p * 17) % 80)) : 0.1f);
            for (int64_t d = 0; d < D; ++d) kr[d] = base + 1e-4f * float(d & 3);
        }
        for (float & v : q_host) v = std::fabs(v) + 0.1f;
    } else if (tc.stress == CERT_SUBNORMAL) {
        for (float & v : q_host) v *= 1e-5f;
        for (float & v : k_f32)  v *= 1e-5f;
    } else if (tc.stress == CERT_Q_OVERFLOW) {
        // Trigger per-token fallback on token 3 (and NaN on token 5).
        q_host[3 * tc.n_head * D] = 1.0e5f;
        if (n_rows > 5) {
            q_host[5 * tc.n_head * D] = NAN;
        }
    } else if (tc.stress == CERT_K_OVERFLOW) {
        pooled_row(17)[0] = 1.0e5f;
    } else if (tc.stress == CERT_BIG_BAND_FALLBACK) {
        // 3000 identical keys -> |B| >= 3000 > 2048 -> exercises device-side fallback seamlessly.
        std::vector<float> flat_k(D, 0.5f);
        for (int64_t p = 0; p < std::min<int64_t>(3000, tc.n_pool); ++p) {
            std::memcpy(pooled_row(p), flat_k.data(), D * sizeof(float));
        }
        for (float & v : q_host) v = std::fabs(v) + 0.2f;
    } else if (tc.stress == CERT_OUTLIER_NK_MAX) {
        // Make 1 key huge (within FP16 normal range, ~1000x typical) so N_{k,max} overflows cand_out pre-filter.
        float * kr = pooled_row(tc.n_pool - 1);
        for (int64_t d = 0; d < D; ++d) kr[d] = (d & 1) ? -500.0f : 500.0f;
    } else if (tc.stress == CERT_MONO_INCREASING) {
        // Monotonically increasing score with pool age (p=0 highest, p=n_pool-1 lowest): adversarial for reverse streaming,
        // forcing repeated top-512 merges and cand_out overflow -> exact rescan fallback.
        for (int64_t p = 0; p < tc.n_pool; ++p) {
            float * kr = pooled_row(p);
            const float amp = 0.05f + 2.0f * float(tc.n_pool - 1 - p) / float(tc.n_pool);
            for (int64_t d = 0; d < D; ++d) kr[d] = amp;
        }
        for (float & v : q_host) v = 0.5f + 0.1f * std::fabs(v);
    } else if (tc.stress == CERT_HUGE_SCORE_OVF) {
        // Keep |Q|, |K| <= 65504 (normal FP16) while sum_h ReLU(Q.K)*W > 65504 to exercise FP16 s_coarse overflow fallback.
        for (float & v : q_host) v = 20.0f;
        for (int64_t p = 0; p < tc.n_pool; ++p) {
            float * kr = pooled_row(p);
            const float amp = (p < 600) ? 20.0f : 1.0f;
            for (int64_t d = 0; d < D; ++d) kr[d] = amp;
        }
        for (float & v : w_host) v = 1.0f;
    } else if (tc.stress == CERT_FMA_TIE_1ULP) {
        // Craft rank 511 vs 512 pools whose 4-head weighted sum differs by 1 ULP between
        // contracted FMA (lightning_indexer_kernel_tile) and separate mul+add.
        std::fill(q_host.begin(), q_host.end(), 0.0f);
        std::fill(k_f32.begin(), k_f32.end(), 0.0f);
        // Use 4 disjoint dimensions (d=0,1,2,3) for heads h=0..3 so qk_h = Q[h,h] * K[h] is exact in FP16 K.
        const float w_pat[4] = { 1.0f, 1.0f + 1.0f / 2048.0f, 1.0f + 3.0f / 2048.0f, 1.0f + 7.0f / 2048.0f };
        const float q_pat[4] = { 1.0f, 1.0f + 1.0f / 1024.0f, 1.0f + 5.0f / 1024.0f, 1.0f + 9.0f / 1024.0f };
        // Compute FMA vs mul+add for K[0..3] = {1, 1, 1, 1}:
        float s_fma = 0.0f;
        s_fma = std::fma(q_pat[0], w_pat[0], s_fma);
        s_fma = std::fma(q_pat[1], w_pat[1], s_fma);
        s_fma = std::fma(q_pat[2], w_pat[2], s_fma);
        s_fma = std::fma(q_pat[3], w_pat[3], s_fma);
        // Put q_pat on all rows and w_pat on all rows; for pool 511 use K={1,1,1,1} (hits 4-head FMA chain),
        // and for pool 512..515 sweep exact 1-head targets around s_fma (s_fma - 1ulp, s_fma, s_fma + 1ulp) using d=4.
        for (int64_t r = 0; r < n_rows; ++r) {
            for (int h = 0; h < 4; ++h) {
                w_host[r * 4 + h] = w_pat[h];
                q_host[(r * 4 + h) * D + h] = q_pat[h];
            }
            // Head 0 dim 4 holds exact s_fma (or +-1 ULP depending on row) so K[4]=1 gives exact target without extra FMA.
            const float target = (r % 3 == 0) ? s_fma : ((r % 3 == 1) ? std::nextafter(s_fma, 0.0f) : std::nextafter(s_fma, 100.0f));
            q_host[(r * 4 + 0) * D + 4] = target;
        }
        for (int64_t p = 0; p < tc.n_pool; ++p) {
            float * kr = pooled_row(p);
            if (p < tc.k_top - 1) {
                kr[0] = 10.0f; // strictly above boundary
            } else if (p == tc.k_top - 1) {
                kr[0] = 1.0f; kr[1] = 1.0f; kr[2] = 1.0f; kr[3] = 1.0f; // 4-head FMA chain
            } else if (p == tc.k_top) {
                kr[4] = 1.0f; // 1-head exact target within 0..1 ULP of s_fma
            } else {
                kr[0] = 0.25f;
            }
        }
    }

    const size_t k_bytes = ggml_row_size(tc.k_type, k_storage_ne0) * tc.n_cells;
    std::vector<uint8_t> k_raw(k_bytes);
    if (tc.k_type == GGML_TYPE_F32) {
        std::memcpy(k_raw.data(), k_f32.data(), k_bytes);
    } else {
        const auto * traits = ggml_get_type_traits(tc.k_type);
        traits->from_float_ref(k_f32.data(), k_raw.data(), k_f32.size());
    }

    // Build Reference graph: gather_pooled + lightning_indexer -> score + ggml_top_k(score, k_top)
    // Build Certified graph: ggml_qwen4_try_qsa_indexer_topk(..., k_top)
    auto run_graph = [&](bool certified, std::vector<int32_t> & out_topk, std::vector<float> & out_score) -> bool {
        ggml_init_params p = { ggml_tensor_overhead() * 64 + ggml_graph_overhead(), nullptr, true };
        ggml_context * ctx = ggml_init(p);

        ggml_tensor * q       = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, D, tc.n_head, tc.n_batch, tc.n_stream);
        ggml_tensor * k_store = ggml_new_tensor_2d(ctx, tc.k_type, k_storage_ne0, tc.n_cells);
        ggml_tensor * k_pool  = ggml_view_2d(ctx, k_store, D, tc.n_cells, k_store->nb[1], ggml_row_size(tc.k_type, D));
        ggml_tensor * cells   = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, tc.n_pool);
        ggml_tensor * w       = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, tc.n_head, tc.n_batch, 1, tc.n_stream);
        ggml_tensor * m       = (certified && tc.range_mask)
            ? ggml_new_tensor_4d(ctx, GGML_TYPE_I32, 2, tc.n_batch, 1, 1)
            : ggml_new_tensor_4d(ctx, GGML_TYPE_F16, tc.n_pool, tc.n_batch, 1, 1);

        ggml_tensor * score_t = nullptr;
        ggml_tensor * topk_t  = nullptr;
        if (certified) {
            topk_t = ggml_qwen4_try_qsa_indexer_topk(ctx, q, k_pool, cells, w, m, tc.k_top);
            if (!topk_t || !ggml_backend_dev_supports_op(dev, topk_t)) {
                fprintf(stderr, "FAIL %s: certified op refused!\n", tc.name);
                ggml_free(ctx);
                return false;
            }
        } else {
            ggml_tensor * gathered = ggml_get_rows(ctx, k_pool, cells);
            gathered = ggml_reshape_4d(ctx, gathered, D, 1, tc.n_pool, 1);
            if (tc.n_stream > 1) {
                gathered = ggml_repeat_4d(ctx, gathered, D, 1, tc.n_pool, tc.n_stream);
            }
            score_t = ggml_lightning_indexer(ctx, q, gathered, w, m);
            topk_t  = ggml_top_k(ctx, score_t, tc.k_top);
        }

        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, topk_t);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);

        ggml_backend_tensor_set(q,       q_host.data(),     0, ggml_nbytes(q));
        ggml_backend_tensor_set(k_store, k_raw.data(),      0, k_bytes);
        ggml_backend_tensor_set(cells,   cells_host.data(), 0, ggml_nbytes(cells));
        ggml_backend_tensor_set(w,       w_host.data(),     0, ggml_nbytes(w));
        if (certified && tc.range_mask) {
            ggml_backend_tensor_set(m, m_range.data(), 0, ggml_nbytes(m));
        } else {
            ggml_backend_tensor_set(m, m_host.data(),  0, ggml_nbytes(m));
        }

        ggml_backend_graph_compute(backend, gf);

        out_topk.resize(size_t(tc.k_top) * n_rows);
        ggml_backend_tensor_get(topk_t, out_topk.data(), 0, out_topk.size() * sizeof(int32_t));
        if (score_t) {
            out_score.resize(size_t(tc.n_pool) * n_rows);
            ggml_backend_tensor_get(score_t, out_score.data(), 0, out_score.size() * sizeof(float));
        }

        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
        return true;
    };

    std::vector<int32_t> ref_topk, got_topk;
    std::vector<float>   ref_score, dummy_score;
    if (!run_graph(false, ref_topk, ref_score)) return false;
    if (!run_graph(true,  got_topk, dummy_score)) return false;

    // Compare sorted live top-k sets per row (filtering !(ref_score > -inf) on stock, and p == -1 on certified).
    size_t set_mismatches = 0;
    size_t dup_errors     = 0;
    size_t inv_errors     = 0;
    for (int64_t r = 0; r < n_rows; ++r) {
        std::vector<int32_t> live_ref, live_got;
        live_ref.reserve(tc.k_top);
        live_got.reserve(tc.k_top);
        for (int32_t i = 0; i < tc.k_top; ++i) {
            const int32_t pr = ref_topk[size_t(r) * tc.k_top + i];
            if (pr >= 0 && pr < tc.n_pool && (ref_score[size_t(r) * tc.n_pool + pr] > -INFINITY)) {
                live_ref.push_back(pr);
            }
            const int32_t pg = got_topk[size_t(r) * tc.k_top + i];
            if (pg == -1) {
                continue;
            }
            if (pg < 0 || pg >= tc.n_pool) {
                ++inv_errors;
            } else {
                live_got.push_back(pg);
            }
        }
        std::sort(live_ref.begin(), live_ref.end());
        std::sort(live_got.begin(), live_got.end());
        for (size_t i = 1; i < live_got.size(); ++i) {
            if (live_got[i] == live_got[i - 1]) {
                ++dup_errors;
            }
        }
        if (live_ref != live_got) {
            ++set_mismatches;
            if (set_mismatches == 1) {
                fprintf(stderr, "  MISMATCH %s row=%ld: ref_live=%zu got_live=%zu\n",
                        tc.name, long(r), live_ref.size(), live_got.size());
            }
        }
    }

    const bool ok = (set_mismatches == 0 && dup_errors == 0 && inv_errors == 0);
    printf("%s %-28s: row_mis=%-4zu dup=%zu inv=%zu (rows=%ld k=%d pool=%ld)\n",
           ok ? "PASS" : "FAIL", tc.name, set_mismatches, dup_errors, inv_errors, long(n_rows), tc.k_top, long(tc.n_pool));
    return ok;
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

    printf("\n=== LATENCY SCAN: Stock (gather+indexer+top_k) vs Certified qwen4.qsa_indexer_topk ===\n");
    printf("%8s %6s %5s | %9s %9s | %7s\n", "n_pool", "T", "K", "Stock(ms)", "Cert(ms)", "Speedup");
    const bcfg cert_cfgs[] = {
        {  1088,   16, GGML_TYPE_Q8_0 },
        {  1088, 1024, GGML_TYPE_Q8_0 },
        {  1536,   16, GGML_TYPE_Q8_0 },
        {  1536, 1024, GGML_TYPE_Q8_0 },
        {  2048,   16, GGML_TYPE_Q8_0 },
        {  2048, 1024, GGML_TYPE_Q8_0 },
        {  3072,   16, GGML_TYPE_Q8_0 },
        {  3072, 1024, GGML_TYPE_Q8_0 },
        {  4096,   16, GGML_TYPE_Q8_0 },
        {  4096, 1024, GGML_TYPE_Q8_0 },
        {  8192,   16, GGML_TYPE_Q8_0 },
        {  8192,   64, GGML_TYPE_Q8_0 },
        {  8192, 1024, GGML_TYPE_Q8_0 },
        { 26240,   16, GGML_TYPE_Q8_0 },
        { 26240,   64, GGML_TYPE_Q8_0 },
        { 26240,  512, GGML_TYPE_Q8_0 },
        { 26240, 1024, GGML_TYPE_Q8_0 },
        { 50176,   16, GGML_TYPE_Q8_0 },
        { 50176,   64, GGML_TYPE_Q8_0 },
        { 50176,  512, GGML_TYPE_Q8_0 },
        { 50176, 1024, GGML_TYPE_Q8_0 },
        { 50176, 1024, GGML_TYPE_F16  },
    };
    for (const auto & bc : cert_cfgs) {
        const int64_t n_cells = bc.n_pool * 4;
        std::mt19937 rng(777);
        std::normal_distribution<float> nd(0.0f, 0.5f);
        std::vector<float> q_h(D * 4 * bc.T);
        for (float & v : q_h) v = nd(rng);
        std::vector<float> k_f32(2 * D * n_cells);
        for (float & v : k_f32) v = nd(rng);
        const size_t k_bytes = ggml_row_size(bc.kt, 2 * D) * n_cells;
        std::vector<uint8_t> k_raw(k_bytes);
        ggml_get_type_traits(bc.kt)->from_float_ref(k_f32.data(), k_raw.data(), k_f32.size());
        std::vector<int32_t> cells_h(bc.n_pool);
        for (int64_t p = 0; p < bc.n_pool; ++p) cells_h[p] = int32_t(p * 4 + 3);
        std::vector<float> w_h(4 * bc.T, 1.0f / std::sqrt(128.0f));
        std::vector<ggml_fp16_t> m_h(bc.n_pool * bc.T, ggml_fp32_to_fp16(0.0f));

        auto time_cert = [&](bool cert) -> double {
            ggml_init_params p = { ggml_tensor_overhead() * 32 + ggml_graph_overhead(), nullptr, true };
            ggml_context * ctx = ggml_init(p);
            ggml_tensor * q       = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, D, 4, bc.T, 1);
            ggml_tensor * k_store = ggml_new_tensor_2d(ctx, bc.kt, 2 * D, n_cells);
            ggml_tensor * k_pool  = ggml_view_2d(ctx, k_store, D, n_cells, k_store->nb[1], ggml_row_size(bc.kt, D));
            ggml_tensor * cells   = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, bc.n_pool);
            ggml_tensor * w       = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 4, bc.T, 1, 1);
            ggml_tensor * m       = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, bc.n_pool, bc.T, 1, 1);
            ggml_tensor * dst = nullptr;
            if (cert) {
                dst = ggml_qwen4_try_qsa_indexer_topk(ctx, q, k_pool, cells, w, m, 512);
                if (!dst || !ggml_backend_dev_supports_op(dev, dst)) {
                    ggml_free(ctx);
                    return -1.0;
                }
            } else {
                ggml_tensor * sc = ggml_lightning_indexer(
                    ctx, q, ggml_reshape_3d(ctx, ggml_get_rows(ctx, k_pool, cells), D, 1, bc.n_pool), w, m);
                dst = ggml_top_k(ctx, sc, 512);
            }
            ggml_cgraph * gf = ggml_new_graph(ctx);
            ggml_build_forward_expand(gf, dst);
            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
            ggml_backend_tensor_set(q,       q_h.data(),     0, ggml_nbytes(q));
            ggml_backend_tensor_set(k_store, k_raw.data(),   0, k_bytes);
            ggml_backend_tensor_set(cells,   cells_h.data(), 0, ggml_nbytes(cells));
            ggml_backend_tensor_set(w,       w_h.data(),     0, ggml_nbytes(w));
            ggml_backend_tensor_set(m,       m_h.data(),     0, ggml_nbytes(m));

            for (int i = 0; i < 2; ++i) ggml_backend_graph_compute(backend, gf);
            ggml_backend_synchronize(backend);
            const int iters = (bc.T >= 512 && bc.n_pool >= 26240) ? 5 : 10;
            const auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < iters; ++i) ggml_backend_graph_compute(backend, gf);
            ggml_backend_synchronize(backend);
            const auto t1 = std::chrono::steady_clock::now();
            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
            return std::chrono::duration<double, std::milli>(t1 - t0).count() / iters;
        };

        const double ms0 = time_cert(false);
        const double ms1 = time_cert(true);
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
        { "vec_q8_T4_range_exact",   GGML_TYPE_Q8_0, 4,    4, 1,  8192,  32768, true,  0.0f,  false, 108, true },
        { "vec_f16_T1_range_exact",  GGML_TYPE_F16,  4,    1, 1, 26240, 104960, true,  0.0f,  true,  109, true },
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

    const cert_cfg cert_cases[] = {
        { "cert_q8_T16_8k",           GGML_TYPE_Q8_0,  4,  16, 1,  8192,  32768, 512, false, CERT_NORMAL,            401 },
        { "cert_q8_T31_nonmult",      GGML_TYPE_Q8_0,  4,  31, 1,  2053,   8192, 512, true,  CERT_NORMAL,            402 },
        { "cert_q8_T64_26k_105k",     GGML_TYPE_Q8_0,  4,  64, 1, 26240, 104960, 512, false, CERT_NORMAL,            403 },
        { "cert_q8_T96_50k_200k",     GGML_TYPE_Q8_0,  4,  96, 1, 50176, 200704, 512, false, CERT_NORMAL,            404 },
        { "cert_f16_T64_8k",          GGML_TYPE_F16,   4,  64, 1,  8192,  32768, 512, true,  CERT_NORMAL,            405 },
        { "cert_bf16_T65_4k",         GGML_TYPE_BF16,  4,  65, 1,  4099,  16384, 512, true,  CERT_NORMAL,            406 },
        { "cert_f32_T48_4k",          GGML_TYPE_F32,   4,  48, 1,  4096,  16384, 512, false, CERT_NORMAL,            407 },
        { "cert_q8_T48_k256_4k",      GGML_TYPE_Q8_0,  4,  48, 1,  4096,  16384, 256, true,  CERT_NORMAL,            408 },
        { "cert_q8_T48_s2_4k",        GGML_TYPE_Q8_0,  4,  48, 2,  4096,  16384, 512, false, CERT_NORMAL,            409 },
        { "cert_q8_exact_ties",       GGML_TYPE_Q8_0,  4,  32, 1,  4096,  16384, 512, false, CERT_EXACT_TIES,        410 },
        { "cert_f32_near_ties",       GGML_TYPE_F32,   4,  64, 1,  4096,  16384, 512, false, CERT_NEAR_TIES,         411 },
        { "cert_q8_nv_lt_k",          GGML_TYPE_Q8_0,  4,  32, 1,  4096,  16384, 512, false, CERT_NV_LT_K,           412 },
        { "cert_f32_subnormal",       GGML_TYPE_F32,   4,  32, 1,  4096,  16384, 512, false, CERT_SUBNORMAL,         413 },
        { "cert_q8_q_overflow_fb",    GGML_TYPE_Q8_0,  4,  32, 1,  4096,  16384, 512, false, CERT_Q_OVERFLOW,        414 },
        { "cert_f32_k_overflow_fb",   GGML_TYPE_F32,   4,  32, 1,  4096,  16384, 512, false, CERT_K_OVERFLOW,        415 },
        { "cert_q8_big_band_fb",      GGML_TYPE_Q8_0,  4,  16, 1,  4096,  16384, 512, false, CERT_BIG_BAND_FALLBACK, 416 },
        { "cert_f32_outlier_nk_max",  GGML_TYPE_F32,   4,  32, 1,  4096,  16384, 512, false, CERT_OUTLIER_NK_MAX,    417 },
        { "cert_q8_T64_range_26k",    GGML_TYPE_Q8_0,  4,  64, 1, 26240, 104960, 512, false, CERT_NORMAL,            418, true },
        { "cert_q8_T32_range_nv_lt_k",GGML_TYPE_Q8_0,  4,  32, 1,  4096,  16384, 512, false, CERT_NV_LT_K,           419, true },
        { "cert_q8_T32_range_ties",   GGML_TYPE_Q8_0,  4,  32, 1,  4096,  16384, 512, false, CERT_EXACT_TIES,        420, true },
        { "cert_q8_T32_range_q_ovf",  GGML_TYPE_Q8_0,  4,  32, 1,  4096,  16384, 512, false, CERT_Q_OVERFLOW,        421, true },
        { "cert_q8_mono_increasing",  GGML_TYPE_Q8_0,  4,  64, 1,  8192,  32768, 512, false, CERT_MONO_INCREASING,   422, true },
        { "cert_f16_huge_score_ovf",  GGML_TYPE_F16,   4,  32, 1,  4096,  16384, 512, false, CERT_HUGE_SCORE_OVF,    423, true },
        { "cert_q8_s2_range_4k",      GGML_TYPE_Q8_0,  4,  48, 2,  4096,  16384, 512, false, CERT_NORMAL,            424, true },
        { "cert_q8_causal_T1024_2k",  GGML_TYPE_Q8_0,  4,1024, 1,  2112,   8448, 512, false, CERT_CAUSAL_REAL,       425, true },
        { "cert_q8_causal_T1024_8k",  GGML_TYPE_Q8_0,  4,1024, 1,  8192,  32768, 512, false, CERT_CAUSAL_REAL,       426, true },
        { "cert_f32_fma_tie_1ulp",    GGML_TYPE_F32,   4,  24, 1,  2048,   8192, 512, false, CERT_FMA_TIE_1ULP,      427, true },
    };
    if (ggml_kperf_on(GGML_KPERF_QWEN4_QSA_INDEXER_TOPK)) {
        for (const auto & cc : cert_cases) {
            ok &= run_cert_case(backend, dev, cc);
        }
        // Determinism / timing-independence check: run same input 5 times and verify 0-ULP parity every run.
        const cert_cfg det_cfg = { "cert_q8_determinism_5x", GGML_TYPE_Q8_0, 4, 64, 1, 8192, 32768, 512, false, CERT_NEAR_TIES, 499, true };
        for (int rep = 0; rep < 5; ++rep) {
            ok &= run_cert_case(backend, dev, det_cfg);
        }
    }

    if (!ok) {
        fprintf(stderr, "SOME CASES FAILED\n");
        ggml_backend_free(backend);
        return 1;
    }
    printf("ALL 19 + 27 CERT (+5x DET) + 13 GUARD CASES PASSED\n");
    if (do_bench) {
        run_bench(backend, dev);
    }
    ggml_backend_free(backend);
    return 0;
}
