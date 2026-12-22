// Standalone GPU fixture for qwen4.qsa_indexer (direct k-pool lightning indexer bypassing gather_pooled).
// Compares qwen4.qsa_indexer against stock ggml_get_rows(k_table, pool_cells) + ggml_lightning_indexer
// across decode vec (0-ULP bit-exact) and prefill WMMA tiles (FP16 dot-product tolerance), plus guards and --bench.
// --pp-check and --pp-check-off: trace qwen4.qsa_topk_stream2,qwen4.qsa_coarse_pair,qwen4.qsa_pa32 with HLOOP on and no raw files.
// --pp-check-off also requires GGML_KPERF_OFF=qwen4.qsa_coarse_pair,qwen4.qsa_pa32. Exit 0: pass, 1: failure, 2: invalid setup.
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "ggml-kperf.h"
#include "ggml-qwen4-qsa.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <numeric>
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

// GGML_KPERF_TRACE=qwen4.qsa_indexer_topk (ctest hip-qsa-indexer-topk-trace): the stats readback of the certified top-k
// syncs the stream, so it must be skipped while the stream is captured into a HIP graph. A synchronization during capture
// can abort the process; launches outside capture must still log their stats
// GGML_KPERF_TRACE=qwen4.qsa_topk_stream2 (ctest hip-qsa-indexer-s2-trace) gives the same lines, the HIT lines end with stream2=1
static int g_topk_stats  = 0;
static int g_topk_hit_s2 = 0;

// the trace lines of the launches of one cert case with qwen4.qsa_topk_stream2 on: P-A of refine2 (SPLIT_STATS kernel=stream2)
// and the largest boundary band (TOPK_STATS max_band)
struct s2_pa_stats {
    int      lines    = 0;
    unsigned pa_rows  = UINT32_MAX; // the least of the launches
    unsigned pa_ovf   = 0;          // summed over the launches
    unsigned pa_few   = 0;
    unsigned max_band = UINT32_MAX; // the least of the launches
    bool coarse_pair = false;
    bool pa32 = false;
    bool value_retry = false;
};
static s2_pa_stats g_s2_pa;
static bool        g_s2_pa_check = false; // the trace and qwen4.qsa_topk_stream2 are on: the cert cases with need_pa check g_s2_pa

static void topk_trace_cb(ggml_log_level level, const char * text, void * user_data) {
    (void) level;
    (void) user_data;
    g_s2_pa.coarse_pair |= std::strstr(text, "QWEN4_QSA_COARSE_PAIR_HIT ") != nullptr;
    g_s2_pa.pa32 |= std::strstr(text, "QWEN4_QSA_PA32_HIT ") != nullptr;
    if (std::strstr(text, "QWEN4_QSA_PA32_RETRY ")) {
        unsigned count = 0;
        const char * value = std::strstr(text, " value=");
        g_s2_pa.value_retry |= value && std::sscanf(value, " value=%u", &count) == 1 && count > 0;
    }
    if (const char * s = std::strstr(text, "QWEN4_QSA_INDEXER_TOPK_STATS"); s != nullptr) {
        g_topk_stats++;
        unsigned max_band = 0;
        const char * b = std::strstr(s, " max_band=");
        if (b != nullptr && std::sscanf(b, " max_band=%u", &max_band) == 1) {
            g_s2_pa.max_band = std::min(g_s2_pa.max_band, max_band);
        }
    }
    if (const char * s = std::strstr(text, "QWEN4_QSA_TOPK_SPLIT_STATS"); s != nullptr && std::strstr(s, " kernel=stream2 ") != nullptr) {
        unsigned pa_rows = 0, pa_ovf = 0, pa_few = 0;
        const char * a = std::strstr(s, " pa_rows=");
        if (a != nullptr && std::sscanf(a, " pa_rows=%u pa_ovf=%u pa_few=%u", &pa_rows, &pa_ovf, &pa_few) == 3) {
            g_s2_pa.lines++;
            g_s2_pa.pa_rows = std::min(g_s2_pa.pa_rows, pa_rows);
            g_s2_pa.pa_ovf += pa_ovf;
            g_s2_pa.pa_few += pa_few;
        }
    }
    if (std::strstr(text, "QWEN4_QSA_INDEXER_TOPK_HIT") != nullptr && std::strstr(text, " stream2=1") != nullptr) {
        g_topk_hit_s2++;
    }
    fputs(text, stderr);
    fflush(stderr);
}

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
    CERT_NEGATIVE,          // all finite scores negative: P-A cannot represent them in its short key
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
    CERT_FMA_TIE_STEPS,     // CERT_FMA_TIE_1ULP, the pools after 512 on distinct F16 steps max(0.25, 2 - j/1024): about 1000 to 1200 pools pass
                            // the P-A cut of qwen4.qsa_topk_stream2 (with all of them at 0.25, all 8192 do: more than its 2048 candidates)
    CERT_SIGNED_ZERO,       // head weights +-1e-30 / +-1e-7 / 0 per token: stored scores -0, +0 and F16 subnormals of both signs in one group
    CERT_NONFINITE_Q,       // +Inf, NaN, -Inf and 7e4 in Q of 4 tokens (F16 0 in Q_packed, per-token fallback), the other tokens as usual
    CERT_SUBNORMAL_W,       // F32 subnormal head weights (and 0): F32 subnormal scores, stored as +-0
    CERT_RANGE_LEFT,        // CERT_NORMAL keys, the range of every token starts at pool 1037 + 64 * (t % 3) (inside a tile): every token skips the left tiles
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
    bool             spread_ids = false; // stress pools spread over all pool ids, the CERT_NV_LT_K window at the top
    bool             need_pa    = false; // with the trace of qwen4.qsa_topk_stream2: in every launch P-A of refine2 finishes rows and
                                         // leaves none (no overflow, no row with fewer than k_top live groups), and a band reaches Phase C
};

// Raw certified top-k outputs across two processes (two kperf settings of the same build):
// HIP_QSA_TOPK_RAW_OUT=<file> writes the raw [k_top, rows] output of every cert case in run order,
// HIP_QSA_TOPK_RAW_REF=<file> compares against such a file. A row must be byte-identical, or only permute the
// boundary slots that phase E fills in the order of an LDS atomic (same multiset of pool ids).
static bool   g_raw_init = false;
static bool   g_raw_fail = false; // a file that does not open fails every cert case, not only the first one
static FILE * g_raw_out  = nullptr;
static FILE * g_raw_ref  = nullptr;

static bool raw_topk_check(const cert_cfg & tc, const std::vector<int32_t> & got, int64_t n_rows) {
    if (!g_raw_init) {
        g_raw_init = true;
        const char * out = std::getenv("HIP_QSA_TOPK_RAW_OUT");
        const char * ref = std::getenv("HIP_QSA_TOPK_RAW_REF");
        g_raw_out = out ? std::fopen(out, "wb") : nullptr;
        g_raw_ref = (ref && !out) ? std::fopen(ref, "rb") : nullptr;
        if ((out && !g_raw_out) || (ref && !out && !g_raw_ref)) {
            fprintf(stderr, "FAIL raw top-k: cannot open %s\n", out ? out : ref);
            g_raw_fail = true;
        }
    }
    if (g_raw_fail) {
        printf("FAIL %-28s: no raw top-k file\n", tc.name);
        return false;
    }
    if (!g_raw_out && !g_raw_ref) {
        return true;
    }
    const int64_t hdr[2] = { n_rows, tc.k_top };
    if (g_raw_out) {
        std::fwrite(hdr, sizeof(hdr), 1, g_raw_out);
        std::fwrite(got.data(), sizeof(int32_t), got.size(), g_raw_out);
        std::fflush(g_raw_out);
        return true;
    }
    int64_t rhdr[2] = { 0, 0 };
    std::vector<int32_t> ref(got.size());
    if (std::fread(rhdr, sizeof(rhdr), 1, g_raw_ref) != 1 || rhdr[0] != hdr[0] || rhdr[1] != hdr[1] ||
            std::fread(ref.data(), sizeof(int32_t), ref.size(), g_raw_ref) != ref.size()) {
        printf("FAIL %-28s: raw reference record missing or of another shape\n", tc.name);
        return false;
    }
    size_t same = 0;
    size_t perm = 0;
    size_t diff = 0;
    for (int64_t r = 0; r < n_rows; ++r) {
        const auto a0 = got.begin() + r * tc.k_top;
        const auto b0 = ref.begin() + r * tc.k_top;
        if (std::equal(a0, a0 + tc.k_top, b0)) {
            ++same;
            continue;
        }
        std::vector<int32_t> a(a0, a0 + tc.k_top);
        std::vector<int32_t> b(b0, b0 + tc.k_top);
        std::sort(a.begin(), a.end());
        std::sort(b.begin(), b.end());
        if (a == b) {
            ++perm;
        } else {
            ++diff;
        }
    }
    printf("%s %-28s: raw vs reference: identical rows %zu, boundary-slot permutations %zu, different %zu\n",
           diff == 0 ? "PASS" : "FAIL", tc.name, same, perm, diff);
    return diff == 0;
}

// after the last cert case: closes the files; the reference must have no record left (a run with fewer cases than the one that wrote it)
static bool raw_topk_close() {
    bool ok = true;
    if (g_raw_out) {
        ok = std::fclose(g_raw_out) == 0;
        if (!ok) {
            printf("FAIL raw top-k: the output file did not close\n");
        }
    }
    if (g_raw_ref) {
        ok = std::fgetc(g_raw_ref) == EOF;
        if (!ok) {
            printf("FAIL raw top-k: the reference file has more records than this run has cert cases\n");
        }
        std::fclose(g_raw_ref);
    }
    g_raw_out = nullptr;
    g_raw_ref = nullptr;
    return ok;
}

// ggml_backend_qwen4_qsa_topk_debug (HIP backend, test only): runs a qwen4.qsa_indexer_topk node with coarse kernel 0 (cert_v2),
// 1 (qwen4.qsa_coarse_v3), 2 (v3 without stores, stage 2 only), 3 (v3 with qwen4.qsa_coarse_epi) or 4 / 5 (1 / 3 without the group
// maxima, stage 2 only), copies s_coarse, k_norm, the 4 control words and the fallback
// flags and, with qwen4.qsa_topk_stream2, the group maxima (null: no copy), and times stage 2 (null: no timing)
typedef bool (*qsa_topk_debug_fn)(ggml_backend_t backend, ggml_tensor * node, int coarse, void * s_coarse, void * k_norm, void * ctrl, void * fb_tok,
                                  void * gmax, float * stage2_ms);
static qsa_topk_debug_fn g_topk_debug = nullptr;

// qwen4.qsa_coarse_v3 and v3 with qwen4.qsa_coarse_epi (v3e) against cert_v2 on one node, bit for bit: the s_coarse entries that
// stage 3 reads (the range of the token
// with a range mask, the whole padded row otherwise), with qwen4.qsa_topk_stream2 the group maxima of the groups that intersect that
// range (-0 equal to +0), k_norm, k_max_norms, the overflow / fallback words and flags; and the top-k rows (as sorted lists) of both
// runs and of the graph run. Unwritten entries read as NaN (the debug run fills the workspace with 0xFF first).
static bool cmp_coarse_v3(ggml_backend_t backend, ggml_tensor * node, const char * name, const int64_t n_batch, const int64_t n_rows,
        const int64_t n_pool, const int32_t k_top, const std::vector<int32_t> * m_range, const std::vector<int32_t> & graph_topk) {
    const int64_t s_stride = (n_pool + 7) & ~int64_t(7);
    const int variants[3] = { 0, 1, 3 };
    const char * vname[3] = { "v2", "v3", "v3e" };
    const int n_var = 3;
    const bool    stream2  = ggml_kperf_on(GGML_KPERF_QWEN4_QSA_TOPK_STREAM2);
    const int64_t g_stride = ((s_stride / 8) + 7) & ~int64_t(7); // QSA_GM = 8
    std::vector<uint16_t> s[3], gm[3];
    std::vector<uint32_t> kn[3];
    std::vector<int32_t>  fb[3], topk[3];
    uint32_t ctrl[3][4] = {};
    for (int v = 0; v < n_var; ++v) {
        s[v].resize(size_t(n_rows) * s_stride);
        kn[v].resize(size_t(2) * n_pool);
        fb[v].resize(n_rows);
        topk[v].resize(size_t(n_rows) * k_top);
        gm[v].resize(stream2 ? size_t(n_rows) * g_stride : 0);
        if (!g_topk_debug(backend, node, variants[v], s[v].data(), kn[v].data(), ctrl[v], fb[v].data(), stream2 ? gm[v].data() : nullptr, nullptr)) {
            printf("FAIL %s %-28s: debug run of coarse kernel %d refused\n", vname[v], name, variants[v]);
            return false;
        }
        ggml_backend_tensor_get(node, topk[v].data(), 0, topk[v].size() * sizeof(int32_t));
    }
    // the slots of the boundary winners come from shared-memory atomics in stage 3 (and stage 4), so the order inside a row
    // can change from run to run: compare each row as a sorted list (-1 entries included)
    auto sort_rows = [&](std::vector<int32_t> & a) {
        for (int64_t r = 0; r < n_rows; ++r) {
            std::sort(a.begin() + r * k_top, a.begin() + (r + 1) * k_top);
        }
    };
    std::vector<int32_t> graph_sorted = graph_topk;
    sort_rows(graph_sorted);
    for (int v = 0; v < n_var; ++v) {
        sort_rows(topk[v]);
    }

    bool all_ok = true;
    for (int v = 1; v < n_var; ++v) {
        size_t n_cmp = 0, s_diff = 0, s_unset = 0, g_cmp = 0, g_diff = 0, g_unset = 0, g_zsign = 0;
        for (int64_t r = 0; r < n_rows; ++r) {
            int64_t p_lo = 0;
            int64_t p_hi = s_stride;
            if (m_range) {
                const int64_t t  = r % n_batch;
                const int64_t p0 = (*m_range)[2 * t + 0];
                const int64_t nv = (*m_range)[2 * t + 1];
                p_lo = std::min<int64_t>(std::max<int64_t>(p0, 0), n_pool);
                p_hi = std::min<int64_t>(std::max<int64_t>(p0 + std::max<int64_t>(nv, 0), p_lo), n_pool);
            }
            for (int64_t p = p_lo; p < p_hi; ++p) {
                const uint16_t a = s[0][size_t(r) * s_stride + p];
                const uint16_t b = s[v][size_t(r) * s_stride + p];
                s_diff  += a != b;
                s_unset += (a == 0xFFFF) + (b == 0xFFFF);
            }
            n_cmp += size_t(p_hi - p_lo);
            // the groups that stage 3 reads: those that intersect [p_lo, p_hi). The kernels take the max of 8 halves in different
            // operand orders, and the sign of max(-0, +0) is not fixed: -0 counts as +0 here (the same value, so the same cut and
            // groups in stage 3); s_coarse above stays bit for bit
            if (stream2) {
                for (int64_t g = p_lo / 8; g < (p_hi + 7) / 8; ++g) {
                    const uint16_t a = gm[0][size_t(r) * g_stride + g];
                    const uint16_t b = gm[v][size_t(r) * g_stride + g];
                    g_zsign += a != b && (a | 0x8000u) == 0x8000u && (b | 0x8000u) == 0x8000u;
                    g_diff  += (a == 0x8000u ? 0u : a) != (b == 0x8000u ? 0u : b);
                    g_unset += (a == 0xFFFF) + (b == 0xFFFF);
                    g_cmp++;
                }
            }
        }
        const size_t kn_diff = std::inner_product(kn[0].begin(), kn[0].end(), kn[v].begin(), size_t(0), std::plus<>(), std::not_equal_to<>());
        size_t kn_unset = 0;
        for (const uint32_t u : kn[v]) {
            kn_unset += u == 0xFFFFFFFFu;
        }
        const bool ctrl_eq = std::memcmp(ctrl[0], ctrl[v], sizeof(ctrl[0])) == 0;
        const bool fb_eq   = fb[0] == fb[v];
        const bool topk_eq = topk[0] == topk[v] && topk[v] == graph_sorted;
        const bool ok = s_diff == 0 && s_unset == 0 && n_cmp > 0 && kn_diff == 0 && kn_unset == 0 && ctrl_eq && fb_eq && topk_eq &&
                        g_diff == 0 && g_unset == 0 && (!stream2 || g_cmp > 0);
        printf("%s %s %-28s: s_coarse %zu entries diff=%zu unset=%zu, gmax %zu diff=%zu (+-0 sign only: %zu) unset=%zu, k_norm diff=%zu unset=%zu, ctrl %s (kovf=%u fb_any=%u), fb %s, top-k %s\n",
               ok ? "PASS" : "FAIL", vname[v], name, n_cmp, s_diff, s_unset, g_cmp, g_diff, g_zsign, g_unset, kn_diff, kn_unset, ctrl_eq ? "eq" : "DIFF",
               ctrl[v][2], ctrl[v][3], fb_eq ? "eq" : "DIFF", topk_eq ? "eq" : "DIFF");
        all_ok &= ok;
    }
    return all_ok;
}

static bool run_cert_case(ggml_backend_t backend, ggml_backend_dev_t dev, const cert_cfg & tc, bool pp = false) {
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
    const int64_t vis0 = tc.spread_ids ? tc.n_pool - 700 : 0; // first visible pool of CERT_NV_LT_K
    for (int64_t t = 0; t < tc.n_batch; ++t) {
        if (tc.range_mask) {
            int32_t p0 = 0;
            int32_t nv = int32_t(tc.n_pool);
            if (tc.stress == CERT_NV_LT_K) {
                p0 = int32_t(vis0 + ((t & 1) ? 100 : 0));
                nv = (t == 0) ? 0 : ((t == 1) ? tc.k_top : 300);
            } else if (tc.stress == CERT_CAUSAL_REAL) {
                p0 = 0;
                nv = pp ? int32_t((tc.n_cells - tc.n_batch + t + 1) / 4) :
                          int32_t(std::min<int64_t>(tc.n_pool, std::max<int64_t>(500, tc.n_pool - 320 + t / 4)));
            } else if (tc.stress == CERT_RANGE_LEFT) {
                p0 = int32_t(1037 + 64 * (t % 3));
                nv = int32_t(std::max<int64_t>(0, tc.n_pool - p0 - (t % 23)));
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
                    masked = (p < vis0 || p >= vis0 + 300);
                }
                m_host[t * tc.n_pool + p] = ggml_fp32_to_fp16(masked ? -INFINITY : 0.0f);
            }
        }
    }

    // Apply targeted stress perturbations on the pooled half [D..2D) of k_f32 and q_host.
    // spread_ids: stress pool i is pool (i * 2654435761 + 7) % n_pool (a bijection, 2654435761 is prime).
    auto pooled_row = [&](int64_t i) -> float * {
        const int64_t p = tc.spread_ids ? int64_t((uint64_t(i) * 2654435761u + 7) % uint64_t(tc.n_pool)) : i;
        return k_f32.data() + size_t(cells_host[p]) * k_storage_ne0 + D;
    };
    if (tc.stress == CERT_NEGATIVE) {
        std::fill(q_host.begin(), q_host.end(), 1.0f);
        std::fill(w_host.begin(), w_host.end(), -0.125f);
        for (int64_t p = 0; p < tc.n_pool; ++p) {
            std::fill_n(pooled_row(p), D, 0.5f + float(p) / tc.n_pool);
        }
    } else if (tc.stress == CERT_EXACT_TIES) {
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
    } else if (tc.stress == CERT_NONFINITE_Q) {
        const float bad[4] = { INFINITY, NAN, -INFINITY, 7.0e4f };
        const int64_t tok[4] = { 3, 5, 6, 9 };
        for (int i = 0; i < 4; ++i) {
            if (tok[i] < n_rows) {
                q_host[(tok[i] * tc.n_head + (i % tc.n_head)) * D + 7 * i] = bad[i];
            }
        }
    } else if (tc.stress == CERT_SUBNORMAL_W) {
        const float w_pat[4][4] = { { 1e-40f, -1e-40f, 3e-39f, -1e-45f }, { 1.1754942e-38f, -1e-39f, 0.0f, 1e-45f },
                                    { -3e-39f, 0.0f, 1e-41f, 0.0f }, { 1e-45f, 1e-45f, 1e-45f, 1e-45f } };
        for (int64_t r = 0; r < n_rows; ++r) {
            for (int64_t h = 0; h < tc.n_head; ++h) {
                w_host[r * tc.n_head + h] = w_pat[(r % tc.n_batch) % 4][h % 4];
            }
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
    } else if (tc.stress == CERT_SIGNED_ZERO) {
        // per token (t % 4): w = {-1e-30, 0, 0, 0}: relu > 0 gives a tiny negative score (stored -0), relu = 0 gives +0;
        // {1e-7, -1e-7, 0, 0} and {-1e-7, 1e-7, -1e-7, 1e-7}: F16 subnormals of both signs and zeros; {-1e-30, 1e-30, -1e-30, 0}
        const float w_pat[4][4] = { { -1e-30f, 0.0f, 0.0f, 0.0f }, { 1e-7f, -1e-7f, 0.0f, 0.0f },
                                    { -1e-7f, 1e-7f, -1e-7f, 1e-7f }, { -1e-30f, 1e-30f, -1e-30f, 0.0f } };
        for (int64_t r = 0; r < n_rows; ++r) {
            for (int64_t h = 0; h < tc.n_head; ++h) {
                w_host[r * tc.n_head + h] = w_pat[(r % tc.n_batch) % 4][h % 4];
            }
        }
    } else if (tc.stress == CERT_FMA_TIE_1ULP || tc.stress == CERT_FMA_TIE_STEPS) {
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
            } else if (tc.stress == CERT_FMA_TIE_STEPS) {
                kr[0] = std::max(0.25f, 2.0f - float(p - tc.k_top - 1) / 1024.0f); // exact in F16: no key residual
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
    bool coarse_ok = true;
    s2_pa_stats graph_stats;
    g_s2_pa = {};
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
        if (!buf) {
            ggml_free(ctx);
            return false;
        }

        ggml_backend_tensor_set(q,       q_host.data(),     0, ggml_nbytes(q));
        ggml_backend_tensor_set(k_store, k_raw.data(),      0, k_bytes);
        ggml_backend_tensor_set(cells,   cells_host.data(), 0, ggml_nbytes(cells));
        ggml_backend_tensor_set(w,       w_host.data(),     0, ggml_nbytes(w));
        if (certified && tc.range_mask) {
            ggml_backend_tensor_set(m, m_range.data(), 0, ggml_nbytes(m));
        } else {
            ggml_backend_tensor_set(m, m_host.data(),  0, ggml_nbytes(m));
        }

        if (ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS) {
            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
            return false;
        }

        out_topk.resize(size_t(tc.k_top) * n_rows);
        ggml_backend_tensor_get(topk_t, out_topk.data(), 0, out_topk.size() * sizeof(int32_t));
        if (score_t) {
            out_score.resize(size_t(tc.n_pool) * n_rows);
            ggml_backend_tensor_get(score_t, out_score.data(), 0, out_score.size() * sizeof(float));
        }
        if (certified) {
            // The debug launches below must not count as evidence for the graph's dispatch.
            graph_stats = g_s2_pa;
            coarse_ok = cmp_coarse_v3(backend, topk_t, tc.name, tc.n_batch, n_rows, tc.n_pool, tc.k_top,
                                      tc.range_mask ? &m_range : nullptr, out_topk);
        }

        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
        return true;
    };

    std::vector<int32_t> ref_topk, got_topk;
    std::vector<float>   ref_score, dummy_score;
    if (!run_graph(false, ref_topk, ref_score)) return false;
    g_s2_pa = {};
    if (!run_graph(true,  got_topk, dummy_score)) return false;

    // Compare sorted live top-k sets per row (filtering !(ref_score > -inf) on stock, and p == -1 on certified).
    size_t set_mismatches = 0;
    size_t dup_errors     = 0;
    size_t inv_errors     = 0;
    size_t n_live         = 0;
    size_t n_live_upper   = 0; // live picks with pool id >= n_pool / 2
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
                n_live_upper += pg >= tc.n_pool / 2;
            }
        }
        n_live += live_got.size();
        std::sort(live_ref.begin(), live_ref.end());
        std::sort(live_got.begin(), live_got.end());
        for (size_t i = 1; i < live_got.size(); ++i) {
            if (live_got[i] == live_got[i - 1]) {
                ++dup_errors;
            }
        }
        if (live_ref != live_got) {
            ++set_mismatches;
            if (!pp && set_mismatches == 1) {
                fprintf(stderr, "  MISMATCH %s row=%ld: ref_live=%zu got_live=%zu\n",
                        tc.name, long(r), live_ref.size(), live_got.size());
            }
        }
    }

    const bool ok = (set_mismatches == 0 && dup_errors == 0 && inv_errors == 0);
    printf("%s %-28s: row_mis=%-4zu dup=%zu inv=%zu (rows=%ld k=%d pool=%ld live=%zu upper half=%zu)\n",
           ok ? "PASS" : "FAIL", tc.name, set_mismatches, dup_errors, inv_errors, long(n_rows), tc.k_top, long(tc.n_pool), n_live, n_live_upper);
    // the graph launch (unless captured) and the debug launches of cmp_coarse_v3 each give one line of each kind
    bool pa_ok = true;
    if (tc.need_pa && g_s2_pa_check) {
        const s2_pa_stats & st = g_s2_pa;
        pa_ok = st.lines > 0 && st.pa_rows > 0 && st.pa_ovf == 0 && st.pa_few == 0 && st.max_band != UINT32_MAX && st.max_band >= 2;
        printf("%s %-28s: P-A of qwen4.qsa_topk_stream2 in %d launches: pa_rows >= %u, pa_ovf %u, pa_few %u, max_band >= %u (Phase C)\n",
               pa_ok ? "PASS" : "FAIL", tc.name, st.lines, st.lines > 0 ? st.pa_rows : 0u, st.pa_ovf, st.pa_few,
               st.max_band != UINT32_MAX ? st.max_band : 0u);
    }
    if (pp) {
        const auto & st = g_s2_pa;
        const bool deep = tc.stress == CERT_CAUSAL_REAL;
        const bool want_pa32 = ggml_kperf_on(GGML_KPERF_QWEN4_QSA_PA32) && tc.n_pool <= 131072;
        if (graph_stats.coarse_pair != ggml_kperf_on(GGML_KPERF_QWEN4_QSA_COARSE_PAIR) || graph_stats.pa32 != want_pa32 ||
                (want_pa32 && tc.stress == CERT_NEGATIVE && !st.value_retry)) {
            fprintf(stderr, "FAIL %s: graph coarse_pair=%d pa32=%d value_retry=%d\n", tc.name,
                    graph_stats.coarse_pair, graph_stats.pa32, st.value_retry);
            return false;
        }
        // One uncaptured debug launch per variant. A captured graph need not emit stats.
        return ok && coarse_ok && g_s2_pa_check && st.lines >= 3 && st.lines <= 4 &&
               (!deep || (st.pa_rows > 0 && st.pa_rows <= n_rows && n_live == size_t(n_rows) * tc.k_top && n_live_upper > 0));
    }
    return raw_topk_check(tc, got_topk, n_rows) && ok && coarse_ok && pa_ok;
}

// qwen4.qsa_kcompact: the T < 8 indexer that reads pooled keys from persistent split tables (qs I8 [128, n_slot], d F16 [4, n_slot],
// groups of 4 slots) through per-pool codes (slot, -1 = k_table, -2 - slot = k_table and copy into slot).
// KCMP_SHIFT: pool p in slot p + 1, so no 4 pools of a chunk are one group in slot order.
enum kcmp_map { KCMP_ID, KCMP_GAP, KCMP_RAND, KCMP_SHIFT, KCMP_MIXED };

struct kcmp_cfg {
    const char * name;
    int64_t      n_batch;
    int64_t      n_pool;  // incl. n_pad padded entries (code -1, dummy cell)
    int64_t      n_pad;
    int64_t      n_cells;
    kcmp_map     map;
    bool         non_mono;
    bool         shared;  // some pools share one cell under different slots
    bool         range_mask;
    uint32_t     seed;
    int64_t      n_head   = 4;
    int64_t      slot_off = 0; // pool_slot starts this many I32 into its buffer
};

struct kcmp_fixture {
    static constexpr int64_t D  = 128;
    static constexpr int64_t QK = 32;
    static constexpr int64_t NB = D / QK;
    static constexpr size_t  BLK = 34;

    ggml_backend_t       backend = nullptr;
    ggml_backend_dev_t   dev     = nullptr;
    const kcmp_cfg     & tc;

    ggml_context *        pctx = nullptr;
    ggml_backend_buffer_t pbuf = nullptr;
    ggml_tensor * k_store = nullptr;
    ggml_tensor * t_qs    = nullptr;
    ggml_tensor * t_d     = nullptr;

    int64_t n_real = 0;
    int64_t n_slot = 0;
    size_t  row_bytes = 0;
    std::vector<int32_t> cells, slots;
    std::vector<uint8_t> k_raw;            // host copy of k_store
    std::vector<uint8_t> exp_qs, exp_d;    // expected table bytes
    std::mt19937 rng;

    kcmp_fixture(ggml_backend_t b, ggml_backend_dev_t d, const kcmp_cfg & c) : backend(b), dev(d), tc(c), rng(c.seed) {}
    ~kcmp_fixture() {
        if (pbuf) ggml_backend_buffer_free(pbuf);
        if (pctx) ggml_free(pctx);
    }

    // the pooled half of row c (the second D values of the 2*D row)
    uint8_t * pooled(int32_t c) { return k_raw.data() + size_t(c) * row_bytes + NB * BLK; }

    void rand_row(int32_t c) {
        std::uniform_real_distribution<float> dist(-1.5f, 1.5f);
        std::vector<float> f(2 * D);
        for (float & v : f) v = dist(rng);
        ggml_get_type_traits(GGML_TYPE_Q8_0)->from_float_ref(f.data(), k_raw.data() + size_t(c) * row_bytes, 2 * D);
    }

    bool init() {
        n_real = tc.n_pool - tc.n_pad;
        row_bytes = ggml_row_size(GGML_TYPE_Q8_0, 2 * D);
        cells.resize(tc.n_pool);
        slots.resize(tc.n_pool);
        std::uniform_int_distribution<int32_t> cdist(0, int32_t(tc.n_cells - 1));
        for (int64_t p = 0; p < n_real; ++p) {
            cells[p] = tc.non_mono ? cdist(rng) : int32_t((p * 4 + 3) % tc.n_cells);
            if (tc.shared && p > 0 && p % 7 == 0) {
                cells[p] = cells[p - 1];
            }
        }
        for (int64_t p = n_real; p < tc.n_pool; ++p) {
            cells[p] = cells[0]; // the dummy cell of the padded entries
        }
        if (tc.map == KCMP_ID || tc.map == KCMP_MIXED) {
            n_slot = n_real;
            for (int64_t p = 0; p < n_real; ++p) slots[p] = int32_t(p);
            if (tc.map == KCMP_MIXED) {
                // The mixed step refreshes pool 4*97. Keep adjacent uncached and out-of-order warm reads visible to all four tokens.
                GGML_ASSERT(n_real == 1024 && tc.range_mask && tc.n_batch == 4);
                slots[389] = -1;
                std::swap(slots[390], slots[391]);
            }
        } else if (tc.map == KCMP_GAP) {
            const int64_t region = n_real + 37;
            n_slot = 2 * region;
            for (int64_t p = 0; p < n_real; ++p) slots[p] = int32_t(p < n_real / 2 ? p : region + p);
        } else if (tc.map == KCMP_SHIFT) {
            n_slot = n_real + 1;
            for (int64_t p = 0; p < n_real; ++p) slots[p] = int32_t(p + 1);
        } else {
            n_slot = 2 * n_real + 5;
            std::vector<int32_t> perm(n_slot);
            for (int64_t i = 0; i < n_slot; ++i) perm[i] = int32_t(i);
            std::shuffle(perm.begin(), perm.end(), rng);
            for (int64_t p = 0; p < n_real; ++p) slots[p] = perm[p];
        }
        for (int64_t p = n_real; p < tc.n_pool; ++p) slots[p] = -1;
        n_slot = (n_slot + 3) / 4 * 4; // the tables hold whole groups of 4 slots

        ggml_init_params ip = { ggml_tensor_overhead() * 8, nullptr, true };
        pctx    = ggml_init(ip);
        k_store = ggml_new_tensor_2d(pctx, GGML_TYPE_Q8_0, 2 * D, tc.n_cells);
        t_qs    = ggml_new_tensor_2d(pctx, GGML_TYPE_I8,  D,  n_slot);
        t_d     = ggml_new_tensor_2d(pctx, GGML_TYPE_F16, NB, n_slot);
        pbuf    = ggml_backend_alloc_ctx_tensors(pctx, backend);
        if (!pbuf) {
            return false;
        }

        k_raw.resize(ggml_nbytes(k_store));
        for (int64_t c = 0; c < tc.n_cells; ++c) rand_row(int32_t(c));
        ggml_backend_tensor_set(k_store, k_raw.data(), 0, k_raw.size());

        // poison: NaN scales, so a slot read before its copy shows up in the scores
        exp_qs.assign(ggml_nbytes(t_qs), 0x5a);
        exp_d.resize(ggml_nbytes(t_d));
        for (size_t i = 0; i < exp_d.size(); i += 2) { exp_d[i] = 0x00; exp_d[i + 1] = 0x7e; }
        ggml_backend_tensor_set(t_qs, exp_qs.data(), 0, exp_qs.size());
        ggml_backend_tensor_set(t_d,  exp_d.data(),  0, exp_d.size());
        return true;
    }

    // one step: the compact op, the plain qwen4.qsa_indexer op and stock get_rows + lightning_indexer in one graph
    bool step(const std::vector<int32_t> & codes, std::vector<float> & out_cmp, std::vector<float> & out_vec, std::vector<float> & out_stock) {
        std::uniform_real_distribution<float> dist(-1.5f, 1.5f);
        std::uniform_real_distribution<float> wdist(0.05f, 0.25f);
        const int64_t T = tc.n_batch, H = tc.n_head;
        std::vector<float> q_h(D * H * T), w_h(H * T);
        for (float & v : q_h) v = dist(rng);
        for (float & v : w_h) v = wdist(rng);
        std::vector<ggml_fp16_t> m_h(tc.n_pool * T);
        std::vector<int32_t> m_r(2 * T);
        for (int64_t t = 0; t < T; ++t) {
            const int32_t p0 = int32_t((t & 1) ? n_real / 5 : 0);
            const int32_t nv = int32_t(std::max<int64_t>(0, n_real - p0 - (t % 5)));
            m_r[2 * t + 0] = p0;
            m_r[2 * t + 1] = nv;
            for (int64_t p = 0; p < tc.n_pool; ++p) {
                const bool vis = tc.range_mask ? (p >= p0 && p < p0 + nv) : (p < n_real && !((p > n_real - 16) && ((p + t) % 3 == 0)));
                m_h[t * tc.n_pool + p] = ggml_fp32_to_fp16(vis ? 0.0f : -INFINITY);
            }
        }

        ggml_init_params ip = { ggml_tensor_overhead() * 32 + ggml_graph_overhead(), nullptr, true };
        ggml_context * ctx = ggml_init(ip);
        ggml_tensor * q      = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, D, H, T, 1);
        ggml_tensor * k_pool = ggml_view_2d(ctx, k_store, D, tc.n_cells, k_store->nb[1], ggml_row_size(GGML_TYPE_Q8_0, D));
        ggml_tensor * c_t    = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, tc.n_pool);
        ggml_tensor * s_buf  = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, tc.n_pool + tc.slot_off);
        ggml_tensor * s_t    = ggml_view_1d(ctx, s_buf, tc.n_pool, tc.slot_off * sizeof(int32_t));
        ggml_tensor * w      = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, H, T, 1, 1);
        ggml_tensor * m16    = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, tc.n_pool, T, 1, 1);
        ggml_tensor * mr     = ggml_new_tensor_4d(ctx, GGML_TYPE_I32, 2, T, 1, 1);
        ggml_tensor * m      = tc.range_mask ? mr : m16;

        ggml_tensor * d_cmp = ggml_qwen4_try_qsa_indexer_kcmp(ctx, q, k_pool, c_t, w, m, t_qs, t_d, s_t);
        ggml_tensor * d_vec = ggml_qwen4_try_qsa_indexer(ctx, q, k_pool, c_t, w, m);
        if (!d_cmp || !ggml_backend_dev_supports_op(dev, d_cmp) || !d_vec || !ggml_backend_dev_supports_op(dev, d_vec)) {
            fprintf(stderr, "FAIL %s: op refused (kcmp %d, vec %d)\n", tc.name, d_cmp != nullptr, d_vec != nullptr);
            ggml_free(ctx);
            return false;
        }
        // the stock op runs n_head 4 only on the vec kernel (other head counts: refused or MMA); there d_vec is the reference
        ggml_tensor * d_stock = nullptr;
        if (H == 4) {
            ggml_tensor * gathered = ggml_reshape_3d(ctx, ggml_get_rows(ctx, k_pool, c_t), D, 1, tc.n_pool);
            d_stock = ggml_lightning_indexer(ctx, q, gathered, w, m16);
        }

        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, d_cmp);
        ggml_build_forward_expand(gf, d_vec);
        if (d_stock) {
            ggml_build_forward_expand(gf, d_stock);
        }
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
        ggml_backend_tensor_set(q,   q_h.data(),   0, ggml_nbytes(q));
        ggml_backend_tensor_set(c_t, cells.data(), 0, ggml_nbytes(c_t));
        ggml_backend_tensor_set(s_t, codes.data(), 0, ggml_nbytes(s_t));
        if ((reinterpret_cast<uintptr_t>(s_t->data) % 16 == 0) != (tc.slot_off % 4 == 0)) {
            fprintf(stderr, "FAIL %s: pool_slot alignment is not the one the case asks for\n", tc.name);
            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
            return false;
        }
        ggml_backend_tensor_set(w,   w_h.data(),   0, ggml_nbytes(w));
        ggml_backend_tensor_set(m16, m_h.data(),   0, ggml_nbytes(m16));
        ggml_backend_tensor_set(mr,  m_r.data(),   0, ggml_nbytes(mr));
        ggml_backend_graph_compute(backend, gf);

        const size_t n = size_t(tc.n_pool) * T;
        out_cmp.resize(n);
        out_vec.resize(n);
        out_stock.resize(n);
        ggml_backend_tensor_get(d_cmp,   out_cmp.data(),   0, n * sizeof(float));
        ggml_backend_tensor_get(d_vec,   out_vec.data(),   0, n * sizeof(float));
        if (d_stock) {
            ggml_backend_tensor_get(d_stock, out_stock.data(), 0, n * sizeof(float));
        } else {
            out_stock = out_vec;
        }
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);

        // the copies the step made, in the host model of the tables
        for (int64_t p = 0; p < tc.n_pool; ++p) {
            if (codes[p] <= -2) {
                const int64_t slot = -2 - int64_t(codes[p]);
                const uint8_t * src = pooled(cells[p]);
                for (int64_t b = 0; b < NB; ++b) {
                    std::memcpy(&exp_d[(slot * NB + b) * 2], src + b * BLK, 2);
                    std::memcpy(&exp_qs[slot * D + b * QK], src + b * BLK + 2, QK);
                }
            }
        }
        return true;
    }

    // exp_qs / exp_d hold slot after slot; the device tables hold groups of 4 slots (ggml_qwen4_try_qsa_indexer_kcmp)
    size_t table_mismatches() {
        std::vector<uint8_t> qs(exp_qs.size()), d(exp_d.size());
        ggml_backend_tensor_get(t_qs, qs.data(), 0, qs.size());
        ggml_backend_tensor_get(t_d,  d.data(),  0, d.size());
        size_t bad = 0;
        for (int64_t s = 0; s < n_slot; ++s) {
            const int64_t g = s / 4, j = s % 4;
            bool same = true;
            for (int64_t i = 0; i < D; ++i) {
                same &= qs[g * 4 * D + (i / 4) * 16 + j * 4 + i % 4] == exp_qs[s * D + i];
            }
            for (int64_t b = 0; b < NB; ++b) {
                same &= std::memcmp(&d[(g * 4 * NB + b * 4 + j) * 2], &exp_d[(s * NB + b) * 2], 2) == 0;
            }
            bad += !same;
        }
        return bad;
    }

    void upload_row(int32_t c) {
        ggml_backend_tensor_set(k_store, k_raw.data() + size_t(c) * row_bytes, size_t(c) * row_bytes, row_bytes);
    }
};

static size_t kcmp_bit_diffs(const std::vector<float> & a, const std::vector<float> & b) {
    size_t n = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        n += std::memcmp(&a[i], &b[i], sizeof(float)) != 0;
    }
    return n;
}

static bool run_kcmp_case(ggml_backend_t backend, ggml_backend_dev_t dev, const kcmp_cfg & tc) {
    kcmp_fixture fx(backend, dev, tc);
    if (!fx.init()) {
        fprintf(stderr, "FAIL %s: allocation\n", tc.name);
        return false;
    }
    bool ok = true;
    std::vector<float> o_cmp, o_vec, o_stock;
    std::vector<int32_t> codes(tc.n_pool);
    auto check = [&](const char * what, bool expect_equal) {
        const size_t dv = kcmp_bit_diffs(o_cmp, o_vec);
        const size_t ds = kcmp_bit_diffs(o_cmp, o_stock);
        const size_t tb = fx.table_mismatches();
        const bool   pass = (expect_equal ? (dv == 0 && ds == 0) : (dv > 0)) && tb == 0;
        printf("%s %-30s %-10s: diffs vs vec=%-6zu vs stock=%-6zu table slot mismatches=%zu%s\n",
               pass ? "PASS" : "FAIL", tc.name, what, dv, ds, tb, expect_equal ? "" : " (stale slot must differ)");
        ok &= pass;
    };
    auto set_codes = [&](auto && refresh) {
        int64_t n_ref = 0;
        for (int64_t p = 0; p < tc.n_pool; ++p) {
            const int32_t s = fx.slots[p];
            const bool r = s >= 0 && refresh(p);
            codes[p] = s < 0 ? -1 : (r ? -2 - s : s);
            n_ref += r;
        }
        return n_ref;
    };

    // 1. cold: every pool copies its row
    set_codes([](int64_t) { return true; });
    ok &= fx.step(codes, o_cmp, o_vec, o_stock);
    check("cold", true);
    // 2. warm: every pool reads its slot
    set_codes([](int64_t) { return false; });
    ok &= fx.step(codes, o_cmp, o_vec, o_stock);
    check("warm", true);
    // 3. mixed: rewrite about 1% of the pooled rows, flag the pools that use them
    std::vector<uint8_t> changed(tc.n_cells, 0);
    for (int64_t p = 0; p < fx.n_real; p += 97) {
        changed[fx.cells[p]] = 1;
    }
    for (int64_t c = 0; c < tc.n_cells; ++c) {
        if (changed[c]) {
            fx.rand_row(int32_t(c));
            fx.upload_row(int32_t(c));
        }
    }
    const int64_t n_mixed = set_codes([&](int64_t p) { return changed[fx.cells[p]] != 0; });
    if (tc.map == KCMP_MIXED) {
        GGML_ASSERT(codes[388] == -390 && codes[389] == -1 && codes[390] == 391 && codes[391] == 390);
    }
    ok &= fx.step(codes, o_cmp, o_vec, o_stock);
    check("mixed", true);
    // 4. negative control: a rewritten row that is not flagged keeps the old copy
    int64_t p_neg = -1;
    for (int64_t p = fx.n_real / 2; p < fx.n_real && p_neg < 0; ++p) {
        int64_t users = 0;
        for (int64_t p2 = 0; p2 < fx.n_real; ++p2) users += fx.cells[p2] == fx.cells[p];
        if (users == 1 && fx.cells[p] != fx.cells[0]) p_neg = p;
    }
    if (p_neg >= 0) {
        fx.rand_row(fx.cells[p_neg]);
        fx.upload_row(fx.cells[p_neg]);
        set_codes([](int64_t) { return false; });
        ok &= fx.step(codes, o_cmp, o_vec, o_stock);
        check("stale", false);
        // 5. flag it: equal again, and only its slot changes in the tables
        set_codes([&](int64_t p) { return p == p_neg; });
        ok &= fx.step(codes, o_cmp, o_vec, o_stock);
        check("reflag", true);
    }
    printf("     %-30s n_pool=%ld (pad %ld) T=%ld H=%ld slots=%ld pool_slot+%ld mixed refresh=%ld\n",
           tc.name, long(tc.n_pool), long(tc.n_pad), long(tc.n_batch), long(tc.n_head), long(fx.n_slot), long(tc.slot_off), long(n_mixed));
    return ok;
}

static bool check_f16_compact(ggml_backend_t backend, ggml_backend_dev_t dev, int pools, int pad, kcmp_map map) {
    constexpr int D = 128, H = 4;
    const int real = pools - pad;
    const int n_slot = (real + (map == KCMP_SHIFT) + 3) / 4 * 4;
    const int n_cells = 4 * real;
    const int off = map == KCMP_SHIFT ? 1 : 0;
    ggml_context_ptr arena(ggml_init({ ggml_tensor_overhead() * 32 + ggml_graph_overhead(), nullptr, true }));
    ggml_context * ctx = arena.get();
    if (!ctx) {
        return false;
    }
    ggml_tensor * q     = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D, H);
    ggml_tensor * w     = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
    ggml_tensor * mask  = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 2);
    ggml_tensor * store = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, 2 * D, n_cells);
    ggml_tensor * k     = ggml_view_2d(ctx, store, D, n_cells, store->nb[1], D * sizeof(ggml_fp16_t));
    ggml_tensor * cells = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, pools);
    ggml_tensor * table = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, D, n_slot);
    ggml_tensor * codes = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, pools + off);
    ggml_tensor * slots = ggml_view_1d(ctx, codes, pools, off * sizeof(int32_t));
    ggml_tensor * cmp   = ggml_qwen4_try_qsa_indexer_kcmp(ctx, q, k, cells, w, mask, table, nullptr, slots);
    ggml_tensor * vec   = ggml_qwen4_try_qsa_indexer(ctx, q, k, cells, w, mask);
    if (!cmp || !vec || cmp->src[5] != table || cmp->src[6] != slots || cmp->src[7] || !ggml_qwen4_is_qsa_indexer_kcmp(cmp) ||
            !ggml_backend_dev_supports_op(dev, cmp) || !ggml_backend_dev_supports_op(dev, vec)) {
        return false;
    }
    if (ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_CPU) {
        ggml_tensor * q_pad = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, D * H + 1);
        ggml_tensor * m_pad = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 3);
        ggml_tensor * q_off = ggml_view_2d(ctx, q_pad, D, H, D * sizeof(float), sizeof(float));
        ggml_tensor * m_off = ggml_view_1d(ctx, m_pad, 2, sizeof(int32_t));
        auto refused = [&](ggml_tensor * query, ggml_tensor * range) {
            auto * op = ggml_qwen4_try_qsa_indexer_kcmp(ctx, query, k, cells, w, range, table, nullptr, slots);
            return op && !ggml_backend_dev_supports_op(dev, op);
        };
        if (!refused(q_off, mask) || !refused(q, m_off)) {
            return false;
        }
    }
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, cmp);
    ggml_build_forward_expand(gf, vec);
    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx, backend));
    if (!buf) {
        return false;
    }

    std::mt19937 rng(601 + pools);
    std::uniform_real_distribution<float> dist(-1.5f, 1.5f);
    std::vector<float> q_h(D * H), a(pools), b(pools);
    std::generate(q_h.begin(), q_h.end(), [&]() { return dist(rng); });
    for (int h = 0; h < H; ++h) {
        q_h[h * D] = 1.0f;
    }
    const float w_h[H] = { 0.125f, 0.25f, 0.5f, 0.125f };
    std::vector<int32_t> ids(pools), slot(real), code(pools, -1);
    std::iota(slot.begin(), slot.end(), off);
    for (int p = 0; p < real; ++p) {
        ids[p] = 4 * p + 3;
    }
    if (map == KCMP_RAND) {
        std::shuffle(slot.begin(), slot.end(), rng);
        std::shuffle(ids.begin(), ids.begin() + real, rng);
        ids[5] = ids[4]; // shared representative, distinct compact slots
    }
    std::vector<ggml_fp16_t> raw(2 * D * n_cells, 0x7e01), expected(D * n_slot, 0xffff), got(D * n_slot);
    auto row = [&](int p) { return raw.data() + (2 * ids[p] + 1) * D; };
    for (int p = 0; p < real; ++p) {
        ggml_fp16_t * r = row(p);
        for (int j = 0; j < D; ++j) {
            r[j] = ggml_fp32_to_fp16(dist(rng));
        }
        r[1] = 0x8000; // -0 and +0 must survive the copy
        r[2] = 0;
        code[p] = -2 - slot[p];
    }
    row(0)[0] = 0x7e35; // masked NaN payload
    row(1)[0] = 0x7c00; // masked positive infinity
    for (int p : { 2, 3, 4 }) {
        std::fill_n(row(p), D, 0);
        row(p)[0] = ggml_fp32_to_fp16(1.0f);
    }
    ggml_backend_tensor_set(store, raw.data(), 0, ggml_nbytes(store));
    ggml_backend_tensor_set(q, q_h.data(), 0, ggml_nbytes(q));
    ggml_backend_tensor_set(w, w_h, 0, ggml_nbytes(w));
    ggml_backend_tensor_set(cells, ids.data(), 0, ggml_nbytes(cells));
    ggml_backend_tensor_memset(table, 0xff, 0, ggml_nbytes(table));
    auto rewrite = [&](int p, float value) {
        row(p)[0] = ggml_fp32_to_fp16(value);
        ggml_backend_tensor_set(store, row(p), (row(p) - raw.data()) * sizeof(ggml_fp16_t), D * sizeof(ggml_fp16_t));
    };
    auto step = [&](const char * phase, bool stale = false, bool empty = false) {
        const int32_t range[2] = { 2, empty ? 0 : real - 2 };
        ggml_backend_tensor_set(mask, range, 0, sizeof(range));
        ggml_backend_tensor_set(slots, code.data(), 0, ggml_nbytes(slots));
        ggml_backend_tensor_memset(cmp, 0xff, 0, ggml_nbytes(cmp));
        ggml_backend_tensor_memset(vec, 0xff, 0, ggml_nbytes(vec));
        if (ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS) {
            return false;
        }
        ggml_backend_tensor_get(cmp, a.data(), 0, ggml_nbytes(cmp));
        ggml_backend_tensor_get(vec, b.data(), 0, ggml_nbytes(vec));
        ggml_backend_tensor_get(table, got.data(), 0, ggml_nbytes(table));
        for (int p = 0; p < pools; ++p) {
            if (code[p] <= -2) {
                std::copy_n(row(p), D, expected.data() + slot[p] * D);
            }
            if ((empty || p < 2 || p >= real) ? a[p] != -INFINITY : !std::isfinite(a[p])) {
                return false;
            }
        }
        const size_t diffs = kcmp_bit_diffs(a, b);
        const bool ok = got == expected && diffs == size_t(stale) && (!stale || (a[3] == 1.0f && b[3] == 3.0f));
        printf("%s F16_COMPACT pools=%d phase=%s diffs=%zu table_ok=%d\n", ok ? "PASS" : "FAIL", pools, phase, diffs, int(got == expected));
        return ok;
    };
    if (!step("cold")) return false;
    std::copy(slot.begin(), slot.end(), code.begin());
    if (!step("warm")) return false;
    rewrite(2, 2.0f);
    rewrite(4, 4.0f);
    code[2] = -1; // visible canonical read, leave the old slot untouched
    code[4] = -2 - slot[4];
    if (ids[5] == ids[4]) code[5] = -2 - slot[5];
    if (!step("mixed") || a[2] != 2.0f || a[4] != 4.0f) return false;
    code[4] = slot[4];
    code[5] = slot[5];
    rewrite(3, 3.0f);
    if (!step("stale", true)) return false;
    code[2] = -2 - slot[2];
    code[3] = -2 - slot[3];
    if (!step("reflag") || a[3] != 3.0f) return false;
    std::copy(slot.begin(), slot.end(), code.begin());
    return step("empty", false, true);
}

static bool run_f16_compact(ggml_backend_t backend, ggml_backend_dev_t dev) {
    if (!ggml_kperf_trace(GGML_KPERF_QWEN4_QSA_INDEXER) || !ggml_kperf_trace(GGML_KPERF_QWEN4_QSA_KCOMPACT)) {
        return false;
    }
    if (!check_f16_compact(backend, dev, 1027, 0, KCMP_SHIFT) ||
        !check_f16_compact(backend, dev, 4097, 3, KCMP_RAND) ||
        !check_f16_compact(backend, dev, 131136, 64, KCMP_ID)) {
        return false;
    }
    auto refused = [&](const char * name, int h, int t, int streams, ggml_type type, int width, int n_slot, bool stride, bool scales, bool dense) {
        ggml_context_ptr arena(ggml_init({ ggml_tensor_overhead() * 16, nullptr, true }));
        ggml_context * ctx = arena.get();
        if (!ctx) return false;
        ggml_tensor * q     = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 128, h, t, streams);
        ggml_tensor * k     = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, 128, 1024);
        ggml_tensor * cells = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 256);
        ggml_tensor * w     = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, h, t, 1, streams);
        ggml_tensor * mask  = ggml_new_tensor_2d(ctx, dense ? GGML_TYPE_F16 : GGML_TYPE_I32, dense ? 256 : 2, t);
        ggml_tensor * table = ggml_new_tensor_2d(ctx, type, stride ? 2 * width : width, n_slot);
        if (stride) table = ggml_view_2d(ctx, table, width, n_slot, table->nb[1], 0);
        ggml_tensor * d     = scales ? ggml_new_tensor_2d(ctx, GGML_TYPE_F16, 4, n_slot) : nullptr;
        ggml_tensor * slots = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 256);
        const bool ok = !ggml_qwen4_try_qsa_indexer_kcmp(ctx, q, k, cells, w, mask, table, d, slots);
        printf("%s F16_COMPACT guard=%s\n", ok ? "PASS" : "FAIL", name);
        return ok;
    };
    return refused("type",    4, 1, 1, GGML_TYPE_BF16, 128, 256, false, false, false) &&
           refused("scale",   4, 1, 1, GGML_TYPE_F16,  128, 256, false, true,  false) &&
           refused("width",   4, 1, 1, GGML_TYPE_F16,   64, 256, false, false, false) &&
           refused("slots",   4, 1, 1, GGML_TYPE_F16,  128, 255, false, false, false) &&
           refused("stride",  4, 1, 1, GGML_TYPE_F16,  128, 256, true,  false, false) &&
           refused("dense",   4, 1, 1, GGML_TYPE_F16,  128, 256, false, false, true)  &&
           refused("tokens",  4, 2, 1, GGML_TYPE_F16,  128, 256, false, false, false) &&
           refused("heads",   2, 1, 1, GGML_TYPE_F16,  128, 256, false, false, false) &&
           refused("streams", 4, 1, 2, GGML_TYPE_F16,  128, 256, false, false, false);
}

static bool run_kcmp_guards(ggml_backend_t backend, ggml_backend_dev_t dev) {
    bool all_ok = true;
    struct gcfg {
        const char * name;
        ggml_type kt = GGML_TYPE_Q8_0;
        int64_t   T = 4, n_stream = 1;
        ggml_type qs_type = GGML_TYPE_I8;
        int64_t   qs_ne0 = 128;
        bool      qs_strided = false;
        int64_t   d_ne0 = 4, d_ne1_delta = 0;
        ggml_type slot_type = GGML_TYPE_I32;
        int64_t   slot_delta = 0;
        int64_t   n_slot = 1024;
    };
    auto check = [&](const gcfg & g) {
        ggml_init_params p = { ggml_tensor_overhead() * 16, nullptr, true };
        ggml_context * ctx = ggml_init(p);
        const int64_t n_pool = 256;
        ggml_tensor * q     = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 128, 4, g.T, g.n_stream);
        ggml_tensor * k     = ggml_new_tensor_2d(ctx, g.kt, 128, 1024);
        ggml_tensor * cells = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_pool);
        ggml_tensor * w     = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 4, g.T, 1, g.n_stream);
        ggml_tensor * m     = ggml_new_tensor_4d(ctx, GGML_TYPE_I32, 2, g.T, 1, 1);
        ggml_tensor * qs    = g.qs_strided
            ? ggml_view_2d(ctx, ggml_new_tensor_2d(ctx, g.qs_type, 2 * g.qs_ne0, g.n_slot), g.qs_ne0, g.n_slot, 2 * g.qs_ne0, 0)
            : ggml_new_tensor_2d(ctx, g.qs_type, g.qs_ne0, g.n_slot);
        ggml_tensor * d     = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, g.d_ne0, g.n_slot + g.d_ne1_delta);
        ggml_tensor * slot  = ggml_new_tensor_1d(ctx, g.slot_type, n_pool + g.slot_delta);
        ggml_tensor * cand  = ggml_qwen4_try_qsa_indexer_kcmp(ctx, q, k, cells, w, m, qs, d, slot);
        const bool refused  = (cand == nullptr) || !ggml_backend_dev_supports_op(dev, cand);
        printf("%s guard %-24s: %s\n", refused ? "PASS" : "FAIL", g.name, refused ? "refused cleanly" : "ACCEPTED UNEXPECTEDLY");
        ggml_free(ctx);
        all_ok &= refused;
    };
    gcfg g;
    g = {}; g.name = "kcmp_k_f16";       g.kt = GGML_TYPE_F16;  check(g);
    g = {}; g.name = "kcmp_k_bf16";      g.kt = GGML_TYPE_BF16; check(g);
    g = {}; g.name = "kcmp_k_f32";       g.kt = GGML_TYPE_F32;  check(g);
    g = {}; g.name = "kcmp_T8";          g.T = 8;               check(g);
    g = {}; g.name = "kcmp_streams2";    g.n_stream = 2;        check(g);
    g = {}; g.name = "kcmp_qs_i32";      g.qs_type = GGML_TYPE_I32; g.qs_ne0 = 32; check(g);
    g = {}; g.name = "kcmp_qs_ne0_64";   g.qs_ne0 = 64;         check(g);
    g = {}; g.name = "kcmp_qs_nb1";      g.qs_strided = true;   check(g);
    g = {}; g.name = "kcmp_d_ne0_8";     g.d_ne0 = 8;           check(g);
    g = {}; g.name = "kcmp_d_ne1";       g.d_ne1_delta = -1;    check(g);
    g = {}; g.name = "kcmp_slot_i64";    g.slot_type = GGML_TYPE_I64; check(g);
    g = {}; g.name = "kcmp_slot_len";    g.slot_delta = -1;     check(g);
    g = {}; g.name = "kcmp_n_slot_max";  g.n_slot = int64_t(INT32_MAX) + 1; check(g);
    g = {}; g.name = "kcmp_n_slot_mod4"; g.n_slot = 1022;      check(g);
    // the largest slot count the codes allow is accepted
    {
        ggml_init_params p = { ggml_tensor_overhead() * 16, nullptr, true };
        ggml_context * ctx = ggml_init(p);
        const int64_t n_slot = int64_t(INT32_MAX) - 3; // the largest multiple of 4 that is at most INT32_MAX - 2
        ggml_tensor * cand = ggml_qwen4_try_qsa_indexer_kcmp(ctx,
                ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 128, 4, 1, 1), ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, 128, 1024),
                ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 256), ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 4, 1, 1, 1),
                ggml_new_tensor_4d(ctx, GGML_TYPE_I32, 2, 1, 1, 1), ggml_new_tensor_2d(ctx, GGML_TYPE_I8, 128, n_slot),
                ggml_new_tensor_2d(ctx, GGML_TYPE_F16, 4, n_slot), ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 256));
        const bool accepted = cand != nullptr && ggml_backend_dev_supports_op(dev, cand);
        printf("%s guard %-24s: %s\n", accepted ? "PASS" : "FAIL", "kcmp_n_slot_limit", accepted ? "accepted" : "REFUSED UNEXPECTEDLY");
        ggml_free(ctx);
        all_ok &= accepted;
    }
    // allocated tables: 16 B group loads of qs and 8 B loads of d need aligned table data
    for (int off = 0; off < 3; ++off) {
        ggml_init_params p = { ggml_tensor_overhead() * 16, nullptr, true };
        ggml_context * ctx = ggml_init(p);
        const int64_t n_slot = 64;
        ggml_tensor * qs_buf = ggml_new_tensor_1d(ctx, GGML_TYPE_I8,  128 * n_slot + 16);
        ggml_tensor * d_buf  = ggml_new_tensor_1d(ctx, GGML_TYPE_F16, 4 * n_slot + 8);
        ggml_tensor * qs = ggml_view_2d(ctx, qs_buf, 128, n_slot, 128,   off == 1 ? 4 : 0);
        ggml_tensor * d  = ggml_view_2d(ctx, d_buf,  4,   n_slot, 4 * 2, off == 2 ? 2 : 0);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
        ggml_tensor * cand = ggml_qwen4_try_qsa_indexer_kcmp(ctx,
                ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 128, 4, 1, 1), ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, 128, 1024),
                ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 256), ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 4, 1, 1, 1),
                ggml_new_tensor_4d(ctx, GGML_TYPE_I32, 2, 1, 1, 1), qs, d, ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 256));
        const bool supported = buf != nullptr && cand != nullptr && ggml_backend_dev_supports_op(dev, cand);
        const bool pass = off == 0 ? supported : !supported;
        const char * name = off == 0 ? "kcmp_tables_aligned" : (off == 1 ? "kcmp_qs_data_off4" : "kcmp_d_data_off2");
        printf("%s guard %-24s: %s\n", pass ? "PASS" : "FAIL", name,
               off == 0 ? (supported ? "accepted" : "REFUSED UNEXPECTEDLY") : (supported ? "ACCEPTED UNEXPECTEDLY" : "refused cleanly"));
        if (buf) {
            ggml_backend_buffer_free(buf);
        }
        ggml_free(ctx);
        all_ok &= pass;
    }
    return all_ok;
}

// GGML_KPERF_OFF=qwen4.qsa_kcompact or qwen4.qsa_indexer: the compact op must be refused (also at the 512k context decode shape)
static bool run_kcmp_off(ggml_backend_dev_t dev) {
    struct { int64_t n_pool, n_cells, n_slot; } shapes[] = { { 256, 1024, 512 }, { 131136, 524288, 131072 } };
    bool all_refused = true;
    for (const auto & s : shapes) {
        ggml_init_params p = { ggml_tensor_overhead() * 16, nullptr, true };
        ggml_context * ctx = ggml_init(p);
        ggml_tensor * cand = ggml_qwen4_try_qsa_indexer_kcmp(ctx,
                ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 128, 4, 1, 1), ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, 128, s.n_cells),
                ggml_new_tensor_1d(ctx, GGML_TYPE_I32, s.n_pool), ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 4, 1, 1, 1),
                ggml_new_tensor_4d(ctx, GGML_TYPE_I32, 2, 1, 1, 1), ggml_new_tensor_2d(ctx, GGML_TYPE_I8, 128, s.n_slot),
                ggml_new_tensor_2d(ctx, GGML_TYPE_F16, 4, s.n_slot), ggml_new_tensor_1d(ctx, GGML_TYPE_I32, s.n_pool));
        const bool refused = cand == nullptr || !ggml_backend_dev_supports_op(dev, cand);
        printf("%s kcmp off n_pool=%ld: %s\n", refused ? "PASS" : "FAIL", long(s.n_pool), refused ? "refused cleanly" : "ACCEPTED UNEXPECTEDLY");
        ggml_free(ctx);
        all_refused &= refused;
    }
    return all_refused;
}

static void run_kcmp_bench(ggml_backend_t backend, ggml_backend_dev_t dev) {
    printf("\n=== LATENCY: qwen4.qsa_indexer (vec) vs qwen4.qsa_kcompact (warm, 100%% refresh), T=1, range mask ===\n");
    printf("%8s | %9s %9s %9s\n", "n_pool", "vec(ms)", "warm(ms)", "copy(ms)");
    constexpr int64_t D = 128;
    for (const int64_t n_pool : { int64_t(26240), int64_t(50240) }) {
        const int64_t n_cells = n_pool * 4;
        std::vector<int32_t> cells_h(n_pool), slot_h(n_pool), copy_h(n_pool);
        for (int64_t p = 0; p < n_pool; ++p) {
            cells_h[p] = int32_t(p * 4 + 3);
            slot_h[p]  = int32_t(p);
            copy_h[p]  = int32_t(-2 - p);
        }
        const int32_t m_r[2] = { 0, int32_t(n_pool - 64) };
        ggml_init_params ip = { ggml_tensor_overhead() * 32 + 3 * ggml_graph_overhead(), nullptr, true };
        ggml_context * ctx = ggml_init(ip);
        ggml_tensor * q       = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, D, 4, 1, 1);
        ggml_tensor * k_store = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, 2 * D, n_cells);
        ggml_tensor * k_pool  = ggml_view_2d(ctx, k_store, D, n_cells, k_store->nb[1], ggml_row_size(GGML_TYPE_Q8_0, D));
        ggml_tensor * cells   = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_pool);
        ggml_tensor * s_warm  = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_pool);
        ggml_tensor * s_copy  = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_pool);
        ggml_tensor * w       = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 4, 1, 1, 1);
        ggml_tensor * m       = ggml_new_tensor_4d(ctx, GGML_TYPE_I32, 2, 1, 1, 1);
        ggml_tensor * qs      = ggml_new_tensor_2d(ctx, GGML_TYPE_I8,  D, n_pool);
        ggml_tensor * dd      = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, 4, n_pool);
        ggml_tensor * d_vec   = ggml_qwen4_try_qsa_indexer(ctx, q, k_pool, cells, w, m);
        ggml_tensor * d_warm  = ggml_qwen4_try_qsa_indexer_kcmp(ctx, q, k_pool, cells, w, m, qs, dd, s_warm);
        ggml_tensor * d_copy  = ggml_qwen4_try_qsa_indexer_kcmp(ctx, q, k_pool, cells, w, m, qs, dd, s_copy);
        if (!d_vec || !d_warm || !d_copy) {
            ggml_free(ctx);
            return;
        }
        ggml_cgraph * g_vec  = ggml_new_graph(ctx);
        ggml_cgraph * g_warm = ggml_new_graph(ctx);
        ggml_cgraph * g_copy = ggml_new_graph(ctx);
        ggml_build_forward_expand(g_vec,  d_vec);
        ggml_build_forward_expand(g_warm, d_warm);
        ggml_build_forward_expand(g_copy, d_copy);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
        ggml_backend_buffer_clear(buf, 0);
        ggml_backend_tensor_set(cells,  cells_h.data(), 0, ggml_nbytes(cells));
        ggml_backend_tensor_set(s_warm, slot_h.data(),  0, ggml_nbytes(s_warm));
        ggml_backend_tensor_set(s_copy, copy_h.data(),  0, ggml_nbytes(s_copy));
        ggml_backend_tensor_set(m,      m_r,            0, ggml_nbytes(m));
        auto time_graph = [&](ggml_cgraph * gf) {
            for (int i = 0; i < 5; ++i) ggml_backend_graph_compute(backend, gf);
            ggml_backend_synchronize(backend);
            const int iters = 50;
            const auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < iters; ++i) ggml_backend_graph_compute(backend, gf);
            ggml_backend_synchronize(backend);
            const auto t1 = std::chrono::steady_clock::now();
            return std::chrono::duration<double, std::milli>(t1 - t0).count() / iters;
        };
        const double t_vec  = time_graph(g_vec);
        const double t_copy = time_graph(g_copy);
        const double t_warm = time_graph(g_warm);
        printf("%8ld | %9.4f %9.4f %9.4f\n", long(n_pool), t_vec, t_warm, t_copy);
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
        GGML_UNUSED(dev);
    }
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
        { 126976, 1024, GGML_TYPE_Q8_0 },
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

// time of the coarse kernel (stage 2 of qwen4.qsa_indexer_topk, events) with cert_v2, qwen4.qsa_coarse_v3, v3w (v3 without its
// epilogue: no s_coarse stores, outputs not valid; the ceiling of the WMMA part), v3e (v3 with qwen4.qsa_coarse_epi) and, timing only,
// v3 and v3e without the group maxima (v3-g, v3e-g), through the debug hook; Q8_0 keys, a full range mask as at depth; median of the
// calls of 3 alternating rounds; TF/s = 2 * T * 4 * 128 * n_pool / time
static void run_coarse_bench(ggml_backend_t backend, ggml_backend_dev_t dev, const int64_t only_pool = 0, const int64_t only_T = 0) {
    if (!g_topk_debug) {
        return;
    }
    printf("\n=== LATENCY: coarse kernel of qwen4.qsa_indexer_topk, cert_v2 vs qwen4.qsa_coarse_v3 (Q8_0, range mask, stage 2 time) ===\n");
    printf("%8s %6s | %8s %8s %8s %8s %8s %8s | %9s %9s | %5s %5s %5s %5s (TF/s)\n", "n_pool", "T", "v2(ms)", "v3(ms)", "v3w(ms)",
           "v3e(ms)", "v3-g(ms)", "v3e-g(ms)", "v2-v3(ms)", "v3-v3e(ms)", "v2", "v3", "v3w", "v3e");
    struct bcfg { int64_t n_pool; int64_t T; };
    std::vector<bcfg> cfgs = {
        {  50176, 1024 }, { 126976, 1024 }, { 127616, 1024 },
        {   4096, 1024 }, {   8192, 1024 }, {  26240, 1024 },
        {  50176,    8 }, {  50176,   16 }, {  50176,   32 }, {  50176,   48 }, {  50176,   64 }, {  50176,  256 },
        { 126976,    8 }, { 126976,   16 }, { 126976,   48 }, { 126976,  256 },
        {   2048,    8 }, {   2048,   16 }, {   2048,   48 }, {   2048,  1024 },
        {   4096,    8 }, {   4096,   16 }, {   4096,   48 }, {   8192,    8 }, {   8192,   16 },
    };
    if (only_pool > 0) {
        cfgs = { { only_pool, only_T } };
    }
    constexpr int64_t D = 128;
    for (const auto & bc : cfgs) {
        const int64_t n_cells = bc.n_pool * 4;
        std::mt19937 rng(778);
        std::normal_distribution<float> nd(0.0f, 0.5f);
        std::vector<float> q_h(D * 4 * bc.T);
        for (float & v : q_h) v = nd(rng);
        std::vector<float> k_f32(2 * D * n_cells);
        for (float & v : k_f32) v = nd(rng);
        const size_t k_bytes = ggml_row_size(GGML_TYPE_Q8_0, 2 * D) * n_cells;
        std::vector<uint8_t> k_raw(k_bytes);
        ggml_get_type_traits(GGML_TYPE_Q8_0)->from_float_ref(k_f32.data(), k_raw.data(), k_f32.size());
        std::vector<int32_t> cells_h(bc.n_pool);
        for (int64_t p = 0; p < bc.n_pool; ++p) cells_h[p] = int32_t(p * 4 + 3);
        std::vector<float> w_h(4 * bc.T, 1.0f / std::sqrt(128.0f));
        std::vector<int32_t> m_h(2 * bc.T);
        for (int64_t t = 0; t < bc.T; ++t) {
            m_h[2 * t + 0] = 0;
            m_h[2 * t + 1] = int32_t(bc.n_pool);
        }

        ggml_init_params p = { ggml_tensor_overhead() * 32 + ggml_graph_overhead(), nullptr, true };
        ggml_context * ctx = ggml_init(p);
        ggml_tensor * q       = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, D, 4, bc.T, 1);
        ggml_tensor * k_store = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, 2 * D, n_cells);
        ggml_tensor * k_pool  = ggml_view_2d(ctx, k_store, D, n_cells, k_store->nb[1], ggml_row_size(GGML_TYPE_Q8_0, D));
        ggml_tensor * cells   = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, bc.n_pool);
        ggml_tensor * w       = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 4, bc.T, 1, 1);
        ggml_tensor * m       = ggml_new_tensor_4d(ctx, GGML_TYPE_I32, 2, bc.T, 1, 1);
        ggml_tensor * dst     = ggml_qwen4_try_qsa_indexer_topk(ctx, q, k_pool, cells, w, m, 512);
        if (!dst || !ggml_backend_dev_supports_op(dev, dst)) {
            printf("%8ld %6ld | refused\n", long(bc.n_pool), long(bc.T));
            ggml_free(ctx);
            continue;
        }
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
        ggml_backend_tensor_set(q,       q_h.data(),     0, ggml_nbytes(q));
        ggml_backend_tensor_set(k_store, k_raw.data(),   0, k_bytes);
        ggml_backend_tensor_set(cells,   cells_h.data(), 0, ggml_nbytes(cells));
        ggml_backend_tensor_set(w,       w_h.data(),     0, ggml_nbytes(w));
        ggml_backend_tensor_set(m,       m_h.data(),     0, ggml_nbytes(m));

        const int iters = bc.T * bc.n_pool >= (int64_t(1) << 25) ? 5 : 20;
        constexpr int NV = 6;
        std::vector<float> ms[NV];
        for (int round = 0; round < 3; ++round) {
            for (int v = 0; v < NV; ++v) {
                float t = 0.0f;
                g_topk_debug(backend, dst, v, nullptr, nullptr, nullptr, nullptr, nullptr, &t);
                for (int i = 0; i < iters; ++i) {
                    g_topk_debug(backend, dst, v, nullptr, nullptr, nullptr, nullptr, nullptr, &t);
                    ms[v].push_back(t);
                }
                ggml_backend_synchronize(backend);
            }
        }
        double med[NV];
        for (int v = 0; v < NV; ++v) {
            std::sort(ms[v].begin(), ms[v].end());
            med[v] = ms[v].empty() ? 0.0 : ms[v][ms[v].size() / 2];
        }
        const double gflop = 2.0 * double(bc.T) * 4 * 128 * double(bc.n_pool) * 1e-9;
        printf("%8ld %6ld | %8.3f %8.3f %8.3f %8.3f %8.3f %8.3f | %9.3f %9.3f | %5.2f %5.2f %5.2f %5.2f\n", long(bc.n_pool), long(bc.T),
               med[0], med[1], med[2], med[3], med[4], med[5], med[0] - med[1], med[1] - med[3],
               gflop / med[0], gflop / med[1], gflop / med[2], gflop / med[3]);
        fflush(stdout);
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    }
}

int main(int argc, char ** argv) {
    // line-buffered: each line is one write, so it stays whole in a log that also takes stderr
    setvbuf(stdout, nullptr, _IOLBF, 0);
    const bool pp_on  = argc == 3 && std::strcmp(argv[2], "--pp-check") == 0;
    const bool pp_off = argc == 3 && std::strcmp(argv[2], "--pp-check-off") == 0;
    if (argc < 2 || (argc >= 3 && std::strncmp(argv[2], "--pp", 4) == 0 && !pp_on && !pp_off)) {
        fprintf(stderr, "usage: hip-qsa-indexer BACKEND_DIR [--check-f16-compact | --pp-check | --pp-check-off | --bench | --bench-coarse [N_POOL T]]\n");
        return 2;
    }
    const bool do_bench    = (argc >= 3 && std::strcmp(argv[2], "--bench") == 0);
    const bool bench_coarse = (argc >= 3 && std::strcmp(argv[2], "--bench-coarse") == 0);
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
        // n_pool above 65536: just above it, and the 512k context sizes (126976 pools at depth 507904, 131072 pools)
        { "vec_q8_T1_65537_exact",     GGML_TYPE_Q8_0, 4,  1, 1,  65537, 262148, true,  0.0f,  true,  110 },
        { "vec_f16_T7_65540_range",    GGML_TYPE_F16,  4,  7, 1,  65540, 262160, true,  0.0f,  false, 111, true },
        { "vec_q8_T4_126976_range",    GGML_TYPE_Q8_0, 4,  4, 1, 126976, 507904, true,  0.0f,  false, 112, true },
        { "vec_q8_T2_131072_exact",    GGML_TYPE_Q8_0, 4,  2, 1, 131072, 524288, true,  0.0f,  true,  113 },
        { "wmma32_q8_T16_65537_range", GGML_TYPE_Q8_0, 4, 16, 1,  65537, 262148, false, 3e-2f, true,  204, true },
        { "wmma64_q8_T96_131072",      GGML_TYPE_Q8_0, 4, 96, 1, 131072, 524288, false, 3e-2f, false, 308 },
    };

    ggml_kperf_set_model("qwen4exp");
    if (argc >= 3 && std::strcmp(argv[2], "--check-f16-compact") == 0) {
        const bool pass = argc == 3 && run_f16_compact(backend, dev);
        ggml_backend_free(backend);
        printf("%s F16_COMPACT cases=3 guards=9\n", pass ? "PASS" : "FAIL");
        return pass ? 0 : 1;
    }
    if (bench_coarse) {
        // only the coarse kernel timing (no cases)
        g_topk_debug = (qsa_topk_debug_fn) ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(dev), "ggml_backend_qwen4_qsa_topk_debug");
        run_coarse_bench(backend, dev, argc >= 5 ? std::atoll(argv[3]) : 0, argc >= 5 ? std::atoll(argv[4]) : 0);
        ggml_backend_free(backend);
        return g_topk_debug ? 0 : 1;
    }
    const bool wmma_on = ggml_kperf_on(GGML_KPERF_QWEN4_QSA_INDEXER_WMMA);
    const bool s2_trace   = ggml_kperf_on(GGML_KPERF_QWEN4_QSA_TOPK_STREAM2) && ggml_kperf_trace(GGML_KPERF_QWEN4_QSA_TOPK_STREAM2);
    const bool topk_trace = ggml_kperf_on(GGML_KPERF_QWEN4_QSA_INDEXER_TOPK) &&
        (ggml_kperf_trace(GGML_KPERF_QWEN4_QSA_INDEXER_TOPK) || s2_trace);
    if (topk_trace) {
        ggml_log_set(topk_trace_cb, nullptr);
    }
    g_s2_pa_check = topk_trace && ggml_kperf_on(GGML_KPERF_QWEN4_QSA_TOPK_STREAM2);

    if (pp_on || pp_off) {
        if (!s2_trace || !g_s2_pa_check || !ggml_kperf_on(GGML_KPERF_QWEN4_QSA_COARSE_HLOOP) ||
                !ggml_kperf_trace(GGML_KPERF_QWEN4_QSA_COARSE_PAIR) || !ggml_kperf_trace(GGML_KPERF_QWEN4_QSA_PA32) ||
                ggml_kperf_on(GGML_KPERF_QWEN4_QSA_COARSE_PAIR) != pp_on || ggml_kperf_on(GGML_KPERF_QWEN4_QSA_PA32) != pp_on ||
                std::getenv("HIP_QSA_TOPK_RAW_OUT") || std::getenv("HIP_QSA_TOPK_RAW_REF")) {
            fprintf(stderr, "INVALID PP_INDEX: trace topk_stream2, coarse_pair and pa32; need HLOOP, matching switches and no raw files\n");
            ggml_backend_free(backend);
            return 2;
        }
        const cert_cfg pp_cases[] = {
            { "pp_mid",    GGML_TYPE_Q8_0, 4, 1024, 1,  33856, 135168, 512, false, CERT_CAUSAL_REAL, 601, true },
            { "pp_deep",   GGML_TYPE_Q8_0, 4, 1024, 1, 131136, 524288, 512, false, CERT_CAUSAL_REAL, 602, true },
            { "pp_pa32",   GGML_TYPE_Q8_0, 4, 1024, 1, 131072, 524032, 512, false, CERT_CAUSAL_REAL, 612, true },
            { "pp_paired", GGML_TYPE_Q8_0, 4, 2048, 1, 130880, 523264, 512, false, CERT_CAUSAL_REAL, 613, true },
            { "pp_tail",   GGML_TYPE_Q8_0, 4, 1001, 1,   8256,  32768, 512, false, CERT_CAUSAL_REAL, 603, true },
            { "pp_left",   GGML_TYPE_Q8_0, 4,   49, 1,   8192,  32768, 512, false, CERT_RANGE_LEFT,  604, true },
            { "pp_ties",   GGML_TYPE_Q8_0, 4,   64, 1,  65540, 262160, 512, false, CERT_EXACT_TIES,  605, true, true },
            { "pp_short",  GGML_TYPE_Q8_0, 4,   48, 1,   8192,  32768, 512, false, CERT_NV_LT_K,     606, true, true },
            { "pp_zero",   GGML_TYPE_Q8_0, 4,   64, 1,   8192,  32768, 512, false, CERT_SIGNED_ZERO, 607, true },
            { "pp_span",   GGML_TYPE_Q8_0, 4,   48, 1, 131136, 524544, 512, false, CERT_NORMAL,      608, true },
            { "pp_neg",    GGML_TYPE_Q8_0, 4,   48, 1,   8192,  32768, 512, false, CERT_NEGATIVE,    609, true },
            { "pp_inf",    GGML_TYPE_Q8_0, 4,   64, 1,   8192,  32768, 512, false, CERT_NONFINITE_Q, 610, true },
            { "pp_huge",   GGML_TYPE_Q8_0, 4,   64, 1,   8192,  32768, 512, false, CERT_HUGE_SCORE_OVF, 611, true },
        };
        g_topk_debug = (qsa_topk_debug_fn) ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(dev), "ggml_backend_qwen4_qsa_topk_debug");
        if (!g_topk_debug) {
            fprintf(stderr, "INVALID PP_INDEX: missing top-k debug hook\n");
            ggml_backend_free(backend);
            return 2;
        }
        bool pass = true;
        for (const auto & cc : pp_cases) {
            if (!run_cert_case(backend, dev, cc, true)) {
                fprintf(stderr, "FAIL PP_INDEX %s: trace lines=%d min_pa_rows=%u\n", cc.name, g_s2_pa.lines, g_s2_pa.pa_rows);
                pass = false;
                break;
            }
        }
        ggml_backend_free(backend);
        printf("%s PP_INDEX cases=%zu\n", pass ? "PASS" : "FAIL", sizeof(pp_cases) / sizeof(pp_cases[0]));
        return pass ? 0 : 1;
    }

    // GGML_KPERF_OFF=qwen4.qsa_kcompact or qwen4.qsa_indexer: only the refusals are checked
    if (!ggml_kperf_on(GGML_KPERF_QWEN4_QSA_KCOMPACT)) {
        const bool off_ok = run_kcmp_off(dev);
        printf(off_ok ? "KCMP OFF CHECK PASSED\n" : "KCMP OFF CHECK FAILED\n");
        ggml_backend_free(backend);
        return off_ok ? 0 : 1;
    }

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
        // n_pool above 65536 (512k context: up to 131072 pools); spread_ids puts the stress pools over the whole pool range
        { "cert_q8_T16_65537_nonmono",   GGML_TYPE_Q8_0, 4,   16, 1,  65537, 262148, 512, true,  CERT_NORMAL,          428 },
        { "cert_q8_T96_131072_524k",     GGML_TYPE_Q8_0, 4,   96, 1, 131072, 524288, 512, false, CERT_NORMAL,          429 },
        { "cert_q8_causal_T1024_126976", GGML_TYPE_Q8_0, 4, 1024, 1, 126976, 507904, 512, false, CERT_CAUSAL_REAL,     430, true },
        { "cert_q8_ties_spread_131072",  GGML_TYPE_Q8_0, 4,   32, 1, 131072, 524288, 512, false, CERT_EXACT_TIES,      431, false, true },
        { "cert_q8_range_ties_65540",    GGML_TYPE_Q8_0, 4,   32, 1,  65540, 262160, 512, false, CERT_EXACT_TIES,      432, true,  true },
        { "cert_f32_near_ties_65537",    GGML_TYPE_F32,  4,   64, 1,  65537, 262148, 512, false, CERT_NEAR_TIES,       433, false, true },
        { "cert_q8_nv_lt_k_131072",      GGML_TYPE_Q8_0, 4,   16, 1, 131072, 524288, 512, false, CERT_NV_LT_K,         434, false, true },
        { "cert_q8_range_nv_lt_k_131072",GGML_TYPE_Q8_0, 4,   32, 1, 131072, 524288, 512, false, CERT_NV_LT_K,         435, true,  true },
        { "cert_q8_range_q_ovf_131072",  GGML_TYPE_Q8_0, 4,   32, 1, 131072, 524288, 512, false, CERT_Q_OVERFLOW,      436, true },
        { "cert_q8_outlier_131072",      GGML_TYPE_Q8_0, 4,   32, 1, 131072, 524288, 512, false, CERT_OUTLIER_NK_MAX,  437, false, true },
        { "cert_q8_range_mono_131072",   GGML_TYPE_Q8_0, 4,   32, 1, 131072, 524288, 512, false, CERT_MONO_INCREASING, 438, true },
        // qwen4.qsa_coarse_epi: a last step of 8 tokens (1000 = 62 * 16 + 8) takes the cert_v2 epilogue, the steps before it the short one
        { "cert_q8_causal_T1000_8k",     GGML_TYPE_Q8_0, 4, 1000, 1,   8192,  32768, 512, false, CERT_CAUSAL_REAL,     439, true },
        // -0, +0 and F16 subnormals of both signs among the stored scores and the group maxima (qwen4.qsa_coarse_epi, qwen4.qsa_coarse_gmax2)
        { "cert_q8_signed_zero_8k",      GGML_TYPE_Q8_0, 4,   64, 1,   8192,  32768, 512, false, CERT_SIGNED_ZERO,     440, true },
        { "cert_q8_signed_zero_dense",   GGML_TYPE_Q8_0, 4,   64, 1,   8192,  32768, 512, false, CERT_SIGNED_ZERO,     441 },
        // qwen4.qsa_coarse_hloop (the v3e lines, range mask): Q with +-Inf / NaN / > 65504 (flushed to 0), keys > 65504 (flushed, global
        // fallback), F32 subnormal head weights
        { "cert_q8_range_nonfinite_q",   GGML_TYPE_Q8_0, 4,   64, 1,   8192,  32768, 512, false, CERT_NONFINITE_Q,     447, true },
        { "cert_f32_range_k_overflow",   GGML_TYPE_F32,  4,   48, 1,   4096,  16384, 512, false, CERT_K_OVERFLOW,      448, true },
        { "cert_q8_range_subnormal_w",   GGML_TYPE_Q8_0, 4,   64, 1,   8192,  32768, 512, false, CERT_SUBNORMAL_W,     449, true },
        // qwen4.qsa_topk_stream2 (refine2) with 1024 or more groups of 8 pools: the left tiles skipped by every token (p0 >= 256,
        // p0 % 64 >= 8), 2 streams with a range mask, a k_top below 64 that is no power of 2, the 1-ULP FMA tie over 8192 spread pools
        // (its rows pass P-A, checked with the trace; the tie pools are the band of Phase C in 9 of the 12 rows that see both, 3 need no band)
        { "cert_q8_range_left_8k",       GGML_TYPE_Q8_0, 4,   48, 1,   8192,  32768, 512, false, CERT_RANGE_LEFT,      450, true },
        { "cert_q8_s2_range_16k",        GGML_TYPE_Q8_0, 4,   48, 2,  16384,  65536, 512, false, CERT_NORMAL,          451, true },
        { "cert_q8_range_k17_8k",        GGML_TYPE_Q8_0, 4,   48, 1,   8192,  32768,  17, false, CERT_NORMAL,          452, true },
        { "cert_f32_fma_tie_8k_spread",  GGML_TYPE_F32,  4,   24, 1,   8192,  32768, 512, false, CERT_FMA_TIE_STEPS,   453, true,  true, true },
    };
    if (ggml_kperf_on(GGML_KPERF_QWEN4_QSA_INDEXER_TOPK)) {
        g_topk_debug = (qsa_topk_debug_fn) ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(dev), "ggml_backend_qwen4_qsa_topk_debug");
        if (!g_topk_debug) {
            fprintf(stderr, "FAIL: the HIP backend has no ggml_backend_qwen4_qsa_topk_debug\n");
            ggml_backend_free(backend);
            return 1;
        }
        printf("qwen4.qsa_coarse_v3 %s, qwen4.qsa_coarse_epi %s, qwen4.qsa_coarse_gmax2 %s, qwen4.qsa_coarse_hloop %s (the v3 / v3e lines compare them "
               "with cert_v2 on each CERT case)\n",
               ggml_kperf_on(GGML_KPERF_QWEN4_QSA_COARSE_V3) ? "on" : "off", ggml_kperf_on(GGML_KPERF_QWEN4_QSA_COARSE_EPI) ? "on" : "off",
               ggml_kperf_on(GGML_KPERF_QWEN4_QSA_COARSE_GMAX2) ? "on" : "off", ggml_kperf_on(GGML_KPERF_QWEN4_QSA_COARSE_HLOOP) ? "on" : "off");
        for (const auto & cc : cert_cases) {
            ok &= run_cert_case(backend, dev, cc);
        }
        // Determinism / timing-independence check: run same input 5 times and verify 0-ULP parity every run.
        const cert_cfg det_cfg = { "cert_q8_determinism_5x", GGML_TYPE_Q8_0, 4, 64, 1, 8192, 32768, 512, false, CERT_NEAR_TIES, 499, true };
        for (int rep = 0; rep < 5; ++rep) {
            ok &= run_cert_case(backend, dev, det_cfg);
        }
        ok &= raw_topk_close();
    }
    if (topk_trace) {
        const bool trace_ok = g_topk_stats > 0 && (!s2_trace || g_topk_hit_s2 > 0);
        printf("%s topk trace: %d QWEN4_QSA_INDEXER_TOPK_STATS lines, %d HIT lines with stream2=1\n", trace_ok ? "PASS" : "FAIL",
               g_topk_stats, g_topk_hit_s2);
        ok &= trace_ok;
    }

    const kcmp_cfg kcmp_cases[] = {
        { "kcmp_T1_50240_id_range",    1, 50240, 64, 200960, KCMP_ID,   false, false, true,  501 },
        { "kcmp_T1_50240_gap_f16",     1, 50240, 64, 200960, KCMP_GAP,  false, false, false, 502 },
        { "kcmp_T2_8192_rand_shared",  2,  8192, 64,  32768, KCMP_RAND, true,  true,  true,  503 },
        { "kcmp_T4_8192_gap_range",    4,  8192, 64,  32768, KCMP_GAP,  false, false, true,  504 },
        { "kcmp_T7_1013_rand_f16",     7,  1013, 13,   4096, KCMP_RAND, true,  true,  false, 505 },
        { "kcmp_T7_1013_id_range",     7,  1013,  1,   4096, KCMP_ID,   true,  false, true,  506 },
        { "kcmp_T4_50240_rand_shared", 4, 50240, 64, 200960, KCMP_RAND, true,  true,  false, 507 },
        { "kcmp_T1_50240_shift_range", 1, 50240, 64, 200960, KCMP_SHIFT, false, false, true, 508 },
        { "kcmp_T3_8192_id_h6",        3,  8192, 64,  32768, KCMP_ID,   false, false, true,  509, 6 },
        { "kcmp_T1_8192_gap_h2_f16",   1,  8192, 64,  32768, KCMP_GAP,  false, false, false, 510, 2 },
        { "kcmp_T1_8189_id_slot_off1", 1,  8189, 61,  32768, KCMP_ID,   false, false, true,  511, 4, 1 },
        { "kcmp_T5_4093_rand_slot_off3", 5, 4093, 29, 16384, KCMP_RAND, true,  true,  true,  512, 4, 3 },
        // n_pool above 65536: the 512k context decode shapes (131072 or 126976 pools + 64 padded) and just above 65536
        { "kcmp_T1_131136_id_range",       1, 131136, 64, 524288, KCMP_ID,    false, false, true,  513 },
        { "kcmp_T4_127040_rand_shared",    4, 127040, 64, 507904, KCMP_RAND,  true,  true,  false, 514 },
        { "kcmp_T2_65540_gap_range",       2,  65540,  3, 262148, KCMP_GAP,   false, false, true,  515 },
        { "kcmp_T7_65540_shift_slot_off1", 7,  65540,  1, 262160, KCMP_SHIFT, true,  false, true,  516, 4, 1 },
        { "kcmp_T4_8191_id_slot_off1",     4,   8191,  0,  32768, KCMP_ID,    false, false, true,  517, 4, 1 },
        { "kcmp_T4_127040_id_range",       4, 127040, 64, 507904, KCMP_ID,    false, false, true,  518 },
        { "kcmp_T4_1031_mixed_range",      4,   1031,  7,   4124, KCMP_MIXED, false, false, true,  519 },
    };
    for (const auto & kc : kcmp_cases) {
        ok &= run_kcmp_case(backend, dev, kc);
    }
    ok &= run_kcmp_guards(backend, dev);

    if (!ok) {
        fprintf(stderr, "SOME CASES FAILED\n");
        ggml_backend_free(backend);
        return 1;
    }
    printf("ALL 25 + 48 CERT (+5x DET, each also v3 and v3e vs cert_v2) + 13 GUARD + 19 KCMP + 18 KCMP GUARD CASES PASSED\n");
    if (do_bench) {
        run_coarse_bench(backend, dev);
        run_bench(backend, dev);
        run_kcmp_bench(backend, dev);
    }
    ggml_backend_free(backend);
    return 0;
}
