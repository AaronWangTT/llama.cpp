// Standalone gfx1103 GPU fixture & threshold scan for the sparse prefill attention:
//   Layer 1: upstream sparse MMA FlashAttention on AMD WMMA (fattn.cu)
//   Layer 2: qwen4.qsa_pfattn (direct tile-sparse Q8_0 / F16 prefill attention)
//
// Usage:
//   hip-qsa-pfattn ABS_LIBDIR           # run all correctness & edge-case tests
//   hip-qsa-pfattn ABS_LIBDIR --bench   # also run latency scan across n_kv and T

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-kperf.h"
#include "ggml-qwen4-qsa.h"
#include "ggml-quants.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <vector>

namespace {

static unsigned g_pf_tiles    = 0;   // QWEN4_QSA_PFATTN_STATS of the last pfattn op
static unsigned g_pf_fast_a   = 0;
static unsigned g_pf_fallback = 0;
static int      g_pf_stats    = 0;   // number of stats lines seen
static int      g_pf_pipe     = -1;  // pipe= of the last QWEN4_QSA_PFATTN_HIT line (0: the loop of qwen4.qsa_pfattn, 1: qwen4.qsa_pfattn_pipe)

ggml_backend_t open_hip(const char * libdir) {
    ggml_backend_load_all_from_path(libdir);
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        const auto t = ggml_backend_dev_type(dev);
        if (t == GGML_BACKEND_DEVICE_TYPE_GPU || t == GGML_BACKEND_DEVICE_TYPE_IGPU) {
            return ggml_backend_dev_init(dev, nullptr);
        }
    }
    fprintf(stderr, "FAIL: no GPU backend found in %s\n", libdir);
    std::exit(2);
}

struct CaseCfg {
    const char * name;
    int T;
    int n_kv;
    int n_head_kv;
    int n_stream;
    int kpool;
    int n_pool;
    int n_top_pool;
    int n_tail;
    ggml_type kv_type;
    bool with_score;
    bool expect_bitexact_vs_l1;
    bool force_disjoint_overflow;
    bool force_empty_tile0;
    bool inject_sentinels_and_dups;
    bool shuffle_pools;
    // n_pool > 65536 coverage (3-digit pool radix sort): picks spread over the whole pool id range, pool n_pool-1 picked by every
    // query and the tails inside it, so every tile can take fast path A; want_all_fast_a checks that it did (trace stats)
    bool spread_picks    = false;
    bool want_all_fast_a = false;
    bool cpu_ref         = false;   // also run the Layer 1 graph on the CPU backend: both GPU results within 1e-3 of it
};

struct RunResult {
    std::vector<float> out;
    double ms;
};

// Build and execute either Layer 2 (qwen4.qsa_pfattn) or Layer 1 (TOP_K_MASK + FLASH_ATTN_EXT) on GPU.
RunResult run_graph(
        ggml_backend_t backend,
        const CaseCfg & cfg,
        const std::vector<float> & q_host,
        const std::vector<uint8_t> & k_host,
        const std::vector<uint8_t> & v_host,
        const std::vector<int32_t> & pool_idxs_host,
        const std::vector<int32_t> & tail_idxs_host,
        const std::vector<int32_t> & top_k_host,
        const std::vector<float> & score_host,
        bool use_layer2,
        int n_warmup = 0,
        int n_iters  = 1) {
    const int DKQ      = 256;
    const int DV       = 256;
    const int n_head   = 8 * cfg.n_head_kv;
    const int n_tokens = cfg.T * cfg.n_stream;
    const int n_sel    = cfg.kpool * cfg.n_top_pool + cfg.n_tail;
    const float scale  = 1.0f / std::sqrt(float(DKQ));

    ggml_init_params p = { ggml_tensor_overhead() * 128 + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(p);

    // Build tensors in exact qwen4exp layout (Q: [DKQ, T, n_head, n_stream], K/V: [DKQ, n_kv, n_head_kv, n_stream]).
    ggml_tensor * q_in = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, DKQ, n_head, cfg.T, cfg.n_stream);
    ggml_tensor * k_in = ggml_new_tensor_4d(ctx, cfg.kv_type,   DKQ, cfg.n_head_kv, cfg.n_kv, cfg.n_stream);
    ggml_tensor * v_in = ggml_new_tensor_4d(ctx, cfg.kv_type,   DV,  cfg.n_head_kv, cfg.n_kv, cfg.n_stream);

    ggml_tensor * pool_t  = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, cfg.kpool, cfg.n_pool);
    ggml_tensor * tail_t  = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, cfg.n_tail, n_tokens);
    ggml_tensor * top_k_t = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, cfg.n_top_pool, n_tokens);
    ggml_tensor * score_t = cfg.with_score ? ggml_new_tensor_2d(ctx, GGML_TYPE_F32, cfg.n_pool, n_tokens) : nullptr;

    ggml_tensor * q = ggml_permute(ctx, q_in, 0, 2, 1, 3);
    ggml_tensor * k = ggml_permute(ctx, k_in, 0, 2, 1, 3);
    ggml_tensor * v = ggml_permute(ctx, v_in, 0, 2, 1, 3);

    ggml_tensor * out = nullptr;
    if (use_layer2) {
        out = ggml_qwen4_try_qsa_pfattn(ctx, q, k, v, pool_t, tail_t, top_k_t, score_t, n_sel, scale);
        if (!out) {
            fprintf(stderr, "FAIL: ggml_qwen4_try_qsa_pfattn returned nullptr for case %s\n", cfg.name);
            std::exit(1);
        }
    } else {
        ggml_tensor * keep = ggml_fill(ctx, ggml_new_tensor_1d(ctx, GGML_TYPE_F16, cfg.n_kv), 0.0f);
        ggml_tensor * sel  = ggml_top_k_mask(ctx, keep, top_k_t, score_t, pool_t, tail_t);
        sel = ggml_reshape_4d(ctx, sel, cfg.n_kv, cfg.T, 1, cfg.n_stream);
        out = ggml_flash_attn_ext(ctx, q, k, v, sel, scale, 0.0f, 0.0f);
        ggml_flash_attn_ext_set_n_kv_max(out, n_sel);
        ggml_prec_set_acc(out, GGML_PREC_F32);
    }

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    ggml_backend_tensor_set(q_in,    q_host.data(),         0, ggml_nbytes(q_in));
    ggml_backend_tensor_set(k_in,    k_host.data(),         0, ggml_nbytes(k_in));
    ggml_backend_tensor_set(v_in,    v_host.data(),         0, ggml_nbytes(v_in));
    ggml_backend_tensor_set(pool_t,  pool_idxs_host.data(), 0, ggml_nbytes(pool_t));
    if (cfg.n_tail > 0) {
        ggml_backend_tensor_set(tail_t, tail_idxs_host.data(), 0, ggml_nbytes(tail_t));
    }
    ggml_backend_tensor_set(top_k_t, top_k_host.data(),     0, ggml_nbytes(top_k_t));
    if (score_t) {
        ggml_backend_tensor_set(score_t, score_host.data(), 0, ggml_nbytes(score_t));
    }

    for (int i = 0; i < n_warmup; ++i) {
        ggml_backend_graph_compute(backend, gf);
    }
    ggml_backend_synchronize(backend);

    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < n_iters; ++i) {
        ggml_backend_graph_compute(backend, gf);
    }
    ggml_backend_synchronize(backend);
    const auto t1 = std::chrono::steady_clock::now();
    const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / std::max(1, n_iters);

    std::vector<float> res(ggml_nelements(out));
    ggml_backend_tensor_get(out, res.data(), 0, ggml_nbytes(out));

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return { std::move(res), ms };
}

void build_inputs(
        const CaseCfg & cfg,
        uint32_t seed,
        std::vector<float> & q_host,
        std::vector<uint8_t> & k_host,
        std::vector<uint8_t> & v_host,
        std::vector<int32_t> & pool_idxs,
        std::vector<int32_t> & tail_idxs,
        std::vector<int32_t> & top_k,
        std::vector<float> & score) {
    const int DKQ      = 256;
    const int n_head   = 8 * cfg.n_head_kv;
    const int n_tokens = cfg.T * cfg.n_stream;

    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-0.6f, 0.6f);

    q_host.resize(size_t(DKQ) * n_head * cfg.T * cfg.n_stream);
    for (float & x : q_host) {
        x = dist(rng);
    }

    const size_t n_kv_rows = size_t(cfg.n_head_kv) * cfg.n_kv * cfg.n_stream;
    const size_t row_bytes = ggml_row_size(cfg.kv_type, DKQ);
    k_host.resize(n_kv_rows * row_bytes);
    v_host.resize(n_kv_rows * row_bytes);
    std::vector<float> tmp(DKQ);
    for (size_t r = 0; r < n_kv_rows; ++r) {
        for (int d = 0; d < DKQ; ++d) {
            tmp[d] = dist(rng);
        }
        if (cfg.kv_type == GGML_TYPE_F16) {
            ggml_fp32_to_fp16_row(tmp.data(), reinterpret_cast<ggml_fp16_t *>(k_host.data() + r * row_bytes), DKQ);
        } else {
            quantize_row_q8_0_ref(tmp.data(), reinterpret_cast<block_q8_0 *>(k_host.data() + r * row_bytes), DKQ);
        }
        for (int d = 0; d < DKQ; ++d) {
            tmp[d] = dist(rng);
        }
        if (cfg.kv_type == GGML_TYPE_F16) {
            ggml_fp32_to_fp16_row(tmp.data(), reinterpret_cast<ggml_fp16_t *>(v_host.data() + r * row_bytes), DKQ);
        } else {
            quantize_row_q8_0_ref(tmp.data(), reinterpret_cast<block_q8_0 *>(v_host.data() + r * row_bytes), DKQ);
        }
    }

    // Build pool_idxs [kpool, n_pool]
    pool_idxs.resize(size_t(cfg.kpool) * cfg.n_pool);
    std::vector<int32_t> perm(cfg.n_kv);
    for (int i = 0; i < cfg.n_kv; ++i) {
        perm[i] = i;
    }
    if (cfg.shuffle_pools) {
        std::shuffle(perm.begin(), perm.end(), rng);
    }
    for (int p = 0; p < cfg.n_pool; ++p) {
        for (int m = 0; m < cfg.kpool; ++m) {
            const int idx = p * cfg.kpool + m;
            pool_idxs[size_t(p) * cfg.kpool + m] = idx < cfg.n_kv ? perm[idx] : cfg.n_kv;
        }
    }
    if (cfg.inject_sentinels_and_dups && cfg.n_pool >= 4) {
        // Put sentinel n_kv and negative index inside some pool slots
        pool_idxs[0] = cfg.n_kv;
        pool_idxs[cfg.kpool + 1] = -1;
    }

    // Build score [n_pool, n_tokens] and top_k [n_top_pool, n_tokens]
    score.resize(cfg.with_score ? size_t(cfg.n_pool) * n_tokens : 0);
    top_k.resize(size_t(cfg.n_top_pool) * n_tokens);
    tail_idxs.resize(size_t(cfg.n_tail) * n_tokens);

    for (int tok = 0; tok < n_tokens; ++tok) {
        const int s       = tok / cfg.T;
        const int t_in_s  = tok % cfg.T;
        const int tile_q  = t_in_s % 8;
        const int tile_id = t_in_s / 8;

        if (cfg.with_score) {
            for (int p = 0; p < cfg.n_pool; ++p) {
                score[size_t(tok) * cfg.n_pool + p] = float((p + tok) % 17) * 0.1f;
            }
            if (cfg.force_empty_tile0 && tile_id == 0 && s == 0) {
                for (int p = 0; p < cfg.n_pool; ++p) {
                    score[size_t(tok) * cfg.n_pool + p] = -INFINITY;
                }
            } else if (cfg.inject_sentinels_and_dups) {
                // Inject -INFINITY and NaN scores on some picked pools
                score[size_t(tok) * cfg.n_pool + (tok % cfg.n_pool)] = -INFINITY;
                score[size_t(tok) * cfg.n_pool + ((tok + 3) % cfg.n_pool)] = std::numeric_limits<float>::quiet_NaN();
            }
        }

        if (cfg.force_disjoint_overflow) {
            // Make all 8 queries in every tile pick disjoint pools so U_cand > 7168!
            for (int i = 0; i < cfg.n_top_pool; ++i) {
                const int p = (tile_q * cfg.n_top_pool + i + s * 37) % cfg.n_pool;
                top_k[size_t(tok) * cfg.n_top_pool + i] = p;
            }
        } else if (cfg.spread_picks) {
            // ~75% shared picks over the whole id range (stride n_pool / n_top_pool) + per-query picks; pool n_pool-1 always
            const int stride = std::max(1, cfg.n_pool / cfg.n_top_pool);
            for (int i = 0; i < cfg.n_top_pool; ++i) {
                int p;
                if (i == 0) {
                    p = cfg.n_pool - 1;
                } else if (i < (cfg.n_top_pool * 3) / 4) {
                    p = (i * stride + tile_id % stride) % cfg.n_pool;
                } else {
                    p = (i * stride + 1 + tile_q + (tile_id + s) % 7) % cfg.n_pool;
                }
                top_k[size_t(tok) * cfg.n_top_pool + i] = p;
            }
        } else {
            // Realistic ~75% overlap across adjacent queries in a tile + some unique picks
            const int base_p = (tile_id * 19 + s * 113) % std::max(1, cfg.n_pool);
            for (int i = 0; i < cfg.n_top_pool; ++i) {
                int p;
                if (i < (cfg.n_top_pool * 3) / 4) {
                    p = (base_p + i * 7) % cfg.n_pool;
                } else {
                    p = (base_p + tile_q * 131 + i * 13) % cfg.n_pool;
                }
                top_k[size_t(tok) * cfg.n_top_pool + i] = p;
            }
            if (cfg.inject_sentinels_and_dups && cfg.n_top_pool >= 6) {
                top_k[size_t(tok) * cfg.n_top_pool + 0] = top_k[size_t(tok) * cfg.n_top_pool + 1]; // duplicate pool pick
                top_k[size_t(tok) * cfg.n_top_pool + 2] = cfg.with_score ? (tok % cfg.n_pool) : -1;
                top_k[size_t(tok) * cfg.n_top_pool + 3] = cfg.with_score ? ((tok + 3) % cfg.n_pool) : -1;
                top_k[size_t(tok) * cfg.n_top_pool + 4] = cfg.n_pool;                             // OOB pool id
            }
        }

        for (int e = 0; e < cfg.n_tail; ++e) {
            if (cfg.force_empty_tile0 && tile_id == 0 && s == 0) {
                tail_idxs[size_t(tok) * cfg.n_tail + e] = cfg.n_kv; // sentinel -> empty tile!
            } else if (cfg.inject_sentinels_and_dups && e == 0) {
                // Overlap with a live pool cell!
                const int p0 = std::max(0, std::min(cfg.n_pool - 1, top_k[size_t(tok) * cfg.n_top_pool + 1]));
                tail_idxs[size_t(tok) * cfg.n_tail + e] = pool_idxs[size_t(p0) * cfg.kpool];
            } else if (cfg.inject_sentinels_and_dups && e == 1) {
                tail_idxs[size_t(tok) * cfg.n_tail + e] = cfg.n_kv; // sentinel
            } else if (cfg.spread_picks) {
                // inside the last pool (cells n_kv-kpool .. n_kv-1 when n_kv == n_pool * kpool and the pools are not shuffled)
                tail_idxs[size_t(tok) * cfg.n_tail + e] = cfg.n_kv - 1 - ((tok + e) % cfg.kpool);
            } else {
                tail_idxs[size_t(tok) * cfg.n_tail + e] = (cfg.n_kv - 1 - ((tok + e) % std::min(cfg.n_kv, 64)));
            }
        }
    }
}

void run_case(ggml_backend_t backend, const CaseCfg & cfg, uint32_t seed, int & n_fail) {
    std::vector<float>   q_host, score;
    std::vector<uint8_t> k_host, v_host;
    std::vector<int32_t> pool_idxs, tail_idxs, top_k;
    build_inputs(cfg, seed, q_host, k_host, v_host, pool_idxs, tail_idxs, top_k, score);

    const RunResult l1 = run_graph(backend, cfg, q_host, k_host, v_host, pool_idxs, tail_idxs, top_k, score, false);
    std::vector<float> cpu_out;
    if (cfg.cpu_ref) {
        ggml_backend_t cpu = ggml_backend_init_by_name("CPU", nullptr);
        if (cpu) {
            cpu_out = run_graph(cpu, cfg, q_host, k_host, v_host, pool_idxs, tail_idxs, top_k, score, false).out;
            ggml_backend_free(cpu);
        } else {
            fprintf(stderr, "note: no CPU backend for the reference of %s\n", cfg.name);
        }
    }
    g_pf_tiles = g_pf_fast_a = g_pf_fallback = 0;
    g_pf_stats = 0;
    g_pf_pipe  = -1;
    const RunResult l2 = run_graph(backend, cfg, q_host, k_host, v_host, pool_idxs, tail_idxs, top_k, score, true);
    const unsigned want_tiles = unsigned(((cfg.T + 7) / 8) * cfg.n_stream);
    // Q8_0 K/V takes qwen4.qsa_pfattn_pipe unless GGML_KPERF_OFF names it (ctest hip-qsa-pfattn-pipe-off), F16 K/V never
    const bool want_pipe = cfg.kv_type == GGML_TYPE_Q8_0 && ggml_kperf_on(GGML_KPERF_QWEN4_QSA_PFATTN_PIPE);
    const bool pipe_ok   = g_pf_pipe == (want_pipe ? 1 : 0);
    const bool path_ok = pipe_ok && (!cfg.want_all_fast_a || (g_pf_stats == 1 && g_pf_tiles == want_tiles && g_pf_fast_a == want_tiles));

    if (l1.out.size() != l2.out.size()) {
        fprintf(stderr, "FAIL %-28s: size mismatch %zu vs %zu\n", cfg.name, l1.out.size(), l2.out.size());
        ++n_fail;
        return;
    }

    size_t bit_diffs = 0;
    size_t nan_mismatch = 0;
    float  max_abs = 0.0f;
    size_t worst_i = 0;
    for (size_t i = 0; i < l1.out.size(); ++i) {
        const float a = l1.out[i];
        const float b = l2.out[i];
        const bool na = std::isnan(a);
        const bool nb = std::isnan(b);
        if (na != nb) {
            ++nan_mismatch;
            ++bit_diffs;
            continue;
        }
        if (na && nb) {
            continue;
        }
        uint32_t ua, ub;
        std::memcpy(&ua, &a, 4);
        std::memcpy(&ub, &b, 4);
        if (ua != ub) {
            ++bit_diffs;
        }
        const float d = std::fabs(a - b);
        if (d > max_abs) {
            max_abs = d;
            worst_i = i;
        }
    }

    const int n_head = 8 * cfg.n_head_kv;
    const int wd = int(worst_i % 256);
    const int wh = int((worst_i / 256) % n_head);
    const int wt = int((worst_i / (256 * n_head)) % cfg.T);
    const int ws = int(worst_i / (256 * n_head * cfg.T));

    bool cpu_ok = true;
    if (!cpu_out.empty() && cpu_out.size() == l1.out.size()) {
        float m1 = 0.0f, m2 = 0.0f;
        for (size_t i = 0; i < cpu_out.size(); ++i) {
            if (std::isnan(cpu_out[i])) continue;
            m1 = std::max(m1, std::fabs(l1.out[i] - cpu_out[i]));
            m2 = std::max(m2, std::fabs(l2.out[i] - cpu_out[i]));
        }
        printf("INFO %-28s: max_abs vs CPU reference: layer1 %.3e, layer2 (pfattn) %.3e\n", cfg.name, m1, m2);
        cpu_ok = m1 < 1e-3f && m2 < 1e-3f;
    } else if (cfg.cpu_ref) {
        cpu_ok = false;
    }
    const bool ok = nan_mismatch == 0 && (cfg.expect_bitexact_vs_l1 ? (bit_diffs == 0) : (max_abs < 2e-3f)) && path_ok && cpu_ok;
    printf("%s %-28s: bit_diffs=%zu nan_mismatch=%zu max_abs=%.3e (l1=%.6f l2=%.6f @s%d.t%d.h%d.d%d) tiles=%u fast_a=%u fallback=%u pipe=%d%s%s\n",
           ok ? "PASS" : "FAIL", cfg.name, bit_diffs, nan_mismatch, max_abs,
           l1.out[worst_i], l2.out[worst_i], ws, wt, wh, wd, g_pf_tiles, g_pf_fast_a, g_pf_fallback, g_pf_pipe,
           pipe_ok ? "" : (want_pipe ? " (expected qwen4.qsa_pfattn_pipe)" : " (expected the qwen4.qsa_pfattn loop)"),
           cfg.want_all_fast_a ? (path_ok ? " (all tiles on fast path A)" : " (expected all tiles on fast path A)") : "");
    if (!ok) {
        ++n_fail;
    }
}

void run_guard_tests(ggml_backend_t backend) {
    ggml_backend_dev_t dev = ggml_backend_get_device(backend);
    ggml_init_params p = { ggml_tensor_overhead() * 256, nullptr, true };
    ggml_context * ctx = ggml_init(p);

    const auto make_op = [&](int dkq, int gqa, ggml_type tk, ggml_type tv, int T, int n_kv, int kpool, int n_top, int n_tail, bool with_score = true) {
        ggml_tensor * q    = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, dkq, T, gqa * 2, 1);
        ggml_tensor * k    = ggml_new_tensor_4d(ctx, tk,            dkq, n_kv, 2, 1);
        ggml_tensor * v    = ggml_new_tensor_4d(ctx, tv,            dkq, n_kv, 2, 1);
        const int n_pool   = std::max(1, n_kv / kpool);
        ggml_tensor * pool = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, kpool, n_pool);
        ggml_tensor * tail = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_tail, T);
        ggml_tensor * topk = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_top, T);
        ggml_tensor * sc   = with_score ? ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_pool, T) : nullptr;
        return ggml_qwen4_try_qsa_pfattn(ctx, q, k, v, pool, tail, topk, sc, kpool * n_top + n_tail, 1.0f / std::sqrt(float(dkq)));
    };

    // 1. Mixed K=Q8_0, V=F16 must be refused
    if (make_op(256, 8, GGML_TYPE_Q8_0, GGML_TYPE_F16, 96, 8192, 4, 512, 3) != nullptr) {
        fprintf(stderr, "FAIL guard_mixed_kv: expected nullptr\n");
        std::exit(1);
    }
    printf("PASS guard  %-24s: refused cleanly\n", "mixed_q8_f16_kv");

    // 2. Unsupported DKQ=128 must be refused
    if (make_op(128, 8, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, 96, 8192, 4, 512, 3) != nullptr) {
        fprintf(stderr, "FAIL guard_dkq128: expected nullptr\n");
        std::exit(1);
    }
    printf("PASS guard  %-24s: refused cleanly\n", "dkq128");

    // 3. Unsupported GQA=4 must be refused
    if (make_op(256, 4, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, 96, 8192, 4, 512, 3) != nullptr) {
        fprintf(stderr, "FAIL guard_gqa4: expected nullptr\n");
        std::exit(1);
    }
    printf("PASS guard  %-24s: refused cleanly\n", "gqa4");

    // 4. Unsupported Q4_0 KV must be refused
    if (make_op(256, 8, GGML_TYPE_Q4_0, GGML_TYPE_Q4_0, 96, 8192, 4, 512, 3) != nullptr) {
        fprintf(stderr, "FAIL guard_q4_0: expected nullptr\n");
        std::exit(1);
    }
    printf("PASS guard  %-24s: refused cleanly\n", "kv_q4_0");

    // 5. Non-F32 score tensor must be refused (score == nullptr is valid when invisible top_k picks are pre-encoded as -1)
    {
        ggml_tensor * q    = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 256, 96, 16, 1);
        ggml_tensor * k    = ggml_new_tensor_4d(ctx, GGML_TYPE_Q8_0, 256, 32768, 2, 1);
        ggml_tensor * v    = ggml_new_tensor_4d(ctx, GGML_TYPE_Q8_0, 256, 32768, 2, 1);
        ggml_tensor * pool = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 4, 8192);
        ggml_tensor * tail = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 3, 96);
        ggml_tensor * topk = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 512, 96);
        ggml_tensor * sc16 = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, 8192, 96);
        if (ggml_qwen4_try_qsa_pfattn(ctx, q, k, v, pool, tail, topk, sc16, 4 * 512 + 3, 1.0f / 16.0f) != nullptr) {
            fprintf(stderr, "FAIL guard_score_f16: expected nullptr\n");
            std::exit(1);
        }
    }
    printf("PASS guard  %-24s: refused cleanly\n", "score_f16");

    // 6. Shallow depth (n_kv < max(4096, 2*n_sel)) must be refused by device supports_op
    ggml_tensor * shallow = make_op(256, 8, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, 96, 4096, 4, 512, 3);
    if (shallow != nullptr && ggml_backend_dev_supports_op(dev, shallow)) {
        fprintf(stderr, "FAIL guard_shallow_4096: expected supports_op == false\n");
        std::exit(1);
    }
    printf("PASS guard  %-24s: refused cleanly\n", "shallow_nkv_4096");

    // 7. Decode shapes (T <= 4) must be refused by supports_op so hip.fasparse_dec / fagqa handles them
    for (int t_dec : { 1, 4 }) {
        ggml_tensor * dec = make_op(256, 8, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, t_dec, 32768, 4, 512, 3);
        if (dec != nullptr && ggml_backend_dev_supports_op(dev, dec)) {
            fprintf(stderr, "FAIL guard_decode_T%d: expected supports_op == false\n", t_dec);
            std::exit(1);
        }
        char nm[32];
        snprintf(nm, sizeof(nm), "decode_T%d", t_dec);
        printf("PASS guard  %-24s: refused cleanly\n", nm);
    }

    // 7b. n_kv not a multiple of 256 must be refused by device supports_op: Layer 1 then runs other stock FA kernels (another
    //     summation order, about 3e-4 apart on these inputs, both as close to the CPU result as aligned shapes), so 0-ULP cannot hold
    for (int n_kv_odd : { 32784, 262160, 262208 }) {
        ggml_tensor * odd = make_op(256, 8, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, 96, n_kv_odd, 4, 512, 3);
        if (odd == nullptr || ggml_backend_dev_supports_op(dev, odd)) {
            fprintf(stderr, "FAIL guard_nkv_%d: expected an op refused by supports_op\n", n_kv_odd);
            std::exit(1);
        }
        char nm[32];
        snprintf(nm, sizeof(nm), "nkv_%d_not_mult_256", n_kv_odd);
        printf("PASS guard  %-24s: refused cleanly\n", nm);
    }

    // 8. stride_rows > QSA_QMASK_MAX_ROWS (61440) must be refused by device supports_op
    ggml_tensor * big = make_op(256, 8, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, 96, 131072, 32, 256, 0); // 8 * 8192 = 65536 > 61440 (n_kv a multiple of 256, so the stride check refuses it)
    if (big != nullptr && ggml_backend_dev_supports_op(dev, big)) {
        fprintf(stderr, "FAIL guard_stride_rows: expected supports_op == false\n");
        std::exit(1);
    }
    printf("PASS guard  %-24s: refused cleanly\n", "stride_rows_gt_61440");

    ggml_free(ctx);
}

static int g_fa8q8_hits      = 0;
static int g_pfkeep_hits     = 0;
static int g_pfplanar_hits   = 0;
static int g_pfslice_hits    = 0;
static int g_q35_pfqpre_hits = 0;

static void pfattn_trace_cb(ggml_log_level level, const char * text, void * user_data) {
    (void) level;
    (void) user_data;
    if (!text) {
        return;
    }
    if (strstr(text, "Q35MOE_FA8Q8_HIT "))    g_fa8q8_hits++;
    if (strstr(text, "Q35MOE_PFKEEP_HIT "))   g_pfkeep_hits++;
    if (strstr(text, "Q35MOE_PFPLANAR_HIT ")) g_pfplanar_hits++;
    if (strstr(text, "Q35MOE_PFSLICE_HIT "))  g_pfslice_hits++;
    if (strstr(text, "QWEN35_PFQPRE_HIT "))   g_q35_pfqpre_hits++;
    if (const char * hit = strstr(text, "QWEN4_QSA_PFATTN_HIT ")) {
        const char * pp = strstr(hit, " pipe=");
        g_pf_pipe = pp ? atoi(pp + 6) : -1;
    }
    if (const char * st = strstr(text, "QWEN4_QSA_PFATTN_STATS ")) {
        const char * t = strstr(st, " tiles=");
        unsigned tiles = 0, fast_a = 0, fallback = 0;
        if (t && sscanf(t, " tiles=%u fast_a=%u fallback=%u", &tiles, &fast_a, &fallback) == 3) {
            g_pf_tiles    = tiles;
            g_pf_fast_a   = fast_a;
            g_pf_fallback = fallback;
            g_pf_stats++;
        }
    }
}

void run_null_kv_rows_tests(ggml_backend_t backend, int & n_fail) {
    // Verify kv_rows == nullptr (identity rows) is 0-ULP bit-exact against explicit identity kv_rows = [0..n_kv-1]
    // across qwen35moe/qwen4exp (GQA=8: FA8Q8 T=8, PFKEEP+PFPLANAR causal & QSA-gap, PFSLICE+PFPLANAR 4k, s=2)
    // and qwen35 (GQA=4, ncols1=16, ncols2=4: QWEN35_PFQPRE with kv_rows == nullptr).
    struct NullCase {
        const char * name;
        const char * arch;
        int  n_head_kv;
        int  n_head;
        int  T;
        int  n_kv;
        int  n_seq;
        bool non_causal_gaps;
        int  want_fa8q8;
        int  want_pfkeep;
        int  want_pfplanar;
        int  want_pfslice;
        int  want_q35_pfqpre;
    };
    const NullCase ncases[] = {
        { "null_kvrows_fa8q8_T8",        "qwen4exp", 2, 16,    8, 1024, 1, false, 1, 0, 0, 0, 0 },
        { "null_kvrows_pfkeep_causal",   "qwen4exp", 2, 16,   64, 1024, 1, false, 0, 1, 1, 0, 0 },
        { "null_kvrows_pfkeep_qsa_gaps", "qwen4exp", 2, 16,   64, 3072, 1, true,  0, 1, 1, 0, 0 },
        { "null_kvrows_pfslice_qsa_4k",  "qwen4exp", 2, 16, 1024, 4096, 1, true,  0, 1, 1, 1, 0 },
        { "null_kvrows_multiseq_s2",     "qwen4exp", 2, 16,   64, 1024, 2, false, 0, 1, 0, 0, 0 },
        { "null_kvrows_qwen35_gqa4",     "qwen35",   4, 16,   64, 1024, 1, false, 0, 0, 0, 0, 1 },
    };

    const int dkq = 256;
    const float scale = 1.0f / std::sqrt(float(dkq));
    const size_t q8_row = ggml_row_size(GGML_TYPE_Q8_0, dkq);

    for (size_t ci = 0; ci < sizeof(ncases) / sizeof(ncases[0]); ++ci) {
        const NullCase & c = ncases[ci];
        ggml_kperf_set_thread_model(c.arch);
        const int n_head_kv = c.n_head_kv;
        const int n_head    = c.n_head;
        std::mt19937 rng(7000 + uint32_t(ci));
        std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

        std::vector<float> q_h(size_t(dkq) * c.T * n_head * c.n_seq);
        for (float & v : q_h) v = dist(rng);

        // Store n_seq * n_kv rows per head: null-kv-rows views [dkq, n_kv, n_head_kv, n_seq],
        // explicit-kv-rows views [dkq, n_seq * n_kv, n_head_kv, 1] with id_rows[s, k] = s * n_kv + k.
        const size_t n_kv_rows_total = size_t(c.n_kv) * c.n_seq * n_head_kv;
        std::vector<float> kf(dkq), vf(dkq);
        std::vector<uint8_t> k_h(n_kv_rows_total * q8_row), v_h(n_kv_rows_total * q8_row);
        for (size_t r = 0; r < n_kv_rows_total; ++r) {
            for (int d = 0; d < dkq; ++d) { kf[d] = dist(rng); vf[d] = dist(rng); }
            ggml_quantize_chunk(GGML_TYPE_Q8_0, kf.data(), k_h.data() + r * q8_row, 0, 1, dkq, nullptr);
            ggml_quantize_chunk(GGML_TYPE_Q8_0, vf.data(), v_h.data() + r * q8_row, 0, 1, dkq, nullptr);
        }

        const ggml_fp16_t h_zero = ggml_fp32_to_fp16(0.0f);
        const ggml_fp16_t h_ninf = ggml_fp32_to_fp16(-INFINITY);
        std::vector<ggml_fp16_t> mask_h(size_t(c.n_kv) * c.T * c.n_seq, h_ninf);
        for (int s = 0; s < c.n_seq; ++s) {
            for (int t = 0; t < c.T; ++t) {
                ggml_fp16_t * row = mask_h.data() + (size_t(s) * c.T + t) * c.n_kv;
                if (!c.non_causal_gaps) {
                    const int max_k = std::min(c.n_kv - 1, (c.n_kv - c.T) + t - s * 32);
                    for (int k = 0; k <= std::max(0, max_k); ++k) row[k] = h_zero;
                } else {
                    // Non-causal QSA-style sparse gaps: keep ~half of 4-cell blocks scattered across [0, n_kv)
                    for (int blk = 0; blk < c.n_kv / 4; ++blk) {
                        if (((blk * 2654435761u + uint32_t(t) * 40503u) & 3u) < 2u || blk == 0) {
                            for (int o = 0; o < 4; ++o) row[blk * 4 + o] = h_zero;
                        }
                    }
                }
            }
        }
        std::vector<int32_t> id_rows(size_t(c.n_kv) * c.n_seq);
        for (int s = 0; s < c.n_seq; ++s) {
            for (int k = 0; k < c.n_kv; ++k) id_rows[size_t(s) * c.n_kv + k] = s * c.n_kv + k;
        }

        auto eval = [&](bool use_null_rows) -> std::vector<float> {
            ggml_init_params gp = { ggml_tensor_overhead() * 64 + ggml_graph_overhead(), nullptr, true };
            ggml_context * ctx = ggml_init(gp);
            ggml_tensor * tq = ggml_new_tensor_4d(ctx, GGML_TYPE_F32,  dkq, c.T, n_head, c.n_seq);
            // Match llama.cpp Q8_0 KV cache layout: contiguous rows per head (nb[2] = q8_row, nb[1] = n_head_kv*q8_row)
            ggml_tensor * tk_raw = ggml_new_tensor_3d(ctx, GGML_TYPE_Q8_0, dkq, n_head_kv, c.n_kv * c.n_seq);
            ggml_tensor * tv_raw = ggml_new_tensor_3d(ctx, GGML_TYPE_Q8_0, dkq, n_head_kv, c.n_kv * c.n_seq);
            ggml_tensor * tk = use_null_rows
                ? ggml_view_4d(ctx, tk_raw, dkq, c.n_kv, n_head_kv, c.n_seq, tk_raw->nb[2], tk_raw->nb[1], tk_raw->nb[2] * c.n_kv, 0)
                : ggml_view_4d(ctx, tk_raw, dkq, c.n_kv * c.n_seq, n_head_kv, 1, tk_raw->nb[2], tk_raw->nb[1], tk_raw->nb[2] * c.n_kv * c.n_seq, 0);
            ggml_tensor * tv = use_null_rows
                ? ggml_view_4d(ctx, tv_raw, dkq, c.n_kv, n_head_kv, c.n_seq, tv_raw->nb[2], tv_raw->nb[1], tv_raw->nb[2] * c.n_kv, 0)
                : ggml_view_4d(ctx, tv_raw, dkq, c.n_kv * c.n_seq, n_head_kv, 1, tv_raw->nb[2], tv_raw->nb[1], tv_raw->nb[2] * c.n_kv * c.n_seq, 0);
            ggml_tensor * tm = ggml_new_tensor_4d(ctx, GGML_TYPE_F16,  c.n_kv, c.T, 1, c.n_seq);
            ggml_tensor * tr = use_null_rows ? nullptr : ggml_new_tensor_2d(ctx, GGML_TYPE_I32, c.n_kv, c.n_seq);

            ggml_tensor * out = use_null_rows
                ? ggml_flash_attn_ext(ctx, tq, tk, tv, tm, scale, 0.0f, 0.0f)
                : ggml_flash_attn_ext_rows(ctx, tq, tk, tv, tm, tr, scale, 0.0f, 0.0f);

            ggml_cgraph * gf = ggml_new_graph(ctx);
            ggml_build_forward_expand(gf, out);
            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
            ggml_backend_tensor_set(tq, q_h.data(), 0, ggml_nbytes(tq));
            ggml_backend_tensor_set(tk_raw, k_h.data(), 0, ggml_nbytes(tk_raw));
            ggml_backend_tensor_set(tv_raw, v_h.data(), 0, ggml_nbytes(tv_raw));
            ggml_backend_tensor_set(tm, mask_h.data(), 0, ggml_nbytes(tm));
            if (tr) ggml_backend_tensor_set(tr, id_rows.data(), 0, ggml_nbytes(tr));

            ggml_backend_graph_compute(backend, gf);
            ggml_backend_synchronize(backend);

            std::vector<float> res(ggml_nelements(out));
            ggml_backend_tensor_get(out, res.data(), 0, ggml_nbytes(out));
            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
            return res;
        };

        std::vector<float> ref = eval(false);
        g_fa8q8_hits = g_pfkeep_hits = g_pfplanar_hits = g_pfslice_hits = g_q35_pfqpre_hits = 0;
        std::vector<float> opt = eval(true);

        size_t bit_diffs = 0;
        float max_abs = 0.0f;
        for (size_t i = 0; i < ref.size(); ++i) {
            uint32_t a, b;
            std::memcpy(&a, &ref[i], 4);
            std::memcpy(&b, &opt[i], 4);
            if (a != b) {
                ++bit_diffs;
                max_abs = std::max(max_abs, std::fabs(ref[i] - opt[i]));
            }
        }
        // Note: multi-seq with kv_rows==nullptr skips pfplanar only if K->ne[3]>1; here K->ne[3]==1 so pfplanar hits too.
        const bool hits_ok = g_fa8q8_hits == c.want_fa8q8 && g_pfkeep_hits == c.want_pfkeep &&
                             g_pfslice_hits == c.want_pfslice && (c.want_pfplanar == 0 || g_pfplanar_hits >= c.want_pfplanar) &&
                             g_q35_pfqpre_hits == c.want_q35_pfqpre;
        const bool ok = bit_diffs == 0 && hits_ok;
        printf("%s %-28s: bit_diffs=%zu max_abs=%.3e (fa8q8=%d pfkeep=%d pfplanar=%d pfslice=%d q35_pfqpre=%d)\n",
               ok ? "PASS" : "FAIL", c.name, bit_diffs, max_abs,
               g_fa8q8_hits, g_pfkeep_hits, g_pfplanar_hits, g_pfslice_hits, g_q35_pfqpre_hits);
        if (!ok) {
            ++n_fail;
        }
    }
    ggml_kperf_set_thread_model(nullptr);
}

void run_bench_scan(ggml_backend_t backend) {
    printf("\n=== LATENCY SCAN: Layer 1 (TOP_K_MASK + AMD WMMA sparse/dense) vs Layer 2 (qwen4.qsa_pfattn) ===\n");
    printf("%8s %6s %5s | %9s %9s | %7s\n", "n_kv", "T", "KV", "L1 (ms)", "L2 (ms)", "Speedup");
    const int kvs[] = { 512, 2048, 4096, 8192, 32768, 104960, 200704 };
    const int Ts[]  = { 5, 8, 16, 32, 64, 128, 512, 1024 };
    for (int n_kv : kvs) {
        for (int T : Ts) {
            // Keep scan quick: test all T at 2048/32768/104960/200704, and T={8,64,1024} at others
            if (n_kv != 32768 && n_kv != 104960 && n_kv != 200704 && T != 8 && T != 64 && T != 1024) {
                continue;
            }
            const int kpool = 4;
            const int n_pool = n_kv / kpool;
            const int n_top = std::min(n_pool, 512);
            CaseCfg cfg = { "scan", T, n_kv, 2, 1, kpool, n_pool, n_top, 3, GGML_TYPE_Q8_0, true, false, false, false, false, false };
            std::vector<float>   q_host, score;
            std::vector<uint8_t> k_host, v_host;
            std::vector<int32_t> pool_idxs, tail_idxs, top_k;
            build_inputs(cfg, 42, q_host, k_host, v_host, pool_idxs, tail_idxs, top_k, score);

            const int iters = (n_kv >= 100000 && T >= 512) ? 3 : 5;
            const RunResult r1 = run_graph(backend, cfg, q_host, k_host, v_host, pool_idxs, tail_idxs, top_k, score, false, 1, iters);
            const RunResult r2 = run_graph(backend, cfg, q_host, k_host, v_host, pool_idxs, tail_idxs, top_k, score, true,  1, iters);
            printf("%8d %6d %5s | %9.3f %9.3f | %6.2fx\n", n_kv, T, "q8_0", r1.ms, r2.ms, r1.ms / std::max(1e-6, r2.ms));
            fflush(stdout);
        }
    }
}

} // namespace

int main(int argc, char ** argv) {
    // line-buffered: each line is one write, so it stays whole in a log that also takes stderr
    setvbuf(stdout, nullptr, _IOLBF, 0);
    if (argc < 2) {
        fprintf(stderr, "usage: %s ABS_LIBDIR [--bench]\n", argv[0]);
        return 2;
    }
    const bool do_bench = argc >= 3 && std::strcmp(argv[2], "--bench") == 0;
    setenv("GGML_KPERF_TRACE", "qwen35moe.fa8q8,qwen35moe.pfkeep,qwen35moe.pfplanar,qwen35moe.pfslice,qwen35.pfqpre,qwen4.qsa_pfattn", 1);
    ggml_log_set(pfattn_trace_cb, nullptr);
    ggml_kperf_set_model("qwen4exp");
    ggml_backend_t backend = open_hip(argv[1]);

    // Note: Layer 2 requires n_kv >= max(4096, 2*n_sel) and T >= 5 (both whole-tile and Stream-K schedules),
    // so EVERY accepted case below MUST be 0-ULP bit-exact against Layer 1 (hip.sparse_wmma)!
    const CaseCfg cases[] = {
        // Real Qwen4 shapes (kpool=4, n_top=512, n_tail=3, n_sel=2051): 0-ULP bit-exact vs Layer 1!
        { "q4_q8_32k_T96_exact",      96,  32768, 2, 1, 4,  8192, 512, 3, GGML_TYPE_Q8_0, true,  true,  false, false, false, false },
        { "q4_q8_32k_T96_null_score", 96,  32768, 2, 1, 4,  8192, 512, 3, GGML_TYPE_Q8_0, false, true,  false, false, true,  true  },
        { "q4_f16_32k_T96_exact",    96,  32768, 2, 1, 4,  8192, 512, 3, GGML_TYPE_F16,  true,  true,  false, false, false, false },
        { "q4_q8_105k_T192_exact",  192, 104960, 2, 1, 4, 26240, 512, 3, GGML_TYPE_Q8_0, true,  true,  false, false, false, false },
        { "q4_q8_200k_T96_exact",    96, 200704, 2, 1, 4, 50176, 512, 3, GGML_TYPE_Q8_0, true,  true,  false, false, false, false },
        // Stream-K shapes (tiles_efficiency_percent < 75 on 12-CU gfx1103): uniform fixup (T=5,8,16), general fixup (T=64,100, s=2)
        { "sk_q8_32k_T5_uniform",      5,  32768, 2, 1, 4,  8192, 512, 3, GGML_TYPE_Q8_0, true,  true,  false, false, false, false },
        { "sk_q8_32k_T8_uniform",      8,  32768, 2, 1, 4,  8192, 512, 3, GGML_TYPE_Q8_0, true,  true,  false, false, false, false },
        { "sk_f16_32k_T16_uniform",   16,  32768, 2, 1, 4,  8192, 512, 3, GGML_TYPE_F16,  true,  true,  false, false, false, false },
        { "sk_q8_32k_T64_general",    64,  32768, 2, 1, 4,  8192, 512, 3, GGML_TYPE_Q8_0, true,  true,  false, false, false, false },
        { "sk_q8_105k_T100_general", 100, 104960, 2, 1, 4, 26240, 512, 3, GGML_TYPE_Q8_0, true,  true,  false, false, true,  true  },
        { "sk_q8_32k_T32_s2_general", 32,  32768, 2, 2, 4,  8192, 512, 3, GGML_TYPE_Q8_0, true,  true,  false, false, false, false },
        { "sk_q8_32k_T64_ovf_empty",  64,  32768, 2, 1, 4,  8192, 512, 3, GGML_TYPE_Q8_0, true,  true,  true,  true,  false, true  },
        // Partial last tile (T % 8 != 0) + shuffled/fragmented KV cache (T=92 -> 12*2=24 tiles, 100% eff -> 0-ULP bit-exact!)
        { "q4_q8_32k_T92_oob_exact", 92,  32768, 2, 1, 4,  8192, 512, 3, GGML_TYPE_Q8_0, true,  true,  false, false, false, true  },
        // Non-default n_head_kv = 4
        { "q4_q8_32k_nh4_T48_exact", 48,  32768, 4, 1, 4,  8192, 512, 3, GGML_TYPE_Q8_0, true,  true,  false, false, false, false },
        // Multi-stream (n_stream = 2) -> tests stream * T offset in Kernel A!
        { "q4_q8_32k_T48_s2_exact",  48,  32768, 2, 2, 4,  8192, 512, 3, GGML_TYPE_Q8_0, true,  true,  false, false, false, false },
        // Sentinels (-1, n_kv), duplicate top_k picks, pool/tail overlap, -inf & NaN scores
        { "edge_sentinels_dups",     96,  16384, 2, 1, 4,  4096, 512, 3, GGML_TYPE_Q8_0, true,  true,  false, false, true,  true  },
        // Empty tile 0 (tile_counts[0] == 0 -> NaN matches upstream)
        { "edge_empty_tile0",        96,  16384, 2, 1, 4,  4096, 512, 3, GGML_TYPE_Q8_0, true,  true,  false, true,  false, false },
        // Global overflow radix sort (U_cand > 7168): 4-pass (n_kv <= 65536) AND 6-pass (n_kv > 65536)
        { "edge_ovf_4pass_exact",    96,  32768, 2, 1, 4,  8192, 512, 3, GGML_TYPE_Q8_0, true,  true,  true,  false, false, true  },
        { "edge_ovf_6pass_exact",    96,  81920, 2, 1, 4, 20480, 512, 3, GGML_TYPE_Q8_0, true,  true,  true,  false, false, true  },
        { "edge_ovf_4pass_f16",      96,  32768, 2, 1, 4,  8192, 512, 3, GGML_TYPE_F16,  true,  true,  true,  false, false, true  },
        // Overflow where n_kv < U_cand (regression test for heap overflow when stride_rows < max_raw_cand)
        { "edge_ovf_nkv_lt_ucand",   96,   7168, 2, 1, 32,  224,  64, 31, GGML_TYPE_Q8_0, true, true,  true,  false, false, false },
        // Stage-1 bypass (8 * n_top_pool = 4800 > 4096)
        { "edge_stage1_bypass",      96,  16384, 2, 1, 4,  4096, 600, 3, GGML_TYPE_Q8_0, true,  true,  false, false, false, true  },
        // Pool ids at and above 65536 (fast path A pool sort with 2 and 3 digits), every tile must take fast path A
        // Independent check against the CPU backend (Layer 1 graph on the CPU): both GPU results within 1e-3
        { "q4_q8_32k_T96_cpu_ref",     96,  32768, 2, 1, 4,   8192, 512, 3, GGML_TYPE_Q8_0, true,  true,  false, false, false, false, true, true, true },
        { "q4_q8_256k_T96_fastA_2dig", 96, 262144, 2, 1, 4,  65536, 512, 3, GGML_TYPE_Q8_0, true,  true,  false, false, false, false, true, true },
        { "q4_q8_256k_T96_fastA_3dig", 96, 262400, 2, 1, 4,  65600, 512, 3, GGML_TYPE_Q8_0, true,  true,  false, false, false, false, true, true },
        { "q4_q8_500k_T96_fastA",      96, 507904, 2, 1, 4, 126976, 512, 3, GGML_TYPE_Q8_0, true,  true,  false, false, false, false, true, true },
        { "q4_q8_512k_T40_fastA_s2",   40, 524288, 2, 2, 4, 131072, 512, 3, GGML_TYPE_Q8_0, true,  true,  false, false, false, false, true, true },
        // Tiles of 1 to 3 row blocks (8 picks of 4 cells + 3 tails per query): the gathers issued ahead of the last block re-read it
        // (qwen4.qsa_pfattn_pipe); Stream-K at T=16 (4 tiles), whole tiles at T=192 (48 tiles)
        { "q4_q8_8k_T16_short_tiles",   16,   8192, 2, 1, 4,   2048,   8, 3, GGML_TYPE_Q8_0, true,  true,  false, false, false, false },
        { "q4_q8_8k_T192_short_tiles", 192,   8192, 2, 1, 4,   2048,   8, 3, GGML_TYPE_Q8_0, true,  true,  false, false, false, true  },
    };

    uint32_t seed = 1001;
    int n_fail = 0;
    for (const CaseCfg & cfg : cases) {
        run_case(backend, cfg, seed++, n_fail);
    }
    run_guard_tests(backend);
    run_null_kv_rows_tests(backend, n_fail);

    // Force entire 64-row KV tiles to be masked (-inf) for a warp while V holds -1.0f and -0.0f,
    // verifying Layer 2 Tier-1 warp_active skip matches Layer 1 (hip.sparse_wmma) bit-for-bit on F16 and Q8_0 K/V.
    for (ggml_type kv_t : { GGML_TYPE_F16, GGML_TYPE_Q8_0 }) {
        CaseCfg cfg = {
            kv_t == GGML_TYPE_F16 ? "neg_v_masked_tile_f16" : "neg_v_masked_tile_q8",
            96, 16384, 2, 1, 4, 4096, 128, 0, kv_t, true, true, false, false, false, false
        };
        std::vector<float>   q_host, score;
        std::vector<uint8_t> k_host, v_host;
        std::vector<int32_t> pool_idxs, tail_idxs, top_k;
        build_inputs(cfg, 7777 + (uint32_t) kv_t, q_host, k_host, v_host, pool_idxs, tail_idxs, top_k, score);

        // Queries 0..1 of each 8-query tile pick pools [0..127]; queries 2..7 pick disjoint pools [2048..2175].
        // Each warp sees 8 entire 64-row tiles 100% masked while the other queries in the tile keep those rows live.
        for (int tok = 0; tok < cfg.T; ++tok) {
            const int tile_q = tok % 8;
            const int base_p = (tile_q < 2) ? 0 : 2048;
            for (int i = 0; i < cfg.n_top_pool; ++i) {
                top_k[size_t(tok) * cfg.n_top_pool + i] = base_p + i;
            }
        }
        // Fill V with explicit -1.0f and -0.0f to test whether 0 * (-V) differs between Layer 1 and Layer 2 skip.
        const size_t row_bytes = ggml_row_size(kv_t, 256);
        std::vector<float> v_neg(256);
        for (int d = 0; d < 256; ++d) {
            v_neg[d] = (d & 1) ? -0.0f : -1.0f;
        }
        const size_t n_kv_rows = size_t(cfg.n_head_kv) * cfg.n_kv;
        for (size_t r = 0; r < n_kv_rows; ++r) {
            if (kv_t == GGML_TYPE_F16) {
                ggml_fp32_to_fp16_row(v_neg.data(), reinterpret_cast<ggml_fp16_t *>(v_host.data() + r * row_bytes), 256);
            } else {
                quantize_row_q8_0_ref(v_neg.data(), reinterpret_cast<block_q8_0 *>(v_host.data() + r * row_bytes), 256);
            }
        }
        const RunResult l1 = run_graph(backend, cfg, q_host, k_host, v_host, pool_idxs, tail_idxs, top_k, score, false);
        const RunResult l2 = run_graph(backend, cfg, q_host, k_host, v_host, pool_idxs, tail_idxs, top_k, score, true);
        size_t bit_diffs = 0;
        float max_abs = 0.0f;
        for (size_t i = 0; i < l1.out.size(); ++i) {
            uint32_t ua, ub;
            std::memcpy(&ua, &l1.out[i], 4);
            std::memcpy(&ub, &l2.out[i], 4);
            if (ua != ub) {
                ++bit_diffs;
                max_abs = std::max(max_abs, std::fabs(l1.out[i] - l2.out[i]));
            }
        }
        printf("%s %-28s: bit_diffs=%zu max_abs=%.3e\n", bit_diffs == 0 ? "PASS" : "FAIL", cfg.name, bit_diffs, max_abs);
        if (bit_diffs != 0) {
            ++n_fail;
        }
    }

    if (n_fail > 0) {
        fprintf(stderr, "FAILED %d cases\n", n_fail);
        ggml_backend_free(backend);
        return 1;
    }
    printf("ALL %zu + 12 GUARD + 6 NULL-KV-ROWS + 2 NEG-V-MASKED CASES PASSED\n", sizeof(cases) / sizeof(cases[0]));

    if (do_bench) {
        run_bench_scan(backend);
    }

    ggml_backend_free(backend);
    return 0;
}
