// Standalone gfx1103 GPU fixture & threshold scan for sparse prefill attention:
//   Layer 1: upstream sparse MMA FlashAttention on AMD WMMA (fattn.cu)
//   Layer 2: qwen4.qsa_pfattn (direct tile-sparse Q8_0 / F16 prefill attention)
//
// Usage:
//   hip-qsa-pfattn ABS_LIBDIR           # run all correctness & edge-case tests
//   hip-qsa-pfattn ABS_LIBDIR --bench   # also run latency scan across n_kv and T

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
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
                top_k[size_t(tok) * cfg.n_top_pool + 2] = tok % cfg.n_pool;                       // -inf score pool
                top_k[size_t(tok) * cfg.n_top_pool + 3] = (tok + 3) % cfg.n_pool;                 // NaN score pool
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
    const RunResult l2 = run_graph(backend, cfg, q_host, k_host, v_host, pool_idxs, tail_idxs, top_k, score, true);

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

    const bool ok = nan_mismatch == 0 && (cfg.expect_bitexact_vs_l1 ? (bit_diffs == 0) : (max_abs < 2e-3f));
    printf("%s %-28s: bit_diffs=%zu nan_mismatch=%zu max_abs=%.3e (l1=%.6f l2=%.6f @s%d.t%d.h%d.d%d)\n",
           ok ? "PASS" : "FAIL", cfg.name, bit_diffs, nan_mismatch, max_abs,
           l1.out[worst_i], l2.out[worst_i], ws, wt, wh, wd);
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

    // 5. score == nullptr must be refused
    if (make_op(256, 8, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, 96, 32768, 4, 512, 3, /*with_score=*/false) != nullptr) {
        fprintf(stderr, "FAIL guard_null_score: expected nullptr\n");
        std::exit(1);
    }
    printf("PASS guard  %-24s: refused cleanly\n", "null_score");

    // 6. Shallow depth (n_kv < max(4096, 2*n_sel)) must be refused by device supports_op
    ggml_tensor * shallow = make_op(256, 8, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, 96, 4096, 4, 512, 3);
    if (shallow != nullptr && ggml_backend_dev_supports_op(dev, shallow)) {
        fprintf(stderr, "FAIL guard_shallow_4096: expected supports_op == false\n");
        std::exit(1);
    }
    printf("PASS guard  %-24s: refused cleanly\n", "shallow_nkv_4096");

    // 7. Stream-K shapes (e.g. T=64 or T=100 on 12-CU gfx1103) must be refused by supports_op
    for (int t_sk : { 8, 64, 100 }) {
        ggml_tensor * sk = make_op(256, 8, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, t_sk, 32768, 4, 512, 3);
        if (sk != nullptr && ggml_backend_dev_supports_op(dev, sk)) {
            fprintf(stderr, "FAIL guard_streamk_T%d: expected supports_op == false\n", t_sk);
            std::exit(1);
        }
        char nm[32];
        snprintf(nm, sizeof(nm), "streamk_T%d", t_sk);
        printf("PASS guard  %-24s: refused cleanly\n", nm);
    }

    // 8. stride_rows > QSA_QMASK_MAX_ROWS (61440) must be refused by device supports_op
    ggml_tensor * big = make_op(256, 8, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, 96, 100000, 32, 256, 0); // 8 * 8192 = 65536 > 61440
    if (big != nullptr && ggml_backend_dev_supports_op(dev, big)) {
        fprintf(stderr, "FAIL guard_stride_rows: expected supports_op == false\n");
        std::exit(1);
    }
    printf("PASS guard  %-24s: refused cleanly\n", "stride_rows_gt_61440");

    ggml_free(ctx);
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
    if (argc < 2) {
        fprintf(stderr, "usage: %s ABS_LIBDIR [--bench]\n", argv[0]);
        return 2;
    }
    const bool do_bench = argc >= 3 && std::strcmp(argv[2], "--bench") == 0;
    ggml_backend_t backend = open_hip(argv[1]);

    // Note: Layer 2 requires n_kv >= max(4096, 2*n_sel) and non-Stream-K occupancy (tiles_efficiency_percent >= 75),
    // so EVERY accepted case below MUST be 0-ULP bit-exact against Layer 1 (hip.sparse_wmma)!
    const CaseCfg cases[] = {
        // Real Qwen4 shapes (kpool=4, n_top=512, n_tail=3, n_sel=2051): 0-ULP bit-exact vs Layer 1!
        { "q4_q8_32k_T96_exact",     96,  32768, 2, 1, 4,  8192, 512, 3, GGML_TYPE_Q8_0, true,  true,  false, false, false, false },
        { "q4_f16_32k_T96_exact",    96,  32768, 2, 1, 4,  8192, 512, 3, GGML_TYPE_F16,  true,  true,  false, false, false, false },
        { "q4_q8_105k_T192_exact",  192, 104960, 2, 1, 4, 26240, 512, 3, GGML_TYPE_Q8_0, true,  true,  false, false, false, false },
        { "q4_q8_200k_T96_exact",    96, 200704, 2, 1, 4, 50176, 512, 3, GGML_TYPE_Q8_0, true,  true,  false, false, false, false },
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
    };

    uint32_t seed = 1001;
    int n_fail = 0;
    for (const CaseCfg & cfg : cases) {
        run_case(backend, cfg, seed++, n_fail);
    }
    run_guard_tests(backend);
    if (n_fail > 0) {
        fprintf(stderr, "FAILED %d cases\n", n_fail);
        ggml_backend_free(backend);
        return 1;
    }
    printf("ALL %zu + 10 GUARD CASES PASSED\n", sizeof(cases) / sizeof(cases[0]));

    if (do_bench) {
        run_bench_scan(backend);
    }

    ggml_backend_free(backend);
    return 0;
}
