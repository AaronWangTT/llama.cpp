// Fixture for qwen4.hc_fuse and qwen4.ple_conv; run on ROCm upgrades (FMA bit-exact check):
//   1. qwen4_hc_post (5-node SIGMOID+SCALE+DSV4_HC_POST+RMS_NORM+MUL + pfq8/decq8 Q8_1, and 3-node post-only)
//      at T = 1, 4, 64, 128 and temporary inputs at T = 1..5 with strided inject -> bit-exact vs stock.
//   2. qwen4_hc_pre (float4 gated DSV4_HC_PRE + pfq8 + decq8)
//      at T = 1, 4, 64, 128 -> bit-exact vs stock GGML_OP_DSV4_HC_PRE.
//   3. qwen4_ple_conv (has_state=true and false; F16, BF16, F32 weights; n_seqs=1,2; T=1,4,16,64)
//      -> bit-exact vs im2col + mul_mat(GGML_PREC_F32) + permute + cont + silu at T > 8
//         (within 1-2 F32 ULPs at T <= 8 vs mmvf pairwise F32; avoids RDNA3 CUBLAS_COMPUTE_16F on F16 weights).
//   4. the PLE query SUM_ROWS with ggml_q35moe_mark_fixed_order (test_ple_query_rows, test_sum_rows_order): a token gets the same bits
//      at every token count, T = 1 .. 1024. The controls without the mark take the row count at which the stock SUM_ROWS of this
//      device leaves 512 threads (2 * nsm), measured first (test_sum_rows_stock), not the SM count of one GPU.
// Usage:
//   hip-qwen4-hc-ple ABS_LIBDIR
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-kperf.h"
#include "ggml-q35moe-ffn.h"
#include "ggml-qwen4-qsa.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

static int g_lo_hits          = 0;
static int g_up_one_hits[2]   = {};
static int g_up4_hits[2]      = {};
static int g_pre_dec_hits     = 0;
static int g_dec_made         = 0;
static int g_dec_taken        = 0;
static int g_cols_hits[2]     = {};
static int g_keep_hits         = 0;
static int g_post_hits[2]     = {};
static int g_pf_made           = 0;
static int g_pf_taken          = 0;
static int g_up_pre_hits       = 0;
static int g_up_pre_inorm_hits = 0;
static int g_up_pre_loq8_hits  = 0;
static int g_post_nof32_hits   = 0;
static int g_nof32_alias_hits  = 0; // qwen4.hc_nof32_alias: nof32 form with the norm output over an input
static int g_down_q8_hits      = 0;
static int g_up_occ_hits       = 0; // qwen4.hc_up_occ kernel launches
static int g_down_split_hits   = 0; // qwen4.hc_down_split kernel launches
static int g_up_fma_hits       = 0; // qwen4.hc_up_fma kernel launches
static int g_down_lean_hits    = 0;
static int g_down_adj_hits     = 0;
static int g_down_fma_hits     = 0; // qwen4.hc_down_fma kernel launches
static int g_ple_tail_hits      = 0; // qwen4.ple_tail kernel launches
static int g_ple_tail_nof32_hits = 0;
static int g_ple_query_hits     = 0; // qwen4.ple_query kernel launches
static int g_hc_init_hits       = 0; // qwen4.hc_init_norm kernel launches
static int g_hc_init_nof32_hits = 0;
static int g_ple_query_tmp_hits = 0; // ... with the row sums through a pool buffer
static int g_kpool_mean_hits    = 0;

static void pfq8_log_cb(ggml_log_level level, const char * text, void * user_data) {
    (void) level;
    (void) user_data;
    if (!text) {
        return;
    }
    if (strstr(text, "QWEN4_HC_LO_HIT ")) {
        g_lo_hits++;
    }
    if (strstr(text, "QWEN4_HC_UP_ONE_HIT ")) {
        g_up_one_hits[strstr(text, "decq8=1") != nullptr]++;
    }
    if (strstr(text, "QWEN4_HC_UP_FEW_HIT ")) {
        g_up4_hits[strstr(text, "decq8=1") != nullptr]++;
    }
    if (strstr(text, "QWEN4_HC_PRE_HIT ") && strstr(text, "decq8=1")) {
        g_pre_dec_hits++;
    }
    if (const char * line = strstr(text, "qwen35moe.decq8: graph of ")) {
        int made = 0, taken = 0;
        if (sscanf(line, "qwen35moe.decq8: graph of %*d nodes, %d producers wrote a Q8_1 copy, %d products took one", &made, &taken) == 2) {
            g_dec_made  += made;
            g_dec_taken += taken;
        }
    }
    if (strstr(text, "QWEN4_HC_COLS_HIT ")) {
        g_cols_hits[strstr(text, "decq8=1") != nullptr]++;
    }
    g_keep_hits    += strstr(text, "QWEN4_HC_KEEP_HIT ") != nullptr;
    g_post_hits[0] += strstr(text, "QWEN4_HC_POST_ONLY_HIT ") != nullptr;
    g_post_hits[1] += strstr(text, "QWEN4_HC_POST_NORM_HIT ") != nullptr;
    if (strstr(text, "QWEN4_HC_UP_PRE_HIT ")) {
        g_up_pre_hits++;
        if (strstr(text, "inorm=1")) {
            g_up_pre_inorm_hits++;
        }
        if (strstr(text, "loq8=1")) {
            g_up_pre_loq8_hits++;
        }
    }
    if (strstr(text, "QWEN4_HC_POST_NOF32_HIT ")) {
        g_post_nof32_hits++;
    }
    if (strstr(text, "QWEN4_HC_NOF32_ALIAS_HIT ")) {
        g_nof32_alias_hits++;
    }
    if (strstr(text, "QWEN4_HC_DOWN_Q8_HIT ")) {
        g_down_q8_hits++;
    }
    if (strstr(text, "QWEN4_HC_UP_OCC_HIT ")) {
        g_up_occ_hits++;
    }
    if (strstr(text, "QWEN4_HC_DOWN_SPLIT_HIT ")) {
        g_down_split_hits++;
    }
    if (strstr(text, "QWEN4_HC_UP_FMA_HIT ")) {
        g_up_fma_hits++;
    }
    if (strstr(text, "QWEN4_HC_DOWN_LEAN_HIT ")) {
        g_down_lean_hits++;
    }
    if (strstr(text, "QWEN4_HC_DOWN_ADJACENT_HIT ")) {
        g_down_adj_hits++;
    }
    if (strstr(text, "QWEN4_HC_DOWN_FMA_HIT ")) {
        g_down_fma_hits++;
    }
    if (strstr(text, "QWEN4_HC_INIT_NORM_HIT ")) {
        g_hc_init_hits++;
        if (strstr(text, "nof32=1")) {
            g_hc_init_nof32_hits++;
        }
    }
    if (strstr(text, "QWEN4_KPOOL_MEAN4_HIT ")) {
        ++g_kpool_mean_hits;
    }
    if (strstr(text, "QWEN4_PLE_QUERY_HIT ")) {
        g_ple_query_hits++;
        if (strstr(text, "tmp=1")) {
            g_ple_query_tmp_hits++;
        }
    }
    if (strstr(text, "QWEN4_PLE_TAIL_HIT ")) {
        g_ple_tail_hits++;
        if (strstr(text, "nof32=1")) {
            g_ple_tail_nof32_hits++;
        }
    }
    const char * p = strstr(text, "qwen35moe.pfq8: graph of ");
    if (p) {
        int nodes = 0, made = 0, taken = 0;
        if (sscanf(p, "qwen35moe.pfq8: graph of %d nodes, %d producers wrote a Q8_1 copy, %d products took one",
                   &nodes, &made, &taken) == 3) {
            g_pf_made  += made;
            g_pf_taken += taken;
        }
    }
}

static void fill_rand(std::vector<float> & v, uint32_t seed, float scale = 1.0f) {
    uint32_t x = seed;
    for (float & e : v) {
        x = x * 1664525u + 1013904223u;
        e = ((float) (int32_t) x / 2147483648.0f) * scale;
    }
}

static bool bit_exact(const char * tag, const std::vector<float> & a, const std::vector<float> & b) {
    if (a.size() != b.size()) {
        fprintf(stderr, "FAIL %s: size %zu != %zu\n", tag, a.size(), b.size());
        return false;
    }
    int diffs = 0;
    float max_diff = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        uint32_t ua = 0, ub = 0;
        memcpy(&ua, &a[i], 4);
        memcpy(&ub, &b[i], 4);
        if (ua != ub) {
            if (diffs < 5) {
                fprintf(stderr, "  %s[%zu]: got %.9g (0x%08x) vs ref %.9g (0x%08x)\n", tag, i, a[i], ua, b[i], ub);
            }
            diffs++;
            float d = fabsf(a[i] - b[i]);
            if (d > max_diff) max_diff = d;
        }
    }
    if (diffs > 0) {
        fprintf(stderr, "FAIL %s: %d bit diffs (max_diff=%.9g)\n", tag, diffs, max_diff);
        return false;
    }
    return true;
}

static bool test_hc_post_norm(ggml_backend_t rocm, ggml_backend_t cpu, int n_tok, bool with_norm, bool temporary = false) {
    const int64_t n_embd = 2048;
    const int64_t hc     = 4;
    const int64_t hc_dim = n_embd * hc;
    const int64_t inj_s1 = 260;
    const int64_t n_out  = 260;
    const float   eps    = 1e-6f;

    std::vector<float> h_x(n_embd * n_tok), h_res(hc_dim * n_tok), h_li(inj_s1 * n_tok), h_wn(hc_dim), h_mm_f(hc_dim * n_out);
    fill_rand(h_x, 101 + n_tok, 0.5f);
    fill_rand(h_res, 102 + n_tok, 0.5f);
    fill_rand(h_li, 103 + n_tok, 0.8f);
    fill_rand(h_wn, 104 + n_tok, 1.0f);
    fill_rand(h_mm_f, 105 + n_tok, 0.2f);

    std::vector<uint8_t> h_mm_q8(ggml_row_size(GGML_TYPE_Q8_0, hc_dim) * n_out);
    ggml_quantize_chunk(GGML_TYPE_Q8_0, h_mm_f.data(), h_mm_q8.data(), 0, n_out, hc_dim, nullptr);

    ggml_context * wctx = ggml_init({ 8 * 1024 * 1024, nullptr, true });
    ggml_tensor * tw_norm = ggml_new_tensor_2d(wctx, GGML_TYPE_F32, n_embd, hc);
    ggml_tensor * tw_down = ggml_new_tensor_2d(wctx, GGML_TYPE_Q8_0, hc_dim, n_out);
    ggml_set_name(tw_down, "blk.0.hc_ffn_down_inject.weight");
    ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors(wctx, rocm);
    ggml_backend_buffer_set_usage(wbuf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    ggml_backend_tensor_set(tw_norm, h_wn.data(), 0, ggml_nbytes(tw_norm));
    ggml_backend_tensor_set(tw_down, h_mm_q8.data(), 0, ggml_nbytes(tw_down));

    bool ok = true;
    auto run_one = [&](bool mark, std::vector<float> & y_post, std::vector<float> & y_mm) {
        const int keep_before = g_keep_hits;
        const int post_before = g_post_hits[with_norm];
        ggml_context * ictx = ggml_init({ 16 * ggml_tensor_overhead(), nullptr, true });
        ggml_tensor * tx   = ggml_new_tensor_2d(ictx, GGML_TYPE_F32, n_embd, n_tok);
        ggml_tensor * tres = ggml_new_tensor_3d(ictx, GGML_TYPE_F32, n_embd, hc, n_tok);
        ggml_tensor * tli  = ggml_new_tensor_2d(ictx, GGML_TYPE_F32, inj_s1, n_tok);
        ggml_backend_buffer_t ibuf = ggml_backend_alloc_ctx_tensors(ictx, rocm);
        ggml_backend_tensor_set(tx,   h_x.data(),   0, ggml_nbytes(tx));
        ggml_backend_tensor_set(tres, h_res.data(), 0, ggml_nbytes(tres));
        ggml_backend_tensor_set(tli,  h_li.data(),  0, ggml_nbytes(tli));

        ggml_context * gctx = ggml_init({ 16 * 1024 * 1024, nullptr, true });
        ggml_cgraph * gf = ggml_new_graph(gctx);

        // Let the allocator recycle these buffers as soon as their last reader is done.
        ggml_tensor * input = tli;
        if (temporary) {
            tx   = ggml_dup(gctx, tx);
            tres = ggml_dup(gctx, tres);
            tli  = ggml_dup(gctx, tli);
        }
        ggml_tensor * inj  = ggml_view_2d(gctx, tli, hc, n_tok, tli->nb[1], 256 * sizeof(float));
        ggml_tensor * wsig = ggml_sigmoid(gctx, inj);
        if (mark) {
            ggml_q35moe_fuse_mark_entry(wsig, GGML_KPERF_QWEN4_HC_FUSE);
        }
        ggml_tensor * wsc  = ggml_scale(gctx, wsig, 2.0f);
        ggml_tensor * post = ggml_dsv4_hc_post(gctx, tx, tres, wsc, nullptr);
        ggml_set_output(post);

        ggml_tensor * out_mm = nullptr;
        if (with_norm) {
            ggml_tensor * xn  = ggml_mul(gctx, ggml_rms_norm(gctx, post, eps), tw_norm);
            ggml_tensor * xn2 = ggml_reshape_2d(gctx, xn, hc_dim, n_tok);
            out_mm = ggml_mul_mat(gctx, tw_down, xn2);
            ggml_set_output(out_mm);
            ggml_build_forward_expand(gf, out_mm);
        } else {
            ggml_build_forward_expand(gf, post);
        }

        ggml_backend_t backends[2] = { rocm, cpu };
        ggml_backend_sched_t sched = ggml_backend_sched_new(backends, nullptr, 2, 256, false, true);
        ggml_backend_sched_alloc_graph(sched, gf);
        const int n_runs = temporary ? 4 : (mark && with_norm && n_tok >= 64 ? 3 : 1);
        for (int r = 0; r < n_runs; ++r) {
            if (temporary) {
                const float v = h_li[256] + r;
                ggml_backend_tensor_set(input, &v, 256 * sizeof(float), sizeof(v));
            }
            const ggml_status status = ggml_backend_sched_graph_compute(sched, gf);
            GGML_ASSERT(status == GGML_STATUS_SUCCESS);
            if (temporary || r == n_runs - 1) {
                const size_t pos = y_post.size();
                y_post.resize(pos + ggml_nelements(post));
                ggml_backend_tensor_get(post, y_post.data() + pos, 0, ggml_nbytes(post));
                if (out_mm) {
                    const size_t off = y_mm.size();
                    y_mm.resize(off + ggml_nelements(out_mm));
                    ggml_backend_tensor_get(out_mm, y_mm.data() + off, 0, ggml_nbytes(out_mm));
                }
            }
        }
        const bool few = n_tok >= 2 && n_tok <= 4 && ggml_kperf_on(GGML_KPERF_QWEN4_HC_KEEP_FEW);
        const bool keep = mark && (n_tok == 1 || few) && ggml_kperf_on(GGML_KPERF_QWEN4_HC_KEEP);
        if ((g_keep_hits > keep_before) != keep || (keep && g_post_hits[with_norm] == post_before)) {
            fprintf(stderr, "FAIL hc_post T=%d norm=%d temporary=%d mark=%d keep=%d post=%d\n",
                    n_tok, with_norm, temporary, mark, g_keep_hits - keep_before, g_post_hits[with_norm] - post_before);
            ok = false;
        }

        ggml_backend_sched_free(sched);
        ggml_free(gctx);
        ggml_backend_buffer_free(ibuf);
        ggml_free(ictx);
    };

    std::vector<float> rp, rm, fp, fm;
    run_one(false, rp, rm);
    g_pf_made = 0;
    g_pf_taken = 0;
    run_one(true,  fp, fm);

    ggml_backend_buffer_free(wbuf);
    ggml_free(wctx);

    char tag[64];
    snprintf(tag, sizeof(tag), "hc_post(norm=%d,T=%d).post", (int) with_norm, n_tok); ok &= bit_exact(tag, fp, rp);
    if (with_norm) {
        snprintf(tag, sizeof(tag), "hc_post(norm=1,T=%d).mm", n_tok); ok &= bit_exact(tag, fm, rm);
        if (n_tok >= 64) {
            if (g_pf_made != 3 || g_pf_taken != 3) {
                fprintf(stderr, "FAIL hc_post(norm=1,T=%d) pfq8 fallback(N=260, 3 runs): made=%d taken=%d (want 3, 3)\n",
                        n_tok, g_pf_made, g_pf_taken);
                ok = false;
            }
        }
    }
    if (ok) printf("PASS hc_post(norm=%d, T=%d) bit-exact (pfq8 made=%d taken=%d)%s\n", (int) with_norm, n_tok, g_pf_made, g_pf_taken, temporary ? " temporary" : "");
    return ok;
}

static bool test_hc_pre(ggml_backend_t rocm, ggml_backend_t cpu, int n_tok, int64_t n_out, const char * wname,
        int64_t n_embd = 2048, int64_t hc = 4, bool copy_only = false) {
    std::vector<float> h_x(n_embd * hc * n_tok), h_g(n_embd * hc * n_tok), h_mm_f(n_embd * n_out);
    fill_rand(h_x, 201 + n_tok, 0.5f);
    fill_rand(h_g, 202 + n_tok, 0.8f);
    fill_rand(h_mm_f, 203 + n_tok + (uint32_t) n_out, 0.2f);

    std::vector<uint8_t> h_mm_q8(ggml_row_size(GGML_TYPE_Q8_0, n_embd) * n_out);
    ggml_quantize_chunk(GGML_TYPE_Q8_0, h_mm_f.data(), h_mm_q8.data(), 0, n_out, n_embd, nullptr);

    ggml_context * wctx = ggml_init({ 8 * 1024 * 1024, nullptr, true });
    ggml_tensor * tw = ggml_new_tensor_2d(wctx, GGML_TYPE_Q8_0, n_embd, n_out);
    ggml_set_name(tw, wname);
    ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors(wctx, rocm);
    ggml_backend_buffer_set_usage(wbuf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    ggml_backend_tensor_set(tw, h_mm_q8.data(), 0, ggml_nbytes(tw));

    auto run_one = [&](bool use_fused, std::vector<float> & y_mix, std::vector<float> & y_mm) {
        const char * prev_arch = ggml_kperf_set_thread_model(use_fused ? "qwen4exp" : "gpt-oss");
        ggml_context * gctx = ggml_init({ 16 * 1024 * 1024, nullptr, true });
        ggml_cgraph * gf = ggml_new_graph(gctx);
        ggml_tensor * tx = ggml_new_tensor_3d(gctx, GGML_TYPE_F32, n_embd, hc, n_tok); ggml_set_input(tx);
        ggml_tensor * tg = ggml_new_tensor_3d(gctx, GGML_TYPE_F32, n_embd, hc, n_tok); ggml_set_input(tg);

        ggml_tensor * mixed = ggml_dsv4_hc_pre_gated(gctx, tx, tg, 1.0f / (float) hc);
        ggml_tensor * mm = copy_only ? ggml_dup(gctx, mixed) : ggml_mul_mat(gctx, tw, mixed);
        ggml_set_output(mixed);
        ggml_set_output(mm);
        ggml_build_forward_expand(gf, mm);

        ggml_backend_t backends[2] = { rocm, cpu };
        ggml_backend_sched_t sched = ggml_backend_sched_new(backends, nullptr, 2, 256, false, true);
        // With only a copy after HC_PRE there is no device weight to pull the chain off the CPU.
        if (copy_only) {
            ggml_backend_sched_set_tensor_backend(sched, mixed, rocm);
        }
        const bool allocated = ggml_backend_sched_alloc_graph(sched, gf);
        GGML_ASSERT(allocated && ggml_backend_sched_get_tensor_backend(sched, mixed) == rocm);
        ggml_backend_tensor_set(tx, h_x.data(), 0, ggml_nbytes(tx));
        ggml_backend_tensor_set(tg, h_g.data(), 0, ggml_nbytes(tg));
        const ggml_status status = ggml_backend_sched_graph_compute(sched, gf);
        GGML_ASSERT(status == GGML_STATUS_SUCCESS);

        y_mix.resize(ggml_nelements(mixed));
        y_mm.resize(ggml_nelements(mm));
        ggml_backend_tensor_get(mixed, y_mix.data(), 0, ggml_nbytes(mixed));
        ggml_backend_tensor_get(mm,    y_mm.data(),  0, ggml_nbytes(mm));

        ggml_backend_sched_free(sched);
        ggml_free(gctx);
        ggml_kperf_set_thread_model(prev_arch);
    };

    std::vector<float> rm, rmm, fm, fmm;
    g_cols_hits[0] = g_cols_hits[1] = 0;
    run_one(false, rm, rmm);
    const bool stock = g_cols_hits[0] == 0 && g_cols_hits[1] == 0;
    g_pf_made = 0;
    g_pf_taken = 0;
    run_one(true,  fm, fmm);

    ggml_backend_buffer_free(wbuf);
    ggml_free(wctx);

    char tag1[64], tag2[64];
    snprintf(tag1, sizeof(tag1), "hc_pre(T=%d,N=%lld).mixed", n_tok, (long long) n_out);
    snprintf(tag2, sizeof(tag2), "hc_pre(T=%d,N=%lld).mm",    n_tok, (long long) n_out);
    bool ok = bit_exact(tag1, fm, rm) & bit_exact(tag2, fmm, rmm);
    const bool split = n_tok == 1 && n_embd % 512 == 0 && ggml_kperf_on(GGML_KPERF_QWEN4_HC_COLS);
    const bool decq8 = !copy_only && ggml_kperf_on(GGML_KPERF_QWEN35MOE_DECQ8);
    if (!stock || g_cols_hits[0] != (split && !decq8) || g_cols_hits[1] != (split && decq8)) {
        fprintf(stderr, "FAIL hc_pre T=%d width=%lld split=%d decq8=%d hits=%d/%d stock=%d\n",
                n_tok, (long long) n_embd, split, decq8, g_cols_hits[0], g_cols_hits[1], stock);
        ok = false;
    }
    if (n_tok >= 64 && (g_pf_made != 1 || g_pf_taken != 1)) {
        fprintf(stderr, "FAIL hc_pre(T=%d,N=%lld) pfq8: made=%d taken=%d (want 1, 1)\n",
                n_tok, (long long) n_out, g_pf_made, g_pf_taken);
        ok = false;
    }
    if (ok) printf("PASS hc_pre(T=%d,N=%lld) bit-exact vs stock (pfq8 made=%d taken=%d) width=%lld cols=%d/%d\n",
                   n_tok, (long long) n_out, g_pf_made, g_pf_taken, (long long) n_embd, g_cols_hits[0], g_cols_hits[1]);
    return ok;
}

static bool test_ple_conv(ggml_backend_t rocm, ggml_backend_t cpu, ggml_type wtype, int n_tok, int n_seq, bool has_state) {
    const int64_t n_ch = 8192;
    const int64_t kern = 4;
    const int32_t dil  = 3;
    const int64_t hist = (kern - 1) * dil;

    std::vector<float> h_x(n_ch * n_tok * n_seq), h_st(hist * n_ch * n_seq), h_wf(kern * n_ch);
    fill_rand(h_x,  301 + n_tok + n_seq * 7, 0.5f);
    fill_rand(h_st, 302 + n_tok + n_seq * 7, 0.5f);
    fill_rand(h_wf, 303 + n_tok + n_seq * 7, 0.4f);

    ggml_context * wctx = ggml_init({ 8 * 1024 * 1024, nullptr, true });
    ggml_tensor * tw = ggml_new_tensor_3d(wctx, wtype, kern, 1, n_ch);
    ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors(wctx, rocm);
    ggml_backend_buffer_set_usage(wbuf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    std::vector<float> h_w_deq(kern * n_ch);
    if (wtype == GGML_TYPE_F32) {
        ggml_backend_tensor_set(tw, h_wf.data(), 0, ggml_nbytes(tw));
        h_w_deq = h_wf;
    } else if (wtype == GGML_TYPE_F16) {
        std::vector<ggml_fp16_t> h_wh(kern * n_ch);
        ggml_fp32_to_fp16_row(h_wf.data(), h_wh.data(), kern * n_ch);
        ggml_backend_tensor_set(tw, h_wh.data(), 0, ggml_nbytes(tw));
        ggml_fp16_to_fp32_row(h_wh.data(), h_w_deq.data(), kern * n_ch);
    } else {
        std::vector<ggml_bf16_t> h_wb(kern * n_ch);
        ggml_fp32_to_bf16_row(h_wf.data(), h_wb.data(), kern * n_ch);
        ggml_backend_tensor_set(tw, h_wb.data(), 0, ggml_nbytes(tw));
        ggml_bf16_to_fp32_row(h_wb.data(), h_w_deq.data(), kern * n_ch);
    }

    // Exact sequential F32 FMA reference (matching CPU / ggml_ssm_conv order for ALL T >= 1, incl. T <= 8) + GPU ggml_silu.
    auto run_seq_f32_ref = [&](std::vector<float> & out) {
        std::vector<float> conv_host(n_ch * n_tok * n_seq);
        for (int64_t s = 0; s < n_seq; ++s) {
            for (int64_t t = 0; t < n_tok; ++t) {
                for (int64_t c = 0; c < n_ch; ++c) {
                    const float * wc = h_w_deq.data() + c * kern;
                    float sum = 0.0f;
                    for (int64_t k = 0; k < kern; ++k) {
                        const int64_t pos = t + k * dil;
                        const float v = pos < hist
                            ? h_st[(s * n_ch + c) * hist + pos]
                            : h_x[(s * n_tok + (pos - hist)) * n_ch + c];
                        sum = std::fmaf(wc[k], v, sum);
                    }
                    conv_host[(s * n_tok + t) * n_ch + c] = sum;
                }
            }
        }
        ggml_context * gctx = ggml_init({ 4 * 1024 * 1024, nullptr, true });
        ggml_cgraph * gf = ggml_new_graph(gctx);
        ggml_tensor * tin = ggml_new_tensor_3d(gctx, GGML_TYPE_F32, n_ch, n_tok, n_seq);
        ggml_set_input(tin);
        ggml_tensor * res = ggml_silu(gctx, tin);
        ggml_set_output(res);
        ggml_build_forward_expand(gf, res);
        ggml_gallocr_t ga = ggml_gallocr_new(ggml_backend_get_default_buffer_type(rocm));
        ggml_gallocr_alloc_graph(ga, gf);
        ggml_backend_tensor_set(tin, conv_host.data(), 0, ggml_nbytes(tin));
        ggml_backend_graph_compute(rocm, gf);
        out.resize(ggml_nelements(res));
        ggml_backend_tensor_get(res, out.data(), 0, ggml_nbytes(res));
        ggml_gallocr_free(ga);
        ggml_free(gctx);
    };

    auto run_one = [&](bool fused, std::vector<float> & out) {
        ggml_context * gctx = ggml_init({ 16 * 1024 * 1024, nullptr, true });
        ggml_cgraph * gf = ggml_new_graph(gctx);
        ggml_tensor * tx  = ggml_new_tensor_3d(gctx, GGML_TYPE_F32, n_ch, n_tok, n_seq); ggml_set_input(tx);
        ggml_tensor * tst = ggml_new_tensor_3d(gctx, GGML_TYPE_F32, hist, n_ch, n_seq); ggml_set_input(tst);

        ggml_tensor * res = nullptr;
        if (fused && has_state) {
            res = ggml_qwen4_try_ple_conv(gctx, tx, tst, tw, dil);
        } else {
            ggml_tensor * padded = ggml_concat(gctx, tst, ggml_transpose(gctx, tx), 0);
            if (fused) {
                res = ggml_qwen4_try_ple_conv(gctx, padded, nullptr, tw, dil);
            } else {
                ggml_tensor * padded2 = ggml_reshape_3d(gctx, padded, padded->ne[0], 1, n_ch * n_seq);
                ggml_tensor * kshape  = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, kern, 1);
                ggml_tensor * im      = ggml_im2col(gctx, kshape, padded2, 1, 0, 0, 0, dil, 0, false, GGML_TYPE_F32);
                ggml_tensor * x4      = ggml_reshape_4d(gctx, im, kern, n_tok, n_ch, n_seq);
                ggml_tensor * y       = ggml_mul_mat(gctx, tw, x4);
                // Compare against F32-accumulated math (matching CPU / RDNA4 / CDNA / ggml_ssm_conv).
                // On RDNA3 default F16 mul_mat uses CUBLAS_COMPUTE_16F (v_wmma_f16) with FP16 rounding (~3.8e-4).
                ggml_prec_set_acc(y, GGML_PREC_F32);
                y = ggml_cont(gctx, ggml_permute(gctx, y, 2, 1, 0, 3));
                res = ggml_silu(gctx, ggml_reshape_3d(gctx, y, n_ch, n_tok, n_seq));
            }
        }
        ggml_set_output(res);
        ggml_build_forward_expand(gf, res);

        ggml_backend_t backends[2] = { rocm, cpu };
        ggml_backend_sched_t sched = ggml_backend_sched_new(backends, nullptr, 2, 256, false, true);
        ggml_backend_sched_alloc_graph(sched, gf);
        ggml_backend_tensor_set(tx,  h_x.data(),  0, ggml_nbytes(tx));
        ggml_backend_tensor_set(tst, h_st.data(), 0, ggml_nbytes(tst));
        ggml_backend_sched_graph_compute(sched, gf);

        out.resize(ggml_nelements(res));
        ggml_backend_tensor_get(res, out.data(), 0, ggml_nbytes(res));

        ggml_backend_sched_free(sched);
        ggml_free(gctx);
    };

    std::vector<float> ref, ref_seq, fused;
    run_one(false, ref);
    run_seq_f32_ref(ref_seq);
    run_one(true,  fused);

    ggml_backend_buffer_free(wbuf);
    ggml_free(wctx);

    char tag[96];
    snprintf(tag, sizeof(tag), "ple_conv(%s,state=%d,T=%d,S=%d)", ggml_type_name(wtype), (int) has_state, n_tok, n_seq);
    // 0-ULP bit-exact vs sequential F32 FMA reference for ALL T >= 1 (including T <= 8, no gap).
    bool ok = bit_exact(tag, fused, ref_seq);
    if (n_tok > 8) {
        // Also bit-exact vs GPU im2col + mul_mat(GGML_PREC_F32) rocBLAS SGEMM at T > 8.
        ok &= bit_exact(tag, fused, ref);
    } else {
        // At T <= 8 GPU stock mmvf accumulates pairwise float2 sums -> 1-2 F32 ULPs (~6e-8) vs sequential FMA.
        float max_d = 0.0f;
        for (size_t i = 0; i < fused.size(); ++i) {
            max_d = fmaxf(max_d, fabsf(fused[i] - ref[i]));
        }
        if (max_d > 1e-6f) {
            fprintf(stderr, "FAIL %s vs mmvf: max_diff=%.3e\n", tag, max_d);
            return false;
        }
    }
    if (ok) printf("PASS %s bit-exact vs seq-F32-ref\n", tag);
    return ok;
}

static bool test_ple_conv_mode_ab_parity(ggml_backend_t rocm, ggml_backend_t cpu, ggml_type wtype, int n_tok) {
    // Verify Mode A (direct x + state) is bit-exact against Mode B (concat padded) on the same inputs.
    const int64_t n_ch = 8192, kern = 4, dil = 3, hist = (kern - 1) * dil;
    std::vector<float> h_x(n_ch * n_tok), h_st(hist * n_ch), h_wf(kern * n_ch);
    fill_rand(h_x, 401 + n_tok, 0.5f);
    fill_rand(h_st, 402 + n_tok, 0.5f);
    fill_rand(h_wf, 403 + n_tok, 0.4f);

    ggml_context * wctx = ggml_init({ 8 * 1024 * 1024, nullptr, true });
    ggml_tensor * tw = ggml_new_tensor_3d(wctx, wtype, kern, 1, n_ch);
    ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors(wctx, rocm);
    ggml_backend_buffer_set_usage(wbuf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    if (wtype == GGML_TYPE_F16) {
        std::vector<ggml_fp16_t> h_wh(kern * n_ch);
        ggml_fp32_to_fp16_row(h_wf.data(), h_wh.data(), kern * n_ch);
        ggml_backend_tensor_set(tw, h_wh.data(), 0, ggml_nbytes(tw));
    } else {
        ggml_backend_tensor_set(tw, h_wf.data(), 0, ggml_nbytes(tw));
    }

    auto run_mode = [&](bool mode_a, std::vector<float> & out) {
        ggml_context * gctx = ggml_init({ 16 * 1024 * 1024, nullptr, true });
        ggml_cgraph * gf = ggml_new_graph(gctx);
        ggml_tensor * tx  = ggml_new_tensor_3d(gctx, GGML_TYPE_F32, n_ch, n_tok, 1); ggml_set_input(tx);
        ggml_tensor * tst = ggml_new_tensor_3d(gctx, GGML_TYPE_F32, hist, n_ch, 1); ggml_set_input(tst);
        ggml_tensor * res = mode_a
            ? ggml_qwen4_try_ple_conv(gctx, tx, tst, tw, (int32_t) dil)
            : ggml_qwen4_try_ple_conv(gctx, ggml_concat(gctx, tst, ggml_transpose(gctx, tx), 0), nullptr, tw, (int32_t) dil);
        ggml_set_output(res);
        ggml_build_forward_expand(gf, res);
        ggml_backend_t backends[2] = { rocm, cpu };
        ggml_backend_sched_t sched = ggml_backend_sched_new(backends, nullptr, 2, 256, false, true);
        ggml_backend_sched_alloc_graph(sched, gf);
        ggml_backend_tensor_set(tx, h_x.data(), 0, ggml_nbytes(tx));
        ggml_backend_tensor_set(tst, h_st.data(), 0, ggml_nbytes(tst));
        ggml_backend_sched_graph_compute(sched, gf);
        out.resize(ggml_nelements(res));
        ggml_backend_tensor_get(res, out.data(), 0, ggml_nbytes(res));
        ggml_backend_sched_free(sched);
        ggml_free(gctx);
    };

    std::vector<float> a, b;
    run_mode(true, a);
    run_mode(false, b);
    ggml_backend_buffer_free(wbuf);
    ggml_free(wctx);
    char tag[96];
    snprintf(tag, sizeof(tag), "ple_conv_modeAB(%s,T=%d)", ggml_type_name(wtype), n_tok);
    bool ok = bit_exact(tag, a, b);
    if (ok) printf("PASS %s bit-exact\n", tag);
    return ok;
}

static bool test_hc_up_pre(ggml_backend_t rocm, ggml_backend_t cpu, int64_t n_lo, int n_tok, bool with_mm) {
    const int64_t n_embd = 2048;
    const int64_t hc     = 4;
    const int64_t n_out  = 512;

    std::vector<float> h_xn(n_embd * hc * n_tok), h_lo(n_lo * n_tok), h_wup_f(n_lo * hc * n_embd), h_mm_f(n_embd * n_out);
    fill_rand(h_xn,    301 + n_tok + (uint32_t) n_lo, 0.5f);
    fill_rand(h_lo,    302 + n_tok + (uint32_t) n_lo, 0.6f);
    fill_rand(h_wup_f, 303 + n_tok + (uint32_t) n_lo, 0.25f);
    fill_rand(h_mm_f,  304 + n_tok + (uint32_t) n_lo, 0.2f);

    std::vector<uint8_t> h_wup_q8(ggml_row_size(GGML_TYPE_Q8_0, n_lo) * (hc * n_embd));
    std::vector<uint8_t> h_mm_q8(ggml_row_size(GGML_TYPE_Q8_0, n_embd) * n_out);
    ggml_quantize_chunk(GGML_TYPE_Q8_0, h_wup_f.data(), h_wup_q8.data(), 0, hc * n_embd, n_lo, nullptr);
    ggml_quantize_chunk(GGML_TYPE_Q8_0, h_mm_f.data(),  h_mm_q8.data(),  0, n_out, n_embd, nullptr);

    ggml_context * wctx = ggml_init({ 16 * ggml_tensor_overhead(), nullptr, true });
    ggml_tensor * tw_up = ggml_new_tensor_2d(wctx, GGML_TYPE_Q8_0, n_lo, hc * n_embd);
    ggml_set_name(tw_up, "blk.0.hc_attn_up.weight");
    ggml_tensor * tw_mm = ggml_new_tensor_2d(wctx, GGML_TYPE_Q8_0, n_embd, n_out);
    ggml_set_name(tw_mm, "blk.0.ffn_up_shexp.weight");
    ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors(wctx, rocm);
    ggml_backend_buffer_set_usage(wbuf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    ggml_backend_tensor_set(tw_up, h_wup_q8.data(), 0, ggml_nbytes(tw_up));
    ggml_backend_tensor_set(tw_mm, h_mm_q8.data(),  0, ggml_nbytes(tw_mm));

    auto run_one = [&](bool mark, std::vector<float> & y_mix, std::vector<float> & y_mm) {
        ggml_context * ictx = ggml_init({ 16 * ggml_tensor_overhead(), nullptr, true });
        ggml_tensor * txn = ggml_new_tensor_2d(ictx, GGML_TYPE_F32, hc * n_embd, n_tok);
        ggml_tensor * tlo = ggml_new_tensor_2d(ictx, GGML_TYPE_F32, n_lo, n_tok);
        ggml_backend_buffer_t ibuf = ggml_backend_alloc_ctx_tensors(ictx, rocm);
        ggml_backend_tensor_set(txn, h_xn.data(), 0, ggml_nbytes(txn));
        ggml_backend_tensor_set(tlo, h_lo.data(), 0, ggml_nbytes(tlo));

        ggml_context * gctx = ggml_init({ 16 * 1024 * 1024, nullptr, true });
        ggml_cgraph * gf = ggml_new_graph(gctx);

        ggml_tensor * gate = ggml_mul_mat(gctx, tw_up, tlo);
        if (mark) {
            ggml_q35moe_fuse_mark_entry(gate, GGML_KPERF_QWEN4_HC_UP_PRE);
        }
        ggml_tensor * mixed = ggml_dsv4_hc_pre_gated(gctx,
                ggml_reshape_3d(gctx, txn,  n_embd, hc, n_tok),
                ggml_reshape_3d(gctx, gate, n_embd, hc, n_tok), 1.0f / (float) hc);
        ggml_tensor * out_mm = with_mm ? ggml_mul_mat(gctx, tw_mm, mixed) : nullptr;
        ggml_build_forward_expand(gf, mixed);
        if (out_mm) {
            ggml_build_forward_expand(gf, out_mm);
        }

        ggml_backend_t backends[2] = { rocm, cpu };
        ggml_backend_sched_t sched = ggml_backend_sched_new(backends, nullptr, 2, 256, false, true);
        ggml_backend_sched_alloc_graph(sched, gf);
        ggml_backend_sched_graph_compute(sched, gf);

        y_mix.resize(ggml_nelements(mixed));
        ggml_backend_tensor_get(mixed, y_mix.data(), 0, ggml_nbytes(mixed));
        if (out_mm) {
            y_mm.resize(ggml_nelements(out_mm));
            ggml_backend_tensor_get(out_mm, y_mm.data(), 0, ggml_nbytes(out_mm));
        }

        ggml_backend_sched_free(sched);
        ggml_free(gctx);
        ggml_backend_buffer_free(ibuf);
        ggml_free(ictx);
    };

    std::vector<float> rm, rmm, fm, fmm;
    run_one(false, rm, rmm);
    g_pf_made = 0;
    g_pf_taken = 0;
    g_up_pre_hits = 0;
    run_one(true,  fm, fmm);

    ggml_backend_buffer_free(wbuf);
    ggml_free(wctx);

    char tag[96];
    bool ok = true;
    snprintf(tag, sizeof(tag), "hc_up_pre(K=%lld,T=%d,mm=%d).mixed", (long long) n_lo, n_tok, (int) with_mm);
    ok &= bit_exact(tag, fm, rm);
    if (with_mm) {
        snprintf(tag, sizeof(tag), "hc_up_pre(K=%lld,T=%d,mm=1).mm", (long long) n_lo, n_tok);
        ok &= bit_exact(tag, fmm, rmm);
    }
    if (n_tok >= 64) {
        if (g_up_pre_hits != 1) {
            fprintf(stderr, "FAIL hc_up_pre(K=%lld,T=%d,mm=%d) hits=%d (want 1)\n",
                    (long long) n_lo, n_tok, (int) with_mm, g_up_pre_hits);
            ok = false;
        }
        if (with_mm && (g_pf_made != 1 || g_pf_taken != 1)) {
            fprintf(stderr, "FAIL hc_up_pre(K=%lld,T=%d,mm=1) pfq8 made=%d taken=%d (want 1, 1)\n",
                    (long long) n_lo, n_tok, g_pf_made, g_pf_taken);
            ok = false;
        }
    }
    if (ok) {
        printf("PASS hc_up_pre(K=%lld, T=%d, mm=%d) bit-exact (hits=%d pfq8 made=%d taken=%d)\n",
               (long long) n_lo, n_tok, (int) with_mm, g_up_pre_hits, g_pf_made, g_pf_taken);
    }
    return ok;
}

// alias: the norm output in the memory of x (gallocr may place it there: the hc_post is the last reader of x)
static bool test_hc_post_nof32(ggml_backend_t rocm, ggml_backend_t cpu, int n_tok, bool inject_conflict = false, bool alias = false) {
    const int64_t n_embd = 2048;
    const int64_t hc     = 4;
    const int64_t n_lo   = 256;
    const int64_t hc_dim = hc * n_embd;

    std::vector<float> h_x(n_embd * n_tok), h_res(hc_dim * n_tok), h_inj((n_lo + hc) * n_tok), h_wn(hc_dim);
    std::vector<float> h_wdi_f(hc_dim * (n_lo + hc)), h_wup_f(n_lo * hc_dim);
    fill_rand(h_x,     501 + n_tok, 0.5f);
    fill_rand(h_res,   502 + n_tok, 0.5f);
    fill_rand(h_inj,   503 + n_tok, 0.4f);
    fill_rand(h_wn,    504 + n_tok, 0.3f);
    fill_rand(h_wdi_f, 505 + n_tok, 0.2f);
    fill_rand(h_wup_f, 506 + n_tok, 0.2f);

    std::vector<uint8_t> h_wdi_q8(ggml_row_size(GGML_TYPE_Q8_0, hc_dim) * (n_lo + hc));
    std::vector<uint8_t> h_wup_q8(ggml_row_size(GGML_TYPE_Q8_0, n_lo) * hc_dim);
    ggml_quantize_chunk(GGML_TYPE_Q8_0, h_wdi_f.data(), h_wdi_q8.data(), 0, n_lo + hc, hc_dim, nullptr);
    ggml_quantize_chunk(GGML_TYPE_Q8_0, h_wup_f.data(), h_wup_q8.data(), 0, hc_dim, n_lo, nullptr);

    ggml_context * wctx = ggml_init({ 16 * ggml_tensor_overhead(), nullptr, true });
    ggml_tensor * twn  = ggml_new_tensor_2d(wctx, GGML_TYPE_F32,  n_embd, hc);
    ggml_tensor * twdi = ggml_new_tensor_2d(wctx, GGML_TYPE_Q8_0, hc_dim, n_lo + hc);
    ggml_set_name(twdi, "blk.1.hc_attn_down_inject.weight");
    ggml_tensor * twup = ggml_new_tensor_2d(wctx, GGML_TYPE_Q8_0, n_lo, hc_dim);
    ggml_set_name(twup, "blk.1.hc_attn_up.weight");
    ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors(wctx, rocm);
    ggml_backend_buffer_set_usage(wbuf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    ggml_backend_tensor_set(twn,  h_wn.data(),     0, ggml_nbytes(twn));
    ggml_backend_tensor_set(twdi, h_wdi_q8.data(), 0, ggml_nbytes(twdi));
    ggml_backend_tensor_set(twup, h_wup_q8.data(), 0, ggml_nbytes(twup));

    auto run_one = [&](bool mark, std::vector<float> & y_post, std::vector<float> & y_inj, std::vector<float> & y_mix) {
        ggml_context * ictx = ggml_init({ 16 * ggml_tensor_overhead(), nullptr, true });
        ggml_context * xctx = ggml_init({ 2 * ggml_tensor_overhead(), nullptr, true });
        ggml_tensor * tx   = ggml_new_tensor_2d(alias ? xctx : ictx, GGML_TYPE_F32, n_embd, n_tok);
        ggml_tensor * tres = ggml_new_tensor_3d(ictx, GGML_TYPE_F32, n_embd, hc, n_tok);
        ggml_tensor * tinj_full = ggml_new_tensor_2d(ictx, GGML_TYPE_F32, n_lo + hc, n_tok);
        ggml_backend_buffer_t ibuf = ggml_backend_alloc_ctx_tensors(ictx, rocm);
        // alias: x at the start of a buffer of its own that the norm output (hc times larger) covers as well
        ggml_backend_buffer_t xbuf = nullptr;
        if (alias) {
            xbuf = ggml_backend_buft_alloc_buffer(ggml_backend_get_default_buffer_type(rocm), (size_t) hc_dim * n_tok * sizeof(float));
            ggml_backend_tensor_alloc(xbuf, tx, ggml_backend_buffer_get_base(xbuf));
        }
        ggml_backend_tensor_set(tx,        h_x.data(),   0, ggml_nbytes(tx));
        ggml_backend_tensor_set(tres,      h_res.data(), 0, ggml_nbytes(tres));
        ggml_backend_tensor_set(tinj_full, h_inj.data(), 0, ggml_nbytes(tinj_full));

        ggml_context * gctx = ggml_init({ 16 * 1024 * 1024, nullptr, true });
        ggml_cgraph * gf = ggml_new_graph(gctx);

        ggml_tensor * inj0 = ggml_view_2d(gctx, tinj_full, hc, n_tok, tinj_full->nb[1], n_lo * sizeof(float));
        ggml_tensor * sig  = ggml_sigmoid(gctx, inj0);
        if (mark) {
            ggml_q35moe_fuse_mark_entry(sig, GGML_KPERF_QWEN4_HC_FUSE);
        }
        ggml_tensor * sc   = ggml_scale(gctx, sig, 2.0f);
        ggml_tensor * post = ggml_dsv4_hc_post(gctx, tx, tres, sc, nullptr);
        ggml_set_output(post); // mirrors real qwen4exp where res_hc (post) stays live until the next build_hc_combine
        ggml_tensor * xn   = ggml_mul(gctx, ggml_rms_norm(gctx, post, 1e-6f), twn);
        if (alias) {
            ggml_backend_tensor_alloc(xbuf, xn, ggml_backend_buffer_get_base(xbuf));
        }
        ggml_tensor * xnf  = ggml_reshape_2d(gctx, xn, hc_dim, n_tok);
        ggml_tensor * ldi  = ggml_scale(gctx, ggml_mul_mat(gctx, twdi, xnf), 1.0f / (float) hc);
        ggml_tensor * lo   = ggml_silu(gctx, ggml_view_2d(gctx, ldi, n_lo, n_tok, ldi->nb[1], 0));
        ggml_tensor * inj1 = ggml_view_2d(gctx, ldi, hc, n_tok, ldi->nb[1], n_lo * sizeof(float));
        ggml_tensor * post_touch = nullptr;
        if (inject_conflict) {
            // Intervening non-MUL_MAT op referencing post between mm_down and hc_up_pre must cause
            // qwen4_hc_post_can_nof32 (shared qwen4_hc_rms_node_conflicts) to decline cleanly.
            post_touch = ggml_scale(gctx, post, 1.0f);
            ggml_set_output(post_touch);
        }
        ggml_tensor * gate = ggml_mul_mat(gctx, twup, lo);
        if (mark) {
            ggml_q35moe_fuse_mark_entry(gate, GGML_KPERF_QWEN4_HC_UP_PRE);
        }
        ggml_tensor * mix  = ggml_dsv4_hc_pre_gated(gctx,
                ggml_reshape_3d(gctx, xnf,  n_embd, hc, n_tok),
                ggml_reshape_3d(gctx, gate, n_embd, hc, n_tok), 1.0f / (float) hc);
        ggml_build_forward_expand(gf, post);
        ggml_build_forward_expand(gf, inj1);
        if (post_touch != nullptr) {
            ggml_build_forward_expand(gf, post_touch);
        }
        ggml_build_forward_expand(gf, mix);

        ggml_backend_t backends[2] = { rocm, cpu };
        ggml_backend_sched_t sched = ggml_backend_sched_new(backends, nullptr, 2, 256, false, true);
        ggml_backend_sched_alloc_graph(sched, gf);
        ggml_backend_sched_graph_compute(sched, gf);

        y_post.resize(ggml_nelements(post));
        y_inj.resize(ggml_nelements(ldi));
        y_mix.resize(ggml_nelements(mix));
        ggml_backend_tensor_get(post, y_post.data(), 0, ggml_nbytes(post));
        ggml_backend_tensor_get(ldi,  y_inj.data(),  0, ggml_nbytes(ldi));
        ggml_backend_tensor_get(mix,  y_mix.data(),  0, ggml_nbytes(mix));

        ggml_backend_sched_free(sched);
        ggml_free(gctx);
        ggml_backend_buffer_free(ibuf);
        if (xbuf != nullptr) {
            ggml_backend_buffer_free(xbuf);
        }
        ggml_free(xctx);
        ggml_free(ictx);
    };

    std::vector<float> rp, ri, rm, fp, fi, fm;
    run_one(false, rp, ri, rm);
    g_post_nof32_hits = 0;
    g_up_pre_inorm_hits = 0;
    g_nof32_alias_hits = 0;
    run_one(true,  fp, fi, fm);

    ggml_backend_buffer_free(wbuf);
    ggml_free(wctx);

    char tag[96];
    bool ok = true;
    snprintf(tag, sizeof(tag), "hc_post_nof32(T=%d, alias=%d).post", n_tok, (int) alias);
    ok &= bit_exact(tag, fp, rp);
    snprintf(tag, sizeof(tag), "hc_post_nof32(T=%d, alias=%d).lo_inj", n_tok, (int) alias);
    ok &= bit_exact(tag, fi, ri);
    snprintf(tag, sizeof(tag), "hc_post_nof32(T=%d, alias=%d).mixed", n_tok, (int) alias);
    ok &= bit_exact(tag, fm, rm);
    // with the norm output over x the 5-node form is taken only by qwen4.hc_nof32_alias, in the nof32 form
    const bool alias_on = ggml_kperf_on(GGML_KPERF_QWEN4_HC_NOF32_ALIAS);
    const int want_hits  = inject_conflict || (alias && !alias_on) ? 0 : 1;
    const int want_alias = alias && alias_on && !inject_conflict ? 1 : 0;
    if (g_post_nof32_hits != want_hits || g_up_pre_inorm_hits != want_hits || g_nof32_alias_hits != want_alias) {
        fprintf(stderr, "FAIL hc_post_nof32(T=%d conflict=%d alias=%d): nof32_hits=%d inorm_hits=%d alias_hits=%d (want %d, %d, %d)\n",
                n_tok, int(inject_conflict), int(alias), g_post_nof32_hits, g_up_pre_inorm_hits, g_nof32_alias_hits, want_hits, want_hits, want_alias);
        ok = false;
    }
    if (ok) {
        printf("PASS hc_post_nof32(T=%d conflict=%d alias=%d) bit-exact (nof32_hits=%d inorm_hits=%d alias_hits=%d)\n",
               n_tok, int(inject_conflict), int(alias), g_post_nof32_hits, g_up_pre_inorm_hits, g_nof32_alias_hits);
    }
    return ok;
}

enum class hc_probe { plain, project, view_output, gate_reader, view_reader, f32_input, lo_reader, lo_stride };

// alias (with_post_nof32 only): the norm output in the memory of x (1: as gallocr places it in Qwen4, the alias form of
// qwen4.hc_nof32_alias) or of post (2: no 5-node form), with qwen4.hc_down_q8 running the down product
static bool test_hc_down_q8(ggml_backend_t rocm, ggml_backend_t cpu, int64_t n_lo, int n_tok, bool with_post_nof32,
        bool sc_is_output = false, int64_t hc = 4, bool mark_gate = true, int alias = 0, hc_probe probe = hc_probe::plain,
        int64_t n_embd = 2048) {
    const int64_t hc_dim = hc * n_embd;

    std::vector<float> h_x(n_embd * n_tok), h_res(hc_dim * n_tok), h_inj((n_lo + hc) * n_tok), h_wn(hc_dim);
    std::vector<float> h_wdi_f(hc_dim * (n_lo + hc)), h_wup_f(n_lo * hc_dim);
    fill_rand(h_x,     601 + n_tok + (uint32_t) n_lo, 0.5f);
    fill_rand(h_res,   602 + n_tok + (uint32_t) n_lo, 0.5f);
    fill_rand(h_inj,   603 + n_tok + (uint32_t) n_lo, 0.4f);
    fill_rand(h_wn,    604 + n_tok + (uint32_t) n_lo, 0.3f);
    fill_rand(h_wdi_f, 605 + n_tok + (uint32_t) n_lo, 0.2f);
    fill_rand(h_wup_f, 606 + n_tok + (uint32_t) n_lo, 0.2f);

    std::vector<uint8_t> h_wdi_q8(ggml_row_size(GGML_TYPE_Q8_0, hc_dim) * (n_lo + hc));
    std::vector<uint8_t> h_wup_q8(ggml_row_size(GGML_TYPE_Q8_0, n_lo) * hc_dim);
    ggml_quantize_chunk(GGML_TYPE_Q8_0, h_wdi_f.data(), h_wdi_q8.data(), 0, n_lo + hc, hc_dim, nullptr);
    ggml_quantize_chunk(GGML_TYPE_Q8_0, h_wup_f.data(), h_wup_q8.data(), 0, hc_dim, n_lo, nullptr);

    ggml_context * wctx = ggml_init({ 16 * ggml_tensor_overhead(), nullptr, true });
    ggml_tensor * twn  = ggml_new_tensor_2d(wctx, GGML_TYPE_F32,  n_embd, hc);
    ggml_tensor * twdi = ggml_new_tensor_2d(wctx, GGML_TYPE_Q8_0, hc_dim, n_lo + hc);
    ggml_set_name(twdi, "blk.2.hc_attn_down_inject.weight");
    ggml_tensor * twup = ggml_new_tensor_2d(wctx, GGML_TYPE_Q8_0, n_lo, hc_dim);
    ggml_set_name(twup, "blk.2.hc_attn_up.weight");
    ggml_tensor * tw = probe == hc_probe::project ? ggml_new_tensor_2d(wctx, GGML_TYPE_Q8_0, n_embd, 64) : nullptr;
    ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors(wctx, rocm);
    ggml_backend_buffer_set_usage(wbuf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    ggml_backend_tensor_set(twn,  h_wn.data(),     0, ggml_nbytes(twn));
    ggml_backend_tensor_set(twdi, h_wdi_q8.data(), 0, ggml_nbytes(twdi));
    ggml_backend_tensor_set(twup, h_wup_q8.data(), 0, ggml_nbytes(twup));
    if (tw) {
        GGML_ASSERT(ggml_nbytes(tw) <= h_wdi_q8.size());
        ggml_backend_tensor_set(tw, h_wdi_q8.data(), 0, ggml_nbytes(tw));
    }

    const bool decode = n_tok <= 4;
    std::vector<float> scaled[2], activated[2], projected[2], extra[2];
    auto run_one = [&](bool mark, std::vector<float> & y_inj, std::vector<float> & y_mix) {
        ggml_context * ictx = ggml_init({ 16 * ggml_tensor_overhead(), nullptr, true });
        ggml_context * xctx = ggml_init({ 2 * ggml_tensor_overhead(), nullptr, true });
        ggml_tensor * tx        = ggml_new_tensor_2d(alias == 1 ? xctx : ictx, GGML_TYPE_F32, n_embd, n_tok);
        ggml_tensor * tres      = ggml_new_tensor_3d(ictx, GGML_TYPE_F32, n_embd, hc, n_tok);
        ggml_tensor * tinj_full = ggml_new_tensor_2d(ictx, GGML_TYPE_F32, n_lo + hc, n_tok);
        ggml_backend_buffer_t ibuf = ggml_backend_alloc_ctx_tensors(ictx, rocm);
        // alias: a buffer that holds the norm output (hc times the size of x) and x (1) or post (2) at its start
        ggml_backend_buffer_t abuf = nullptr;
        if (alias != 0) {
            abuf = ggml_backend_buft_alloc_buffer(ggml_backend_get_default_buffer_type(rocm), (size_t) hc_dim * n_tok * sizeof(float));
        }
        if (alias == 1) {
            ggml_backend_tensor_alloc(abuf, tx, ggml_backend_buffer_get_base(abuf));
        }
        ggml_backend_tensor_set(tx,        h_x.data(),   0, ggml_nbytes(tx));
        ggml_backend_tensor_set(tres,      h_res.data(), 0, ggml_nbytes(tres));
        ggml_backend_tensor_set(tinj_full, h_inj.data(), 0, ggml_nbytes(tinj_full));

        ggml_context * gctx = ggml_init({ 16 * 1024 * 1024, nullptr, true });
        ggml_cgraph * gf = ggml_new_graph(gctx);

        ggml_tensor * post = nullptr;
        ggml_tensor * xnf  = nullptr;
        if (with_post_nof32) {
            ggml_tensor * inj0 = ggml_view_2d(gctx, tinj_full, hc, n_tok, tinj_full->nb[1], n_lo * sizeof(float));
            ggml_tensor * sig  = ggml_sigmoid(gctx, inj0);
            if (mark) {
                ggml_q35moe_fuse_mark_entry(sig, GGML_KPERF_QWEN4_HC_FUSE);
            }
            ggml_tensor * sc0  = ggml_scale(gctx, sig, 2.0f);
            post = ggml_dsv4_hc_post(gctx, tx, tres, sc0, nullptr);
            ggml_set_output(post);
            if (alias == 2) {
                ggml_backend_tensor_alloc(abuf, post, ggml_backend_buffer_get_base(abuf));
            }
            ggml_tensor * xn = ggml_mul(gctx, ggml_rms_norm(gctx, post, 1e-6f), twn);
            if (alias != 0) {
                ggml_backend_tensor_alloc(abuf, xn, ggml_backend_buffer_get_base(abuf));
            }
            xnf = ggml_reshape_2d(gctx, xn, hc_dim, n_tok);
        } else {
            // Layer-0 style input: xn is already materialized F32 (no pfq8 copy from hc_post).
            xnf = ggml_reshape_2d(gctx, tres, hc_dim, n_tok);
        }

        ggml_tensor * mm_down = ggml_mul_mat(gctx, twdi, xnf);
        if (mark) {
            ggml_q35moe_fuse_mark_entry(mm_down, GGML_KPERF_QWEN4_HC_DOWN_Q8);
        }
        ggml_tensor * ldi  = ggml_scale(gctx, mm_down, 1.0f / (float) hc);
        if (sc_is_output) {
            ggml_set_output(ldi); // negative guard: must decline hc_down_q8 because lo rows of ldi are observed!
        }
        const size_t lo_stride = probe == hc_probe::lo_stride ? n_lo * sizeof(float) : ldi->nb[1];
        ggml_tensor * lo   = ggml_silu(gctx, ggml_view_2d(gctx, ldi, n_lo, n_tok, lo_stride, 0));
        ggml_tensor * inj1 = ggml_view_2d(gctx, ldi, hc, n_tok, ldi->nb[1], n_lo * sizeof(float));
        ggml_tensor * gate = ggml_mul_mat(gctx, twup, lo);
        if (mark && mark_gate) {
            ggml_q35moe_fuse_mark_entry(gate, GGML_KPERF_QWEN4_HC_UP_PRE);
        }
        if (decode && sc_is_output) {
            ggml_set_output(lo);
            ggml_set_output(gate);
        }
        const bool cpu_gate = probe == hc_probe::f32_input;
        if (cpu_gate) {
            const bool set = ggml_prec_set_src(gate, GGML_PREC_F32, 1);
            // A Q8_0 product with forced F32 input precision is not supported by ROCm.
            GGML_ASSERT(set && !ggml_backend_supports_op(rocm, gate) && ggml_backend_supports_op(cpu, gate));
        }
        ggml_tensor * gate_view = ggml_reshape_3d(gctx, gate, n_embd, hc, n_tok);
        ggml_tensor * mix = ggml_dsv4_hc_pre_gated(gctx,
                ggml_reshape_3d(gctx, xnf, n_embd, hc, n_tok), gate_view, 1.0f / (float) hc);
        ggml_tensor * consumer = nullptr;
        if (probe == hc_probe::project) {
            consumer = ggml_mul_mat(gctx, tw, mix);
        } else if (probe == hc_probe::lo_reader) {
            consumer = ggml_scale(gctx, lo, 0.75f);
        } else if (probe == hc_probe::view_output) {
            consumer = gate_view;
        } else if (probe == hc_probe::gate_reader || probe == hc_probe::view_reader) {
            consumer = ggml_scale(gctx, probe == hc_probe::gate_reader ? gate : gate_view, 0.75f);
        }
        if (consumer) {
            ggml_set_output(mix);
            ggml_set_output(consumer);
        }
        // Materialize inject through a contiguous copy so we read only the [n_lo..n_lo+hc) inject slice.
        ggml_tensor * inj_out = ggml_cont(gctx, inj1);
        ggml_set_output(inj_out);
        if (post != nullptr) {
            ggml_build_forward_expand(gf, post);
        }
        if (sc_is_output) {
            ggml_build_forward_expand(gf, ldi);
        }
        ggml_build_forward_expand(gf, mix);
        if (consumer && consumer != gate_view) {
            ggml_build_forward_expand(gf, consumer);
        }
        ggml_build_forward_expand(gf, inj_out);

        const char * prev_arch = nullptr;
        if (decode && !mark) {
            prev_arch = ggml_kperf_set_thread_model("gpt-oss");
        }
        ggml_backend_t backends[2] = { rocm, cpu };
        ggml_backend_sched_t sched = ggml_backend_sched_new(backends, nullptr, 2, 256, false, true);
        const bool allocated = ggml_backend_sched_alloc_graph(sched, gf);
        GGML_ASSERT(allocated);
        if (decode) {
            GGML_ASSERT(ggml_backend_sched_get_tensor_backend(sched, mm_down) == rocm);
            GGML_ASSERT(ggml_backend_sched_get_tensor_backend(sched, gate) == (cpu_gate ? cpu : rocm));
            for (ggml_tensor * t : { ldi, lo, mix }) {
                GGML_ASSERT(ggml_backend_sched_get_tensor_backend(sched, t) == rocm);
            }
            GGML_ASSERT(!tw || ggml_backend_sched_get_tensor_backend(sched, consumer) == rocm);
        }
        auto append = [](ggml_tensor * t, std::vector<float> & values) {
            const size_t start = values.size();
            values.resize(start + ggml_nelements(t));
            ggml_backend_tensor_get(t, values.data() + start, 0, ggml_nbytes(t));
        };
        for (int rep = 0; rep < (decode ? 4 : 1); ++rep) {
            if (decode) {
                fill_rand(h_res, 602 + rep, rep == 1 ? 0.0f : 0.5f);
                ggml_backend_tensor_set(tres, h_res.data(), 0, ggml_nbytes(tres));
            }
            const ggml_status status = ggml_backend_sched_graph_compute(sched, gf);
            GGML_ASSERT(status == GGML_STATUS_SUCCESS);
            if (decode && sc_is_output) {
                append(ldi,  scaled[mark]);
                append(lo,   activated[mark]);
                append(gate, projected[mark]);
            }
            if (consumer) {
                append(consumer, extra[mark]);
            }
            append(inj_out, y_inj);
            append(mix,     y_mix);
        }
        if (decode && !mark) {
            ggml_kperf_set_thread_model(prev_arch);
        }

        ggml_backend_sched_free(sched);
        ggml_free(gctx);
        ggml_backend_buffer_free(ibuf);
        if (abuf != nullptr) {
            ggml_backend_buffer_free(abuf);
        }
        ggml_free(xctx);
        ggml_free(ictx);
    };

    std::vector<float> ri, rm, fi, fm;
    g_lo_hits = g_dec_made = g_dec_taken = 0;
    g_up_one_hits[0] = g_up_one_hits[1] = g_up4_hits[0] = g_up4_hits[1] = g_pre_dec_hits = 0;
    g_down_lean_hits = g_down_adj_hits = 0;
    run_one(false, ri, rm);
    const bool stock_down = g_down_lean_hits == 0 && g_down_adj_hits == 0;
    const bool stock = g_lo_hits == 0 && g_dec_made == 0 && g_dec_taken == 0 &&
            g_up_one_hits[0] == 0 && g_up_one_hits[1] == 0 && g_up4_hits[0] == 0 && g_up4_hits[1] == 0 && g_pre_dec_hits == 0;
    g_post_nof32_hits = 0;
    g_down_q8_hits = 0;
    g_up_pre_inorm_hits = 0;
    g_up_pre_loq8_hits = 0;
    g_nof32_alias_hits = 0;
    g_lo_hits = g_dec_made = g_dec_taken = 0;
    g_up_one_hits[0] = g_up_one_hits[1] = g_up4_hits[0] = g_up4_hits[1] = g_pre_dec_hits = 0;
    run_one(true, fi, fm);

    ggml_backend_buffer_free(wbuf);
    ggml_free(wctx);

    char tag[160];
    bool ok = true;
    snprintf(tag, sizeof(tag), "hc_down_q8(nlo=%lld,hc=%lld,T=%d,nf32=%d,out=%d,mg=%d,alias=%d).inj", (long long) n_lo, (long long) hc, n_tok, int(with_post_nof32), int(sc_is_output), int(mark_gate), alias);
    ok &= bit_exact(tag, fi, ri);
    snprintf(tag, sizeof(tag), "hc_down_q8(nlo=%lld,hc=%lld,T=%d,nf32=%d,out=%d,mg=%d,alias=%d).mix", (long long) n_lo, (long long) hc, n_tok, int(with_post_nof32), int(sc_is_output), int(mark_gate), alias);
    ok &= bit_exact(tag, fm, rm);
    if (decode) {
        const size_t count = rm.size() / 4;
        ok &= stock && count != 0 && std::any_of(rm.begin(), rm.begin() + count, [](float x) { return x != 0; }) &&
                std::all_of(rm.begin() + count, rm.begin() + 2*count, [](float x) { return x == 0; });
        if (sc_is_output) {
            ok &= bit_exact("hc_lo.scale", scaled[1], scaled[0]);
            ok &= bit_exact("hc_lo.silu", activated[1], activated[0]);
            ok &= bit_exact("hc_lo.gate", projected[1], projected[0]);
        }
        const bool decq8 = ggml_kperf_on(GGML_KPERF_QWEN35MOE_DECQ8);
        const bool four = n_tok == 4 && n_embd == 2048 && n_lo == 256 && hc == 4 && ggml_kperf_on(GGML_KPERF_QWEN4_HC_LO_FEW) &&
                probe != hc_probe::lo_reader && probe != hc_probe::lo_stride;
        const bool hit = decq8 && ggml_kperf_on(GGML_KPERF_QWEN4_HC_LO) && probe != hc_probe::f32_input && (n_tok == 1 || four) && mark_gate;
        ok &= (g_lo_hits > 0) == hit;
        if (probe != hc_probe::plain && probe != hc_probe::f32_input && probe != hc_probe::lo_stride) {
            ok &= !extra[0].empty() && extra[0].size() == extra[1].size() &&
                    memcmp(extra[0].data(), extra[1].data(), extra[0].size()*sizeof(float)) == 0;
        }
        const bool up = hit && ggml_kperf_on(GGML_KPERF_QWEN4_HC_UP_ONE) && n_embd == 2048 && n_lo == 256 && hc == 4 && !sc_is_output &&
                (probe == hc_probe::plain || probe == hc_probe::project);
        const bool up_one = up && n_tok == 1;
        const bool up4 = up && four && ggml_kperf_on(GGML_KPERF_QWEN4_HC_UP_FEW) && ggml_kperf_on(GGML_KPERF_HIP_MMVQ_RDNA3);
        const bool copy = probe == hc_probe::project && decq8;
        ok &= g_up_one_hits[0] == (up_one && !copy ? g_lo_hits : 0);
        ok &= g_up_one_hits[1] == (up_one &&  copy ? g_lo_hits : 0);
        ok &= g_up4_hits[0] == (up4 && !copy ? g_lo_hits : 0);
        ok &= g_up4_hits[1] == (up4 &&  copy ? g_lo_hits : 0);
        ok &= (g_pre_dec_hits > 0) == (copy && !up_one && !up4);
        // A fused gate reads private Lo. With a projected mix its consumer takes the public copy instead.
        ok &= g_dec_made == g_lo_hits - g_up_one_hits[0] - g_up4_hits[0] + g_pre_dec_hits;
        ok &= g_dec_taken == g_dec_made && g_down_q8_hits == 0;
        if (n_embd != 2048) {
            printf("%s hc_width n_embd=%lld T=%d lo=%d up=%d up4=%d\n", ok ? "PASS" : "FAIL", (long long) n_embd, n_tok,
                    g_lo_hits, g_up_one_hits[0] + g_up_one_hits[1], g_up4_hits[0] + g_up4_hits[1]);
        }
        printf("%s hc_lo(nlo=%lld,T=%d,hc=%lld,out=%d,mg=%d) pack=%d made=%d taken=%d probe=%d up=%d/%d preq=%d\n",
                ok ? "PASS" : "FAIL", (long long) n_lo, n_tok, (long long) hc, int(sc_is_output), int(mark_gate),
                g_lo_hits, g_dec_made, g_dec_taken, int(probe), g_up_one_hits[0], g_up_one_hits[1], g_pre_dec_hits);
        if (n_tok == 4) {
            printf("%s hc_up4(nlo=%lld,hc=%lld,out=%d,mg=%d) probe=%d up4=%d/%d made=%d taken=%d\n",
                    ok ? "PASS" : "FAIL", (long long) n_lo, (long long) hc, int(sc_is_output), int(mark_gate),
                    int(probe), g_up4_hits[0], g_up4_hits[1], g_dec_made, g_dec_taken);
        }
        return ok;
    }
    // the norm output over x: the 5-node form only through qwen4.hc_nof32_alias (nof32 form); over post: never
    const bool alias_on  = ggml_kperf_on(GGML_KPERF_QWEN4_HC_NOF32_ALIAS);
    const int want_down  = (!sc_is_output && mark_gate && hc <= 16) ? 1 : 0; // hc_down_q8 takes at most 16 streams
    const int want_nf32  = (with_post_nof32 && mark_gate && (alias == 0 || (alias == 1 && alias_on))) ? 1 : 0;
    const int want_alias = (alias == 1 && want_nf32) ? 1 : 0;
    const bool lean = want_down && n_lo == 256 && hc == 4 && hc_dim == 8192 && n_tok <= 2048 && ggml_kperf_on(GGML_KPERF_QWEN4_HC_DOWN_FMA);
    const bool adjacent = lean && n_tok > 256 && ggml_kperf_on(GGML_KPERF_QWEN4_PP_LAYOUT);
    if (!stock_down || g_down_lean_hits != int(lean) || g_down_adj_hits != int(adjacent)) {
        fprintf(stderr, "FAIL hc_down_lean T=%d launches=%d/%d expected=%d/%d\n", n_tok, g_down_lean_hits, g_down_adj_hits, int(lean), int(adjacent));
        ok = false;
    }
    if (g_down_q8_hits != want_down || g_up_pre_loq8_hits != want_down || g_post_nof32_hits != want_nf32 || g_up_pre_inorm_hits != want_nf32 ||
            g_nof32_alias_hits != want_alias) {
        fprintf(stderr, "FAIL hc_down_q8(nlo=%lld,hc=%lld,T=%d,nf32=%d,out=%d,mg=%d,alias=%d): down=%d loq8=%d nf32=%d inorm=%d alias_hits=%d (want %d,%d,%d,%d,%d)\n",
                (long long) n_lo, (long long) hc, n_tok, int(with_post_nof32), int(sc_is_output), int(mark_gate), alias,
                g_down_q8_hits, g_up_pre_loq8_hits, g_post_nof32_hits, g_up_pre_inorm_hits, g_nof32_alias_hits,
                want_down, want_down, want_nf32, want_nf32, want_alias);
        ok = false;
    }
    if (ok) {
        printf("PASS hc_down_q8(nlo=%lld,hc=%lld,T=%d,nf32=%d,out=%d,mg=%d,alias=%d) bit-exact (down=%d loq8=%d nf32=%d inorm=%d alias_hits=%d)\n",
               (long long) n_lo, (long long) hc, n_tok, int(with_post_nof32), int(sc_is_output), int(mark_gate), alias,
               g_down_q8_hits, g_up_pre_loq8_hits, g_post_nof32_hits, g_up_pre_inorm_hits, g_nof32_alias_hits);
    }
    return ok;
}

// qwen4.ple_tail: out = hidden + (gated + conv_out) -> grouped RMS_NORM -> MUL(w_norm) -> hc_*_down_inject product (pfq8), with the hc_up_pre
// hand-off (nof32) when chain is set; fused vs stock, bit for bit
// self_add: out = tail + tail, which qwen4.ple_tail must decline
static bool test_ple_tail(ggml_backend_t rocm, ggml_backend_t cpu, int n_tok, bool chain, bool self_add = false) {
    const int64_t n_embd = 2048;
    const int64_t hc     = 4;
    const int64_t n_lo   = 256;
    const int64_t hc_dim = hc * n_embd;

    std::vector<float> h_h(hc_dim * n_tok), h_g(hc_dim * n_tok), h_c(hc_dim * n_tok), h_wn(hc_dim);
    std::vector<float> h_wdi_f(hc_dim * (n_lo + hc)), h_wup_f(n_lo * hc_dim);
    fill_rand(h_h,     801 + n_tok, 0.5f);
    fill_rand(h_g,     802 + n_tok, 0.3f);
    fill_rand(h_c,     803 + n_tok, 0.3f);
    fill_rand(h_wn,    804 + n_tok, 0.3f);
    fill_rand(h_wdi_f, 805 + n_tok, 0.2f);
    fill_rand(h_wup_f, 806 + n_tok, 0.2f);

    std::vector<uint8_t> h_wdi_q8(ggml_row_size(GGML_TYPE_Q8_0, hc_dim) * (n_lo + hc));
    std::vector<uint8_t> h_wup_q8(ggml_row_size(GGML_TYPE_Q8_0, n_lo) * hc_dim);
    ggml_quantize_chunk(GGML_TYPE_Q8_0, h_wdi_f.data(), h_wdi_q8.data(), 0, n_lo + hc, hc_dim, nullptr);
    ggml_quantize_chunk(GGML_TYPE_Q8_0, h_wup_f.data(), h_wup_q8.data(), 0, hc_dim, n_lo, nullptr);

    ggml_context * wctx = ggml_init({ 16 * ggml_tensor_overhead(), nullptr, true });
    ggml_tensor * twn  = ggml_new_tensor_2d(wctx, GGML_TYPE_F32,  n_embd, hc);
    ggml_tensor * twdi = ggml_new_tensor_2d(wctx, GGML_TYPE_Q8_0, hc_dim, n_lo + hc);
    ggml_set_name(twdi, "blk.1.hc_attn_down_inject.weight");
    ggml_tensor * twup = ggml_new_tensor_2d(wctx, GGML_TYPE_Q8_0, n_lo, hc_dim);
    ggml_set_name(twup, "blk.1.hc_attn_up.weight");
    ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors(wctx, rocm);
    ggml_backend_buffer_set_usage(wbuf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    ggml_backend_tensor_set(twn,  h_wn.data(),     0, ggml_nbytes(twn));
    ggml_backend_tensor_set(twdi, h_wdi_q8.data(), 0, ggml_nbytes(twdi));
    ggml_backend_tensor_set(twup, h_wup_q8.data(), 0, ggml_nbytes(twup));

    auto run_one = [&](bool mark, std::vector<float> & y_out, std::vector<float> & y_ldi, std::vector<float> & y_mix) {
        ggml_context * ictx = ggml_init({ 16 * ggml_tensor_overhead(), nullptr, true });
        ggml_tensor * th = ggml_new_tensor_3d(ictx, GGML_TYPE_F32, n_embd, hc, n_tok);
        ggml_tensor * tg = ggml_new_tensor_3d(ictx, GGML_TYPE_F32, n_embd, hc, n_tok);
        ggml_tensor * tc = ggml_new_tensor_3d(ictx, GGML_TYPE_F32, n_embd, hc, n_tok);
        ggml_backend_buffer_t ibuf = ggml_backend_alloc_ctx_tensors(ictx, rocm);
        ggml_backend_tensor_set(th, h_h.data(), 0, ggml_nbytes(th));
        ggml_backend_tensor_set(tg, h_g.data(), 0, ggml_nbytes(tg));
        ggml_backend_tensor_set(tc, h_c.data(), 0, ggml_nbytes(tc));

        ggml_context * gctx = ggml_init({ 16 * 1024 * 1024, nullptr, true });
        ggml_cgraph * gf = ggml_new_graph(gctx);
        ggml_tensor * tail = ggml_add(gctx, tg, tc);
        if (mark) {
            ggml_q35moe_fuse_mark_entry(tail, GGML_KPERF_QWEN4_PLE_TAIL);
        }
        ggml_tensor * out = ggml_add(gctx, self_add ? tail : th, tail);
        ggml_set_output(out); // the residual stream stays live (the next hc_post reads it)
        ggml_tensor * xn  = ggml_mul(gctx, ggml_rms_norm(gctx, out, 1e-6f), twn);
        ggml_tensor * xnf = ggml_reshape_2d(gctx, xn, hc_dim, n_tok);
        ggml_tensor * ldi = ggml_scale(gctx, ggml_mul_mat(gctx, twdi, xnf), 1.0f / (float) hc);
        ggml_tensor * mix = nullptr;
        if (chain) {
            ggml_tensor * lo   = ggml_silu(gctx, ggml_view_2d(gctx, ldi, n_lo, n_tok, ldi->nb[1], 0));
            ggml_tensor * gate = ggml_mul_mat(gctx, twup, lo);
            if (mark) {
                ggml_q35moe_fuse_mark_entry(gate, GGML_KPERF_QWEN4_HC_UP_PRE);
            }
            mix = ggml_dsv4_hc_pre_gated(gctx,
                    ggml_reshape_3d(gctx, xnf,  n_embd, hc, n_tok),
                    ggml_reshape_3d(gctx, gate, n_embd, hc, n_tok), 1.0f / (float) hc);
        }
        ggml_build_forward_expand(gf, out);
        ggml_build_forward_expand(gf, ldi);
        if (mix) {
            ggml_build_forward_expand(gf, mix);
        }

        ggml_backend_t backends[2] = { rocm, cpu };
        ggml_backend_sched_t sched = ggml_backend_sched_new(backends, nullptr, 2, 256, false, true);
        ggml_backend_sched_alloc_graph(sched, gf);
        ggml_backend_sched_graph_compute(sched, gf);

        y_out.resize(ggml_nelements(out));
        y_ldi.resize(ggml_nelements(ldi));
        ggml_backend_tensor_get(out, y_out.data(), 0, ggml_nbytes(out));
        ggml_backend_tensor_get(ldi, y_ldi.data(), 0, ggml_nbytes(ldi));
        if (mix) {
            y_mix.resize(ggml_nelements(mix));
            ggml_backend_tensor_get(mix, y_mix.data(), 0, ggml_nbytes(mix));
        }

        ggml_backend_sched_free(sched);
        ggml_free(gctx);
        ggml_backend_buffer_free(ibuf);
        ggml_free(ictx);
    };

    std::vector<float> ro, rl, rm, fo, fl, fm;
    run_one(false, ro, rl, rm);
    const int hits_before = g_ple_tail_hits, nof32_before = g_ple_tail_nof32_hits;
    run_one(true, fo, fl, fm);

    ggml_backend_buffer_free(wbuf);
    ggml_free(wctx);

    char tag[96];
    bool ok = true;
    snprintf(tag, sizeof(tag), "ple_tail(T=%d,chain=%d,self=%d).out", n_tok, (int) chain, (int) self_add);
    ok &= bit_exact(tag, fo, ro);
    snprintf(tag, sizeof(tag), "ple_tail(T=%d,chain=%d,self=%d).down", n_tok, (int) chain, (int) self_add);
    ok &= bit_exact(tag, fl, rl);
    if (chain) {
        snprintf(tag, sizeof(tag), "ple_tail(T=%d,chain=1).mixed", n_tok);
        ok &= bit_exact(tag, fm, rm);
    }
    const bool on = ggml_kperf_on(GGML_KPERF_QWEN4_PLE_TAIL) && !self_add;
    const int hits = g_ple_tail_hits - hits_before, nof32 = g_ple_tail_nof32_hits - nof32_before;
    const bool want_nof32 = on && chain && ggml_kperf_on(GGML_KPERF_QWEN4_HC_POST_NOF32);
    if (hits != (on ? 1 : 0) || (nof32 > 0) != want_nof32) {
        fprintf(stderr, "FAIL ple_tail(T=%d,chain=%d,self=%d): hits=%d nof32=%d (want %d)\n", n_tok, (int) chain, (int) self_add, hits, nof32, on ? 1 : 0);
        ok = false;
    }
    if (ok) {
        printf("PASS ple_tail(T=%d, chain=%d, self=%d) bit-exact (hits=%d nof32=%d)\n", n_tok, (int) chain, (int) self_add, hits, nof32);
    }
    return ok;
}

// qwen4.ple_query: sigmoid -> scale -> hc_post -> RESHAPE -> RMS_NORM -> MUL(w_q) -> MUL(key, query) -> SUM_ROWS; fused vs stock, bit for bit
// alias: the row sums in the memory of x (gallocr may place them there: the hc_post is the last reader of x)
// self_key: s = sum_rows(query * query), which qwen4.ple_query must decline (the self-input case of qwen4.ple_tail)
static bool test_ple_query(ggml_backend_t rocm, ggml_backend_t cpu, int n_tok, bool alias = false, bool self_key = false) {
    const int64_t n_embd = 2048;
    const int64_t hc     = 4;
    const int64_t hc_dim = hc * n_embd;

    std::vector<float> h_x(n_embd * n_tok), h_res(hc_dim * n_tok), h_inj(260 * n_tok), h_k(hc_dim * n_tok), h_wq(hc_dim);
    fill_rand(h_x,   901 + n_tok, 0.5f);
    fill_rand(h_res, 902 + n_tok, 0.5f);
    fill_rand(h_inj, 903 + n_tok, 0.8f);
    fill_rand(h_k,   904 + n_tok, 1.0f);
    fill_rand(h_wq,  905 + n_tok, 1.0f);

    ggml_context * wctx = ggml_init({ 4 * ggml_tensor_overhead(), nullptr, true });
    ggml_tensor * twq = ggml_new_tensor_2d(wctx, GGML_TYPE_F32, n_embd, hc);
    ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors(wctx, rocm);
    ggml_backend_buffer_set_usage(wbuf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    ggml_backend_tensor_set(twq, h_wq.data(), 0, ggml_nbytes(twq));

    auto run_one = [&](bool mark, std::vector<float> & y_post, std::vector<float> & y_s) {
        ggml_context * ictx = ggml_init({ 16 * ggml_tensor_overhead(), nullptr, true });
        ggml_tensor * tx   = ggml_new_tensor_2d(ictx, GGML_TYPE_F32, n_embd, n_tok);
        ggml_tensor * tres = ggml_new_tensor_3d(ictx, GGML_TYPE_F32, n_embd, hc, n_tok);
        ggml_tensor * tli  = ggml_new_tensor_2d(ictx, GGML_TYPE_F32, 260, n_tok);
        ggml_tensor * tk   = ggml_new_tensor_3d(ictx, GGML_TYPE_F32, n_embd, hc, n_tok);
        ggml_backend_buffer_t ibuf = ggml_backend_alloc_ctx_tensors(ictx, rocm);
        ggml_backend_tensor_set(tx,   h_x.data(),   0, ggml_nbytes(tx));
        ggml_backend_tensor_set(tres, h_res.data(), 0, ggml_nbytes(tres));
        ggml_backend_tensor_set(tli,  h_inj.data(), 0, ggml_nbytes(tli));
        ggml_backend_tensor_set(tk,   h_k.data(),   0, ggml_nbytes(tk));

        ggml_context * gctx = ggml_init({ 16 * 1024 * 1024, nullptr, true });
        ggml_cgraph * gf = ggml_new_graph(gctx);
        ggml_tensor * inj  = ggml_view_2d(gctx, tli, hc, n_tok, tli->nb[1], 256 * sizeof(float));
        ggml_tensor * sig  = ggml_sigmoid(gctx, inj);
        if (mark) {
            ggml_q35moe_fuse_mark_entry(sig, GGML_KPERF_QWEN4_HC_FUSE);
        }
        ggml_tensor * sc   = ggml_scale(gctx, sig, 2.0f);
        ggml_tensor * post = ggml_dsv4_hc_post(gctx, tx, tres, sc, nullptr);
        ggml_set_output(post);
        ggml_tensor * qry  = ggml_mul(gctx, ggml_rms_norm(gctx, ggml_reshape_3d(gctx, post, n_embd, hc, n_tok), 1e-6f), twq);
        ggml_tensor * s    = ggml_sum_rows(gctx, ggml_mul(gctx, self_key ? qry : tk, qry));
        ggml_set_output(s);
        ggml_build_forward_expand(gf, s);
        ggml_build_forward_expand(gf, post);
        if (alias) {
            ggml_backend_tensor_alloc(ibuf, s, (char *) tx->data + GGML_PAD(ggml_nbytes(tx) / 2, 256));
        }

        ggml_backend_t backends[2] = { rocm, cpu };
        ggml_backend_sched_t sched = ggml_backend_sched_new(backends, nullptr, 2, 256, false, true);
        ggml_backend_sched_alloc_graph(sched, gf);
        ggml_backend_sched_graph_compute(sched, gf);

        y_post.resize(ggml_nelements(post));
        y_s.resize(ggml_nelements(s));
        ggml_backend_tensor_get(post, y_post.data(), 0, ggml_nbytes(post));
        ggml_backend_tensor_get(s,    y_s.data(),    0, ggml_nbytes(s));

        ggml_backend_sched_free(sched);
        ggml_free(gctx);
        ggml_backend_buffer_free(ibuf);
        ggml_free(ictx);
    };

    std::vector<float> rp, rs, fp, fs;
    run_one(false, rp, rs);
    const int hits_before = g_ple_query_hits, tmp_before = g_ple_query_tmp_hits;
    run_one(true, fp, fs);

    ggml_backend_buffer_free(wbuf);
    ggml_free(wctx);

    char tag[96];
    bool ok = true;
    snprintf(tag, sizeof(tag), "ple_query(T=%d, alias=%d, self=%d).post", n_tok, (int) alias, (int) self_key);
    ok &= bit_exact(tag, fp, rp);
    snprintf(tag, sizeof(tag), "ple_query(T=%d, alias=%d, self=%d).s", n_tok, (int) alias, (int) self_key);
    ok &= bit_exact(tag, fs, rs);
    const bool on = ggml_kperf_on(GGML_KPERF_QWEN4_PLE_QUERY) && !self_key;
    const int hits = g_ple_query_hits - hits_before, tmp = g_ple_query_tmp_hits - tmp_before;
    if (hits != (on ? 1 : 0) || tmp != (on && alias ? 1 : 0)) {
        fprintf(stderr, "FAIL ple_query(T=%d, alias=%d, self=%d): hits=%d tmp=%d (want %d)\n", n_tok, (int) alias, (int) self_key, hits, tmp, on ? 1 : 0);
        ok = false;
    }
    if (ok) {
        printf("PASS ple_query(T=%d, alias=%d, self=%d) bit-exact (hits=%d tmp=%d)\n", n_tok, (int) alias, (int) self_key, hits, tmp);
    }
    return ok;
}

// The stock SUM_ROWS rule (sumrows.cu) takes 512 threads while nrows / nsm < 2, else 32 or 128 by the row length: the switch is at
// 2 * nsm rows, a property of the device. test_sum_rows_stock sets it: the first row count without the mark that takes 128 threads
// at 2048 columns, 0 if none up to its limit, -1 if not measured.
static int g_stock_switch = -1;

// 1 if the stock SUM_ROWS of nrows rows takes 512 threads on this device, 0 if not, -1 if not measured
static int stock_takes_512(int nrows) {
    if (g_stock_switch < 0) {
        return -1;
    }
    return g_stock_switch == 0 || nrows < g_stock_switch ? 1 : 0;
}

// the number of the first n values of a and b with other bits (signed zero included)
static int count_bit_diffs(const std::vector<float> & a, const std::vector<float> & b, size_t n) {
    GGML_ASSERT(a.size() >= n && b.size() >= n);
    int diffs = 0;
    for (size_t i = 0; i < n; ++i) {
        diffs += memcmp(&a[i], &b[i], sizeof(float)) != 0;
    }
    return diffs;
}

// The PLE query chain of test_ple_query with the SUM_ROWS marked as qwen4exp marks it (ggml_q35moe_mark_fixed_order), at many token
// counts. The inputs of a token depend on its index only, so each token must get the same bits at every count: through the stock
// chain below 64 tokens and through qwen4.ple_query from 64 tokens. Control: without the mark the stock SUM_ROWS of 1 or 2 tokens
// (4 or 8 rows) takes 512 threads where the device has more than 2 or 4 SMs (g_stock_switch), another order, and the case must see
// that; where the stock rule takes 128 threads there, the sums must be the marked ones.
static bool test_ple_query_rows(ggml_backend_t rocm, ggml_backend_t cpu) {
    const int64_t n_embd = 2048;
    const int64_t hc     = 4;
    const int64_t hc_dim = hc * n_embd;
    const int     t_ref  = 1024;
    const int     t_pf   = 64; // q35moe_pfq8_min_tokens: qwen4.ple_query takes the chain from here

    std::vector<float> h_x(n_embd * t_ref), h_res(hc_dim * t_ref), h_inj(260 * t_ref), h_k(hc_dim * t_ref), h_wq(hc_dim);
    fill_rand(h_x,   911, 0.5f);
    fill_rand(h_res, 912, 0.5f);
    fill_rand(h_inj, 913, 0.8f);
    fill_rand(h_k,   914, 1.0f);
    fill_rand(h_wq,  915, 1.0f);

    ggml_context * wctx = ggml_init({ 4 * ggml_tensor_overhead(), nullptr, true });
    ggml_tensor * twq = ggml_new_tensor_2d(wctx, GGML_TYPE_F32, n_embd, hc);
    ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors(wctx, rocm);
    ggml_backend_buffer_set_usage(wbuf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    ggml_backend_tensor_set(twq, h_wq.data(), 0, ggml_nbytes(twq));

    // the first n_tok tokens of the inputs; returns the launches of qwen4.ple_query, -1 if the SUM_ROWS did not run on the device
    auto run_one = [&](int n_tok, bool mark_order, std::vector<float> & y_post, std::vector<float> & y_s) {
        ggml_context * ictx = ggml_init({ 16 * ggml_tensor_overhead(), nullptr, true });
        ggml_tensor * tx   = ggml_new_tensor_2d(ictx, GGML_TYPE_F32, n_embd, n_tok);
        ggml_tensor * tres = ggml_new_tensor_3d(ictx, GGML_TYPE_F32, n_embd, hc, n_tok);
        ggml_tensor * tli  = ggml_new_tensor_2d(ictx, GGML_TYPE_F32, 260, n_tok);
        ggml_tensor * tk   = ggml_new_tensor_3d(ictx, GGML_TYPE_F32, n_embd, hc, n_tok);
        ggml_backend_buffer_t ibuf = ggml_backend_alloc_ctx_tensors(ictx, rocm);
        ggml_backend_tensor_set(tx,   h_x.data(),   0, ggml_nbytes(tx));
        ggml_backend_tensor_set(tres, h_res.data(), 0, ggml_nbytes(tres));
        ggml_backend_tensor_set(tli,  h_inj.data(), 0, ggml_nbytes(tli));
        ggml_backend_tensor_set(tk,   h_k.data(),   0, ggml_nbytes(tk));

        ggml_context * gctx = ggml_init({ 16 * 1024 * 1024, nullptr, true });
        ggml_cgraph * gf = ggml_new_graph(gctx);
        ggml_tensor * inj  = ggml_view_2d(gctx, tli, hc, n_tok, tli->nb[1], 256 * sizeof(float));
        ggml_tensor * sig  = ggml_sigmoid(gctx, inj);
        ggml_q35moe_fuse_mark_entry(sig, GGML_KPERF_QWEN4_HC_FUSE);
        ggml_tensor * sc   = ggml_scale(gctx, sig, 2.0f);
        ggml_tensor * post = ggml_dsv4_hc_post(gctx, tx, tres, sc, nullptr);
        ggml_set_output(post);
        ggml_tensor * qry  = ggml_mul(gctx, ggml_rms_norm(gctx, ggml_reshape_3d(gctx, post, n_embd, hc, n_tok), 1e-6f), twq);
        ggml_tensor * s    = ggml_sum_rows(gctx, ggml_mul(gctx, tk, qry));
        if (mark_order) {
            ggml_q35moe_mark_fixed_order(s);
        }
        ggml_set_output(s);
        ggml_build_forward_expand(gf, s);
        ggml_build_forward_expand(gf, post);

        ggml_backend_t backends[2] = { rocm, cpu };
        ggml_backend_sched_t sched = ggml_backend_sched_new(backends, nullptr, 2, 256, false, true);
        y_post.assign(ggml_nelements(post), NAN);
        y_s.assign(ggml_nelements(s), NAN);
        int ret = -2;
        if (ggml_backend_sched_alloc_graph(sched, gf)) {
            const bool on_dev = ggml_backend_sched_get_tensor_backend(sched, s) == rocm;
            const int hits0 = g_ple_query_hits;
            if (ggml_backend_sched_graph_compute(sched, gf) == GGML_STATUS_SUCCESS) {
                ggml_backend_tensor_get(post, y_post.data(), 0, ggml_nbytes(post));
                ggml_backend_tensor_get(s,    y_s.data(),    0, ggml_nbytes(s));
                ret = on_dev ? g_ple_query_hits - hits0 : -1;
            }
        }
        if (ret == -2) {
            printf("FAIL ple_query_rows(T=%d): the graph was not allocated or not computed\n", n_tok);
        }

        ggml_backend_sched_free(sched);
        ggml_free(gctx);
        ggml_backend_buffer_free(ibuf);
        ggml_free(ictx);
        return ret;
    };

    const int want_ref = ggml_kperf_on(GGML_KPERF_QWEN4_PLE_QUERY) ? 1 : 0;
    std::vector<float> ref_post, ref_s;
    const int ref_hits = run_one(t_ref, true, ref_post, ref_s);
    bool ok = ref_hits == want_ref;
    printf("%s ple_query_rows(T=%d): reference, qwen4.ple_query launches %d (want %d)\n", ref_hits == want_ref ? "PASS" : "FAIL", t_ref, ref_hits, want_ref);

    for (int t : { 1, 2, 3, 4, 5, 8, 9, 11, 12, 13, 16, 31, 63, 64, 65, 128, 512 }) {
        std::vector<float> post, s;
        const int hits   = run_one(t, true, post, s);
        const int want   = t >= t_pf ? want_ref : 0;
        const int d_s    = count_bit_diffs(s, ref_s, hc * t);
        const int d_post = count_bit_diffs(post, ref_post, hc_dim * t);
        const bool t_ok  = d_s == 0 && d_post == 0 && hits == want;
        printf("%s ple_query_rows(T=%d): s %d of %lld values with other bits than at T=%d, post %d, qwen4.ple_query launches %d (want %d)\n",
               t_ok ? "PASS" : "FAIL", t, d_s, (long long) (hc * t), t_ref, d_post, hits, want);
        ok &= t_ok;
    }

    for (int t : { 1, 2 }) {
        std::vector<float> post, s;
        const bool ctl_dev = run_one(t, false, post, s) == 0;
        const int  d_ctl   = count_bit_diffs(s, ref_s, hc * t);
        const int  s512    = stock_takes_512((int) (hc * t));
        const bool ctl_ok  = ctl_dev && s512 >= 0 && (s512 == 1 ? d_ctl > 0 : d_ctl == 0);
        printf("%s ple_query_rows control(T=%d): without the mark %d of %lld values with other bits (want %s: the stock SUM_ROWS of %lld rows takes %s threads here), on the device %d\n",
               ctl_ok ? "PASS" : "FAIL", t, d_ctl, (long long) (hc * t), s512 == 1 ? "> 0" : "0", (long long) (hc * t),
               s512 < 0 ? "an unmeasured number of" : s512 == 1 ? "512" : "128", (int) ctl_dev);
        ok &= ctl_ok;
    }

    ggml_backend_buffer_free(wbuf);
    ggml_free(wctx);
    return ok;
}

// The order of reduce_row_f32 (reduce_rows.cuh) with `block` threads and waves of 32, on the host: 8 partial sums per thread over
// the columns col + k * block, added in turn, then an xor butterfly in each wave and, above 32 threads, one over the wave sums (0 for
// the missing ones). An oracle of the order that does not run the kernel.
static float sum_row_order(const float * x, int ncols, int block) {
    std::vector<float> v(block);
    for (int t = 0; t < block; ++t) {
        float part[8] = { 0.0f };
        for (int i = t; i < ncols;) {
            float tmp[8];
            for (int j = 0; j < 8; ++j) {
                tmp[j] = i < ncols ? x[i] : 0.0f;
                i += block;
            }
            for (int j = 0; j < 8; ++j) {
                part[j] += tmp[j];
            }
        }
        float sum = 0.0f;
        for (int j = 0; j < 8; ++j) {
            sum += part[j];
        }
        v[t] = sum;
    }
    auto wave = [](float * a) {
        for (int off = 16; off > 0; off >>= 1) {
            float b[32];
            for (int l = 0; l < 32; ++l) {
                b[l] = a[l] + a[l ^ off];
            }
            std::copy(b, b + 32, a);
        }
    };
    for (int w = 0; w < block / 32; ++w) {
        wave(v.data() + 32 * w);
    }
    if (block <= 32) {
        return v[0];
    }
    float u[32] = { 0.0f };
    for (int w = 0; w < block / 32; ++w) {
        u[w] = v[32 * w];
    }
    wave(u);
    return u[0];
}

// The block of the stock SUM_ROWS at each row count, measured: every row has 2048 columns with x[0] = 2^25, x[128] = 1,
// x[512] = -2^25 and 0 elsewhere, whose sum is 0 in the order of 128 threads (2^25 + 1 rounds to 2^25) and 1 in the order of 512
// threads (the host oracle checks both). One row takes 512 threads without the mark on every device (1 / nsm < 2) and 128 with it.
// Without the mark the rows of 1 .. n_max counts must give 1 up to a switch and 0 from it; the switch (2 * nsm) is g_stock_switch.
static bool test_sum_rows_stock(ggml_backend_t rocm, ggml_backend_t cpu) {
    const int64_t ncols = 2048;
    const int     n_max = 64;
    std::vector<float> x(ncols * n_max, 0.0f);
    for (int r = 0; r < n_max; ++r) {
        x[r * ncols + 0]   = 33554432.0f;
        x[r * ncols + 128] = 1.0f;
        x[r * ncols + 512] = -33554432.0f;
    }
    const float w128 = sum_row_order(x.data(), (int) ncols, 128);
    const float w512 = sum_row_order(x.data(), (int) ncols, 512);
    if (w128 != 0.0f || w512 != 1.0f) {
        printf("FAIL sum_rows_stock: the host oracle gives %g with 128 and %g with 512 threads (want 0 and 1)\n", w128, w512);
        return false;
    }

    // the sums of the first nrows rows; false if the SUM_ROWS did not run on the device or the graph failed
    auto run_one = [&](int nrows, bool mark_order, std::vector<float> & y) {
        ggml_context * ictx = ggml_init({ 2 * ggml_tensor_overhead(), nullptr, true });
        ggml_tensor * tx = ggml_new_tensor_2d(ictx, GGML_TYPE_F32, ncols, nrows);
        ggml_backend_buffer_t ibuf = ggml_backend_alloc_ctx_tensors(ictx, rocm);
        if (!ibuf) {
            printf("sum_rows_stock: no device buffer for the input of %d rows\n", nrows);
            ggml_free(ictx);
            y.assign(nrows, NAN);
            return false;
        }
        ggml_backend_tensor_set(tx, x.data(), 0, ggml_nbytes(tx));

        ggml_context * gctx = ggml_init({ 1024 * 1024, nullptr, true });
        ggml_cgraph * gf = ggml_new_graph(gctx);
        ggml_tensor * s = ggml_sum_rows(gctx, tx);
        if (mark_order) {
            ggml_q35moe_mark_fixed_order(s);
        }
        ggml_set_output(s);
        ggml_build_forward_expand(gf, s);

        ggml_backend_t backends[2] = { rocm, cpu };
        ggml_backend_sched_t sched = ggml_backend_sched_new(backends, nullptr, 2, 256, false, true);
        y.assign(nrows, NAN);
        bool ok = ggml_backend_sched_alloc_graph(sched, gf);
        ok = ok && ggml_backend_sched_get_tensor_backend(sched, s) == rocm;
        ok = ok && ggml_backend_sched_graph_compute(sched, gf) == GGML_STATUS_SUCCESS;
        if (ok) {
            ggml_backend_tensor_get(s, y.data(), 0, ggml_nbytes(s));
        }

        ggml_backend_sched_free(sched);
        ggml_free(gctx);
        ggml_backend_buffer_free(ibuf);
        ggml_free(ictx);
        return ok;
    };
    // 1 if every row is 1, 0 if every row is +0, -1 otherwise
    auto kind = [](const std::vector<float> & y) {
        const bool all1 = std::all_of(y.begin(), y.end(), [](float v) { return v == 1.0f; });
        const bool all0 = std::all_of(y.begin(), y.end(), [](float v) { return v == 0.0f && !std::signbit(v); });
        return all1 ? 1 : all0 ? 0 : -1;
    };

    std::vector<float> y_mark, y_stock;
    const bool dev_mark  = run_one(1, true, y_mark);
    const bool dev_stock = run_one(1, false, y_stock);
    const bool ok1 = dev_mark && dev_stock && kind(y_mark) == 0 && kind(y_stock) == 1;
    printf("%s sum_rows_stock: 1 row of 2048 columns: with the mark %g (want 0, 128 threads), without %g (want 1, 512 threads), on the device %d %d\n",
           ok1 ? "PASS" : "FAIL", y_mark[0], y_stock[0], (int) dev_mark, (int) dev_stock);

    int  n_switch = 0;
    bool scan_ok  = true;
    for (int n = 1; n <= n_max && scan_ok; ++n) {
        std::vector<float> y;
        const int k = run_one(n, false, y) ? kind(y) : -1;
        if (k < 0 || (n_switch > 0 && k == 1)) {
            printf("FAIL sum_rows_stock: without the mark %d rows give %s\n", n, k < 0 ? "neither all 1 nor all +0 (or no device run)" : "1 after the switch");
            scan_ok = false;
        } else if (k == 0 && n_switch == 0) {
            n_switch = n;
        }
    }
    scan_ok = scan_ok && n_switch != 1 && n_switch % 2 == 0;
    printf("%s sum_rows_stock: without the mark 512 threads up to %d rows, 128 from %d rows (want an even switch above 1: 2 * nsm, nsm %d; 0 = none up to %d rows)\n",
           scan_ok ? "PASS" : "FAIL", n_switch > 0 ? n_switch - 1 : n_max, n_switch, n_switch / 2, n_max);
    g_stock_switch = scan_ok && ok1 ? n_switch : -1;
    return ok1 && scan_ok;
}

// The second add cancels the large first term. A pairwise sum gives different bits.
static bool test_kpool_mean4(ggml_backend_t rocm, int pools, bool wrong_member, bool observe) {
    ggml_context * ctx = ggml_init({ 1024 * 1024, nullptr, true });
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_tensor * in = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 128, 4 * pools);
    ggml_tensor * rows = ggml_reshape_3d(ctx, in, 128, 4, pools);
    ggml_tensor * sum = nullptr;
    ggml_tensor * partial = nullptr;
    for (int i = 0; i < 4; ++i) {
        const int m = wrong_member && i == 2 ? 3 : i;
        auto * slice = ggml_view_2d(ctx, rows, 128, pools, rows->nb[2], m * rows->nb[1]);
        sum = i ? ggml_add(ctx, sum, slice) : ggml_cont(ctx, slice);
        if (i == 0) {
            ggml_q35moe_fuse_mark_entry(sum, GGML_KPERF_QWEN4_KPOOL_MEAN4);
        } else if (i == 1 && observe) {
            partial = sum;
            ggml_set_output(partial);
        }
    }
    auto * out = ggml_scale(ctx, sum, 0.25f);
    ggml_build_forward_expand(gf, out);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, rocm);
    GGML_ASSERT(buf);
    std::vector<float> x(ggml_nelements(in)), ref(ggml_nelements(out)), got(ref.size());
    fill_rand(x, 782, 0.5f);
    x[0] = 0x1p26f; x[128] = 1.0f; x[256] = -0x1p26f; x[384] = 1.0f;
    for (int j = 0; j < pools * 128; ++j) {
        const float * p = x.data() + j / 128 * 512 + j % 128;
        ref[j] = ((p[0] + p[128]) + p[wrong_member ? 384 : 256] + p[384]) * 0.25f;
    }
    ggml_backend_tensor_set(in, x.data(), 0, ggml_nbytes(in));
    g_kpool_mean_hits = 0;
    GGML_ASSERT(ggml_backend_graph_compute(rocm, gf) == GGML_STATUS_SUCCESS);
    ggml_backend_tensor_get(out, got.data(), 0, ggml_nbytes(out));
    const bool hit = ggml_kperf_on(GGML_KPERF_QWEN4_KPOOL_MEAN4) && pools <= 2 && !wrong_member && !observe;
    bool ok = bit_exact("kpool_mean4", got, ref) && g_kpool_mean_hits == int(hit);
    if (partial) {
        ggml_backend_tensor_get(partial, got.data(), 0, ggml_nbytes(partial));
        for (int j = 0; j < pools * 128; ++j) {
            const float * p = x.data() + j / 128 * 512 + j % 128;
            ref[j] = p[0] + p[128];
        }
        ok &= bit_exact("kpool_partial", got, ref);
    }
    printf("%s kpool_mean4 pools=%d wrong=%d observe=%d hits=%d\n", ok ? "PASS" : "FAIL", pools,
            int(wrong_member), int(observe), g_kpool_mean_hits);
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return ok;
}

// SUM_ROWS with ggml_q35moe_mark_fixed_order: each row gets the same bits at every row count, the bits of the host order oracle with
// 32 threads below 1024 columns and 128 from 1024; also from rows with padding (the strided kernel), which must give the bits of the
// same rows packed. Control for 512 or more columns: without the mark 8 rows take 512 threads where the device has more than 4 SMs
// (g_stock_switch), the order of the oracle with 512 threads, and differ from the marked sums; else they take the block of the mark
// and give the oracle with it.
static bool test_sum_rows_order(ggml_backend_t rocm, ggml_backend_t cpu, int64_t ncols, bool strided) {
    const int64_t row   = ncols + (strided ? 64 : 0);
    const int     r_ref = 64;
    const int     block = ncols < 1024 ? 32 : 128;

    std::vector<float> h(row * r_ref);
    fill_rand(h, 931 + (uint32_t) ncols, 1.0f);
    // the logical rows, packed
    std::vector<float> hp(ncols * r_ref);
    for (int r = 0; r < r_ref; ++r) {
        std::copy(h.begin() + r * row, h.begin() + r * row + ncols, hp.begin() + r * ncols);
    }

    // the sums of the first nrows rows; returns false if the SUM_ROWS did not run on the device or the graph failed
    auto run_one = [&](int nrows, bool mark_order, bool padded, std::vector<float> & y) {
        const int64_t rlen = padded ? row : ncols;
        ggml_context * ictx = ggml_init({ 2 * ggml_tensor_overhead(), nullptr, true });
        ggml_tensor * tx = ggml_new_tensor_2d(ictx, GGML_TYPE_F32, rlen, nrows);
        ggml_backend_buffer_t ibuf = ggml_backend_alloc_ctx_tensors(ictx, rocm);
        if (!ibuf) {
            printf("sum_rows_order: no device buffer for the input of %d rows\n", nrows);
            ggml_free(ictx);
            y.assign(nrows, NAN);
            return false;
        }
        ggml_backend_tensor_set(tx, padded ? h.data() : hp.data(), 0, ggml_nbytes(tx));

        ggml_context * gctx = ggml_init({ 1024 * 1024, nullptr, true });
        ggml_cgraph * gf = ggml_new_graph(gctx);
        ggml_tensor * src = padded && row != ncols ? ggml_view_2d(gctx, tx, ncols, nrows, tx->nb[1], 0) : tx;
        ggml_tensor * s = ggml_sum_rows(gctx, src);
        if (mark_order) {
            ggml_q35moe_mark_fixed_order(s);
        }
        ggml_set_output(s);
        ggml_build_forward_expand(gf, s);

        ggml_backend_t backends[2] = { rocm, cpu };
        ggml_backend_sched_t sched = ggml_backend_sched_new(backends, nullptr, 2, 256, false, true);
        y.assign(nrows, NAN);
        bool ok = ggml_backend_sched_alloc_graph(sched, gf);
        // one row is contiguous also with padding
        ok = ok && ggml_backend_sched_get_tensor_backend(sched, s) == rocm && ggml_is_contiguous(src) == (row == ncols || !padded || nrows == 1);
        ok = ok && ggml_backend_sched_graph_compute(sched, gf) == GGML_STATUS_SUCCESS;
        if (ok) {
            ggml_backend_tensor_get(s, y.data(), 0, ggml_nbytes(s));
        }

        ggml_backend_sched_free(sched);
        ggml_free(gctx);
        ggml_backend_buffer_free(ibuf);
        ggml_free(ictx);
        return ok;
    };

    // the oracle sums of the logical rows with n threads
    auto oracle = [&](int n_thr) {
        std::vector<float> y(r_ref);
        for (int r = 0; r < r_ref; ++r) {
            y[r] = sum_row_order(hp.data() + r * ncols, (int) ncols, n_thr);
        }
        return y;
    };
    const std::vector<float> want = oracle(block);

    std::vector<float> ref;
    const bool ref_dev = run_one(r_ref, true, strided, ref);
    const int  d_ref   = count_bit_diffs(ref, want, r_ref);
    bool ok = ref_dev && d_ref == 0;
    printf("%s sum_rows_order(ncols=%lld, strided=%d): %d rows, %d of %d sums with other bits than the oracle with %d threads, on the device %d\n",
           ok ? "PASS" : "FAIL", (long long) ncols, (int) strided, r_ref, d_ref, r_ref, block, (int) ref_dev);
    for (int n : { 1, 2, 3, 4, 8, 11, 12, 13, 16, 32 }) {
        std::vector<float> y;
        const bool on_dev = run_one(n, true, strided, y);
        const int  d      = count_bit_diffs(y, ref, n);
        printf("%s sum_rows_order(ncols=%lld, strided=%d, rows=%d): %d of %d sums with other bits than with %d rows, on the device %d\n",
               d == 0 && on_dev ? "PASS" : "FAIL", (long long) ncols, (int) strided, n, d, n, r_ref, (int) on_dev);
        ok &= d == 0 && on_dev;
    }
    if (strided) {
        for (int n : { 1, 3, 8 }) {
            std::vector<float> y, yp;
            // both arms run; the sums are compared only when both ran on the device
            const bool dev_padded = run_one(n, true, true, y);
            const bool dev_packed = run_one(n, true, false, yp);
            const bool on_dev     = dev_padded && dev_packed;
            const int  d          = on_dev ? count_bit_diffs(y, yp, n) : -1;
            printf("%s sum_rows_order(ncols=%lld, rows=%d) packed control: %d of %d sums of the padded rows with other bits than the same rows packed, on the device: padded %d, packed %d\n",
                   d == 0 && on_dev ? "PASS" : "FAIL", (long long) ncols, n, d, n, (int) dev_padded, (int) dev_packed);
            ok &= d == 0 && on_dev;
        }
    }
    if (ncols >= 512) {
        std::vector<float> y;
        const bool on_dev = run_one(8, false, strided, y);
        const int  d      = count_bit_diffs(y, ref, 8);
        const int  d512   = count_bit_diffs(y, oracle(512), 8);
        const int  dblk   = count_bit_diffs(y, want, 8);
        const int  s512   = stock_takes_512(8);
        const bool c_ok   = on_dev && s512 >= 0 && (s512 == 1 ? d > 0 && d512 == 0 : dblk == 0);
        printf("%s sum_rows_order(ncols=%lld, strided=%d) control: without the mark 8 rows give %d of 8 sums with other bits, %d other than the oracle with 512 threads, %d other than the oracle with %d threads (the stock rule takes %s threads here: want %s), on the device %d\n",
               c_ok ? "PASS" : "FAIL", (long long) ncols, (int) strided, d, d512, dblk, block,
               s512 < 0 ? "an unmeasured number of" : s512 == 1 ? "512" : "the block of the mark",
               s512 == 1 ? "> 0, 0, any" : "any, any, 0", (int) on_dev);
        ok &= c_ok;
    }
    return ok;
}

// qwen4.hc_init_norm: REPEAT(emb) -> grouped RMS_NORM -> MUL(w_norm) -> hc_*_down_inject product (pfq8) and the hc_up_pre hand-off (nof32);
// fused vs stock, bit for bit
static bool test_hc_init(ggml_backend_t rocm, ggml_backend_t cpu, int n_tok) {
    const int64_t n_embd = 2048;
    const int64_t hc     = 4;
    const int64_t n_lo   = 256;
    const int64_t hc_dim = hc * n_embd;

    std::vector<float> h_e(n_embd * n_tok), h_wn(hc_dim), h_wdi_f(hc_dim * (n_lo + hc)), h_wup_f(n_lo * hc_dim);
    fill_rand(h_e,     1001 + n_tok, 0.7f);
    fill_rand(h_wn,    1004 + n_tok, 0.3f);
    fill_rand(h_wdi_f, 1005 + n_tok, 0.2f);
    fill_rand(h_wup_f, 1006 + n_tok, 0.2f);
    std::vector<uint8_t> h_wdi_q8(ggml_row_size(GGML_TYPE_Q8_0, hc_dim) * (n_lo + hc));
    std::vector<uint8_t> h_wup_q8(ggml_row_size(GGML_TYPE_Q8_0, n_lo) * hc_dim);
    ggml_quantize_chunk(GGML_TYPE_Q8_0, h_wdi_f.data(), h_wdi_q8.data(), 0, n_lo + hc, hc_dim, nullptr);
    ggml_quantize_chunk(GGML_TYPE_Q8_0, h_wup_f.data(), h_wup_q8.data(), 0, hc_dim, n_lo, nullptr);

    ggml_context * wctx = ggml_init({ 16 * ggml_tensor_overhead(), nullptr, true });
    ggml_tensor * twn  = ggml_new_tensor_2d(wctx, GGML_TYPE_F32,  n_embd, hc);
    ggml_tensor * twdi = ggml_new_tensor_2d(wctx, GGML_TYPE_Q8_0, hc_dim, n_lo + hc);
    ggml_set_name(twdi, "blk.0.hc_attn_down_inject.weight");
    ggml_tensor * twup = ggml_new_tensor_2d(wctx, GGML_TYPE_Q8_0, n_lo, hc_dim);
    ggml_set_name(twup, "blk.0.hc_attn_up.weight");
    ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors(wctx, rocm);
    ggml_backend_buffer_set_usage(wbuf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    ggml_backend_tensor_set(twn,  h_wn.data(),     0, ggml_nbytes(twn));
    ggml_backend_tensor_set(twdi, h_wdi_q8.data(), 0, ggml_nbytes(twdi));
    ggml_backend_tensor_set(twup, h_wup_q8.data(), 0, ggml_nbytes(twup));

    auto run_one = [&](bool mark, std::vector<float> & y_res, std::vector<float> & y_ldi, std::vector<float> & y_mix) {
        ggml_context * ictx = ggml_init({ 4 * ggml_tensor_overhead(), nullptr, true });
        ggml_tensor * te = ggml_new_tensor_2d(ictx, GGML_TYPE_F32, n_embd, n_tok);
        ggml_backend_buffer_t ibuf = ggml_backend_alloc_ctx_tensors(ictx, rocm);
        ggml_backend_tensor_set(te, h_e.data(), 0, ggml_nbytes(te));

        ggml_context * gctx = ggml_init({ 16 * 1024 * 1024, nullptr, true });
        ggml_cgraph * gf = ggml_new_graph(gctx);
        ggml_tensor * res = ggml_repeat_4d(gctx, ggml_reshape_3d(gctx, te, n_embd, 1, n_tok), n_embd, hc, n_tok, 1);
        if (mark) {
            ggml_q35moe_fuse_mark_entry(res, GGML_KPERF_QWEN4_HC_INIT_NORM);
        }
        ggml_set_output(res);
        ggml_build_forward_expand(gf, res);
        ggml_tensor * xn   = ggml_mul(gctx, ggml_rms_norm(gctx, res, 1e-6f), twn);
        ggml_tensor * xnf  = ggml_reshape_2d(gctx, xn, hc_dim, n_tok);
        ggml_tensor * ldi  = ggml_scale(gctx, ggml_mul_mat(gctx, twdi, xnf), 1.0f / (float) hc);
        ggml_tensor * lo   = ggml_silu(gctx, ggml_view_2d(gctx, ldi, n_lo, n_tok, ldi->nb[1], 0));
        ggml_tensor * gate = ggml_mul_mat(gctx, twup, lo);
        if (mark) {
            ggml_q35moe_fuse_mark_entry(gate, GGML_KPERF_QWEN4_HC_UP_PRE);
        }
        ggml_tensor * mix = ggml_dsv4_hc_pre_gated(gctx,
                ggml_reshape_3d(gctx, xnf,  n_embd, hc, n_tok),
                ggml_reshape_3d(gctx, gate, n_embd, hc, n_tok), 1.0f / (float) hc);
        ggml_build_forward_expand(gf, ldi);
        ggml_build_forward_expand(gf, mix);

        ggml_backend_t backends[2] = { rocm, cpu };
        ggml_backend_sched_t sched = ggml_backend_sched_new(backends, nullptr, 2, 256, false, true);
        ggml_backend_sched_alloc_graph(sched, gf);
        ggml_backend_sched_graph_compute(sched, gf);

        y_res.resize(ggml_nelements(res));
        y_ldi.resize(ggml_nelements(ldi));
        y_mix.resize(ggml_nelements(mix));
        ggml_backend_tensor_get(res, y_res.data(), 0, ggml_nbytes(res));
        ggml_backend_tensor_get(ldi, y_ldi.data(), 0, ggml_nbytes(ldi));
        ggml_backend_tensor_get(mix, y_mix.data(), 0, ggml_nbytes(mix));

        ggml_backend_sched_free(sched);
        ggml_free(gctx);
        ggml_backend_buffer_free(ibuf);
        ggml_free(ictx);
    };

    std::vector<float> rr, rl, rm, fr, fl, fm;
    run_one(false, rr, rl, rm);
    const int hits_before = g_hc_init_hits, nof32_before = g_hc_init_nof32_hits;
    run_one(true, fr, fl, fm);

    ggml_backend_buffer_free(wbuf);
    ggml_free(wctx);

    char tag[96];
    bool ok = true;
    snprintf(tag, sizeof(tag), "hc_init(T=%d).res", n_tok);
    ok &= bit_exact(tag, fr, rr);
    snprintf(tag, sizeof(tag), "hc_init(T=%d).down", n_tok);
    ok &= bit_exact(tag, fl, rl);
    snprintf(tag, sizeof(tag), "hc_init(T=%d).mixed", n_tok);
    ok &= bit_exact(tag, fm, rm);
    const bool on = ggml_kperf_on(GGML_KPERF_QWEN4_HC_INIT_NORM);
    const int hits = g_hc_init_hits - hits_before, nof32 = g_hc_init_nof32_hits - nof32_before;
    const bool want_nof32 = on && ggml_kperf_on(GGML_KPERF_QWEN4_HC_POST_NOF32);
    if (hits != (on ? 1 : 0) || (nof32 > 0) != want_nof32) {
        fprintf(stderr, "FAIL hc_init(T=%d): hits=%d nof32=%d (entry %s)\n", n_tok, hits, nof32, on ? "on" : "off");
        ok = false;
    }
    if (ok) {
        printf("PASS hc_init(T=%d) bit-exact (hits=%d nof32=%d)\n", n_tok, hits, nof32);
    }
    return ok;
}

// bench: the HC block chain of a Qwen4 prompt ubatch (hc_post_norm_q8 with nof32 -> hc_down_q8 -> hc_up_pre with the inline norm ->
// a Q8_0 product that takes the pfq8 copy), n_tok tokens, reps graph runs after 2 warm-up runs. Prints the median ms per graph run and
// an FNV-1a hash of the mixed output and the inject rows (the same bits must come out of every kernel variant).
static uint64_t fnv_bytes(uint64_t h, const void * p, size_t n) {
    const unsigned char * b = (const unsigned char *) p;
    for (size_t i = 0; i < n; ++i) { h = (h ^ b[i]) * 1099511628211ull; }
    return h;
}

static bool bench_hc_chain(ggml_backend_t rocm, ggml_backend_t cpu, int n_tok, int reps) {
    const int64_t n_embd = 2048;
    const int64_t hc     = 4;
    const int64_t n_lo   = 256;
    const int64_t hc_dim = hc * n_embd;
    const int64_t n_out  = 512;

    std::vector<float> h_x(n_embd * n_tok), h_res(hc_dim * n_tok), h_inj((n_lo + hc) * n_tok), h_wn(hc_dim);
    std::vector<float> h_wdi_f(hc_dim * (n_lo + hc)), h_wup_f(n_lo * hc_dim), h_mm_f(n_embd * n_out);
    fill_rand(h_x,     701 + n_tok, 0.5f);
    fill_rand(h_res,   702 + n_tok, 0.5f);
    fill_rand(h_inj,   703 + n_tok, 0.4f);
    fill_rand(h_wn,    704 + n_tok, 0.3f);
    fill_rand(h_wdi_f, 705 + n_tok, 0.2f);
    fill_rand(h_wup_f, 706 + n_tok, 0.2f);
    fill_rand(h_mm_f,  707 + n_tok, 0.2f);

    std::vector<uint8_t> h_wdi_q8(ggml_row_size(GGML_TYPE_Q8_0, hc_dim) * (n_lo + hc));
    std::vector<uint8_t> h_wup_q8(ggml_row_size(GGML_TYPE_Q8_0, n_lo) * hc_dim);
    std::vector<uint8_t> h_mm_q8(ggml_row_size(GGML_TYPE_Q8_0, n_embd) * n_out);
    ggml_quantize_chunk(GGML_TYPE_Q8_0, h_wdi_f.data(), h_wdi_q8.data(), 0, n_lo + hc, hc_dim, nullptr);
    ggml_quantize_chunk(GGML_TYPE_Q8_0, h_wup_f.data(), h_wup_q8.data(), 0, hc_dim, n_lo, nullptr);
    ggml_quantize_chunk(GGML_TYPE_Q8_0, h_mm_f.data(),  h_mm_q8.data(),  0, n_out, n_embd, nullptr);

    ggml_context * wctx = ggml_init({ 16 * ggml_tensor_overhead(), nullptr, true });
    ggml_tensor * twn  = ggml_new_tensor_2d(wctx, GGML_TYPE_F32,  n_embd, hc);
    ggml_tensor * twdi = ggml_new_tensor_2d(wctx, GGML_TYPE_Q8_0, hc_dim, n_lo + hc);
    ggml_set_name(twdi, "blk.3.hc_attn_down_inject.weight");
    ggml_tensor * twup = ggml_new_tensor_2d(wctx, GGML_TYPE_Q8_0, n_lo, hc_dim);
    ggml_set_name(twup, "blk.3.hc_attn_up.weight");
    ggml_tensor * tmm  = ggml_new_tensor_2d(wctx, GGML_TYPE_Q8_0, n_embd, n_out);
    ggml_set_name(tmm, "blk.3.ffn_up_shexp.weight");
    ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors(wctx, rocm);
    ggml_backend_buffer_set_usage(wbuf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    ggml_backend_tensor_set(twn,  h_wn.data(),     0, ggml_nbytes(twn));
    ggml_backend_tensor_set(twdi, h_wdi_q8.data(), 0, ggml_nbytes(twdi));
    ggml_backend_tensor_set(twup, h_wup_q8.data(), 0, ggml_nbytes(twup));
    ggml_backend_tensor_set(tmm,  h_mm_q8.data(),  0, ggml_nbytes(tmm));

    ggml_context * ictx = ggml_init({ 16 * ggml_tensor_overhead(), nullptr, true });
    ggml_tensor * tx        = ggml_new_tensor_2d(ictx, GGML_TYPE_F32, n_embd, n_tok);
    ggml_tensor * tres      = ggml_new_tensor_3d(ictx, GGML_TYPE_F32, n_embd, hc, n_tok);
    ggml_tensor * tinj_full = ggml_new_tensor_2d(ictx, GGML_TYPE_F32, n_lo + hc, n_tok);
    ggml_backend_buffer_t ibuf = ggml_backend_alloc_ctx_tensors(ictx, rocm);
    ggml_backend_tensor_set(tx,        h_x.data(),   0, ggml_nbytes(tx));
    ggml_backend_tensor_set(tres,      h_res.data(), 0, ggml_nbytes(tres));
    ggml_backend_tensor_set(tinj_full, h_inj.data(), 0, ggml_nbytes(tinj_full));

    ggml_context * gctx = ggml_init({ 16 * 1024 * 1024, nullptr, true });
    ggml_cgraph * gf = ggml_new_graph(gctx);
    ggml_tensor * inj0 = ggml_view_2d(gctx, tinj_full, hc, n_tok, tinj_full->nb[1], n_lo * sizeof(float));
    ggml_tensor * sig  = ggml_sigmoid(gctx, inj0);
    ggml_q35moe_fuse_mark_entry(sig, GGML_KPERF_QWEN4_HC_FUSE);
    ggml_tensor * sc0  = ggml_scale(gctx, sig, 2.0f);
    ggml_tensor * post = ggml_dsv4_hc_post(gctx, tx, tres, sc0, nullptr);
    ggml_set_output(post);
    ggml_tensor * xn   = ggml_mul(gctx, ggml_rms_norm(gctx, post, 1e-6f), twn);
    ggml_tensor * xnf  = ggml_reshape_2d(gctx, xn, hc_dim, n_tok);
    ggml_tensor * mm_down = ggml_mul_mat(gctx, twdi, xnf);
    ggml_q35moe_fuse_mark_entry(mm_down, GGML_KPERF_QWEN4_HC_DOWN_Q8);
    ggml_tensor * ldi  = ggml_scale(gctx, mm_down, 1.0f / (float) hc);
    ggml_tensor * lo   = ggml_silu(gctx, ggml_view_2d(gctx, ldi, n_lo, n_tok, ldi->nb[1], 0));
    ggml_tensor * inj1 = ggml_view_2d(gctx, ldi, hc, n_tok, ldi->nb[1], n_lo * sizeof(float));
    ggml_tensor * gate = ggml_mul_mat(gctx, twup, lo);
    ggml_q35moe_fuse_mark_entry(gate, GGML_KPERF_QWEN4_HC_UP_PRE);
    ggml_tensor * mix = ggml_dsv4_hc_pre_gated(gctx,
            ggml_reshape_3d(gctx, xnf,  n_embd, hc, n_tok),
            ggml_reshape_3d(gctx, gate, n_embd, hc, n_tok), 1.0f / (float) hc);
    ggml_set_output(mix);
    ggml_tensor * out_mm  = ggml_mul_mat(gctx, tmm, mix);
    ggml_tensor * inj_out = ggml_cont(gctx, inj1);
    ggml_set_output(inj_out);
    ggml_build_forward_expand(gf, post);
    ggml_build_forward_expand(gf, mix);
    ggml_build_forward_expand(gf, out_mm);
    ggml_build_forward_expand(gf, inj_out);

    ggml_backend_t backends[2] = { rocm, cpu };
    ggml_backend_sched_t sched = ggml_backend_sched_new(backends, nullptr, 2, 256, false, true);
    ggml_backend_sched_alloc_graph(sched, gf);
    std::vector<double> ms;
    for (int r = 0; r < reps + 2; ++r) {
        const auto t0 = std::chrono::steady_clock::now();
        ggml_backend_sched_graph_compute(sched, gf);
        ggml_backend_synchronize(rocm);
        const auto t1 = std::chrono::steady_clock::now();
        if (r >= 2) {
            ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
        }
    }
    std::vector<float> y_mix(ggml_nelements(mix)), y_inj(ggml_nelements(inj_out)), y_mm(ggml_nelements(out_mm));
    ggml_backend_tensor_get(mix,     y_mix.data(), 0, ggml_nbytes(mix));
    ggml_backend_tensor_get(inj_out, y_inj.data(), 0, ggml_nbytes(inj_out));
    ggml_backend_tensor_get(out_mm,  y_mm.data(),  0, ggml_nbytes(out_mm));
    uint64_t h = 1469598103934665603ull;
    h = fnv_bytes(h, y_mix.data(), y_mix.size() * sizeof(float));
    h = fnv_bytes(h, y_inj.data(), y_inj.size() * sizeof(float));
    h = fnv_bytes(h, y_mm.data(),  y_mm.size()  * sizeof(float));
    std::sort(ms.begin(), ms.end());
    printf("BENCH hc_chain T=%d reps=%d median %.4f ms min %.4f ms hash %016llx (down=%d inorm=%d loq8=%d occ=%d split=%d upfma=%d downfma=%d)\n", n_tok, reps,
           ms[ms.size() / 2], ms[0], (unsigned long long) h, g_down_q8_hits, g_up_pre_inorm_hits, g_up_pre_loq8_hits, g_up_occ_hits,
           g_down_split_hits, g_up_fma_hits, g_down_fma_hits);

    ggml_backend_sched_free(sched);
    ggml_free(gctx);
    ggml_backend_buffer_free(ibuf);
    ggml_free(ictx);
    ggml_backend_buffer_free(wbuf);
    ggml_free(wctx);
    return true;
}

int main(int argc, char ** argv) {
    // line-buffered: each line is one write, so it stays whole in a log that also takes stderr
    setvbuf(stdout, nullptr, _IOLBF, 0);
    if (argc < 2) {
        fprintf(stderr, "usage: %s ABS_LIBDIR\n", argv[0]);
        return 2;
    }
    setenv("GGML_KPERF_TRACE", "qwen4.hc_lo,qwen4.hc_up_one,qwen4.hc_lo_few,qwen4.hc_up_few,qwen35moe.decq8,qwen4.hc_cols,qwen4.hc_keep,qwen4.hc_fuse,qwen35moe.pfq8,qwen4.hc_up_pre,qwen4.hc_post_nof32,qwen4.hc_down_q8,qwen4.hc_up_occ,qwen4.hc_down_split,qwen4.hc_up_fma,qwen4.hc_down_fma,qwen4.ple_tail,qwen4.ple_query,qwen4.hc_init_norm,qwen4.hc_nof32_alias,qwen4.kpool_mean4", 1);
    ggml_log_set(pfq8_log_cb, nullptr);
    ggml_kperf_set_model("qwen4exp");
    ggml_backend_load_all_from_path(argv[1]);
    ggml_backend_t rocm = ggml_backend_init_by_name("ROCm0", nullptr);
    ggml_backend_t cpu  = ggml_backend_init_by_name("CPU", nullptr);
    if (!rocm || !cpu) {
        fprintf(stderr, "failed to init ROCm0/CPU\n");
        return 1;
    }

    if (argc >= 3 && strcmp(argv[2], "bench") == 0) {
        const int n_tok = argc >= 4 ? atoi(argv[3]) : 1024;
        const int reps  = argc >= 5 ? atoi(argv[4]) : 50;
        bench_hc_chain(rocm, cpu, n_tok, reps);
        ggml_backend_free(rocm);
        ggml_backend_free(cpu);
        return 0;
    }

    bool ok = true;
    for (int t : { 1, 2, 3, 4, 5 }) {
        ok &= test_hc_post_norm(rocm, cpu, t, false, true);
        ok &= test_hc_post_norm(rocm, cpu, t, true,  true);
    }
    // Exercise the F32-only path and both sides of the 512-column padding requirement.
    for (int width : { 480, 512, 544, 1536, 2048, 4096 }) {
        ok &= test_hc_pre(rocm, cpu, 1, 64, "blk.0.ssm_beta_alpha.weight", width, 4, true);
    }
    ok &= test_hc_pre(rocm, cpu, 1, 64, "blk.0.ssm_beta_alpha.weight", 1536, 2);
    ok &= test_hc_pre(rocm, cpu, 2, 64, "blk.0.ssm_beta_alpha.weight");
    for (int t : { 1, 4, 64, 128 }) {
        ok &= test_hc_post_norm(rocm, cpu, t, false);
        ok &= test_hc_post_norm(rocm, cpu, t, true);
        ok &= test_hc_pre(rocm, cpu, t, 512, "blk.0.ffn_up_shexp.weight");
        ok &= test_hc_pre(rocm, cpu, t, 64,  "blk.0.ssm_beta_alpha.weight");
    }
    for (int t : { 64, 65, 100, 128, 130, 1020 }) {
        ok &= test_hc_up_pre(rocm, cpu, 256, t, true);
    }
    ok &= test_hc_up_pre(rocm, cpu, 128, 128, true);  // standalone n_lo == 128
    ok &= test_hc_up_pre(rocm, cpu, 256, 64,  false);
    ok &= test_hc_up_pre(rocm, cpu, 512, 65,  true);
    ok &= test_hc_up_pre(rocm, cpu, 512, 128, false);
    for (int t : { 64, 65, 128, 256, 1024 }) {
        ok &= test_hc_post_nof32(rocm, cpu, t, false);
    }
    ok &= test_hc_post_nof32(rocm, cpu, 128, true);
    for (int t : { 64, 300, 1024 }) {
        ok &= test_hc_post_nof32(rocm, cpu, t, false, true);
    }
    ok &= test_hc_post_nof32(rocm, cpu, 128, true, true); // alias and a conflict: no nof32 form, the hc_post alone
    for (int width : { 128, 256, 480, 512, 544 }) {
        ok &= test_hc_down_q8(rocm, cpu, width, 1, false, true);
    }
    ok &= test_hc_down_q8(rocm, cpu, 256, 1, false);
    ok &= test_hc_down_q8(rocm, cpu, 256, 1, false, true, 2);
    ok &= test_hc_down_q8(rocm, cpu, 256, 1, false, true, 4, false);
    ok &= test_hc_down_q8(rocm, cpu, 256, 2, false, true);
    ok &= test_hc_down_q8(rocm, cpu, 256, 3, false, true);
    ok &= test_hc_down_q8(rocm, cpu, 256, 4, false);
    // A narrower model still takes the generic single-token lo path, but neither specialized up fusion.
    for (int t : { 1, 4 }) {
        ok &= test_hc_down_q8(rocm, cpu, 256, t, false, false, 4, true, 0, hc_probe::plain, 1536);
    }
    ok &= test_hc_down_q8(rocm, cpu, 256, 4, false, true);
    ok &= test_hc_down_q8(rocm, cpu, 256, 4, false, false, 4, true, 0, hc_probe::project);
    ok &= test_hc_down_q8(rocm, cpu, 128, 4, false, true);
    ok &= test_hc_down_q8(rocm, cpu, 256, 4, false, true, 2);
    ok &= test_hc_down_q8(rocm, cpu, 256, 4, false, true, 4, false);
    for (auto probe : { hc_probe::lo_reader, hc_probe::lo_stride, hc_probe::f32_input }) {
        ok &= test_hc_down_q8(rocm, cpu, 256, 4, false, true, 4, true, 0, probe);
    }
    // A live gate still needs the ordinary up product, even when the mix has a Q8_0 consumer.
    ok &= test_hc_down_q8(rocm, cpu, 256, 4, false, true, 4, true, 0, hc_probe::project);
    for (auto probe : { hc_probe::view_output, hc_probe::gate_reader, hc_probe::view_reader }) {
        ok &= test_hc_down_q8(rocm, cpu, 256, 4, false, false, 4, true, 0, probe);
    }
    for (auto probe : { hc_probe::project, hc_probe::view_output, hc_probe::gate_reader, hc_probe::view_reader, hc_probe::f32_input }) {
        ok &= test_hc_down_q8(rocm, cpu, 256, 1, false, false, 4, true, 0, probe);
    }
    ok &= test_hc_down_q8(rocm, cpu, 128, 1, false, false, 4, true, 0, hc_probe::project);
    ok &= test_hc_down_q8(rocm, cpu, 256, 1, false, false, 2, true, 0, hc_probe::project);
    ok &= test_hc_down_q8(rocm, cpu, 256, 2, false, false, 4, true, 0, hc_probe::project);
    for (int t : { 256, 257, 384, 2048 }) { // One group, a partial or full odd tile, and eight groups.
        ok &= test_hc_down_q8(rocm, cpu, 256, t, true);
    }
    ok &= test_hc_down_q8(rocm, cpu, 256, 128, true, false, 4, true, 0, hc_probe::project);
    ok &= test_hc_down_q8(rocm, cpu, 256, 2047, true);
    ok &= test_hc_down_q8(rocm, cpu, 256, 2049, false);
    ok &= test_hc_down_q8(rocm, cpu, 256, 2080, true);
    ok &= test_hc_down_q8(rocm, cpu, 256, 128, false, false, 4, true, 0, hc_probe::plain, 1536);
    ok &= test_hc_down_q8(rocm, cpu, 256, 128, false, false, 8, true, 0, hc_probe::plain, 1024);
    for (int t : { 64, 65, 96, 128, 200, 300, 1020, 1024 }) { // T=200 partial jt>0, T=300 odd n_jt=3 (G=2 early return), T=1020 partial last tiles
        ok &= test_hc_down_q8(rocm, cpu, 256, t, true, false);
    }
    ok &= test_hc_down_q8(rocm, cpu, 256, 128, false, false);        // Layer-0 style non-pfq8 xn
    ok &= test_hc_down_q8(rocm, cpu, 128, 128, true,  false);        // general n_lo == 128
    ok &= test_hc_down_q8(rocm, cpu, 256, 128, false, false, 12);    // hc=12 > 8 exercises inj_q p=1
    ok &= test_hc_down_q8(rocm, cpu, 256, 128, true,  true);         // negative guard: sc marked OUTPUT declines cleanly
    ok &= test_hc_down_q8(rocm, cpu, 256, 128, true,  false, 4, false); // negative guard: unmarked gate declines cleanly
    for (int t : { 128, 1024 }) {
        ok &= test_hc_down_q8(rocm, cpu, 256, t, true, false, 4, true, 1); // the norm output over x: the alias form, hc_down_q8 fused
        ok &= test_hc_down_q8(rocm, cpu, 256, t, true, false, 4, true, 2); // the norm output over post: no 5-node form
    }
    // qwen4.hc_up_occ case by case: hc 12 with the norm inline (the norm_lds copy takes 2 rounds, 32*hc > 256) and a partial last
    // tile of tokens takes it when the entry is on; n_lo 128 and 512 (no pin_y) never take it. The other guard of the entry: the LDS
    // of the norm (640 bytes per stream) next to the 27,648 bytes of the kernel must fit in the 65,536 bytes of a block of gfx1103,
    // so hc 59 takes it and hc 60 does not (both above the 16 streams of hc_down_q8: these runs quantize lo apart).
    {
        const bool occ_want = ggml_kperf_on(GGML_KPERF_QWEN4_HC_UP_OCC);
        const auto occ_case = [&](bool hit_want, const std::string & what, const std::function<bool()> & run) {
            const int occ0 = g_up_occ_hits;
            const bool run_ok = run();
            const bool hit = g_up_occ_hits > occ0;
            printf("%s qwen4.hc_up_occ %s: %s\n", run_ok && hit == hit_want ? "PASS" : "FAIL", what.c_str(), hit ? "taken" : "not taken");
            return run_ok && hit == hit_want;
        };
        for (int t : { 90, 120 }) {
            ok &= occ_case(occ_want, "hc 12, norm inline, T " + std::to_string(t), [&] { return test_hc_down_q8(rocm, cpu, 256, t, true, false, 12); });
        }
        for (int64_t n_lo : { 128, 512 }) {
            ok &= occ_case(false, "up_pre n_lo " + std::to_string(n_lo), [&] { return test_hc_up_pre(rocm, cpu, n_lo, 128, true); });
        }
        ok &= occ_case(false, "down_q8 n_lo 128", [&] { return test_hc_down_q8(rocm, cpu, 128, 128, true, false); });
        const bool inorm_on = ggml_kperf_on(GGML_KPERF_QWEN4_HC_POST_NOF32); // off: no norm in LDS, so hc 60 takes it too
        for (int64_t hc : { 59, 60 }) {
            const int64_t lds = 27648 + 640 * hc;
            ok &= occ_case(occ_want && (!inorm_on || lds <= 65536), "hc " + std::to_string(hc) + ", norm inline, LDS " + std::to_string(lds) + " bytes",
                           [&] { return test_hc_down_q8(rocm, cpu, 256, 90, true, false, hc); });
        }
    }
    for (int t : { 64, 65, 300, 1024 }) {
        ok &= test_ple_tail(rocm, cpu, t, true);
    }
    ok &= test_ple_tail(rocm, cpu, 128, false);
    ok &= test_ple_tail(rocm, cpu, 128, true, true); // out = tail + tail: declined
    for (int t : { 64, 65, 300, 1024 }) {
        ok &= test_ple_query(rocm, cpu, t);
    }
    for (int t : { 64, 65, 300, 1024 }) {
        ok &= test_hc_init(rocm, cpu, t);
    }
    ok &= test_ple_query(rocm, cpu, 1024, true);
    ok &= test_ple_query(rocm, cpu, 65, true);
    ok &= test_ple_query(rocm, cpu, 128, false, true); // query * query: declined
    ok &= test_sum_rows_stock(rocm, cpu); // first: the controls below take its row count switch
    ok &= test_ple_query_rows(rocm, cpu);
    for (int64_t ncols : { 8, 512, 1023, 1024, 1025, 2048 }) {
        ok &= test_sum_rows_order(rocm, cpu, ncols, false);
    }
    ok &= test_sum_rows_order(rocm, cpu, 1023, true);
    ok &= test_sum_rows_order(rocm, cpu, 2048, true);
    for (int pools : { 1, 2, 3 }) {
        ok &= test_kpool_mean4(rocm, pools, false, false);
    }
    ok &= test_kpool_mean4(rocm, 2, true, false);
    ok &= test_kpool_mean4(rocm, 2, false, true);
    for (ggml_type wt : { GGML_TYPE_F16, GGML_TYPE_BF16, GGML_TYPE_F32 }) {
        ok &= test_ple_conv(rocm, cpu, wt, 1,  1, false);
        ok &= test_ple_conv(rocm, cpu, wt, 4,  1, false);
        ok &= test_ple_conv(rocm, cpu, wt, 64, 1, true);
        ok &= test_ple_conv(rocm, cpu, wt, 16, 2, true);
    }
    ok &= test_ple_conv_mode_ab_parity(rocm, cpu, GGML_TYPE_F16, 17);
    ok &= test_ple_conv_mode_ab_parity(rocm, cpu, GGML_TYPE_F32, 17);

    // qwen4.hc_up_occ and qwen4.hc_down_split: their kernels ran when the entry is on and never when it is off
    const bool occ_on   = ggml_kperf_on(GGML_KPERF_QWEN4_HC_UP_OCC);
    const bool split_on = ggml_kperf_on(GGML_KPERF_QWEN4_HC_DOWN_SPLIT);
    const bool up_fma_on   = ggml_kperf_on(GGML_KPERF_QWEN4_HC_UP_FMA);
    const bool down_fma_on = ggml_kperf_on(GGML_KPERF_QWEN4_HC_DOWN_FMA);
    if ((g_up_fma_hits > 0) != up_fma_on || (g_down_fma_hits > 0) != down_fma_on) {
        fprintf(stderr, "FAIL qwen4.hc_up_fma hits=%d (entry %s), qwen4.hc_down_fma hits=%d (entry %s)\n",
                g_up_fma_hits, up_fma_on ? "on" : "off", g_down_fma_hits, down_fma_on ? "on" : "off");
        ok = false;
    }
    printf("qwen4.hc_up_fma hits=%d (entry %s), qwen4.hc_down_fma hits=%d (entry %s)\n",
           g_up_fma_hits, up_fma_on ? "on" : "off", g_down_fma_hits, down_fma_on ? "on" : "off");
    if ((g_up_occ_hits > 0) != occ_on || (g_down_split_hits > 0) != split_on) {
        fprintf(stderr, "FAIL qwen4.hc_up_occ hits=%d (entry %s), qwen4.hc_down_split hits=%d (entry %s)\n",
                g_up_occ_hits, occ_on ? "on" : "off", g_down_split_hits, split_on ? "on" : "off");
        ok = false;
    }
    printf("qwen4.hc_up_occ hits=%d (entry %s), qwen4.hc_down_split hits=%d (entry %s)\n",
           g_up_occ_hits, occ_on ? "on" : "off", g_down_split_hits, split_on ? "on" : "off");

    ggml_backend_free(rocm);
    ggml_backend_free(cpu);
    if (!ok) {
        fprintf(stderr, "FAIL hip-qwen4-hc-ple\n");
        return 1;
    }
    printf("ALL hip-qwen4-hc-ple CASES PASSED\n");
    return 0;
}
