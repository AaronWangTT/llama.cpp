// Fixture for qwen4.hc_fuse and qwen4.ple_conv; run on ROCm upgrades (FMA bit-exact check):
//   1. qwen4_hc_post (5-node SIGMOID+SCALE+DSV4_HC_POST+RMS_NORM+MUL + pfq8/decq8 Q8_1, and 3-node post-only)
//      at T = 1, 4, 64, 128 with strided inject -> bit-exact vs stock.
//   2. qwen4_hc_pre (float4 gated DSV4_HC_PRE + pfq8 + decq8)
//      at T = 1, 4, 64, 128 -> bit-exact vs stock GGML_OP_DSV4_HC_PRE.
//   3. qwen4_ple_conv (has_state=true and false; F16, BF16, F32 weights; n_seqs=1,2; T=1,4,16,64)
//      -> bit-exact vs im2col + mul_mat(GGML_PREC_F32) + permute + cont + silu at T > 8
//         (within 1-2 F32 ULPs at T <= 8 vs mmvf pairwise F32; avoids RDNA3 CUBLAS_COMPUTE_16F on F16 weights).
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
static int g_down_fma_hits     = 0; // qwen4.hc_down_fma kernel launches
static int g_ple_tail_hits      = 0; // qwen4.ple_tail kernel launches
static int g_ple_tail_nof32_hits = 0;
static int g_ple_query_hits     = 0; // qwen4.ple_query kernel launches
static int g_hc_init_hits       = 0; // qwen4.hc_init_norm kernel launches
static int g_hc_init_nof32_hits = 0;
static int g_ple_query_tmp_hits = 0; // ... with the row sums through a pool buffer

static void pfq8_log_cb(ggml_log_level level, const char * text, void * user_data) {
    (void) level;
    (void) user_data;
    if (!text) {
        return;
    }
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
    if (strstr(text, "QWEN4_HC_DOWN_FMA_HIT ")) {
        g_down_fma_hits++;
    }
    if (strstr(text, "QWEN4_HC_INIT_NORM_HIT ")) {
        g_hc_init_hits++;
        if (strstr(text, "nof32=1")) {
            g_hc_init_nof32_hits++;
        }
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

static bool test_hc_post_norm(ggml_backend_t rocm, ggml_backend_t cpu, int n_tok, bool with_norm) {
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

    auto run_one = [&](bool mark, std::vector<float> & y_post, std::vector<float> & y_mm) {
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
        const int n_runs = (mark && with_norm && n_tok >= 64) ? 3 : 1;
        for (int r = 0; r < n_runs; ++r) {
            ggml_backend_sched_graph_compute(sched, gf);
        }

        y_post.resize(ggml_nelements(post));
        ggml_backend_tensor_get(post, y_post.data(), 0, ggml_nbytes(post));
        if (out_mm) {
            y_mm.resize(ggml_nelements(out_mm));
            ggml_backend_tensor_get(out_mm, y_mm.data(), 0, ggml_nbytes(out_mm));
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
    bool ok = true;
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
    if (ok) printf("PASS hc_post(norm=%d, T=%d) bit-exact (pfq8 made=%d taken=%d)\n", (int) with_norm, n_tok, g_pf_made, g_pf_taken);
    return ok;
}

static bool test_hc_pre(ggml_backend_t rocm, ggml_backend_t cpu, int n_tok, int64_t n_out = 512, const char * wname = "blk.0.ffn_up_shexp.weight") {
    const int64_t n_embd = 2048;
    const int64_t hc     = 4;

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
        ggml_tensor * mm = ggml_mul_mat(gctx, tw, mixed);
        ggml_set_output(mixed);
        ggml_set_output(mm);
        ggml_build_forward_expand(gf, mm);

        ggml_backend_t backends[2] = { rocm, cpu };
        ggml_backend_sched_t sched = ggml_backend_sched_new(backends, nullptr, 2, 256, false, true);
        ggml_backend_sched_alloc_graph(sched, gf);
        ggml_backend_tensor_set(tx, h_x.data(), 0, ggml_nbytes(tx));
        ggml_backend_tensor_set(tg, h_g.data(), 0, ggml_nbytes(tg));
        ggml_backend_sched_graph_compute(sched, gf);

        y_mix.resize(ggml_nelements(mixed));
        y_mm.resize(ggml_nelements(mm));
        ggml_backend_tensor_get(mixed, y_mix.data(), 0, ggml_nbytes(mixed));
        ggml_backend_tensor_get(mm,    y_mm.data(),  0, ggml_nbytes(mm));

        ggml_backend_sched_free(sched);
        ggml_free(gctx);
        ggml_kperf_set_thread_model(prev_arch);
    };

    std::vector<float> rm, rmm, fm, fmm;
    run_one(false, rm, rmm);
    g_pf_made = 0;
    g_pf_taken = 0;
    run_one(true,  fm, fmm);

    ggml_backend_buffer_free(wbuf);
    ggml_free(wctx);

    char tag1[64], tag2[64];
    snprintf(tag1, sizeof(tag1), "hc_pre(T=%d,N=%lld).mixed", n_tok, (long long) n_out);
    snprintf(tag2, sizeof(tag2), "hc_pre(T=%d,N=%lld).mm",    n_tok, (long long) n_out);
    bool ok = bit_exact(tag1, fm, rm) & bit_exact(tag2, fmm, rmm);
    if (n_tok >= 64 && (g_pf_made != 1 || g_pf_taken != 1)) {
        fprintf(stderr, "FAIL hc_pre(T=%d,N=%lld) pfq8: made=%d taken=%d (want 1, 1)\n",
                n_tok, (long long) n_out, g_pf_made, g_pf_taken);
        ok = false;
    }
    if (ok) printf("PASS hc_pre(T=%d,N=%lld) bit-exact vs stock (pfq8 made=%d taken=%d)\n",
                   n_tok, (long long) n_out, g_pf_made, g_pf_taken);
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

// alias (with_post_nof32 only): the norm output in the memory of x (1: as gallocr places it in Qwen4, the alias form of
// qwen4.hc_nof32_alias) or of post (2: no 5-node form), with qwen4.hc_down_q8 running the down product
static bool test_hc_down_q8(ggml_backend_t rocm, ggml_backend_t cpu, int64_t n_lo, int n_tok, bool with_post_nof32, bool sc_is_output = false, int64_t hc = 4, bool mark_gate = true, int alias = 0) {
    const int64_t n_embd = 2048;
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
    ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors(wctx, rocm);
    ggml_backend_buffer_set_usage(wbuf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    ggml_backend_tensor_set(twn,  h_wn.data(),     0, ggml_nbytes(twn));
    ggml_backend_tensor_set(twdi, h_wdi_q8.data(), 0, ggml_nbytes(twdi));
    ggml_backend_tensor_set(twup, h_wup_q8.data(), 0, ggml_nbytes(twup));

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
        ggml_tensor * lo   = ggml_silu(gctx, ggml_view_2d(gctx, ldi, n_lo, n_tok, ldi->nb[1], 0));
        ggml_tensor * inj1 = ggml_view_2d(gctx, ldi, hc, n_tok, ldi->nb[1], n_lo * sizeof(float));
        ggml_tensor * gate = ggml_mul_mat(gctx, twup, lo);
        if (mark && mark_gate) {
            ggml_q35moe_fuse_mark_entry(gate, GGML_KPERF_QWEN4_HC_UP_PRE);
        }
        ggml_tensor * mix = ggml_dsv4_hc_pre_gated(gctx,
                ggml_reshape_3d(gctx, xnf,  n_embd, hc, n_tok),
                ggml_reshape_3d(gctx, gate, n_embd, hc, n_tok), 1.0f / (float) hc);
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
        ggml_build_forward_expand(gf, inj_out);

        ggml_backend_t backends[2] = { rocm, cpu };
        ggml_backend_sched_t sched = ggml_backend_sched_new(backends, nullptr, 2, 256, false, true);
        ggml_backend_sched_alloc_graph(sched, gf);
        ggml_backend_sched_graph_compute(sched, gf);

        y_inj.resize(ggml_nelements(inj_out));
        y_mix.resize(ggml_nelements(mix));
        ggml_backend_tensor_get(inj_out, y_inj.data(), 0, ggml_nbytes(inj_out));
        ggml_backend_tensor_get(mix,     y_mix.data(), 0, ggml_nbytes(mix));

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
    run_one(false, ri, rm);
    g_post_nof32_hits = 0;
    g_down_q8_hits = 0;
    g_up_pre_inorm_hits = 0;
    g_up_pre_loq8_hits = 0;
    g_nof32_alias_hits = 0;
    run_one(true, fi, fm);

    ggml_backend_buffer_free(wbuf);
    ggml_free(wctx);

    char tag[160];
    bool ok = true;
    snprintf(tag, sizeof(tag), "hc_down_q8(nlo=%lld,hc=%lld,T=%d,nf32=%d,out=%d,mg=%d,alias=%d).inj", (long long) n_lo, (long long) hc, n_tok, int(with_post_nof32), int(sc_is_output), int(mark_gate), alias);
    ok &= bit_exact(tag, fi, ri);
    snprintf(tag, sizeof(tag), "hc_down_q8(nlo=%lld,hc=%lld,T=%d,nf32=%d,out=%d,mg=%d,alias=%d).mix", (long long) n_lo, (long long) hc, n_tok, int(with_post_nof32), int(sc_is_output), int(mark_gate), alias);
    ok &= bit_exact(tag, fm, rm);
    // the norm output over x: the 5-node form only through qwen4.hc_nof32_alias (nof32 form); over post: never
    const bool alias_on  = ggml_kperf_on(GGML_KPERF_QWEN4_HC_NOF32_ALIAS);
    const int want_down  = (!sc_is_output && mark_gate) ? 1 : 0;
    const int want_nf32  = (with_post_nof32 && mark_gate && (alias == 0 || (alias == 1 && alias_on))) ? 1 : 0;
    const int want_alias = (alias == 1 && want_nf32) ? 1 : 0;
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
    setenv("GGML_KPERF_TRACE", "qwen35moe.pfq8,qwen4.hc_up_pre,qwen4.hc_post_nof32,qwen4.hc_down_q8,qwen4.hc_up_occ,qwen4.hc_down_split,qwen4.hc_up_fma,qwen4.hc_down_fma,qwen4.ple_tail,qwen4.ple_query,qwen4.hc_init_norm,qwen4.hc_nof32_alias", 1);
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
    // tile of tokens takes it when the entry is on; n_lo 128 and 512 (no pin_y) never take it. The other guard of the entry (the LDS
    // of the norm beyond the limit) needs hc > 50, more streams than these kernels take.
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
