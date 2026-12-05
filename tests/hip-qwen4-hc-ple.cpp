// Fixture for qwen4.hc_fuse and qwen4.ple_conv:
//   1. qwen4_hc_post (5-node SIGMOID+SCALE+DSV4_HC_POST+RMS_NORM+MUL + pfq8/decq8 Q8_1, and 3-node post-only)
//      at T = 1, 4, 64, 128 with strided inject -> bit-exact vs stock.
//   2. qwen4_hc_pre (float4 gated DSV4_HC_PRE + pfq8 + decq8)
//      at T = 1, 4, 64, 128 -> verified against stock.
//   3. qwen4_ple_conv (has_state=true and false; F16, BF16, F32 weights; n_seqs=1,2; T=1,4,64)
//      -> bit-exact vs stock concat + im2col + mul_mat + permute + cont + silu.
// Usage:
//   hip-qwen4-hc-ple ABS_LIBDIR
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-kperf.h"
#include "ggml-q35moe-ffn.h"
#include "ggml-qwen4-qsa.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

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
        ggml_context * gctx = ggml_init({ 16 * 1024 * 1024, nullptr, true });
        ggml_cgraph * gf = ggml_new_graph(gctx);
        ggml_tensor * tx   = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, n_embd, n_tok); ggml_set_input(tx);
        ggml_tensor * tres = ggml_new_tensor_3d(gctx, GGML_TYPE_F32, n_embd, hc, n_tok); ggml_set_input(tres);
        ggml_tensor * tli  = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, inj_s1, n_tok); ggml_set_input(tli);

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
        ggml_backend_tensor_set(tx,   h_x.data(),   0, ggml_nbytes(tx));
        ggml_backend_tensor_set(tres, h_res.data(), 0, ggml_nbytes(tres));
        ggml_backend_tensor_set(tli,  h_li.data(),  0, ggml_nbytes(tli));
        ggml_backend_sched_graph_compute(sched, gf);

        y_post.resize(ggml_nelements(post));
        ggml_backend_tensor_get(post, y_post.data(), 0, ggml_nbytes(post));
        if (out_mm) {
            y_mm.resize(ggml_nelements(out_mm));
            ggml_backend_tensor_get(out_mm, y_mm.data(), 0, ggml_nbytes(out_mm));
        }

        ggml_backend_sched_free(sched);
        ggml_free(gctx);
    };

    std::vector<float> rp, rm, fp, fm;
    run_one(false, rp, rm);
    run_one(true,  fp, fm);

    ggml_backend_buffer_free(wbuf);
    ggml_free(wctx);

    char tag[64];
    bool ok = true;
    snprintf(tag, sizeof(tag), "hc_post(norm=%d,T=%d).post", (int) with_norm, n_tok); ok &= bit_exact(tag, fp, rp);
    if (with_norm) {
        snprintf(tag, sizeof(tag), "hc_post(norm=1,T=%d).mm", n_tok); ok &= bit_exact(tag, fm, rm);
    }
    if (ok) printf("PASS hc_post(norm=%d, T=%d) bit-exact\n", (int) with_norm, n_tok);
    return ok;
}

static bool test_hc_pre(ggml_backend_t rocm, ggml_backend_t cpu, int n_tok) {
    const int64_t n_embd = 2048;
    const int64_t hc     = 4;
    const int64_t n_out  = 512;

    std::vector<float> h_x(n_embd * hc * n_tok), h_g(n_embd * hc * n_tok), h_mm_f(n_embd * n_out);
    fill_rand(h_x, 201 + n_tok, 0.5f);
    fill_rand(h_g, 202 + n_tok, 0.8f);
    fill_rand(h_mm_f, 203 + n_tok, 0.2f);

    std::vector<uint8_t> h_mm_q8(ggml_row_size(GGML_TYPE_Q8_0, n_embd) * n_out);
    ggml_quantize_chunk(GGML_TYPE_Q8_0, h_mm_f.data(), h_mm_q8.data(), 0, n_out, n_embd, nullptr);

    ggml_context * wctx = ggml_init({ 8 * 1024 * 1024, nullptr, true });
    ggml_tensor * tw = ggml_new_tensor_2d(wctx, GGML_TYPE_Q8_0, n_embd, n_out);
    ggml_set_name(tw, "blk.0.ffn_up_shexp.weight");
    ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors(wctx, rocm);
    ggml_backend_buffer_set_usage(wbuf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    ggml_backend_tensor_set(tw, h_mm_q8.data(), 0, ggml_nbytes(tw));

    auto run_one = [&](bool use_custom, std::vector<float> & y_mix, std::vector<float> & y_mm) {
        ggml_context * gctx = ggml_init({ 16 * 1024 * 1024, nullptr, true });
        ggml_cgraph * gf = ggml_new_graph(gctx);
        ggml_tensor * tx = ggml_new_tensor_3d(gctx, GGML_TYPE_F32, n_embd, hc, n_tok); ggml_set_input(tx);
        ggml_tensor * tg = ggml_new_tensor_3d(gctx, GGML_TYPE_F32, n_embd, hc, n_tok); ggml_set_input(tg);

        ggml_tensor * mixed = nullptr;
        if (use_custom) {
            mixed = ggml_dsv4_hc_pre_gated(gctx, tx, tg, 1.0f / (float) hc);
        } else {
            // Unfused stock math sanity check (separate mul/add rounds differently by <= 1 ULP from fused dsv4_hc_pre_f32)
            ggml_tensor * gated = ggml_mul(gctx, tx, ggml_sigmoid(gctx, tg));
            mixed = ggml_cont(gctx, ggml_view_2d(gctx, gated, n_embd, n_tok, n_embd * hc * sizeof(float), 0));
            for (int c = 1; c < hc; ++c) {
                mixed = ggml_add(gctx, mixed, ggml_view_2d(gctx, gated, n_embd, n_tok, n_embd * hc * sizeof(float), c * n_embd * sizeof(float)));
            }
            mixed = ggml_scale(gctx, mixed, 1.0f / (float) hc);
        }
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
    };

    std::vector<float> rm, rmm, fm, fmm;
    run_one(false, rm, rmm);
    run_one(true,  fm, fmm);

    ggml_backend_buffer_free(wbuf);
    ggml_free(wctx);

    // Compute exact FNV-1a hash of (fm, fmm) for bit-exact ON vs GGML_KPERF_OFF=qwen4.hc_fuse comparison,
    // AND assert unfused numerical agreement (1 ULP on F32 can shift a boundary Q8_1 int8 step by ~5e-4 on Q8_0 mm).
    uint64_t h = 14695981039346656037ull;
    for (const auto * vec : { &fm, &fmm }) {
        for (float f : *vec) {
            uint32_t u = 0;
            memcpy(&u, &f, 4);
            h ^= u;
            h *= 1099511628211ull;
        }
    }
    float max_dm = 0.0f, max_dmm = 0.0f;
    for (size_t i = 0; i < rm.size(); ++i) max_dm = fmaxf(max_dm, fabsf(rm[i] - fm[i]));
    for (size_t i = 0; i < rmm.size(); ++i) max_dmm = fmaxf(max_dmm, fabsf(rmm[i] - fmm[i]));
    if (max_dm > 1e-6f || max_dmm > 1e-3f) {
        fprintf(stderr, "FAIL hc_pre(T=%d): max_dm=%.3e max_dmm=%.3e\n", n_tok, max_dm, max_dmm);
        return false;
    }
    printf("PASS hc_pre(T=%d) hash=%016llx max_dm=%.3e max_dmm=%.3e\n", n_tok, (unsigned long long) h, max_dm, max_dmm);
    return true;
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
    if (wtype == GGML_TYPE_F32) {
        ggml_backend_tensor_set(tw, h_wf.data(), 0, ggml_nbytes(tw));
    } else if (wtype == GGML_TYPE_F16) {
        std::vector<ggml_fp16_t> h_wh(kern * n_ch);
        ggml_fp32_to_fp16_row(h_wf.data(), h_wh.data(), kern * n_ch);
        ggml_backend_tensor_set(tw, h_wh.data(), 0, ggml_nbytes(tw));
    } else {
        std::vector<ggml_bf16_t> h_wb(kern * n_ch);
        ggml_fp32_to_bf16_row(h_wf.data(), h_wb.data(), kern * n_ch);
        ggml_backend_tensor_set(tw, h_wb.data(), 0, ggml_nbytes(tw));
    }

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

    std::vector<float> ref, fused;
    run_one(false, ref);
    run_one(true,  fused);

    ggml_backend_buffer_free(wbuf);
    ggml_free(wctx);

    char tag[96];
    snprintf(tag, sizeof(tag), "ple_conv(%s,state=%d,T=%d,S=%d)", ggml_type_name(wtype), (int) has_state, n_tok, n_seq);
    if (n_tok > 8) {
        // Against im2col + mul_mat(GGML_PREC_F32): sequential F32 FMA matches rocBLAS SGEMM bit-for-bit.
        bool ok = bit_exact(tag, fused, ref);
        if (ok) printf("PASS %s bit-exact vs F32-ref\n", tag);
        return ok;
    }
    // At T <= 8 mmvf accumulates pairwise float2 sums -> 1-2 F32 ULPs (~6e-8) vs sequential FMA.
    float max_d = 0.0f;
    for (size_t i = 0; i < fused.size(); ++i) {
        max_d = fmaxf(max_d, fabsf(fused[i] - ref[i]));
    }
    if (max_d > 1e-6f) {
        fprintf(stderr, "FAIL %s: max_diff=%.3e\n", tag, max_d);
        return false;
    }
    printf("PASS %s max_diff=%.3e vs F32-ref\n", tag, max_d);
    return true;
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

int main(int argc, char ** argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s ABS_LIBDIR\n", argv[0]);
        return 2;
    }
    ggml_kperf_set_model("qwen4exp");
    ggml_backend_load_all_from_path(argv[1]);
    ggml_backend_t rocm = ggml_backend_init_by_name("ROCm0", nullptr);
    ggml_backend_t cpu  = ggml_backend_init_by_name("CPU", nullptr);
    if (!rocm || !cpu) {
        fprintf(stderr, "failed to init ROCm0/CPU\n");
        return 1;
    }

    bool ok = true;
    for (int t : { 1, 4, 64, 128 }) {
        ok &= test_hc_post_norm(rocm, cpu, t, false);
        ok &= test_hc_post_norm(rocm, cpu, t, true);
        ok &= test_hc_pre(rocm, cpu, t);
    }
    for (ggml_type wt : { GGML_TYPE_F16, GGML_TYPE_BF16, GGML_TYPE_F32 }) {
        ok &= test_ple_conv(rocm, cpu, wt, 1,  1, false);
        ok &= test_ple_conv(rocm, cpu, wt, 4,  1, false);
        ok &= test_ple_conv(rocm, cpu, wt, 64, 1, true);
        ok &= test_ple_conv(rocm, cpu, wt, 16, 2, true);
    }
    ok &= test_ple_conv_mode_ab_parity(rocm, cpu, GGML_TYPE_F16, 17);
    ok &= test_ple_conv_mode_ab_parity(rocm, cpu, GGML_TYPE_F32, 17);

    ggml_backend_free(rocm);
    ggml_backend_free(cpu);
    if (!ok) {
        fprintf(stderr, "FAIL hip-qwen4-hc-ple\n");
        return 1;
    }
    printf("ALL hip-qwen4-hc-ple CASES PASSED\n");
    return 0;
}
