// Fixture for the Qwen4-specific GDN extensions:
//   1. prepn (T=2,4,8) with token-strided qkv (nb[1]=12288*4), beta/alpha (nb[1]=64*4) -> bit-exact vs stock.
//   2. post1/postn (T=1,2,4,8) with use_sigmoid=true and token-strided z -> bit-exact vs stock rms_norm*w*sigmoid(z).
//   3. decq8 (q35moe_lf_post1<true>) on post1/postn (T=1,4) -> Q8_0 mul_mat, hash matches OFF & trace hits.
//   4. pfq8 / pfq8_nof32 (q35moe_pfq8_gnorm<f32, true>) on sigmoid gated norm with strided z (T=64,128) -> Q8_0 mul_mat,
//      bit-exact vs stock & trace hits.
// Usage:
//   hip-qwen4-gdn ABS_LIBDIR
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-kperf.h"
#include "ggml-q35moe-ffn.h"
#include "ggml-qwen35-decode.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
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

static ggml_backend_t open_rocm(const char * libdir) {
    ggml_backend_load_all_from_path(libdir);
    ggml_backend_dev_t dev = ggml_backend_dev_by_name("ROCm0");
    if (!dev) {
        fprintf(stderr, "no ROCm0 device in %s\n", libdir);
        return nullptr;
    }
    return ggml_backend_dev_init(dev, nullptr);
}

// Test 1: strided prepn (qkv stride=12288, ba stride=64) vs stock
static bool test_strided_prepn(ggml_backend_t rocm, int n_t) {
    const int64_t head_dim = 128;
    const int64_t n_kh = 16;
    const int64_t n_vh = 32;
    const int64_t key_dim = head_dim * n_kh; // 2048
    const int64_t conv_ch = 2 * key_dim + head_dim * n_vh; // 8192
    const int64_t qkvz_stride = 12288;
    const int64_t ba_stride = 64;
    const int64_t n_conv = 4;
    const int64_t slot_rows = 4;
    const int64_t n_slots = n_t; // rollback snapshots: 0..n_t-1
    const int64_t total_rows = slot_rows * n_slots;
    const float eps = 1e-6f;
    const float scale = 1.0f / sqrtf((float) head_dim);

    std::vector<float> h_qkvz(qkvz_stride * n_t);
    std::vector<float> h_ba(ba_stride * n_t);
    std::vector<float> h_conv_w(n_conv * conv_ch);
    std::vector<float> h_dt(n_vh);
    std::vector<float> h_a(n_vh);
    std::vector<float> h_state((n_conv - 1) * conv_ch * total_rows);
    fill_rand(h_qkvz, 101 + n_t, 0.5f);
    fill_rand(h_ba, 202 + n_t, 0.5f);
    fill_rand(h_conv_w, 303 + n_t, 0.3f);
    fill_rand(h_dt, 404 + n_t, 0.5f);
    fill_rand(h_a, 505 + n_t, -0.5f);
    fill_rand(h_state, 606 + n_t, 0.4f);

    const int32_t src_row = 1;
    const int32_t dst_row = 2;

    auto run_one = [&](bool fused, std::vector<float> & out_q, std::vector<float> & out_k, std::vector<float> & out_v,
                       std::vector<float> & out_b, std::vector<float> & out_g, std::vector<float> & out_state) -> bool {
        ggml_context * ctx = ggml_init({ 64 * 1024 * 1024, nullptr, true });
        ggml_tensor * t_qkvz   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, qkvz_stride, n_t);
        ggml_tensor * t_ba     = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ba_stride, n_t);
        ggml_tensor * t_cw     = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_conv, conv_ch);
        ggml_tensor * t_dt     = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n_vh);
        ggml_tensor * t_a      = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n_vh);
        ggml_tensor * t_state  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, (n_conv - 1) * conv_ch, total_rows);
        ggml_tensor * t_scopy  = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 1);

        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, rocm);
        ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        ggml_backend_tensor_set(t_qkvz,  h_qkvz.data(),   0, ggml_nbytes(t_qkvz));
        ggml_backend_tensor_set(t_ba,    h_ba.data(),     0, ggml_nbytes(t_ba));
        ggml_backend_tensor_set(t_cw,    h_conv_w.data(), 0, ggml_nbytes(t_cw));
        ggml_backend_tensor_set(t_dt,    h_dt.data(),     0, ggml_nbytes(t_dt));
        ggml_backend_tensor_set(t_a,     h_a.data(),      0, ggml_nbytes(t_a));
        ggml_backend_tensor_set(t_state, h_state.data(),  0, ggml_nbytes(t_state));
        ggml_backend_tensor_set(t_scopy, &src_row,        0, sizeof(src_row));

        ggml_context * gctx = ggml_init({ 64 * 1024 * 1024, nullptr, true });
        ggml_cgraph * gf = ggml_new_graph(gctx);

        const size_t fs = sizeof(float);
        ggml_tensor * qkv   = ggml_view_3d(gctx, t_qkvz, conv_ch, n_t, 1, t_qkvz->nb[1], t_qkvz->nb[1] * n_t, 0);
        ggml_tensor * beta  = ggml_view_4d(gctx, t_ba, 1, n_vh, n_t, 1, fs, t_ba->nb[1], t_ba->nb[1] * n_t, 0);
        ggml_tensor * alpha = ggml_view_3d(gctx, t_ba, n_vh, n_t, 1, t_ba->nb[1], t_ba->nb[1] * n_t, n_vh * fs);

        ggml_tensor * oq = nullptr, * ok = nullptr, * ov = nullptr, * ob = nullptr, * og = nullptr;
        if (fused) {
            ggml_tensor * cell = ggml_view_2d(gctx, t_state, t_state->ne[0], 1, t_state->nb[1], dst_row * t_state->nb[1]);
            ggml_tensor * prep = ggml_q35moe_try_prepn(gctx, qkv, beta, alpha, t_cw, t_dt, t_a,
                    t_state, t_scopy, cell, 2 * key_dim, eps / (float) head_dim, scale, slot_rows);
            if (!prep) {
                fprintf(stderr, "FAIL strided_prepn(T=%d): try_prepn returned nullptr\n", n_t);
                ggml_free(gctx);
                ggml_backend_buffer_free(buf);
                ggml_free(ctx);
                return false;
            }
            const size_t nb_t = conv_ch * fs;
            const size_t nb_h = n_vh * fs;
            oq = ggml_cont(gctx, ggml_view_4d(gctx, prep, head_dim, n_kh, n_t, 1, head_dim * fs, nb_t, nb_t * n_t, 0));
            ok = ggml_cont(gctx, ggml_view_4d(gctx, prep, head_dim, n_kh, n_t, 1, head_dim * fs, nb_t, nb_t * n_t, key_dim * fs));
            ov = ggml_cont(gctx, ggml_view_4d(gctx, prep, head_dim, n_vh, n_t, 1, head_dim * fs, nb_t, nb_t * n_t, 2 * key_dim * fs));
            ob = ggml_cont(gctx, ggml_view_4d(gctx, prep, 1, n_vh, n_t, 1, fs, nb_h, nb_h * n_t, nb_t * n_t));
            og = ggml_cont(gctx, ggml_view_4d(gctx, prep, 1, n_vh, n_t, 1, fs, nb_h, nb_h * n_t, nb_t * n_t + nb_h * n_t));
        } else {
            ggml_tensor * b_sig = ggml_sigmoid(gctx, beta);
            ggml_tensor * a_sp  = ggml_softplus(gctx, ggml_add(gctx, alpha, t_dt));
            ggml_tensor * g_raw = ggml_reshape_4d(gctx, ggml_mul(gctx, a_sp, t_a), 1, n_vh, n_t, 1);

            ggml_tensor * st_row = ggml_get_rows(gctx, t_state, t_scopy);
            ggml_tensor * st3    = ggml_reshape_3d(gctx, st_row, n_conv - 1, conv_ch, 1);
            ggml_tensor * cinp   = ggml_concat(gctx, st3, ggml_transpose(gctx, qkv), 0);
            for (int slot = 0; slot < n_slots; ++slot) {
                const int64_t col0 = (n_t - slot);
                ggml_tensor * slice = ggml_view_3d(gctx, cinp, n_conv - 1, conv_ch, 1, cinp->nb[1], cinp->nb[2], col0 * fs);
                ggml_tensor * dst_c = ggml_view_2d(gctx, t_state, (n_conv - 1) * conv_ch, 1, t_state->nb[1],
                        (slot * slot_rows + dst_row) * t_state->nb[1]);
                ggml_build_forward_expand(gf, ggml_cpy(gctx, slice, dst_c));
            }
            ggml_tensor * cout = ggml_silu(gctx, ggml_ssm_conv(gctx, cinp, t_cw));
            const size_t nb1 = conv_ch * fs;
            ggml_tensor * qv = ggml_view_4d(gctx, cout, head_dim, n_kh, n_t, 1, head_dim * fs, nb1, nb1 * n_t, 0);
            ggml_tensor * kv = ggml_view_4d(gctx, cout, head_dim, n_kh, n_t, 1, head_dim * fs, nb1, nb1 * n_t, key_dim * fs);
            ggml_tensor * vv = ggml_view_4d(gctx, cout, head_dim, n_vh, n_t, 1, head_dim * fs, nb1, nb1 * n_t, 2 * key_dim * fs);
            qv = ggml_scale(gctx, ggml_rms_norm(gctx, qv, eps / (float) head_dim), scale);
            kv = ggml_scale(gctx, ggml_rms_norm(gctx, kv, eps / (float) head_dim), scale);
            oq = ggml_cont(gctx, qv);
            ok = ggml_cont(gctx, kv);
            ov = ggml_cont(gctx, vv);
            ob = ggml_cont(gctx, b_sig);
            og = ggml_cont(gctx, g_raw);
        }
        ggml_build_forward_expand(gf, oq);
        ggml_build_forward_expand(gf, ok);
        ggml_build_forward_expand(gf, ov);
        ggml_build_forward_expand(gf, ob);
        ggml_build_forward_expand(gf, og);

        ggml_gallocr_t ga = ggml_gallocr_new(ggml_backend_get_default_buffer_type(rocm));
        ggml_gallocr_alloc_graph(ga, gf);
        ggml_backend_graph_compute(rocm, gf);

        auto fetch = [&](ggml_tensor * t, std::vector<float> & dst) {
            dst.resize(ggml_nelements(t));
            ggml_backend_tensor_get(t, dst.data(), 0, ggml_nbytes(t));
        };
        fetch(oq, out_q);
        fetch(ok, out_k);
        fetch(ov, out_v);
        fetch(ob, out_b);
        fetch(og, out_g);
        fetch(t_state, out_state);

        ggml_gallocr_free(ga);
        ggml_free(gctx);
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
        return true;
    };

    std::vector<float> fq, fk, fv, fb, fg, fs_st, rq, rk, rv, rb, rg, rs_st;
    if (!run_one(true, fq, fk, fv, fb, fg, fs_st)) return false;
    if (!run_one(false, rq, rk, rv, rb, rg, rs_st)) return false;

    char tag[64];
    bool ok = true;
    snprintf(tag, sizeof(tag), "prepn(T=%d).q", n_t);     ok &= bit_exact(tag, fq, rq);
    snprintf(tag, sizeof(tag), "prepn(T=%d).k", n_t);     ok &= bit_exact(tag, fk, rk);
    snprintf(tag, sizeof(tag), "prepn(T=%d).v", n_t);     ok &= bit_exact(tag, fv, rv);
    snprintf(tag, sizeof(tag), "prepn(T=%d).beta", n_t);  ok &= bit_exact(tag, fb, rb);
    snprintf(tag, sizeof(tag), "prepn(T=%d).gate", n_t);  ok &= bit_exact(tag, fg, rg);
    snprintf(tag, sizeof(tag), "prepn(T=%d).state", n_t); ok &= bit_exact(tag, fs_st, rs_st);
    if (ok) printf("PASS strided prepn T=%d bit-exact\n", n_t);
    return ok;
}

// Test 2 & 3: post1/postn with use_sigmoid=true + strided z, plus decq8 into Q8_0 ssm_out
static bool test_sigmoid_post_and_decq8(ggml_backend_t rocm, int n_t) {
    const int64_t head_dim = 128;
    const int64_t n_vh = 32;
    const int64_t d_inner = head_dim * n_vh; // 4096
    const int64_t qkvz_stride = 12288;
    const int64_t n_out = 2048;
    const float eps = 1e-6f;

    std::vector<float> h_out(d_inner * n_t);
    std::vector<float> h_w(head_dim);
    std::vector<float> h_qkvz(qkvz_stride * n_t);
    std::vector<float> h_mm_f32(d_inner * n_out);
    fill_rand(h_out, 701 + n_t, 0.8f);
    fill_rand(h_w, 702 + n_t, 1.0f);
    fill_rand(h_qkvz, 703 + n_t, 0.7f);
    fill_rand(h_mm_f32, 704 + n_t, 0.2f);

    std::vector<uint8_t> h_mm_q8(ggml_row_size(GGML_TYPE_Q8_0, d_inner) * n_out);
    ggml_quantize_chunk(GGML_TYPE_Q8_0, h_mm_f32.data(), h_mm_q8.data(), 0, n_out, d_inner, nullptr);

    auto run_one = [&](bool fused, bool with_decq8, std::vector<float> & y_norm, std::vector<float> & y_mm) -> bool {
        ggml_context * ctx = ggml_init({ 64 * 1024 * 1024, nullptr, true });
        ggml_tensor * t_out  = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, head_dim, n_vh, n_t, 1);
        ggml_tensor * t_w    = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, head_dim);
        ggml_tensor * t_qkvz = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, qkvz_stride, n_t);
        ggml_tensor * t_mm   = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, d_inner, n_out);
        ggml_set_name(t_mm, "blk.0.ssm_out.weight");

        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, rocm);
        ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        ggml_backend_tensor_set(t_out,  h_out.data(),  0, ggml_nbytes(t_out));
        ggml_backend_tensor_set(t_w,    h_w.data(),    0, ggml_nbytes(t_w));
        ggml_backend_tensor_set(t_qkvz, h_qkvz.data(), 0, ggml_nbytes(t_qkvz));
        ggml_backend_tensor_set(t_mm,   h_mm_q8.data(),0, ggml_nbytes(t_mm));

        ggml_context * gctx = ggml_init({ 64 * 1024 * 1024, nullptr, true });
        ggml_cgraph * gf = ggml_new_graph(gctx);

        const size_t fs = sizeof(float);
        ggml_tensor * z2d = ggml_view_2d(gctx, t_qkvz, d_inner, n_t, t_qkvz->nb[1], 8192 * fs);
        ggml_tensor * z4d = ggml_view_4d(gctx, z2d, head_dim, n_vh, n_t, 1, head_dim * fs, z2d->nb[1], z2d->nb[1] * n_t, 0);

        ggml_tensor * normed = nullptr;
        if (fused) {
            normed = ggml_qwen35_try_post1_ex(gctx, t_out, t_w, z4d, eps, true);
            if (!normed) {
                fprintf(stderr, "FAIL sigmoid_post(T=%d): try_post1_ex returned nullptr\n", n_t);
                ggml_free(gctx);
                ggml_backend_buffer_free(buf);
                ggml_free(ctx);
                return false;
            }
            if (with_decq8) {
                ggml_q35moe_fuse_mark_entry(normed, GGML_KPERF_QWEN35MOE_DECQ8);
            }
        } else {
            ggml_tensor * rn = ggml_mul(gctx, ggml_rms_norm(gctx, t_out, eps), t_w);
            normed = ggml_mul(gctx, rn, ggml_sigmoid(gctx, z4d));
        }

        ggml_tensor * flat = ggml_reshape_2d(gctx, normed, d_inner, n_t);
        ggml_tensor * mm   = ggml_mul_mat(gctx, t_mm, flat);
        ggml_build_forward_expand(gf, normed);
        ggml_build_forward_expand(gf, mm);

        ggml_gallocr_t ga = ggml_gallocr_new(ggml_backend_get_default_buffer_type(rocm));
        ggml_gallocr_alloc_graph(ga, gf);
        ggml_backend_graph_compute(rocm, gf);

        y_norm.resize(ggml_nelements(normed));
        y_mm.resize(ggml_nelements(mm));
        ggml_backend_tensor_get(normed, y_norm.data(), 0, ggml_nbytes(normed));
        ggml_backend_tensor_get(mm,     y_mm.data(),   0, ggml_nbytes(mm));

        ggml_gallocr_free(ga);
        ggml_free(gctx);
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
        return true;
    };

    std::vector<float> rn, rm, fn, fm, dn, dm;
    if (!run_one(false, false, rn, rm)) return false;
    if (!run_one(true,  false, fn, fm)) return false;
    if (!run_one(true,  true,  dn, dm)) return false;

    char tag[64];
    bool ok = true;
    snprintf(tag, sizeof(tag), "post_sig(T=%d).norm", n_t);       ok &= bit_exact(tag, fn, rn);
    snprintf(tag, sizeof(tag), "post_sig(T=%d).mm", n_t);         ok &= bit_exact(tag, fm, rm);
    snprintf(tag, sizeof(tag), "post_sig_decq8(T=%d).norm", n_t); ok &= bit_exact(tag, dn, rn);
    snprintf(tag, sizeof(tag), "post_sig_decq8(T=%d).mm", n_t);   ok &= bit_exact(tag, dm, rm);
    if (ok) printf("PASS sigmoid post + decq8 T=%d bit-exact\n", n_t);
    return ok;
}

// Test 4: pfq8 gnorm with GGML_UNARY_OP_SIGMOID + strided z (T=64, 128)
static bool test_pfq8_sigmoid_gnorm(ggml_backend_t rocm, int n_t) {
    const int64_t head_dim = 128;
    const int64_t n_vh = 32;
    const int64_t d_inner = head_dim * n_vh; // 4096
    const int64_t qkvz_stride = 12288;
    const int64_t n_out = 2048;
    const float eps = 1e-6f;

    std::vector<float> h_out(d_inner * n_t);
    std::vector<float> h_w(head_dim);
    std::vector<float> h_qkvz(qkvz_stride * n_t);
    std::vector<float> h_mm_f32(d_inner * n_out);
    fill_rand(h_out, 801 + n_t, 0.8f);
    fill_rand(h_w, 802 + n_t, 1.0f);
    fill_rand(h_qkvz, 803 + n_t, 0.7f);
    fill_rand(h_mm_f32, 804 + n_t, 0.2f);

    std::vector<uint8_t> h_mm_q8(ggml_row_size(GGML_TYPE_Q8_0, d_inner) * n_out);
    ggml_quantize_chunk(GGML_TYPE_Q8_0, h_mm_f32.data(), h_mm_q8.data(), 0, n_out, d_inner, nullptr);

    auto run_one = [&](bool mark, std::vector<float> & y_mm) -> bool {
        ggml_context * ctx = ggml_init({ 64 * 1024 * 1024, nullptr, true });
        ggml_tensor * t_out  = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, head_dim, n_vh, n_t, 1);
        ggml_tensor * t_w    = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, head_dim);
        ggml_tensor * t_qkvz = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, qkvz_stride, n_t);
        ggml_tensor * t_mm   = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, d_inner, n_out);
        ggml_set_name(t_mm, "blk.0.ssm_out.weight");

        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, rocm);
        ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        ggml_backend_tensor_set(t_out,  h_out.data(),  0, ggml_nbytes(t_out));
        ggml_backend_tensor_set(t_w,    h_w.data(),    0, ggml_nbytes(t_w));
        ggml_backend_tensor_set(t_qkvz, h_qkvz.data(), 0, ggml_nbytes(t_qkvz));
        ggml_backend_tensor_set(t_mm,   h_mm_q8.data(),0, ggml_nbytes(t_mm));

        ggml_context * gctx = ggml_init({ 64 * 1024 * 1024, nullptr, true });
        ggml_cgraph * gf = ggml_new_graph(gctx);

        const size_t fs = sizeof(float);
        ggml_tensor * z2d = ggml_view_2d(gctx, t_qkvz, d_inner, n_t, t_qkvz->nb[1], 8192 * fs);
        ggml_tensor * z4d = ggml_view_4d(gctx, z2d, head_dim, n_vh, n_t, 1, head_dim * fs, z2d->nb[1], z2d->nb[1] * n_t, 0);

        ggml_tensor * rn     = ggml_mul(gctx, ggml_rms_norm(gctx, t_out, eps), t_w);
        ggml_tensor * normed = ggml_mul(gctx, rn, ggml_sigmoid(gctx, z4d));
        if (mark) {
            ggml_q35moe_fuse_mark(normed);
        }
        ggml_tensor * flat = ggml_reshape_2d(gctx, normed, d_inner, n_t);
        ggml_tensor * mm   = ggml_mul_mat(gctx, t_mm, flat);
        ggml_build_forward_expand(gf, mm);

        ggml_gallocr_t ga = ggml_gallocr_new(ggml_backend_get_default_buffer_type(rocm));
        ggml_gallocr_alloc_graph(ga, gf);
        ggml_backend_graph_compute(rocm, gf);

        y_mm.resize(ggml_nelements(mm));
        ggml_backend_tensor_get(mm, y_mm.data(), 0, ggml_nbytes(mm));

        ggml_gallocr_free(ga);
        ggml_free(gctx);
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
        return true;
    };

    std::vector<float> ref, marked;
    if (!run_one(false, ref)) return false;
    if (!run_one(true,  marked)) return false;

    char tag[64];
    snprintf(tag, sizeof(tag), "pfq8_sig_gnorm(T=%d).mm", n_t);
    bool ok = bit_exact(tag, marked, ref);
    if (ok) printf("PASS pfq8 sigmoid gnorm (strided z) T=%d bit-exact\n", n_t);
    return ok;
}

// Test 5: mvshare (T=1) and mvsharen (T=4) on Qwen4 merged GDN weights [2048, 12288] + [2048, 64] Q8_0.
static bool test_qwen4_mvshare(ggml_backend_t rocm, int n_t) {
    const int64_t k = 2048;
    const int64_t n0 = 12288;
    const int64_t n1 = 64;
    std::vector<float> h_x(k * n_t), h_w0f(k * n0), h_w1f(k * n1);
    fill_rand(h_x,   901 + n_t, 0.5f);
    fill_rand(h_w0f, 902 + n_t, 0.15f);
    fill_rand(h_w1f, 903 + n_t, 0.15f);
    std::vector<uint8_t> h_w0q(ggml_row_size(GGML_TYPE_Q8_0, k) * n0);
    std::vector<uint8_t> h_w1q(ggml_row_size(GGML_TYPE_Q8_0, k) * n1);
    ggml_quantize_chunk(GGML_TYPE_Q8_0, h_w0f.data(), h_w0q.data(), 0, n0, k, nullptr);
    ggml_quantize_chunk(GGML_TYPE_Q8_0, h_w1f.data(), h_w1q.data(), 0, n1, k, nullptr);

    auto run_one = [&](bool fused, std::vector<float> & y0, std::vector<float> & y1) -> bool {
        ggml_context * ctx = ggml_init({ 64 * 1024 * 1024, nullptr, true });
        ggml_tensor * tx  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32,  k, n_t);
        ggml_tensor * tw0 = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, k, n0);
        ggml_tensor * tw1 = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, k, n1);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, rocm);
        ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        ggml_backend_tensor_set(tx,  h_x.data(),   0, ggml_nbytes(tx));
        ggml_backend_tensor_set(tw0, h_w0q.data(), 0, ggml_nbytes(tw0));
        ggml_backend_tensor_set(tw1, h_w1q.data(), 0, ggml_nbytes(tw1));

        ggml_context * gctx = ggml_init({ 64 * 1024 * 1024, nullptr, true });
        ggml_cgraph * gf = ggml_new_graph(gctx);
        ggml_tensor * o0 = nullptr;
        ggml_tensor * o1 = nullptr;
        if (fused) {
            ggml_tensor * ws[2] = { tw0, tw1 };
            ggml_tensor * sh = (n_t == 1)
                ? ggml_qwen35_try_mvshare(gctx, ws, 2, tx)
                : ggml_q35moe_try_mvsharen(gctx, ws, 2, tx);
            if (!sh) {
                fprintf(stderr, "FAIL qwen4_mvshare(T=%d): try returned nullptr\n", n_t);
                ggml_free(gctx); ggml_backend_buffer_free(buf); ggml_free(ctx);
                return false;
            }
            o0 = ggml_view_2d(gctx, sh, n0, n_t, n0 * sizeof(float), 0);
            o1 = ggml_view_2d(gctx, sh, n1, n_t, n1 * sizeof(float), n0 * n_t * sizeof(float));
        } else {
            o0 = ggml_mul_mat(gctx, tw0, tx);
            o1 = ggml_mul_mat(gctx, tw1, tx);
        }
        ggml_build_forward_expand(gf, o0);
        ggml_build_forward_expand(gf, o1);

        ggml_gallocr_t ga = ggml_gallocr_new(ggml_backend_get_default_buffer_type(rocm));
        ggml_gallocr_alloc_graph(ga, gf);
        ggml_backend_graph_compute(rocm, gf);

        y0.resize(n0 * n_t);
        y1.resize(n1 * n_t);
        ggml_backend_tensor_get(o0, y0.data(), 0, n0 * n_t * sizeof(float));
        ggml_backend_tensor_get(o1, y1.data(), 0, n1 * n_t * sizeof(float));

        ggml_gallocr_free(ga);
        ggml_free(gctx);
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
        return true;
    };

    std::vector<float> r0, r1, f0, f1;
    if (!run_one(false, r0, r1)) return false;
    if (!run_one(true,  f0, f1)) return false;
    char t0[64], t1[64];
    snprintf(t0, sizeof(t0), "qwen4_mvshare(T=%d).qkvz", n_t);
    snprintf(t1, sizeof(t1), "qwen4_mvshare(T=%d).ba",   n_t);
    bool ok = bit_exact(t0, f0, r0) & bit_exact(t1, f1, r1);
    if (ok) printf("PASS qwen4 mvshare%s [2048,12288]+[2048,64] T=%d bit-exact\n", n_t == 1 ? "" : "n", n_t);
    return ok;
}

int main(int argc, char ** argv) {
    // line-buffered: each line is one write, so it stays whole in a log that also takes stderr
    setvbuf(stdout, nullptr, _IOLBF, 0);
    if (argc < 2) {
        fprintf(stderr, "usage: %s ABS_LIBDIR\n", argv[0]);
        return 2;
    }
    ggml_kperf_set_model("qwen4exp");
    ggml_backend_t rocm = open_rocm(argv[1]);
    if (!rocm) return 1;

    bool ok = true;
    for (int t : { 2, 4, 8 }) {
        ok &= test_strided_prepn(rocm, t);
    }
    for (int t : { 1, 2, 4, 8 }) {
        ok &= test_sigmoid_post_and_decq8(rocm, t);
    }
    for (int t : { 64, 128 }) {
        ok &= test_pfq8_sigmoid_gnorm(rocm, t);
    }
    for (int t : { 1, 4 }) {
        ok &= test_qwen4_mvshare(rocm, t);
    }

    ggml_backend_free(rocm);
    if (!ok) {
        fprintf(stderr, "FAIL hip-qwen4-gdn\n");
        return 1;
    }
    printf("ALL hip-qwen4-gdn CASES PASSED\n");
    return 0;
}
