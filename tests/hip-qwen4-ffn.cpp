// Fixture for the Qwen4-specific MoE extensions:
//   1. qwen35moe.ffn1 (T=1) and qwen35moe.ffnm / ffnm_q32 (T=2,3,4) with res == nullptr (residual-less output for dsv4_hc_post):
//      bit-exact vs stock router + top-k + routed experts + gated shared expert on ROCm0, for both
//      (Q5_K up/gate, Q6_K down, Q8_0 shexp -> ffnm_q32 ON) and (Q5_K all -> blk.40 MTP fallback).
//   2. qwen35moe.ffntail (T=64, 128) without trailing residual ADD (3-node tail: sigmoid, mul, add1):
//      bit-exact vs GGML_KPERF_OFF=qwen35moe.ffntail and trace hit count verified.
// Usage:
//   hip-qwen4-ffn ABS_LIBDIR
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-kperf.h"
#include "ggml-q35moe-ffn.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static int g_ffntail_hits = 0;

static void log_cb(ggml_log_level level, const char * text, void * user_data) {
    (void) level;
    (void) user_data;
    if (text && strstr(text, "Q35MOE_FFNTAIL_HIT")) {
        ++g_ffntail_hits;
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

static ggml_backend_t open_rocm(const char * libdir) {
    ggml_backend_load_all_from_path(libdir);
    ggml_backend_dev_t dev = ggml_backend_dev_by_name("ROCm0");
    if (!dev) {
        fprintf(stderr, "no ROCm0 device in %s\n", libdir);
        return nullptr;
    }
    return ggml_backend_dev_init(dev, nullptr);
}

static void quantize_tensor(ggml_tensor * t, const std::vector<float> & src) {
    const int64_t nrows = ggml_nrows(t);
    const int64_t ncols = t->ne[0];
    std::vector<uint8_t> q(ggml_nbytes(t));
    ggml_quantize_chunk(t->type, src.data(), q.data(), 0, nrows, ncols, nullptr);
    ggml_backend_tensor_set(t, q.data(), 0, q.size());
}

// Test 1: ffn1 (T=1) & ffnm (T=2,3,4) with res == nullptr vs stock graph
static bool test_ffn_no_res(ggml_backend_t rocm, ggml_type t_up, ggml_type t_down, ggml_type t_sh_up, ggml_type t_sh_down, const char * label) {
    const int64_t n_embd   = ggml_q35moe_n_embd;   // 2048
    const int64_t n_ff     = ggml_q35moe_n_ff;     // 512
    const int64_t n_expert = ggml_q35moe_n_expert; // 256
    const int64_t n_used   = ggml_q35moe_n_used;   // 8

    // Allocate one shared set of weights on ROCm0
    ggml_context * wctx = ggml_init({ 16 * 1024 * 1024, nullptr, true });
    ggml_tensor * w_gate_inp       = ggml_new_tensor_2d(wctx, GGML_TYPE_F32, n_embd, n_expert);
    ggml_tensor * w_up_exps        = ggml_new_tensor_3d(wctx, t_up,          n_embd, n_ff, n_expert);
    ggml_tensor * w_gate_exps      = ggml_new_tensor_3d(wctx, t_up,          n_embd, n_ff, n_expert);
    ggml_tensor * w_down_exps      = ggml_new_tensor_3d(wctx, t_down,        n_ff, n_embd, n_expert);
    ggml_tensor * w_gate_inp_shexp = ggml_new_tensor_1d(wctx, GGML_TYPE_F32, n_embd);
    ggml_tensor * w_up_shexp       = ggml_new_tensor_2d(wctx, t_sh_up,       n_embd, n_ff);
    ggml_tensor * w_gate_shexp     = ggml_new_tensor_2d(wctx, t_sh_up,       n_embd, n_ff);
    ggml_tensor * w_down_shexp     = ggml_new_tensor_2d(wctx, t_sh_down,     n_ff, n_embd);

    ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors(wctx, rocm);
    ggml_backend_buffer_set_usage(wbuf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

    auto init_f32 = [](ggml_tensor * t, uint32_t seed, float sc) {
        std::vector<float> v(ggml_nelements(t));
        fill_rand(v, seed, sc);
        ggml_backend_tensor_set(t, v.data(), 0, ggml_nbytes(t));
    };
    auto init_q_rep = [](ggml_tensor * t, uint32_t seed, float sc) {
        // Quantize 8 distinct expert slices and tile across 256 experts to keep fixture startup < 0.5s
        const int64_t ne2 = t->ne[2];
        const int64_t slice_el = t->ne[0] * t->ne[1];
        const size_t  slice_nb = ggml_row_size(t->type, t->ne[0]) * t->ne[1];
        const int64_t uniq = ne2 > 8 ? 8 : ne2;
        std::vector<std::vector<uint8_t>> qs(uniq);
        std::vector<float> f(slice_el);
        for (int64_t e = 0; e < uniq; ++e) {
            fill_rand(f, seed + (uint32_t) e * 97u, sc);
            qs[e].resize(slice_nb);
            ggml_quantize_chunk(t->type, f.data(), qs[e].data(), 0, t->ne[1], t->ne[0], nullptr);
        }
        for (int64_t e = 0; e < ne2; ++e) {
            ggml_backend_tensor_set(t, qs[e % uniq].data(), e * slice_nb, slice_nb);
        }
    };
    init_f32(w_gate_inp, 1001, 0.25f);
    init_f32(w_gate_inp_shexp, 1002, 0.25f);
    init_q_rep(w_up_exps, 1003, 0.2f);
    init_q_rep(w_gate_exps, 1004, 0.2f);
    init_q_rep(w_down_exps, 1005, 0.2f);
    init_q_rep(w_up_shexp, 1006, 0.2f);
    init_q_rep(w_gate_shexp, 1007, 0.2f);
    init_q_rep(w_down_shexp, 1008, 0.2f);

    ggml_tensor * ws[8] = {
        w_gate_inp, w_up_exps, w_gate_exps, w_down_exps,
        w_gate_inp_shexp, w_up_shexp, w_gate_shexp, w_down_shexp,
    };

    bool ok = true;
    for (int n_tok : { 1, 2, 3, 4 }) {
        std::vector<float> hx(n_embd * n_tok);
        fill_rand(hx, 2000 + n_tok * 31, 0.6f);

        auto run_one = [&](bool fused, std::vector<float> & out, bool with_zero_res = false) -> bool {
            ggml_context * gctx = ggml_init({ 32 * 1024 * 1024, nullptr, true });
            ggml_cgraph * gf = ggml_new_graph(gctx);
            ggml_tensor * tx  = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, n_embd, n_tok);
            ggml_tensor * tz  = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, n_embd, n_tok);
            ggml_set_input(tx);
            ggml_set_input(tz);
            ggml_tensor * res_t = nullptr;

            if (fused) {
                res_t = (n_tok == 1)
                    ? ggml_q35moe_try_ffn1(gctx, tx, with_zero_res ? tz : nullptr, ws)
                    : ggml_q35moe_try_ffnm(gctx, tx, with_zero_res ? tz : nullptr, ws);
                if (!res_t) {
                    fprintf(stderr, "FAIL %s(T=%d): try_ffn returned nullptr\n", label, n_tok);
                    ggml_free(gctx);
                    return false;
                }
            } else {
                // Exact stock build_moe_ffn + shared expert (no trailing residual add)
                ggml_tensor * logits = ggml_mul_mat(gctx, w_gate_inp, tx);
                ggml_tensor * probs  = ggml_soft_max(gctx, logits);
                ggml_tensor * sel    = ggml_argsort_top_k(gctx, probs, n_used);
                ggml_tensor * w_sel  = ggml_get_rows(gctx, ggml_reshape_3d(gctx, probs, 1, n_expert, n_tok), sel);
                w_sel = ggml_reshape_2d(gctx, w_sel, n_used, n_tok);
                ggml_tensor * w_sum  = ggml_sum_rows(gctx, w_sel);
                w_sum = ggml_clamp(gctx, w_sum, ggml_q35moe_sum_min, INFINITY);
                w_sel = ggml_div(gctx, w_sel, w_sum);
                w_sel = ggml_reshape_3d(gctx, w_sel, 1, n_used, n_tok);
                ggml_build_forward_expand(gf, w_sel);
                ggml_build_forward_expand(gf, tx);

                ggml_tensor * x3   = ggml_reshape_3d(gctx, tx, n_embd, 1, n_tok);
                ggml_tensor * up   = ggml_mul_mat_id(gctx, w_up_exps,   x3, sel);
                ggml_tensor * gate = ggml_mul_mat_id(gctx, w_gate_exps, x3, sel);
                ggml_tensor * par  = ggml_swiglu_split(gctx, gate, up);
                ggml_tensor * dn   = ggml_mul_mat_id(gctx, w_down_exps, par, sel);
                ggml_tensor * exps = ggml_mul(gctx, dn, w_sel);
                ggml_build_forward_expand(gf, exps);
                ggml_tensor * cur_e[8];
                for (int i = 0; i < n_used; ++i) {
                    cur_e[i] = ggml_view_2d(gctx, exps, n_embd, n_tok, exps->nb[2], i * exps->nb[1]);
                    ggml_build_forward_expand(gf, cur_e[i]);
                }
                ggml_tensor * moe = cur_e[0];
                for (int i = 1; i < n_used; ++i) {
                    moe = ggml_add(gctx, moe, cur_e[i]);
                    ggml_build_forward_expand(gf, moe);
                }

                ggml_tensor * sh_up   = ggml_mul_mat(gctx, w_up_shexp, tx);
                ggml_tensor * sh_gate = ggml_mul_mat(gctx, w_gate_shexp, tx);
                ggml_tensor * sh_par  = ggml_swiglu_split(gctx, sh_gate, sh_up);
                ggml_tensor * sh_dn   = ggml_mul_mat(gctx, w_down_shexp, sh_par);
                ggml_tensor * sh_g    = ggml_sigmoid(gctx, ggml_mul_mat(gctx, w_gate_inp_shexp, tx));
                ggml_tensor * sh_out  = ggml_mul(gctx, sh_dn, sh_g);
                res_t = ggml_add(gctx, moe, sh_out);
            }
            ggml_set_output(res_t);
            ggml_build_forward_expand(gf, res_t);
            ggml_backend_t cpu = ggml_backend_init_by_name("CPU", nullptr);
            ggml_backend_t backends[2] = { rocm, cpu };
            ggml_backend_sched_t sched = ggml_backend_sched_new(backends, nullptr, 2, 256, false, true);
            ggml_backend_sched_alloc_graph(sched, gf);
            ggml_backend_tensor_set(tx, hx.data(), 0, ggml_nbytes(tx));
            if (with_zero_res) {
                std::vector<float> hz(n_embd * n_tok, 0.0f);
                ggml_backend_tensor_set(tz, hz.data(), 0, ggml_nbytes(tz));
            }
            ggml_backend_sched_graph_compute(sched, gf);

            out.resize(ggml_nelements(res_t));
            ggml_backend_tensor_get(res_t, out.data(), 0, ggml_nbytes(res_t));

            ggml_backend_sched_free(sched);
            ggml_backend_free(cpu);
            ggml_free(gctx);
            return true;
        };

        std::vector<float> ref, fused, fused_z;
        if (!run_one(false, ref) || !run_one(true, fused) || !run_one(true, fused_z, true)) {
            ok = false;
            continue;
        }
        char tag[96];
        snprintf(tag, sizeof(tag), "ffn_no_res_vs_z[%s](T=%d)", label, n_tok);
        ok &= bit_exact(tag, fused, fused_z);
        snprintf(tag, sizeof(tag), "ffn_no_res[%s](T=%d)", label, n_tok);
        if (bit_exact(tag, fused, ref)) {
            printf("PASS %s bit-exact\n", tag);
        } else {
            ok = false;
        }
    }

    ggml_backend_buffer_free(wbuf);
    ggml_free(wctx);
    return ok;
}

// Test 2: residual-less 3-node ffntail (T=64, 128) bit-exact vs stock
static bool test_ffntail_no_res(ggml_backend_t rocm, int n_tok) {
    const int64_t n_embd = 2048;
    const int64_t n_used = 8;

    std::vector<float> h_exp(n_embd * n_used * n_tok);
    std::vector<float> h_w(n_used * n_tok);
    std::vector<float> h_sh(n_embd * n_tok);
    std::vector<float> h_g(n_tok);
    fill_rand(h_exp, 3001 + n_tok, 0.5f);
    fill_rand(h_w,   3002 + n_tok, 0.3f);
    fill_rand(h_sh,  3003 + n_tok, 0.5f);
    fill_rand(h_g,   3004 + n_tok, 0.8f);

    // mode: 0 = unmarked stock, 1 = explicit no-res mark (qwen4exp, must fuse), 2 = standard mark without res add (must NOT fuse)
    auto run_one = [&](int mode, std::vector<float> & out) {
        ggml_context * ictx = ggml_init({ 8 * 1024 * 1024, nullptr, true });
        ggml_tensor * t_exp = ggml_new_tensor_3d(ictx, GGML_TYPE_F32, n_embd, n_used, n_tok);
        ggml_tensor * t_w   = ggml_new_tensor_3d(ictx, GGML_TYPE_F32, 1, n_used, n_tok);
        ggml_tensor * t_sh  = ggml_new_tensor_2d(ictx, GGML_TYPE_F32, n_embd, n_tok);
        ggml_tensor * t_g   = ggml_new_tensor_2d(ictx, GGML_TYPE_F32, 1, n_tok);
        ggml_backend_buffer_t ibuf = ggml_backend_alloc_ctx_tensors(ictx, rocm);
        ggml_backend_tensor_set(t_exp, h_exp.data(), 0, ggml_nbytes(t_exp));
        ggml_backend_tensor_set(t_w,   h_w.data(),   0, ggml_nbytes(t_w));
        ggml_backend_tensor_set(t_sh,  h_sh.data(),  0, ggml_nbytes(t_sh));
        ggml_backend_tensor_set(t_g,   h_g.data(),   0, ggml_nbytes(t_g));

        ggml_context * gctx = ggml_init({ 16 * 1024 * 1024, nullptr, true });
        ggml_cgraph * gf = ggml_new_graph(gctx);

        ggml_tensor * exps = ggml_mul(gctx, t_exp, t_w);
        ggml_tensor * cur_e[8];
        for (int i = 0; i < n_used; ++i) {
            cur_e[i] = ggml_view_2d(gctx, exps, n_embd, n_tok, exps->nb[2], i * exps->nb[1]);
        }
        ggml_tensor * moe = cur_e[0];
        for (int i = 1; i < n_used; ++i) {
            moe = ggml_add(gctx, moe, cur_e[i]);
        }
        ggml_build_forward_expand(gf, moe);

        ggml_tensor * sig = ggml_sigmoid(gctx, t_g);
        if (mode == 1) {
            ggml_q35moe_fuse_mark_no_res(sig);
        } else if (mode == 2) {
            ggml_q35moe_fuse_mark(sig);
        }
        ggml_tensor * sh_g = ggml_mul(gctx, t_sh, sig);
        ggml_tensor * add1 = ggml_add(gctx, moe, sh_g);
        ggml_build_forward_expand(gf, add1);

        ggml_gallocr_t ga = ggml_gallocr_new(ggml_backend_get_default_buffer_type(rocm));
        ggml_gallocr_alloc_graph(ga, gf);
        ggml_backend_graph_compute(rocm, gf);

        out.resize(ggml_nelements(add1));
        ggml_backend_tensor_get(add1, out.data(), 0, ggml_nbytes(add1));

        ggml_gallocr_free(ga);
        ggml_free(gctx);
        ggml_backend_buffer_free(ibuf);
        ggml_free(ictx);
    };

    std::vector<float> ref, fused, guard_std;
    g_ffntail_hits = 0;
    run_one(0, ref);
    const int h0 = g_ffntail_hits;
    g_ffntail_hits = 0;
    run_one(1, fused);
    const int h1 = g_ffntail_hits;
    g_ffntail_hits = 0;
    run_one(2, guard_std);
    const int h2 = g_ffntail_hits;
    char tag[64];
    snprintf(tag, sizeof(tag), "ffntail_no_res(T=%d)", n_tok);
    bool ok = (h0 == 0 && h1 == 1 && h2 == 0) &&
              bit_exact(tag, fused, ref) && bit_exact("ffntail_std_mark_guard", guard_std, ref);
    if (!ok) {
        fprintf(stderr, "FAIL %s: hits h0=%d h1=%d h2=%d (want 0, 1, 0)\n", tag, h0, h1, h2);
    } else {
        printf("PASS %s bit-exact (hits: unmarked=%d no_res_mark=%d std_mark_guard=%d)\n", tag, h0, h1, h2);
    }
    return ok;
}

int main(int argc, char ** argv) {
    // line-buffered: each line is one write, so it stays whole in a log that also takes stderr
    setvbuf(stdout, nullptr, _IOLBF, 0);
    if (argc < 2) {
        fprintf(stderr, "usage: %s ABS_LIBDIR\n", argv[0]);
        return 2;
    }
    setenv("GGML_KPERF_TRACE", "qwen35moe.ffntail", 1);
    ggml_log_set(log_cb, nullptr);
    ggml_kperf_set_model("qwen4exp");
    ggml_backend_t rocm = open_rocm(argv[1]);
    if (!rocm) return 1;

    bool ok = true;
    ok &= test_ffn_no_res(rocm, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, "trunk_Q5K_Q6K_Q8_0");
    ok &= test_ffn_no_res(rocm, GGML_TYPE_Q4_K, GGML_TYPE_Q4_K, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, "trunk_Q4K_Q4K_Q8_0");
    ok &= test_ffn_no_res(rocm, GGML_TYPE_Q5_K, GGML_TYPE_Q5_K, GGML_TYPE_Q5_K, GGML_TYPE_Q5_K, "mtp_blk40_Q5K");
    for (int t : { 64, 128 }) {
        ok &= test_ffntail_no_res(rocm, t);
    }

    ggml_backend_free(rocm);
    if (!ok) {
        fprintf(stderr, "FAIL hip-qwen4-ffn\n");
        return 1;
    }
    printf("ALL hip-qwen4-ffn CASES PASSED\n");
    return 0;
}
