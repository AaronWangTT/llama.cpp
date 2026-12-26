// With --dense after ABS_LIBDIR: compare the dense output, whole state cache and raw convolution history against
// the ordinary graph, including a continuation that reads both updated states. --dense-guard is host-only.
// Fixture for qwen35moe.gdnpf_sync and qwen35.gdnpf_sync (ggml/src/ggml-cuda/q35moe-gdnpf.cuh): the delta net node of a prompt batch with the mark of the qwen35moe or qwen35 graph against the node without the mark (the stock kernel of one slot). The attention output and the state must have the same bits.
// Cases: token counts around the barrier period (128) and its multiples, odd counts, batches below the 512 tokens that the kernel needs, 1 to 8 sequences, q and k as tensors and as views of the conv output, the state as the tail of the node and through the copy into a state cache, gates at and below the range limit of expf, and head counts that the order map does not take (these must run the kernel of before).
// The fixture sets GGML_KPERF_TRACE and counts the Q35MOE_GDNPF_SYNC_HIT and QWEN35_GDNPF_SYNC_HIT lines apart: one line with the prefix of its model per marked node that the kernel takes while its entry is on, none else. "hash" covers all results; it must be the same in all runs.
// qwen35moe.gdnpf_lds (inside qwen35moe.gdnpf_sync, qwen35moe marks only) prints Q35MOE_GDNPF_LDS_HIT: one line per sync launch of a qwen35moe node whose q, k and v rows allow float4 loads; the cases with a pad of the conv row that is not a multiple of 4 floats must keep the kernel of before.
// qwen35moe.gdnpf_lds4 (inside qwen35moe.gdnpf_lds) prints Q35MOE_GDNPF_LDS4_HIT in addition to the Q35MOE_GDNPF_LDS_HIT line of the launch.
// q35moe_gdnpf_sync writes its fused multiply-adds out, q35moe_gdnpf and the stock kernel leave them to the compiler: this fixture is the check that the three agree. Run it for every release build and after a change of the compiler: with the entries on, with both off, and with each one off alone (the other model must keep its launches).
//   q35moe-hip-gdnpf ABS_LIBDIR
//   GGML_KPERF_OFF=qwen35moe.gdnpf_sync,qwen35.gdnpf_sync q35moe-hip-gdnpf ABS_LIBDIR
//   GGML_KPERF_OFF=qwen35moe.gdnpf_sync q35moe-hip-gdnpf ABS_LIBDIR
//   GGML_KPERF_OFF=qwen35.gdnpf_sync q35moe-hip-gdnpf ABS_LIBDIR
//   GGML_KPERF_OFF=qwen35moe.gdnpf_lds q35moe-hip-gdnpf ABS_LIBDIR
//   GGML_KPERF_OFF=qwen35moe.gdnpf_lds4 q35moe-hip-gdnpf ABS_LIBDIR
//   GGML_KPERF_OFF=qwen35moe.gdnpf_conv q35moe-hip-gdnpf ABS_LIBDIR
// qwen35moe.gdnpf_conv (second part): the op of ggml_q35moe_try_gdnpf_conv (conv, SiLU and L2 norms in the staging of the delta net kernel)
// against the graph of the model without it, the convl2 op and the delta net node with the qwen35moe mark, from the qkv rows of qkvz rows
// (stride 3 x 4096 floats), the conv state and the weights; one Q35MOE_GDNPF_CONV_HIT line per op that the kernel takes. Below 512 tokens
// and for head counts outside the order map the backend must refuse the op. One small case also runs the op on the CPU backend (the
// reference of the op, close to the device result, not bit-exact). The state goes to the tail of the op, or through the cpy into a row of a
// state cache that the backend fuses into the op (ggml_cuda_try_gdnpf_conv_cache_fusion, the graph of the model: one
// Q35MOE_GDNPF_CONV_HIT line with state=cache), also in place (the old state read from the row that the new one goes to). A cur view
// that is not 16-byte aligned must be refused.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-kperf.h"
#include "ggml-qwen35-convpf.h"
#include "ggml-qwen35-decode.h"
#include "ggml-cuda/qwen4-gdn-ring.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <random>
#include <vector>

constexpr int S       = ggml_qwen35_head_dim;
constexpr int N_CELLS = 3;

static void check(bool ok, const char * what) {
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", what); std::printf("FAIL: %s\n", what); std::exit(1); }
}

// launches of the kernel by the prefix of the trace line: Q35MOE, QWEN35
static int sync_hits[2] = { 0, 0 };
static int lds_hits     = 0;
static int lds4_hits    = 0;
static int dense_lds4   = 0;
static int dense_conv   = 0;
static int dense_cache  = 0;
static int conv_hits    = 0;
static int conv_cache   = 0; // conv hits with state=cache (the cpy into the cache fused into the op)

static void log_callback(enum ggml_log_level, const char * text, void *) {
    if (std::strstr(text, "Q35MOE_GDNPF_LDS_HIT")) {
        lds_hits++;
    } else if (std::strstr(text, "Q35MOE_GDNPF_LDS4_HIT")) {
        lds4_hits++;
    } else if (std::strstr(text, "QWEN35_GDNPF_LDS4_HIT")) {
        dense_lds4++;
    } else if (std::strstr(text, "QWEN35_GDNPF_CONV_HIT")) {
        dense_conv++;
        dense_cache += std::strstr(text, "state=cache") != nullptr;
    } else if (std::strstr(text, "Q35MOE_GDNPF_CONV_HIT")) {
        conv_hits++;
        conv_cache += std::strstr(text, "state=cache") != nullptr;
    } else if (std::strstr(text, "Q35MOE_GDNPF_SYNC_HIT")) {
        sync_hits[0]++;
    } else if (std::strstr(text, "QWEN35_GDNPF_SYNC_HIT")) {
        sync_hits[1]++;
    } else if (!std::strstr(text, "_GDNPF_ORDER_HIT") && !std::strstr(text, "QWEN35_GDNPF_HIT")) {
        std::fputs(text, stderr);
    }
}

static uint64_t fnv(uint64_t h, const std::vector<float> & v) {
    const unsigned char * p = (const unsigned char *) v.data();
    for (size_t i = 0; i < v.size()*sizeof(float); ++i) { h = (h ^ p[i]) * 1099511628211ull; }
    return h;
}

struct tcase {
    int  h_k, h;      // q/k heads and value heads
    int  n_t, n_seqs; // tokens per sequence, sequences
    int  cell;        // state cache row of the first sequence, -1: no cache, the state is read from the tail of the node
    bool qk_view;     // q and k are views of the conv output (row stride C)
    int  pad = 0;     // floats after each conv row (row stride C + pad)
};

struct inputs {
    std::vector<float> qk, conv, gb, s0, s_all;
};

// The delta net of a prompt batch as build_recurrent_attn() builds it for one slot. model: 0 the stock node, else the node
// gets the mark of that graph. Returns the attention output followed by the state (the whole cache, or the tail of the node)
static std::vector<float> run_gdn(ggml_backend_t be, const tcase & tc, const int32_t model, const inputs & in) {
    const size_t  fs  = sizeof(float);
    const int     KEY = S*tc.h_k, VAL = S*tc.h, C = 2*KEY + VAL + tc.pad;
    const int64_t D_S = (int64_t) S*S*tc.h;
    ggml_context * c  = ggml_init({64*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true});
    ggml_cgraph *  gf = ggml_new_graph(c);
    ggml_tensor * cv = ggml_new_tensor_3d(c, GGML_TYPE_F32, C, tc.n_t, tc.n_seqs); ggml_set_input(cv);
    ggml_tensor * q  = tc.qk_view ? ggml_view_4d(c, cv, S, tc.h_k, tc.n_t, tc.n_seqs, S*fs, C*fs, C*fs*tc.n_t, 0) :
        ggml_new_tensor_4d(c, GGML_TYPE_F32, S, tc.h_k, tc.n_t, tc.n_seqs);
    ggml_tensor * k  = tc.qk_view ? ggml_view_4d(c, cv, S, tc.h_k, tc.n_t, tc.n_seqs, S*fs, C*fs, C*fs*tc.n_t, KEY*fs) :
        ggml_new_tensor_4d(c, GGML_TYPE_F32, S, tc.h_k, tc.n_t, tc.n_seqs);
    if (!tc.qk_view) {
        ggml_set_input(q);
        ggml_set_input(k);
    }
    ggml_tensor * g   = ggml_new_tensor_4d(c, GGML_TYPE_F32, 1, tc.h, tc.n_t, tc.n_seqs); ggml_set_input(g);
    ggml_tensor * b   = ggml_new_tensor_4d(c, GGML_TYPE_F32, 1, tc.h, tc.n_t, tc.n_seqs); ggml_set_input(b);
    ggml_tensor * s   = ggml_new_tensor_4d(c, GGML_TYPE_F32, S, S, tc.h, tc.n_seqs);      ggml_set_input(s);
    ggml_tensor * st  = ggml_new_tensor_2d(c, GGML_TYPE_F32, D_S, N_CELLS + 3);           ggml_set_input(st);
    ggml_tensor * v   = ggml_view_4d(c, cv, S, tc.h, tc.n_t, tc.n_seqs, S*fs, C*fs, C*fs*tc.n_t, 2*KEY*fs);
    ggml_tensor * gdn = ggml_gated_delta_net_ext(c, q, k, v, g, b, s, nullptr, nullptr, nullptr, nullptr, false);
    if (model == ggml_gdnpf_model_qwen35) {
        ggml_qwen35_gdnpf_mark(gdn);
    } else if (model == ggml_gdnpf_model_qwen35moe) {
        ggml_q35moe_gdnpf_mark(gdn);
    }
    ggml_tensor * tail = ggml_view_3d(c, gdn, D_S, tc.n_seqs, 1, D_S*fs, D_S*fs*tc.n_seqs, (size_t) VAL*tc.n_t*tc.n_seqs*fs);
    ggml_tensor * keep;
    if (tc.cell >= 0) {
        keep = ggml_cpy(c, tail, ggml_view_2d(c, st, D_S, tc.n_seqs, st->nb[1], tc.cell*st->nb[1]));
    } else {
        keep = ggml_cont(c, tail);
        ggml_set_output(keep);
    }
    ggml_build_forward_expand(gf, keep);
    ggml_tensor * out = ggml_cont(c, ggml_view_4d(c, gdn, S, tc.h, tc.n_t, tc.n_seqs, S*fs, VAL*fs, VAL*fs*tc.n_t, 0));
    ggml_set_output(out);
    ggml_build_forward_expand(gf, out);

    ggml_gallocr_t ga = ggml_gallocr_new(ggml_backend_get_default_buffer_type(be));
    check(ggml_gallocr_alloc_graph(ga, gf), "alloc");
    if (!tc.qk_view) {
        ggml_backend_tensor_set(q, in.qk.data(),                     0, ggml_nbytes(q));
        ggml_backend_tensor_set(k, in.qk.data() + ggml_nelements(q), 0, ggml_nbytes(k));
    }
    ggml_backend_tensor_set(cv, in.conv.data(),                    0, ggml_nbytes(cv));
    ggml_backend_tensor_set(g,  in.gb.data(),                      0, ggml_nbytes(g));
    ggml_backend_tensor_set(b,  in.gb.data() + ggml_nelements(g),  0, ggml_nbytes(b));
    ggml_backend_tensor_set(s,  in.s0.data(),                      0, ggml_nbytes(s));
    if (tc.cell >= 0) {
        // without the copy the cache is not in the graph and has no buffer
        ggml_backend_tensor_set(st, in.s_all.data(),               0, ggml_nbytes(st));
    }
    check(ggml_backend_graph_compute(be, gf) == GGML_STATUS_SUCCESS, "compute");
    ggml_tensor * state = tc.cell >= 0 ? st : keep;
    std::vector<float> res((size_t) ggml_nelements(out) + ggml_nelements(state));
    ggml_backend_tensor_get(out,   res.data(),                       0, ggml_nbytes(out));
    ggml_backend_tensor_get(state, res.data() + ggml_nelements(out), 0, ggml_nbytes(state));
    ggml_gallocr_free(ga);
    ggml_free(c);
    return res;
}

// gdnpf_conv: one sequence, q/k/v from the conv of the qkv part of rows of C + 128*h floats (the qkvz rows of the model)
struct ccase {
    int  h_k, h, n_t;
    int  cell  = -1;    // state cache row, -1: no cache, the state is read from the tail of the op
    bool alias = false; // with a cache: the old state is the cache row too (in place)
    int  x_off = 0;     // floats before the cur view in its rows (1: not 16-byte aligned, the op is refused)
    bool dense = false; // QKV without a Z suffix
};

struct cinputs {
    std::vector<float> x, past, w, gb, s0, s_all;
};

// fused: the gdnpf_conv op; else the convl2 op and the marked delta net node. Returns the attention output and the state;
// empty if the op is not there (entry off) or the backend does not take it
static std::vector<float> run_conv(ggml_backend_t be, const ccase & tc, const bool fused, const cinputs & in, bool reference = false) {
    const size_t  fs  = sizeof(float);
    const int     KEY = S*tc.h_k, VAL = S*tc.h, C = 2*KEY + VAL, XS = tc.dense ? C : C + VAL;
    const int64_t D_S = (int64_t) S*S*tc.h;
    const float   eps = 1e-6f/(float) S, l2s = 1.0f/sqrtf((float) S);
    ggml_context * c  = ggml_init({64*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true});
    ggml_cgraph *  gf = ggml_new_graph(c);
    ggml_tensor * xz   = ggml_new_tensor_2d(c, GGML_TYPE_F32, XS, tc.n_t); ggml_set_input(xz);
    ggml_tensor * x    = ggml_view_2d(c, xz, C, tc.n_t, xz->nb[1], (size_t) tc.x_off*fs);
    ggml_tensor * past = ggml_new_tensor_2d(c, GGML_TYPE_F32, 3, C);                  ggml_set_input(past);
    ggml_tensor * w    = ggml_new_tensor_2d(c, GGML_TYPE_F32, 4, C);                  ggml_set_input(w);
    ggml_tensor * g    = ggml_new_tensor_4d(c, GGML_TYPE_F32, 1, tc.h, tc.n_t, 1);    ggml_set_input(g);
    ggml_tensor * b    = ggml_new_tensor_4d(c, GGML_TYPE_F32, 1, tc.h, tc.n_t, 1);    ggml_set_input(b);
    ggml_tensor * st   = tc.cell >= 0 ? ggml_new_tensor_2d(c, GGML_TYPE_F32, D_S, N_CELLS + 3) : nullptr;
    if (st) {
        ggml_set_input(st);
    }
    ggml_tensor * s    = tc.alias ? ggml_view_4d(c, st, S, S, tc.h, 1, S*fs, S*S*fs, D_S*fs, tc.cell*st->nb[1]) :
        ggml_new_tensor_4d(c, GGML_TYPE_F32, S, S, tc.h, 1);
    if (!tc.alias) {
        ggml_set_input(s);
    }
    ggml_tensor * gdn  = nullptr;
    if (fused) {
        const auto make = tc.dense ? ggml_qwen35_try_gdnpf_conv : ggml_q35moe_try_gdnpf_conv;
        gdn = make(c, x, past, w, g, b, s, tc.h_k, eps, l2s);
        if (!gdn || !ggml_backend_supports_op(be, gdn)) {
            ggml_free(c);
            return {};
        }
    } else {
        const int model = tc.dense ? ggml_qwen35_convl2_model_qwen35 : ggml_qwen35_convl2_model_qwen35moe;
        ggml_tensor * cv = ggml_qwen35_try_convpf_l2(c, x, past, w, 2*KEY, eps, l2s, model);
        if (!cv) {
            ggml_free(c);
            return {};
        }
        ggml_tensor * q = ggml_view_4d(c, cv, S, tc.h_k, tc.n_t, 1, S*fs, C*fs, C*fs*tc.n_t, 0);
        ggml_tensor * k = ggml_view_4d(c, cv, S, tc.h_k, tc.n_t, 1, S*fs, C*fs, C*fs*tc.n_t, KEY*fs);
        ggml_tensor * v = ggml_view_4d(c, cv, S, tc.h,   tc.n_t, 1, S*fs, C*fs, C*fs*tc.n_t, 2*KEY*fs);
        gdn = ggml_gated_delta_net_ext(c, q, k, v, g, b, s, nullptr, nullptr, nullptr, nullptr, false);
        if (!reference) {
            if (tc.dense) {
                ggml_qwen35_gdnpf_mark(gdn);
            } else {
                ggml_q35moe_gdnpf_mark(gdn);
            }
        }
    }
    ggml_tensor * out;
    if (st) {
        // the graph of the model: the cpy of the new state (the tail) into the cache row first, then the attention output
        ggml_tensor * tail = ggml_view_1d(c, gdn, D_S, (size_t) VAL*tc.n_t*fs);
        ggml_build_forward_expand(gf, ggml_cpy(c, tail, ggml_view_1d(c, st, D_S, tc.cell*st->nb[1])));
        out = ggml_cont(c, ggml_view_2d(c, gdn, VAL, tc.n_t, VAL*fs, 0));
    } else {
        out = ggml_cont(c, gdn);
    }
    if (tc.dense) {
        // Commit the unmodified last three QKV rows, only after the old history has been consumed.
        ggml_build_forward_expand(gf, gdn);
        ggml_tensor * last = ggml_view_2d(c, x, C, 3, x->nb[1], (tc.n_t - 3)*x->nb[1]);
        ggml_build_forward_expand(gf, ggml_cpy(c, ggml_transpose(c, last), past));
    }
    ggml_set_output(out);
    ggml_build_forward_expand(gf, out);

    ggml_gallocr_t ga = ggml_gallocr_new(ggml_backend_get_default_buffer_type(be));
    check(ggml_gallocr_alloc_graph(ga, gf), "alloc");
    ggml_backend_tensor_set(xz,   in.x.data(),    0, ggml_nbytes(xz));
    ggml_backend_tensor_set(past, in.past.data(), 0, ggml_nbytes(past));
    ggml_backend_tensor_set(w,    in.w.data(),    0, ggml_nbytes(w));
    ggml_backend_tensor_set(g,    in.gb.data(),                     0, ggml_nbytes(g));
    ggml_backend_tensor_set(b,    in.gb.data() + ggml_nelements(g), 0, ggml_nbytes(b));
    if (st) {
        ggml_backend_tensor_set(st, in.s_all.data(), 0, ggml_nbytes(st));
    }
    if (!tc.alias) {
        ggml_backend_tensor_set(s, in.s0.data(), 0, ggml_nbytes(s));
    }
    check(ggml_backend_graph_compute(be, gf) == GGML_STATUS_SUCCESS, "compute");
    // the attention output, then the whole cache
    std::vector<float> res((size_t) ggml_nelements(out) + (st ? ggml_nelements(st) : 0));
    ggml_backend_tensor_get(out, res.data(), 0, ggml_nbytes(out));
    if (st) {
        ggml_backend_tensor_get(st, res.data() + ggml_nelements(out), 0, ggml_nbytes(st));
    }
    if (tc.dense) {
        const size_t tail = res.size();
        res.resize(tail + 3*C);
        ggml_backend_tensor_get(past, res.data() + tail, 0, ggml_nbytes(past));
    }
    ggml_gallocr_free(ga);
    ggml_free(c);
    return res;
}

static void fill_conv_inputs(cinputs & in, const ccase & tc, std::mt19937 & rng) {
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::uniform_real_distribution<float> ud(0.0f, 1.0f);
    const int KEY = S*tc.h_k, VAL = S*tc.h, C = 2*KEY + VAL, XS = tc.dense ? C : C + VAL;
    in.x.resize((size_t) XS*tc.n_t); in.past.resize((size_t) 3*C); in.w.resize((size_t) 4*C); in.gb.resize((size_t) 2*tc.h*tc.n_t);
    in.s0.resize((size_t) S*S*tc.h);
    for (auto & val : in.x)    { val = nd(rng); }
    for (auto & val : in.past) { val = nd(rng); }
    for (auto & val : in.w)    { val = 0.5f*nd(rng); }
    for (size_t i = 0; i < in.gb.size(); ++i) { in.gb[i] = i < in.gb.size()/2 ? -4.0f*ud(rng)*ud(rng) : ud(rng); }
    in.gb[1] = -103.0f; in.gb[tc.h + 2] = -104.0f; in.gb[5] = 0.0f;
    for (auto & val : in.s0) { val = 0.1f*nd(rng); }
    // the state cache: other rows random, the old state in row cell when it is read from there
    if (tc.cell >= 0) {
        const size_t D_S = (size_t) S*S*tc.h;
        in.s_all.resize(D_S*(N_CELLS + 3));
        for (auto & val : in.s_all) { val = 0.1f*nd(rng); }
        if (tc.alias) {
            std::copy(in.s0.begin(), in.s0.end(), in.s_all.begin() + D_S*tc.cell);
        }
    }
}

// Host-only: match the real views and both cache copies. A second reader would observe an unwritten F32 result.
static void ring_guard() {
    constexpr int heads = 32, n = 512, value = S*heads, channels = 2*value;
    constexpr size_t fs = sizeof(float);
    ggml_context * c = ggml_init({64*1024*1024, nullptr, false});
    ggml_cgraph * gf = ggml_new_graph(c);
    auto * rows = ggml_new_tensor_2d(c, GGML_TYPE_F32, channels + value, n);
    auto * cur = ggml_view_3d(c, rows, channels, n, 1, rows->nb[1], rows->nb[2], 0);
    auto * gate = ggml_view_2d(c, rows, value, n, rows->nb[1], channels*fs);
    auto * z = ggml_view_4d(c, gate, S, heads, n, 1, S*fs, rows->nb[1], rows->nb[2], 0);
    auto * past = ggml_new_tensor_2d(c, GGML_TYPE_F32, 3, channels);
    auto * kernel = ggml_new_tensor_2d(c, GGML_TYPE_F32, 4, channels);
    auto * g = ggml_new_tensor_4d(c, GGML_TYPE_F32, 1, heads, n, 1);
    auto * beta = ggml_dup_tensor(c, g);
    auto * initial = ggml_new_tensor_4d(c, GGML_TYPE_F32, S, S, heads, 1);
    auto * op = ggml_q35moe_try_gdnpf_conv(c, cur, past, kernel, g, beta, initial, 16, 1.e-6f/S, 1.0f/sqrtf(float(S)));
    check(op != nullptr, "ring conv graph");
    auto * x = ggml_view_4d(c, op, S, heads, n, 1, S*fs, value*fs, value*n*fs, 0);
    auto * state = ggml_view_2d(c, op, value*S, 1, value*S*fs, value*n*fs);
    auto * state_cpy = ggml_cpy(c, state, ggml_dup_tensor(c, state));
    auto * last = ggml_view_3d(c, cur, channels, 3, 1, cur->nb[1], cur->nb[2], (n - 3)*cur->nb[1]);
    auto * conv_cpy = ggml_cpy(c, ggml_transpose(c, last), ggml_new_tensor_1d(c, GGML_TYPE_F32, channels*3));
    auto * norm = ggml_rms_norm(c, x, 1.e-6f);
    auto * weight = ggml_new_tensor_1d(c, GGML_TYPE_F32, S);
    for (auto * node : { cur, gate, op, state_cpy, conv_cpy, norm }) {
        ggml_build_forward_expand(gf, node);
    }
    qwen4_gdn_ring ring = { op, state_cpy, conv_cpy };
    const auto matches = [&]() { return qwen4_gdn_ring_inputs(gf, ring, norm, z, weight); };
    check(matches(), "ring packed QKVZ and cache writes");
    z->nb[2] -= fs;
    check(!matches(), "ring wrong z stride");
    z->nb[2] += fs;
    z->view_offs -= fs;
    check(!matches(), "ring shifted z");
    z->view_offs += fs;
    ring.conv_cpy = norm;
    check(!matches(), "ring missing conv copy");
    ring.conv_cpy = conv_cpy;
    void * cell = conv_cpy->src[1]->data;
    conv_cpy->src[1]->data = z->data;
    check(!matches(), "ring cache aliases gate");
    conv_cpy->src[1]->data = cell;
    cur->ne[1] = 511;
    check(!matches(), "ring below the minimum width");
    cur->ne[1] = 2049;
    check(!matches(), "ring above the validated width");
    cur->ne[1] = n;
    initial->ne[2] = 16;
    check(!matches(), "ring unsupported head count");
    initial->ne[2] = heads;
    cur->ne[0] = channels - S;
    check(!matches(), "ring incomplete QKV row");
    cur->ne[0] = channels;
    ggml_set_output(op);
    check(!matches(), "ring parent is an output");
    op->flags &= ~GGML_TENSOR_FLAG_OUTPUT;
    state->flags |= GGML_TENSOR_FLAG_OUTPUT;
    check(!matches(), "ring state view is an output");
    state->flags &= ~GGML_TENSOR_FLAG_OUTPUT;
    check(matches(), "ring restored graph");
    ggml_build_forward_expand(gf, ggml_sqr(c, x));
    check(!matches(), "ring extra reader of attention view");
    ggml_free(c);
    std::puts("GDN ring guard PASS");
}

// The dense constructor must not depend on the MoE entry even when both are present in the binary.
static void dense_guard() {
    ggml_kperf_set_model("qwen35");
    ggml_context * c = ggml_init({32*ggml_tensor_overhead(), nullptr, true});
    ggml_tensor * cur = ggml_new_tensor_2d(c, GGML_TYPE_F32, 8192, 512);
    ggml_tensor * old = ggml_new_tensor_2d(c, GGML_TYPE_F32, 3, 8192);
    ggml_tensor * w   = ggml_new_tensor_2d(c, GGML_TYPE_F32, 4, 8192);
    ggml_tensor * g   = ggml_new_tensor_4d(c, GGML_TYPE_F32, 1, 32, 512, 1);
    ggml_tensor * b   = ggml_dup_tensor(c, g);
    ggml_tensor * st  = ggml_new_tensor_4d(c, GGML_TYPE_F32, S, S, 32, 1);
    const auto make = [&](int heads) { return ggml_qwen35_try_gdnpf_conv(c, cur, old, w, g, b, st, heads, 1.e-6f/S, 1.0f/sqrtf(float(S))); };
    auto * op = make(16);
    check((op != nullptr) == ggml_qwen35_gdnpf_conv_enabled(), "dense switch");
    check(!ggml_q35moe_try_gdnpf_conv(c, cur, old, w, g, b, st, 16, 1.e-6f/S, 1.0f/sqrtf(float(S))), "MoE scope");
    if (op) {
        check(ggml_q35moe_is_gdnpf_conv(op) && op->ne[0] == S*32 && op->ne[1] == 512+S, "dense layout");
        check(!make(15), "wrong Q/K heads");
        b->nb[2] += sizeof(float);
        check(!make(16) && !ggml_q35moe_is_gdnpf_conv(op), "strided beta");
        b->nb[2] -= sizeof(float);
        ggml_kperf_set_model(nullptr); // set_model otherwise accumulates the enabled architectures
        ggml_kperf_set_model("qwen4exp");
        check(!ggml_q35moe_is_gdnpf_conv(op) && !make(16), "wrong model for dense op");
    }
    ggml_free(c);
    std::puts("PASS dense GDN layout and model guards");
}

static void dense_state(ggml_backend_t hip, bool small) {
    ggml_kperf_set_model("qwen35");
    const bool lds4 = ggml_kperf_on(GGML_KPERF_QWEN35_GDNPF_LDS4);
    const bool conv = ggml_qwen35_gdnpf_conv_enabled();
    const bool short_conv = conv && ggml_kperf_on(GGML_KPERF_QWEN35_GDNPF_SMALL);
    const std::vector<int> widths = small ? std::vector<int>{ 255, 256, 257, 384, 448, 511, 512 } : std::vector<int>{ 511, 512, 513, 1024, 519 };
    check(ggml_kperf_on(GGML_KPERF_QWEN35_GDNPF_SYNC) && (!conv || lds4), "dense state modes");
    std::mt19937 rng(913);
    uint64_t hash = 0xcbf29ce484222325ull;
    int calls = 0;
    for (const int cell : {-1, 0, 2}) {
        cinputs in;
        std::vector<float> history, state, weights;
        for (const int n : widths) {
            const ccase tc = { 16, 32, n, cell, cell >= 0, 0, true };
            constexpr int C = 8192, V = 4096;
            fill_conv_inputs(in, tc, rng);
            if (history.empty()) {
                weights = in.w;
            } else {
                in.w = weights;
                in.past = history;
                (cell < 0 ? in.s0 : in.s_all) = state;
            }
            const bool fused = conv && (n >= 512 || (short_conv && n >= 256));
            // Below 512 the real unfused prompt uses the ordered kernel, not the generic delta net.
            const auto ref = run_conv(hip, tc, false, in, !small || n >= 512);
            const int l = dense_lds4, h = sync_hits[1], c = dense_conv, k = dense_cache;
            if (!fused) {
                check(run_conv(hip, tc, true, in).empty(), "dense conv fallback");
            }
            const auto got = run_conv(hip, tc, fused, in);
            check(!ref.empty() && ref.size() == got.size() && !std::memcmp(ref.data(), got.data(), ref.size()*sizeof(float)), "dense output or cache mismatch");
            check(std::all_of(got.begin(), got.end(), [](float x) { return std::isfinite(x); }), "nonfinite dense output");
            check(dense_conv-c == int(fused) && dense_cache-k == int(fused && cell >= 0) &&
                dense_lds4-l == int(!fused && lds4 && n >= 512) && sync_hits[1]-h == int(!fused && n >= 512), "dense launch counts");
            state.assign(got.begin() + V*n, got.end() - 3*C);
            history.assign(got.end() - 3*C, got.end());
            check(state.size() == (cell < 0 ? in.s0 : in.s_all).size(), "dense recurrent cache size");
            for (int j = 0; j < C; ++j) {
                for (int t = 0; t < 3; ++t) {
                    check(history[3*j+t] == in.x[(n-3+t)*C+j], "dense raw history");
                }
            }
            hash = fnv(hash, got);
            ++calls;
        }
    }
    check(!conv_hits && !lds4_hits && !lds_hits && !sync_hits[0], "wrong GDN model");
    std::printf("PASS dense calls=%d sync=%d lds4=%d conv=%d cache=%d hash=%016llx\n", calls, sync_hits[1], dense_lds4, dense_conv, dense_cache,
        (unsigned long long) hash);
}

int main(int argc, char ** argv) {
    if (argc == 2 && !strcmp(argv[1], "--dense-guard")) {
        dense_guard();
        return 0;
    }
    if (argc == 2 && !strcmp(argv[1], "--ring-guard")) {
        ring_guard();
        return 0;
    }
    const bool dense = argc == 3 && !strcmp(argv[2], "--dense");
    const bool small = argc == 3 && !strcmp(argv[2], "--dense-small");
    check(argc == 2 || dense || small, "usage: q35moe-hip-gdnpf ABS_LIBDIR [--dense|--dense-small] | --ring-guard | --dense-guard");
    setenv("GGML_KPERF_TRACE", "qwen35moe.gdnpf_sync,qwen35.gdnpf_sync,qwen35.gdnpf_lds4,qwen35.gdnpf_conv,qwen35moe.gdnpf_lds,qwen35moe.gdnpf_lds4,qwen35moe.gdnpf_conv", 1);
    const bool on_moe = ggml_kperf_on(GGML_KPERF_QWEN35MOE_GDNPF_SYNC);
    const bool on_q35 = ggml_kperf_on(GGML_KPERF_QWEN35_GDNPF_SYNC);
    const bool on_lds = ggml_kperf_on(GGML_KPERF_QWEN35MOE_GDNPF_LDS);
    const bool on_ld4 = ggml_kperf_on(GGML_KPERF_QWEN35MOE_GDNPF_LDS4);
    const bool on_cnv = ggml_kperf_on(GGML_KPERF_QWEN35MOE_GDNPF_CONV);
    ggml_backend_load_all_from_path(argv[1]);
    ggml_backend_t hip = ggml_backend_init_by_name("ROCm0", nullptr);
    check(hip != nullptr, "backend ROCm0");
    ggml_log_set(log_callback, nullptr);
    if (dense || small) {
        dense_state(hip, small);
        ggml_backend_free(hip);
        return 0;
    }

    // the kernel takes batches of 512 tokens or more (q35moe_gdnpf_sync_min_tokens), the barrier period is 128 (q35moe_gdnpf_sync_tokens)
    constexpr int MIN_TOKENS = 512;
    const tcase cases[] = {
        { 16, 32,  512, 1,  0, true  }, { 16, 32,  513, 1,  1, false }, { 16, 32,  596, 1, -1, true  }, { 16, 32,  639, 1,  2, true  },
        { 16, 32,  640, 1,  0, false }, { 16, 32,  641, 1, -1, true  }, { 16, 32,  767, 1,  1, true  }, { 16, 32, 1023, 1,  2, true  },
        { 16, 32, 1024, 1,  0, true  }, { 16, 32, 1024, 1, -1, false }, { 16, 32, 1325, 1,  1, true  },
        { 16, 32,  512, 2,  0, true  }, { 16, 32,  256, 2,  1, false }, { 16, 32,  257, 2, -1, true  }, { 16, 32,  341, 3,  0, true  },
        { 16, 32,  171, 3,  1, false }, { 16, 32,  256, 4,  0, true  }, { 16, 32,  128, 4, -1, false }, { 16, 32,  129, 4,  0, true  },
        // below 512 tokens: the kernel of before
        { 16, 32,    2, 1,  0, false }, { 16, 32,   39, 1, -1, true  }, { 16, 32,  127, 1,  1, true  }, { 16, 32,  129, 1,  2, false },
        { 16, 32,  511, 1,  0, true  }, { 16, 32,  255, 2,  1, true  }, { 16, 32,  127, 4,  0, false },
        // 8 value heads take the kernel too (one group of the order map)
        {  4,  8,  600, 1,  0, true  }, {  4,  8,  300, 2, -1, false },
        // the order map needs 2 value heads per q/k head and q/k heads in fours: these run the kernel of before
        {  2,  4,  600, 1,  1, true  }, {  8,  8,  600, 1,  2, true  }, {  6, 12,  515, 1, -1, false },
        // more than 4 sequences, shorter than the barrier period: 512 tokens of all sequences take the kernel, 504 do not
        { 16, 32,   64, 8, -1, true  }, { 16, 32,  103, 5,  0, false }, { 16, 32,   63, 8, -1, false },
        // gdnpf_lds: token counts around its stage of 8 tokens, and conv rows with a pad (q, k and v rows not 16-byte aligned: the kernel of before)
        { 16, 32,  520, 1,  0, true  }, { 16, 32,  519, 1, -1, true  }, { 16, 32,  521, 1,  1, false }, { 16, 32,  263, 2,  2, true  },
        { 16, 32,  600, 1,  0, true, 4 }, { 16, 32,  600, 1, -1, true, 1 }, { 16, 32,  600, 1,  1, false, 2 }, { 16, 32,  300, 2,  0, true, 3 },
        // gdnpf_lds4: the ubatch of a prompt and its tail, stage tails of 1 to 7 tokens, 2 to 4 sequences
        { 16, 32, 1020, 1,  1, true  }, { 16, 32, 1031, 1, -1, true  }, { 16, 32,  130, 4,  2, true  }, { 16, 32,  517, 2,  0, false },
        { 16, 32,  526, 1, -1, true  }, {  4,  8,  523, 3,  1, true  },
    };
    std::mt19937 rng(8192);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::uniform_real_distribution<float> ud(0.0f, 1.0f);
    uint64_t hash    = 1469598103934665603ull;
    long     n_bad   = 0;
    int      n_cases = 0;
    for (const tcase & tc : cases) {
        const int    KEY  = S*tc.h_k, VAL = S*tc.h, C = 2*KEY + VAL + tc.pad;
        const size_t rows = (size_t) tc.n_t*tc.n_seqs;
        const size_t n_qk = KEY*rows;
        inputs in;
        in.qk.resize(2*n_qk); in.conv.resize(C*rows); in.gb.resize(2*tc.h*rows); in.s0.resize((size_t) S*S*tc.h*tc.n_seqs);
        in.s_all.resize((size_t) S*S*tc.h*(N_CELLS + 3));
        // q and k are unit vectors per head, the gate is negative, beta is a sigmoid
        for (size_t i = 0; i < in.qk.size(); i += S) {
            float n2 = 0.0f;
            for (int j = 0; j < S; ++j) { in.qk[i + j] = nd(rng); n2 += in.qk[i + j]*in.qk[i + j]; }
            for (int j = 0; j < S; ++j) { in.qk[i + j] /= std::sqrt(n2); }
        }
        for (auto & val : in.conv)  { val = nd(rng); }
        for (size_t i = 0; i < in.gb.size(); ++i) { in.gb[i] = i < in.gb.size()/2 ? -4.0f*ud(rng)*ud(rng) : ud(rng); }
        // gates at and below the lower range limit of expf (-103.28), zero and a small positive one
        in.gb[1] = -103.0f; in.gb[tc.h + 2] = -104.0f; in.gb[tc.h + 3] = -1000.0f; in.gb[5] = 0.0f; in.gb[tc.h + 7] = 0.25f;
        for (auto & val : in.s0)    { val = 0.1f*nd(rng); }
        for (auto & val : in.s_all) { val = nd(rng); }
        if (tc.qk_view) {
            for (size_t r = 0; r < rows; ++r) {
                std::memcpy(&in.conv[r*C],       &in.qk[r*KEY],        KEY*sizeof(float));
                std::memcpy(&in.conv[r*C + KEY], &in.qk[n_qk + r*KEY], KEY*sizeof(float));
            }
        }
        // the kernel takes the shapes of the order map (2 value heads per q/k head, q/k heads in fours) from 512 tokens on
        const bool shape_ok = tc.h == 2*tc.h_k && tc.h_k % 4 == 0 && tc.n_t*tc.n_seqs >= MIN_TOKENS;
        for (const int32_t model : { ggml_gdnpf_model_qwen35moe, ggml_gdnpf_model_qwen35 }) {
            const bool q35 = model == ggml_gdnpf_model_qwen35;
            const bool on  = q35 ? on_q35 : on_moe;
            const int h0 = sync_hits[0] + sync_hits[1];
            const int l0 = lds_hits + lds4_hits;
            const std::vector<float> ref = run_gdn(hip, tc, 0, in);
            const int h1[2] = { sync_hits[0], sync_hits[1] };
            const int l1 = lds_hits + lds4_hits;
            const int lh = lds_hits;
            const int l4 = lds4_hits, dense4 = dense_lds4;
            const std::vector<float> got = run_gdn(hip, tc, model, in);
            // the line must have the prefix of the model of the mark
            const int hits = sync_hits[q35] - h1[q35], other = sync_hits[!q35] - h1[!q35], want = on && shape_ok ? 1 : 0;
            const int lds4 = lds4_hits - l4, lds = lds_hits - lh;
            const int want_lds  = want && !q35 && on_lds && tc.pad % 4 == 0 ? 1 : 0;
            const int want_lds4 = want_lds && on_ld4 ? 1 : 0;
            check(ref.size() == got.size(), "result sizes");
            long diff = 0, not_finite = 0;
            for (size_t i = 0; i < ref.size(); ++i) {
                diff       += std::memcmp(&ref[i], &got[i], sizeof(float)) != 0;
                not_finite += !std::isfinite(got[i]);
            }
            const bool bad = diff != 0 || not_finite != 0 || h1[0] + h1[1] != h0 || hits != want || other != 0 || l1 != l0 || lds != want_lds ||
                lds4 != want_lds4 || dense_lds4 - dense4 != int(q35 && want && tc.pad % 4 == 0 && ggml_kperf_on(GGML_KPERF_QWEN35_GDNPF_LDS4));
            n_bad   += bad;
            n_cases++;
            hash = fnv(hash, got);
            std::printf("%s heads %d/%d tokens %d sequences %d %s %s pad %d: %ld/%zu differ, %ld not finite, sync launches %d (expected %d), lds %d (expected %d), lds4 %d (expected %d), with the prefix of the other model %d, stock node %d%s\n",
                q35 ? "qwen35" : "qwen35moe", tc.h_k, tc.h, tc.n_t, tc.n_seqs, tc.qk_view ? "q/k views" : "q/k tensors",
                tc.cell >= 0 ? "state cache" : "state tail", tc.pad, diff, ref.size(), not_finite, hits, want, lds, want_lds, lds4, want_lds4, other,
                h1[0] + h1[1] - h0 + l1 - l0, bad ? " BAD" : "");
        }
    }

    // gdnpf_conv
    const ccase ccases[] = {
        { 16, 32,  512 }, { 16, 32,  513 }, { 16, 32,  519 }, { 16, 32, 1020 }, { 16, 32, 1024 }, { 16, 32, 1031 }, { 16, 32, 2048 },
        {  4,  8,  600 }, {  8, 16,  777 },
        // the new state through the cpy into a cache row (fused into the op), also in place (the old state from that row)
        { 16, 32, 1024, 1 }, { 16, 32,  519, 2 }, { 16, 32, 1024, 0, true }, { 16, 32, 2048, 3, true }, {  4,  8,  600, 2, true },
        // the backend must refuse these: below 512 tokens, 1 value head per q/k head, q/k heads not in fours, cur not 16-byte aligned
        { 16, 32,  511 }, { 16, 32,   40 }, { 16, 16,  600 }, {  6, 12,  600 }, { 16, 32, 1024, -1, false, 1 }, { 16, 32, 1024, 1, true, 1 },
    };
    int n_conv_cases = 0, n_conv_skipped = 0;
    for (const ccase & tc : ccases) {
        const int KEY = S*tc.h_k, VAL = S*tc.h, C = 2*KEY + VAL, XS = tc.dense ? C : C + VAL;
        cinputs in;
        fill_conv_inputs(in, tc, rng);
        // exact zeros and negative zeros in the inputs of the conv, and a token row of zero q and k inputs
        in.x[7] = 0.0f; in.x[XS + 9] = -0.0f; in.past[4] = -0.0f;
        std::fill(in.x.begin() + (size_t) XS*(tc.n_t/2), in.x.begin() + (size_t) XS*(tc.n_t/2) + 2*KEY, 0.0f);
        const bool shape_ok = tc.h == 2*tc.h_k && tc.h_k % 4 == 0 && tc.n_t >= MIN_TOKENS && tc.x_off % 4 == 0;
        const int  c0 = conv_hits;
        const std::vector<float> ref = run_conv(hip, tc, false, in);
        const int  c1 = conv_hits, k1 = conv_cache;
        const std::vector<float> got = run_conv(hip, tc, true, in);
        const int  hits = conv_hits - c1, want = on_cnv && on_ld4 && shape_ok ? 1 : 0;
        const int  cache_hits = conv_cache - k1, want_cache = tc.cell >= 0 ? want : 0;
        long diff = 0, not_finite = 0;
        const bool ran = !got.empty();
        if (ran) {
            check(ref.size() == got.size(), "gdnpf_conv result sizes");
            for (size_t i = 0; i < ref.size(); ++i) {
                diff       += std::memcmp(&ref[i], &got[i], sizeof(float)) != 0;
                not_finite += !std::isfinite(got[i]);
            }
            hash = fnv(hash, got);
        }
        n_conv_skipped += !ran;
        const bool bad = ref.empty() || ran != (want == 1) || diff != 0 || not_finite != 0 || hits != want || cache_hits != want_cache || c1 != c0;
        n_bad += bad;
        n_cases++;
        n_conv_cases++;
        std::printf("gdnpf_conv heads %d/%d tokens %d (C %d)%s%s%s: %s, %ld/%zu differ, %ld not finite, conv launches %d (expected %d, %d with state=cache, expected %d)%s\n",
            tc.h_k, tc.h, tc.n_t, C, tc.cell >= 0 ? ", state cache" : "", tc.alias ? " in place" : "", tc.x_off ? ", cur not 16-byte aligned" : "",
            ran ? "op taken" : "op refused or off", diff, ref.size(), not_finite, hits, want, cache_hits, want_cache, bad ? " BAD" : "");
    }
    // the CPU reference of the op against the device
    if (on_cnv && on_ld4) {
        ggml_backend_t cpu = ggml_backend_init_by_name("CPU", nullptr);
        check(cpu != nullptr, "backend CPU");
        const ccase tc = { 4, 8, 520 };
        cinputs in;
        fill_conv_inputs(in, tc, rng);
        const std::vector<float> dev = run_conv(hip, tc, true, in);
        const std::vector<float> ref = run_conv(cpu, tc, true, in);
        double max_err = 0.0;
        for (size_t i = 0; i < ref.size() && i < dev.size(); ++i) {
            max_err = std::max(max_err, (double) std::fabs(ref[i] - dev[i])/(1.0 + std::fabs(ref[i])));
        }
        const bool bad = dev.empty() || ref.size() != dev.size() || !(max_err < 1e-3);
        n_bad += bad;
        n_cases++;
        std::printf("gdnpf_conv CPU reference heads %d/%d tokens %d: max relative error %.3g against the device%s\n", tc.h_k, tc.h, tc.n_t, max_err,
            bad ? " BAD" : "");
        ggml_backend_free(cpu);
    }
    std::printf("gdnpf_conv: %d cases, %d not taken, conv launches %d, qwen35moe.gdnpf_conv %s\n", n_conv_cases, n_conv_skipped, conv_hits,
        on_cnv ? "on" : "off");

    ggml_log_set(nullptr, nullptr);
    std::printf("hash %016llx\n", (unsigned long long) hash);
    std::printf("%s %d cases, %ld bad, sync launches %d (Q35MOE %d, QWEN35 %d), lds launches %d, lds4 launches %d, qwen35moe.gdnpf_sync %s, qwen35.gdnpf_sync %s, qwen35moe.gdnpf_lds %s, qwen35moe.gdnpf_lds4 %s\n", n_bad == 0 ? "PASS" : "FAIL",
        n_cases, n_bad, sync_hits[0] + sync_hits[1], sync_hits[0], sync_hits[1], lds_hits, lds4_hits, on_moe ? "on" : "off", on_q35 ? "on" : "off", on_lds ? "on" : "off",
        on_ld4 ? "on" : "off");
    ggml_backend_free(hip);
    return n_bad == 0 ? 0 : 1;
}
