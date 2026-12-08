// Fixture for the one-token ops of the gated delta net blocks (ggml-qwen35-decode.h).
// Each fused op on ROCm0 must match the stock ops it replaces bit for bit, also when the state row of the sequence
// is not the cell that gets the new state. The CPU callbacks must stay close to the stock ops on CPU.
// The kperf entries select the parts (all run by default):   qwen35-hip-decode ABS_LIBDIR
//   qwen35.mvshare, prep1, gdn1, post1: the shapes of qwen3.5-4b. qwen35moe.mvshare, ba1, prep1, gdn1, post1: the shapes of qwen3.6-35b.
//   qwen35moe.prepn, gdnn, postn in addition: state caches with rollback slots. One token (the one-token ops, as with qwen35moe.rs1) and
//   2 to 5 tokens (the ops for a few tokens) against the stock graph that writes the snapshots, also when the state row is one of the rows that the batch writes.
//   qwen35moe.mvsharen, ban: the Q8_0 and F32 products of 2 to 5 tokens with one input against one stock MUL_MAT per matrix.
//   qwen35moe.mv8: the Q8_0 products of 6 to 8 tokens in the same way; with the entry off the op must not take them.
//   qwen35moe.convpf: the store of the conv state for many tokens, one copy per slot against the stock SET_ROWS store.
//   qwen35.convpf_small: the conv op of qwen35.convpf for 3 to 33 tokens against the stock CONCAT, SSM_CONV and SILU.
//   qwen35moe.gdnpf, qwen35.gdnpf: the delta net of a prompt batch, the node with the mark of the qwen35moe or qwen35 graph against the node without it,
//   and the one-slot stores of such a batch against slot 0 of the stores with rollback slots, also with q and k as views of the conv output.
//   The mark of a model whose entry is off must not act; with GGML_KPERF_TRACE on for gdnpf or gdnpf_order the fixture counts the launches.
//   qwen35.convl2, qwen35moe.convl2: the prompt conv op with the L2 norms of q and k against the stock conv op and norm nodes, also with a row stride
//   of the input; with GGML_KPERF_TRACE on for an entry the fixture counts the launches with the norms.
//   qwen35moe.gdn_replay: chains of verification batches in replay form (gdnr, gdnm) against the stock graph with snapshots and against gdnn,
//   every token count with every number of accepted tokens, cell moves, a stock batch in between and the state write at the end; and the rows
//   that seq_cp, seq_rm / seq_keep and state writes after a rollback leave to the next graph (run_replay_memops). gdnm without kept tokens
//   changes no row, and the one-value result of gdnm is 0 on every backend.
//   qwen35moe.prepn_load: another kernel for prepn with the same values; the checks above run it when the entry is on (default) and the kernel
//   of before with GGML_KPERF_OFF=qwen35moe.prepn_load.
//   qwen35moe.gdn8: the checks of prepn, gdnn, postn, ban and gdn_replay go up to 8 tokens (5 with the entry off); the replay chains also run every
//   number of kept tokens (1 to 8) before every token count. With GGML_KPERF_TRACE=qwen35moe.gdn8 the fixture counts the launches for 6 to 8 tokens:
//   some with the entry on, none with it off.
// GGML_KPERF_OFF=<entries or family> leaves out the parts of the entries it turns off, e.g. GGML_KPERF_OFF=qwen35 runs qwen3.6-35b only.
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-qwen35-convpf.h"
#include "ggml-qwen35-decode.h"
#include "ggml-kperf.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

// sizes of the gated delta net of qwen3.5-4b and of qwen3.6-35b
constexpr int S       = ggml_qwen35_head_dim;
constexpr int H_K     = 16;
constexpr int H       = 32;
constexpr int KEY     = S*H_K;
constexpr int VAL     = S*H;
constexpr int C       = 2*KEY + VAL;
constexpr int N_CONV  = ggml_qwen35_n_conv;
constexpr int N_CELLS = 3;
constexpr int D_R     = (N_CONV - 1)*C;
constexpr int D_S     = S*S*H;
constexpr float EPS   = 1e-6f;

enum { FUSE_MVSHARE = 1, FUSE_PREP1 = 2, FUSE_GDN1 = 4, FUSE_POST1 = 8, FUSE_BA1 = 16 };

// qwen35: input of 2560, four quantized products of the input. qwen35moe: input of 2048, the beta and alpha weights are F32
// or, in files with other types for the dense weights, quantized as in qwen35
struct shape {
    const char * name;
    int          n;
    ggml_type    types[4]; // qkv, z, beta, alpha
    bool         ba_f32;   // beta and alpha are F32: not in mvshare, qwen35moe.ba1 takes them
};
static const shape SHAPE_QWEN35 = { "qwen35",      2560, { GGML_TYPE_Q6_K, GGML_TYPE_Q4_K, GGML_TYPE_Q4_K, GGML_TYPE_Q4_0 }, false };
static const shape SHAPE_MOE    = { "qwen35moe",   2048, { GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, GGML_TYPE_F32,  GGML_TYPE_F32  }, true  };
static const shape SHAPE_MOE_Q  = { "qwen35moe-q", 2048, { GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0 }, false };

// the deprecated op on purpose, as in delta-net-base.cpp: ggml_gated_delta_net_ext() has no snapshot slots (K)
static ggml_tensor * gated_delta_net_slots(ggml_context * c, ggml_tensor * q, ggml_tensor * k, ggml_tensor * v, ggml_tensor * g,
        ggml_tensor * b, ggml_tensor * s, int64_t K) {
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
    return ggml_gated_delta_net(c, q, k, v, g, b, s, K);
#pragma GCC diagnostic pop
}

static void check(bool ok, const char * what) {
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", what); std::exit(1); }
}

// weights and state caches of one backend
struct model {
    const shape *   sh;
    ggml_backend_t  be;
    ggml_context *  ctx_w;
    ggml_context *  ctx_s;
    ggml_tensor *   w[4]; // qkv, z, beta, alpha
    ggml_tensor *   conv_w, * dt, * a, * norm_w;
    ggml_tensor *   r, * s;
};

struct inputs {
    std::vector<float> x, r, s;
    int row;  // state row of the sequence
    int cell; // row that gets the new state
};

// one result vector: products, q and k, v, beta, gate, attention output, gated norm, conv state row, delta net state row
constexpr int N_SEG = 9;
constexpr int SEG_N[N_SEG] = { C + VAL + 2*H, 2*KEY, VAL, H, H, VAL, VAL, D_R, D_S };
static const char * const SEG_NAME[N_SEG] = { "products", "qk", "v", "beta", "gate", "attn", "post", "conv state", "state" };

static std::vector<float> run(const model & m, int fuse, const inputs & in) {
    ggml_backend_t be = m.be;
    ggml_context * c  = ggml_init({128*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true});
    ggml_cgraph *  gf = ggml_new_graph(c);
    const size_t   fs = sizeof(float);
    const int      N  = m.sh->n;
    // F32 beta and alpha weights are not in mvshare
    const int n_share = m.sh->ba_f32 ? 2 : 4;

    ggml_tensor * x   = ggml_new_tensor_2d(c, GGML_TYPE_F32, N, 1); ggml_set_input(x);
    ggml_tensor * ids = ggml_new_tensor_1d(c, GGML_TYPE_I32, 1);    ggml_set_input(ids);

    auto cell_of = [&](ggml_tensor * states) {
        return ggml_view_2d(c, states, states->ne[0], 1, states->nb[1], in.cell*states->nb[1]);
    };
    auto fused_op = [&](ggml_tensor * op, bool is_op) {
        check(op && is_op && ggml_backend_supports_op(be, op), "the backend must take the fused op");
        ggml_set_output(op);
        return op;
    };

    // products, as in build_qkvz() and build_layer_attn_linear()
    std::vector<ggml_tensor *> prod;
    ggml_tensor * qkv, * z, * beta, * alpha;
    if (fuse & FUSE_MVSHARE) {
        ggml_tensor * w[4] = { m.w[0], m.w[1], m.w[2], m.w[3] };
        ggml_tensor * shared = ggml_qwen35_try_mvshare(c, w, n_share, x);
        prod  = { fused_op(shared, ggml_qwen35_is_mvshare(shared)) };
        qkv   = ggml_view_3d(c, shared, C, 1, 1, C*fs, C*fs, 0);
        z     = ggml_view_2d(c, shared, VAL, 1, VAL*fs, C*fs);
        if (n_share == 4) {
            beta  = ggml_view_4d(c, shared, 1, H, 1, 1, fs, H*fs, H*fs, (C + VAL)*fs);
            alpha = ggml_view_3d(c, shared, H, 1, 1, H*fs, H*fs, (C + VAL + H)*fs);
        }
    } else {
        for (int j = 0; j < n_share; ++j) {
            prod.push_back(ggml_mul_mat(c, m.w[j], x));
            ggml_set_output(prod.back());
        }
        qkv   = ggml_reshape_3d(c, prod[0], C, 1, 1);
        z     = prod[1];
        if (n_share == 4) {
            beta  = ggml_reshape_4d(c, prod[2], 1, H, 1, 1);
            alpha = ggml_reshape_3d(c, prod[3], H, 1, 1);
        }
    }
    if (n_share == 2 && (fuse & FUSE_BA1)) {
        ggml_tensor * w[2] = { m.w[2], m.w[3] };
        ggml_tensor * ba = ggml_q35moe_try_mvf(c, w, 2, x);
        prod.push_back(fused_op(ba, ggml_q35moe_is_mvf(ba)));
        beta  = ggml_view_4d(c, ba, 1, H, 1, 1, fs, H*fs, H*fs, 0);
        alpha = ggml_view_3d(c, ba, H, 1, 1, H*fs, H*fs, H*fs);
    } else if (n_share == 2) {
        for (int j = 2; j < 4; ++j) {
            prod.push_back(ggml_mul_mat(c, m.w[j], x));
            ggml_set_output(prod.back());
        }
        beta  = ggml_reshape_4d(c, prod[prod.size() - 2], 1, H, 1, 1);
        alpha = ggml_reshape_3d(c, prod[prod.size() - 1], H, 1, 1);
    }
    ggml_build_forward_expand(gf, z);

    // inputs of the delta net
    std::vector<ggml_tensor *> prep;
    ggml_tensor * q, * k, * v, * gate;
    if (fuse & FUSE_PREP1) {
        ggml_tensor * op = ggml_qwen35_try_prep1(c, qkv, beta, alpha, m.conv_w, m.dt, m.a, m.r, ids, cell_of(m.r),
                2*KEY, EPS/(float) S, 1.0f/sqrtf((float) S));
        prep = { fused_op(op, ggml_qwen35_is_prep1(op)) };
        q    = ggml_view_4d(c, op, S, H_K, 1, 1, S*fs, KEY*fs, KEY*fs, 0);
        k    = ggml_view_4d(c, op, S, H_K, 1, 1, S*fs, KEY*fs, KEY*fs, KEY*fs);
        v    = ggml_view_4d(c, op, S, H,   1, 1, S*fs, VAL*fs, VAL*fs, 2*KEY*fs);
        beta = ggml_view_4d(c, op, 1, H, 1, 1, fs, H*fs, H*fs, C*fs);
        gate = ggml_view_4d(c, op, 1, H, 1, 1, fs, H*fs, H*fs, (C + H)*fs);
    } else {
        beta = ggml_sigmoid(c, beta);
        gate = ggml_mul(c, ggml_softplus(c, ggml_add(c, alpha, m.dt)), m.a);
        ggml_tensor * gate_out = gate;
        gate = ggml_reshape_4d(c, gate, 1, H, 1, 1);

        // build_conv_state()
        ggml_tensor * past = ggml_get_rows(c, m.r, ids);
        ggml_build_forward_expand(gf, past);
        past = ggml_reshape_3d(c, past, N_CONV - 1, C, 1);
        ggml_tensor * conv_x = ggml_concat(c, past, ggml_transpose(c, qkv), 0);
        ggml_tensor * last   = ggml_view_3d(c, conv_x, N_CONV - 1, C, 1, conv_x->nb[1], conv_x->nb[2], fs);
        ggml_build_forward_expand(gf, ggml_cpy(c, last, cell_of(m.r)));

        ggml_tensor * conv = ggml_silu(c, ggml_ssm_conv(c, conv_x, m.conv_w));
        q = ggml_view_4d(c, conv, S, H_K, 1, 1, S*fs, C*fs, C*fs, 0);
        k = ggml_view_4d(c, conv, S, H_K, 1, 1, S*fs, C*fs, C*fs, KEY*fs);
        v = ggml_view_4d(c, conv, S, H,   1, 1, S*fs, C*fs, C*fs, 2*KEY*fs);
        q = ggml_scale(c, ggml_rms_norm(c, q, EPS/(float) S), 1.0f/sqrtf((float) S));
        k = ggml_scale(c, ggml_rms_norm(c, k, EPS/(float) S), 1.0f/sqrtf((float) S));
        // only the last node of each backend fusion is an output
        prep = { q, k, conv, beta, gate_out };
        for (ggml_tensor * t : prep) {
            ggml_set_output(t);
        }
    }

    // delta net
    ggml_tensor * out;
    if (fuse & FUSE_GDN1) {
        out = ggml_qwen35_try_gdn1(c, q, k, v, gate, beta, m.s, ids, cell_of(m.s));
        fused_op(out, ggml_qwen35_is_gdn1(out));
    } else {
        // build_rs() and build_recurrent_attn()
        ggml_tensor * state = ggml_get_rows(c, m.s, ids);
        ggml_build_forward_expand(gf, state);
        state = ggml_reshape_4d(c, state, S, S, H, 1);
        ggml_tensor * res = gated_delta_net_slots(c, q, k, v, gate, beta, state, 1);
        ggml_tensor * new_state = ggml_view_4d(c, res, S, S, H, 1, S*fs, S*S*fs, D_S*fs, VAL*fs);
        ggml_build_forward_expand(gf, ggml_cpy(c, new_state, cell_of(m.s)));
        out = ggml_view_4d(c, res, S, H, 1, 1, S*fs, VAL*fs, VAL*fs, 0);
    }

    // gated norm, as in build_norm_gated()
    ggml_tensor * z_2d = ggml_view_4d(c, z, S, H, 1, 1, S*fs, VAL*fs, VAL*fs, 0);
    ggml_tensor * post;
    if (fuse & FUSE_POST1) {
        post = ggml_qwen35_try_post1(c, out, m.norm_w, z_2d, EPS);
        fused_op(post, ggml_qwen35_is_post1(post));
    } else {
        post = ggml_mul(c, ggml_mul(c, ggml_rms_norm(c, out, EPS), m.norm_w), ggml_silu(c, z_2d));
        ggml_set_output(post);
    }
    ggml_build_forward_expand(gf, post);
    // the delta net output is a view of the op result in the stock graph: read it through a copy
    ggml_tensor * out_copy = ggml_cont(c, out);
    ggml_set_output(out_copy);
    ggml_build_forward_expand(gf, out_copy);

    ggml_gallocr_t ga = ggml_gallocr_new(ggml_backend_get_default_buffer_type(be));
    check(ggml_gallocr_alloc_graph(ga, gf), "alloc");
    const int32_t row = in.row;
    ggml_backend_tensor_set(x,   in.x.data(), 0, N*fs);
    ggml_backend_tensor_set(ids, &row,        0, sizeof(row));
    ggml_backend_tensor_set(m.r, in.r.data(), 0, in.r.size()*fs);
    ggml_backend_tensor_set(m.s, in.s.data(), 0, in.s.size()*fs);
    check(ggml_backend_graph_compute(be, gf) == GGML_STATUS_SUCCESS, "compute");

    std::vector<float> res;
    auto append = [&](const ggml_tensor * t, size_t offs, size_t n) {
        res.resize(res.size() + n);
        ggml_backend_tensor_get(t, res.data() + res.size() - n, offs*fs, n*fs);
    };
    for (const ggml_tensor * t : prod) {
        append(t, 0, ggml_nelements(t));
    }
    if (fuse & FUSE_PREP1) {
        append(prep[0], 0, C + 2*H);
    } else {
        append(prep[0], 0,     KEY);
        append(prep[1], 0,     KEY);
        append(prep[2], 2*KEY, VAL);
        append(prep[3], 0,     H);
        append(prep[4], 0,     H);
    }
    append(out_copy, 0,         VAL);
    append(post, 0,             VAL);
    append(m.r, in.cell*D_R,    D_R);
    append(m.s, (size_t) in.cell*D_S, D_S);

    ggml_gallocr_free(ga);
    ggml_free(c);
    return res;
}

static model make_model(const shape & sh, ggml_backend_t be, std::mt19937 & rng) {
    static const int  rows[4] = { C, VAL, H, H };
    const ggml_type * types   = sh.types;
    const int         N       = sh.n;
    std::normal_distribution<float> nd(0.0f, 1.0f);

    model m;
    m.sh    = &sh;
    m.be    = be;
    m.ctx_w = ggml_init({16*ggml_tensor_overhead(), nullptr, true});
    m.ctx_s = ggml_init({4*ggml_tensor_overhead(), nullptr, true});
    for (int j = 0; j < 4; ++j) {
        m.w[j] = ggml_new_tensor_2d(m.ctx_w, types[j], N, rows[j]);
    }
    m.conv_w = ggml_new_tensor_2d(m.ctx_w, GGML_TYPE_F32, N_CONV, C);
    m.dt     = ggml_new_tensor_1d(m.ctx_w, GGML_TYPE_F32, H);
    m.a      = ggml_new_tensor_1d(m.ctx_w, GGML_TYPE_F32, H);
    m.norm_w = ggml_new_tensor_1d(m.ctx_w, GGML_TYPE_F32, S);
    m.r      = ggml_new_tensor_2d(m.ctx_s, GGML_TYPE_F32, D_R, N_CELLS);
    m.s      = ggml_new_tensor_2d(m.ctx_s, GGML_TYPE_F32, D_S, N_CELLS);
    ggml_backend_buffer_t buf_w = ggml_backend_alloc_ctx_tensors(m.ctx_w, be);
    ggml_backend_buffer_t buf_s = ggml_backend_alloc_ctx_tensors(m.ctx_s, be);
    check(buf_w && buf_s, "allocation");
    ggml_backend_buffer_set_usage(buf_w, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

    std::mt19937 wrng(rng()); // the same weights on every backend need the same seed, see main()
    for (int j = 0; j < 4; ++j) {
        std::vector<float> f((size_t) N*rows[j]);
        for (auto & val : f) { val = 0.03f*nd(wrng); }
        if (types[j] == GGML_TYPE_F32) {
            ggml_backend_tensor_set(m.w[j], f.data(), 0, f.size()*sizeof(float));
            continue;
        }
        std::vector<char> qd(ggml_nbytes(m.w[j]));
        check(ggml_quantize_chunk(types[j], f.data(), qd.data(), 0, rows[j], N, nullptr) == qd.size(), "quantize");
        ggml_backend_tensor_set(m.w[j], qd.data(), 0, qd.size());
    }
    std::vector<float> f(N_CONV*C);
    for (auto & val : f) { val = 0.5f*nd(wrng); }
    ggml_backend_tensor_set(m.conv_w, f.data(), 0, f.size()*sizeof(float));
    float dt[H], a[H];
    for (int h = 0; h < H; ++h) {
        dt[h] = nd(wrng);
        a[h]  = -std::exp(0.5f*nd(wrng));
    }
    // one head on the linear branch of softplus
    dt[H - 1] = 40.0f;
    ggml_backend_tensor_set(m.dt, dt, 0, sizeof(dt));
    ggml_backend_tensor_set(m.a,  a,  0, sizeof(a));
    float norm_w[S];
    for (auto & val : norm_w) { val = 1.0f + 0.3f*nd(wrng); }
    ggml_backend_tensor_set(m.norm_w, norm_w, 0, sizeof(norm_w));
    return m;
}

// all checks for one set of shapes, returns the number of values that differ
static long run_shape(const shape & sh, ggml_backend_t hip, ggml_backend_t cpu, double & worst_cpu) {
    const int N = sh.n;
    std::mt19937 rng(8192);
    std::mt19937 rng_cpu = rng;
    const model m_hip = make_model(sh, hip, rng);
    const model m_cpu = make_model(sh, cpu, rng_cpu);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    static const int rows[][2] = { {1, 1}, {0, 0}, {0, 2}, {2, 1} }; // {state row, cell}
    const int fuse_all = FUSE_MVSHARE | FUSE_PREP1 | FUSE_GDN1 | FUSE_POST1 | (sh.ba_f32 ? FUSE_BA1 : 0);
    std::vector<int> modes = { FUSE_MVSHARE, FUSE_PREP1, FUSE_GDN1, FUSE_POST1 };
    if (sh.ba_f32) {
        modes.push_back(FUSE_BA1);
        modes.push_back(FUSE_BA1 | FUSE_PREP1);
    }
    modes.push_back(fuse_all);

    long n_diff = 0;
    for (int rep = 0; rep < 8; ++rep) {
        inputs in;
        in.x.resize(N); in.r.resize((size_t) D_R*N_CELLS); in.s.resize((size_t) D_S*N_CELLS);
        in.row  = rows[rep % 4][0];
        in.cell = rows[rep % 4][1];
        const float amp_s = 0.05f*std::exp(nd(rng));
        for (auto & val : in.x) { val = nd(rng); }
        for (auto & val : in.r) { val = nd(rng); }
        for (auto & val : in.s) { val = amp_s*nd(rng); }

        const auto ref = run(m_hip, 0, in);
        for (int mode : modes) {
            const auto res = run(m_hip, mode, in);
            check(res.size() == ref.size(), "result size");
            size_t offs = 0;
            std::printf("%s rep %d row %d cell %d fused %d:", sh.name, rep, in.row, in.cell, mode);
            for (int seg = 0; seg < N_SEG; ++seg) {
                int diff = 0;
                for (int i = 0; i < SEG_N[seg]; ++i) {
                    check(std::isfinite(ref[offs + i]) && std::isfinite(res[offs + i]), "finite");
                    diff += std::memcmp(&ref[offs + i], &res[offs + i], sizeof(float)) != 0;
                }
                std::printf(" %s %d/%d", SEG_NAME[seg], diff, SEG_N[seg]);
                n_diff += diff;
                offs   += SEG_N[seg];
            }
            std::printf("\n");
        }

        // CPU: the callbacks of prep1, gdn1 and post1 against the stock ops with the same products
        if (rep < 2) {
            const auto ref_cpu = run(m_cpu, 0, in);
            const auto res_cpu = run(m_cpu, FUSE_PREP1 | FUSE_GDN1 | FUSE_POST1, in);
            size_t offs = SEG_N[0];
            for (int seg = 1; seg < N_SEG; ++seg) {
                double amax = 0.0, dmax = 0.0;
                for (int i = 0; i < SEG_N[seg]; ++i) {
                    amax = std::max(amax, (double) std::fabs(ref_cpu[offs + i]));
                    dmax = std::max(dmax, (double) std::fabs(ref_cpu[offs + i] - res_cpu[offs + i]));
                }
                std::printf("%s rep %d cpu callbacks, %s: max|ref| %.4f, max diff %.3e\n", sh.name, rep, SEG_NAME[seg], amax, dmax);
                worst_cpu = std::max(worst_cpu, dmax/amax);
                offs += SEG_N[seg];
            }
            // the mvshare callback takes the unquantized input, the stock CPU product quantizes it
            const auto mv_cpu = run(m_cpu, FUSE_MVSHARE, in);
            double amax = 0.0, dmax = 0.0;
            for (int i = 0; i < SEG_N[0]; ++i) {
                amax = std::max(amax, (double) std::fabs(ref_cpu[i]));
                dmax = std::max(dmax, (double) std::fabs(ref_cpu[i] - mv_cpu[i]));
            }
            std::printf("%s rep %d cpu callback, products: max|ref| %.4f, max diff %.3e\n", sh.name, rep, amax, dmax);
            check(dmax/amax < 5e-2, "cpu reference of mvshare is off");
            // the mvf callback against the stock F32 products on CPU
            if (sh.ba_f32) {
                const auto ba_cpu = run(m_cpu, FUSE_BA1, in);
                amax = 0.0, dmax = 0.0;
                for (int i = C + VAL; i < SEG_N[0]; ++i) {
                    amax = std::max(amax, (double) std::fabs(ref_cpu[i]));
                    dmax = std::max(dmax, (double) std::fabs(ref_cpu[i] - ba_cpu[i]));
                }
                std::printf("%s rep %d cpu callback, beta and alpha products: max|ref| %.4f, max diff %.3e\n", sh.name, rep, amax, dmax);
                worst_cpu = std::max(worst_cpu, dmax/amax);
            }
        }
    }
    return n_diff;
}

//
// state caches with rollback slots: slot s of cell c is row s*N_CELLS + c, slot s is the state of s tokens before the end of a batch
//

constexpr int N_SLOTS = ggml_q35moe_few_max;
constexpr int N_ROWS  = N_CELLS*N_SLOTS;

// qwen35moe.gdn8: launches of the ops for 6 to 8 tokens (GGML_KPERF_TRACE)
static int gdn8_hits = 0;

static void gdn8_log(ggml_log_level, const char * text, void *) {
    if (std::strstr(text, "Q35MOE_GDN8_HIT") != nullptr) {
        gdn8_hits++;
    } else {
        // other lines (e.g. Q35MOE_MV8_HIT of the products) go to stderr as with the default logger
        std::fputs(text, stderr);
    }
}

struct states_keep {
    ggml_context * ctx;
    ggml_tensor *  r, * s;
};

static states_keep make_states_keep(ggml_backend_t be) {
    states_keep st;
    st.ctx = ggml_init({4*ggml_tensor_overhead(), nullptr, true});
    st.r   = ggml_new_tensor_2d(st.ctx, GGML_TYPE_F32, D_R, N_ROWS);
    st.s   = ggml_new_tensor_2d(st.ctx, GGML_TYPE_F32, D_S, N_ROWS);
    check(ggml_backend_alloc_ctx_tensors(st.ctx, be) != nullptr, "allocation");
    return st;
}

// result vector for n_t tokens: q and k, v, beta, gate, attention output, gated norm, all conv state rows, all delta net state rows
constexpr int N_SEG_KEEP = 8;
static const char * const SEG_KEEP_NAME[N_SEG_KEEP] = { "qk", "v", "beta", "gate", "attn", "post", "conv states", "states" };

static void seg_keep_sizes(int n_t, size_t * n) {
    const size_t sizes[N_SEG_KEEP] = { (size_t) 2*KEY*n_t, (size_t) VAL*n_t, (size_t) H*n_t, (size_t) H*n_t, (size_t) VAL*n_t, (size_t) VAL*n_t,
        (size_t) D_R*N_ROWS, (size_t) D_S*N_ROWS };
    std::copy(sizes, sizes + N_SEG_KEEP, n);
}

// n_t tokens of one sequence, the stock nodes of a context with n_rs_seq = N_SLOTS - 1 or the fused ops
static std::vector<float> run_keep(const model & m, const states_keep & st, int fuse, const inputs & in, int n_t) {
    ggml_backend_t be = m.be;
    ggml_context * c  = ggml_init({256*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true});
    ggml_cgraph *  gf = ggml_new_graph(c);
    const size_t   fs = sizeof(float);
    const int      N  = m.sh->n;
    const int64_t  K  = N_SLOTS;
    check(n_t >= 1 && n_t <= K, "every token writes a slot");

    ggml_tensor * x   = ggml_new_tensor_2d(c, GGML_TYPE_F32, N, n_t); ggml_set_input(x);
    ggml_tensor * ids = ggml_new_tensor_1d(c, GGML_TYPE_I32, 1);      ggml_set_input(ids);

    auto cell_of = [&](ggml_tensor * states) {
        return ggml_view_2d(c, states, states->ne[0], 1, states->nb[1], in.cell*states->nb[1]);
    };
    auto fused_op = [&](ggml_tensor * op, bool is_op) {
        check(op && is_op && ggml_backend_supports_op(be, op), "the backend must take the fused op");
        ggml_set_output(op);
        return op;
    };

    // products, as in build_qkvz() and build_layer_attn_linear()
    ggml_tensor * qkv   = ggml_reshape_3d(c, ggml_mul_mat(c, m.w[0], x), C, n_t, 1);
    ggml_tensor * z     = ggml_mul_mat(c, m.w[1], x);
    ggml_tensor * beta  = ggml_reshape_4d(c, ggml_mul_mat(c, m.w[2], x), 1, H, n_t, 1);
    ggml_tensor * alpha = ggml_reshape_3d(c, ggml_mul_mat(c, m.w[3], x), H, n_t, 1);
    ggml_build_forward_expand(gf, z);

    // inputs of the delta net
    std::vector<ggml_tensor *> prep;
    ggml_tensor * q, * k, * v, * gate;
    if (fuse & FUSE_PREP1) {
        ggml_tensor * op = n_t == 1 ?
            ggml_qwen35_try_prep1(c, qkv, beta, alpha, m.conv_w, m.dt, m.a, st.r, ids, cell_of(st.r), 2*KEY, EPS/(float) S, 1.0f/sqrtf((float) S)) :
            ggml_q35moe_try_prepn(c, qkv, beta, alpha, m.conv_w, m.dt, m.a, st.r, ids, cell_of(st.r), 2*KEY, EPS/(float) S, 1.0f/sqrtf((float) S), N_CELLS);
        prep = { fused_op(op, n_t == 1 ? ggml_qwen35_is_prep1(op) : ggml_q35moe_is_prepn(op)) };
        q    = ggml_view_4d(c, op, S, H_K, n_t, 1, S*fs, C*fs, C*n_t*fs, 0);
        k    = ggml_view_4d(c, op, S, H_K, n_t, 1, S*fs, C*fs, C*n_t*fs, KEY*fs);
        v    = ggml_view_4d(c, op, S, H,   n_t, 1, S*fs, C*fs, C*n_t*fs, 2*KEY*fs);
        beta = ggml_view_4d(c, op, 1, H, n_t, 1, fs, H*fs, H*n_t*fs, (size_t) C*n_t*fs);
        gate = ggml_view_4d(c, op, 1, H, n_t, 1, fs, H*fs, H*n_t*fs, (size_t) (C + H)*n_t*fs);
    } else {
        beta = ggml_sigmoid(c, beta);
        gate = ggml_mul(c, ggml_softplus(c, ggml_add(c, alpha, m.dt)), m.a);
        ggml_tensor * gate_out = gate;
        gate = ggml_reshape_4d(c, gate, 1, H, n_t, 1);

        // build_conv_state()
        ggml_tensor * past = ggml_get_rows(c, st.r, ids);
        ggml_build_forward_expand(gf, past);
        past = ggml_reshape_3d(c, past, N_CONV - 1, C, 1);
        ggml_tensor * conv_x = ggml_concat(c, past, ggml_transpose(c, qkv), 0);

        // build_conv_state_store() with snapshots
        const int64_t Kw = std::min<int64_t>(n_t, K);
        ggml_tensor * order = ggml_cast(c, ggml_scale_bias(c, ggml_arange(c, 0.0f, (float) K, 1.0f), -1.0f, (float) (K - 1)), GGML_TYPE_I32);
        order = ggml_view_1d(c, order, Kw, (K - Kw)*sizeof(int32_t));
        ggml_tensor * windows = ggml_view_4d(c, conv_x, N_CONV - 1, Kw, C, 1, fs, conv_x->nb[1], conv_x->nb[2], (n_t - (Kw - 1))*fs);
        ggml_tensor * slots   = ggml_view_4d(c, st.r, N_CONV - 1, K, C, 1, N_CELLS*st.r->nb[1], (N_CONV - 1)*fs, st.r->nb[1], in.cell*st.r->nb[1]);
        ggml_build_forward_expand(gf, ggml_set_rows(c, slots, windows, order));

        ggml_tensor * conv = ggml_silu(c, ggml_ssm_conv(c, conv_x, m.conv_w));
        q = ggml_view_4d(c, conv, S, H_K, n_t, 1, S*fs, C*fs, C*n_t*fs, 0);
        k = ggml_view_4d(c, conv, S, H_K, n_t, 1, S*fs, C*fs, C*n_t*fs, KEY*fs);
        v = ggml_view_4d(c, conv, S, H,   n_t, 1, S*fs, C*fs, C*n_t*fs, 2*KEY*fs);
        q = ggml_scale(c, ggml_rms_norm(c, q, EPS/(float) S), 1.0f/sqrtf((float) S));
        k = ggml_scale(c, ggml_rms_norm(c, k, EPS/(float) S), 1.0f/sqrtf((float) S));
        // only the last node of each backend fusion is an output
        prep = { q, k, conv, beta, gate_out };
        for (ggml_tensor * t : prep) {
            ggml_set_output(t);
        }
    }

    // delta net
    ggml_tensor * out;
    if (fuse & FUSE_GDN1) {
        out = n_t == 1 ? ggml_qwen35_try_gdn1(c, q, k, v, gate, beta, st.s, ids, cell_of(st.s)) :
                         ggml_q35moe_try_gdnn(c, q, k, v, gate, beta, st.s, ids, cell_of(st.s), N_CELLS);
        fused_op(out, n_t == 1 ? ggml_qwen35_is_gdn1(out) : ggml_q35moe_is_gdnn(out));
    } else {
        // build_rs() and build_recurrent_attn() with snapshots
        ggml_tensor * state = ggml_get_rows(c, st.s, ids);
        ggml_build_forward_expand(gf, state);
        state = ggml_reshape_4d(c, state, S, S, H, 1);
        ggml_tensor * res = gated_delta_net_slots(c, q, k, v, gate, beta, state, K);
        const int64_t n_written = std::min<int64_t>(n_t, K);
        ggml_tensor * src = ggml_view_3d(c, res, D_S, 1, n_written, D_S*fs, D_S*fs, (size_t) VAL*n_t*fs);
        ggml_tensor * dst = ggml_view_3d(c, st.s, D_S, 1, n_written, st.s->nb[1], N_CELLS*st.s->nb[1], in.cell*st.s->nb[1]);
        ggml_build_forward_expand(gf, ggml_cpy(c, src, dst));
        out = ggml_view_4d(c, res, S, H, n_t, 1, S*fs, VAL*fs, (size_t) VAL*n_t*fs, 0);
    }

    // gated norm, as in build_norm_gated()
    ggml_tensor * z_2d = ggml_reshape_4d(c, z, S, H, n_t, 1);
    ggml_tensor * post;
    if (fuse & FUSE_POST1) {
        post = ggml_qwen35_try_post1(c, out, m.norm_w, z_2d, EPS);
        fused_op(post, ggml_qwen35_is_post1(post));
    } else {
        post = ggml_mul(c, ggml_mul(c, ggml_rms_norm(c, out, EPS), m.norm_w), ggml_silu(c, z_2d));
        ggml_set_output(post);
    }
    ggml_build_forward_expand(gf, post);
    // the delta net output is a view of the op result in the stock graph: read it through a copy
    ggml_tensor * out_copy = ggml_cont(c, out);
    ggml_set_output(out_copy);
    ggml_build_forward_expand(gf, out_copy);

    ggml_gallocr_t ga = ggml_gallocr_new(ggml_backend_get_default_buffer_type(be));
    check(ggml_gallocr_alloc_graph(ga, gf), "alloc");
    const int32_t row = in.row;
    ggml_backend_tensor_set(x,    in.x.data(), 0, in.x.size()*fs);
    ggml_backend_tensor_set(ids,  &row,        0, sizeof(row));
    ggml_backend_tensor_set(st.r, in.r.data(), 0, in.r.size()*fs);
    ggml_backend_tensor_set(st.s, in.s.data(), 0, in.s.size()*fs);
    check(ggml_backend_graph_compute(be, gf) == GGML_STATUS_SUCCESS, "compute");

    std::vector<float> res;
    auto append = [&](const ggml_tensor * t, size_t offs, size_t n) {
        res.resize(res.size() + n);
        ggml_backend_tensor_get(t, res.data() + res.size() - n, offs*fs, n*fs);
    };
    // the fused op and the stock SiLU node hold C values per token, the stock norms hold the q and k heads only
    const bool   prep_fused = fuse & FUSE_PREP1;
    const size_t s_qk       = prep_fused ? C : KEY;
    for (int t = 0; t < n_t; ++t) {
        append(prep[0], t*s_qk, KEY);
    }
    for (int t = 0; t < n_t; ++t) {
        append(prep_fused ? prep[0] : prep[1], t*s_qk + (prep_fused ? KEY : 0), KEY);
    }
    for (int t = 0; t < n_t; ++t) {
        append(prep_fused ? prep[0] : prep[2], (size_t) t*C + 2*KEY, VAL);
    }
    if (prep_fused) {
        append(prep[0], (size_t) C*n_t, 2*H*n_t);
    } else {
        append(prep[3], 0, H*n_t);
        append(prep[4], 0, H*n_t);
    }
    append(out_copy, 0, (size_t) VAL*n_t);
    append(post, 0,     (size_t) VAL*n_t);
    append(st.r, 0,     (size_t) D_R*N_ROWS);
    append(st.s, 0,     (size_t) D_S*N_ROWS);

    ggml_gallocr_free(ga);
    ggml_free(c);
    return res;
}

// 1 to ggml_q35moe_gdn_few_max() tokens in a cache with rollback slots, returns the number of values that differ
static long run_shape_keep(const shape & sh, ggml_backend_t hip, ggml_backend_t cpu, double & worst_cpu) {
    const int N = sh.n;
    std::mt19937 rng(4096);
    std::mt19937 rng_cpu = rng;
    const model m_hip = make_model(sh, hip, rng);
    const model m_cpu = make_model(sh, cpu, rng_cpu);
    const states_keep st_hip = make_states_keep(hip);
    const states_keep st_cpu = make_states_keep(cpu);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    // {slot of the state row, cell of the state row, cell of the batch}: no rollback, rollbacks into rows that the batch writes,
    // the state of another cell, a slot of another cell
    static const int rows[][3] = { {0, 1, 1}, {1, 2, 2}, {3, 0, 0}, {0, 0, 2}, {2, 1, 0}, {4, 1, 1} };
    const std::vector<int> modes = { FUSE_PREP1, FUSE_GDN1, FUSE_POST1, FUSE_PREP1 | FUSE_GDN1 | FUSE_POST1 };

    long n_diff = 0;
    int  rep    = 0;
    ggml_log_set(gdn8_log, nullptr);
    for (int n_t = 1; n_t <= ggml_q35moe_gdn_few_max(); ++n_t) {
        size_t seg_n[N_SEG_KEEP];
        seg_keep_sizes(n_t, seg_n);
        for (const auto & rc : rows) {
            inputs in;
            in.x.resize((size_t) N*n_t); in.r.resize((size_t) D_R*N_ROWS); in.s.resize((size_t) D_S*N_ROWS);
            in.row  = rc[0]*N_CELLS + rc[1];
            in.cell = rc[2];
            const float amp_s = 0.05f*std::exp(nd(rng));
            for (auto & val : in.x) { val = nd(rng); }
            for (auto & val : in.r) { val = nd(rng); }
            for (auto & val : in.s) { val = amp_s*nd(rng); }

            const auto ref = run_keep(m_hip, st_hip, 0, in, n_t);
            for (int mode : modes) {
                const auto res = run_keep(m_hip, st_hip, mode, in, n_t);
                check(res.size() == ref.size(), "result size");
                size_t offs = 0;
                std::printf("%s keep tokens %d row %d cell %d fused %d:", sh.name, n_t, in.row, in.cell, mode);
                for (int seg = 0; seg < N_SEG_KEEP; ++seg) {
                    long diff = 0;
                    for (size_t i = 0; i < seg_n[seg]; ++i) {
                        check(std::isfinite(ref[offs + i]) && std::isfinite(res[offs + i]), "finite");
                        diff += std::memcmp(&ref[offs + i], &res[offs + i], sizeof(float)) != 0;
                    }
                    std::printf(" %s %ld/%zu", SEG_KEEP_NAME[seg], diff, seg_n[seg]);
                    n_diff += diff;
                    offs   += seg_n[seg];
                }
                std::printf("\n");
            }

            // CPU: the callbacks against the stock ops with the same products, one case per token count
            if (rep % 6 == 1) {
                const auto ref_cpu = run_keep(m_cpu, st_cpu, 0, in, n_t);
                const auto res_cpu = run_keep(m_cpu, st_cpu, FUSE_PREP1 | FUSE_GDN1 | FUSE_POST1, in, n_t);
                size_t offs = 0;
                for (int seg = 0; seg < N_SEG_KEEP; ++seg) {
                    double amax = 0.0, dmax = 0.0;
                    for (size_t i = 0; i < seg_n[seg]; ++i) {
                        amax = std::max(amax, (double) std::fabs(ref_cpu[offs + i]));
                        dmax = std::max(dmax, (double) std::fabs(ref_cpu[offs + i] - res_cpu[offs + i]));
                    }
                    std::printf("%s keep tokens %d cpu callbacks, %s: max|ref| %.4f, max diff %.3e\n", sh.name, n_t, SEG_KEEP_NAME[seg], amax, dmax);
                    worst_cpu = std::max(worst_cpu, dmax/amax);
                    offs += seg_n[seg];
                }
            }
            rep++;
        }
    }
    ggml_log_set(nullptr, nullptr);
    return n_diff;
}

// The conv state store of a prompt batch in a cache with rollback slots: build_conv_state_store() on the concat tensor against
// one copy per slot from qkv_mixed (the CONVPF path of qwen35moe), returns the number of values that differ
static long run_store_keep(ggml_backend_t be) {
    constexpr int N_T = 40;
    const size_t  fs  = sizeof(float);
    const int64_t K   = N_SLOTS;
    const states_keep st = make_states_keep(be);
    std::mt19937 rng(2048);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    std::vector<float> qkv_data((size_t) C*N_T), r_data((size_t) D_R*N_ROWS);
    for (auto & val : qkv_data) { val = nd(rng); }
    for (auto & val : r_data)   { val = nd(rng); }

    long n_diff = 0;
    for (int cell = 0; cell < N_CELLS; ++cell) {
        std::vector<float> res[2];
        for (int fused = 0; fused < 2; ++fused) {
            ggml_context * c  = ggml_init({64*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true});
            ggml_cgraph *  gf = ggml_new_graph(c);
            ggml_tensor * qkv  = ggml_new_tensor_3d(c, GGML_TYPE_F32, C, N_T, 1); ggml_set_input(qkv);
            ggml_tensor * past = ggml_new_tensor_3d(c, GGML_TYPE_F32, N_CONV - 1, C, 1); ggml_set_input(past);
            if (fused) {
                for (int64_t slot = 0; slot < K; ++slot) {
                    ggml_tensor * last = ggml_view_3d(c, qkv, C, N_CONV - 1, 1, qkv->nb[1], qkv->nb[2], (N_T - slot - (N_CONV - 1))*qkv->nb[1]);
                    ggml_tensor * row  = ggml_view_2d(c, st.r, D_R, 1, st.r->nb[1], (slot*N_CELLS + cell)*st.r->nb[1]);
                    ggml_build_forward_expand(gf, ggml_cpy(c, ggml_transpose(c, last), row));
                }
            } else {
                ggml_tensor * conv_x = ggml_concat(c, past, ggml_transpose(c, qkv), 0);
                ggml_tensor * order  = ggml_cast(c, ggml_scale_bias(c, ggml_arange(c, 0.0f, (float) K, 1.0f), -1.0f, (float) (K - 1)), GGML_TYPE_I32);
                ggml_tensor * windows = ggml_view_4d(c, conv_x, N_CONV - 1, K, C, 1, fs, conv_x->nb[1], conv_x->nb[2], (N_T - (K - 1))*fs);
                ggml_tensor * slots   = ggml_view_4d(c, st.r, N_CONV - 1, K, C, 1, N_CELLS*st.r->nb[1], (N_CONV - 1)*fs, st.r->nb[1], cell*st.r->nb[1]);
                ggml_build_forward_expand(gf, ggml_set_rows(c, slots, windows, order));
            }
            ggml_gallocr_t ga = ggml_gallocr_new(ggml_backend_get_default_buffer_type(be));
            check(ggml_gallocr_alloc_graph(ga, gf), "alloc");
            ggml_backend_tensor_set(qkv,  qkv_data.data(), 0, qkv_data.size()*fs);
            ggml_backend_tensor_set(st.r, r_data.data(),   0, r_data.size()*fs);
            if (!fused) {
                ggml_backend_tensor_set(past, r_data.data(), 0, D_R*fs);
            }
            check(ggml_backend_graph_compute(be, gf) == GGML_STATUS_SUCCESS, "compute");
            res[fused].resize(r_data.size());
            ggml_backend_tensor_get(st.r, res[fused].data(), 0, r_data.size()*fs);
            ggml_gallocr_free(ga);
            ggml_free(c);
        }
        long diff = 0, changed = 0;
        for (size_t i = 0; i < r_data.size(); ++i) {
            diff    += std::memcmp(&res[0][i], &res[1][i], sizeof(float)) != 0;
            changed += std::memcmp(&res[0][i], &r_data[i], sizeof(float)) != 0;
        }
        std::printf("conv state store, %d tokens, cell %d: %ld/%zu differ, the stock store changed %ld values\n", N_T, cell, diff, r_data.size(), changed);
        check(changed > (long) D_R*(N_SLOTS - 1), "the stock store must write all slots");
        n_diff += diff;
    }
    return n_diff;
}

// The conv op (ggml_qwen35_try_convpf) against the stock graph of qwen35: CONCAT of the conv state and the transposed input, SSM_CONV, SILU.
// 3 to 33 tokens, the input contiguous and a view of a wider tensor (a row stride); returns the number of values that differ
static long run_convpf_small(ggml_backend_t be) {
    const size_t fs = sizeof(float);
    std::mt19937 rng(3072);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> w_data((size_t) N_CONV*C), past_data((size_t) (N_CONV - 1)*C);
    for (auto & val : w_data)    { val = 0.5f*nd(rng); }
    for (auto & val : past_data) { val = nd(rng); }

    long n_diff = 0;
    for (const int n_t : { 3, 4, 5, 6, 8, 9, 12, 16, 31, 32, 33 }) {
        for (const int64_t pad : { 0, 256 }) {
            std::vector<float> x_data((size_t) (C + pad)*n_t);
            for (auto & val : x_data) { val = nd(rng); }
            std::vector<float> res[2];
            for (int fused = 0; fused < 2; ++fused) {
                ggml_context * c  = ggml_init({32*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true});
                ggml_cgraph *  gf = ggml_new_graph(c);
                ggml_tensor * xin  = ggml_new_tensor_2d(c, GGML_TYPE_F32, C + pad, n_t); ggml_set_input(xin);
                ggml_tensor * past = ggml_new_tensor_2d(c, GGML_TYPE_F32, N_CONV - 1, C); ggml_set_input(past);
                ggml_tensor * w    = ggml_new_tensor_2d(c, GGML_TYPE_F32, N_CONV, C); ggml_set_input(w);
                ggml_tensor * x    = ggml_view_2d(c, xin, C, n_t, xin->nb[1], 0);
                ggml_tensor * out  = nullptr;
                if (fused) {
                    out = ggml_qwen35_try_convpf(c, x, past, w);
                    check(out != nullptr, "convpf op");
                } else {
                    ggml_tensor * conv_x = ggml_concat(c, ggml_reshape_3d(c, past, N_CONV - 1, C, 1), ggml_transpose(c, x), 0);
                    out = ggml_silu(c, ggml_ssm_conv(c, conv_x, w));
                }
                ggml_set_output(out);
                ggml_build_forward_expand(gf, out);
                ggml_gallocr_t ga = ggml_gallocr_new(ggml_backend_get_default_buffer_type(be));
                check(ggml_gallocr_alloc_graph(ga, gf), "alloc");
                ggml_backend_tensor_set(xin,  x_data.data(),    0, x_data.size()*fs);
                ggml_backend_tensor_set(past, past_data.data(), 0, past_data.size()*fs);
                ggml_backend_tensor_set(w,    w_data.data(),    0, w_data.size()*fs);
                check(ggml_backend_graph_compute(be, gf) == GGML_STATUS_SUCCESS, "compute");
                res[fused].resize((size_t) C*n_t);
                ggml_backend_tensor_get(out, res[fused].data(), 0, res[fused].size()*fs);
                ggml_gallocr_free(ga);
                ggml_free(c);
            }
            long diff = 0;
            for (size_t i = 0; i < res[0].size(); ++i) {
                diff += std::memcmp(&res[0][i], &res[1][i], fs) != 0;
            }
            std::printf("conv op, %2d tokens, row stride %lld: %ld/%zu differ\n", n_t, (long long) (C + pad), diff, res[0].size());
            n_diff += diff;
        }
    }
    return n_diff;
}

// The delta net of a prompt batch as build_recurrent_attn() builds it for one slot, with the state copy into the cache.
// mark: 0 the stock node; ggml_gdnpf_model_*: the node gets the mark of that graph; minus a model: the mark of a model whose entry is off,
// set by hand, the node must not take the kernel. k_slots > 1: the stock node with rollback slots. qk_view: q and k are views of the conv output
// (row stride C, as with the convl2 entries), qk is then unused. Returns the attention output followed by the whole state cache
static std::vector<float> run_gdn_prompt(ggml_backend_t be, const states_keep & st, const int32_t mark, const int64_t k_slots, const int n_t, const int n_seqs,
        const int cell, const bool qk_view, const std::vector<float> & qk, const std::vector<float> & conv, const std::vector<float> & gb,
        const std::vector<float> & s0, const std::vector<float> & s_all) {
    const size_t   fs = sizeof(float);
    ggml_context * c  = ggml_init({64*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true});
    ggml_cgraph *  gf = ggml_new_graph(c);
    ggml_tensor * cv   = ggml_new_tensor_3d(c, GGML_TYPE_F32, C, n_t, n_seqs);      ggml_set_input(cv);
    ggml_tensor * q    = qk_view ? ggml_view_4d(c, cv, S, H_K, n_t, n_seqs, S*fs, C*fs, C*fs*n_t, 0) : ggml_new_tensor_4d(c, GGML_TYPE_F32, S, H_K, n_t, n_seqs);
    ggml_tensor * k    = qk_view ? ggml_view_4d(c, cv, S, H_K, n_t, n_seqs, S*fs, C*fs, C*fs*n_t, KEY*fs) : ggml_new_tensor_4d(c, GGML_TYPE_F32, S, H_K, n_t, n_seqs);
    if (!qk_view) {
        ggml_set_input(q);
        ggml_set_input(k);
    }
    ggml_tensor * g    = ggml_new_tensor_4d(c, GGML_TYPE_F32, 1, H, n_t, n_seqs);   ggml_set_input(g);
    ggml_tensor * b    = ggml_new_tensor_4d(c, GGML_TYPE_F32, 1, H, n_t, n_seqs);   ggml_set_input(b);
    ggml_tensor * s    = ggml_new_tensor_4d(c, GGML_TYPE_F32, S, S, H, n_seqs);     ggml_set_input(s);
    // v is a part of the conv output, as in build_layer_attn_linear()
    ggml_tensor * v    = ggml_view_4d(c, cv, S, H, n_t, n_seqs, S*fs, C*fs, C*fs*n_t, 2*KEY*fs);
    ggml_tensor * gdn  = gated_delta_net_slots(c, q, k, v, g, b, s, k_slots);
    if (mark > 0) {
        if (mark == ggml_gdnpf_model_qwen35) {
            ggml_qwen35_gdnpf_mark(gdn);
        } else {
            ggml_q35moe_gdnpf_mark(gdn);
        }
        check(ggml_q35moe_gdnpf_model(gdn) == mark, "the node must take the mark of its model");
    } else if (mark < 0) {
        gdn->op_params[ggml_q35moe_gdnpf_slot_mark] = -mark;
        check(!ggml_q35moe_is_gdnpf(gdn), "the mark of a model whose entry is off must not act");
    }
    const int64_t n_written = std::min<int64_t>(n_t, k_slots);
    ggml_tensor * src = ggml_view_3d(c, gdn, D_S, n_seqs, n_written, D_S*fs, D_S*fs*n_seqs, (size_t) VAL*n_t*n_seqs*fs);
    ggml_tensor * dst = k_slots == 1 ?
        ggml_view_2d(c, st.s, D_S, n_seqs, st.s->nb[1], cell*st.s->nb[1]) :
        ggml_view_3d(c, st.s, D_S, n_seqs, n_written, st.s->nb[1], N_CELLS*st.s->nb[1], cell*st.s->nb[1]);
    ggml_build_forward_expand(gf, ggml_cpy(c, src, dst));
    ggml_tensor * out = ggml_cont(c, ggml_view_4d(c, gdn, S, H, n_t, n_seqs, S*fs, VAL*fs, VAL*fs*n_t, 0));
    ggml_set_output(out);
    ggml_build_forward_expand(gf, out);

    ggml_gallocr_t ga = ggml_gallocr_new(ggml_backend_get_default_buffer_type(be));
    check(ggml_gallocr_alloc_graph(ga, gf), "alloc");
    if (!qk_view) {
        ggml_backend_tensor_set(q, qk.data(),                     0, ggml_nbytes(q));
        ggml_backend_tensor_set(k, qk.data() + ggml_nelements(q), 0, ggml_nbytes(k));
    }
    ggml_backend_tensor_set(cv,   conv.data(),               0, ggml_nbytes(cv));
    ggml_backend_tensor_set(g,    gb.data(),                 0, ggml_nbytes(g));
    ggml_backend_tensor_set(b,    gb.data() + ggml_nelements(g), 0, ggml_nbytes(b));
    ggml_backend_tensor_set(s,    s0.data(),                 0, ggml_nbytes(s));
    ggml_backend_tensor_set(st.s, s_all.data(),              0, ggml_nbytes(st.s));
    check(ggml_backend_graph_compute(be, gf) == GGML_STATUS_SUCCESS, "compute");
    std::vector<float> res((size_t) ggml_nelements(out) + s_all.size());
    ggml_backend_tensor_get(out,  res.data(),                       0, ggml_nbytes(out));
    ggml_backend_tensor_get(st.s, res.data() + ggml_nelements(out), 0, ggml_nbytes(st.s));
    ggml_gallocr_free(ga);
    ggml_free(c);
    return res;
}

// qwen35moe.gdnpf, qwen35.gdnpf: the marked node against the stock node with one slot (all bits) and against the stock node with rollback slots
// (attention output and slot 0), on the device; the stock node on the CPU is the reference for the size of the values.
// The two models have the same delta net shapes. If the entry of the model is off, the node gets its mark by hand and must run the stock kernel.
// With GGML_KPERF_TRACE the marked node must launch the kernel (QWEN35_GDNPF_HIT) and its gdnpf_order form (*_GDNPF_ORDER_HIT) once
static int gdnpf_hits = 0, gdnpf_order_hits = 0;

static void gdnpf_log(ggml_log_level, const char * text, void *) {
    gdnpf_hits       += std::strstr(text, "QWEN35_GDNPF_HIT") != nullptr;
    gdnpf_order_hits += std::strstr(text, "_GDNPF_ORDER_HIT") != nullptr;
    std::fputs(text, stderr);
}

static long run_gdnpf(ggml_backend_t hip, ggml_backend_t cpu, double & worst_cpu, const int32_t model) {
    const bool qwen35 = model == ggml_gdnpf_model_qwen35;
    const bool on     = qwen35 ? ggml_qwen35_gdnpf_enabled() : ggml_q35moe_gdnpf_enabled();
    const char * name = qwen35 ? "qwen35" : "qwen35moe";
    const ggml_kperf order = qwen35 ? GGML_KPERF_QWEN35_GDNPF_ORDER : GGML_KPERF_QWEN35MOE_GDNPF_ORDER;
    // qwen35moe has no trace of its own for the kernel
    const bool trace       = qwen35 && ggml_kperf_trace(GGML_KPERF_QWEN35_GDNPF);
    const bool trace_order = ggml_kperf_trace(order);
    const states_keep st     = make_states_keep(hip);
    const states_keep st_cpu = make_states_keep(cpu);
    std::mt19937 rng(4096);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::uniform_real_distribution<float> ud(0.0f, 1.0f);
    struct tcase { int n_t, n_seqs, cell; bool qk_view; };
    const tcase cases[] = { { 512, 1, 0, false }, { 508, 1, 1, false }, { 5, 1, 2, false }, { 6, 1, 0, false }, { 33, 1, 1, false }, { 129, 1, 2, false },
        { 2, 1, 0, false }, { 64, 2, 0, false }, { 37, 2, 1, false }, { 33, 1, 2, true }, { 512, 1, 1, true } };
    ggml_log_set(gdnpf_log, nullptr);
    long n_diff = 0;
    for (const tcase & tc : cases) {
        const size_t n_qk = (size_t) KEY*tc.n_t*tc.n_seqs;
        std::vector<float> qk(2*n_qk), conv((size_t) C*tc.n_t*tc.n_seqs), gb((size_t) 2*H*tc.n_t*tc.n_seqs), s0((size_t) D_S*tc.n_seqs), s_all((size_t) D_S*N_ROWS);
        // q and k are unit vectors per head, the gate is negative, beta is a sigmoid
        for (size_t i = 0; i < qk.size(); i += S) {
            float n2 = 0.0f;
            for (int j = 0; j < S; ++j) { qk[i + j] = nd(rng); n2 += qk[i + j]*qk[i + j]; }
            for (int j = 0; j < S; ++j) { qk[i + j] /= std::sqrt(n2); }
        }
        for (auto & val : conv)  { val = nd(rng); }
        for (size_t i = 0; i < gb.size(); ++i) { gb[i] = i < gb.size()/2 ? -4.0f*ud(rng)*ud(rng) : ud(rng); }
        for (auto & val : s0)    { val = 0.1f*nd(rng); }
        for (auto & val : s_all) { val = nd(rng); }
        if (tc.qk_view) {
            // the unit vectors of q and k in the first 2*KEY channels of each conv output row
            for (size_t r = 0; r < (size_t) tc.n_t*tc.n_seqs; ++r) {
                std::memcpy(&conv[r*C],       &qk[r*KEY],        KEY*sizeof(float));
                std::memcpy(&conv[r*C + KEY], &qk[n_qk + r*KEY], KEY*sizeof(float));
            }
        }

        const std::vector<float> ref  = run_gdn_prompt(hip, st, 0, 1, tc.n_t, tc.n_seqs, tc.cell, tc.qk_view, qk, conv, gb, s0, s_all);
        const int hits0 = gdnpf_hits, order0 = gdnpf_order_hits;
        const std::vector<float> got  = run_gdn_prompt(hip, st, on ? model : -model, 1, tc.n_t, tc.n_seqs, tc.cell, tc.qk_view, qk, conv, gb, s0, s_all);
        const int hits = gdnpf_hits - hits0, order_hits = gdnpf_order_hits - order0;
        const std::vector<float> keep = run_gdn_prompt(hip, st, 0, N_SLOTS, tc.n_t, tc.n_seqs, tc.cell, tc.qk_view, qk, conv, gb, s0, s_all);
        const std::vector<float> host = run_gdn_prompt(cpu, st_cpu, 0, 1, tc.n_t, tc.n_seqs, tc.cell, tc.qk_view, qk, conv, gb, s0, s_all);
        if (trace) {
            check(hits == (on ? 1 : 0), "the marked node must launch the kernel once while the entry is on");
        }
        if (trace_order) {
            check(order_hits == (on && ggml_kperf_on(order) ? 1 : 0), "the marked node must take gdnpf_order once while the entries are on");
        }
        const size_t n_out = (size_t) VAL*tc.n_t*tc.n_seqs;
        long diff = 0, diff_keep = 0, changed = 0;
        double err = 0.0, norm = 0.0;
        for (size_t i = 0; i < ref.size(); ++i) {
            diff += std::memcmp(&ref[i], &got[i], sizeof(float)) != 0;
            err  += ((double) got[i] - host[i])*((double) got[i] - host[i]);
            norm += (double) host[i]*host[i];
        }
        // rows of slot 0 and the attention output of the node with rollback slots; the other rows of the one-slot store must keep their values
        for (size_t i = 0; i < n_out + (size_t) D_S*N_CELLS; ++i) {
            diff_keep += std::memcmp(&keep[i], &got[i], sizeof(float)) != 0;
        }
        for (size_t i = 0; i < s_all.size(); ++i) {
            const bool written = i >= (size_t) D_S*tc.cell && i < (size_t) D_S*(tc.cell + tc.n_seqs);
            changed += !written && std::memcmp(&got[n_out + i], &s_all[i], sizeof(float)) != 0;
        }
        const double rel = std::sqrt(err/norm);
        worst_cpu = std::max(worst_cpu, rel);
        std::printf("delta net prompt kernel %s%s, %d tokens, %d sequences, cell %d%s: %ld/%zu differ from the stock node, %ld from slot 0 of the node with %d slots, "
                "%ld values outside the cell changed, cpu reference error %.2e, launches %s, order %s\n", name, on ? "" : " (entry off, stock kernel)", tc.n_t,
                tc.n_seqs, tc.cell, tc.qk_view ? ", q/k views of the conv output" : "", diff, ref.size(), diff_keep, N_SLOTS, changed, rel,
                trace ? std::to_string(hits).c_str() : "(no trace)", trace_order ? std::to_string(order_hits).c_str() : "(no trace)");
        n_diff += diff + diff_keep + changed;
    }
    ggml_log_set(nullptr, nullptr);
    return n_diff;
}

// qwen35.convl2, qwen35moe.convl2: the conv op of a prompt batch and the L2 norms of q and k after it, as the graphs build them.
// model 0: the stock nodes (convpf, RMS_NORM and SCALE of build_gdn_l2_norm); else the convpf op of that model with the norms (the graph falls back
// to the stock nodes if the entry is off). Returns q and k after the norm, v and the conv state store
static std::vector<float> run_convl2_graph(ggml_backend_t be, const int n_t, const int stride, const int32_t model,
        const std::vector<float> & cur_d, const std::vector<float> & past_d, const std::vector<float> & w_d) {
    const size_t   fs = sizeof(float);
    ggml_context * c  = ggml_init({64*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true});
    ggml_cgraph *  gf = ggml_new_graph(c);
    ggml_tensor * cur_all = ggml_new_tensor_2d(c, GGML_TYPE_F32, stride, n_t);     ggml_set_input(cur_all);
    ggml_tensor * past    = ggml_new_tensor_2d(c, GGML_TYPE_F32, N_CONV - 1, C);   ggml_set_input(past);
    ggml_tensor * w       = ggml_new_tensor_2d(c, GGML_TYPE_F32, N_CONV, C);       ggml_set_input(w);
    ggml_tensor * state   = ggml_new_tensor_1d(c, GGML_TYPE_F32, D_R);             ggml_set_input(state);
    ggml_tensor * cur     = ggml_view_2d(c, cur_all, C, n_t, cur_all->nb[1], 0);
    ggml_tensor * conv    = model ? ggml_qwen35_try_convpf_l2(c, cur, past, w, 2*KEY, EPS/(float) S, 1.0f/sqrtf((float) S), model) : nullptr;
    const bool    l2      = conv != nullptr;
    if (!l2) {
        conv = ggml_qwen35_try_convpf(c, cur, past, w);
    }
    check(conv != nullptr, "the conv op");
    ggml_build_forward_expand(gf, conv);
    auto qk = [&](size_t offs) {
        ggml_tensor * x = ggml_view_4d(c, conv, S, H_K, n_t, 1, S*fs, C*fs, C*fs*n_t, offs);
        // build_gdn_l2_norm()
        ggml_tensor * y = l2 ? ggml_cont(c, x) : ggml_scale(c, ggml_rms_norm(c, x, EPS/(float) S), 1.0f/sqrtf((float) S));
        ggml_set_output(y);
        ggml_build_forward_expand(gf, y);
        return y;
    };
    ggml_tensor * qn = qk(0);
    ggml_tensor * kn = qk((size_t) KEY*fs);
    ggml_tensor * last = ggml_view_2d(c, cur, C, N_CONV - 1, cur->nb[1], (n_t - (N_CONV - 1))*cur->nb[1]);
    ggml_build_forward_expand(gf, ggml_cpy(c, ggml_transpose(c, last), ggml_view_2d(c, state, N_CONV - 1, C, (N_CONV - 1)*fs, 0)));
    ggml_tensor * vo = ggml_cont(c, ggml_view_4d(c, conv, S, H, n_t, 1, S*fs, C*fs, C*fs*n_t, (size_t) 2*KEY*fs));
    ggml_set_output(vo);
    ggml_build_forward_expand(gf, vo);

    ggml_gallocr_t ga = ggml_gallocr_new(ggml_backend_get_default_buffer_type(be));
    check(ggml_gallocr_alloc_graph(ga, gf), "alloc");
    ggml_backend_tensor_set(cur_all, cur_d.data(),  0, ggml_nbytes(cur_all));
    ggml_backend_tensor_set(past,    past_d.data(), 0, ggml_nbytes(past));
    ggml_backend_tensor_set(w,       w_d.data(),    0, ggml_nbytes(w));
    ggml_backend_tensor_set(state,   past_d.data(), 0, ggml_nbytes(state));
    check(ggml_backend_graph_compute(be, gf) == GGML_STATUS_SUCCESS, "compute");
    std::vector<float> res;
    for (ggml_tensor * t : { qn, kn, vo, state }) {
        const size_t n0 = res.size();
        res.resize(n0 + ggml_nelements(t));
        ggml_backend_tensor_get(t, res.data() + n0, 0, ggml_nbytes(t));
    }
    ggml_gallocr_free(ga);
    ggml_free(c);
    return res;
}

static int convl2_hits = 0;

static void convl2_log(ggml_log_level, const char * text, void *) {
    convl2_hits += std::strstr(text, "_CONVL2_HIT") != nullptr;
    std::fputs(text, stderr);
}

// qwen35.convl2, qwen35moe.convl2: the op with the norms against the stock nodes (all bits, on the device); on the CPU the callback with the norms
// for the size of the values. Both models have the same head layout (16 q and k heads of 128, 32 v heads). With GGML_KPERF_TRACE on for an entry
// the kernel with the norms must run once per graph of that model while the entry is on
static long run_convl2(ggml_backend_t hip, ggml_backend_t cpu, double & worst_cpu) {
    struct tcase { int n_t, pad; };
    const tcase cases[] = { { 32, 0 }, { 33, 64 }, { 64, 0 }, { 129, 64 }, { 512, 0 } };
    std::mt19937 rng(1024);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> past((size_t) (N_CONV - 1)*C), w((size_t) N_CONV*C);
    for (auto & val : past) { val = nd(rng); }
    for (auto & val : w)    { val = 0.5f*nd(rng); }
    ggml_log_set(convl2_log, nullptr);
    long n_diff = 0;
    for (const int32_t model : { ggml_qwen35_convl2_model_qwen35, ggml_qwen35_convl2_model_qwen35moe }) {
        const bool qwen35 = model == ggml_qwen35_convl2_model_qwen35;
        const bool on     = qwen35 ? ggml_qwen35_convl2_enabled() : ggml_q35moe_convl2_enabled();
        const bool trace  = ggml_kperf_trace(qwen35 ? GGML_KPERF_QWEN35_CONVL2 : GGML_KPERF_QWEN35MOE_CONVL2);
        for (const tcase & tc : cases) {
            const int stride = C + tc.pad;
            std::vector<float> cur((size_t) stride*tc.n_t);
            for (auto & val : cur) { val = nd(rng); }
            const std::vector<float> ref  = run_convl2_graph(hip, tc.n_t, stride, 0, cur, past, w);
            const int hits0 = convl2_hits;
            const std::vector<float> got  = run_convl2_graph(hip, tc.n_t, stride, model, cur, past, w);
            const int hits = convl2_hits - hits0;
            const std::vector<float> host = run_convl2_graph(cpu, tc.n_t, stride, model, cur, past, w);
            check(ref.size() == got.size() && ref.size() == host.size(), "result size");
            long diff = 0;
            double err = 0.0, norm = 0.0;
            for (size_t i = 0; i < ref.size(); ++i) {
                check(std::isfinite(got[i]), "finite");
                diff += std::memcmp(&ref[i], &got[i], sizeof(float)) != 0;
                err  += ((double) got[i] - host[i])*((double) got[i] - host[i]);
                norm += (double) host[i]*host[i];
            }
            const double rel = std::sqrt(err/norm);
            worst_cpu = std::max(worst_cpu, rel);
            std::printf("conv with the q/k norms %s%s, %d tokens, row stride %d: %ld/%zu differ from the stock nodes, kernel with the norms runs %s, cpu reference error %.2e\n",
                    qwen35 ? "qwen35" : "qwen35moe", on ? "" : " (entry off)", tc.n_t, stride, diff, ref.size(), trace ? std::to_string(hits).c_str() : "(no trace)", rel);
            if (trace) {
                check(hits == (on ? 1 : 0), "the kernel with the norms must run once per graph of the model");
            }
            n_diff += diff;
        }
    }
    ggml_log_set(nullptr, nullptr);
    return n_diff;
}

// qwen35moe.mvsharen and qwen35moe.ban: the products of 2 to 5 tokens with one input (mvsharen with qwen35moe.mv8: 2 to 8, ban: 2 to ggml_q35moe_gdn_few_max()), the fused ops against one stock MUL_MAT per matrix
// (all bits, on the device; the CPU callbacks against the stock ops on the CPU). Q8_0 sets of the linear attention (qkv, z) and of the
// attention (q with gate, k, v), F32 beta and alpha. Returns the number of values that differ
static long run_products_few(ggml_backend_t hip, ggml_backend_t cpu) {
    constexpr int N = 2048;
    struct mset { const char * name; ggml_type type; int n_w; int rows[3]; bool fused_f32; };
    const mset sets[] = {
        { "qkv z",   GGML_TYPE_Q8_0, 2, { C, VAL, 0 },   false },
        { "q k v",   GGML_TYPE_Q8_0, 3, { 8192, 512, 512 }, false },
        { "beta alpha", GGML_TYPE_F32, 2, { H, H, 0 }, true },
    };
    std::mt19937 rng(8192);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    long n_diff = 0;
    for (const mset & ms : sets) {
        if (ms.fused_f32 ? !ggml_q35moe_ban_enabled() : !ggml_q35moe_mvsharen_enabled()) {
            continue;
        }
        std::vector<std::vector<float>> wdata(ms.n_w);
        for (int j = 0; j < ms.n_w; ++j) {
            wdata[j].resize((size_t) N*ms.rows[j]);
            for (auto & val : wdata[j]) { val = 0.05f*nd(rng); }
        }
        const int n_t_max = ms.fused_f32 ? ggml_q35moe_gdn_few_max() : ggml_q35moe_mvsharen_ncols_max;
        for (int n_t = 2; n_t <= n_t_max; ++n_t) {
            std::vector<float> x((size_t) N*n_t);
            for (auto & val : x) { val = nd(rng); }
            if (!ms.fused_f32 && n_t > ggml_q35moe_mvsharen_ncols()) {
                // qwen35moe.mv8 off: no op for these columns
                ggml_context * c = ggml_init({8*ggml_tensor_overhead(), nullptr, true});
                ggml_tensor * w[3] = {};
                for (int j = 0; j < ms.n_w; ++j) {
                    w[j] = ggml_new_tensor_2d(c, ms.type, N, ms.rows[j]);
                }
                ggml_tensor * xt = ggml_new_tensor_2d(c, GGML_TYPE_F32, N, n_t);
                check(ggml_q35moe_try_mvsharen(c, w, ms.n_w, xt) == nullptr, "no mvsharen op above its column count");
                ggml_free(c);
                std::printf("products %s, %d tokens: no fused op (qwen35moe.mv8 off)\n", ms.name, n_t);
                continue;
            }
            std::vector<float> res[2][2];
            for (int dev = 0; dev < 2; ++dev) {
                ggml_backend_t be = dev == 0 ? hip : cpu;
                for (int fused = 0; fused < 2; ++fused) {
                    ggml_context * cw = ggml_init({8*ggml_tensor_overhead(), nullptr, true});
                    ggml_tensor * w[3] = {};
                    for (int j = 0; j < ms.n_w; ++j) {
                        w[j] = ggml_new_tensor_2d(cw, ms.type, N, ms.rows[j]);
                    }
                    ggml_backend_buffer_t bw = ggml_backend_alloc_ctx_tensors(cw, be);
                    ggml_backend_buffer_set_usage(bw, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
                    for (int j = 0; j < ms.n_w; ++j) {
                        if (ms.type == GGML_TYPE_F32) {
                            ggml_backend_tensor_set(w[j], wdata[j].data(), 0, ggml_nbytes(w[j]));
                        } else {
                            std::vector<uint8_t> q(ggml_nbytes(w[j]));
                            ggml_quantize_chunk(ms.type, wdata[j].data(), q.data(), 0, ms.rows[j], N, nullptr);
                            ggml_backend_tensor_set(w[j], q.data(), 0, q.size());
                        }
                    }
                    ggml_context * c  = ggml_init({32*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true});
                    ggml_cgraph *  gf = ggml_new_graph(c);
                    ggml_tensor * xt = ggml_new_tensor_2d(c, GGML_TYPE_F32, N, n_t); ggml_set_input(xt);
                    std::vector<ggml_tensor *> outs;
                    if (fused) {
                        ggml_tensor * op = ms.fused_f32 ? ggml_q35moe_try_mvfn(c, w, ms.n_w, xt) : ggml_q35moe_try_mvsharen(c, w, ms.n_w, xt);
                        check(op && (ms.fused_f32 ? ggml_q35moe_is_mvfn(op) : ggml_q35moe_is_mvsharen(op)), "the fused product op");
                        check(dev == 1 || ggml_backend_supports_op(be, op), "the backend must take the fused product op");
                        outs.push_back(op);
                    } else {
                        for (int j = 0; j < ms.n_w; ++j) {
                            outs.push_back(ggml_mul_mat(c, w[j], xt));
                        }
                    }
                    for (ggml_tensor * t : outs) {
                        ggml_set_output(t);
                        ggml_build_forward_expand(gf, t);
                    }
                    ggml_gallocr_t ga = ggml_gallocr_new(ggml_backend_get_default_buffer_type(be));
                    check(ggml_gallocr_alloc_graph(ga, gf), "alloc");
                    ggml_backend_tensor_set(xt, x.data(), 0, ggml_nbytes(xt));
                    ggml_log_set(gdn8_log, nullptr);
                    check(ggml_backend_graph_compute(be, gf) == GGML_STATUS_SUCCESS, "compute");
                    ggml_log_set(nullptr, nullptr);
                    // both layouts are the [rows of w[j], n_t] blocks one after the other
                    for (ggml_tensor * t : outs) {
                        const size_t n0 = res[dev][fused].size();
                        res[dev][fused].resize(n0 + ggml_nelements(t));
                        ggml_backend_tensor_get(t, res[dev][fused].data() + n0, 0, ggml_nbytes(t));
                    }
                    ggml_gallocr_free(ga);
                    ggml_free(c);
                    ggml_backend_buffer_free(bw);
                    ggml_free(cw);
                }
            }
            long diff = 0;
            double amax = 0.0, dmax = 0.0;
            check(res[0][0].size() == res[0][1].size() && res[1][0].size() == res[0][0].size(), "product sizes");
            for (size_t i = 0; i < res[0][0].size(); ++i) {
                check(std::isfinite(res[0][0][i]) && std::isfinite(res[0][1][i]), "finite");
                diff += std::memcmp(&res[0][0][i], &res[0][1][i], sizeof(float)) != 0;
                amax = std::max(amax, (double) std::fabs(res[1][0][i]));
                dmax = std::max(dmax, (double) std::fabs(res[1][0][i] - res[1][1][i]));
            }
            std::printf("products %s, %d tokens: %ld/%zu differ from the stock products; cpu callback max diff %.3e (max|ref| %.3f)\n",
                    ms.name, n_t, diff, res[0][0].size(), dmax, amax);
            // the stock CPU products quantize the input (Q8_0 weights), the callbacks take it as it is
            check(dmax/amax < (ms.fused_f32 ? 1e-3 : 5e-2), "cpu reference of the fused products is off");
            n_diff += diff;
        }
    }
    return n_diff;
}

//
// qwen35moe.gdn_replay: verification batches in replay form against the stock graph with snapshots (and against gdnn)
//

// a cache with rollback slots as in run_keep, and the pend rows of the replay form
struct states_replay {
    ggml_context *        ctx;
    ggml_backend_buffer_t buf;
    ggml_tensor *         s, * p;
};

static states_replay make_states_replay(ggml_backend_t be) {
    states_replay st;
    st.ctx = ggml_init({4*ggml_tensor_overhead(), nullptr, true});
    st.s   = ggml_new_tensor_2d(st.ctx, GGML_TYPE_F32, D_S, N_ROWS);
    st.p   = ggml_new_tensor_2d(st.ctx, GGML_TYPE_F32, ggml_q35moe_gdnr_pend_row(H, H_K), N_CELLS);
    st.buf = ggml_backend_alloc_ctx_tensors(st.ctx, be);
    check(st.buf != nullptr, "allocation");
    return st;
}

static void free_states_replay(const states_replay & st) {
    ggml_backend_buffer_free(st.buf);
    ggml_free(st.ctx);
}

// the delta net inputs of n_t tokens: q and k with unit rows, v, gate (log decay) and beta
struct gdn_inputs {
    std::vector<float> q, k, v, g, b;
};

static gdn_inputs make_gdn_inputs(std::mt19937 & rng, int n_t) {
    std::normal_distribution<float> nd(0.0f, 1.0f);
    gdn_inputs in;
    in.q.resize((size_t) KEY*n_t); in.k.resize((size_t) KEY*n_t); in.v.resize((size_t) VAL*n_t); in.g.resize((size_t) H*n_t); in.b.resize((size_t) H*n_t);
    for (auto * x : { &in.q, &in.k }) {
        for (size_t h = 0; h < x->size()/S; ++h) {
            float n2 = 0.0f;
            for (int i = 0; i < S; ++i) { (*x)[h*S + i] = nd(rng); n2 += (*x)[h*S + i]*(*x)[h*S + i]; }
            for (int i = 0; i < S; ++i) { (*x)[h*S + i] /= std::sqrt(n2); }
        }
    }
    for (auto & x : in.v) { x = nd(rng); }
    for (auto & x : in.g) { x = -0.5f*std::fabs(nd(rng)); }
    for (auto & x : in.b) { x = 1.0f/(1.0f + std::exp(-nd(rng))); }
    return in;
}

enum gdn_kind { GDN_STOCK, GDN_GDNN, GDN_GDNR };

// one batch of n_t tokens of one sequence on a cache: state row `row`, the batch goes to cell `cell`. GDN_STOCK and GDN_GDNN write one
// snapshot per token, GDN_GDNR replays rep (kept tokens, half) and keeps the inputs. With settle (GDN_STOCK only) the replay op gdnm first
// writes the state of the replay form to row `row`. Returns the attention output.
static std::vector<float> run_gdn_batch(ggml_backend_t be, ggml_tensor * s, ggml_tensor * p, gdn_kind kind, const gdn_inputs & in, int n_t,
        int row, int cell, const int32_t * rep, bool settle) {
    ggml_context * c  = ggml_init({64*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true});
    ggml_cgraph *  gf = ggml_new_graph(c);
    const size_t   fs = sizeof(float);
    ggml_tensor * q   = ggml_new_tensor_4d(c, GGML_TYPE_F32, S, H_K, n_t, 1); ggml_set_input(q);
    ggml_tensor * k   = ggml_new_tensor_4d(c, GGML_TYPE_F32, S, H_K, n_t, 1); ggml_set_input(k);
    ggml_tensor * v   = ggml_new_tensor_4d(c, GGML_TYPE_F32, S, H,   n_t, 1); ggml_set_input(v);
    ggml_tensor * g   = ggml_new_tensor_4d(c, GGML_TYPE_F32, 1, H, n_t, 1);   ggml_set_input(g);
    ggml_tensor * b   = ggml_new_tensor_4d(c, GGML_TYPE_F32, 1, H, n_t, 1);   ggml_set_input(b);
    ggml_tensor * ids = ggml_new_tensor_1d(c, GGML_TYPE_I32, 1);              ggml_set_input(ids);
    ggml_tensor * rp  = ggml_new_tensor_1d(c, GGML_TYPE_I32, 2);              ggml_set_input(rp);
    ggml_tensor * cell_s = ggml_view_2d(c, s, s->ne[0], 1, s->nb[1], cell*s->nb[1]);

    ggml_tensor * out = nullptr;
    if (kind == GDN_GDNR) {
        out = ggml_q35moe_try_gdnr(c, q, k, v, g, b, s, ids, rp, p, cell, N_CELLS);
        check(out && ggml_q35moe_is_gdnr(out) && ggml_backend_supports_op(be, out), "the backend must take gdnr");
        ggml_set_output(out);
    } else if (kind == GDN_GDNN) {
        out = ggml_q35moe_try_gdnn(c, q, k, v, g, b, s, ids, cell_s, N_CELLS);
        check(out && ggml_q35moe_is_gdnn(out) && ggml_backend_supports_op(be, out), "the backend must take gdnn");
        ggml_set_output(out);
    } else {
        if (settle) {
            ggml_tensor * op = ggml_q35moe_try_gdnm(c, s, p, ids, rp, N_CELLS);
            check(op && ggml_q35moe_is_gdnm(op) && ggml_backend_supports_op(be, op), "the backend must take gdnm");
            ggml_build_forward_expand(gf, op);
        }
        ggml_tensor * state = ggml_get_rows(c, s, ids);
        ggml_build_forward_expand(gf, state);
        state = ggml_reshape_4d(c, state, S, S, H, 1);
        ggml_tensor * res = gated_delta_net_slots(c, q, k, v, g, b, state, N_SLOTS);
        ggml_tensor * src = ggml_view_3d(c, res, D_S, 1, n_t, D_S*fs, D_S*fs, (size_t) VAL*n_t*fs);
        ggml_tensor * dst = ggml_view_3d(c, s, D_S, 1, n_t, s->nb[1], N_CELLS*s->nb[1], cell*s->nb[1]);
        ggml_build_forward_expand(gf, ggml_cpy(c, src, dst));
        out = ggml_cont(c, ggml_view_4d(c, res, S, H, n_t, 1, S*fs, VAL*fs, (size_t) VAL*n_t*fs, 0));
        ggml_set_output(out);
    }
    ggml_build_forward_expand(gf, out);

    ggml_gallocr_t ga = ggml_gallocr_new(ggml_backend_get_default_buffer_type(be));
    check(ggml_gallocr_alloc_graph(ga, gf), "alloc");
    const int32_t rep0[2] = { rep ? rep[0] : 0, rep ? rep[1] : 0 };
    ggml_backend_tensor_set(q,   in.q.data(), 0, in.q.size()*fs);
    ggml_backend_tensor_set(k,   in.k.data(), 0, in.k.size()*fs);
    ggml_backend_tensor_set(v,   in.v.data(), 0, in.v.size()*fs);
    ggml_backend_tensor_set(g,   in.g.data(), 0, in.g.size()*fs);
    ggml_backend_tensor_set(b,   in.b.data(), 0, in.b.size()*fs);
    ggml_backend_tensor_set(ids, &row,        0, sizeof(row));
    // the stock and gdnn graphs have no replay pair
    if (kind == GDN_GDNR || settle) {
        ggml_backend_tensor_set(rp, rep0, 0, sizeof(rep0));
    }
    check(ggml_backend_graph_compute(be, gf) == GGML_STATUS_SUCCESS, "compute");
    std::vector<float> res((size_t) VAL*n_t);
    ggml_backend_tensor_get(out, res.data(), 0, res.size()*fs);
    ggml_gallocr_free(ga);
    ggml_free(c);
    return res;
}

// gdnm alone for several sequences (llama_context::rs_replay_resolve)
static void run_gdnm(ggml_backend_t be, ggml_tensor * s, ggml_tensor * p, const std::vector<int32_t> & ids_v, const std::vector<int32_t> & rep_v) {
    ggml_context * c  = ggml_init({16*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true});
    ggml_cgraph *  gf = ggml_new_graph(c);
    ggml_tensor * ids = ggml_new_tensor_1d(c, GGML_TYPE_I32, ids_v.size()); ggml_set_input(ids);
    ggml_tensor * rp  = ggml_new_tensor_1d(c, GGML_TYPE_I32, rep_v.size()); ggml_set_input(rp);
    ggml_tensor * op  = ggml_q35moe_try_gdnm(c, s, p, ids, rp, N_CELLS);
    check(op && ggml_q35moe_is_gdnm(op) && ggml_backend_supports_op(be, op), "the backend must take gdnm");
    ggml_build_forward_expand(gf, op);
    ggml_gallocr_t ga = ggml_gallocr_new(ggml_backend_get_default_buffer_type(be));
    check(ggml_gallocr_alloc_graph(ga, gf), "alloc");
    ggml_backend_tensor_set(ids, ids_v.data(), 0, ggml_nbytes(ids));
    ggml_backend_tensor_set(rp,  rep_v.data(), 0, ggml_nbytes(rp));
    // the op's own result is 0 on every backend, also when no sequence has kept tokens
    float res = NAN;
    ggml_backend_tensor_set(op, &res, 0, sizeof(res));
    check(ggml_backend_graph_compute(be, gf) == GGML_STATUS_SUCCESS, "compute");
    ggml_backend_tensor_get(op, &res, 0, sizeof(res));
    check(res == 0.0f, "gdnm must write 0 to its own result, as the CPU op does");
    ggml_gallocr_free(ga);
    ggml_free(c);
}

static std::vector<float> get_row(ggml_tensor * s, int row) {
    std::vector<float> r(s->ne[0]);
    ggml_backend_tensor_get(s, r.data(), (size_t) row*s->nb[1], s->nb[1]);
    return r;
}

static long count_diff(const std::vector<float> & a, const std::vector<float> & b, double * dmax = nullptr) {
    check(a.size() == b.size(), "sizes");
    long diff = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        check(std::isfinite(a[i]) && std::isfinite(b[i]), "finite");
        diff += std::memcmp(&a[i], &b[i], sizeof(float)) != 0;
        if (dmax) {
            *dmax = std::max(*dmax, (double) std::fabs(a[i] - b[i]));
        }
    }
    return diff;
}

// A chain of verification batches of one sequence: every token count 2 to ggml_q35moe_gdn_few_max() with every number of accepted tokens
// (1 = all drafts rejected, n_t = all accepted), then every number of kept tokens before every token count, cell moves between batches, a start
// from a rollback slot, a stock batch in the middle (the settle of a replay form before a non-replay ubatch) and the resolve of a state write at
// the end. Reference: the stock graph with snapshots, also gdnn. On the CPU backend the callbacks against the stock CPU ops, with a tolerance.
static long run_replay(ggml_backend_t be, bool exact, double & worst) {
    std::mt19937 rng(31669);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    const states_replay ref = make_states_replay(be);
    const states_replay alt = make_states_replay(be);
    const states_replay rpl = make_states_replay(be);

    std::vector<float> s0((size_t) D_S*N_ROWS);
    for (auto & x : s0) { x = 0.05f*nd(rng); }
    std::vector<float> p0((size_t) ggml_nelements(rpl.p));
    for (auto & x : p0) { x = 1e3f*nd(rng); } // never read when no token is kept
    for (const auto * st : { &ref, &alt, &rpl }) {
        ggml_backend_tensor_set(st->s, s0.data(), 0, s0.size()*sizeof(float));
        ggml_backend_tensor_set(st->p, p0.data(), 0, p0.size()*sizeof(float));
    }

    // (tokens, accepted): all combinations twice in a shuffled order
    const int n_max = ggml_q35moe_gdn_few_max();
    std::vector<std::pair<int, int>> steps;
    for (int pass = 0; pass < 2; ++pass) {
        for (int n_t = 2; n_t <= n_max; ++n_t) {
            for (int a = 1; a <= n_t; ++a) {
                steps.emplace_back(n_t, a);
            }
        }
    }
    std::shuffle(steps.begin(), steps.begin() + steps.size()/2, rng);
    std::shuffle(steps.begin() + steps.size()/2, steps.end(), rng);
    // then every number of kept tokens k before every token count m: a batch of max(k, 2) tokens that keeps k, then a batch of m tokens
    // (it keeps 1 + (k + m) % m of them for the next pair)
    for (int k = 1; k <= n_max; ++k) {
        for (int m = 2; m <= n_max; ++m) {
            steps.emplace_back(std::max(k, 2), k);
            steps.emplace_back(m, 1 + (k + m) % m);
        }
    }

    long n_diff = 0;
    ggml_log_set(gdn8_log, nullptr);
    // the sequence starts in a rollback slot of cell 1 (the state of the stock form)
    int r_prev = 2, c_prev = 1;
    int32_t rep[2] = { 0, 0 }; // kept tokens and half of the replay form
    for (size_t i = 0; i < steps.size(); ++i) {
        const int n_t = steps[i].first;
        const int a   = steps[i].second;
        // a cell move every third batch (find_slot gives the sequence another cell)
        const int cell = i % 3 == 2 ? (c_prev + 1) % N_CELLS : c_prev;
        const int row  = r_prev*N_CELLS + c_prev;
        const gdn_inputs in = make_gdn_inputs(rng, n_t);

        const auto o_ref = run_gdn_batch(be, ref.s, ref.p, GDN_STOCK, in, n_t, row, cell, nullptr, false);
        std::vector<float> o_alt;
        if (exact) {
            o_alt = run_gdn_batch(be, alt.s, alt.p, GDN_GDNN, in, n_t, row, cell, nullptr, false);
        }
        // batch 7: a stock batch in the replay form (settle, then the stock graph), the cell holds no tokens after it
        const bool stock = i == 7;
        const auto o_rpl = run_gdn_batch(be, rpl.s, rpl.p, stock ? GDN_STOCK : GDN_GDNR, in, n_t, row, cell, rep, stock);

        double dmax = 0.0;
        const long d_rpl = count_diff(o_ref, o_rpl, &dmax);
        const long d_alt = exact ? count_diff(o_ref, o_alt) : 0;
        std::printf("replay batch %2zu: tokens %d accepted %d row %2d cell %d kept %d half %d%s: output %ld/%zu differ (gdnn %ld), max diff %.3e\n",
                i, n_t, a, row, cell, rep[0], rep[1], stock ? " stock" : "", d_rpl, o_ref.size(), d_alt, dmax);
        if (exact) {
            n_diff += d_rpl + d_alt;
        } else {
            double amax = 0.0;
            for (float x : o_ref) { amax = std::max(amax, (double) std::fabs(x)); }
            worst = std::max(worst, dmax/amax);
        }

        // acceptance: a rollback of n_t - a tokens
        r_prev = n_t - a;
        c_prev = cell;
        if (stock) {
            rep[0] = 0;
            rep[1] = 0;
        } else {
            rep[1] = 1 - rep[1];
            rep[0] = a;
        }
    }

    ggml_log_set(nullptr, nullptr);
    // the state of the sequence: a state write takes it from a row that the replay form does not use, the stock form from its slot
    const int r_out = std::max(r_prev, 1)*N_CELLS + c_prev;
    run_gdnm(be, rpl.s, rpl.p, { r_out }, { rep[0], rep[1] });
    double dmax = 0.0;
    const auto st_ref = get_row(ref.s, r_prev*N_CELLS + c_prev);
    const long d_state = count_diff(st_ref, get_row(rpl.s, r_out), &dmax);
    std::printf("replay final state (kept %d, slot %d): %ld/%zu differ, max diff %.3e\n", rep[0], r_prev, d_state, st_ref.size(), dmax);
    if (exact) {
        n_diff += d_state;
    } else {
        double amax = 0.0;
        for (float x : st_ref) { amax = std::max(amax, (double) std::fabs(x)); }
        worst = std::max(worst, dmax/amax);
    }

    // several sequences in one gdnm (the settle of a multi-sequence ubatch): two cells in replay form, written in place (slot 0) and to slot 2
    if (exact) {
        const states_replay ref2 = make_states_replay(be);
        const states_replay rpl2 = make_states_replay(be);
        for (const auto * st : { &ref2, &rpl2 }) {
            ggml_backend_tensor_set(st->s, s0.data(), 0, s0.size()*sizeof(float));
            ggml_backend_tensor_set(st->p, p0.data(), 0, p0.size()*sizeof(float));
        }
        const int n_t = 4;
        const gdn_inputs in0 = make_gdn_inputs(rng, n_t);
        const gdn_inputs in2 = make_gdn_inputs(rng, n_t);
        const int32_t none[2] = { 0, 0 };
        run_gdn_batch(be, ref2.s, ref2.p, GDN_STOCK, in0, n_t, 0, 0, nullptr, false);
        run_gdn_batch(be, ref2.s, ref2.p, GDN_STOCK, in2, n_t, 2, 2, nullptr, false);
        run_gdn_batch(be, rpl2.s, rpl2.p, GDN_GDNR,  in0, n_t, 0, 0, none, false);
        run_gdn_batch(be, rpl2.s, rpl2.p, GDN_GDNR,  in2, n_t, 2, 2, none, false);
        // cell 0: all accepted (slot 0), cell 2: one accepted (slot 3)
        run_gdnm(be, rpl2.s, rpl2.p, { 0, 3*N_CELLS + 2 }, { 4, 1, 1, 1 });
        const long d0 = count_diff(get_row(ref2.s, 0), get_row(rpl2.s, 0));
        const long d2 = count_diff(get_row(ref2.s, 3*N_CELLS + 2), get_row(rpl2.s, 3*N_CELLS + 2));
        std::printf("replay gdnm of two sequences: %ld + %ld differ\n", d0, d2);
        n_diff += d0 + d2;
        // no kept tokens, with the half of the last sequence of the cell (the pair of a cell that a new sequence takes): no row changes
        std::vector<float> s_before((size_t) ggml_nelements(rpl2.s));
        std::vector<float> s_after(s_before.size());
        ggml_backend_tensor_get(rpl2.s, s_before.data(), 0, s_before.size()*sizeof(float));
        run_gdnm(be, rpl2.s, rpl2.p, { 0, 3*N_CELLS + 2 }, { 0, 1, 0, 0 });
        ggml_backend_tensor_get(rpl2.s, s_after.data(), 0, s_after.size()*sizeof(float));
        const long d_none = count_diff(s_before, s_after);
        std::printf("replay gdnm without kept tokens: %ld differ\n", d_none);
        n_diff += d_none;
        free_states_replay(ref2);
        free_states_replay(rpl2);
    }
    free_states_replay(ref);
    free_states_replay(alt);
    free_states_replay(rpl);
    return n_diff;
}

// The rows that the memory operations after a verification batch leave to the next graph or state write (llama_memory_recurrent, rs_fix_items,
// rs_replay_items; llama_context::rs_replay_resolve), in replay form against the stock graph with snapshots. Each chain starts with a batch of
// 2 to ggml_q35moe_gdn_few_max() tokens of sequence A in cell 0 and a rollback of r tokens (0 to n - 1), then:
//   copy    seq_cp(A, B): the cell gets the snapshot rows (slots 1..n-1 from slot 0 and the kept tokens, then slot 0 in place in a second op);
//           all n rows must equal the snapshots. Then A (rollback index r) takes a batch in cell 1 from row r, B (index 0) one in cell 0 from
//           row 0, then A rolls back one token and both take a ubatch of two sequences (gdnm settles both: row 1 of cell 1, row 0 in place).
//   copy-rm seq_cp(A, B), then A leaves (seq_rm or seq_keep(B)): B rolls back k = 1 token of the copied batch (the snapshot form allows it,
//           the copy keeps the rollback depth), the snapshot rows are made, B takes a batch from row k.
//   write   no copy: a state write of A (gdnm into row max(r, 1)), then A continues in replay form from its kept tokens, and the written row,
//           restored into cell 2 (state read), takes a batch from row 2.
// The attention outputs of every batch and every state row that the stock form reads must have the same bits.
// the inputs of a batch of n_t tokens in half h of the pend row of cell (ggml_q35moe_gdnr_pend_half()): values that differ from in
static long pend_diff(ggml_tensor * p, int cell, int h, const gdn_inputs & in, int n_t) {
    std::vector<float> row(p->ne[0]);
    ggml_backend_tensor_get(p, row.data(), (size_t) cell*p->nb[1], p->nb[1]);
    const float * x  = row.data() + h*ggml_q35moe_gdnr_pend_half(H, H_K);
    const int     nm = ggml_q35moe_few_max;
    long d = 0;
    for (int t = 0; t < n_t; ++t) {
        for (int i = 0; i < KEY; ++i) { d += std::memcmp(&x[t*KEY + i], &in.k[(size_t) t*KEY + i], sizeof(float)) != 0; }
        for (int i = 0; i < VAL; ++i) { d += std::memcmp(&x[nm*KEY + t*VAL + i], &in.v[(size_t) t*VAL + i], sizeof(float)) != 0; }
        for (int i = 0; i < H; ++i) {
            d += std::memcmp(&x[nm*(KEY + VAL) + t*H + i], &in.g[(size_t) t*H + i], sizeof(float)) != 0;
            d += std::memcmp(&x[nm*(KEY + VAL + H) + t*H + i], &in.b[(size_t) t*H + i], sizeof(float)) != 0;
        }
    }
    return d;
}

static long run_replay_memops(ggml_backend_t be, bool exact, double & worst) {
    std::mt19937 rng(40177);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> s0((size_t) D_S*N_ROWS);
    for (auto & x : s0) { x = 0.05f*nd(rng); }
    std::vector<float> p0;

    long n_diff = 0;
    const auto cmp = [&](const char * what, const std::vector<float> & a, const std::vector<float> & b) {
        // a value that is not finite counts as a difference here (the chain goes on and shows the others)
        long nf_a = 0, nf_b = 0;
        for (size_t i = 0; i < a.size(); ++i) { nf_a += !std::isfinite(a[i]); nf_b += !std::isfinite(b[i]); }
        if (nf_a || nf_b) {
            std::printf("  %-44s not finite: stock %ld, replay %ld of %zu\n", what, nf_a, nf_b, a.size());
            n_diff += nf_a + nf_b;
            worst = std::max(worst, 1.0);
            return;
        }
        double dmax = 0.0;
        const long d = count_diff(a, b, &dmax);
        if (exact) {
            n_diff += d;
        } else {
            double amax = 0.0;
            for (float x : a) { amax = std::max(amax, (double) std::fabs(x)); }
            worst = std::max(worst, dmax/amax);
        }
        if (exact || d != 0) {
            std::printf("  %-44s %ld/%zu differ, max diff %.3e\n", what, d, a.size(), dmax);
        }
    };

    for (const char * chain : { "copy", "copy-rm", "write" }) {
        for (int n = 2; n <= ggml_q35moe_gdn_few_max(); ++n) {
            for (int r = 0; r < n; ++r) {
                const states_replay ref = make_states_replay(be);
                const states_replay rpl = make_states_replay(be);
                if (p0.empty()) {
                    p0.resize((size_t) ggml_nelements(rpl.p));
                    for (auto & x : p0) { x = 1e3f*nd(rng); } // never read when no token is kept
                }
                for (const auto * st : { &ref, &rpl }) {
                    ggml_backend_tensor_set(st->s, s0.data(), 0, s0.size()*sizeof(float));
                    ggml_backend_tensor_set(st->p, p0.data(), 0, p0.size()*sizeof(float));
                }
                std::printf("replay memops %s: batch of %d tokens, rollback %d\n", chain, n, r);
                // the batch of A in cell 0 from row 0; the replay form keeps its inputs in half 1 of the pend row of cell 0
                const int32_t none[2] = { 0, 0 };
                const gdn_inputs in0 = make_gdn_inputs(rng, n);
                cmp("first batch", run_gdn_batch(be, ref.s, ref.p, GDN_STOCK, in0, n, 0, 0, nullptr, false),
                        run_gdn_batch(be, rpl.s, rpl.p, GDN_GDNR, in0, n, 0, 0, none, false));
                const int half = 1;
                if (std::strcmp(chain, "write") == 0) {
                    // the state write of A (rollback index r) and its row in the stock form
                    const int r_out = std::max(r, 1)*N_CELLS;
                    run_gdnm(be, rpl.s, rpl.p, { r_out }, { n - r, half });
                    cmp("state write", get_row(ref.s, r*N_CELLS), get_row(rpl.s, r_out));
                    // the state read of that row into cell 2 (slot 0), with no kept tokens
                    const auto st = get_row(rpl.s, r_out);
                    for (const auto * x : { &ref, &rpl }) {
                        ggml_backend_tensor_set(x->s, st.data(), (size_t) 2*x->s->nb[1], x->s->nb[1]);
                    }
                    const gdn_inputs in2 = make_gdn_inputs(rng, 3);
                    cmp("restored copy, batch from row 2", run_gdn_batch(be, ref.s, ref.p, GDN_STOCK, in2, 3, 2, 2, nullptr, false),
                            run_gdn_batch(be, rpl.s, rpl.p, GDN_GDNR, in2, 3, 2, 2, none, false));
                    // A goes on from its kept tokens (the write left the replay form as it was)
                    const int32_t keep[2] = { n - r, half };
                    const gdn_inputs in1 = make_gdn_inputs(rng, 2);
                    cmp("A after the write", run_gdn_batch(be, ref.s, ref.p, GDN_STOCK, in1, 2, r*N_CELLS, 0, nullptr, false),
                            run_gdn_batch(be, rpl.s, rpl.p, GDN_GDNR, in1, 2, r*N_CELLS, 0, keep, false));
                    // its state: the stock slot 0, the replay of its 2 kept tokens (half 1 - half) into a free row
                    run_gdnm(be, rpl.s, rpl.p, { (N_SLOTS - 1)*N_CELLS }, { 2, 1 - half });
                    cmp("A state after the write", get_row(ref.s, 0), get_row(rpl.s, (N_SLOTS - 1)*N_CELLS));
                    free_states_replay(ref);
                    free_states_replay(rpl);
                    continue;
                }
                // seq_cp: the snapshot rows of cell 0, first the rollback slots, then slot 0 in place
                std::vector<int32_t> ids, rep;
                for (int k = 1; k < n; ++k) {
                    ids.push_back(k*N_CELLS);
                    rep.push_back(n - k);
                    rep.push_back(half);
                }
                run_gdnm(be, rpl.s, rpl.p, ids, rep);
                run_gdnm(be, rpl.s, rpl.p, { 0 }, { n, half });
                for (int k = 0; k < n; ++k) {
                    char what[64];
                    std::snprintf(what, sizeof(what), "copy, snapshot row of slot %d", k);
                    cmp(what, get_row(ref.s, k*N_CELLS), get_row(rpl.s, k*N_CELLS));
                }
                // the cells keep no tokens now; the next batches keep theirs in the other half (find_slot() takes the half of the cell)
                const int32_t after_copy[2] = { 0, half };
                if (std::strcmp(chain, "copy-rm") == 0) {
                    // A left, B rolls back one token of the copied batch: its next batch reads slot 1
                    const gdn_inputs in1 = make_gdn_inputs(rng, 3);
                    cmp("B after a rollback of the copy", run_gdn_batch(be, ref.s, ref.p, GDN_STOCK, in1, 3, N_CELLS, 0, nullptr, false),
                            run_gdn_batch(be, rpl.s, rpl.p, GDN_GDNR, in1, 3, N_CELLS, 0, after_copy, false));
                    run_gdnm(be, rpl.s, rpl.p, { (N_SLOTS - 1)*N_CELLS }, { 3, 1 - half });
                    cmp("B state", get_row(ref.s, 0), get_row(rpl.s, (N_SLOTS - 1)*N_CELLS));
                    free_states_replay(ref);
                    free_states_replay(rpl);
                    continue;
                }
                // A moves to cell 1 and reads slot r of cell 0, B stays in cell 0 and reads slot 0; both keep their tokens in half 1 - half
                const gdn_inputs ina = make_gdn_inputs(rng, 3);
                const gdn_inputs inb = make_gdn_inputs(rng, 2);
                cmp("A batch from slot r of the copied cell", run_gdn_batch(be, ref.s, ref.p, GDN_STOCK, ina, 3, r*N_CELLS, 1, nullptr, false),
                        run_gdn_batch(be, rpl.s, rpl.p, GDN_GDNR, ina, 3, r*N_CELLS, 1, after_copy, false));
                cmp("B batch from slot 0 of the copied cell", run_gdn_batch(be, ref.s, ref.p, GDN_STOCK, inb, 2, 0, 0, nullptr, false),
                        run_gdn_batch(be, rpl.s, rpl.p, GDN_GDNR, inb, 2, 0, 0, after_copy, false));
                const long dp = pend_diff(rpl.p, 1, 1 - half, ina, 3) + pend_diff(rpl.p, 0, 1 - half, inb, 2);
                std::printf("  %-44s %ld differ\n", "kept inputs of A and B in their pend rows", dp);
                n_diff += exact ? dp : 0;
                // A rolls back one token (keeps 2), B keeps 2; a ubatch of both sequences settles them: A into slot 1 of cell 1, B in place
                run_gdnm(be, rpl.s, rpl.p, { N_CELLS + 1, 0 }, { 2, 1 - half, 2, 1 - half });
                cmp("A settled (slot 1 of cell 1)", get_row(ref.s, N_CELLS + 1), get_row(rpl.s, N_CELLS + 1));
                cmp("B settled (slot 0 of cell 0)", get_row(ref.s, 0), get_row(rpl.s, 0));
                free_states_replay(ref);
                free_states_replay(rpl);
            }
        }
    }
    return n_diff;
}

int main(int argc, char ** argv) {
    check(argc == 2, "usage: qwen35-hip-decode ABS_LIBDIR");
    const bool run_qwen35 = ggml_qwen35_mvshare_enabled() && ggml_qwen35_prep1_enabled() && ggml_qwen35_gdn1_enabled() && ggml_qwen35_post1_enabled();
    const bool run_moe    = ggml_q35moe_mvshare_enabled() && ggml_q35moe_ba1_enabled() && ggml_q35moe_prep1_enabled() && ggml_q35moe_gdn1_enabled() &&
        ggml_q35moe_post1_enabled();
    const bool run_pf    = ggml_q35moe_gdnpf_enabled() || ggml_qwen35_gdnpf_enabled();
    const bool run_l2    = ggml_qwen35_convl2_enabled() || ggml_q35moe_convl2_enabled();
    check(run_qwen35 || run_moe || run_pf || run_l2 || ggml_qwen35_convpf_small_enabled() || ggml_q35moe_mvsharen_enabled() || ggml_q35moe_ban_enabled() ||
            ggml_q35moe_gdn_replay_enabled(),
            "the qwen35 or qwen35moe entries are off (GGML_KPERF_OFF)");
    const bool run_keep  = run_moe && ggml_q35moe_prepn_enabled() && ggml_q35moe_gdnn_enabled() && ggml_q35moe_postn_enabled();
    const bool run_store = ggml_q35moe_convpf_enabled();
    const bool run_convs = ggml_qwen35_convpf_small_enabled();
    const bool run_rpl   = ggml_q35moe_gdnn_enabled() && ggml_q35moe_gdn_replay_enabled();
    ggml_backend_load_all_from_path(argv[1]);
    ggml_backend_t hip = ggml_backend_init_by_name("ROCm0", nullptr);
    ggml_backend_t cpu = ggml_backend_init_by_name("CPU", nullptr);
    check(hip && cpu, "backends");

    long   n_diff    = 0;
    double worst_cpu = 0.0;
    if (run_qwen35) {
        n_diff += run_shape(SHAPE_QWEN35, hip, cpu, worst_cpu);
    }
    if (run_moe) {
        n_diff += run_shape(SHAPE_MOE, hip, cpu, worst_cpu);
        n_diff += run_shape(SHAPE_MOE_Q, hip, cpu, worst_cpu);
    }
    if (run_keep) {
        n_diff += run_shape_keep(SHAPE_MOE, hip, cpu, worst_cpu);
    }
    const bool run_prod = ggml_q35moe_mvsharen_enabled() || ggml_q35moe_ban_enabled();
    if (run_prod) {
        n_diff += run_products_few(hip, cpu);
    }
    if (run_store) {
        n_diff += run_store_keep(hip);
    }
    if (run_convs) {
        n_diff += run_convpf_small(hip);
    }
    if (run_pf) {
        n_diff += run_gdnpf(hip, cpu, worst_cpu, ggml_gdnpf_model_qwen35moe);
        n_diff += run_gdnpf(hip, cpu, worst_cpu, ggml_gdnpf_model_qwen35);
    }
    if (run_l2) {
        n_diff += run_convl2(hip, cpu, worst_cpu);
    }
    if (run_rpl) {
        n_diff += run_replay(hip, true, worst_cpu);
        run_replay(cpu, false, worst_cpu);
        n_diff += run_replay_memops(hip, true, worst_cpu);
        run_replay_memops(cpu, false, worst_cpu);
    }
    if (ggml_kperf_trace(GGML_KPERF_QWEN35MOE_GDN8) && (run_keep || run_rpl || ggml_q35moe_ban_enabled())) {
        const bool on = ggml_q35moe_gdn_few_max() > ggml_q35moe_few_max_base;
        std::printf("qwen35moe.gdn8: %d launches for 6 to 8 tokens\n", gdn8_hits);
        check(on ? gdn8_hits > 0 : gdn8_hits == 0, "launches of the ops for 6 to 8 tokens");
    }
    check(n_diff == 0, "a fused op is not bit-exact");
    check(worst_cpu < 1e-3, "cpu reference error above 1e-3");
    std::printf("PASS bit-exact%s%s%s%s%s%s%s%s%s, worst cpu reference error %.2e\n", run_qwen35 ? " qwen35" : "", run_moe ? " qwen35moe" : "",
            run_keep ? " qwen35moe-snapshots" : "", run_prod ? " products-few" : "", run_store ? " conv-store" : "", run_convs ? " conv-small" : "",
            run_pf ? " delta-net-prompt" : "", run_l2 ? " conv-l2-norm" : "", run_rpl ? " delta-net-replay" : "", worst_cpu);
    ggml_backend_free(hip);
    ggml_backend_free(cpu);
    return 0;
}
