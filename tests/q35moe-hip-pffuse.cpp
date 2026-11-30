// Fixture for qwen35moe.pfq8 (ggml/src/ggml-cuda/q35moe-pfq8.cuh) and qwen35moe.ffntail (q35moe-ffntail.cuh).
// pfq8: a block norm, the gated norm of a delta net block or the gate of an attention block also writes the Q8_1 copy of its output,
// and the dense Q8_0 products after it read that copy. ffntail: the weighted sum of the experts, the shared expert gate and both adds
// in one kernel, with the node order that src/models/qwen35moe.cpp builds when the entry is on.
// Every graph runs through the scheduler as llama.cpp runs it. The fixture prints a hash of all results (producer outputs and products);
// it must be the same with the entries on and off. With GGML_KPERF_TRACE (the fixture sets it) the backend logs the copies that
// producers wrote and the products that took one, and every tail kernel; the fixture checks these counts: the expected number with the
// entries on, none with them off. Cases in which no copy may be taken: a node that is not a product reads the norm output before the
// products, the routed experts read it first, the norm output is changed in place before the products, too few tokens.
// The two orders of the feed-forward must also give the same bits. Nodes are marked for the fused kernels (ggml_q35moe_fuse_mark) as the
// graph code of qwen35moe marks them without an eval callback.
// qwen35moe.pfres: the residual add before the post-attention norm in the pfq8 norm kernel; qwen35moe.shgluq8: the SwiGLU of the shared
// expert writes the Q8_1 copy of its down product (marked nodes only); both counted from their trace lines. An add marked with the entry
// of qwen35.pfaddnorm (rules of 2560 values) takes no fused add kernel.
//   [GGML_KPERF_OFF=qwen35moe.pfq8,qwen35moe.ffntail,qwen35moe.pfres,qwen35moe.shgluq8] q35moe-hip-pffuse ABS_LIBDIR
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-kperf.h"
#include "ggml-q35moe-ffn.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <string>
#include <utility>
#include <vector>

constexpr int N      = 2048;
constexpr int N_FF   = 512;
constexpr int N_EXP  = 256;
constexpr int N_USED = 8;

enum { W_QKV, W_GATE, W_Q, W_K, W_V, W_SSM_OUT, W_ATTN_OUT, W_ROUTER, W_GATE_INP_SHEXP, W_UP_EXPS, W_GATE_EXPS, W_DOWN_EXPS,
       W_UP_SHEXP, W_GATE_SHEXP, W_DOWN_SHEXP, W_NORM, W_SSM_NORM, N_W };

struct weight_def {
    const char * name;
    ggml_type    type;
    int64_t      ne[3];
};

// names and types of Qwen3.6-35B-A3B-UD-Q4_K_XL, fewer rows
static const weight_def defs[N_W] = {
    { "blk.0.attn_qkv.weight",          GGML_TYPE_Q8_0, { N,    1024,  1     } },
    { "blk.0.attn_gate.weight",         GGML_TYPE_Q8_0, { N,    512,   1     } },
    { "blk.3.attn_q.weight",            GGML_TYPE_Q8_0, { N,    1024,  1     } },
    { "blk.3.attn_k.weight",            GGML_TYPE_Q8_0, { N,    256,   1     } },
    { "blk.3.attn_v.weight",            GGML_TYPE_Q8_0, { N,    256,   1     } },
    { "blk.0.ssm_out.weight",           GGML_TYPE_Q8_0, { 4096, N,     1     } },
    { "blk.3.attn_output.weight",       GGML_TYPE_Q8_0, { 4096, N,     1     } },
    { "blk.0.ffn_gate_inp.weight",      GGML_TYPE_F32,  { N,    N_EXP, 1     } },
    { "blk.0.ffn_gate_inp_shexp.weight", GGML_TYPE_F32, { N,    1,     1     } },
    { "blk.0.ffn_up_exps.weight",       GGML_TYPE_Q4_K, { N,    N_FF,  N_EXP } },
    { "blk.0.ffn_gate_exps.weight",     GGML_TYPE_Q4_K, { N,    N_FF,  N_EXP } },
    { "blk.0.ffn_down_exps.weight",     GGML_TYPE_Q5_K, { N_FF, N,     N_EXP } },
    { "blk.0.ffn_up_shexp.weight",      GGML_TYPE_Q8_0, { N,    N_FF,  1     } },
    { "blk.0.ffn_gate_shexp.weight",    GGML_TYPE_Q8_0, { N,    N_FF,  1     } },
    { "blk.0.ffn_down_shexp.weight",    GGML_TYPE_Q8_0, { N_FF, N,     1     } },
    { "blk.0.attn_norm.weight",         GGML_TYPE_F32,  { N,    1,     1     } },
    { "blk.0.ssm_norm.weight",          GGML_TYPE_F32,  { 128,  1,     1     } },
};

static void check(bool ok, const char * what) {
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", what); std::exit(1); }
}

// counts of the log lines of the backend since the last reset
static int g_made  = 0;
static int g_taken = 0;
static int g_tail  = 0;
static int g_res   = 0;
static int g_shglu = 0;
static int g_addnorm = 0; // qwen35.pfaddnorm kernels: none at 2048 values

static void log_callback(ggml_log_level level, const char * text, void *) {
    int nodes = 0, made = 0, taken = 0;
    const char * p = std::strstr(text, "qwen35moe.pfq8: graph of ");
    if (p && std::sscanf(p, "qwen35moe.pfq8: graph of %d nodes, %d producers wrote a Q8_1 copy, %d products took one", &nodes, &made, &taken) == 3) {
        g_made  += made;
        g_taken += taken;
        return;
    }
    if (std::strstr(text, "Q35MOE_PFRES_HIT")) {
        g_res++;
        return;
    }
    if (std::strstr(text, "QWEN35_PFADDNORM_HIT")) {
        g_addnorm++;
        return;
    }
    if (std::strstr(text, "Q35MOE_SHGLUQ8_HIT")) {
        g_shglu++;
        return;
    }
    if (std::strstr(text, "Q35MOE_FFNTAIL_HIT")) {
        g_tail++;
        return;
    }
    if (std::strstr(text, "Q35MOE_PFQ8_HIT")) {
        return;
    }
    if (level != GGML_LOG_LEVEL_DEBUG) {
        std::fputs(text, stderr);
    }
}

// random blocks of a quantized type: random bytes with scales of a sane size
static std::vector<char> random_weight(ggml_type type, size_t nbytes, std::mt19937_64 & rng, float f32_scale) {
    std::vector<char> buf(nbytes);
    if (type == GGML_TYPE_F32) {
        std::normal_distribution<float> nd(0.0f, f32_scale);
        for (size_t i = 0; i + sizeof(float) <= nbytes; i += sizeof(float)) {
            const float v = nd(rng);
            std::memcpy(buf.data() + i, &v, sizeof(v));
        }
        return buf;
    }
    for (size_t i = 0; i + 8 <= nbytes; i += 8) {
        const uint64_t v = rng();
        std::memcpy(buf.data() + i, &v, 8);
    }
    std::uniform_real_distribution<float> ud(0.5f, 1.5f);
    const size_t bs = ggml_type_size(type);
    auto put = [&](size_t offs, float v) {
        const ggml_fp16_t h = ggml_fp32_to_fp16((rng() & 1) ? v : -v);
        std::memcpy(buf.data() + offs, &h, sizeof(h));
    };
    for (size_t b = 0; b + bs <= nbytes; b += bs) {
        switch (type) {
            case GGML_TYPE_Q8_0: put(b, 2e-4f*ud(rng)); break;
            case GGML_TYPE_Q4_K: put(b, 1.5e-4f*ud(rng)); put(b + 2, 1e-3f*ud(rng)); break;
            case GGML_TYPE_Q5_K: put(b, 1e-4f*ud(rng));   put(b + 2, 1e-3f*ud(rng)); break;
            default: check(false, "weight type");
        }
    }
    return buf;
}

struct model {
    ggml_backend_t be;
    ggml_backend_t cpu;
    ggml_tensor *  w[N_W];
};

// a graph with its inputs and outputs
struct graph {
    ggml_context * c;
    ggml_cgraph *  gf;
    std::vector<std::pair<ggml_tensor *, std::vector<float>>> in_f32;
    std::vector<ggml_tensor *> outputs;

    graph() {
        c  = ggml_init({512*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true});
        gf = ggml_new_graph(c);
    }
    ~graph() { ggml_free(c); }

    ggml_tensor * in(const std::vector<float> & data, int64_t ne0, int64_t ne1) {
        check((int64_t) data.size() == ne0*ne1, "input size");
        ggml_tensor * t = ggml_new_tensor_2d(c, GGML_TYPE_F32, ne0, ne1);
        ggml_set_input(t);
        in_f32.emplace_back(t, data);
        return t;
    }
    // a node whose value is read back
    void out(ggml_tensor * t) {
        ggml_set_output(t);
        ggml_build_forward_expand(gf, t);
        outputs.push_back(t);
    }
    void step(ggml_tensor * t) {
        ggml_build_forward_expand(gf, t);
    }
};

static std::vector<float> run(const model & m, graph & g) {
    ggml_backend_t backends[2] = { m.be, m.cpu };
    ggml_backend_sched_t sched = ggml_backend_sched_new(backends, nullptr, 2, 1024, false, true);
    check(sched && ggml_backend_sched_alloc_graph(sched, g.gf), "alloc");
    for (auto & [t, data] : g.in_f32) {
        ggml_backend_tensor_set(t, data.data(), 0, data.size()*sizeof(float));
    }
    check(ggml_backend_sched_graph_compute(sched, g.gf) == GGML_STATUS_SUCCESS, "compute");
    std::vector<float> res;
    for (ggml_tensor * t : g.outputs) {
        std::vector<float> v(ggml_nelements(t));
        if (ggml_is_contiguous(t)) {
            ggml_backend_tensor_get(t, v.data(), 0, v.size()*sizeof(float));
        } else {
            check(false, "output layout");
        }
        res.insert(res.end(), v.begin(), v.end());
    }
    ggml_backend_sched_free(sched);
    return res;
}

// the values of one case
struct data {
    int64_t n; // tokens
    std::vector<float> x, y, z; // [N, n], [4096, n] for the attention and delta net inputs
};

struct test_case {
    const char * name;
    int          made;  // producers that write a copy with the entries on (from 64 tokens of the producer)
    int          taken; // products that take one
    int          tail;  // tail kernels
    std::function<void(graph &, const model &, const data &)> build;
    int          res   = 0; // pfres kernels (from 64 tokens)
    int          shglu = 0; // shgluq8 down products (from 9 tokens, MMQ)
    int64_t      from  = 64; // fewest tokens of the case with copies: the producer has 64 tokens
};

static ggml_tensor * mm(graph & g, const model & m, int w, ggml_tensor * x) {
    return ggml_mul_mat(g.c, m.w[w], x);
}

// a computed tensor with the values of an input, so that the graph input is not the tensor the nodes read
static ggml_tensor * var(graph & g, const std::vector<float> & data, int64_t ne0, int64_t ne1) {
    return ggml_dup(g.c, g.in(data, ne0, ne1));
}

static ggml_tensor * norm(graph & g, const model & m, ggml_tensor * x) {
    return ggml_mul(g.c, ggml_rms_norm(g.c, x, 1e-6f), m.w[W_NORM]);
}

// build_layer_ffn() with qwen35moe.ffntail on (shared expert first) or in the stock order, then the residual add;
// mark: the marks of the graph code (none with an eval callback)
static ggml_tensor * ffn(graph & g, const model & m, ggml_tensor * cur, ggml_tensor * res, bool shexp_first, bool mark = true, bool mark_shexp = false) {
    ggml_context * c = g.c;
    ggml_tensor * shexp = nullptr;
    ggml_tensor * sgate = nullptr;
    auto shared = [&]() {
        ggml_tensor * up   = mm(g, m, W_UP_SHEXP, cur);
        ggml_tensor * gate = mm(g, m, W_GATE_SHEXP, cur);
        ggml_tensor * sglu = ggml_swiglu_split(c, gate, up);
        if (mark_shexp) {
            ggml_q35moe_fuse_mark(sglu);
        }
        shexp = mm(g, m, W_DOWN_SHEXP, sglu);
        sgate = mm(g, m, W_GATE_INP_SHEXP, cur);
    };
    if (shexp_first) {
        shared();
        g.step(shexp);
        g.step(sgate);
    }
    // build_moe_ffn() with the settings of qwen35moe
    ggml_tensor * probs    = ggml_soft_max(c, mm(g, m, W_ROUTER, cur));
    ggml_tensor * selected = ggml_argsort_top_k(c, probs, N_USED);
    probs = ggml_reshape_3d(c, probs, 1, N_EXP, cur->ne[1]);
    ggml_tensor * weights = ggml_reshape_2d(c, ggml_get_rows(c, probs, selected), N_USED, cur->ne[1]);
    weights = ggml_div(c, weights, ggml_clamp(c, ggml_sum_rows(c, weights), 6.103515625e-5, INFINITY));
    weights = ggml_reshape_3d(c, weights, 1, N_USED, cur->ne[1]);
    g.step(weights);
    ggml_tensor * x3      = ggml_reshape_3d(c, cur, N, 1, cur->ne[1]);
    ggml_tensor * up      = ggml_mul_mat_id(c, m.w[W_UP_EXPS], x3, selected);
    ggml_tensor * gate    = ggml_mul_mat_id(c, m.w[W_GATE_EXPS], x3, selected);
    ggml_tensor * glu     = ggml_swiglu_split(c, gate, up);
    if (mark) {
        ggml_q35moe_fuse_mark(glu);
    }
    ggml_tensor * experts = ggml_mul_mat_id(c, m.w[W_DOWN_EXPS], glu, selected);
    experts = ggml_mul(c, experts, weights);
    g.step(experts);
    ggml_tensor * views[N_USED];
    for (int i = 0; i < N_USED; ++i) {
        views[i] = ggml_view_2d(c, experts, N, cur->ne[1], experts->nb[2], i*experts->nb[1]);
        g.step(views[i]);
    }
    ggml_tensor * moe = views[0];
    for (int i = 1; i < N_USED; ++i) {
        moe = ggml_add(c, moe, views[i]);
        g.step(moe);
    }
    if (!shexp_first) {
        shared();
    }
    ggml_tensor * sig = ggml_sigmoid(c, sgate);
    if (shexp_first && mark) {
        ggml_q35moe_fuse_mark(sig);
    }
    shexp = ggml_mul(c, shexp, sig);
    return ggml_add(c, ggml_add(c, moe, shexp), res);
}

static const test_case cases[] = {
    { "block norm, joint projection and its gate", 1, 2, 0, [](graph & g, const model & m, const data & d) {
        ggml_tensor * x = norm(g, m, var(g, d.x, N, d.n));
        g.out(x);
        g.out(mm(g, m, W_QKV, x));
        g.out(mm(g, m, W_GATE, x));
    } },
    { "block norm, q / k / v", 1, 3, 0, [](graph & g, const model & m, const data & d) {
        ggml_tensor * x = norm(g, m, var(g, d.x, N, d.n));
        g.out(x);
        g.out(mm(g, m, W_Q, x));
        g.out(mm(g, m, W_K, x));
        g.out(mm(g, m, W_V, x));
    } },
    { "block norm of a graph input", 1, 2, 0, [](graph & g, const model & m, const data & d) {
        ggml_tensor * x = norm(g, m, g.in(d.x, N, d.n));
        g.out(x);
        g.out(mm(g, m, W_QKV, x));
        g.out(mm(g, m, W_GATE, x));
    } },
    { "block norm, a node that is not a product reads it first", 0, 0, 0, [](graph & g, const model & m, const data & d) {
        ggml_tensor * x = norm(g, m, var(g, d.x, N, d.n));
        g.out(ggml_sqr(g.c, x));
        g.out(mm(g, m, W_QKV, x));
    } },
    { "block norm scaled in place before the products", 0, 0, 0, [](graph & g, const model & m, const data & d) {
        ggml_tensor * x = norm(g, m, var(g, d.x, N, d.n));
        g.step(ggml_scale_inplace(g.c, x, 0.5f));
        g.out(mm(g, m, W_QKV, x));
        g.out(mm(g, m, W_GATE, x));
    } },
    { "block norm, a product reads a view of it first", 0, 0, 0, [](graph & g, const model & m, const data & d) {
        ggml_tensor * x = norm(g, m, var(g, d.x, N, d.n));
        g.out(mm(g, m, W_DOWN_SHEXP, ggml_view_2d(g.c, x, N_FF, d.n, x->nb[1], 0)));
        g.out(mm(g, m, W_QKV, x));
    } },
    { "feed-forward in the stock order (the routed experts read the norm first)", 0, 0, 0, [](graph & g, const model & m, const data & d) {
        ggml_tensor * res = var(g, d.x, N, d.n);
        ggml_tensor * x   = norm(g, m, res);
        g.out(x);
        g.out(ffn(g, m, x, res, false));
    } },
    { "feed-forward with the shared expert first", 1, 2, 1, [](graph & g, const model & m, const data & d) {
        ggml_tensor * res = var(g, d.x, N, d.n);
        ggml_tensor * x   = norm(g, m, res);
        g.out(x);
        g.out(ffn(g, m, x, res, true));
    } },
    { "feed-forward with the shared expert first, nodes not marked (eval callback)", 1, 2, 0, [](graph & g, const model & m, const data & d) {
        ggml_tensor * res = var(g, d.x, N, d.n);
        ggml_tensor * x   = norm(g, m, res);
        g.out(x);
        g.out(ffn(g, m, x, res, true, false));
    } },
    { "two blocks: feed-forward, then the norm of the next block", 2, 4, 1, [](graph & g, const model & m, const data & d) {
        ggml_tensor * res = var(g, d.x, N, d.n);
        ggml_tensor * x   = norm(g, m, res);
        ggml_tensor * out = ffn(g, m, x, res, true);
        ggml_tensor * x2  = norm(g, m, out);
        g.out(out);
        g.out(mm(g, m, W_QKV, x2));
        g.out(mm(g, m, W_GATE, x2));
    } },
    { "gated norm of a delta net block", 1, 1, 0, [](graph & g, const model & m, const data & d) {
        // the delta net output is a view of a larger tensor
        ggml_tensor * big = var(g, d.y, 4096, d.n);
        ggml_tensor * zv  = var(g, d.z, 4096, d.n);
        g.step(big);
        g.step(zv);
        ggml_tensor * x   = ggml_view_4d(g.c, big, 128, 32, d.n - 1, 1, 128*sizeof(float), 4096*sizeof(float), 4096*sizeof(float)*(d.n - 1), 4096*sizeof(float));
        ggml_tensor * z   = ggml_reshape_4d(g.c, ggml_view_2d(g.c, zv, 4096, d.n - 1, 4096*sizeof(float), 0), 128, 32, d.n - 1, 1);
        ggml_tensor * o   = ggml_mul(g.c, ggml_mul(g.c, ggml_rms_norm(g.c, x, 1e-6f), m.w[W_SSM_NORM]), ggml_silu(g.c, z));
        ggml_q35moe_fuse_mark(o);
        g.out(o);
        g.out(mm(g, m, W_SSM_OUT, ggml_reshape_2d(g.c, o, 4096, d.n - 1)));
    }, 0, 0, 65 },
    { "gated norm of a delta net block, not marked (eval callback)", 0, 0, 0, [](graph & g, const model & m, const data & d) {
        ggml_tensor * x = ggml_reshape_4d(g.c, var(g, d.y, 4096, d.n), 128, 32, d.n, 1);
        ggml_tensor * z = ggml_reshape_4d(g.c, var(g, d.z, 4096, d.n), 128, 32, d.n, 1);
        ggml_tensor * o = ggml_mul(g.c, ggml_mul(g.c, ggml_rms_norm(g.c, x, 1e-6f), m.w[W_SSM_NORM]), ggml_silu(g.c, z));
        g.out(o);
        g.out(mm(g, m, W_SSM_OUT, ggml_reshape_2d(g.c, o, 4096, d.n)));
    } },
    { "gate of an attention block", 1, 1, 0, [](graph & g, const model & m, const data & d) {
        ggml_tensor * gate = var(g, d.z, 4096, d.n);
        ggml_tensor * attn = var(g, d.y, 4096, d.n);
        ggml_tensor * o    = ggml_mul(g.c, attn, ggml_sigmoid(g.c, gate));
        g.out(o);
        g.out(mm(g, m, W_ATTN_OUT, o));
    } },
    { "attention residual add, post-attention norm, feed-forward with the shared expert first (marked)", 1, 2, 1, [](graph & g, const model & m, const data & d) {
        ggml_tensor * res = var(g, d.x, N, d.n);
        ggml_tensor * s   = ggml_add(g.c, ggml_scale(g.c, var(g, d.x, N, d.n), -0.75f), res);
        ggml_q35moe_fuse_mark_entry(s, GGML_KPERF_QWEN35MOE_PFRES);
        ggml_tensor * x   = norm(g, m, s);
        g.out(s);
        g.out(ffn(g, m, x, s, true, true, true));
    }, 1, 1 },
    { "attention residual add, post-attention norm, feed-forward in the stock order (marked)", 0, 0, 0, [](graph & g, const model & m, const data & d) {
        ggml_tensor * res = var(g, d.x, N, d.n);
        ggml_tensor * s   = ggml_add(g.c, ggml_scale(g.c, var(g, d.x, N, d.n), -0.75f), res);
        ggml_q35moe_fuse_mark_entry(s, GGML_KPERF_QWEN35MOE_PFRES);
        ggml_tensor * x   = norm(g, m, s);
        g.out(ffn(g, m, x, s, false, true, true));
    }, 1, 1 },
    { "attention residual add marked with qwen35.pfaddnorm (2560 values), post-attention norm, feed-forward with the shared expert first", 1, 2, 1, [](graph & g, const model & m, const data & d) {
        ggml_tensor * res = var(g, d.x, N, d.n);
        ggml_tensor * s   = ggml_add(g.c, ggml_scale(g.c, var(g, d.x, N, d.n), -0.75f), res);
        ggml_q35moe_fuse_mark_entry(s, GGML_KPERF_QWEN35_PFADDNORM);
        ggml_tensor * x   = norm(g, m, s);
        g.out(s);
        g.out(ffn(g, m, x, s, true, true, true));
    }, 0, 1 },
    { "attention residual add, post-attention norm, nodes not marked (eval callback)", 1, 2, 0, [](graph & g, const model & m, const data & d) {
        ggml_tensor * res = var(g, d.x, N, d.n);
        ggml_tensor * s   = ggml_add(g.c, ggml_scale(g.c, var(g, d.x, N, d.n), -0.75f), res);
        ggml_tensor * x   = norm(g, m, s);
        g.out(ffn(g, m, x, s, true, false, false));
    } },
};

int main(int argc, char ** argv) {
    check(argc == 2, "usage: q35moe-hip-pffuse ABS_LIBDIR");
    setenv("GGML_KPERF_TRACE", "qwen35moe.pfq8,qwen35moe.ffntail,qwen35moe.pfres,qwen35moe.shgluq8,qwen35.pfaddnorm", 1);
    const bool pfq8  = ggml_kperf_on(GGML_KPERF_QWEN35MOE_PFQ8);
    const bool tail  = ggml_kperf_on(GGML_KPERF_QWEN35MOE_FFNTAIL);
    const bool pfres = ggml_kperf_on(GGML_KPERF_QWEN35MOE_PFRES);
    const bool shglu = ggml_kperf_on(GGML_KPERF_QWEN35MOE_SHGLUQ8);

    ggml_log_set(log_callback, nullptr);
    ggml_backend_load_all_from_path(argv[1]);
    model m;
    m.cpu = ggml_backend_init_by_name("CPU", nullptr);
    m.be  = ggml_backend_init_by_name("ROCm0", nullptr);
    check(m.be && m.cpu, "backends");

    std::mt19937_64 rng(4096);
    ggml_context * wctx = ggml_init({(N_W + 1)*ggml_tensor_overhead(), nullptr, true});
    for (int j = 0; j < N_W; ++j) {
        m.w[j] = ggml_new_tensor_3d(wctx, defs[j].type, defs[j].ne[0], defs[j].ne[1], defs[j].ne[2]);
        ggml_set_name(m.w[j], defs[j].name);
    }
    ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors(wctx, m.be);
    check(wbuf != nullptr, "allocation");
    ggml_backend_buffer_set_usage(wbuf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    for (int j = 0; j < N_W; ++j) {
        // norm weights near 1, router and shared expert gate rows small
        std::vector<char> bytes = random_weight(defs[j].type, ggml_nbytes(m.w[j]), rng, j == W_GATE_INP_SHEXP ? 0.1f : 0.05f);
        if (j == W_NORM || j == W_SSM_NORM) {
            for (size_t i = 0; i < bytes.size(); i += sizeof(float)) {
                float v;
                std::memcpy(&v, bytes.data() + i, sizeof(v));
                v = 1.0f + 4.0f*v;
                std::memcpy(bytes.data() + i, &v, sizeof(v));
            }
        }
        ggml_backend_tensor_set(m.w[j], bytes.data(), 0, bytes.size());
    }

    std::normal_distribution<float> nd(0.0f, 1.0f);
    // the kept buffer grows from the first size to the second and is larger than needed later
    // 65: the gated norm has 64 tokens; 64 / 63: the fewest tokens of pfq8 and pfres and one fewer; 9 / 8: shgluq8 on MMQ, then MMVQ
    static const int64_t sizes[] = { 300, 1024, 65, 64, 63, 16, 9, 8 };
    uint64_t hash    = 0xcbf29ce484222325ull;
    long     n_count = 0;
    long     n_order = 0;
    for (const int64_t n : sizes) {
        data d;
        d.n = n;
        auto fill = [&](std::vector<float> & v, size_t count, size_t row) {
            v.resize(count);
            for (size_t i = 0; i < count; ++i) {
                // every token has its own size, some values are 0 (a block of 32 zeros quantizes as in the stock kernel)
                const size_t tok = i/row;
                v[i] = (i/32) % 97 == 5 ? 0.0f : (0.2f + 0.1f*(tok % 7))*nd(rng);
            }
        };
        fill(d.x, N*n, N);
        fill(d.y, 4096*n, 4096);
        fill(d.z, 4096*n, 4096);

        std::vector<uint64_t> ffn_hash;
        for (const test_case & tc : cases) {
            graph g;
            tc.build(g, m, d);
            g_made = g_taken = g_tail = g_res = g_shglu = g_addnorm = 0;
            const std::vector<float> got = run(m, g);
            uint64_t h = 0xcbf29ce484222325ull;
            for (size_t i = 0; i < got.size()*sizeof(float); ++i) {
                h    = (h    ^ ((const unsigned char *) got.data())[i])*0x100000001b3ull;
                hash = (hash ^ ((const unsigned char *) got.data())[i])*0x100000001b3ull;
            }
            const bool big     = n >= tc.from;
            const int  e_made  = pfq8 && big ? tc.made  : 0;
            const int  e_taken = pfq8 && big ? tc.taken : 0;
            // the backend takes the tail in any graph with this order, the model builds it only from 64 tokens
            const int  e_tail  = tail ? tc.tail : 0;
            // pfres from 64 tokens, as pfq8; shgluq8 wherever the down product runs on MMQ (the graph code marks it from 64 tokens)
            const int  e_res   = pfres && n >= 64 ? tc.res : 0;
            const int  e_shglu = shglu && n > 8 ? tc.shglu : 0;
            const bool ok = g_made == e_made && g_taken == e_taken && g_tail == e_tail && g_res == e_res && g_shglu == e_shglu && g_addnorm == 0;
            std::printf("%4lld tokens, %s: hash %016llx, copies %d taken %d tails %d pfres %d shgluq8 %d pfaddnorm %d (expected %d %d %d %d %d 0)%s\n",
                (long long) n, tc.name, (unsigned long long) h, g_made, g_taken, g_tail, g_res, g_shglu, g_addnorm, e_made, e_taken, e_tail, e_res, e_shglu,
                ok ? "" : " COUNT");
            n_count += !ok;
            if (std::strncmp(tc.name, "feed-forward", 12) == 0) {
                ffn_hash.push_back(h);
            }
        }
        n_order += ffn_hash.size() != 3 || ffn_hash[0] != ffn_hash[1] || ffn_hash[0] != ffn_hash[2];
    }
    std::printf("hash %016llx\n", (unsigned long long) hash);
    check(n_order == 0, "the orders of the feed-forward (and the graph without marks) differ");
    check(n_count == 0, "unexpected number of copies, products that took one or tail kernels");
    std::printf("PASS pfq8 %s, ffntail %s, pfres %s, shgluq8 %s\n", pfq8 ? "on" : "off", tail ? "on" : "off", pfres ? "on" : "off", shglu ? "on" : "off");
    ggml_backend_buffer_free(wbuf);
    ggml_free(wctx);
    ggml_backend_free(m.be);
    ggml_backend_free(m.cpu);
    return 0;
}
