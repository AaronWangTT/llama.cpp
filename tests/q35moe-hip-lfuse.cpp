// Fixture for qwen35moe.decq8, qwen35moe.addnorm, qwen35moe.sumnorm and qwen35moe.attnpost (ggml/src/ggml-cuda/q35moe-lfuse.cuh), the fused
// kernels of the decode batches of 1 to 8 tokens.
// decq8: a block norm, the gated norm op of a delta net block or the gate of an attention block also writes the Q8_1 copy of its output,
// and the vector products after it read that copy. addnorm: the residual add and the norm after it in one kernel. sumnorm: the end of the
// feed-forward op of 2 to 4 tokens and the norm of the next block in one kernel. attnpost: the Hadamard product of 64 that rotates the
// attention output back, the copy of the gate, its sigmoid and the product in one kernel.
// Every graph runs through the scheduler as llama.cpp runs it. The fixture prints a hash of all results (producer outputs and products);
// it must be the same with the entries on and off (GGML_KPERF_OFF). With GGML_KPERF_TRACE (the fixture sets it) the backend logs the copies
// that producers wrote, the products that took one and every addnorm, sumnorm and attnpost kernel; the fixture checks these counts: the expected
// number with the entries on, none with them off. Cases in which no copy may be written or taken: the nodes are not marked (as with an
// eval callback), a node that is not a product reads the output first, a product of one column that runs fused with the add after it,
// a node writes into the rows between two products.
// Nodes are marked for the fused kernels (ggml_q35moe_fuse_mark) as the graph code of qwen35moe marks them without an eval callback.
// The joint projection of a delta net block is one mvsharen op for 2 to 5 tokens, with qwen35moe.mv8 for 2 to 8 tokens: the hash is the same with it off.
//   [GGML_KPERF_OFF=qwen35moe.decq8,qwen35moe.addnorm,qwen35moe.sumnorm,qwen35moe.attnpost,qwen35moe.mv8] q35moe-hip-lfuse ABS_LIBDIR
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-kperf.h"
#include "ggml-q35moe-ffn.h"
#include "ggml-qwen35-decode.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <utility>
#include <vector>

constexpr int N      = 2048;
constexpr int N_FF   = 512;
constexpr int N_EXP  = 256;
constexpr int N_VAL  = 4096;

enum { W_QKV, W_GATE, W_Q, W_K, W_V, W_SSM_OUT, W_ATTN_OUT,
       W_ROUTER, W_UP_EXPS, W_GATE_EXPS, W_DOWN_EXPS, W_GATE_INP_SHEXP, W_UP_SHEXP, W_GATE_SHEXP, W_DOWN_SHEXP,
       W_NORM, W_NORM2, W_SSM_NORM, W_ROT64, N_W };

struct weight_def {
    const char * name;
    ggml_type    type;
    int64_t      ne[3];
};

// names and types of Qwen3.6-35B-A3B-UD-Q4_K_XL, fewer rows for the dense products; the feed-forward weights in the order of the op sources
static const weight_def defs[N_W] = {
    { "blk.0.attn_qkv.weight",           GGML_TYPE_Q8_0, { N,     1024,  1     } },
    { "blk.0.attn_gate.weight",          GGML_TYPE_Q8_0, { N,     512,   1     } },
    { "blk.3.attn_q.weight",             GGML_TYPE_Q8_0, { N,     1024,  1     } },
    { "blk.3.attn_k.weight",             GGML_TYPE_Q8_0, { N,     256,   1     } },
    { "blk.3.attn_v.weight",             GGML_TYPE_Q8_0, { N,     256,   1     } },
    { "blk.0.ssm_out.weight",            GGML_TYPE_Q8_0, { N_VAL, N,     1     } },
    { "blk.3.attn_output.weight",        GGML_TYPE_Q8_0, { N_VAL, N,     1     } },
    { "blk.0.ffn_gate_inp.weight",       GGML_TYPE_F32,  { N,     N_EXP, 1     } },
    { "blk.0.ffn_up_exps.weight",        GGML_TYPE_Q4_K, { N,     N_FF,  N_EXP } },
    { "blk.0.ffn_gate_exps.weight",      GGML_TYPE_Q4_K, { N,     N_FF,  N_EXP } },
    { "blk.0.ffn_down_exps.weight",      GGML_TYPE_Q5_K, { N_FF,  N,     N_EXP } },
    { "blk.0.ffn_gate_inp_shexp.weight", GGML_TYPE_F32,  { N,     1,     1     } },
    { "blk.0.ffn_up_shexp.weight",       GGML_TYPE_Q8_0, { N,     N_FF,  1     } },
    { "blk.0.ffn_gate_shexp.weight",     GGML_TYPE_Q8_0, { N,     N_FF,  1     } },
    { "blk.0.ffn_down_shexp.weight",     GGML_TYPE_Q8_0, { N_FF,  N,     1     } },
    { "blk.0.attn_norm.weight",          GGML_TYPE_F32,  { N,     1,     1     } },
    { "blk.0.post_attention_norm.weight", GGML_TYPE_F32, { N,     1,     1     } },
    { "blk.0.ssm_norm.weight",           GGML_TYPE_F32,  { 128,   1,     1     } },
    { "attn_rot_v",                      GGML_TYPE_F32,  { 64,    64,    1     } },
};

static void check(bool ok, const char * what) {
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", what); std::exit(1); }
}

// counts of the log lines of the backend since the last reset
static int g_made    = 0;
static int g_taken   = 0;
static int g_addnorm = 0;
static int g_sumnorm = 0;
static int g_attnpost = 0;

static void log_callback(ggml_log_level level, const char * text, void *) {
    int nodes = 0, made = 0, taken = 0;
    const char * p = std::strstr(text, "qwen35moe.decq8: graph of ");
    if (p && std::sscanf(p, "qwen35moe.decq8: graph of %d nodes, %d producers wrote a Q8_1 copy, %d products took one", &nodes, &made, &taken) == 3) {
        g_made  += made;
        g_taken += taken;
        return;
    }
    if (std::strstr(text, "Q35MOE_ADDNORM_HIT")) {
        g_addnorm++;
        return;
    }
    if (std::strstr(text, "Q35MOE_SUMNORM_HIT")) {
        g_sumnorm++;
        return;
    }
    if (std::strstr(text, "Q35MOE_ATTNPOST_HIT")) {
        g_attnpost++;
        return;
    }
    if (std::strstr(text, "Q35MOE_DECQ8_HIT")) {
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
        check((int64_t) data.size() >= ne0*ne1, "input size");
        ggml_tensor * t = ggml_new_tensor_2d(c, GGML_TYPE_F32, ne0, ne1);
        ggml_set_input(t);
        in_f32.emplace_back(t, std::vector<float>(data.begin(), data.begin() + ne0*ne1));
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
        check(ggml_is_contiguous(t), "output layout");
        std::vector<float> v(ggml_nelements(t));
        ggml_backend_tensor_get(t, v.data(), 0, v.size()*sizeof(float));
        res.insert(res.end(), v.begin(), v.end());
    }
    ggml_backend_sched_free(sched);
    return res;
}

// the values of one case
struct data {
    int64_t n; // tokens
    std::vector<float> x, r, y, z, w; // [N, n] twice, [N_VAL, n] twice, [2*N_VAL, n]
};

// expected counts with all entries on: copies written, products that took one, addnorm, sumnorm and attnpost kernels
struct counts {
    int made, taken, addnorm, sumnorm, attnpost = 0;
};

struct test_case {
    const char * name;
    std::function<counts(int64_t n)> expect;
    std::function<void(graph &, const model &, const data &)> build;
    bool hash2 = false; // in the second hash, so that the first one stays the hash of the cases before qwen35moe.mv8
};

static ggml_tensor * mm(graph & g, const model & m, int w, ggml_tensor * x) {
    return ggml_mul_mat(g.c, m.w[w], x);
}

// a computed tensor with the values of an input, so that the graph input is not the tensor the nodes read
static ggml_tensor * var(graph & g, const std::vector<float> & data, int64_t ne0, int64_t ne1) {
    return ggml_dup(g.c, g.in(data, ne0, ne1));
}

// the block norm of the graph code, marked as qwen35moe marks it
static ggml_tensor * norm(graph & g, const model & m, ggml_tensor * x, int w = W_NORM, bool mark = true) {
    ggml_tensor * t = ggml_mul(g.c, ggml_rms_norm(g.c, x, 1e-6f), m.w[w]);
    if (mark) {
        ggml_q35moe_fuse_mark(t);
    }
    return t;
}

// the two products of the linear attention input: mvsharen for 2 to 5 tokens (to 8 with qwen35moe.mv8), else two MUL_MAT; returns the number of products
static int qkvz(graph & g, const model & m, ggml_tensor * x) {
    ggml_tensor * ws[2] = { m.w[W_QKV], m.w[W_GATE] };
    if (ggml_tensor * op = ggml_q35moe_try_mvsharen(g.c, ws, 2, x)) {
        g.out(op);
        return 1;
    }
    g.out(mm(g, m, W_QKV, x));
    g.out(mm(g, m, W_GATE, x));
    return 2;
}

// the feed-forward op of 2 to 4 tokens with its residual, marked for qwen35moe.sumnorm; nullptr for other token counts
static ggml_tensor * ffnm(graph & g, const model & m, ggml_tensor * x, ggml_tensor * res, bool mark = true) {
    ggml_tensor * w[GGML_Q35MOE_FFN1_N_SRC - GGML_Q35MOE_FFN1_GATE_INP];
    for (int j = 0; j < GGML_Q35MOE_FFN1_N_SRC - GGML_Q35MOE_FFN1_GATE_INP; ++j) {
        w[j] = m.w[W_ROUTER + j];
    }
    ggml_tensor * op = ggml_q35moe_try_ffnm(g.c, x, res, w);
    if (op && mark) {
        ggml_q35moe_fuse_mark(op);
    }
    return op;
}

// the end of an attention block as build_attn() and qwen35moe build it: the attention output [4096, n] rotated back by the Hadamard
// product of 64 (llama_mul_mat_hadamard), times the sigmoid of the gate, a view of the joint Q / gate product made contiguous
static ggml_tensor * attn_end(graph & g, const model & m, const data & d, bool mark) {
    // the joint product and the attention output are computed before (in the model: the products of the block, then the attention)
    ggml_tensor * qg   = var(g, d.w, 2*N_VAL, d.n);
    ggml_tensor * attn = var(g, d.y, N_VAL, d.n);
    g.step(qg);
    g.step(attn);
    ggml_tensor * res  = ggml_reshape_2d(g.c, attn, 64, ggml_nelements(attn)/64);
    res = ggml_mul_mat(g.c, m.w[W_ROT64], res);
    ggml_mul_mat_set_hint(res, GGML_HINT_SRC0_IS_HADAMARD);
    res = ggml_reshape_4d(g.c, res, attn->ne[0], attn->ne[1], attn->ne[2], attn->ne[3]);
    ggml_tensor * gate = ggml_view_3d(g.c, qg, 256, 16, d.n, 2*256*sizeof(float), 2*N_VAL*sizeof(float), 256*sizeof(float));
    gate = ggml_cont_2d(g.c, gate, N_VAL, d.n);
    ggml_tensor * o = ggml_mul(g.c, res, ggml_sigmoid(g.c, gate));
    if (mark) {
        ggml_q35moe_fuse_mark(o);
    }
    return o;
}

// qkvz() makes one mvsharen op
static bool few(int64_t n) { return ggml_q35moe_mvsharen_enabled() && n >= 2 && n <= ggml_q35moe_mvsharen_ncols(); }
static bool ffnm_n(int64_t n) { return n >= 2 && n <= ggml_q35moe_ffnm_max; }

static const test_case cases[] = {
    { "block norm, joint projection and its gate",
      [](int64_t n) { return counts{ 1, few(n) ? 1 : 2, 0, 0 }; },
      [](graph & g, const model & m, const data & d) {
        ggml_tensor * x = norm(g, m, var(g, d.x, N, d.n));
        g.out(x);
        qkvz(g, m, x);
    } },
    { "block norm, q / k / v",
      [](int64_t) { return counts{ 1, 3, 0, 0 }; },
      [](graph & g, const model & m, const data & d) {
        ggml_tensor * x = norm(g, m, var(g, d.x, N, d.n));
        g.out(x);
        g.out(mm(g, m, W_Q, x));
        g.out(mm(g, m, W_K, x));
        g.out(mm(g, m, W_V, x));
    } },
    { "block norm, q / k / v in one op",
      [](int64_t n) { return counts{ 1, few(n) ? 1 : 3, 0, 0 }; },
      [](graph & g, const model & m, const data & d) {
        ggml_tensor * x = norm(g, m, var(g, d.x, N, d.n));
        g.out(x);
        ggml_tensor * ws[3] = { m.w[W_Q], m.w[W_K], m.w[W_V] };
        if (ggml_tensor * op = ggml_q35moe_try_mvsharen(g.c, ws, 3, x)) {
            g.out(op);
        } else {
            g.out(mm(g, m, W_Q, x));
            g.out(mm(g, m, W_K, x));
            g.out(mm(g, m, W_V, x));
        }
    }, true },
    { "block norm, not marked (eval callback)",
      [](int64_t) { return counts{ 0, 0, 0, 0 }; },
      [](graph & g, const model & m, const data & d) {
        ggml_tensor * x = norm(g, m, var(g, d.x, N, d.n), W_NORM, false);
        g.out(x);
        qkvz(g, m, x);
    } },
    { "block norm, a node that is not a product reads it first",
      [](int64_t) { return counts{ 0, 0, 0, 0 }; },
      [](graph & g, const model & m, const data & d) {
        ggml_tensor * x = norm(g, m, var(g, d.x, N, d.n));
        g.out(ggml_sqr(g.c, x));
        g.out(mm(g, m, W_Q, x));
    } },
    { "block norm, a node writes into its rows between the products",
      [](int64_t) { return counts{ 1, 1, 0, 0 }; },
      [](graph & g, const model & m, const data & d) {
        ggml_tensor * x = norm(g, m, var(g, d.x, N, d.n));
        g.out(mm(g, m, W_Q, x));
        g.step(ggml_scale_inplace(g.c, x, 0.5f));
        g.out(mm(g, m, W_K, x));
    } },
    { "residual add, norm and the joint projection",
      [](int64_t n) { return counts{ 1, few(n) ? 1 : 2, 1, 0 }; },
      [](graph & g, const model & m, const data & d) {
        ggml_tensor * a = var(g, d.x, N, d.n);
        ggml_tensor * b = var(g, d.r, N, d.n);
        ggml_tensor * s = ggml_add(g.c, a, b);
        ggml_q35moe_fuse_mark(s);
        ggml_tensor * x = norm(g, m, s, W_NORM2);
        g.out(s);
        g.out(x);
        qkvz(g, m, x);
    } },
    { "residual add (in place) and norm, the projection",
      [](int64_t n) { return counts{ 1, few(n) ? 1 : 2, 1, 0 }; },
      [](graph & g, const model & m, const data & d) {
        ggml_tensor * a = var(g, d.x, N, d.n);
        ggml_tensor * b = var(g, d.r, N, d.n);
        ggml_tensor * s = ggml_add_inplace(g.c, a, b);
        ggml_q35moe_fuse_mark(s);
        ggml_tensor * x = norm(g, m, s, W_NORM2);
        g.out(s);
        g.out(x);
        qkvz(g, m, x);
    } },
    { "residual add and norm, the norm read by a node that is not a product",
      [](int64_t) { return counts{ 0, 0, 1, 0 }; },
      [](graph & g, const model & m, const data & d) {
        ggml_tensor * a = var(g, d.x, N, d.n);
        ggml_tensor * b = var(g, d.r, N, d.n);
        ggml_tensor * s = ggml_add(g.c, a, b);
        ggml_q35moe_fuse_mark(s);
        ggml_tensor * x = norm(g, m, s, W_NORM2, false);
        g.out(s);
        g.out(ggml_sqr(g.c, x));
    } },
    { "residual add and norm, not marked (eval callback)",
      [](int64_t) { return counts{ 0, 0, 0, 0 }; },
      [](graph & g, const model & m, const data & d) {
        ggml_tensor * a = var(g, d.x, N, d.n);
        ggml_tensor * b = var(g, d.r, N, d.n);
        ggml_tensor * s = ggml_add(g.c, a, b);
        ggml_tensor * x = norm(g, m, s, W_NORM2, false);
        g.out(s);
        g.out(x);
    } },
    { "feed-forward op, the norm of the next block and its projections",
      [](int64_t n) { return ffnm_n(n) ? counts{ 1, few(n) ? 1 : 2, 0, 1 } : counts{ 1, few(n) ? 1 : 2, 0, 0 }; },
      [](graph & g, const model & m, const data & d) {
        ggml_tensor * res = var(g, d.r, N, d.n);
        ggml_tensor * x   = norm(g, m, var(g, d.x, N, d.n), W_NORM2, false);
        ggml_tensor * out = ffnm(g, m, x, res);
        if (out == nullptr) {
            out = ggml_add(g.c, x, res);
        }
        g.out(out);
        ggml_tensor * x2 = norm(g, m, out);
        g.out(x2);
        qkvz(g, m, x2);
    } },
    { "feed-forward op and the norm of the next block, not marked (eval callback)",
      [](int64_t) { return counts{ 0, 0, 0, 0 }; },
      [](graph & g, const model & m, const data & d) {
        ggml_tensor * res = var(g, d.r, N, d.n);
        ggml_tensor * x   = norm(g, m, var(g, d.x, N, d.n), W_NORM2, false);
        ggml_tensor * out = ffnm(g, m, x, res, false);
        if (out == nullptr) {
            out = ggml_add(g.c, x, res);
        }
        g.out(out);
        ggml_tensor * x2 = norm(g, m, out, W_NORM, false);
        g.out(x2);
        qkvz(g, m, x2);
    } },
    { "gated norm op of a delta net block and the output product",
      [](int64_t) { return counts{ 1, 1, 0, 0 }; },
      [](graph & g, const model & m, const data & d) {
        ggml_tensor * x = ggml_reshape_3d(g.c, var(g, d.y, N_VAL, d.n), 128, 32, d.n);
        ggml_tensor * z = ggml_reshape_3d(g.c, var(g, d.z, N_VAL, d.n), 128, 32, d.n);
        ggml_tensor * o = ggml_qwen35_try_post1(g.c, x, m.w[W_SSM_NORM], z, 1e-6f);
        check(o != nullptr, "post1 op");
        ggml_q35moe_fuse_mark(o);
        g.out(o);
        g.out(mm(g, m, W_SSM_OUT, ggml_reshape_2d(g.c, o, N_VAL, d.n)));
    } },
    { "gated norm op, not marked (eval callback)",
      [](int64_t) { return counts{ 0, 0, 0, 0 }; },
      [](graph & g, const model & m, const data & d) {
        ggml_tensor * x = ggml_reshape_3d(g.c, var(g, d.y, N_VAL, d.n), 128, 32, d.n);
        ggml_tensor * z = ggml_reshape_3d(g.c, var(g, d.z, N_VAL, d.n), 128, 32, d.n);
        ggml_tensor * o = ggml_qwen35_try_post1(g.c, x, m.w[W_SSM_NORM], z, 1e-6f);
        check(o != nullptr, "post1 op");
        g.out(o);
        g.out(mm(g, m, W_SSM_OUT, ggml_reshape_2d(g.c, o, N_VAL, d.n)));
    } },
    { "end of an attention block and the output product",
      [](int64_t) { return counts{ 1, 1, 0, 0, 1 }; },
      [](graph & g, const model & m, const data & d) {
        ggml_tensor * o = attn_end(g, m, d, true);
        g.out(mm(g, m, W_ATTN_OUT, o));
    } },
    { "end of an attention block, the output product and the residual add",
      [](int64_t n) { return n == 1 ? counts{ 0, 0, 0, 0, 1 } : counts{ 1, 1, 0, 0, 1 }; },
      [](graph & g, const model & m, const data & d) {
        // the residual is computed before, so that the add follows the product (a product of one column runs fused with it)
        ggml_tensor * r = var(g, d.r, N, d.n);
        g.step(r);
        ggml_tensor * o = attn_end(g, m, d, true);
        g.out(ggml_add(g.c, mm(g, m, W_ATTN_OUT, o), r));
    } },
    { "end of an attention block, its product read back",
      [](int64_t) { return counts{ 1, 1, 0, 0, 1 }; },
      [](graph & g, const model & m, const data & d) {
        ggml_tensor * o = attn_end(g, m, d, true);
        g.out(o);
        g.out(mm(g, m, W_ATTN_OUT, o));
    } },
    { "end of an attention block, not marked (eval callback)",
      [](int64_t) { return counts{ 0, 0, 0, 0, 0 }; },
      [](graph & g, const model & m, const data & d) {
        ggml_tensor * o = attn_end(g, m, d, false);
        g.out(mm(g, m, W_ATTN_OUT, o));
    } },
    { "gate of an attention block and the output product",
      [](int64_t) { return counts{ 1, 1, 0, 0 }; },
      [](graph & g, const model & m, const data & d) {
        ggml_tensor * gate = var(g, d.z, N_VAL, d.n);
        ggml_tensor * attn = var(g, d.y, N_VAL, d.n);
        ggml_tensor * o    = ggml_mul(g.c, attn, ggml_sigmoid(g.c, gate));
        ggml_q35moe_fuse_mark(o);
        g.out(o);
        g.out(mm(g, m, W_ATTN_OUT, o));
    } },
    { "gate of an attention block, the output product and the residual add",
      [](int64_t n) { return n == 1 ? counts{ 0, 0, 0, 0 } : counts{ 1, 1, 0, 0 }; },
      [](graph & g, const model & m, const data & d) {
        ggml_tensor * r = var(g, d.r, N, d.n);
        g.step(r);
        ggml_tensor * gate = var(g, d.z, N_VAL, d.n);
        ggml_tensor * attn = var(g, d.y, N_VAL, d.n);
        ggml_tensor * o    = ggml_mul(g.c, attn, ggml_sigmoid(g.c, gate));
        ggml_q35moe_fuse_mark(o);
        g.out(o);
        g.out(ggml_add(g.c, mm(g, m, W_ATTN_OUT, o), r));
    } },
};

int main(int argc, char ** argv) {
    check(argc == 2, "usage: q35moe-hip-lfuse ABS_LIBDIR");
    setenv("GGML_KPERF_TRACE", "qwen35moe.decq8,qwen35moe.addnorm,qwen35moe.sumnorm,qwen35moe.attnpost", 1);
    const bool decq8    = ggml_kperf_on(GGML_KPERF_QWEN35MOE_DECQ8);
    const bool addnorm  = ggml_kperf_on(GGML_KPERF_QWEN35MOE_ADDNORM);
    const bool sumnorm  = ggml_kperf_on(GGML_KPERF_QWEN35MOE_SUMNORM);
    const bool attnpost = ggml_kperf_on(GGML_KPERF_QWEN35MOE_ATTNPOST);
    const bool all      = decq8 && addnorm && sumnorm && attnpost;

    ggml_log_set(log_callback, nullptr);
    ggml_backend_load_all_from_path(argv[1]);
    model m;
    m.cpu = ggml_backend_init_by_name("CPU", nullptr);
    m.be  = ggml_backend_init_by_name("ROCm0", nullptr);
    check(m.be && m.cpu, "backends");

    std::mt19937_64 rng(2048);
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
        if (j == W_NORM || j == W_NORM2 || j == W_SSM_NORM) {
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
    uint64_t hash    = 0xcbf29ce484222325ull;
    uint64_t hash2   = 0xcbf29ce484222325ull;
    long     n_count = 0;
    for (int64_t n = 1; n <= 8; ++n) {
        data d;
        d.n = n;
        auto fill = [&](std::vector<float> & v, size_t count, size_t row) {
            v.resize(count);
            for (size_t i = 0; i < count; ++i) {
                // every token has its own size, some blocks of 32 values are 0 (they quantize as in the stock kernel)
                const size_t tok = i/row;
                v[i] = (i/32) % 37 == 5 ? 0.0f : (0.2f + 0.1f*(tok % 7))*nd(rng);
            }
        };
        fill(d.x, N*n, N);
        fill(d.r, N*n, N);
        fill(d.y, N_VAL*n, N_VAL);
        fill(d.z, N_VAL*n, N_VAL);
        fill(d.w, 2*N_VAL*n, 2*N_VAL);

        for (const test_case & tc : cases) {
            graph g;
            tc.build(g, m, d);
            g_made = g_taken = g_addnorm = g_sumnorm = g_attnpost = 0;
            const std::vector<float> got = run(m, g);
            uint64_t h = 0xcbf29ce484222325ull;
            uint64_t & total = tc.hash2 ? hash2 : hash;
            for (size_t i = 0; i < got.size()*sizeof(float); ++i) {
                h     = (h     ^ ((const unsigned char *) got.data())[i])*0x100000001b3ull;
                total = (total ^ ((const unsigned char *) got.data())[i])*0x100000001b3ull;
            }
            // with an entry off the counts of the others are only checked to be no larger
            const counts e = tc.expect(n);
            const int e_made    = decq8 ? e.made : 0;
            const int e_taken   = decq8 ? e.taken : 0;
            const int e_addnorm = addnorm ? e.addnorm : 0;
            const int e_sumnorm = sumnorm ? e.sumnorm : 0;
            const int e_attnpost = attnpost ? e.attnpost : 0;
            const bool ok = all ? (g_made == e_made && g_taken == e_taken && g_addnorm == e_addnorm && g_sumnorm == e_sumnorm && g_attnpost == e_attnpost) :
                (g_made <= e_made && g_taken <= e_taken && g_addnorm == e_addnorm && g_sumnorm == e_sumnorm && g_attnpost == e_attnpost &&
                 (decq8 || g_made + g_taken == 0));
            std::printf("%lld tokens, %s: hash %016llx, copies %d taken %d addnorm %d sumnorm %d attnpost %d (expected %d %d %d %d %d)%s\n", (long long) n, tc.name,
                (unsigned long long) h, g_made, g_taken, g_addnorm, g_sumnorm, g_attnpost, e_made, e_taken, e_addnorm, e_sumnorm, e_attnpost, ok ? "" : " COUNT");
            n_count += !ok;
        }
    }
    std::printf("hash %016llx\n", (unsigned long long) hash);
    std::printf("hash2 %016llx\n", (unsigned long long) hash2);
    check(n_count == 0, "unexpected number of copies, products that took one, addnorm, sumnorm or attnpost kernels");
    std::printf("PASS decq8 %s, addnorm %s, sumnorm %s, attnpost %s\n", decq8 ? "on" : "off", addnorm ? "on" : "off", sumnorm ? "on" : "off",
        attnpost ? "on" : "off");
    ggml_backend_buffer_free(wbuf);
    ggml_free(wctx);
    ggml_backend_free(m.be);
    ggml_backend_free(m.cpu);
    return 0;
}
