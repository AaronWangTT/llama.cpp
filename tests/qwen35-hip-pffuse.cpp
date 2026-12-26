// Fixture for the prompt kernels of qwen35 (Qwen3.5 dense, 2560 values per token) on gfx1103:
//   qwen35.upq8       a dense Q4_K up product writes the quantized SwiGLU values on full XS tiles
//   qwen35.gluq8      the SwiGLU of the feed-forward writes the Q8_1 copy that the down product on MMQ reads (q35moe-exptail.cuh, mmq.cu)
//   qwen35.qshare     the Q4_K / Q5_K products of one block input share one Q8_1 copy (q35moe-qshare.cuh)
//   qwen35.pfaddnorm  the residual add and the block norm after it in one kernel (q35moe-pfq8.cuh)
// Every graph runs through the scheduler as llama.cpp runs it. The fixture prints a hash of all results; it must be the same with the
// entries on and off (GGML_KPERF_OFF), and with qwen35.q6k_mmq on and off each. With GGML_KPERF_TRACE (the fixture sets it) the backend
// logs every fused kernel; the fixture checks these counts: the expected number with the entries on, none with them off.
// Nodes are marked for the fused kernels (ggml_q35moe_fuse_mark) as the graph code of qwen35 marks them without an eval callback.
// Cases in which a path must not run: a second reader of the SwiGLU, no mark (eval callback), 8 tokens or fewer (MMVQ), a Q6_K down of
// more than 128 tokens with qwen35.q6k_mmq off (hipBLAS), a norm changed in place between its products (the copy is dropped), a Q6_K v and
// the Q8_0 alpha / beta (they quantize their own input), an add that is not marked, a norm with a second reader, an ADD or ROPE right after
// the norm (fused by the stock graph loop), an add marked without an entry or with the entry of qwen35moe.pfres (rules of 2048 values).
//   [GGML_KPERF_OFF=qwen35.gluq8,qwen35.qshare,qwen35.pfaddnorm] [GGML_QWEN35_Q6K_MMQ=1] qwen35-hip-pffuse ABS_LIBDIR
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

constexpr int N    = 2560;
constexpr int N_FF = 9216;

enum { W_GATE, W_UP, W_DOWN4, W_DOWN6, W_QKV, W_Z, W_BETA, W_ALPHA, W_Q, W_K, W_V4, W_V6, W_NORM, N_W };

struct weight_def {
    const char * name;
    ggml_type    type;
    int64_t      ne[2];
};

// names and types of Qwen3.5-4B-Q4_K_M, fewer rows for the block input products
static const weight_def defs[N_W] = {
    { "blk.0.ffn_gate.weight",     GGML_TYPE_Q4_K, { N,    N_FF } },
    { "blk.0.ffn_up.weight",       GGML_TYPE_Q4_K, { N,    N_FF } },
    { "blk.0.ffn_down.weight",     GGML_TYPE_Q4_K, { N_FF, N    } },
    { "blk.1.ffn_down.weight",     GGML_TYPE_Q6_K, { N_FF, N    } },
    { "blk.0.attn_qkv.weight",     GGML_TYPE_Q5_K, { N,    1024 } },
    { "blk.0.attn_gate.weight",    GGML_TYPE_Q4_K, { N,    512  } },
    { "blk.0.ssm_beta.weight",     GGML_TYPE_Q8_0, { N,    32   } },
    { "blk.0.ssm_alpha.weight",    GGML_TYPE_Q8_0, { N,    32   } },
    { "blk.3.attn_q.weight",       GGML_TYPE_Q4_K, { N,    1024 } },
    { "blk.3.attn_k.weight",       GGML_TYPE_Q4_K, { N,    256  } },
    { "blk.3.attn_v.weight",       GGML_TYPE_Q4_K, { N,    256  } },
    { "blk.7.attn_v.weight",       GGML_TYPE_Q6_K, { N,    256  } },
    { "blk.0.attn_norm.weight",    GGML_TYPE_F32,  { N,    1    } },
};

static void check(bool ok, const char * what) {
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", what); std::exit(1); }
}

// counts of the trace lines of the backend since the last reset
struct counts {
    int gluq8   = 0;
    int upq8    = 0;
    int split   = 0; // split products that also write the quantized SwiGLU
    int kept    = 0; // qshare: products that quantized and kept their input
    int shared  = 0; // qshare: products that took the input of the product before
    int addnorm = 0;
    int pfres   = 0; // qwen35moe.pfres kernels: none at 2560 values
    bool operator==(const counts & o) const {
        return gluq8 == o.gluq8 && upq8 == o.upq8 && split == o.split && kept == o.kept && shared == o.shared && addnorm == o.addnorm && pfres == o.pfres;
    }
};
static counts g_got;
static int dm4 = 0, dm5 = 0, dm_up = 0;
static int packed = 0, packed_up = 0, roll5 = 0, vec6 = 0;

static void log_callback(ggml_log_level level, const char * text, void *) {
    int nodes = 0, a = 0, b = 0;
    if (std::strstr(text, "QWEN35_XS_PACK_HIT")) {
        packed++;
        packed_up += std::strstr(text, "upq8=1") != nullptr;
        return;
    }
    if (std::strstr(text, "QWEN35_XS_ROLL5_HIT")) {
        roll5++;
        return;
    }
    if (std::strstr(text, "QWEN35_XS_VEC6_HIT")) {
        vec6++;
        return;
    }
    if (std::strstr(text, "QWEN35_XS_DM4_HIT")) {
        dm4++;
        dm_up += std::strstr(text, "upq8=1") != nullptr;
        return;
    }
    if (std::strstr(text, "QWEN35_XS_DM5_HIT")) {
        dm5++;
        return;
    }
    if (std::strstr(text, "QWEN35_XS_SPLIT_HIT") && std::strstr(text, "upq8=1")) {
        g_got.split++;
        return;
    }
    if (std::strstr(text, "QWEN35_UPQ8_HIT")) {
        g_got.upq8++;
        return;
    }
    if (std::strstr(text, "QWEN35_GLUQ8_HIT")) {
        g_got.gluq8++;
        return;
    }
    if (std::strstr(text, "QWEN35_PFADDNORM_HIT")) {
        g_got.addnorm++;
        return;
    }
    if (std::strstr(text, "Q35MOE_PFRES_HIT")) {
        g_got.pfres++;
        return;
    }
    const char * p = std::strstr(text, "qwen35.qshare: graph of ");
    if (p && std::sscanf(p, "qwen35.qshare: graph of %d nodes, %d products quantized their input, %d took the Q8_1 input", &nodes, &a, &b) == 3) {
        g_got.kept   += a;
        g_got.shared += b;
        return;
    }
    if (level != GGML_LOG_LEVEL_DEBUG) {
        std::fputs(text, stderr);
    }
}

// random blocks of a quantized type: random bytes with scales of a sane size
static std::vector<char> random_weight(ggml_type type, size_t nbytes, std::mt19937_64 & rng) {
    std::vector<char> buf(nbytes);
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
            case GGML_TYPE_Q6_K: put(b + bs - 2, 1e-4f*ud(rng)); break;
            case GGML_TYPE_F32:
                for (size_t i = 0; i + sizeof(float) <= bs; i += sizeof(float)) {
                    const float v = 1.0f + 0.2f*(ud(rng) - 1.0f);
                    std::memcpy(buf.data() + b + i, &v, sizeof(v));
                }
                break;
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
    std::vector<std::pair<ggml_tensor *, std::vector<int32_t>>> in_i32;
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
    ggml_tensor * in(const std::vector<int32_t> & data) {
        ggml_tensor * t = ggml_new_tensor_1d(c, GGML_TYPE_I32, data.size());
        ggml_set_input(t);
        in_i32.emplace_back(t, data);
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
    for (auto & [t, data] : g.in_i32) {
        ggml_backend_tensor_set(t, data.data(), 0, data.size()*sizeof(int32_t));
    }
    check(ggml_backend_sched_graph_compute(sched, g.gf) == GGML_STATUS_SUCCESS, "compute");
    std::vector<float> res;
    for (ggml_tensor * t : g.outputs) {
        std::vector<float> v(ggml_nelements(t));
        check(ggml_is_contiguous(t), "output layout");
        ggml_backend_tensor_get(t, v.data(), 0, v.size()*sizeof(float));
        res.insert(res.end(), v.begin(), v.end());
    }
    ggml_backend_sched_free(sched);
    return res;
}

// the values of one case
struct data {
    int64_t n; // tokens
    std::vector<float> x, y; // [N, n]
};

// the entries that are on and the token count
struct expect {
    int64_t n;
    bool on_mmq;  // the products run on MMQ (more than 8 tokens)
    bool q6_mmq;  // a Q6_K product runs on MMQ
    bool gluq8, qshare, pfaddnorm;
    bool up4, up6;
};

// counts of a block input read by products of a list: n_take products that may take a copy (Q4_K / Q5_K), the first one of them first
static counts shared_input(const expect & e, int n_take) {
    counts c;
    if (!e.on_mmq || n_take == 0) {
        return c;
    }
    if (e.qshare) {
        c.kept   = 1;
        c.shared = n_take - 1;
    }
    return c;
}

struct test_case {
    const char * name;
    std::function<void(graph &, const model &, const data &)> build;
    std::function<counts(const expect &)> want;
};

static ggml_tensor * mm(graph & g, const model & m, int w, ggml_tensor * x) {
    return ggml_mul_mat(g.c, m.w[w], x);
}

// a computed tensor with the values of an input, so that the graph input is not the tensor the nodes read
static ggml_tensor * var(graph & g, const std::vector<float> & data, int64_t ne0, int64_t ne1) {
    return ggml_dup(g.c, g.in(data, ne0, ne1));
}

// build_ffn() of qwen35 (LLM_FFN_SILU, LLM_FFN_PAR): up, gate, SwiGLU, down; mark: the mark of the graph code (none with an eval callback)
static ggml_tensor * ffn(graph & g, const model & m, ggml_tensor * cur, int w_down, bool mark, ggml_tensor ** glu_out = nullptr) {
    ggml_tensor * up   = mm(g, m, W_UP, cur);
    ggml_tensor * gate = mm(g, m, W_GATE, cur);
    ggml_tensor * glu  = ggml_swiglu_split(g.c, gate, up);
    if (mark) {
        ggml_q35moe_fuse_mark(glu);
    }
    if (glu_out) {
        *glu_out = glu;
    }
    return mm(g, m, w_down, glu);
}

static ggml_tensor * norm(graph & g, const model & m, ggml_tensor * x) {
    return ggml_mul(g.c, ggml_rms_norm(g.c, x, 1e-6f), m.w[W_NORM]);
}

static const test_case cases[] = {
    { "block norm, joint projection, gate, beta, alpha",
        [](graph & g, const model & m, const data & d) {
            ggml_tensor * x = norm(g, m, var(g, d.x, N, d.n));
            g.out(x);
            g.out(mm(g, m, W_QKV, x));
            g.out(mm(g, m, W_Z, x));
            g.out(mm(g, m, W_BETA, x));
            g.out(mm(g, m, W_ALPHA, x));
        },
        [](const expect & e) { return shared_input(e, 2); } },
    { "block norm of a graph input, q / k / Q6_K v",
        [](graph & g, const model & m, const data & d) {
            ggml_tensor * x = norm(g, m, g.in(d.x, N, d.n));
            g.out(mm(g, m, W_Q, x));
            g.out(mm(g, m, W_K, x));
            g.out(mm(g, m, W_V6, x));
        },
        [](const expect & e) { return shared_input(e, 2); } },
    { "block norm, q / k / Q4_K v",
        [](graph & g, const model & m, const data & d) {
            ggml_tensor * x = norm(g, m, var(g, d.x, N, d.n));
            g.out(mm(g, m, W_Q, x));
            g.out(mm(g, m, W_K, x));
            g.out(mm(g, m, W_V4, x));
        },
        [](const expect & e) { return shared_input(e, 3); } },
    { "block norm and feed-forward",
        [](graph & g, const model & m, const data & d) {
            g.out(ffn(g, m, norm(g, m, var(g, d.x, N, d.n)), W_DOWN6, true));
        },
        [](const expect & e) { counts c = shared_input(e, 2); c.gluq8 = e.gluq8 && e.on_mmq && e.q6_mmq; c.upq8 = e.up6; return c; } },
    { "block norm, a node that is not a product reads it first",
        [](graph & g, const model & m, const data & d) {
            ggml_tensor * x = norm(g, m, var(g, d.x, N, d.n));
            g.out(ggml_sqr(g.c, x));
            g.out(mm(g, m, W_QKV, x));
            g.out(mm(g, m, W_Z, x));
        },
        [](const expect & e) { return shared_input(e, 2); } },
    { "block norm scaled in place between its products",
        [](graph & g, const model & m, const data & d) {
            ggml_tensor * x = norm(g, m, var(g, d.x, N, d.n));
            g.out(mm(g, m, W_QKV, x));
            g.step(ggml_scale_inplace(g.c, x, 0.5f));
            g.out(mm(g, m, W_Z, x));
        },
        [](const expect & e) {
            // the copy is dropped after the scale, the second product keeps its own
            counts c;
            c.kept = 2*(e.on_mmq && e.qshare);
            return c;
        } },
    { "residual add, block norm, feed-forward, residual add, block norm, joint projection and gate",
        [](graph & g, const model & m, const data & d) {
            ggml_tensor * res  = var(g, d.x, N, d.n);
            ggml_tensor * attn = var(g, d.y, N, d.n);
            ggml_tensor * s1 = ggml_add(g.c, attn, res);
            ggml_q35moe_fuse_mark_entry(s1, GGML_KPERF_QWEN35_PFADDNORM);
            ggml_tensor * f  = ffn(g, m, norm(g, m, s1), W_DOWN4, true);
            ggml_tensor * s2 = ggml_add(g.c, f, s1);
            ggml_q35moe_fuse_mark_entry(s2, GGML_KPERF_QWEN35_PFADDNORM);
            ggml_tensor * x2 = norm(g, m, s2);
            g.out(s2);
            g.out(mm(g, m, W_QKV, x2));
            g.out(mm(g, m, W_Z, x2));
        },
        [](const expect & e) {
            counts c = shared_input(e, 2);
            c.kept *= 2; c.shared *= 2;
            c.gluq8   = e.gluq8 && e.on_mmq;
            c.upq8    = e.up4;
            c.addnorm = 2*(e.pfaddnorm && e.on_mmq);
            return c;
        } },
    { "residual add, block norm, products; the add not marked (eval callback)",
        [](graph & g, const model & m, const data & d) {
            ggml_tensor * s = ggml_add(g.c, var(g, d.y, N, d.n), var(g, d.x, N, d.n));
            ggml_tensor * x = norm(g, m, s);
            g.out(s);
            g.out(mm(g, m, W_Q, x));
            g.out(mm(g, m, W_K, x));
        },
        [](const expect & e) { return shared_input(e, 2); } },
    { "residual add, block norm with a second reader",
        [](graph & g, const model & m, const data & d) {
            ggml_tensor * s  = ggml_add(g.c, var(g, d.y, N, d.n), var(g, d.x, N, d.n));
            ggml_q35moe_fuse_mark_entry(s, GGML_KPERF_QWEN35_PFADDNORM);
            ggml_tensor * rn = ggml_rms_norm(g.c, s, 1e-6f);
            ggml_tensor * x  = ggml_mul(g.c, rn, m.w[W_NORM]);
            g.out(x);
            g.out(mm(g, m, W_Q, x));
            g.out(mm(g, m, W_K, x));
            g.out(ggml_sqr(g.c, rn));
        },
        [](const expect & e) { return shared_input(e, 2); } },
    { "residual add, block norm, an add right after the norm",
        [](graph & g, const model & m, const data & d) {
            ggml_tensor * s = ggml_add(g.c, var(g, d.y, N, d.n), var(g, d.x, N, d.n));
            ggml_q35moe_fuse_mark_entry(s, GGML_KPERF_QWEN35_PFADDNORM);
            g.out(s);
            g.out(ggml_add(g.c, norm(g, m, s), s));
        },
        [](const expect &) { return counts(); } },
    { "residual add, block norm, a rope right after the norm",
        [](graph & g, const model & m, const data & d) {
            ggml_tensor * s = ggml_add(g.c, var(g, d.y, N, d.n), var(g, d.x, N, d.n));
            ggml_q35moe_fuse_mark_entry(s, GGML_KPERF_QWEN35_PFADDNORM);
            g.out(s);
            g.out(ggml_rope(g.c, norm(g, m, s), g.in(std::vector<int32_t>{ 7 }), 128, GGML_ROPE_TYPE_NEOX));
        },
        [](const expect &) { return counts(); } },
    { "residual add marked without an entry, block norm, products",
        [](graph & g, const model & m, const data & d) {
            ggml_tensor * s = ggml_add(g.c, var(g, d.y, N, d.n), var(g, d.x, N, d.n));
            ggml_q35moe_fuse_mark(s);
            ggml_tensor * x = norm(g, m, s);
            g.out(s);
            g.out(mm(g, m, W_Q, x));
            g.out(mm(g, m, W_K, x));
        },
        [](const expect & e) { return shared_input(e, 2); } },
    { "residual add marked with qwen35moe.pfres (2048 values), block norm, products",
        [](graph & g, const model & m, const data & d) {
            ggml_tensor * s = ggml_add(g.c, var(g, d.y, N, d.n), var(g, d.x, N, d.n));
            ggml_q35moe_fuse_mark_entry(s, GGML_KPERF_QWEN35MOE_PFRES);
            ggml_tensor * x = norm(g, m, s);
            g.out(s);
            g.out(mm(g, m, W_Q, x));
            g.out(mm(g, m, W_K, x));
        },
        [](const expect & e) { return shared_input(e, 2); } },
    { "feed-forward, Q4_K down",
        [](graph & g, const model & m, const data & d) {
            g.out(ffn(g, m, var(g, d.x, N, d.n), W_DOWN4, true));
        },
        [](const expect & e) { counts c = shared_input(e, 2); c.gluq8 = e.on_mmq; c.upq8 = e.up4; return c; } },
    { "feed-forward, Q6_K down",
        [](graph & g, const model & m, const data & d) {
            g.out(ffn(g, m, var(g, d.x, N, d.n), W_DOWN6, true));
        },
        [](const expect & e) { counts c = shared_input(e, 2); c.gluq8 = e.on_mmq && e.q6_mmq; c.upq8 = e.up6; return c; } },
    { "two feed-forwards in a row",
        [](graph & g, const model & m, const data & d) {
            ggml_tensor * x = var(g, d.x, N, d.n);
            ggml_tensor * y = ggml_add(g.c, ffn(g, m, x, W_DOWN4, true), x);
            g.out(ffn(g, m, y, W_DOWN6, true));
        },
        [](const expect & e) {
            counts c = shared_input(e, 2);
            c.kept *= 2; c.shared *= 2;
            c.gluq8 = e.on_mmq + (e.on_mmq && e.q6_mmq);
            c.upq8 = e.up4 + e.up6;
            return c;
        } },
    { "feed-forward, not marked (eval callback)",
        [](graph & g, const model & m, const data & d) {
            g.out(ffn(g, m, var(g, d.x, N, d.n), W_DOWN4, false));
        },
        [](const expect & e) { return shared_input(e, 2); } },
    { "feed-forward, a second reader of up",
        [](graph & g, const model & m, const data & d) {
            ggml_tensor * glu = nullptr;
            g.out(ffn(g, m, var(g, d.x, N, d.n), W_DOWN4, true, &glu));
            g.out(ggml_sqr(g.c, glu->src[1]));
        },
        [](const expect & e) { counts c = shared_input(e, 2); c.gluq8 = e.gluq8 && e.on_mmq; return c; } },
    { "feed-forward, a second reader of the SwiGLU",
        [](graph & g, const model & m, const data & d) {
            ggml_tensor * glu = nullptr;
            ggml_tensor * o   = ffn(g, m, var(g, d.x, N, d.n), W_DOWN4, true, &glu);
            g.out(o);
            g.out(ggml_sqr(g.c, glu));
        },
        [](const expect & e) { return shared_input(e, 2); } },
    { "feed-forward, the SwiGLU is an output",
        [](graph & g, const model & m, const data & d) {
            ggml_tensor * glu = nullptr;
            ggml_tensor * o   = ffn(g, m, var(g, d.x, N, d.n), W_DOWN4, true, &glu);
            g.out(glu);
            g.out(o);
        },
        [](const expect & e) { return shared_input(e, 2); } },
};

// Compare the hash with both XS scale entries off, Q4_K only and both on.
static void test_scales(const model & m, std::mt19937_64 & rng) {
    const bool q4 = ggml_kperf_on(GGML_KPERF_QWEN35_XS_DM4);
    const bool q5 = ggml_kperf_on(GGML_KPERF_QWEN35_XS_DM5);
    check(ggml_kperf_on(GGML_KPERF_QWEN35_Q6K_MMQ) && ggml_kperf_on(GGML_KPERF_QWEN35_UPQ8), "need both down layouts");
    std::normal_distribution<float> dist(0.0f, 0.25f);
    uint64_t hash = 0xcbf29ce484222325ull;
    int calls = 0;
    for (int n : { 127, 128, 256, 448, 512, 513, 1024 }) {
        std::vector<float> input(N*n);
        for (int i = 0; i < N*n; ++i) {
            input[i] = (i/32) % 97 ? dist(rng) : 0.0f;
        }
        for (int w : { W_GATE, W_QKV, W_DOWN4, W_DOWN6 }) {
            const bool down = w == W_DOWN4 || w == W_DOWN6;
            graph g;
            ggml_tensor * x = var(g, input, N, n);
            g.out(down ? ffn(g, m, x, w, true) : mm(g, m, w, x));
            const int a = dm4, b = dm5, c = dm_up;
            const auto got = run(m, g);
            const int q4_products = down ? 2 + (w == W_DOWN4) : int(w == W_GATE);
            check(dm4 - a == (q4 && n % 128 == 0 ? q4_products : 0) && dm5 - b == int(q5 && n % 128 == 0 && w == W_QKV) &&
                  dm_up - c == int(q4 && n % 128 == 0 && down), "XS scale dispatch");
            check(got.size() == size_t(n)*(down ? N : defs[w].ne[1]), "XS output size");
            for (float v : got) {
                check(std::isfinite(v), "nonfinite XS product");
            }
            const auto * bytes = (const unsigned char *) got.data();
            for (size_t i = 0; i < got.size()*sizeof(float); ++i) {
                hash = (hash ^ bytes[i])*0x100000001b3ull;
            }
            ++calls;
        }
    }
    std::printf("PASS scales calls=%d dm4=%d dm5=%d fused=%d hash=%016llx\n", calls, dm4, dm5, dm_up, (unsigned long long) hash);
}

// Keep one graph alive across each write. Compare with a separate, never packed copy of the same matrix.
static void check_xs_writes(ggml_backend_t be, ggml_qwen35_xs_prepare_fn prepare, bool on, std::mt19937_64 & rng) {
    enum class method { view, async, rows, set_n, fill, clear, copy_n, copy_async, graph_copy, reset };
    for (auto how : { method::view, method::async, method::rows, method::set_n, method::fill, method::clear,
                      method::copy_n, method::copy_async, method::graph_copy, method::reset }) {
        constexpr int rows = 512, n = 128;
        ggml_context * ctx = ggml_init({ 4*ggml_tensor_overhead(), nullptr, true });
        auto * w = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, N, rows);
        const size_t stride = w->nb[1];
        auto * view = ggml_view_2d(ctx, w, N, rows - 1, stride, stride);
        auto * buf = ggml_backend_alloc_ctx_tensors(ctx, be);
        check(buf != nullptr, "packed buffer");
        ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        auto raw = random_weight(w->type, ggml_nbytes(w), rng);
        ggml_backend_tensor_set(w, raw.data(), 0, raw.size());
        graph g;
        auto * ref = ggml_dup_tensor(g.c, w);
        auto * x = ggml_new_tensor_2d(g.c, GGML_TYPE_F32, N, n);
        auto * t = ggml_mul_mat(g.c, w, x);
        auto * u = ggml_mul_mat(g.c, ref, x);
        g.out(t);
        g.out(u);
        auto * other = ggml_backend_alloc_ctx_tensors(g.c, be);
        check(other != nullptr, "reference buffer");
        ggml_backend_tensor_set(ref, raw.data(), 0, raw.size());
        std::vector<float> input(N*n), first(rows*n), got(rows*n), want(rows*n);
        for (auto & v : input) { v = float(int(rng()%257)-128)/256.0f; }
        ggml_backend_tensor_set(x, input.data(), 0, ggml_nbytes(x));
        const ggml_tensor * list[] = { w };
        const size_t bytes = ggml_qwen35_xs_pack_bytes(w);
        check(bytes && prepare(list, 1, bytes - 1) == 0, "short budget");
        const ggml_tensor * invalid[] = { view, ref };
        check(!prepare(invalid, 1, bytes) && !prepare(invalid + 1, 1, bytes), "reject view and ordinary buffer");
        check(prepare(list, 1, bytes) == (on ? bytes : 0) && !prepare(list, 1, bytes), "single publication");
        auto compute = [&]() {
            check(ggml_backend_graph_compute(be, g.gf) == GGML_STATUS_SUCCESS, "compute same graph");
            ggml_backend_tensor_get(t, got.data(), 0, ggml_nbytes(t));
            ggml_backend_tensor_get(u, want.data(), 0, ggml_nbytes(u));
            check(!std::memcmp(got.data(), want.data(), ggml_nbytes(t)), "packed replay mismatch");
        };
        int before = packed;
        compute();
        check(packed - before == int(on), "pre-write hit");
        first = got;
        compute();
        compute();
        const size_t off = 9*stride;
        const uint16_t scales[] = { 0x3000, 0x3200 };
        if (how == method::clear) {
            std::memset(raw.data(), 0x11, raw.size());
        } else if (how == method::fill) {
            std::memset(raw.data() + off, 0x30, 2);
        } else if (how != method::reset) {
            std::memcpy(raw.data() + off, scales, 2);
            if (how == method::rows) { std::memcpy(raw.data() + off + stride, scales + 1, 2); }
        }
        ggml_backend_tensor_set(ref, raw.data(), 0, raw.size());
        switch (how) {
            case method::view:       ggml_backend_tensor_set(view, scales, off - stride, 2); break;
            case method::async:      ggml_backend_tensor_set_async(be, w, scales, off, 2); break;
            case method::rows:       ggml_backend_tensor_set_2d_async(be, view, scales, off - stride, 2, 2, stride, 2); break;
            case method::set_n: {
                const size_t size = 2, start = 0;
                ggml_backend_tensor_set_n(&w, scales, &off, &size, &start, 1);
            } break;
            case method::fill:       ggml_backend_tensor_memset(w, 0x30, off, 2); break;
            case method::clear:      ggml_backend_buffer_clear(buf, 0x11); break;
            case method::copy_n: {
                const ggml_tensor * src = ref;
                ggml_backend_tensor_copy_n(&src, &w, 1);
            } break;
            case method::copy_async: ggml_backend_tensor_copy_async(be, be, ref, w); break;
            case method::graph_copy: {
                graph copy;
                auto * dst = ggml_cpy(copy.c, ref, w);
                check(ggml_backend_view_init(dst) == GGML_STATUS_SUCCESS, "copy view");
                copy.out(dst);
                check(ggml_backend_graph_compute(be, copy.gf) == GGML_STATUS_SUCCESS, "graph copy");
                ggml_backend_synchronize(be);
            } break;
            case method::reset:      ggml_backend_buffer_reset(buf); break;
        }
        ggml_backend_synchronize(be);
        std::vector<char> copy(raw.size());
        ggml_backend_tensor_get(w, copy.data(), 0, copy.size());
        check(raw == copy, "canonical weight readback");
        before = packed;
        compute();
        compute();
        compute();
        check(before == packed && (how == method::reset || got != first), "stale copy or ineffective write");
        ggml_backend_buffer_free(other);
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    }
}

// Compare digests across the original XS loop, no-copy winners, and no-copy plus packed Q4_K.
static void test_xs(const model & m, std::mt19937_64 & rng) {
    const bool on = ggml_kperf_on(GGML_KPERF_QWEN35_XS_PACK);
    const bool roll = ggml_kperf_on(GGML_KPERF_QWEN35_XS_ROLL5);
    const bool vec = ggml_kperf_on(GGML_KPERF_QWEN35_XS_VEC6);
    check(ggml_kperf_on(GGML_KPERF_QWEN35_Q6K_MMQ) && ggml_kperf_on(GGML_KPERF_QWEN35_UPQ8), "need both layouts");
    auto reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(m.be));
    auto prepare = (ggml_qwen35_xs_prepare_fn) ggml_backend_reg_get_proc_address(reg, "ggml_cuda_xs_prepare_group");
    check(prepare != nullptr, "missing pack hook");
    const ggml_tensor * weights[] = { m.w[W_GATE], m.w[W_UP], m.w[W_DOWN4] };
    size_t total = 0;
    std::vector<std::vector<char>> master;
    for (auto * w : weights) {
        total += ggml_qwen35_xs_pack_bytes(w);
        master.emplace_back(ggml_nbytes(w));
        ggml_backend_tensor_get(w, master.back().data(), 0, master.back().size());
    }
    check(total && !prepare(weights, 3, total - 1), "no partial group");
    check(prepare(weights, 3, total) == (on ? total : 0), "group budget");
    for (int i = 0; i < 3; ++i) {
        std::vector<char> copy(master[i].size());
        ggml_backend_tensor_get(weights[i], copy.data(), 0, copy.size());
        check(master[i] == copy, "prepack changed original");
    }
    std::normal_distribution<float> dist(0.0f, 0.25f);
    uint64_t hash = 0xcbf29ce484222325ull;
    int calls = 0;
    for (int n : { 8, 127, 128, 256, 448, 512, 513, 1024 }) {
        std::vector<float> input(N*n);
        for (int i = 0; i < N*n; ++i) { input[i] = (i/32)%97 ? dist(rng) : 0.0f; }
        for (int w : { W_QKV, W_DOWN4, W_DOWN6 }) {
            graph g;
            auto * x = var(g, input, N, n);
            g.out(w == W_QKV ? mm(g, m, w, x) : ffn(g, m, x, w, true));
            const int a = packed, b = packed_up, c = roll5, d = vec6;
            const auto got = run(m, g);
            const bool full = n%128 == 0;
            check(packed-a == (on && full && w != W_QKV ? 2 + int(w == W_DOWN4) : 0) &&
                  packed_up-b == int(on && full && w != W_QKV) && roll5-c == int(roll && full && w == W_QKV) &&
                  vec6-d == int(vec && full && w == W_DOWN6), "winner dispatch");
            check(got.size() == size_t(n)*(w == W_QKV ? m.w[w]->ne[1] : N), "winner length");
            for (float v : got) { check(std::isfinite(v), "nonfinite product"); }
            const auto * bytes = (const unsigned char *) got.data();
            for (size_t i = 0; i < got.size()*sizeof(float); ++i) { hash = (hash ^ bytes[i])*0x100000001b3ull; }
            ++calls;
        }
    }
    const int hits = packed;
    check_xs_writes(m.be, prepare, on, rng);
    std::printf("PASS xs calls=%d packed=%d fused=%d roll5=%d vec6=%d writes=10 hash=%016llx\n", calls, hits, packed_up, roll5, vec6,
                (unsigned long long) hash);
}

int main(int argc, char ** argv) {
    const bool scales = argc == 3 && !std::strcmp(argv[2], "--scales");
    const bool xs = argc == 3 && !std::strcmp(argv[2], "--xs");
    check(argc == 2 || scales || xs, "usage: qwen35-hip-pffuse ABS_LIBDIR [--scales|--xs]");
    setenv("GGML_KPERF_TRACE", xs ? "qwen35.xs_pack,qwen35.xs_roll5,qwen35.xs_vec6" :
            scales ? "qwen35.xs_dm4,qwen35.xs_dm5" : "qwen35.xs_split,qwen35.upq8,qwen35.gluq8,qwen35.qshare,qwen35.pfaddnorm,qwen35moe.pfres", 1);
    const bool gluq8   = ggml_kperf_on(GGML_KPERF_QWEN35_GLUQ8);
    const bool qshare  = ggml_kperf_on(GGML_KPERF_QWEN35_QSHARE);
    const bool addnorm = ggml_kperf_on(GGML_KPERF_QWEN35_PFADDNORM);
    const bool q6kmmq  = ggml_kperf_on(GGML_KPERF_QWEN35_Q6K_MMQ);

    ggml_log_set(log_callback, nullptr);
    ggml_backend_load_all_from_path(argv[1]);
    model m;
    m.cpu = ggml_backend_init_by_name("CPU", nullptr);
    m.be  = ggml_backend_init_by_name("ROCm0", nullptr);
    check(m.be && m.cpu, "backends");

    std::mt19937_64 rng(2560);
    ggml_context * wctx = ggml_init({(N_W + 1)*ggml_tensor_overhead(), nullptr, true});
    for (int j = 0; j < N_W; ++j) {
        m.w[j] = ggml_new_tensor_2d(wctx, defs[j].type, defs[j].ne[0], xs && j == W_QKV ? 8192 : defs[j].ne[1]);
        ggml_set_name(m.w[j], defs[j].name);
    }
    ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors(wctx, m.be);
    check(wbuf != nullptr, "allocation");
    ggml_backend_buffer_set_usage(wbuf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    for (int j = 0; j < N_W; ++j) {
        std::vector<char> bytes = random_weight(defs[j].type, ggml_nbytes(m.w[j]), rng);
        ggml_backend_tensor_set(m.w[j], bytes.data(), 0, bytes.size());
    }

    if (scales || xs) {
        if (xs) { test_xs(m, rng); } else { test_scales(m, rng); }
        ggml_backend_buffer_free(wbuf);
        ggml_free(wctx);
        ggml_backend_free(m.be);
        ggml_backend_free(m.cpu);
        return 0;
    }

    std::normal_distribution<float> nd(0.0f, 1.0f);
    // 8: MMVQ; 100: a partial tile; more than 128: a Q6_K product on hipBLAS with qwen35.q6k_mmq off
    static const int64_t sizes[] = { 512, 9, 16, 64, 100, 128, 192, 385, 448, 576, 8 };
    uint64_t hash    = 0xcbf29ce484222325ull;
    long     n_count = 0;
    for (const int64_t n : sizes) {
        data d;
        d.n = n;
        auto fill = [&](std::vector<float> & v, size_t row) {
            v.resize(row*n);
            for (size_t i = 0; i < v.size(); ++i) {
                // every token has its own size, some values are 0 (a block of 32 zeros quantizes as in the stock kernel)
                const size_t tok = i/row;
                v[i] = (i/32) % 97 == 5 ? 0.0f : (0.2f + 0.1f*(tok % 7))*nd(rng);
            }
        };
        fill(d.x, N);
        fill(d.y, N);
        expect e;
        e.n         = n;
        e.on_mmq    = n > 8;
        e.q6_mmq    = q6kmmq || n <= 128;
        e.gluq8     = gluq8;
        e.up4       = gluq8 && ggml_kperf_on(GGML_KPERF_QWEN35_UPQ8) && ggml_kperf_on(GGML_KPERF_HIP_MMQ_KQUANT_XS) && n % 64 == 0;
        e.up6       = e.up4 && q6kmmq;
        e.qshare    = qshare;
        e.pfaddnorm = addnorm;

        for (const test_case & tc : cases) {
            graph g;
            tc.build(g, m, d);
            g_got = counts();
            const std::vector<float> got = run(m, g);
            uint64_t h = 0xcbf29ce484222325ull;
            for (size_t i = 0; i < got.size()*sizeof(float); ++i) {
                h    = (h    ^ ((const unsigned char *) got.data())[i])*0x100000001b3ull;
                hash = (hash ^ ((const unsigned char *) got.data())[i])*0x100000001b3ull;
            }
            counts want = tc.want(e);
            if (!gluq8) {
                want.gluq8 = 0;
            }
            if (ggml_kperf_on(GGML_KPERF_QWEN35_XS_SPLIT) && (n == 448 || n == 576)) {
                want.split = want.upq8;
            }
            const bool ok = g_got == want;
            std::printf("%4lld tokens, %s: hash %016llx, gluq8 %d upq8 %d split %d kept %d shared %d addnorm %d pfres %d (expected %d %d %d %d %d %d %d)%s\n",
                (long long) n, tc.name, (unsigned long long) h, g_got.gluq8, g_got.upq8, g_got.split, g_got.kept, g_got.shared, g_got.addnorm, g_got.pfres,
                want.gluq8, want.upq8, want.split, want.kept, want.shared, want.addnorm, want.pfres, ok ? "" : " COUNT");
            n_count += !ok;
        }
    }
    std::printf("hash %016llx\n", (unsigned long long) hash);
    check(n_count == 0, "unexpected number of fused kernels");
    std::printf("PASS gluq8 %s, qshare %s, pfaddnorm %s, q6k_mmq %s\n", gluq8 ? "on" : "off", qshare ? "on" : "off", addnorm ? "on" : "off",
        q6kmmq ? "on" : "off");
    ggml_backend_buffer_free(wbuf);
    ggml_free(wctx);
    ggml_backend_free(m.be);
    ggml_backend_free(m.cpu);
    return 0;
}
