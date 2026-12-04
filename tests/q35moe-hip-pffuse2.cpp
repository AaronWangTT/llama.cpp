// Fixture for the prompt entries qwen35moe.pfattnpost and qwen35moe.pfq8_nof32.
// pfattnpost (ggml/src/ggml-cuda/q35moe-pfq8.cuh, matched in q35moe-lfuse.cuh): the Hadamard product of 64 of the attention output, the copy
//   of the gate (a strided view of the joint q / gate product), its sigmoid and the product in one kernel that also writes the Q8_1 copy.
// pfq8_nof32: the gated norm of a delta net block and that gate kernel do not write their F32 output when the product that takes the
//   copy is the only reader, and run that product. Cases where it must be written: the output is a graph output or another node reads it.
// Cases that the matcher of the chain must refuse (the stock nodes run): a node of another backend reads a node of the chain (the graph of
//   the device is then one split of the whole graph), the gate is copied into a tensor that another node reads (CPY in place of CONT).
// Cases with a value that the kernels do not take (the stock nodes run): gate heads that are no multiple of 64, an output weight that
//   is not Q8_0, a row length that is no multiple of 512, an output that overlaps the gate or part of the attention output. For the
//   overlaps the fixture places the tensors itself (ggml_backend_tensor_alloc): ggml-alloc computes this product in place.
// Every case builds its graph with the marks of the graph code of qwen35moe and without them (the stock nodes: fwht_cuda<64>, cpy_scalar,
// the stock norm and gate kernels) and compares all bits of the outputs. The graphs run through the
// scheduler as llama.cpp runs them. Before a graph runs, the memory of all its nodes is filled with NaN, so a node that reads an output
// that was not written gives other bits. With GGML_KPERF_TRACE (the fixture sets it) the backend logs each fused kernel; the fixture checks the
// counts: the expected number with the entries on, none of an entry that is off. The hash of all outputs is the same with any entry off
// ("hash": the cases of the first version of the fixture, "hash2": the later ones).
//   [GGML_KPERF_OFF=qwen35moe.pfattnpost,qwen35moe.pfq8_nof32] q35moe-hip-pffuse2 ABS_LIBDIR
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-kperf.h"
#include "ggml-q35moe-ffn.h"

#include <algorithm>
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
       W_UP_SHEXP, W_GATE_SHEXP, W_DOWN_SHEXP, W_NORM, W_SSM_NORM, W_SSM_OUT_2000, W_ATTN_OUT_2000,
       W_ATTN_OUT_3072, W_ATTN_OUT_4160, W_ATTN_OUT_Q4K, W_ATTN_OUT_Q6K, W_SSM_OUT_Q4K, W_SSM_OUT_Q6K, W_SSM_OUT_3840, N_W };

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
    // weights of the later cases, made from a second random stream; 2000 rows: MMQ takes its row fallback
    { "blk.5.ssm_out.weight",           GGML_TYPE_Q8_0, { 4096, 2000,  1     } },
    { "blk.23.attn_output.weight",      GGML_TYPE_Q8_0, { 4096, 2000,  1     } },
    // output weights that the kernels do not take: other row lengths, other types
    { "blk.7.attn_output.weight",       GGML_TYPE_Q8_0, { 3072, N,     1     } },
    { "blk.11.attn_output.weight",      GGML_TYPE_Q8_0, { 4160, N,     1     } },
    { "blk.15.attn_output.weight",      GGML_TYPE_Q4_K, { 4096, N,     1     } },
    { "blk.19.attn_output.weight",      GGML_TYPE_Q6_K, { 4096, N,     1     } },
    { "blk.1.ssm_out.weight",           GGML_TYPE_Q4_K, { 4096, N,     1     } },
    { "blk.2.ssm_out.weight",           GGML_TYPE_Q6_K, { 4096, N,     1     } },
    { "blk.4.ssm_out.weight",           GGML_TYPE_Q8_0, { 3840, N,     1     } },
};

static void check(bool ok, const char * what) {
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", what); std::exit(1); }
}

// counts of the log lines of the backend since the last reset
static int g_made  = 0; // producers that wrote a Q8_1 copy
static int g_taken = 0; // products that took one
static int g_post  = 0; // pfattnpost kernels
static int g_nof32 = 0; // producers that wrote no F32 output

static void log_callback(ggml_log_level level, const char * text, void *) {
    int nodes = 0, made = 0, taken = 0;
    const char * p = std::strstr(text, "qwen35moe.pfq8: graph of ");
    if (p && std::sscanf(p, "qwen35moe.pfq8: graph of %d nodes, %d producers wrote a Q8_1 copy, %d products took one", &nodes, &made, &taken) == 3) {
        g_made  += made;
        g_taken += taken;
        return;
    }
    g_post  += std::strstr(text, "Q35MOE_PFATTNPOST_HIT") != nullptr;
    g_nof32 += std::strstr(text, "Q35MOE_PFQ8_NOF32_HIT") != nullptr;
    if (std::strstr(text, "_HIT") == nullptr && level != GGML_LOG_LEVEL_DEBUG) {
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
            case GGML_TYPE_Q6_K: put(b + bs - 2, 1e-5f*ud(rng)); break;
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
    std::vector<ggml_tensor *> on_cpu;                       // nodes that the scheduler gives to the CPU backend
    std::vector<std::pair<ggml_tensor *, size_t>> placed;    // tensors at byte offsets of a buffer of the fixture
    size_t placed_size = 0;

    graph() {
        c  = ggml_init({512*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true});
        gf = ggml_new_graph(c);
    }
    ~graph() { ggml_free(c); }

    // the first ne0*ne1 values of data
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
    // a node whose value is read back and that runs on the CPU backend: its sources then have a reader in another split
    void out_cpu(ggml_tensor * t) {
        on_cpu.push_back(t);
        out(t);
    }
    // t gets the bytes from offs of the buffer that run() makes for the placed tensors
    void place(ggml_tensor * t, size_t offs) {
        placed.emplace_back(t, offs);
        placed_size = std::max(placed_size, offs + ggml_nbytes(t));
    }
};

static std::vector<float> run(const model & m, graph & g) {
    ggml_backend_t backends[2] = { m.be, m.cpu };
    ggml_backend_sched_t sched = ggml_backend_sched_new(backends, nullptr, 2, 1024, false, true);
    check(sched != nullptr, "scheduler");
    for (ggml_tensor * t : g.on_cpu) {
        ggml_backend_sched_set_tensor_backend(sched, t, m.cpu);
    }
    ggml_backend_buffer_t pbuf = nullptr;
    if (!g.placed.empty()) {
        // room for the padding that the buffer type adds to a tensor
        pbuf = ggml_backend_alloc_buffer(m.be, g.placed_size + (1 << 20));
        check(pbuf != nullptr, "buffer of the placed tensors");
        for (auto & [t, offs] : g.placed) {
            check(ggml_backend_tensor_alloc(pbuf, t, (char *) ggml_backend_buffer_get_base(pbuf) + offs) == GGML_STATUS_SUCCESS, "placed tensor");
        }
    }
    check(ggml_backend_sched_alloc_graph(sched, g.gf), "alloc");
    for (auto & [t, offs] : g.placed) {
        check(t->data == (char *) ggml_backend_buffer_get_base(pbuf) + offs, "a placed tensor moved");
    }
    // no node may read values that an earlier graph left in the compute buffer
    for (int i = 0; i < ggml_graph_n_nodes(g.gf); ++i) {
        ggml_tensor * t = ggml_graph_node(g.gf, i);
        if (t->view_src == nullptr && t->data != nullptr && t->buffer != nullptr) {
            ggml_backend_tensor_memset(t, 0xff, 0, ggml_nbytes(t));
        }
    }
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
    if (pbuf != nullptr) {
        ggml_backend_buffer_free(pbuf);
    }
    return res;
}

// the values of one case
struct data {
    int64_t n; // tokens
    std::vector<float> x, y, z; // [N, n], [4096, n] for the attention and delta net inputs
    std::vector<float> q;       // [8192, n]: the joint q / gate product
    std::vector<float> q2;      // [8320, n]: the same for 4160 values per token, from the second random stream
    std::vector<float> rot;     // [64, 64]: the Hadamard matrix of the value rotation
};

// A case builds its graph twice: with the marks of the graph code (the fused kernels may run) and without them (the stock nodes).
// All outputs must have the same bits. The counts are for the marked graph with all entries on, from 64 tokens.
struct test_case {
    const char * name;
    int          post;  // pfattnpost kernels
    int          nof32; // producers without an F32 output
    int          made;  // Q8_1 copies, taken = the products that took one (every copy is taken but by a product with the row fallback of MMQ)
    int          taken;
    std::function<void(graph &, const model &, const data &, bool)> build;
    bool         hash2 = false; // in the second hash, so that the first one stays the hash of the first version of the fixture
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

// nodes of attn_end() and what a case changes in it
struct attn_parts {
    int64_t       ncols    = 4096;    // values per token of the attention output
    const std::vector<float> * q = nullptr; // values of the joint product, d.q if not set
    ggml_tensor * gate_dst = nullptr; // the gate is copied into this tensor (CPY) and not made contiguous in a new one (CONT)
    ggml_tensor * qfull = nullptr;    // the joint q / gate product
    ggml_tensor * attn  = nullptr;    // the attention output before the rotation
    ggml_tensor * had   = nullptr;    // the rotated attention output
    ggml_tensor * val   = nullptr;    // its view with the shape of the gate
    ggml_tensor * gate  = nullptr;    // the copy of the gate
    ggml_tensor * sig   = nullptr;    // its sigmoid
};

// the end of an attention block as build_layer_attn() and build_attn() make it: the rotation back of the attention output, the gate
// view of the joint q / gate product made contiguous, sigmoid, product; head: values per head of the gate view, mark: the mark of the graph code
static ggml_tensor * attn_end(graph & g, const data & d, const int64_t head, const bool mark, attn_parts * parts = nullptr) {
    ggml_context * c = g.c;
    attn_parts p0;
    attn_parts & p = parts ? *parts : p0;
    const int64_t nc     = p.ncols;
    const int64_t n_head = nc/head;
    check(n_head*head == nc && nc % 64 == 0, "gate heads");
    ggml_tensor * qfull = var(g, p.q ? *p.q : d.q, 2*nc, d.n);
    ggml_tensor * attn  = var(g, nc <= 4096 ? d.y : d.q, nc, d.n);
    g.step(qfull);
    ggml_tensor * gate = ggml_view_3d(c, qfull, head, n_head, d.n, 2*head*sizeof(float), 2*nc*sizeof(float), head*sizeof(float));
    gate = p.gate_dst ? ggml_cpy(c, gate, p.gate_dst) : ggml_cont_2d(c, gate, nc, d.n);
    // llama_mul_mat_hadamard()
    ggml_tensor * had = ggml_mul_mat(c, g.in(d.rot, 64, 64), ggml_reshape_2d(c, attn, 64, nc*d.n/64));
    ggml_mul_mat_set_hint(had, GGML_HINT_SRC0_IS_HADAMARD);
    ggml_tensor * val = ggml_reshape_4d(c, had, nc, d.n, 1, 1);
    ggml_tensor * sig = ggml_sigmoid(c, gate);
    ggml_tensor * cur = ggml_mul(c, val, sig);
    if (mark) {
        ggml_q35moe_fuse_mark_entry(cur, GGML_KPERF_QWEN35MOE_PFATTNPOST);
    }
    p.qfull = qfull;
    p.attn  = attn;
    p.had   = had;
    p.val   = val;
    p.gate  = gate;
    p.sig   = sig;
    return cur;
}

// attn_end() with its tensors at offsets of one buffer: the joint product at 0 (the bytes of two attention outputs), the attention output
// before the rotation behind it, the gated output mul_rows rows of 64 values behind the start of the joint product (at_attn false) or of the attention output
static ggml_tensor * attn_end_placed(graph & g, const data & d, const bool mark, const bool at_attn, const int mul_rows) {
    attn_parts p;
    ggml_tensor * o = attn_end(g, d, 256, mark, &p);
    const size_t  r = ggml_nbytes(o);
    g.place(p.qfull, 0);
    g.place(p.attn, 2*r);
    g.place(o, (at_attn ? 2*r : 0) + mul_rows*64*sizeof(float));
    return o;
}

// the gated norm of a delta net block and its reshape for the output product; the delta net output and z are computed before the chain, as in the model
static ggml_tensor * gnorm(graph & g, const model & m, const data & d, const bool mark, ggml_tensor ** norm_out = nullptr, const int64_t n_heads = 32) {
    ggml_tensor * xv = var(g, d.y, 128*n_heads, d.n);
    ggml_tensor * zv = var(g, d.z, 128*n_heads, d.n);
    g.step(xv);
    g.step(zv);
    ggml_tensor * x = ggml_reshape_4d(g.c, xv, 128, n_heads, d.n, 1);
    ggml_tensor * z = ggml_reshape_4d(g.c, zv, 128, n_heads, d.n, 1);
    ggml_tensor * o = ggml_mul(g.c, ggml_mul(g.c, ggml_rms_norm(g.c, x, 1e-6f), m.w[W_SSM_NORM]), ggml_silu(g.c, z));
    if (mark) {
        ggml_q35moe_fuse_mark(o);
    }
    if (norm_out) {
        *norm_out = o;
    }
    return ggml_reshape_2d(g.c, o, 128*n_heads, d.n);
}

static const test_case cases[] = {
    { "attention end", 1, 1, 1, 1, [](graph & g, const model & m, const data & d, bool mark) {
        g.out(mm(g, m, W_ATTN_OUT, attn_end(g, d, 256, mark)));
    } },
    { "attention end, gate view of 32 heads of 128", 1, 1, 1, 1, [](graph & g, const model & m, const data & d, bool mark) {
        g.out(mm(g, m, W_ATTN_OUT, attn_end(g, d, 128, mark)));
    } },
    { "attention end, the gated output is a graph output", 1, 0, 1, 1, [](graph & g, const model & m, const data & d, bool mark) {
        ggml_tensor * o = attn_end(g, d, 256, mark);
        g.out(o);
        g.out(mm(g, m, W_ATTN_OUT, o));
    } },
    { "attention end, a second node reads the gated output after the product", 1, 0, 1, 1, [](graph & g, const model & m, const data & d, bool mark) {
        ggml_tensor * o = attn_end(g, d, 256, mark);
        g.out(mm(g, m, W_ATTN_OUT, o));
        g.out(ggml_sqr(g.c, o));
    } },
    { "attention end, the rotated attention output is a graph output", 0, 0, 1, 1, [](graph & g, const model & m, const data & d, bool mark) {
        attn_parts p;
        ggml_tensor * o = attn_end(g, d, 256, mark, &p);
        g.out(mm(g, m, W_ATTN_OUT, o));
        g.out(p.had);
    } },
    { "attention end without a product that takes the copy", 0, 0, 0, 0, [](graph & g, const model &, const data & d, bool mark) {
        g.out(ggml_sqr(g.c, attn_end(g, d, 256, mark)));
    } },
    { "gated norm of a delta net block", 0, 1, 1, 1, [](graph & g, const model & m, const data & d, bool mark) {
        g.out(mm(g, m, W_SSM_OUT, gnorm(g, m, d, mark)));
    } },
    { "gated norm, its output is a graph output", 0, 0, 1, 1, [](graph & g, const model & m, const data & d, bool mark) {
        ggml_tensor * o = nullptr;
        ggml_tensor * r = gnorm(g, m, d, mark, &o);
        g.out(o);
        g.out(mm(g, m, W_SSM_OUT, r));
    } },
    { "gated norm, a second node reads its output after the product", 0, 0, 1, 1, [](graph & g, const model & m, const data & d, bool mark) {
        ggml_tensor * o = nullptr;
        ggml_tensor * r = gnorm(g, m, d, mark, &o);
        g.out(mm(g, m, W_SSM_OUT, r));
        g.out(ggml_sqr(g.c, o));
    } },
    // no fusion of the backend starts at a product that takes the copy, also not one with the MUL after it
    { "gated norm, a MUL follows the product", 0, 1, 1, 1, [](graph & g, const model & m, const data & d, bool mark) {
        g.out(ggml_mul(g.c, mm(g, m, W_SSM_OUT, gnorm(g, m, d, mark)), g.in(d.x, N, d.n)));
    } },
    { "gated norm, a second product reads the reshaped output", 0, 0, 1, 2, [](graph & g, const model & m, const data & d, bool mark) {
        ggml_tensor * r = gnorm(g, m, d, mark);
        g.out(mm(g, m, W_SSM_OUT, r));
        g.out(mm(g, m, W_ATTN_OUT, r));
    } },
    { "a delta net block and an attention block end, then the feed-forward and the next norm", 1, 2, 4, 6, [](graph & g, const model & m, const data & d, bool mark) {
        ggml_tensor * res = var(g, d.x, N, d.n);
        ggml_tensor * a   = ggml_add(g.c, mm(g, m, W_SSM_OUT, gnorm(g, m, d, mark)), res);
        ggml_tensor * b   = ggml_add(g.c, mm(g, m, W_ATTN_OUT, attn_end(g, d, 256, mark)), a);
        ggml_tensor * x   = norm(g, m, b);
        ggml_tensor * out = ffn(g, m, x, b, true, mark);
        ggml_tensor * x2  = norm(g, m, out);
        g.out(out);
        g.out(mm(g, m, W_QKV, x2));
        g.out(mm(g, m, W_GATE, x2));
    } },
    // The matcher of the chain counts the readers of the whole graph. The CPU node is in a later split: without the stock nodes it reads
    // memory that no kernel wrote. With a reader of the sigmoid the stock gate kernel does not run either (no copy).
    { "attention end, a node on the CPU reads the sigmoid of the gate", 0, 0, 0, 0, [](graph & g, const model & m, const data & d, bool mark) {
        attn_parts p;
        g.out(mm(g, m, W_ATTN_OUT, attn_end(g, d, 256, mark, &p)));
        g.out_cpu(ggml_sqr(g.c, p.sig));
    }, true },
    { "attention end, a node on the CPU reads the copy of the gate", 0, 0, 1, 1, [](graph & g, const model & m, const data & d, bool mark) {
        attn_parts p;
        g.out(mm(g, m, W_ATTN_OUT, attn_end(g, d, 256, mark, &p)));
        g.out_cpu(ggml_sqr(g.c, p.gate));
    }, true },
    { "attention end, a node on the CPU reads the rotated attention output", 0, 0, 1, 1, [](graph & g, const model & m, const data & d, bool mark) {
        attn_parts p;
        g.out(mm(g, m, W_ATTN_OUT, attn_end(g, d, 256, mark, &p)));
        g.out_cpu(ggml_sqr(g.c, p.val));
    }, true },
    // a CPY writes the gate into its second source: the node after the chain must read the gate there
    { "attention end, the gate is copied into a tensor that a later node reads", 0, 0, 1, 1, [](graph & g, const model & m, const data & d, bool mark) {
        attn_parts p;
        p.gate_dst = var(g, d.z, 4096, d.n);
        g.step(p.gate_dst);
        g.out(mm(g, m, W_ATTN_OUT, attn_end(g, d, 256, mark, &p)));
        g.out(ggml_sqr(g.c, p.gate_dst));
    }, true },
    // ggml_cuda_mul_mat_q() gives a Q8_0 weight Q8_1 activations whatever the node asks for: the guard asks the same function
    { "gated norm, the product asks for Q4 activations", 0, 1, 1, 1, [](graph & g, const model & m, const data & d, bool mark) {
        ggml_tensor * prod = mm(g, m, W_SSM_OUT, gnorm(g, m, d, mark));
        check(ggml_prec_set_src(prod, GGML_PREC_Q4, 1), "precision");
        g.out(prod);
    }, true },
    { "attention end, the product asks for Q8 activations", 1, 1, 1, 1, [](graph & g, const model & m, const data & d, bool mark) {
        ggml_tensor * prod = mm(g, m, W_ATTN_OUT, attn_end(g, d, 256, mark));
        check(ggml_prec_set_src(prod, GGML_PREC_Q8, 1), "precision");
        g.out(prod);
    }, true },
    // 2000 rows are no multiple of 128: ggml_cuda_mul_mat_q() takes its row fallback and not the copy, so the guard keeps the F32 output
    { "gated norm, an output weight of 2000 rows", 0, 0, 1, 0, [](graph & g, const model & m, const data & d, bool mark) {
        g.out(mm(g, m, W_SSM_OUT_2000, gnorm(g, m, d, mark)));
    }, true },
    { "attention end, an output weight of 2000 rows", 1, 0, 1, 0, [](graph & g, const model & m, const data & d, bool mark) {
        g.out(mm(g, m, W_ATTN_OUT_2000, attn_end(g, d, 256, mark)));
    }, true },
    { "two attention ends", 2, 2, 2, 2, [](graph & g, const model & m, const data & d, bool mark) {
        g.out(mm(g, m, W_ATTN_OUT, attn_end(g, d, 256, mark)));
        g.out(mm(g, m, W_ATTN_OUT, attn_end(g, d, 128, mark)));
    }, true },
    // 3072 values per token: gate heads of 192 = 3*64 are taken, gate heads of 96 are not (a row of 64 would cross two heads); the stock
    // gate kernel then writes the copy
    { "attention end, 3072 values, 16 gate heads of 192", 1, 1, 1, 1, [](graph & g, const model & m, const data & d, bool mark) {
        attn_parts p;
        p.ncols = 3072;
        g.out(mm(g, m, W_ATTN_OUT_3072, attn_end(g, d, 192, mark, &p)));
    }, true },
    { "attention end, 3072 values, 32 gate heads of 96", 0, 0, 1, 1, [](graph & g, const model & m, const data & d, bool mark) {
        attn_parts p;
        p.ncols = 3072;
        g.out(mm(g, m, W_ATTN_OUT_3072, attn_end(g, d, 96, mark, &p)));
    }, true },
    // 4160 values per token are no multiple of 512: no kernel writes a copy
    { "attention end, 4160 values, 13 gate heads of 320", 0, 0, 0, 0, [](graph & g, const model & m, const data & d, bool mark) {
        attn_parts p;
        p.ncols = 4160;
        p.q     = &d.q2;
        g.out(mm(g, m, W_ATTN_OUT_4160, attn_end(g, d, 320, mark, &p)));
    }, true },
    { "gated norm, 30 heads of 128 (3840 values)", 0, 0, 0, 0, [](graph & g, const model & m, const data & d, bool mark) {
        g.out(mm(g, m, W_SSM_OUT_3840, gnorm(g, m, d, mark, nullptr, 30)));
    }, true },
    // an output weight that is not Q8_0 (a Q4_K_M file): no copy
    { "attention end, the output weight is Q4_K", 0, 0, 0, 0, [](graph & g, const model & m, const data & d, bool mark) {
        g.out(mm(g, m, W_ATTN_OUT_Q4K, attn_end(g, d, 256, mark)));
    }, true },
    { "attention end, the output weight is Q6_K", 0, 0, 0, 0, [](graph & g, const model & m, const data & d, bool mark) {
        g.out(mm(g, m, W_ATTN_OUT_Q6K, attn_end(g, d, 256, mark)));
    }, true },
    { "gated norm, the output weight is Q4_K", 0, 0, 0, 0, [](graph & g, const model & m, const data & d, bool mark) {
        g.out(mm(g, m, W_SSM_OUT_Q4K, gnorm(g, m, d, mark)));
    }, true },
    { "gated norm, the output weight is Q6_K", 0, 0, 0, 0, [](graph & g, const model & m, const data & d, bool mark) {
        g.out(mm(g, m, W_SSM_OUT_Q6K, gnorm(g, m, d, mark)));
    }, true },
    // The gated output at the address of the attention output before the rotation: a warp reads its row before it writes it, the kernel runs.
    // One row of 64 values further, or in the memory of the joint product that holds the gate: the stock nodes run, the stock gate kernel writes the copy.
    { "attention end, the output has the memory of the attention output", 1, 1, 1, 1, [](graph & g, const model & m, const data & d, bool mark) {
        g.out(mm(g, m, W_ATTN_OUT, attn_end_placed(g, d, mark, true, 0)));
    }, true },
    { "attention end, the output overlaps the attention output from its second row", 0, 0, 1, 1, [](graph & g, const model & m, const data & d, bool mark) {
        g.out(mm(g, m, W_ATTN_OUT, attn_end_placed(g, d, mark, true, 1)));
    }, true },
    { "attention end, the output overlaps the gate", 0, 0, 1, 1, [](graph & g, const model & m, const data & d, bool mark) {
        g.out(mm(g, m, W_ATTN_OUT, attn_end_placed(g, d, mark, false, 0)));
    }, true },
};

int main(int argc, char ** argv) {
    check(argc == 2, "usage: q35moe-hip-pffuse2 ABS_LIBDIR");
    setenv("GGML_KPERF_TRACE", "qwen35moe.pfq8,qwen35moe.pfattnpost,qwen35moe.pfq8_nof32", 1);
    const bool pfq8  = ggml_kperf_on(GGML_KPERF_QWEN35MOE_PFQ8);
    const bool post  = ggml_kperf_on(GGML_KPERF_QWEN35MOE_PFATTNPOST);
    const bool nof32 = ggml_kperf_on(GGML_KPERF_QWEN35MOE_PFQ8_NOF32);

    ggml_log_set(log_callback, nullptr);
    ggml_backend_load_all_from_path(argv[1]);
    model m;
    m.cpu = ggml_backend_init_by_name("CPU", nullptr);
    m.be  = ggml_backend_init_by_name("ROCm0", nullptr);
    check(m.be && m.cpu, "backends");

    std::mt19937_64 rng(8192);
    std::mt19937_64 rng2(4160); // for what later versions of the fixture added: the values of the first stream do not change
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
        std::vector<char> bytes = random_weight(defs[j].type, ggml_nbytes(m.w[j]), j < W_SSM_OUT_2000 ? rng : rng2, j == W_GATE_INP_SHEXP ? 0.1f : 0.05f);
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
    // 1024: a production ubatch; 64 / 63: the fewest tokens of the entries and one fewer; the others do not fill the last blocks
    static const int64_t sizes[] = { 300, 1024, 65, 64, 63, 16 };
    uint64_t hash    = 0xcbf29ce484222325ull;
    uint64_t hash2   = 0xcbf29ce484222325ull;
    long     n_count = 0;
    long     n_diff  = 0;
    for (const int64_t n : sizes) {
        data d;
        d.n = n;
        auto fill = [&](std::vector<float> & v, size_t count, size_t row, float size) {
            v.resize(count);
            for (size_t i = 0; i < count; ++i) {
                // every token has its own size, some values are 0 (a block of 32 zeros quantizes as in the stock kernel)
                const size_t tok = i/row;
                v[i] = (i/32) % 97 == 5 ? 0.0f : size*(0.2f + 0.1f*(tok % 7))*nd(rng);
            }
        };
        fill(d.x, N*n, N, 1.0f);
        fill(d.y, 4096*n, 4096, 1.0f);
        fill(d.z, 4096*n, 4096, 1.0f);
        fill(d.q, 8192*n, 8192, 4.0f);
        d.q2.resize(8320*n);
        for (float & v : d.q2) {
            v = 4.0f*0.3f*std::normal_distribution<float>(0.0f, 1.0f)(rng2);
        }
        d.rot.resize(64*64);
        for (int i = 0; i < 64; ++i) {
            for (int j = 0; j < 64; ++j) {
                d.rot[i*64 + j] = (__builtin_popcount(i & j) & 1 ? -1.0f : 1.0f) / 8.0f;
            }
        }

        for (const test_case & tc : cases) {
            std::vector<float> res[2];
            int counts[4] = {};
            for (const bool mark : { false, true }) {
                graph g;
                tc.build(g, m, d, mark);
                g_made = g_taken = g_post = g_nof32 = 0;
                res[mark] = run(m, g);
                if (mark) {
                    counts[0] = g_post; counts[1] = g_nof32; counts[2] = g_made; counts[3] = g_taken;
                } else {
                    // without the marks no kernel of the two entries may run
                    n_count += g_post != 0 || g_nof32 != 0;
                }
            }
            long diff = res[0].size() == res[1].size() ? 0 : 1;
            for (size_t i = 0; i < res[0].size() && i < res[1].size(); ++i) {
                diff += std::memcmp(&res[0][i], &res[1][i], sizeof(float)) != 0;
            }
            uint64_t h = 0xcbf29ce484222325ull;
            uint64_t & total = tc.hash2 ? hash2 : hash;
            for (size_t i = 0; i < res[1].size()*sizeof(float); ++i) {
                h     = (h     ^ ((const unsigned char *) res[1].data())[i])*0x100000001b3ull;
                total = (total ^ ((const unsigned char *) res[1].data())[i])*0x100000001b3ull;
            }
            const bool big     = n >= 64;
            const int  e_post  = pfq8 && post && big ? tc.post : 0;
            // the gate kernel without an F32 output is the kernel of pfattnpost: in a case with such producers every pfattnpost kernel is one
            const int  e_nof32 = pfq8 && nof32 && big ? tc.nof32 - (!post && tc.nof32 > 0 ? tc.post : 0) : 0;
            const int  e_made  = pfq8 && big ? tc.made  : 0;
            const int  e_taken = pfq8 && big ? tc.taken : 0;
            const bool ok = counts[0] == e_post && counts[1] == e_nof32 && counts[2] == e_made && counts[3] == e_taken;
            std::printf("%4lld tokens, %s: %ld/%zu values differ from the stock nodes, hash %016llx, pfattnpost %d nof32 %d copies %d taken %d (expected %d %d %d %d)%s\n",
                (long long) n, tc.name, diff, res[0].size(), (unsigned long long) h, counts[0], counts[1], counts[2], counts[3],
                e_post, e_nof32, e_made, e_taken, ok ? "" : " COUNT");
            n_count += !ok;
            n_diff  += diff != 0;
        }
    }
    std::printf("hash %016llx\n", (unsigned long long) hash);
    std::printf("hash2 %016llx\n", (unsigned long long) hash2);
    check(n_diff == 0, "outputs differ from the stock nodes");
    check(n_count == 0, "unexpected number of fused kernels, copies or products that took one");
    std::printf("PASS pfq8 %s, pfattnpost %s, pfq8_nof32 %s\n", pfq8 ? "on" : "off", post ? "on" : "off", nof32 ? "on" : "off");
    ggml_backend_buffer_free(wbuf);
    ggml_free(wctx);
    ggml_backend_free(m.be);
    ggml_backend_free(m.cpu);
    return 0;
}
