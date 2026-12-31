// Fixture for qwen35moe.actq8 (ggml/src/ggml-cuda/q35moe-pfq8.cuh, q35moe-exptail.cuh): in a prompt ubatch the add and norm kernel of qwen35moe.pfres also writes the Q8_1 blocks with sums of every token, and the gate and up products of the routed experts read the blocks of the token of a column, so no scatter quantize runs.
// Every case builds the nodes of a block from the residual add to the down product of the routed experts, and a reference graph.
// In the reference the routed experts read a copy of the norm output (another tensor with the same values), so their products quantize it with the scatter kernel.
// The outputs (the sum, the norm, the shared expert products and the down product) must have the same bits.
// The reference runs q35moe_pfq8_norm and the scatter kernel, the fused graph runs q35moe_actq8_norm, which repeats the statements of q35moe_pfq8_norm: a change of one kernel that is not made in the other fails here.
// Cases in which the norm kernel must not write the blocks: the norm output is changed in place before the products (a node between the norm and the first product writes its memory), the add is not marked.
// Cases in which a product must not take the blocks: up reads another tensor, weights with blocks without sums (Q6_K).
// Case "another add and norm between gate and up": the blocks of the tokens are replaced after the gate product kept the column lists of qwen35moe.qshare without a Q8_1 copy. The up product takes the lists and must fill the copy with the scatter kernel first (ggml_cuda_qshare::q8_empty in mmq.cu); the model graph does not reach this.
// Token 3 of every case is all zero: the scale of its blocks is not finite in the stock kernel.
// The fixture sets GGML_KPERF_TRACE and counts the Q35MOE_ACTQ8_HIT lines of the norm kernel and of the products: the expected numbers with the entries on, none in the reference graphs.
// The entry acts only with qwen35moe.exptail on: with it off the fixture expects no line. It also reads the line of qwen35moe.qshare for the products that took a kept copy.
// "hash" covers the results of the first five cases and "hash2" the ones of the case with two norms; each must be the same with the entry on and off, and with qwen35moe.upq8, qshare, idshare, mmids or pfq8 off.
//   [GGML_KPERF_OFF=qwen35moe.actq8] q35moe-hip-actq8 ABS_LIBDIR [--qwen4] [N_TOKENS...]
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-kperf.h"
#include "ggml-q35moe-ffn.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <utility>
#include <vector>

constexpr int N      = 2048;
constexpr int N_FF   = 512;
constexpr int N_EXP  = 256;
constexpr int N_USED = 8;

static void check(bool ok, const char * what) {
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", what); std::exit(1); }
}

// counts of the log lines of the backend since the last reset
static int g_norm = 0;
static int g_prod = 0;
static int g_took = 0; // products that took the kept copy or lists of qwen35moe.qshare

static int g_q6 = 0;
static int g_plane = 0, g_plane_scaled = 0, g_restore = 0;
static int g_adjacent = 0;
static int g_rows[3] = {}; // gate, up, compact down
static int64_t g_cols = 0;

static void log_callback(ggml_log_level level, const char * text, void *) {
    if (const char * p = std::strstr(text, "QWEN4_MOE_ROWS_HIT ")) {
        int role, bits, cols;
        check(std::sscanf(p, "QWEN4_MOE_ROWS_HIT role=%d bits=%d cols=%d", &role, &bits, &cols) == 3 &&
                role >= 0 && role < 3 && (bits == 4 || bits == 5) && cols == g_cols, "row panel dispatch");
        if (role == 0 && g_rows[0] && !ggml_kperf_on(GGML_KPERF_QWEN35MOE_UPQ8)) {
            role = 1; // Up also writes F32 when UPQ8 is off.
        }
        check(!g_rows[role], "duplicate row panel");
        g_rows[role] = bits;
        return;
    }
    if (std::strstr(text, "QWEN4_MOE_ADJACENT_HIT ")) {
        ++g_adjacent;
        return;
    }
    if (std::strstr(text, "QWEN4_Q6_RESIDENT_HIT ")) {
        ++g_plane;
        g_plane_scaled += std::strstr(text, "path=scaled ") != nullptr;
        return;
    }
    if (std::strstr(text, "QWEN4_Q6_UNPACK ")) {
        ++g_restore;
        return;
    }
    if (std::strstr(text, "QWEN4_DOWN_Q6_HIT ")) {
        ++g_q6;
        return;
    }
    if (std::strstr(text, "Q35MOE_ACTQ8_HIT norm")) {
        g_norm++;
        return;
    }
    if (std::strstr(text, "Q35MOE_ACTQ8_HIT product")) {
        g_prod++;
        return;
    }
    if (std::strstr(text, "qwen35moe.actq8: graph of")) {
        return;
    }
    if (const char * p = std::strstr(text, "qwen35moe.qshare: graph of")) {
        int nodes = 0, kept = 0, took = 0;
        if (std::sscanf(p, "qwen35moe.qshare: graph of %d nodes, %d products quantized their input, %d took", &nodes, &kept, &took) == 3) {
            g_took += took;
        }
        return;
    }
    if (level != GGML_LOG_LEVEL_DEBUG) {
        std::fputs(text, stderr);
    }
}

// random blocks of a quantized type: random bytes with scales of a sane size; F32: small values
static std::vector<char> random_weight(ggml_type type, size_t nbytes, std::mt19937_64 & rng) {
    std::vector<char> buf(nbytes);
    if (type == GGML_TYPE_F32) {
        std::normal_distribution<float> nd(0.0f, 0.05f);
        for (size_t i = 0; i + sizeof(float) <= nbytes; i += sizeof(float)) {
            const float v = 1.0f + nd(rng);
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
            case GGML_TYPE_Q6_K: put(b + bs - 2, 2e-5f*ud(rng)); break;
            default: check(false, "weight type");
        }
    }
    return buf;
}

// the weights of one feed-forward: the norm row, the shared expert and the routed experts
struct weights {
    ggml_type     type_gate;
    ggml_type     type_up;
    ggml_type     type_down;
    ggml_tensor * norm;
    ggml_tensor * up_shexp;
    ggml_tensor * gate_shexp;
    ggml_tensor * up;
    ggml_tensor * gate;
    ggml_tensor * down;
    ggml_tensor * other; // experts with 128 rows: not a tensor of qwen35moe.exptail
};

struct model {
    ggml_backend_t be;
    ggml_backend_t cpu;
};

// a graph with its inputs and outputs
struct graph {
    ggml_context * c;
    ggml_cgraph *  gf;
    std::vector<std::pair<ggml_tensor *, std::vector<float>>>   in_f32;
    std::vector<std::pair<ggml_tensor *, std::vector<int32_t>>> in_i32;
    std::vector<ggml_tensor *> outputs;

    graph() {
        c  = ggml_init({96*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true});
        gf = ggml_new_graph(c);
    }
    ~graph() { ggml_free(c); }

    // a computed tensor with the values of an input
    ggml_tensor * var(const std::vector<float> & data, int64_t n) {
        ggml_tensor * t = ggml_new_tensor_2d(c, GGML_TYPE_F32, N, n);
        ggml_set_input(t);
        in_f32.emplace_back(t, data);
        return ggml_dup(c, t);
    }
    ggml_tensor * in_ids(const std::vector<int32_t> & data) {
        ggml_tensor * t = ggml_new_tensor_2d(c, GGML_TYPE_I32, N_USED, data.size()/N_USED);
        ggml_set_input(t);
        in_i32.emplace_back(t, data);
        return t;
    }
    void out(ggml_tensor * t) {
        ggml_set_output(t);
        ggml_build_forward_expand(gf, t);
        outputs.push_back(t);
    }
    void step(ggml_tensor * t) {
        ggml_build_forward_expand(gf, t);
    }
};

// runs the graph through the scheduler as llama.cpp does
static std::vector<float> run(const model & m, graph & g) {
    ggml_backend_t backends[2] = { m.be, m.cpu };
    ggml_backend_sched_t sched = ggml_backend_sched_new(backends, nullptr, 2, 512, false, true);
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
        const size_t n = ggml_nelements(t);
        const size_t o = res.size();
        res.resize(o + n);
        ggml_backend_tensor_get(t, res.data() + o, 0, n*sizeof(float));
    }
    ggml_backend_sched_free(sched);
    return res;
}

// the values of one case
struct data {
    int64_t n; // tokens
    std::vector<float>   a, b; // [N, n]
    std::vector<int32_t> sel;  // [N_USED, n]
};

// what a case changes in the nodes of a block
struct shape {
    bool mark_add    = true;  // the residual add has the mark of qwen35moe.pfres
    bool shexp_first = false; // the shared expert gate and up read the norm before the routed experts
    bool in_place    = false; // the norm output is scaled in place before the routed experts
    bool up_other    = false; // up reads a copy of the norm output
    bool second      = false; // between gate and up: another marked add and norm, and a product of experts that reads it
};

struct test_case {
    const char * name;
    int          norm; // norm kernels that write the blocks with the entry on
    int          prod; // products that take them
    shape        s;
};

// fused: the routed experts read the norm output; reference: they read a copy of it
static void build(graph & g, const weights & w, const data & d, const shape & s, const bool fused, bool mark_q6 = false) {
    ggml_context * c = g.c;
    ggml_tensor * res = g.var(d.a, d.n);
    ggml_tensor * sum = ggml_add(c, ggml_scale(c, g.var(d.b, d.n), -0.75f), res);
    if (s.mark_add) {
        ggml_q35moe_fuse_mark_entry(sum, GGML_KPERF_QWEN35MOE_PFRES);
    }
    ggml_tensor * x = ggml_mul(c, ggml_rms_norm(c, sum, 1e-6f), w.norm);
    g.out(sum);
    g.out(x);
    if (s.shexp_first) {
        g.out(ggml_mul_mat(c, w.up_shexp, x));
        g.out(ggml_mul_mat(c, w.gate_shexp, x));
    }
    ggml_tensor * cur = x;
    if (s.in_place) {
        cur = ggml_scale_inplace(c, x, 0.5f);
        g.step(cur);
    }
    if (!fused) {
        cur = ggml_dup(c, cur);
    }
    ggml_tensor * ids  = g.in_ids(d.sel);
    ggml_tensor * x3   = ggml_reshape_3d(c, cur, N, 1, d.n);
    ggml_tensor * xu   = s.up_other ? ggml_reshape_3d(c, ggml_dup(c, cur), N, 1, d.n) : x3;
    ggml_tensor * gate = ggml_mul_mat_id(c, w.gate, x3, ids);
    if (s.second) {
        // the gate product runs first; the next norm kernel writes its blocks over the ones that gate read
        g.step(gate);
        ggml_tensor * sum2 = ggml_add(c, ggml_scale(c, g.var(d.b, d.n), 0.5f), g.var(d.a, d.n));
        ggml_q35moe_fuse_mark_entry(sum2, GGML_KPERF_QWEN35MOE_PFRES);
        ggml_tensor * x2 = ggml_mul(c, ggml_rms_norm(c, sum2, 1e-6f), w.norm);
        g.out(sum2);
        g.out(x2);
        g.out(ggml_mul_mat_id(c, w.other, ggml_reshape_3d(c, fused ? x2 : ggml_dup(c, x2), N, 1, d.n), ids));
    }
    ggml_tensor * up   = ggml_mul_mat_id(c, w.up, xu, ids);
    ggml_tensor * glu  = ggml_swiglu_split(c, gate, up);
    if (mark_q6) {
        ggml_q35moe_fuse_mark_entry(glu, GGML_KPERF_QWEN4_DOWN_Q6);
    } else {
        ggml_q35moe_fuse_mark(glu);
    }
    g.out(ggml_mul_mat_id(c, w.down, glu, ids));
}

static const test_case cases[] = {
    { "add, norm, gate, up, SwiGLU, down",            1, 2, {} },
    { "shared expert first",                          1, 2, { true, true, false, false } },
    { "the norm output is scaled in place",           0, 0, { true, false, true, false } },
    { "up reads a copy of the norm output",           1, 1, { true, false, false, true } },
    { "the add is not marked",                        0, 0, { false, true, false, false } },
    { "another add and norm between gate and up",     2, 1, { true, false, false, false, true } },
};

using prepare_fn = size_t (*)(ggml_tensor * const *, size_t, size_t *);

static void check_planes(ggml_backend_t be, const weights & w, ggml_tensor * ref, ggml_tensor * view) {
    auto * reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(be));
    const auto prepare = (prepare_fn) ggml_backend_reg_get_proc_address(reg, "ggml_cuda_q6_prepare_many");
    const size_t bytes = ggml_nbytes(ref);
    check(prepare && bytes == 210u*1024*1024, "plane preparation");
    ggml_tensor * batch[] = { w.down, w.up, view, ref };
    size_t sizes[4] = {};
    ggml_tensor before = *w.down, overlap = before;
    overlap.data = (char *) before.data + 16;
    ggml_tensor * conflict[] = { w.down, &overlap };
    check(!prepare(conflict, 2, sizes) && !sizes[0] && !sizes[1], "overlapping Q6 candidates");
    check(prepare(batch, 4, sizes) == bytes && sizes[0] == bytes && !sizes[1] && !sizes[2] && !sizes[3], "reject wrong type, view and role");
    check(!prepare(batch, 4, sizes) && !sizes[0], "do not convert twice");
    check(!prepare(conflict + 1, 1, sizes) && !sizes[0], "overlap with live Q6 grant");
    ggml_tensor alias = before;
    alias.data = nullptr;
    alias.buffer = nullptr;
    check(ggml_backend_tensor_alloc(before.buffer, &alias, before.data) == GGML_STATUS_FAILED, "Q6 allocation rebind");
    ggml_set_name(ref, w.down->name);
    std::vector<char> a(bytes), b(bytes);
    ggml_backend_tensor_get(ref, a.data(), 0, bytes);
    ggml_backend_tensor_get(w.down, b.data(), 0, bytes);
    check(a == b, "Q6 canonical readback");
    ggml_backend_tensor_get(&before, b.data(), 0, bytes);
    check(a == b, "Q6 descriptor copied before preparation");
    ggml_tensor slice = *w.down;
    slice.ne[2] = 1;
    slice.data = view->data;
    ggml_backend_tensor_get(&slice, b.data(), 0, ggml_nbytes(&slice));
    check(!std::memcmp(b.data(), a.data() + view->view_offs, ggml_nbytes(&slice)), "Q6 partial alias read");
    const size_t start = 64*view->nb[1] - 5;
    char part[2][37];
    ggml_backend_tensor_get_2d_async(be, view, part, start, 37, 2, view->nb[1], 37);
    ggml_backend_synchronize(be);
    for (int i = 0; i < 2; ++i) {
        check(!std::memcmp(part[i], a.data() + view->view_offs + start + i*view->nb[1], 37), "Q6 cross-panel view");
    }
}

static void check_retire(ggml_backend_t be, ggml_tensor * w, ggml_tensor * ref, ggml_tensor * view) {
    const size_t bytes = ggml_nbytes(w);
    std::vector<char> a(bytes), b(bytes);
    ggml_backend_tensor_get(ref, a.data(), 0, bytes);
    ggml_backend_tensor_copy(w, ref);
    ggml_backend_tensor_get(ref, b.data(), 0, bytes);
    check(a == b, "Q6 copy to canonical tensor");
    // Reuse one view graph across retirement. Its weight address is unchanged but the layout is not.
    ggml_context * ctx = ggml_init({ 8*ggml_tensor_overhead() + 2*ggml_graph_overhead(), nullptr, true });
    auto * x = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, N_FF);
    auto * plain = ggml_view_2d(ctx, ref, N_FF, N, ref->nb[1], view->view_offs);
    auto * y0 = ggml_mul_mat(ctx, plain, x);
    auto * y1 = ggml_mul_mat(ctx, view, x);
    auto * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, y0);
    ggml_build_forward_expand(gf, y1);
    auto * write = ggml_new_graph(ctx);
    auto * cpy = ggml_cpy(ctx, plain, view);
    ggml_build_forward_expand(write, cpy);
    auto * buf = ggml_backend_alloc_ctx_tensors(ctx, be);
    check(buf != nullptr, "Q6 view graph allocation");
    check(!ggml_backend_supports_op(be, cpy) && ggml_backend_graph_compute(be, write) == GGML_STATUS_FAILED, "reject direct Q6 graph write");
    std::vector<float> input(N_FF, 0.125f), want(N), got(N);
    ggml_backend_tensor_set(x, input.data(), 0, ggml_nbytes(x));
    auto compare = [&]() {
        check(ggml_backend_graph_compute(be, gf) == GGML_STATUS_SUCCESS, "Q6 view graph");
        ggml_backend_tensor_get(y0, want.data(), 0, ggml_nbytes(y0));
        ggml_backend_tensor_get(y1, got.data(), 0, ggml_nbytes(y1));
        check(!std::memcmp(want.data(), got.data(), ggml_nbytes(y0)), "Q6 view output");
    };
    g_restore = 0;
    for (int pass = 0; pass < 3; ++pass) {
        compare();
    }
    check(g_restore > 0, "Q6 view did not use canonical fallback");
    const size_t start = view->nb[1]*63;
    const size_t offset = view->view_offs + start;
    check(want[63] != 0.0f, "Q6 retirement control row");
    std::memset(a.data() + offset, 0, view->nb[1]);
    g_restore = 0;
    ggml_backend_tensor_set_async(be, view, a.data() + offset, start, view->nb[1]);
    ggml_backend_synchronize(be);
    check(g_restore == 1, "Q6 restore on first write");
    ggml_backend_tensor_get(w, b.data(), 0, bytes);
    check(a == b && g_restore == 1, "Q6 retirement and unchanged bytes");
    ggml_backend_tensor_set(ref, a.data() + offset, offset, view->nb[1]);
    compare();
    check(got[63] == 0.0f && g_restore == 1, "Q6 stale graph after retirement");

    auto * reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(be));
    const auto prepare = (prepare_fn) ggml_backend_reg_get_proc_address(reg, "ggml_cuda_q6_prepare_many");
    size_t size = 0;
    check(prepare && prepare(&w, 1, &size) == bytes, "prepare before Q6 reset");
    compare();
    g_restore = 0;
    ggml_backend_buffer_reset(w->buffer);
    ggml_backend_tensor_get(w, b.data(), 0, bytes);
    check(a == b && g_restore == 1, "Q6 reset restores the allocation");
    compare();
    check(g_restore == 1, "Q6 graph after buffer reset");

    ggml_tensor rebound = *w;
    rebound.data = nullptr;
    rebound.buffer = nullptr;
    check(ggml_backend_tensor_alloc(w->buffer, &rebound, w->data) == GGML_STATUS_SUCCESS, "Q6 rebind after reset");
    ggml_tensor * ptr = &rebound;
    check(prepare(&ptr, 1, &size) == bytes && size == bytes, "prepare rebound Q6");
    ggml_tensor slice = rebound;
    slice.ne[2] = 1;
    slice.data = view->data;
    std::memset(a.data() + offset, 1, view->nb[1]);
    g_restore = 0;
    ggml_backend_tensor_set(&slice, a.data() + offset, start, view->nb[1]);
    ggml_backend_tensor_get(w, b.data(), 0, bytes);
    check(a == b && g_restore == 1, "Q6 partial alias write retires the allocation");
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
}

int main(int argc, char ** argv) {
    check(argc >= 2, "usage: q35moe-hip-actq8 ABS_LIBDIR [--qwen4|--q6planes] [N_TOKENS...]");
    const bool planes = argc > 2 && !std::strcmp(argv[2], "--q6planes");
    const bool qwen4 = planes || (argc > 2 && !std::strcmp(argv[2], "--qwen4"));
    const int first_size = qwen4 ? 3 : 2;
    setenv("GGML_KPERF_TRACE", "qwen35moe.actq8,qwen35moe.qshare,qwen35moe.mmids,qwen4.moe_rows,qwen4.down_q6", 1);
    // The synthetic graph feeds Qwen4 experts from Qwen3.5 PFRES, not from HC. The reference still runs as qwen35moe.
    ggml_kperf_set_model(qwen4 ? nullptr : "qwen35moe");
    if (qwen4) {
        check(ggml_kperf_on(GGML_KPERF_QWEN35MOE_PFRES), "the mixed fixture requires the PFRES producer");
        check(ggml_kperf_on(GGML_KPERF_QWEN4_MOE_ROWS) == ggml_kperf_on_for(GGML_KPERF_QWEN4_MOE_ROWS, "qwen4exp"), "Qwen4 panel scope");
    }
    const bool on     = ggml_kperf_on(GGML_KPERF_QWEN35MOE_ACTQ8) && ggml_kperf_on(GGML_KPERF_QWEN35MOE_EXPTAIL);
    const bool qshare = ggml_kperf_on(GGML_KPERF_QWEN35MOE_QSHARE) && ggml_kperf_on(GGML_KPERF_QWEN35MOE_EXPTAIL);

    ggml_log_set(log_callback, nullptr);
    ggml_backend_load_all_from_path(argv[1]);
    model m;
    m.cpu = ggml_backend_init_by_name("CPU", nullptr);
    m.be  = ggml_backend_init_by_name("ROCm0", nullptr);
    check(m.be && m.cpu, "backends");

    // gate, up, down: the pairs of Qwen3.6-35B-A3B-UD-Q4_K_XL, a gate and an up of two types with sums, and types without sums (Q6_K gate or up)
    static const ggml_type sets[][3] = {
        { GGML_TYPE_Q4_K, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K }, { GGML_TYPE_Q5_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K }, { GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K },
        { GGML_TYPE_Q4_K, GGML_TYPE_Q6_K, GGML_TYPE_Q5_K }, { GGML_TYPE_Q6_K, GGML_TYPE_Q6_K, GGML_TYPE_Q5_K },
    };
    std::mt19937_64 rng(1024);
    std::mt19937_64 rng_other(77); // the weights of the last case, so that the other cases keep their values
    std::normal_distribution<float> nd(0.0f, 1.0f);
    // the buffer of the blocks grows from the first size to the second; 64 / 63: the fewest tokens of qwen35moe.pfres and one fewer
    std::vector<int64_t> sizes = { 100, 1024, 512, 65, 64, 63, 1021 };
    if (qwen4) {
        sizes = { 63, 64, 255, 256, 257, 1024, 2048, 2049 };
    }
    if (planes) {
        sizes = { 5, 8, 9, 63, 64, 257, 1024, 2048, 2049 };
    }
    if (argc > first_size) {
        sizes.clear();
        for (int i = first_size; i < argc; ++i) {
            sizes.push_back(std::atoll(argv[i]));
            check(sizes.back() >= (planes ? 5 : 9), "invalid token count");
        }
    }
    uint64_t hash    = 0xcbf29ce484222325ull;
    uint64_t hash2   = 0xcbf29ce484222325ull;
    long     n_diff  = 0;
    long     n_count = 0;
    long     n_late  = 0;
    long     n_q6 = 0, n_rows[3] = {};
    const bool rows = qwen4 && ggml_kperf_on(GGML_KPERF_QWEN4_MOE_ROWS) && ggml_kperf_on(GGML_KPERF_QWEN35MOE_MMIDS);
    const bool upq8 = ggml_kperf_on(GGML_KPERF_QWEN35MOE_UPQ8);
    const bool shared = qshare && ggml_kperf_on(GGML_KPERF_QWEN35MOE_IDSHARE);
    for (const auto & set : sets) {
        if (planes && &set != &sets[1]) {
            continue;
        }
        ggml_context * wctx = ggml_init({9*ggml_tensor_overhead(), nullptr, true});
        weights w;
        w.type_gate  = set[0];
        w.type_up    = set[1];
        w.type_down  = set[2];
        w.norm       = ggml_new_tensor_1d(wctx, GGML_TYPE_F32, N);
        w.up_shexp   = ggml_new_tensor_2d(wctx, GGML_TYPE_Q8_0, N, N_FF);
        w.gate_shexp = ggml_new_tensor_2d(wctx, GGML_TYPE_Q8_0, N, N_FF);
        w.up         = ggml_new_tensor_3d(wctx, w.type_up,   N,    N_FF, N_EXP);
        w.gate       = ggml_new_tensor_3d(wctx, w.type_gate, N,    N_FF, N_EXP);
        w.down       = ggml_new_tensor_3d(wctx, w.type_down, N_FF, N,    N_EXP);
        w.other      = ggml_new_tensor_3d(wctx, GGML_TYPE_Q4_K, N,   128,  N_EXP);
        ggml_set_name(w.norm,       "blk.0.post_attention_norm.weight");
        ggml_set_name(w.up_shexp,   "blk.0.ffn_up_shexp.weight");
        ggml_set_name(w.gate_shexp, "blk.0.ffn_gate_shexp.weight");
        ggml_set_name(w.up,         "blk.0.ffn_up_exps.weight");
        ggml_set_name(w.gate,       "blk.0.ffn_gate_exps.weight");
        ggml_set_name(w.down,       "blk.0.ffn_down_exps.weight");
        ggml_set_name(w.other,      "blk.0.other_exps.weight");
        auto * plain = planes ? ggml_dup_tensor(wctx, w.down) : nullptr;
        auto * view  = planes ? ggml_view_2d(wctx, w.down, N_FF, N, w.down->nb[1], w.down->nb[2]) : nullptr;
        if (plain) {
            ggml_set_name(plain, "blk.0.other_exps.weight");
        }
        ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors(wctx, m.be);
        check(wbuf != nullptr, "allocation");
        ggml_backend_buffer_set_usage(wbuf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        for (ggml_tensor * t : { w.norm, w.up_shexp, w.gate_shexp, w.up, w.gate, w.down }) {
            const std::vector<char> bytes = random_weight(t->type, ggml_nbytes(t), rng);
            ggml_backend_tensor_set(t, bytes.data(), 0, bytes.size());
            if (planes && t == w.down) {
                ggml_backend_tensor_set(plain, bytes.data(), 0, bytes.size());
            }
        }
        {
            const std::vector<char> bytes = random_weight(w.other->type, ggml_nbytes(w.other), rng_other);
            ggml_backend_tensor_set(w.other, bytes.data(), 0, bytes.size());
        }
        weights canonical = w;
        if (planes) {
            check_planes(m.be, w, plain, view);
            canonical.down = plain;
        }
        // blocks with sums: Q4_K and Q5_K
        const bool sums_gate = w.type_gate != GGML_TYPE_Q6_K;
        const bool sums_up   = w.type_up   != GGML_TYPE_Q6_K;

        for (const int64_t n : sizes) {
            data d;
            d.n = n;
            auto fill = [&](std::vector<float> & v) {
                v.resize(N*n);
                for (size_t i = 0; i < v.size(); ++i) {
                    // every token has its own size, token 3 is zero, some groups of 32 values are zero
                    const size_t tok = i/N;
                    v[i] = tok == 3 || (i/32) % 97 == 5 ? 0.0f : (0.2f + 0.1f*(tok % 7))*nd(rng);
                }
            };
            fill(d.a);
            fill(d.b);
            d.sel.resize(N_USED*n);
            for (int64_t t = 0; t < n; ++t) {
                // N_USED different experts per token; half of them from 12 experts, so that an expert has from a few columns to several tiles
                for (int i = 0; i < N_USED; ++i) {
                    bool again = true;
                    while (again) {
                        d.sel[t*N_USED + i] = (int32_t) (i < N_USED/2 ? 21*(rng() % 12) : rng() % N_EXP);
                        again = false;
                        for (int j = 0; j < i; ++j) { again = again || d.sel[t*N_USED + j] == d.sel[t*N_USED + i]; }
                    }
                }
            }

            if (qwen4) {
                // Balanced, sparse (65/80/81), mixed and dense pairs. Keep all eight ranks distinct.
                for (int64_t t = 0; t < n; ++t) {
                    for (int i = 0; i < N_USED; ++i) {
                        int id = (t*N_USED + i) % N_EXP;
                        if (n == 257) {
                            id = i ? 4 + (t*(N_USED - 1) + i - 1) % (N_EXP - 4) : t < 65 ? 0 : t < 145 ? 1 : t < 226 ? 2 : 3;
                        } else if (n == 1024) {
                            id = (2*(t/128) + int(t%128 >= 73))*N_USED + i;
                        } else if (n == 2048) {
                            id = (t*N_USED + i) % 224;
                        }
                        d.sel[t*N_USED + i] = id;
                    }
                }
            }

            for (const test_case & tc : cases) {
                if (planes && &tc != &cases[0]) {
                    continue;
                }
                graph ref;
                build(ref, canonical, d, tc.s, false);
                g_restore = g_plane = g_plane_scaled = 0;
                g_norm = g_prod = g_took = 0;
                g_cols = n*N_USED;
                g_rows[0] = g_rows[1] = g_rows[2] = g_adjacent = g_q6 = 0;
                const char * prev = ggml_kperf_set_thread_model("qwen35moe");
                const std::vector<float> want = run(m, ref);
                ggml_kperf_set_thread_model(prev);
                check(!g_rows[0] && !g_rows[1] && !g_rows[2] && !g_q6 && !g_adjacent, "Qwen4 dispatch in reference");
                check(!g_plane && !g_restore, "canonical down reference");
                const int norm_ref = g_norm, prod_ref = g_prod;

                graph fused;
                const bool mark_q6 = qwen4 && &tc == &cases[0] && sums_up && w.type_down == GGML_TYPE_Q6_K;
                build(fused, w, d, tc.s, true, mark_q6);
                g_norm = g_prod = g_took = 0;
                const std::vector<float> got = run(m, fused);
                const int norm = g_norm, prod = g_prod, took = g_took;

                check(want.size() == got.size() && !got.empty(), "result size");
                long diff = 0, first = -1;
                for (size_t i = 0; i < got.size(); ++i) {
                    check(std::isfinite(got[i]) && std::isfinite(want[i]), "finite");
                    if (std::memcmp(&got[i], &want[i], sizeof(float)) != 0) {
                        first = first < 0 ? (long) i : first;
                        diff++;
                    }
                }
                uint64_t & h = tc.s.second ? hash2 : hash;
                for (size_t i = 0; i < got.size()*sizeof(float); ++i) {
                    h = (h ^ ((const unsigned char *) got.data())[i])*0x100000001b3ull;
                }
                // qwen35moe.pfres takes the add from 64 tokens; the norm kernel writes the blocks when the first product of the routed experts (gate) has blocks with sums
                const bool site   = on && n >= 64 && sums_gate;
                // the second norm of the last case always writes blocks: the product after it has Q4_K weights
                const int  e_norm = tc.s.second ? (on && n >= 64 ? 1 + (sums_gate ? 1 : 0) : 0) : site ? tc.norm : 0;
                // gate takes them; up takes them too if it has blocks with sums and reads the same tensor
                const int  e_prod = !site ? 0 : tc.prod == 2 ? 1 + (sums_up ? 1 : 0) : tc.prod;
                const bool panel = rows && n >= 256 && n <= 2048;
                const bool down = panel && sums_up && shared && upq8 && w.type_down == GGML_TYPE_Q5_K;
                const bool q6 = mark_q6 && shared && n >= 64 && n <= 2048 && ggml_kperf_on(GGML_KPERF_QWEN4_DOWN_Q6);
                check((g_adjacent > 0) == panel, "adjacent expert tiles");
                check(g_q6 == int(q6), "Q6 down panel");
                if (planes) {
                    const bool direct = ggml_kperf_on(GGML_KPERF_QWEN35MOE_EXPTAIL);
                    check(g_plane == int(direct) && g_plane_scaled == int(q6) && g_restore == int(!direct), "Q6 resident down dispatch");
                    check(!diff, "Q6 resident output");
                    std::printf("Q6_PLANES tokens=%lld scaled=%d unpack=%d bit-exact\n", (long long) n, g_plane_scaled, g_restore);
                }
                check(g_rows[0] == (panel && e_prod ? (w.type_gate == GGML_TYPE_Q4_K ? 4 : 5) : 0), "Q4/Q5 gate panel");
                check(g_rows[1] == (panel && e_prod > 1 ? (w.type_up == GGML_TYPE_Q4_K ? 4 : 5) : 0), "Q4/Q5 up panel");
                check(g_rows[2] == (down ? 5 : 0), "compact Q5 down panel");
                n_q6 += g_q6;
                for (int j = 0; j < 3; ++j) {
                    n_rows[j] += g_rows[j] != 0;
                }
                // last case: up takes the lists and the copy that gate kept if both have the same block layout; then, if gate took the blocks, the kept copy is empty and up fills it
                const int  e_took = tc.s.second && qshare && sums_gate == sums_up ? 1 : 0;
                const bool late   = tc.s.second && site && e_took == 1;
                const bool count_ok = norm == e_norm && prod == e_prod && norm_ref == 0 && prod_ref == 0 && (!tc.s.second || took == e_took);
                n_late += late && count_ok;
                std::printf("%s gate %s up %s down, %4lld tokens, %s: %ld/%zu differ, norm kernels with blocks %d (expected %d), products that took them %d (expected %d), in the reference %d and %d%s%s",
                    ggml_type_name(w.type_gate), ggml_type_name(w.type_up), ggml_type_name(w.type_down), (long long) n, tc.name, diff, got.size(),
                    norm, e_norm, prod, e_prod, norm_ref, prod_ref, late ? ", up took the kept lists and filled the copy" : "", count_ok ? "" : " COUNT");
                if (tc.s.second && took != e_took) {
                    std::printf(" (products that took a kept copy %d, expected %d)", took, e_took);
                }
                if (first >= 0) {
                    std::printf(", first at %ld: %a reference, %a fused", first, want[first], got[first]);
                }
                std::printf("\n");
                n_diff  += diff;
                n_count += !count_ok;
            }
        }
        if (planes) {
            check_retire(m.be, w.down, plain, view);
            std::puts("Q6_PLANES canonical read copy write PASS");
        }
        ggml_backend_buffer_free(wbuf);
        ggml_free(wctx);
    }
    std::printf("hash %016llx\n", (unsigned long long) hash);
    std::printf("hash2 %016llx\n", (unsigned long long) hash2);
    std::printf("cases in which up filled the kept copy late: %ld\n", n_late);
    check(n_diff == 0, "a graph differs from its reference");
    check(n_count == 0, "unexpected number of norm kernels that wrote the blocks or of products that took them");
    check(planes || argc > first_size || !on || !qshare || n_late > 0, "no case reached the late fill of the kept copy");
    if (qwen4) {
        std::printf("QWEN4_CHECK gate=%ld up=%ld down5=%ld down6=%ld\n", n_rows[0], n_rows[1], n_rows[2], n_q6);
    }
    std::printf("PASS actq8 %s\n", on ? "on" : "off");
    ggml_backend_free(m.be);
    ggml_backend_free(m.cpu);
    return 0;
}
