// the concurrent regions of the CUDA / HIP backend (GGML_CUDA_GRAPH_OPT=1) and the graphs an eval callback submits
// (ggml-cuda/concurrent-region.h): a submitted graph runs a region on its streams only when it holds the join and every branch node.
//
//   test-cuda-region-filter [--list]
//   test-cuda-region-filter --arm device [--device NAME] [--list]     (GGML_CUDA_GRAPH_OPT=1; NAME default ROCm0)
//   test-cuda-region-filter --arm ordered [--device NAME] [--list]    (same, gfx1103 only; also test an ordered projection)
//
// On the CPU: the predicate on node sets made by hand, and on the slices the scheduler submits for every set of observed nodes of a
// graph with one region (the fork attn_norm, three branches, the join kq), the region written as graph_optimize finds it there.
// --arm device: the same graph on a CUDA / HIP device, once without an eval callback and once per set of observed nodes, each with a
// backend of its own (so every submitted graph is new to the backend and runs eagerly, where the region launch is logged): graph_optimize
// makes the region ("Adding stream at node attn_norm"), it launches ("Launching 3 streams at attn_norm") exactly when the submitted graph
// of the fork holds the join, no run aborts, and the output is bit-equal to the run without the callback. Only the ops RMS_NORM,
// MUL_MAT, SQR, MUL and SUB run. Built before the region filter, the first slice that holds the fork without the join aborts.
// The three branches have weights of their own, and the output (q^2 k - v) is compared with a known answer computed on the host in
// double: a run where one branch takes the place of another gives another output (graph/known-answer checks that every such exchange of
// the branches moves the answer by more than 50 times the tolerance; graph/cpu-answer and dev/ref/answer compare the computed output).
// --list prints the check ids and computes nothing. A missing setup is INVALID (rc 3); a FAIL already seen is kept (rc 1).

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cuda/concurrent-region.h"
#include "ggml-qwen4-prefill.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

using node_set = std::unordered_set<const ggml_tensor *>;
using mapping  = std::unordered_map<const ggml_tensor *, int>;

static int  n_checks = 0;
static int  n_failed = 0;
static bool g_list   = false;

static void check(bool ok, const std::string & id, const std::string & text) {
    if (g_list) {
        printf("LIST %s\n", id.c_str());
        return;
    }
    n_checks++;
    n_failed += ok ? 0 : 1;
    printf("%s %s | %s\n", ok ? "PASS" : "FAIL", id.c_str(), text.c_str());
}

[[noreturn]] static void setup_missing(const std::string & why) {
    printf("INVALID %s\n", why.c_str());
    if (n_failed > 0) {
        printf("checks: %d executed, %d failed\n", n_checks, n_failed);
    }
    fflush(stdout);
    exit(n_failed > 0 ? 1 : 3);
}

static std::string yes_no(bool b) {
    return b ? "yes" : "no";
}

// node sets made by hand: the fork f, the branch nodes b1, b2, b3 (streams 1, 2, 3), the join j
static void hand_cases() {
    ggml_tensor t[5] = {};
    const ggml_tensor * f  = &t[0];
    const ggml_tensor * b1 = &t[1];
    const ggml_tensor * b2 = &t[2];
    const ggml_tensor * b3 = &t[3];
    const ggml_tensor * j  = &t[4];
    const mapping three = { { b1, 1 }, { b2, 2 }, { b3, 3 } };
    const mapping none;
    struct hand_case {
        const char *    id;
        node_set        nodes;
        const mapping * map;
        bool            want;
    };
    const hand_case cases[] = {
        { "hand/whole",          { f, b1, b2, b3, j }, &three, true  },
        { "hand/fork-only",      { f },                &three, false },
        { "hand/no-join",        { f, b1, b2, b3 },    &three, false },
        { "hand/branch-missing", { f, b1, b3, j },     &three, false },
        { "hand/no-branch-join", { f, j },             &none,  true  },
        { "hand/no-branch-fork", { f },                &none,  false },
        { "hand/empty-graph",    { },                  &three, false },
    };
    for (const auto & c : cases) {
        const bool got = !g_list && ggml_cuda_region_in_graph(c.nodes, j, *c.map);
        check(got == c.want, c.id, "launch " + yes_no(got) + ", expected " + yes_no(c.want));
    }
}

// the graph: x -> attn_norm (the fork) -> q = wq attn_norm, qs = q^2 | k = wk attn_norm | v = wv attn_norm -> kq = qs k (the join)
// -> out = kq - v. With one token every product has one row, so graph_optimize counts the three users of attn_norm and makes one
// region: the branches q, qs (stream 1), k (2), v (3), the join kq. None of these ops is fused.
constexpr int          N_EMBD  = 64;
constexpr float        W_OFF[3] = { 0.012f, -0.008f, 0.004f }; // per branch: q, k and v differ in sign and size
constexpr int          N_NODES = 7;
constexpr int          N_MASKS = 1 << N_NODES;
const char * const     NODE_NAMES[N_NODES] = { "attn_norm", "q", "qs", "k", "v", "kq", "out" };
constexpr int          JOIN = 5; // the nodes 0 .. JOIN - 1 are the fork and the branches

struct region_graph {
    ggml_context * ctx = nullptr;
    ggml_tensor *  x   = nullptr;
    ggml_tensor *  w[3] = {};
    ggml_tensor *  node[N_NODES] = {};
    ggml_cgraph *  gf  = nullptr;
    mapping        branches;

    region_graph() {
        const ggml_init_params ip = { ggml_tensor_overhead()*32 + ggml_graph_overhead(), nullptr, true };
        ctx = ggml_init(ip);
        if (ctx == nullptr) {
            setup_missing("cannot make a ggml context");
        }
        x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, N_EMBD, 1);
        ggml_set_name(x, "x");
        ggml_set_input(x);
        for (int i = 0; i < 3; ++i) {
            w[i] = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, N_EMBD, N_EMBD);
            ggml_format_name(w[i], "w%d", i);
        }
        ggml_tensor * norm = ggml_rms_norm(ctx, x, 1e-6f);
        ggml_tensor * q    = ggml_mul_mat(ctx, w[0], norm);
        ggml_tensor * qs   = ggml_sqr(ctx, q);
        ggml_tensor * k    = ggml_mul_mat(ctx, w[1], norm);
        ggml_tensor * v    = ggml_mul_mat(ctx, w[2], norm);
        ggml_tensor * kq   = ggml_mul(ctx, qs, k);
        ggml_tensor * out  = ggml_sub(ctx, kq, v);
        ggml_tensor * nodes[N_NODES] = { norm, q, qs, k, v, kq, out };
        for (int i = 0; i < N_NODES; ++i) {
            node[i] = nodes[i];
            ggml_set_name(nodes[i], NODE_NAMES[i]);
        }
        ggml_set_output(out);
        gf = ggml_new_graph(ctx);
        for (ggml_tensor * t : { qs, k, v, kq, out }) {
            ggml_build_forward_expand(gf, t);
        }
        branches = { { q, 1 }, { qs, 1 }, { k, 2 }, { v, 3 } };
    }

    ~region_graph() {
        ggml_free(ctx);
    }

    // the graph holds the nodes in the order of NODE_NAMES
    bool in_order() const {
        if (ggml_graph_n_nodes(gf) != N_NODES) {
            return false;
        }
        for (int i = 0; i < N_NODES; ++i) {
            if (ggml_graph_node(gf, i) != node[i]) {
                return false;
            }
        }
        return true;
    }
};

// the inputs: x and one weight matrix per branch (wq, wk, wv)
static void make_inputs(std::vector<float> & xv, std::vector<float> (&wv)[3]) {
    xv.resize(N_EMBD);
    for (int i = 0; i < N_EMBD; ++i) {
        xv[i] = 0.25f + 0.01f*i;
    }
    for (int b = 0; b < 3; ++b) {
        wv[b].resize(N_EMBD*N_EMBD);
        for (int i = 0; i < N_EMBD*N_EMBD; ++i) {
            wv[b][i] = 0.001f*((i*37 + 23*b) % 101) - 0.05f + W_OFF[b];
        }
    }
}

static void set_inputs(const region_graph & g, const std::vector<float> & xv, const std::vector<float> (&wv)[3]) {
    ggml_backend_tensor_set(g.x, xv.data(), 0, ggml_nbytes(g.x));
    for (int b = 0; b < 3; ++b) {
        ggml_backend_tensor_set(g.w[b], wv[b].data(), 0, ggml_nbytes(g.w[b]));
    }
}

// the known answer on the host, in double: out = (wq n)^2 (wk n) - wv n with n = x / sqrt(mean(x^2) + 1e-6); role[b] names the weight
// matrix that serves as branch b (q, k, v), { 0, 1, 2 } is the graph
static std::vector<double> known_answer(const std::vector<float> & xv, const std::vector<float> (&wv)[3], const int (&role)[3]) {
    double ms = 0.0;
    for (float v : xv) {
        ms += double(v)*v;
    }
    const double s = 1.0/std::sqrt(ms/N_EMBD + 1e-6);
    std::vector<double> br[3];
    for (int b = 0; b < 3; ++b) {
        br[b].assign(N_EMBD, 0.0);
        for (int r = 0; r < N_EMBD; ++r) {
            for (int c = 0; c < N_EMBD; ++c) {
                br[b][r] += double(wv[role[b]][size_t(r)*N_EMBD + c])*(double(xv[c])*s);
            }
        }
    }
    std::vector<double> out(N_EMBD);
    for (int r = 0; r < N_EMBD; ++r) {
        out[r] = br[0][r]*br[0][r]*br[1][r] - br[2][r];
    }
    return out;
}

// the tolerance of a computed output against the known answer: 4e-3 of its largest magnitude
static double answer_tol(const std::vector<double> & ans) {
    double m = 0.0;
    for (double v : ans) {
        m = std::max(m, std::fabs(v));
    }
    return 4e-3*m;
}

// the largest difference of a computed output from the known answer (infinity for a size mismatch or a non-finite value)
static double answer_err(const std::vector<float> & out, const std::vector<double> & ans) {
    if (out.size() != ans.size() || out.empty()) {
        return INFINITY;
    }
    double e = 0.0;
    for (size_t i = 0; i < out.size(); ++i) {
        if (!std::isfinite(out[i])) {
            return INFINITY;
        }
        e = std::max(e, std::fabs(double(out[i]) - ans[i]));
    }
    return e;
}

static std::string fmt_err(double err, double tol) {
    char buf[96];
    snprintf(buf, sizeof(buf), "largest difference %.3g, tolerance %.3g", err, tol);
    return buf;
}

// graph/known-answer: every exchange of the branch roles moves the known answer by more than 50 times the tolerance
static void known_answer_case() {
    std::vector<float> xv, wv[3];
    make_inputs(xv, wv);
    const int id_role[3] = { 0, 1, 2 };
    const std::vector<double> ans = known_answer(xv, wv, id_role);
    const double tol = answer_tol(ans);
    const int perms[5][3] = { { 0, 2, 1 }, { 1, 0, 2 }, { 1, 2, 0 }, { 2, 0, 1 }, { 2, 1, 0 } };
    double sep = INFINITY;
    for (const auto & p : perms) {
        const std::vector<double> o = known_answer(xv, wv, p);
        double d = 0.0;
        for (int i = 0; i < N_EMBD; ++i) {
            d = std::max(d, std::fabs(o[i] - ans[i]));
        }
        sep = std::min(sep, d);
    }
    char buf[128];
    snprintf(buf, sizeof(buf), "the closest exchange of the branches differs by %.3g, tolerance %.3g", sep, tol);
    check(tol > 0.0 && sep > 50.0*tol, "graph/known-answer", buf);
}

// the graphs the scheduler submits with an eval callback, recorded from the callback: every node is asked once (ask = true) before the
// graph that holds it is computed, and a graph ends at an observed node (then ask = false follows) or at the end of the split
struct slice_recorder {
    node_set                                      observed;
    std::vector<const ggml_tensor *>              cur;
    std::vector<std::vector<const ggml_tensor *>> slices;

    static bool cb(ggml_tensor * t, bool ask, void * user_data) {
        auto * r = (slice_recorder *) user_data;
        if (ask) {
            r->cur.push_back(t);
            return r->observed.count(t) > 0;
        }
        r->slices.push_back(r->cur);
        r->cur.clear();
        return true;
    }
};

static std::string mask_id(int mask) {
    char buf[8];
    snprintf(buf, sizeof(buf), "m%02x", mask);
    return buf;
}

// the cut of the graph that the observed nodes of mask give: a slice ends after each observed node and at the end
static std::vector<std::vector<const ggml_tensor *>> expected_slices(const region_graph & g, int mask) {
    std::vector<std::vector<const ggml_tensor *>> s(1);
    for (int i = 0; i < N_NODES; ++i) {
        s.back().push_back(g.node[i]);
        if ((mask >> i & 1) && i + 1 < N_NODES) {
            s.emplace_back();
        }
    }
    return s;
}

// for every set of observed nodes: the scheduler's slices on the CPU backend, and the predicate on the slice that holds the fork. The
// region launches only when no node of the fork and the branches is observed (the slice of the fork then runs to the join or beyond).
static void slice_cases() {
    region_graph g;
    check(g_list || g.in_order(), "graph/order", "the graph holds attn_norm, q, qs, k, v, kq, out in this order");

    ggml_backend_t cpu = nullptr;
    ggml_backend_buffer_t buf = nullptr;
    if (!g_list) {
        ggml_backend_load_all();
        cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
        if (cpu == nullptr) {
            setup_missing("no CPU backend");
        }
        buf = ggml_backend_alloc_ctx_tensors(g.ctx, cpu);
        if (buf == nullptr) {
            setup_missing("cannot allocate the graph on the CPU backend");
        }
    }
    // the output of the CPU backend against the known answer (no callback)
    {
        std::vector<float> xv, wv[3];
        make_inputs(xv, wv);
        const int id_role[3] = { 0, 1, 2 };
        const std::vector<double> ans = known_answer(xv, wv, id_role);
        double err = INFINITY;
        if (!g_list) {
            set_inputs(g, xv, wv);
            ggml_backend_sched_t sched = ggml_backend_sched_new(&cpu, nullptr, 1, 64, false, true);
            if (sched == nullptr) {
                setup_missing("cannot make a scheduler");
            }
            const ggml_status st = ggml_backend_sched_graph_compute(sched, g.gf);
            ggml_backend_sched_free(sched);
            if (st != GGML_STATUS_SUCCESS) {
                setup_missing("graph/cpu-answer: the scheduler did not compute the graph");
            }
            std::vector<float> out(N_EMBD);
            ggml_backend_tensor_get(g.node[N_NODES - 1], out.data(), 0, N_EMBD*sizeof(float));
            err = answer_err(out, ans);
        }
        check(err <= answer_tol(ans), "graph/cpu-answer", "the CPU output against the known answer: " + fmt_err(err, answer_tol(ans)));
    }

    for (int mask = 0; mask < N_MASKS; ++mask) {
        const std::string id = "slices/" + mask_id(mask);
        const bool want = (mask & ((1 << JOIN) - 1)) == 0;
        if (g_list) {
            check(true, id + "/cut", "");
            check(true, id + "/launch", "");
            continue;
        }
        slice_recorder r;
        for (int i = 0; i < N_NODES; ++i) {
            if (mask >> i & 1) {
                r.observed.insert(g.node[i]);
            }
        }
        ggml_backend_sched_t sched = ggml_backend_sched_new(&cpu, nullptr, 1, 64, false, true);
        if (sched == nullptr) {
            setup_missing("cannot make a scheduler");
        }
        ggml_backend_sched_set_eval_callback(sched, slice_recorder::cb, &r);
        const ggml_status st = ggml_backend_sched_graph_compute(sched, g.gf);
        ggml_backend_sched_free(sched);
        if (st != GGML_STATUS_SUCCESS) {
            setup_missing(id + ": the scheduler did not compute the graph");
        }
        if (!r.cur.empty()) {
            r.slices.push_back(r.cur);
        }
        check(r.slices == expected_slices(g, mask), id + "/cut",
                std::to_string(r.slices.size()) + " graphs submitted, each ending at an observed node or at the end");

        const std::vector<const ggml_tensor *> * fork_slice = nullptr;
        for (const auto & s : r.slices) {
            if (!s.empty() && s.front() == g.node[0]) {
                fork_slice = &s;
            }
        }
        bool got = false;
        if (fork_slice != nullptr) {
            const node_set nodes(fork_slice->begin(), fork_slice->end());
            got = ggml_cuda_region_in_graph(nodes, g.node[JOIN], g.branches);
        }
        check(fork_slice != nullptr && got == want, id + "/launch",
                std::string(fork_slice ? "" : "no submitted graph starts at the fork; ") + "launch " + yes_no(got) + ", expected " +
                yes_no(want));
    }

    if (buf != nullptr) {
        ggml_backend_buffer_free(buf);
    }
    if (cpu != nullptr) {
        ggml_backend_free(cpu);
    }
}

// the log lines of the backend: graph_optimize logs each region it makes, graph_compute each region it launches (debug level)
static std::string g_log;

static void log_cb(ggml_log_level level, const char * text, void * /*user_data*/) {
    g_log += text;
    if (level == GGML_LOG_LEVEL_ERROR || level == GGML_LOG_LEVEL_WARN) {
        fputs(text, stderr);
    }
}

static int count_lines(const std::string & log, const std::string & prefix) {
    int n = 0;
    for (size_t p = 0; p < log.size();) {
        size_t e = log.find('\n', p);
        if (e == std::string::npos) {
            e = log.size();
        }
        n += log.compare(p, prefix.size(), prefix) == 0 ? 1 : 0;
        p = e + 1;
    }
    return n;
}

struct device_run {
    std::vector<float> out;
    int  n_region   = 0;     // "Adding stream at node attn_norm"
    int  n_launch   = 0;     // "Launching 3 streams at attn_norm"
    bool fork_slice = false; // a submitted graph holds the fork
    bool fork_join  = false; // that graph holds the join
};

// one run of the graph on a backend of its own: without an eval callback (mask < 0) or observing the nodes of mask
static device_run run_device(ggml_backend_dev_t dev, int mask, const std::string & id) {
    region_graph g;
    if (!g.in_order()) {
        setup_missing(id + ": the graph does not hold its nodes in order");
    }
    ggml_backend_t be = ggml_backend_dev_init(dev, nullptr);
    if (be == nullptr) {
        setup_missing(id + ": cannot make a backend of " + ggml_backend_dev_name(dev));
    }
    ggml_backend_t cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    if (cpu == nullptr) {
        setup_missing(id + ": no CPU backend");
    }
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(g.ctx, be);
    if (buf == nullptr) {
        setup_missing(id + ": cannot allocate the graph on " + ggml_backend_dev_name(dev));
    }
    std::vector<float> xv, wv[3];
    make_inputs(xv, wv);
    set_inputs(g, xv, wv);

    ggml_backend_t backends[2] = { be, cpu };
    ggml_backend_sched_t sched = ggml_backend_sched_new(backends, nullptr, 2, 64, false, true);
    if (sched == nullptr) {
        setup_missing(id + ": cannot make a scheduler");
    }
    slice_recorder r;
    if (mask >= 0) {
        for (int i = 0; i < N_NODES; ++i) {
            if (mask >> i & 1) {
                r.observed.insert(g.node[i]);
            }
        }
        ggml_backend_sched_set_eval_callback(sched, slice_recorder::cb, &r);
    }
    g_log.clear();
    const ggml_status st = ggml_backend_sched_graph_compute(sched, g.gf);
    ggml_backend_sched_synchronize(sched);
    if (st != GGML_STATUS_SUCCESS) {
        setup_missing(id + ": the scheduler did not compute the graph");
    }

    device_run res;
    res.n_region = count_lines(g_log, "Adding stream at node attn_norm ");
    res.n_launch = count_lines(g_log, "Launching 3 streams at attn_norm");
    if (!r.cur.empty()) {
        r.slices.push_back(r.cur);
    }
    for (const auto & s : r.slices) {
        const node_set nodes(s.begin(), s.end());
        if (nodes.count(g.node[0]) > 0) {
            res.fork_slice = true;
            res.fork_join  = nodes.count(g.node[JOIN]) > 0;
        }
    }
    res.out.resize(N_EMBD);
    ggml_backend_tensor_get(g.node[N_NODES - 1], res.out.data(), 0, N_EMBD*sizeof(float));

    ggml_backend_sched_free(sched);
    ggml_backend_buffer_free(buf);
    ggml_backend_free(cpu);
    ggml_backend_free(be);
    return res;
}

// An ordered product and an unrelated fork share one split. A later split can populate the same backend's event table.
static void ordered_cases(ggml_backend_dev_t dev, const device_run & ref) {
    if (g_list) {
        check(true, "ordered/mixed", "");
        check(true, "ordered/other", "");
        return;
    }
    auto * reg = ggml_backend_dev_backend_reg(dev);
    auto * gfx = (int (*)(ggml_backend_dev_t)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_dev_gfx1103");
    if (!gfx || gfx(dev) != 1) {
        setup_missing("ordered needs a native gfx1103 HIP backend");
    }

    region_graph g, other;
    constexpr int piece = 1024;
    ggml_tensor * w = ggml_new_tensor_2d(g.ctx, GGML_TYPE_BF16, N_EMBD, N_EMBD);
    ggml_tensor * x = ggml_new_tensor_2d(g.ctx, GGML_TYPE_F32, N_EMBD, 2*piece);
    ggml_tensor * y = ggml_mul_mat(g.ctx, w, x);
    if (!ggml_qwen4_mark_query(y, w, x, piece)) {
        setup_missing("cannot mark the ordered product");
    }
    ggml_set_output(y);
    ggml_build_forward_expand(g.gf, y);

    auto * be = ggml_backend_dev_init(dev, nullptr);
    auto * cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    if (!be || !cpu) {
        setup_missing("ordered: missing backend");
    }
    auto * buf = ggml_backend_alloc_ctx_tensors(g.ctx, be);
    auto * other_buf = ggml_backend_alloc_ctx_tensors(other.ctx, be);
    ggml_backend_t backends[] = { be, cpu };
    auto * sched = ggml_backend_sched_new(backends, nullptr, 2, 64, false, true);
    auto * later = ggml_backend_sched_new(backends, nullptr, 2, 64, false, true);
    if (!buf || !other_buf || !sched || !later) {
        setup_missing("ordered: allocation failed");
    }
    std::vector<float> xv, wv[3];
    make_inputs(xv, wv);
    set_inputs(g, xv, wv);
    std::vector<ggml_bf16_t> identity(N_EMBD*N_EMBD, ggml_fp32_to_bf16(0.0f));
    for (int i = 0; i < N_EMBD; ++i) {
        identity[i*N_EMBD + i] = ggml_fp32_to_bf16(1.0f);
    }
    std::vector<float> input(2*piece*N_EMBD), output(input.size()), fork(N_EMBD);
    for (size_t i = 0; i < input.size(); ++i) {
        input[i] = float(1 + i % 31) * (i < input.size()/2 ? 1.0f : -1.0f);
    }
    ggml_backend_tensor_set(w, identity.data(), 0, ggml_nbytes(w));
    ggml_backend_tensor_set(x, input.data(), 0, ggml_nbytes(x));
    g_log.clear();
    if (!ggml_backend_sched_alloc_graph(sched, g.gf) || ggml_backend_sched_get_n_splits(sched) != 1 ||
            ggml_backend_sched_get_tensor_backend(sched, y) != be) {
        setup_missing("ordered: expected a single HIP split");
    }
    for (bool second : { false, true }) {
        if (second) {
            g_log.clear();
            if (!ggml_backend_sched_alloc_graph(later, other.gf)) {
                setup_missing("ordered: cannot prepare the other split");
            }
        }
        const int regions = count_lines(g_log, "Adding stream at node attn_norm ");
        ggml_backend_tensor_memset(y, 0, 0, ggml_nbytes(y));
        if (ggml_backend_sched_graph_compute(sched, g.gf) != GGML_STATUS_SUCCESS) {
            setup_missing("ordered: cannot execute the mixed graph");
        }
        ggml_backend_tensor_get(y, output.data(), 0, ggml_nbytes(y));
        ggml_backend_tensor_get(g.node[N_NODES - 1], fork.data(), 0, N_EMBD*sizeof(float));
        check(regions == int(second) && count_lines(g_log, "Launching 3 streams at attn_norm") == 0 &&
                ref.out.size() == fork.size() && memcmp(ref.out.data(), fork.data(), N_EMBD*sizeof(float)) == 0 &&
                memcmp(input.data(), output.data(), ggml_nbytes(y)) == 0,
                second ? "ordered/other" : "ordered/mixed", "only the other split can create a region; both outputs match");
    }
    ggml_backend_sched_free(later);
    ggml_backend_sched_free(sched);
    ggml_backend_buffer_free(other_buf);
    ggml_backend_buffer_free(buf);
    ggml_backend_free(cpu);
    ggml_backend_free(be);
}

static void device_cases(const std::string & dev_name, bool ordered) {
    ggml_backend_dev_t dev = nullptr;
    if (!g_list) {
        const char * opt = getenv("GGML_CUDA_GRAPH_OPT");
        if (opt == nullptr || strcmp(opt, "1") != 0) {
            setup_missing("arm device needs GGML_CUDA_GRAPH_OPT=1");
        }
        if (getenv("GGML_CUDA_DISABLE_GRAPHS") != nullptr) {
            setup_missing("arm device needs the CUDA graphs on (GGML_CUDA_DISABLE_GRAPHS is set): graph_optimize makes regions only then");
        }
        ggml_backend_load_all();
        dev = ggml_backend_dev_by_name(dev_name.c_str());
        // gfx1103 is an integrated GPU (IGPU)
        if (dev == nullptr || (ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_GPU && ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_IGPU)) {
            setup_missing("no GPU device " + dev_name);
        }
        ggml_log_set(log_cb, nullptr);
    }

    device_run ref;
    if (!g_list) {
        ref = run_device(dev, -1, "dev/ref");
    }
    bool ref_ok = !ref.out.empty();
    for (float v : ref.out) {
        ref_ok = ref_ok && std::isfinite(v);
    }
    check(ref.n_region == 1, "dev/ref/region", "regions made at attn_norm: " + std::to_string(ref.n_region) + ", expected 1");
    check(ref.n_launch == 1, "dev/ref/launch", "launches at attn_norm without a callback: " + std::to_string(ref.n_launch) + ", expected 1");
    check(ref_ok, "dev/ref/out", "the output is finite");
    {
        std::vector<float> xv, wv[3];
        make_inputs(xv, wv);
        const int id_role[3] = { 0, 1, 2 };
        const std::vector<double> ans = known_answer(xv, wv, id_role);
        const double err = g_list ? 0.0 : answer_err(ref.out, ans);
        check(err <= answer_tol(ans), "dev/ref/answer", "the output against the known answer: " + fmt_err(err, answer_tol(ans)));
    }

    if (ordered) {
        ordered_cases(dev, ref);
        return;
    }

    for (int mask = 0; mask < N_MASKS; ++mask) {
        const std::string id = "dev/" + mask_id(mask);
        const bool want = (mask & ((1 << JOIN) - 1)) == 0;
        device_run d;
        if (!g_list) {
            d = run_device(dev, mask, id);
        }
        check(d.n_region == 1, id + "/region", "regions made at attn_norm: " + std::to_string(d.n_region) + ", expected 1");
        check(d.fork_slice && d.fork_join == want, id + "/slice",
                std::string("the submitted graph of the fork holds the join: ") + yes_no(d.fork_join) + ", expected " + yes_no(want));
        check(d.n_launch == (want ? 1 : 0), id + "/launch",
                "launches at attn_norm: " + std::to_string(d.n_launch) + ", expected " + (want ? "1" : "0"));
        check(!d.out.empty() && d.out.size() == ref.out.size() && memcmp(d.out.data(), ref.out.data(), d.out.size()*sizeof(float)) == 0,
                id + "/out", "the output is bit-equal to the run without a callback");
    }
}

int main(int argc, char ** argv) {
    std::string arm = "cpu";
    std::string dev_name = "ROCm0";
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--list") == 0) {
            g_list = true;
        } else if (strcmp(argv[i], "--arm") == 0 && i + 1 < argc) {
            arm = argv[++i];
        } else if (strcmp(argv[i], "--device") == 0 && i + 1 < argc) {
            dev_name = argv[++i];
        } else {
            setup_missing(std::string("unknown argument ") + argv[i]);
        }
    }
    if (arm == "device" || arm == "ordered") {
        device_cases(dev_name, arm == "ordered");
        if (!g_list) {
            printf("checks: %d executed, %d failed\n", n_checks, n_failed);
        }
        return g_list ? 0 : n_failed == 0 && n_checks > 0 ? 0 : 1;
    }
    if (arm != "cpu") {
        setup_missing("unknown arm " + arm);
    }
    hand_cases();
    known_answer_case();
    slice_cases();
    if (!g_list) {
        printf("checks: %d executed, %d failed\n", n_checks, n_failed);
    }
    return g_list ? 0 : n_failed == 0 && n_checks > 0 ? 0 : 1;
}
