// The score checks of the lightning indexer op: a backend counts the visible scores it computed (mask entry not -inf) and the
// non-finite ones among them, per backend (see ggml_backend_get_score_checks_t). Each case states its exact counts.
//
//   test-lightning-indexer-checks [--backend NAME]   (default: the CPU backend)
//
// Shapes of qwen4exp: 128-wide keys, 4 heads, the head weight 1/sqrt(128). 64 pools, 6 tokens; token t sees pools [0, nv[t]).
// Cases (K in F16, then Q8_0):
//   clean      finite data: 0 non-finite, every visible score examined
//   inf3       token 3 scores +inf on pools 2, 3, 4 (the top-k of 2 of that token's row keeps two of them), counted; pool 40 overflows
//              for token 2, which does not see it (masked, not counted)
//   inf3open   the same inputs with pool 40 visible to token 2: 183 visible, 4 counted (the masked case is not blind)
//   nan        the head weight 1 of token 4 is a NaN (all 64 visible scores of token 4 are NaN) and the mask entry of pool 7 of
//              token 5 is a NaN (that one score is NaN): 65 counted
//   two        two backends of the same device: the faults of one are not counted by the other; a second run adds up
// The counts are those of the scorer kind named by --kind (default "cpu"); a backend without the proc, with another kind set than its
// own (CPU: cpu; HIP: lightning, vec, kcmp_cold, kcmp_warm, wmma, cert, qsa_tok_list), a name twice or a non-finite count above the visible count
// fails. The program prints its check count; rc 1 if a check fails.
//
// Device arms (--arm NAME, for the gfx1103 HIP backend; each graph holds only the indexer ops, the TOP_K and views):
//   test-lightning-indexer-checks --arm e1a --backend ROCm0 --kind lightning   (the cases above on the device)
//   test-lightning-indexer-checks --arm e1b|e1c|e1d|m3|e2|e3|e5|e4 [--backend NAME] [--graphs on|off] [--dump FILE]
//   test-lightning-indexer-checks --arm selfcheck [--inject-fail] [--dump FILE]
//                                                      (host only: the locked counts against a host model of the scores, and the end
//                                                       rc of a dump; --inject-fail adds one failing check, a test of the rc only)
//   test-lightning-indexer-checks [--arm NAME] --list  (prints the check ids of the arm: no backend instance, device lookup or graph;
//                                                       the libraries are still loaded by the dynamic linker)
//   e1b  stock lightning tile kernel (kind lightning; 4 heads, 8 and 13 tokens, the fault in the tail tile); e1c the MMA kernel (16 heads)
//   e1d  one inf3 graph computed 5 times: after compute i the counts are i times those of one compute, with HIP graphs (--graphs on:
//        one warmup line and 4 uid reuse lines of GGML_CUDA_GRAPH_DEBUG=1, a reuse decision, not a proof of a physical replay) or
//        without (--graphs off, GGML_CUDA_DISABLE_GRAPHS=1)
//   m3   3 fresh backends whose first graph is read without an earlier read: exact counts
//   e2   qwen4.qsa_indexer vec (kind vec); e3 qwen4.qsa_kcompact (kcmp_cold, kcmp_warm); e5 qwen4.qsa_indexer_topk (cert)
//   e4   qwen4.qsa_indexer wmma (kind wmma, needs GGML_QWEN4_INDEXER_WMMA=1)
// Every check of an arm runs also when an earlier one fails, so an arm always prints the same check ids ("PASS <id> | text").
// A missing device, a backend or tensors that cannot be made, a switched-off kernel or a wrong environment for the arm prints INVALID
// and returns 3 (1 with the footer when a check had failed before). A --dump file that cannot be written prints INVALID after the
// footer: rc 3, or 1 when a check failed (a FAIL stays a FAIL; the picks of that run are not usable).

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "ggml-kperf.h"
#include "ggml-qwen4-qsa.h"
#include "../ggml/src/ggml-impl.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <random>
#include <set>
#include <string>
#include <vector>

namespace {

constexpr int N_EMBD = 128;
constexpr int N_HEAD = 4;
constexpr int N_POOL = 64;
constexpr int N_TOK  = 6;
constexpr int N_TOP  = 2;
constexpr int NV[N_TOK] = { 0, 5, 16, 33, 64, 64 };

int n_checks = 0;
int n_failed = 0;

bool g_list = false; // print the check ids, load no backend, compute nothing

// a missing setup (no device, a backend that cannot be made, a wrong environment) is no result: INVALID, rc 3
// a FAIL already seen is kept: then the footer of the checks so far and rc 1
[[noreturn]] void setup_missing(const std::string & why) {
    printf("INVALID %s\n", why.c_str());
    if (n_failed > 0) {
        printf("checks: %d executed, %d failed\n", n_checks, n_failed);
    }
    fflush(stdout);
    exit(n_failed > 0 ? 1 : 3);
}

ggml_backend_t new_backend(ggml_backend_dev_t dev) {
    ggml_backend_t be = ggml_backend_dev_init(dev, nullptr);
    if (be == nullptr) {
        setup_missing(std::string("cannot make a backend of ") + ggml_backend_dev_name(dev));
    }
    return be;
}

void check(bool ok, const std::string & id, const std::string & what) {
    if (g_list) {
        printf("LIST e1a/%s\n", id.c_str());
        return;
    }
    n_checks++;
    n_failed += ok ? 0 : 1;
    printf("%s e1a/%s | %s\n", ok ? "PASS" : "FAIL", id.c_str(), what.c_str());
}

std::string g_kind = "cpu";

struct counts {
    int64_t visible   = 0;
    int64_t nonfinite = 0;
    bool    ok        = false; // the backend gives exactly its kind set (CPU: cpu; HIP: the 7 kinds), each read completely
};

// the kinds a backend gives: the CPU backend one, the HIP backend seven (the six scorer kinds and the list faults of qwen4.qsa_tok)
const std::set<std::string> & kinds_of(const std::string & kind) {
    static const std::set<std::string> cpu = { "cpu" };
    static const std::set<std::string> hip = { "lightning", "vec", "kcmp_cold", "kcmp_warm", "wmma", "cert", "qsa_tok_list" };
    return kind == "cpu" ? cpu : hip;
}

counts read_checks(ggml_backend_t backend) {
    counts c;
    if (backend == nullptr) {
        return c;
    }
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend));
    auto * fn = (ggml_backend_get_score_checks_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_get_score_checks");
    if (fn == nullptr) {
        return c;
    }
    constexpr int cap = 16;
    const char * names[cap] = {};
    int64_t vis[cap];
    int64_t bad[cap];
    std::fill(vis, vis + cap, INT64_MIN); // a slot the getter does not fill reads as invalid
    std::fill(bad, bad + cap, INT64_MIN);
    const int n = fn(backend, names, vis, bad, cap);
    if (n < 1 || n > cap) {
        return c;
    }
    std::set<std::string> seen;
    for (int i = 0; i < n; ++i) {
        if (names[i] == nullptr || !seen.insert(names[i]).second || bad[i] < 0 || bad[i] > vis[i]) {
            return c;
        }
        if (g_kind == names[i]) {
            c.visible   = vis[i];
            c.nonfinite = bad[i];
        } else if (vis[i] != 0 || bad[i] != 0) {
            return c; // the other kinds of the backend count exactly 0 in these cases
        }
    }
    c.ok = seen == kinds_of(g_kind);
    return c;
}

struct inputs {
    std::vector<float> q;    // [N_EMBD, N_HEAD, N_TOK]
    std::vector<float> k;    // [N_EMBD, 1, N_POOL]
    std::vector<float> w;    // [N_HEAD, N_TOK]
    std::vector<ggml_fp16_t> m; // [N_POOL, N_TOK]
};

inputs make_inputs(const std::string & kind) {
    inputs in;
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> u(-1.0f, 1.0f);
    in.q.resize(N_EMBD*N_HEAD*N_TOK);
    in.k.resize(N_EMBD*N_POOL);
    for (auto & v : in.q) { v = u(rng); }
    for (auto & v : in.k) { v = 0.5f*u(rng); }
    in.w.assign(N_HEAD*N_TOK, 1.0f/sqrtf((float) N_EMBD));
    in.m.resize(N_POOL*N_TOK);
    for (int t = 0; t < N_TOK; ++t) {
        for (int p = 0; p < N_POOL; ++p) {
            in.m[t*N_POOL + p] = ggml_fp32_to_fp16(p < NV[t] ? 0.0f : -INFINITY);
        }
    }
    if (kind == "inf3") {
        // dimension 5: a large key value in pools 2, 3, 4 and 40, a huge query value in every head of token 3 (sees 0..32) and
        // token 2 (sees 0..15): q*k = +inf for those pairs, for token 3 visible on pools 2, 3, 4, for token 2 only on pool 40, masked
        for (int p : { 2, 3, 4 }) {
            in.k[p*N_EMBD + 5] = 60000.0f;
        }
        in.k[40*N_EMBD + 6] = 60000.0f;
        for (int h = 0; h < N_HEAD; ++h) {
            in.q[(3*N_HEAD + h)*N_EMBD + 5] = 1e35f;
            in.q[(2*N_HEAD + h)*N_EMBD + 6] = 1e35f;
        }
    } else if (kind == "inf3open") {
        in = make_inputs("inf3");
        in.m[2*N_POOL + 40] = ggml_fp32_to_fp16(0.0f);
    } else if (kind == "nan") {
        uint32_t nbits = 0xffc00000u; // a negative quiet NaN
        float nan_neg;
        memcpy(&nan_neg, &nbits, sizeof(nan_neg));
        in.w[4*N_HEAD + 1] = nan_neg;
        in.m[5*N_POOL + 7] = ggml_fp32_to_fp16(NAN);
    }
    return in;
}

struct result {
    std::vector<float>   score; // [N_POOL, N_TOK]
    std::vector<int32_t> top;   // [N_TOP, N_TOK]
};

// one graph: the scores, and with top_row >= 0 the top-k of that token's row only (a row with a NaN has no order for the sort)
bool run_case(ggml_backend_t backend, ggml_type type_k, const inputs & in, result & res, int top_row = -1) {
    if (g_list || backend == nullptr) {
        return false;
    }
    ggml_init_params ip = { 16*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    ggml_context_ptr ctx(ggml_init(ip));
    ggml_tensor * q = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F32, N_EMBD, N_HEAD, N_TOK, 1);
    ggml_tensor * k = ggml_new_tensor_4d(ctx.get(), type_k, N_EMBD, 1, N_POOL, 1);
    ggml_tensor * w = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F32, N_HEAD, N_TOK, 1, 1);
    ggml_tensor * m = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F16, N_POOL, N_TOK, 1, 1);
    ggml_tensor * s = ggml_lightning_indexer(ctx.get(), q, k, w, m);
    ggml_tensor * t = top_row >= 0 ? ggml_top_k(ctx.get(), ggml_view_2d(ctx.get(), s, N_POOL, 1, s->nb[1], top_row*s->nb[1]), N_TOP) : nullptr;
    ggml_cgraph * gf = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(gf, s);
    if (t) {
        ggml_build_forward_expand(gf, t);
    }
    for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
        const ggml_op op = ggml_graph_node(gf, i)->op;
        if (op != GGML_OP_LIGHTNING_INDEXER && op != GGML_OP_TOP_K && op != GGML_OP_VIEW) {
            printf("graph node %s is not an indexer op: not computed\n", ggml_op_desc(ggml_graph_node(gf, i)));
            return false;
        }
    }
    for (ggml_tensor * node : { s, t }) {
        if (node != nullptr && !ggml_backend_supports_op(backend, node)) {
            printf("the backend does not support %s\n", ggml_op_desc(node));
            return false;
        }
    }
    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), backend));
    if (!buf) {
        setup_missing("cannot allocate the tensors of a case");
    }
    ggml_backend_tensor_set(q, in.q.data(), 0, ggml_nbytes(q));
    if (type_k == GGML_TYPE_F32) {
        ggml_backend_tensor_set(k, in.k.data(), 0, ggml_nbytes(k));
    } else {
        std::vector<uint8_t> kq(ggml_nbytes(k));
        ggml_quantize_chunk(type_k, in.k.data(), kq.data(), 0, N_POOL, N_EMBD, nullptr);
        ggml_backend_tensor_set(k, kq.data(), 0, kq.size());
    }
    ggml_backend_tensor_set(w, in.w.data(), 0, ggml_nbytes(w));
    ggml_backend_tensor_set(m, in.m.data(), 0, ggml_nbytes(m));
    if (ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS) {
        return false;
    }
    ggml_backend_synchronize(backend);
    res.score.resize(N_POOL*N_TOK);
    res.top.assign(N_TOP, -1);
    ggml_backend_tensor_get(s, res.score.data(), 0, ggml_nbytes(s));
    if (t) {
        ggml_backend_tensor_get(t, res.top.data(), 0, ggml_nbytes(t));
    }
    return true;
}

bool nonfinite(float v) {
    uint32_t b;
    memcpy(&b, &v, sizeof(b));
    return (b & 0x7f800000u) == 0x7f800000u;
}

int64_t n_visible_all() {
    int64_t n = 0;
    for (int t = 0; t < N_TOK; ++t) {
        n += NV[t];
    }
    return n;
}

// the counts of one run of a case on a fresh backend, against the expected visible and non-finite counts
void check_case(ggml_backend_dev_t dev, ggml_type type_k, const std::string & kind, int64_t exp_vis, int64_t exp_bad) {
    const std::string tag = std::string(ggml_type_name(type_k)) + " " + kind;
    const std::string id  = std::string(ggml_type_name(type_k)) + "-" + kind + "/";
    ggml_backend_ptr be(g_list ? nullptr : new_backend(dev));
    const counts c0 = read_checks(be.get());
    result res;
    const bool ran = run_case(be.get(), type_k, make_inputs(kind), res, kind == "inf3" ? 3 : -1);
    check(ran, id + "computes", tag + ": the graph computes");
    if (!ran) {
        res.score.assign(N_POOL*N_TOK, 0.0f);
        res.top.assign(N_TOP, -1);
    }
    const counts c1 = read_checks(be.get());
    check(c0.ok && c1.ok && c0.visible == 0 && c0.nonfinite == 0, id + "before0", tag + ": the backend has the score checks of kind " + g_kind + ", 0 before the first graph");
    char buf[256];
    snprintf(buf, sizeof(buf), ": visible %lld (expected %lld), non-finite %lld (expected %lld)", (long long) c1.visible,
        (long long) exp_vis, (long long) c1.nonfinite, (long long) exp_bad);
    check(ran && c1.ok && c1.visible == exp_vis, id + "visible", tag + ": visible count" + buf);
    check(ran && c1.ok && c1.nonfinite == exp_bad, id + "nonfinite", tag + ": non-finite count" + buf);
    // the scores the counts describe: the non-finite visible scores in the output
    const inputs in = make_inputs(kind);
    int64_t out_bad = 0;
    for (int t = 0; t < N_TOK; ++t) {
        for (int p = 0; p < N_POOL; ++p) {
            const float mv = ggml_fp16_to_fp32(in.m[t*N_POOL + p]);
            out_bad += mv != -INFINITY && nonfinite(res.score[t*N_POOL + p]);
        }
    }
    check(ran && out_bad == exp_bad, id + "output", tag + ": the output holds as many non-finite visible scores (" + std::to_string(out_bad) + ")");
    if (kind == "inf3") {
        // token 3: pools 2, 3, 4 are +inf, the top-2 takes two of them, the third is a counted fault outside the picks
        const int32_t * top3 = res.top.data();
        int n_in = 0;
        for (int p : { 2, 3, 4 }) {
            const float v = res.score[3*N_POOL + p];
            n_in += (top3[0] == p || top3[1] == p) ? 1 : 0;
            check(ran && std::isinf(v) && v > 0, id + "pool" + std::to_string(p) + "-inf", tag + ": token 3 pool " + std::to_string(p) + " scores +inf");
        }
        check(ran && n_in == 2, id + "top2", tag + ": the top-2 of token 3 holds 2 of the 3 +inf pools (" + std::to_string(top3[0]) + ", " +
            std::to_string(top3[1]) + "): one counted +inf pool is not picked");
        // token 2 does not see pool 40: its overflow there is no fault (written as NaN or -inf, never counted)
        const float v40 = res.score[2*N_POOL + 40];
        check(ran && nonfinite(v40), id + "pool40-masked", tag + ": token 2 pool 40 (masked) is not finite in the output and not counted");
    }
}

// ---- device arms ----

constexpr int IDX_DIM = 128;

FILE * g_dump = nullptr;  // the picks of the cert cases, for a bit-equal compare against another library
bool g_dump_err = false;
bool g_inject_fail = false; // --inject-fail: the selfcheck arm adds one failing check (tests the end rc)

// a check of a device arm: a stable id and a text with the values
void check_id(bool ok, const std::string & id, const std::string & text) {
    if (g_list) {
        printf("LIST %s\n", id.c_str());
        return;
    }
    n_checks++;
    n_failed += ok ? 0 : 1;
    printf("%s %s | %s\n", ok ? "PASS" : "FAIL", id.c_str(), text.c_str());
}

std::string fmt_counts(int64_t vis, int64_t bad, int64_t exp_vis, int64_t exp_bad) {
    char buf[160];
    snprintf(buf, sizeof(buf), "visible %lld (expected %lld), non-finite %lld (expected %lld)", (long long) vis, (long long) exp_vis,
        (long long) bad, (long long) exp_bad);
    return buf;
}

// all kinds of a backend: exactly the 7 kinds of the HIP backend, names not null and unique, 0 <= non-finite <= visible per kind
struct kind_counts {
    bool ok = false;
    std::map<std::string, std::pair<int64_t, int64_t>> c;

    int64_t vis(const std::string & k) const { auto it = c.find(k); return it == c.end() ? -1 : it->second.first; }
    int64_t bad(const std::string & k) const { auto it = c.find(k); return it == c.end() ? -1 : it->second.second; }
    bool has(const std::vector<std::string> & ks) const {
        for (const auto & k : ks) {
            if (c.find(k) == c.end()) {
                return false;
            }
        }
        return ok;
    }
    // every kind not in ks counts exactly 0 visible and 0 non-finite
    bool others_zero(const std::vector<std::string> & ks) const {
        for (const auto & e : c) {
            if (std::find(ks.begin(), ks.end(), e.first) == ks.end() && (e.second.first != 0 || e.second.second != 0)) {
                return false;
            }
        }
        return ok;
    }
    int n_others(const std::vector<std::string> & ks) const {
        int n = 0;
        for (const auto & e : c) {
            n += std::find(ks.begin(), ks.end(), e.first) == ks.end() && (e.second.first != 0 || e.second.second != 0);
        }
        return n;
    }
    bool all_zero() const { return others_zero({}); }
};

kind_counts read_all(ggml_backend_t backend) {
    kind_counts r;
    if (backend == nullptr) {
        return r;
    }
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend));
    auto * fn = (ggml_backend_get_score_checks_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_get_score_checks");
    if (fn == nullptr) {
        return r;
    }
    constexpr int cap = 16;
    const char * names[cap] = {};
    int64_t vis[cap];
    int64_t bad[cap];
    std::fill(vis, vis + cap, INT64_MIN); // a slot the getter does not fill reads as invalid
    std::fill(bad, bad + cap, INT64_MIN);
    const int n = fn(backend, names, vis, bad, cap);
    if (n < 1 || n > cap) {
        return r;
    }
    std::set<std::string> seen;
    for (int i = 0; i < n; ++i) {
        if (names[i] == nullptr || r.c.count(names[i]) != 0 || bad[i] < 0 || bad[i] > vis[i]) {
            return r;
        }
        r.c[names[i]] = { vis[i], bad[i] };
        seen.insert(names[i]);
    }
    r.ok = seen == kinds_of("lightning");
    return r;
}

enum op_kind { OP_LI, OP_VEC, OP_KCMP, OP_TOPK };

// inputs of one case; token t sees pools [p0[t], p0[t] + nv[t]) unless the F16 mask is changed afterwards
struct fx {
    int n_head = 4;
    int n_tok  = 6;
    int n_pool = 64;
    int k_top  = 0;
    ggml_type type_k = GGML_TYPE_F16;
    bool range = false;
    std::vector<int> nv;
    std::vector<int> p0;
    std::vector<float> q;          // [IDX_DIM, n_head, n_tok]
    std::vector<float> k;          // [IDX_DIM, n_pool] rows of the key table
    std::vector<float> w;          // [n_head, n_tok]
    std::vector<ggml_fp16_t> m;    // [n_pool, n_tok] (F16 mask)
    std::vector<int32_t> cells;    // [n_pool] row of each pool in the key table

    float & qv(int t, int h, int d) { return q[(size_t(t)*n_head + h)*IDX_DIM + d]; }
    float & kv(int p, int d) { return k[size_t(p)*IDX_DIM + d]; }
    void set_k(std::initializer_list<int> pools, int d, float v) { for (int p : pools) { kv(p, d) = v; } }
    void set_q(int t, int d, float v) { for (int h = 0; h < n_head; ++h) { qv(t, h, d) = v; } }
    void set_m(int t, int p, float v) { m[size_t(t)*n_pool + p] = ggml_fp32_to_fp16(v); }
    float mask(int t, int p) const {
        if (range) {
            return p >= p0[t] && p < p0[t] + nv[t] ? 0.0f : -INFINITY;
        }
        return ggml_fp16_to_fp32(m[size_t(t)*n_pool + p]);
    }
    bool visible(int t, int p) const { return mask(t, p) != -INFINITY; }
    int n_visible(int t) const {
        int n = 0;
        for (int p = 0; p < n_pool; ++p) {
            n += visible(t, p);
        }
        return n;
    }
};

fx make_fx(int n_head, int n_pool, const std::vector<int> & nv, ggml_type type_k, bool range = false, const std::vector<int> & p0 = {}) {
    fx f;
    f.n_head = n_head;
    f.n_tok  = int(nv.size());
    f.n_pool = n_pool;
    f.type_k = type_k;
    f.range  = range;
    f.nv     = nv;
    f.p0     = p0.empty() ? std::vector<int>(nv.size(), 0) : p0;
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> u(-1.0f, 1.0f);
    f.q.resize(size_t(IDX_DIM)*n_head*f.n_tok);
    f.k.resize(size_t(IDX_DIM)*n_pool);
    for (auto & v : f.q) { v = u(rng); }
    for (auto & v : f.k) { v = 0.5f*u(rng); }
    f.w.assign(size_t(n_head)*f.n_tok, 1.0f/sqrtf((float) IDX_DIM));
    f.m.resize(size_t(n_pool)*f.n_tok);
    for (int t = 0; t < f.n_tok; ++t) {
        for (int p = 0; p < n_pool; ++p) {
            f.set_m(t, p, p >= f.p0[t] && p < f.p0[t] + nv[t] ? 0.0f : -INFINITY);
        }
    }
    f.cells.resize(n_pool);
    for (int p = 0; p < n_pool; ++p) {
        f.cells[p] = p;
    }
    return f;
}

float nan_neg() {
    const uint32_t nbits = 0xffc00000u; // a negative quiet NaN
    float v;
    memcpy(&v, &nbits, sizeof(v));
    return v;
}

struct run_out {
    bool ok = false;
    std::vector<float>   score;  // [n_pool, n_tok]
    std::vector<float>   score2; // kcmp: the second run
    std::vector<int32_t> picks;  // [k_top, n_tok]
};

int g_graphs     = 0; // graphs built by the arm
int g_graphs_bad = 0; // graphs with a node outside the indexer ops

bool allowed_node(const ggml_tensor * t) {
    switch (t->op) {
        case GGML_OP_LIGHTNING_INDEXER:
        case GGML_OP_TOP_K:
        case GGML_OP_VIEW:
            return true;
        case GGML_OP_CUSTOM:
#ifdef GGML_HIP_GFX1103_FAST
            return ggml_qwen4_is_qsa_indexer(t) || ggml_qwen4_is_qsa_indexer_kcmp(t) || ggml_qwen4_is_qsa_indexer_topk(t);
#else
            return false;
#endif // GGML_HIP_GFX1103_FAST
        default:
            return false;
    }
}

// false (the graph is not computed) when a node is not one of the indexer ops, the TOP_K or a view
bool note_graph(ggml_cgraph * gf) {
    g_graphs++;
    for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
        if (!allowed_node(ggml_graph_node(gf, i))) {
            g_graphs_bad++;
            printf("graph node %s (%s) is not an indexer op: not computed\n", ggml_graph_node(gf, i)->name, ggml_op_desc(ggml_graph_node(gf, i)));
            return false;
        }
    }
    return true;
}

void upload_k(ggml_tensor * t, const fx & f) {
    const int64_t n_rows = ggml_nelements(t)/IDX_DIM;
    if (t->type == GGML_TYPE_F16) {
        std::vector<ggml_fp16_t> h(size_t(n_rows)*IDX_DIM);
        ggml_fp32_to_fp16_row(f.k.data(), h.data(), int64_t(h.size()));
        ggml_backend_tensor_set(t, h.data(), 0, ggml_nbytes(t));
    } else {
        std::vector<uint8_t> kq(ggml_nbytes(t));
        ggml_quantize_chunk(t->type, f.k.data(), kq.data(), 0, n_rows, IDX_DIM, nullptr);
        ggml_backend_tensor_set(t, kq.data(), 0, kq.size());
    }
}

// one graph of one indexer op on the backend; with n_runs 2 (kcmp) the second run has pool_slot[p] = p (warm), the first -2 - p (cold);
// uid != 0 is set on the graph (what ggml_backend_sched sets for a reused graph), runs > 1 recompute the same graph
run_out run_op(ggml_backend_t backend, const fx & f, op_kind op, int n_runs = 1, uint64_t uid = 0, std::vector<kind_counts> * per_run = nullptr) {
    run_out r;
    if (g_list || backend == nullptr) {
        return r;
    }
    ggml_init_params ip = { 32*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    ggml_context_ptr ctx(ggml_init(ip));
    ggml_context * c = ctx.get();
    ggml_tensor * q = ggml_new_tensor_4d(c, GGML_TYPE_F32, IDX_DIM, f.n_head, f.n_tok, 1);
    ggml_tensor * w = ggml_new_tensor_4d(c, GGML_TYPE_F32, f.n_head, f.n_tok, 1, 1);
    ggml_tensor * m = f.range ? ggml_new_tensor_4d(c, GGML_TYPE_I32, 2, f.n_tok, 1, 1) : ggml_new_tensor_4d(c, GGML_TYPE_F16, f.n_pool, f.n_tok, 1, 1);
    ggml_tensor * k = nullptr;
    ggml_tensor * cells = nullptr;
    ggml_tensor * slot = nullptr;
    ggml_tensor * out = nullptr;
    if (op == OP_LI) {
        k = ggml_new_tensor_4d(c, f.type_k, IDX_DIM, 1, f.n_pool, 1);
        out = f.range ? nullptr : ggml_lightning_indexer(c, q, k, w, m);
    } else {
        int n_rows = 0;
        for (int32_t cell : f.cells) {
            n_rows = std::max(n_rows, cell + 1);
        }
        k = ggml_new_tensor_2d(c, f.type_k, IDX_DIM, n_rows);
        cells = ggml_new_tensor_1d(c, GGML_TYPE_I32, f.n_pool);
        // the qwen4.qsa_* ops are in the library only in a gfx1103 HIP build (ggml/src/ggml-hip/CMakeLists.txt); elsewhere out stays
        // nullptr: the case is not made
#ifdef GGML_HIP_GFX1103_FAST
        if (op == OP_VEC) {
            out = ggml_qwen4_try_qsa_indexer(c, q, k, cells, w, m);
        } else if (op == OP_KCMP) {
            ggml_tensor * cmp_qs = ggml_new_tensor_2d(c, GGML_TYPE_I8, IDX_DIM, f.n_pool);
            ggml_tensor * cmp_d  = ggml_new_tensor_2d(c, GGML_TYPE_F16, IDX_DIM/32, f.n_pool);
            slot = ggml_new_tensor_1d(c, GGML_TYPE_I32, f.n_pool);
            out = ggml_qwen4_try_qsa_indexer_kcmp(c, q, k, cells, w, m, cmp_qs, cmp_d, slot);
        } else {
            out = ggml_qwen4_try_qsa_indexer_topk(c, q, k, cells, w, m, f.k_top);
        }
#endif // GGML_HIP_GFX1103_FAST
    }
    if (out == nullptr) {
        // a qwen4.qsa_* builder that makes no op (not in this build, switched off, or a layout it refuses) gives no result: INVALID, not
        // a failed compute
        if (op != OP_LI) {
            setup_missing("the qwen4.qsa_* op of the case is not made (not in this build, switched off or a layout it refuses)");
        }
        printf("the op of the case is not made (switched off or a layout it refuses)\n");
        return r;
    }
    ggml_cgraph * gf = ggml_new_graph(c);
    ggml_build_forward_expand(gf, out);
    gf->uid = uid;
    if (!note_graph(gf)) {
        return r;
    }
    if (!ggml_backend_supports_op(backend, out)) {
        printf("the backend does not support %s\n", ggml_op_desc(out));
        return r;
    }
    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(c, backend));
    if (!buf) {
        setup_missing("cannot allocate the tensors of a case");
    }
    ggml_backend_buffer_clear(buf.get(), 0);
    ggml_backend_tensor_set(q, f.q.data(), 0, ggml_nbytes(q));
    ggml_backend_tensor_set(w, f.w.data(), 0, ggml_nbytes(w));
    if (f.range) {
        std::vector<int32_t> rm(2*f.n_tok);
        for (int t = 0; t < f.n_tok; ++t) {
            rm[2*t + 0] = f.p0[t];
            rm[2*t + 1] = f.nv[t];
        }
        ggml_backend_tensor_set(m, rm.data(), 0, ggml_nbytes(m));
    } else {
        ggml_backend_tensor_set(m, f.m.data(), 0, ggml_nbytes(m));
    }
    upload_k(k, f);
    if (cells) {
        ggml_backend_tensor_set(cells, f.cells.data(), 0, ggml_nbytes(cells));
    }
    r.ok = true;
    for (int i = 0; i < n_runs; ++i) {
        if (slot) {
            std::vector<int32_t> codes(f.n_pool);
            for (int p = 0; p < f.n_pool; ++p) {
                codes[p] = i == 0 ? -2 - p : p;
            }
            ggml_backend_tensor_set(slot, codes.data(), 0, ggml_nbytes(slot));
        }
        r.ok = r.ok && ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS;
        ggml_backend_synchronize(backend);
        if (per_run) {
            per_run->push_back(read_all(backend));
        }
        if (op == OP_TOPK) {
            r.picks.resize(size_t(f.k_top)*f.n_tok);
            ggml_backend_tensor_get(out, r.picks.data(), 0, ggml_nbytes(out));
        } else {
            auto & s = i == 0 ? r.score : r.score2;
            s.resize(size_t(f.n_pool)*f.n_tok);
            ggml_backend_tensor_get(out, s.data(), 0, ggml_nbytes(out));
        }
    }
    return r;
}

// the non-finite visible scores of an output
int64_t out_nonfinite(const fx & f, const std::vector<float> & s) {
    if (s.size() != size_t(f.n_pool)*f.n_tok) {
        return -1;
    }
    int64_t n = 0;
    for (int t = 0; t < f.n_tok; ++t) {
        for (int p = 0; p < f.n_pool; ++p) {
            n += f.visible(t, p) && nonfinite(s[size_t(t)*f.n_pool + p]);
        }
    }
    return n;
}

// every row has exactly min(nv, k) distinct valid IDs (visible own pools), the other entries are -1
std::string picks_invalid(const fx & f, const std::vector<int32_t> & picks) {
    if (picks.size() != size_t(f.k_top)*f.n_tok) {
        return "no picks";
    }
    for (int t = 0; t < f.n_tok; ++t) {
        std::set<int32_t> ids;
        int n_fill = 0;
        for (int i = 0; i < f.k_top; ++i) {
            const int32_t id = picks[size_t(t)*f.k_top + i];
            if (id == -1) {
                n_fill++;
            } else if (id < 0 || id >= f.n_pool || !f.visible(t, id) || !ids.insert(id).second) {
                return "row " + std::to_string(t) + ": entry " + std::to_string(i) + " = " + std::to_string(id) + " is foreign, masked or a duplicate";
            }
        }
        const int want = std::min(f.n_visible(t), f.k_top);
        if (int(ids.size()) != want || n_fill != f.k_top - want) {
            return "row " + std::to_string(t) + ": " + std::to_string(ids.size()) + " valid IDs, " + std::to_string(n_fill) + " fill, expected " +
                std::to_string(want);
        }
    }
    return "";
}

std::set<int32_t> row_picks(const fx & f, const std::vector<int32_t> & picks, int t) {
    std::set<int32_t> s;
    if (picks.size() == size_t(f.k_top)*f.n_tok) {
        for (int i = 0; i < f.k_top; ++i) {
            s.insert(picks[size_t(t)*f.k_top + i]);
        }
    }
    return s;
}

// one line per cert case: the id, the rows, k, then the IDs row by row in the order the op wrote them (the op output is unordered within
// a row: a comparison takes each row as a set)
void dump_picks(const std::string & id, const fx & f, const std::vector<int32_t> & picks) {
    if (g_dump == nullptr) {
        return;
    }
    g_dump_err = g_dump_err || fprintf(g_dump, "%s %d %d", id.c_str(), f.n_tok, f.k_top) < 0;
    for (int32_t v : picks) {
        g_dump_err = g_dump_err || fprintf(g_dump, " %08x", (uint32_t) v) < 0;
    }
    g_dump_err = g_dump_err || fprintf(g_dump, "\n") < 0;
}

struct extra_check {
    std::string name;
    std::function<std::pair<bool, std::string>(const fx &, const run_out &)> fn;
};

// one case on a fresh backend: computes, kinds present and 0 before, visible and non-finite counts of its kind, other kinds 0, and the
// output (the non-finite visible scores, or the validity of the picks)
void std_case(ggml_backend_dev_t dev, const std::string & id, const fx & f, op_kind op, const std::string & kind, int64_t exp_vis,
        int64_t exp_bad, const std::vector<extra_check> & extra = {}) {
    if (g_list) {
        printf("CASE %s kind=%s vis=%lld bad=%lld rows=%d k=%d\n", id.c_str(), kind.c_str(), (long long) exp_vis, (long long) exp_bad,
            op == OP_TOPK ? f.n_tok : 0, op == OP_TOPK ? f.k_top : 0);
    }
    ggml_backend_ptr be(g_list ? nullptr : new_backend(dev));
    const kind_counts c0 = read_all(be.get());
    const run_out r = run_op(be.get(), f, op);
    const kind_counts c1 = read_all(be.get());
    check_id(r.ok, id + "/computes", "the graph computes");
    check_id(c0.has({ kind }) && c0.all_zero(), id + "/before0", "the backend has the score checks of kind " + kind + ", all 0 before the first graph");
    const std::string counts = fmt_counts(c1.vis(kind), c1.bad(kind), exp_vis, exp_bad);
    check_id(c1.has({ kind }) && c1.vis(kind) == exp_vis, id + "/visible", kind + ": " + counts);
    check_id(c1.has({ kind }) && c1.bad(kind) == exp_bad, id + "/nonfinite", kind + ": " + counts);
    check_id(c1.others_zero({ kind }), id + "/others0", "the other kinds count nothing (" + std::to_string(c1.n_others({ kind })) + " kinds with counts)");
    if (op == OP_TOPK) {
        const std::string why = picks_invalid(f, r.picks);
        check_id(r.ok && why.empty(), id + "/picks", "every row holds min(nv, k) distinct visible IDs and -1 fill" + (why.empty() ? "" : ": " + why));
        dump_picks(id, f, r.picks);
    } else {
        const int64_t n = out_nonfinite(f, r.score);
        check_id(r.ok && n == exp_bad, id + "/output", "the output holds " + std::to_string(n) + " non-finite visible scores");
    }
    for (const auto & e : extra) {
        const auto res = r.ok ? e.fn(f, r) : std::make_pair(false, std::string("not computed"));
        check_id(res.first, id + "/" + e.name, res.second);
    }
}

extra_check hold(int t, std::vector<int32_t> pools, bool want) {
    std::string name = want ? "hold" : "miss";
    for (int32_t p : pools) {
        name += "-" + std::to_string(p);
    }
    return { name, [t, pools, want](const fx & f, const run_out & r) {
        const auto s = row_picks(f, r.picks, t);
        bool ok = true;
        for (int32_t p : pools) {
            ok = ok && (s.count(p) != 0) == want;
        }
        return std::make_pair(ok, std::string("row ") + std::to_string(t) + (want ? " picks hold the pools" : " picks miss the pools"));
    } };
}

// the picks of every row, compared as a SET (the op writes them unordered), are exactly the given IDs and -1
extra_check exact_picks(std::function<std::set<int32_t>(const fx &, int)> want) {
    return { "exact", [want](const fx & f, const run_out & r) {
        for (int t = 0; t < f.n_tok; ++t) {
            std::set<int32_t> w = want(f, t);
            if (int(w.size()) < f.k_top) {
                w.insert(-1);
            }
            if (row_picks(f, r.picks, t) != w) {
                return std::make_pair(false, "row " + std::to_string(t) + " picks other IDs");
            }
        }
        return std::make_pair(true, std::string("every row picks the expected ID set (order not compared)"));
    } };
}

// ---- the cases (locked counts) ----

const std::vector<int> NV8  = { 0, 5, 16, 33, 64, 64, 1, 2 };                         // 185
const std::vector<int> NV13 = { 0, 5, 16, 33, 64, 64, 1, 2, 3, 63, 64, 10, 40 };     // 365
const std::vector<int> NV6V = { 0, 5, 16, 33, 64, 64 };                               // 182

// inf3 of the CPU cases: k[2, 3, 4][5] = 60000 and q[3][*][5] = 1e35 (visible +inf x3); k[40][6] = 60000 and q[2][*][6] = 1e35 (masked)
void add_inf3(fx & f) {
    f.set_k({ 2, 3, 4 }, 5, 60000.0f);
    f.set_q(3, 5, 1e35f);
    f.set_k({ 40 }, 6, 60000.0f);
    f.set_q(2, 6, 1e35f);
}

// +inf in F16 keys 2, 3, 4 at dimension 5, query 1 there for token 3 and 0 for the others (0 x inf = NaN in the dot, ReLU -> 0)
void add_kinf(fx & f) {
    f.set_k({ 2, 3, 4 }, 5, INFINITY);
    for (int t = 0; t < f.n_tok; ++t) {
        f.set_q(t, 5, t == 3 ? 1.0f : 0.0f);
    }
}

void add_nan(fx & f) {
    f.w[size_t(4)*f.n_head + 1] = nan_neg();
    f.set_m(5, 7, NAN);
}

struct case_def {
    std::string id;
    fx f;
    op_kind op;
    std::string kind;
    int64_t vis;
    int64_t bad;
    int model;  // host model of the scores: 0 F32 queries, 1 F16 queries and keys (wmma / MMA); -1 cert (no score output)
    std::vector<extra_check> extra;
};

std::vector<case_def> cases_e1() {
    std::vector<case_def> v;
    for (ggml_type t : { GGML_TYPE_F16, GGML_TYPE_Q8_0 }) {
        const std::string tn = ggml_type_name(t);
        fx clean8 = make_fx(4, 64, NV8, t);
        fx inf8 = clean8;
        add_inf3(inf8);
        fx open8 = inf8;
        open8.set_m(2, 40, 0.0f);
        v.push_back({ "e1b-t8-" + tn + "-clean",    clean8, OP_LI, "lightning", 185, 0, 0, {} });
        v.push_back({ "e1b-t8-" + tn + "-inf3",     inf8,   OP_LI, "lightning", 185, 3, 0, {} });
        v.push_back({ "e1b-t8-" + tn + "-inf3open", open8,  OP_LI, "lightning", 186, 4, 0, {} });
        // 13 tokens: one full token tile and a tail tile of 5 tokens; the faults are in the tail tile (token 12 visible, token 9 masked)
        fx clean13 = make_fx(4, 64, NV13, t);
        fx tail = clean13;
        tail.set_k({ 2, 3, 4 }, 5, 60000.0f);
        tail.set_q(12, 5, 1e35f);
        tail.set_k({ 63 }, 6, 60000.0f);
        tail.set_q(9, 6, 1e35f);
        fx tailopen = tail;
        tailopen.set_m(9, 63, 0.0f);
        v.push_back({ "e1b-t13-" + tn + "-clean",    clean13,  OP_LI, "lightning", 365, 0, 0, {} });
        v.push_back({ "e1b-t13-" + tn + "-tail",     tail,     OP_LI, "lightning", 365, 3, 0, {} });
        v.push_back({ "e1b-t13-" + tn + "-tailopen", tailopen, OP_LI, "lightning", 366, 4, 0, {} });
    }
    // 16 heads: the MMA kernel (F16 queries and keys); +inf only through an F16 key
    for (ggml_type t : { GGML_TYPE_F16, GGML_TYPE_Q8_0 }) {
        const std::string tn = ggml_type_name(t);
        fx clean = make_fx(16, 64, NV6V, t);
        fx nan = clean;
        add_nan(nan);
        v.push_back({ "e1c-" + tn + "-clean", clean, OP_LI, "lightning", 182, 0, 1, {} });
        v.push_back({ "e1c-" + tn + "-nan",   nan,   OP_LI, "lightning", 182, 65, 1, {} });
        if (t == GGML_TYPE_F16) {
            fx kinf = clean;
            add_kinf(kinf);
            v.push_back({ "e1c-" + tn + "-kinf", kinf, OP_LI, "lightning", 182, 3, 1, {} });
        }
    }
    return v;
}

// the E1a inf3 graph (F16 keys, 4 heads, 6 tokens) of e1d and m3: 182 visible, 3 non-finite per compute
fx fx_e1a_inf3() {
    fx f = make_fx(4, 64, NV6V, GGML_TYPE_F16);
    add_inf3(f);
    return f;
}

std::vector<case_def> cases_vec() {
    std::vector<case_def> v;
    for (ggml_type t : { GGML_TYPE_F16, GGML_TYPE_Q8_0 }) {
        const std::string tn = ggml_type_name(t);
        fx clean = make_fx(4, 64, NV6V, t);
        fx inf3 = clean;
        add_inf3(inf3);
        fx open = inf3;
        open.set_m(2, 40, 0.0f);
        fx nan = clean;
        add_nan(nan);
        v.push_back({ "e2-" + tn + "-f16mask-clean",    clean, OP_VEC, "vec", 182, 0, 0, {} });
        v.push_back({ "e2-" + tn + "-f16mask-inf3",     inf3,  OP_VEC, "vec", 182, 3, 0, {} });
        v.push_back({ "e2-" + tn + "-f16mask-inf3open", open,  OP_VEC, "vec", 183, 4, 0, {} });
        v.push_back({ "e2-" + tn + "-f16mask-nan",      nan,   OP_VEC, "vec", 182, 65, 0, {} });
        // range masks {0, nv}: a NaN can come only from the weight; token 2 sees 41 pools in range-open (pool 40 = +inf)
        fx rclean = make_fx(4, 64, NV6V, t, true);
        fx rinf3 = rclean;
        add_inf3(rinf3);
        fx rnanw = rclean;
        rnanw.w[size_t(4)*rnanw.n_head + 1] = nan_neg();
        fx ropen = rinf3;
        ropen.nv[2] = 41;
        v.push_back({ "e2-" + tn + "-range-clean",     rclean, OP_VEC, "vec", 182, 0, 0, {} });
        v.push_back({ "e2-" + tn + "-range-inf3",      rinf3,  OP_VEC, "vec", 182, 3, 0, {} });
        v.push_back({ "e2-" + tn + "-range-nanw",      rnanw,  OP_VEC, "vec", 182, 64, 0, {} });
        v.push_back({ "e2-" + tn + "-range-rangeopen", ropen,  OP_VEC, "vec", 207, 4, 0, {} });
    }
    return v;
}

// kcompact: Q8_0 keys, 6 tokens, inf3; 4 heads (the n_head == 4 path) and 16 heads (the generic path)
std::vector<case_def> cases_kcmp() {
    std::vector<case_def> v;
    for (int nh : { 4, 16 }) {
        fx f = make_fx(nh, 64, NV6V, GGML_TYPE_Q8_0);
        add_inf3(f);
        v.push_back({ nh == 4 ? "e3-h4" : "e3-gen", f, OP_KCMP, "kcmp_cold", 182, 3, 0, {} });
    }
    return v;
}

std::vector<case_def> cases_wmma() {
    std::vector<case_def> v;
    fx clean8 = make_fx(4, 64, NV8, GGML_TYPE_F16);
    fx kinf8 = clean8;
    add_kinf(kinf8);
    std::vector<int> nv48;
    for (int i = 0; i < 6; ++i) {
        nv48.insert(nv48.end(), NV8.begin(), NV8.end());
    }
    fx kinf48 = make_fx(4, 64, nv48, GGML_TYPE_F16);
    add_kinf(kinf48);
    v.push_back({ "e4-t8-F16-clean", clean8, OP_VEC, "wmma", 185, 0, 1, {} });
    v.push_back({ "e4-t8-F16-kinf",  kinf8,  OP_VEC, "wmma", 185, 3, 1, {} });
    v.push_back({ "e4-t48-F16-kinf", kinf48, OP_VEC, "wmma", 1110, 3, 1, {} });
    for (ggml_type t : { GGML_TYPE_F16, GGML_TYPE_Q8_0 }) {
        fx nan = make_fx(4, 64, NV8, t);
        add_nan(nan);
        v.push_back({ std::string("e4-t8-") + ggml_type_name(t) + "-nan", nan, OP_VEC, "wmma", 185, 65, 1, {} });
    }
    return v;
}

// qwen4.qsa_indexer_topk: 8 tokens, 2048 pools, 4 heads; the count is the visible scores it computes exactly
std::vector<case_def> cases_cert() {
    std::vector<case_def> v;
    // a: +inf in an F16 key (pool 2047, seen by token 3 only) -> global_k_overflow, every row takes the exact fallback: every visible
    // score of every row is counted, 1 non-finite (token 3, pool 2047, picked)
    {
        fx f = make_fx(4, 2048, { 0, 100, 700, 2048, 1500, 64, 65, 2000 }, GGML_TYPE_F16);
        f.k_top = 64;
        f.set_k({ 2047 }, 5, INFINITY);
        f.set_q(3, 5, 1.0f);
        v.push_back({ std::string("e5a-") + ggml_type_name(GGML_TYPE_F16), f, OP_TOPK, "cert", 6477, 1, -1, { hold(3, { 2047 }, true) } });
    }
    // b: token 2 alone sees 700 pools; its query overflows F16 (1e35) -> that row takes the exact fallback; +inf on pools 2, 3, 4; pool 900
    // (+inf, masked) is not counted; with a NaN mask entry on pool 10 the NaN score is counted and not picked
    for (ggml_type t : { GGML_TYPE_F16, GGML_TYPE_Q8_0 }) {
        const std::string tn = ggml_type_name(t);
        fx f = make_fx(4, 2048, { 0, 0, 700, 0, 0, 0, 0, 0 }, t);
        f.k_top = 64;
        f.set_q(2, 5, 1e35f);
        f.set_k({ 2, 3, 4, 900 }, 5, 60000.0f);
        fx fn = f;
        fn.set_m(2, 10, NAN);
        v.push_back({ "e5b-" + tn + "-inf", f,  OP_TOPK, "cert", 700, 3, -1, { hold(2, { 2, 3, 4 }, true), hold(2, { 900 }, false) } });
        v.push_back({ "e5b-" + tn + "-nan", fn, OP_TOPK, "cert", 700, 4, -1, { hold(2, { 2, 3, 4 }, true), hold(2, { 10, 900 }, false) } });
        if (t == GGML_TYPE_F16) {
            // k = 2: the fallback scores all 700 visible pools and counts the three +inf ones (3 non-finite) but keeps 2 picks: the two
            // +inf pools with the lower IDs (equal scores, the lower pool first); pool 4 is a counted visible +inf that is not picked
            fx f2 = f;
            f2.k_top = 2;
            v.push_back({ "e5b2-" + tn, f2, OP_TOPK, "cert", 700, 3, -1, { exact_picks([](const fx &, int t) {
                return t == 2 ? std::set<int32_t>{ 2, 3 } : std::set<int32_t>{}; }) } });
        }
    }
    // c: range rows with nv <= k: the picks are the visible pools, no score is computed exactly (0 is the count of such a row)
    for (ggml_type t : { GGML_TYPE_F16, GGML_TYPE_Q8_0 }) {
        fx f = make_fx(4, 2048, { 0, 1, 2, 10, 32, 63, 64, 64 }, t, true, { 0, 0, 100, 5, 2000, 0, 1984, 0 });
        f.k_top = 64;
        v.push_back({ std::string("e5c-") + ggml_type_name(t), f, OP_TOPK, "cert", 0, 0, -1, { exact_picks([](const fx & g, int t) {
            std::set<int32_t> s;
            for (int i = 0; i < g.nv[t]; ++i) {
                s.insert(g.p0[t] + i);
            }
            return s; }) } });
    }
    // d: every pool reads the same key row, so every visible coarse score of a row is equal: a row with nv > k refines all its nv pools
    // exactly (band = nv; above 2048 the band would overflow into the fallback, which also scores nv), a row with nv <= k none;
    // the picks are the lowest min(nv, k) pools (equal exact scores, the lower pool first)
    for (ggml_type t : { GGML_TYPE_F16, GGML_TYPE_Q8_0 }) {
        for (bool range : { false, true }) {
            fx f = make_fx(4, 2048, { 0, 1, 64, 65, 700, 2048, 1000, 130 }, t, range);
            f.k_top = 64;
            std::fill(f.cells.begin(), f.cells.end(), 0);
            v.push_back({ std::string("e5d-") + ggml_type_name(t) + (range ? "-range" : "-f16mask"), f, OP_TOPK, "cert", 3943, 0, -1,
                { exact_picks([](const fx & g, int t) {
                    std::set<int32_t> s;
                    for (int i = 0; i < std::min(g.nv[t], g.k_top); ++i) {
                        s.insert(i);
                    }
                    return s; }) } });
        }
    }
    return v;
}

// ---- host model (selfcheck) ----

float to_half(float v) {
    return ggml_fp16_to_fp32(ggml_fp32_to_fp16(v));
}

// the keys as a kernel reads them: F16 as stored, Q8_0 dequantized; half_k: staged in F16 (tile, MMA, wmma, the cert's exact path)
std::vector<float> host_keys(const fx & f, bool half_k) {
    std::vector<float> k(f.k.size());
    if (f.type_k == GGML_TYPE_F16) {
        for (size_t i = 0; i < k.size(); ++i) {
            k[i] = to_half(f.k[i]);
        }
    } else {
        const size_t n_rows = f.k.size()/IDX_DIM;
        std::vector<uint8_t> kq(ggml_row_size(f.type_k, IDX_DIM)*n_rows);
        ggml_quantize_chunk(f.type_k, f.k.data(), kq.data(), 0, int64_t(n_rows), IDX_DIM, nullptr);
        ggml_get_type_traits(f.type_k)->to_float(kq.data(), k.data(), int64_t(k.size()));
        if (half_k) {
            for (auto & v : k) {
                v = to_half(v);
            }
        }
    }
    return k;
}

float host_score(const fx & f, const std::vector<float> & k, int t, int p, bool half_q) {
    float score = 0.0f;
    for (int h = 0; h < f.n_head; ++h) {
        float dot = 0.0f;
        for (int d = 0; d < IDX_DIM; ++d) {
            const float qv = f.q[(size_t(t)*f.n_head + h)*IDX_DIM + d];
            dot = fmaf(half_q ? to_half(qv) : qv, k[size_t(f.cells[p])*IDX_DIM + d], dot);
        }
        score += (dot > 0.0f ? dot : 0.0f) * f.w[size_t(t)*f.n_head + h];
    }
    return score + f.mask(t, p);
}

// the counts of a case under the host model (its own scalar fmaf / ReLU / mask, not a backend call; inputs and their F16 / Q8_0
// encoding are shared with the device cases); cert: only the regimes the cases build are derived - a flagged or global fallback row
// counts every visible pool, a range row with nv <= k none, a tie row with nv > k all nv - not the band of an arbitrary row
// (that returns -1)
std::pair<int64_t, int64_t> host_counts(const case_def & c) {
    const fx & f = c.f;
    int64_t vis = 0;
    int64_t bad = 0;
    if (c.op != OP_TOPK) {
        const std::vector<float> k = host_keys(f, c.model == 1);
        for (int t = 0; t < f.n_tok; ++t) {
            for (int p = 0; p < f.n_pool; ++p) {
                if (f.visible(t, p)) {
                    vis++;
                    bad += nonfinite(host_score(f, k, t, p, c.model == 1));
                }
            }
        }
        return { vis, bad };
    }
    const std::vector<float> k = host_keys(f, true);
    bool k_bad = false;
    for (size_t p = 0; p < f.cells.size(); ++p) {
        for (int d = 0; d < IDX_DIM; ++d) {
            k_bad = k_bad || !(fabsf(k[size_t(f.cells[p])*IDX_DIM + d]) <= 65504.0f);
        }
    }
    const bool tie = std::all_of(f.cells.begin(), f.cells.end(), [&](int32_t c2) { return c2 == f.cells[0]; });
    for (int t = 0; t < f.n_tok; ++t) {
        bool row_bad = k_bad;
        for (int h = 0; h < f.n_head; ++h) {
            const float w = f.w[size_t(t)*f.n_head + h];
            row_bad = row_bad || !(fabsf(w) <= 1e10f);
            for (int d = 0; d < IDX_DIM; ++d) {
                row_bad = row_bad || !(fabsf(f.q[(size_t(t)*f.n_head + h)*IDX_DIM + d]) <= 65504.0f);
            }
        }
        for (int p = 0; p < f.n_pool && !f.range; ++p) {
            const float mv = f.mask(t, p);
            row_bad = row_bad || (mv != -INFINITY && !std::isfinite(mv));
        }
        const int nv = f.n_visible(t);
        // a score past the F16 range also sends a row to the fallback (through its coarse score): such rows are not derived here
        for (int p = 0; p < f.n_pool && !row_bad; ++p) {
            if (f.visible(t, p) && !(fabsf(host_score(f, k, t, p, false)) <= 60000.0f)) {
                return { -1, -1 };
            }
        }
        if (row_bad) {
            for (int p = 0; p < f.n_pool; ++p) {
                if (f.visible(t, p)) {
                    vis++;
                    bad += nonfinite(host_score(f, k, t, p, false));
                }
            }
        } else if (nv <= f.k_top) {
            continue;
        } else if (tie) {
            vis += nv;
            for (int p = 0; p < f.n_pool; ++p) {
                bad += f.visible(t, p) && nonfinite(host_score(f, k, t, p, false));
            }
        } else {
            return { -1, -1 }; // not derived: the band of such a row depends on the coarse scores
        }
    }
    return { vis, bad };
}

// the rc of an arm run with --dump: the rc of the arm when the dump was written; when it was not, no picks of this run can be used
// (INVALID, 3), but a FAIL the arm already reported stays a FAIL (1)
int end_rc(int arm_rc, bool dump_ok) {
    if (dump_ok) {
        return arm_rc;
    }
    return arm_rc == 1 ? 1 : 3;
}

int arm_selfcheck() {
    std::vector<std::vector<case_def>> all = { cases_e1(), cases_vec(), cases_kcmp(), cases_wmma(), cases_cert() };
    for (const auto & list : all) {
        for (const auto & c : list) {
            const auto hc = g_list ? std::make_pair(int64_t(0), int64_t(0)) : host_counts(c);
            check_id(hc.first == c.vis, "selfcheck/" + c.id + "/visible", "host model: " + fmt_counts(hc.first, hc.second, c.vis, c.bad));
            check_id(hc.second == c.bad, "selfcheck/" + c.id + "/nonfinite", "host model: " + fmt_counts(hc.first, hc.second, c.vis, c.bad));
        }
    }
    // kcompact counts the same scores in its warm run; e1d / m3 use the E1a inf3 graph (182 / 3, the CPU arm checks it on the CPU)
    if (!g_list) {
        case_def e = { "e1a-inf3", fx_e1a_inf3(), OP_LI, "lightning", 182, 3, 0, {} };
        const auto hc = host_counts(e);
        check_id(hc.first == 182 && hc.second == 3, "selfcheck/e1a-inf3/counts", "host model: " + fmt_counts(hc.first, hc.second, 182, 3));
    } else {
        check_id(true, "selfcheck/e1a-inf3/counts", "");
    }
    // the end rc of a dump, per arm rc 0 .. 3: { dump written, dump not written }
    const int want_rc[4][2] = { { 0, 3 }, { 1, 1 }, { 2, 3 }, { 3, 3 } };
    bool rc_ok = true;
    for (int rc = 0; rc < 4; ++rc) {
        rc_ok = rc_ok && end_rc(rc, true) == want_rc[rc][0] && end_rc(rc, false) == want_rc[rc][1];
    }
    check_id(rc_ok, "selfcheck/end-rc", "a dump not written: rc 3, a FAIL stays rc 1; a dump written: the rc of the arm");
    if (g_inject_fail) {
        check_id(false, "selfcheck/injected-fail", "injected by --inject-fail");
    }
    // one line into the dump (a dump to a full device fails at its close)
    if (g_dump != nullptr) {
        g_dump_err = g_dump_err || fprintf(g_dump, "selfcheck %d %d\n", n_checks, n_failed) < 0;
    }
    return 0;
}

// ---- arms ----

int arm_cases(ggml_backend_dev_t dev, const std::vector<case_def> & list) {
    for (const auto & c : list) {
        std_case(dev, c.id, c.f, c.op, c.kind, c.vis, c.bad, c.extra);
    }
    return 0;
}

// kcompact: run 1 with every pool code -2 - p (cold: key from the indexer cache, copied into slot p), run 2 with code p (warm: the copy)
void kcmp_case(ggml_backend_dev_t dev, const case_def & c) {
    if (g_list) {
        printf("CASE %s kind=kcmp_cold,kcmp_warm vis=%lld bad=%lld rows=0 k=0\n", c.id.c_str(), (long long) c.vis, (long long) c.bad);
    }
    ggml_backend_ptr be(g_list ? nullptr : new_backend(dev));
    const kind_counts c0 = read_all(be.get());
    std::vector<kind_counts> per;
    const run_out r = run_op(be.get(), c.f, OP_KCMP, 2, 0, &per);
    const kind_counts r1 = per.size() > 0 ? per[0] : kind_counts();
    const kind_counts r2 = per.size() > 1 ? per[1] : kind_counts();
    const std::vector<std::string> ks = { "kcmp_cold", "kcmp_warm" };
    const std::string id = c.id;
    check_id(r.ok && per.size() == 2, id + "/computes", "both runs compute");
    check_id(c0.has(ks) && c0.all_zero(), id + "/before0", "the backend has kcmp_cold and kcmp_warm, all 0 before the first graph");
    check_id(r1.has(ks) && r1.vis("kcmp_cold") == c.vis, id + "/r1-cold-visible", "run 1 cold: " + fmt_counts(r1.vis("kcmp_cold"), r1.bad("kcmp_cold"), c.vis, c.bad));
    check_id(r1.has(ks) && r1.bad("kcmp_cold") == c.bad, id + "/r1-cold-nonfinite", "run 1 cold: " + fmt_counts(r1.vis("kcmp_cold"), r1.bad("kcmp_cold"), c.vis, c.bad));
    check_id(r1.has(ks) && r1.vis("kcmp_warm") == 0 && r1.bad("kcmp_warm") == 0, id + "/r1-warm0", "run 1 warm: " + fmt_counts(r1.vis("kcmp_warm"), r1.bad("kcmp_warm"), 0, 0));
    const int64_t n1 = out_nonfinite(c.f, r.score);
    check_id(r.ok && n1 == c.bad, id + "/r1-output", "run 1 output holds " + std::to_string(n1) + " non-finite visible scores");
    check_id(r2.has(ks) && r2.vis("kcmp_cold") == c.vis && r2.bad("kcmp_cold") == c.bad, id + "/r2-cold-same",
        "after run 2 cold: " + fmt_counts(r2.vis("kcmp_cold"), r2.bad("kcmp_cold"), c.vis, c.bad));
    check_id(r2.has(ks) && r2.vis("kcmp_warm") == c.vis, id + "/r2-warm-visible", "after run 2 warm: " + fmt_counts(r2.vis("kcmp_warm"), r2.bad("kcmp_warm"), c.vis, c.bad));
    check_id(r2.has(ks) && r2.bad("kcmp_warm") == c.bad, id + "/r2-warm-nonfinite", "after run 2 warm: " + fmt_counts(r2.vis("kcmp_warm"), r2.bad("kcmp_warm"), c.vis, c.bad));
    const int64_t n2 = out_nonfinite(c.f, r.score2);
    check_id(r.ok && n2 == c.bad, id + "/r2-output", "run 2 output holds " + std::to_string(n2) + " non-finite visible scores");
    check_id(r2.others_zero(ks), id + "/others0", "the other kinds count nothing (" + std::to_string(r2.n_others(ks)) + " kinds with counts)");
    const bool same = r.ok && r.score.size() == r.score2.size() && memcmp(r.score.data(), r.score2.data(), r.score.size()*sizeof(float)) == 0;
    check_id(same, id + "/r2-bits", "run 2 (the copies) gives the scores of run 1 bit for bit");
}

int g_warmup = 0;
int g_reused = 0;
int g_reset  = 0;

void log_count(ggml_log_level level, const char * text, void * user_data) {
    (void) level;
    (void) user_data;
    g_warmup += strstr(text, "CUDA graph warmup complete") != nullptr;
    g_reset  += strstr(text, "CUDA graph warmup reset") != nullptr;
    g_reused += strstr(text, "CUDA Graph id ") != nullptr && strstr(text, " reused") != nullptr;
    fputs(text, stderr);
}

// the same graph computed 5 times on one backend: the capture launch and each replay add once, the recording adds nothing
int arm_e1d(ggml_backend_dev_t dev, bool graphs) {
    const fx f = fx_e1a_inf3();
    ggml_backend_ptr be(g_list ? nullptr : new_backend(dev));
    const kind_counts c0 = read_all(be.get());
    ggml_log_set(log_count, nullptr);
    std::vector<kind_counts> per;
    const run_out r = run_op(be.get(), f, OP_LI, 5, 0x4e4f4e46494e0001ull, &per);
    ggml_log_set(nullptr, nullptr);
    check_id(c0.has({ "lightning" }) && c0.all_zero(), "e1d/before0", "the backend has kind lightning, all 0 before the first graph");
    for (int i = 1; i <= 5; ++i) {
        const kind_counts ci = per.size() >= size_t(i) ? per[i - 1] : kind_counts();
        check_id(r.ok && ci.has({ "lightning" }) && ci.vis("lightning") == 182*i && ci.bad("lightning") == 3*i,
            "e1d/after" + std::to_string(i), "after compute " + std::to_string(i) + ": " + fmt_counts(ci.vis("lightning"), ci.bad("lightning"), 182*i, 3*i));
    }
    const kind_counts cl = per.size() == 5 ? per[4] : kind_counts();
    check_id(cl.others_zero({ "lightning" }), "e1d/others0", "the other kinds count nothing");
    char buf[320];
    snprintf(buf, sizeof(buf), "warmup complete %d (expected %d), warmup reset %d (expected 0)", g_warmup, graphs ? 1 : 0, g_reset);
    check_id(g_warmup == (graphs ? 1 : 0) && g_reset == 0, "e1d/warmup", buf);
    snprintf(buf, sizeof(buf), "graph reuse lines %d (expected %d): the graph matched its cached HIP graph by uid on computes 2 to 5 (a reuse "
        "decision, no proof of a physical replay; with the counts above every compute added once)", g_reused, graphs ? 4 : 0);
    check_id(g_reused == (graphs ? 4 : 0), "e1d/reused", buf);
    return 0;
}

// M3: the first graph of a fresh backend, read without any read before it
int arm_m3(ggml_backend_dev_t dev) {
    const fx f = fx_e1a_inf3();
    for (int i = 1; i <= 3; ++i) {
        ggml_backend_ptr be(g_list ? nullptr : new_backend(dev));
        const run_out r = run_op(be.get(), f, OP_LI);
        const kind_counts c = read_all(be.get());
        const std::string id = "m3/backend" + std::to_string(i);
        check_id(r.ok, id + "/computes", "the first graph of a fresh backend computes");
        check_id(c.has({ "lightning" }) && c.vis("lightning") == 182 && c.bad("lightning") == 3 && c.others_zero({ "lightning" }), id + "/counts",
            "first read: " + fmt_counts(c.vis("lightning"), c.bad("lightning"), 182, 3));
    }
    return 0;
}

int invalid(const std::string & why) {
    printf("INVALID %s\n", why.c_str());
    return 3;
}

bool env_is(const char * name, const char * value) {
    const char * v = getenv(name);
    return value == nullptr ? v == nullptr : v != nullptr && strcmp(v, value) == 0;
}

int run_arm(const std::string & arm, const std::string & backend_name, const std::string & graphs) {
    if (arm == "selfcheck") {
        arm_selfcheck();
    } else {
        ggml_backend_dev_t dev = nullptr;
        if (!g_list) {
            ggml_backend_load_all();
            dev = ggml_backend_dev_by_name(backend_name.c_str());
            if (dev == nullptr) {
                return invalid("no backend device " + backend_name);
            }
            printf("backend device %s (%s)\n", ggml_backend_dev_name(dev), ggml_backend_dev_description(dev));
        }
        const bool qwen4_op = arm == "e2" || arm == "e3" || arm == "e5";
        if (qwen4_op || arm == "e4") {
            ggml_kperf_set_model("qwen4exp");
        }
        if (!g_list) {
            // the window must not switch off the kernels under test, nor change the arm's environment
            if (qwen4_op && !(ggml_kperf_on(GGML_KPERF_QWEN4_QSA_INDEXER) && ggml_kperf_on(GGML_KPERF_QWEN4_QSA_KCOMPACT) &&
                    ggml_kperf_on(GGML_KPERF_QWEN4_QSA_INDEXER_TOPK) && !ggml_kperf_on(GGML_KPERF_QWEN4_QSA_INDEXER_WMMA))) {
                return invalid("arm " + arm + " needs qwen4.qsa_indexer, qwen4.qsa_kcompact and qwen4.qsa_indexer_topk on and qwen4.qsa_indexer_wmma off");
            }
            if (arm == "e4" && !ggml_kperf_on(GGML_KPERF_QWEN4_QSA_INDEXER_WMMA)) {
                return invalid("arm e4 needs GGML_QWEN4_INDEXER_WMMA=1 (qwen4.qsa_indexer_wmma on)");
            }
            if (arm == "e1d" && !(env_is("GGML_CUDA_GRAPH_DEBUG", "1") &&
                    (graphs == "on" ? env_is("GGML_CUDA_DISABLE_GRAPHS", nullptr) : graphs == "off" && env_is("GGML_CUDA_DISABLE_GRAPHS", "1")))) {
                return invalid("arm e1d needs GGML_CUDA_GRAPH_DEBUG=1 and --graphs on without GGML_CUDA_DISABLE_GRAPHS or --graphs off with GGML_CUDA_DISABLE_GRAPHS=1");
            }
            if (arm == "e5") {
                printf("qwen4.qsa_topk_stream2 %s, qwen4.qsa_ws_alloc %s\n", ggml_kperf_on(GGML_KPERF_QWEN4_QSA_TOPK_STREAM2) ? "on" : "off",
                    ggml_kperf_on(GGML_KPERF_QWEN4_QSA_WS_ALLOC) ? "on" : "off");
            }
        }
        if (arm == "e1b" || arm == "e1c") {
            std::vector<case_def> sel;
            for (const auto & c : cases_e1()) {
                if (c.id.compare(0, arm.size() + 1, arm + "-") == 0) {
                    sel.push_back(c);
                }
            }
            arm_cases(dev, sel);
        } else if (arm == "e1d") {
            arm_e1d(dev, graphs == "on");
        } else if (arm == "m3") {
            arm_m3(dev);
        } else if (arm == "e2") {
            arm_cases(dev, cases_vec());
        } else if (arm == "e3") {
            for (const auto & c : cases_kcmp()) {
                kcmp_case(dev, c);
            }
        } else if (arm == "e5") {
            arm_cases(dev, cases_cert());
        } else if (arm == "e4") {
            arm_cases(dev, cases_wmma());
        } else {
            fprintf(stderr, "unknown arm %s\n", arm.c_str());
            return 2;
        }
        char buf[128];
        snprintf(buf, sizeof(buf), "%d graphs, %d with another op", g_graphs, g_graphs_bad);
        check_id(g_list || (g_graphs > 0 && g_graphs_bad == 0), arm + "/graphs-indexer-only", buf);
    }
    if (g_list) {
        return 0;
    }
    printf("checks: %d executed, %d failed\n", n_checks, n_failed);
    return n_failed == 0 && n_checks > 0 ? 0 : 1;
}

} // namespace

int main(int argc, char ** argv) {
    std::string name;
    std::string arm;
    std::string graphs;
    std::string dump;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--backend") == 0 && i + 1 < argc) {
            name = argv[++i];
        } else if (strcmp(argv[i], "--kind") == 0 && i + 1 < argc) {
            g_kind = argv[++i];
        } else if (strcmp(argv[i], "--arm") == 0 && i + 1 < argc) {
            arm = argv[++i];
        } else if (strcmp(argv[i], "--graphs") == 0 && i + 1 < argc) {
            graphs = argv[++i];
        } else if (strcmp(argv[i], "--dump") == 0 && i + 1 < argc) {
            dump = argv[++i];
        } else if (strcmp(argv[i], "--list") == 0) {
            g_list = true;
        } else if (strcmp(argv[i], "--inject-fail") == 0) {
            g_inject_fail = true;
        } else {
            fprintf(stderr, "usage: %s [--arm e1a] [--backend NAME] [--kind NAME] [--list] | --arm e1b|e1c|e1d|m3|e2|e3|e5|e4|selfcheck [--backend NAME] "
                "[--graphs on|off] [--dump FILE] [--list] [--inject-fail (selfcheck only)]\n", argv[0]);
            return 2;
        }
    }
    if (g_inject_fail && arm != "selfcheck") {
        fprintf(stderr, "--inject-fail needs --arm selfcheck\n");
        return 2;
    }
    if (!arm.empty() && arm != "e1a") {
        if (arm == "e1d" && graphs != "on" && graphs != "off") {
            fprintf(stderr, "--arm e1d needs --graphs on or --graphs off\n");
            return 2;
        }
        if (!dump.empty() && !g_list) {
            g_dump = fopen(dump.c_str(), "w");
            if (g_dump == nullptr) {
                return invalid("cannot write " + dump);
            }
        }
        const int rc = run_arm(arm, name.empty() ? "ROCm0" : name, graphs);
        // the close always runs: a write error of the buffered lines shows only there
        const bool dump_ok = g_dump == nullptr || (fclose(g_dump) == 0 && !g_dump_err);
        if (!dump_ok) {
            printf("INVALID the picks could not be written to %s\n", dump.c_str());
        }
        return end_rc(rc, dump_ok);
    }

    // e1a: the cases of the CPU arm (--kind cpu, the default) on any backend; with --list no backend is loaded
    if (name.empty()) {
        name = "CPU";
    }
    ggml_backend_dev_t dev = nullptr;
    if (!g_list) {
        ggml_backend_load_all();
        dev = ggml_backend_dev_by_name(name.c_str());
        if (dev == nullptr) {
            setup_missing("no backend device " + name);
        }
        printf("backend device %s (%s)\n", ggml_backend_dev_name(dev), ggml_backend_dev_description(dev));
    }

    for (ggml_type type_k : { GGML_TYPE_F16, GGML_TYPE_Q8_0 }) {
        check_case(dev, type_k, "clean",    n_visible_all(),     0);
        check_case(dev, type_k, "inf3",     n_visible_all(),     3);
        check_case(dev, type_k, "inf3open", n_visible_all() + 1, 4);
        check_case(dev, type_k, "nan",      n_visible_all(),     65);
    }

    // two backends of the device: the faults of one are counted there only; a second graph adds up
    {
        ggml_backend_ptr b1(g_list ? nullptr : new_backend(dev));
        ggml_backend_ptr b2(g_list ? nullptr : new_backend(dev));
        result res;
        const bool ran = run_case(b1.get(), GGML_TYPE_F16, make_inputs("nan"), res) && run_case(b2.get(), GGML_TYPE_F16, make_inputs("clean"), res) &&
            run_case(b1.get(), GGML_TYPE_F16, make_inputs("inf3"), res);
        check(ran, "two/computes", "two: the graphs compute");
        const counts c1 = read_checks(b1.get());
        const counts c2 = read_checks(b2.get());
        if (!g_list) {
            printf("two: backend 1 visible %lld non-finite %lld, backend 2 visible %lld non-finite %lld\n", (long long) c1.visible,
                (long long) c1.nonfinite, (long long) c2.visible, (long long) c2.nonfinite);
        }
        check(c1.ok && c1.visible == 2*n_visible_all() && c1.nonfinite == 65 + 3, "two/b1", "two: backend 1 sums its two graphs (65 + 3 non-finite)");
        check(c2.ok && c2.visible == n_visible_all() && c2.nonfinite == 0, "two/b2", "two: backend 2 counts only its clean graph");
    }

    if (g_list) {
        return 0;
    }
    printf("checks: %d executed, %d failed\n", n_checks, n_failed);
    return n_failed == 0 && n_checks > 0 ? 0 : 1;
}
