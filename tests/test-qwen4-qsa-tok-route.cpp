// The route counters of qwen4.qsa_tok and their lines (src/llama-qsa-tok-route.h), on the CPU: the reason ids of a class-U ubatch, the
// counts of a sequence of computed ubatches with the exact lines in the form the harness reads, HIT + MISS all = inspected, the one
// warning per process, the MTP draft kind, every line also at count 0; the STORE_ONLY witness of an MTP mirror graph: the stores and the
// attention nodes of a graph (a planted attention node is counted, also a fused qwen4.qsa_dec / qwen4.qsa_pfattn), its two lines on an
// MTP context only; the reuse key of a routed graph
// (the reasons bit for bit, never a graph its probe refused, also across a mode change 513 -> 512 pools) and what a reused graph counts; a ubatch counts only when it settles as computed (stage, then commit or
// drop), an MTP graph without outputs counts as an attention attempt (zero_output), not as a draft, and the line of how the staged
// ubatches settled; the counting does not allocate or throw (a failing operator new during commit). Prints PASS / FAIL per check and
// the totals; rc 1 on a failed check.
#include "llama-qsa-tok-route.h"

#include <cstdio>
#include <cstdlib>
#include <new>
#include <regex>
#include <string>
#include <utility>
#include <vector>

// every operator new of the process fails while fail_new is set (the counting must not allocate)
static bool fail_new = false;

void * operator new(size_t n) {
    if (fail_new) {
        throw std::bad_alloc();
    }
    void * p = malloc(n > 0 ? n : 1);
    if (p == nullptr) {
        throw std::bad_alloc();
    }
    return p;
}

// not inlined: GCC would take the free of an inlined delete for a mismatch with operator new (-Wmismatched-new-delete)
[[gnu::noinline]] void operator delete(void * p) noexcept {
    free(p);
}

[[gnu::noinline]] void operator delete(void * p, size_t) noexcept {
    free(p);
}

static int n_fail = 0;
static int n_pass = 0;

static void check(bool ok, const std::string & what, const std::string & detail = "") {
    printf("%s %s%s%s\n", ok ? "PASS" : "FAIL", what.c_str(), detail.empty() ? "" : " | ", detail.c_str());
    (ok ? n_pass : n_fail)++;
}

static std::string names_of(const std::vector<int> & ids, bool u25) {
    std::string s;
    for (const int id : ids) {
        s += (s.empty() ? "" : ",") + std::string(LLAMA_QSA_TOK_REASON_NAMES[id]);
    }
    return s + (u25 ? " +u25" : "");
}

int main() {
    const uint32_t CFG = LLAMA_QSA_TOK_MISS_CONFIG, OFF = LLAMA_QSA_TOK_MISS_OFF, BODY = LLAMA_QSA_TOK_MISS_BODY_OFF,
                   F16 = LLAMA_QSA_TOK_MISS_F16_RUNS, MULTI = LLAMA_QSA_TOK_MISS_MULTI, SHAPE = LLAMA_QSA_TOK_MISS_SHAPE;

    // the ids: {miss, cfg_u, sched_only} -> ids, u25
    struct icase {
        const char * name;
        uint32_t     miss;
        uint32_t     cfg_u;
        bool         sched_only;
        const char * want;
    };
    const std::vector<icase> icases = {
        { "ids-none",            0,                   0,          false, "" },
        { "ids-cfg",             CFG,                 0x11,       false, "device,kv_type" },
        { "ids-cfg-notcomputed", CFG,                 UINT32_MAX, false, "" },
        { "ids-u25-off",         OFF,                 0,          false, " +u25" },
        { "ids-u25-body",        BODY,                0,          false, " +u25" },
        { "ids-ubatch",          F16 | MULTI | SHAPE, 0,          false, "f16_runs,multi_seq,shape_guard" },
        { "ids-sched-only",      CFG | MULTI,         0x01,       true,  "sched_only" },
        { "ids-sched-only-bit",  LLAMA_QSA_TOK_MISS_SCHED_ONLY, 0, false, "sched_only" },
        { "ids-every",           CFG | OFF | F16 | MULTI, 0x7f,   false, "device,no_fa,eval_cb,n_stream,kv_type,kpool,build,f16_runs,multi_seq +u25" },
    };
    for (const auto & c : icases) {
        bool u25 = false;
        int ids_a[LLAMA_QSA_TOK_R_N];
        // ids_of sets u25: call it before u25 is read (the order in which the arguments of a call are evaluated is unspecified)
        const int n_ids = llama_qsa_tok_routes::ids_of(c.miss, c.cfg_u, c.sched_only, u25, ids_a);
        const std::string got = names_of(std::vector<int>(ids_a, ids_a + n_ids), u25);
        check(got == c.want, c.name, "got '" + got + "', want '" + c.want + "'");
    }

    // a target context: F, F, U (qsa_tok off), U (two sequences), U (no flash attention + an eval callback), F
    llama_qsa_tok_routes r;
    std::vector<std::string> warns;
    const uint32_t seq[][2] = { { 0, 0 }, { 0, 0 }, { OFF, 0 }, { MULTI, 0 }, { CFG, 0x06 }, { 0, 0 } };
    for (const auto & s : seq) {
        char w[256] = "";
        if (r.count(s[0], s[1])) {
            r.warn_line(s[0], s[1], w, sizeof(w));
        }
        warns.push_back(w);
    }
    const auto lines = r.lines();
    const std::vector<std::string> want = {
        "QWEN4_QSA_TOK_HIT ctx=target kind=target count=3 inspected=6",
        "QWEN4_QSA_TOK_MISS ctx=target reason=all count=3 inspected=6",
        "QWEN4_QSA_TOK_MISS ctx=target reason=u25 count=1 inspected=6",
        "QWEN4_QSA_TOK_MISS ctx=target reason=other count=2 inspected=6",
        "QWEN4_QSA_TOK_MISS ctx=target reason=device count=0 inspected=6",
        "QWEN4_QSA_TOK_MISS ctx=target reason=no_fa count=1 inspected=6",
        "QWEN4_QSA_TOK_MISS ctx=target reason=eval_cb count=1 inspected=6",
        "QWEN4_QSA_TOK_MISS ctx=target reason=n_stream count=0 inspected=6",
        "QWEN4_QSA_TOK_MISS ctx=target reason=kv_type count=0 inspected=6",
        "QWEN4_QSA_TOK_MISS ctx=target reason=kpool count=0 inspected=6",
        "QWEN4_QSA_TOK_MISS ctx=target reason=build count=0 inspected=6",
        "QWEN4_QSA_TOK_MISS ctx=target reason=f16_runs count=0 inspected=6",
        "QWEN4_QSA_TOK_MISS ctx=target reason=multi_seq count=1 inspected=6",
        "QWEN4_QSA_TOK_MISS ctx=target reason=shape_guard count=0 inspected=6",
        "QWEN4_QSA_TOK_MISS ctx=target reason=sched_only count=0 inspected=6",
    };
    std::string got_all;
    for (const auto & l : lines) {
        got_all += l + " / ";
    }
    check(lines == want, "lines-seq", got_all);

    // the regexes of the harness post-check (tok_hit, tok_miss, tok_warn)
    const std::regex re_hit("^QWEN4_QSA_TOK_HIT ctx=(target|mtp) kind=([a-z0-9_]+) count=(\\d+) inspected=(\\d+)$");
    const std::regex re_miss("^QWEN4_QSA_TOK_MISS ctx=(target|mtp) reason=([a-z0-9_]+) count=(\\d+) inspected=(\\d+)$");
    const std::regex re_warn("^QWEN4_QSA_TOK_WARN ctx=(target|mtp) class U: [a-z0-9_]+(,[a-z0-9_]+)*$");
    bool form = !lines.empty() && std::regex_match(lines[0], re_hit);
    for (size_t i = 1; i < lines.size(); ++i) {
        form = form && std::regex_match(lines[i], re_miss);
    }
    check(form, "lines-form", std::to_string(lines.size()) + " lines");
    check(r.hit + r.miss_all == r.inspected, "inspected-invariant",
          std::to_string(r.hit) + " + " + std::to_string(r.miss_all) + " vs " + std::to_string(r.inspected));

    // one warning per process, on the first class-U ubatch (the third of the sequence)
    check(warns[0].empty() && warns[1].empty() && warns[2] == "QWEN4_QSA_TOK_WARN ctx=target class U: u25", "warn-first", warns[2]);
    check(warns[3].empty() && warns[4].empty() && warns[5].empty(), "warn-second", warns[3] + " " + warns[4]);
    check(std::regex_match(warns[2], re_warn), "warn-form", warns[2]);

    // an MTP draft context with F16 K: its own HIT kind
    llama_qsa_tok_routes d;
    d.mtp      = true;
    d.hit_kind = "draft_f16";
    d.count(0, 0);
    d.count(0, 0);
    const auto dl = d.lines();
    check(!dl.empty() && dl[0] == "QWEN4_QSA_TOK_HIT ctx=mtp kind=draft_f16 count=2 inspected=2", "lines-mtp", dl.empty() ? "none" : dl[0]);

    // every line also at count 0
    const auto zl = llama_qsa_tok_routes{}.lines();
    bool zero = zl.size() == 15;
    for (const auto & l : zl) {
        zero = zero && l.find(" count=0 inspected=0") != std::string::npos;
    }
    check(zero, "lines-zero", std::to_string(zl.size()) + " lines");

    // the ids of the harness, in this order
    std::string ids;
    for (int i = 0; i < LLAMA_QSA_TOK_R_N; ++i) {
        ids += (i ? " " : "") + std::string(LLAMA_QSA_TOK_REASON_NAMES[i]);
    }
    check(ids == "device no_fa eval_cb n_stream kv_type kpool build f16_runs multi_seq shape_guard sched_only", "reason-names", ids);

    // the reuse key of a routed graph: the reasons equal bit for bit, a graph refused by its probe never
    {
        struct rcase { const char * name; uint32_t built, now; bool want; };
        const rcase rcases[] = {
            { "reuse-f-f",               0,            0,           true  },
            { "reuse-f-u",               0,            CFG,         false },
            { "reuse-u-f",               CFG,          0,           false },
            { "reuse-same-reasons",      CFG | MULTI,  CFG | MULTI, true  },
            { "reuse-other-reasons",     MULTI,        F16,         false },
            { "reuse-more-reasons",      OFF,          OFF | MULTI, false },
            { "reuse-shape-none",        SHAPE,        0,           false },
            { "reuse-shape-other",       SHAPE,        MULTI,       false },
        };
        for (const auto & c : rcases) {
            check(llama_qsa_tok_reuse_ok(c.built, c.now) == c.want, c.name);
        }
    }

    // the STORE_ONLY witness: a mirror-like graph (two SET_ROWS stores of 5 and 3 rows, no attention), then the same with a planted
    // FLASH_ATTN_EXT and a SOFT_MAX
    {
        ggml_init_params ip = { ggml_tensor_overhead() * 64 + ggml_graph_overhead(), nullptr, /*no_alloc =*/ true };
        ggml_context * ctx = ggml_init(ip);
        ggml_tensor * cache = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 64, 32);
        ggml_tensor * rows5 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 64, 5);
        ggml_tensor * rows3 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 64, 3);
        ggml_tensor * idx5  = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, 5);
        ggml_tensor * idx3  = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, 3);
        ggml_cgraph * g1 = ggml_new_graph(ctx);
        ggml_build_forward_expand(g1, ggml_set_rows(ctx, cache, rows5, idx5));
        ggml_build_forward_expand(g1, ggml_set_rows(ctx, cache, rows3, idx3));
        int64_t stores = -1, attn = -1;
        llama_qsa_store_only_count(g1, stores, attn);
        check(stores == 8 && attn == 0, "so-count-mirror", std::to_string(stores) + " / " + std::to_string(attn));

        ggml_tensor * q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 64, 4, 2, 1);
        ggml_tensor * k = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, 64, 32, 2, 1);
        ggml_tensor * v = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, 64, 32, 2, 1);
        ggml_build_forward_expand(g1, ggml_flash_attn_ext(ctx, q, k, v, nullptr, 0.125f, 0.0f, 0.0f));
        ggml_build_forward_expand(g1, ggml_soft_max(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 32, 4)));
        llama_qsa_store_only_count(g1, stores, attn);
        check(stores == 8 && attn == 2, "so-count-attn", std::to_string(stores) + " / " + std::to_string(attn));
        ggml_free(ctx);
    }
    // the fused QSA attention ops are attention nodes: a planted qwen4.qsa_dec, then a qwen4.qsa_pfattn, in a mirror-like graph (the
    // shapes of their constructors: D 256, 16 query heads on 2 KV heads, 2 tokens, kpool 4, 8 pools, 3 tails)
    {
        ggml_init_params ip = { ggml_tensor_overhead() * 64 + ggml_graph_overhead(), nullptr, /*no_alloc =*/ true };
        ggml_context * ctx = ggml_init(ip);
        ggml_tensor * cache = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 64, 32);
        ggml_tensor * rows4 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 64, 4);
        ggml_tensor * idx4  = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, 4);
        ggml_tensor * q  = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 256, 2, 16, 1);
        ggml_tensor * k  = ggml_new_tensor_4d(ctx, GGML_TYPE_Q8_0, 256, 32, 2, 1);
        ggml_tensor * v  = ggml_new_tensor_4d(ctx, GGML_TYPE_Q8_0, 256, 32, 2, 1);
        ggml_tensor * pi = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 4, 8);
        ggml_tensor * ti = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 3, 2);
        ggml_tensor * tk = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 8, 2);
        ggml_tensor * dec = ggml_qwen4_try_qsa_dec(ctx, q, k, v, pi, ti, tk, nullptr, 4*8 + 3, 0.0625f);
        ggml_tensor * pf  = ggml_qwen4_try_qsa_pfattn(ctx, q, k, v, pi, ti, tk, nullptr, 4*8 + 3, 0.0625f);
        if (dec == nullptr || pf == nullptr) {
            check(false, "so-count-fused", std::string("not made:") + (dec ? "" : " qsa_dec") + (pf ? "" : " qsa_pfattn"));
        } else {
            ggml_cgraph * g = ggml_new_graph(ctx);
            ggml_build_forward_expand(g, ggml_set_rows(ctx, cache, rows4, idx4));
            ggml_build_forward_expand(g, dec);
            int64_t stores = -1, attn = -1;
            llama_qsa_store_only_count(g, stores, attn);
            check(stores == 4 && attn == 1, "so-count-dec", std::to_string(stores) + " / " + std::to_string(attn));
            ggml_build_forward_expand(g, pf);
            llama_qsa_store_only_count(g, stores, attn);
            check(stores == 4 && attn == 2, "so-count-pfattn", std::to_string(stores) + " / " + std::to_string(attn));
        }
        ggml_free(ctx);
    }
    {
        llama_qsa_tok_routes m;
        m.mtp      = true;
        m.hit_kind = "draft_f16";
        m.count_store_only(8, 0);
        m.count_store_only(8, 0);
        const auto ml = m.lines();
        const std::vector<std::string> so = { "QWEN4_QSA_STORE_ONLY ctx=mtp what=stores count=16 inspected=2",
                                              "QWEN4_QSA_STORE_ONLY ctx=mtp what=attention_nodes count=0 inspected=2" };
        check(ml.size() == 17 && std::vector<std::string>(ml.end() - 2, ml.end()) == so, "so-lines",
              ml.size() >= 2 ? ml[ml.size() - 2] + " / " + ml.back() : "none");
        const std::regex re_so("^QWEN4_QSA_STORE_ONLY ctx=(target|mtp) what=([a-z_]+) count=(\\d+) inspected=(\\d+)$");
        check(ml.size() >= 2 && std::regex_match(ml[ml.size() - 2], re_so) && std::regex_match(ml.back(), re_so), "so-lines-form");
        llama_qsa_tok_routes t;
        t.count_store_only(8, 0);
        const auto tl = t.lines();
        bool none = tl.size() == 15;
        for (const auto & l : tl) {
            none = none && l.find("QWEN4_QSA_STORE_ONLY") == std::string::npos;
        }
        check(none, "so-target-none", std::to_string(tl.size()) + " lines");
    }

    // a ubatch counts only when its graph was computed: staged at set_inputs, committed or dropped after graph_compute
    {
        llama_qsa_tok_routes a;
        a.stage(0, 0, true);
        check(a.inspected == 0 && a.hit == 0 && a.staged == 1, "stage-not-counted",
              "inspected " + std::to_string(a.inspected) + ", staged " + std::to_string(a.staged));
        a.commit();
        check(a.inspected == 1 && a.hit == 1 && a.failed == 0, "commit-counted", "inspected " + std::to_string(a.inspected));
        a.stage(OFF, 0, true);
        a.drop();
        check(a.inspected == 1 && a.miss_all == 0 && a.failed == 1, "drop-failed",
              "miss all " + std::to_string(a.miss_all) + ", failed " + std::to_string(a.failed));
        a.stage(MULTI, 0, true); // never settled: the next stage drops it
        a.stage(0, 0, true);
        a.commit();
        check(a.inspected == 2 && a.hit == 2 && a.miss_all == 0 && a.failed == 2, "restage-failed",
              "hit " + std::to_string(a.hit) + ", failed " + std::to_string(a.failed));
        check(a.attempt_line() == "QWEN4_QSA_TOK_ATTEMPT ctx=target staged=4 computed=2 failed=2 zero_output=0 zero_output_f=0",
              "attempt-line", a.attempt_line());
        check(a.staged == a.inspected + a.zero_output + a.so_graphs + a.failed, "attempt-invariant");
    }
    // an MTP graph without outputs that goes through attention (mtpstore off, an eval callback): an attention attempt, not a draft
    {
        llama_qsa_tok_routes z;
        z.mtp      = true;
        z.hit_kind = "draft_f16";
        z.stage(0, 0, false);
        z.commit();
        z.stage(CFG, 0x04, false);
        z.commit();
        z.stage(0, 0, true);
        z.commit();
        check(z.hit == 1 && z.inspected == 1 && z.miss_all == 0 && z.zero_output == 2 && z.zero_output_f == 1 &&
              z.attempt_line() == "QWEN4_QSA_TOK_ATTEMPT ctx=mtp staged=3 computed=3 failed=0 zero_output=2 zero_output_f=1",
              "zero-output-mtp", z.attempt_line());
        llama_qsa_tok_routes t;
        t.stage(0, 0, false); // a target ubatch without outputs (a prompt) is target attention: a HIT
        t.commit();
        check(t.hit == 1 && t.zero_output == 0, "zero-output-target");
    }
    // a mirror graph counts when it settles as computed, too
    {
        llama_qsa_tok_routes m;
        m.mtp = true;
        m.stage_store_only(8, 0);
        m.drop();
        m.stage_store_only(8, 0);
        m.commit();
        check(m.so_graphs == 1 && m.so_stores == 8 && m.failed == 1, "so-staged",
              std::to_string(m.so_graphs) + " graphs, " + std::to_string(m.failed) + " failed");
    }
    // what a reused graph counts: the reasons it was built with; with the reuse key they are the ubatch's own. A one-graph cache over
    // ubatches with the reasons qsa_tok off, two sequences, two sequences, F16 runs (all class U) against counting each one's own; and
    // the key of before (class F / U only), reproduced here, which reused the graph across other reasons
    {
        const uint32_t ubs[] = { OFF, MULTI, MULTI, F16 };
        auto run = [&](bool (*key)(uint32_t, uint32_t)) {
            llama_qsa_tok_routes c;
            bool     built = false;
            uint32_t built_miss = 0;
            for (const uint32_t ub : ubs) {
                if (!built || !key(built_miss, ub)) {
                    built      = true;
                    built_miss = ub;
                }
                c.stage(built_miss, 0, true);
                c.commit();
            }
            return c.lines();
        };
        llama_qsa_tok_routes own;
        for (const uint32_t ub : ubs) {
            own.count(ub, 0);
        }
        const auto key_now = [](uint32_t b, uint32_t n) { return llama_qsa_tok_reuse_ok(b, n); };
        const auto key_old = [](uint32_t b, uint32_t n) { return ((b & ~(uint32_t) LLAMA_QSA_TOK_MISS_SHAPE) == 0) == (n == 0); };
        check(run(key_now) == own.lines(), "reuse-attribution");
        check(run(key_old) != own.lines(), "reuse-attribution-old-key", "the key of before counted other reasons (the gap this key closes)");
    }

    // a graph refused by its probe after a mode change (kpool 4, n_top 512, one sequence): T 6 sees 513 own pools, so the mode rule gives
    // SCORED, whose builder needs the I32 pool range; with the pool range off the probe refuses (class U, shape). The next T 6 sees 512
    // pools (a suffix removed) with the same window, padded pools and new pools: the rule gives ROWS_ONLY, which needs no pool range, so a
    // fresh probe can pass (class F). The cached class-U graph must not serve it
    {
        const uint32_t n_top = 2048 / 4;
        const bool scored_513 = llama_kpool_mode_f(false, false, 6, true, 513, n_top) == LLAMA_KPOOL_SCORED;
        const bool rows_512   = llama_kpool_mode_f(false, false, 6, true, 512, n_top) == LLAMA_KPOOL_ROWS_ONLY;
        check(scored_513 && rows_512, "reuse-probe-mode-rule", "T 6: 513 pools SCORED, 512 pools ROWS_ONLY");
        // the probe with the pool range off: SCORED refuses, ROWS_ONLY passes
        const auto route_of = [&](uint32_t nv) {
            const bool rows = llama_kpool_mode_f(false, false, 6, true, nv, n_top) == LLAMA_KPOOL_ROWS_ONLY;
            return rows ? 0u : SHAPE;
        };
        const uint32_t nvs[] = { 513, 512 };
        auto run = [&](bool (*key)(uint32_t, uint32_t)) {
            llama_qsa_tok_routes c;
            bool     built = false;
            uint32_t built_miss = 0;
            for (const uint32_t nv : nvs) {
                // the other key parts (T, the window, the padded pools, the new pools) are equal; reuse_ok and the mode check of a
                // class-F graph decide
                if (!built || !key(built_miss, 0)) {
                    built      = true;
                    built_miss = route_of(nv);
                }
                c.stage(built_miss, 0, true);
                c.commit();
            }
            return c;
        };
        const auto key_now = [](uint32_t b, uint32_t n) { return llama_qsa_tok_reuse_ok(b, n); };
        const auto key_old = [](uint32_t b, uint32_t n) { return (b & ~(uint32_t) LLAMA_QSA_TOK_MISS_SHAPE) == n; };
        const llama_qsa_tok_routes now = run(key_now);
        check(now.hit == 1 && now.miss_id[LLAMA_QSA_TOK_R_SHAPE_GUARD] == 1 && now.inspected == 2, "reuse-probe-refused-rebuilt",
              "hit " + std::to_string(now.hit) + ", shape_guard " + std::to_string(now.miss_id[LLAMA_QSA_TOK_R_SHAPE_GUARD]));
        const llama_qsa_tok_routes old = run(key_old);
        check(old.hit == 0 && old.miss_id[LLAMA_QSA_TOK_R_SHAPE_GUARD] == 2, "reuse-probe-refused-old-key",
              "the key of before kept the class-U graph: hit " + std::to_string(old.hit) + " (the gap this key closes)");
    }

    // the counting does not allocate and does not throw: commit of class-U ubatches with every reason while operator new fails; the
    // counts stay whole (HIT + MISS all = inspected) and the warning text is formed in a buffer of the caller
    {
        check(noexcept(std::declval<llama_qsa_tok_routes &>().commit()) && noexcept(std::declval<llama_qsa_tok_routes &>().count(0, 0)) &&
              noexcept(std::declval<llama_qsa_tok_routes &>().stage(0, 0, true)) && noexcept(std::declval<llama_qsa_tok_routes &>().drop()),
              "commit-noexcept", "commit, count, stage and drop are noexcept");
        llama_qsa_tok_routes n;
        bool threw = false;
        fail_new = true;
        try {
            n.stage(CFG | OFF | F16 | MULTI, 0x7f, true);
            n.commit();
            n.stage(0, 0, true);
            n.commit();
        } catch (...) {
            threw = true;
        }
        fail_new = false;
        check(!threw && n.inspected == 2 && n.hit == 1 && n.miss_all == 1 && n.miss_id[LLAMA_QSA_TOK_R_MULTI_SEQ] == 1 &&
              n.hit + n.miss_all == n.inspected, "commit-nothrow",
              std::string(threw ? "threw" : "no throw") + ", inspected " + std::to_string(n.inspected) + ", miss all " +
              std::to_string(n.miss_all));
        char w[256];
        fail_new = true;
        n.warn_line(CFG | OFF | F16 | MULTI, 0x7f, w, sizeof(w));
        fail_new = false;
        check(std::string(w) == "QWEN4_QSA_TOK_WARN ctx=target class U: device,no_fa,eval_cb,n_stream,kv_type,kpool,build,f16_runs,multi_seq,u25",
              "warn-line-nothrow", w);
        char small[24];
        n.warn_line(CFG | OFF, 0x7f, small, sizeof(small));
        check(std::string(small) == "QWEN4_QSA_TOK_WARN ctx=", "warn-line-truncated", small);
    }

    printf("test-qwen4-qsa-tok-route: %d checks, %d failed\n", n_pass + n_fail, n_fail);
    return n_fail == 0 ? 0 : 1;
}
