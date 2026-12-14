// Host test of qwen4-gate-lines.h: the bindings of the on and off arms of the qwen4-iso / qwen4-dvd tests on built line sets.
// Each case gives the exact checks that are not OK (name and verdict) and the aggregate; every other check must be OK.
#include "qwen4-gate-lines.h"

#include <algorithm>
#include <cstdio>
#include <set>
#include <string>
#include <utility>
#include <vector>

static int g_n = 0, g_fail = 0;

static void check(bool ok, const std::string & what) {
    g_n++;
    if (!ok) {
        g_fail++;
        printf("FAIL %s\n", what.c_str());
    }
}

// the lines of one context as libllama prints them
struct ctx_lines {
    std::string role;
    std::string u25 = "idle", cls = "F", qsa_tok = "on", qsa_tok_body = "on", test_flag = "1", cfg_u = "none";
    int64_t     hit = 7;
    int64_t     miss_all = 0, miss_u25 = 0, miss_other = 0;
    std::vector<std::pair<std::string, int64_t>> ids; // non-zero ids
    int64_t     failed = 0;
    bool        witness = true;
    std::string one_seq = "1 (forced: qwen4exp on gfx1103)", override_ = "off";
    int64_t     so_stores = 10, so_insp = 3, so_attn = 0; // the STORE_ONLY lines of the mtp role (so_insp: its store-only graphs)
    int64_t     zero_output = 0;                             // graphs without an output that are not store-only

    int64_t inspected() const {
        return hit + miss_all;
    }

    std::vector<std::string> lines() const {
        std::vector<std::string> res;
        const std::string ctx = "ctx=" + role;
        if (witness) {
            res.push_back("LLAMA_CTX_WITNESS arch=qwen4exp " + ctx + " attn_devs=ROCm0(gfx1103) sched_invariant=0 ubatch_one_seq=" + one_seq + " "
                "override=" + override_ + " flash_attn=1 trace=none test_flag=" + test_flag + " u25=" + u25 + " class=" + cls + " cfg_u=" + cfg_u +
                " qsa_tok=" + qsa_tok + " qsa_tok_body=" + qsa_tok_body + " mode_force=off test_arm=n/a check=n/a");
        }
        const std::string insp = " inspected=" + std::to_string(inspected());
        res.push_back("QWEN4_QSA_TOK_HIT " + ctx + " kind=" + (role == "mtp" ? "draft_q8_0" : "target") + " count=" + std::to_string(hit) + insp);
        res.push_back("QWEN4_QSA_TOK_MISS " + ctx + " reason=all count=" + std::to_string(miss_all) + insp);
        res.push_back("QWEN4_QSA_TOK_MISS " + ctx + " reason=u25 count=" + std::to_string(miss_u25) + insp);
        res.push_back("QWEN4_QSA_TOK_MISS " + ctx + " reason=other count=" + std::to_string(miss_other) + insp);
        for (int id = 0; id < QWEN4_GATE_N_REASON_IDS; id++) {
            int64_t c = 0;
            for (const auto & kv : ids) {
                if (kv.first == QWEN4_GATE_REASON_IDS[id]) {
                    c = kv.second;
                }
            }
            res.push_back(std::string("QWEN4_QSA_TOK_MISS ") + ctx + " reason=" + QWEN4_GATE_REASON_IDS[id] + " count=" + std::to_string(c) + insp);
        }
        if (role == "mtp") {
            res.push_back("QWEN4_QSA_STORE_ONLY ctx=mtp what=stores count=" + std::to_string(so_stores) + " inspected=" + std::to_string(so_insp));
            res.push_back("QWEN4_QSA_STORE_ONLY ctx=mtp what=attention_nodes count=" + std::to_string(so_attn) + " inspected=" + std::to_string(so_insp));
        }
        // as the producer counts them (llama-qsa-tok-route.h): computed = inspected + zero_output + the store-only graphs (mtp only)
        const int64_t computed = inspected() + zero_output + (role == "mtp" ? so_insp : 0);
        res.push_back("QWEN4_QSA_TOK_ATTEMPT " + ctx + " staged=" + std::to_string(computed) + " computed=" + std::to_string(computed) +
            " failed=" + std::to_string(failed) + " zero_output=" + std::to_string(zero_output) + " zero_output_f=0");
        return res;
    }
};

static ctx_lines off_ctx(const std::string & role) {
    ctx_lines c;
    c.role = role;
    c.u25 = "acts";
    c.cls = "U";
    c.qsa_tok = "off";
    c.qsa_tok_body = "off";
    c.hit = 0;
    c.miss_all = 5;
    c.miss_u25 = 5;
    return c;
}

static ctx_lines on_ctx(const std::string & role) {
    ctx_lines c;
    c.role = role;
    return c;
}

static std::vector<std::string> join(const std::vector<ctx_lines> & cs) {
    std::vector<std::string> res;
    for (const auto & c : cs) {
        for (const auto & l : c.lines()) {
            res.push_back(l);
        }
    }
    return res;
}

// the case: lines, arm, the exact set of (check name, verdict) that are not OK, the aggregate
static void run_case(const std::string & name, const std::vector<std::string> & lines, qwen4_gate_arm arm,
        const std::set<std::pair<std::string, int>> & want_bad, int want_aggr, bool allow_idle = false,
        const std::vector<std::string> & roles = { "target", "mtp" }, const std::map<std::string, std::string> & extra = {},
        const qwen4_gate_requests * requests = nullptr) {
    const auto res = qwen4_gate_bind(lines, arm, roles, allow_idle, extra, requests);
    std::set<std::pair<std::string, int>> bad;
    for (const auto & r : res) {
        if (r.verdict != QWEN4_GATE_OK) {
            bad.insert({ r.name, r.verdict });
        }
    }
    std::string got;
    for (const auto & b : bad) {
        got += " " + b.first + ":" + qwen4_gate_verdict_name(b.second);
    }
    check(bad == want_bad, name + ": not-OK checks" + (got.empty() ? " none" : got));
    check(qwen4_gate_aggregate(res) == want_aggr, name + ": aggregate " + qwen4_gate_verdict_name(qwen4_gate_aggregate(res)));
    printf("case %-28s %zu checks, not OK:%s -> %s\n", name.c_str(), res.size(), got.empty() ? " none" : got.c_str(),
            qwen4_gate_verdict_name(qwen4_gate_aggregate(res)));
}

int main() {
    const int F = QWEN4_GATE_FAIL, I = QWEN4_GATE_INVALID;

    // the log assembler: pieces of a line, a line without a tag, two lines in one piece
    {
        qwen4_gate_lines g;
        g.add("LLAMA_CTX_WIT");
        g.add("NESS arch=qwen4exp ctx=target\nllama_context: n_ctx = 9728\nQWEN4_QSA_TOK_HIT ctx=target kind=target count=1 inspected=1\nQWEN4_QSA");
        check(g.lines.size() == 2 && g.lines[0] == "LLAMA_CTX_WITNESS arch=qwen4exp ctx=target" &&
              g.lines[1] == "QWEN4_QSA_TOK_HIT ctx=target kind=target count=1 inspected=1" && g.part == "QWEN4_QSA",
              "assembler: 2 gate lines, the other line dropped, the open piece kept");
    }
    // the fields: a group in parentheses is part of the value before it, a key given twice or a token without '=' does not parse
    {
        std::map<std::string, std::string> f;
        check(qwen4_gate_fields("LLAMA_CTX_WITNESS a=1 b=2 (x: y z) c=ROCm0(gfx1103)", f) && f.size() == 3 && f["b"] == "2 (x: y z)" &&
              f["c"] == "ROCm0(gfx1103)", "fields: group and device");
        check(!qwen4_gate_fields("LLAMA_CTX_WITNESS a=1 a=2", f), "fields: key twice");
        check(!qwen4_gate_fields("LLAMA_CTX_WITNESS a=1 b", f), "fields: token without =");
        int64_t n = 0;
        f = { { "count", "-1" } };
        check(!qwen4_gate_count(f, "count", n), "count: a sign does not parse");
    }

    run_case("on", join({ on_ctx("target"), on_ctx("mtp") }), QWEN4_GATE_ARM_ON, {}, QWEN4_GATE_OK);
    run_case("off", join({ off_ctx("target"), off_ctx("mtp") }), QWEN4_GATE_ARM_OFF, {}, QWEN4_GATE_OK);
    {
        ctx_lines t = on_ctx("target");
        t.miss_all = 3;
        t.miss_u25 = 3;
        run_case("on, 3 ubatches u25", join({ t, on_ctx("mtp") }), QWEN4_GATE_ARM_ON,
                { { "target.route.miss.all", F }, { "target.route.miss.u25", F } }, F);
    }
    {
        ctx_lines t = off_ctx("target");
        t.miss_u25 = 3;
        t.miss_other = 2;
        t.ids = { { "multi_seq", 2 } };
        run_case("off, mixed reasons", join({ t, off_ctx("mtp") }), QWEN4_GATE_ARM_OFF,
                { { "target.route.miss.u25", I }, { "target.route.miss.other", I }, { "target.route.miss.ids", I } }, I);
    }
    {
        auto lines = join({ on_ctx("target"), on_ctx("mtp") });
        lines.erase(std::remove_if(lines.begin(), lines.end(), [](const std::string & l) {
            return l.find("ctx=target reason=shape_guard") != std::string::npos; }), lines.end());
        run_case("on, an id line missing", lines, QWEN4_GATE_ARM_ON, { { "target.route.miss.shape_guard.lines", I } }, I);
    }
    {
        auto lines = join({ on_ctx("target"), on_ctx("mtp") });
        for (const auto & l : on_ctx("mtp").lines()) {
            if (l.find("reason=all ") != std::string::npos) {
                lines.push_back(l);
            }
        }
        run_case("on, a line twice", lines, QWEN4_GATE_ARM_ON, { { "mtp.route.miss.all.lines", I } }, I);
    }
    {
        ctx_lines t = on_ctx("target");
        t.u25 = "ignored";
        run_case("on, u25 ignored", join({ t, on_ctx("mtp") }), QWEN4_GATE_ARM_ON, { { "target.witness.values", I } }, I);
    }
    {
        ctx_lines m = on_ctx("mtp");
        m.witness = false;
        run_case("on, no mtp witness", join({ on_ctx("target"), m }), QWEN4_GATE_ARM_ON, { { "mtp.witness.lines", I } }, I);
    }
    {
        auto lines = join({ on_ctx("target"), on_ctx("mtp") });
        lines.push_back("QWEN4_QSA_TOK_DROP ctx=target what=lines");
        run_case("on, a DROP line", lines, QWEN4_GATE_ARM_ON, { { "target.route.drop", I } }, I);
    }
    {
        ctx_lines t = on_ctx("target");
        t.hit = 0;
        run_case("on, no HIT", join({ t, on_ctx("mtp") }), QWEN4_GATE_ARM_ON, { { "target.route.hit", F } }, F);
    }
    {
        ctx_lines t = on_ctx("target");
        t.miss_all = 1;
        t.miss_u25 = 1;
        ctx_lines m = on_ctx("mtp");
        m.witness = false;
        run_case("on, FAIL and INVALID", join({ t, m }), QWEN4_GATE_ARM_ON,
                { { "target.route.miss.all", F }, { "target.route.miss.u25", F }, { "mtp.witness.lines", I } }, F);
    }
    {
        auto lines = join({ on_ctx("target"), on_ctx("mtp") });
        for (auto & l : lines) {
            if (l.find("ctx=mtp reason=kpool") != std::string::npos) {
                l = "QWEN4_QSA_TOK_MISS ctx=mtp reason=kpool count=0 inspected=99";
            }
        }
        run_case("on, inspected not the same", lines, QWEN4_GATE_ARM_ON, { { "mtp.route.inspected", I } }, I);
    }
    {
        ctx_lines t = off_ctx("target");
        t.hit = 2;
        run_case("off, a HIT", join({ t, off_ctx("mtp") }), QWEN4_GATE_ARM_OFF,
                { { "target.route.hit", I }, { "target.route.miss.u25", I } }, I);
    }
    {
        ctx_lines t = on_ctx("target");
        t.failed = 1;
        run_case("on, a failed compute", join({ t, on_ctx("mtp") }), QWEN4_GATE_ARM_ON, { { "target.route.attempt.failed", F } }, F);
    }
    {
        auto lines = join({ on_ctx("target"), on_ctx("mtp") });
        lines.push_back("QWEN4_QSA_TOK_MISS ctx=target reason=body_off count=0 inspected=7");
        run_case("on, an unknown reason", lines, QWEN4_GATE_ARM_ON, { { "target.route.miss.unknown", I } }, I);
    }
    {
        // the off witness on the on arm: every one of its four values is reported in one check
        run_case("on, the off lines", join({ off_ctx("target"), on_ctx("mtp") }), QWEN4_GATE_ARM_ON,
                { { "target.witness.values", I }, { "target.route.hit", F }, { "target.route.miss.all", F }, { "target.route.miss.u25", F } }, F);
    }
    // idle roles (no graph inspected): bound as idle only when the test allows it
    {
        ctx_lines t = on_ctx("target");
        t.hit = 0;
        ctx_lines m = on_ctx("mtp");
        m.hit = 0;
        run_case("on, idle, allowed", join({ t, m }), QWEN4_GATE_ARM_ON, {}, QWEN4_GATE_OK, true);
        run_case("on, idle, not allowed", join({ t, m }), QWEN4_GATE_ARM_ON, { { "target.route.hit", F }, { "mtp.route.hit", F } }, F);
    }
    {
        ctx_lines t = off_ctx("target");
        t.miss_all = 0;
        t.miss_u25 = 0;
        run_case("off, idle target, allowed", join({ t, off_ctx("mtp") }), QWEN4_GATE_ARM_OFF, {}, QWEN4_GATE_OK, true);
    }
    {
        // inspected 0 next to a HIT: not an idle role
        auto lines = join({ on_ctx("target"), on_ctx("mtp") });
        for (auto & l : lines) {
            if (l.compare(0, 18, "QWEN4_QSA_TOK_HIT ") == 0 || l.compare(0, 19, "QWEN4_QSA_TOK_MISS ") == 0) {
                if (l.find("ctx=target") != std::string::npos) {
                    l = l.substr(0, l.find(" inspected=")) + " inspected=0";
                }
            }
        }
        run_case("on, inspected 0 with HIT, allowed", lines, QWEN4_GATE_ARM_ON, { { "target.route.idle", I } }, I, true);
    }
    // split-off (the one-owner split of a call off): mixed ubatches are misses of reason multi_seq
    const auto split_ctx = [](const std::string & role, int64_t multi) {
        ctx_lines c = on_ctx(role);
        c.one_seq   = "0 (test override)";
        c.override_ = "on";
        c.hit       = 4;
        c.miss_all  = multi;
        c.miss_other = multi;
        if (multi > 0) {
            c.ids = { { "multi_seq", multi } };
        }
        return c;
    };
    run_case("split-off", join({ split_ctx("target", 3), split_ctx("mtp", 0) }), QWEN4_GATE_ARM_SPLIT_OFF, {}, QWEN4_GATE_OK);
    run_case("split-off, no mixed ubatch", join({ split_ctx("target", 0), split_ctx("mtp", 0) }), QWEN4_GATE_ARM_SPLIT_OFF,
            { { "target.route.multi_seq", I } }, I);
    {
        ctx_lines t = split_ctx("target", 3);
        t.miss_u25 = 1;
        run_case("split-off, a u25 miss", join({ t, split_ctx("mtp", 0) }), QWEN4_GATE_ARM_SPLIT_OFF, { { "target.route.split", I } }, I);
    }
    run_case("split-off, the split on", join({ on_ctx("target"), split_ctx("mtp", 0) }), QWEN4_GATE_ARM_SPLIT_OFF,
            { { "target.witness.values", I }, { "target.route.multi_seq", I } }, I);
    {
        ctx_lines t = split_ctx("target", 3);
        t.ids = { { "multi_seq", 2 }, { "kv_type", 1 } };
        run_case("split-off, another reason", join({ t, split_ctx("mtp", 0) }), QWEN4_GATE_ARM_SPLIT_OFF,
                { { "target.route.split", I }, { "target.route.miss.ids", I } }, I);
    }
    // the mtp context of a test that only mirrors
    {
        ctx_lines m = on_ctx("mtp");
        m.hit = 0;
        run_case("on, store-only mtp", join({ on_ctx("target"), m }), QWEN4_GATE_ARM_ON, {}, QWEN4_GATE_OK, false, { "target", "mtp:store-only" });
        ctx_lines ma = m;
        ma.so_attn = 2;
        run_case("on, store-only mtp attends", join({ on_ctx("target"), ma }), QWEN4_GATE_ARM_ON, { { "mtp.store_only.attention", F } }, F, false,
                { "target", "mtp:store-only" });
        ctx_lines mh = on_ctx("mtp");
        run_case("on, store-only mtp with a HIT", join({ on_ctx("target"), mh }), QWEN4_GATE_ARM_ON,
                { { "mtp.route.idle", F }, { "mtp.store_only.exclusive", F } }, F, false, { "target", "mtp:store-only" });
        ctx_lines mz = m;
        mz.zero_output = 2;
        run_case("on, store-only mtp with zero-output graphs", join({ on_ctx("target"), mz }), QWEN4_GATE_ARM_ON,
                { { "mtp.store_only.exclusive", F } }, F, false, { "target", "mtp:store-only" });
        ctx_lines mo = off_ctx("mtp");
        mo.miss_all = 0;
        mo.miss_u25 = 0;
        run_case("off, store-only mtp", join({ off_ctx("target"), mo }), QWEN4_GATE_ARM_OFF, {}, QWEN4_GATE_OK, false, { "target", "mtp:store-only" });
        ctx_lines m0 = m;
        m0.so_stores = 0;
        run_case("on, store-only mtp stores nothing", join({ on_ctx("target"), m0 }), QWEN4_GATE_ARM_ON, { { "mtp.store_only.stores", I } }, I, false,
                { "target", "mtp:store-only" });
        run_case("on, unknown role mode", join({ on_ctx("target"), on_ctx("mtp") }), QWEN4_GATE_ARM_ON, { { "mtp.mode", I } }, I, false,
                { "target", "mtp:mirror" });
    }
    // the mtp context of a server that only mirrors: the one routed graph of the load probe (common_context_can_seq_rm) and its mirrors;
    // the requests of the server (posted, n_draft of each final result, a draft call drafts >= 1 token): rq the expected ones
    {
        const std::vector<std::string> rp = { "target", "mtp:store-only+probe" };
        const qwen4_gate_requests rq = { 2, { 0, 0 }, true };
        ctx_lines p = on_ctx("mtp");
        p.hit = 1;
        run_case("on, store-only+probe mtp", join({ on_ctx("target"), p }), QWEN4_GATE_ARM_ON, {}, QWEN4_GATE_OK, false, rp, {}, &rq);
        ctx_lines p0 = p;
        p0.hit = 0;
        run_case("on, store-only+probe mtp without the probe", join({ on_ctx("target"), p0 }), QWEN4_GATE_ARM_ON,
                { { "mtp.route.probe", F }, { "mtp.store_only.exclusive", F } }, F, false, rp, {}, &rq);
        ctx_lines p2 = p;
        p2.hit = 2;
        run_case("on, store-only+probe mtp that drafted one graph", join({ on_ctx("target"), p2 }), QWEN4_GATE_ARM_ON,
                { { "mtp.route.probe", F }, { "mtp.store_only.exclusive", F } }, F, false, rp, {}, &rq);
        ctx_lines pu = p;
        pu.hit = 0;
        pu.miss_all = 1;
        pu.miss_other = 1;
        pu.ids = { { "sched_only", 1 } };
        run_case("on, store-only+probe mtp, the probe class U", join({ on_ctx("target"), pu }), QWEN4_GATE_ARM_ON,
                { { "mtp.route.probe", F }, { "mtp.route.miss.other", F }, { "mtp.route.miss.ids", F } }, F, false, rp, {}, &rq);
        ctx_lines pz = p;
        pz.zero_output = 1;
        run_case("on, store-only+probe mtp with a zero-output graph", join({ on_ctx("target"), pz }), QWEN4_GATE_ARM_ON,
                { { "mtp.store_only.exclusive", F } }, F, false, rp, {}, &rq);
        ctx_lines po = off_ctx("mtp");
        po.miss_all = 1;
        po.miss_u25 = 1;
        run_case("off, store-only+probe mtp", join({ off_ctx("target"), po }), QWEN4_GATE_ARM_OFF, {}, QWEN4_GATE_OK, false, rp, {}, &rq);
        ctx_lines po2 = po;
        po2.miss_all = 2;
        po2.miss_u25 = 2;
        run_case("off, store-only+probe mtp that drafted one graph", join({ off_ctx("target"), po2 }), QWEN4_GATE_ARM_OFF,
                { { "mtp.route.probe", I }, { "mtp.store_only.exclusive", I } }, I, false, rp, {}, &rq);
        // the probe gone and one draft ubatch: the route lines of the expected server (p), only the requests tell the draft
        const qwen4_gate_requests rd = { 2, { 0, 1 }, true };
        run_case("on, store-only+probe mtp, no probe, a request drafted", join({ on_ctx("target"), p }), QWEN4_GATE_ARM_ON,
                { { "mtp.draft.none", F } }, F, false, rp, {}, &rd);
        const qwen4_gate_requests rdm = { 2, { 1, -1 }, true };
        run_case("on, store-only+probe mtp, a request drafted, one without a final result", join({ on_ctx("target"), p }), QWEN4_GATE_ARM_ON,
                { { "mtp.draft.none", F } }, F, false, rp, {}, &rdm);
        const qwen4_gate_requests rn = { 2, { 0, -1 }, true };
        run_case("on, store-only+probe mtp, a request without a final result", join({ on_ctx("target"), p }), QWEN4_GATE_ARM_ON,
                { { "mtp.draft.none", I } }, I, false, rp, {}, &rn);
        const qwen4_gate_requests rr = { 2, { 0 }, true };
        run_case("on, store-only+probe mtp, a posted request not read", join({ on_ctx("target"), p }), QWEN4_GATE_ARM_ON,
                { { "mtp.draft.none", I } }, I, false, rp, {}, &rr);
        const qwen4_gate_requests r0 = { 0, {}, true };
        run_case("on, store-only+probe mtp, no request", join({ on_ctx("target"), p }), QWEN4_GATE_ARM_ON,
                { { "mtp.draft.none", I } }, I, false, rp, {}, &r0);
        const qwen4_gate_requests rt = { 2, { 0, 0 }, false };
        run_case("on, store-only+probe mtp, a draft call can draft no token", join({ on_ctx("target"), p }), QWEN4_GATE_ARM_ON,
                { { "mtp.draft.none", I } }, I, false, rp, {}, &rt);
        run_case("on, store-only+probe mtp, the requests not counted", join({ on_ctx("target"), p }), QWEN4_GATE_ARM_ON,
                { { "mtp.draft.none", I } }, I, false, rp);
        const qwen4_gate_requests ro = { 1, { 1 }, true };
        run_case("off, store-only+probe mtp, a request drafted", join({ off_ctx("target"), po }), QWEN4_GATE_ARM_OFF,
                { { "mtp.draft.none", I } }, I, false, rp, {}, &ro);
        // the request check does not depend on readable route lines: a repeated mtp HIT line (the counts not readable, no count check)
        // keeps a drafted request FAIL on the on arm (INVALID on the off arm), and an undrafted one OK
        const auto with_hit_twice = [](std::vector<std::string> l) {
            for (size_t i = 0; i < l.size(); i++) {
                if (l[i].rfind("QWEN4_QSA_TOK_HIT ctx=mtp ", 0) == 0) {
                    l.push_back(l[i]);
                    break;
                }
            }
            return l;
        };
        run_case("on, store-only+probe mtp, a repeated HIT line and a drafted request", with_hit_twice(join({ on_ctx("target"), p })),
                QWEN4_GATE_ARM_ON, { { "mtp.route.hit.lines", I }, { "mtp.draft.none", F } }, F, false, rp, {}, &rd);
        run_case("off, store-only+probe mtp, a repeated HIT line and a drafted request", with_hit_twice(join({ off_ctx("target"), po })),
                QWEN4_GATE_ARM_OFF, { { "mtp.route.hit.lines", I }, { "mtp.draft.none", I } }, I, false, rp, {}, &rd);
        run_case("on, store-only+probe mtp, a repeated HIT line, no draft", with_hit_twice(join({ on_ctx("target"), p })),
                QWEN4_GATE_ARM_ON, { { "mtp.route.hit.lines", I } }, I, false, rp, {}, &rq);
        // the posted count missing: a drafted token read is still a draft (FAIL); without one the requests are INVALID
        const qwen4_gate_requests rpd = { -1, { 1 }, true };
        run_case("on, store-only+probe mtp, posted not counted, a request drafted", join({ on_ctx("target"), p }), QWEN4_GATE_ARM_ON,
                { { "mtp.draft.none", F } }, F, false, rp, {}, &rpd);
        const qwen4_gate_requests rp0 = { -1, { 0 }, true };
        run_case("on, store-only+probe mtp, posted not counted, no draft", join({ on_ctx("target"), p }), QWEN4_GATE_ARM_ON,
                { { "mtp.draft.none", I } }, I, false, rp, {}, &rp0);
        // a plain store-only role does not read the requests (its route lines show no routed graph at all)
        ctx_lines m = on_ctx("mtp");
        m.hit = 0;
        run_case("on, store-only mtp with a drafted request", join({ on_ctx("target"), m }), QWEN4_GATE_ARM_ON, {}, QWEN4_GATE_OK, false,
                { "target", "mtp:store-only" }, {}, &rd);
    }
    // the contexts of a server that computes nothing (it only loads the model)
    {
        ctx_lines t = on_ctx("target");
        t.hit = 0;
        ctx_lines m = on_ctx("mtp");
        m.hit = 0;
        m.so_stores = 0;
        m.so_insp = 0;
        run_case("on, unused", join({ t, m }), QWEN4_GATE_ARM_ON, {}, QWEN4_GATE_OK, false, { "target:unused", "mtp:unused" });
        ctx_lines ms = m;
        ms.so_stores = 10;
        ms.so_insp = 3;
        run_case("on, unused mtp that stored", join({ t, ms }), QWEN4_GATE_ARM_ON, { { "mtp.unused.store_only", I }, { "mtp.unused.attempt", I } }, I,
                false, { "target:unused", "mtp:unused" });
        run_case("on, unused target that computed", join({ on_ctx("target"), m }), QWEN4_GATE_ARM_ON,
                { { "target.route.idle", I }, { "target.unused.attempt", I } }, I, false, { "target:unused", "mtp:unused" });
    }
    // more witness values of the test (the first word of a value with a group)
    {
        const std::map<std::string, std::string> extra = { { "override", "off" }, { "ubatch_one_seq", "1" } };
        run_case("on, witness extra", join({ on_ctx("target"), on_ctx("mtp") }), QWEN4_GATE_ARM_ON, {}, QWEN4_GATE_OK, false, { "target", "mtp" }, extra);
        ctx_lines t = on_ctx("target");
        t.one_seq = "0 (test override)";
        run_case("on, witness extra off", join({ t, on_ctx("mtp") }), QWEN4_GATE_ARM_ON, { { "target.witness.values", I } }, I, false, { "target", "mtp" },
                extra);
    }

    printf("%d checks, %d failed\n", g_n, g_fail);
    return g_fail == 0 ? 0 : 1;
}
