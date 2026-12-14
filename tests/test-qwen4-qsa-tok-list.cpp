// The list faults of qwen4.qsa_tok as a kind of the fault counters (src/llama-score-checks.h) and the QWEN4_QSA_TOK_LIST lines of a
// qwen4exp context (src/llama-qsa-tok-list.h), with fake getters: the exact lines of a read, sums over backends, an invalid
// information read, no information getter (not 0 / 0), a list fault failing the decode call that computed it, and the message of a
// failed call naming a list fault apart from the non-finite scores. Each check states its exact values; the program prints
// its check count, rc 1 if a check fails.

#include "llama-qsa-tok-list.h"

#include <cstdio>
#include <limits>
#include <regex>
#include <string>
#include <vector>

namespace {

int n_checks = 0;
int n_failed = 0;

void check(bool ok, const std::string & id, const std::string & text) {
    n_checks++;
    n_failed += ok ? 0 : 1;
    printf("%s %s | %s\n", ok ? "PASS" : "FAIL", id.c_str(), text.c_str());
}

std::string join(const std::vector<std::string> & v) {
    std::string s;
    for (const auto & x : v) {
        s += (s.empty() ? "" : " / ") + x;
    }
    return s;
}

// the line form agreed with the harness
bool line_form(const std::string & l) {
    static const std::regex re("^QWEN4_QSA_TOK_LIST role=(target|mtp) what=(faults|dup|overlap|nonrise) count=[0-9]+ inspected=[0-9]+ ctx=[0-9]+$");
    return std::regex_match(l, re);
}

std::string line(const char * role, const char * what, int64_t count, int64_t inspected, uint64_t ctx) {
    return std::string("QWEN4_QSA_TOK_LIST role=") + role + " what=" + what + " count=" + std::to_string(count) + " inspected=" +
        std::to_string(inspected) + " ctx=" + std::to_string(ctx);
}

std::vector<std::string> lines4(const char * role, int64_t nf, int64_t ns, int64_t dup, int64_t ovl, int64_t nonrise, int64_t checked, uint64_t ctx) {
    return { line(role, "faults", nf, ns, ctx), line(role, "dup", dup, checked, ctx), line(role, "overlap", ovl, checked, ctx),
             line(role, "nonrise", nonrise, checked, ctx) };
}

llama_qsa_tok_info info_of(const std::vector<std::vector<int64_t>> & per_backend) {
    llama_qsa_tok_info info;
    const char * names[4] = { "checked", "dup", "overlap", "nonrise" };
    for (const auto & v : per_backend) {
        info.add("ROCm", names, v.data(), 4);
    }
    return info;
}

// the counters of one fake backend for the call path
struct fake {
    std::vector<std::string> names;
    std::vector<int64_t>     seen;
    std::vector<int64_t>     fault;

    int read(const char ** n, int64_t * s, int64_t * f, int cap) const {
        const int nk = int(names.size());
        for (int i = 0; i < nk && i < cap; ++i) {
            n[i] = names[i].c_str();
            s[i] = seen[i];
            f[i] = fault[i];
        }
        return nk;
    }
};

void test_lines() {
    {
        const llama_fault_counts c = { { { "lightning", 100, 0 }, { "qsa_tok_list", 40, 0 } } };
        const auto info = info_of({ { 40, 0, 0, 7 } });
        const auto got  = llama_qsa_tok_list_lines(false, c, info, 3);
        const auto want = lines4("target", 0, 40, 0, 0, 7, 40, 3);
        check(got == want, "lines-one", join(got));
        for (size_t i = 0; i < 4; ++i) {
            check(i < got.size() && line_form(got[i]), "lines-one-form-" + std::to_string(i), i < got.size() ? got[i] : "missing");
        }
    }
    {
        const llama_fault_counts c = { { { "qsa_tok_list", 40, 2 } }, { { "cert", 5, 0 }, { "qsa_tok_list", 10, 1 } } };
        const auto info = info_of({ { 30, 1, 2, 3 }, { 10, 0, 1, 4 } });
        const auto got  = llama_qsa_tok_list_lines(false, c, info, 9);
        check(got == lines4("target", 3, 50, 1, 3, 7, 40, 9), "lines-two-sources", join(got));
    }
    {
        // no backend gives the kind and none has the information counters: the faults line (nothing inspected), no information line -
        // the counters are not known, never 0 / 0
        const llama_fault_counts c = { { { "cpu", 10, 0 } } };
        const auto got = llama_qsa_tok_list_lines(false, c, llama_qsa_tok_info{}, 1);
        check(got == std::vector<std::string>{ line("target", "faults", 0, 0, 1) }, "lines-no-kind", join(got));
    }
    {
        const llama_qsa_tok_info none;
        check(!none.valid && none.n_src == 0 && none.why == "no backend gives the information counters", "info-none", none.why);
        // a bad read stays invalid after a good one
        llama_qsa_tok_info info;
        const char * bad[3]  = { "checked", "dup", "overlap" };
        const char * good[4] = { "checked", "dup", "overlap", "nonrise" };
        const int64_t v[4] = { 8, 0, 0, 0 };
        info.add("ROCm0", bad, v, 3);
        info.add("ROCm1", good, v, 4);
        check(!info.valid && info.n_src == 2, "info-bad-then-good", info.why);
    }
    {
        const llama_fault_counts c = { { { "qsa_tok_list", 6, 0 } } };
        const auto got = llama_qsa_tok_list_lines(true, c, info_of({ { 6, 0, 0, 0 } }), 12);
        check(got == lines4("mtp", 0, 6, 0, 0, 0, 6, 12), "lines-mtp", join(got));
    }
    {
        // an invalid information read: the faults line only
        const llama_fault_counts c = { { { "qsa_tok_list", 8, 1 } } };
        const std::vector<std::string> want = { line("target", "faults", 1, 8, 2) };
        struct bad { const char * id; std::vector<const char *> names; std::vector<int64_t> values; };
        const std::vector<bad> cases = {
            { "info-three",    { "checked", "dup", "overlap" },             { 8, 0, 0 } },
            { "info-unknown",  { "checked", "dup", "overlap", "nonrises" }, { 8, 0, 0, 0 } },
            { "info-repeated", { "checked", "dup", "dup", "nonrise" },      { 8, 0, 0, 0 } },
            { "info-negative", { "checked", "dup", "overlap", "nonrise" },  { 8, -1, 0, 0 } },
        };
        for (const auto & b : cases) {
            llama_qsa_tok_info info;
            info.add("ROCm0", b.names.data(), b.values.data(), int(b.names.size()));
            const auto got = llama_qsa_tok_list_lines(false, c, info, 2);
            check(!info.valid && got == want, std::string("lines-") + b.id, join(got) + " | " + info.why);
        }
    }
    {
        const int64_t big = std::numeric_limits<int64_t>::max() - 1;
        const llama_fault_counts c = { { { "qsa_tok_list", big, 0 } }, { { "qsa_tok_list", big, 0 } } };
        int64_t nf = -1;
        int64_t ns = -1;
        llama_qsa_tok_list_kind(c, nf, ns);
        check(nf == 0 && ns == std::numeric_limits<int64_t>::max(), "lines-saturate", std::to_string(nf) + " / " + std::to_string(ns));
    }
    {
        const llama_fault_counts c = { { { "qsa_tok_lists", 5, 5 }, { "qsa_tok_list", 7, 0 } } };
        int64_t nf = -1;
        int64_t ns = -1;
        llama_qsa_tok_list_kind(c, nf, ns);
        check(std::string(LLAMA_QSA_TOK_LIST_KIND) == "qsa_tok_list" && nf == 0 && ns == 7, "kind-name",
                std::string(LLAMA_QSA_TOK_LIST_KIND) + " " + std::to_string(nf) + " / " + std::to_string(ns));
    }
}

// a list fault fails the call through the fault counters: the caller's fail() (llama_context: fail_owners, which removes every owner of
// the call) runs exactly once and the call returns -3; a clean call after it returns 0 without fail()
void test_call() {
    fake f;
    f.names = { "lightning", "qsa_tok_list" };
    f.seen  = { 0, 0 };
    f.fault = { 0, 0 };
    llama_fault_checks fc;
    std::string why;
    const bool ok = fc.init({ { "ROCm0", [&f](const char ** n, int64_t * s, int64_t * fl, int cap) { return f.read(n, s, fl, cap); } } }, why);
    check(ok, "call-init", why);
    if (!ok) {
        return;
    }
    const auto run = [&](int64_t lists, int64_t faults, int & n_fail) {
        return llama_fault_checked_call(fc,
            [&]() { fc.submitted(); f.seen[1] += lists; f.fault[1] += faults; return 0; },
            [&]() {},
            [&]() { n_fail++; return true; },
            [&](const std::string &) {});
    };
    int nf1 = 0;
    const int rc1 = run(8, 1, nf1);
    check(rc1 == -3 && nf1 == 1, "call-fault", "rc " + std::to_string(rc1) + ", fail() calls " + std::to_string(nf1));
    int nf2 = 0;
    const int rc2 = run(8, 0, nf2);
    check(rc2 == 0 && nf2 == 0, "call-clean", "rc " + std::to_string(rc2) + ", fail() calls " + std::to_string(nf2));
    const auto got = llama_qsa_tok_list_lines(false, fc.get_base(), llama_qsa_tok_info{}, 4);
    check(!got.empty() && got[0] == line("target", "faults", 1, 16, 4), "call-lines", got.empty() ? "none" : got[0]);
}

// the message of a failed call names a list fault as such; a score fault keeps the text of before
void test_call_text() {
    check(llama_fault_call_text(3, 0) == "3 visible non-finite indexer scores in this call" &&
          llama_fault_call_text(0, 2) == "2 own-list faults of qwen4.qsa_tok (kind qsa_tok_list) in this call" &&
          llama_fault_call_text(1, 2) == "1 visible non-finite indexer scores and 2 own-list faults of qwen4.qsa_tok (kind qsa_tok_list) in this call",
          "call-text", llama_fault_call_text(1, 2));
    fake f;
    f.names = { "lightning", "qsa_tok_list" };
    f.seen  = { 0, 0 };
    f.fault = { 0, 0 };
    llama_fault_checks fc;
    std::string why;
    if (!fc.init({ { "ROCm0", [&f](const char ** n, int64_t * s, int64_t * fl, int cap) { return f.read(n, s, fl, cap); } } }, why)) {
        check(false, "call-msg-init", why);
        return;
    }
    const auto run = [&](int64_t score_faults, int64_t list_faults) {
        std::string msg;
        llama_fault_checked_call(fc,
            [&]() { fc.submitted(); f.seen[0] += 4; f.fault[0] += score_faults; f.seen[1] += 4; f.fault[1] += list_faults; return 0; },
            [&]() {},
            [&]() { return true; },
            [&](const std::string & m) { msg += m; });
        return msg;
    };
    const std::string tail = ": it fails, its sequences are removed from the memory";
    const std::string a = run(0, 1), b = run(2, 0), c = run(1, 3);
    check(a == "1 own-list faults of qwen4.qsa_tok (kind qsa_tok_list) in this call" + tail, "call-msg-list", a);
    check(b == "2 visible non-finite indexer scores in this call" + tail, "call-msg-score", b);
    check(c == "1 visible non-finite indexer scores and 3 own-list faults of qwen4.qsa_tok (kind qsa_tok_list) in this call" + tail,
          "call-msg-both", c);
}

} // namespace

int main() {
    test_lines();
    test_call();
    test_call_text();
    printf("%d checks, %d failed\n", n_checks, n_failed);
    return n_failed == 0 ? 0 : 1;
}
