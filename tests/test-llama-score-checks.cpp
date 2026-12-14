// The fault counters of a decode call (src/llama-score-checks.h) with fake getters: what a call returns, when it fails its owners (the
// caller's cleanup, here a fake) and when a call or a context is refused. Each check states its exact values; the program prints its
// check count, rc 1 if a check fails.

#include "../src/llama-score-checks.h"

#include <cstdio>
#include <limits>
#include <set>
#include <stdexcept>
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

// the counters of one fake backend; with set_n the getter returns n_ret instead of the count of its names
struct fake {
    std::vector<std::string> names;
    std::vector<int64_t>     seen;
    std::vector<int64_t>     fault;
    bool                     set_n = false;
    int                      n_ret = 0;
    bool                     null_name = false;
    bool                     throws = false;

    int read(const char ** n, int64_t * s, int64_t * f, int cap) const {
        if (throws) {
            throw std::runtime_error("getter");
        }
        const int nk = int(names.size());
        for (int i = 0; i < nk && i < cap; ++i) {
            n[i] = null_name && i == 0 ? nullptr : names[i].c_str();
            s[i] = seen[i];
            f[i] = fault[i];
        }
        return set_n ? n_ret : nk;
    }
};

fake make_fake(int n_kinds) {
    fake f;
    for (int i = 0; i < n_kinds; ++i) {
        f.names.push_back("k" + std::to_string(i));
        f.seen.push_back(0);
        f.fault.push_back(0);
    }
    return f;
}

llama_fault_source source_of(const std::string & label, fake & f) {
    return { label, [&f](const char ** n, int64_t * s, int64_t * fl, int cap) { return f.read(n, s, fl, cap); } };
}

// one call through llama_fault_checked_call; the fake cleanup of the caller fails its owners 0 and 2 and returns usable (false: a removal
// failed, the context is unusable); with log_throws every log throws after it records its line
struct call_result {
    int                 rc = 0;
    std::set<int32_t>   removed;
    int                 n_fail = 0;
    std::vector<std::string> lines;
    int                 n_sync = 0;
    bool                ran = false;
    std::string         thrown;
};

template <typename Impl>
call_result run_call(llama_fault_checks & fc, Impl && impl, bool usable = true, bool log_throws = false) {
    call_result r;
    try {
        r.rc = llama_fault_checked_call(fc,
            [&]() { r.ran = true; return impl(); },
            [&]() { r.n_sync++; },
            [&]() { r.n_fail++; r.removed.insert(0); r.removed.insert(2); return usable; },
            [&](const std::string & m) {
                r.lines.push_back(m);
                if (log_throws) {
                    throw std::runtime_error("log");
                }
            });
    } catch (const std::runtime_error & e) {
        r.thrown = std::string("runtime_error: ") + e.what();
    }
    return r;
}

std::string desc(const call_result & r) {
    std::string s = "rc " + std::to_string(r.rc) + ", ran " + std::to_string(r.ran) + ", sync " + std::to_string(r.n_sync) + ", removed {";
    for (int32_t x : r.removed) {
        s += " " + std::to_string(x);
    }
    s += " }, lines " + std::to_string(r.lines.size());
    if (!r.lines.empty()) {
        s += " [" + r.lines.back() + "]";
    }
    if (!r.thrown.empty()) {
        s += ", thrown " + r.thrown;
    }
    return s;
}

bool removed_owners(const call_result & r) { return r.n_fail == 1 && r.removed == std::set<int32_t>{ 0, 2 }; }

} // namespace

int main() {
    // capacity: 16 kinds are read, 17 refuse the context; a kind without a name or twice refuses it too
    {
        fake f16 = make_fake(16);
        llama_fault_checks fc;
        std::string why;
        check(fc.init({ source_of("B16", f16) }, why), "init/16", "16 kinds: the context is made (" + why + ")");
        fake f17 = make_fake(17);
        f17.set_n = true;
        f17.n_ret = 17;
        llama_fault_checks fc17;
        why.clear();
        const bool ok17 = fc17.init({ source_of("B17", f17) }, why);
        check(!ok17 && why == "B17 gives 17 kinds, a read holds 0 to 16", "init/17", "17 kinds: refused (" + why + ")");
        fake fd = make_fake(2);
        fd.names[1] = "k0";
        llama_fault_checks fcd;
        why.clear();
        check(!fcd.init({ source_of("BD", fd) }, why) && why == "BD gives a kind without a name or twice", "init/dup", "a kind twice: refused (" + why + ")");
        fake fn = make_fake(2);
        fn.null_name = true;
        llama_fault_checks fcn;
        why.clear();
        check(!fcn.init({ source_of("BN", fn) }, why) && why == "BN gives a kind without a name or twice", "init/null", "a kind without a name: refused (" + why + ")");
    }

    // a fault counted between calls fails no call; a fault of a call that submitted a graph fails it and removes its owners only
    {
        fake a = make_fake(2);
        fake b = make_fake(1);
        llama_fault_checks fc;
        std::string why;
        fc.init({ source_of("A", a), source_of("B", b) }, why);
        a.fault[1] += 5;
        a.seen[1]  += 9;
        const call_result r1 = run_call(fc, [&]() { return 0; });
        check(r1.rc == 0 && r1.ran && r1.removed.empty() && r1.lines.size() == 1 && r1.lines[0] == "5 faults were counted outside a decode call: they fail no call",
            "bump/between", "a bump between calls: " + desc(r1));
        const call_result r2 = run_call(fc, [&]() { fc.submitted(); b.seen[0] += 4; b.fault[0] += 3; return 0; });
        check(r2.rc == -3 && removed_owners(r2) && r2.n_sync == 1 && r2.lines.size() == 1 &&
            r2.lines[0] == "3 visible non-finite indexer scores in this call: it fails, its sequences are removed from the memory",
            "fault/submitted", "a fault after the submission: " + desc(r2));
        const call_result r3 = run_call(fc, [&]() { fc.submitted(); return 0; });
        check(r3.rc == 0 && r3.removed.empty() && r3.lines.empty(), "fault/next", "the next call: " + desc(r3));
    }

    // a call that submitted no graph keeps its sequences and returns its own code, also when a count changed meanwhile
    {
        fake a = make_fake(2);
        llama_fault_checks fc;
        std::string why;
        fc.init({ source_of("A", a) }, why);
        const call_result r1 = run_call(fc, [&]() { return -1; });
        check(r1.rc == -1 && r1.ran && r1.removed.empty() && r1.lines.empty(), "presubmit/refusal", "refused before the submission: " + desc(r1));
        const call_result r2 = run_call(fc, [&]() { a.seen[0] += 2; a.fault[0] += 2; return -1; });
        check(r2.rc == -1 && r2.removed.empty() && r2.lines.size() == 1 &&
            r2.lines[0] == "2 faults were counted in a call that submitted no graph: its sequences are kept", "presubmit/changed",
            "a count changed in a call without a submission: " + desc(r2));
        const call_result r3 = run_call(fc, [&]() { fc.submitted(); return 0; });
        check(r3.rc == 0 && r3.removed.empty() && r3.lines.empty(), "presubmit/next", "the next call: " + desc(r3));
    }

    // the kinds at the entry of a call: a kind twice (same count) or another kind refuses the call before it runs, nothing changes
    {
        fake a = make_fake(2);
        llama_fault_checks fc;
        std::string why;
        fc.init({ source_of("A", a) }, why);
        a.names[1] = "k0";
        const call_result r1 = run_call(fc, [&]() { fc.submitted(); return 0; });
        check(r1.rc == -3 && !r1.ran && r1.removed.empty() && r1.lines.size() == 1 &&
            r1.lines[0] == "the fault counters cannot be read (A gives a kind without a name or twice): the call is refused before it runs",
            "entry/dup", "a kind twice at the entry: " + desc(r1));
        a.names[1] = "other";
        const call_result r2 = run_call(fc, [&]() { fc.submitted(); return 0; });
        check(r2.rc == -3 && !r2.ran && r2.removed.empty() && r2.lines.size() == 1 &&
            r2.lines[0] == "the fault counters do not match the ones of the context (A no longer gives the kind k1): the call is refused before it runs",
            "entry/changed", "another kind at the entry: " + desc(r2));
        a.names[1] = "k1";
        const call_result r3 = run_call(fc, [&]() { fc.submitted(); return 0; });
        check(r3.rc == 0 && r3.ran && r3.removed.empty() && r3.lines.empty(), "entry/restored", "the kinds of the context again: " + desc(r3));
    }

    // the kinds after a submission: a kind twice or a count that went down fails the call (each kind against its own baseline: +2 on one
    // kind and -2 on another is no 0), and the next call is refused until the counters match again
    {
        fake a = make_fake(2);
        llama_fault_checks fc;
        std::string why;
        fc.init({ source_of("A", a) }, why);
        const call_result r1 = run_call(fc, [&]() { fc.submitted(); a.names[1] = "k0"; return 0; });
        check(r1.rc == -3 && removed_owners(r1) && r1.lines.size() == 1 &&
            r1.lines[0] == "the fault counters are not valid (A gives a kind without a name or twice): it fails, its sequences are removed from the memory",
            "exit/dup", "a kind twice after the submission: " + desc(r1));
        const call_result r2 = run_call(fc, [&]() { return 0; });
        check(r2.rc == -3 && !r2.ran, "exit/dup-next", "the next call is refused: " + desc(r2));
        a.names[1] = "k1";
        a.seen[0]  = 10;
        a.seen[1]  = 10;
        a.fault[0] = 5;
        a.fault[1] = 5;
        const call_result r3 = run_call(fc, [&]() { return 0; });
        check(r3.rc == 0 && r3.ran && r3.lines.size() == 1 && r3.lines[0] == "10 faults were counted outside a decode call: they fail no call",
            "exit/restored", "the counters match again: " + desc(r3));
        const call_result r4 = run_call(fc, [&]() { fc.submitted(); a.fault[0] += 2; a.fault[1] -= 2; return 0; });
        check(r4.rc == -3 && removed_owners(r4) && r4.lines.size() == 1 &&
            r4.lines[0] == "the fault counters are not valid (A/k1 counts went down): it fails, its sequences are removed from the memory",
            "exit/down", "+2 and -2 on two kinds: " + desc(r4));
    }

    // a source without kinds at creation stays a source: a kind that appears later refuses the call
    {
        fake z = make_fake(0);
        llama_fault_checks fc;
        std::string why;
        check(fc.init({ source_of("Z", z) }, why) && !fc.empty(), "zero/init", "a source with 0 kinds is kept");
        z = make_fake(1);
        const call_result r1 = run_call(fc, [&]() { return 0; });
        check(r1.rc == -3 && !r1.ran && r1.lines.size() == 1 &&
            r1.lines[0] == "the fault counters do not match the ones of the context (Z gives 1 kinds, it gave 0): the call is refused before it runs",
            "zero/later", "a kind of a source that had none: " + desc(r1));
    }

    // an exception after the first piece of a call with two owners: the end of the call is handled (owners removed, the live control
    // kept), then the same exception reaches the caller
    {
        fake a = make_fake(1);
        llama_fault_checks fc;
        std::string why;
        fc.init({ source_of("A", a) }, why);
        const call_result r1 = run_call(fc, [&]() -> int { fc.submitted(); a.seen[0] += 2048; a.fault[0] += 1024; throw std::runtime_error("abort in piece 2"); });
        check(r1.thrown == "runtime_error: abort in piece 2", "throw/identity", "the exception of the call reaches the caller: " + desc(r1));
        check(removed_owners(r1) && r1.n_sync == 1 && r1.lines.size() == 1 &&
            r1.lines[0] == "1024 visible non-finite indexer scores in this call: it fails, its sequences are removed from the memory",
            "throw/removed", "owners 0 and 2 removed, sequence 1 kept: " + desc(r1));
        const call_result r2 = run_call(fc, [&]() -> int { fc.submitted(); throw std::runtime_error("no fault"); });
        check(r2.thrown == "runtime_error: no fault" && r2.removed.empty() && r2.lines.empty(), "throw/nofault",
            "an exception without a fault removes nothing: " + desc(r2));
    }

    // a cleanup that leaves the context unusable is named in the line; the checks hold no latch of their own (the context refuses its
    // entries while it is unusable): the next call through the same checks runs
    {
        fake a = make_fake(1);
        llama_fault_checks fc;
        std::string why;
        fc.init({ source_of("A", a) }, why);
        const call_result r1 = run_call(fc, [&]() { fc.submitted(); a.seen[0] += 1; a.fault[0] += 1; return 0; }, false);
        check(r1.rc == -3 && removed_owners(r1) && r1.lines.size() == 1 &&
            r1.lines[0] == "1 visible non-finite indexer scores in this call: it fails, its sequences are removed from the memory; a sequence of the call could not be removed from the memory: the context is unusable",
            "unusable/fail", "the cleanup leaves the context unusable: " + desc(r1));
        const call_result r2 = run_call(fc, [&]() { return 0; });
        check(r2.rc == 0 && r2.ran && r2.n_fail == 0 && r2.lines.empty(), "unusable/no-latch", "the next call through the checks: " + desc(r2));
    }

    // a getter that throws at the end of a call: with a submitted graph the call fails all the same, without one it keeps its sequences;
    // the exception does not leave the call
    {
        fake a = make_fake(1);
        llama_fault_checks fc;
        std::string why;
        fc.init({ source_of("A", a) }, why);
        const call_result r1 = run_call(fc, [&]() { fc.submitted(); a.throws = true; return 0; });
        check(r1.rc == -3 && removed_owners(r1) && r1.thrown.empty() && r1.lines.size() == 1 &&
            r1.lines[0] == "the fault counters cannot be read at the end of the call: it fails, its sequences are removed from the memory",
            "end/throw-submitted", "the getter throws after the submission: " + desc(r1));
        a.throws = false;
        const call_result r2 = run_call(fc, [&]() { a.throws = true; return -1; });
        check(r2.rc == -1 && r2.n_fail == 0 && r2.thrown.empty() && r2.lines.size() == 1 &&
            r2.lines[0] == "the fault counters cannot be read at the end of a call that submitted no graph: its sequences are kept",
            "end/throw-presubmit", "the getter throws in a call without a submission: " + desc(r2));
    }

    // an exception of the call and a log that throws while the end of the call is handled: the owners are failed, and the exception of
    // the call (not the log's) reaches the caller
    {
        fake a = make_fake(1);
        llama_fault_checks fc;
        std::string why;
        fc.init({ source_of("A", a) }, why);
        const call_result r1 = run_call(fc, [&]() -> int { fc.submitted(); a.seen[0] += 4; a.fault[0] += 4; throw std::runtime_error("abort in piece 2"); },
            true, true);
        check(r1.thrown == "runtime_error: abort in piece 2" && removed_owners(r1) && r1.n_sync == 1 && r1.lines.size() == 1 &&
            r1.lines[0] == "4 visible non-finite indexer scores in this call: it fails, its sequences are removed from the memory",
            "throw/log-throws", "the exception of the call wins over the log's: " + desc(r1));
    }

    // counts a getter must not give: negative, more faults than events (refused at creation and at the entry); huge counts on two kinds
    // add up without an overflow (the sum saturates) and fail the call
    {
        fake a = make_fake(2);
        a.seen[0] = -1;
        llama_fault_checks fc;
        std::string why;
        check(!fc.init({ source_of("A", a) }, why) && why == "A/k0 gives the counts -1 / 0", "counts/negative-init", "a negative count: refused (" + why + ")");
        a.seen[0] = 0;
        a.fault[1] = 1;
        why.clear();
        check(!fc.init({ source_of("A", a) }, why) && why == "A/k1 gives the counts 0 / 1", "counts/fault-above-seen", "more faults than events: refused (" + why + ")");
        a.fault[1] = 0;
        llama_fault_checks fc2;
        fc2.init({ source_of("A", a) }, why);
        a.fault[0] = -5;
        const call_result r1 = run_call(fc2, [&]() { fc2.submitted(); return 0; });
        check(r1.rc == -3 && !r1.ran && r1.lines.size() == 1 &&
            r1.lines[0] == "the fault counters cannot be read (A/k0 gives the counts 0 / -5): the call is refused before it runs",
            "counts/negative-entry", "a negative count at the entry: " + desc(r1));
        a.fault[0] = 0;
        const int64_t big = std::numeric_limits<int64_t>::max();
        const call_result r2 = run_call(fc2, [&]() { fc2.submitted(); a.seen[0] = a.seen[1] = big; a.fault[0] = a.fault[1] = big; return 0; });
        check(r2.rc == -3 && removed_owners(r2) && r2.lines.size() == 1 &&
            r2.lines[0] == std::to_string(big) + " visible non-finite indexer scores in this call: it fails, its sequences are removed from the memory",
            "counts/huge", "two kinds at INT64_MAX: " + desc(r2));
    }

    // an invalid count from a getter after the submission fails the call
    {
        fake a = make_fake(1);
        llama_fault_checks fc;
        std::string why;
        fc.init({ source_of("A", a) }, why);
        const call_result r1 = run_call(fc, [&]() { fc.submitted(); a.set_n = true; a.n_ret = -1; return 0; });
        check(r1.rc == -3 && removed_owners(r1) && r1.lines.size() == 1 &&
            r1.lines[0] == "the fault counters are not valid (A gives -1 kinds, a read holds 0 to 16): it fails, its sequences are removed from the memory",
            "exit/negative", "a getter returns -1: " + desc(r1));
    }

    printf("checks: %d executed, %d failed\n", n_checks, n_failed);
    return n_failed == 0 && n_checks > 0 ? 0 : 1;
}
