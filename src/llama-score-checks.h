#pragma once

// Fault counters that fail the decode call that computed the fault (qwen4exp: the score checks of the indexer). Header-only and
// internal: llama_context fills the sources from the backend procs, the tests fill them with fakes.
//
// A source is one getter on one backend: per kind a name, the events it inspected and the faults among them, summed since the backend
// was created. A read is valid only as a whole: every source gives the kinds it gave when the context was created, one to one
// (names not null and unique, the same set), and no count goes down. Another kind of fault counter (e.g. a list-fault word) is one more
// source with its own getter; it takes the same path.
//
// The checks only decide whether a call fails. The caller fails the owners of the call (llama_context: fail_owners, which removes them
// and, when a removal fails, makes the context unusable with the same latch as any failed decode); the context refuses its entries
// while it is unusable, so the checks hold no latch of their own.

#include <cstdint>
#include <functional>
#include <limits>
#include <set>
#include <string>
#include <vector>

struct llama_fault_kind {
    std::string name;
    int64_t     n_seen  = 0;
    int64_t     n_fault = 0;
};

struct llama_fault_source {
    std::string label; // the backend (or what else gives the counts), for the messages and the counter lines

    // fills up to cap kinds and returns their number; a result < 0 or > cap is an invalid read
    std::function<int(const char ** names, int64_t * n_seen, int64_t * n_fault, int cap)> read;
};

using llama_fault_counts = std::vector<std::vector<llama_fault_kind>>; // per source, its kinds

// the kind that counts the own-list faults of the per-token attention qwen4.qsa_tok (a list fault, not a score); every other kind counts
// visible non-finite indexer scores
static constexpr const char * LLAMA_FAULT_KIND_QSA_TOK_LIST = "qsa_tok_list";

// the faults of a failed call by what they are: the text of the score kinds is the one of before, the list kind is named
static inline std::string llama_fault_call_text(int64_t n_score, int64_t n_list) {
    const std::string s = std::to_string(n_score) + " visible non-finite indexer scores";
    const std::string l = std::to_string(n_list) + " own-list faults of qwen4.qsa_tok (kind " + LLAMA_FAULT_KIND_QSA_TOK_LIST + ")";
    return (n_list == 0 ? s : n_score == 0 ? l : s + " and " + l) + " in this call";
}

class llama_fault_checks {
public:
    static constexpr int n_kinds_max = 16; // the kinds of one source a read holds

    // the sources and their kinds when the context is created; false refuses the context
    bool init(std::vector<llama_fault_source> srcs, std::string & why) {
        sources = std::move(srcs);
        base.clear();
        llama_fault_counts c;
        if (!read_all(c, why)) {
            return false;
        }
        base = std::move(c);
        return true;
    }

    bool empty() const { return sources.empty(); }

    // reads every source: false when a getter gives an invalid number of kinds, a null or a repeated name, or a count that is negative
    // or has more faults than events
    bool read_all(llama_fault_counts & out, std::string & why) const {
        out.assign(sources.size(), {});
        for (size_t i = 0; i < sources.size(); ++i) {
            const char * names[n_kinds_max + 1] = {};
            int64_t      n_seen[n_kinds_max + 1] = {};
            int64_t      n_fault[n_kinds_max + 1] = {};
            const int n = sources[i].read(names, n_seen, n_fault, n_kinds_max);
            if (n < 0 || n > n_kinds_max) {
                why = sources[i].label + " gives " + std::to_string(n) + " kinds, a read holds 0 to " + std::to_string(n_kinds_max);
                return false;
            }
            std::set<std::string> seen;
            for (int k = 0; k < n; ++k) {
                if (names[k] == nullptr || !seen.insert(names[k]).second) {
                    why = sources[i].label + " gives a kind without a name or twice";
                    return false;
                }
                if (n_seen[k] < 0 || n_fault[k] < 0 || n_fault[k] > n_seen[k]) {
                    why = sources[i].label + "/" + names[k] + " gives the counts " + std::to_string(n_seen[k]) + " / " + std::to_string(n_fault[k]);
                    return false;
                }
                out[i].push_back({ names[k], n_seen[k], n_fault[k] });
            }
        }
        return true;
    }

    // the faults in c since the baseline: -1 (with why) when a source does not give its kinds of the baseline one to one or a count
    // went down; each kind is compared with its own baseline before anything is summed, and the sum saturates (counts are >= 0, so a
    // kind's delta cannot overflow)
    int64_t new_faults(const llama_fault_counts & c, std::string & why) const {
        if (c.size() != base.size()) {
            why = "the sources changed";
            return -1;
        }
        int64_t n = 0;
        for (size_t i = 0; i < base.size(); ++i) {
            if (c[i].size() != base[i].size()) {
                why = sources[i].label + " gives " + std::to_string(c[i].size()) + " kinds, it gave " + std::to_string(base[i].size());
                return -1;
            }
            for (const auto & b : base[i]) {
                const llama_fault_kind * k = nullptr;
                for (const auto & x : c[i]) {
                    if (x.name == b.name) {
                        k = &x;
                    }
                }
                if (k == nullptr) {
                    why = sources[i].label + " no longer gives the kind " + b.name;
                    return -1;
                }
                if (k->n_seen < b.n_seen || k->n_fault < b.n_fault) {
                    why = sources[i].label + "/" + b.name + " counts went down";
                    return -1;
                }
                const int64_t d = k->n_fault - b.n_fault;
                n = d > std::numeric_limits<int64_t>::max() - n ? std::numeric_limits<int64_t>::max() : n + d;
            }
        }
        return n;
    }

    // the faults of the kind named kind in c since the baseline (c first checked by new_faults), summed over the sources, saturated
    int64_t new_faults_of(const llama_fault_counts & c, const std::string & kind) const {
        int64_t n = 0;
        for (size_t i = 0; i < base.size() && i < c.size(); ++i) {
            for (const auto & b : base[i]) {
                for (const auto & x : c[i]) {
                    if (b.name == kind && x.name == b.name && x.n_fault >= b.n_fault) {
                        const int64_t d = x.n_fault - b.n_fault;
                        n = d > std::numeric_limits<int64_t>::max() - n ? std::numeric_limits<int64_t>::max() : n + d;
                    }
                }
            }
        }
        return n;
    }

    // a decode call: begin() before anything of the call runs, submitted() when a graph of the call is handed to the scheduler,
    // end() after every exit of the call once its work is done

    // false (msg: the error) refuses the call before it runs and changes nothing; a fault counted outside any call is reported in msg
    // (it fails no call) and taken into the baseline
    bool begin(std::string & msg) {
        msg.clear();
        llama_fault_counts c;
        std::string why;
        if (!read_all(c, why)) {
            msg = "the fault counters cannot be read (" + why + "): the call is refused before it runs";
            return false;
        }
        const int64_t n = new_faults(c, why);
        if (n < 0) {
            msg = "the fault counters do not match the ones of the context (" + why + "): the call is refused before it runs";
            return false;
        }
        if (n > 0) {
            msg = std::to_string(n) + " faults were counted outside a decode call: they fail no call";
        }
        base = std::move(c);
        is_submitted = false;
        return true;
    }

    // called right before a graph of the call goes to the scheduler: from there on a scorer may run (also when the scheduler fails part
    // way); the call may have changed the memory before (e.g. the ubatch placement), which its own failure handling covers
    void submitted() { is_submitted = true; }

    // the return of the call: ret, or -3 when the call submitted a graph and a fault was counted (or the read is not valid, or the read
    // or its message threw); then fail() fails every owner of the call and returns whether the context is still usable (the caller's
    // cleanup: it must not throw). A valid read becomes the baseline, an invalid one does not (the next call is refused at begin()).
    // msg: the error line, empty when there is none or when it could not be made. Does not throw: a call that ran is always ended.
    int end(int ret, const std::function<bool()> & fail, std::string & msg) noexcept {
        try {
            msg.clear();
            llama_fault_counts c;
            std::string why;
            const int64_t n = read_all(c, why) ? new_faults(c, why) : -1;
            // the list faults among them (before c becomes the baseline): a list fault is named, not counted as a score
            const int64_t n_list_all = n > 0 ? new_faults_of(c, LLAMA_FAULT_KIND_QSA_TOK_LIST) : 0;
            const int64_t n_list     = n_list_all < n ? n_list_all : (n > 0 ? n : 0);
            if (n >= 0) {
                base = std::move(c);
            }
            if (n == 0) {
                return ret;
            }
            if (!is_submitted) {
                msg = (n < 0 ? "the fault counters are not valid (" + why + ")" : std::to_string(n) + " faults were counted") +
                    " in a call that submitted no graph: its sequences are kept";
                return ret;
            }
            msg = (n < 0 ? "the fault counters are not valid (" + why + ")" : llama_fault_call_text(n - n_list, n_list)) +
                ": it fails, its sequences are removed from the memory";
        } catch (...) {
            // the counts or the message could not be made: without a submitted graph the call computed no score, with one it fails
            try {
                msg = is_submitted ? "the fault counters cannot be read at the end of the call: it fails, its sequences are removed from the memory"
                                   : "the fault counters cannot be read at the end of a call that submitted no graph: its sequences are kept";
            } catch (...) {
                msg.clear();
            }
            if (!is_submitted) {
                return ret;
            }
        }
        if (!fail()) {
            try {
                msg += "; a sequence of the call could not be removed from the memory: the context is unusable";
            } catch (...) {
            }
        }
        return -3;
    }

    const std::vector<llama_fault_source> & get_sources() const { return sources; }
    const llama_fault_counts & get_base() const { return base; }

private:
    std::vector<llama_fault_source> sources;
    llama_fault_counts               base;
    bool                             is_submitted = false;
};

// one decode call through the checks: impl runs the call, sync waits for its work, fail fails every owner of the call (see end()), log
// prints an error line. An exception of impl (or of sync) is rethrown after the end of the call is handled; on that path neither sync
// nor log can replace it.
template <typename Impl, typename Sync, typename Log>
int llama_fault_checked_call(llama_fault_checks & fc, Impl && impl, Sync && sync, const std::function<bool()> & fail, Log && log) {
    std::string msg;
    if (!fc.begin(msg)) {
        log(msg);
        return -3;
    }
    if (!msg.empty()) {
        log(msg);
    }
    int ret = -3;
    try {
        ret = impl();
        sync();
    } catch (...) {
        try {
            sync();
        } catch (...) {
        }
        fc.end(-3, fail, msg);
        try {
            if (!msg.empty()) {
                log(msg);
            }
        } catch (...) {
        }
        throw;
    }
    ret = fc.end(ret, fail, msg);
    if (!msg.empty()) {
        log(msg);
    }
    return ret;
}
