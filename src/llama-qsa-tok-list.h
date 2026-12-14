#pragma once

// The counter lines of the own lists of qwen4.qsa_tok, printed once per qwen4exp context at its end, after its score-check lines:
//   QWEN4_QSA_TOK_LIST role=<target|mtp> what=<faults|dup|overlap|nonrise> count=<n> inspected=<m> ctx=<id>
// faults: the kind "qsa_tok_list" of the fault counters (llama-score-checks.h) in the read the score-check lines print, summed over its
// sources: count = tokens with a non-zero list-fault word, inspected = lists built. A list fault fails the decode call that computed it
// on the path of every fault kind. dup / overlap / nonrise: the information counters of the backends ("ggml_backend_get_qsa_tok_info"),
// never a fault: inspected = the lists the builder checked. ctx is the instance id of the score-check lines.
// Header-only and internal: llama_context fills it from the backends, the tests from fakes.

#include "llama-score-checks.h"

#include <cinttypes>
#include <cstdio>
#include <limits>
#include <string>
#include <vector>

static constexpr const char * LLAMA_QSA_TOK_LIST_KIND = LLAMA_FAULT_KIND_QSA_TOK_LIST;

static inline int64_t llama_qsa_tok_list_add(int64_t a, int64_t b) {
    return b > std::numeric_limits<int64_t>::max() - a ? std::numeric_limits<int64_t>::max() : a + b;
}

// the information counters summed over the backends; valid false (why) after an invalid read of one backend, and while no backend gave
// them (no information getter: the counters are not known, never 0 / 0): no information line then
struct llama_qsa_tok_info {
    int64_t     checked = 0;
    int64_t     dup     = 0;
    int64_t     overlap = 0;
    int64_t     nonrise = 0;
    int         n_src   = 0; // the backends read
    bool        valid   = false;
    std::string why     = "no backend gives the information counters";

    // the read of one backend: n counters; valid only with each of checked, dup, overlap and nonrise exactly once and >= 0, and every
    // read before valid too
    void add(const std::string & label, const char * const * names, const int64_t * values, int n) {
        static const char * want[4] = { "checked", "dup", "overlap", "nonrise" };
        const bool ok_before = n_src == 0 || valid;
        n_src++;
        if (n != 4) {
            valid = false;
            why   = label + " gives " + std::to_string(n) + " counters, not 4";
            return;
        }
        bool    got[4] = {};
        int64_t v[4]   = {};
        for (int i = 0; i < n; ++i) {
            int j = -1;
            for (int w = 0; w < 4; ++w) {
                if (names[i] != nullptr && std::string(names[i]) == want[w]) {
                    j = w;
                }
            }
            if (j < 0 || got[j] || values[i] < 0) {
                valid = false;
                why   = label + " gives an unknown, repeated or negative counter";
                return;
            }
            got[j] = true;
            v[j]   = values[i];
        }
        checked = llama_qsa_tok_list_add(checked, v[0]);
        dup     = llama_qsa_tok_list_add(dup,     v[1]);
        overlap = llama_qsa_tok_list_add(overlap, v[2]);
        nonrise = llama_qsa_tok_list_add(nonrise, v[3]);
        if (ok_before) {
            valid = true;
            why.clear();
        }
    }
};

// the kind qsa_tok_list of a read, summed over its sources; 0 / 0 when no source gives it
static inline void llama_qsa_tok_list_kind(const llama_fault_counts & c, int64_t & n_fault, int64_t & n_seen) {
    n_fault = 0;
    n_seen  = 0;
    for (const auto & src : c) {
        for (const auto & k : src) {
            if (k.name == LLAMA_QSA_TOK_LIST_KIND) {
                n_fault = llama_qsa_tok_list_add(n_fault, k.n_fault);
                n_seen  = llama_qsa_tok_list_add(n_seen,  k.n_seen);
            }
        }
    }
}

// the lines in the order faults, dup, overlap, nonrise (the faults line always, the others only from a valid information read)
static inline std::vector<std::string> llama_qsa_tok_list_lines(bool mtp, const llama_fault_counts & c, const llama_qsa_tok_info & info, uint64_t ctx) {
    const auto line = [&](const char * what, int64_t count, int64_t inspected) {
        char buf[256];
        snprintf(buf, sizeof(buf), "QWEN4_QSA_TOK_LIST role=%s what=%s count=%" PRId64 " inspected=%" PRId64 " ctx=%" PRIu64,
                mtp ? "mtp" : "target", what, count, inspected, ctx);
        return std::string(buf);
    };
    int64_t n_fault = 0;
    int64_t n_seen  = 0;
    llama_qsa_tok_list_kind(c, n_fault, n_seen);
    std::vector<std::string> res = { line("faults", n_fault, n_seen) };
    if (info.valid) {
        res.push_back(line("dup",     info.dup,     info.checked));
        res.push_back(line("overlap", info.overlap, info.checked));
        res.push_back(line("nonrise", info.nonrise, info.checked));
    }
    return res;
}
