#pragma once

// The gate lines of the qwen4exp contexts of a test process and the check of one arm against them (the qwen4-iso / qwen4-dvd tests):
//   LLAMA_CTX_WITNESS arch=.. ctx=<target|mtp> .. test_flag=.. u25=.. class=.. cfg_u=.. qsa_tok=.. qsa_tok_body=.. ..   (at creation)
//   QWEN4_QSA_TOK_HIT ctx=<role> kind=<kind> count=<n> inspected=<m>                                                  (at the end of the
//   QWEN4_QSA_TOK_MISS ctx=<role> reason=<all|u25|other|id> count=<n> inspected=<m>                                    context, one line
//   QWEN4_QSA_TOK_ATTEMPT ctx=<role> staged=<n> computed=<n> failed=<n> zero_output=<n> zero_output_f=<n>              of each)
//   QWEN4_QSA_TOK_DROP ctx=<role> what=<warn|lines>                                                                    (a log that failed)
// The arms (the test flag LLAMA_TEST_FLAG=1 in both):
//   on   witness u25=idle class=F cfg_u=none qsa_tok=on qsa_tok_body=on; HIT count > 0; MISS all, u25, other and each id 0
//   off  (GGML_KPERF_OFF=qwen4.qsa_tok) witness u25=acts class=U cfg_u=none qsa_tok=off qsa_tok_body=off; HIT 0; MISS u25 = all =
//        inspected > 0; MISS other and each id 0 (a ubatch with another reason is not the U25 effect)
//   split-off (LLAMA_TEST_ONE_SEQ_OFF=1: the split of a call into one-owner ubatches is off) witness as on + override=on and
//        ubatch_one_seq=0; MISS u25 0, all = other = multi_seq, every other id 0, HIT + all = inspected > 0; the target role also
//        multi_seq > 0 (mixed ubatches reached the graph: the effect the arm is about; without it the arm is INVALID)
// A role named "<role>:store-only" (the MTP context of a test that only mirrors, never drafts) is bound in every arm as EXCLUSIVELY
// store-only (the producer counts computed = inspected + zero_output + store-only graphs): route lines idle (inspected 0, HIT 0, MISS all
// 0, u25 0), ATTEMPT zero_output 0 and staged = computed = the inspected count of both QWEN4_QSA_STORE_ONLY lines, > 0; what=stores
// count > 0 and what=attention_nodes count 0 - never the HIT or u25 count of the arm. A role named "<role>:unused" (a context with no
// graph at all) is bound as: route lines idle, ATTEMPT staged 0 and computed 0, and for the mtp role both STORE_ONLY lines count 0 and
// inspected 0. A role named "<role>:store-only+probe" (the MTP context of a server that only mirrors: the load of the server makes one
// routed graph with an output in it, common_context_can_seq_rm) is bound as store-only, but its route lines count exactly that one
// ubatch with the class of the arm (on: HIT 1, MISS all 0, u25 0; off: HIT 0, u25 = all = 1; MISS other and every id 0) and staged =
// computed = the store-only graphs + 1; a draft graph makes the count 2 or more. The route count cannot tell the probe from a draft
// graph of a server whose probe is gone, so such a role also needs the requests of its server (qwen4_gate_requests, check
// <role>.draft.none): every request the test posted ended with a successful final result that drafted 0 tokens, in a server where a
// draft call drafts at least one token. That check reads only the requests: it is made also when the route lines are missing or do not
// parse, and a drafted token is FAIL on the on arm (INVALID on a control arm) whatever else is missing. A plain role name is an active
// role: the count of the arm.
// Every role the test names gives one witness line and each route line exactly once, ATTEMPT failed = 0, and no DROP line.
// Verdicts: a missing or repeated line, a line that does not parse, another witness value, a DROP line or (off arm) a count off the arm
// is INVALID: the process did not run the state the arm is about. On the on arm a count off the arm with every line present is FAIL:
// a ubatch of that run was not class F. The parts are independent; the result is FAIL if any part is FAIL, else INVALID if any is.

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

// the ids of the reasons of a class-U ubatch, in the order of the route lines (src/llama-qsa-tok-route.h, LLAMA_QSA_TOK_REASON_NAMES)
static const char * const QWEN4_GATE_REASON_IDS[] = {
    "device", "no_fa", "eval_cb", "n_stream", "kv_type", "kpool", "build", "f16_runs", "multi_seq", "shape_guard", "sched_only",
};
static constexpr int QWEN4_GATE_N_REASON_IDS = (int) (sizeof(QWEN4_GATE_REASON_IDS) / sizeof(QWEN4_GATE_REASON_IDS[0]));

enum qwen4_gate_verdict {
    QWEN4_GATE_OK      = 0,
    QWEN4_GATE_FAIL    = 1,
    QWEN4_GATE_INVALID = 2,
};

static inline const char * qwen4_gate_verdict_name(int v) {
    return v == QWEN4_GATE_OK ? "OK" : v == QWEN4_GATE_FAIL ? "FAIL" : "INVALID";
}

struct qwen4_gate_check {
    std::string name;
    int         verdict;
    std::string detail;
};

// FAIL first, then INVALID (a seen FAIL is never hidden by an INVALID part)
static inline int qwen4_gate_aggregate(const std::vector<qwen4_gate_check> & checks) {
    bool invalid = false;
    for (const auto & c : checks) {
        if (c.verdict == QWEN4_GATE_FAIL) {
            return QWEN4_GATE_FAIL;
        }
        invalid = invalid || c.verdict == QWEN4_GATE_INVALID;
    }
    return invalid ? QWEN4_GATE_INVALID : QWEN4_GATE_OK;
}

// the gate lines of the log of this process, put together from the pieces of the log callback
struct qwen4_gate_lines {
    std::vector<std::string> lines;
    std::string              part;

    static bool is_gate_line(const std::string & l) {
        static const char * const tags[] = { "LLAMA_CTX_WITNESS ", "QWEN4_QSA_TOK_", "QWEN4_QSA_STORE_ONLY " };
        for (const char * t : tags) {
            if (l.compare(0, strlen(t), t) == 0) {
                return true;
            }
        }
        return false;
    }

    void add(const char * text) {
        if (text == nullptr) {
            return;
        }
        part += text;
        size_t nl;
        while ((nl = part.find('\n')) != std::string::npos) {
            std::string l = part.substr(0, nl);
            part.erase(0, nl + 1);
            if (is_gate_line(l)) {
                lines.push_back(l);
            }
        }
    }
};

// key=value fields of a line after its tag; a " (..)" group after a value is part of that value (ubatch_one_seq=1 (forced: ..)).
// false for a token without '=', an empty key or a key given twice.
static inline bool qwen4_gate_fields(const std::string & line, std::map<std::string, std::string> & out) {
    out.clear();
    size_t i = line.find(' ');
    if (i == std::string::npos) {
        return false;
    }
    while (i < line.size()) {
        while (i < line.size() && line[i] == ' ') {
            i++;
        }
        if (i >= line.size()) {
            break;
        }
        size_t j = i;
        while (j < line.size() && line[j] != ' ') {
            j++;
        }
        const std::string tok = line.substr(i, j - i);
        const size_t eq = tok.find('=');
        if (eq == std::string::npos || eq == 0) {
            return false;
        }
        std::string val = tok.substr(eq + 1);
        i = j;
        if (i + 1 < line.size() && line[i] == ' ' && line[i + 1] == '(') {
            const size_t close = line.find(')', i + 1);
            if (close == std::string::npos) {
                return false;
            }
            val += line.substr(i, close + 1 - i);
            i = close + 1;
        }
        if (!out.emplace(tok.substr(0, eq), val).second) {
            return false;
        }
    }
    return true;
}

// a count field: digits only, no sign
static inline bool qwen4_gate_count(const std::map<std::string, std::string> & f, const char * key, int64_t & n) {
    const auto it = f.find(key);
    if (it == f.end() || it->second.empty() || it->second.size() > 18) {
        return false;
    }
    n = 0;
    for (const char c : it->second) {
        if (c < '0' || c > '9') {
            return false;
        }
        n = n*10 + (c - '0');
    }
    return true;
}

enum qwen4_gate_arm {
    QWEN4_GATE_ARM_ON,
    QWEN4_GATE_ARM_OFF,
    QWEN4_GATE_ARM_SPLIT_OFF,
};

// the requests of the server of a "<role>:store-only+probe" role, as the test counted them (no other role reads them)
struct qwen4_gate_requests {
    int64_t              n_posted  = -1;    // the completion requests the test posted to the server (-1: not counted)
    std::vector<int64_t> n_draft;           // per request whose end the test read: the drafted tokens of its final result, -1 without a
                                            // successful final result (an error, no result)
    bool                 one_token = false; // a draft call of the server drafts at least one token (p-min 0, n-min 0, no forced p-min
                                            // exit): 0 drafted tokens then mean no draft call. n_draft counts tokens, not decode calls
};

// the first word of a witness value ("1 (forced: ...)" -> "1")
static inline std::string qwen4_gate_word(const std::string & v) {
    const size_t sp = v.find(' ');
    return sp == std::string::npos ? v : v.substr(0, sp);
}

// the check of one arm for the roles (target, mtp) of the test; lines = qwen4_gate_lines::lines of the whole process.
// allow_idle: a role whose context computed no inspected graph (inspected = 0 on its route lines, e.g. a server of a test that only
// loads the model) is bound as idle - HIT 0 and MISS all / u25 0, check <role>.route.idle - instead of the count of the arm (HIT > 0 on
// the on arm, u25 = all = inspected > 0 on the off arm); the witness, line, ATTEMPT, DROP, other and id checks stay. Off by default: a
// test whose every role computes (qwen4-dvd) fails or is invalid on an idle role.
// witness_extra: more witness values the test requires, compared with the first word of the value (e.g. override=off, ubatch_one_seq=1).
// requests: the requests of the server, read only for a "<role>:store-only+probe" role (null: not counted, that role is then INVALID).
static inline std::vector<qwen4_gate_check> qwen4_gate_bind(const std::vector<std::string> & lines, qwen4_gate_arm arm,
        const std::vector<std::string> & roles, bool allow_idle = false, const std::map<std::string, std::string> & witness_extra = {},
        const qwen4_gate_requests * requests = nullptr) {
    std::vector<qwen4_gate_check> res;
    const auto add = [&](const std::string & name, int v, const std::string & detail) {
        res.push_back({ name, v, detail });
    };
    const bool on    = arm == QWEN4_GATE_ARM_ON;
    const bool split = arm == QWEN4_GATE_ARM_SPLIT_OFF;
    // a count off the arm: FAIL on the on arm, INVALID on a control arm (off, split-off: the control did not show its state)
    const int off_arm = on ? QWEN4_GATE_FAIL : QWEN4_GATE_INVALID;

    for (const std::string & role_spec : roles) {
        const size_t      colon      = role_spec.find(':');
        const std::string role       = role_spec.substr(0, colon);
        const std::string role_mode  = colon == std::string::npos ? "" : role_spec.substr(colon + 1);
        const bool        probe      = role_mode == "store-only+probe";
        const bool        store_only = role_mode == "store-only" || probe;
        const bool        unused     = role_mode == "unused";
        if (!role_mode.empty() && !store_only && !unused) {
            add(role + ".mode", QWEN4_GATE_INVALID, "unknown role mode " + role_mode);
            continue;
        }
        // the witness line of the role: exactly once, with the values of the arm
        std::vector<std::map<std::string, std::string>> wit;
        int n_bad = 0;
        for (const auto & l : lines) {
            if (l.compare(0, 18, "LLAMA_CTX_WITNESS ") != 0) {
                continue;
            }
            std::map<std::string, std::string> f;
            if (!qwen4_gate_fields(l, f)) {
                n_bad++;
                continue;
            }
            if (f.count("ctx") && f.at("ctx") == role) {
                wit.push_back(f);
            }
        }
        if (n_bad > 0) {
            add(role + ".witness.parse", QWEN4_GATE_INVALID, std::to_string(n_bad) + " witness lines do not parse");
        }
        if (wit.size() != 1) {
            add(role + ".witness.lines", QWEN4_GATE_INVALID, std::to_string(wit.size()) + " witness lines of ctx=" + role + " (expected 1)");
        } else {
            static const char * const keys[] = { "arch", "test_flag", "u25", "class", "cfg_u", "qsa_tok", "qsa_tok_body" };
            const char * const want_on[]  = { "qwen4exp", "1", "idle", "F", "none", "on",  "on"  };
            const char * const want_off[] = { "qwen4exp", "1", "acts", "U", "none", "off", "off" };
            std::map<std::string, std::string> want;
            for (int k = 0; k < (int) (sizeof(keys)/sizeof(keys[0])); k++) {
                want[keys[k]] = (on || split) ? want_on[k] : want_off[k];
            }
            if (split) {
                want["override"]       = "on";
                want["ubatch_one_seq"] = "0";
            }
            for (const auto & kv : witness_extra) {
                want[kv.first] = kv.second;
            }
            std::string bad;
            for (const auto & kv : want) {
                const auto it = wit[0].find(kv.first);
                const bool full = kv.first != "ubatch_one_seq"; // the values with a group in parentheses compare their first word
                if (it == wit[0].end() || (full ? it->second : qwen4_gate_word(it->second)) != kv.second) {
                    bad += std::string(bad.empty() ? "" : ", ") + kv.first + "=" + (it == wit[0].end() ? "<missing>" : it->second) +
                        " (expected " + kv.second + ")";
                }
            }
            add(role + ".witness.values", bad.empty() ? QWEN4_GATE_OK : QWEN4_GATE_INVALID, bad.empty() ? "as the arm" : bad);
        }

        // the route lines of the role
        std::map<std::string, std::vector<std::map<std::string, std::string>>> miss; // by reason
        std::vector<std::map<std::string, std::string>> hit, attempt, so_stores, so_attn;
        int n_drop = 0;
        n_bad = 0;
        for (const auto & l : lines) {
            const bool is_hit  = l.compare(0, 18, "QWEN4_QSA_TOK_HIT ") == 0;
            const bool is_miss = l.compare(0, 19, "QWEN4_QSA_TOK_MISS ") == 0;
            const bool is_att  = l.compare(0, 22, "QWEN4_QSA_TOK_ATTEMPT ") == 0;
            const bool is_drop = l.compare(0, 19, "QWEN4_QSA_TOK_DROP ") == 0;
            const bool is_so   = l.compare(0, 21, "QWEN4_QSA_STORE_ONLY ") == 0;
            if (!is_hit && !is_miss && !is_att && !is_drop && !is_so) {
                continue;
            }
            std::map<std::string, std::string> f;
            if (!qwen4_gate_fields(l, f)) {
                n_bad++;
                continue;
            }
            if (!f.count("ctx") || f.at("ctx") != role) {
                continue;
            }
            if (is_so) {
                const std::string what = f.count("what") ? f.at("what") : "";
                if (what == "stores") {
                    so_stores.push_back(f);
                } else if (what == "attention_nodes") {
                    so_attn.push_back(f);
                } else {
                    n_bad++;
                }
            } else if (is_drop) {
                n_drop++;
            } else if (is_hit) {
                hit.push_back(f);
            } else if (is_att) {
                attempt.push_back(f);
            } else if (f.count("reason")) {
                miss[f.at("reason")].push_back(f);
            } else {
                n_bad++;
            }
        }
        if (n_bad > 0) {
            add(role + ".route.parse", QWEN4_GATE_INVALID, std::to_string(n_bad) + " route lines do not parse");
        }
        add(role + ".route.drop", n_drop == 0 ? QWEN4_GATE_OK : QWEN4_GATE_INVALID, std::to_string(n_drop) + " DROP lines");

        // inspected is the same number on every HIT / MISS line of the role
        int64_t inspected = -1;
        bool    insp_same = true;
        const auto take_insp = [&](const std::map<std::string, std::string> & f) {
            int64_t m = 0;
            if (!qwen4_gate_count(f, "inspected", m)) {
                insp_same = false;
                return;
            }
            if (inspected < 0) {
                inspected = m;
            } else if (m != inspected) {
                insp_same = false;
            }
        };

        int64_t n_hit = -1;
        if (hit.size() != 1) {
            add(role + ".route.hit.lines", QWEN4_GATE_INVALID, std::to_string(hit.size()) + " HIT lines (expected 1)");
        } else if (!qwen4_gate_count(hit[0], "count", n_hit) || !hit[0].count("kind")) {
            add(role + ".route.hit.parse", QWEN4_GATE_INVALID, "HIT line without kind or count");
            n_hit = -1;
        } else {
            take_insp(hit[0]);
        }

        std::vector<std::string> reasons = { "all", "u25", "other" };
        for (int id = 0; id < QWEN4_GATE_N_REASON_IDS; id++) {
            reasons.push_back(QWEN4_GATE_REASON_IDS[id]);
        }
        std::map<std::string, int64_t> n_miss;
        bool miss_ok = true;
        for (const auto & r : reasons) {
            const auto it = miss.find(r);
            const size_t n = it == miss.end() ? 0 : it->second.size();
            int64_t c = 0;
            if (n != 1) {
                add(role + ".route.miss." + r + ".lines", QWEN4_GATE_INVALID, std::to_string(n) + " MISS lines of reason " + r + " (expected 1)");
                miss_ok = false;
            } else if (!qwen4_gate_count(it->second[0], "count", c)) {
                add(role + ".route.miss." + r + ".parse", QWEN4_GATE_INVALID, "MISS line without a count");
                miss_ok = false;
            } else {
                n_miss[r] = c;
                take_insp(it->second[0]);
            }
        }
        for (const auto & kv : miss) {
            bool known = false;
            for (const auto & r : reasons) {
                known = known || kv.first == r;
            }
            if (!known) {
                add(role + ".route.miss.unknown", QWEN4_GATE_INVALID, "a MISS line of the unknown reason " + kv.first);
            }
        }
        if (!insp_same || inspected < 0) {
            add(role + ".route.inspected", QWEN4_GATE_INVALID, "inspected missing or not the same on every line");
        }

        bool    att_ok = false;
        int64_t att_failed = -1, att_staged = -1, att_computed = -1, att_zero = -1;
        if (attempt.size() != 1) {
            add(role + ".route.attempt.lines", QWEN4_GATE_INVALID, std::to_string(attempt.size()) + " ATTEMPT lines (expected 1)");
        } else {
            if (!qwen4_gate_count(attempt[0], "failed", att_failed) || !qwen4_gate_count(attempt[0], "staged", att_staged) ||
                    !qwen4_gate_count(attempt[0], "computed", att_computed) || !qwen4_gate_count(attempt[0], "zero_output", att_zero)) {
                add(role + ".route.attempt.parse", QWEN4_GATE_INVALID, "ATTEMPT line without staged, computed, failed or zero_output");
            } else {
                att_ok = true;
                const int64_t failed = att_failed, staged = att_staged, computed = att_computed;
                add(role + ".route.attempt.failed", failed == 0 ? QWEN4_GATE_OK : off_arm, "failed=" + std::to_string(failed));
                if (unused) {
                    add(role + ".unused.attempt", staged == 0 && computed == 0 ? QWEN4_GATE_OK : QWEN4_GATE_INVALID,
                        "staged=" + std::to_string(staged) + " computed=" + std::to_string(computed) + " (expected 0, 0: the role is unused)");
                }
            }
        }

        if (probe) {
            // the one routed graph is the probe, not a draft: no request of the server drafted (a server whose probe is gone and that
            // drafted one ubatch has the same route count). It reads only the requests, so it comes before the route counts are known to
            // be readable: a drafted token is a draft whatever else is missing or unreadable (FAIL, INVALID on a control arm)
            int64_t n_drafted = 0, n_tokens = 0, n_none = 0;
            if (requests != nullptr) {
                for (const int64_t d : requests->n_draft) {
                    n_drafted += d > 0 ? 1 : 0;
                    n_tokens  += d > 0 ? d : 0;
                    n_none    += d < 0 ? 1 : 0;
                }
            }
            if (requests == nullptr) {
                add(role + ".draft.none", QWEN4_GATE_INVALID, "the requests of the server were not counted");
            } else {
                const bool    counted = requests->n_posted >= 0;
                const int64_t n_read  = (int64_t) requests->n_draft.size();
                const int     v       = n_drafted > 0 ? off_arm :
                    !counted || requests->n_posted == 0 || n_read != requests->n_posted || n_none > 0 || !requests->one_token ?
                    QWEN4_GATE_INVALID : QWEN4_GATE_OK;
                add(role + ".draft.none", v, "requests posted=" + (counted ? std::to_string(requests->n_posted) : std::string("not counted")) +
                    " read=" + std::to_string(n_read) + " drafted=" + std::to_string(n_drafted) + " (" + std::to_string(n_tokens) +
                    " tokens) without a final result=" + std::to_string(n_none) + ", a draft call drafts >= 1 token: " +
                    (requests->one_token ? "yes" : "no") + " (expected > 0, read = posted, 0, 0, yes)");
            }
        }

        if (n_hit < 0 || !miss_ok || !insp_same || inspected < 0) {
            continue; // the counts are not readable: INVALID above, no count check
        }
        if (unused) {
            const bool idle = inspected == 0 && n_hit == 0 && n_miss["all"] == 0 && n_miss["u25"] == 0;
            add(role + ".route.idle", idle ? QWEN4_GATE_OK : QWEN4_GATE_INVALID, "unused role: inspected=" + std::to_string(inspected) +
                " HIT count=" + std::to_string(n_hit) + " MISS all=" + std::to_string(n_miss["all"]) + " u25=" + std::to_string(n_miss["u25"]) +
                " (expected 0, 0, 0, 0)");
            if (role == "mtp") {
                int64_t n_st = -1, i_st = -1, n_at = -1, i_at = -1;
                const bool so_ok = so_stores.size() == 1 && so_attn.size() == 1 && qwen4_gate_count(so_stores[0], "count", n_st) &&
                    qwen4_gate_count(so_stores[0], "inspected", i_st) && qwen4_gate_count(so_attn[0], "count", n_at) &&
                    qwen4_gate_count(so_attn[0], "inspected", i_at);
                add(role + ".unused.store_only", so_ok && n_st == 0 && i_st == 0 && n_at == 0 && i_at == 0 ? QWEN4_GATE_OK : QWEN4_GATE_INVALID,
                    so_ok ? "stores=" + std::to_string(n_st) + " / " + std::to_string(i_st) + ", attention_nodes=" + std::to_string(n_at) + " / " +
                            std::to_string(i_at) + " (count / inspected, expected all 0)" : std::string("the STORE_ONLY lines missing or repeated"));
            }
        } else if (store_only) {
            // a context that only mirrors: no routed graph, its store-only graphs store and attend nothing; "+probe": exactly the one
            // routed graph of the load probe of the server, with the class of the arm (a draft graph would be a second one)
            const int64_t n_probe = probe ? 1 : 0;
            if (probe) {
                const bool cls = (on || split) ? n_hit == 1 && n_miss["all"] == 0 && n_miss["u25"] == 0
                                               : n_hit == 0 && n_miss["u25"] == 1 && n_miss["all"] == 1;
                add(role + ".route.probe", inspected == 1 && cls ? QWEN4_GATE_OK : off_arm, "store-only role with the load probe: inspected=" +
                    std::to_string(inspected) + " HIT count=" + std::to_string(n_hit) + " MISS all=" + std::to_string(n_miss["all"]) + " u25=" +
                    std::to_string(n_miss["u25"]) + ((on || split) ? " (expected 1, 1, 0, 0)" : " (expected 1, 0, 1, 1)"));
            } else {
                const bool idle = inspected == 0 && n_hit == 0 && n_miss["all"] == 0 && n_miss["u25"] == 0;
                add(role + ".route.idle", idle ? QWEN4_GATE_OK : off_arm, "store-only role: inspected=" + std::to_string(inspected) +
                    " HIT count=" + std::to_string(n_hit) + " MISS all=" + std::to_string(n_miss["all"]) + " u25=" + std::to_string(n_miss["u25"]) +
                    " (expected 0, 0, 0, 0)");
            }
            int64_t n_st = -1, i_st = -1, n_at = -1, i_at = -1;
            const bool so_ok = so_stores.size() == 1 && so_attn.size() == 1 && qwen4_gate_count(so_stores[0], "count", n_st) &&
                qwen4_gate_count(so_stores[0], "inspected", i_st) && qwen4_gate_count(so_attn[0], "count", n_at) &&
                qwen4_gate_count(so_attn[0], "inspected", i_at);
            if (!so_ok) {
                add(role + ".store_only.lines", QWEN4_GATE_INVALID, std::to_string(so_stores.size()) + " stores / " + std::to_string(so_attn.size()) +
                    " attention_nodes STORE_ONLY lines (expected 1 / 1, with counts)");
            } else {
                add(role + ".store_only.stores", n_st > 0 && i_st > 0 && i_at == i_st ? QWEN4_GATE_OK : QWEN4_GATE_INVALID,
                    "stores=" + std::to_string(n_st) + " inspected=" + std::to_string(i_st) + " (attention_nodes inspected=" + std::to_string(i_at) +
                    "; expected > 0, > 0, the same)");
                add(role + ".store_only.attention", n_at == 0 ? QWEN4_GATE_OK : off_arm, "attention_nodes=" + std::to_string(n_at) + " (expected 0)");
                // every graph of the context was a store-only one (+probe: or the probe): no zero-output graph, staged = computed = the
                // store-only graphs (+ the probe)
                const bool excl = att_ok && att_zero == 0 && att_staged == att_computed && att_computed == i_st + n_probe;
                add(role + ".store_only.exclusive", excl ? QWEN4_GATE_OK : off_arm, "ATTEMPT staged=" + std::to_string(att_staged) + " computed=" +
                    std::to_string(att_computed) + " zero_output=" + std::to_string(att_zero) + " (expected staged = computed = " +
                    std::to_string(i_st + n_probe) + ", zero_output 0)");
            }
        } else if (split) {
            const int64_t ms = n_miss["multi_seq"];
            const bool eq = n_miss["u25"] == 0 && n_miss["all"] == n_miss["other"] && n_miss["other"] == ms && n_hit + n_miss["all"] == inspected &&
                inspected > 0;
            add(role + ".route.split", eq ? QWEN4_GATE_OK : off_arm, "MISS u25=" + std::to_string(n_miss["u25"]) + " all=" + std::to_string(n_miss["all"]) +
                " other=" + std::to_string(n_miss["other"]) + " multi_seq=" + std::to_string(ms) + " HIT=" + std::to_string(n_hit) + " inspected=" +
                std::to_string(inspected) + " (expected u25 0, all = other = multi_seq, HIT + all = inspected > 0)");
            if (role == "target") {
                add(role + ".route.multi_seq", ms > 0 ? QWEN4_GATE_OK : off_arm, "MISS multi_seq=" + std::to_string(ms) +
                    " (expected > 0: mixed ubatches reached the graph)");
            }
            std::string ids_bad;
            for (int id = 0; id < QWEN4_GATE_N_REASON_IDS; id++) {
                const std::string r = QWEN4_GATE_REASON_IDS[id];
                if (r != "multi_seq" && n_miss[r] != 0) {
                    ids_bad += std::string(ids_bad.empty() ? "" : ", ") + r + "=" + std::to_string(n_miss[r]);
                }
            }
            add(role + ".route.miss.ids", ids_bad.empty() ? QWEN4_GATE_OK : off_arm, ids_bad.empty() ? "every id but multi_seq 0" : ids_bad);
            continue;
        } else if (allow_idle && inspected == 0) {
            const bool idle = n_hit == 0 && n_miss["all"] == 0 && n_miss["u25"] == 0;
            add(role + ".route.idle", idle ? QWEN4_GATE_OK : QWEN4_GATE_INVALID, "no graph inspected: HIT count=" + std::to_string(n_hit) +
                ", MISS all=" + std::to_string(n_miss["all"]) + " u25=" + std::to_string(n_miss["u25"]) + " (expected 0, 0, 0)");
        } else if (on) {
            add(role + ".route.hit", n_hit > 0 ? QWEN4_GATE_OK : off_arm, "HIT count=" + std::to_string(n_hit) + " (expected > 0)");
            add(role + ".route.miss.all", n_miss["all"] == 0 ? QWEN4_GATE_OK : off_arm, "MISS all=" + std::to_string(n_miss["all"]) + " (expected 0)");
            add(role + ".route.miss.u25", n_miss["u25"] == 0 ? QWEN4_GATE_OK : off_arm, "MISS u25=" + std::to_string(n_miss["u25"]) + " (expected 0)");
        } else {
            add(role + ".route.hit", n_hit == 0 ? QWEN4_GATE_OK : off_arm, "HIT count=" + std::to_string(n_hit) + " (expected 0)");
            const bool u25_all = n_miss["u25"] == n_miss["all"] && n_miss["all"] == inspected && inspected > 0;
            add(role + ".route.miss.u25", u25_all ? QWEN4_GATE_OK : off_arm,
                "MISS u25=" + std::to_string(n_miss["u25"]) + " all=" + std::to_string(n_miss["all"]) + " inspected=" + std::to_string(inspected) +
                " (expected u25 = all = inspected > 0)");
        }
        add(role + ".route.miss.other", n_miss["other"] == 0 ? QWEN4_GATE_OK : off_arm, "MISS other=" + std::to_string(n_miss["other"]) + " (expected 0)");
        std::string ids_bad;
        for (int id = 0; id < QWEN4_GATE_N_REASON_IDS; id++) {
            if (n_miss[QWEN4_GATE_REASON_IDS[id]] != 0) {
                ids_bad += std::string(ids_bad.empty() ? "" : ", ") + QWEN4_GATE_REASON_IDS[id] + "=" + std::to_string(n_miss[QWEN4_GATE_REASON_IDS[id]]);
            }
        }
        add(role + ".route.miss.ids", ids_bad.empty() ? QWEN4_GATE_OK : off_arm, ids_bad.empty() ? "every id 0" : ids_bad);
    }
    return res;
}
