// qwen4-dvd: the shape-matched verify check of Qwen4 with its MTP head (L2: the content of a rolled back draft must not change a taken
// row, its state or the next draft). The driver of test-mtp-rollback-diag (runs A, A2, B, its CMP lines) with the case list of the gate:
//
//   qwen4-dvd --arm on|off -m MODEL -ngl 999 -fa on -ctk q8_0 -ctv q8_0     (one target and one MTP draft context, unified KV)
//   qwen4-dvd --self-test                                                   (host only: the verdicts of built results, no model)
//
// Prompt of 4600 tokens (the QSA selection takes a strict subset of the pools), then for each case (n, m) = (0,2) (1,3) (2,0) (3,1):
// a step of id_last + 3 MTP drafts that takes n of them, a step that takes m, and a last batch of id_last + 3 drafts.
//   A    the run with drafts
//   A2   A again: the device repeats its bits (an A2 that differs is FAIL in both arms)
//   B    the tokens, batch shapes and positions of A, the first draft that A rolls back kept, the drafts after it replaced by other tokens
// Compared with A: the taken rows of each step, all rows of the last batch, the taken tokens, the argmax rows, the own drafts, the
// speculative state after the steps and after the last batch, the sequence state of both contexts.
// Arms (LLAMA_TEST_FLAG=1 in both):
//   on   (class F): every check of A2 and of B equal; the gate lines bind the on arm (qwen4-gate-lines.h)
//   off  (GGML_KPERF_OFF=qwen4.qsa_tok, class U, the fail-before): A2 equal, B equal or different exactly as kOffB below (the rows of
//        the record of the same driver at the same depth on the K0 union path); the gate lines bind the off arm
// Exit: 0 every check as its arm and the gate lines bound, 1 FAIL (a check of the on arm or an A2 check differs, or a gate count of the
// on arm), 2 INVALID (a run failed, a check of the off arm off its record, a gate line missing / repeated / off its arm, a usage error).
#include "arg.h"
#include "build-info.h"
#include "common.h"
#include "llama.h"
#include "log.h"
#include "speculative.h"

#include "qwen4-gate-lines.h"

#include <algorithm>
#include <cinttypes>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

static const llama_seq_id SEQ = 0;
static const int N_DRAFT = 3;
static const int DEPTH   = 4600;

static int tok_lo(int n_vocab) {
    return std::min(500, n_vocab / 4);
}

static int tok_span(int n_vocab) {
    return n_vocab - 2*tok_lo(n_vocab);
}

static llama_tokens make_tokens(int n, int seed, int n_vocab) {
    llama_tokens res(n);
    for (int i = 0; i < n; i++) {
        res[i] = (llama_token) ((1000 + (int64_t) seed * 7919 + (int64_t) i * 104729) % tok_span(n_vocab) + tok_lo(n_vocab));
    }
    return res;
}

// another valid token: half the span away
static llama_token alt_token(llama_token t, int n_vocab) {
    const int lo = tok_lo(n_vocab);
    const int sp = tok_span(n_vocab);
    int64_t x = (int64_t) t - lo;
    if (x < 0 || x >= sp) {
        x = 0;
    }
    return (llama_token) ((x + sp/2) % sp + lo);
}

using rows_t = std::vector<std::vector<float>>;

struct run_out {
    rows_t       part[3];        // first step rows (all 4 of the batch), second step rows (all 4), last batch rows
    int          n_take[3] = { 0, 0, 0 };
    llama_tokens toks[3];        // the tokens of each batch (id_last first)
    llama_tokens own_draft[3];   // the run's own MTP drafts before each step and before the last batch
    llama_token  argmax[2] = { -1, -1 }; // the argmax of the row of the last taken token of each step
    std::vector<uint8_t> state[2];       // speculative state after the steps, after the last batch
    std::vector<uint8_t> seq_tgt;        // sequence state of the target context after the last batch
    std::vector<uint8_t> seq_dft;        // sequence state of the draft context after the last batch
    bool ok = true;
};

struct diag {
    common_params & params;
    llama_context * ctx_tgt;
    llama_context * ctx_dft;
    int             n_vocab;
    int             n_batch;

    common_speculative * spec = nullptr;
    llama_tokens tokens;
    llama_token  id_last = 0;

    diag(common_params & params, llama_context * ctx_tgt, llama_context * ctx_dft, int n_vocab, int n_batch) :
        params(params), ctx_tgt(ctx_tgt), ctx_dft(ctx_dft), n_vocab(n_vocab), n_batch(n_batch) {
        llama_memory_clear(llama_get_memory(ctx_tgt), true);
        llama_memory_clear(llama_get_memory(ctx_dft), true);
        spec = common_speculative_init(params.speculative, 2);
    }

    ~diag() {
        common_speculative_free(spec);
    }

    bool decode(common_batch & batch) {
        if (llama_process(ctx_tgt, LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
            return false;
        }
        llama_synchronize(ctx_tgt);
        return common_speculative_process(spec, batch);
    }

    static llama_token argmax_of(const float * logits, int n_vocab) {
        int best = 0;
        for (int i = 1; i < n_vocab; i++) {
            if (logits[i] > logits[best]) {
                best = i;
            }
        }
        return (llama_token) best;
    }

    // the prompt in chunks of n_batch; only the last token has an output
    bool prompt(const llama_tokens & P) {
        for (size_t i0 = 0; i0 < P.size(); i0 += n_batch) {
            const size_t i1 = std::min(P.size(), i0 + (size_t) n_batch);
            common_batch batch(ctx_tgt);
            int32_t i_last = -1;
            for (size_t i = i0; i < i1; i++) {
                i_last = batch.add(P[i], (llama_pos) tokens.size(), SEQ, i + 1 == P.size());
                tokens.push_back(P[i]);
            }
            if (!decode(batch)) {
                return false;
            }
            if (i1 == P.size()) {
                id_last = argmax_of(llama_get_logits_ith(ctx_tgt, i_last), n_vocab);
            }
        }
        common_speculative_begin(spec, SEQ, tokens);
        return true;
    }

    llama_tokens draft() {
        llama_tokens res;
        auto & dp = common_speculative_get_draft_params(spec, SEQ);
        dp = {};
        dp.drafting = true;
        dp.n_max    = N_DRAFT;
        dp.pos0     = (llama_pos) tokens.size();
        dp.id_last  = id_last;
        dp.prompt   = &tokens;
        dp.result   = &res;
        common_speculative_draft(spec);
        llama_memory_seq_rm(llama_get_memory(ctx_dft), SEQ, (llama_pos) tokens.size(), -1);
        return res;
    }

    // one batch of id_last and toks, logits for all; the first n_take of toks are taken, the rest is rolled back
    // id_next >= 0: the next id_last (else the argmax of the row of the last taken token)
    bool take(const llama_tokens & toks, int n_take, bool drafted, rows_t & rows, llama_tokens & batch_toks, llama_token & amax, llama_token id_next) {
        common_batch batch(ctx_tgt);
        const llama_pos pos0 = (llama_pos) tokens.size();
        batch_toks.clear();
        batch.add(id_last, pos0, SEQ, true);
        batch_toks.push_back(id_last);
        for (size_t i = 0; i < toks.size(); i++) {
            batch.add(toks[i], pos0 + 1 + (llama_pos) i, SEQ, true);
            batch_toks.push_back(toks[i]);
        }
        if (!decode(batch)) {
            return false;
        }
        rows.clear();
        for (size_t i = 0; i < batch_toks.size(); i++) {
            const float * row = llama_get_logits_ith(ctx_tgt, (int32_t) i);
            rows.emplace_back(row, row + n_vocab);
        }
        if (drafted) {
            common_speculative_accept(spec, SEQ, (uint16_t) n_take);
        }
        tokens.push_back(id_last);
        tokens.insert(tokens.end(), toks.begin(), toks.begin() + n_take);
        amax = argmax_of(rows[n_take].data(), n_vocab);
        id_last = id_next >= 0 ? id_next : amax;
        return llama_memory_seq_rm(llama_get_memory(ctx_tgt), SEQ, (llama_pos) tokens.size(), -1) &&
               llama_memory_seq_rm(llama_get_memory(ctx_dft), SEQ, (llama_pos) tokens.size(), -1);
    }
};

static std::vector<uint8_t> seq_state(llama_context * ctx) {
    std::vector<uint8_t> res(llama_state_seq_get_size_ext(ctx, SEQ, LLAMA_STATE_SEQ_FLAGS_NONE));
    res.resize(llama_state_seq_get_data_ext(ctx, res.data(), res.size(), SEQ, LLAMA_STATE_SEQ_FLAGS_NONE));
    return res;
}

// kind: 'A' (also A2), 'B'; a: the run A of the case (for B); the last batch is a draft of 3 (the draft of A in every run)
static run_out run_case(common_params & params, llama_context * ctx_tgt, llama_context * ctx_dft, int n_vocab, int n_batch,
        const llama_tokens & P, const int acc[2], char kind, const run_out * a) {
    run_out out;
    diag r(params, ctx_tgt, ctx_dft, n_vocab, n_batch);
    out.ok = r.prompt(P);

    for (int s = 0; s < 2 && out.ok; s++) {
        out.own_draft[s] = r.draft();
        llama_tokens toks = out.own_draft[s];
        llama_token id_next = -1;
        if (kind == 'B') {
            // the tokens of A; the first draft that A rolls back stays, the ones after it are replaced
            toks = a->toks[s];
            toks.erase(toks.begin());
            for (int i = acc[s] + 1; i < (int) toks.size(); i++) {
                toks[i] = alt_token(toks[i], n_vocab);
            }
            id_next = s == 0 ? a->toks[1][0] : a->toks[2][0];
        }
        out.ok = out.ok && toks.size() == (size_t) N_DRAFT &&
            r.take(toks, acc[s], true, out.part[s], out.toks[s], out.argmax[s], id_next);
        out.n_take[s] = acc[s];
    }
    common_speculative_get_state(r.spec, SEQ, out.state[0]);

    if (out.ok) {
        llama_token amax = -1;
        out.own_draft[2] = r.draft();
        const llama_tokens & last = kind == 'A' ? out.own_draft[2] : a->own_draft[2];
        out.ok = last.size() == (size_t) N_DRAFT && r.take(last, N_DRAFT, true, out.part[2], out.toks[2], amax, -1);
        out.n_take[2] = N_DRAFT;
    }
    common_speculative_get_state(r.spec, SEQ, out.state[1]);
    out.seq_tgt = seq_state(ctx_tgt);
    out.seq_dft = seq_state(ctx_dft);
    return out;
}

static void row_diff(const std::vector<float> & a, const std::vector<float> & b, size_t & n, float & mx) {
    n = 0;
    mx = 0.0f;
    if (a.size() != b.size()) {
        n = std::max(a.size(), b.size());
        mx = INFINITY;
        return;
    }
    for (size_t i = 0; i < a.size(); i++) {
        if (std::memcmp(&a[i], &b[i], sizeof(float)) != 0) {
            n++;
            mx = std::max(mx, std::fabs(a[i] - b[i]));
        }
    }
}

static size_t bytes_diff(const std::vector<uint8_t> & a, const std::vector<uint8_t> & b) {
    if (a.size() != b.size()) {
        return SIZE_MAX;
    }
    size_t n = 0;
    for (size_t i = 0; i < a.size(); i++) {
        n += a[i] != b[i];
    }
    return n;
}

// the outcome of a run X against A as symbols: one per compared row ('=' equal, 'x' differs, 'm' missing) in the parts first,
// second and last, then the fields taken tokens, argmax, own draft 0 / 1 / 2, spec state 0 / 1, seq tgt, seq dft ('=' or 'x')
struct cmp_t {
    std::string rows[3];
    std::string fields;
    std::string line; // the CMP line of test-mtp-rollback-diag
};

static const char * const part_name[3] = { "first", "second", "last" };
static const char * const field_name[9] = { "tokens", "argmax", "draft0", "draft1", "draft2", "spec0", "spec1", "seq_tgt", "seq_dft" };

static cmp_t compare(const run_out & A, const run_out & X, const char * cname, const char * kname) {
    cmp_t c;
    std::string line;
    for (int p = 0; p < 3; p++) {
        const int n_cmp = p == 2 ? (int) A.part[2].size() : 1 + A.n_take[p];
        line += std::string(" ") + part_name[p] + "[";
        for (int i = 0; i < n_cmp; i++) {
            size_t nd = 0;
            float mx = 0.0f;
            if (i < (int) X.part[p].size()) {
                row_diff(A.part[p][i], X.part[p][i], nd, mx);
            } else {
                nd = SIZE_MAX;
            }
            char buf[64];
            if (nd == 0) {
                snprintf(buf, sizeof(buf), "%s=", i ? " " : "");
            } else if (nd == SIZE_MAX) {
                snprintf(buf, sizeof(buf), "%smissing", i ? " " : "");
            } else {
                snprintf(buf, sizeof(buf), "%s%zu/%.3g", i ? " " : "", nd, mx);
            }
            line += buf;
            c.rows[p] += nd == 0 ? '=' : nd == SIZE_MAX ? 'm' : 'x';
        }
        line += "]";
    }
    bool same_tok = X.toks[2] == A.toks[2];
    for (int p = 0; p < 2; p++) {
        const size_t n_t = 1 + (size_t) A.n_take[p];
        same_tok = same_tok && X.toks[p].size() >= n_t && std::equal(A.toks[p].begin(), A.toks[p].begin() + n_t, X.toks[p].begin());
    }
    const bool same_amax = X.argmax[0] == A.argmax[0] && X.argmax[1] == A.argmax[1];
    const size_t dt = bytes_diff(X.seq_tgt, A.seq_tgt);
    const size_t dd = bytes_diff(X.seq_dft, A.seq_dft);
    const bool eq[9] = { same_tok, same_amax, X.own_draft[0] == A.own_draft[0], X.own_draft[1] == A.own_draft[1], X.own_draft[2] == A.own_draft[2],
        X.state[0] == A.state[0], X.state[1] == A.state[1], dt == 0, dd == 0 };
    for (const bool e : eq) {
        c.fields += e ? '=' : 'x';
    }
    char buf[512];
    snprintf(buf, sizeof(buf), "CMP %s %s vs A:%s | taken tokens %s, argmax %s, own drafts %s %s %s, spec state %s %s, seq tgt %s, seq dft %s",
            cname, kname, line.c_str(), same_tok ? "same" : "other", same_amax ? "same" : "other",
            eq[2] ? "=" : "x", eq[3] ? "=" : "x", eq[4] ? "=" : "x", eq[5] ? "=" : "x", eq[6] ? "=" : "x",
            dt == 0 ? "=" : dt == SIZE_MAX ? "size" : std::to_string(dt).c_str(),
            dd == 0 ? "=" : dd == SIZE_MAX ? "size" : std::to_string(dd).c_str());
    c.line = buf;
    return c;
}

struct case_t {
    int acc[2];
};

static const case_t kCases[4] = { { { 0, 2 } }, { { 1, 3 } }, { { 2, 0 } }, { { 3, 1 } } };

// B vs A of the off arm (class U, the K0 union path), per case: rows of first / second / last, then the 9 fields. Source: the same
// driver (test-mtp-rollback-diag, depth 4600, DIAG_B_KEEP=1, last batch a draft) on the stock Qwen4 file, before qwen4.qsa_tok:
//   CMP 0,2,draft B vs A: first[x] second[x x x] last[x x x x] | taken tokens same, argmax same, own drafts = x =, spec state x x, seq x x
//   CMP 1,3,draft B vs A: first[x x] second[x x x x] last[x x x x] | taken tokens same, argmax other, own drafts = x =, spec state x x, seq x x
//   CMP 2,0,draft B vs A: first[= = =] second[x] last[x x x x] | taken tokens same, argmax same, own drafts = = =, spec state x x, seq x x
//   CMP 3,1,draft B vs A: first[= = = =] second[x x] last[x x x x] | taken tokens same, argmax same, own drafts = = =, spec state x x, seq x x
struct expect_t {
    const char * rows[3];
    const char * fields;
};

static const expect_t kOffB[4] = {
    { { "x",    "xxx",  "xxxx" }, "===x=xxxx" },
    { { "xx",   "xxxx", "xxxx" }, "=x=x=xxxx" },
    { { "===",  "x",    "xxxx" }, "=====xxxx" },
    { { "====", "xx",   "xxxx" }, "=====xxxx" },
};

// the expected symbols of a run: all '=' (A2, and B of the on arm) or the off record (B of the off arm)
static void expected(const case_t & cs, bool all_equal, int i_case, std::string rows[3], std::string & fields) {
    const int n_rows[3] = { 1 + cs.acc[0], 1 + cs.acc[1], 1 + N_DRAFT };
    for (int p = 0; p < 3; p++) {
        rows[p] = all_equal ? std::string(n_rows[p], '=') : std::string(kOffB[i_case].rows[p]);
    }
    fields = all_equal ? std::string(9, '=') : std::string(kOffB[i_case].fields);
}

struct tally_t {
    int n_check    = 0;
    int n_mismatch = 0;
    int verdict    = QWEN4_GATE_OK;
};

// judge one run against its expectation; a2: the repeat control (a difference is FAIL in both arms); else B of the arm (on: FAIL,
// off: INVALID)
static void judge(const cmp_t & c, const std::string want_rows[3], const std::string & want_fields, bool a2, bool on, const char * cname,
        const char * kname, tally_t & t, bool print) {
    const int bad = a2 || on ? QWEN4_GATE_FAIL : QWEN4_GATE_INVALID;
    const auto one = [&](const std::string & item, char got, char want) {
        t.n_check++;
        const bool ok = got == want;
        if (!ok) {
            t.n_mismatch++;
            // a missing row is no business result: INVALID whatever the arm; a FAIL stays
            const int v = got == 'm' ? QWEN4_GATE_INVALID : bad;
            if (v == QWEN4_GATE_FAIL) {
                t.verdict = QWEN4_GATE_FAIL;
            } else if (t.verdict != QWEN4_GATE_FAIL) {
                t.verdict = QWEN4_GATE_INVALID;
            }
        }
        if (print) {
            printf("QWEN4_DVD CHECK case=%s run=%s item=%s expect=%s got=%s %s\n", cname, kname, item.c_str(), want == '=' ? "EQ" : "DIFF",
                    got == '=' ? "EQ" : got == 'm' ? "MISSING" : "DIFF", ok ? "OK" : "MISMATCH");
        }
    };
    for (int p = 0; p < 3; p++) {
        if (c.rows[p].size() != want_rows[p].size()) {
            t.n_check++;
            t.n_mismatch++;
            t.verdict = t.verdict == QWEN4_GATE_FAIL ? QWEN4_GATE_FAIL : QWEN4_GATE_INVALID;
            if (print) {
                printf("QWEN4_DVD CHECK case=%s run=%s item=%s.rows expect=%zu got=%zu MISMATCH\n", cname, kname, part_name[p], want_rows[p].size(), c.rows[p].size());
            }
            continue;
        }
        for (size_t i = 0; i < c.rows[p].size(); i++) {
            one(std::string(part_name[p]) + "." + std::to_string(i), c.rows[p][i], want_rows[p][i]);
        }
    }
    for (int f = 0; f < 9; f++) {
        one(field_name[f], c.fields[f], want_fields[f]);
    }
}

// host checks of the verdict logic on built outcomes (no model, no device)
static int self_test() {
    int n = 0, n_fail = 0;
    const auto check = [&](bool ok, const std::string & what) {
        n++;
        if (!ok) {
            n_fail++;
            printf("SELFTEST FAIL %s\n", what.c_str());
        }
    };
    // every case: the off record has the row counts of the case and 9 fields of '=' / 'x'
    int n_diff = 0;
    for (int i = 0; i < 4; i++) {
        std::string r[3], f;
        expected(kCases[i], false, i, r, f);
        check(r[0].size() == (size_t) (1 + kCases[i].acc[0]) && r[1].size() == (size_t) (1 + kCases[i].acc[1]) && r[2].size() == 4,
                "off record row counts of case " + std::to_string(i));
        check(f.size() == 9 && f.find_first_not_of("=x") == std::string::npos, "off record fields of case " + std::to_string(i));
        for (int p = 0; p < 3; p++) {
            n_diff += (int) std::count(r[p].begin(), r[p].end(), 'x');
        }
        n_diff += (int) std::count(f.begin(), f.end(), 'x');
    }
    // 13 + 16 + 9 + 10 differences in the off record
    check(n_diff == 48, "off record: 48 differing checks, got " + std::to_string(n_diff));

    const auto run = [&](int i_case, bool all_equal, bool a2, bool on, const std::string & mutate_rows, const std::string & mutate_fields) {
        std::string r[3], f;
        expected(kCases[i_case], all_equal, i_case, r, f);
        cmp_t c;
        for (int p = 0; p < 3; p++) {
            c.rows[p] = r[p];
        }
        c.fields = f;
        if (!mutate_rows.empty()) {
            c.rows[0] = mutate_rows;
        }
        if (!mutate_fields.empty()) {
            c.fields = mutate_fields;
        }
        tally_t t;
        judge(c, r, f, a2, on, "self", a2 ? "A2" : "B", t, false);
        return t;
    };
    // exact outcomes: as expected -> OK with the check count of the case; one symbol flipped -> 1 mismatch with the verdict of the arm
    tally_t t = run(0, true, false, true, "", "");
    check(t.verdict == QWEN4_GATE_OK && t.n_check == 1 + 3 + 4 + 9 && t.n_mismatch == 0, "on B as expected");
    t = run(0, true, false, true, "x", "");
    check(t.verdict == QWEN4_GATE_FAIL && t.n_mismatch == 1, "on B one row differs: FAIL");
    t = run(1, false, false, false, "", "");
    check(t.verdict == QWEN4_GATE_OK && t.n_check == 2 + 4 + 4 + 9 && t.n_mismatch == 0, "off B as the record");
    t = run(1, false, false, false, "x=", "");
    check(t.verdict == QWEN4_GATE_INVALID && t.n_mismatch == 1, "off B one row off the record: INVALID");
    t = run(2, false, false, false, "", "=========");
    check(t.verdict == QWEN4_GATE_INVALID && t.n_mismatch == 4, "off B fields all equal: 4 off the record, INVALID");
    t = run(3, true, true, false, "", "========x");
    check(t.verdict == QWEN4_GATE_FAIL && t.n_mismatch == 1, "off A2 differs: FAIL");
    t = run(3, true, true, true, "===m", "");
    check(t.verdict == QWEN4_GATE_INVALID && t.n_mismatch == 1, "on A2 missing row: INVALID");
    t = run(0, true, false, true, "xx", "");
    check(t.verdict == QWEN4_GATE_INVALID && t.n_mismatch == 1, "on B row count off: INVALID");

    printf("SELFTEST %d checks, %d failed\n", n, n_fail);
    return n_fail == 0 ? 0 : 1;
}

static qwen4_gate_lines g_gate;

static void log_cb(ggml_log_level level, const char * text, void *) {
    g_gate.add(text);
    if (level == GGML_LOG_LEVEL_ERROR || level == GGML_LOG_LEVEL_WARN) {
        fputs(text, stderr);
    }
}

int main(int argc, char ** argv) {
    // own options first, the rest goes to the common parser
    std::string arm;
    std::vector<char *> rest = { argv[0] };
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--self-test") == 0) {
            return self_test();
        }
        if (strcmp(argv[i], "--arm") == 0 && i + 1 < argc) {
            arm = argv[++i];
            continue;
        }
        rest.push_back(argv[i]);
    }
    if (arm != "on" && arm != "off") {
        fprintf(stderr, "qwen4-dvd: --arm on|off is required\n");
        return 2;
    }
    const bool on = arm == "on";

    common_params params;
    common_init();
    if (!common_params_parse((int) rest.size(), rest.data(), params, LLAMA_EXAMPLE_SPECULATIVE)) {
        return 2;
    }
    llama_log_set(log_cb, nullptr);

    // one KV stream (class F needs it); the prompt in batches of 256 as test-speculative-mtp
    params.n_ctx       = 2*((DEPTH + 64 + 255)/256*256);
    params.n_batch     = 256;
    params.n_ubatch    = 256;
    params.n_parallel  = 2;
    params.kv_unified  = true;
    // no fit (the command line gives -ngl): the fit creates a probe context of each role (target, MTP) whose witness and route lines
    // would reach the gate lines of this process next to the lines of its two contexts
    params.fit_params  = false;
    params.speculative.types = { COMMON_SPECULATIVE_TYPE_DRAFT_MTP };
    params.speculative.draft.n_max = 3;
    params.speculative.draft.p_min = 0.0f;
    params.sampling.backend_sampling = false;
    const auto output_limits = common_speculative_get_output_limits(params.n_batch, params.n_parallel, common_speculative_n_max(&params.speculative));
    params.n_outputs_max         = output_limits.total;
    params.n_outputs_max_per_seq = output_limits.per_seq;

    llama_backend_init();

    int verdict = QWEN4_GATE_OK;
    int n_check = 0, n_mismatch = 0;
    {
        auto llama_init = common_init_from_params(params);
        llama_model   * model   = llama_init->model();
        llama_context * ctx_tgt = llama_init->context();
        if (model == nullptr || ctx_tgt == nullptr) {
            fprintf(stderr, "qwen4-dvd: failed to load the model\n");
            return 2;
        }
        common_params params_dft = common_base_params_to_speculative(params);
        auto spec_init = common_speculative_init_from_params(params_dft, model, ctx_tgt);
        llama_context * ctx_dft = spec_init->context();
        if (ctx_dft == nullptr) {
            fprintf(stderr, "qwen4-dvd: the model has no MTP head\n");
            return 2;
        }
        params.speculative.draft.ctx_tgt = ctx_tgt;
        params.speculative.draft.ctx_dft = ctx_dft;

        const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
        const llama_tokens P = make_tokens(DEPTH, 21, n_vocab);

        printf("QWEN4_DVD arm=%s depth=%d n_ctx=%u n_vocab=%d build=%d commit=%s\n", arm.c_str(), DEPTH, llama_n_ctx(ctx_tgt), n_vocab,
                llama_build_number(), llama_commit());

        for (int ic = 0; ic < 4; ic++) {
            const case_t & cs = kCases[ic];
            char cname[64];
            snprintf(cname, sizeof(cname), "%d,%d,draft", cs.acc[0], cs.acc[1]);
            const int64_t t0 = ggml_time_us();
            const run_out A = run_case(params, ctx_tgt, ctx_dft, n_vocab, (int) params.n_batch, P, cs.acc, 'A', nullptr);
            if (!A.ok) {
                printf("CASE %s: run A failed\n", cname);
                verdict = verdict == QWEN4_GATE_FAIL ? QWEN4_GATE_FAIL : QWEN4_GATE_INVALID;
                continue;
            }
            for (const char * kname : { "A2", "B" }) {
                const bool a2 = kname[0] == 'A';
                const run_out X = run_case(params, ctx_tgt, ctx_dft, n_vocab, (int) params.n_batch, P, cs.acc, a2 ? 'A' : 'B', &A);
                if (!X.ok) {
                    printf("CMP %s %s vs A: run failed\n", cname, kname);
                    verdict = verdict == QWEN4_GATE_FAIL ? QWEN4_GATE_FAIL : QWEN4_GATE_INVALID;
                    continue;
                }
                const cmp_t c = compare(A, X, cname, kname);
                printf("%s\n", c.line.c_str());
                std::string want_rows[3], want_fields;
                expected(cs, a2 || on, ic, want_rows, want_fields);
                tally_t t;
                judge(c, want_rows, want_fields, a2, on, cname, kname, t, true);
                n_check    += t.n_check;
                n_mismatch += t.n_mismatch;
                if (t.verdict == QWEN4_GATE_FAIL || (t.verdict == QWEN4_GATE_INVALID && verdict == QWEN4_GATE_OK)) {
                    verdict = t.verdict;
                }
            }
            printf("CASE %s done in %.1f s\n", cname, (ggml_time_us() - t0)/1e6);
            fflush(stdout);
        }
        // the contexts print their route lines when they are freed: draft first, then the target with the model
    }

    // the gate lines of both contexts of this process
    for (const auto & l : g_gate.lines) {
        printf("GATE %s\n", l.c_str());
    }
    const auto gate = qwen4_gate_bind(g_gate.lines, on ? QWEN4_GATE_ARM_ON : QWEN4_GATE_ARM_OFF, { "target", "mtp" });
    for (const auto & g : gate) {
        printf("QWEN4_DVD GATE %s %s: %s\n", g.name.c_str(), qwen4_gate_verdict_name(g.verdict), g.detail.c_str());
    }
    const int v_gate = qwen4_gate_aggregate(gate);

    const int v = verdict == QWEN4_GATE_FAIL || v_gate == QWEN4_GATE_FAIL ? QWEN4_GATE_FAIL :
                  verdict == QWEN4_GATE_INVALID || v_gate == QWEN4_GATE_INVALID ? QWEN4_GATE_INVALID : QWEN4_GATE_OK;
    printf("QWEN4_DVD RESULT arm=%s checks=%d mismatches=%d cases=%s gate=%s -> %s\n", arm.c_str(), n_check, n_mismatch,
            qwen4_gate_verdict_name(verdict), qwen4_gate_verdict_name(v_gate), v == QWEN4_GATE_OK ? "PASS" : qwen4_gate_verdict_name(v));

    llama_backend_free();
    return v;
}
