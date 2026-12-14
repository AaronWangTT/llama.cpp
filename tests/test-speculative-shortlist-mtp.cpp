// The draft shortlist of draft-mtp on a real model: the rows that the draft head reads on the device and the draft candidates (q).
//
//   test-speculative-shortlist-mtp -m MODEL     MODEL: qwen35moe or qwen4exp with an MTP head and a Q8_0 or Q6_K output head
//   test-speculative-shortlist-mtp --self-test  the checks of a head read on tensors of the CPU backend, no model (see self_test())
//
// Needs a draft context that takes a row list (llama_set_logits_rows(): one ROCm device); without it the test FAILS (no skip). Each case
// runs twice, in a new speculative context: without --sched-invariant (default) and with it (kept). The rows are read on the device in
// the draft decode, an eval callback of the draft context at the MUL_MAT_ID of the output head: the view of the row list that it
// reads (its column = its sequence, its ids in their order), its logits and its input h. Logit j must be the one of token view[j]: some
// rows are computed again on the CPU from the head weights (and, as a control, from the weights of the token of another row), and every
// read must have candidates for its first draft token whose ids are tokens of the largest logits, the most likely one the token of the
// largest logit (membership and the most likely one: not their probabilities, and not that the ids are distinct). The
// references are lists of the test
// (common_speculative_shortlist, begin() and add() only):
//   kept oracle: begin() of the prompt, then one add() per token that the sequence keeps, step by step in the order of the positions
//   old:         the calls of draft-mtp before --sched-invariant: add() of id_last in each draft and of every token of each target batch
//   counterexample: a prompt P, id_last a (in P), the verify batch [a, X], the target rejects X and Y comes. The rank file is made so that
//           X is the last file token with a row (X is a draft candidate of the round after, from a probe run). Without the switch X keeps
//           its row (FILE -> SEEN) and Y takes the row of the file token Z before it; with the switch Y takes the row of X. Checked: the
//           device rows of the next draft and its candidates q (X is one without the switch, not with it); q of the modes differ.
//   steps:  random steps of sequence 0 (drafts of 3, 0 to all of them kept, a stop that keeps fewer, a replay of a checkpoint restore,
//           a verify batch in two calls, steps without a draft, the same token at the next position, a last draft token that the test
//           puts in place of the one of draft-mtp, mostly without a row), compared at every draft with the list of the mode; then
//           sequence 1 is forked from sequence 0 (state copy and begin() of the child, after the steps: not the server fork at
//           DONE_PROMPT) and both go on: each one is compared with its own list, and the rows of sequence 0 in the whole row list do not
//           change while only sequence 1 drafts. With the switch the rows must differ from the old list at some drafts (the positive
//           control of the steps).
//   dispatch: two implementations, ngram-simple (it comes first) and draft-mtp. The prompt has keys K (3 tokens) with a continuation C
//           and many other tokens after them, so C has no row; the steps then make the last 3 tokens a key K again: ngram-simple makes
//           the draft C, the head of draft-mtp does not run in that draft (no head on the device), the target keeps 0 to 3 of C, and
//           the next draft of draft-mtp must have the list of the mode: with the switch the rejected tokens of C have no row (the verify
//           run is the one of draft-mtp too), without it they have one.
// Every check prints a line, the exit code counts them, the line "test-speculative-shortlist-mtp: N checks, F failed" gives the number of checks and FAIL lines. A failed or empty draft, a
// failed decode, seq_rm or state restore ends the case with a FAIL (never a crash). A head read is used only when every tensor has the
// layout of the test (the ids one whole column of a non-empty I32 row list, F32 logits and h, head weights of whole rows) and every token
// id of the row list is in the vocabulary; else it counts as a failed read and nothing of it is used. "HASH <case> <mode>" lines: rows, q and drafts of a
// mode, for a comparison of two builds.
#include "arg.h"
#include "common.h"
#include "llama.h"
#include "log.h"
#include "speculative.h"
#include "speculative-shortlist.h"

#include "ggml-backend.h"

#include <algorithm>
#include <cinttypes>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <random>
#include <string>
#include <unistd.h>
#include <utility>
#include <vector>

static int n_fail  = 0;
static int n_check = 0;

static void check(bool ok, const std::string & what) {
    printf("%s: %s\n", ok ? "OK  " : "FAIL", what.c_str());
    n_check++;
    if (!ok) {
        n_fail++;
    }
}

// the head of the draft on the device: a MUL_MAT_ID of the head rows (the head weights [n_embd, 1, n_vocab]) with the input h, its ids
// are a view of the column of the output's sequence in the row list logits_rows [n_rows, n_seq_max]
struct rows_capture {
    bool armed  = false;  // read the first head of the next draft decode
    int  n_hit  = 0;      // heads read
    int  n_head = 0;      // heads with a row list that ran, read or not
    bool ok     = false;  // the last read is usable: every tensor has the layout below and every token id is in [0, n_vocab of w)
    std::string why;      // why it is not
    int64_t n_rows = 0;
    int64_t col    = -1;               // the column of the row list that the head read (view offset / column size), -1: no usable read
    std::vector<int32_t> view;         // the ids that the head read, in their order: logit j is the one of token view[j]
    std::vector<int32_t> table;        // the whole row list, all columns
    std::vector<float>   logits;       // the output of the head
    std::vector<float>   h;            // the input of the head (F32)
    const ggml_tensor *  w = nullptr;  // the head weights [n_embd, n_vocab]

    // column s of the whole row list, in its order
    std::vector<int32_t> column(llama_seq_id s) const {
        if (!ok || table.size() < (size_t) (s + 1) * n_rows) {
            return {};
        }
        return std::vector<int32_t>(table.begin() + s * n_rows, table.begin() + (s + 1) * n_rows);
    }
};

// t is read in whole as one span of elements of type: contiguous, and its bytes are exactly its elements
static bool span_ok(const ggml_tensor * t, ggml_type type) {
    return t != nullptr && t->type == type && ggml_is_contiguous(t) && ggml_nbytes(t) == (size_t) ggml_nelements(t) * ggml_type_size(type);
}

// reads t (checked with span_ok) into out; the buffer has room for all the bytes of t in any case
template <typename T>
static void read_span(const ggml_tensor * t, std::vector<T> & out) {
    out.assign((ggml_nbytes(t) + sizeof(T) - 1) / sizeof(T), T());
    ggml_backend_tensor_get(t, out.data(), 0, ggml_nbytes(t));
    out.resize(ggml_nelements(t));
}

// the head weights: rows of n_embd values that the CPU can convert, one row per token id
static bool head_layout_ok(const ggml_tensor * w) {
    return w != nullptr && ggml_n_dims(w) == 2 && ggml_get_type_traits(w->type)->to_float != nullptr && w->nb[0] == ggml_type_size(w->type) &&
           w->nb[1] == ggml_row_size(w->type, w->ne[0]) && ggml_nbytes(w) == (size_t) w->ne[1] * w->nb[1];
}

static bool rows_eval_cb(struct ggml_tensor * t, bool ask, void * user_data) {
    const ggml_tensor * ids = t->op == GGML_OP_MUL_MAT_ID ? t->src[2] : nullptr;
    const ggml_tensor * src = ids != nullptr && ids->view_src != nullptr ? ids->view_src : ids;
    const bool want = src != nullptr && strcmp(src->name, "logits_rows") == 0 && src->type == GGML_TYPE_I32;
    if (ask || !want) {
        return want || !ask;
    }
    auto * cap = (rows_capture *) user_data;
    cap->n_head++;
    if (!cap->armed) {
        return true;
    }
    cap->armed = false;
    cap->n_hit++;
    cap->ok    = false;
    cap->col   = -1;
    cap->view.clear();
    cap->table.clear();
    cap->logits.clear();
    cap->h.clear();
    cap->n_rows = src->ne[0];
    cap->w = t->src[0]->view_src != nullptr ? t->src[0]->view_src : t->src[0];
    const ggml_tensor * b = t->src[1];
    // the layout first: nothing is read from a tensor that is not one span of its elements
    cap->why =
        !span_ok(ids, GGML_TYPE_I32) || ggml_n_dims(ids) != 1 ? "the ids of the head are not one contiguous I32 column" :
        !span_ok(src, GGML_TYPE_I32) || ggml_n_dims(src) > 2  ? "the row list is not one contiguous I32 table" :
        !head_layout_ok(cap->w)                               ? "the head weights are not rows of n_embd values the CPU can read" :
        !span_ok(t, GGML_TYPE_F32) || ggml_nelements(t) != ids->ne[0] ? "the output of the head is not one F32 logit per id" :
        !span_ok(b, GGML_TYPE_F32) || ggml_nelements(b) != cap->w->ne[0] ? "the input of the head is not one F32 row of n_embd" :
        ggml_nelements(src) == 0 || src->nb[1] == 0           ? "the row list is empty" :
        ids == src || ids->ne[0] != src->ne[0] || ids->view_offs % src->nb[1] != 0 || (int64_t) (ids->view_offs / src->nb[1]) >= src->ne[1] ?
                                                                "the ids of the head are not one whole column of the row list" : "";
    if (!cap->why.empty()) {
        return true;
    }
    cap->col = (int64_t) (ids->view_offs / src->nb[1]);
    read_span(ids, cap->view);
    read_span(src, cap->table);
    // then every token id, before any of them is used to read a row of the weights
    const int64_t n_vocab = cap->w->ne[1];
    for (const auto * v : { &cap->view, &cap->table }) {
        for (const int32_t id : *v) {
            if (id < 0 || id >= n_vocab) {
                cap->why = "token id " + std::to_string(id) + " of the row list is not in [0, " + std::to_string(n_vocab) + ")";
                return true;
            }
        }
    }
    read_span(t, cap->logits);
    read_span(b, cap->h);
    cap->ok = true;
    return true;
}

// logit of token id again on the CPU: the head weights of id times h. tol: 6 sigma of the rounding of h, to 8 bits in blocks of 32 (the
// q8_1 input of the GPU kernels) or to 16-bit floats, plus the 16-bit scale of each block (one sign for the whole block)
static double head_logit(const rows_capture & cap, int32_t id, double & tol) {
    const ggml_tensor * w = cap.w;
    const int64_t n_embd = w->ne[0];
    std::vector<uint8_t> raw(w->nb[1]);
    std::vector<float>   wf(n_embd);
    ggml_backend_tensor_get(w, raw.data(), (size_t) id * w->nb[1], w->nb[1]);
    ggml_get_type_traits(w->type)->to_float(raw.data(), wf.data(), n_embd);
    const double u = 1.0 / 2048.0;  // half of the 16-bit float spacing at 1
    double sum = 0.0, var_q8 = 0.0, var_f16 = 0.0, scale = 0.0;
    for (int64_t k0 = 0; k0 < n_embd; k0 += 32) {
        const int64_t k1 = std::min(n_embd, k0 + 32);
        double amax = 0.0, sum_b = 0.0;
        for (int64_t k = k0; k < k1; ++k) {
            amax = std::max(amax, (double) std::fabs(cap.h[k]));
        }
        const double d = amax / 127.0;
        for (int64_t k = k0; k < k1; ++k) {
            const double wh = (double) wf[k] * cap.h[k];
            sum     += wh;
            sum_b   += wh;
            var_q8  += (double) wf[k] * wf[k] * d * d / 12.0;
            var_f16 += wh * wh * 2.0 * u * u / 3.0;
        }
        scale += std::fabs(sum_b) * u;
    }
    tol = 6.0 * std::sqrt(std::max(var_q8, var_f16)) + scale + 1e-4;
    return sum;
}

static bool has(const std::vector<int32_t> & v, int32_t id) {
    return std::find(v.begin(), v.end(), id) != v.end();
}

// what the device checks of the head reads of a run counted
struct head_stats {
    int n_read = 0, n_bad_read = 0;             // reads, reads that are not usable (layout or token id, rows_capture::why)
    int n_col_bad = 0;                          // usable reads of another column than the drafting sequence
    int n_bind = 0, n_bind_bad = 0;             // logits computed again on the CPU, outside the tolerance
    int n_ctrl = 0, n_ctrl_eq = 0;              // the control: the weights of the token of another row, inside the tolerance
    int n_q = 0, n_q_bad = 0;                   // usable reads (each one a first draft token), without candidates or with candidate ids that are not the largest logits
    int n_cand = 0, n_cand_out = 0;             // candidates of all draft tokens, without a row on the device
    double err_max = 0.0;                       // largest |device - CPU| / tol

    void print(const std::string & m) const {
        const int n_ok = n_read - n_bad_read;
        check(n_read > 0 && n_bad_read == 0, m + "the reads of the head have the layout of the test and token ids in the vocabulary at " + std::to_string(n_ok) + " of " + std::to_string(n_read) + " reads");
        check(n_ok > 0 && n_col_bad == 0, m + "the head read the column of the drafting sequence at " + std::to_string(n_ok - n_col_bad) + " of " + std::to_string(n_ok) + " usable reads");
        check(n_bind > 0 && n_bind_bad == 0, m + "logit j is the one of token view[j]: " + std::to_string(n_bind - n_bind_bad) + " of " + std::to_string(n_bind) +
                " logits computed again on the CPU from the head weights are within the tolerance (largest |error| / tolerance " + std::to_string(err_max) + ")");
        check(n_ctrl > 0 && n_ctrl_eq * 20 <= n_ctrl, m + "control: with the weights of the token of another row " + std::to_string(n_ctrl_eq) + " of " + std::to_string(n_ctrl) + " are within the tolerance");
        check(n_q > 0 && n_q == n_ok && n_q_bad == 0, m + "every usable read has candidates for its first draft token, their ids (not their probabilities) are tokens of the largest logits and the most likely one the token of the largest logit: " +
                std::to_string(n_q - n_q_bad) + " of " + std::to_string(n_q) + " drafts (" + std::to_string(n_ok) + " usable reads)");
        check(n_cand > 0 && n_cand_out == 0, m + std::to_string(n_cand_out) + " of " + std::to_string(n_cand) + " candidates of all draft tokens have no row on the device");
    }
};

// one read of the head (the first draft decode of seq s): an unusable read counts as a failed read and nothing of it is used, no
// weight row is read for it. The column, logit j against token view[j] (17 rows) with the control, the candidates of the first draft
// token against the largest logits (a draft without them is a bad one), every candidate against the rows.
static void check_head_read(head_stats & st, const rows_capture & cap, llama_seq_id s, const std::vector<std::vector<llama_token_data>> & q, int n_draft) {
    st.n_read++;
    const int64_t n = (int64_t) cap.view.size();
    if (!cap.ok || n == 0 || (int64_t) cap.logits.size() != n || (int64_t) cap.h.size() != cap.w->ne[0]) {
        st.n_bad_read++;
        printf("note: head read of sequence %d is not usable: %s\n", s, cap.ok ? "empty" : cap.why.c_str());
        return;
    }
    st.n_col_bad += cap.col != s;
    const int64_t j_max = std::max_element(cap.logits.begin(), cap.logits.end()) - cap.logits.begin();
    std::vector<int64_t> js = { j_max };
    for (int64_t k = 0; k < 16; ++k) {
        js.push_back((k * n / 16 + n_draft) % n);
    }
    for (const int64_t j : js) {
        double tol = 0.0;
        const double l = head_logit(cap, cap.view[j], tol);
        const double err = std::fabs(l - cap.logits[j]);
        st.n_bind++;
        st.n_bind_bad += !(err <= tol);
        st.err_max = std::max(st.err_max, err / tol);
        double tol_c = 0.0;
        const double l_c = head_logit(cap, cap.view[(j + n/2) % n], tol_c);
        st.n_ctrl++;
        st.n_ctrl_eq += std::fabs(l_c - cap.logits[j]) <= tol_c;
    }
    st.n_q++;
    if (q.empty() || q[0].empty()) {
        st.n_q_bad++;
    } else {
        // the candidates of the first draft token: tokens of the k largest logits, the most likely one of the largest logit
        std::vector<float> sorted = cap.logits;
        const size_t k = std::min(q[0].size(), sorted.size());
        std::nth_element(sorted.begin(), sorted.begin() + (k - 1), sorted.end(), std::greater<float>());
        const float l_k = sorted[k - 1];
        bool bad = q[0].size() > (size_t) n;
        const llama_token_data * best = &q[0][0];
        for (const auto & td : q[0]) {
            const auto it = std::find(cap.view.begin(), cap.view.end(), td.id);
            bad = bad || it == cap.view.end() || cap.logits[it - cap.view.begin()] < l_k;
            best = td.p > best->p ? &td : best;
        }
        bad = bad || best->id != cap.view[j_max];
        st.n_q_bad += bad;
    }
    for (const auto & c : q) {
        for (const auto & td : c) {
            st.n_cand++;
            st.n_cand_out += !has(cap.view, td.id);
        }
    }
}

static std::vector<int32_t> rows_of(common_speculative_shortlist & s) {
    std::vector<int32_t> res;
    s.rows(res);
    return res;
}

static uint64_t fnv(uint64_t h, const void * data, size_t size) {
    const auto * p = (const uint8_t *) data;
    for (size_t i = 0; i < size; ++i) {
        h = (h ^ p[i]) * 0x100000001b3ull;
    }
    return h;
}

struct env {
    common_params   params;          // the arguments
    common_params_speculative ps[2]; // the speculative parameters of the modes: [0] the arguments, [1] with --sched-invariant
    llama_model   * model   = nullptr;
    llama_context * ctx_tgt = nullptr;
    llama_context * ctx_dft = nullptr;
    rows_capture  * cap     = nullptr;
    int32_t n_vocab = 0;
    int32_t n_rows  = 0;      // of the shortlist
    std::vector<int32_t> marks;
};

// one speculative context over ctx_tgt / ctx_dft with its own rank file, two sequences, the server order of the calls
struct run {
    static constexpr int n_seq = 2;

    env & e;
    bool  kept;                 // the mode: --sched-invariant
    common_speculative * spec = nullptr;
    std::vector<int32_t> file;

    llama_tokens tokens[n_seq];  // the kept tokens, token i at position i
    llama_token  id_last[n_seq] = { 0, 0 };

    common_speculative_shortlist oracle[n_seq];  // the kept tokens
    common_speculative_shortlist old[n_seq];     // the calls of draft-mtp before --sched-invariant

    uint64_t hash = 0xcbf29ce484222325ull;
    int n_draft = 0;
    head_stats st;

    // ngram: ngram-simple (n-gram of 3, drafts of up to 3) before draft-mtp, the order of common_speculative_init()
    run(env & e, bool kept, const std::vector<int32_t> & file_ids, const std::string & path, bool ngram = false) : e(e), kept(kept), file(file_ids) {
        llama_memory_clear(llama_get_memory(e.ctx_tgt), true);
        llama_memory_clear(llama_get_memory(e.ctx_dft), true);
        {
            std::ofstream f(path);
            for (const int32_t id : file) {
                f << id << "\n";
            }
        }
        common_params_speculative ps = e.ps[kept];
        ps.draft.shortlist   = path;
        ps.draft.shortlist_n = e.n_rows;
        ps.draft.ctx_tgt     = e.ctx_tgt;
        ps.draft.ctx_dft     = e.ctx_dft;
        if (ngram) {
            ps.types = { COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE, COMMON_SPECULATIVE_TYPE_DRAFT_MTP };
            ps.ngram_simple.size_n = 3;
            ps.ngram_simple.size_m = 3;
        }
        spec = common_speculative_init(ps, n_seq);
        for (int s = 0; s < n_seq; ++s) {
            oracle[s].init(e.n_rows, e.n_vocab, file, e.marks);
            old[s] = oracle[s];
        }
    }

    ~run() {
        common_speculative_free(spec);
    }

    // the target decode of toks from pos and the catch-up
    bool decode(llama_seq_id s, const llama_tokens & toks, llama_pos pos, bool all_out) {
        common_batch batch(e.ctx_tgt);
        for (size_t i = 0; i < toks.size(); ++i) {
            batch.add(toks[i], pos + (llama_pos) i, s, all_out || i + 1 == toks.size());
            old[s].add(toks[i]);
        }
        return llama_process(e.ctx_tgt, LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0 && common_speculative_process(spec, batch);
    }

    bool rollback(llama_seq_id s, llama_pos pos) {
        const bool ok = llama_memory_seq_rm(llama_get_memory(e.ctx_tgt), s, pos, -1) &&
                        llama_memory_seq_rm(llama_get_memory(e.ctx_dft), s, pos, -1);
        if (!ok) {
            printf("note: seq_rm of sequence %d from position %d failed\n", s, pos);
        }
        return ok;
    }

    // a new request: the prompt in chunks, then begin()
    bool prompt(llama_seq_id s, const llama_tokens & p, llama_token first) {
        bool ok = rollback(s, 0);
        for (size_t i = 0; i < p.size() && ok; i += 64) {
            ok = decode(s, llama_tokens(p.begin() + i, p.begin() + std::min(p.size(), i + 64)), (llama_pos) i, false);
        }
        common_speculative_begin(spec, s, p);
        oracle[s].begin(p.data(), p.size());
        old[s].begin(p.data(), p.size());
        tokens[s]  = p;
        id_last[s] = first;
        return ok;
    }

    // a draft of sequence s. mtp: draft-mtp makes it, rows: the row list that its head read on the device in the first decode (the view,
    // in its order). !mtp: another implementation makes it, the head of draft-mtp must not run. false: no draft, or not by the expected one
    bool draft(llama_seq_id s, int n_max, llama_tokens & d, std::vector<std::vector<llama_token_data>> & q, std::vector<int32_t> & rows, bool mtp = true) {
        d.clear();
        q.clear();
        rows.clear();
        auto & dp = common_speculative_get_draft_params(spec, s);
        dp = {};
        dp.drafting = true;
        dp.n_max    = n_max;
        dp.pos0     = (llama_pos) tokens[s].size();
        dp.id_last  = id_last[s];
        dp.prompt   = &tokens[s];
        dp.result   = &d;
        dp.result_q = &q;
        dp.temp     = 0.6f;
        dp.seed     = 1234 + (uint32_t) n_draft;
        const int n_hit0  = e.cap->n_hit;
        const int n_head0 = e.cap->n_head;
        e.cap->armed = mtp;
        common_speculative_draft(spec);
        e.cap->armed = false;
        n_draft++;
        bool ok = !d.empty() && (e.cap->n_head > n_head0) == mtp && (e.cap->n_hit > n_hit0) == mtp;
        if (!ok) {
            printf("note: draft %d of sequence %d: %zu tokens, %d heads ran on the device, expected a draft of %s\n", n_draft, s, d.size(),
                    e.cap->n_head - n_head0, mtp ? "draft-mtp" : "another implementation");
        }
        // the server drops the draft tokens from the draft context, the catch-up decodes them again
        if (!llama_memory_seq_rm(llama_get_memory(e.ctx_dft), s, (llama_pos) tokens[s].size(), -1)) {
            printf("note: seq_rm of the draft tokens of sequence %d failed\n", s);
            ok = false;
        }

        oracle[s].add(id_last[s]);
        if (mtp) {
            // before the switch draft() of draft-mtp added id_last; it does not run when another implementation drafts
            old[s].add(id_last[s]);
        }

        if (mtp && e.cap->n_hit > n_hit0) {
            if (e.cap->ok) {
                rows = e.cap->view;
            }
            check_head(s, q);
        }
        hash = fnv(hash, rows.data(), rows.size() * sizeof(int32_t));
        hash = fnv(hash, d.data(), d.size() * sizeof(llama_token));
        for (const auto & c : q) {
            for (const auto & td : c) {
                hash = fnv(hash, &td.id, sizeof(td.id));
                hash = fnv(hash, &td.p,  sizeof(td.p));
            }
        }
        return ok;
    }

    // the head read of the last draft of s: its column, logit j vs token view[j], the candidates q vs the logits and the rows
    void check_head(llama_seq_id s, const std::vector<std::vector<llama_token_data>> & q) {
        check_head_read(st, *e.cap, s, q, n_draft);
    }

    // the verify batch [id_last, toks] of s after a draft; n_keep of toks are kept, then id_next comes. split: two target decodes.
    // replay: no accept(), the batch with the kept tokens and id_next as draft is decoded again (a checkpoint restore), then accept()
    // stop: n_keep is the kept count after a stop (the accepted count was larger)
    bool verify(llama_seq_id s, const llama_tokens & toks, size_t n_keep, llama_token id_next, bool split, bool replay) {
        const llama_pos pos0 = (llama_pos) tokens[s].size();
        llama_tokens batch = { id_last[s] };
        batch.insert(batch.end(), toks.begin(), toks.end());
        // a checkpoint before the verify batch: the whole target state of the sequence (the replay goes back before id_last)
        std::vector<uint8_t> ckpt;
        if (replay) {
            ckpt.resize(llama_state_seq_get_size_ext(e.ctx_tgt, s, LLAMA_STATE_SEQ_FLAGS_NONE));
            ckpt.resize(llama_state_seq_get_data_ext(e.ctx_tgt, ckpt.data(), ckpt.size(), s, LLAMA_STATE_SEQ_FLAGS_NONE));
        }
        bool ok = true;
        if (split && batch.size() > 1) {
            const size_t h = batch.size() / 2;
            ok = decode(s, llama_tokens(batch.begin(), batch.begin() + h), pos0, true) &&
                 decode(s, llama_tokens(batch.begin() + h, batch.end()), pos0 + (llama_pos) h, true);
        } else {
            ok = decode(s, batch, pos0, true);
        }
        llama_tokens kept_toks(toks.begin(), toks.begin() + n_keep);
        if (replay) {
            ok = ok && llama_memory_seq_rm(llama_get_memory(e.ctx_tgt), s, -1, -1);
            ok = ok && llama_state_seq_set_data_ext(e.ctx_tgt, ckpt.data(), ckpt.size(), s, LLAMA_STATE_SEQ_FLAGS_NONE) != 0;
            ok = ok && rollback(s, pos0);
            kept_toks.push_back(id_next);
            llama_tokens again = { id_last[s] };
            again.insert(again.end(), kept_toks.begin(), kept_toks.end());
            ok = ok && decode(s, again, pos0, true);
            id_next = (llama_token) ((id_next * 7919 + 17) % e.n_vocab);
        }
        common_speculative_accept(spec, s, (uint16_t) kept_toks.size());

        tokens[s].push_back(id_last[s]);
        tokens[s].insert(tokens[s].end(), kept_toks.begin(), kept_toks.end());
        for (const llama_token id : kept_toks) {
            oracle[s].add(id);
        }
        id_last[s] = id_next;
        return rollback(s, (llama_pos) tokens[s].size()) && ok;
    }

    // a step without a draft: id_last alone
    bool plain(llama_seq_id s, llama_token id_next) {
        const bool ok = decode(s, { id_last[s] }, (llama_pos) tokens[s].size(), true);
        oracle[s].add(id_last[s]);
        tokens[s].push_back(id_last[s]);
        id_last[s] = id_next;
        return ok;
    }

    // the list that the device must have: the oracle of the mode
    std::vector<int32_t> want(llama_seq_id s) {
        return rows_of(kept ? oracle[s] : old[s]);
    }

    // dst from src: memory and speculative state copy, then begin() of the child with the tokens of src (the server forks at DONE_PROMPT)
    bool fork(llama_seq_id src, llama_seq_id dst) {
        if (!rollback(dst, 0)) {
            return false;
        }
        llama_memory_seq_cp(llama_get_memory(e.ctx_tgt), src, dst, -1, -1);
        llama_memory_seq_cp(llama_get_memory(e.ctx_dft), src, dst, -1, -1);
        std::vector<uint8_t> data;
        common_speculative_reset(spec, dst);
        if (!common_speculative_get_state(spec, src, data)) {
            printf("note: no speculative state of sequence %d\n", src);
            return false;
        }
        common_speculative_set_state(spec, dst, data);
        tokens[dst]  = tokens[src];
        id_last[dst] = id_last[src];
        common_speculative_begin(spec, dst, tokens[dst]);
        oracle[dst] = oracle[src];
        oracle[dst].begin(tokens[dst].data(), tokens[dst].size());
        old[dst] = old[src];
        old[dst].begin(tokens[dst].data(), tokens[dst].size());
        return true;
    }
};

static const char * mode_name(bool kept) {
    return kept ? "kept" : "default";
}

// q: the candidate ids of the first draft token
static std::vector<int32_t> q_ids(const std::vector<std::vector<llama_token_data>> & q) {
    std::vector<int32_t> res;
    if (!q.empty()) {
        for (const auto & td : q[0]) {
            res.push_back(td.id);
        }
    }
    return res;
}

static void case_counterexample(env & e, const llama_tokens & P, const std::string & path) {
    const llama_token a = P[10];

    // the file before X is placed: the token ids 0.. in order, without the markers
    std::vector<int32_t> file0;
    for (int32_t id = 0; id < std::min(e.n_vocab, 8000); ++id) {
        if (!has(e.marks, id)) {
            file0.push_back(id);
        }
    }
    // Y: not in the list after the prompt, not a marker
    llama_token Y = -1;
    for (int32_t id = 6000; id < e.n_vocab && Y < 0; ++id) {
        if (!has(P, id) && !has(e.marks, id)) {
            Y = id;
        }
    }

    // probe: the candidates of the draft after [P, a, Y] decide X
    llama_token X = -1;
    {
        run r(e, false, file0, path);
        llama_tokens d;
        std::vector<std::vector<llama_token_data>> q;
        std::vector<int32_t> rows;
        const bool ok = r.prompt(0, P, a) && r.draft(0, 1, d, q, rows) && r.verify(0, {}, 0, Y, false, false) && r.draft(0, 1, d, q, rows);
        check(ok, "counterexample: the probe run");
        for (const int32_t id : q_ids(q)) {
            if (X < 0 && id != a && id != Y && !has(P, id) && !has(e.marks, id)) {
                X = id;
            }
        }
    }
    check(X >= 0, "counterexample: the probe gives a draft candidate X after [P, a, Y] that is not in P");
    if (X < 0) {
        return;
    }

    // X goes to the rank of the last file token with a row after begin(P) and a
    std::vector<int32_t> file;
    for (const int32_t id : file0) {
        if (id != X) {
            file.push_back(id);
        }
    }
    {
        common_speculative_shortlist s;
        s.init(e.n_rows, e.n_vocab, file, e.marks);
        s.begin(P.data(), P.size());
        s.add(a);
        file.insert(file.begin() + s.victim, X);
    }
    common_speculative_shortlist s_kept;
    s_kept.init(e.n_rows, e.n_vocab, file, e.marks);
    s_kept.begin(P.data(), P.size());
    s_kept.add(a);
    const bool x_last = s_kept.rank[s_kept.victim] == X && s_kept.in[X] == common_speculative_shortlist::ROW_FILE;
    common_speculative_shortlist s_old = s_kept;
    s_old.add(a);
    s_old.add(X);
    s_old.add(Y);
    s_kept.add(Y);
    llama_token Z = -1;
    for (int32_t id = 0; id < e.n_vocab; ++id) {
        if (s_kept.in[id] != common_speculative_shortlist::ROW_NONE && s_old.in[id] == common_speculative_shortlist::ROW_NONE) {
            Z = id;
        }
    }
    printf("counterexample: %zu prompt tokens, a %d, X %d, Y %d, Z %d (the file token before X), %d rows\n", P.size(), a, X, Y, Z, e.n_rows);
    check(x_last && Z >= 0 && s_kept.in[X] == common_speculative_shortlist::ROW_NONE && s_old.in[X] == common_speculative_shortlist::ROW_SEEN,
            "counterexample: the rank file makes X the last file token with a row: the kept list gives its row to Y, the old one the row of Z");

    std::vector<int32_t> q_mode[2];
    llama_tokens d_mode[2];
    for (const bool kept : { false, true }) {
        const std::string m = std::string("counterexample ") + mode_name(kept) + ": ";
        run r(e, kept, file, path);
        llama_tokens d;
        std::vector<std::vector<llama_token_data>> q;
        std::vector<int32_t> rows;
        bool ok = r.prompt(0, P, a) && r.draft(0, 1, d, q, rows);
        // the verify batch proposes X, the target rejects it, Y comes
        ok = ok && r.verify(0, { X }, 0, Y, false, false) && r.draft(0, 3, d, q, rows);
        check(ok, m + "prompt, draft, verify [a, X], draft");
        const std::vector<int32_t> want = r.want(0);
        check(rows == want, m + "the rows on the device (" + std::to_string(rows.size()) + ") are the list of the " + (kept ? "kept tokens" : "calls before the switch"));
        check(rows == rows_of(kept ? s_kept : s_old), m + "and the one of the counterexample");
        const std::vector<int32_t> qi = q_ids(q);
        bool q_in_rows = !qi.empty();
        for (const int32_t id : qi) {
            q_in_rows = q_in_rows && std::binary_search(rows.begin(), rows.end(), id);
        }
        check(q_in_rows, m + "every candidate of the next draft has a row on the device");
        if (kept) {
            check(!has(rows, X) && has(rows, Z), m + "X has no row, Z has one");
            check(!has(qi, X), m + "X is not a candidate of the next draft");
        } else {
            check(has(rows, X) && !has(rows, Z), m + "X kept its row, Z lost it (old behaviour)");
            check(has(qi, X), m + "X is a candidate of the next draft (old behaviour, the positive control of q)");
        }
        r.st.print(m);
        q_mode[kept] = qi;
        d_mode[kept] = d;
        printf("HASH counterexample %s %016" PRIx64 "\n", mode_name(kept), r.hash);
    }
    check(q_mode[0] != q_mode[1], "counterexample: the candidates of the next draft differ between the modes");
    printf("counterexample: next draft default [%s], kept [%s]\n", string_from(d_mode[0]).c_str(), string_from(d_mode[1]).c_str());
}

static void case_steps(env & e, const llama_tokens & P, const std::string & path) {
    std::vector<int32_t> file;
    for (int32_t id = 0; id < std::min(e.n_vocab, 8000); ++id) {
        if (!has(e.marks, id)) {
            file.push_back(id);
        }
    }

    uint64_t hash_mode[2] = { 0, 0 };
    int n_differ_old[2] = { 0, 0 };
    for (const bool kept : { false, true }) {
        const std::string m = std::string("steps ") + mode_name(kept) + ": ";
        run r(e, kept, file, path);
        std::mt19937 rng(77);
        auto rnd_tok = [&]() { return (llama_token) (rng() % 3 == 0 ? rng() % 4000 : 4000 + rng() % (uint32_t) (e.n_vocab - 4000 - 300)); };

        bool ok = r.prompt(0, P, P.back());
        int n_cmp = 0, n_diff = 0, n_rej = 0, n_all = 0, n_stop = 0, n_replay = 0, n_split = 0, n_plain = 0, n_same = 0, n_foreign = 0, first = -1;
        auto step = [&](llama_seq_id s, int it) {
            if (rng() % 6 == 0) {
                ok = ok && r.plain(s, rng() % 4 == 0 ? r.id_last[s] : rnd_tok());
                n_plain += s == 0;
                return;
            }
            llama_tokens d;
            std::vector<std::vector<llama_token_data>> q;
            std::vector<int32_t> rows;
            ok = ok && r.draft(s, 3, d, q, rows);
            if (!ok) {
                return;
            }
            const std::vector<int32_t> want = r.want(s);
            n_cmp++;
            if (rows != want) {
                n_diff++;
                first = first < 0 ? it : first;
            }
            n_differ_old[kept] += rows != rows_of(r.old[s]);
            // now and then the test puts another last draft token in place of the one of draft-mtp: mostly a token without a row
            const bool foreign = rng() % 4 == 0;
            if (foreign) {
                d.back() = rnd_tok();
            }
            // the target keeps 0 to all draft tokens; a stop keeps fewer than it accepted
            const size_t n_acc  = rng() % (d.size() + 1);
            const bool   stop   = n_acc > 0 && rng() % 8 == 0;
            const size_t n_keep = stop ? n_acc - 1 : n_acc;
            const bool   replay = n_keep < d.size() && rng() % 5 == 0;
            // the recurrent state of the target goes back only to a token of its last decode: the kept tokens reach into the second call
            const bool   split  = rng() % 4 == 0 && n_keep + 1 > (d.size() + 1) / 2;
            const llama_token id_next = rng() % 8 == 0 ? r.id_last[s] : rnd_tok();
            if (s == 0) {
                n_rej    += n_keep < d.size();
                n_all    += n_keep == d.size();
                n_stop   += stop;
                n_replay += replay;
                n_split  += split;
                n_same   += id_next == r.id_last[s];
                n_foreign += foreign;
            }
            ok = ok && r.verify(s, d, n_keep, id_next, split, replay);
        };
        for (int it = 0; it < 120 && ok; ++it) {
            step(0, it);
        }
        check(ok, m + "the steps of sequence 0 run");
        check(n_cmp > 50 && n_diff == 0, m + "the rows on the device are the list of the mode at all " + std::to_string(n_cmp) + " drafts of sequence 0" +
                (n_diff ? " (first difference at step " + std::to_string(first) + ")" : std::string()));
        printf("steps %s: %d drafts with rejections, %d all kept, %d stops, %d replays, %d split batches, %d steps without a draft, %d same tokens, "
               "%d last draft tokens put by the test\n", mode_name(kept), n_rej, n_all, n_stop, n_replay, n_split, n_plain, n_same, n_foreign);
        check(n_rej > 0 && n_all > 0 && n_stop > 0 && n_replay > 0 && n_split > 0 && n_plain > 0 && n_same > 0 && n_foreign > 0, m + "every kind of step happened");

        // fork: sequence 1 from sequence 0, then sequence 1 alone (the rows of sequence 0 must stay), then both in turns
        ok = ok && r.fork(0, 1);
        llama_tokens d;
        std::vector<std::vector<llama_token_data>> q;
        std::vector<int32_t> rows0_before;
        std::vector<int32_t> rows;
        ok = ok && r.draft(0, 3, d, q, rows0_before);
        ok = ok && r.verify(0, d, 0, rnd_tok(), false, false);
        n_cmp = 0; n_diff = 0; first = -1;
        std::vector<int32_t> rows0_after;
        for (int it = 0; it < 30 && ok; ++it) {
            step(1, it);
        }
        // the rows of sequence 0 as the device has them now: its column of the whole row list, read in a draft of sequence 1
        {
            llama_tokens d1;
            ok = ok && r.draft(1, 3, d1, q, rows);
            rows0_after = e.cap->column(0);
            ok = ok && r.verify(1, d1, d1.size(), rnd_tok(), false, false);
        }
        check(ok, m + "the fork and the steps of sequence 1 run");
        check(n_cmp > 10 && n_diff == 0, m + "sequence 1 after the fork: the rows on the device are the list of the mode at all " + std::to_string(n_cmp) + " drafts");
        check(!rows0_before.empty() && rows0_after == rows0_before, m + "negative control: the rows of sequence 0 on the device did not change while sequence 1 ran");
        check(rows != rows0_before, m + "the rows of sequence 1 differ from the ones of sequence 0 (the other sequence changed)");
        n_cmp = 0; n_diff = 0; first = -1;
        for (int it = 0; it < 40 && ok; ++it) {
            step(it % 2, it);
        }
        check(ok && n_cmp > 20 && n_diff == 0, m + "both sequences in turns: the rows on the device are the list of the mode at all " + std::to_string(n_cmp) + " drafts");

        // a new request on sequence 0 while a verify run is open (no accept()), then steps
        ok = ok && r.draft(0, 3, d, q, rows);
        {
            llama_tokens vb = { r.id_last[0] };
            vb.insert(vb.end(), d.begin(), d.end());
            ok = ok && r.decode(0, vb, (llama_pos) r.tokens[0].size(), true);
        }
        llama_tokens P2(P.begin() + P.size() / 2, P.end());
        ok = ok && r.prompt(0, P2, P2.front());
        n_cmp = 0; n_diff = 0; first = -1;
        for (int it = 0; it < 20 && ok; ++it) {
            step(0, it);
        }
        check(ok && n_cmp > 10 && n_diff == 0, m + "a new request after an open verify run: the rows on the device are the list of the mode at all " + std::to_string(n_cmp) + " drafts");

        r.st.print(m);
        hash_mode[kept] = r.hash;
        printf("HASH steps %s %016" PRIx64 "\n", mode_name(kept), r.hash);
    }
    check(n_differ_old[1] > 0, "steps: kept: the rows differ from the list of the calls before the switch at " + std::to_string(n_differ_old[1]) + " drafts (the switch changed them)");
    check(n_differ_old[0] == 0, "steps: default: the rows are the list of the calls before the switch at every draft");
    (void) hash_mode;
}

static void case_dispatch(env & e, const std::string & path) {
    std::vector<int32_t> file;
    for (int32_t id = 0; id < std::min(e.n_vocab, 8000); ++id) {
        if (!has(e.marks, id)) {
            file.push_back(id);
        }
    }

    // token ids after the file, not markers: none of them gets a row of the file
    std::vector<llama_token> pool;
    for (int32_t id = std::max(8000, e.n_vocab / 2); id < e.n_vocab && pool.size() < 1000; ++id) {
        if (!has(e.marks, id)) {
            pool.push_back(id);
        }
    }
    check(pool.size() == 1000, "dispatch: 1000 token ids after the file");
    if (pool.size() < 1000) {
        return;
    }
    size_t ip = 0;
    auto next_id = [&]() { return pool[ip++]; };

    // round r: the key K[r] (the n-gram of ngram-simple), its continuation C[r] (the draft of ngram-simple), the target keeps n_keep[r]
    constexpr int n_round = 6;
    const size_t n_keep[n_round] = { 0, 1, 2, 3, 0, 1 };
    std::vector<llama_tokens> K(n_round + 1), C(n_round);
    llama_tokens Y(n_round);
    llama_tokens Pd = { next_id() };  // ngram-simple does not match at position 0
    for (int r = 0; r < n_round; ++r) {
        K[r] = { next_id(), next_id(), next_id() };
        C[r] = { next_id(), next_id(), next_id() };
        Pd.insert(Pd.end(), K[r].begin(), K[r].end());
        Pd.insert(Pd.end(), C[r].begin(), C[r].end());
    }
    // more seen tokens than rows for them: the keys and continuations are the oldest ones, begin() gives them no row
    for (int i = 0; i < 780; ++i) {
        Pd.push_back(next_id());
    }
    Pd.push_back(K[0][0]);
    Pd.push_back(K[0][1]);
    K[n_round] = { next_id(), next_id(), next_id() };
    for (auto & y : Y) {
        y = next_id();
    }

    for (const bool kept : { false, true }) {
        const std::string m = std::string("dispatch ") + mode_name(kept) + ": ";
        run r(e, kept, file, path, true);
        bool ok = r.prompt(0, Pd, K[0][2]);
        {
            common_speculative_shortlist s0;
            s0.init(e.n_rows, e.n_vocab, file, e.marks);
            s0.begin(Pd.data(), Pd.size());
            bool no_row = s0.cut;
            for (const auto & c : C) {
                for (const llama_token id : c) {
                    no_row = no_row && s0.in[id] == common_speculative_shortlist::ROW_NONE;
                }
            }
            check(no_row, m + "after the prompt (" + std::to_string(Pd.size()) + " tokens) the list is cut and the continuations have no row");
        }
        int n_ngram = 0, n_cmp = 0, n_diff = 0, n_old_diff = 0, n_rej = 0, n_rej_row = 0;
        for (int it = 0; it < n_round && ok; ++it) {
            if (it > 0) {
                // the last 3 tokens become the key K[it]
                ok = r.plain(0, K[it][1]) && r.plain(0, K[it][2]);
            }
            llama_tokens d;
            std::vector<std::vector<llama_token_data>> q;
            std::vector<int32_t> rows;
            ok = ok && r.draft(0, 3, d, q, rows, false);
            if (!ok) {
                break;
            }
            n_ngram += d == C[it];
            ok = r.verify(0, d, n_keep[it], Y[it], false, false);
            // Y[it] is new: ngram-simple does not match, draft-mtp drafts
            llama_tokens d2;
            ok = ok && r.draft(0, 3, d2, q, rows);
            if (!ok) {
                break;
            }
            n_cmp++;
            n_diff     += rows != r.want(0);
            n_old_diff += rows != rows_of(r.old[0]);
            for (size_t i = n_keep[it]; i < d.size(); ++i) {
                n_rej++;
                n_rej_row += has(rows, d[i]);
            }
            ok = r.verify(0, d2, 0, K[it + 1][0], false, false);
        }
        check(ok, m + "the rounds run");
        check(n_ngram == n_round, m + "ngram-simple made the draft and the head of draft-mtp did not run (no row list read) at " +
                std::to_string(n_ngram) + " of " + std::to_string(n_round) + " rounds");
        check(n_cmp == n_round && n_diff == 0, m + "the next draft of draft-mtp: the rows on the device are the list of the mode at " +
                std::to_string(n_cmp - n_diff) + " of " + std::to_string(n_round) + " drafts");
        if (kept) {
            check(n_rej > 0 && n_rej_row == 0, m + "the rejected tokens of the ngram-simple drafts have no row: " + std::to_string(n_rej_row) + " of " +
                    std::to_string(n_rej) + " have one");
            check(n_old_diff > 0, m + "positive control: the list of the calls before the switch differs at " + std::to_string(n_old_diff) + " of " +
                    std::to_string(n_cmp) + " drafts");
        } else {
            check(n_rej > 0 && n_rej_row == n_rej, m + "the rejected tokens of the ngram-simple drafts have a row (the calls before the switch): " +
                    std::to_string(n_rej_row) + " of " + std::to_string(n_rej));
        }
        r.st.print(m);
        printf("HASH dispatch %s %016" PRIx64 "\n", mode_name(kept), r.hash);
    }
}

// --self-test (no model, no GPU): the capture of the head on tensors of the CPU backend that the test makes: a row list [16, 2] named
// logits_rows, Q8_0 head weights [64, 96] (as the heads that take a row list), a MUL_MAT_ID that reads column 1 and one that reads the first half of both columns (not one
// contiguous column). A valid read is usable (column 1, its ids in their order, the logits and h); a token id outside the vocabulary in
// the read column, in the other column, or negative makes it unusable, and so do ids that are not one contiguous I32 column (nothing is
// read then). An unusable read counts as a failed read and no weight row is read for it; a usable read without candidates is a bad draft,
// one with the candidate of the largest logit a good one. Ids that are one contiguous span but not one whole column (16 ids from the
// middle of column 0 into column 1), a row list [16] read whole (not a view) and an empty row list [0, 2] (no division by its column
// size) make the read unusable before anything is read.
static void self_test() {
    const int64_t n_embd = 64, n_vocab = 96, n_rows = 16;
    ggml_backend_dev_t dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    if (dev == nullptr) {
        check(false, "self-test: a CPU device");
        return;
    }
    ggml_init_params ip = { 32 * ggml_tensor_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * w    = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, n_embd, n_vocab);
    ggml_tensor * list = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_rows, 2);
    ggml_set_name(list, "logits_rows");
    ggml_tensor * as   = ggml_view_3d(ctx, w, n_embd, 1, n_vocab, w->nb[1], w->nb[1], 0);
    ggml_tensor * h1   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_embd, 1, 1);
    ggml_tensor * ids1 = ggml_view_2d(ctx, list, n_rows, 1, list->nb[1], list->nb[1]);
    ggml_tensor * t1   = ggml_mul_mat_id(ctx, as, h1, ids1);
    ggml_tensor * h2   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_embd, 1, 2);
    ggml_tensor * ids2 = ggml_view_2d(ctx, list, n_rows / 2, 2, list->nb[1], 0);
    ggml_tensor * t2   = ggml_mul_mat_id(ctx, as, h2, ids2);
    // 16 ids from the middle of column 0 into column 1: contiguous, but not one column
    ggml_tensor * ids3 = ggml_view_2d(ctx, list, n_rows, 1, list->nb[1], (n_rows / 2) * sizeof(int32_t));
    ggml_tensor * t3   = ggml_mul_mat_id(ctx, as, h1, ids3);
    // a row list of one column read whole, not through a view
    ggml_tensor * list4 = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_rows, 1);
    ggml_set_name(list4, "logits_rows");
    ggml_tensor * t4   = ggml_mul_mat_id(ctx, as, h1, list4);
    // an empty row list in a context without memory: the head op is made by hand (no ids to multiply), only the capture looks at it
    ggml_context * ctx0 = ggml_init(ip);
    ggml_tensor * list5 = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, 0, 2);
    ggml_set_name(list5, "logits_rows");
    ggml_tensor * ids5 = ggml_view_2d(ctx0, list5, 0, 1, list5->nb[1], 0);
    ggml_tensor * t5   = ggml_new_tensor_1d(ctx0, GGML_TYPE_F32, 0);
    t5->op     = GGML_OP_MUL_MAT_ID;
    t5->src[0] = as;
    t5->src[1] = h1;
    t5->src[2] = ids5;
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, ggml_backend_dev_buffer_type(dev));
    if (buf == nullptr) {
        check(false, "self-test: the tensors of the CPU backend");
        ggml_free(ctx0);
        ggml_free(ctx);
        return;
    }

    std::vector<float> wv(n_embd * n_vocab), hv(n_embd), zero(2 * n_embd + 2 * n_rows, 0.0f);
    for (int64_t i = 0; i < n_embd * n_vocab; ++i) {
        wv[i] = (float) std::sin(0.37 * (double) (i % n_embd) + 0.11 * (double) (i / n_embd));
    }
    for (int64_t k = 0; k < n_embd; ++k) {
        hv[k] = (float) std::cos(0.5 * (double) k);
    }
    std::vector<int32_t> table(2 * n_rows);
    for (int64_t i = 0; i < n_rows; ++i) {
        table[i] = (int32_t) i;
        table[n_rows + i] = (int32_t) (40 + i);
    }
    // the weights in Q8_0, the logits from the rows as the CPU reads them back
    std::vector<uint8_t> wq(ggml_nbytes(w));
    ggml_quantize_chunk(GGML_TYPE_Q8_0, wv.data(), wq.data(), 0, n_vocab, n_embd, nullptr);
    ggml_get_type_traits(GGML_TYPE_Q8_0)->to_float(wq.data(), wv.data(), n_embd * n_vocab);
    std::vector<float> logits(n_rows);
    for (int64_t j = 0; j < n_rows; ++j) {
        double sum = 0.0;
        for (int64_t k = 0; k < n_embd; ++k) {
            sum += (double) wv[table[n_rows + j] * n_embd + k] * hv[k];
        }
        logits[j] = (float) sum;
    }
    ggml_backend_tensor_set(w, wq.data(), 0, ggml_nbytes(w));
    ggml_backend_tensor_set(h1, hv.data(), 0, ggml_nbytes(h1));
    ggml_backend_tensor_set(t1, logits.data(), 0, ggml_nbytes(t1));
    ggml_backend_tensor_set(h2, zero.data(), 0, ggml_nbytes(h2));
    ggml_backend_tensor_set(t2, zero.data(), 0, ggml_nbytes(t2));

    // one armed read of t with the table set as given
    auto read = [&](ggml_tensor * t, const std::vector<int32_t> & tab) {
        rows_capture cap;
        ggml_backend_tensor_set(list, tab.data(), 0, ggml_nbytes(list));
        cap.armed = true;
        const bool asked = rows_eval_cb(t, true, &cap);
        rows_eval_cb(t, false, &cap);
        return std::make_pair(asked && cap.n_hit == 1, cap);
    };

    const auto [hit_ok, cap_ok] = read(t1, table);
    const std::vector<int32_t> col1(table.begin() + n_rows, table.end());
    check(hit_ok && cap_ok.ok && cap_ok.col == 1 && cap_ok.view == col1 && cap_ok.table == table && cap_ok.logits == logits && cap_ok.h == hv,
            "self-test: a valid read is usable: column 1, its ids in their order, the logits and h");
    {
        auto tab = table;
        tab[n_rows + 5] = (int32_t) n_vocab;
        const auto [hit, cap] = read(t1, tab);
        check(hit && !cap.ok && cap.why.find("token id 96 ") != std::string::npos, "self-test: a token id outside the vocabulary in the read column makes the read unusable (" + cap.why + ")");
    }
    {
        auto tab = table;
        tab[3] = (int32_t) n_vocab + 7;
        const auto [hit, cap] = read(t1, tab);
        check(hit && !cap.ok && cap.why.find("token id 103 ") != std::string::npos, "self-test: a token id outside the vocabulary in the other column makes the read unusable (" + cap.why + ")");
    }
    {
        auto tab = table;
        tab[n_rows] = -1;
        const auto [hit, cap] = read(t1, tab);
        check(hit && !cap.ok && cap.why.find("token id -1 ") != std::string::npos, "self-test: a negative token id makes the read unusable (" + cap.why + ")");
    }
    const auto [hit2, cap_strided] = read(t2, table);
    check(hit2 && !cap_strided.ok && cap_strided.view.empty() && cap_strided.table.empty(),
            "self-test: ids that are not one contiguous I32 column make the read unusable, nothing is read (" + cap_strided.why + ")");
    {
        const auto [hit, cap] = read(t3, table);
        check(hit && !cap.ok && cap.col == -1 && cap.view.empty() && cap.table.empty() && cap.why.find("not one whole column") != std::string::npos,
                "self-test: contiguous ids across two columns make the read unusable, nothing is read (" + cap.why + ")");
    }
    {
        rows_capture cap;
        ggml_backend_tensor_set(list4, col1.data(), 0, ggml_nbytes(list4));
        cap.armed = true;
        const bool hit = rows_eval_cb(t4, true, &cap) && (rows_eval_cb(t4, false, &cap), cap.n_hit == 1);
        check(hit && !cap.ok && cap.col == -1 && cap.view.empty() && cap.table.empty() && cap.why.find("not one whole column") != std::string::npos,
                "self-test: a row list read whole, not through a view of one column, makes the read unusable, nothing is read (" + cap.why + ")");
    }
    {
        rows_capture cap;
        cap.armed = true;
        const bool hit = rows_eval_cb(t5, true, &cap) && (rows_eval_cb(t5, false, &cap), cap.n_hit == 1);
        check(hit && !cap.ok && cap.col == -1 && cap.view.empty() && cap.table.empty() && cap.why == "the row list is empty",
                "self-test: an empty row list makes the read unusable before its column size is used, nothing is read (" + cap.why + ")");
    }
    {
        head_stats st;
        check_head_read(st, cap_strided, 0, {}, 0);
        check(st.n_read == 1 && st.n_bad_read == 1 && st.n_bind == 0 && st.n_q == 0, "self-test: an unusable read counts as a failed read, no weight row is read for it");
    }
    {
        head_stats st;
        check_head_read(st, cap_ok, 1, {}, 0);
        const int64_t j_max = std::max_element(logits.begin(), logits.end()) - logits.begin();
        std::vector<std::vector<llama_token_data>> q = { { { col1[j_max], logits[j_max], 1.0f } } };
        head_stats st2;
        check_head_read(st2, cap_ok, 1, q, 0);
        check(st.n_q == 1 && st.n_q_bad == 1 && st2.n_q == 1 && st2.n_q_bad == 0 && st2.n_bind == 17 && st2.n_bind_bad == 0,
                "self-test: a usable read without candidates is a bad draft, with the candidate of the largest logit a good one (17 logits within the tolerance)");
    }

    ggml_backend_buffer_free(buf);
    ggml_free(ctx0);
    ggml_free(ctx);
}

int main(int argc, char ** argv) {
    if (argc == 2 && strcmp(argv[1], "--self-test") == 0) {
        self_test();
        printf("test-speculative-shortlist-mtp: %d checks, %d failed\n", n_check, n_fail);
        printf("%s\n", n_fail == 0 ? "ALL OK" : "FAILED");
        return n_fail == 0 ? 0 : 1;
    }

    // one whole line per check, also when stdout and the log go to one file
    setvbuf(stdout, nullptr, _IOLBF, 0);

    common_init();

    // the second set of parameters: the same arguments and --sched-invariant
    std::vector<char *> argv_kept(argv, argv + argc);
    char flag[] = "--sched-invariant";
    argv_kept.push_back(flag);

    env e;
    common_params params_kept;
    if (!common_params_parse(argc, argv, e.params, LLAMA_EXAMPLE_SERVER) ||
        !common_params_parse((int) argv_kept.size(), argv_kept.data(), params_kept, LLAMA_EXAMPLE_SERVER)) {
        return 1;
    }

    for (common_params * p : { &e.params, &params_kept }) {
        p->n_ctx      = 8192;
        p->n_batch    = 256;
        p->n_ubatch   = 256;
        p->n_parallel = 2;
        p->kv_unified = false;
        p->speculative.types = { COMMON_SPECULATIVE_TYPE_DRAFT_MTP };
        p->speculative.draft.n_max = 3;
        p->speculative.draft.p_min = 0.0f;
        p->speculative.draft.probabilistic    = true;
        p->speculative.draft.backend_sampling = true;
        p->sampling.backend_sampling = false;
        const auto lim = common_speculative_get_output_limits(p->n_batch, p->n_parallel, common_speculative_n_max(&p->speculative));
        p->n_outputs_max         = lim.total;
        p->n_outputs_max_per_seq = lim.per_seq;
    }
    e.ps[0] = e.params.speculative;
    e.ps[1] = params_kept.speculative;

    llama_backend_init();

    {
        auto llama_init = common_init_from_params(e.params);
        e.model   = llama_init->model();
        e.ctx_tgt = llama_init->context();
        if (e.model == nullptr || e.ctx_tgt == nullptr) {
            LOG_ERR("failed to load the model\n");
            return 1;
        }

        rows_capture cap;
        e.cap = &cap;
        common_params params_dft = common_base_params_to_speculative(e.params);
        params_dft.cb_eval           = rows_eval_cb;
        params_dft.cb_eval_user_data = &cap;
        auto spec_init = common_speculative_init_from_params(params_dft, e.model, e.ctx_tgt);
        e.ctx_dft = spec_init->context();
        if (e.ctx_dft == nullptr) {
            LOG_ERR("the model has no MTP head\n");
            return 1;
        }

        const llama_vocab * vocab = llama_model_get_vocab(e.model);
        e.n_vocab = llama_vocab_n_tokens(vocab);
        e.n_rows  = 1024;
        for (llama_token id = 0; id < e.n_vocab; ++id) {
            if (llama_vocab_get_attr(vocab, id) & (LLAMA_TOKEN_ATTR_CONTROL | LLAMA_TOKEN_ATTR_USER_DEFINED)) {
                e.marks.push_back(id);
            }
        }
        // draft-mtp uses the markers only if they take at most n_rows/8 rows
        if ((int32_t) e.marks.size() > e.n_rows / 8) {
            e.marks.clear();
        }

        const char * tmp = getenv("TMPDIR");
        const std::string path = std::string(tmp && tmp[0] ? tmp : "/tmp") + "/test-speculative-shortlist-mtp-" + std::to_string(getpid()) + ".txt";

        // does the draft context take a row list? (a ROCm device with a Q8_0 or Q6_K head)
        bool rows_ok = false;
        {
            std::vector<int32_t> rows(e.n_rows);
            for (int32_t i = 0; i < e.n_rows; ++i) {
                rows[i] = i;
            }
            rows_ok = llama_set_logits_rows(e.ctx_dft, rows.data(), e.n_rows);
            llama_set_logits_rows(e.ctx_dft, nullptr, 0);
            check(rows_ok, "the draft context takes a row list (llama_set_logits_rows: a ROCm device and a Q8_0 or Q6_K head)");
        }

        if (rows_ok) {
            const std::string text =
                "The river ran past the old mill and under the stone bridge, where children threw sticks into the water and raced to the other "
                "side to see whose stick came out first. In the evening the miller closed the gates, counted the sacks of flour, and wrote the "
                "numbers into a book that his grandfather had started more than sixty years before. Nobody in the village could read the first "
                "pages any more, because the ink had faded and the handwriting was strange, but the miller kept the book on the shelf above the "
                "stove all the same.";
            const llama_tokens P = common_tokenize(vocab, text, false, false);
            printf("prompt: %zu tokens, vocabulary %d, %zu markers in the list, %d rows\n", P.size(), e.n_vocab, e.marks.size(), e.n_rows);

            case_counterexample(e, P, path);
            case_steps(e, P, path);
            case_dispatch(e, path);
        }
        unlink(path.c_str());
    }

    llama_backend_free();

    printf("test-speculative-shortlist-mtp: %d checks, %d failed\n", n_check, n_fail);
    printf("%s\n", n_fail == 0 ? "ALL OK" : "FAILED");
    return n_fail == 0 ? 0 : 1;
}
