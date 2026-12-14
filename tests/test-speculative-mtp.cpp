// State of the MTP draft (draft-mtp) of a sequence when the memory of the sequence starts again, or is saved and loaded back.
//
//   test-speculative-mtp -m MODEL     MODEL: a model with an MTP head (for example qwen35moe with a nextn layer)
//
// The draft state of a sequence is the draft context state of the sequence, the speculative state (common_speculative_get_state) and one draft.
//   pos0:   a prompt at position 0 gives the same draft state after another prompt in the same sequence as in a new speculative context
//   reset:  common_speculative_reset() clears the speculative state of the sequence
//   pcache: a prompt saved to the server prompt cache and loaded back after another prompt gives the same draft state as the prompt that stayed
//   steps:  generation steps of two sequences as the server runs them (draft, one target batch of both, catch-up, acceptance, rollback), with a failed decode, an erased sequence and a restored state between steps
//   guard:  the exact comparisons below need the rows of a batch independent of the batch: no layer of the target and none of the draft on a
//           GPU; a draft model file (-md) has its own placement (-ngld), without one the draft runs where the target runs (parameters only)
//   group:  common_speculative_process() takes a batch with one contiguous run per sequence and refuses any other batch before it changes a state:
//           - tags: each entry has a tag (sequence, ordinal in its run); the speculative state of a sequence is the target h row of exactly one
//             entry, the last one of its run after the batch and entry n after an accept of n. Batches: runs of 5 and 17 tokens (the target
//             splits them into ubatches of one run length), a verify run of 4 rows (1 accepted) next to a prompt run of 6, then the other order
//             (a verify run of 3 rows, 0 accepted, before a run of 4), then a prompt run of 5 (an output on its last row) before a verify
//             run of 4 rows (2 accepted), the order of a server batch with a new prompt in front of a generating slot.
//           - reject: batches [0 0 1 0] and [1 0 0 1], an entry of two sequences (alone, and in front of a run of each sequence) and an entry
//             of sequence 2 (of 2) are refused and change no state of a sequence, and the run with them gives the states and drafts of the
//             run without them.
//           - oracle: each run in a batch of its own. Where the rows of a batch do not depend on the other rows (no layer on a GPU, no unified
//             cache) it must give the speculative states and the drafts of the grouped run. The draft context states are printed only: a
//             generated qwen4exp head gives other ones on the CPU too, and this comparison changes the target batches and the catch-up
//             batches at the same time.
//   rollback: 0 to 3 of 3 drafts taken in two steps, then a draft or one token, give the logits, the draft and the speculative state of a run
//           that decoded only the taken tokens, bit for bit where no layer runs on a GPU (see run_rollback()).
//           On a GPU (measured on gfx1103, also with GGML_KPERF_OFF=all) the rows of a batch depend on the batch by two effects that the CPU does not have:
//           - the bits depend on the batch size: the MUL_MAT_ID of layer 0 gives other bits for 4 and for 6 tokens with the same inputs (cases 1 then 3 and 3 then 1, whose reference is one batch of 6 tokens).
//           - the in-batch causal masked-V -0 channel of the AMD WMMA flash attention: a key of a later token of the batch has P = +0 for an earlier query but keeps its V (a later query sees it), and +0 times V < 0 is -0, which rounds the WMMA sum differently than +0.
//             Measured at the depth of this case: a row at an even cell changes with the V of the next cell, a row at an odd cell does not (cases 0 then 2 and 2 then 0: the last taken token is at an even position).
//             Hypothesis, consistent with this even/odd pattern but not shown in the hardware: the WMMA adds the products of the keys 2k and 2k+1 in one step, so a -0 next to a nonzero product changes the rounding and two zero products do not.
//           So on a GPU the case checks that the decodes and the rollbacks succeed and that a second run with drafts gives the same bits; the differences to the reference are notes.
//           LLAMA_TEST_MTP_CASES=rollback runs only this case (a CPU run of a large model with GGML_DISABLE_CUDA=1); another non-empty value exits with 2.
//   smpl:   a draft context with a sampler chain that keeps an input tensor of its graph (dist) samples the same tokens as with every graph built again
//   fail:   steps and smpl in a new target and draft context in which every 2nd allocation of a cached graph fails (LLAMA_GRAPH_CACHE_FAIL=2, a
//           hook for tests: by turns not allocated and allocated but split otherwise) give the results of a new pair with the cache off
//           (LLAMA_GRAPH_CACHE=0): each such graph is built again. smpl runs a store-only batch before each decode here, whose graph the
//           samplers are not applied to, so the graph of the samplers is allocated again, and some of these allocations fail too. The
//           failures are checked only where the hook logged allocations (host.graph_cache on and a context that keeps graphs)
//   hnorm:  the MTP head norms its h input (a row of n_embd_out, hc models carry several streams of n_embd in it) as one vector, not
//           one stream at a time: with the weight w, hnorm(h)_i * sqrt(mean(h^2) + eps) / h_i = w_i for every row h (the tensor
//           "mtp_hnorm"; rows with other stream sizes, 4 times larger, and with a mean square near eps);
//           with --spec-mtp-hnorm stream one stream at a time: the mean over the stream of h_i instead; with auto (the default) the
//           mode of the key <arch>.nextn_hnorm_per_stream of the model file (or --override-kv), global without it; global and stream win over the key
// The lines "HASH steps" and "HASH smpl" are for a comparison of two runs, for example of two builds.
#include "arg.h"
#include "common.h"
#include "ggml-kperf.h"
#include "llama.h"
#include "log.h"
#include "speculative.h"

#include "server-slot-sched.h"

#include <algorithm>
#include <cinttypes>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static const llama_seq_id SEQ = 0;

static int n_fail   = 0;
static int n_checks = 0;

static void check(bool ok, const char * what) {
    printf("%s: %s\n", ok ? "OK  " : "FAIL", what);
    n_checks++;
    if (!ok) {
        n_fail++;
    }
}

// token ids away from the control tokens at both ends of the vocabulary: 500 on each side, a quarter of the small vocabulary of a
// generated test model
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

struct mtp_run {
    common_params & params;
    llama_model   * model;
    llama_context * ctx_tgt;
    llama_context * ctx_dft;

    common_speculative * spec = nullptr;

    // the sizes of the draft context state and of the speculative state in the last fingerprint
    size_t fp_n_dft  = 0;
    size_t fp_n_spec = 0;

    mtp_run(common_params & params, llama_model * model, llama_context * ctx_tgt, llama_context * ctx_dft) :
        params(params), model(model), ctx_tgt(ctx_tgt), ctx_dft(ctx_dft) {
        llama_memory_clear(llama_get_memory(ctx_tgt), true);
        llama_memory_clear(llama_get_memory(ctx_dft), true);
        spec = common_speculative_init(params.speculative, 1);
    }

    ~mtp_run() {
        common_speculative_free(spec);
    }

    // the target decode and the MTP catch-up of the server, in one batch
    bool eval(const llama_tokens & tokens, llama_pos pos0) {
        common_batch batch(ctx_tgt);
        for (size_t i = 0; i < tokens.size(); i++) {
            batch.add(tokens[i], pos0 + (llama_pos) i, SEQ, i + 1 == tokens.size());
        }
        return llama_process(ctx_tgt, LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0 && common_speculative_process(spec, batch);
    }

    void clear() {
        llama_memory_seq_rm(llama_get_memory(ctx_tgt), SEQ, -1, -1);
        llama_memory_seq_rm(llama_get_memory(ctx_dft), SEQ, -1, -1);
    }

    // draft context state + speculative state + the tokens of one draft after `prompt`
    std::vector<uint8_t> fingerprint(const llama_tokens & prompt, llama_token id_last) {
        std::vector<uint8_t> res(llama_state_seq_get_size_ext(ctx_dft, SEQ, LLAMA_STATE_SEQ_FLAGS_NONE));
        res.resize(llama_state_seq_get_data_ext(ctx_dft, res.data(), res.size(), SEQ, LLAMA_STATE_SEQ_FLAGS_NONE));

        std::vector<uint8_t> data;
        common_speculative_get_state(spec, SEQ, data);
        res.insert(res.end(), data.begin(), data.end());

        fp_n_spec = data.size();
        fp_n_dft  = res.size() - fp_n_spec;

        llama_tokens draft;
        common_speculative_begin(spec, SEQ, prompt);
        auto & dp = common_speculative_get_draft_params(spec, SEQ);
        dp = {};
        dp.drafting = true;
        dp.n_max    = 3;
        dp.pos0     = (llama_pos) prompt.size();
        dp.id_last  = id_last;
        dp.prompt   = &prompt;
        dp.result   = &draft;
        common_speculative_draft(spec);

        const auto * p = (const uint8_t *) draft.data();
        res.insert(res.end(), p, p + draft.size() * sizeof(llama_token));

        // the draft wrote its tokens to the draft context
        llama_memory_seq_rm(llama_get_memory(ctx_dft), SEQ, (llama_pos) prompt.size(), -1);

        return res;
    }
};

// generation steps of two sequences, the order of the server
struct steps_run {
    static constexpr int n_seq   = 2;
    static constexpr int n_draft = 3;

    llama_context * ctx_tgt;
    llama_context * ctx_dft;
    int             n_vocab;

    common_speculative * spec = nullptr;

    llama_tokens tokens[n_seq]; // the tokens in the memory of each sequence
    llama_token  id_last[n_seq] = { 0, 0 };

    // everything that the steps computed
    std::vector<uint8_t> rec;

    steps_run(common_params & params, llama_context * ctx_tgt, llama_context * ctx_dft, int n_vocab) :
        ctx_tgt(ctx_tgt), ctx_dft(ctx_dft), n_vocab(n_vocab) {
        llama_memory_clear(llama_get_memory(ctx_tgt), true);
        llama_memory_clear(llama_get_memory(ctx_dft), true);
        spec = common_speculative_init(params.speculative, n_seq);
    }

    ~steps_run() {
        common_speculative_free(spec);
    }

    void record(const void * data, size_t size) {
        const auto * p = (const uint8_t *) data;
        rec.insert(rec.end(), p, p + size);
    }

    void record_state(llama_seq_id seq_id) {
        std::vector<uint8_t> data;
        common_speculative_get_state(spec, seq_id, data);
        record(data.data(), data.size());
    }

    // the target decode and the catch-up, in the order of the server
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

    llama_token argmax(int32_t i_batch) {
        const float * logits = llama_get_logits_ith(ctx_tgt, i_batch);
        record(logits, (size_t) n_vocab * sizeof(float));
        return argmax_of(logits, n_vocab);
    }

    // prompt batches: `parts` holds (seq_id, tokens) pairs that go to one batch, only the last token of each sequence has an output
    bool prompt(const std::vector<std::pair<llama_seq_id, llama_tokens>> & parts) {
        common_batch batch(ctx_tgt);
        std::vector<int32_t> i_last(n_seq, -1);
        for (const auto & [seq_id, toks] : parts) {
            for (size_t i = 0; i < toks.size(); i++) {
                i_last[seq_id] = batch.add(toks[i], (llama_pos) tokens[seq_id].size(), seq_id, i + 1 == toks.size());
                tokens[seq_id].push_back(toks[i]);
            }
        }
        if (!decode(batch)) {
            return false;
        }
        for (llama_seq_id seq_id = 0; seq_id < n_seq; seq_id++) {
            if (i_last[seq_id] >= 0) {
                id_last[seq_id] = argmax(i_last[seq_id]);
                record_state(seq_id);
            }
        }
        return true;
    }

    // one step of the sequences in `seqs`: n_accept[seq] drafts are taken, the rest is rolled back
    bool step(const std::vector<llama_seq_id> & seqs, const int * n_accept) {
        llama_tokens draft[n_seq];
        for (llama_seq_id seq_id : seqs) {
            auto & dp = common_speculative_get_draft_params(spec, seq_id);
            dp = {};
            dp.drafting = true;
            dp.n_max    = n_draft;
            dp.pos0     = (llama_pos) tokens[seq_id].size();
            dp.id_last  = id_last[seq_id];
            dp.prompt   = &tokens[seq_id];
            dp.result   = &draft[seq_id];
        }
        common_speculative_draft(spec);

        // the server drops the tokens of the draft from the draft context, the catch-up evaluates them again
        for (llama_seq_id seq_id : seqs) {
            llama_memory_seq_rm(llama_get_memory(ctx_dft), seq_id, (llama_pos) tokens[seq_id].size(), -1);
            record(draft[seq_id].data(), draft[seq_id].size() * sizeof(llama_token));
        }

        common_batch batch(ctx_tgt);
        int32_t i_beg[n_seq] = { -1, -1 };
        for (llama_seq_id seq_id : seqs) {
            const llama_pos pos0 = (llama_pos) tokens[seq_id].size();
            i_beg[seq_id] = batch.add(id_last[seq_id], pos0, seq_id, true);
            for (size_t i = 0; i < draft[seq_id].size(); i++) {
                batch.add(draft[seq_id][i], pos0 + 1 + (llama_pos) i, seq_id, true);
            }
        }
        if (!decode(batch)) {
            return false;
        }

        for (llama_seq_id seq_id : seqs) {
            const int n_acc = std::min<int>(n_accept[seq_id], (int) draft[seq_id].size());

            llama_token next = 0;
            for (int i = 0; i <= (int) draft[seq_id].size(); i++) {
                const llama_token id = argmax(i_beg[seq_id] + i);
                if (i == n_acc) {
                    next = id;
                }
            }

            common_speculative_accept(spec, seq_id, (uint16_t) n_acc);

            tokens[seq_id].push_back(id_last[seq_id]);
            tokens[seq_id].insert(tokens[seq_id].end(), draft[seq_id].begin(), draft[seq_id].begin() + n_acc);
            id_last[seq_id] = next;

            llama_memory_seq_rm(llama_get_memory(ctx_tgt), seq_id, (llama_pos) tokens[seq_id].size(), -1);
            llama_memory_seq_rm(llama_get_memory(ctx_dft), seq_id, (llama_pos) tokens[seq_id].size(), -1);

            record_state(seq_id);
        }
        return true;
    }

    // the drafts of one sequence, dropped from the draft context as in step()
    llama_tokens draft_seq(llama_seq_id seq_id) {
        llama_tokens res;
        auto & dp = common_speculative_get_draft_params(spec, seq_id);
        dp = {};
        dp.drafting = true;
        dp.n_max    = n_draft;
        dp.pos0     = (llama_pos) tokens[seq_id].size();
        dp.id_last  = id_last[seq_id];
        dp.prompt   = &tokens[seq_id];
        dp.result   = &res;
        common_speculative_draft(spec);

        llama_memory_seq_rm(llama_get_memory(ctx_dft), seq_id, (llama_pos) tokens[seq_id].size(), -1);
        return res;
    }

    // one batch of id_last and `toks` of one sequence, logits for all; the first n_take of `toks` are taken, the rest is rolled back
    // drafted: `toks` is a draft of draft_seq(), else nothing is accepted (the catch-up keeps the row of the last token)
    // logits: the rows of id_last and of the taken tokens
    bool take(llama_seq_id seq_id, const llama_tokens & toks, int n_take, bool drafted, std::vector<float> & logits) {
        GGML_ASSERT(n_take >= 0 && n_take <= (int) toks.size());

        common_batch batch(ctx_tgt);
        const llama_pos pos0 = (llama_pos) tokens[seq_id].size();
        batch.add(id_last[seq_id], pos0, seq_id, true);
        for (size_t i = 0; i < toks.size(); i++) {
            batch.add(toks[i], pos0 + 1 + (llama_pos) i, seq_id, true);
        }
        if (!decode(batch)) {
            return false;
        }

        logits.clear();
        for (int i = 0; i <= n_take; i++) {
            const float * row = llama_get_logits_ith(ctx_tgt, i);
            logits.insert(logits.end(), row, row + n_vocab);
        }

        if (drafted) {
            common_speculative_accept(spec, seq_id, (uint16_t) n_take);
        }

        tokens[seq_id].push_back(id_last[seq_id]);
        tokens[seq_id].insert(tokens[seq_id].end(), toks.begin(), toks.begin() + n_take);
        id_last[seq_id] = argmax_of(logits.data() + (size_t) n_take*n_vocab, n_vocab);

        return llama_memory_seq_rm(llama_get_memory(ctx_tgt), seq_id, (llama_pos) tokens[seq_id].size(), -1) &&
               llama_memory_seq_rm(llama_get_memory(ctx_dft), seq_id, (llama_pos) tokens[seq_id].size(), -1);
    }

    // a batch that the target context refuses: the server then does not call the speculative context
    bool decode_invalid() {
        common_batch batch(ctx_tgt);
        batch.add(id_last[0], (llama_pos) tokens[0].size() - 1, 0, true);
        return llama_process(ctx_tgt, LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0;
    }

    void erase(llama_seq_id seq_id) {
        llama_memory_seq_rm(llama_get_memory(ctx_tgt), seq_id, -1, -1);
        llama_memory_seq_rm(llama_get_memory(ctx_dft), seq_id, -1, -1);
        common_speculative_reset(spec, seq_id);
        tokens[seq_id].clear();
    }

    struct saved {
        std::vector<uint8_t> tgt;
        std::vector<uint8_t> dft;
        std::vector<uint8_t> spec;
        llama_tokens         tokens;
        llama_token          id_last;
    };

    saved save(llama_seq_id seq_id) {
        saved res;
        res.tgt.resize(llama_state_seq_get_size_ext(ctx_tgt, seq_id, LLAMA_STATE_SEQ_FLAGS_NONE));
        res.tgt.resize(llama_state_seq_get_data_ext(ctx_tgt, res.tgt.data(), res.tgt.size(), seq_id, LLAMA_STATE_SEQ_FLAGS_NONE));
        res.dft.resize(llama_state_seq_get_size_ext(ctx_dft, seq_id, LLAMA_STATE_SEQ_FLAGS_NONE));
        res.dft.resize(llama_state_seq_get_data_ext(ctx_dft, res.dft.data(), res.dft.size(), seq_id, LLAMA_STATE_SEQ_FLAGS_NONE));
        common_speculative_get_state(spec, seq_id, res.spec);
        res.tokens  = tokens[seq_id];
        res.id_last = id_last[seq_id];
        return res;
    }

    bool load(llama_seq_id seq_id, const saved & s) {
        llama_memory_seq_rm(llama_get_memory(ctx_tgt), seq_id, -1, -1);
        llama_memory_seq_rm(llama_get_memory(ctx_dft), seq_id, -1, -1);
        const bool ok =
            llama_state_seq_set_data_ext(ctx_tgt, s.tgt.data(), s.tgt.size(), seq_id, LLAMA_STATE_SEQ_FLAGS_NONE) != 0 &&
            llama_state_seq_set_data_ext(ctx_dft, s.dft.data(), s.dft.size(), seq_id, LLAMA_STATE_SEQ_FLAGS_NONE) != 0;
        common_speculative_reset(spec, seq_id);
        common_speculative_set_state(spec, seq_id, s.spec);
        tokens[seq_id]  = s.tokens;
        id_last[seq_id] = s.id_last;
        return ok;
    }
};

static uint64_t fnv1a(const std::vector<uint8_t> & data) {
    uint64_t h = 0xcbf29ce484222325ull;
    for (uint8_t b : data) {
        h = (h ^ b) * 0x100000001b3ull;
    }
    return h;
}

// n_reused4: graphs that the draft context reused in the first four steps
static std::vector<uint8_t> run_steps(common_params & params, llama_context * ctx_tgt, llama_context * ctx_dft, int n_vocab, int & n_reused4) {
    auto what = [&](const char * text) {
        static std::string buf;
        buf = std::string("steps: ") + text;
        return buf.c_str();
    };

    const llama_tokens P0  = make_tokens(110, 11, n_vocab);
    const llama_tokens P1  = make_tokens(28, 12, n_vocab);
    const llama_tokens P1b = make_tokens(20, 13, n_vocab);

    // drafts taken per step and sequence: every count from none to all
    static const int n_accept[12][2] = {
        { 3, 0 }, { 1, 3 }, { 0, 2 }, { 2, 1 }, { 3, 3 }, { 0, 0 }, { 1, 2 }, { 2, 3 }, { 3, 1 }, { 0, 3 }, { 2, 0 }, { 1, 1 },
    };

    steps_run r(params, ctx_tgt, ctx_dft, n_vocab);

    // the prompt of sequence 0 in two batches, the second one together with the prompt of sequence 1
    check(r.prompt({ { 0, llama_tokens(P0.begin(), P0.begin() + 80) } }), what("first prompt batch of sequence 0"));
    check(r.prompt({ { 0, llama_tokens(P0.begin() + 80, P0.end()) }, { 1, P1 } }), what("prompt batch of both sequences"));
    common_speculative_begin(r.spec, 0, r.tokens[0]);
    common_speculative_begin(r.spec, 1, r.tokens[1]);

    const int n_reused0 = llama_perf_context(ctx_dft).n_reused;

    bool ok = true;
    for (int i = 0; i < 4; i++) {
        ok = ok && r.step({ 0, 1 }, n_accept[i]);
    }
    check(ok, what("4 steps of both sequences"));

    n_reused4 = llama_perf_context(ctx_dft).n_reused - n_reused0;

    // a refused batch changes nothing
    check(r.decode_invalid(), what("the target context refuses a batch at a position that it has"));
    check(r.step({ 0, 1 }, n_accept[4]) && r.step({ 0, 1 }, n_accept[5]), what("2 steps after the refused batch"));

    // sequence 1 is erased and gets a new prompt, sequence 0 goes on alone and then with it
    r.erase(1);
    check(r.step({ 0 }, n_accept[6]), what("a step of sequence 0 after sequence 1 was erased"));
    check(r.prompt({ { 1, P1b } }), what("new prompt of sequence 1"));
    common_speculative_begin(r.spec, 1, r.tokens[1]);
    check(r.step({ 0, 1 }, n_accept[7]), what("a step of both sequences after the new prompt"));

    // sequence 0 goes back to a saved state: the step after the load repeats the step after the save
    const auto saved = r.save(0);
    const size_t rec0 = r.rec.size();
    check(r.step({ 0 }, n_accept[8]), what("a step of sequence 0 after its state was saved"));
    const std::vector<uint8_t> rec_a(r.rec.begin() + rec0, r.rec.end());

    check(r.step({ 0, 1 }, n_accept[9]), what("a step of both sequences"));

    check(r.load(0, saved), what("the saved state of sequence 0 is loaded"));
    const size_t rec1 = r.rec.size();
    check(r.step({ 0 }, n_accept[8]), what("a step of sequence 0 after the load"));
    const std::vector<uint8_t> rec_b(r.rec.begin() + rec1, r.rec.end());
    if (params.kv_unified) {
        // the loaded cells have other places in a unified cache, the attention then adds the rows in another order
        printf("note: %s\n", what("unified KV cache, the step after the load is not compared with the step after the save"));
    } else {
        check(rec_a == rec_b, what("the step after the load gives the logits, draft and state of the step after the save"));
    }

    check(r.step({ 0, 1 }, n_accept[10]) && r.step({ 0, 1 }, n_accept[11]), what("2 steps of both sequences after the load"));

    return r.rec;
}

// the floats of a and b with other bits, and the largest difference
static size_t logits_diff(const std::vector<float> & a, const std::vector<float> & b, float & max_diff) {
    max_diff = 0.0f;
    if (a.size() != b.size()) {
        max_diff = INFINITY;
        return std::max(a.size(), b.size());
    }
    size_t n = 0;
    for (size_t i = 0; i < a.size(); i++) {
        if (std::memcmp(&a[i], &b[i], sizeof(float)) != 0) {
            n++;
            max_diff = std::max(max_diff, std::fabs(a[i] - b[i]));
        }
    }
    return n;
}

static bool is_gpu(ggml_backend_dev_t dev) {
    const auto type = ggml_backend_dev_type(dev);
    return type == GGML_BACKEND_DEVICE_TYPE_GPU || type == GGML_BACKEND_DEVICE_TYPE_IGPU;
}

static bool gpu_registered() {
    for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
        if (is_gpu(ggml_backend_dev_get(i))) {
            return true;
        }
    }
    return false;
}

// true when no layer of the model of params runs on a GPU (gpu: a GPU device is registered)
static bool layers_on_cpu(const common_params & params, bool gpu) {
    if (params.n_gpu_layers == 0) {
        return true;
    }
    // -dev: the list ends with nullptr, -dev none gives only nullptr
    if (!params.devices.empty()) {
        return std::none_of(params.devices.begin(), params.devices.end(), [&](ggml_backend_dev_t dev) { return dev != nullptr && is_gpu(dev); });
    }
    return !gpu;
}

// true when no layer of the target and of the draft runs on a GPU: only there the rows of a batch do not depend on the batch (see the
// header for the two GPU effects). With a draft model file (-md) the draft has its own placement (-ngld, -devd).
static bool rows_batch_independent(const common_params & params, bool gpu) {
    return layers_on_cpu(params, gpu) && layers_on_cpu(common_base_params_to_speculative(params), gpu);
}

static bool rows_batch_independent(const common_params & params) {
    return rows_batch_independent(params, gpu_registered());
}

// the guard above with a GPU device: the target and a draft model file each have their placement, without a file the draft takes the
// placement of the target (only the parameters are read, no model is loaded)
static void run_guard(const common_params & params) {
    struct guard_case {
        const char * name;
        int32_t      ngl;
        int32_t      ngld;
        bool         draft_file;
        bool         want;
    };
    static const guard_case cases[] = {
        { "target and draft on the CPU (-ngl 0, -md, -ngld 0)",           0,  0, true,  true  },
        { "target on the CPU, draft on the GPU (-ngl 0, -md, -ngld 99)",  0, 99, true,  false },
        { "target on the GPU, draft on the CPU (-ngl 99, -md, -ngld 0)", 99,  0, true,  false },
        { "target on the CPU, no draft model file (-ngl 0, -ngld 99)",    0, 99, false, true  },
    };
    for (const auto & c : cases) {
        common_params p = params;
        p.n_gpu_layers = c.ngl;
        p.devices.clear();
        p.speculative.draft.n_gpu_layers = c.ngld;
        p.speculative.draft.devices.clear();
        p.speculative.draft.mparams = {};
        if (c.draft_file) {
            p.speculative.draft.mparams.path = "draft.gguf";
        }
        const bool exact = rows_batch_independent(p, true);
        check(exact == c.want, (std::string("guard: with a GPU device, ") + c.name + ": the rows " + (c.want ? "do not depend" : "depend") +
              " on the batch (guard: " + (exact ? "independent" : "dependent") + ")").c_str());
    }
}

// group: batches of two sequences with one run each, see the header
struct group_run {
    static constexpr int n_seq = 2;

    // the entries of one sequence in a batch: all with an output (a verify run) or only the last one (a prompt run)
    struct part {
        llama_seq_id seq_id;
        llama_tokens toks;  // a verify run: id_last, the other tokens are replaced by a draft
        bool         all_out;
        int          n_acc; // accepted drafts after the batch, -1: no accept
    };

    llama_context * ctx_tgt;
    llama_context * ctx_dft;
    size_t          n_embd;

    common_speculative * spec = nullptr;

    llama_tokens tokens[n_seq];

    // after each batch: the speculative states and the draft context states of both sequences; the drafts
    struct record {
        std::vector<uint8_t> spec;
        std::vector<uint8_t> dft;
        std::vector<uint8_t> drafts;

        bool operator==(const record & o) const { return spec == o.spec && dft == o.dft && drafts == o.drafts; }
    } rec;

    group_run(common_params & params, llama_context * ctx_tgt, llama_context * ctx_dft) :
        ctx_tgt(ctx_tgt), ctx_dft(ctx_dft), n_embd(llama_model_n_embd_out(llama_get_model(ctx_tgt))) {
        llama_memory_clear(llama_get_memory(ctx_tgt), true);
        llama_memory_clear(llama_get_memory(ctx_dft), true);
        spec = common_speculative_init(params.speculative, n_seq);
    }

    ~group_run() {
        common_speculative_free(spec);
    }

    std::vector<uint8_t> spec_state(llama_seq_id seq_id) const {
        std::vector<uint8_t> data;
        common_speculative_get_state(spec, seq_id, data);
        return data;
    }

    std::vector<uint8_t> dft_state(llama_seq_id seq_id) const {
        std::vector<uint8_t> res(llama_state_seq_get_size_ext(ctx_dft, seq_id, LLAMA_STATE_SEQ_FLAGS_NONE));
        res.resize(llama_state_seq_get_data_ext(ctx_dft, res.data(), res.size(), seq_id, LLAMA_STATE_SEQ_FLAGS_NONE));
        return res;
    }

    // the speculative state, the draft context state and its last position of both sequences
    std::vector<uint8_t> snapshot() const {
        std::vector<uint8_t> res;
        for (llama_seq_id seq_id = 0; seq_id < n_seq; seq_id++) {
            const auto s = spec_state(seq_id);
            const auto d = dft_state(seq_id);
            const llama_pos p = llama_memory_seq_pos_max(llama_get_memory(ctx_dft), seq_id);
            res.insert(res.end(), s.begin(), s.end());
            res.insert(res.end(), d.begin(), d.end());
            res.insert(res.end(), (const uint8_t *) &p, (const uint8_t *) &p + sizeof(p));
        }
        return res;
    }

    // the h row of entry k of the last target decode, from the device rows when the draft reads them there
    std::vector<uint8_t> h_row(int32_t k) const {
        std::vector<uint8_t> res(n_embd * sizeof(float));
        if (!llama_get_embeddings_nextn_rows(ctx_tgt, k, 1, (float *) res.data())) {
            const float * h = llama_get_embeddings_nextn_ith(ctx_tgt, k);
            GGML_ASSERT(h != nullptr);
            std::memcpy(res.data(), h, res.size());
        }
        return res;
    }

    // the speculative state of seq_id is the h row of the entry tagged (seq_id, ord), and of no other entry of the batch with an output:
    // an entry without an output has no h row where the target keeps only the output rows (a draft that shares its memory)
    void check_tag(const std::vector<std::pair<llama_seq_id, int>> & tags, const std::vector<bool> & outs, llama_seq_id seq_id, int ord,
            const char * when) const {
        const auto st = spec_state(seq_id);
        int  n_match = 0;
        int  n_rows  = 0;
        bool own     = false;
        for (int32_t k = 0; k < (int32_t) tags.size(); k++) {
            if (!outs[k]) {
                continue;
            }
            n_rows++;
            if (st == h_row(k)) {
                n_match++;
                own = own || tags[k] == std::make_pair(seq_id, ord);
            }
        }
        char what[256];
        snprintf(what, sizeof(what), "group: tags: %s, the state of sequence %d is the row of its entry %d and of no other entry (%d of %d output rows match)",
                 when, (int) seq_id, ord, n_match, n_rows);
        check(n_match == 1 && own, what);
    }

    // the parts in one batch, or in one batch each (split, the per-sequence oracle): target decode, catch-up, accepts, rollback
    bool feed(const std::vector<part> & parts, bool split, const char * name) {
        std::vector<std::vector<part>> batches;
        if (split) {
            for (const auto & p : parts) {
                batches.push_back({ p });
            }
        } else {
            batches.push_back(parts);
        }
        for (auto & b : batches) {
            // a verify run: its first token, then the draft of the sequence (the accept below needs one)
            for (auto & p : b) {
                if (p.n_acc >= 0) {
                    llama_tokens d;
                    if (!draft_seq(p.seq_id, p.toks[0], (int) p.toks.size() - 1, d) || d.size() + 1 != p.toks.size()) {
                        return false;
                    }
                    std::copy(d.begin(), d.end(), p.toks.begin() + 1);
                }
            }
            common_batch batch(ctx_tgt);
            std::vector<std::pair<llama_seq_id, int>> tags;
            std::vector<bool> outs;
            for (const auto & p : b) {
                for (size_t i = 0; i < p.toks.size(); i++) {
                    const bool out = p.all_out || i + 1 == p.toks.size();
                    batch.add(p.toks[i], (llama_pos) (tokens[p.seq_id].size() + i), p.seq_id, out);
                    tags.emplace_back(p.seq_id, (int) i);
                    outs.push_back(out);
                }
            }
            if (llama_process(ctx_tgt, LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
                return false;
            }
            llama_synchronize(ctx_tgt);
            if (!common_speculative_process(spec, batch)) {
                return false;
            }
            const std::string when = std::string(name) + (split ? " (oracle)" : "");
            for (const auto & p : b) {
                check_tag(tags, outs, p.seq_id, (int) p.toks.size() - 1, (when + ", after the batch").c_str());
            }
            for (const auto & p : b) {
                size_t n_keep = p.toks.size();
                if (p.n_acc >= 0) {
                    common_speculative_accept(spec, p.seq_id, (uint16_t) p.n_acc);
                    check_tag(tags, outs, p.seq_id, p.n_acc, (when + ", after accept " + std::to_string(p.n_acc)).c_str());
                    n_keep = (size_t) p.n_acc + 1;
                }
                tokens[p.seq_id].insert(tokens[p.seq_id].end(), p.toks.begin(), p.toks.begin() + n_keep);
                if (!llama_memory_seq_rm(llama_get_memory(ctx_tgt), p.seq_id, (llama_pos) tokens[p.seq_id].size(), -1) ||
                    !llama_memory_seq_rm(llama_get_memory(ctx_dft), p.seq_id, (llama_pos) tokens[p.seq_id].size(), -1)) {
                    return false;
                }
            }
        }
        for (llama_seq_id seq_id = 0; seq_id < n_seq; seq_id++) {
            const auto st = spec_state(seq_id);
            const auto ds = dft_state(seq_id);
            rec.spec.insert(rec.spec.end(), st.begin(), st.end());
            rec.dft.insert(rec.dft.end(), ds.begin(), ds.end());
        }
        return true;
    }

    // a batch that common_speculative_process() must refuse, before it changes any state
    void check_refused(const common_batch & batch, const char * what) {
        const auto before = snapshot();
        const bool refused = !common_speculative_process(spec, batch);
        check(refused, (std::string("group: reject: ") + what + " is refused").c_str());
        check(snapshot() == before, (std::string("group: reject: ") + what + " changes no state").c_str());
    }

    // a draft of n_max tokens of one sequence after id_last, dropped from the draft context as the server does
    bool draft_seq(llama_seq_id seq_id, llama_token id_last, int n_max, llama_tokens & res) {
        res.clear();
        auto & dp = common_speculative_get_draft_params(spec, seq_id);
        dp = {};
        dp.drafting = true;
        dp.n_max    = n_max;
        dp.pos0     = (llama_pos) tokens[seq_id].size();
        dp.id_last  = id_last;
        dp.prompt   = &tokens[seq_id];
        dp.result   = &res;
        common_speculative_draft(spec);
        // the length first: the record compares the drafts call by call, not only their concatenation
        const int32_t n = (int32_t) res.size();
        rec.drafts.insert(rec.drafts.end(), (const uint8_t *) &n, (const uint8_t *) (&n + 1));
        rec.drafts.insert(rec.drafts.end(), (const uint8_t *) res.data(), (const uint8_t *) (res.data() + res.size()));
        return llama_memory_seq_rm(llama_get_memory(ctx_dft), seq_id, (llama_pos) tokens[seq_id].size(), -1);
    }
};

// mode 0: grouped batches, 1: the same with refused batches between the steps, 2: every run in a batch of its own (the oracle)
static group_run::record group_steps(common_params & params, llama_context * ctx_tgt, llama_context * ctx_dft, int n_vocab, int mode) {
    group_run r(params, ctx_tgt, ctx_dft);
    const bool split = mode == 2;
    const char * mode_name[3] = { "grouped", "with refused batches", "oracle" };

    const llama_tokens id_last = make_tokens(2, 27, n_vocab);

    // runs of unequal length: the target splits a batch into ubatches with runs of one length
    const std::vector<group_run::part> prompt = { { 0, make_tokens(5, 21, n_vocab), false, -1 }, { 1, make_tokens(17, 22, n_vocab), false, -1 } };
    // a verify run of sequence 0 (1 of 3 drafts taken) next to a prompt run of sequence 1
    const std::vector<group_run::part> step1 = { { 0, make_tokens(4, 23, n_vocab), true, 1 }, { 1, make_tokens(6, 24, n_vocab), false, -1 } };
    // the other order: a verify run of sequence 1 (none of 2 drafts taken) first, then 4 tokens of sequence 0
    const std::vector<group_run::part> step2 = { { 1, make_tokens(3, 25, n_vocab), true, 0 }, { 0, make_tokens(4, 26, n_vocab), false, -1 } };
    // a prompt run of sequence 0 (output on its last row) before a verify run of sequence 1 (2 of 3 drafts taken)
    const std::vector<group_run::part> step3 = { { 0, make_tokens(5, 29, n_vocab), false, -1 }, { 1, make_tokens(4, 30, n_vocab), true, 2 } };

    bool ok = r.feed(prompt, split, "prompt batch") && r.feed(step1, split, "step 1");

    if (ok && mode == 1) {
        const llama_pos p0 = (llama_pos) r.tokens[0].size();
        const llama_pos p1 = (llama_pos) r.tokens[1].size();
        const llama_tokens t = make_tokens(4, 28, n_vocab);
        {
            common_batch batch(ctx_tgt);
            batch.add(t[0], p0,     0, true);
            batch.add(t[1], p0 + 1, 0, true);
            batch.add(t[2], p1,     1, true);
            batch.add(t[3], p0 + 2, 0, true);
            r.check_refused(batch, "a batch whose run of sequence 0 starts again after sequence 1 ([0 0 1 0])");
        }
        {
            common_batch batch(ctx_tgt);
            batch.add(t[0], p0, std::vector<llama_seq_id>{ 0, 1 }, true);
            r.check_refused(batch, "an entry of sequences 0 and 1");
        }
        {
            common_batch batch(ctx_tgt);
            batch.add(t[0], p0, 0, true);
            batch.add(t[1], 0,  2, true);
            r.check_refused(batch, "an entry of sequence 2 (2 sequences)");
        }
        {
            common_batch batch(ctx_tgt);
            batch.add(t[2], p1,     1, true);
            batch.add(t[0], p0,     0, true);
            batch.add(t[1], p0 + 1, 0, true);
            batch.add(t[3], p1 + 1, 1, true);
            r.check_refused(batch, "a batch whose run of sequence 1 starts again after sequence 0 ([1 0 0 1])");
        }
        {
            common_batch batch(ctx_tgt);
            batch.add(t[0], p0,     0, true);
            batch.add(t[1], p0 + 1, 0, true);
            batch.add(t[2], p1,     1, true);
            batch.add(t[3], p1 + 1, 1, true);
            batch.add_seq(0, 1);
            r.check_refused(batch, "an entry of sequences 0 and 1 in front of a run of each sequence");
        }
    }

    ok = ok && r.feed(step2, split, "step 2");
    // a refusal of the prompt -> verify order is a named FAIL of its own
    ok = ok && r.feed(step3, split, "step 3");
    check(ok, (std::string("group: step 3 of the run ") + mode_name[mode] + ", a prompt run before a verify run, is decoded and processed").c_str());
    // the final draft of each sequence: n_max 3 with p_min 0 gives 3 tokens
    for (llama_seq_id seq_id = 0; seq_id < group_run::n_seq; seq_id++) {
        llama_tokens d;
        const bool drafted = ok && r.draft_seq(seq_id, id_last[seq_id], 3, d);
        check(drafted && d.size() == 3, (std::string("group: the final draft of sequence ") + std::to_string(seq_id) + " in the run " +
              mode_name[mode] + " has 3 tokens (" + std::to_string(d.size()) + ")").c_str());
        ok = drafted;
    }
    check(ok, (std::string("group: the batches of the run ") + mode_name[mode] + " are decoded").c_str());

    return ok ? r.rec : group_run::record();
}

static void run_group(common_params & params, llama_context * ctx_tgt, llama_context * ctx_dft, int n_vocab) {
    const auto rec_grouped = group_steps(params, ctx_tgt, ctx_dft, n_vocab, 0);
    const auto rec_refused = group_steps(params, ctx_tgt, ctx_dft, n_vocab, 1);
    const auto rec_oracle  = group_steps(params, ctx_tgt, ctx_dft, n_vocab, 2);

    check(!rec_grouped.spec.empty() && rec_refused == rec_grouped,
          "group: reject: the run with the refused batches gives the states and drafts of the run without them");

    // a GPU and the cells of a unified cache make the rows of a batch depend on the other rows, then the oracle is only printed
    const bool exact = rows_batch_independent(params) && !params.kv_unified;
    if (exact) {
        check(!rec_oracle.spec.empty() && rec_oracle.spec == rec_grouped.spec,
              "group: oracle: each run in a batch of its own gives the speculative states of the grouped run");
        check(!rec_oracle.drafts.empty() && rec_oracle.drafts == rec_grouped.drafts,
              "group: oracle: each run in a batch of its own gives the drafts of the grouped run");
    }
    // the draft context states are not checked: the comparison changes the target batches and the catch-up batches at the same time
    const auto same = [](const std::vector<uint8_t> & a, const std::vector<uint8_t> & b) { return a == b ? "the same" : "other"; };
    printf("note: group: oracle%s: each run in a batch of its own gives %s speculative states, %s draft context states, %s drafts\n",
           exact ? "" : " (not checked: a GPU or a unified cache)", same(rec_oracle.spec, rec_grouped.spec), same(rec_oracle.dft, rec_grouped.dft),
           same(rec_oracle.drafts, rec_grouped.drafts));
}

// rollback: sequence 0 takes n_acc[0] of 3 drafts in a step and n_acc[1] in the next one, the rest is rolled back; then it decodes id_last
// with a new draft, or alone. The reference decodes the taken tokens of both steps in one batch, without drafts, then the same last batch.
// On the CPU the rows of a batch of 2 or more tokens do not depend on each other, but a matrix product of 1 token takes another kernel.
// The reference never decodes as a batch of 1 token a row that the run with drafts decodes in a longer batch: the steps with drafts are
// batches of 4 tokens, the reference decodes id_last and the taken tokens of both steps in one batch of 4 or 6 tokens, and the last batch
// is the same in both runs (4 tokens, or id_last alone in both); the catch-up of the draft context decodes the same batches. So the logits,
// the draft and the speculative state must have the same bits if a rollback gives the state after the last taken token. Why it does:
// - snapshot form (gfx1103 build): a batch of n <= n_rs_seq + 1 tokens writes slot k of each recurrent row with the state k tokens before
//   its end: the delta net state, the conv history and the PLE conv history of qwen4exp (p_l of the PLE layer, a copy of the last
//   (kernel - 1)*ngram input columns, no arithmetic, all slots written: build_conv_state_at with one_slot false). A rollback of k tokens
//   sets rs_idx to k, the next batch reads slot k of every row (s_copy()).
// - qwen35moe.gdn_replay (ROCm device only, not on the CPU): only the delta net state takes the replay form, slot 0 holds the state before
//   the batch and rp_l the inputs of its tokens. The same seq_rm() lowers rs_pend by k and sets rs_idx to k. The next batch replays the
//   kept tokens (gdnr), or settles them first if it is not a replay batch (gdnm), with the steps of the stock op token by token
//   (tests/qwen35-hip-decode.cpp checks both against the stock snapshots on the device). The conv rows, p_l too, stay in the snapshot form
//   and read slot k: the state and the conv histories name the same token, the PLE history needs no settle.
// - rs_replay (other builds): the conv rows keep the window and the pending columns, the gdn op the pending inputs; seq_rm() lowers rs_pend
//   by k, the next batch replays the kept tokens with the steps of the new ones.
// On a GPU (rows_batch_independent() false) the reference is not exact: the comparisons are notes, and a second run with drafts must give the bits of the first one.
static void run_rollback(common_params & params, llama_context * ctx_tgt, llama_context * ctx_dft, int n_vocab) {
    // every count from none to all, in the first and in the second step
    static const int n_accept[4][2] = { { 0, 2 }, { 1, 3 }, { 2, 0 }, { 3, 1 } };

    const bool exact = rows_batch_independent(params);
    if (!exact) {
        printf("note: rollback: a GPU decodes the layers, the reference is compared only on the CPU\n");
    }

    const llama_tokens P = make_tokens(37, 21, n_vocab);

    struct result {
        std::vector<float>   logits;   // the rows of id_last and of the taken tokens of both steps
        std::vector<float>   last;     // the rows of the last batch
        std::vector<uint8_t> state[2]; // the speculative state after the steps and after the last batch
        llama_tokens         draft;    // the draft of the last batch
        bool                 ok = true;
    };

    for (const auto & acc : n_accept) {
        // the last batch: id_last and a draft of 3 (on a ROCm device with qwen35moe.gdn_replay: a replay batch), or id_last alone (there:
        // the settle, then the decode of one token)
        for (const bool draft_last : { true, false }) {
            const std::string what = "rollback: " + std::to_string(acc[0]) + " then " + std::to_string(acc[1]) + " of 3 drafts taken, then " +
                (draft_last ? "a draft" : "1 token");

            result res[3]; // the run with drafts, the reference, the run with drafts again (GPU)
            llama_tokens taken; // the tokens of the steps after id_last of the prompt

            for (int ref = 0; ref < (exact ? 2 : 3) && res[0].ok; ref++) {
                auto & out = res[ref];

                steps_run r(params, ctx_tgt, ctx_dft, n_vocab);
                out.ok = r.prompt({ { SEQ, P } });
                common_speculative_begin(r.spec, SEQ, r.tokens[SEQ]);

                if (ref != 1) {
                    std::vector<float> logits;
                    for (int s = 0; s < 2 && out.ok; s++) {
                        const llama_tokens draft = r.draft_seq(SEQ);
                        out.ok = draft.size() == steps_run::n_draft && r.take(SEQ, draft, acc[s], true, logits);
                        out.logits.insert(out.logits.end(), logits.begin(), logits.end());
                    }
                    if (out.ok && ref == 0) {
                        taken.assign(r.tokens[SEQ].begin() + P.size() + 1, r.tokens[SEQ].end());
                    }
                } else {
                    out.ok = out.ok && r.take(SEQ, taken, (int) taken.size(), false, out.logits);
                }
                common_speculative_get_state(r.spec, SEQ, out.state[0]);

                if (draft_last) {
                    // both runs decode the draft of the run with drafts, so that the logits compare also when the drafts differ
                    out.draft = r.draft_seq(SEQ);
                    const llama_tokens & last = res[0].draft;
                    out.ok = out.ok && last.size() == steps_run::n_draft && r.take(SEQ, last, steps_run::n_draft, true, out.last);
                } else {
                    out.ok = out.ok && r.take(SEQ, {}, 0, false, out.last);
                }
                common_speculative_get_state(r.spec, SEQ, out.state[1]);
            }

            check(res[0].ok && res[1].ok && (exact || res[2].ok), (what + ": the decodes and the rollbacks succeed").c_str());
            if (!res[0].ok || !res[1].ok || (!exact && !res[2].ok)) {
                continue;
            }

            // the rows of the first step, of the second step and of the last batch
            const size_t n_first = (size_t) (1 + acc[0])*n_vocab;
            const auto part = [&](const result & x, int i) {
                const size_t n = std::min(n_first, x.logits.size());
                return i == 0 ? std::vector<float>(x.logits.begin(), x.logits.begin() + n) :
                       i == 1 ? std::vector<float>(x.logits.begin() + n, x.logits.end()) : x.last;
            };
            static const char * part_name[3] = { "first step", "second step", "last batch" };

            size_t n_diff[3];
            for (int i = 0; i < 3; i++) {
                float max_diff = 0.0f;
                n_diff[i] = logits_diff(part(res[0], i), part(res[1], i), max_diff);
                if (n_diff[i] > 0) {
                    printf("note: %s: %s: %zu of %zu logits differ, max diff %g\n", what.c_str(), part_name[i], n_diff[i], part(res[0], i).size(), max_diff);
                }
            }

            if (!exact) {
                if (res[0].draft != res[1].draft || res[0].state[0] != res[1].state[0] || res[0].state[1] != res[1].state[1]) {
                    printf("note: %s: the draft or the speculative state differs from the reference\n", what.c_str());
                }
                float max_diff = 0.0f;
                const bool same_logits = logits_diff(res[2].logits, res[0].logits, max_diff) == 0 && logits_diff(res[2].last, res[0].last, max_diff) == 0;
                check(same_logits && res[2].draft == res[0].draft && res[2].state[0] == res[0].state[0] && res[2].state[1] == res[0].state[1],
                        (what + ": a second run with drafts gives the logits, the draft and the speculative state of the first one").c_str());
                continue;
            }

            // the first step has no rollback before it: the rows of a batch with drafts are those of the batch without them
            check(n_diff[0] == 0, (what + ": the first step gives the logits of the reference").c_str());
            check(n_diff[1] == 0 && n_diff[2] == 0, (what + ": after the rollbacks the logits are those of the reference").c_str());
            check(res[0].draft == res[1].draft && res[0].state[0] == res[1].state[0] && res[0].state[1] == res[1].state[1],
                    (what + ": after the rollbacks the draft and the speculative state are those of the reference").c_str());
        }
    }
}

// decodes of the draft context with a chain [temp, dist] on the backend, 1 token or more tokens than sequences, the last one with an output
// the dist sampler keeps the input tensor of the graph that was built last with it, a decode that runs a graph again must give its random number to that graph
// no top_k in the chain: the top-k of a device gives its candidates in any order, and the token of dist depends on that order
// rebuild: a new reserve before every decode, every graph is built again (the reference)
// returns false when the context does not take the chain
// catchup: a store-only batch of one token (no output, as the catch-up of the server) before each decode; the samplers are not applied
// to its graph, so they still point into the graph of the decode before, which a decode of its shape then allocates again
static bool run_smpl(llama_context * ctx_dft, int n_vocab, int n_embd, bool rebuild, std::vector<uint8_t> & rec, int & n_reused, bool catchup = false) {
    static const int n_long[12] = { 0, 0, 1, 0, 0, 1, 1, 0, 1, 0, 0, 0 };

    rec.clear();

    llama_memory_clear(llama_get_memory(ctx_dft), true);

    // a high temperature: the token then follows the random number of the decode
    llama_sampler * chain = llama_sampler_chain_init(llama_sampler_chain_default_params());
    llama_sampler_chain_add(chain, llama_sampler_init_temp(100.0f));
    llama_sampler_chain_add(chain, llama_sampler_init_dist(1234));

    if (!llama_set_sampler(ctx_dft, SEQ, chain)) {
        llama_sampler_free(chain);
        return false;
    }

    const int n_reused0 = llama_perf_context(ctx_dft).n_reused;

    std::vector<float> h(n_embd);

    llama_pos pos = 0;
    for (int i = 0; i < 12; i++) {
        const int n_tokens = n_long[i] ? (int) llama_n_seq_max(ctx_dft) + 1 : 1;

        if (rebuild) {
            // the setting goes back to its value, the change asks for a new reserve
            llama_set_embeddings_nextn(ctx_dft, true, false);
            llama_set_embeddings_nextn(ctx_dft, true, true);
        }

        for (int j = 0; j < n_embd; j++) {
            h[j] = 0.02f * (float) ((j * 31 + i * 17) % 97 - 48);
        }

        if (catchup) {
            common_batch batch(ctx_dft);
            const int32_t idx = batch.add((llama_token) (tok_lo(n_vocab) + (i * 71 + 5) % tok_span(n_vocab)), pos++, SEQ, false);
            batch.set_embd_state(idx, { h.data(), 1, (size_t) n_embd });
            if (llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
                rec.clear();
                break;
            }
        }

        common_batch batch(ctx_dft);
        int32_t idx = -1;
        for (int k = 0; k < n_tokens; k++) {
            idx = batch.add((llama_token) (tok_lo(n_vocab) + (i * 131 + k * 17) % tok_span(n_vocab)), pos++, SEQ, k + 1 == n_tokens);
            batch.set_embd_state(idx, { h.data(), 1, (size_t) n_embd });
        }
        if (llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
            rec.clear();
            break;
        }

        const llama_token id = llama_get_sampled_token_ith(ctx_dft, idx);
        const auto * p = (const uint8_t *) &id;
        rec.insert(rec.end(), p, p + sizeof(id));
    }

    n_reused = llama_perf_context(ctx_dft).n_reused - n_reused0;

    llama_set_sampler(ctx_dft, SEQ, nullptr);
    llama_sampler_free(chain);

    llama_memory_clear(llama_get_memory(ctx_dft), true);

    return true;
}

struct hnorm_capture {
    std::vector<float> data;
    int n_hit = 0;
};

static bool hnorm_eval_cb(struct ggml_tensor * t, bool ask, void * user_data) {
    const bool want = strncmp(t->name, "mtp_hnorm", 9) == 0 && t->type == GGML_TYPE_F32 && ggml_is_contiguous(t);
    if (ask || !want) {
        return want || !ask;
    }
    auto * cap = (hnorm_capture *) user_data;
    cap->data.resize(ggml_nelements(t));
    ggml_backend_tensor_get(t, cap->data.data(), 0, ggml_nbytes(t));
    cap->n_hit++;
    return true;
}

// the hnorm mode of the auto setting: the key <arch>.nextn_hnorm_per_stream of the model (an --override-kv of it first), else global
static llama_mtp_hnorm_type hnorm_auto(const common_params & params, const llama_model * model) {
    char arch[64] = {};
    llama_model_meta_val_str(model, "general.architecture", arch, sizeof(arch));
    const std::string key = std::string(arch) + ".nextn_hnorm_per_stream";
    // the first override of a key, as the model loader takes it (llama_model_loader keeps the first one in its map)
    for (const auto & kvo : params.kv_overrides) {
        if (key == kvo.key && kvo.tag == LLAMA_KV_OVERRIDE_TYPE_BOOL) {
            return kvo.val_bool ? LLAMA_MTP_HNORM_TYPE_STREAM : LLAMA_MTP_HNORM_TYPE_GLOBAL;
        }
    }
    char val[16] = {};
    if (llama_model_meta_val_str(model, key.c_str(), val, sizeof(val)) >= 0 && strcmp(val, "true") == 0) {
        return LLAMA_MTP_HNORM_TYPE_STREAM;
    }
    return LLAMA_MTP_HNORM_TYPE_GLOBAL;
}

// the RMS epsilon of the model (the one of build_norm), 1e-6 if the GGUF has none
static double model_rms_eps(const llama_model * model) {
    char arch[64] = "";
    char key[160];
    char val[64]  = "";
    if (llama_model_meta_val_str(model, "general.architecture", arch, sizeof(arch)) < 0) {
        return 1e-6;
    }
    snprintf(key, sizeof(key), "%s.attention.layer_norm_rms_epsilon", arch);
    if (llama_model_meta_val_str(model, key, val, sizeof(val)) < 0) {
        printf("note: hnorm: no %s in the model, eps 1e-6\n", key);
        return 1e-6;
    }
    return strtod(val, nullptr);
}

// three rows of h: rows 0 and 1 with streams of other sizes in each row (a single stream: the same size), row 1 also 4 times larger as a
// whole, row 2 = row 0 times 2e-4 (mean square about 1e-6, where eps matters). With y = hnorm(h) and the mean square m of the row (global)
// or of the stream of h_i (stream), the reference w_i = y_i * sqrt(m + eps) / h_i must be the same for all rows: the other mode gives
// another w_i for rows 0 and 1, a missing norm a 4 times larger w_i for row 1, another eps another w_i for row 2.
// The draft context is made as the server makes it: on the built-in head, or on the model of --spec-draft-model.
// mode auto: the graph must take the mode of the model file; global or stream (the CLI flag): that mode, whatever the file says.
static void run_hnorm(const common_params & params, llama_model * model_tgt, llama_context * ctx_tgt, int n_vocab, llama_mtp_hnorm_type mode) {
    hnorm_capture cap;

    common_params params_dft = common_base_params_to_speculative(params);
    params_dft.speculative.draft.mtp_hnorm = mode;
    params_dft.cb_eval           = hnorm_eval_cb;
    params_dft.cb_eval_user_data = &cap;

    auto spec_init = common_speculative_init_from_params(params_dft, model_tgt, ctx_tgt);
    llama_context * ctx = spec_init->context();
    if (ctx == nullptr) {
        printf("FAIL: hnorm: an MTP draft context with an eval callback\n");
        n_fail++;
        return;
    }

    const llama_model * model = llama_get_model(ctx);

    const llama_mtp_hnorm_type mode_file = hnorm_auto(params_dft, model);
    const bool stream = (mode == LLAMA_MTP_HNORM_TYPE_AUTO ? mode_file : mode) == LLAMA_MTP_HNORM_TYPE_STREAM;
    const std::string name = mode == LLAMA_MTP_HNORM_TYPE_AUTO ? std::string("hnorm auto (") + (stream ? "stream" : "global") + " from the model)" :
                             std::string(stream ? "hnorm stream" : "hnorm global") + " (the model file says " +
                                 (mode_file == LLAMA_MTP_HNORM_TYPE_STREAM ? "stream" : "global") + ")";
    const auto what = [&name](const char * s) { return name + ": " + s; };
    const int n_embd_out = llama_model_n_embd_out(model);
    const int n_embd     = llama_model_n_embd(model);
    const int n_stream   = n_embd > 0 && n_embd_out % n_embd == 0 ? n_embd_out / n_embd : 1;
    const int n_per      = n_embd_out / n_stream;

    const int n_rows = 3;
    std::vector<float> h((size_t) n_rows * n_embd_out);
    for (int t = 0; t < 2; t++) {
        for (int i = 0; i < n_embd_out; i++) {
            const int s = i / n_per;
            const float scale = (float) (1 << (t == 0 ? s : n_stream - 1 - s)) * (t == 1 ? 4.0f : 1.0f);
            const float sign  = ((i * 7 + t) % 3) == 0 ? -1.0f : 1.0f;
            h[(size_t) t * n_embd_out + i] = sign * scale * (0.5f + (float) ((i * 37 + t * 11) % 23) / 23.0f);
        }
    }
    for (int i = 0; i < n_embd_out; i++) {
        h[(size_t) 2 * n_embd_out + i] = 2e-4f * h[i];
    }
    const double eps = model_rms_eps(model);

    // one output per sequence, as in the draft context of the server
    common_batch batch(ctx);
    for (int t = 0; t < n_rows; t++) {
        const int32_t idx = batch.add((llama_token) (tok_lo(n_vocab) + 97 * t % tok_span(n_vocab)), t, SEQ, t + 1 == n_rows);
        batch.set_embd_state(idx, { h.data() + (size_t) t * n_embd_out, 1, (size_t) n_embd_out });
    }
    const bool ok = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0;
    check(ok, what("the MTP decode of three rows").c_str());

    if (ok && cap.n_hit == 0) {
        printf("note: %s: the MTP graph has no tensor mtp_hnorm, the case is skipped\n", name.c_str());
    } else if (ok) {
        check(cap.data.size() == h.size(), what("mtp_hnorm has one row of n_embd_out per token").c_str());
    }
    if (ok && cap.n_hit > 0 && cap.data.size() == h.size()) {
        // rms[t][0]: the whole row t, rms[t][1 + s]: stream s of row t, both sqrt(mean square + eps)
        std::vector<std::vector<double>> rms(n_rows, std::vector<double>(1 + n_stream, 0.0));
        for (int t = 0; t < n_rows; t++) {
            for (int i = 0; i < n_embd_out; i++) {
                const double x = h[(size_t) t * n_embd_out + i];
                rms[t][0]            += x*x / n_embd_out;
                rms[t][1 + i/n_per]  += x*x / n_per;
            }
            for (double & r : rms[t]) {
                r = std::sqrt(r + eps);
            }
        }
        // largest relative difference of w_i between row t and row 0, with the rms of the row (r) or of the stream (s)
        std::vector<double> max_rel_row(n_rows, 0.0);
        std::vector<double> max_rel_stream(n_rows, 0.0);
        for (int i = 0; i < n_embd_out; i++) {
            const double q0 = cap.data[i] / h[i];
            const double r0 = q0 * rms[0][0];
            const double s0 = q0 * rms[0][1 + i/n_per];
            for (int t = 1; t < n_rows; t++) {
                const double qt = cap.data[(size_t) t * n_embd_out + i] / h[(size_t) t * n_embd_out + i];
                const double rt = qt * rms[t][0];
                const double st = qt * rms[t][1 + i/n_per];
                max_rel_row[t]    = std::max(max_rel_row[t],    std::fabs(r0 - rt) / (std::fabs(r0) + std::fabs(rt) + 1e-6));
                max_rel_stream[t] = std::max(max_rel_stream[t], std::fabs(s0 - st) / (std::fabs(s0) + std::fabs(st) + 1e-6));
            }
        }
        printf("%s: %d stream(s) of %d, eps %g, rms of the rows %.4g %.4g %.4g, max relative difference of the w_i against row 0: "
               "with the rms of the row: row 1 %.3g, row 2 %.3g; of the stream: row 1 %.3g, row 2 %.3g\n",
                name.c_str(), n_stream, n_per, eps, rms[0][0], rms[1][0], rms[2][0],
                max_rel_row[1], max_rel_row[2], max_rel_stream[1], max_rel_stream[2]);
        const auto & max_rel   = stream ? max_rel_stream : max_rel_row;
        const auto & max_other = stream ? max_rel_row    : max_rel_stream;
        check(max_rel[1] < 1e-3, what(stream ? "one RMS norm per stream of the h row (row 1: other stream sizes, 4 times larger)" :
                                               "one RMS norm over the whole h row (row 1: other stream sizes, 4 times larger)").c_str());
        check(max_rel[2] < 1e-3, what("the eps of the norm (row 2: mean square about 1e-6)").c_str());
        if (n_stream > 1) {
            check(max_other[1] > 1e-2, what(stream ? "not one RMS norm over the whole h row" : "not one RMS norm per stream").c_str());
        }
    }
}

// a target context and its MTP draft context, made as run() makes them while the environment variable env is val (a context reads it
// when it is made)
struct ctx_pair {
    llama_context_ptr                  tgt;
    common_speculative_init_result_ptr spec_init;

    llama_context * dft() const { return spec_init ? spec_init->context() : nullptr; }
};

static ctx_pair make_pair(const common_params & params, llama_model * model, const char * env, const char * val) {
    setenv(env, val, 1);
    ctx_pair res;
    res.tgt.reset(llama_init_from_model(model, common_context_params_to_llama(params)));
    if (res.tgt) {
        common_params params_dft = common_base_params_to_speculative(params);
        res.spec_init = common_speculative_init_from_params(params_dft, model, res.tgt.get());
    }
    unsetenv(env);
    return res;
}

// the lines of the fault hook of a context (LLAMA_GRAPH_CACHE_FAIL) are counted, the others go to the logger of before
struct fail_count {
    int n_cached[3] = { 0, 0, 0 }; // allocations of cached graphs: allocated, failed (not allocated), failed (split otherwise)
    int n_smpl      = 0;           // failed allocations of the cached graph that the samplers point into
    int n_new       = 0;           // allocations of new graphs

    ggml_log_callback log_cb = nullptr;
    void *            log_ud = nullptr;
};

static void fail_log_cb(ggml_log_level level, const char * text, void * user_data) {
    auto * fc = (fail_count *) user_data;
    if (const char * p = strstr(text, "LLAMA_GRAPH_CACHE_FAIL: ")) {
        if (strstr(p, ": cached graph ") != nullptr) {
            const int k = strstr(p, "fails, not allocated") ? 1 : strstr(p, "fails, allocated, splits otherwise") ? 2 : 0;
            fc->n_cached[k]++;
            fc->n_smpl += k != 0 && strstr(p, " (samplers)") != nullptr;
        } else {
            fc->n_new++;
        }
        return;
    }
    fc->log_cb(level, text, fc->log_ud);
}

// steps and smpl in a new pair made while env is val
static void run_steps_smpl(common_params & params, llama_model * model, int n_vocab, const char * env, const char * val,
        std::vector<uint8_t> & rec_steps, std::vector<uint8_t> & rec_smpl, bool & smpl_ok) {
    ctx_pair pair = make_pair(params, model, env, val);
    rec_steps.clear();
    rec_smpl.clear();
    smpl_ok = false;
    if (!pair.tgt || pair.dft() == nullptr) {
        printf("FAIL: fail: a target and draft context with %s=%s\n", env, val);
        n_fail++;
        return;
    }
    common_params params_pair = params;
    params_pair.speculative.draft.ctx_tgt = pair.tgt.get();
    params_pair.speculative.draft.ctx_dft = pair.dft();

    int n_reused = 0;
    rec_steps = run_steps(params_pair, pair.tgt.get(), pair.dft(), n_vocab, n_reused);

    llama_set_embeddings_nextn(pair.dft(), true, true);
    smpl_ok = run_smpl(pair.dft(), n_vocab, llama_model_n_embd_out(model), false, rec_smpl, n_reused, true);
}

// which parts of two fingerprints differ (n_dft, n_spec: the sizes of the first two parts, see mtp_run::fingerprint)
static std::string fingerprint_diff(const std::vector<uint8_t> & a, const std::vector<uint8_t> & b, size_t n_dft, size_t n_spec) {
    if (a.size() != b.size() || n_dft + n_spec > a.size()) {
        return "sizes " + std::to_string(a.size()) + " and " + std::to_string(b.size());
    }
    const size_t beg[3] = { 0, n_dft, n_dft + n_spec };
    const size_t end[3] = { n_dft, n_dft + n_spec, a.size() };
    const char * name[3] = { "draft context state", "speculative state", "draft tokens" };
    std::string res;
    for (int k = 0; k < 3; ++k) {
        size_t n = 0;
        size_t first = end[k];
        for (size_t i = beg[k]; i < end[k]; ++i) {
            if (a[i] != b[i]) {
                first = std::min(first, i);
                n++;
            }
        }
        res += std::string(res.empty() ? "" : ", ") + name[k] + ": " + std::to_string(n) + " of " + std::to_string(end[k] - beg[k]) +
            " bytes differ" + (n > 0 ? " (first at " + std::to_string(first - beg[k]) + ")" : "");
    }
    return res;
}

static llama_tokens concat(const llama_tokens & a, const llama_tokens & b) {
    llama_tokens res = a;
    res.insert(res.end(), b.begin(), b.end());
    return res;
}

static void run(common_params & params, bool only_rollback) {
    auto llama_init = common_init_from_params(params);
    llama_model   * model   = llama_init->model();
    llama_context * ctx_tgt = llama_init->context();
    if (model == nullptr || ctx_tgt == nullptr) {
        LOG_ERR("failed to load the model\n");
        n_fail++;
        return;
    }

    common_params params_dft = common_base_params_to_speculative(params);
    auto spec_init = common_speculative_init_from_params(params_dft, model, ctx_tgt);
    llama_context * ctx_dft = spec_init->context();
    if (ctx_dft == nullptr) {
        LOG_ERR("the model has no MTP head\n");
        n_fail++;
        return;
    }
    params.speculative.draft.ctx_tgt = ctx_tgt;
    params.speculative.draft.ctx_dft = ctx_dft;

    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));

    if (only_rollback) {
        run_rollback(params, ctx_tgt, ctx_dft, n_vocab);
        return;
    }

    const llama_tokens A = make_tokens(40, 1, n_vocab);
    const llama_tokens B = make_tokens(24, 2, n_vocab);
    const llama_tokens P = make_tokens(32, 3, n_vocab);
    const llama_tokens Q = make_tokens(48, 4, n_vocab);
    const llama_tokens S = make_tokens(8,  5, n_vocab);
    const llama_token  id_last = tok_lo(n_vocab) + 277 % tok_span(n_vocab); // 777 for a vocabulary of 1000 or more

    // pos0
    std::vector<uint8_t> fp_new;
    {
        mtp_run r(params, model, ctx_tgt, ctx_dft);
        check(r.eval(B, 0), "pos0: B in a new speculative context");
        fp_new = r.fingerprint(B, id_last);
    }
    {
        mtp_run r(params, model, ctx_tgt, ctx_dft);
        check(r.eval(A, 0), "pos0: A");
        r.clear();
        check(r.eval(B, 0), "pos0: B after A");
        check(r.fingerprint(B, id_last) == fp_new, "pos0: B after A gives the draft state of B in a new speculative context");
    }
    {
        // B in two batches: the second one starts at position 10 and takes the last row of the first one
        const llama_tokens B0(B.begin(), B.begin() + 10);
        const llama_tokens B1(B.begin() + 10, B.end());

        std::vector<uint8_t> fp_two;
        std::vector<uint8_t> fp_two_reset;
        {
            mtp_run r(params, model, ctx_tgt, ctx_dft);
            check(r.eval(A, 0), "pos0: A");
            r.clear();
            check(r.eval(B0, 0) && r.eval(B1, 10), "pos0: B in two batches after A");
            fp_two = r.fingerprint(B, id_last);
        }
        {
            mtp_run r(params, model, ctx_tgt, ctx_dft);
            check(r.eval(B0, 0), "pos0: first batch of B");
            common_speculative_reset(r.spec, SEQ);
            check(r.eval(B1, 10), "pos0: second batch of B after a reset");
            fp_two_reset = r.fingerprint(B, id_last);
        }
        check(fp_two != fp_two_reset, "pos0: the batch at position 10 uses the row of the batch before it");
    }

    // reset
    {
        mtp_run r(params, model, ctx_tgt, ctx_dft);
        check(r.eval(A, 0), "reset: A");

        std::vector<uint8_t> data;
        check(common_speculative_get_state(r.spec, SEQ, data) && !data.empty(), "reset: MTP has a speculative state");
        bool any = false;
        for (uint8_t b : data) {
            any = any || b != 0;
        }
        check(any, "reset: the state after A is not zero");

        common_speculative_reset(r.spec, SEQ);
        check(common_speculative_get_state(r.spec, SEQ, data) && !data.empty(), "reset: state after the reset");
        bool zero = true;
        for (uint8_t b : data) {
            zero = zero && b == 0;
        }
        check(zero, "reset: the state after the reset is zero");
    }

    // pcache: P stays in the sequence (stay), or goes to the prompt cache and comes back after Q (load)
    std::vector<uint8_t> fp_stay;
    {
        mtp_run r(params, model, ctx_tgt, ctx_dft);
        check(r.eval(P, 0), "pcache: P");
        check(r.eval(S, (llama_pos) P.size()), "pcache: S after P in the sequence");
        fp_stay = r.fingerprint(concat(P, S), id_last);
    }
    {
        mtp_run r(params, model, ctx_tgt, ctx_dft);
        check(r.eval(P, 0), "pcache: P");

        server_prompt_cache cache(64, 0);
        server_prompt prompt;
        prompt.tokens = server_tokens(P, false);
        check(cache.save(prompt, ctx_tgt, ctx_dft, r.spec, SEQ) != nullptr, "pcache: P saved to the prompt cache");
        check(cache.states.size() == 1 && !cache.states.front().data.spec.empty(), "pcache: the entry holds the speculative state");
        check(cache.states.front().size() == cache.states.front().data.main.size() + cache.states.front().data.drft.size() + cache.states.front().data.spec.size(),
                "pcache: the size of the entry counts the speculative state");

        r.clear();
        common_speculative_reset(r.spec, SEQ);
        check(r.eval(Q, 0), "pcache: Q");

        server_prompt loaded;
        check(cache.load_state(cache.states.front(), true, loaded, ctx_tgt, ctx_dft, r.spec, SEQ), "pcache: P loaded from the prompt cache");
        check(loaded.tokens.size() == P.size(), "pcache: the loaded prompt is P");

        check(r.eval(S, (llama_pos) P.size()), "pcache: S after the loaded P");
        const auto fp_load = r.fingerprint(concat(P, S), id_last);
        check(fp_load == fp_stay, "pcache: S after the loaded P gives the draft state of S after P in the sequence");
        if (fp_load != fp_stay) {
            printf("note: pcache: %s\n", fingerprint_diff(fp_stay, fp_load, r.fp_n_dft, r.fp_n_spec).c_str());
        }
    }

    // steps
    {
        int n_reused = 0;
        const auto rec = run_steps(params, ctx_tgt, ctx_dft, n_vocab, n_reused);
        check(!rec.empty(), "steps: the steps gave results");

        // the draft context runs a catch-up and 3 drafts per step
        printf("steps: the draft context reused %d graphs in 4 steps\n", n_reused);

        printf("HASH steps %016" PRIx64 " (%zu bytes)\n", fnv1a(rec), rec.size());
    }

    // group
    run_guard(params);
    run_group(params, ctx_tgt, ctx_dft, n_vocab);

    // rollback
    run_rollback(params, ctx_tgt, ctx_dft, n_vocab);

    // smpl
    bool smpl_repeats = false; // the reference of smpl gave the same tokens twice
    {
        const int n_embd = llama_model_n_embd_out(model);

        // the masked rows of the MTP drafts, as common_speculative_init() sets them
        llama_set_embeddings_nextn(ctx_dft, true, true);

        int n_reused_run  = 0;
        int n_reused_ref  = 0;
        int n_reused_ref2 = 0;
        std::vector<uint8_t> rec_run;
        std::vector<uint8_t> rec_ref;
        std::vector<uint8_t> rec_ref2;
        if (!run_smpl(ctx_dft, n_vocab, n_embd, false, rec_run,  n_reused_run) ||
            !run_smpl(ctx_dft, n_vocab, n_embd, true,  rec_ref,  n_reused_ref) ||
            !run_smpl(ctx_dft, n_vocab, n_embd, true,  rec_ref2, n_reused_ref2)) {
            printf("note: smpl: the draft context does not take the sampler chain on the backend, the case is skipped\n");
        } else if (rec_ref != rec_ref2) {
            // nothing to compare with when the reference itself does not repeat
            printf("note: smpl: two runs that build every graph again sample other tokens, the case is skipped\n");
        } else {
            smpl_repeats = true;
            check(!rec_run.empty() && rec_run == rec_ref, "smpl: the decodes sample the same tokens as with every graph built again");
            check(n_reused_ref == 0, "smpl: the reference reused no graph");

            printf("smpl: the draft context reused %d of 12 graphs\n", n_reused_run);
            printf("HASH smpl %016" PRIx64 " (%zu bytes)\n", fnv1a(rec_run), rec_run.size());
        }
    }

    // fail
    {
        std::vector<uint8_t> steps_off;
        std::vector<uint8_t> steps_fail;
        std::vector<uint8_t> smpl_off;
        std::vector<uint8_t> smpl_fail;
        bool smpl_ok_off  = false;
        bool smpl_ok_fail = false;

        fail_count fc;
        llama_log_get(&fc.log_cb, &fc.log_ud);
        llama_log_set(fail_log_cb, &fc);
        run_steps_smpl(params, model, n_vocab, "LLAMA_GRAPH_CACHE", "0", steps_off, smpl_off, smpl_ok_off);
        run_steps_smpl(params, model, n_vocab, "LLAMA_GRAPH_CACHE_FAIL", "2", steps_fail, smpl_fail, smpl_ok_fail);
        llama_log_set(fc.log_cb, fc.log_ud);

        // the hook works only where the cache is on (host.graph_cache) and a context keeps graphs (n_rs_seq > 0); where it works it
        // logs the allocation of each new graph, so no such line means no context of the pair keeps graphs
        const bool cache_on = ggml_kperf_on(GGML_KPERF_HOST_GRAPH_CACHE);
        const bool hook_on  = cache_on && fc.n_new > 0;
        printf("fail: allocations of cached graphs: %d allocated, %d failed (not allocated), %d failed (split otherwise), %d failed of the graph of the samplers; %d new graphs\n",
                fc.n_cached[0], fc.n_cached[1], fc.n_cached[2], fc.n_smpl, fc.n_new);
        if (hook_on) {
            check(fc.n_cached[1] > 0 && fc.n_cached[2] > 0, "fail: allocations of cached graphs failed, not allocated and split otherwise");
        } else if (cache_on) {
            printf("note: fail: the hook logged no allocation (no context of the pair keeps graphs: n_rs_seq 0?), no allocation can fail\n");
        } else {
            printf("note: fail: host.graph_cache is off, no allocation can fail\n");
        }
        check(!steps_off.empty() && steps_fail == steps_off, "fail: the steps give the logits, drafts and states of the cache off");
        if (!smpl_ok_off || !smpl_ok_fail || !smpl_repeats) {
            printf("note: fail: the draft context does not take the sampler chain on the backend, or smpl does not repeat: smpl is not compared\n");
        } else {
            check(!smpl_off.empty() && smpl_fail == smpl_off, "fail: smpl (a store-only batch before each decode) samples the tokens of the cache off");
            if (hook_on) {
                check(fc.n_smpl > 0, "fail: allocations of the cached graph that the samplers point into failed");
            }
        }
    }

    // hnorm
    run_hnorm(params, model, ctx_tgt, n_vocab, LLAMA_MTP_HNORM_TYPE_AUTO);
    run_hnorm(params, model, ctx_tgt, n_vocab, LLAMA_MTP_HNORM_TYPE_GLOBAL);
    run_hnorm(params, model, ctx_tgt, n_vocab, LLAMA_MTP_HNORM_TYPE_STREAM);
}

int main(int argc, char ** argv) {
    // whole lines: a check line is not split by the log lines on stderr when both go to one file
    setvbuf(stdout, nullptr, _IOLBF, 0);

    common_params params;

    common_init();

    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_SPECULATIVE)) {
        return 1;
    }

    // two sequences of 1024 cells for the steps, the other cases use the first one
    params.n_ctx       = 2048;
    params.n_batch     = 256;
    params.n_ubatch    = 256;
    params.n_parallel  = 2;
    params.speculative.types = { COMMON_SPECULATIVE_TYPE_DRAFT_MTP };
    params.speculative.draft.n_max = 3;
    params.speculative.draft.p_min = 0.0f;
    params.sampling.backend_sampling = false;

    const auto output_limits = common_speculative_get_output_limits(params.n_batch, params.n_parallel, common_speculative_n_max(&params.speculative));
    params.n_outputs_max         = output_limits.total;
    params.n_outputs_max_per_seq = output_limits.per_seq;

    // LLAMA_TEST_MTP_CASES: unset or empty runs every case, rollback only the rollback case (a CPU run of a large model)
    const char * cases = getenv("LLAMA_TEST_MTP_CASES");
    const bool only_rollback = cases != nullptr && strcmp(cases, "rollback") == 0;
    if (cases != nullptr && cases[0] != '\0' && !only_rollback) {
        LOG_ERR("LLAMA_TEST_MTP_CASES=%s: unknown value, the only one is rollback\n", cases);
        return 2;
    }

    llama_backend_init();

    run(params, only_rollback);

    llama_backend_free();

    printf("test-speculative-mtp: %d checks, %d failed\n", n_checks, n_fail);
    printf("%s\n", n_fail == 0 ? "ALL OK" : "FAILED");
    return n_fail == 0 ? 0 : 1;
}
