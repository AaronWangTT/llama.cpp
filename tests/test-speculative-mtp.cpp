// State of the MTP draft (draft-mtp) of a sequence when the memory of the sequence starts again, or is saved and loaded back.
//
//   test-speculative-mtp -m MODEL     MODEL: a model with an MTP head (for example qwen35moe with a nextn layer)
//
// The draft state of a sequence is the draft context state of the sequence, the speculative state (common_speculative_get_state) and one draft.
//   pos0:   a prompt at position 0 gives the same draft state after another prompt in the same sequence as in a new speculative context
//   reset:  common_speculative_reset() clears the speculative state of the sequence
//   pcache: a prompt saved to the server prompt cache and loaded back after another prompt gives the same draft state as the prompt that stayed
//   steps:  generation steps of two sequences as the server runs them (draft, one target batch of both, catch-up, acceptance, rollback), with a failed decode, an erased sequence and a restored state between steps
//   smpl:   a draft context with a sampler chain that keeps an input tensor of its graph (dist) samples the same tokens as with every graph built again
//   hnorm:  the MTP head norms its h input (a row of n_embd_out, hc models carry several streams of n_embd in it) as one vector, not
//           one stream at a time: with the weight w, hnorm(h)_i * sqrt(mean(h^2) + eps) / h_i = w_i for every row h (the tensor
//           "mtp_hnorm"; rows with other stream sizes, 4 times larger, and with a mean square near eps);
//           with --spec-mtp-hnorm stream one stream at a time: the mean over the stream of h_i instead; with auto (the default) the
//           mode of the key <arch>.nextn_hnorm_per_stream of the model file (or --override-kv), global without it; global and stream win over the key
// The lines "HASH steps" and "HASH smpl" are for a comparison of two runs, for example of two builds.
#include "arg.h"
#include "common.h"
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

static int n_fail = 0;

static void check(bool ok, const char * what) {
    printf("%s: %s\n", ok ? "OK  " : "FAIL", what);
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

    llama_token argmax(int32_t i_batch) {
        const float * logits = llama_get_logits_ith(ctx_tgt, i_batch);
        record(logits, (size_t) n_vocab * sizeof(float));
        int best = 0;
        for (int i = 1; i < n_vocab; i++) {
            if (logits[i] > logits[best]) {
                best = i;
            }
        }
        return (llama_token) best;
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

// decodes of the draft context with a chain [temp, dist] on the backend, 1 token or more tokens than sequences, the last one with an output
// the dist sampler keeps the input tensor of the graph that was built last with it, a decode that runs a graph again must give its random number to that graph
// no top_k in the chain: the top-k of a device gives its candidates in any order, and the token of dist depends on that order
// rebuild: a new reserve before every decode, every graph is built again (the reference)
// returns false when the context does not take the chain
static bool run_smpl(llama_context * ctx_dft, int n_vocab, int n_embd, bool rebuild, std::vector<uint8_t> & rec, int & n_reused) {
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

static void run(common_params & params) {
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

    // smpl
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
            check(!rec_run.empty() && rec_run == rec_ref, "smpl: the decodes sample the same tokens as with every graph built again");
            check(n_reused_ref == 0, "smpl: the reference reused no graph");

            printf("smpl: the draft context reused %d of 12 graphs\n", n_reused_run);
            printf("HASH smpl %016" PRIx64 " (%zu bytes)\n", fnv1a(rec_run), rec_run.size());
        }
    }

    // hnorm
    run_hnorm(params, model, ctx_tgt, n_vocab, LLAMA_MTP_HNORM_TYPE_AUTO);
    run_hnorm(params, model, ctx_tgt, n_vocab, LLAMA_MTP_HNORM_TYPE_GLOBAL);
    run_hnorm(params, model, ctx_tgt, n_vocab, LLAMA_MTP_HNORM_TYPE_STREAM);
}

int main(int argc, char ** argv) {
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

    llama_backend_init();

    run(params);

    llama_backend_free();

    printf("%s\n", n_fail == 0 ? "ALL OK" : "FAILED");
    return n_fail == 0 ? 0 : 1;
}
