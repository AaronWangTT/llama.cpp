// State of the MTP draft (draft-mtp) of a sequence when the memory of the sequence starts again, or is saved and loaded back.
//
//   test-speculative-mtp -m MODEL     MODEL: a model with an MTP head (for example qwen35moe with a nextn layer)
//
// The draft state of a sequence is the draft context state of the sequence, the speculative state (common_speculative_get_state) and one draft.
//   pos0:   a prompt at position 0 gives the same draft state after another prompt in the same sequence as in a new speculative context
//   reset:  common_speculative_reset() clears the speculative state of the sequence
//   pcache: a prompt saved to the server prompt cache and loaded back after another prompt gives the same draft state as the prompt that stayed
#include "arg.h"
#include "common.h"
#include "llama.h"
#include "log.h"
#include "speculative.h"

#include "server-slot-sched.h"

#include <cstdio>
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

static llama_tokens make_tokens(int n, int seed, int n_vocab) {
    llama_tokens res(n);
    for (int i = 0; i < n; i++) {
        res[i] = (llama_token) ((1000 + (int64_t) seed * 7919 + (int64_t) i * 104729) % (n_vocab - 1000) + 500);
    }
    return res;
}

struct mtp_run {
    common_params & params;
    llama_model   * model;
    llama_context * ctx_tgt;
    llama_context * ctx_dft;

    common_speculative * spec = nullptr;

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
    const llama_token  id_last = 777;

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
        check(r.fingerprint(concat(P, S), id_last) == fp_stay, "pcache: S after the loaded P gives the draft state of S after P in the sequence");
    }

}

int main(int argc, char ** argv) {
    common_params params;

    common_init();

    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_SPECULATIVE)) {
        return 1;
    }

    params.n_ctx       = 1024;
    params.n_batch     = 256;
    params.n_ubatch    = 256;
    params.n_parallel  = 1;
    params.speculative.types = { COMMON_SPECULATIVE_TYPE_DRAFT_MTP };
    params.speculative.draft.n_max = 3;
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
