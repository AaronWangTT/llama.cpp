// Context checkpoints and the slot state of the server, on a generated recurrent model in a server context of this process (CPU).
//
//   test-server-ckpt -m MODEL [--mtp-model MTP_MODEL]     MODEL: a recurrent model (qwen35moe, qwen4exp); MTP_MODEL: the same with an
//                                                         MTP head, for "stop" (a model with an MTP head does not load without it)
//
//   stop:       MTP drafts that are all accepted (synthetic acceptance) and a stop string inside them: the state keeps the tokens
//               before the stop token only, and the next prompt that continues the output is a pure append
#include "arg.h"
#include "common.h"
#include "llama.h"
#include "log.h"

#include "server-context.h"
#include "server-schema.h"
#include "server-task.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

static int n_fail = 0;

static void check(bool ok, const char * what) {
    printf("%s: %s\n", ok ? "OK  " : "FAIL", what);
    if (!ok) {
        n_fail++;
    }
}

// token ids away from the control tokens at both ends of the small vocabulary of a generated test model
static llama_tokens make_tokens(int n, int seed, int n_vocab) {
    const int lo   = std::min(20, n_vocab / 4);
    const int span = n_vocab - 2*lo;

    llama_tokens res(n);
    for (int i = 0; i < n; i++) {
        res[i] = (llama_token) ((1000 + (int64_t) seed * 7919 + (int64_t) i * 104729) % span + lo);
    }
    return res;
}

static llama_tokens cat(std::initializer_list<llama_tokens> parts) {
    llama_tokens res;
    for (const auto & p : parts) {
        res.insert(res.end(), p.begin(), p.end());
    }
    return res;
}

struct test_server {
    server_context ctx;
    std::thread    loop;

    const llama_vocab * vocab = nullptr;

    common_params params;

    std::vector<llama_logit_bias> logit_bias_eog;

    bool start(const common_params & params_in) {
        params = params_in;
        if (!ctx.load_model(params)) {
            return false;
        }
        vocab          = llama_model_get_vocab(llama_get_model(ctx.get_llama_context()));
        logit_bias_eog = ctx.get_meta().logit_bias_eog;
        loop = std::thread([this]() { ctx.start_loop(); });
        return true;
    }

    void stop() {
        if (loop.joinable()) {
            ctx.terminate();
            loop.join();
        }
    }

    ~test_server() {
        stop();
    }

    struct result {
        bool         ok        = false;
        int32_t      n_cache   = -1; // prompt tokens taken from the state of the slot
        int32_t      n_state   = -1; // tokens in the state of the slot at the end
        llama_tokens tokens;
        stop_type    stop      = STOP_TYPE_NONE;
    };

    // one completion request; spans: the message spans of the prompt (as the chat template would give them)
    result complete(const llama_tokens & prompt, const common_chat_msg_spans & spans, const json & data) {
        server_task task(SERVER_TASK_TYPE_COMPLETION);

        auto rd = ctx.get_response_reader();

        task.id     = rd.get_new_id();
        task.tokens = server_tokens(prompt, false);
        task.params = server_schema::eval_llama_cmpl_schema(vocab, params, logit_bias_eog, data);
        task.params.message_spans = spans;

        rd.post_task(std::move(task));

        result res;

        auto out = rd.next([]() { return false; });
        if (!out || out->is_error()) {
            printf("request failed: %s\n", out ? out->to_json().dump().c_str() : "no result");
            return res;
        }

        auto * fin = dynamic_cast<server_task_result_cmpl_final *>(out.get());
        if (!fin) {
            printf("request failed: not a final result\n");
            return res;
        }

        res.ok      = true;
        res.n_cache = fin->n_prompt_tokens_cache;
        res.n_state = fin->n_tokens_cached;
        res.tokens  = fin->tokens;
        res.stop    = fin->stop;

        return res;
    }
};

static common_chat_msg_spans make_spans(std::initializer_list<std::pair<common_chat_role, size_t>> starts, size_t n_tokens) {
    common_chat_msg_spans res;
    std::vector<std::pair<common_chat_role, size_t>> v(starts);
    for (size_t i = 0; i < v.size(); i++) {
        const size_t end = i + 1 < v.size() ? v[i + 1].second : n_tokens;
        res.add(v[i].first, v[i].second, end - v[i].second);
    }
    return res;
}

// stop: MTP n-max 3, all drafts accepted, a stop string that ends at the third generated token (inside the first draft)
static void run_stop(const common_params & params_base, const std::string & mtp_model) {
    common_params params = params_base;
    params.model.path                  = mtp_model;
    params.n_parallel                  = 1;
    params.n_ctx                       = 256;
    params.n_batch                     = 64;
    params.n_ubatch                    = 64;
    params.n_ctx_checkpoints           = 8;
    params.cache_ram_mib               = 0;
    params.speculative.types           = { COMMON_SPECULATIVE_TYPE_DRAFT_MTP };
    params.speculative.draft.n_max     = 3;
    params.speculative.draft.n_min     = 0;
    params.speculative.draft.p_min     = 0.0f;
    params.speculative.synth_rates     = { 1.0, 1.0, 1.0 };

    test_server srv;
    if (!srv.start(params)) {
        check(false, "stop: the server context loads the model with its MTP head");
        return;
    }

    const int n_vocab = llama_vocab_n_tokens(srv.vocab);

    const llama_tokens prompt = make_tokens(40, 7, n_vocab);
    const auto spans = make_spans({ { COMMON_CHAT_ROLE_USER, 0 } }, prompt.size());

    const json data = { { "n_predict", 13 }, { "temperature", 0.0 }, { "cache_prompt", false }, { "return_tokens", true } };

    const auto ref = srv.complete(prompt, spans, data);
    check(ref.ok && ref.tokens.size() == 13, "stop: 13 tokens without a stop string");
    if (!ref.ok || ref.tokens.size() != 13) {
        return;
    }
    // the state keeps all output tokens but the last one
    check(ref.n_state == (int32_t) prompt.size() + 12, "stop: the state after n_predict holds the prompt and 12 tokens");

    // the text of the first three tokens: no shorter output contains it, so the stop is at the third token; the first draft step
    // gives the tokens 1 to 4, so the state held 4 tokens there before
    const int k = 2;
    std::string word;
    for (int i = 0; i <= k; i++) {
        word += common_token_to_piece(srv.vocab, ref.tokens[i], true);
    }

    json data_stop = data;
    data_stop["stop"] = json::array({ word });

    const auto r = srv.complete(prompt, spans, data_stop);
    check(r.ok && r.stop == STOP_TYPE_WORD, "stop: the stop string ends the output");
    check(r.ok && r.tokens == llama_tokens(ref.tokens.begin(), ref.tokens.begin() + k + 1), "stop: the output tokens up to the stop token");

    std::string what = string_format("stop: the state holds the prompt and the %d tokens before the stop token (%d tokens, got %d)", k,
            (int) prompt.size() + k, r.n_state);
    check(r.ok && r.n_state == (int32_t) prompt.size() + k, what.c_str());

    // the next prompt continues the output before the stop token: a pure append, no checkpoint is needed
    {
        const llama_tokens next = cat({ prompt, llama_tokens(ref.tokens.begin(), ref.tokens.begin() + k), make_tokens(8, 8, n_vocab) });
        const json data_next = { { "n_predict", 1 }, { "temperature", 0.0 }, { "cache_prompt", true } };

        const auto rn = srv.complete(next, make_spans({ { COMMON_CHAT_ROLE_USER, 0 } }, next.size()), data_next);
        what = string_format("stop: the next prompt takes the whole state (%d tokens, got %d)", (int) prompt.size() + k, rn.n_cache);
        check(rn.ok && rn.n_cache == (int32_t) prompt.size() + k, what.c_str());
    }

    srv.stop();
}

int main(int argc, char ** argv) {
    common_params params;

    std::string mtp_model;
    std::vector<char *> args;
    for (int i = 0; i < argc; i++) {
        if (strcmp(argv[i], "--mtp-model") == 0 && i + 1 < argc) {
            mtp_model = argv[++i];
        } else {
            args.push_back(argv[i]);
        }
    }

    common_init();

    if (!common_params_parse((int) args.size(), args.data(), params, LLAMA_EXAMPLE_SERVER)) {
        return 1;
    }

    params.warmup = false;

    llama_backend_init();

    if (!mtp_model.empty()) {
        run_stop(params, mtp_model);
    }

    llama_backend_free();

    printf("%s\n", n_fail == 0 ? "ALL OK" : "FAILED");
    return n_fail == 0 ? 0 : 1;
}
