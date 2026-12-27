// Context checkpoints and the slot state of the server, on a generated recurrent model in a server context of this process (CPU).
//
//   test-server-ckpt -m MODEL [--mtp-model MTP_MODEL]     MODEL: a recurrent model (qwen35moe, qwen4exp); MTP_MODEL: the same with an
//                                                         MTP head, for "stop" (a model with an MTP head does not load without it)
//
//   system-end: a conversation [system message with the tools][developer message][user message], then a second one with the same
//               tools and another developer message: with --checkpoint-system-end it starts at the end of the system message, without
//               it the prompt is processed from 0; after the list of checkpoints is full, with --checkpoint-keep-system, a prompt
//               with another first user message still starts at the first user message, and a third conversation at the system end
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

        // the CPU only, also in a GPU build: no device for the layers, the ops or the draft
        params.devices                   = { nullptr };
        params.n_gpu_layers              = 0;
        params.no_op_offload             = true;
        params.fit_params                = false;
        params.speculative.draft.devices = { nullptr };
        params.speculative.draft.n_gpu_layers = 0;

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

// system-end: the tools (40 tokens), a developer message (16), a user message (12); turns of 16 tokens (the generated models have a
// context of 256 tokens)
static void run_system_end(const common_params & params_base, bool system_end) {
    const char * arm = system_end ? "on" : "off";

    common_params params = params_base;
    params.n_parallel             = 1;
    params.n_ctx                  = 256;
    params.n_batch                = 32;
    params.n_ubatch               = 16;
    params.n_ctx_checkpoints      = 8;
    params.checkpoint_min_step    = 8192;
    params.checkpoint_keep_system = true;
    params.checkpoint_system_end  = system_end;
    params.cache_ram_mib          = 0;
    params.speculative.types      = {};

    test_server srv;
    if (!srv.start(params)) {
        check(false, "system-end: the server context loads the model");
        return;
    }

    const int n_vocab = llama_vocab_n_tokens(srv.vocab);

    // S = 40 (the system message is at least n_ubatch long), U = 56; the end of the first prompt - (4 + n_ubatch) is 48, not S
    const int32_t S = 40;
    const int32_t U = 56;

    const llama_tokens tools = make_tokens(S, 1, n_vocab);
    auto developer = [&](int seed) {
        // the developer messages differ after 3 tokens
        llama_tokens res = make_tokens(U - S, 2, n_vocab);
        const llama_tokens tail = make_tokens(U - S - 3, 100 + seed, n_vocab);
        std::copy(tail.begin(), tail.end(), res.begin() + 3);
        return res;
    };
    auto user = [&](int seed) {
        return make_tokens(12, 200 + seed, n_vocab);
    };

    // [system][system][user] and appended [assistant][user] turns
    auto conversation = [&](int dev, int usr, int n_turns) {
        llama_tokens toks = cat({ tools, developer(dev), user(usr) });
        std::vector<std::pair<common_chat_role, size_t>> starts = {
            { COMMON_CHAT_ROLE_SYSTEM, 0 }, { COMMON_CHAT_ROLE_SYSTEM, (size_t) S }, { COMMON_CHAT_ROLE_USER, (size_t) U } };
        for (int t = 0; t < n_turns; t++) {
            starts.push_back({ COMMON_CHAT_ROLE_ASSISTANT, toks.size() });
            const llama_tokens asst = make_tokens(8, 300 + 10*usr + t, n_vocab);
            toks.insert(toks.end(), asst.begin(), asst.end());
            starts.push_back({ COMMON_CHAT_ROLE_USER, toks.size() });
            const llama_tokens next = make_tokens(8, 400 + 10*usr + t, n_vocab);
            toks.insert(toks.end(), next.begin(), next.end());
        }
        common_chat_msg_spans spans;
        for (size_t i = 0; i < starts.size(); i++) {
            const size_t end = i + 1 < starts.size() ? starts[i + 1].second : toks.size();
            spans.add(starts[i].first, starts[i].second, end - starts[i].second);
        }
        return std::make_pair(toks, spans);
    };

    const json data = { { "n_predict", 2 }, { "temperature", 0.0 }, { "cache_prompt", true } };

    std::string what;
    auto expect = [&](const char * name, const test_server::result & r, int32_t n_cache) {
        what = string_format("system-end %s: %s starts at %d (got %d)", arm, name, n_cache, r.n_cache);
        check(r.ok && r.n_cache == n_cache, what.c_str());
    };

    {
        const auto [toks, spans] = conversation(1, 1, 0);
        expect("the first conversation", srv.complete(toks, spans, data), 0);
    }
    {
        const auto [toks, spans] = conversation(2, 2, 0);
        expect("a second conversation with the same tools", srv.complete(toks, spans, data), system_end ? S : 0);
    }
    // its turns fill the list of checkpoints (two per turn: 4 + n_ubatch and 4 tokens before the end of the prompt)
    for (int t = 1; t <= 6; t++) {
        const auto [toks, spans] = conversation(2, 2, t);
        const auto r = srv.complete(toks, spans, data);
        what = string_format("system-end %s: turn %d of the second conversation", arm, t);
        check(r.ok && r.n_cache > U, what.c_str());
    }
    {
        // the checkpoint of the first user message stays: with --checkpoint-system-end it is kept as the one at the end of the system
        // message is, without it the one 4 + n_ubatch tokens before the end of the first prompt is the first one, and the next one is
        // not measured against it
        const auto [toks, spans] = conversation(2, 3, 0);
        expect("the second conversation with another first user message", srv.complete(toks, spans, data), U);
    }
    {
        const auto [toks, spans] = conversation(3, 4, 0);
        expect("a third conversation with the same tools", srv.complete(toks, spans, data), system_end ? S : 0);
    }

    srv.stop();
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

// Absolute cuts survive off-grid appends and ignore message positions and the ordinary minimum spacing.
static void run_stride(common_params params, bool tiered) {
    params.n_parallel             = 1;
    params.n_ctx                  = 256;
    params.n_batch                = 64;
    params.n_ubatch               = 16;
    params.n_ctx_checkpoints      = tiered ? 8 : 4;
    params.checkpoint_stride      = tiered ? 32 : 16;
    params.checkpoint_tail_stride = tiered ? 8 : 0;
    params.checkpoint_keep_system = true;
    params.checkpoint_min_step    = 2000;
    params.cache_ram_mib          = 0;
    params.speculative.types      = {};

    test_server srv;
    if (!srv.start(params)) {
        check(false, "stride: load recurrent model");
        return;
    }
    const int n_vocab = llama_vocab_n_tokens(srv.vocab);
    auto prompt = make_tokens(144, 41, n_vocab);
    auto request = [&](int n, int expected, int predict = 1) {
        const auto spans = make_spans({ { COMMON_CHAT_ROLE_SYSTEM, 0 }, { COMMON_CHAT_ROLE_USER, 23 } }, n);
        const json data = { { "n_predict", predict }, { "temperature", 0.0 }, { "cache_prompt", true },
                            { "ignore_eos", true }, { "return_tokens", true } };
        const auto r = srv.complete(llama_tokens(prompt.begin(), prompt.begin() + n), spans, data);
        check(r.ok && r.n_cache == expected,
                string_format("stride: prompt %d reuses %d tokens (got %d)", n, expected, r.n_cache).c_str());
        return r;
    };

    if (tiered) {
        request(96, 0); // saves 32, 64, 80, 88, 96
        prompt[72] = prompt[73];
        request(90, 64); // 72 is on the new grid, but not in the old state
        request(90, 88);
        const auto endpoint = request(120, 90, 2);
        check(endpoint.tokens.size() == 2, "stride: generation advanced past the aligned endpoint");
        if (!endpoint.tokens.empty() && endpoint.tokens[0] == prompt[120]) {
            prompt[120] = prompt[121];
        }
        request(121, 120);
        request(128, 121);
        request(128, 120);
        prompt[80] = prompt[81];
        request(85, 80); // an older fine point survived the move to a coarser grid
        return;
    }

    request(29, 0);
    const auto endpoint = request(64, 29, 2);
    // Diverge from the generated token. Only a post-decode endpoint can recover all 64 prompt rows.
    if (!endpoint.tokens.empty() && endpoint.tokens[0] == prompt[64]) {
        prompt[64] = prompt[65];
    }
    request(65, 64);
    request(80, 65);
    request(80, 64); // exact replay needs logits, not the endpoint
    prompt[48] = prompt[49];
    request(55, 48); // the preceding grid point survived the append and replay
    prompt[32] = prompt[33];
    request(37, 16); // 32 was evicted, 16 was protected, and the user boundary at 23 was not saved
    prompt[32] = prompt[34];
    request(38, 32); // the replacement branch recreated 32
    prompt[31] = prompt[32];
    request(39, 16); // old states beyond the common prefix cannot be reused
}

// Same cuts in both runs. Capacity is reached at 112, then the saves at 120 and 128 force two evictions.
static void run_retention(common_params params, bool keep_coarse) {
    params.n_parallel             = 1;
    params.n_ctx                  = 256;
    params.n_batch                = 64;
    params.n_ubatch               = 16;
    params.n_ctx_checkpoints      = 7;
    params.checkpoint_stride      = 32;
    params.checkpoint_tail_stride = 8;
    params.checkpoint_keep_system = true;
    params.checkpoint_keep_coarse = keep_coarse;
    params.cache_ram_mib          = 0;
    params.speculative.types      = {};

    test_server srv;
    if (!srv.start(params)) {
        check(false, "retention: load recurrent model");
        return;
    }
    auto prompt = make_tokens(128, 41, llama_vocab_n_tokens(srv.vocab));
    const json data = { { "n_predict", 1 }, { "temperature", 0.0 }, { "cache_prompt", true }, { "ignore_eos", true } };
    auto request = [&](int n, int expected) {
        const auto r = srv.complete(llama_tokens(prompt.begin(), prompt.begin() + n), {}, data);
        check(r.ok && r.n_cache == expected, string_format("retention: coarse %d, prompt %d reuses %d (got %d)",
                (int) keep_coarse, n, expected, r.n_cache).c_str());
    };
    request(96, 0);
    request(112, 96);
    request(128, 112);
    request(92, keep_coarse ? 64 : 88); // The second eviction trades a recent fine point for a coarse one.
    prompt[68] = prompt[69];
    request(75, keep_coarse ? 64 : 32); // FIFO dropped 64 and 80; keep-coarse dropped 80 and 88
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

    run_system_end(params, true);
    run_system_end(params, false);
    run_stride(params, false);
    run_stride(params, true);
    run_retention(params, false);
    run_retention(params, true);

    if (!mtp_model.empty()) {
        run_stop(params, mtp_model);
    }

    llama_backend_free();

    printf("%s\n", n_fail == 0 ? "ALL OK" : "FAILED");
    return n_fail == 0 ? 0 : 1;
}
