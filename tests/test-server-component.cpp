#include "testing.h"

#include "../tools/server/server-chat.h"
#include "../tools/server/server-common.h"
#include "../tools/server/server-decision.h"
#include "../tools/server/server-queue.h"
#include "../tools/server/server-schema.h"
#include "../tools/server/server-slot-sched.h"
#include "../tools/server/server-task.h"

#include "../src/llama-batch.h"
#include "../src/llama-vocab.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <iterator>
#include <map>
#include <mutex>
#include <random>
#include <regex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#ifndef _WIN32
#include <unistd.h>
#endif

// unit tests for server internal components, no model required
// NOTE: end-to-end tests live in tools/server/tests
// see skills/code-review/SKILL.md for more

//
// server_tokens (text only, has_mtmd = false)
//

static void test_server_tokens_basic(testing & t) {
    server_tokens st(llama_tokens{1, 2, 3}, false);
    t.assert_equal("size", (size_t) 3, st.size());
    t.assert_true("not empty", !st.empty());
    t.assert_equal("operator[]", 2, st[1]);

    st.push_back(4);
    t.assert_equal("push_back", (size_t) 4, st.size());
    t.assert_true("get_tokens", st.get_tokens() == llama_tokens({1, 2, 3, 4}));

    st.insert({5, 6});
    t.assert_true("insert appends", st.get_tokens() == llama_tokens({1, 2, 3, 4, 5, 6}));

    st.set_token(0, 9);
    t.assert_equal("set_token", 9, st[0]);

    bool thrown = false;
    try {
        st.push_back(LLAMA_TOKEN_NULL);
    } catch (const std::exception &) {
        thrown = true;
    }
    t.assert_true("push_back(LLAMA_TOKEN_NULL) throws", thrown);
    t.assert_equal("size unchanged after throw", (size_t) 6, st.size());

    st.clear();
    t.assert_true("clear", st.empty());
}

static void test_server_tokens_pos(testing & t) {
    server_tokens st(llama_tokens{1, 2, 3, 4, 5}, false);
    t.assert_equal("pos_next()", (llama_pos) 5, st.pos_next());
    t.assert_equal("pos_next(0)", (llama_pos) 0, st.pos_next(0));
    t.assert_equal("pos_next(3)", (llama_pos) 3, st.pos_next(3));

    t.assert_equal("size_up_to_pos(0)", (size_t) 0, st.size_up_to_pos(0));
    t.assert_equal("size_up_to_pos(3)", (size_t) 3, st.size_up_to_pos(3));
    t.assert_equal("size_up_to_pos clamps", (size_t) 5, st.size_up_to_pos(100));
}

static void test_server_tokens_keep_first(testing & t) {
    server_tokens st(llama_tokens{1, 2, 3, 4, 5}, false);
    st.keep_first(5);
    t.assert_equal("keep all", (size_t) 5, st.size());
    st.keep_first(2);
    t.assert_true("keep 2", st.get_tokens() == llama_tokens({1, 2}));
    st.keep_first(0);
    t.assert_true("keep 0", st.empty());
}

static void test_server_tokens_common_prefix(testing & t) {
    server_tokens a(llama_tokens{1, 2, 3, 4}, false);
    server_tokens empty(llama_tokens{}, false);

    t.assert_equal("both empty",  (size_t) 0, empty.get_common_prefix(empty));
    t.assert_equal("one empty",   (size_t) 0, a.get_common_prefix(empty));
    t.assert_equal("identical",   (size_t) 4, a.get_common_prefix(a));
    t.assert_equal("diverge at 2", (size_t) 2, a.get_common_prefix(server_tokens(llama_tokens{1, 2, 9, 4}, false)));
    t.assert_equal("diverge at 0", (size_t) 0, a.get_common_prefix(server_tokens(llama_tokens{9, 2, 3, 4}, false)));
    t.assert_equal("b is prefix",  (size_t) 2, a.get_common_prefix(server_tokens(llama_tokens{1, 2}, false)));
    t.assert_equal("a is prefix",  (size_t) 4, a.get_common_prefix(server_tokens(llama_tokens{1, 2, 3, 4, 5, 6}, false)));
}

static void test_server_tokens_serialize(testing & t) {
    // same packing as slot save/restore in server-context.cpp
    auto pack = [](const std::vector<char> & data) {
        llama_tokens packed(data.size() / sizeof(llama_token));
        memcpy(packed.data(), data.data(), data.size());
        return packed;
    };

    t.test("roundtrip", [&](testing & t) {
        server_tokens st(llama_tokens{10, 20, 30}, false);
        std::vector<char> data = st.serialize();
        t.assert_equal("aligned to llama_token", (size_t) 0, data.size() % sizeof(llama_token));

        server_tokens restored = server_tokens::deserialize(pack(data), false);
        t.assert_true("tokens", restored.get_tokens() == st.get_tokens());
    });

    t.test("roundtrip empty", [&](testing & t) {
        server_tokens st(llama_tokens{}, false);
        server_tokens restored = server_tokens::deserialize(pack(st.serialize()), false);
        t.assert_true("empty", restored.empty());
    });

    t.test("legacy plain token list", [&](testing & t) {
        server_tokens restored = server_tokens::deserialize(llama_tokens{7, 8, 9}, false);
        t.assert_true("tokens", restored.get_tokens() == llama_tokens({7, 8, 9}));
    });

    auto expect_throw = [](testing & t, const std::string & msg, const llama_tokens & packed) {
        bool thrown = false;
        try {
            server_tokens::deserialize(packed, false);
        } catch (const std::exception &) {
            thrown = true;
        }
        t.assert_true(msg, thrown);
    };

    t.test("corrupted", [&](testing & t) {
        llama_tokens good = pack(server_tokens(llama_tokens{10, 20, 30}, false).serialize());

        llama_tokens bad_version = good;
        bad_version[1] = 999;
        expect_throw(t, "bad version", bad_version);

        llama_tokens truncated = good;
        truncated.pop_back();
        expect_throw(t, "truncated", truncated);

        llama_tokens trailing = good;
        trailing.push_back(42);
        expect_throw(t, "trailing data", trailing);

        llama_tokens huge_count = good;
        huge_count[2] = 0x7fffffff;
        expect_throw(t, "huge token count", huge_count);

        expect_throw(t, "marker only", llama_tokens{LLAMA_TOKEN_NULL});
    });
}

static void test_server_tokens_clone(testing & t) {
    server_tokens st(llama_tokens{1, 2, 3}, false);
    server_tokens cl = st.clone();
    cl.push_back(4);
    t.assert_equal("original untouched", (size_t) 3, st.size());
    t.assert_equal("clone grew", (size_t) 4, cl.size());
    t.assert_true("get_text_tokens", cl.get_text_tokens() == llama_tokens({1, 2, 3, 4}));
}

static void test_server_tokens_prefix_hashes(testing & t) {
    const size_t n_blk = server_tokens::hash_block_size;

    auto make_tokens = [](size_t n) {
        llama_tokens res(n);
        for (size_t i = 0; i < n; i++) {
            res[i] = 100 + (llama_token) i;
        }
        return res;
    };

    {
        server_tokens a(make_tokens(3 * n_blk + 10), false);
        t.assert_equal("full blocks only", (size_t) 3, a.get_prefix_hashes().size());
        t.assert_equal("same tokens", 3 * n_blk, a.get_common_prefix_lower(a.clone().get_prefix_hashes()));
        t.assert_equal("no hashes",   (size_t) 0, a.get_common_prefix_lower({}));

        // the exact value is 2 * n_blk + 5
        llama_tokens toks = make_tokens(3 * n_blk + 10);
        toks[2 * n_blk + 5] = 7;
        server_tokens b(toks, false);
        t.assert_equal("diverge in block 2", 2 * n_blk, a.get_common_prefix_lower(b.get_prefix_hashes()));
        t.assert_equal("exact, diverge in block 2", 2 * n_blk + 5, a.get_common_prefix(b));
        t.assert_equal("exact, same tokens",        3 * n_blk + 10, a.get_common_prefix(a.clone()));
        t.assert_equal("b is shorter",       1 * n_blk, a.get_common_prefix_lower(server_tokens(make_tokens(n_blk + 3), false).get_prefix_hashes()));

        toks[0] = 7;
        t.assert_equal("diverge in block 0", (size_t) 0, a.get_common_prefix_lower(server_tokens(toks, false).get_prefix_hashes()));
    }

    {
        server_tokens a(make_tokens(3 * n_blk), false);
        const auto hashes = a.get_prefix_hashes();

        server_tokens b = a.clone();
        b.set_token(n_blk + 1, 7);
        t.assert_equal("set_token", n_blk, b.get_common_prefix_lower(hashes));

        b = a.clone();
        b.keep_first(n_blk + 1);
        for (size_t i = n_blk + 1; i < 3 * n_blk; i++) {
            b.push_back(7);
        }
        t.assert_equal("keep_first + push_back", n_blk, b.get_common_prefix_lower(hashes));

        b.clear();
        t.assert_equal("clear", (size_t) 0, b.get_prefix_hashes().size());
    }

    {
        // the image chunk starts in block 0 and ends in a later block
        mtmd::input_chunks chunks(mtmd_test_create_input_chunks());
        const mtmd_input_chunk * image = chunks[1];
        const size_t n_image = mtmd_input_chunk_get_n_tokens(image);
        const size_t i_image = n_blk - 4;

        auto make_mtmd = [&](bool with_image, llama_token last) {
            server_tokens res(make_tokens(i_image), true);
            if (with_image) {
                res.push_back(image);
            }
            while (res.size() < i_image + n_image) {
                res.push_back(5);
            }
            res.push_back(last);
            return res;
        };

        server_tokens a = make_mtmd(true, 1);
        t.assert_true("image is longer than a block", n_image > n_blk);
        t.assert_equal("exact value", i_image + n_image, a.get_common_prefix(make_mtmd(true, 2)));
        t.assert_equal("block ends inside the image", i_image, a.get_common_prefix_lower(make_mtmd(true, 2).get_prefix_hashes()));
        t.assert_equal("text in place of the image",  (size_t) 0, a.get_common_prefix_lower(make_mtmd(false, 1).get_prefix_hashes()));
    }
}

static void test_server_tokens(testing & t) {
    t.test("basic",         test_server_tokens_basic);
    t.test("pos",           test_server_tokens_pos);
    t.test("keep_first",    test_server_tokens_keep_first);
    t.test("common_prefix", test_server_tokens_common_prefix);
    t.test("serialize",     test_server_tokens_serialize);
    t.test("clone",         test_server_tokens_clone);
    t.test("prefix_hashes", test_server_tokens_prefix_hashes);
}

//
// string / json helpers
//

static void test_utf8(testing & t) {
    t.test("validate_utf8", [](testing & t) {
        t.assert_equal("empty",            (size_t) 0, validate_utf8(""));
        t.assert_equal("ascii",            (size_t) 3, validate_utf8("abc"));
        t.assert_equal("full 2-byte",      (size_t) 3, validate_utf8("a\xC3\xA9"));
        t.assert_equal("full 3-byte",      (size_t) 4, validate_utf8("a\xE2\x82\xAC"));
        t.assert_equal("full 4-byte",      (size_t) 5, validate_utf8("a\xF0\x9F\x98\x80"));
        t.assert_equal("cut 2-byte (1/2)", (size_t) 1, validate_utf8("a\xC3"));
        t.assert_equal("cut 3-byte (1/3)", (size_t) 1, validate_utf8("a\xE2"));
        t.assert_equal("cut 3-byte (2/3)", (size_t) 1, validate_utf8("a\xE2\x82"));
        t.assert_equal("cut 4-byte (1/4)", (size_t) 1, validate_utf8("a\xF0"));
        t.assert_equal("cut 4-byte (2/4)", (size_t) 1, validate_utf8("a\xF0\x9F"));
        t.assert_equal("cut 4-byte (3/4)", (size_t) 1, validate_utf8("a\xF0\x9F\x98"));
        t.assert_equal("cut only",         (size_t) 0, validate_utf8("\xF0\x9F\x98"));
        t.assert_equal("full then cut",    (size_t) 4, validate_utf8("\xF0\x9F\x98\x80\xC3"));
    });

    t.test("is_valid_utf8", [](testing & t) {
        t.assert_true("empty",          is_valid_utf8(""));
        t.assert_true("ascii",          is_valid_utf8("hello"));
        t.assert_true("multi-byte",     is_valid_utf8("\xC3\xA9\xE2\x82\xAC\xF0\x9F\x98\x80"));
        t.assert_true("truncated",      !is_valid_utf8("\xE2\x82"));
        t.assert_true("bad cont. byte", !is_valid_utf8("\xC3\x41"));
        t.assert_true("lone cont. byte", !is_valid_utf8("\x80"));
        t.assert_true("invalid lead",   !is_valid_utf8("\xFF"));
    });
}

static void test_sse(testing & t) {
    t.test("oai", [](testing & t) {
        t.assert_equal("single", std::string("data: {\"a\":1}\n\n"), format_oai_sse(json{{"a", 1}}));
        t.assert_equal("array",  std::string("data: {\"a\":1}\n\ndata: {\"b\":2}\n\n"),
                format_oai_sse(json::array({json{{"a", 1}}, json{{"b", 2}}})));
        t.assert_equal("invalid utf8 replaced", std::string("data: \"x\xEF\xBF\xBD\"\n\n"), format_oai_sse(json("x\xC3")));
    });

    t.test("oai_resp", [](testing & t) {
        json ev = {{"event", "response.created"}, {"data", {{"id", "r1"}}}};
        t.assert_equal("single", std::string("event: response.created\ndata: {\"id\":\"r1\"}\n\n"), format_oai_resp_sse(ev));
        t.assert_equal("array",  std::string("event: response.created\ndata: {\"id\":\"r1\"}\n\nevent: response.created\ndata: {\"id\":\"r1\"}\n\n"),
                format_oai_resp_sse(json::array({ev, ev})));
    });

    t.test("anthropic", [](testing & t) {
        json ev = {{"event", "message_start"}, {"data", {{"type", "message_start"}}}};
        t.assert_equal("with event", std::string("event: message_start\ndata: {\"type\":\"message_start\"}\n\n"), format_anthropic_sse(ev));
        t.assert_equal("data only",  std::string("data: {\"type\":\"ping\"}\n\n"), format_anthropic_sse(json{{"type", "ping"}}));
    });
}

static void test_responses_created_at(testing & t) {
    constexpr std::time_t created_at = 123456789;
    task_result_state state({}, created_at);

    const auto progress = [&]() {
        server_task_result_cmpl_partial result{};
        result.res_type = TASK_RESPONSE_TYPE_OAI_RESP;
        result.is_progress = true;
        result.update(state);
        return result.to_json();
    };
    const auto check_event = [&](const std::string & type, const json & event) {
        t.assert_equal("event", type, event.at("event").get<std::string>());
        const auto & response = event.at("data").at("response");
        t.assert_equal(type + " id", state.oai_resp_id, response.at("id").get<std::string>());
        t.assert_equal(type + " created_at", created_at, response.at("created_at").get<std::time_t>());
    };
    const json first = progress();
    check_event("response.created", first.at(0));
    check_event("response.in_progress", first.at(1));
    check_event("response.in_progress", progress().at(0));

    server_task_result_cmpl_final result{};
    result.res_type = TASK_RESPONSE_TYPE_OAI_RESP;
    result.update(state);
    result.stream = true;
    check_event("response.completed", result.to_json().back());
    result.stream = false;
    t.assert_equal("non-streaming created_at", created_at, result.to_json().at("created_at").get<std::time_t>());
}

static void test_responses_reasoning_history(testing & t) {
    const json history = json::parse(R"([
        {"role": "user", "content": "Check stock."},
        {"type": "message", "id": "msg_stock", "role": "assistant", "content": [{"type": "output_text", "text": "Checking."}]},
        {"type": "function_call", "name": "inventory", "arguments": "{}", "call_id": "call_stock"},
        {"type": "function_call_output", "call_id": "call_stock", "output": "Two."},
        {"role": "user", "content": "Reserve one."}
    ])");
    const json placeholder = {{"type", "reasoning"}, {"id", "rs_empty"}, {"summary", json::array()}};
    json plaintext = placeholder;
    plaintext["id"] = "rs_text";
    plaintext["content"] = json::array({json{{"type", "reasoning_text"}, {"text", "Use inventory."}}});

    const json content_fields[]   = {json::object(), {{"content", nullptr}}, {{"content", json::array()}}};
    const json encrypted_fields[] = {json::object(), {{"encrypted_content", nullptr}}, {{"encrypted_content", ""}}};
    const json invalid_fields[] = {
        {{"summary", json::array({json{{"type", "summary_text"}, {"text", "Stock note."}}})}},
        {{"encrypted_content", "opaque"}, {"content", json::array()}},
        {{"extra", "saved text"}},
        {{"content", json::object()}},
        {{"content", json::array({json{{"type", "reasoning_text"}}})}},
        {{"id", ""}},
        {{"status", "unknown"}},
    };

    for (const std::string model : {"gpt-oss-20b", "gemma-4-26b-a4b"}) {
        const auto messages = [&](const json & input) {
            return server_chat_convert_responses_to_chatcmpl({{"model", model}, {"input", input}}).at("messages");
        };
        const auto replay = [&](const json & items, size_t position = 2) {
            json input = json::array();
            for (size_t i = 0; i < history.size(); ++i) {
                if (i == position) {
                    input.insert(items);
                }
                input.push_back(history.at(i));
            }
            return messages(input);
        };
        const auto set_fields = [](json & item, const json & fields) {
            for (const auto & [key, value] : fields.items()) {
                item[key] = value;
            }
        };
        const json expected = messages(history);
        t.assert_true(model + " assistant ID", expected.at(1).at("id") == "msg_stock");
        t.assert_true(model + " call ID", expected.at(1).at("tool_calls").at(0).at("id") == "call_stock");
        t.assert_true(model + " tool result ID", expected.at(2).at("tool_call_id") == "call_stock");
        for (const json & content : content_fields) {
            for (const json & encrypted : encrypted_fields) {
                json item = placeholder;
                set_fields(item, content);
                set_fields(item, encrypted);
                t.assert_true(model + " ignores " + item.dump(), replay(json::array({item})) == expected);
            }
        }

        const json with_plaintext = replay(json::array({plaintext}));
        t.assert_true(model + " parses plaintext", with_plaintext.at(1).at("reasoning_content") == "Use inventory.");
        t.assert_true(model + " preserves plaintext", replay(json::array({plaintext, placeholder})) == with_plaintext);

        json leading = placeholder;
        leading["status"] = "completed";
        t.assert_true(model + " no leading assistant", replay(json::array({leading}), 0) == expected);

        for (const json & fields : invalid_fields) {
            json item = placeholder;
            set_fields(item, fields);
            bool rejected = false;
            try {
                replay(json::array({item}));
            } catch (const std::invalid_argument &) {
                rejected = true;
            }
            t.assert_true(model + " rejects " + item.dump(), rejected);
        }
    }
}

static void test_json_helpers(testing & t) {
    t.test("json_is_array_of_numbers", [](testing & t) {
        t.assert_true("ints",         json_is_array_of_numbers(json::array({1, 2, 3})));
        t.assert_true("empty array",  json_is_array_of_numbers(json::array()));
        t.assert_true("float",        !json_is_array_of_numbers(json::array({1, 2.5})));
        t.assert_true("string",       !json_is_array_of_numbers(json::array({1, "a"})));
        t.assert_true("not an array", !json_is_array_of_numbers(json(1)));
    });

    t.test("json_is_array_of_mixed_numbers_strings", [](testing & t) {
        t.assert_true("mixed",        json_is_array_of_mixed_numbers_strings(json::array({"a", 1})));
        t.assert_true("numbers only", !json_is_array_of_mixed_numbers_strings(json::array({1, 2})));
        t.assert_true("strings only", !json_is_array_of_mixed_numbers_strings(json::array({"a", "b"})));
        t.assert_true("empty",        !json_is_array_of_mixed_numbers_strings(json::array()));
    });

    t.test("json_is_array_and_contains_numbers", [](testing & t) {
        t.assert_true("contains",     json_is_array_and_contains_numbers(json::array({"a", 1})));
        t.assert_true("strings only", !json_is_array_and_contains_numbers(json::array({"a"})));
        t.assert_true("not an array", !json_is_array_and_contains_numbers(json(1)));
    });

    t.test("json_get_nested_values", [](testing & t) {
        json js = {{"a", {{"b", {{"c", 1}}}}}, {"x", 2}};
        json res = json_get_nested_values({"a/b/c", "x", "a/b", "a/missing", "x/y"}, js);
        t.assert_equal("nested",  1, res.at("a/b/c").get<int>());
        t.assert_equal("top",     2, res.at("x").get<int>());
        t.assert_true("object",   res.at("a/b") == json{{"c", 1}});
        t.assert_true("missing",  !res.contains("a/missing"));
        t.assert_true("not obj",  !res.contains("x/y"));
        t.assert_equal("count", (size_t) 3, res.size());
    });
}

//
// server_prompt
//

static void test_server_prompt_reuse(testing & t) {
    // 110 text tokens, the position of a token is its index
    auto make_prompt = [](std::vector<std::array<llama_pos, 2>> checkpoints) {
        llama_tokens toks(110);
        for (size_t i = 0; i < toks.size(); i++) {
            toks[i] = 100 + (llama_token) i;
        }

        server_prompt res;
        res.tokens = server_tokens(toks, false);
        for (const auto & range : checkpoints) {
            auto ckpt = std::make_shared<common_prompt_checkpoint>();
            ckpt->pos_min  = range[0];
            ckpt->pos_max  = range[1];
            ckpt->n_tokens = range[1] + 1;
            res.checkpoints.push_back(std::move(ckpt));
        }
        return res;
    };

    t.test("recurrent", [&](testing & t) {
        // a recurrent state holds one position: the live state is at 109, n_swa is 0
        const auto prompt = make_prompt({{95, 95}, {99, 99}, {105, 105}});
        const llama_pos pos_min = 109;

        auto res = prompt.get_reuse(110, true, 0, pos_min);
        t.assert_true("new tokens after the prompt, no checkpoint", res.ckpt == nullptr);
        t.assert_equal("new tokens after the prompt, n_past", 110, res.n_past);

        res = prompt.get_reuse(110, false, 0, pos_min);
        t.assert_true("same prompt, last checkpoint", res.ckpt && res.ckpt->pos_max == 105);
        t.assert_equal("same prompt, n_past", 106, res.n_past);
        t.assert_equal("same prompt, pos_next", 106, res.pos_next);

        // the closest checkpoint before the new tokens is used, the one after them is not
        res = prompt.get_reuse(104, true, 0, pos_min);
        t.assert_true("cut at 104, checkpoint", res.ckpt && res.ckpt->pos_max == 99);
        t.assert_equal("cut at 104, n_past", 100, res.n_past);
        t.assert_equal("cut at 104, pos_next", 100, res.pos_next);

        // the state at 99 already holds the token at 99, it cannot be used to process it again
        res = prompt.get_reuse(99, true, 0, pos_min);
        t.assert_true("cut at 99, checkpoint", res.ckpt && res.ckpt->pos_max == 95);
        t.assert_equal("cut at 99, n_past", 96, res.n_past);

        res = prompt.get_reuse(50, true, 0, pos_min);
        t.assert_true("cut at 50, no checkpoint", res.ckpt == nullptr);
        t.assert_equal("cut at 50, n_past", 0, res.n_past);
        t.assert_equal("cut at 50, pos_next", 0, res.pos_next);
    });

    t.test("swa", [&](testing & t) {
        // n_swa is 8: the live state starts at 102, the checkpoint holds the positions 92 to 99
        const auto prompt = make_prompt({{92, 99}});
        const llama_pos pos_min = 102;

        auto res = prompt.get_reuse(110, true, 8, pos_min);
        t.assert_true("new tokens after the prompt, no checkpoint", res.ckpt == nullptr);
        t.assert_equal("new tokens after the prompt, n_past", 110, res.n_past);

        // the token at 104 needs the positions 97 to 103, the live state starts too late for a cut at 104
        res = prompt.get_reuse(104, true, 8, pos_min);
        t.assert_true("cut at 104, checkpoint", res.ckpt != nullptr);
        t.assert_equal("cut at 104, n_past", 99, res.n_past);
        t.assert_equal("cut at 104, pos_next", 99, res.pos_next);

        res = prompt.get_reuse(95, true, 8, pos_min);
        t.assert_true("cut at 95, no checkpoint", res.ckpt == nullptr);
        t.assert_equal("cut at 95, n_past", 0, res.n_past);
    });
}

static void test_server_checkpoint_grid(testing & t) {
    auto cuts = [](int total, int start, int tail = 256, int stride = 1024, bool halving = false) {
        std::vector<int> result;
        for (int pos = start + 1; pos <= total; ++pos) {
            if (server_checkpoint_on_grid(pos, total, stride, tail, halving)) {
                result.push_back(pos);
            }
        }
        return result;
    };
    t.assert_true("short prompt", cuts(511, 0) == std::vector<int>({ 256 }));
    t.assert_true("aligned endpoint", cuts(8192, 6144) == std::vector<int>({ 7168, 7680, 7936, 8192 }));
    t.assert_true("308 remainder", cuts(8500, 7168) == std::vector<int>({ 7680, 7936, 8192, 8448 }));
    t.assert_true("511 remainder", cuts(8703, 7168) == std::vector<int>({ 7680, 7936, 8192, 8448 }));
    t.assert_true("next fine block", cuts(8704, 7168) == std::vector<int>({ 8192, 8448, 8704 }));
    t.assert_true("off-grid resume", cuts(8882, 8682) == std::vector<int>({ 8704 }));
    t.assert_true("no fine stride", cuts(8882, 7168, 0) == std::vector<int>({ 8192 }));
    t.assert_true("no initial save", !server_checkpoint_on_grid(0, 512, 1024, 256, false));
    t.assert_true("disabled grid", !server_checkpoint_on_grid(512, 512, 0, 0, false));

    auto ladder = [&](int total, int start = 0) { return cuts(total, start, 256, 2048, true); };
    t.assert_true("below minimum", ladder(255).empty());
    t.assert_true("minimum endpoint", ladder(256) == std::vector<int>({ 256 }));
    t.assert_true("all steps, no partial save", ladder(2047) == std::vector<int>({ 1024, 1536, 1792 }));
    t.assert_true("one full block", ladder(2048) == std::vector<int>({ 2048 }));
    t.assert_true("short remainder", ladder(2303) == std::vector<int>({ 2048 }));
    t.assert_true("skip two steps", ladder(2304) == std::vector<int>({ 2048, 2304 }));
    t.assert_true("skip first step", ladder(3071) == std::vector<int>({ 2048, 2560, 2816 }));
    t.assert_true("one half block", ladder(3072) == std::vector<int>({ 2048, 3072 }));
    t.assert_true("off-grid resume", ladder(4095, 3001) == std::vector<int>({ 3072, 3584, 3840 }));
    t.assert_true("no cuts inside full blocks", ladder(4096) == std::vector<int>({ 2048, 4096 }));
    t.assert_true("non-power-of-two stride", cuts(1439, 0, 96, 768, true) == std::vector<int>({ 768, 1152, 1344 }));
}

// --checkpoint-keep-system and --checkpoint-system-end: the context checkpoints that stay when the list is full
static void test_server_ckpt_kept(testing & t) {
    auto kept = [](std::vector<int64_t> n_tokens, std::vector<int64_t> heads, int32_t n_max) {
        std::vector<int> res;
        const auto mask = server_ckpt_kept(n_tokens, heads, n_max);
        for (size_t i = 0; i < mask.size(); i++) {
            if (mask[i]) {
                res.push_back((int) i);
            }
        }
        return res;
    };
    auto evict = [](const std::vector<int64_t> & n_tokens, const std::vector<int64_t> & heads, int32_t n_max,
                    int32_t tail = 0, bool protect = true, int32_t stride = 1024, bool halving = false) {
        const auto mask = protect ? server_ckpt_kept(n_tokens, heads, n_max) : std::vector<bool>(n_tokens.size(), false);
        server_prompt prompt;
        for (int64_t pos : n_tokens) {
            auto ckpt = std::make_shared<common_prompt_checkpoint>();
            ckpt->n_tokens = pos;
            prompt.checkpoints.push_back(std::move(ckpt));
        }
        const auto it = prompt.checkpoint_to_evict(mask, 9216, stride, tail, halving);
        return (int) std::distance(prompt.checkpoints.cbegin(), it);
    };

    t.test("coarse retention without protected heads", [&](testing & t) {
        const std::vector<int64_t> points = {1001, 1024, 1100, 7680, 8704};
        t.assert_equal("skip off-grid heads and live positions", 3, evict(points, {}, 5, 256, false));
        t.assert_equal("single stride stays FIFO", 0, evict(points, {}, 5, 0, false));
        t.assert_equal("no stride stays FIFO", 0, evict(points, {}, 5, 256, false, 0));
    });

    t.test("prefer old fine checkpoints at capacity", [&](testing & t) {
        const std::vector<int64_t> full = {1024, 2048, 3072, 4096, 5120, 6144, 7168, 7680, 7936, 8192, 8448, 8704};
        t.assert_equal("default eviction stays FIFO", 1, evict(full, {}, 12));
        t.assert_equal("oldest obsolete fine point goes first", 7, evict(full, {}, 12, 256));
        t.assert_equal("protected old fine point stays", 8, evict(full, {7680}, 12, 256));
        t.assert_equal("current fine points are not obsolete", 1, evict({1024, 2048, 8704, 8960}, {}, 4, 256));
        t.assert_equal("halving retires fine points inside a complete block", 2, evict({1024, 2048, 8704, 8960}, {}, 4, 256, true, 1024, true));
        t.assert_equal("only checkpoint is replaceable", 0, evict({7680}, {}, 1, 256));
    });

    t.test("no heads", [&](testing & t) {
        // as before --checkpoint-system-end: the first one stays unless it is the only one
        t.assert_true("full list, the first stays", kept({100, 200, 300, 400}, {}, 4) == std::vector<int>{0});
        t.assert_equal("full list, the second goes", 1, evict({100, 200, 300, 400}, {}, 4));
        t.assert_equal("one checkpoint, it goes", 0, evict({100}, {}, 1));
        t.assert_equal("two checkpoints with a max of 1, the second goes first", 1, evict({100, 200}, {}, 1));
        t.assert_true("empty list", kept({}, {}, 8).empty());
    });

    t.test("system end and first user message", [&](testing & t) {
        // [S, U, a .. f]: S and U stay, a goes (the first one alone would let U go)
        const std::vector<int64_t> list = {9980, 11700, 20000, 28000, 36000, 44000, 52000, 60000};
        t.assert_true("S and U stay", kept(list, {9980, 11700}, 8) == std::vector<int>({0, 1}));
        t.assert_equal("the oldest after them goes", 2, evict(list, {9980, 11700}, 8));
        t.assert_equal("without heads U goes", 1, evict(list, {}, 8));

        // S == U (no developer message): one head
        t.assert_true("one head", kept({9980, 20000, 28000}, {9980}, 3) == std::vector<int>({0}));

        // a checkpoint before S (a prefix shared with another state) is the first one and stays too
        t.assert_true("first, S and U stay", kept({5000, 9980, 11700, 20000, 28000}, {9980, 11700}, 5) == std::vector<int>({0, 1, 2}));

        // heads that are not in the list keep nothing more
        t.assert_true("heads not in the list", kept({100, 200, 300}, {9980, 11700}, 3) == std::vector<int>({0}));
    });

    t.test("small lists", [&](testing & t) {
        // at most max(1, n_max - 1) stay, so the list always has one to erase
        t.assert_true("max 2: only the first stays", kept({9980, 11700}, {9980, 11700}, 2) == std::vector<int>({0}));
        t.assert_equal("max 2: U goes", 1, evict({9980, 11700}, {9980, 11700}, 2));
        t.assert_true("max 3: S and U stay", kept({9980, 11700, 20000}, {9980, 11700}, 3) == std::vector<int>({0, 1}));
        t.assert_equal("max 3: the third goes", 2, evict({9980, 11700, 20000}, {9980, 11700}, 3));
        t.assert_equal("max 1: the only one goes", 0, evict({9980}, {9980, 11700}, 1));
        t.assert_true("only heads, one is not kept", kept({9980, 11700}, {9980, 11700}, 8) == std::vector<int>({0}));
    });
}

// the restore diagnostics: the text after the divergence is compared by pieces, no text is logged
//
// --sched-invariant: decode calls (server_sched_call_size) and their ubatches (llama_batch_allocr::split_equal)
//

struct sched_tok {
    int32_t   id_slot;
    bool      is_prompt;
    llama_pos pos;
};

// a run of one slot: n tokens from pos0
struct sched_run {
    int32_t   id_slot;
    bool      is_prompt;
    llama_pos pos0;
    int32_t   n;
};

// the rows of the ubatches of the decode calls of one server batch, split with n_keep_tail (target: n_rs_seq + 1, MTP draft: 0)
// call_size(tokens, off) is the size of the call at off
template <typename F>
static std::vector<std::vector<sched_tok>> sched_ubatches(const std::vector<sched_run> & runs, F call_size, uint32_t n_ubatch, uint32_t n_keep_tail) {
    std::vector<sched_tok> tokens;
    for (const auto & r : runs) {
        for (int32_t i = 0; i < r.n; i++) {
            tokens.push_back({ r.id_slot, r.is_prompt, r.pos0 + i });
        }
    }

    llama_vocab vocab;
    std::vector<std::vector<sched_tok>> res;
    for (int32_t off = 0; off < (int32_t) tokens.size(); ) {
        const int32_t n = call_size(tokens, off);
        GGML_ASSERT(n > 0 && off + n <= (int32_t) tokens.size());

        std::map<std::pair<int32_t, llama_pos>, bool> is_prompt;
        const float row[2] = { 0.0f, 0.0f };

        llama_batch_ext b(n, 2, 2, 4, nullptr, 0, 1);
        for (int32_t i = off; i < off + n; i++) {
            const int32_t idx = b.add_token(tokens[i].id_slot);
            GGML_ASSERT(idx >= 0);
            GGML_ASSERT(b.set_token_embd(idx, { row, 1, 2 }));
            GGML_ASSERT(b.set_token_pos(idx, &tokens[i].pos));
            GGML_ASSERT(b.set_output(idx, false));
            is_prompt[{ tokens[i].id_slot, tokens[i].pos }] = tokens[i].is_prompt;
        }

        llama_batch_allocr ba(1);
        GGML_ASSERT(ba.init(b, vocab, false));
        while (true) {
            const llama_ubatch ub = ba.split_equal(n_ubatch, false, n_keep_tail);
            if (ub.n_tokens == 0) {
                break;
            }
            std::vector<sched_tok> rows;
            for (uint32_t i = 0; i < ub.n_tokens; i++) {
                rows.push_back({ ub.seq_id[i][0], is_prompt.at({ ub.seq_id[i][0], ub.pos[i] }), ub.pos[i] });
            }
            res.push_back(std::move(rows));
        }
        GGML_ASSERT(ba.get_n_used() == (uint32_t) n);

        off += n;
    }
    return res;
}

// the prompt rows of slot b as (first position, rows) per ubatch, and whether every such ubatch holds only them;
// one_role: no ubatch mixes prompt and generated rows; g_whole: the generated rows of b are in one ubatch
struct sched_view {
    std::vector<std::pair<llama_pos, int32_t>> p_segs;
    bool p_alone  = true;
    bool one_role = true;
    int32_t g_ubatches = 0;
};

static void sched_view_add(sched_view & v, const std::vector<std::vector<sched_tok>> & ubatches, int32_t b) {
    for (const auto & ub : ubatches) {
        int32_t n_bp = 0;
        int32_t n_bg = 0;
        llama_pos p0 = -1;
        bool has_p = false;
        bool has_g = false;
        for (const auto & r : ub) {
            has_p |= r.is_prompt;
            has_g |= !r.is_prompt;
            if (r.id_slot == b && r.is_prompt) {
                p0 = n_bp == 0 ? r.pos : std::min(p0, r.pos);
                n_bp++;
            }
            if (r.id_slot == b && !r.is_prompt) {
                n_bg++;
            }
        }
        v.one_role = v.one_role && !(has_p && has_g);
        if (n_bp > 0) {
            v.p_segs.push_back({ p0, n_bp });
            v.p_alone = v.p_alone && n_bp == (int32_t) ub.size();
        }
        if (n_bg > 0) {
            v.g_ubatches++;
        }
    }
}

// random server batches of 1 to 4 slots, generated tokens first: slot b brings the prompt pieces of one run up to its next break
// (n_ubatch tokens each, the last one 1 to n_ubatch, often a short tail) in 1 to 3 batches next to the runs of the other slots, or
// one generated run of 1 to 4 tokens. B alone gets all its pieces in one batch. Counts the cases in which the prompt rows of b get
// other ubatch boundaries than alone (target and draft), share a ubatch, a ubatch mixes the roles, or b's generated run is split
struct sched_check {
    int32_t n_cases    = 0;
    int32_t n_cuts     = 0;
    int32_t n_cuts_dft = 0;
    int32_t n_shared   = 0;
    int32_t n_roles    = 0;
    int32_t n_g_split  = 0;

    int32_t n_bad() const {
        return n_cuts + n_cuts_dft + n_shared + n_roles + n_g_split;
    }
};

template <typename F>
static sched_check sched_property(F call_size, uint32_t n_ubatch, uint32_t n_keep_tail, uint32_t seed, int32_t n_cases) {
    std::mt19937 rng(seed);
    auto rnd = [&](int32_t lo, int32_t hi) {
        return std::uniform_int_distribution<int32_t>(lo, hi)(rng);
    };

    sched_check res;
    for (int32_t c = 0; c < n_cases; c++) {
        const int32_t n_slots = rnd(1, 4);
        const int32_t b       = rnd(0, n_slots - 1);
        const bool    b_gen   = rnd(0, 3) == 0;

        // the pieces of b: k of n_ubatch tokens, then one of 1 .. n_ubatch (a short tail of 1 .. 4 in half of the cases)
        std::vector<int32_t> pieces;
        if (b_gen) {
            pieces.push_back(rnd(1, 4));
        } else {
            const int32_t k = rnd(0, 3);
            for (int32_t i = 0; i < k; i++) {
                pieces.push_back((int32_t) n_ubatch);
            }
            pieces.push_back(rnd(0, 1) ? rnd(1, 4) : rnd(1, (int32_t) n_ubatch));
        }

        // the batches of b: whole pieces, in 1 to 3 groups
        std::vector<std::vector<int32_t>> groups(1);
        for (size_t i = 0; i < pieces.size(); i++) {
            if (i > 0 && groups.size() < 3 && rnd(0, 1)) {
                groups.emplace_back();
            }
            groups.back().push_back(pieces[i]);
        }

        const llama_pos b_pos0 = rnd(0, 1000);

        sched_view alone;
        sched_view alone_dft;
        {
            int32_t n = 0;
            for (int32_t p : pieces) {
                n += p;
            }
            const std::vector<sched_run> runs = { { b, !b_gen, b_pos0, n } };
            sched_view_add(alone,     sched_ubatches(runs, call_size, n_ubatch, n_keep_tail), b);
            sched_view_add(alone_dft, sched_ubatches(runs, call_size, n_ubatch, 0),           b);
        }

        sched_view with;
        sched_view with_dft;
        llama_pos pos_b = b_pos0;
        for (const auto & g : groups) {
            int32_t n_b = 0;
            for (int32_t p : g) {
                n_b += p;
            }

            // the other slots: a generated run, a prompt run or nothing
            std::vector<sched_run> gen;
            std::vector<sched_run> prompt;
            for (int32_t s = 0; s < n_slots; s++) {
                if (s == b) {
                    (b_gen ? gen : prompt).push_back({ b, !b_gen, pos_b, n_b });
                    continue;
                }
                const int32_t kind = rnd(0, 2);
                const llama_pos p0 = rnd(0, 1000);
                if (kind == 0) {
                    gen.push_back({ s, false, p0, rnd(1, 4) });
                } else if (kind == 1) {
                    prompt.push_back({ s, true, p0, rnd(0, 1) ? rnd(1, 4) : rnd(1, 2*(int32_t) n_ubatch + 3) });
                }
            }
            pos_b += n_b;

            std::vector<sched_run> runs = gen;
            runs.insert(runs.end(), prompt.begin(), prompt.end());

            sched_view_add(with,     sched_ubatches(runs, call_size, n_ubatch, n_keep_tail), b);
            sched_view_add(with_dft, sched_ubatches(runs, call_size, n_ubatch, 0),           b);
        }

        res.n_cases++;
        res.n_cuts     += with.p_segs     != alone.p_segs;
        res.n_cuts_dft += with_dft.p_segs != alone_dft.p_segs;
        res.n_shared   += !with.p_alone || !with_dft.p_alone;
        res.n_roles    += !with.one_role;
        res.n_g_split  += b_gen && with.g_ubatches != 1;
    }
    return res;
}

static void test_server_sched_split(testing & t) {
    // the target splits with n_rs_seq + 1 = 4 (MTP n-max 3), the MTP draft without a tail rule
    const uint32_t n_keep_tail = 4;

    for (const uint32_t n_ubatch : { 8u, 16u }) {
        const int32_t n_batch = 2*n_ubatch;

        auto inv = [&](const std::vector<sched_tok> & tokens, int32_t off) {
            return std::min(n_batch, server_sched_call_size(tokens, off, n_ubatch, n_keep_tail));
        };
        // a mutation: no short last piece in a call of its own
        auto inv_mut = [&](const std::vector<sched_tok> & tokens, int32_t off) {
            return std::min(n_batch, server_sched_call_size(tokens, off, n_ubatch, 0));
        };
        // the rule without --sched-invariant: calls of n_batch tokens
        auto today = [&](const std::vector<sched_tok> & tokens, int32_t off) {
            return std::min(n_batch, (int32_t) tokens.size() - off);
        };

        const auto r_inv   = sched_property(inv,     n_ubatch, n_keep_tail, 1234, 3000);
        const auto r_mut   = sched_property(inv_mut, n_ubatch, n_keep_tail, 1234, 3000);
        const auto r_today = sched_property(today,   n_ubatch, n_keep_tail, 1234, 3000);

        auto str = [](const sched_check & r) {
            return string_format("%d cases: %d target cuts, %d draft cuts, %d shared, %d mixed roles, %d split generated runs",
                    r.n_cases, r.n_cuts, r.n_cuts_dft, r.n_shared, r.n_roles, r.n_g_split);
        };

        t.assert_equal(string_format("n_ubatch %u, sched-invariant calls: %s", n_ubatch, str(r_inv).c_str()), 0, r_inv.n_bad());
        t.assert_true(string_format("n_ubatch %u, mutation (no call of its own for a short last piece) is caught: %s", n_ubatch, str(r_mut).c_str()),
                r_mut.n_cuts > 0);
        t.assert_true(string_format("n_ubatch %u, calls of n_batch tokens break it: %s", n_ubatch, str(r_today).c_str()),
                r_today.n_cuts > 0 && r_today.n_cuts_dft > 0 && r_today.n_shared > 0 && r_today.n_roles > 0);
    }

    // the call sizes of one batch: [A 3g][B 4g][C 18p][D 17p], n_ubatch 8, n_keep_tail 4
    {
        std::vector<sched_tok> tokens;
        auto add = [&](int32_t s, bool p, int32_t n) {
            for (int32_t i = 0; i < n; i++) {
                tokens.push_back({ s, p, i });
            }
        };
        add(0, false, 3);
        add(1, false, 4);
        add(2, true, 18);
        add(3, true, 17);
        t.assert_equal("the generated tokens of all slots are one call", 7, server_sched_call_size(tokens, 0, 8, 4));
        t.assert_equal("a prompt run whose last piece is 2 tokens stops before it", 16, server_sched_call_size(tokens, 7, 8, 4));
        t.assert_equal("the short last piece is a call of its own", 2, server_sched_call_size(tokens, 23, 8, 4));
        t.assert_equal("a prompt run whose last piece is 1 token, n_keep_tail 0: one call", 17, server_sched_call_size(tokens, 25, 8, 0));
        t.assert_equal("a prompt run whose last piece is 1 token stops before it", 16, server_sched_call_size(tokens, 25, 8, 4));
    }
}

static void test_tokens_same_text(testing & t) {
    const std::vector<std::string> pieces = {"Hel", "lo", "Hello", " ", "Hello ", "<|im_end|>", "x"};
    auto piece = [&](llama_token tok) {
        return pieces.at(tok);
    };

    t.assert_true("[Hel lo] and [Hello]", tokens_same_text({0, 1}, {2}, piece));
    t.assert_true("[Hello] and [Hel lo]", tokens_same_text({2}, {0, 1}, piece));
    t.assert_true("[Hello] and [Hello <|im_end|>]", tokens_same_text({2}, {2, 5}, piece));
    t.assert_true("[Hello _] and [Hello_ x]", tokens_same_text({2, 3}, {4, 6}, piece));
    t.assert_true("[Hello _] and [Hello _ x]", tokens_same_text({2, 3}, {2, 3, 6}, piece));
    t.assert_true("[Hello _] and [Hello] differ", !tokens_same_text({2, 3}, {2}, piece));
    t.assert_true("[Hello] and [Hello_] differ, no token ends there", !tokens_same_text({2}, {4}, piece));
    t.assert_true("[Hello] and [x] differ", !tokens_same_text({2}, {6}, piece));
    t.assert_true("[] and [x]", tokens_same_text({}, {6}, piece));
}

// host.ckpt_reuse: the checkpoint buffers of a context come from a pool
static void test_common_state_pool(testing & t) {
    t.test("get and put", [](testing & t) {
        common_state_pool pool(2);

        common_state_data a = pool.get(1000);
        t.assert_equal("first buffer, size", (size_t) 1000, a.size());
        t.assert_equal("first buffer, no free buffer", (size_t) 0, pool.n_free());

        const uint8_t * ptr = a.data();
        pool.put(std::move(a));
        t.assert_true("put empties the buffer", a.empty());
        t.assert_equal("one free buffer", (size_t) 1, pool.n_free());

        common_state_data b = pool.get(1000);
        t.assert_true("the free buffer is taken", b.data() == ptr);
        t.assert_equal("the free buffer is taken, size", (size_t) 1000, b.size());
        t.assert_equal("the free buffer is taken, no free buffer", (size_t) 0, pool.n_free());

        // the size of the pool is the size of the first get()
        pool.put(common_state_data(999));
        t.assert_equal("other size is not kept", (size_t) 0, pool.n_free());

        pool.put(std::move(b));
        common_state_data c = pool.get(1001);
        t.assert_equal("other size, new buffer", (size_t) 1001, c.size());
        t.assert_true("other size, the free buffer stays", c.data() != ptr && pool.n_free() == 1);

        // at most n_max free buffers
        pool.put(common_state_data(1000));
        pool.put(common_state_data(1000));
        t.assert_equal("full pool", (size_t) 2, pool.n_free());

        pool.clear();
        t.assert_equal("clear frees the buffers", (size_t) 0, pool.n_free());

        // a checkpoint that was cleared gives back an empty buffer
        pool.put(common_state_data());
        t.assert_equal("empty buffer is not kept", (size_t) 0, pool.n_free());
    });

    t.test("checkpoint gives its buffers back", [](testing & t) {
        auto pool_tgt = std::make_shared<common_state_pool>(4);
        auto pool_dft = std::make_shared<common_state_pool>(4);

        auto ckpt = common_prompt_checkpoint_init(pool_tgt, pool_dft);
        ckpt->data_tgt = pool_tgt->get(4096);
        ckpt->data_dft = pool_dft->get(64);
        const uint8_t * ptr_tgt = ckpt->data_tgt.data();
        const uint8_t * ptr_dft = ckpt->data_dft.data();

        // the prompt cache shares the checkpoint with the slot, the buffers go back when both drop it
        server_prompt slot;
        slot.checkpoints.push_back(std::move(ckpt));
        server_prompt cached = slot.clone();

        slot.clear();
        t.assert_equal("cached checkpoint keeps its buffer", (size_t) 0, pool_tgt->n_free());

        cached.clear();
        t.assert_equal("target buffer back", (size_t) 1, pool_tgt->n_free());
        t.assert_equal("draft buffer back", (size_t) 1, pool_dft->n_free());

        auto next = common_prompt_checkpoint_init(pool_tgt, pool_dft);
        next->data_tgt = pool_tgt->get(4096);
        next->data_dft = pool_dft->get(64);
        t.assert_true("next checkpoint, same target buffer", next->data_tgt.data() == ptr_tgt);
        t.assert_true("next checkpoint, same draft buffer", next->data_dft.data() == ptr_dft);
    });

    t.test("checkpoint without pools", [](testing & t) {
        auto ckpt = common_prompt_checkpoint_init(nullptr, nullptr);
        ckpt->data_tgt.resize(16);
        t.assert_equal("size", (size_t) 16, ckpt->size());
        ckpt.reset();
    });

    // host.ckpt_prefill
    t.test("prefill", [](testing & t) {
        common_state_pool pool(4);

        pool.prefill(1000, 3);
        t.assert_equal("three free buffers", (size_t) 3, pool.n_free());

        common_state_data a = pool.get(1000);
        t.assert_equal("a prefilled buffer is taken", (size_t) 2, pool.n_free());
        t.assert_equal("its size", (size_t) 1000, a.size());
        t.assert_true("written once", a.data()[0] == 0 && a.data()[999] == 0);

        pool.prefill(2000, 2);
        t.assert_equal("another size does not prefill", (size_t) 2, pool.n_free());

        // at most n_max pageable buffers
        common_state_pool pool2(2);
        pool2.prefill(1000, 5);
        t.assert_equal("prefill stops at n_max", (size_t) 2, pool2.n_free());
    });

    t.test("prefill size that the first checkpoint does not have", [](testing & t) {
        common_state_pool pool(4);

        pool.prefill(1000, 3);
        common_state_data a = pool.get(1200);
        t.assert_equal("buffer of the asked size", (size_t) 1200, a.size());
        t.assert_equal("the prefilled buffers are dropped", (size_t) 0, pool.n_free());

        pool.put(std::move(a));
        t.assert_equal("the new size is the pool size", (size_t) 1, pool.n_free());
        common_state_data b = pool.get(1200);
        t.assert_equal("and is reused", (size_t) 0, pool.n_free());
    });

    // host.ckpt_pinned, with the CPU buffer type in place of a pinned one
    t.test("pinned buffers", [](testing & t) {
        common_state_pool pool(1, ggml_backend_cpu_buffer_type(), 3*1000);

        std::vector<common_state_data> used;
        for (int i = 0; i < 5; i++) {
            used.push_back(pool.get(1000));
        }
        t.assert_true("pinned while the budget allows", used[0].is_pinned() && used[1].is_pinned() && used[2].is_pinned());
        t.assert_true("then pageable", !used[3].is_pinned() && !used[4].is_pinned());
        t.assert_equal("three pinned buffers", (size_t) 3, pool.n_pinned());
        t.assert_equal("sizes", (size_t) 1000, used[0].size() + used[3].size() - 1000);

        const uint8_t * ptr = used[1].data();
        for (auto & d : used) {
            pool.put(std::move(d));
        }
        t.assert_equal("all pinned buffers are kept, n_max pageable ones", (size_t) 4, pool.n_free());

        common_state_data a = pool.get(1000);
        t.assert_true("a pinned buffer goes first", a.is_pinned());
        common_state_data b = pool.get(1000);
        common_state_data c = pool.get(1000);
        t.assert_true("the pinned buffers come back", b.is_pinned() && c.is_pinned() && (a.data() == ptr || b.data() == ptr || c.data() == ptr));
        common_state_data d = pool.get(1000);
        t.assert_true("then the pageable one", !d.is_pinned() && pool.n_free() == 0);
        common_state_data e = pool.get(1000);
        t.assert_true("no new pinned buffer over the budget", !e.is_pinned() && pool.n_pinned() == 3);

        pool.put(std::move(a));
        pool.put(common_state_data(999));
        t.assert_equal("other size is not kept", (size_t) 1, pool.n_free());

        pool.clear();
        t.assert_equal("clear frees the free pinned buffers, the two in use stay", (size_t) 2, pool.n_pinned());

        pool.put(std::move(b));
        t.assert_equal("a buffer in use comes back after clear", (size_t) 1, pool.n_free());
    });

    t.test("prefill with pinned buffers", [](testing & t) {
        common_state_pool pool(8, ggml_backend_cpu_buffer_type(), 2*1000);

        pool.prefill(1000, 5);
        t.assert_equal("five free buffers", (size_t) 5, pool.n_free());
        t.assert_equal("two of them pinned", (size_t) 2, pool.n_pinned());
    });

    // --checkpoint-pinned-prefill
    t.test("prefill of the pinned budget", [](testing & t) {
        common_state_pool pool(8, ggml_backend_cpu_buffer_type(), 24*1000 + 999);
        t.assert_equal("all pinned buffers of the budget", (size_t) 24, pool.prefill_count(1000, 8, 32));
        t.assert_equal("at most the cap", (size_t) 16, pool.prefill_count(1000, 8, 16));
        t.assert_equal("at least n_min", (size_t) 8, pool.prefill_count(4000, 8, 32));
        t.assert_equal("size 0", (size_t) 8, pool.prefill_count(0, 8, 32));

        pool.prefill(1000, pool.prefill_count(1000, 8, 32));
        t.assert_true("24 free pinned buffers", pool.n_free() == 24 && pool.n_pinned() == 24);

        std::vector<common_state_data> used;
        for (int i = 0; i < 30; i++) {
            used.push_back(pool.get(1000));
        }
        size_t n_pinned = 0;
        for (const auto & d : used) {
            n_pinned += d.is_pinned() ? 1 : 0;
        }
        t.assert_true("24 pinned, then pageable, no pinned allocation after the prefill", n_pinned == 24 && pool.n_pinned() == 24 && pool.n_free() == 0);
        for (auto & d : used) {
            pool.put(std::move(d));
        }
        t.assert_equal("the pinned buffers and the pageable ones come back", (size_t) 30, pool.n_free());
    });

    t.test("prefill of a small pinned budget", [](testing & t) {
        // a budget of 6 buffers: 8 buffers as without the option, 6 of them pinned
        common_state_pool pool(8, ggml_backend_cpu_buffer_type(), 6*1000 + 500);
        const size_t n = pool.prefill_count(1000, 8, 64);
        pool.prefill(1000, n);
        t.assert_true("8 buffers, 6 pinned", n == 8 && pool.n_free() == 8 && pool.n_pinned() == 6);

        common_state_pool pageable(8);
        t.assert_equal("no pinned buffer type", (size_t) 8, pageable.prefill_count(1000, 8, 64));
    });

    t.test("prefilled pinned buffers of another size", [](testing & t) {
        common_state_pool pool(8, ggml_backend_cpu_buffer_type(), 24*1000);
        pool.prefill(1000, pool.prefill_count(1000, 8, 32));
        t.assert_equal("24 pinned", (size_t) 24, pool.n_pinned());
        common_state_data a = pool.get(1200);
        t.assert_true("the first checkpoint has another size: the buffers are dropped, the pool starts again with its size",
                a.size() == 1200 && a.is_pinned() && pool.n_pinned() == 1 && pool.n_free() == 0);
    });

    // host.ckpt_pinned_flow
    t.test("a pinned buffer moves to pageable memory", [](testing & t) {
        common_state_pool pool(2, ggml_backend_cpu_buffer_type(), 2*1000);

        t.assert_true("not full before the first buffer", !pool.pinned_full(1000));
        common_state_data a = pool.get(1000);
        t.assert_true("not full with budget left", !pool.pinned_full(1000));
        common_state_data b = pool.get(1000);
        t.assert_true("pinned", a.is_pinned() && b.is_pinned());
        t.assert_true("full: budget used, none free", pool.pinned_full(1000));
        t.assert_true("not for another size", !pool.pinned_full(999));

        for (int i = 0; i < 1000; i++) {
            a.data()[i] = (uint8_t) (i * 7);
        }
        const uint8_t * ptr = a.data();
        pool.unpin(a);
        bool same = a.size() == 1000;
        for (int i = 0; same && i < 1000; i++) {
            same = a.data()[i] == (uint8_t) (i * 7);
        }
        t.assert_true("the data is pageable with the same bytes", !a.is_pinned() && same);
        t.assert_true("the pinned buffer is free", !pool.pinned_full(1000) && pool.n_free() == 1 && pool.n_pinned() == 2);

        common_state_data c = pool.get(1000);
        t.assert_true("and goes to the next buffer", c.is_pinned() && c.data() == ptr && pool.n_free() == 0);

        pool.unpin(a);
        t.assert_true("pageable data stays", !a.is_pinned() && pool.n_free() == 0);

        pool.put(std::move(a));
        t.assert_equal("the pageable buffer is kept", (size_t) 1, pool.n_free());
        pool.unpin(b);
        t.assert_true("unpin takes the free pageable buffer", !b.is_pinned() && pool.n_free() == 1 && pool.n_pinned() == 2);
    });

    t.test("no pinned buffer to take", [](testing & t) {
        // a budget below the pool size: no pinned buffer exists, the pool is not full of them
        common_state_pool pool(2, ggml_backend_cpu_buffer_type(), 999);
        common_state_data a = pool.get(1000);
        t.assert_true("pageable", !a.is_pinned() && pool.n_pinned() == 0);
        t.assert_true("not full without pinned buffers", !pool.pinned_full(1000));

        // unpin() before the pool has a size: empty pinned data stays where it is
        common_state_pool pool0(2, ggml_backend_cpu_buffer_type(), 2*1000);
        common_state_data b(ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(), 64));
        b.clear();
        pool0.unpin(b);
        t.assert_true("nothing taken", b.is_pinned() && pool0.n_free() == 0 && pool0.n_pinned() == 0);
        pool0.clear();
        t.assert_equal("no pinned buffer after clear", (size_t) 0, pool0.n_pinned());
    });

    t.test("state data in pinned memory", [](testing & t) {
        common_state_data a(ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(), 64));
        t.assert_true("pinned", a.is_pinned() && a.size() == 64);
        for (int i = 0; i < 64; i++) {
            a.data()[i] = (uint8_t) i;
        }

        common_state_data b = a;
        t.assert_true("a copy is pageable with the same bytes", !b.is_pinned() && b.size() == 64 && memcmp(a.data(), b.data(), 64) == 0);

        a.resize(32);
        t.assert_true("smaller in place", a.is_pinned() && a.size() == 32);
        a.resize(64);
        t.assert_true("back to the buffer size in place", a.is_pinned() && a.size() == 64 && a.data()[63] == 63);
        a.resize(100);
        t.assert_true("larger moves to pageable memory with the bytes", !a.is_pinned() && a.size() == 100 && a.data()[63] == 63);

        a.clear();
        t.assert_true("clear", a.empty());
    });

    t.test("hash", [](testing & t) {
        std::vector<uint8_t> v(1000);
        for (size_t i = 0; i < v.size(); i++) {
            v[i] = (uint8_t) (i*7);
        }
        common_state_hasher h(v.size());
        h.add(v.data(), 512);
        h.add(v.data() + 512, 488);
        t.assert_true("in parts the same as in one", h.get() == common_state_hash(v.data(), v.size()));
        v[999] ^= 1;
        t.assert_true("another byte, another hash", h.get() != common_state_hash(v.data(), v.size()));
    });
}

// --ready-settle
static void test_ready_settle(testing & t) {
    t.test("vmstat parse", [](testing & t) {
        std::vector<uint64_t> v;
        const bool ok = server_vmstat_parse("nr_free_pages 123\ncompact_migrate_scanned 10\npgscan_kswapd 5\npswpout 7\nbroken\npgmigrate_success 3\n", v);
        t.assert_true("found", ok);
        t.assert_true("the values in the order of the keys, 0 for a missing key", v == std::vector<uint64_t>({ 10, 0, 0, 5, 0, 3, 7 }));
        t.assert_true("no key", !server_vmstat_parse("nr_free_pages 1\nnr_zone_inactive_anon 2\n", v));
        t.assert_true("empty text", !server_vmstat_parse("", v));
    });

    // a clock of the test: sleep advances it, the counters are a function of it
    struct fake {
        int64_t t = 0;
        std::function<uint64_t(int64_t)> value;
        int n_read_ok = -1; // reads that succeed, -1: all

        server_settle_result run(int64_t max_ms, int64_t quiet_ms, int64_t poll_ms) {
            return server_settle(max_ms, quiet_ms, poll_ms,
                [this](std::vector<uint64_t> & v) {
                    if (n_read_ok == 0) {
                        return false;
                    }
                    if (n_read_ok > 0) {
                        n_read_ok--;
                    }
                    v.assign(server_vmstat_keys().size(), 0);
                    v[0] = value(t);
                    return true;
                },
                [this] { return t; },
                [this](int64_t ms) { t += ms; });
        }
    };

    t.test("quiet after the changes", [](testing & t) {
        fake f;
        f.value = [](int64_t t) { return (uint64_t) std::min<int64_t>(t, 1500) / 100; };
        const server_settle_result r = f.run(30000, 2000, 100);
        t.assert_true("readable and quiet", r.readable && r.quiet);
        t.assert_equal("2000 ms after the last change at 1500 ms", (int64_t) 3500, r.t_ms);
        t.assert_equal("one change per read until then", 15, r.n_changes);
        t.assert_true("first and last values", r.first[0] == 0 && r.last[0] == 15);
    });

    t.test("changes until the max", [](testing & t) {
        fake f;
        f.value = [](int64_t t) { return (uint64_t) t; };
        const server_settle_result r = f.run(30000, 2000, 100);
        t.assert_true("not quiet", r.readable && !r.quiet);
        t.assert_equal("ends at the max", (int64_t) 30000, r.t_ms);
        t.assert_equal("a change at each read", 300, r.n_changes);
    });

    t.test("quiet from the start", [](testing & t) {
        fake f;
        f.value = [](int64_t) { return (uint64_t) 42; };
        const server_settle_result r = f.run(30000, 2000, 100);
        t.assert_true("quiet after the quiet time", r.quiet && r.t_ms == 2000 && r.n_changes == 0);

        // a quiet time below the poll period is the step
        fake g;
        g.value = [](int64_t) { return (uint64_t) 42; };
        const server_settle_result r2 = g.run(30000, 50, 100);
        t.assert_true("step of the quiet time", r2.quiet && r2.t_ms == 50);
    });

    t.test("counters that cannot be read", [](testing & t) {
        fake f;
        f.value = [](int64_t t) { return (uint64_t) t; };
        f.n_read_ok = 0;
        const server_settle_result r = f.run(30000, 2000, 100);
        t.assert_true("no wait", !r.readable && !r.quiet && r.t_ms == 0 && f.t == 0);

        // a read fails after 5 reads: the wait ends there
        fake g;
        g.value = [](int64_t t) { return (uint64_t) t; };
        g.n_read_ok = 5;
        const server_settle_result r2 = g.run(30000, 2000, 100);
        t.assert_true("ends at the failed read", r2.readable && !r2.quiet && r2.t_ms == 500 && r2.n_changes == 4);
    });
}

// host.pcache_pool
static void test_server_block_pool(testing & t) {
    const size_t bs = server_block_pool::block_size;

    t.test("state memory in blocks", [&](testing & t) {
        auto pool = std::make_shared<server_block_pool>();

        server_state_mem a;
        t.assert_true("alloc", a.alloc(2*bs + 1, pool));
        t.assert_equal("size", 2*bs + 1, a.size());
        t.assert_equal("three new blocks", (size_t) 3, pool->n_new);

        server_state_mem b = std::move(a);
        t.assert_true("moved", a.empty() && b.size() == 2*bs + 1);

        b = server_state_mem();
        t.assert_equal("the blocks go back", 3*bs, pool->size_free());

        server_state_mem c;
        t.assert_true("alloc again", c.alloc(bs, pool));
        t.assert_equal("one block reused", (size_t) 1, pool->n_reused);
        t.assert_equal("no new block", (size_t) 3, pool->n_new);

        pool->trim(bs);
        t.assert_equal("trim", bs, pool->size_free());

        server_state_mem d;
        t.assert_true("without a pool", d.alloc(100, nullptr) && d.size() == 100);
    });

    t.test("the free blocks and the states stay within the limit", [&](testing & t) {
        auto pool = std::make_shared<server_block_pool>();
        const int32_t limit_mib = (int32_t) (4*bs/(1024*1024));
        server_prompt_cache cache(limit_mib, 0, pool);

        auto prompt = [](llama_token first, size_t n) {
            llama_tokens toks(n);
            for (size_t i = 0; i < n; i++) {
                toks[i] = first + (llama_token) i;
            }
            server_prompt res;
            res.tokens = server_tokens(toks, false);
            return res;
        };

        t.assert_true("state A of 2.5 blocks", cache.alloc(prompt(100, 10), 2*bs + bs/2, 0) != nullptr);
        t.assert_true("state B of 1 block", cache.alloc(prompt(200, 10), bs, 0) != nullptr);
        t.assert_equal("four new blocks", (size_t) 4, pool->n_new);

        cache.states.pop_front();
        cache.update();
        t.assert_equal("the blocks of A are free, within the limit", 3*bs, pool->size_free());

        t.assert_true("state C of 2 blocks", cache.alloc(prompt(300, 10), 2*bs, 0) != nullptr);
        t.assert_equal("C takes free blocks", (size_t) 2, pool->n_reused);
        t.assert_equal("no new block", (size_t) 4, pool->n_new);
        t.assert_equal("one free block left", bs, pool->size_free());

        // a state that needs the room of B and C: they go, their blocks are reused, the rest is freed down to the limit
        t.assert_true("state D of 4 blocks", cache.alloc(prompt(400, 10), 4*bs, 0) != nullptr);
        t.assert_equal("one state", (size_t) 1, cache.states.size());
        t.assert_equal("no new block for D", (size_t) 4, pool->n_new);
        t.assert_equal("no free block over the limit", (size_t) 0, pool->size_free());
    });

    t.test("the limit counts whole blocks of the states", [&](testing & t) {
        auto pool = std::make_shared<server_block_pool>();
        const int32_t limit_mib = (int32_t) (4*bs/(1024*1024));
        server_prompt_cache cache(limit_mib, 0, pool);

        auto prompt = [](llama_token first, size_t n) {
            llama_tokens toks(n);
            for (size_t i = 0; i < n; i++) {
                toks[i] = first + (llama_token) i;
            }
            server_prompt res;
            res.tokens = server_tokens(toks, false);
            return res;
        };

        t.assert_true("state X of half a block", cache.alloc(prompt(100, 10), bs/2, 0) != nullptr);
        t.assert_true("state Y of half a block", cache.alloc(prompt(200, 10), bs/2, 0) != nullptr);
        t.assert_true("state W of 3 blocks", cache.alloc(prompt(300, 10), 3*bs, 0) != nullptr);
        t.assert_equal("three states", (size_t) 3, cache.states.size());

        cache.states.pop_back();
        cache.update();
        t.assert_equal("X and Y hold 2 blocks, 2 free ones stay", 2*bs, pool->size_free());
    });
}

static void test_lora_helpers(testing & t) {
    // only pointer identity is used, never dereferenced
    auto * p0 = reinterpret_cast<llama_adapter_lora *>(0x10);
    auto * p1 = reinterpret_cast<llama_adapter_lora *>(0x20);

    auto make = [](llama_adapter_lora * ptr, float scale) {
        common_adapter_lora_info info;
        info.scale = scale;
        info.ptr   = ptr;
        return info;
    };

    t.test("parse_lora_request", [](testing & t) {
        auto res = parse_lora_request(json::array({
            json{{"id", 0}, {"scale", 0.5}},
            json{{"id", 2}, {"scale", 1.0}},
            json{{"id", 0}, {"scale", 0.25}}, // last one wins
        }));
        t.assert_equal("count", (size_t) 2, res.size());
        t.assert_equal("id 0", 0.25f, res.at(0));
        t.assert_equal("id 2", 1.0f,  res.at(2));

        auto defaults = parse_lora_request(json::array({json::object()}));
        t.assert_equal("default id/scale", 0.0f, defaults.at(-1));
    });

    t.test("are_lora_equal", [&](testing & t) {
        t.assert_true("both empty",   are_lora_equal({}, {}));
        t.assert_true("same",         are_lora_equal({make(p0, 1.0f)}, {make(p0, 1.0f)}));
        t.assert_true("diff scale",   !are_lora_equal({make(p0, 1.0f)}, {make(p0, 0.5f)}));
        t.assert_true("diff ptr",     !are_lora_equal({make(p0, 1.0f)}, {make(p1, 1.0f)}));
        t.assert_true("diff size",    !are_lora_equal({make(p0, 1.0f)}, {}));
    });

    t.test("lora_should_clear_cache", [&](testing & t) {
        // the adapter pointer is only read when the configs differ
        t.assert_true("both empty", !lora_should_clear_cache({}, {}));
        t.assert_true("same",       !lora_should_clear_cache({make(p0, 1.0f)}, {make(p0, 1.0f)}));
        t.assert_true("to no lora", lora_should_clear_cache({make(p0, 0.0f)}, {}));
    });

    t.test("lora_get_enabled_ids", [&](testing & t) {
        auto ids = lora_get_enabled_ids({make(p0, 0.0f), make(p1, 0.5f), make(p0, -1.0f), make(p1, 2.0f)});
        t.assert_true("ids", ids == std::vector<size_t>({1, 3}));
    });
}

//
// server_pipe
//

static void test_server_pipe(testing & t) {
    auto stop_now = []() { return true; };

    t.test("drain then eof", [](testing & t) {
        server_pipe<int> p;
        t.assert_true("write 1", p.write(1));
        t.assert_true("write 2", p.write(2));
        p.close_write();

        int v = 0;
        t.assert_true("read 1", p.read(v, nullptr) && v == 1);
        t.assert_true("read 2", p.read(v, nullptr) && v == 2);
        t.assert_true("eof", !p.read(v, nullptr));
    });

    t.test("broken pipe", [](testing & t) {
        server_pipe<int> p;
        p.close_read();
        t.assert_true("write fails", !p.write(1));
    });

    t.test("max_size drops oldest", [](testing & t) {
        server_pipe<int> p;
        p.max_size = 2;
        p.write(1);
        p.write(2);
        p.write(3);
        p.close_write();

        int v = 0;
        t.assert_true("read 2", p.read(v, nullptr) && v == 2);
        t.assert_true("read 3", p.read(v, nullptr) && v == 3);
        t.assert_true("eof", !p.read(v, nullptr));
    });

    t.test("queued data wins over should_stop", [&](testing & t) {
        server_pipe<int> p;
        p.write(1);
        int v = 0;
        t.assert_true("read", p.read(v, stop_now) && v == 1);
    });

    t.test("should_stop closes the pipe", [&](testing & t) {
        server_pipe<int> p;
        int v = 0;
        t.assert_true("read stopped", !p.read(v, stop_now));
        t.assert_true("write fails", !p.write(1));
    });

    t.test("should_stop as deadline keeps the pipe open", [&](testing & t) {
        server_pipe<int> p;
        int v = 0;
        t.assert_true("read stopped", !p.read(v, stop_now, /* close_on_stop */ false));
        t.assert_true("write ok", p.write(1));
        t.assert_true("read again", p.read(v, nullptr) && v == 1);
    });

    t.test("cross thread", [](testing & t) {
        constexpr int n = 1000;
        server_pipe<int> p;
        std::thread producer([&]() {
            for (int i = 0; i < n; i++) {
                int x = i;
                p.write(std::move(x));
            }
            p.close_write();
        });

        int v = 0;
        int count = 0;
        bool in_order = true;
        while (p.read(v, nullptr)) {
            in_order &= v == count;
            count++;
        }
        producer.join();

        t.assert_equal("count", n, count);
        t.assert_true("in order", in_order);
    });
}

//
// server_decision_escape_special_tokens
//

// "<|name|>" with U+00A6 in place of "|"
static std::string escaped(const std::string & name) {
    return "<\xC2\xA6" + name + "\xC2\xA6>";
}

static void test_decision_escape(testing & t) {
    t.test("cases", [](testing & t) {
        const std::vector<std::pair<std::string, std::string>> cases = {
            { "",                 ""                               },
            { "no tokens",        "no tokens"                      },
            { "<|im_start|>user", escaped("im_start") + "user"     },
            { "<|a_1|><|B|>",     escaped("a_1") + escaped("B")    },
            { "<|<|a|>",          "<|" + escaped("a")              },
            { "<|a|>|>",          escaped("a") + "|>"              },
            { "<||>",             "<||>"                           },
            { "<|a b|>",          "<|a b|>"                        },
            { "<|a|b|>",          "<|a|b|>"                        },
            { "<|caf\xC3\xA9|>",  "<|caf\xC3\xA9|>"                },
            { "<|abc",            "<|abc"                          },
        };
        for (const auto & [text, expected] : cases) {
            t.assert_equal(text, expected, server_decision_escape_special_tokens(text));
        }
    });

    // every string of up to 6 chars from "<|>a-" gives the text of the regex
    t.test("same as std::regex", [](testing & t) {
        static const std::regex re_special("<\\|([A-Za-z0-9_]+)\\|>");
        const std::string chars = "<|>a-";
        size_t n_strings = 0;
        size_t n_diff    = 0;
        for (size_t len = 0; len <= 6; len++) {
            size_t n = 1;
            for (size_t k = 0; k < len; k++) {
                n *= chars.size();
            }
            for (size_t idx = 0; idx < n; idx++) {
                std::string text;
                for (size_t k = 0, v = idx; k < len; k++, v /= chars.size()) {
                    text += chars[v % chars.size()];
                }
                if (server_decision_escape_special_tokens(text) != std::regex_replace(text, re_special, "<\xC2\xA6$1\xC2\xA6>")) {
                    n_diff++;
                }
                n_strings++;
            }
        }
        t.assert_equal("strings that differ, of " + std::to_string(n_strings), (size_t) 0, n_diff);
    });

    // std::regex overflowed the stack on these
    t.test("long input", [](testing & t) {
        const std::string name(1000000, 'a');
        t.assert_true("not closed", server_decision_escape_special_tokens("<|" + name) == "<|" + name);
        t.assert_true("closed", server_decision_escape_special_tokens("<|" + name + "|>") == escaped(name));
    });
}

static void test_rerank_template(testing & t) {
    struct test_case {
        const char * name;
        std::string tmpl;
        std::string query;
        std::string doc;
        std::string expected;
    };
    const test_case cases[] = {
        {"plain inputs", "Q: {query}\nD: {document}", "query", "doc", "Q: query\nD: doc"},
        {"document placeholder in query", "Q: {query}\nD: {document}", "Explain {document}.", "doc", "Q: Explain {document}.\nD: doc"},
        {"query placeholder in query", "{query}|{document}", "{query}", "doc", "{query}|doc"},
        {"placeholders in both inputs", "{query}|{document}", "{query} {document}", "{query} {document}", "{query} {document}|{query} {document}"},
        {"repeated placeholders", "{query}|{document}|{query}|{document}", "{document}", "doc", "{document}|doc|{document}|doc"},
        {"adjacent reversed placeholders", "{document}{query}", "query", "doc", "docquery"},
        {"query only", "{query}", "{document}", "doc", "{document}"},
        {"document only", "{document}", "query", "{query}", "{query}"},
        {"no placeholders", "fixed", "{document}", "{query}", "fixed"},
        {"unknown and incomplete placeholders", "{unknown}|{query}|{document}|{query", "query", "doc", "{unknown}|query|doc|{query"},
        {"nested braces", "{{query}}|{{document}}", "query", "doc", "{query}|{doc}"},
        {"placeholder formed at boundary", "{query}ument}", "{doc", "doc", "{document}"},
        {"empty inputs", "Q: {query}\nD: {document}", "", "", "Q: \nD: "},
        {"empty template", "", "query", "doc", ""},
    };
    for (const auto & test : cases) {
        t.assert_equal(test.name, test.expected, format_rerank_template(test.tmpl, test.query, test.doc));
    }
}

//
// server_decision_context::format_answer, 2 class scores (minicpm-ocr-jev)
//

static void test_decision_class_scores(testing & t) {
    server_decision_context ctx;
    ctx.type = COMMON_DECISION_TYPE_MINICPM_OCR_JEV;

    const server_decision_question choice = {"q", SERVER_DECISION_QUESTION_CHOICE, json(), {{"0", json()}, {"1", json()}}};
    const server_decision_question noul   = {"q", SERVER_DECISION_QUESTION_NOUL,   json(), {{"false", json()}, {"true", json()}}};

    const std::vector<std::pair<float, float>> cases = {
        {0.0f, 0.0f}, {-1.5f, 2.25f}, {3.0f, -0.5f}, {80.0f, -80.0f}, {1000.0f, 1001.0f},
    };
    for (const auto & [z0, z1] : cases) {
        const double p1  = 1.0 / (1.0 + std::exp((double) z0 - (double) z1));
        const json   a   = ctx.format_answer(choice, {{z0, z1}});
        const double ap0 = a.at("probabilities").at("0").get<double>();
        const double ap1 = a.at("probabilities").at("1").get<double>();
        t.assert_true("p1", std::fabs(ap1 - p1) <= 1e-6);
        t.assert_true("sum", std::fabs(ap0 + ap1 - 1.0) <= 1e-9);
        // a tie picks the first class
        t.assert_equal("choice", std::string(z1 > z0 ? "1" : "0"), a.at("choice").get<std::string>());
        t.assert_true("confidence", std::fabs(a.at("confidence").get<double>() - (2.0 * std::max(ap0, ap1) - 1.0)) <= 1e-9);

        const json n = ctx.format_answer(noul, {{z0, z1}});
        t.assert_true("noul is p1", n.at("noul").get<double>() == ap1);
    }

    for (const float bad : {std::nanf(""), INFINITY}) {
        bool thrown = false;
        try {
            ctx.format_answer(choice, {{bad, 0.0f}});
        } catch (const std::exception &) {
            thrown = true;
        }
        t.assert_true("nan or +inf", thrown);
    }
}

//
// server_decision_context::parse_questions / parse_state, the request checks of minicpm-ocr-jev
//

static void test_decision_ocr_jev_validation(testing & t) {
    server_decision_context ctx;
    ctx.type = COMMON_DECISION_TYPE_MINICPM_OCR_JEV;

    // only base64-decoded, the image itself is not parsed here
    const std::string image = "data:image/png;base64,AAAA";

    const json choice = {
        {"type",     "choice"},
        {"criteria", json{{"0", nullptr}, {"1", nullptr}}},
    };
    const auto questions_of = [](const json & question) {
        return json{{"state", "some OCR text"}, {"questions", json{{"q", question}}}};
    };
    const auto files_of = [&](size_t n) {
        json files = json::array();
        for (size_t i = 0; i < n; i++) {
            files.push_back(image);
        }
        return json{{"state", "some OCR text"}, {"files", files}};
    };

    const auto reject_questions = [&](const char * name, const json & body, const std::string & expected) {
        std::string error;
        try {
            ctx.parse_questions(body, false);
        } catch (const std::invalid_argument & e) {
            error = e.what();
        }
        t.assert_true(std::string(name) + ": " + error, error.find(expected) != std::string::npos);
    };
    const auto reject_state = [&](const char * name, const json & body, const std::string & expected) {
        std::vector<raw_buffer> files;
        std::string error;
        try {
            ctx.parse_state(body, files);
        } catch (const std::invalid_argument & e) {
            error = e.what();
        }
        t.assert_true(std::string(name) + ": " + error, error.find(expected) != std::string::npos);
    };

    reject_state("state is text", {{"state", 42}}, "\"state\" must be the OCR text");

    // one fixed question, no instructions
    reject_questions("one question", {{"state", "x"}, {"questions", json{{"a", choice}, {"b", choice}}}},
        "answers exactly one question");
    reject_questions("no instructions",
        questions_of(json{{"type", "choice"}, {"instructions", "judge it"}, {"criteria", json{{"0", nullptr}, {"1", nullptr}}}}),
        "\"instructions\" is not used by this model");

    // the classes are fixed, so are the criteria
    reject_questions("criteria are the classes",
        questions_of(json{{"type", "choice"}, {"criteria", json{{"yes", nullptr}, {"no", nullptr}}}}),
        "\"criteria\" must be {\"0\": null, \"1\": null}");
    reject_questions("noul without criteria",
        questions_of(json{{"type", "noul"}, {"criteria", json{{"false", "no"}, {"true", "yes"}}}}),
        "\"criteria\" is not supported for a noul question");
    reject_questions("choice or noul only",
        questions_of(json{{"type", "score"}, {"criteria", json::array({"low", "high"})}}),
        "only choice and noul questions are supported");

    // the prompt has the original image, then the one rendered from the OCR text
    reject_state("two images", files_of(1), "this model needs exactly 2 images");
    reject_state("two images, three given", files_of(3), "this model needs exactly 2 images");
}

// server_decision_context: the recursive functions stop at RECURSIVE_LIMIT
//

static void test_decision_depth(testing & t) {
    const auto prepare = [](size_t depth) {
        server_decision_context ctx;
        ctx.type = COMMON_DECISION_TYPE_H2O_LIGHTNING; // the state goes through decision_py_dump
        std::string error;
        try {
            ctx.prepare_state(json::parse(std::string(depth, '[') + std::string(depth, ']')));
        } catch (const std::invalid_argument & e) {
            error = e.what();
        }
        return error;
    };
    t.test("state at the limit", [&](testing & t) {
        const std::string error = prepare(128);
        t.assert_true("accepted: " + error, error.empty());
    });
    t.test("deep state", [&](testing & t) {
        const std::string error = prepare(1000);
        t.assert_true("rejected as nested: " + error, error.find("nested more than 128 levels deep") != std::string::npos);
    });
}

// DRY sequence breakers
//

static void test_dry_sequence_breakers(testing & t) {
    common_params params_base;

    const auto eval = [&](const json & data) {
        return server_schema::eval_llama_cmpl_schema(nullptr, params_base, {}, data);
    };

    {
        json data;
        data["dry_sequence_breakers"] = json::array({"ab", "ab", "cd", "ab"});
        const auto params = eval(data);
        const std::vector<std::string> expected = {"ab", "cd"};
        t.assert_true("duplicates removed, order kept", params.sampling.dry_sequence_breakers == expected);
    }

    {
        std::vector<std::string> many;
        for (int i = 0; i <= LLAMA_DRY_MAX_SEQ_BREAKERS; ++i) {
            many.push_back("b" + std::to_string(i));
        }
        json data;
        data["dry_sequence_breakers"] = many;

        bool thrown = false;
        try {
            eval(data);
        } catch (const std::exception &) {
            thrown = true;
        }
        t.assert_true("more than the cap is rejected", thrown);
    }
}

static void test_stop_strings(testing & t) {
    common_params params_base;

    const auto eval = [&](const json & data) {
        return server_schema::eval_llama_cmpl_schema(nullptr, params_base, {}, data);
    };

    {
        json data;
        data["stop"] = "";
        t.assert_true("empty string is ignored", eval(data).antiprompt.empty());
    }

    {
        json data;
        data["stop"] = json::array({""});
        t.assert_true("empty string in array is ignored", eval(data).antiprompt.empty());
    }

    {
        json data;
        data["stop"] = json::array({"", "zzz"});
        const std::vector<std::string> expected = {"zzz"};
        t.assert_true("only non-empty strings are kept", eval(data).antiprompt == expected);
    }

    {
        params_base.antiprompt = {"User:"};
        json data;
        data["stop"] = json::array({""});
        const std::vector<std::string> expected = {"User:"};
        t.assert_true("falls back to CLI defaults", eval(data).antiprompt == expected);
    }
}

//
// glob_match
//

static void test_glob_match(testing & t) {
    t.test("patterns", [](testing & t) {
        t.assert_true("literal", glob_match("src/main.cpp", "src/main.cpp"));
        t.assert_true("star", glob_match("src/*.cpp", "src/main.cpp"));
        t.assert_true("star stops at /", !glob_match("*.cpp", "src/main.cpp"));
        t.assert_true("double star", glob_match("**/*.cpp", "a/b/c/main.cpp"));
        t.assert_true("double star at end", glob_match("src/**", "src/a/b"));
        t.assert_true("question mark", glob_match("ma?n.cpp", "main.cpp"));
        t.assert_true("question mark not /", !glob_match("a?b", "a/b"));
        t.assert_true("class", glob_match("[a-c]x", "bx"));
        t.assert_true("negated class", !glob_match("[!a-c]x", "bx"));
        t.assert_true("unclosed class", glob_match("[ab", "[ab"));
        t.assert_true("mismatch", !glob_match("main.cpp", "main.c"));
    });
    t.test("long input", [](testing & t) {
        const std::string path(100000, 'a');
        t.assert_true("long literal", glob_match(path, path));
        t.assert_true("long path", glob_match("**", path));
        t.assert_true("too many wildcards", !glob_match(std::string(1000, '*'), "a"));
    });
}

//
// OpenAI speech API
//

static void test_speech_convert(testing & t) {
    const json base = {{"model", "tts"}, {"input", "Hello"}, {"voice", "alba"}};

    auto with = [&](const char * key, const json & value) {
        json body = base;
        body[key] = value;
        return body;
    };
    auto rejected = [&](const char * key, const json & value) {
        try {
            convert_speech_to_tts(with(key, value));
        } catch (const std::invalid_argument &) {
            return true;
        }
        return false;
    };

    // defaults
    json out = convert_speech_to_tts(base);
    t.assert_equal("input kept",        std::string("Hello"), out.at("input").get<std::string>());
    t.assert_equal("voice kept",        std::string("alba"),  out.at("voice").get<std::string>());
    t.assert_equal("default format",    std::string("wav"),   out.at("response_format").get<std::string>());
    t.assert_true ("no stream",         !out.contains("stream"));

    // response_format
    out = convert_speech_to_tts(with("response_format", "wav"));
    t.assert_equal("wav",               std::string("wav"),   out.at("response_format").get<std::string>());
    out = convert_speech_to_tts(with("response_format", "pcm"));
    t.assert_equal("pcm is 16-bit",     std::string("pcm16"), out.at("response_format").get<std::string>());
    for (const char * format : {"mp3", "opus", "aac", "flac", "pcm16"}) {
        t.assert_true(std::string("rejects ") + format, rejected("response_format", format));
    }

    // custom voice
    out = convert_speech_to_tts(with("voice", json{{"id", "voice_1234"}}));
    t.assert_equal("voice object",      std::string("voice_1234"), out.at("voice").get<std::string>());

    // stream_format
    out = convert_speech_to_tts(with("stream_format", "audio"));
    t.assert_true ("audio streams",     out.at("stream").get<bool>());
    t.assert_true ("rejects sse",       rejected("stream_format", "sse"));

    // speed is forwarded, the model decides whether it is supported
    out = convert_speech_to_tts(with("speed", 1.5));
    t.assert_equal("speed forwarded",   1.5, out.at("speed").get<double>());

    // instructions are ignored
    t.assert_true ("instructions",      !rejected("instructions", "whisper"));
}

static void test_pcm_f32_to_s16(testing & t) {
    auto sample = [](const std::string & bytes, size_t i) {
        int16_t v;
        memcpy(&v, bytes.data() + i * sizeof(v), sizeof(v));
        return (int) v;
    };

    const std::vector<float> samples = {0.0f, 1.0f, -1.0f, 0.5f, 2.0f, -2.0f};
    const std::string bytes = pcm_f32_to_s16(samples.data(), samples.size());
    t.assert_equal("size",           (size_t) 12, bytes.size());
    t.assert_equal("zero",           0,      sample(bytes, 0));
    t.assert_equal("max",            32767,  sample(bytes, 1));
    t.assert_equal("min",            -32767, sample(bytes, 2));
    t.assert_equal("rounds",         16384,  sample(bytes, 3));
    t.assert_equal("clamps above",   32767,  sample(bytes, 4));
    t.assert_equal("clamps below",   -32767, sample(bytes, 5));
    t.assert_true ("empty",          pcm_f32_to_s16(nullptr, 0).empty());
}

static void test_queue_cancel_order(testing & t) {
    auto dispatch_order = [](const std::vector<int> & posted) {
        server_queue q;
        std::vector<int> handled;
        std::mutex mutex;
        std::condition_variable cv;
        int declined = -1;
        constexpr int cancel = 30;
        q.on_new_task([&](server_task && task, bool yielding) {
            if (yielding) {
                std::lock_guard<std::mutex> lock(mutex);
                declined = task.id;
                cv.notify_one();
                return false;
            }
            handled.push_back(task.id);
            if (handled.size() == posted.size()) {
                q.terminate();
            }
            return true;
        });
        q.on_update_slots([&] {
            q.yield_to_queue([&] {
                for (int id : posted) {
                    server_task task(id == cancel ? SERVER_TASK_TYPE_CANCEL : SERVER_TASK_TYPE_COMPLETION);
                    task.id = id;
                    task.id_target = id == cancel ? 10 : -1;
                    q.post(std::move(task), id == cancel);
                    // Make arrival order deterministic even when cancel is posted to the front.
                    std::unique_lock<std::mutex> lock(mutex);
                    if (!cv.wait_for(lock, std::chrono::seconds(5), [&] { return declined == id; })) {
                        q.terminate();
                        return;
                    }
                }
            });
        });
        q.start_loop();
        return handled;
    };
    const std::vector<int> cancel_first = {30, 21, 22};
    const std::vector<int> no_cancel = {21, 22};
    t.assert_true("retry before cancel", dispatch_order({21, 22, 30}) == cancel_first);
    t.assert_true("cancel before retry", dispatch_order(cancel_first) == cancel_first);
    t.assert_true("normal FIFO", dispatch_order(no_cancel) == no_cancel);
}

// server_response::send() says whether the result went into the queue: only for an id that a reader waits for
static void test_server_response_send(testing & t) {
    auto err = [](int id) {
        auto res = std::make_unique<server_task_result_error>();
        res->id      = id;
        res->err_msg = "e" + std::to_string(id);
        return res;
    };
    server_response r;
    r.add_waiting_task_id(7);
    r.add_waiting_task_id(9);
    r.remove_waiting_task_id(9); // a reader that unregistered (e.g. after an earlier error of its group)
    const bool sent7 = r.send(err(7));
    const bool sent8 = r.send(err(8)); // never registered
    const bool sent9 = r.send(err(9));
    t.assert_true("send to a waiting id: true", sent7);
    t.assert_true("send to an id that was never registered: false", !sent8);
    t.assert_true("send to an id whose reader unregistered: false", !sent9);
    auto got7 = r.recv_with_timeout({ 7 }, 0);
    auto got8 = r.recv_with_timeout({ 8 }, 0);
    auto got9 = r.recv_with_timeout({ 9 }, 0);
    t.assert_true("the queue holds the result of the waiting id only", got7 && got7->id == 7 && !got8 && !got9);
}

// server_response::stop_readers(): a reader gets the results already queued, then an error at once instead of waiting for its client
// (the predicate below stands for a client that stays connected; it gives up after 5 s so that a reader that is not woken fails, not hangs)
static void test_server_response_stop_readers(testing & t) {
    server_queue    q;
    server_response r;
    const auto t_end = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    const auto connected = [&]() { return std::chrono::steady_clock::now() >= t_end; };
    auto post = [&](server_response_reader & rd) {
        server_task task(SERVER_TASK_TYPE_COMPLETION);
        task.id = q.get_new_id();
        rd.post_task(std::move(task)); // the queue has no loop: no result comes for it
        return *rd.id_tasks.begin();
    };
    auto is_stop_err = [](const server_task_result_ptr & res) {
        auto * e = dynamic_cast<server_task_result_error *>(res.get());
        return e != nullptr && e->err_type == ERROR_TYPE_UNAVAILABLE && e->err_msg == "the server stopped before this request ended";
    };

    server_response_reader rd1(q, r, 1);
    server_response_reader rd2(q, r, 1);
    server_response_reader rd3(q, r, 1);
    const int id1 = post(rd1);
    post(rd2);
    post(rd3);
    auto res1 = std::make_unique<server_task_result_slot_erase>();
    res1->id = id1;
    const bool queued = r.send(std::move(res1));

    // rd3 reads in another thread, started before the stop (it may or may not be inside its wait yet)
    std::atomic<bool> waiting{false};
    server_task_result_ptr got3;
    std::thread th([&]() {
        waiting = true;
        got3 = rd3.next(connected);
    });
    while (!waiting) {
        std::this_thread::yield();
    }
    r.stop_readers();
    th.join();
    auto got1 = rd1.next(connected);
    auto got2 = rd2.next(connected);
    t.assert_true("the result queued before the stop comes first", queued && got1 && !got1->is_error() && got1->id == id1);
    t.assert_true("a reader that reads after the stop gets the error, not the end of its wait", is_stop_err(got2));
    t.assert_true("a reader in another thread, started before the stop, gets the error", is_stop_err(got3));
    t.assert_true("readers_stopped() says so", r.readers_stopped());
}

// server_response_reader::next(): a final result sent after a poll that timed out and before the stop of the readers is returned - not
// replaced by the error of the stop, not erased by it. The predicate runs in that window (after the poll, before the reader looks at the
// stop): its first call sends the result and stops the readers; it gives up after 3 calls, so a reader that never returns it fails
static void test_server_response_stop_window(testing & t) {
    server_queue    q;
    server_response r;
    server_response_reader rd(q, r, 0); // polls of 0 s: each poll times out at once
    server_task task(SERVER_TASK_TYPE_COMPLETION);
    task.id = q.get_new_id();
    rd.post_task(std::move(task)); // the queue has no loop: only the result sent below comes
    const int id = *rd.id_tasks.begin();
    int  n_calls = 0;
    bool sent    = false;
    auto got = rd.next([&]() {
        if (n_calls++ == 0) {
            auto res = std::make_unique<server_task_result_slot_erase>();
            res->id = id;
            sent = r.send(std::move(res));
            r.stop_readers();
        }
        return n_calls > 3;
    });
    t.assert_true("the result is sent in the window (a reader waits for it)", sent);
    t.assert_true("next() returns the result sent in the window, not the error of the stop", got && !got->is_error() && got->id == id);
    auto again = r.recv_with_timeout({ id }, 0);
    t.assert_true("nothing of it is left in the queue (it was returned once)", again == nullptr);
}

// the test points of a queue (server_queue::on_test_point) and the events of a test, in order. A wait gives up after 5 s: it adds the
// event "timeout <what>" and returns false; every test checks that no wait timed out
// note: the test points come with the queue mutex held: never call the queue while holding this mutex
struct queue_trace {
    std::mutex               mutex;
    std::condition_variable  cv;
    std::vector<std::string> events;

    void add(const std::string & e) {
        std::lock_guard<std::mutex> lock(mutex);
        events.push_back(e);
        cv.notify_all();
    }

    // true once pred(events) holds
    bool wait(const std::string & what, const std::function<bool(const std::vector<std::string> &)> & pred) {
        std::unique_lock<std::mutex> lock(mutex);
        if (cv.wait_for(lock, std::chrono::seconds(5), [&] { return pred(events); })) {
            return true;
        }
        events.push_back("timeout " + what);
        cv.notify_all();
        return false;
    }

    // true once e was added n times
    bool wait(const std::string & e, int n = 1) {
        return wait(e, [&](const std::vector<std::string> & ev) { return std::count(ev.begin(), ev.end(), e) >= n; });
    }

    std::vector<std::string> get() {
        std::lock_guard<std::mutex> lock(mutex);
        return events;
    }

    // the waits that timed out, empty when none did
    std::string timeouts() {
        std::lock_guard<std::mutex> lock(mutex);
        std::string res;
        for (const auto & e : events) {
            if (e.rfind("timeout ", 0) == 0) {
                res += (res.empty() ? "" : ", ") + e;
            }
        }
        return res;
    }
};

// the number of events before the first e (all of them without e) that start with prefix
static int count_before(const std::vector<std::string> & ev, const std::string & e, const std::string & prefix) {
    int n = 0;
    for (const auto & x : ev) {
        if (x == e) {
            break;
        }
        n += x.rfind(prefix, 0) == 0;
    }
    return n;
}

static bool starts_with_events(const std::vector<std::string> & ev, const std::vector<std::string> & head) {
    return ev.size() >= head.size() && std::equal(head.begin(), head.end(), ev.begin());
}

// a line before each arm, so that an abort shows the arm
static void arm_line(const char * test, const char * arm) {
    printf("%s: arm %s\n", test, arm);
    fflush(stdout);
}

// pause_yield(): the worker ends its current task before fn runs, takes no task while fn runs, and takes tasks again after it
static void test_queue_pause_yield(testing & t) {
    server_queue q;
    queue_trace  tr;
    bool done   = false;
    bool paused = false;
    q.on_test_point([&](const char * p) { tr.add(p); });
    q.on_new_task([&](server_task && task, bool /*yielding*/) {
        if (task.id == 1) {
            tr.add("task 1 start");
            // task 1 ends only after pause_yield() asked the worker to stop
            tr.add(tr.wait("pause") ? "task 1 end" : "task 1 end (no pause request)");
            return true;
        }
        tr.add("task " + std::to_string(task.id));
        return true;
    });
    q.on_update_slots([&] {
        if (done) {
            return;
        }
        done = true;
        q.yield_to_queue([&] {
            server_task task1(SERVER_TASK_TYPE_METRICS);
            task1.id = 1;
            q.post(std::move(task1));
            if (!tr.wait("task 1 start")) {
                return;
            }
            paused = q.pause_yield([&] {
                tr.add("fn start");
                server_task task2(SERVER_TASK_TYPE_METRICS);
                task2.id = 2;
                q.post(std::move(task2));
                tr.add("fn end");
            });
            tr.wait("task 2");
        });
        q.terminate();
    });
    q.start_loop();
    const std::vector<std::string> expected = { "task 1 start", "pause", "task 1 end", "idle", "fn start", "fn end", "task 2", "idle" };
    t.assert_true("paused", paused);
    t.assert_true("worker idle while fn runs, then yielding again", tr.get() == expected);
    t.assert_equal("no wait timed out", std::string(), tr.timeouts());
}

// pause_yield() with a backlog: the worker stops after its current task, not after the queue is empty
static void test_queue_pause_backlog(testing & t) {
    server_queue q;
    queue_trace  tr;
    bool done   = false;
    bool paused = false;
    constexpr int n_tasks = 20;
    q.on_test_point([&](const char * p) { tr.add(p); });
    q.on_new_task([&](server_task && task, bool /*yielding*/) {
        tr.add("start " + std::to_string(task.id));
        if (task.id == 100) {
            // the first task ends only after pause_yield() asked the worker to stop
            tr.wait("pause");
        }
        tr.add("end " + std::to_string(task.id));
        return true;
    });
    q.on_update_slots([&] {
        if (done) {
            return;
        }
        done = true;
        q.yield_to_queue([&] {
            for (int i = 0; i < n_tasks; i++) {
                server_task task(SERVER_TASK_TYPE_METRICS);
                task.id = 100 + i;
                q.post(std::move(task));
            }
            if (!tr.wait("start 100")) {
                return;
            }
            paused = q.pause_yield([&] {
                // at once when the worker stopped; a worker that goes on (a wrong pause) starts the next task
                tr.wait("idle or a second start", [](const std::vector<std::string> & ev) {
                    return std::count(ev.begin(), ev.end(), "idle") >= 1 || count_before(ev, "", "start ") >= 2;
                });
                tr.add("fn start");
                tr.add("fn end");
            });
            tr.wait("every task done", [](const std::vector<std::string> & ev) { return count_before(ev, "", "end ") == n_tasks; });
        });
        q.terminate();
    });
    q.start_loop();
    const auto ev = tr.get();
    // the starts from the pause request to the end of fn
    int n_in_fn = 0;
    {
        const auto ip = std::find(ev.begin(), ev.end(), "pause");
        const auto ie = std::find(ev.begin(), ev.end(), "fn end");
        for (auto it = ip; ip != ev.end() && ie != ev.end() && it < ie; ++it) {
            n_in_fn += it->rfind("start ", 0) == 0;
        }
        n_in_fn = ip == ev.end() || ie == ev.end() || ie < ip ? -1 : n_in_fn;
    }
    t.assert_true("paused", paused);
    t.assert_true("the worker is idle when fn starts", count_before(ev, "fn start", "idle") == 1);
    t.assert_true("the worker stopped after its current task: one task started and done when fn starts",
            count_before(ev, "fn start", "start ") == 1 && count_before(ev, "fn start", "end ") == 1);
    t.assert_true("no task started from the pause request to the end of fn", n_in_fn == 0);
    t.assert_true("every task done after the pause", count_before(ev, "", "end ") == n_tasks);
    t.assert_equal("no wait timed out", std::string(), tr.timeouts());
}

// pause_yield() and terminate(): no pause, fn does not run, no abort. Arm "during": the pause request comes first, the worker's task
// calls terminate() after it (the check after the wait); arm "entry": terminate() first, pause_yield() once the worker ended its yield
// (the check on entry). "terminate" is the request, recorded before the call (the worker can end its yield before terminate() returns)
static void test_queue_pause_shutdown(testing & t) {
    for (const bool entry : { false, true }) {
        const std::string arm = entry ? "entry" : "during";
        arm_line("queue_pause_shutdown", arm.c_str());
        server_queue q;
        queue_trace  tr;
        bool done   = false;
        bool ready  = false;
        bool paused = true;
        bool fn_ran = false;
        q.on_test_point([&](const char * p) { tr.add(p); });
        q.on_new_task([&](server_task && task, bool /*yielding*/) {
            if (task.id == 1) {
                tr.add("task 1 start");
                if (tr.wait("pause")) {
                    tr.add("terminate");
                    q.terminate();
                }
            }
            return true;
        });
        q.on_update_slots([&] {
            if (done) {
                return;
            }
            done = true;
            q.yield_to_queue([&] {
                if (entry) {
                    tr.add("terminate");
                    q.terminate();
                    ready = tr.wait("idle");
                } else {
                    server_task task1(SERVER_TASK_TYPE_METRICS);
                    task1.id = 1;
                    q.post(std::move(task1));
                    ready = tr.wait("task 1 start");
                }
                if (ready) {
                    paused = q.pause_yield([&] { fn_ran = true; });
                }
            });
            // the loop ends also when a wait timed out before the planned terminate() (a second call changes nothing)
            q.terminate();
        });
        q.start_loop();
        const std::vector<std::string> head = entry ? std::vector<std::string>{ "terminate", "idle" } :
                                                      std::vector<std::string>{ "task 1 start", "pause", "terminate", "idle" };
        t.assert_true("arm " + arm + ": the events come in the planned order", starts_with_events(tr.get(), head));
        t.assert_true("arm " + arm + ": no pause after terminate(), fn does not run", ready && !paused && !fn_ran);
        t.assert_equal("arm " + arm + ": no wait timed out", std::string(), tr.timeouts());
    }
}

// pause_yield() and a task that throws while yielding: no pause, fn does not run, the yield rethrows the exception of the task. Arm
// "during": the pause request comes first, the task throws after it; arm "entry": the task throws first, pause_yield() once the worker
// ended its yield with the exception kept
static void test_queue_pause_exception(testing & t) {
    for (const bool entry : { false, true }) {
        const std::string arm = entry ? "entry" : "during";
        arm_line("queue_pause_exception", arm.c_str());
        server_queue q;
        queue_trace  tr;
        bool done   = false;
        bool ready  = false;
        bool paused = true;
        bool fn_ran = false;
        std::string rethrown;
        q.on_test_point([&](const char * p) { tr.add(p); });
        q.on_new_task([&](server_task && task, bool yielding) -> bool {
            if (yielding && task.id == 1) {
                tr.add("task 1 start");
                if (entry || tr.wait("pause")) {
                    tr.add("throw");
                    throw std::runtime_error("task failed");
                }
            }
            return true;
        });
        q.on_update_slots([&] {
            if (done) {
                return;
            }
            done = true;
            try {
                q.yield_to_queue([&] {
                    server_task task(SERVER_TASK_TYPE_METRICS);
                    task.id = 1;
                    q.post(std::move(task));
                    ready = entry ? tr.wait("idle") : tr.wait("task 1 start");
                    if (ready) {
                        paused = q.pause_yield([&] { fn_ran = true; });
                    }
                });
            } catch (const std::exception & e) {
                rethrown = e.what();
            }
            q.terminate();
        });
        q.start_loop();
        const std::vector<std::string> head = entry ? std::vector<std::string>{ "task 1 start", "throw", "idle" } :
                                                      std::vector<std::string>{ "task 1 start", "pause", "throw", "idle" };
        t.assert_true("arm " + arm + ": the events come in the planned order", starts_with_events(tr.get(), head));
        t.assert_true("arm " + arm + ": no pause after the exception of a task, fn does not run", ready && !paused && !fn_ran);
        t.assert_equal("arm " + arm + ": the yield rethrows it", std::string("task failed"), rethrown);
        t.assert_equal("arm " + arm + ": no wait timed out", std::string(), tr.timeouts());
    }
}

// terminate() while fn runs: fn completes, the yield is not started again (a new yield would end with a second "idle"), the loop ends
static void test_queue_pause_terminate_in_fn(testing & t) {
    server_queue q;
    queue_trace  tr;
    bool done   = false;
    bool paused = false;
    q.on_test_point([&](const char * p) { tr.add(p); });
    q.on_new_task([&](server_task &&, bool) { return true; });
    q.on_update_slots([&] {
        if (done) {
            return;
        }
        done = true;
        q.yield_to_queue([&] {
            paused = q.pause_yield([&] {
                tr.add("fn");
                q.terminate();
            });
        });
        // the loop ends also when fn did not run (a second terminate() changes nothing)
        q.terminate();
    });
    q.start_loop();
    const std::vector<std::string> expected = { "pause", "idle", "fn" };
    t.assert_true("fn ran, the loop ended", paused);
    t.assert_true("the worker stopped before fn and ended one yield only (no new yield after terminate() in fn)", tr.get() == expected);
}

// tasks declined before a pause and a cancel posted during it: after the yield, each is processed once, the cancel first
static void test_queue_pause_declined(testing & t) {
    server_queue q;
    std::mutex mutex;
    std::condition_variable cv;
    bool done   = false;
    bool paused = false;
    bool seen8  = false;
    bool waited = true; // every wait ended in time
    std::vector<std::string> events;
    q.on_new_task([&](server_task && task, bool yielding) {
        std::lock_guard<std::mutex> lock(mutex);
        if (yielding && task.type != SERVER_TASK_TYPE_METRICS) {
            events.push_back("declined " + std::to_string(task.id));
            cv.notify_all();
            return false;
        }
        events.push_back((yielding ? "yield " : "main ") + std::to_string(task.id));
        seen8 = seen8 || task.id == 8;
        cv.notify_all();
        if (!yielding && std::count_if(events.begin(), events.end(), [](const std::string & e) { return e.rfind("main ", 0) == 0; }) == 2) {
            q.terminate();
        }
        return true;
    });
    q.on_update_slots([&] {
        if (done) {
            return;
        }
        done = true;
        q.yield_to_queue([&] {
            server_task task7(SERVER_TASK_TYPE_COMPLETION);
            task7.id = 7;
            q.post(std::move(task7));
            server_task task8(SERVER_TASK_TYPE_METRICS);
            task8.id = 8;
            q.post(std::move(task8));
            {
                std::unique_lock<std::mutex> lock(mutex);
                waited = cv.wait_for(lock, std::chrono::seconds(5), [&] { return seen8; }) && waited;
            }
            paused = q.pause_yield([&] {
                // the target of the cancel is no task of this queue: a cancel of task 7 would remove it
                server_task cancel(SERVER_TASK_TYPE_CANCEL);
                cancel.id        = 9;
                cancel.id_target = 70;
                q.post(std::move(cancel), true);
            });
            std::unique_lock<std::mutex> lock(mutex);
            waited = cv.wait_for(lock, std::chrono::seconds(5), [&] { return std::find(events.begin(), events.end(), "declined 9") != events.end(); }) && waited;
        });
    });
    // the loop ends after the second task of the main thread; a watchdog ends it after 10 s otherwise
    std::atomic<bool> finished(false);
    std::thread wd([&] {
        for (int i = 0; i < 1000 && !finished; i++) {
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        q.terminate();
    });
    q.start_loop();
    finished = true;
    wd.join();
    const std::vector<std::string> expected = { "declined 7", "yield 8", "declined 9", "main 9", "main 7" };
    t.assert_true("paused", paused);
    t.assert_true("declined and cancelled tasks are processed once after the yield, the cancel first", events == expected);
    t.assert_true("no wait timed out", waited);
}

#ifndef _WIN32
// the input monitor of a router child (server_monitor_lines) on a pipe. A router that holds the pipe open and sends nothing: the stop
// ends the wait (a child that ends after a fatal error does not depend on the router); the lines of one write up to the line that ends
// it; a line in two writes and a last line without a newline at the end of the input
static void test_server_monitor(testing & t) {
    // the monitor on the read end of a new pipe, in a thread; lines and the end under the mutex
    struct mon {
        int fd[2] = { -1, -1 };
        std::atomic<bool>        stop{false};
        std::mutex               mutex;
        std::condition_variable  cv;
        std::vector<std::string> lines;
        bool                     ended = false;
        server_monitor_end       end   = SERVER_MONITOR_EOF;
        std::thread              th;

        mon() {
            if (pipe(fd) != 0) {
                return;
            }
            th = std::thread([this] {
                const server_monitor_end e = server_monitor_lines(fd[0], stop, 50, [this](const std::string & l) {
                    std::lock_guard<std::mutex> lock(mutex);
                    lines.push_back(l);
                    cv.notify_all();
                    return l != "exit";
                });
                std::lock_guard<std::mutex> lock(mutex);
                end   = e;
                ended = true;
                cv.notify_all();
            });
        }

        bool put(const std::string & s) {
            return th.joinable() && write(fd[1], s.data(), s.size()) == (ssize_t) s.size();
        }

        void close_w() {
            if (fd[1] >= 0) {
                close(fd[1]);
                fd[1] = -1;
            }
        }

        // true once pred holds (with the mutex), at most 2 s
        bool wait(const std::function<bool()> & pred) {
            std::unique_lock<std::mutex> lock(mutex);
            return cv.wait_for(lock, std::chrono::seconds(2), pred);
        }

        ~mon() {
            close_w(); // a monitor that did not end sees the end of the input
            if (th.joinable()) {
                th.join();
            }
            if (fd[0] >= 0) {
                close(fd[0]);
            }
        }
    };
    {
        mon m;
        const bool seen  = m.put("hello\n") && m.wait([&] { return m.lines.size() == 1; });
        m.stop = true;
        const bool ended = m.wait([&] { return m.ended; });
        t.assert_true("quiet router: the monitor ends within 2 s of the stop", seen && ended);
        t.assert_true("quiet router: it ends by the stop, after the one line", ended && m.end == SERVER_MONITOR_STOP && m.lines == std::vector<std::string>{ "hello" });
    }
    {
        mon m;
        const bool ended = m.put("a\nb\nexit\nc\n") && m.wait([&] { return m.ended; });
        t.assert_true("the lines of one write, in order, up to the line that ends it", ended && m.end == SERVER_MONITOR_LINE &&
                m.lines == std::vector<std::string>{ "a", "b", "exit" });
    }
    {
        mon m;
        const bool wrote = m.put("par") && m.put("tial\nlast");
        m.close_w();
        const bool ended = wrote && m.wait([&] { return m.ended; });
        t.assert_true("a line in two writes and a last line without a newline, then the end of the input", ended && m.end == SERVER_MONITOR_EOF &&
                m.lines == std::vector<std::string>{ "partial", "last" });
    }
}
#endif

int main(int argc, char ** argv) {
    testing t;

    const char * verbose = getenv("LLAMA_TEST_VERBOSE");
    if (verbose) {
        t.verbose = std::string(verbose) == "1";
    }

    if (argc > 1) {
        t.set_filter(argv[1]);
    }

    t.test("queue_cancel_order", test_queue_cancel_order);
    t.test("server_response_send", test_server_response_send);
    t.test("server_response_stop_readers", test_server_response_stop_readers);
    t.test("server_response_stop_window", test_server_response_stop_window);
    t.test("queue_pause_yield", test_queue_pause_yield);
    t.test("queue_pause_backlog", test_queue_pause_backlog);
    t.test("queue_pause_shutdown", test_queue_pause_shutdown);
    t.test("queue_pause_exception", test_queue_pause_exception);
    t.test("queue_pause_declined", test_queue_pause_declined);
    t.test("queue_pause_terminate_in_fn", test_queue_pause_terminate_in_fn);
#ifndef _WIN32
    t.test("server_monitor", test_server_monitor);
#endif
    t.test("server_tokens", test_server_tokens);
    t.test("utf8",          test_utf8);
    t.test("sse",           test_sse);
    t.test("responses_created_at", test_responses_created_at);
    t.test("responses_reasoning_history", test_responses_reasoning_history);
    t.test("json_helpers",  test_json_helpers);
    t.test("lora_helpers",  test_lora_helpers);
    t.test("server_prompt_reuse", test_server_prompt_reuse);
    t.test("server_checkpoint_grid", test_server_checkpoint_grid);
    t.test("server_ckpt_kept", test_server_ckpt_kept);
    t.test("server_sched_split", test_server_sched_split);
    t.test("tokens_same_text", test_tokens_same_text);
    t.test("common_state_pool", test_common_state_pool);
    t.test("ready_settle", test_ready_settle);
    t.test("server_block_pool", test_server_block_pool);
    t.test("server_pipe",   test_server_pipe);
    t.test("decision_escape", test_decision_escape);
    t.test("rerank_template", test_rerank_template);
    t.test("decision_class_scores", test_decision_class_scores);
    t.test("decision_ocr_jev_validation", test_decision_ocr_jev_validation);
    t.test("decision_depth",  test_decision_depth);
    t.test("glob_match",      test_glob_match);
    t.test("dry_sequence_breakers", test_dry_sequence_breakers);
    t.test("stop_strings",    test_stop_strings);
    t.test("speech_convert",  test_speech_convert);
    t.test("pcm_f32_to_s16",  test_pcm_f32_to_s16);

    return t.summary();
}
