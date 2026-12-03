// host.tok_cache: a chat text gives the same tokens from the cache as from the tokenizer, the cache is used, keeps its limit and works from several threads

#include "llama.h"
#include "common.h"
#include "ggml-kperf.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

static void set_env(const char * name, const char * value) {
#ifdef _WIN32
    _putenv_s(name, value);
#else
    setenv(name, value, 1);
#endif
}

// numbers of the last trace line of the cache
struct trace_line {
    size_t hit = 0, miss = 0, entries = 0, bytes = 0, resets = 0;
    int n_lines = 0;
};

// the logger calls the callback from every thread that tokenizes
static std::mutex g_trace_mutex;
static trace_line g_trace_last;

static void log_callback(ggml_log_level, const char * text, void *) {
    trace_line cur;
    const char * p = strstr(text, "HOST_TOK_CACHE fragments hit ");
    if (p && sscanf(p, "HOST_TOK_CACHE fragments hit %zu miss %zu, bytes hit %*u of %*u, tokens %*u, cache %zu entries %zu bytes %zu resets",
                &cur.hit, &cur.miss, &cur.entries, &cur.bytes, &cur.resets) == 5) {
        std::lock_guard<std::mutex> lock(g_trace_mutex);
        cur.n_lines = g_trace_last.n_lines + 1;
        g_trace_last = cur;
    }
}

static trace_line last_trace() {
    std::lock_guard<std::mutex> lock(g_trace_mutex);
    return g_trace_last;
}

static std::string words(uint32_t seed, size_t n_chars) {
    static const char * list[] = { "the", "state", "of a", "slot", "42", "is_saved()", "before", "\n", "  return x[i];", "tokens,", "über", "行", "0x1f" };
    std::string text;
    for (uint32_t k = seed*2654435761u + 1; text.size() < n_chars; k = k*1664525u + 1013904223u) {
        text += list[(k >> 16) % (sizeof(list)/sizeof(list[0]))];
        text += ' ';
    }
    return text;
}

static std::string message(int i, size_t n_chars) {
    return "<|im_start|>" + std::string(i % 2 == 0 ? "user" : "assistant") + "\n" + words(i, n_chars) + "<|im_end|>\n";
}

int main(int argc, char ** argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s vocab-file\n", argv[0]);
        return 1;
    }

    // a small cache, so that the test reaches its limit: one entry takes at most a quarter of it
    constexpr size_t max_bytes = 256*1024;
    set_env("LLAMA_TOK_CACHE_MAX_BYTES", std::to_string(max_bytes).c_str());
    // every cache hit is compared with the tokenizer, a difference aborts
    set_env("LLAMA_TOK_CACHE_CHECK", "1");
    set_env("GGML_KPERF_TRACE", "host.tok_cache");

    int n_fail = 0;
    const auto check = [&](bool ok, const char * what) {
        printf("%s: %s\n", ok ? "OK  " : "FAIL", what);
        n_fail += !ok;
    };

    // with GGML_KPERF_OFF=host.tok_cache in the environment the test has nothing to check
    check(ggml_kperf_on(GGML_KPERF_HOST_TOK_CACHE) && ggml_kperf_trace(GGML_KPERF_HOST_TOK_CACHE), "the entry is on and traced");

    llama_backend_init();

    llama_model_params mparams = llama_model_default_params();
    mparams.vocab_only = true;
    llama_model * model = llama_model_load_from_file(argv[1], mparams);
    if (model == nullptr) {
        fprintf(stderr, "failed to load the vocab '%s'\n", argv[1]);
        return 1;
    }
    const llama_vocab * vocab = llama_model_get_vocab(model);

    llama_log_set(log_callback, nullptr);

    // messages of 20 to 2000 bytes: the short ones stay out of the cache
    std::vector<std::string> msgs;
    for (int i = 0; i < 40; ++i) {
        msgs.push_back(message(i, 20 + (i*397) % 1980));
    }
    std::string chat;
    for (const auto & m : msgs) {
        chat += m;
    }

    const llama_tokens first = common_tokenize(vocab, chat, true, true);
    const trace_line   tr1   = last_trace();
    const llama_tokens second = common_tokenize(vocab, chat, true, true);
    const trace_line   tr2    = last_trace();
    check(!first.empty() && first == second, "the same text gives the same tokens");
    check(tr1.n_lines == 1 && tr1.hit == 0 && tr1.miss > 30 && tr1.entries == tr1.miss, "the first call fills the cache");
    check(tr2.n_lines == 2 && tr2.hit == tr1.miss && tr2.miss == 0 && tr2.entries == tr1.entries && tr2.bytes == tr1.bytes, "the second call takes every fragment from the cache");

    // the tokens of a text are the tokens of its messages: a message ends with a special token
    llama_tokens parts;
    for (const auto & m : msgs) {
        const llama_tokens cur = common_tokenize(vocab, m, false, true);
        parts.insert(parts.end(), cur.begin(), cur.end());
    }
    const llama_tokens whole = common_tokenize(vocab, chat, false, true);
    check(parts == whole, "the tokens of the messages are the tokens of the chat");

    const std::string  grown   = chat + message(40, 700) + message(41, 30);
    const llama_tokens t_grown = common_tokenize(vocab, grown, true, true);
    check(t_grown.size() > first.size() && std::equal(first.begin(), first.end(), t_grown.begin()), "a longer chat starts with the tokens of the chat");
    check(last_trace().hit == tr1.miss && last_trace().miss == 1, "only the new long message is tokenized");

    // without special tokens the text is one fragment
    const std::string  head = chat.substr(0, 8000);
    const llama_tokens raw1 = common_tokenize(vocab, head, false, false);
    const llama_tokens raw2 = common_tokenize(vocab, head, false, false);
    check(raw1 == raw2 && raw1 != common_tokenize(vocab, head, false, true), "one fragment without special tokens");
    const llama_tokens raw3 = common_tokenize(vocab, head, false, false);
    check(raw3 == raw1 && last_trace().hit == 1 && last_trace().miss == 0, "it comes from the cache");

    // a fragment above a quarter of the limit stays out and does not empty the cache
    {
        const trace_line   before = last_trace();
        const std::string  big    = words(1000, max_bytes/4 + 1000);
        const llama_tokens b1     = common_tokenize(vocab, big, false, false);
        const trace_line   t_b1   = last_trace();
        const llama_tokens b2     = common_tokenize(vocab, big, false, false);
        check(b1 == b2 && t_b1.hit == 0 && t_b1.miss == 1 && last_trace().hit == 0 && last_trace().miss == 1, "a fragment above the entry limit is tokenized each time");
        check(last_trace().entries == before.entries && last_trace().bytes == before.bytes && last_trace().resets == before.resets, "it leaves the cache as it was");
    }

    // more fragments than the cache holds: it starts over and stays below its limit
    {
        const trace_line before = last_trace();
        size_t bytes_max = 0;
        for (int i = 0; i < 400; ++i) {
            common_tokenize(vocab, message(1000 + i, 1500), false, true);
            bytes_max = std::max(bytes_max, last_trace().bytes);
        }
        check(last_trace().resets > before.resets && bytes_max <= max_bytes && bytes_max > max_bytes/2, "the cache starts over at its limit");
        const llama_tokens again = common_tokenize(vocab, chat, true, true);
        check(again == first, "the chat has the same tokens after that");
    }

    {
        std::vector<std::string>  texts(8);
        std::vector<llama_tokens> res(8);
        std::vector<std::thread>  threads;
        const int n_lines = last_trace().n_lines;
        for (size_t t = 0; t < res.size(); ++t) {
            threads.emplace_back([&, t]() {
                for (int r = 0; r < 20; ++r) {
                    texts[t] = t % 2 == 0 ? grown : chat + message(100 + (int) t*20 + r, 500);
                    res[t]   = common_tokenize(vocab, texts[t], true, true);
                }
            });
        }
        for (auto & th : threads) {
            th.join();
        }
        bool ok = last_trace().n_lines == n_lines + 8*20;
        for (size_t t = 0; t < res.size(); ++t) {
            ok = ok && (t % 2 == 0 ? res[t] == t_grown : res[t] == common_tokenize(vocab, texts[t], true, true) && res[t].size() > first.size());
        }
        check(ok, "8 threads");
    }

    llama_log_set(nullptr, nullptr);
    llama_model_free(model);
    llama_backend_free();

    printf("%s\n", n_fail == 0 ? "all cases passed" : "some cases failed");
    return n_fail == 0 ? 0 : 1;
}
