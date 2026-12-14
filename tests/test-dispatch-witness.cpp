// GGML_DISPATCH_WITNESS=1: the witness record of a ubatch is the line "DISPATCH_WITNESS llama id=N ..." before its graph compute and
// the line "DISPATCH_WITNESS llama-end id=N status=S" after it (the lines of the backend come between them). The end line is written on
// every exit of the compute: the status when it returns, "exception" when it throws. A failure of the witness itself (an allocation, a
// log callback that throws) never fails the ubatch: the record is then marked lost or has no end line, which a judge of the records
// refuses. One context on the CPU with a generated model (the checks do not depend on it), each case in a sequence of its own:
//   normal     a prompt of 40 tokens in ubatches of 16: 3 records, each opened and closed with status=0
//   abort      an abort callback stops the compute: the decode returns 2, the record is closed with status=1 (GGML_STATUS_ABORTED)
//   throw      an eval callback throws in the compute: the exception reaches the caller, the record is closed with status=exception
//   after      the next decode: its record is opened and closed with status=0
//   log-open   the log callback throws on the witness line: the decode returns 0, the record is "DISPATCH_WITNESS llama id=N lost" and
//              its end line with status=0
//   log-end    the log callback throws on the end line: the decode returns 0, the record has no end line
//   after-log  the next decode: its record is opened and closed with status=0
// With --off (GGML_DISPATCH_WITNESS set to another value than "1"): a decode and an eval callback that throws write no witness line.
//   test-dispatch-witness -m MODEL [--off]
#include "common.h"
#include "llama.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>
#include <stdexcept>
#include <string>
#include <vector>

static int n_check = 0;
static int n_fail  = 0;

static void check(bool ok, const std::string & what) {
    n_check++;
    printf("%s: %s\n", ok ? "OK  " : "FAIL", what.c_str());
    if (!ok) {
        n_fail++;
    }
}

// the witness lines that reached the log callback (without the newline), and the fault it injects: it throws std::bad_alloc once, on
// the next witness line that starts with throw_on
static std::vector<std::string> g_lines;
static const char *             g_throw_on = nullptr;
static int                      g_n_thrown = 0;

static void log_cb(ggml_log_level level, const char * text, void * /*user_data*/) {
    const char * w = strstr(text, "DISPATCH_WITNESS");
    if (w != nullptr) {
        if (g_throw_on != nullptr && strncmp(w, g_throw_on, strlen(g_throw_on)) == 0) {
            g_throw_on = nullptr;
            g_n_thrown++;
            throw std::bad_alloc();
        }
        std::string l(w);
        while (!l.empty() && (l.back() == '\n' || l.back() == '\r')) {
            l.pop_back();
        }
        g_lines.push_back(l);
        return;
    }
    if (level == GGML_LOG_LEVEL_ERROR || level == GGML_LOG_LEVEL_WARN) {
        fputs(text, stderr);
    }
}

static bool g_eval_throw = false;
static bool g_abort      = false;

static const char * eval_throw_text = "test-dispatch-witness: the eval callback throws";

static bool eval_cb(ggml_tensor * /*t*/, bool ask, void * /*user_data*/) {
    if (ask && g_eval_throw) {
        g_eval_throw = false;
        throw std::runtime_error(eval_throw_text);
    }
    return false;
}

static bool abort_cb(void * /*data*/) {
    return g_abort;
}

// one line of a record: 'o' "DISPATCH_WITNESS llama id=N <fields>" (every field of the line), 'l' "DISPATCH_WITNESS llama id=N lost",
// 'e' "DISPATCH_WITNESS llama-end id=N status=S"; anything else is '?'
struct wline {
    char               kind = '?';
    unsigned long long id   = 0;
    std::string        status;
};

static wline parse(const std::string & l) {
    static const char * fields[] = { " ctx=", " seq=", " pos=", " n=", " out=", " graph=", " replan=", " samplers=", " topo=", " place=",
                                     " nodes=", " bufs=" };
    wline w;
    const std::string po = "DISPATCH_WITNESS llama id=";
    const std::string pe = "DISPATCH_WITNESS llama-end id=";
    char * end = nullptr;
    if (l.compare(0, po.size(), po) == 0) {
        w.id = strtoull(l.c_str() + po.size(), &end, 10);
        if (end == l.c_str() + po.size()) {
            return wline();
        }
        const std::string rest(end);
        if (rest == " lost") {
            w.kind = 'l';
            return w;
        }
        for (const char * f : fields) {
            if (rest.find(f) == std::string::npos) {
                return wline();
            }
        }
        w.kind = 'o';
        return w;
    }
    if (l.compare(0, pe.size(), pe) == 0) {
        w.id = strtoull(l.c_str() + pe.size(), &end, 10);
        if (end == l.c_str() + pe.size() || strncmp(end, " status=", 8) != 0) {
            return wline();
        }
        w.status = end + 8;
        if (w.status.empty() || w.status.find(' ') != std::string::npos) {
            return wline();
        }
        w.kind = 'e';
        return w;
    }
    return w;
}

// the lines since `from` must be the records of `want`, in order: "o" an opened record, "l" a lost one, "e:S" an end line with status
// S of the record opened before it (same id); the records of a case have consecutive ids
static bool records(size_t from, const std::vector<std::string> & want, std::string & seen) {
    seen.clear();
    for (size_t i = from; i < g_lines.size(); ++i) {
        seen += (seen.empty() ? "" : " | ") + g_lines[i];
    }
    if (seen.empty()) {
        seen = "(no witness line)";
    }
    if (g_lines.size() - from != want.size()) {
        return false;
    }
    unsigned long long id_open = 0;
    bool have_open = false;
    for (size_t k = 0; k < want.size(); ++k) {
        const wline w = parse(g_lines[from + k]);
        const std::string & x = want[k];
        if (x == "o" || x == "l") {
            if (w.kind != x[0] || (have_open && w.id != id_open + 1)) {
                return false;
            }
            id_open   = w.id;
            have_open = true;
        } else {
            if (w.kind != 'e' || !have_open || w.id != id_open || "e:" + w.status != x) {
                return false;
            }
        }
    }
    return true;
}

// one decode of n tokens of sequence s from position pos (an output for the last one); rc, or the text of an exception
struct decode_result {
    int         rc = 0;
    bool        threw = false;
    std::string what;
};

static decode_result decode(llama_context * ctx, int n_vocab, llama_seq_id s, llama_pos & pos, int n) {
    decode_result r;
    common_batch b(ctx);
    for (int i = 0; i < n; ++i) {
        b.add((llama_token) (1 + (pos*7 + s*13) % (n_vocab - 1)), pos, s, i == n - 1);
        pos++;
    }
    try {
        r.rc = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b.get());
    } catch (const std::exception & e) {
        r.threw = true;
        r.what  = e.what();
    }
    return r;
}

static std::string describe(const decode_result & r) {
    return r.threw ? "exception \"" + r.what + "\"" : "rc " + std::to_string(r.rc);
}

int main(int argc, char ** argv) {
    std::string path;
    bool off = false;
    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "-m") && i + 1 < argc) {
            path = argv[++i];
        } else if (!strcmp(argv[i], "--off")) {
            off = true;
        } else {
            fprintf(stderr, "usage: %s -m MODEL [--off]\n", argv[0]);
            return 2;
        }
    }
    if (path.empty()) {
        fprintf(stderr, "usage: %s -m MODEL [--off]\n", argv[0]);
        return 2;
    }
    // the switch is read once per process: the run must have the setting of its mode
    const char * env = getenv("GGML_DISPATCH_WITNESS");
    const bool env_on = env != nullptr && strcmp(env, "1") == 0;
    if (off ? (env == nullptr || env_on) : !env_on) {
        fprintf(stderr, "%s: needs GGML_DISPATCH_WITNESS=1, or with --off another value (now: %s)\n", argv[0], env ? env : "unset");
        return 2;
    }

    llama_backend_init();
    llama_log_set(log_cb, nullptr);

    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(path.c_str(), mp);
    if (model == nullptr) {
        fprintf(stderr, "failed to load %s\n", path.c_str());
        return 2;
    }
    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx             = 512;
    cp.n_batch           = 64;
    cp.n_ubatch          = 16;
    cp.n_seq_max         = 4;
    cp.cb_eval           = eval_cb;
    cp.cb_eval_user_data = nullptr;
    llama_context * ctx = llama_init_from_model(model, cp);
    if (ctx == nullptr) {
        fprintf(stderr, "failed to create the context\n");
        llama_model_free(model);
        return 2;
    }
    llama_set_abort_callback(ctx, abort_cb, nullptr);

    llama_pos pos[4] = { 0, 0, 0, 0 };
    std::string seen;

    if (off) {
        size_t from = g_lines.size();
        decode_result r = decode(ctx, n_vocab, 0, pos[0], 8);
        check(!r.threw && r.rc == 0 && g_lines.size() == from,
              "x1 off-normal: 8 tokens: " + describe(r) + ", " + std::to_string(g_lines.size() - from) + " witness lines (want rc 0, 0)");

        from = g_lines.size();
        g_eval_throw = true;
        r = decode(ctx, n_vocab, 1, pos[1], 8);
        g_eval_throw = false;
        check(r.threw && r.what == eval_throw_text && g_lines.size() == from,
              "x2 off-throw: the eval callback throws: " + describe(r) + ", " + std::to_string(g_lines.size() - from) +
              " witness lines (want the exception, 0)");
    } else {
        size_t from = g_lines.size();
        decode_result r = decode(ctx, n_vocab, 0, pos[0], 40);
        bool ok = records(from, { "o", "e:0", "o", "e:0", "o", "e:0" }, seen);
        check(!r.threw && r.rc == 0 && ok, "w1 normal: 40 tokens: " + describe(r) + "; " + seen);

        from = g_lines.size();
        g_abort = true;
        r = decode(ctx, n_vocab, 1, pos[1], 8);
        g_abort = false;
        ok = records(from, { "o", "e:1" }, seen);
        check(!r.threw && r.rc == 2 && ok, "w2 abort: the abort callback stops the compute: " + describe(r) + "; " + seen);

        from = g_lines.size();
        g_eval_throw = true;
        r = decode(ctx, n_vocab, 2, pos[2], 8);
        g_eval_throw = false;
        ok = records(from, { "o", "e:exception" }, seen);
        check(r.threw && r.what == eval_throw_text && ok, "w3 throw: the eval callback throws: " + describe(r) + "; " + seen);

        from = g_lines.size();
        r = decode(ctx, n_vocab, 3, pos[3], 8);
        ok = records(from, { "o", "e:0" }, seen);
        check(!r.threw && r.rc == 0 && ok, "w4 after: " + describe(r) + "; " + seen);

        from = g_lines.size();
        g_n_thrown = 0;
        g_throw_on = "DISPATCH_WITNESS llama id=";
        r = decode(ctx, n_vocab, 3, pos[3], 8);
        g_throw_on = nullptr;
        ok = records(from, { "l", "e:0" }, seen);
        check(!r.threw && r.rc == 0 && ok && g_n_thrown == 1, "w5 log-open: the log callback throws on the witness line: " + describe(r) +
              ", " + std::to_string(g_n_thrown) + " thrown; " + seen);

        from = g_lines.size();
        g_n_thrown = 0;
        g_throw_on = "DISPATCH_WITNESS llama-end";
        r = decode(ctx, n_vocab, 3, pos[3], 8);
        g_throw_on = nullptr;
        ok = records(from, { "o" }, seen);
        check(!r.threw && r.rc == 0 && ok && g_n_thrown == 1, "w6 log-end: the log callback throws on the end line: " + describe(r) +
              ", " + std::to_string(g_n_thrown) + " thrown; " + seen);

        from = g_lines.size();
        r = decode(ctx, n_vocab, 3, pos[3], 8);
        ok = records(from, { "o", "e:0" }, seen);
        check(!r.threw && r.rc == 0 && ok, "w7 after-log: " + describe(r) + "; " + seen);
    }

    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();

    printf("test-dispatch-witness: %d checks, %d failed\n", n_check, n_fail);
    return n_fail == 0 ? 0 : 1;
}
