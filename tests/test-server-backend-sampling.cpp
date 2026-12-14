// Backend sampling of the target with --sched-invariant: a backend sampler of a slot is in the graph of every ubatch of the target
// context (build_sampling), so the sampler of one request would change the graph of another request decoded with it. With the switch
// the server refuses a request that asks for backend sampling when it parses the request, and refuses --backend-sampling at the start,
// before it loads anything. A server context of this process on the CPU, with a generated model (the checks do not depend on it):
//   parse:  backend_sampling true is refused with the named error with the switch; false and an absent field are accepted; without
//           the switch true is accepted
//   start:  --backend-sampling with the switch: load_model fails with the named error and no backend sampler is set on a context;
//           without the switch the context gets a backend sampler for each sequence (the control of the counter)
//   run:    with the switch two requests without backend sampling complete, the request with it is refused at parse and is not run,
//           and no backend sampler is set while they run; without the switch the request with it runs and sets one backend sampler
//   post:   with the switch a task posted to the queue directly (no parse) that asks for backend sampling is refused with the named
//           error and sets no backend sampler; the same task without it completes; a parent without backend sampling posted with a
//           child that asks for it is refused the same way; a parent and a child that both ask for none run (the control of the group
//           check: it must not refuse a legal group)
// The backend samplers are counted from the log lines of libllama: "seq_id = N, backend sampler set" each time one is really set
// (also at context creation), next to "setting backend sampler for seq_id" (context creation) and the attempts "set_sampler: seq_id = N,
// sampler = P" with a non-null P.
//   test-server-backend-sampling -m MODEL
#include "server-context.h"
#include "server-schema.h"
#include "server-task.h"

#include "common.h"
#include "llama.h"
#include "log.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include <unistd.h>

static int n_check = 0;
static int n_fail  = 0;

static void check(bool ok, const std::string & what) {
    n_check++;
    printf("%s: %s\n", ok ? "OK  " : "FAIL", what.c_str());
    if (!ok) {
        n_fail++;
    }
}

static const char * err_parse = "backend sampling is not supported with --sched-invariant";
static const char * err_start = "--sched-invariant: backend sampling of the target (--backend-sampling) is not supported with --sched-invariant";

// the backend samplers that libllama sets: at context creation and later
static std::mutex  g_log_mutex;
static std::string g_log_line;
static int         g_n_set_create  = 0; // set at context creation
static int         g_n_set         = 0; // set, at creation or later
static int         g_n_set_attempt = 0; // non-null set_sampler calls

static void log_line(const std::string & line) {
    if (line.find("setting backend sampler for seq_id") != std::string::npos) {
        g_n_set_create++;
    }
    if (line.find(", backend sampler set") != std::string::npos) {
        g_n_set++;
    }
    const std::string key = "set_sampler: seq_id = ";
    const size_t p = line.find(key);
    if (p != std::string::npos) {
        const size_t q = line.find("sampler = ", p + key.size());
        if (q != std::string::npos) {
            const std::string v = line.substr(q + strlen("sampler = "));
            if (v.rfind("(nil)", 0) != 0 && v.rfind("0x0\n", 0) != 0 && v.rfind("0\n", 0) != 0) {
                g_n_set_attempt++;
            }
        }
    }
}

static void log_callback(ggml_log_level level, const char * text, void * /*user_data*/) {
    std::lock_guard<std::mutex> lock(g_log_mutex);
    g_log_line += text;
    size_t p;
    while ((p = g_log_line.find('\n')) != std::string::npos) {
        log_line(g_log_line.substr(0, p + 1));
        g_log_line.erase(0, p + 1);
    }
    if (level == GGML_LOG_LEVEL_ERROR) {
        fputs(text, stderr);
    }
}

// backend samplers set at context creation, and set later (installed, not only attempted); the attempts are printed
static void counts(int & n_create, int & n_later) {
    std::lock_guard<std::mutex> lock(g_log_mutex);
    n_create = g_n_set_create;
    n_later  = g_n_set - g_n_set_create;
}

static int attempts() {
    std::lock_guard<std::mutex> lock(g_log_mutex);
    return g_n_set_attempt;
}

// the number of times text is in the file of the common log
static int count_in_file(const std::string & path, const std::string & text) {
    common_log_flush(common_log_main());
    std::ifstream f(path);
    const std::string s((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    int n = 0;
    for (size_t p = s.find(text); p != std::string::npos; p = s.find(text, p + text.size())) {
        n++;
    }
    return n;
}

static common_params make_params(const std::string & model, bool sched_invariant, bool backend_sampling) {
    common_params params;
    params.model.path                 = model;
    // the CPU only, also in a GPU build: no device for the layers or the ops
    params.devices                    = { nullptr };
    params.n_gpu_layers               = 0;
    params.no_op_offload              = true;
    params.fit_params                 = false;
    params.warmup                     = false;
    params.n_ctx                      = 512;
    params.n_parallel                 = 2;
    params.kv_unified                 = true;
    params.cache_ram_mib              = 0;
    params.cpuparams.n_threads        = 2;
    params.cpuparams_batch.n_threads  = 2;
    params.sched_invariant            = sched_invariant;
    params.sampling.backend_sampling  = backend_sampling;
    return params;
}

// the parse of the request as the completion routes do it: true and the parsed flag, or false and the error
static bool parse(const common_params & params, const json & data, bool & backend_sampling, std::string & err) {
    try {
        const task_params tp = server_schema::eval_llama_cmpl_schema(nullptr, params, {}, data);
        backend_sampling = tp.sampling.backend_sampling;
        return true;
    } catch (const std::exception & e) {
        err = e.what();
        return false;
    }
}

struct test_server {
    server_context ctx;
    std::thread    loop;
    common_params  params;

    const llama_vocab * vocab = nullptr;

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

    // posts a task with these parameters to the queue directly, without the parse of the routes: "" when it completed, else the error
    std::string post_direct(const task_params & tp) {
        server_task task(SERVER_TASK_TYPE_COMPLETION);
        std::unique_ptr<server_response_reader> rd(new server_response_reader(ctx.get_response_reader()));
        task.id      = rd->get_new_id();
        task.id_slot = 0;
        task.tokens  = server_tokens(prompt(), false);
        task.params  = tp;
        task.params.message_spans.add(COMMON_CHAT_ROLE_USER, 0, task.tokens.size());
        rd->post_task(std::move(task));
        return wait(*rd);
    }

    // posts a parent task with these parameters and one child task with backend sampling as child_bs: "" when both completed, else the
    // error
    std::string post_group(const task_params & tp, bool child_bs) {
        server_task task(SERVER_TASK_TYPE_COMPLETION);
        std::unique_ptr<server_response_reader> rd(new server_response_reader(ctx.get_response_reader()));
        task.id      = rd->get_new_id();
        task.tokens  = server_tokens(prompt(), false);
        task.params  = tp;
        task.params.n_cmpl = 2;
        task.params.message_spans.add(COMMON_CHAT_ROLE_USER, 0, task.tokens.size());
        task.add_child(task.id, rd->get_new_id());
        task.child_tasks.back().params.sampling.backend_sampling = child_bs;
        std::vector<server_task> tasks;
        tasks.push_back(std::move(task));
        rd->post_tasks(std::move(tasks));
        int n_done = 0;
        while (n_done < 2) {
            const std::string r = wait(*rd);
            if (!r.empty()) {
                return r;
            }
            n_done++;
        }
        return "";
    }

    // token ids away from the control tokens at both ends of the small vocabulary of a generated test model
    llama_tokens prompt() const {
        const int n_vocab = llama_vocab_n_tokens(vocab);
        const int lo      = std::min(20, n_vocab / 4);
        llama_tokens res;
        for (int i = 0; i < 12; i++) {
            res.push_back((llama_token) ((1000 + i * 104729) % (n_vocab - 2*lo) + lo));
        }
        return res;
    }

    static std::string wait(server_response_reader & rd) {
        while (true) {
            auto out = rd.next([]() { return false; });
            if (!out) {
                return "run: no result";
            }
            if (out->is_error()) {
                auto * e = dynamic_cast<server_task_result_error *>(out.get());
                return std::string("run: ") + (e ? e->err_msg : "error");
            }
            if (dynamic_cast<server_task_result_cmpl_final *>(out.get()) != nullptr) {
                return "";
            }
        }
    }

    // parses the request as the routes do, then runs it: "" when it completed, else the error (of the parse or of the run)
    std::string run(const json & data) {
        server_task task(SERVER_TASK_TYPE_COMPLETION);
        std::unique_ptr<server_response_reader> rd(new server_response_reader(ctx.get_response_reader()));

        task.id      = rd->get_new_id();
        task.id_slot = 0;
        task.tokens  = server_tokens(prompt(), false);
        try {
            task.params = server_schema::eval_llama_cmpl_schema(vocab, params, logit_bias_eog, data);
        } catch (const std::exception & e) {
            return std::string("parse: ") + e.what();
        }
        task.params.message_spans.add(COMMON_CHAT_ROLE_USER, 0, task.tokens.size());

        rd->post_task(std::move(task));
        return wait(*rd);
    }
};

int main(int argc, char ** argv) {
    std::string model;
    for (int i = 1; i + 1 < argc; i++) {
        if (strcmp(argv[i], "-m") == 0) {
            model = argv[i + 1];
        }
    }
    if (model.empty()) {
        fprintf(stderr, "usage: %s -m MODEL\n", argv[0]);
        return 1;
    }
    setvbuf(stdout, nullptr, _IOLBF, 0);

    const char * dir = getenv("TMPDIR");
    std::string tmpl = std::string(dir && dir[0] ? dir : "/tmp") + "/test-server-backend-sampling-XXXXXX";
    std::vector<char> buf(tmpl.begin(), tmpl.end());
    buf.push_back('\0');
    const int fd = mkstemp(buf.data());
    if (fd < 0) {
        fprintf(stderr, "cannot create a temporary file\n");
        return 1;
    }
    close(fd);
    const std::string log_path = buf.data();
    common_log_set_file(common_log_main(), log_path.c_str());

    llama_backend_init();
    llama_log_set(log_callback, nullptr);

    // parse
    {
        const common_params p_on  = make_params(model, true,  false);
        const common_params p_off = make_params(model, false, false);

        bool bs = false;
        std::string err;
        const bool ok_true = parse(p_on, { { "backend_sampling", true } }, bs, err);
        printf("parse, --sched-invariant, backend_sampling true: %s\n", ok_true ? "accepted" : err.c_str());
        check(!ok_true && err.find(err_parse) != std::string::npos, "parse: with --sched-invariant backend_sampling true is refused with the named error");

        bs = true;
        const bool ok_false = parse(p_on, { { "backend_sampling", false } }, bs, err);
        check(ok_false && !bs, "parse: with --sched-invariant backend_sampling false is accepted");

        bs = true;
        const bool ok_absent = parse(p_on, json::object(), bs, err);
        check(ok_absent && !bs, "parse: with --sched-invariant a request without backend_sampling is accepted, without backend sampling");

        bs = false;
        const bool ok_off = parse(p_off, { { "backend_sampling", true } }, bs, err);
        check(ok_off && bs, "parse: without --sched-invariant backend_sampling true is accepted (control)");
    }

    // start
    {
        int c0, l0, c1, l1;
        counts(c0, l0);
        const int e0 = count_in_file(log_path, err_start);
        // load_model only: a server loop that is terminated before it runs would not stop
        bool loaded = false;
        {
            server_context ctx_server;
            common_params params = make_params(model, true, true);
            loaded = ctx_server.load_model(params);
        }
        counts(c1, l1);
        const int n_err = count_in_file(log_path, err_start) - e0;
        printf("start, --sched-invariant --backend-sampling: loaded %d, named error %d, backend samplers set: %d at context creation, %d later (installed)\n",
                (int) loaded, n_err, c1 - c0, l1 - l0);
        check(!loaded, "start: with --sched-invariant --backend-sampling is refused (load_model fails)");
        check(n_err == 1, "start: the refusal has the named error, once");
        check(c1 - c0 == 0 && l1 - l0 == 0, "start: with --sched-invariant --backend-sampling no backend sampler is set");

        counts(c0, l0);
        {
            server_context ctx_server;
            common_params params = make_params(model, false, true);
            loaded = ctx_server.load_model(params);
        }
        counts(c1, l1);
        printf("start, --backend-sampling: loaded %d, backend samplers set: %d at context creation of %d sequences\n", (int) loaded, c1 - c0, 2);
        check(loaded && c1 - c0 == 2, "start: without --sched-invariant --backend-sampling loads and sets a backend sampler for each of the 2 sequences (control)");
    }

    // run
    {
        const json data = { { "n_predict", 2 }, { "temperature", 1.0 }, { "seed", 42 }, { "cache_prompt", false } };
        json data_true  = data; data_true["backend_sampling"]  = true;
        json data_false = data; data_false["backend_sampling"] = false;

        int c0, l0, c1, l1;
        counts(c0, l0);
        int n_run = 0;
        std::string r_false, r_absent, r_true;
        {
            test_server srv;
            if (srv.start(make_params(model, true, false))) {
                r_false  = srv.run(data_false);
                r_absent = srv.run(data);
                r_true   = srv.run(data_true);
                n_run    = (r_false.empty() ? 1 : 0) + (r_absent.empty() ? 1 : 0) + (r_true.empty() ? 1 : 0);
            } else {
                r_false = r_absent = r_true = "no server";
            }
        }
        counts(c1, l1);
        printf("run, --sched-invariant: backend_sampling false: %s, absent: %s, true: %s\n", r_false.empty() ? "completed" : r_false.c_str(),
                r_absent.empty() ? "completed" : r_absent.c_str(), r_true.empty() ? "completed" : r_true.c_str());
        printf("run, --sched-invariant: backend samplers set: %d at context creation of %d sequences, %d at the launches of %d requests run\n",
                c1 - c0, 2, l1 - l0, n_run);
        check(r_false.empty() && r_absent.empty(), "run: with --sched-invariant the requests without backend sampling complete");
        check(r_true.rfind("parse: ", 0) == 0 && r_true.find(err_parse) != std::string::npos,
                "run: with --sched-invariant the request with backend_sampling true is refused at parse and not run");
        check(c1 - c0 == 0 && l1 - l0 == 0 && n_run >= 2, "run: with --sched-invariant no backend sampler is set (requests run >= 2)");

        counts(c0, l0);
        std::string r_off = "no server";
        {
            test_server srv;
            if (srv.start(make_params(model, false, false))) {
                r_off = srv.run(data_true);
            }
        }
        counts(c1, l1);
        printf("run, backend_sampling true without --sched-invariant: %s, backend samplers set: %d at context creation, %d at the launch\n",
                r_off.empty() ? "completed" : r_off.c_str(), c1 - c0, l1 - l0);
        check(r_off.empty() && c1 - c0 == 0 && l1 - l0 == 1, "run: without --sched-invariant the request with backend_sampling true runs and sets one backend sampler (control)");
    }

    // post: typed tasks posted to the queue directly, as a client of server_context that does not go through the routes
    {
        const json data = { { "n_predict", 2 }, { "temperature", 1.0 }, { "seed", 42 }, { "cache_prompt", false } };
        int c0 = 0, l0 = 0, c1 = 0, l1 = 0;
        std::string r_plain = "no server", r_bs = "no server", r_child = "no server", r_legal = "no server";
        int a0 = 0, a1 = 0, c2 = 0, l2 = 0, a2 = 0, c3 = 0, l3 = 0, a3 = 0;
        {
            test_server srv;
            if (srv.start(make_params(model, true, false))) {
                task_params tp = server_schema::eval_llama_cmpl_schema(srv.vocab, srv.params, srv.logit_bias_eog, data);
                r_plain = srv.post_direct(tp);
                counts(c0, l0);
                a0 = attempts();
                tp.sampling.backend_sampling = true;
                r_bs = srv.post_direct(tp);
                counts(c1, l1);
                a1 = attempts();
                // a parent without backend sampling and a child with it, posted together
                tp.sampling.backend_sampling = false;
                r_child = srv.post_group(tp, true);
                counts(c2, l2);
                a2 = attempts();
                // the same group with a child that asks for no backend sampling either
                r_legal = srv.post_group(tp, false);
                counts(c3, l3);
                a3 = attempts();
            }
        }
        printf("post, --sched-invariant: task without backend sampling: %s; task with it: %s; backend samplers set: %d, attempts: %d\n",
                r_plain.empty() ? "completed" : r_plain.c_str(), r_bs.empty() ? "completed" : r_bs.c_str(), (c1 - c0) + (l1 - l0), a1 - a0);
        check(r_plain.empty(), "post: with --sched-invariant a task posted directly without backend sampling completes (control)");
        check(r_bs.find(err_parse) != std::string::npos && c1 - c0 == 0 && l1 - l0 == 0 && a1 - a0 == 0,
                "post: with --sched-invariant a task posted directly with backend sampling is refused with the named error and sets no backend sampler");
        printf("post, --sched-invariant: parent without and child with backend sampling: %s; backend samplers set: %d, attempts: %d\n",
                r_child.empty() ? "completed" : r_child.c_str(), (c2 - c1) + (l2 - l1), a2 - a1);
        check(r_child.find(err_parse) != std::string::npos && c2 - c1 == 0 && l2 - l1 == 0 && a2 - a1 == 0,
                "post: with --sched-invariant a parent without backend sampling whose child asks for it is refused with the named error and sets no backend sampler");
        printf("post, --sched-invariant: parent and child without backend sampling: %s; backend samplers set: %d, attempts: %d\n",
                r_legal.empty() ? "completed" : r_legal.c_str(), (c3 - c2) + (l3 - l2), a3 - a2);
        check(r_legal.empty() && c3 - c2 == 0 && l3 - l2 == 0 && a3 - a2 == 0,
                "post: with --sched-invariant a parent and a child that both ask for no backend sampling run and set no backend sampler (control)");
    }

    llama_backend_free();
    common_log_set_file(common_log_main(), nullptr);
    unlink(log_path.c_str());

    printf("test-server-backend-sampling: %d checks, %d failed\n", n_check, n_fail);
    printf("%s\n", n_fail == 0 ? "ALL OK" : "FAILED");
    return n_fail == 0 ? 0 : 1;
}
