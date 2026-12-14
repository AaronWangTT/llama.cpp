// The refusal of GGML_KPERF_OFF with every hip.* entry off (ggml-kperf.h): ggml_kperf_hip_family_off for the spellings of such a list
// and for lists that leave a hip.* entry on, ggml_kperf_refuse_hip_family_off (a named abort or nothing), and - in a gfx1103 HIP build,
// where the registry refuses it (GGML_KPERF_REFUSE_HIP_OFF) - the start of the registry. The table reads the environment once per
// process, so every case runs in a forked child; GGML_DISABLE_CUDA=1 is set in every child, so no case starts the GPU runtime. The
// query reads GGML_KPERF_OFF on its own: it does not set up the table, so the start-up line of the table comes at the first ordinary query,
// after the backend set the device (init-order). Prints one line per check and its count; rc 1 if a check fails.

#include "ggml-backend.h"
#include "ggml-kperf.h"

#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

extern char ** environ;

namespace {

int n_checks = 0;
int n_failed = 0;

void check(bool ok, const std::string & id, const std::string & text) {
    n_checks++;
    n_failed += ok ? 0 : 1;
    printf("%s %s | %s\n", ok ? "PASS" : "FAIL", id.c_str(), text.c_str());
}

const char * REFUSAL = "turns off every hip.* entry, which this build refuses";

enum what_t { QUERY, REFUSE, START, INIT, START_INIT };

// the info lines of the table in the child (the start-up line "ggml_kperf: ...")
std::string g_info;
void info_cb(ggml_log_level level, const char * text, void *) {
    if (level == GGML_LOG_LEVEL_INFO && strstr(text, "ggml_kperf: ") != nullptr) {
        g_info += text;
    }
}

// INIT / START_INIT: the start-up line must not come before the device is known: the query (INIT) or the registry (START_INIT) runs with
// the device not set, then the device is set and the first ordinary query sets up the table: exit 0 if the start-up line came once,
// after that, and without "off without a gfx1103 device"; 4 if a line came before; 5 otherwise
int init_order(bool registry) {
    ggml_log_set(info_cb, nullptr);
    ggml_kperf_set_device_ok(false);
    if (registry) {
        (void) ggml_backend_reg_count();
    } else {
        (void) ggml_kperf_hip_family_off();
    }
    if (!g_info.empty()) {
        fprintf(stderr, "early start-up line: %s", g_info.c_str());
        return 4;
    }
    ggml_kperf_set_device_ok(true);
    (void) ggml_kperf_on(GGML_KPERF_HIP_MOE_NCOLS32);
    const bool once = !g_info.empty() && g_info.find("ggml_kperf: ") == g_info.rfind("ggml_kperf: ");
    if (!once || g_info.find("off without a gfx1103 device") != std::string::npos) {
        fprintf(stderr, "start-up line: %s", g_info.c_str());
        return 5;
    }
    return 0;
}

struct outcome {
    bool        exited  = false; // exited normally
    int         code    = -1;    // its exit code
    bool        aborted = false; // ended by SIGABRT
    std::string err;             // its stderr
};

// in a forked child: the environment of the table cleared, GGML_KPERF_OFF = off (nullptr: unset), GGML_DISABLE_CUDA=1; then what:
// QUERY exits 1 / 0 for ggml_kperf_hip_family_off() true / false (and 3 if keep_on is not on), REFUSE calls the refusal and exits 0,
// START asks the registry for its backends and exits 0
outcome run(what_t what, const char * off, const char * keep_on = nullptr) {
    int fd[2];
    if (pipe(fd) != 0) {
        perror("pipe");
        exit(2);
    }
    fflush(stdout);
    fflush(stderr);
    const pid_t pid = fork();
    if (pid < 0) {
        perror("fork");
        exit(2);
    }
    if (pid == 0) {
        close(fd[0]);
        dup2(fd[1], 2);
        std::vector<std::string> names;
        for (char ** e = environ; *e; ++e) {
            const std::string kv = *e;
            for (const char * prefix : { "GGML_KPERF_", "GGML_QWEN35_", "GGML_Q35MOE_", "GGML_HIP_", "GGML_QWEN4_" }) {
                if (kv.rfind(prefix, 0) == 0) {
                    names.push_back(kv.substr(0, kv.find('=')));
                }
            }
        }
        for (const std::string & n : names) {
            unsetenv(n.c_str());
        }
        setenv("GGML_NO_BACKTRACE", "1", 1);
        setenv("GGML_DISABLE_CUDA", "1", 1);
        if (off) {
            setenv("GGML_KPERF_OFF", off, 1);
        }
        if (what == INIT || what == START_INIT) {
            _exit(init_order(what == START_INIT));
        }
        ggml_kperf_set_device_ok(true);
        switch (what) {
            case QUERY: {
                const bool r = ggml_kperf_hip_family_off();
                if (keep_on) {
                    bool found = false, on = false;
                    for (int k = 0; k < GGML_KPERF_COUNT; ++k) {
                        if (strcmp(ggml_kperf_name((ggml_kperf) k), keep_on) == 0) {
                            found = true;
                            on    = ggml_kperf_on((ggml_kperf) k);
                        }
                    }
                    if (!found || !on) {
                        _exit(3);
                    }
                }
                _exit(r ? 1 : 0);
            }
            case REFUSE:
                ggml_kperf_refuse_hip_family_off();
                _exit(0);
            case START:
                (void) ggml_backend_reg_count();
                _exit(0);
            default:
                break;
        }
        _exit(2);
    }
    close(fd[1]);
    outcome o;
    char buf[4096];
    ssize_t n;
    while ((n = read(fd[0], buf, sizeof(buf))) > 0) {
        o.err.append(buf, (size_t) n);
    }
    close(fd[0]);
    int status = 0;
    waitpid(pid, &status, 0);
    o.exited  = WIFEXITED(status);
    o.code    = o.exited ? WEXITSTATUS(status) : -1;
    o.aborted = WIFSIGNALED(status) && WTERMSIG(status) == SIGABRT;
    return o;
}

std::string text_of(const outcome & o) {
    std::string e = o.err.substr(0, o.err.find('\n'));
    return (o.aborted ? std::string("SIGABRT") : o.exited ? "exit " + std::to_string(o.code) : std::string("other end")) +
        (e.empty() ? "" : ", stderr: " + e);
}

// every hip.* entry by name, but skip
std::string hip_names(const char * skip) {
    std::string s;
    for (int k = 0; k < GGML_KPERF_COUNT; ++k) {
        const char * n = ggml_kperf_name((ggml_kperf) k);
        if (strncmp(n, "hip.", 4) == 0 && (!skip || strcmp(n, skip) != 0)) {
            s += (s.empty() ? "" : ",") + std::string(n);
        }
    }
    return s;
}

} // namespace

int main() {
    // ggml_kperf_hip_family_off: the spellings that turn off every hip.* entry, and lists that leave one on
    const std::string all_hip = hip_names(nullptr), all_but_one = hip_names("hip.moe_ncols32");
    struct q_case { const char * id; const char * off; bool want; const char * keep_on; };
    const std::vector<q_case> qs = {
        { "query-unset",       nullptr,               false, nullptr },
        { "query-none",        "none",                false, nullptr },
        { "query-hip",         "hip",                 true,  nullptr },
        { "query-hip-upper",   "HIP",                 true,  nullptr },
        { "query-all",         "all",                 true,  nullptr },
        { "query-list-hip",    "qwen4,hip",           true,  nullptr },
        { "query-qwen4",       "qwen4",               false, nullptr },
        { "query-one-entry",   "hip.mmq_dense_order", false, "hip.moe_ncols32" },
        { "query-every-name",  all_hip.c_str(),       true,  nullptr },
        { "query-all-but-one", all_but_one.c_str(),   false, "hip.moe_ncols32" },
    };
    for (const auto & q : qs) {
        const outcome o = run(QUERY, q.off, q.keep_on);
        check(o.exited && o.code == (q.want ? 1 : 0), q.id, std::string("GGML_KPERF_OFF=") + (q.off ? q.off : "(unset)") + ": want " +
              (q.want ? "every hip.* entry off" : "not every hip.* entry off") + ", got " + text_of(o));
    }

    // ggml_kperf_refuse_hip_family_off: a named abort, or nothing
    struct r_case { const char * id; const char * off; bool refused; };
    const std::vector<r_case> rs = {
        { "refuse-hip",       "hip",                 true  },
        { "refuse-all",       "all",                 true  },
        { "refuse-one-entry", "hip.mmq_dense_order", false },
        { "refuse-unset",     nullptr,               false },
    };
    for (const auto & r : rs) {
        const outcome o = run(REFUSE, r.off);
        const bool ok = r.refused ? o.aborted && o.err.find(REFUSAL) != std::string::npos : o.exited && o.code == 0 && o.err.find(REFUSAL) == std::string::npos;
        check(ok, r.id, std::string("GGML_KPERF_OFF=") + (r.off ? r.off : "(unset)") + ": " + text_of(o));
    }

    // the start-up line of the table comes after the device is known, not at the query
    {
        const outcome o = run(INIT, "hip.mmq_dense_order");
        check(o.exited && o.code == 0, "init-order", "the query before the device, then the first query: " + text_of(o));
    }

#ifdef GGML_KPERF_REFUSE_HIP_OFF
    // the gfx1103 HIP registry: the refusal comes before the backend, so with GGML_DISABLE_CUDA=1 it is seen and no GPU runtime starts
    {
        const outcome o = run(START, "hip");
        check(o.aborted && o.err.find(REFUSAL) != std::string::npos, "start-hip", "GGML_KPERF_OFF=hip, GGML_DISABLE_CUDA=1: " + text_of(o));
        const outcome c = run(START, "hip.mmq_dense_order");
        check(c.exited && c.code == 0 && c.err.find(REFUSAL) == std::string::npos, "start-one-entry",
              "GGML_KPERF_OFF=hip.mmq_dense_order, GGML_DISABLE_CUDA=1: " + text_of(c));
        const outcome i = run(START_INIT, "hip.mmq_dense_order");
        check(i.exited && i.code == 0, "start-init-order", "the registry before the device, then the first query: " + text_of(i));
    }
#else
    printf("start cases: not in this build (the registry refuses only in a gfx1103 HIP build)\n");
#endif

    printf("test-kperf-hip-off: %d checks, %d failed\n", n_checks, n_failed);
    return n_failed == 0 ? 0 : 1;
}
