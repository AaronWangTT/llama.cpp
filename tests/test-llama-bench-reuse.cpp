// llama_bench() called several times in one process, by a host whose llama and ggml loggers differ (CPU):
//   test-llama-bench-reuse -m MODEL
// after each call both loggers are the host's again and the witness file of the call is closed (Linux: no descriptor in /proc/self/fd
// names it, and the scan itself succeeded); the second call does not write to the file of the first; a call whose witness file cannot
// be opened (an early return before the callback is installed) leaves both loggers as they were and fails; a call without --witness
// writes no file of an earlier call. The evidence prefixes: a line of each kind the gates read is an evidence line, a near miss is not.
#include "llama.h"
#include "ggml.h"

#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <fstream>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

int llama_bench(int argc, char ** argv);
bool llama_bench_evidence_line(const char * text);

static int n_fail = 0;

static void check(bool ok, const std::string & what) {
    printf("%s: %s\n", ok ? "OK  " : "FAIL", what.c_str());
    n_fail += !ok;
}

static int ud_llama = 0, ud_ggml = 0;
static void log_llama(ggml_log_level, const char *, void *) {}
static void log_ggml(ggml_log_level, const char *, void *) {}

static bool host_loggers() {
    ggml_log_callback cl = nullptr, cg = nullptr;
    void * ul = nullptr, * ug = nullptr;
    llama_log_get(&cl, &ul);
    ggml_log_get(&cg, &ug);
    return cl == log_llama && ul == &ud_llama && cg == log_ggml && ug == &ud_ggml;
}

static int witness_lines(const std::string & path) {
    std::ifstream f(path);
    if (!f) {
        return -1;
    }
    int n = 0;
    for (std::string line; std::getline(f, line); ) {
        n += line.rfind("LLAMA_CTX_WITNESS ", 0) == 0;
    }
    return n;
}

// a descriptor of this process open on path (Linux: /proc/self/fd); elsewhere not checked
static bool fd_check_supported() {
#ifdef __linux__
    return true;
#else
    return false;
#endif
}

// the links in dir (the descriptors in /proc/self/fd): 1 = one of them names path, 0 = none does, -1 = unknown (the scan failed: dir
// does not open, readdir fails, or an entry other than . and .. is not a readable link; err says which) - unknown is never "closed"
static int fd_scan(const char * dir, const std::string & path, std::string & err) {
    DIR * d = opendir(dir);
    if (d == nullptr) {
        err = std::string("opendir ") + dir + ": " + strerror(errno);
        return -1;
    }
    int res = 0;
    char buf[4096];
    while (true) {
        errno = 0;
        const dirent * e = readdir(d);
        if (e == nullptr) {
            if (errno != 0) {
                err = std::string("readdir ") + dir + ": " + strerror(errno);
                res = -1;
            }
            break;
        }
        if (strcmp(e->d_name, ".") == 0 || strcmp(e->d_name, "..") == 0) {
            continue;
        }
        const std::string link = std::string(dir) + "/" + e->d_name;
        const ssize_t n = readlink(link.c_str(), buf, sizeof(buf) - 1);
        if (n < 0 || n >= (ssize_t) sizeof(buf) - 1) {
            err = "readlink " + link + ": " + (n < 0 ? strerror(errno) : "too long");
            res = -1;
            break;
        }
        buf[n] = 0;
        if (path == buf) {
            res = 1;
        }
    }
    closedir(d);
    return res;
}

// the scanner on a directory built here: a link to the file, a link elsewhere, an entry that is not a link
static bool fd_scan_control(const std::string & dir, const std::string & file) {
    const std::string d1 = dir + "/scan-open", d2 = dir + "/scan-closed", d3 = dir + "/scan-bad";
    bool ok = mkdir(d1.c_str(), 0700) == 0 && mkdir(d2.c_str(), 0700) == 0 && mkdir(d3.c_str(), 0700) == 0 &&
        symlink(file.c_str(), (d1 + "/3").c_str()) == 0 && symlink("/", (d2 + "/3").c_str()) == 0 && symlink("/", (d3 + "/3").c_str()) == 0;
    if (FILE * f = fopen((d3 + "/4").c_str(), "w")) {
        fclose(f);
    } else {
        ok = false;
    }
    std::string err;
    const int r1 = ok ? fd_scan(d1.c_str(), file, err) : -2;
    const int r2 = ok ? fd_scan(d2.c_str(), file, err) : -2;
    const int r3 = ok ? fd_scan(d3.c_str(), file, err) : -2;
    printf("fd scan control: link to the file %d (1), link elsewhere %d (0), an entry that is not a link %d (-1: %s)\n", r1, r2, r3, err.c_str());
    unlink((d1 + "/3").c_str());
    unlink((d2 + "/3").c_str());
    unlink((d3 + "/3").c_str());
    unlink((d3 + "/4").c_str());
    rmdir(d1.c_str());
    rmdir(d2.c_str());
    rmdir(d3.c_str());
    return ok && r1 == 1 && r2 == 0 && r3 == -1;
}

// the witness file of a call is closed: no descriptor of this process names it, and the scan of /proc/self/fd succeeded
static void check_closed(const char * call, const std::string & path) {
    if (!fd_check_supported()) {
        printf("SKIP: %s: the closed file is checked on Linux only\n", call);
        return;
    }
    std::string err;
    const int r = fd_scan("/proc/self/fd", path, err);
    check(r == 0, std::string(call) + ": its witness file is closed" + (r < 0 ? " (unknown: " + err + ")" : r > 0 ? " (open)" : ""));
}

static int run(const std::string & model, const std::vector<std::string> & extra) {
    // the CPU only, whatever the build: no offloaded layer, no device
    std::vector<std::string> args = { "llama-bench", "-m", model, "-p", "16", "-n", "0", "-r", "1", "-t", "4", "-o", "csv", "-ngl", "0", "-dev", "none" };
    args.insert(args.end(), extra.begin(), extra.end());
    std::vector<char *> argv;
    for (auto & a : args) {
        argv.push_back(a.data());
    }
    argv.push_back(nullptr);
    return llama_bench((int) args.size(), argv.data());
}

int main(int argc, char ** argv) {
    if (argc != 3 || strcmp(argv[1], "-m") != 0) {
        fprintf(stderr, "usage: %s -m MODEL\n", argv[0]);
        return 2;
    }
    const std::string model = argv[2];

    // the lines of the gates (each kind) pass, a near miss does not
    for (const char * l : { "LLAMA_CTX_WITNESS arch=qwen4exp ctx=target\n", "QWEN4_QSA_TOK_HIT target/x count=1 inspected=1\n",
                            "QWEN4_QSA_STORE_ONLY mtp count=1\n", "QWEN4_QSA_SCORE_CHECKS CPU/q8_0 visible=4 nonfinite=0\n",
                            "QWEN4_QSA_SCORE_CHECKS incomplete: the context ended early\n" }) {
        check(llama_bench_evidence_line(l), std::string("an evidence line: ") + std::string(l, strlen(l) - 1));
    }
    for (const char * l : { "LLAMA_CTX_WITNESSarch=qwen4exp\n", " QWEN4_QSA_SCORE_CHECKS CPU/q8_0 visible=4 nonfinite=0\n",
                            "QWEN4_QSA_SCORE_CHECK CPU/q8_0\n", "qwen4_qsa_score_checks CPU/q8_0\n", "\n" }) {
        check(!llama_bench_evidence_line(l), std::string("not an evidence line: '") + std::string(l, strlen(l) - 1) + "'");
    }

    char tmpl[] = "/tmp/llama-bench-reuse-XXXXXX";
    const char * dir = mkdtemp(tmpl);
    if (dir == nullptr) {
        fprintf(stderr, "no temporary directory\n");
        return 2;
    }
    const std::string w1 = std::string(dir) + "/w1.txt", w2 = std::string(dir) + "/w2.txt", w3 = std::string(dir) + "/missing/w3.txt";

    llama_log_set(log_llama, &ud_llama);
    ggml_log_set(log_ggml, &ud_ggml);
    check(host_loggers(), "the host's llama and ggml loggers differ and are read back");

    if (fd_check_supported()) {
        check(fd_scan_control(dir, w1), "the descriptor scan: open, closed and unknown told apart");
    }

    const int rc1 = run(model, { "--witness", w1 });
    check(rc1 == 0 && witness_lines(w1) == 1, "call 1: rc " + std::to_string(rc1) + ", " + std::to_string(witness_lines(w1)) + " witness line in its file (1)");
    check(host_loggers(), "call 1: both host loggers back");
    check_closed("call 1", w1);

    const int rc2 = run(model, { "--witness", w2 });
    check(rc2 == 0 && witness_lines(w2) == 1, "call 2: rc " + std::to_string(rc2) + ", " + std::to_string(witness_lines(w2)) + " witness line in its file (1)");
    check(witness_lines(w1) == 1, "call 2: the file of call 1 got no line (" + std::to_string(witness_lines(w1)) + ")");
    check(host_loggers(), "call 2: both host loggers back");
    check_closed("call 2", w2);

    const int rc3 = run(model, { "--witness", w3 });
    check(rc3 == 1 && witness_lines(w3) == -1, "call 3 (the witness file cannot be opened): rc " + std::to_string(rc3) + " (1), no file");
    check(host_loggers(), "call 3: both host loggers as they were (nothing installed)");

    const int rc4 = run(model, { });
    check(rc4 == 0 && witness_lines(w1) == 1 && witness_lines(w2) == 1, "call 4 (no --witness): rc " + std::to_string(rc4) + ", the earlier files unchanged");
    check(host_loggers(), "call 4: both host loggers back");

    unlink(w1.c_str());
    unlink(w2.c_str());
    rmdir(dir);
    printf("%s\n", n_fail == 0 ? "ALL OK" : "FAILED");
    return n_fail == 0 ? 0 : 1;
}
