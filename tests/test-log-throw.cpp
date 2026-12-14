// The loggers of libllama (llama_log_internal) and ggml (ggml_log_internal) format a line of 128 characters or more into a heap
// buffer. A log callback that throws (a C++ callback of the application; the dispatch witness contains such exceptions) must not leave
// that buffer behind. Each check makes 16 calls to warm up and then 1000 calls, and compares the heap in use (mallinfo2) before and after
// the 1000 calls; the callback is set with llama_log_set, which sets the one of ggml too:
//   l1 / l2  libllama / ggml, a line of 200 characters, the callback throws: every exception reaches the caller, the heap does not grow
//   l3 / l4  libllama / ggml, a line of 60 characters (no heap buffer), the callback throws: the same (control)
//   l5 / l6  libllama / ggml, a line of 200 characters, the callback returns: it gets the whole line each time, the heap does not grow
// Linux (glibc) only: mallinfo2.
//   test-log-throw
#include "llama.h"
#include "llama-impl.h"

#include <malloc.h>

#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>

extern "C" void ggml_log_internal(enum ggml_log_level level, const char * format, ...);

static int n_check = 0;
static int n_fail  = 0;

static void check(bool ok, const std::string & what) {
    n_check++;
    printf("%s: %s\n", ok ? "OK  " : "FAIL", what.c_str());
    if (!ok) {
        n_fail++;
    }
}

// the callback: counts the lines with the test marker and the ones equal to g_want; throws on the marked lines when g_throw is set
static bool        g_throw = false;
static std::string g_want;
static int         g_n_seen = 0;
static int         g_n_equal = 0;

static void log_cb(ggml_log_level /*level*/, const char * text, void * /*user_data*/) {
    if (strncmp(text, "TLT ", 4) != 0) {
        return;
    }
    g_n_seen++;
    g_n_equal += g_want == text;
    if (g_throw) {
        throw std::runtime_error("test-log-throw: the log callback throws");
    }
}

// n calls of one logger with the line "TLT " + filler up to len characters + "\n"; the number of exceptions that reached this caller
static int run(bool ggml, size_t len, int n) {
    const std::string body = "TLT " + std::string(len - 4, 'x');
    g_want = body + "\n";
    int n_caught = 0;
    for (int i = 0; i < n; ++i) {
        try {
            if (ggml) {
                ggml_log_internal(GGML_LOG_LEVEL_INFO, "%s\n", body.c_str());
            } else {
                llama_log_internal(GGML_LOG_LEVEL_INFO, "%s\n", body.c_str());
            }
        } catch (const std::runtime_error &) {
            n_caught++;
        }
    }
    return n_caught;
}

static void case_throw(const char * id, bool ggml, size_t len) {
    const int n = 1000;
    g_throw = true;
    run(ggml, len, 16);
    const size_t before = mallinfo2().uordblks;
    g_n_seen = 0;
    const int n_caught = run(ggml, len, n);
    const size_t after = mallinfo2().uordblks;
    g_throw = false;
    const long long growth = (long long) after - (long long) before;
    check(n_caught == n && g_n_seen == n && growth <= 4096,
          std::string(id) + " " + (ggml ? "ggml" : "llama") + ", a line of " + std::to_string(len) + " characters, the callback throws: " +
          std::to_string(n_caught) + " of " + std::to_string(n) + " exceptions caught, " + std::to_string(g_n_seen) + " lines seen, heap growth " +
          std::to_string(growth) + " bytes (want " + std::to_string(n) + ", " + std::to_string(n) + ", <= 4096)");
}

static void case_return(const char * id, bool ggml, size_t len) {
    const int n = 1000;
    g_throw = false;
    run(ggml, len, 16);
    const size_t before = mallinfo2().uordblks;
    g_n_seen  = 0;
    g_n_equal = 0;
    const int n_caught = run(ggml, len, n);
    const size_t after = mallinfo2().uordblks;
    const long long growth = (long long) after - (long long) before;
    check(n_caught == 0 && g_n_seen == n && g_n_equal == n && growth <= 4096,
          std::string(id) + " " + (ggml ? "ggml" : "llama") + ", a line of " + std::to_string(len) + " characters, the callback returns: " +
          std::to_string(g_n_equal) + " of " + std::to_string(g_n_seen) + " lines whole, " + std::to_string(n_caught) + " exceptions, heap growth " +
          std::to_string(growth) + " bytes (want " + std::to_string(n) + " of " + std::to_string(n) + ", 0, <= 4096)");
}

int main() {
    llama_log_set(log_cb, nullptr);

    case_throw ("l1", false, 200);
    case_throw ("l2", true,  200);
    case_throw ("l3", false, 60);
    case_throw ("l4", true,  60);
    case_return("l5", false, 200);
    case_return("l6", true,  200);

    llama_log_set(nullptr, nullptr);

    printf("test-log-throw: %d checks, %d failed\n", n_check, n_fail);
    return n_fail == 0 ? 0 : 1;
}
