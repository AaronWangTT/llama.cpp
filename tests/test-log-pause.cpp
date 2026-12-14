// common_log_flush() right after the queue of the log was filled: the end entry of pause() must not make a full queue look empty to the
// worker. The worker of the log runs with SCHED_IDLE on the CPU of the thread that fills the queue, so it gets no time while that thread
// adds 511 lines (a queue of 512 entries); then that thread calls common_log_flush(). A flush that does not return within 10 s is a FAIL
// and the test ends at once (the stuck thread is not joined). Then the 511 lines must be in the log file, in order.
#include "log.h"

#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <mutex>
#include <string>
#include <thread>

#if defined(__linux__)
#include <pthread.h>
#include <sched.h>
#include <unistd.h>
#endif

static int n_check = 0;
static int n_fail  = 0;

static void check(bool ok, const std::string & what) {
    printf("%s: %s\n", ok ? "OK  " : "FAIL", what.c_str());
    n_check++;
    if (!ok) {
        n_fail++;
    }
}

static int finish() {
    printf("test-log-pause: %d checks, %d failed\n", n_check, n_fail);
    printf("%s\n", n_fail == 0 ? "ALL OK" : "FAILED");
    fflush(stdout);
    return n_fail == 0 ? 0 : 1;
}

int main() {
#if !defined(__linux__)
    printf("test-log-pause: needs SCHED_IDLE and thread affinity (Linux), nothing to check here\n");
    return 0;
#else
    const int n_lines = 511;

    cpu_set_t allowed;
    CPU_ZERO(&allowed);
    int cpu = -1;
    if (sched_getaffinity(0, sizeof(allowed), &allowed) == 0) {
        for (int i = 0; i < CPU_SETSIZE && cpu < 0; ++i) {
            if (CPU_ISSET(i, &allowed)) {
                cpu = i;
            }
        }
    }
    auto pin = [cpu]() {
        cpu_set_t one;
        CPU_ZERO(&one);
        CPU_SET(cpu, &one);
        return pthread_setaffinity_np(pthread_self(), sizeof(one), &one) == 0;
    };

    const char * tmp = getenv("TMPDIR");
    const std::string path = std::string(tmp && tmp[0] ? tmp : "/tmp") + "/test-log-pause-" + std::to_string(getpid()) + ".log";

    // the log and its worker are made by a thread with SCHED_IDLE on that CPU: the worker thread inherits both
    common_log * log = nullptr;
    bool idle_ok = false;
    std::thread mk([&]() {
        sched_param sp = {};
        idle_ok = cpu >= 0 && pin() && pthread_setschedparam(pthread_self(), SCHED_IDLE, &sp) == 0;
        if (!idle_ok) {
            return;
        }
        log = common_log_init();
        common_log_set_stdo(log, false);
        common_log_set_file(log, path.c_str());
    });
    mk.join();
    check(idle_ok && log != nullptr, "setup: the worker of the log runs with SCHED_IDLE on CPU " + std::to_string(cpu));
    if (!idle_ok || log == nullptr) {
        return finish();
    }

    // the filling thread: normal policy, the same CPU
    std::mutex mtx;
    std::condition_variable cv;
    bool done = false;
    bool pin_ok = false;
    std::thread fill([&]() {
        pin_ok = pin();
        // the worker reaches its wait for new entries while this thread sleeps
        std::this_thread::sleep_for(std::chrono::milliseconds(200));
        for (int i = 0; i < n_lines; ++i) {
            common_log_add(log, GGML_LOG_LEVEL_INFO, "line %d\n", i);
        }
        common_log_flush(log);
        std::lock_guard<std::mutex> lock(mtx);
        done = true;
        cv.notify_one();
    });

    bool returned = false;
    {
        std::unique_lock<std::mutex> lock(mtx);
        returned = cv.wait_for(lock, std::chrono::seconds(10), [&]() { return done; });
    }
    if (!returned) {
        check(false, "a flush right after " + std::to_string(n_lines) + " lines filled the queue returns (no return within 10 s)");
        check(false, "the " + std::to_string(n_lines) + " lines are in the log file in order (not read: the flush did not return)");
        const int rc = finish();
        _exit(rc);
    }
    fill.join();
    check(pin_ok, "a flush right after " + std::to_string(n_lines) + " lines filled the queue returns" + (pin_ok ? "" : " (but the filling thread is not on CPU " + std::to_string(cpu) + ")"));

    common_log_free(log);

    int n_read = 0, n_order = 0;
    {
        std::ifstream f(path);
        std::string line;
        while (std::getline(f, line)) {
            n_order += line == "line " + std::to_string(n_read);
            n_read++;
        }
    }
    remove(path.c_str());
    check(n_read == n_lines && n_order == n_lines, "the " + std::to_string(n_lines) + " lines are in the log file in order (" + std::to_string(n_read) +
            " lines, " + std::to_string(n_order) + " in their place)");

    return finish();
#endif
}
