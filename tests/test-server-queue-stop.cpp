// server_queue: a terminate() that comes before start_loop() is kept, so start_loop() returns at once instead of running forever; and the
// usual order (terminate() while the loop runs) still ends it. Each wait is bounded (10 s): a loop that does not return is a FAIL and the
// test ends itself without joining it.
#include "server-queue.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <future>
#include <memory>
#include <string>
#include <thread>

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
    printf("test-server-queue-stop: %d checks, %d failed\n", n_check, n_fail);
    printf("%s\n", n_fail == 0 ? "ALL OK" : "FAILED");
    fflush(stdout);
    return n_fail == 0 ? 0 : 1;
}

// runs start_loop() of q in a thread: true if it returned within 10 s (then the thread is joined)
static bool loop_returns(const std::shared_ptr<server_queue> & q, bool terminate_after_start) {
    auto done = std::make_shared<std::promise<void>>();
    auto fut  = done->get_future();
    std::thread th([q, done]() {
        q->start_loop();
        done->set_value();
    });
    if (terminate_after_start) {
        std::this_thread::sleep_for(std::chrono::milliseconds(200));
        q->terminate();
    }
    if (fut.wait_for(std::chrono::seconds(10)) != std::future_status::ready) {
        th.detach(); // it holds q and done
        return false;
    }
    th.join();
    return true;
}

static std::shared_ptr<server_queue> make_queue() {
    auto q = std::make_shared<server_queue>();
    q->on_new_task([](server_task &&, bool) { return true; });
    q->on_update_slots([]() {});
    return q;
}

int main() {
    auto q = make_queue();
    q->terminate();
    if (!loop_returns(q, false)) {
        check(false, "start_loop() after terminate() returns at once (no return within 10 s)");
        check(false, "control: terminate() while start_loop() runs ends it (not run: the first loop did not return)");
        const int rc = finish();
        std::_Exit(rc); // the detached loop thread is not joined (no destructors, no atexit); stdout is flushed by finish()
    }
    check(true, "start_loop() after terminate() returns at once");
    check(loop_returns(make_queue(), true), "control: terminate() while start_loop() runs ends it");
    return finish();
}
