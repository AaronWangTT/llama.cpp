// the CUDA graph choices of the CUDA / HIP backend (ggml/src/ggml-cuda/graph-exec.h), on the CPU: which call of a graph key runs
// directly (D), captures (K) or replays (R), and what the end of a chunk capture does with the executable the key already holds.
//
//   test-cuda-graph-exec [--list]
//
// - step/*: the warmup step against the logic it replaced in graph_compute, for all 8 inputs.
// - choose/*, allowed/*: the choice of the executable (new, update, replace) and when an update is allowed (CUDA always, HIP only with
//   hip.graph_reinst off).
// - seq/*: a host model of one key, driven by these functions, over call sequences of graph properties (a graph rebuilt in the same
//   llama graph slot keeps the key nodes[0] and brings other properties): the D/K/R letters, the counts of new, updated and replaced
//   executables, and the launches of an executable that was updated (it relies on the update having replaced every parameter) or whose
//   nodes come from the capture of other properties (foreign). With hip.graph_reinst on there must be no update and no such launch, and
//   the letters and the number of captures must equal those of the update path (the cost is an instantiate instead of an update per
//   chunk, nothing else changes).
// - random/*: 2000 random sequences with the same rules.
// - trace/*: the trace line of hip.graph_reinst (ggml_cuda_graph_exec_trace) through the real logger of ggml-base: its text, and a log
//   callback that throws (set with ggml_log_set): the logger passes the exception on, the trace call keeps it, and the key model, which
//   follows the order of ggml_cuda_graph_launch_chunk (end of capture, executable, destroy of the captured graph, launch, trace line),
//   ends every capture with all chunks launched, no captured graph left and the capture counter back at 0, in both arms.
// --list prints the check ids and computes nothing. A FAIL already seen is kept (rc 1).

#include "ggml-cuda/graph-exec.h"

#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

static int  n_checks = 0;
static int  n_failed = 0;
static bool g_list   = false;

static void check(bool ok, const std::string & id, const std::string & text) {
    if (g_list) {
        printf("LIST %s\n", id.c_str());
        return;
    }
    n_checks++;
    n_failed += ok ? 0 : 1;
    printf("%s %s | %s\n", ok ? "PASS" : "FAIL", id.c_str(), text.c_str());
}

// the warmup logic of graph_compute before it moved into ggml_cuda_graph_next_step (b5, ggml-cuda.cu), unchanged except for the logs
static ggml_cuda_graph_step step_before(bool warmup_complete, bool properties_changed, bool have_executables) {
    bool use_cuda_graph = false;
    bool cuda_graph_update_required = false;
    if (!warmup_complete) {
        if (!properties_changed) {
            warmup_complete = true;
            use_cuda_graph = true;
            cuda_graph_update_required = true;
        }
    } else {
        if (properties_changed) {
            warmup_complete = false;
        } else {
            use_cuda_graph = true;
            cuda_graph_update_required = !have_executables;
        }
    }
    return { use_cuda_graph, cuda_graph_update_required, warmup_complete };
}

static std::string step_text(const ggml_cuda_graph_step & s) {
    return std::string("use ") + (s.use_graph ? "1" : "0") + " capture " + (s.capture ? "1" : "0") + " warm " + (s.warmup_complete ? "1" : "0");
}

static void step_cases() {
    for (int m = 0; m < 8; ++m) {
        const bool warm = m & 1, changed = m & 2, have = m & 4;
        const ggml_cuda_graph_step a = ggml_cuda_graph_next_step(warm, changed, have);
        const ggml_cuda_graph_step b = step_before(warm, changed, have);
        const bool ok = a.use_graph == b.use_graph && a.capture == b.capture && a.warmup_complete == b.warmup_complete;
        char id[64];
        snprintf(id, sizeof(id), "step/warm%d-changed%d-exec%d", int(warm), int(changed), int(have));
        check(ok, id, "got " + step_text(a) + ", before " + step_text(b));
    }
}

// Keep both graph keys and the visible tensor properties unchanged across the private copy's lifetime.
static void layout_cases() {
    ggml_cuda_layout_epoch device, other;
    uint64_t a = 0, b = 0, c = 0;
    std::vector<int> first { 1, 2 }, second { 3 }, unrelated { 4 };
    device.refresh(a, first);
    check(first.size() == 2, "layout/stable", "keep captured graphs for unchanged weights");
    device.changed(); // successful registration
    device.refresh(a, first);
    other.refresh(c, unrelated);
    check(first.empty() && second.size() == 1 && unrelated.size() == 1, "layout/publish", "only the computing backend clears its keys");
    first.push_back(5);
    device.refresh(a, first);
    check(first.size() == 1, "layout/replay", "a stable layout permits replay");
    device.changed(); // retirement, followed by a refusal with no new copy
    device.refresh(a, first);
    device.refresh(b, second);
    other.refresh(c, unrelated);
    check(first.empty() && second.empty() && unrelated.size() == 1, "layout/retire", "both backends drop stale launches even if one skipped publication");
}

static void choice_cases() {
    struct c_case { const char * id; bool have, allowed; ggml_cuda_graph_exec_action want; };
    const c_case cs[] = {
        { "choose/no-exec-update-allowed", false, true,  GGML_CUDA_GRAPH_EXEC_NEW     },
        { "choose/no-exec-no-update",      false, false, GGML_CUDA_GRAPH_EXEC_NEW     },
        { "choose/exec-update-allowed",    true,  true,  GGML_CUDA_GRAPH_EXEC_UPDATE  },
        { "choose/exec-no-update",         true,  false, GGML_CUDA_GRAPH_EXEC_REPLACE },
    };
    for (const c_case & c : cs) {
        const ggml_cuda_graph_exec_action got = ggml_cuda_graph_exec_choose(c.have, c.allowed);
        check(got == c.want, c.id, std::string("got ") + ggml_cuda_graph_exec_action_name(got) + ", expected " +
              ggml_cuda_graph_exec_action_name(c.want));
    }
    struct a_case { const char * id; bool hip, reinst, want; };
    const a_case as[] = {
        { "allowed/cuda-entry-on",  false, true,  true  },
        { "allowed/cuda-entry-off", false, false, true  },
        { "allowed/hip-entry-on",   true,  true,  false },
        { "allowed/hip-entry-off",  true,  false, true  },
    };
    for (const a_case & a : as) {
        const bool got = ggml_cuda_graph_exec_update_allowed(a.hip, a.reinst);
        check(got == a.want, a.id, std::string("update allowed ") + (got ? "yes" : "no") + ", expected " + (a.want ? "yes" : "no"));
    }
}

// one graph key of the backend: its warmup state, the properties of its last call, and per chunk the properties of the capture the
// executable was instantiated from (origin), of the last capture applied to it (by instantiate or update) and its number of updates
struct key_model {
    struct exec {
        int origin;
        int applied;
        int n_updates;
    };
    bool              warm  = false;
    int               props = -1; // none yet: the first call always differs
    std::vector<exec> execs;

    std::string letters;
    int n_new = 0, n_update = 0, n_replace = 0;
    int n_captures = 0;
    int n_foreign_launches = 0; // launches of a chunk executable whose origin is not the properties of the call
    int n_updated_launches = 0; // launches of a chunk executable that was updated (it relies on the update)
    int n_stale_launches   = 0; // launches of a chunk executable whose last applied capture is not the properties of the call

    // the end of a chunk capture in the order of ggml_cuda_graph_launch_chunk, and the capture counter of graph_compute
    bool trace           = false; // GGML_KPERF_TRACE=hip.graph_reinst: one trace line per captured chunk
    int  capture_counter = 0;     // raised when a capture starts, lowered when its last chunk is launched
    int  n_live_graphs   = 0;     // captured graphs not destroyed yet
    int  n_chunks_captured = 0;
    int  n_chunks_launched = 0;   // chunks launched at the end of their capture
    int  n_trace_logged = 0, n_trace_lost = 0;

    // one call with properties p whose ggml graph is captured as n_chunks chunks
    void call(int p, int n_chunks, bool update_allowed) {
        const bool changed = p != props;
        props = p;
        const ggml_cuda_graph_step s = ggml_cuda_graph_next_step(warm, changed, !execs.empty());
        warm = s.warmup_complete;
        if (!s.use_graph) {
            letters += 'D';
            return;
        }
        if (s.capture) {
            letters += 'K';
            n_captures++;
            capture_counter++;
            for (int idx = 0; idx < n_chunks; ++idx) {
                n_chunks_captured++;
                n_live_graphs++; // cudaStreamEndCapture
                const ggml_cuda_graph_exec_action action = ggml_cuda_graph_exec_choose(idx < (int) execs.size(), update_allowed);
                switch (action) {
                    case GGML_CUDA_GRAPH_EXEC_NEW:
                        execs.push_back({ p, p, 0 });
                        n_new++;
                        break;
                    case GGML_CUDA_GRAPH_EXEC_UPDATE:
                        execs[idx].applied = p;
                        execs[idx].n_updates++;
                        n_update++;
                        break;
                    case GGML_CUDA_GRAPH_EXEC_REPLACE:
                        execs[idx] = { p, p, 0 };
                        n_replace++;
                        break;
                }
                n_live_graphs--;     // cudaGraphDestroy
                n_chunks_launched++; // cudaGraphLaunch
                if (trace) {
                    const bool logged = ggml_cuda_graph_exec_trace(action, true, (size_t) idx, 512, 1);
                    n_trace_logged += logged;
                    n_trace_lost   += !logged;
                }
            }
            // the chunks left over from a longer graph are destroyed
            execs.resize(n_chunks);
            capture_counter--;
        } else {
            letters += 'R';
        }
        for (const exec & e : execs) {
            n_foreign_launches += e.origin != p;
            n_updated_launches += e.n_updates > 0;
            n_stale_launches   += e.applied != p;
        }
    }
};

struct seq_call {
    int props;
    int n_chunks;
};

static key_model run_seq(const std::vector<seq_call> & calls, bool update_allowed) {
    key_model k;
    for (const seq_call & c : calls) {
        k.call(c.props, c.n_chunks, update_allowed);
    }
    return k;
}

static std::string counts_text(const key_model & k) {
    char buf[256];
    snprintf(buf, sizeof(buf), "letters %s captures %d new %d update %d replace %d launches foreign %d updated %d stale %d",
             k.letters.c_str(), k.n_captures, k.n_new, k.n_update, k.n_replace, k.n_foreign_launches, k.n_updated_launches,
             k.n_stale_launches);
    return buf;
}

// a sequence: the letters it must give in both arms, and the counts per arm (update path = hip.graph_reinst off or CUDA; default = on)
struct seq_case {
    const char *          id;
    std::vector<seq_call> calls;
    const char *          letters;
    int                   n_new;
    int                   n_changed; // updates of the update path = replacements of the default
    int                   n_foreign; // foreign launches of the update path (the default must have none)
    int                   n_updated; // updated launches of the update path (the default must have none)
};

static void seq_cases() {
    const int C = 6; // chunks of a decode graph of about 2900 nodes at GGML_CUDA_GRAPH_CHUNK_SIZE 512
    const int A = 1, B = 2, X = 3;
    const seq_case cs[] = {
        // a slot held a graph of class A (direct run, capture, replays); the slot is rebuilt for class B with the same key: the first B call
        // runs directly, the second is captured onto the executables of A, the third replays them
        { "seq/slot-rebuild-other-class", { { A, C }, { A, C }, { A, C }, { A, C }, { B, C }, { B, C }, { B, C } },
            "DKRRDKR", C, C, 2*C, 2*C },
        // a key whose calls alternate between two classes, two calls each (back on class A the executables run A's capture again)
        { "seq/alternating-classes", { { A, C }, { A, C }, { B, C }, { B, C }, { A, C }, { A, C }, { B, C }, { B, C } },
            "DKDKDKDK", C, 3*C, 2*C, 3*C },
        // single calls of another class in between: each one resets the warmup, nothing is captured for it, and the next capture of A
        // updates the executables with A's own capture
        { "seq/single-other-calls", { { A, C }, { A, C }, { A, C }, { B, C }, { A, C }, { A, C }, { X, C }, { A, C }, { A, C } },
            "DKRDDKDDK", C, 2*C, 0, 2*C },
        // the chunk count grows and shrinks: the extra chunks are new, the others are updated or replaced, the left-over ones dropped
        { "seq/chunks-grow-shrink", { { A, 2 }, { A, 2 }, { B, 4 }, { B, 4 }, { B, 4 }, { X, 1 }, { X, 1 }, { X, 1 } },
            "DKDKRDKR", 4, 2 + 1, 2 + 2 + 1 + 1, 2 + 2 + 1 + 1 },
        // equal properties all the time: one capture, then replays; no update in either arm
        { "seq/steady", { { A, C }, { A, C }, { A, C }, { A, C }, { A, C } },
            "DKRRR", C, 0, 0, 0 },
    };
    for (const seq_case & c : cs) {
        const key_model upd = run_seq(c.calls, ggml_cuda_graph_exec_update_allowed(true, false));
        const key_model def = run_seq(c.calls, ggml_cuda_graph_exec_update_allowed(true, true));
        const std::string id = c.id;
        check(upd.letters == c.letters && def.letters == c.letters, id + "/letters",
              std::string("update path ") + upd.letters + ", default " + def.letters + ", expected " + c.letters);
        check(upd.n_new == c.n_new && upd.n_update == c.n_changed && upd.n_replace == 0 && upd.n_foreign_launches == c.n_foreign &&
              upd.n_updated_launches == c.n_updated && upd.n_stale_launches == 0, id + "/update-path", counts_text(upd));
        check(def.n_new == c.n_new && def.n_update == 0 && def.n_replace == c.n_changed && def.n_foreign_launches == 0 &&
              def.n_updated_launches == 0 && def.n_stale_launches == 0, id + "/default", counts_text(def));
    }
}

// random sequences: classes 0..3, run lengths 1..4, chunk counts 1..8 per class. The default has no update and no foreign launch; the
// letters, the captures and the new executables equal those of the update path, and its replacements equal the updates there.
static void random_cases() {
    std::mt19937 rng(20261213);
    const int n_seq = 2000;
    int bad_update = 0, bad_foreign = 0, bad_same = 0, bad_stale = 0;
    long total_updates = 0, total_foreign_upd = 0;
    for (int s = 0; s < n_seq && !g_list; ++s) {
        int chunks_of[4];
        for (int & n : chunks_of) {
            n = 1 + (int) (rng() % 8);
        }
        std::vector<seq_call> calls;
        const int n_runs = 1 + (int) (rng() % 12);
        for (int r = 0; r < n_runs; ++r) {
            const int cls = (int) (rng() % 4);
            const int len = 1 + (int) (rng() % 4);
            for (int i = 0; i < len; ++i) {
                calls.push_back({ cls, chunks_of[cls] });
            }
        }
        const key_model upd = run_seq(calls, ggml_cuda_graph_exec_update_allowed(true, false));
        const key_model def = run_seq(calls, ggml_cuda_graph_exec_update_allowed(true, true));
        bad_update  += def.n_update != 0;
        bad_foreign += def.n_foreign_launches != 0 || def.n_updated_launches != 0;
        bad_stale   += def.n_stale_launches != 0 || upd.n_stale_launches != 0;
        bad_same    += def.letters != upd.letters || def.n_captures != upd.n_captures || def.n_new != upd.n_new ||
                       def.n_replace != upd.n_update;
        total_updates     += upd.n_update;
        total_foreign_upd += upd.n_foreign_launches;
    }
    char buf[256];
    snprintf(buf, sizeof(buf), "%d sequences: default with updates %d, with foreign or updated launches %d", n_seq, bad_update, bad_foreign);
    check(bad_update == 0 && bad_foreign == 0, "random/default-no-update", buf);
    snprintf(buf, sizeof(buf), "%d sequences differ in letters, captures, new executables or replacements vs updates", bad_same);
    check(bad_same == 0, "random/same-calls-as-update-path", buf);
    snprintf(buf, sizeof(buf), "%d sequences with a stale launch in either arm", bad_stale);
    check(bad_stale == 0, "random/no-stale-launch", buf);
    // the random sequences reach the case the default removes: updates and foreign launches on the update path
    snprintf(buf, sizeof(buf), "update path: %ld updates, %ld foreign launches", total_updates, total_foreign_upd);
    check(total_updates > 0 && total_foreign_upd > 0, "random/update-path-reached", buf);
}

// log callbacks for the trace cases: one keeps the last line, the other throws on every trace line
static std::string g_last_line;
static int         g_n_thrown = 0;

static void keep_line_cb(enum ggml_log_level level, const char * text, void * user_data) {
    (void) level;
    (void) user_data;
    g_last_line = text;
}

static void throwing_cb(enum ggml_log_level level, const char * text, void * user_data) {
    (void) level;
    (void) user_data;
    if (strncmp(text, "HIP_GRAPH_REINST ", 17) == 0) {
        g_n_thrown++;
        throw std::runtime_error("log sink failed");
    }
}

// a sequence through the key model with the trace on; an exception that leaves the model stops the sequence (escaped)
static key_model run_seq_traced(const std::vector<seq_call> & calls, bool update_allowed, bool & escaped) {
    key_model k;
    k.trace = true;
    escaped = false;
    try {
        for (const seq_call & c : calls) {
            k.call(c.props, c.n_chunks, update_allowed);
        }
    } catch (...) {
        escaped = true;
    }
    return k;
}

static void trace_cases() {
    struct l_case { const char * id; ggml_cuda_graph_exec_action a; bool updated; const char * want; };
    const l_case ls[] = {
        { "trace/label-new",           GGML_CUDA_GRAPH_EXEC_NEW,     true,  "new"           },
        { "trace/label-update",        GGML_CUDA_GRAPH_EXEC_UPDATE,  true,  "update"        },
        { "trace/label-update-failed", GGML_CUDA_GRAPH_EXEC_UPDATE,  false, "update-failed" },
        { "trace/label-replace",       GGML_CUDA_GRAPH_EXEC_REPLACE, true,  "replace"       },
    };
    for (const l_case & c : ls) {
        const std::string got = ggml_cuda_graph_exec_trace_label(c.a, c.updated);
        check(got == c.want, c.id, "got " + got + ", expected " + c.want);
    }

    bool logged = false, threw_raw = false, escaped = false, logged_throwing = true;
    std::string line;
    if (!g_list) {
        ggml_log_set(keep_line_cb, nullptr);
        logged = ggml_cuda_graph_exec_trace(GGML_CUDA_GRAPH_EXEC_REPLACE, true, 3, 517, 1234);
        line   = g_last_line;
        ggml_log_set(throwing_cb, nullptr);
        try {
            GGML_LOG_INFO("HIP_GRAPH_REINST replace chunk 0 graph_nodes 1 us 1\n");
        } catch (const std::runtime_error &) {
            threw_raw = true;
        }
        try {
            logged_throwing = ggml_cuda_graph_exec_trace(GGML_CUDA_GRAPH_EXEC_REPLACE, true, 2, 512, 1);
        } catch (...) {
            escaped = true;
        }
        ggml_log_set(nullptr, nullptr);
    }
    const std::string want_line = "HIP_GRAPH_REINST replace chunk 3 graph_nodes 517 us 1234\n";
    const std::string shown = !line.empty() && line.back() == '\n' ? line.substr(0, line.size() - 1) + "\\n" : line;
    check(logged && line == want_line, "trace/line-text", "logged " + std::string(logged ? "yes" : "no") + ", line '" + shown + "'");
    // without this the throwing case below would not be reached
    check(threw_raw, "trace/logger-passes-exception", std::string("GGML_LOG_INFO with a throwing callback threw: ") + (threw_raw ? "yes" : "no"));
    check(!escaped && !logged_throwing, "trace/throwing-callback-kept",
          std::string("escaped ") + (escaped ? "yes" : "no") + ", reported logged " + (logged_throwing ? "yes" : "no"));

    // the slot rebuild (6 chunks per capture: new, then update or replace) and a growing / shrinking chunk count, with a callback that
    // throws on every trace line: the same letters and counts as without the trace, every chunk launched, no captured graph left, the
    // capture counter back at 0, and every line lost (thrown and kept), in both arms
    const int C = 6, A = 1, B = 2, X = 3;
    const std::vector<seq_call> calls = { { A, C }, { A, C }, { A, C }, { B, C }, { B, C }, { B, C }, { X, 2 }, { X, 2 }, { A, 8 }, { A, 8 } };
    for (int arm = 0; arm < 2; ++arm) {
        const bool update_allowed = ggml_cuda_graph_exec_update_allowed(true, arm != 0); // arm 0: hip.graph_reinst off
        const std::string id = std::string("trace/seq-throwing-callback-") + (arm == 0 ? "update-path" : "default");
        if (g_list) {
            check(false, id, "");
            continue;
        }
        const key_model plain = run_seq(calls, update_allowed);
        g_n_thrown = 0;
        ggml_log_set(throwing_cb, nullptr);
        bool esc = false;
        const key_model tr = run_seq_traced(calls, update_allowed, esc);
        ggml_log_set(nullptr, nullptr);
        const bool ok = !esc && tr.letters == plain.letters && counts_text(tr) == counts_text(plain) && tr.capture_counter == 0 &&
                        tr.n_live_graphs == 0 && tr.n_chunks_launched == tr.n_chunks_captured && tr.n_chunks_captured > 0 &&
                        tr.n_trace_logged == 0 && tr.n_trace_lost == tr.n_chunks_captured && g_n_thrown == tr.n_chunks_captured &&
                        (arm == 0 ? tr.n_update > 0 && tr.n_replace == 0 : tr.n_replace > 0 && tr.n_update == 0);
        char buf[384];
        snprintf(buf, sizeof(buf), "escaped %s, %s; counter %d live graphs %d chunks captured %d launched %d lines logged %d lost %d thrown %d",
                 esc ? "yes" : "no", counts_text(tr).c_str(), tr.capture_counter, tr.n_live_graphs, tr.n_chunks_captured,
                 tr.n_chunks_launched, tr.n_trace_logged, tr.n_trace_lost, g_n_thrown);
        check(ok, id, buf);
    }
}

int main(int argc, char ** argv) {
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--list") == 0) {
            g_list = true;
        } else {
            printf("INVALID unknown argument %s\n", argv[i]);
            return 3;
        }
    }
    step_cases();
    layout_cases();
    choice_cases();
    seq_cases();
    random_cases();
    trace_cases();
    if (!g_list) {
        printf("checks: %d executed, %d failed\n", n_checks, n_failed);
    }
    return g_list ? 0 : n_failed == 0 && n_checks > 0 ? 0 : 1;
}
