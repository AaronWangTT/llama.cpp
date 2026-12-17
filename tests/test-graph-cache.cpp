// host.graph_cache: a context that keeps the graphs of several batch shapes built gives the same results as one that builds every
// graph again.
//
//   test-graph-cache -m MODEL [-ngl N]
//
// MODEL must keep recurrent-state snapshots for rollback (n_rs_seq > 0: qwen35, qwen35moe, qwen4exp, ...), otherwise the cache is
// off in every context and the test only checks that. The scenarios plain, samplers and growth run one fixed script of decodes in
// fresh contexts:
//   off  LLAMA_GRAPH_CACHE=0 (the reference: one graph per arena, built again for each new shape)
//   on   the default number of cached graphs (n_rs_seq + 5)
//   one  LLAMA_GRAPH_CACHE=1: one cached graph, so the shapes of the script evict each other and other shapes are built again
//        in the same arenas (the device graph of an arena is keyed by its first node and must be captured again)
//   perm on with LLAMA_GRAPH_CACHE_PERMUTE=1 (a hook for this test): before each allocation of a cached graph one MUL_MAT moves
//        in front of an earlier one that reads the same input, as the graph_optimize of a backend reorders the nodes of the
//        split graphs (views of the nodes of the graph; the CPU backend does not); a cached graph allocated again must get back
//        the node order and the sources as built
//   fail on with LLAMA_GRAPH_CACHE_FAIL=2 (a hook for tests): every 2nd allocation of a cached graph fails, by turns as an
//        allocation that fails (the graph gets no addresses) and as a graph that splits otherwise (allocated, then dropped); the
//        context must drop the graph and build it again in the same ubatch (the hook logs each allocation: each failure must be
//        followed by the allocation of a new graph)
// and compares every output of every step bit for bit with off: the logits rows of the sequences without a backend sampler, the
// token and the probabilities of the sequences with one. Scenarios:
//   plain    no backend sampler: 3 sequences, ubatches of 1 to 3 sequences with 1 to 4 tokens each (the verify and catch-up
//            shapes of speculative decoding), also ubatches without outputs (their input leafs are set but read by no
//            output, as the store-only MTP graphs); on must reuse more graphs than off
//   samplers seq 0 and 1 with chains of penalties, logit_bias, top_k, temp and dist, seq 2 without. The penalties sampler goes to
//            the backend only with one output per sequence (n_outputs_max_per_seq is 4 here), and only the leading backend
//            samplers of a chain run there, so these chains sample on the CPU and the graphs have no sampler inputs
//   growth   plain, and in the middle a long prompt of an empty fourth sequence grows the KV view and with it the compute buffers
//            of the scheduler (the old buffers are freed), then llama_memory_seq_rm removes the whole sequence (recurrent models
//            roll back only n_rs_seq tokens, a whole sequence always), so the KV view and the shapes of before come back: the
//            graphs cached before the growth are allocated again in the new buffers; on must reuse more graphs than off
// With GGML_KPERF_OFF=host.graph_cache no context keeps graphs: on, one and perm must give the outputs and the graph reuse of off, and
// the permutation hook must move nothing.
// allocfail: seq 0 and 1 with backend chains that write graph inputs (logit_bias, temp, dist; no top_k, the top-k of a device
// gives its candidates in any order), seq 2 without. Every graph applies the samplers, so the cache takes no graph but the active
// one (the samplers point into the graph built last, llm_graph_result::sampling_has_inputs). After the cycles: one more step with
// the shape of the last step of the cycle, then a prompt of 7 tokens of an empty fourth sequence (a shape of its own), which is
// removed again. Runs: off, on, count (LLAMA_GRAPH_CACHE_FAIL=0: the hook fails nothing and counts the k new graphs before the
// prompt of seq 3) and fail (LLAMA_GRAPH_CACHE_FAIL=0,<k+1>): the prompt of seq 3 is first tried once before that step, and the
// allocation of its graph (the samplers applied to it) fails. That decode must fail with an allocation error (it removes seq 3,
// which held no cell before), and the step must not take the graph built last before it (the samplers point into the graph without
// addresses): it must build its graph again. The outputs (also the logits of seq 3) must be the outputs of off.
// With GGML_KPERF_OFF=host.graph_cache no context keeps graphs and the fault hook is never armed: the fail runs and the runs of
// allocfail must give the outputs and the graph reuse of off, and the hook must log nothing. allocfail then does not try the prompt
// of seq 3 before the step (the decode would not fail, and the prompt would be decoded twice at the same positions).
#include "common.h"
#include "ggml-kperf.h"
#include "llama.h"

#include <algorithm>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static int n_fail = 0;

static void check(bool ok, const std::string & what) {
    printf("%s: %s\n", ok ? "OK  " : "FAIL", what.c_str());
    if (!ok) {
        n_fail++;
    }
}

static uint64_t fnv1a(const void * data, size_t n, uint64_t h = 1469598103934665603ULL) {
    const uint8_t * p = (const uint8_t *) data;
    for (size_t i = 0; i < n; ++i) {
        h = (h ^ p[i]) * 1099511628211ULL;
    }
    return h;
}

// one step of the script: tokens per sequence (0 = the sequence is not in the ubatch); every token is an output, or none
struct step {
    int  n[3];
    bool out = true;
};

// one line of the fault hook of the context (LLAMA_GRAPH_CACHE_FAIL): one allocation of a graph
struct fail_event {
    bool cached = false; // a cached graph allocated again, else a new graph
    bool smpl   = false; // the samplers point into the cached graph, or were applied to the new graph
    int  fail   = 0;     // 0 - allocated, 1 - fails, not allocated, 2 - fails, allocated, splits otherwise
};

struct run_result {
    std::vector<uint64_t> outputs; // per output of every step: hash of the logits row, or of the token and the probabilities
    std::vector<llama_token> tokens;
    int32_t n_reused = 0;
    uint32_t n_cache = 0;
    bool ok = false;
    std::vector<fail_event> events; // LLAMA_GRAPH_CACHE_FAIL
    int     n_new_attempt = -1;     // allocfail: the allocations of new graphs before the decode of seq 3 is tried
    int32_t attempt_rc    = 0;      // allocfail: the result of that decode
    size_t  i_attempt     = 0;      // allocfail: the number of events after that decode
};

enum scenario { SC_PLAIN, SC_SAMPLERS, SC_GROWTH, SC_ALLOCFAIL };

// the lines of the hooks of the context (LLAMA_GRAPH_CACHE_PERMUTE, LLAMA_GRAPH_CACHE_FAIL) are counted, the others go to stderr
static int n_permuted = 0;
static std::vector<fail_event> fail_events;

static void log_cb(ggml_log_level level, const char * text, void * user_data) {
    GGML_UNUSED(level);
    GGML_UNUSED(user_data);
    if (strstr(text, "LLAMA_GRAPH_CACHE_PERMUTE: ") != nullptr) {
        n_permuted++;
        return;
    }
    if (const char * p = strstr(text, "LLAMA_GRAPH_CACHE_FAIL: ")) {
        fail_event ev;
        ev.cached = strstr(p, ": cached graph ") != nullptr;
        ev.smpl   = strstr(p, " (samplers)") != nullptr;
        ev.fail   = strstr(p, "fails, not allocated") ? 1 : strstr(p, "fails, allocated, splits otherwise") ? 2 : 0;
        fail_events.push_back(ev);
        return;
    }
    fputs(text, stderr);
}

// the failures of a run by kind; rebuilt: every failure of a cached graph is followed by the allocation of a new graph (the graph
// built again in the same ubatch)
struct fail_stats {
    int  n_cached[3] = { 0, 0, 0 }; // the allocations of cached graphs by result (fail_event::fail)
    bool rebuilt     = true;
};

static fail_stats get_fail_stats(const std::vector<fail_event> & ev) {
    fail_stats st;
    for (size_t i = 0; i < ev.size(); ++i) {
        if (!ev[i].cached) {
            continue;
        }
        st.n_cached[ev[i].fail]++;
        if (ev[i].fail != 0) {
            st.rebuilt = st.rebuilt && i + 1 < ev.size() && !ev[i + 1].cached && ev[i + 1].fail == 0;
        }
    }
    return st;
}

static void set_env(const char * name, const char * val) {
    if ((val ? setenv(name, val, 1) : unsetenv(name)) != 0) {
        perror(name);
        std::exit(2);
    }
}

// fail_env: LLAMA_GRAPH_CACHE_FAIL; attempt (allocfail): the prompt of seq 3 is tried once before the step after the cycles
static run_result run(llama_model * model, scenario sc, const char * cache_env, bool permute = false, const char * fail_env = nullptr, bool attempt = false, const char * test_flag = "1") {
    run_result r;
    set_env("LLAMA_GRAPH_CACHE", cache_env);
    set_env("LLAMA_GRAPH_CACHE_PERMUTE", permute ? "1" : nullptr);
    set_env("LLAMA_GRAPH_CACHE_FAIL", fail_env);
    fail_events.clear();

    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int32_t n_vocab = llama_vocab_n_tokens(vocab);

    std::vector<llama_sampler *> chains;
    std::vector<llama_sampler_seq_config> configs;
    if (sc == SC_SAMPLERS || sc == SC_ALLOCFAIL) {
        const llama_logit_bias bias[2] = { { 1, -0.5f }, { 2, 0.25f } };
        for (llama_seq_id s = 0; s < 2; ++s) {
            llama_sampler * chain = llama_sampler_chain_init(llama_sampler_chain_default_params());
            if (sc == SC_SAMPLERS) {
                llama_sampler_chain_add(chain, llama_sampler_init_penalties(n_vocab, 64, 1.1f, 0.0f, 0.0f));
            }
            llama_sampler_chain_add(chain, llama_sampler_init_logit_bias(n_vocab, 2, bias));
            if (sc == SC_SAMPLERS) {
                llama_sampler_chain_add(chain, llama_sampler_init_top_k(40));
            }
            llama_sampler_chain_add(chain, llama_sampler_init_temp(0.8f));
            llama_sampler_chain_add(chain, llama_sampler_init_dist(1234 + s));
            chains.push_back(chain);
            configs.push_back({ s, chain });
        }
    }

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx                 = 4096;
    cp.n_batch               = 2048;
    cp.n_ubatch              = 512;
    cp.n_seq_max             = 4;
    cp.kv_unified            = true;
    cp.n_rs_seq              = 3;
    cp.n_outputs_max_per_seq = 4;
    cp.samplers              = configs.empty() ? nullptr : configs.data();
    cp.n_samplers            = configs.size();

    set_env("LLAMA_TEST_FLAG", permute || fail_env ? test_flag : nullptr);
    llama_context * ctx = llama_init_from_model(model, cp);
    set_env("LLAMA_TEST_FLAG", nullptr);
    if (ctx == nullptr) {
        fprintf(stderr, "failed to create the context\n");
        for (auto * c : chains) { llama_sampler_free(c); }
        return r;
    }

    // a fixed token stream (no tokenizer needed): ids from a small LCG, away from the control tokens at the start (100 ids, less
    // in the small vocabularies of generated test models)
    uint32_t lcg = 12345;
    const int32_t id0 = std::min(100, n_vocab / 4);
    auto next_id = [&]() { lcg = lcg*1103515245u + 12345u; return (llama_token) (id0 + (lcg >> 8) % (uint32_t) (n_vocab - 2*id0)); };

    llama_pos pos[4] = { 0, 0, 0, 0 };
    llama_token last[4] = { 0, 0, 0, 0 };
    bool ok = true;

    auto decode = [&](common_batch & b) {
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b.get()) != 0) {
            fprintf(stderr, "decode failed\n");
            ok = false;
            return false;
        }
        return true;
    };

    // read the outputs of a batch: the next input of each sequence is the token of its last output
    auto collect = [&](const common_batch & b) {
        for (int32_t i = 0; i < b.size(); ++i) {
            if (!b.tokens[i].output) {
                continue;
            }
            const llama_seq_id s = b.tokens[i].seq_id;
            uint64_t h;
            llama_token tok;
            if (s < (llama_seq_id) chains.size()) {
                tok = llama_sampler_sample(chains[s], ctx, i);
                const float * probs = llama_get_sampled_probs_ith(ctx, i);
                const uint32_t n_probs = llama_get_sampled_probs_count_ith(ctx, i);
                h = fnv1a(&tok, sizeof(tok));
                if (probs != nullptr) {
                    h = fnv1a(probs, n_probs*sizeof(float), h);
                }
            } else {
                const float * logits = llama_get_logits_ith(ctx, i);
                if (logits == nullptr) {
                    ok = false;
                    return;
                }
                h = fnv1a(logits, (size_t) n_vocab*sizeof(float));
                tok = 0;
                for (int32_t v = 1; v < n_vocab; ++v) {
                    tok = logits[v] > logits[tok] ? v : tok;
                }
            }
            r.outputs.push_back(h);
            r.tokens.push_back(tok);
            last[s] = tok;
        }
    };

    // prompts: 40 tokens per sequence in one batch, the last token of each an output
    {
        common_batch b(ctx);
        for (llama_seq_id s = 0; s < 3; ++s) {
            for (int i = 0; i < 40; ++i) {
                b.add(next_id(), pos[s]++, s, i == 39);
            }
        }
        if (decode(b)) {
            collect(b);
        }
    }

    // the verify / catch-up shapes of speculative decoding with 1 to 3 sequences
    const std::vector<step> cycle = {
        { { 1, 0, 0 } }, { { 1, 1, 0 } }, { { 4, 0, 0 } }, { { 1, 1, 1 } }, { { 0, 2, 0 } }, { { 4, 1, 0 } },
        { { 0, 0, 1 } }, { { 2, 0, 2 } }, { { 2, 0, 0 }, false }, { { 1, 0, 0 } }, { { 3, 3, 0 } }, { { 1, 1, 0 }, false },
        { { 1, 1, 0 } }, { { 4, 0, 0 } },
    };
    auto run_step = [&](const step & st) {
        common_batch b(ctx);
        for (llama_seq_id s = 0; s < 3; ++s) {
            for (int k = 0; k < st.n[s]; ++k) {
                // the first token of a sequence is its last output, the others continue the stream (a draft)
                b.add(k == 0 ? last[s] : next_id(), pos[s]++, s, st.out);
            }
        }
        if (!decode(b)) {
            return false;
        }
        collect(b);
        return true;
    };
    auto run_cycle = [&](int n_rounds) {
        for (int round = 0; round < n_rounds && ok; ++round) {
            for (const step & st : cycle) {
                if (!run_step(st)) {
                    return;
                }
            }
        }
    };

    run_cycle(2);
    if (ok && sc == SC_GROWTH) {
        // a long prompt of the empty seq 3 (3 ubatches) grows the KV view and the compute buffers, then the whole sequence is
        // removed again; its output is not compared (seq 3 has no part in the other steps)
        common_batch b(ctx);
        for (int i = 0; i < 1536; ++i) {
            b.add(next_id(), i, 3, i == 1535);
        }
        decode(b);
        if (!llama_memory_seq_rm(llama_get_memory(ctx), 3, -1, -1)) {
            fprintf(stderr, "llama_memory_seq_rm of seq 3 failed\n");
            ok = false;
        }
    }
    if (ok && sc == SC_ALLOCFAIL) {
        // the prompt of the empty seq 3, its last token an output
        std::vector<llama_token> p3(7);
        for (auto & t : p3) {
            t = next_id();
        }
        auto batch3 = [&]() {
            common_batch b(ctx);
            for (int i = 0; i < (int) p3.size(); ++i) {
                b.add(p3[i], i, 3, i + 1 == (int) p3.size());
            }
            return b;
        };
        r.n_new_attempt = (int) std::count_if(fail_events.begin(), fail_events.end(), [](const fail_event & e) { return !e.cached; });
        if (attempt) {
            common_batch b = batch3();
            r.attempt_rc = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b.get());
            r.i_attempt  = fail_events.size();
            // the decode did not fail (a check of the caller fails then): seq 3 is removed again, so that its prompt below is not
            // decoded twice at the same positions
            if (r.attempt_rc == 0 && !llama_memory_seq_rm(llama_get_memory(ctx), 3, -1, -1)) {
                fprintf(stderr, "llama_memory_seq_rm of seq 3 failed\n");
                ok = false;
            }
        }
        // the shape of the last step of the cycle: its graph is the one built last (before a failed try of seq 3)
        run_step(cycle.back());
        if (ok) {
            common_batch b = batch3();
            if (decode(b)) {
                collect(b);
            }
        }
        if (ok && !llama_memory_seq_rm(llama_get_memory(ctx), 3, -1, -1)) {
            fprintf(stderr, "llama_memory_seq_rm of seq 3 failed\n");
            ok = false;
        }
    }
    run_cycle(2);

    r.n_reused = llama_perf_context(ctx).n_reused;
    r.ok = ok;
    r.events = fail_events;
    llama_free(ctx);
    for (auto * c : chains) {
        llama_sampler_free(c);
    }
    return r;
}

int main(int argc, char ** argv) {
    std::string path;
    int ngl = 999;
    for (int i = 1; i < argc; ++i) {
        if ((!strcmp(argv[i], "-m") || !strcmp(argv[i], "--model")) && i + 1 < argc) {
            path = argv[++i];
        } else if ((!strcmp(argv[i], "-ngl") || !strcmp(argv[i], "--n-gpu-layers")) && i + 1 < argc) {
            ngl = atoi(argv[++i]);
        } else {
            fprintf(stderr, "usage: %s -m MODEL [-ngl N]\n", argv[0]);
            return 2;
        }
    }
    if (path.empty()) {
        fprintf(stderr, "usage: %s -m MODEL [-ngl N]\n", argv[0]);
        return 2;
    }

    // These overrides would act only in the runs that enable the graph cache hooks.
    for (const char * name : { "LLAMA_TEST_FLAG", "LLAMA_TEST_SCHED_ARM", "LLAMA_TEST_ONE_SEQ_OFF", "LLAMA_TEST_KPOOL_FORCE" }) {
        if (getenv(name)) {
            fprintf(stderr, "unset %s before running this test\n", name);
            return 2;
        }
    }

    llama_backend_init();
    llama_log_set(log_cb, nullptr);
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = ngl;
    llama_model * model = llama_model_load_from_file(path.c_str(), mp);
    if (model == nullptr) {
        fprintf(stderr, "failed to load %s\n", path.c_str());
        return 2;
    }

    const bool entry_on = ggml_kperf_on(GGML_KPERF_HOST_GRAPH_CACHE);
    printf("host.graph_cache %s\n", entry_on ? "on" : "off (GGML_KPERF_OFF)");

    const char * names[] = { "plain", "samplers", "growth", "allocfail" };
    auto print_hash = [&](const std::string & n, const run_result & off) {
        uint64_t h = 1469598103934665603ULL;
        for (uint64_t x : off.outputs) {
            h = fnv1a(&x, sizeof(x), h);
        }
        printf("HASH %s %016" PRIx64 "\n", n.c_str(), h);
    };
    for (scenario sc : { SC_PLAIN, SC_SAMPLERS, SC_GROWTH }) {
        const run_result off = run(model, sc, "0");
        const run_result on  = run(model, sc, nullptr);
        const run_result one = run(model, sc, "1");
        const int n_permuted0 = n_permuted;
        const run_result perm = run(model, sc, nullptr, true);
        const std::string n = names[sc];
        check(off.ok && on.ok && one.ok && perm.ok, n + ": every decode succeeded");
        check(!off.outputs.empty() && on.outputs == off.outputs, n + ": cache on gives the outputs of cache off (" +
              std::to_string(on.outputs.size()) + " outputs)");
        check(one.outputs == off.outputs, n + ": one cached graph (evictions, other shapes built in the same arena) gives the outputs of cache off");
        check(perm.outputs == off.outputs, n + ": cache on with nodes reordered at each allocation gives the outputs of cache off");
        if (entry_on) {
            check(n_permuted > n_permuted0 && (perm.n_reused > off.n_reused || sc == SC_SAMPLERS),
                  n + ": the reordered run moved nodes (" + std::to_string(n_permuted - n_permuted0) + " allocations) and reused cached graphs");
        } else {
            check(n_permuted == n_permuted0 && on.n_reused == off.n_reused && one.n_reused == off.n_reused && perm.n_reused == off.n_reused,
                  n + ": host.graph_cache is off: no run kept graphs (" + std::to_string(n_permuted - n_permuted0) +
                  " reordered allocations, the graph reuse of cache off)");
        }
        printf("     %s: graphs reused: off %d, on %d, one %d, perm %d\n", n.c_str(), off.n_reused, on.n_reused, one.n_reused, perm.n_reused);
        print_hash(n, off);
        if (sc != SC_SAMPLERS && entry_on) {
            check(on.n_reused > off.n_reused, n + ": the cache reuses more graphs than one graph per arena (else it was not used: n_rs_seq 0?)");
        }

        if (sc == SC_PLAIN && entry_on) {
            const char * flags[] = { nullptr, "01" };
            for (const char * flag : flags) {
                const int before = n_permuted;
                const run_result ignored = run(model, sc, nullptr, true, "2", false, flag);
                check(ignored.ok && ignored.outputs == on.outputs && ignored.n_reused == on.n_reused &&
                      ignored.events.empty() && n_permuted == before,
                      n + ": no graph cache hooks with LLAMA_TEST_FLAG=" + (flag ? flag : "<unset>"));
            }
        }

        // every 2nd allocation of a cached graph fails (with the entry off the hook is not armed: nothing fails)
        const run_result fail = run(model, sc, nullptr, false, "2");
        const fail_stats fs = get_fail_stats(fail.events);
        if (entry_on) {
            check(fail.ok && fail.outputs == off.outputs, n + ": every 2nd allocation of a cached graph fails, the outputs of cache off");
            check(fs.n_cached[1] > 0 && fs.n_cached[2] > 0 && fs.rebuilt,
                  n + ": failed allocations of cached graphs (" + std::to_string(fs.n_cached[1]) + " not allocated, " + std::to_string(fs.n_cached[2]) +
                  " split otherwise, " + std::to_string(fs.n_cached[0]) + " allocated), each followed by the allocation of the graph built again");
        } else {
            check(fail.ok && fail.outputs == off.outputs, n + ": host.graph_cache is off: LLAMA_GRAPH_CACHE_FAIL=2 gives the outputs of cache off");
            check(fail.events.empty() && fail.n_reused == off.n_reused,
                  n + ": host.graph_cache is off: the hook logged nothing (" + std::to_string(fail.events.size()) +
                  " allocations) and the run kept no graphs (the graph reuse of cache off)");
        }
        printf("     %s: graphs reused: fail %d\n", n.c_str(), fail.n_reused);
    }

    // allocfail: the allocation of a new graph that the backend samplers were applied to fails
    {
        const std::string n = names[SC_ALLOCFAIL];
        const run_result off = run(model, SC_ALLOCFAIL, "0");
        const run_result on  = run(model, SC_ALLOCFAIL, nullptr);
        const run_result cnt = run(model, SC_ALLOCFAIL, nullptr, false, "0");
        const std::string fail_env = "0," + std::to_string(cnt.n_new_attempt + 1);
        // the prompt of seq 3 is tried only where the hook counts: else that decode does not fail
        const bool attempt = entry_on && cnt.n_new_attempt > 0;
        const run_result fail = run(model, SC_ALLOCFAIL, nullptr, false, fail_env.c_str(), attempt);
        const fail_stats fs = get_fail_stats(cnt.events);
        const int n_new_smpl = (int) std::count_if(cnt.events.begin(), cnt.events.end(), [](const fail_event & e) { return !e.cached && e.smpl; });
        const auto & ev = fail.events;
        const size_t ia = fail.i_attempt;
        check(off.ok && on.ok && cnt.ok && fail.ok, n + ": every decode succeeded" + (entry_on ? " (but the one that has to fail)" : ""));
        check(!off.outputs.empty() && on.outputs == off.outputs && cnt.outputs == off.outputs,
              n + ": cache on (also with the hook counting only) gives the outputs of cache off (" + std::to_string(on.outputs.size()) + " outputs)");
        if (entry_on) {
            check(cnt.n_new_attempt > 0 && n_new_smpl > 0 && fs.n_cached[1] + fs.n_cached[2] == 0,
                  n + ": LLAMA_GRAPH_CACHE_FAIL=0 fails no allocation; " + std::to_string(cnt.n_new_attempt) + " new graphs before seq 3, " +
                  std::to_string(n_new_smpl) + " new graphs with the samplers (they write graph inputs)");
            check(fail.attempt_rc == -2, n + ": with LLAMA_GRAPH_CACHE_FAIL=" + fail_env + " the first decode of seq 3 fails with an allocation error (" +
                  std::to_string(fail.attempt_rc) + ")");
            check(ia > 0 && ia <= ev.size() && !ev[ia - 1].cached && ev[ia - 1].fail == 1 && ev[ia - 1].smpl,
                  n + ": the failed allocation is the one of the new graph of seq 3, the samplers applied to it");
            check(ia < ev.size() && !ev[ia].cached && ev[ia].fail == 0, n + ": the next step does not take the cached graph of the samplers, its graph is built again");
            check(fail.outputs == off.outputs, n + ": after the failed decode the outputs of cache off (also the logits of seq 3)");
        } else {
            check(cnt.events.empty() && ev.empty() && on.n_reused == off.n_reused && cnt.n_reused == off.n_reused && fail.n_reused == off.n_reused,
                  n + ": host.graph_cache is off: the hook logged nothing (" + std::to_string(cnt.events.size() + ev.size()) +
                  " allocations) and no run kept graphs (the graph reuse of cache off)");
            check(fail.ok && fail.outputs == off.outputs, n + ": host.graph_cache is off: LLAMA_GRAPH_CACHE_FAIL=" + fail_env +
                  " fails no decode, the outputs of cache off (also the logits of seq 3)");
        }
        printf("     %s: graphs reused: off %d, on %d, fail %d\n", n.c_str(), off.n_reused, on.n_reused, fail.n_reused);
        print_hash(n, off);
    }

    llama_model_free(model);
    llama_backend_free();
    printf("%s\n", n_fail == 0 ? "ALL OK" : "FAILED");
    return n_fail == 0 ? 0 : 1;
}
