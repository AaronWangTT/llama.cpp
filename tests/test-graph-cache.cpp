// host.graph_cache: a context that keeps the graphs of several batch shapes built gives the same results as one that builds every
// graph again.
//
//   test-graph-cache -m MODEL [-ngl N]
//
// MODEL must keep recurrent-state snapshots for rollback (n_rs_seq > 0: qwen35, qwen35moe, qwen4exp, ...), otherwise the cache is
// off in every context and the test only checks that. Every scenario runs one fixed script of decodes in fresh contexts:
//   off  LLAMA_GRAPH_CACHE=0 (the reference: one graph per arena, built again for each new shape)
//   on   the default number of cached graphs (n_rs_seq + 5)
//   one  LLAMA_GRAPH_CACHE=1: one cached graph, so the shapes of the script evict each other and other shapes are built again
//        in the same arenas (the device graph of an arena is keyed by its first node and must be captured again)
//   perm on with LLAMA_GRAPH_CACHE_PERMUTE=1 (a hook for this test): before each allocation of a cached graph one MUL_MAT moves
//        in front of an earlier one that reads the same input, as the graph_optimize of a backend reorders the nodes of the
//        split graphs (views of the nodes of the graph; the CPU backend does not); a cached graph allocated again must get back
//        the node order and the sources as built
// and compares every output of every step bit for bit with off: the logits rows of the sequences without a backend sampler, the
// token and the probabilities of the sequences with one. Scenarios:
//   plain    no backend sampler: 3 sequences, ubatches of 1 to 3 sequences with 1 to 4 tokens each (the verify and catch-up
//            shapes of speculative decoding), also ubatches without outputs (their input leafs are set but read by no
//            output, as the store-only MTP graphs); on must reuse more graphs than off
//   samplers seq 0 and 1 with backend chains that write graph inputs (penalties, logit_bias, top_k, temp, dist), seq 2 without:
//            the samplers keep pointers into the graph they were applied to last, so a cached graph with them must not be taken
//            after another one was built (llm_graph_result::sampling_has_inputs)
//   growth   plain, and in the middle a long prompt of an empty fourth sequence grows the KV view and with it the compute buffers
//            of the scheduler (the old buffers are freed), then llama_memory_seq_rm removes the whole sequence (recurrent models
//            roll back only n_rs_seq tokens, a whole sequence always), so the KV view and the shapes of before come back: the
//            graphs cached before the growth are allocated again in the new buffers; on must reuse more graphs than off
// Not covered: a cached graph that the scheduler cannot allocate as before (the allocation fails, or the graph splits otherwise).
// llama_context::gf_cache_realloc then drops it and the graph is built again, the path of a graph that is not cached. With one
// backend the splits cannot change, and no test makes the allocation of a cached graph fail.
#include "common.h"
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

struct run_result {
    std::vector<uint64_t> outputs; // per output of every step: hash of the logits row, or of the token and the probabilities
    std::vector<llama_token> tokens;
    int32_t n_reused = 0;
    uint32_t n_cache = 0;
    bool ok = false;
};

enum scenario { SC_PLAIN, SC_SAMPLERS, SC_GROWTH };

// the lines of the permutation hook of the context (LLAMA_GRAPH_CACHE_PERMUTE) are counted, the others go to stderr
static int n_permuted = 0;

static void log_cb(ggml_log_level level, const char * text, void * user_data) {
    GGML_UNUSED(level);
    GGML_UNUSED(user_data);
    if (strstr(text, "LLAMA_GRAPH_CACHE_PERMUTE") != nullptr) {
        n_permuted++;
        return;
    }
    fputs(text, stderr);
}

static run_result run(llama_model * model, scenario sc, const char * cache_env, bool permute = false) {
    run_result r;
    if (cache_env) {
        setenv("LLAMA_GRAPH_CACHE", cache_env, 1);
    } else {
        unsetenv("LLAMA_GRAPH_CACHE");
    }
    if (permute) {
        setenv("LLAMA_GRAPH_CACHE_PERMUTE", "1", 1);
    } else {
        unsetenv("LLAMA_GRAPH_CACHE_PERMUTE");
    }

    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int32_t n_vocab = llama_vocab_n_tokens(vocab);

    std::vector<llama_sampler *> chains;
    std::vector<llama_sampler_seq_config> configs;
    if (sc == SC_SAMPLERS) {
        const llama_logit_bias bias[2] = { { 1, -0.5f }, { 2, 0.25f } };
        for (llama_seq_id s = 0; s < 2; ++s) {
            llama_sampler * chain = llama_sampler_chain_init(llama_sampler_chain_default_params());
            llama_sampler_chain_add(chain, llama_sampler_init_penalties(n_vocab, 64, 1.1f, 0.0f, 0.0f));
            llama_sampler_chain_add(chain, llama_sampler_init_logit_bias(n_vocab, 2, bias));
            llama_sampler_chain_add(chain, llama_sampler_init_top_k(40));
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

    llama_context * ctx = llama_init_from_model(model, cp);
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

    llama_pos pos[3] = { 0, 0, 0 };
    llama_token last[3] = { 0, 0, 0 };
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
    auto run_cycle = [&](int n_rounds) {
        for (int round = 0; round < n_rounds && ok; ++round) {
            for (const step & st : cycle) {
                common_batch b(ctx);
                for (llama_seq_id s = 0; s < 3; ++s) {
                    for (int k = 0; k < st.n[s]; ++k) {
                        // the first token of a sequence is its last output, the others continue the stream (a draft)
                        b.add(k == 0 ? last[s] : next_id(), pos[s]++, s, st.out);
                    }
                }
                if (!decode(b)) {
                    return;
                }
                collect(b);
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
    run_cycle(2);

    r.n_reused = llama_perf_context(ctx).n_reused;
    r.ok = ok;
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

    llama_backend_init();
    llama_log_set(log_cb, nullptr);
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = ngl;
    llama_model * model = llama_model_load_from_file(path.c_str(), mp);
    if (model == nullptr) {
        fprintf(stderr, "failed to load %s\n", path.c_str());
        return 2;
    }

    const char * names[] = { "plain", "samplers", "growth" };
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
        check(n_permuted > n_permuted0 && (perm.n_reused > off.n_reused || sc == SC_SAMPLERS),
              n + ": the reordered run moved nodes (" + std::to_string(n_permuted - n_permuted0) + " allocations) and reused cached graphs");
        printf("     %s: graphs reused: off %d, on %d, one %d, perm %d\n", n.c_str(), off.n_reused, on.n_reused, one.n_reused, perm.n_reused);
        uint64_t h = 1469598103934665603ULL;
        for (uint64_t x : off.outputs) {
            h = fnv1a(&x, sizeof(x), h);
        }
        printf("HASH %s %016" PRIx64 "\n", n.c_str(), h);
        if (sc != SC_SAMPLERS) {
            check(on.n_reused > off.n_reused, n + ": the cache reuses more graphs than one graph per arena (else it was not used: n_rs_seq 0?)");
        }
    }

    llama_model_free(model);
    llama_backend_free();
    printf("%s\n", n_fail == 0 ? "ALL OK" : "FAILED");
    return n_fail == 0 ? 0 : 1;
}
