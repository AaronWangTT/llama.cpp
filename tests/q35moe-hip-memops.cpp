// Memory operations after MTP verification batches through the llama API, for the bit-exactness of qwen35moe.gdn_replay against the
// snapshot form (a build without the entry, or GGML_KPERF_OFF=qwen35moe.gdn_replay). Needs the qwen3.6 35B-A3B model and a text corpus.
//   q35moe-hip-memops LIBDIR MODEL CORPUS.txt [N_SOAK [N_RS_SEQ]]
// Build: c++ -O2 -std=c++17 tests/q35moe-hip-memops.cpp -I include -I ggml/include -L <build>/bin -lllama -lggml -lggml-base
// A context as the server makes it for the main model (n_rs_seq 3, ubatch 1024, Q8_0 K/V, unified, 4 sequences, 8192 cells). One prompt
// of 512 corpus tokens is decoded once and its state kept (llama_state_seq_get_data); every scenario clears the memory, restores that state
// into sequence 0 and runs a fixed list of batches and memory operations. A verification step is a batch of 4 tokens of one sequence with
// logits for all, rollback r = llama_memory_seq_rm(seq, end - r, -1). Teacher forcing: the tokens are corpus tokens.
// Scenarios (r = rollback of the first verification step of sequence 0):
//   cp-both-r    seq_cp(0, 1), then one ubatch with one token of 0 and 1, a step of 1 (rollback 1), a step of 0 (rollback 2), one token of both
//   cp-sep-r     seq_cp(0, 1), then a step of 0 alone, a step of 1 alone (3 tokens), one token of both
//   cp-rm-r      seq_cp(0, 1), seq_rm(0), seq_rm(1) of one token (a rollback of the copy), a step of 1
//   cp-keep1-r   seq_cp(0, 1), seq_keep(1), rollback of one token of 1, a step of 1
//   cp-keep0-r   seq_cp(0, 1), seq_keep(0), a step of 0
//   write-r      llama_state_seq_get_data(0) (bytes hashed), a step of 0, the bytes restored into sequence 2, one token of 2 and 0
//   cp-write-r   seq_cp(0, 1), state bytes of 1 and 0 (hashed), the bytes of 1 restored into 3, one token of 0, 1 and 3
//   all-write    whole state (llama_state_get_data, hashed) after a step with rollback 2, restored, a step of 0
//   prompt-cp    a prompt batch whose last ubatch has 3 tokens, seq_cp(0, 1) and (0, 2) (the n_cmpl > 1 path of the server), steps of all three
//                in one batch (rollbacks 1, 0, 3), one token of each
//   move         sequences 1 and 2 restored too, a step of 1 (rollback 2), one token of 0 and 2 (find_slot moves the cells), a step of 1
//   soak         with N_SOAK > 0: N_SOAK verification steps of 2 to 4 tokens in a row (every rollback), after each one of: a context
//                checkpoint (partial state bytes, as the server makes it), an n_cmpl-like copy with a step of the copy and its state bytes,
//                a copy and one token of both (the fix before a graph), a restore of the last checkpoint, the state bytes of the sequence,
//                the whole state
//   With N_RS_SEQ (5 to 7, default 3) the context keeps that many snapshots and these scenarios run after the ones above (qwen35moe.gdn8:
//   GGML_KPERF_OFF=qwen35moe.gdn8 gives the same hashes):
//   long-n       steps of n = 5 to N_RS_SEQ + 1 tokens with every rollback, then one token
//   cross        every number of kept tokens k (1 to N_RS_SEQ + 1) before every step size m (2 to N_RS_SEQ + 1)
//   two-seq      seq_cp(0, 1), ubatches of 4 tokens of both sequences (2x4) with rollbacks, then steps of 8 and 6 tokens of one sequence
//   cp8, write8  seq_cp and a state write after a step of N_RS_SEQ + 1 tokens with a partial accept
// Output: per scenario "scen <name> <hash of all logits> <hash of state bytes> rets <return values of seq_rm>", "hash_all" (all scenarios
// but soak and the N_RS_SEQ ones), with N_SOAK "hash_soak" and with N_RS_SEQ "hash_rs".
#include <llama.h>
#include <ggml-backend.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

static void die(const char * what) {
    std::fprintf(stderr, "FAIL: %s\n", what);
    std::exit(1);
}

static uint64_t fnv(uint64_t h, const void * p, size_t n) {
    const unsigned char * b = (const unsigned char *) p;
    for (size_t k = 0; k < n; ++k) { h = (h ^ b[k]) * 1099511628211ull; }
    return h;
}

static llama_context * ctx;
static llama_memory_t mem;
static int n_vocab;
static std::vector<llama_token> toks;
static uint64_t h_logits, h_state;
static std::string rets;
static int tok_off = 1000;

// one batch: for each (seq, pos, n) n tokens of seq from pos, all with logits unless last_only
struct part { int seq, pos, n; bool last_only = false; };

// adds token t of seq at pos to b, returns its index in the batch
static int add(llama_batch_ext * b, int seq, llama_token t, llama_pos pos, bool out) {
    const int k = llama_batch_ext_add_token(b, seq, t);
    if (k < 0 || !llama_batch_ext_set_pos(b, k, &pos) || !llama_batch_ext_set_output_logits(b, k, out)) { die("batch"); }
    return k;
}

static void decode(const std::vector<part> & parts) {
    std::vector<int> outs;
    llama_batch_ext * b = llama_batch_ext_init(ctx);
    for (const auto & p : parts) {
        for (int i = 0; i < p.n; ++i) {
            const llama_pos pos = p.pos + i;
            const bool out = !p.last_only || i == p.n - 1;
            const int k = add(b, p.seq, toks[(tok_off++) % toks.size()], pos, out);
            if (out) { outs.push_back(k); }
        }
    }
    if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b)) { die("decode"); }
    for (int i : outs) {
        const float * v = llama_get_logits_ith(ctx, i);
        if (!v || !std::all_of(v, v + n_vocab, [](float x) { return std::isfinite(x); })) { die("logits"); }
        h_logits = fnv(h_logits, v, (size_t) n_vocab*sizeof(float));
    }
    llama_batch_ext_free(b);
}

// pos of the next token of seq
static int next(int seq) { return llama_memory_seq_pos_max(mem, seq) + 1; }

static void rm(int seq, int p0, int p1) {
    const bool ok = llama_memory_seq_rm(mem, seq, p0, p1);
    rets += ok ? '1' : '0';
}

// a verification step of 4 tokens of seq, then a rollback of r
static void step(int seq, int r, int n = 4) {
    const int p = next(seq);
    decode({ { seq, p, n } });
    if (r > 0) { rm(seq, p + n - r, -1); }
}

static std::vector<uint8_t> get_seq(int seq, llama_state_seq_flags flags = 0) {
    std::vector<uint8_t> buf(llama_state_seq_get_size_ext(ctx, seq, flags));
    const size_t n = llama_state_seq_get_data_ext(ctx, buf.data(), buf.size(), seq, flags);
    if (n != buf.size()) { die("state_seq_get_data"); }
    h_state = fnv(h_state, buf.data(), buf.size());
    return buf;
}

static void set_seq(const std::vector<uint8_t> & buf, int seq, llama_state_seq_flags flags = 0) {
    if (llama_state_seq_set_data_ext(ctx, buf.data(), buf.size(), seq, flags) != buf.size()) { die("state_seq_set_data"); }
}

static void get_all() {
    std::vector<uint8_t> buf(llama_state_get_size(ctx));
    const size_t n = llama_state_get_data(ctx, buf.data(), buf.size());
    if (n != buf.size()) { die("state_get_data"); }
    h_state = fnv(h_state, buf.data(), n);
}

int main(int argc, char ** argv) {
    if (argc < 4 || argc > 6) { die("usage: q35moe-hip-memops LIBDIR MODEL CORPUS.txt [N_SOAK [N_RS_SEQ]]"); }
    const int n_soak = argc >= 5 ? std::atoi(argv[4]) : 0;
    const int n_rs   = argc == 6 ? std::atoi(argv[5]) : 3;
    if (n_rs < 3 || n_rs > 7) { die("N_RS_SEQ 3 to 7"); }
    ggml_backend_load_all_from_path(argv[1]);
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 999;
    llama_model * model = llama_model_load_from_file(argv[2], mp);
    if (!model) { die("model"); }
    auto cp = llama_context_default_params();
    cp.n_ctx = 8192; cp.n_batch = 2048; cp.n_ubatch = 1024; cp.n_seq_max = 4; cp.swa_full = false; cp.kv_unified = true;
    cp.n_threads = cp.n_threads_batch = 8; cp.type_k = cp.type_v = GGML_TYPE_Q8_0; cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_AUTO;
    cp.n_rs_seq = n_rs;
    ctx = llama_init_from_model(model, cp);
    if (!ctx) { die("context"); }
    if ((int) llama_n_rs_seq(ctx) != n_rs) { die("the context did not take n_rs_seq"); }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    n_vocab = llama_vocab_n_tokens(vocab);
    mem = llama_get_memory(ctx);

    std::ifstream in(argv[3], std::ios::binary);
    std::stringstream ss; ss << in.rdbuf();
    const std::string text = ss.str().substr(0, 60000);
    toks.resize(text.size() + 16);
    const int n_tok = llama_tokenize(vocab, text.data(), text.size(), toks.data(), toks.size(), true, false);
    if (n_tok < 4000) { die("tokenize"); }
    toks.resize(n_tok);

    // the prompt state of sequences 0, 1, 2: 512, 480 and 448 tokens from different places of the corpus
    std::vector<std::vector<uint8_t>> base(3);
    for (int s = 0; s < 3; ++s) {
        llama_memory_clear(mem, true);
        const int n = 512 - 32*s;
        llama_batch_ext * b = llama_batch_ext_init(ctx);
        for (int i = 0; i < n; ++i) {
            add(b, 0, toks[1000*s + i], i, i == n - 1);
        }
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b)) { die("prompt"); }
        llama_batch_ext_free(b);
        base[s] = get_seq(0);
    }

    uint64_t h_all = 1469598103934665603ull;
    auto run = [&](const std::string & name, auto && body) {
        llama_memory_clear(mem, true);
        set_seq(base[0], 0);
        h_logits = h_state = 1469598103934665603ull;
        rets.clear();
        tok_off = 2000;
        body();
        llama_synchronize(ctx);
        std::printf("scen %-14s %016llx %016llx rets %s\n", name.c_str(), (unsigned long long) h_logits, (unsigned long long) h_state,
                rets.empty() ? "-" : rets.c_str());
        std::fflush(stdout);
        h_all = fnv(h_all, &h_logits, sizeof(h_logits));
        h_all = fnv(h_all, &h_state, sizeof(h_state));
        h_all = fnv(h_all, rets.data(), rets.size());
    };

    for (int r = 0; r <= 3; ++r) {
        run("cp-both-r" + std::to_string(r), [&] {
            step(0, r);
            llama_memory_seq_cp(mem, 0, 1, -1, -1);
            decode({ { 0, next(0), 1 }, { 1, next(1), 1 } });
            step(1, 1);
            step(0, 2);
            decode({ { 0, next(0), 1 }, { 1, next(1), 1 } });
        });
        run("cp-sep-r" + std::to_string(r), [&] {
            step(0, r);
            llama_memory_seq_cp(mem, 0, 1, -1, -1);
            step(0, 1);
            step(1, 0, 3);
            decode({ { 0, next(0), 1 }, { 1, next(1), 1 } });
        });
        run("write-r" + std::to_string(r), [&] {
            step(0, r);
            const auto buf = get_seq(0);
            step(0, 1);
            set_seq(buf, 2);
            decode({ { 2, next(2), 1 }, { 0, next(0), 1 } });
        });
    }
    for (int r : { 0, 2 }) {
        run("cp-rm-r" + std::to_string(r), [&] {
            step(0, r);
            llama_memory_seq_cp(mem, 0, 1, -1, -1);
            rm(0, -1, -1);
            rm(1, next(1) - 1, -1);
            step(1, 2);
        });
    }
    for (int r : { 1, 3 }) {
        run("cp-keep1-r" + std::to_string(r), [&] {
            step(0, r);
            llama_memory_seq_cp(mem, 0, 1, -1, -1);
            llama_memory_seq_keep(mem, 1);
            rm(1, next(1) - 1, -1);
            step(1, 1);
        });
        run("cp-keep0-r" + std::to_string(r), [&] {
            step(0, r);
            llama_memory_seq_cp(mem, 0, 1, -1, -1);
            llama_memory_seq_keep(mem, 0);
            step(0, 0);
        });
    }
    for (int r : { 0, 2, 3 }) {
        run("cp-write-r" + std::to_string(r), [&] {
            step(0, r);
            llama_memory_seq_cp(mem, 0, 1, -1, -1);
            const auto b1 = get_seq(1);
            get_seq(0);
            set_seq(b1, 3);
            decode({ { 0, next(0), 1 }, { 1, next(1), 1 }, { 3, next(3), 1 } });
        });
    }
    run("all-write", [&] {
        step(0, 2);
        std::vector<uint8_t> buf(llama_state_get_size(ctx));
        const size_t n = llama_state_get_data(ctx, buf.data(), buf.size());
        if (n == 0) { die("state_get_data"); }
        h_state = fnv(h_state, buf.data(), n);
        if (llama_state_set_data(ctx, buf.data(), n) == 0) { die("state_set_data"); }
        step(0, 1);
    });
    run("prompt-cp", [&] {
        // a prompt batch of 1027 tokens after the restored 512: ubatches of the prompt, the last one of 3 tokens
        decode({ { 0, next(0), 1027, true } });
        llama_memory_seq_cp(mem, 0, 1, -1, -1);
        llama_memory_seq_cp(mem, 0, 2, -1, -1);
        const int p = next(0);
        decode({ { 0, p, 4 }, { 1, p, 4 }, { 2, p, 4 } });
        rm(0, p + 3, -1);
        rm(2, p + 1, -1);
        decode({ { 0, next(0), 1 }, { 1, next(1), 1 }, { 2, next(2), 1 } });
    });
    run("move", [&] {
        set_seq(base[1], 1);
        set_seq(base[2], 2);
        step(1, 2);
        decode({ { 0, next(0), 1 }, { 2, next(2), 1 } });
        step(1, 1);
        decode({ { 0, next(0), 1 }, { 1, next(1), 1 }, { 2, next(2), 1 } });
    });

    std::printf("hash_all %016llx\n", (unsigned long long) h_all);
    std::fflush(stdout);

    if (n_soak > 0) {
        h_all = 1469598103934665603ull;
        run("soak", [&] {
            std::vector<uint8_t> ckpt;
            int ckpt_pos = -1;
            for (int i = 0; i < n_soak; ++i) {
                // 2 to 4 tokens: the ubatch keeps them; every rollback of each size
                const int n = 2 + i % 3;
                step(0, (i / 3) % n, n);
                switch (i % 6) {
                    case 0:
                        ckpt     = get_seq(0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
                        ckpt_pos = next(0) - 1;
                        break;
                    case 1:
                        rm(1, -1, -1);
                        llama_memory_seq_cp(mem, 0, 1, -1, -1);
                        step(1, (i / 6) % 3, 3);
                        get_seq(1, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
                        decode({ { 0, next(0), 1 }, { 1, next(1), 1 } });
                        rm(1, -1, -1);
                        break;
                    case 2:
                        rm(2, -1, -1);
                        llama_memory_seq_cp(mem, 0, 2, -1, -1);
                        decode({ { 0, next(0), 1 }, { 2, next(2), 1 } });
                        rm(2, -1, -1);
                        break;
                    case 3:
                        set_seq(ckpt, 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
                        rm(0, ckpt_pos + 1, -1);
                        break;
                    case 4:
                        get_seq(0);
                        break;
                    case 5:
                        get_all();
                        break;
                }
            }
        });
        std::printf("hash_soak %016llx\n", (unsigned long long) h_all);
    }
    if (n_rs > 3) {
        const int n_max = n_rs + 1;
        h_all = 1469598103934665603ull;
        for (int n = 5; n <= n_max; ++n) {
            run("long-" + std::to_string(n), [&] {
                for (int r = 0; r < n; ++r) {
                    step(0, r, n);
                }
                decode({ { 0, next(0), 1 } });
            });
        }
        run("cross", [&] {
            for (int k = 1; k <= n_max; ++k) {
                for (int m = 2; m <= n_max; ++m) {
                    const int n = std::max(k, 2);
                    step(0, n - k, n);
                    step(0, (k + m) % m, m);
                }
            }
        });
        run("two-seq", [&] {
            step(0, 1, n_max);
            llama_memory_seq_cp(mem, 0, 1, -1, -1);
            for (int i = 0; i < 4; ++i) {
                const int p0 = next(0), p1 = next(1);
                decode({ { 0, p0, 4 }, { 1, p1, 4 } });
                if (i % 2 == 0) { rm(0, p0 + 2, -1); }
                if (i % 4 == 1) { rm(1, p1 + 1, -1); }
            }
            step(0, 3, std::min(8, n_max));
            step(1, 0, std::min(6, n_max));
            decode({ { 0, next(0), 1 }, { 1, next(1), 1 } });
        });
        run("cp8", [&] {
            step(0, 2, n_max);
            llama_memory_seq_cp(mem, 0, 1, -1, -1);
            step(1, 1, n_max);
            step(0, n_max - 2, n_max - 1);
            decode({ { 0, next(0), 1 }, { 1, next(1), 1 } });
        });
        run("write8", [&] {
            step(0, 3, n_max);
            const auto buf = get_seq(0);
            step(0, 0, n_max);
            set_seq(buf, 2);
            step(2, 1, n_max);
            decode({ { 2, next(2), 1 }, { 0, next(0), 1 } });
        });
        std::printf("hash_rs %016llx\n", (unsigned long long) h_all);
        std::fflush(stdout);
    }
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
