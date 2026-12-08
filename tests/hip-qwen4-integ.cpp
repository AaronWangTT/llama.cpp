// Qwen4 and a second architecture (Qwen3.5-4B) in one process, on the GPU: 4 Qwen4 sequences with seq_cp through the
// decode paths at T = 4, 2 and 1 (qwen4.qsa_kcompact and the other decode entries), Qwen3.5-4B batches in between, and the state of
// one sequence saved, the sequence removed and the state loaded back while Qwen3.5-4B runs.
// The whole script runs twice in one process, with the save and load (full) and without them (norestore): every logits row must be
// the same, so the two TOTAL hashes must be equal. Each run prints one hash per phase and its TOTAL; the TOTAL lines can also be
// compared across builds and kperf settings (GGML_KPERF_OFF) by the caller.
// Public llama.h API only.
//   hip-qwen4-integ [QWEN4_GGUF CLS_GGUF CORPUS]
// The paths default to LLAMA_INTEG_QWEN4_MODEL, LLAMA_INTEG_CLS_MODEL and LLAMA_INTEG_CORPUS; skipped (exit code 77) when one is
// missing. The corpus must give at least 16000 Qwen4 tokens.
#include "llama.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

struct hasher {
    uint64_t h = 1469598103934665603ULL;
    void add(const void * p, size_t n) {
        const unsigned char * c = (const unsigned char *) p;
        for (size_t i = 0; i < n; ++i) {
            h ^= c[i];
            h *= 1099511628211ULL;
        }
    }
};

hasher g_total;

[[noreturn]] void die(const char * m) {
    fprintf(stderr, "hip-qwen4-integ: FAIL %s\n", m);
    exit(1);
}

struct runner {
    llama_context * ctx = nullptr;
    int32_t         n_vocab = 0;

    // tokens toks at positions pos0.. of sequence s, in chunks of 1024; logits of the last token; returns its argmax
    llama_token feed(llama_seq_id s, const std::vector<llama_token> & toks, llama_pos pos0, hasher & ph) {
        llama_token best = -1;
        for (size_t i0 = 0; i0 < toks.size(); i0 += 1024) {
            const size_t n = std::min<size_t>(1024, toks.size() - i0);
            llama_batch_ext * b = llama_batch_ext_init(ctx);
            int32_t j_last = -1;
            for (size_t i = 0; i < n; ++i) {
                const int32_t j = llama_batch_ext_add_token(b, s, toks[i0 + i]);
                if (j < 0) die("batch add failed");
                const llama_pos pos = pos0 + (llama_pos) (i0 + i);
                llama_batch_ext_set_pos(b, j, &pos);
                const bool last = i0 + i + 1 == toks.size();
                llama_batch_ext_set_output_logits(b, j, last);
                if (last) j_last = j;
            }
            if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b) != 0) die("decode failed");
            llama_batch_ext_free(b);
            if (j_last >= 0) best = take(j_last, ph);
        }
        return best;
    }

    llama_token take(int32_t j, hasher & ph) {
        const float * l = llama_get_logits_ith(ctx, j);
        if (!l) die("no logits");
        ph.add(l, sizeof(float) * n_vocab);
        g_total.add(l, sizeof(float) * n_vocab);
        llama_token best = 0;
        for (int32_t v = 1; v < n_vocab; ++v) {
            if (l[v] > l[best]) best = v;
        }
        return best;
    }

    // one decode step of the sequences in seqs (one token each) in one batch
    void step(const std::vector<llama_seq_id> & seqs, std::vector<llama_token> & next, std::vector<llama_pos> & pos,
              std::vector<std::vector<llama_token>> & out, hasher & ph) {
        llama_batch_ext * b = llama_batch_ext_init(ctx);
        std::vector<int32_t> js;
        for (const auto s : seqs) {
            const int32_t j = llama_batch_ext_add_token(b, s, next[s]);
            if (j < 0) die("batch add failed");
            llama_batch_ext_set_pos(b, j, &pos[s]);
            llama_batch_ext_set_output_logits(b, j, true);
            js.push_back(j);
        }
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b) != 0) die("decode failed");
        llama_batch_ext_free(b);
        for (size_t k = 0; k < seqs.size(); ++k) {
            const llama_seq_id s = seqs[k];
            out[s].push_back(next[s]);
            pos[s] += 1;
            next[s] = take(js[k], ph);
        }
    }
};

llama_context * make_ctx(llama_model * m, uint32_t n_ctx, uint32_t n_seq) {
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx           = n_ctx;
    cp.n_batch         = 1024;
    cp.n_ubatch        = 1024;
    cp.n_seq_max       = n_seq;
    cp.kv_unified      = true;
    cp.type_k          = GGML_TYPE_Q8_0;
    cp.type_v          = GGML_TYPE_Q8_0;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.offload_kqv     = true;
    cp.no_perf         = true;
    return llama_init_from_model(m, cp);
}

void phase(const char * name, const hasher & ph) {
    printf("phase %-28s %016llx\n", name, (unsigned long long) ph.h);
    fflush(stdout);
}

// one run of the script; restore: with the save and load of sequence 1 in phase C; returns the hash of all logits rows
uint64_t run(llama_model * m4, llama_model * mc, const std::string & text, const bool restore) {
    g_total = hasher();
    printf("== %s\n", restore ? "full" : "norestore");
    auto tokenize = [&](llama_model * m) {
        const llama_vocab * v = llama_model_get_vocab(m);
        std::vector<llama_token> t(text.size() + 16);
        const int32_t n = llama_tokenize(v, text.c_str(), (int32_t) text.size(), t.data(), (int32_t) t.size(), false, false);
        if (n < 0) die("tokenize");
        t.resize(n);
        return t;
    };
    const std::vector<llama_token> t4 = tokenize(m4), tc = tokenize(mc);
    if (t4.size() < 16000 || tc.size() < 2000) die("corpus too short");
    auto slice = [](const std::vector<llama_token> & t, size_t a, size_t b) { return std::vector<llama_token>(t.begin() + a, t.begin() + b); };

    runner q4, cl;
    q4.ctx = make_ctx(m4, 32768, 4);
    cl.ctx = make_ctx(mc, 4096, 1);
    if (!q4.ctx || !cl.ctx) die("context failed");
    q4.n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(m4));
    cl.n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(mc));
    llama_memory_t mem4 = llama_get_memory(q4.ctx);

    std::vector<llama_token> next(4);
    std::vector<llama_pos> pos(4);
    std::vector<std::vector<llama_token>> out(4);
    llama_pos cl_pos = 0;
    auto cls_burst = [&](size_t off, size_t n, hasher & ph) {
        cl.feed(0, slice(tc, off, off + n), cl_pos, ph);
        cl_pos += (llama_pos) n;
    };

    // A: prefill of 4 sequences, a Qwen3.5-4B batch in between; sequence 3 shares the 2600 cells of sequence 0
    {
        hasher ph;
        next[0] = q4.feed(0, slice(t4, 0, 2600), 0, ph);       pos[0] = 2600;
        cls_burst(100, 64, ph);
        next[1] = q4.feed(1, slice(t4, 3000, 6100), 0, ph);    pos[1] = 3100;
        next[2] = q4.feed(2, slice(t4, 7000, 11000), 0, ph);   pos[2] = 4000;
        llama_memory_seq_cp(mem4, 0, 3, -1, -1); // whole sequence (the recurrent state cannot be copied at an inner position)
        next[3] = q4.feed(3, slice(t4, 12000, 13500), 2600, ph); pos[3] = 2600 + 1500;
        phase("A prefill (4 seqs, seq_cp)", ph);
    }
    const std::vector<llama_seq_id> all = { 0, 1, 2, 3 };
    // B: 24 steps with all 4 sequences in one batch (T = 4), a Qwen3.5-4B token every 8 steps
    {
        hasher ph;
        for (int i = 0; i < 24; ++i) {
            q4.step(all, next, pos, out, ph);
            if (i % 8 == 7) cls_burst(300 + i, 1, ph);
        }
        phase("B decode T=4 x24", ph);
    }
    // C: sequence 1 saved, a Qwen3.5-4B batch, sequence 1 removed and restored (state outside decode)
    {
        hasher ph;
        std::vector<uint8_t> st;
        if (restore) {
            st.resize(llama_state_seq_get_size(q4.ctx, 1));
            if (llama_state_seq_get_data(q4.ctx, st.data(), st.size(), 1) != st.size()) die("state get");
        }
        cls_burst(400, 16, ph);
        if (restore) {
            if (!llama_memory_seq_rm(mem4, 1, -1, -1)) die("seq_rm");
            if (llama_state_seq_set_data(q4.ctx, st.data(), st.size(), 1) == 0) die("state set");
            if (llama_memory_seq_pos_max(mem4, 1) != pos[1] - 1) die("restored length differs");
        }
        phase("C save/restore seq 1", ph);
    }
    // D: 24 more steps T = 4
    {
        hasher ph;
        for (int i = 0; i < 24; ++i) q4.step(all, next, pos, out, ph);
        phase("D decode T=4 x24", ph);
    }
    // E: T = 1 (sequence 2) and T = 2 (sequences 0 and 3)
    {
        hasher ph;
        for (int i = 0; i < 16; ++i) q4.step({ 2 }, next, pos, out, ph);
        for (int i = 0; i < 8; ++i) q4.step({ 0, 3 }, next, pos, out, ph);
        phase("E decode T=1 x16, T=2 x8", ph);
    }
    for (int s = 0; s < 4; ++s) {
        hasher th;
        th.add(out[s].data(), out[s].size() * sizeof(llama_token));
        printf("seq %d: %zu tokens, ids hash %016llx, first 8:", s, out[s].size(), (unsigned long long) th.h);
        for (size_t i = 0; i < 8 && i < out[s].size(); ++i) printf(" %d", out[s][i]);
        printf("\n");
    }
    printf("TOTAL %s %016llx\n", restore ? "full" : "norestore", (unsigned long long) g_total.h);
    fflush(stdout);
    llama_free(q4.ctx);
    llama_free(cl.ctx);
    return g_total.h;
}

} // namespace

int main(int argc, char ** argv) {
    // line-buffered: each line is one write, so it stays whole in a log that also takes stderr
    setvbuf(stdout, nullptr, _IOLBF, 0);
    const char * env[3] = { "LLAMA_INTEG_QWEN4_MODEL", "LLAMA_INTEG_CLS_MODEL", "LLAMA_INTEG_CORPUS" };
    std::string path[3];
    for (int i = 0; i < 3; ++i) {
        path[i] = argc > 1 + i && argv[1 + i][0] ? argv[1 + i] : (std::getenv(env[i]) ? std::getenv(env[i]) : "");
        FILE * f = path[i].empty() ? nullptr : fopen(path[i].c_str(), "rb");
        if (f == nullptr) {
            printf("SKIP: %s not found (argument %d or %s)\n", path[i].empty() ? "no path" : path[i].c_str(), 1 + i, env[i]);
            return 77;
        }
        fclose(f);
    }
    llama_backend_init();
    llama_log_set([](ggml_log_level level, const char * text, void *) {
        if (level >= GGML_LOG_LEVEL_WARN) fputs(text, stderr);
    }, nullptr);
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 999;
    llama_model * m4 = llama_model_load_from_file(path[0].c_str(), mp);
    llama_model * mc = llama_model_load_from_file(path[1].c_str(), mp);
    if (!m4 || !mc) die("model load failed");

    // corpus text (Qwen3.5-4B and Qwen4 share the Qwen tokenizer family; each model tokenizes for itself)
    std::string text;
    {
        FILE * f = fopen(path[2].c_str(), "rb");
        if (!f) die("corpus");
        std::vector<char> buf(400000);
        const size_t n = fread(buf.data(), 1, buf.size(), f);
        fclose(f);
        text.assign(buf.data(), n);
    }

    const uint64_t full      = run(m4, mc, text, true);
    const uint64_t norestore = run(m4, mc, text, false);
    const bool ok = full == norestore;
    printf("%s the logits with the state of sequence 1 saved and loaded back are those without (TOTAL %016llx, %016llx)\n",
           ok ? "PASS" : "FAIL", (unsigned long long) full, (unsigned long long) norestore);
    llama_model_free(m4);
    llama_model_free(mc);
    llama_backend_free();
    return ok ? 0 : 1;
}
