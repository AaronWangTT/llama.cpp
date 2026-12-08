// qwen4.qsa_kcompact invariant driver (real Qwen4 model, gfx1103): after every checked step, each slot the host records
// trust must hold the bytes of the pooled half of its idx cache row (llama_memory_hybrid_idx::kcmp_check), and the
// T < 8 graphs must have used the tables. Model path: argv[1] or LLAMA_KCMP_MODEL; skipped (exit code 77) when missing.
// Scenario 11 checks qwen4.kpool_persist: the pooled keys of the ubatches against a re-pool of every pool and after a restore.
// Scenarios 12 and 13: 2 sequences of a unified cache that share their cells after a seq_cp have more pools than the cells hold,
// above the pool lists of the reserve (12) and above the pages of the tables (13).
#include "llama.h"
#include "llama-ext.h"
#include "llama-memory-hybrid-idx.h"

#include "ggml-kperf.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

int g_fail = 0;

// qwen4.kpool_persist trace lines, counted when this test sets the trace
bool g_persist_trace = false;
int  g_persist_hits  = 0;

struct ctx_t {
    llama_context           * ctx = nullptr;
    llama_memory_hybrid_idx * mem = nullptr;
    std::mt19937              rng{ 7 };
    std::vector<llama_pos>    n_past = std::vector<llama_pos>(4, 0);
    size_t                    n_checks = 0;
    bool                      abort_next = false;

    ~ctx_t() {
        if (ctx) llama_free(ctx);
    }

    llama_token tok() { return llama_token(100 + rng() % 30000); }

    // tokens [n_past[s], n_past[s] + n) of each sequence s in seqs, all in one batch (several sequences interleaved);
    // shared: one token per position that belongs to all sequences in seqs
    bool decode(const std::vector<llama_seq_id> & seqs, int n, bool shared = false) {
        llama_batch_ext * b = llama_batch_ext_init(ctx);
        for (int i = 0; i < n; ++i) {
            for (size_t k = 0; k < (shared ? 1 : seqs.size()); ++k) {
                const int32_t j = llama_batch_ext_add_token(b, seqs[k], tok());
                if (j < 0) {
                    fprintf(stderr, "batch add failed: %d\n", j);
                    ++g_fail;
                    llama_batch_ext_free(b);
                    return false;
                }
                for (size_t q = 1; shared && q < seqs.size(); ++q) {
                    llama_batch_ext_add_seq(b, j, seqs[q]);
                }
                const llama_pos pos = n_past[seqs[k]] + i;
                llama_batch_ext_set_pos(b, j, &pos);
                llama_batch_ext_set_output_logits(b, j, i == n - 1);
            }
        }
        const int rc = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b);
        llama_batch_ext_free(b);
        // an aborted batch keeps what it processed in the memory
        for (const auto s : seqs) n_past[s] = llama_memory_seq_pos_max(llama_get_memory(ctx), s) + 1;
        return rc == 0;
    }

    // prefill in chunks of n_chunk tokens (each call splits into ubatches)
    bool prefill(llama_seq_id s, int n, int n_chunk = 1024) {
        for (int done = 0; done < n; done += n_chunk) {
            if (!decode({ s }, std::min(n_chunk, n - done))) return false;
        }
        return true;
    }

    void rm(llama_seq_id s, llama_pos p0) {
        if (!llama_memory_seq_rm(llama_get_memory(ctx), s, p0, -1)) {
            fprintf(stderr, "seq_rm failed\n");
            ++g_fail;
        }
        n_past[s] = p0;
    }

    size_t trusted() const {
        const auto * st = mem->kcmp_state();
        size_t n = 0;
        for (size_t i = 0; i < st->rec_cell.size(); ++i) {
            n += st->rec_cell[i] >= 0;
        }
        return n;
    }

    bool check(const char * what, bool need_trusted = true) {
        llama_synchronize(ctx);
        size_t n_ok = 0;
        const size_t n_bad = mem->kcmp_check(&n_ok);
        const bool ok = n_bad == 0 && (!need_trusted || n_ok > 0);
        ++n_checks;
        if (!ok) {
            printf("FAIL %-44s: %zu of %zu trusted slots differ from their rows\n", what, n_bad, n_ok);
            ++g_fail;
        }
        return ok;
    }

    // the logits of the n outputs of the last decode are finite
    bool finite(int n) {
        const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(llama_get_model(ctx)));
        for (int i = 0; i < n; ++i) {
            const float * v = llama_get_logits_ith(ctx, i);
            if (!v) return false;
            for (int j = 0; j < n_vocab; ++j) {
                if (!std::isfinite(v[j])) return false;
            }
        }
        return true;
    }

    size_t compute_size() const {
        size_t res = 0;
        for (const auto & [buft, mb] : llama_get_memory_breakdown(ctx)) {
            res += mb.compute;
        }
        return res;
    }

    void report(const char * what, bool ok_extra = true, const char * extra = "") {
        size_t n_ok = 0;
        llama_synchronize(ctx);
        const size_t n_bad = mem->kcmp_check(&n_ok);
        const bool ok = n_bad == 0 && n_ok > 0 && ok_extra;
        printf("%s %-44s: %zu trusted slots x layers, %zu differ, %zu checks%s%s\n", ok ? "PASS" : "FAIL", what, n_ok, n_bad, n_checks,
               *extra ? ", " : "", extra);
        g_fail += !ok;
    }
};

bool make_ctx(ctx_t & c, llama_model * model, uint32_t n_ctx, uint32_t n_seq, bool unified, uint32_t n_rs_seq = 0) {
    llama_context_params cp = llama_context_default_params();
    cp.n_rs_seq        = n_rs_seq; // recurrent snapshots, so the tail of a sequence can be removed (speculative rollback)
    cp.n_ctx           = n_ctx;
    cp.n_batch         = 1024;
    cp.n_ubatch        = 1024;
    cp.n_seq_max       = n_seq;
    cp.kv_unified      = unified;
    cp.type_k          = GGML_TYPE_Q8_0;
    cp.type_v          = GGML_TYPE_Q8_0;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.offload_kqv     = true;
    cp.no_perf         = true;
    cp.abort_callback  = [](void * data) {
        auto * cc = (ctx_t *) data;
        if (cc->abort_next) {
            cc->abort_next = false;
            return true;
        }
        return false;
    };
    cp.abort_callback_data = &c;
    c.ctx = llama_init_from_model(model, cp);
    if (!c.ctx) return false;
    c.mem = dynamic_cast<llama_memory_hybrid_idx *>(llama_get_memory(c.ctx));
    if (!c.mem || !c.mem->kcmp_on()) {
        fprintf(stderr, "qwen4.qsa_kcompact is not on for this context\n");
        return false;
    }
    return true;
}

} // namespace

int main(int argc, char ** argv) {
    // line-buffered: each line is one write, so it stays whole in a log that also takes stderr
    setvbuf(stdout, nullptr, _IOLBF, 0);
    const char * path = argc > 1 ? argv[1] : std::getenv("LLAMA_KCMP_MODEL");
    if (!path || !*path) {
        printf("SKIP: no model (argv[1] or LLAMA_KCMP_MODEL)\n");
        return 77;
    }
    if (FILE * f = std::fopen(path, "rb")) {
        std::fclose(f);
    } else {
        printf("SKIP: %s not found\n", path);
        return 77;
    }
    if (!std::getenv("GGML_KPERF_TRACE")) {
        setenv("GGML_KPERF_TRACE", "qwen4.kpool_persist", 1);
        g_persist_trace = true;
    }
    llama_backend_init();
    llama_log_set([](ggml_log_level level, const char * text, void *) {
        if (std::strstr(text, "QWEN4_KPOOL_PERSIST_HIT")) ++g_persist_hits;
        if (level >= GGML_LOG_LEVEL_WARN) fputs(text, stderr);
    }, nullptr);

    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 999;
    llama_model * model = llama_model_load_from_file(path, mp);
    if (!model) {
        fprintf(stderr, "failed to load %s\n", path);
        return 1;
    }
    if (!ggml_kperf_on(GGML_KPERF_QWEN4_QSA_KCOMPACT)) {
        printf("SKIP: qwen4.qsa_kcompact is off\n");
        llama_model_free(model);
        return 77;
    }

    {
        ctx_t a;
        if (!make_ctx(a, model, 16384, 1, true, 4)) {
            llama_model_free(model);
            return 1;
        }
        // 1. prefill in 1024-token ubatches, then decode
        a.prefill(0, 6000);
        for (int i = 0; i < 200; ++i) {
            a.decode({ 0 }, 1);
            if (i % 25 == 24) a.check("decode");
        }
        a.report("1. prefill 6000 + 200 decodes");

        // 2. verify-like steps: T=4, then drop 1..3 tokens
        for (int i = 0; i < 60; ++i) {
            a.decode({ 0 }, 4);
            a.check("verify");
            a.rm(0, a.n_past[0] - 1 - i % 3);
            a.decode({ 0 }, 1);
            a.check("after seq_rm");
        }
        a.report("2. T=4 + seq_rm of 1..3 tokens");

        // 5. save one sequence, clear, other content, restore
        {
            std::vector<uint8_t> buf(llama_state_seq_get_size(a.ctx, 0));
            buf.resize(llama_state_seq_get_data(a.ctx, buf.data(), buf.size(), 0));
            const llama_pos saved = a.n_past[0];
            llama_memory_clear(llama_get_memory(a.ctx), true);
            a.n_past[0] = 0;
            a.prefill(0, 3000);
            for (int i = 0; i < 20; ++i) a.decode({ 0 }, 1);
            a.check("other content");
            a.rm(0, 0);
            const bool ok = llama_state_seq_set_data(a.ctx, buf.data(), buf.size(), 0) == buf.size();
            a.n_past[0] = saved;
            const size_t tr = a.trusted();
            for (int i = 0; i < 30; ++i) {
                a.decode({ 0 }, 1);
                a.check("after restore");
            }
            a.report("5. seq save, clear, restore", ok && tr == 0, tr == 0 ? "restore dropped all records" : "RECORDS KEPT");
        }

        // 6. whole-context restore
        {
            std::vector<uint8_t> buf(llama_state_get_size(a.ctx));
            buf.resize(llama_state_get_data(a.ctx, buf.data(), buf.size()));
            const llama_pos saved = a.n_past[0];
            for (int i = 0; i < 40; ++i) a.decode({ 0 }, 1);
            const bool ok = llama_state_set_data(a.ctx, buf.data(), buf.size()) == buf.size();
            a.n_past[0] = saved;
            const size_t tr = a.trusted();
            for (int i = 0; i < 30; ++i) {
                a.decode({ 0 }, 1);
                a.check("after full restore");
            }
            a.report("6. whole-context restore", ok && tr == 0, tr == 0 ? "restore dropped all records" : "RECORDS KEPT");
        }

        // 7. speculative rollback: PARTIAL_ONLY checkpoint restore + seq_rm, which keeps the records
        {
            for (int it = 0; it < 10; ++it) {
                std::vector<uint8_t> buf(llama_state_seq_get_size_ext(a.ctx, 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY));
                buf.resize(llama_state_seq_get_data_ext(a.ctx, buf.data(), buf.size(), 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY));
                const llama_pos pos_max = a.n_past[0] - 1;
                a.decode({ 0 }, 3);
                a.check("draft verify");
                const size_t tr0 = a.trusted();
                const bool ok = llama_state_seq_set_data_ext(a.ctx, buf.data(), buf.size(), 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) == buf.size();
                const size_t tr1 = a.trusted();
                a.rm(0, pos_max + 1);
                a.decode({ 0 }, 1);
                a.check("after partial restore");
                if (!ok || tr1 != tr0 || tr0 == 0) {
                    printf("FAIL 7. partial restore: ok %d, trusted %zu -> %zu\n", ok, tr0, tr1);
                    ++g_fail;
                }
            }
            a.report("7. PARTIAL_ONLY restore + seq_rm", true, "records kept");
        }

        // 8. a context shift (seq_add) is refused for M-RoPE models such as qwen4exp, and the hybrid memory removes only
        //    the tail of a sequence: the regrouping after a removal is covered by 2.

        // 9. aborted decode: the records of the failed step are dropped
        {
            a.abort_next = true;
            const bool failed = !a.decode({ 0 }, 1);
            const bool inflight = a.mem->kcmp_state()->inflight;
            for (int i = 0; i < 10; ++i) {
                a.decode({ 0 }, 1);
                a.check("after abort");
            }
            a.report("9. aborted decode", failed, failed ? (inflight ? "abort left the step in flight" : "abort before the indexer") : "ABORT DID NOT FAIL");
        }

        // 10. shallow prefill (store-only graphs) after a clear, then decode
        {
            llama_memory_clear(llama_get_memory(a.ctx), true);
            a.n_past[0] = 0;
            a.prefill(0, 1500, 300);
            for (int i = 0; i < 30; ++i) {
                a.decode({ 0 }, 1);
                a.check("after shallow prefill");
            }
            a.report("10. shallow prefill + decode");
        }

        // 11. qwen4.kpool_persist: in every QSA layer, the pooled keys the ubatches made are the bytes a re-pool of every pool makes,
        //     and a save and restore brings them back without a re-pool
        {
            a.prefill(0, 2500);
            for (int i = 0; i < 7; ++i) a.decode({ 0 }, 1);
            // verify-like steps with rollbacks, as MTP drafts make them
            for (int i = 0; i < 12; ++i) {
                a.decode({ 0 }, 4);
                a.rm(0, a.n_past[0] - 1 - i % 3);
                a.decode({ 0 }, 1);
            }
            llama_synchronize(a.ctx);
            std::vector<int32_t> layers;
            for (int32_t il = 0; il < llama_model_n_layer(model); ++il) {
                if (a.mem->get_kcmp(il).qs != nullptr) layers.push_back(il);
            }
            auto rows = [&]() {
                llama_synchronize(a.ctx);
                std::vector<std::vector<uint8_t>> res;
                for (const int32_t il : layers) res.push_back(a.mem->kpool_pooled_rows(0, il));
                return res;
            };
            // the first n bytes of each layer agree
            auto same = [&](const std::vector<std::vector<uint8_t>> & x, const std::vector<std::vector<uint8_t>> & y) {
                bool ok = x.size() == y.size() && !x.empty();
                for (size_t i = 0; ok && i < x.size(); ++i) {
                    ok = !x[i].empty() && y[i].size() >= x[i].size() && std::memcmp(x[i].data(), y[i].data(), x[i].size()) == 0;
                }
                return ok;
            };
            const auto made = rows();

            std::vector<uint8_t> buf(llama_state_seq_get_size(a.ctx, 0));
            buf.resize(llama_state_seq_get_data(a.ctx, buf.data(), buf.size(), 0));
            const llama_pos saved = a.n_past[0];

            a.mem->kpool_repool_all(0);
            a.decode({ 0 }, 1);
            const bool same_repool = same(made, rows());

            llama_memory_clear(llama_get_memory(a.ctx), true);
            a.n_past[0] = 0;
            a.prefill(0, 900);
            a.rm(0, 0);
            const int hits0 = g_persist_hits;
            const bool ok = llama_state_seq_set_data(a.ctx, buf.data(), buf.size(), 0) == buf.size();
            a.n_past[0] = saved;
            const bool hit = !g_persist_trace || !ggml_kperf_on_for(GGML_KPERF_QWEN4_KPOOL_PERSIST, "qwen4exp") || g_persist_hits > hits0;
            a.decode({ 0 }, 1);
            const bool same_restore = same(made, rows());
            for (int i = 0; i < 10; ++i) {
                a.decode({ 0 }, 1);
                a.check("after restore with pooled keys");
            }

            char extra[160];
            snprintf(extra, sizeof(extra), "%zu layers x %zu pools, re-pool %s, restore %s%s", layers.size(), made.empty() ? 0 : made[0].size()/136,
                same_repool ? "same" : "DIFFERENT", same_restore ? "same" : "DIFFERENT", hit ? "" : ", NO PERSIST TRACE");
            a.report("11. pooled keys: re-pool, save + restore", ok && same_repool && same_restore && hit, extra);
        }
    }

    // 3. unified, 2 sequences: seq_cp, then interleaved decode (the PLE n-gram input refuses tokens shared by sequences)
    {
        ctx_t b;
        if (!make_ctx(b, model, 16384, 2, true)) {
            llama_model_free(model);
            return 1;
        }
        b.prefill(0, 3000);
        llama_memory_seq_cp(llama_get_memory(b.ctx), 0, 1, -1, -1);
        b.n_past[1] = b.n_past[0];
        for (int i = 0; i < 80; ++i) {
            b.decode({ 0, 1 }, 1);
            if (i % 10 == 9) b.check("2 sequences");
        }
        for (int i = 0; i < 20; ++i) {
            b.decode({ i % 2 }, 1);
            b.check("one of 2 sequences");
        }
        b.report("3. unified 2 sequences, seq_cp, divergence");
    }

    // 4. non-unified seq_cp: a stream copy in the next update
    {
        ctx_t c;
        if (!make_ctx(c, model, 16384, 2, false)) {
            llama_model_free(model);
            return 1;
        }
        c.prefill(0, 2000);
        for (int i = 0; i < 20; ++i) c.decode({ 0 }, 1);
        c.check("before copy");
        llama_memory_seq_cp(llama_get_memory(c.ctx), 0, 1, -1, -1);
        c.n_past[1] = c.n_past[0];
        for (int i = 0; i < 40; ++i) {
            c.decode({ i % 2 }, 1);
            c.check("after stream copy");
        }
        c.report("4. non-unified seq_cp (stream copy)");
    }

    // 12. unified, 2 sequences that share the pools of 3000 tokens after a seq_cp: a ubatch of both has more pools than the 1024 the
    //     4096 cells hold, the size of the pool lists of the reserve; the graph is built again (ggml-alloc grows the buffer if it
    //     needs more) and its HIP graph captured again; then each sequence alone, which is below the reserve again
    {
        ctx_t e;
        if (!make_ctx(e, model, 4096, 2, true)) {
            llama_model_free(model);
            return 1;
        }
        const uint32_t kpool = e.mem->get_kpool();
        e.prefill(0, 3000);
        const size_t size0 = e.compute_size();
        llama_memory_seq_cp(llama_get_memory(e.ctx), 0, 1, -1, -1);
        e.n_past[1] = e.n_past[0];
        const uint32_t n_pool_2 = 2 * uint32_t(e.n_past[0] / kpool);
        bool ok = n_pool_2 > 4096 / kpool;
        for (int i = 0; i < 40; ++i) {
            ok = e.decode({ 0, 1 }, 1) && e.finite(2) && ok;
            e.check("2 sequences above the pool reserve");
        }
        for (int i = 0; i < 20; ++i) {
            ok = e.decode({ i % 2 }, 1) && e.finite(1) && ok;
            e.check("one of 2 sequences");
        }
        char extra[160];
        snprintf(extra, sizeof(extra), "pools of the 2 sequences %u (reserve %u), compute %.2f -> %.2f MiB, decodes %s", n_pool_2, 4096 / kpool,
            size0 / 1048576.0, e.compute_size() / 1048576.0, ok ? "ok" : "FAILED OR NOT FINITE");
        e.report("12. unified 2 sequences above the pool reserve", ok, extra);
    }

    // 13. unified, 2 sequences that share the pools of 10000 tokens after a seq_cp: they need 20 table pages of 256 pools, the
    //     tables of 16384 cells have 18; the pools without a page read the idx cache. After seq_rm of the first sequence its pages
    //     go back to the free list and the second sequence takes the pages it lacked.
    {
        ctx_t d;
        if (!make_ctx(d, model, 16384, 2, true)) {
            llama_model_free(model);
            return 1;
        }
        const uint32_t kpool = d.mem->get_kpool();
        const auto * st = d.mem->kcmp_state();
        auto owned = [&](llama_seq_id s) {
            uint32_t n = 0;
            for (uint32_t pg = 0; pg < st->n_page_seq; ++pg) {
                n += st->page_of[(size_t) s*st->n_page_seq + pg] >= 0;
            }
            return n;
        };
        auto needed = [&](llama_seq_id s) {
            return (uint32_t(d.n_past[s] / kpool) + st->n_page_slot - 1) / st->n_page_slot;
        };
        d.prefill(0, 10000);
        const uint32_t n_page = uint32_t(st->rec_cell.size() / st->n_page_slot);
        llama_memory_seq_cp(llama_get_memory(d.ctx), 0, 1, -1, -1);
        d.n_past[1] = d.n_past[0];
        bool ok = true;
        for (int i = 0; i < 40; ++i) {
            ok = d.decode({ 0, 1 }, 1) && d.finite(2) && ok;
            if (i % 10 == 9) d.check("2 sequences, tables out of pages");
        }
        const uint32_t need0 = needed(0), need1 = needed(1), own0 = owned(0), own1 = owned(1);
        const size_t   n_free = st->page_free.size();
        const bool exhausted = n_free == 0 && own0 + own1 == n_page && need0 + need1 > n_page && own1 < need1;
        d.rm(0, 0);
        for (int i = 0; i < 20; ++i) {
            ok = d.decode({ 1 }, 1) && d.finite(1) && ok;
            d.check("after seq_rm of the other sequence");
        }
        const bool reused = owned(0) == 0 && owned(1) == needed(1) && owned(1) > own1;
        char extra[200];
        snprintf(extra, sizeof(extra), "%u pages, needed %u + %u, owned %u + %u, free %zu; after seq_rm owned %u + %u of %u; decodes %s", n_page,
            need0, need1, own0, own1, n_free, owned(0), owned(1), needed(1), ok ? "ok" : "FAILED OR NOT FINITE");
        d.report("13. unified 2 sequences above the table pages", ok && exhausted && reused, extra);
    }

    llama_model_free(model);
    llama_backend_free();
    if (g_fail) {
        printf("%d FAILED\n", g_fail);
        return 1;
    }
    printf("ALL KCMP INVARIANT SCENARIOS PASSED\n");
    return 0;
}
