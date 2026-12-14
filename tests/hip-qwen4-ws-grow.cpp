// qwen4.qsa_ws_alloc on a real Qwen4 model (gfx1103) when the sequences of a call share the cells of a prompt. n_seq sequences of a
// unified cache share them after a seq_cp, and each call decodes n_tok tokens of every sequence. The pools of a ubatch are those of its
// sequences. Each case runs in one of two arms:
//   split: the product context. A qwen4exp context on gfx1103 with flash attention, one KV stream, Q8_0 K and V and a k-pool of at most
//          4 cells splits every call per sequence (ubatch_one_seq, forced). A sequence holds a cell once, so the pools of a ubatch stay
//          within the bound of the reserve (below): the creation line must show the forced split, the pools of the largest ubatch must
//          be within the bound, the compute buffer must not grow, and with the entry on the QSA ops of the per-sequence ubatches take
//          their workspace behind their output.
//   joint: the test override of the split (LLAMA_TEST_ONE_SEQ_OFF=1 with LLAMA_TEST_FLAG=1, the ubatches of a call as without the
//          split, as in a context the split is not forced on). A ubatch of all sequences has the pools of the prompt n_seq times: the
//          pools of the smallest such ubatch must be above the bound of the reserve, ggml-alloc grows the compute buffer for them, and
//          with the entry on the buffer must grow and the QSA ops of the larger graphs must still take their workspace behind their
//          output.
// The bound of the reserve: a context reserves its graphs at its creation, the class-U reserve and, in a build with qwen4.qsa_tok and
// no configuration reason, the class-F one (both arms here: the override changes the split only), while its cache is empty. No reserve
// state there holds more pools than the cells of the indexer cache / kpool, times its streams (one here; kpool_n_pool_cells): the full
// states take that many, a shallow state at most the pool budget, a class-F topology the pools of its one sequence, at most that many
// again (the constructor of a reserve state of llama_memory_hybrid_idx_context, llama_qsa_tok_reserve_list). A later reserve would
// size its states by the pools in the cache, which a seq_cp makes larger, so both arms also require that no reserve runs after the
// creation. It counts the calls of llama_context::sched_reserve that reserve: the INFO line "sched_reserve: reserving ...", exactly,
// which a call prints once, after its early return; its DEBUG lines ("sched_reserve: reserving full memory module" and others) reach
// the callback too and are not counted. The creation must show one call at least (else the count is blind), and none may follow it;
// the number at the creation is printed, not checked (one per reserve the build makes). The case makes none of the calls that ask
// for a reserve. The bound is read from the cache.
// The growth is judged on the measured bytes of the device compute buffers (after the calls of all sequences above the size after the
// reserve and above the size after the prompt), not on the pool counts: above the bound the pool lists of a graph of all sequences are
// longer than those of every reserved graph, but the graph is not larger in bytes for that alone. A build with qwen4.qsa_tok runs every
// ubatch of one sequence of a context without a configuration reason as class F, the prompt of sequence 0 too, and reserves each
// class-F topology at the creation; with Q8_0 K and V qwen4.qsa_tok takes its gf4n form for a window of up to 4102 cells, with a
// workspace (behind its output with the entry on) of 32 KiB per 16 cells, 8 MiB at 4096 cells. Where such a graph needs more bytes
// than the graph of all sequences, the joint case does not reach the growth and fails with "the buffer did not grow"; the pools of the
// default joint case widen the margin (4 sequences, about 3.9 times the bound), they do not make it certain.
// The pool counts of the ubatches are calculated from the positions the case decoded (the complete pools of kpool positions of each
// sequence of the ubatch, summed; the first call of all sequences has the fewest, the last one the most), not read from the graphs: the
// runs trace qwen4.qsa_ws_alloc only, and an eval callback would change the class of the context.
// Both arms also need the QSA ops to run in the ubatches of the calls: 8 or more tokens and 2048 or more pools in the smallest of them.
// The pool inputs of the graph are at the peak of the compute buffer only with small ubatches and one output per sequence: the default
// cases are 8192 cells with ubatches of 8 tokens (4 sequences x 2 tokens, joint) and 16384 cells with ubatches of 16 tokens (2 x 8,
// split: 8 per ubatch), each with a prompt of nearly all cells.
// A QWEN4_QSA_WS_HIT line carries the name of the output of the op; each phase of the case (below) counts them in two counters:
//   indexer_top_k: an output named indexer_top_k-<layer>, qwen4.qsa_indexer_topk (the selector of the QSA layer), in both arms.
//   non-indexer:   every other HIT line, the attention of the QSA layer, whose output the graph leaves unnamed. That is qwen4.qsa_pfattn
//                  in the joint arm (several sequences in a ubatch); in the split arm it is qwen4.qsa_pfattn in a build without
//                  qwen4.qsa_tok, and qwen4.qsa_tok in a build that has it (a ubatch of one sequence of this context is class F, and
//                  every QSA layer runs qwen4.qsa_tok). The two ops print the same line (no name, the same shape with one stream), so
//                  this counter shows that the attention of the QSA layers took its workspace behind its output, not which op it was.
// The op is not witnessed per call: the route of a call (class F: qwen4.qsa_tok, class U: qwen4.qsa_pfattn) follows from the class of
// the context, fixed at its creation, and from the sequences of its ubatches, which ubatch_one_seq (also fixed at the creation) decides
// for the calls of all sequences. A witness per call needs an eval callback or another trace entry, and the callback changes the class
// of the context; so the counters belong to the arm, not to an op.
// The case counts the QWEN4_QSA_WS lines in three phases: the prompt (from the creation of the context to the last single token of
// sequence 0), the 6 calls of all sequences, and the later calls (2 x n_seq calls of one sequence, then one of all sequences).
// With the entry on and traced, both arms need indexer_top_k > 0 and non-indexer > 0 in the calls of all sequences, and no
// QWEN4_QSA_WS_MISS line in any phase.
// Each case prints its compute buffer sizes, the counters of the calls of all sequences, those of the whole case with its WS_MISS lines
// by phase, and a hash of all logits. A case is named by its arm and its numbers in the order of the argument (n_ctx:n_ubatch:
// n_prompt:n_tok:n_seq, e.g. "joint 8192:8:7900:2:4"); the case line and the hash line carry the name, so the hashes of runs with
// other cases or another order are compared by name, not by position.
// hip-qwen4-ws-grow-ab.sh runs it with GGML_KPERF_TRACE=qwen4.qsa_ws_alloc and with GGML_KPERF_OFF=qwen4.qsa_ws_alloc: the hashes must
// be the same for each case name, and the run with the entry on must show the HIT lines (and the growth of the joint cases).
//
//   hip-qwen4-ws-grow MODEL [n_ctx:n_ubatch:n_prompt:n_tok[:n_seq[:split|joint]] ...]
//   (n_seq 2 by default, the arm split by default; MODEL may also come from LLAMA_KCMP_MODEL; exit 77 without it)
#include "llama.h"
#include "llama-ext.h"
#include "llama-memory-hybrid-idx.h"

#include "ggml-kperf.h"

#include <algorithm>
#include <cinttypes>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace {

int g_fail = 0;

// the QWEN4_QSA_WS lines of the current phase
struct ws_count {
    int    hit_topk  = 0; // qwen4.qsa_indexer_topk
    int    hit_other = 0; // non-indexer: the attention of the QSA layer (qwen4.qsa_pfattn or qwen4.qsa_tok, see above)
    int    miss      = 0;
    size_t ws_max    = 0;

    ws_count & operator+=(const ws_count & o) {
        hit_topk  += o.hit_topk;
        hit_other += o.hit_other;
        miss      += o.miss;
        ws_max     = std::max(ws_max, o.ws_max);
        return *this;
    }
};

ws_count g_ws;

// the decision of the last context made: "true (forced: ...)" or "false (...)" of its "ubatch_one_seq = " creation line
std::string g_one_seq;

// the reserve calls of the contexts made so far: the INFO line of a call of llama_context::sched_reserve that reserves (not its DEBUG
// lines, which begin alike)
int g_n_reserve = 0;

void log_cb(ggml_log_level level, const char * text, void *) {
    if (level == GGML_LOG_LEVEL_INFO && std::strcmp(text, "sched_reserve: reserving ...\n") == 0) {
        g_n_reserve++;
    }
    const char * q = std::strstr(text, "ubatch_one_seq ");
    if (q != nullptr) {
        q += std::strlen("ubatch_one_seq");
        while (*q == ' ') {
            ++q;
        }
        if (q[0] == '=' && q[1] == ' ') {
            g_one_seq.assign(q + 2, std::strcspn(q + 2, "\n"));
        }
    }
    const char * p = std::strstr(text, "QWEN4_QSA_WS_");
    if (p != nullptr) {
        const bool hit = std::strncmp(p, "QWEN4_QSA_WS_HIT ", 17) == 0;
        if (hit) {
            const char * w = std::strstr(p, " ws=");
            const size_t ws = w ? std::strtoull(w + 4, nullptr, 10) : 0;
            g_ws.ws_max = std::max(g_ws.ws_max, ws);
            // the top-k of the indexer (named indexer_top_k-<layer> by the graph), else non-indexer: the attention op of the QSA layer,
            // which has no name of its own (qwen4.qsa_pfattn and qwen4.qsa_tok print the same line)
            if (std::strncmp(p + 17, "indexer_top_k-", 14) == 0) {
                g_ws.hit_topk++;
            } else {
                g_ws.hit_other++;
            }
        } else {
            g_ws.miss++;
            fputs(text, stderr);
        }
        return;
    }
    if (level >= GGML_LOG_LEVEL_WARN) {
        fputs(text, stderr);
    }
}

struct cfg_t {
    uint32_t n_ctx;
    uint32_t n_ubatch;
    int      n_prompt;
    int      n_tok; // tokens of each sequence in a call of all sequences
    int      n_seq; // sequences that share the cells of the prompt
    bool     joint; // the test override of the split: a ubatch holds the tokens of all sequences of a call
};

// sets an environment variable for the creation of one context and puts the old value back
struct env_scope {
    std::string name;
    bool        had = false;
    std::string old;

    env_scope(const char * n, const char * v) : name(n) {
        if (const char * o = std::getenv(n)) {
            had = true;
            old = o;
        }
        setenv(n, v, 1);
    }
    ~env_scope() {
        if (had) {
            setenv(name.c_str(), old.c_str(), 1);
        } else {
            unsetenv(name.c_str());
        }
    }
};

uint64_t fnv(uint64_t h, const void * data, size_t n) {
    const auto * p = (const uint8_t *) data;
    for (size_t i = 0; i < n; ++i) {
        h = (h ^ p[i]) * 0x100000001b3ULL;
    }
    return h;
}

struct run_t {
    llama_context           * ctx = nullptr;
    llama_memory_hybrid_idx * mem = nullptr;
    std::mt19937              rng{ 11 };
    std::vector<llama_pos>    n_past;
    uint64_t                  hash = 0xcbf29ce484222325ULL;
    int                       n_vocab = 0;

    ~run_t() {
        if (ctx) llama_free(ctx);
    }

    llama_token tok() { return llama_token(100 + rng() % 30000); }

    // n tokens of each sequence in seqs, in one batch; the last token of each sequence has logits, which go into the hash
    bool decode(const std::vector<llama_seq_id> & seqs, int n) {
        llama_batch_ext * b = llama_batch_ext_init(ctx);
        std::vector<int32_t> outs; // batch index of the token with logits of each sequence
        for (const auto s : seqs) {
            for (int i = 0; i < n; ++i) {
                const int32_t j = llama_batch_ext_add_token(b, s, tok());
                if (j < 0) {
                    llama_batch_ext_free(b);
                    return false;
                }
                const llama_pos pos = n_past[s] + i;
                llama_batch_ext_set_pos(b, j, &pos);
                llama_batch_ext_set_output_logits(b, j, i == n - 1);
                if (i == n - 1) {
                    outs.push_back(j);
                }
            }
        }
        const int rc = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b);
        llama_batch_ext_free(b);
        if (rc != 0) {
            return false;
        }
        for (const auto s : seqs) {
            n_past[s] += n;
        }
        for (const int32_t j : outs) {
            const float * v = llama_get_logits_ith(ctx, j);
            if (v == nullptr) {
                return false;
            }
            for (int k = 0; k < n_vocab; ++k) {
                if (!std::isfinite(v[k])) {
                    return false;
                }
            }
            hash = fnv(hash, v, sizeof(float)*n_vocab);
        }
        return true;
    }

    // the compute buffers of the device, where the QSA ops and their workspaces are
    size_t compute_size() const {
        size_t res = 0;
        for (const auto & [buft, mb] : llama_get_memory_breakdown(ctx)) {
            if (!ggml_backend_buft_is_host(buft)) {
                res += mb.compute;
            }
        }
        return res;
    }
};

double mib(size_t n) {
    return n / 1048576.0;
}

void run_case(llama_model * model, const cfg_t & c) {
    // the name of the case: its arm and its numbers in the order of the argument
    char name[96];
    snprintf(name, sizeof(name), "%s %u:%u:%d:%d:%d", c.joint ? "joint" : "split", c.n_ctx, c.n_ubatch, c.n_prompt, c.n_tok, c.n_seq);
    run_t r;
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx           = c.n_ctx;
    cp.n_batch         = c.n_ubatch;
    cp.n_ubatch        = c.n_ubatch;
    cp.n_seq_max       = c.n_seq;
    cp.n_outputs_max   = c.n_seq; // one output per sequence: the logits do not decide the size of the compute buffer
    cp.kv_unified      = true;
    cp.type_k          = GGML_TYPE_Q8_0;
    cp.type_v          = GGML_TYPE_Q8_0;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.offload_kqv     = true;
    cp.no_perf         = true;
    g_one_seq.clear();
    g_ws = {}; // the first phase of the case, the prompt, counts from the creation of the context on
    const int n_rsv_before = g_n_reserve;
    if (c.joint) {
        // read once, at the creation of the context
        env_scope off ("LLAMA_TEST_ONE_SEQ_OFF", "1");
        env_scope flag("LLAMA_TEST_FLAG", "1");
        r.ctx = llama_init_from_model(model, cp);
    } else {
        r.ctx = llama_init_from_model(model, cp);
    }
    if (r.ctx == nullptr) {
        printf("FAIL case %s: no context\n", name);
        ++g_fail;
        return;
    }
    const std::string one_seq = g_one_seq;
    const int n_rsv_made   = g_n_reserve - n_rsv_before; // the reserve calls of the creation
    const int n_rsv_seen   = g_n_reserve;
    r.mem = dynamic_cast<llama_memory_hybrid_idx *>(llama_get_memory(r.ctx));
    r.n_past.assign(c.n_seq, 0);
    r.n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    if (r.mem == nullptr || r.mem->get_mem_idx() == nullptr || r.mem->get_kpool() == 0) {
        printf("FAIL case %s: not a qwen4exp model with an indexer cache\n", name);
        ++g_fail;
        return;
    }
    const uint32_t kpool      = r.mem->get_kpool();
    const uint32_t n_cell_idx = r.mem->get_mem_idx()->get_size();
    const uint32_t n_stream   = r.mem->get_mem_idx()->get_n_stream();
    // the bound of the reserve: the most pools a reserve state of the creation holds, class U or class F (see above), the cells of the
    // indexer cache / kpool, times its streams (kpool_n_pool_cells)
    const uint32_t n_pool_res = n_cell_idx / kpool * n_stream;
    const size_t   size_res   = r.compute_size();

    bool ok = true;
    // the prompt of sequence 0 in ubatches of n_ubatch, then one token at a time for a while
    for (int done = 0; ok && done < c.n_prompt; done += (int) c.n_ubatch) {
        ok = r.decode({ 0 }, std::min<int>(c.n_ubatch, c.n_prompt - done));
    }
    for (int i = 0; ok && i < 4; ++i) {
        ok = r.decode({ 0 }, 1);
    }
    llama_synchronize(r.ctx);
    const size_t size_one = r.compute_size();

    // the other sequences share the cells of sequence 0: a ubatch of all of them (joint) has the pools of the prompt n_seq times, a
    // ubatch of one of them (split) those of one sequence
    std::vector<llama_seq_id> all;
    for (llama_seq_id s = 0; s < c.n_seq; ++s) {
        if (s > 0) {
            llama_memory_seq_cp(llama_get_memory(r.ctx), 0, s, -1, -1);
            r.n_past[s] = r.n_past[0];
        }
        all.push_back(s);
    }
    // calculated, not read from the graph: the complete pools of a sequence after the first call of all sequences, the fewest of the
    // ubatches of these calls (a ubatch of all sequences in the joint arm, of one in the split arm)
    const uint32_t n_pool_seq = uint32_t((r.n_past[0] + c.n_tok) / kpool);
    const uint32_t n_pool_ub  = c.joint ? c.n_seq*n_pool_seq : n_pool_seq;
    const int      n_tok_ub   = c.joint ? c.n_seq*c.n_tok : c.n_tok;
    const ws_count ws_one     = g_ws; // the prompt
    g_ws = {};
    for (int i = 0; ok && i < 6; ++i) {
        ok = r.decode(all, c.n_tok);
    }
    llama_synchronize(r.ctx);
    const ws_count ws_two   = g_ws; // the calls of all sequences
    const size_t   size_two = r.compute_size();
    g_ws = {};

    // then each sequence alone (below the reserve again) and all together once more
    for (int i = 0; ok && i < 2*c.n_seq; ++i) {
        ok = r.decode({ i % c.n_seq }, c.n_tok);
    }
    ok = ok && r.decode(all, c.n_tok);
    llama_synchronize(r.ctx);
    const size_t   size_end = r.compute_size();
    const ws_count ws_end   = g_ws; // the later calls
    ws_count ws_case = ws_one;
    ws_case += ws_two;
    ws_case += ws_end;

    // calculated as above: the most pools of a ubatch of the case, those of the last call of all sequences (every sequence ends at the
    // same position): of all sequences in the joint arm, of one in the split arm
    uint32_t n_pool_end = 0;
    for (llama_seq_id s = 0; s < c.n_seq; ++s) {
        const uint32_t n = uint32_t(r.n_past[s] / kpool);
        n_pool_end = c.joint ? n_pool_end + n : std::max(n_pool_end, n);
    }

    const bool trace_on = ggml_kperf_on_for(GGML_KPERF_QWEN4_QSA_WS_ALLOC, "qwen4exp") && ggml_kperf_trace(GGML_KPERF_QWEN4_QSA_WS_ALLOC);
    const bool grew     = size_two > size_one && size_two > size_res;
    const bool grew_any = std::max({ size_one, size_two, size_end }) > size_res;
    // the split of the context: forced in the product configuration, off through the test override in the joint arm
    const bool split_ok = c.joint ? one_seq.rfind("false (off: test override", 0) == 0 : one_seq.rfind("true (forced:", 0) == 0;
    // the case reaches what it checks, by the calculated pool counts: a call of all sequences is one ubatch (joint) or one per
    // sequence (split), the QSA ops run in the smallest of them (qwen4.qsa_indexer_topk needs 8 or more tokens and 2048 or more
    // pools); joint: the smallest is above the bound of the reserve; split: the largest is within it; and the bound holds for every
    // reserve of the context: all of them ran at its creation, with the cache empty
    const bool qsa_ok   = n_tok_ub >= 8 && n_tok_ub <= (int) c.n_ubatch && n_pool_ub >= 2048;
    const bool pool_ok  = c.joint ? n_pool_ub > n_pool_res : n_pool_end <= n_pool_res;
    // (the creation must show one call at least, else the log does not show the reserve calls to this count)
    const int  n_rsv    = g_n_reserve - n_rsv_seen; // the reserve calls after the creation
    const bool rsv_ok   = n_rsv_made > 0 && n_rsv == 0;
    // with the entry on and traced, the QSA ops of these ubatches must have used the workspace behind their output, never the pool:
    // the selector (qwen4.qsa_indexer_topk) and the attention (non-indexer: qwen4.qsa_pfattn or qwen4.qsa_tok, see above)
    const bool ws_ok    = !trace_on || (ws_two.hit_topk > 0 && ws_two.hit_other > 0 && ws_two.miss == 0);
    // and no QSA op of the other phases of the case may have taken its workspace from the pool either
    const bool one_ok   = !trace_on || ws_one.miss == 0;
    const bool end_ok   = !trace_on || ws_end.miss == 0;
    // joint: the graphs above the reserve grow the compute buffer (with the entry on); split: the reserve holds every graph
    const bool size_ok  = c.joint ? (!trace_on || grew) : !grew_any;
    const bool pass     = ok && split_ok && qsa_ok && pool_ok && rsv_ok && ws_ok && one_ok && end_ok && size_ok;
    std::string why;
    for (const auto & [bad, what] : std::initializer_list<std::pair<bool, const char *>>{
            { !split_ok, c.joint ? "the split is not off" : "the split is not forced" },
            { !qsa_ok,   "the ubatch runs no QSA op" },
            { !pool_ok,  c.joint ? "the pools are not above the bound of the reserve" : "the pools are above the bound of the reserve" },
            { !rsv_ok,   n_rsv_made > 0 ? "a reserve after the creation" : "no reserve line at the creation" },
            { !ws_ok,    "a QSA op without the workspace behind its output" },
            { !one_ok,   "a WS_MISS in the prompt" },
            { !end_ok,   "a WS_MISS in the later calls" },
            { !size_ok,  c.joint ? "the buffer did not grow" : "the buffer grew" } }) {
        if (bad) {
            why += (why.empty() ? " [" : ", ") + std::string(what);
        }
    }
    why += why.empty() ? "" : "]";
    printf("%s case %s: ubatch_one_seq %s, pools of %s (calculated) %u..%u "
           "(bound of the reserve %u = %u cells / kpool %u x %u streams), reserve calls at the creation %d after it %d, "
           "device compute %.4f -> %.4f -> %.4f -> %.4f MiB%s, calls of all sequences: WS_HIT indexer_top_k %d non-indexer %d, "
           "WS_MISS %d, ws max %zu; whole case: WS_HIT indexer_top_k %d non-indexer %d, WS_MISS %d (prompt %d, calls of all sequences %d, "
           "later calls %d), ws max %zu%s%s\n",
           pass ? "PASS" : "FAIL", name,
           one_seq.empty() ? "(no creation line)" : one_seq.c_str(), c.joint ? "the ubatch of all sequences" : "the ubatch of one sequence",
           n_pool_ub, n_pool_end, n_pool_res, n_cell_idx, kpool, n_stream, n_rsv_made, n_rsv,
           mib(size_res), mib(size_one), mib(size_two), mib(size_end), (c.joint ? grew : grew_any) ? " (grew)" : " (did not grow)",
           ws_two.hit_topk, ws_two.hit_other, ws_two.miss, ws_two.ws_max,
           ws_case.hit_topk, ws_case.hit_other, ws_case.miss, ws_one.miss, ws_two.miss, ws_end.miss, ws_case.ws_max,
           ok ? "" : ", DECODE FAILED OR NOT FINITE", why.c_str());
    printf("case %s hash %016" PRIx64 "\n", name, r.hash);
    g_fail += !pass;
}

} // namespace

int main(int argc, char ** argv) {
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
    std::vector<cfg_t> cfgs;
    for (int i = 2; i < argc; ++i) {
        cfg_t c = { 0, 0, 0, 0, 2, false };
        char arm[8] = { 0 };
        const int n = sscanf(argv[i], "%u:%u:%d:%d:%d:%7s", &c.n_ctx, &c.n_ubatch, &c.n_prompt, &c.n_tok, &c.n_seq, arm);
        const bool arm_ok = n < 6 || std::strcmp(arm, "split") == 0 || std::strcmp(arm, "joint") == 0;
        c.joint = n == 6 && std::strcmp(arm, "joint") == 0;
        if (n < 4 || c.n_seq < 2 || c.n_seq > 4 || !arm_ok) {
            fprintf(stderr, "bad case %s (n_ctx:n_ubatch:n_prompt:n_tok[:n_seq[:split|joint]], n_seq 2..4)\n", argv[i]);
            return 1;
        }
        cfgs.push_back(c);
    }
    if (cfgs.empty()) {
        cfgs.push_back(cfg_t{  8192,  8,  7900, 2, 4, true  });
        cfgs.push_back(cfg_t{ 16384, 16, 16000, 8, 2, false });
    }

    llama_backend_init();
    llama_log_set(log_cb, nullptr);
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 999;
    llama_model * model = llama_model_load_from_file(path, mp);
    if (!model) {
        fprintf(stderr, "failed to load %s\n", path);
        return 1;
    }
    printf("qwen4.qsa_ws_alloc %s, trace %s\n", ggml_kperf_on_for(GGML_KPERF_QWEN4_QSA_WS_ALLOC, "qwen4exp") ? "on" : "off",
           ggml_kperf_trace(GGML_KPERF_QWEN4_QSA_WS_ALLOC) ? "on" : "off");
    for (const cfg_t & c : cfgs) {
        run_case(model, c);
    }
    llama_model_free(model);
    llama_backend_free();
    if (g_fail) {
        printf("%d FAILED\n", g_fail);
        return 1;
    }
    printf("ALL WS GROW CASES PASSED\n");
    return 0;
}
