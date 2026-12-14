#pragma once

// The route counters of the per-token attention qwen4.qsa_tok of one qwen4exp context and their lines. Each computed ubatch of a
// routed graph (a target graph, an MTP draft graph with outputs; a reused graph counts again) counts once: class F as a HIT of the
// context's kind, class U as a MISS under "all", under "u25" (qwen4.qsa_tok or qwen4.qsa_tok_body off) or else "other", and under each
// id of its reasons. A ubatch counts only once its graph was computed: the k-pool input of its graph stages it when it sets the inputs
// (stage), llama_context settles it after graph_compute - commit when that succeeded, drop when it failed, was aborted or an eval
// callback cancelled it (the scheduler then still returns success). "Computed" is the status of the scheduler: on an async backend the
// submission of the whole graph, not its completion on the device (a device fault found later is not seen). The graphs of the
// optimizer (ggml_opt_eval returns no status) do not stage and are not counted. The counting itself does not allocate and does not
// throw (commit, count, stage, drop): the counts never split. A reused graph counts the reasons it was built with; its key
// (llama_qsa_tok_reuse_ok) requires them equal bit for bit to the reasons of the new ubatch, so they are the ubatch's own; a graph
// refused by its probe is never reused. An MTP graph without outputs that goes through attention (qwen35moe.mtpstore off or not usable,
// f.ex. with an eval callback) is an attention attempt, not a draft dispatch: it counts under zero_output, not as a HIT or MISS. The
// lines are printed once per context, outside any timed region, always all of them (also with count 0):
//   QWEN4_QSA_TOK_HIT ctx=<target|mtp> kind=<target|draft_f16|draft_q8_0> count=<n> inspected=<m>
//   QWEN4_QSA_TOK_MISS ctx=<target|mtp> reason=<all|u25|other|id> count=<n> inspected=<m>
// with inspected = the counted ubatches (HIT count + MISS all count). The first class-U ubatch of the process gives one warning:
//   QWEN4_QSA_TOK_WARN ctx=<target|mtp> class U: <id>[,<id>...]
// An MTP draft context also prints the STORE_ONLY witness of its zero-output mirror graphs (no class, no attention):
//   QWEN4_QSA_STORE_ONLY ctx=mtp what=stores count=<rows stored> inspected=<mirror graphs computed>
//   QWEN4_QSA_STORE_ONLY ctx=mtp what=attention_nodes count=<attention nodes in them> inspected=<mirror graphs computed>
// and every context prints how the staged ubatches settled (computed = HIT + MISS all + zero_output + mirror graphs; failed: a failed,
// aborted or cancelled compute, or a staged ubatch that never settled):
//   QWEN4_QSA_TOK_ATTEMPT ctx=<target|mtp> staged=<n> computed=<n> failed=<n> zero_output=<n> zero_output_f=<n>
// with zero_output_f the class-F ones of zero_output. A log that failed is named instead (what=warn: the warning; what=lines: these lines
// from the first that failed on):
//   QWEN4_QSA_TOK_DROP ctx=<target|mtp> what=<warn|lines>
// Header-only and internal: llama_context owns the counters and settles, the k-pool input of a routed or mirror graph stages, the tests
// use it directly.

#include "llama-memory-hybrid-idx.h"

#include "ggml.h"
#include "ggml-qwen4-qsa.h"

#include <atomic>
#include <cinttypes>
#include <cstdio>
#include <string>
#include <vector>

// the ids of the reasons of a class-U ubatch; the first LLAMA_QSA_TOK_CFG_BITS follow the bits of the configuration reasons of the
// context (llama_cparams::qwen4_cfg_u: the device, no flash attention, an eval callback, n_stream > 1, the K / V types, the k-pool, a
// build without the gfx1103 specialization); sched_only is the one reason under the scheduler-only fixture arm
enum llama_qsa_tok_reason : int {
    LLAMA_QSA_TOK_R_DEVICE,
    LLAMA_QSA_TOK_R_NO_FA,
    LLAMA_QSA_TOK_R_EVAL_CB,
    LLAMA_QSA_TOK_R_N_STREAM,
    LLAMA_QSA_TOK_R_KV_TYPE,
    LLAMA_QSA_TOK_R_KPOOL,
    LLAMA_QSA_TOK_R_BUILD,
    LLAMA_QSA_TOK_R_F16_RUNS,
    LLAMA_QSA_TOK_R_MULTI_SEQ,
    LLAMA_QSA_TOK_R_SHAPE_GUARD,
    LLAMA_QSA_TOK_R_SCHED_ONLY,
    LLAMA_QSA_TOK_R_N,
};
static constexpr int LLAMA_QSA_TOK_CFG_BITS = 7;
static constexpr const char * LLAMA_QSA_TOK_REASON_NAMES[LLAMA_QSA_TOK_R_N] = {
    "device", "no_fa", "eval_cb", "n_stream", "kv_type", "kpool", "build", "f16_runs", "multi_seq", "shape_guard", "sched_only",
};

// whether a routed graph built for reasons built_miss (llama_qsa_tok_miss, LLAMA_QSA_TOK_MISS_SHAPE when its probe refused) serves a
// ubatch whose reasons without the probe are miss_cfg_now: only for the same reasons bit for bit, so the graph keeps its class and the
// reasons it counts are the ubatch's own. A graph refused by its probe is never reused: the probe of the new ubatch can pass where the
// old one refused (f.ex. the list mode changed SCORED -> ROWS_ONLY while T, the window and the pools stayed), so the ubatch builds and
// probes again
static inline bool llama_qsa_tok_reuse_ok(uint32_t built_miss, uint32_t miss_cfg_now) {
    return (built_miss & LLAMA_QSA_TOK_MISS_SHAPE) == 0 && built_miss == miss_cfg_now;
}

// the stores of a graph (the rows its SET_ROWS nodes write: K, V, indexer K, pooled K) and its attention nodes: every kind the qwen4exp
// builder can make an attention row with - FLASH_ATTN_EXT, SOFT_MAX (dense attention without flash attention), the fused QSA ops
// qwen4.qsa_pfattn and qwen4.qsa_dec, and qwen4.qsa_tok
static inline void llama_qsa_store_only_count(ggml_cgraph * gf, int64_t & stores, int64_t & attn) {
    stores = 0;
    attn   = 0;
    for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
        const ggml_tensor * t = ggml_graph_node(gf, i);
        if (t->op == GGML_OP_SET_ROWS) {
            // ggml_set_rows: src[0] the rows stored, src[1] their row indices, src[2] the destination
            stores += ggml_nrows(t->src[0]);
        } else if (t->op == GGML_OP_FLASH_ATTN_EXT || t->op == GGML_OP_SOFT_MAX || ggml_qwen4_is_qsa_pfattn(t) || ggml_qwen4_is_qsa_dec(t) ||
                   ggml_qwen4_is_qsa_tok(t)) {
            attn++;
        }
    }
}

struct llama_qsa_tok_routes {
    bool        mtp        = false;    // the role of the context
    std::string hit_kind   = "target"; // target, or draft_<type of the draft K> (draft_f16)
    bool        sched_only = false;    // the scheduler-only fixture arm of the context

    int64_t inspected  = 0;
    int64_t hit        = 0;
    int64_t miss_all   = 0;
    int64_t miss_u25   = 0;
    int64_t miss_other = 0;
    int64_t miss_id[LLAMA_QSA_TOK_R_N] = {};

    int64_t so_graphs = 0; // the mirror graphs computed (MTP draft without outputs, STORE_ONLY)
    int64_t so_stores = 0;
    int64_t so_attn   = 0;

    int64_t staged        = 0;
    int64_t failed        = 0;
    int64_t zero_output   = 0;
    int64_t zero_output_f = 0;

    // the staged ubatch that has not settled yet: none, a routed graph (miss, cfg_u, outputs) or a mirror graph (stores, attn)
    enum { STAGED_NONE, STAGED_ROUTED, STAGED_MIRROR } pending = STAGED_NONE;
    uint32_t p_miss    = 0;
    uint32_t p_cfg_u   = 0;
    bool     p_outputs = false;
    int64_t  p_stores  = 0;
    int64_t  p_attn    = 0;

    bool printed      = false; // the lines are printed once per context
    bool warn_dropped = false; // the log of the warning failed (printed as QWEN4_QSA_TOK_DROP ctx=<role> what=warn)

    // the ids of a class-U ubatch into ids (at most LLAMA_QSA_TOK_R_N, each once), their number returned (miss: llama_qsa_tok_miss
    // bits, cfg_u: the context's configuration reasons, UINT32_MAX: not computed, then no configuration id); u25: qwen4.qsa_tok or
    // qwen4.qsa_tok_body off
    static int ids_of(uint32_t miss, uint32_t cfg_u, bool sched_only, bool & u25, int (&ids)[LLAMA_QSA_TOK_R_N]) noexcept {
        int n = 0;
        u25 = false;
        if (miss == 0) {
            return n;
        }
        if (sched_only || (miss & LLAMA_QSA_TOK_MISS_SCHED_ONLY)) {
            ids[n++] = LLAMA_QSA_TOK_R_SCHED_ONLY;
            return n;
        }
        if ((miss & LLAMA_QSA_TOK_MISS_CONFIG) && cfg_u != UINT32_MAX) {
            for (int b = 0; b < LLAMA_QSA_TOK_CFG_BITS; ++b) {
                if (cfg_u & (1u << b)) {
                    ids[n++] = b;
                }
            }
        }
        u25 = (miss & (LLAMA_QSA_TOK_MISS_OFF | LLAMA_QSA_TOK_MISS_BODY_OFF)) != 0;
        if (miss & LLAMA_QSA_TOK_MISS_F16_RUNS) {
            ids[n++] = LLAMA_QSA_TOK_R_F16_RUNS;
        }
        if (miss & LLAMA_QSA_TOK_MISS_MULTI) {
            ids[n++] = LLAMA_QSA_TOK_R_MULTI_SEQ;
        }
        if (miss & LLAMA_QSA_TOK_MISS_SHAPE) {
            ids[n++] = LLAMA_QSA_TOK_R_SHAPE_GUARD;
        }
        return n;
    }

    // one computed ubatch of a routed graph; true on the first class-U ubatch of the process (the caller prints warn_line)
    bool count(uint32_t miss, uint32_t cfg_u) noexcept {
        inspected++;
        if (miss == 0) {
            hit++;
            return false;
        }
        bool u25 = false;
        int ids[LLAMA_QSA_TOK_R_N];
        const int n = ids_of(miss, cfg_u, sched_only, u25, ids);
        miss_all++;
        (u25 ? miss_u25 : miss_other)++;
        for (int i = 0; i < n; ++i) {
            miss_id[ids[i]]++;
        }
        static std::atomic<bool> warned { false };
        return !warned.exchange(true);
    }

    // the warning of a class-U ubatch (miss, cfg_u as count) into buf, without allocation:
    //   QWEN4_QSA_TOK_WARN ctx=<target|mtp> class U: <id>[,<id>...]
    void warn_line(uint32_t miss, uint32_t cfg_u, char * buf, size_t size) const noexcept {
        bool u25 = false;
        int ids[LLAMA_QSA_TOK_R_N];
        const int n = ids_of(miss, cfg_u, sched_only, u25, ids);
        int len = snprintf(buf, size, "QWEN4_QSA_TOK_WARN ctx=%s class U: ", mtp ? "mtp" : "target");
        const auto add = [&](const char * name, bool first) {
            if (len >= 0 && (size_t) len < size) {
                len += snprintf(buf + len, size - (size_t) len, "%s%s", first ? "" : ",", name);
            }
        };
        for (int i = 0; i < n; ++i) {
            add(LLAMA_QSA_TOK_REASON_NAMES[ids[i]], i == 0);
        }
        if (u25) {
            add("u25", n == 0);
        }
        if (n == 0 && !u25) {
            add("not_computed", true); // the configuration reasons of the context were not computed
        }
    }

    // one computed mirror graph with its stores and attention nodes (llama_qsa_store_only_count of the graph)
    void count_store_only(int64_t stores, int64_t attn) noexcept {
        so_graphs++;
        so_stores += stores;
        so_attn   += attn;
    }

    // the k-pool input of a routed graph set the inputs of a ubatch (outputs: the graph has outputs); a ubatch staged before that never
    // settled counts as failed
    void stage(uint32_t miss, uint32_t cfg_u, bool outputs) noexcept {
        drop();
        staged++;
        pending   = STAGED_ROUTED;
        p_miss    = miss;
        p_cfg_u   = cfg_u;
        p_outputs = outputs;
    }

    // the same for a mirror graph with its stores and attention nodes
    void stage_store_only(int64_t stores, int64_t attn) noexcept {
        drop();
        staged++;
        pending  = STAGED_MIRROR;
        p_stores = stores;
        p_attn   = attn;
    }

    // the graph of the staged ubatch was computed: it counts now; true when count asks for the warning (warn_line of p_miss, p_cfg_u)
    bool commit() noexcept {
        const auto kind = pending;
        pending = STAGED_NONE;
        if (kind == STAGED_MIRROR) {
            count_store_only(p_stores, p_attn);
        } else if (kind == STAGED_ROUTED) {
            if (mtp && !p_outputs) {
                zero_output++;
                zero_output_f += p_miss == 0 ? 1 : 0;
            } else {
                return count(p_miss, p_cfg_u);
            }
        }
        return false;
    }

    // the compute of the staged ubatch failed or was aborted (or it never settled): it counts as failed only
    void drop() noexcept {
        if (pending != STAGED_NONE) {
            failed++;
            pending = STAGED_NONE;
        }
    }

    // the line of how the staged ubatches settled
    std::string attempt_line() const {
        char buf[256];
        snprintf(buf, sizeof(buf), "QWEN4_QSA_TOK_ATTEMPT ctx=%s staged=%" PRId64 " computed=%" PRId64 " failed=%" PRId64
                " zero_output=%" PRId64 " zero_output_f=%" PRId64, mtp ? "mtp" : "target", staged,
                inspected + zero_output + so_graphs, failed, zero_output, zero_output_f);
        return buf;
    }

    std::vector<std::string> lines() const {
        const char * role = mtp ? "mtp" : "target";
        const auto line = [&](const char * what, const std::string & name, int64_t n) {
            char buf[256];
            snprintf(buf, sizeof(buf), "%s ctx=%s %s=%s count=%" PRId64 " inspected=%" PRId64, what, role,
                    std::string(what) == "QWEN4_QSA_TOK_HIT" ? "kind" : "reason", name.c_str(), n, inspected);
            return std::string(buf);
        };
        std::vector<std::string> res;
        res.push_back(line("QWEN4_QSA_TOK_HIT",  hit_kind, hit));
        res.push_back(line("QWEN4_QSA_TOK_MISS", "all",    miss_all));
        res.push_back(line("QWEN4_QSA_TOK_MISS", "u25",    miss_u25));
        res.push_back(line("QWEN4_QSA_TOK_MISS", "other",  miss_other));
        for (int id = 0; id < LLAMA_QSA_TOK_R_N; ++id) {
            res.push_back(line("QWEN4_QSA_TOK_MISS", LLAMA_QSA_TOK_REASON_NAMES[id], miss_id[id]));
        }
        if (mtp) {
            char buf[256];
            snprintf(buf, sizeof(buf), "QWEN4_QSA_STORE_ONLY ctx=mtp what=stores count=%" PRId64 " inspected=%" PRId64, so_stores, so_graphs);
            res.push_back(buf);
            snprintf(buf, sizeof(buf), "QWEN4_QSA_STORE_ONLY ctx=mtp what=attention_nodes count=%" PRId64 " inspected=%" PRId64, so_attn, so_graphs);
            res.push_back(buf);
        }
        return res;
    }
};
