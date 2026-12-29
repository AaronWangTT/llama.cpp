#pragma once

#include "llama-batch.h"
#include "llama-cparams.h"
#include "llama-kv-cells.h"
#include "llama-qsa-tok-reserve.h"

#include "ggml-qwen4-prefill.h"

// Reserve two full pieces even when the second piece is shorter.
static inline bool llama_sched_piece_supported(const llama_cparams & p, uint32_t piece) {
    return piece == 1024 && p.n_batch == 2*piece && p.n_ubatch == p.n_batch && p.n_ctx_seq >= p.n_batch &&
           p.n_seq_max > 0 && p.n_rs_seq < piece - 1 && p.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT &&
           p.sched_invariant && p.ubatch_one_seq && p.kv_unified && p.qwen4_cfg_u == 0 && !p.qwen4_sched_only &&
           p.causal_attn && p.flash_attn && p.offload_kqv && !p.cb_eval && !p.pipeline_parallel &&
           p.embeddings_nextn && p.embeddings_nextn_dev && !p.embeddings_nextn_masked && !p.embeddings &&
           !p.training && !p.optimizer_graph && !p.moe_random_routing && !p.moe_cache_size;
}

// A cell shared by two sequences still counts as one used cell. Also reject duplicate positions and gaps.
static inline bool llama_sched_short_prefix(const llama_kv_cells & cells, llama_seq_id owner, uint32_t prefix) {
    if (cells.get_used() != prefix || cells.seq_n_cells(owner) != prefix) {
        return false;
    }
    uint32_t next = 0;
    for (const auto & entry : cells.seq_pos_get(owner)) {
        if (entry.first != (int64_t) next++ || cells.seq_count(entry.second) != 1) {
            return false;
        }
    }
    return true;
}

// Keep rollback rows together, start at a pool boundary and use unscored attention throughout.
static inline bool llama_sched_short_pair(uint32_t piece, uint32_t n, uint32_t rollback, uint32_t prefix,
        uint32_t pool, uint32_t top, uint32_t kv_first, uint32_t kv_both, int64_t gf_max) {
    return ggml_qwen4_short_pair(piece, n) && n - piece > 1ull + rollback &&
           pool && piece % pool == 0 && top % pool == 0 && prefix % pool == 0 && (uint64_t) prefix + n <= top &&
           kv_first <= gf_max && kv_both <= gf_max;
}

// Keep both pieces on the same attention path. The score path also needs the query order mark.
static inline bool llama_sched_piece_same_route(uint32_t piece, uint32_t prefix, uint32_t pool, uint32_t top,
        uint32_t kv_first, uint32_t kv_both, int64_t gf_max) {
    if (!piece || !pool || !top || top % pool || (kv_first <= gf_max) != (kv_both <= gf_max) || prefix + 2ull*piece > INT32_MAX) {
        return false;
    }
    const uint32_t n_top = top / pool;
    const uint32_t first = (prefix + piece) / pool;
    const uint32_t both  = (prefix + 2*piece) / pool;
    if (both <= n_top) {
        return true;
    }
    const bool merged = llama_qsa_sel_topk_shape(2*piece, llama_kpool_pad(both), n_top);
    return first > n_top && llama_qsa_sel_topk_shape(piece, llama_kpool_pad(first), n_top) == merged &&
           llama_qsa_sel_topk_shape(piece, llama_kpool_pad(both), n_top) == merged;
}

// The allocator has resolved implicit positions. A pair belongs to one sequence, not necessarily slot zero.
static inline bool llama_sched_piece_prompt(const std::vector<llama_batch_ext::token> & tokens, const llama_batch & batch,
        uint32_t piece, uint32_t n_outputs, uint32_t n_seq_max, bool allow_short = false) {
    if (!piece || (tokens.size() != 2ull*piece && !(allow_short && ggml_qwen4_short_pair(piece, tokens.size()))) ||
            batch.n_tokens != (int64_t) tokens.size() || n_outputs > 1 ||
            !batch.token || batch.embd || !batch.pos || !batch.n_seq_id || !batch.seq_id || !batch.logits ||
            batch.n_seq_id[0] != 1 || !batch.seq_id[0] || batch.pos[0] < 0) {
        return false;
    }
    const llama_seq_id owner = batch.seq_id[0][0];
    if (owner < 0 || (uint32_t) owner >= n_seq_max) {
        return false;
    }
    for (int32_t i = 0; i < batch.n_tokens; ++i) {
        const auto & t = tokens[i];
        if (batch.n_seq_id[i] != 1 || !batch.seq_id[i] || batch.seq_id[i][0] != owner || batch.pos[i] != (int64_t) batch.pos[0] + i ||
                t.id == LLAMA_TOKEN_NULL || t.has_embd || t.has_state || t.embd_row >= 0 || t.state_row >= 0 ||
                t.decision_order != 0 || t.decision_group != 0 || t.output != (n_outputs == 1 && i == batch.n_tokens - 1) ||
                t.output != (batch.logits[i] != 0)) {
            return false;
        }
    }
    return true;
}
