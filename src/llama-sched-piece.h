#pragma once

#include "llama-batch.h"
#include "llama-cparams.h"

// The only tested pair is 1024 + 1024. The configured piece, not this limit, determines the split.
static inline bool llama_sched_piece_supported(const llama_cparams & p, uint32_t piece) {
    return piece == 1024 && p.n_batch == 2*piece && p.n_ubatch == p.n_batch && p.n_ctx_seq >= p.n_batch &&
           p.n_seq_max == 1 && p.n_rs_seq < piece - 1 && p.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT &&
           p.sched_invariant && p.ubatch_one_seq && p.kv_unified && p.qwen4_cfg_u == 0 && !p.qwen4_sched_only &&
           p.causal_attn && p.flash_attn && p.offload_kqv && !p.cb_eval && !p.pipeline_parallel &&
           p.embeddings_nextn && p.embeddings_nextn_dev && !p.embeddings_nextn_masked && !p.embeddings &&
           !p.training && !p.optimizer_graph && !p.moe_random_routing && !p.moe_cache_size;
}

// Only pair ROWS_ONLY graphs. Even with the same selector, a wider SCORED graph can change the selected pools.
static inline bool llama_sched_piece_same_route(uint32_t piece, uint32_t prefix, uint32_t pool, uint32_t top,
        uint32_t kv_first, uint32_t kv_both, int64_t gf_max) {
    return pool && top && top % pool == 0 && (prefix + 2ull*piece) / pool <= top / pool &&
           (kv_first <= gf_max) == (kv_both <= gf_max);
}

// The caller has already validated the sequence owners and resolved implicit positions.
static inline bool llama_sched_piece_prompt(const std::vector<llama_batch_ext::token> & tokens, const llama_batch & batch,
        uint32_t piece, uint32_t n_outputs, uint32_t prefix) {
    if (!piece || tokens.size() != 2ull*piece || batch.n_tokens != (int64_t) tokens.size() || n_outputs ||
            !batch.token || batch.embd || !batch.pos || !batch.n_seq_id || !batch.seq_id) {
        return false;
    }
    for (int32_t i = 0; i < batch.n_tokens; ++i) {
        const auto & t = tokens[i];
        if (batch.n_seq_id[i] != 1 || !batch.seq_id[i] || batch.seq_id[i][0] != 0 || batch.pos[i] != (int64_t) prefix + i ||
                t.id == LLAMA_TOKEN_NULL || t.has_embd || t.has_state || t.embd_row >= 0 || t.state_row >= 0 ||
                t.decision_order != 0 || t.decision_group != 0 || t.output) {
            return false;
        }
    }
    return true;
}
