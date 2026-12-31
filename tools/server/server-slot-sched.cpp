#include "server-slot-sched.h"

#include "common.h"
#include "llama.h"
#include "log.h"
#include "ggml-kperf.h"

#include <cinttypes>

#include <algorithm>

//
// server_prompt
//

server_prompt_reuse server_prompt::get_reuse(int32_t n_prefix, bool has_new_tokens, int32_t n_swa, llama_pos pos_min) const {
    server_prompt_reuse res;
    res.n_past   = n_prefix;
    res.pos_next = tokens.pos_next(n_prefix);

    // the first evaluated token attends to the positions > pos_eval - n_swa, so a SWA state
    // starting at pos_eval - n_swa + 1 is enough, while a state without SWA must end before pos_eval
    const llama_pos pos_eval = res.pos_next - (has_new_tokens ? 0 : 1);

    // a state or a checkpoint is useful when its pos_min is below this threshold
    const auto pos_min_thold = std::max(0, n_swa > 0 ? pos_eval - n_swa + 2 : pos_eval);

    if (pos_min < pos_min_thold) {
        return res;
    }

    // search for a context checkpoint
    const auto it = std::find_if(
        checkpoints.rbegin(),
        checkpoints.rend(),
        [&](const auto & ckpt) {
            const auto & cur = *ckpt;
            // guarantee that a checkpoint will result in at least one token being processed [TAG_PROMPT_LOGITS]
            SRV_TRC("checking checkpoint with [%d, %d] against %d...\n", cur.pos_min, cur.pos_max, pos_min_thold);
            // workaround for [TAG_CHECKPOINTS_FIX_POS_MIN]
            if (cur.pos_max > res.pos_next) {
                return false;
            }
            return cur.pos_min < pos_min_thold || cur.pos_min == 0;
        }
    );

    if (it == checkpoints.rend()) {
        res.n_past   = 0;
        res.pos_next = 0;
        return res;
    }

    const auto & cur = **it;

    res.pos_next = std::min(res.pos_next, std::max(cur.pos_min + 1, cur.pos_max));
    res.n_past   = std::min(tokens.size_up_to_pos(res.pos_next), (size_t) cur.n_tokens);
    res.ckpt     = *it;

    return res;
}

auto server_prompt::checkpoint_to_evict(const std::vector<bool> & kept, int64_t total, int32_t stride, int32_t tail, bool halving) const
        -> decltype(checkpoints)::const_iterator {
    GGML_ASSERT(kept.size() == checkpoints.size());
    auto oldest = checkpoints.end();
    size_t i = 0;
    for (auto it = checkpoints.begin(); it != checkpoints.end(); ++it, ++i) {
        if (kept[i]) {
            continue;
        }
        if (stride <= 0 || tail <= 0) {
            return it;
        }
        if (oldest == checkpoints.end()) {
            oldest = it;
        }
        // The fine region moves. Prefer a former fine point over an older coarse point.
        const int64_t pos = (*it)->n_tokens;
        if (pos % tail == 0 && !server_checkpoint_on_grid(pos, total, stride, tail, halving)) {
            return it;
        }
    }
    return oldest;
}

bool server_user_cut(const common_chat_msg_spans & spans, int32_t pos, int32_t min_step) {
    const int32_t pos_last = spans.last_user_message_pos();

    int32_t prev = -1;
    for (const auto & span : spans.spans) {
        if (span.role != COMMON_CHAT_ROLE_USER) {
            continue;
        }
        const int32_t cur = (int32_t) span.pos;
        if (cur > pos) {
            break;
        }
        // the difference, not prev + min_step: that overflows for a large min step (both positions are >= 0)
        const bool is_cut = cur == pos_last || prev < 0 || cur - prev > min_step;
        if (cur == pos) {
            return is_cut;
        }
        if (is_cut) {
            prev = cur;
        }
    }

    return false;
}

std::vector<bool> server_ckpt_kept(const std::vector<int64_t> & n_tokens, const std::vector<int64_t> & heads, int32_t n_max) {
    std::vector<bool> res(n_tokens.size(), false);
    if (n_tokens.empty()) {
        return res;
    }

    size_t n_keep = std::min<size_t>(std::max(1, n_max - 1), n_tokens.size() - 1);
    for (size_t i = 0; i < n_tokens.size() && n_keep > 0; ++i) {
        if (i == 0 || std::find(heads.begin(), heads.end(), n_tokens[i]) != heads.end()) {
            res[i] = true;
            n_keep--;
        }
    }

    return res;
}

//
// server_block_pool, server_state_mem
//

bool server_block_pool::get(size_t n, std::vector<block> & out) {
    std::vector<block> res;
    res.reserve(n);

    while (res.size() < n && !free.empty()) {
        res.push_back(std::move(free.back()));
        free.pop_back();
        n_reused++;
    }

    try {
        while (res.size() < n) {
            // not initialized: the state is written over it
            res.push_back(block(new uint8_t[block_size]));
            n_new++;
        }
    } catch (const std::bad_alloc &) {
        put(std::move(res));
        return false;
    }

    out = std::move(res);

    return true;
}

void server_block_pool::put(std::vector<block> && blocks) {
    for (auto & b : blocks) {
        if (b) {
            free.push_back(std::move(b));
        }
    }
    blocks.clear();
}

void server_block_pool::trim(size_t max_size) {
    while (!free.empty() && size_free() > max_size) {
        free.pop_back();
    }
}

server_state_mem & server_state_mem::operator=(server_state_mem && other) noexcept {
    if (this != &other) {
        release();

        n      = other.n;
        data   = std::move(other.data);
        blocks = std::move(other.blocks);
        ptrs   = std::move(other.ptrs);
        pool   = std::move(other.pool);

        other.n = 0;
        other.blocks.clear();
        other.ptrs.clear();
    }

    return *this;
}

void server_state_mem::release() {
    if (pool) {
        pool->put(std::move(blocks));
    }

    n = 0;
    data = common_state_data();
    blocks.clear();
    ptrs.clear();
    pool.reset();
}

bool server_state_mem::alloc(size_t size, server_block_pool_ptr pool_new) {
    release();

    try {
        if (pool_new) {
            const size_t bs = server_block_pool::block_size;
            if (!pool_new->get((size + bs - 1)/bs, blocks)) {
                return false;
            }
            for (const auto & b : blocks) {
                ptrs.push_back(b.get());
            }
            pool = std::move(pool_new);
        } else {
            data.resize(size);
        }
    } catch (const std::bad_alloc &) {
        release();
        return false;
    }

    n = size;

    return true;
}

size_t server_state_mem::save(llama_context * ctx, llama_seq_id seq_id, llama_state_seq_flags flags) {
    if (pool) {
        return llama_state_seq_get_data_blocks(ctx, ptrs.data(), server_block_pool::block_size, n, seq_id, flags);
    }

    return llama_state_seq_get_data_ext(ctx, data.data(), n, seq_id, flags);
}

size_t server_state_mem::load(llama_context * ctx, llama_seq_id seq_id, llama_state_seq_flags flags) const {
    if (pool) {
        return llama_state_seq_set_data_blocks(ctx, ptrs.data(), server_block_pool::block_size, n, seq_id, flags);
    }

    return llama_state_seq_set_data_ext(ctx, data.data(), n, seq_id, flags);
}

uint64_t server_state_mem::hash() const {
    if (!pool) {
        return common_state_hash(data.data(), n);
    }

    common_state_hasher hasher(n);
    for (size_t off = 0; off < n; off += server_block_pool::block_size) {
        hasher.add(ptrs[off/server_block_pool::block_size], std::min(server_block_pool::block_size, n - off));
    }

    return hasher.get();
}

//
// server_prompt_cache
//

size_t server_prompt_cache::size() const {
    size_t res = 0;

    for (const auto & state : states) {
        res += state.size();
    }

    return res;
}

size_t server_prompt_cache::n_tokens() const {
    size_t res = 0;

    for (const auto & state : states) {
        res += state.prompt.n_tokens();
    }

    return res;
}

bool server_prompt_cache::has(const server_tokens & tokens) const {
    for (const auto & state : states) {
        if (state.prompt.tokens.get_common_prefix(tokens) == tokens.size()) {
            return true;
        }
    }

    return false;
}

std::list<server_prompt_cache_state>::iterator server_prompt_cache::put_back(std::list<server_prompt_cache_state> & taken) {
    const auto it = taken.begin();

    auto pos = states.begin();
    while (pos != states.end() && pos->seq <= it->seq) {
        ++pos;
    }

    states.splice(pos, taken);

    return it;
}

void server_prompt_cache::demote(std::list<server_prompt_cache_state>::iterator it) {
    it->seq = 0;

    states.splice(states.begin(), states, it);
}

server_prompt_cache_state * server_prompt_cache::alloc(const server_prompt & prompt, size_t state_size_tgt, size_t state_size_dft, bool evict) {
    // first check if the current state is contained fully in the cache
    for (auto it = states.begin(); it != states.end(); ++it) {
        const int cur_lcp_len = it->prompt.tokens.get_common_prefix(prompt.tokens);

        if (cur_lcp_len == (int) prompt.tokens.size() && are_lora_equal(it->prompt.lora, prompt.lora)) {
            SRV_TRC("%s", " - prompt is already in the cache, skipping\n");
            return nullptr;
        }
    }

    // calculate checkpoints size to see if it will fit with the prompt
    size_t checkpoints_size = 0;
    for (const auto & ckpt : prompt.checkpoints) {
        checkpoints_size += ckpt->size();
    }

    const size_t state_size_new = state_size_tgt + state_size_dft + checkpoints_size;

    // skip over-limit entries to avoid disturbing the cache
    if (limit_size > 0 && state_size_new > limit_size) {
        SRV_WRN(" - prompt state size %.3f MiB exceeds cache size limit %.3f MiB, skipping\n",
                state_size_new / (1024.0 * 1024.0), limit_size / (1024.0 * 1024.0));
        return nullptr;
    }

    if (!evict && limit_size > 0 && size() + state_size_new > limit_size) {
        SRV_TRC(" - no room for the prompt state (%.3f MiB) without removing another one, skipping\n", state_size_new / (1024.0 * 1024.0));
        return nullptr;
    }

    // remove any cached prompts that are fully contained in the current prompt
    for (auto it = states.begin(); it != states.end();) {
        const int len = it->prompt.tokens.get_common_prefix(prompt.tokens);

        if (len == (int) it->prompt.tokens.size() && are_lora_equal(it->prompt.lora, prompt.lora)) {
            SRV_TRC(" - removing obsolete cached prompt with length %d\n", len);

            it = states.erase(it);
        } else {
            ++it;
        }
    }

    if (limit_size > 0) {
        // make room before allocating the new vectors to avoid breaching the limit
        while (!states.empty() && size() + state_size_new > limit_size) {
            SRV_WRN(" - making room for prompt cache entry, removing oldest entry (size = %.3f MiB)\n",
                    states.front().size() / (1024.0 * 1024.0));

            states.pop_front();
        }
    }

    server_state_mem state_data_tgt;
    server_state_mem state_data_dft;

    // check if we can allocate enough memory for the new state
    if (!state_data_tgt.alloc(state_size_tgt, block_pool) || !state_data_dft.alloc(state_size_dft, block_pool)) {
        SRV_ERR("%s", "failed to allocate memory for prompt cache state\n");

        limit_size = std::max<size_t>(1, 0.4*size());

        SRV_WRN(" - cache size limit reduced to %.3f MiB\n", limit_size / (1024.0 * 1024.0));

        update();

        return nullptr;
    }

    states.push_back({
        /*.prompt =*/ prompt.clone(),
        /*.data   =*/ {
            /*.main =*/ std::move(state_data_tgt),
            /*.drft =*/ std::move(state_data_dft),
            /*.spec =*/ {},
        },
    });

    states.back().seq = seq_next++;

    trim_pool();

    return &states.back();
}

bool server_prompt_memory_holds(const server_tokens & tokens, llama_context * ctx, int32_t id_slot) {
    llama_memory_t mem = llama_get_memory(ctx);
    if (mem == nullptr) {
        return true;
    }
    // per part: the min / max of a memory are not those of each part (the smaller max of the parts of a hybrid memory, the SWA cache
    // alone of an iSWA cache), llama_memory_seq_ends_at() looks at each part on its own
    if (tokens.empty()) {
        return llama_memory_seq_ends_at(mem, id_slot, -1);
    }
    // the last position of an mtmd chunk is not known here (M-RoPE): each part must hold a row, and all parts end at the same position
    // (each part gets the same rows; the recurrent part keeps the position of the last row, the others their largest one, which is the
    // same for the rows of a chunk); the max of the memory is that position or a part does not end there
    if (tokens[tokens.size() - 1] == LLAMA_TOKEN_NULL) {
        const llama_pos pos_end = llama_memory_seq_pos_max(mem, id_slot);
        return pos_end >= 0 && llama_memory_seq_ends_at(mem, id_slot, pos_end);
    }

    return llama_memory_seq_ends_at(mem, id_slot, tokens.pos_next() - 1);
}

std::string server_spec_other_draft(const common_params_speculative & sp) {
    for (const auto type : sp.types) {
        switch (type) {
            case COMMON_SPECULATIVE_TYPE_NONE:
            case COMMON_SPECULATIVE_TYPE_DRAFT_MTP:
            case COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE:
            case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K:
            case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V:
            case COMMON_SPECULATIVE_TYPE_NGRAM_MOD:
            case COMMON_SPECULATIVE_TYPE_NGRAM_CACHE:
                break;
            default:
                return common_speculative_type_to_str(type);
        }
    }
    const bool mtp = std::find(sp.types.begin(), sp.types.end(), COMMON_SPECULATIVE_TYPE_DRAFT_MTP) != sp.types.end();
    return sp.has_dft() && !mtp ? "a draft model" : "";
}

server_prompt_cache_state * server_prompt_cache::save(const server_prompt & prompt, llama_context * ctx_tgt, llama_context * ctx_dft, common_speculative * spec, int32_t id_slot, bool evict) {
    if (!server_prompt_memory_holds(prompt.tokens, ctx_tgt, id_slot) || (dft_mirror && ctx_dft && !server_prompt_memory_holds(prompt.tokens, ctx_dft, id_slot))) {
        SRV_WRN("slot %d: the memory does not hold the %d tokens of the prompt (target pos %d .. %d), it is not saved\n", id_slot, prompt.n_tokens(),
                llama_memory_seq_pos_min(llama_get_memory(ctx_tgt), id_slot), llama_memory_seq_pos_max(llama_get_memory(ctx_tgt), id_slot));
        return nullptr;
    }

    const size_t cur_size_tgt =           llama_state_seq_get_size_ext(ctx_tgt, id_slot, LLAMA_STATE_SEQ_FLAGS_NONE);
    const size_t cur_size_dft = ctx_dft ? llama_state_seq_get_size_ext(ctx_dft, id_slot, LLAMA_STATE_SEQ_FLAGS_NONE) : 0;

    // a context that refuses its state functions gives 0 bytes, also for an empty sequence a state has a header
    if (cur_size_tgt == 0 || (ctx_dft && cur_size_dft == 0)) {
        SRV_WRN("slot %d: a context gives no state (target %zu bytes, draft %zu bytes), the prompt is not saved\n", id_slot, cur_size_tgt, cur_size_dft);
        return nullptr;
    }

    SRV_TRC(" - saving prompt with length %d, total state size = %.3f MiB (draft: %.3f MiB)\n",
            (int) prompt.tokens.size(), (cur_size_tgt + cur_size_dft) / (1024.0 * 1024.0), cur_size_dft / (1024.0 * 1024.0));

    auto * cur = alloc(prompt, cur_size_tgt, cur_size_dft, evict);
    if (cur == nullptr) {
        return nullptr;
    }

    const size_t n_tgt =           cur->data.main.save(ctx_tgt, id_slot, LLAMA_STATE_SEQ_FLAGS_NONE | io_flags);
    const size_t n_dft = ctx_dft ? cur->data.drft.save(ctx_dft, id_slot, LLAMA_STATE_SEQ_FLAGS_NONE | io_flags) : 0;
    if (n_tgt != cur_size_tgt || n_dft != cur_size_dft) {
        SRV_ERR("slot %d: failed to save complete prompt state\n", id_slot);
        states.pop_back();
        return nullptr;
    }

    common_speculative_get_state(spec, id_slot, cur->data.spec);

    if (ggml_kperf_trace(GGML_KPERF_HOST_STATE_BOUNCE) || ggml_kperf_trace(GGML_KPERF_HOST_PCACHE_POOL)) {
        SRV_INF("HOST_PCACHE_HASH save n_tokens %d size %zu hash %016" PRIx64 " drft %zu %016" PRIx64 "\n", prompt.n_tokens(),
                cur->data.main.size(), cur->data.main.hash(), cur->data.drft.size(), cur->data.drft.hash());
    }

    cur->pos_min = llama_memory_seq_pos_min(llama_get_memory(ctx_tgt), id_slot);

    if (!evict) {
        demote(std::prev(states.end()));
    }

    return cur;
}

void server_prompt_cache::trim_pool() {
    if (block_pool && limit_size > 0) {
        // the last block of a state is not full
        size_t used = size();
        for (const auto & state : states) {
            used += state.data.main.size_alloc() - state.data.main.size();
            used += state.data.drft.size_alloc() - state.data.drft.size();
        }
        block_pool->trim(used < limit_size ? limit_size - used : 0);
    }
}

std::list<server_prompt_cache_state>::const_iterator server_prompt_cache::find_better(const server_prompt & prompt, const server_tokens & tokens_new, const std::vector<common_adapter_lora_info> & lora_new, int & lcp) const {
    // a prompt made with another lora config is cleared before the new one starts, so it counts as empty
    const bool is_empty = prompt.tokens.empty() || lora_should_clear_cache(prompt.lora, lora_new);

    lcp = is_empty ? 0 : prompt.tokens.get_common_prefix(tokens_new);

    float f_keep_best = is_empty ? -1.0f : float(lcp) / prompt.tokens.size(); // empty slot: any cache entry wins
    float f_sim_best  = float(lcp) / tokens_new.size();

    SRV_TRC(" - looking for better prompt, base f_keep = %.3f, f_sim = %.3f\n", f_keep_best, f_sim_best);

    auto it_best = states.cend();

    // find the most similar cached prompt, that would also preserve the most context
    for (auto it = states.cbegin(); it != states.cend(); ++it) {
        if (lora_should_clear_cache(it->prompt.lora, lora_new)) {
            SRV_TRC("   - prompt with length %7zu, skipping, other lora config\n", it->prompt.tokens.size());
            continue;
        }

        const int lcp_cur = it->prompt.tokens.get_common_prefix(tokens_new);

        const float f_keep_cur = float(lcp_cur) / it->prompt.tokens.size();
        const float f_sim_cur  = float(lcp_cur) / tokens_new.size();

        SRV_TRC("   - prompt with length %7zu, lcp = %7d, f_keep = %.3f, f_sim = %.3f\n", it->prompt.tokens.size(), lcp_cur, f_keep_cur, f_sim_cur);

        // don't trash large prompts
        if (f_keep_cur < 0.25f) {
            continue;
        }

        if (f_keep_best < f_keep_cur && f_sim_best < f_sim_cur) {
            f_keep_best = f_keep_cur;
            f_sim_best  = f_sim_cur;
            lcp         = lcp_cur;

            it_best = it;
        }
    }

    if (it_best != states.cend()) {
        SRV_TRC(" - found better prompt with f_keep = %.3f, f_sim = %.3f\n", f_keep_best, f_sim_best);
    }

    return it_best;
}

bool server_prompt_cache::has_better(const server_prompt & prompt, const server_tokens & tokens_new, const std::vector<common_adapter_lora_info> & lora_new) const {
    int lcp = 0;

    return find_better(prompt, tokens_new, lora_new, lcp) != states.cend();
}

bool server_prompt_cache::load(server_prompt & prompt, const server_tokens & tokens_new, const std::vector<common_adapter_lora_info> & lora_new, llama_context * ctx_tgt, llama_context * ctx_dft, common_speculative * spec, int32_t id_slot) {
    int lcp_best = 0;

    const auto it_found = find_better(prompt, tokens_new, lora_new, lcp_best);

    // an empty erase gives a mutable iterator to the same entry, its prompt is moved out below
    const auto it_best = states.erase(it_found, it_found);

    if (it_best != states.end()) {
        const int64_t t_start = ggml_time_us();

        const int    n_tokens = it_best->prompt.n_tokens();
        const size_t size     = it_best->data.size();

        if (!load_state(*it_best, false, prompt, ctx_tgt, ctx_dft, spec, id_slot)) {
            return false;
        }

        states.erase(it_best);

        // the whole cached prompt is a prefix of the new one
        if (lcp_best == n_tokens) {
            SRV_DBG("%s", "__TEST_TAG_PROMPT_CACHE_FULL_RESTORE__\n");
        }

        SRV_INF("loaded cached prompt into slot %d: %d tokens, common prefix %d, %.3f MiB, %.2f ms\n",
                id_slot, n_tokens, lcp_best, size / (1024.0 * 1024.0), (ggml_time_us() - t_start) / 1000.0);
    }

    return true;
}

bool server_prompt_cache::load_state(server_prompt_cache_state & state, bool keep, server_prompt & prompt, llama_context * ctx_tgt, llama_context * ctx_dft, common_speculative * spec, int32_t id_slot) {
    {
        const auto & data = state.data.main;

        const size_t size = data.size();
        const size_t n = size > 0 ? data.load(ctx_tgt, id_slot, io_flags) : 0;
        if (size == 0 || n != size) {
            SRV_ERR("failed to restore state with size %zu\n", size);

            return false;
        }
    }

    {
        const auto & data = state.data.drft;

        if (!data.empty()) {
            GGML_ASSERT(ctx_dft);

            const size_t size = data.size();
            const size_t n = data.load(ctx_dft, id_slot, io_flags);
            if (n != size) {
                SRV_WRN("failed to restore state with size %zu\n", size);

                return false;
            }
        }
    }

    if (!server_prompt_memory_holds(state.prompt.tokens, ctx_tgt, id_slot) || (dft_mirror && ctx_dft && !server_prompt_memory_holds(state.prompt.tokens, ctx_dft, id_slot))) {
        SRV_WRN("slot %d: the restored memory does not hold the %d tokens of the cached prompt (target pos %d .. %d), it is removed\n", id_slot,
                state.prompt.n_tokens(), llama_memory_seq_pos_min(llama_get_memory(ctx_tgt), id_slot), llama_memory_seq_pos_max(llama_get_memory(ctx_tgt), id_slot));
        llama_memory_seq_rm(llama_get_memory(ctx_tgt), id_slot, -1, -1);
        if (ctx_dft) {
            llama_memory_seq_rm(llama_get_memory(ctx_dft), id_slot, -1, -1);
        }

        return false;
    }

    // a state without the speculative state (or with another size) clears it, the slot does not keep the one of another prompt
    common_speculative_reset(spec, id_slot);
    common_speculative_set_state(spec, id_slot, state.data.spec);

    if (ggml_kperf_trace(GGML_KPERF_HOST_STATE_BOUNCE) || ggml_kperf_trace(GGML_KPERF_HOST_PCACHE_POOL)) {
        SRV_INF("HOST_PCACHE_HASH load n_tokens %d size %zu hash %016" PRIx64 " drft %zu %016" PRIx64 "\n", state.prompt.n_tokens(),
                state.data.main.size(), state.data.main.hash(), state.data.drft.size(), state.data.drft.hash());
    }

    SRV_DBG("%s", "__TEST_TAG_PROMPT_CACHE_RESTORE__\n");

    if (keep) {
        prompt = state.prompt.clone();
    } else {
        prompt = std::move(state.prompt);
    }

    return true;
}

void server_prompt_cache::update() {
    if (limit_size > 0) {
        while (!states.empty() && size() > limit_size) {
            SRV_WRN(" - cache size limit reached, removing oldest entry (size = %.3f MiB)\n", states.front().size() / (1024.0 * 1024.0));

            states.pop_front();
        }
    }

    // average size per token
    const float size_per_token = std::max<float>(1.0f, float(size()) / (std::max<size_t>(1, n_tokens())));

    // dynamically increase the token limit if it can fit in the memory limit
    const size_t limit_tokens_cur = limit_size > 0 ? std::max<size_t>(limit_tokens, limit_size/size_per_token) : limit_tokens;

    if (limit_tokens > 0) {
        while (!states.empty() && n_tokens() > limit_tokens_cur) {
            SRV_WRN(" - cache token limit (%zu, est: %zu) reached, removing oldest entry (size = %.3f MiB)\n",
                    limit_tokens, limit_tokens_cur, states.front().size() / (1024.0 * 1024.0));

            states.pop_front();
        }
    }

    trim_pool();

    SRV_TRC(" - cache state: %zu prompts, %.3f MiB (limits: %.3f MiB, %zu tokens, %zu est)\n",
            states.size(), size() / (1024.0 * 1024.0), limit_size / (1024.0 * 1024.0), limit_tokens, limit_tokens_cur);
    if (block_pool) {
        SRV_TRC(" - free blocks: %.3f MiB, blocks reused %zu, new %zu\n",
                block_pool->size_free() / (1024.0 * 1024.0), block_pool->n_reused, block_pool->n_new);
    }

    for (const auto & state : states) {
        SRV_TRC("   - prompt %p: %7d tokens, checkpoints: %2zu, %9.3f MiB\n",
                (const void *)&state, state.prompt.n_tokens(), state.prompt.checkpoints.size(), state.size() / (1024.0 * 1024.0));
    }
}

//
// server_slot_sched
//

static std::vector<const server_slot_info *> get_free_slot_infos(const std::vector<server_slot_info> & slots, size_t n_slots_needed, int exclude_id_slot) {
    std::vector<const server_slot_info *> free_slots;
    for (const auto & slot : slots) {
        if (!slot.is_processing && slot.id != exclude_id_slot) {
            free_slots.push_back(&slot);
        }
    }

    std::stable_sort(free_slots.begin(), free_slots.end(), [](const server_slot_info * a, const server_slot_info * b) {
        if ((a->prompt->n_tokens() == 0) != (b->prompt->n_tokens() == 0)) {
            return a->prompt->n_tokens() == 0;
        }
        return a->t_last_used < b->t_last_used;
    });

    free_slots.resize(std::min(free_slots.size(), n_slots_needed));

    return free_slots;
}

std::vector<int> server_slot_sched::get_free_slots(const std::vector<server_slot_info> & slots, size_t n_slots_needed, int exclude_id_slot) const {
    std::vector<int> res;
    for (const auto * slot : get_free_slot_infos(slots, n_slots_needed, exclude_id_slot)) {
        res.push_back(slot->id);
    }

    return res;
}

server_slot_plan server_slot_sched::select(const std::vector<server_slot_info> & slots, const server_task & task, const std::vector<common_adapter_lora_info> & lora, const server_prompt_cache * prompt_cache) const {
    const server_slot_info * ret = nullptr;

    bool update_cache = false;

    // if a specific slot is requested, use it (still goes through cache update logic below)
    if (task.id_slot != -1 && !slots.empty()) {
        // note: allow id_slot to be out of bounds (wrap around)
        const int id_slot = task.id_slot % slots.size();

        for (const auto & slot : slots) {
            if (slot.id == id_slot) {
                ret = &slot;
                break;
            }
        }

        if (ret) {
            // a busy slot is returned untouched, the caller defers the task
            if (ret->is_processing) {
                return { ret->id, false };
            }

            SLT_INF(*ret, "selected slot by id (%d)\n", task.id_slot);
        }
    }

    // find the slot that has at least n% prompt similarity
    if (slot_prompt_similarity != 0.0f) {
        float f_sim_best = 0;

        for (const auto & slot : slots) {
            if (task.id_slot != -1 && slot.id != task.id_slot) {
                continue;
            }

            // skip the slot if it is not available
            if (slot.is_processing) {
                SLT_TRC(slot, " - skipping, is_processing = %d\n", slot.is_processing);
                continue;
            }

            const auto & tokens = slot.prompt->tokens;

            // skip the slot if it does not contains cached tokens
            if (tokens.empty()) {
                SLT_TRC(slot, "%s", " - skipping, slot is empty\n");
                continue;
            }

            // the task would clear this slot, its state cannot be reused with another lora config
            if (lora_should_clear_cache(slot.prompt->lora, lora)) {
                SLT_TRC(slot, "%s", " - skipping, other lora config\n");
                continue;
            }

            // fraction of the Longest Common Prefix length with respect to the input prompt length
            const size_t lcp_len = tokens.get_common_prefix(task.tokens);
            const float f_sim_cur = float(lcp_len) / task.tokens.size();

            SLT_TRC(slot, " - checking sim = %.3f (%zu/%zu) > %.3f\n", f_sim_cur, lcp_len, task.tokens.size(), slot_prompt_similarity);

            // select the current slot if the criteria match
            if (f_sim_cur > f_sim_best && f_sim_cur > slot_prompt_similarity) {
                f_sim_best = f_sim_cur;

                ret = &slot;
            }
        }

        if (ret != nullptr) {
            // empty slot: nothing to keep, avoid 0/0
            const float f_keep = ret->prompt->tokens.size() > 0 ?
                (f_sim_best*task.tokens.size()) / ret->prompt->tokens.size() : 0.0f;

            if (task.id_slot == -1) {
                SLT_INF(*ret, "selected slot by LCP similarity, f_sim_best = %.3f (> %.3f thold), f_keep = %.3f\n",
                        f_sim_best, slot_prompt_similarity, f_keep);
            }

            // if we are about to lose a large portion of the existing context - save it in the prompt cache
            if (f_keep < 0.5f) {
                update_cache = true;
            }
        }
    }

    // find an empty slot, or the one that has been least recently used
    if (ret == nullptr) {
        const auto free_slots = get_free_slot_infos(slots, 1, -1);

        if (!free_slots.empty()) {
            ret = free_slots[0];

            SLT_INF(*ret, "selected slot by LRU, n_tokens = %d, t_last = %" PRId64 "\n", ret->prompt->n_tokens(), ret->t_last_used);

            update_cache = true;
        }
    }

    if (ret == nullptr) {
        return {};
    }

    // cache prompts only for the tasks that reuse them
    if (prompt_cache == nullptr || task.is_stateless()) {
        return { ret->id, false };
    }

    // the checks above only tell if the outgoing state is worth saving
    // the cache can still hold a better start for this task, so ask it
    update_cache = update_cache || prompt_cache->has_better(*ret->prompt, task.tokens, lora);

    return { ret->id, update_cache };
}
