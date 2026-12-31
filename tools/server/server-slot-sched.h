#pragma once

#include "server-common.h"
#include "server-task.h"

#include "speculative.h"

#include <algorithm>
#include <list>
#include <memory>
#include <vector>

// which prompt goes to which slot: slot prompt state, prompt cache and slot selection

// what a cached prompt can give to a new prompt
struct server_prompt_reuse {
    int32_t   n_past   = 0; // tokens to keep
    llama_pos pos_next = 0;

    // restore this checkpoint first, nullptr when the live state is used as it is
    std::shared_ptr<const common_prompt_checkpoint> ckpt;
};

struct server_prompt {
    server_tokens tokens;

    // a checkpoint does not change after it is created, so the prompt cache shares it with the slot instead of a copy
    std::list<std::shared_ptr<const common_prompt_checkpoint>> checkpoints;

    // the lora config that the tokens were processed with, it follows the state to the prompt cache and back
    // TODO: slot files do not store it
    std::vector<common_adapter_lora_info> lora;

    // the request that used this state last: length of its prompt and its prompt_cache_key (see --slot-select-reuse)
    int32_t     n_tokens_task = 0;
    std::string cache_key;

    void clear() {
        tokens.clear();
        checkpoints.clear();
        n_tokens_task = 0;
        cache_key.clear();
    }

    int n_tokens() const {
        return tokens.size();
    }

    server_prompt clone() const {
        return server_prompt {
            tokens.clone(),
            checkpoints,
            lora,
            n_tokens_task,
            cache_key,
        };
    }

    // n_prefix: tokens shared with the new prompt, must be > 0
    // has_new_tokens: the new prompt is longer than n_prefix
    // n_swa: 0 if a state must end right before the next token (no SWA, or recurrent)
    // pos_min: min position of the live state
    // n_past == 0 without a checkpoint means that nothing can be reused
    server_prompt_reuse get_reuse(int32_t n_prefix, bool has_new_tokens, int32_t n_swa, llama_pos pos_min) const;

    // Select one existing, unprotected state. Retention never inserts prompt cuts.
    decltype(checkpoints)::const_iterator checkpoint_to_evict(const std::vector<bool> & kept, int64_t total, int32_t stride, int32_t tail, bool halving) const;
};

// --checkpoint-keep-system: the context checkpoints (n_tokens, in list order) that stay when the list is full: the first one and the ones
// at the positions of heads (--checkpoint-system-end), at most max(1, n_max - 1) of them and never all, so one can always be erased
std::vector<bool> server_ckpt_kept(const std::vector<int64_t> & n_tokens, const std::vector<int64_t> & heads, int32_t n_max);

// --sched-invariant: the prompt breaks at the user message that starts at pos: the first and the last user message, and a user message
// more than min_step tokens after the previous user message where the prompt breaks. A function of the message spans only: the
// checkpoints that a slot keeps (another conversation, a restored state) do not move the breaks.
bool server_user_cut(const common_chat_msg_spans & spans, int32_t pos, int32_t min_step);

// Absolute text positions. A restore or a batch boundary does not move the grid.
inline bool server_checkpoint_on_grid(int64_t pos, int64_t total, int32_t stride, int32_t tail, bool halving) {
    if (stride <= 0 || pos <= 0 || pos > total) {
        return false;
    }
    if (halving && tail > 0) {
        // N:T keeps all complete intervals. Take each smaller step at most once, from left to right.
        int64_t cut = total - total % stride;
        if (pos <= cut) {
            return pos % stride == 0;
        }
        for (int32_t step = stride / 2; step >= tail; step /= 2) {
            if (total - cut >= step) {
                cut += step;
                if (pos <= cut) {
                    return pos == cut;
                }
            }
        }
        return false;
    }
    if (tail > 0) {
        // N,T starts the finer grid at the last complete pair of tail intervals.
        const int64_t pair = 2LL * tail;
        if (pos >= total - total % pair - pair) {
            return pos % tail == 0;
        }
    }
    return pos % stride == 0;
}

// A custom offset can exceed the batch size. Only the default offsets are capped.
inline bool server_checkpoint_cut(int32_t remaining, int32_t piece, int32_t n_batch, const std::vector<int32_t> & offsets) {
    if (remaining <= 0) {
        return false; // offset 0 is saved after the last call, not before it
    }
    if (offsets.empty()) {
        return remaining == std::min<int64_t>(n_batch, int64_t(piece) + 4) || remaining == std::min(n_batch, 4);
    }
    return std::find(offsets.begin(), offsets.end(), remaining) != offsets.end();
}

// --sched-invariant: the number of tokens of the decode call at off. The batch holds the generated tokens of all slots first, then
// the prompt runs of the slots (T has id_slot and is_prompt). A call takes all generated tokens, as the verify rows of a step are read
// from one call, or the prompt run of one slot. A prompt run longer than n_ubatch whose last piece is shorter than n_keep_tail stops
// before that piece: a split that keeps the last n_keep_tail tokens of a sequence in one ubatch would move the boundary of the last
// two pieces.
template <typename T>
int32_t server_sched_call_size(const std::vector<T> & tokens, int32_t off, int32_t n_ubatch, int32_t n_keep_tail) {
    const int32_t n_tokens = (int32_t) tokens.size();

    int32_t n = 1;
    if (!tokens[off].is_prompt) {
        while (off + n < n_tokens && !tokens[off + n].is_prompt) {
            n++;
        }
        return n;
    }

    while (off + n < n_tokens && tokens[off + n].is_prompt && tokens[off + n].id_slot == tokens[off].id_slot) {
        n++;
    }

    const int32_t n_last = n % n_ubatch;
    if (n > n_ubatch && n_last > 0 && n_last < n_keep_tail) {
        n -= n_last;
    }

    return n;
}

// host.pcache_pool: the memory of the prompt cache in blocks; the blocks of a state that leaves the cache wait for the next state
struct server_block_pool {
    static constexpr size_t block_size = 8u*1024*1024;

    using block = std::unique_ptr<uint8_t[]>;

    // n blocks, free ones first; false when the memory for a new one cannot be allocated (out keeps what it had)
    bool get(size_t n, std::vector<block> & out);

    void put(std::vector<block> && blocks);

    // free blocks until the free ones take at most max_size bytes
    void trim(size_t max_size);

    void clear() { free.clear(); }

    size_t size_free() const { return free.size()*block_size; }

    // blocks taken from the free ones and new ones, for the trace
    size_t n_reused = 0;
    size_t n_new    = 0;

private:
    std::vector<block> free;
};

using server_block_pool_ptr = std::shared_ptr<server_block_pool>;

// the memory of one state in the prompt cache: one buffer, or blocks of a block pool
struct server_state_mem {
    server_state_mem() = default;
    ~server_state_mem() { release(); }

    server_state_mem(server_state_mem && other) noexcept { *this = std::move(other); }
    server_state_mem & operator=(server_state_mem && other) noexcept;

    server_state_mem(const server_state_mem &) = delete;
    server_state_mem & operator=(const server_state_mem &) = delete;

    // memory for n bytes, from the pool if it is not nullptr; false when it cannot be allocated
    bool alloc(size_t n, server_block_pool_ptr pool);

    size_t size() const { return n; }
    bool  empty() const { return n == 0; }

    // the memory it holds: whole blocks with a pool
    size_t size_alloc() const { return pool ? blocks.size()*server_block_pool::block_size : n; }

    // llama_state_seq_get_data_ext / set_data_ext or the block variants, the result is theirs
    size_t save(llama_context * ctx, llama_seq_id seq_id, llama_state_seq_flags flags);
    size_t load(llama_context * ctx, llama_seq_id seq_id, llama_state_seq_flags flags) const;

    // a hash of the bytes, the same for the same bytes in one buffer or in blocks (for the trace)
    uint64_t hash() const;

private:
    void release();

    size_t n = 0;

    common_state_data data; // without a pool

    std::vector<server_block_pool::block> blocks;
    std::vector<uint8_t *> ptrs;
    server_block_pool_ptr pool;
};

struct server_prompt_data {
    server_state_mem main;
    server_state_mem drft;

    // state of the speculative decoding of the sequence (common_speculative_get_state)
    std::vector<uint8_t> spec;

    size_t size() const {
        return main.size() + drft.size() + spec.size();
    }
};

struct server_prompt_cache_state {
    server_prompt prompt;
    server_prompt_data data;

    // llama_memory_seq_pos_min() of the saved state, tells if a prefix of it needs a context checkpoint
    llama_pos pos_min = -1;

    // number of the save, keeps the order of the list when a prompt leaves it for a moment; 0 = goes first
    uint64_t seq = 0;

    size_t size() const {
        size_t res = data.size();

        for (const auto & ckpt : prompt.checkpoints) {
            res += ckpt->size();
        }

        return res;
    }
};

// true if the memory of the sequence id_slot of ctx ends where the tokens end, in each of its parts (llama_memory_seq_ends_at), and holds
// nothing in any part when there are no tokens: a failed decode can remove rows of a slot that keeps its tokens. Tokens that end with an
// mtmd chunk need a row in each part, all parts ending at the same position (with M-RoPE the last position of a chunk is not
// pos_next() - 1)
bool server_prompt_memory_holds(const server_tokens & tokens, llama_context * ctx, int32_t id_slot);

// the draft of another type than the MTP draft with a draft context of its own (its state in a slot file), empty if none; the MTP draft
// and the n-gram drafts (no draft context) are not listed. Only the MTP draft mirrors every target row in its draft memory (EAGLE3
// defers its last row, a draft model processes the prompt when it drafts)
std::string server_spec_other_draft(const common_params_speculative & sp);

struct server_prompt_cache {
    // block_pool: the memory of the states (host.pcache_pool), nullptr: one buffer per state
    // io_flags: added to the flags of the state copies (LLAMA_STATE_SEQ_FLAGS_STAGED for host.state_bounce)
    server_prompt_cache(int32_t limit_size_mib, size_t limit_tokens, server_block_pool_ptr block_pool = nullptr, llama_state_seq_flags io_flags = 0) {
        this->limit_size   = 1024ull*1024ull*(limit_size_mib < 0 ? 0 : limit_size_mib);
        this->limit_tokens = limit_tokens;
        this->block_pool   = std::move(block_pool);
        this->io_flags     = io_flags;
    }

    server_block_pool_ptr block_pool;

    llama_state_seq_flags io_flags = 0;

    // the draft memory holds the rows of the target memory (--sched-invariant with the MTP draft): a state is saved and loaded only if both
    // hold its tokens
    bool dft_mirror = false;

    std::list<server_prompt_cache_state> states;

    // in bytes, 0 = no limit
    size_t limit_size = 0;

    // in tokens, 0 = no limit
    size_t limit_tokens = 0;

    size_t size() const;

    uint64_t seq_next = 1;

    size_t n_tokens() const;

    // true if a cached prompt starts with these tokens
    bool has(const server_tokens & tokens) const;

    // put a prompt that was taken out of the list back at its place
    std::list<server_prompt_cache_state>::iterator put_back(std::list<server_prompt_cache_state> & taken);

    // make a cached prompt the first one to go when room is needed
    void demote(std::list<server_prompt_cache_state>::iterator it);

    // evict = false: the new prompt must not cost another one its place, nullptr when there is no room for it
    server_prompt_cache_state * alloc(const server_prompt & prompt, size_t state_size_main, size_t state_size_drft, bool evict = true);

    // save the state of the slot `id_slot` with its prompt, nullptr if it is not saved (also when the memory does not hold the tokens, or
    // a context gives no state)
    server_prompt_cache_state * save(const server_prompt & prompt, llama_context * ctx_tgt, llama_context * ctx_dft, common_speculative * spec, int32_t id_slot, bool evict = true);

    // the cached state that is a better starting point than `prompt` for `tokens_new`, states.end() if none
    // lcp: the common prefix of that state with `tokens_new`
    // lora_new: the lora config of the new prompt, the states made with another config are skipped
    std::list<server_prompt_cache_state>::const_iterator find_better(const server_prompt & prompt, const server_tokens & tokens_new, const std::vector<common_adapter_lora_info> & lora_new, int & lcp) const;

    bool has_better(const server_prompt & prompt, const server_tokens & tokens_new, const std::vector<common_adapter_lora_info> & lora_new) const;

    // restore the result of find_better into the slot `id_slot`
    bool load(server_prompt & prompt, const server_tokens & tokens_new, const std::vector<common_adapter_lora_info> & lora_new, llama_context * ctx_tgt, llama_context * ctx_dft, common_speculative * spec, int32_t id_slot);

    // restore a cached prompt into a slot; with keep the slot gets a copy, otherwise the caller removes the entry
    // the entry is complete after a failed restore; a restored memory that does not hold the tokens of the entry fails, the sequence is
    // removed
    bool load_state(server_prompt_cache_state & state, bool keep, server_prompt & prompt, llama_context * ctx_tgt, llama_context * ctx_dft, common_speculative * spec, int32_t id_slot);

    void update();

    // the free blocks of the pool and the memory of the states (whole blocks) together stay within limit_size
    void trim_pool();
};

// what the scheduler needs to know about a slot
struct server_slot_info {
    int id = -1;
    const server_task * task = nullptr; // only for logging

    bool is_processing = false;
    int64_t t_last_used = -1;

    const server_prompt * prompt = nullptr;
};

struct server_slot_plan {
    // -1 if no slot is available; a busy slot if the task asks for it by id, the caller defers the task
    int id_slot = -1;

    // save the slot state to the prompt cache, then load the best match for the task
    bool update_cache = false;
};

// decides only, the caller applies the plan
struct server_slot_sched {
    float slot_prompt_similarity = 0.0f;

    // idle slots that lose the least by being reused: empty slots first, then the least recently used ones
    std::vector<int> get_free_slots(const std::vector<server_slot_info> & slots, size_t n_slots_needed, int exclude_id_slot) const;

    // lora: the lora config of the task
    // prompt_cache: nullptr if disabled
    server_slot_plan select(const std::vector<server_slot_info> & slots, const server_task & task, const std::vector<common_adapter_lora_info> & lora, const server_prompt_cache * prompt_cache) const;
};
