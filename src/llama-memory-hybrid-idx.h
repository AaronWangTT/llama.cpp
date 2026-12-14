#pragma once

#include "llama-memory-hybrid.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

// qwen4.qsa_kcompact host records: which idx cache row each slot of the compact pooled-key tables holds.
// A slot is (sequence, pool of the sequence). The slots come in pages of n_page_slot: page pi/n_page_slot of a sequence maps
// to a page of the tables, taken from a free list when the sequence first scores a pool in it and given back when the
// sequence has fewer pools (fit). The sequences of a unified cache share its cells, so the tables need pages for the pools
// the cells can hold plus one partial page per sequence, not n_seq_max full regions. With n_page_slot a multiple of 4,
// slot % 4 == pool % 4 and the 4 pools of a group stay in one page, as with one region per sequence.
// A slot is valid while its row has not been written since the copy: every graph write of a row bumps the row's stamp,
// every write outside a graph invalidates all. A slot is keyed by its row, so a page that changes owner needs no reset.
struct llama_kpool_cmp_state {
    uint32_t n_slot_seq  = 0; // kv_size/kpool, pools per sequence at most
    uint32_t n_region    = 0; // n_seq_max
    uint32_t n_page_slot = 0; // slots per page, a multiple of 4
    uint32_t n_page_seq  = 0; // pages per sequence at most

    std::vector<int32_t>  rec_cell;   // [n_slot] global cell copied last, -1 none
    std::vector<uint32_t> rec_stamp;  // [n_slot] cell_stamp[rec_cell] at that copy
    std::vector<uint32_t> cell_stamp; // [kv_size*n_stream] step of the last graph write of the row

    std::vector<int32_t>  page_of;    // [n_region*n_page_seq] table page of (sequence, page of the sequence), -1 none
    std::vector<uint32_t> n_page_own; // [n_region] pages of the sequence below which page_of may be set
    std::vector<int32_t>  page_free;  // free table pages, the next one at the back

    uint32_t step      = 0;
    uint32_t n_refresh = 0;     // copies planned in this step
    bool     inflight  = false; // copies planned, the ubatch is not done yet

    // n_page 0: one full region per sequence (n_region*n_page_seq pages)
    void init(uint32_t n_slot_seq, uint32_t n_region, size_t n_cells, uint32_t n_page_slot = 256, uint32_t n_page = 0) {
        GGML_ASSERT(n_page_slot > 0 && n_page_slot % 4 == 0);
        this->n_slot_seq  = n_slot_seq;
        this->n_region    = n_region;
        this->n_page_slot = n_page_slot;
        this->n_page_seq  = (n_slot_seq + n_page_slot - 1) / n_page_slot;
        const size_t n_page_max = (size_t) n_region*n_page_seq;
        if (n_page == 0 || n_page > n_page_max) {
            n_page = (uint32_t) n_page_max;
        }
        rec_cell.assign((size_t) n_page*n_page_slot, -1);
        rec_stamp.assign((size_t) n_page*n_page_slot, 0);
        cell_stamp.assign(n_cells, 0);
        page_of.assign(n_page_max, -1);
        n_page_own.assign(n_region, 0);
        page_free.resize(n_page);
        for (uint32_t i = 0; i < n_page; ++i) {
            page_free[i] = (int32_t) (n_page - 1 - i);
        }
        step      = 0;
        n_refresh = 0;
        inflight  = false;
    }

    size_t n_slot() const { return rec_cell.size(); }

    // sequence s has n_pool pools: give back its pages past them
    void fit(llama_seq_id s, size_t n_pool) {
        if (s < 0 || (uint32_t) s >= n_region) {
            return;
        }
        const uint32_t n_keep = (uint32_t) std::min<size_t>((n_pool + n_page_slot - 1) / n_page_slot, n_page_seq);
        for (uint32_t pg = n_keep; pg < n_page_own[s]; ++pg) {
            int32_t & e = page_of[(size_t) s*n_page_seq + pg];
            if (e >= 0) {
                page_free.push_back(e);
                e = -1;
            }
        }
        n_page_own[s] = std::min(n_page_own[s], n_keep);
    }

    void invalidate() {
        std::fill(rec_cell.begin(), rec_cell.end(), -1);
        inflight = false;
    }

    // a step whose copies were planned but not confirmed by next() may have failed: trust no slot
    void begin_step() {
        if (inflight) {
            invalidate();
        }
        if (++step == 0) {
            invalidate();
            std::fill(cell_stamp.begin(), cell_stamp.end(), 0);
            step = 1;
        }
        n_refresh = 0;
    }

    void wrote(int64_t c) {
        GGML_ASSERT(c >= 0 && c < (int64_t) cell_stamp.size());
        cell_stamp[c] = step;
    }

    // -1 for a sequence without a region (unified ids >= n_seq_max) or when no page is free (sequences that share cells
    // can have more pools than the cells hold): such pools read the idx cache as before
    int32_t slot_of(llama_seq_id s, size_t pi) {
        if (s < 0 || (uint32_t) s >= n_region) {
            return -1;
        }
        GGML_ASSERT(pi < n_slot_seq);
        const int32_t slot0 = page_slot0(s, (uint32_t) (pi / n_page_slot));
        return slot0 < 0 ? -1 : slot0 + (int32_t) (pi % n_page_slot);
    }

    // the slot of the first pool of page pg of sequence s (pools pg*n_page_slot ..), as slot_of
    int32_t page_slot0(llama_seq_id s, uint32_t pg) {
        if (s < 0 || (uint32_t) s >= n_region) {
            return -1;
        }
        GGML_ASSERT(pg < n_page_seq);
        int32_t & e = page_of[(size_t) s*n_page_seq + pg];
        if (e < 0) {
            if (page_free.empty()) {
                return -1;
            }
            e = page_free.back();
            page_free.pop_back();
            n_page_own[s] = std::max(n_page_own[s], pg + 1);
        }
        return (int32_t) ((size_t) e*n_page_slot);
    }

    // the code of the pool at global cell c in slot: the slot, or -2 - slot to copy the row into the slot first
    int32_t plan(int32_t slot, int32_t c) {
        GGML_ASSERT(slot >= 0 && (size_t) slot < rec_cell.size() && c >= 0 && (size_t) c < cell_stamp.size());
        if (rec_cell[slot] == c && rec_stamp[slot] == cell_stamp[c]) {
            return slot;
        }
        rec_cell[slot]  = c;
        rec_stamp[slot] = cell_stamp[c];
        ++n_refresh;
        return -2 - slot;
    }
};

//
// llama_memory_hybrid_idx
//

// llama_memory_hybrid plus a third cache with one indexer key per token, for block-sparse attention (qwen4exp QSA)
// the indexer is a side buffer over the attention cells: same size, padding, streams and slots, so cell j is one token in both

class llama_memory_hybrid_idx : public llama_memory_hybrid {
public:
    llama_memory_hybrid_idx(
        const llama_model & model,
                     bool   no_alloc,
                            /* attn */
                ggml_type   type_k,
                ggml_type   type_v,
                     bool   v_trans,
                 uint32_t   kv_size,
                 uint32_t   n_swa,
           llama_swa_type   swa_type,
                            /* recurrent */
                ggml_type   type_r,
                ggml_type   type_s,
                 uint32_t   rs_size,
                            /* common */
                 uint32_t   n_seq_max,
                 uint32_t   n_rs_seq,
                     bool   rs_replay,
                     bool   offload,
                     bool   unified,
                            /* layer filters */
    const layer_filter_cb & filter_attn,
    const layer_filter_cb & filter_recr,
                            /* the indexer cache exists only if this is given */
    const layer_filter_cb & filter_idx);

    // Defined out of line because kpool_layout is incomplete here.
    ~llama_memory_hybrid_idx();

    //
    // llama_memory_i
    //

    llama_memory_context_ptr init_batch(
            llama_batch_allocr & balloc,
            uint32_t n_ubatch,
            bool embd_all) override;

    // order pools: refuses a batch after which two sequences would have pools with the same rep but other members
    const char * batch_refusal(const llama_batch & batch) const override;

    // order pools: the first rep (stream, cell) that ends pools of other members in two sequences, as a reason; empty if none
    std::string shared_rep_conflict() const;

    llama_memory_context_ptr init_full() override;

    // also the state of a shallow prompt: the dense attention of qwen4.qsa_dense_shallow, its mask at get_kpool_dense_n_kv() cells
    std::vector<llama_memory_reserve> init_full_alt() override;

    llama_memory_context_ptr init_update(llama_context * lctx, bool optimize) override;

    void clear(bool data) override;

    bool seq_rm  (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1) override;
    void seq_cp  (llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) override;
    void seq_keep(llama_seq_id seq_id)                                                          override;
    void seq_add (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1, llama_pos shift) override;
    void seq_div (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1, int d) override;

    std::map<ggml_backend_buffer_type_t, size_t> memory_breakdown() const override;

    // state write/load

    void state_write(llama_io_write_i & io, llama_seq_id seq_id = -1, llama_state_seq_flags flags = 0) const override;
    void state_read (llama_io_read_i  & io, llama_seq_id seq_id = -1, llama_state_seq_flags flags = 0)       override;

    // each of the attention, recurrent and indexer caches on its own (seq_pos_max is the smaller end of the first two)
    bool seq_ends_at(llama_seq_id seq_id, llama_pos pos_end) const override;

    //
    // llama_memory_hybrid_idx specific API
    //

    llama_kv_cache * get_mem_idx() const;   // nullptr when the model carries no indexer

    // The model's indexer pool size.
    uint32_t get_kpool() const { return hparams_idx.indexer_kpool; }

    // Maximum complete pools that fit within the model's QSA top-k budget.
    uint32_t get_kpool_budget() const {
        return hparams_idx.indexer_kpool > 0 ? hparams_idx.indexer_top_k / hparams_idx.indexer_kpool : 0;
    }

    // The cells of the sequences of a ubatch whose pools fit the budget (each a tail of kpool - 1 cells at most), padded as the
    // attention mask: the widest mask of a dense attention over them, which the reserve takes (init_full_alt)
    uint32_t get_kpool_dense_n_kv() const;

    // Whether pools are kpool consecutive cells in sequence order (qwen4exp) instead of kpool consecutive positions.
    bool get_kpool_by_order() const { return hparams_idx.indexer_kpool_by_order; }

    // qwen4.qsa_kv_window: the windows start at a multiple of this many cells, see llama_kv_cache::get_cell_align
    uint32_t get_kv_win_align() const { return kv_win_align; }

    // Which cells of a sequence make up which pool of kpool consecutive positions (or cells, in order mode).
    // It is kept here because it outlives the batch: pools are fixed by the positions relative to the
    // sequence's first one, so a ubatch only ever appends to it. A sequence edit drops it from the stale
    // position on, or all of it for an edit at or before the first position, see mem_idx_stale.
    struct kpool_layout;

    // tables: also make the input rows of new pools (qwen4.kpool_inc)
    const kpool_layout & kpool_layout_update(bool tables = false);
    const kpool_layout & kpool_layout_get() const;

    // The pooled keys persist in the idx cache across batches. A sequence edit can regroup the pools
    // from some position on, which stales every pooled key at or after it. POS_CLEAN means none.
    using stale_pos_t = std::array<llama_pos, LLAMA_MAX_SEQ>;

    static constexpr llama_pos POS_CLEAN = std::numeric_limits<llama_pos>::max();

    static stale_pos_t stale_pos_clean() {
        stale_pos_t res;
        res.fill(POS_CLEAN);
        return res;
    }

    const stale_pos_t & mem_idx_stale_get() const { return mem_idx_stale; }
    void mem_idx_stale_clear() { mem_idx_stale.fill(POS_CLEAN); }

    // qwen4.qsa_kcompact: compact copies of the pooled keys of a QSA layer, one slot per (sequence, pool), see llama_kpool_cmp_state
    // the slots form groups of 4 (layout in ggml_qwen4_try_qsa_indexer_kcmp); n_slot is rounded up to a multiple of 4
    struct kcmp_layer {
        ggml_tensor * qs = nullptr; // I8  [indexer_head_size, n_slot]
        ggml_tensor * d  = nullptr; // F16 [indexer_head_size/QK8_0, n_slot]
    };

    bool kcmp_on() const { return kcmp_st != nullptr; }
    kcmp_layer get_kcmp(int32_t il) const;
    llama_kpool_cmp_state * kcmp_state() const { return kcmp_st.get(); }
    void kcmp_invalidate();

    // test hook, call after llama_synchronize: compares the trusted slots of every layer with the pooled half of their idx cache rows
    // returns the number of mismatching slots; n_checked gets the number of trusted slots
    size_t kcmp_check(size_t * n_checked = nullptr) const;

    // test hooks for qwen4.kpool_persist, call after llama_synchronize
    // the pooled half of the rep row of each pool of seq_id in layer il, in pool order (the layout of the last ubatch)
    std::vector<uint8_t> kpool_pooled_rows(llama_seq_id seq_id, int32_t il) const;
    // the record's valid position for the position pos of the marks and caps and the last position last of the sequence in the indexer
    // cache (-1 if none): pos if no position after the last one, else last + 1 (no int32 overflow at INT32_MAX)
    static llama_pos kpool_valid_canon(llama_pos pos, llama_pos last) { return last < pos ? last + 1 : pos; }

    // decode-failure tests: mode 1, every seq_rm returns false and changes nothing (a memory that keeps the cells of a failed call); mode 2,
    // every seq_rm throws before it changes anything; 0 off. test_seq_rm_calls counts the calls while a mode is on
    void test_refuse_seq_rm(int mode) { rm_refuse_test = mode; }
    int  test_seq_rm_calls() const { return rm_test_calls; }
    // the next ubatch re-pools every pool of seq_id, as a restore without a usable record does
    void kpool_repool_all(llama_seq_id seq_id) { mem_idx_stale_set(seq_id, 0); }

private:
    // forget seq_id (all of it if seq_id < 0) in every cache at once, so a failed restore cannot leave the caches out of step
    // seq_id < 0 drops the whole context, as the caches themselves do on a failed restore
    void state_drop(llama_seq_id seq_id);

    // the indexer cache holds one key head per layer, so it needs its own hparams:
    // llama_kv_cache keeps a reference to what it is given
    llama_hparams hparams_idx;

    const std::unique_ptr<llama_kv_cache> mem_idx;

    // unique_ptr because kpool_layout is incomplete here
    std::unique_ptr<kpool_layout> kpool_lay;

    // seq_id < 0 stales every sequence, p0 < 0 stales the sequence from its first position
    void mem_idx_stale_set(llama_seq_id seq_id, llama_pos p0);

    // the position an edit at p0 stales the sequence from
    llama_pos mem_idx_stale_pos(llama_seq_id seq_id, llama_pos p0) const;

    stale_pos_t mem_idx_stale = stale_pos_clean();

    // qwen4exp: seq_rm takes only a suffix or all of a sequence
    bool rm_suffix_only = false;

    // test_refuse_seq_rm()
    int rm_refuse_test = 0;
    int rm_test_calls  = 0;

    // the last position of seq_id in any of the caches, -1 if none holds it
    llama_pos seq_pos_last(llama_seq_id seq_id) const;

    // whether any of the caches holds a position of seq_id in [p0, p1)
    bool seq_holds(llama_seq_id seq_id, llama_pos p0, llama_pos p1) const;

    // qwen4.kpool_persist: a state records up to which position the pooled keys in its idx cache rows are valid, see state_write
    using kpool_valid_t = std::vector<std::pair<llama_seq_id, llama_pos>>;

    bool kpool_persist = false;

    llama_pos kpool_valid_pos(llama_seq_id seq_id) const;
    void      kpool_persist_write(llama_io_write_i & io, llama_seq_id seq_id) const;
    bool      kpool_persist_read (llama_io_read_i  & io, kpool_valid_t & valid) const;

    // a restore wrote the cells of seq_id (all sequences if < 0) behind the pool layout's back
    // valid: the record of the state, nullptr when it has none
    void kpool_restored(llama_seq_id seq_id, const kpool_valid_t * valid, const llama_kv_cache::slot_info_vec_t & sinfos);

    // all or nothing: on success every QSA layer has its tables and kcmp_st is set
    void kcmp_init(const llama_model & model, const layer_filter_cb & filter_idx);

    llama_memory_bufs                      kcmp_bufs;
    std::vector<kcmp_layer>                kcmp;    // by il, empty when off
    std::unique_ptr<llama_kpool_cmp_state> kcmp_st; // null when off

    // qwen4.qsa_kv_window: 16 bytes, the alignment that the attention kernels check on K and V
    uint32_t kv_win_align = 1;
};

class llama_memory_hybrid_idx_context : public llama_memory_hybrid_context {
public:
    class kpool_access {
    public:
        ggml_tensor * gather_key_gate(ggml_tensor * idxs) const;
        ggml_tensor * scatter_pooled(ggml_tensor * values, ggml_tensor * idxs) const;
        ggml_tensor * gather_pooled(ggml_tensor * idxs) const;
        ggml_tensor * get_pooled() const { return pooled; }

    private:
        friend class llama_memory_hybrid_idx_context;

        kpool_access(ggml_context * ctx, ggml_tensor * k, int64_t n_embd);

        ggml_context * ctx;
        ggml_tensor  * key_gate;
        ggml_tensor  * pooled;
    };

    using slot_info_vec_t = llama_kv_cache::slot_info_vec_t;

    // used for errors
    explicit llama_memory_hybrid_idx_context(llama_memory_status status);

    // used to create a full-cache context
    // shallow: the ubatch's sequences hold the pools of the top-k budget and get_kpool_dense_n_kv() cells (see init_full_alt)
    explicit llama_memory_hybrid_idx_context(llama_memory_hybrid_idx * mem, bool shallow = false);

    // used to create an update context
    llama_memory_hybrid_idx_context(
            llama_memory_hybrid_idx * mem,
                      llama_context * lctx,
                               bool   optimize);

    // used to create a batch processing context from a batch
    llama_memory_hybrid_idx_context(
            llama_memory_hybrid_idx * mem,
                    slot_info_vec_t   sinfos_attn,
                    slot_info_vec_t   sinfos_idx,
          std::vector<llama_ubatch>   ubatches);

    ~llama_memory_hybrid_idx_context(); // Defined out of line because kpool_state is incomplete here.

    //
    // llama_memory_context_i
    //

    bool next()  override;
    bool apply() override;

    //
    // llama_memory_hybrid_idx_context specific API
    //

    // nullptr with no indexer
    const llama_kv_cache_context * get_idx() const;

    // streams in the current slot info, the `ns` of get_k/get_v; 1 if unified
    uint32_t get_n_stream() const;

    // glm5-next and qwen4exp, complete pools of kpool cells per sequence, scored as whole pools.
    uint32_t get_n_kpool    () const; // Padded pool count, where the last pool is always unused.
    uint32_t get_n_kpool_ub () const; // Unpadded total complete pools across sequences present in the current ubatch.
    uint32_t get_n_kpool_new() const; // Pools to re-pool this ubatch, padded with empty cells to a stable bound; less in a full cache, 0 with no new pool there.
    bool     kpool_ub_strict_pos() const; // True when every sequence in the current ubatch has strictly increasing 1D positions.
    uint32_t get_kpool_dense_n_kv() const; // see llama_memory_hybrid_idx::get_kpool_dense_n_kv
    // qwen4.qsa_kv_window: the cells from c0 to c0 + n_kv hold every cell of the sequences of the current ubatch (a unified
    // cache, padded as n_kv); n_kv is that of the cache and c0 is 0 when the window would not be narrower
    void get_kv_window(uint32_t & c0, uint32_t & n_kv) const;
    const ggml_tensor * get_idx_k_storage(int32_t il) const;
    kpool_access get_kpool_access(ggml_context * ctx, int32_t il, int64_t n_embd) const;
    // sel_mask (F32 [n_sel, 1, 1, n_tokens], can be null): 0 for the live selection slots, -inf for the dead ones
    // new_pool_pos (I32 [4*n_new]): M-RoPE position of each new pool's first member, for pooled keys rotated at pooling time;
    //   the 4 sections are laid out chunk by chunk, new_pool_chunk pools per chunk (0: one chunk): the chunk of the pools
    //   [i0, i0 + nc) is section 0..3 of nc positions each from 4*i0, so a graph that pools in chunks reads each as one view
    // pool_slot (I32 [n_pool], can be null): qwen4.qsa_kcompact code of each pool; k_idxs: the idx cache rows this ubatch writes
    // kv_c0, kv_n (qwen4.qsa_kv_window): pool_idxs and tail_idxs give the cells relative to cell kv_c0 of the attention views of
    //   kv_n cells, kv_n for the absent ones; kv_n 0: all the n_kv cells of the cache
    void set_input_kpool(ggml_tensor * pool_cells, ggml_tensor * pool_idxs, ggml_tensor * pool_mask, ggml_tensor * tail_idxs,
                         ggml_tensor * sel_mask, ggml_tensor * new_pool_idxs, ggml_tensor * new_pool_rep,
                         const llama_ubatch * ubatch, ggml_tensor * new_pool_pos = nullptr,
                         ggml_tensor * pool_slot = nullptr, const ggml_tensor * k_idxs = nullptr,
                         uint32_t new_pool_chunk = 0, uint32_t kv_c0 = 0, uint32_t kv_n = 0) const;

    // qwen4.qsa_kcompact tables, see llama_memory_hybrid_idx::kcmp_layer
    bool kcmp_on() const;
    llama_memory_hybrid_idx::kcmp_layer get_kcmp(int32_t il) const;

private:
    llama_memory_hybrid_idx * mem = nullptr;

    // streams per ubatch, read from the slot infos before ctx_idx takes them
    // declared first, so it is initialised while sinfos_idx is still intact
    const std::vector<uint32_t> ns_ubatch;

    // per ubatch the global indexer cell that cpy_k writes for its first token (row 0 of its k_idxs), read from the slot infos
    // before ctx_idx takes them: the padded pools and the padded new-pool entries of set_input_kpool read it
    const std::vector<int64_t> cell0_ubatch;

    // the indexer cells of each ubatch, kept for pools in cache order (qwen4exp): token s*n + i of ubatch u
    // sits in cell idxs[s][i] of stream strm[s] of sinfos_kpool[u], and several cells can share a position
    const slot_info_vec_t sinfos_kpool;

    // null unless the model has an indexer
    const llama_memory_context_ptr ctx_idx;

    // mirrors the base class's ubatch cursor, which is private there
    size_t i_cur = 0;

    // Which pools of the layout this ubatch must re-pool. The layout itself belongs to the memory.
    struct kpool_state;
    kpool_state kpool_build_sizes() const;
    void kpool_build_state(const llama_ubatch & ubatch, bool inc);
    const kpool_state & kpool_cur() const;

    // unique_ptr because kpool_state is incomplete here.
    std::unique_ptr<kpool_state> kpool_st;

    // The ubatch kpool_st was built for, guards against reads before apply.
    size_t i_kpool = SIZE_MAX;

    // Whether this context tracks k-pool states.
    bool kpool_track() const;

    // Positions each sequence must re-pool from, cleared only after the first ubatch succeeds
    llama_memory_hybrid_idx::stale_pos_t mem_idx_stale_batch = llama_memory_hybrid_idx::stale_pos_clean();

    // an update context that shifts or copies idx cache streams, which the compact tables do not see
    bool idx_update = false;
};
