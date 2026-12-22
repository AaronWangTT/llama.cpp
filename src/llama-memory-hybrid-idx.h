#pragma once

#include "llama-memory-hybrid.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <numeric>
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

    // One sector holds a typical page of 256 pools of four cells. Wider spans use the per-slot check.
    static constexpr uint32_t sector_size = 1024;
    struct page_check {
        uint32_t step, first, last;
    };
    std::vector<uint32_t>   sector_stamp; // last write of any cell in the sector
    std::vector<page_check> checked;      // last full plan of each physical slot page, step 0 if none
    uint32_t n_page_hits = 0;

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
        sector_stamp.assign(n_cells/sector_size + (n_cells%sector_size != 0), 0);
        checked.assign(n_page, page_check{});
        n_page_hits = 0;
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
        std::fill(checked.begin(), checked.end(), page_check{});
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
            std::fill(sector_stamp.begin(), sector_stamp.end(), 0);
            step = 1;
        }
        n_refresh = 0;
        n_page_hits = 0;
    }

    void wrote(int64_t c) {
        GGML_ASSERT(c >= 0 && c < (int64_t) cell_stamp.size());
        cell_stamp[c] = step;
        sector_stamp[(size_t) c / sector_size] = step;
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

    int32_t plan(int32_t slot, int32_t c) {
        GGML_ASSERT(slot >= 0 && (size_t) slot < rec_cell.size());
        checked[(uint32_t) slot / n_page_slot].step = 0;
        return plan_slot(slot, c);
    }

    void plan_span(int32_t slot0, const int32_t * cells, int32_t * codes, uint32_t n) {
        GGML_ASSERT(slot0 >= 0 && n > 0 && n <= n_page_slot && (uint32_t) slot0 % n_page_slot == 0);
        GGML_ASSERT((int64_t) slot0 + n <= INT32_MAX && (size_t) slot0 + n <= rec_cell.size());
        checked[(uint32_t) slot0 / n_page_slot].step = 0;
        for (uint32_t i = 0; i < n; ++i) {
            codes[i] = plan_slot(slot0 + (int32_t) i, cells[i]);
        }
    }

    void plan_page(int32_t slot0, const int32_t * cells, int32_t * codes, uint32_t n) {
        GGML_ASSERT(slot0 >= 0 && n > 0 && n <= n_page_slot && (uint32_t) slot0 % n_page_slot == 0);
        GGML_ASSERT((int64_t) slot0 + n <= INT32_MAX && (size_t) slot0 + n <= rec_cell.size());
        auto & page = checked[(uint32_t) slot0 / n_page_slot];
        // A match proves the same rows in the same slots. Reject even a write in the step that checked them.
        if (n == n_page_slot && page.step && page.step < step && !inflight &&
                sector_stamp[page.first] < page.step && sector_stamp[page.last] < page.step &&
                std::memcmp(cells, rec_cell.data() + slot0, n*sizeof(*cells)) == 0) {
            std::iota(codes, codes + n, slot0);
            ++n_page_hits;
            return;
        }

        // Do not search for a two-sector bound when the endpoints already disprove it.
        const uint32_t a = (uint32_t) cells[0] / sector_size;
        const uint32_t b = (uint32_t) cells[n - 1] / sector_size;
        if (n != n_page_slot || std::max(a, b) - std::min(a, b) > 1) {
            plan_span(slot0, cells, codes, n);
            return;
        }
        page.step = 0;
        int32_t lo = INT32_MAX, hi = 0;
        for (uint32_t i = 0; i < n; ++i) {
            const int32_t c = cells[i];
            codes[i] = plan_slot(slot0 + (int32_t) i, c);
            lo = std::min(lo, c);
            hi = std::max(hi, c);
        }
        const uint32_t first = (uint32_t) lo / sector_size;
        const uint32_t last  = (uint32_t) hi / sector_size;
        if (n == n_page_slot && last - first <= 1) {
            page = { step, first, last };
        }
    }

private:
    // The slot, or -2 - slot to copy the row into the slot first. Callers invalidate the previous page check.
    int32_t plan_slot(int32_t slot, int32_t c) {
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

// The k-pool inputs of a QSA graph (qwen4exp) that set_input_kpool fills. The mode is always given, never read off null tensors.
enum llama_kpool_mode : int {
    LLAMA_KPOOL_STORE_ONLY, // the idx cache rows the graph writes and the re-pool of the new pools: no pool list, no selection
    LLAMA_KPOOL_ROWS_ONLY,  // also the members of the pools (pool_idxs), the tails and the pool range {p0, nv} of every token: the list
                            // of all visible pools of a token, without scores (no pooled-key cells, no qwen4.qsa_kcompact plan)
    LLAMA_KPOOL_SCORED,     // also the pooled-key cell of every pool for the indexer, and the qwen4.qsa_kcompact plan when asked
};

// Base ROWS_ONLY threshold. Targets can also enable T = 1 and T = 2..4 independently.
static constexpr uint32_t LLAMA_KPOOL_ROWS_MIN_T = 5;

// The k-pool mode of a qwen4exp ubatch of the per-token attention (class F). An MTP draft graph never takes ROWS_ONLY: STORE_ONLY when
// it only stores K, V and indexer K (draft_store_only, qwen35moe.mtpstore), else SCORED. A target ubatch of one sequence needs at least
// rows_min_t tokens (2 with qwen4.qsa_rows_few, otherwise 5) or one token with rows_one. No row may see more than n_top complete
// own pools after the ubatch's own cells (nv_max, see get_kpool_nv_max): the list of each row is then all of its visible own pools
// and its tail, which no score can change. Else SCORED; also for nv_max UINT32_MAX (not known), whatever n_top is.
llama_kpool_mode llama_kpool_mode_f(bool draft, bool draft_store_only, uint32_t n_tokens, bool one_owner, uint32_t nv_max, uint32_t n_top);

// qwen4exp: why a ubatch runs the attention of the off path (class U) instead of the per-token attention qwen4.qsa_tok (class F), one bit
// per reason, 0 for class F. Host data only, decided before the graph is built.
enum llama_qsa_tok_miss : uint32_t {
    LLAMA_QSA_TOK_MISS_CONFIG   = 1u << 0, // a configuration reason of the context, or none computed (llama_cparams::qwen4_cfg_u != 0)
    LLAMA_QSA_TOK_MISS_OFF      = 1u << 1, // qwen4.qsa_tok off
    LLAMA_QSA_TOK_MISS_BODY_OFF = 1u << 2, // qwen4.qsa_tok_body off and a prompt body (LLAMA_QSA_TOK_BODY_T tokens or more reaching
                                           // position LLAMA_QSA_TOK_BODY_POS)
    LLAMA_QSA_TOK_MISS_F16_RUNS = 1u << 3, // F16 K and V and more than 16 tokens
    LLAMA_QSA_TOK_MISS_MULTI    = 1u << 4, // the tokens are not all of one sequence
    LLAMA_QSA_TOK_MISS_SHAPE    = 1u << 5, // no form for the shape of the ubatch, or a device of a QSA layer refused the op
    LLAMA_QSA_TOK_MISS_SCHED_ONLY = 1u << 6, // the scheduler-only fixture arm of the context (tests only, llama_cparams::qwen4_sched_only):
                                             // every ubatch class U with this one reason
};
static constexpr uint32_t  LLAMA_QSA_TOK_BODY_T   = 17;
static constexpr llama_pos LLAMA_QSA_TOK_BODY_POS = 4102;

// the reasons of class U of a ubatch of n_tokens tokens up to position pos_max; shape_ok: a form was chosen and every QSA layer took the
// op (only asked when no other reason holds)
uint32_t llama_qsa_tok_miss(uint32_t cfg_u, bool tok_on, bool body_on, bool kv_f16, uint32_t n_tokens, llama_pos pos_max, bool one_owner,
        bool shape_ok);

// qwen4.qsa_tok, the reserve of class F (init_full_alt): a reserve state of a class-F topology pins the class and the list mode of its
// graph. The dummy ubatch of a reserve has positions 0 and no single owner, so a class read off it would size every reserve graph as
// class U; a pinned state gives the class rule one owner and no position instead (the configuration reasons, F16 runs and the probe of
// the op still apply, see llama-qsa-tok-reserve.h).
enum llama_qsa_tok_pin : uint8_t {
    LLAMA_QSA_TOK_PIN_NONE      = 0, // the state of a ubatch, or a reserve state of class U: the class from the ubatch
    LLAMA_QSA_TOK_PIN_SCORED    = 1, // class F, SCORED lists
    LLAMA_QSA_TOK_PIN_ROWS_ONLY = 2, // class F, ROWS_ONLY lists (a target graph only)
};

// one class-F topology of the reserve: a graph of n_tokens tokens of one sequence over n_kv cells, with n_pool complete pools of its
// sequence (n_pool_ub of the state) and every token an output (outputs: an MTP draft graph with outputs) or the outputs of a pp graph
struct llama_qsa_tok_reserve_alt {
    uint32_t          n_tokens = 0;
    uint32_t          n_kv     = 0;
    uint32_t          n_pool   = 0;
    llama_qsa_tok_pin pin      = LLAMA_QSA_TOK_PIN_NONE;
    bool              outputs  = false;
};

// what the class-F topologies of a context depend on (llama_qsa_tok_reserve_list)
struct llama_qsa_tok_reserve_shape {
    bool     mtp        = false; // an MTP draft context: its graphs with outputs, SCORED only
    uint32_t n_tokens   = 0;     // the largest ubatch of a graph that can be class F: the ubatch of the reserve (a limit; also of an MTP
                                 // draft graph with outputs)
    uint32_t n_outputs_max = UINT32_MAX; // the most outputs of a graph (cparams.n_outputs_max), see llama_qsa_tok_reserve_outputs
    uint32_t eh_group   = 0;     // MTP: the token group of qwen4.mtp_eh_pairs its graphs can take (llama_qwen4_eh_group), < 2: none
    uint32_t n_kv       = 0;     // the cells of the cache, the n_kv of the reserve
    uint32_t n_kv_gf    = 0;     // the largest window a ubatch can have at or below the gf4n window cap, 0 when it is not below n_kv
    uint32_t n_pool     = 0;     // the complete pools the cells of the cache can hold
    uint32_t kpool      = 0;
    uint32_t top_k      = 0;
    bool     q8         = false; // Q8_0 K and V, else F16
    uint32_t rows_min_t = LLAMA_KPOOL_ROWS_MIN_T;
    bool     rows_one   = false; // also reserve ROWS_ONLY for T = 1 on the target
    uint32_t rs_t_max   = 0;     // the most tokens of a replay ubatch of one sequence (llama_memory_recurrent::rs_replay_t_max), 0: none
};

// the padded pool count of a graph with n_pool complete pools (get_n_kpool): the last padded pool is always unused
inline uint32_t llama_kpool_pad(uint32_t n_pool) {
    return std::max<uint32_t>(64u, GGML_PAD(n_pool + 1, 64u));
}

// ggml_arange needs an exact F32 stop, including the suffix that the graph overwrites.
constexpr bool llama_kpool_ramp_exact(uint32_t first, uint32_t n_pool, uint32_t kpool) {
    return first + uint64_t(n_pool)*kpool <= (1u << 24);
}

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

    // also the state of a shallow prompt: the dense attention of qwen4.qsa_dense_shallow, its mask at get_kpool_dense_n_kv() cells, and
    // after set_qsa_tok_reserve a pinned state of every class-F topology of llama_qsa_tok_reserve_list, one sequence each
    std::vector<llama_memory_reserve> init_full_alt() override;

    // qwen4.qsa_tok: the context admits class F (no configuration reason): from now on init_full_alt also gives the reserve
    // states of the class-F topologies; mtp: an MTP draft context, n_tokens: the largest ubatch of its graphs that can be class F (the
    // ubatch of the reserve, for an MTP draft context too), n_outputs_max: the most outputs of a graph (an MTP draft graph with outputs)
    void set_qsa_tok_reserve(bool mtp, uint32_t n_tokens, uint32_t n_outputs_max);

    // the shape of the class-F reserve of this memory (after set_qsa_tok_reserve)
    llama_qsa_tok_reserve_shape get_qsa_tok_reserve_shape() const;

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

    // Aligned attention view (first cell, padded width) for the physical range [lo, hi).
    std::pair<uint32_t, uint32_t> kv_window(uint32_t lo, uint32_t hi, uint32_t full) const;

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
    // Q8_0 slots form groups of 4; F16 slots are dense rows. Both use a multiple of 4 slots.
    struct kcmp_layer {
        ggml_tensor * qs = nullptr; // I8 or F16 [indexer_head_size, n_slot]
        ggml_tensor * d  = nullptr; // F16 [indexer_head_size/QK8_0, n_slot] for Q8_0 only
    };

    // the tables exist (a host record without tables is only the test hook below)
    bool kcmp_on() const { return kcmp_st != nullptr && !kcmp.empty(); }
    kcmp_layer get_kcmp(int32_t il) const;
    llama_kpool_cmp_state * kcmp_state() const { return kcmp_st.get(); }
    void kcmp_invalidate();

    // test hook: the host records of qwen4.qsa_kcompact without tables (kcmp_on() stays false, so no graph reads them), when there are
    // none, so that a CPU test sees the stamps and plans of set_input_kpool
    void kcmp_host_records_for_test();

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

    // see llama_memory_hybrid::init_full_one_seq
    llama_memory_context_ptr init_full_one_seq() override;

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

    // qwen4.qsa_tok: the class-F reserve, see set_qsa_tok_reserve
    bool     qsa_tok_rsv     = false;
    bool     qsa_tok_rsv_mtp = false;
    uint32_t qsa_tok_rsv_t   = 0;
    uint32_t qsa_tok_rsv_out = UINT32_MAX;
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
    // one_seq: a ubatch of one sequence, its recurrent part spans one cell (see llama_memory_hybrid::init_full_one_seq)
    explicit llama_memory_hybrid_idx_context(llama_memory_hybrid_idx * mem, bool shallow = false, bool one_seq = false);

    // used to create the full-cache context of a class-F topology of the reserve: alt.n_kv cells, alt.n_pool pools of the ubatch's
    // sequence and the pin of the class and the list mode of its graph (see init_full_alt)
    llama_memory_hybrid_idx_context(llama_memory_hybrid_idx * mem, const llama_qsa_tok_reserve_alt & alt);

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
    // The most complete own pools a row of the current ubatch sees once the ubatch's own cells are in the layout: max over the rows of
    // min(pools of its sequence, (rank + 1) / kpool), by the retained rank of the row. UINT32_MAX when the pools are not by order or
    // the state is not of a ubatch (a reserve).
    uint32_t get_kpool_nv_max() const;
    bool     kpool_one_owner() const; // True when every token of the current ubatch is of the same single sequence.
    // Window-relative first member of a consecutive prefix up to the last padding block, or UINT32_MAX.
    uint32_t kpool_prefix_start(uint32_t c0, uint32_t n_kv) const;
    ggml_tensor * kpool_prefix_idxs(ggml_context * ctx, uint32_t first, ggml_tensor * suffix) const;
    // qwen4.qsa_tok: the class pin of a reserve state of a class-F topology, LLAMA_QSA_TOK_PIN_NONE for every other state
    llama_qsa_tok_pin kpool_reserve_pin() const;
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
    // mode, see llama_kpool_mode: STORE_ONLY takes none of pool_cells, pool_idxs, pool_mask, tail_idxs, sel_mask and pool_slot;
    //   ROWS_ONLY takes pool_idxs, tail_idxs and pool_mask as the I32 [2, n_tokens] range, for a ubatch of one sequence, and none of
    //   pool_cells, sel_mask and pool_slot (it plans no qwen4.qsa_kcompact copy, but stamps the rows the graph writes as the other
    //   modes do); SCORED takes pool_cells, pool_idxs, pool_mask and tail_idxs
    // tok_range (I32 [2, n_tokens], can be null; SCORED with a dense pool_mask only): the range {p0, nv} of each token as ROWS_ONLY
    //   writes it into an I32 pool_mask, for the per-token attention next to the dense mask of the stock selector (qwen4exp)
    void set_input_kpool(llama_kpool_mode mode,
                         ggml_tensor * pool_cells, ggml_tensor * pool_idxs, ggml_tensor * pool_mask, ggml_tensor * tail_idxs,
                         ggml_tensor * sel_mask, ggml_tensor * new_pool_idxs, ggml_tensor * new_pool_rep,
                         const llama_ubatch * ubatch, ggml_tensor * new_pool_pos,
                         ggml_tensor * pool_slot, const ggml_tensor * k_idxs,
                         uint32_t new_pool_chunk, uint32_t kv_c0, uint32_t kv_n, ggml_tensor * tok_range = nullptr) const;

    // the SCORED inputs, see above
    void set_input_kpool(ggml_tensor * pool_cells, ggml_tensor * pool_idxs, ggml_tensor * pool_mask, ggml_tensor * tail_idxs,
                         ggml_tensor * sel_mask, ggml_tensor * new_pool_idxs, ggml_tensor * new_pool_rep,
                         const llama_ubatch * ubatch, ggml_tensor * new_pool_pos = nullptr,
                         ggml_tensor * pool_slot = nullptr, const ggml_tensor * k_idxs = nullptr,
                         uint32_t new_pool_chunk = 0, uint32_t kv_c0 = 0, uint32_t kv_n = 0) const {
        set_input_kpool(LLAMA_KPOOL_SCORED, pool_cells, pool_idxs, pool_mask, tail_idxs, sel_mask, new_pool_idxs, new_pool_rep,
                        ubatch, new_pool_pos, pool_slot, k_idxs, new_pool_chunk, kv_c0, kv_n);
    }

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

    // the full-cache contexts above: n_kv_max cells (0: all), a shallow prompt, one sequence, the class-F topology alt (nullptr: none)
    llama_memory_hybrid_idx_context(llama_memory_hybrid_idx * mem, uint32_t n_kv_max, bool shallow, bool one_seq, const llama_qsa_tok_reserve_alt * alt);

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
