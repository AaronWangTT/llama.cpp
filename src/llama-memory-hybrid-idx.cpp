#include "llama-memory-hybrid-idx.h"
#include "llama-qsa-tok-reserve.h"

#include "llama-impl.h"
#include "llama-batch.h"
#include "llama-io.h"
#include "llama-model.h"

#include "ggml-kperf.h"

#include <algorithm>
#include <cassert>
#include <climits>
#include <cmath>
#include <cstring>
#include <iterator>
#include <limits>
#include <map>
#include <stdexcept>
#include <type_traits>

//
// llama_memory_hybrid_idx
//

llama_memory_hybrid_idx::llama_memory_hybrid_idx(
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
    const layer_filter_cb & filter_idx) :
    llama_memory_hybrid(
        model,
        no_alloc,
        type_k, type_v, v_trans, kv_size, n_swa, swa_type,
        type_r, type_s, rs_size,
        n_seq_max, n_rs_seq, rs_replay, offload, unified,
        filter_attn, filter_recr),
    hparams_idx(model.hparams),
    mem_idx(filter_idx == nullptr ? nullptr : [&] {
        // MQA with a single key head of indexer_head_size, as llama_kv_cache_dsa shapes its own
        std::fill(hparams_idx.n_head_kv_arr.begin(), hparams_idx.n_head_kv_arr.end(), 1);
        // a k-pool indexer caches its per-token rows and the pooled key side by side
        // (glm5-next: key | gate | pooled, qwen4exp: key | pooled)
        hparams_idx.n_embd_head_k_full = model.hparams.indexer_head_size * (model.hparams.indexer_kpool > 0 ? model.hparams.indexer_kpool_row : 1);

        // the cached indexer keys are raw, rotation happens after pooling at read time, so a
        // K-shift must not rotate them while the stream copies in the same update still apply
        hparams_idx.rope_type = LLAMA_ROPE_TYPE_NONE;

        // fool llama_kv_cache into thinking this is a MLA cache, so it won't cache V tensors
        hparams_idx.n_embd_head_k_mla_impl = model.hparams.indexer_head_size;
        hparams_idx.n_embd_head_v_mla_impl = model.hparams.indexer_head_size;

        LLAMA_LOG_INFO("%s: creating indexer KV cache, size = %u cells\n", __func__, kv_size);

        return new llama_kv_cache(
            model, no_alloc, hparams_idx, type_k, type_v, v_trans, offload, unified,
            kv_size, n_seq_max, n_swa, swa_type,
            nullptr, filter_idx, nullptr, nullptr, "idx_");
    }()),
    kcmp_bufs(no_alloc) {
    // the idx cache mirrors the attention cache cell for cell (its cells get the ext of the same ubatches), so a restore keeps that
    // ext as the attention cache does. The hparams of the idx cache have no RoPE and asked for it only with the PLE of the Qwen4
    // trunk: without PLE (an MTP draft model file) the idx cells came back with x = y = 0, and a re-pool rotated their pooled keys
    // to (t, 0, 0, t) instead of the M-RoPE position of the first member
    if (mem_idx && get_mem_attn()->has_cell_ext()) {
        mem_idx->set_keep_cell_ext(true);
    }

    kcmp_init(model, filter_idx);

    kv_win_align = get_mem_attn()->get_cell_align(16);

    rm_suffix_only = model.arch == LLM_ARCH_QWEN4EXP;

    // a pooled key is rotated to the 2D position of its first member (M-RoPE), which a restore keeps only if the idx cells keep their ext
    kpool_persist = mem_idx != nullptr && get_kpool() > 0 &&
        ggml_kperf_on_for(GGML_KPERF_QWEN4_KPOOL_PERSIST, llm_arch_name(model.arch));
    if (kpool_persist && !mem_idx->has_cell_ext()) {
        LLAMA_LOG_INFO("%s: qwen4.kpool_persist off: the idx cache does not keep the 2D positions of its cells through a restore\n", __func__);
        kpool_persist = false;
    }
}

void llama_memory_hybrid_idx::kcmp_init(const llama_model & model, const layer_filter_cb & filter_idx) {
#ifdef GGML_HIP_GFX1103_FAST
    if (!mem_idx || !filter_idx || !ggml_kperf_device_ok() ||
            !ggml_kperf_on_for(GGML_KPERF_QWEN4_QSA_KCOMPACT, llm_arch_name(model.arch))) {
        return;
    }

    const uint32_t kpool   = hparams_idx.indexer_kpool;
    const uint32_t n_embd  = hparams_idx.indexer_head_size;
    const uint32_t kv_size = mem_idx->get_size();
    const uint32_t n_seq   = mem_idx->get_n_seq_max();
    const int64_t  qk      = ggml_blck_size(GGML_TYPE_Q8_0);

    const uint64_t n_slot_seq = kpool > 0 ? kv_size / kpool : 0;

    // pages of slots, see llama_kpool_cmp_state: the pools the cells can hold (one region per stream) plus a partial page
    // per sequence; at most one full region per sequence
    const uint32_t n_page_slot = 256;
    const uint64_t n_page_seq  = (n_slot_seq + n_page_slot - 1) / n_page_slot;
    const uint64_t n_page_cell = (n_slot_seq * mem_idx->get_n_stream() + n_page_slot - 1) / n_page_slot + n_seq;
    const uint64_t n_page      = std::min<uint64_t>(n_page_seq * n_seq, n_page_cell);
    const uint64_t n_slot      = n_page * n_page_slot; // whole groups of 4 slots

    // The draft context holds only the NextN layers. Never allocate F16 copies for the trunk.
    bool f16 = hparams_idx.indexer_n_head == 4 &&
            ggml_kperf_on_for(GGML_KPERF_QWEN4_QSA_KCOMPACT_F16, llm_arch_name(model.arch));
    if (f16) {
        for (uint32_t il : mem_idx->get_layer_ids()) {
            if (il < hparams_idx.n_layer() || mem_idx->get_k_storage(il)->type != GGML_TYPE_F16) {
                f16 = false;
                break;
            }
        }
    }
    if (f16 && !ggml_kperf_on_for(GGML_KPERF_QWEN4_QSA_POOL_RANGE, llm_arch_name(model.arch))) {
        LLAMA_LOG_INFO("%s: qwen4.qsa_kcompact off: F16 requires qwen4.qsa_pool_range\n", __func__);
        return;
    }
    const ggml_type type = f16 ? GGML_TYPE_F16 : GGML_TYPE_Q8_0;

    // the QSA layers, as build_qsa_store asserts them
    std::vector<int32_t> layers;
    ggml_backend_dev_t dev = nullptr;
    const char * why = nullptr;
    if (kpool == 0) {
        why = "the indexer has no k-pool";
    } else if (n_embd != 128 || n_embd % qk != 0) {
        why = "the indexer head size is not 128";
    } else if (n_slot == 0 || n_slot > (uint64_t) INT32_MAX - 2) {
        why = "the slot count is out of range";
    } else {
        for (uint32_t il = 0; il < hparams_idx.n_layer_all && why == nullptr; ++il) {
            if (!filter_idx(il) || hparams_idx.dsv4_compress_ratios[il] != kpool) {
                continue;
            }
            const ggml_tensor * k = mem_idx->get_k_storage(il);
            const auto buft = ggml_backend_buffer_get_type(k->buffer);
            const auto bdev = ggml_backend_buft_get_device(buft);
            if (k->type != type) {
                why = f16 ? "the idx cache type is not F16" : "the idx cache type is not Q8_0";
            } else if (ggml_backend_buft_is_host(buft) || bdev == nullptr) {
                why = "the idx cache is in host memory";
            } else if (dev != nullptr && bdev != dev) {
                why = "the idx cache is not on one device";
            }
            dev = bdev;
            layers.push_back((int32_t) il);
        }
        if (why == nullptr && layers.empty()) {
            why = "no QSA layer";
        }
    }
    if (why != nullptr) {
        LLAMA_LOG_INFO("%s: qwen4.qsa_kcompact off: %s\n", __func__, why);
        return;
    }

    try {
        std::map<ggml_backend_buffer_type_t, ggml_context_ptr> ctx_map;
        kcmp.assign(hparams_idx.n_layer_all, kcmp_layer{});
        for (const int32_t il : layers) {
            const auto buft = ggml_backend_buffer_get_type(mem_idx->get_k_storage(il)->buffer);
            auto & ctx = ctx_map[buft];
            if (!ctx) {
                ggml_init_params params = { 2*layers.size()*ggml_tensor_overhead(), nullptr, true };
                ctx.reset(ggml_init(params));
                if (!ctx) {
                    throw std::runtime_error("failed to create ggml context for the compact pooled-key tables");
                }
            }
            kcmp[il].qs = ggml_new_tensor_2d(ctx.get(), f16 ? GGML_TYPE_F16 : GGML_TYPE_I8, n_embd, (int64_t) n_slot);
            ggml_format_name(kcmp[il].qs, "cache_idx_kcmp_qs_l%d", il);
            if (!f16) {
                kcmp[il].d = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F16, n_embd / qk, (int64_t) n_slot);
                ggml_format_name(kcmp[il].d, "cache_idx_kcmp_d_l%d", il);
            }
        }
        for (auto & [buft, ctx] : ctx_map) {
            kcmp_bufs.emplace(std::move(ctx), buft, "compact pooled-key tables");
        }
    } catch (const std::exception & e) {
        LLAMA_LOG_WARN("%s: qwen4.qsa_kcompact off: %s\n", __func__, e.what());
        kcmp.clear();
        kcmp_bufs.bufs.clear();
        return;
    }

    kcmp_st = std::make_unique<llama_kpool_cmp_state>();
    kcmp_st->init((uint32_t) n_slot_seq, n_seq, (size_t) kv_size*mem_idx->get_n_stream(), n_page_slot, (uint32_t) n_page);
    GGML_ASSERT(kcmp_st->n_slot() == n_slot);

    const size_t bytes = layers.size()*(size_t) n_slot*ggml_row_size(type, n_embd);
    LLAMA_LOG_INFO("%s: qwen4.qsa_kcompact: %zu QSA layers x %llu slots, tables %.2f MiB\n",
            __func__, layers.size(), (unsigned long long) n_slot, bytes/1024.0/1024.0);
#else
    GGML_UNUSED(model);
    GGML_UNUSED(filter_idx);
#endif
}

llama_memory_hybrid_idx::kcmp_layer llama_memory_hybrid_idx::get_kcmp(int32_t il) const {
    return il >= 0 && (size_t) il < kcmp.size() ? kcmp[il] : kcmp_layer{};
}

void llama_memory_hybrid_idx::kcmp_invalidate() {
    if (kcmp_st) {
        kcmp_st->invalidate();
    }
}

void llama_memory_hybrid_idx::kcmp_host_records_for_test() {
    const uint32_t kpool = get_kpool();
    if (kcmp_st || !mem_idx || kpool == 0) {
        return;
    }
    kcmp_st = std::make_unique<llama_kpool_cmp_state>();
    kcmp_st->init(mem_idx->get_size() / kpool, mem_idx->get_n_seq_max(), (size_t) mem_idx->get_size()*mem_idx->get_n_stream());
}

size_t llama_memory_hybrid_idx::kcmp_check(size_t * n_checked) const {
    size_t n_bad = 0;
    size_t n_ok  = 0;
    if (kcmp_st && !kcmp_st->inflight) {
        const auto &  st = *kcmp_st;
        const int64_t qk = ggml_blck_size(GGML_TYPE_Q8_0);
        std::vector<uint8_t> rows, qs, d;
        for (size_t il = 0; il < kcmp.size(); ++il) {
            if (kcmp[il].qs == nullptr) {
                continue;
            }
            const ggml_tensor * k      = mem_idx->get_k_storage((int32_t) il);
            const int64_t       n_embd = kcmp[il].qs->ne[0];
            const int64_t       n_blk  = n_embd / qk;
            const size_t        off    = ggml_row_size(k->type, k->ne[0] - n_embd); // the pooled key ends the row, see kpool_access
            rows.resize(ggml_nbytes(k));
            qs.resize(ggml_nbytes(kcmp[il].qs));
            ggml_backend_tensor_get(k,           rows.data(), 0, rows.size());
            ggml_backend_tensor_get(kcmp[il].qs, qs.data(),   0, qs.size());
            if (kcmp[il].d != nullptr) {
                d.resize(ggml_nbytes(kcmp[il].d));
                ggml_backend_tensor_get(kcmp[il].d, d.data(), 0, d.size());
            }
            for (size_t slot = 0; slot < st.rec_cell.size(); ++slot) {
                const int32_t c = st.rec_cell[slot];
                if (c < 0 || st.rec_stamp[slot] != st.cell_stamp[c]) {
                    continue;
                }
                ++n_ok;
                const uint8_t * row = rows.data() + (size_t) c*k->nb[1] + off;
                if (k->type == GGML_TYPE_F16) {
                    const size_t bytes = ggml_row_size(k->type, n_embd);
                    n_bad += std::memcmp(row, qs.data() + slot*bytes, bytes) != 0;
                    continue;
                }
                // groups of 4 slots, see ggml_qwen4_try_qsa_indexer_kcmp
                const size_t g = slot >> 2;
                const size_t j = slot & 3;
                bool same = true;
                for (int64_t b = 0; b < n_blk && same; ++b) {
                    const uint8_t * blk = row + b*(sizeof(ggml_fp16_t) + qk);
                    same = std::memcmp(blk, d.data() + (g*4*n_blk + b*4 + j)*sizeof(ggml_fp16_t), sizeof(ggml_fp16_t)) == 0;
                    for (int64_t i = 0; i < qk && same; i += 4) {
                        same = std::memcmp(blk + sizeof(ggml_fp16_t) + i, qs.data() + g*4*n_embd + (b*qk + i)*4 + j*4, 4) == 0;
                    }
                }
                n_bad += !same;
            }
        }
    }
    if (n_checked) {
        *n_checked = n_ok;
    }
    return n_bad;
}

llama_memory_context_ptr llama_memory_hybrid_idx::init_batch(llama_batch_allocr & balloc, uint32_t n_ubatch, bool embd_all) {
    // note: repeats llama_memory_hybrid::init_batch, as the indexer needs the attention slot infos that the base context hides
    do {
        balloc.split_reset();

        // follow the recurrent pattern for creating the ubatch splits
        std::vector<llama_ubatch> ubatches;

        while (true) {
            llama_ubatch ubatch;

            if (embd_all) {
                // if all tokens are output, split by sequence
                ubatch = balloc.split_seq(n_ubatch);
            } else {
                // Use non-sequential split when KV cache is unified (needed for hellaswag/winogrande/multiple-choice)
                const bool unified = (get_mem_attn()->get_n_stream() == 1);

                // [TAG_RECURRENT_ROLLBACK_SPLITS]
                // the trailing (1 + n_rs_seq) tokens of each seq must stay in the same ubatch
                //   so that the rollback snapshots remain valid
                const uint32_t n_rs_seq = get_mem_recr()->n_rs_seq;

                ubatch = balloc.split_equal(n_ubatch, !unified, n_rs_seq > 0 ? n_rs_seq + 1 : 0);
            }

            if (ubatch.n_tokens == 0) {
                break;
            }

            ubatches.push_back(std::move(ubatch)); // NOLINT
        }

        if (balloc.get_n_used() < balloc.get_n_tokens()) {
            // failed to find a suitable split
            break;
        }

        // prepare the recurrent batches first
        if (!get_mem_recr()->prepare(ubatches)) {
            // TODO: will the recurrent cache be in an undefined context at this point?
            LLAMA_LOG_ERROR("%s: failed to prepare recurrent ubatches\n", __func__);
            return std::make_unique<llama_memory_hybrid_idx_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
        }

        // prepare the attention cache
        auto heads_attn = get_mem_attn()->prepare(ubatches);
        if (heads_attn.empty()) {
            LLAMA_LOG_ERROR("%s: failed to prepare attention ubatches\n", __func__);
            return std::make_unique<llama_memory_hybrid_idx_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
        }

        // the indexer uses the attention cache's slot layout; a separate one can drift from it
        llama_kv_cache::slot_info_vec_t heads_idx;
        if (mem_idx) {
            heads_idx = heads_attn;
        }

        return std::make_unique<llama_memory_hybrid_idx_context>(
                this, std::move(heads_attn), std::move(heads_idx), std::move(ubatches));
    } while(false);

    return std::make_unique<llama_memory_hybrid_idx_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
}

llama_memory_context_ptr llama_memory_hybrid_idx::init_full() {
    return std::make_unique<llama_memory_hybrid_idx_context>(this);
}

std::vector<llama_memory_reserve> llama_memory_hybrid_idx::init_full_alt() {
    // the recurrent topologies of the base (llama_memory_hybrid::push_recr_alt), then the shallow state of n_seq_max sequences and the
    // shallow states of those topologies
    std::vector<llama_memory_reserve> res = llama_memory_hybrid::init_full_alt();
    if (mem_idx && get_kpool_budget() > 0) {
        const bool one = !res.empty();
        res.push_back({ std::make_unique<llama_memory_hybrid_idx_context>(this, true), 0 });
        if (one) {
            push_recr_alt(res, [this](bool one_seq) { return std::make_unique<llama_memory_hybrid_idx_context>(this, true, one_seq); });
        }
        // qwen4.qsa_tok: the class-F topologies, one sequence each, their class and list mode pinned by the state
        if (qsa_tok_rsv) {
            const llama_qsa_tok_reserve_shape s = get_qsa_tok_reserve_shape();
            for (const auto & alt : llama_qsa_tok_reserve_list(s)) {
                res.push_back({ std::make_unique<llama_memory_hybrid_idx_context>(this, alt), 1, alt.n_tokens,
                        llama_qsa_tok_reserve_outputs(s, alt) });
            }
        }
    }
    return res;
}

llama_memory_context_ptr llama_memory_hybrid_idx::init_full_one_seq() {
    return std::make_unique<llama_memory_hybrid_idx_context>(this, false, true);
}

void llama_memory_hybrid_idx::set_qsa_tok_reserve(bool mtp, uint32_t n_tokens, uint32_t n_outputs_max) {
    qsa_tok_rsv     = n_tokens > 0;
    qsa_tok_rsv_mtp = mtp;
    qsa_tok_rsv_t   = n_tokens;
    qsa_tok_rsv_out = n_outputs_max;
}

std::pair<uint32_t, uint32_t> llama_memory_hybrid_idx::kv_window(uint32_t lo, uint32_t hi, uint32_t full) const {
    if (hi > lo) {
        // Preserve the alignment of the K/V views, including a window shifted back at the end of the cache.
        const uint32_t size = mem_idx->get_size();
        const uint32_t align = get_kv_win_align();
        uint32_t c0 = lo - lo % align;
        const uint32_t n = mem_idx->get_n_kv_pad(hi - c0);
        if (c0 > size - n) {
            c0 = size - n;
            c0 -= c0 % align;
        }
        if (n < full && c0 + n >= hi) {
            return { c0, n };
        }
    }
    return { 0, full };
}

uint32_t llama_memory_hybrid_idx::get_kpool_dense_n_kv() const {
    const uint32_t kpool = get_kpool();
    if (kpool == 0) {
        return 0;
    }
    const uint64_t n = (uint64_t) kpool*get_kpool_budget() + (uint64_t) get_mem_attn()->get_n_seq_max()*(kpool - 1);
    return get_mem_attn()->get_n_kv_pad((uint32_t) std::min<uint64_t>(n, get_mem_attn()->get_size()));
}

llama_memory_context_ptr llama_memory_hybrid_idx::init_update(llama_context * lctx, bool optimize) {
    return std::make_unique<llama_memory_hybrid_idx_context>(this, lctx, optimize);
}

void llama_memory_hybrid_idx::clear(bool data) {
    llama_memory_hybrid::clear(data);

    if (mem_idx) {
        mem_idx->clear(data);
        mem_idx_stale_set(-1, 0);
    }

    kcmp_invalidate();
}

// A pooled key is only valid while the grouping that produced it holds. Grouping is sequence relative,
// so an edit at p0 leaves every pool that ends before p0 alone.
void llama_memory_hybrid_idx::mem_idx_stale_set(llama_seq_id seq_id, llama_pos p0) {
    p0 = std::max<llama_pos>(p0, 0);

    if (seq_id < 0) {
        for (auto & p : mem_idx_stale) {
            p = std::min(p, p0);
        }

        return;
    }

    GGML_ASSERT(seq_id < (llama_seq_id) LLAMA_MAX_SEQ);

    mem_idx_stale[seq_id] = std::min(mem_idx_stale[seq_id], p0);
}

// An edit at or below the first position moves pos_min, which regroups the whole sequence.
llama_pos llama_memory_hybrid_idx::mem_idx_stale_pos(llama_seq_id seq_id, llama_pos p0) const {
    if (seq_id < 0 || p0 <= mem_idx->seq_pos_min(seq_id)) {
        return 0;
    }

    return p0;
}

llama_pos llama_memory_hybrid_idx::seq_pos_last(llama_seq_id seq_id) const {
    llama_pos res = std::max(get_mem_attn()->seq_pos_max(seq_id), get_mem_recr()->seq_pos_max(seq_id));
    if (mem_idx) {
        res = std::max(res, mem_idx->seq_pos_max(seq_id));
    }

    return res;
}

// The pooled key of an order pool lives in the row of its last member (the rep), one row per cell. Sequences that share cells (a whole
// seq_cp into an empty sequence) start with the same pools; appending cells and removing a suffix keep the pools of the common cells.
// Two ways give them other members for one rep: a token of several sequences after their cells differ, and a new cell of a sequence
// that sorts before one of its common cells (M-RoPE embedding rows at the last position that take a lower free cell). Both are refused;
// a text call (positions after the last one) is only compared by its positions.
const char * llama_memory_hybrid_idx::batch_refusal(const llama_batch & batch) const {
    if (!mem_idx || get_kpool() == 0 || !get_kpool_by_order()) {
        return nullptr;
    }

    llama_pos pos_min[LLAMA_MAX_SEQ];
    std::fill(pos_min, pos_min + LLAMA_MAX_SEQ, std::numeric_limits<llama_pos>::max());

    for (int32_t i = 0; i < batch.n_tokens; ++i) {
        if (batch.n_seq_id[i] > 1) {
            return "a token of several sequences (order pools need one sequence per token)";
        }
        const llama_seq_id s = batch.seq_id[i][0];
        pos_min[s] = std::min(pos_min[s], batch.pos[i]);
    }

    for (llama_seq_id s = 0; s < LLAMA_MAX_SEQ; ++s) {
        if (pos_min[s] == std::numeric_limits<llama_pos>::max() || pos_min[s] > mem_idx->seq_pos_max(s)) {
            continue;
        }
        // a new cell at pos_min[s] can sort before the cells of s from that position on: none of them may be shared
        const llama_kv_cells & cells = mem_idx->get_cells(s);
        const auto & sp = cells.seq_pos_get(s);
        for (auto it = sp.rbegin(); it != sp.rend() && it->first >= pos_min[s]; ++it) {
            if (cells.seq_count(it->second) > 1) {
                return "a sequence that shares cells with another one gets a cell that does not sort after them";
            }
        }
    }

    return nullptr;
}

// The pools of each sequence as kpool_layout_update() groups them (its cells in (position, cell) order, consecutive groups from the
// first), keyed by (stream, rep): batch_refusal() keeps two sequences from such a conflict, but a whole state written before it can
// hold one, and the whole reader puts back every cell with all its owners
std::string llama_memory_hybrid_idx::shared_rep_conflict() const {
    if (!mem_idx || get_kpool() == 0 || !get_kpool_by_order()) {
        return {};
    }

    const uint32_t kpool = get_kpool();

    std::map<std::pair<uint32_t, uint32_t>, std::pair<llama_seq_id, std::vector<uint32_t>>> pools;
    std::vector<uint32_t> order;

    for (llama_seq_id s = 0; s < (llama_seq_id) mem_idx->get_n_seq_max(); ++s) {
        const uint32_t         strm  = mem_idx->get_stream(s);
        const llama_kv_cells & cells = mem_idx->get_cells(s);

        order.clear();
        for (const auto & pc : cells.seq_pos_get(s)) {
            order.push_back(pc.second);
        }

        for (size_t j = 0; j + kpool <= order.size(); j += kpool) {
            // only a rep that another sequence holds too can end a pool of that sequence
            if (cells.seq_count(order[j + kpool - 1]) < 2) {
                continue;
            }
            std::vector<uint32_t> members(order.begin() + j, order.begin() + j + kpool);
            const auto key = std::make_pair(strm, members.back());
            const auto it  = pools.find(key);
            if (it == pools.end()) {
                pools.emplace(key, std::make_pair(s, std::move(members)));
            } else if (it->second.second != members) {
                return format("sequences %d and %d have pools that end on cell %u of stream %u with other members",
                        it->second.first, s, key.second, key.first);
            }
        }
    }

    return {};
}

bool llama_memory_hybrid_idx::seq_holds(llama_seq_id seq_id, llama_pos p0, llama_pos p1) const {
    const auto holds = [&](const llama_kv_cache * kv) {
        const auto & sp = kv->get_cells(seq_id).seq_pos_get(seq_id);
        const auto it = sp.lower_bound({ p0, 0 });
        return it != sp.end() && it->first < p1;
    };

    // the recurrent cache keeps the cell of the last position of a sequence
    const llama_pos pos_min_recr = get_mem_recr()->seq_pos_min(seq_id);
    const llama_pos pos_max_recr = get_mem_recr()->seq_pos_max(seq_id);
    const bool holds_recr = (pos_min_recr >= p0 && pos_min_recr < p1) || (pos_max_recr >= p0 && pos_max_recr < p1);

    return holds(get_mem_attn()) || (mem_idx && holds(mem_idx.get())) || holds_recr;
}

bool llama_memory_hybrid_idx::seq_rm(llama_seq_id seq_id, llama_pos p0, llama_pos p1) {
    if (rm_refuse_test != 0) {
        rm_test_calls++;
        if (rm_refuse_test == 2) {
            throw std::runtime_error("seq_rm test hook: a removal that throws");
        }
        return false;
    }

    // qwen4exp: only a suffix or all of a sequence can go, checked before any cache changes. The sequences of a seq_cp share
    // cells and the pooled keys in them, so a middle edit of one re-pools a shared key with other members; the recurrent state
    // keeps the middle tokens. A range with no position of the sequence (empty, in a hole, or after the last position of a
    // sequence with cells) removes nothing and changes nothing; an empty sequence still takes the calls below. A suffix still
    // meets the rollback limits of the recurrent cache below. The recurrent cache refuses seq_id < 0 (no wildcard) and an id
    // out of range itself
    if (rm_suffix_only && seq_id >= 0 && (uint32_t) seq_id < get_mem_attn()->get_n_seq_max()) {
        const llama_pos pos_last = seq_pos_last(seq_id);
        if (pos_last >= 0 && std::max<llama_pos>(p0, 0) > pos_last) {
            return true;
        }
        if (p1 >= 0 && p1 <= pos_last) {
            if (!seq_holds(seq_id, std::max<llama_pos>(p0, 0), p1)) {
                return true;
            }
            LLAMA_LOG_ERROR("%s: seq %d [%d, %d) refused: qwen4exp removes only a suffix or the whole sequence (last position %d)\n",
                    __func__, seq_id, p0, p1, pos_last);
            return false;
        }
    }

    // same order as llama_memory_hybrid::seq_rm: the recurrent cache can refuse, so try it first
    if (!get_mem_recr()->seq_rm(seq_id, p0, p1)) {
        return false;
    }

    if (mem_idx) {
        const llama_pos stale = mem_idx_stale_pos(seq_id, p0);
        mem_idx->seq_rm(seq_id, p0, p1);
        mem_idx_stale_set(seq_id, stale);
    }

    return get_mem_attn()->seq_rm(seq_id, p0, p1);
}

void llama_memory_hybrid_idx::seq_cp(llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) {
    // only whole sequences are copied: the recurrent state ignores the range, and a shared cell holds a single pool grouping
    GGML_ASSERT(p0 <= 0 && p1 < 0 && "partial seq_cp is not supported");
    // order pools rank the cells of a sequence by position, then by cell: a copy into a sequence with cells of its own gives it
    // two cells at one position, and the cell index then decides its pools
    const bool by_order = mem_idx && get_kpool() > 0 && get_kpool_by_order();
    GGML_ASSERT((!by_order || seq_pos_last(seq_id_dst) < 0) && "seq_cp into a non-empty sequence is not supported with order pools");

    llama_memory_hybrid::seq_cp(seq_id_src, seq_id_dst, p0, p1);

    if (mem_idx) {
        mem_idx->seq_cp(seq_id_src, seq_id_dst, p0, p1);
        // a whole sequence copy gives the destination the source's pools, rep rows included: the source keeps its
        // pooled keys, the destination rebuilds its layout and re-pools into the same rows
        mem_idx_stale_set(seq_id_dst, 0);
    }
}

void llama_memory_hybrid_idx::seq_keep(llama_seq_id seq_id) {
    llama_memory_hybrid::seq_keep(seq_id);

    if (mem_idx) {
        mem_idx->seq_keep(seq_id);
        // every other sequence loses its cells, so their layouts must rebuild
        mem_idx_stale_set(-1, 0);
    }
}

void llama_memory_hybrid_idx::seq_add(llama_seq_id seq_id, llama_pos p0, llama_pos p1, llama_pos shift) {
    llama_memory_hybrid::seq_add(seq_id, p0, p1, shift);

    if (mem_idx) {
        // a negative shift moves the cells below p0, so they regroup as well
        const llama_pos stale = mem_idx_stale_pos(seq_id, shift < 0 ? p0 + shift : p0);
        mem_idx->seq_add(seq_id, p0, p1, shift);
        mem_idx_stale_set(seq_id, stale);
    }
}

void llama_memory_hybrid_idx::seq_div(llama_seq_id seq_id, llama_pos p0, llama_pos p1, int d) {
    llama_memory_hybrid::seq_div(seq_id, p0, p1, d);

    if (mem_idx) {
        mem_idx->seq_div(seq_id, p0, p1, d);
        mem_idx_stale_set(seq_id, 0);
    }
}

std::map<ggml_backend_buffer_type_t, size_t> llama_memory_hybrid_idx::memory_breakdown() const {
    std::map<ggml_backend_buffer_type_t, size_t> mb = llama_memory_hybrid::memory_breakdown();

    if (mem_idx) {
        for (const auto & buft_size : mem_idx->memory_breakdown()) {
            mb[buft_size.first] += buft_size.second;
        }
    }

    for (const auto & buft_size : kcmp_bufs.memory_breakdown()) {
        mb[buft_size.first] += buft_size.second;
    }

    return mb;
}

namespace {

// qwen4.kpool_persist: the record in front of the indexer section, see llama_memory_hybrid_idx::state_write
// a state without it starts that section with the n_stream of the indexer cache, which is never this value
constexpr uint32_t KPOOL_PERSIST_MAGIC   = 0x50504b51; // "QKPP"
constexpr uint32_t KPOOL_PERSIST_VERSION = 1;

// gives back the bytes read ahead of a section, then reads on from io
class llama_io_read_replay : public llama_io_read_i {
public:
    llama_io_read_replay(llama_io_read_i & io, const void * data, size_t size) : io(io), data((const uint8_t *) data), size(size) {}

    void read(void * dst, size_t n) override {
        const size_t k = std::min(n, size - off);
        if (k > 0) {
            memcpy(dst, data + off, k);
            off += k;
        }
        if (n > k) {
            io.read((uint8_t *) dst + k, n - k);
        }
    }

    void read_tensor(ggml_tensor * tensor, size_t offset, size_t n) override {
        GGML_ASSERT(off == size);
        io.read_tensor(tensor, offset, n);
    }

    void discard() override {
        io.discard();
    }

    size_t n_bytes() override {
        return io.n_bytes() - (size - off);
    }

private:
    llama_io_read_i & io;
    const uint8_t   * data;
    const size_t      size;
    size_t            off = 0;
};

}

// The pools of seq_id that end before this position hold the pooled key of their members in the row of their last member:
// each ubatch pools the pools it completes, an edit stales the pools from the edited position on until the next ubatch.
// The position also stops at the first cell that another sequence shares, as its row can carry a pooled key of that sequence's
// pools, and at the first position that two cells share (M-RoPE images): such cells are grouped by cell index, which a restore can change.
// A position after the last one of the sequence means every pool, as no pool ends there: it is written as the last position + 1 (0 for
// an empty sequence), so the record does not depend on what cleared the mark (the first ubatch of any call clears every mark).
llama_pos llama_memory_hybrid_idx::kpool_valid_pos(llama_seq_id seq_id) const {
    llama_pos res = mem_idx_stale[seq_id];

    const auto & cells = mem_idx->get_cells(seq_id);
    llama_pos prev = -1;
    for (const auto & [pos, cell] : cells.seq_pos_get(seq_id)) {
        if (pos >= res) {
            break;
        }
        if (pos == prev || cells.seq_count(cell) > 1) {
            res = pos;
            break;
        }
        prev = pos;
    }

    return kpool_valid_canon(res, mem_idx->seq_pos_max(seq_id));
}

// magic, version, size of the rest, then kpool, key size, row size, order mode, n, and n (sequence, valid position) pairs
void llama_memory_hybrid_idx::kpool_persist_write(llama_io_write_i & io, llama_seq_id seq_id) const {
    const uint32_t n = seq_id < 0 ? mem_idx->get_n_seq_max() : 1;

    const uint32_t hdr[] = {
        KPOOL_PERSIST_MAGIC, KPOOL_PERSIST_VERSION, (uint32_t) (5*sizeof(uint32_t) + n*2*sizeof(int32_t)),
        get_kpool(), hparams_idx.indexer_head_size, hparams_idx.n_embd_head_k_full, (uint32_t) get_kpool_by_order(), n,
    };
    io.write(hdr, sizeof(hdr));

    for (uint32_t i = 0; i < n; ++i) {
        const llama_seq_id s   = seq_id < 0 ? (llama_seq_id) i : seq_id;
        const llama_pos    pos = kpool_valid_pos(s);
        io.write(&s,   sizeof(s));
        io.write(&pos, sizeof(pos));
    }
}

// after the magic: false if the record does not fit this cache, the restore re-pools then
bool llama_memory_hybrid_idx::kpool_persist_read(llama_io_read_i & io, kpool_valid_t & valid) const {
    uint32_t version = 0;
    uint32_t size    = 0;
    io.read(&version, sizeof(version));
    io.read(&size,    sizeof(size));
    // another version is skipped, so it can grow
    if (size > (1u << 20)) {
        throw std::runtime_error("invalid k-pool record in the indexer state");
    }
    // an empty record has nothing to skip (and an empty buffer no data to read into)
    if (size == 0) {
        return false;
    }

    std::vector<uint8_t> buf(size);
    io.read(buf.data(), buf.size());

    uint32_t hdr[5];
    if (version != KPOOL_PERSIST_VERSION || size < sizeof(hdr)) {
        return false;
    }
    memcpy(hdr, buf.data(), sizeof(hdr));

    const uint32_t n = hdr[4];
    if (hdr[0] != get_kpool() || hdr[1] != hparams_idx.indexer_head_size || hdr[2] != hparams_idx.n_embd_head_k_full ||
            hdr[3] != (uint32_t) get_kpool_by_order() || n > LLAMA_MAX_SEQ || size != sizeof(hdr) + n*2*sizeof(int32_t)) {
        return false;
    }

    valid.resize(n);
    for (uint32_t i = 0; i < n; ++i) {
        memcpy(&valid[i].first,  buf.data() + sizeof(hdr) + (2*i + 0)*sizeof(int32_t), sizeof(int32_t));
        memcpy(&valid[i].second, buf.data() + sizeof(hdr) + (2*i + 1)*sizeof(int32_t), sizeof(int32_t));
    }

    return true;
}

void llama_memory_hybrid_idx::state_write(llama_io_write_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) const {
    llama_memory_hybrid::state_write(io, seq_id, flags);

    // [TAG_HYBRID_IDX_STATE] the indexer section goes last, so it is a pure suffix: an old reader stops early instead of misparsing it
    if (mem_idx) {
        // qwen4.kpool_persist: which pooled keys of the rows that follow are valid
        // a partial state (speculative checkpoint) carries no record, it is restored as before
        if (kpool_persist && !(flags & LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY)) {
            kpool_persist_write(io, seq_id);
        }
        mem_idx->state_write(io, seq_id, flags);
    }
}

void llama_memory_hybrid_idx::state_read(llama_io_read_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) {
    // note: repeats llama_memory_hybrid::state_read
    // the indexer needs the attention cache's cells, and a half-failed restore must leave all three caches alike

    // [TAG_HYBRID_IDX_SINFO]
    // the indexer restore adopts the attention cache's layout instead of searching for cells of its own
    // two find_slot calls agree only while both caches see the same occupancy, which a restore cannot promise
    llama_kv_cache::slot_info_vec_t sinfos_attn;

    try {
        // the indexer cache has the SWA type of the attention cache, so both read the same partial state
        get_mem_attn()->state_read_sinfo(io, seq_id, flags, mem_idx ? &sinfos_attn : nullptr, nullptr);

        get_mem_recr()->state_read(io, seq_id, flags);

        // [TAG_HYBRID_IDX_STATE] must mirror the write order in state_write
        if (mem_idx) {
            // qwen4.kpool_persist: the record, if the state has one, see state_write
            kpool_valid_t valid;
            bool has_valid = false;
            if (flags & LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) {
                mem_idx->state_read_sinfo(io, seq_id, flags, nullptr, &sinfos_attn);
            } else {
                uint32_t head = 0;
                io.read(&head, sizeof(head));
                if (head == KPOOL_PERSIST_MAGIC) {
                    has_valid = kpool_persist_read(io, valid);
                    mem_idx->state_read_sinfo(io, seq_id, flags, nullptr, &sinfos_attn);
                } else {
                    llama_io_read_replay io_idx(io, &head, sizeof(head));
                    mem_idx->state_read_sinfo(io_idx, seq_id, flags, nullptr, &sinfos_attn);
                }
            }
            // a whole state written before batch_refusal() can hold pools of two sequences on one rep with other members: refused
            // (the catch below leaves the memory empty, as for any failed read)
            if (seq_id < 0) {
                const std::string why = shared_rep_conflict();
                if (!why.empty()) {
                    throw std::runtime_error("the state is refused: " + why);
                }
            }

            // a restore that rewrites cells does it behind the pool layout's back
            // (a PARTIAL_ONLY restore reads no cells and leaves sinfos_attn empty)
            if (!sinfos_attn.empty()) {
                kpool_restored(seq_id, has_valid ? &valid : nullptr, sinfos_attn);
                kcmp_invalidate();
            }
        }

    } catch (...) {
        // a half-restored context is the one state the indexer cannot fix by itself: attention holds new cells, the indexer old ones
        // drop what was being restored from all of them, which is a state they do agree on.
        state_drop(seq_id);

        throw;
    }
}

void llama_memory_hybrid_idx::state_drop(llama_seq_id seq_id) {
    // dropped directly, not via seq_rm: the recurrent cache may refuse it and then only the other two get cleared
    if (seq_id < 0) {
        clear(true);

        return;
    }

    get_mem_attn()->state_clear(seq_id);
    get_mem_recr()->seq_rm(seq_id, -1, -1);

    if (mem_idx) {
        mem_idx->state_clear(seq_id);
        mem_idx_stale_set(seq_id, 0);
    }

    kcmp_invalidate();
}

llama_kv_cache * llama_memory_hybrid_idx::get_mem_idx() const {
    return mem_idx.get();
}

bool llama_memory_hybrid_idx::seq_ends_at(llama_seq_id seq_id, llama_pos pos_end) const {
    return get_mem_attn()->seq_pos_max(seq_id) == pos_end && get_mem_recr()->seq_pos_max(seq_id) == pos_end &&
        (!mem_idx || mem_idx->seq_pos_max(seq_id) == pos_end);
}

//
// llama_memory_hybrid_idx_context
//

// streams in each ubatch's slot info, matching get_k/get_v's `ns`
static std::vector<uint32_t> llama_memory_hybrid_idx_ns(const llama_kv_cache::slot_info_vec_t & sinfos) {
    std::vector<uint32_t> res;
    res.reserve(sinfos.size());

    for (const auto & sinfo : sinfos) {
        res.push_back(sinfo.s1 - sinfo.s0 + 1);
    }

    return res;
}

// per ubatch the global cell of the indexer cache that cpy_k writes for its first token: row 0 of the k_idxs that
// llama_kv_cache::set_input_k_idxs fills, token 0 of the first stream of the slot info
static std::vector<int64_t> llama_memory_hybrid_idx_cell0(const llama_kv_cache * idx, const llama_kv_cache::slot_info_vec_t & sinfos) {
    std::vector<int64_t> res;
    if (idx == nullptr) {
        return res;
    }
    res.reserve(sinfos.size());

    for (const auto & sinfo : sinfos) {
        res.push_back(sinfo.strm.empty() || sinfo.idxs.empty() || sinfo.idxs[0].empty() ? -1 :
            (int64_t) sinfo.strm[0]*idx->get_size() + sinfo.idxs[0][0]);
    }

    return res;
}

// Which cells of a sequence make up which pool, for the whole cache.
struct llama_memory_hybrid_idx::kpool_layout {
    struct seq {
        llama_pos pos_min = 0;
        uint32_t  strm    = 0; // Stream holding this sequence's cells
        std::vector<std::pair<llama_pos, uint32_t>> cells; // Position and stream local cell pairs, sorted by position.
        std::vector<uint32_t> pools;

        // Where the pool scan stopped, so an append resumes instead of starting over.
        size_t j_next = 0;

        // the last update grouped the sequence again from scratch while it had a grouping: its pools can hold other cells now
        bool regrouped = false;

        // qwen4.kpool_inc: the input rows of the first tab_cell.size() pools, made when the pool was added
        // a pool keeps its cells while it exists, so these rows stay valid until the pool goes
        std::vector<int32_t>   tab_cell; // global cell of the pooled key (the last member)
        std::vector<int32_t>   tab_idx;  // the kpool stream local member cells
        size_t linear_idx = 0; // consecutive member cells at the head of tab_idx
        std::vector<llama_pos> tab_end;  // position of the last member
        uint32_t               tab_strm = 0;
    };

    std::array<seq, LLAMA_MAX_SEQ> seqs;

    uint32_t n_pool_real = 0;

    // qwen4.kpool_inc, per global cell: pools with a row in tab_cell that keep their pooled key there
    std::vector<uint32_t> rep_cnt;

    // qwen4.kpool_inc: the marking scratch of kpool_build_state, kept across batches (see kpool_state)
    mutable std::vector<uint32_t> rep_gen;
    mutable uint32_t generation = 0;
};

// Which pools of the layout the current ubatch must re-pool, in the layout's pool order.
struct llama_memory_hybrid_idx_context::kpool_state {
    std::vector<uint32_t> is_new;
    std::vector<uint32_t> rep_gen; // per global cell, the generation that last marked a pool with that rep
    uint32_t generation = 0;

    // qwen4.kpool_inc: the new pools as (sequence, pool) in layout order, is_new and rep_gen stay empty
    bool inc = false;
    std::vector<std::pair<llama_seq_id, uint32_t>> new_pools;

    uint32_t n_pool_real = 0;
    uint32_t n_pool_ub   = 0; // pools of the ubatch's sequences, the only ones the indexer scores
    uint32_t n_new       = 0;
    uint32_t n_new_g     = 1; // graph size of the new pool list, stable across decode steps unless the cache is (nearly) full
    std::vector<int64_t> pad; // the empty global cell of each padded entry, n_new_g - n_new of them
    bool     strict_pos_ub = false; // every sequence in ubatch has strictly increasing 1D positions

    // qwen4.qsa_kv_window: the window of the cells of the ubatch's sequences, win_n 0 when it is not narrower than n_kv
    uint32_t win_c0 = 0;
    uint32_t win_n  = 0;

    // see get_kpool_nv_max and kpool_one_owner; a reserve state keeps these values
    uint32_t nv_max    = UINT32_MAX;
    bool     one_owner = false;

    // qwen4.qsa_tok: the class pin of a reserve state of a class-F topology, see kpool_reserve_pin
    llama_qsa_tok_pin pin = LLAMA_QSA_TOK_PIN_NONE;
};

namespace {

// The last padded pool is always unused.
uint32_t kpool_pad(uint32_t n_pool) {
    return llama_kpool_pad(n_pool);
}

// The pools the cells of the cache can hold: a pool is kpool cells of one stream, and the pools of one sequence do not
// share cells. In a unified cache the sequences share the cells of the one stream, so their pools together stay within
// this bound while no two sequences hold the same cell (a seq_cp, or a token decoded for several sequences, can make the
// per-sequence lists longer; such a graph is larger than the reserve and ggml-alloc grows the buffer for it).
uint32_t kpool_n_pool_cells(const llama_kv_cache * idx, uint32_t kpool) {
    const uint64_t n = uint64_t(idx->get_size() / kpool) * idx->get_n_stream();
    GGML_ASSERT(n <= UINT32_MAX - 64);
    return (uint32_t) n;
}

// Rank of (pos, cell) in a sequence's cells sorted by position then cell, or -1 when absent.
// In order mode the rank alone places a token: cells sharing a position (M-RoPE images) have distinct ranks.
int64_t kpool_rank(const std::vector<std::pair<llama_pos, uint32_t>> & cells, llama_pos pos, uint32_t cell) {
    auto it = std::lower_bound(cells.begin(), cells.end(), std::make_pair(pos, cell));
    return it != cells.end() && it->second == cell && it->first == pos ? it - cells.begin() : -1;
}

using kpool_layout = llama_memory_hybrid_idx::kpool_layout;

// qwen4.kpool_inc: drop the input rows of the pools from n on
void kpool_tab_drop(kpool_layout & lay, kpool_layout::seq & sq, size_t n, uint32_t kpool) {
    if (n >= sq.tab_cell.size()) {
        return;
    }
    for (size_t i = n; i < sq.tab_cell.size(); ++i) {
        GGML_ASSERT(lay.rep_cnt[sq.tab_cell[i]] > 0);
        --lay.rep_cnt[sq.tab_cell[i]];
    }
    sq.tab_cell.resize(n);
    sq.tab_idx.resize(n*kpool);
    sq.linear_idx = std::min(sq.linear_idx, sq.tab_idx.size());
    sq.tab_end.resize(n);
}

// qwen4.kpool_inc: make the input rows of the pools that have none yet
void kpool_tab_grow(kpool_layout & lay, kpool_layout::seq & sq, uint32_t kpool, uint32_t kv_size, size_t n_cells) {
    if (lay.rep_cnt.size() != n_cells) {
        GGML_ASSERT(lay.rep_cnt.empty());
        lay.rep_cnt.assign(n_cells, 0);
    }
    GGML_ASSERT(sq.tab_cell.empty() || sq.tab_strm == sq.strm);
    sq.tab_strm = sq.strm;
    for (size_t i = sq.tab_cell.size(); i < sq.pools.size(); ++i) {
        const uint32_t j   = sq.pools[i];
        const size_t   rep = (size_t) sq.strm*kv_size + sq.cells[j + kpool - 1].second;
        GGML_ASSERT(rep < n_cells && rep <= INT32_MAX);
        sq.tab_cell.push_back((int32_t) rep);
        for (uint32_t k = 0; k < kpool; ++k) {
            const int32_t cell = (int32_t) sq.cells[j + k].second;
            if (sq.linear_idx == sq.tab_idx.size() && (sq.tab_idx.empty() || int64_t(sq.tab_idx.back()) + 1 == cell)) {
                ++sq.linear_idx;
            }
            sq.tab_idx.push_back(cell);
        }
        sq.tab_end.push_back(sq.cells[j + kpool - 1].first);
        ++lay.rep_cnt[rep];
    }
}

}

llama_memory_hybrid_idx::~llama_memory_hybrid_idx() = default;

const llama_memory_hybrid_idx::kpool_layout & llama_memory_hybrid_idx::kpool_layout_get() const {
    GGML_ASSERT(kpool_lay != nullptr);

    return *kpool_lay;
}

// Pools are fixed by the positions relative to the sequence's first one, so the layout survives a plain
// append. A sequence edit can regroup them, and mem_idx_stale tells us it happened.
const llama_memory_hybrid_idx::kpool_layout & llama_memory_hybrid_idx::kpool_layout_update(bool tables) {
    GGML_ASSERT(mem_idx != nullptr);

    if (!kpool_lay) {
        kpool_lay = std::make_unique<kpool_layout>();
    }

    auto & lay = *kpool_lay;

    const uint32_t kpool       = get_kpool();
    const uint32_t n_stream_kv = mem_idx->get_n_stream();
    const bool     unified     = n_stream_kv == 1;

    lay.n_pool_real = 0;

    for (llama_seq_id s = 0; s < LLAMA_MAX_SEQ; ++s) {
        auto & sq = lay.seqs[s];

        // a non unified cache gives each sequence its own stream, with stream local cell indices
        if (!unified && s >= (llama_seq_id) n_stream_kv) {
            kpool_tab_drop(lay, sq, 0, kpool);
            sq = kpool_layout::seq();
            continue;
        }

        const auto & cells = mem_idx->get_cells(unified ? 0 : s);
        const auto & sp    = cells.seq_pos_get(s);

        sq.strm = unified ? 0 : mem_idx->get_stream(s);
        if (sq.tab_strm != sq.strm) {
            kpool_tab_drop(lay, sq, 0, kpool);
        }

        // an append (POS_CLEAN) or an edit after pos_min keeps every cell and pool before the stale position
        // speculative decoding edits the end of the sequence on each rejected draft, a full rebuild there costs O(n_ctx) per step
        const llama_pos stale = mem_idx_stale[s];
        const bool had  = !sq.cells.empty();
        bool       keep = had && !sp.empty() && sq.pos_min == sp.begin()->first && stale > sq.pos_min;
        if (keep) {
            if (stale != POS_CLEAN) {
                const auto cut = std::lower_bound(sq.cells.begin(), sq.cells.end(), std::make_pair(stale, uint32_t(0)));
                sq.cells.erase(cut, sq.cells.end());
                while (!sq.pools.empty() && sq.pools.back() + kpool > sq.cells.size()) {
                    sq.pools.pop_back();
                }
                kpool_tab_drop(lay, sq, sq.pools.size(), kpool);
                sq.j_next = sq.pools.empty() ? 0 : sq.pools.back() + kpool;
            }
            auto it = stale == POS_CLEAN ? sp.upper_bound(sq.cells.back()) : sp.lower_bound(std::make_pair(stale, uint32_t(0)));
            for (; it != sp.end(); ++it) {
                sq.cells.push_back(*it);
            }
            keep = sq.cells.size() == sp.size();
        }

        // a new sequence, an edit at or before pos_min, or cells that do not match: group the whole sequence again
        // cells that do not match come without an edit when new cells sort before the last kept one (M-RoPE positions that two
        // cells share, the new cell with the lower index): the ranks after them move, and a pool can then hold none of the
        // ubatch's cells, so kpool_build_state re-pools every pool of a sequence grouped again (an edit marks them anyway)
        sq.regrouped = false;
        if (!keep) {
            sq.cells.assign(sp.begin(), sp.end());
            sq.pools.clear();
            kpool_tab_drop(lay, sq, 0, kpool);
            sq.j_next    = 0;
            sq.pos_min   = sp.empty() ? 0 : sp.begin()->first;
            sq.regrouped = had && !sp.empty();
        }

        // Pools start at the first valid token
        size_t j = sq.j_next;
        if (hparams_idx.indexer_kpool_by_order) {
            // consecutive cells in sequence order, whatever their positions
            for (; j + kpool <= sq.cells.size(); j += kpool) {
                sq.pools.push_back((uint32_t) j);
            }
        } else {
            while (j + kpool <= sq.cells.size()) {
                const llama_pos p0 = sq.cells[j].first;
                if ((p0 - sq.pos_min) % (llama_pos) kpool != 0) {
                    ++j;
                    continue;
                }
                bool ok = true;
                for (uint32_t k = 1; k < kpool; ++k) {
                    if (sq.cells[j + k].first != p0 + (llama_pos) k) {
                        ok = false;
                        break;
                    }
                }
                if (ok) {
                    sq.pools.push_back((uint32_t) j);
                    j += kpool;
                } else {
                    ++j;
                }
            }
        }
        sq.j_next = j;

        if (tables) {
            kpool_tab_grow(lay, sq, kpool, mem_idx->get_size(), (size_t) mem_idx->get_size()*n_stream_kv);
        }

        lay.n_pool_real += (uint32_t) sq.pools.size();
    }

    return lay;
}

// Without a usable record every pool of the restored sequences re-pools from their first position.
// qwen4.kpool_persist: the restored rows carry the pooled keys of the saved pools. The restored sequences regroup from scratch,
// as their cells have new indices, and only the pools from the valid position of the record on re-pool. The pools before it
// have one cell per position, so they group the same whatever cells the restore took (see kpool_valid_pos).
void llama_memory_hybrid_idx::kpool_restored(llama_seq_id seq_id, const kpool_valid_t * valid, const llama_kv_cache::slot_info_vec_t & sinfos) {
    const bool trace = ggml_kperf_trace(GGML_KPERF_QWEN4_KPOOL_PERSIST);

    const char * why = nullptr;
    if (!kpool_persist) {
        why = "off";
    } else if (valid == nullptr) {
        why = "the state has no usable record";
    } else if (seq_id >= 0 && valid->size() != 1) {
        why = "the record is not for one sequence";
    }

    // a restore of no cells leaves the sequence as it was
    bool any = false;
    for (const auto & sinfo : sinfos) {
        for (const auto & idxs : sinfo.idxs) {
            any = any || !idxs.empty();
        }
    }
    if (why == nullptr && seq_id >= 0 && !any) {
        why = "no cells restored";
    }

    if (why != nullptr) {
        if (trace && kpool_persist) {
            LLAMA_LOG_INFO("QWEN4_KPOOL_PERSIST_MISS seq %d: %s\n", seq_id, why);
        }
        mem_idx_stale_set(seq_id, 0);
        return;
    }

    const uint32_t kpool = get_kpool();
    for (llama_seq_id s = seq_id < 0 ? 0 : seq_id; s < (seq_id < 0 ? (llama_seq_id) LLAMA_MAX_SEQ : seq_id + 1); ++s) {
        llama_pos pos = 0;
        for (const auto & [vs, vp] : *valid) {
            if (seq_id >= 0 || vs == s) {
                pos = std::max<llama_pos>(vp, 0);
            }
        }
        if (kpool_lay) {
            auto & sq = kpool_lay->seqs[s];
            kpool_tab_drop(*kpool_lay, sq, 0, kpool);
            sq = kpool_layout::seq();
        }
        // all cells of the sequence were replaced, so its earlier edits no longer apply
        mem_idx_stale[s] = pos;
        if (trace && seq_id >= 0) {
            LLAMA_LOG_INFO("QWEN4_KPOOL_PERSIST_HIT seq %d valid_pos %d\n", s, pos);
        }
    }
    if (trace && seq_id < 0) {
        LLAMA_LOG_INFO("QWEN4_KPOOL_PERSIST_HIT seq -1 records %zu\n", valid->size());
    }
}

std::vector<uint8_t> llama_memory_hybrid_idx::kpool_pooled_rows(llama_seq_id seq_id, int32_t il) const {
    std::vector<uint8_t> res;
    if (!mem_idx || !kpool_lay || get_kpool() == 0) {
        return res;
    }

    const ggml_tensor * k      = mem_idx->get_k_storage(il);
    const int64_t       n_embd = hparams_idx.indexer_head_size;
    const size_t        off    = ggml_row_size(k->type, k->ne[0] - n_embd); // the pooled key ends the row, see kpool_access
    const size_t        n_row  = ggml_row_size(k->type, n_embd);
    const uint32_t      kpool  = get_kpool();

    std::vector<uint8_t> rows(ggml_nbytes(k));
    ggml_backend_tensor_get(k, rows.data(), 0, rows.size());

    const auto & sq = kpool_lay->seqs[seq_id];
    for (const uint32_t j : sq.pools) {
        const size_t rep = (size_t) sq.strm*mem_idx->get_size() + sq.cells[j + kpool - 1].second;
        const uint8_t * p = rows.data() + rep*k->nb[1] + off;
        res.insert(res.end(), p, p + n_row);
    }

    return res;
}

// Reserve, graph construction and reuse must agree even outside the decode thread's model scope.
static bool kpool_rows_one() {
    return ggml_kperf_on_for(GGML_KPERF_QWEN4_QSA_ROWS_ONE, "qwen4exp");
}

static uint32_t kpool_rows_min_t() {
    return ggml_kperf_on_for(GGML_KPERF_QWEN4_QSA_ROWS_FEW, "qwen4exp") ? 2u : LLAMA_KPOOL_ROWS_MIN_T;
}

llama_qsa_tok_reserve_shape llama_memory_hybrid_idx::get_qsa_tok_reserve_shape() const {
    llama_qsa_tok_reserve_shape s;
    if (!qsa_tok_rsv || !mem_idx || get_kpool() == 0) {
        return s;
    }
    s.mtp      = qsa_tok_rsv_mtp;
    s.rows_one = !s.mtp && kpool_rows_one();
    if (!s.mtp) {
        s.rows_min_t = kpool_rows_min_t();
    }
    s.n_tokens = qsa_tok_rsv_t;
    s.n_outputs_max = qsa_tok_rsv_out;
    // the group of qwen4.mtp_eh_pairs by the model's hc: an upper bound of the graphs (where the pairing is off, extra graphs only)
    s.eh_group = qsa_tok_rsv_mtp ? llama_qwen4_eh_group(hparams_idx.dsv4_hc_mult) : 0;
    s.n_kv     = mem_idx->get_size();
    // a window of a ubatch is padded as n_kv (llama_kv_cache::get_n_kv_pad); the cap is the gf4n window cap of the selector
    const uint32_t cap = (uint32_t) std::min<int64_t>(std::max<int64_t>(ggml_qwen4_qsa_tok_gf_max_kv(), 0), UINT32_MAX);
    s.n_kv_gf  = llama_qsa_tok_kv_below(cap, [this](uint32_t n) { return mem_idx->get_n_kv_pad(n); });
    if (s.n_kv_gf >= s.n_kv) {
        s.n_kv_gf = 0;
    }
    // the pools the cells of the cache can hold, as the reserve states size the lists
    s.n_pool   = kpool_n_pool_cells(mem_idx.get(), get_kpool());
    s.kpool    = get_kpool();
    s.top_k    = hparams_idx.indexer_top_k;
    s.q8       = get_mem_attn()->type_k() == GGML_TYPE_Q8_0 && get_mem_attn()->type_v() == GGML_TYPE_Q8_0;
    // the verification ubatches of the replay / few-token graph (0 without recurrent layers or rollback snapshots: an MTP draft context)
    s.rs_t_max = get_mem_recr()->has_layers() ? get_mem_recr()->rs_replay_t_max() : 0;
    return s;
}

llama_memory_hybrid_idx_context::llama_memory_hybrid_idx_context(llama_memory_status status) :
    llama_memory_hybrid_context(status) {}

llama_memory_hybrid_idx_context::llama_memory_hybrid_idx_context(llama_memory_hybrid_idx * mem, bool shallow, bool one_seq) :
    llama_memory_hybrid_idx_context(mem, shallow ? mem->get_kpool_dense_n_kv() : 0, shallow, one_seq, nullptr) {}

llama_memory_hybrid_idx_context::llama_memory_hybrid_idx_context(llama_memory_hybrid_idx * mem, const llama_qsa_tok_reserve_alt & alt) :
    llama_memory_hybrid_idx_context(mem, alt.n_kv, false, true, &alt) {}

llama_memory_hybrid_idx_context::llama_memory_hybrid_idx_context(
        llama_memory_hybrid_idx * mem, uint32_t n_kv_max, bool shallow, bool one_seq, const llama_qsa_tok_reserve_alt * alt) :
    llama_memory_hybrid_context(mem, n_kv_max, one_seq),
    mem(mem),
    // graph reservation walks a full context, and qwen4exp builds the sparse attention only when this is set
    // without it the reserved worst case is the dense graph, so ggml-alloc must grow the buffer on the first decode
    ns_ubatch(mem->get_mem_idx() == nullptr ?
        std::vector<uint32_t>() : std::vector<uint32_t>{ mem->get_mem_idx()->get_n_stream() }),
    ctx_idx(mem->get_mem_idx() == nullptr ? nullptr :
        new llama_kv_cache_context(mem->get_mem_idx(), n_kv_max)) {
    if (kpool_track()) {
        mem->kpool_layout_update();
        auto st = kpool_build_sizes();
        // the reserve sizes the pool lists by the cells, not by cells x sequences: in a unified cache that was
        // n_seq_max times the pools the cells can hold (at 524288 cells and 4 sequences a 1 GiB F32 re-pool gather)
        const uint32_t n_pool_max = kpool_n_pool_cells(mem->get_mem_idx(), mem->get_kpool());
        st.n_pool_real = std::max(st.n_pool_real, n_pool_max);
        st.n_pool_ub   = st.n_pool_real;
        st.n_new   = st.n_pool_real;
        st.n_new_g = std::max(st.n_new, 1u);
        // a shallow prompt: the pools of the ubatch's sequences fill the budget (the re-pool list stays at its worst case)
        if (shallow) {
            st.n_pool_ub     = std::min(st.n_pool_ub, mem->get_kpool_budget());
            st.strict_pos_ub = true;
        }
        // a class-F topology: the pools of its one sequence, and the pin of the class and the list mode of its graph
        if (alt != nullptr) {
            st.n_pool_ub = std::min(st.n_pool_ub, std::max<uint32_t>(alt->n_pool, 1u));
            st.pin       = alt->pin;
        }
        kpool_st = std::make_unique<kpool_state>(std::move(st));
        i_kpool  = 0;
    }
}

llama_memory_hybrid_idx_context::llama_memory_hybrid_idx_context(
        llama_memory_hybrid_idx * mem,
                  llama_context * lctx,
                           bool   optimize) :
    llama_memory_hybrid_context(mem, lctx, optimize),
    mem(mem),
    // update() applies a pending cross-stream seq_cp, else the copy keeps stale indexer keys
    ctx_idx(mem->get_mem_idx() == nullptr ? nullptr :
        mem->get_mem_idx()->init_update(lctx, optimize)),
    idx_update(ctx_idx && ctx_idx->get_status() == LLAMA_MEMORY_STATUS_SUCCESS) {}

llama_memory_hybrid_idx_context::llama_memory_hybrid_idx_context(
        llama_memory_hybrid_idx * mem,
                slot_info_vec_t   sinfos_attn,
                slot_info_vec_t   sinfos_idx,
      std::vector<llama_ubatch>   ubatches) :
    // note: the base copies the ubatches; ctx_idx gets a copy of its own
    llama_memory_hybrid_context(mem, std::move(sinfos_attn), ubatches),
    mem(mem),
    ns_ubatch(llama_memory_hybrid_idx_ns(sinfos_idx)),
    cell0_ubatch(llama_memory_hybrid_idx_cell0(mem->get_mem_idx(), sinfos_idx)),
    sinfos_kpool(mem->get_mem_idx() != nullptr && mem->get_kpool() > 0 && mem->get_kpool_by_order() ? sinfos_idx : slot_info_vec_t()),
    ctx_idx(mem->get_mem_idx() == nullptr ? nullptr :
        new llama_kv_cache_context(mem->get_mem_idx(), std::move(sinfos_idx), ubatches)) {
    // Sequence edits force the touched positions to re-pool.
    mem_idx_stale_batch = mem->mem_idx_stale_get();
}

llama_memory_hybrid_idx_context::~llama_memory_hybrid_idx_context() = default;

bool llama_memory_hybrid_idx_context::next() {
    // Clear only after a successful ubatch.
    if (i_cur == 0 && mem != nullptr) {
        mem->mem_idx_stale_clear();
    }

    // the copies planned for this ubatch are done
    if (mem != nullptr && mem->kcmp_state() != nullptr) {
        mem->kcmp_state()->inflight = false;
    }

    if (ctx_idx) {
        ctx_idx->next();
    }

    ++i_cur;

    return llama_memory_hybrid_context::next();
}

bool llama_memory_hybrid_idx_context::apply() {
    bool res = llama_memory_hybrid_context::apply();

    if (ctx_idx) {
        res = res & ctx_idx->apply();
    }

    // a stream copy rewrites idx cache rows outside a graph
    if (idx_update) {
        mem->kcmp_invalidate();
    }

    // Extend the pool layout with this ubatch's cells, then pick what it must re-pool.
    if (res && kpool_track()) {
        // qwen4.kpool_inc: set_input_kpool copies the rows kept with the layout, the reference rebuilds them from all pools
        const bool inc = ggml_kperf_on(GGML_KPERF_QWEN4_KPOOL_INC);
        mem->kpool_layout_update(inc);
        if (!kpool_st) {
            kpool_st = std::make_unique<kpool_state>();
        }
        kpool_build_state(get_ubatch(), inc);
        i_kpool  = i_cur;
    }

    return res;
}

bool llama_memory_hybrid_idx_context::kpool_track() const {
    // Derived from mem instead of being cached.
    return mem != nullptr && mem->get_mem_idx() != nullptr && mem->get_kpool() > 0 && !ns_ubatch.empty();
}

const llama_kv_cache_context * llama_memory_hybrid_idx_context::get_idx() const {
    return static_cast<const llama_kv_cache_context *>(ctx_idx.get());
}

uint32_t llama_memory_hybrid_idx_context::get_n_stream() const {
    GGML_ASSERT(i_cur < ns_ubatch.size());

    return ns_ubatch[i_cur];
}

llama_memory_hybrid_idx_context::kpool_access::kpool_access(ggml_context * ctx, ggml_tensor * k, int64_t n_embd) : ctx(ctx) {
    // rows are the per-token part (glm5-next: key | gate, qwen4exp: key), then the pooled key
    const int64_t n_tok = k->ne[0] - n_embd;
    GGML_ASSERT(n_tok > 0 && n_tok % n_embd == 0);

    const int64_t n_cells = k->ne[1]*k->ne[2];

    // Pool indices can refer to other streams. Revisit these full-storage views if that changes:
    // https://github.com/ggml-org/llama.cpp/pull/27773#discussion_r4130905603
    key_gate = ggml_view_2d(ctx, k, n_tok,  n_cells, k->nb[1], 0);
    pooled   = ggml_view_2d(ctx, k, n_embd, n_cells, k->nb[1], ggml_row_size(k->type, n_tok));
}

ggml_tensor * llama_memory_hybrid_idx_context::kpool_access::gather_key_gate(ggml_tensor * idxs) const {
    return ggml_get_rows(ctx, key_gate, idxs);
}

ggml_tensor * llama_memory_hybrid_idx_context::kpool_access::scatter_pooled(ggml_tensor * values, ggml_tensor * idxs) const {
    return ggml_set_rows(ctx, pooled, values, idxs);
}

ggml_tensor * llama_memory_hybrid_idx_context::kpool_access::gather_pooled(ggml_tensor * idxs) const {
    return ggml_get_rows(ctx, pooled, idxs);
}

const ggml_tensor * llama_memory_hybrid_idx_context::get_idx_k_storage(int32_t il) const {
    return (mem != nullptr && mem->get_mem_idx() != nullptr) ? mem->get_mem_idx()->get_k_storage(il) : nullptr;
}

llama_memory_hybrid_idx_context::kpool_access llama_memory_hybrid_idx_context::get_kpool_access(
        ggml_context * ctx, int32_t il, int64_t n_embd) const {
    GGML_ASSERT(mem != nullptr && mem->get_mem_idx() != nullptr);

    return kpool_access(ctx, mem->get_mem_idx()->get_k_storage(il), n_embd);
}

// k-pool DSA indexer (glm5-next, qwen4exp QSA)

// Sizes only, used by the full cache context so get_n_kpool() works during graph reserve.
llama_memory_hybrid_idx_context::kpool_state llama_memory_hybrid_idx_context::kpool_build_sizes() const {
    const auto & lay = mem->kpool_layout_get();

    kpool_state st;
    st.n_pool_real = lay.n_pool_real;

    return st;
}

// Which pools this ubatch must re-pool.
// Pool cache lifecycle:
// 1. cpy_k writes each token's key | gate into its idx cache row, pooled slot are zeroed.
// 2. This marks the pools the ubatch touches or completes as new, during decode that's one pool every kpool tokens, zero elsewise.
// 3. The graph pools only the new pools and set_rows each result into the pooled slot of the pool's last member row.
// 4. All pools are gathered in one get_rows via pool_cells, fresh ones just written, older ones from whatever batch last wrote them.
// A seq_* edit regroups the pools from the edited position on, so it stales them and the first ubatch of the next batch
// rebuilds them from the still-valid key | gate rows, rewriting the (possibly different) rep rows.
// Orphaned pooled slots are never cleared, a slot is only ever read through pool_cells, which follows the current grouping.
// A restore regroups the restored sequences from scratch, which re-pools all their pools, or with qwen4.kpool_persist only
// the pools from the valid position of the state's record on (kpool_restored).
// 5. qwen4.qsa_kcompact copies the pooled rows per (sequence, pool): set_input_kpool stamps the rows of steps 1 and 3 (k_idxs and
//    new_pool_rep), a write outside a graph (clear, state_read, state_drop, a stream copy) drops all copies, see llama_kpool_cmp_state.
void llama_memory_hybrid_idx_context::kpool_build_state(const llama_ubatch & ubatch, bool inc) {
    const auto & lay = mem->kpool_layout_get();
    auto & st = *kpool_st;

    const auto *   idx     = mem->get_mem_idx();
    const uint32_t kv_size = idx->get_size();
    const uint32_t kpool   = mem->get_kpool();

    st.inc         = inc;
    st.n_pool_real = lay.n_pool_real;
    st.n_new       = 0;
    st.new_pools.clear();

    // qwen4.kpool_inc: the scratch of the layout outlives the batch, so a batch neither allocates nor clears it
    auto & rep_gen    = inc ? lay.rep_gen    : st.rep_gen;
    auto & generation = inc ? lay.generation : st.generation;
    if (++generation == 0) {
        std::fill(st.is_new.begin(), st.is_new.end(), 0);
        std::fill(rep_gen.begin(),   rep_gen.end(),   0);
        generation = 1;
    }
    if (!inc) {
        st.is_new.resize(lay.n_pool_real, 0);
    }
    rep_gen.resize((size_t) kv_size*idx->get_n_stream(), 0);

    std::array<uint32_t, LLAMA_MAX_SEQ> pool_start;

    // a pool is marked once per rep: sequences sharing cells (a seq_cp, or tokens decoded for several sequences)
    // share their pools, whose single pooled row they all read through pool_cells, so the scatter rows stay unique
    auto mark = [&](llama_seq_id s, size_t k) {
        const auto & sq  = lay.seqs[s];
        const size_t rep = (size_t) sq.strm*kv_size + sq.cells[sq.pools[k] + kpool - 1].second;
        if (rep_gen[rep] != generation) {
            rep_gen[rep] = generation;
            if (inc) {
                st.new_pools.emplace_back(s, (uint32_t) k);
            } else {
                st.is_new[pool_start[s] + k] = generation;
            }
            ++st.n_new;
        }
    };

    uint32_t ip = 0;
    for (llama_seq_id s = 0; s < LLAMA_MAX_SEQ; ++s) {
        const auto & sq = lay.seqs[s];
        pool_start[s] = ip;
        ip += (uint32_t) sq.pools.size();

        // A sequence edit invalidates only pools ending after the edited position; a sequence the layout grouped again re-pools all
        const llama_pos stale_from = sq.regrouped ? std::numeric_limits<llama_pos>::min() : i_cur == 0 ?
            mem_idx_stale_batch[s] : llama_memory_hybrid_idx::POS_CLEAN;
        if (stale_from == llama_memory_hybrid_idx::POS_CLEAN) {
            continue;
        }

        auto first = std::lower_bound(sq.pools.begin(), sq.pools.end(), stale_from,
                [&](uint32_t j, llama_pos p) { return sq.cells[j + kpool - 1].first < p; });
        for (auto it = first; it != sq.pools.end(); ++it) {
            mark(s, it - sq.pools.begin());
        }
    }
    GGML_ASSERT(inc || ip == st.is_new.size());

    // the indexer scores only the pools of the ubatch's sequences
    const uint32_t pool_budget = mem->get_kpool_budget();
    st.n_pool_ub = 0;
    st.strict_pos_ub = true;
    for (uint32_t i = 0; i < ubatch.n_seqs_unq; ++i) {
        const auto & sq = lay.seqs[ubatch.seq_id_unq[i]];
        st.n_pool_ub += (uint32_t) sq.pools.size();
        if (st.strict_pos_ub && st.n_pool_ub <= pool_budget) {
            for (size_t j = 1; j < sq.cells.size(); ++j) {
                if (sq.cells[j].first <= sq.cells[j - 1].first) {
                    st.strict_pos_ub = false;
                    break;
                }
            }
        } else if (st.n_pool_ub > pool_budget) {
            st.strict_pos_ub = false;
        }
    }

    // in order mode a token's cell gives its rank, and the rank its pool: positions cannot, as an image shares one
    const bool by_order = mem->get_kpool_by_order();
    const auto *   sinfo = by_order ? &sinfos_kpool[i_cur] : nullptr;
    const uint32_t n_tps = by_order ? (uint32_t) sinfo->size() : 0;

    // the visible complete own pools of each row after the ubatch's cells (the layout has them now), as set_input_kpool gives them
    st.nv_max    = by_order ? 0 : UINT32_MAX;
    st.one_owner = ubatch.n_seqs_unq == 1;

    for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
        const llama_pos p = ubatch.pos[i];
        st.one_owner = st.one_owner && ubatch.n_seq_id[i] == 1;
        for (int32_t k = 0; k < ubatch.n_seq_id[i]; ++k) {
            const llama_seq_id s = ubatch.seq_id[i][k];
            const auto & sq = lay.seqs[s];
            if (by_order) {
                const int64_t r = kpool_rank(sq.cells, p, sinfo->idxs[i / n_tps][i % n_tps]);
                GGML_ASSERT(r >= 0);
                st.nv_max = std::max(st.nv_max, (uint32_t) std::min<uint64_t>(sq.pools.size(), (uint64_t) (r + 1) / kpool));
                if ((size_t) r / kpool < sq.pools.size()) {
                    mark(s, (size_t) r / kpool);
                }
                continue;
            }
            auto it = std::upper_bound(sq.pools.begin(), sq.pools.end(), p,
                    [&](llama_pos pos, uint32_t j) { return pos < sq.cells[j].first; });
            if (it == sq.pools.begin()) {
                continue;
            }
            --it;
            if (p <= sq.cells[*it + kpool - 1].first) {
                mark(s, it - sq.pools.begin());
            }
        }
    }

    // the reference emits the new pools in layout order
    if (inc && !std::is_sorted(st.new_pools.begin(), st.new_pools.end())) {
        std::sort(st.new_pools.begin(), st.new_pools.end());
    }

    // qwen4.qsa_kv_window: the first and one past the last cell of the ubatch's sequences in a unified cache, padded as n_kv
    st.win_c0 = 0;
    st.win_n  = 0;
    if (idx->get_n_stream() == 1 && ggml_kperf_on(GGML_KPERF_QWEN4_QSA_KV_WINDOW)) {
        const auto & cells = idx->get_cells(0);
        uint32_t lo = UINT32_MAX;
        uint32_t hi = 0;
        for (uint32_t i = 0; i < ubatch.n_seqs_unq; ++i) {
            const auto r = cells.seq_cell_range(ubatch.seq_id_unq[i]);
            if (r.second > r.first) {
                lo = std::min(lo, r.first);
                hi = std::max(hi, r.second);
            }
        }
        const uint32_t full = get_idx()->get_n_kv();
        const auto window = mem->kv_window(lo, hi, full);
        if (window.second < full) {
            st.win_c0 = window.first;
            st.win_n  = window.second;
        }
    }

    // a ubatch touches at most t_s/kpool + 1 pools per sequence, pad to that bound so the graph keeps its shape
    // as the count moves; reserve sizes the list for every pool the cells can hold, so never pad past n_pool_max
    const uint32_t n_pool_max = kpool_n_pool_cells(idx, kpool);
    const uint32_t bound = ubatch.n_tokens/kpool + ubatch.n_seqs_unq;
    st.n_new_g = std::max({st.n_new, 1u, std::min({bound, kpool_pad(st.n_pool_real) - 1, n_pool_max})});

    // A padded entry re-pools no pool: it gathers a cell of the ubatch (set_input_kpool), and the scatter writes the pooled half of the row
    // of its cell. Each padded entry takes an empty cell of its own (entries sharing one would write it from several threads in the
    // scatter): a row of no sequence is in no state (state_write skips empty cells), no pool reads it (the layout holds the cells of the
    // sequences), and cpy_k writes the whole row (key | zero pooled half) before a token uses the cell. A cell of a sequence is never a
    // pad cell, also not one of this ubatch: the rows of a sequence hold what its own tokens and pools wrote, whatever it was computed
    // with. With fewer empty cells than the bound asks for, the list has fewer padded entries (a graph of another shape); with no new
    // pool and no empty cell (a full cache) it is empty and the graph re-pools nothing.
    st.pad.clear();
    if (st.n_new_g > st.n_new) {
        const uint32_t n_want = st.n_new_g - st.n_new;

        std::vector<const llama_kv_cells *> strm_cells(idx->get_n_stream(), nullptr);
        for (llama_seq_id s = 0; s < (llama_seq_id) idx->get_n_seq_max(); ++s) {
            strm_cells[idx->get_stream(s)] = &idx->get_cells(s);
        }
        // per stream the cells past the last used one, then the holes below it
        for (uint32_t strm = 0; strm < strm_cells.size() && st.pad.size() < n_want; ++strm) {
            const llama_kv_cells * cells = strm_cells[strm];
            if (cells == nullptr) {
                continue;
            }
            const uint32_t c_end = cells->used_max_p1();
            for (uint32_t c = c_end; c < kv_size && st.pad.size() < n_want; ++c) {
                st.pad.push_back((int64_t) strm*kv_size + c);
            }
            for (uint32_t c = 0; c < c_end && st.pad.size() < n_want; ++c) {
                if (cells->is_empty(c)) {
                    st.pad.push_back((int64_t) strm*kv_size + c);
                }
            }
        }

        st.n_new_g = st.n_new + (uint32_t) st.pad.size();
    }
}

const llama_memory_hybrid_idx_context::kpool_state & llama_memory_hybrid_idx_context::kpool_cur() const {
    GGML_ASSERT(kpool_st != nullptr && i_kpool == i_cur && "k-pool state read before apply()");

    return *kpool_st;
}

uint32_t llama_memory_hybrid_idx_context::get_n_kpool() const {
    return kpool_pad(kpool_cur().n_pool_ub);
}

uint32_t llama_memory_hybrid_idx_context::get_n_kpool_ub() const {
    return kpool_cur().n_pool_ub;
}

uint32_t llama_memory_hybrid_idx_context::get_n_kpool_new() const {
    return kpool_cur().n_new_g;
}

bool llama_memory_hybrid_idx_context::kpool_ub_strict_pos() const {
    return kpool_cur().strict_pos_ub;
}

uint32_t llama_memory_hybrid_idx_context::get_kpool_nv_max() const {
    return kpool_cur().nv_max;
}

bool llama_memory_hybrid_idx_context::kpool_one_owner() const {
    return kpool_cur().one_owner;
}

uint32_t llama_memory_hybrid_idx_context::kpool_prefix_start(uint32_t c0, uint32_t n_kv) const {
    const auto & st = kpool_cur();
    const uint32_t n_pool = get_n_kpool();
    const uint32_t block = kpool_pad(0);
    if (!st.inc || !st.one_owner || n_pool <= block || !mem->get_kpool_by_order()) {
        return UINT32_MAX;
    }
    const auto & sq = mem->kpool_layout_get().seqs[get_ubatch().seq_id[0][0]];
    const uint32_t kpool = mem->get_kpool();
    const uint64_t count = uint64_t(n_pool - block)*kpool;
    if (!count || count > sq.linear_idx || sq.tab_idx.front() < 0 || uint32_t(sq.tab_idx.front()) < c0) {
        return UINT32_MAX;
    }
    const uint32_t first = uint32_t(sq.tab_idx.front()) - c0;
    if (first + count > n_kv || !llama_kpool_ramp_exact(first, n_pool, kpool)) {
        return UINT32_MAX;
    }
    return first;
}

ggml_tensor * llama_memory_hybrid_idx_context::kpool_prefix_idxs(ggml_context * ctx, uint32_t first, ggml_tensor * suffix) const {
    const uint32_t n_pool = get_n_kpool();
    const uint32_t kpool = mem->get_kpool();
    GGML_ASSERT(first != UINT32_MAX && n_pool > kpool_pad(0));
    GGML_ASSERT(suffix->type == GGML_TYPE_I32 && suffix->ne[0] == kpool && suffix->ne[1] == kpool_pad(0));
    ggml_tensor * idxs = ggml_arange(ctx, float(first), float(first + n_pool*kpool), 1.0f);
    idxs = ggml_reshape_2d(ctx, ggml_cast(ctx, idxs, GGML_TYPE_I32), kpool, n_pool);
    return ggml_set_2d_inplace(ctx, idxs, suffix, idxs->nb[1], (n_pool - suffix->ne[1])*idxs->nb[1]);
}

llama_qsa_tok_pin llama_memory_hybrid_idx_context::kpool_reserve_pin() const {
    return kpool_cur().pin;
}

llama_kpool_mode llama_kpool_mode_f(bool draft, bool draft_store_only, uint32_t n_tokens, bool one_owner, uint32_t nv_max, uint32_t n_top) {
    if (draft) {
        return draft_store_only ? LLAMA_KPOOL_STORE_ONLY : LLAMA_KPOOL_SCORED;
    }
    // nv_max UINT32_MAX: not known (pools not by order, a reserve state), whatever n_top is
    const bool known = nv_max != UINT32_MAX;
    const bool rows = n_tokens == 1 ? kpool_rows_one() : n_tokens >= kpool_rows_min_t();
    return rows && one_owner && known && nv_max <= n_top ? LLAMA_KPOOL_ROWS_ONLY : LLAMA_KPOOL_SCORED;
}

uint32_t llama_qsa_tok_miss(uint32_t cfg_u, bool tok_on, bool body_on, bool kv_f16, uint32_t n_tokens, llama_pos pos_max, bool one_owner,
        bool shape_ok) {
    uint32_t res = 0;
    if (cfg_u != 0) {
        res |= LLAMA_QSA_TOK_MISS_CONFIG;
    }
    if (!tok_on) {
        res |= LLAMA_QSA_TOK_MISS_OFF;
    }
    if (!body_on && n_tokens >= LLAMA_QSA_TOK_BODY_T && pos_max >= LLAMA_QSA_TOK_BODY_POS) {
        res |= LLAMA_QSA_TOK_MISS_BODY_OFF;
    }
    if (kv_f16 && n_tokens > 16) {
        res |= LLAMA_QSA_TOK_MISS_F16_RUNS;
    }
    if (!one_owner) {
        res |= LLAMA_QSA_TOK_MISS_MULTI;
    }
    if (res == 0 && !shape_ok) {
        res |= LLAMA_QSA_TOK_MISS_SHAPE;
    }
    return res;
}

uint32_t llama_memory_hybrid_idx_context::get_kpool_dense_n_kv() const {
    return mem != nullptr ? mem->get_kpool_dense_n_kv() : 0;
}

void llama_memory_hybrid_idx_context::get_kv_window(uint32_t & c0, uint32_t & n_kv) const {
    const auto & st = kpool_cur();
    c0   = st.win_n > 0 ? st.win_c0 : 0;
    n_kv = st.win_n > 0 ? st.win_n  : get_idx()->get_n_kv();
}

bool llama_memory_hybrid_idx_context::kcmp_on() const {
    return mem != nullptr && mem->kcmp_on();
}

llama_memory_hybrid_idx::kcmp_layer llama_memory_hybrid_idx_context::get_kcmp(int32_t il) const {
    return mem != nullptr ? mem->get_kcmp(il) : llama_memory_hybrid_idx::kcmp_layer{};
}

void llama_memory_hybrid_idx_context::set_input_kpool(llama_kpool_mode mode,
        ggml_tensor * pool_cells, ggml_tensor * pool_idxs, ggml_tensor * pool_mask, ggml_tensor * tail_idxs,
        ggml_tensor * sel_mask, ggml_tensor * new_pool_idxs, ggml_tensor * new_pool_rep,
        const llama_ubatch * ubatch, ggml_tensor * new_pool_pos, ggml_tensor * pool_slot, const ggml_tensor * k_idxs,
        uint32_t new_pool_chunk, uint32_t kv_c0, uint32_t kv_n, ggml_tensor * tok_range) const {
    GGML_ASSERT(mem != nullptr && mem->get_mem_idx() != nullptr);
    GGML_ASSERT(mode == LLAMA_KPOOL_STORE_ONLY || mode == LLAMA_KPOOL_ROWS_ONLY || mode == LLAMA_KPOOL_SCORED);
    const bool store_only = mode == LLAMA_KPOOL_STORE_ONLY;
    const bool rows_only  = mode == LLAMA_KPOOL_ROWS_ONLY;
    // the own range of the per-token attention: only next to the dense pool mask of a SCORED graph (an I32 pool_mask is the range itself)
    GGML_ASSERT(!tok_range || (mode == LLAMA_KPOOL_SCORED && pool_mask && pool_mask->type != GGML_TYPE_I32 &&
            tok_range->type == GGML_TYPE_I32 && tok_range->ne[0] == 2 && tok_range->ne[1] == (int64_t) ubatch->n_tokens &&
            ggml_is_contiguous(tok_range) && ggml_backend_buffer_is_host(tok_range->buffer)));
    if (store_only) {
        GGML_ASSERT(!pool_cells && !pool_idxs && !pool_mask && !tail_idxs && !sel_mask && !pool_slot && "STORE_ONLY takes no pool list");
    } else {
        // ROWS_ONLY: no pooled-key cell and no qwen4.qsa_kcompact plan, so a later step never trusts a slot this graph did not copy
        GGML_ASSERT(!rows_only || (!pool_cells && !sel_mask && !pool_slot));
        GGML_ASSERT(pool_idxs && pool_mask && tail_idxs && (rows_only || pool_cells));
        GGML_ASSERT(rows_only || ggml_backend_buffer_is_host(pool_cells->buffer));
        GGML_ASSERT(ggml_backend_buffer_is_host(pool_idxs->buffer));
        GGML_ASSERT(ggml_backend_buffer_is_host(pool_mask->buffer));
        GGML_ASSERT(ggml_backend_buffer_is_host(tail_idxs->buffer));
        GGML_ASSERT(!rows_only || pool_mask->type == GGML_TYPE_I32);
    }

    const uint32_t kpool = mem->get_kpool();
    // the attention views: all the n_kv cells, or kv_n cells from kv_c0 (qwen4.qsa_kv_window)
    const uint32_t n_kv  = kv_n > 0 ? kv_n : get_idx()->get_n_kv();
    const uint32_t c0    = kv_n > 0 ? kv_c0 : 0;
    GGML_ASSERT((uint64_t) c0 + n_kv <= mem->get_mem_idx()->get_size());

    const auto & st  = kpool_cur();
    const auto & lay = mem->kpool_layout_get();

    const uint32_t n_tokens = ubatch->n_tokens;
    const uint32_t n_pool   = store_only ? 0 : get_n_kpool();
    uint32_t skip = 0;
    if (!store_only && pool_idxs->ne[1] != n_pool) {
        GGML_ASSERT(mode == LLAMA_KPOOL_SCORED && pool_idxs->ne[1] == kpool_pad(0));
        GGML_ASSERT(kpool_prefix_start(c0, n_kv) != UINT32_MAX);
        skip = n_pool - kpool_pad(0);
    }
    const uint32_t n_new    = st.n_new;
    // the graph always pools at least one entry, padded to a stable bound, see kpool_build_state
    const uint32_t n_new_g  = st.n_new_g;

    const bool by_order = mem->get_kpool_by_order();

    // ROWS_ONLY: the lists of one sequence (a ubatch of several sequences takes the scored path)
    if (rows_only) {
        GGML_ASSERT(ubatch->n_seqs_unq == 1);
        for (uint32_t i = 0; i < n_tokens; ++i) {
            GGML_ASSERT(ubatch->n_seq_id[i] == 1);
        }
    }

    GGML_ASSERT(st.inc || st.is_new.size() == st.n_pool_real);
    const bool range_mask = !store_only && pool_mask->type == GGML_TYPE_I32;
    if (!store_only) {
        GGML_ASSERT(rows_only || pool_cells->ne[0] == (int64_t) n_pool);
        GGML_ASSERT(n_pool == kpool_pad(st.n_pool_ub));
        if (range_mask) {
            GGML_ASSERT(pool_mask->ne[0] == 2 && pool_mask->ne[1] == (int64_t) n_tokens);
        } else {
            GGML_ASSERT(pool_mask->ne[0] == (int64_t) n_pool && pool_mask->ne[1] == (int64_t) n_tokens);
        }
        GGML_ASSERT(tail_idxs->ne[0] == (int64_t) kpool - 1 && tail_idxs->ne[1] == (int64_t) n_tokens);
        GGML_ASSERT(pool_idxs->ne[0] == (int64_t) kpool && pool_idxs->ne[1] == (int64_t) (n_pool - skip));
    }
    // the graph scatters the fresh pooled keys back into the cache, see build_qsa_sel; a list of no entry (a full cache) has no
    // tensors (or empty ones)
    if (n_new_g > 0) {
        GGML_ASSERT(new_pool_idxs != nullptr && ggml_backend_buffer_is_host(new_pool_idxs->buffer));
        GGML_ASSERT(ggml_nelements(new_pool_idxs) == (int64_t) kpool*n_new_g);
        GGML_ASSERT(new_pool_rep != nullptr && ggml_backend_buffer_is_host(new_pool_rep->buffer));
        GGML_ASSERT(new_pool_rep->ne[0] == (int64_t) n_new_g);
        if (new_pool_pos != nullptr) {
            GGML_ASSERT(ggml_backend_buffer_is_host(new_pool_pos->buffer));
            GGML_ASSERT(new_pool_pos->ne[0] == 4*(int64_t) n_new_g);
        }
    } else {
        for (const ggml_tensor * t : { (const ggml_tensor *) new_pool_idxs, (const ggml_tensor *) new_pool_rep, (const ggml_tensor *) new_pool_pos }) {
            GGML_ASSERT(t == nullptr || ggml_nelements(t) == 0);
        }
    }

    const uint32_t kv_size = mem->get_mem_idx()->get_size();
    const uint32_t n_stream_kv = mem->get_mem_idx()->get_n_stream();

    auto gcell = [&](const llama_memory_hybrid_idx::kpool_layout::seq & sq, uint32_t cell) {
        return (int64_t) sq.strm*kv_size + cell;
    };

    // Sequences present in this ubatch, only their pools are scored.
    std::vector<uint8_t> seq_in_ub(LLAMA_MAX_SEQ, 0);
    for (uint32_t i = 0; i < n_tokens; ++i) {
        for (int32_t k = 0; k < ubatch->n_seq_id[i]; ++k) {
            seq_in_ub[ubatch->seq_id[i][k]] = 1;
        }
    }

    // the cell cpy_k writes for token 0 of this ubatch (row 0 of its k_idxs), so the padded pools and the padded new-pool entries read
    // a row this graph writes before the read. Not the first cell of the sequence at the position of token 0: positions repeat (M-RoPE
    // images, embeddings that start at the last position), and that cell can be one an earlier ubatch wrote.
    int64_t dummy_cell = 0;
    {
        GGML_ASSERT(i_cur < cell0_ubatch.size() && cell0_ubatch[i_cur] >= 0);
        dummy_cell = cell0_ubatch[i_cur];
        // it is a cell of the sequence of token 0 in the layout, at its position
        const auto & sq = lay.seqs[ubatch->seq_id[0][0]];
        const int64_t c = dummy_cell - (int64_t) sq.strm*kv_size;
        GGML_ASSERT(c >= 0 && c < (int64_t) kv_size && kpool_rank(sq.cells, ubatch->pos[0], (uint32_t) c) >= 0);
    }

    // in order mode a token sees the pools and the tail up to its own rank in the sequence, which its cell pins down
    std::vector<int64_t> rank;
    if (by_order) {
        const auto &   sinfo = sinfos_kpool[i_cur];
        const uint32_t n_tps = (uint32_t) sinfo.size();

        rank.resize(n_tokens);
        for (uint32_t i = 0; i < n_tokens; ++i) {
            rank[i] = kpool_rank(lay.seqs[ubatch->seq_id[i][0]].cells, ubatch->pos[i], sinfo.idxs[i / n_tps][i % n_tps]);
            GGML_ASSERT(rank[i] >= 0);
        }
    }

    // padding and absent cells point at the n_kv sentinel row, one past the live cells
    const int32_t sentinel = (int32_t) n_kv;

    float *  gm    = nullptr;
    uint32_t n_sel = 0;
    uint32_t n_top = 0; // Pools per token in the selection.
    if (sel_mask != nullptr) {
        GGML_ASSERT(ggml_backend_buffer_is_host(sel_mask->buffer));
        GGML_ASSERT(sel_mask->type == GGML_TYPE_F32);
        GGML_ASSERT(sel_mask->ne[3] == (int64_t) n_tokens && sel_mask->ne[1] == 1 && sel_mask->ne[2] == 1);
        n_sel = (uint32_t) sel_mask->ne[0];
        // The tail slots, when selected, are the n_sel % kpool != 0 remainder.
        n_top = n_sel / kpool;
        GGML_ASSERT(n_sel % kpool == 0 || n_sel % kpool == kpool - 1);
        gm = (float *) sel_mask->data;
    }

    // pools are laid out per sequence
    std::vector<uint32_t>  seq_pool_start(LLAMA_MAX_SEQ, 0);
    std::vector<llama_pos> pool_end;
    if (!by_order && !store_only) {
        pool_end.reserve(n_pool);
    }
    uint32_t n_pool_seen = 0;

    int32_t * pcell = mode == LLAMA_KPOOL_SCORED ? (int32_t *) pool_cells->data : nullptr;
    int32_t * pidx  = store_only ? nullptr : (int32_t *) pool_idxs->data;
    int32_t * nidx  = n_new_g > 0 ? (int32_t *) new_pool_idxs->data : nullptr;
    int64_t * nrep  = n_new_g > 0 ? (int64_t *) new_pool_rep->data  : nullptr;
    int32_t * npos  = n_new_g > 0 && new_pool_pos != nullptr ? (int32_t *) new_pool_pos->data : nullptr;

    // qwen4.qsa_kcompact: the code of each scored pool, see llama_kpool_cmp_state
    llama_kpool_cmp_state * kst = mem->kcmp_state();
    int32_t * pslot = nullptr;
    if (pool_slot != nullptr) {
        GGML_ASSERT(kst != nullptr && mode == LLAMA_KPOOL_SCORED);
        GGML_ASSERT(ggml_backend_buffer_is_host(pool_slot->buffer));
        GGML_ASSERT(pool_slot->type == GGML_TYPE_I32 && pool_slot->ne[0] == (int64_t) n_pool);
        pslot = (int32_t *) pool_slot->data;
    }

    if (npos != nullptr) {
        std::fill(npos, npos + 4*n_new_g, 0);
    }
    // section sec of new pool i in new_pool_pos, laid out chunk by chunk (see the header)
    const uint32_t pos_chunk = new_pool_chunk == 0 ? n_new_g : std::min(new_pool_chunk, n_new_g);
    auto pos_at = [&](uint32_t sec, uint32_t i) -> int32_t & {
        const uint32_t i0 = i - i % pos_chunk;
        const uint32_t nc = std::min(pos_chunk, n_new_g - i0);
        return npos[(size_t) 4*i0 + (size_t) sec*nc + (i - i0)];
    };

    const int64_t n_cells = (int64_t) kv_size*n_stream_kv;

    uint32_t i_new  = 0;
    uint32_t ip_all = 0;

    // qwen4.kpool_inc: the same rows as the loop below, from the list of new pools and the tables of the layout
    if (st.inc) {
        if (ggml_kperf_trace(GGML_KPERF_QWEN4_KPOOL_INC)) {
            LLAMA_LOG_INFO("QWEN4_KPOOL_INC_HIT n_pool %u n_pool_real %u n_new %u n_new_g %u\n", n_pool, st.n_pool_real, n_new, n_new_g);
        }
        GGML_ASSERT(lay.rep_cnt.size() == (size_t) n_cells);
        for (const auto & [s, pi] : st.new_pools) {
            const auto &   sq  = lay.seqs[s];
            const uint32_t j   = sq.pools[pi];
            const uint32_t rep = sq.cells[j + kpool - 1].second;
            GGML_ASSERT(i_new < n_new);
            for (uint32_t k = 0; k < kpool; ++k) {
                nidx[(size_t) i_new*kpool + k] = (int32_t) gcell(sq, sq.cells[j + k].second);
            }
            nrep[i_new] = gcell(sq, rep);
            if (npos != nullptr) {
                const uint32_t c = sq.cells[j].second;
                const auto &   e = mem->get_mem_idx()->get_cells(s).ext_get(c);
                pos_at(0, i_new) = sq.cells[j].first;
                pos_at(1, i_new) = e.y;
                pos_at(2, i_new) = e.x;
                pos_at(3, i_new) = sq.cells[j].first;
            }
            ++i_new;
        }
        for (llama_seq_id s = 0; s < LLAMA_MAX_SEQ; ++s) {
            const auto & sq = lay.seqs[s];
            const size_t np = sq.pools.size();
            GGML_ASSERT(sq.tab_cell.size() == np && sq.tab_idx.size() == np*kpool && sq.tab_end.size() == np);
            seq_pool_start[s] = n_pool_seen;
            ip_all += (uint32_t) np;
            if (store_only || !seq_in_ub[s] || np == 0) {
                continue;
            }
            GGML_ASSERT(n_pool_seen + np < n_pool);
            if (pcell != nullptr) {
                std::copy(sq.tab_cell.begin(), sq.tab_cell.end(), pcell + n_pool_seen);
            }
            // the window holds every cell of the sequence (kpool_build_state)
            GGML_ASSERT(!skip || (n_pool_seen == 0 && skip <= np && sq.linear_idx >= size_t(skip)*kpool));
            std::transform(sq.tab_idx.begin() + size_t(skip)*kpool, sq.tab_idx.end(), pidx + (size_t) n_pool_seen*kpool,
                    [c0, n_kv](int32_t c) {
                        GGML_ASSERT(c >= (int32_t) c0 && (uint32_t) c < c0 + n_kv);
                        return c - (int32_t) c0;
                    });
            if (!by_order) {
                pool_end.insert(pool_end.end(), sq.tab_end.begin(), sq.tab_end.end());
            }
            n_pool_seen += (uint32_t) np;
        }
    }

    for (llama_seq_id s = 0; s < LLAMA_MAX_SEQ && !st.inc; ++s) {
        const auto & sq = lay.seqs[s];
        seq_pool_start[s] = n_pool_seen;

        for (size_t pi = 0; pi < sq.pools.size(); ++pi, ++ip_all) {
            const uint32_t j = sq.pools[pi];

            // The pooled key lives in the last member's row.
            const uint32_t rep = sq.cells[j + kpool - 1].second;

            if (st.is_new[ip_all] == st.generation) {
                GGML_ASSERT(i_new < n_new);
                for (uint32_t k = 0; k < kpool; ++k) {
                    nidx[(size_t) i_new*kpool + k] = (int32_t) gcell(sq, sq.cells[j + k].second);
                }
                nrep[i_new] = gcell(sq, rep);
                if (npos != nullptr) {
                    // a pooled key is rotated to the M-RoPE position of its first member
                    const uint32_t c = sq.cells[j].second;
                    const auto &   e = mem->get_mem_idx()->get_cells(s).ext_get(c);
                    pos_at(0, i_new) = sq.cells[j].first;
                    pos_at(1, i_new) = e.y;
                    pos_at(2, i_new) = e.x;
                    pos_at(3, i_new) = sq.cells[j].first;
                }
                ++i_new;
            }

            if (store_only || !seq_in_ub[s]) {
                continue;
            }

            const uint32_t ip = n_pool_seen++;
            GGML_ASSERT(ip + 1 < n_pool);

            if (pcell != nullptr) {
                pcell[ip] = (int32_t) gcell(sq, rep);
            }
            for (uint32_t k = 0; k < kpool; ++k) {
                const uint32_t c = sq.cells[j + k].second;
                GGML_ASSERT(c >= c0 && c < c0 + n_kv);
                pidx[(size_t) ip*kpool + k] = (int32_t) (c - c0);
            }

            if (!by_order) {
                pool_end.push_back(sq.cells[j + kpool - 1].first);
            }
        }
    }
    GGML_ASSERT(i_new == n_new);
    GGML_ASSERT(ip_all == st.n_pool_real && (store_only || n_pool_seen == st.n_pool_ub));

    // the padded entries: each writes an empty cell of its own, chosen in kpool_build_state, and gathers its members from dummy_cell. Not
    // from the empty cell: it holds what its last occupant left there (seq_rm and clear(false) do not clear rows), which can be
    // non-finite and would make the pooled key of the entry non-finite (glm5-next: the softmax of the gates)
    GGML_ASSERT(st.pad.size() == (size_t) (n_new_g - n_new));
    for (uint32_t i = n_new; i < n_new_g; ++i) {
        for (uint32_t k = 0; k < kpool; ++k) {
            nidx[(size_t) i*kpool + k] = (int32_t) dummy_cell;
        }
        nrep[i] = st.pad[i - n_new];
    }

    // every graph writes the rows of its tokens (cpy_k) and the rep rows of the pools it re-pools (scatter, pad rows included)
    const bool    kcmp_trace = kst != nullptr && ggml_kperf_trace(GGML_KPERF_QWEN4_QSA_KCOMPACT);
    const int64_t t_stamp0   = kcmp_trace ? ggml_time_us() : 0;
    if (kst != nullptr) {
        kst->begin_step();
        if (k_idxs != nullptr) {
            GGML_ASSERT(ggml_backend_buffer_is_host(k_idxs->buffer) && k_idxs->type == GGML_TYPE_I64);
            const int64_t * ki = (const int64_t *) k_idxs->data;
            for (int64_t i = 0; i < ggml_nelements(k_idxs); ++i) {
                kst->wrote(ki[i]);
            }
        } else {
            // the rows this graph writes are not known: trust no slot, every pool is copied again in this step
            kst->invalidate();
        }
        for (uint32_t i = 0; i < n_new_g; ++i) {
            kst->wrote(nrep[i]);
        }
    }
    const int64_t t_stamp = kcmp_trace ? ggml_time_us() - t_stamp0 : 0;

    if (store_only) {
        return;
    }

    const uint32_t n_pool_real = n_pool_seen;
    for (uint32_t ip = n_pool_real; ip < n_pool; ++ip) {
        if (pcell != nullptr) {
            pcell[ip] = (int32_t) dummy_cell; // pool_cells always addresses the K storage
        }
        for (uint32_t k = 0; k < kpool; ++k) {
            pidx[size_t(ip - skip)*kpool + k] = sentinel;
        }
    }

    // after all stamps of this step: an earlier sequence can share a rep that a later one re-pools
    if (pslot != nullptr) {
        const int64_t t_plan0 = kcmp_trace ? ggml_time_us() : 0;
        const bool reuse_pages = st.inc && ggml_kperf_on(GGML_KPERF_QWEN4_QSA_KCOMPACT_PAGES);
        // the table pages of pools that no sequence has any more go back first
        for (llama_seq_id s = 0; s < (llama_seq_id) kst->n_region; ++s) {
            kst->fit(s, lay.seqs[s].pools.size());
        }
        for (llama_seq_id s = 0; s < LLAMA_MAX_SEQ; ++s) {
            if (!seq_in_ub[s]) {
                continue;
            }
            const uint32_t p0 = seq_pool_start[s];
            const uint32_t np = (uint32_t) lay.seqs[s].pools.size();
            // page by page, as kst->slot_of(s, pi)
            for (uint32_t pg = 0, pi = 0; pi < np; ++pg) {
                const int32_t  slot0 = kst->page_slot0(s, pg);
                const uint32_t pe    = std::min(np, (pg + 1)*kst->n_page_slot);
                if (slot0 < 0) {
                    std::fill(pslot + p0 + pi, pslot + p0 + pe, -1);
                } else if (reuse_pages) {
                    // Read the sequence table that supplied pcell, not its just-written upload buffer.
                    kst->plan_page(slot0, lay.seqs[s].tab_cell.data() + pi, pslot + p0 + pi, pe - pi);
                } else {
                    kst->plan_span(slot0, pcell + p0 + pi, pslot + p0 + pi, pe - pi);
                }
                pi = pe;
            }
        }
        std::fill(pslot + n_pool_real, pslot + n_pool, -1);
        kst->inflight = true;
        if (kcmp_trace) {
            LLAMA_LOG_INFO("QWEN4_QSA_KCMP_PLAN T=%u pool=%u real=%u refresh=%u step=%u stamp_us=%lld plan_us=%lld\n",
                    n_tokens, n_pool, n_pool_real, kst->n_refresh, kst->step, (long long) t_stamp, (long long) (ggml_time_us() - t_plan0));
        }
    }


    // a pool is visible when it belongs to the token's sequence and ends at or before it: the range [p0, p0 + nv) of token i
    auto range_of = [&](uint32_t i, uint32_t & p0, uint32_t & nv) {
        const llama_seq_id s = ubatch->seq_id[i][0];
        const llama_pos    p = ubatch->pos[i];

        p0 = seq_pool_start[s];
        const uint32_t p1 = p0 + (uint32_t) lay.seqs[s].pools.size();
        nv = by_order ? std::min(p1 - p0, (uint32_t) ((rank[i] + 1)/kpool)) :
            (uint32_t) (std::upper_bound(pool_end.begin() + p0, pool_end.begin() + p1, p) - (pool_end.begin() + p0));
    };
    if (range_mask) {
        // Compact pool_range: I32 [2, n_tokens] storing {p0, nv} per token (0-ULP equivalent to [p0, p0+nv) = 0, else -inf).
        int32_t * pr = (int32_t *) pool_mask->data;
        for (uint32_t i = 0; i < n_tokens; ++i) {
            uint32_t p0 = 0;
            uint32_t nv = 0;
            range_of(i, p0, nv);
            pr[2*i + 0] = (int32_t) p0;
            pr[2*i + 1] = (int32_t) nv;

            if (gm != nullptr) {
                const uint32_t nvc = std::min(nv, n_top);
                float * grow = gm + (size_t) i*n_sel;
                std::fill(grow,                        grow + (size_t) nvc*kpool,  0.0f);
                std::fill(grow + (size_t) nvc*kpool,   grow + (size_t) n_top*kpool, -INFINITY);
            }
        }
    } else {
        // the own range of the per-token attention: the {p0, nv} of the I32 pool_mask above, next to the dense mask
        int32_t * tr = tok_range != nullptr ? (int32_t *) tok_range->data : nullptr;
        auto fill_mask = [&](auto * data) {
            using T = std::remove_pointer_t<decltype(data)>;
            const T keep = llama_cast<T>(0.0f);
            const T drop = llama_cast<T>(-INFINITY);

            for (uint32_t i = 0; i < n_tokens; ++i) {
                T * row = data + (size_t) i*n_pool;
                std::fill(row, row + n_pool, drop);

                uint32_t p0 = 0;
                uint32_t nv = 0;
                range_of(i, p0, nv);
                std::fill(row + p0, row + p0 + nv, keep);
                if (tr != nullptr) {
                    tr[2*i + 0] = (int32_t) p0;
                    tr[2*i + 1] = (int32_t) nv;
                }

                // Finite visible pools occupy the first min(nv, n_top) ranked slots.
                if (gm != nullptr) {
                    const uint32_t nvc = std::min(nv, n_top);
                    float * grow = gm + (size_t) i*n_sel;
                    std::fill(grow,                        grow + (size_t) nvc*kpool,  0.0f);
                    std::fill(grow + (size_t) nvc*kpool,   grow + (size_t) n_top*kpool, -INFINITY);
                }
            }
        };
        if (pool_mask->type == GGML_TYPE_F16) {
            fill_mask((ggml_fp16_t *) pool_mask->data);
        } else {
            fill_mask((float *) pool_mask->data);
        }
    }

    int32_t * tidx = (int32_t *) tail_idxs->data;
    for (uint32_t i = 0; i < n_tokens; ++i) {
        const llama_seq_id s = ubatch->seq_id[i][0];
        const llama_pos    p = ubatch->pos[i];
        const auto & sq = lay.seqs[s];

        const uint32_t n_tail = by_order ?
            (uint32_t) ((rank[i] + 1) % kpool) :
            (uint32_t) ((p - sq.pos_min + 1) % (llama_pos) kpool);

        for (uint32_t k = 0; k < kpool - 1; ++k) {
            int32_t cell = sentinel;
            bool    real = false;
            if (k < n_tail && by_order) {
                const uint32_t c = sq.cells[rank[i] - k].second;
                GGML_ASSERT(c >= c0 && c < c0 + n_kv);
                cell = (int32_t) (c - c0);
                real = true;
            } else if (k < n_tail) {
                const llama_pos pt = p - (llama_pos) k;
                auto it = std::lower_bound(sq.cells.begin(), sq.cells.end(), std::make_pair(pt, 0u));
                if (it != sq.cells.end() && it->first == pt) {
                    GGML_ASSERT(it->second >= c0 && it->second < c0 + n_kv);
                    cell = (int32_t) (it->second - c0);
                    real = true;
                }
            }
            tidx[(size_t) i*(kpool - 1) + k] = cell;

            if (gm != nullptr && n_sel % kpool != 0) {
                gm[(size_t) i*n_sel + (size_t) n_top*kpool + k] = real ? 0.0f : -INFINITY;
            }
        }
    }
}
