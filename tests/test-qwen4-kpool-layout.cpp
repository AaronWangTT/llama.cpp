// qwen4exp k-pool layout: the own list of a token as a per-token QSA attention reads it from the inputs of set_input_kpool.
// The list is the visible pools of the token (pool_mask) in pool id order with their members (pool_idxs) in member order, then the
// tail cells of the token (tail_idxs) from the last one down to k = 0. It must be the cells of the token's sequence sorted by
// position, then cell, from the first one up to the token's own cell. So the pools follow the positions, the members of a pool
// ascend, the tail ends the list, no cell is in it twice and no cell of another sequence is in it. Also the pooled key of a
// visible pool (pool_cells) is the row of its last member. Both input sets are read (the range call and the F16 mask call), each
// against the same truth. With the rank r of the token in that truth, the pool range holds nv = min(pools of the sequence, (r + 1) /
// kpool) and tail slot k holds the cell of rank r - k for k < (r + 1) % kpool, the n_kv sentinel after.
// The cells of a sequence come from the cells of the cache (seq_has, pos_get), not from the k-pool layout of the memory.
// The paths that change the layout: retained positions {0, 3} and {0, 2, 3} and a jump onto a pool boundary in one ubatch (nv and
// the slots also pinned by hand), appends, MTP rollbacks inside a pool, a hole in the middle (a suffix goes, the sequence goes on past
// the hole), a hole closed by seq_add, a whole-sequence seq_cp and then divergence, ubatches of several sequences, a state write and
// read, a reserve (init_full) between ubatches, cells that do not rise with the position, and M-RoPE images (cells that share a
// position) in the model of an MTP draft file. qwen4exp removes only a suffix or a whole sequence: a middle range and the first
// position are refused before any change (the lists stay as they were), so no edit moves the rank of a kept cell. Each path runs
// with qwen4.kpool_inc, qwen4.kpool_persist and qwen4.qsa_kv_window on and off in all 8 sets, every set in a child process (the kperf
// table reads the environment once per process).
// Placement: sequence 0 gets the same edits alone and between the tokens of other sequences (other cells, cells that do not rise):
// every token of it must get the same list of positions in both runs, and some of them other cells.

#include "llama-batch.h"
#include "llama-io.h"
#include "llama-kv-cache.h"
#include "llama-memory-hybrid-idx.h"
#include "llama-memory-recurrent.h"
#include "llama-model.h"

#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "ggml-kperf.h"

#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <cinttypes>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <numeric>
#include <string>
#include <utility>
#include <vector>

namespace {

struct config {
    const char * name;
    bool     unified;
    uint32_t n_seq;
    uint32_t n_pos;
    bool     draft; // the model of an MTP draft file of qwen4exp: M-RoPE, images, no seq_add
};

const config configs[] = {
    { "order-unified",       true,  3, 1, false },
    { "draft-order-unified", true,  3, 4, true  },
    { "order-streams",       false, 3, 1, false },
};

struct tok {
    llama_pos p, y, x;
};

struct group {
    llama_seq_id     seq;
    std::vector<tok> toks;
};

llama_ubatch make_ubatch(const std::vector<group> & groups, uint32_t n_pos) {
    const uint32_t n_st = (uint32_t) groups[0].toks.size();
    const uint32_t n    = n_st*(uint32_t) groups.size();

    llama_ubatch ub = {};
    ub.data = std::make_shared<llama_ubatch::data_t>();
    auto & d = *ub.data;

    d.token.assign(n, 1);
    d.pos.assign((size_t) n*n_pos, 0);
    d.n_seq_id.assign(n, 1);
    d.seq_id_data.resize(n);
    d.seq_id.resize(n);
    d.output.assign(n, 1);
    d.seq_idx.assign(LLAMA_MAX_SEQ, -1);

    uint32_t i = 0;
    for (const auto & g : groups) {
        GGML_ASSERT(g.toks.size() == n_st);
        for (const auto & t : g.toks) {
            d.pos[i] = t.p;
            if (n_pos == 4) {
                d.pos[i + n]   = t.y;
                d.pos[i + 2*n] = t.x;
                d.pos[i + 3*n] = 0;
            }
            d.seq_id_data[i] = g.seq;
            ++i;
        }
        if (std::find(d.seq_id_unq.begin(), d.seq_id_unq.end(), g.seq) == d.seq_id_unq.end()) {
            d.seq_id_unq.push_back(g.seq);
        }
    }
    for (uint32_t k = 0; k < n; ++k) {
        d.seq_id[k] = &d.seq_id_data[k];
    }
    std::sort(d.seq_id_unq.begin(), d.seq_id_unq.end());
    for (size_t k = 0; k < d.seq_id_unq.size(); ++k) {
        d.seq_idx[d.seq_id_unq[k]] = (int32_t) k;
    }

    ub.b_equal_seqs = 1;
    ub.n_tokens     = n;
    ub.n_seq_tokens = n_st;
    ub.n_seqs       = (uint32_t) groups.size();
    ub.n_seqs_unq   = (uint32_t) d.seq_id_unq.size();
    ub.n_pos        = n_pos;
    ub.token        = d.token.data();
    ub.pos          = d.pos.data();
    ub.n_seq_id     = d.n_seq_id.data();
    ub.seq_id       = d.seq_id.data();
    ub.seq_id_unq   = d.seq_id_unq.data();
    ub.seq_idx      = d.seq_idx.data();
    ub.output       = d.output.data();

    return ub;
}

struct io_write : llama_io_write_i {
    std::vector<uint8_t> buf;

    void write(const void * src, size_t size) override {
        const uint8_t * p = (const uint8_t *) src;
        buf.insert(buf.end(), p, p + size);
    }
    void write_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        const size_t o = buf.size();
        buf.resize(o + size);
        ggml_backend_tensor_get(tensor, buf.data() + o, offset, size);
    }
    size_t n_bytes() override { return buf.size(); }
};

struct io_read : llama_io_read_i {
    const std::vector<uint8_t> & buf;
    size_t pos = 0;

    explicit io_read(const std::vector<uint8_t> & buf) : buf(buf) {}

    void read(void * dst, size_t size) override {
        GGML_ASSERT(pos + size <= buf.size());
        memcpy(dst, buf.data() + pos, size);
        pos += size;
    }
    void read_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        GGML_ASSERT(pos + size <= buf.size());
        ggml_backend_tensor_set(tensor, buf.data() + pos, offset, size);
        pos += size;
    }
    size_t n_bytes() override { return pos; }
};

// the counts of one child; every field but bad must be above 0 in the end (the paths ran)
struct counts {
    int64_t tokens    = 0; // tokens whose list was checked
    int64_t bad       = 0; // tokens whose list is wrong
    int64_t tails     = 0; // tokens with at least one tail cell
    int64_t pools     = 0; // tokens with at least one visible pool
    int64_t nonrise   = 0; // tokens whose list does not rise in the cells
    int64_t tied      = 0; // tokens whose list holds cells of one position (M-RoPE images)
    int64_t window    = 0; // ubatches whose window starts past cell 0 (qwen4.qsa_kv_window)
    int64_t multi     = 0; // tokens of a sequence whose pools do not start at pool 0 (several sequences in the ubatch)
    int64_t shared    = 0; // tokens whose list holds a cell of another sequence too (seq_cp)
    int64_t restores  = 0; // state reads
    int64_t reserves  = 0; // reserves between ubatches
    int64_t placement = 0; // tokens of sequence 0 compared between the two placements
    int64_t place_bad = 0; // of them, with another list of positions
    int64_t moved     = 0; // of them, with the same positions on other cells
    int64_t holes     = 0; // tokens whose list skips a position (non-contiguous retained positions)
    int64_t pinned    = 0; // tokens of the {0, 3} / {0, 2, 3} / pool boundary fixtures whose nv and slots were checked by hand
};

counts cnt;

// one run of the edits of a configuration: a memory, the batches, the check of every ubatch
struct runner {
    const config & cfg;
    llama_model  & model;
    const bool     mixed; // the other sequences take cells between those of sequence 0
    const bool     kv_window;

    const uint32_t kv_size = 1024;
    const uint32_t kpool;

    std::unique_ptr<llama_memory_hybrid_idx> mem;

    // the list of positions and the list of cells of every token of sequence 0, in the order of the ubatches
    std::vector<std::vector<llama_pos>> seq0;
    std::vector<std::vector<uint32_t>>  seq0_cells;

    // > 0 while a hand-pinned fixture runs: 1 = {0, 3}, 2 = {0, 2, 3}, 3 = positions 0..3 and 8..11
    int pinned_case = 0;

    int step = 0;
    int n_print = 0;

    runner(const config & cfg, llama_model & model, bool mixed) :
            cfg(cfg), model(model), mixed(mixed), kv_window(ggml_kperf_on(GGML_KPERF_QWEN4_QSA_KV_WINDOW)), kpool(model.hparams.indexer_kpool) {
        mem.reset(new llama_memory_hybrid_idx(model, false, GGML_TYPE_F16, GGML_TYPE_F16, false, kv_size, 0, LLAMA_SWA_TYPE_NONE,
            GGML_TYPE_F32, GGML_TYPE_F32, cfg.n_seq, cfg.n_seq, 0, false, false, cfg.unified,
            [](int32_t il) { return il >= 1; }, [](int32_t) { return false; }, [](int32_t il) { return il >= 1; }));
    }

    llama_pos next_pos(llama_seq_id s) const {
        return std::max<llama_pos>(mem->seq_pos_max(s) + 1, 0);
    }

    // the (position, cell) pairs of sequence s in the cells of its stream, sorted
    std::vector<std::pair<llama_pos, uint32_t>> seq_cells(llama_seq_id s) const {
        const auto & cells = mem->get_mem_idx()->get_cells(s);
        std::vector<std::pair<llama_pos, uint32_t>> res;
        for (uint32_t c = 0; c < cells.size(); ++c) {
            if (!cells.is_empty(c) && cells.seq_has(c, s)) {
                res.emplace_back(cells.pos_get(c), c);
            }
        }
        std::sort(res.begin(), res.end());
        return res;
    }

    void check(const llama_memory_hybrid_idx_context & ctx, const llama_ubatch & ub, const llama_kv_cache::slot_info & sinfo) {
        const uint32_t n_t     = ub.n_tokens;
        const uint32_t n_pool  = ctx.get_n_kpool();
        const uint32_t n_new_g = ctx.get_n_kpool_new();

        // the attention views as qwen4exp makes them
        uint32_t c0   = 0;
        uint32_t n_kv = ctx.get_idx()->get_n_kv();
        if (kv_window) {
            ctx.get_kv_window(c0, n_kv);
        }
        cnt.window += c0 > 0;

        ggml_init_params ip = { ggml_tensor_overhead()*16, nullptr, true };
        ggml_context_ptr gctx(ggml_init(ip));
        ggml_context * c = gctx.get();
        ggml_tensor * pool_cells = ggml_new_tensor_1d(c, GGML_TYPE_I32, n_pool);
        ggml_tensor * pool_idxs  = ggml_new_tensor_2d(c, GGML_TYPE_I32, kpool, n_pool);
        ggml_tensor * pool_range = ggml_new_tensor_2d(c, GGML_TYPE_I32, 2, n_t);
        ggml_tensor * pool_mask  = ggml_new_tensor_2d(c, GGML_TYPE_F16, n_pool, n_t);
        ggml_tensor * tail_idxs  = ggml_new_tensor_2d(c, GGML_TYPE_I32, kpool - 1, n_t);
        ggml_tensor * new_idxs   = ggml_new_tensor_2d(c, GGML_TYPE_I32, kpool, n_new_g);
        ggml_tensor * new_rep    = ggml_new_tensor_1d(c, GGML_TYPE_I64, n_new_g);
        ggml_tensor * new_pos    = ggml_new_tensor_1d(c, GGML_TYPE_I32, 4*n_new_g);
        ggml_tensor * pool_cells2 = ggml_new_tensor_1d(c, GGML_TYPE_I32, n_pool);
        ggml_tensor * pool_idxs2  = ggml_new_tensor_2d(c, GGML_TYPE_I32, kpool, n_pool);
        ggml_tensor * tail_idxs2  = ggml_new_tensor_2d(c, GGML_TYPE_I32, kpool - 1, n_t);

        ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors_from_buft(c, ggml_backend_cpu_buffer_type()));
        GGML_ASSERT(buf);
        ggml_backend_buffer_clear(buf.get(), 0x5a);

        const uint32_t kv_n = kv_window ? n_kv : 0;
        ctx.set_input_kpool(pool_cells, pool_idxs, pool_range, tail_idxs, nullptr, new_idxs, new_rep, &ub, new_pos, nullptr, nullptr, 0, c0, kv_n);
        // the F16 mask of the same pools
        ctx.set_input_kpool(pool_cells2, pool_idxs2, pool_mask, tail_idxs2, nullptr, new_idxs, new_rep, &ub, new_pos, nullptr, nullptr, 0, c0, kv_n);

        const auto fail = [&](uint32_t i, const char * what) {
            ++cnt.bad;
            if (n_print++ < 10) {
                fprintf(stderr, "FAIL: %s%s step %d token %u (seq %d pos %d): %s\n", cfg.name, mixed ? " mixed" : "", step, i,
                        ub.seq_id[i][0], ub.pos[i], what);
            }
        };

        const uint32_t n_tps = (uint32_t) sinfo.size();
        const uint32_t kv_sz = mem->get_mem_idx()->get_size();
        const auto & cells_all = mem->get_mem_idx();

        // the list as the builder reads it from one input set: the visible pools (by the range, or by the F16 mask) in pool id order
        // with their members, then the tail slots from k = kpool - 2 down; false (and a FAIL) when an entry is out of the view
        const auto read_list = [&](uint32_t i, const int32_t * pcell, const int32_t * pidx, const int32_t * tidx, int32_t p0, int32_t nv,
                const ggml_fp16_t * pm, uint32_t strm, std::vector<uint32_t> & list) {
            for (uint32_t ip = 0; ip < n_pool; ++ip) {
                bool vis = (int32_t) ip >= p0 && (int32_t) ip < p0 + nv;
                if (pm) {
                    const float v = ggml_fp16_to_fp32(pm[(size_t) i*n_pool + ip]);
                    if (v != 0.0f && !(std::isinf(v) && v < 0.0f)) {
                        fail(i, "an F16 pool mask value other than 0 and -inf");
                        return false;
                    }
                    vis = v == 0.0f;
                }
                if (!vis) {
                    continue;
                }
                for (uint32_t k = 0; k < kpool; ++k) {
                    const int32_t x = pidx[(size_t) ip*kpool + k];
                    if (x < 0 || (uint32_t) x >= n_kv) {
                        fail(i, "a visible pool has a member out of the attention view");
                        return false;
                    }
                    list.push_back((uint32_t) x + c0);
                }
                if (pcell[ip] != (int32_t) ((int64_t) strm*kv_sz + list.back())) {
                    fail(i, "the pooled key of a visible pool is not in the row of its last member");
                    return false;
                }
            }
            for (int k = (int) kpool - 2; k >= 0; --k) {
                const int32_t x = tidx[(size_t) i*(kpool - 1) + k];
                if (x == (int32_t) n_kv) {
                    continue; // absent
                }
                if (x < 0 || (uint32_t) x > n_kv) {
                    fail(i, "a tail cell out of the attention view");
                    return false;
                }
                list.push_back((uint32_t) x + c0);
            }
            return true;
        };

        const int32_t     * pr = (const int32_t *) pool_range->data;
        const ggml_fp16_t * pm = (const ggml_fp16_t *) pool_mask->data;

        for (uint32_t i = 0; i < n_t; ++i) {
            const llama_seq_id s    = ub.seq_id[i][0];
            const llama_pos    p    = ub.pos[i];
            const uint32_t     strm = sinfo.strm[i / n_tps];
            const uint32_t     own  = sinfo.idxs[i / n_tps][i % n_tps];
            ++cnt.tokens;

            // the truth: the cells of the sequence up to the token's own cell; the rank r of the token is its index there
            auto truth = seq_cells(s);
            const uint32_t n_pools_seq = (uint32_t) truth.size() / kpool;
            const auto at = std::find(truth.begin(), truth.end(), std::make_pair(p, own));
            if (at == truth.end()) {
                fail(i, "the token's own cell is not a cell of its sequence at its position");
                continue;
            }
            const uint32_t r = (uint32_t) (at - truth.begin());
            truth.erase(at + 1, truth.end());

            // the pool range and every tail slot of both input sets by the rank: nv = min(pools, (r + 1) / kpool), slot k = the cell
            // of rank r - k for k < (r + 1) % kpool, else the n_kv sentinel
            const int32_t p0 = pr[2*i + 0];
            const int32_t nv = pr[2*i + 1];
            if (p0 < 0 || nv < 0 || (uint32_t) (p0 + nv) >= n_pool) {
                fail(i, "pool range out of the pool list");
                continue;
            }
            if ((uint32_t) nv != std::min(n_pools_seq, (r + 1)/kpool)) {
                fail(i, "nv is not min(pools of the sequence, (rank + 1) / kpool)");
                continue;
            }
            const uint32_t n_tail = (r + 1) % kpool;
            bool ok = true;
            for (const ggml_tensor * tt : { tail_idxs, tail_idxs2 }) {
                const int32_t * tidx = (const int32_t *) tt->data;
                for (uint32_t k = 0; k + 1 < kpool; ++k) {
                    const int32_t want = k < n_tail ? (int32_t) (truth[r - k].second - c0) : (int32_t) n_kv;
                    ok = ok && tidx[(size_t) i*(kpool - 1) + k] == want;
                }
            }
            if (!ok) {
                fail(i, "a tail slot is not the cell of rank r - k (k < (r + 1) % kpool) or the n_kv sentinel");
                continue;
            }
            cnt.pools += nv > 0;
            cnt.multi += p0 > 0;
            cnt.tails += n_tail > 0;

            // the list from each input set against the same truth
            std::vector<uint32_t> list, list2;
            if (!read_list(i, (const int32_t *) pool_cells->data, (const int32_t *) pool_idxs->data, (const int32_t *) tail_idxs->data,
                           p0, nv, nullptr, strm, list) ||
                !read_list(i, (const int32_t *) pool_cells2->data, (const int32_t *) pool_idxs2->data, (const int32_t *) tail_idxs2->data,
                           0, 0, pm, strm, list2)) {
                continue;
            }
            for (const std::vector<uint32_t> * l : { &list, &list2 }) {
                size_t j = 0;
                while (j < l->size() && j < truth.size() && (*l)[j] == truth[j].second) {
                    ++j;
                }
                if (j != l->size() || j != truth.size()) {
                    char msg[256];
                    snprintf(msg, sizeof(msg), "the list of the %s input set (%zu cells, %u tails) is not the cells of the sequence in "
                            "position order (%zu cells), first difference at %zu", l == &list ? "range" : "F16 mask", l->size(), n_tail,
                            truth.size(), j);
                    fail(i, msg);
                    ok = false;
                    break;
                }
            }
            if (!ok) {
                continue;
            }

            bool rise  = true;
            bool tie   = false;
            bool other = false;
            bool hole  = false;
            const auto & cells = cells_all->get_cells(s);
            for (size_t j = 0; j < list.size(); ++j) {
                rise  = rise && (j == 0 || list[j] > list[j - 1]);
                tie   = tie  || (j > 0 && truth[j].first == truth[j - 1].first);
                hole  = hole || (j > 0 && truth[j].first > truth[j - 1].first + 1);
                other = other || cells.seq_count(list[j]) > 1;
            }
            cnt.nonrise += !rise;
            cnt.tied    += tie;
            cnt.shared  += other;
            cnt.holes   += hole;

            // the hand-pinned fixtures: the list of positions and, for the named tokens, nv and every slot
            if (pinned_case > 0 && s == 0) {
                const std::vector<llama_pos> all = pinned_case == 1 ? std::vector<llama_pos>{ 0, 3 } : pinned_case == 2 ?
                        std::vector<llama_pos>{ 0, 2, 3 } : std::vector<llama_pos>{ 0, 1, 2, 3, 8, 9, 10, 11 };
                std::vector<llama_pos> got;
                for (const auto & t : truth) {
                    got.push_back(t.first);
                }
                const auto end = std::find(all.begin(), all.end(), p);
                const int32_t * tidx = (const int32_t *) tail_idxs->data + (size_t) i*(kpool - 1);
                const auto cell_of = [&](uint32_t q) { return (int32_t) (truth[q].second - c0); };
                bool pin = end != all.end() && got == std::vector<llama_pos>(all.begin(), end + 1);
                bool named = true;
                if (pinned_case == 1 && p == 3) {
                    // rank 1: no pool, slots [cell(3), cell(0), sentinel]
                    pin = pin && nv == 0 && tidx[0] == cell_of(1) && tidx[1] == cell_of(0) && tidx[2] == (int32_t) n_kv;
                } else if (pinned_case == 2 && p == 3) {
                    // rank 2: no pool, slots [cell(3), cell(2), cell(0)]
                    pin = pin && nv == 0 && tidx[0] == cell_of(2) && tidx[1] == cell_of(1) && tidx[2] == cell_of(0);
                } else if (pinned_case == 3 && p == 8) {
                    // rank 4: pool 0 (positions 0..3), slots [cell(8), sentinel, sentinel]
                    pin = pin && nv == 1 && tidx[0] == cell_of(4) && tidx[1] == (int32_t) n_kv && tidx[2] == (int32_t) n_kv;
                } else if (pinned_case == 3 && p == 11) {
                    // rank 7: pools 0 and 1 (positions 0..3, 8..11), no tail
                    pin = pin && nv == 2 && tidx[0] == (int32_t) n_kv && tidx[1] == (int32_t) n_kv && tidx[2] == (int32_t) n_kv;
                } else {
                    named = false;
                }
                if (!pin) {
                    fail(i, "a hand-pinned fixture ({0, 3}, {0, 2, 3}, a jump onto a pool boundary) has another nv, slot or list of positions");
                    continue;
                }
                cnt.pinned += named;
            }

            if (s == 0) {
                std::vector<llama_pos> lp;
                for (const auto & t : truth) {
                    lp.push_back(t.first);
                }
                seq0.push_back(std::move(lp));
                seq0_cells.push_back(list);
            }
        }
    }

    // one batch of ubatches, as llama_context::decode runs it
    void batch(const std::vector<std::vector<group>> & ubg) {
        std::vector<llama_ubatch> ubs;
        for (const auto & g : ubg) {
            ubs.push_back(make_ubatch(g, cfg.n_pos));
        }
        GGML_ASSERT(mem->get_mem_recr()->prepare(ubs));
        auto heads = mem->get_mem_attn()->prepare(ubs);
        GGML_ASSERT(!heads.empty());
        llama_memory_hybrid_idx_context ctx(mem.get(), heads, heads, ubs);
        GGML_ASSERT(ctx.get_status() == LLAMA_MEMORY_STATUS_SUCCESS);
        size_t iu = 0;
        do {
            GGML_ASSERT(ctx.apply());
            check(ctx, ctx.get_ubatch(), heads[iu++]);
            ++step;
        } while (ctx.next());
    }

    std::vector<tok> text(llama_pos p0, uint32_t n) const {
        std::vector<tok> res;
        for (uint32_t i = 0; i < n; ++i) {
            res.push_back({ p0 + (llama_pos) i, p0 + (llama_pos) i, p0 + (llama_pos) i });
        }
        return res;
    }

    // M-RoPE image: tokens at one position with distinct 2D positions
    std::vector<tok> image(llama_pos p, uint32_t n) const {
        std::vector<tok> res;
        for (uint32_t i = 0; i < n; ++i) {
            res.push_back({ p, p + (llama_pos) (i / 3), p + (llama_pos) (i % 3) });
        }
        return res;
    }

    // n tokens of sequence 0 in ubatches of n_ub; mixed: each ubatch also holds as many tokens of sequence o
    void run0(uint32_t n, uint32_t n_ub, llama_seq_id o) {
        std::vector<std::vector<group>> ubg;
        const llama_pos p0 = next_pos(0);
        const llama_pos q0 = next_pos(o);
        for (uint32_t i = 0; i < n; i += n_ub) {
            const uint32_t m = std::min(n_ub, n - i);
            std::vector<group> g = { { 0, text(p0 + (llama_pos) i, m) } };
            if (mixed) {
                g.push_back({ o, text(q0 + (llama_pos) i, m) });
            }
            ubg.push_back(g);
        }
        batch(ubg);
    }

    void decode0(uint32_t steps, llama_seq_id o) {
        for (uint32_t i = 0; i < steps; ++i) {
            run0(1, 1, o);
        }
    }

    void other(llama_seq_id s, uint32_t n, uint32_t n_ub) {
        if (!mixed) {
            return;
        }
        const llama_pos p0 = next_pos(s);
        std::vector<std::vector<group>> ubg;
        for (uint32_t i = 0; i < n; i += n_ub) {
            ubg.push_back({ { s, text(p0 + (llama_pos) i, std::min(n_ub, n - i)) } });
        }
        batch(ubg);
    }

    void reserve() {
        // a graph reserve between ubatches regroups the layout without the input rows of qwen4.kpool_inc
        auto ctx = mem->init_full();
        GGML_ASSERT(ctx->get_status() == LLAMA_MEMORY_STATUS_SUCCESS);
        ++cnt.reserves;
    }

    void state_roundtrip(llama_seq_id s) {
        io_write w;
        mem->state_write(w, s);
        GGML_ASSERT(mem->seq_rm(s, -1, -1));
        // the restore takes other cells while another sequence holds the lowest ones
        other(1, 5, 5);
        io_read r(w.buf);
        mem->state_read(r, s);
        GGML_ASSERT(r.pos == w.buf.size());
        ++cnt.restores;
    }

    // one ubatch of sequence 0 at the given positions (rising, with holes)
    void run0_at(const std::vector<llama_pos> & pos) {
        std::vector<tok> t;
        for (llama_pos p : pos) {
            t.push_back({ p, p, p });
        }
        batch({ { { 0, t } } });
    }

    void run() {
        // retained {0, 3}: the token of position 3 has rank 1 (no pool, two tail cells); {0, 2, 3}; a jump onto a pool boundary
        pinned_case = 1;
        run0_at({ 0, 3 });
        GGML_ASSERT(mem->seq_rm(0, -1, -1));
        pinned_case = 2;
        run0_at({ 0, 2, 3 });
        GGML_ASSERT(mem->seq_rm(0, -1, -1));
        pinned_case = 3;
        run0_at({ 0, 1, 2, 3, 8, 9, 10, 11 });
        GGML_ASSERT(mem->seq_rm(0, -1, -1));
        pinned_case = 0;

        // sequence 1 takes the first cells (more than one window of 256), then 0 and 2 share ubatches
        other(1, 300, 64);
        run0(37, 16, 2);
        decode0(30, 1);

        // MTP rollbacks inside a pool: 4 tokens, keep 1, 2 or 3 of them
        for (int r = 0; r < 6; ++r) {
            const llama_pos p = next_pos(0);
            run0(4, 4, 1);
            GGML_ASSERT(mem->seq_rm(0, p + 1 + r % 3, -1));
            if (mixed) {
                GGML_ASSERT(mem->seq_rm(1, next_pos(1) - 2, -1));
            }
            decode0(1, 2);
        }

        // sequence 1 goes: its cells below the cells of sequence 0 take its next tokens, which then do not rise
        if (mixed) {
            GGML_ASSERT(mem->seq_rm(1, -1, -1));
        }
        decode0(25, 2);
        reserve();
        decode0(3, 2);

        // qwen4exp refuses a middle range and a prefix (position 0, which every path keeps), before any change: the next tokens see
        // the same lists. (seq_pos_min of this memory is the recurrent cell's position, the last one.)
        GGML_ASSERT(!mem->seq_rm(0, 40, 47));
        GGML_ASSERT(!mem->seq_rm(0, 0, 1));
        decode0(2, 2);

        // a hole in the middle with the edits qwen4exp takes: the suffix from 40 goes and the sequence goes on at 47, so the pools
        // after the hole regroup
        GGML_ASSERT(mem->seq_rm(0, 40, -1));
        run0_at({ 47 });
        decode0(8, 2);

        // a hole closed by a shift (M-RoPE caches take no seq_add): the last 2 positions go, 2 tokens come 3 positions later, the
        // shift moves them back
        if (!cfg.draft) {
            const llama_pos p = next_pos(0) - 2;
            GGML_ASSERT(mem->seq_rm(0, p, -1));
            run0_at({ p + 3, p + 4 });
            mem->seq_add(0, p + 3, -1, -3);
            decode0(5, 2);
        }

        if (cfg.draft) {
            // an image: several cells at one position, then text one position later
            const llama_pos p = next_pos(0);
            std::vector<group> g = { { 0, image(p, 7) } };
            if (mixed) {
                g.push_back({ 2, text(next_pos(2), 7) });
            }
            batch({ g });
            decode0(6, 2);
        }

        // whole copy of sequence 0 into sequence 2 (in a unified cache: shared cells), then both go on
        if (mixed) {
            GGML_ASSERT(mem->seq_rm(2, -1, -1));
            mem->seq_cp(0, 2, -1, -1);
            for (int r = 0; r < 6; ++r) {
                run0(2, 2, 2);
            }
            other(2, 9, 4);
        } else {
            for (int r = 0; r < 6; ++r) {
                run0(2, 2, 2);
            }
        }
        decode0(4, 1);

        // a state write and read of sequence 0, with an edit pending (a rollback of its last 3 positions)
        GGML_ASSERT(mem->seq_rm(0, next_pos(0) - 3, -1));
        state_roundtrip(0);
        decode0(7, 1);
        reserve();
        state_roundtrip(0);
        run0(13, 8, 1);
        decode0(5, 1);
    }
};

int run_child(bool inc, bool persist, bool window, int fd) {
    for (const char * v : { "GGML_KPERF_OFF", "GGML_KPERF_TRACE" }) {
        unsetenv(v);
    }
    std::string off;
    for (const auto & [on, name] : { std::make_pair(inc, "qwen4.kpool_inc"), std::make_pair(persist, "qwen4.kpool_persist"),
                                     std::make_pair(window, "qwen4.qsa_kv_window") }) {
        if (!on) {
            off += std::string(off.empty() ? "" : ",") + name;
        }
    }
    if (!off.empty()) {
        setenv("GGML_KPERF_OFF", off.c_str(), 1);
    }
    llama_log_set([](ggml_log_level, const char *, void *) {}, nullptr);

    llama_backend_init();
    ggml_kperf_set_thread_model("qwen4exp");
    GGML_ASSERT(ggml_kperf_on(GGML_KPERF_QWEN4_KPOOL_INC) == inc);
    GGML_ASSERT(ggml_kperf_on(GGML_KPERF_QWEN4_KPOOL_PERSIST) == persist);
    GGML_ASSERT(ggml_kperf_on(GGML_KPERF_QWEN4_QSA_KV_WINDOW) == window);

    for (const auto & cfg : configs) {
        std::unique_ptr<llama_model> model(llama_model_create(LLM_ARCH_QWEN4EXP, llama_model_default_params()));
        auto & hp = model->hparams;
        hp = {};
        hp.n_layer_all = 3;
        hp.n_embd_head_k_full = 4;
        hp.n_embd_head_v_full = 4;
        hp.n_head_arr.fill(1);
        hp.n_head_kv_arr.fill(1);
        std::iota(hp.kv_source_impl.begin(), hp.kv_source_impl.end(), 0);
        hp.indexer_head_size      = 4;
        hp.indexer_kpool          = 4;
        hp.indexer_kpool_row      = 2;
        hp.indexer_top_k          = 64;
        hp.indexer_kpool_by_order = true;
        if (cfg.draft) {
            hp.rope_type   = LLAMA_ROPE_TYPE_IMROPE;
            hp.ple_n_heads = 0;
        } else {
            hp.ple_n_heads = 1;
        }
        model->layers.resize(hp.n_layer_all);

        runner alone(cfg, *model, false);
        alone.run();
        runner mixed(cfg, *model, true);
        mixed.run();

        // the same edits of sequence 0 give its tokens the same lists of positions; some of them on other cells
        if (alone.seq0.size() != mixed.seq0.size() || alone.seq0_cells.size() != alone.seq0.size() || mixed.seq0_cells.size() != mixed.seq0.size()) {
            fprintf(stderr, "FAIL: %s: sequence 0 has %zu tokens alone and %zu mixed\n", cfg.name, alone.seq0.size(), mixed.seq0.size());
            ++cnt.place_bad;
        } else {
            for (size_t i = 0; i < alone.seq0.size(); ++i) {
                ++cnt.placement;
                cnt.moved += alone.seq0[i] == mixed.seq0[i] && alone.seq0_cells[i] != mixed.seq0_cells[i];
                if (alone.seq0[i] != mixed.seq0[i]) {
                    if (cnt.place_bad++ < 10) {
                        fprintf(stderr, "FAIL: %s: token %zu of sequence 0 has another list of positions mixed (%zu) than alone (%zu)\n",
                                cfg.name, i, mixed.seq0[i].size(), alone.seq0[i].size());
                    }
                }
            }
        }
    }

    FILE * out = fdopen(fd, "w");
    fprintf(out, "tokens %" PRId64 " bad %" PRId64 " tails %" PRId64 " pools %" PRId64 " nonrise %" PRId64 " tied %" PRId64 " window %" PRId64
            " multi %" PRId64 " shared %" PRId64 " restores %" PRId64 " reserves %" PRId64 " placement %" PRId64 " place_bad %" PRId64
            " moved %" PRId64 " holes %" PRId64 " pinned %" PRId64 "\n",
            cnt.tokens, cnt.bad, cnt.tails, cnt.pools, cnt.nonrise, cnt.tied, cnt.window, cnt.multi, cnt.shared, cnt.restores,
            cnt.reserves, cnt.placement, cnt.place_bad, cnt.moved, cnt.holes, cnt.pinned);
    fclose(out);

    llama_backend_free();
    return 0;
}

std::string run_path(bool inc, bool persist, bool window) {
    int fds[2];
    GGML_ASSERT(pipe(fds) == 0);
    fflush(stdout);
    fflush(stderr);
    const pid_t pid = fork();
    GGML_ASSERT(pid >= 0);
    if (pid == 0) {
        close(fds[0]);
        _exit(run_child(inc, persist, window, fds[1]));
    }
    close(fds[1]);
    std::string res;
    char buf[4096];
    ssize_t n;
    while ((n = read(fds[0], buf, sizeof(buf))) > 0) {
        res.append(buf, (size_t) n);
    }
    close(fds[0]);
    int status = 0;
    waitpid(pid, &status, 0);
    if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) {
        fprintf(stderr, "child (inc %d, persist %d, window %d) failed, status %d\n", (int) inc, (int) persist, (int) window, status);
        return std::string();
    }
    return res;
}

}

int main() {
    struct path {
        bool inc, persist, window;
    };
    std::vector<path> paths;
    for (int m = 7; m >= 0; --m) {
        paths.push_back({ (m & 4) != 0, (m & 2) != 0, (m & 1) != 0 });
    }

    int n_fail = 0;
    for (const auto & p : paths) {
        const std::string res = run_path(p.inc, p.persist, p.window);
        printf("inc %d persist %d window %d: %s", (int) p.inc, (int) p.persist, (int) p.window, res.empty() ? "no result\n" : res.c_str());
        counts c;
        const int n = res.empty() ? 0 : sscanf(res.c_str(),
                "tokens %" SCNd64 " bad %" SCNd64 " tails %" SCNd64 " pools %" SCNd64 " nonrise %" SCNd64 " tied %" SCNd64 " window %" SCNd64
                " multi %" SCNd64 " shared %" SCNd64 " restores %" SCNd64 " reserves %" SCNd64 " placement %" SCNd64 " place_bad %" SCNd64
                " moved %" SCNd64 " holes %" SCNd64 " pinned %" SCNd64,
                &c.tokens, &c.bad, &c.tails, &c.pools, &c.nonrise, &c.tied, &c.window, &c.multi, &c.shared, &c.restores, &c.reserves,
                &c.placement, &c.place_bad, &c.moved, &c.holes, &c.pinned);
        // the 4 pinned tokens ({0, 3}: pos 3; {0, 2, 3}: pos 3; the jump: pos 8, 11) in 3 configurations x 2 placements
        bool ok = n == 16 && c.bad == 0 && c.place_bad == 0 && c.pinned == 24;
        // every path ran: each count of a covered case is above 0 (the window only with qwen4.qsa_kv_window on)
        for (const int64_t v : { c.tokens, c.tails, c.pools, c.nonrise, c.tied, c.multi, c.shared, c.restores, c.reserves, c.placement, c.moved,
                                 c.holes }) {
            ok = ok && v > 0;
        }
        ok = ok && (p.window ? c.window > 0 : c.window == 0);
        if (!ok) {
            printf("FAIL: inc %d persist %d window %d: a wrong list, another list of positions, or a case that did not run\n",
                   (int) p.inc, (int) p.persist, (int) p.window);
            ++n_fail;
        }
    }
    if (n_fail > 0) {
        printf("test-qwen4-kpool-layout: FAIL (%d of %zu paths)\n", n_fail, paths.size());
        return 1;
    }
    printf("test-qwen4-kpool-layout: OK (%zu paths)\n", paths.size());
    return 0;
}
