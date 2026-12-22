// qwen4exp k-pool inputs in the three modes of set_input_kpool (llama_kpool_mode), at module level (no graph, CPU).
// inputs: on every ubatch of one sequence, ROWS_ONLY fills pool_idxs, the pool range, tail_idxs and the new-pool rows with the same
//   bytes as SCORED, and leaves the buffers it does not take alone. The list a per-token attention reads in ROWS_ONLY (the members of
//   the pools in the range [p0, p0 + nv) in pool order, then the tail slots from k = kpool - 2 down to 0) is the cells of the token's
//   sequence sorted by position and cell up to its own cell: an oracle from the cells of the cache (seq_has, pos_get), not from the
//   k-pool layout. Positions with holes, cells that do not rise, suffix removals and a state write / read are on the paths. SCORED
//   with the dense F16 pool mask of the stock selector and the own range of qwen4.qsa_tok (tok_range): the own range has the bytes of
//   the ROWS_ONLY range, the mask is +0 exactly in it and -inf elsewhere, the other inputs are those of SCORED with the I32 range.
//   Deep: one sequence of 2120 cells in a fresh memory, SCORED ubatches of T 1024, 1016, 16 and 64 whose rows see up to 530 pools; the
//   own range must have been seen at nv 512, 513 and above at T >= 8 (the stock selector of class F scores rows past n_top 512).
// stamps: with host records of qwen4.qsa_kcompact (llama_memory_hybrid_idx::kcmp_host_records_for_test), one call per ubatch as the
//   graph makes it. A ROWS_ONLY call plans no slot (records, refresh count and inflight unchanged) and stamps every row the graph
//   writes (k_idxs, the rep rows of new_pool_rep). A model of the device tables copies a row into a slot only in a SCORED step that
//   plans the copy; the code of every pool of a SCORED step must be its slot when the slot holds the current bytes of its row, else a
//   copy into that slot (-1, no slot, is not allowed: the tables have room for every pool), and the refresh count must be the copies.
//   ROWS_ONLY pieces of T 1024 and 5 up to 512 pools, then a SCORED step at 513 (T-DZ1 at module level). Each ROWS_ONLY step is checked
//   against the mode rule: all are ubatches the rule gives ROWS_ONLY, but one stress step of the memory API (2046 + 6 tokens, the
//   boundary case, which the rule sends to SCORED). The reachable in-place rewrite: a suffix removal back to 2042 tokens, ROWS_ONLY
//   T 6 up to 2048 (pools 510 and 511 written again in their cells), then SCORED T 4: it copies exactly pools 510, 511 and 512.
// rule: the k-pool mode of a ubatch (llama_kpool_mode_f) from the visible complete own pools of its rows after its own
//   cells (nv_max, by retained rank) and its owners, in fresh memories, kpool 4 and n_top 512: a piece crossing 512 -> 513 pools, the
//   T-DZ5 cases (512 + 0 tail at T 8, 511 + 0 tail at T 5, 511 + 3 tail at T 5), a ubatch of a dense and a band sequence, T 4, T 5 and
//   T 1024 from an empty sequence, T 1024 up to 512 and to 513 pools, a position jump (ranks count, not positions), and the MTP draft,
//   which never takes ROWS_ONLY. The owner flag is asserted in every case; two owners far below n_top against one owner at the same T
//   and nv check the owner gate alone. An unknown nv_max (pools not by order, the reserve states) gives SCORED, also at n_top UINT32_MAX.
// pad: the padding of the re-pool and of the pool table in SCORED (PAD-1 at module level), against an oracle of the pools of
//   every sequence from the cells of the cache: a padded re-pool entry gathers the dummy cell (token 0's) as every member, never the cell
//   it writes, and that cell is empty (a cell of no sequence, in the ubatch or outside it, so the pooled-key cell (rep) of no pool) and
//   the cell of no other entry; the real entries are pools of the oracle and hold every pool with a cell of the ubatch; the pooled-key
//   cell of every real pool of the table is its rep, a padded row of the table is the dummy cell with the n_kv sentinel as members; the
//   range of every token is its own pools, never a padded row. The pads, and pads above a rep below them that no entry took (also a rep
//   at cell 0, where the cells of a sequence do not rise), are counted.
// key: the states of T-G1 at module level, kpool 4 and n_top 512: T 6 of one sequence at 512 own pools, then at
//   513, then a suffix removal and the same T 6 at 512 again give ROWS_ONLY, SCORED, ROWS_ONLY while every other part of the graph key
//   that the memory gives (T, n_kv, the window start, the padded pool count, the padded re-pool count) stays equal (another sequence's
//   cells inside the first one's keep n_kv in one padding step); T 6 at 63 and at 64 own pools are both ROWS_ONLY and differ only in
//   the padded pool count (64 -> 128). So in a graph the mode alone decides a reuse across 512 -> 513 -> 512, and the pool-list shape
//   alone one across 63 -> 64.
// Target: qwen4.qsa_rows_one (T=1) and qwen4.qsa_rows_few (T=2..4) control the 512 -> 513 -> 512 transition, reserve and rewritten pool refresh.
// Each combination with qwen4.kpool_inc and qwen4.qsa_kv_window runs in a child process, as kperf reads the environment once.
// A failed check prints its reason (the first 20) and its name; the output closes with the checks of each path, the names of
// the failed ones and the total, rc 1 on a failed check, a child that failed or a case that did not run (a count of 0).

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
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <string>
#include <utility>
#include <vector>

namespace {

int n_checks = 0;
std::vector<std::string> failed; // the names of the failed checks, in order

// a check is named by its kind and its step; the failed ones are printed (the first 20 with the reason) and listed by name
void check(bool ok, const std::string & name, const std::string & why) {
    ++n_checks;
    if (!ok) {
        if (failed.size() < 20) {
            fprintf(stderr, "FAIL %s: %s\n", name.c_str(), why.c_str());
        }
        failed.push_back(name);
    }
}

// a ubatch of groups of the same size, one sequence each, in the order given
llama_ubatch make_ubatch_groups(const std::vector<std::pair<llama_seq_id, std::vector<llama_pos>>> & groups) {
    const uint32_t n_st = (uint32_t) groups[0].second.size();
    const uint32_t n    = n_st*(uint32_t) groups.size();

    llama_ubatch ub = {};
    ub.data = std::make_shared<llama_ubatch::data_t>();
    auto & d = *ub.data;

    d.token.assign(n, 1);
    d.n_seq_id.assign(n, 1);
    d.seq_id.resize(n);
    d.output.assign(n, 1);
    d.seq_idx.assign(LLAMA_MAX_SEQ, -1);
    for (const auto & [s, pos] : groups) {
        GGML_ASSERT(pos.size() == n_st);
        d.pos.insert(d.pos.end(), pos.begin(), pos.end());
        d.seq_id_data.insert(d.seq_id_data.end(), n_st, s);
        if (std::find(d.seq_id_unq.begin(), d.seq_id_unq.end(), s) == d.seq_id_unq.end()) {
            d.seq_id_unq.push_back(s);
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
    ub.n_pos        = 1;
    ub.token        = d.token.data();
    ub.pos          = d.pos.data();
    ub.n_seq_id     = d.n_seq_id.data();
    ub.seq_id       = d.seq_id.data();
    ub.seq_id_unq   = d.seq_id_unq.data();
    ub.seq_idx      = d.seq_idx.data();
    ub.output       = d.output.data();

    return ub;
}

llama_ubatch make_ubatch(llama_seq_id seq, const std::vector<llama_pos> & pos) {
    return make_ubatch_groups({ { seq, pos } });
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

// the counts of one child, every one above 0 in the end (the cases ran)
struct counts {
    int64_t tokens  = 0; // tokens whose ROWS_ONLY list was compared with the oracle (counted by the oracle, pass or fail)
    int64_t full    = 0; // of them, tokens with (rank + 1) % kpool == 0: their list ends with a complete own pool
    int64_t holes   = 0; // of them, tokens whose list skips a position
    int64_t nonrise = 0; // of them, tokens whose list does not rise in the cells
    int64_t trusted = 0; // slots a SCORED step trusted (stamps part)
    int64_t copies  = 0; // copies a SCORED step planned (stamps part)
    int64_t inplace = 0; // pools of a SCORED step whose rep row was rewritten in place since the slot copied it (stamps part)
    int64_t pad_empty = 0; // padded re-pool entries, each on an empty cell (pad part)
    int64_t pad_skip  = 0; // padded re-pool entries above a rep cell that no entry took: the scan skipped it (pad part)
};

counts cnt;

// the inputs of one ubatch in one mode, in one host buffer filled with poison first
struct inputs {
    ggml_context_ptr        ctx;
    ggml_backend_buffer_ptr buf;

    ggml_tensor * pool_cells = nullptr;
    ggml_tensor * pool_idxs  = nullptr;
    ggml_tensor * pool_range = nullptr;
    ggml_tensor * tail_idxs  = nullptr;
    ggml_tensor * new_idxs   = nullptr;
    ggml_tensor * new_rep    = nullptr;
    ggml_tensor * new_pos    = nullptr;
    ggml_tensor * pool_slot  = nullptr;
    ggml_tensor * k_idxs     = nullptr;
    ggml_tensor * pool_mask  = nullptr; // F16 [n_pool, n_t]: the dense pool mask of the stock selector (SCORED)
    ggml_tensor * tok_range  = nullptr; // I32 [2, n_t]: the own range of qwen4.qsa_tok next to it

    inputs(uint32_t kpool, uint32_t n_pool, uint32_t n_t, uint32_t n_new_g) {
        ggml_init_params ip = { ggml_tensor_overhead()*16, nullptr, true };
        ctx.reset(ggml_init(ip));
        ggml_context * c = ctx.get();
        pool_cells = ggml_new_tensor_1d(c, GGML_TYPE_I32, n_pool);
        pool_idxs  = ggml_new_tensor_2d(c, GGML_TYPE_I32, kpool, n_pool);
        pool_range = ggml_new_tensor_2d(c, GGML_TYPE_I32, 2, n_t);
        tail_idxs  = ggml_new_tensor_2d(c, GGML_TYPE_I32, kpool - 1, n_t);
        new_idxs   = ggml_new_tensor_2d(c, GGML_TYPE_I32, kpool, n_new_g);
        new_rep    = ggml_new_tensor_1d(c, GGML_TYPE_I64, n_new_g);
        new_pos    = ggml_new_tensor_1d(c, GGML_TYPE_I32, 4*n_new_g);
        pool_slot  = ggml_new_tensor_1d(c, GGML_TYPE_I32, n_pool);
        k_idxs     = ggml_new_tensor_1d(c, GGML_TYPE_I64, n_t);
        pool_mask  = ggml_new_tensor_2d(c, GGML_TYPE_F16, n_pool, n_t);
        tok_range  = ggml_new_tensor_2d(c, GGML_TYPE_I32, 2, n_t);
        buf.reset(ggml_backend_alloc_ctx_tensors_from_buft(c, ggml_backend_cpu_buffer_type()));
        GGML_ASSERT(buf);
        ggml_backend_buffer_clear(buf.get(), 0x5a);
    }

    static bool same(const ggml_tensor * a, const ggml_tensor * b) {
        return ggml_nbytes(a) == ggml_nbytes(b) && memcmp(a->data, b->data, ggml_nbytes(a)) == 0;
    }
    static bool poisoned(const ggml_tensor * a) {
        const uint8_t * p = (const uint8_t *) a->data;
        return std::all_of(p, p + ggml_nbytes(a), [](uint8_t v) { return v == 0x5a; });
    }
};

struct runner {
    llama_model & model;
    const bool    records; // the stamps part: host records of qwen4.qsa_kcompact, one call per ubatch
    bool          pad = false; // the pad part: pad_check instead of inputs_check
    const bool    kv_window;
    const std::string name;

    const uint32_t kv_size = 4096;
    const uint32_t n_seq   = 3;
    const uint32_t kpool;

    std::unique_ptr<llama_memory_hybrid_idx> mem;

    // stamps part: whether the rule gives ROWS_ONLY for the next ROWS_ONLY steps, the pools (index in the sequence) that the last
    // SCORED step copied and its pools rewritten in place
    bool rows_reachable = true;
    std::vector<int64_t> last_copies;
    int64_t last_inplace = 0;

    // stamps part: the device model, the content version of every row and what each table slot holds
    std::vector<uint64_t> row_ver;
    std::vector<int32_t>  slot_cell;
    std::vector<uint64_t> slot_ver;
    uint64_t ver = 0;

    int step = 0;

    // inputs part: the tokens of ubatches of T >= 8 whose own range (tok_range) has nv 512, 513, above 513
    int64_t own_nv[3] = { 0, 0, 0 };

    runner(llama_model & model, bool records, const std::string & name) :
            model(model), records(records), kv_window(ggml_kperf_on(GGML_KPERF_QWEN4_QSA_KV_WINDOW)), name(name),
            kpool(model.hparams.indexer_kpool) {
        mem.reset(new llama_memory_hybrid_idx(model, false, GGML_TYPE_F16, GGML_TYPE_F16, false, kv_size, 0, LLAMA_SWA_TYPE_NONE,
            GGML_TYPE_F32, GGML_TYPE_F32, n_seq, n_seq, 0, false, false, true,
            [](int32_t il) { return il >= 1; }, [](int32_t) { return false; }, [](int32_t il) { return il >= 1; }));
        if (records) {
            mem->kcmp_host_records_for_test();
            GGML_ASSERT(mem->kcmp_state() != nullptr && !mem->kcmp_on());
            row_ver.assign(kv_size, 0);
            slot_cell.assign(mem->kcmp_state()->n_slot(), -1);
            slot_ver.assign(mem->kcmp_state()->n_slot(), 0);
        }
    }

    llama_pos next_pos(llama_seq_id s) const {
        return std::max<llama_pos>(mem->seq_pos_max(s) + 1, 0);
    }

    // the (position, cell) pairs of sequence s, sorted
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

    // inputs part: both modes, compared with each other and with the oracle
    void inputs_check(const llama_memory_hybrid_idx_context & ctx, const llama_ubatch & ub, const llama_kv_cache::slot_info & sinfo,
            const std::string & tag) {
        const uint32_t n_t     = ub.n_tokens;
        const uint32_t n_pool  = ctx.get_n_kpool();
        const uint32_t n_new_g = ctx.get_n_kpool_new();
        uint32_t c0   = 0;
        uint32_t n_kv = ctx.get_idx()->get_n_kv();
        if (kv_window) {
            ctx.get_kv_window(c0, n_kv);
        }
        const uint32_t kv_n = kv_window ? n_kv : 0;

        inputs sc(kpool, n_pool, n_t, n_new_g);
        inputs ro(kpool, n_pool, n_t, n_new_g);
        ctx.set_input_kpool(LLAMA_KPOOL_SCORED, sc.pool_cells, sc.pool_idxs, sc.pool_range, sc.tail_idxs, nullptr, sc.new_idxs,
                sc.new_rep, &ub, sc.new_pos, nullptr, nullptr, 0, c0, kv_n);
        ctx.set_input_kpool(LLAMA_KPOOL_ROWS_ONLY, nullptr, ro.pool_idxs, ro.pool_range, ro.tail_idxs, nullptr, ro.new_idxs,
                ro.new_rep, &ub, ro.new_pos, nullptr, nullptr, 0, c0, kv_n);

        const bool same = inputs::same(sc.pool_idxs, ro.pool_idxs) && inputs::same(sc.pool_range, ro.pool_range) &&
            inputs::same(sc.tail_idxs, ro.tail_idxs) && inputs::same(sc.new_idxs, ro.new_idxs) &&
            inputs::same(sc.new_rep, ro.new_rep) && inputs::same(sc.new_pos, ro.new_pos);
        check(same, "inputs-same " + tag, "ROWS_ONLY and SCORED fill a shared input differently");
        check(inputs::poisoned(ro.pool_cells) && inputs::poisoned(ro.pool_slot), "inputs-untouched " + tag,
                "ROWS_ONLY writes no pooled-key cell and no slot code");

        // SCORED with the dense pool mask of the stock selector and the own range of qwen4.qsa_tok (qwen4exp, LLAMA_QSA_TOK_RANGE_OWN):
        // the own range has the bytes of the ROWS_ONLY range, the mask of each token is +0 exactly in [p0, p0 + nv) of it and -inf
        // elsewhere (bit for bit), every other input as the SCORED fill with the I32 range
        {
            inputs sd(kpool, n_pool, n_t, n_new_g);
            ctx.set_input_kpool(LLAMA_KPOOL_SCORED, sd.pool_cells, sd.pool_idxs, sd.pool_mask, sd.tail_idxs, nullptr, sd.new_idxs,
                    sd.new_rep, &ub, sd.new_pos, nullptr, nullptr, 0, c0, kv_n, sd.tok_range);
            check(inputs::same(sd.tok_range, ro.pool_range), "inputs-own-range " + tag,
                    "the own range next to the dense mask differs from the ROWS_ONLY range");
            const int32_t     * tr = (const int32_t *) sd.tok_range->data;
            const ggml_fp16_t * pm = (const ggml_fp16_t *) sd.pool_mask->data;
            for (uint32_t i = 0; i < n_t && n_t >= 8; ++i) {
                const int32_t nv = tr[2*i + 1];
                own_nv[0] += nv == 512;
                own_nv[1] += nv == 513;
                own_nv[2] += nv > 513;
            }
            const ggml_fp16_t keep = ggml_fp32_to_fp16(0.0f);
            const ggml_fp16_t drop = ggml_fp32_to_fp16(-INFINITY);
            int n_mask_bad = 0;
            for (uint32_t i = 0; i < n_t; ++i) {
                const int64_t p0 = tr[2*i + 0];
                const int64_t nv = tr[2*i + 1];
                for (uint32_t ip = 0; ip < n_pool; ++ip) {
                    const ggml_fp16_t want = (int64_t) ip >= p0 && (int64_t) ip < p0 + nv ? keep : drop;
                    n_mask_bad += memcmp(&pm[(size_t) i*n_pool + ip], &want, sizeof(want)) != 0;
                }
            }
            check(n_mask_bad == 0, "inputs-own-mask " + tag, std::to_string(n_mask_bad) + " mask entries differ from the own range");
            const bool same_sc = inputs::same(sd.pool_cells, sc.pool_cells) && inputs::same(sd.pool_idxs, sc.pool_idxs) &&
                inputs::same(sd.tail_idxs, sc.tail_idxs) && inputs::same(sd.new_idxs, sc.new_idxs) &&
                inputs::same(sd.new_rep, sc.new_rep) && inputs::same(sd.new_pos, sc.new_pos);
            check(same_sc, "inputs-own-same " + tag, "the dense-mask SCORED fill differs from the range SCORED fill in a shared input");
        }

        // the oracle of every token: the cells of its sequence by (position, cell) up to its own cell
        const llama_seq_id s = ub.seq_id[0][0];
        const auto truth_all = seq_cells(s);
        const uint32_t n_tps = (uint32_t) sinfo.size();
        const int32_t * pr = (const int32_t *) ro.pool_range->data;
        const int32_t * pidx = (const int32_t *) ro.pool_idxs->data;
        const int32_t * tidx = (const int32_t *) ro.tail_idxs->data;
        int n_bad = 0;
        std::string first_bad;
        for (uint32_t i = 0; i < n_t; ++i) {
            const uint32_t cell = sinfo.idxs[i / n_tps][i % n_tps];
            auto it = std::find(truth_all.begin(), truth_all.end(), std::make_pair(ub.pos[i], cell));
            GGML_ASSERT(it != truth_all.end());
            const int64_t rank = it - truth_all.begin();

            std::vector<uint32_t> list;
            // int64: p0 + nv of any two int32 values
            const int64_t p0 = pr[2*i + 0];
            const int64_t nv = pr[2*i + 1];
            bool ok = p0 >= 0 && nv >= 0 && p0 + nv <= (int64_t) n_pool;
            for (int64_t ip = p0; ok && ip < p0 + nv; ++ip) {
                for (uint32_t k = 0; k < kpool; ++k) {
                    const int32_t x = pidx[(size_t) ip*kpool + k];
                    ok = ok && x >= 0 && (uint32_t) x < n_kv;
                    list.push_back((uint32_t) x + c0);
                }
            }
            // slots k < n_tail hold cells, the slots above the n_kv sentinel: from the top, no sentinel after a cell
            bool cell_seen = false;
            for (int k = (int) kpool - 2; ok && k >= 0; --k) {
                const int32_t x = tidx[(size_t) i*(kpool - 1) + k];
                if (x == (int32_t) n_kv) {
                    ok = !cell_seen;
                    continue;
                }
                cell_seen = true;
                ok = x >= 0 && (uint32_t) x < n_kv;
                list.push_back((uint32_t) x + c0);
            }
            std::vector<uint32_t> want;
            for (int64_t r = 0; r <= rank; ++r) {
                want.push_back(truth_all[r].second);
            }
            ok = ok && list == want;
            if (!ok && n_bad++ == 0) {
                first_bad = "token " + std::to_string(i) + " pos " + std::to_string(ub.pos[i]) + " rank " + std::to_string(rank);
            }
            // the cases of the token, from the oracle
            ++cnt.tokens;
            cnt.full += (rank + 1) % kpool == 0;
            bool hole = false;
            bool nonrise = false;
            for (int64_t r = 1; r <= rank; ++r) {
                hole    = hole    || truth_all[r].first != truth_all[r - 1].first + 1;
                nonrise = nonrise || want[r] <= want[r - 1];
            }
            cnt.holes   += hole;
            cnt.nonrise += nonrise;
        }
        check(n_bad == 0, "rows-oracle " + tag, std::to_string(n_bad) + " tokens, first " + first_bad);
    }

    // stamps part: one call in the given mode, then the device model of a SCORED step
    void stamps_check(const llama_memory_hybrid_idx_context & ctx, const llama_ubatch & ub, llama_kpool_mode mode, const std::string & tag) {
        auto * kst = mem->kcmp_state();
        const uint32_t n_t     = ub.n_tokens;
        const uint32_t n_pool  = ctx.get_n_kpool();
        const uint32_t n_new_g = ctx.get_n_kpool_new();
        uint32_t c0   = 0;
        uint32_t n_kv = ctx.get_idx()->get_n_kv();
        if (kv_window) {
            ctx.get_kv_window(c0, n_kv);
        }
        const uint32_t kv_n = kv_window ? n_kv : 0;

        inputs in(kpool, n_pool, n_t, n_new_g);
        ctx.get_idx()->set_input_k_idxs(in.k_idxs, &ub);

        const std::vector<int32_t>  rec_cell0  = kst->rec_cell;
        const std::vector<uint32_t> rec_stamp0 = kst->rec_stamp;
        const uint32_t step0 = kst->step;

        if (mode == LLAMA_KPOOL_ROWS_ONLY) {
            ctx.set_input_kpool(mode, nullptr, in.pool_idxs, in.pool_range, in.tail_idxs, nullptr, in.new_idxs, in.new_rep, &ub,
                    in.new_pos, nullptr, in.k_idxs, 0, c0, kv_n);
        } else {
            ctx.set_input_kpool(mode, in.pool_cells, in.pool_idxs, in.pool_range, in.tail_idxs, nullptr, in.new_idxs, in.new_rep, &ub,
                    in.new_pos, in.pool_slot, in.k_idxs, 0, c0, kv_n);
        }

        // the rows the graph writes: every token's row and every rep row of the re-pool, pads included
        std::vector<int64_t> writes;
        for (uint32_t i = 0; i < n_t; ++i) {
            writes.push_back(((const int64_t *) in.k_idxs->data)[i]);
        }
        for (uint32_t i = 0; i < n_new_g; ++i) {
            writes.push_back(((const int64_t *) in.new_rep->data)[i]);
        }
        for (const int64_t c : writes) {
            if (c < 0 || (size_t) c >= kst->cell_stamp.size() || (size_t) c >= row_ver.size()) {
                check(false, "stamps-written " + tag, "a row the graph writes is out of range: " + std::to_string(c));
                return;
            }
        }
        bool stamped = kst->step == step0 + 1;
        for (const int64_t c : writes) {
            stamped = stamped && kst->cell_stamp[c] == kst->step;
        }
        check(stamped, "stamps-written " + tag, "every row the graph writes has the stamp of this step");
        ++ver;
        for (const int64_t c : writes) {
            row_ver[c] = ver;
        }

        if (mode == LLAMA_KPOOL_ROWS_ONLY) {
            const bool no_plan = kst->rec_cell == rec_cell0 && kst->rec_stamp == rec_stamp0 && kst->n_refresh == 0 && !kst->inflight;
            check(no_plan, "rows-no-plan " + tag, "ROWS_ONLY plans no slot: records, refresh count and inflight unchanged");
            const llama_kpool_mode m = llama_kpool_mode_f(false, false, n_t, ctx.kpool_one_owner(), ctx.get_kpool_nv_max(),
                    model.hparams.indexer_top_k / kpool);
            check((m == LLAMA_KPOOL_ROWS_ONLY) == rows_reachable, std::string(rows_reachable ? "rows-reachable " : "rows-unreachable ") + tag,
                    "the mode rule gives " + std::to_string((int) m) + " for this ubatch (nv_max " + std::to_string(ctx.get_kpool_nv_max()) + ")");
            return;
        }

        // SCORED: the codes of the pools of the ubatch's sequence; a trusted slot must hold the current bytes of its row
        const int32_t * pr    = (const int32_t *) in.pool_range->data;
        const int32_t * pcell = (const int32_t *) in.pool_cells->data;
        const int32_t * pslot = (const int32_t *) in.pool_slot->data;
        const int64_t   p0    = pr[0];
        const int64_t   np    = ctx.get_n_kpool_ub();
        const int64_t   n_sl  = (int64_t) slot_cell.size();
        uint32_t n_stale = 0;
        uint32_t n_need  = 0;
        uint32_t n_copy  = 0;
        uint32_t n_bad   = 0; // a code or cell out of range
        uint32_t n_code  = 0; // a code other than the one the device model and the page map give
        const llama_seq_id s = ub.seq_id[0][0];
        last_copies.clear();
        last_inplace = 0;
        if (p0 < 0 || p0 + np > (int64_t) n_pool) {
            check(false, "scored-codes " + tag, "the pools of the sequence are not in the pool table");
            return;
        }
        for (int64_t ip = p0; ip < p0 + np; ++ip) {
            const int32_t c = pcell[ip];
            const int32_t v = pslot[ip];
            const int64_t sl = v >= 0 ? (int64_t) v : -2 - (int64_t) v;
            if (c < 0 || (size_t) c >= row_ver.size() || (v != -1 && sl >= n_sl)) {
                ++n_bad;
                continue;
            }
            // the slot of pool pi of s from the page map: its slot when that holds the current row, else a copy into it
            const int64_t pi  = ip - p0;
            const size_t  ipg = (size_t) s*kst->n_page_seq + (size_t) (pi / kst->n_page_slot);
            const int64_t pg  = s >= 0 && (uint32_t) s < kst->n_region && ipg < kst->page_of.size() ? kst->page_of[ipg] : -1;
            const int64_t esl = pg < 0 ? -1 : pg*kst->n_page_slot + pi % kst->n_page_slot;
            if (esl < 0 || esl >= n_sl) {
                ++n_code;
            } else {
                const bool fresh = slot_cell[esl] == c && slot_ver[esl] == row_ver[c];
                n_code += v != (fresh ? (int32_t) esl : (int32_t) (-2 - esl));
            }
            if (v != -1) {
                const bool inplace = slot_cell[sl] == c && slot_ver[sl] != row_ver[c];
                cnt.inplace  += inplace;
                last_inplace += inplace;
            }
            if (v <= -2) {
                last_copies.push_back(pi);
            }
            if (v >= 0) {
                ++cnt.trusted;
                n_stale += slot_cell[v] != c || slot_ver[v] != row_ver[c];
            } else if (v <= -2) {
                n_need += slot_cell[sl] != c || slot_ver[sl] != row_ver[c];
                slot_cell[sl] = c;
                slot_ver[sl]  = row_ver[c];
                ++n_copy;
                ++cnt.copies;
            }
        }
        check(n_bad == 0, "scored-codes " + tag, std::to_string(n_bad) + " pools with a cell or slot code out of range");
        check(n_code == 0, "scored-code-exact " + tag, std::to_string(n_code) + " pools whose code is not the slot or the copy the model gives");
        check(n_stale == 0, "scored-no-stale " + tag, std::to_string(n_stale) + " trusted slots hold other bytes than their row");
        check(n_copy == kst->n_refresh && n_need == n_copy, "scored-refresh " + tag,
                "refresh " + std::to_string(kst->n_refresh) + ", copies " + std::to_string(n_copy) + ", needed " + std::to_string(n_need));
    }

    // pad part: one SCORED call; its padding against an oracle of the pools of every sequence (kpool cells each by retained rank, the
    // rep is the last member) from the cells of the cache
    void pad_check(const llama_memory_hybrid_idx_context & ctx, const llama_ubatch & ub, const llama_kv_cache::slot_info & sinfo,
            const std::string & tag) {
        const uint32_t n_t     = ub.n_tokens;
        const uint32_t n_pool  = ctx.get_n_kpool();
        const uint32_t n_new_g = ctx.get_n_kpool_new();
        uint32_t c0   = 0;
        uint32_t n_kv = ctx.get_idx()->get_n_kv();
        if (kv_window) {
            ctx.get_kv_window(c0, n_kv);
        }
        const uint32_t kv_n = kv_window ? n_kv : 0;

        inputs sc(kpool, n_pool, n_t, n_new_g);
        ctx.set_input_kpool(LLAMA_KPOOL_SCORED, sc.pool_cells, sc.pool_idxs, sc.pool_range, sc.tail_idxs, nullptr, sc.new_idxs,
                sc.new_rep, &ub, sc.new_pos, nullptr, nullptr, 0, c0, kv_n);

        std::vector<std::vector<std::pair<llama_pos, uint32_t>>> truth(n_seq);
        std::vector<int>     owner(kv_size, -1);    // the sequence of a cell (no cell is shared here)
        std::vector<int64_t> rep_pool(kv_size, -1); // the pool of a rep cell in its sequence
        for (uint32_t s = 0; s < n_seq; ++s) {
            truth[s] = seq_cells((llama_seq_id) s);
            for (size_t r = 0; r < truth[s].size(); ++r) {
                const uint32_t c = truth[s][r].second;
                GGML_ASSERT(owner[c] < 0);
                owner[c] = (int) s;
                if (r % kpool == kpool - 1) {
                    rep_pool[c] = (int64_t) (r / kpool);
                }
            }
        }
        // the pool table: the pools of the ubatch's sequences, by sequence id
        std::vector<uint8_t> in_ub(n_seq, 0);
        for (uint32_t i = 0; i < n_t; ++i) {
            GGML_ASSERT(ub.seq_id[i][0] >= 0 && (uint32_t) ub.seq_id[i][0] < n_seq);
            in_ub[ub.seq_id[i][0]] = 1;
        }
        std::vector<int64_t> start(n_seq, 0);
        int64_t n_real = 0;
        for (uint32_t s = 0; s < n_seq; ++s) {
            start[s] = n_real;
            n_real += in_ub[s] ? (int64_t) (truth[s].size() / kpool) : 0;
        }
        const uint32_t n_tps = (uint32_t) sinfo.size();
        auto rank_of = [&](uint32_t i) {
            const llama_seq_id s = ub.seq_id[i][0];
            auto it = std::find(truth[s].begin(), truth[s].end(), std::make_pair(ub.pos[i], sinfo.idxs[i / n_tps][i % n_tps]));
            GGML_ASSERT(it != truth[s].end());
            return (int64_t) (it - truth[s].begin());
        };

        // the dummy cell: token 0's, written by the ubatch; the padded rows of the pool table and the members of the padded re-pool entries
        const int64_t dummy = sinfo.idxs[0][0];

        // the re-pool: the leading entries are pools of the oracle, the rest pads
        const int32_t * nidx = (const int32_t *) sc.new_idxs->data;
        const int64_t * nrep = (const int64_t *) sc.new_rep->data;
        std::string why;
        std::vector<uint8_t> taken(kv_size, 0);
        for (uint32_t e = 0; e < n_new_g && why.empty(); ++e) {
            if (nrep[e] < 0 || nrep[e] >= (int64_t) kv_size) {
                why = "entry " + std::to_string(e) + " writes cell " + std::to_string(nrep[e]) + ", out of range";
            } else if (taken[nrep[e]]++ > 0) {
                why = "two entries write cell " + std::to_string(nrep[e]);
            }
        }
        uint32_t n_real_e = 0;
        for (; why.empty() && n_real_e < n_new_g; ++n_real_e) {
            const int64_t c = nrep[n_real_e];
            if (rep_pool[c] < 0) {
                break;
            }
            const auto & sq = truth[owner[c]];
            bool same = true;
            for (uint32_t m = 0; m < kpool; ++m) {
                same = same && nidx[(size_t) n_real_e*kpool + m] == (int32_t) sq[(size_t) rep_pool[c]*kpool + m].second;
            }
            if (!same) {
                break;
            }
        }
        for (uint32_t e = n_real_e; why.empty() && e < n_new_g; ++e) {
            const int64_t c = nrep[e];
            for (uint32_t m = 0; m < kpool && why.empty(); ++m) {
                const int32_t g = nidx[(size_t) e*kpool + m];
                if (g == (int32_t) c) {
                    why = "pad " + std::to_string(e) + " gathers cell " + std::to_string(c) + ", the cell it writes";
                } else if (g != (int32_t) dummy) {
                    why = "pad " + std::to_string(e) + " gathers cell " + std::to_string(g) + ", not the dummy cell " + std::to_string(dummy);
                }
            }
            if (rep_pool[c] >= 0) {
                why = "pad " + std::to_string(e) + " writes cell " + std::to_string(c) + ", the rep of a pool of sequence " + std::to_string(owner[c]);
            } else if (owner[c] >= 0) {
                why = "pad " + std::to_string(e) + " writes cell " + std::to_string(c) + " of sequence " + std::to_string(owner[c]) +
                    (in_ub[owner[c]] ? " (in the ubatch)" : " (outside the ubatch)") + ", not an empty cell";
            }
            cnt.pad_empty += owner[c] < 0;
            cnt.pad_skip  += std::any_of(rep_pool.begin(), rep_pool.begin() + c, [](int64_t k) { return k >= 0; });
        }
        // every pool with a cell of the ubatch is a real entry
        for (uint32_t i = 0; i < n_t && why.empty(); ++i) {
            const auto &  sq = truth[ub.seq_id[i][0]];
            const int64_t k  = rank_of(i) / kpool;
            if ((size_t) (k + 1)*kpool > sq.size()) {
                continue;
            }
            const uint32_t rep = sq[(size_t) k*kpool + kpool - 1].second;
            if (std::find(nrep, nrep + n_real_e, (int64_t) rep) == nrep + n_real_e) {
                why = "the pool of token " + std::to_string(i) + " (rep " + std::to_string(rep) + ") is not re-pooled";
            }
        }
        check(why.empty(), "pad-new " + tag, why);

        // the pool table: the rep and the members of every real pool, then the dummy cell (token 0's) and the n_kv sentinel
        const int32_t * pcell = (const int32_t *) sc.pool_cells->data;
        const int32_t * pidx  = (const int32_t *) sc.pool_idxs->data;
        int64_t n_bad = n_real < (int64_t) n_pool ? 0 : 1;
        for (uint32_t s = 0; s < n_seq && n_bad == 0; ++s) {
            for (int64_t k = 0; in_ub[s] && k < (int64_t) (truth[s].size() / kpool); ++k) {
                const int64_t ip = start[s] + k;
                n_bad += pcell[ip] != (int32_t) truth[s][(size_t) k*kpool + kpool - 1].second;
                for (uint32_t m = 0; m < kpool; ++m) {
                    n_bad += pidx[(size_t) ip*kpool + m] != (int64_t) truth[s][(size_t) k*kpool + m].second - (int64_t) c0;
                }
            }
        }
        for (int64_t ip = n_real; ip < (int64_t) n_pool && n_bad == 0; ++ip) {
            n_bad += pcell[ip] != dummy;
            for (uint32_t m = 0; m < kpool; ++m) {
                n_bad += pidx[(size_t) ip*kpool + m] != (int32_t) n_kv;
            }
        }
        check(n_bad == 0, "pad-cells " + tag, std::to_string(n_bad) + " entries of the pool table differ from the oracle (" +
                std::to_string(n_real) + " real pools of " + std::to_string(n_pool) + ")");

        // the range of every token: its own visible pools, never a padded row
        const int32_t * pr = (const int32_t *) sc.pool_range->data;
        uint32_t n_range = 0;
        for (uint32_t i = 0; i < n_t; ++i) {
            const llama_seq_id s  = ub.seq_id[i][0];
            const int64_t      nv = std::min<int64_t>((int64_t) (truth[s].size() / kpool), (rank_of(i) + 1)/kpool);
            n_range += pr[2*i] != start[s] || pr[2*i + 1] != nv || (int64_t) pr[2*i] + pr[2*i + 1] > n_real;
        }
        check(n_range == 0, "pad-range " + tag, std::to_string(n_range) + " tokens whose range is not their own visible pools");
    }

    // one batch of ubatches of sequence s, each in the given mode (stamps part) or both (inputs part)
    void batch(llama_seq_id s, const std::vector<std::vector<llama_pos>> & ubs_pos, llama_kpool_mode mode, const std::string & tag) {
        std::vector<llama_ubatch> ubs;
        for (const auto & p : ubs_pos) {
            ubs.push_back(make_ubatch(s, p));
        }
        run_ubatches(ubs, mode, tag);
    }

    void run_ubatches(std::vector<llama_ubatch> & ubs, llama_kpool_mode mode, const std::string & tag) {
        GGML_ASSERT(mem->get_mem_recr()->prepare(ubs));
        auto heads = mem->get_mem_attn()->prepare(ubs);
        GGML_ASSERT(!heads.empty());
        llama_memory_hybrid_idx_context ctx(mem.get(), heads, heads, ubs);
        GGML_ASSERT(ctx.get_status() == LLAMA_MEMORY_STATUS_SUCCESS);
        size_t iu = 0;
        do {
            GGML_ASSERT(ctx.apply());
            const std::string t = name + " " + tag + " ub" + std::to_string(iu);
            if (records) {
                stamps_check(ctx, ctx.get_ubatch(), mode, t);
            } else if (pad) {
                pad_check(ctx, ctx.get_ubatch(), heads[iu], t);
            } else {
                inputs_check(ctx, ctx.get_ubatch(), heads[iu], t);
            }
            ++iu;
            ++step;
        } while (ctx.next());
    }

    static std::vector<llama_pos> run(llama_pos p0, uint32_t n) {
        std::vector<llama_pos> res(n);
        std::iota(res.begin(), res.end(), p0);
        return res;
    }

    // the ubatches of n tokens of s from its next position, t tokens each
    void decode(llama_seq_id s, uint32_t n, uint32_t t, llama_kpool_mode mode, const std::string & tag) {
        std::vector<std::vector<llama_pos>> ubs;
        llama_pos p = next_pos(s);
        for (uint32_t i = 0; i < n; i += t) {
            ubs.push_back(run(p + (llama_pos) i, std::min(t, n - i)));
        }
        batch(s, ubs, mode, tag);
    }

    void state_roundtrip(llama_seq_id s) {
        io_write w;
        mem->state_write(w, s);
        mem->seq_rm(s, -1, -1);
        io_read r(w.buf);
        mem->state_read(r, s);
    }

    // rule part: the state of one ubatch after the cells of pre (sequence, positions) are in the memory, applied as the memory applies
    // it: nv_max and one_owner, and the mode llama_kpool_mode_f gives for the target with n_top pools
    void rule_case(const std::string & cname, const std::vector<std::pair<llama_seq_id, std::vector<llama_pos>>> & pre,
            const std::vector<std::pair<llama_seq_id, std::vector<llama_pos>>> & ub_groups, uint32_t want_nv, llama_kpool_mode want_mode,
            bool want_one, bool max_top = false) {
        for (const auto & [s, pos] : pre) {
            for (size_t i = 0; i < pos.size(); i += 1024) {
                std::vector<llama_pos> part(pos.begin() + i, pos.begin() + std::min(pos.size(), i + 1024));
                apply_only({ { s, part } });
            }
        }
        uint32_t nv = 0;
        bool one = false;
        apply_only(ub_groups, &nv, &one);
        const uint32_t n_t = (uint32_t) (ub_groups.size()*ub_groups[0].second.size());
        const uint32_t n_top = model.hparams.indexer_top_k / kpool;
        const llama_kpool_mode mode = llama_kpool_mode_f(false, false, n_t, one, nv, n_top);
        check(nv == want_nv, "rule-nv " + name + " " + cname, "nv_max " + std::to_string(nv) + ", want " + std::to_string(want_nv));
        check(mode == want_mode, "rule-mode " + name + " " + cname, "mode " + std::to_string((int) mode) + ", want " + std::to_string((int) want_mode));
        check(one == want_one, "rule-owner " + name + " " + cname, std::string("one owner ") + (one ? "true" : "false"));
        if (max_top) {
            // the widest bound the helper can get: an unknown nv_max still gives SCORED
            const llama_kpool_mode m = llama_kpool_mode_f(false, false, n_t, one, nv, UINT32_MAX);
            check(m == LLAMA_KPOOL_SCORED, "rule-mode-maxtop " + name + " " + cname, "mode " + std::to_string((int) m) + " at n_top UINT32_MAX");
        }
    }

    // key part: the parts of the graph key of one ubatch that the memory gives (as can_reuse reads them) and its mode
    struct key {
        uint32_t n_t     = 0;
        uint32_t n_kv    = 0;
        uint32_t c0      = 0;
        uint32_t n_pool  = 0;
        uint32_t n_new_g = 0;
        uint32_t nv      = 0;
        bool     one     = false;
        llama_kpool_mode mode = LLAMA_KPOOL_STORE_ONLY;

        bool same_but_mode_and_pools(const key & o) const {
            return n_t == o.n_t && n_kv == o.n_kv && c0 == o.c0 && n_new_g == o.n_new_g;
        }
        std::string str() const {
            return "T " + std::to_string(n_t) + " n_kv " + std::to_string(n_kv) + " c0 " + std::to_string(c0) + " pools " +
                std::to_string(n_pool) + " new " + std::to_string(n_new_g) + " nv " + std::to_string(nv) + " one " +
                std::to_string((int) one) + " mode " + std::to_string((int) mode);
        }
    };

    key key_of(const std::vector<std::pair<llama_seq_id, std::vector<llama_pos>>> & groups) {
        std::vector<llama_ubatch> ubs = { make_ubatch_groups(groups) };
        GGML_ASSERT(mem->get_mem_recr()->prepare(ubs));
        auto heads = mem->get_mem_attn()->prepare(ubs);
        GGML_ASSERT(!heads.empty());
        llama_memory_hybrid_idx_context ctx(mem.get(), heads, heads, ubs);
        GGML_ASSERT(ctx.get_status() == LLAMA_MEMORY_STATUS_SUCCESS);
        GGML_ASSERT(ctx.apply());
        key k;
        k.n_t     = ubs[0].n_tokens;
        k.n_kv    = ctx.get_idx()->get_n_kv();
        if (kv_window) {
            ctx.get_kv_window(k.c0, k.n_kv);
        }
        k.n_pool  = ctx.get_n_kpool();
        k.n_new_g = ctx.get_n_kpool_new();
        k.nv      = ctx.get_kpool_nv_max();
        k.one     = ctx.kpool_one_owner();
        k.mode    = llama_kpool_mode_f(false, false, k.n_t, k.one, k.nv, model.hparams.indexer_top_k / kpool);
        GGML_ASSERT(!ctx.next());
        return k;
    }

    // a reserve state of the memory (init_full, or the shallow one of init_full_alt): nv_max not known, not one owner, SCORED
    void rule_reserve(const std::string & cname, bool shallow) {
        llama_memory_hybrid_idx_context ctx(mem.get(), shallow);
        const uint32_t nv  = ctx.get_kpool_nv_max();
        const bool     one = ctx.kpool_one_owner();
        const llama_kpool_mode m = llama_kpool_mode_f(false, false, 1024, one, nv, UINT32_MAX);
        check(nv == UINT32_MAX, "rule-nv " + name + " " + cname, "nv_max " + std::to_string(nv) + ", want UINT32_MAX");
        check(!one, "rule-owner " + name + " " + cname, "a reserve state is not of one owner");
        check(m == LLAMA_KPOOL_SCORED, "rule-mode " + name + " " + cname, "mode " + std::to_string((int) m));
    }

    // one ubatch of the groups (one sequence each, the same number of tokens), applied and finished as a decode does
    void apply_only(const std::vector<std::pair<llama_seq_id, std::vector<llama_pos>>> & groups, uint32_t * nv = nullptr, bool * one = nullptr) {
        std::vector<llama_ubatch> ubs = { make_ubatch_groups(groups) };
        GGML_ASSERT(mem->get_mem_recr()->prepare(ubs));
        auto heads = mem->get_mem_attn()->prepare(ubs);
        GGML_ASSERT(!heads.empty());
        llama_memory_hybrid_idx_context ctx(mem.get(), heads, heads, ubs);
        GGML_ASSERT(ctx.get_status() == LLAMA_MEMORY_STATUS_SUCCESS);
        GGML_ASSERT(ctx.apply());
        if (nv) {
            *nv  = ctx.get_kpool_nv_max();
            *one = ctx.kpool_one_owner();
        }
        GGML_ASSERT(!ctx.next());
    }

    // inputs part: one sequence per ubatch, other sequences between (cells that do not rise), holes, removals, a restore
    void run_inputs() {
        decode(1, 13, 5, LLAMA_KPOOL_SCORED, "other");
        decode(0, 40, 8, LLAMA_KPOOL_SCORED, "prompt");
        GGML_ASSERT(mem->seq_rm(1, -1, -1));
        decode(0, 21, 7, LLAMA_KPOOL_SCORED, "reuse"); // takes the cells below its own that sequence 1 left
        batch(2, { { 0 }, { 3 } }, LLAMA_KPOOL_SCORED, "hole03");
        batch(2, { { 4, 5, 6, 7, 8 }, { 12, 13, 14, 15, 16 } }, LLAMA_KPOOL_SCORED, "jumps");
        GGML_ASSERT(mem->seq_rm(0, next_pos(0) - 3, -1)); // a rollback inside a pool
        decode(0, 9, 3, LLAMA_KPOOL_SCORED, "rollback");
        state_roundtrip(0);
        decode(0, 11, 6, LLAMA_KPOOL_SCORED, "restored");
    }

    // inputs part, deep: one sequence of 2120 cells (kpool 4: nv = (rank + 1) / 4), every ubatch SCORED and of T >= 8
    void run_inputs_deep() {
        decode(0, 2040, 1024, LLAMA_KPOOL_SCORED, "deep-prompt"); // T 1024, 1016: ranks 0 .. 2039, nv up to 510
        decode(0, 16, 16, LLAMA_KPOOL_SCORED, "deep-512");        // ranks 2040 .. 2055: nv 510 .. 514
        decode(0, 64, 64, LLAMA_KPOOL_SCORED, "deep-530");        // ranks 2056 .. 2119: nv 514 .. 530
        check(own_nv[0] > 0 && own_nv[1] > 0 && own_nv[2] > 0, "inputs-deep-nv " + name, "tokens of T >= 8 with an own range of nv 512 " +
                std::to_string(own_nv[0]) + ", 513 " + std::to_string(own_nv[1]) + ", above " + std::to_string(own_nv[2]));
    }

    // pad part, each history in a fresh memory (cells from 0; kpool 4: a ubatch pads its re-pool to n_tokens / 4 + its sequences
    // entries; every pad on an empty cell). A: a pad with one sequence in the cache and with two, then four pads in a ubatch of three
    // sequences, with reps below them.
    void run_pad_a() {
        batch(1, { run(0, 13) }, LLAMA_KPOOL_SCORED, "pad-a0"); // seq 1 in cells 0-12, reps 3, 7, 11: 1 pad, on an empty cell
        batch(0, { run(0, 5) }, LLAMA_KPOOL_SCORED, "pad-a1");  // seq 0 in cells 13-17, rep 16: 1 pad, on an empty cell
        // three sequences, no pool completes: 4 pads, on empty cells
        std::vector<llama_ubatch> ubs = { make_ubatch_groups({ { 0, { 5, 6 } }, { 1, { 13, 14 } }, { 2, { 0, 1 } } }) };
        run_ubatches(ubs, LLAMA_KPOOL_SCORED, "pad-a2");
        batch(2, { run(2, 6) }, LLAMA_KPOOL_SCORED, "pad-a3");  // seq 2 completes two pools: no pad
    }

    // B: pads with no rep in the cache, then the rep of a pool at cell 0 (cells that do not rise) below the pads
    void run_pad_b() {
        batch(1, { { 0 } }, LLAMA_KPOOL_SCORED, "pad-b0");       // seq 1 in cell 0: 1 pad, on an empty cell
        batch(0, { { 0, 1, 2 } }, LLAMA_KPOOL_SCORED, "pad-b1"); // seq 0 in cells 1-3: 1 pad, on an empty cell
        GGML_ASSERT(mem->seq_rm(1, -1, -1));                      // cell 0 free, the head back to it
        batch(0, { { 3, 4 } }, LLAMA_KPOOL_SCORED, "pad-b2");    // cells 0 and 4: pool 0 is cells 1, 2, 3, 0 (rep 0); no pad
        batch(0, { { 5 } }, LLAMA_KPOOL_SCORED, "pad-b3");       // 1 pad, on an empty cell (rep 0 below it)
        batch(0, { run(6, 5) }, LLAMA_KPOOL_SCORED, "pad-b4");   // pool 1 (cells 4-7) completes: 1 pad, on an empty cell
    }

    // stamps part: SCORED decode steps plan copies, ROWS_ONLY pieces write rows without plans, the next SCORED step at one more pool
    // refreshes what they wrote; then a suffix removal back into a planned pool and a ROWS_ONLY piece over it (T-DZ1 rewrite case)
    // (kpool 4: pools of sequence 0 after each step in the comments)
    void run_stamps() {
        decode(0, 2040, 1024, LLAMA_KPOOL_ROWS_ONLY, "rows-prompt"); // T 1024 + 1016: 510 pools
        decode(0, 1, 1, LLAMA_KPOOL_SCORED, "scored-a");              // the first copies of the 510 pools
        decode(0, 2, 2, LLAMA_KPOOL_SCORED, "scored-b");              // 2043 tokens: every slot trusted
        decode(0, 5, 5, LLAMA_KPOOL_ROWS_ONLY, "rows-512");           // 2048 tokens: pools 510 and 511 new, 512 pools
        decode(0, 4, 4, LLAMA_KPOOL_SCORED, "scored-513");            // 2052 tokens: pool 512 new; 510, 511 and 512 copied
        decode(0, 3, 3, LLAMA_KPOOL_SCORED, "scored-c");              // 2055 tokens: every slot trusted
        GGML_ASSERT(mem->seq_rm(0, 2046, -1));                        // back into pool 511, which scored-513 copied
        rows_reachable = false;                                       // a stress step of the memory API: the rule gives SCORED (513)
        decode(0, 6, 6, LLAMA_KPOOL_ROWS_ONLY, "rows-rewrite-stress"); // 2052 tokens: the rows of pools 511 and 512 written again
        rows_reachable = true;
        decode(0, 1, 1, LLAMA_KPOOL_SCORED, "scored-after");          // pools 511 and 512 copied again, the rest trusted
        decode(1, 9, 9, LLAMA_KPOOL_ROWS_ONLY, "rows-other");         // another sequence in between
        decode(0, 1, 1, LLAMA_KPOOL_SCORED, "scored-d");              // every slot of sequence 0 trusted
        GGML_ASSERT(mem->seq_rm(0, 2042, -1));                        // back into pool 510: 2042 tokens, 510 pools
        decode(0, 6, 6, LLAMA_KPOOL_ROWS_ONLY, "rows-reach-2048");    // 2048 tokens, nv 512: pools 510, 511 written again in their cells
        decode(0, 4, 4, LLAMA_KPOOL_SCORED, "scored-recopy");         // 2052 tokens: pool 512 written again too
        const std::vector<int64_t> want = { 510, 511, 512 };
        check(last_copies == want && last_inplace == 3, "scored-recopy-set " + name,
                std::to_string(last_copies.size()) + " copies, " + std::to_string(last_inplace) + " rewritten in place; want pools 510, 511, 512");
    }
};

// rule part (T-DZ5 at module level; kpool 4, n_top 512): each case in a fresh memory, the cells before the ubatch, then
// the ubatch; "pre" lists the positions of each sequence, the ubatch is one group per sequence
void run_rule(llama_model & model, const std::string & name, bool few) {
    using grp = std::vector<std::pair<llama_seq_id, std::vector<llama_pos>>>;
    const auto rp = runner::run;
    const llama_kpool_mode RO = LLAMA_KPOOL_ROWS_ONLY;
    const llama_kpool_mode SC = LLAMA_KPOOL_SCORED;
    auto one = [&](const std::string & c, const grp & pre, const grp & ub, uint32_t nv, llama_kpool_mode mode, bool owner = true) {
        runner r(model, false, name);
        r.rule_case(c, pre, ub, nv, mode, owner);
    };
    std::vector<llama_pos> holes = rp(0, 1000);
    for (llama_pos p : rp(1010, 1044)) {
        holes.push_back(p);
    }
    one("a-cross-512-513", { { 0, rp(0, 1500) } }, { { 0, rp(1500, 1024) } }, 631, SC); // a 1024 piece crossing 512 -> 513 inside
    one("b-512-0tail-T8",  { { 0, rp(0, 2048) } }, { { 0, rp(2048, 8) } },      514, SC); // last rank 2055: 514 visible
    one("c-511-0tail-T5",  { { 0, rp(0, 2044) } }, { { 0, rp(2044, 5) } },      512, RO); // last rank 2048: 512 visible
    one("d-511-3tail-T5",  { { 0, rp(0, 2047) } }, { { 0, rp(2047, 5) } },      513, SC); // ranks 2047-2051: the last sees 513
    one("e-two-owners",    { { 0, rp(0, 16) }, { 1, rp(0, 2100) } }, { { 0, rp(16, 5) }, { 1, rp(2100, 5) } }, 526, SC, false); // dense + band
    // the owner gate alone: two owners far below n_top (nv 1) vs one owner at the same T 6 and nv 1
    one("e2-two-owners-low", { { 0, rp(0, 4) }, { 1, rp(0, 4) } }, { { 0, rp(4, 3) }, { 1, rp(4, 3) } }, 1, SC, false);
    one("e3-one-owner-low",  {},                                   { { 0, rp(0, 6) } },                    1, RO, true);
    one("f-T4",            { { 0, rp(0, 4) } },    { { 0, rp(4, 4) } },         2,   few ? RO : SC);
    one("h-T5-fresh",      {},                     { { 0, rp(0, 5) } },         1,   RO);
    one("i-T1024-fresh",   {},                     { { 0, rp(0, 1024) } },      256, RO);
    one("j1-T1024-to-512", { { 0, rp(0, 1024) } }, { { 0, rp(1024, 1024) } },   512, RO);
    one("j2-T1024-to-513", { { 0, rp(0, 1028) } }, { { 0, rp(1028, 1024) } },   513, SC);
    one("k-holes-512",     { { 0, holes } },       { { 0, rp(2054, 5) } },      512, RO); // ranks, not positions: a jump of 10
    // pools not by order (the layout of glm5-next): nv_max not known, SCORED also at the widest n_top
    {
        model.hparams.indexer_kpool_by_order = false;
        {
            runner r(model, false, name);
            r.rule_case("u-unordered", { { 0, rp(0, 8) } }, { { 0, rp(8, 6) } }, UINT32_MAX, SC, true, true);
        }
        model.hparams.indexer_kpool_by_order = true;
    }
    // the reserve states
    {
        runner r(model, false, name);
        r.rule_reserve("r-reserve-full", false);
        r.rule_reserve("r-reserve-shallow", true);
    }
    // the draft never lists rows: STORE_ONLY when it only stores, else SCORED, where the target rule gives ROWS_ONLY
    check(llama_kpool_mode_f(true,  false, 6, true, 3, 512) == SC, "rule-mode " + name + " g1-draft", "a draft graph with outputs is SCORED");
    check(llama_kpool_mode_f(true,  true,  6, true, 3, 512) == LLAMA_KPOOL_STORE_ONLY, "rule-mode " + name + " g2-draft-store",
            "a draft graph that only stores is STORE_ONLY");
    check(llama_kpool_mode_f(false, false, 6, true, 3, 512) == RO, "rule-mode " + name + " g3-target", "the same target ubatch is ROWS_ONLY");
    check(llama_kpool_mode_f(false, false, 6, true, UINT32_MAX, UINT32_MAX) == SC, "rule-mode " + name + " g4-sentinel",
            "an unknown nv_max is never ROWS_ONLY, also at n_top UINT32_MAX");
}

// key part (T-G1 at module level, kpool 4, n_top 512)
void run_key(llama_model & model, const std::string & name, bool rows_one, bool few) {
    const auto rp = runner::run;
    const llama_kpool_mode RO = LLAMA_KPOOL_ROWS_ONLY;
    const llama_kpool_mode SC = LLAMA_KPOOL_SCORED;
    {
        const llama_kpool_mode shallow = rows_one ? RO : SC;
        for (uint32_t nv : { 0u, 1u, 512u }) {
            check(llama_kpool_mode_f(false, false, 1, true, nv, 512) == shallow, "decode-visible " + name, std::to_string(nv));
        }
        check(llama_kpool_mode_f(false, false, 1, true, 4, 3) == SC, "decode-over-budget " + name, "small budget");
        check(llama_kpool_mode_f(false, false, 1, false, 1, 512) == SC, "decode-owner " + name, "multiple owners");
        check(llama_kpool_mode_f(false, false, 1, true, UINT32_MAX, UINT32_MAX) == SC, "decode-unknown " + name, "unknown visibility");
        check(llama_kpool_mode_f(true, false, 1, true, 1, 512) == SC &&
              llama_kpool_mode_f(true, true, 1, true, 1, 512) == LLAMA_KPOOL_STORE_ONLY, "decode-draft " + name, "draft policy");
        for (uint32_t t : { 2u, 3u, 4u }) {
            const llama_kpool_mode expected = few ? RO : SC;
            check(llama_kpool_mode_f(false, false, t, true, 0, 512) == expected &&
                  llama_kpool_mode_f(false, false, t, true, 3, 3) == expected &&
                  llama_kpool_mode_f(false, false, t, true, 4, 3) == SC, "few-budget " + name, std::to_string(t));
            check(llama_kpool_mode_f(false, false, t, false, 1, 512) == SC &&
                  llama_kpool_mode_f(false, false, t, true, UINT32_MAX, UINT32_MAX) == SC &&
                  llama_kpool_mode_f(true, false, t, true, 1, 512) == SC &&
                  llama_kpool_mode_f(true, true, t, true, 1, 512) == LLAMA_KPOOL_STORE_ONLY, "few-scope " + name, std::to_string(t));

            runner v(model, false, name);
            const uint32_t start = 2052 - 2*t;
            v.apply_only({ { 0, rp(0, 1024) } });
            v.apply_only({ { 0, rp(1024, start - 1024) } });
            const auto a = v.key_of({ { 0, rp(start, t) } });
            const auto b = v.key_of({ { 0, rp(start + t, t) } });
            GGML_ASSERT(v.mem->seq_rm(0, start, -1));
            const auto c = v.key_of({ { 0, rp(start, t) } });
            check(a.nv == 512 && b.nv == 513 && c.nv == 512 && a.mode == expected && b.mode == SC && c.mode == expected,
                    "few-mode " + name, a.str() + " / " + b.str() + " / " + c.str());
        }
        // Same padded lists and window, different visible count. Rewinding must switch the mode back.
        runner r(model, false, name);
        // A reserve outside the decode scope must still use the target's switch.
        const char * previous = ggml_kperf_set_thread_model("qwen35moe");
        r.mem->set_qsa_tok_reserve(false, 1024, 1);
        check(r.mem->get_qsa_tok_reserve_shape().rows_one == rows_one, "decode-reserve " + name, "target policy");
        check(r.mem->get_qsa_tok_reserve_shape().rows_min_t == (few ? 2u : 5u), "few-reserve " + name, "target policy");
        r.mem->set_qsa_tok_reserve(true, 1024, 1);
        check(!r.mem->get_qsa_tok_reserve_shape().rows_one, "decode-reserve " + name, "draft policy");
        check(r.mem->get_qsa_tok_reserve_shape().rows_min_t == 5, "few-reserve " + name, "draft policy");
        r.mem->set_qsa_tok_reserve(false, 0, 0);
        ggml_kperf_set_thread_model(previous);
        r.apply_only({ { 0, rp(0, 1024) } });
        r.apply_only({ { 0, rp(1024, 1024) } });
        r.apply_only({ { 0, rp(2048, 2) } });
        const auto a = r.key_of({ { 0, { 2050 } } });
        const auto b = r.key_of({ { 0, { 2051 } } });
        GGML_ASSERT(r.mem->seq_rm(0, 2050, -1));
        const auto c = r.key_of({ { 0, { 2050 } } });
        check(a.nv == 512 && b.nv == 513 && c.nv == 512 && a.mode == shallow && b.mode == SC && c.mode == shallow,
                "decode-mode " + name, a.str() + " / " + b.str() + " / " + c.str());
        check(b.same_but_mode_and_pools(a) && c.same_but_mode_and_pools(a) && a.n_pool == b.n_pool && a.n_pool == c.n_pool,
                "decode-key " + name, a.str() + " / " + b.str() + " / " + c.str());
    }
    {
        // sequence 0 in cells 0-999, sequence 1 in cells 1000-1099, sequence 0 again from cell 1100: the cells of sequence 0 span
        // 2148 (512 own pools) and 2154 (513) cells, one padding step of n_kv (2304)
        runner r(model, false, name);
        r.apply_only({ { 0, rp(0, 1000) } });
        r.apply_only({ { 1, rp(0, 100) } });
        r.apply_only({ { 0, rp(1000, 1024) } });
        r.apply_only({ { 0, rp(2024, 18) } });
        const runner::key a = r.key_of({ { 0, rp(2042, 6) } });  // ranks 2042-2047: 512 own pools
        const runner::key b = r.key_of({ { 0, rp(2048, 6) } });  // ranks 2048-2053: 513
        GGML_ASSERT(r.mem->seq_rm(0, 2042, -1));
        const runner::key c = r.key_of({ { 0, rp(2042, 6) } });  // 512 again
        check(a.mode == RO && a.nv == 512 && a.one, "key-mode " + name + " a-512", a.str());
        check(b.mode == SC && b.nv == 513 && b.one, "key-mode " + name + " b-513", b.str());
        check(c.mode == RO && c.nv == 512 && c.one, "key-mode " + name + " c-512-again", c.str());
        check(b.same_but_mode_and_pools(a) && b.n_pool == a.n_pool, "key-same " + name + " b-513", a.str() + " / " + b.str());
        check(c.same_but_mode_and_pools(a) && c.n_pool == a.n_pool, "key-same " + name + " c-512-again", a.str() + " / " + c.str());
    }
    {
        // T 6 at 63 own pools (3 tail cells) and at 64 (no tail), each in a fresh memory from cell 0
        runner r63(model, false, name);
        r63.apply_only({ { 0, rp(0, 249) } });
        const runner::key a = r63.key_of({ { 0, rp(249, 6) } });
        runner r64(model, false, name);
        r64.apply_only({ { 0, rp(0, 250) } });
        const runner::key b = r64.key_of({ { 0, rp(250, 6) } });
        check(a.mode == RO && a.nv == 63 && b.mode == RO && b.nv == 64 && a.one && b.one, "key-mode " + name + " pad-63-64",
                a.str() + " / " + b.str());
        check(b.same_but_mode_and_pools(a) && a.n_pool == 64 && b.n_pool == 128, "key-pools " + name + " pad-63-64", a.str() + " / " + b.str());
    }
}

int run_child(bool inc, bool window, bool rows_one, bool few, int fd) {
    for (const char * v : { "GGML_KPERF_OFF", "GGML_KPERF_TRACE" }) {
        unsetenv(v);
    }
    std::string off;
    for (const auto & [on, name] : { std::make_pair(inc, "qwen4.kpool_inc"), std::make_pair(window, "qwen4.qsa_kv_window"),
                                    std::make_pair(rows_one, "qwen4.qsa_rows_one"), std::make_pair(few, "qwen4.qsa_rows_few") }) {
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
    GGML_ASSERT(ggml_kperf_on(GGML_KPERF_QWEN4_QSA_KV_WINDOW) == window);
    GGML_ASSERT(ggml_kperf_on(GGML_KPERF_QWEN4_QSA_ROWS_ONE) == rows_one);
    GGML_ASSERT(ggml_kperf_on(GGML_KPERF_QWEN4_QSA_ROWS_FEW) == few);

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
    hp.indexer_top_k          = 2048;
    hp.indexer_kpool_by_order = true;
    hp.ple_n_heads            = 1;
    model->layers.resize(hp.n_layer_all);

    const std::string tag = std::string("inc") + (inc ? "1" : "0") + "-win" + (window ? "1" : "0");
    {
        runner r(*model, false, tag + " inputs");
        r.run_inputs();
    }
    {
        runner r(*model, false, tag + " inputs");
        r.run_inputs_deep();
    }
    {
        runner r(*model, true, tag + " stamps");
        r.run_stamps();
        if (rows_one) {
            // At 2052 all 513 slots are trusted. Rewrite the end of pool 511 without scoring, then cross the budget.
            GGML_ASSERT(r.mem->seq_rm(0, 2047, -1));
            r.decode(0, 4, 1, LLAMA_KPOOL_ROWS_ONLY, "decode-rewrite");
            r.decode(0, 1, 1, LLAMA_KPOOL_SCORED, "decode-recopy");
            check(r.last_copies == std::vector<int64_t>({ 511, 512 }) && r.last_inplace == 2, "decode-recopy-set " + tag,
                    "refresh only the two rewritten pools");
        }
        if (few) {
            for (uint32_t t : { 2u, 3u, 4u }) {
                GGML_ASSERT(r.mem->seq_rm(0, 2048 - t, -1));
                r.decode(0, t, t, LLAMA_KPOOL_ROWS_ONLY, "few-rewrite");
                r.decode(0, 4, 4, LLAMA_KPOOL_SCORED, "few-recopy");
                check(r.last_copies == std::vector<int64_t>({ 511, 512 }) && r.last_inplace == 2, "few-recopy-set " + tag,
                        "refresh both rewritten pools after T=" + std::to_string(t));
            }
        }
    }
    run_rule(*model, tag + " rule", few);
    run_key(*model, tag + " key", rows_one, few);
    {
        runner r(*model, false, tag + " pad");
        r.pad = true;
        r.run_pad_a();
    }
    {
        runner r(*model, false, tag + " pad");
        r.pad = true;
        r.run_pad_b();
    }

    FILE * out = fdopen(fd, "w");
    fprintf(out, "checks %d fail %zu tokens %" PRId64 " full %" PRId64 " holes %" PRId64 " nonrise %" PRId64 " trusted %" PRId64
            " copies %" PRId64 " inplace %" PRId64 " pad_empty %" PRId64 " pad_skip %" PRId64 "\n", n_checks,
            failed.size(), cnt.tokens, cnt.full, cnt.holes, cnt.nonrise, cnt.trusted, cnt.copies, cnt.inplace, cnt.pad_empty,
            cnt.pad_skip);
    for (const auto & f : failed) {
        fprintf(out, "failed %s\n", f.c_str());
    }
    fclose(out);

    llama_backend_free();
    return 0;
}

}

static int run_paths(bool rows_one, bool few) {
    int n_total = 0;
    int n_bad   = 0;
    int n_paths = 0;
    std::vector<std::string> bad;
    for (const bool inc : { true, false }) {
        for (const bool window : { true, false }) {
            int fds[2];
            GGML_ASSERT(pipe(fds) == 0);
            fflush(stdout);
            fflush(stderr);
            const pid_t pid = fork();
            GGML_ASSERT(pid >= 0);
            if (pid == 0) {
                close(fds[0]);
                _exit(run_child(inc, window, rows_one, few, fds[1]));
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
            ++n_paths;

            counts c;
            int checks = 0;
            int fails  = 0;
            const int k = sscanf(res.c_str(), "checks %d fail %d tokens %" SCNd64 " full %" SCNd64 " holes %" SCNd64 " nonrise %" SCNd64
                    " trusted %" SCNd64 " copies %" SCNd64 " inplace %" SCNd64 " pad_empty %" SCNd64 " pad_skip %" SCNd64,
                    &checks, &fails, &c.tokens, &c.full, &c.holes, &c.nonrise, &c.trusted, &c.copies, &c.inplace, &c.pad_empty,
                    &c.pad_skip);
            const bool exited = WIFEXITED(status) && WEXITSTATUS(status) == 0;
            // every case ran: each count above 0
            const bool ran = k == 11 && checks > 0 && c.tokens > 0 && c.full > 0 && c.holes > 0 && c.nonrise > 0 && c.trusted > 0 &&
                c.copies > 0 && c.inplace > 0 && c.pad_empty > 0 && c.pad_skip > 0;
            printf("path inc %d window %d: %s", (int) inc, (int) window, res.empty() ? "no result\n" : res.c_str());
            n_total += checks;
            if (!exited || !ran || fails != 0) {
                ++n_bad;
                bad.push_back(std::string("inc") + (inc ? "1" : "0") + "-win" + (window ? "1" : "0") +
                        (!exited ? " (child failed)" : !ran ? " (a case did not run)" : " (checks failed)"));
            }
        }
    }
    printf("test-qwen4-kpool-mode: %d checks in %d paths\n", n_total, n_paths);
    if (n_bad > 0) {
        for (const auto & b : bad) {
            printf("FAILED path %s\n", b.c_str());
        }
        printf("test-qwen4-kpool-mode: FAIL (%d of %d paths)\n", n_bad, n_paths);
        return 1;
    }
    return 0;
}

int main() {
    for (bool rows_one : { false, true }) {
        for (bool few : { false, true }) {
            printf("test-qwen4-kpool-mode: rows_one=%d few=%d\n", (int) rows_one, (int) few);
            if (run_paths(rows_one, few) != 0) {
                return 1;
            }
        }
    }
    printf("test-qwen4-kpool-mode: OK\n");
    return 0;
}
