// qwen4.kpool_inc: the k-pool inputs of llama_memory_hybrid_idx against the reference path (GGML_KPERF_OFF=qwen4.kpool_inc), bit for bit.
// The kperf table reads the environment once per process, so each path runs the same scenarios in a child process and
// writes a hash of every input tensor of every ubatch; the parent compares the two lists line by line.
// Scenarios: prefill in several ubatches, decode across pool and pad boundaries, draft rollbacks, a hole in the middle,
// whole sequence copies with shared reps, ubatches of several sequences, seq_add, seq_div, seq_keep, clear, state write/read,
// M-RoPE image tokens that share a position, position pools (glm5-next) and order pools (qwen4exp), unified and per-sequence streams.
// qwen4.kpool_persist: each ubatch also writes the idx cache of layer 1 as its graph would (a token id per written row, a hash of
// the members and the position per pooled key), and a "P" line hashes the pooled keys of the pools the ubatch reads; these lines
// must be the same with GGML_KPERF_OFF=qwen4.kpool_persist, which re-pools every pool after a restore.
// A state write/read keeps the position, 2D position and token of every idx cell (the 2D position of a pool's first member is where
// its pooled key is rotated), as the attention cache it mirrors does, also in the model of an MTP draft file (M-RoPE, no PLE),
// and qwen4.kpool_persist keeps the pooled keys of every configuration whose idx cells keep that ext.
// The record of qwen4.kpool_persist in a state: restores of a state with it, without it (an older state), with another version,
// another k-pool, an empty record (the pools re-pool), a record of 2 MiB and a state cut inside the record (the restore throws and
// drops the sequence from all caches), a state with the record read with the entry off (skipped), the state of an empty sequence,
// and the state of one sequence read into another one. A model without PLE and without M-RoPE keeps no ext: the entry is off there.
// pad-full: the padded entries of the new-pool list take empty cells only, never a cell of a sequence (also not one of the ubatch), and
// no entry starts with its rep cell (self 0: a padded entry gathers a cell of the ubatch, not the empty cell it writes): one ubatch of n
// one-token sequences (no complete pool, a bound of n/kpool + n entries) next to sequence 0, which leaves f cells free; the list has
// min(bound, f) entries, none in a full cache. pad-mixed: a full cache, the ubatch also completes a pool of sequence 0: the list keeps
// that real entry and has no padded one. pad-shared: a full cache after a copy of sequence 0: no padded entry.
// pad source: in every call the padded entries gather the cell that cpy_k writes for token 0 of the ubatch (row 0 of its k_idxs).
// pad-src: 9 text tokens, then one batch of an image of 12 tokens at one position in 3 ubatches of 4: in ubatches 2 and 3 the
// position of token 0 is also that of lower cells of the sequence, which ubatch 1 wrote; the padded entries take token 0's cell still.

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
#include <array>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <iterator>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

struct config {
    const char * name;
    bool     by_order;
    bool     unified;
    uint32_t n_seq;
    uint32_t n_pos;
    // the model of an MTP draft file of qwen4exp: M-RoPE (its attention cells keep their ext) and no PLE (the idx cache does not
    // ask for an ext of its own); M-RoPE caches take no seq_add or seq_div. Else no RoPE and the PLE that keeps the idx ext.
    bool     draft;
    // false: no PLE and no M-RoPE, the cells keep no ext and qwen4.kpool_persist is off in the memory
    bool     ext = true;
};

const config configs[] = {
    { "order-unified",       true,  true,  3, 4, false },
    { "pos-unified",         false, true,  3, 1, false },
    { "order-streams",       true,  false, 2, 4, false },
    { "order-one-seq",       true,  true,  1, 1, false },
    { "draft-order-unified", true,  true,  3, 4, true  },
    { "noext-order-unified", true,  true,  2, 1, false, false },
    { "draft-order-streams", true,  false, 2, 4, true  },
};

// pad-full: order pools (qwen4exp) and position pools (glm5-next), a unified cache of 1 + 8 sequences; (one-token sequences, free cells)
const config pad_configs[] = {
    { "order-unified-9", true,  true, 9, 4, false },
    { "pos-unified-9",   false, true, 9, 1, false },
};
const std::pair<uint32_t, uint32_t> pad_full_cases[] = { { 4, 0 }, { 4, 2 }, { 4, 16 }, { 8, 0 }, { 8, 3 } };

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

// as io_read, but a read past the end throws, as the reader of a file does
struct io_read_throw : llama_io_read_i {
    const std::vector<uint8_t> & buf;
    size_t pos = 0;

    explicit io_read_throw(const std::vector<uint8_t> & buf) : buf(buf) {}

    void read(void * dst, size_t size) override {
        if (pos + size > buf.size()) {
            throw std::runtime_error("read past the end of the state");
        }
        memcpy(dst, buf.data() + pos, size);
        pos += size;
    }
    void read_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        if (pos + size > buf.size()) {
            throw std::runtime_error("read past the end of the state");
        }
        ggml_backend_tensor_set(tensor, buf.data() + pos, offset, size);
        pos += size;
    }
    size_t n_bytes() override { return pos; }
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

int n_prefix = 0;
int n_holes  = 0;
int n_offset = 0;
int n_calls    = 0;
int n_pad_skip = 0;
int n_pad_src     = 0; // padded entries of all calls
int n_pad_src_bad = 0; // of them, entries that gather another cell than the one cpy_k writes for token 0 of the ubatch
int n_pad_src_rep = 0; // of them, entries of a ubatch whose token 0 shares its position with a lower cell of its sequence
int n_chunk_ok  = 0;
int n_chunk_bad = 0;
int n_chunk_one = 0; // chunked layouts whose last chunk holds one pool
int n_ext_seq   = 0; // sequences restored by a state read
int n_ext_bad   = 0; // of them, idx cells that came back with another position, 2D position or token
int n_variant_bad = 0; // restores of a changed k-pool record that did not end as expected

uint64_t fnv(const void * data, size_t size) {
    uint64_t h = 1469598103934665603ull;
    const uint8_t * p = (const uint8_t *) data;
    for (size_t i = 0; i < size; ++i) {
        h = (h ^ p[i])*1099511628211ull;
    }
    return h;
}

// one scenario run: a memory, the batches, and a line per ubatch and input variant
struct runner {
    const config & cfg;
    llama_model  & model;
    FILE         * out;

    const uint32_t kv_size = 1024;
    const uint32_t kpool;

    std::unique_ptr<llama_memory_hybrid_idx> mem;
    ggml_backend_ptr cpu;
    int step = 0;

    uint64_t n_written = 0;

    // the new-pool entries of the last ubatch (variant 0)
    std::vector<int32_t> last_nidx;
    std::vector<int64_t> last_nrep;

    // pad-src: the name of its lines while its batch runs, and the ubatch of that batch
    std::string pad_src_name;
    int         pad_src_ub = 0;

    runner(const config & cfg, llama_model & model, FILE * out) : cfg(cfg), model(model), out(out), kpool(model.hparams.indexer_kpool) {
        mem.reset(new llama_memory_hybrid_idx(model, false, GGML_TYPE_F16, GGML_TYPE_F16, false, kv_size, 0, LLAMA_SWA_TYPE_NONE,
            GGML_TYPE_F32, GGML_TYPE_F32, std::max(1u, cfg.n_seq), cfg.n_seq, 0, false, false, cfg.unified,
            [](int32_t il) { return il >= 1; }, [](int32_t) { return false; }, [](int32_t il) { return il >= 1; }));
    }

    llama_pos next_pos(llama_seq_id s) const {
        return std::max<llama_pos>(mem->seq_pos_max(s) + 1, 0);
    }

    // the inputs of the current ubatch in three variants: compact range mask (qwen4exp), F16 mask with the selection mask (glm5-next), store only
    void record(const llama_memory_hybrid_idx_context & ctx, const llama_ubatch & ub, const llama_kv_cache::slot_info & sinfo) {
        const uint32_t n_pool  = ctx.get_n_kpool();
        const uint32_t n_new_g = ctx.get_n_kpool_new();
        const uint32_t n_t     = ub.n_tokens;
        const uint32_t top     = model.hparams.indexer_top_k / kpool;
        const uint32_t n_sel   = kpool*std::min(n_pool, top) + kpool - 1;

        fprintf(out, "%s %d n_pool %u ub %u new_g %u strict %d n_kv %u\n", cfg.name, step, n_pool, ctx.get_n_kpool_ub(), n_new_g,
            (int) ctx.kpool_ub_strict_pos(), ctx.get_idx()->get_n_kv());

        std::vector<int32_t> pcell(n_pool);
        std::vector<int32_t> nidx((size_t) kpool*n_new_g);
        std::vector<int64_t> nrep(n_new_g);
        std::vector<int32_t> npos((size_t) 4*n_new_g);

        // the cell cpy_k writes for token 0 (row 0 of the k_idxs of the ubatch), and the lowest cell of its sequence at its position
        const int64_t w0 = (int64_t) sinfo.strm[0]*kv_size + sinfo.idxs[0][0];
        const llama_seq_id s0 = ub.seq_id[0][0];
        const auto & sp0 = mem->get_mem_idx()->get_cells(s0).seq_pos_get(s0);
        const auto it0 = sp0.lower_bound({ ub.pos[0], 0u });
        GGML_ASSERT(it0 != sp0.end() && it0->first == ub.pos[0]);
        const int64_t low0 = (int64_t) sinfo.strm[0]*kv_size + it0->second;

        for (int variant = 0; variant < 3; ++variant) {
            const bool check = variant == 0 && n_pool > llama_kpool_pad(0);
            uint32_t c0 = 0, n_kv = 0;
            if (check) {
                ctx.get_kv_window(c0, n_kv);
            }
            ggml_init_params ip = { ggml_tensor_overhead()*20 + ggml_graph_overhead_custom(16, false), nullptr, true };
            ggml_context_ptr gctx(ggml_init(ip));
            ggml_context * c = gctx.get();

            ggml_tensor * pool_cells = nullptr;
            ggml_tensor * pool_idxs  = nullptr;
            ggml_tensor * pool_mask  = nullptr;
            ggml_tensor * tail_idxs  = nullptr;
            ggml_tensor * sel_mask   = nullptr;
            if (variant < 2) {
                pool_cells = ggml_new_tensor_1d(c, GGML_TYPE_I32, n_pool);
                pool_idxs  = ggml_new_tensor_2d(c, GGML_TYPE_I32, kpool, n_pool);
                pool_mask  = variant == 0 ? ggml_new_tensor_2d(c, GGML_TYPE_I32, 2, n_t) : ggml_new_tensor_2d(c, GGML_TYPE_F16, n_pool, n_t);
                tail_idxs  = ggml_new_tensor_2d(c, GGML_TYPE_I32, kpool - 1, n_t);
            }
            if (variant == 1) {
                sel_mask = ggml_new_tensor_4d(c, GGML_TYPE_F32, n_sel, 1, 1, n_t);
            }
            // a full cache can give a list of no entry: no tensors then, as the graph builds none
            ggml_tensor * new_idxs = n_new_g == 0 ? nullptr : ggml_new_tensor_2d(c, GGML_TYPE_I32, kpool, n_new_g);
            ggml_tensor * new_rep  = n_new_g == 0 ? nullptr : ggml_new_tensor_1d(c, GGML_TYPE_I64, n_new_g);
            ggml_tensor * new_pos  = n_new_g == 0 || variant == 1 ? nullptr : ggml_new_tensor_1d(c, GGML_TYPE_I32, 4*n_new_g);

            const uint32_t first = check ? ctx.kpool_prefix_start(c0, n_kv) : UINT32_MAX;
            ggml_tensor * alt = check ? ggml_new_tensor_2d(c, GGML_TYPE_I32, kpool, first == UINT32_MAX ? n_pool : llama_kpool_pad(0)) : nullptr;
            ggml_tensor * result = first == UINT32_MAX ? alt : ctx.kpool_prefix_idxs(c, first, alt);
            ggml_backend_buffer_ptr buf;
            if (ggml_get_first_tensor(c) != nullptr) {
                buf.reset(ggml_backend_alloc_ctx_tensors_from_buft(c, ggml_backend_cpu_buffer_type()));
                GGML_ASSERT(buf);
                ggml_backend_buffer_clear(buf.get(), 0x5a);
            }

            ctx.set_input_kpool(variant < 2 ? LLAMA_KPOOL_SCORED : LLAMA_KPOOL_STORE_ONLY, pool_cells, pool_idxs, pool_mask, tail_idxs,
                    sel_mask, new_idxs, new_rep, &ub, new_pos, nullptr, nullptr, 0, 0, 0);
            ++n_calls;

            if (check) {
                const int32_t * ref = (const int32_t *) pool_idxs->data;
                const size_t prefix = size_t(n_pool - llama_kpool_pad(0))*kpool;
                bool consecutive = true;
                for (size_t i = 1; i < prefix; ++i) {
                    consecutive &= ref[i] == ref[i - 1] + 1;
                }
                const bool eligible = cfg.by_order && ctx.kpool_one_owner() && ggml_kperf_on(GGML_KPERF_QWEN4_KPOOL_INC);
                GGML_ASSERT((first != UINT32_MAX) == (eligible && consecutive));
                n_holes += eligible && !consecutive;
                ctx.set_input_kpool(LLAMA_KPOOL_SCORED, pool_cells, alt, pool_mask, tail_idxs, nullptr, new_idxs, new_rep,
                        &ub, new_pos, nullptr, nullptr, 0, c0, n_kv);
                ++n_calls;
                if (first != UINT32_MAX) {
                    ++n_prefix;
                    n_offset += first != 0 || c0 != 0;
                    GGML_ASSERT(ctx.kpool_prefix_start(ref[0] + 1, n_kv) == UINT32_MAX);
                    GGML_ASSERT(ctx.kpool_prefix_start(c0, first + prefix - 1) == UINT32_MAX);
                    if (!cpu) {
                        cpu.reset(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr));
                        GGML_ASSERT(cpu);
                    }
                    auto * gf = ggml_new_graph_custom(c, 16, false);
                    ggml_build_forward_expand(gf, result);
                    GGML_ASSERT(ggml_backend_graph_compute(cpu.get(), gf) == GGML_STATUS_SUCCESS);
                }
                for (size_t i = 0; i < size_t(n_pool)*kpool; ++i) {
                    const int32_t expected = i < size_t(ctx.get_n_kpool_ub())*kpool ? ref[i] - int32_t(c0) : int32_t(n_kv);
                    GGML_ASSERT(((const int32_t *) result->data)[i] == expected);
                }
            }

            // padded new entries re-pool one empty cell; past cell 0 they skipped the cells of sequences
            const int32_t * ni = new_idxs ? (const int32_t *) new_idxs->data : nullptr;
            const int64_t * nr = new_rep  ? (const int64_t *) new_rep->data  : nullptr;
            int64_t n_pad = 0;
            for (uint32_t i = 0; i < n_new_g; ++i) {
                bool pad = true;
                for (uint32_t k = 1; k < kpool; ++k) {
                    pad = pad && ni[i*kpool + k] == ni[i*kpool];
                }
                if (pad) {
                    n_pad_skip += nr[i] > n_pad;
                    ++n_pad;
                    // the members of a padded entry: the cell of token 0
                    ++n_pad_src;
                    n_pad_src_bad += ni[i*kpool] != w0;
                    n_pad_src_rep += low0 != w0;
                }
            }

            fprintf(out, "%s %d v%d", cfg.name, step, variant);
            for (ggml_tensor * t : { pool_cells, pool_idxs, pool_mask, tail_idxs, sel_mask, new_idxs, new_rep, new_pos }) {
                fprintf(out, " %016llx", t ? (unsigned long long) fnv(t->data, ggml_nbytes(t)) : 0ull);
            }
            fprintf(out, "\n");

            if (variant == 0) {
                memcpy(pcell.data(), pool_cells->data, ggml_nbytes(pool_cells));
                if (n_new_g > 0) {
                    memcpy(nidx.data(), new_idxs->data, ggml_nbytes(new_idxs));
                    memcpy(nrep.data(), new_rep->data,  ggml_nbytes(new_rep));
                    memcpy(npos.data(), new_pos->data,  ggml_nbytes(new_pos));
                }
            }
        }
        last_nidx = nidx;
        last_nrep = nrep;

        // pad-src: token 0's cell, the lowest cell at its position, the padded entries and the cell(s) they gather
        if (!pad_src_name.empty()) {
            std::string gather;
            uint32_t n_pad = 0;
            for (uint32_t i = 0; i < n_new_g; ++i) {
                bool pad = true;
                for (uint32_t k = 1; k < kpool; ++k) {
                    pad = pad && nidx[i*kpool + k] == nidx[i*kpool];
                }
                if (pad) {
                    ++n_pad;
                    gather += " " + std::to_string(nidx[i*kpool]);
                }
            }
            fprintf(out, "%s ub %d token0 %lld low %lld pads %u gather%s\n", pad_src_name.c_str(), pad_src_ub++, (long long) w0, (long long) low0,
                n_pad, gather.empty() ? " none" : gather.c_str());
        }

        graph(ub, sinfo, pcell, ctx.get_n_kpool_ub(), nidx, nrep, npos, n_new_g);
        pos_chunks(ctx, ub, n_new_g);
    }

    // new_pool_pos chunk by chunk (qwen4exp re-pools at most qwen4exp_kpool_chunk pools at a time and reads the chunks as
    // contiguous views): against the one-chunk layout, the same pools, reps and positions; chunk n_new_g - 1 gives the last
    // chunk one pool (as n_new = 16385 does at chunk 16384), chunk n_new_g and above give the one-chunk layout itself
    void pos_chunks(const llama_memory_hybrid_idx_context & ctx, const llama_ubatch & ub, uint32_t n_new_g) {
        if (n_new_g == 0) {
            return;
        }
        const uint32_t chunks[] = { 0, 1, std::max(1u, n_new_g - 1), std::max(1u, (n_new_g + 1)/2), n_new_g, n_new_g + 3 };
        std::vector<uint8_t> ref_idx, ref_rep;
        std::vector<int32_t> ref_pos;
        for (uint32_t chunk : chunks) {
            ggml_init_params ip = { ggml_tensor_overhead()*4, nullptr, true };
            ggml_context_ptr gctx(ggml_init(ip));
            ggml_context * c = gctx.get();
            ggml_tensor * new_idxs = ggml_new_tensor_2d(c, GGML_TYPE_I32, kpool, n_new_g);
            ggml_tensor * new_rep  = ggml_new_tensor_1d(c, GGML_TYPE_I64, n_new_g);
            ggml_tensor * new_pos  = ggml_new_tensor_1d(c, GGML_TYPE_I32, 4*n_new_g);
            ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors_from_buft(c, ggml_backend_cpu_buffer_type()));
            GGML_ASSERT(buf);
            ggml_backend_buffer_clear(buf.get(), 0x5a);

            ctx.set_input_kpool(LLAMA_KPOOL_STORE_ONLY, nullptr, nullptr, nullptr, nullptr, nullptr, new_idxs, new_rep, &ub, new_pos,
                    nullptr, nullptr, chunk, 0, 0);
            ++n_calls;

            const uint8_t * pi = (const uint8_t *) new_idxs->data;
            const uint8_t * pr = (const uint8_t *) new_rep->data;
            const int32_t * pp = (const int32_t *) new_pos->data;
            if (chunk == 0) {
                ref_idx.assign(pi, pi + ggml_nbytes(new_idxs));
                ref_rep.assign(pr, pr + ggml_nbytes(new_rep));
                ref_pos.assign(pp, pp + 4*n_new_g);
                continue;
            }
            bool ok = memcmp(pi, ref_idx.data(), ref_idx.size()) == 0 && memcmp(pr, ref_rep.data(), ref_rep.size()) == 0;
            const uint32_t cs = std::min(chunk, n_new_g);
            for (uint32_t i0 = 0; i0 < n_new_g; i0 += cs) {
                const uint32_t nc = std::min(cs, n_new_g - i0);
                for (uint32_t s = 0; s < 4; ++s) {
                    for (uint32_t i = 0; i < nc; ++i) {
                        ok = ok && pp[(size_t) 4*i0 + s*nc + i] == ref_pos[(size_t) s*n_new_g + i0 + i];
                    }
                }
            }
            n_chunk_one += cs < n_new_g && n_new_g % cs == 1;
            if (ok) {
                ++n_chunk_ok;
            } else {
                ++n_chunk_bad;
                fprintf(stderr, "FAIL: %s step %d: new_pool_pos in chunks of %u (n_new_g %u) differs from one chunk\n", cfg.name, step, chunk, n_new_g);
            }
        }
    }

    // the writes of the ubatch's graph on the idx cache of layer 1 (F16 rows of a 4-value key and a 4-value pooled key):
    // cpy_k gives each row of the ubatch a new token id and a zero pooled key, then each new pool, padded ones too, gets
    // a hash of the keys of its members and its position; then the pooled keys the indexer reads
    void graph(const llama_ubatch & ub, const llama_kv_cache::slot_info & sinfo, const std::vector<int32_t> & pcell, uint32_t n_pool_ub,
            const std::vector<int32_t> & nidx, const std::vector<int64_t> & nrep, const std::vector<int32_t> & npos, uint32_t n_new_g) {
        ggml_tensor * k = mem->get_mem_idx()->get_k_storage(1);
        const size_t nb   = k->nb[1];
        const size_t half = nb/2;
        GGML_ASSERT(k->type == GGML_TYPE_F16 && half == sizeof(uint64_t));

        std::vector<uint8_t> rows(ggml_nbytes(k));
        ggml_backend_tensor_get(k, rows.data(), 0, rows.size());

        const uint32_t n_tps = (uint32_t) sinfo.size();
        for (uint32_t i = 0; i < ub.n_tokens; ++i) {
            const size_t c = (size_t) sinfo.strm[i / n_tps]*kv_size + sinfo.idxs[i / n_tps][i % n_tps];
            const uint64_t id = ++n_written;
            memcpy(rows.data() + c*nb, &id, sizeof(id));
            memset(rows.data() + c*nb + half, 0, half);
        }

        for (uint32_t i = 0; i < n_new_g; ++i) {
            std::vector<uint8_t> in;
            for (uint32_t j = 0; j < kpool; ++j) {
                const uint8_t * r = rows.data() + (size_t) nidx[(size_t) i*kpool + j]*nb;
                in.insert(in.end(), r, r + half);
            }
            for (uint32_t d = 0; d < 3; ++d) {
                const uint8_t * p = (const uint8_t *) &npos[(size_t) d*n_new_g + i];
                in.insert(in.end(), p, p + sizeof(int32_t));
            }
            const uint64_t v = fnv(in.data(), in.size());
            memcpy(rows.data() + (size_t) nrep[i]*nb + half, &v, sizeof(v));
        }

        ggml_backend_tensor_set(k, rows.data(), 0, rows.size());

        std::vector<uint8_t> rd;
        for (uint32_t ip = 0; ip < n_pool_ub; ++ip) {
            const uint8_t * r = rows.data() + (size_t) pcell[ip]*nb + half;
            rd.insert(rd.end(), r, r + half);
        }
        fprintf(out, "P %s %d %u %016llx\n", cfg.name, step, n_pool_ub, (unsigned long long) fnv(rd.data(), rd.size()));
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
            record(ctx, ctx.get_ubatch(), heads[iu++]);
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

    // n tokens of one sequence in ubatches of at most n_ub tokens
    void prefill(llama_seq_id s, uint32_t n, uint32_t n_ub) {
        const llama_pos p0 = next_pos(s);
        std::vector<std::vector<group>> ubg;
        for (uint32_t i = 0; i < n; i += n_ub) {
            ubg.push_back({ { s, text(p0 + (llama_pos) i, std::min(n_ub, n - i)) } });
        }
        batch(ubg);
    }

    void decode(llama_seq_id s, uint32_t steps) {
        for (uint32_t i = 0; i < steps; ++i) {
            batch({ { { s, text(next_pos(s), 1) } } });
        }
    }

    // M-RoPE image: tokens at one position with distinct 2D positions, then text resumes one position later
    void image(llama_seq_id s, uint32_t n) {
        const llama_pos p = next_pos(s);
        std::vector<tok> t;
        for (uint32_t i = 0; i < n; ++i) {
            t.push_back({ p, p + (llama_pos) (i / 3), p + (llama_pos) (i % 3) });
        }
        batch({ { { s, t } } });
    }

    // (position, y, x, token) of every cell of a sequence, sorted: the cells have other indices after a restore
    static std::vector<std::array<int32_t, 4>> cells_ext(const llama_kv_cache * kv, llama_seq_id s) {
        std::vector<std::array<int32_t, 4>> res;
        const auto & cells = kv->get_cells(s);
        for (const auto & [pos, c] : cells.seq_pos_get(s)) {
            const auto & e = cells.ext_get(c);
            res.push_back({ pos, e.y, e.x, e.tok });
        }
        std::sort(res.begin(), res.end());
        return res;
    }

    void state_roundtrip(llama_seq_id s) {
        const llama_seq_id s0 = s < 0 ? 0 : s;
        const llama_seq_id s1 = s < 0 ? (llama_seq_id) cfg.n_seq : s + 1;
        std::vector<std::vector<std::array<int32_t, 4>>> before;
        for (llama_seq_id q = s0; q < s1; ++q) {
            before.push_back(cells_ext(mem->get_mem_idx(), q));
        }

        io_write w;
        mem->state_write(w, s);
        if (s < 0) {
            mem->clear(true);
        } else {
            GGML_ASSERT(mem->seq_rm(s, -1, -1));
        }
        io_read r(w.buf);
        mem->state_read(r, s);
        GGML_ASSERT(r.pos == w.buf.size());
        fprintf(out, "%s %d state %d bytes %zu\n", cfg.name, step, s, w.buf.size());

        // the idx cells keep what they had, and what the attention cells they mirror have (with an ext to keep)
        for (llama_seq_id q = s0; q < s1 && cfg.ext; ++q) {
            const auto idx  = cells_ext(mem->get_mem_idx(), q);
            const auto attn = cells_ext(mem->get_mem_attn(), q);
            const auto & ref = before[q - s0];
            ++n_ext_seq;
            if (idx != ref || attn != ref) {
                ++n_ext_bad;
                size_t i = 0;
                while (i < idx.size() && i < ref.size() && idx[i] == ref[i]) {
                    ++i;
                }
                fprintf(stderr, "FAIL: %s step %d: state %d, sequence %d: %zu idx cells (%zu before, %zu attention cells, attention %s)",
                        cfg.name, step, s, q, idx.size(), ref.size(), attn.size(), attn == ref ? "kept" : "differs");
                if (i < idx.size() && i < ref.size()) {
                    fprintf(stderr, ", first difference pos %d y %d x %d tok %d, was pos %d y %d x %d tok %d",
                            idx[i][0], idx[i][1], idx[i][2], idx[i][3], ref[i][0], ref[i][1], ref[i][2], ref[i][3]);
                }
                fprintf(stderr, "\n");
            }
        }
    }

    // a state into sequence s; false if the read threw (the memory then dropped the sequence)
    bool restore(const std::vector<uint8_t> & buf, llama_seq_id s) {
        io_read_throw r(buf);
        try {
            mem->state_read(r, s);
        } catch (const std::exception &) {
            return false;
        }
        GGML_ASSERT(r.pos == buf.size());
        return true;
    }

    bool seq_empty(llama_seq_id s) const {
        return mem->get_mem_attn()->seq_pos_max(s) < 0 && mem->get_mem_idx()->seq_pos_max(s) < 0 && mem->get_mem_recr()->seq_pos_max(s) < 0;
    }

    // qwen4.kpool_persist: restores of the state of sequence s with the record of the entry changed. Each process makes the same
    // variants: the record in front of the idx section of the state (40 bytes for one sequence), made here when the memory writes
    // none, and the state without it. Every restore is followed by 2 decode steps, the pooled keys of which the P lines compare.
    void persist_variants(llama_seq_id s) {
        io_write w;
        mem->state_write(w, s);
        io_write wi;
        mem->get_mem_idx()->state_write(wi, s);
        const size_t idx_off = w.buf.size() - wi.buf.size();
        const size_t rec_len = 3*sizeof(uint32_t) + 5*sizeof(uint32_t) + 2*sizeof(int32_t);
        const uint32_t magic = 0x50504b51;
        uint32_t head = 0;
        if (idx_off >= rec_len) {
            memcpy(&head, w.buf.data() + idx_off - rec_len, sizeof(head));
        }
        const bool has_rec = head == magic;
        std::vector<uint8_t> with = w.buf;
        std::vector<uint8_t> without = w.buf;
        size_t r0 = idx_off;
        if (has_rec) {
            r0 -= rec_len;
            without.erase(without.begin() + r0, without.begin() + idx_off);
        } else {
            const uint32_t hdr[] = { magic, 1, 5*sizeof(uint32_t) + 2*sizeof(int32_t), kpool, model.hparams.indexer_head_size,
                model.hparams.n_embd_head_k_full, (uint32_t) cfg.by_order, 1 };
            const int32_t sp[2] = { s, 0 };
            const uint8_t * a = (const uint8_t *) hdr;
            const uint8_t * b = (const uint8_t *) sp;
            std::vector<uint8_t> rec(a, a + sizeof(hdr));
            rec.insert(rec.end(), b, b + sizeof(sp));
            with.insert(with.begin() + r0, rec.begin(), rec.end());
        }
        const auto set_u32 = [](std::vector<uint8_t> b, size_t off, uint32_t v) {
            memcpy(b.data() + off, &v, sizeof(v));
            return b;
        };
        std::vector<uint8_t> empty_rec = set_u32(with, r0 + 8, 0);
        empty_rec.erase(empty_rec.begin() + r0 + 12, empty_rec.begin() + r0 + rec_len);
        struct variant {
            const char *         name;
            std::vector<uint8_t> buf;
            bool                 ok;
        };
        const variant variants[] = {
            { "record",            with,                                       true  },
            { "no record",         without,                                    true  },
            { "version 2",         set_u32(with, r0 + 4, 2),                   true  },
            { "another k-pool",    set_u32(with, r0 + 12, kpool + 4),          true  },
            { "empty record",      empty_rec,                                  true  },
            { "record of 2 MiB",   set_u32(with, r0 + 8, 2u << 20),            false },
            { "cut in the record", std::vector<uint8_t>(with.begin(), with.begin() + r0 + 20), false },
        };
        for (const variant & v : variants) {
            GGML_ASSERT(mem->seq_rm(s, -1, -1));
            const bool ok = restore(v.buf, s);
            const bool dropped = !ok && seq_empty(s);
            fprintf(out, "%s %d persist variant %s: %s\n", cfg.name, step, v.name, ok ? "restored" : dropped ? "refused, the sequence dropped" : "refused");
            if (ok != v.ok || (!ok && !dropped)) {
                ++n_variant_bad;
                fprintf(stderr, "FAIL: %s step %d: the state with the k-pool record variant '%s' %s\n", cfg.name, step, v.name,
                        ok ? "was restored" : dropped ? "was refused" : "was refused and the sequence not dropped");
            }
            if (!ok) {
                GGML_ASSERT(restore(without, s));
            }
            decode(s, 2);
        }

        // the state of an empty sequence: nothing restored, the sequence stays empty
        GGML_ASSERT(mem->seq_rm(s, -1, -1));
        io_write we;
        mem->state_write(we, s);
        const bool ok_empty = restore(we.buf, s) && seq_empty(s);
        fprintf(out, "%s %d persist empty sequence: %s\n", cfg.name, step, ok_empty ? "restored, empty" : "WRONG");
        n_variant_bad += !ok_empty;
        GGML_ASSERT(restore(with, s));
        decode(s, 2);

        // the state of sequence s read into another sequence: its pooled keys as a re-pool gives them
        if (cfg.n_seq >= 2) {
            const llama_seq_id t = s == 0 ? 1 : 0;
            GGML_ASSERT(mem->seq_rm(t, -1, -1));
            const bool ok_cross = restore(with, t);
            fprintf(out, "%s %d persist state of sequence %d into %d: %s\n", cfg.name, step, s, t, ok_cross ? "restored" : "WRONG");
            n_variant_bad += !ok_cross;
            decode(t, 3);
        }
    }

    // the last ubatch's list: its entries, those of them whose first member is their rep cell (a real pool has kpool cells and the rep is
    // the last; a padded entry that would gather the empty cell it writes), the padded ones (all members one cell) and those of them on a
    // cell of any sequence; and the empty cells after the ubatch
    void pad_line(const char * what) {
        const auto & cells = mem->get_mem_idx()->get_cells(0);
        uint32_t n_free = 0;
        for (uint32_t c = 0; c < kv_size; ++c) {
            n_free += cells.is_empty(c);
        }
        uint32_t n_self   = 0;
        uint32_t n_pad    = 0;
        uint32_t n_on_seq = 0;
        for (size_t i = 0; i < last_nrep.size(); ++i) {
            n_self += last_nidx[i*kpool] == last_nrep[i];
            bool pad = true;
            for (uint32_t k = 0; k < kpool; ++k) {
                pad = pad && last_nidx[i*kpool + k] == last_nidx[i*kpool];
            }
            if (pad) {
                ++n_pad;
                n_on_seq += !cells.is_empty((uint32_t) last_nrep[i]);
            }
        }
        fprintf(out, "%s new_g %zu self %u pads %u on_seq %u free %u\n", what, last_nrep.size(), n_self, n_pad, n_on_seq, n_free);
    }

    // a unified cache of kv_size cells: sequence 0 in all of them but n + f, then one ubatch of n one-token sequences 1 .. n
    void pad_full(uint32_t n, uint32_t f) {
        GGML_ASSERT(cfg.unified && cfg.n_seq > n);
        mem->clear(true);
        prefill(0, kv_size - n - f, 256);
        std::vector<group> g;
        for (uint32_t s = 1; s <= n; ++s) {
            g.push_back({ (llama_seq_id) s, text(0, 1) });
        }
        batch({ g });
        pad_line(("pad-full " + std::string(cfg.name) + " n " + std::to_string(n) + " f " + std::to_string(f)).c_str());
        mem->clear(true);
    }

    // a full cache: sequence 0 in 1019 cells, then its token that completes a pool next to 4 one-token sequences
    void pad_mixed() {
        GGML_ASSERT(cfg.unified && cfg.n_seq > 4);
        mem->clear(true);
        prefill(0, kv_size - 5, 256);
        std::vector<group> g = { { 0, text(next_pos(0), 1) } };
        for (llama_seq_id s = 1; s <= 4; ++s) {
            g.push_back({ s, text(0, 1) });
        }
        batch({ g });
        pad_line(("pad-mixed " + std::string(cfg.name)).c_str());
        mem->clear(true);
    }

    // a full cache: sequence 0 in 1020 cells, copied to sequence 1, then a token of sequence 1 next to 3 one-token sequences
    void pad_shared() {
        GGML_ASSERT(cfg.unified && cfg.n_seq > 4);
        mem->clear(true);
        prefill(0, kv_size - 4, 256);
        mem->seq_cp(0, 1, -1, -1);
        std::vector<group> g = { { 1, text(next_pos(1), 1) } };
        for (llama_seq_id s = 2; s <= 4; ++s) {
            g.push_back({ s, text(0, 1) });
        }
        batch({ g });
        pad_line(("pad-shared " + std::string(cfg.name)).c_str());
        mem->clear(true);
    }

    // pad-src: 9 text tokens of sequence 0, then one batch of an image of 12 tokens at one position in 3 ubatches of 4 (the position
    // pools take the same repeated position, as embeddings that start at the last position give it); every ubatch pads
    void pad_src() {
        mem->clear(true);
        prefill(0, 9, 16);
        const llama_pos p = next_pos(0);
        std::vector<std::vector<group>> ubg;
        for (uint32_t u = 0; u < 3; ++u) {
            std::vector<tok> t;
            for (uint32_t i = 0; i < 4; ++i) {
                const uint32_t k = 4*u + i;
                t.push_back({ p, p + (llama_pos) (k / 4), p + (llama_pos) (k % 4) });
            }
            ubg.push_back({ { 0, t } });
        }
        pad_src_name = "pad-src " + std::string(cfg.name);
        pad_src_ub   = 0;
        batch(ubg);
        pad_src_name.clear();
        mem->clear(true);
    }

    void run() {
        prefill(0, 37, 16);
        decode(0, 290);
        if (cfg.n_pos == 4) {
            image(0, 7);
            decode(0, 6);
        }

        // draft rollbacks: 4 tokens, keep the first
        for (int r = 0; r < 6; ++r) {
            const llama_pos p = next_pos(0);
            batch({ { { 0, text(p, 4) } } });
            GGML_ASSERT(mem->seq_rm(0, p + 1, -1));
            decode(0, 1);
        }

        // qwen4exp removes no middle range and no first position: the hole in the middle comes from a jump of the positions
        const llama_pos p_min = mem->get_mem_attn()->seq_pos_min(0);
        GGML_ASSERT(!mem->seq_rm(0, 40, 47));
        GGML_ASSERT(!mem->seq_rm(0, p_min, p_min + 1));
        batch({ { { 0, text(next_pos(0) + 7, 1) } } });
        decode(0, 8);

        // the seq_pos_min of the memory is the position of the recurrent tail here, so the last position goes
        for (int r = 0; r < 4; ++r) {
            const llama_pos p = mem->seq_pos_min(0);
            GGML_ASSERT(mem->seq_rm(0, p, p + 1));
            decode(0, 3);
        }

        if (cfg.n_seq >= 2) {
            if (cfg.unified) {
                // whole copy: both sequences share the cells and the reps of their pools
                mem->seq_cp(0, 1, -1, -1);
                decode(1, 3);
                for (int r = 0; r < 10; ++r) {
                    batch({ { { 0, text(next_pos(0), 2) }, { 1, text(next_pos(1), 2) } } });
                }
                decode(1, 8);
                decode(0, 3);
            } else {
                prefill(1, 21, 8);
                for (int r = 0; r < 10; ++r) {
                    batch({ { { 0, text(next_pos(0), 2) }, { 1, text(next_pos(1), 2) } } });
                }
                // whole copy across streams into the emptied sequence 1 (order pools take no copy into a sequence with cells):
                // stream 1 takes the cells of sequence 0 (the buffers follow at the next update), sequence 1 rebuilds its pools
                // and tables from the copied cells of its own stream
                GGML_ASSERT(mem->seq_rm(1, -1, -1));
                mem->seq_cp(0, 1, -1, -1);
                decode(1, 3);
                for (int r = 0; r < 4; ++r) {
                    batch({ { { 0, text(next_pos(0), 2) }, { 1, text(next_pos(1), 2) } } });
                }
            }

            if (!cfg.draft) {
                mem->seq_add(1, 30, -1, 5);
                decode(1, 6);
                mem->seq_add(1, 60, -1, -2);
                decode(1, 6);

                // stale pools of sequence 1 are marked before the pools that the tokens of sequence 0 complete: the list is sorted after
                for (int r = 0; r < 4; ++r) {
                    mem->seq_add(1, mem->seq_pos_max(1) - 10, -1, 1);
                    batch({ { { 0, text(next_pos(0), 2) }, { 1, text(next_pos(1), 2) } } });
                }
            }
            if (cfg.n_seq >= 3) {
                prefill(2, 9, 4);
                for (int r = 0; r < 6; ++r) {
                    batch({ { { 0, text(next_pos(0), 1) }, { 2, text(next_pos(2), 1) } } });
                }
            }
        }

        if (!cfg.draft) {
            mem->seq_div(0, 10, 50, 2);
            decode(0, 5);
        }

        state_roundtrip(0);
        decode(0, 5);
        if (cfg.n_seq >= 2) {
            state_roundtrip(1);
            decode(1, 5);
        }
        state_roundtrip(-1);
        decode(0, 5);

        if (cfg.n_seq >= 2) {
            mem->seq_keep(0);
            decode(0, 4);
        }

        mem->clear(true);
        if (cfg.n_seq >= 2 && cfg.unified) {
            // cells 0..2 freed under a sequence of 7 tokens: its 8th token lands in cell 0 and keeps the pooled key of its pool,
            // so the padded new entries of the next steps skip cell 0
            prefill(1, 3, 8);
            prefill(0, 7, 8);
            GGML_ASSERT(mem->seq_rm(1, -1, -1));
            decode(0, 6);
        }
        prefill(0, 20, 32);
        decode(0, 10);

        // qwen4.kpool_persist: a state written with an edit pending (the last 30 positions go, the pools from there regroup),
        // a state written right after a restore, and the tail pool completed after a restore
        if (cfg.n_pos == 4) {
            image(0, 7);
        }
        decode(0, 41);
        GGML_ASSERT(mem->seq_rm(0, next_pos(0) - 30, -1));
        state_roundtrip(0);
        decode(0, 9);
        state_roundtrip(0);
        state_roundtrip(0);
        decode(0, 6);

        persist_variants(0);

        if (cfg.by_order && cfg.unified && cfg.n_seq >= 2) {
            // A nonzero start, then a hole inside the first block. Drop and regrow across the block boundary.
            mem->clear(true);
            prefill(1, 17, 17);
            prefill(0, 272, 32);
            GGML_ASSERT(mem->seq_rm(0, 120, -1));
            prefill(1, 16, 16);
            prefill(0, 152, 32);
            std::mt19937 rng(733);
            for (int r = 0; r < 12; ++r) {
                const uint32_t keep = 92 + rng()%172;
                GGML_ASSERT(mem->seq_rm(0, keep, -1));
                prefill(0, 272 - keep, 32);
            }
        }
    }
};

int run_child(bool inc, bool persist, int fd) {
    for (const char * v : { "GGML_KPERF_OFF", "GGML_KPERF_TRACE" }) {
        unsetenv(v);
    }
    // the entries that the path has off, a literal per path
    if (!inc && !persist) {
        setenv("GGML_KPERF_OFF", "qwen4.kpool_inc,qwen4.kpool_persist", 1);
    } else if (!inc) {
        setenv("GGML_KPERF_OFF", "qwen4.kpool_inc", 1);
    } else if (!persist) {
        setenv("GGML_KPERF_OFF", "qwen4.kpool_persist", 1);
    }
    setenv("GGML_KPERF_TRACE", "qwen4.kpool_inc,qwen4.kpool_persist", 1);

    static int hits = 0;
    static int hits_persist = 0;
    static int miss_persist = 0;
    llama_log_set([](ggml_log_level, const char * text, void *) {
        if (strstr(text, "QWEN4_KPOOL_INC_HIT")) {
            ++hits;
        }
        if (strstr(text, "QWEN4_KPOOL_PERSIST_HIT")) {
            ++hits_persist;
        }
        if (strstr(text, "QWEN4_KPOOL_PERSIST_MISS")) {
            ++miss_persist;
        }
    }, nullptr);

    llama_backend_init();
    ggml_kperf_set_thread_model("qwen4exp");
    GGML_ASSERT(ggml_kperf_on(GGML_KPERF_QWEN4_KPOOL_INC) == inc);
    GGML_ASSERT(ggml_kperf_on(GGML_KPERF_QWEN4_KPOOL_PERSIST) == persist);

    FILE * out = fdopen(fd, "w");

    const auto make_model = [](const config & cfg) {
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
        hp.indexer_kpool_by_order = cfg.by_order;
        if (cfg.draft) {
            // as an MTP draft model file of qwen4exp: M-RoPE, no PLE
            hp.rope_type   = LLAMA_ROPE_TYPE_IMROPE;
            hp.ple_n_heads = 0;
        } else {
            // the cells keep their ext (2D position) through a state restore, as with the PLE of the real model
            hp.ple_n_heads = cfg.ext ? 1 : 0;
        }
        model->layers.resize(hp.n_layer_all);
        return model;
    };

    for (const auto & cfg : configs) {
        const int hits_persist0 = hits_persist;
        const int miss_persist0 = miss_persist;

        std::unique_ptr<llama_model> model = make_model(cfg);
        runner r(cfg, *model, out);
        r.run();
        fprintf(out, "%s steps %d persist restores %d misses %d\n", cfg.name, r.step, hits_persist - hits_persist0, miss_persist - miss_persist0);
    }

    for (const auto & cfg : pad_configs) {
        std::unique_ptr<llama_model> model = make_model(cfg);
        runner r(cfg, *model, out);
        for (const auto & [n, f] : pad_full_cases) {
            r.pad_full(n, f);
        }
        r.pad_mixed();
        r.pad_shared();
        r.pad_src();
    }

    GGML_ASSERT(inc ? n_prefix && n_holes && n_offset : !n_prefix);
    // the fast path ran for every set_input_kpool call, the reference for none: the line is the same for both
    fprintf(out, "calls %d pad_skip %d trace %s\n", n_calls, n_pad_skip, hits == (inc ? n_calls : 0) ? "as expected" : "WRONG");
    fprintf(out, "pad_src %d rep %d bad %d\n", n_pad_src, n_pad_src_rep, n_pad_src_bad);
    fprintf(out, "persist restores %d\n", hits_persist);
    fprintf(out, "pos chunks %d bad %d one-pool tails %d\n", n_chunk_ok + n_chunk_bad, n_chunk_bad, n_chunk_one);
    fprintf(out, "restored sequences %d with other idx cells %d\n", n_ext_seq, n_ext_bad);
    fprintf(out, "k-pool record variants with another end %d\n", n_variant_bad);
    fclose(out);

    llama_backend_free();
    return 0;
}

std::string run_path(bool inc, bool persist) {
    int fds[2];
    GGML_ASSERT(pipe(fds) == 0);
    fflush(stdout);
    fflush(stderr);
    const pid_t pid = fork();
    GGML_ASSERT(pid >= 0);
    if (pid == 0) {
        close(fds[0]);
        _exit(run_child(inc, persist, fds[1]));
    }
    close(fds[1]);
    std::string res;
    char buf[65536];
    ssize_t n;
    while ((n = read(fds[0], buf, sizeof(buf))) > 0) {
        res.append(buf, (size_t) n);
    }
    close(fds[0]);
    int status = 0;
    waitpid(pid, &status, 0);
    if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) {
        fprintf(stderr, "child (inc %d, persist %d) failed, status %d\n", (int) inc, (int) persist, status);
        exit(1);
    }
    return res;
}

// the "P" lines of a child's output
std::vector<std::string> pooled_lines(const std::string & s) {
    std::vector<std::string> res;
    size_t a = 0;
    while (a < s.size()) {
        size_t e = s.find('\n', a);
        e = e == std::string::npos ? s.size() : e;
        if (s.compare(a, 2, "P ") == 0) {
            res.push_back(s.substr(a, e - a));
        }
        a = e + 1;
    }
    return res;
}

}

int main() {
    static_assert( llama_kpool_ramp_exact((1u << 24) - 512, 128, 4), "last exact stop");
    static_assert(!llama_kpool_ramp_exact((1u << 24) - 511, 128, 4), "first rounded stop");
    static_assert(!llama_kpool_ramp_exact(0, 1u << 30, 4), "pool count must not wrap");

    const std::string ref = run_path(false, true);
    const std::string inc = run_path(true,  true);
    const std::string nop = run_path(true,  false);

    size_t n_lines = std::count(ref.begin(), ref.end(), '\n');
    if (ref != inc) {
        size_t a = 0;
        size_t line = 0;
        while (true) {
            const size_t ea = ref.find('\n', a);
            const std::string la = ref.substr(a, ea == std::string::npos ? std::string::npos : ea - a);
            const std::string lb = a < inc.size() ? inc.substr(a, la.size()) : std::string();
            if (la != lb || ea == std::string::npos) {
                const std::string lb_line = a < inc.size() ? inc.substr(a, inc.find('\n', a) - a) : std::string("<end of inc>");
                fprintf(stderr, "FAIL at line %zu:\n  ref: %s\n  inc: %s\n", line, la.c_str(), lb_line.c_str());
                break;
            }
            a = ea + 1;
            ++line;
        }
        return 1;
    }

    // every restore keeps the position, 2D position and token of the idx cells (the children print the cells that did not)
    if (ref.find(" with other idx cells 0\n") == std::string::npos || ref.find("restored sequences 0 ") != std::string::npos) {
        fprintf(stderr, "FAIL: a state restore did not keep the ext of the idx cells, or no sequence was restored\n");
        return 1;
    }

    // pad lines: the padded entries on empty cells only, min(bound, free) of them; pad-shared: its count of real entries is printed
    {
        const auto line_of = [&](const std::string & head) {
            const size_t at = ref.find(head + " new_g ");
            return at == std::string::npos ? std::string("no line") : ref.substr(at, ref.find('\n', at) - at);
        };
        bool pad_ok = true;
        for (const auto & cfg : pad_configs) {
            const std::string name = cfg.name;
            std::vector<std::pair<std::string, std::string>> want;
            for (const auto & [n, f] : pad_full_cases) {
                const uint32_t g = std::min(n/4 + n, f);
                want.emplace_back("pad-full " + name + " n " + std::to_string(n) + " f " + std::to_string(f),
                    "new_g " + std::to_string(g) + " self 0 pads " + std::to_string(g) + " on_seq 0 free " + std::to_string(f));
            }
            want.emplace_back("pad-mixed " + name, "new_g 1 self 0 pads 0 on_seq 0 free 0");
            want.emplace_back("pad-shared " + name, "");
            for (const auto & [head, tail] : want) {
                const std::string got = line_of(head);
                const bool ok = tail.empty() ? got.find(" pads 0 on_seq 0 free 0") != std::string::npos && got.size() == got.find(" pads 0 on_seq 0 free 0") + 23
                                             : got == head + " " + tail;
                printf("%s %s\n", ok ? "OK  " : "FAIL", got.c_str());
                if (!ok) {
                    fprintf(stderr, "FAIL: %s: want '%s'\n", got.c_str(), tail.empty() ? "... pads 0 on_seq 0 free 0" : (head + " " + tail).c_str());
                    pad_ok = false;
                }
            }
        }
        if (!pad_ok) {
            return 1;
        }
    }

    // pad source: every padded entry gathers token 0's cell; pad-src: ubatch 1 pads at the lowest cell of its position, ubatches 2 and
    // 3 at token 0's cell above that lowest cell (a cell ubatch 1 wrote)
    {
        int n_src = -1, n_rep = -1, n_bad = -1;
        const size_t at = ref.find("\npad_src ");
        const bool count_ok = at != std::string::npos && sscanf(ref.c_str() + at + 1, "pad_src %d rep %d bad %d", &n_src, &n_rep, &n_bad) == 3 &&
            n_src > 0 && n_rep > 0 && n_bad == 0;
        printf("%s pad_src %d rep %d bad %d\n", count_ok ? "OK  " : "FAIL", n_src, n_rep, n_bad);
        bool src_ok = count_ok;
        for (const auto & cfg : pad_configs) {
            for (int u = 0; u < 3; ++u) {
                const std::string head = "pad-src " + std::string(cfg.name) + " ub " + std::to_string(u) + " ";
                const size_t a = ref.find(head);
                const std::string got = a == std::string::npos ? head + "no line" : ref.substr(a, ref.find('\n', a) - a);
                long long w0 = -1, low = -1;
                unsigned n_pad = 0;
                int n_read = 0;
                bool ok = a != std::string::npos && sscanf(got.c_str() + head.size(), "token0 %lld low %lld pads %u gather%n", &w0, &low, &n_pad, &n_read) == 3 &&
                    n_read > 0 && n_pad > 0 && (u == 0 ? low == w0 : low < w0);
                // every gathered cell is token 0's
                const char * g = got.c_str() + head.size() + n_read;
                for (unsigned k = 0; ok && k < n_pad; ++k) {
                    long long c = -1;
                    int n = 0;
                    ok = sscanf(g, " %lld%n", &c, &n) == 1 && c == w0;
                    g += n;
                }
                ok = ok && *g == '\0';
                printf("%s %s\n", ok ? "OK  " : "FAIL", got.c_str());
                src_ok = src_ok && ok;
            }
        }
        if (!src_ok) {
            fprintf(stderr, "FAIL: a padded new entry gathers another cell than the one cpy_k writes for token 0 of its ubatch\n");
            return 1;
        }
    }

    if (ref.find(" pad_skip 0 ") != std::string::npos) {
        fprintf(stderr, "FAIL: no padded new entry had to skip a cell of a sequence\n");
        return 1;
    }
    if (ref.find(" bad 0 ") == std::string::npos || ref.find(" one-pool tails 0\n") != std::string::npos) {
        fprintf(stderr, "FAIL: new_pool_pos laid out in chunks differs from one chunk, or no chunk layout ended in a one-pool chunk\n");
        return 1;
    }
    if (ref.find("trace as expected") == std::string::npos) {
        fprintf(stderr, "FAIL: the trace lines of qwen4.kpool_inc do not match the path\n");
        return 1;
    }

    // qwen4.kpool_persist: the pooled keys the indexer reads are the same as when every pool re-pools after a restore
    const auto p_inc = pooled_lines(inc);
    const auto p_nop = pooled_lines(nop);
    if (p_inc != p_nop || p_inc.empty()) {
        size_t i = 0;
        while (i < p_inc.size() && i < p_nop.size() && p_inc[i] == p_nop[i]) {
            ++i;
        }
        fprintf(stderr, "FAIL: pooled keys differ from GGML_KPERF_OFF=qwen4.kpool_persist (%zu P lines)\n  persist: %s\n  off:     %s\n", p_inc.size(),
            i < p_inc.size() ? p_inc[i].c_str() : "<end>", i < p_nop.size() ? p_nop[i].c_str() : "<end>");
        return 1;
    }
    // the restores that kept their pooled keys, per configuration and in all: every one with the entry on, none with it off
    const auto persist_counts = [](const std::string & s) {
        std::vector<std::pair<std::string, int>> res;
        const std::string key = "persist restores ";
        size_t a = 0;
        while ((a = s.find(key, a)) != std::string::npos) {
            const size_t b = s.rfind('\n', a);
            const size_t l = b == std::string::npos ? 0 : b + 1;
            res.emplace_back(s.substr(l, a - l), atoi(s.c_str() + a + key.size()));
            a += key.size();
        }
        return res;
    };
    bool persist_ok = true;
    for (const auto & [what, n] : persist_counts(inc)) {
        // a configuration whose cells keep no ext has the entry off in its memory
        const bool no_ext = what.rfind("noext", 0) == 0;
        if (no_ext ? n != 0 : n == 0) {
            fprintf(stderr, "FAIL: qwen4.kpool_persist kept the pooled keys of %d restores: %s\n", n, what.empty() ? "all" : what.c_str());
            persist_ok = false;
        }
    }
    // the misses: the restores of no record, version 2, another k-pool, an empty record, the empty sequence, and the restores
    // without the record after the 2 refused ones
    for (const auto & [what, n] : persist_counts(inc)) {
        if (what.empty() || what.rfind("noext", 0) == 0) {
            continue;
        }
        const size_t at = inc.find(what + "persist restores ");
        const size_t m  = at == std::string::npos ? std::string::npos : inc.find(" misses ", at);
        const int misses = m == std::string::npos ? -1 : atoi(inc.c_str() + m + 8);
        if (misses != 7) {
            fprintf(stderr, "FAIL: qwen4.kpool_persist logged %d misses (want 7): %s\n", misses, what.c_str());
            persist_ok = false;
        }
    }
    for (const std::string * s : { &ref, &nop }) {
        if (s->find("k-pool record variants with another end 0\n") == std::string::npos) {
            fprintf(stderr, "FAIL: a restore of a changed k-pool record did not end as expected (see above)\n");
            persist_ok = false;
        }
    }
    for (const auto & [what, n] : persist_counts(nop)) {
        if (n != 0) {
            fprintf(stderr, "FAIL: GGML_KPERF_OFF=qwen4.kpool_persist kept the pooled keys of %d restores: %s\n", n, what.empty() ? "all" : what.c_str());
            persist_ok = false;
        }
    }
    if (!persist_ok || persist_counts(inc).size() != std::size(configs) + 1) {
        fprintf(stderr, "FAIL: the trace lines of qwen4.kpool_persist do not match the path\n");
        return 1;
    }

    size_t a = 0;
    while ((a = ref.find(" steps ", a)) != std::string::npos) {
        const size_t b = ref.rfind('\n', a) + 1;
        printf("%s\n", ref.substr(b, ref.find('\n', a) - b).c_str());
        ++a;
    }
    printf("%s", ref.substr(ref.rfind("calls ")).c_str());
    printf("test-kpool-inc: OK, %zu lines equal (qwen4.kpool_inc against GGML_KPERF_OFF=qwen4.kpool_inc)\n", n_lines);
    printf("test-kpool-inc: OK, %zu pooled-key lines equal (qwen4.kpool_persist against GGML_KPERF_OFF=qwen4.kpool_persist)\n", p_inc.size());
    return 0;
}
