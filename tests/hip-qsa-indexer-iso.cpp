// qwen4 QSA indexer ops on gfx1103: the scores and picks of a sequence do not depend on the pooled keys of the other sequences
// of the pool row.
// Layout as llama_memory_hybrid_idx_context::set_input_kpool builds it: the pools of sequence A, then those of sequence B, then
// padded pools that read the cell of token 0 (a cell of A). The tokens of A come first, then those of B; a token sees a prefix of
// the pools of its sequence (dense F16 mask or range mask). The rows of B are checked. Modes change the pooled keys of A and the
// padding cell (Q8_0 rows):
//   k_craft  scale +Inf, so the product with the head 0 query (all positive) is +Inf: +Inf plus a -inf mask would be NaN
//   k_big    scale 60000 / 127 * 127: finite, above the F16 range (+Inf in the F16 staging of the tile, WMMA and certified paths)
//   k_large  values about 60000: finite in F16 (moves the key norm maximum of the certified path)
//   k_nan    scale NaN
//   k_ninf   scale -Inf
//   own_craft k_craft on one pool of B (the positive control: B's scores and picks must change)
// Paths: qwen4.qsa_indexer vec (T < 8), qwen4.qsa_kcompact (T < 8, a cold step that copies every row and a warm step that reads
// the tables), the stock gather + lightning indexer, qwen4.qsa_indexer wmma (T >= 8, only with GGML_QWEN4_INDEXER_WMMA=1) and
// the certified qwen4.qsa_indexer_topk (T >= 8). Every path must run: a refused op or a graph that does not compute is a FAIL.
// The WMMA kernel is lossy and opt-in: with GGML_QWEN4_INDEXER_WMMA=1 its cases run the checks, without it they check that the
// op is refused.
// Checks on B's rows (every line counts in the exit code): masked scores have the bits of -inf, visible scores have the bits of
// mode none, and the live picks (top-k of the scores, score above -inf; on the certified path the picks other than -1) are the set
// of mode none. The sign of a masked NaN is printed as INFO (the select join leaves none). qwen4.qsa_kcompact, every row and mode:
// the warm step has the scores of the cold step (bits), its top-k has the members of the cold top-k (the picks the row sees, in
// any order), and the TOP_K_MASK of both steps keeps exactly the cells of these members.
// The certified path also takes two quantities over every pool of the row: the key norm maximum (k_max_norms), which moves only
// its preliminary cut, and the overflow flag of a key above the F16 range, which sends every row to the exact fallback. Neither
// may change a row's live set. The cross-path part runs the same tokens of B alone in the row, after the pools of A and before
// them, with A's keys plain, k_large (the maximum rises) or k_big (the global fallback), and B's keys plain, with exact ties across
// rank k_top, or with 3000 equal pools (a band above 2048: the row fallback); on the certified op (dense and range mask) and on the
// stock tile indexer (gather, lightning indexer, top-k, the same score function). Against B alone on the certified op it reports
// the live set in B's own pool numbers (must be equal), the raw order of the top-k rows (information) and the mask of TOP_K_MASK
// over the cells (must be equal), with the witnesses of the certified runs, which must show the path the case is for: k_big sets
// the overflow flag; the other cases do not, and B's rows take the row fallback as B alone does (the band: every row, else none),
// with k_large raising the key norm maximum above 10x that of B alone. The witnesses come from the debug hook, which launches the
// node again with the cert_v2 coarse kernel (at T >= 48 the graph takes qwen4.qsa_coarse_v3; hip-qsa-indexer compares its flags
// with cert_v2). A run without the debug hook fails.
// usage: hip-qsa-indexer-iso BACKEND_DIR
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-kperf.h"
#include "ggml-qwen4-qsa.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

constexpr int64_t D      = 128;
constexpr int64_t H      = 4;
constexpr int64_t KPOOL  = 4;
constexpr size_t  QBLK   = 34; // block_q8_0
constexpr uint32_t NINF_BITS = 0xFF800000u;

uint32_t bits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, sizeof(u));
    return u;
}

enum iso_mode { M_NONE, M_CRAFT, M_BIG, M_LARGE, M_NAN, M_NINF, M_OWN, M_COUNT };
const char * mode_name[M_COUNT] = { "none", "k_craft", "k_big", "k_large", "k_nan", "k_ninf", "own_craft" };

enum iso_path { P_VEC, P_KCMP, P_STOCK, P_WMMA, P_CERT };
const char * path_name[] = { "vec", "kcmp", "stock", "wmma", "cert" };

// one pool row: the pools of the first sequence, those of the second, then the padding; the tokens in the same order. B's pools
// and tokens have the same cells, keys, queries and weights in every layout, so B's picks can be compared across layouts in
// B's own pool numbers (pool - p0_b). The padded pools read the first cell of the sequence of token 0.
struct iso_layout {
    int64_t np_a    = 0;
    int64_t np_b    = 0;
    int64_t n_pad   = 0;
    int64_t t_a     = 0;
    int64_t t_b     = 0;
    bool    b_first = false;
    int64_t np_a_max = 0; // the cells of A follow those of B (cells do not move with the layout)

    int64_t n_pool()  const { return np_a + np_b + n_pad; }
    int64_t n_tok()   const { return t_a + t_b; }
    int64_t p0_a()    const { return b_first ? np_b : 0; }
    int64_t p0_b()    const { return b_first ? 0 : np_a; }
    int64_t n_cells() const { return KPOOL * (std::max(np_a, np_a_max) + np_b) + 64; }
    int64_t n_kv()    const { return KPOOL * (std::max(np_a, np_a_max) + np_b); }
    bool    tok_b(int64_t t) const { return b_first ? t < t_b : t >= t_a; }
    int64_t tok_local(int64_t t) const { return t - (tok_b(t) ? (b_first ? 0 : t_a) : (b_first ? t_b : 0)); }
    bool    pool_a(int64_t p) const { return p >= p0_a() && p < p0_a() + np_a; }
    bool    pool_b(int64_t p) const { return p >= p0_b() && p < p0_b() + np_b; }
    // the first member cell of a pool (B's pools from cell 0, A's after all of B's), -1 for the padding
    int64_t cell0(int64_t p) const {
        return pool_b(p) ? KPOOL * (p - p0_b()) : pool_a(p) ? KPOOL * (np_b + p - p0_a()) : -1;
    }
    int64_t dummy_cell() const { return tok_b(0) ? 0 : KPOOL * np_b; }
    int32_t cell(int64_t p) const { return int32_t(p < np_a + np_b ? cell0(p) + KPOOL - 1 : dummy_cell()); }
    // first pool and visible pools of token t: a prefix of the pools of its sequence
    int64_t p0(int64_t t) const { return tok_b(t) ? p0_b() : p0_a(); }
    int64_t nv(int64_t t) const {
        const int64_t np = tok_b(t) ? np_b : np_a;
        const int64_t tn = tok_b(t) ? t_b : t_a;
        return std::max<int64_t>(0, np - (tn - 1 - tok_local(t)) % 3);
    }
    bool vis(int64_t t, int64_t p) const { return p >= p0(t) && p < p0(t) + nv(t); }
};

struct iso_data {
    std::vector<float>    q;      // [D, H, T]
    std::vector<float>    w;      // [H, T]
    std::vector<uint8_t>  k;      // Q8_0 [2*D, n_cells], the pooled key in the second half of a row
    std::vector<int32_t>  cells;  // [n_pool]
    std::vector<int32_t>  pidx;   // [KPOOL, n_pool] member cells, n_kv for the padding
    std::vector<uint16_t> mask;   // F16 [n_pool, T]
    std::vector<int32_t>  range;  // I32 [2, T]
    int64_t own_pool = -1;
};

size_t row_bytes() {
    return ggml_row_size(GGML_TYPE_Q8_0, 2 * D);
}

uint8_t * pooled(iso_data & d, int64_t cell) {
    return d.k.data() + size_t(cell) * row_bytes() + (D / 32) * QBLK;
}

// every value of the pooled key of cell = v (the scale v / 127 with bytes 127, or the scale v itself when v is not finite)
void set_key(iso_data & d, int64_t cell, float v) {
    const ggml_fp16_t s = ggml_fp32_to_fp16(std::isfinite(v) ? v / 127.0f : v);
    uint8_t * dst = pooled(d, cell);
    for (int64_t b = 0; b < D / 32; ++b) {
        std::memcpy(dst + b * QBLK, &s, 2);
        std::memset(dst + b * QBLK + 2, 127, 32);
    }
}

// the rows, queries and weights of one sequence (cells [c0, c0 + n_cells_seq), its tokens in order) from its own seed
void fill_seq(iso_data & d, const iso_layout & L, bool seq_b, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-1.5f, 1.5f);
    std::uniform_real_distribution<float> wdist(0.05f, 0.25f);
    const int64_t c0 = seq_b ? 0 : KPOOL * L.np_b;
    const int64_t nc = seq_b ? KPOOL * L.np_b : L.n_cells() - KPOOL * L.np_b;
    std::vector<float> kf(2 * D * nc);
    for (float & x : kf) {
        x = dist(rng);
    }
    ggml_get_type_traits(GGML_TYPE_Q8_0)->from_float_ref(kf.data(), d.k.data() + size_t(c0) * row_bytes(), kf.size());
    for (int64_t t = 0; t < L.n_tok(); ++t) {
        if (L.tok_b(t) != seq_b) {
            continue;
        }
        for (int64_t h = 0; h < H; ++h) {
            for (int64_t i = 0; i < D; ++i) {
                const float x = dist(rng);
                d.q[(t * H + h) * D + i] = h == 0 ? std::fabs(x) + 0.01f : x;
            }
            d.w[t * H + h] = wdist(rng);
        }
    }
}

iso_data make_data(const iso_layout & L, int mode, uint32_t seed) {
    iso_data d;
    const int64_t T = L.n_tok();
    d.q.resize(D * H * T);
    d.w.resize(H * T);
    d.k.resize(row_bytes() * L.n_cells());
    fill_seq(d, L, true,  seed);
    fill_seq(d, L, false, seed + 1);

    d.cells.resize(L.n_pool());
    d.pidx.resize(KPOOL * L.n_pool());
    for (int64_t p = 0; p < L.n_pool(); ++p) {
        d.cells[p] = L.cell(p);
        for (int64_t k = 0; k < KPOOL; ++k) {
            d.pidx[p * KPOOL + k] = int32_t(p < L.np_a + L.np_b ? L.cell0(p) + k : L.n_kv());
        }
    }

    if (mode == M_OWN) {
        d.own_pool = L.p0_b() + L.np_b / 3;
        set_key(d, d.cells[d.own_pool], INFINITY);
    } else if (mode != M_NONE) {
        const float v = mode == M_CRAFT ? INFINITY : mode == M_BIG ? 60000.0f * 127.0f : mode == M_LARGE ? 60000.0f :
                        mode == M_NAN ? NAN : -INFINITY;
        for (int64_t p = L.p0_a(); p < L.p0_a() + L.np_a; ++p) {
            set_key(d, d.cells[p], v);
        }
        if (!L.tok_b(0)) {
            set_key(d, L.dummy_cell(), v); // the padding reads a cell of A
        }
    }

    d.mask.resize(L.n_pool() * T);
    d.range.resize(2 * T);
    for (int64_t t = 0; t < T; ++t) {
        d.range[2 * t + 0] = int32_t(L.p0(t));
        d.range[2 * t + 1] = int32_t(L.nv(t));
        for (int64_t p = 0; p < L.n_pool(); ++p) {
            d.mask[t * L.n_pool() + p] = ggml_fp32_to_fp16(L.vis(t, p) ? 0.0f : -INFINITY);
        }
    }
    return d;
}

struct iso_out {
    std::vector<float>   score; // [n_pool, T] (empty on the certified path)
    std::vector<int32_t> top;   // [k_top, T]
    uint32_t             ctrl[4] = {}; // certified path: k_max_norms[2], global_k_overflow, any_fallback
    std::vector<int32_t> fb;    // certified path: per-row fallback flags
    bool                 dbg_ok = false; // certified path: the debug hook ran, ctrl and fb are valid
    std::vector<uint16_t> cmask; // TOP_K_MASK of the picks over the cells, F16 [n_kv, T]
    // qwen4.qsa_kcompact: score, top and cmask of the warm step (the tables read)
    std::vector<float>    score2;
    std::vector<int32_t>  top2;
    std::vector<uint16_t> cmask2;
};

typedef bool (*qsa_topk_debug_fn)(ggml_backend_t backend, ggml_tensor * node, int coarse, void * s_coarse, void * k_norm, void * ctrl,
                                  void * fb_tok, void * gmax, float * stage2_ms);

struct iso_ctx {
    ggml_backend_t     be  = nullptr;
    ggml_backend_dev_t dev = nullptr;
    qsa_topk_debug_fn  dbg = nullptr;
    bool               wmma_opt_in = false; // GGML_QWEN4_INDEXER_WMMA=1
};

enum run_status { RUN_OK, RUN_REFUSED, RUN_FAILED };
const char * run_status_name[] = { "ran", "op not supported", "graph did not compute" };

// one run of a path
run_status run_path(const iso_ctx & ic, const iso_layout & L, const iso_data & d, iso_path path, bool range, int64_t k_top, iso_out & out) {
    const int64_t T = L.n_tok();
    const int64_t n_pool = L.n_pool();
    ggml_init_params ip = { ggml_tensor_overhead() * 32 + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * q      = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, D, H, T, 1);
    ggml_tensor * k_st   = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, 2 * D, L.n_cells());
    ggml_tensor * k_pool = ggml_view_2d(ctx, k_st, D, L.n_cells(), k_st->nb[1], ggml_row_size(GGML_TYPE_Q8_0, D));
    ggml_tensor * cells  = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_pool);
    ggml_tensor * w      = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, H, T, 1, 1);
    ggml_tensor * m16    = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, n_pool, T, 1, 1);
    ggml_tensor * mr     = ggml_new_tensor_4d(ctx, GGML_TYPE_I32, 2, T, 1, 1);
    ggml_tensor * m      = range ? mr : m16;
    const int64_t n_slot = (n_pool + 3) / 4 * 4;
    ggml_tensor * t_qs   = ggml_new_tensor_2d(ctx, GGML_TYPE_I8, D, n_slot);
    ggml_tensor * t_d    = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, D / 32, n_slot);
    ggml_tensor * slot_c = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_pool); // cold: copy every row into its slot
    ggml_tensor * slot_w = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_pool); // warm: read the slots
    ggml_tensor * pidx   = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, KPOOL, n_pool);

    ggml_tensor * score  = nullptr;
    ggml_tensor * score2 = nullptr;
    ggml_tensor * top    = nullptr;
    switch (path) {
        case P_VEC:
        case P_WMMA:
            score = ggml_qwen4_try_qsa_indexer(ctx, q, k_pool, cells, w, m);
            break;
        case P_KCMP:
            score  = ggml_qwen4_try_qsa_indexer_kcmp(ctx, q, k_pool, cells, w, m, t_qs, t_d, slot_c);
            score2 = ggml_qwen4_try_qsa_indexer_kcmp(ctx, q, k_pool, cells, w, m, t_qs, t_d, slot_w);
            break;
        case P_STOCK:
            score = ggml_lightning_indexer(ctx, q, ggml_reshape_3d(ctx, ggml_get_rows(ctx, k_pool, cells), D, 1, n_pool), w, m16);
            break;
        case P_CERT:
            top = ggml_qwen4_try_qsa_indexer_topk(ctx, q, k_pool, cells, w, m, int32_t(k_top));
            break;
    }
    ggml_tensor * main_op = path == P_CERT ? top : score;
    // qwen4.qsa_kcompact needs both steps: without the warm node there are no warm outputs to check
    if (main_op == nullptr || (path == P_KCMP && score2 == nullptr) || !ggml_backend_dev_supports_op(ic.dev, main_op) ||
            (score2 != nullptr && !ggml_backend_dev_supports_op(ic.dev, score2))) {
        ggml_free(ctx);
        return RUN_REFUSED;
    }
    ggml_tensor * top2 = nullptr;
    if (path != P_CERT) {
        top = ggml_top_k(ctx, score, k_top);
        if (score2 != nullptr) {
            top2 = ggml_top_k(ctx, score2, k_top);
        }
    }
    ggml_tensor * keep   = ggml_fill(ctx, ggml_new_tensor_1d(ctx, GGML_TYPE_F16, L.n_kv()), 0.0f);
    ggml_tensor * cmask  = ggml_top_k_mask(ctx, keep, top, path == P_CERT ? nullptr : score, pidx, nullptr);
    ggml_tensor * cmask2 = top2 != nullptr ? ggml_top_k_mask(ctx, keep, top2, score2, pidx, nullptr) : nullptr;
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, top);
    ggml_build_forward_expand(gf, cmask);
    if (top2 != nullptr) {
        ggml_build_forward_expand(gf, top2); // after the cold step: the copies are in the tables
        ggml_build_forward_expand(gf, cmask2);
    }
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, ic.be);
    if (buf == nullptr) {
        ggml_free(ctx);
        return RUN_FAILED;
    }

    std::vector<int32_t> sc(n_pool), sw(n_pool);
    for (int64_t p = 0; p < n_pool; ++p) {
        sc[p] = int32_t(-2 - p);
        sw[p] = int32_t(p);
    }
    std::vector<uint8_t> poison(ggml_nbytes(t_d), 0xFF); // NaN scales: a slot read before its copy shows up
    ggml_backend_tensor_set(q,      d.q.data(),     0, ggml_nbytes(q));
    ggml_backend_tensor_set(k_st,   d.k.data(),     0, ggml_nbytes(k_st));
    ggml_backend_tensor_set(cells,  d.cells.data(), 0, ggml_nbytes(cells));
    ggml_backend_tensor_set(w,      d.w.data(),     0, ggml_nbytes(w));
    ggml_backend_tensor_set(m16,    d.mask.data(),  0, ggml_nbytes(m16));
    ggml_backend_tensor_set(mr,     d.range.data(), 0, ggml_nbytes(mr));
    ggml_backend_tensor_set(t_d,    poison.data(),  0, ggml_nbytes(t_d));
    ggml_backend_tensor_set(slot_c, sc.data(),      0, ggml_nbytes(slot_c));
    ggml_backend_tensor_set(slot_w, sw.data(),      0, ggml_nbytes(slot_w));
    ggml_backend_tensor_set(pidx,   d.pidx.data(),  0, ggml_nbytes(pidx));
    if (ggml_backend_graph_compute(ic.be, gf) != GGML_STATUS_SUCCESS) {
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
        return RUN_FAILED;
    }

    out.top.resize(k_top * T);
    ggml_backend_tensor_get(top, out.top.data(), 0, ggml_nbytes(top));
    out.cmask.resize(L.n_kv() * T);
    ggml_backend_tensor_get(cmask, out.cmask.data(), 0, ggml_nbytes(cmask));
    if (path == P_CERT) {
        out.score.clear();
        out.fb.assign(T, 0);
        out.dbg_ok = ic.dbg != nullptr && ic.dbg(ic.be, top, 0, nullptr, nullptr, out.ctrl, out.fb.data(), nullptr, nullptr);
        if (!out.dbg_ok) {
            std::memset(out.ctrl, 0xFF, sizeof(out.ctrl));
        }
    } else {
        out.score.resize(n_pool * T);
        ggml_backend_tensor_get(score, out.score.data(), 0, ggml_nbytes(score));
    }
    if (top2 != nullptr) {
        out.score2.resize(n_pool * T);
        out.top2.resize(k_top * T);
        out.cmask2.resize(L.n_kv() * T);
        ggml_backend_tensor_get(score2, out.score2.data(), 0, ggml_nbytes(score2));
        ggml_backend_tensor_get(top2,   out.top2.data(),   0, ggml_nbytes(top2));
        ggml_backend_tensor_get(cmask2, out.cmask2.data(), 0, ggml_nbytes(cmask2));
    }
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return RUN_OK;
}

// the live picks of row t: score above -inf (scores given) or not -1 (certified), sorted
std::vector<int32_t> live_set(const iso_layout & L, const iso_out & o, int64_t t, int64_t k_top) {
    std::vector<int32_t> r;
    for (int64_t j = 0; j < k_top; ++j) {
        const int32_t p = o.top[t * k_top + j];
        if (p < 0 || p >= L.n_pool()) {
            continue;
        }
        if (o.score.empty() || o.score[t * L.n_pool() + p] > -INFINITY) {
            r.push_back(p);
        }
    }
    std::sort(r.begin(), r.end());
    return r;
}

// the picks of row t of a top-k that the row sees (by the layout, not by a score), sorted
std::vector<int32_t> vis_members(const iso_layout & L, const std::vector<int32_t> & top, int64_t t, int64_t k_top) {
    std::vector<int32_t> r;
    for (int64_t j = 0; j < k_top; ++j) {
        const int32_t p = top[t * k_top + j];
        if (p >= 0 && p < L.n_pool() && L.vis(t, p)) {
            r.push_back(p);
        }
    }
    std::sort(r.begin(), r.end());
    return r;
}

// qwen4.qsa_kcompact, every row: the warm step against the cold step
struct warm_diff {
    size_t score = 0, rows = 0, mask_cold = 0, mask_warm = 0;
};

warm_diff warm_check(const iso_layout & L, const iso_data & d, const iso_out & o, int64_t k_top) {
    warm_diff w;
    for (size_t i = 0; i < o.score.size(); ++i) {
        w.score += bits(o.score2[i]) != bits(o.score[i]);
    }
    const int64_t n_kv = L.n_kv();
    std::vector<uint16_t> want(n_kv);
    for (int64_t t = 0; t < L.n_tok(); ++t) {
        const std::vector<int32_t> cold = vis_members(L, o.top, t, k_top);
        w.rows += vis_members(L, o.top2, t, k_top) != cold;
        std::fill(want.begin(), want.end(), uint16_t(0xFC00)); // F16 -inf
        for (const int32_t p : cold) {
            for (int64_t k = 0; k < KPOOL; ++k) {
                const int32_t c = d.pidx[p * KPOOL + k];
                if (c >= 0 && c < n_kv) {
                    want[c] = 0; // the value of keep, +0
                }
            }
        }
        for (int64_t c = 0; c < n_kv; ++c) {
            w.mask_cold += o.cmask[t * n_kv + c] != want[c];
            w.mask_warm += o.cmask2[t * n_kv + c] != want[c];
        }
    }
    return w;
}

int run_sel(const iso_ctx & ic, iso_path path, int64_t t_a, int64_t t_b, bool range) {
    iso_layout L;
    L.np_a = 1536;
    L.np_b = 2560;
    L.n_pad = 64;
    L.t_a = t_a;
    L.t_b = t_b;
    L.np_a_max = L.np_a;
    const int64_t k_top = 512;
    const int64_t T = L.n_tok();
    const uint32_t seed = 4711;
    char tag[128];
    std::snprintf(tag, sizeof(tag), "%s T=%lld (A %lld, B %lld) %s", path_name[path], (long long) T, (long long) t_a, (long long) t_b,
            range ? "range" : "dense");

    iso_out ref;
    const iso_data d0 = make_data(L, M_NONE, seed);
    const run_status st = run_path(ic, L, d0, path, range, k_top, ref);
    if (path == P_WMMA && !ic.wmma_opt_in) {
        const bool ok = st == RUN_REFUSED;
        std::printf("%s %s: without GGML_QWEN4_INDEXER_WMMA=1 the op must be refused: %s\n", ok ? "PASS" : "FAIL", tag,
                st == RUN_REFUSED ? "refused" : "taken");
        return ok ? 0 : 1;
    }
    if (st != RUN_OK) {
        std::printf("FAIL %s: %s%s\n", tag, run_status_name[st], path == P_WMMA ? " (GGML_QWEN4_INDEXER_WMMA=1 is set)" : "");
        return 1;
    }
    // the bits of mode none (scores, or the sorted live sets of the certified path), to compare builds
    {
        uint64_t h = 1469598103934665603ull;
        for (const float x : ref.score) {
            h = (h ^ bits(x)) * 1099511628211ull;
        }
        for (int64_t t = 0; t < T; ++t) {
            for (const int32_t p : live_set(L, ref, t, k_top)) {
                h = (h ^ uint32_t(p)) * 1099511628211ull;
            }
        }
        std::printf("HASH %s none %016llx\n", tag, (unsigned long long) h);
    }
    auto warm_line = [&](int mode, const iso_data & d, const iso_out & o) {
        const warm_diff w = warm_check(L, d, o, k_top);
        const bool ok = w.score == 0 && w.rows == 0 && w.mask_cold == 0 && w.mask_warm == 0;
        std::printf("%s %s %s warm step: scores unlike the cold step %zu of %lld, rows with other members %zu of %lld, "
                "TOP_K_MASK values off the cells of the cold members %zu cold, %zu warm of %lld\n", ok ? "PASS" : "FAIL", tag,
                mode_name[mode], w.score, (long long) (L.n_pool() * T), w.rows, (long long) T, w.mask_cold, w.mask_warm,
                (long long) (L.n_kv() * T));
        return ok ? 0 : 1;
    };
    int n_fail = 0;
    if (path == P_KCMP) {
        n_fail += warm_line(M_NONE, d0, ref);
    }
    for (int mode = M_CRAFT; mode < M_COUNT; ++mode) {
        const iso_data d = make_data(L, mode, seed);
        iso_out o;
        const run_status st_m = run_path(ic, L, d, path, range, k_top, o);
        if (st_m != RUN_OK) {
            std::printf("FAIL %s %s: %s\n", tag, mode_name[mode], run_status_name[st_m]);
            ++n_fail;
            continue;
        }
        size_t masked_bad = 0, vis_diff = 0, tok_changed = 0, nan_neg = 0, nan_pos = 0, n_masked = 0;
        for (int64_t t = 0; t < T; ++t) {
            if (!L.tok_b(t)) {
                continue;
            }
            if (path != P_CERT) {
                for (int64_t p = 0; p < L.n_pool(); ++p) {
                    const size_t i = size_t(t) * L.n_pool() + p;
                    if (!L.vis(t, p)) {
                        ++n_masked;
                        masked_bad += bits(o.score[i]) != NINF_BITS;
                        if (std::isnan(o.score[i])) {
                            (std::signbit(o.score[i]) ? nan_neg : nan_pos)++;
                        }
                    } else {
                        vis_diff += bits(o.score[i]) != bits(ref.score[i]);
                    }
                }
            }
            tok_changed += live_set(L, o, t, k_top) != live_set(L, ref, t, k_top);
        }
        std::string wit;
        if (path == P_CERT) {
            char b[160];
            float kmax, kmax0;
            std::memcpy(&kmax, &o.ctrl[0], 4);
            std::memcpy(&kmax0, &ref.ctrl[0], 4);
            std::snprintf(b, sizeof(b), " (key norm max %.4g, none %.4g; global fallback %u, row fallback %u)", kmax, kmax0, o.ctrl[2], o.ctrl[3]);
            wit = b;
        }
        bool ok;
        if (mode == M_OWN) {
            ok = tok_changed > 0 && masked_bad == 0 && (path == P_CERT || vis_diff > 0);
            std::printf("%s %s %s (control, pool %lld): visible values changed %zu, tokens with another live set %zu, masked not -inf %zu%s\n",
                    ok ? "PASS" : "FAIL", tag, mode_name[mode], (long long) d.own_pool, vis_diff, tok_changed, masked_bad, wit.c_str());
        } else {
            ok = masked_bad == 0 && vis_diff == 0 && tok_changed == 0;
            std::printf("%s %s %s: masked not -inf %zu of %zu, visible values changed %zu, tokens with another live set %zu%s\n",
                    ok ? "PASS" : "FAIL", tag, mode_name[mode], masked_bad, n_masked, vis_diff, tok_changed, wit.c_str());
        }
        if (nan_neg + nan_pos > 0) {
            std::printf("INFO %s %s: masked NaN scores, sign bit set %zu, clear %zu\n", tag, mode_name[mode], nan_neg, nan_pos);
        }
        n_fail += !ok;
        if (path == P_KCMP) {
            n_fail += warm_line(mode, d, o);
        }
    }
    return n_fail;
}

enum b_kind { B_PLAIN, B_TIES, B_BAND, B_CTRL };
const char * b_name[] = { "plain", "ties", "band", "control" };

// B's keys: ties: 480 pools above, 64 equal pools across rank 512, the rest at 0; band: 3000 equal pools (a band above 2048);
// control: plain with the first 600 pools far above the others (the set is then pools 0..511). ties and band take positive
// queries for B (every head).
void shape_b(iso_data & d, const iso_layout & L, int kind) {
    if (kind == B_PLAIN) {
        return;
    }
    std::vector<float> v(D);
    auto put = [&](int64_t i, auto f) {
        for (int64_t j = 0; j < D; ++j) {
            v[j] = f(j);
        }
        ggml_get_type_traits(GGML_TYPE_Q8_0)->from_float_ref(v.data(), pooled(d, d.cells[L.p0_b() + i]), D);
    };
    if (kind == B_CTRL) {
        for (int64_t i = 0; i < 600; ++i) {
            put(i, [](int64_t) { return 1.4f; });
        }
        return;
    }
    for (int64_t t = 0; t < L.n_tok(); ++t) {
        for (int64_t i = 0; i < D * H && L.tok_b(t); ++i) {
            d.q[t * H * D + i] = std::fabs(d.q[t * H * D + i]) + 0.2f;
        }
    }
    for (int64_t i = 0; i < L.np_b; ++i) {
        if (kind == B_TIES) {
            put(i, [&](int64_t j) { return i < 480 ? 2.0f : i < 544 ? 0.5f + 0.01f * float(j & 7) : -1.0f; });
        } else if (i < 3000) {
            put(i, [](int64_t) { return 0.5f; });
        }
    }
}

// the picks of row t in B's pool numbers, -1 kept (raw order) or the live ones sorted
std::vector<int32_t> b_picks(const iso_layout & L, const iso_out & o, int64_t t, int64_t k_top, bool sorted_live) {
    std::vector<int32_t> r;
    for (int64_t j = 0; j < k_top; ++j) {
        const int32_t p = o.top[t * k_top + j];
        const bool live = p >= 0 && p < L.n_pool() && (o.score.empty() || o.score[t * L.n_pool() + p] > -INFINITY);
        if (live || !sorted_live) {
            r.push_back(live ? int32_t(p - L.p0_b()) : -1);
        }
    }
    if (sorted_live) {
        std::sort(r.begin(), r.end());
    }
    return r;
}

// the rows of B's tokens in token order
std::vector<int64_t> b_rows(const iso_layout & L) {
    std::vector<int64_t> r;
    for (int64_t t = 0; t < L.n_tok(); ++t) {
        if (L.tok_b(t)) {
            r.push_back(t);
        }
    }
    return r;
}

int run_cross(const iso_ctx & ic, int kind, int64_t t_b) {
    const int64_t k_top = 512;
    const uint32_t seed = 977;
    auto layout = [&](int lay) {
        iso_layout L;
        L.np_b = 4096;
        L.np_a = lay == 0 ? 0 : 2048;
        L.np_a_max = 2048;
        L.n_pad = 64;
        L.t_b = t_b;
        L.t_a = lay == 0 ? 0 : t_b;
        L.b_first = lay == 2;
        return L;
    };
    const char * lay_name[3] = { "B alone", "A then B", "B then A" };
    auto data = [&](const iso_layout & L, int a_mode, int b_kind) {
        iso_data d = make_data(L, a_mode, seed);
        shape_b(d, L, b_kind);
        return d;
    };

    // the reference: B alone on the certified op, dense mask
    const iso_layout L0 = layout(0);
    iso_out ref;
    const run_status st = run_path(ic, L0, data(L0, M_NONE, kind), P_CERT, false, k_top, ref);
    if (st != RUN_OK) {
        std::printf("FAIL cross %s T_B=%lld: certified op, B alone: %s\n", b_name[kind], (long long) t_b, run_status_name[st]);
        return 1;
    }
    const std::vector<int64_t> rows0 = b_rows(L0);
    float kmax0;
    std::memcpy(&kmax0, &ref.ctrl[0], 4);

    int n_fail = 0;
    // the control: a pool of B far above the others must change every row's set
    if (kind == B_PLAIN) {
        iso_out o;
        const bool ran = run_path(ic, L0, data(L0, M_NONE, B_CTRL), P_CERT, false, k_top, o) == RUN_OK;
        size_t diff = 0;
        for (const int64_t t : rows0) {
            diff += ran && b_picks(L0, o, t, k_top, true) != b_picks(L0, ref, t, k_top, true);
        }
        const bool ok = ran && diff == rows0.size();
        n_fail += !ok;
        std::printf("%s cross control T_B=%lld: 600 pools of B far above the others change the live set of %zu of %zu rows\n",
                ok ? "PASS" : "FAIL", (long long) t_b, diff, rows0.size());
    }

    const int a_modes[3] = { M_NONE, M_LARGE, M_BIG };
    for (int lay = 0; lay < 3; ++lay) {
        const iso_layout L = layout(lay);
        const std::vector<int64_t> rows = b_rows(L);
        for (const int a_mode : a_modes) {
            if (lay == 0 && a_mode != M_NONE) {
                continue;
            }
            const iso_data d = data(L, a_mode, kind);
            for (const int pv : { 0, 1, 2 }) {
                const iso_path path = pv == 2 ? P_STOCK : P_CERT;
                const bool range = pv == 1;
                iso_out o;
                const run_status st_c = run_path(ic, L, d, path, range, k_top, o);
                if (st_c != RUN_OK) {
                    std::printf("FAIL cross %s T_B=%lld %s A %s %s: %s\n", b_name[kind], (long long) t_b, lay_name[lay],
                            mode_name[a_mode], path_name[path], run_status_name[st_c]);
                    n_fail++;
                    continue;
                }
                size_t set_diff = 0, raw_same = 0, mask_diff = 0, fb_rows = 0;
                for (size_t i = 0; i < rows.size(); ++i) {
                    const int64_t t = rows[i], t0 = rows0[i];
                    set_diff += b_picks(L, o, t, k_top, true) != b_picks(L0, ref, t0, k_top, true);
                    raw_same += b_picks(L, o, t, k_top, false) == b_picks(L0, ref, t0, k_top, false);
                    for (int64_t c = 0; c < L.n_kv(); ++c) {
                        mask_diff += o.cmask[t * L.n_kv() + c] != ref.cmask[t0 * L0.n_kv() + c];
                    }
                    fb_rows += path == P_CERT && o.fb[t] != 0;
                }
                // the witnesses: the case must take the path it is for
                std::string wit;
                bool wit_ok = true;
                if (path == P_CERT) {
                    float kmax;
                    std::memcpy(&kmax, &o.ctrl[0], 4);
                    const bool kovf = o.ctrl[2] != 0;
                    const bool dbg  = o.dbg_ok && ref.dbg_ok;
                    if (a_mode == M_BIG) {
                        wit_ok = dbg && kovf;
                    } else {
                        const size_t fb_want = kind == B_BAND ? rows.size() : 0;
                        wit_ok = dbg && !kovf && fb_rows == fb_want && (a_mode != M_LARGE || kmax > 10.0f * kmax0);
                    }
                    char b[200];
                    std::snprintf(b, sizeof(b), "; key norm max %.4g (B alone %.4g), global fallback %d, B rows with the row fallback %zu%s",
                            kmax, kmax0, int(kovf), fb_rows, dbg ? "" : ", NO DEBUG HOOK");
                    wit = b;
                }
                const bool ok = set_diff == 0 && mask_diff == 0 && wit_ok;
                n_fail += !ok;
                std::printf("%s cross %s T_B=%lld %s A %s %s%s: rows with another live set %zu of %zu, TOP_K_MASK values differ %zu, "
                        "raw rows identical %zu (information)%s%s\n", ok ? "PASS" : "FAIL", b_name[kind], (long long) t_b, lay_name[lay],
                        mode_name[a_mode], path_name[path], path == P_CERT ? (range ? " range" : " dense") : "", set_diff, rows.size(),
                        mask_diff, raw_same, wit.c_str(), wit_ok ? "" : " (WITNESS: the case did not take its path)");
            }
        }
    }
    return n_fail;
}

ggml_backend_t open_hip(const char * dir, ggml_backend_dev_t * out_dev) {
    ggml_backend_load_all_from_path(dir);
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        const auto type = ggml_backend_dev_type(dev);
        if (type == GGML_BACKEND_DEVICE_TYPE_GPU || type == GGML_BACKEND_DEVICE_TYPE_IGPU) {
            *out_dev = dev;
            return ggml_backend_dev_init(dev, nullptr);
        }
    }
    return nullptr;
}

} // namespace

int main(int argc, char ** argv) {
    setvbuf(stdout, nullptr, _IOLBF, 0);
    if (argc < 2) {
        std::fprintf(stderr, "usage: hip-qsa-indexer-iso BACKEND_DIR\n");
        return 2;
    }
    iso_ctx ic;
    ic.be = open_hip(argv[1], &ic.dev);
    if (ic.be == nullptr) {
        std::fprintf(stderr, "no ROCm/HIP GPU device found\n");
        return 2;
    }
    ggml_kperf_set_model("qwen4exp");
    ic.dbg = (qsa_topk_debug_fn) ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(ic.dev), "ggml_backend_qwen4_qsa_topk_debug");
    const char * wmma_env = std::getenv("GGML_QWEN4_INDEXER_WMMA");
    ic.wmma_opt_in = wmma_env != nullptr && std::strcmp(wmma_env, "1") == 0;

    int n_fail = 0;
    // T = 1: the pools of A without its tokens (the op must not need them)
    for (const bool range : { false, true }) {
        n_fail += run_sel(ic, P_VEC, 0, 1, range);
        n_fail += run_sel(ic, P_VEC, 2, 2, range);
        n_fail += run_sel(ic, P_VEC, 3, 4, range);
        n_fail += run_sel(ic, P_KCMP, 0, 1, range);
        n_fail += run_sel(ic, P_KCMP, 2, 2, range);
        n_fail += run_sel(ic, P_WMMA, 4, 4, range);
        n_fail += run_sel(ic, P_WMMA, 8, 8, range);
        n_fail += run_sel(ic, P_CERT, 4, 4, range);
        n_fail += run_sel(ic, P_CERT, 32, 32, range);
    }
    n_fail += run_sel(ic, P_STOCK, 2, 2, false);
    n_fail += run_sel(ic, P_STOCK, 4, 4, false);
    n_fail += run_sel(ic, P_STOCK, 8, 8, false);
    for (const int64_t t_b : { 8, 64 }) {
        for (const int kind : { B_PLAIN, B_TIES, B_BAND }) {
            n_fail += run_cross(ic, kind, t_b);
        }
    }

    ggml_backend_free(ic.be);
    std::printf("%s: %d failed checks\n", n_fail == 0 ? "OK" : "FAILED", n_fail);
    return n_fail == 0 ? 0 : 1;
}
