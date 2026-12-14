#pragma once

// The limits of the own-list builders of qwen4-qsa-tok.cu and their selector, and of the forms of the per-token attention F, host only
// (no HIP), so that a CPU test (test-qwen4-qsa-tok-limits) checks the same functions as the launchers use. The kernels use the range
// and list helpers too.

#include <climits>
#include <cstddef>
#include <cstdint>

#if defined(__HIP__) || defined(__CUDACC__)
#define QWEN4_QSA_TOK_HD __host__ __device__
#else
#define QWEN4_QSA_TOK_HD
#endif

// the offset of {p0, nv} of token t in pool_range I32 [2, n_tok]; int64: 2*t does not fit an int for t >= 2^30
static inline QWEN4_QSA_TOK_HD int64_t qwen4_qsa_tok_range_offset(int t) {
    return 2*(int64_t) t;
}

// the pool ids [lo, hi) that a token may pick: its range [p0, p0 + nv) cut to the pool table [0, n_pool). Both ends are clamped to
// [0, n_pool] in int64 before they are narrowed, so 0 <= lo <= hi <= n_pool for any p0, nv (a bad range gives the part in the table,
// maybe empty). Returns true when the range is not in the table (fault RANGE).
static inline QWEN4_QSA_TOK_HD bool qwen4_qsa_tok_visible(int p0, int nv, int n_pool, int & lo, int & hi) {
    const int64_t np = n_pool > 0 ? n_pool : 0;
    const int64_t pe = (int64_t) p0 + nv;
    const int64_t l  = p0 < 0 ? 0 : (p0 > np ? np : p0);
    const int64_t h  = pe < l ? l : (pe > np ? np : pe);
    lo = (int) l;
    hi = (int) h;
    return p0 < 0 || nv < 0 || pe > np;
}

// whether a pick slot holds an id that no selector writes (fault RANGE): neither a pool of the table [0, n_pool) nor -1. The fill of a
// selector is one of the two: -1 (qwen4.qsa_indexer_topk, its certificate too) or a pool of the table outside the token's range (the
// masked pools that ggml_top_k of the score path returns; it returns ids of the table only). Such an id is not in [lo, hi) of
// qwen4_qsa_tok_visible, so it is never read as a pool; this only sets the fault.
static inline QWEN4_QSA_TOK_HD bool qwen4_qsa_tok_pick_out(int p, int n_pool) {
    return p < -1 || p >= n_pool;
}

// the bytes [p, p + n) of a tensor passed to the builders
struct qwen4_qsa_tok_span {
    uintptr_t p;
    size_t    n;
};

// the index of an output x[o] (o >= n_in) that shares a byte with another parameter x[j], j != o, else -1. Self is skipped by the
// parameter index, so the same tensor passed as two parameters is found. Inputs (x[0 .. n_in)) may share bytes; an empty span shares none.
static inline int qwen4_qsa_tok_overlap(const qwen4_qsa_tok_span * x, int n, int n_in) {
    for (int o = n_in; o < n; ++o) {
        for (int j = 0; j < n; ++j) {
            if (j == o || x[o].n == 0 || x[j].n == 0) {
                continue;
            }
            // the later start lies before the end of the other span (a difference: no end address that can wrap)
            const bool meet = x[o].p >= x[j].p ? x[o].p - x[j].p < x[j].n : x[j].p - x[o].p < x[o].n;
            if (meet) {
                return o;
            }
        }
    }
    return -1;
}

enum qwen4_qsa_tok_builder : int {
    QWEN4_QSA_TOK_BUILDER_V4 = 0, // bitonic sort of the keys (pool id, slot), one thread per pick
    QWEN4_QSA_TOK_BUILDER_BM = 1, // a bitmap of the picked pool ids in LDS, no sort; faster for small pool counts
};

// builder v4: one thread per pick slot, at most 1024 (its LDS arrays, the 10-bit slot of its sort key)
static constexpr int QWEN4_QSA_TOK_V4_MAX_TOP = 1024;
// builder BM: a bitmap of QWEN4_QSA_TOK_BM_WORDS words in LDS (262144 pools, 32 KB), at most QWEN4_QSA_TOK_BM_MAX_TOP picks
static constexpr int QWEN4_QSA_TOK_BM_WORDS   = 8192;
static constexpr int QWEN4_QSA_TOK_BM_MAX_TOP = 1024;
// the selector takes BM below this many pool cells (n_pool*kpool): BM was faster alone and in the op at chat start (256 to 2000
// cells), equal or slower at depth
static constexpr int64_t QWEN4_QSA_TOK_BM_CELLS = 2048;

struct qwen4_qsa_tok_shape {
    int64_t n_tok;
    int64_t n_kv;
    int64_t n_pool;
    int64_t kpool;
    int64_t n_tail;
    int64_t n_top;
    int64_t n_pack;
};

// nullptr when builder b (QWEN4_QSA_TOK_BUILDER_V4 or _BM; any other value is refused) takes the shape, else why it does not. The
// memory limits (the LDS arrays, the block size, the int sort key, the int arguments of the kernels) refuse also with check false;
// check false skips only the limits of a right list (members per pick, tails, picks of BM, list capacity, counter range), whose
// kernels stay in bounds past them. counters: the counters are added.
static inline const char * qwen4_qsa_tok_build_refusal(const qwen4_qsa_tok_shape & s, int b, bool check, bool counters) {
    if (b != QWEN4_QSA_TOK_BUILDER_V4 && b != QWEN4_QSA_TOK_BUILDER_BM) {
        return "unknown builder";
    }
    if (s.n_tok < 0 || s.n_kv < 0 || s.n_pool < 0 || s.kpool < 0 || s.n_tail < 0 || s.n_top < 0 || s.n_pack < 0) {
        return "a negative extent";
    }
    if (s.n_tok > INT_MAX || s.n_kv > INT_MAX || s.n_pool > INT_MAX || s.kpool > INT_MAX || s.n_tail > INT_MAX || s.n_top > INT_MAX) {
        return "an extent past INT_MAX (int kernel arguments)";
    }
    if (s.n_pack > INT_MAX - 255) {
        return "n_pack > INT_MAX - 255 (kv_max rounds the list length up to 256)";
    }
    if (b == QWEN4_QSA_TOK_BUILDER_V4 && s.n_top > QWEN4_QSA_TOK_V4_MAX_TOP) {
        return "n_top > 1024 (builder v4: one thread per pick, LDS arrays of 1024, 10-bit slot)";
    }
    if (b == QWEN4_QSA_TOK_BUILDER_V4 && s.n_pool >= (int64_t(1) << 21)) {
        return "n_pool >= 2^21 (builder v4: int sort key pool id << 10)";
    }
    if (b == QWEN4_QSA_TOK_BUILDER_BM && s.n_pool > int64_t(32)*QWEN4_QSA_TOK_BM_WORDS) {
        return "n_pool > 262144 (builder BM: LDS bitmap of 8192 words)";
    }
    if (!check) {
        return nullptr;
    }
    // limits of a right list: past them the kernels stay in bounds, but drop members, tails or picks, or cut the list
    if (s.kpool < 1 || s.kpool > 4) {
        return "kpool out of [1, 4] (one int4 of members per pick)";
    }
    if (s.n_tail > 32) {
        return "n_tail > 32 (one wave32 ballot)";
    }
    if (s.n_top < 1) {
        return "n_top < 1";
    }
    if (b == QWEN4_QSA_TOK_BUILDER_BM && s.n_top > QWEN4_QSA_TOK_BM_MAX_TOP) {
        return "n_top > 1024 (builder BM: 4 picks per thread of 256)";
    }
    if (s.n_kv < 1) {
        return "n_kv < 1";
    }
    // the extents are at most INT_MAX here: no int64 overflow
    if (s.kpool*s.n_top + s.n_tail > s.n_pack) {
        return "kpool*n_top + n_tail > n_pack (list capacity)";
    }
    if (counters && s.n_tok*s.n_pack > INT_MAX) {
        return "n_tok*n_pack > INT_MAX (int32 counters of one call)";
    }
    return nullptr;
}

// BM when the pools hold fewer than QWEN4_QSA_TOK_BM_CELLS cells and BM takes the shape, else v4; the product n_pool*kpool is formed
// only after BM took the shape (n_pool <= 262144, kpool <= 4)
static inline qwen4_qsa_tok_builder qwen4_qsa_tok_build_choose(const qwen4_qsa_tok_shape & s) {
    if (qwen4_qsa_tok_build_refusal(s, QWEN4_QSA_TOK_BUILDER_BM, true, false) == nullptr && s.n_pool*s.kpool < QWEN4_QSA_TOK_BM_CELLS) {
        return QWEN4_QSA_TOK_BUILDER_BM;
    }
    return QWEN4_QSA_TOK_BUILDER_V4;
}

// A form of the per-token attention F reads the own list of a token from rows I32 [n_pack, n_tok]: the first qwen4_qsa_tok_f_len
// entries, and of those only the entries that qwen4_qsa_tok_f_cell takes as cells are addresses. Any other value (the -1 fill, the n_kv
// sentinel, a list fault) is never an address and its K and V halves are +0, so no list value can reach memory outside K and V.
enum qwen4_qsa_tok_form : int {
    QWEN4_QSA_TOK_FORM_OM  = 0, // the oracle: one warp per (token, KV head), operands from global memory (tests)
    QWEN4_QSA_TOK_FORM_SM  = 1, // Form S: one block of 8 warps per (token, KV head), the steps staged in LDS
    QWEN4_QSA_TOK_FORM_YP1 = 2, // Y forms: one kernel writes the S of every step to an S buffer, a second one runs softmax and PV
    QWEN4_QSA_TOK_FORM_YB2 = 3, //   Yb2: Yp1 with branch-free steps
    QWEN4_QSA_TOK_FORM_SW4 = 4, //   SW4: 4 warps per block, the softmax of 8 steps staged in LDS
    QWEN4_QSA_TOK_FORM_W2  = 5, // w2qBm: two warps per (token, KV head) split the steps, 4 tokens per block, Q8_0 only
    QWEN4_QSA_TOK_FORM_PW  = 6, // pwBm: one warp per (token, KV head), 8 tokens per block, Q8_0 only
    QWEN4_QSA_TOK_FORM_GF  = 7, // gf4n (d0 band): the window converted once to f16 planes, Q8_0 only
    QWEN4_QSA_TOK_FORM_N   = 8,
};

// the entries a form reads: n_t cut to [0, n_pack] (n_t is past n_pack after a PACK fault)
static inline QWEN4_QSA_TOK_HD int qwen4_qsa_tok_f_len(int n_t, int n_pack) {
    return n_t < 0 ? 0 : (n_t > n_pack ? n_pack : n_t);
}

// an entry of the own list is a cell to load only when it is in [0, n_kv)
static inline QWEN4_QSA_TOK_HD bool qwen4_qsa_tok_f_cell(int c, int n_kv) {
    return c >= 0 && c < n_kv;
}

// the entry i = 16 s + r of key slot r (0..15) of step s (>= 0) of a form that walks the list in steps of 16, ns = (n + 15) / 16 steps
// of a length n = qwen4_qsa_tok_f_len(...): false for a step past the list (s >= ns, also a prefetch of a later step). 16 s + r is formed
// only for s < ns, so it stays in int for every s: n <= n_pack <= INT_MAX - 15 gives 16 (ns - 1) + 15 <= INT_MAX.
static inline QWEN4_QSA_TOK_HD bool qwen4_qsa_tok_f_slot(int s, int r, int ns, int & i) {
    if (s >= ns) {
        return false;
    }
    i = 16*s + r;
    return true;
}

struct qwen4_qsa_tok_f_shape {
    int64_t n_tok;
    int64_t n_head;     // query heads of Q and out, f32 [head_dim, n_head, n_tok]
    int64_t n_head_kv;
    int64_t head_dim;
    bool    q8;         // K and V are Q8_0 (else F16)
    int64_t row_bytes;  // one KV head of one cell
    int64_t cell_bytes; // one cell, every KV head
    int64_t n_kv;       // cells of K and V
    int64_t n_pack;     // the stride of the own lists
};

// Form S runs one grid row per token
static constexpr int64_t QWEN4_QSA_TOK_F_SM_MAX_TOK = 65535;
// the Y forms take at most 256 tokens per call and copy the own list of a token to LDS
static constexpr int64_t QWEN4_QSA_TOK_F_Y_MAX_TOK  = 256;
static constexpr int64_t QWEN4_QSA_TOK_F_Y_MAX_PACK = 2304;
// the body forms run one grid row of blocks: 2^24 tokens keep the threads in x below 2^32 and a token index in int
static constexpr int64_t QWEN4_QSA_TOK_F_BODY_MAX_TOK = int64_t(1) << 24;
// gf4n converts every cell of the window (2 KiB per cell): at most W_gf cells, the scanned window cap; a longer window takes another form
static constexpr int64_t QWEN4_QSA_TOK_F_GF_MAX_KV = 4102;

// nullptr when form f (QWEN4_QSA_TOK_FORM_*; any other value is refused) takes a call of n_tok tokens over n_kv cells with own lists of
// stride n_pack, K and V Q8_0 (q8) or F16, else why it does not: the limits of the forms on the extents of a call, apart from the head
// layout (qwen4_qsa_tok_f_refusal checks both). The limits on these extents of every form come first, then the limits of form f.
static inline const char * qwen4_qsa_tok_f_extent_refusal(int f, int64_t n_tok, int64_t n_kv, int64_t n_pack, bool q8) {
    if (f < 0 || f >= QWEN4_QSA_TOK_FORM_N) {
        return "unknown form";
    }
    if (n_tok < 0 || n_kv < 0 || n_pack < 0) {
        return "a negative extent";
    }
    if (n_tok > INT_MAX || n_kv > INT_MAX) {
        return "an extent past INT_MAX (int kernel arguments)";
    }
    if (n_pack > INT_MAX - 15) {
        return "n_pack > INT_MAX - 15 (steps of 16 own rows)";
    }
    if (f == QWEN4_QSA_TOK_FORM_SM && n_tok > QWEN4_QSA_TOK_F_SM_MAX_TOK) {
        return "n_tok > 65535 (Form S: one grid row per token)";
    }
    const bool y = f == QWEN4_QSA_TOK_FORM_YP1 || f == QWEN4_QSA_TOK_FORM_YB2 || f == QWEN4_QSA_TOK_FORM_SW4;
    if (y && n_tok > QWEN4_QSA_TOK_F_Y_MAX_TOK) {
        return "n_tok > 256 (Y forms)";
    }
    if (y && (n_pack < 16 || n_pack % 16 != 0)) {
        return "n_pack not a positive multiple of 16 (Y forms: an S buffer of whole steps)";
    }
    if (y && n_pack > QWEN4_QSA_TOK_F_Y_MAX_PACK) {
        return "n_pack > 2304 (Y forms: the own list in LDS)";
    }
    if (y && n_kv < 1) {
        return "n_kv < 1 (Y forms: no cell to read)";
    }
    const bool body = f == QWEN4_QSA_TOK_FORM_W2 || f == QWEN4_QSA_TOK_FORM_PW;
    if ((body || f == QWEN4_QSA_TOK_FORM_GF) && !q8) {
        return "K / V not Q8_0 (the body forms and gf4n read Q8_0 blocks)";
    }
    if (body && n_tok > QWEN4_QSA_TOK_F_BODY_MAX_TOK) {
        return "n_tok > 2^24 (body forms: one grid row, an int token index)";
    }
    if (f == QWEN4_QSA_TOK_FORM_GF && n_kv > QWEN4_QSA_TOK_F_GF_MAX_KV) {
        return "n_kv > 4102 (gf4n: the window cap W_gf)";
    }
    return nullptr;
}

// nullptr when form f (QWEN4_QSA_TOK_FORM_*; any other value is refused) takes the shape, else why it does not. The limits of every
// form come first, then the limits of form f. Every limit is one of the kernels' memory or address limits, so there is no unchecked
// mode.
static inline const char * qwen4_qsa_tok_f_refusal(const qwen4_qsa_tok_f_shape & s, int f) {
    if (f < 0 || f >= QWEN4_QSA_TOK_FORM_N) {
        return "unknown form";
    }
    if (s.n_tok < 0 || s.n_head < 0 || s.n_head_kv < 0 || s.head_dim < 0 || s.row_bytes < 0 || s.cell_bytes < 0 || s.n_kv < 0 || s.n_pack < 0) {
        return "a negative extent";
    }
    if (s.n_tok > INT_MAX || s.n_kv > INT_MAX || s.cell_bytes > INT_MAX) {
        return "an extent past INT_MAX (int kernel arguments)";
    }
    if (s.n_pack > INT_MAX - 15) {
        return "n_pack > INT_MAX - 15 (steps of 16 own rows)";
    }
    if (s.head_dim != 256) {
        return "head_dim != 256 (Q and out rows of 256 f32, K and V rows of 256 values)";
    }
    if (s.n_head != 16 || s.n_head_kv != 2) {
        return "n_head != 16 or n_head_kv != 2 (a token is 16 heads x 256 f32, one block row per KV head)";
    }
    if (s.row_bytes != (s.q8 ? 272 : 512)) {
        return "K / V row bytes of a head != 272 (Q8_0) / 512 (F16)";
    }
    if (s.cell_bytes < s.n_head_kv*s.row_bytes) {
        return "K / V cell bytes < n_head_kv * row bytes";
    }
    if (s.cell_bytes % (s.q8 ? 4 : 16) != 0) {
        return "K / V cell bytes not a multiple of 4 (Q8_0) / 16 (F16)";
    }
    // the limits of form f on the extents (the checks above that come again there pass: same values)
    return qwen4_qsa_tok_f_extent_refusal(f, s.n_tok, s.n_kv, s.n_pack, s.q8);
}

// The bytes of workspace that form f needs beyond the own lists and their n_t / fault words, for a shape it takes; -1 when
// qwen4_qsa_tok_f_refusal refuses the shape (also an unknown form). Om, Form S and the body forms need none. The Y forms: the S buffer,
// 128 f32 per (token, KV head, step of 16 entries) = n_tok * n_head_kv * (n_pack / 16) * 512 bytes. gf4n: the f16 planes of K and V of
// the window, 2 KiB per cell with the cells rounded up to 16 = 32 KiB per 16 cells. The limits keep every product far inside int64.
static inline int64_t qwen4_qsa_tok_f_ws_bytes(const qwen4_qsa_tok_f_shape & s, int f) {
    if (qwen4_qsa_tok_f_refusal(s, f) != nullptr) {
        return -1;
    }
    switch (f) {
        case QWEN4_QSA_TOK_FORM_YP1:
        case QWEN4_QSA_TOK_FORM_YB2:
        case QWEN4_QSA_TOK_FORM_SW4:
            return s.n_tok*s.n_head_kv*(s.n_pack/16)*128*4;
        case QWEN4_QSA_TOK_FORM_GF:
            return (s.n_kv + 15)/16*32768;
        default:
            return 0;
    }
}
