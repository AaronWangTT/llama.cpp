// Standalone GPU fixture for the own-list builders of the per-token QSA attention (ggml-cuda/qwen4-qsa-tok.cu; no graph uses them yet),
// reached through ggml_backend_qwen4_qsa_tok_build_range and ggml_backend_qwen4_qsa_tok_refusal of the HIP backend. Every printed check
// counts in the exit code; no HIP device or no hook is a failure, not a skip. A request whose tensors cannot be allocated, a refusal
// where a launch is expected and an output of the wrong size are failures, never passes.
// The builders take the picks of a selector (top_k), the pool range {p0, nv} of each token, the pool table and the tail slots. A pick
// is valid when it is in [p0, p0 + nv), whatever its score; -1 and the other pools of the table are fill (the fill of the selectors:
// -1 of qwen4.qsa_indexer_topk, masked pools of ggml_top_k); any other id (past the table, below -1) no selector writes: it is not
// read and is a RANGE fault. A token must get min(nv, n_top) distinct valid picks, else its list has a fault
// (QWEN4_QSA_TOK_FAULT_*).
//   builder: v4 and BM against a host model of the list and of its fault bits on synthetic inputs (clean selector outputs - fill -1 and
//            pools of the table out of the range -, and messy ones: a pick twice, a valid pick replaced by fill, a pick outside the
//            table (n_pool and above, below -1, INT_MIN, INT_MAX), ranges past the table, members -1 or the n_kv sentinel, tail slots
//            out of order or -1, empty lists; kpool 1 to 4, n_top 1 to 1024, n_tail 0 to 32): the bytes of rows (the list, then -1),
//            n_t, fault, mask and kv_max; each fault bit is seen, RANGE also from a pick outside the table alone. The counters against
//            host counts. Twins: the host model with the tails in ascending k, and the host model that takes every pick of the table
//            (foreign pools too), must differ.
//   witness: fixed small inputs, one token per case, one check per case and builder: picks out of pool order, a picked pool without 4
//            live members, too few distinct picks, a pick before the range, the last pool of the range picked, a tail cell after a
//            sentinel, three live tails, a pick twice; fill of a masked pool and -1 (no fault), a pick of n_pool, of -2, of INT_MIN and
//            INT_MAX (RANGE, the list of the valid picks unchanged).
//   guards:  every limit of the builders (qwen4_qsa_tok_build_refusal) at the limit and past it, with and without the checks, on the
//            host (no tensors, no launch): the memory limits (the LDS arrays, the block size, the int sort key, the int arguments)
//            refuse also without the checks; builder ids other than 0 and 1. Through the launcher: a memory limit refuses a request
//            of no tokens (which launches nothing whatever the library does) with and without the checks, as do builder ids other
//            than -1, 0 and 1; a limit of a right list refuses with the outputs untouched and, without the checks, launches in bounds
//            and gives the list that drops what is past the limit (a twin that must differ from the right list). At each limit
//            both builders give the host model. The selector takes BM below 2048 pool cells and v4 from there. The test never asks
//            for a launch past a memory limit: run_build refuses such a request itself and counts it as a failure.
//   hook:    the checks of the hook before the launcher, with no tokens (nothing can be launched whatever the library does; the part
//            launches no kernel): a tensor without data, an output over the bytes of another parameter, and the same tensor passed as
//            two parameters are refused. A request with tokens that breaks the precondition of the launcher is never asked (run_build).
//   rank:    k-pool layouts from the retained (position, cell) pairs of sequences, the inputs made as llama-memory-hybrid-idx makes
//            them (pools of kpool consecutive ranks, tail slot k = rank r - k, then the n_kv sentinel), the picks of finite scores
//            (eligible pools only, by value, ties by ordinal) in a random raw order with fill: the list of each token must be what an
//            oracle gives from the pairs alone (the cells of the picked pools and of the tail, by position then cell). Retained {0, 3}
//            and {0, 2, 3}, a
//            middle delete, a jump onto a pool boundary, cells that do not rise, a window start c0 > 0, the owner's pools after those
//            of another sequence, and the same positions in two physical layouts (equal lists of positions).
//   nonfin:  fixed selector outputs: the builder keeps every valid pick whatever its score was, and has no score input. (a) 512
//            visible pools, n_top 512, the last one of a -NaN 0xffc00000 score: member 512; (c) picks of visible pools of +inf, -inf and
//            NaN scores (both signs, payloads) are members; (d) nv = 0, < n_top, = n_top, > n_top with p0 > 0; (e) poison (+inf, NaN)
//            on every invisible pool and invisible pools in the fill change nothing. Which pools a selector picks among non-finite
//            scores is the selector's matter, not checked here. List faults: the output of today's ordered-bit TOP_K for (a) (a
//            padding pool in place of the -NaN one), a wrong member (another sequence's pool in place of a valid pick), a pick twice,
//            a member that is the n_kv sentinel, tail slots out of order or -1, a range past the pool table.
//   set:     production-like layouts (a sequence's cells rising, with gaps, or in blocks out of order; the last T ranks are the tokens;
//            finite visible scores with ties and zeros, masked -inf; fill of masked pools or the -1 of indexer_topk): the cells of each
//            list are the cells that ggml_top_k_mask keeps (fill 0 + top_k_mask, as build_qsa_mask), in the oracle's order, no fault.
//   hip-qsa-tok BACKEND_DIR [--part builder|witness|guards|hook|rank|nonfin|set | --scan]   (one --part or --scan; else exit 2)
//   --scan: time per call of v4 and BM over pool counts and token counts (information; fails when a run is not taken or its time is not
//           finite and > 0). Each part prints its own check counts; the last line has the totals.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <numeric>
#include <random>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

// ggml_backend_qwen4_qsa_tok_build_range (HIP backend, test only): builder 0 = v4, 1 = BM, -1 = the selector's choice (written to
// builder_used); check false skips the limits of a right list, not the memory limits. Returns nullptr after the launch, else why
// nothing was launched.
typedef const char * (*qsa_tok_build_fn)(ggml_backend_t backend, int builder, bool check, int64_t n_kv,
        const ggml_tensor * top_k, const ggml_tensor * pool_range, const ggml_tensor * pool_idxs, const ggml_tensor * tail_idxs,
        ggml_tensor * rows, ggml_tensor * n_t, ggml_tensor * fault, ggml_tensor * mask, ggml_tensor * kv_max, ggml_tensor * counters,
        int n_rep, float * ms, int * builder_used);
// ggml_backend_qwen4_qsa_tok_refusal (HIP backend, test only): the refusal of the launcher for a shape, no tensors and no launch
typedef const char * (*qsa_tok_refusal_fn)(int builder, bool check, bool counters, int64_t n_tok, int64_t n_kv, int64_t n_pool,
        int64_t kpool, int64_t n_tail, int64_t n_top, int64_t n_pack);

static qsa_tok_build_fn   g_build   = nullptr;
static qsa_tok_refusal_fn g_refusal = nullptr;
static int g_fail = 0;
static int g_pass = 0;

static void check(bool ok, const char * fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    char buf[1024];
    vsnprintf(buf, sizeof(buf), fmt, ap);
    va_end(ap);
    printf("%s %s\n", ok ? "PASS" : "FAIL", buf);
    (ok ? g_pass : g_fail)++;
}

static constexpr int BLD_V4 = 0;
static constexpr int BLD_BM = 1;
static const char * bld_name(int b) { return b == BLD_V4 ? "v4" : b == BLD_BM ? "BM" : "auto"; }

// the fault bits of qwen4-qsa-tok.cuh
static constexpr int F_RANGE  = 1;
static constexpr int F_SHORT  = 2;
static constexpr int F_DUP    = 4;
static constexpr int F_MEMBER = 8;
static constexpr int F_TAIL   = 16;
static constexpr int F_PACK   = 32;
static constexpr int F_EMPTY  = 64;
static constexpr int N_CNT    = 4; // dup, overlap, nonrise, fault

struct synth {
    int n_tok = 0, n_kv = 0, n_pool = 0, n_top = 0, kpool = 0, n_tail = 0;
    std::vector<int32_t> top_k, range, pool, tail; // range: {p0, nv} per token
};

// Twins of the host model: asc_tails puts the tails in ascending k, all_live takes every pick of the table (also the pools out of the
// token's range); max_* model a launch past a limit of a right list: only the first members of a pool, tail slots or pick slots.
struct model {
    bool asc_tails   = false;
    bool all_live    = false;
    int  max_members = INT_MAX;
    int  max_tails   = INT_MAX;
    int  max_picks   = INT_MAX;
};

struct hl {
    std::vector<int32_t> c; // the list
    int n_pr  = 0;          // its pool part
    int fault = 0;
};

// the list of token t: the distinct valid picks (in [p0, p0 + nv)) with the pool ids ascending, their members k = 0..kpool-1 that are
// cells in [0, n_kv), then the tail slots k = n_tail-1..0 that are cells in [0, n_kv); and its fault bits (RANGE also for a pick that
// is neither -1 nor a pool of the table)
static hl host_list(const synth & s, int t, int64_t n_pack, const model & m = model()) {
    hl h;
    const int32_t p0 = s.range[2*t + 0], nv = s.range[2*t + 1];
    const int64_t pe = (int64_t) p0 + nv;
    const int64_t lo = std::max<int64_t>(p0, 0), hi = std::min<int64_t>(pe, s.n_pool);
    if (p0 < 0 || nv < 0 || pe > s.n_pool) {
        h.fault |= F_RANGE;
    }
    std::vector<int32_t> picks;
    for (int i = 0; i < std::min(s.n_top, m.max_picks); ++i) {
        const int32_t p = s.top_k[(size_t) t*s.n_top + i];
        if (m.all_live ? (p >= 0 && p < s.n_pool) : (p >= lo && p < hi)) {
            picks.push_back(p);
        }
        if (p < -1 || p >= s.n_pool) {
            h.fault |= F_RANGE;
        }
    }
    const size_t n_val = picks.size();
    std::sort(picks.begin(), picks.end());
    picks.erase(std::unique(picks.begin(), picks.end()), picks.end());
    if (picks.size() != n_val) {
        h.fault |= F_DUP;
    }
    if ((int64_t) picks.size() < std::min<int64_t>(std::max(nv, 0), s.n_top)) {
        h.fault |= F_SHORT;
    }
    const int km = std::min(s.kpool, m.max_members);
    for (int32_t p : picks) {
        for (int k = 0; k < km; ++k) {
            const int32_t x = s.pool[(size_t) p*s.kpool + k];
            if (x >= 0 && x < s.n_kv) {
                h.c.push_back(x);
            } else {
                h.fault |= F_MEMBER;
            }
        }
    }
    h.n_pr = (int) h.c.size();
    const int n_tl = std::min(s.n_tail, m.max_tails);
    int n_live = 0, n_sent = 0;
    bool after_gap = false, gap = false;
    for (int k = 0; k < n_tl; ++k) {
        const int32_t x = s.tail[(size_t) t*s.n_tail + k];
        const bool live = x >= 0 && x < s.n_kv;
        after_gap = after_gap || (live && gap);
        gap = gap || !live;
        n_live += live;
        n_sent += x == s.n_kv;
    }
    if (n_live + n_sent != n_tl || after_gap) {
        h.fault |= F_TAIL;
    }
    for (int e = 0; e < n_tl; ++e) {
        const int k = m.asc_tails ? e : n_tl - 1 - e;
        const int32_t x = s.tail[(size_t) t*s.n_tail + k];
        if (x >= 0 && x < s.n_kv) {
            h.c.push_back(x);
        }
    }
    if ((int64_t) h.c.size() > n_pack) {
        h.fault |= F_PACK;
    }
    if (h.c.empty()) {
        h.fault |= F_EMPTY;
    }
    return h;
}

// tokens whose host lists (or faults) differ between two models
static int tokens_differ(const synth & s, int64_t n_pack, const model & a, const model & b) {
    int n = 0;
    for (int t = 0; t < s.n_tok; ++t) {
        const hl ha = host_list(s, t, n_pack, a), hb = host_list(s, t, n_pack, b);
        n += ha.c != hb.c || ha.fault != hb.fault;
    }
    return n;
}

// n distinct values of [lo, lo + n_range) in a random order
static std::vector<int32_t> distinct_of(std::mt19937_64 & g, int lo, int n_range, int n) {
    std::vector<int32_t> v;
    if (n >= n_range/4) {
        v.resize(n_range);
        std::iota(v.begin(), v.end(), lo);
        for (int i = 0; i < n; ++i) {
            std::swap(v[i], v[i + (int) (g() % (uint64_t) (n_range - i))]);
        }
        v.resize(n);
        return v;
    }
    std::vector<int32_t> u;
    while ((int) u.size() < n) {
        u.push_back(lo + (int32_t) (g() % (uint64_t) n_range));
        if ((int) u.size() == n) {
            std::sort(u.begin(), u.end());
            u.erase(std::unique(u.begin(), u.end()), u.end());
        }
    }
    std::shuffle(u.begin(), u.end(), g);
    return u;
}

// Synthetic inputs. Pools of kpool cells (consecutive, or random cells, some of them in two pools, when messy_cells); per token a pool
// range {p0, nv} and n_top pick slots. A clean token holds min(nv, n_top) distinct picks of its range in a random order, the other
// slots legal fill (-1, pools of the table out of the range), and tail slots of live cells then the n_kv sentinel, never an empty
// list. mode 1: members -1, the n_kv sentinel or past n_kv now and then, and half of the tokens messy: a pick twice, a valid pick
// replaced by fill, a pick outside the table (n_pool and above, below -1, INT_MIN, INT_MAX), a range past the table or negative, a
// tail slot -1 or a cell after a sentinel, an empty list.
// pick_hi > 0: half of the ranges end at the last pool (the high words of the bitmap of BM).
static synth make_synth(std::mt19937_64 & g, int n_tok, int n_pool, int n_top, int kpool, int n_tail, int mode, int pick_hi = -1,
        bool messy_cells = false) {
    synth s;
    s.n_tok = n_tok; s.n_pool = n_pool; s.n_top = n_top; s.kpool = kpool; s.n_tail = n_tail;
    s.n_kv = (int) std::min<int64_t>((int64_t) n_pool*kpool + n_tail + 7, INT32_MAX - 8);
    s.pool.resize((size_t) n_pool*kpool);
    for (int p = 0; p < n_pool; ++p) {
        for (int k = 0; k < kpool; ++k) {
            int32_t x = messy_cells ? (int32_t) (g() % (uint64_t) s.n_kv) : p*kpool + k;
            if (mode == 1) {
                const uint64_t r = g() % 400;
                x = r == 0 ? -1 : r == 1 ? s.n_kv : r == 2 ? s.n_kv + 5 : x;
            }
            s.pool[(size_t) p*kpool + k] = x;
        }
    }
    s.top_k.resize((size_t) n_tok*n_top);
    s.range.resize((size_t) n_tok*2);
    s.tail.resize((size_t) n_tok*n_tail);
    for (int t = 0; t < n_tok; ++t) {
        int nv;
        switch (g() % 6) {
            case 0:  nv = 0; break;
            case 1:  nv = 1 + (int) (g() % (uint64_t) std::max(1, n_top/2)); break;
            case 2:  nv = n_top; break;
            case 3:  nv = n_top + 1 + (int) (g() % (uint64_t) std::max(1, n_top)); break;
            default: nv = (int) (g() % (uint64_t) (n_pool + 1)); break;
        }
        nv = std::min(nv, n_pool);
        if (nv == 0 && n_tail == 0) {
            nv = std::min(1, n_pool);
        }
        const int p0 = pick_hi > 0 && g() % 2 ? n_pool - nv : (int) (g() % (uint64_t) (n_pool - nv + 1));
        s.range[2*t + 0] = p0;
        s.range[2*t + 1] = nv;
        std::vector<int32_t> slots = distinct_of(g, p0, nv, std::min(nv, n_top));
        while ((int) slots.size() < n_top) {
            const uint64_t r = g() % 3;
            if (r == 0 || nv == n_pool) {
                slots.push_back(-1); // a range of the whole table leaves no pool of the table out of it
            } else {
                const int32_t q = (int32_t) (g() % (uint64_t) (n_pool - nv));
                slots.push_back(q < p0 ? q : q + nv);
            }
        }
        std::shuffle(slots.begin(), slots.end(), g);
        std::copy(slots.begin(), slots.end(), s.top_k.begin() + (size_t) t*n_top);
        int m = (int) (g() % (uint64_t) (n_tail + 1));
        if (nv == 0 && m == 0) {
            m = 1;
        }
        for (int k = 0; k < n_tail; ++k) {
            const int32_t c = messy_cells ? (int32_t) (g() % (uint64_t) s.n_kv) : (int32_t) std::min<int64_t>((int64_t) n_pool*kpool + k, s.n_kv - 1);
            s.tail[(size_t) t*n_tail + k] = k < m ? c : s.n_kv;
        }
        if (mode == 1 && g() % 2) {
            int32_t * tk = s.top_k.data() + (size_t) t*n_top;
            int32_t * tl = s.tail.data() + (size_t) t*n_tail;
            for (int c = 0, n_c = 1 + (int) (g() % 3); c < n_c; ++c) {
                const int a = (int) (g() % (uint64_t) n_top), b = (int) (g() % (uint64_t) n_top);
                switch (g() % 8) {
                    case 0: tk[a] = tk[b]; break;                                        // a pick twice (when tk[b] is valid)
                    case 1: tk[a] = -1; break;                                           // a valid pick replaced by fill
                    case 7: {                                                            // an id outside the table
                        const int32_t out[] = { n_pool + (int32_t) (g() % 7), -2 - (int32_t) (g() % 5), INT_MIN, INT_MAX };
                        tk[a] = out[g() % 4];
                    } break;
                    case 2: s.range[2*t + 1] = nv + 1 + (int) (g() % 3); break;          // a longer range, maybe past the table
                    case 3: s.range[2*t + (g() % 2)] = -1 - (int) (g() % 2); break;      // a negative p0 or nv
                    case 4: if (n_tail > 0) { tl[g() % (uint64_t) n_tail] = -1; } break; // a tail slot -1
                    case 5: if (n_tail > 1) { tl[n_tail - 1] = std::min<int32_t>(s.n_kv - 1, n_pool*kpool); } break; // a cell after a sentinel
                    case 6: s.range[2*t + 1] = 0; for (int k = 0; k < n_tail; ++k) { tl[k] = s.n_kv; } break;      // no pool, no tail
                }
            }
        }
    }
    return s;
}

struct built {
    int  n_tok = 0;
    const char * gated = nullptr; // not asked (run_build): why
    bool alloc = false;          // the tensors were allocated
    bool asked = false;          // the builder was asked (the hook was called)
    const char * why = nullptr;  // the answer of the hook: nullptr = taken (launched, or nothing to launch for 0 tokens)
    int used = -1;
    int64_t n_pack = 0;
    std::vector<int32_t>  rows;
    std::vector<int32_t>  n_t;
    std::vector<int32_t>  fault;
    std::vector<uint16_t> mask;
    std::vector<int32_t>  kv_max;
    std::vector<int32_t>  cnt;
    float ms = 0.0f;
};

static bool taken(const built & r) {
    return r.alloc && r.asked && r.why == nullptr;
}

// refused for the reason that has the text part
static bool refused(const built & r, const char * part) {
    return r.alloc && r.asked && r.why != nullptr && std::strstr(r.why, part) != nullptr;
}

static const char * answer(const built & r) {
    return r.gated ? r.gated : !r.alloc ? "allocation failed" : !r.asked ? "not asked" : r.why ? r.why :
           r.n_tok == 0 ? "taken (no tokens: nothing launched)" : "launched";
}

static const uint8_t FILL = 0x5A;

// The memory limits of the builders as the test knows them (qwen4_qsa_tok_build_refusal): past them a launch would write past the
// LDS bitmap of BM, need more than 1024 threads, overflow the int sort key of v4, take an int argument wrong or load a misaligned int4.
// run_build never asks for such a launch with tokens, so even a library with a broken guard launches nothing out of bounds; these
// refusals are asked with no tokens. b -1 (the selector) must be in the limits of both builders.
static bool past_memory_limit(int b, int64_t n_kv, int64_t n_pool, int64_t n_top, int64_t n_pack, size_t pool_off) {
    const bool v4 = b == 0 || b == -1;
    const bool bm = b == 1 || b == -1;
    return (!v4 && !bm) || (v4 && (n_top > 1024 || n_pool >= (int64_t(1) << 21))) || (bm && n_pool > 262144) ||
           n_kv > INT_MAX || n_pack > INT_MAX - 255 || pool_off % 16 != 0;
}

struct req {
    int     b        = -1;     // builder (-1: the selector)
    bool    check    = true;   // the limits of a right list
    int64_t n_pack   = 0;
    bool    extras   = true;   // mask, kv_max, counters
    int     n_rep    = 0;
    int64_t n_kv     = -1;     // >= 0: this n_kv in place of the synth's
    size_t  pool_off = 0;      // pool_idxs at this byte offset in its buffer
    int     null_data = 0;     // 1: the mask, 2: the counters tensor without data (no tokens only)
    int     alias    = 0;      // 1: counters a view over the pool table, 2: the pool table passed as counters too (no tokens only)
};

// runs the builder of q on s; the outputs are filled with FILL first (the counters with 0), so a refusal can be seen to leave them
// untouched. A request with tokens past a memory limit, or that breaks the precondition of the launcher (a tensor without data, an
// output that shares bytes with another parameter), is never asked: a library without the guard would launch it.
static built run_build(ggml_backend_t be, const synth & s, const req & q) {
    built res;
    res.n_pack = q.n_pack;
    res.n_tok  = s.n_tok;
    if (s.n_tok > 0 && past_memory_limit(q.b, q.n_kv >= 0 ? q.n_kv : s.n_kv, s.n_pool, s.n_top, q.n_pack, q.pool_off)) {
        res.gated = "not asked (past a memory limit with tokens)"; // alloc false: never a pass
        return res;
    }
    if (s.n_tok > 0 && (q.null_data != 0 || q.alias != 0)) {
        res.gated = "not asked (a tensor without data or shared output bytes with tokens)";
        return res;
    }
    ggml_init_params ip = { ggml_tensor_overhead()*16, nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    const int64_t n_pool = std::max(s.n_pool, 1);
    // top_k and rows in one base tensor, one after the other
    const int64_t n_tk = (int64_t) s.n_top*s.n_tok, n_rows = q.n_pack*s.n_tok;
    const int64_t rows_at = n_tk;
    ggml_tensor * tkb  = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, rows_at + n_rows + 1);
    ggml_tensor * tk   = ggml_view_2d(ctx, tkb, s.n_top, s.n_tok, (size_t) s.n_top*4, 0);
    ggml_tensor * pr   = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 2, s.n_tok);
    ggml_tensor * plb  = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, s.kpool*n_pool + 4);
    ggml_tensor * tl   = s.n_tail > 0 ? ggml_new_tensor_2d(ctx, GGML_TYPE_I32, s.n_tail, s.n_tok) : nullptr;
    ggml_tensor * rows = ggml_view_2d(ctx, tkb, q.n_pack, s.n_tok, (size_t) q.n_pack*4, (size_t) rows_at*4);
    // n_t and kv_max in one base tensor, one after the other
    ggml_tensor * ntb  = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 2*(int64_t) s.n_tok + 1);
    ggml_tensor * nt   = ggml_view_1d(ctx, ntb, s.n_tok, 0);
    ggml_tensor * ft   = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, s.n_tok);
    ggml_tensor * mk   = q.extras ? ggml_new_tensor_2d(ctx, GGML_TYPE_F16, q.n_pack, s.n_tok) : nullptr;
    ggml_tensor * kvm  = q.extras ? ggml_view_1d(ctx, ntb, s.n_tok, (size_t) s.n_tok*4) : nullptr;
    ggml_tensor * pl   = ggml_view_2d(ctx, plb, s.kpool, n_pool, (size_t) s.kpool*4, q.pool_off);
    // alias 1: counters over the first bytes of the pool table; alias 2: the pool view itself (needs kpool N_CNT and one pool)
    ggml_tensor * cnt  = !q.extras ? nullptr : q.alias == 1 ? ggml_view_1d(ctx, plb, N_CNT, 0) : q.alias == 2 ? pl :
                         ggml_new_tensor_1d(ctx, GGML_TYPE_I32, N_CNT);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
    if (!buf) {
        ggml_free(ctx);
        return res;
    }
    res.alloc = true;
    ggml_backend_tensor_set(tk, s.top_k.data(), 0, ggml_nbytes(tk));
    ggml_backend_tensor_set(pr, s.range.data(), 0, ggml_nbytes(pr));
    if (s.n_pool > 0) {
        ggml_backend_tensor_set(pl, s.pool.data(), 0, ggml_nbytes(pl));
    }
    if (tl) {
        ggml_backend_tensor_set(tl, s.tail.data(), 0, ggml_nbytes(tl));
    }
    for (ggml_tensor * t : { rows, nt, ft, mk, kvm }) {
        if (t) {
            ggml_backend_tensor_memset(t, FILL, 0, ggml_nbytes(t));
        }
    }
    if (cnt) {
        ggml_backend_tensor_memset(cnt, 0, 0, ggml_nbytes(cnt));
    }
    ggml_tensor * nd = q.null_data == 1 ? mk : q.null_data == 2 ? cnt : nullptr;
    void * nd_data = nd ? nd->data : nullptr;
    if (nd) {
        nd->data = nullptr;
    }
    res.asked = true;
    res.why = g_build(be, q.b, q.check, q.n_kv >= 0 ? q.n_kv : s.n_kv, tk, pr, s.n_pool > 0 ? pl : nullptr, tl, rows, nt, ft, mk, kvm, cnt,
                      q.n_rep, q.n_rep > 0 ? &res.ms : nullptr, &res.used);
    ggml_backend_synchronize(be);
    if (nd) {
        nd->data = nd_data;
    }
    res.rows.resize((size_t) s.n_tok*q.n_pack);
    res.n_t.resize(s.n_tok);
    res.fault.resize(s.n_tok);
    ggml_backend_tensor_get(rows, res.rows.data(), 0, ggml_nbytes(rows));
    ggml_backend_tensor_get(nt, res.n_t.data(), 0, ggml_nbytes(nt));
    ggml_backend_tensor_get(ft, res.fault.data(), 0, ggml_nbytes(ft));
    if (q.extras) {
        res.mask.resize((size_t) s.n_tok*q.n_pack);
        res.kv_max.resize(s.n_tok);
        res.cnt.resize(N_CNT);
        ggml_backend_tensor_get(mk, res.mask.data(), 0, ggml_nbytes(mk));
        ggml_backend_tensor_get(kvm, res.kv_max.data(), 0, ggml_nbytes(kvm));
        ggml_backend_tensor_get(cnt, res.cnt.data(), 0, ggml_nbytes(cnt));
    }
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return res;
}

static built run_build(ggml_backend_t be, const synth & s, int b, bool check, int64_t n_pack) {
    req q;
    q.b = b;
    q.check = check;
    q.n_pack = n_pack;
    return run_build(be, s, q);
}

static int64_t pack_of(const synth & s) {
    return (((int64_t) s.kpool*s.n_top + s.n_tail + 255)/256)*256;
}

// the outputs of a launch have the sizes of the request
static bool sized(const synth & s, const built & r) {
    const size_t n = (size_t) s.n_tok*r.n_pack;
    return taken(r) && r.rows.size() == n && r.n_t.size() == (size_t) s.n_tok && r.fault.size() == (size_t) s.n_tok &&
           (r.mask.empty() || (r.mask.size() == n && r.kv_max.size() == (size_t) s.n_tok && r.cnt.size() == (size_t) N_CNT));
}

// the list a launch wrote for token t (the first min(n_t, n_pack) rows)
static std::vector<int32_t> list_of(const built & r, int t) {
    const int64_t n = std::max<int64_t>(0, std::min<int64_t>(r.n_t[t], r.n_pack));
    return std::vector<int32_t>(r.rows.begin() + (size_t) t*r.n_pack, r.rows.begin() + (size_t) t*r.n_pack + n);
}

// the outputs of token t equal the host model (rows with the -1 after the list, n_t, fault, mask, kv_max when there); r must be sized
static bool token_ok(const synth & s, const built & r, int t, const model & m = model()) {
    const hl h = host_list(s, t, r.n_pack, m);
    const int64_t n_w = std::min<int64_t>((int64_t) h.c.size(), r.n_pack);
    bool ok = r.n_t[t] == (int32_t) h.c.size() && r.fault[t] == h.fault;
    for (int64_t j = 0; j < r.n_pack && ok; ++j) {
        ok = r.rows[(size_t) t*r.n_pack + j] == (j < n_w ? h.c[j] : -1);
    }
    for (int64_t j = 0; j < r.n_pack && ok && !r.mask.empty(); ++j) {
        ok = r.mask[(size_t) t*r.n_pack + j] == (j < n_w ? 0x0000 : 0xFC00);
    }
    if (ok && !r.kv_max.empty()) {
        ok = r.kv_max[t] == (int32_t) ((n_w + 255)/256*256);
    }
    return ok;
}

// tokens whose outputs differ from the host model (token_ok); -1 when nothing was launched or the outputs have other sizes
static int wrong_tokens(const synth & s, const built & r, const model & m = model()) {
    if (!sized(s, r)) {
        return -1;
    }
    int bad = 0;
    for (int t = 0; t < s.n_tok; ++t) {
        bad += !token_ok(s, r, t, m);
    }
    return bad;
}

// a refusal left every output as it was filled; the outputs must have the sizes of the request and hold at least one byte
static bool untouched(const synth & s, const built & r) {
    const size_t n = (size_t) s.n_tok*r.n_pack;
    if (!r.alloc || !r.asked || r.why == nullptr || n == 0 || r.rows.size() != n || r.n_t.size() != (size_t) s.n_tok ||
        r.fault.size() != (size_t) s.n_tok || r.mask.size() != n || r.kv_max.size() != (size_t) s.n_tok || r.cnt.size() != (size_t) N_CNT) {
        return false;
    }
    const auto all_fill = [](const void * p, size_t nb) {
        const uint8_t * b = (const uint8_t *) p;
        return std::all_of(b, b + nb, [](uint8_t x) { return x == FILL; });
    };
    bool ok = all_fill(r.rows.data(), r.rows.size()*4) && all_fill(r.n_t.data(), r.n_t.size()*4) && all_fill(r.fault.data(), r.fault.size()*4);
    ok = ok && all_fill(r.mask.data(), r.mask.size()*2) && all_fill(r.kv_max.data(), r.kv_max.size()*4);
    return ok && std::all_of(r.cnt.begin(), r.cnt.end(), [](int32_t x) { return x == 0; });
}

// the counters of the host lists: dup, overlap, nonrise, tokens with a fault
static std::vector<int64_t> host_counts(const synth & s, int64_t n_pack) {
    std::vector<int64_t> c(N_CNT, 0);
    for (int t = 0; t < s.n_tok; ++t) {
        const hl h = host_list(s, t, n_pack);
        const int n_w = (int) std::min<int64_t>((int64_t) h.c.size(), n_pack);
        for (int j = 0; j < n_w; ++j) {
            const bool pool_part = j < h.n_pr;
            const int lo = pool_part ? 0 : h.n_pr;
            c[0] += std::find(h.c.begin() + lo, h.c.begin() + j, h.c[j]) != h.c.begin() + j;
            c[1] += !pool_part && std::find(h.c.begin(), h.c.begin() + h.n_pr, h.c[j]) != h.c.begin() + h.n_pr;
            c[2] += j > 0 && h.c[j] <= h.c[j - 1];
        }
        c[3] += h.fault != 0;
    }
    return c;
}

static void part_builder(ggml_backend_t be) {
    std::mt19937_64 g(20261211);
    std::map<int, int> seen; // fault bit -> tokens of the messy inputs (host model)
    int seen_pick_out = 0;   // of them, RANGE with the range in the table: a pick outside the table alone
    for (int b : { BLD_V4, BLD_BM }) {
        int n_case = 0, n_bad = 0, n_tok = 0, n_clean_fault = 0;
        for (int kp = 1; kp <= 4; ++kp) {
            for (int mode = 0; mode < 2; ++mode) {
                for (int ntop : { 1, 7, 32, 33, 512, 1000, 1024 }) {
                    for (int ntail : { 0, 1, 3, 31, 32 }) {
                        const synth s = make_synth(g, 8, 3000, ntop, kp, ntail, mode);
                        const int64_t n_pack = pack_of(s);
                        const built r = run_build(be, s, b, true, n_pack);
                        const int bad = wrong_tokens(s, r);
                        ++n_case;
                        n_tok += s.n_tok;
                        for (int t = 0; t < s.n_tok; ++t) {
                            const int f = host_list(s, t, n_pack).fault;
                            n_clean_fault += mode == 0 && f != 0;
                            for (int bit = 1; bit <= F_EMPTY; bit <<= 1) {
                                seen[bit] += b == BLD_V4 && mode == 1 && (f & bit) != 0;
                            }
                            const int64_t p0 = s.range[2*t + 0], nv = s.range[2*t + 1];
                            seen_pick_out += b == BLD_V4 && mode == 1 && (f & F_RANGE) != 0 && p0 >= 0 && nv >= 0 && p0 + nv <= s.n_pool;
                        }
                        if (bad != 0) {
                            ++n_bad;
                            printf("  %s kpool %d mode %d n_top %d n_tail %d: %d of %d tokens wrong (%s)\n", bld_name(b), kp, mode, ntop, ntail, bad,
                                   s.n_tok, answer(r));
                        }
                    }
                }
            }
        }
        check(n_bad == 0 && n_clean_fault == 0, "builder %s: rows, n_t, fault, mask, kv_max == host model in %d of %d cases (%d tokens); "
              "clean selector outputs with a fault: %d", bld_name(b), n_case - n_bad, n_case, n_tok, n_clean_fault);

        // counters: lists with cells twice, tail cells in a pool, cells that do not rise, faults; and on clean synthetic lists
        for (const bool messy : { false, true }) {
            const synth s = make_synth(g, 32, 1500, 512, 4, 3, messy ? 1 : 0, -1, messy);
            const built r = run_build(be, s, b, true, pack_of(s));
            const std::vector<int64_t> hc = host_counts(s, pack_of(s));
            const bool ok = wrong_tokens(s, r) == 0 && r.cnt[0] == hc[0] && r.cnt[1] == hc[1] && r.cnt[2] == hc[2] && r.cnt[3] == hc[3] &&
                (messy ? hc[0] > 0 && hc[1] > 0 && hc[2] > 0 && hc[3] > 0 : hc[3] == 0);
            check(ok, "builder %s counters %s lists: dup %d overlap %d nonrise %d fault %d, host %lld %lld %lld %lld", bld_name(b), messy ? "messy" : "clean",
                  r.cnt.empty() ? -1 : r.cnt[0], r.cnt.empty() ? -1 : r.cnt[1], r.cnt.empty() ? -1 : r.cnt[2], r.cnt.empty() ? -1 : r.cnt[3],
                  (long long) hc[0], (long long) hc[1], (long long) hc[2], (long long) hc[3]);
        }

        // twins: the comparison sees the tail order and the range of the picks
        const synth s = make_synth(g, 32, 3000, 512, 4, 3, 0);
        const built r = run_build(be, s, b, true, pack_of(s));
        model asc, all_live;
        asc.asc_tails = true;
        all_live.all_live = true;
        const int n_asc  = tokens_differ(s, pack_of(s), model(), asc);
        const int n_dead = tokens_differ(s, pack_of(s), model(), all_live);
        const int w_asc  = wrong_tokens(s, r, asc);
        const int w_dead = wrong_tokens(s, r, all_live);
        check(wrong_tokens(s, r) == 0 && w_asc == n_asc && n_asc > 0 && w_dead == n_dead && n_dead > 0,
              "builder %s twins: host model with ascending tails differs on %d of %d tokens (expected %d), taking the picks out of the range on %d (expected %d)",
              bld_name(b), w_asc, s.n_tok, n_asc, w_dead, n_dead);
    }
    check(seen[F_RANGE] > 0 && seen_pick_out > 0 && seen[F_SHORT] > 0 && seen[F_DUP] > 0 && seen[F_MEMBER] > 0 && seen[F_TAIL] > 0 &&
          seen[F_EMPTY] > 0,
          "builder fault bits seen in the messy inputs (tokens): range %d (%d of them by a pick outside the table alone) short %d dup %d "
          "member %d tail %d empty %d (pack: guards part)",
          seen[F_RANGE], seen_pick_out, seen[F_SHORT], seen[F_DUP], seen[F_MEMBER], seen[F_TAIL], seen[F_EMPTY]);
}

// Fixed small inputs, one token per case, one check per case and builder. Each case has one property that a wrong builder can get
// wrong. No output of a case depends on the order of the threads or on LDS that no thread wrote, also with a changed builder, so the
// result of a changed builder on each case can be known before a run.
static void part_witness(ggml_backend_t be) {
    struct wcase {
        const char * name;
        int32_t p0, nv;
        int32_t pick[4];
        int32_t tail[3];
        int     fault; // of the host model
    };
    // 8 pools of 4 cells (pool p: cells 4p .. 4p+3; pool 6 has a member -1), 4 pick slots, 3 tail slots, n_kv 64 (the sentinel)
    const wcase cases[] = {
        { "order",   0, 8, { 5, 2, 4, 0 },   { 48, 64, 64 }, 0 },                          // picks not in pool order
        { "member",  0, 8, { 1, 3, 5, 6 },   { 49, 64, 64 }, F_MEMBER },                   // a picked pool without 4 live members
        { "short",   0, 8, { 2, 3, -1, -1 }, { 50, 64, 64 }, F_SHORT },                    // fewer distinct picks than min(nv, n_top)
        { "foreign", 2, 3, { 3, 0, -1, -1 }, { 51, 64, 64 }, F_SHORT },                    // a pick before the range
        { "last",    0, 4, { 0, 1, 2, 3 },   { 52, 64, 64 }, 0 },                          // the last pool of the range picked
        { "tailgap", 0, 8, { 0, 1, 2, 3 },   { 64, 53, 64 }, F_TAIL },                     // a tail cell after a sentinel
        { "tailord", 0, 8, { 0, 1, 2, 3 },   { 54, 55, 56 }, 0 },                          // three live tails: k = 2, 1, 0
        { "dup",     0, 8, { 6, 6, -1, -1 }, { 57, 64, 64 }, F_DUP | F_SHORT | F_MEMBER }, // a pick twice
        { "fill",    2, 2, { 7, 2, -1, 3 },  { 58, 64, 64 }, 0 },                          // fill: a masked pool of the table and -1
        { "npool",   0, 3, { 2, 8, 0, 1 },   { 59, 64, 64 }, F_RANGE },                    // a pick of n_pool (no selector writes it)
        { "neg2",    0, 3, { 1, -2, 2, 0 },  { 60, 64, 64 }, F_RANGE },                    // a pick of -2
        { "intext",  2, 2, { INT_MIN, 3, INT_MAX, 2 }, { 61, 64, 64 }, F_RANGE },          // picks of INT_MIN and INT_MAX
    };
    synth s;
    s.n_tok = (int) (sizeof(cases)/sizeof(cases[0]));
    s.n_kv = 64; s.n_pool = 8; s.n_top = 4; s.kpool = 4; s.n_tail = 3;
    for (int p = 0; p < s.n_pool; ++p) {
        for (int k = 0; k < s.kpool; ++k) {
            s.pool.push_back(p == 6 && k == 2 ? -1 : 4*p + k);
        }
    }
    for (const wcase & c : cases) {
        s.range.push_back(c.p0);
        s.range.push_back(c.nv);
        s.top_k.insert(s.top_k.end(), c.pick, c.pick + 4);
        s.tail.insert(s.tail.end(), c.tail, c.tail + 3);
    }
    const int64_t n_pack = 32;
    int n_as_meant = 0;
    for (int t = 0; t < s.n_tok; ++t) {
        n_as_meant += host_list(s, t, n_pack).fault == cases[t].fault;
    }
    check(n_as_meant == s.n_tok, "witness inputs: the host model gives the fault bits of %d of %d cases as meant", n_as_meant, s.n_tok);
    for (int b : { BLD_V4, BLD_BM }) {
        const built r = run_build(be, s, b, true, n_pack);
        for (int t = 0; t < s.n_tok; ++t) {
            const hl h = host_list(s, t, n_pack);
            const bool ok = sized(s, r) && token_ok(s, r, t);
            check(ok, "witness %s %s: rows, n_t, fault, mask, kv_max == host model (n_t %d fault %d, host %d %d; %s)", bld_name(b), cases[t].name,
                  sized(s, r) ? r.n_t[t] : -1, sized(s, r) ? r.fault[t] : -1, (int) h.c.size(), h.fault, answer(r));
        }
    }
}

// token t of s gets the longest list: n_top distinct picks (n_top <= n_pool) of pools with kpool live members, n_tail live tails
static void make_full(synth & s, int t) {
    s.range[2*t + 0] = 0;
    s.range[2*t + 1] = s.n_top;
    for (int i = 0; i < s.n_top; ++i) {
        const int p = i;
        s.top_k[(size_t) t*s.n_top + i] = p;
        for (int k = 0; k < s.kpool; ++k) {
            s.pool[(size_t) p*s.kpool + k] = p*s.kpool + k;
        }
    }
    for (int e = 0; e < s.n_tail; ++e) {
        s.tail[(size_t) t*s.n_tail + e] = s.n_pool*s.kpool + e;
    }
}

// one limit of the builders: the shape at the limit and just past it (n_tok, n_kv, n_pool, kpool, n_tail, n_top, n_pack)
struct limit_case {
    const char * name;
    int          b_at, b_past;
    bool         memory;     // a memory limit: refused also without the checks
    bool         counters;
    const char * at_checked; // the answer at the limit with the checks on (nullptr: taken; else a part of the right-list reason)
    const char * reason;     // a part of the refusal text past the limit
    int64_t      at[7];
    int64_t      past[7];
};

static const char * refusal(int b, bool check, bool counters, const int64_t * x) {
    return g_refusal(b, check, counters, x[0], x[1], x[2], x[3], x[4], x[5], x[6]);
}

static void part_guards(ggml_backend_t be) {
    std::mt19937_64 g(12345);
    const int64_t IM = INT_MAX;

    // 1. every limit on the host, no tensors and no launch
    std::vector<limit_case> cases;
    for (int b : { BLD_V4, BLD_BM }) {
        const char * neg = "a negative extent";
        const char * big = "past INT_MAX";
        cases.push_back({ "builder id",   b, 2, true, true, nullptr, "unknown builder", { 8, 100000, 1000, 4, 3, 512, 2304 }, { 8, 100000, 1000, 4, 3, 512, 2304 } });
        cases.push_back({ "n_tok < 0",    b, b, true, true, nullptr, neg, { 0, 100000, 1000, 4, 3, 512, 2304 }, { -1, 100000, 1000, 4, 3, 512, 2304 } });
        cases.push_back({ "n_kv < 0",     b, b, true, true, "n_kv < 1", neg, { 8, 0, 1000, 4, 3, 512, 2304 }, { 8, -1, 1000, 4, 3, 512, 2304 } });
        cases.push_back({ "n_pool < 0",   b, b, true, true, nullptr, neg, { 8, 100000, 0, 4, 3, 512, 2304 }, { 8, 100000, -1, 4, 3, 512, 2304 } });
        cases.push_back({ "kpool < 0",    b, b, true, true, "kpool out of [1, 4]", neg, { 8, 100000, 1000, 0, 3, 512, 2304 }, { 8, 100000, 1000, -1, 3, 512, 2304 } });
        cases.push_back({ "n_tail < 0",   b, b, true, true, nullptr, neg, { 8, 100000, 1000, 4, 0, 512, 2304 }, { 8, 100000, 1000, 4, -1, 512, 2304 } });
        cases.push_back({ "n_top < 0",    b, b, true, true, "n_top < 1", neg, { 8, 100000, 1000, 4, 3, 0, 2304 }, { 8, 100000, 1000, 4, 3, -1, 2304 } });
        cases.push_back({ "n_pack < 0",   b, b, true, true, "list capacity", neg, { 8, 100000, 1000, 4, 3, 512, 0 }, { 8, 100000, 1000, 4, 3, 512, -1 } });
        cases.push_back({ "n_tok int",    b, b, true, false, nullptr, big, { IM, 100000, 1000, 4, 3, 512, 2304 }, { IM + 1, 100000, 1000, 4, 3, 512, 2304 } });
        cases.push_back({ "n_kv int",     b, b, true, true, nullptr, big, { 8, IM, 1000, 4, 3, 512, 2304 }, { 8, IM + 1, 1000, 4, 3, 512, 2304 } });
        cases.push_back({ "kpool int",    b, b, true, true, "kpool out of [1, 4]", big, { 8, 100000, 1000, IM, 3, 512, 2304 }, { 8, 100000, 1000, IM + 1, 3, 512, 2304 } });
        cases.push_back({ "n_tail int",   b, b, true, true, "n_tail > 32", big, { 8, 100000, 1000, 4, IM, 512, 2304 }, { 8, 100000, 1000, 4, IM + 1, 512, 2304 } });
        cases.push_back({ "n_pack int",   b, b, true, false, nullptr, "n_pack > INT_MAX - 255", { 8, 100000, 1000, 4, 3, 512, IM - 255 }, { 8, 100000, 1000, 4, 3, 512, IM - 254 } });
        cases.push_back({ "kpool 1",      b, b, false, true, nullptr, "kpool out of [1, 4]", { 8, 100000, 1000, 1, 3, 512, 2304 }, { 8, 100000, 1000, 0, 3, 512, 2304 } });
        cases.push_back({ "kpool 4",      b, b, false, true, nullptr, "kpool out of [1, 4]", { 8, 100000, 1000, 4, 3, 512, 4096 }, { 8, 100000, 1000, 5, 3, 512, 4096 } });
        cases.push_back({ "n_tail 32",    b, b, false, true, nullptr, "n_tail > 32", { 8, 100000, 1000, 4, 32, 512, 2304 }, { 8, 100000, 1000, 4, 33, 512, 2304 } });
        cases.push_back({ "n_top 1",      b, b, false, true, nullptr, "n_top < 1", { 8, 100000, 1000, 4, 3, 1, 2304 }, { 8, 100000, 1000, 4, 3, 0, 2304 } });
        cases.push_back({ "n_kv 1",       b, b, false, true, nullptr, "n_kv < 1", { 8, 1, 1000, 4, 3, 512, 2304 }, { 8, 0, 1000, 4, 3, 512, 2304 } });
        cases.push_back({ "capacity",     b, b, false, true, nullptr, "list capacity", { 8, 100000, 1000, 4, 3, 512, 2051 }, { 8, 100000, 1000, 4, 3, 512, 2050 } });
        cases.push_back({ "counter range", b, b, false, true, nullptr, "int32 counters", { 2, 100000, 1000, 4, 3, 512, (1 << 30) - 1 }, { 2, 100000, 1000, 4, 3, 512, 1 << 30 } });
    }
    cases.push_back({ "v4 n_top 1024", BLD_V4, BLD_V4, true, true, nullptr, "n_top > 1024 (builder v4", { 8, 100000, 1000, 4, 3, 1024, 4352 }, { 8, 100000, 1000, 4, 3, 1025, 4352 } });
    cases.push_back({ "v4 sort key",   BLD_V4, BLD_V4, true, true, nullptr, "n_pool >= 2^21", { 8, 100000, (1 << 21) - 1, 4, 3, 512, 2304 }, { 8, 100000, 1 << 21, 4, 3, 512, 2304 } });
    cases.push_back({ "BM bitmap",     BLD_BM, BLD_BM, true, true, nullptr, "n_pool > 262144", { 8, 100000, 262144, 4, 3, 512, 2304 }, { 8, 100000, 262145, 4, 3, 512, 2304 } });
    cases.push_back({ "BM n_top 1024", BLD_BM, BLD_BM, false, true, nullptr, "n_top > 1024 (builder BM", { 8, 100000, 1000, 4, 3, 1024, 4352 }, { 8, 100000, 1000, 4, 3, 1025, 4352 } });
    cases.push_back({ "BM n_top int",  BLD_BM, BLD_BM, true, true, "n_top > 1024 (builder BM", "past INT_MAX", { 8, 100000, 1000, 4, 3, IM, 2304 }, { 8, 100000, 1000, 4, 3, IM + 1, 2304 } });
    for (const limit_case & c : cases) {
        const char * at_f   = refusal(c.b_at, false, c.counters, c.at);
        const char * at_t   = refusal(c.b_at, true, c.counters, c.at);
        const char * past_t = refusal(c.b_past, true, c.counters, c.past);
        const char * past_f = refusal(c.b_past, false, c.counters, c.past);
        const bool ok_at   = at_f == nullptr && (c.at_checked ? at_t && std::strstr(at_t, c.at_checked) : at_t == nullptr);
        const bool ok_past = past_t && std::strstr(past_t, c.reason) && (c.memory ? past_f && std::strstr(past_f, c.reason) : past_f == nullptr);
        check(ok_at && ok_past, "guards %s %s limit (%s): at it %s / %s, past it %s / %s (checks on / off)", bld_name(c.b_at), c.name,
              c.memory ? "memory" : "right list", at_t ? at_t : "takes", at_f ? at_f : "takes", past_t ? past_t : "takes", past_f ? past_f : "takes");
    }
    {
        const int64_t x[7] = { 2, 100000, 1000, 4, 3, 512, 1 << 30 };
        const char * r = refusal(BLD_V4, true, false, x);
        check(r == nullptr, "guards counter range: no counters, no counter limit (%s)", r ? r : "takes");
    }
    // builder ids: the refusal takes 0 and 1 only (no selector)
    for (const int b : { -1, -2, 2, INT_MIN, INT_MAX }) {
        const int64_t x[7] = { 8, 100000, 1000, 4, 3, 512, 2304 };
        const char * t = refusal(b, true, true, x), * f = refusal(b, false, false, x);
        check(t && f && !std::strcmp(t, "unknown builder") && !std::strcmp(f, "unknown builder"), "guards refusal of builder id %d: %s / %s", b,
              t ? t : "takes", f ? f : "takes");
    }

    // 2. through the launcher, a memory limit with no tokens (nothing can be launched): refused with and without the checks; at the
    //    limit the same request is taken
    struct mem_case {
        const char * name;
        int b, n_pool, n_top;
        int64_t n_pack, n_kv;
        size_t pool_off;
        int b_ok, n_pool_ok, n_top_ok;
        int64_t n_kv_ok;
        size_t pool_off_ok;
        const char * reason;
    };
    const mem_case mcases[] = {
        { "v4 n_top 1025",      BLD_V4, 1000, 1025, 4352, -1, 0, BLD_V4, 1000, 1024, -1, 0, "n_top > 1024 (builder v4" },
        { "v4 n_pool 2^21",     BLD_V4, 1 << 21, 512, 2304, -1, 0, BLD_V4, (1 << 21) - 1, 512, -1, 0, "n_pool >= 2^21" },
        { "BM n_pool 262145",   BLD_BM, 262145, 512, 2304, -1, 0, BLD_BM, 262144, 512, -1, 0, "n_pool > 262144" },
        { "builder 2",          2, 1000, 512, 2304, -1, 0, BLD_BM, 1000, 512, -1, 0, "unknown builder" },
        { "builder -2",         -2, 1000, 512, 2304, -1, 0, -1, 1000, 512, -1, 0, "unknown builder" },
        { "builder INT_MIN",    INT_MIN, 1000, 512, 2304, -1, 0, BLD_V4, 1000, 512, -1, 0, "unknown builder" },
        { "builder INT_MAX",    INT_MAX, 1000, 512, 2304, -1, 0, BLD_V4, 1000, 512, -1, 0, "unknown builder" },
        { "n_kv 2^31",          BLD_V4, 1000, 512, 2304, int64_t(1) << 31, 0, BLD_V4, 1000, 512, IM, 0, "past INT_MAX" },
        { "pool_idxs offset 4", BLD_BM, 1000, 512, 2304, -1, 4, BLD_BM, 1000, 512, -1, 0, "16-byte aligned" },
    };
    for (const mem_case & c : mcases) {
        for (const bool chk : { true, false }) {
            const synth s  = make_synth(g, 0, c.n_pool, c.n_top, 4, 3, 0);
            const synth so = make_synth(g, 0, c.n_pool_ok, c.n_top_ok, 4, 3, 0);
            req q;
            q.b = c.b; q.check = chk; q.n_pack = c.n_pack; q.n_kv = c.n_kv; q.pool_off = c.pool_off;
            req qo = q;
            qo.b = c.b_ok; qo.n_kv = c.n_kv_ok; qo.pool_off = c.pool_off_ok;
            const built r  = run_build(be, s, q);
            const built ro = run_build(be, so, qo);
            check(refused(r, c.reason) && taken(ro), "guards launcher %s, no tokens, checks %s: %s; at the limit: %s", c.name,
                  chk ? "on" : "off", answer(r), answer(ro));
        }
    }

    // 3. through the launcher, a limit of a right list with tokens: refused with the outputs untouched; without the checks launched in
    //    bounds, with the list that drops what is past the limit (it must differ from the right list on the expected tokens)
    const auto right_list = [&](const char * name, const synth & s, const req & q, const char * reason, const model & past, int b) {
        req qc = q;
        qc.check = true;
        const built r = run_build(be, s, qc);
        check(refused(r, reason) && untouched(s, r), "guards %s %s: refused (%s), outputs untouched", bld_name(b), name, answer(r));
        req qu = q;
        qu.check = false;
        const built u = run_build(be, s, qu);
        const int want = tokens_differ(s, q.n_pack, model(), past);
        const int w_past = wrong_tokens(s, u, past);
        const int w_right = wrong_tokens(s, u);
        check(w_past == 0 && w_right == want && want > 0, "guards %s %s without the checks: %s, the list past the limit on %d of %d tokens wrong, "
              "the right list on %d wrong (expected %d)", bld_name(b), name, answer(u), w_past, s.n_tok, w_right, want);
    };
    for (int b : { BLD_V4, BLD_BM }) {
        req q;
        q.b = b;
        model m5;
        m5.max_members = 4;
        q.n_pack = 2816;
        right_list("kpool 5", make_synth(g, 32, 2000, 512, 5, 4, 0), q, "kpool out of [1, 4]", m5, b);
        {
            // half of the tokens with all 33 tail slots live
            synth s = make_synth(g, 32, 3000, 512, 4, 33, 0);
            for (int t = 0; t < s.n_tok; t += 2) {
                for (int k = 0; k < s.n_tail; ++k) {
                    s.tail[(size_t) t*s.n_tail + k] = s.n_pool*s.kpool + k;
                }
            }
            model m32;
            m32.max_tails = 32;
            q.n_pack = 2304;
            right_list("n_tail 33", s, q, "n_tail > 32", m32, b);
        }

        // capacity: a list one entry longer than n_pack; without the checks the rows hold its first n_pack entries, n_t > n_pack, PACK
        {
            synth s = make_synth(g, 16, 3000, 512, 4, 3, 0);
            make_full(s, 0);
            make_full(s, 5);
            q.n_pack = 2050;
            const built r = run_build(be, s, q);
            check(refused(r, "list capacity") && untouched(s, r), "guards %s capacity n_pack 2050: refused (%s), outputs untouched", bld_name(b), answer(r));
            req qu = q;
            qu.check = false;
            const built u = run_build(be, s, qu);
            int over = 0, want = 0;
            for (int t = 0; t < s.n_tok; ++t) {
                want += (int64_t) host_list(s, t, q.n_pack).c.size() > q.n_pack;
                over += sized(s, u) && u.n_t[t] > q.n_pack && (u.fault[t] & F_PACK);
            }
            check(wrong_tokens(s, u) == 0 && over == want && want >= 2, "guards %s capacity n_pack 2050 without the checks: %s, %d tokens with a list "
                  "longer than n_pack and the PACK fault (expected %d, at least the 2 full ones)", bld_name(b), answer(u), over, want);
            q.n_pack = 2051;
            const built a = run_build(be, s, q);
            check(wrong_tokens(s, a) == 0 && a.n_t[0] == 2051 && a.fault[0] == 0, "guards %s capacity n_pack 2051: builds, the full list of 2051 fits (%s)",
                  bld_name(b), answer(a));
        }

        // n_top 0 and n_kv 0: refused with the checks; without them a launch in bounds that gives the host model (no pick; no cell)
        {
            const synth s = make_synth(g, 8, 1000, 0, 4, 3, 0);
            q.n_pack = 256;
            const built r = run_build(be, s, q);
            req qu = q;
            qu.check = false;
            const built u = run_build(be, s, qu);
            check(refused(r, "n_top < 1") && untouched(s, r) && wrong_tokens(s, u) == 0, "guards %s n_top 0: refused (%s), outputs untouched; "
                  "without the checks %s, the host model", bld_name(b), answer(r), answer(u));
        }
        {
            synth s = make_synth(g, 8, 1000, 512, 4, 3, 0);
            q.n_pack = 2304;
            q.n_kv = 0;
            const built r = run_build(be, s, q);
            req qu = q;
            qu.check = false;
            const built u = run_build(be, s, qu);
            s.n_kv = 0;
            check(refused(r, "n_kv < 1") && untouched(s, r) && wrong_tokens(s, u) == 0, "guards %s n_kv 0: refused (%s), outputs untouched; "
                  "without the checks %s, the host model (empty lists with faults)", bld_name(b), answer(r), answer(u));
            q.n_kv = -1;
        }

        // at the limits the lists are right
        const auto at_limit = [&](const char * name, const synth & s, int64_t n_pack) {
            const built r = run_build(be, s, b, true, n_pack);
            const int bad = wrong_tokens(s, r);
            check(bad == 0, "guards %s %s: builds, %d of %d tokens wrong (%s)", bld_name(b), name, bad, s.n_tok, answer(r));
        };
        at_limit("kpool 4", make_synth(g, 32, 2000, 512, 4, 3, 1), 2304);
        at_limit("n_tail 32", make_synth(g, 32, 3000, 512, 4, 32, 1), 2304);
        at_limit("n_top 1024", make_synth(g, 8, 5000, 1024, 4, 3, 1), 4352);
        if (b == BLD_BM) {
            at_limit("n_pool 262144", make_synth(g, 8, 262144, 512, 4, 3, 1, 4096), 2304);
        } else {
            at_limit("n_pool 262145", make_synth(g, 8, 262145, 512, 4, 3, 1, 4096), 2304);
            at_limit("n_pool 2^21-1", make_synth(g, 8, (1 << 21) - 1, 512, 4, 3, 1, 4096), 2304);
        }
    }
    // BM n_top 1025: each token has 1025 distinct valid picks; past the limit BM reads 1024 of them (and finds the list short)
    {
        synth s = make_synth(g, 8, 5000, 1025, 4, 3, 0);
        for (int t = 0; t < s.n_tok; ++t) {
            s.range[2*t + 0] = 0;
            s.range[2*t + 1] = 2000;
            std::vector<int32_t> v = distinct_of(g, 0, 2000, 1025);
            std::copy(v.begin(), v.end(), s.top_k.begin() + (size_t) t*s.n_top);
        }
        req q;
        q.b = BLD_BM;
        q.n_pack = 4352;
        model m;
        m.max_picks = 1024;
        right_list("n_top 1025", s, q, "n_top > 1024 (builder BM", m, BLD_BM);
    }

    // the selector: BM below 2048 pool cells (and where BM takes the shape), else v4
    for (const auto & [n_pool, kp, want] : { std::make_tuple(511, 4, BLD_BM), std::make_tuple(512, 4, BLD_V4), std::make_tuple(2047, 1, BLD_BM),
                                             std::make_tuple(2048, 1, BLD_V4), std::make_tuple(64, 4, BLD_BM) }) {
        const synth s = make_synth(g, 4, n_pool, 64, kp, 3, 1);
        const built r = run_build(be, s, -1, true, pack_of(s));
        check(wrong_tokens(s, r) == 0 && r.used == want, "guards selector n_pool %d kpool %d: %s (want %s)", n_pool, kp,
              r.used < 0 ? "none" : bld_name(r.used), bld_name(want));
    }
}

// The checks of the hook before the launcher, with no tokens: nothing can be launched whatever the library does (also a library whose
// hook lacks one of these checks), so this part launches no kernel. A tensor without data, an output over the bytes of another
// parameter, and the same tensor passed as two parameters (the pool table as counters too) are refused; the request without them is
// taken. A request with tokens that breaks the precondition is never asked (run_build).
static void part_hook(ggml_backend_t be) {
    std::mt19937_64 g(777);
    struct hook_case {
        const char * name;
        int null_data, alias;
        const char * reason;
    };
    const hook_case cases[] = {
        { "mask tensor without data", 1, 0, "type, shape or buffer" },
        { "counters tensor without data", 2, 0, "type, shape or buffer" },
        { "counters over the pool table (two views of one buffer)", 0, 1, "overlaps" },
        { "the pool table passed as counters too (one tensor, two parameters)", 0, 2, "overlaps" },
    };
    for (int b : { BLD_V4, BLD_BM }) {
        // one pool of kpool 4: the pool view has the shape of the counters (I32 [4, 1])
        const synth s0 = make_synth(g, 0, 1, 64, N_CNT, 3, 0);
        req q;
        q.b = b;
        q.n_pack = 512;
        for (const hook_case & c : cases) {
            req qc = q;
            qc.null_data = c.null_data;
            qc.alias = c.alias;
            const built r = run_build(be, s0, qc);
            check(refused(r, c.reason), "hook %s %s, no tokens: %s", bld_name(b), c.name, answer(r));
        }
        const built a = run_build(be, s0, q);
        check(taken(a), "hook %s the same request with separate tensors, no tokens: %s", bld_name(b), answer(a));
        const synth s = make_synth(g, 8, 1000, 512, 4, 3, 0);
        q.n_pack = 2304;
        q.alias = 2;
        const built d = run_build(be, s, q);
        check(d.gated != nullptr && !d.asked, "hook %s with tokens and one tensor as two parameters: %s", bld_name(b), answer(d));
    }
}

// ---- k-pool layouts from retained (position, cell) pairs: the rank, nonfin and set parts ----

typedef std::vector<std::pair<int32_t, int32_t>> pairs; // (position, cell of the cache)

struct fixture {
    int kpool = 4;
    int n_top = 0;
    int c0    = 0;              // the attention window [c0, c0 + n_kv) of the cache
    int n_kv  = 0;
    std::vector<pairs> seqs;    // the sequences in the order of their pools in the table
    int own   = 0;              // the sequence of the tokens
    std::vector<int> ranks;     // the ranks of the tokens in seqs[own]
};

struct fx_in {
    synth s;
    std::vector<pairs> sorted;               // per sequence, by (position, cell)
    std::vector<int> pool0, n_pools;         // per sequence: its first pool in the table, its complete pools
    std::vector<std::vector<int32_t>> truth; // per token: the oracle's list (window-relative cells)
    std::vector<int> fault;                  // per token: the fault bits wanted
};

// the inputs as llama-memory-hybrid-idx makes them with indexer_kpool_by_order: the cells of a sequence by (position, cell) give the
// ranks; pool j of a sequence = ranks [j kpool, (j + 1) kpool), members as window-relative cells; the pools of the sequences one after
// the other, then padding pools of n_kv sentinels up to kpool_pad; a token of rank r sees nv = min(n_pools, (r + 1) / kpool) pools
// from the first pool of its sequence, and tail slot k < (r + 1) % kpool holds the cell of rank r - k, the n_kv sentinel after
static fx_in fx_layout(const fixture & f) {
    fx_in x;
    synth & s = x.s;
    const int K = f.kpool;
    int n_real = 0;
    for (const pairs & q : f.seqs) {
        pairs v = q;
        std::sort(v.begin(), v.end());
        x.pool0.push_back(n_real);
        x.n_pools.push_back((int) v.size()/K);
        n_real += (int) v.size()/K;
        x.sorted.push_back(std::move(v));
    }
    s.n_tok = (int) f.ranks.size(); s.n_kv = f.n_kv; s.kpool = K; s.n_tail = K - 1; s.n_top = f.n_top;
    s.n_pool = std::max(64, (n_real + 1 + 63)/64*64);
    s.pool.assign((size_t) s.n_pool*K, f.n_kv);
    for (size_t q = 0; q < x.sorted.size(); ++q) {
        for (int j = 0; j < x.n_pools[q]; ++j) {
            for (int k = 0; k < K; ++k) {
                const int32_t c = x.sorted[q][(size_t) j*K + k].second - f.c0;
                if (c < 0 || c >= f.n_kv) {
                    fprintf(stderr, "fixture: cell %d out of the window\n", c + f.c0);
                    abort();
                }
                s.pool[(size_t) (x.pool0[q] + j)*K + k] = c;
            }
        }
    }
    s.range.resize((size_t) 2*s.n_tok);
    s.tail.assign((size_t) s.n_tok*(K - 1), f.n_kv);
    s.top_k.assign((size_t) s.n_tok*f.n_top, -1);
    const pairs & own = x.sorted[f.own];
    for (int ti = 0; ti < s.n_tok; ++ti) {
        const int r = f.ranks[ti];
        s.range[2*ti + 0] = x.pool0[f.own];
        s.range[2*ti + 1] = std::min(x.n_pools[f.own], (r + 1)/K);
        for (int k = 0; k < (r + 1) % K; ++k) {
            s.tail[(size_t) ti*(K - 1) + k] = own[r - k].second - f.c0;
        }
    }
    x.truth.resize(s.n_tok);
    x.fault.assign(s.n_tok, 0);
    return x;
}

// the picks of a selector on finite scores: the eligible pools [p0, p0 + nv) by score descending, ties by the pool ordinal ascending,
// the first n_top (the fixtures of non-finite scores give their picks by hand: how a selector ranks those is not this test's matter)
static std::vector<int32_t> qsa_select(const std::vector<float> & sc, int p0, int nv, int n_top) {
    std::vector<int32_t> el(std::max(nv, 0));
    std::iota(el.begin(), el.end(), p0);
    for (int32_t p : el) {
        if (!std::isfinite(sc[p])) {
            fprintf(stderr, "qsa_select: a non-finite score of an eligible pool\n");
            abort();
        }
    }
    std::stable_sort(el.begin(), el.end(), [&](int32_t a, int32_t b) { return sc[a] > sc[b]; });
    el.resize(std::min<size_t>(el.size(), n_top));
    return el;
}

// The oracle: the list of token ti from the sorted (position, cell) pairs of its sequence, its rank and the picked pools only (not the
// pool table, not the tail slots): the pairs of rank q <= r whose pool q / kpool is picked (q < nv kpool) or that are in its tail
// (q > r - (r + 1) % kpool), in (position, cell) order, as window-relative cells
static std::vector<int32_t> fx_truth(const fixture & f, const fx_in & x, int ti, const std::vector<int32_t> & sel) {
    const pairs & own = x.sorted[f.own];
    const int K = f.kpool, r = f.ranks[ti], p0 = x.pool0[f.own];
    const int nv = std::min(x.n_pools[f.own], (r + 1)/K), n_tail = (r + 1) % K;
    std::vector<bool> picked(std::max(nv, 0), false);
    for (int32_t p : sel) {
        if (p >= p0 && p < p0 + nv) {
            picked[p - p0] = true;
        }
    }
    std::vector<int32_t> res;
    for (int q = 0; q <= r; ++q) {
        if ((q < nv*K && picked[q/K]) || q > r - n_tail) {
            res.push_back(own[q].second - f.c0);
        }
    }
    return res;
}

// the slots of token ti: the picks (distinct pools) and fill up to n_top, in a random raw order. fill: 0 = -1, 1 = pools that are not
// the token's (of other sequences, padding, the owner's later pools), 2 = both
static void fx_slots(fx_in & x, int ti, std::vector<int32_t> sel, int fill, std::mt19937_64 & g) {
    synth & s = x.s;
    const int p0 = s.range[2*ti + 0], nv = s.range[2*ti + 1];
    std::vector<int32_t> other;
    for (int p = 0; p < s.n_pool; ++p) {
        if (p < p0 || p >= p0 + nv) {
            other.push_back(p);
        }
    }
    while ((int) sel.size() < s.n_top) {
        const bool m1 = fill == 0 || (fill == 2 && g() % 2);
        sel.push_back(m1 || other.empty() ? -1 : other[g() % other.size()]);
    }
    std::shuffle(sel.begin(), sel.end(), g);
    std::copy(sel.begin(), sel.end(), s.top_k.begin() + (size_t) ti*s.n_top);
}

// scores over the pool table for token ti: vis(ordinal) on the token's visible pools, inv on every other pool
template <typename V>
static std::vector<float> fx_scores(const fx_in & x, int ti, V vis, float inv) {
    const int p0 = x.s.range[2*ti + 0], nv = x.s.range[2*ti + 1];
    std::vector<float> sc(x.s.n_pool, inv);
    for (int j = 0; j < nv; ++j) {
        sc[p0 + j] = vis(j);
    }
    return sc;
}

// the picks of the QSA order for token ti, the oracle's list, the slots; returns the picks
static std::vector<int32_t> fx_pick(const fixture & f, fx_in & x, int ti, const std::vector<float> & sc, int fill, std::mt19937_64 & g) {
    const std::vector<int32_t> sel = qsa_select(sc, x.s.range[2*ti + 0], x.s.range[2*ti + 1], x.s.n_top);
    x.truth[ti] = fx_truth(f, x, ti, sel);
    fx_slots(x, ti, sel, fill, g);
    return sel;
}

static float bits_f32(uint32_t u) {
    float v;
    memcpy(&v, &u, 4);
    return v;
}

// runs the builders on a fixture: rows (in the oracle's order), n_t and fault as wanted, the rest (the -1 after the list, mask, kv_max)
// as the host model; the host model also gives the oracle's lists. Returns the lists of the selector's choice.
static std::vector<std::vector<int32_t>> fx_run(ggml_backend_t be, const char * name, const fx_in & x) {
    const synth & s = x.s;
    const int64_t n_pack = pack_of(s);
    int model_bad = 0;
    for (int t = 0; t < s.n_tok; ++t) {
        const hl h = host_list(s, t, n_pack);
        model_bad += h.c != x.truth[t] || h.fault != x.fault[t];
    }
    const int faulted = (int) std::count_if(x.fault.begin(), x.fault.end(), [](int f) { return f != 0; });
    std::vector<std::vector<int32_t>> res;
    for (int b : { -1, BLD_V4, BLD_BM }) {
        const built r = run_build(be, s, b, true, n_pack);
        int bad = 0, nonrise = 0;
        for (int t = 0; t < s.n_tok && sized(s, r); ++t) {
            const std::vector<int32_t> l = list_of(r, t);
            bad += l != x.truth[t] || r.n_t[t] != (int32_t) x.truth[t].size() || r.fault[t] != x.fault[t];
            nonrise += !std::is_sorted(l.begin(), l.end());
            if (b == -1) {
                res.push_back(l);
            }
        }
        const int rest = wrong_tokens(s, r);
        check(sized(s, r) && bad == 0 && rest == 0 && model_bad == 0, "%s %s: %d tokens (%d with a wanted fault, %d lists of cells that do not "
              "rise): list or fault != oracle on %d, other bytes != host model on %d, host model != oracle on %d (%s)", name,
              b < 0 ? (r.used == BLD_BM ? "auto=BM" : "auto=v4") : bld_name(b), s.n_tok, faulted, nonrise, bad, rest, model_bad, answer(r));
    }
    return res;
}

static pairs positions_on(const std::vector<int32_t> & pos, const std::vector<int32_t> & cells) {
    pairs v;
    for (size_t i = 0; i < pos.size(); ++i) {
        v.emplace_back(pos[i], cells[i]);
    }
    return v;
}

static void part_rank(ggml_backend_t be) {
    std::mt19937_64 g(31337);
    // finite visible scores with ties and zeros
    const auto fin = [&](int) { return g() % 3 == 0 ? 0.0f : (float) (g() % 50) * 0.5f; };

    // retained {0, 3}: token 3 has rank 1, no pool, tail slots [cell(3), cell(0), sentinel]; and {0, 2, 3}
    {
        fixture f;
        f.n_top = 4; f.c0 = 1; f.n_kv = 11;
        f.seqs = { { { 0, 6 }, { 3, 2 } } };
        f.ranks = { 0, 1 };
        fx_in x = fx_layout(f);
        for (int ti = 0; ti < x.s.n_tok; ++ti) {
            fx_pick(f, x, ti, fx_scores(x, ti, fin, -INFINITY), 2, g);
        }
        const std::vector<int32_t> want_tail = { 1, 5, 11 }, want = { 5, 1 };
        const bool pin = x.s.range[3] == 0 && std::equal(want_tail.begin(), want_tail.end(), x.s.tail.begin() + 3) && x.truth[1] == want;
        check(pin, "rank {0,3}: token of position 3 has nv 0, tail slots [cell(3), cell(0), sentinel] = [1, 5, 11], oracle [5, 1]");
        fx_run(be, "rank {0,3}", x);
    }
    {
        fixture f;
        f.n_top = 4; f.c0 = 2; f.n_kv = 10;
        f.seqs = { { { 0, 9 }, { 2, 3 }, { 3, 5 } } };
        f.ranks = { 0, 1, 2 };
        fx_in x = fx_layout(f);
        for (int ti = 0; ti < x.s.n_tok; ++ti) {
            fx_pick(f, x, ti, fx_scores(x, ti, fin, -INFINITY), 2, g);
        }
        const std::vector<int32_t> want = { 7, 1, 3 };
        check(x.truth[2] == want && x.s.tail[6] == 3 && x.s.tail[7] == 1 && x.s.tail[8] == 7, "rank {0,2,3}: token of position 3 has tail slots "
              "[cell(3), cell(2), cell(0)], oracle [7, 1, 3]");
        fx_run(be, "rank {0,2,3}", x);
    }
    // a middle delete: positions 0..99 without 40..46, cells rising with a hole, c0 3; every rank a token; n_top 4 (picks) and 64 (all)
    std::vector<int32_t> mid_pos, mid_cell;
    for (int p = 0; p < 100; ++p) {
        if (p < 40 || p >= 47) {
            mid_pos.push_back(p);
            mid_cell.push_back(3 + p + (p >= 47 ? 5 : 0));
        }
    }
    for (int n_top : { 4, 64 }) {
        fixture f;
        f.n_top = n_top; f.c0 = 3; f.n_kv = 110;
        f.seqs = { positions_on(mid_pos, mid_cell) };
        for (int r = 0; r < (int) mid_pos.size(); ++r) {
            f.ranks.push_back(r);
        }
        fx_in x = fx_layout(f);
        for (int ti = 0; ti < x.s.n_tok; ++ti) {
            fx_pick(f, x, ti, fx_scores(x, ti, fin, -INFINITY), 2, g);
        }
        char name[64];
        snprintf(name, sizeof(name), "rank middle delete n_top %d", n_top);
        fx_run(be, name, x);
    }
    // a jump onto a pool boundary: positions 0..7, 20..27, 40..43, 50 (rank 8 = position 20 starts pool 2) on shuffled cells
    {
        std::vector<int32_t> pos, cells(21);
        for (int p = 0; p < 51; ++p) {
            if (p < 8 || (p >= 20 && p < 28) || (p >= 40 && p < 44) || p == 50) {
                pos.push_back(p);
            }
        }
        std::iota(cells.begin(), cells.end(), 0);
        std::shuffle(cells.begin(), cells.end(), g);
        fixture f;
        f.n_top = 2; f.c0 = 0; f.n_kv = 21;
        f.seqs = { positions_on(pos, cells) };
        for (int r = 0; r < 21; ++r) {
            f.ranks.push_back(r);
        }
        fx_in x = fx_layout(f);
        for (int ti = 0; ti < x.s.n_tok; ++ti) {
            fx_pick(f, x, ti, fx_scores(x, ti, fin, -INFINITY), 2, g);
        }
        fx_run(be, "rank jump onto a pool boundary, shuffled cells", x);
    }
    // the same positions (the middle delete) in two physical layouts: L1 alone on rising cells; L2 after another sequence in the table
    // (p0 > 0), cells shuffled among that sequence's, window from c0 30. The same scores per visible ordinal: equal lists of positions.
    {
        fixture f1;
        f1.n_top = 4; f1.c0 = 0; f1.n_kv = 110;
        f1.seqs = { positions_on(mid_pos, mid_cell) };
        std::vector<int32_t> all(150);
        std::iota(all.begin(), all.end(), 30);
        std::shuffle(all.begin(), all.end(), g);
        std::vector<int32_t> cells2(all.begin(), all.begin() + mid_pos.size());
        std::vector<int32_t> other_pos(50), other_cells(all.begin() + mid_pos.size(), all.begin() + mid_pos.size() + 50);
        std::iota(other_pos.begin(), other_pos.end(), 0);
        fixture f2;
        f2.n_top = 4; f2.c0 = 30; f2.n_kv = 150;
        f2.seqs = { positions_on(other_pos, other_cells), positions_on(mid_pos, cells2) };
        f2.own = 1;
        for (int r = 0; r < (int) mid_pos.size(); ++r) {
            f1.ranks.push_back(r);
            f2.ranks.push_back(r);
        }
        fx_in x1 = fx_layout(f1), x2 = fx_layout(f2);
        for (int ti = 0; ti < x1.s.n_tok; ++ti) {
            std::vector<float> by_ord(x1.s.range[2*ti + 1]);
            for (float & v : by_ord) {
                v = fin(0);
            }
            fx_pick(f1, x1, ti, fx_scores(x1, ti, [&](int j) { return by_ord[j]; }, -INFINITY), 2, g);
            fx_pick(f2, x2, ti, fx_scores(x2, ti, [&](int j) { return by_ord[j]; }, -INFINITY), 2, g);
        }
        const auto l1 = fx_run(be, "rank layout 1 (alone, rising cells)", x1);
        const auto l2 = fx_run(be, "rank layout 2 (p0 > 0, shuffled cells, c0 30)", x2);
        std::map<int32_t, int32_t> pos1, pos2;
        for (const auto & [p, c] : f1.seqs[0]) {
            pos1[c - f1.c0] = p;
        }
        for (const auto & [p, c] : f2.seqs[1]) {
            pos2[c - f2.c0] = p;
        }
        int diff = 0;
        for (size_t t = 0; t < l1.size() && l1.size() == l2.size(); ++t) {
            std::vector<int32_t> a, b;
            for (int32_t c : l1[t]) {
                a.push_back(pos1.count(c) ? pos1[c] : -1);
            }
            for (int32_t c : l2[t]) {
                b.push_back(pos2.count(c) ? pos2[c] : -1);
            }
            diff += a != b || !std::is_sorted(a.begin(), a.end());
        }
        check(l1.size() == mid_pos.size() && l2.size() == l1.size() && diff == 0 && x2.s.range[0] == 12, "rank two layouts: the lists of positions "
              "of %zu tokens equal and rising in both (p0 %d in layout 2), %d differ", l1.size(), x2.s.range[0], diff);
    }
}

// the base layout of the nonfin part: a sequence of 40 positions first in the table (10 pools), then the owner with 2100 positions
// (525 pools, p0 10); cells 0..39 and 40..2139
static fixture nonfin_layout(int n_top, std::vector<int> ranks) {
    std::vector<int32_t> pa(40), ca(40), po(2100), co(2100);
    std::iota(pa.begin(), pa.end(), 0);
    std::iota(ca.begin(), ca.end(), 0);
    std::iota(po.begin(), po.end(), 0);
    std::iota(co.begin(), co.end(), 40);
    fixture f;
    f.n_top = n_top; f.c0 = 0; f.n_kv = 2140;
    f.seqs = { positions_on(pa, ca), positions_on(po, co) };
    f.own = 1;
    f.ranks = std::move(ranks);
    return f;
}

static void part_nonfin(ggml_backend_t be) {
    std::mt19937_64 g(777);
    const auto fin = [&](int) { return 1.0f + (float) (g() % 1000) * 0.01f; };

    // n_top 512, 512 visible pools: (a) every pool is a member, also the last one, of a -NaN 0xffc00000 score (eligible <= n_top);
    // (a') today's ordered-bit TOP_K puts a masked -inf padding pool above that -NaN: a list fault, the -NaN pool is not a member
    {
        const fixture f = nonfin_layout(512, { 2047, 2047 });
        fx_in x = fx_layout(f);
        const int p0 = x.pool0[1];
        std::vector<int32_t> sel(512);
        std::iota(sel.begin(), sel.end(), p0);
        x.truth[0] = fx_truth(f, x, 0, sel);
        fx_slots(x, 0, sel, 0, g);
        sel.pop_back();
        x.truth[1] = fx_truth(f, x, 1, sel);
        sel.push_back(x.s.n_pool - 3); // a padding pool
        fx_slots(x, 1, sel, 0, g);
        x.fault[1] = F_SHORT;
        check(x.s.range[1] == 512 && x.s.range[3] == 512 && x.truth[0].size() == 2048 && x.truth[1].size() == 2044, "nonfin (a): nv 512 = n_top, "
              "oracle 2048 cells with the -NaN pool, 2044 without it");
        fx_run(be, "nonfin n_top 512: (a) the -NaN pool kept, (a') today's TOP_K output a list fault", x);
    }

    // n_top 16: (c), (d), (e), wrong member, picks twice, a range past the table
    {
        enum { C1, C2, C3, D0, D1, D2, D3, E1, E2, WM, DUP1, DUP2, RNG, N_TOK };
        const fixture f = nonfin_layout(16, { 81, 77, 59, 2, 21, 64, 160, 21, 21, 160, 160, 21, 9 });
        fx_in x = fx_layout(f);
        const int p0 = x.pool0[1];
        // (c): picks of visible pools of +inf (5, 9), -inf (1, 12, 17), -NaN 0xffc00001 (3), +NaN 0x7fc00000 (7) among 16 of 20 (C1);
        // of -NaN 0xffc00000 (10), +NaN 0x7fc00000 (11), signaling +NaN 0x7f800002 (15), +NaN 0x7fc00001 (16) among 16 of 19 (C2); every
        // pool of a dense row (C3: 15 visible, n_top 16) whatever its score. The builder takes no score: these are the selector's picks.
        const auto by_hand = [&](int ti, std::vector<int> ords) {
            std::vector<int32_t> sel;
            for (int j = 0; j < x.s.range[2*ti + 1] && (int) ords.size() < x.s.n_top; ++j) {
                if (std::find(ords.begin(), ords.end(), j) == ords.end()) {
                    ords.push_back(j);
                }
            }
            for (int j : ords) {
                sel.push_back(p0 + j);
            }
            x.truth[ti] = fx_truth(f, x, ti, sel);
            fx_slots(x, ti, sel, 2, g);
        };
        by_hand(C1, { 5, 9, 1, 12, 17, 3, 7 });
        by_hand(C2, { 10, 11, 15, 16 });
        by_hand(C3, {});
        check(x.s.range[2*C1 + 1] == 20 && x.s.range[2*C2 + 1] == 19 && x.s.range[2*C3 + 1] == 15, "nonfin (c): nv 20 / 19 / 15 for n_top 16");
        for (int ti : { D0, D1, D2, D3 }) {
            fx_pick(f, x, ti, fx_scores(x, ti, fin, -INFINITY), 2, g);
        }
        // (e): poison (NaN) on every invisible pool, fill of invisible pools; the same token with -1 fill and -inf
        fx_pick(f, x, E1, fx_scores(x, E1, fin, bits_f32(0x7fc00000u)), 1, g);
        fx_pick(f, x, E2, fx_scores(x, E2, fin, -INFINITY), 0, g);
        // a wrong member: a pool of the other sequence in place of a valid pick (SHORT)
        {
            std::vector<int32_t> sel = qsa_select(fx_scores(x, WM, fin, -INFINITY), p0, x.s.range[2*WM + 1], 16);
            sel.erase(sel.begin());
            x.truth[WM] = fx_truth(f, x, WM, sel);
            sel.push_back(3);
            fx_slots(x, WM, sel, 0, g);
            x.fault[WM] = F_SHORT;
        }
        // a pick twice: with nv > n_top (DUP and SHORT), and in the fill of a short row (DUP only)
        {
            std::vector<int32_t> sel = qsa_select(fx_scores(x, DUP1, fin, -INFINITY), p0, x.s.range[2*DUP1 + 1], 16);
            sel.erase(sel.begin());
            x.truth[DUP1] = fx_truth(f, x, DUP1, sel);
            sel.push_back(sel[0]);
            fx_slots(x, DUP1, sel, 0, g);
            x.fault[DUP1] = F_DUP | F_SHORT;
        }
        {
            std::vector<int32_t> sel = qsa_select(fx_scores(x, DUP2, fin, -INFINITY), p0, x.s.range[2*DUP2 + 1], 16);
            x.truth[DUP2] = fx_truth(f, x, DUP2, sel);
            sel.push_back(sel[0]);
            fx_slots(x, DUP2, sel, 0, g);
            x.fault[DUP2] = F_DUP;
        }
        // a range past the table: the picks stay, RANGE and SHORT
        {
            fx_pick(f, x, RNG, fx_scores(x, RNG, fin, -INFINITY), 0, g);
            x.s.range[2*RNG + 1] = x.s.n_pool - p0 + 1;
            x.fault[RNG] = F_RANGE | F_SHORT;
        }
        const bool d_ok = x.s.range[2*D0 + 1] == 0 && x.s.range[2*D1 + 1] == 5 && x.s.range[2*D2 + 1] == 16 && x.s.range[2*D3 + 1] == 40 && p0 == 10;
        check(d_ok, "nonfin (d): nv 0 / 5 / 16 / 40 for n_top 16, p0 %d", p0);
        const auto l = fx_run(be, "nonfin n_top 16: (c), (d), (e), wrong member, picks twice, range past the table", x);
        check(l.size() == N_TOK && l[E1] == l[E2] && l[E1] == x.truth[E1], "nonfin (e): poison scores and fill of invisible pools change nothing "
              "(the list equals the one with -1 fill and the oracle)");
    }

    // a member that is the n_kv sentinel in a picked pool; tail slots out of order and -1
    {
        const fixture f = nonfin_layout(16, { 21, 5, 1, 2 });
        fx_in x = fx_layout(f);
        for (int ti = 0; ti < x.s.n_tok; ++ti) {
            fx_pick(f, x, ti, fx_scores(x, ti, fin, -INFINITY), 2, g);
        }
        const int p0 = x.pool0[1];
        const int32_t bad_cell = x.s.pool[(size_t) (p0 + 2)*4 + 1];
        x.s.pool[(size_t) (p0 + 2)*4 + 1] = x.s.n_kv;
        x.truth[0].erase(std::find(x.truth[0].begin(), x.truth[0].end(), bad_cell));
        x.fault[0] = F_MEMBER;
        std::swap(x.s.tail[(size_t) 2*3 + 1], x.s.tail[(size_t) 2*3 + 2]); // [cell(1), cell(0), S] -> [cell(1), S, cell(0)]
        x.fault[2] = F_TAIL;
        const int32_t r0 = x.s.tail[(size_t) 3*3 + 2];
        x.s.tail[(size_t) 3*3 + 2] = -1; // rank 0 of the tail of rank 2
        x.truth[3].erase(std::find(x.truth[3].begin(), x.truth[3].end(), r0));
        x.fault[3] = F_TAIL;
        fx_run(be, "nonfin list faults: a sentinel member, tail slots out of order, a tail slot -1", x);
    }
}

// production-like layouts: one sequence of P positions on cells by layout (0: rising, 1: rising with gaps, 2: blocks of 64 out of
// order); the last T ranks are the tokens; finite visible scores with many zeros and ties, masked -inf; fill of masked pools, or the
// -1 of indexer_topk (without scores). score: the scores per token over the table (empty for indexer_topk)
static fx_in make_prod(std::mt19937_64 & g, int P, int T, int n_top, int layout, bool indexer_topk, std::vector<float> & score) {
    std::vector<int32_t> pos(P), cell(P);
    std::iota(pos.begin(), pos.end(), 0);
    int n_kv = 0;
    if (layout == 0) {
        std::iota(cell.begin(), cell.end(), 0);
        n_kv = P;
    } else if (layout == 1) {
        int c = 0;
        for (int p = 0; p < P; ++p) {
            c += 1 + (g() % 5 == 0 ? (int) (g() % 9) : 0);
            cell[p] = c;
        }
        n_kv = c + 1;
    } else {
        const int blk = 64, nb = (P + blk - 1)/blk;
        std::vector<int> order(nb);
        std::iota(order.begin(), order.end(), 0);
        std::shuffle(order.begin(), order.end(), g);
        for (int p = 0; p < P; ++p) {
            cell[p] = order[p/blk]*blk + p % blk;
        }
        n_kv = nb*blk;
    }
    fixture f;
    f.n_top = n_top; f.c0 = 0; f.n_kv = n_kv;
    f.seqs = { positions_on(pos, cell) };
    for (int t = 0; t < T; ++t) {
        f.ranks.push_back(P - T + t);
    }
    fx_in x = fx_layout(f);
    score.clear();
    for (int ti = 0; ti < T; ++ti) {
        const auto sc = fx_scores(x, ti, [&](int) { return g() % 3 == 0 ? 0.0f : (float) (g() % 200) * 0.25f; }, -INFINITY);
        fx_pick(f, x, ti, sc, indexer_topk ? 0 : 1, g);
        if (!indexer_topk) {
            score.insert(score.end(), sc.begin(), sc.end());
        }
    }
    return x;
}

// the cells that ggml_top_k_mask keeps per token, as build_qsa_mask makes it (fill 0 + top_k_mask, F16)
static std::vector<std::vector<int32_t>> top_k_mask_sets(ggml_backend_t be, const synth & s, const std::vector<float> & score, long & odd) {
    ggml_init_params ip = { ggml_tensor_overhead()*16 + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * tk   = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, s.n_top, s.n_tok);
    ggml_tensor * sc   = score.empty() ? nullptr : ggml_new_tensor_2d(ctx, GGML_TYPE_F32, s.n_pool, s.n_tok);
    ggml_tensor * pl   = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, s.kpool, s.n_pool);
    ggml_tensor * tl   = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, s.n_tail, s.n_tok);
    ggml_tensor * keep = ggml_fill(ctx, ggml_new_tensor_1d(ctx, GGML_TYPE_F16, s.n_kv), 0.0f);
    ggml_tensor * sel  = ggml_top_k_mask(ctx, keep, tk, sc, pl, tl);
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, sel);
    std::vector<std::vector<int32_t>> res;
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
    if (!buf) {
        ggml_free(ctx);
        return res;
    }
    ggml_backend_tensor_set(tk, s.top_k.data(), 0, ggml_nbytes(tk));
    if (sc) {
        ggml_backend_tensor_set(sc, score.data(), 0, ggml_nbytes(sc));
    }
    ggml_backend_tensor_set(pl, s.pool.data(), 0, ggml_nbytes(pl));
    ggml_backend_tensor_set(tl, s.tail.data(), 0, ggml_nbytes(tl));
    if (ggml_backend_graph_compute(be, gf) != GGML_STATUS_SUCCESS) {
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
        return res;
    }
    std::vector<uint16_t> m((size_t) s.n_kv*s.n_tok);
    ggml_backend_tensor_get(sel, m.data(), 0, ggml_nbytes(sel));
    res.resize(s.n_tok);
    for (int t = 0; t < s.n_tok; ++t) {
        for (int c = 0; c < s.n_kv; ++c) {
            const uint16_t v = m[(size_t) t*s.n_kv + c];
            if (v == 0x0000) {
                res[t].push_back(c);
            } else if (v != 0xFC00) {
                ++odd;
            }
        }
    }
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return res;
}

static void part_set(ggml_backend_t be) {
    std::mt19937_64 g(4242);
    struct sc { int P, T, n_top, layout; bool itk; };
    const sc cases[] = {
        { 1000, 1, 512, 0, false }, { 3000, 4, 512, 0, false }, { 9000, 16, 512, 1, false }, { 2051, 19, 512, 2, false },
        { 40000, 4, 512, 2, false }, { 12000, 64, 512, 1, true }, { 130, 3, 512, 0, false }, { 6000, 8, 512, 2, true },
        { 700, 16, 512, 2, false },
    };
    for (const sc & c : cases) {
        std::vector<float> score;
        const fx_in x = make_prod(g, c.P, c.T, c.n_top, c.layout, c.itk, score);
        const synth & s = x.s;
        long odd = 0;
        const auto sets = top_k_mask_sets(be, s, score, odd);
        const bool sets_ok = (int) sets.size() == s.n_tok;
        check(sets_ok, "set P %d T %d layout %d: the top_k_mask graph gives %zu sets for %d tokens", c.P, c.T, c.layout, sets.size(), s.n_tok);
        const int64_t n_pack = std::max<int64_t>(2304, pack_of(s));
        for (int b : { -1, BLD_V4, BLD_BM }) {
            const built r = run_build(be, s, b, true, n_pack);
            int set_bad = 0, dup = 0, order_bad = 0, faulted = 0;
            for (int t = 0; t < s.n_tok && sized(s, r) && sets_ok; ++t) {
                std::vector<int32_t> l = list_of(r, t);
                order_bad += l != x.truth[t];
                faulted += r.fault[t] != 0;
                std::sort(l.begin(), l.end());
                const size_t n0 = l.size();
                l.erase(std::unique(l.begin(), l.end()), l.end());
                dup += (int) (n0 - l.size());
                set_bad += l != sets[t] || r.n_t[t] > n_pack;
            }
            check(sized(s, r) && sets_ok && set_bad == 0 && dup == 0 && order_bad == 0 && faulted == 0 && odd == 0 && r.cnt[0] == 0 && r.cnt[1] == 0 &&
                  r.cnt[3] == 0, "set P %d T %d layout %d %s builder %s: set != top_k_mask on %d, cells twice %d, order != oracle %d, faults %d, "
                  "odd mask values %ld, counters dup %d overlap %d nonrise %d fault %d", c.P, c.T, c.layout, c.itk ? "indexer_topk" : "scores",
                  b < 0 ? (r.used == BLD_BM ? "auto=BM" : "auto=v4") : bld_name(b), set_bad, dup, order_bad, faulted, odd,
                  r.cnt.empty() ? -1 : r.cnt[0], r.cnt.empty() ? -1 : r.cnt[1], r.cnt.empty() ? -1 : r.cnt[2], r.cnt.empty() ? -1 : r.cnt[3]);
        }
    }
}

static bool scan(ggml_backend_t be) {
    int n_bad = 0, n_pairs = 0;
    std::mt19937_64 g(7);
    printf("scan: time per call in us (n_rep 200), production-like rising inputs, n_top 512, kpool 4; cells = n_pool*kpool of the padded table\n");
    printf("%8s %8s %6s %10s %10s %8s\n", "P", "cells", "T", "v4", "BM", "BM/v4");
    for (const int P : { 256, 512, 768, 1024, 1536, 2048, 3072, 4096, 8192, 32768, 131072, 524288 }) {
        for (const int T : { 1, 4, 16 }) {
            std::vector<float> score;
            const fx_in x = make_prod(g, P + T, T, 512, 0, false, score);
            const int64_t n_pack = std::max<int64_t>(2304, pack_of(x.s));
            float t4 = 0.0f, tb = 0.0f;
            req q;
            q.n_pack = n_pack;
            q.extras = false;
            q.n_rep = 200;
            for (int rep = 0; rep < 3; ++rep) {
                q.b = BLD_V4;
                const built a = run_build(be, x.s, q);
                q.b = BLD_BM;
                const built b = run_build(be, x.s, q);
                ++n_pairs;
                n_bad += !taken(a) || !taken(b) || !std::isfinite(a.ms) || !std::isfinite(b.ms) || !(a.ms > 0.0f) || !(b.ms > 0.0f);
                t4 = rep == 0 ? a.ms : std::min(t4, a.ms);
                tb = rep == 0 ? b.ms : std::min(tb, b.ms);
            }
            printf("%8d %8lld %6d %10.2f %10.2f %8.3f\n", P, (long long) x.s.n_pool*x.s.kpool, T, t4*1e3f, tb*1e3f, tb/t4);
        }
    }
    printf("scan: %d of %d run pairs not taken or without a finite time > 0\n", n_bad, n_pairs);
    return n_bad == 0 && n_pairs > 0;
}

int main(int argc, char ** argv) {
    setvbuf(stdout, nullptr, _IOLBF, 0);
    if (argc < 2) {
        fprintf(stderr, "usage: hip-qsa-tok BACKEND_DIR [--part builder|witness|guards|hook|rank|nonfin|set | --scan]\n");
        return 2;
    }
    const std::vector<std::pair<std::string, void (*)(ggml_backend_t)>> parts = {
        { "builder", part_builder }, { "witness", part_witness }, { "guards", part_guards }, { "hook", part_hook }, { "rank", part_rank },
        { "nonfin", part_nonfin }, { "set", part_set },
    };
    // one --part or one --scan at most, never both: what runs is exactly what the command line says
    std::string part;
    bool do_scan = false;
    for (int i = 2; i < argc; ++i) {
        if (std::strcmp(argv[i], "--part") == 0 && i + 1 < argc && part.empty() && !do_scan) {
            part = argv[++i];
            if (std::none_of(parts.begin(), parts.end(), [&](const auto & p) { return p.first == part; })) {
                fprintf(stderr, "unknown part %s\n", part.c_str());
                return 2;
            }
        } else if (std::strcmp(argv[i], "--scan") == 0 && part.empty() && !do_scan) {
            do_scan = true;
        } else {
            fprintf(stderr, "unknown, repeated or mixed argument %s\n", argv[i]);
            return 2;
        }
    }

    ggml_backend_load_all_from_path(argv[1]);
    ggml_backend_dev_t dev = nullptr;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t d = ggml_backend_dev_get(i);
        const auto type = ggml_backend_dev_type(d);
        if (type == GGML_BACKEND_DEVICE_TYPE_GPU || type == GGML_BACKEND_DEVICE_TYPE_IGPU) {
            dev = d;
            break;
        }
    }
    if (!dev) {
        printf("FAIL: no GPU device\n");
        return 1;
    }
    g_build   = (qsa_tok_build_fn) ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(dev), "ggml_backend_qwen4_qsa_tok_build_range");
    g_refusal = (qsa_tok_refusal_fn) ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(dev), "ggml_backend_qwen4_qsa_tok_refusal");
    if (!g_build || !g_refusal) {
        printf("FAIL: the backend of %s has no ggml_backend_qwen4_qsa_tok_build_range or _refusal\n", ggml_backend_dev_name(dev));
        return 1;
    }
    ggml_backend_t be = ggml_backend_dev_init(dev, nullptr);
    if (!be) {
        printf("FAIL: cannot open %s\n", ggml_backend_dev_name(dev));
        return 1;
    }
    printf("device %s\n", ggml_backend_dev_description(dev));

    if (do_scan) {
        const bool ok = scan(be);
        ggml_backend_free(be);
        return ok ? 0 : 1;
    }
    for (const auto & [name, fn] : parts) {
        if (part.empty() || part == name) {
            const int p0 = g_pass, f0 = g_fail;
            fn(be);
            printf("part %s: %d passed, %d failed\n", name.c_str(), g_pass - p0, g_fail - f0);
        }
    }
    ggml_backend_free(be);
    const bool ok = g_fail == 0 && g_pass > 0;
    printf("hip-qsa-tok: %s (%d passed, %d failed)\n", ok ? "OK" : "FAIL", g_pass, g_fail);
    return ok ? 0 : 1;
}
