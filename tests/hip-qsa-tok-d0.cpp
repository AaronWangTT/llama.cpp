// Standalone GPU fixture for the dz list and the gf4n form of the per-token attention F (ggml-cuda/qwen4-qsa-tok-d0.cu; no graph uses
// them yet), reached through ggml_backend_qwen4_qsa_tok_dz_build and ggml_backend_qwen4_qsa_tok_gf4n of the HIP backend. It calls no own-list builder. Every printed check counts in the exit
// code. A refusal where a launch is expected is a FAIL. Missing evidence is INVALID, never a pass or a skip: no HIP device, no hook, a
// request whose tensors cannot be allocated or whose output is not read back with the length of the request, a reference (Om) that
// refuses; a check whose evidence is missing compares nothing. Each check needs only the outputs it reads; a gf4n refusal of a request
// it must take stays a FAIL also when Om is missing.
// The inputs are made as llama-memory-hybrid-idx makes them for one owner (by_order): the owner's cells sorted by (position, cell) give
// the ranks, a pool is kpool consecutive ranks (members in rank order), a token of rank r sees nv = (r + 1) / kpool pools from the
// owner's first pool p0 of the table, tail slot k < (r + 1) % kpool holds the cell of rank r - k, the slots after it the n_kv sentinel.
// The expected list of a token comes from the (position, cell) pairs alone (an oracle that reads none of the inputs): the cells of
// ranks 0 .. r. A token that sees more than n_top pools gets the ROWS fault and the first n_top pools plus its tails.
//   rank:   rising cells; cells that do not rise; retained positions {0, 3} (the token at 3 has rank 1: two tail rows) and {0, 2, 3}
//           with a jump; the same positions in two physical layouts (equal lists of positions); the owner's pools after those of other
//           sequences (p0 > 0) and foreign cells in the window; a 1024-token ubatch.
//   tdz5:   op test (kpool 4, n_top 512): 512 full pools + 0 tail, T 8 (last rank 2055, 514 pools): ROWS on the 5 rows of
//           rank 2051 .. 2055; 511 + 0, T 5 (last rank 2048, 512 pools): no fault; 511 + 3, T 5 (ranks 2047 .. 2051): ROWS on the last
//           row only; a 1024 piece from 1500 retained (ranks 1500 .. 2523): ROWS on the 473 rows of rank 2051 and up.
//   nonfin: the dz row of the NONFIN-1 table: nv = 0 with a live tail, nv < n_top and nv = n_top with p0 > 0; poison (-1, n_kv,
//           INT_MIN, INT_MAX, cells of the owner and of other sequences) in every pool that no token of the ubatch sees changes no list.
//           The dz list has no score input (the hook takes none).
//   fault:  one token of an 8-token ubatch at a time: p0 < 0, nv < 0, p0 + nv past the table, p0 and nv near INT_MAX, a member -1 /
//           n_kv / INT_MIN, a tail slot -1 / past n_kv / a cell after a sentinel, no pool and no live tail, nv = n_top + 1: the exact
//           fault word, the list of the documented contract (host model), every entry a cell of the window or the -1 fill, and the
//           other 7 tokens as the oracle gives them.
//   guards: the hook refuses before a launch, the outputs untouched: list capacity, kpool 5, n_tail 33 (requests whose lists are short,
//           so that a launch would stay in bounds), a pool table that is not 16-byte aligned for kpool 4 (no tokens), a missing input.
//           0 tokens are taken.
//   gf4n (ggml_backend_qwen4_qsa_tok_gf4n; these checks need no reference form):
//     gf4n:        24 lists in aligned runs of 4 cells (fast steps) == the same rows out of runs (generic steps), bits; NaN poison in the
//                  cells of no list changes nothing, in the cell only token 0 owns makes token 0 NaN (a check of that run alone) and
//                  keeps the bits of the other tokens; poisoned cells past n_t change nothing (n % 16 in {0, 1, 15}: they are not taken
//                  as entries; the H1 padding loads entry 0 and ANDs it to +0, so equal bits do not show which rows were loaded);
//                  non-cell entries (-1, n_kv, INT_MIN, INT_MAX, also entry 0): every token written, finite (a check of that run alone),
//                  and == a cell of +0 halves there (every byte 0). INFO: the same lists vs a cell of +0 scales and random q8 (-0 halves:
//                  the reference before the fix) and vs a cell of +0 scales and q8 in [0, 127] (+0 halves from nonzero bytes).
//     gf4n-fin:    with 8 tokens per block: empty tokens (n_t 0 / -3) in mixed blocks NaN, every other token written (a check
//                  of the mixed run alone) with the bits of the run without empty tokens, the 8 slots past n_tok untouched (sentinel) in
//                  each run, one check per run.
//     gf4n-guards: a window of 4102 cells taken; 4103 cells, F16 K / V, 8 heads refused with out untouched; 0 tokens taken.
//   gf4n against Om (ggml_backend_qwen4_qsa_tok_attn, form QWEN4_QSA_TOK_FORM_OM = 0), every value in bits:
//     gf4n-om:        the lists in runs, the same rows out of runs, the K scales of step 1 of every 3rd list x4 and x64 (the rise of
//                     the max at step 1 is measured on the written halves and printed: a count, not a claim), a list whose every step
//                     raises the max (checked on the written halves before a launch, else INVALID and not launched; in runs, out of runs,
//                     and aligned again after a step that is not: the fast steps end at the first step that is not in runs), a list with
//                     non-cell entries (a list fault: the values of the +0 halves only, never published). INFO: gf4n == Om on the lists
//                     with the cell of +0 scales and random q8 (the old reference, -0 halves) at the non-cell entries.
//   INFO lines ("INFO <what>: EQ|DIFF|NO DATA; ...") are report only: no verdict, not counted in a part, the total or the exit code.
//     gf4n-om-fin:    mixed CTA, 8 tokens per block, some empty, the last block part-filled: empty tokens NaN in
//                     gf4n and Om, every other token gf4n == Om with no sentinel left, the 8 slots past n_tok untouched by gf4n.
//     gf4n-om-cap:    the window cap on one list: 4102 cells: gf4n == Om; 4103 cells (one more, NaN poison): gf4n refused
//                     with out untouched, and Om at 4103 cells gives the bits of gf4n at 4102. An oracle and guard check of the cap, not
//                     the selector (which form runs above the cap is not in this test).
//   hip-qsa-tok-d0 ABS_BACKEND_DIR [--part rank|tdz5|nonfin|fault|guards|gf4n|gf4n-fin|gf4n-guards|gf4n-om|gf4n-om-fin|gf4n-om-cap]
//                              (an absolute path, checked as text before anything is loaded; one --part at most; else exit 2)
//   Lines: PASS / FAIL / INVALID per check, "part P: p passed, f failed, i invalid", the last line "hip-qsa-tok-d0: OK|FAIL|INVALID
//   (p passed, f failed, i invalid)"; exit 0 = every check passed, 1 = a FAIL, 2 = INVALID and no FAIL (or a usage error).
//   Before any part: the device premise (hip-fixture-verdict.h): the backend's device, by a property query, is gfx1103 with wave size
//   32, else the run is INVALID (exit 2) and no part runs.
//   hip-qsa-tok-d0 --self-check   (host only, no device: the inputs and the host model of the contract against the oracle, the tdz5
//                                 statements, the fault word of each fault case in the host model, the verdicts of the gf4n poison,
//                                 non-cell, gf4n-fin and gf4n-om cap checks on host-made requests)
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "hip-fixture-verdict.h"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <initializer_list>
#include <string>
#include <utility>
#include <vector>

namespace {

constexpr int32_t FAULT_RANGE  = 1;
constexpr int32_t FAULT_MEMBER = 8;
constexpr int32_t FAULT_TAIL   = 16;
constexpr int32_t FAULT_EMPTY  = 64;
constexpr int32_t FAULT_ROWS   = 128;
constexpr int32_t FILL         = 0x5E5E5E5E; // the outputs are filled with the byte 0x5E before a request

typedef const char * (*device_arch_fn)(ggml_backend_t, char * arch, size_t n, int * warp_size);
typedef const char * (*dz_build_fn)(ggml_backend_t, int64_t, int64_t, const ggml_tensor *, const ggml_tensor *, const ggml_tensor *,
                                    ggml_tensor *, ggml_tensor *, ggml_tensor *, int, float *);
dz_build_fn g_build = nullptr;

int g_pass = 0;
int g_fail = 0;
int g_invalid = 0;

void check(bool ok, const char * what, const std::string & detail = "") {
    printf("%s %s%s%s\n", ok ? "PASS" : "FAIL", what, detail.empty() ? "" : ": ", detail.c_str());
    (ok ? g_pass : g_fail)++;
}

// set by the self-check only: check_on appends the verdict of each line ('P', 'F', 'I') here and does not print or count it
std::string * g_rec = nullptr;

// one check line: INVALID when its evidence is missing (miss: why; ok is not called, nothing is compared), else PASS / FAIL by ok
void check_on(const std::string & miss, const std::string & what, const std::function<bool(std::string &)> & ok) {
    if (!miss.empty()) {
        if (g_rec) {
            *g_rec += 'I';
            return;
        }
        printf("INVALID %s: %s\n", what.c_str(), miss.c_str());
        g_invalid++;
        return;
    }
    std::string d;
    const bool r = ok(d);
    if (g_rec) {
        *g_rec += r ? 'P' : 'F';
        return;
    }
    check(r, what.c_str(), d);
}

// a report-only line: no verdict, not counted in a part, the total or the exit code
void info(const std::string & what, const std::string & text) {
    printf("INFO %s: %s\n", what.c_str(), text.c_str());
}

// the first missing evidence of several requests, or ""
std::string first_miss(std::initializer_list<std::string> m) {
    for (const std::string & x : m) {
        if (!x.empty()) {
            return x;
        }
    }
    return "";
}

// the backend dir must be an absolute path (checked as text before anything is loaded)
bool backend_dir_ok(const char * dir) {
    return dir != nullptr && dir[0] == '/';
}

// the inputs of one ubatch of one owner and what each token must get
struct fixture {
    std::string name;
    int kpool  = 4;
    int n_tail = 3;
    int n_top  = 512;
    int n_kv   = 0;
    int n_pack = 2304;
    int n_tok  = 0;
    std::vector<int32_t> pool;  // [n_pool][kpool]
    std::vector<int32_t> range; // [n_tok][2]
    std::vector<int32_t> tail;  // [n_tok][n_tail]
    std::vector<std::vector<int32_t>> want;  // the list of each token
    std::vector<int32_t> want_fault;
    std::vector<std::vector<int32_t>> pos;   // the positions of the list of each token (the two-layout check)
    int n_pool() const { return (int) (pool.size() / kpool); }
};

// a cell of the owner: its position and its cell in the window
struct pc {
    int pos;
    int cell;
};

// The inputs as llama-memory-hybrid-idx makes them for one owner whose cells (retained and the ubatch's) are `cells`; the ubatch is
// the last n_tok ranks. The pool table holds n_before pools of other sequences, the owner's complete pools, then n_after pools of
// other sequences; their members are `foreign` cells (cycled) or, with poison, values no token may read.
fixture make(const std::string & name, std::vector<pc> cells, int n_tok, int n_kv, int n_before, int n_after, const std::vector<int32_t> & foreign,
        int n_top = 512) {
    fixture f;
    f.name  = name;
    f.n_kv  = n_kv;
    f.n_tok = n_tok;
    f.n_top = n_top;
    std::sort(cells.begin(), cells.end(), [](const pc & a, const pc & b) { return a.pos != b.pos ? a.pos < b.pos : a.cell < b.cell; });
    const int n = (int) cells.size();
    const int n_own = n / f.kpool;
    size_t fi = 0;
    const auto other = [&]() { const int32_t x = foreign.empty() ? -1 : foreign[fi % foreign.size()]; ++fi; return x; };
    for (int p = 0; p < n_before; ++p) {
        for (int m = 0; m < f.kpool; ++m) {
            f.pool.push_back(other());
        }
    }
    for (int j = 0; j < n_own; ++j) {
        for (int m = 0; m < f.kpool; ++m) {
            f.pool.push_back(cells[f.kpool*j + m].cell);
        }
    }
    for (int p = 0; p < n_after; ++p) {
        for (int m = 0; m < f.kpool; ++m) {
            f.pool.push_back(other());
        }
    }
    for (int i = 0; i < n_tok; ++i) {
        const int r = n - n_tok + i;
        f.range.push_back(n_before);
        f.range.push_back(std::min(n_own, (r + 1) / f.kpool));
        const int nt = (r + 1) % f.kpool;
        for (int k = 0; k < f.n_tail; ++k) {
            f.tail.push_back(k < nt ? cells[r - k].cell : n_kv);
        }
    }
    return f;
}

// the oracle: from the (position, cell) pairs alone
void expect(fixture & f, std::vector<pc> cells) {
    std::sort(cells.begin(), cells.end(), [](const pc & a, const pc & b) { return a.pos != b.pos ? a.pos < b.pos : a.cell < b.cell; });
    const int n = (int) cells.size();
    f.want.assign(f.n_tok, {});
    f.pos.assign(f.n_tok, {});
    f.want_fault.assign(f.n_tok, 0);
    for (int i = 0; i < f.n_tok; ++i) {
        const int r = n - f.n_tok + i;
        std::vector<int> ranks;
        if ((r + 1) / f.kpool <= f.n_top) {
            for (int x = 0; x <= r; ++x) {
                ranks.push_back(x);
            }
        } else {
            f.want_fault[i] = FAULT_ROWS;
            for (int x = 0; x < f.kpool*f.n_top; ++x) {
                ranks.push_back(x);
            }
            for (int x = r - (r + 1) % f.kpool + 1; x <= r; ++x) {
                ranks.push_back(x);
            }
        }
        for (int x : ranks) {
            f.want[i].push_back(cells[x].cell);
            f.pos[i].push_back(cells[x].pos);
        }
    }
}

// the host model of the dz contract (qwen4-qsa-tok-d0.cuh) from the inputs: rows, n_t and fault of every token
struct out {
    std::vector<int32_t> rows, n_t, fault;
};

out model(const fixture & f) {
    out o;
    o.rows.assign((size_t) f.n_tok*f.n_pack, -1);
    o.n_t.assign(f.n_tok, 0);
    o.fault.assign(f.n_tok, 0);
    const int64_t np = f.n_pool();
    for (int t = 0; t < f.n_tok; ++t) {
        const int64_t p0 = f.range[2*t], nv = f.range[2*t + 1], pe = p0 + nv;
        const int64_t lo = std::min(std::max<int64_t>(p0, 0), np), hi = std::min(std::max<int64_t>(pe, lo), np);
        int fl = (p0 < 0 || nv < 0 || pe > np) ? FAULT_RANGE : 0;
        int64_t end = hi;
        if (hi - lo > f.n_top) {
            fl |= FAULT_ROWS;
            end = lo + f.n_top;
        }
        std::vector<int32_t> l;
        for (int64_t p = lo; p < end; ++p) {
            int cnt = 0;
            for (int m = 0; m < f.kpool; ++m) {
                const int32_t x = f.pool[p*f.kpool + m];
                if (x >= 0 && x < f.n_kv) {
                    l.push_back(x);
                    ++cnt;
                }
            }
            fl |= cnt < f.kpool ? FAULT_MEMBER : 0;
        }
        int n_live = 0, n_sent = 0;
        bool prefix = true;
        for (int k = 0; k < f.n_tail; ++k) {
            const int32_t x = f.tail[(size_t) t*f.n_tail + k];
            const bool live = x >= 0 && x < f.n_kv;
            n_live += live;
            n_sent += x == f.n_kv;
            prefix &= !live || k == n_live - 1;
        }
        for (int k = f.n_tail - 1; k >= 0; --k) {
            const int32_t x = f.tail[(size_t) t*f.n_tail + k];
            if (x >= 0 && x < f.n_kv) {
                l.push_back(x);
            }
        }
        fl |= (n_live + n_sent != f.n_tail || !prefix) ? FAULT_TAIL : 0;
        fl |= l.empty() ? FAULT_EMPTY : 0;
        std::copy(l.begin(), l.end(), o.rows.begin() + (size_t) t*f.n_pack);
        o.n_t[t]   = (int32_t) l.size();
        o.fault[t] = fl;
    }
    return o;
}

// the result of one request through the hook
struct run_res {
    bool alloc = false, asked = false, read = false;
    const char * why = "not asked";
    size_t n_rows = 0, n_tok = 0;  // the output lengths of the request (rows n_pack * n_tok, n_t and fault n_tok)
    out o;
};

// why the evidence of a request is missing (nothing may be compared then), or ""
std::string ev(const run_res & r) {
    if (!r.alloc || !r.asked || !r.read) {
        return !r.alloc ? "no device buffer for the request" : !r.asked ? "the hook was not called" : "the outputs were not read back";
    }
    if (r.o.rows.size() != r.n_rows || r.o.n_t.size() != r.n_tok || r.o.fault.size() != r.n_tok) {
        return "an output has another length than the request";
    }
    return "";
}

struct req {
    int64_t n_kv_over = -1;  // another n_kv than the fixture's
    int64_t n_top_over = -1;
    int64_t n_pack_over = -1;
    int kpool_over = -1;
    int n_tail_over = -1;
    size_t pool_off = 0;      // bytes: a pool table view that is not 16-byte aligned
    bool no_range = false;
};

run_res run(ggml_backend_t be, const fixture & f, const req & q = req()) {
    run_res res;
    const int kpool  = q.kpool_over >= 0 ? q.kpool_over : f.kpool;
    const int n_tail = q.n_tail_over >= 0 ? q.n_tail_over : f.n_tail;
    const int64_t n_pack = q.n_pack_over >= 0 ? q.n_pack_over : f.n_pack;
    res.n_rows = (size_t) n_pack*f.n_tok;
    res.n_tok  = (size_t) f.n_tok;
    const int64_t n_pool = (int64_t) f.pool.size() / kpool;
    ggml_init_params ip = { ggml_tensor_overhead()*16, nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * pr  = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 2, f.n_tok);
    ggml_tensor * plb = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, kpool*std::max<int64_t>(n_pool, 1) + 4);
    ggml_tensor * pl  = ggml_view_2d(ctx, plb, kpool, n_pool, (size_t) kpool*4, q.pool_off);
    ggml_tensor * tl  = n_tail > 0 ? ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_tail, f.n_tok) : nullptr;
    ggml_tensor * rw  = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_pack, f.n_tok);
    ggml_tensor * nt  = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, f.n_tok);
    ggml_tensor * ft  = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, f.n_tok);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
    if (!buf) {
        ggml_free(ctx);
        return res;
    }
    res.alloc = true;
    if (f.n_tok > 0) {
        ggml_backend_tensor_set(pr, f.range.data(), 0, ggml_nbytes(pr));
    }
    if (n_pool > 0) {
        ggml_backend_tensor_set(pl, f.pool.data(), 0, ggml_nbytes(pl));
    }
    if (tl && f.n_tok > 0) {
        std::vector<int32_t> tv((size_t) n_tail*f.n_tok, f.n_kv);
        for (int t = 0; t < f.n_tok; ++t) {
            for (int k = 0; k < std::min(n_tail, f.n_tail); ++k) {
                tv[(size_t) t*n_tail + k] = f.tail[(size_t) t*f.n_tail + k];
            }
        }
        ggml_backend_tensor_set(tl, tv.data(), 0, ggml_nbytes(tl));
    }
    for (ggml_tensor * t : { rw, nt, ft }) {
        if (ggml_nbytes(t) > 0) {
            ggml_backend_tensor_memset(t, 0x5E, 0, ggml_nbytes(t));
        }
    }
    res.asked = true;
    res.why = g_build(be, q.n_kv_over >= 0 ? q.n_kv_over : f.n_kv, q.n_top_over >= 0 ? q.n_top_over : f.n_top, q.no_range ? nullptr : pr, pl, tl,
                      rw, nt, ft, 0, nullptr);
    ggml_backend_synchronize(be);
    res.o.rows.resize((size_t) n_pack*f.n_tok);
    res.o.n_t.resize(f.n_tok);
    res.o.fault.resize(f.n_tok);
    if (f.n_tok > 0) {
        ggml_backend_tensor_get(rw, res.o.rows.data(), 0, ggml_nbytes(rw));
        ggml_backend_tensor_get(nt, res.o.n_t.data(), 0, ggml_nbytes(nt));
        ggml_backend_tensor_get(ft, res.o.fault.data(), 0, ggml_nbytes(ft));
    }
    res.read = true;
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return res;
}

// the oracle's list, n_t and fault of token t against an output; "" when equal
std::string diff_token(const fixture & f, const out & o, int t) {
    const auto & w = f.want[t];
    char b[256];
    if (o.n_t[t] != (int32_t) w.size()) {
        snprintf(b, sizeof(b), "token %d: n_t %d, want %zu", t, o.n_t[t], w.size());
        return b;
    }
    if (o.fault[t] != f.want_fault[t]) {
        snprintf(b, sizeof(b), "token %d: fault %d, want %d", t, o.fault[t], f.want_fault[t]);
        return b;
    }
    for (int j = 0; j < f.n_pack; ++j) {
        const int32_t x = o.rows[(size_t) t*f.n_pack + j], y = j < (int) w.size() ? w[j] : -1;
        if (x != y) {
            snprintf(b, sizeof(b), "token %d: entry %d is %d, want %d", t, j, x, y);
            return b;
        }
    }
    return "";
}

std::string diff_all(const fixture & f, const out & o, int skip = -1) {
    for (int t = 0; t < f.n_tok; ++t) {
        if (t != skip) {
            const std::string d = diff_token(f, o, t);
            if (!d.empty()) {
                return d;
            }
        }
    }
    return "";
}

std::string diff_out(const out & a, const out & b) {
    if (a.rows != b.rows) {
        return "rows differ";
    }
    if (a.n_t != b.n_t) {
        return "n_t differ";
    }
    if (a.fault != b.fault) {
        return "fault differ";
    }
    return "";
}

// --------------------------------------------------------------------------------------------------- fixtures
std::vector<pc> seq(int n, const std::function<int(int)> & cell_of, const std::function<int(int)> & pos_of = [](int i) { return i; }) {
    std::vector<pc> v;
    for (int i = 0; i < n; ++i) {
        v.push_back({ pos_of(i), cell_of(i) });
    }
    return v;
}

std::vector<int32_t> cells_not_in(const std::vector<pc> & own, int n_kv) {
    std::vector<char> used(n_kv, 0);
    for (const pc & x : own) {
        if (x.cell >= 0 && x.cell < n_kv) {
            used[x.cell] = 1;
        }
    }
    std::vector<int32_t> v;
    for (int c = 0; c < n_kv; ++c) {
        if (!used[c]) {
            v.push_back(c);
        }
    }
    return v;
}

fixture fx(const std::string & name, const std::vector<pc> & cells, int n_tok, int n_kv, int n_before, int n_after, int n_top = 512) {
    fixture f = make(name, cells, n_tok, n_kv, n_before, n_after, cells_not_in(cells, n_kv), n_top);
    expect(f, cells);
    return f;
}

std::vector<fixture> fixtures_rank() {
    std::vector<fixture> v;
    v.push_back(fx("rising", seq(40, [](int i) { return i; }), 8, 64, 0, 0));
    v.push_back(fx("not rising, p0 > 0", seq(50, [](int i) { return (37*i + 11) % 97; }), 6, 97, 5, 3));
    // retained {0, 3}: the token at 3 has rank 1 (two tail rows, no pool); the ubatch is positions 3 .. 8
    v.push_back(fx("retained {0, 3}", { { 0, 5 }, { 3, 2 }, { 4, 9 }, { 5, 0 }, { 6, 7 }, { 7, 1 }, { 8, 4 } }, 6, 16, 1, 1));
    v.push_back(fx("retained {0, 2, 3} and a jump", { { 0, 3 }, { 2, 6 }, { 3, 1 }, { 9, 12 }, { 10, 0 }, { 11, 15 }, { 12, 8 }, { 13, 4 } }, 5, 20, 2, 0));
    v.push_back(fx("1024-token ubatch", seq(2000, [](int i) { return (i % 2 == 0) ? 2*i : 4095 - 2*(i/2); }), 1024, 4096, 7, 9));
    return v;
}

struct tdz5 {
    const char * name;
    int full, tail, T;
    int last_rank, last_pools, n_rows;  // the statement of the case, and the rows past n_top
};
const tdz5 TDZ5[] = {
    { "512 full pools + 0 tail, T 8",  512, 0,    8, 2055, 514,   5 },
    { "511 full pools + 0 tail, T 5",  511, 0,    5, 2048, 512,   0 },
    { "511 full pools + 3 tail, T 5",  511, 3,    5, 2051, 513,   1 },
    { "1024 piece from 1500 retained", 375, 0, 1024, 2523, 631, 473 },
};

fixture fixture_tdz5(const tdz5 & c) {
    const int n = 4*c.full + c.tail + c.T;
    // cells in blocks of 64 out of order, foreign cells in between
    auto cells = seq(n, [](int i) { return 2*((i / 64 * 37) % 64*64 + i % 64) + 1; });
    const int n_kv = 2*64*64 + 2;
    return fx(c.name, cells, c.T, n_kv, 3, 2);
}

} // namespace

// --------------------------------------------------------------------------------------------------- parts
static void part_rank(ggml_backend_t be) {
    for (const fixture & f : fixtures_rank()) {
        const run_res r = run(be, f);
        check_on(ev(r), "rank " + f.name + ": taken", [&](std::string & d) { d = r.why ? r.why : ""; return r.why == nullptr; });
        check_on(ev(r), "rank " + f.name + ": every list == oracle", [&](std::string & d) {
            d = r.why ? std::string("not taken: ") + r.why : diff_all(f, r.o);
            return d.empty();
        });
    }
    // the same positions in two physical layouts: the lists differ in cells, not in positions
    const auto a = seq(24, [](int i) { return i; });
    const auto b = seq(24, [](int i) { return 23 - i; });
    const fixture fa = fx("layout a", a, 5, 32, 0, 0), fb = fx("layout b", b, 5, 32, 0, 0);
    const run_res ra = run(be, fa), rb = run(be, fb);
    check_on(first_miss({ ev(ra), ev(rb) }), "rank two layouts: equal lists of positions, other cells", [&](std::string &) {
        bool same_pos = ra.why == nullptr && rb.why == nullptr;
        for (int t = 0; same_pos && t < fa.n_tok; ++t) {
            std::vector<int> pa, pb;
            // a length from the device is checked before it bounds an index
            same_pos = ra.o.n_t[t] >= 0 && ra.o.n_t[t] <= fa.n_pack && ra.o.n_t[t] == rb.o.n_t[t];
            for (int j = 0; same_pos && j < ra.o.n_t[t]; ++j) {
                const int ca = ra.o.rows[(size_t) t*fa.n_pack + j], cb = rb.o.rows[(size_t) t*fb.n_pack + j];
                pa.push_back(ca >= 0 && ca < 24 ? ca : -1);       // layout a: cell c holds position c
                pb.push_back(cb >= 0 && cb < 24 ? 23 - cb : -1);  // layout b: cell c holds position 23 - c
            }
            same_pos = same_pos && pa == pb && pa == fa.pos[t] && ra.o.rows != rb.o.rows;
        }
        return same_pos && diff_all(fa, ra.o).empty() && diff_all(fb, rb.o).empty();
    });
}

static void part_tdz5(ggml_backend_t be) {
    for (const tdz5 & c : TDZ5) {
        const fixture f = fixture_tdz5(c);
        const run_res r = run(be, f);
        const std::string tag = std::string("tdz5 ") + c.name;
        check_on(ev(r), tag + ": taken", [&](std::string & d) { d = r.why ? r.why : ""; return r.why == nullptr; });
        check_on(ev(r), tag + ": ROWS on the last rows", [&](std::string & d) {
            if (r.why != nullptr) {
                d = std::string("not taken: ") + r.why;
                return false;
            }
            int n_rows = 0, first = -1;
            for (int t = 0; t < f.n_tok; ++t) {
                if (r.o.fault[t] & FAULT_ROWS) {
                    n_rows++;
                    first = first < 0 ? t : first;
                }
            }
            char b[160];
            snprintf(b, sizeof(b), "%d rows with ROWS (want %d), the first at token %d", n_rows, c.n_rows, first);
            d = b;
            return n_rows == c.n_rows && (n_rows == 0 || first == f.n_tok - c.n_rows);
        });
        check_on(ev(r), tag + ": every list == oracle", [&](std::string & d) {
            d = r.why ? std::string("not taken: ") + r.why : diff_all(f, r.o);
            return d.empty();
        });
    }
}

static void part_nonfin(ggml_backend_t be) {
    // (d): ranks 0 .. 7 of the owner after 6 pools of another sequence: nv 0 with live tails (ranks 0 .. 2), then nv 1, 2
    {
        const auto cells = seq(8, [](int i) { return 10 + 3*i; });
        const fixture f = fx("nv 0 / small, p0 6", cells, 8, 40, 6, 1);
        const run_res r = run(be, f);
        check_on(ev(r), "nonfin (d) nv = 0 with a live tail, p0 6", [&](std::string & d) {
            d = r.why ? r.why : diff_all(f, r.o);
            return r.why == nullptr && d.empty() && f.range[1] == 0 && f.range[3] == 0 && f.range[5] == 0 && f.range[0] == 6;
        });
    }
    // (d): nv < n_top and nv = n_top: ranks 396 .. 403 (nv 99 .. 101) with n_top 100: the last rows see 101 > 100 pools
    {
        const auto cells = seq(404, [](int i) { return 1 + 2*i; });
        const fixture f = fx("nv < n_top, = n_top, = n_top + 1", cells, 8, 820, 4, 4, 100);
        const run_res r = run(be, f);
        int n_eq = 0, n_over = 0;
        for (int t = 0; t < f.n_tok; ++t) {
            n_eq   += f.range[2*t + 1] == 100;
            n_over += f.range[2*t + 1] == 101;
        }
        check_on(ev(r), "nonfin (d) nv < n_top, = n_top, past n_top (ROWS), p0 4", [&](std::string & d) {
            const std::string dd = r.why ? r.why : diff_all(f, r.o);
            char b[96];
            snprintf(b, sizeof(b), "%d rows at n_top, %d past it; ", n_eq, n_over);
            d = b + dd;
            return r.why == nullptr && dd.empty() && n_eq == 4 && n_over == 1;
        });
    }
    // (e): poison in every pool no token sees (before p0 and after the owner's pools): the lists do not change
    {
        const auto cells = seq(300, [](int i) { return (11*i + 3) % 301; });
        fixture clean = fx("poison clean", cells, 8, 301, 9, 9);
        const std::vector<int32_t> poison = { -1, 301, INT_MIN, INT_MAX, cells[5].cell, cells[299].cell, 300, 0 };
        fixture pz = make("poison", cells, 8, 301, 9, 9, poison);
        expect(pz, cells);
        const run_res rc = run(be, clean), rp = run(be, pz);
        check_on(first_miss({ ev(rc), ev(rp) }), "nonfin (e) poison in the pools no token sees changes no list", [&](std::string & d) {
            d = rc.why ? rc.why : rp.why ? rp.why : !diff_all(clean, rc.o).empty() ? diff_all(clean, rc.o) : diff_out(rc.o, rp.o);
            return rc.why == nullptr && rp.why == nullptr && d.empty() && pz.pool != clean.pool;
        });
    }
}

namespace {

// the fault part: one token of an 8-token ubatch at a time
struct fault_case {
    const char * name;
    int          tok;
    int32_t      want;
    std::function<void(fixture &, int)> edit;
};

fixture fault_base() {
    // 60 cells, the ubatch = ranks 52 .. 59 (tokens 0 .. 7: nv 13, 13, 13, 14, 14, 14, 14, 15; live tails 1, 2, 3, 0, 1, 2, 3, 0), 2 pools
    // of other sequences before the owner's 15 and 2 after (n_pool 19), n_top 15 (no token past it)
    return fx("fault base", seq(60, [](int i) { return (11*i + 5) % 67; }), 8, 67, 2, 2, 15);
}

std::vector<fault_case> fault_cases() {
    return {
        { "p0 < 0",                     2, FAULT_RANGE,  [](fixture & f, int t) { f.range[2*t] = -1; } },
        { "nv < 0",                     2, FAULT_RANGE,  [](fixture & f, int t) { f.range[2*t + 1] = -1; } },
        { "p0 + nv past the table",     2, FAULT_RANGE,  [](fixture & f, int t) { f.range[2*t] = f.n_pool() - 2; f.range[2*t + 1] = 3; } },
        { "p0, nv near INT_MAX",        2, FAULT_RANGE,  [](fixture & f, int t) { f.range[2*t] = INT_MAX; f.range[2*t + 1] = INT_MAX; } },
        { "p0 INT_MIN, nv INT_MAX",     2, FAULT_RANGE,  [](fixture & f, int t) { f.range[2*t] = INT_MIN; f.range[2*t + 1] = INT_MAX; } },
        // pool 16 (the owner's last) is seen by token 7 only
        { "member -1",                  7, FAULT_MEMBER, [](fixture & f, int) { f.pool[16*f.kpool + 2] = -1; } },
        { "member n_kv",                7, FAULT_MEMBER, [](fixture & f, int) { f.pool[16*f.kpool + 0] = f.n_kv; } },
        { "member INT_MIN",             7, FAULT_MEMBER, [](fixture & f, int) { f.pool[16*f.kpool + 3] = INT_MIN; } },
        { "tail slot -1",               2, FAULT_TAIL,   [](fixture & f, int t) { f.tail[(size_t) t*f.n_tail + 2] = -1; } },
        { "tail slot past n_kv",        2, FAULT_TAIL,   [](fixture & f, int t) { f.tail[(size_t) t*f.n_tail + 2] = f.n_kv + 1; } },
        { "tail cell after a sentinel", 2, FAULT_TAIL,   [](fixture & f, int t) { f.tail[(size_t) t*f.n_tail + 0] = f.n_kv; f.tail[(size_t) t*f.n_tail + 1] = 0; } },
        { "no pool, no live tail",      3, FAULT_EMPTY,  [](fixture & f, int t) { f.range[2*t + 1] = 0; } },
        { "nv = n_top + 1",             2, FAULT_ROWS,   [](fixture & f, int t) { f.range[2*t + 1] = 16; } },
    };
}

} // namespace

static void part_fault(ggml_backend_t be) {
    const fixture base = fault_base();
    for (const fault_case & c : fault_cases()) {
        fixture f = base;
        c.edit(f, c.tok);
        const out m = model(f);
        const run_res r = run(be, f);
        check_on(ev(r), std::string("fault ") + c.name, [&](std::string & dd) {
            std::string d = r.why ? r.why : diff_out(r.o, m);
            if (d.empty() && m.fault[c.tok] != c.want) {
                d = "host model fault " + std::to_string(m.fault[c.tok]) + ", want " + std::to_string(c.want);
            }
            if (d.empty()) {
                d = diff_all(f, r.o, c.tok);
            }
            bool safe = r.why == nullptr;
            for (int x = 0; safe && x < f.n_tok; ++x) {
                for (int j = 0; j < f.n_pack; ++j) {
                    const int32_t v = r.o.rows[(size_t) x*f.n_pack + j];
                    safe &= j < r.o.n_t[x] ? (v >= 0 && v < f.n_kv) : v == -1;
                }
            }
            dd = d.empty() && !safe ? "an entry outside the window" : d;
            return r.why == nullptr && d.empty() && safe && r.o.fault[c.tok] == c.want;
        });
    }
}

static void part_guards(ggml_backend_t be) {
    // short lists (each token sees 1 pool), so that a launch past a limit would still stay in bounds
    const auto cells = seq(8, [](int i) { return i; });
    const fixture f = fx("guards", cells, 4, 16, 0, 0);
    struct gc {
        const char * name;
        const char * reason;
        req q;
        bool tokens;
    };
    req cap;
    cap.n_pack_over = 2050;   // 4*512 + 3 = 2051 entries would be needed by a longest list
    req kp5;
    kp5.kpool_over = 5;
    req nt33;
    nt33.n_tail_over = 33;
    req al;
    al.pool_off = 4;
    req nr;
    nr.no_range = true;
    const gc cases[] = {
        { "list capacity",           "list capacity",            cap,  true  },
        { "kpool 5",                 "kpool out of [1, 4]",      kp5,  true  },
        { "n_tail 33",               "n_tail > 32",              nt33, true  },
        { "pool table not aligned",  "not 16-byte aligned",      al,   false },
        { "no pool range",           "are needed",               nr,   true  },
    };
    for (const gc & c : cases) {
        fixture g = f;
        if (!c.tokens) {
            g.n_tok = 0;
            g.range.clear();
            g.tail.clear();
        }
        if (c.q.kpool_over == 5) {
            g.pool.resize(g.pool.size() / 4 * 5, 0);  // 10 pools of 5 members, cells 0 .. 7 and 0
        }
        const run_res r = run(be, g, c.q);
        check_on(ev(r), std::string("guards ") + c.name + ": refused, outputs untouched", [&](std::string & d) {
            bool untouched = true;
            for (int32_t x : r.o.rows) untouched &= x == FILL;
            for (int32_t x : r.o.n_t) untouched &= x == FILL;
            for (int32_t x : r.o.fault) untouched &= x == FILL;
            d = r.why ? r.why : "taken";
            return r.why != nullptr && std::strstr(r.why, c.reason) != nullptr && untouched;
        });
    }
    fixture z = f;
    z.n_tok = 0;
    z.range.clear();
    z.tail.clear();
    const run_res r = run(be, z);
    check_on(ev(r), "guards 0 tokens: taken", [&](std::string & d) { d = r.why ? r.why : ""; return r.why == nullptr; });
}

// --------------------------------------------------------------------------------------------------- gf4n
namespace {

typedef const char * (*gf4n_fn)(ggml_backend_t, const ggml_tensor *, const ggml_tensor *, const ggml_tensor *, const ggml_tensor *,
                                const ggml_tensor *, ggml_tensor *, float, int, float *);
gf4n_fn g_gf4n = nullptr;

// K5a's test-only proc: form QWEN4_QSA_TOK_FORM_OM (0) is the oracle Om
typedef const char * (*attn_fn)(ggml_backend_t, int, float, const ggml_tensor *, const ggml_tensor *, const ggml_tensor *, const ggml_tensor *,
                                const ggml_tensor *, ggml_tensor *, int, float *);
attn_fn g_attn = nullptr;
constexpr int FORM_OM = 0;

constexpr uint32_t SENTINEL = 0x5EED5EEDu; // not NaN, not +-0: an output value gf4n never wrote
constexpr int      ROW_B    = 272;         // Q8_0 bytes of one KV head of a cell
constexpr int      CELL_B   = 544;
constexpr int      TOK_F    = 16*256;      // floats of one token of q / out

uint32_t fbits(float x) {
    uint32_t u;
    std::memcpy(&u, &x, 4);
    return u;
}

struct rng {
    uint64_t s;
    uint64_t next() {
        s += 0x9E3779B97F4A7C15ull;
        uint64_t z = s;
        z = (z ^ (z >> 30))*0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27))*0x94D049BB133111EBull;
        return z ^ (z >> 31);
    }
    int below(int n) { return (int) (next() % (uint64_t) n); }
    float uni() { return (float) (next() >> 40)/(float) (1 << 24); }
};

// one gf4n call: q [n_tok][16][256], K / V Q8_0 windows of n_kv cells, the own lists rows [n_tok][n_pack] and n_t
struct gfx {
    int n_tok  = 0;
    int n_kv   = 0;
    int n_pack = 2304;
    float scale = 0.0625f;
    std::vector<float>   q;
    std::vector<uint8_t> k, v;
    std::vector<int32_t> rows, n_t;
};

// f16 bits of x (x a small normal value: the scale of a Q8_0 block)
uint16_t f16_bits(float x) {
    return ggml_fp32_to_fp16(x);
}

// poison: NaN scales; zero: every byte 0 (a +0 scale alone is not enough: RN_f16(q8 * +0) is -0 for q8 < 0, and the WMMA of gfx1103
// does not treat a -0 product like a +0 one)
void set_cell(gfx & f, int c, uint64_t seed, bool poison = false, bool zero = false) {
    rng r = { seed*0x100000001B3ull + (uint64_t) c };
    for (int kv = 0; kv < 2; ++kv) {
        uint8_t * cell = (kv == 0 ? f.k : f.v).data() + (size_t) c*CELL_B;
        for (int b = 0; b < CELL_B / 34; ++b) {
            uint8_t * blk = cell + 34*b;
            const uint16_t d = poison ? 0x7E00 : zero ? 0 : f16_bits(0.004f + 0.02f*r.uni());
            std::memcpy(blk, &d, 2);
            for (int i = 0; i < 32; ++i) {
                blk[2 + i] = zero ? 0 : (uint8_t) (int8_t) (r.below(255) - 127);
            }
        }
    }
}

gfx make_gf(int n_tok, int n_kv, uint64_t seed, int n_pack = 2304) {
    gfx f;
    f.n_tok  = n_tok;
    f.n_kv   = n_kv;
    f.n_pack = n_pack;
    rng r = { seed };
    f.q.resize((size_t) n_tok*TOK_F);
    for (float & x : f.q) {
        x = 4.0f*r.uni() - 2.0f;
    }
    f.k.assign((size_t) n_kv*CELL_B, 0);
    f.v.assign((size_t) n_kv*CELL_B, 0);
    for (int c = 0; c < n_kv; ++c) {
        set_cell(f, c, seed);
    }
    f.rows.assign((size_t) n_tok*n_pack, -1);
    f.n_t.assign(n_tok, 0);
    return f;
}

void set_list(gfx & f, int t, const std::vector<int32_t> & l) {
    std::copy(l.begin(), l.end(), f.rows.begin() + (size_t) t*f.n_pack);
    f.n_t[t] = (int32_t) l.size();
}

// a list of n cells in aligned runs of 4 (from distinct blocks of 4 cells, in a token's own random order): every full step is a fast step
std::vector<int32_t> runs_list(int n, int n_kv, rng & r) {
    if (n > n_kv / 4*4) {
        fprintf(stderr, "runs_list: %d cells from a window of %d\n", n, n_kv);
        std::abort();
    }
    std::vector<int32_t> blk(n_kv / 4);
    for (size_t i = 0; i < blk.size(); ++i) {
        blk[i] = (int32_t) i;
    }
    for (size_t i = blk.size(); i > 1; --i) {
        std::swap(blk[i - 1], blk[r.below((int) i)]);
    }
    std::vector<int32_t> l;
    for (int i = 0; (int) l.size() < n; ++i) {
        for (int j = 0; j < 4 && (int) l.size() < n; ++j) {
            l.push_back(4*blk[i] + j);
        }
    }
    return l;
}

struct gf_req {
    int  extra_cells = 0;     // K / V allocations with more cells than the window (poison past n_kv)
    int  n_head = 16;         // q / out heads (16 = the shape gf4n takes)
    bool f16 = false;         // K / V as F16 (gf4n takes Q8_0 only)
    bool om = false;          // also Om on the same inputs, into its own output
};

struct gf_res {
    bool alloc = false, asked = false, read = false, om_asked = false, om_read = false;
    size_t n_out = 0;         // the length of each output of the request: (n_tok + 8) * n_head * 256
    const char * why = "not asked";
    std::vector<float> out;   // [n_tok + 8][n_head][256]: the 8 token slots past n_tok are not an output
    const char * om_why = "not asked";
    std::vector<float> om;    // Om, the same layout
};

// why the evidence of the Om reference of a request is missing, or "": its output alone (a check that reads no gf4n output of the
// request needs no gf4n evidence). Om refusing is a missing reference, not a result of gf4n.
std::string om_ev(const gf_res & r) {
    if (!r.alloc) {
        return "no device buffer for the request";
    }
    if (!r.om_asked || !r.om_read || r.n_out == 0 || r.om.size() != r.n_out) {
        return "the Om output was not read back with the length of the request";
    }
    if (r.om_why != nullptr) {
        return std::string("the reference Om refused: ") + r.om_why;
    }
    return "";
}

// why the evidence of a gf4n request (and of its Om reference when om) is missing, or "": nothing may be compared then
std::string gf_ev(const gf_res & r, bool om = false) {
    if (!r.alloc) {
        return "no device buffer for the request";
    }
    if (!r.asked || !r.read || r.n_out == 0 || r.out.size() != r.n_out) {
        return "the gf4n output was not read back with the length of the request";
    }
    return om ? om_ev(r) : "";
}

gf_res gf_run(ggml_backend_t be, const gfx & f, const gf_req & rq = gf_req()) {
    gf_res res;
    const int nh = rq.n_head;
    res.n_out = (size_t) (f.n_tok + 8)*nh*256;
    const int nc = f.n_kv + rq.extra_cells;
    ggml_init_params ip = { ggml_tensor_overhead()*16, nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    const ggml_type kt = rq.f16 ? GGML_TYPE_F16 : GGML_TYPE_Q8_0;
    ggml_tensor * q   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 256, nh, f.n_tok);
    ggml_tensor * kb  = ggml_new_tensor_3d(ctx, kt, 256, 2, std::max(nc, 1));
    ggml_tensor * vb  = ggml_new_tensor_3d(ctx, kt, 256, 2, std::max(nc, 1));
    ggml_tensor * k   = ggml_view_3d(ctx, kb, 256, 2, f.n_kv, kb->nb[1], kb->nb[2], 0);
    ggml_tensor * v   = ggml_view_3d(ctx, vb, 256, 2, f.n_kv, vb->nb[1], vb->nb[2], 0);
    ggml_tensor * rw  = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, f.n_pack, f.n_tok);
    ggml_tensor * nt  = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, f.n_tok);
    ggml_tensor * ob  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 256, nh, f.n_tok + 8);
    ggml_tensor * out = ggml_view_3d(ctx, ob, 256, nh, f.n_tok, ob->nb[1], ob->nb[2], 0);
    ggml_tensor * ob2 = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 256, nh, f.n_tok + 8);
    ggml_tensor * out2 = ggml_view_3d(ctx, ob2, 256, nh, f.n_tok, ob2->nb[1], ob2->nb[2], 0);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
    if (!buf) {
        ggml_free(ctx);
        return res;
    }
    res.alloc = true;
    if (f.n_tok > 0) {
        std::vector<float> qv((size_t) f.n_tok*nh*256);
        for (int t = 0; t < f.n_tok; ++t) {
            std::memcpy(qv.data() + (size_t) t*nh*256, f.q.data() + (size_t) t*TOK_F, sizeof(float)*256*std::min(nh, 16));
        }
        ggml_backend_tensor_set(q, qv.data(), 0, ggml_nbytes(q));
        ggml_backend_tensor_set(rw, f.rows.data(), 0, ggml_nbytes(rw));
        ggml_backend_tensor_set(nt, f.n_t.data(), 0, ggml_nbytes(nt));
    }
    // K / V: the window, then poison cells (NaN scales) past it; F16: the same bytes (a refusal test only)
    std::vector<uint8_t> kw(ggml_nbytes(kb), 0), vw(ggml_nbytes(vb), 0);
    std::memcpy(kw.data(), f.k.data(), std::min(kw.size(), f.k.size()));
    std::memcpy(vw.data(), f.v.data(), std::min(vw.size(), f.v.size()));
    for (int c = f.n_kv; c < nc && !rq.f16; ++c) {
        for (int b = 0; b < CELL_B / 34; ++b) {
            const uint16_t nan = 0x7E00;
            std::memcpy(kw.data() + (size_t) c*CELL_B + 34*b, &nan, 2);
            std::memcpy(vw.data() + (size_t) c*CELL_B + 34*b, &nan, 2);
        }
    }
    ggml_backend_tensor_set(kb, kw.data(), 0, kw.size());
    ggml_backend_tensor_set(vb, vw.data(), 0, vw.size());
    {
        std::vector<uint32_t> s(ggml_nelements(ob), SENTINEL);
        ggml_backend_tensor_set(ob, s.data(), 0, ggml_nbytes(ob));
        ggml_backend_tensor_set(ob2, s.data(), 0, ggml_nbytes(ob2));
    }
    res.asked = true;
    res.why = g_gf4n(be, q, k, v, rw, nt, out, f.scale, 0, nullptr);
    if (rq.om) {
        res.om_asked = true;
        res.om_why = g_attn(be, FORM_OM, f.scale, q, k, v, rw, nt, out2, 0, nullptr);
    }
    ggml_backend_synchronize(be);
    res.out.resize(ggml_nelements(ob));
    ggml_backend_tensor_get(ob, res.out.data(), 0, ggml_nbytes(ob));
    res.read = true;
    if (rq.om) {
        res.om.resize(ggml_nelements(ob2));
        ggml_backend_tensor_get(ob2, res.om.data(), 0, ggml_nbytes(ob2));
        res.om_read = true;
    }
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return res;
}

// the missing evidence of a check of gf4n against Om: none when gf4n refused a request with its output read back (a refusal where a
// launch is expected is a FAIL of its own, whatever Om did), else that of gf4n and of Om
std::string om_miss(const gf_res & r) {
    if (gf_ev(r).empty() && r.why != nullptr) {
        return "";
    }
    return gf_ev(r, true);
}

// tokens whose values differ in bits (out of the n_tok outputs), and the first one; n_diff -1 when a side (or skip) is shorter than
// n_tok tokens: not compared, never equal
struct gf_cmp {
    int n_diff = 0, first = -1;
};
gf_cmp gf_compare(const std::vector<float> & a, const std::vector<float> & b, int n_tok, const std::vector<char> & skip = {}) {
    gf_cmp c;
    const size_t need = (size_t) std::max(n_tok, 0)*TOK_F;
    if (a.size() < need || b.size() < need || (!skip.empty() && skip.size() < (size_t) std::max(n_tok, 0))) {
        c.n_diff = -1;
        return c;
    }
    for (int t = 0; t < n_tok; ++t) {
        if (!skip.empty() && skip[t]) {
            continue;
        }
        bool d = false;
        for (size_t i = (size_t) t*TOK_F; i < (size_t) (t + 1)*TOK_F && !d; ++i) {
            d = fbits(a[i]) != fbits(b[i]);
        }
        if (d) {
            c.first = c.n_diff++ == 0 ? t : c.first;
        }
    }
    return c;
}

// per token: every value finite (no sentinel); count values from `from` all sentinel. A token past the end of o is never written, never
// NaN; a range that is empty or goes past the end is never untouched.
bool gf_written(const std::vector<float> & o, int t) {
    if (t < 0 || (size_t) (t + 1)*TOK_F > o.size()) {
        return false;
    }
    for (size_t i = (size_t) t*TOK_F; i < (size_t) (t + 1)*TOK_F; ++i) {
        if (fbits(o[i]) == SENTINEL || !std::isfinite(o[i])) {
            return false;
        }
    }
    return true;
}
bool gf_all_nan(const std::vector<float> & o, int t) {
    if (t < 0 || (size_t) (t + 1)*TOK_F > o.size()) {
        return false;
    }
    for (size_t i = (size_t) t*TOK_F; i < (size_t) (t + 1)*TOK_F; ++i) {
        if (!std::isnan(o[i])) {
            return false;
        }
    }
    return true;
}
bool gf_untouched(const std::vector<float> & o, size_t from, size_t count) {
    if (count == 0 || from > o.size() || count > o.size() - from) {
        return false;
    }
    for (size_t i = from; i < from + count; ++i) {
        if (fbits(o[i]) != SENTINEL) {
            return false;
        }
    }
    return true;
}

std::string gf_detail(const gf_res & a, const gf_cmp & c) {
    char b[160];
    snprintf(b, sizeof(b), "%s; %d tokens differ, the first %d", a.why ? a.why : "taken", c.n_diff, c.first);
    return b;
}

// the lengths of the layout / padding fixtures: n % 16 in {0, 1, 15} and long lists, fast and generic steps in one block
const int GF_LEN[] = { 1, 15, 16, 17, 31, 32, 33, 47, 48, 63, 64, 100, 128, 255, 256, 257, 300, 511, 512, 513, 640, 769, 900, 1009 };
constexpr int GF_T = (int) (sizeof(GF_LEN)/sizeof(GF_LEN[0]));

// lists in aligned runs of 4 over a window of 1024 cells; token 0 also owns cells 1020..1023 (in no other list): see part_gf4n
gfx gf_runs_fixture(uint64_t seed) {
    gfx f = make_gf(GF_T, 1024, seed);
    rng r = { seed ^ 0xABCDull };
    for (int t = 0; t < GF_T; ++t) {
        set_list(f, t, t == 0 ? std::vector<int32_t>{ 1020 } : runs_list(GF_LEN[t], 1020, r));
    }
    return f;
}

// the same logical rows at other cells: cell c of a moves to (5c + 3) mod n_kv (n_kv 1024: no run of 4 stays a run of 4)
gfx gf_moved(const gfx & a) {
    gfx b = a;
    const auto mv = [&](int32_t c) { return (int32_t) ((5*(int64_t) c + 3) % a.n_kv); };
    for (int c = 0; c < a.n_kv; ++c) {
        std::memcpy(b.k.data() + (size_t) mv(c)*CELL_B, a.k.data() + (size_t) c*CELL_B, CELL_B);
        std::memcpy(b.v.data() + (size_t) mv(c)*CELL_B, a.v.data() + (size_t) c*CELL_B, CELL_B);
    }
    for (int t = 0; t < a.n_tok; ++t) {
        for (int j = 0; j < a.n_t[t]; ++j) {
            int32_t & x = b.rows[(size_t) t*a.n_pack + j];
            x = mv(x);
        }
    }
    return b;
}

// the lists of a with entries 0, n / 2 and n - 1 of tokens 1.. that are not cells (bad: -1, n_kv, INT_MIN, INT_MAX) or cell GF_ZC
// with every byte 0 (zero: +0 K / V halves, what F gives an entry that is not a cell); returns the number of such entries
constexpr int GF_ZC = 1022;
int gf_noncell_fixture(const gfx & a, gfx & bad, gfx & zero) {
    bad = a;
    zero = a;
    set_cell(zero, GF_ZC, 0, false, true);
    const int32_t vals[] = { -1, a.n_kv, INT_MIN, INT_MAX };
    int n_ent = 0;
    for (int t = 1; t < a.n_tok; ++t) {
        const int n = a.n_t[t];
        for (int j : { 0, n / 2, n - 1 }) {
            bad.rows[(size_t) t*a.n_pack + j]  = vals[(t + j) % 4];
            zero.rows[(size_t) t*a.n_pack + j] = GF_ZC;
            ++n_ent;
        }
    }
    return n_ent;
}

// cell c with every Q8_0 scale +0 and the q8 bytes of set_cell(f, c, 0): the reference cell of this fixture before its +0-halves fix
// (RN_f16(q8 * +0) is -0 for q8 < 0), or with those bytes made >= 0 (nonneg: +0 halves from nonzero bytes); for the INFO lines
void set_cell_zero_scale(gfx & f, int c, bool nonneg) {
    rng r = { (uint64_t) c };
    for (int kv = 0; kv < 2; ++kv) {
        uint8_t * cell = (kv == 0 ? f.k : f.v).data() + (size_t) c*CELL_B;
        for (int b = 0; b < CELL_B / 34; ++b) {
            uint8_t * blk = cell + 34*b;
            std::memset(blk, 0, 2);
            for (int i = 0; i < 32; ++i) {
                const int q = r.below(255) - 127;
                blk[2 + i] = (uint8_t) (int8_t) (nonneg ? std::abs(q) : q);
            }
        }
    }
}

// 21 tokens (blocks of 8, the last one 5 tokens): f with every list non-empty, e the same with tokens t % 4 == 1 and 20 empty (n_t 0,
// token 9 n_t -3)
void gf_fin_fixture(gfx & f, gfx & e, std::vector<char> & empty) {
    f = make_gf(21, 512, 11);
    rng r = { 99 };
    for (int t = 0; t < f.n_tok; ++t) {
        set_list(f, t, runs_list(1 + (37*t) % 500, 512, r));
    }
    e = f;
    empty.assign(f.n_tok, 0);
    for (int t = 0; t < f.n_tok; ++t) {
        if (t % 4 == 1 || t == 20) {
            e.n_t[t] = t == 9 ? -3 : 0;
            empty[t] = 1;
        }
    }
}

// the window cap: 4102 cells, every list ends with the last cell 4101
gfx gf_cap_fixture() {
    gfx f = make_gf(9, 4102, 5);
    rng r = { 5 };
    for (int t = 0; t < f.n_tok; ++t) {
        std::vector<int32_t> l = runs_list(33 + t, 4100, r);
        l.push_back(4101);
        set_list(f, t, l);
    }
    return f;
}

// the operand halves of F (qwen4-qsa-tok-f.cuh) from the bytes written: Q half(half(scale) * half(q)), K / V of Q8_0 RN_f16(q8 * d)
float gf_qh(const gfx & f, int t, int hq, int d) {
    const float s = ggml_fp16_to_fp32(ggml_fp32_to_fp16(f.scale));
    const float q = ggml_fp16_to_fp32(ggml_fp32_to_fp16(f.q[(size_t) t*TOK_F + (size_t) hq*256 + d]));
    return ggml_fp16_to_fp32(ggml_fp32_to_fp16(s*q));
}
float gf_half(const std::vector<uint8_t> & kv, int c, int h, int d) {
    const uint8_t * blk = kv.data() + (size_t) c*CELL_B + (size_t) h*ROW_B + 34*(d / 32);
    uint16_t dh;
    std::memcpy(&dh, blk, 2);
    return ggml_fp16_to_fp32(ggml_fp32_to_fp16((float) (int8_t) blk[2 + d % 32]*ggml_fp16_to_fp32(dh)));
}
float gf_kh(const gfx & f, int c, int h, int d) {
    return gf_half(f.k, c, h, d);
}

// the max score of step s of token t and query head hq (KV head hq / 8) from the written halves (every entry of the step a cell)
double gf_step_max(const gfx & f, int t, int hq, int s) {
    double m = -INFINITY;
    for (int j = 16*s; j < 16*s + 16; ++j) {
        const int c = f.rows[(size_t) t*f.n_pack + j];
        double acc = 0.0;
        for (int d = 0; d < 256; ++d) {
            acc += (double) gf_qh(f, t, hq, d)*(double) gf_kh(f, c, hq / 8, d);
        }
        m = std::max(m, acc);
    }
    return m;
}

// the rise of the max at step 1 over step 0, per (token, query head) of toks: how many rise, how many by more than 20 (F's exponent
// cut-off: sc = 0 when m - m' < -20; this is not the hardware flush of subnormals)
struct gf_rise {
    int pairs = 0, rise = 0, past20 = 0;
};
gf_rise gf_step1_rise(const gfx & f, const std::vector<int> & toks) {
    gf_rise r;
    for (int t : toks) {
        for (int hq = 0; hq < 16; ++hq) {
            const double x = gf_step_max(f, t, hq, 1) - gf_step_max(f, t, hq, 0);
            r.pairs++;
            r.rise += x > 0.0;
            r.past20 += x > 20.0;
        }
    }
    return r;
}

// a list whose every step raises the max: q all 1, the K halves of the cells of step s all c_s (Q8_0: d = c_s / 64, q8 = 64), so every
// score of step s is 256 * half(scale) * c_s = 16 c_s: 0.16, 8, 24, 48 (rises 7.84, 16, 24; the last one past F's cut-off of 20, so sc
// = 0 there). Token 0 has the 64 cells in runs (4 fast steps), token 1 each step in reverse order (4 generic steps), token 2 step 1
// reversed (one fast step, then 3 generic steps although steps 2 and 3 are aligned runs). V random.
gfx gf_rising_fixture() {
    gfx f = make_gf(3, 64, 13);
    std::fill(f.q.begin(), f.q.end(), 1.0f);
    const float cs[4] = { 0.01f, 0.5f, 1.5f, 3.0f };
    for (int c = 0; c < 64; ++c) {
        for (int b = 0; b < CELL_B / 34; ++b) {
            uint8_t * blk = f.k.data() + (size_t) c*CELL_B + 34*b;
            const uint16_t d = ggml_fp32_to_fp16(cs[c / 16] / 64.0f);
            std::memcpy(blk, &d, 2);
            std::memset(blk + 2, 64, 32);
        }
    }
    for (int t = 0; t < 3; ++t) {
        std::vector<int32_t> l;
        for (int s = 0; s < 4; ++s) {
            const bool rev = t == 1 || (t == 2 && s == 1);
            for (int i = 0; i < 16; ++i) {
                l.push_back(16*s + (rev ? 15 - i : i));
            }
        }
        set_list(f, t, l);
    }
    return f;
}

// the rising fixture as written: every token, every query head, the step maxima rise at every step, the first two rises in (0, 20],
// the last one past 20; "" or what is not so
std::string gf_rising_ok(const gfx & f) {
    for (int t = 0; t < f.n_tok; ++t) {
        for (int hq = 0; hq < 16; ++hq) {
            double m[4];
            for (int s = 0; s < 4; ++s) {
                m[s] = gf_step_max(f, t, hq, s);
            }
            const double r1 = m[1] - m[0], r2 = m[2] - m[1], r3 = m[3] - m[2];
            if (!(r1 > 0.0 && r1 <= 20.0 && r2 > 0.0 && r2 <= 20.0 && r3 > 20.0)) {
                char b[160];
                snprintf(b, sizeof(b), "token %d head %d: step maxima %.4g %.4g %.4g %.4g", t, hq, m[0], m[1], m[2], m[3]);
                return b;
            }
        }
    }
    return "";
}

// step s of token t is 4 aligned runs of 4 consecutive cells (what gf4n takes as a fast step)
bool gf_step_runs(const gfx & f, int t, int s) {
    if (16*(s + 1) > f.n_t[t]) {
        return false;
    }
    const int32_t * l = f.rows.data() + (size_t) t*f.n_pack + 16*s;
    for (int g = 0; g < 4; ++g) {
        for (int j = 0; j < 4; ++j) {
            if (l[4*g] % 4 != 0 || l[4*g + j] != l[4*g] + j || l[4*g + j] < 0 || l[4*g + j] >= f.n_kv) {
                return false;
            }
        }
    }
    return true;
}

// host only: the statements the gf4n parts rely on
void gf_self_check() {
    const gfx a = gf_runs_fixture(7), b = gf_moved(a);
    int n_full = 0, n_runs = 0, n_moved_runs = 0, n_mod[16] = {};
    bool same_bytes = true;
    for (int t = 0; t < a.n_tok; ++t) {
        n_mod[a.n_t[t] % 16]++;
        for (int st = 0; 16*(st + 1) <= a.n_t[t]; ++st) {
            n_full++;
            n_runs += gf_step_runs(a, t, st);
            n_moved_runs += gf_step_runs(b, t, st);
        }
        for (int j = 0; j < a.n_t[t]; ++j) {
            const int ca = a.rows[(size_t) t*a.n_pack + j], cb = b.rows[(size_t) t*b.n_pack + j];
            same_bytes &= std::memcmp(a.k.data() + (size_t) ca*CELL_B, b.k.data() + (size_t) cb*CELL_B, CELL_B) == 0 &&
                          std::memcmp(a.v.data() + (size_t) ca*CELL_B, b.v.data() + (size_t) cb*CELL_B, CELL_B) == 0 && ca != cb;
        }
    }
    char d[200];
    snprintf(d, sizeof(d), "%d full steps, %d in runs; lists with n %% 16 = 0 / 1 / 15: %d / %d / %d", n_full, n_runs, n_mod[0], n_mod[1], n_mod[15]);
    check(n_full > 0 && n_runs == n_full && n_mod[0] > 0 && n_mod[1] > 0 && n_mod[15] > 0, "self gf4n runs fixture: every full step is 4 aligned runs (fast)", d);
    snprintf(d, sizeof(d), "%d of %d full steps in runs", n_moved_runs, n_full);
    check(n_moved_runs == 0 && same_bytes, "self gf4n moved fixture: no full step in runs (generic), the same K / V bytes per entry at another cell", d);
    std::vector<int> owners(a.n_kv, 0);
    for (int t = 0; t < a.n_tok; ++t) {
        for (int j = 0; j < a.n_t[t]; ++j) {
            owners[a.rows[(size_t) t*a.n_pack + j]] += t == 0 ? 1000 : 1;
        }
    }
    check(owners[1020] == 1000 && a.n_t[0] == 1 && owners[1021] == 0 && owners[1022] == 0 && owners[1023] == 0,
          "self gf4n token 0 alone owns cell 1020; cells 1021 .. 1023 are in no list");
    {
        gfx bad, zero;
        const int n_ent = gf_noncell_fixture(a, bad, zero);
        int n_diff = 0, n_ok = 0, n_neg[2][2] = {}, n_nonzero = 0;
        for (int t = 0; t < a.n_tok; ++t) {
            for (int j = 0; j < a.n_pack; ++j) {
                const size_t i = (size_t) t*a.n_pack + j;
                if (bad.rows[i] != zero.rows[i]) {
                    n_diff++;
                    n_ok += j < a.n_t[t] && (bad.rows[i] < 0 || bad.rows[i] >= a.n_kv) && zero.rows[i] == GF_ZC;
                }
            }
        }
        // the half bits of F's operand RN_f16(q8 * d), not its value: a value test cannot see -0
        for (int kv = 0; kv < 2; ++kv) {
            for (int h = 0; h < 2; ++h) {
                for (int dd = 0; dd < 256; ++dd) {
                    const uint16_t hb = ggml_fp32_to_fp16(gf_half(kv == 0 ? zero.k : zero.v, GF_ZC, h, dd));
                    n_neg[kv][h] += hb == 0x8000;
                    n_nonzero += hb != 0 && hb != 0x8000;
                }
            }
        }
        snprintf(d, sizeof(d), "%d entries, %d differ, %d not a cell in one list and cell %d in the other; cell %d halves -0: K %d / %d, V %d / %d (head 0 / 1), other nonzero %d of 1024",
                 n_ent, n_diff, n_ok, GF_ZC, GF_ZC, n_neg[0][0], n_neg[0][1], n_neg[1][0], n_neg[1][1], n_nonzero);
        check(n_ent == 69 && n_diff == n_ent && n_ok == n_ent && owners[GF_ZC] == 0 && n_neg[0][0] + n_neg[0][1] + n_neg[1][0] + n_neg[1][1] == 0 && n_nonzero == 0,
              "self gf4n non-cell reference: the entries that are not cells are cell 1022 in the other list, every K / V half of cell 1022 is +0 (bits 0)", d);
    }
    gfx f, e;
    std::vector<char> empty;
    gf_fin_fixture(f, e, empty);
    int n_empty = 0, n_mixed = 0;
    for (int blk = 0; blk*8 < f.n_tok; ++blk) {
        int ne = 0, nn = 0;
        for (int t = blk*8; t < std::min(f.n_tok, blk*8 + 8); ++t) {
            ne += empty[t] && e.n_t[t] <= 0;
            nn += !empty[t] && e.n_t[t] > 0 && e.n_t[t] == f.n_t[t];
        }
        n_empty += ne;
        n_mixed += ne > 0 && nn > 0;
    }
    snprintf(d, sizeof(d), "%d empty tokens, %d of 3 blocks mixed, the last block %d tokens, token 9 n_t %d", n_empty, n_mixed, f.n_tok - 16, e.n_t[9]);
    check(n_empty == 6 && n_mixed == 3 && f.n_tok == 21 && e.n_t[9] == -3, "self gf4n fin fixture: mixed blocks, the last one part-filled", d);
    const gfx g = gf_cap_fixture();
    bool last = g.n_kv == 4102;
    for (int t = 0; t < g.n_tok; ++t) {
        last &= g.n_t[t] > 0 && g.rows[(size_t) t*g.n_pack + g.n_t[t] - 1] == 4101;
    }
    check(last, "self gf4n cap fixture: every list ends at cell 4101 of the 4102-cell window");
    float sv;
    std::memcpy(&sv, &SENTINEL, 4);
    check(std::isfinite(sv) && sv != 0.0f, "self gf4n output sentinel is finite and not +-0");
    const gfx rf = gf_rising_fixture();
    const std::string rr = gf_rising_ok(rf);
    int in_runs = 0;  // alignment of the steps, not the path taken: token 2 takes the fast path for step 0 only
    for (int t = 0; t < rf.n_tok; ++t) {
        for (int st = 0; st < 4; ++st) {
            in_runs += gf_step_runs(rf, t, st) << (4*t + st);
        }
    }
    char dr[160];
    snprintf(dr, sizeof(dr), "%s; steps in runs (bit 4t + s) 0x%03x", rr.empty() ? "every step rises" : rr.c_str(), in_runs);
    check(rr.empty() && in_runs == 0xD0F, "self gf4n rising fixture: the written halves raise the max at every step of every token and head, the last rise past 20", dr);
}

} // namespace

// the checks of the poison in the cell only token 0 owns (ra: the runs fixture, r0: the same with that cell poisoned); the self-check
// calls it on host-made requests. Token 0 NaN needs r0 alone.
static void judge_gf4n_poison0(int n_tok, const gf_res & ra, const gf_res & r0) {
    check_on(gf_ev(r0), "gf4n poison in the cell only token 0 owns: token 0 NaN", [&](std::string & d) {
        d = r0.why ? r0.why : "taken";
        return r0.why == nullptr && gf_all_nan(r0.out, 0);
    });
    check_on(first_miss({ gf_ev(ra), gf_ev(r0) }), "gf4n poison in the cell only token 0 owns: the other tokens keep their bits", [&](std::string & d) {
        std::vector<char> skip(std::max(n_tok, 1), 0);
        skip[0] = 1;
        const gf_cmp c = gf_compare(ra.out, r0.out, n_tok, skip);
        d = gf_detail(r0, c);
        return ra.why == nullptr && r0.why == nullptr && c.n_diff == 0;
    });
}

// the checks of the lists with non-cell entries (rb) against the same lists with a cell of +0 halves there (rz); the self-check calls it
// on host-made requests. Every token written and finite needs rb alone.
static void judge_gf4n_noncell(int n_tok, int n_ent, const gf_res & rb, const gf_res & rz) {
    check_on(gf_ev(rb), "gf4n non-cell entries: every token written, finite", [&](std::string & d) {
        int n_wr = 0;
        for (int t = 0; t < n_tok; ++t) {
            n_wr += gf_written(rb.out, t);
        }
        d = std::string(rb.why ? rb.why : "taken") + "; " + std::to_string(n_wr) + " of " + std::to_string(n_tok) + " tokens written and finite";
        return rb.why == nullptr && n_wr == n_tok;
    });
    check_on(first_miss({ gf_ev(rb), gf_ev(rz) }), "gf4n non-cell entries == a cell of +0 halves (every byte 0), bits", [&](std::string & d) {
        const gf_cmp c = gf_compare(rb.out, rz.out, n_tok);
        d = gf_detail(rb, c) + "; " + std::to_string(n_ent) + " entries";
        return rb.why == nullptr && rz.why == nullptr && c.n_diff == 0;
    });
}

// the -0 halves (bits 0x8000 of F's operand) and the nonzero q8 bytes of the K and V of cell c, for the INFO lines
static std::string gf_cell_zeros(const gfx & f, int c) {
    int n_neg = 0, n_q = 0;
    for (int kv = 0; kv < 2; ++kv) {
        for (int h = 0; h < 2; ++h) {
            for (int dd = 0; dd < 256; ++dd) {
                n_neg += ggml_fp32_to_fp16(gf_half(kv == 0 ? f.k : f.v, c, h, dd)) == 0x8000;
                n_q += (kv == 0 ? f.k : f.v)[(size_t) c*CELL_B + (size_t) h*ROW_B + 34*(dd / 32) + 2 + dd % 32] != 0;
            }
        }
    }
    return "cell " + std::to_string(c) + ": " + std::to_string(n_neg) + " -0 halves, " + std::to_string(n_q) + " nonzero q8 bytes of 1024";
}

// a report-only comparison of two outputs of n_tok tokens in bits: EQ / DIFF, or NO DATA when an output is missing or refused
static void gf_info(const std::string & what, const std::string & miss, const char * why, const std::vector<float> & a, const std::vector<float> & b,
                    int n_tok, const std::string & extra) {
    if (!miss.empty() || why != nullptr) {
        info(what, "NO DATA (" + (miss.empty() ? std::string(why) : miss) + "); " + extra);
        return;
    }
    const gf_cmp c = gf_compare(a, b, n_tok);
    info(what, std::string(c.n_diff == 0 ? "EQ" : "DIFF") + "; " + std::to_string(c.n_diff) + " tokens differ, the first " + std::to_string(c.first) + "; " + extra);
}

// no reference form is needed for these checks (the gf4n-om parts below compare with Om)
static void part_gf4n(ggml_backend_t be) {
    const gfx a = gf_runs_fixture(7);
    const gf_res ra = gf_run(be, a);
    const bool ok = ra.why == nullptr;  // used only after gf_ev(ra) is "", i.e. when ra has its output
    check_on(gf_ev(ra), "gf4n runs: every token written, finite, nothing past n_tok", [&](std::string & d) {
        int n_written = 0;
        for (int t = 0; ok && t < a.n_tok; ++t) {
            n_written += gf_written(ra.out, t);
        }
        const bool past = gf_untouched(ra.out, (size_t) a.n_tok*TOK_F, 8*TOK_F);
        char b[160];
        snprintf(b, sizeof(b), "%s; %d of %d tokens written and finite; slots past n_tok %s", ra.why ? ra.why : "taken", n_written, a.n_tok,
                 past ? "untouched" : "WRITTEN");
        d = b;
        return ok && n_written == a.n_tok && past;
    });

    // the same logical rows out of runs: every step generic; F is the same function, so the same bits
    {
        const gfx b = gf_moved(a);
        const gf_res rb = gf_run(be, b);
        check_on(first_miss({ gf_ev(ra), gf_ev(rb) }), "gf4n layout: runs (fast steps) == the same rows out of runs (generic steps), bits", [&](std::string & d) {
            const gf_cmp c = gf_compare(ra.out, rb.out, a.n_tok);
            d = gf_detail(rb, c);
            return ok && rb.why == nullptr && c.n_diff == 0;
        });
    }
    // poison (NaN scales) in every cell of no list changes nothing; poison in the cells only token 0 owns changes token 0 alone
    {
        gfx p = a;
        std::vector<char> used(a.n_kv, 0);
        for (int t = 0; t < a.n_tok; ++t) {
            for (int j = 0; j < a.n_t[t]; ++j) {
                used[a.rows[(size_t) t*a.n_pack + j]] = 1;
            }
        }
        int n_poison = 0;
        for (int c = 0; c < a.n_kv; ++c) {
            if (!used[c]) {
                set_cell(p, c, 0, true);
                ++n_poison;
            }
        }
        const gf_res rp = gf_run(be, p);
        check_on(first_miss({ gf_ev(ra), gf_ev(rp) }), "gf4n poison in the cells of no list changes nothing", [&](std::string & d) {
            const gf_cmp c = gf_compare(ra.out, rp.out, a.n_tok);
            d = gf_detail(rp, c) + "; " + std::to_string(n_poison) + " cells";
            return ok && rp.why == nullptr && c.n_diff == 0 && n_poison > 0;
        });
        gfx p0 = a;
        set_cell(p0, 1020, 0, true);
        const gf_res r0 = gf_run(be, p0);
        judge_gf4n_poison0(a.n_tok, ra, r0);
    }
    // the entries past n_t are not taken as entries: poisoned cells there change no bit (n % 16 in {1, 15}: the H1 padding loads entry 0 and
    // ANDs it to +0, so equal bits do not show which rows were loaded)
    {
        gfx p = a;
        const int pc = 1021;
        set_cell(p, pc, 0, true);
        for (int t = 0; t < a.n_tok; ++t) {
            for (int j = a.n_t[t]; j < a.n_pack; ++j) {
                p.rows[(size_t) t*a.n_pack + j] = j % 2 ? pc : 1020;
            }
        }
        const gf_res rp = gf_run(be, p);
        check_on(first_miss({ gf_ev(ra), gf_ev(rp) }), "gf4n entries past n_t (poisoned cells) change nothing", [&](std::string & d) {
            const gf_cmp c = gf_compare(ra.out, rp.out, a.n_tok);
            d = gf_detail(rp, c);
            return ok && rp.why == nullptr && c.n_diff == 0;
        });
    }
    // a real entry that is not a cell (-1, n_kv, INT_MIN, INT_MAX, also as entry 0, the H1 source) gives +0 K / V halves: the same bits
    // as the same list with a cell of +0 halves there (memory safety and the semantics of every form; such a list is a list fault)
    {
        gfx bad, zero;
        const int n_ent = gf_noncell_fixture(a, bad, zero);
        const gf_res rb = gf_run(be, bad), rz = gf_run(be, zero);
        judge_gf4n_noncell(a.n_tok, n_ent, rb, rz);
        // report only: the old reference (+0 scales, random q8: -0 halves) and +0 scales with q8 in [0, 127] (+0 halves, nonzero bytes)
        gfx zold = zero, zpos = zero;
        set_cell_zero_scale(zold, GF_ZC, false);
        set_cell_zero_scale(zpos, GF_ZC, true);
        const gf_res ro = gf_run(be, zold), rp = gf_run(be, zpos);
        gf_info("gf4n non-cell entries vs a cell of +0 scales and random q8 (-0 halves), bits", first_miss({ gf_ev(rb), gf_ev(ro) }),
                rb.why ? rb.why : ro.why, rb.out, ro.out, a.n_tok, gf_cell_zeros(zold, GF_ZC));
        gf_info("gf4n non-cell entries vs a cell of +0 scales and q8 in [0, 127] (+0 halves, nonzero bytes), bits", first_miss({ gf_ev(rb), gf_ev(rp) }),
                rb.why ? rb.why : rp.why, rb.out, rp.out, a.n_tok, gf_cell_zeros(zpos, GF_ZC));
    }
}

// the checks of the fin part on its two requests (full: no empty token, re: the empty tokens of empty, one per token); the self-check
// calls it on host-made requests. Each check guards only the runs it reads: the sentinel of each run and the write of the other tokens of
// the mixed run are checks of their own.
static void judge_gf4n_fin(const std::vector<char> & empty, const gf_res & full, const gf_res & re) {
    const int n_tok = (int) empty.size();
    check_on(gf_ev(re), "gf4n fin: every empty token (n_t 0 / -3) NaN, in mixed blocks", [&](std::string & d) {
        int n_nan = 0, n_empty = 0;
        for (int t = 0; t < n_tok; ++t) {
            n_empty += empty[t];
            n_nan += empty[t] && gf_all_nan(re.out, t);
        }
        d = std::string(re.why ? re.why : "taken") + "; empty NaN " + std::to_string(n_nan) + " of " + std::to_string(n_empty);
        return re.why == nullptr && n_empty == 6 && n_nan == n_empty;
    });
    check_on(gf_ev(re), "gf4n fin: the mixed run writes every other token", [&](std::string & d) {
        int n_wr = 0, n_empty = 0;
        for (int t = 0; t < n_tok; ++t) {
            n_empty += empty[t];
            n_wr += !empty[t] && gf_written(re.out, t);
        }
        d = std::string(re.why ? re.why : "taken") + "; others written " + std::to_string(n_wr) + " of " + std::to_string(n_tok - n_empty);
        return re.why == nullptr && n_wr == n_tok - n_empty;
    });
    check_on(first_miss({ gf_ev(full), gf_ev(re) }), "gf4n fin: every other token of the mixed run has the bits of the full run", [&](std::string & d) {
        const gf_cmp c = gf_compare(full.out, re.out, n_tok, empty);
        char b[200];
        snprintf(b, sizeof(b), "full %s, mixed %s; %d differ from the full run", full.why ? full.why : "taken", re.why ? re.why : "taken", c.n_diff);
        d = b;
        return full.why == nullptr && re.why == nullptr && c.n_diff == 0;
    });
    check_on(gf_ev(re), "gf4n fin: the mixed run leaves the 8 slots past n_tok untouched", [&](std::string & d) {
        d = re.why ? re.why : "taken";
        return re.why == nullptr && gf_untouched(re.out, (size_t) n_tok*TOK_F, 8*TOK_F);
    });
    check_on(gf_ev(full), "gf4n fin: the full run leaves the 8 slots past n_tok untouched", [&](std::string & d) {
        d = full.why ? full.why : "taken";
        return full.why == nullptr && gf_untouched(full.out, (size_t) n_tok*TOK_F, 8*TOK_F);
    });
}

// 8 tokens per block, some empty, the last block part-filled: an empty token is NaN, every other token is written (no sentinel
// left) with the bits it has when no token of its block is empty, and the slots past n_tok keep the sentinel in each run
static void part_gf4n_fin(ggml_backend_t be) {
    gfx f, e;
    std::vector<char> empty;
    gf_fin_fixture(f, e, empty);
    const gf_res full = gf_run(be, f);
    const gf_res re = gf_run(be, e);
    judge_gf4n_fin(empty, full, re);
}

// the window cap and the shapes gf4n does not take: refused before a launch, out untouched; the cap itself is taken
static void part_gf4n_guards(ggml_backend_t be) {
    const gfx f = gf_cap_fixture();
    const gf_res at = gf_run(be, f);
    check_on(gf_ev(at), "gf4n guards window 4102: taken, every token written", [&](std::string & d) {
        bool wr = at.why == nullptr;
        for (int t = 0; wr && t < f.n_tok; ++t) {
            wr = gf_written(at.out, t);
        }
        d = at.why ? at.why : "";
        return wr;
    });
    struct gc {
        const char * name;
        const char * reason;
        int n_kv_add;
        gf_req rq;
    };
    gf_req f16;
    f16.f16 = true;
    gf_req h8;
    h8.n_head = 8;
    const gc cases[] = {
        { "window 4103",  "n_kv > 4102",   1, gf_req() },
        { "F16 K / V",    "not Q8_0",      0, f16 },
        { "8 heads",      "n_head != 16",  0, h8 },
    };
    for (const gc & c : cases) {
        gfx g = f;
        if (c.n_kv_add > 0) {
            g.n_kv += c.n_kv_add;
            g.k.resize((size_t) g.n_kv*CELL_B, 0);
            g.v.resize((size_t) g.n_kv*CELL_B, 0);
            set_cell(g, g.n_kv - 1, 5);
        }
        const gf_res rr = gf_run(be, g, c.rq);
        check_on(gf_ev(rr), std::string("gf4n guards ") + c.name + ": refused, out untouched", [&](std::string & d) {
            d = rr.why ? rr.why : "taken";
            return rr.why != nullptr && std::strstr(rr.why, c.reason) != nullptr && gf_untouched(rr.out, 0, rr.n_out);
        });
    }
    gfx z = make_gf(0, 64, 5);
    const gf_res rz = gf_run(be, z);
    check_on(gf_ev(rz), "gf4n guards 0 tokens: taken, nothing written", [&](std::string & d) {
        d = rz.why ? rz.why : "";
        return rz.why == nullptr && gf_untouched(rz.out, 0, rz.n_out);
    });
}

namespace {

gf_req with_om() {
    gf_req r;
    r.om = true;
    return r;
}

std::string om_detail(const gf_res & r, const gf_cmp & c) {
    char b[200];
    snprintf(b, sizeof(b), "gf4n %s, Om %s; %d tokens differ, the first %d", r.why ? r.why : "taken", r.om_why ? r.om_why : "taken", c.n_diff, c.first);
    return b;
}

// gf4n == Om in bits on every token, gf4n taken, every token written by both (finite, no sentinel); called when om_miss(r) is "": a
// gf4n refusal is a FAIL and Om is not read then
bool om_equal(const gf_res & r, int n_tok, std::string & d) {
    if (r.why != nullptr) {
        d = std::string("gf4n refused: ") + r.why;
        return false;
    }
    const gf_cmp c = gf_compare(r.out, r.om, n_tok);
    d = om_detail(r, c);
    bool ok = r.why == nullptr && c.n_diff == 0;
    for (int t = 0; ok && t < n_tok; ++t) {
        ok = gf_written(r.out, t) && gf_written(r.om, t);
    }
    return ok;
}

// the K scales of the cells of step 1 (entries 16 .. 31) of every 3rd list with at least 32 entries, times x; toks: those lists
gfx gf_crafted(const gfx & a, float x, std::vector<int> & toks) {
    gfx b = a;
    std::vector<char> done(a.n_kv, 0);
    toks.clear();
    for (int t = 0; t < a.n_tok; t += 3) {
        if (a.n_t[t] < 32) {
            continue;
        }
        toks.push_back(t);
        for (int j = 16; j < 32; ++j) {
            const int c = a.rows[(size_t) t*a.n_pack + j];
            if (done[c]) {
                continue;
            }
            done[c] = 1;
            for (int blk = 0; blk < CELL_B / 34; ++blk) {
                uint8_t * p = b.k.data() + (size_t) c*CELL_B + 34*blk;
                uint16_t h;
                std::memcpy(&h, p, 2);
                h = ggml_fp32_to_fp16(ggml_fp16_to_fp32(h)*x);
                std::memcpy(p, &h, 2);
            }
        }
    }
    return b;
}

} // namespace

static void part_gf4n_om(ggml_backend_t be) {
    const gfx a = gf_runs_fixture(7);
    gf_res r = gf_run(be, a, with_om());
    check_on(om_miss(r), "gf4n-om runs: gf4n == Om, bits, every token", [&](std::string & d) { return om_equal(r, a.n_tok, d); });
    r = gf_run(be, gf_moved(a), with_om());
    check_on(om_miss(r), "gf4n-om out of runs: gf4n == Om, bits, every token", [&](std::string & d) { return om_equal(r, a.n_tok, d); });
    for (float x : { 4.0f, 64.0f }) {
        std::vector<int> toks;
        const gfx b = gf_crafted(a, x, toks);
        const gf_rise ri = gf_step1_rise(b, toks);
        r = gf_run(be, b, with_om());
        char w[96];
        snprintf(w, sizeof(w), "gf4n-om step 1 K scales x%d: gf4n == Om, bits", (int) x);
        check_on(om_miss(r), w, [&](std::string & d) {
            const bool eq = om_equal(r, a.n_tok, d);
            char e[160];
            snprintf(e, sizeof(e), "; %zu lists crafted, measured on the written halves: the max rises at step 1 in %d of %d (token, head) pairs, by more than 20 in %d",
                     toks.size(), ri.rise, ri.pairs, ri.past20);
            d += e;
            return eq && !toks.empty();
        });
    }
    // every step raises the max: the rises are checked on the written halves first; a fixture that does not rise is INVALID and is not
    // launched
    {
        const char * w = "gf4n-om rising max at every step (fast, generic, fast then generic): gf4n == Om, bits";
        const gfx g = gf_rising_fixture();
        const std::string rise = gf_rising_ok(g);
        if (!rise.empty()) {
            check_on("the rising fixture does not rise as written (not launched): " + rise, w, [](std::string &) { return false; });
        } else {
            r = gf_run(be, g, with_om());
            check_on(om_miss(r), w, [&](std::string & d) { return om_equal(r, g.n_tok, d); });
        }
    }
    gfx bad = a;
    const int32_t vals[] = { -1, a.n_kv, INT_MIN, INT_MAX };
    for (int t = 1; t < a.n_tok; ++t) {
        const int n = a.n_t[t];
        for (int j : { 0, n / 2, n - 1 }) {
            bad.rows[(size_t) t*a.n_pack + j] = vals[(t + j) % 4];
        }
    }
    r = gf_run(be, bad, with_om());
    check_on(om_miss(r), "gf4n-om non-cell entries: gf4n == Om, bits (a list fault: the values of the +0 halves only)",
             [&](std::string & d) { return om_equal(r, a.n_tok, d); });
    // report only: gf4n and Om on the lists with the old reference cell (+0 scales, random q8: -0 halves) at the non-cell entries
    {
        gfx b2, zold;
        gf_noncell_fixture(a, b2, zold);
        set_cell_zero_scale(zold, GF_ZC, false);
        r = gf_run(be, zold, with_om());
        gf_info("gf4n-om a cell of +0 scales and random q8 (-0 halves) at the non-cell entries: gf4n == Om, bits", gf_ev(r, true),
                r.why ? r.why : r.om_why, r.out, r.om, a.n_tok, gf_cell_zeros(zold, GF_ZC));
    }
}

static void part_gf4n_om_fin(ggml_backend_t be) {
    gfx f, e;
    std::vector<char> empty;
    gf_fin_fixture(f, e, empty);
    const gf_res r = gf_run(be, e, with_om());
    // gf4n and Om per token; a gf4n refusal is a FAIL of its own (om_miss), the gf4n canary past n_tok needs gf4n alone
    const auto both = [&](std::string & d, int & n_empty, int & n_nan, int & n_wr, gf_cmp & c) {
        n_empty = n_nan = n_wr = 0;
        for (int t = 0; t < e.n_tok; ++t) {
            n_empty += empty[t];
            n_nan += empty[t] && gf_all_nan(r.out, t) && gf_all_nan(r.om, t);
            n_wr  += !empty[t] && gf_written(r.out, t) && gf_written(r.om, t);
        }
        c = gf_compare(r.out, r.om, e.n_tok, empty);
        char b[200];
        snprintf(b, sizeof(b), "Om %s; empty NaN in both %d of %d, others written by both %d, %d differ", r.om_why ? r.om_why : "taken", n_nan, n_empty,
                 n_wr, c.n_diff);
        d = b;
    };
    check_on(om_miss(r), "gf4n-om fin: empty tokens NaN in gf4n and Om", [&](std::string & d) {
        if (r.why != nullptr) {
            d = std::string("gf4n refused: ") + r.why;
            return false;
        }
        int n_empty, n_nan, n_wr;
        gf_cmp c;
        both(d, n_empty, n_nan, n_wr, c);
        return n_empty == 6 && n_nan == n_empty;
    });
    check_on(om_miss(r), "gf4n-om fin: every other token gf4n == Om, bits, no sentinel", [&](std::string & d) {
        if (r.why != nullptr) {
            d = std::string("gf4n refused: ") + r.why;
            return false;
        }
        int n_empty, n_nan, n_wr;
        gf_cmp c;
        both(d, n_empty, n_nan, n_wr, c);
        return n_wr == e.n_tok - n_empty && c.n_diff == 0;
    });
    check_on(gf_ev(r), "gf4n-om fin: gf4n leaves the 8 slots past n_tok untouched", [&](std::string & d) {
        d = r.why ? r.why : "taken";
        return r.why == nullptr && gf_untouched(r.out, (size_t) e.n_tok*TOK_F, 8*TOK_F);
    });
}

// the checks of the cap part on its two requests (r: 4102 cells, r3: 4103 cells); the self-check calls it on host-made requests
static void judge_gf4n_om_cap(int n_tok, const gf_res & r, const gf_res & r3) {
    check_on(om_miss(r), "gf4n-om cap: gf4n at 4102 cells == Om at 4102, bits", [&](std::string & d) { return om_equal(r, n_tok, d); });
    check_on(gf_ev(r3), "gf4n-om cap: 4103 cells refused by gf4n, out untouched", [&](std::string & d) {
        d = r3.why ? r3.why : "taken";
        return r3.why != nullptr && std::strstr(r3.why, "n_kv > 4102") != nullptr && gf_untouched(r3.out, 0, r3.n_out);
    });
    // the reference side is gf4n at 4102 (r, taken; its refusal is a FAIL of its own) and the compared side Om at 4103 (r3.om): the
    // gf4n output of r3 is not read here, so its evidence is not needed
    const std::string m3 = gf_ev(r).empty() && r.why != nullptr ? "" : first_miss({ gf_ev(r), om_ev(r3) });
    check_on(m3, "gf4n-om cap: Om at 4103 cells == gf4n at 4102, bits", [&](std::string & d) {
        if (r.why != nullptr) {
            d = std::string("gf4n refused at 4102 cells: ") + r.why;
            return false;
        }
        const gf_cmp c3 = gf_compare(r3.om, r.out, n_tok);
        d = om_detail(r3, c3);
        bool wr = r.why == nullptr;
        for (int t = 0; wr && t < n_tok; ++t) {
            wr = gf_written(r3.om, t);
        }
        return wr && c3.n_diff == 0;
    });
}

// the cap on one list: an oracle and guard check (gf4n refuses 4103 cells, Om there gives the bits of gf4n at 4102), not the selector
static void part_gf4n_om_cap(ggml_backend_t be) {
    const gfx f = gf_cap_fixture();
    const gf_res r = gf_run(be, f, with_om());
    gfx g = f;
    g.n_kv += 1;
    g.k.resize((size_t) g.n_kv*CELL_B, 0);
    g.v.resize((size_t) g.n_kv*CELL_B, 0);
    set_cell(g, g.n_kv - 1, 0, true);
    const gf_res r3 = gf_run(be, g, with_om());
    judge_gf4n_om_cap(f.n_tok, r, r3);
}

// the verdicts ('P', 'F', 'I') of the check lines of a judge in their order, taken without printing or counting them
static std::string verdicts(const std::function<void()> & judge) {
    std::string v;
    g_rec = &v;
    judge();
    g_rec = nullptr;
    return v;
}

// host only: the inputs and the host model of the contract against the oracle, and the statements of the tdz5 cases and of the gf4n
// fixtures
static int self_check() {
    // the guard part compares the outputs with FILL: it must be the value that the byte fill of run() writes
    int32_t filled;
    std::memset(&filled, 0x5E, sizeof(filled));
    check(filled == FILL, "self the guard sentinel is the value of the 0x5E byte fill");
    std::vector<fixture> all = fixtures_rank();
    for (const tdz5 & c : TDZ5) {
        const fixture f = fixture_tdz5(c);
        const int last = (int) (4*c.full + c.tail + c.T) - 1;
        int n_rows = 0;
        for (int t = 0; t < f.n_tok; ++t) {
            n_rows += f.want_fault[t] == FAULT_ROWS;
        }
        char d[160];
        snprintf(d, sizeof(d), "last rank %d (want %d), its pools %d (want %d), rows past 512: %d (want %d)", last, c.last_rank,
                 f.range[2*(f.n_tok - 1) + 1], c.last_pools, n_rows, c.n_rows);
        check(last == c.last_rank && f.range[2*(f.n_tok - 1) + 1] == c.last_pools && n_rows == c.n_rows, (std::string("self tdz5 ") + c.name).c_str(), d);
        all.push_back(f);
    }
    for (const fixture & f : all) {
        const std::string d = diff_all(f, model(f));
        check(d.empty(), ("self model == oracle: " + f.name).c_str(), d);
    }
    const fixture base = fault_base();
    for (const fault_case & c : fault_cases()) {
        fixture f = base;
        c.edit(f, c.tok);
        const out m = model(f);
        const std::string d = diff_all(f, m, c.tok);
        char w[96];
        snprintf(w, sizeof(w), "fault %d (want %d)%s%s", m.fault[c.tok], c.want, d.empty() ? "" : "; ", d.c_str());
        check(m.fault[c.tok] == c.want && d.empty(), (std::string("self fault ") + c.name).c_str(), w);
    }
    gf_self_check();
    {
        // missing evidence: a request without a device buffer, an output not read back or not of the length of the request, an Om that
        // refused; a gf4n refusal with its output read back stays a result (a FAIL) whatever Om did
        gf_res g;
        g.n_out = 10*TOK_F;
        const std::string g0 = gf_ev(g);
        g.alloc = g.asked = g.read = true;
        g.why = nullptr;  // gf4n took the request
        const std::string g1 = gf_ev(g);
        g.out.assign(9*TOK_F, 0.0f);
        const std::string gs = gf_ev(g);
        g.out.assign(10*TOK_F, 0.0f);
        const std::string g2 = gf_ev(g), g3 = gf_ev(g, true);
        g.om_asked = g.om_read = true;
        g.om_why = nullptr;  // Om took the request: gso is missing for its length alone
        g.om.assign(9*TOK_F, 0.0f);
        const std::string gso = gf_ev(g, true);
        g.om = g.out;
        g.om_why = "refused";
        const std::string g4 = gf_ev(g, true), o4 = om_miss(g);
        g.why = "gf4n refused";
        const std::string o5 = om_miss(g);
        g.why = nullptr;
        g.om_why = nullptr;
        const std::string g5 = gf_ev(g, true), o6 = om_miss(g);
        run_res r;
        r.n_rows = 8;
        r.n_tok = 2;
        const std::string r0 = ev(r);
        r.alloc = r.asked = true;
        r.o.rows.assign(8, 0);
        r.o.n_t.assign(2, 0);
        r.o.fault.assign(2, 0);
        const std::string r1 = ev(r);
        r.read = true;
        const std::string r2 = ev(r);
        r.o.rows.assign(7, 0);
        const std::string rs = ev(r);
        check(!g0.empty() && !g1.empty() && !gs.empty() && g2.empty() && !g3.empty() && !gso.empty() && !g4.empty() && !o4.empty() && o5.empty() &&
              g5.empty() && o6.empty() && !r0.empty() && !r1.empty() && !rs.empty() && r2.empty(),
              "self a request without a buffer or a read-back output, or with a refused Om reference, is missing evidence", g0 + " / " + gs + " / " + g4 + " / " + rs);
        // the compare helpers on outputs that are missing or short: never equal, written, NaN or untouched; untouched needs every value
        // of the range (the 8 token slots past n_tok), not one
        const std::vector<float> none, one(TOK_F, NAN), two(2*TOK_F, 1.0f);
        const gf_cmp c0 = gf_compare(none, none, 1), c1 = gf_compare(one, two, 2), c2 = gf_compare(two, two, 2), c3 = gf_compare(two, two, 2, std::vector<char>(1, 0));
        float sv;
        std::memcpy(&sv, &SENTINEL, 4);
        std::vector<float> slots(9*TOK_F, sv), short1(TOK_F + 1, sv);
        const bool s_all = gf_untouched(slots, TOK_F, 8*TOK_F), s_short = gf_untouched(short1, TOK_F, 8*TOK_F);
        slots[4*TOK_F] = 0.0f;
        const bool s_one = gf_untouched(slots, TOK_F, 8*TOK_F);
        char d[160];
        snprintf(d, sizeof(d), "compare: missing %d, short %d, equal %d, short skip %d; slots: all %d, one written %d, 1 of 8 left %d", c0.n_diff, c1.n_diff,
                 c2.n_diff, c3.n_diff, s_all, s_one, s_short);
        check(c0.n_diff == -1 && c1.n_diff == -1 && c2.n_diff == 0 && c3.n_diff == -1 && !gf_written(none, 0) && !gf_written(two, 2) && gf_written(two, 1) &&
              !gf_all_nan(none, 0) && gf_all_nan(one, 0) && !gf_all_nan(one, 1) && !gf_untouched(none, 0, 1) && !gf_untouched(two, 2*TOK_F, 1) &&
              s_all && !s_one && !s_short, "self the compare helpers on a missing or short output: never equal, written, NaN or untouched", d);
        // the backend dir is checked as text before anything is loaded
        check(backend_dir_ok("/abs/dir") && !backend_dir_ok("rel/dir") && !backend_dir_ok("./bin") && !backend_dir_ok("") &&
              !backend_dir_ok("--part") && !backend_dir_ok(nullptr), "self the backend dir must be an absolute path");
    }
    {
        // the cap judge on host-made requests of 9 tokens: Om at 4103 cells needs gf4n at 4102 and Om at 4103, not the gf4n output at
        // 4103; a gf4n refusal at 4102 with its output read back is a FAIL
        float sv;
        std::memcpy(&sv, &SENTINEL, 4);
        const int nt = 9;
        gf_res r;
        r.alloc = r.asked = r.read = r.om_asked = r.om_read = true;
        r.why = r.om_why = nullptr;
        r.n_out = (size_t) (nt + 8)*TOK_F;
        r.out.assign(r.n_out, sv);
        std::fill(r.out.begin(), r.out.begin() + (size_t) nt*TOK_F, 0.25f);
        r.om = r.out;
        gf_res r3 = r;
        r3.why = "n_kv > 4102";
        r3.out.assign(r3.n_out, sv);
        const auto cap = [&]() { judge_gf4n_om_cap(nt, r, r3); };
        const std::string v0 = verdicts(cap);
        r3.read = false;
        r3.out.clear();
        const std::string v1 = verdicts(cap);
        r3.read = true;
        r3.out.assign(r3.n_out, sv);
        r3.om_read = false;
        r3.om.clear();
        const std::string v2 = verdicts(cap);
        r.why = "refused";
        const std::string v3 = verdicts(cap);
        check(v0 == "PPP" && v1 == "PIP" && v2 == "PPI" && v3 == "FPF", "self gf4n-om cap: Om at 4103 cells is judged on the outputs it reads, not on the gf4n output at 4103",
              "taken " + v0 + ", gf4n at 4103 not read " + v1 + ", Om at 4103 not read " + v2 + ", gf4n refused at 4102 " + v3);
    }
    {
        // the fin judge on host-made requests of the fin fixture (21 tokens, 6 empty): the sentinel of each run is judged on its own, so a
        // missing run does not hide a written slot of the other
        float sv;
        std::memcpy(&sv, &SENTINEL, 4);
        gfx f, e;
        std::vector<char> empty;
        gf_fin_fixture(f, e, empty);
        const size_t nt = empty.size();
        gf_res full;
        full.alloc = full.asked = full.read = true;
        full.why = nullptr;
        full.n_out = (nt + 8)*TOK_F;
        full.out.assign(full.n_out, sv);
        std::fill(full.out.begin(), full.out.begin() + nt*TOK_F, 0.5f);
        gf_res re = full;
        for (size_t t = 0; t < nt; ++t) {
            if (empty[t]) {
                std::fill(re.out.begin() + t*TOK_F, re.out.begin() + (t + 1)*TOK_F, NAN);
            }
        }
        const auto fin = [&]() { judge_gf4n_fin(empty, full, re); };
        const std::string v0 = verdicts(fin);
        full.alloc = false;
        re.out[(nt + 3)*TOK_F + 7] = 1.0f;
        const std::string v1 = verdicts(fin);
        full.alloc = true;
        re.out[(nt + 3)*TOK_F + 7] = sv;
        re.alloc = false;
        full.out[(nt + 8)*TOK_F - 1] = 1.0f;
        const std::string v2 = verdicts(fin);
        check(v0 == "PPPPP" && v1 == "PPIFI" && v2 == "IIIIF", "self gf4n fin: the sentinel of each run is judged on its own, a missing run hides no written slot of the other",
              "both taken " + v0 + ", full missing and a mixed slot written " + v1 + ", mixed missing and a full slot written " + v2);
        // the write of the other tokens is judged on the mixed run alone: a missing full run hides no unwritten token (token 2 is not empty)
        re.alloc = true;
        full.out[(nt + 8)*TOK_F - 1] = sv;
        full.alloc = false;
        std::fill(re.out.begin() + 2*TOK_F, re.out.begin() + 3*TOK_F, sv);
        const std::string v3 = verdicts(fin);
        full.alloc = true;
        std::fill(re.out.begin() + 2*TOK_F, re.out.begin() + 3*TOK_F, 0.5f);
        full.out[2*TOK_F + 5] = 0.75f;
        const std::string v4 = verdicts(fin);
        check(!empty[2] && v3 == "PFIPI" && v4 == "PPFPP", "self gf4n fin: the write of the other tokens is judged on the mixed run alone, a missing full run hides no unwritten token",
              "full missing and token 2 of the mixed run unwritten " + v3 + ", token 2 of the full run with other bits " + v4);
    }
    {
        // the poison and non-cell judges on host-made requests of 3 tokens: token 0 NaN and every token finite are judged on the run that
        // must show them alone, so a missing reference run hides no FAIL; a refusal is a FAIL of both lines
        float sv;
        std::memcpy(&sv, &SENTINEL, 4);
        const size_t nt = 3;
        const auto taken = [&]() {
            gf_res r;
            r.alloc = r.asked = r.read = true;
            r.why = nullptr;
            r.n_out = (nt + 8)*TOK_F;
            r.out.assign(r.n_out, sv);
            std::fill(r.out.begin(), r.out.begin() + nt*TOK_F, 0.25f);
            return r;
        };
        gf_res ra = taken(), r0 = taken();
        std::fill(r0.out.begin(), r0.out.begin() + TOK_F, NAN);
        const auto p0 = [&]() { judge_gf4n_poison0((int) nt, ra, r0); };
        const std::string v0 = verdicts(p0);
        ra.alloc = false;
        r0.out[5] = 0.5f;
        const std::string v1 = verdicts(p0);
        ra.alloc = true;
        r0.out[5] = NAN;
        r0.out[TOK_F + 9] = 0.5f;
        const std::string v2 = verdicts(p0);
        r0.out[TOK_F + 9] = 0.25f;
        r0.why = "refused";
        const std::string v3 = verdicts(p0);
        check(v0 == "PP" && v1 == "FI" && v2 == "PF" && v3 == "FF", "self gf4n poison: token 0 NaN is judged on the poisoned run alone, a missing reference run hides no FAIL",
              "taken " + v0 + ", reference missing and token 0 not NaN " + v1 + ", token 1 with other bits " + v2 + ", poisoned run refused " + v3);
        gf_res rb = taken(), rz = taken();
        const auto nc = [&]() { judge_gf4n_noncell((int) nt, 3, rb, rz); };
        const std::string w0 = verdicts(nc);
        rz.alloc = false;
        rb.out[2*TOK_F + 3] = NAN;
        const std::string w1 = verdicts(nc);
        rz.alloc = true;
        rb.out[2*TOK_F + 3] = 0.25f;
        rz.out[TOK_F + 1] = 0.5f;
        const std::string w2 = verdicts(nc);
        rz.out[TOK_F + 1] = 0.25f;
        rb.why = "refused";
        const std::string w3 = verdicts(nc);
        check(w0 == "PP" && w1 == "FI" && w2 == "PF" && w3 == "FF", "self gf4n non-cell entries: every token finite is judged on that run alone, a missing reference run hides no FAIL",
              "taken " + w0 + ", reference missing and a value NaN " + w1 + ", token 1 of the reference with other bits " + w2 + ", run refused " + w3);
    }
    printf("hip-qsa-tok-d0 --self-check: %s (%d passed, %d failed)\n", g_fail == 0 && g_pass > 0 ? "OK" : "FAIL", g_pass, g_fail);
    return g_fail == 0 && g_pass > 0 ? 0 : 1;
}

int main(int argc, char ** argv) {
    if (argc == 2 && std::strcmp(argv[1], "--self-check") == 0) {
        return self_check();
    }
    if (argc < 2 || !backend_dir_ok(argv[1])) {
        fprintf(stderr, "usage: %s ABS_BACKEND_DIR [--part rank|tdz5|nonfin|fault|guards|gf4n|gf4n-fin|gf4n-guards|gf4n-om|gf4n-om-fin|gf4n-om-cap] | --self-check\n", argv[0]);
        return 2;
    }
    const std::vector<std::pair<std::string, void (*)(ggml_backend_t)>> parts = {
        { "rank", part_rank }, { "tdz5", part_tdz5 }, { "nonfin", part_nonfin }, { "fault", part_fault }, { "guards", part_guards },
        { "gf4n", part_gf4n }, { "gf4n-fin", part_gf4n_fin }, { "gf4n-guards", part_gf4n_guards },
        { "gf4n-om", part_gf4n_om }, { "gf4n-om-fin", part_gf4n_om_fin }, { "gf4n-om-cap", part_gf4n_om_cap },
    };
    std::string part;
    for (int i = 2; i < argc; ++i) {
        if (std::strcmp(argv[i], "--part") == 0 && i + 1 < argc && part.empty()) {
            part = argv[++i];
            if (std::none_of(parts.begin(), parts.end(), [&](const auto & p) { return p.first == part; })) {
                fprintf(stderr, "unknown part %s\n", part.c_str());
                return 2;
            }
        } else {
            fprintf(stderr, "unknown or repeated argument %s\n", argv[i]);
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
        printf("INVALID: no GPU device\n");
        return 2;
    }
    g_build = (dz_build_fn) ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(dev), "ggml_backend_qwen4_qsa_tok_dz_build");
    if (!g_build) {
        printf("INVALID: the backend of %s has no ggml_backend_qwen4_qsa_tok_dz_build\n", ggml_backend_dev_name(dev));
        return 2;
    }
    g_gf4n = (gf4n_fn) ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(dev), "ggml_backend_qwen4_qsa_tok_gf4n");
    if (!g_gf4n) {
        printf("INVALID: the backend of %s has no ggml_backend_qwen4_qsa_tok_gf4n\n", ggml_backend_dev_name(dev));
        return 2;
    }
    g_attn = (attn_fn) ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(dev), "ggml_backend_qwen4_qsa_tok_attn");
    if (!g_attn) {
        printf("INVALID: the backend of %s has no ggml_backend_qwen4_qsa_tok_attn\n", ggml_backend_dev_name(dev));
        return 2;
    }
    ggml_backend_t be = ggml_backend_dev_init(dev, nullptr);
    if (!be) {
        printf("INVALID: cannot open %s\n", ggml_backend_dev_name(dev));
        return 2;
    }
    printf("device %s\n", ggml_backend_dev_description(dev));
    // the premise: the device of this backend is gfx1103 with wave size 32 (hipGetDeviceProperties through the backend), else INVALID
    {
        const device_arch_fn arch_of = (device_arch_fn) ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(dev), "ggml_backend_device_arch");
        char arch[64] = {};
        int warp = 0;
        const char * why = arch_of ? arch_of(be, arch, sizeof(arch), &warp) : "the backend has no ggml_backend_device_arch";
        const fixture_premise p = fixture_device_premise(why, arch, warp, "hipGetDeviceProperties of the backend's device");
        printf("%s\n", p.line.c_str());
        if (!p.ok) {
            ggml_backend_free(be);
            return 2;
        }
    }
    for (const auto & [name, fn] : parts) {
        if (part.empty() || part == name) {
            const int p0 = g_pass, f0 = g_fail, i0 = g_invalid;
            fn(be);
            printf("part %s: %d passed, %d failed, %d invalid\n", name.c_str(), g_pass - p0, g_fail - f0, g_invalid - i0);
        }
    }
    ggml_backend_free(be);
    // FAIL first; then missing evidence (an INVALID check, or no check at all)
    const int rc = g_fail > 0 ? 1 : (g_invalid > 0 || g_pass == 0) ? 2 : 0;
    printf("hip-qsa-tok-d0: %s (%d passed, %d failed, %d invalid)\n", rc == 0 ? "OK" : rc == 1 ? "FAIL" : "INVALID", g_pass, g_fail, g_invalid);
    return rc;
}
