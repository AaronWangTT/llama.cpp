// Standalone GPU fixture for the body forms w2qBm and pwBm of the per-token attention F of qwen4 qsa_tok (ggml-cuda/qwen4-qsa-tok-body.cuh;
// no graph uses them yet), reached through ggml_backend_qwen4_qsa_tok_body and ggml_backend_qwen4_qsa_tok_body_wit of the HIP backend,
// against the oracle Om of the same library (ggml_backend_qwen4_qsa_tok_attn, form QWEN4_QSA_TOK_FORM_OM). The body form ids of this
// file are the LOCAL ids of the body procs: 0 = w2qBm, 1 = pwBm (the global ids 5 / 6 of F are refused there). K / V are Q8_0 only.
// K and V are views 64 cells into buffers of n_kv + 128 cells of 3 KV heads: the cells before and after the view and the third head of
// every cell have NaN scales. So a form that loads a wrong cell or head near the view AND uses it gets NaN (a use witness: a load whose
// halves are then ANDed to +0 does not show in the values; the load records of part loads show it).
// Every call first fills out and the 8 tokens after it (one buffer) with a sentinel of its own (1000.5 + the call number), so two outputs
// are equal only where both forms wrote them, and a write past out is seen. Every check stands alone: a body check needs only its own
// calls and the reference it compares with.
//   guards: the refusals of the procs and of the launcher (unknown local ids, the global ids 5 / 6 as local ids, F16 K / V for each id,
//           types, shapes, a list that is not contiguous, overlaps, alignment, a witness of another type, too small, overlapping,
//           not 4-byte aligned or missing): a reason, out unchanged.
//   forms:  lists of 1 to 1024 own rows (n % 16 of 0, 1 and 15, mixed lengths in every block, odd and even step counts in the blocks of
//           w2qBm, a part-filled last block), random order and keys that grow along the list; a list whose steps raise the max (two
//           rises past FTZ) and one whose steps lower it, the maxima checked on the written halves: each form == Om bit for bit.
//   lists:  entries that are not cells, each entry on its own ([-1, c], [-1, c, ...], [c, -1, c], -2, -64, n_kv, n_kv + 63, INT_MIN,
//           INT_MAX, bad entries in three steps, every entry bad), n_t past n_pack, n_t = INT_MAX: each form == Om on the same list,
//           == Om on the list with each bad entry replaced by a cell whose K and V are +0, finite. The cases with a cell after their
//           first bad entry also have a premise: Om of the +0-cell list changes when those cells are +0 cells too, so a form that drops
//           them differs from Om.
//   fin:    tokens with n_t 0, < 0 and INT_MIN between non-empty ones in the blocks of both forms, a block of only empty
//           tokens, a part-filled last block: empty -> NaN in every value; non-empty -> == Om, finite, not the sentinel.
//   poison: ownership: the K / V cells in no list rewritten (NaN, Inf, 1e4 scales) and the entries past n_t of every list
//           pointed at them: out == the clean run == Om; a list that takes a rewritten cell changes its token only; the cells of one
//           token rewritten change that token only.
//   loads:  the WIT instances of the kernels (the same launcher dispatch, the witness of qwen4-qsa-tok-body-limits.h) on the lists of
//           part lists: the identity word of the kernel that ran (the global form id of F and Q8_0: a swap of the local ids shows here,
//           the values cannot show it), the blocks that ran (the tokens per block of the form), no load without a record, and per
//           token every load record (the cell decoded from the byte offset of the address of the load) = the list rule of
//           qwen4-qsa-tok-f.cuh (a real
//           entry that is a cell loads it, a real entry that is
//           not a cell loads nothing, a padding slot loads entry 0 when that is a cell, else nothing; a step the token does not have
//           loads nothing); the values == the run without the witness and == Om.
//   near:   by name: part lists without the cases that would read far outside the buffers of the test if a form used them unchecked
//           (INT_MIN / INT_MAX entries, n_t = INT_MAX). For a first run, and for builds that remove a list check on purpose.
//   time:   by name, report-only: the median time of Om, w2qBm and pwBm on three fixed problems; TIME lines, no checks.
// Lines: "PASS <check>", "FAIL <check>: <detail>" (complete data against the check), "INVALID <check>: <detail>" (no evidence: a tensor
// not allocated, no output of the reference Om, a premise of the case not met); the last line has the totals. rc 0: every check passed;
// 1: a FAIL; 2: an INVALID and no FAIL, or a usage / setup error. Before any part: the device premise (hip-fixture-verdict.h): the
// backend's device, by a property query, is gfx1103 with wave size 32, else the run is INVALID (exit 2) and no part runs.
// Setup: ABS_BACKEND_DIR must be an absolute path before the explicit backend loader runs (the libraries that the binary links load
// before main); then the three procs must be in one file, in ABS_BACKEND_DIR (the line "library <path>" names it; its digest is the
// caller's to check).
//   hip-qsa-tok-body ABS_BACKEND_DIR [--part guards|forms|lists|fin|poison|loads|loads-off|near|time]   (default: the first six)
//   loads-off: run loads with GGML_KPERF_TRACE and GGML_KPERF_OFF both set to qwen4.qsa_pw_pair.
//   hip-qsa-tok-body --plan         every check name of the default parts and of near; no device
//   hip-qsa-tok-body --self-check   host only, no device: the case lists, the load rule, the witness layout, the crafted maxima, the
//                                   plan (unique names, the number locked below)
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-kperf.h"
#include "hip-fixture-verdict.h"
#include "ggml-cuda/qwen4-qsa-tok-body-limits.h"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include <dlfcn.h>

typedef const char * (*device_arch_fn)(ggml_backend_t, char * arch, size_t n, int * warp_size);
typedef const char * (*qsa_tok_attn_fn)(ggml_backend_t, int form, float scale, const ggml_tensor * q, const ggml_tensor * k,
        const ggml_tensor * v, const ggml_tensor * rows, const ggml_tensor * n_t, ggml_tensor * out, int n_rep, float * ms);
typedef const char * (*qsa_tok_body_fn)(ggml_backend_t, int form, const ggml_tensor * q, const ggml_tensor * k, const ggml_tensor * v,
        const ggml_tensor * rows, const ggml_tensor * n_t, ggml_tensor * out, float scale, int n_rep, float * ms);
typedef const char * (*qsa_tok_body_wit_fn)(ggml_backend_t, int form, const ggml_tensor * q, const ggml_tensor * k, const ggml_tensor * v,
        const ggml_tensor * rows, const ggml_tensor * n_t, ggml_tensor * out, float scale, ggml_tensor * wit);

// the number of check names of --plan (default parts and near), locked with the parts below
static constexpr size_t PLAN_CHECKS = 368;

static qsa_tok_attn_fn     g_attn = nullptr;
static qsa_tok_body_fn     g_body = nullptr;
static qsa_tok_body_wit_fn g_wit  = nullptr;
static ggml_backend_t      g_be   = nullptr;
static bool g_plan = false;
static bool g_quiet = false; // plan mode without the PLAN lines (self-check)
static bool g_probe = false; // self-check: report() only keeps the verdict in g_last
static int g_pass = 0;
static int g_fail = 0;
static int g_invalid = 0;
static std::vector<std::string> g_names;

enum verdict { V_PASS, V_FAIL, V_INVALID };
static verdict g_last = V_PASS;

static void report(const std::string & what, verdict v, const std::string & detail = "") {
    if (g_probe) {
        g_last = v;
        return;
    }
    g_names.push_back(what);
    if (g_plan) {
        if (!g_quiet) printf("PLAN %s\n", what.c_str());
        return;
    }
    const char * tag = v == V_PASS ? "PASS" : v == V_FAIL ? "FAIL" : "INVALID";
    (v == V_PASS ? g_pass : v == V_FAIL ? g_fail : g_invalid)++;
    printf("%s %s%s%s\n", tag, what.c_str(), detail.empty() || v == V_PASS ? "" : ": ", v == V_PASS ? "" : detail.c_str());
}

static constexpr int OM = 0;         // QWEN4_QSA_TOK_FORM_OM of the attn hook
static constexpr int W2 = 0, PW = 1; // LOCAL ids of the body procs (QWEN4_QSA_TOK_BODY_W2 / _PW)
enum fid { F_OM, F_W2, F_PW };
static const char * fname(fid f) {
    return f == F_OM ? "Om" : f == F_W2 ? "w2qBm" : "pwBm";
}

static constexpr int D = 256, NH = 16, NKV = 2, MARGIN = 64, GUARD = 8;
static constexpr float SCALE = 0.0625f;
static constexpr size_t ROWB = 272, CELLB = 3 * ROWB;
static constexpr size_t TOKV = (size_t) NH * D;  // values of one token
static constexpr int32_t WIT_FILL = 0x7EADBEEF;  // the value of a witness word before the call

static uint16_t f2h(float x) {
    return ggml_fp32_to_fp16(x);
}
static float h2f(uint16_t h) {
    return ggml_fp16_to_fp32(h);
}
static uint32_t fbits(float x) {
    uint32_t u;
    memcpy(&u, &x, 4);
    return u;
}

// Q8_0 K or V on the host: n_kv cells of the view, each 3 heads of 272 bytes (the view takes heads 0 and 1)
struct kvdata {
    int n_kv = 0;
    std::vector<uint8_t> bytes; // the whole buffer: n_kv + 2 * MARGIN cells
    uint8_t * row(int c, int h) { return bytes.data() + (size_t) (c + MARGIN) * CELLB + (size_t) h * ROWB; }
    const uint8_t * row(int c, int h) const { return bytes.data() + (size_t) (c + MARGIN) * CELLB + (size_t) h * ROWB; }
    // the half that F takes for value d of head h of cell c: RN_f16(half(q) * d)
    float half_at(int c, int h, int d) const {
        const uint8_t * blk = row(c, h) + (d / 32) * 34;
        uint16_t dh;
        memcpy(&dh, blk, 2);
        return h2f(f2h((float) (int8_t) blk[2 + d % 32] * h2f(dh)));
    }
};

// the 2 heads of cell c: Q8_0 blocks with the scale amp / 127 * (0.5 .. 1), all +0 when zero
static void fill_cell(kvdata & kv, int c, std::mt19937 & rng, float amp, bool zero) {
    std::uniform_real_distribution<float> u(-1.0f, 1.0f);
    std::uniform_int_distribution<int> qi(-127, 127);
    for (int h = 0; h < NKV; ++h) {
        uint8_t * r = kv.row(c, h);
        for (int b = 0; b < 8; ++b) {
            const uint16_t dh = zero ? 0 : f2h(amp / 127.0f * (0.75f + 0.25f * u(rng)));
            memcpy(r + 34 * b, &dh, 2);
            for (int i = 0; i < 32; ++i) {
                r[34 * b + 2 + i] = zero ? 0 : (uint8_t) (int8_t) qi(rng);
            }
        }
    }
}

// the scales of both heads of cell c NaN
static void nan_cell(kvdata & kv, int c) {
    const uint16_t nan_h = 0x7E00;
    for (int h = 0; h < NKV; ++h) {
        for (int b = 0; b < 8; ++b) {
            memcpy(kv.row(c, h) + 34 * b, &nan_h, 2);
        }
    }
}

// every scale of the buffer NaN, then the n_kv cells of the view filled
static kvdata make_kv(int n_kv, std::mt19937 & rng, float amp) {
    kvdata kv;
    kv.n_kv = n_kv;
    kv.bytes.assign((size_t) (n_kv + 2 * MARGIN) * CELLB, 1);
    const uint16_t nan_h = 0x7E00;
    for (size_t at = 0; at < kv.bytes.size(); at += 34) {
        memcpy(kv.bytes.data() + at, &nan_h, 2);
    }
    for (int c = 0; c < n_kv; ++c) {
        fill_cell(kv, c, rng, amp, false);
    }
    return kv;
}

struct problem {
    int n_tok = 0, n_pack = 0;
    std::vector<float> q;      // [n_tok][16][256]
    std::vector<int32_t> rows; // [n_tok][n_pack]
    std::vector<int32_t> n_t;  // [n_tok]
};

static problem make_problem(int n_tok, int n_pack, std::mt19937 & rng) {
    problem p;
    p.n_tok = n_tok;
    p.n_pack = n_pack;
    p.q.resize((size_t) n_tok * TOKV);
    std::uniform_real_distribution<float> u(-1.0f, 1.0f);
    for (float & x : p.q) {
        x = u(rng);
    }
    p.rows.assign((size_t) n_tok * n_pack, -1);
    p.n_t.assign(n_tok, 0);
    return p;
}

// own list of token t: n distinct cells of [0, n_cells) in a random order (F takes the list as given)
static void set_list(problem & p, int t, int n, int n_cells, std::mt19937 & rng) {
    std::vector<int32_t> cells(n_cells);
    for (int i = 0; i < n_cells; ++i) {
        cells[i] = i;
    }
    std::shuffle(cells.begin(), cells.end(), rng);
    for (int j = 0; j < n && j < p.n_pack && j < n_cells; ++j) {
        p.rows[(size_t) t * p.n_pack + j] = cells[j];
    }
    p.n_t[t] = n;
}

// the witness words of a problem (n_tok, n_pack) for the body forms
static int64_t wit_words(const problem & p, int n_kv) {
    qwen4_qsa_tok_f_shape s = { p.n_tok, NH, NKV, D, true, (int64_t) ROWB, (int64_t) CELLB, n_kv, p.n_pack };
    return qwen4_qsa_tok_body_wit_words(s, W2);
}

enum rstate { R_PLAN, R_TAKEN, R_REFUSED, R_NOALLOC };
struct result {
    rstate st = R_PLAN;
    std::string why;
    std::vector<float> out;    // the n_tok tokens of out
    std::vector<int32_t> wit;  // the witness (WIT calls)
    bool guard_ok = false;     // the GUARD tokens after out kept the sentinel
    float sentinel = 0.0f;
};

// one call of form f (with wit: the WIT instances through ggml_backend_qwen4_qsa_tok_body_wit): out (and the GUARD tokens after it)
// filled first with the sentinel of the call, the witness with WIT_FILL
static int g_calls = 0;
static result run(fid f, const kvdata & k, const kvdata & v, const problem & p, bool wit = false) {
    result res;
    res.sentinel = 1000.5f + (float) (++g_calls);
    if (g_plan) {
        return res;
    }
    const int64_t n_wit = wit ? wit_words(p, k.n_kv) : 0;
    ggml_init_params ip = { ggml_tensor_overhead() * 16, nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    const int64_t n_buf = k.n_kv + 2 * MARGIN;
    ggml_tensor * kb = ggml_new_tensor_3d(ctx, GGML_TYPE_Q8_0, D, 3, n_buf);
    ggml_tensor * vb = ggml_new_tensor_3d(ctx, GGML_TYPE_Q8_0, D, 3, n_buf);
    ggml_tensor * kk = ggml_view_3d(ctx, kb, D, NKV, k.n_kv, kb->nb[1], kb->nb[2], (size_t) MARGIN * kb->nb[2]);
    ggml_tensor * vv = ggml_view_3d(ctx, vb, D, NKV, v.n_kv, vb->nb[1], vb->nb[2], (size_t) MARGIN * vb->nb[2]);
    ggml_tensor * q = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, NH, p.n_tok);
    ggml_tensor * rows = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, p.n_pack, p.n_tok);
    ggml_tensor * nt = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, p.n_tok);
    ggml_tensor * ob = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, NH, p.n_tok + GUARD);
    ggml_tensor * out = ggml_view_3d(ctx, ob, D, NH, p.n_tok, ob->nb[1], ob->nb[2], 0);
    ggml_tensor * wt = wit ? ggml_new_tensor_1d(ctx, GGML_TYPE_I32, std::max<int64_t>(n_wit, 1)) : nullptr;
    ggml_backend_buffer_t buf = n_wit >= 0 ? ggml_backend_alloc_ctx_tensors(ctx, g_be) : nullptr;
    if (!buf) {
        ggml_free(ctx);
        res.st = R_NOALLOC;
        res.why = n_wit < 0 ? "the fixture's shape has no witness size" : "allocation failed";
        return res;
    }
    if ((size_t) ggml_nbytes(kb) != k.bytes.size() || (size_t) ggml_nbytes(vb) != v.bytes.size() || kk->nb[2] != CELLB || kk->nb[1] != ROWB) {
        res.st = R_NOALLOC;
        res.why = "host and device K / V layouts differ";
    } else {
        ggml_backend_tensor_set(kb, k.bytes.data(), 0, k.bytes.size());
        ggml_backend_tensor_set(vb, v.bytes.data(), 0, v.bytes.size());
        ggml_backend_tensor_set(q, p.q.data(), 0, ggml_nbytes(q));
        ggml_backend_tensor_set(rows, p.rows.data(), 0, ggml_nbytes(rows));
        ggml_backend_tensor_set(nt, p.n_t.data(), 0, ggml_nbytes(nt));
        std::vector<float> all(TOKV * (p.n_tok + GUARD), res.sentinel);
        ggml_backend_tensor_set(ob, all.data(), 0, ggml_nbytes(ob));
        if (wt) {
            res.wit.assign((size_t) ggml_nelements(wt), WIT_FILL);
            ggml_backend_tensor_set(wt, res.wit.data(), 0, ggml_nbytes(wt));
        }
        const char * why = f == F_OM ? g_attn(g_be, OM, SCALE, q, kk, vv, rows, nt, out, 0, nullptr)
                         : wt        ? g_wit(g_be, f == F_W2 ? W2 : PW, q, kk, vv, rows, nt, out, SCALE, wt)
                                     : g_body(g_be, f == F_W2 ? W2 : PW, q, kk, vv, rows, nt, out, SCALE, 0, nullptr);
        ggml_backend_synchronize(g_be);
        ggml_backend_tensor_get(ob, all.data(), 0, ggml_nbytes(ob));
        if (wt) {
            ggml_backend_tensor_get(wt, res.wit.data(), 0, ggml_nbytes(wt));
        }
        res.st = why ? R_REFUSED : R_TAKEN;
        res.why = why ? why : "";
        res.out.assign(all.begin(), all.begin() + TOKV * p.n_tok);
        res.guard_ok = std::all_of(all.begin() + TOKV * p.n_tok, all.end(), [&](float x) { return fbits(x) == fbits(res.sentinel); });
    }
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return res;
}

static bool same_bits(const std::vector<float> & a, const std::vector<float> & b, size_t from, size_t n, std::string * at = nullptr) {
    if (a.size() < from + n || b.size() < from + n || n == 0) {
        if (at) *at = "no values to compare";
        return false;
    }
    for (size_t i = from; i < from + n; ++i) {
        if (fbits(a[i]) != fbits(b[i])) {
            if (at) *at = "first differing value " + std::to_string(i) + " (token " + std::to_string(i / TOKV) + ")";
            return false;
        }
    }
    return true;
}
static bool all_finite(const std::vector<float> & a, size_t from, size_t n) {
    if (a.size() < from + n || n == 0) return false;
    for (size_t i = from; i < from + n; ++i) {
        if (!std::isfinite(a[i])) return false;
    }
    return true;
}
static bool none_is(const std::vector<float> & a, size_t from, size_t n, float sentinel) {
    if (a.size() < from + n || n == 0) return false;
    for (size_t i = from; i < from + n; ++i) {
        if (fbits(a[i]) == fbits(sentinel)) return false;
    }
    return true;
}
static bool all_nan(const std::vector<float> & a, size_t from, size_t n) {
    if (a.size() < from + n || n == 0) return false;
    for (size_t i = from; i < from + n; ++i) {
        if (!std::isnan(a[i])) return false;
    }
    return true;
}

// a reference of a check: an Om call and the values of it that the check compares ([from, from + n))
struct refspan {
    const result * r;
    size_t from, n;
};

// The verdict of a check on the outputs of some calls: FAIL when a form refused the call (its reason is the evidence), else INVALID
// when a reference is not valid (no output, the tokens after out not kept, or a compared value still the sentinel of its call) or a
// form call has no output, else the check. ok() runs only on outputs that exist.
static void judge(const std::string & what, const std::vector<refspan> & refs, const std::vector<const result *> & forms,
                  const std::function<bool(std::string &)> & ok) {
    if (g_plan) {
        report(what, V_PASS);
        return;
    }
    for (const result * r : forms) {
        if (r->st == R_REFUSED) {
            report(what, V_FAIL, "refused: " + r->why);
            return;
        }
    }
    for (const refspan & x : refs) {
        const result * r = x.r;
        if (r->st != R_TAKEN) {
            report(what, V_INVALID, "no reference output: Om " + (r->st == R_REFUSED ? "refused: " + r->why : r->why));
            return;
        }
        if (!r->guard_ok || !none_is(r->out, x.from, x.n, r->sentinel)) {
            report(what, V_INVALID, "the reference Om is not valid: it wrote past out or left its sentinel in the compared values");
            return;
        }
    }
    for (const result * r : forms) {
        if (r->st != R_TAKEN) {
            report(what, V_INVALID, r->why);
            return;
        }
    }
    std::string d;
    const bool good = ok(d);
    report(what, good ? V_PASS : V_FAIL, d);
}

// a premise of a case (on the reference outputs or the host data): not met -> the case cannot tell, INVALID
static void premise(const std::string & what, const std::vector<const result *> & refs, const std::function<bool(std::string &)> & ok) {
    if (g_plan) {
        report(what, V_PASS);
        return;
    }
    for (const result * r : refs) {
        if (r->st != R_TAKEN) {
            report(what, V_INVALID, "no reference output: Om " + (r->st == R_REFUSED ? "refused: " + r->why : r->why));
            return;
        }
    }
    std::string d;
    const bool good = ok(d);
    report(what, good ? V_PASS : V_INVALID, good ? "" : "the case cannot tell: " + d);
}

// ---------------------------------------------------------------- guards

static void part_guards() {
    // each case: 2 tokens, 64 cells, one thing outside what the procs take
    struct gcase {
        const char * name;
        const char * reason; // a substring of the reason that the proc must give
        int form;            // a local id, or a value that is not one
        ggml_type qt, kt, vt, rt;
        int64_t d, nh, nkv, rows_tok, nt_len;
        int special;         // 1: out is q; 2: out shares the bytes of the second token of q; 3: rows with a row stride of 40 entries;
                             // 4: k 2 bytes into its buffer; 5: q 4 bytes into its buffer; through the witness proc: 6 a witness F32,
                             // 7 one word short, 8 sharing the bytes of rows, 9 none, 10 2 bytes into its buffer
    };
    const ggml_type F32 = GGML_TYPE_F32, I32 = GGML_TYPE_I32, Q8 = GGML_TYPE_Q8_0, H = GGML_TYPE_F16;
    const char * shape = "a tensor of another type, shape or buffer";
    const std::vector<gcase> cases = {
        { "local id -1",                    "unknown body form",       -1, F32, Q8, Q8, I32, 256, 16, 2, 2, 2, 0 },
        { "local id 2",                     "unknown body form",       2,  F32, Q8, Q8, I32, 256, 16, 2, 2, 2, 0 },
        { "global id 5 (W2) as a local id", "unknown body form",       5,  F32, Q8, Q8, I32, 256, 16, 2, 2, 2, 0 },
        { "global id 6 (PW) as a local id", "unknown body form",       6,  F32, Q8, Q8, I32, 256, 16, 2, 2, 2, 0 },
        { "w2qBm k and v F16",              "K / V not Q8_0",          W2, F32, H,  H,  I32, 256, 16, 2, 2, 2, 0 },
        { "pwBm k and v F16",               "K / V not Q8_0",          PW, F32, H,  H,  I32, 256, 16, 2, 2, 2, 0 },
        { "k Q8_0, v F16",                  shape,                     W2, F32, Q8, H,  I32, 256, 16, 2, 2, 2, 0 },
        { "q F16",                          shape,                     PW, H,   Q8, Q8, I32, 256, 16, 2, 2, 2, 0 },
        { "rows F32",                       shape,                     W2, F32, Q8, Q8, F32, 256, 16, 2, 2, 2, 0 },
        { "rows of 3 tokens",               shape,                     PW, F32, Q8, Q8, I32, 256, 16, 2, 3, 2, 0 },
        { "rows not contiguous",            shape,                     W2, F32, Q8, Q8, I32, 256, 16, 2, 2, 2, 3 },
        { "n_t of 3 tokens",                shape,                     PW, F32, Q8, Q8, I32, 256, 16, 2, 2, 3, 0 },
        { "n_head 8",                       "n_head != 16",            W2, F32, Q8, Q8, I32, 256, 8,  2, 2, 2, 0 },
        { "head_dim 128",                   "head_dim != 256",         PW, F32, Q8, Q8, I32, 128, 16, 2, 2, 2, 0 },
        { "n_head_kv 1",                    "n_head_kv != 2",          W2, F32, Q8, Q8, I32, 256, 16, 1, 2, 2, 0 },
        { "out is q",                       "out overlaps",            PW, F32, Q8, Q8, I32, 256, 16, 2, 2, 2, 1 },
        { "out over q",                     "out overlaps",            W2, F32, Q8, Q8, I32, 256, 16, 2, 2, 2, 2 },
        { "k 2 bytes into its buffer",      "not 4-byte aligned",      PW, F32, Q8, Q8, I32, 256, 16, 2, 2, 2, 4 },
        { "q 4 bytes into its buffer",      "not 16-byte aligned",     W2, F32, Q8, Q8, I32, 256, 16, 2, 2, 2, 5 },
        { "witness F32",                    shape,                     PW, F32, Q8, Q8, I32, 256, 16, 2, 2, 2, 6 },
        { "witness one word short",         "wit is smaller",          W2, F32, Q8, Q8, I32, 256, 16, 2, 2, 2, 7 },
        { "witness over rows",              "wit overlaps",            PW, F32, Q8, Q8, I32, 256, 16, 2, 2, 2, 8 },
        { "no witness to the witness proc", "wit is needed",           W2, F32, Q8, Q8, I32, 256, 16, 2, 2, 2, 9 },
        { "witness 2 bytes into its buffer", "wit not 4-byte aligned", PW, F32, Q8, Q8, I32, 256, 16, 2, 2, 2, 10 },
    };
    for (const gcase & g : cases) {
        const std::string w = std::string("guards ") + g.name + ": refused, out unchanged";
        if (g_plan) {
            report(w, V_PASS);
            continue;
        }
        ggml_init_params ip = { ggml_tensor_overhead() * 16, nullptr, true };
        ggml_context * ctx = ggml_init(ip);
        const int64_t n_tok = 2, n_kv = 64, n_pack = 32;
        // the witness words of the shape of this case when it is a valid one (2 tokens, n_pack 32)
        const int64_t n_wit = QWEN4_QSA_TOK_BODY_WIT_HEAD + n_tok * 2 * (n_pack / 16) * 256;
        const size_t qrow = ggml_row_size(g.qt, g.d);
        // q and the out of special 2 are views of one base of 3 tokens (+ 16 bytes): q = tokens 0-1, out = tokens 1-2
        ggml_tensor * qb = ggml_new_tensor_1d(ctx, g.qt, g.d * g.nh * (n_tok + 1) + 16);
        ggml_tensor * q = ggml_view_3d(ctx, qb, g.d, g.nh, n_tok, qrow, qrow * g.nh, g.special == 5 ? 4 : 0);
        ggml_tensor * kb = ggml_new_tensor_3d(ctx, g.kt, g.d, g.nkv, n_kv + 1);
        ggml_tensor * k = ggml_view_3d(ctx, kb, g.d, g.nkv, n_kv, kb->nb[1], kb->nb[2], g.special == 4 ? 2 : 0);
        ggml_tensor * v = ggml_new_tensor_3d(ctx, g.vt, g.d, g.nkv, n_kv);
        // rows: a view of rb (special 3: a row stride of 40 entries; special 8: rb is also the witness)
        ggml_tensor * rb = ggml_new_tensor_1d(ctx, g.rt, 40 * g.rows_tok + n_wit);
        ggml_tensor * rows = ggml_view_2d(ctx, rb, n_pack, g.rows_tok, (g.special == 3 ? 40 : n_pack) * ggml_type_size(g.rt), 0);
        ggml_tensor * nt = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, g.nt_len);
        ggml_tensor * out = g.special == 1 ? q
                          : g.special == 2 ? ggml_view_3d(ctx, qb, g.d, g.nh, n_tok, qrow, qrow * g.nh, qrow * g.nh)
                          : ggml_new_tensor_3d(ctx, GGML_TYPE_F32, g.d, g.nh, n_tok);
        // special 10: a view 2 bytes into a buffer of n_wit + 1 words (refused before any launch, nothing reads or writes it)
        ggml_tensor * wb = g.special == 10 ? ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_wit + 1) : nullptr;
        ggml_tensor * wit = g.special == 6  ? ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n_wit)
                          : g.special == 7  ? ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_wit - 1)
                          : g.special == 8  ? ggml_view_1d(ctx, rb, n_wit, 0)
                          : g.special == 10 ? ggml_view_1d(ctx, wb, n_wit, 2)
                          : nullptr;
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, g_be);
        if (!buf) {
            report(w, V_INVALID, "allocation failed");
            ggml_free(ctx);
            continue;
        }
        ggml_backend_buffer_clear(buf, 0);
        std::vector<uint8_t> pat(ggml_nbytes(out));
        for (size_t i = 0; i < pat.size(); ++i) {
            pat[i] = (uint8_t) (0x5A ^ (i * 7));
        }
        ggml_backend_tensor_set(out, pat.data(), 0, pat.size());
        const char * why = g.special >= 6 ? g_wit(g_be, g.form, q, k, v, rows, nt, out, SCALE, wit)
                                          : g_body(g_be, g.form, q, k, v, rows, nt, out, SCALE, 0, nullptr);
        ggml_backend_synchronize(g_be);
        std::vector<uint8_t> after(pat.size());
        ggml_backend_tensor_get(out, after.data(), 0, after.size());
        const bool ok = why != nullptr && strstr(why, g.reason) != nullptr && after == pat;
        report(w, ok ? V_PASS : V_FAIL, std::string("reason: ") + (why ? why : "(taken)") + (after == pat ? "" : ", out changed"));
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    }
}

// ---------------------------------------------------------------- forms

// Om, w2qBm and pwBm on one problem: 5 checks
static void compare_forms(const std::string & tag, const kvdata & k, const kvdata & v, const problem & p) {
    const result om = run(F_OM, k, v, p), w2 = run(F_W2, k, v, p), pw = run(F_PW, k, v, p);
    const size_t n = TOKV * p.n_tok;
    premise(tag + ": Om every value finite and written, the tokens after out kept", { &om }, [&](std::string & d) {
        d = "Om";
        return all_finite(om.out, 0, n) && none_is(om.out, 0, n, om.sentinel) && om.guard_ok;
    });
    for (const result * r : { &w2, &pw }) {
        const std::string fn = fname(r == &w2 ? F_W2 : F_PW);
        judge(tag + ": " + fn + " == Om bit for bit", { { &om, 0, n } }, { r }, [&](std::string & d) { return same_bits(r->out, om.out, 0, n, &d); });
        judge(tag + ": " + fn + " every value finite and written, the tokens after out kept", {}, { r }, [&](std::string &) {
            return all_finite(r->out, 0, n) && none_is(r->out, 0, n, r->sentinel) && r->guard_ok;
        });
    }
}

// the crafted lists of part forms: K halves constant over the 16 cells of a step, q all 1, so every score of step j is
// 256 half(scale) c = 16 c. Token 0 takes the steps in the order of kc (the max rises at every step, by more than -FTZ = 20 twice),
// token 1 in the reverse order (the max of step 0 stays).
static const float kc[6] = { 0.01f, 0.5f, 1.5f, 3.0f, 3.2f, 6.0f };

static kvdata crafted_k(std::mt19937 & rng) {
    kvdata k = make_kv(96, rng, 1.0f);
    for (int c = 0; c < 96; ++c) {
        for (int h = 0; h < NKV; ++h) {
            uint8_t * r = k.row(c, h);
            for (int b = 0; b < 8; ++b) {
                const uint16_t dh = f2h(kc[c / 16] / 64.0f);
                memcpy(r + 34 * b, &dh, 2);
                memset(r + 34 * b + 2, 64, 32);
            }
        }
    }
    return k;
}

// the step maxima of the scores of the crafted K on the halves as written (head 0; both heads are the same)
static std::vector<double> crafted_maxima(const kvdata & k) {
    const double qh = h2f(f2h(h2f(f2h(SCALE)) * 1.0f));
    std::vector<double> m(6, -INFINITY);
    for (int st = 0; st < 6; ++st) {
        for (int c = 16 * st; c < 16 * st + 16; ++c) {
            double acc = 0.0;
            for (int d = 0; d < D; ++d) {
                acc += qh * k.half_at(c, 0, d);
            }
            m[st] = std::max(m[st], acc);
        }
    }
    return m;
}

// rises of the max along token 0: each > 0; rises 3 (step 2 -> 3) and 5 (step 4 -> 5) past FTZ, the others not
static bool crafted_ok(const std::vector<double> & m, std::string & d) {
    char b[200];
    snprintf(b, sizeof(b), "step maxima %.4g %.4g %.4g %.4g %.4g %.4g", m[0], m[1], m[2], m[3], m[4], m[5]);
    d = b;
    bool ok = true;
    for (int s = 1; s < 6; ++s) {
        const double rise = m[s] - m[s - 1];
        const bool past = s == 3 || s == 5;
        ok = ok && rise > 0.0 && (past ? rise > 20.0 : rise < 20.0);
    }
    return ok;
}

static void part_forms() {
    std::mt19937 rng(21);
    const int n_kv = 1100;
    const std::vector<int> lens = { 1, 15, 16, 17, 31, 32, 33, 47, 48, 49, 255, 256, 257, 272, 513, 1000, 1024, 2 };
    {
        kvdata k = make_kv(n_kv, rng, 1.0f), v = make_kv(n_kv, rng, 1.0f);
        problem p = make_problem((int) lens.size(), 1024, rng);
        for (int t = 0; t < p.n_tok; ++t) {
            set_list(p, t, lens[t], n_kv, rng);
        }
        compare_forms("forms lengths, random order", k, v, p);
    }
    {
        // keys that grow along the cell index, the cells of a list ascending: later entries have the larger keys
        kvdata k = make_kv(n_kv, rng, 1.0f), v = make_kv(n_kv, rng, 1.0f);
        for (int c = 0; c < n_kv; ++c) {
            fill_cell(k, c, rng, 0.25f + 2.0f * c / n_kv, false);
        }
        problem p = make_problem((int) lens.size(), 1024, rng);
        for (int t = 0; t < p.n_tok; ++t) {
            set_list(p, t, lens[t], n_kv, rng);
            std::sort(p.rows.begin() + (size_t) t * p.n_pack, p.rows.begin() + (size_t) t * p.n_pack + lens[t]);
        }
        compare_forms("forms lengths, rising keys", k, v, p);
    }
    {
        // step counts 1 .. 8 in one pwBm block (two w2qBm blocks: 1 2 3 4 and 5 6 7 8, odd last pairs), n % 16 of 0, 1 and 15
        const std::vector<int> ln = { 16, 17, 47, 49, 79, 96, 97, 127 };
        kvdata k = make_kv(300, rng, 1.0f), v = make_kv(300, rng, 1.0f);
        problem p = make_problem(8, 128, rng);
        for (int t = 0; t < 8; ++t) {
            set_list(p, t, ln[t], 300, rng);
        }
        compare_forms("forms step counts 1 to 8", k, v, p);
    }
    {
        kvdata k = crafted_k(rng), v = make_kv(96, rng, 1.0f);
        premise("forms crafted max: the written halves raise the max at every step, twice past FTZ", {}, [&](std::string & d) {
            return crafted_ok(crafted_maxima(k), d);
        });
        problem p = make_problem(2, 96, rng);
        std::fill(p.q.begin(), p.q.end(), 1.0f);
        for (int j = 0; j < 96; ++j) {
            p.rows[j] = j;
            p.rows[96 + j] = 16 * (5 - j / 16) + j % 16;
        }
        p.n_t[0] = p.n_t[1] = 96;
        compare_forms("forms crafted max rising and falling", k, v, p);
    }
}

// ---------------------------------------------------------------- lists

struct lcase {
    const char * name;
    std::vector<std::pair<int, int32_t>> bad; // (entry, value): entries that are not cells
    int n, n_t;                               // own entries written, n_t given
    bool far;                                 // unchecked, it would read far outside the buffers
};

static constexpr int LP = 48, LKV = 300, LZC = LKV - 1; // n_pack, n_kv and the +0 cell of the list cases

static std::vector<lcase> list_cases(bool near) {
    std::vector<lcase> cs = {
        { "[-1, c, ...]: entry 0 -1, n 18",       { { 0, -1 } },                                    18, 18,      false },
        { "[-1, c]: entry 0 -1, n 2",             { { 0, -1 } },                                    2,  2,       false },
        { "[c, -1, c]: entry 1 -1, n 3",          { { 1, -1 } },                                    3,  3,       false },
        { "entry 5 -2",                           { { 5, -2 } },                                    20, 20,      false },
        { "entry 17 -64",                         { { 17, -64 } },                                  33, 33,      false },
        { "entry 3 n_kv",                         { { 3, LKV } },                                   16, 16,      false },
        { "entry 31 n_kv + 63",                   { { 31, LKV + 63 } },                             40, 40,      false },
        { "entry 0 n_kv, n 1",                    { { 0, LKV } },                                   1,  1,       false },
        { "entry 0 -2, n 17",                     { { 0, -2 } },                                    17, 17,      false },
        { "every entry not a cell, n 3",          { { 0, -1 }, { 1, LKV }, { 2, -7 } },             3,  3,       false },
        { "bad entries in three steps",           { { 2, -1 }, { 21, LKV + 1 }, { 47, -3 } },       48, 48,      false },
        { "entry 1 INT_MIN",                      { { 1, INT_MIN } },                               17, 17,      true },
        { "entry 15 INT_MAX",                     { { 15, INT_MAX } },                              16, 16,      true },
        { "n_t = n_pack + 1",                     {},                                               LP, LP + 1,  false },
        { "n_t = INT_MAX",                        {},                                               LP, INT_MAX, true },
        { "a plain list after them",              {},                                               29, 29,      false },
    };
    if (near) {
        cs.erase(std::remove_if(cs.begin(), cs.end(), [](const lcase & c) { return c.far; }), cs.end());
    }
    return cs;
}

// the lists of the cases, one token per case: p as given; z: each bad real entry -> LZC, n_t cut to [0, LP]; zp: z with the cells after
// the first bad entry LZC too (the premise; has_after: such a cell exists)
struct case_lists {
    problem p, z, zp;
    std::vector<char> has_after;
};

static case_lists make_case_lists(const std::vector<lcase> & cs, std::mt19937 & rng) {
    case_lists L;
    L.p = make_problem((int) cs.size(), LP, rng);
    for (int t = 0; t < L.p.n_tok; ++t) {
        set_list(L.p, t, cs[t].n, LKV - 1, rng);
    }
    L.z = L.zp = L.p;
    L.has_after.assign(cs.size(), 0);
    for (int t = 0; t < L.p.n_tok; ++t) {
        int32_t * p = &L.p.rows[(size_t) t * LP];
        int32_t * z = &L.z.rows[(size_t) t * LP];
        int32_t * zp = &L.zp.rows[(size_t) t * LP];
        int first_bad = LP;
        for (const auto & [j, val] : cs[t].bad) {
            p[j] = val;
            first_bad = std::min(first_bad, j);
        }
        const int n = std::min(std::max(cs[t].n_t, 0), LP);
        for (int j = 0; j < LP; ++j) {
            const bool real = j < n, cell = p[j] >= 0 && p[j] < LKV;
            z[j] = real ? (cell ? p[j] : LZC) : p[j];
            zp[j] = real && j > first_bad ? LZC : z[j];
            if (real && j > first_bad && cell) L.has_after[t] = 1;
        }
        L.z.n_t[t] = L.zp.n_t[t] = n;
        L.p.n_t[t] = cs[t].n_t;
    }
    return L;
}

// the K / V of the list cases: LZC has +0 K and V
static void list_kv(std::mt19937 & rng, kvdata & k, kvdata & v) {
    k = make_kv(LKV, rng, 1.0f);
    v = make_kv(LKV, rng, 1.0f);
    fill_cell(k, LZC, rng, 0.0f, true);
    fill_cell(v, LZC, rng, 0.0f, true);
}

static void lists(bool near) {
    std::mt19937 rng(31);
    const std::string tag = near ? "near" : "lists";
    kvdata k, v;
    list_kv(rng, k, v);
    const std::vector<lcase> cs = list_cases(near);
    const case_lists L = make_case_lists(cs, rng);
    const result om = run(F_OM, k, v, L.p), oz = run(F_OM, k, v, L.z), ozp = run(F_OM, k, v, L.zp);
    const result w2 = run(F_W2, k, v, L.p), pw = run(F_PW, k, v, L.p);
    for (int t = 0; t < L.p.n_tok; ++t) {
        const size_t at = (size_t) t * TOKV;
        const std::string c = tag + " " + cs[t].name + ": ";
        for (const result * r : { &w2, &pw }) {
            const std::string fn = fname(r == &w2 ? F_W2 : F_PW);
            judge(c + fn + " == Om", { { &om, at, TOKV } }, { r }, [&](std::string & d) { return same_bits(r->out, om.out, at, TOKV, &d); });
            judge(c + fn + " == Om of the +0-cell list", { { &oz, at, TOKV } }, { r }, [&](std::string & d) { return same_bits(r->out, oz.out, at, TOKV, &d); });
            judge(c + fn + " finite", {}, { r }, [&](std::string &) { return all_finite(r->out, at, TOKV); });
        }
        if (L.has_after[t]) {
            premise(c + "premise, the cells after the first bad entry change Om", { &oz, &ozp }, [&](std::string & d) {
                d = "Om of the +0-cell list == Om with the cells after the first bad entry +0";
                return !same_bits(oz.out, ozp.out, at, TOKV);
            });
        }
    }
    for (const result * r : { &om, &oz, &ozp }) {
        const char * which = r == &om ? "of the lists" : r == &oz ? "of the +0-cell lists" : "of the premise lists";
        premise(tag + ": Om " + which + " keeps the tokens after out", { r }, [&](std::string & d) {
            d = "Om wrote past out";
            return r->guard_ok;
        });
    }
    for (const result * r : { &w2, &pw }) {
        judge(tag + ": " + fname(r == &w2 ? F_W2 : F_PW) + " keeps the tokens after out", {}, { r }, [&](std::string &) { return r->guard_ok; });
    }
}

static void part_lists() {
    lists(false);
}
static void part_near() {
    lists(true);
}

// ---------------------------------------------------------------- loads (the WIT instances)

// the cell that the load of row j (= 16 s + r) of token t must read by the list rule of qwen4-qsa-tok-f.cuh, -1 = nothing
static int32_t load_rule(const problem & p, int t, int j, int n_kv) {
    const int n = std::min(std::max(p.n_t[t], 0), p.n_pack);
    const int32_t * L = &p.rows[(size_t) t * p.n_pack];
    const auto cell = [&](int32_t c) { return c >= 0 && c < n_kv; };
    if (j < n) {
        return cell(L[j]) ? L[j] : -1;
    }
    return n > 0 && cell(L[0]) ? L[0] : -1;
}

// a load record (two words at at, low first): untouched (both words WIT_FILL as the caller wrote them), nothing loaded (-1), or the
// byte offset from the K / V pointer; that offset minus the head and part offsets must be a whole number of cells below n_kv, else bad.
// The checks are done on the unsigned offset before any subtraction.
enum rec_kind { REC_UNTOUCHED, REC_NONE, REC_CELL, REC_BAD };
struct wrec {
    rec_kind kind;
    int32_t cell;
};
static wrec record_cell(const std::vector<int32_t> & wit, size_t at, int h, int ph, int pl, int n_kv) {
    const uint32_t lo = (uint32_t) wit[at], hi = (uint32_t) wit[at + 1];
    if (lo == (uint32_t) WIT_FILL && hi == (uint32_t) WIT_FILL) {
        return { REC_UNTOUCHED, 0 };
    }
    if (lo == 0xFFFFFFFFu && hi == 0xFFFFFFFFu) {
        return { REC_NONE, -1 };
    }
    const uint64_t off = ((uint64_t) hi << 32) | lo;
    const uint64_t head = (uint64_t) h * ROWB + 68u * (uint64_t) (2 * (ph % 2) + pl);
    if ((off >> 63) != 0 || off < head || (off - head) % CELLB != 0 || (off - head) / CELLB >= (uint64_t) n_kv) {
        return { REC_BAD, 0 };
    }
    return { REC_CELL, (int32_t) ((off - head) / CELLB) };
}

// every record of token t: steps of the list = the rule, later steps nothing (-1) or not written (WIT_FILL)
static bool records_ok(const std::vector<int32_t> & wit, const problem & p, int t, int n_kv, std::string & d) {
    const int S = (p.n_pack + 15) / 16;
    const int ns = (std::min(std::max(p.n_t[t], 0), p.n_pack) + 15) / 16;
    for (int h = 0; h < NKV; ++h) {
        for (int s = 0; s < S; ++s) {
            for (int r = 0; r < 16; ++r) {
                for (int ph = 0; ph < 4; ++ph) {
                    for (int pl = 0; pl < 2; ++pl) {
                        const size_t at = qwen4_qsa_tok_body_wit_at(t, h, s, r, ph, pl, S);
                        if (at + 1 >= wit.size()) {
                            d = "witness too short";
                            return false;
                        }
                        const wrec got = record_cell(wit, at, h, ph, pl, n_kv);
                        const int32_t want = s < ns ? load_rule(p, t, 16 * s + r, n_kv) : -1;
                        const bool ok = s >= ns ? got.kind == REC_UNTOUCHED || got.kind == REC_NONE
                                      : want < 0 ? got.kind == REC_NONE
                                      : got.kind == REC_CELL && got.cell == want;
                        if (!ok) {
                            static const char * kinds[] = { "untouched", "nothing", "cell", "bad" };
                            char b[200];
                            snprintf(b, sizeof(b), "head %d step %d row %d phase %d part %d: %s %d, the rule %d", h, s, r, ph, pl, kinds[got.kind], got.cell, want);
                            d = b;
                            return false;
                        }
                    }
                }
            }
        }
    }
    return true;
}

static void part_loads() {
    std::mt19937 rng(31);
    kvdata k, v;
    list_kv(rng, k, v);
    const std::vector<lcase> cs = list_cases(false);
    const case_lists L = make_case_lists(cs, rng);
    const problem & p = L.p;
    const result om = run(F_OM, k, v, p);
    for (const fid f : { F_W2, F_PW }) {
        const result rn = run(f, k, v, p), rw = run(f, k, v, p, true);
        const std::string fn = fname(f);
        const int form = f == F_W2 ? QWEN4_QSA_TOK_FORM_W2 : QWEN4_QSA_TOK_FORM_PW;
        const int32_t id = qwen4_qsa_tok_body_wit_id(form);
        const int tpb = f == F_W2 ? QWEN4_QSA_TOK_BODY_W2_TOK : QWEN4_QSA_TOK_BODY_PW_TOK;
        const int32_t blocks = 2 * ((p.n_tok + tpb - 1) / tpb);
        char b[200];
        snprintf(b, sizeof(b), "loads %s: identity word 0x%08x (form %d of F, Q8_0) from the call of local id %d", fn.c_str(), (unsigned) id, form,
                 f == F_W2 ? W2 : PW);
        judge(b, {}, { &rw }, [&](std::string & d) {
            d = rw.wit.empty() ? "no witness" : "word " + std::to_string(rw.wit[QWEN4_QSA_TOK_BODY_WIT_ID]);
            return !rw.wit.empty() && rw.wit[QWEN4_QSA_TOK_BODY_WIT_ID] == id;
        });
        snprintf(b, sizeof(b), "loads %s: %d blocks ran (%d tokens of a KV head per block)", fn.c_str(), blocks, tpb);
        judge(b, {}, { &rw }, [&](std::string & d) {
            d = rw.wit.empty() ? "no witness" : "blocks " + std::to_string(rw.wit[QWEN4_QSA_TOK_BODY_WIT_BLOCKS]);
            return !rw.wit.empty() && rw.wit[QWEN4_QSA_TOK_BODY_WIT_BLOCKS] == blocks;
        });
        judge("loads " + fn + ": no load without a record", {}, { &rw }, [&](std::string & d) {
            d = rw.wit.empty() ? "no witness" : "loads " + std::to_string(rw.wit[QWEN4_QSA_TOK_BODY_WIT_FAR]);
            return !rw.wit.empty() && rw.wit[QWEN4_QSA_TOK_BODY_WIT_FAR] == 0;
        });
        for (int t = 0; t < p.n_tok; ++t) {
            judge("loads " + fn + " " + cs[t].name + ": every load record is the list rule", {}, { &rw }, [&](std::string & d) {
                return records_ok(rw.wit, p, t, LKV, d);
            });
        }
        judge("loads " + fn + ": the values of the witness run == the run without it", {}, { &rw, &rn }, [&](std::string & d) {
            return same_bits(rw.out, rn.out, 0, TOKV * p.n_tok, &d);
        });
        judge("loads " + fn + ": the values of the witness run == Om", { { &om, 0, TOKV * p.n_tok } }, { &rw }, [&](std::string & d) {
            return same_bits(rw.out, om.out, 0, TOKV * p.n_tok, &d);
        });
    }
}

// ---------------------------------------------------------------- fin

static void part_fin() {
    std::mt19937 rng(41);
    const int n_kv = 200;
    kvdata k = make_kv(n_kv, rng, 1.0f), v = make_kv(n_kv, rng, 1.0f);
    // pwBm blocks: tokens 0-7 mixed, 8-15 all empty, 16-20 part-filled; w2qBm blocks of 4: mixed, mixed, empty, empty, mixed, part-filled
    const std::vector<int> nts = { 5, 0, 16, -3, 1, 0, 33, 64, 0, 0, 0, 0, 0, 0, 0, 0, INT_MIN, 17, -1, 0, 48 };
    problem p = make_problem((int) nts.size(), 64, rng);
    for (int t = 0; t < p.n_tok; ++t) {
        set_list(p, t, std::max(nts[t], 0), n_kv, rng);
        p.n_t[t] = nts[t];
    }
    const result om = run(F_OM, k, v, p), w2 = run(F_W2, k, v, p), pw = run(F_PW, k, v, p);
    premise("fin: Om keeps the tokens after out", { &om }, [&](std::string & d) {
        d = "Om wrote past out";
        return om.guard_ok;
    });
    for (const result * r : { &w2, &pw }) {
        const std::string fn = fname(r == &w2 ? F_W2 : F_PW);
        for (int t = 0; t < p.n_tok; ++t) {
            const size_t at = (size_t) t * TOKV;
            const std::string w = "fin " + fn + " token " + std::to_string(t) + " (n_t " + std::to_string(nts[t]) + ")";
            if (nts[t] > 0) {
                judge(w + ": == Om", { { &om, at, TOKV } }, { r }, [&](std::string & d) { return same_bits(r->out, om.out, at, TOKV, &d); });
                judge(w + ": finite, not the sentinel", {}, { r }, [&](std::string &) {
                    return all_finite(r->out, at, TOKV) && none_is(r->out, at, TOKV, r->sentinel);
                });
            } else {
                judge(w + ": NaN in every value", {}, { r }, [&](std::string &) { return all_nan(r->out, at, TOKV); });
            }
        }
        judge("fin " + fn + ": keeps the tokens after out", {}, { r }, [&](std::string &) { return r->guard_ok; });
    }
}

// ---------------------------------------------------------------- poison

static void part_poison() {
    std::mt19937 rng(51);
    const int n_kv = 400, P = 120;
    kvdata k = make_kv(n_kv, rng, 1.0f), v = make_kv(n_kv, rng, 1.0f);
    const int lens[8] = { 37, 120, 3, 80, 16, 1, 50, 23 };
    problem pa = make_problem(8, P, rng);
    std::vector<char> used(n_kv, 0);
    std::vector<int32_t> cells(n_kv);
    for (int i = 0; i < n_kv; ++i) cells[i] = i;
    std::shuffle(cells.begin(), cells.end(), rng);
    int at = 0;
    for (int t = 0; t < 8; ++t) {
        for (int j = 0; j < lens[t]; ++j) {
            pa.rows[(size_t) t * P + j] = cells[at];
            used[cells[at++]] = 1;
        }
        pa.n_t[t] = lens[t];
    }
    // the cells in no list: NaN, Inf and 1e4 scales in turn; pb = pa with the entries past n_t pointed at them
    std::vector<int32_t> unused;
    kvdata k2 = k, v2 = v;
    for (int c = 0; c < n_kv; ++c) {
        if (used[c]) continue;
        const int kind = (int) unused.size() % 3;
        if (kind == 0) {
            nan_cell(k2, c);
            nan_cell(v2, c);
        } else {
            fill_cell(k2, c, rng, kind == 1 ? INFINITY : 1.0e4f, false);
            fill_cell(v2, c, rng, kind == 1 ? INFINITY : 1.0e4f, false);
        }
        unused.push_back(c);
    }
    problem pb = pa;
    for (int t = 0; t < 8; ++t) {
        for (int j = lens[t]; j < P; ++j) {
            pb.rows[(size_t) t * P + j] = unused[(size_t) (t * P + j) % unused.size()];
        }
    }
    // token 2 takes a 1e4 cell as its last entry; token 1's cells rewritten
    problem pc = pb;
    pc.rows[(size_t) 2 * P + 2] = unused[2];
    kvdata k3 = k2, v3 = v2;
    for (int j = 0; j < lens[1]; ++j) {
        fill_cell(k3, pa.rows[(size_t) P + j], rng, 2.0f, false);
        fill_cell(v3, pa.rows[(size_t) P + j], rng, 2.0f, false);
    }
    const result omb = run(F_OM, k2, v2, pb);
    premise("poison: " + std::to_string(unused.size()) + " cells in no list (the plan: " + std::to_string(n_kv - 330) + "), Om finite and keeps the tokens after out",
            { &omb }, [&](std::string & d) {
                d = "cells or Om";
                return unused.size() == (size_t) (n_kv - 330) && all_finite(omb.out, 0, 8 * TOKV) && omb.guard_ok;
            });
    for (const fid f : { F_W2, F_PW }) {
        const result a = run(f, k, v, pa), b = run(f, k2, v2, pb), c = run(f, k2, v2, pc), d3 = run(f, k3, v3, pb);
        const size_t n = TOKV * 8;
        const std::string fn = std::string("poison ") + fname(f);
        judge(fn + ": the cells in no list rewritten, the entries past n_t pointed at them: out == the clean run", {}, { &a, &b },
              [&](std::string & d) { return same_bits(b.out, a.out, 0, n, &d); });
        judge(fn + ": the poisoned run == Om", { { &omb, 0, n } }, { &b }, [&](std::string & d) { return same_bits(b.out, omb.out, 0, n, &d); });
        judge(fn + ": the poisoned run is finite", {}, { &b }, [&](std::string &) { return all_finite(b.out, 0, n); });
        judge(fn + " control: a list that takes a rewritten cell changes its token only", {}, { &b, &c }, [&](std::string &) {
            return !same_bits(c.out, b.out, 2 * TOKV, TOKV) && same_bits(c.out, b.out, 0, 2 * TOKV) && same_bits(c.out, b.out, 3 * TOKV, 5 * TOKV);
        });
        judge(fn + ": the cells of token 1 rewritten change token 1 and no other token", {}, { &b, &d3 }, [&](std::string &) {
            return !same_bits(d3.out, b.out, TOKV, TOKV) && same_bits(d3.out, b.out, 0, TOKV) && same_bits(d3.out, b.out, 2 * TOKV, 6 * TOKV);
        });
        for (const result * r : { &a, &b, &c, &d3 }) {
            const char * which = r == &a ? "clean run" : r == &b ? "poisoned run" : r == &c ? "control run" : "run with the cells of token 1 rewritten";
            judge(fn + ": the " + which + " keeps the tokens after out", {}, { r }, [&](std::string &) { return r->guard_ok; });
        }
    }
}

// ---------------------------------------------------------------- time (report-only)

static void part_time() {
    struct tcase { const char * name; int n_tok, n, n_pack, n_kv; };
    const tcase cs[] = { { "T17 n1024", 17, 1024, 1024, 4096 }, { "T64 n2048", 64, 2048, 2304, 4096 }, { "T256 n512", 256, 512, 512, 4096 } };
    for (const tcase & c : cs) {
        std::mt19937 rng(61);
        kvdata k = make_kv(c.n_kv, rng, 1.0f), v = make_kv(c.n_kv, rng, 1.0f);
        problem p = make_problem(c.n_tok, c.n_pack, rng);
        for (int t = 0; t < c.n_tok; ++t) set_list(p, t, c.n, c.n_kv, rng);
        ggml_init_params ip = { ggml_tensor_overhead() * 16, nullptr, true };
        ggml_context * ctx = ggml_init(ip);
        const int64_t n_buf = c.n_kv + 2 * MARGIN;
        ggml_tensor * kb = ggml_new_tensor_3d(ctx, GGML_TYPE_Q8_0, D, 3, n_buf);
        ggml_tensor * vb = ggml_new_tensor_3d(ctx, GGML_TYPE_Q8_0, D, 3, n_buf);
        ggml_tensor * kk = ggml_view_3d(ctx, kb, D, NKV, c.n_kv, kb->nb[1], kb->nb[2], (size_t) MARGIN * kb->nb[2]);
        ggml_tensor * vv = ggml_view_3d(ctx, vb, D, NKV, c.n_kv, vb->nb[1], vb->nb[2], (size_t) MARGIN * vb->nb[2]);
        ggml_tensor * q = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, NH, c.n_tok);
        ggml_tensor * rows = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, c.n_pack, c.n_tok);
        ggml_tensor * nt = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, c.n_tok);
        ggml_tensor * out = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, NH, c.n_tok);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, g_be);
        if (!buf) {
            printf("TIME %s: allocation failed\n", c.name);
            ggml_free(ctx);
            continue;
        }
        ggml_backend_tensor_set(kb, k.bytes.data(), 0, k.bytes.size());
        ggml_backend_tensor_set(vb, v.bytes.data(), 0, v.bytes.size());
        ggml_backend_tensor_set(q, p.q.data(), 0, ggml_nbytes(q));
        ggml_backend_tensor_set(rows, p.rows.data(), 0, ggml_nbytes(rows));
        ggml_backend_tensor_set(nt, p.n_t.data(), 0, ggml_nbytes(nt));
        for (const fid f : { F_OM, F_W2, F_PW }) {
            std::vector<float> ms;
            const char * why = nullptr;
            for (int round = 0; round < 7 && !why; ++round) {
                float m = 0.0f;
                why = f == F_OM ? g_attn(g_be, OM, SCALE, q, kk, vv, rows, nt, out, 20, &m)
                                : g_body(g_be, f == F_W2 ? W2 : PW, q, kk, vv, rows, nt, out, SCALE, 20, &m);
                ms.push_back(m);
            }
            if (why) {
                printf("TIME %s %s refused: %s\n", c.name, fname(f), why);
                continue;
            }
            if (!std::all_of(ms.begin(), ms.end(), [](float m) { return std::isfinite(m) && m > 0.0f; })) {
                printf("TIME %s %s: a time that is not a positive number\n", c.name, fname(f));
                continue;
            }
            std::vector<float> s = ms;
            std::sort(s.begin(), s.end());
            printf("TIME %s %s median_ms %.4f rounds", c.name, fname(f), s[3]);
            for (float m : ms) printf(" %.4f", m);
            printf("\n");
        }
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    }
}

// ---------------------------------------------------------------- self-check (host only)

static const std::vector<std::pair<std::string, void (*)()>> g_parts = {
    { "guards", part_guards }, { "forms", part_forms }, { "lists", part_lists }, { "fin", part_fin }, { "poison", part_poison },
    { "loads", part_loads }, { "near", part_near }, { "time", part_time },
};
static bool by_name_only(const std::string & p) {
    return p == "near" || p == "time";
}

static int self_check() {
    int pass = 0, fail = 0;
    const auto chk = [&](bool ok, const std::string & what) {
        (ok ? pass : fail)++;
        printf("%s self %s\n", ok ? "PASS" : "FAIL", what.c_str());
    };
    // the lists of the cases and the load rule on hand values
    {
        std::mt19937 rng(31);
        kvdata k, v;
        list_kv(rng, k, v);
        const std::vector<lcase> cs = list_cases(false);
        const case_lists L = make_case_lists(cs, rng);
        bool ok = true;
        std::string which;
        for (int t = 0; t < L.p.n_tok; ++t) {
            const int32_t * p = &L.p.rows[(size_t) t * LP];
            const int n = std::min(std::max(cs[t].n_t, 0), LP);
            const bool c0 = p[0] >= 0 && p[0] < LKV;
            ok = ok && L.z.n_t[t] == n && L.p.n_t[t] == cs[t].n_t;
            for (const auto & [j, val] : cs[t].bad) {
                ok = ok && p[j] == val && L.z.rows[(size_t) t * LP + j] == LZC && load_rule(L.p, t, j, LKV) == -1;
            }
            for (int j = n; j < (n + 15) / 16 * 16; ++j) {
                ok = ok && load_rule(L.p, t, j, LKV) == (c0 ? p[0] : -1);
            }
            if (L.has_after[t]) which += std::to_string(t) + " ";
        }
        chk(ok, "case lists: +0-cell lists, n_t, the rule for bad entries and padding");
        // [-1, c]: entry 0 nothing, entry 1 c, padding nothing; [c, -1, c]: c, nothing, c, padding c
        const int32_t * p2 = &L.p.rows[(size_t) 1 * LP];
        const int32_t * p3 = &L.p.rows[(size_t) 2 * LP];
        chk(load_rule(L.p, 1, 0, LKV) == -1 && load_rule(L.p, 1, 1, LKV) == p2[1] && load_rule(L.p, 1, 2, LKV) == -1 && load_rule(L.p, 1, 15, LKV) == -1,
            "rule [-1, c]: nothing, c, nothing for padding");
        chk(load_rule(L.p, 2, 0, LKV) == p3[0] && load_rule(L.p, 2, 1, LKV) == -1 && load_rule(L.p, 2, 2, LKV) == p3[2] && load_rule(L.p, 2, 3, LKV) == p3[0] &&
            load_rule(L.p, 2, 15, LKV) == p3[0], "rule [c, -1, c]: c, nothing, c, entry 0 for padding");
        // n_t = n_pack + 1 (token 13): 48 entries, no padding
        chk(load_rule(L.p, 13, 47, LKV) == L.p.rows[(size_t) 13 * LP + 47] && L.z.n_t[13] == LP, "rule n_t = n_pack + 1: the 48 entries");
        // the cases with a premise: the ones with a cell after their first bad entry
        chk(which == "0 1 2 3 4 5 6 8 10 11 ", "premise cases (tokens " + which + "): [-1, c, ...], [-1, c], [c, -1, c], -2, -64, n_kv, n_kv + 63, entry 0 -2, three steps, INT_MIN");
    }
    // the witness layout: distinct words in order, the identity words
    {
        const int S = 3;
        bool ok = true;
        size_t last = 0;
        for (int t = 0; t < 2; ++t) for (int h = 0; h < 2; ++h) for (int s = 0; s < S; ++s) for (int r = 0; r < 16; ++r)
            for (int ph = 0; ph < 4; ++ph) for (int pl = 0; pl < 2; ++pl) {
                const size_t at = qwen4_qsa_tok_body_wit_at(t, h, s, r, ph, pl, S);
                ok = ok && (at == (size_t) QWEN4_QSA_TOK_BODY_WIT_HEAD ? last == 0 : at == last + 2);
                last = at;
            }
        qwen4_qsa_tok_f_shape sh = { 2, NH, NKV, D, true, (int64_t) ROWB, (int64_t) CELLB, 300, 48 };
        chk(ok && (int64_t) last + 2 == qwen4_qsa_tok_body_wit_words(sh, W2) && qwen4_qsa_tok_body_wit_words(sh, 2) == -1,
            "witness layout: the records are word pairs 4 .. " + std::to_string(last + 1) + " in order, the size of the shape, -1 for a refused one");
        // the decode of a record: cell 7 of head 1, phase 3, part 1; nothing; not written; an address off a part start
        const auto pair = [](std::vector<int32_t> & w, size_t at, uint64_t v) {
            w[at] = (int32_t) (uint32_t) v;
            w[at + 1] = (int32_t) (uint32_t) (v >> 32);
        };
        const auto is = [](const wrec & r, rec_kind k, int32_t c) { return r.kind == k && (k != REC_CELL || r.cell == c); };
        std::vector<int32_t> w = { 0, 0, -1, -1, WIT_FILL, WIT_FILL, 0, 0 };
        const uint64_t off7 = 7 * (uint64_t) CELLB + ROWB + 68 * 3;
        pair(w, 0, off7);
        pair(w, 6, off7 + 4);
        chk(is(record_cell(w, 0, 1, 3, 1, LKV), REC_CELL, 7) && is(record_cell(w, 0, 0, 3, 1, LKV), REC_BAD, 0) &&
            is(record_cell(w, 2, 0, 0, 0, LKV), REC_NONE, -1) && is(record_cell(w, 4, 0, 0, 0, LKV), REC_UNTOUCHED, 0) &&
            is(record_cell(w, 6, 1, 3, 1, LKV), REC_BAD, 0) && is(record_cell(w, 0, 1, 3, 1, 7), REC_BAD, 0),
            "record decode: a cell, another head, nothing, untouched, off a part start, a cell at n_kv");
        // (a) a damaged pair: INT64_MIN with a head / part offset is bad (no signed arithmetic on it)
        pair(w, 0, (uint64_t) 1 << 63);
        chk(is(record_cell(w, 0, 1, 3, 1, LKV), REC_BAD, 0), "record decode: the pair INT64_MIN with a head / part offset is bad");
        // (b) a whole offset of cell 0x7EADBEEF (= WIT_FILL) is a cell past n_kv (bad), not an untouched pair; records_ok refuses it at a
        // step that the token does not have
        pair(w, 0, (uint64_t) (uint32_t) WIT_FILL * CELLB + ROWB + 68 * 3);
        bool b_ok = is(record_cell(w, 0, 1, 3, 1, LKV), REC_BAD, 0);
        {
            problem pb;
            pb.n_tok = 1;
            pb.n_pack = 32;
            pb.rows.assign(32, 0);
            pb.n_t.assign(1, 16); // one step of two: step 1 is a step the token does not have
            std::vector<int32_t> wb((size_t) qwen4_qsa_tok_body_wit_words({ 1, NH, NKV, D, true, (int64_t) ROWB, (int64_t) CELLB, LKV, 32 }, W2), WIT_FILL);
            for (int hh = 0; hh < NKV; ++hh) for (int r = 0; r < 16; ++r) for (int ph = 0; ph < 4; ++ph) for (int pl = 0; pl < 2; ++pl) {
                pair(wb, qwen4_qsa_tok_body_wit_at(0, hh, 0, r, ph, pl, 2), (uint64_t) hh * ROWB + 68 * (2 * (ph % 2) + pl)); // cell 0
            }
            std::string d;
            const bool clean = records_ok(wb, pb, 0, LKV, d);
            pair(wb, qwen4_qsa_tok_body_wit_at(0, 1, 1, 5, 3, 1, 2), (uint64_t) (uint32_t) WIT_FILL * CELLB + ROWB + 68 * 3);
            b_ok = b_ok && clean && !records_ok(wb, pb, 0, LKV, d);
        }
        chk(b_ok, "record decode: a cell 0x7EADBEEF is bad, not untouched; a step the token does not have refuses it");
        // (c) a cell whose offset has a nonzero high word
        const uint64_t big = ((uint64_t) 1 << 32) / CELLB + 7;
        pair(w, 0, big * CELLB + ROWB + 68 * 3);
        chk(w[1] != 0 && is(record_cell(w, 0, 1, 3, 1, INT_MAX), REC_CELL, (int32_t) big), "record decode: a cell with an offset above 2^32");
    }
    // the reference of a comparison must be valid: a reference that wrote past out or left its sentinel in the compared values makes the
    // check INVALID, never a FAIL of the form; a valid reference gives FAIL / PASS
    {
        result ref, body;
        ref.st = body.st = R_TAKEN;
        ref.sentinel = 1000.5f;
        body.sentinel = 1001.5f;
        ref.out.assign(8, 1.0f);
        body.out.assign(8, 2.0f);
        ref.guard_ok = body.guard_ok = true;
        const auto verdict_of = [&](const result & r, const result & b) {
            g_probe = true;
            judge("probe", { { &r, 0, 8 } }, { &b }, [&](std::string & d) { return same_bits(b.out, r.out, 0, 8, &d); });
            g_probe = false;
            return g_last;
        };
        result r1 = ref;
        r1.guard_ok = false;
        chk(verdict_of(r1, body) == V_INVALID, "reference canary: an Om that wrote past out gives INVALID, not a FAIL of the form");
        result r2 = ref;
        r2.out[5] = r2.sentinel;
        chk(verdict_of(r2, body) == V_INVALID, "reference canary: an Om that left its sentinel in the compared values gives INVALID");
        chk(verdict_of(ref, body) == V_FAIL, "reference canary: a valid Om and other values give FAIL");
        chk(verdict_of(ref, ref) == V_PASS, "reference canary: a valid Om and equal values give PASS");
        chk(qwen4_qsa_tok_body_wit_id(QWEN4_QSA_TOK_FORM_W2) == 0x4B350508 && qwen4_qsa_tok_body_wit_id(QWEN4_QSA_TOK_FORM_PW) == 0x4B350608 &&
            WIT_FILL != -1 && WIT_FILL != 0x4B350508 && WIT_FILL != 0x4B350608, "identity words 0x4B350508 (W2) / 0x4B350608 (PW), the fill none of them nor -1");
    }
    // the crafted maxima on the host halves
    {
        std::mt19937 rng(21);
        const kvdata k = crafted_k(rng);
        std::string d;
        const bool ok = crafted_ok(crafted_maxima(k), d);
        chk(ok, "crafted maxima: " + d);
    }
    // the plan: every check name once, as many as locked
    {
        g_plan = g_quiet = true;
        g_names.clear();
        const int calls0 = g_calls;
        for (const auto & [name, fn] : g_parts) {
            if (name != "time") fn();
        }
        const std::set<std::string> u(g_names.begin(), g_names.end());
        chk(u.size() == g_names.size() && g_names.size() == PLAN_CHECKS,
            "plan: " + std::to_string(g_names.size()) + " check names (locked " + std::to_string(PLAN_CHECKS) + "), " + std::to_string(u.size()) + " different");
        g_calls = calls0;
        g_plan = g_quiet = false;
    }
    printf("hip-qsa-tok-body --self-check: %s (%d passed, %d failed)\n", fail == 0 && pass > 0 ? "OK" : "FAIL", pass, fail);
    return fail == 0 && pass > 0 ? 0 : 1;
}

// ---------------------------------------------------------------- main

int main(int argc, char ** argv) {
    setvbuf(stdout, nullptr, _IOLBF, 0);
    const char * usage = "usage: hip-qsa-tok-body ABS_BACKEND_DIR [--part guards|forms|lists|fin|poison|loads|loads-off|near|time] | --plan | --self-check\n";
    if (argc == 2 && strcmp(argv[1], "--self-check") == 0) {
        return self_check();
    }
    if (argc == 2 && strcmp(argv[1], "--plan") == 0) {
        g_plan = true;
        for (const auto & [name, fn] : g_parts) {
            if (name == "time") continue;
            const size_t n0 = g_names.size();
            fn();
            printf("plan part %s: %zu checks\n", name.c_str(), g_names.size() - n0);
        }
        printf("hip-qsa-tok-body --plan: %zu checks\n", g_names.size());
        return 0;
    }
    // ABS_BACKEND_DIR is an absolute path, checked as text before the explicit loader runs
    if (argc < 2 || argv[1][0] != '/') {
        fprintf(stderr, "%s", usage);
        return 2;
    }
    std::string part;
    bool loads_off = false;
    for (int i = 2; i < argc; ++i) {
        if (strcmp(argv[i], "--part") == 0 && i + 1 < argc && part.empty()) {
            part = argv[++i];
            if (part == "loads-off") {
                loads_off = true;
                part = "loads";
            }
            if (std::none_of(g_parts.begin(), g_parts.end(), [&](const auto & x) { return x.first == part; })) {
                fprintf(stderr, "unknown part %s\n", part.c_str());
                return 2;
            }
        } else {
            fprintf(stderr, "unknown or repeated argument %s\n%s", argv[i], usage);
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
        printf("INVALID setup: no GPU device\n");
        return 2;
    }
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
    g_attn = (qsa_tok_attn_fn) ggml_backend_reg_get_proc_address(reg, "ggml_backend_qwen4_qsa_tok_attn");
    g_body = (qsa_tok_body_fn) ggml_backend_reg_get_proc_address(reg, "ggml_backend_qwen4_qsa_tok_body");
    g_wit  = (qsa_tok_body_wit_fn) ggml_backend_reg_get_proc_address(reg, "ggml_backend_qwen4_qsa_tok_body_wit");
    if (!g_attn || !g_body || !g_wit) {
        printf("INVALID setup: the backend of %s lacks ggml_backend_qwen4_qsa_tok_%s\n", ggml_backend_dev_name(dev), !g_attn ? "attn" : !g_body ? "body" : "body_wit");
        return 2;
    }
    // the three procs are in one file and that file is in ABS_BACKEND_DIR (also when the backend is linked, not loaded from the dir)
    {
        std::string lib;
        char a[PATH_MAX], b[PATH_MAX];
        bool ok = realpath(argv[1], b) != nullptr;
        for (const void * fn : { (const void *) g_attn, (const void *) g_body, (const void *) g_wit }) {
            Dl_info info;
            ok = ok && dladdr(fn, &info) != 0 && info.dli_fname != nullptr && realpath(info.dli_fname, a) != nullptr;
            if (!ok) break;
            if (lib.empty()) lib = a;
            ok = lib == a;
        }
        const size_t sl = lib.rfind('/');
        if (!ok || sl == std::string::npos || lib.substr(0, sl) != b) {
            printf("INVALID setup: the procs are not in one file of %s (%s)\n", argv[1], lib.c_str());
            return 2;
        }
        printf("library %s\n", lib.c_str());
    }
    g_be = ggml_backend_dev_init(dev, nullptr);
    if (!g_be) {
        printf("INVALID setup: cannot open %s\n", ggml_backend_dev_name(dev));
        return 2;
    }
    printf("device %s\n", ggml_backend_dev_description(dev));
    // the premise: the device of this backend is gfx1103 with wave size 32 (hipGetDeviceProperties through the backend), else INVALID
    {
        const device_arch_fn arch_of = (device_arch_fn) ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(dev), "ggml_backend_device_arch");
        char arch[64] = {};
        int warp = 0;
        const char * why = arch_of ? arch_of(g_be, arch, sizeof(arch), &warp) : "the backend has no ggml_backend_device_arch";
        const fixture_premise p = fixture_device_premise(why, arch, warp, "hipGetDeviceProperties of the backend's device");
        printf("%s\n", p.line.c_str());
        if (!p.ok) {
            ggml_backend_free(g_be);
            return 2;
        }
    }
    int paired = 0;
    const bool trace_loads = part == "loads" && ggml_kperf_trace(GGML_KPERF_QWEN4_QSA_PW_PAIR);
    if (loads_off && (!trace_loads || ggml_kperf_on(GGML_KPERF_QWEN4_QSA_PW_PAIR))) {
        ggml_backend_free(g_be);
        fprintf(stderr, "INVALID loads-off: trace and disable qwen4.qsa_pw_pair\n");
        return 2;
    }
    if (trace_loads) {
        ggml_log_set([](ggml_log_level, const char * text, void * data) {
            if (std::strstr(text, "QWEN4_QSA_PW_PAIR_HIT ")) {
                ++*static_cast<int *>(data);
            }
            std::fputs(text, stderr);
        }, &paired);
    }
    for (const auto & [name, fn] : g_parts) {
        if ((part.empty() && !by_name_only(name)) || part == name) {
            const int p0 = g_pass, f0 = g_fail, i0 = g_invalid;
            fn();
            printf("part %s: %d passed, %d failed, %d invalid\n", name.c_str(), g_pass - p0, g_fail - f0, g_invalid - i0);
        }
    }
    if (trace_loads) {
        ggml_log_set(nullptr, nullptr);
        // One PW call with the witness and one without it.
        if (paired != (ggml_kperf_on(GGML_KPERF_QWEN4_QSA_PW_PAIR) ? 2 : 0)) {
            report("loads: wrong PW dispatch", V_FAIL);
        }
    }
    ggml_backend_free(g_be);
    const bool ok = g_fail == 0 && g_invalid == 0 && (g_pass > 0 || part == "time");
    printf("hip-qsa-tok-body: %s (%d passed, %d failed, %d invalid)\n", ok ? "OK" : g_fail ? "FAIL" : "INVALID", g_pass, g_fail, g_invalid);
    return ok ? 0 : g_fail ? 1 : 2;
}
