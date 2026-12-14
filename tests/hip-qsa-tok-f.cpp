// Standalone GPU fixture for Om and Form S of the per-token attention F of qwen4 qsa_tok (ggml-cuda/qwen4-qsa-tok-fs.cuh; no graph uses
// them yet), reached through ggml_backend_qwen4_qsa_tok_attn of the HIP backend. No model, no graph and no own-list builder: the test
// writes the lists. Every printed check counts in the exit code; a tensor that cannot be allocated or a refusal
// where a launch is expected is a failure, never a skip. Before any part: the device premise (hip-fixture-verdict.h): the backend's
// device, by a property query, is gfx1103 with wave size 32, else the run is INVALID (exit 3) and no part runs.
// K and V are views 64 cells into buffers of n_kv + 128 cells of 3 KV heads: the cells before and after the view and the third head of
// every cell hold NaN, so a read of a wrong cell or head near the view shows as NaN in out.
//   guards: every refusal of the hook (form ids outside the F forms, an F form that is not Om or Form S, tensor types, shapes and
//           buffers, the limits of qwen4_qsa_tok_f_refusal, out over the bytes of an input) returns a reason and leaves out unchanged.
//   forms:  Q8_0 and F16 K / V, lists of 1 to 1000 own rows (one and several segments of Form S; n_t % 16 of 0, 1 and 15), keys that
//           grow along the list, and a crafted list whose every step raises the max (checked on the written halves; the last rise past
//           FTZ): Sm == Om bit for bit, every value finite and written by both forms, and Om within 1e-2 of max |ref| of a float64
//           reference on the same halves (Q halves half(scale) * half(q), K / V halves as F takes them).
//   lists:  entries that are not cells inside the first n_t (-1, -64, n_kv, n_kv + 63, INT_MIN, INT_MAX), entry 0 not a cell (H1),
//           n_t past n_pack and n_t < 0: Sm == Om bit for bit, == Om on the same list with each such entry replaced by a cell whose K
//           and V rows are +0, and n_t past n_pack == n_t = n_pack; no NaN in a token with n_t > 0.
//   fin:    empty lists (n_t 0, n_t < 0) between non-empty ones in one call: every value of an empty token is NaN, every value of the
//           others is finite, == Om and not the sentinel of its buffer; for both forms.
//   poison: the K / V cells in no list rewritten with NaN, Inf and other values: out of both forms unchanged bit for bit; one list that
//           takes a rewritten cell changes out (control: the comparison sees a change of an own row); the cells of another live token
//           rewritten change that token only.
//   near:   the cases of lists whose values stay inside the buffers of the test if a form used them unchecked: no entry INT_MIN or
//           INT_MAX and no n_t INT_MAX; the empty-list case uses n_t -5 instead of INT_MIN. Only by name (a subset of lists), for
//           builds that remove a list check on purpose; it shows that a check is needed, never that a build without it is safe.
// Every call fills out with a sentinel of its own first (1000.5 + the call number), so two outputs are equal only where both forms wrote.
//   hip-qsa-tok-f BACKEND_DIR [--part guards|forms|lists|fin|poison|near]   (one --part at most; else every part but near). Each part
//   prints its own check counts; the last line has the totals. Exit 0 = every check PASS, 1 = a FAIL, 2 = a bad argument, 3 = INVALID:
//   no GPU device, no hook or a backend that does not open (nothing was checked; never a skip).
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "hip-fixture-verdict.h"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

typedef const char * (*qsa_tok_attn_fn)(ggml_backend_t, int form, float scale, const ggml_tensor * q, const ggml_tensor * k,
        const ggml_tensor * v, const ggml_tensor * rows, const ggml_tensor * n_t, ggml_tensor * out, int n_rep, float * ms);

typedef const char * (*device_arch_fn)(ggml_backend_t, char * arch, size_t n, int * warp_size);

static qsa_tok_attn_fn g_attn = nullptr;
static int g_pass = 0;
static int g_fail = 0;

static void check(bool ok, const char * what, const std::string & detail = "") {
    if (ok) {
        ++g_pass;
        printf("PASS %s\n", what);
    } else {
        ++g_fail;
        printf("FAIL %s%s%s\n", what, detail.empty() ? "" : ": ", detail.c_str());
    }
}

static constexpr int OM = 0, SM = 1;   // QWEN4_QSA_TOK_FORM_OM / _SM
static constexpr int D = 256, NH = 16, NKV = 2, MARGIN = 64;
static constexpr float SCALE = 0.0625f;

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

// the K or V data of the test on the host: n_kv cells of the view, each 2 heads of 256 values
struct kvdata {
    bool q8 = true;
    int n_kv = 0;
    std::vector<uint8_t> bytes; // the whole buffer: n_kv + 2 * MARGIN cells of 3 heads
    size_t row_bytes() const { return q8 ? 272 : 512; }
    size_t cell_bytes() const { return 3 * row_bytes(); }
    uint8_t * row(int c, int h) { return bytes.data() + (size_t) (c + MARGIN) * cell_bytes() + (size_t) h * row_bytes(); }
    const uint8_t * row(int c, int h) const { return bytes.data() + (size_t) (c + MARGIN) * cell_bytes() + (size_t) h * row_bytes(); }
    // the half that F takes for value d of head h of cell c: Q8_0 RN_f16(half(q) * d), F16 as stored
    float half_at(int c, int h, int d) const {
        const uint8_t * r = row(c, h);
        if (q8) {
            const uint8_t * blk = r + (d / 32) * 34;
            uint16_t dh;
            memcpy(&dh, blk, 2);
            const int8_t qv = (int8_t) blk[2 + d % 32];
            return h2f(f2h((float) qv * h2f(dh)));
        }
        uint16_t x;
        memcpy(&x, r + 2 * d, 2);
        return h2f(x);
    }
};

// a cell's 2 heads: Q8_0 blocks with the scale dscale * (0.5 .. 1), or F16 values in [-amp, amp]; all +0 when zero
static void fill_cell(kvdata & kv, int c, std::mt19937 & rng, float amp, bool zero) {
    std::uniform_real_distribution<float> u(-1.0f, 1.0f);
    std::uniform_int_distribution<int> qi(-127, 127);
    for (int h = 0; h < NKV; ++h) {
        uint8_t * r = kv.row(c, h);
        if (kv.q8) {
            for (int b = 0; b < 8; ++b) {
                const uint16_t dh = zero ? 0 : f2h(amp / 127.0f * (0.75f + 0.25f * u(rng)));
                memcpy(r + 34 * b, &dh, 2);
                for (int i = 0; i < 32; ++i) {
                    r[34 * b + 2 + i] = zero ? 0 : (uint8_t) (int8_t) qi(rng);
                }
            }
        } else {
            for (int d = 0; d < D; ++d) {
                const uint16_t x = zero ? 0 : f2h(amp * u(rng));
                memcpy(r + 2 * d, &x, 2);
            }
        }
    }
}

// every byte of the buffer NaN (Q8_0: scale NaN; F16: every half NaN), then the n_kv cells of the view filled
static kvdata make_kv(bool q8, int n_kv, std::mt19937 & rng, float amp) {
    kvdata kv;
    kv.q8 = q8;
    kv.n_kv = n_kv;
    kv.bytes.assign((size_t) (n_kv + 2 * MARGIN) * kv.cell_bytes(), 0);
    const uint16_t nan_h = 0x7E00;
    for (size_t c = 0; c < (size_t) n_kv + 2 * MARGIN; ++c) {
        for (int h = 0; h < 3; ++h) {
            uint8_t * r = kv.bytes.data() + c * kv.cell_bytes() + (size_t) h * kv.row_bytes();
            if (q8) {
                for (int b = 0; b < 8; ++b) {
                    memcpy(r + 34 * b, &nan_h, 2);
                    memset(r + 34 * b + 2, 1, 32);
                }
            } else {
                for (int d = 0; d < D; ++d) {
                    memcpy(r + 2 * d, &nan_h, 2);
                }
            }
        }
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

struct result {
    const char * why = "not run";
    std::vector<float> out;
    float sentinel = 0.0f; // the value out held before the call (finite, not +-0, another one for every call)
};

// one call of form f on the device: q, K, V, rows, n_t of the problem; out filled before with a sentinel of its own (1000.5 + the call
// number), so two outputs can only be equal where the forms wrote them
static int g_calls = 0;
static result run(ggml_backend_t be, int f, const kvdata & k, const kvdata & v, const problem & p) {
    result res;
    res.sentinel = 1000.5f + (float) (++g_calls);
    ggml_init_params ip = { ggml_tensor_overhead() * 16, nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    const ggml_type kt = k.q8 ? GGML_TYPE_Q8_0 : GGML_TYPE_F16;
    const int64_t n_buf = k.n_kv + 2 * MARGIN;
    ggml_tensor * kb = ggml_new_tensor_3d(ctx, kt, D, 3, n_buf);
    ggml_tensor * vb = ggml_new_tensor_3d(ctx, kt, D, 3, n_buf);
    ggml_tensor * kk = ggml_view_3d(ctx, kb, D, NKV, k.n_kv, kb->nb[1], kb->nb[2], (size_t) MARGIN * kb->nb[2]);
    ggml_tensor * vv = ggml_view_3d(ctx, vb, D, NKV, v.n_kv, vb->nb[1], vb->nb[2], (size_t) MARGIN * vb->nb[2]);
    ggml_tensor * q = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, NH, p.n_tok);
    ggml_tensor * rows = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, p.n_pack, p.n_tok);
    ggml_tensor * nt = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, p.n_tok);
    ggml_tensor * out = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, NH, p.n_tok);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
    if (!buf) {
        ggml_free(ctx);
        res.why = "allocation failed";
        return res;
    }
    if ((size_t) ggml_nbytes(kb) != k.bytes.size() || (size_t) ggml_nbytes(vb) != v.bytes.size() || kk->nb[2] != k.cell_bytes()) {
        res.why = "host and device K / V layouts differ";
    } else {
        ggml_backend_tensor_set(kb, k.bytes.data(), 0, k.bytes.size());
        ggml_backend_tensor_set(vb, v.bytes.data(), 0, v.bytes.size());
        ggml_backend_tensor_set(q, p.q.data(), 0, ggml_nbytes(q));
        ggml_backend_tensor_set(rows, p.rows.data(), 0, ggml_nbytes(rows));
        ggml_backend_tensor_set(nt, p.n_t.data(), 0, ggml_nbytes(nt));
        std::vector<float> init((size_t) D * NH * p.n_tok, res.sentinel);
        ggml_backend_tensor_set(out, init.data(), 0, ggml_nbytes(out));
        res.why = g_attn(be, f, SCALE, q, kk, vv, rows, nt, out, 0, nullptr);
        ggml_backend_synchronize(be);
        res.out.resize(init.size());
        ggml_backend_tensor_get(out, res.out.data(), 0, ggml_nbytes(out));
    }
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return res;
}

static problem make_problem(int n_tok, int n_pack, std::mt19937 & rng) {
    problem p;
    p.n_tok = n_tok;
    p.n_pack = n_pack;
    p.q.resize((size_t) n_tok * NH * D);
    std::uniform_real_distribution<float> u(-1.0f, 1.0f);
    for (float & x : p.q) {
        x = u(rng);
    }
    p.rows.assign((size_t) n_tok * n_pack, -1);
    p.n_t.assign(n_tok, 0);
    return p;
}

// own list of token t: n distinct cells of [0, n_kv) in a random order (F takes the list as given)
static void set_list(problem & p, int t, int n, int n_kv, std::mt19937 & rng) {
    std::vector<int32_t> cells(n_kv);
    for (int i = 0; i < n_kv; ++i) {
        cells[i] = i;
    }
    std::shuffle(cells.begin(), cells.end(), rng);
    for (int j = 0; j < n && j < p.n_pack; ++j) {
        p.rows[(size_t) t * p.n_pack + j] = cells[j];
    }
    p.n_t[t] = n;
}

static bool same_bits(const std::vector<float> & a, const std::vector<float> & b, size_t from, size_t n, size_t * at = nullptr) {
    if (a.size() < from + n || b.size() < from + n || n == 0) {
        if (at) *at = SIZE_MAX;
        return false;
    }
    for (size_t i = from; i < from + n; ++i) {
        if (fbits(a[i]) != fbits(b[i])) {
            if (at) *at = i;
            return false;
        }
    }
    return true;
}

static constexpr size_t TOKV = (size_t) NH * D; // values of one token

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

// float64 attention of token t over its own list with F's operand halves; returns max |out - ref| / max |ref| over the token
static double ref_err(const problem & p, const kvdata & k, const kvdata & v, int t, const std::vector<float> & out) {
    const int n = std::min(std::max(p.n_t[t], 0), p.n_pack);
    double max_ref = 0.0, max_err = 0.0;
    const float sh = h2f(f2h(SCALE));
    std::vector<double> s(n);
    for (int hq = 0; hq < NH; ++hq) {
        const int h = hq / 8;
        double mx = -INFINITY;
        for (int j = 0; j < n; ++j) {
            const int c = p.rows[(size_t) t * p.n_pack + j];
            double acc = 0.0;
            for (int d = 0; d < D; ++d) {
                const float qh = h2f(f2h(sh * h2f(f2h(p.q[((size_t) t * NH + hq) * D + d]))));
                acc += (double) qh * (double) k.half_at(c, h, d);
            }
            s[j] = acc;
            mx = std::max(mx, acc);
        }
        double den = 0.0;
        for (int j = 0; j < n; ++j) {
            s[j] = std::exp(s[j] - mx);
            den += s[j];
        }
        for (int d = 0; d < D; ++d) {
            double num = 0.0;
            for (int j = 0; j < n; ++j) {
                num += s[j] * (double) v.half_at(p.rows[(size_t) t * p.n_pack + j], h, d);
            }
            const double r = num / den;
            const double o = out[(size_t) t * TOKV + (size_t) hq * D + d];
            max_ref = std::max(max_ref, std::fabs(r));
            max_err = std::max(max_err, std::isfinite(o) ? std::fabs(o - r) : INFINITY);
        }
    }
    return max_ref > 0.0 ? max_err / max_ref : INFINITY;
}

static void part_guards(ggml_backend_t be) {
    // each case: 2 tokens, 64 cells, one thing outside what the hook takes
    struct gcase {
        const char * name;
        const char * reason; // a substring of the reason that the hook must give
        int form;
        ggml_type qt, kt, vt, rt, nt_t;
        int64_t d, nh, nkv, n_pack, nt_len;
        int alias;           // 1: out is q; 2: out is a view that shares the bytes of the second token of q
    };
    const ggml_type F32 = GGML_TYPE_F32, I32 = GGML_TYPE_I32, Q8 = GGML_TYPE_Q8_0, H = GGML_TYPE_F16;
    const std::vector<gcase> cases = {
        { "form id -1",             "unknown form",              -1, F32, Q8, Q8, I32, I32, 256, 16, 2, 32, 2, 0 },
        { "form id 8",              "unknown form",              8,  F32, Q8, Q8, I32, I32, 256, 16, 2, 32, 2, 0 },
        { "form id 2 (Yp1)",        "not a form of this launcher", 2, F32, Q8, Q8, I32, I32, 256, 16, 2, 32, 2, 0 },
        { "k Q8_0, v F16",          "not both Q8_0 or both F16", OM, F32, Q8, H,  I32, I32, 256, 16, 2, 32, 2, 0 },
        { "k and v Q4_0",           "not both Q8_0 or both F16", OM, F32, GGML_TYPE_Q4_0, GGML_TYPE_Q4_0, I32, I32, 256, 16, 2, 32, 2, 0 },
        { "q F16",                  "another type, shape",       OM, H,   Q8, Q8, I32, I32, 256, 16, 2, 32, 2, 0 },
        { "rows F32",               "another type, shape",       SM, F32, Q8, Q8, F32, I32, 256, 16, 2, 32, 2, 0 },
        { "n_t of 3 tokens",        "another type, shape",       OM, F32, Q8, Q8, I32, I32, 256, 16, 2, 32, 3, 0 },
        { "n_head 8",               "n_head != 16",              SM, F32, Q8, Q8, I32, I32, 256, 8,  2, 32, 2, 0 },
        { "head_dim 128",           "head_dim != 256",           OM, F32, Q8, Q8, I32, I32, 128, 16, 2, 32, 2, 0 },
        { "n_head_kv 1",            "n_head_kv != 2",            SM, F32, Q8, Q8, I32, I32, 256, 16, 1, 32, 2, 0 },
        { "out is q",               "overlaps",                  OM, F32, Q8, Q8, I32, I32, 256, 16, 2, 32, 2, 1 },
        { "out over q",             "overlaps",                  SM, F32, Q8, Q8, I32, I32, 256, 16, 2, 32, 2, 2 },
    };
    for (const gcase & g : cases) {
        ggml_init_params ip = { ggml_tensor_overhead() * 16, nullptr, true };
        ggml_context * ctx = ggml_init(ip);
        const int64_t n_tok = 2, n_kv = 64;
        // q and the out of alias 2 are views of one base of 3 tokens: q = tokens 0-1, out = tokens 1-2
        ggml_tensor * qb = ggml_new_tensor_1d(ctx, g.qt, g.d * g.nh * (n_tok + 1));
        ggml_tensor * q = ggml_view_3d(ctx, qb, g.d, g.nh, n_tok, ggml_row_size(g.qt, g.d), ggml_row_size(g.qt, g.d) * g.nh, 0);
        ggml_tensor * k = ggml_new_tensor_3d(ctx, g.kt, g.d, g.nkv, n_kv);
        ggml_tensor * v = ggml_new_tensor_3d(ctx, g.vt, g.d, g.nkv, n_kv);
        ggml_tensor * rows = ggml_new_tensor_2d(ctx, g.rt, g.n_pack, n_tok);
        ggml_tensor * nt = ggml_new_tensor_1d(ctx, g.nt_t, g.nt_len);
        ggml_tensor * out = g.alias == 1 ? q
                          : g.alias == 2 ? ggml_view_3d(ctx, qb, g.d, g.nh, n_tok, ggml_row_size(g.qt, g.d), ggml_row_size(g.qt, g.d) * g.nh,
                                                        ggml_row_size(g.qt, g.d) * g.nh)
                          : ggml_new_tensor_3d(ctx, GGML_TYPE_F32, g.d, g.nh, n_tok);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
        char w[160];
        snprintf(w, sizeof(w), "guard %s refused, out unchanged", g.name);
        if (!buf) {
            check(false, w, "allocation failed");
            ggml_free(ctx);
            continue;
        }
        std::vector<uint8_t> zero(ggml_nbytes(rows), 0);
        ggml_backend_tensor_set(rows, zero.data(), 0, zero.size());
        std::vector<uint8_t> pat(ggml_nbytes(out));
        for (size_t i = 0; i < pat.size(); ++i) pat[i] = (uint8_t) (0x5A ^ (i * 7));
        ggml_backend_tensor_set(out, pat.data(), 0, pat.size());
        const char * why = g_attn(be, g.form, SCALE, q, k, v, rows, nt, out, 0, nullptr);
        ggml_backend_synchronize(be);
        std::vector<uint8_t> after(pat.size());
        ggml_backend_tensor_get(out, after.data(), 0, after.size());
        char d[256];
        snprintf(d, sizeof(d), "reason: %s", why ? why : "(taken)");
        check(why != nullptr && strstr(why, g.reason) != nullptr && after == pat, w, d);
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    }
}

static void compare_forms(ggml_backend_t be, const char * tag, const kvdata & k, const kvdata & v, const problem & p, bool with_ref) {
    const result om = run(be, OM, k, v, p);
    const result sm = run(be, SM, k, v, p);
    char w[200];
    snprintf(w, sizeof(w), "%s: Om and Sm taken", tag);
    check(om.why == nullptr && sm.why == nullptr, w, std::string(om.why ? om.why : "-") + " / " + (sm.why ? sm.why : "-"));
    if (om.why || sm.why) {
        return;
    }
    size_t at = 0;
    snprintf(w, sizeof(w), "%s: Sm == Om bit for bit", tag);
    const bool eq = same_bits(om.out, sm.out, 0, om.out.size(), &at);
    check(eq, w, eq ? "" : "first differing value " + std::to_string(at));
    snprintf(w, sizeof(w), "%s: every value finite and written by both forms", tag);
    check(all_finite(om.out, 0, om.out.size()) && none_is(om.out, 0, om.out.size(), om.sentinel) && none_is(sm.out, 0, sm.out.size(), sm.sentinel), w);
    if (with_ref) {
        double worst = 0.0;
        for (int t = 0; t < p.n_tok; ++t) {
            worst = std::max(worst, ref_err(p, k, v, t, om.out));
        }
        char d[64];
        snprintf(d, sizeof(d), "max error %.3g of max |ref|", worst);
        snprintf(w, sizeof(w), "%s: Om within 1e-2 of the float64 reference", tag);
        check(worst <= 1e-2, w, d);
    }
}

static void part_forms(ggml_backend_t be) {
    for (const bool q8 : { true, false }) {
        std::mt19937 rng(q8 ? 21 : 22);
        const int n_kv = 1100;
        // keys grow along the cell index: the cells of later list entries get larger K, so the max changes in later steps
        kvdata k = make_kv(q8, n_kv, rng, 1.0f);
        for (int c = 0; c < n_kv; ++c) {
            fill_cell(k, c, rng, 0.25f + 2.0f * c / n_kv, false);
        }
        kvdata v = make_kv(q8, n_kv, rng, 1.0f);
        const std::vector<int> lens = { 1, 15, 16, 17, 31, 32, 255, 256, 257, 272, 513, 1000 };
        problem p = make_problem((int) lens.size(), 1024, rng);
        for (int t = 0; t < p.n_tok; ++t) {
            // ascending cells: the later entries have the larger keys
            std::vector<int32_t> cells(n_kv);
            for (int i = 0; i < n_kv; ++i) cells[i] = i;
            std::shuffle(cells.begin(), cells.end(), rng);
            std::sort(cells.begin(), cells.begin() + lens[t]);
            for (int j = 0; j < lens[t]; ++j) p.rows[(size_t) t * p.n_pack + j] = cells[j];
            p.n_t[t] = lens[t];
        }
        char tag[64];
        snprintf(tag, sizeof(tag), "forms %s rising keys", q8 ? "Q8_0" : "F16");
        compare_forms(be, tag, k, v, p, true);
        // random order of the cells, one token per length of the same lists
        problem p2 = make_problem((int) lens.size(), 1024, rng);
        for (int t = 0; t < p2.n_tok; ++t) set_list(p2, t, lens[t], n_kv, rng);
        snprintf(tag, sizeof(tag), "forms %s random order", q8 ? "Q8_0" : "F16");
        compare_forms(be, tag, k, v, p2, true);
        // a crafted list whose every step raises the max: step j holds the cells 16j..16j+15, whose K halves are all c_j, and q is all 1,
        // so every score of step j is 256 half(scale) c_j = 16 c_j: 0.16, 8, 24, 48 (rises 7.84, 16, 24; the last one past FTZ = 20, so
        // sc is 0 there). The rises are checked on the halves as written, before the forms run.
        {
            kvdata kw = make_kv(q8, 64, rng, 1.0f);
            const float cj[4] = { 0.01f, 0.5f, 1.5f, 3.0f };
            for (int c = 0; c < 64; ++c) {
                for (int h = 0; h < NKV; ++h) {
                    uint8_t * r = kw.row(c, h);
                    for (int b = 0; b < 8; ++b) {
                        if (q8) {
                            const uint16_t dh = f2h(cj[c / 16] / 64.0f);
                            memcpy(r + 34 * b, &dh, 2);
                            memset(r + 34 * b + 2, 64, 32);
                        } else {
                            for (int e = 0; e < 32; ++e) {
                                const uint16_t x = f2h(cj[c / 16]);
                                memcpy(r + 2 * (32 * b + e), &x, 2);
                            }
                        }
                    }
                }
            }
            kvdata vw = make_kv(q8, 64, rng, 1.0f);
            problem pw = make_problem(1, 64, rng);
            std::fill(pw.q.begin(), pw.q.end(), 1.0f);
            for (int j = 0; j < 64; ++j) pw.rows[j] = j;
            pw.n_t[0] = 64;
            double smax[4];
            const double qh = h2f(f2h(h2f(f2h(SCALE)) * 1.0f));
            for (int st = 0; st < 4; ++st) {
                smax[st] = -INFINITY;
                for (int j = 16 * st; j < 16 * st + 16; ++j) {
                    double acc = 0.0;
                    for (int d = 0; d < D; ++d) acc += qh * kw.half_at(j, 0, d);
                    smax[st] = std::max(smax[st], acc);
                }
            }
            const double r1 = smax[1] - smax[0], r2 = smax[2] - smax[1], r3 = smax[3] - smax[2];
            char d[160];
            snprintf(d, sizeof(d), "step maxima %.4g %.4g %.4g %.4g", smax[0], smax[1], smax[2], smax[3]);
            snprintf(tag, sizeof(tag), "forms %s rising max", q8 ? "Q8_0" : "F16");
            char w[160];
            snprintf(w, sizeof(w), "%s: the written halves raise the max at every step, the last rise past FTZ", tag);
            check(r1 > 0.0 && r1 < 20.0 && r2 > 0.0 && r2 < 20.0 && r3 > 20.0, w, d);
            compare_forms(be, tag, kw, vw, pw, true);
        }
    }
}

// near: only the entries and lengths that stay inside the buffers of the test when a form used them unchecked (the NaN cells around the
// K / V views, the next token's row of rows): the part for builds that remove a list check on purpose
static void lists(ggml_backend_t be, bool near) {
    for (const bool q8 : { true, false }) {
        std::mt19937 rng(q8 ? 31 : 32);
        const int n_kv = 300, zc = n_kv - 1; // cell zc: K and V rows +0 (the stand-in of an entry that is not a cell)
        kvdata k = make_kv(q8, n_kv, rng, 1.0f);
        kvdata v = make_kv(q8, n_kv, rng, 1.0f);
        fill_cell(k, zc, rng, 0.0f, true);
        fill_cell(v, zc, rng, 0.0f, true);
        struct lcase {
            const char * name;
            std::vector<std::pair<int, int32_t>> bad; // (entry, value)
            int n, n_t;                               // own entries written, n_t given
            bool far;                                 // unchecked, it would read far outside the buffers
        };
        const int P = 48;
        std::vector<lcase> cases = {
            { "entry -1",                 { { 5, -1 } },                           20, 20,      false },
            { "entry -64",                { { 17, -64 } },                         33, 33,      false },
            { "entry n_kv",               { { 3, n_kv } },                         16, 16,      false },
            { "entry n_kv + 63",          { { 31, n_kv + 63 } },                   40, 40,      false },
            { "entry INT_MIN",            { { 1, INT_MIN } },                      17, 17,      true },
            { "entry INT_MAX",            { { 15, INT_MAX } },                     16, 16,      true },
            { "entry 0 -1 (H1 source)",   { { 0, -1 } },                           18, 18,      false },
            { "entry 0 n_kv (H1 source)", { { 0, n_kv } },                         1,  1,       false },
            { "every entry not a cell",   { { 0, -1 }, { 1, n_kv }, { 2, -7 } },   3,  3,       false },
            { "n_t = n_pack + 1",         {},                                      P,  P + 1,   false },
            { "n_t = INT_MAX",            {},                                      P,  INT_MAX, true },
            { "a plain list after them",  {},                                      29, 29,      false },
        };
        if (near) {
            cases.erase(std::remove_if(cases.begin(), cases.end(), [](const lcase & c) { return c.far; }), cases.end());
        }
        // p: the case lists; pz: the same with each entry that is not a cell replaced by zc; pn: p with n_t cut to n_pack by hand
        problem p = make_problem((int) cases.size(), P, rng);
        for (int t = 0; t < p.n_tok; ++t) {
            set_list(p, t, cases[t].n, n_kv - 1, rng);
        }
        problem pz = p, pn = p;
        for (int t = 0; t < p.n_tok; ++t) {
            for (const auto & [j, val] : cases[t].bad) {
                p.rows[(size_t) t * P + j] = val;
                pn.rows[(size_t) t * P + j] = val;
                pz.rows[(size_t) t * P + j] = zc;
            }
            p.n_t[t] = cases[t].n_t;
            pn.n_t[t] = std::min(cases[t].n_t, P);
            pz.n_t[t] = pn.n_t[t];
        }
        const result om = run(be, OM, k, v, p), sm = run(be, SM, k, v, p);
        const result oz = run(be, OM, k, v, pz), on = run(be, OM, k, v, pn);
        char w[200];
        const char * tag = near ? "near" : "lists";
        snprintf(w, sizeof(w), "%s %s: the four calls taken", tag, q8 ? "Q8_0" : "F16");
        check(!om.why && !sm.why && !oz.why && !on.why, w);
        if (om.why || sm.why || oz.why || on.why) {
            continue;
        }
        for (int t = 0; t < p.n_tok; ++t) {
            snprintf(w, sizeof(w), "%s %s %s: Sm == Om == Om of the +0 cell list == Om of n_t cut, finite", tag, q8 ? "Q8_0" : "F16", cases[t].name);
            size_t a = 0;
            const bool ok = same_bits(om.out, sm.out, t * TOKV, TOKV, &a) && same_bits(om.out, oz.out, t * TOKV, TOKV) &&
                            same_bits(om.out, on.out, t * TOKV, TOKV) && all_finite(om.out, t * TOKV, TOKV);
            check(ok, w);
        }
        // n_t < 0 and 0: empty, NaN in every value
        problem pe = make_problem(3, P, rng);
        set_list(pe, 0, 7, n_kv - 1, rng);
        set_list(pe, 1, 9, n_kv - 1, rng);
        pe.n_t[1] = near ? -5 : INT_MIN;
        set_list(pe, 2, 11, n_kv - 1, rng);
        pe.n_t[2] = -1;
        for (const int f : { OM, SM }) {
            const result r = run(be, f, k, v, pe);
            snprintf(w, sizeof(w), "%s %s %s: n_t %s and -1 give NaN, n_t 7 finite", tag, q8 ? "Q8_0" : "F16", f == OM ? "Om" : "Sm", near ? "-5" : "INT_MIN");
            check(!r.why && all_finite(r.out, 0, TOKV) && all_nan(r.out, TOKV, TOKV) && all_nan(r.out, 2 * TOKV, TOKV), w);
        }
    }
}

static void part_lists(ggml_backend_t be) {
    lists(be, false);
}
static void part_near(ggml_backend_t be) {
    lists(be, true);
}

static void part_fin(ggml_backend_t be) {
    for (const bool q8 : { true, false }) {
        std::mt19937 rng(q8 ? 41 : 42);
        const int n_kv = 200;
        kvdata k = make_kv(q8, n_kv, rng, 1.0f);
        kvdata v = make_kv(q8, n_kv, rng, 1.0f);
        const std::vector<int> nts = { 5, 0, 16, -3, 1, 0, 33 };
        problem p = make_problem((int) nts.size(), 64, rng);
        for (int t = 0; t < p.n_tok; ++t) {
            set_list(p, t, std::max(nts[t], 0), n_kv, rng);
            p.n_t[t] = nts[t];
        }
        const result om = run(be, OM, k, v, p);
        for (const int f : { OM, SM }) {
            const result r = f == OM ? om : run(be, f, k, v, p);
            for (int t = 0; t < p.n_tok; ++t) {
                char w[160];
                snprintf(w, sizeof(w), "fin %s %s token %d (n_t %d): %s", q8 ? "Q8_0" : "F16", f == OM ? "Om" : "Sm", t, nts[t],
                         nts[t] > 0 ? "finite, written, == Om" : "NaN in every value");
                const bool ok = !r.why && !om.why && (nts[t] > 0 ? all_finite(r.out, t * TOKV, TOKV) && same_bits(r.out, om.out, t * TOKV, TOKV) &&
                                                                   none_is(r.out, t * TOKV, TOKV, r.sentinel) && none_is(om.out, t * TOKV, TOKV, om.sentinel)
                                                                 : all_nan(r.out, t * TOKV, TOKV));
                check(ok, w);
            }
        }
    }
}

static void part_poison(ggml_backend_t be) {
    for (const bool q8 : { true, false }) {
        std::mt19937 rng(q8 ? 51 : 52);
        const int n_kv = 400;
        kvdata k = make_kv(q8, n_kv, rng, 1.0f);
        kvdata v = make_kv(q8, n_kv, rng, 1.0f);
        problem p = make_problem(4, 160, rng);
        std::vector<char> used(n_kv, 0);
        std::vector<int32_t> cells(n_kv);
        for (int i = 0; i < n_kv; ++i) cells[i] = i;
        std::shuffle(cells.begin(), cells.end(), rng);
        // the 4 lists take cells [0, 280) of the shuffled order; the other 120 cells are in no list
        const int lens[4] = { 37, 160, 3, 80 };
        int at = 0;
        for (int t = 0; t < 4; ++t) {
            for (int j = 0; j < lens[t]; ++j) {
                p.rows[(size_t) t * p.n_pack + j] = cells[at];
                used[cells[at++]] = 1;
            }
            p.n_t[t] = lens[t];
        }
        kvdata k2 = k, v2 = v;
        int n_poison = 0;
        for (int c = 0; c < n_kv; ++c) {
            if (used[c]) continue;
            const float amp = (n_poison % 3 == 0) ? NAN : (n_poison % 3 == 1) ? INFINITY : 1.0e4f;
            fill_cell(k2, c, rng, std::isnan(amp) ? 1.0f : amp, false);
            fill_cell(v2, c, rng, std::isnan(amp) ? 1.0f : amp, false);
            if (std::isnan(amp)) { // NaN scale / halves
                for (int h = 0; h < NKV; ++h) {
                    uint8_t * rk = k2.row(c, h), * rv = v2.row(c, h);
                    const uint16_t nan_h = 0x7E00;
                    memcpy(rk, &nan_h, 2);
                    memcpy(rv, &nan_h, 2);
                }
            }
            ++n_poison;
        }
        for (const int f : { OM, SM }) {
            const result a = run(be, f, k, v, p), b = run(be, f, k2, v2, p);
            char w[160];
            snprintf(w, sizeof(w), "poison %s %s: %d cells in no list rewritten, out unchanged", q8 ? "Q8_0" : "F16", f == OM ? "Om" : "Sm", n_poison);
            check(!a.why && !b.why && n_poison == n_kv - 280 && same_bits(a.out, b.out, 0, a.out.size()) && all_finite(a.out, 0, a.out.size()), w);
            // control: token 2 takes one rewritten cell (a 1e4 one) in place of its last entry -> its out changes, the others do not
            problem pc = p;
            int c1 = -1;
            for (int c = 0, i = 0; c < n_kv; ++c) {
                if (!used[c]) {
                    if (i % 3 == 2) { c1 = c; break; }
                    ++i;
                }
            }
            pc.rows[(size_t) 2 * p.n_pack + 2] = c1;
            const result cc = run(be, f, k2, v2, pc);
            snprintf(w, sizeof(w), "poison %s %s control: a list with a rewritten cell changes its token only", q8 ? "Q8_0" : "F16", f == OM ? "Om" : "Sm");
            check(!cc.why && c1 >= 0 && !same_bits(cc.out, b.out, 2 * TOKV, TOKV) && same_bits(cc.out, b.out, 0, 2 * TOKV) &&
                  same_bits(cc.out, b.out, 3 * TOKV, TOKV), w);
            // the cells of another live token: token 1's cells rewritten change token 1 and no other token
            kvdata k3 = k2, v3 = v2;
            for (int j = 0; j < lens[1]; ++j) {
                const int c = p.rows[(size_t) 1 * p.n_pack + j];
                fill_cell(k3, c, rng, 2.0f, false);
                fill_cell(v3, c, rng, 2.0f, false);
            }
            const result d3 = run(be, f, k3, v3, p);
            snprintf(w, sizeof(w), "poison %s %s: the cells of token 1 rewritten change token 1 and no other token", q8 ? "Q8_0" : "F16", f == OM ? "Om" : "Sm");
            check(!d3.why && !same_bits(d3.out, b.out, 1 * TOKV, TOKV) && same_bits(d3.out, b.out, 0, TOKV) && same_bits(d3.out, b.out, 2 * TOKV, 2 * TOKV), w);
        }
    }
}

int main(int argc, char ** argv) {
    setvbuf(stdout, nullptr, _IOLBF, 0);
    // BACKEND_DIR is an absolute path (checked as text before anything is loaded): an empty or option-like argument is refused
    if (argc < 2 || argv[1][0] != '/') {
        fprintf(stderr, "usage: hip-qsa-tok-f ABS_BACKEND_DIR [--part guards|forms|lists|fin|poison|near]\n");
        return 2;
    }
    const std::vector<std::pair<std::string, void (*)(ggml_backend_t)>> parts = {
        { "guards", part_guards }, { "forms", part_forms }, { "lists", part_lists }, { "fin", part_fin }, { "poison", part_poison },
        { "near", part_near },
    };
    std::string part;
    for (int i = 2; i < argc; ++i) {
        if (std::strcmp(argv[i], "--part") == 0 && i + 1 < argc && part.empty()) {
            part = argv[++i];
            if (std::none_of(parts.begin(), parts.end(), [&](const auto & x) { return x.first == part; })) {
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
        return 3;
    }
    g_attn = (qsa_tok_attn_fn) ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(dev), "ggml_backend_qwen4_qsa_tok_attn");
    if (!g_attn) {
        printf("INVALID: the backend of %s has no ggml_backend_qwen4_qsa_tok_attn\n", ggml_backend_dev_name(dev));
        return 3;
    }
    ggml_backend_t be = ggml_backend_dev_init(dev, nullptr);
    if (!be) {
        printf("INVALID: cannot open %s\n", ggml_backend_dev_name(dev));
        return 3;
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
            return 3;
        }
    }
    // near is a subset of lists: only by name
    for (const auto & [name, fn] : parts) {
        if ((part.empty() && name != "near") || part == name) {
            const int p0 = g_pass, f0 = g_fail;
            fn(be);
            printf("part %s: %d passed, %d failed\n", name.c_str(), g_pass - p0, g_fail - f0);
        }
    }
    ggml_backend_free(be);
    const bool ok = g_fail == 0 && g_pass > 0;
    printf("hip-qsa-tok-f: %s (%d passed, %d failed)\n", ok ? "OK" : "FAIL", g_pass, g_fail);
    return ok ? 0 : 1;
}
