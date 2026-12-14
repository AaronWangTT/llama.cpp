// Standalone GPU fixture for the Y forms of the per-token QSA attention F (ggml-cuda/qwen4-qsa-tok-fy.cu: Yp1, Yb2, SW4 with H1 padding;
// no graph uses them yet), reached through ggml_backend_qwen4_qsa_tok_fy_v2 of the HIP backend, against the oracle Om of F reached through
// ggml_backend_qwen4_qsa_tok_attn (form 0). The lists are made on the host; no own-list builder runs. Every printed check counts in the
// exit code; no HIP device or a missing hook is a failure, not a skip; a refusal where a launch is expected is a failure. Each part runs
// a fixed number of checks (guards 65, forms 288, steps 156, h1 72, fin 50, own 18, stale 36, loads 64); another count is a failure.
// Before any part: the device premise (hip-fixture-verdict.h): the backend's device, by a property query, is gfx1103 with wave size 32,
// else the run is INVALID (exit 3) and no part runs.
//   guards:  the old hook name ggml_backend_qwen4_qsa_tok_fy has no proc; the hook refuses before any launch (the out and S buffer actually passed keep their bytes): unknown forms, n_tok 257, n_pack 2320 / 15, n_kv 0, K and V
//            of two types, q of another shape, an S buffer one float short, out over q, sbuf over k, out passed as sbuf, a tensor in
//            a host buffer, a witness one word short or of type F32, out over the witness. At the limits (n_tok 256, n_pack 2304)
//            every form is taken and equals Om.
//   forms:   Q8_0 and F16, n_tok in {1, 2, 3, 4, 5, 8, 16, 17, 19, 24, 47, 64}, lists of n_t in {1, 15, 16, 17, 127, 128, 129, 2304}
//            cells in random order, random Q / K / V: every value of every form equals Om (32-bit patterns, signed zero included),
//            and the three forms equal each other; the S buffer prefilled with 0xFF or 0x00 gives the same bits.
//   steps:   crafted K so that the running max of a head rises by +2 and then by +25 (past the FTZ cut) in two consecutive steps, one
//            head at a time, every head, and ties (each token on its own cells; the planted events are checked in the stored K): equal
//            to Om.
//   h1:      H1 padding and list entries that are not cells. The K / V buffers have one poisoned cell (NaN) before cell 0 and one after
//            cell n_kv - 1; the list entries after n_t point there (-1, n_kv), and entries inside n_t of -1, n_kv, n_kv + 1000,
//            INT_MAX and INT_MIN load nothing (+0 halves); also with entry 0 not a cell ([-1, c], [c, -1, c], no cell at all): every
//            token equal to Om, no NaN.
//   fin:     a mixed launch with the output prefilled by the finite sentinel 0x5EED5EED: tokens with n_t <= 0 give the NaN class in
//            every value, the others equal Om, no sentinel is left; n_t past n_pack reads n_pack entries.
//   own:     the values of one token do not change when every K / V cell outside its list and the Q of every other token are NaN;
//            positive controls: a changed V value of one of its own rows, and a changed Q of the token, change its values.
//   stale:   the same S buffer and outputs first with lists of 2304, then with lists of 1, 17, 0 and 33 entries, without a new fill:
//            the short lists equal Om, the empty one gives the NaN class.
//   loads:   the witness instances of the kernels (the hook's wit tensor): the cell of every K / V row load per key slot equals the
//            list rule of qwen4-qsa-tok-f.cuh (an entry loads only when it is a cell, a padding slot of the last step loads entry 0 only
//            when it is a cell, nothing else loads), the identity words of the kernels that ran are those of the form asked for, and
//            the values equal Om and the run without the witness; on valid lists and on lists with entries that are not cells.
//   hip-qsa-tok-fy ABS_BACKEND_DIR [--part guards|forms|steps|h1|fin|own|stale|loads]   (an absolute path, one --part at most; else exit 2)
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "hip-fixture-verdict.h"
#include "ggml-cuda/qwen4-qsa-tok-fy-limits.h"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <string>
#include <utility>
#include <vector>

// ggml_backend_qwen4_qsa_tok_fy_v2 (HIP backend, test only; the name without _v2 had the signature without wit and is not given out): Y form 0 = Yp1, 1 = Yb2, 2 = SW4 (its own ids). q and out F32 [256, 16, n_tok], k and v
// Q8_0 or F16 [256, 2, n_kv] (nb[2] the bytes of a cell), rows I32 [n_pack, n_tok], n_t I32 [n_tok], sbuf F32, wit nullptr or I32 (the
// witness of qwen4-qsa-tok-fy-limits.h). Returns nullptr when taken, else why nothing was launched.
typedef const char * (*qsa_tok_fy_fn)(ggml_backend_t backend, int form, float scale, const ggml_tensor * q, const ggml_tensor * k,
        const ggml_tensor * v, const ggml_tensor * rows, const ggml_tensor * n_t, ggml_tensor * sbuf, ggml_tensor * out, ggml_tensor * wit,
        int n_rep, float * ms);
// ggml_backend_device_arch (HIP backend, test only): the arch name and the wave size of the backend's device
typedef const char * (*device_arch_fn)(ggml_backend_t, char * arch, size_t n, int * warp_size);
// ggml_backend_qwen4_qsa_tok_attn (HIP backend, test only): a form id of F (QWEN4_QSA_TOK_FORM_*), FORM_OM = the oracle Om; the
// tensors of the Y forms without sbuf
typedef const char * (*qsa_tok_attn_fn)(ggml_backend_t backend, int form, float scale, const ggml_tensor * q, const ggml_tensor * k,
        const ggml_tensor * v, const ggml_tensor * rows, const ggml_tensor * n_t, ggml_tensor * out, int n_rep, float * ms);

static qsa_tok_fy_fn   g_fy   = nullptr;
static qsa_tok_attn_fn g_attn = nullptr;
static int g_fail = 0;
static int g_pass = 0;

static constexpr int      N_FORM   = 3;
static constexpr int      FORM_OM  = QWEN4_QSA_TOK_FORM_OM;
static constexpr int      D        = 256;
static constexpr int      N_HEAD   = 16;
static constexpr int      N_HKV    = 2;
static constexpr uint32_t SENTINEL = 0x5EED5EEDu; // a finite f32
static const char * const FORM_NAME[N_FORM] = { "Yp1", "Yb2", "SW4" };

static void check(bool ok, const char * fmt, ...) __attribute__((format(printf, 2, 3)));
static void check(bool ok, const char * fmt, ...) {
    char buf[512];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, sizeof(buf), fmt, ap);
    va_end(ap);
    printf("%s %s\n", ok ? "PASS" : "FAIL", buf);
    (ok ? g_pass : g_fail)++;
}

static uint16_t f2h(float f) {
    return ggml_fp32_to_fp16(f);
}

// a problem: n_kv cells of K and V (two KV heads each) and one poisoned cell before and after them, n_tok tokens of Q, the own lists
struct fixture {
    bool q8 = true;
    int  n_tok = 1, n_kv = 64, n_pack = 2304;
    float scale = 1.0f/16.0f;
    std::vector<float>    q;      // [n_tok][16][256]
    std::vector<uint8_t>  k, v;   // [n_kv + 2][cell_bytes]: cell c of the window at c + 1
    std::vector<int32_t>  rows;   // [n_tok][n_pack]
    std::vector<int32_t>  n_t;    // [n_tok]
    size_t row_bytes() const { return q8 ? 272 : 512; }
    size_t cell_bytes() const { return 2*row_bytes(); }
};

// the shape of a fixture as the forms see it
static qwen4_qsa_tok_f_shape shape_of(const fixture & f) {
    qwen4_qsa_tok_f_shape s = {};
    s.n_tok      = f.n_tok;
    s.n_head     = N_HEAD;
    s.n_head_kv  = N_HKV;
    s.head_dim   = D;
    s.q8         = f.q8;
    s.row_bytes  = (int64_t) f.row_bytes();
    s.cell_bytes = (int64_t) f.cell_bytes();
    s.n_kv       = f.n_kv;
    s.n_pack     = f.n_pack;
    return s;
}

// one 32-value Q8_0 block: scale d, quants q
static void put_q8_block(uint8_t * b, float d, const int8_t * qs) {
    const uint16_t h = f2h(d);
    memcpy(b, &h, 2);
    memcpy(b + 2, qs, 32);
}

// cell c (-1 .. n_kv) of K or V, KV head h, value x of dim i: F16 directly; Q8_0 as quant round(x / d) of the block's scale d
static void set_row(fixture & f, std::vector<uint8_t> & kv, int c, int h, const std::vector<float> & x) {
    uint8_t * row = kv.data() + (size_t) (c + 1)*f.cell_bytes() + (size_t) h*f.row_bytes();
    if (f.q8) {
        for (int b = 0; b < D/32; ++b) {
            float amax = 0.0f;
            for (int i = 0; i < 32; ++i) {
                amax = std::max(amax, std::fabs(x[32*b + i]));
            }
            const float d = amax > 0.0f ? amax/127.0f : 0.0f;
            int8_t qs[32];
            for (int i = 0; i < 32; ++i) {
                qs[i] = d > 0.0f ? (int8_t) std::lround(x[32*b + i]/d) : 0;
            }
            put_q8_block(row + 34*b, d, qs);
        }
    } else {
        for (int i = 0; i < D; ++i) {
            const uint16_t h16 = f2h(x[i]);
            memcpy(row + 2*i, &h16, 2);
        }
    }
}

// every byte of cell c (both KV heads) of K and V set to 0xFF: F16 NaN halves; Q8_0 a NaN scale
static void poison_cell(fixture & f, int c) {
    memset(f.k.data() + (size_t) (c + 1)*f.cell_bytes(), 0xFF, f.cell_bytes());
    memset(f.v.data() + (size_t) (c + 1)*f.cell_bytes(), 0xFF, f.cell_bytes());
}

static fixture make_fixture(bool q8, int n_tok, int n_kv, int n_pack, std::mt19937 & rng) {
    fixture f;
    f.q8 = q8;
    f.n_tok = n_tok;
    f.n_kv = n_kv;
    f.n_pack = n_pack;
    std::uniform_real_distribution<float> u(-1.0f, 1.0f);
    f.q.resize((size_t) n_tok*N_HEAD*D);
    for (float & x : f.q) {
        x = 4.0f*u(rng);
    }
    f.k.assign((size_t) (n_kv + 2)*f.cell_bytes(), 0);
    f.v.assign((size_t) (n_kv + 2)*f.cell_bytes(), 0);
    std::vector<float> x(D);
    for (int c = 0; c < n_kv; ++c) {
        for (int h = 0; h < N_HKV; ++h) {
            for (float & y : x) {
                y = u(rng);
            }
            set_row(f, f.k, c, h, x);
            for (float & y : x) {
                y = u(rng);
            }
            set_row(f, f.v, c, h, x);
        }
    }
    poison_cell(f, -1);
    poison_cell(f, n_kv);
    f.rows.assign((size_t) n_tok*n_pack, 0);
    f.n_t.assign(n_tok, 0);
    return f;
}

// token t's list: n_t = n, its first min(n, n_pack) entries distinct cells of [c0, c1) (default: the window) in random order; the entries
// after them point at the poisoned cells -1 and n_kv. A fixture that asks for more cells than the range has, a range outside the window
// or a token outside the fixture is a failure, and the list is not written.
static void set_list(fixture & f, int t, int n, std::mt19937 & rng, int c0 = 0, int c1 = -1) {
    c1 = c1 < 0 ? f.n_kv : c1;
    const int m = std::min(n, f.n_pack);
    if (t < 0 || t >= f.n_tok || c0 < 0 || c0 > c1 || c1 > f.n_kv || m > c1 - c0) {
        printf("FAIL fixture: token %d of %d, a list of %d distinct cells from the cells [%d, %d) of %d\n", t, f.n_tok, m, c0, c1, f.n_kv);
        g_fail++;
        return;
    }
    std::vector<int32_t> c(c1 - c0);
    for (int i = 0; i < c1 - c0; ++i) {
        c[i] = c0 + i;
    }
    std::shuffle(c.begin(), c.end(), rng);
    int32_t * r = f.rows.data() + (size_t) t*f.n_pack;
    for (int i = 0; i < f.n_pack; ++i) {
        r[i] = i < m ? c[i] : (i % 2 == 0 ? -1 : f.n_kv);
    }
    f.n_t[t] = n;
}

// the value of dim i of cell c, KV head h as the kernels read it (Q8_0: quant times the f16 scale; F16: the half)
static float kv_value(const fixture & f, const std::vector<uint8_t> & kv, int c, int h, int i) {
    const uint8_t * row = kv.data() + (size_t) (c + 1)*f.cell_bytes() + (size_t) h*f.row_bytes();
    uint16_t hd;
    if (f.q8) {
        memcpy(&hd, row + 34*(i/32), 2);
        return ggml_fp16_to_fp32(hd)*(float) (int8_t) row[34*(i/32) + 2 + i % 32];
    }
    memcpy(&hd, row + 2*i, 2);
    return ggml_fp16_to_fp32(hd);
}

// the device side of a fixture; every output prefilled with the sentinel, the S buffer with fill
struct dev {
    ggml_context * ctx = nullptr;
    ggml_backend_buffer_t buf = nullptr;
    ggml_tensor * q = nullptr, * kb = nullptr, * vb = nullptr, * k = nullptr, * v = nullptr, * rows = nullptr, * n_t = nullptr;
    ggml_tensor * sbuf = nullptr, * out = nullptr;
    bool ok = false;
};

static int64_t sbuf_floats(const fixture & f) {
    return (int64_t) f.n_tok*N_HKV*(f.n_pack/16)*128;
}

static dev upload(ggml_backend_t be, const fixture & f, int64_t sbuf_n = -1) {
    dev d;
    ggml_init_params ip = { ggml_tensor_overhead()*64, nullptr, true };
    d.ctx = ggml_init(ip);
    const ggml_type t = f.q8 ? GGML_TYPE_Q8_0 : GGML_TYPE_F16;
    d.q    = ggml_new_tensor_3d(d.ctx, GGML_TYPE_F32, D, N_HEAD, f.n_tok);
    d.kb   = ggml_new_tensor_3d(d.ctx, t, D, N_HKV, f.n_kv + 2);
    d.vb   = ggml_new_tensor_3d(d.ctx, t, D, N_HKV, f.n_kv + 2);
    d.k    = ggml_view_3d(d.ctx, d.kb, D, N_HKV, f.n_kv, d.kb->nb[1], d.kb->nb[2], d.kb->nb[2]);
    d.v    = ggml_view_3d(d.ctx, d.vb, D, N_HKV, f.n_kv, d.vb->nb[1], d.vb->nb[2], d.vb->nb[2]);
    d.rows = ggml_new_tensor_2d(d.ctx, GGML_TYPE_I32, f.n_pack, f.n_tok);
    d.n_t  = ggml_new_tensor_1d(d.ctx, GGML_TYPE_I32, f.n_tok);
    d.sbuf = ggml_new_tensor_1d(d.ctx, GGML_TYPE_F32, std::max<int64_t>(sbuf_n >= 0 ? sbuf_n : sbuf_floats(f), 1));
    d.out  = ggml_new_tensor_3d(d.ctx, GGML_TYPE_F32, D, N_HEAD, f.n_tok);
    d.buf  = ggml_backend_alloc_ctx_tensors(d.ctx, be);
    if (!d.buf) {
        return d;
    }
    ggml_backend_tensor_set(d.q, f.q.data(), 0, ggml_nbytes(d.q));
    ggml_backend_tensor_set(d.kb, f.k.data(), 0, ggml_nbytes(d.kb));
    ggml_backend_tensor_set(d.vb, f.v.data(), 0, ggml_nbytes(d.vb));
    ggml_backend_tensor_set(d.rows, f.rows.data(), 0, ggml_nbytes(d.rows));
    ggml_backend_tensor_set(d.n_t, f.n_t.data(), 0, ggml_nbytes(d.n_t));
    d.ok = true;
    return d;
}

static void release(dev & d) {
    if (d.buf) {
        ggml_backend_buffer_free(d.buf);
    }
    if (d.ctx) {
        ggml_free(d.ctx);
    }
    d = dev();
}

// a view made after the allocation gets its buffer here
static ggml_tensor * ready(ggml_tensor * t) {
    ggml_backend_view_init(t);
    return t;
}

static void prefill(dev & d, uint8_t sbuf_fill) {
    std::vector<uint32_t> s(ggml_nelements(d.out), SENTINEL);
    ggml_backend_tensor_set(d.out, s.data(), 0, ggml_nbytes(d.out));
    ggml_backend_tensor_memset(d.sbuf, sbuf_fill, 0, ggml_nbytes(d.sbuf));
}

static std::vector<uint32_t> read_out(ggml_backend_t be, const dev & d) {
    ggml_backend_synchronize(be);
    std::vector<uint32_t> o(ggml_nelements(d.out));
    ggml_backend_tensor_get(d.out, o.data(), 0, ggml_nbytes(d.out));
    return o;
}

struct result {
    const char * why = "not run";
    std::vector<uint32_t> out;
};

// form f of the Y forms (0..2), or the oracle Om (f = -1)
static result run(ggml_backend_t be, dev & d, const fixture & f, int form, uint8_t sbuf_fill = 0xFF) {
    result r;
    if (!d.ok) {
        r.why = "allocation";
        return r;
    }
    prefill(d, sbuf_fill);
    r.why = form < 0 ? g_attn(be, FORM_OM, f.scale, d.q, d.k, d.v, d.rows, d.n_t, d.out, 0, nullptr) :
                       g_fy(be, form, f.scale, d.q, d.k, d.v, d.rows, d.n_t, d.sbuf, d.out, nullptr, 0, nullptr);
    r.out = read_out(be, d);
    return r;
}

// values of token t that differ between a and b (bit patterns)
static int diff_tok(const std::vector<uint32_t> & a, const std::vector<uint32_t> & b, int t) {
    int n = 0;
    for (int i = 0; i < N_HEAD*D; ++i) {
        n += a[(size_t) t*N_HEAD*D + i] != b[(size_t) t*N_HEAD*D + i];
    }
    return n;
}

static int diff_all(const std::vector<uint32_t> & a, const std::vector<uint32_t> & b) {
    if (a.size() != b.size() || a.empty()) {
        return -1;
    }
    int n = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        n += a[i] != b[i];
    }
    return n;
}

static int count_tok(const std::vector<uint32_t> & a, int t, const std::function<bool(uint32_t)> & pred) {
    int n = 0;
    for (int i = 0; i < N_HEAD*D; ++i) {
        n += pred(a[(size_t) t*N_HEAD*D + i]) ? 1 : 0;
    }
    return n;
}

static bool is_nan_bits(uint32_t u) {
    return (u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0;
}

// every form against Om and against each other on one fixture; with the S buffer prefilled 0xFF (NaN) and 0x00
static void compare_forms(ggml_backend_t be, const fixture & f, const char * what, bool no_nan = true) {
    dev d = upload(be, f);
    if (!d.ok) {
        check(false, "%s: allocation", what);
        return;
    }
    const result om = run(be, d, f, -1);
    check(om.why == nullptr, "%s: Om taken (%s)", what, om.why ? om.why : "taken");
    std::vector<uint32_t> first;
    for (int form = 0; form < N_FORM; ++form) {
        for (uint8_t fill : { (uint8_t) 0xFF, (uint8_t) 0x00 }) {
            const result r = run(be, d, f, form, fill);
            const int dom = om.why == nullptr && r.why == nullptr ? diff_all(r.out, om.out) : -1;
            int nan = 0, sent = 0;
            for (uint32_t u : r.out) {
                nan  += is_nan_bits(u);
                sent += u == SENTINEL;
            }
            check(r.why == nullptr && dom == 0 && sent == 0 && (!no_nan || nan == 0), "%s: %s sbuf 0x%02X == Om (%s, %d values differ, %d NaN, %d sentinel)",
                what, FORM_NAME[form], fill, r.why ? r.why : "taken", dom, nan, sent);
            if (first.empty() && r.why == nullptr) {
                first = r.out;
            } else if (r.why == nullptr) {
                const int dd = diff_all(r.out, first);
                check(dd == 0, "%s: %s sbuf 0x%02X == the first form run (%d values differ)", what, FORM_NAME[form], fill, dd);
            }
        }
    }
    release(d);
}

// call (expected to refuse) with out o seeded by the sentinel and the S buffer sb by 0xA5 bytes (o may lie over sb or an input: the
// bytes read back after seeding are the reference); true when neither changed
static bool untouched_after(ggml_backend_t be, ggml_tensor * o, ggml_tensor * sb, const std::function<const char *()> & call, const char *& why) {
    std::vector<uint8_t> ss(ggml_nbytes(sb), 0xA5);
    std::vector<uint32_t> so(ggml_nbytes(o)/4, SENTINEL);
    ggml_backend_tensor_set(sb, ss.data(), 0, ss.size());
    ggml_backend_tensor_set(o, so.data(), 0, so.size()*4);
    std::vector<uint8_t> b_sb(ss.size()), b_o(ggml_nbytes(o)), a_sb(ss.size()), a_o(ggml_nbytes(o));
    ggml_backend_tensor_get(sb, b_sb.data(), 0, b_sb.size());
    ggml_backend_tensor_get(o, b_o.data(), 0, b_o.size());
    why = call();
    ggml_backend_synchronize(be);
    ggml_backend_tensor_get(sb, a_sb.data(), 0, a_sb.size());
    ggml_backend_tensor_get(o, a_o.data(), 0, a_o.size());
    return a_sb == b_sb && a_o == b_o;
}

// ------------------------------------------------------------------------------------------------------------------------------ guards
static void part_guards(ggml_backend_t be) {
    std::mt19937 rng(11);
    // the hook of the signature without wit is not given out under its old name: a caller built for it finds no proc
    {
        ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(be));
        const void * old = ggml_backend_reg_get_proc_address(reg, "ggml_backend_qwen4_qsa_tok_fy");
        check(old == nullptr && g_fy != nullptr, "guards: the old hook name ggml_backend_qwen4_qsa_tok_fy has no proc, the _v2 name has one (old %s)",
            old ? "found" : "none");
    }
    for (bool q8 : { true, false }) {
        const char * lay = q8 ? "Q8_0" : "F16";
        fixture f = make_fixture(q8, 4, 1200, 2304, rng);
        for (int t = 0; t < f.n_tok; ++t) {
            set_list(f, t, 17 + 50*t, rng);
        }
        dev d = upload(be, f);
        if (!d.ok) {
            check(false, "%s guards: allocation", lay);
            continue;
        }
        // a refusal launches nothing: the out and sbuf actually passed (seeded here) keep their seeds
        const auto refused = [&](const char * name, ggml_tensor * o, ggml_tensor * sb, const std::function<const char *()> & call, const char * want) {
            const char * why = nullptr;
            const bool untouched = untouched_after(be, o, sb, call, why);
            check(why != nullptr && strstr(why, want) != nullptr && untouched, "%s guards: %s refused (%s), out and sbuf untouched %d", lay, name,
                why ? why : "taken", (int) untouched);
        };
        for (int form : { -1, 3, INT_MIN, INT_MAX }) {
            char n[64];
            snprintf(n, sizeof(n), "form %d", form);
            refused(n, d.out, d.sbuf, [&]() { return g_fy(be, form, f.scale, d.q, d.k, d.v, d.rows, d.n_t, d.sbuf, d.out, nullptr, 0, nullptr); }, "unknown Y form");
        }
        {
            // a q of 3 tokens with out and lists of 4
            ggml_tensor * q3 = ready(ggml_view_3d(d.ctx, d.q, D, N_HEAD, 3, d.q->nb[1], d.q->nb[2], 0));
            refused("q of another shape", d.out, d.sbuf, [&]() { return g_fy(be, 0, f.scale, q3, d.k, d.v, d.rows, d.n_t, d.sbuf, d.out, nullptr, 0, nullptr); }, "another type, shape");
            // the S buffer one float short
            ggml_tensor * s1 = ready(ggml_view_1d(d.ctx, d.sbuf, sbuf_floats(f) - 1, 0));
            refused("sbuf one float short", d.out, s1, [&]() { return g_fy(be, 0, f.scale, d.q, d.k, d.v, d.rows, d.n_t, s1, d.out, nullptr, 0, nullptr); }, "sbuf is smaller");
            // out over q, out over sbuf, sbuf over k (an F32 tensor placed at the bytes of k)
            ggml_tensor * oq = ready(ggml_view_3d(d.ctx, d.q, D, N_HEAD, f.n_tok, d.q->nb[1], d.q->nb[2], 0));
            refused("out over q", oq, d.sbuf, [&]() { return g_fy(be, 0, f.scale, d.q, d.k, d.v, d.rows, d.n_t, d.sbuf, oq, nullptr, 0, nullptr); }, "overlaps");
            ggml_tensor * os = ready(ggml_view_3d(d.ctx, d.sbuf, D, N_HEAD, f.n_tok, D*4, D*N_HEAD*4, 0));
            refused("out over sbuf", os, d.sbuf, [&]() { return g_fy(be, 0, f.scale, d.q, d.k, d.v, d.rows, d.n_t, d.sbuf, os, nullptr, 0, nullptr); }, "overlaps");
            ggml_tensor * sk = ggml_new_tensor_1d(d.ctx, GGML_TYPE_F32, sbuf_floats(f));
            if (ggml_nbytes(sk) <= ggml_nbytes(d.kb) + ggml_nbytes(d.vb)) {
                ggml_backend_tensor_alloc(d.buf, sk, d.kb->data);
                refused("sbuf over k", d.out, sk, [&]() { return g_fy(be, 0, f.scale, d.q, d.k, d.v, d.rows, d.n_t, sk, d.out, nullptr, 0, nullptr); }, "overlaps");
            } else {
                check(false, "%s guards: sbuf over k does not fit the K and V buffers", lay);
            }
            // rows of n_pack 2320, 15 (a view of the rows tensor, same tokens)
            ggml_tensor * r15 = ready(ggml_view_2d(d.ctx, d.rows, 15, f.n_tok, 15*4, 0));
            refused("n_pack 15", d.out, d.sbuf, [&]() { return g_fy(be, 0, f.scale, d.q, d.k, d.v, r15, d.n_t, d.sbuf, d.out, nullptr, 0, nullptr); }, "multiple of 16");
            // K and V of two types: v viewed as the other type
            ggml_tensor * vx = ready(ggml_view_3d(d.ctx, d.vb, D, N_HKV, f.n_kv, d.vb->nb[1], d.vb->nb[2], d.vb->nb[2]));
            vx->type = q8 ? GGML_TYPE_F16 : GGML_TYPE_Q8_0;
            refused("K and V of two types", d.out, d.sbuf, [&]() { return g_fy(be, 0, f.scale, d.q, d.k, vx, d.rows, d.n_t, d.sbuf, d.out, nullptr, 0, nullptr); }, "not both");
            // n_kv 0
            ggml_tensor * k0 = ready(ggml_view_3d(d.ctx, d.kb, D, N_HKV, 0, d.kb->nb[1], d.kb->nb[2], d.kb->nb[2]));
            ggml_tensor * v0 = ready(ggml_view_3d(d.ctx, d.vb, D, N_HKV, 0, d.vb->nb[1], d.vb->nb[2], d.vb->nb[2]));
            refused("n_kv 0", d.out, d.sbuf, [&]() { return g_fy(be, 0, f.scale, d.q, k0, v0, d.rows, d.n_t, d.sbuf, d.out, nullptr, 0, nullptr); }, "n_kv < 1");
        }
        {
            // a tensor in a host buffer
            ggml_init_params ip = { ggml_tensor_overhead()*2, nullptr, true };
            ggml_context * hc = ggml_init(ip);
            ggml_tensor * hq = ggml_new_tensor_3d(hc, GGML_TYPE_F32, D, N_HEAD, f.n_tok);
            ggml_backend_dev_t cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
            ggml_backend_buffer_t hb = cpu ? ggml_backend_alloc_ctx_tensors_from_buft(hc, ggml_backend_dev_buffer_type(cpu)) : nullptr;
            if (hb) {
                refused("q in a host buffer", d.out, d.sbuf, [&]() { return g_fy(be, 0, f.scale, hq, d.k, d.v, d.rows, d.n_t, d.sbuf, d.out, nullptr, 0, nullptr); }, "another type, shape or buffer");
                ggml_backend_buffer_free(hb);
            } else {
                check(false, "%s guards: host buffer allocation", lay);
            }
            ggml_free(hc);
        }
        {
            // the witness: one word short, of type F32 (a tensor at its bytes), out over it
            const qwen4_qsa_tok_f_shape s = shape_of(f);
            ggml_init_params ip = { ggml_tensor_overhead()*4, nullptr, true };
            ggml_context * wc = ggml_init(ip);
            ggml_tensor * wt = ggml_new_tensor_1d(wc, GGML_TYPE_I32, qwen4_qsa_tok_fy_wit_words(s));
            ggml_backend_buffer_t wb = ggml_backend_alloc_ctx_tensors(wc, be);
            if (wb) {
                ggml_tensor * w1 = ready(ggml_view_1d(wc, wt, ggml_nelements(wt) - 1, 0));
                refused("wit one word short", d.out, d.sbuf, [&]() { return g_fy(be, 0, f.scale, d.q, d.k, d.v, d.rows, d.n_t, d.sbuf, d.out, w1, 0, nullptr); }, "wit is smaller");
                ggml_tensor * wf = ggml_new_tensor_1d(wc, GGML_TYPE_F32, ggml_nelements(wt));
                ggml_backend_tensor_alloc(wb, wf, wt->data);
                refused("wit of type F32", d.out, d.sbuf, [&]() { return g_fy(be, 0, f.scale, d.q, d.k, d.v, d.rows, d.n_t, d.sbuf, d.out, wf, 0, nullptr); }, "another type, shape or buffer");
                ggml_tensor * ow = ggml_new_tensor_3d(wc, GGML_TYPE_F32, D, N_HEAD, f.n_tok);
                ggml_backend_tensor_alloc(wb, ow, wt->data);
                refused("out over wit", ow, d.sbuf, [&]() { return g_fy(be, 0, f.scale, d.q, d.k, d.v, d.rows, d.n_t, d.sbuf, ow, wt, 0, nullptr); }, "overlaps");
                ggml_backend_buffer_free(wb);
            } else {
                check(false, "%s guards: witness allocation", lay);
            }
            ggml_free(wc);
        }
        release(d);
        {
            // n_tok 257 and n_pack 2320: refused; n_tok 256 and n_pack 2304 (the limits): every form taken and == Om
            fixture g = make_fixture(q8, 257, 64, 2320, rng);
            for (int t = 0; t < g.n_tok; ++t) {
                set_list(g, t, 1 + t % 40, rng);
            }
            dev e = upload(be, g);
            if (!e.ok) {
                check(false, "%s guards: allocation (257 tokens)", lay);
            } else {
                for (int form = 0; form < N_FORM; ++form) {
                    const char * why = nullptr;
                    const bool untouched = untouched_after(be, e.out, e.sbuf,
                        [&]() { return g_fy(be, form, g.scale, e.q, e.k, e.v, e.rows, e.n_t, e.sbuf, e.out, nullptr, 0, nullptr); }, why);
                    check(why != nullptr && strstr(why, "n_tok > 256") != nullptr && untouched, "%s guards: %s n_tok 257 n_pack 2320 refused (%s), out and sbuf untouched %d",
                        lay, FORM_NAME[form], why ? why : "taken", (int) untouched);
                }
                ggml_tensor * r2 = ready(ggml_view_2d(e.ctx, e.rows, 2320, 256, e.rows->nb[1], 0));
                ggml_tensor * n2 = ready(ggml_view_1d(e.ctx, e.n_t, 256, 0));
                ggml_tensor * q2 = ready(ggml_view_3d(e.ctx, e.q, D, N_HEAD, 256, e.q->nb[1], e.q->nb[2], 0));
                ggml_tensor * o2 = ready(ggml_view_3d(e.ctx, e.out, D, N_HEAD, 256, e.out->nb[1], e.out->nb[2], 0));
                const char * why = nullptr;
                const bool untouched = untouched_after(be, o2, e.sbuf, [&]() { return g_fy(be, 0, g.scale, q2, e.k, e.v, r2, n2, e.sbuf, o2, nullptr, 0, nullptr); }, why);
                check(why != nullptr && strstr(why, "n_pack > 2304") != nullptr && untouched, "%s guards: n_pack 2320 refused (%s), out and sbuf untouched %d", lay,
                    why ? why : "taken", (int) untouched);
            }
            release(e);
            fixture h = make_fixture(q8, 256, 2400, 2304, rng);
            for (int t = 0; t < h.n_tok; ++t) {
                set_list(h, t, t % 3 == 0 ? 2304 : 1 + t % 40, rng);
            }
            compare_forms(be, h, q8 ? "Q8_0 guards: n_tok 256 n_pack 2304" : "F16 guards: n_tok 256 n_pack 2304");
        }
    }
}

// ------------------------------------------------------------------------------------------------------------------------------- forms
static void part_forms(ggml_backend_t be) {
    std::mt19937 rng(23);
    const int lens[] = { 1, 15, 16, 17, 127, 128, 129, 2304 };
    for (bool q8 : { true, false }) {
        for (int T : { 1, 2, 3, 4, 5, 8, 16, 17, 19, 24, 47, 64 }) {
            fixture f = make_fixture(q8, T, 3000, 2304, rng);
            for (int t = 0; t < T; ++t) {
                set_list(f, t, lens[(t + T) % 8], rng);
            }
            char w[64];
            snprintf(w, sizeof(w), "%s forms T %d", q8 ? "Q8_0" : "F16", T);
            compare_forms(be, f, w);
        }
    }
}

// ------------------------------------------------------------------------------------------------------------------------------- steps
// head n of token 0 sees the score of dim n of the K rows (Q: 16 at dim n of head n, 0 elsewhere, scale 1/16): the K rows of step 0
// have scores in [0, 1], one row of step 1 has the max + 2, one row of step 2 the max + 2 + 25 (past FTZ), for the heads of mask;
// token t uses the cells [64t, 64t + 64) only, so no other token's rows overwrite its planted values
static void craft_steps(fixture & f, int t, unsigned mask, bool tie, std::mt19937 & rng) {
    std::uniform_real_distribution<float> u(0.0f, 1.0f);
    for (int h = 0; h < N_HEAD; ++h) {
        for (int i = 0; i < D; ++i) {
            f.q[((size_t) t*N_HEAD + h)*D + i] = i == h % 8 ? 16.0f : 0.0f;
        }
    }
    const int n = 3*16 + 5;
    set_list(f, t, n, rng, 64*t, 64*t + 64);
    const int32_t * r = f.rows.data() + (size_t) t*f.n_pack;
    std::vector<float> x(D);
    for (int i = 0; i < n; ++i) {
        for (int kvh = 0; kvh < N_HKV; ++kvh) {
            for (int dd = 0; dd < D; ++dd) {
                x[dd] = dd < 8 ? u(rng) : 0.0f;
            }
            for (int c = 0; c < 8; ++c) {
                if (!(mask & (1u << (8*kvh + c)))) {
                    continue;
                }
                if (i == 16 + 3) {
                    x[c] = 3.0f;
                } else if (i == 32 + 7) {
                    x[c] = 28.0f;
                } else if (tie && i == 32 + 9) {
                    x[c] = 28.0f;
                }
            }
            set_row(f, f.k, r[i], kvh, x);
        }
    }
}

static void part_steps(ggml_backend_t be) {
    std::mt19937 rng(37);
    for (bool q8 : { true, false }) {
        const struct { unsigned mask; bool tie; const char * name; } cases[] = {
            { 0x0001u, false, "head 0" }, { 0x0100u, false, "head 8" }, { 0x5555u, false, "even heads" }, { 0xFFFFu, false, "every head" },
            { 0xFFFFu, true, "every head, a tie" }, { 0x0000u, false, "no rise" },
        };
        for (const auto & cs : cases) {
            fixture f = make_fixture(q8, 3, 400, 2304, rng);
            for (int t = 0; t < f.n_tok; ++t) {
                craft_steps(f, t, t == 0 ? cs.mask : ~cs.mask & 0xFFFFu, cs.tie, rng);
            }
            char w[96];
            snprintf(w, sizeof(w), "%s steps %s", q8 ? "Q8_0" : "F16", cs.name);
            // the planted events as stored (after the Q8_0 rounding and every write): per crafted head the max of step 1 >= the max of
            // step 0 + 1.5, the max of step 2 >= the max of step 1 + 20, and with the tie the two rows of step 2 equal
            int bad = 0, heads = 0;
            for (int t = 0; t < f.n_tok; ++t) {
                const unsigned mt = t == 0 ? cs.mask : ~cs.mask & 0xFFFFu;
                const int32_t * r = f.rows.data() + (size_t) t*f.n_pack;
                for (int c = 0; c < N_HEAD; ++c) {
                    if (!(mt & (1u << c))) {
                        continue;
                    }
                    ++heads;
                    float mx[3] = { -INFINITY, -INFINITY, -INFINITY };
                    for (int i = 0; i < 48; ++i) {
                        mx[i/16] = std::max(mx[i/16], kv_value(f, f.k, r[i], c/8, c % 8));
                    }
                    bad += !(mx[1] >= mx[0] + 1.5f && mx[2] >= mx[1] + 20.0f);
                    if (cs.tie) {
                        bad += kv_value(f, f.k, r[39], c/8, c % 8) != kv_value(f, f.k, r[41], c/8, c % 8);
                    }
                }
            }
            check(bad == 0 && heads > 0, "%s: fixture, the planted rises%s are in the stored K (%d bad of %d heads)", w, cs.tie ? " and the tie" : "", bad, heads);
            compare_forms(be, f, w);
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------------------------- h1
static void part_h1(ggml_backend_t be) {
    std::mt19937 rng(41);
    for (bool q8 : { true, false }) {
        const char * lay = q8 ? "Q8_0" : "F16";
        // padding only (n_t % 16 in {1, 15} and others), the entries after n_t point at the poisoned cells
        {
            fixture f = make_fixture(q8, 6, 2400, 2304, rng);
            const int lens[] = { 1, 15, 17, 31, 33, 2303 };
            for (int t = 0; t < f.n_tok; ++t) {
                set_list(f, t, lens[t], rng);
            }
            char w[64];
            snprintf(w, sizeof(w), "%s h1 padding", lay);
            compare_forms(be, f, w);
        }
        // entries inside n_t that are not cells load nothing (+0 halves, not masked: as in Om)
        {
            fixture f = make_fixture(q8, 5, 500, 2304, rng);
            const int32_t bad[] = { -1, f.n_kv, f.n_kv + 1000, INT_MAX, INT_MIN };
            for (int t = 0; t < f.n_tok; ++t) {
                set_list(f, t, 40 + 7*t, rng);
                int32_t * r = f.rows.data() + (size_t) t*f.n_pack;
                r[3]  = bad[t];
                r[16] = bad[(t + 1) % 5];
                r[39] = bad[(t + 2) % 5];
            }
            char w[64];
            snprintf(w, sizeof(w), "%s h1 entries not cells", lay);
            compare_forms(be, f, w);
        }
        // each entry on its own, also when entry 0 is not a cell: [-1, c], [c, -1, c], entry 0 -1 over 4 steps, entry 0 n_kv with more
        // entries that are not cells, [INT_MIN, -1, 15 cells], [-1], 33 entries without a cell, 129 cells
        {
            fixture f = make_fixture(q8, 8, 500, 2304, rng);
            const int lens[] = { 2, 3, 50, 110, 17, 1, 33, 129 };
            for (int t = 0; t < f.n_tok; ++t) {
                set_list(f, t, lens[t], rng);
            }
            const auto at = [&](int t, int i) -> int32_t & { return f.rows[(size_t) t*f.n_pack + i]; };
            at(0, 0) = -1;
            at(1, 1) = -1;
            at(2, 0) = -1;
            at(3, 0) = f.n_kv;
            at(3, 16) = INT_MAX;
            at(3, 109) = -1;
            at(4, 0) = INT_MIN;
            at(4, 1) = -1;
            at(5, 0) = -1;
            for (int i = 0; i < 33; ++i) {
                at(6, i) = i % 2 == 0 ? -1 : f.n_kv;
            }
            char w[64];
            snprintf(w, sizeof(w), "%s h1 each entry on its own", lay);
            compare_forms(be, f, w);
        }
    }
}

// --------------------------------------------------------------------------------------------------------------------------------- fin
static void part_fin(ggml_backend_t be) {
    std::mt19937 rng(43);
    for (bool q8 : { true, false }) {
        const char * lay = q8 ? "Q8_0" : "F16";
        fixture f = make_fixture(q8, 8, 2400, 2304, rng);
        // t % 4 == 1: an empty list (n_t 0 or negative); token 6: n_t past n_pack (the list is cut to n_pack)
        const int lens[] = { 33, 0, 17, 129, 5, -7, 2304 + 50, 1 };
        for (int t = 0; t < f.n_tok; ++t) {
            set_list(f, t, std::max(lens[t], 0), rng);
            f.n_t[t] = lens[t];
        }
        dev d = upload(be, f);
        const result om = run(be, d, f, -1);
        check(om.why == nullptr, "%s fin: Om taken (%s)", lay, om.why ? om.why : "taken");
        for (int form = 0; form < N_FORM; ++form) {
            const result r = run(be, d, f, form);
            const bool taken = r.why == nullptr && om.why == nullptr;
            for (int t = 0; t < f.n_tok; ++t) {
                if (f.n_t[t] <= 0) {
                    const int nn = taken ? count_tok(r.out, t, [](uint32_t u) { return !is_nan_bits(u); }) : -1;
                    const int pl = taken ? count_tok(r.out, t, [](uint32_t u) { return u == 0xFFC00000u; }) : -1;
                    check(taken && nn == 0, "%s fin: %s token %d (n_t %d) NaN class in every value (%d are not; 0xFFC00000 in %d)", lay,
                        FORM_NAME[form], t, f.n_t[t], nn, pl);
                } else {
                    const int dd = taken ? diff_tok(r.out, om.out, t) : -1;
                    const int st = taken ? count_tok(r.out, t, [](uint32_t u) { return u == SENTINEL; }) : -1;
                    check(taken && dd == 0 && st == 0, "%s fin: %s token %d (n_t %d) == Om, no sentinel (%d differ, %d sentinel)", lay,
                        FORM_NAME[form], t, f.n_t[t], dd, st);
                }
            }
        }
        release(d);
    }
}

// --------------------------------------------------------------------------------------------------------------------------------- own
static void part_own(ggml_backend_t be) {
    std::mt19937 rng(47);
    for (bool q8 : { true, false }) {
        const char * lay = q8 ? "Q8_0" : "F16";
        fixture f = make_fixture(q8, 4, 800, 2304, rng);
        for (int t = 0; t < f.n_tok; ++t) {
            set_list(f, t, 37 + 41*t, rng);
        }
        const int t0 = 1;
        std::vector<char> mine(f.n_kv, 0);
        for (int i = 0; i < f.n_t[t0]; ++i) {
            mine[f.rows[(size_t) t0*f.n_pack + i]] = 1;
        }
        fixture p = f;
        for (int c = 0; c < p.n_kv; ++c) {
            if (!mine[c]) {
                poison_cell(p, c);
            }
        }
        for (int t = 0; t < p.n_tok; ++t) {
            if (t != t0) {
                std::fill(p.q.begin() + (size_t) t*N_HEAD*D, p.q.begin() + (size_t) (t + 1)*N_HEAD*D, NAN);
            }
        }
        fixture cv = f;
        {
            // one V value of an own row of t0 (its 10th entry, KV head 1, dim 77) changed, every other byte kept: Q8_0 its quant + 1
            // (- 1 at 127), F16 its half + 0.5
            uint8_t * row = cv.v.data() + (size_t) (cv.rows[(size_t) t0*cv.n_pack + 9] + 1)*cv.cell_bytes() + cv.row_bytes();
            if (cv.q8) {
                int8_t & qv = *(int8_t *) (row + 34*(77/32) + 2 + 77 % 32);
                qv = qv < 127 ? qv + 1 : qv - 1;
            } else {
                uint16_t hv;
                memcpy(&hv, row + 2*77, 2);
                hv = f2h(ggml_fp16_to_fp32(hv) + 0.5f);
                memcpy(row + 2*77, &hv, 2);
            }
        }
        fixture cq = f;
        cq.q[((size_t) t0*N_HEAD + 5)*D + 9] += 1.0f;
        for (int form = 0; form < N_FORM; ++form) {
            dev a = upload(be, f), b = upload(be, p), c = upload(be, cv), e = upload(be, cq);
            const result ra = run(be, a, f, form), rb = run(be, b, p, form), rc = run(be, c, cv, form), re = run(be, e, cq, form);
            const bool taken = ra.why == nullptr && rb.why == nullptr && rc.why == nullptr && re.why == nullptr;
            const int dp = taken ? diff_tok(ra.out, rb.out, t0) : -1;
            const int dv = taken ? diff_tok(ra.out, rc.out, t0) : -1;
            const int dq = taken ? diff_tok(ra.out, re.out, t0) : -1;
            check(taken && dp == 0, "%s own: %s token %d unchanged under NaN outside its list and in the other tokens' Q (%d differ)", lay,
                FORM_NAME[form], t0, dp);
            check(taken && dv > 0, "%s own: %s token %d changes with a V value of an own row (%d differ)", lay, FORM_NAME[form], t0, dv);
            check(taken && dq > 0, "%s own: %s token %d changes with its Q (%d differ)", lay, FORM_NAME[form], t0, dq);
            release(a);
            release(b);
            release(c);
            release(e);
        }
    }
}

// ------------------------------------------------------------------------------------------------------------------------------- stale
static void part_stale(ggml_backend_t be) {
    std::mt19937 rng(53);
    for (bool q8 : { true, false }) {
        const char * lay = q8 ? "Q8_0" : "F16";
        fixture f = make_fixture(q8, 4, 3000, 2304, rng);
        for (int t = 0; t < f.n_tok; ++t) {
            set_list(f, t, 2304, rng);
        }
        fixture g = f;
        const int lens[] = { 1, 17, 0, 33 };
        for (int t = 0; t < g.n_tok; ++t) {
            set_list(g, t, lens[t], rng);
        }
        for (int form = 0; form < N_FORM; ++form) {
            dev d = upload(be, f);
            if (!d.ok) {
                check(false, "%s stale: %s setup (allocation): the case is not run", lay, FORM_NAME[form]);
                release(d);
                continue;
            }
            const result r1 = run(be, d, f, form);
            // the short lists into the same tensors; the S buffer and out keep the values of the long run
            ggml_backend_tensor_set(d.rows, g.rows.data(), 0, ggml_nbytes(d.rows));
            ggml_backend_tensor_set(d.n_t, g.n_t.data(), 0, ggml_nbytes(d.n_t));
            const char * why = g_fy(be, form, g.scale, d.q, d.k, d.v, d.rows, d.n_t, d.sbuf, d.out, nullptr, 0, nullptr);
            const std::vector<uint32_t> o2 = read_out(be, d);
            const result om = run(be, d, g, -1);
            check(r1.why == nullptr && why == nullptr, "%s stale: %s long run (%s), short run (%s)", lay, FORM_NAME[form],
                r1.why ? r1.why : "taken", why ? why : "taken");
            check(om.why == nullptr, "%s stale: %s Om taken (%s)", lay, FORM_NAME[form], om.why ? om.why : "taken");
            const bool taken = why == nullptr && om.why == nullptr;
            for (int t = 0; t < g.n_tok; ++t) {
                if (g.n_t[t] == 0) {
                    const int nn = taken ? count_tok(o2, t, [](uint32_t u) { return !is_nan_bits(u); }) : -1;
                    check(taken && nn == 0, "%s stale: %s token %d (n_t 0) NaN class in every value (%d are not)", lay, FORM_NAME[form], t, nn);
                } else {
                    const int dd = taken ? diff_tok(o2, om.out, t) : -1;
                    check(taken && dd == 0, "%s stale: %s token %d (n_t %d) == Om (%d values differ)", lay, FORM_NAME[form], t, g.n_t[t], dd);
                }
            }
            release(d);
        }
    }
}

// ------------------------------------------------------------------------------------------------------------------------------- loads
static constexpr int32_t WIT_SENT = 0x7EED7EED; // the cell word of a record that no load wrote: no cell, not BADROW

// the cell whose K / V row key slot j of token t must load by the list rule of qwen4-qsa-tok-f.cuh, or -1 (no load): entry j when j < n
// and it is a cell; a padding slot of the last step (n <= j < 16 ceil(n / 16)): entry 0 when n > 0 and it is a cell; else nothing
static int rule_src(const fixture & f, int t, int j) {
    const int n = std::max(0, std::min(f.n_t[t], f.n_pack));
    const int32_t * r = f.rows.data() + (size_t) t*f.n_pack;
    const auto cell = [&](int32_t c) { return c >= 0 && c < f.n_kv; };
    if (j < n) {
        return cell(r[j]) ? r[j] : -1;
    }
    if (j < 16*((n + 15)/16)) {
        return cell(r[0]) ? r[0] : -1;
    }
    return -1;
}

// every form with the witness on one fixture: the identity words, the K and V records against rule_src, the values against Om and
// against the run without the witness
static void witness_forms(ggml_backend_t be, const fixture & f, const char * what) {
    const qwen4_qsa_tok_f_shape s = shape_of(f);
    const int64_t nw = qwen4_qsa_tok_fy_wit_words(s);
    dev d = upload(be, f);
    ggml_init_params ip = { ggml_tensor_overhead(), nullptr, true };
    ggml_context * wc = ggml_init(ip);
    ggml_tensor * wt = ggml_new_tensor_1d(wc, GGML_TYPE_I32, nw);
    ggml_backend_buffer_t wb = d.ok ? ggml_backend_alloc_ctx_tensors(wc, be) : nullptr;
    if (wb == nullptr) {
        check(false, "%s: allocation", what);
        ggml_free(wc);
        release(d);
        return;
    }
    const result om = run(be, d, f, -1);
    check(om.why == nullptr, "%s: Om taken (%s)", what, om.why ? om.why : "taken");
    // the words before a run: no identity, no load counted, every record unwritten
    std::vector<int32_t> w0(nw, 0);
    for (int t = 0; t < f.n_tok; ++t) {
        for (int h = 0; h < N_HKV; ++h) {
            for (int j = 0; j < f.n_pack; ++j) {
                for (int lh = 0; lh < 2; ++lh) {
                    w0[qwen4_qsa_tok_fy_wit_k(N_HKV, f.n_pack, t, h, j, lh)] = WIT_SENT;
                }
                for (int p = 0; p < QWEN4_QSA_TOK_FY_N_SLAB; ++p) {
                    w0[qwen4_qsa_tok_fy_wit_v(f.n_tok, N_HKV, f.n_pack, t, h, p, j)] = WIT_SENT;
                }
            }
        }
    }
    const int global[N_FORM] = { QWEN4_QSA_TOK_FORM_YP1, QWEN4_QSA_TOK_FORM_YB2, QWEN4_QSA_TOK_FORM_SW4 };
    for (int form = 0; form < N_FORM; ++form) {
        const char * fn = FORM_NAME[form];
        const result prod = run(be, d, f, form);
        std::vector<int32_t> w(nw, 0);
        prefill(d, 0xFF);
        ggml_backend_tensor_set(wt, w0.data(), 0, ggml_nbytes(wt));
        const char * why = g_fy(be, form, f.scale, d.q, d.k, d.v, d.rows, d.n_t, d.sbuf, d.out, wt, 0, nullptr);
        const std::vector<uint32_t> o = read_out(be, d);
        ggml_backend_tensor_get(wt, w.data(), 0, ggml_nbytes(wt));
        const bool ran = why == nullptr;
        const int32_t id_s = qwen4_qsa_tok_fy_wit_id(QWEN4_QSA_TOK_FY_WIT_S, f.q8), id_pv = qwen4_qsa_tok_fy_wit_id(global[form], f.q8);
        check(ran && w[0] == id_s && w[1] == id_pv, "%s: %s kernels that ran (%s; S 0x%X PV 0x%X, want 0x%X 0x%X)", what, fn, why ? why : "taken",
            (unsigned) w[0], (unsigned) w[1], (unsigned) id_s, (unsigned) id_pv);
        // K: both half-waves load the 4 parts of the row of the cell; V: each slab loads it once
        int kdiff = 0, kwant = 0, kseen = 0, vdiff = 0, vwant = 0, vseen = 0;
        for (int t = 0; t < f.n_tok; ++t) {
            for (int j = 0; j < f.n_pack; ++j) {
                const int c = rule_src(f, t, j);
                for (int h = 0; h < N_HKV; ++h) {
                    for (int lh = 0; lh < 2; ++lh) {
                        const int64_t i = qwen4_qsa_tok_fy_wit_k(N_HKV, f.n_pack, t, h, j, lh);
                        kwant += c >= 0;
                        kseen += w[i] != WIT_SENT || w[i + 1] != 0;
                        kdiff += w[i] != (c >= 0 ? c : WIT_SENT) || w[i + 1] != (c >= 0 ? 0xF : 0);
                    }
                    for (int p = 0; p < QWEN4_QSA_TOK_FY_N_SLAB; ++p) {
                        const int64_t i = qwen4_qsa_tok_fy_wit_v(f.n_tok, N_HKV, f.n_pack, t, h, p, j);
                        vwant += c >= 0;
                        vseen += w[i] != WIT_SENT || w[i + 1] != 0;
                        vdiff += w[i] != (c >= 0 ? c : WIT_SENT) || w[i + 1] != (c >= 0 ? 1 : 0);
                    }
                }
            }
        }
        check(ran && kwant > 0 && kdiff == 0 && w[2] == 0, "%s: %s K rows loaded == the list rule (%d of %d records differ; %d loaded, want %d; %d past n_pack)",
            what, fn, kdiff, f.n_tok*N_HKV*f.n_pack*2, kseen, kwant, w[2]);
        check(ran && vwant > 0 && vdiff == 0 && w[3] == 0, "%s: %s V rows loaded == the list rule (%d of %d records differ; %d loaded, want %d; %d past n_pack)",
            what, fn, vdiff, f.n_tok*N_HKV*f.n_pack*QWEN4_QSA_TOK_FY_N_SLAB, vseen, vwant, w[3]);
        // the values: tokens with n_t <= 0 the NaN class in the witness run and in Om, the others the bits of Om; and the bits of the run
        // without the witness
        const auto not_nan = [](uint32_t u) { return !is_nan_bits(u); };
        int dom = ran && om.why == nullptr ? 0 : -1;
        for (int t = 0; t < f.n_tok && dom >= 0; ++t) {
            dom += f.n_t[t] <= 0 ? count_tok(o, t, not_nan) + count_tok(om.out, t, not_nan) : diff_tok(o, om.out, t);
        }
        const int sent = ran ? (int) std::count(o.begin(), o.end(), SENTINEL) : -1;
        check(dom == 0 && sent == 0, "%s: %s witness run == Om (%d values differ, %d sentinel)", what, fn, dom, sent);
        const int dp = ran && prod.why == nullptr ? diff_all(o, prod.out) : -1;
        check(dp == 0, "%s: %s witness run == the run without it (%s; %d values differ)", what, fn, prod.why ? prod.why : "taken", dp);
    }
    ggml_backend_buffer_free(wb);
    ggml_free(wc);
    release(d);
}

static void part_loads(ggml_backend_t be) {
    std::mt19937 rng(59);
    for (bool q8 : { true, false }) {
        const char * lay = q8 ? "Q8_0" : "F16";
        // valid lists: every entry a cell; n_t 1 .. 2304, empty (0, -3) and past n_pack
        {
            fixture f = make_fixture(q8, 11, 3000, 2304, rng);
            const int lens[] = { 1, 15, 16, 17, 33, 64, 129, 2304, 0, -3, 2304 + 9 };
            for (int t = 0; t < f.n_tok; ++t) {
                set_list(f, t, std::max(lens[t], 0), rng);
                f.n_t[t] = lens[t];
            }
            char w[64];
            snprintf(w, sizeof(w), "%s loads valid", lay);
            witness_forms(be, f, w);
        }
        // entries that are not cells: the lists of h1 "each entry on its own" and one with entry 0 a cell and three entries that are not
        {
            fixture f = make_fixture(q8, 9, 500, 2304, rng);
            const int lens[] = { 2, 3, 50, 110, 17, 1, 33, 129, 40 };
            for (int t = 0; t < f.n_tok; ++t) {
                set_list(f, t, lens[t], rng);
            }
            const auto at = [&](int t, int i) -> int32_t & { return f.rows[(size_t) t*f.n_pack + i]; };
            at(0, 0) = -1;
            at(1, 1) = -1;
            at(2, 0) = -1;
            at(3, 0) = f.n_kv;
            at(3, 16) = INT_MAX;
            at(3, 109) = -1;
            at(4, 0) = INT_MIN;
            at(4, 1) = -1;
            at(5, 0) = -1;
            for (int i = 0; i < 33; ++i) {
                at(6, i) = i % 2 == 0 ? -1 : f.n_kv;
            }
            at(8, 3) = -1;
            at(8, 16) = f.n_kv + 1000;
            at(8, 39) = INT_MAX;
            char w[64];
            snprintf(w, sizeof(w), "%s loads faults", lay);
            witness_forms(be, f, w);
        }
    }
}

int main(int argc, char ** argv) {
    setvbuf(stdout, nullptr, _IOLBF, 0);
    // BACKEND_DIR must be an absolute path (checked as text before any backend is loaded from it): an empty or option-like argument is refused
    if (argc < 2 || argv[1][0] != '/') {
        fprintf(stderr, "usage: hip-qsa-tok-fy ABS_BACKEND_DIR [--part guards|forms|steps|h1|fin|own|stale|loads]\n");
        return 2;
    }
    // each part runs a fixed number of checks; another count is a failure (a check that did not run, or one that ran twice)
    struct part_t {
        std::string name;
        void (*fn)(ggml_backend_t);
        int n_checks;
    };
    const std::vector<part_t> parts = {
        { "guards", part_guards, 65 }, { "forms", part_forms, 288 }, { "steps", part_steps, 156 }, { "h1", part_h1, 72 },
        { "fin", part_fin, 50 }, { "own", part_own, 18 }, { "stale", part_stale, 36 }, { "loads", part_loads, 64 },
    };
    std::string part;
    for (int i = 2; i < argc; ++i) {
        if (strcmp(argv[i], "--part") == 0 && i + 1 < argc && part.empty()) {
            part = argv[++i];
            if (std::none_of(parts.begin(), parts.end(), [&](const part_t & p) { return p.name == part; })) {
                fprintf(stderr, "unknown part %s\n", part.c_str());
                return 2;
            }
        } else {
            fprintf(stderr, "unknown or repeated argument %s\n", argv[i]);
            return 2;
        }
    }
    ggml_backend_load_all_from_path(argv[1]);
    ggml_backend_dev_t dev_gpu = nullptr;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t d = ggml_backend_dev_get(i);
        const auto type = ggml_backend_dev_type(d);
        if (type == GGML_BACKEND_DEVICE_TYPE_GPU || type == GGML_BACKEND_DEVICE_TYPE_IGPU) {
            dev_gpu = d;
            break;
        }
    }
    if (!dev_gpu) {
        printf("FAIL: no GPU device\n");
        return 1;
    }
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev_gpu);
    g_fy   = (qsa_tok_fy_fn) ggml_backend_reg_get_proc_address(reg, "ggml_backend_qwen4_qsa_tok_fy_v2");
    g_attn = (qsa_tok_attn_fn) ggml_backend_reg_get_proc_address(reg, "ggml_backend_qwen4_qsa_tok_attn");
    if (!g_fy || !g_attn) {
        printf("FAIL: the backend of %s has no ggml_backend_qwen4_qsa_tok_fy_v2 or ggml_backend_qwen4_qsa_tok_attn\n", ggml_backend_dev_name(dev_gpu));
        return 1;
    }
    ggml_backend_t be = ggml_backend_dev_init(dev_gpu, nullptr);
    if (!be) {
        printf("FAIL: cannot open %s\n", ggml_backend_dev_name(dev_gpu));
        return 1;
    }
    printf("device %s\n", ggml_backend_dev_description(dev_gpu));
    // the premise: the device of this backend is gfx1103 with wave size 32 (hipGetDeviceProperties through the backend), else INVALID
    {
        const device_arch_fn arch_of = (device_arch_fn) ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(dev_gpu), "ggml_backend_device_arch");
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
    for (const part_t & p : parts) {
        if (part.empty() || part == p.name) {
            const int p0 = g_pass, f0 = g_fail;
            p.fn(be);
            const int n = g_pass - p0 + g_fail - f0;
            printf("part %s: %d passed, %d failed\n", p.name.c_str(), g_pass - p0, g_fail - f0);
            check(n == p.n_checks, "part %s ran %d checks, want %d", p.name.c_str(), n, p.n_checks);
        }
    }
    ggml_backend_free(be);
    const bool ok = g_fail == 0 && g_pass > 0;
    printf("hip-qsa-tok-fy: %s (%d passed, %d failed)\n", ok ? "OK" : "FAIL", g_pass, g_fail);
    return ok ? 0 : 1;
}
