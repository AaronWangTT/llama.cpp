// Standalone GPU scan (v3) of the thresholds of ggml_qwen4_qsa_tok_choose (ggml-qwen4-qsa.h), the form choice of the per-token
// attention qwen4.qsa_tok: T_W (w2qBm below, pwBm from), the list capacity from which one token takes Yb2 over Yp1, the gf4n band
// (from 5 tokens, windows up to 4102 cells) and the forms of 2 to 16 tokens. Every form of F gives the bits of the oracle Om, so the
// choice is speed only: for each shape the program first runs Om and every form of the shape once and compares the bits (a form that is
// not == Om, or that refuses a shape its contract takes, FAILs and is not timed), then times the forms with the hooks of the HIP backend
// (ggml_backend_qwen4_qsa_tok_attn / _fy_v2 / _body / _gf4n: n_rep calls between two events): 8 rounds of N_REP calls, the forms of a
// shape back to back in an order rotated per round, after one warm-up call each. The program decides nothing: a judge reads the SCAN
// lines (the 8 rounds) and applies the rules locked with it.
// Inputs as the graph gives them to the chooser and the forms (qwen4exp_tok_probe): Qwen4-35B-A3B attention (head size 256, 16 / 2
// heads, Q8_0 K / V [256, 2, n_kv], random blocks), Q random in [-1, 1], scale 1/16, kpool 4, n_top = min(np, 512) of the padded pool
// table np (llama_kpool_pad: a multiple of 64), n_tail 3, the list stride n_pack = round16(4 n_top + 3) - the stride the chooser
// gives, not the list length. Own lists in rising cell order as the builders and the dz list give them: L / 4 pools of 4 consecutive
// cells at random pool slots of the window, L % 4 tail cells at its end. Keys: tw / small "T=<T> np=<np> L=<L>" (np 1088: a table
// past 512 pools, the window past the gf4n cap), yb "T=1 np=<np> L=<L>" (the chooser keys on np; L the two edges of the own lists of a
// table that pads to np, and 2051 past 512 pools), gf "T=<T> kv=<n_kv> L=d0" (the d0 band: one sequence, the table of its n_kv cells,
// token t at position p = n_kv - T + t, its list every cell up to p, past 2051 cells 512 pools and the live tail of p, (p + 1) % 4
// cells).
// Lines: "EQ <part> <key> <form>: PASS" | "FAIL <part> <key> <form>: <why>" (a form != Om, refused where taken, a time not finite > 0) |
// "INVALID <part> <key>: <why>" (no evidence: allocation, Om refused) | "SCAN <part> <key> <form> median_us <m> rounds <r1> .. <r8>" |
// "REFUSED <part> <key> <form>: <why>" (a form outside its contract, information only: not timed, not a FAIL). The last line has the
// totals. rc 0: every check passed; 1: a FAIL; 2: an INVALID and no FAIL, or a usage / setup error. Before any part: the device premise
// (hip-fixture-verdict.h): gfx1103 with wave size 32, else INVALID (rc 2) and nothing runs.
//   hip-qsa-tok-scan ABS_BACKEND_DIR --part tw|yb|small|gf   (exactly one part)
//   hip-qsa-tok-scan --grid         every (part, key, forms, must-take forms) of the scan, no device; the counts locked below
//   hip-qsa-tok-scan --self-check   host only: the grid (counts, unique keys, the chooser's form among the must-take ones), the list
//                                   makers (rising, distinct, in the window, the lengths), the strides, the median
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-qwen4-qsa.h"
#include "hip-fixture-verdict.h"
#include "ggml-cuda/qwen4-qsa-tok-fy-limits.h"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include <dlfcn.h>

typedef const char * (*device_arch_fn)(ggml_backend_t, char * arch, size_t n, int * warp_size);
// form QWEN4_QSA_TOK_FORM_OM or _SM (global ids of F)
typedef const char * (*attn_fn)(ggml_backend_t, int form, float scale, const ggml_tensor * q, const ggml_tensor * k, const ggml_tensor * v,
        const ggml_tensor * rows, const ggml_tensor * n_t, ggml_tensor * out, int n_rep, float * ms);
// Y form QWEN4_QSA_TOK_FY_* (local ids)
typedef const char * (*fy_fn)(ggml_backend_t, int form, float scale, const ggml_tensor * q, const ggml_tensor * k, const ggml_tensor * v,
        const ggml_tensor * rows, const ggml_tensor * n_t, ggml_tensor * sbuf, ggml_tensor * out, ggml_tensor * wit, int n_rep, float * ms);
// body form 0 = w2qBm, 1 = pwBm (local ids)
typedef const char * (*body_fn)(ggml_backend_t, int form, const ggml_tensor * q, const ggml_tensor * k, const ggml_tensor * v,
        const ggml_tensor * rows, const ggml_tensor * n_t, ggml_tensor * out, float scale, int n_rep, float * ms);
typedef const char * (*gf4n_fn)(ggml_backend_t, const ggml_tensor * q, const ggml_tensor * k, const ggml_tensor * v, const ggml_tensor * rows,
        const ggml_tensor * n_t, ggml_tensor * out, float scale, int n_rep, float * ms);

// the grid sizes, locked with the parts below (--self-check compares)
static constexpr int GRID_TW = 39, GRID_YB = 21, GRID_SMALL = 30, GRID_GF = 70;

static constexpr int D = 256, NH = 16, NKV = 2;
static constexpr int64_t ROWB = 272, CELLB = NKV * ROWB; // Q8_0: 8 blocks of 34 bytes per head
static constexpr float SCALE = 0.0625f;
static constexpr int ROUNDS = 8, N_REP = 20;
static constexpr int KPOOL = 4, N_TOP_MAX = 512, N_TAIL = 3;
static constexpr int L_MAX = KPOOL * N_TOP_MAX + N_TAIL; // 2051
static constexpr int NP_DEEP = 1088;                       // a padded table past 512 pools (n_top 512)
static constexpr int KV_DEEP = 65536;                      // a window past the gf4n cap

// llama_kpool_pad, and the stride the chooser gives for a padded table of np pools
static int kpool_pad(int n_pool) { return std::max(64, (n_pool + 1 + 63) / 64 * 64); }
static int stride_of(int np) { return (KPOOL * std::min(np, N_TOP_MAX) + N_TAIL + 15) / 16 * 16; }

enum form_id { F_OM, F_SM, F_YP1, F_YB2, F_SW4, F_W2, F_PW, F_GF };
static const char * form_name(form_id f) {
    static const char * n[] = { "Om", "Sm", "Yp1", "Yb2", "SW4", "w2qBm", "pwBm", "gf4n" };
    return n[f];
}

struct shape {
    std::string part, key;
    int n_tok = 0, n_kv = 0, len = 0;   // len: list cells of every token; 0: the d0 lists of the gf part
    int np = 0, n_pack = 0;             // the padded pool table and the list stride the chooser gives for it
    std::vector<form_id> forms;         // timed against each other
    std::vector<form_id> must_take;     // forms whose contract takes the shape: a refusal FAILs
};

// ---------------------------------------------------------------- the grid

// the chooser's form outside the gf4n band (Q8_0): 1 Yp1 / Yb2 (yb), 2 Yp1, 3 Sm, 4 SW4, 5..16 Sm, 17.. w2qBm / pwBm (tw)
static form_id chooser_small(int T) { return T == 2 ? F_YP1 : T == 4 ? F_SW4 : F_SM; }

static std::vector<shape> grid(const std::string & part) {
    std::vector<shape> g;
    const auto add = [&](const std::string & p, const std::string & key, int T, int kv, int np, int len, std::vector<form_id> forms,
                         std::vector<form_id> must) {
        shape s;
        s.part = p;
        s.key = key;
        s.n_tok = T;
        s.n_kv = kv;
        s.np = np;
        s.n_pack = stride_of(np);
        s.len = len;
        s.forms = std::move(forms);
        s.must_take = std::move(must);
        g.push_back(s);
    };
    const auto key_np = [](int T, int np, int L) { return "T=" + std::to_string(T) + " np=" + std::to_string(np) + " L=" + std::to_string(L); };
    if (part.empty() || part == "tw") {
        // T_W: w2qBm vs pwBm from 17 tokens past the gf4n cap (deep table: n_pack 2064); own lists of 64, 256 and 512 pools; the selector
        // expects T_W in 24..47, the grid holds edges past it on both sides
        for (int T : { 17, 20, 24, 28, 32, 36, 40, 44, 48, 56, 64, 128, 256 }) {
            for (int len : { 4 * 64 + N_TAIL, 4 * 256 + N_TAIL, L_MAX }) {
                add("tw", key_np(T, NP_DEEP, len), T, KV_DEEP, NP_DEEP, len, { F_W2, F_PW }, { F_W2, F_PW });
            }
        }
    }
    if (part.empty() || part == "yb") {
        // one token: the chooser keys on np (kpool*min(np, n_top) + n_tail >= 384 -> Yb2: np 64 Yp1, from np 128 Yb2); per padded table
        // the two edges of the own list of one sequence (llama_kpool_pad(n) = np for n in [np - 64, np - 1] real pools; 1 .. 63 for np
        // 64), and the deep table (np 1088: 512 picked pools at most)
        for (int np : { 64, 128, 192, 256, 320, 384, 448, 512 }) {
            const int lo = std::max(1, np - 64), hi = np - 1;
            for (int pools : { lo, hi }) {
                const int len = 4 * pools + N_TAIL;
                add("yb", key_np(1, np, len), 1, 8192, np, len, { F_YP1, F_YB2 }, { F_YP1, F_YB2 });
            }
        }
        for (int len : { 4 * 64 + N_TAIL, 4 * 256 + N_TAIL, 4 * 448 + N_TAIL, 4 * 512, L_MAX }) {
            add("yb", key_np(1, NP_DEEP, len), 1, KV_DEEP, NP_DEEP, len, { F_YP1, F_YB2 }, { F_YP1, F_YB2 });
        }
    }
    if (part.empty() || part == "small") {
        // 2 to 16 tokens past the gf4n cap: the chooser's form (2 Yp1, 3 Sm, 4 SW4, 5..16 Sm) against Sm, Yp1, Yb2, SW4
        for (int T : { 2, 3, 4, 5, 6, 8, 9, 12, 15, 16 }) {
            for (int len : { 4 * 64 + N_TAIL, 4 * 256 + N_TAIL, L_MAX }) {
                std::vector<form_id> must = { F_SM, F_YP1 };
                if (chooser_small(T) == F_SW4) must.push_back(F_SW4);
                add("small", key_np(T, NP_DEEP, len), T, KV_DEEP, NP_DEEP, len, { F_SM, F_YP1, F_YB2, F_SW4 }, must);
            }
        }
    }
    if (part.empty() || part == "gf") {
        // d0 band: gf4n vs the ACTUAL fallback, the form the chooser takes for the call without gf4n (2 Yp1, 3 Sm, 4 SW4, 5..16 Sm,
        // 17..T_W-1 w2qBm, from T_W pwBm with today's T_W)
        for (int T : { 2, 3, 4, 5, 6, 8, 12, 16, 17, 24, 32, 64, 128, 256 }) {
            std::vector<form_id> alt = { T <= 16 ? chooser_small(T) : T < ggml_qwen4_qsa_tok_t_w ? F_W2 : F_PW };
            std::vector<form_id> forms = alt;
            forms.insert(forms.begin(), F_GF);
            // below 5 tokens gf4n is outside the chooser's band: a refusal there is information, not a FAIL
            const std::vector<form_id> must = T < 5 ? alt : forms;
            for (int kv : { 256, 1024, 2048, 3072, 4102 }) {
                if (kv < T) {
                    continue;
                }
                add("gf", "T=" + std::to_string(T) + " kv=" + std::to_string(kv) + " L=d0", T, kv, kpool_pad((kv + KPOOL - 1) / KPOOL), 0, forms, must);
            }
        }
    }
    return g;
}

// ---------------------------------------------------------------- inputs

static uint16_t f2h(float x) { return ggml_fp32_to_fp16(x); }
static uint32_t fbits(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }

static std::vector<uint8_t> make_kv(int n_kv, std::mt19937 & rng) {
    std::vector<uint8_t> b((size_t) n_kv * CELLB);
    std::uniform_real_distribution<float> u(-1.0f, 1.0f);
    std::uniform_int_distribution<int> qi(-127, 127);
    for (size_t blk = 0; blk < b.size() / 34; ++blk) {
        const uint16_t dh = f2h(1.0f / 127.0f * (0.75f + 0.25f * u(rng)));
        memcpy(&b[blk * 34], &dh, 2);
        for (int i = 0; i < 32; ++i) {
            b[blk * 34 + 2 + i] = (uint8_t) (int8_t) qi(rng);
        }
    }
    return b;
}

// a list of len cells of a window of n_kv cells (len <= n_kv): len / 4 pools of 4 consecutive cells at distinct random pool slots below
// the tail, then len % 4 tail cells at the end of the window, rising
static std::vector<int32_t> make_list(int len, int n_kv, std::mt19937 & rng) {
    std::vector<int32_t> l;
    const int n_tail = len % 4, n_pick = len / 4;
    const int n_slots = (n_kv - n_tail) / 4;
    std::vector<int32_t> slots(n_slots);
    for (int i = 0; i < n_slots; ++i) slots[i] = i;
    std::shuffle(slots.begin(), slots.end(), rng);
    slots.resize(std::min(n_pick, n_slots));
    std::sort(slots.begin(), slots.end());
    for (int s : slots) {
        for (int j = 0; j < 4; ++j) l.push_back(4 * s + j);
    }
    for (int j = n_tail; j > 0; --j) l.push_back(n_kv - j);
    return l;
}

// the length of the d0 list of a token at position p: every cell 0..p up to L_MAX cells, past them 512 picked pools and the live tail of
// the position ((p + 1) % 4 cells, the last one p) - the tail follows the position, not always 3 cells
static int d0_len(int p) {
    return p + 1 <= L_MAX ? p + 1 : KPOOL * N_TOP_MAX + (p + 1) % KPOOL;
}

// the d0 list of a token at position p (d0_len cells)
static std::vector<int32_t> make_d0_list(int p, std::mt19937 & rng) {
    if (p + 1 <= L_MAX) {
        std::vector<int32_t> l(p + 1);
        for (int i = 0; i <= p; ++i) l[i] = i;
        return l;
    }
    return make_list(d0_len(p), p + 1, rng);
}

struct inputs {
    int n_tok = 0, n_kv = 0, n_pack = 0;
    std::vector<float> q;
    std::vector<uint8_t> k, v;
    std::vector<int32_t> rows, n_t;
};

static inputs make_inputs(const shape & s, uint32_t seed) {
    std::mt19937 rng(seed);
    inputs in;
    in.n_tok = s.n_tok;
    in.n_kv = s.n_kv;
    std::vector<std::vector<int32_t>> lists(s.n_tok);
    int longest = 0;
    for (int t = 0; t < s.n_tok; ++t) {
        lists[t] = s.len > 0 ? make_list(s.len, s.n_kv, rng) : make_d0_list(s.n_kv - s.n_tok + t, rng);
        longest = std::max(longest, (int) lists[t].size());
    }
    in.n_pack = std::max(s.n_pack, (longest + 15) / 16 * 16); // the chooser's stride (a longer list would be a grid error: self-check)
    in.rows.assign((size_t) s.n_tok * in.n_pack, -1);
    in.n_t.assign(s.n_tok, 0);
    for (int t = 0; t < s.n_tok; ++t) {
        std::copy(lists[t].begin(), lists[t].end(), in.rows.begin() + (size_t) t * in.n_pack);
        in.n_t[t] = (int32_t) lists[t].size();
    }
    in.q.resize((size_t) s.n_tok * NH * D);
    std::uniform_real_distribution<float> u(-1.0f, 1.0f);
    for (float & x : in.q) x = u(rng);
    // K and V of a window size are made once (the same random blocks for every shape of that size)
    static std::map<int, std::pair<std::vector<uint8_t>, std::vector<uint8_t>>> kv_of;
    auto it = kv_of.find(s.n_kv);
    if (it == kv_of.end()) {
        std::mt19937 rk(1000003u + (uint32_t) s.n_kv);
        std::vector<uint8_t> k = make_kv(s.n_kv, rk);
        std::vector<uint8_t> v = make_kv(s.n_kv, rk);
        it = kv_of.emplace(s.n_kv, std::make_pair(std::move(k), std::move(v))).first;
    }
    in.k = it->second.first;
    in.v = it->second.second;
    return in;
}

static float median(std::vector<float> v) {
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    return n == 0 ? NAN : n % 2 ? v[n / 2] : 0.5f * (v[n / 2 - 1] + v[n / 2]);
}

// ---------------------------------------------------------------- device

static attn_fn g_attn = nullptr;
static fy_fn   g_fy   = nullptr;
static body_fn g_body = nullptr;
static gf4n_fn g_gf4n = nullptr;
static ggml_backend_t g_be = nullptr;
static int g_pass = 0, g_fail = 0, g_invalid = 0;

struct dev_inputs {
    ggml_context * ctx = nullptr;
    ggml_backend_buffer_t buf = nullptr;
    ggml_tensor * q = nullptr, * k = nullptr, * v = nullptr, * rows = nullptr, * nt = nullptr, * out = nullptr, * sbuf = nullptr;
    ~dev_inputs() {
        if (buf) ggml_backend_buffer_free(buf);
        if (ctx) ggml_free(ctx);
    }
};

static bool upload(const inputs & in, dev_inputs & d, std::string & why) {
    ggml_init_params ip = { ggml_tensor_overhead() * 16, nullptr, true };
    d.ctx = ggml_init(ip);
    d.q    = ggml_new_tensor_3d(d.ctx, GGML_TYPE_F32, D, NH, in.n_tok);
    d.k    = ggml_new_tensor_3d(d.ctx, GGML_TYPE_Q8_0, D, NKV, in.n_kv);
    d.v    = ggml_new_tensor_3d(d.ctx, GGML_TYPE_Q8_0, D, NKV, in.n_kv);
    d.rows = ggml_new_tensor_2d(d.ctx, GGML_TYPE_I32, in.n_pack, in.n_tok);
    d.nt   = ggml_new_tensor_1d(d.ctx, GGML_TYPE_I32, in.n_tok);
    d.out  = ggml_new_tensor_3d(d.ctx, GGML_TYPE_F32, D, NH, in.n_tok);
    // the S buffer of the Y forms: the largest of the three for the shape (a form that refuses the shape has -1)
    int64_t sb = 1;
    const qwen4_qsa_tok_f_shape fs = { in.n_tok, NH, NKV, D, true, ROWB, CELLB, in.n_kv, in.n_pack };
    for (int f : { QWEN4_QSA_TOK_FY_YP1, QWEN4_QSA_TOK_FY_YB2, QWEN4_QSA_TOK_FY_SW4 }) {
        sb = std::max(sb, qwen4_qsa_tok_fy_sbuf_floats(fs, f));
    }
    d.sbuf = ggml_new_tensor_1d(d.ctx, GGML_TYPE_F32, sb);
    d.buf = ggml_backend_alloc_ctx_tensors(d.ctx, g_be);
    if (!d.buf) {
        why = "allocation failed";
        return false;
    }
    if (d.k->nb[1] != (size_t) ROWB || d.k->nb[2] != (size_t) CELLB || ggml_nbytes(d.k) != in.k.size()) {
        why = "the device K / V layout is not the host one";
        return false;
    }
    ggml_backend_tensor_set(d.q, in.q.data(), 0, ggml_nbytes(d.q));
    ggml_backend_tensor_set(d.k, in.k.data(), 0, in.k.size());
    ggml_backend_tensor_set(d.v, in.v.data(), 0, in.v.size());
    ggml_backend_tensor_set(d.rows, in.rows.data(), 0, ggml_nbytes(d.rows));
    ggml_backend_tensor_set(d.nt, in.n_t.data(), 0, ggml_nbytes(d.nt));
    return true;
}

// one call of form f (n_rep 0: once, no time; else n_rep calls and their time per call in ms)
static const char * call(form_id f, dev_inputs & d, int n_rep, float * ms) {
    switch (f) {
        case F_OM:  return g_attn(g_be, QWEN4_QSA_TOK_FORM_OM, SCALE, d.q, d.k, d.v, d.rows, d.nt, d.out, n_rep, ms);
        case F_SM:  return g_attn(g_be, QWEN4_QSA_TOK_FORM_SM, SCALE, d.q, d.k, d.v, d.rows, d.nt, d.out, n_rep, ms);
        case F_YP1: return g_fy(g_be, QWEN4_QSA_TOK_FY_YP1, SCALE, d.q, d.k, d.v, d.rows, d.nt, d.sbuf, d.out, nullptr, n_rep, ms);
        case F_YB2: return g_fy(g_be, QWEN4_QSA_TOK_FY_YB2, SCALE, d.q, d.k, d.v, d.rows, d.nt, d.sbuf, d.out, nullptr, n_rep, ms);
        case F_SW4: return g_fy(g_be, QWEN4_QSA_TOK_FY_SW4, SCALE, d.q, d.k, d.v, d.rows, d.nt, d.sbuf, d.out, nullptr, n_rep, ms);
        case F_W2:  return g_body(g_be, 0, d.q, d.k, d.v, d.rows, d.nt, d.out, SCALE, n_rep, ms);
        case F_PW:  return g_body(g_be, 1, d.q, d.k, d.v, d.rows, d.nt, d.out, SCALE, n_rep, ms);
        case F_GF:  return g_gf4n(g_be, d.q, d.k, d.v, d.rows, d.nt, d.out, SCALE, n_rep, ms);
    }
    return "unknown form";
}

static std::vector<float> read_out(dev_inputs & d) {
    std::vector<float> o((size_t) ggml_nelements(d.out));
    ggml_backend_synchronize(g_be);
    ggml_backend_tensor_get(d.out, o.data(), 0, ggml_nbytes(d.out));
    return o;
}

static void fill_out(dev_inputs & d, float x) {
    std::vector<float> o((size_t) ggml_nelements(d.out), x);
    ggml_backend_tensor_set(d.out, o.data(), 0, ggml_nbytes(d.out));
}

static void run_shape(const shape & s, uint32_t seed) {
    const inputs in = make_inputs(s, seed);
    dev_inputs d;
    std::string why;
    if (!upload(in, d, why)) {
        printf("INVALID %s %s: %s\n", s.part.c_str(), s.key.c_str(), why.c_str());
        g_invalid++;
        return;
    }
    // the reference: Om over a sentinel
    fill_out(d, 1000.5f);
    const char * w = call(F_OM, d, 0, nullptr);
    if (w) {
        printf("INVALID %s %s: Om refused: %s\n", s.part.c_str(), s.key.c_str(), w);
        g_invalid++;
        return;
    }
    const std::vector<float> ref = read_out(d);
    // every form once: == Om in bits, over a sentinel of its own
    std::vector<form_id> timed;
    for (size_t i = 0; i < s.forms.size(); ++i) {
        const form_id f = s.forms[i];
        fill_out(d, 2000.5f + (float) i);
        w = call(f, d, 0, nullptr);
        const bool must = std::find(s.must_take.begin(), s.must_take.end(), f) != s.must_take.end();
        if (w) {
            if (must) {
                printf("FAIL %s %s %s: refused a shape its contract takes: %s\n", s.part.c_str(), s.key.c_str(), form_name(f), w);
                g_fail++;
            } else {
                printf("REFUSED %s %s %s: %s\n", s.part.c_str(), s.key.c_str(), form_name(f), w);
            }
            continue;
        }
        const std::vector<float> o = read_out(d);
        size_t n_diff = 0, first = 0;
        for (size_t j = 0; j < o.size(); ++j) {
            if (fbits(o[j]) != fbits(ref[j])) {
                if (n_diff++ == 0) first = j;
            }
        }
        if (n_diff > 0 || o.empty()) {
            printf("FAIL %s %s %s: != Om in %zu of %zu values, first at %zu\n", s.part.c_str(), s.key.c_str(), form_name(f), n_diff, o.size(), first);
            g_fail++;
            continue;
        }
        printf("EQ %s %s %s: PASS\n", s.part.c_str(), s.key.c_str(), form_name(f));
        g_pass++;
        timed.push_back(f);
    }
    if (timed.empty()) {
        return;
    }
    // warm-up, then the rounds: the forms back to back, the order rotated by one per round
    for (form_id f : timed) {
        float m = 0.0f;
        call(f, d, 2, &m);
    }
    std::vector<std::vector<float>> ms(timed.size());
    bool bad = false;
    for (int r = 0; r < ROUNDS && !bad; ++r) {
        for (size_t i = 0; i < timed.size(); ++i) {
            const size_t j = (i + r) % timed.size();
            float m = 0.0f;
            w = call(timed[j], d, N_REP, &m);
            if (w || !std::isfinite(m) || !(m > 0.0f)) {
                printf("FAIL %s %s %s: round %d: %s\n", s.part.c_str(), s.key.c_str(), form_name(timed[j]), r, w ? w : "a time that is not finite > 0");
                g_fail++;
                bad = true;
                break;
            }
            ms[j].push_back(m * 1000.0f);
        }
    }
    if (bad) {
        return;
    }
    for (size_t j = 0; j < timed.size(); ++j) {
        printf("SCAN %s %s %s median_us %.3f rounds", s.part.c_str(), s.key.c_str(), form_name(timed[j]), median(ms[j]));
        for (float m : ms[j]) printf(" %.3f", m);
        printf("\n");
    }
}

// ---------------------------------------------------------------- host checks

static int self_check() {
    int pass = 0, fail = 0;
    const auto chk = [&](bool ok, const std::string & what) {
        (ok ? pass : fail)++;
        printf("%s self %s\n", ok ? "PASS" : "FAIL", what.c_str());
    };
    // the grid: the locked counts, unique keys per part, every shape with a form, must-take forms among the forms
    const std::pair<const char *, int> counts[] = { { "tw", GRID_TW }, { "yb", GRID_YB }, { "small", GRID_SMALL }, { "gf", GRID_GF } };
    for (const auto & [p, n] : counts) {
        const std::vector<shape> g = grid(p);
        std::vector<std::string> keys;
        bool ok = (int) g.size() == n;
        for (const shape & s : g) {
            keys.push_back(s.key);
            ok = ok && !s.forms.empty() && s.n_tok >= 1 && s.n_kv >= s.n_tok && (s.len == 0 || s.len <= s.n_kv);
            for (form_id f : s.must_take) ok = ok && std::find(s.forms.begin(), s.forms.end(), f) != s.forms.end();
        }
        for (const shape & s : g) {
            // the chooser's form outside the gf4n band is must-take; the stride is the chooser's; every list fits it
            if (s.part == "small" || (s.part == "gf" && s.n_tok <= 16)) {
                ok = ok && std::find(s.must_take.begin(), s.must_take.end(), chooser_small(s.n_tok)) != s.must_take.end();
            }
            ok = ok && s.n_pack == stride_of(s.np) && (s.len == 0 ? std::min(s.n_kv, L_MAX) : s.len) <= s.n_pack;
        }
        std::sort(keys.begin(), keys.end());
        ok = ok && std::adjacent_find(keys.begin(), keys.end()) == keys.end();
        chk(ok, std::string("grid ") + p + ": " + std::to_string(g.size()) + " shapes (locked " + std::to_string(n) + "), unique keys");
    }
    // the list makers: rising, distinct, inside the window, the length asked for
    {
        std::mt19937 rng(5);
        bool ok = true;
        for (int len : { 1, 3, 4, 64, 383, 384, 1024, L_MAX }) {
            for (int kv : { L_MAX, 4102, 65536 }) {
                const std::vector<int32_t> l = make_list(len, kv, rng);
                ok = ok && (int) l.size() == len && std::is_sorted(l.begin(), l.end()) &&
                     std::adjacent_find(l.begin(), l.end()) == l.end() && l.front() >= 0 && l.back() < kv;
            }
        }
        chk(ok, "make_list: rising distinct cells of the window, the asked length");
        bool ok0 = true;
        for (int p : { 0, 5, 2049, 2050, 2051, 4101 }) {
            const std::vector<int32_t> l = make_d0_list(p, rng);
            const int want = d0_len(p);
            ok0 = ok0 && (int) l.size() == want && std::is_sorted(l.begin(), l.end()) && std::adjacent_find(l.begin(), l.end()) == l.end() &&
                  l.back() <= p && (p + 1 > L_MAX || l.back() == p);
        }
        chk(ok0, "make_d0_list: every cell up to p, at most 2051 cells (d0_len)");
        // past 2051 cells: 512 picked pools and the live tail of the position, (p + 1) % 4 cells, the last one p
        bool okt = true;
        for (int p : { 2051, 2052, 2053, 2054, 4101 }) {
            const std::vector<int32_t> l = make_d0_list(p, rng);
            okt = okt && (int) l.size() == 4 * N_TOP_MAX + (p + 1) % 4 && l.back() <= p && ((p + 1) % 4 == 0 || l.back() == p);
        }
        chk(okt, "make_d0_list: past 2051 cells, 512 pools and (p + 1) % 4 tail cells");
        const shape s = grid("gf").back();
        const inputs in = make_inputs(s, 1);
        bool okn = (int) in.n_t.size() == s.n_tok;
        for (int t = 0; okn && t < s.n_tok; ++t) {
            okn = in.n_t[t] == d0_len(s.n_kv - s.n_tok + t);
        }
        chk(in.n_pack == s.n_pack && in.n_pack == 2064 && in.n_pack <= QWEN4_QSA_TOK_F_Y_MAX_PACK && okn &&
            *std::max_element(in.n_t.begin(), in.n_t.end()) == L_MAX,
            "make_inputs: the chooser's stride (2064 for kv 4102), each d0 list d0_len cells, the longest 2051");
    }
    chk(kpool_pad(1) == 64 && kpool_pad(63) == 64 && kpool_pad(64) == 128 && kpool_pad(1026) == 1088 && stride_of(64) == 272 &&
        stride_of(128) == 528 && stride_of(512) == 2064 && stride_of(NP_DEEP) == 2064, "kpool_pad and the chooser's stride");
    chk(median({ 3.0f, 1.0f, 2.0f }) == 2.0f && median({ 4.0f, 1.0f, 3.0f, 2.0f }) == 2.5f, "median");
    printf("hip-qsa-tok-scan --self-check: %d passed, %d failed\n", pass, fail);
    return fail == 0 ? 0 : 1;
}

int main(int argc, char ** argv) {
    setvbuf(stdout, nullptr, _IOLBF, 0);
    const char * usage = "usage: hip-qsa-tok-scan ABS_BACKEND_DIR --part tw|yb|small|gf | --grid | --self-check\n";
    if (argc == 2 && strcmp(argv[1], "--self-check") == 0) {
        return self_check();
    }
    if (argc == 2 && strcmp(argv[1], "--grid") == 0) {
        size_t n = 0;
        for (const shape & s : grid("")) {
            printf("GRID %s %s n_pack=%d forms", s.part.c_str(), s.key.c_str(), s.n_pack);
            for (form_id f : s.forms) printf(" %s", form_name(f));
            printf(" must");
            for (form_id f : s.must_take) printf(" %s", form_name(f));
            printf("\n");
            n++;
        }
        printf("hip-qsa-tok-scan --grid: %zu shapes\n", n);
        return 0;
    }
    if (argc != 4 || argv[1][0] != '/' || strcmp(argv[2], "--part") != 0) {
        fprintf(stderr, "%s", usage);
        return 2;
    }
    const std::string part = argv[3];
    const std::vector<shape> g = grid(part);
    if (part.empty() || g.empty() || g.front().part != part) {
        fprintf(stderr, "unknown part %s\n%s", part.c_str(), usage);
        return 2;
    }
    ggml_backend_load_all_from_path(argv[1]);
    ggml_backend_dev_t dev = nullptr;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t dd = ggml_backend_dev_get(i);
        const auto type = ggml_backend_dev_type(dd);
        if (type == GGML_BACKEND_DEVICE_TYPE_GPU || type == GGML_BACKEND_DEVICE_TYPE_IGPU) {
            dev = dd;
            break;
        }
    }
    if (!dev) {
        printf("INVALID setup: no GPU device\n");
        return 2;
    }
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
    g_attn = (attn_fn) ggml_backend_reg_get_proc_address(reg, "ggml_backend_qwen4_qsa_tok_attn");
    g_fy   = (fy_fn)   ggml_backend_reg_get_proc_address(reg, "ggml_backend_qwen4_qsa_tok_fy_v2");
    g_body = (body_fn) ggml_backend_reg_get_proc_address(reg, "ggml_backend_qwen4_qsa_tok_body");
    g_gf4n = (gf4n_fn) ggml_backend_reg_get_proc_address(reg, "ggml_backend_qwen4_qsa_tok_gf4n");
    if (!g_attn || !g_fy || !g_body || !g_gf4n) {
        printf("INVALID setup: the backend of %s lacks a qsa_tok hook (attn %d, fy_v2 %d, body %d, gf4n %d)\n", ggml_backend_dev_name(dev),
               g_attn != nullptr, g_fy != nullptr, g_body != nullptr, g_gf4n != nullptr);
        return 2;
    }
    // the four procs are in one file and that file is in ABS_BACKEND_DIR
    {
        std::string lib;
        char a[PATH_MAX], b[PATH_MAX];
        bool ok = realpath(argv[1], b) != nullptr;
        for (const void * fn : { (const void *) g_attn, (const void *) g_fy, (const void *) g_body, (const void *) g_gf4n }) {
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
    {
        const device_arch_fn arch_of = (device_arch_fn) ggml_backend_reg_get_proc_address(reg, "ggml_backend_device_arch");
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
    printf("scan %s: %zu shapes, rounds %d, n_rep %d, times in us per call\n", part.c_str(), g.size(), ROUNDS, N_REP);
    uint32_t seed = 1;
    for (const shape & s : g) {
        run_shape(s, seed++);
    }
    ggml_backend_free(g_be);
    const bool ok = g_fail == 0 && g_invalid == 0 && g_pass > 0;
    printf("hip-qsa-tok-scan %s: %s (%d passed, %d failed, %d invalid)\n", part.c_str(), ok ? "OK" : g_fail ? "FAIL" : "INVALID", g_pass, g_fail,
           g_invalid);
    return ok ? 0 : g_fail ? 1 : 2;
}
