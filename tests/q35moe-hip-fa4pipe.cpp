// Fixture for qwen35moe.fa4pipe (ggml/src/ggml-cuda/q35moe-fa4pipe.cuh): FLASH_ATTN_EXT with K/V row lists in the shape of the qwen35moe attention
// (head size 256, GQA 8) for the batches that verify the drafts. The path takes 3 and 4 query tokens per sequence with Q8_0 K/V and a list of 16384 rows or more.
// The fixture runs every case on ROCm0 with the entry on and counts the Q35MOE_FA4PIPE_HIT lines of each op: one for a case of the path, none for a case that
// a guard keeps on the kernel of before or sends to the stock kernel (2 tokens, 5 tokens, F16 K/V, head size 128, a list below 16384 rows, and Q, K, V, the mask
// or the row list not aligned to 16 bytes). Then it runs itself again three times and compares the results bit for bit:
// with GGML_KPERF_OFF=qwen35moe.fa4pipe (the kernel of qwen35moe.fagqa4_burst), with GGML_KPERF_OFF=qwen35moe.fagqa4 (the stock op), and with
// GGML_KPERF_OFF=qwen35moe.fa4valu, where the path must be taken by the same ops (the entry does not need qwen35moe.fa4valu).
// It also counts the Q35MOE_FA4VALU_HIT lines of each op: none for an op of the path (the kernel is not one of qwen35moe.fa4valu), one for an op that
// qwen35moe.fagqa4 takes with another kernel, and one for each op of qwen35moe.fagqa4 in the run with qwen35moe.fa4pipe off.
// Cases: list lengths 16128, 16384, 16640, 33024 and 104960; 1, 2 and 4 KV heads with 1 to 6 sequences (blocks of Stream-K that are in one KV head, that have
// a whole KV head, that have parts of two KV heads, a block with a whole head and a part of the next one, and 24 blocks instead of 12); padding after the cells, padding between the
// cells, a list that is almost all padding; cells in a shuffled order and in order; Q scaled by 2 and by 16; infinity and NaN in K, in V and in the mask.
//   q35moe-hip-fa4pipe ABS_LIBDIR
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-kperf.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <unistd.h>
#include <vector>

constexpr int64_t HS  = 256;
constexpr int64_t GQA = 8;

// the shortest list of the path: the one of qwen35moe.fagqa4_burst, the path has no number of its own
constexpr int64_t ROWS_MIN = 16384;

static void check(bool ok, const char * what) {
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", what); std::exit(1); }
}

// GGML_KPERF_OFF for the reference run name, which it inherits: the entry that the run has off, a literal per run (false for another name)
static bool set_ref_off(const char * name) {
    if (std::strcmp(name, "before") == 0) {
        return setenv("GGML_KPERF_OFF", "qwen35moe.fa4pipe", 1) == 0;
    }
    if (std::strcmp(name, "stock") == 0) {
        return setenv("GGML_KPERF_OFF", "qwen35moe.fagqa4", 1) == 0;
    }
    if (std::strcmp(name, "novalu") == 0) {
        return setenv("GGML_KPERF_OFF", "qwen35moe.fa4valu", 1) == 0;
    }
    return false;
}

static int g_hits   = 0; // Q35MOE_FA4PIPE_HIT lines
static int g_valu   = 0; // Q35MOE_FA4VALU_HIT lines
static int g_unused = 0; // "qwen35moe.fagqa4 is not used" lines

static void log_callback(ggml_log_level level, const char * text, void *) {
    if (std::strstr(text, "Q35MOE_FA4PIPE_HIT")) {
        g_hits++;
        return;
    }
    if (std::strstr(text, "Q35MOE_FA4VALU_HIT")) {
        g_valu++;
        return;
    }
    g_unused += std::strstr(text, "qwen35moe.fagqa4 is not used") != nullptr;
    if (level != GGML_LOG_LEVEL_DEBUG && level != GGML_LOG_LEVEL_INFO) {
        std::fputs(text, stderr);
    }
}

enum fa_flag {
    FA_ORDER = 1,  // the cells of a sequence in order, not shuffled
    FA_HOLES = 2,  // every 97th list entry is padding
    FA_K_INF = 4,  // a K row with an infinite block scale
    FA_V_NAN = 8,  // a V row with a NaN block scale and one with an infinite block scale
    FA_M_BAD = 16, // the mask of the last token has +inf at one cell and NaN at another one
    FA_SHIFT = 32, // the row list starts 4 bytes into its buffer: not aligned to 16 bytes, the op goes to the stock kernel
    FA_SHIFT_Q = 64,  // the same for Q, 8 bytes into its buffer
    FA_SHIFT_K = 128, // for K, one Q8_0 block (34 bytes) into its buffer
    FA_SHIFT_V = 256, // for V, one Q8_0 block into its buffer
    FA_SHIFT_M = 512, // for the mask, 8 bytes into its buffer
    FA_SHIFT_ANY = FA_SHIFT | FA_SHIFT_Q | FA_SHIFT_K | FA_SHIFT_V | FA_SHIFT_M,
};

struct fa_case {
    int64_t   n_kv;   // length of the row list of a sequence
    int64_t   n_used; // cells of the sequence, the rest of the list is padding
    int64_t   n_tok;
    int64_t   nh;     // KV heads
    int64_t   n_seq;
    ggml_type type;   // K and V
    float     q_amp;  // Q values in [-q_amp, q_amp]
    int       flags;
    int64_t   hs = HS; // head size

    // an op that qwen35moe.fagqa4 takes
    bool fagqa4() const {
        return hs == HS && n_tok >= 2 && n_tok <= 4 && !(flags & FA_SHIFT_ANY);
    }
    bool pipe() const {
        return fagqa4() && type == GGML_TYPE_Q8_0 && n_tok >= 3 && n_kv >= ROWS_MIN;
    }
    // values that are not finite are a part of the case
    bool special() const {
        return (flags & (FA_K_INF | FA_V_NAN | FA_M_BAD)) != 0;
    }
};

// splitmix64: the K/V tensors of the cases have some GiB, std::mt19937 with a distribution per value is too slow for them
struct fast_rng {
    uint64_t s;
    uint64_t next() {
        uint64_t z = (s += 0x9E3779B97F4A7C15ull);
        z = (z ^ (z >> 30))*0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27))*0x94D049BB133111EBull;
        return z ^ (z >> 31);
    }
    // in [0, 1)
    float unit() {
        return float(next() >> 40)*(1.0f/16777216.0f);
    }
};

// random K/V of a type: F16 values in [-1, 1], or Q8_0 blocks with a scale in [0.005, 0.02] and int8 values in [-127, 127]
static std::vector<uint8_t> make_kv(const ggml_tensor * t, const uint64_t seed) {
    fast_rng rng = { seed };
    std::vector<uint8_t> b(ggml_nbytes(t));
    if (t->type == GGML_TYPE_F16) {
        for (size_t o = 0; o < b.size(); o += 2) {
            const ggml_fp16_t x = ggml_fp32_to_fp16(2.0f*rng.unit() - 1.0f);
            std::memcpy(b.data() + o, &x, 2);
        }
        return b;
    }
    check(t->type == GGML_TYPE_Q8_0, "K/V type");
    for (size_t o = 0; o < b.size(); o += 34) {
        const ggml_fp16_t d = ggml_fp32_to_fp16(0.005f + 0.015f*rng.unit());
        std::memcpy(b.data() + o, &d, 2);
        for (int j = 0; j < 32; j += 8) {
            const uint64_t r = rng.next();
            for (int i = 0; i < 8; ++i) {
                const int8_t q = int8_t(r >> (8*i));
                b[o + 2 + j + i] = uint8_t(q == -128 ? int8_t(-127) : q);
            }
        }
    }
    return b;
}

// the scale of block blk of the Q8_0 row (cell, head) gets the bits of a half
static void set_scale(std::vector<uint8_t> & b, const int64_t hs, const int64_t nh, const int64_t cell, const int64_t head, const int blk, const uint16_t bits) {
    std::memcpy(b.data() + ((cell*nh + head)*(hs/32) + blk)*34, &bits, 2);
}

// the result of one case on a backend
static std::vector<float> run_case(ggml_backend_t be, const fa_case & fc, const uint32_t seed) {
    const int64_t n_cells = fc.n_kv*fc.n_seq;
    ggml_context * ctx = ggml_init({ ggml_tensor_overhead()*20 + ggml_graph_overhead(), nullptr, true });
    // A tensor of 4 dimensions. shift: it is a view that starts shift elements into its buffer, so its data is not aligned to 16 bytes.
    // buf: the tensor that has the data, off: the first byte of the tensor in it.
    struct placed {
        ggml_tensor * t;
        ggml_tensor * buf;
        size_t        off;
    };
    const auto place = [&](const ggml_type type, const int64_t ne0, const int64_t ne1, const int64_t ne2, const int64_t ne3, const int64_t shift) -> placed {
        if (shift == 0) {
            ggml_tensor * t = ggml_new_tensor_4d(ctx, type, ne0, ne1, ne2, ne3);
            return { t, t, 0 };
        }
        const size_t  row = ggml_row_size(type, ne0);
        const size_t  off = ggml_row_size(type, shift);
        ggml_tensor * buf = ggml_new_tensor_1d(ctx, type, ne0*ne1*ne2*ne3 + shift);
        check(off % 16 != 0, "the shift must break the alignment");
        return { ggml_view_4d(ctx, buf, ne0, ne1, ne2, ne3, row, row*ne1, row*ne1*ne2, off), buf, off };
    };
    const placed  kp = place(fc.type,       fc.hs,   fc.nh,     n_cells,  1,        (fc.flags & FA_SHIFT_K) ? 32 : 0);
    const placed  vp = place(fc.type,       fc.hs,   fc.nh,     n_cells,  1,        (fc.flags & FA_SHIFT_V) ? 32 : 0);
    const placed  qp = place(GGML_TYPE_F32, fc.hs,   fc.nh*GQA, fc.n_tok, fc.n_seq, (fc.flags & FA_SHIFT_Q) ? 2  : 0);
    const placed  mp = place(GGML_TYPE_F16, fc.n_kv, fc.n_tok,  1,        fc.n_seq, (fc.flags & FA_SHIFT_M) ? 4  : 0);
    ggml_tensor * k0 = kp.t;
    ggml_tensor * v0 = vp.t;
    ggml_tensor * q0 = qp.t;
    ggml_tensor * m  = mp.t;
    // FA_SHIFT: the row list is a view that starts one entry into its buffer
    const bool    shift = fc.flags & FA_SHIFT;
    ggml_tensor * r0 = shift ? ggml_new_tensor_1d(ctx, GGML_TYPE_I32, fc.n_kv*fc.n_seq + 1) : ggml_new_tensor_2d(ctx, GGML_TYPE_I32, fc.n_kv, fc.n_seq);
    ggml_tensor * r  = shift ? ggml_view_2d(ctx, r0, fc.n_kv, fc.n_seq, fc.n_kv*sizeof(int32_t), sizeof(int32_t)) : r0;
    ggml_tensor * k  = ggml_permute(ctx, k0, 0, 2, 1, 3);
    ggml_tensor * v  = ggml_permute(ctx, v0, 0, 2, 1, 3);
    ggml_tensor * q  = ggml_permute(ctx, q0, 0, 2, 1, 3);
    ggml_tensor * o  = ggml_flash_attn_ext_rows(ctx, q, k, v, m, r, 1.0f/sqrtf(float(fc.hs)), 0.0f, 0.0f);
    ggml_prec_set_acc(o, GGML_PREC_F32);
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, o);
    ggml_gallocr_t ga = ggml_gallocr_new(ggml_backend_get_default_buffer_type(be));
    check(ggml_gallocr_alloc_graph(ga, gf), "alloc");

    std::mt19937 gen(seed);
    {
        std::uniform_real_distribution<float> dis(-fc.q_amp, fc.q_amp);
        std::vector<float> f(ggml_nelements(q0));
        for (float & x : f) {
            x = dis(gen);
        }
        ggml_backend_tensor_set(qp.buf, f.data(), qp.off, ggml_nbytes(q0));
    }
    std::vector<uint8_t> kb = make_kv(k0, 2*uint64_t(seed) + 1);
    std::vector<uint8_t> vb = make_kv(v0, 2*uint64_t(seed) + 2);
    {
        std::vector<int32_t> rows(fc.n_kv*fc.n_seq, -1);
        std::vector<ggml_fp16_t> mask(fc.n_kv*fc.n_tok*fc.n_seq, ggml_fp32_to_fp16(-INFINITY));
        for (int64_t s = 0; s < fc.n_seq; ++s) {
            // list entry i of the sequence is cell s*n_kv + perm[i]: the cells of the batch are the last n_tok cells in position order
            std::vector<int32_t> perm(fc.n_used);
            for (int64_t i = 0; i < fc.n_used; ++i) {
                perm[i] = int32_t(i);
            }
            if (!(fc.flags & FA_ORDER)) {
                std::shuffle(perm.begin(), perm.end(), gen);
            }
            for (int64_t i = 0; i < fc.n_used; ++i) {
                const bool hole = (fc.flags & FA_HOLES) && i % 97 == 96;
                rows[s*fc.n_kv + i] = hole ? -1 : int32_t(s*fc.n_kv + perm[i]);
                // token t sees the cells up to its own one
                for (int64_t t = 0; t < fc.n_tok; ++t) {
                    if (!hole && perm[i] <= fc.n_used - fc.n_tok + t) {
                        mask[(s*fc.n_tok + t)*fc.n_kv + i] = ggml_fp32_to_fp16(0.0f);
                    }
                }
            }
            if (fc.flags & FA_M_BAD) {
                ggml_fp16_t * mt = mask.data() + (s*fc.n_tok + fc.n_tok - 1)*fc.n_kv;
                mt[fc.n_used/3]   = ggml_fp32_to_fp16(INFINITY);
                mt[fc.n_used/3*2] = ggml_fp32_to_fp16(NAN);
            }
            // only the last KV head, the other ones stay finite
            if (fc.flags & FA_K_INF) {
                set_scale(kb, fc.hs, fc.nh, s*fc.n_kv + fc.n_used/2, fc.nh - 1, 3, 0x7C00);
            }
            if (fc.flags & FA_V_NAN) {
                set_scale(vb, fc.hs, fc.nh, s*fc.n_kv + fc.n_used/2 + 1, fc.nh - 1, 1, 0x7E00);
                set_scale(vb, fc.hs, fc.nh, s*fc.n_kv + fc.n_used/4,     fc.nh - 1, 6, 0xFC00);
            }
        }
        ggml_backend_tensor_set(r0, rows.data(), shift ? sizeof(int32_t) : 0, rows.size()*sizeof(int32_t));
        ggml_backend_tensor_set(mp.buf, mask.data(), mp.off, ggml_nbytes(m));
    }
    ggml_backend_tensor_set(kp.buf, kb.data(), kp.off, kb.size());
    ggml_backend_tensor_set(vp.buf, vb.data(), vp.off, vb.size());
    check(ggml_backend_graph_compute(be, gf) == GGML_STATUS_SUCCESS, "compute");
    std::vector<float> res(ggml_nelements(o));
    ggml_backend_tensor_get(o, res.data(), 0, ggml_nbytes(o));
    ggml_gallocr_free(ga);
    ggml_free(ctx);
    return res;
}

static std::vector<fa_case> make_cases() {
    std::vector<fa_case> cases;
    // the threshold and its neighbours: KV heads x sequences give 1, 2, 4, 5, 6, 8, 12 and 16 output tiles on the 12 blocks of the device
    const int64_t heads[8][2] = { { 2, 1 }, { 1, 1 }, { 4, 1 }, { 1, 5 }, { 2, 3 }, { 4, 2 }, { 4, 3 }, { 4, 4 } };
    for (const int64_t n_kv : { 16128, 16384, 16640 }) {
        for (const auto & h : heads) {
            for (int64_t n_tok = 3; n_tok <= 4; ++n_tok) {
                cases.push_back({ n_kv, n_kv - 190 - 7*h[1], n_tok, h[0], h[1], GGML_TYPE_Q8_0, n_tok == 3 ? 16.0f : 2.0f, 0 });
            }
        }
    }
    // 24 output tiles: 24 blocks, each one has a whole KV head
    cases.push_back({ 16384, 16190, 4, 4, 6, GGML_TYPE_Q8_0, 2.0f, 0 });
    // token counts, K/V types and a head size that the path does not take
    for (const int64_t n_tok : { 2, 5 }) {
        cases.push_back({ 16640, 16400, n_tok, 2, 1, GGML_TYPE_Q8_0, 2.0f, 0 });
    }
    for (int64_t n_tok = 3; n_tok <= 4; ++n_tok) {
        cases.push_back({ 16640, 16400, n_tok, 2, 1, GGML_TYPE_F16, 2.0f, 0 });
        cases.push_back({ 16640, 16400, n_tok, 2, 1, GGML_TYPE_Q8_0, 2.0f, 0, 128 });
        cases.push_back({ 16640, 16400, n_tok, 2, 1, GGML_TYPE_Q8_0, 2.0f, FA_SHIFT });
    }
    // the other tensors of the alignment guard, one at a time
    cases.push_back({ 16640, 16400, 3, 2, 1, GGML_TYPE_Q8_0, 2.0f, FA_SHIFT_Q });
    cases.push_back({ 16640, 16400, 4, 2, 1, GGML_TYPE_Q8_0, 2.0f, FA_SHIFT_K });
    cases.push_back({ 16640, 16400, 3, 2, 1, GGML_TYPE_Q8_0, 2.0f, FA_SHIFT_V });
    cases.push_back({ 16640, 16400, 4, 2, 1, GGML_TYPE_Q8_0, 2.0f, FA_SHIFT_M });
    // No two cases in a row have the same shapes: the backend replays a captured graph when the same graph comes again, and a replay logs no trace line.
    for (int64_t n_tok = 3; n_tok <= 4; ++n_tok) {
        // padding between the cells, cells in order, a list that is almost all padding (most blocks have no row that is not padding)
        cases.push_back({ 16640, 16400, n_tok, 2, 1, GGML_TYPE_Q8_0, 2.0f, FA_HOLES });
        cases.push_back({ 16640, 16400, n_tok, 2, 2, GGML_TYPE_Q8_0, 2.0f, FA_ORDER });
        cases.push_back({ 33024, 700,   n_tok, 2, 1, GGML_TYPE_Q8_0, 2.0f, 0 });
        cases.push_back({ 33024, 700,   n_tok, 4, 2, GGML_TYPE_Q8_0, 2.0f, FA_HOLES });
        // values that are not finite, and the depths of the verification steps between them
        cases.push_back({ 16640, 16400, n_tok, 2, 1, GGML_TYPE_Q8_0, 2.0f, FA_K_INF });
        cases.push_back({ 16384, 16200, n_tok, 4, 2, GGML_TYPE_Q8_0, 2.0f, FA_K_INF | FA_V_NAN | FA_M_BAD | FA_HOLES });
        cases.push_back({ 16640, 16400, n_tok, 2, 1, GGML_TYPE_Q8_0, 2.0f, FA_V_NAN });
        cases.push_back({ 33024,  32828,  n_tok, 2, 1, GGML_TYPE_Q8_0, 2.0f, 0 });
        cases.push_back({ 16640, 16400, n_tok, 2, 1, GGML_TYPE_Q8_0, 2.0f, FA_M_BAD });
        cases.push_back({ 33024,  32828,  n_tok, 4, 2, GGML_TYPE_Q8_0, 16.0f, 0 });
        cases.push_back({ 104960, 104764, n_tok, 2, 1, GGML_TYPE_Q8_0, 2.0f, 0 });
    }
    for (size_t i = 1; i < cases.size(); ++i) {
        const fa_case & a = cases[i - 1];
        const fa_case & b = cases[i];
        check(a.n_kv != b.n_kv || a.n_tok != b.n_tok || a.nh != b.nh || a.n_seq != b.n_seq || a.type != b.type || a.hs != b.hs, "two cases in a row with the same shapes");
    }
    return cases;
}

int main(int argc, char ** argv) {
    check(argc == 2 || (argc == 5 && std::strcmp(argv[2], "--ref") == 0), "usage: q35moe-hip-fa4pipe ABS_LIBDIR");
    const bool ref    = argc == 5;
    const bool stock  = ref && std::strcmp(argv[3], "stock") == 0;
    const bool novalu = ref && std::strcmp(argv[3], "novalu") == 0; // the path with qwen35moe.fa4valu off: not a reference, the entry stays on
    const bool before = ref && std::strcmp(argv[3], "before") == 0;
    if (!ref || novalu) {
        setenv("GGML_KPERF_TRACE", "qwen35moe.fa4pipe,qwen35moe.fa4valu", 1);
    } else if (before) {
        setenv("GGML_KPERF_TRACE", "qwen35moe.fa4valu", 1);
    }
    const bool on = ggml_kperf_on(GGML_KPERF_QWEN35MOE_FA4PIPE);
    check(ref && !novalu ? !on : on, ref && !novalu ? "a reference run must have qwen35moe.fa4pipe off" : "qwen35moe.fa4pipe is off (GGML_KPERF_OFF)");
    check(ggml_kperf_on(GGML_KPERF_QWEN35MOE_FAGQA4) == !stock, "qwen35moe.fagqa4 must be off in the stock run only");
    if (!stock) {
        check(ggml_kperf_on(GGML_KPERF_QWEN35MOE_FAGQA4_BURST), "qwen35moe.fagqa4_burst is off");
        check(ggml_kperf_on(GGML_KPERF_QWEN35MOE_FA4VALU) == !novalu, "qwen35moe.fa4valu must be off in the run without it only");
    }

    ggml_log_set(log_callback, nullptr);
    ggml_backend_load_all_from_path(argv[1]);
    ggml_backend_t hip = ggml_backend_init_by_name("ROCm0", nullptr);
    check(hip != nullptr, "backend ROCm0");
    const std::vector<fa_case> cases = make_cases();

    if (ref) {
        // the kernel of before, the stock op or the path without qwen35moe.fa4valu: all results to the file, then the hits and the fa4valu lines of each case
        // and the number of fagqa4 warnings
        FILE * f = std::fopen(argv[4], "wb");
        check(f != nullptr, "reference file");
        std::vector<int> counts(2*cases.size() + 1);
        for (size_t i = 0; i < cases.size(); ++i) {
            const int hits0 = g_hits;
            const int valu0 = g_valu;
            const std::vector<float> res = run_case(hip, cases[i], uint32_t(4000 + i));
            counts[i]                = g_hits - hits0;
            counts[cases.size() + i] = g_valu - valu0;
            check(std::fwrite(res.data(), sizeof(float), res.size(), f) == res.size(), "write");
        }
        counts[2*cases.size()] = g_unused;
        check(std::fwrite(counts.data(), sizeof(int), counts.size(), f) == counts.size(), "write");
        std::fclose(f);
        ggml_backend_free(hip);
        return 0;
    }

    ggml_backend_t cpu = ggml_backend_init_by_name("CPU", nullptr);
    check(cpu != nullptr, "backend CPU");
    std::vector<std::vector<float>> got(cases.size());
    std::vector<int> hits(cases.size());
    std::vector<int> valu(cases.size()); // Q35MOE_FA4VALU_HIT lines of each case
    long n_hit_bad = 0;
    long n_valu_bad = 0;
    long n_pipe = 0;
    bool shifted = false; // the warning of the alignment guard comes once per process
    double worst = 0.0;
    for (size_t i = 0; i < cases.size(); ++i) {
        const fa_case & fc = cases[i];
        const int hits0 = g_hits;
        const int valu0 = g_valu;
        got[i] = run_case(hip, fc, uint32_t(4000 + i));
        hits[i] = g_hits - hits0;
        valu[i] = g_valu - valu0;
        n_hit_bad  += hits[i] != (fc.pipe() ? 1 : 0);
        n_valu_bad += valu[i] != (fc.fagqa4() && !fc.pipe() ? 1 : 0);
        n_pipe += fc.pipe();
        shifted = shifted || (fc.flags & FA_SHIFT_ANY);
        // CPU only for one sequence of 1 or 2 KV heads at the threshold, it is slow
        if (fc.n_kv <= 16640 && fc.nh*fc.n_seq <= 2 && !fc.special()) {
            const std::vector<float> c = run_case(cpu, fc, uint32_t(4000 + i));
            double num = 0.0, den = 0.0;
            for (size_t j = 0; j < c.size(); ++j) {
                num += (got[i][j] - c[j])*(got[i][j] - c[j]);
                den += c[j]*c[j];
            }
            worst = std::max(worst, num/std::max(den, 1e-30));
        }
    }

    // the same cases with the entry off, with the stock op, and with the entry on and qwen35moe.fa4valu off
    char exe[4096];
    const ssize_t n_exe = readlink("/proc/self/exe", exe, sizeof(exe) - 1);
    check(n_exe > 0, "own path");
    exe[n_exe] = '\0';
    unsetenv("GGML_KPERF_TRACE");
    constexpr int NR = 3;
    std::vector<std::vector<float>> want[NR];
    std::vector<int> ref_hits[NR];           // hits of each case
    std::vector<int> ref_valu[NR];           // Q35MOE_FA4VALU_HIT lines of each case
    int ref_counts[NR][2];                   // all hits, fagqa4 warnings
    const char * ref_name[NR] = { "before", "stock", "novalu" };
    for (int ir = 0; ir < NR; ++ir) {
        // mkstemp in TMPDIR (default /tmp)
        const char * tmpdir = std::getenv("TMPDIR");
        std::string path = std::string(tmpdir && tmpdir[0] ? tmpdir : "/tmp") + "/q35moe-hip-fa4pipe-XXXXXX";
        const int fd = mkstemp(path.data());
        check(fd >= 0, "temporary file");
        close(fd);
        check(set_ref_off(ref_name[ir]), "GGML_KPERF_OFF of a reference run");
        const std::string cmd = std::string("'") + exe + "' '" + argv[1] + "' --ref " + ref_name[ir] + " '" + path + "'";
        check(std::system(cmd.c_str()) == 0, "reference run");
        FILE * f = std::fopen(path.c_str(), "rb");
        check(f != nullptr, "reference file");
        want[ir].resize(cases.size());
        for (size_t i = 0; i < cases.size(); ++i) {
            want[ir][i].resize(got[i].size());
            check(std::fread(want[ir][i].data(), sizeof(float), want[ir][i].size(), f) == want[ir][i].size(), "read");
        }
        ref_hits[ir].resize(cases.size());
        ref_valu[ir].resize(cases.size());
        check(std::fread(ref_hits[ir].data(), sizeof(int), cases.size(), f) == cases.size(), "read");
        check(std::fread(ref_valu[ir].data(), sizeof(int), cases.size(), f) == cases.size(), "read");
        check(std::fread(&ref_counts[ir][1], sizeof(int), 1, f) == 1, "read");
        ref_counts[ir][0] = 0;
        for (const int h : ref_hits[ir]) {
            ref_counts[ir][0] += h;
        }
        std::fclose(f);
        std::remove(path.c_str());
    }

    long n_diff = 0;
    long n_bad_finite = 0;
    long n_hit_bad_novalu = 0;
    long n_valu_bad_ref = 0;
    int  n_valu_ref[NR] = { 0, 0, 0 };
    uint64_t hash = 0xcbf29ce484222325ull;
    for (size_t i = 0; i < cases.size(); ++i) {
        const fa_case & fc = cases[i];
        long diff[NR] = { 0, 0, 0 };
        long n_nonfinite = 0;
        for (size_t j = 0; j < got[i].size(); ++j) {
            for (int ir = 0; ir < NR; ++ir) {
                diff[ir] += std::memcmp(&want[ir][i][j], &got[i][j], sizeof(float)) != 0;
            }
            n_nonfinite += !std::isfinite(got[i][j]);
        }
        n_hit_bad_novalu += ref_hits[2][i] != (fc.pipe() ? 1 : 0);
        // with qwen35moe.fa4pipe off each op of qwen35moe.fagqa4 has a kernel of qwen35moe.fa4valu; the stock run and the run without fa4valu have none
        n_valu_bad_ref += (ref_valu[0][i] != (fc.fagqa4() ? 1 : 0)) + (ref_valu[1][i] != 0) + (ref_valu[2][i] != 0);
        for (int ir = 0; ir < NR; ++ir) {
            n_valu_ref[ir] += ref_valu[ir][i];
        }
        for (size_t j = 0; j < got[i].size()*sizeof(float); ++j) {
            hash = (hash ^ ((const unsigned char *) got[i].data())[j])*0x100000001b3ull;
        }
        std::printf("%-4s list %6lld (%6lld cells), %lld tokens, %lld KV heads, %lld sequences, head size %lld, q %4.1f, flags %3d, hits %d, fa4valu lines %d (fa4pipe off %d): %ld/%zu values differ from the kernel of before, %ld from the stock op, %ld from the run without fa4valu (hits %d), %ld not finite\n",
            ggml_type_name(fc.type), (long long) fc.n_kv, (long long) fc.n_used, (long long) fc.n_tok, (long long) fc.nh, (long long) fc.n_seq,
            (long long) fc.hs, fc.q_amp, fc.flags, hits[i], valu[i], ref_valu[0][i], diff[0], got[i].size(), diff[1], diff[2], ref_hits[2][i], n_nonfinite);
        n_diff += diff[0] + diff[1] + diff[2];
        // a case with values that are not finite must have some, and must keep finite values (the first KV head, or the first tokens)
        n_bad_finite += fc.special() ? (n_nonfinite == 0 || n_nonfinite == long(got[i].size())) : n_nonfinite != 0;
    }

    std::printf("hash %016llx, hits %d (%ld cases of the path of %zu), reference runs %d / %d, without fa4valu %d, fa4valu lines %d (fa4pipe off %d, stock %d, without fa4valu %d), fagqa4 not used %d / %d / %d / %d, worst cpu nmse %.2e\n",
        (unsigned long long) hash, g_hits, n_pipe, cases.size(), ref_counts[0][0], ref_counts[1][0], ref_counts[2][0],
        g_valu, n_valu_ref[0], n_valu_ref[1], n_valu_ref[2], g_unused, ref_counts[0][1], ref_counts[1][1], ref_counts[2][1], worst);
    check(n_pipe > 0 && n_hit_bad == 0, "an op of the path did not take qwen35moe.fa4pipe, or an op that a guard keeps out took it");
    check(ref_counts[0][0] == 0 && ref_counts[1][0] == 0, "a reference run took qwen35moe.fa4pipe");
    check(n_hit_bad_novalu == 0, "with qwen35moe.fa4valu off an op of the path did not take qwen35moe.fa4pipe, or an op that a guard keeps out took it");
    check(n_valu_bad == 0, "an op of the path has a Q35MOE_FA4VALU_HIT line, or an op of qwen35moe.fagqa4 that is not of the path has none");
    check(n_valu_bad_ref == 0, "Q35MOE_FA4VALU_HIT lines of a reference run: with qwen35moe.fa4pipe off one per op of qwen35moe.fagqa4, none in the other runs");
    // the warning of the alignment guard comes once per process, for the first op with a tensor that is not aligned
    check(g_unused == int(shifted) && ref_counts[0][1] == int(shifted) && ref_counts[2][1] == int(shifted),
        "an op did not take qwen35moe.fagqa4, or an op with a tensor that is not aligned took it");
    check(n_diff == 0, "qwen35moe.fa4pipe is not bit-exact");
    check(n_bad_finite == 0, "values that are not finite where they must be finite, or the other way");
    check(worst < 5e-4, "cpu reference error above 5e-4");
    std::printf("PASS bit-exact qwen35moe.fa4pipe, %zu cases\n", cases.size());
    ggml_backend_free(cpu);
    ggml_backend_free(hip);
    return 0;
}
