// Fixture for qwen35.pfslice and qwen35moe.pfslice (ggml/src/ggml-cuda/qwen35-pfslice.cuh).
// FLASH_ATTN_EXT with K/V row lists in the shapes of the prompt attention of qwen35moe (head size 256, GQA 8) and of qwen35 (GQA 4 with F16 KV), F16 and Q8_0 K/V.
// The fixture counts one *_PFSLICE_HIT per dispatch that runs a pair, including a paired prefix with a single-tile suffix.
// Before its own cases it runs itself with GGML_KPERF_OFF=qwen35.pfslice,qwen35moe.pfslice (the pfkeep kernel) and with every entry of the FLASH_ATTN_EXT code off by name (FA_REF_OFF of hip-fa-ref.h,
// not GGML_KPERF_OFF=all: the stock kernels), and compares the results bit for bit with both. That reference run checks before it loads a backend that each FA entry is off:
// if one is on, the setup is invalid (exit 2) before any check of the fixture. Exit: 0 all checks passed, 1 a check failed, 2 the setup is invalid.
// "ABS_LIBDIR --preflight" runs only that check, in the process itself, without a backend (exit 0 or 2).
// Cases: the block threshold and its neighbours, full and partial ubatches (even and odd numbers of output tiles, a last tile with fewer queries), two sequences,
// 1 to 4 KV heads, lists of 768 to 104960 rows (the row threshold) in position order (the two output tiles of a block stop at different K/V tiles) and shuffled, with padding rows.
// Special values: Q8_0 blocks and F16 values of K and V that are infinite or NaN, and mask values that are NaN, +infinity or -infinity inside the visible rows.
// The outputs of these cases are not finite in part (all of them where a shuffled list lets every token read a NaN row), they are compared bit for bit like the others.
// Replay: two shapes are computed 4 times in a row. The backend runs the first compute directly, captures the launches of the second and replays them for the third and
// the fourth without the dispatch code (no trace line); all four results must be the same.
// A row list that is not a multiple of 256 rows never reaches the kernel: the device does not take such an op, so launch_fattn always scans the mask for it.
// --plan checks GQA4 dispatch and replay without reference files. Compare the digest across runs with pfplan, pfslice or pfqpre off.
//   q35moe-hip-pfslice ABS_LIBDIR [--preflight|--plan]
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-kperf.h"

#include "hip-fa-ref.h"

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

constexpr int64_t HS = 256;

// the guards of the pfslice row in ggml_cuda_flash_attn_ext_mma_f16_case (QWEN35_PS_MIN_BLOCKS, QWEN35_PS_MIN_ROWS), and the tokens that make MIN_BLOCKS with 2 KV heads
constexpr int64_t MIN_BLOCKS = 64;
constexpr int64_t MIN_ROWS   = 4096;
constexpr int64_t MIN_TOKENS = 512;

static void check(bool ok, const char * what) {
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", what); std::exit(1); }
}

static int g_slice  = 0; // *_PFSLICE_HIT lines
static int g_keep   = 0; // Q35MOE_PFKEEP_HIT lines
static int g_unused = 0; // "is not used" lines (occupancy of a kernel not the one of the stock kernel)
static int g_rerun  = 0; // values of a later compute of a case that differ from its first compute

static int g_pre, g_one, g_few, g_plan;
static int g_expected_path, g_expected_prefix;

static void log_callback(ggml_log_level level, const char * text, void *) {
    g_pre += std::strstr(text, "_PFQPRE_HIT") != nullptr;
    g_one += std::strstr(text, "QWEN35_FAGQA_HIT") != nullptr;
    g_few += std::strstr(text, "QWEN35_FAGQA4_HIT") != nullptr;
    if (std::strstr(text, "QWEN35_PFPLAN_HIT")) {
        const char * fields = std::strstr(text, " path=");
        int path, prefix, capacity;
        check(fields && std::sscanf(fields, " path=%d prefix=%d capacity=%d", &path, &prefix, &capacity) == 3, "plan trace");
        check(capacity == 12 && path == g_expected_path && prefix == g_expected_prefix, "plan selection");
        ++g_plan;
        return;
    }
    if (std::strstr(text, "_PFSLICE_HIT")) {
        g_slice++;
        return;
    }
    if (std::strstr(text, "_PFKEEP_HIT")) {
        g_keep++;
        return;
    }
    g_unused += std::strstr(text, "is not used") != nullptr;
    if (level != GGML_LOG_LEVEL_DEBUG && level != GGML_LOG_LEVEL_INFO) {
        std::fputs(text, stderr);
    }
}

struct fa_case {
    int64_t   gqa;     // query heads per KV head
    int64_t   n_kv;    // length of the row list of a sequence
    int64_t   n_used;  // cells of the sequence, the rest of the list is padding
    int64_t   n_tok;
    int64_t   nh;      // KV heads
    int64_t   n_seq;
    ggml_type type;    // K and V
    bool      shuffle; // the cells of a sequence in a shuffled order, otherwise in position order
    bool      special; // infinite and NaN values in K, V and the mask
    int       n_run = 1; // computes of the graph in a row; from the third on the backend replays the captured launches
    bool      dense = false; // no row list
    bool      pad_first = false;
    int       gap = 0; // physical cells skipped halfway through a list
};

// qwen35moe.fa8q8 takes Q8_0 K/V with up to 8 tokens
static bool is_fa8q8(const fa_case & fc) {
    return fc.gqa == 8 && fc.type == GGML_TYPE_Q8_0 && fc.n_tok <= 8;
}

// the pfkeep line is also printed when pfslice takes the op after it
static int want_keep(const fa_case & fc) {
    return fc.gqa == 8 && !is_fa8q8(fc) ? 1 : 0;
}

// trace lines per op that takes a kernel: the dispatch code runs for the first compute and for the capture, a replay prints nothing
static int want_lines(const fa_case & fc) {
    return std::min(fc.n_run, 2);
}

// CPU reference for small cases only, it is slow: the short lists (pfkeep) and two lists at the row threshold with 64 blocks (pfslice; 497 tokens have a last tile of one query)
static bool is_cpu_case(const fa_case & fc) {
    if (fc.special || fc.n_run != 1) {
        return false;
    }
    return fc.n_kv <= 1024 || (fc.gqa == 8 && fc.nh == 2 && fc.n_seq == 1 && fc.n_kv == MIN_ROWS && !fc.shuffle && (fc.n_tok == MIN_TOKENS || fc.n_tok == MIN_TOKENS - 15));
}

// Independent expectations for 12 resident blocks on the reference device.
static int want_plan(const fa_case & fc) {
    if (fc.gqa != 4 || fc.nh != 4 || fc.n_tok <= 64 || fc.n_seq != 1 || fc.type != GGML_TYPE_F16 ||
            fc.dense || fc.n_kv < MIN_ROWS || fc.n_kv % 256 || !ggml_kperf_on(GGML_KPERF_QWEN35_PFPLAN)) {
        return 0;
    }
    const int tiles = int((fc.n_tok + 15)/16);
    if ((tiles >= 7 && tiles <= 10) || tiles == 13) {
        return 1; // keep
    }
    if (tiles >= 15 && tiles % 6 == 3) {
        return 4; // mixed
    }
    return tiles % 2 ? 3 : 2; // fill or pair
}

// A pair covers 32 queries with GQA4, 16 with GQA8.
static int want_slice(const fa_case & fc) {
    if (fc.gqa == 4) {
        const int plan = want_plan(fc);
        if (plan) {
            return plan != 1;
        }
        return fc.type == GGML_TYPE_F16 && fc.n_seq == 1 && fc.n_kv >= MIN_ROWS && fc.n_kv % 256 == 0 &&
            ((fc.n_tok + 31)/32)*fc.nh >= MIN_BLOCKS;
    }
    const int64_t blocks = (((fc.n_tok + 7)/8 + 1)/2)*fc.nh;
    return want_keep(fc) && fc.n_seq == 1 && fc.n_kv >= MIN_ROWS && blocks >= MIN_BLOCKS ? 1 : 0;
}

// random K/V of a type: F16 values in [-1, 1], or Q8_0 blocks with a scale in [0.005, 0.02] and int8 values in [-128, 127]
static void set_kv(ggml_tensor * t, std::mt19937 & gen, const std::vector<int64_t> & special_cells, const int64_t nh) {
    const ggml_fp16_t sv[3] = { ggml_fp32_to_fp16(INFINITY), ggml_fp32_to_fp16(-INFINITY), ggml_fp32_to_fp16(NAN) };
    if (t->type == GGML_TYPE_F16) {
        std::uniform_real_distribution<float> dis(-1.0f, 1.0f);
        std::vector<ggml_fp16_t> h(ggml_nelements(t));
        for (ggml_fp16_t & x : h) {
            x = ggml_fp32_to_fp16(dis(gen));
        }
        // one value per special cell, another kind and another head each time
        for (size_t i = 0; i < special_cells.size(); ++i) {
            h[(special_cells[i]*nh + int64_t(i) % nh)*HS + 5 + 37*i] = sv[i % 3];
        }
        ggml_backend_tensor_set(t, h.data(), 0, ggml_nbytes(t));
        return;
    }
    check(t->type == GGML_TYPE_Q8_0, "K/V type");
    std::uniform_real_distribution<float> dd(0.005f, 0.02f);
    std::uniform_int_distribution<int>    dq(-128, 127);
    std::vector<uint8_t> b(ggml_nbytes(t));
    for (size_t o = 0; o < b.size(); o += 34) {
        const ggml_fp16_t d = ggml_fp32_to_fp16(dd(gen));
        std::memcpy(b.data() + o, &d, 2);
        for (int j = 0; j < 32; ++j) {
            b[o + 2 + j] = uint8_t(int8_t(dq(gen)));
        }
    }
    // the scale of one block per special cell: its 32 values are infinite, or NaN where the int8 is 0
    for (size_t i = 0; i < special_cells.size(); ++i) {
        const size_t o = size_t((special_cells[i]*nh + int64_t(i) % nh)*8 + int64_t(i) % 8)*34;
        std::memcpy(b.data() + o, &sv[i % 3], 2);
        b[o + 2 + 3] = 0;
    }
    ggml_backend_tensor_set(t, b.data(), 0, b.size());
}

// the tensors of one case
struct fa_op {
    ggml_tensor * k0;
    ggml_tensor * v0;
    ggml_tensor * q0;
    ggml_tensor * m;
    ggml_tensor * r;
    ggml_tensor * o;
};

static fa_op make_op(ggml_context * ctx, const fa_case & fc) {
    const int64_t n_cells = (fc.n_kv + fc.gap)*fc.n_seq;
    fa_op op;
    op.k0 = ggml_new_tensor_3d(ctx, fc.type, HS, fc.nh, n_cells);
    op.v0 = ggml_new_tensor_3d(ctx, fc.type, HS, fc.nh, n_cells);
    op.q0 = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, HS, fc.nh*fc.gqa, fc.n_tok, fc.n_seq);
    op.m  = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, fc.n_kv, fc.n_tok, 1, fc.n_seq);
    op.r  = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, fc.n_kv, fc.n_seq);
    ggml_tensor * k = ggml_permute(ctx, op.k0, 0, 2, 1, 3);
    ggml_tensor * v = ggml_permute(ctx, op.v0, 0, 2, 1, 3);
    ggml_tensor * q = ggml_permute(ctx, op.q0, 0, 2, 1, 3);
    const float scale = 1.0f/sqrtf(float(HS));
    op.o = fc.dense ? ggml_flash_attn_ext(ctx, q, k, v, op.m, scale, 0.0f, 0.0f) :
                      ggml_flash_attn_ext_rows(ctx, q, k, v, op.m, op.r, scale, 0.0f, 0.0f);
    ggml_prec_set_acc(op.o, GGML_PREC_F32);
    return op;
}

// whether the backend takes the op of a case (shapes only, no data)
static bool takes_op(ggml_backend_t be, const fa_case & fc) {
    ggml_context * ctx = ggml_init({ ggml_tensor_overhead()*16, nullptr, true });
    const bool res = ggml_backend_supports_op(be, make_op(ctx, fc).o);
    ggml_free(ctx);
    return res;
}

// the result of one case on a backend: of the last compute, the earlier ones must give the same values
static std::vector<float> run_case(ggml_backend_t be, const fa_case & fc, const uint32_t seed, uint64_t * digest = nullptr) {
    ggml_context * ctx = ggml_init({ ggml_tensor_overhead()*16 + ggml_graph_overhead(), nullptr, true });
    const fa_op op = make_op(ctx, fc);
    ggml_tensor * k0 = op.k0;
    ggml_tensor * v0 = op.v0;
    ggml_tensor * q0 = op.q0;
    ggml_tensor * m  = op.m;
    ggml_tensor * r  = op.r;
    ggml_tensor * o  = op.o;
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, o);
    ggml_gallocr_t ga = ggml_gallocr_new(ggml_backend_get_default_buffer_type(be));
    check(ggml_gallocr_alloc_graph(ga, gf), "alloc");

    std::mt19937 gen(seed);
    {
        std::uniform_real_distribution<float> dis(-2.0f, 2.0f);
        std::vector<float> f(ggml_nelements(q0));
        for (float & x : f) {
            x = dis(gen);
        }
        ggml_backend_tensor_set(q0, f.data(), 0, ggml_nbytes(q0));
    }
    // special values in cells of the batch: only the output tiles from their 256 rows on read them
    std::vector<int64_t> special_k, special_v;
    if (fc.special) {
        for (int64_t s = 0; s < fc.n_seq; ++s) {
            const int64_t c0 = s*fc.n_kv + fc.n_used - fc.n_tok;
            for (const int64_t t : { fc.n_tok/2 + 3, fc.n_tok/2 + 70, fc.n_tok - 150 }) {
                special_k.push_back(c0 + t);
                special_v.push_back(c0 + t + 21);
            }
        }
    }
    set_kv(k0, gen, special_k, fc.nh);
    set_kv(v0, gen, special_v, fc.nh);
    {
        const ggml_fp16_t zero = ggml_fp32_to_fp16(0.0f);
        std::vector<int32_t> rows(fc.n_kv*fc.n_seq, -1);
        std::vector<ggml_fp16_t> mask(fc.n_kv*fc.n_tok*fc.n_seq, ggml_fp32_to_fp16(-INFINITY));
        for (int64_t s = 0; s < fc.n_seq; ++s) {
            // The last n_tok cells in logical order are the batch. A gap skips physical cells only.
            std::vector<int32_t> perm(fc.n_used);
            for (int64_t i = 0; i < fc.n_used; ++i) {
                perm[i] = int32_t(i);
            }
            if (fc.shuffle) {
                std::shuffle(perm.begin(), perm.end(), gen);
            }
            for (int64_t i = 0; i < fc.n_used; ++i) {
                const int offset = perm[i] >= fc.n_used/2 ? fc.gap : 0;
                rows[s*fc.n_kv + i] = int32_t(s*(fc.n_kv + fc.gap) + perm[i] + offset);
            }
            // token t sees the cells up to its own one
            for (int64_t t = 0; t < fc.n_tok; ++t) {
                ggml_fp16_t * mt = mask.data() + (s*fc.n_tok + t)*fc.n_kv;
                const int32_t last = int32_t(fc.n_used - fc.n_tok + t);
                for (int64_t i = 0; i < fc.n_used; ++i) {
                    if (perm[i] <= last) {
                        mt[i] = zero;
                    }
                }
                if (fc.special) {
                    // holes in the visible rows of every token, NaN and +infinity for a few tokens
                    mt[(t*7) % (fc.n_used - fc.n_tok)] = ggml_fp32_to_fp16(-INFINITY);
                    if (t % 97 == 11) {
                        mt[(t*13) % (fc.n_used - fc.n_tok)] = ggml_fp32_to_fp16(NAN);
                    }
                    if (t % 89 == 5) {
                        mt[(t*29) % (fc.n_used - fc.n_tok)] = ggml_fp32_to_fp16(INFINITY);
                    }
                }
            }
        }
        if (fc.pad_first) {
            check(!fc.dense && fc.n_seq == 1 && fc.n_used < fc.n_kv, "padding case");
            std::swap(rows[0], rows[fc.n_used]);
            for (int64_t t = 0; t < fc.n_tok; ++t) {
                std::swap(mask[t*fc.n_kv], mask[t*fc.n_kv + fc.n_used]);
            }
        }
        if (!fc.dense) {
            ggml_backend_tensor_set(r, rows.data(), 0, ggml_nbytes(r));
        }
        ggml_backend_tensor_set(m, mask.data(), 0, ggml_nbytes(m));
    }
    std::vector<float> res(ggml_nelements(o));
    std::vector<float> first;
    for (int i = 0; i < fc.n_run; ++i) {
        if (digest) {
            ggml_backend_tensor_memset(o, i % 2 ? 0x55 : 0xff, 0, ggml_nbytes(o));
        }
        check(ggml_backend_graph_compute(be, gf) == GGML_STATUS_SUCCESS, "compute");
        ggml_backend_tensor_get(o, res.data(), 0, ggml_nbytes(o));
        if (i == 0) {
            first = res;
            continue;
        }
        for (size_t j = 0; j < res.size(); ++j) {
            g_rerun += std::memcmp(&first[j], &res[j], sizeof(float)) != 0;
        }
    }
    if (digest) {
        const size_t size = ggml_nbytes(o);
        const auto record = [&]() {
            check(fc.special || std::all_of(res.begin(), res.end(), [](float x) { return std::isfinite(x); }), "nonfinite result");
            const auto * bytes = reinterpret_cast<const unsigned char *>(res.data());
            for (size_t j = 0; j < size; ++j) {
                *digest = (*digest ^ bytes[j])*0x100000001b3ull;
            }
        };
        record();
        if (fc.special) {
            check(std::any_of(res.begin(), res.end(), [](float x) { return !std::isfinite(x); }), "missing special values");
        }
        // A captured graph must observe the changed input without a new dispatch.
        ggml_backend_tensor_memset(q0, 0, 0, ggml_nbytes(q0));
        ggml_backend_tensor_memset(o, 0xff, 0, ggml_nbytes(o));
        check(ggml_backend_graph_compute(be, gf) == GGML_STATUS_SUCCESS, "changed query");
        ggml_backend_tensor_get(o, res.data(), 0, ggml_nbytes(o));
        check(fc.special || std::memcmp(res.data(), first.data(), ggml_nbytes(o)) != 0, "stale replay");
        record();
    }
    ggml_gallocr_free(ga);
    ggml_free(ctx);
    return res;
}

static std::vector<fa_case> make_cases() {
    std::vector<fa_case> cases;
    for (ggml_type type : { GGML_TYPE_F16, GGML_TYPE_Q8_0 }) {
        // the block threshold and its neighbours: 62 blocks (496 tokens) take pfkeep, 64 blocks (497 to 512 tokens) and more take pfslice, also with an odd number of output tiles
        for (int64_t n_tok : { MIN_TOKENS - 24, MIN_TOKENS - 16, MIN_TOKENS - 15, MIN_TOKENS - 8, MIN_TOKENS - 1, MIN_TOKENS, MIN_TOKENS + 1, MIN_TOKENS + 8, MIN_TOKENS + 9, MIN_TOKENS + 16 }) {
            cases.push_back({ 8, 4096, 2552 + n_tok, n_tok, 2, 1, type, false, false });
        }
        // full and partial ubatches at two depths, in position order: the output tiles of a block stop at different K/V tiles
        for (int64_t n_tok : { 1024, 1020, 1016, 1009, 1008, 768, 700 }) {
            cases.push_back({ 8,  8192,  6200 + n_tok, n_tok, 2, 1, type, false, false });
        }
        cases.push_back({ 8, 32768, 32768, 1024, 2, 1, type, false, false });
        cases.push_back({ 8, 32768, 32700,  640, 2, 1, type, true,  false });
        cases.push_back({ 8, 104960, 104791, type == GGML_TYPE_F16 ? 1024 : 1012, 2, 1, type, false, false });
        // shuffled lists with padding rows
        cases.push_back({ 8,  4096,  3999, 1024, 2, 1, type, true, false });
        cases.push_back({ 8,  8192,  8100,  520, 2, 1, type, true, false });
        // short lists take pfkeep: an empty context (the list is the batch) and a list one step below the row threshold
        cases.push_back({ 8,  1024,  1024, 1024, 2, 1, type, false, false });
        cases.push_back({ 8,   768,   600,  600, 2, 1, type, false, false });
        cases.push_back({ 8, MIN_ROWS - 256, MIN_ROWS - 256, 1024, 2, 1, type, false, false });
        cases.push_back({ 8, MIN_ROWS,       MIN_ROWS,       1024, 2, 1, type, false, false });
        // two sequences in a ubatch take pfkeep
        cases.push_back({ 8,  4096,  3999,  512, 2, 2, type, true,  false });
        cases.push_back({ 8,  8192,  7000, 1024, 2, 2, type, false, false });
        // 1, 3 and 4 KV heads: with 1000, 330 and 240 tokens they have 63, 63 and 60 blocks and take pfkeep
        cases.push_back({ 8,  4096,  4000, 1024, 1, 1, type, true,  false });
        cases.push_back({ 8,  4096,  4000, 1000, 1, 1, type, true,  false });
        cases.push_back({ 8,  4096,  3992,  528, 3, 1, type, false, false });
        cases.push_back({ 8,  4096,  3992,  330, 3, 1, type, false, false });
        cases.push_back({ 8,  8192,  8100,  512, 4, 1, type, true,  false });
        cases.push_back({ 8,  8192,  8100,  240, 4, 1, type, true,  false });
        // special values
        cases.push_back({ 8,  8192,  7960, 1024, 2, 1, type, false, true });
        cases.push_back({ 8,  8192,  7960,  528, 2, 1, type, true,  true });
        cases.push_back({ 8, 32768, 32000, 1020, 2, 1, type, false, true });
        // small batches: pfkeep, or qwen35moe.fa8q8 for Q8_0 with up to 8 tokens
        for (int64_t n_tok : { 8, 40, 64, 256 }) {
            cases.push_back({ 8, 4096, 4000, n_tok, 2, 1, type, true, false });
        }
        // GQA4 pairs F16 rows only.
        cases.push_back({ 4, 4096, 4000, 1024, 4, 1, type, true, false });
        cases.push_back({ 4, 4096, 4000,  512, 4, 1, type, false, false });
    }
    for (int64_t q : {65, 96, 97, 209, 225, 417, 449, 480, 481, 513, 1001}) {
        cases.push_back({ 4, 4096, 3900, q, 4, 1, GGML_TYPE_F16, true, false });
    }
    cases.push_back({ 4, 3840, 3800, 512, 4, 1, GGML_TYPE_F16, false, false });
    cases.push_back({ 4, 4096, 4000, 512, 4, 2, GGML_TYPE_F16, false, false });
    cases.push_back({ 4, 8704, 8704, 512, 4, 1, GGML_TYPE_F16, false, false, 4 });
    cases.push_back({ 4, 9216, 8999, 1024, 4, 1, GGML_TYPE_F16, true, false });
    cases.push_back({ 4, 8192, 7960, 1024, 2, 1, GGML_TYPE_F16, false, true });
    // replay: the same graph 4 times, a full ubatch in position order and a partial one with an odd number of output tiles on a shuffled list
    for (ggml_type type : { GGML_TYPE_F16, GGML_TYPE_Q8_0 }) {
        cases.push_back({ 8, 8192, 7224, 1024, 2, 1, type, false, false, 4 });
        cases.push_back({ 8, 4096, 3999, 1000, 2, 1, type, true,  false, 4 });
    }
    return cases;
}

static int test_plan(const char * dir) {
    check(fa_ref_dir_ok(dir), "absolute library directory");
    check(setenv("GGML_KPERF_TRACE", "qwen35.fagqa,qwen35.fagqa4,qwen35.pfqpre,qwen35.pfslice,qwen35.pfplan,qwen35moe.pfqpre,qwen35moe.pfkeep,qwen35moe.pfslice", 1) == 0, "trace");
    check(ggml_kperf_on(GGML_KPERF_QWEN35_PFVALU) && ggml_kperf_on(GGML_KPERF_QWEN35MOE_PFSLICE), "base entries off");
    ggml_log_set(log_callback, nullptr);
    ggml_backend_load_all_from_path(dir);

    std::vector<fa_case> cases;
    // Preserve the small grids. Above 64 check both ends of every 16-query band.
    for (int q = 1; q <= 1024; ++q) {
        if (q <= 64 || q % 16 <= 1 || q == 663) {
            const int used = 8192 + q;
            cases.push_back({ 4, (used+255)/256*256, used, q, 4, 1, GGML_TYPE_F16, false, false, 3 });
        }
    }
    for (int q : {97, 209, 225, 417, 449, 481, 513, 1025, 2048}) {
        cases.push_back({ 4, 3840, 3800, q, 4, 1, GGML_TYPE_F16, false, false, 3, false, false, 512 });
        cases.push_back({ 4, 4096, 3901, q, 4, 1, GGML_TYPE_F16, false, false, 3, false, false, 512 });
        cases.push_back({ 4, 4096, 3901, q, 4, 1, GGML_TYPE_F16, false, false, 3, true });
        cases.push_back({ 4, 4096, 3901, q, 4, 1, GGML_TYPE_F16, false, false, 3, false, true });
        cases.push_back({ 4, 4096, 3901, q, 4, 1, GGML_TYPE_F16, true, q >= 225, 3 });
        cases.push_back({ 4, 4096, 3901, q, 4, 1, GGML_TYPE_Q8_0, true, false, 3 });
        cases.push_back({ 4, 4096, 3901, q, 4, 2, GGML_TYPE_F16, false, false, 3 });
        cases.push_back({ 4, 4096, 3901, q, 3, 1, GGML_TYPE_F16, false, false, 3 });
        cases.push_back({ 8, 4096, 3901, q, 2, 1, GGML_TYPE_F16, false, false, 3 });
    }
    uint64_t hash = 0xcbf29ce484222325ull;
    for (size_t i = 0; i < cases.size(); ++i) {
        const fa_case & fc = cases[i];
        ggml_backend_t hip = ggml_backend_init_by_name("ROCm0", nullptr);
        check(hip && takes_op(hip, fc), "plan case support");
        const int p0 = g_pre, k0 = g_keep, s0 = g_slice, a0 = g_plan, o0 = g_one, f0 = g_few;
        g_expected_path = want_plan(fc);
        g_expected_prefix = g_expected_path == 4 ? int((fc.n_tok-1)/16 - 2)*16 : 0;
        run_case(hip, fc, uint32_t(8000 + i), &hash);
        const bool pre = fc.n_tok > 8 && (fc.gqa == 8 || ggml_kperf_on(GGML_KPERF_QWEN35_PFQPRE));
        const bool slice = (fc.gqa == 8 || ggml_kperf_on(GGML_KPERF_QWEN35_PFSLICE)) && want_slice(fc);
        check(g_one - o0 == 2*(fc.n_tok == 1) && g_few - f0 == 2*(fc.n_tok >= 2 && fc.n_tok <= 8), "small grid dispatch");
        check(g_pre - p0 == 2*pre && g_keep - k0 == 2*want_keep(fc), "base dispatch");
        check(g_plan - a0 == 2*(g_expected_path != 0) && g_slice - s0 == 2*slice, "plan dispatch");
        check(g_unused == 0 && g_rerun == 0, "occupancy or replay mismatch");
        ggml_backend_free(hip);
    }
    std::printf("PASS plan cases=%zu one=%d few=%d pre=%d keep=%d pair=%d plan=%d hash=%016llx\n",
        cases.size(), g_one, g_few, g_pre, g_keep, g_slice, g_plan, (unsigned long long) hash);
    return 0;
}

int main(int argc, char ** argv) {
    if (argc == 3 && std::strcmp(argv[2], "--plan") == 0) {
        return test_plan(argv[1]);
    }
    // ABS_LIBDIR [--preflight]; "ABS_LIBDIR --ref entry|fa-ref FILE" is a reference run that the fixture starts
    const bool preflight = argc == 3 && std::strcmp(argv[2], "--preflight") == 0;
    const bool ref       = argc == 5 && std::strcmp(argv[2], "--ref") == 0;
    const bool ref_fa    = ref && std::strcmp(argv[3], "fa-ref") == 0;
    if ((argc != 2 && !preflight && !(ref && (ref_fa || std::strcmp(argv[3], "entry") == 0))) || !fa_ref_dir_ok(argv[1])) {
        return fa_ref_usage("q35moe-hip-pfslice ABS_LIBDIR [--preflight|--plan]");
    }
    if (preflight) {
        return fa_ref_setup({}) ? 0 : 2;
    }
    setenv("GGML_KPERF_TRACE", "qwen35.pfslice,qwen35moe.pfslice,qwen35moe.pfkeep", 1);
    if (ref_fa && !fa_ref_setup({})) {
        return 2;
    }
    const bool on = ggml_kperf_on(GGML_KPERF_QWEN35MOE_PFSLICE);
    const bool on4 = ggml_kperf_on(GGML_KPERF_QWEN35_PFSLICE);
    check(ref ? !on4 : on4, "unexpected qwen35.pfslice state");
    check(ref ? !on : on, ref ? "the reference runs must have qwen35moe.pfslice off" : "qwen35moe.pfslice is off (GGML_KPERF_OFF)");
    check(ref_fa || (ggml_kperf_on(GGML_KPERF_QWEN35MOE_PFKEEP) && ggml_kperf_on(GGML_KPERF_QWEN35MOE_FA8Q8)), "qwen35moe.pfkeep or qwen35moe.fa8q8 is off (GGML_KPERF_OFF)");

    ggml_log_set(log_callback, nullptr);
    ggml_backend_load_all_from_path(argv[1]);
    ggml_backend_t hip = ggml_backend_init_by_name("ROCm0", nullptr);
    check(hip != nullptr, "backend ROCm0");
    const std::vector<fa_case> cases = make_cases();
    int n_want_slice = 0;
    int n_want_keep  = 0;
    int n_replay     = 0; // computes that must be replays, of ops that take pfslice
    for (const fa_case & fc : cases) {
        n_want_slice += want_slice(fc)*want_lines(fc);
        n_want_keep  += want_keep(fc)*want_lines(fc);
        n_replay     += want_slice(fc)*(fc.n_run - want_lines(fc));
    }

    if (ref) {
        // the kernels without the entry: all results to the file, then the numbers of hits and of "not used" lines
        FILE * f = std::fopen(argv[4], "wb");
        check(f != nullptr, "reference file");
        for (size_t i = 0; i < cases.size(); ++i) {
            const std::vector<float> res = run_case(hip, cases[i], uint32_t(9000 + i));
            check(std::fwrite(res.data(), sizeof(float), res.size(), f) == res.size(), "write");
        }
        const int counts[4] = { g_slice, g_keep, g_unused, g_rerun };
        check(std::fwrite(counts, sizeof(counts), 1, f) == 1, "write");
        std::fclose(f);
        // the counts of this run alone are checked here: a failed one stops the fixture at this run (exit 1), so a reference run after it
        // that stops in its preflight (exit 2) cannot hide it
        check(g_rerun == 0, "the computes of a case differ (replay)");
        check(g_slice == 0 && g_keep == (ref_fa ? 0 : n_want_keep), ref_fa ? "the run with the FA entries off took pfslice or pfkeep" :
            "the run with qwen35moe.pfslice off took pfslice, or did not take pfkeep for each op");
        check(ref_fa || g_unused == 0, "a prefill kernel is not used (occupancy)");
        ggml_backend_free(hip);
        return 0;
    }

    // the reference runs first (a reference setup that is not valid stops the fixture before any check): the same cases with the entry
    // off, and with the FA entries off
    std::vector<FILE *> refs;
    for (const char * mode : { "entry", "fa-ref" }) {
        if (std::strcmp(mode, "fa-ref") == 0) {
            fa_ref_set_off();
        } else {
            setenv("GGML_KPERF_OFF", "qwen35.pfslice,qwen35moe.pfslice", 1);
        }
        FILE * f = nullptr;
        const int rc = fa_ref_run("q35moe-hip-pfslice", argv[1], mode, &f);
        if (rc != 0) {
            return rc; // 1: the reference run failed; 2: invalid setup, the runs before it passed their own checks and no check has run here
        }
        refs.push_back(f);
    }

    ggml_backend_t cpu = ggml_backend_init_by_name("CPU", nullptr);
    check(cpu != nullptr, "backend CPU");
    std::vector<std::vector<float>> got(cases.size());
    std::vector<int> hs(cases.size()), hk(cases.size()), rr(cases.size());
    long n_hit_bad = 0;
    int  n_cpu_slice = 0; // cases with a CPU reference that took pfslice
    double worst = 0.0;
    for (size_t i = 0; i < cases.size(); ++i) {
        const int s0 = g_slice, k0 = g_keep, r0 = g_rerun;
        got[i] = run_case(hip, cases[i], uint32_t(9000 + i));
        hs[i] = g_slice - s0;
        hk[i] = g_keep - k0;
        rr[i] = g_rerun - r0;
        n_hit_bad += hs[i] != want_slice(cases[i])*want_lines(cases[i]) || hk[i] != want_keep(cases[i])*want_lines(cases[i]);
        if (is_cpu_case(cases[i])) {
            n_cpu_slice += hs[i] > 0;
            const std::vector<float> c = run_case(cpu, cases[i], uint32_t(9000 + i));
            double num = 0.0, den = 0.0;
            for (size_t j = 0; j < c.size(); ++j) {
                num += (got[i][j] - c[j])*(got[i][j] - c[j]);
                den += c[j]*c[j];
            }
            worst = std::max(worst, num/std::max(den, 1e-30));
        }
    }

    long n_diff = 0;
    long n_special_nonfinite = 0;
    long n_special_mixed     = 0; // cases with special values that have finite outputs too
    uint64_t hash = 0xcbf29ce484222325ull;
    for (size_t i = 0; i < cases.size(); ++i) {
        const fa_case & fc = cases[i];
        long diff[2] = { 0, 0 };
        for (size_t r = 0; r < refs.size(); ++r) {
            std::vector<float> want(got[i].size());
            check(std::fread(want.data(), sizeof(float), want.size(), refs[r]) == want.size(), "read");
            for (size_t j = 0; j < want.size(); ++j) {
                diff[r] += std::memcmp(&want[j], &got[i][j], sizeof(float)) != 0;
            }
        }
        long n_nonfinite = 0;
        for (size_t j = 0; j < got[i].size(); ++j) {
            n_nonfinite += !std::isfinite(got[i][j]);
        }
        for (size_t j = 0; j < got[i].size()*sizeof(float); ++j) {
            hash = (hash ^ ((const unsigned char *) got[i].data())[j])*0x100000001b3ull;
        }
        std::printf("gqa %lld %-4s list %6lld (%6lld cells, %s%s), %4lld tokens, %lld KV heads, %lld sequences, %d computes, pfslice %d (expected %d), pfkeep %d (expected %d): %ld/%zu values differ (entry off), %ld/%zu (FA entries off), %d/%zu (between the computes), %ld not finite\n",
            (long long) fc.gqa, ggml_type_name(fc.type), (long long) fc.n_kv, (long long) fc.n_used, fc.shuffle ? "shuffled" : "in order", fc.special ? ", special values" : "",
            (long long) fc.n_tok, (long long) fc.nh, (long long) fc.n_seq, fc.n_run, hs[i], want_slice(fc)*want_lines(fc), hk[i], want_keep(fc)*want_lines(fc),
            diff[0], got[i].size(), diff[1], got[i].size(), rr[i], got[i].size()*size_t(fc.n_run - 1), n_nonfinite);
        n_diff += diff[0] + diff[1] + (fc.special ? 0 : n_nonfinite);
        if (fc.special) {
            // some outputs must be not finite, otherwise the case does not test what it says; with a shuffled list every token reads the special cells
            check(n_nonfinite > 0, "a case with special values has only finite outputs");
            n_special_nonfinite += n_nonfinite;
            n_special_mixed     += n_nonfinite < long(got[i].size());
        }
    }
    int ref_counts[2][4] = { { -1, -1, -1, -1 }, { -1, -1, -1, -1 } };
    for (size_t r = 0; r < refs.size(); ++r) {
        check(std::fread(ref_counts[r], sizeof(ref_counts[r]), 1, refs[r]) == 1, "read");
        check(std::fgetc(refs[r]) == EOF, "a reference file has more data than the cases");
        std::fclose(refs[r]);
    }

    // a list of 4160 rows passes the guards of the candidate row, but the device only takes lists of a multiple of 256 rows: the kernel always gets the mask scan
    const fa_case c4096 = { 8, 4096, 4096, 512, 2, 1, GGML_TYPE_F16, false, false };
    const fa_case c4160 = { 8, 4160, 4160, 512, 2, 1, GGML_TYPE_F16, false, false };
    const bool takes_4096 = takes_op(hip, c4096);
    const bool takes_4160 = takes_op(hip, c4160);
    const fa_case gqa4_4160 = { 4, 4160, 4160, 512, 4, 1, GGML_TYPE_F16, false, false };
    check(!takes_op(hip, gqa4_4160), "GQA4 accepts an unaligned list without a mask scan");
    std::printf("hash %016llx, pfslice lines %d of %d, pfkeep lines %d of %d (reference runs: pfslice %d / %d, pfkeep %d / %d), not used lines %d (reference runs %d / %d), "
        "%d replayed computes of pfslice ops, %d values differ between the computes of a case (reference runs %d / %d), "
        "%ld values not finite in the cases with special values (%ld of them with finite values too), worst cpu nmse %.2e (%d of the cpu cases took pfslice), "
        "the device takes a list of 4096 rows: %d, of 4160 rows: %d\n",
        (unsigned long long) hash, g_slice, n_want_slice, g_keep, n_want_keep, ref_counts[0][0], ref_counts[1][0], ref_counts[0][1], ref_counts[1][1],
        g_unused, ref_counts[0][2], ref_counts[1][2], n_replay, g_rerun, ref_counts[0][3], ref_counts[1][3], n_special_nonfinite, n_special_mixed, worst, n_cpu_slice,
        int(takes_4096), int(takes_4160));
    check(n_hit_bad == 0, "an op did not take pfslice or pfkeep as expected, or a third compute was not a replay");
    check(n_replay >= 8, "fewer than 8 replayed computes of pfslice ops");
    check(g_rerun == 0, "the computes of a case differ (replay)");
    check(n_cpu_slice >= 2, "fewer than 2 cases with a CPU reference took pfslice");
    check(takes_4096 && !takes_4160, "the device takes a row list that is not a multiple of 256 rows (no mask scan), or not one of 4096 rows");
    check(g_unused == 0, "a prefill kernel is not used (occupancy)");
    check(n_diff == 0, "pfslice is not bit-exact");
    check(n_special_mixed >= 4, "fewer than 4 cases with special values have finite and other outputs");
    check(worst < 5e-4, "cpu reference error above 5e-4");
    std::printf("PASS bit-exact qwen35moe.pfslice, %zu cases\n", cases.size());
    ggml_backend_free(cpu);
    ggml_backend_free(hip);
    return 0;
}
