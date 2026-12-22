// Standalone GPU fixture for hip.topk_rows (ggml_top_k of a few long F32 rows on gfx1103).
// By default the process runs every case with the entry on and starts itself again with GGML_KPERF_OFF=hip.topk_rows for the stock op.
// Checks per row, against a CPU model of the stock radix path (threshold = k-th largest ordered key, rank = its ties to take):
//   new path : all k slots equal the model: the keys above the threshold in column order, then the first rank ties in column order
//   stock op : its tie slots [k - rank, k) equal the model, its first k - rank slots are the same set (stock writes them in atomic order;
//              up to 1024 columns the stock op is the bitonic argsort, which writes them in descending order: the same set by its
//              TOP_K order, ties by the lower column)
//   shift    : the rows of a GEN_SHIFT case hold one row of values at other column offsets, -inf around it (the pools of a
//              sequence after the pools of the sequences with lower ids in a ubatch): every row must pick the same values
//   guards   : shapes outside the entry do not take it; GGML_KPERF_TRACE counts the launches
//              (the stock run has the trace on too and must have none)
//   hip-topk-rows BACKEND_DIR [--check-long | [--bench [--cold]] [--rows FILE]]
//   --check-long: check the long synthetic cases in this process only, with trace
//   --rows FILE: the cases are records of int64 ncols, nrows, k, then ncols*nrows F32 values (e.g. indexer scores of a model run)
//   --bench    : time per op of stock and new path on a grid of shapes (and the records of --rows); --cold evicts the input from L2 first
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-kperf.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <vector>

#include <sys/wait.h>
#include <unistd.h>

enum gen_mode {
    GEN_UNIFORM,     // [0, 10)
    GEN_QWEN4,       // rectified head sums: 60% exact 0, the rest exponential, the last pools -inf
    GEN_QUANT,       // 8 levels: many ties at the k-th value
    GEN_ZERO,        // all +0.0: every value ties
    GEN_FEW_FINITE,  // 300 finite values, the rest -inf: the k-th value is -inf
    GEN_SIGNED_ZERO, // +0.0, -0.0 and a few positives: -0.0 sorts below +0.0
    GEN_NORMAL,      // N(0, 3): negative values
    GEN_SPECIAL,     // NaN of both signs, +-inf, denormals, +-0, normal values
    GEN_NEG_NAN_ALL, // all 0xFFFFFFFF (negative NaN): the smallest key, equal to the key of a padding cell
    GEN_ASC,         // ascending: the top values sit in the last warps
    GEN_DESC,        // descending: the top values sit in the first warp
    GEN_OUTLIER,     // [0, 10) and a few 1e30: the k-th value is far below the top byte of the largest (the LDS count of pass 0)
    GEN_NEGATIVE,    // (-10, -1]: negative keys only
    GEN_SHIFT,       // one row of 480 positives and 120 zeros (the k-th value of k = 512 ties) at different offsets, -inf around it
    GEN_MIXED,       // row r takes the mode r % GEN_SHIFT
    GEN_CROSS_TIES,  // 384 positives and 160 +0.0 across four segments, -0.0 elsewhere
};

struct test_case {
    const char * name;
    int64_t      ncols;
    int64_t      nrows;
    int64_t      k;
    gen_mode     gen;
    uint32_t     seed;
    bool         fast; // inside the guards of hip.topk_rows
};

static uint32_t ordered_key(float v) {
    uint32_t bits;
    std::memcpy(&bits, &v, 4);
    const uint32_t mask = (uint32_t) (-(int32_t) (bits >> 31)) | 0x80000000U;
    return bits ^ mask;
}

static float from_bits(uint32_t b) {
    float f;
    std::memcpy(&f, &b, 4);
    return f;
}

static const int64_t SHIFT_N = 600;

static int64_t shift_p0(int64_t ncols, int64_t r) {
    if (ncols > 65536) {
        // Straddle each split and put the last row flush with the end of the input.
        const int64_t offsets[] = { 0, ncols / 4 - 40, ncols / 2 - 320, 3 * ncols / 4 - 530, ncols / 2 + 64, ncols - SHIFT_N };
        return offsets[r % 6];
    }
    static const int64_t offsets[] = { 0, 10, 64, 320, 375, 423 };
    return std::min(offsets[r % 6], ncols - SHIFT_N);
}

static void fill_row(float * x, int64_t n, gen_mode gen, std::mt19937 & rng) {
    std::uniform_real_distribution<float> u01(0.0f, 1.0f);
    switch (gen) {
        case GEN_UNIFORM:
            for (int64_t i = 0; i < n; ++i) x[i] = 10.0f * u01(rng);
            break;
        case GEN_QWEN4: {
            std::exponential_distribution<float> ex(0.7f);
            for (int64_t i = 0; i < n; ++i) x[i] = u01(rng) < 0.6f ? 0.0f : ex(rng);
            for (int64_t i = std::max<int64_t>(0, n - 3); i < n; ++i) x[i] = -INFINITY;
        } break;
        case GEN_QUANT:
            for (int64_t i = 0; i < n; ++i) x[i] = std::floor(8.0f * u01(rng)) / 8.0f;
            break;
        case GEN_ZERO:
            for (int64_t i = 0; i < n; ++i) x[i] = 0.0f;
            break;
        case GEN_FEW_FINITE: {
            for (int64_t i = 0; i < n; ++i) x[i] = -INFINITY;
            std::uniform_int_distribution<int64_t> pos(0, n - 1);
            for (int i = 0; i < 300; ++i) x[pos(rng)] = u01(rng);
        } break;
        case GEN_SIGNED_ZERO:
            for (int64_t i = 0; i < n; ++i) {
                const float r = u01(rng);
                x[i] = r < 0.45f ? 0.0f : r < 0.9f ? -0.0f : r;
            }
            break;
        case GEN_NORMAL: {
            std::normal_distribution<float> nd(0.0f, 3.0f);
            for (int64_t i = 0; i < n; ++i) x[i] = nd(rng);
        } break;
        case GEN_SPECIAL: {
            const float sp[] = { from_bits(0x7FC00000u), from_bits(0xFFC00000u), from_bits(0x7F800001u), from_bits(0xFFFFFFFFu),
                INFINITY, -INFINITY, from_bits(0x00000001u), from_bits(0x80000001u), 0.0f, -0.0f, 1.0f, -1.0f,
                std::numeric_limits<float>::max(), -std::numeric_limits<float>::max() };
            std::uniform_int_distribution<int> pick(0, (int) (sizeof(sp)/sizeof(sp[0])) - 1);
            for (int64_t i = 0; i < n; ++i) x[i] = u01(rng) < 0.3f ? sp[pick(rng)] : 4.0f * u01(rng) - 2.0f;
        } break;
        case GEN_NEG_NAN_ALL:
            for (int64_t i = 0; i < n; ++i) x[i] = from_bits(0xFFFFFFFFu);
            break;
        case GEN_ASC:
            for (int64_t i = 0; i < n; ++i) x[i] = (float) i * 0.25f;
            break;
        case GEN_DESC:
            for (int64_t i = 0; i < n; ++i) x[i] = (float) (n - i) * 0.25f;
            break;
        case GEN_OUTLIER: {
            for (int64_t i = 0; i < n; ++i) x[i] = 10.0f * u01(rng);
            std::uniform_int_distribution<int64_t> pos(0, n - 1);
            for (int i = 0; i < 5; ++i) x[pos(rng)] = 1e30f;
        } break;
        case GEN_NEGATIVE:
            for (int64_t i = 0; i < n; ++i) x[i] = -1.0f - 9.0f * u01(rng);
            break;
        case GEN_CROSS_TIES:
            GGML_ASSERT(n >= 4 * 136);
            std::fill(x, x + n, -0.0f);
            for (int i = 0; i < 4; ++i) {
                float * mid = x + (2 * i + 1) * n / 8;
                std::fill(mid - 68, mid - 28, 0.0f);
                std::fill(mid - 28, mid + 68, float(4 - i));
            }
            break;
        case GEN_SHIFT:
        case GEN_MIXED:
            break;
    }
}

// the stock radix path as a contract: keys above the k-th largest key, then the lowest columns that tie with it
static std::vector<int32_t> model_row(const float * x, int64_t n, int64_t k, int64_t * n_gt_out) {
    std::vector<uint32_t> keys(n);
    for (int64_t i = 0; i < n; ++i) keys[i] = ordered_key(x[i]);
    std::vector<uint32_t> tmp = keys;
    std::nth_element(tmp.begin(), tmp.begin() + (k - 1), tmp.end(), std::greater<uint32_t>());
    const uint32_t thr = tmp[k - 1];
    std::vector<int32_t> out;
    for (int64_t i = 0; i < n; ++i) if (keys[i] > thr) out.push_back((int32_t) i);
    *n_gt_out = (int64_t) out.size();
    for (int64_t i = 0; i < n && (int64_t) out.size() < k; ++i) if (keys[i] == thr) out.push_back((int32_t) i);
    return out;
}

// The stock op writes the prefix in atomic order. The tie suffix must match for both paths.
static int64_t check_row(const int32_t * got, const std::vector<int32_t> & ref, int64_t n_gt, bool exact) {
    int64_t bad = 0;
    for (int64_t i = 0; i < (int64_t) ref.size(); ++i) {
        bad += (exact || i >= n_gt) && got[i] != ref[i];
    }
    std::vector<int32_t> prefix(got, got + n_gt);
    std::sort(prefix.begin(), prefix.end());
    bad += !std::equal(prefix.begin(), prefix.end(), ref.begin());
    return bad;
}

static ggml_backend_t open_hip(const char * search_dir) {
    ggml_backend_load_all_from_path(search_dir);
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        const auto type = ggml_backend_dev_type(dev);
        if (type == GGML_BACKEND_DEVICE_TYPE_GPU || type == GGML_BACKEND_DEVICE_TYPE_IGPU) {
            return ggml_backend_dev_init(dev, nullptr);
        }
    }
    return nullptr;
}

static int g_hits = 0;
static int g_vpt  = 0;

static void log_cb(ggml_log_level level, const char * text, void * user) {
    (void) user;
    if (std::strstr(text, "HIP_TOPK_ROWS_HIT")) {
        g_hits++;
        const char * vpt = std::strstr(text, " vpt=");
        if (vpt) {
            g_vpt = std::atoi(vpt + 5);
        }
        return;
    }
    if (level >= GGML_LOG_LEVEL_WARN) {
        fputs(text, stderr);
    }
}

static std::vector<float> make_input(const test_case & tc) {
    std::vector<float> x(tc.ncols * tc.nrows);
    std::mt19937 rng(tc.seed);
    if (tc.gen == GEN_SHIFT) {
        std::uniform_real_distribution<float> u(0.01f, 5.0f);
        std::vector<float> base(SHIFT_N, 0.0f);
        for (int64_t i = 0; i < 480; ++i) base[i] = u(rng);
        std::shuffle(base.begin(), base.end(), rng);
        for (int64_t r = 0; r < tc.nrows; ++r) {
            float * row = x.data() + r * tc.ncols;
            std::fill(row, row + tc.ncols, -INFINITY);
            std::copy(base.begin(), base.end(), row + shift_p0(tc.ncols, r));
        }
        return x;
    }
    for (int64_t r = 0; r < tc.nrows; ++r) {
        const gen_mode g = tc.gen == GEN_MIXED ? (gen_mode) (r % GEN_SHIFT) : tc.gen;
        fill_row(x.data() + r * tc.ncols, tc.ncols, g, rng);
    }
    return x;
}

// n_rep top_k nodes of the same input; returns the output of the first one
// --cold: before each op a scale of 8 MiB in place evicts the input from L2 (in the model the indexer writes the
// scores while it streams the pooled keys); the time of the scales alone is taken off
static bool g_cold = false;

static double graph_us(ggml_backend_t backend, ggml_cgraph * gf, int n_iter) {
    std::vector<double> t;
    for (int it = 0; it < n_iter; ++it) {
        const auto t0 = std::chrono::steady_clock::now();
        GGML_ASSERT(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS);
        const auto t1 = std::chrono::steady_clock::now();
        t.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
    }
    std::sort(t.begin(), t.end());
    return t[t.size() / 2];
}

static std::vector<int32_t> run_top_k(ggml_backend_t backend, const test_case & tc, const std::vector<float> & x, int n_rep, int n_iter, double * us_per_op) {
    const bool cold = g_cold && us_per_op;
    ggml_init_params p = { ggml_tensor_overhead() * (3 * n_rep + 8) + 2 * ggml_graph_overhead_custom(2 * n_rep + 8, false), nullptr, true };
    ggml_context * ctx = ggml_init(p);
    ggml_tensor * src   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, tc.ncols, tc.nrows);
    ggml_tensor * flush = cold ? ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 2 << 20) : nullptr;
    ggml_cgraph * gf = ggml_new_graph_custom(ctx, 2 * n_rep + 8, false);
    ggml_cgraph * gs = ggml_new_graph_custom(ctx, 2 * n_rep + 8, false);
    std::vector<ggml_tensor *> outs;
    for (int i = 0; i < n_rep; ++i) {
        if (cold) {
            ggml_build_forward_expand(gf, ggml_scale_inplace(ctx, flush, 1.0f));
            ggml_build_forward_expand(gs, ggml_scale_inplace(ctx, flush, 1.0f));
        }
        outs.push_back(ggml_top_k(ctx, src, (int) tc.k));
        ggml_build_forward_expand(gf, outs.back());
    }
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    GGML_ASSERT(buf);
    ggml_backend_tensor_set(src, x.data(), 0, ggml_nbytes(src));
    ggml_backend_tensor_memset(outs[0], 0xff, 0, ggml_nbytes(outs[0]));
    if (cold) {
        std::vector<float> zero(ggml_nelements(flush), 0.0f);
        ggml_backend_tensor_set(flush, zero.data(), 0, ggml_nbytes(flush));
    }

    GGML_ASSERT(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS);
    if (us_per_op) {
        // Do not let the warmup output stand in for the timed result.
        ggml_backend_tensor_memset(outs[0], 0xff, 0, ggml_nbytes(outs[0]));
        ggml_backend_synchronize(backend);
        double us = graph_us(backend, gf, n_iter);
        if (cold) {
            GGML_ASSERT(ggml_backend_graph_compute(backend, gs) == GGML_STATUS_SUCCESS);
            us -= graph_us(backend, gs, n_iter);
        }
        *us_per_op = us / n_rep;
    }

    std::vector<int32_t> out(tc.k * tc.nrows);
    ggml_backend_tensor_get(outs[0], out.data(), 0, ggml_nbytes(outs[0]));
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return out;
}

static const test_case CASES[] = {
    { "uniform_50240_T1",       50240, 1,  512, GEN_UNIFORM,     11, true  },
    { "uniform_50240_T4",       50240, 4,  512, GEN_UNIFORM,     12, true  },
    { "uniform_65536_T2",       65536, 2,  512, GEN_UNIFORM,     13, true  },
    { "uniform_1025_T1",         1025, 1,  512, GEN_UNIFORM,     14, true  },
    { "uniform_1033_T3",         1033, 3,  512, GEN_UNIFORM,     15, true  },
    { "qwen4_50240_T1",         50240, 1,  512, GEN_QWEN4,       16, true  },
    { "qwen4_26240_T4",         26240, 4,  512, GEN_QWEN4,       17, true  },
    { "qwen4_4100_T2",           4100, 2,  512, GEN_QWEN4,       18, true  },
    { "quant_ties_26240_T2",    26240, 2,  512, GEN_QUANT,       19, true  },
    { "quant_ties_8193_T1",      8193, 1,  700, GEN_QUANT,       20, true  },
    { "all_zero_50240_T1",      50240, 1,  512, GEN_ZERO,        21, true  },
    { "few_finite_8192_T2",      8192, 2,  512, GEN_FEW_FINITE,  22, true  },
    { "few_finite_50241_T1",    50241, 1,  512, GEN_FEW_FINITE,  23, true  },
    { "signed_zero_33000_T3",   33000, 3,  512, GEN_SIGNED_ZERO, 24, true  },
    { "normal_33000_T4",        33000, 4,  512, GEN_NORMAL,      25, true  },
    { "special_20000_T2",       20000, 2,  512, GEN_SPECIAL,     26, true  },
    { "neg_nan_1030_T1",         1030, 1,  512, GEN_NEG_NAN_ALL, 27, true  },
    { "neg_nan_40000_T1",       40000, 1, 1000, GEN_NEG_NAN_ALL, 28, true  },
    { "ascending_50240_T1",     50240, 1,  512, GEN_ASC,         29, true  },
    { "descending_50240_T1",    50240, 1,  512, GEN_DESC,        30, true  },
    { "outlier_50240_T2",       50240, 2,  512, GEN_OUTLIER,     40, true  },
    { "negative_26240_T1",      26240, 1,  512, GEN_NEGATIVE,    41, true  },
    { "k1_50240_T2",            50240, 2,    1, GEN_UNIFORM,     31, true  },
    { "k_eq_n_2000_T1",          2000, 1, 2000, GEN_QUANT,       32, true  },
    { "k1024_30000_T1",         30000, 1, 1024, GEN_QWEN4,       33, true  },
    { "k4096_65536_T1",         65536, 1, 4096, GEN_QWEN4,       34, true  },
    { "mixed_50240_T8",         50240, 8,  512, GEN_MIXED,       35, true  },
    { "mixed_12345_T5",         12345, 5,  333, GEN_MIXED,       36, true  },
    // up to 1024 columns: the bitonic argsort of the stock op (QSA rows of 513 to 1023 pools), checked against the same model
    { "bitonic_qwen4_832_T4",     832, 4,  512, GEN_QWEN4,       50, false },
    { "bitonic_qwen4_1024_T1024",1024, 1024, 512, GEN_QWEN4,     51, false },
    { "bitonic_quant_1000_T3",   1000, 3,  512, GEN_QUANT,       52, false },
    { "bitonic_signed_zero_640", 640,  2,  512, GEN_SIGNED_ZERO, 53, false },
    { "bitonic_special_1000_T2", 1000, 2,  512, GEN_SPECIAL,     54, false },
    { "bitonic_neg_nan_700_T1",   700, 1,  512, GEN_NEG_NAN_ALL, 55, false },
    { "bitonic_zero_700_T1",      700, 1,  512, GEN_ZERO,        56, false },
    { "bitonic_few_finite_900",   900, 2,  512, GEN_FEW_FINITE,  57, false },
    { "bitonic_mixed_1000_T13",  1000, 13, 333, GEN_MIXED,       58, false },
    { "shift_1024_T6",           1024, 6,  512, GEN_SHIFT,       59, false },
    { "shift_1100_T6",           1100, 6,  512, GEN_SHIFT,       60, true  },
    { "shift_4096_T12",          4096, 12, 512, GEN_SHIFT,       61, false },
    { "guard_ncols_1024",        1024, 2,  512, GEN_QWEN4,       37, false },
    { "guard_nrows_9",           4100, 9,  512, GEN_QWEN4,       39, false },
};

static const test_case LONG_CASES[] = {
    { "direct_65536_T4",         65536, 4,  512, GEN_QWEN4,       62, true  },
    { "qwen4_65537_T1",          65537, 1,  512, GEN_QWEN4,       38, true  },
    { "qwen4_66624_T4",          66624, 4,  512, GEN_QWEN4,       63, true  },
    { "qwen4_130880_T4",        130880, 4,  512, GEN_QWEN4,       64, true  },
    { "cross_ties_131072_T1",   131072, 1,  512, GEN_CROSS_TIES,  65, true  },
    { "shift_131073_T6",        131073, 6,  512, GEN_SHIFT,       66, true  },
    { "mixed_131136_T8",        131136, 8,  512, GEN_MIXED,       67, true  },
    { "last_135168_T1",         135168, 1, 1024, GEN_ASC,         68, true  },
    { "last_k1_65539_T1",        65539, 1,    1, GEN_ASC,         69, true  },
    { "min_key_135167_T1",      135167, 1,  513, GEN_NEG_NAN_ALL, 70, true  },
    { "special_131074_T2",      131074, 2,  255, GEN_SPECIAL,     71, true  },
    { "outlier_131136_T1",      131136, 1,  512, GEN_OUTLIER,     72, true  },
    { "guard_ncols_135169",     135169, 1,  512, GEN_QWEN4,       73, false },
    { "guard_k1025_65537",       65537, 1, 1025, GEN_QWEN4,       74, false },
    { "guard_nrows_9_65537",     65537, 9,  512, GEN_QWEN4,       75, false },
};

static bool inside_guards(int64_t nc, int64_t nr, int64_t k) {
    return nc > 1024 && nr >= 1 && nr <= 8 && k >= 1 && k <= nc && (nc <= 65536 || (nc <= 135168 && k <= 1024));
}

static bool write_all(FILE * f, const std::vector<int32_t> & v) {
    const uint64_t n = v.size();
    return fwrite(&n, sizeof(n), 1, f) == 1 && fwrite(v.data(), sizeof(int32_t), n, f) == n;
}

static bool read_all(FILE * f, std::vector<int32_t> & v) {
    uint64_t n = 0;
    if (fread(&n, sizeof(n), 1, f) != 1) return false;
    v.resize(n);
    return fread(v.data(), sizeof(int32_t), n, f) == n;
}

struct input_case {
    test_case          tc;
    std::vector<float> x;
};

// the built-in cases, or the records of a rows file: int64 ncols, nrows, k, then ncols*nrows F32 values
static std::vector<input_case> load_cases(const char * rows_path) {
    std::vector<input_case> out;
    if (!rows_path) {
        for (const test_case & tc : CASES) {
            out.push_back({ tc, make_input(tc) });
        }
        for (const test_case & tc : LONG_CASES) {
            out.push_back({ tc, make_input(tc) });
        }
        return out;
    }
    FILE * f = fopen(rows_path, "rb");
    if (!f) {
        fprintf(stderr, "cannot open %s\n", rows_path);
        exit(2);
    }
    int64_t hdr[3];
    while (fread(hdr, sizeof(hdr), 1, f) == 1) {
        input_case ic;
        ic.tc = { "rows", hdr[0], hdr[1], hdr[2], GEN_MIXED, 0, inside_guards(hdr[0], hdr[1], hdr[2]) };
        ic.x.resize(hdr[0] * hdr[1]);
        if (fread(ic.x.data(), sizeof(float), ic.x.size(), f) != ic.x.size()) {
            break;
        }
        out.push_back(std::move(ic));
    }
    fclose(f);
    return out;
}

// the stock op in a child process: GGML_KPERF_OFF is read once per process
static bool run_stock_child(const char * self, const char * dir, const char * mode, const std::string & path, const char * rows_path) {
    const pid_t pid = fork();
    if (pid < 0) return false;
    if (pid == 0) {
        setenv("GGML_KPERF_OFF", "hip.topk_rows", 1);
        setenv("GGML_KPERF_TRACE", "hip.topk_rows", 1);
        execl(self, self, dir, mode, path.c_str(), g_cold ? "--cold" : "--warm", rows_path ? "--rows" : "--no-rows", rows_path ? rows_path : "-", (char *) nullptr);
        _exit(127);
    }
    int st = 0;
    waitpid(pid, &st, 0);
    return WIFEXITED(st) && WEXITSTATUS(st) == 0;
}

static const int64_t BENCH_NCOLS[] = { 1025, 4100, 8192, 26240, 50240, 65536 };
static const int64_t BENCH_NROWS[] = { 1, 2, 4, 8, 16 };

// per op times in 1/100 us: the synthetic grid, then the cases of a rows file
static std::vector<int32_t> bench_times(ggml_backend_t backend, const std::vector<input_case> & rows) {
    std::vector<int32_t> res;
    {
        // the clocks of the GPU go up before the first measurement
        const test_case warm = { "warmup", 50240, 4, 512, GEN_QWEN4, 7, true };
        double us = 0.0;
        run_top_k(backend, warm, make_input(warm), 64, 40, &us);
    }
    for (int64_t nc : BENCH_NCOLS) {
        for (int64_t nr : BENCH_NROWS) {
            const test_case tc = { "bench", nc, nr, 512, GEN_QWEN4, 7, true };
            double us = 0.0;
            run_top_k(backend, tc, make_input(tc), 64, 15, &us);
            res.push_back((int32_t) std::lround(us * 100.0));
        }
    }
    for (const input_case & ic : rows) {
        double us = 0.0;
        run_top_k(backend, ic.tc, ic.x, 64, 15, &us);
        res.push_back((int32_t) std::lround(us * 100.0));
    }
    return res;
}

static bool check_long_rows(ggml_backend_t backend) {
    const char * off = std::getenv("GGML_KPERF_OFF");
    const bool stock = off && std::strcmp(off, "hip.topk_rows") == 0;
    if ((off && *off && !stock) || ggml_kperf_on(GGML_KPERF_HIP_TOPK_ROWS) == stock || !ggml_kperf_trace(GGML_KPERF_HIP_TOPK_ROWS)) {
        fprintf(stderr, "FAIL: unexpected hip.topk_rows or trace configuration\n");
        return false;
    }
    int count = 0;
    for (const auto & tc : LONG_CASES) {
        const bool fast = tc.fast && !stock;
        const auto x = make_input(tc);
        g_hits = g_vpt = 0;
        const auto out = run_top_k(backend, tc, x, 1, 7, nullptr);
        const int vpt = fast ? (tc.ncols > 65536 ? 33 : 64) : 0;
        bool ok = g_hits == int(fast) && g_vpt == vpt;
        for (int64_t r = 0; r < tc.nrows; ++r) {
            int64_t n_gt;
            const auto ref = model_row(x.data() + r * tc.ncols, tc.ncols, tc.k, &n_gt);
            ok &= check_row(out.data() + r * tc.k, ref, n_gt, fast) == 0;
        }
        if (!ok) {
            fprintf(stderr, "FAIL %s cols=%d rows=%d k=%d hits=%d vpt=%d\n", tc.name, int(tc.ncols), int(tc.nrows), int(tc.k), g_hits, g_vpt);
            return false;
        }
        printf("TOPK_CHECK name=%s cols=%d rows=%d k=%d hits=%d vpt=%d\n", tc.name, int(tc.ncols), int(tc.nrows), int(tc.k), g_hits, g_vpt);
        ++count;
    }
    printf("PASS TOPK_CHECK path=%s cases=%d\n", stock ? "stock" : "rows", count);
    return true;
}

int main(int argc, char ** argv) {
    // line-buffered: each line is one write, so it stays whole in a log that also takes stderr
    setvbuf(stdout, nullptr, _IOLBF, 0);
    if (argc < 2) {
        fprintf(stderr, "usage: hip-topk-rows BACKEND_DIR [--check-long | [--bench [--cold]] [--rows FILE]]\n");
        return 2;
    }
    const char * dir = argv[1];
    if (argc >= 3 && std::strcmp(argv[2], "--check-long") == 0) {
        if (argc != 3) return 2;
        setenv("GGML_CUDA_DISABLE_GRAPHS", "1", 1);
        setenv("GGML_KPERF_TRACE", "hip.topk_rows", 1);
        ggml_log_set(log_cb, nullptr);
        ggml_backend_t backend = open_hip(dir);
        if (!backend) return 2;
        const bool ok = check_long_rows(backend);
        ggml_backend_free(backend);
        return ok ? 0 : 1;
    }
    const char * rows_path = nullptr;
    for (int i = 2; i + 1 < argc; ++i) {
        if (std::strcmp(argv[i], "--rows") == 0) {
            rows_path = argv[i + 1];
        }
    }
    const bool child_cases = argc >= 4 && std::strcmp(argv[2], "--stock-cases") == 0;
    const bool child_bench = argc >= 4 && std::strcmp(argv[2], "--stock-bench") == 0;
    const bool do_bench    = argc >= 3 && std::strcmp(argv[2], "--bench") == 0;
    for (int i = 2; i < argc; ++i) {
        g_cold |= std::strcmp(argv[i], "--cold") == 0;
    }

    const std::vector<input_case> cases = load_cases(rows_path);
    if (!do_bench && !child_bench) {
        // a graph equal to the one before replays its capture without the host code: the trace would miss the launch
        setenv("GGML_CUDA_DISABLE_GRAPHS", "1", 1);
    }

    if (child_cases || child_bench) {
        ggml_log_set(log_cb, nullptr);
        ggml_backend_t backend = open_hip(dir);
        if (!backend) return 2;
        FILE * f = fopen(argv[3], "wb");
        if (!f) return 2;
        bool ok = true;
        if (child_bench) {
            ok &= write_all(f, bench_times(backend, rows_path ? cases : std::vector<input_case>()));
        } else {
            for (const input_case & ic : cases) {
                ok &= write_all(f, run_top_k(backend, ic.tc, ic.x, 1, 0, nullptr));
            }
        }
        fclose(f);
        ggml_backend_free(backend);
        return ok && g_hits == 0 ? 0 : 1;
    }

    // the stock child writes its results to a new file of mkstemp in TMPDIR (default /tmp)
    const char * tmpdir = getenv("TMPDIR");
    const std::string tmp_dir = tmpdir && tmpdir[0] ? tmpdir : "/tmp";
    std::string tmp = tmp_dir + "/hip-topk-rows-XXXXXX";
    const int fd = mkstemp(tmp.data());
    if (fd < 0) {
        fprintf(stderr, "FAIL: cannot create a temporary file in %s\n", tmp_dir.c_str());
        return 1;
    }
    close(fd);
    const bool child_ok = run_stock_child("/proc/self/exe", dir, do_bench ? "--stock-bench" : "--stock-cases", tmp, rows_path);
    FILE * f = child_ok ? fopen(tmp.c_str(), "rb") : nullptr;
    unlink(tmp.c_str()); // the open file keeps the data, nothing stays behind on any return below
    if (!child_ok) {
        fprintf(stderr, "FAIL: the stock child process failed\n");
        return 1;
    }
    if (!f) {
        fprintf(stderr, "FAIL: no stock results\n");
        return 1;
    }

    setenv("GGML_KPERF_TRACE", "hip.topk_rows", 1);
    ggml_log_set(log_cb, nullptr);
    ggml_backend_t backend = open_hip(dir);
    if (!backend) {
        fprintf(stderr, "no ROCm/HIP GPU device found\n");
        fclose(f);
        return 2;
    }

    if (do_bench) {
        std::vector<int32_t> stock;
        const bool ok = read_all(f, stock);
        fclose(f);
        if (!ok) return 1;
        const std::vector<int32_t> mine = bench_times(backend, rows_path ? cases : std::vector<input_case>());
        if (mine.size() != stock.size()) return 1;
        printf("=== hip.topk_rows vs stock ggml_top_k (64 ops per graph, median of 15 graphs, %s L2) ===\n", g_cold ? "cold" : "warm");
        printf(" ncols nrows     k | stock(us)   new(us) | speedup\n");
        size_t i = 0;
        for (int64_t nc : BENCH_NCOLS) {
            for (int64_t nr : BENCH_NROWS) {
                const double s = stock[i] / 100.0, n = mine[i] / 100.0;
                printf("%6lld %5lld %5d | %9.2f %9.2f | %6.2fx%s\n", (long long) nc, (long long) nr, 512, s, n, s / n,
                    inside_guards(nc, nr, 512) ? "" : "  (outside the guards: both stock)");
                i++;
            }
        }
        for (const input_case & ic : cases) {
            if (!rows_path) break;
            const double s = stock[i] / 100.0, n = mine[i] / 100.0;
            printf("%6lld %5lld %5lld | %9.2f %9.2f | %6.2fx  (rows file)\n", (long long) ic.tc.ncols, (long long) ic.tc.nrows, (long long) ic.tc.k, s, n, s / n);
            i++;
        }
        ggml_backend_free(backend);
        return 0;
    }

    bool all_ok = true;
    for (const input_case & ic : cases) {
        const test_case & tc = ic.tc;
        const std::vector<float> & x = ic.x;
        std::vector<int32_t> stock;
        if (!read_all(f, stock)) {
            fprintf(stderr, "FAIL: stock results end early\n");
            all_ok = false;
            break;
        }
        g_hits = 0;
        const std::vector<int32_t> got = run_top_k(backend, tc, x, 1, 0, nullptr);
        const int hits = g_hits;

        // up to 1024 columns both runs take the bitonic argsort of the stock op: the same model, and the same output
        const bool radix = tc.ncols > 1024;
        int64_t bad_new = 0, bad_stock = 0, min_ties = tc.k;
        for (int64_t r = 0; r < tc.nrows; ++r) {
            int64_t n_gt = 0;
            const std::vector<int32_t> ref = model_row(x.data() + r * tc.ncols, tc.ncols, tc.k, &n_gt);
            min_ties = std::min(min_ties, tc.k - n_gt);
            bad_new   += check_row(got.data()   + r * tc.k, ref, n_gt, tc.fast);
            bad_stock += check_row(stock.data() + r * tc.k, ref, n_gt, false);
        }
        if (!radix) {
            bad_new += got != stock;
        }
        if (tc.gen == GEN_SHIFT) {
            // the values a row picks, as columns of the shifted row, must be those of row 0
            auto picked = [&](const std::vector<int32_t> & o, int64_t r) {
                std::vector<int64_t> v;
                for (int64_t i = 0; i < tc.k; ++i) v.push_back(o[r * tc.k + i] - shift_p0(tc.ncols, r));
                std::sort(v.begin(), v.end());
                return v;
            };
            for (int64_t r = 1; r < tc.nrows; ++r) {
                bad_new   += picked(got,   r) != picked(got,   0);
                bad_stock += picked(stock, r) != picked(stock, 0);
            }
        }
        const bool ok = (tc.fast ? hits == 1 : hits == 0) && bad_new == 0 && bad_stock == 0;
        printf("%s %-24s: ncols %5lld nrows %lld k %4lld min ties taken %4lld | %s %lld | stock vs model %lld | launches %d\n",
            ok ? "PASS" : "FAIL", tc.name, (long long) tc.ncols, (long long) tc.nrows, (long long) tc.k, (long long) min_ties,
            tc.fast ? "new vs model (exact)" : "fallback vs model/stock", (long long) bad_new, (long long) bad_stock, hits);
        all_ok &= ok;
    }
    fclose(f);
    ggml_backend_free(backend);

    printf("%s\n", all_ok ? "ALL PASS" : "SOME FAILED");
    return all_ok ? 0 : 1;
}
