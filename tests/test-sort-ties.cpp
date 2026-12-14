// TOP_K and ARGSORT with equal keys. Every backend orders by the key of the GPU sorts (-0.0 below +0.0, NaN by its bits) and, of
// two equal keys, puts the lower column first. So the TOP_K set and the ARGSORT order of a row do not depend on the width of the row,
// on where its values sit, on the masked (-inf) columns around them or on the kernel.
//   sort    : TOP_K (as a set) and ARGSORT (the order, both directions) against a host model. One segment of values at several
//             column offsets, -inf around it, in rows of several widths and row counts around the kernel switches of ggml-cuda
//             (bitonic up to 1024 columns, hip.topk_rows from 1025 to 65536 columns and up to 8 rows, radix)
//   routing : the router of build_moe_ffn (soft_max, argsort_top_k, get_rows, sum_rows, clamp, div) with ties at and inside the
//             top 8: the ids in order. On a GPU the topk-moe kernel takes it, and in a child process with GGML_CUDA_DISABLE_FUSION=1
//             ARGSORT (its ids and the whole sorted row checked); the ARGSORT tensor is set to a sentinel first, so its last columns
//             show which of the two ran
//   qsa     : the QSA pool selection of Qwen4 (scores sum_h relu(q.k) * w, k = 512) where rank 512 falls among pools that score
//             exactly +0 (no positive head dot) or inside one score level. The pools of one sequence at several offsets in rows of
//             several widths, the other pools masked. The scores are exact by construction and checked bit for bit. Paths:
//             get_rows + lightning_indexer + TOP_K (T 4: vec kernel, T 16: tile kernel); with GGML_HIP_GFX1103_FAST also
//             qwen4.qsa_indexer and qwen4.qsa_kcompact + TOP_K (T 4; kcompact from k_table, and warm: from the copies of the pools
//             in its slot tables, in permuted slots and over a k_table with other keys) and qwen4.qsa_indexer_topk (T 16, 2048 pools
//             or more), on the CPU in their reference form. The picks are compared as logical members (pool minus the offset of the
//             sequence), not in the order TOP_K wrote them
//   mutation: every comparison must see a result with one tied pick moved, a signed zero flipped, a negative NaN for the -inf of
//             a hidden pool that is not picked or two tied entries swapped
//   A path or a width that the backend refuses fails: TOP_K, ARGSORT up to 4100 columns, lightning_indexer, and in a
//   GGML_HIP_GFX1103_FAST build the qwen4.qsa_* ops; the runs of each QSA path must be its fixed number of shapes
// test-sort-ties [backend] (default CPU); exit code 0 only if every check passes. test-sort-ties BACKEND --bench: times per op
#include "ggml.h"
#include "ggml-backend.h"
#ifdef GGML_HIP_GFX1103_FAST
#include "ggml-kperf.h"
#include "ggml-qwen4-qsa.h"
#endif

#include <algorithm>
#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <numeric>
#include <random>
#include <set>
#include <string>
#include <vector>

#include <sys/wait.h>
#include <unistd.h>

static int g_pass = 0;
static int g_fail = 0;

static bool check(bool ok, const char * fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    printf("%s ", ok ? "PASS" : "FAIL");
    vprintf(fmt, ap);
    printf("\n");
    va_end(ap);
    (ok ? g_pass : g_fail)++;
    return ok;
}

static uint32_t sort_key(float v) {
    uint32_t bits;
    memcpy(&bits, &v, sizeof(bits));
    return bits ^ ((uint32_t) (-(int32_t) (bits >> 31)) | 0x80000000u);
}

static float from_bits(uint32_t b) {
    float v;
    memcpy(&v, &b, sizeof(v));
    return v;
}

static bool same_bits(float a, float b) {
    uint32_t ua, ub;
    memcpy(&ua, &a, 4);
    memcpy(&ub, &b, 4);
    return ua == ub;
}

// scores vs the exact scores, bit for bit: signed zeros, and a masked pool must be -inf (a NaN there differs)
static int64_t score_diff(const float * got, const float * want, int64_t n) {
    int64_t bad = 0;
    for (int64_t i = 0; i < n; ++i) {
        bad += !same_bits(got[i], want[i]);
    }
    return bad;
}

// the order of every backend: by the key, of two equal keys the lower column first
static std::vector<int32_t> model_order(const float * x, int64_t n, bool desc) {
    std::vector<int32_t> idx(n);
    std::iota(idx.begin(), idx.end(), 0);
    std::stable_sort(idx.begin(), idx.end(), [&](int32_t a, int32_t b) {
        const uint32_t ka = sort_key(x[a]);
        const uint32_t kb = sort_key(x[b]);
        return desc ? ka > kb : ka < kb;
    });
    return idx;
}

static std::vector<int32_t> sorted_prefix(const std::vector<int32_t> & v, int64_t k) {
    std::vector<int32_t> s(v.begin(), v.begin() + k);
    std::sort(s.begin(), s.end());
    return s;
}

// the first tied pair (a picked column, an unpicked column with the same key) of a descending model order, or false
static bool find_tie_swap(const float * x, const std::vector<int32_t> & order, int64_t k, int32_t & in, int32_t & out) {
    for (int64_t i = k - 1; i >= 0; --i) {
        for (int64_t j = k; j < (int64_t) order.size(); ++j) {
            if (sort_key(x[order[i]]) == sort_key(x[order[j]])) {
                in  = order[i];
                out = order[j];
                return true;
            }
            if (sort_key(x[order[j]]) < sort_key(x[order[i]])) {
                break;
            }
        }
    }
    return false;
}

static ggml_backend_t g_backend = nullptr;
static ggml_backend_dev_t g_dev = nullptr;
static bool g_gpu = false;

struct graph_ctx {
    ggml_context * ctx = nullptr;
    ggml_backend_buffer_t buf = nullptr;
    explicit graph_ctx(size_t n_tensors) {
        ggml_init_params p = { ggml_tensor_overhead() * n_tensors + ggml_graph_overhead(), nullptr, true };
        ctx = ggml_init(p);
    }
    ~graph_ctx() {
        if (buf) ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    }
    bool alloc() {
        buf = ggml_backend_alloc_ctx_tensors(ctx, g_backend);
        return buf != nullptr;
    }
};

// ---------------------------------------------------------------------------------------------------------------------------------
// sort: TOP_K and ARGSORT
// ---------------------------------------------------------------------------------------------------------------------------------

enum seg_gen { SEG_PLATEAU, SEG_ZERO, SEG_QUANT, SEG_SZERO, SEG_SPECIAL };
static const char * SEG_NAME[] = { "plateau", "zero", "quant", "szero", "special" };

// a row segment: plateau = 300 values on 16 levels, the rest +0 (rank 512 among the zeros); quant = 8 levels; szero = +0, -0 and
// levels; special = NaN of both signs, +-inf, +-0, denormals and levels
static std::vector<float> make_segment(seg_gen g, int64_t n, uint32_t seed) {
    std::mt19937 rng(seed);
    std::vector<float> x(n, 0.0f);
    std::uniform_int_distribution<int> lev(1, 16);
    switch (g) {
        case SEG_PLATEAU:
            for (int64_t i = 0; i < 300 && i < n; ++i) x[i] = lev(rng) * 0.125f;
            break;
        case SEG_ZERO:
            break;
        case SEG_QUANT:
            for (float & v : x) v = (lev(rng) % 8 + 1) * 0.5f;
            break;
        case SEG_SZERO:
            for (int64_t i = 0; i < n; ++i) {
                const int r = (int) (rng() % 10);
                x[i] = r < 4 ? 0.0f : (r < 8 ? -0.0f : lev(rng) * 0.125f);
            }
            break;
        case SEG_SPECIAL: {
            const float vals[] = { from_bits(0x7fc00000u), from_bits(0xffc00000u), INFINITY, -INFINITY, 0.0f, -0.0f, 1e-40f, -1e-40f,
                                   1.0f, -1.0f, 2.0f, -2.0f };
            for (float & v : x) v = vals[rng() % (sizeof(vals) / sizeof(vals[0]))];
        } break;
    }
    std::shuffle(x.begin(), x.end(), rng);
    return x;
}

// offset of the segment in row r: 0, the right end, then spread
static int64_t seg_offset(int64_t ncols, int64_t n, int64_t r) {
    const int64_t room = ncols - n;
    if (r == 0 || room == 0) return 0;
    if (r == 1) return room;
    return (r * 131 + 17) % (room + 1);
}

static constexpr int64_t S_ARGSORT_COLS = 4100; // ARGSORT runs and is checked up to this width (the model sorts whole rows)

struct sort_case {
    seg_gen gen;
    int64_t n;      // segment length
    int64_t ncols;
    int64_t nrows;
    int64_t k;
};

// out_topk [k, nrows], out_desc / out_asc [ncols, nrows] (empty above S_ARGSORT_COLS or when the backend refuses ARGSORT)
static bool run_sort(const sort_case & sc, const std::vector<float> & x, std::vector<int32_t> & out_topk,
                     std::vector<int32_t> & out_desc, std::vector<int32_t> & out_asc) {
    graph_ctx g(16);
    ggml_tensor * src  = ggml_new_tensor_2d(g.ctx, GGML_TYPE_F32, sc.ncols, sc.nrows);
    ggml_tensor * topk = ggml_top_k(g.ctx, src, (int) sc.k);
    ggml_tensor * desc = ggml_argsort(g.ctx, src, GGML_SORT_ORDER_DESC);
    ggml_tensor * asc  = ggml_argsort(g.ctx, src, GGML_SORT_ORDER_ASC);
    const bool do_sort = sc.ncols <= S_ARGSORT_COLS && ggml_backend_dev_supports_op(g_dev, desc) && ggml_backend_dev_supports_op(g_dev, asc);
    if (!ggml_backend_dev_supports_op(g_dev, topk)) {
        return false;
    }
    ggml_cgraph * gf = ggml_new_graph(g.ctx);
    ggml_build_forward_expand(gf, topk);
    if (do_sort) {
        ggml_build_forward_expand(gf, desc);
        ggml_build_forward_expand(gf, asc);
    }
    if (!g.alloc()) return false;
    ggml_backend_tensor_set(src, x.data(), 0, ggml_nbytes(src));
    if (ggml_backend_graph_compute(g_backend, gf) != GGML_STATUS_SUCCESS) return false;
    out_topk.resize(sc.k * sc.nrows);
    ggml_backend_tensor_get(topk, out_topk.data(), 0, ggml_nbytes(topk));
    out_desc.clear();
    out_asc.clear();
    if (do_sort) {
        out_desc.resize(sc.ncols * sc.nrows);
        out_asc.resize(sc.ncols * sc.nrows);
        ggml_backend_tensor_get(desc, out_desc.data(), 0, ggml_nbytes(desc));
        ggml_backend_tensor_get(asc,  out_asc.data(),  0, ggml_nbytes(asc));
    }
    return true;
}

static void test_sort() {
    const seg_gen gens[] = { SEG_PLATEAU, SEG_ZERO, SEG_QUANT, SEG_SZERO, SEG_SPECIAL };
    const int64_t seg_n[] = { 700, 600, 900, 800, 1000 };
    const int64_t shapes[][2] = { { 0, 1 }, { 0, 9 }, { 1024, 4 }, { 1024, 16 }, { 1025, 1 }, { 1025, 8 }, { 1025, 9 }, { 2048, 4 },
                                  { 2048, 16 }, { 4100, 8 }, { 4100, 9 }, { 65536, 2 }, { 65537, 2 }, { 65537, 9 } };
    bool mutation_done = false;
    for (int gi = 0; gi < 5; ++gi) {
        const seg_gen gen = gens[gi];
        const int64_t n = seg_n[gi];
        const std::vector<float> seg = make_segment(gen, n, 1000 + gi);
        // the picks above -inf of every row of every shape, as positions in the segment
        std::set<std::vector<int32_t>> live_sets;
        int64_t n_shapes = 0;
        for (const auto & sh : shapes) {
            const sort_case sc = { gen, n, sh[0] == 0 ? n : sh[0], sh[1], 512 };
            std::vector<float> x(sc.ncols * sc.nrows, -INFINITY);
            for (int64_t r = 0; r < sc.nrows; ++r) {
                std::copy(seg.begin(), seg.end(), x.begin() + r * sc.ncols + seg_offset(sc.ncols, n, r));
            }
            std::vector<int32_t> topk, desc, asc;
            if (!run_sort(sc, x, topk, desc, asc)) {
                check(false, "sort %-8s ncols %6lld nrows %2lld: TOP_K not taken or the graph failed", SEG_NAME[gen], (long long) sc.ncols, (long long) sc.nrows);
                continue;
            }
            n_shapes++;
            int64_t bad_topk = 0, bad_desc = 0, bad_asc = 0;
            for (int64_t r = 0; r < sc.nrows; ++r) {
                const float * xr = x.data() + r * sc.ncols;
                const std::vector<int32_t> md = model_order(xr, sc.ncols, true);
                const std::vector<int32_t> got(topk.begin() + r * sc.k, topk.begin() + (r + 1) * sc.k);
                const std::vector<int32_t> gs = sorted_prefix(got, sc.k);
                const bool ok = gs == sorted_prefix(md, sc.k);
                bad_topk += !ok;
                if (ok && !mutation_done && gen == SEG_PLATEAU) {
                    // one picked +0 swapped for an unpicked +0: the set compare must see it
                    int32_t in = -1, out = -1;
                    std::vector<int32_t> mut = got;
                    const bool found = find_tie_swap(xr, md, sc.k, in, out);
                    if (found) {
                        std::replace(mut.begin(), mut.end(), in, out);
                    }
                    check(found && sorted_prefix(mut, sc.k) != sorted_prefix(md, sc.k),
                          "mutation: TOP_K set with one tied pick moved (column %d -> %d) is seen", in, out);
                    mutation_done = true;
                }
                std::vector<int32_t> live;
                const int64_t off = seg_offset(sc.ncols, n, r);
                for (int32_t c : gs) {
                    if (sort_key(xr[c]) > sort_key(-INFINITY)) {
                        live.push_back(c - (int32_t) off);
                    }
                }
                live_sets.insert(live);
                if (!desc.empty()) {
                    bad_desc += !std::equal(md.begin(), md.end(), desc.begin() + r * sc.ncols);
                    const std::vector<int32_t> ma = model_order(xr, sc.ncols, false);
                    bad_asc += !std::equal(ma.begin(), ma.end(), asc.begin() + r * sc.ncols);
                }
            }
            const bool sort_want = sc.ncols <= S_ARGSORT_COLS;
            check(bad_topk == 0 && desc.empty() != sort_want && bad_desc == 0 && bad_asc == 0,
                  "sort %-8s ncols %6lld nrows %2lld: TOP_K set vs model: %lld rows differ; ARGSORT %s: desc %lld, asc %lld rows differ",
                  SEG_NAME[gen], (long long) sc.ncols, (long long) sc.nrows, (long long) bad_topk,
                  desc.empty() ? (sort_want ? "refused by the backend" : "not run (over 4100 columns)") : "vs model", (long long) bad_desc,
                  (long long) bad_asc);
        }
        check(live_sets.size() == 1, "sort %-8s: the picks above -inf, as positions in the segment, are one set over %lld shapes and all "
              "offsets (%zu sets)", SEG_NAME[gen], (long long) n_shapes, live_sets.size());
    }

    // ARGSORT: two tied entries swapped must be seen by the order compare
    {
        const std::vector<float> seg = make_segment(SEG_QUANT, 64, 7);
        const std::vector<int32_t> md = model_order(seg.data(), 64, true);
        std::vector<int32_t> mut = md;
        int64_t i = 0;
        while (i + 1 < 64 && sort_key(seg[mut[i]]) != sort_key(seg[mut[i + 1]])) i++;
        const bool found = i + 1 < 64;
        if (found) std::swap(mut[i], mut[i + 1]);
        check(found && mut != md, "mutation: ARGSORT order with two tied entries swapped is seen");
    }
}

// ---------------------------------------------------------------------------------------------------------------------------------
// routing: the router of build_moe_ffn
// ---------------------------------------------------------------------------------------------------------------------------------

static constexpr int64_t R_EXPERT = 256;
static constexpr int64_t R_USED   = 8;
static const int64_t R_TOKENS[] = { 1, 4, 5, 8, 9, 16, 64 };

enum route_row { R_TIE8, R_TIE_IN, R_ALL_EQ, R_RANDOM, R_KINDS };

// distinct logits 0.25 apart (softmax keeps their order and keeps them apart), then copies for the ties:
// R_TIE8: ranks 7..9 equal (the tie at the cut), R_TIE_IN: ranks 0/1 and 3/4/5 equal, R_ALL_EQ: all equal
static std::vector<float> route_logits(int64_t T, uint32_t seed) {
    std::mt19937 rng(seed);
    std::vector<float> x(R_EXPERT * T);
    for (int64_t t = 0; t < T; ++t) {
        float * row = x.data() + t * R_EXPERT;
        std::vector<int32_t> e(R_EXPERT);
        std::iota(e.begin(), e.end(), 0);
        std::shuffle(e.begin(), e.end(), rng);
        for (int64_t i = 0; i < R_EXPERT; ++i) row[e[i]] = 4.0f - 0.25f * (float) i;
        switch ((route_row) (t % R_KINDS)) {
            case R_TIE8:   row[e[8]] = row[e[9]] = row[e[7]]; break;
            case R_TIE_IN: row[e[1]] = row[e[0]]; row[e[4]] = row[e[5]] = row[e[3]]; break;
            case R_ALL_EQ: for (int64_t i = 0; i < R_EXPERT; ++i) row[i] = 0.5f; break;
            default: break;
        }
    }
    return x;
}

static constexpr int32_t R_SENTINEL = -7;

// the ids [R_USED, T] of the router of build_moe_ffn (gating softmax, norm_w) and the whole ARGSORT tensor [R_EXPERT, T], which is
// set to R_SENTINEL first: the topk-moe kernel writes only the first R_USED columns of each row, ARGSORT all of them
static bool run_routing(int64_t T, const std::vector<float> & logits, std::vector<int32_t> & ids, std::vector<int32_t> & full) {
    graph_ctx g(32);
    ggml_tensor * lg    = ggml_new_tensor_2d(g.ctx, GGML_TYPE_F32, R_EXPERT, T);
    ggml_tensor * probs = ggml_soft_max(g.ctx, lg);
    ggml_tensor * sel   = ggml_argsort_top_k(g.ctx, probs, R_USED);
    ggml_tensor * p3    = ggml_reshape_3d(g.ctx, probs, 1, R_EXPERT, T);
    ggml_tensor * wt    = ggml_get_rows(g.ctx, p3, sel);
    wt = ggml_reshape_2d(g.ctx, wt, R_USED, T);
    ggml_tensor * sum = ggml_sum_rows(g.ctx, wt);
    sum = ggml_clamp(g.ctx, sum, 6.103515625e-5, INFINITY);
    wt  = ggml_div(g.ctx, wt, sum);
    wt  = ggml_reshape_3d(g.ctx, wt, 1, R_USED, T);
    // the ids after the pattern of the topk-moe fusion, as MUL_MAT_ID reads them in the model. No output flags (every tensor has its
    // own memory here): ggml_set_output(wt) would also mark the DIV under the reshape, and ggml-cuda does not fuse over an output
    ggml_tensor * ids_out = ggml_cont(g.ctx, sel);
    ggml_cgraph * gf = ggml_new_graph(g.ctx);
    ggml_build_forward_expand(gf, wt);
    ggml_build_forward_expand(gf, ids_out);
    if (!g.alloc()) return false;
    ggml_tensor * as = sel->view_src;
    ggml_backend_tensor_set(lg, logits.data(), 0, ggml_nbytes(lg));
    full.assign(R_EXPERT * T, R_SENTINEL);
    ggml_backend_tensor_set(as, full.data(), 0, ggml_nbytes(as));
    if (ggml_backend_graph_compute(g_backend, gf) != GGML_STATUS_SUCCESS) return false;
    ids.resize(R_USED * T);
    ggml_backend_tensor_get(ids_out, ids.data(), 0, ggml_nbytes(ids_out));
    ggml_backend_tensor_get(as, full.data(), 0, ggml_nbytes(as));
    return true;
}

// the child: per T the ids [R_USED, T], then the whole ARGSORT tensor [R_EXPERT, T]
static bool write_routing(const char * path) {
    FILE * f = fopen(path, "wb");
    if (!f) return false;
    bool ok = true;
    for (int64_t T : R_TOKENS) {
        std::vector<int32_t> ids, full;
        ok &= run_routing(T, route_logits(T, 300 + (uint32_t) T), ids, full);
        ids.resize(R_USED * T);
        full.resize(R_EXPERT * T);
        ok &= fwrite(ids.data(), sizeof(int32_t), ids.size(), f) == ids.size();
        ok &= fwrite(full.data(), sizeof(int32_t), full.size(), f) == full.size();
    }
    return fclose(f) == 0 && ok;
}

static bool run_unfused_child(const char * backend_name, const std::string & path) {
    const pid_t pid = fork();
    if (pid < 0) return false;
    if (pid == 0) {
        setenv("GGML_CUDA_DISABLE_FUSION", "1", 1);
        execl("/proc/self/exe", "/proc/self/exe", backend_name, "--routing-child", path.c_str(), (char *) nullptr);
        _exit(127);
    }
    int st = 0;
    waitpid(pid, &st, 0);
    return WIFEXITED(st) && WEXITSTATUS(st) == 0;
}

// the rows whose ids [R_USED, T] differ from the first R_USED columns of the model order
static int64_t routing_ids_bad(const std::vector<float> & logits, const std::vector<int32_t> & ids, int64_t T) {
    int64_t bad = 0;
    for (int64_t t = 0; t < T; ++t) {
        const std::vector<int32_t> md = model_order(logits.data() + t * R_EXPERT, R_EXPERT, true);
        bad += !std::equal(md.begin(), md.begin() + R_USED, ids.begin() + t * R_USED);
    }
    return bad;
}

// the rows whose ARGSORT tensor kept the sentinel after the first R_USED columns (the topk-moe kernel ran), and the rows whose whole
// ARGSORT row differs from the model (only for the rows ARGSORT wrote)
static void routing_rows(const std::vector<float> & logits, const std::vector<int32_t> & full, int64_t T, int64_t & n_fused,
                         int64_t & bad_full) {
    n_fused = 0;
    bad_full = 0;
    for (int64_t t = 0; t < T; ++t) {
        const int32_t * row = full.data() + t * R_EXPERT;
        const bool fused = std::all_of(row + R_USED, row + R_EXPERT, [](int32_t v) { return v == R_SENTINEL; });
        n_fused += fused;
        if (!fused) {
            const std::vector<int32_t> md = model_order(logits.data() + t * R_EXPERT, R_EXPERT, true);
            bad_full += !std::equal(md.begin(), md.end(), row);
        }
    }
}

static void test_routing(const char * backend_name) {
    FILE * fc = nullptr;
    std::string tmp;
    if (g_gpu) {
        const char * tmpdir = getenv("TMPDIR");
        tmp = std::string(tmpdir && tmpdir[0] ? tmpdir : "/tmp") + "/test-sort-ties-XXXXXX";
        const int fd = mkstemp(tmp.data());
        if (fd >= 0) {
            close(fd);
            if (run_unfused_child(backend_name, tmp)) {
                fc = fopen(tmp.c_str(), "rb");
            }
            unlink(tmp.c_str());
        }
        check(fc != nullptr, "routing: the child with GGML_CUDA_DISABLE_FUSION=1 ran");
    }
    bool mutation_done = false, mutation_c_done = false;
    for (int64_t T : R_TOKENS) {
        const std::vector<float> logits = route_logits(T, 300 + (uint32_t) T);
        std::vector<int32_t> ids, full;
        if (!run_routing(T, logits, ids, full)) {
            check(false, "routing T %2lld: the graph failed", (long long) T);
            continue;
        }
        int64_t n_tie_rows = 0;
        for (int64_t t = 0; t < T; ++t) {
            const float * row = logits.data() + t * R_EXPERT;
            const std::vector<int32_t> md = model_order(row, R_EXPERT, true);
            const bool tie = sort_key(row[md[R_USED - 1]]) == sort_key(row[md[R_USED]]) ||
                             std::adjacent_find(md.begin(), md.begin() + R_USED, [&](int32_t a, int32_t b) { return row[a] == row[b]; }) != md.begin() + R_USED;
            n_tie_rows += tie;
            if (!mutation_done && t % R_KINDS == R_TIE_IN) {
                std::vector<int32_t> mut = ids;
                std::copy(md.begin(), md.begin() + R_USED, mut.begin() + t * R_USED);
                std::swap(mut[t * R_USED], mut[t * R_USED + 1]);
                check(routing_ids_bad(logits, mut, T) >= 1, "mutation: routing ids with two tied experts swapped are seen");
                mutation_done = true;
            }
        }
        const int64_t bad = routing_ids_bad(logits, ids, T);
        int64_t n_fused = 0, bad_full = 0;
        routing_rows(logits, full, T, n_fused, bad_full);
        // a GPU fuses the router into the topk-moe kernel here (every tensor has its own memory); the CPU runs ARGSORT
        const int64_t want_fused = g_gpu ? T : 0;
        check(bad == 0 && n_fused == want_fused && bad_full == 0, "routing T %2lld (%lld rows with a tie): ids in order vs model: %lld rows "
              "differ; rows of the topk-moe kernel %lld of %lld, ARGSORT rows vs model: %lld differ", (long long) T, (long long) n_tie_rows,
              (long long) bad, (long long) n_fused, (long long) T, (long long) bad_full);
        if (fc) {
            // the child: ARGSORT under the ids of the top-8 view, and the ids as the consumer reads them (view + cont)
            std::vector<int32_t> ids_c(R_USED * T), full_c(R_EXPERT * T);
            const bool have_c = fread(ids_c.data(), sizeof(int32_t), ids_c.size(), fc) == ids_c.size() &&
                                fread(full_c.data(), sizeof(int32_t), full_c.size(), fc) == full_c.size();
            int64_t n_fused_c = 0, bad_full_c = 0, bad_c = 0;
            if (have_c) {
                routing_rows(logits, full_c, T, n_fused_c, bad_full_c);
                bad_c = routing_ids_bad(logits, ids_c, T);
                if (!mutation_c_done) {
                    // the ids of a top-8 view one column off: the sorted rows under it stay right, the ids compare must see it
                    std::vector<int32_t> mut(R_USED * T);
                    for (int64_t t = 0; t < T; ++t) {
                        std::copy(full_c.begin() + t * R_EXPERT + 1, full_c.begin() + t * R_EXPERT + 1 + R_USED, mut.begin() + t * R_USED);
                    }
                    const int64_t bad_mut = routing_ids_bad(logits, mut, T);
                    check(bad_full_c == 0 && bad_mut == T, "mutation: child ids of a top-8 view one column off are seen (%lld of %lld rows)",
                          (long long) bad_mut, (long long) T);
                    mutation_c_done = true;
                }
            }
            check(have_c && n_fused_c == 0 && bad_full_c == 0 && bad_c == 0, "routing T %2lld with GGML_CUDA_DISABLE_FUSION=1: %sids in order "
                  "vs model: %lld rows differ; rows of the topk-moe kernel %lld (want 0), ARGSORT rows vs model: %lld differ", (long long) T,
                  have_c ? "" : "no result, ", (long long) bad_c, (long long) n_fused_c, (long long) bad_full_c);
        }
    }
    if (fc) {
        fclose(fc);
    }
}

// ---------------------------------------------------------------------------------------------------------------------------------
// qsa: the pool selection of Qwen4
// ---------------------------------------------------------------------------------------------------------------------------------

static constexpr int64_t Q_D    = 128;
static constexpr int64_t Q_H    = 4;
static constexpr int64_t Q_K    = 512;
static constexpr float   Q_W    = 0.125f; // a power of two: every path computes the same exact scores
static constexpr int64_t Q_PIN  = 127;    // a key element of 127/64 in every block of 32: the Q8_0 scale is 1/64, the keys are exact

enum qsa_seg { QS_BAND, QS_ZERO, QS_QUANT };
static const char * QS_NAME[] = { "band", "zero", "quant" };

// head dot h of a pool is n[h]/64 (n in [-126, 126]) for a token with the + sign, -n[h]/64 with the - sign.
// band: 400 pools with one head on 8 levels above 0, the others no positive head dot (exact +0 for the + sign); zero: no positive
// head dot; quant: 800 pools on 4 levels, rank 512 inside a level
struct qsa_segment {
    qsa_seg kind;
    int64_t n;
    std::vector<int32_t> nh; // [n][Q_H]
};

static qsa_segment make_qsa_segment(qsa_seg kind, uint32_t seed) {
    qsa_segment s;
    s.kind = kind;
    s.n = kind == QS_BAND ? 900 : (kind == QS_ZERO ? 700 : 1000);
    const int64_t n_pos = kind == QS_BAND ? 400 : (kind == QS_ZERO ? 0 : 800);
    const int n_lev = kind == QS_BAND ? 8 : 4;
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> neg(-126, 0);
    s.nh.resize(s.n * Q_H);
    std::vector<int64_t> perm(s.n);
    std::iota(perm.begin(), perm.end(), 0);
    std::shuffle(perm.begin(), perm.end(), rng);
    for (int64_t i = 0; i < s.n; ++i) {
        int32_t * v = &s.nh[perm[i] * Q_H];
        for (int64_t h = 0; h < Q_H; ++h) v[h] = neg(rng);
        if (i < n_pos) {
            v[rng() % Q_H] = 1 + (int) (rng() % n_lev);
        }
    }
    return s;
}

// the token's sign and its visible pools of the segment [0, nv)
static float qsa_sign(int64_t t) { return t % 4 == 3 ? -1.0f : 1.0f; }
static int64_t qsa_nv(const qsa_segment & s, int64_t t) { return s.n - 23 * (t % 8); }

static float qsa_score(const int32_t * nh, float sign) {
    double s = 0.0;
    for (int64_t h = 0; h < Q_H; ++h) s += std::max(0.0, (double) sign * nh[h] / 64.0) * Q_W;
    return (float) s;
}

struct qsa_layout {
    int64_t n_pool;
    int64_t off; // first pool of the sequence in the row; the other pools belong to other sequences and are masked
};

struct qsa_data {
    int64_t T, n_pool, off;
    std::vector<float> q, w;
    std::vector<uint8_t> k_raw;  // Q8_0 [2*Q_D, n_pool], the pooled key in the second half
    std::vector<uint8_t> k_warm; // as k_raw with every head dot negated: the k_table of the warm kcompact step, which must not read it
    std::vector<int32_t> nh;     // [n_pool][Q_H] the head dots of every pool (own and foreign)
    std::vector<int32_t> cells;
    std::vector<ggml_fp16_t> m16;
    std::vector<int32_t> m32;
    std::vector<float> exact; // [n_pool, T], masked -inf
};

static qsa_data make_qsa_data(const qsa_segment & s, const qsa_layout & L, int64_t T, uint32_t seed) {
    qsa_data d;
    d.T = T;
    d.n_pool = L.n_pool;
    d.off = L.off;
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> any(-126, 126);
    // pool p sits in cell cells[p], a permutation
    d.cells.resize(L.n_pool);
    std::iota(d.cells.begin(), d.cells.end(), 0);
    std::shuffle(d.cells.begin(), d.cells.end(), rng);
    std::vector<float> kf(2 * Q_D * L.n_pool, 0.0f), kw(kf.size(), 0.0f);
    std::vector<int32_t> foreign(Q_H);
    d.nh.resize(L.n_pool * Q_H);
    for (int64_t p = 0; p < L.n_pool; ++p) {
        const bool own = p >= L.off && p < L.off + s.n;
        const int32_t * nh = own ? &s.nh[(p - L.off) * Q_H] : foreign.data();
        if (!own) {
            for (int64_t h = 0; h < Q_H; ++h) foreign[h] = any(rng);
        }
        std::copy(nh, nh + Q_H, d.nh.begin() + p * Q_H);
        float * kr = kf.data() + (size_t) d.cells[p] * 2 * Q_D;
        float * kv = kw.data() + (size_t) d.cells[p] * 2 * Q_D;
        for (int64_t b = 0; b < 2 * Q_D / 32; ++b) kr[32 * b + 31] = kv[32 * b + 31] = Q_PIN / 64.0f;
        for (int64_t h = 0; h < Q_H; ++h) {
            kr[Q_D + h] = nh[h] / 64.0f;
            kv[Q_D + h] = -nh[h] / 64.0f;
        }
    }
    d.k_raw.resize(ggml_row_size(GGML_TYPE_Q8_0, 2 * Q_D) * L.n_pool);
    d.k_warm.resize(d.k_raw.size());
    ggml_get_type_traits(GGML_TYPE_Q8_0)->from_float_ref(kf.data(), d.k_raw.data(), (int64_t) kf.size());
    ggml_get_type_traits(GGML_TYPE_Q8_0)->from_float_ref(kw.data(), d.k_warm.data(), (int64_t) kw.size());
    d.q.assign(Q_D * Q_H * T, 0.0f);
    d.w.assign(Q_H * T, Q_W);
    for (int64_t t = 0; t < T; ++t) {
        for (int64_t h = 0; h < Q_H; ++h) d.q[(t * Q_H + h) * Q_D + h] = qsa_sign(t);
    }
    d.m16.resize(L.n_pool * T);
    d.m32.resize(2 * T);
    d.exact.resize(L.n_pool * T);
    for (int64_t t = 0; t < T; ++t) {
        const int64_t nv = qsa_nv(s, t);
        d.m32[2 * t + 0] = (int32_t) L.off;
        d.m32[2 * t + 1] = (int32_t) nv;
        for (int64_t p = 0; p < L.n_pool; ++p) {
            const bool vis = p >= L.off && p < L.off + nv;
            d.m16[t * L.n_pool + p] = ggml_fp32_to_fp16(vis ? 0.0f : -INFINITY);
            d.exact[t * L.n_pool + p] = vis ? qsa_score(&s.nh[(p - L.off) * Q_H], qsa_sign(t)) : -INFINITY;
        }
    }
    return d;
}

enum qsa_path { QP_STOCK, QP_VEC, QP_VEC_RANGE, QP_KCMP, QP_KCMP_WARM, QP_CERT, QP_CERT_RANGE, QP_COUNT };
static const char * QP_NAME[] = { "get_rows+lightning_indexer+TOP_K", "qwen4.qsa_indexer+TOP_K", "qwen4.qsa_indexer(range)+TOP_K",
                                  "qwen4.qsa_kcompact+TOP_K", "qwen4.qsa_kcompact(warm)+TOP_K", "qwen4.qsa_indexer_topk",
                                  "qwen4.qsa_indexer_topk(range)" };

// the slot of pool p in the warm kcompact step: the groups of 4 slots rotated by one, the slots of every second group reversed. So no
// pool sits in slot p, and the kernel reads pools as whole groups in slot order and slot by slot
static int32_t qsa_warm_slot(int64_t p, int64_t n_slot) {
    const int64_t g = p / 4;
    const int64_t j = p % 4;
    return (int32_t) (4 * ((g + 1) % (n_slot / 4)) + (g % 2 ? 3 - j : j));
}

// the tokens with a visible score that a warm kcompact step would change if it read k_table (the negated keys) or slot p for pool p.
// A token of the zero segment with the + sign scores +0 on every pool of the sequence, so only the other tokens can see a read of a
// wrong slot there
static void qsa_warm_seen(const qsa_data & d, const qsa_segment & s, int64_t & seen_table, int64_t & seen_slot) {
    const int64_t n_slot = (d.n_pool + 3) / 4 * 4;
    std::vector<int64_t> pool_in(n_slot, -1);
    for (int64_t p = 0; p < d.n_pool; ++p) pool_in[qsa_warm_slot(p, n_slot)] = p;
    seen_table = 0;
    seen_slot = 0;
    for (int64_t t = 0; t < d.T; ++t) {
        bool by_table = false, by_slot = false;
        for (int64_t p = d.off; p < d.off + qsa_nv(s, t); ++p) {
            const float ex = d.exact[t * d.n_pool + p];
            by_table |= !same_bits(qsa_score(&d.nh[p * Q_H], -qsa_sign(t)), ex);
            // an empty slot is not counted: it may give the same score
            by_slot |= pool_in[p] >= 0 && !same_bits(qsa_score(&d.nh[pool_in[p] * Q_H], qsa_sign(t)), ex);
        }
        seen_table += by_table;
        seen_slot += by_slot;
    }
}

// a path the backend must take: lightning_indexer always, the qwen4.qsa_* ops in a GGML_HIP_GFX1103_FAST build
static bool qsa_path_required(qsa_path path) {
#ifdef GGML_HIP_GFX1103_FAST
    GGML_UNUSED(path);
    return true;
#else
    return path == QP_STOCK;
#endif
}

// 1 = ran, 0 = the op was not built or the backend does not take it, -1 = the graph failed
static int run_qsa(const qsa_data & d, qsa_path path, std::vector<int32_t> & picks, std::vector<float> & score) {
    graph_ctx g(48);
    ggml_tensor * q       = ggml_new_tensor_4d(g.ctx, GGML_TYPE_F32, Q_D, Q_H, d.T, 1);
    ggml_tensor * k_store = ggml_new_tensor_2d(g.ctx, GGML_TYPE_Q8_0, 2 * Q_D, d.n_pool);
    ggml_tensor * k_pool  = ggml_view_2d(g.ctx, k_store, Q_D, d.n_pool, k_store->nb[1], ggml_row_size(GGML_TYPE_Q8_0, Q_D));
    ggml_tensor * cells   = ggml_new_tensor_1d(g.ctx, GGML_TYPE_I32, d.n_pool);
    ggml_tensor * w       = ggml_new_tensor_4d(g.ctx, GGML_TYPE_F32, Q_H, d.T, 1, 1);
    ggml_tensor * m16     = ggml_new_tensor_4d(g.ctx, GGML_TYPE_F16, d.n_pool, d.T, 1, 1);
    ggml_tensor * m32     = ggml_new_tensor_4d(g.ctx, GGML_TYPE_I32, 2, d.T, 1, 1);
    ggml_tensor * t_qs = nullptr, * t_d = nullptr, * slots = nullptr, * slots_c = nullptr, * cold = nullptr, * k_warm = nullptr;
    ggml_tensor * sc = nullptr, * pk = nullptr;
    const int64_t k = std::min<int64_t>(Q_K, d.n_pool);
    switch (path) {
        case QP_STOCK: {
            ggml_tensor * gathered = ggml_reshape_3d(g.ctx, ggml_get_rows(g.ctx, k_pool, cells), Q_D, 1, d.n_pool);
            sc = ggml_lightning_indexer(g.ctx, q, gathered, w, m16);
        } break;
#ifdef GGML_HIP_GFX1103_FAST
        case QP_VEC:
        case QP_VEC_RANGE:
            if (!ggml_qwen4_qsa_indexer_enabled()) return 0;
            sc = ggml_qwen4_try_qsa_indexer(g.ctx, q, k_pool, cells, w, path == QP_VEC ? m16 : m32);
            break;
        case QP_KCMP:
        case QP_KCMP_WARM: {
            if (!ggml_qwen4_qsa_kcmp_enabled()) return 0;
            const int64_t n_slot = path == QP_KCMP ? 4 : (d.n_pool + 3) / 4 * 4;
            t_qs  = ggml_new_tensor_2d(g.ctx, GGML_TYPE_I8,  Q_D, n_slot);
            t_d   = ggml_new_tensor_2d(g.ctx, GGML_TYPE_F16, Q_D / 32, n_slot);
            slots = ggml_new_tensor_1d(g.ctx, GGML_TYPE_I32, d.n_pool);
            ggml_tensor * k_src = k_pool;
            if (path == QP_KCMP_WARM) {
                // a cold step first: it reads k_table and copies pool p into slot qsa_warm_slot(p). The warm step, scored and selected
                // here, reads those slots; its k_table holds the negated keys, so a read of k_table gives other scores
                slots_c = ggml_new_tensor_1d(g.ctx, GGML_TYPE_I32, d.n_pool);
                cold = ggml_qwen4_try_qsa_indexer_kcmp(g.ctx, q, k_pool, cells, w, m16, t_qs, t_d, slots_c);
                if (cold == nullptr || !ggml_backend_dev_supports_op(g_dev, cold)) return 0;
                k_warm = ggml_new_tensor_2d(g.ctx, GGML_TYPE_Q8_0, 2 * Q_D, d.n_pool);
                k_src  = ggml_view_2d(g.ctx, k_warm, Q_D, d.n_pool, k_warm->nb[1], ggml_row_size(GGML_TYPE_Q8_0, Q_D));
            }
            sc = ggml_qwen4_try_qsa_indexer_kcmp(g.ctx, q, k_src, cells, w, m16, t_qs, t_d, slots);
        } break;
        case QP_CERT:
        case QP_CERT_RANGE:
            if (!ggml_qwen4_qsa_indexer_topk_enabled()) return 0;
            pk = ggml_qwen4_try_qsa_indexer_topk(g.ctx, q, k_pool, cells, w, path == QP_CERT ? m16 : m32, (int32_t) k);
            break;
#endif
        default:
            return 0;
    }
    if (sc == nullptr && pk == nullptr) return 0;
    if (!ggml_backend_dev_supports_op(g_dev, sc ? sc : pk)) return 0;
    if (sc) {
        pk = ggml_top_k(g.ctx, sc, (int) k);
    }
    ggml_cgraph * gf = ggml_new_graph(g.ctx);
    if (cold) {
        ggml_build_forward_expand(gf, cold);
    }
    ggml_build_forward_expand(gf, pk);
    if (!g.alloc()) return -1;
    ggml_backend_tensor_set(q, d.q.data(), 0, ggml_nbytes(q));
    ggml_backend_tensor_set(k_store, d.k_raw.data(), 0, ggml_nbytes(k_store));
    ggml_backend_tensor_set(cells, d.cells.data(), 0, ggml_nbytes(cells));
    ggml_backend_tensor_set(w, d.w.data(), 0, ggml_nbytes(w));
    ggml_backend_tensor_set(m16, d.m16.data(), 0, ggml_nbytes(m16));
    ggml_backend_tensor_set(m32, d.m32.data(), 0, ggml_nbytes(m32));
    if (k_warm) {
        ggml_backend_tensor_set(k_warm, d.k_warm.data(), 0, ggml_nbytes(k_warm));
    }
    if (slots) {
        // kcompact: every pool reads k_table; warm: pool p reads its slot, which the cold step fills (slot -2 - v for v <= -2)
        std::vector<int32_t> s(d.n_pool, -1);
        if (slots_c) {
            std::vector<int32_t> c(d.n_pool);
            for (int64_t p = 0; p < d.n_pool; ++p) {
                s[p] = qsa_warm_slot(p, t_qs->ne[1]);
                c[p] = -2 - s[p];
            }
            ggml_backend_tensor_set(slots_c, c.data(), 0, ggml_nbytes(slots_c));
        }
        std::vector<uint8_t> z(ggml_nbytes(t_qs), 0);
        ggml_backend_tensor_set(slots, s.data(), 0, ggml_nbytes(slots));
        ggml_backend_tensor_set(t_qs, z.data(), 0, ggml_nbytes(t_qs));
        // warm: NaN scales until the copy, so a slot read before its copy does not give the exact scores
        std::vector<uint8_t> zd(ggml_nbytes(t_d), slots_c ? 0xff : 0);
        ggml_backend_tensor_set(t_d, zd.data(), 0, ggml_nbytes(t_d));
    }
    if (ggml_backend_graph_compute(g_backend, gf) != GGML_STATUS_SUCCESS) return -1;
    picks.resize(k * d.T);
    ggml_backend_tensor_get(pk, picks.data(), 0, ggml_nbytes(pk));
    score.clear();
    if (sc) {
        score.resize(d.n_pool * d.T);
        ggml_backend_tensor_get(sc, score.data(), 0, ggml_nbytes(sc));
    }
    return 1;
}

static void test_qsa() {
    const qsa_layout layouts[] = { { 0, 0 }, { 1024, -1 }, { 1025, 1 }, { 2047, -2 }, { 2048, 37 }, { 4100, 3000 }, { 65537, 64000 } };
    const int64_t Ts[] = { 4, 16 };
    bool mut_score = false, mut_set = false, mut_nan = false;
    int64_t n_tried[QP_COUNT] = {}, n_ran[QP_COUNT] = {};
    for (qsa_seg kind : { QS_BAND, QS_ZERO, QS_QUANT }) {
        const qsa_segment s = make_qsa_segment(kind, 77 + (uint32_t) kind);
        // per token: the expected live set (positions in the segment) and the sets the paths gave
        std::map<int64_t, std::set<std::vector<int32_t>>> live_sets;
        int64_t n_runs = 0;
        for (const qsa_layout & L0 : layouts) {
            qsa_layout L = L0;
            if (L.n_pool == 0) L.n_pool = s.n;
            if (L.off == -1) L.off = L.n_pool - s.n;
            if (L.off == -2) L.off = (L.n_pool - s.n) / 2;
            for (int64_t T : Ts) {
                const qsa_data d = make_qsa_data(s, L, T, 900 + (uint32_t) (L.n_pool + T));
                for (qsa_path path : { QP_STOCK, QP_VEC, QP_VEC_RANGE, QP_KCMP, QP_KCMP_WARM, QP_CERT, QP_CERT_RANGE }) {
                    const bool vec_path = path == QP_VEC || path == QP_VEC_RANGE || path == QP_KCMP || path == QP_KCMP_WARM;
                    const bool cert_path = path == QP_CERT || path == QP_CERT_RANGE;
                    // the shapes the graph of Qwen4 gives each path: vec and kcompact below 8 tokens, the cert op from 8 tokens and
                    // max(2048, 4 * 512) pools
                    if ((vec_path && T >= 8) || (cert_path && (T < 8 || L.n_pool < 2048))) continue;
                    std::vector<int32_t> picks;
                    std::vector<float> score;
                    n_tried[path]++;
                    const int rc = run_qsa(d, path, picks, score);
                    if (rc == 0) {
                        if (qsa_path_required(path)) {
                            check(false, "qsa %-5s %s pools %5lld off %5lld T %2lld: the op was refused", QS_NAME[kind], QP_NAME[path],
                                  (long long) L.n_pool, (long long) L.off, (long long) T);
                        }
                        continue;
                    }
                    if (rc < 0) {
                        check(false, "qsa %-5s %s pools %5lld off %5lld T %2lld: the graph failed", QS_NAME[kind], QP_NAME[path],
                              (long long) L.n_pool, (long long) L.off, (long long) T);
                        continue;
                    }
                    n_runs++;
                    n_ran[path]++;
                    const int64_t k = std::min<int64_t>(Q_K, d.n_pool);
                    int64_t bad_score = 0, bad_set = 0, plateau_rows = 0;
                    for (int64_t t = 0; t < T; ++t) {
                        const float * ex = d.exact.data() + t * d.n_pool;
                        if (!score.empty()) {
                            const float * sr = score.data() + t * d.n_pool;
                            const int64_t row_bad = score_diff(sr, ex, d.n_pool);
                            bad_score += row_bad;
                            if (!mut_score && kind == QS_BAND) {
                                // a +0 score as -0: the bit compare must see it
                                int64_t z = 0;
                                while (z < d.n_pool && !(ex[z] == 0.0f)) z++;
                                std::vector<float> m(ex, ex + d.n_pool);
                                if (z < d.n_pool) m[z] = -0.0f;
                                check(z < d.n_pool && m[z] == ex[z] && score_diff(m.data(), ex, d.n_pool) == 1,
                                      "mutation: a +0 score written as -0 is seen by the bit compare");
                                mut_score = true;
                            }
                            if (!mut_nan && row_bad == 0 && d.n_pool > qsa_nv(s, t)) {
                                // a negative NaN for the -inf of a hidden pool that TOP_K did not pick: it sorts below -inf, so the picks
                                // stay the same, and the score compare alone must see it
                                const std::vector<int32_t> pr(picks.begin() + t * k, picks.begin() + (t + 1) * k);
                                int64_t h = 0;
                                while (h < d.n_pool && !(same_bits(ex[h], -INFINITY) && std::find(pr.begin(), pr.end(), (int32_t) h) == pr.end())) h++;
                                std::vector<float> m(sr, sr + d.n_pool);
                                if (h < d.n_pool) m[h] = from_bits(0xffc00000u);
                                const bool same_picks = h < d.n_pool && sorted_prefix(model_order(m.data(), d.n_pool, true), k) == sorted_prefix(pr, k);
                                check(same_picks && score_diff(m.data(), ex, d.n_pool) == 1, "mutation: a negative NaN for the -inf of hidden pool "
                                      "%lld (not picked, the picks of TOP_K stay the same: %s) is seen by the score compare", (long long) h,
                                      same_picks ? "yes" : "no");
                                mut_nan = true;
                            }
                        }
                        // expected: the model over the visible pools of the sequence
                        const int64_t nv = qsa_nv(s, t);
                        std::vector<float> vis(ex + d.off, ex + d.off + nv);
                        const std::vector<int32_t> md = model_order(vis.data(), nv, true);
                        const int64_t kk = std::min<int64_t>(k, nv);
                        std::vector<int32_t> want = sorted_prefix(md, kk);
                        plateau_rows += vis[md[kk - 1]] == 0.0f && nv > kk;
                        std::vector<int32_t> got;
                        int64_t bad_pick = 0;
                        for (int64_t i = 0; i < k; ++i) {
                            const int32_t p = picks[t * k + i];
                            if (p < 0 || p >= d.n_pool) {
                                // the cert op writes -1 for an invisible pick, TOP_K only columns of the row
                                bad_pick += !(cert_path && p == -1);
                                continue;
                            }
                            if (cert_path || score[t * d.n_pool + p] > -INFINITY) {
                                got.push_back(p - (int32_t) d.off);
                            }
                        }
                        std::sort(got.begin(), got.end());
                        bad_set += got != want || bad_pick != 0;
                        live_sets[t].insert(got);
                        if (!mut_set && kind == QS_BAND && got == want) {
                            int32_t in = -1, out = -1;
                            std::vector<int32_t> mut = got;
                            const bool found = find_tie_swap(vis.data(), md, kk, in, out);
                            if (found) {
                                std::replace(mut.begin(), mut.end(), in, out);
                                std::sort(mut.begin(), mut.end());
                            }
                            check(found && mut != want, "mutation: a pick set with one +0 pool moved (pool %d -> %d) is seen", in, out);
                            mut_set = true;
                        }
                    }
                    // warm: a read of k_table and a read of slot p must each change a visible score of some token
                    int64_t seen_table = 1, seen_slot = 1;
                    std::string fixture;
                    if (path == QP_KCMP_WARM) {
                        qsa_warm_seen(d, s, seen_table, seen_slot);
                        fixture = "; tokens that see a read of k_table / of slot p: " + std::to_string(seen_table) + " / " +
                                  std::to_string(seen_slot) + " of " + std::to_string(T);
                    }
                    check(bad_score == 0 && bad_set == 0 && seen_table > 0 && seen_slot > 0, "qsa %-5s %-34s pools %5lld off %5lld T %2lld: "
                          "scores %s %lld differ; live picks vs model: %lld of %lld tokens differ (%lld tokens with rank %lld on +0)%s",
                          QS_NAME[kind], QP_NAME[path], (long long) L.n_pool, (long long) L.off, (long long) T,
                          score.empty() ? "(none)" : "bit for bit:", (long long) bad_score, (long long) bad_set, (long long) T,
                          (long long) plateau_rows, (long long) k, fixture.c_str());
                }
            }
        }
        size_t max_sets = 0;
        for (const auto & e : live_sets) max_sets = std::max(max_sets, e.second.size());
        check(max_sets == 1, "qsa %-5s: every token has one live set over %lld runs (layouts, T, paths): at most %zu sets", QS_NAME[kind],
              (long long) n_runs, max_sets);
    }
    // the shapes of each path are a fixed list (3 segments x 7 layouts; T 4 for vec and kcompact, T 16 from 2048 pools for the cert
    // op): a required path ran all of them, a path that is not built none
    static const int64_t want_runs[QP_COUNT] = { 42, 21, 21, 21, 21, 9, 9 };
    bool runs_ok = true;
    std::string runs;
    for (int p = 0; p < QP_COUNT; ++p) {
        const bool req = qsa_path_required((qsa_path) p);
        runs_ok &= n_tried[p] == want_runs[p] && n_ran[p] == (req ? want_runs[p] : 0);
        runs += std::string(p ? ", " : "") + QP_NAME[p] + " " + std::to_string(n_ran[p]) + "/" + std::to_string(n_tried[p]) + " (want " +
                std::to_string(req ? want_runs[p] : 0) + "/" + std::to_string(want_runs[p]) + (req ? ")" : ", not built)");
    }
    check(runs_ok, "qsa: runs per path (ran / shapes): %s", runs.c_str());
}

// --bench: time per op (64 ops per graph on a GPU, 4 on the CPU, median of 15 graphs) of ARGSORT of router rows (256 experts) and of
// TOP_K of indexer rows
static void bench() {
    struct shape { ggml_op op; int64_t ncols, nrows; };
    const shape shapes[] = {
        { GGML_OP_ARGSORT,  256,    1 }, { GGML_OP_ARGSORT, 256,    4 }, { GGML_OP_ARGSORT,  256,    5 }, { GGML_OP_ARGSORT, 256,    8 },
        { GGML_OP_ARGSORT,  256,   16 }, { GGML_OP_ARGSORT, 256,   64 }, { GGML_OP_ARGSORT,  256,  512 }, { GGML_OP_ARGSORT, 256, 1024 },
        { GGML_OP_TOP_K,    700,    1 }, { GGML_OP_TOP_K,  1024,    4 }, { GGML_OP_TOP_K,   1024,   16 }, { GGML_OP_TOP_K,  1024, 1024 },
        { GGML_OP_TOP_K,   4100,    4 }, { GGML_OP_TOP_K,  4100,   16 },
    };
    const int n_rep = g_gpu ? 64 : 4;
    for (int pass = 0; pass < 2; ++pass) { // pass 0 warms the clocks up
        for (const shape & sh : shapes) {
            graph_ctx g(n_rep + 8);
            ggml_tensor * src = ggml_new_tensor_2d(g.ctx, GGML_TYPE_F32, sh.ncols, sh.nrows);
            ggml_cgraph * gf = ggml_new_graph(g.ctx);
            for (int i = 0; i < n_rep; ++i) {
                ggml_tensor * t = sh.op == GGML_OP_ARGSORT ? ggml_argsort(g.ctx, src, GGML_SORT_ORDER_DESC) : ggml_top_k(g.ctx, src, 512);
                ggml_build_forward_expand(gf, t);
            }
            if (!g.alloc()) continue;
            std::vector<float> x;
            if (sh.op == GGML_OP_ARGSORT) {
                x = route_logits(sh.nrows, 5); // router rows, a quarter with ties
            } else {
                x.resize(sh.ncols * sh.nrows);
                for (int64_t r = 0; r < sh.nrows; ++r) {
                    const std::vector<float> seg = make_segment(SEG_PLATEAU, std::min<int64_t>(sh.ncols, 900), 11 + (uint32_t) r);
                    std::fill(x.begin() + r * sh.ncols, x.begin() + (r + 1) * sh.ncols, -INFINITY);
                    std::copy(seg.begin(), seg.end(), x.begin() + r * sh.ncols);
                }
            }
            ggml_backend_tensor_set(src, x.data(), 0, ggml_nbytes(src));
            ggml_backend_graph_compute(g_backend, gf);
            std::vector<double> t;
            for (int it = 0; it < 15; ++it) {
                const int64_t t0 = ggml_time_us();
                ggml_backend_graph_compute(g_backend, gf);
                t.push_back((double) (ggml_time_us() - t0) / n_rep);
            }
            std::sort(t.begin(), t.end());
            if (pass == 1) {
                printf("BENCH %-7s ncols %5lld nrows %5lld: %9.2f us per op (min %9.2f)\n", sh.op == GGML_OP_ARGSORT ? "ARGSORT" : "TOP_K",
                       (long long) sh.ncols, (long long) sh.nrows, t[t.size() / 2], t[0]);
            }
        }
    }
}

int main(int argc, char ** argv) {
    const char * backend_name = argc > 1 ? argv[1] : "CPU";
    const bool child = argc > 3 && strcmp(argv[2], "--routing-child") == 0;
    const bool do_bench = argc > 2 && strcmp(argv[2], "--bench") == 0;

#ifdef GGML_HIP_GFX1103_FAST
    // the entries of the qwen4.qsa_* ops are on for this architecture only
    ggml_kperf_set_model("qwen4exp");
#endif
    ggml_backend_load_all();
    g_dev = ggml_backend_dev_by_name(backend_name);
    if (!g_dev) {
        fprintf(stderr, "test-sort-ties: no backend device %s\n", backend_name);
        return 1;
    }
    g_backend = ggml_backend_dev_init(g_dev, nullptr);
    if (!g_backend) {
        fprintf(stderr, "test-sort-ties: cannot start %s\n", backend_name);
        return 1;
    }
    const auto type = ggml_backend_dev_type(g_dev);
    g_gpu = type == GGML_BACKEND_DEVICE_TYPE_GPU || type == GGML_BACKEND_DEVICE_TYPE_IGPU;

    if (child) {
        const bool ok = write_routing(argv[3]);
        ggml_backend_free(g_backend);
        return ok ? 0 : 1;
    }

    if (do_bench) {
        ggml_time_init();
        bench();
        ggml_backend_free(g_backend);
        return 0;
    }

    printf("test-sort-ties on %s (%s)\n", backend_name, ggml_backend_dev_description(g_dev));
    test_sort();
    test_routing(backend_name);
    test_qsa();
    ggml_backend_free(g_backend);

    printf("%d checks passed, %d failed: %s\n", g_pass, g_fail, g_fail == 0 && g_pass > 0 ? "ALL OK" : "FAILED");
    return g_fail == 0 && g_pass > 0 ? 0 : 1;
}
