// Standalone GPU fixture for hip.fa_rows_f16 (ggml/src/ggml-cuda/fattn-common.cuh, ggml_cuda_q8_0_to_f16_rows in convert.cu):
// FLASH_ATTN_EXT over K/V row lists (ggml_flash_attn_ext_rows, the kv_rows of a unified KV cache) with Q8_0 K and V on gfx1103.
// The F16 copies of K and V hold only the listed rows and the kernel reads them through the identity list.
//
// Every case runs in two child processes: "fast" (all entries on, GGML_KPERF_TRACE=hip.fa_rows_f16,qwen35moe.pfkeep,qwen35moe.pfplanar,
// qwen35moe.pfslice,qwen35moe.fa8q8) and "ref" (GGML_KPERF_OFF=hip.fa_rows_f16: F16 copies of all rows of K/V, the path before the entry).
// For each case:
//   1. the outputs of fast and ref are BIT-EXACT (0 ULP) and finite;
//   2. fast logs HIP_FA_ROWS_F16_HIT exactly when the case wants the compact copies (and the prefill kernel hits the case names);
//   3. the allocation size of the op (ggml_backend_buft_get_alloc_size) is smaller in fast than in ref when the case wants the compact copies,
//      equal otherwise.
// The cells that no list names hold Q8_0 blocks with scale NaN, also cell 0 (the padding rows of a list read the first row of the list, not
// row 0): a read of an unlisted row shows up as a NaN output. Cases: one list and several (slices), scattered cells and a block at the end of a long cache (a shallow sequence
// next to a deep one), the qwen4exp prefill kernels (pfkeep with pfplanar, pfslice for 1024 tokens), fa8q8 for 8 tokens (reads Q8_0, no copies),
// the generic MMA kernel of another arch (non-planar copies), heads of 128 values (the generic row conversion dequantize_q8_0_f16_rows), 4 query
// heads per KV head (qwen35), and the guards (lists with as many rows as K/V, F16 K/V, K/V with the heads apart: a non-transposed
// [D, rows, heads] tensor, whose row copies would get heads times the row stride of the input that the 32-bit offset guards of the kernels check,
// Q8_0 K with F16 V, V a view of K). K/V views that start one block (34 bytes) into their tensor: the row conversion reads data that is not
// 4-byte aligned. HIP graphs: one graph computed three times, the list changed before the third compute (a replay when the second one
// captured the graph): the copies must hold the rows of the new list (the third output against the reference with the same lists).
//
//   hip-fa-rows ABS_LIBDIR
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
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

static void check(bool ok, const char * what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        std::exit(1);
    }
}

static int g_rows_hits   = 0;
static int g_pfkeep_hits = 0;
static int g_planar_hits = 0;
static int g_slice_hits  = 0;
static int g_fa8q8_hits  = 0;

static void log_cb(ggml_log_level level, const char * text, void *) {
    if (std::strstr(text, "HIP_FA_ROWS_F16_HIT"))   { g_rows_hits++;   return; }
    if (std::strstr(text, "Q35MOE_PFKEEP_HIT"))     { g_pfkeep_hits++; return; }
    if (std::strstr(text, "Q35MOE_PFPLANAR_HIT"))   { g_planar_hits++; return; }
    if (std::strstr(text, "Q35MOE_PFSLICE_HIT"))    { g_slice_hits++;  return; }
    if (std::strstr(text, "Q35MOE_FA8Q8_HIT"))      { g_fa8q8_hits++;  return; }
    if (level != GGML_LOG_LEVEL_DEBUG && level != GGML_LOG_LEVEL_INFO) {
        std::fputs(text, stderr);
    }
}

enum list_kind {
    LIST_SCATTER, // a random sorted subset of the cells
    LIST_TAIL,    // a block of cells at the end of the cache, the cells before it belong to another sequence
};

struct fa_case {
    const char * name;
    const char * arch;     // model scope of the kperf entries (qwen4exp: the prefill kernels of qwen35moe)
    int64_t      n_cells;  // rows of the K/V view (the cells of the cache)
    int64_t      n_list;   // listed cells per slice (the rest of the list is padding -1)
    int64_t      n_pad;    // length of a list (kv_rows->ne[0], a multiple of 256)
    int64_t      n_slices; // lists (kv_rows->ne[1]) = sequences of Q (ne[3])
    int64_t      T;        // tokens per slice
    list_kind    kind;
    ggml_type    kv_type;
    bool         want_rows;   // compact copies (HIP_FA_ROWS_F16_HIT)
    bool         want_less;   // a smaller allocation of the op (also without copies: fa8q8 runs, the size is the one of the MMA kernel)
    int          want_pfkeep; // with want_rows: the prefill kernel that ran (-1: not checked)
    int          want_slice;
    int          want_fa8q8;
    int64_t      dkq = 256;           // head size of Q, K and V
    int64_t      nhk = 2;             // KV heads
    int64_t      nhq = 16;            // query heads (8 per KV head by default)
    bool         heads_apart = false; // K/V as [D, cells, heads] with head h of all cells together (not the layout of the KV cache)
    ggml_type    v_type      = GGML_TYPE_COUNT; // V, GGML_TYPE_COUNT: kv_type
    bool         v_is_k      = false; // V a second view of the tensor of K
    bool         block_off   = false; // K and V views one block into tensors with one more cell (data not 4-byte aligned)
    bool         replay      = false; // 3 computes of one graph, another list (cells of the same count) before the third
};

static ggml_type v_type_of(const fa_case & c) {
    return c.v_type == GGML_TYPE_COUNT ? c.kv_type : c.v_type;
}

static ggml_fp16_t nan_h() {
    const uint16_t bits = 0x7e00;
    ggml_fp16_t h;
    std::memcpy(&h, &bits, sizeof(h));
    return h;
}

struct case_data {
    std::vector<float>       q;
    std::vector<uint8_t>     k, v;
    std::vector<int32_t>     rows;
    std::vector<int32_t>     rows2; // replay: the lists of the third compute
    std::vector<ggml_fp16_t> mask;
};

static case_data make_case(const fa_case & c, uint32_t seed) {
    std::mt19937 gen(seed);
    case_data d;

    std::uniform_real_distribution<float> qdis(-1.0f, 1.0f);
    d.q.resize(size_t(c.dkq) * c.nhq * c.T * c.n_slices);
    for (float & x : d.q) {
        x = qdis(gen);
    }

    // the lists: disjoint cells per slice, padded with -1
    d.rows.assign(size_t(c.n_pad) * c.n_slices, -1);
    std::vector<bool> listed(c.n_cells, false);
    std::vector<int64_t> perm(c.n_cells);
    for (int64_t i = 0; i < c.n_cells; ++i) {
        perm[i] = i;
    }
    if (c.kind == LIST_SCATTER) {
        std::shuffle(perm.begin(), perm.end(), gen);
    } else {
        std::reverse(perm.begin(), perm.end());
    }
    int64_t next = 0;
    for (std::vector<int32_t> * rows : { &d.rows, &d.rows2 }) {
        if (rows == &d.rows2 && !c.replay) {
            break;
        }
        rows->assign(size_t(c.n_pad) * c.n_slices, -1);
        for (int64_t s = 0; s < c.n_slices; ++s) {
            std::vector<int32_t> cells;
            for (int64_t j = 0; j < c.n_list; ++j) {
                const int64_t cell = perm[next++];
                cells.push_back(int32_t(cell));
                listed[cell] = true;
            }
            std::sort(cells.begin(), cells.end());
            std::copy(cells.begin(), cells.end(), rows->begin() + s*c.n_pad);
        }
    }

    // K/V: random Q8_0 rows for the listed cells, scale NaN for the other cells
    const int64_t row_el = c.dkq * c.nhk;
    std::uniform_real_distribution<float> vdis(-0.5f, 0.5f);
    std::vector<float> f(row_el);
    for (std::vector<uint8_t> * t : { &d.k, &d.v }) {
        const ggml_type type  = t == &d.k ? c.kv_type : v_type_of(c);
        const size_t    row_b = ggml_row_size(type, row_el);
        t->resize(row_b * c.n_cells);
        for (int64_t cell = 0; cell < c.n_cells; ++cell) {
            uint8_t * dst = t->data() + row_b * cell;
            for (float & x : f) {
                x = vdis(gen);
            }
            ggml_quantize_chunk(type, f.data(), dst, 0, 1, row_el, nullptr);
            if (!listed[cell]) {
                if (type == GGML_TYPE_Q8_0) {
                    for (int64_t ib = 0; ib < row_el/32; ++ib) {
                        const ggml_fp16_t h = nan_h();
                        std::memcpy(dst + ib*34, &h, sizeof(h));
                    }
                } else {
                    for (int64_t i = 0; i < row_el; ++i) {
                        const ggml_fp16_t h = nan_h();
                        std::memcpy(dst + i*sizeof(h), &h, sizeof(h));
                    }
                }
            }
        }
        if (c.heads_apart) {
            // head h of cell r from (r*nhk + h)*hb to (h*n_cells + r)*hb
            const size_t hb = ggml_row_size(type, c.dkq);
            std::vector<uint8_t> tmp(t->size());
            for (int64_t cell = 0; cell < c.n_cells; ++cell) {
                for (int64_t h = 0; h < c.nhk; ++h) {
                    std::memcpy(tmp.data() + (h*c.n_cells + cell)*hb, t->data() + (cell*c.nhk + h)*hb, hb);
                }
            }
            t->swap(tmp);
        }
    }

    // mask: causal over the listed columns (token t of T sees the first n_list - T + 1 + t of them), finite values, -inf for the padding
    std::uniform_real_distribution<float> mdis(-0.5f, 0.25f);
    const ggml_fp16_t ninf = ggml_fp32_to_fp16(-INFINITY);
    d.mask.assign(size_t(c.n_pad) * c.T * c.n_slices, ninf);
    for (int64_t s = 0; s < c.n_slices; ++s) {
        for (int64_t t = 0; t < c.T; ++t) {
            ggml_fp16_t * row = d.mask.data() + (s*c.T + t)*c.n_pad;
            const int64_t n_vis = std::max<int64_t>(1, c.n_list - c.T + 1 + t);
            for (int64_t j = 0; j < n_vis; ++j) {
                row[j] = ggml_fp32_to_fp16(j % 7 == 0 ? mdis(gen) : 0.0f);
            }
        }
    }
    return d;
}

struct case_result {
    std::vector<float> out;
    uint64_t alloc = 0;
    int rows_hits = 0, pfkeep_hits = 0, planar_hits = 0, slice_hits = 0, fa8q8_hits = 0;
};

static case_result run_case(ggml_backend_t be, const fa_case & c, const case_data & d) {
    ggml_kperf_set_thread_model(c.arch);

    ggml_context * ctx = ggml_init({ ggml_tensor_overhead() * 16 + ggml_graph_overhead(), nullptr, true });
    ggml_tensor * k_raw, * v_raw, * k, * v;
    // block_off: the views start one block into tensors with one more cell
    const size_t off_k = c.block_off ? ggml_type_size(c.kv_type) : 0;
    const size_t off_v = c.block_off ? ggml_type_size(v_type_of(c)) : 0;
    if (!c.heads_apart) {
        // the layout of the KV cache: the heads of a cell side by side, the view [D, cells, heads]
        const int64_t n_raw = c.n_cells + (c.block_off ? 1 : 0);
        k_raw = ggml_new_tensor_3d(ctx, c.kv_type, c.dkq, c.nhk, n_raw);
        v_raw = c.v_is_k ? k_raw : ggml_new_tensor_3d(ctx, v_type_of(c), c.dkq, c.nhk, n_raw);
        k = ggml_view_4d(ctx, k_raw, c.dkq, c.n_cells, c.nhk, 1, k_raw->nb[2], k_raw->nb[1], k_raw->nb[2]*c.n_cells, off_k);
        v = ggml_view_4d(ctx, v_raw, c.dkq, c.n_cells, c.nhk, 1, v_raw->nb[2], v_raw->nb[1], v_raw->nb[2]*c.n_cells, c.v_is_k ? off_k : off_v);
    } else {
        // a non-transposed [D, cells, heads] tensor
        k_raw = k = ggml_new_tensor_3d(ctx, c.kv_type, c.dkq, c.n_cells, c.nhk);
        v_raw = v = ggml_new_tensor_3d(ctx, c.kv_type, c.dkq, c.n_cells, c.nhk);
    }
    ggml_tensor * q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, c.dkq, c.T, c.nhq, c.n_slices);
    ggml_tensor * m = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, c.n_pad, c.T, 1, c.n_slices);
    ggml_tensor * r = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, c.n_pad, c.n_slices);
    ggml_tensor * o = ggml_flash_attn_ext_rows(ctx, q, k, v, m, r, 1.0f / std::sqrt(float(c.dkq)), 0.0f, 0.0f);
    ggml_prec_set_acc(o, GGML_PREC_F32);

    ggml_backend_dev_t dev = ggml_backend_get_device(be);
    check(ggml_backend_dev_supports_op(dev, o), c.name);

    case_result res;
    res.alloc = ggml_backend_buft_get_alloc_size(ggml_backend_get_default_buffer_type(be), o);

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, o);
    ggml_gallocr_t ga = ggml_gallocr_new(ggml_backend_get_default_buffer_type(be));
    check(ggml_gallocr_alloc_graph(ga, gf), "alloc");

    ggml_backend_tensor_set(q, d.q.data(), 0, ggml_nbytes(q));
    ggml_backend_tensor_set(k_raw, d.k.data(), off_k, d.k.size());
    if (!c.v_is_k) {
        ggml_backend_tensor_set(v_raw, d.v.data(), off_v, d.v.size());
    }
    ggml_backend_tensor_set(m, d.mask.data(), 0, ggml_nbytes(m));
    ggml_backend_tensor_set(r, d.rows.data(), 0, ggml_nbytes(r));

    const int h0 = g_rows_hits, k0 = g_pfkeep_hits, p0 = g_planar_hits, s0 = g_slice_hits, f0 = g_fa8q8_hits;
    for (int i = 0; i < (c.replay ? 3 : 1); ++i) {
        if (i == 2) {
            ggml_backend_tensor_set(r, d.rows2.data(), 0, ggml_nbytes(r));
        }
        check(ggml_backend_graph_compute(be, gf) == GGML_STATUS_SUCCESS, "compute");
        ggml_backend_synchronize(be);
    }
    res.rows_hits   = g_rows_hits   - h0;
    res.pfkeep_hits = g_pfkeep_hits - k0;
    res.planar_hits = g_planar_hits - p0;
    res.slice_hits  = g_slice_hits  - s0;
    res.fa8q8_hits  = g_fa8q8_hits  - f0;

    res.out.resize(ggml_nelements(o));
    ggml_backend_tensor_get(o, res.out.data(), 0, ggml_nbytes(o));

    ggml_gallocr_free(ga);
    ggml_free(ctx);
    ggml_kperf_set_thread_model(nullptr);
    return res;
}

static void run_child(const char * libdir, const std::vector<fa_case> & cases, bool fast, const char * out_path) {
    if (fast) {
        unsetenv("GGML_KPERF_OFF");
        setenv("GGML_KPERF_TRACE", "hip.fa_rows_f16,qwen35moe.pfkeep,qwen35moe.pfplanar,qwen35moe.pfslice,qwen35moe.fa8q8", 1);
    } else {
        setenv("GGML_KPERF_OFF", "hip.fa_rows_f16", 1);
        setenv("GGML_KPERF_TRACE", "hip.fa_rows_f16", 1);
    }

    ggml_log_set(log_cb, nullptr);
    ggml_backend_load_all_from_path(libdir);
    ggml_backend_dev_t dev = ggml_backend_dev_by_name("ROCm0");
    check(dev != nullptr, "ROCm0 device");
    ggml_backend_t be = ggml_backend_dev_init(dev, nullptr);
    check(be != nullptr, "ROCm0 init");

    FILE * f = std::fopen(out_path, "wb");
    check(f != nullptr, "open out file");
    for (size_t ci = 0; ci < cases.size(); ++ci) {
        const case_data d = make_case(cases[ci], 4000u + 31u*uint32_t(ci));
        const case_result r = run_case(be, cases[ci], d);
        const uint64_t n = r.out.size();
        const int32_t hits[5] = { r.rows_hits, r.pfkeep_hits, r.planar_hits, r.slice_hits, r.fa8q8_hits };
        std::fwrite(&n, sizeof(n), 1, f);
        std::fwrite(r.out.data(), sizeof(float), n, f);
        std::fwrite(&r.alloc, sizeof(r.alloc), 1, f);
        std::fwrite(hits, sizeof(hits), 1, f);
    }
    std::fclose(f);
    ggml_backend_free(be);
    std::exit(0);
}

static std::vector<case_result> read_results(const char * path, size_t n_cases) {
    std::vector<case_result> res(n_cases);
    FILE * f = std::fopen(path, "rb");
    check(f != nullptr, "open result file");
    for (auto & r : res) {
        uint64_t n = 0;
        int32_t hits[5] = {};
        check(std::fread(&n, sizeof(n), 1, f) == 1, "fread n");
        r.out.resize(n);
        check(std::fread(r.out.data(), sizeof(float), n, f) == n, "fread out");
        check(std::fread(&r.alloc, sizeof(r.alloc), 1, f) == 1, "fread alloc");
        check(std::fread(hits, sizeof(hits), 1, f) == 1, "fread hits");
        r.rows_hits = hits[0]; r.pfkeep_hits = hits[1]; r.planar_hits = hits[2]; r.slice_hits = hits[3]; r.fa8q8_hits = hits[4];
    }
    std::fclose(f);
    return res;
}

int main(int argc, char ** argv) {
    // line-buffered: each line is one write, so it stays whole in a log that also takes stderr
    setvbuf(stdout, nullptr, _IOLBF, 0);
    check(argc >= 2, "usage: hip-fa-rows ABS_LIBDIR");
    const char * libdir = argv[1];

    const std::vector<fa_case> cases = {
        //  name                    arch        cells  list   pad  slices    T  kind          kv type         rows   less   pfkeep slice fa8q8
        { "q4_scatter_t64",        "qwen4exp", 16384,  2000,  2048, 1,   64, LIST_SCATTER, GGML_TYPE_Q8_0, true,  true,   1,  0,  0 },
        { "q4_tail_t64",           "qwen4exp", 65536,  3000,  3072, 1,   64, LIST_TAIL,    GGML_TYPE_Q8_0, true,  true,   1,  0,  0 },
        { "q4_tail_t1024_pfslice", "qwen4exp", 65536,  4000,  4096, 1, 1024, LIST_TAIL,    GGML_TYPE_Q8_0, true,  true,   1,  1,  0 },
        { "q4_slices3_t32",        "qwen4exp", 32768,   900,  1024, 3,   32, LIST_SCATTER, GGML_TYPE_Q8_0, true,  true,   1,  0,  0 },
        { "q4_tail_t8_fa8q8",      "qwen4exp", 65536,  2000,  2048, 1,    8, LIST_TAIL,    GGML_TYPE_Q8_0, false, true,  -1, -1,  1 },
        { "generic_scatter_t64",   "llama",    16384,  2000,  2048, 1,   64, LIST_SCATTER, GGML_TYPE_Q8_0, true,  true,   0,  0,  0 },
        { "generic_slices2_t48",   "llama",    16384,  1000,  1024, 2,   48, LIST_SCATTER, GGML_TYPE_Q8_0, true,  true,   0,  0,  0 },
        // heads of 128 values (the generic row conversion), 4 KV heads with 4 query heads each
        { "generic_d128_t64",      "llama",    16384,  2000,  2048, 1,   64, LIST_SCATTER, GGML_TYPE_Q8_0, true,  true,   0,  0,  0, 128, 4, 16 },
        { "generic_d128_slices2",  "llama",    16384,  1000,  1024, 2,   48, LIST_TAIL,    GGML_TYPE_Q8_0, true,  true,   0,  0,  0, 128, 2, 16 },
        // qwen35: 4 KV heads, 16 query heads
        { "q35_gqa4_scatter_t64",  "qwen35",   16384,  2000,  2048, 1,   64, LIST_SCATTER, GGML_TYPE_Q8_0, true,  true,  -1, -1,  0, 256, 4, 16 },
        { "q35_gqa4_slices2_t512", "qwen35",   32768,  1500,  1536, 2,  512, LIST_TAIL,    GGML_TYPE_Q8_0, true,  true,  -1, -1,  0, 256, 4, 16 },
        // guards: the lists have as many rows as K/V (2 x 1024 of 2048 cells), F16 K/V (no copies), K/V with the heads apart (copies of all rows)
        { "guard_rows_eq_cells",   "qwen4exp",  2048,  1000,  1024, 2,   64, LIST_SCATTER, GGML_TYPE_Q8_0, false, false, -1, -1, -1 },
        { "guard_f16_kv",          "qwen4exp", 16384,  2000,  2048, 1,   64, LIST_SCATTER, GGML_TYPE_F16,  false, false, -1, -1, -1 },
        { "guard_heads_apart",     "qwen4exp", 16384,  2000,  2048, 1,   64, LIST_SCATTER, GGML_TYPE_Q8_0, false, false, -1, -1, -1, 256, 2, 16, true },
        { "guard_heads_apart_d128","llama",    16384,  2000,  2048, 2,   48, LIST_TAIL,    GGML_TYPE_Q8_0, false, false, -1, -1, -1, 128, 4, 16, true },
        // guards: Q8_0 K with F16 V, V a view of K (copies of all rows)
        { "guard_q8_k_f16_v",      "qwen4exp", 16384,  2000,  2048, 1,   64, LIST_SCATTER, GGML_TYPE_Q8_0, false, false, -1, -1, -1, 256, 2, 16, false, GGML_TYPE_F16 },
        { "guard_v_is_k",          "qwen4exp", 16384,  2000,  2048, 1,   64, LIST_SCATTER, GGML_TYPE_Q8_0, false, false, -1, -1, -1, 256, 2, 16, false, GGML_TYPE_COUNT, true },
        // K/V data not 4-byte aligned (views one block into the tensors), the compact copies of the generic kernel
        { "generic_block_off_t64", "llama",    16384,  2000,  2048, 1,   64, LIST_SCATTER, GGML_TYPE_Q8_0, true,  true,   0,  0,  0, 256, 2, 16, false, GGML_TYPE_COUNT, false, true },
        { "generic_block_off_d128","llama",    16384,  1000,  1024, 2,   48, LIST_TAIL,    GGML_TYPE_Q8_0, true,  true,   0,  0,  0, 128, 4, 16, false, GGML_TYPE_COUNT, false, true },
        // HIP graphs: 3 computes, another list before the third
        { "replay_generic_t64",    "llama",    16384,  2000,  2048, 1,   64, LIST_SCATTER, GGML_TYPE_Q8_0, true,  true,   0,  0,  0, 256, 2, 16, false, GGML_TYPE_COUNT, false, false, true },
        { "replay_q35_slices2",    "qwen35",   32768,  1500,  1536, 2,   64, LIST_SCATTER, GGML_TYPE_Q8_0, true,  true,  -1, -1,  0, 256, 4, 16, false, GGML_TYPE_COUNT, false, false, true },
    };

    // the children write their results to new files of mkstemp in TMPDIR (default /tmp)
    const char * tmpdir = std::getenv("TMPDIR");
    const std::string tmp_dir = tmpdir && tmpdir[0] ? tmpdir : "/tmp";
    std::string p_fast = tmp_dir + "/hip-fa-rows-fast-XXXXXX";
    std::string p_ref  = tmp_dir + "/hip-fa-rows-ref-XXXXXX";
    for (std::string * p : { &p_fast, &p_ref }) {
        const int fd = mkstemp(p->data());
        check(fd >= 0, "temporary file");
        close(fd);
    }

    for (int fast = 1; fast >= 0; --fast) {
        const pid_t pid = fork();
        check(pid >= 0, "fork");
        if (pid == 0) {
            run_child(libdir, cases, fast != 0, fast ? p_fast.c_str() : p_ref.c_str());
        }
        int status = 0;
        waitpid(pid, &status, 0);
        check(WIFEXITED(status) && WEXITSTATUS(status) == 0, fast ? "fast child" : "ref child");
    }

    const auto v_fast = read_results(p_fast.c_str(), cases.size());
    const auto v_ref  = read_results(p_ref.c_str(),  cases.size());
    std::remove(p_fast.c_str());
    std::remove(p_ref.c_str());

    int n_fail = 0;
    for (size_t i = 0; i < cases.size(); ++i) {
        const fa_case     & c = cases[i];
        const case_result & a = v_fast[i];
        const case_result & b = v_ref[i];

        size_t bit_diffs = 0, non_finite = 0;
        for (size_t j = 0; j < std::min(a.out.size(), b.out.size()); ++j) {
            uint32_t ua, ub;
            std::memcpy(&ua, &a.out[j], 4);
            std::memcpy(&ub, &b.out[j], 4);
            bit_diffs  += ua != ub;
            non_finite += !std::isfinite(a.out[j]);
        }
        bool ok = a.out.size() == b.out.size() && !a.out.empty() && bit_diffs == 0 && non_finite == 0;
        // a replay case runs the host code of the op 3 times, or 2 if the third compute replays a captured HIP graph
        const int n_host_min = c.replay ? 2 : 1;
        const int n_host_max = c.replay ? 3 : 1;
        ok = ok && b.rows_hits == 0 && (c.want_rows ? a.rows_hits >= n_host_min && a.rows_hits <= n_host_max : a.rows_hits == 0);
        ok = ok && (c.want_less ? a.alloc < b.alloc : a.alloc == b.alloc);
        if (c.want_pfkeep >= 0) {
            ok = ok && a.pfkeep_hits == c.want_pfkeep && (c.want_pfkeep == 0 || a.planar_hits == 1);
        }
        if (c.want_slice >= 0) {
            ok = ok && a.slice_hits == c.want_slice;
        }
        if (c.want_fa8q8 >= 0) {
            ok = ok && a.fa8q8_hits == c.want_fa8q8;
        }
        std::printf("%s %-22s: bit_diffs=%zu non_finite=%zu rows_hit=%d (ref %d) alloc %.2f MiB vs ref %.2f MiB (pfkeep=%d pfplanar=%d pfslice=%d fa8q8=%d)\n",
            ok ? "PASS" : "FAIL", c.name, bit_diffs, non_finite, a.rows_hits, b.rows_hits, a.alloc / 1048576.0, b.alloc / 1048576.0,
            a.pfkeep_hits, a.planar_hits, a.slice_hits, a.fa8q8_hits);
        n_fail += !ok;
    }

    if (n_fail) {
        std::printf("%d OF %zu CASES FAILED\n", n_fail, cases.size());
        return 1;
    }
    std::printf("ALL %zu CASES PASSED\n", cases.size());
    return 0;
}
