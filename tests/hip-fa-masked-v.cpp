// Standalone gfx1103 GPU fixture: FLASH_ATTN_EXT must not depend on the K/V data of the mask columns that no query of the op sees, nor on the
// row that the padding entries (-1) of a K/V row list would read (row 0, a cell of another sequence).
// With WMMA on gfx11 the PV product of a masked key is P = +0 times V, which is -0 where V < 0, and the WMMA sums round differently with
// -0 products than with +0 products: the output depended on the sign of the V values in such cells (the cells after a prompt that an earlier
// request wrote, the cells that a QSA selection never picks, cell 0 under the padding of a list). The kernels that read K/V through a row list
// take +0 for the V of a negative entry (flash_attn_load_tile, the copies of hip.fa_rows_f16, the prefill kernels of qwen35-pfattn.cuh and
// qwen35-pfslice.cuh, qwen35moe.fa8q8, the verification kernels qwen35moe.fagqa / fagqa4 / fa4valu / fa4pipe, qwen35.fagqa / fagqa4), and
// an op without a list reads K/V through a list with -1 for the columns that no query sees (flash_attn_masked_rows in fattn-common.cuh).
// Each case runs FLASH_ATTN_EXT on ROCm0 three times (seven with the row 0 poison below) with K/V in the layout of the KV cache:
//   - ops without a list: the hidden cells (no query sees them) hold A: other K and V >= 0, B: other K and V <= 0, Z: zeros;
//   - ops with a row list (ggml_flash_attn_ext_rows, padding -1 after the cells of each sequence): cell 0, in no list, holds A, B or Z.
// A, B and Z must give the same output, bit for bit, and it must be finite. The cases run in child processes with the kperf entries on, with
// every entry that the FLASH_ATTN_EXT code reads off (FA_REF_OFF of hip-fa-ref.h: the stock kernels; not GGML_KPERF_OFF=all, which also
// turns off the hip family) and with one entry of a list kernel off at a time (for the prefill kernels: their base kernels run);
// the output of A must be the same bit for bit in all of them (the list kernels give the results of the stock kernel), except for the sparse
// cases (the sparse kernels sum other tiles than the dense one). The run with the entries on must print the trace line of the kernel that a
// case is for (in arm A). The run with FA_REF_OFF first checks that every entry of FA_ENTRIES (the same entries by id, not read from
// FA_REF_OFF) is off for every model scope of the cases (llama, qwen35, qwen35moe, qwen4exp: not a query of the GPU); an entry that is still
// on stops the run before any backend is loaded. Its cases must also print no trace line in any arm, but that silence shows only the
// entries that print trace lines (hip.sparse_wmma, the two pfattn bases and the qwen35moe.fagqa4 base do not).
// A run sends a record per case to the parent: its run, its case, its verdict and the hash of A. The parent takes a record only if it is
// complete and is the next one of the run that it started: a FAIL verdict of such a record counts even if the exit status of the run is lost.
// The hashes of A of a run are compared with those of run 0 as soon as the run sent all its records (a later invalid run keeps the FAIL).
// Exit: 0 all checks passed, 1 a check failed (also when a later run then stopped in its preflight, could not be started or waited for, or
// its results are incomplete), 2 no check failed but the setup is invalid (a bad argument, the reference preflight stopped, a run cannot be
// started (pipe, fork) or waited for (waitpid), a run cannot send its results, or the results of a run are incomplete).
// "hip-fa-masked-v ABS_LIBDIR --preflight" runs only that check with FA_REF_OFF, in the process itself, without a backend (exit 0 or 2);
// it is not a run of the fixture.
// Cases without a list: the two QSA ubatch shapes of a 4619-token Qwen4 prompt (1024 tokens over 3072 cells with a mask scan, 519 tokens over
// 3840 cells with cells after the prompt), 1024 tokens over 4096 cells with QSA (qwen35moe.pfslice on a list of flash_attn_masked_rows whose
// first tile is padding: the copy for a list without a first entry), causal prompts with cells after the prompt (head sizes 256, 128 and 64, Stream-K with a fixup, 4 query
// heads per KV head, two sequences with a slice each), 6 and 8 tokens (qwen35moe.fa8q8), F16 K/V with 3 to 64 tokens (no copy of V), and QSA
// over 8192 cells (hip.sparse_wmma with 64 tokens, hip.fasparse_dec with 2 tokens: a compacted list with padding).
// Cases with a list (Q8_0 and F16 K/V): 64 tokens (hip.fa_rows_f16 and qwen35moe.pfkeep), 1024 tokens (qwen35moe.pfslice), 8 (fa8q8), 1 (fagqa),
// 2 and 3 (fagqa4 with fa4valu), 4 over 16384 rows (fa4pipe), two sequences, and the qwen35 shapes (4 query heads per KV head: qwen35.fagqa,
// qwen35.fagqa4, the prefill kernels of qwen35), and qwen4exp (the dense shallow ubatches).
// Row 0 poison: a padding entry of a list must not read row 0 of the K/V view, which can be a cell of another sequence (ggml_cuda_fa_row in
// fattn-common.cuh): it reads the row of the first entry of its list, and no K/V row (+0) when the list has no first entry. So each case with a
// list, and each case without a list whose cell 0 no query sees (its list of flash_attn_masked_rows starts with -1), runs four more times with
// the data of A and NaN or +Inf in all K values or in all V values of cell 0: the output must be the one of A, bit for bit, and finite (NaN or
// Inf in K made the scores of the padding entries NaN despite the mask, and the whole row of a token NaN). Cases with an empty list (the last
// sequence has no cells and its queries see nothing): its output only has to be the same in all arms, the other sequences must be finite.
// The list cases for this: qwen35 with F16 K/V (1, 2, 4, 8 tokens, 16 and 64 tokens through the prefill kernels, two
// sequences), qwen35moe with two sequences, and empty lists for each list kernel.
//   hip-fa-masked-v ABS_LIBDIR [--preflight]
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
#include <map>
#include <random>
#include <set>
#include <string>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

namespace {

void check(bool ok, const char * what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        std::exit(1);
    }
}

enum mask_kind {
    MASK_CAUSAL, // no list: query p sees the cells 0 .. p
    MASK_QSA,    // no list: query p sees up to 512 pools of 4 cells that end at or before it and its tail; some pools are never picked
    MASK_LIST,   // a row list per sequence (n_used cells, padding -1 up to n_pad), causal over the listed columns; n_used is not a multiple of 16,
                 // so that a WMMA step has listed rows and padding
};

struct fa_case {
    const char * name;
    const char * arch;     // kperf model scope
    int          H;        // query heads
    int          HKV;      // KV heads
    int          T;        // queries per sequence
    ggml_type    type;     // K and V
    mask_kind    kind;
    int          p0;       // no list: position (= cell) of the first query; list: cells of K/V
    int          n_kv;     // no list: cells per sequence (the cells from p0 + T on are hidden); list: n_pad, entries of a list
    int          n_used;   // list: cells of a sequence
    int          n_seq;    // sequences
    bool         cross;    // the output of A must be the same in all runs
    const char * want_hit; // trace line of the run with the entries on, nullptr: no check
    int          D = 256;  // head size of K and V
    bool         empty  = false; // list: the last sequence has no cells (an empty list) and its queries see nothing
    int          poison = 0;     // no list, cell 0 hidden: the row 0 poison arms run (lists: always). 1: in all runs (each reads K/V through a
                                 // list or gathers), 2: in the run with the entries on (the stock kernel of an op of 2 tokens reads every cell)
};

constexpr int KPOOL = 4;
constexpr int NTOP  = 512;

// pools that no query picks: every third one and two blocks of 16 (the 64-cell tiles 0 and 25)
bool pool_hidden(int j) {
    return j % 3 == 1 || j < 16 || (j >= 400 && j < 416);
}

int n_cells_of(const fa_case & c) {
    return c.kind == MASK_LIST ? c.p0 : c.n_kv*c.n_seq;
}

struct case_data {
    std::vector<float>       q;     // [D, H, T, n_seq] without a list, [D, T, H, n_seq] with a list
    std::vector<uint8_t>     k, v;  // the rows of the cells as K/V bytes, cell c at c*HKV*row
    std::vector<ggml_fp16_t> mask;  // [n_kv, T, 1, n_seq]
    std::vector<int32_t>     rows;  // [n_kv, n_seq], lists only
    std::vector<int>         hidden; // the cells whose data the arms change
};

size_t head_bytes(const fa_case & c) {
    return ggml_row_size(c.type, c.D);
}

// one cell of K and V: K with std 3, V with std 1, V >= 0 (sign 1), <= 0 (-1) or any (0); zeros with zero
void set_cell(const fa_case & c, case_data & d, int cell, std::mt19937 & rng, int sign, bool zero) {
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> kf(size_t(c.HKV)*c.D), vf(kf.size());
    for (size_t e = 0; e < kf.size(); ++e) {
        kf[e] = zero ? 0.0f : 3.0f*nd(rng);
        const float x = nd(rng);
        vf[e] = zero ? 0.0f : (sign == 0 ? x : sign*std::fabs(x));
    }
    const size_t rb = c.HKV*head_bytes(c);
    ggml_quantize_chunk(c.type, kf.data(), d.k.data() + size_t(cell)*rb, 0, c.HKV, c.D, nullptr);
    ggml_quantize_chunk(c.type, vf.data(), d.v.data() + size_t(cell)*rb, 0, c.HKV, c.D, nullptr);
}

case_data make_case(const fa_case & c, uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    case_data d;
    d.q.resize(size_t(c.D)*c.H*c.T*c.n_seq);
    for (float & x : d.q) {
        x = nd(rng);
    }
    const int n_cells = n_cells_of(c);
    d.k.assign(size_t(n_cells)*c.HKV*head_bytes(c), 0);
    d.v.assign(d.k.size(), 0);
    const ggml_fp16_t vis = ggml_fp32_to_fp16(0.0f);
    d.mask.assign(size_t(c.n_kv)*c.T*c.n_seq, ggml_fp32_to_fp16(-INFINITY));

    if (c.kind == MASK_LIST) {
        // sequence s has the cells n_cells - (s + 1)*n_used .. in position order; cell 0 is in no list and holds the data of the arms
        d.rows.assign(size_t(c.n_kv)*c.n_seq, -1);
        for (int s = 0; s < c.n_seq - (c.empty ? 1 : 0); ++s) {
            const int c0 = n_cells - (s + 1)*c.n_used;
            for (int j = 0; j < c.n_used; ++j) {
                d.rows[size_t(s)*c.n_kv + j] = c0 + j;
                set_cell(c, d, c0 + j, rng, 0, false);
            }
            // token t sees the first n_used - T + 1 + t entries
            for (int t = 0; t < c.T; ++t) {
                ggml_fp16_t * m = d.mask.data() + (size_t(s)*c.T + t)*c.n_kv;
                for (int j = 0; j < c.n_used - c.T + 1 + t; ++j) {
                    m[j] = vis;
                }
            }
        }
        d.hidden = { 0 };
        return d;
    }

    std::vector<char> seen(size_t(n_cells), 0);
    for (int s = 0; s < c.n_seq; ++s) {
        // the second sequence is shorter: its last cells are hidden too
        const int p0 = c.p0 - 5*s;
        for (int j = 0; j < p0 + c.T; ++j) {
            set_cell(c, d, s*c.n_kv + j, rng, 0, false);
        }
        for (int i = 0; i < c.T; ++i) {
            const int p = p0 + i;
            ggml_fp16_t * m = d.mask.data() + (size_t(s)*c.T + i)*c.n_kv;
            char * sn = seen.data() + size_t(s)*c.n_kv;
            if (c.kind == MASK_CAUSAL) {
                for (int j = 0; j <= p; ++j) {
                    m[j] = vis;
                    sn[j] = 1;
                }
                continue;
            }
            const int nv = (p + 1)/KPOOL;
            std::vector<int> pools;
            for (int j = 0; j < nv; ++j) {
                if (!pool_hidden(j)) {
                    pools.push_back(j);
                }
            }
            const int n_elig = int(pools.size());
            const int n_pick = std::min(NTOP, n_elig);
            for (int j = 0; j < n_pick; ++j) {
                std::swap(pools[j], pools[j + rng() % (n_elig - j)]);
            }
            for (int j = 0; j < n_pick; ++j) {
                for (int o = 0; o < KPOOL; ++o) {
                    m[pools[j]*KPOOL + o] = vis;
                    sn[pools[j]*KPOOL + o] = 1;
                }
            }
            for (int j = nv*KPOOL; j <= p; ++j) {
                m[j] = vis;
                sn[j] = 1;
            }
        }
    }
    for (int cell = 0; cell < n_cells; ++cell) {
        if (!seen[cell]) {
            d.hidden.push_back(cell);
        }
    }
    return d;
}

// the data of the hidden cells: 0 = A (V >= 0), 1 = B (V <= 0, other K), 2 = Z (zeros);
// 3 .. 6: A, then NaN (3, 5) or +Inf (4, 6) in all K values (3, 4) or all V values (5, 6) of cell 0 (Q8_0: the scale of each block, int8 1)
constexpr int N_ARMS = 7;
const char * const ARM_NAMES[N_ARMS] = { "A", "B", "Z", "K nan", "K inf", "V nan", "V inf" };

void set_hidden(const fa_case & c, case_data & d, int arm, uint32_t seed) {
    std::mt19937 rng(seed + 977u*uint32_t(arm < 3 ? arm : 0));
    for (int cell : d.hidden) {
        set_cell(c, d, cell, rng, arm == 1 ? -1 : 1, arm == 2);
    }
    if (arm < 3) {
        return;
    }
    const ggml_fp16_t x = arm % 2 == 1 ? 0x7E00 : 0x7C00;
    uint8_t * p = (arm < 5 ? d.k : d.v).data();
    const int n = c.HKV*c.D;
    if (c.type == GGML_TYPE_F16) {
        for (int e = 0; e < n; ++e) {
            std::memcpy(p + 2*e, &x, sizeof(x));
        }
    } else {
        // Q8_0 block: the half scale, then the int8 values
        check(c.type == GGML_TYPE_Q8_0, "poison: F16 or Q8_0");
        const size_t bs = ggml_type_size(c.type);
        for (int b = 0; b < n/int(ggml_blck_size(c.type)); ++b) {
            std::memcpy(p + b*bs, &x, sizeof(x));
            std::memset(p + b*bs + sizeof(x), 1, bs - sizeof(x));
        }
    }
}

// the row 0 poison arms: a list (cell 0 is in no list), or cell 0 hidden in an op without a list
bool has_poison(const fa_case & c, const case_data & d, const bool entries_on) {
    const bool on = c.kind == MASK_LIST || c.poison == 1 || (c.poison == 2 && entries_on);
    return on && std::find(d.hidden.begin(), d.hidden.end(), 0) != d.hidden.end();
}

std::map<std::string, int> g_hits; // trace lines of the current op

void log_cb(ggml_log_level level, const char * text, void *) {
    if (const char * p = std::strstr(text, "_HIT")) {
        const char * b = p;
        while (b > text && b[-1] != ' ' && b[-1] != '\n') {
            --b;
        }
        g_hits[std::string(b, p + 4)]++;
        return;
    }
    if (level != GGML_LOG_LEVEL_DEBUG && level != GGML_LOG_LEVEL_INFO) {
        std::fputs(text, stderr);
    }
}

std::vector<float> run_case(ggml_backend_t be, const fa_case & c, const case_data & d) {
    ggml_init_params ip = { 32*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    const bool list = c.kind == MASK_LIST;
    const int  n_cells = n_cells_of(c);
    ggml_tensor * tq = nullptr;
    ggml_tensor * q  = nullptr;
    if (list) {
        tq = q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, c.D, c.T, c.H, c.n_seq);
    } else {
        // Q as libllama passes it: [D, H, T] permuted to [D, T, H]
        tq = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, c.D, c.H, c.T, c.n_seq);
        q  = ggml_permute(ctx, tq, 0, 2, 1, 3);
    }
    // K/V in the layout of the KV cache: the heads of a cell side by side; without a list a slice of n_kv cells per sequence
    ggml_tensor * tk = ggml_new_tensor_3d(ctx, c.type, c.D, c.HKV, n_cells);
    ggml_tensor * tv = ggml_new_tensor_3d(ctx, c.type, c.D, c.HKV, n_cells);
    const int n_view = list ? n_cells : c.n_kv;
    const int n_vs   = list ? 1 : c.n_seq;
    ggml_tensor * k  = ggml_view_4d(ctx, tk, c.D, n_view, c.HKV, n_vs, tk->nb[2], tk->nb[1], tk->nb[2]*n_view, 0);
    ggml_tensor * v  = ggml_view_4d(ctx, tv, c.D, n_view, c.HKV, n_vs, tv->nb[2], tv->nb[1], tv->nb[2]*n_view, 0);
    ggml_tensor * m  = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, c.n_kv, c.T, 1, c.n_seq);
    ggml_tensor * r  = list ? ggml_new_tensor_2d(ctx, GGML_TYPE_I32, c.n_kv, c.n_seq) : nullptr;
    const float scale = 1.0f/std::sqrt(float(c.D));
    ggml_tensor * o  = list ? ggml_flash_attn_ext_rows(ctx, q, k, v, m, r, scale, 0.0f, 0.0f) : ggml_flash_attn_ext(ctx, q, k, v, m, scale, 0.0f, 0.0f);
    ggml_prec_set_acc(o, GGML_PREC_F32);
    if (c.kind == MASK_QSA) {
        // the sparse parameter of the QSA op (512 pools of 4 cells and the tail): the sparse kernels from 4102 cells on
        ggml_flash_attn_ext_set_n_kv_max(o, NTOP*KPOOL + KPOOL - 1);
    }
    check(ggml_backend_dev_supports_op(ggml_backend_get_device(be), o), c.name);
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, o);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
    check(buf != nullptr, "allocation");

    ggml_backend_tensor_set(tq, d.q.data(), 0, ggml_nbytes(tq));
    ggml_backend_tensor_set(tk, d.k.data(), 0, d.k.size());
    ggml_backend_tensor_set(tv, d.v.data(), 0, d.v.size());
    ggml_backend_tensor_set(m, d.mask.data(), 0, ggml_nbytes(m));
    if (r) {
        ggml_backend_tensor_set(r, d.rows.data(), 0, ggml_nbytes(r));
    }
    check(ggml_backend_graph_compute(be, gf) == GGML_STATUS_SUCCESS, "compute");
    std::vector<float> res(ggml_nelements(o));
    ggml_backend_tensor_get(o, res.data(), 0, ggml_nbytes(o));
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return res;
}

uint64_t fnv1a(const std::vector<float> & x) {
    uint64_t h = 0xcbf29ce484222325ULL;
    const uint8_t * p = (const uint8_t *) x.data();
    for (size_t i = 0; i < x.size()*sizeof(float); ++i) {
        h = (h ^ p[i])*0x100000001b3ULL;
    }
    return h;
}

const std::vector<fa_case> & cases() {
    const ggml_type Q8  = GGML_TYPE_Q8_0;
    const ggml_type F16 = GGML_TYPE_F16;
    static const std::vector<fa_case> c = {
        //  name                    arch         H HKV     T type kind           p0   n_kv  used seq cross  want_hit
        // without a list
        { "qsa_t1024_kv3072",     "qwen4exp",  16, 2, 1024, Q8,  MASK_QSA,    2048,  3072,    0, 1, true,  "Q35MOE_PFKEEP_HIT", 256, false, 1 },
        { "qsa_t519_kv3840",      "qwen4exp",  16, 2,  519, Q8,  MASK_QSA,    3072,  3840,    0, 1, true,  "Q35MOE_PFKEEP_HIT", 256, false, 1 },
        { "qsa_t1024_pfslice",    "qwen4exp",  16, 2, 1024, Q8,  MASK_QSA,    3072,  4096,    0, 1, true,  "Q35MOE_PFSLICE_HIT", 256, false, 1 },
        { "causal_t64_kv512",     "qwen4exp",  16, 2,   64, Q8,  MASK_CAUSAL,  131,   512,    0, 1, true,  "Q35MOE_PFKEEP_HIT" },
        { "causal_t1024_kv2048",  "qwen4exp",  16, 2, 1024, Q8,  MASK_CAUSAL,  517,  2048,    0, 1, true,  "Q35MOE_PFKEEP_HIT" },
        { "causal_gqa4_t256",     "qwen35",    16, 4,  256, Q8,  MASK_CAUSAL,  263,  1024,    0, 1, true,  "QWEN35_PFQPRE_HIT" },
        { "causal_d128_t256",     "llama",     16, 2,  256, Q8,  MASK_CAUSAL,  259,  1024,    0, 1, true,  nullptr, 128 },
        { "causal_d64_t128",      "llama",      8, 1,  128, Q8,  MASK_CAUSAL,  133,   512,    0, 1, true,  nullptr,  64 },
        { "causal_2seq_t64",      "qwen4exp",  16, 2,   64, Q8,  MASK_CAUSAL,  261,  1024,    0, 2, true,  "Q35MOE_PFKEEP_HIT" },
        { "causal_t8_fa8q8",      "qwen4exp",  16, 2,    8, Q8,  MASK_CAUSAL,  517,  1024,    0, 1, true,  "Q35MOE_FA8Q8_HIT" },
        { "qsa_t6_fa8q8",         "qwen4exp",  16, 2,    6, Q8,  MASK_QSA,    2601,  3072,    0, 1, true,  "Q35MOE_FA8Q8_HIT", 256, false, 1 },
        { "f16_causal_t3",        "qwen4exp",  16, 2,    3, F16, MASK_CAUSAL,  517,  1024,    0, 1, true,  nullptr },
        { "f16_qsa_t6",           "qwen4exp",  16, 2,    6, F16, MASK_QSA,    2601,  3072,    0, 1, true,  "Q35MOE_PFKEEP_HIT", 256, false, 1 },
        { "f16_causal_t8",        "qwen4exp",  16, 2,    8, F16, MASK_CAUSAL, 1029,  2048,    0, 1, true,  "Q35MOE_PFKEEP_HIT" },
        { "f16_qsa_t64",          "qwen4exp",  16, 2,   64, F16, MASK_QSA,    2600,  3072,    0, 1, true,  "Q35MOE_PFKEEP_HIT", 256, false, 1 },
        { "sparse_t64_kv8192",    "qwen4exp",  16, 2,   64, Q8,  MASK_QSA,    8000,  8192,    0, 1, false, nullptr,                256, false, 1 },
        { "fasparse_t2_kv8192",   "qwen4exp",  16, 2,    2, Q8,  MASK_QSA,    8101,  8192,    0, 1, false, "HIP_FASPARSE_DEC_HIT", 256, false, 2 },
        // with a row list: p0 = cells of K/V, n_kv = entries of a list
        { "list_t64_rows",        "qwen35moe", 16, 2,   64, Q8,  MASK_LIST,  65536,  2048, 2003, 1, true,  "HIP_FA_ROWS_F16_HIT" },
        { "list_t1024_pfslice",   "qwen35moe", 16, 2, 1024, Q8,  MASK_LIST,  65536,  4096, 4005, 1, true,  "Q35MOE_PFSLICE_HIT" },
        { "list_t8_fa8q8",        "qwen35moe", 16, 2,    8, Q8,  MASK_LIST,  65536,  2048, 2003, 1, true,  "Q35MOE_FA8Q8_HIT" },
        { "list_t1_fagqa_q8",     "qwen35moe", 16, 2,    1, Q8,  MASK_LIST,  65536,  2048, 2003, 1, true,  "Q35MOE_FAGQA_HIT" },
        { "list_t1_fagqa_f16",    "qwen35moe", 16, 2,    1, F16, MASK_LIST,  16384,  2048, 2003, 1, true,  "Q35MOE_FAGQA_HIT" },
        { "list_t3_fa4valu",      "qwen35moe", 16, 2,    3, Q8,  MASK_LIST,  65536,  2048, 2003, 1, true,  "Q35MOE_FA4VALU_HIT" },
        { "list_t2_f16_fa4valu",  "qwen35moe", 16, 2,    2, F16, MASK_LIST,  16384,  2048, 2003, 1, true,  "Q35MOE_FA4VALU_HIT" },
        { "list_t4_fa4pipe",      "qwen35moe", 16, 2,    4, Q8,  MASK_LIST,  65536, 16384, 16301, 1, true, "Q35MOE_FA4PIPE_HIT" },
        { "list_2seq_t4",         "qwen35moe", 16, 2,    4, Q8,  MASK_LIST,  65536,  1024,  903, 2, true,  "Q35MOE_FA4VALU_HIT" },
        { "q35_list_t1_fagqa",    "qwen35",    16, 4,    1, F16, MASK_LIST,  16384,  2048, 2003, 1, true,  "QWEN35_FAGQA_HIT" },
        { "q35_list_t4_fagqa4",   "qwen35",    16, 4,    4, F16, MASK_LIST,  16384,  2048, 2003, 1, true,  "QWEN35_FAGQA4_HIT" },
        { "q35_list_t64_rows",    "qwen35",    16, 4,   64, Q8,  MASK_LIST,  65536,  2048, 2003, 1, true,  "HIP_FA_ROWS_F16_HIT" },
        { "q4_list_t64_rows",     "qwen4exp",  16, 2,   64, Q8,  MASK_LIST,  65536,  2048, 2003, 1, true,  "HIP_FA_ROWS_F16_HIT" },
        // qwen35 (F16 K/V): qwen35.fagqa4 with 2 and 8 tokens, the prefill kernels on F16 K/V, two sequences
        { "q35_list_t2_fagqa4",   "qwen35",    16, 4,    2, F16, MASK_LIST,  16384,  2048, 2003, 1, true,  "QWEN35_FAGQA4_HIT" },
        { "q35_list_t8_fagqa4",   "qwen35",    16, 4,    8, F16, MASK_LIST,  16384,  2048, 2003, 1, true,  "QWEN35_FAGQA4_HIT" },
        { "q35_list_t16_f16",     "qwen35",    16, 4,   16, F16, MASK_LIST,  16384,  2048, 2003, 1, true,  "QWEN35_PFQPRE_HIT" },
        { "q35_list_t1024_slice", "qwen35",    16, 4, 1024, F16, MASK_LIST,  16384,  4096, 4005, 1, true,  "QWEN35_PFSLICE_HIT" },
        { "q35_empty_t512_slice", "qwen35",    16, 4,  512, F16, MASK_LIST,  16384,  4096,    0, 1, false, "QWEN35_PFSLICE_HIT", 256, true },
        { "q35_list_t64_f16",     "qwen35",    16, 4,   64, F16, MASK_LIST,  16384,  2048, 2003, 1, true,  "QWEN35_PFQPRE_HIT" },
        { "q35_list_2seq_t1",     "qwen35",    16, 4,    1, F16, MASK_LIST,  16384,  1024,  903, 2, true,  "QWEN35_FAGQA_HIT" },
        { "q35_list_2seq_t8",     "qwen35",    16, 4,    8, F16, MASK_LIST,  16384,  1024,  903, 2, true,  "QWEN35_FAGQA4_HIT" },
        { "q35_list_2seq_t16",    "qwen35",    16, 4,   16, F16, MASK_LIST,  16384,  1024,  903, 2, true,  "QWEN35_PFQPRE_HIT" },
        // two sequences of qwen35moe: fagqa (Q8_0, F16), fa8q8, hip.fa_rows_f16 with pfkeep
        { "list_2seq_t1",         "qwen35moe", 16, 2,    1, Q8,  MASK_LIST,  16384,  1024,  903, 2, true,  "Q35MOE_FAGQA_HIT" },
        { "list_2seq_t1_f16",     "qwen35moe", 16, 2,    1, F16, MASK_LIST,  16384,  1024,  903, 2, true,  "Q35MOE_FAGQA_HIT" },
        { "list_2seq_t8",         "qwen35moe", 16, 2,    8, Q8,  MASK_LIST,  16384,  1024,  903, 2, true,  "Q35MOE_FA8Q8_HIT" },
        { "list_2seq_t64",        "qwen35moe", 16, 2,   64, Q8,  MASK_LIST,  16384,  1024,  903, 2, true,  "HIP_FA_ROWS_F16_HIT" },
        // an empty list (the last sequence): a kernel that reads the list takes its copy for a list without a first entry, which reads no K/V
        // row for the padding; with hip.fa_rows_f16 (64 and 1024 tokens) the copies hold +0 for the rows of the empty list and the kernel reads the
        // identity list (the list without a first entry of pfslice: qsa_t1024_pfslice)
        { "q35_empty_t1",         "qwen35",    16, 4,    1, F16, MASK_LIST,  16384,  1024,  903, 2, false, "QWEN35_FAGQA_HIT",   256, true },
        { "q35_empty_t8",         "qwen35",    16, 4,    8, F16, MASK_LIST,  16384,  1024,  903, 2, false, "QWEN35_FAGQA4_HIT",  256, true },
        { "q35_empty_t16",        "qwen35",    16, 4,   16, F16, MASK_LIST,  16384,  1024,  903, 2, false, "QWEN35_PFQPRE_HIT",  256, true },
        { "list_empty_t1",        "qwen35moe", 16, 2,    1, Q8,  MASK_LIST,  16384,  1024,  903, 2, false, "Q35MOE_FAGQA_HIT",   256, true },
        { "list_empty_t1_f16",    "qwen35moe", 16, 2,    1, F16, MASK_LIST,  16384,  1024,  903, 2, false, "Q35MOE_FAGQA_HIT",   256, true },
        { "list_empty_t3",        "qwen35moe", 16, 2,    3, Q8,  MASK_LIST,  16384,  1024,  903, 2, false, "Q35MOE_FA4VALU_HIT", 256, true },
        { "list_empty_t4_16384",  "qwen35moe", 16, 2,    4, Q8,  MASK_LIST,  65536, 16384, 16301, 2, false, "Q35MOE_FA4PIPE_HIT", 256, true },
        { "list_empty_t8",        "qwen35moe", 16, 2,    8, Q8,  MASK_LIST,  16384,  1024,  903, 2, false, "Q35MOE_FA8Q8_HIT",   256, true },
        { "list_empty_t64",       "qwen35moe", 16, 2,   64, Q8,  MASK_LIST,  16384,  1024,  903, 2, false, "HIP_FA_ROWS_F16_HIT", 256, true },
        { "list_empty_t1024",     "qwen35moe", 16, 2, 1024, Q8,  MASK_LIST,  16384,  4096,    0, 1, false, "Q35MOE_PFSLICE_HIT", 256, true },
    };
    return c;
}

// the model scopes of the cases, in order (the scopes of the reference preflight; FA_REF_OFF is also the trace list)
std::vector<std::string> case_scopes() {
    std::set<std::string> archs;
    for (const fa_case & c : cases()) {
        archs.insert(c.arch);
    }
    return std::vector<std::string>(archs.begin(), archs.end());
}

// the runs: entries on, the FA entries off, and each list kernel off alone (pfkeep, pfvalu, pfqpre off: the kernel that each one is a
// variant of runs)
const char * const RUNS[] = {
    nullptr, FA_REF_OFF, "hip.fa_rows_f16", "qwen35moe.fa8q8", "qwen35moe.fagqa", "qwen35moe.fagqa4", "qwen35moe.fa4valu", "qwen35moe.fa4pipe",
    "qwen35.fagqa", "qwen35.fagqa4", "qwen35moe.pfslice", "qwen35moe.pfkeep", "qwen35moe.pfvalu", "qwen35.pfqpre", "qwen35.pfvalu", "qwen35.pfslice",
};
constexpr int N_RUNS = int(sizeof(RUNS)/sizeof(RUNS[0]));

// the name of a run in the lines: default, fa-ref, or the entry that it turns off
const char * run_name(int r) {
    return r == 0 ? "default" : r == 1 ? "fa-ref" : RUNS[r];
}

// sets GGML_KPERF_OFF of the run r (unset for run 0): each value is written out here (FA_REF_OFF through fa_ref_set_off of hip-fa-ref.h),
// so the source shows every value that a run can have. False if the variable then does not hold RUNS[r].
bool set_run_off(const int r) {
    switch (r) {
        case 0:  unsetenv("GGML_KPERF_OFF");                       break;
        case 1:  fa_ref_set_off();                                  break;
        case 2:  setenv("GGML_KPERF_OFF", "hip.fa_rows_f16", 1);   break;
        case 3:  setenv("GGML_KPERF_OFF", "qwen35moe.fa8q8", 1);   break;
        case 4:  setenv("GGML_KPERF_OFF", "qwen35moe.fagqa", 1);   break;
        case 5:  setenv("GGML_KPERF_OFF", "qwen35moe.fagqa4", 1);  break;
        case 6:  setenv("GGML_KPERF_OFF", "qwen35moe.fa4valu", 1); break;
        case 7:  setenv("GGML_KPERF_OFF", "qwen35moe.fa4pipe", 1); break;
        case 8:  setenv("GGML_KPERF_OFF", "qwen35.fagqa", 1);      break;
        case 9:  setenv("GGML_KPERF_OFF", "qwen35.fagqa4", 1);     break;
        case 10: setenv("GGML_KPERF_OFF", "qwen35moe.pfslice", 1); break;
        case 11: setenv("GGML_KPERF_OFF", "qwen35moe.pfkeep", 1);  break;
        case 12: setenv("GGML_KPERF_OFF", "qwen35moe.pfvalu", 1);  break;
        case 13: setenv("GGML_KPERF_OFF", "qwen35.pfqpre", 1);     break;
        case 14: setenv("GGML_KPERF_OFF", "qwen35.pfvalu", 1);     break;
        case 15: setenv("GGML_KPERF_OFF", "qwen35.pfslice", 1);    break;
        default: return false;
    }
    const char * off = std::getenv("GGML_KPERF_OFF");
    return off == nullptr ? RUNS[r] == nullptr : RUNS[r] != nullptr && std::strcmp(off, RUNS[r]) == 0;
}

// the record of a case that a run sends to the parent
struct case_record {
    uint64_t run;
    uint64_t ci;
    uint64_t verdict; // 0 PASS, 1 FAIL
    uint64_t h;       // the hash of A
};

// writes all n bytes of p to fd: false on an error
bool write_all(int fd, const void * p, size_t n) {
    const char * c = (const char *) p;
    while (n > 0) {
        const ssize_t k = write(fd, c, n);
        if (k < 0 && errno == EINTR) {
            continue;
        }
        if (k <= 0) {
            if (k == 0) {
                errno = EIO;
            }
            return false;
        }
        c += k;
        n -= size_t(k);
    }
    return true;
}

// reads up to n bytes from fd into p: the number of bytes (less than n only at the end of the data), -1 on an error
ssize_t read_full(int fd, void * p, size_t n) {
    size_t got = 0;
    while (got < n) {
        const ssize_t k = read(fd, (char *) p + got, n - got);
        if (k < 0 && errno == EINTR) {
            continue;
        }
        if (k < 0) {
            return -1;
        }
        if (k == 0) {
            break;
        }
        got += size_t(k);
    }
    return ssize_t(got);
}

// a child: the cases with the environment of the run r; per case one line and its record to the pipe
[[noreturn]] void run_child(const char * libdir, const int r, int fd) {
    const char * kperf_off = RUNS[r];
    if (!set_run_off(r)) {
        std::printf("INVALID setup: the run %s could not set GGML_KPERF_OFF to its value\n", run_name(r));
        std::fflush(stdout);
        std::_Exit(2);
    }
    setenv("GGML_KPERF_TRACE", FA_REF_OFF, 1);
    if (kperf_off == RUNS[1] && !fa_ref_preflight(case_scopes())) {
        std::fflush(stdout);
        std::_Exit(2);
    }
    ggml_log_set(log_cb, nullptr);
    ggml_backend_load_all_from_path(libdir);
    ggml_backend_dev_t dev = ggml_backend_dev_by_name("ROCm0");
    check(dev != nullptr, "ROCm0 device");
    ggml_backend_t be = ggml_backend_dev_init(dev, nullptr);
    check(be != nullptr, "ROCm0 init");

    int n_fail = 0;
    for (size_t ci = 0; ci < cases().size(); ++ci) {
        const fa_case & c = cases()[ci];
        ggml_kperf_set_thread_model(c.arch);
        const uint32_t seed = 9000u + 31u*uint32_t(ci);
        case_data d = make_case(c, seed);
        const int n_arms = has_poison(c, d, kperf_off == nullptr) ? N_ARMS : 3;
        std::vector<float> out[N_ARMS];
        std::string hits; // the trace lines of arm A: the kernel that A's hash comes from
        std::set<std::string> hit_names; // the trace lines of all arms
        for (int arm = 0; arm < n_arms; ++arm) {
            set_hidden(c, d, arm, seed);
            g_hits.clear();
            out[arm] = run_case(be, c, d);
            for (const auto & h : g_hits) {
                if (arm == 0) {
                    hits += " " + h.first;
                }
                hit_names.insert(h.first);
            }
        }
        std::string hits_all;
        for (const std::string & h : hit_names) {
            hits_all += " " + h;
        }
        ggml_kperf_set_thread_model(nullptr);

        // the queries of an empty list see nothing, so only the outputs of the other sequences must be finite
        const size_t n_fin = c.empty ? out[0].size()/c.n_seq*(c.n_seq - 1) : out[0].size();
        const auto count_non_finite = [n_fin](const std::vector<float> & o) {
            size_t n = 0;
            for (size_t i = 0; i < n_fin; ++i) {
                n += !std::isfinite(o[i]);
            }
            return n;
        };
        const size_t non_finite = count_non_finite(out[0]);
        // the run with the entries on: the trace line of the case's kernel in arm A; the FA_REF_OFF run: no trace line in any arm
        const bool ref    = kperf_off == RUNS[1];
        const bool hit_ok = ref ? hit_names.empty() : kperf_off || !c.want_hit || hits.find(c.want_hit) != std::string::npos;
        bool ok = non_finite == 0 && !d.hidden.empty() && hit_ok;
        char line[1024];
        int len = std::snprintf(line, sizeof(line), "%-20s %s: %zu hidden cells, %zu non-finite", c.name, ref ? "fa-ref" : kperf_off ? kperf_off : "default",
            d.hidden.size(), non_finite);
        for (int arm = 1; arm < n_arms; ++arm) {
            size_t n_diff = 0;
            float dmax = 0.0f;
            for (size_t i = 0; i < out[0].size(); ++i) {
                if (std::memcmp(&out[0][i], &out[arm][i], sizeof(float)) != 0) {
                    n_diff++;
                    dmax = std::max(dmax, std::fabs(out[0][i] - out[arm][i]));
                }
            }
            const size_t nf = count_non_finite(out[arm]);
            ok = ok && n_diff == 0 && nf == 0;
            len += std::snprintf(line + len, sizeof(line) - len, ", %s vs A: %zu values differ (max %.3g)", ARM_NAMES[arm], n_diff, double(dmax));
            if (nf != 0) {
                len += std::snprintf(line + len, sizeof(line) - len, " and %zu non-finite", nf);
            }
        }
        const uint64_t h = fnv1a(out[0]);
        if (!kperf_off) {
            len += std::snprintf(line + len, sizeof(line) - len, ",%s%s", hits.empty() ? " no trace lines" : hits.c_str(), hit_ok ? "" : " (want " );
            if (!hit_ok) {
                std::snprintf(line + len, sizeof(line) - len, "%s)", c.want_hit);
            }
        } else if (ref) {
            len += std::snprintf(line + len, sizeof(line) - len, ",%s", hits_all.empty() ? " no trace lines" : hits_all.c_str());
            if (!hit_ok) {
                std::snprintf(line + len, sizeof(line) - len, " (want none)");
            }
        }
        // the hash of A: the same in a build without the fix (A has V >= 0 in the hidden cells, so its products there are +0 anyway)
        std::printf("%s %s, A %016llx\n", ok ? "PASS" : "FAIL", line, (unsigned long long) h);
        n_fail += !ok;
        const case_record rec = { uint64_t(r), uint64_t(ci), ok ? 0u : 1u, h };
        if (!write_all(fd, &rec, sizeof(rec))) {
            // no measure: exit 2, or 1 after a failed case of this run
            std::printf("INVALID setup: the result of %s in the run %s cannot be sent: %s%s\n", c.name, run_name(r), std::strerror(errno),
                n_fail ? " (after a failed check)" : "");
            std::fflush(stdout);
            std::_Exit(n_fail ? 1 : 2);
        }
    }
    ggml_backend_free(be);
    std::fflush(stdout);
    std::_Exit(n_fail ? 1 : 0);
}

// reads the records of the run r from fd to the end of the data: the hashes of A in hashes, the number of FAIL verdicts in n_case_fail.
// Only a complete record of the run r and of the next case counts. Returns why the results are incomplete, empty if there is one per case.
std::string read_results(int fd, int r, std::vector<uint64_t> & hashes, int & n_case_fail) {
    std::string bad;
    for (;;) {
        case_record rec;
        const ssize_t n = read_full(fd, &rec, sizeof(rec));
        if (n < 0) {
            // the rest stays in the pipe (the records of a run fit in a pipe buffer)
            return bad.empty() ? std::string("read: ") + std::strerror(errno) : bad;
        }
        if (n == 0) {
            break;
        }
        if (!bad.empty()) {
            continue; // the rest is read, not used
        }
        if (size_t(n) != sizeof(rec)) {
            bad = "a truncated record after " + std::to_string(hashes.size()) + " results";
        } else if (rec.run != uint64_t(r) || rec.ci != hashes.size() || hashes.size() == cases().size() || rec.verdict > 1) {
            bad = "a record that is not the next one of the run after " + std::to_string(hashes.size()) + " results";
        } else {
            hashes.push_back(rec.h);
            n_case_fail += int(rec.verdict);
        }
    }
    if (bad.empty() && hashes.size() != cases().size()) {
        bad = std::to_string(hashes.size()) + " of " + std::to_string(cases().size()) + " results";
    }
    return bad;
}

} // namespace

int main(int argc, char ** argv) {
    // line-buffered: each line is one write, so it stays whole in a log that also takes stderr
    setvbuf(stdout, nullptr, _IOLBF, 0);
    // ABS_LIBDIR is an absolute path (checked as text, it need not exist): an empty or option-like first argument is refused
    const bool preflight = argc == 3 && std::strcmp(argv[2], "--preflight") == 0;
    if ((argc != 2 && !preflight) || !fa_ref_dir_ok(argv[1])) {
        return fa_ref_usage("hip-fa-masked-v ABS_LIBDIR [--preflight]");
    }
    const char * libdir = argv[1];
    if (preflight) {
        return fa_ref_setup(case_scopes()) ? 0 : 2;
    }

    std::vector<uint64_t> hashes[N_RUNS];
    // per cross case the runs whose output of A differs from run 0's: compared as soon as a run sent all its results, so a later invalid
    // run does not hide a difference
    std::vector<int> n_other(cases().size(), 0);
    int n_fail = 0;
    for (int r = 0; r < N_RUNS; ++r) {
        int fds[2];
        if (pipe(fds) != 0) {
            return fa_ref_fork_error("pipe", run_name(r), errno, n_fail);
        }
        const pid_t pid = fork();
        if (pid < 0) {
            return fa_ref_fork_error("fork", run_name(r), errno, n_fail);
        }
        if (pid == 0) {
            close(fds[0]);
            run_child(libdir, r, fds[1]);
        }
        close(fds[1]);
        int n_case_fail = 0;
        const std::string bad = read_results(fds[0], r, hashes[r], n_case_fail);
        for (size_t ci = 0; bad.empty() && r > 0 && ci < cases().size(); ++ci) {
            if (cases()[ci].cross && hashes[r][ci] != hashes[0][ci]) {
                std::printf("FAIL %-20s: the output of A in the run %s differs from the run default\n", cases()[ci].name, run_name(r));
                n_fail += n_other[ci]++ == 0;
            }
        }
        int status = 0;
        const pid_t w = fa_ref_waitpid(pid, &status);
        const int err = errno;
        close(fds[0]); // after the wait: the run does not write to a closed pipe
        if (w != pid) {
            if (n_case_fail > 0) {
                std::fprintf(stderr, "FAIL: the run %s sent a FAIL verdict for %d cases, its exit status is lost (waitpid: %s)\n", run_name(r), n_case_fail,
                    std::strerror(err));
                return 1;
            }
            return fa_ref_fork_error("waitpid", run_name(r), err, n_fail);
        }
        check(WIFEXITED(status), "child exit");
        // a FAIL of this run (its verdicts or its exit code) or of a run before stays a FAIL
        n_fail += n_case_fail > 0 || (WEXITSTATUS(status) != 0 && WEXITSTATUS(status) != 2);
        if (WEXITSTATUS(status) == 2) {
            return fa_ref_run_invalid(run_name(r), r == 1, n_fail);
        }
        if (!bad.empty()) {
            std::printf("INVALID setup: the results of the run %s: %s%s\n", run_name(r), bad.c_str(), n_fail ? " (after a failed check)" : "");
            return n_fail ? 1 : 2;
        }
    }

    // the output of A in all runs
    for (size_t ci = 0; ci < cases().size(); ++ci) {
        const fa_case & c = cases()[ci];
        if (!c.cross) {
            continue;
        }
        std::printf("%s %-20s: the output of A is the same in all %d runs%s\n", n_other[ci] ? "FAIL" : "PASS", c.name, N_RUNS,
            n_other[ci] ? " (not in some)" : "");
    }
    if (n_fail) {
        std::printf("%d CHECKS FAILED\n", n_fail);
        return 1;
    }
    std::printf("ALL CHECKS PASSED\n");
    return 0;
}
