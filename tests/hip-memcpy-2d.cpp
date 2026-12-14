// Fixture for the 2D device copy of the CUDA / HIP backend (ggml_cuda_memcpy_2d_d2d in ggml/src/ggml-cuda/cpy.cu) through its two callers:
// ggml_cuda_cpy (CPY / CONT of one type whose rows are contiguous but strided) and the argsort top-k (the copy of the first k columns).
// Each case is a graph of one op that runs three times: the first run is direct (the runtime copy), the second captures a HIP graph
// (the helper records its copy kernel) and launches it, the third replays it. GGML_CUDA_GRAPH_DEBUG=1 (set here) logs the end of the
// warmup: it must come in the second run and in no other run.
// Every run writes new source bytes and a new poison over the whole destination buffer, then compares the whole buffer with bytes made
// on the host: the rows hold the source rows (top-k: the expected indices), the padding between the rows and the regions before and
// after them keep the poison, and the source buffer is unchanged. The cases take the 4-byte word path and the byte path of the kernel
// (pointers, pitches or width not multiples of 4), rows wider than one pass of the grid and more rows than one grid row step.
// The backend skips empty ops, so no graph gives the helper zero work.
// Identity, checked before the first graph (the program stops there if it does not hold, so a wrong library never runs a copy): the
// process maps exactly one libggml-hip.so file (hip-memcpy-2d-module.h: not deleted, the file opened at its path has the mapped dev and
// inode), it is in BACKEND_DIR and the SHA-256 of that opened file is LIB_SHA256; the selected device is ROCm device N and the backend
// init logged exactly one line for device N, which names gfx1103. Identity that cannot be shown (no or several mapped files, a deleted
// mapping, no device line, several device lines, no valid LIB_SHA256) = INVALID (exit 2); a shown mismatch = FAIL (exit 1).
// Coverage: the QSA pooling slice (qsa_slice), both callers and the three run modes must all have run. That the captured and replayed
// runs reach the helper's kernel is shown with helper mutants that stay inside the bytes the helper writes anyway (the last row left out;
// one bit flipped in the first unit of the last row): they must fail exactly the captured and replayed runs of every case.
//   hip-memcpy-2d BACKEND_DIR LIB_SHA256
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include "hip-fixture.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <string>
#include <vector>

#include <stdlib.h>

enum case_op { OP_CPY, OP_CONT, OP_TOP_K };

struct copy_case {
    const char * name;
    case_op      op;
    ggml_type    type;   // CPY / CONT (TOP_K: F32 in, I32 out)
    int64_t      ne0;    // elements per row (TOP_K: columns)
    int64_t      ne1;    // rows
    int64_t      k;      // TOP_K
    size_t       soff;   // bytes; CPY / CONT
    size_t       spitch; // bytes; CPY / CONT
    size_t       doff;   // bytes
    size_t       dpitch; // bytes; CPY only (CONT and TOP_K write contiguous rows)
};

static const copy_case cases[] = {
    // the first pool member slice of the QSA pooling: 512-byte rows, 2048-byte source pitch
    { "qsa_slice",  OP_CONT,  GGML_TYPE_F32,      128,     6,    0,    0, 2048,   0,    0 },
    { "f32_pad",    OP_CPY,   GGML_TYPE_F32,       37,     9,    0,   12,  200,  20,  164 },
    { "f32_wide",   OP_CPY,   GGML_TYPE_F32,    20000,     3,    0,    4, 80044,  8, 80012 },
    { "f32_tall",   OP_CONT,  GGML_TYPE_F32,        1, 70000,    0,    4,    8, 256,    0 },
    { "bf16_pad",   OP_CPY,   GGML_TYPE_BF16,      16,     4,    0,    0,   40,   4,   36 },
    { "f16_odd",    OP_CPY,   GGML_TYPE_F16,       37,     7,    0,    2,   90,   2,   80 },
    { "f16_unal",   OP_CPY,   GGML_TYPE_F16,       64,     5,    0,    2,  160,   0,  144 },
    { "f16_dpitch", OP_CPY,   GGML_TYPE_F16,       64,     5,    0,    0,  132,   4,  134 },
    { "f16_wide",   OP_CONT,  GGML_TYPE_F16,     9001,     2,    0,    0, 18020,   6,   0 },
    { "i8_odd",     OP_CONT,  GGML_TYPE_I8,        29,    11,    0,    3,   31,   1,    0 },
    { "i8_tall",    OP_CONT,  GGML_TYPE_I8,         3, 66000,    0,    1,    5,   3,    0 },
    { "topk_600",   OP_TOP_K, GGML_TYPE_F32,      600,     5,   37,    0,    0,  64,    0 },
    { "topk_full",  OP_TOP_K, GGML_TYPE_F32,     1024,     3, 1024,    0,    0,   4,    0 },
    { "topk_7",     OP_TOP_K, GGML_TYPE_F32,        7,    70,    3,    0,    0,  12,    0 },
    { "topk_1",     OP_TOP_K, GGML_TYPE_F32,     1000,     1,    1,    0,    0, 256,    0 },
};

struct case_state {
    ggml_context *        ctx_buf = nullptr;
    ggml_context *        ctx_op  = nullptr;
    ggml_backend_buffer_t buf     = nullptr;
    ggml_tensor *         src     = nullptr; // whole source buffer
    ggml_tensor *         dst     = nullptr; // whole destination buffer
    ggml_tensor *         out     = nullptr;
    ggml_cgraph *         gf      = nullptr;
    size_t                width   = 0;
    size_t                dpitch  = 0;
    size_t                sbytes  = 0;
    size_t                dbytes  = 0;
    bool                  words   = false; // the path the kernel takes
};

static size_t pad_to(size_t n, size_t a) {
    return (n + a - 1) / a * a;
}

static bool setup(ggml_backend_t backend, const copy_case & c, case_state & s) {
    const bool   topk  = c.op == OP_TOP_K;
    const size_t esize = topk ? sizeof(int32_t) : ggml_type_size(c.type);
    s.width  = topk ? (size_t) c.k * sizeof(int32_t) : (size_t) c.ne0 * esize;
    s.dpitch = c.op == OP_CPY ? c.dpitch : s.width;
    // room after the last row of both buffers
    const size_t tail = std::max(s.dpitch, c.spitch) + 256;
    s.sbytes = topk ? (size_t) (c.ne0 * c.ne1) * sizeof(float) : pad_to(c.soff + (c.ne1 - 1) * c.spitch + s.width + tail, esize);
    s.dbytes = pad_to(c.doff + (c.ne1 - 1) * s.dpitch + s.width + tail, esize);

    ggml_init_params ip = { 4 * ggml_tensor_overhead(), nullptr, true };
    s.ctx_buf = ggml_init(ip);
    s.src = ggml_new_tensor_1d(s.ctx_buf, topk ? GGML_TYPE_F32 : c.type, (int64_t) (s.sbytes / (topk ? sizeof(float) : esize)));
    s.dst = ggml_new_tensor_1d(s.ctx_buf, topk ? GGML_TYPE_I32 : c.type, (int64_t) (s.dbytes / esize));
    s.buf = ggml_backend_alloc_ctx_tensors(s.ctx_buf, backend);
    if (!s.buf) {
        return false;
    }

    ggml_init_params op = { 16 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    s.ctx_op = ggml_init(op);
    char * dst_addr = (char *) s.dst->data + c.doff;
    const void * src_addr = nullptr;
    if (c.op == OP_CPY) {
        ggml_tensor * vs = ggml_view_2d(s.ctx_op, s.src, c.ne0, c.ne1, c.spitch, c.soff);
        ggml_tensor * vd = ggml_view_2d(s.ctx_op, s.dst, c.ne0, c.ne1, c.dpitch, c.doff);
        s.out = ggml_cpy(s.ctx_op, vs, vd);
        if (ggml_backend_view_init(vs) != GGML_STATUS_SUCCESS || ggml_backend_view_init(vd) != GGML_STATUS_SUCCESS ||
            ggml_backend_view_init(s.out) != GGML_STATUS_SUCCESS) {
            return false;
        }
        src_addr = vs->data;
    } else if (c.op == OP_CONT) {
        ggml_tensor * vs = ggml_view_2d(s.ctx_op, s.src, c.ne0, c.ne1, c.spitch, c.soff);
        s.out = ggml_cont(s.ctx_op, vs);
        if (ggml_backend_view_init(vs) != GGML_STATUS_SUCCESS ||
            ggml_backend_tensor_alloc(s.buf, s.out, dst_addr) != GGML_STATUS_SUCCESS) {
            return false;
        }
        src_addr = vs->data;
    } else {
        ggml_tensor * vs = ggml_view_2d(s.ctx_op, s.src, c.ne0, c.ne1, c.ne0 * sizeof(float), 0);
        s.out = ggml_top_k(s.ctx_op, vs, (int) c.k);
        if (ggml_backend_view_init(vs) != GGML_STATUS_SUCCESS ||
            ggml_backend_tensor_alloc(s.buf, s.out, dst_addr) != GGML_STATUS_SUCCESS) {
            return false;
        }
        // the source of the top-k copy is a pool buffer of the backend (aligned): only the destination decides the path
        src_addr = nullptr;
    }
    if (s.out->data != dst_addr) {
        return false;
    }
    const size_t spitch = topk ? (size_t) c.ne0 * sizeof(int32_t) : c.spitch;
    s.words = (((uintptr_t) dst_addr | (uintptr_t) src_addr | s.dpitch | spitch | s.width) % 4) == 0;
    s.gf = ggml_new_graph(s.ctx_op);
    ggml_build_forward_expand(s.gf, s.out);
    return true;
}

// the top-k of the argsort path: descending values, ties by the lower column (the values of a row are distinct here anyway)
static std::vector<int32_t> top_k_rows(const std::vector<float> & x, int64_t ncols, int64_t nrows, int64_t k) {
    std::vector<int32_t> res;
    std::vector<int32_t> idx(ncols);
    for (int64_t r = 0; r < nrows; ++r) {
        const float * row = x.data() + r * ncols;
        std::iota(idx.begin(), idx.end(), 0);
        std::stable_sort(idx.begin(), idx.end(), [&](int32_t a, int32_t b) { return row[a] > row[b]; });
        res.insert(res.end(), idx.begin(), idx.begin() + k);
    }
    return res;
}

int main(int argc, char ** argv) {
    if (argc != 3) {
        fprintf(stderr, "usage: %s BACKEND_DIR LIB_SHA256\n", argv[0]);
        printf("INVALID identity: no BACKEND_DIR / LIB_SHA256 given\nhip-memcpy-2d: 1 checks, 1 failed\n");
        return 2;
    }
    setenv("GGML_CUDA_GRAPH_DEBUG", "1", 1);
    ggml_log_set(hip_fixture_log_cb, nullptr);
    ggml_backend_dev_t dev = nullptr;
    int ordinal = -1;
    ggml_backend_t backend = hip_fixture_open_gpu(argv[1], &dev, &ordinal);
    int64_t n_checks = 1, n_failed = 0;
    {
        // identity before the first graph (hip-fixture.h)
        const int id_rc = hip_fixture_identity(backend, dev, ordinal, argv[1], argv[2]);
        if (id_rc != 0) {
            printf("hip-memcpy-2d: 1 checks, 1 failed\n");
            if (backend) {
                ggml_backend_free(backend);
            }
            return id_rc;
        }
    }

    const int n_cases = (int) (sizeof(cases) / sizeof(cases[0]));
    std::vector<case_state> states(n_cases); // kept to the end: a freed graph could give its key to the next case
    int     cov_word_cpy = 0, cov_byte_cpy = 0, cov_topk = 0, cov_wide = 0, cov_tall = 0, cov_runs[3] = { 0, 0, 0 }, cov_qsa = 0;
    const char * run_name[3] = { "direct", "capture", "replay" };

    for (int ci = 0; ci < n_cases; ++ci) {
        const copy_case & c = cases[ci];
        case_state & s = states[ci];
        n_checks++;
        if (!setup(backend, c, s)) {
            printf("FAIL %-10s: setup\n", c.name);
            n_failed++;
            continue;
        }
        const size_t units = s.words ? s.width / 4 : s.width;
        if (c.op == OP_TOP_K) {
            cov_topk++;
        } else {
            (s.words ? cov_word_cpy : cov_byte_cpy)++;
        }
        cov_wide += units > 64 * 256;
        cov_tall += c.ne1 > 65535;

        for (int run = 0; run < 3; ++run) {
            std::mt19937 rng(1000u * (unsigned) ci + (unsigned) run);
            std::vector<uint8_t> hsrc(s.sbytes);
            std::vector<float>   xs;
            if (c.op == OP_TOP_K) {
                xs.resize((size_t) (c.ne0 * c.ne1));
                std::vector<float> perm(c.ne0);
                for (int64_t r = 0; r < c.ne1; ++r) {
                    for (int64_t i = 0; i < c.ne0; ++i) perm[i] = 0.25f * (float) i - 7.0f;
                    std::shuffle(perm.begin(), perm.end(), rng);
                    std::copy(perm.begin(), perm.end(), xs.begin() + r * c.ne0);
                }
                memcpy(hsrc.data(), xs.data(), s.sbytes);
            } else {
                for (uint8_t & b : hsrc) b = (uint8_t) (rng() & 0x7F);
            }
            // poison bytes have the top bit set and the random source bytes not; the poison depends on the position and is other per
            // case and run (the rows get their own poison below)
            std::vector<uint8_t> hdst(s.dbytes);
            for (size_t j = 0; j < s.dbytes; ++j) hdst[j] = (uint8_t) (0x80u | ((j * 131u) ^ (j >> 8) ^ (unsigned) (run * 77 + ci * 13)));

            std::vector<uint8_t> want = hdst;
            if (c.op == OP_TOP_K) {
                const std::vector<int32_t> idx = top_k_rows(xs, c.ne0, c.ne1, c.k);
                memcpy(want.data() + c.doff, idx.data(), idx.size() * sizeof(int32_t));
            } else {
                for (int64_t r = 0; r < c.ne1; ++r) {
                    memcpy(want.data() + c.doff + r * s.dpitch, hsrc.data() + c.soff + r * c.spitch, s.width);
                }
            }
            // the destination rows get a poison that differs from every expected byte, so a row left unwritten always shows
            for (int64_t r = 0; r < c.ne1; ++r) {
                for (size_t j = 0; j < s.width; ++j) {
                    const size_t o = c.doff + r * s.dpitch + j;
                    hdst[o] = want[o] ^ 0xA5;
                }
            }

            ggml_backend_tensor_set(s.src, hsrc.data(), 0, s.sbytes);
            ggml_backend_tensor_set(s.dst, hdst.data(), 0, s.dbytes);
            const int w0 = g_warmup, o0 = g_other;
            const ggml_status st = ggml_backend_graph_compute(backend, s.gf);
            ggml_backend_synchronize(backend);
            const int warm = g_warmup - w0, other = g_other - o0;

            std::vector<uint8_t> gdst(s.dbytes), gsrc(s.sbytes);
            ggml_backend_tensor_get(s.dst, gdst.data(), 0, s.dbytes);
            ggml_backend_tensor_get(s.src, gsrc.data(), 0, s.sbytes);

            // regions of the destination buffer: before the first row, rows, padding between rows, after the last row
            size_t n_bytes[4] = { 0, 0, 0, 0 }, n_bad[4] = { 0, 0, 0, 0 };
            long long first_bad = -1; // offset of the first wrong byte in the destination buffer
            const size_t end = c.doff + (c.ne1 - 1) * s.dpitch + s.width;
            for (size_t j = 0; j < s.dbytes; ++j) {
                int cls;
                if (j < c.doff) {
                    cls = 0;
                } else if (j >= end) {
                    cls = 3;
                } else {
                    cls = (j - c.doff) % s.dpitch < s.width ? 1 : 2;
                }
                n_bytes[cls]++;
                n_bad[cls] += gdst[j] != want[j];
                if (gdst[j] != want[j] && first_bad < 0) {
                    first_bad = (long long) j;
                }
            }
            size_t src_bad = 0;
            for (size_t j = 0; j < s.sbytes; ++j) src_bad += gsrc[j] != hsrc[j];

            const bool mode_ok = warm == (run == 1 ? 1 : 0) && other == 0;
            const bool ok = st == GGML_STATUS_SUCCESS && mode_ok && n_bad[0] == 0 && n_bad[1] == 0 && n_bad[2] == 0 && n_bad[3] == 0 &&
                            src_bad == 0 && n_bytes[1] == (size_t) c.ne1 * s.width;
            n_checks++;
            n_failed += !ok;
            cov_runs[run] += mode_ok;
            cov_qsa       += mode_ok && std::strcmp(c.name, "qsa_slice") == 0;
            printf("%s %-10s %-7s: %-5s %s path, width %zu B x %lld rows, spitch %zu, dpitch %zu, doff %zu | first wrong byte %lld | wrong bytes: rows %zu of %zu, padding %zu of %zu, "
                   "before %zu of %zu, after %zu of %zu, source %zu of %zu | warmup lines %d, other graph lines %d\n",
                ok ? "PASS" : "FAIL", c.name, run_name[run], c.op == OP_TOP_K ? "top-k" : c.op == OP_CPY ? "cpy" : "cont",
                s.words ? "word" : "byte", s.width, (long long) c.ne1, c.op == OP_TOP_K ? (size_t) c.ne0 * sizeof(int32_t) : c.spitch, s.dpitch, c.doff, first_bad, n_bad[1], n_bytes[1], n_bad[2], n_bytes[2],
                n_bad[0], n_bytes[0], n_bad[3], n_bytes[3], src_bad, s.sbytes, warm, other);
        }
    }

    // coverage: the QSA pooling slice in all three modes, both kernel paths at the cpy caller, the top-k caller, both grid loops,
    // every run mode of every case
    const bool cov_ok = cov_qsa == 3 && cov_word_cpy > 0 && cov_byte_cpy > 0 && cov_topk > 0 && cov_wide > 0 && cov_tall > 0 &&
                        cov_runs[0] == n_cases && cov_runs[1] == n_cases && cov_runs[2] == n_cases;
    n_checks++;
    n_failed += !cov_ok;
    printf("%s coverage: qsa_slice runs in the expected mode %d of 3, cpy/cont cases word %d byte %d, top-k cases %d, rows wider than one grid pass %d, more rows than one grid row step %d, "
           "runs in the expected mode: direct %d, capture %d, replay %d of %d cases each\n",
        cov_ok ? "PASS" : "FAIL", cov_qsa, cov_word_cpy, cov_byte_cpy, cov_topk, cov_wide, cov_tall, cov_runs[0], cov_runs[1], cov_runs[2], n_cases);

    for (case_state & s : states) {
        if (s.buf) ggml_backend_buffer_free(s.buf);
        if (s.ctx_op) ggml_free(s.ctx_op);
        if (s.ctx_buf) ggml_free(s.ctx_buf);
    }
    ggml_backend_free(backend);

    printf("hip-memcpy-2d: %lld checks, %lld failed\n", (long long) n_checks, (long long) n_failed);
    return n_failed == 0 ? 0 : 1;
}
