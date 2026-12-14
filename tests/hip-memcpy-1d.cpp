// Fixture for the 1D device to device runtime copies (cudaMemcpyAsync) that the CUDA / HIP backend makes inside graph ops, so that a
// stream capture records them: ggml_cuda_cpy for one type with both tensors contiguous (CPY, CONT, DUP; cpy.cu) and CONCAT on dim 3 of
// two contiguous tensors (concat.cu, two copies). Each case is a graph of one op that runs three times: the first run is direct, the
// second captures a HIP graph and launches it, the third replays it. GGML_CUDA_GRAPH_DEBUG=1 (set here) logs the end of the warmup: it
// must come in the second run and in no other run.
// Every run writes new source bytes and a new poison over the whole destination buffer, then compares the whole buffer with bytes made
// on the host: the copied range holds the source bytes, the regions before and after it keep the poison, and the source buffer is
// unchanged. The copied range itself gets a poison that differs from every expected byte, so a byte left out always shows. The cases
// have byte counts and offsets that are not multiples of 4, a quantized type and a copy of 12 MB.
// Identity (hip-fixture.h) is checked before the first graph; the program stops there if it does not hold (exit 2 INVALID, 1 FAIL).
// Limits: the warmup line count (0 / 1 / 0) is the check of the run mode, it does not by itself show that the third run replayed the
// captured graph; the bytes after a CONCAT cannot show a wrong write of the first copy that the second copy wrote over.
//   hip-memcpy-1d BACKEND_DIR LIB_SHA256
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include "hip-fixture.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include <stdlib.h>

enum case_op { OP_CPY, OP_CONT, OP_DUP, OP_CONCAT3 };

struct copy_case {
    const char * name;
    case_op      op;
    ggml_type    type;
    int64_t      ne[4];  // shape of the (first) source
    int64_t      ne3b;   // CONCAT3: ne[3] of the second source
    size_t       soff;   // bytes
    size_t       doff;   // bytes
};

static const copy_case cases[] = {
    { "cpy_f32",       OP_CPY,     GGML_TYPE_F32,  {    1000, 1, 1, 1 }, 0,  4,  8 },
    { "cpy_f16_odd",   OP_CPY,     GGML_TYPE_F16,  {    1001, 1, 1, 1 }, 0,  2,  6 },
    { "cpy_i8_unal",   OP_CPY,     GGML_TYPE_I8,   {    4099, 1, 1, 1 }, 0,  1,  3 },
    { "cpy_bf16_2d",   OP_CPY,     GGML_TYPE_BF16, {      64, 7, 1, 1 }, 0,  0,  2 },
    { "cpy_q8_0",      OP_CPY,     GGML_TYPE_Q8_0, {     256, 1, 1, 1 }, 0, 34, 68 },
    { "cpy_big",       OP_CPY,     GGML_TYPE_F32,  { 3000001, 1, 1, 1 }, 0,  0,  4 },
    { "cont_f32",      OP_CONT,    GGML_TYPE_F32,  {     777, 1, 1, 1 }, 0, 12, 20 },
    { "dup_i32",       OP_DUP,     GGML_TYPE_I32,  {    1234, 1, 1, 1 }, 0,  8,  4 },
    { "concat3_f32",   OP_CONCAT3, GGML_TYPE_F32,  {       5, 3, 2, 2 }, 1,  4, 12 },
    { "concat3_f16",   OP_CONCAT3, GGML_TYPE_F16,  {       3, 1, 1, 1 }, 2,  2,  2 },
    { "concat3_q8_0",  OP_CONCAT3, GGML_TYPE_Q8_0, {      32, 2, 1, 1 }, 3, 34,  0 },
};

struct case_state {
    ggml_context *        ctx_buf = nullptr;
    ggml_context *        ctx_op  = nullptr;
    ggml_backend_buffer_t buf     = nullptr;
    ggml_tensor *         src     = nullptr; // whole source buffer (bytes)
    ggml_tensor *         dst     = nullptr; // whole destination buffer (bytes)
    ggml_tensor *         out     = nullptr;
    ggml_cgraph *         gf      = nullptr;
    size_t                na      = 0;       // bytes of the (first) source
    size_t                nb      = 0;       // CONCAT3: bytes of the second source
    size_t                soff_b  = 0;       // CONCAT3: offset of the second source
    size_t                sbytes  = 0;
    size_t                dbytes  = 0;
};

static size_t pad_to(size_t n, size_t a) {
    return (n + a - 1) / a * a;
}

// a contiguous view of shape ne at byte offset off of a buffer tensor (of the case type)
static ggml_tensor * view_at(ggml_context * ctx, ggml_tensor * buf, const int64_t ne[4], size_t off) {
    const size_t nb1 = ggml_row_size(buf->type, ne[0]);
    return ggml_view_4d(ctx, buf, ne[0], ne[1], ne[2], ne[3], nb1, nb1 * ne[1], nb1 * ne[1] * ne[2], off);
}

static bool setup(ggml_backend_t backend, const copy_case & c, case_state & s) {
    const int64_t neb[4] = { c.ne[0], c.ne[1], c.ne[2], c.ne3b };
    const size_t  esize  = ggml_type_size(c.type); // bytes of one block (one element if not quantized)
    s.na     = ggml_row_size(c.type, c.ne[0]) * c.ne[1] * c.ne[2] * c.ne[3];
    s.nb     = c.op == OP_CONCAT3 ? ggml_row_size(c.type, c.ne[0]) * c.ne[1] * c.ne[2] * c.ne3b : 0;
    s.soff_b = c.op == OP_CONCAT3 ? pad_to(c.soff + s.na + 16, esize) : 0;
    // room after the last copied byte of both buffers; the backend can allocate a quantized result with row padding after its bytes
    ggml_init_params tp = { ggml_tensor_overhead(), nullptr, true };
    ggml_context * ctx_tmp = ggml_init(tp);
    const int64_t ne_out[4] = { c.ne[0], c.ne[1], c.ne[2], c.ne[3] + (c.op == OP_CONCAT3 ? c.ne3b : 0) };
    ggml_tensor * t_out = ggml_new_tensor(ctx_tmp, c.type, 4, ne_out);
    const size_t extra = ggml_backend_buft_get_alloc_size(ggml_backend_get_default_buffer_type(backend), t_out) - ggml_nbytes(t_out);
    ggml_free(ctx_tmp);
    s.sbytes = pad_to((c.op == OP_CONCAT3 ? s.soff_b + s.nb : c.soff + s.na) + 256, esize);
    s.dbytes = pad_to(c.doff + s.na + s.nb + extra + 256, esize);

    ggml_init_params ip = { 4 * ggml_tensor_overhead(), nullptr, true };
    s.ctx_buf = ggml_init(ip);
    s.src = ggml_new_tensor_1d(s.ctx_buf, c.type, (int64_t) (s.sbytes / esize) * ggml_blck_size(c.type));
    s.dst = ggml_new_tensor_1d(s.ctx_buf, c.type, (int64_t) (s.dbytes / esize) * ggml_blck_size(c.type));
    s.buf = ggml_backend_alloc_ctx_tensors(s.ctx_buf, backend);
    if (!s.buf) {
        return false;
    }

    ggml_init_params op = { 16 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    s.ctx_op = ggml_init(op);
    char * dst_addr = (char *) s.dst->data + c.doff;
    ggml_tensor * va = view_at(s.ctx_op, s.src, c.ne, c.soff);
    if (ggml_backend_view_init(va) != GGML_STATUS_SUCCESS || !ggml_is_contiguous(va)) {
        return false;
    }
    if (c.op == OP_CPY) {
        ggml_tensor * vd = view_at(s.ctx_op, s.dst, c.ne, c.doff);
        s.out = ggml_cpy(s.ctx_op, va, vd);
        if (ggml_backend_view_init(vd) != GGML_STATUS_SUCCESS || ggml_backend_view_init(s.out) != GGML_STATUS_SUCCESS) {
            return false;
        }
    } else {
        if (c.op == OP_CONCAT3) {
            ggml_tensor * vb = view_at(s.ctx_op, s.src, neb, s.soff_b);
            if (ggml_backend_view_init(vb) != GGML_STATUS_SUCCESS || !ggml_is_contiguous(vb)) {
                return false;
            }
            s.out = ggml_concat(s.ctx_op, va, vb, 3);
        } else {
            s.out = c.op == OP_CONT ? ggml_cont(s.ctx_op, va) : ggml_dup(s.ctx_op, va);
        }
        if (ggml_backend_tensor_alloc(s.buf, s.out, dst_addr) != GGML_STATUS_SUCCESS) {
            return false;
        }
    }
    if (s.out->data != dst_addr || ggml_nbytes(s.out) != s.na + s.nb || !ggml_backend_supports_op(backend, s.out)) {
        return false;
    }
    s.gf = ggml_new_graph(s.ctx_op);
    ggml_build_forward_expand(s.gf, s.out);
    return true;
}

int main(int argc, char ** argv) {
    if (argc != 3) {
        fprintf(stderr, "usage: %s BACKEND_DIR LIB_SHA256\n", argv[0]);
        printf("INVALID identity: no BACKEND_DIR / LIB_SHA256 given\nhip-memcpy-1d: 1 checks, 1 failed\n");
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
            printf("hip-memcpy-1d: 1 checks, 1 failed\n");
            if (backend) {
                ggml_backend_free(backend);
            }
            return id_rc;
        }
    }

    const int n_cases = (int) (sizeof(cases) / sizeof(cases[0]));
    std::vector<case_state> states(n_cases); // kept to the end: a freed graph could give its key to the next case
    int cov_op[4] = { 0, 0, 0, 0 }, cov_runs[3] = { 0, 0, 0 }, cov_odd = 0, cov_quant = 0, cov_big = 0;
    const char * run_name[3] = { "direct", "capture", "replay" };
    const char * op_name[4]  = { "cpy", "cont", "dup", "concat3" };

    for (int ci = 0; ci < n_cases; ++ci) {
        const copy_case & c = cases[ci];
        case_state & s = states[ci];
        n_checks++;
        if (!setup(backend, c, s)) {
            printf("FAIL %-12s: setup\n", c.name);
            n_failed++;
            continue;
        }
        cov_op[c.op]++;
        cov_odd   += ((s.na | s.nb | c.soff | c.doff) % 4) != 0;
        cov_quant += ggml_is_quantized(c.type);
        cov_big   += s.na + s.nb >= ((size_t) 8 << 20);

        for (int run = 0; run < 3; ++run) {
            std::mt19937 rng(1000u * (unsigned) ci + (unsigned) run + 77u);
            // the random source bytes have the top bit clear, the poison of the destination buffer has it set; the poison depends on
            // the position and is other per case and run
            std::vector<uint8_t> hsrc(s.sbytes);
            for (uint8_t & b : hsrc) b = (uint8_t) (rng() & 0x7F);
            std::vector<uint8_t> hdst(s.dbytes);
            for (size_t j = 0; j < s.dbytes; ++j) hdst[j] = (uint8_t) (0x80u | ((j * 131u) ^ (j >> 8) ^ (unsigned) (run * 77 + ci * 13)));

            std::vector<uint8_t> want = hdst;
            memcpy(want.data() + c.doff, hsrc.data() + c.soff, s.na);
            if (c.op == OP_CONCAT3) {
                memcpy(want.data() + c.doff + s.na, hsrc.data() + s.soff_b, s.nb);
            }
            // the copied range gets a poison that differs from every expected byte
            for (size_t j = c.doff; j < c.doff + s.na + s.nb; ++j) {
                hdst[j] = want[j] ^ 0xA5;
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

            // regions of the destination buffer: before the copied range, the range, after it
            const size_t end = c.doff + s.na + s.nb;
            size_t n_bytes[3] = { 0, 0, 0 }, n_bad[3] = { 0, 0, 0 };
            long long first_bad = -1; // offset of the first wrong byte in the destination buffer
            for (size_t j = 0; j < s.dbytes; ++j) {
                const int cls = j < c.doff ? 0 : j < end ? 1 : 2;
                n_bytes[cls]++;
                n_bad[cls] += gdst[j] != want[j];
                if (gdst[j] != want[j] && first_bad < 0) {
                    first_bad = (long long) j;
                }
            }
            size_t src_bad = 0;
            for (size_t j = 0; j < s.sbytes; ++j) src_bad += gsrc[j] != hsrc[j];

            const bool mode_ok = warm == (run == 1 ? 1 : 0) && other == 0;
            const bool ok = st == GGML_STATUS_SUCCESS && mode_ok && n_bad[0] == 0 && n_bad[1] == 0 && n_bad[2] == 0 && src_bad == 0 &&
                            n_bytes[1] == s.na + s.nb;
            n_checks++;
            n_failed += !ok;
            cov_runs[run] += mode_ok;
            printf("%s %-12s %-7s: %-7s %s, bytes %zu + %zu, soff %zu, doff %zu | first wrong byte %lld | wrong bytes: range %zu of %zu, "
                   "before %zu of %zu, after %zu of %zu, source %zu of %zu | warmup lines %d, other graph lines %d\n",
                ok ? "PASS" : "FAIL", c.name, run_name[run], op_name[c.op], ggml_type_name(c.type), s.na, s.nb, c.soff, c.doff, first_bad,
                n_bad[1], n_bytes[1], n_bad[0], n_bytes[0], n_bad[2], n_bytes[2], src_bad, s.sbytes, warm, other);
        }
    }

    // coverage: every op, byte counts or offsets not multiples of 4, a quantized type, a copy of at least 8 MiB, every run mode of every case
    const bool cov_ok = cov_op[OP_CPY] > 0 && cov_op[OP_CONT] > 0 && cov_op[OP_DUP] > 0 && cov_op[OP_CONCAT3] > 0 && cov_odd > 0 && cov_quant > 0 &&
                        cov_big > 0 && cov_runs[0] == n_cases && cov_runs[1] == n_cases && cov_runs[2] == n_cases;
    n_checks++;
    n_failed += !cov_ok;
    printf("%s coverage: cases cpy %d cont %d dup %d concat3 %d, odd sizes or offsets %d, quantized %d, >= 8 MiB %d, "
           "runs in the expected mode: direct %d, capture %d, replay %d of %d cases each\n",
        cov_ok ? "PASS" : "FAIL", cov_op[OP_CPY], cov_op[OP_CONT], cov_op[OP_DUP], cov_op[OP_CONCAT3], cov_odd, cov_quant, cov_big,
        cov_runs[0], cov_runs[1], cov_runs[2], n_cases);

    for (case_state & s : states) {
        if (s.buf) ggml_backend_buffer_free(s.buf);
        if (s.ctx_op) ggml_free(s.ctx_op);
        if (s.ctx_buf) ggml_free(s.ctx_buf);
    }
    ggml_backend_free(backend);

    printf("hip-memcpy-1d: %lld checks, %lld failed\n", (long long) n_checks, (long long) n_failed);
    return n_failed == 0 ? 0 : 1;
}
