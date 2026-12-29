// Standalone gfx1103 GPU 0-ULP fixture for qwen4.mtp_eh_pairs (src/models/qwen4exp.cpp, the MTP eh_proj product).
//
// The reference runs eh_proj as MUL_MAT with src1 [K, hc, T]: T products of hc columns (mul_mat_vec_q, one weight read per token).
// qwen4.mtp_eh_pairs runs the same tokens as products of g = 8 / hc tokens (src1 viewed as [K, g*hc, T/g]) and the tokens after
// the last full group as [K, hc, T % g], concatenated. That is exact only while mul_mat_vec_q sums every column of a product of
// 2 to 8 columns in the same order (on gfx1103: one warp per row, the same loop over K for each column), which this fixture checks:
//   1. for every weight type that qwen4exp_eh_pairs_type allows and T in {2, 3, 4, 5, 7, 64, 1023, 1024} the two forms are
//      BIT-EXACT (0 ULP) and finite, at the shape of the Qwen4 eh_proj ([4096, 2048], Q8_0 and Q5_K: the files that exist) and at
//      [4096, 256] for the other types;
//   2. hc = 2 (g = 4) at T 6 and 9 for Q8_0 (groups of 4 tokens and a rest of 1 or 2 tokens);
//   3. the 2D product [K, hc*T] (one product of all columns, as upstream a105b19246; MMQ from 9 columns) is printed as its
//      relative RMS difference to the reference, for information (it is not expected to be 0).
// Usage: hip-mmvq-cols /abs/path/to/lib/dir [resident-gdn|resident-off]
// resident-off requires GGML_KPERF_OFF=qwen4.gdn_q8.
// The resident modes compare synthetic single-copy weights to unmodified Q8_0 on the same device.

#include "ggml-cpp.h"
#include "ggml-kperf.h"
#include "ggml-qwen35-decode.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

static int n_fail = 0;

struct launch_check {
    unsigned warps;
    unsigned rows;
    bool seen4 = false;
    bool seen8 = false;
    bool wrong = false;
};

static void log_cb(ggml_log_level level, const char * text, void * user_data) {
    if (level == GGML_LOG_LEVEL_INFO && user_data) {
        auto & check = *static_cast<launch_check *>(user_data);
        int cols;
        unsigned warps, blocks;
        if (std::sscanf(text, "MMVQ_LAUNCH cols=%d warps=%u blocks_x=%u", &cols, &warps, &blocks) == 3) {
            check.seen4 |= cols == 4;
            check.seen8 |= cols == 8;
            check.wrong |= warps != check.warps || blocks != check.rows/check.warps;
        }
    }
    if (level != GGML_LOG_LEVEL_DEBUG && level != GGML_LOG_LEVEL_INFO) {
        std::fputs(text, stderr);
    }
}

struct mm_case {
    ggml_type type;
    int64_t   K;
    int64_t   N;
    int64_t   hc;
    int64_t   T;
};

static void run_case(ggml_backend_t backend, const mm_case & c, std::mt19937 & rng) {
    const int64_t g      = 8 / c.hc;
    const int64_t n_grp  = c.T / g;
    const int64_t n_rest = c.T % g;

    // weight: rows of N(0, 1) times a scale per row, quantized; input: N(0, 1) times a scale per stream (the hnorm rows of the
    // hc streams differ in size)
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> wf((size_t) c.K * c.N);
    for (int64_t r = 0; r < c.N; ++r) {
        const float s = 0.02f * (1.0f + (float) (r % 7));
        for (int64_t k = 0; k < c.K; ++k) {
            wf[(size_t) r * c.K + k] = s * nd(rng);
        }
    }
    std::vector<uint8_t> wq(ggml_row_size(c.type, c.K) * c.N);
    ggml_quantize_chunk(c.type, wf.data(), wq.data(), 0, c.N, c.K, nullptr);

    std::vector<float> x((size_t) c.K * c.hc * c.T);
    const float sscale[4] = { 1.0f, 0.5f, 2.0f, 4.0f };
    for (int64_t t = 0; t < c.T; ++t) {
        for (int64_t s = 0; s < c.hc; ++s) {
            for (int64_t k = 0; k < c.K; ++k) {
                x[((size_t) t * c.hc + s) * c.K + k] = sscale[s % 4] * nd(rng);
            }
        }
    }

    ggml_init_params ip = { 32 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * W = ggml_new_tensor_2d(ctx, c.type, c.K, c.N);
    ggml_tensor * X = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, c.K, c.hc, c.T);

    // the reference: T products of hc columns
    ggml_tensor * y_ref = ggml_mul_mat(ctx, W, X);
    // the form of qwen4.mtp_eh_pairs (the same views as src/models/qwen4exp.cpp)
    ggml_tensor * grp = ggml_view_3d(ctx, X, c.K, g*c.hc, n_grp, X->nb[1], g*X->nb[2], 0);
    ggml_tensor * y_grp = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, W, grp), c.N, c.hc, n_grp*g);
    if (n_rest > 0) {
        ggml_tensor * rest = ggml_view_3d(ctx, X, c.K, c.hc, n_rest, X->nb[1], X->nb[2], n_grp*g*X->nb[2]);
        y_grp = ggml_concat(ctx, y_grp, ggml_mul_mat(ctx, W, rest), 2);
    }
    // one product of hc*T columns (upstream a105b19246; MMQ from 9 columns, other rounding)
    ggml_tensor * y_2d = ggml_mul_mat(ctx, W, ggml_reshape_2d(ctx, X, c.K, c.hc*c.T));

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, y_ref);
    ggml_build_forward_expand(gf, y_grp);
    ggml_build_forward_expand(gf, y_2d);

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    ggml_backend_tensor_set(W, wq.data(), 0, wq.size());
    ggml_backend_tensor_set(X, x.data(), 0, x.size() * sizeof(float));
    // This graph has both the four-column reference and the eight-column paired product.
    const bool observe = (c.type == GGML_TYPE_Q8_0 || c.type == GGML_TYPE_Q5_K) && c.hc == 4 && c.T == 2;
    // Compare against the two CTest environments, independently of the backend's switch decision.
    const char * off = std::getenv("GGML_KPERF_OFF");
    launch_check check { off && std::strcmp(off, "hip.mmvq_rdna3") == 0 ? 1u : 4u, (unsigned) c.N };
    if (observe) {
        ggml_log_set(log_cb, &check);
    }
    const ggml_status st = ggml_backend_graph_compute(backend, gf);
    if (observe) {
        ggml_log_set(log_cb, nullptr);
        const bool shapes = check.seen4 && check.seen8 && !check.wrong;
        std::printf("%s: MMVQ expected %u warps, %u blocks, saw cols 4/8: %d/%d, wrong shape: %d\n",
                shapes ? "OK  " : "FAIL", check.warps, check.rows/check.warps, check.seen4, check.seen8, check.wrong);
        n_fail += !shapes;
    }

    const size_t n_out = (size_t) c.N * c.hc * c.T;
    std::vector<float> a(n_out), b(n_out), d2(n_out);
    ggml_backend_tensor_get(y_ref, a.data(), 0, n_out * sizeof(float));
    ggml_backend_tensor_get(y_grp, b.data(), 0, n_out * sizeof(float));
    ggml_backend_tensor_get(y_2d, d2.data(), 0, n_out * sizeof(float));

    size_t n_diff = 0, i_first = 0;
    bool finite = true, nonzero = false;
    double s2 = 0.0, sr = 0.0;
    for (size_t i = 0; i < n_out; ++i) {
        finite  &= std::isfinite(a[i]) && std::isfinite(b[i]);
        nonzero |= a[i] != 0.0f;
        if (std::memcmp(&a[i], &b[i], sizeof(float)) != 0) {
            if (n_diff++ == 0) {
                i_first = i;
            }
        }
        s2 += ((double) d2[i] - a[i]) * ((double) d2[i] - a[i]);
        sr += (double) a[i] * a[i];
    }
    const bool ok = st == GGML_STATUS_SUCCESS && finite && nonzero && n_diff == 0;
    std::printf("%s: %-7s K %5lld N %5lld hc %lld T %5lld (groups of %lld: %lld + %lld): %zu of %zu values differ%s | 2D rel rms %.3e\n",
            ok ? "OK  " : "FAIL", ggml_type_name(c.type), (long long) c.K, (long long) c.N, (long long) c.hc, (long long) c.T,
            (long long) g, (long long) n_grp, (long long) n_rest, n_diff, n_out,
            n_diff ? (" (first at " + std::to_string(i_first) + ": " + std::to_string(a[i_first]) + " vs " + std::to_string(b[i_first]) + ")").c_str() : "",
            sr > 0 ? std::sqrt(s2 / sr) : 0.0);
    if (!ok) {
        n_fail++;
    }

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
}

// Require exactly one dispatch witness per compute, including on replay.
static int resident_mode;
static int resident_unpacks;
static int resident_stack4;
static int resident_share_hits;

static void resident_log(ggml_log_level level, const char * text, void *) {
    if (std::strstr(text, "QWEN4_GDN_SHARE_HIT ")) {
        ++resident_share_hits;
    }
    if (std::strstr(text, "QWEN4_Q8_GDN_STACK4_HIT ")) {
        ++resident_stack4;
    }
    if (std::strstr(text, "QWEN4_Q8_UNPACK ")) {
        ++resident_unpacks;
    }
    if (std::strstr(text, "DISPATCH_WITNESS cuda ")) {
        const int mode = std::strstr(text, "cuda mode=direct ")  ? 1 :
                         std::strstr(text, "cuda mode=capture ") ? 2 :
                         std::strstr(text, "cuda mode=replay ")  ? 3 : -1;
        resident_mode = resident_mode ? -1 : mode;
    }
    log_cb(level, text, nullptr);
}

// Keep both products at fixed addresses across layout changes. Only the second weight was reserved.
struct resident_pair {
    ggml_context_ptr ctx { ggml_init({ 8*ggml_tensor_overhead() + 2*ggml_graph_overhead(), nullptr, true }) };
    ggml_backend_buffer_ptr buf;
    ggml_tensor * x;
    ggml_tensor * y[2];
    ggml_cgraph * graph[2];
    std::vector<float> input, ref, got;

    bool init(ggml_backend_t backend, ggml_tensor * const w[2], int cols, ggml_tensor * tail = nullptr, bool strided = false) {
        x = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, w[0]->ne[0] + (strided ? 32 : 0), cols);
        if (strided) {
            x = ggml_view_2d(ctx.get(), x, w[0]->ne[0], cols, x->nb[1], 0);
        }
        for (int i = 0; i < 2; ++i) {
            if (tail) {
                ggml_tensor * stack[] = { w[i], tail };
                y[i] = cols == 1 ? ggml_qwen35_try_mvshare(ctx.get(), stack, 2, x) : ggml_q35moe_try_mvsharen(ctx.get(), stack, 2, x);
            } else {
                y[i] = ggml_mul_mat(ctx.get(), w[i], x);
            }
            if (!y[i] || ggml_nelements(y[i]) != cols*(w[0]->ne[1] + (tail ? tail->ne[1] : 0))) {
                return false;
            }
            graph[i] = ggml_new_graph(ctx.get());
            ggml_build_forward_expand(graph[i], y[i]);
        }
        buf.reset(ggml_backend_alloc_ctx_tensors(ctx.get(), backend));
        input.resize(ggml_nelements(x->view_src ? x->view_src : x));
        ref.resize(ggml_nelements(y[0]));
        got.resize(ref.size());
        return buf && ggml_backend_supports_op(backend, y[0]) && ggml_backend_supports_op(backend, y[1]);
    }

    bool compare(ggml_backend_t backend, int mode = 0, bool expect_restore = false, bool expect_share = false) {
        std::mt19937 rng(20261219 + mode);
        for (float & v : input) {
            v = mode == 2 ? 0.0f : (int32_t) rng()*0x1p-31f;
        }
        // The first block of the rewritten row contains positive integers. Its scale must affect this product.
        if (mode == 1) {
            for (int i = 0; i < 32; ++i) {
                input[i] = 1.0f;
            }
        }
        ggml_backend_tensor_set(x->view_src ? x->view_src : x, input.data(), 0, input.size()*sizeof(float));
        for (int i = 0; i < 2; ++i) {
            ggml_backend_tensor_memset(y[i], 0xff, 0, ggml_nbytes(y[i]));
            resident_mode = 0;
            resident_unpacks = resident_share_hits = 0;
            if (ggml_backend_graph_compute(backend, graph[i]) != GGML_STATUS_SUCCESS) {
                return false;
            }
            if (resident_share_hits != int(i == 1 && expect_share)) {
                std::fprintf(stderr, "resident compute: unexpected shared tile count %d at arm %d\n", resident_share_hits, i);
                return false;
            }
            if (resident_unpacks != int(i == 1 && expect_restore)) {
                std::fprintf(stderr, "resident compute: unexpected restore count %d at arm %d\n", resident_unpacks, i);
                return false;
            }
            if (mode && i == 1 && resident_mode != mode) {
                std::fprintf(stderr, "resident dispatch: expected %d, got %d\n", mode, resident_mode);
                return false;
            }
            ggml_backend_tensor_get(y[i], i ? got.data() : ref.data(), 0, ggml_nbytes(y[i]));
        }
        bool any = false;
        for (float v : ref) {
            if (!std::isfinite(v)) {
                return false;
            }
            any |= v != 0.0f;
        }
        return any == (mode != 2) && std::memcmp(ref.data(), got.data(), ggml_nbytes(y[0])) == 0;
    }
};

static bool resident_reads(ggml_backend_t backend, ggml_tensor * w, ggml_tensor * view, ggml_tensor * copy, const std::vector<uint8_t> & raw) {
    std::vector<uint8_t> got(raw.size());
    ggml_backend_tensor_get(w, got.data(), 0, got.size());
    if (got != raw) {
        return false;
    }
    // Both copy entry points must expose ordinary Q8_0 bytes, even when source and destination are on the same GPU.
    for (bool async : { false, true }) {
        ggml_backend_tensor_memset(copy, 0xff, 0, got.size());
        if (async) {
            ggml_backend_tensor_copy_async(backend, backend, w, copy);
            ggml_backend_synchronize(backend);
        } else {
            ggml_backend_tensor_copy(w, copy);
        }
        ggml_backend_tensor_get(copy, got.data(), 0, got.size());
        if (got != raw) {
            return false;
        }
    }
    // Start inside a block of a nonzero-offset view and cross block boundaries, including the last row.
    const size_t stride = ggml_nbytes(view) - view->nb[1];
    for (bool async : { false, true }) {
        uint8_t part[2][73] = {};
        if (async) {
            ggml_backend_tensor_get_2d_async(backend, view, part, 13, sizeof(part[0]), 2, stride, sizeof(part[0]));
            ggml_backend_synchronize(backend);
        } else {
            ggml_backend_tensor_get_2d(view, part, 13, sizeof(part[0]), 2, stride, sizeof(part[0]));
        }
        for (int i = 0; i < 2; ++i) {
            if (std::memcmp(part[i], raw.data() + view->view_offs + 13 + i*stride, sizeof(part[i])) != 0) {
                return false;
            }
        }
    }
    uint8_t end[47] = {};
    ggml_backend_tensor_get_async(backend, w, end, raw.size() - sizeof(end), sizeof(end));
    ggml_backend_synchronize(backend);
    return std::memcmp(end, raw.data() + raw.size() - sizeof(end), sizeof(end)) == 0;
}

struct resident_proof {
    int modes[3] = {};
    int packed   = 0;
    int refused  = 0;
    int pp       = 0;
    int tg       = 0;
    int few      = 0;
};

using reserve_fn = bool (*)(ggml_backend_buffer_type_t, ggml_tensor *);
using prepare_fn = size_t (*)(ggml_tensor * const *, size_t, size_t *);

static bool prepare_one(prepare_fn prepare, ggml_tensor * w, size_t expected) {
    size_t size = SIZE_MAX;
    return prepare(&w, 1, &size) == expected && size == expected;
}

// Each writer gets a fresh packed allocation and a live replay. Never free graph inputs to force a cache miss.
static bool resident_writes(ggml_backend_t backend, reserve_fn reserve, prepare_fn prepare, ggml_tensor * ref,
        const std::vector<uint8_t> & raw, size_t expected) {
    enum class op { fill, clear, async, rows, async_rows, copy, async_copy };
    const size_t row = ref->ne[1]/2;
    const size_t stride = ref->nb[1];
    const size_t offset = row*stride;
    const uint16_t scales[] = { 0x3000, 0x3200 };
    std::vector<uint8_t> got(raw.size());
    for (op method : { op::fill, op::clear, op::async, op::rows, op::async_rows, op::copy, op::async_copy }) {
        // Isolate the candidate so a buffer clear cannot also change the reference.
        ggml_context_ptr ctx { ggml_init({ 4*ggml_tensor_overhead(), nullptr, true }) };
        ggml_tensor * w[] = { ref, ggml_dup_tensor(ctx.get(), ref) };
        auto * view = ggml_view_2d(ctx.get(), w[1], ref->ne[0], ref->ne[1] - 1, stride, stride);
        if (!reserve(ggml_backend_get_default_buffer_type(backend), w[1])) {
            return false;
        }
        ggml_backend_buffer_ptr buf { ggml_backend_alloc_ctx_tensors(ctx.get(), backend) };
        if (!buf) {
            return false;
        }
        ggml_backend_buffer_set_usage(buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        for (auto * m : w) {
            ggml_backend_tensor_set(m, raw.data(), 0, raw.size());
        }
        resident_pair live;
        if (!prepare_one(prepare, w[1], expected) || !live.init(backend, w, 1) || !live.compare(backend, 1)) {
            return false;
        }
        const float before = live.ref[row];
        if (!live.compare(backend, 2) || !live.compare(backend, 3)) {
            return false;
        }

        auto changed = raw;
        if (method == op::clear) {
            std::memset(changed.data(), 0x11, changed.size());
        } else if (method == op::fill) {
            std::memset(changed.data() + offset, 0x30, 2);
        } else {
            std::memcpy(changed.data() + offset, scales, 2);
            if (method == op::rows || method == op::async_rows) {
                std::memcpy(changed.data() + offset + stride, scales + 1, 2);
            }
        }
        ggml_backend_tensor_set(ref, changed.data(), 0, changed.size());
        switch (method) {
            case op::fill:       ggml_backend_tensor_memset(w[1], 0x30, offset, 2); break;
            case op::clear:      ggml_backend_buffer_clear(buf.get(), 0x11); break;
            case op::async:      ggml_backend_tensor_set_async(backend, w[1], scales, offset, 2); break;
            case op::rows:       ggml_backend_tensor_set_2d(view, scales, offset - stride, 2, 2, stride, 2); break;
            case op::async_rows: ggml_backend_tensor_set_2d_async(backend, view, scales, offset - stride, 2, 2, stride, 2); break;
            case op::copy:       ggml_backend_tensor_copy(ref, w[1]); break;
            case op::async_copy: ggml_backend_tensor_copy_async(backend, backend, ref, w[1]); break;
        }
        ggml_backend_synchronize(backend);
        ggml_backend_tensor_get(w[1], got.data(), 0, got.size());
        if (got != changed || !live.compare(backend, 1) || live.ref[row] == before || !live.compare(backend, 2) || !live.compare(backend, 3)) {
            std::fprintf(stderr, "resident write method=%d\n", (int) method);
            return false;
        }
    }
    return true;
}

static bool resident_case(ggml_backend_t backend, int k, int n, int scales, resident_proof & proof) {
    using verify_failure_fn = bool (*)(ggml_tensor *);
    auto * reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend));
    auto reserve = (reserve_fn) ggml_backend_reg_get_proc_address(reg, "ggml_cuda_q8_reserve");
    auto prepare = (prepare_fn) ggml_backend_reg_get_proc_address(reg, "ggml_cuda_q8_prepare_many");
    auto verify_failure = (verify_failure_fn) ggml_backend_reg_get_proc_address(reg, "ggml_cuda_q8_test_verify_failure");
    auto * buft = ggml_backend_get_default_buffer_type(backend);
    if (!reserve || !prepare || !verify_failure || ggml_type_size(GGML_TYPE_Q8_0) != 34) {
        return false;
    }
    const bool packed = scales == 1024;
    if (packed) {
        ggml_context_ptr probe { ggml_init({ 2*ggml_tensor_overhead(), nullptr, true }) };
        auto * wrong = ggml_new_tensor_2d(probe.get(), GGML_TYPE_Q8_0, k, n - 1);
        const size_t size = ggml_backend_buft_get_alloc_size(buft, wrong);
        if (reserve(buft, wrong) || ggml_backend_buft_get_alloc_size(buft, wrong) != size) {
            return false;
        }
    }
    const size_t bytes = (size_t) k*n;
    const size_t expected = bytes + bytes/32*10/8 + 2048 + bytes/32*2;
    ggml_context_ptr wc { ggml_init({ 8*ggml_tensor_overhead(), nullptr, true }) };
    ggml_tensor * w[] = { ggml_new_tensor_2d(wc.get(), GGML_TYPE_Q8_0, k, n), ggml_new_tensor_2d(wc.get(), GGML_TYPE_Q8_0, k, n) };
    auto * copy = ggml_dup_tensor(wc.get(), w[0]);
    auto * view = ggml_view_2d(wc.get(), w[1], k, n - 1, w[1]->nb[1], w[1]->nb[1]);
    auto * ref_view = ggml_view_2d(wc.get(), w[0], k, n - 1, w[0]->nb[1], w[0]->nb[1]);
    auto * tail = ggml_new_tensor_2d(wc.get(), GGML_TYPE_Q8_0, k, 64);
    auto * wide = ggml_new_tensor_2d(wc.get(), GGML_TYPE_Q8_0, k, 128);
    if (!reserve(buft, w[1]) || ggml_backend_buft_get_alloc_size(buft, w[1]) < expected) {
        return false;
    }
    ggml_backend_buffer_ptr wb { ggml_backend_alloc_ctx_tensors(wc.get(), backend) };
    if (!wb) {
        return false;
    }
    ggml_backend_buffer_set_usage(wb.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    std::mt19937 rng(20261219);
    std::vector<uint8_t> raw(ggml_nbytes(w[0]));
    for (size_t i = 0; i < raw.size()/34; ++i) {
        const uint16_t d = (uint16_t) (0x1000 + (i + i/scales)%scales);
        std::memcpy(raw.data() + 34*i, &d, 2);
        for (int j = 2; j < 34; ++j) {
            raw[34*i + j] = (uint8_t) rng();
        }
    }
    const size_t offset = n/2*w[0]->nb[1];
    std::memset(raw.data() + offset + 2, 1, 32);
    for (auto * m : w) {
        ggml_backend_tensor_set(m, raw.data(), 0, raw.size());
    }
    ggml_backend_tensor_set(tail, raw.data(), 0, ggml_nbytes(tail));
    ggml_backend_tensor_set(wide, raw.data(), 0, ggml_nbytes(wide));
    resident_pair live;
    if (!live.init(backend, w, 1)) {
        return false;
    }
    if (!packed) {
        if (scales != 1025 || !prepare_one(prepare, w[1], 0) || !live.compare(backend) || !resident_reads(backend, w[1], view, copy, raw)) {
            return false;
        }
        ++proof.refused;
        return true;
    }

    // A bad temporary must leave the original intact and still eligible for normal packing below.
    if (!verify_failure(w[1]) || !resident_reads(backend, w[1], view, copy, raw)) {
        std::fprintf(stderr, "resident verification rollback\n");
        return false;
    }
    // No graph references the spare. Its retirement probes invalidation without replaying a freed pointer.
    ggml_context_ptr sc { ggml_init({ 2*ggml_tensor_overhead(), nullptr, true }) };
    auto * spare = ggml_dup_tensor(sc.get(), w[0]);
    if (!reserve(buft, spare)) {
        return false;
    }
    ggml_backend_buffer_ptr sb { ggml_backend_alloc_ctx_tensors(sc.get(), backend) };
    if (!sb) {
        return false;
    }
    ggml_backend_buffer_set_usage(sb.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    ggml_backend_tensor_set(spare, raw.data(), 0, raw.size());
    if (!prepare_one(prepare, spare, expected)) {
        return false;
    }
    float original = 0;
    for (int phase = 0; phase < 4; ++phase) {
        if (phase == 1) {
            if (!prepare_one(prepare, w[1], expected)) {
                return false;
            }
            ++proof.packed;
        } else if (phase == 2) {
            sb.reset();
        } else if (phase == 3) {
            const uint16_t changed = 0x3000;
            auto updated = raw;
            std::memcpy(updated.data() + offset, &changed, sizeof(changed));
            for (auto * m : w) {
                ggml_backend_tensor_set(m, &changed, offset, sizeof(changed));
            }
            if (!resident_reads(backend, w[1], view, copy, updated)) {
                return false;
            }
        }
        for (int mode = 1; mode <= 3; ++mode) {
            if (!live.compare(backend, mode)) {
                std::fprintf(stderr, "resident lifetime phase=%d mode=%d\n", phase, mode);
                return false;
            }
            ++proof.modes[mode - 1];
            if (mode == 1 && phase == 0) {
                original = live.ref[n/2];
            }
            if (mode == 1 && phase == 3 && original == live.ref[n/2]) {
                return false;
            }
        }
        // Export must not itself retire the packed layout or mask the retirement tested next.
        if (phase == 1 && (!resident_reads(backend, w[1], view, copy, raw) || !live.compare(backend, 3))) {
            return false;
        }
        if (phase == 2) {
            // An offset weight view and a non-contiguous MMVQ input must use canonical rows.
            ggml_tensor * views[] = { ref_view, view };
            resident_pair slice, strided;
            if (!slice.init(backend, views, 1) || !slice.compare(backend, 0, true) ||
                    !strided.init(backend, w, 3, nullptr, true) || !strided.compare(backend, 0, true)) {
                std::fprintf(stderr, "resident cold path\n");
                return false;
            }
            const bool share = ggml_kperf_on(GGML_KPERF_QWEN4_GDN_Q8) && ggml_kperf_on(GGML_KPERF_HIP_MMQ_DENSE_VALU);
            // 257 selects J96. Check DOT4 with three valid columns and both tail cutoffs.
            for (int cols : { 1, 2, 3, 4, 5, 6, 7, 8, 9, 16, 20, 32, 48, 64, 96, 128, 180, 200, 257, 280,
                              385, 386, 387, 388, 389, 512, 513, 514, 515, 516, 517, 769, 952, 1024, 1921, 1922, 1923, 1924, 1925, 2048, 2049 }) {
                const bool expect_share = share && cols >= 385 && cols <= 2048 && cols % 128 >= 1 && cols % 128 <= 4;
                resident_pair dense;
                resident_stack4 = 0;
                if (!dense.init(backend, w, cols) || !dense.compare(backend, 0, false, expect_share) || resident_stack4 != 0) {
                    std::fprintf(stderr, "resident dense cols=%d\n", cols);
                    return false;
                }
                if (cols <= 8) {
                    resident_pair stack;
                    const bool direct = cols == 4 && ggml_kperf_on(GGML_KPERF_QWEN4_GDN_STACK4);
                    if (!stack.init(backend, w, cols, tail) || !stack.compare(backend) || resident_stack4 != int(direct)) {
                        std::fprintf(stderr, "resident stack cols=%d direct=%d hits=%d\n", cols, direct, resident_stack4);
                        return false;
                    }
                }
                if (cols == 1 || cols == 4) {
                    // Only the tail differs from the direct stack. Compare every row with the unconverted weights.
                    resident_pair fallback;
                    resident_stack4 = 0;
                    if (!fallback.init(backend, w, cols, wide) || !fallback.compare(backend) || resident_stack4 != 0) {
                        std::fprintf(stderr, "FAIL resident stack cols=%d tail=128 hits=%d\n", cols, resident_stack4);
                        return false;
                    }
                    std::printf("PASS RESIDENT stack cols=%d tail=128 hits=0 bit-exact\n", cols);
                }
                proof.tg  += cols == 1;
                proof.few += cols > 1 && cols <= 8;
                proof.pp  += cols > 8;
            }
        }
    }
    return resident_writes(backend, reserve, prepare, w[0], raw, expected);
}

static bool resident_off(ggml_backend_t backend) {
    auto * reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend));
    auto reserve = (reserve_fn) ggml_backend_reg_get_proc_address(reg, "ggml_cuda_q8_reserve");
    auto * buft = ggml_backend_get_default_buffer_type(backend);
    ggml_context_ptr ctx { ggml_init({ 2*ggml_tensor_overhead(), nullptr, true }) };
    auto * w = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_Q8_0, 2048, 12288);
    const size_t size = ggml_backend_buft_get_alloc_size(buft, w);
    if (!reserve || ggml_kperf_on_for(GGML_KPERF_QWEN4_GDN_Q8, "qwen4exp") || size != ggml_nbytes(w) ||
            reserve(buft, w) || w->extra || ggml_backend_buft_get_alloc_size(buft, w) != size) {
        return false;
    }
    std::puts("PASS RESIDENT off");
    return true;
}

static bool run_resident(ggml_backend_t backend) {
    resident_proof proof;
    for (int scales : { 1024, 1025 }) {
        if (!resident_case(backend, 2048, 12288, scales, proof)) {
            std::fprintf(stderr, "FAIL RESIDENT gdn scales=%d\n", scales);
            return false;
        }
    }
    const bool direct = proof.modes[0] == 4, capture = proof.modes[1] == 4, replay = proof.modes[2] == 4;
    const bool packed = proof.packed == 1, refused = proof.refused == 1;
    const bool pp = proof.pp == 33, tg = proof.tg == 1, few = proof.few == 7;
    if (!direct || !capture || !replay || !packed || !refused || !pp || !tg || !few) {
        std::fprintf(stderr, "FAIL RESIDENT gdn coverage\n");
        return false;
    }
    std::printf("PASS PROOF gdn direct=%d capture=%d replay=%d packed1024=%d refused1025=%d pp=%d tg=%d few=%d\n",
            direct, capture, replay, packed, refused, pp, tg, few);
    std::puts("PASS RESIDENT gdn");
    return true;
}

int main(int argc, char ** argv) {
    // line-buffered: each line is one write, so it stays whole in a log that also takes stderr
    setvbuf(stdout, nullptr, _IOLBF, 0);
    const bool gdn  = argc == 3 && std::strcmp(argv[2], "resident-gdn") == 0;
    const bool off  = argc == 3 && std::strcmp(argv[2], "resident-off") == 0;
    if (argc != 2 && !gdn && !off) {
        std::fprintf(stderr, "usage: hip-mmvq-cols /abs/path/to/lib/dir [resident-gdn|resident-off]\n");
        return 2;
    }
    if (gdn && setenv("GGML_DISPATCH_WITNESS", "1", 1) != 0) {
        std::perror("GGML_DISPATCH_WITNESS");
        return 2;
    }
    if (setenv("GGML_KPERF_TRACE", gdn || off ? "hip.mmvq_rdna3,qwen4.gdn_q8,qwen4.gdn_stack4" : "hip.mmvq_rdna3", 1) != 0) {
        std::perror("GGML_KPERF_TRACE");
        return 2;
    }
    ggml_log_set(log_cb, nullptr);
    ggml_backend_load_all_from_path(argv[1]);
    ggml_backend_t rocm = ggml_backend_init_by_name("ROCm0", nullptr);
    if (rocm == nullptr) {
        std::fprintf(stderr, "FAIL: no ROCm0 backend\n");
        return 1;
    }

    if (gdn || off) {
        ggml_kperf_set_model("qwen4exp");
        ggml_log_set(resident_log, nullptr);
        const bool ok = off ? resident_off(rocm) : run_resident(rocm);
        ggml_backend_free(rocm);
        return ok ? 0 : 1;
    }

    std::mt19937 rng(20261207);
    const int64_t Ts[] = { 2, 3, 4, 5, 7, 64, 1023, 1024 };
    // the eh_proj shape of Qwen4-35B-A3B in the two types of the existing files (UD-Q4_K_XL: Q5_K, the chain-tuned heads: Q8_0)
    for (ggml_type type : { GGML_TYPE_Q8_0, GGML_TYPE_Q5_K }) {
        for (int64_t T : Ts) {
            run_case(rocm, { type, 4096, 2048, 4, T }, rng);
        }
    }
    // the other types of qwen4exp_eh_pairs_type, fewer rows
    for (ggml_type type : { GGML_TYPE_Q4_0, GGML_TYPE_Q4_1, GGML_TYPE_Q5_0, GGML_TYPE_Q5_1, GGML_TYPE_Q2_K, GGML_TYPE_Q3_K,
                            GGML_TYPE_Q4_K, GGML_TYPE_Q6_K, GGML_TYPE_IQ4_NL, GGML_TYPE_IQ4_XS }) {
        for (int64_t T : { (int64_t) 2, (int64_t) 7, (int64_t) 64 }) {
            run_case(rocm, { type, 4096, 256, 4, T }, rng);
        }
    }
    // hc = 2: groups of 4 tokens, a rest of 1 or 2 tokens
    for (int64_t T : { (int64_t) 6, (int64_t) 9 }) {
        run_case(rocm, { GGML_TYPE_Q8_0, 4096, 512, 2, T }, rng);
    }

    ggml_backend_free(rocm);
    std::printf("%s\n", n_fail == 0 ? "hip-mmvq-cols: all cases passed" : "hip-mmvq-cols: some cases failed");
    return n_fail == 0 ? 0 : 1;
}
