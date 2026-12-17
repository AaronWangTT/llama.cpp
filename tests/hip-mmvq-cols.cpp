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
// Usage: hip-mmvq-cols /abs/path/to/lib/dir

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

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

int main(int argc, char ** argv) {
    // line-buffered: each line is one write, so it stays whole in a log that also takes stderr
    setvbuf(stdout, nullptr, _IOLBF, 0);
    if (argc < 2) {
        std::fprintf(stderr, "usage: hip-mmvq-cols /abs/path/to/lib/dir\n");
        return 2;
    }
    if (setenv("GGML_KPERF_TRACE", "hip.mmvq_rdna3", 1) != 0) {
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
