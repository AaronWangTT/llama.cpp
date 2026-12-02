#pragma once

// include after mmf.cuh and mmvf.cuh
#include "fwht.cuh"
#include "ggml-q35moe-ffn.h"

#include <cctype>
#include <string>

#if defined(__HIP_DEVICE_COMPILE__) && !defined(__gfx1103__)
#error "qwen35moe.pfmmn: compile this kernel for gfx1103 only"
#endif

// qwen35moe.pfmmn: F32 products of a prefill ubatch of qwen35moe (router, beta, alpha) for q35moe_pfmmn_min_tokens to q35moe_pfmmn_max_tokens tokens.
// rocBLAS has one SGEMM kernel for gfx1103 (Tensile MT32x32x8, StaggerU 32 on the row tile), so a token column has the same bits whatever the token count.
// Each value is one fused multiply-add chain from zero, k rises from a start that depends on the 32 row tile and wraps at the end.
constexpr int q35moe_pfmm_rows  = 32;  // rows of w per block; rocBLAS sets one start offset per 32 rows
constexpr int q35moe_pfmm_cols  = 128; // tokens per block
constexpr int q35moe_pfmm_depth = 16;  // k per load

// The kernel replays the F32 SGEMM that rocBLAS takes by default. False if the environment gives the stock product another compute type or
// another GEMM; this goes to the log once. name is the kperf entry that asks.
static bool q35moe_pfmm_stock_sgemm(const char * name) {
    const char * var = nullptr;
    for (const char * v : { "ROCBLAS_USE_HIPBLASLT", "ROCBLAS_TENSILE_LIBPATH", "ROCBLAS_TENSILE_GEMM_OVERRIDE_PATH" }) {
        if (getenv(v) != nullptr) {
            var = v;
        }
    }
    // read on each call and in lower case, as ggml_cuda_mul_mat_cublas does
    if (const char * p = getenv("GGML_CUDA_CUBLAS_COMPUTE_TYPE")) {
        std::string type = p;
        for (char & c : type) {
            c = std::tolower(c);
        }
        if (type == "f16" || type == "fp16" || type == "bf16") {
            var = "GGML_CUDA_CUBLAS_COMPUTE_TYPE";
        }
    }
    if (var == nullptr) {
        return true;
    }
    static bool logged = false;
    if (!logged) {
        logged = true;
        GGML_LOG_WARN("%s: %s is not used, %s is set\n", __func__, name, var);
    }
    return false;
}

// the largest batch of the server; the fixture tests/q35moe-hip-pfmmn.cpp compares every token count up to it with SGEMM
constexpr int q35moe_pfmmn_max_tokens = 2048;
// a partial block does the work of 128 tokens, so SGEMM is faster for small batches (bench of the fixture): they stay with SGEMM
constexpr int q35moe_pfmmn_min_tokens = 128;

static bool q35moe_pfmmn_enabled() {
    return ggml_kperf_on(GGML_KPERF_QWEN35MOE_PFMMN);
}

// dst[i, j] = sum_k w[k, i]*x[k, j]; the last block of 128 tokens may be partial. 256 threads, each owns 4 rows x 4 tokens.
static __global__ void q35moe_pfmmn(const float * w_ptr, const float * x_ptr, float * dst_ptr,
        const int n_k, const int n_rows, const int n_tokens, const int stagger_mask) {
    constexpr int depth = q35moe_pfmm_depth;
    constexpr int rows  = q35moe_pfmm_rows;
    constexpr int cols  = q35moe_pfmm_cols;
    constexpr int nw    = depth*rows/256; // values of w and of x that one thread loads
    constexpr int nx    = depth*cols/256;
    const float * GGML_CUDA_RESTRICT w   = w_ptr;
    const float * GGML_CUDA_RESTRICT x   = x_ptr;
    float       * GGML_CUDA_RESTRICT dst = dst_ptr;

    const int tid  = threadIdx.x;
    const int row0 = blockIdx.x*rows;
    const int col0 = blockIdx.y*cols;

    // k major, so that a thread reads its 4 rows or 4 tokens of one k as one float4
    __shared__ float4 s_w[depth*rows/4];
    __shared__ float4 s_x[depth*cols/4];
    float * s_w1 = (float *) s_w;
    float * s_x1 = (float *) s_x;

    // loads: nw k of one row of w, nx k of one token of x; past the last token the last one is read again, its products are not stored
    const int     lw_row = tid % rows;
    const int     lw_k   = nw*(tid / rows);
    const int     lx_col = tid % cols;
    const int     lx_k   = nx*(tid / cols);
    const float * lw     = w + (int64_t) (row0 + lw_row)*n_k + lw_k;
    const float * lx     = x + (int64_t) min(col0 + lx_col, n_tokens - 1)*n_k + lx_k;

    // products: rows 4*pi .. 4*pi + 3, tokens 4*pj .. 4*pj + 3
    const int pi = tid % (rows/4);
    const int pj = tid / (rows/4);

    float acc[4][4] = {};

    // the rocBLAS kernel starts tile t at iteration 8*(t & mask) of 8 k each
    const int k_start = (blockIdx.x & stagger_mask)*64;
    for (int kb = 0; kb < n_k; kb += depth) {
        int k = k_start + kb;
        if (k >= n_k) {
            k -= n_k;
        }
        float tw[nw];
        float tx[nx];
#pragma unroll
        for (int q = 0; q < nw; q += 2) {
            const float2 v = *(const float2 *) (lw + k + q);
            tw[q + 0] = v.x;
            tw[q + 1] = v.y;
        }
#pragma unroll
        for (int q = 0; q < nx; q += 4) {
            const float4 v = *(const float4 *) (lx + k + q);
            tx[q + 0] = v.x;
            tx[q + 1] = v.y;
            tx[q + 2] = v.z;
            tx[q + 3] = v.w;
        }
        __syncthreads();
#pragma unroll
        for (int q = 0; q < nw; ++q) {
            s_w1[(lw_k + q)*rows + lw_row] = tw[q];
        }
#pragma unroll
        for (int q = 0; q < nx; ++q) {
            s_x1[(lx_k + q)*cols + lx_col] = tx[q];
        }
        __syncthreads();
#pragma unroll
        for (int d = 0; d < depth; ++d) {
            const float4 a4 = s_w[d*(rows/4) + pi];
            const float4 b4 = s_x[d*(cols/4) + pj];
            const float  a[4] = { a4.x, a4.y, a4.z, a4.w };
            const float  b[4] = { b4.x, b4.y, b4.z, b4.w };
#pragma unroll
            for (int j = 0; j < 4; ++j) {
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    acc[j][i] = fmaf(a[i], b[j], acc[j][i]);
                }
            }
        }
    }

#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int col = col0 + 4*pj + j;
        if (col < n_tokens) {
            float4 * out = (float4 *) (dst + (int64_t) col*n_rows + row0 + 4*pi);
            *out = make_float4(acc[j][0], acc[j][1], acc[j][2], acc[j][3]);
        }
    }
}

// qwen35moe.pfmmn_tile: the same products with the same chain per value, 8 rows x 8 tokens per thread, 64 threads per block of 32 rows x 128 tokens.
// The loads of the next 16 k go to registers during the products of the current ones; two shared buffers, one barrier per step.
// blockIdx.z 1 takes w1 and dst1 (qwen35moe.pfmmn_ba: beta and alpha of one x in one launch, both with one row tile).
constexpr int q35moe_pfmm_tile_tm      = 8; // rows per thread
constexpr int q35moe_pfmm_tile_tn      = 8; // tokens per thread
constexpr int q35moe_pfmm_tile_threads = (q35moe_pfmm_rows/q35moe_pfmm_tile_tm)*(q35moe_pfmm_cols/q35moe_pfmm_tile_tn);

static __global__ void __launch_bounds__(q35moe_pfmm_tile_threads) q35moe_pfmmn_tile(const float * w0_ptr, const float * w1_ptr, const float * x_ptr,
        float * dst0_ptr, float * dst1_ptr, const int n_k, const int n_rows, const int n_tokens, const int stagger_mask) {
    constexpr int depth = q35moe_pfmm_depth;
    constexpr int rows  = q35moe_pfmm_rows;
    constexpr int cols  = q35moe_pfmm_cols;
    constexpr int tm    = q35moe_pfmm_tile_tm;
    constexpr int tn    = q35moe_pfmm_tile_tn;
    constexpr int nt    = q35moe_pfmm_tile_threads;
    constexpr int nuw   = rows*depth/4/nt; // float4 loads of w and of x per thread and step
    constexpr int nux   = cols*depth/4/nt;
    static_assert(nuw >= 1 && nuw*4*nt == rows*depth && nux >= 1 && nux*4*nt == cols*depth, "load map");
    const float * GGML_CUDA_RESTRICT w   = blockIdx.z ? w1_ptr : w0_ptr;
    const float * GGML_CUDA_RESTRICT x   = x_ptr;
    float       * GGML_CUDA_RESTRICT dst = blockIdx.z ? dst1_ptr : dst0_ptr;

    const int tid  = threadIdx.x;
    const int row0 = blockIdx.x*rows;
    const int col0 = blockIdx.y*cols;

    // k major, so that a thread reads its rows or tokens of one k as float4
    __shared__ float4 s_w4[2][depth*rows/4];
    __shared__ float4 s_x4[2][depth*cols/4];

    // load unit u = p*nt + tid: 4 k of one row of w or of one token of x; past the last token the last one is read again, its products are not stored
    const float * lw[nuw];
    const float * lx[nux];
    int lw_row[nuw], lw_k[nuw], lx_col[nux], lx_k[nux];
#pragma unroll
    for (int p = 0; p < nuw; ++p) {
        const int u = p*nt + tid;
        lw_row[p] = u / (depth/4);
        lw_k[p]   = 4*(u % (depth/4));
        lw[p]     = w + (int64_t) (row0 + lw_row[p])*n_k + lw_k[p];
    }
#pragma unroll
    for (int p = 0; p < nux; ++p) {
        const int u = p*nt + tid;
        lx_col[p] = u / (depth/4);
        lx_k[p]   = 4*(u % (depth/4));
        lx[p]     = x + (int64_t) min(col0 + lx_col[p], n_tokens - 1)*n_k + lx_k[p];
    }

    // the rocBLAS kernel starts tile t at iteration 8*(t & mask) of 8 k each
    const int k_start = (blockIdx.x & stagger_mask)*64;
    float4 tw[nuw];
    float4 tx[nux];
    const auto gload = [&](const int step) {
        int k = k_start + step*depth;
        if (k >= n_k) {
            k -= n_k;
        }
#pragma unroll
        for (int p = 0; p < nuw; ++p) {
            tw[p] = *(const float4 *) (lw[p] + k);
        }
#pragma unroll
        for (int p = 0; p < nux; ++p) {
            tx[p] = *(const float4 *) (lx[p] + k);
        }
    };
    const auto lstore = [&](const int b) {
        float * s_w = (float *) s_w4[b];
        float * s_x = (float *) s_x4[b];
#pragma unroll
        for (int p = 0; p < nuw; ++p) {
            const float v[4] = { tw[p].x, tw[p].y, tw[p].z, tw[p].w };
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                s_w[(lw_k[p] + q)*rows + lw_row[p]] = v[q];
            }
        }
#pragma unroll
        for (int p = 0; p < nux; ++p) {
            const float v[4] = { tx[p].x, tx[p].y, tx[p].z, tx[p].w };
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                s_x[(lx_k[p] + q)*cols + lx_col[p]] = v[q];
            }
        }
    };

    // products: rows tm*pi .. tm*pi + tm - 1, tokens tn*pj .. tn*pj + tn - 1
    const int pi = tid % (rows/tm);
    const int pj = tid / (rows/tm);

    float acc[tn][tm] = {};
    const int n_steps = n_k / depth;
    gload(0);
    lstore(0);
    __syncthreads();
    for (int step = 0; step < n_steps; ++step) {
        const int b = step & 1;
        if (step + 1 < n_steps) {
            gload(step + 1);
        }
#pragma unroll 2
        for (int d = 0; d < depth; ++d) {
            float a[tm];
            float c[tn];
#pragma unroll
            for (int i = 0; i < tm; i += 4) {
                const float4 v = s_w4[b][(d*rows + tm*pi + i)/4];
                a[i + 0] = v.x;
                a[i + 1] = v.y;
                a[i + 2] = v.z;
                a[i + 3] = v.w;
            }
#pragma unroll
            for (int j = 0; j < tn; j += 4) {
                const float4 v = s_x4[b][(d*cols + tn*pj + j)/4];
                c[j + 0] = v.x;
                c[j + 1] = v.y;
                c[j + 2] = v.z;
                c[j + 3] = v.w;
            }
#pragma unroll
            for (int j = 0; j < tn; ++j) {
#pragma unroll
                for (int i = 0; i < tm; ++i) {
                    acc[j][i] = fmaf(a[i], c[j], acc[j][i]);
                }
            }
        }
        // the other buffer was last read before the barrier of the previous step
        if (step + 1 < n_steps) {
            lstore(b ^ 1);
        }
        __syncthreads();
    }

#pragma unroll
    for (int j = 0; j < tn; ++j) {
        const int col = col0 + tn*pj + j;
        if (col < n_tokens) {
#pragma unroll
            for (int i = 0; i < tm; i += 4) {
                float4 * out = (float4 *) (dst + (int64_t) col*n_rows + row0 + tm*pi + i);
                *out = make_float4(acc[j][i + 0], acc[j][i + 1], acc[j][i + 2], acc[j][i + 3]);
            }
        }
    }
}

static bool q35moe_pfmmn_name_ends_with(const ggml_tensor * t, const char * suffix) {
    const size_t n = strlen(t->name), m = strlen(suffix);
    return n >= m && strcmp(t->name + n - m, suffix) == 0;
}

// the F32 weights of the architecture, [2048, rows]: router with 256 rows, beta and alpha with 32 rows; token counts from q35moe_pfmmn_min_tokens that the stock path gives to SGEMM
static bool q35moe_pfmmn_supported(int device, const ggml_tensor * w, const ggml_tensor * x, const ggml_tensor * dst) {
    const auto & info = ggml_cuda_info().devices[device];
    if (info.cc != GGML_CUDA_CC_OFFSET_AMD + 0x1103 || info.warp_size != 32 || !q35moe_pfmmn_enabled()) {
        return false;
    }
    const int64_t n_k = w->ne[0], n_rows = w->ne[1], n_tokens = x->ne[1];
    if (w->type != GGML_TYPE_F32 || w->view_src || n_k != 2048) {
        return false;
    }
    if (!((n_rows == 256 && q35moe_pfmmn_name_ends_with(w, ".ffn_gate_inp.weight")) ||
          (n_rows == 32 && (q35moe_pfmmn_name_ends_with(w, ".ssm_beta.weight") || q35moe_pfmmn_name_ends_with(w, ".ssm_alpha.weight"))))) {
        return false;
    }
    if (x->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 || x->ne[0] != n_k || dst->ne[0] != n_rows || dst->ne[1] != n_tokens ||
            n_tokens < q35moe_pfmmn_min_tokens || n_tokens > q35moe_pfmmn_max_tokens) {
        return false;
    }
    // few tokens take the vector kernels (other bits than SGEMM), see ggml_cuda_mul_mat
    if (ggml_cuda_should_use_mmvf(w, info.cc, info.warp_size, n_tokens) ||
            ggml_cuda_should_use_mmf(w->type, info.cc, info.warp_size, w->ne, w->nb, n_tokens, /*mul_mat_id =*/ false)) {
        return false;
    }
    for (const ggml_tensor * t : { w, x, dst }) {
        // the kernel loads float4 from x and stores float4 to dst
        if (t->ne[2] != 1 || t->ne[3] != 1 || !ggml_is_contiguous(t) || (uintptr_t) t->data % 16 != 0) {
            return false;
        }
    }
    return q35moe_pfmm_stock_sgemm("qwen35moe.pfmmn");
}

// w1, dst1: a second product of x with the same shape in the same launch (qwen35moe.pfmmn_ba), needs qwen35moe.pfmmn_tile
static void q35moe_pfmmn_launch(ggml_backend_cuda_context & ctx, const ggml_tensor * w, const ggml_tensor * x, ggml_tensor * dst,
        const ggml_tensor * w1 = nullptr, ggml_tensor * dst1 = nullptr) {
    const int n_k = w->ne[0], n_rows = w->ne[1], n_tokens = x->ne[1];
    // start offsets as rocBLAS sets them: up to 32, halved while k/64 is smaller
    int stagger = 32;
    while (stagger > 1 && n_k/64 < stagger) {
        stagger /= 2;
    }
    const bool tile = ggml_kperf_on(GGML_KPERF_QWEN35MOE_PFMMN_TILE);
    GGML_ASSERT(w1 == nullptr || tile);
    if (tile) {
        const dim3 grid(n_rows/q35moe_pfmm_rows, (n_tokens + q35moe_pfmm_cols - 1)/q35moe_pfmm_cols, w1 ? 2 : 1);
        q35moe_pfmmn_tile<<<grid, q35moe_pfmm_tile_threads, 0, ctx.stream()>>>(static_cast<const float *>(w->data),
            static_cast<const float *>(w1 ? w1->data : w->data), static_cast<const float *>(x->data), static_cast<float *>(dst->data),
            static_cast<float *>(dst1 ? dst1->data : dst->data), n_k, n_rows, n_tokens, stagger - 1);
    } else {
        const dim3 grid(n_rows/q35moe_pfmm_rows, (n_tokens + q35moe_pfmm_cols - 1)/q35moe_pfmm_cols);
        q35moe_pfmmn<<<grid, 256, 0, ctx.stream()>>>(static_cast<const float *>(w->data), static_cast<const float *>(x->data),
            static_cast<float *>(dst->data), n_k, n_rows, n_tokens, stagger - 1);
    }
    CUDA_CHECK(cudaGetLastError());
    // for the fixture: one line per product
    if (ggml_kperf_trace(GGML_KPERF_QWEN35MOE_PFMMN)) {
        const char * kernel = w1 ? "ba" : tile ? "tile" : "base";
        GGML_LOG_INFO("Q35MOE_PFMMN_HIT %s rows=%d tokens=%d kernel=%s\n", w->name, n_rows, n_tokens, kernel);
        if (w1) {
            GGML_LOG_INFO("Q35MOE_PFMMN_HIT %s rows=%d tokens=%d kernel=%s\n", w1->name, n_rows, n_tokens, kernel);
        }
    }
}

// qwen35moe.pfmmn_ba: node i is the beta product that the graph code marked, node i + 1 the alpha product of the same x.
// Returns 1 (the alpha node is done too) or 0.
static int q35moe_pfmmn_ba_try(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, const int i) {
    const ggml_tensor * mb = cgraph->nodes[i];
    if (ggml_q35moe_fuse_entry(mb) != GGML_KPERF_QWEN35MOE_PFMMN_BA || !ggml_kperf_on(GGML_KPERF_QWEN35MOE_PFMMN_BA) || i + 1 >= cgraph->n_nodes ||
            ctx.curr_stream_no != 0 || !ctx.stream_context().concurrent_events.empty()) {
        return 0;
    }
    const ggml_tensor * ma = cgraph->nodes[i + 1];
    if (mb->op != GGML_OP_MUL_MAT || ma->op != GGML_OP_MUL_MAT || (ma->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 || ma->src[1] != mb->src[1] ||
            ggml_cuda_op_mul_mat_use_fwht(mb) || ggml_cuda_op_mul_mat_use_fwht(ma)) {
        return 0;
    }
    const ggml_tensor * x = mb->src[1];
    if (!q35moe_pfmmn_name_ends_with(mb->src[0], ".ssm_beta.weight") || !q35moe_pfmmn_name_ends_with(ma->src[0], ".ssm_alpha.weight") ||
            mb->src[0]->ne[1] != q35moe_pfmm_rows || ma->src[0]->ne[1] != q35moe_pfmm_rows ||
            !q35moe_pfmmn_supported(ctx.device, mb->src[0], x, mb) || !q35moe_pfmmn_supported(ctx.device, ma->src[0], x, ma)) {
        return 0;
    }
    // both outputs are written while x is read
    const auto disjoint = [](const ggml_tensor * a, const ggml_tensor * b) {
        const char * a0 = (const char *) a->data;
        const char * b0 = (const char *) b->data;
        return a0 + ggml_nbytes(a) <= b0 || b0 + ggml_nbytes(b) <= a0;
    };
    if (!disjoint(mb, ma) || !disjoint(mb, x) || !disjoint(ma, x)) {
        return 0;
    }
    q35moe_pfmmn_launch(ctx, mb->src[0], x, const_cast<ggml_tensor *>(mb), ma->src[0], const_cast<ggml_tensor *>(ma));
    return 1;
}
