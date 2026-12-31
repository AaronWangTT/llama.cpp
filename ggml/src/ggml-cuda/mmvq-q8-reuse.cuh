#pragma once

#include "ggml-kperf.h"
#include "ggml-q35moe-ffn.h"

namespace mmvq_q8_reuse {

constexpr uint32_t wave = 32;
constexpr uint32_t rows_per_wave = 4;
constexpr uint32_t waves_per_block = 4;
constexpr uint32_t tile = rows_per_wave*waves_per_block;
constexpr uint32_t blocks_per_iter = wave/4;

// Keep short catch-up batches on MMVQ. Each channel holds two tokens with four streams each.
static bool layout(const ggml_tensor * w, const ggml_tensor * x, const ggml_tensor * y, int64_t padded) {
    const int64_t k = w->ne[0], rows = w->ne[1], channels = x->ne[2];
    return y->op == GGML_OP_MUL_MAT && ggml_q35moe_fuse_entry(y) == GGML_KPERF_QWEN4_MTP_EH_Q8 &&
           y->src[0] == w && y->src[1] == x && w->type == GGML_TYPE_Q8_0 && x->type == GGML_TYPE_F32 && y->type == GGML_TYPE_F32 &&
           w->ne[2] == 1 && w->ne[3] == 1 && x->ne[0] == k && x->ne[1] == 8 && x->ne[3] == 1 &&
           y->ne[0] == rows && y->ne[1] == 8 && y->ne[2] == channels && y->ne[3] == 1 &&
           channels >= 8 && channels <= 65535 && rows > 0 && rows % tile == 0 && rows/tile <= 65535 &&
           k > 0 && k <= padded && padded <= INT32_MAX && padded % QK8_1 == 0 && k % (2*blocks_per_iter*QK8_0) == 0 &&
           rows*(k/QK8_0) <= INT32_MAX && channels*8*(padded/QK8_1) <= INT32_MAX && channels*8*rows <= INT32_MAX &&
           ggml_is_contiguous(w) && ggml_is_contiguous(x) && ggml_is_contiguous(y);
}

static uint32_t stripe_width(uint32_t rows, uint32_t kb, int l2_bytes) {
    // HIP may report zero. Use the gfx1103 L2 size in that case.
    const size_t budget = (l2_bytes > 0 ? l2_bytes : 2*1024*1024)/2;
    uint32_t stripe = 1;
    while ((rows/tile) % (stripe*2) == 0 && size_t(stripe)*2*tile*kb*sizeof(block_q8_0) <= budget) {
        stripe *= 2;
    }
    return stripe;
}

#ifdef GGML_USE_HIP
static_assert(sizeof(size_t) >= 8 && sizeof(block_q8_1) % sizeof(uint32_t) == 0, "packed words and flag alignment");
static_assert(QK8_0 == QK8_1 && QI8_0 == 8 && VDR_Q8_0_Q8_1_MMVQ == 2, "eight values per lane");
static_assert(mmvq_gfx1103_indep_warps == waves_per_block && MMVQ_MAX_BATCH_SIZE >= 8, "MMVQ launch geometry");

// One wave per eight columns, not per row tile. Compare the whole Q8_1 blocks including both half scales.
static __global__ void prefix_equal(const block_q8_1 * __restrict__ x, uint32_t * __restrict__ flags,
                                    uint32_t blocks, uint32_t stride) {
    const auto * group = x + size_t(blockIdx.x)*8*stride;
    uint32_t different = 0;
    const uint32_t words = (blocks/2)*(sizeof(block_q8_1)/4);
    for (uint32_t k = threadIdx.x; k < words; k += wave) {
#pragma unroll
        for (int base = 0; base < 8; base += 4) {
            uint32_t u[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const auto * p = group + size_t(base+j)*stride;
                __builtin_memcpy(u+j, (const char *) p + k*4, 4);
            }
            different |= (u[0]^u[1]) | (u[0]^u[2]) | (u[0]^u[3]);
        }
    }
    const bool equal = __all(different == 0);
    if (threadIdx.x == 0) {
        flags[blockIdx.x] = equal;
    }
}

// Keep the lane ownership, dot product and K order of mul_mat_vec_q<Q8_0, 8>. The same activation feeds all four rows.
template <int C, int step>
static __device__ __forceinline__ void part(const block_q8_0 * __restrict__ w, const block_q8_1 * __restrict__ x,
                                            float (&sum)[rows_per_wave][C], uint32_t kb, uint32_t sx, uint32_t start, uint32_t end) {
    const uint32_t q = 8*(threadIdx.x%4);
#pragma unroll 1
    for (uint32_t k = start + threadIdx.x/4; k < end; k += blocks_per_iter) {
        int weights[rows_per_wave][2];
        float scale[rows_per_wave];
#pragma unroll
        for (int i = 0; i < rows_per_wave; ++i) {
            const auto & b = w[i*kb + k];
            __builtin_memcpy(weights[i], b.qs + q, sizeof(weights[i]));
            scale[i] = (float) b.d;
        }
#pragma unroll
        for (int j = 0; j < C; ++j) {
            const auto & a = x[j*step*sx + k];
            int u[2];
            __builtin_memcpy(u, a.qs + q, sizeof(u));
            const float d = __low2float(a.ds);
#pragma unroll
            for (int i = 0; i < rows_per_wave; ++i) {
                sum[i][j] += vec_dot_q8_0_q8_1_impl<float, VDR_Q8_0_Q8_1_MMVQ>(weights[i], u, scale[i], d);
            }
        }
    }
}

__launch_bounds__(wave*waves_per_block, 1)
static __global__ void product(const block_q8_0 * __restrict__ w, const block_q8_1 * __restrict__ x,
                               const uint32_t * __restrict__ flags, float * __restrict__ y, uint32_t kb, uint32_t sx, uint32_t rows) {
#if defined(__HIP_DEVICE_COMPILE__)
    static_assert(ggml_cuda_get_physical_warp_size() == wave && get_device_table_id() == MMVQ_PARAMETERS_RDNA2, "gfx1103 only");
    static_assert(calc_nwarps(GGML_TYPE_Q8_0, 8, MMVQ_PARAMETERS_RDNA2) == 1 &&
            calc_rows_per_block(GGML_TYPE_Q8_0, 8, MMVQ_PARAMETERS_RDNA2, false, 1) == 1, "one wave per reference row");
#endif
    const uint32_t first = (waves_per_block*(blockIdx.z*gridDim.x + blockIdx.x) + threadIdx.y)*rows_per_wave;
    const uint32_t col = 8*blockIdx.y;
    const auto * weight = w + size_t(first)*kb;
    const auto * input = x + size_t(col)*sx;
    float sum[rows_per_wave][8] = {};
    uint32_t start = 0;
    if (flags[blockIdx.y]) {
        // Copy the unreduced accumulators. Adding two separately reduced halves changes rounding.
        float prefix[rows_per_wave][2] = {};
        start = kb/2;
        part<2, 4>(weight, input, prefix, kb, sx, 0, start);
#pragma unroll
        for (int i = 0; i < rows_per_wave; ++i) {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                sum[i][j] = prefix[i][j/4];
            }
        }
    }
    part<8, 1>(weight, input, sum, kb, sx, start, kb);
#pragma unroll
    for (int i = 0; i < rows_per_wave; ++i) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float result = mmvq_dpp_reduce_sum32(sum[i][j]);
            if (threadIdx.x == 0) {
                y[size_t(col+j)*rows + first+i] = result;
            }
        }
    }
}

// Each pair has two E rows and eight H rows. Copy the E accumulators before adding H, not after reduction.
__launch_bounds__(wave*waves_per_block, 1)
static __global__ void split_product(const block_q8_0 * __restrict__ w, const block_q8_1 * __restrict__ x,
                                     float * __restrict__ y, uint32_t kb, uint32_t rows, uint32_t n) {
    const uint32_t first = (waves_per_block*(blockIdx.z*gridDim.x + blockIdx.x) + threadIdx.y)*rows_per_wave;
    const uint32_t col = 8*blockIdx.y;
    const auto * weight = w + size_t(first)*kb;
    const uint32_t half_k = kb/2;
    float prefix[rows_per_wave][2] = {};
    part<2, 1>(weight, x + size_t(col/4)*half_k, prefix, kb, half_k, 0, half_k);
    float sum[rows_per_wave][8];
#pragma unroll
    for (int i = 0; i < rows_per_wave; ++i) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            sum[i][j] = prefix[i][j/4];
        }
    }
    part<8, 1>(weight + half_k, x + size_t(n + col)*half_k, sum, kb, half_k, 0, half_k);
#pragma unroll
    for (int i = 0; i < rows_per_wave; ++i) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float result = mmvq_dpp_reduce_sum32(sum[i][j]);
            if (threadIdx.x == 0) {
                y[size_t(col+j)*rows + first+i] = result;
            }
        }
    }
}

static void launch(const block_q8_0 * w, const block_q8_1 * x, uint32_t * flags, float * y,
                   uint32_t kb, uint32_t sx, uint32_t rows, uint32_t channels, int l2_bytes, cudaStream_t stream) {
    prefix_equal<<<channels, wave, 0, stream>>>(x, flags, kb, sx);
    CUDA_CHECK(cudaGetLastError());
    const uint32_t stripe = stripe_width(rows, kb, l2_bytes);
    const dim3 grid(stripe, channels, rows/tile/stripe);
    product<<<grid, dim3(wave, waves_per_block), 0, stream>>>(w, x, flags, y, kb, sx, rows);
    CUDA_CHECK(cudaGetLastError());
    if (ggml_kperf_trace(GGML_KPERF_QWEN4_MTP_EH_Q8)) {
        GGML_LOG_INFO("QWEN4_MTP_EH_Q8_HIT K=%u rows=%u channels=%u stripe=%u\n", kb*QK8_0, rows, channels, stripe);
    }
}
#endif

} // namespace mmvq_q8_reuse
