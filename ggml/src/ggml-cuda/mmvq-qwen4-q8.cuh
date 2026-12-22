#pragma once

#include "qwen4-q8-layout.h"

namespace qwen4_q8 {

static_assert(QK8_0 == 32 && QK8_1 == 32 && QI8_0 == 8 && VDR_Q8_0_Q8_1_MMVQ == 2, "eight values per lane");
static_assert(chunk == 2048 && blocks == 64 && mmvq_gfx1103_indep_warps == 4, "indexed MMVQ tile");

// Each lane takes eight bytes from each of eight blocks per chunk, just as in the ordinary Q8_0 product.
template <int cols, int pair_unroll = 4>
static __device__ __forceinline__ void mmvq_row(const void * __restrict__ data, const block_q8_1 * __restrict__ y,
        int row, int stride_y, int lane, float (&sum)[cols]) {
    const int group = lane/4;
    const auto * quants = static_cast<const int4 *>(data);
    const auto * index = reinterpret_cast<const codes *>(quants + gdn_rows*(chunk/sizeof(int4)));
    const auto * dict = reinterpret_cast<const uint16_t *>(index + gdn_rows);

    const unsigned hi = index[row].hi[group];
    uint8_t lo[8];
    __builtin_memcpy(lo, index[row].lo[group], sizeof(lo));
    uint16_t bits[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        bits[i] = dict[lo[i] | (((hi >> (2*i)) & 3) << 8)];
    }
#pragma unroll pair_unroll
    for (int pair = 0; pair < 4; ++pair) {
        const int4 x = quants[(4*row + pair)*32 + lane];
        const int2 v[2] = { {x.x, x.y}, {x.z, x.w} };
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int step = 2*pair + j;
            const float d = (float) __ushort_as_half(bits[step]);
#pragma unroll
            for (int c = 0; c < cols; ++c) {
                const auto & a = y[c*stride_y + 8*step + group];
                int2 u;
                __builtin_memcpy(&u, a.qs + 8*(lane%4), sizeof(u));
                const int dot = ggml_cuda_dp4a(v[j].y, u.y, ggml_cuda_dp4a(v[j].x, u.x, 0));
                sum[c] += (d * __low2float(a.ds)) * (float) dot;
            }
        }
    }
}

// The one-column stack has consecutive outputs and may end with a separate, ordinary GDN beta/alpha matrix.
static __global__ void __launch_bounds__(128, 1) mul_mat_vec_q_stack_indexed_one(
        const void * __restrict__ data, const block_q8_0 * tail, const block_q8_1 * y, float * dst) {
    static_assert(gdn_rows % mmvq_gfx1103_indep_warps == 0, "whole waves");
    const int row = blockIdx.x*mmvq_gfx1103_indep_warps + threadIdx.y;
    const int lane = threadIdx.x;
    float sum[1] = {0.0f};
    if (row >= gdn_rows) {
        sum[0] = mmvq_q8_0_row_unroll4(tail, y, (row-gdn_rows)*blocks, blocks, lane);
    } else {
        mmvq_row(data, y, row, blocks, lane, sum);
    }
    const float result = mmvq_dpp_reduce_sum32(sum[0]);
    if (!lane) {
        dst[row] = result;
    }
}

static void launch_one(const ggml_tensor * w, const void * tail, const void * y, float * dst, cudaStream_t stream) {
    constexpr int waves = mmvq_gfx1103_indep_warps;
    const dim3 grid((w->ne[1] + (tail ? 64 : 0))/waves);
    const dim3 block(32, waves);
    const auto * a = static_cast<const block_q8_1 *>(y);
    GGML_ASSERT(supported(w->ne[0], w->ne[1]));
    mul_mat_vec_q_stack_indexed_one<<<grid, block, 0, stream>>>(w->data, static_cast<const block_q8_0 *>(tail), a, dst);
    CUDA_CHECK(cudaGetLastError());
}

static bool mmvq_weight(int device, const ggml_tensor * w) {
    if (device < 0 || device >= ggml_cuda_info().device_count) {
        return false;
    }
    const auto & dev = ggml_cuda_info().devices[device];
    return dev.cc == GGML_CUDA_CC_OFFSET_AMD + 0x1103 && dev.warp_size == 32 && w->type == GGML_TYPE_Q8_0 &&
           w->data && uintptr_t(w->data) % alignof(int4) == 0 && !w->view_src && ggml_is_matrix(w) && ggml_is_contiguous(w) &&
           supported(w->ne[0], w->ne[1]);
}

static void trace_mmvq(const ggml_tensor * w, int64_t cols) {
    if (ggml_kperf_trace(GGML_KPERF_HIP_MMVQ_RDNA3)) {
        GGML_LOG_INFO("QWEN4_Q8_TG_HIT k=%lld n=%lld cols=%lld\n", (long long) w->ne[0], (long long) w->ne[1], (long long) cols);
    }
}

namespace gdn_stack4 {

constexpr int cols = 4;
constexpr int tail_rows = 64;
constexpr int waves = mmvq_gfx1103_indep_warps;
static_assert(gdn_rows % waves == 0 && tail_rows % waves == 0, "no workgroup crosses a matrix boundary");

// The first matrix uses the GDN dictionary. The beta/alpha tail has ordinary Q8_0 blocks and its own column stride.
static __global__ void __launch_bounds__(32*waves, 1) product(
        const void * __restrict__ data, const block_q8_0 * __restrict__ tail, const block_q8_1 * __restrict__ y, float * dst) {
    constexpr int vdr = VDR_Q8_0_Q8_1_MMVQ;
    constexpr int lanes = QI8_0/vdr;
#if defined(__HIP_DEVICE_COMPILE__)
    static_assert(ggml_cuda_get_physical_warp_size() == 32 && get_device_table_id() == MMVQ_PARAMETERS_RDNA2, "gfx1103 stack");
    static_assert(calc_nwarps(GGML_TYPE_Q8_0, cols, MMVQ_PARAMETERS_RDNA2) == 1 &&
            calc_rows_per_block(GGML_TYPE_Q8_0, cols, MMVQ_PARAMETERS_RDNA2, false, 1) == 1, "one wave per row");
#endif
    const int lane = threadIdx.x;
    const int row = blockIdx.x*waves + threadIdx.y;
    const bool indexed = blockIdx.x < gdn_rows/waves;
    float sum[cols] = {};
    if (indexed) {
        mmvq_row<cols, 1>(data, y, row, blocks, lane, sum);
    } else {
        const int base = (row - gdn_rows)*blocks;
        const int kqs = vdr*(lane % lanes);
#pragma unroll 1
        for (int kb = lane/lanes; kb < blocks; kb += 32/lanes) {
#pragma unroll
            for (int c = 0; c < cols; ++c) {
                sum[c] += vec_dot_q8_0_q8_1(tail, y + c*blocks + kb, base + kb, kqs);
            }
        }
    }
    const int first = indexed ? row : cols*gdn_rows + (row - gdn_rows);
    const int stride = indexed ? gdn_rows : tail_rows;
#pragma unroll
    for (int c = 0; c < cols; ++c) {
        const float result = mmvq_dpp_reduce_sum32(sum[c]);
        if (lane == 0) {
            dst[first + c*stride] = result;
        }
    }
}

// The stack checked both weight types, K, equal row strides and the input layout. Only the first weight is packed.
static bool try_launch(int device, const ggml_tensor * w, const ggml_tensor * tail, const void * y, float * dst, cudaStream_t stream) {
    if (!ggml_kperf_on(GGML_KPERF_QWEN4_GDN_STACK4) || !mmvq_weight(device, w) ||
            !ggml_is_matrix(tail) || tail->view_src || tail->ne[1] != tail_rows || tail->nb[1] != blocks*sizeof(block_q8_0) ||
            !tail->data || uintptr_t(tail->data) % alignof(block_q8_0) || !y || uintptr_t(y) % alignof(block_q8_1) ||
            !dst || uintptr_t(dst) % alignof(float)) {
        return false;
    }
    product<<<(gdn_rows + tail_rows)/waves, dim3(32, waves), 0, stream>>>(w->data, static_cast<const block_q8_0 *>(tail->data),
            static_cast<const block_q8_1 *>(y), dst);
    CUDA_CHECK(cudaGetLastError());
    if (ggml_kperf_trace(GGML_KPERF_QWEN4_GDN_STACK4)) {
        GGML_LOG_INFO("QWEN4_Q8_GDN_STACK4_HIT rows=%d tail=%d\n", gdn_rows, tail_rows);
    }
    return true;
}

} // namespace gdn_stack4
} // namespace qwen4_q8
