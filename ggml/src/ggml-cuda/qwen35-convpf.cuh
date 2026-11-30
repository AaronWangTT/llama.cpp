#pragma once
#include "ggml-qwen35-convpf.h"
#include "ggml-qwen35-decode.h"
#include "unary.cuh"

#if defined(__HIP_DEVICE_COMPILE__) && !defined(__gfx1103__)
#error "Compile this CONVPF kernel for gfx1103 only"
#endif

// qwen35.convl2, qwen35moe.convl2: the first n_norm/128 blocks of channels (the heads of q and k) go to the L2 norm
struct qwen35_convl2_args {
    int   n_blocks; // blocks of 128 channels with the norm
    int   ncols;    // 128, the row length of the norm
    float eps;      // of the RMS_NORM node
    float scale;    // of the SCALE node
};

// One thread per channel, one block per 128 channels and 32 tokens. The inputs come straight from cur and past, there is no concat tensor.
// The arithmetic follows ssm_conv_long_token_f32<true, 128, 4, 32> step by step.
// l2: a block of q or k keeps its SiLU outputs in shared memory and writes them after the L2 norm only, with the statements of
// rms_norm_f32<float, 32, 1, true, false, false, true> (the fused RMS_NORM and SCALE of 128 columns: one warp per token row, one float4 per lane)
template <bool l2>
static __global__ void qwen35_convpf(const float * cur_ptr, const float * past_ptr, const float * weight_ptr, float * dst_ptr,
        const int stride_cur, const int n_channels, const int n_t, const qwen35_convl2_args l2a) {
    constexpr int n_conv    = ggml_qwen35_convpf_n_conv;
    constexpr int split_n_t = 32;
    const float * GGML_CUDA_RESTRICT cur    = cur_ptr;
    const float * GGML_CUDA_RESTRICT past   = past_ptr;
    const float * GGML_CUDA_RESTRICT weight = weight_ptr;
    float       * GGML_CUDA_RESTRICT dst    = dst_ptr;

    const int c  = blockIdx.x*blockDim.x + threadIdx.x;
    const int t0 = blockIdx.y*split_n_t;

    float w[n_conv];
#pragma unroll
    for (int j = 0; j < n_conv; j++) {
        w[j] = weight[c*n_conv + j];
    }

    // The inputs of the block: the n_conv - 1 tokens before it and its own tokens.
    float x[n_conv - 1 + split_n_t];
#pragma unroll
    for (int i = 0; i < n_conv - 1 + split_n_t; i++) {
        const int t = t0 + i - (n_conv - 1);
        if (t < 0) {
            x[i] = past[c*(n_conv - 1) + i];
        } else if (t < n_t) {
            x[i] = cur[int64_t(t)*stride_cur + c];
        } else {
            x[i] = 0.0f;
        }
    }

    const bool norm = l2 && (int) blockIdx.x < l2a.n_blocks;

    if (!norm) {
        const float b = 0.0f;
#pragma unroll
        for (int i = 0; i < split_n_t; i++) {
            float sumf = 0.0f;
#pragma unroll
            for (int j = 0; j < n_conv; j++) {
                sumf += x[i + j] * w[j];
            }
            sumf += b;
            if (t0 + i < n_t) {
                dst[int64_t(t0 + i)*n_channels + c] = ggml_cuda_op_silu_single(sumf);
            }
        }
        return;
    }

    if constexpr (l2) {
        constexpr int n_cols = ggml_qwen35_head_dim;
        __shared__ float y[split_n_t][n_cols];
        const float b = 0.0f;
#pragma unroll
        for (int i = 0; i < split_n_t; i++) {
            float sumf = 0.0f;
#pragma unroll
            for (int j = 0; j < n_conv; j++) {
                sumf += x[i + j] * w[j];
            }
            sumf += b;
            y[i][threadIdx.x] = ggml_cuda_op_silu_single(sumf);
        }
        __syncthreads();

        const int lane = threadIdx.x % WARP_SIZE;
        static_assert(n_cols == 4*WARP_SIZE, "the norm reads one float4 per lane");
        for (int i = threadIdx.x / WARP_SIZE; i < split_n_t && t0 + i < n_t; i += blockDim.x / WARP_SIZE) {
            const float4 xs = ((const float4 *) y[i])[lane];
            float tmp = 0.0f;
            tmp += xs.x*xs.x + xs.y*xs.y + xs.z*xs.z + xs.w*xs.w;
            tmp = warp_reduce_sum(tmp);
            const float scale = rsqrtf(tmp / l2a.ncols + l2a.eps);

            float4 r = make_float4(scale*xs.x, scale*xs.y, scale*xs.z, scale*xs.w);
            r.x *= l2a.scale;
            r.y *= l2a.scale;
            r.z *= l2a.scale;
            r.w *= l2a.scale;
            ((float4 *) (dst + int64_t(t0 + i)*n_channels + blockIdx.x*n_cols))[lane] = r;
        }
    }
}

static bool qwen35_convpf_supported(int device, const ggml_tensor * op) {
    const auto & info = ggml_cuda_info().devices[device];
    return info.cc == GGML_CUDA_CC_OFFSET_AMD + 0x1103 && info.warp_size == 32 && (ggml_qwen35_convpf_enabled() || ggml_q35moe_convpf_enabled()) &&
        ggml_qwen35_is_convpf(op);
}

static void qwen35_convpf_launch(ggml_backend_cuda_context & ctx, ggml_tensor * op) {
    const int n_channels = op->ne[0];
    const int n_t        = op->ne[1];
    const dim3 blocks(n_channels/128, (n_t + 31)/32, 1);
    const float * cur    = static_cast<const float *>(op->src[0]->data);
    const float * past   = static_cast<const float *>(op->src[1]->data);
    const float * weight = static_cast<const float *>(op->src[2]->data);
    float *       dst    = static_cast<float *>(op->data);
    const int stride_cur = (int) (op->src[0]->nb[1]/sizeof(float));
    const int n_norm     = ggml_get_op_params_i32(op, ggml_qwen35_convpf_slot_n_norm);
    if (n_norm > 0) {
        // qwen35.convl2, qwen35moe.convl2 (ggml_qwen35_is_convpf checked the entry of the model)
        qwen35_convl2_args l2a;
        l2a.n_blocks = n_norm/128;
        l2a.ncols    = 128;
        l2a.eps      = ggml_get_op_params_f32(op, ggml_qwen35_convpf_slot_eps);
        l2a.scale    = ggml_get_op_params_f32(op, ggml_qwen35_convpf_slot_scale);
        const bool qwen35 = ggml_get_op_params_i32(op, ggml_qwen35_convpf_slot_model) == ggml_qwen35_convl2_model_qwen35;
        if (ggml_kperf_trace(qwen35 ? GGML_KPERF_QWEN35_CONVL2 : GGML_KPERF_QWEN35MOE_CONVL2)) {
            GGML_LOG_INFO("%s_CONVL2_HIT tokens=%d norm=%d\n", qwen35 ? "QWEN35" : "Q35MOE", n_t, n_norm);
        }
        qwen35_convpf<true><<<blocks, 128, 0, ctx.stream()>>>(cur, past, weight, dst, stride_cur, n_channels, n_t, l2a);
    } else {
        qwen35_convpf<false><<<blocks, 128, 0, ctx.stream()>>>(cur, past, weight, dst, stride_cur, n_channels, n_t, {});
    }
    CUDA_CHECK(cudaGetLastError());
}
