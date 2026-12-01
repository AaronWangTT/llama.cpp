#pragma once
#include "ggml-qwen35-decode.h"
#include "mmq-few.cuh"
#include "unary.cuh"

// needs mmvq.cuh, which has no include guard: include this file after it and after mmvf.cuh

#if defined(__HIP_DEVICE_COMPILE__) && !defined(__gfx1103__)
#error "Compile these one-token ops for gfx1103 only"
#endif

static bool qwen35_decode_device(int device) {
    const auto & info = ggml_cuda_info().devices[device];
    return info.cc == GGML_CUDA_CC_OFFSET_AMD + 0x1103 && info.warp_size == 32;
}

// a state cache in memory of this device; the ops write to it, so a copy made by the scheduler would lose the new state
static bool qwen35_state_on_device(int device, const ggml_tensor * t) {
    const ggml_backend_buffer_t buf = t->view_src ? t->view_src->buffer : t->buffer;
    return buf && buf->buft == ggml_backend_cuda_buffer_type(device);
}

// a weight in memory of this device; the scheduler gives an op with a weight in host memory to the CPU backend
static bool qwen35_weight_on_device(int device, const ggml_tensor * t) {
    const ggml_backend_buffer_t buf = t->view_src ? t->view_src->buffer : t->buffer;
    return buf && buf->buft == ggml_backend_cuda_buffer_type(device) && ggml_backend_buffer_get_usage(buf) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS;
}

//
// mvshare
//

static bool qwen35_mvshare_supported(int device, const ggml_tensor * op) {
    if (!qwen35_decode_device(device) || !(ggml_qwen35_mvshare_enabled() || ggml_q35moe_mvshare_enabled()) || !ggml_qwen35_is_mvshare(op)) {
        return false;
    }
    const int cc = ggml_cuda_info().devices[device].cc;
    const ggml_backend_buffer_type_t buft = ggml_backend_cuda_buffer_type(device);
    for (int j = 1; j < GGML_MAX_SRC && op->src[j]; ++j) {
        const ggml_tensor * w = op->src[j];
        // weights of this device only: no padding to clear, no copy by the scheduler
        if (!w->buffer || w->buffer->buft != buft || ggml_backend_buffer_get_usage(w->buffer) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
            return false;
        }
        // only the products that ggml_cuda_mul_mat gives to ggml_cuda_mul_mat_vec_q
        if (ggml_cuda_should_use_mmq_few(w, op->src[0], nullptr, cc) || !ggml_cuda_should_use_mmvq(w->type, cc, 1)) {
            return false;
        }
    }
    return true;
}

static void qwen35_mvshare_launch(ggml_backend_cuda_context & ctx, ggml_tensor * op) {
    int n_w = 0;
    while (n_w + 1 < GGML_MAX_SRC && op->src[n_w + 1]) {
        n_w++;
    }
    ggml_cuda_mul_mat_vec_q_shared(ctx, op->src + 1, n_w, op->src[0], static_cast<float *>(op->data));
}

//
// mvsharen
//

static bool q35moe_mvsharen_supported(int device, const ggml_tensor * op) {
    if (!qwen35_decode_device(device) || !ggml_q35moe_mvsharen_enabled() || !ggml_q35moe_is_mvsharen(op)) {
        return false;
    }
    const int cc = ggml_cuda_info().devices[device].cc;
    for (int j = 1; j < GGML_MAX_SRC && op->src[j]; ++j) {
        const ggml_tensor * w = op->src[j];
        // only the products that ggml_cuda_mul_mat gives to ggml_cuda_mul_mat_vec_q, with the weight in memory of this device
        if (!qwen35_weight_on_device(device, w) || ggml_cuda_should_use_mmq_few(w, op->src[0], nullptr, cc) || !ggml_cuda_should_use_mmvq(w->type, cc, op->src[0]->ne[1])) {
            return false;
        }
    }
    return true;
}

static void q35moe_mvsharen_launch(ggml_backend_cuda_context & ctx, ggml_tensor * op) {
    int n_w = 0;
    while (n_w + 1 < GGML_MAX_SRC && op->src[n_w + 1]) {
        n_w++;
    }
    if (ggml_kperf_trace(GGML_KPERF_QWEN35MOE_MVSHAREN)) {
        GGML_LOG_INFO("Q35MOE_MVSHAREN_HIT matrices=%d rows=%lld tokens=%lld\n", n_w, (long long) (op->ne[0]/op->src[0]->ne[1]), (long long) op->src[0]->ne[1]);
    }
    if (op->src[0]->ne[1] > 5 && ggml_kperf_trace(GGML_KPERF_QWEN35MOE_MV8)) {
        GGML_LOG_INFO("Q35MOE_MV8_HIT matrices=%d rows=%lld tokens=%lld\n", n_w, (long long) (op->ne[0]/op->src[0]->ne[1]), (long long) op->src[0]->ne[1]);
    }
    ggml_cuda_mul_mat_vec_q_stack(ctx, op->src + 1, n_w, op->src[0], static_cast<float *>(op->data));
}

//
// prep1
//

// one warp per head of 128 channels, a thread owns 4 channels in a row
// conv and SiLU follow ssm_conv_f32<true>, the L2 norm follows rms_norm_f32<32, 1, true, false, false, true>,
// the head values follow op_sigmoid, op_add and unary_gated_op_kernel<op_softplus>
// past and cell can be the same row: a thread reads its part of the row before it writes it
__launch_bounds__(WARP_SIZE, 1)
static __global__ void qwen35_prep1(
        const float * qkv_ptr, const float * beta, const float * alpha, const float * weight_ptr, const float * dt, const float * a,
        const float * states, const int32_t * ids, float * cell_ptr, float * dst_ptr,
        const int64_t state_stride, const int n_channels, const int n_norm, const int n_heads,
        const int ncols, const float eps, const float scale_out) {
    constexpr int n_conv = ggml_qwen35_n_conv;
    constexpr int vec    = ggml_qwen35_head_dim / WARP_SIZE;
    const float * GGML_CUDA_RESTRICT qkv    = qkv_ptr;
    const float * GGML_CUDA_RESTRICT weight = weight_ptr;
    float       * GGML_CUDA_RESTRICT dst    = dst_ptr;

    const int     c0   = blockIdx.x*ggml_qwen35_head_dim + threadIdx.x*vec;
    const float * past = states + ids[0]*state_stride + (int64_t) c0*(n_conv - 1);
    float       * cell = cell_ptr + (int64_t) c0*(n_conv - 1);

    float x[vec][n_conv];
    float w[vec][n_conv];
#pragma unroll
    for (int i = 0; i < vec; i++) {
#pragma unroll
        for (int j = 0; j < n_conv; j++) {
            w[i][j] = weight[(c0 + i)*n_conv + j];
        }
#pragma unroll
        for (int j = 0; j < n_conv - 1; j++) {
            x[i][j] = past[i*(n_conv - 1) + j];
        }
        x[i][n_conv - 1] = qkv[c0 + i];
    }

    float y[vec];
#pragma unroll
    for (int i = 0; i < vec; i++) {
        const float b = 0.0f;
        float sumf = 0.0f;
#pragma unroll
        for (int j = 0; j < n_conv; j++) {
            sumf += x[i][j] * w[i][j];
        }
        sumf += b;
        y[i] = ggml_cuda_op_silu_single(sumf);
    }

#pragma unroll
    for (int i = 0; i < vec; i++) {
#pragma unroll
        for (int j = 0; j < n_conv - 1; j++) {
            cell[i*(n_conv - 1) + j] = x[i][j + 1];
        }
    }

    static_assert(vec == 4, "the norm reads one float4 per thread");
    float4 r = make_float4(y[0], y[1], y[2], y[3]);
    if ((int) blockIdx.x*ggml_qwen35_head_dim < n_norm) {
        const float4 xs = r;
        float tmp = 0.0f;
        tmp += xs.x*xs.x + xs.y*xs.y + xs.z*xs.z + xs.w*xs.w;
        tmp = warp_reduce_sum(tmp);
        const float scale = rsqrtf(tmp / ncols + eps);

        r = make_float4(scale*xs.x, scale*xs.y, scale*xs.z, scale*xs.w);
        r.x *= scale_out;
        r.y *= scale_out;
        r.z *= scale_out;
        r.w *= scale_out;
    }
    dst[c0 + 0] = r.x;
    dst[c0 + 1] = r.y;
    dst[c0 + 2] = r.z;
    dst[c0 + 3] = r.w;

    if (blockIdx.x == 0) {
        for (int h = threadIdx.x; h < n_heads; h += WARP_SIZE) {
            dst[n_channels + h] = 1.0f / (1.0f + expf(-beta[h]));

            const float t = alpha[h] + dt[h];
            dst[n_channels + n_heads + h] = ((t > 20.0f) ? t : log1pf(expf(t))) * a[h];
        }
    }
}

static bool qwen35_prep1_supported(int device, const ggml_tensor * op) {
    return qwen35_decode_device(device) && (ggml_qwen35_prep1_enabled() || ggml_q35moe_prep1_enabled()) && ggml_qwen35_is_prep1(op) &&
        qwen35_weight_on_device(device, op->src[3]) && qwen35_weight_on_device(device, op->src[4]) && qwen35_weight_on_device(device, op->src[5]) &&
        qwen35_state_on_device(device, op->src[6]) && qwen35_state_on_device(device, op->src[8]);
}

static void qwen35_prep1_launch(ggml_backend_cuda_context & ctx, ggml_tensor * op) {
    const int n_channels = ggml_nelements(op->src[0]);
    const int n_heads    = ggml_nelements(op->src[1]);
    qwen35_prep1<<<n_channels/ggml_qwen35_head_dim, WARP_SIZE, 0, ctx.stream()>>>(
        static_cast<const float *>(op->src[0]->data), static_cast<const float *>(op->src[1]->data), static_cast<const float *>(op->src[2]->data),
        static_cast<const float *>(op->src[3]->data), static_cast<const float *>(op->src[4]->data), static_cast<const float *>(op->src[5]->data),
        static_cast<const float *>(op->src[6]->data), static_cast<const int32_t *>(op->src[7]->data), static_cast<float *>(op->src[8]->data),
        static_cast<float *>(op->data), op->src[6]->ne[0], n_channels, ggml_get_op_params_i32(op, ggml_qwen35_prep1_slot_n_norm), n_heads,
        ggml_qwen35_head_dim, ggml_get_op_params_f32(op, ggml_qwen35_prep1_slot_eps), ggml_get_op_params_f32(op, ggml_qwen35_prep1_slot_scale));
    CUDA_CHECK(cudaGetLastError());
}

//
// gdn1
//

// gated_delta_net_cuda<S_v, false, false> of one sequence, statement by statement; the input state is row ids[0] of states.
// states and state can be the same row: a thread reads its part of the state before it writes it
template <int S_v, int cols_per_warp>
__launch_bounds__((ggml_cuda_get_physical_warp_size() < S_v ? ggml_cuda_get_physical_warp_size() : S_v) * 4, 2)
static __global__ void qwen35_gdn1(
        const float * q, const float * k, const float * v, const float * g, const float * beta,
        const float * states, const int32_t * ids, float * dst, float * state,
        const int64_t state_stride, const int64_t H, const int64_t n_tokens, const int64_t neqk1, const uint3 neqk1_magic, const float scale) {
    const uint32_t h_idx = blockIdx.x;

    constexpr int warp_size = ggml_cuda_get_physical_warp_size() < S_v ? ggml_cuda_get_physical_warp_size() : S_v;
    static_assert(S_v % warp_size == 0, "S_v must be a multiple of warp_size");
    constexpr int lanes_per_col = warp_size / cols_per_warp;
    constexpr int rows_per_lane = S_v / lanes_per_col;
    static_assert(S_v % lanes_per_col == 0, "S_v must be a multiple of lanes_per_col");

    const int lane        = threadIdx.x;
    const int col_in_warp = lane / lanes_per_col;
    const int lane_in_col = lane - col_in_warp * lanes_per_col;
    const int col = (blockIdx.z * blockDim.y + threadIdx.y) * cols_per_warp + col_in_warp;

    const uint32_t iq1 = fastmodulo(h_idx, neqk1_magic);

    float * attn_data = dst;

    const float * curr_state = states + ids[0] * state_stride + h_idx * S_v * S_v + col * S_v;
    state += h_idx * S_v * S_v;
    attn_data += h_idx * S_v;

    float s_shard[rows_per_lane];

#pragma unroll
    for (int r = 0; r < rows_per_lane; r++) {
        const int i = r * lanes_per_col + lane_in_col;
        s_shard[r]  = curr_state[i];
    }

    for (int t = 0; t < n_tokens; t++) {
        const float * q_t = q + (t * neqk1 + iq1) * S_v;
        const float * k_t = k + (t * neqk1 + iq1) * S_v;
        const float * v_t = v + (t * H + h_idx) * S_v;

        const int64_t gb_offset = t * H + h_idx;
        const float * beta_t = beta + gb_offset;
        const float * g_t    = g    + gb_offset;

        const float beta_val = *beta_t;

        float k_reg[rows_per_lane];
        float q_reg[rows_per_lane];
#pragma unroll
        for (int r = 0; r < rows_per_lane; r++) {
            const int i = r * lanes_per_col + lane_in_col;
            k_reg[r] = k_t[i];
            q_reg[r] = q_t[i];
        }

        const float g_val = expf(*g_t);

        float kv_shard = 0.0f;
#pragma unroll
        for (int r = 0; r < rows_per_lane; r++) {
            kv_shard += s_shard[r] * k_reg[r];
        }
        float kv_col = warp_reduce_sum<lanes_per_col>(kv_shard);

        float delta_col = (v_t[col] - g_val * kv_col) * beta_val;

        float attn_partial = 0.0f;
#pragma unroll
        for (int r = 0; r < rows_per_lane; r++) {
            s_shard[r]  = g_val * s_shard[r] + k_reg[r] * delta_col;
            attn_partial += s_shard[r] * q_reg[r];
        }

        float attn_col = warp_reduce_sum<lanes_per_col>(attn_partial);

        if (lane_in_col == 0) {
            attn_data[col] = attn_col * scale;
        }

        attn_data += S_v * H;
    }

#pragma unroll
    for (int r = 0; r < rows_per_lane; r++) {
        const int i          = r * lanes_per_col + lane_in_col;
        state[col * S_v + i] = s_shard[r];
    }
}

static bool qwen35_gdn1_supported(int device, const ggml_tensor * op) {
    return qwen35_decode_device(device) && (ggml_qwen35_gdn1_enabled() || ggml_q35moe_gdn1_enabled()) && ggml_qwen35_is_gdn1(op) &&
        qwen35_state_on_device(device, op->src[5]) && qwen35_state_on_device(device, op->src[7]);
}

static void qwen35_gdn1_launch(ggml_backend_cuda_context & ctx, ggml_tensor * op) {
    constexpr int S_v           = ggml_qwen35_head_dim;
    constexpr int cols_per_warp = 4; // gdn_cols_per_warp
    const int64_t H     = op->src[2]->ne[1];
    const int64_t neqk1 = op->src[0]->ne[1];

    // the block layout of launch_gated_delta_net
    const int warp_size = ggml_cuda_info().devices[ctx.device].warp_size;
    const int nsm       = ggml_cuda_info().devices[ctx.device].nsm;
    int num_warps = 4;
    while (num_warps > 1 && H*(S_v / (cols_per_warp * num_warps)) < nsm) {
        num_warps /= 2;
    }
    const dim3 grid_dims(H, 1, (S_v + cols_per_warp * num_warps - 1) / (cols_per_warp * num_warps));
    const dim3 block_dims(warp_size, num_warps, 1);

    qwen35_gdn1<S_v, cols_per_warp><<<grid_dims, block_dims, 0, ctx.stream()>>>(
        static_cast<const float *>(op->src[0]->data), static_cast<const float *>(op->src[1]->data), static_cast<const float *>(op->src[2]->data),
        static_cast<const float *>(op->src[3]->data), static_cast<const float *>(op->src[4]->data),
        static_cast<const float *>(op->src[5]->data), static_cast<const int32_t *>(op->src[6]->data),
        static_cast<float *>(op->data), static_cast<float *>(op->src[7]->data),
        op->src[5]->ne[0], H, 1, neqk1, init_fastdiv_values(neqk1), 1.0f / sqrtf((float) S_v));
    CUDA_CHECK(cudaGetLastError());
}

//
// sums over the lanes of a warp without ds_bpermute: the partner lanes and the order of warp_reduce_sum<width>, so the sums have the same bits
//

// lane i gets the value of lane i ^ mask in its row of 16 lanes (DPP row_xmask); all lanes of the warp must be active
template <int mask>
static __device__ __forceinline__ float q35moe_dec_xor(const float x) {
    static_assert(mask > 0 && mask < 16, "row_xmask stays in a row of 16 lanes");
    return __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, x), 0x160 + mask, 0xF, 0xF, true));
}

// lane i gets the value of lane i ^ 16 (v_permlanex16)
static __device__ __forceinline__ float q35moe_dec_xor16(const float x) {
    return __uint_as_float(__builtin_amdgcn_permlanex16(__float_as_uint(x), __float_as_uint(x), 0x76543210u, 0xfedcba98u, false, false));
}

// warp_reduce_sum<width>(x); with dpp the same additions through DPP moves (and v_permlanex16 for width 32)
template <int width, bool dpp>
static __device__ __forceinline__ float q35moe_dec_reduce(float x) {
    if constexpr (!dpp) {
        return warp_reduce_sum<width>(x);
    } else {
        static_assert(WARP_SIZE == 32 && (width == 8 || width == 32), "the DPP sums are written for 8 or 32 lanes of a warp of 32");
        if constexpr (width == 32) {
            x += q35moe_dec_xor16(x);
            x += q35moe_dec_xor<8>(x);
        }
        x += q35moe_dec_xor<4>(x);
        x += q35moe_dec_xor<2>(x);
        x += q35moe_dec_xor<1>(x);
        return x;
    }
}

// qwen35moe.gdn8: one log line per launch of an op for 6 to 8 tokens
static void q35moe_gdn8_trace(const char * op, const int64_t n_tokens) {
    if (n_tokens > ggml_q35moe_few_max_base && ggml_kperf_trace(GGML_KPERF_QWEN35MOE_GDN8)) {
        GGML_LOG_INFO("Q35MOE_GDN8_HIT %s tokens=%lld\n", op, (long long) n_tokens);
    }
}

//
// prepn
//

// qwen35_prep1 for N tokens of one sequence, token by token; ssm_conv_f32<true> runs the same sums over the tokens.
// Slot s of the cell gets the conv state of s tokens before the end of the batch, one slot per token.
// past can be one of these rows: a thread reads its part of the row before it writes it
// qwen35moe.prepn_load (X): the same values with three changes: weights, past and the qkv values of all tokens in 16-byte loads before the first
// sum (the host checks the alignment), block 0 loads the beta, alpha, dt and a values of its head at the start (n_heads <= WARP_SIZE), and the
// sum of the norm goes through v_permlanex16 and DPP moves
template <int N, bool X = false>
__launch_bounds__(WARP_SIZE, 1)
static __global__ void q35moe_prepn(
        const float * qkv_ptr, const float * beta, const float * alpha, const float * weight_ptr, const float * dt, const float * a,
        const float * states, const int32_t * ids, float * cell_ptr, float * dst_ptr,
        const int64_t state_stride, const int64_t slot_stride, const int n_channels, const int n_norm, const int n_heads,
        const int ncols, const float eps, const float scale_out) {
    constexpr int n_conv = ggml_qwen35_n_conv;
    constexpr int vec    = ggml_qwen35_head_dim / WARP_SIZE;
    constexpr bool load16 = X;
    constexpr bool bg     = X;
    constexpr bool dpp    = X;
    const float * GGML_CUDA_RESTRICT qkv    = qkv_ptr;
    const float * GGML_CUDA_RESTRICT weight = weight_ptr;
    float       * GGML_CUDA_RESTRICT dst    = dst_ptr;

    const int     c0   = blockIdx.x*ggml_qwen35_head_dim + threadIdx.x*vec;
    const float * past = states + ids[0]*state_stride + (int64_t) c0*(n_conv - 1);
    float       * cell = cell_ptr + (int64_t) c0*(n_conv - 1);

    float x[vec][n_conv - 1 + N];
    float w[vec][n_conv];
    if constexpr (load16) {
        static_assert(n_conv == 4 && vec == 4, "one float4 of weights per channel, three float4 of past and one float4 of qkv per token per thread");
        // the same values as the loads below: w[i][j] = weight[(c0 + i)*n_conv + j], x[i][j] = past[i*(n_conv - 1) + j] for j < n_conv - 1
        const float4 * w4 = (const float4 *) (weight + c0*n_conv);
        const float4 * p4 = (const float4 *) past;
        float4 wv[vec];
        float4 pv[n_conv - 1];
        float4 qv[N];
#pragma unroll
        for (int i = 0; i < vec; i++) {
            wv[i] = w4[i];
        }
#pragma unroll
        for (int m = 0; m < n_conv - 1; m++) {
            pv[m] = p4[m];
        }
#pragma unroll
        for (int t = 0; t < N; t++) {
            qv[t] = *(const float4 *) (qkv + t*n_channels + c0);
        }
#pragma unroll
        for (int i = 0; i < vec; i++) {
            w[i][0] = wv[i].x;
            w[i][1] = wv[i].y;
            w[i][2] = wv[i].z;
            w[i][3] = wv[i].w;
        }
        float pf[vec*(n_conv - 1)];
#pragma unroll
        for (int m = 0; m < n_conv - 1; m++) {
            pf[4*m + 0] = pv[m].x;
            pf[4*m + 1] = pv[m].y;
            pf[4*m + 2] = pv[m].z;
            pf[4*m + 3] = pv[m].w;
        }
#pragma unroll
        for (int i = 0; i < vec; i++) {
#pragma unroll
            for (int j = 0; j < n_conv - 1; j++) {
                x[i][j] = pf[i*(n_conv - 1) + j];
            }
        }
#pragma unroll
        for (int t = 0; t < N; t++) {
            x[0][n_conv - 1 + t] = qv[t].x;
            x[1][n_conv - 1 + t] = qv[t].y;
            x[2][n_conv - 1 + t] = qv[t].z;
            x[3][n_conv - 1 + t] = qv[t].w;
        }
    } else {
#pragma unroll
        for (int i = 0; i < vec; i++) {
#pragma unroll
            for (int j = 0; j < n_conv; j++) {
                w[i][j] = weight[(c0 + i)*n_conv + j];
            }
#pragma unroll
            for (int j = 0; j < n_conv - 1; j++) {
                x[i][j] = past[i*(n_conv - 1) + j];
            }
#pragma unroll
            for (int t = 0; t < N; t++) {
                x[i][n_conv - 1 + t] = qkv[t*n_channels + c0 + i];
            }
        }
    }

    // bg: the inputs of beta and gate of head threadIdx.x for all tokens (block 0)
    float bg_beta[N]  = {};
    float bg_alpha[N] = {};
    float bg_dt = 0.0f;
    float bg_a  = 0.0f;
    if constexpr (bg) {
        if (blockIdx.x == 0 && (int) threadIdx.x < n_heads) {
#pragma unroll
            for (int t = 0; t < N; t++) {
                bg_beta[t]  = beta[t*n_heads + threadIdx.x];
                bg_alpha[t] = alpha[t*n_heads + threadIdx.x];
            }
            bg_dt = dt[threadIdx.x];
            bg_a  = a[threadIdx.x];
        }
    }

    static_assert(vec == 4, "the norm reads one float4 per thread");
#pragma unroll
    for (int t = 0; t < N; t++) {
        float y[vec];
#pragma unroll
        for (int i = 0; i < vec; i++) {
            const float b = 0.0f;
            float sumf = 0.0f;
#pragma unroll
            for (int j = 0; j < n_conv; j++) {
                sumf += x[i][t + j] * w[i][j];
            }
            sumf += b;
            y[i] = ggml_cuda_op_silu_single(sumf);
        }

        float4 r = make_float4(y[0], y[1], y[2], y[3]);
        if ((int) blockIdx.x*ggml_qwen35_head_dim < n_norm) {
            const float4 xs = r;
            float tmp = 0.0f;
            tmp += xs.x*xs.x + xs.y*xs.y + xs.z*xs.z + xs.w*xs.w;
            tmp = q35moe_dec_reduce<WARP_SIZE, dpp>(tmp);
            const float scale = rsqrtf(tmp / ncols + eps);

            r = make_float4(scale*xs.x, scale*xs.y, scale*xs.z, scale*xs.w);
            r.x *= scale_out;
            r.y *= scale_out;
            r.z *= scale_out;
            r.w *= scale_out;
        }
        dst[t*n_channels + c0 + 0] = r.x;
        dst[t*n_channels + c0 + 1] = r.y;
        dst[t*n_channels + c0 + 2] = r.z;
        dst[t*n_channels + c0 + 3] = r.w;
    }

#pragma unroll
    for (int s = 0; s < N; s++) {
#pragma unroll
        for (int i = 0; i < vec; i++) {
#pragma unroll
            for (int j = 0; j < n_conv - 1; j++) {
                cell[s*slot_stride + i*(n_conv - 1) + j] = x[i][N - s + j];
            }
        }
    }

    if (blockIdx.x == 0) {
        float * dst_beta = dst + N*n_channels;
        float * dst_gate = dst_beta + N*n_heads;
        if constexpr (bg) {
            if ((int) threadIdx.x < n_heads) {
                const int h = threadIdx.x;
#pragma unroll
                for (int t = 0; t < N; t++) {
                    dst_beta[t*n_heads + h] = 1.0f / (1.0f + expf(-bg_beta[t]));

                    const float v = bg_alpha[t] + bg_dt;
                    dst_gate[t*n_heads + h] = ((v > 20.0f) ? v : log1pf(expf(v))) * bg_a;
                }
            }
        } else {
            for (int t = 0; t < N; t++) {
                for (int h = threadIdx.x; h < n_heads; h += WARP_SIZE) {
                    dst_beta[t*n_heads + h] = 1.0f / (1.0f + expf(-beta[t*n_heads + h]));

                    const float v = alpha[t*n_heads + h] + dt[h];
                    dst_gate[t*n_heads + h] = ((v > 20.0f) ? v : log1pf(expf(v))) * a[h];
                }
            }
        }
    }
}

static bool q35moe_prepn_supported(int device, const ggml_tensor * op) {
    return qwen35_decode_device(device) && ggml_q35moe_prepn_enabled() && ggml_q35moe_is_prepn(op) &&
        qwen35_weight_on_device(device, op->src[3]) && qwen35_weight_on_device(device, op->src[4]) && qwen35_weight_on_device(device, op->src[5]) &&
        qwen35_state_on_device(device, op->src[6]) && qwen35_state_on_device(device, op->src[8]);
}

template <int N, bool X>
static void q35moe_prepn_launch_n(ggml_backend_cuda_context & ctx, ggml_tensor * op) {
    const int     n_channels  = op->src[0]->ne[0];
    const int     n_heads     = ggml_nelements(op->src[4]);
    const int64_t slot_stride = ggml_get_op_params_i32(op, ggml_q35moe_prepn_slot_slot_rows)*op->src[6]->ne[0];
    q35moe_prepn<N, X><<<n_channels/ggml_qwen35_head_dim, WARP_SIZE, 0, ctx.stream()>>>(
        static_cast<const float *>(op->src[0]->data), static_cast<const float *>(op->src[1]->data), static_cast<const float *>(op->src[2]->data),
        static_cast<const float *>(op->src[3]->data), static_cast<const float *>(op->src[4]->data), static_cast<const float *>(op->src[5]->data),
        static_cast<const float *>(op->src[6]->data), static_cast<const int32_t *>(op->src[7]->data), static_cast<float *>(op->src[8]->data),
        static_cast<float *>(op->data), op->src[6]->ne[0], slot_stride, n_channels, ggml_get_op_params_i32(op, ggml_qwen35_prep1_slot_n_norm), n_heads,
        ggml_qwen35_head_dim, ggml_get_op_params_f32(op, ggml_qwen35_prep1_slot_eps), ggml_get_op_params_f32(op, ggml_qwen35_prep1_slot_scale));
    CUDA_CHECK(cudaGetLastError());
}

// the conditions of qwen35moe.prepn_load: 16-byte aligned rows, one head per lane
static bool q35moe_prepn_load_ok(const ggml_tensor * op) {
    const auto al16 = [](const ggml_tensor * t) { return ((uintptr_t) t->data) % 16 == 0; };
    return op->src[0]->ne[0] % 4 == 0 && op->src[6]->ne[0] % 4 == 0 && al16(op->src[0]) && al16(op->src[3]) && al16(op->src[6]) &&
        ggml_nelements(op->src[4]) <= WARP_SIZE;
}

template <bool X>
static void q35moe_prepn_launch_x(ggml_backend_cuda_context & ctx, ggml_tensor * op) {
    static_assert(ggml_q35moe_few_max == 8, "one kernel per token count");
    switch (op->src[0]->ne[1]) {
        case 2: q35moe_prepn_launch_n<2, X>(ctx, op); break;
        case 3: q35moe_prepn_launch_n<3, X>(ctx, op); break;
        case 4: q35moe_prepn_launch_n<4, X>(ctx, op); break;
        case 5: q35moe_prepn_launch_n<5, X>(ctx, op); break;
        case 6: q35moe_prepn_launch_n<6, X>(ctx, op); break;
        case 7: q35moe_prepn_launch_n<7, X>(ctx, op); break;
        case 8: q35moe_prepn_launch_n<8, X>(ctx, op); break;
        default: GGML_ABORT("fatal error");
    }
}

static void q35moe_prepn_launch(ggml_backend_cuda_context & ctx, ggml_tensor * op) {
    q35moe_gdn8_trace("prepn", op->src[0]->ne[1]);
    if (ggml_kperf_on(GGML_KPERF_QWEN35MOE_PREPN_LOAD) && q35moe_prepn_load_ok(op)) {
        if (ggml_kperf_trace(GGML_KPERF_QWEN35MOE_PREPN_LOAD)) {
            GGML_LOG_INFO("Q35MOE_PREPN_LOAD_HIT tokens=%lld channels=%lld\n", (long long) op->src[0]->ne[1], (long long) op->src[0]->ne[0]);
        }
        q35moe_prepn_launch_x<true>(ctx, op);
    } else {
        q35moe_prepn_launch_x<false>(ctx, op);
    }
}

//
// gdnn
//

// gated_delta_net_cuda<S_v, false, true> of one sequence, statement by statement; the input state is row ids[0] of states.
// Slot s of the cell gets the state of s tokens before the end of the batch, one slot per token.
// The input state can be one of these rows: a thread reads its part of the state before it writes it
template <int S_v, int cols_per_warp>
__launch_bounds__((ggml_cuda_get_physical_warp_size() < S_v ? ggml_cuda_get_physical_warp_size() : S_v) * 4, 2)
static __global__ void q35moe_gdnn(
        const float * q, const float * k, const float * v, const float * g, const float * beta,
        const float * states, const int32_t * ids, float * dst, float * state,
        const int64_t state_stride, const int64_t slot_stride, const int64_t H, const int64_t n_tokens,
        const int64_t sq2, const int64_t sv2, const uint3 neqk1_magic, const float scale) {
    const uint32_t h_idx = blockIdx.x;

    constexpr int warp_size = ggml_cuda_get_physical_warp_size() < S_v ? ggml_cuda_get_physical_warp_size() : S_v;
    static_assert(S_v % warp_size == 0, "S_v must be a multiple of warp_size");
    constexpr int lanes_per_col = warp_size / cols_per_warp;
    constexpr int rows_per_lane = S_v / lanes_per_col;
    static_assert(S_v % lanes_per_col == 0, "S_v must be a multiple of lanes_per_col");

    const int lane        = threadIdx.x;
    const int col_in_warp = lane / lanes_per_col;
    const int lane_in_col = lane - col_in_warp * lanes_per_col;
    const int col = (blockIdx.z * blockDim.y + threadIdx.y) * cols_per_warp + col_in_warp;

    const uint32_t iq1 = fastmodulo(h_idx, neqk1_magic);

    float * attn_data = dst;

    const float * curr_state = states + ids[0] * state_stride + h_idx * S_v * S_v + col * S_v;
    state += h_idx * S_v * S_v;
    attn_data += h_idx * S_v;

    float s_shard[rows_per_lane];

#pragma unroll
    for (int r = 0; r < rows_per_lane; r++) {
        const int i = r * lanes_per_col + lane_in_col;
        s_shard[r]  = curr_state[i];
    }

    for (int t = 0; t < n_tokens; t++) {
        const float * q_t = q + t * sq2 + iq1 * S_v;
        const float * k_t = k + t * sq2 + iq1 * S_v;
        const float * v_t = v + t * sv2 + h_idx * S_v;

        const int64_t gb_offset = t * H + h_idx;
        const float * beta_t = beta + gb_offset;
        const float * g_t    = g    + gb_offset;

        const float beta_val = *beta_t;

        float k_reg[rows_per_lane];
        float q_reg[rows_per_lane];
#pragma unroll
        for (int r = 0; r < rows_per_lane; r++) {
            const int i = r * lanes_per_col + lane_in_col;
            k_reg[r] = k_t[i];
            q_reg[r] = q_t[i];
        }

        const float g_val = expf(*g_t);

        float kv_shard = 0.0f;
#pragma unroll
        for (int r = 0; r < rows_per_lane; r++) {
            kv_shard += s_shard[r] * k_reg[r];
        }
        float kv_col = warp_reduce_sum<lanes_per_col>(kv_shard);

        float delta_col = (v_t[col] - g_val * kv_col) * beta_val;

        float attn_partial = 0.0f;
#pragma unroll
        for (int r = 0; r < rows_per_lane; r++) {
            s_shard[r]  = g_val * s_shard[r] + k_reg[r] * delta_col;
            attn_partial += s_shard[r] * q_reg[r];
        }

        float attn_col = warp_reduce_sum<lanes_per_col>(attn_partial);

        if (lane_in_col == 0) {
            attn_data[col] = attn_col * scale;
        }

        attn_data += S_v * H;

        const int target_slot = (int) n_tokens - 1 - t;
        float * snapshot = state + target_slot * slot_stride;
#pragma unroll
        for (int r = 0; r < rows_per_lane; r++) {
            const int i = r * lanes_per_col + lane_in_col;
            snapshot[col * S_v + i] = s_shard[r];
        }
    }
}

// qwen35moe.gdnn_pre: q35moe_gdnn for N tokens with the inputs of all tokens in registers before the token loop.
// The statements of a token and their order are those of q35moe_gdnn; only the loads move.
template <int S_v, int cols_per_warp, int N>
__launch_bounds__((ggml_cuda_get_physical_warp_size() < S_v ? ggml_cuda_get_physical_warp_size() : S_v) * 4, 2)
static __global__ void q35moe_gdnn_pre(
        const float * q, const float * k, const float * v, const float * g, const float * beta,
        const float * states, const int32_t * ids, float * dst, float * state,
        const int64_t state_stride, const int64_t slot_stride, const int64_t H,
        const int64_t sq2, const int64_t sv2, const uint3 neqk1_magic, const float scale) {
    const uint32_t h_idx = blockIdx.x;

    constexpr int warp_size = ggml_cuda_get_physical_warp_size() < S_v ? ggml_cuda_get_physical_warp_size() : S_v;
    static_assert(S_v % warp_size == 0, "S_v must be a multiple of warp_size");
    constexpr int lanes_per_col = warp_size / cols_per_warp;
    constexpr int rows_per_lane = S_v / lanes_per_col;
    static_assert(S_v % lanes_per_col == 0, "S_v must be a multiple of lanes_per_col");

    const int lane        = threadIdx.x;
    const int col_in_warp = lane / lanes_per_col;
    const int lane_in_col = lane - col_in_warp * lanes_per_col;
    const int col = (blockIdx.z * blockDim.y + threadIdx.y) * cols_per_warp + col_in_warp;

    const uint32_t iq1 = fastmodulo(h_idx, neqk1_magic);

    float * attn_data = dst;

    const float * curr_state = states + ids[0] * state_stride + h_idx * S_v * S_v + col * S_v;
    state += h_idx * S_v * S_v;
    attn_data += h_idx * S_v;

    float s_shard[rows_per_lane];

#pragma unroll
    for (int r = 0; r < rows_per_lane; r++) {
        const int i = r * lanes_per_col + lane_in_col;
        s_shard[r]  = curr_state[i];
    }

    float k_reg[N][rows_per_lane];
    float q_reg[N][rows_per_lane];
    float v_val[N];
    float g_in[N];
    float beta_in[N];
#pragma unroll
    for (int t = 0; t < N; t++) {
        const float * q_t = q + t * sq2 + iq1 * S_v;
        const float * k_t = k + t * sq2 + iq1 * S_v;
        const float * v_t = v + t * sv2 + h_idx * S_v;
#pragma unroll
        for (int r = 0; r < rows_per_lane; r++) {
            const int i = r * lanes_per_col + lane_in_col;
            k_reg[t][r] = k_t[i];
            q_reg[t][r] = q_t[i];
        }
        v_val[t]   = v_t[col];
        g_in[t]    = g[t * H + h_idx];
        beta_in[t] = beta[t * H + h_idx];
    }

#pragma unroll
    for (int t = 0; t < N; t++) {
        const float beta_val = beta_in[t];

        const float g_val = expf(g_in[t]);

        float kv_shard = 0.0f;
#pragma unroll
        for (int r = 0; r < rows_per_lane; r++) {
            kv_shard += s_shard[r] * k_reg[t][r];
        }
        float kv_col = warp_reduce_sum<lanes_per_col>(kv_shard);

        float delta_col = (v_val[t] - g_val * kv_col) * beta_val;

        float attn_partial = 0.0f;
#pragma unroll
        for (int r = 0; r < rows_per_lane; r++) {
            s_shard[r]  = g_val * s_shard[r] + k_reg[t][r] * delta_col;
            attn_partial += s_shard[r] * q_reg[t][r];
        }

        float attn_col = warp_reduce_sum<lanes_per_col>(attn_partial);

        if (lane_in_col == 0) {
            attn_data[col] = attn_col * scale;
        }

        attn_data += S_v * H;

        const int target_slot = N - 1 - t;
        float * snapshot = state + target_slot * slot_stride;
#pragma unroll
        for (int r = 0; r < rows_per_lane; r++) {
            const int i = r * lanes_per_col + lane_in_col;
            snapshot[col * S_v + i] = s_shard[r];
        }
    }
}

static bool q35moe_gdnn_supported(int device, const ggml_tensor * op) {
    return qwen35_decode_device(device) && ggml_q35moe_gdnn_enabled() && ggml_q35moe_is_gdnn(op) &&
        qwen35_state_on_device(device, op->src[5]) && qwen35_state_on_device(device, op->src[7]);
}

static void q35moe_gdnn_launch(ggml_backend_cuda_context & ctx, ggml_tensor * op) {
    constexpr int S_v           = ggml_qwen35_head_dim;
    constexpr int cols_per_warp = 4; // gdn_cols_per_warp
    const int64_t H           = op->src[2]->ne[1];
    const int64_t neqk1       = op->src[0]->ne[1];
    const int64_t slot_stride = ggml_get_op_params_i32(op, ggml_q35moe_gdnn_slot_slot_rows)*op->src[5]->ne[0];

    // the block layout of launch_gated_delta_net
    const int warp_size = ggml_cuda_info().devices[ctx.device].warp_size;
    const int nsm       = ggml_cuda_info().devices[ctx.device].nsm;
    int num_warps = 4;
    while (num_warps > 1 && H*(S_v / (cols_per_warp * num_warps)) < nsm) {
        num_warps /= 2;
    }
    const dim3 grid_dims(H, 1, (S_v + cols_per_warp * num_warps - 1) / (cols_per_warp * num_warps));
    const dim3 block_dims(warp_size, num_warps, 1);

    const int64_t n_tokens = op->src[2]->ne[2];
    q35moe_gdn8_trace("gdnn", n_tokens);
    // 6 to 8 tokens (qwen35moe.gdn8) take q35moe_gdnn: the same statements, without the registers for the inputs of all tokens
    if (ggml_kperf_on(GGML_KPERF_QWEN35MOE_GDNN_PRE) && n_tokens >= 2 && n_tokens <= ggml_q35moe_few_max_base) {
        static_assert(ggml_q35moe_few_max_base == 5, "one kernel per token count");
        decltype(&q35moe_gdnn_pre<S_v, cols_per_warp, 2>) kernel = nullptr;
        switch (n_tokens) {
            case 2: kernel = q35moe_gdnn_pre<S_v, cols_per_warp, 2>; break;
            case 3: kernel = q35moe_gdnn_pre<S_v, cols_per_warp, 3>; break;
            case 4: kernel = q35moe_gdnn_pre<S_v, cols_per_warp, 4>; break;
            default: kernel = q35moe_gdnn_pre<S_v, cols_per_warp, 5>; break;
        }
        if (ggml_kperf_trace(GGML_KPERF_QWEN35MOE_GDNN_PRE)) {
            GGML_LOG_INFO("Q35MOE_GDNN_PRE_HIT tokens=%lld heads=%lld\n", (long long) n_tokens, (long long) H);
        }
        kernel<<<grid_dims, block_dims, 0, ctx.stream()>>>(
            static_cast<const float *>(op->src[0]->data), static_cast<const float *>(op->src[1]->data), static_cast<const float *>(op->src[2]->data),
            static_cast<const float *>(op->src[3]->data), static_cast<const float *>(op->src[4]->data),
            static_cast<const float *>(op->src[5]->data), static_cast<const int32_t *>(op->src[6]->data),
            static_cast<float *>(op->data), static_cast<float *>(op->src[7]->data),
            op->src[5]->ne[0], slot_stride, H,
            (int64_t) (op->src[0]->nb[2]/sizeof(float)), (int64_t) (op->src[2]->nb[2]/sizeof(float)), init_fastdiv_values(neqk1),
            1.0f / sqrtf((float) S_v));
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    q35moe_gdnn<S_v, cols_per_warp><<<grid_dims, block_dims, 0, ctx.stream()>>>(
        static_cast<const float *>(op->src[0]->data), static_cast<const float *>(op->src[1]->data), static_cast<const float *>(op->src[2]->data),
        static_cast<const float *>(op->src[3]->data), static_cast<const float *>(op->src[4]->data),
        static_cast<const float *>(op->src[5]->data), static_cast<const int32_t *>(op->src[6]->data),
        static_cast<float *>(op->data), static_cast<float *>(op->src[7]->data),
        op->src[5]->ne[0], slot_stride, H, op->src[2]->ne[2],
        (int64_t) (op->src[0]->nb[2]/sizeof(float)), (int64_t) (op->src[2]->nb[2]/sizeof(float)), init_fastdiv_values(neqk1),
        1.0f / sqrtf((float) S_v));
    CUDA_CHECK(cudaGetLastError());
}

//
// gdn_replay: gdnr (gdnn_pre without snapshots, with the replay of the kept tokens) and gdnm (the replay alone)
//

// offsets in a half of a pend row, see ggml_q35moe_gdnr_pend_half()
struct q35moe_pend_offs {
    int64_t v, g, b;
};

static __host__ __device__ __forceinline__ q35moe_pend_offs q35moe_pend_offsets(const int64_t H, const int64_t nqk) {
    constexpr int64_t n_max = ggml_q35moe_few_max;
    const int64_t v = n_max*nqk*ggml_qwen35_head_dim;
    const int64_t g = v + n_max*H*ggml_qwen35_head_dim;
    return { v, g, g + n_max*H };
}

// kept tokens of a rep pair, 0 for a bad pair (the CPU reference does the same)
static __device__ __forceinline__ int q35moe_rep_count(const int32_t * rep) {
    const int32_t n = rep[0];
    const int32_t h = rep[1];
    return n > 0 && n <= ggml_q35moe_few_max && (h == 0 || h == 1) ? n : 0;
}

// the state update of the token loop of q35moe_gdnn_pre for the kept tokens of a pend half p (no output): the same statements in the same order
// with dpp the sums over the lanes of a column go through DPP moves
template <int S_v, int lanes_per_col, int rows_per_lane, bool dpp = false>
static __device__ __forceinline__ void q35moe_gdn_replay(float (&s_shard)[rows_per_lane], const float * p, const int n_keep,
        const q35moe_pend_offs po, const int64_t H, const int64_t nqk, const uint32_t h_idx, const uint32_t iq1, const int col, const int lane_in_col) {
    for (int t = 0; t < n_keep; t++) {
        const float * k_t = p + (t * nqk + iq1) * S_v;

        float k_reg[rows_per_lane];
#pragma unroll
        for (int r = 0; r < rows_per_lane; r++) {
            const int i = r * lanes_per_col + lane_in_col;
            k_reg[r] = k_t[i];
        }
        const float v_val    = p[po.v + (t * H + h_idx) * S_v + col];
        const float beta_val = p[po.b + t * H + h_idx];

        const float g_val = expf(p[po.g + t * H + h_idx]);

        float kv_shard = 0.0f;
#pragma unroll
        for (int r = 0; r < rows_per_lane; r++) {
            kv_shard += s_shard[r] * k_reg[r];
        }
        float kv_col = q35moe_dec_reduce<lanes_per_col, dpp>(kv_shard);

        float delta_col = (v_val - g_val * kv_col) * beta_val;

#pragma unroll
        for (int r = 0; r < rows_per_lane; r++) {
            s_shard[r]  = g_val * s_shard[r] + k_reg[r] * delta_col;
        }
    }
}

// q35moe_gdnn_pre for N tokens of one sequence in a cell in replay form. The state is row ids[0] when no token is kept, else the row of
// slot 0 of the cell c = ids[0] % slot_rows with the kept tokens of half rep[1] of its pend row replayed. The state goes to the row of the
// cell of the batch (state), the inputs of the N tokens to the other half of its pend row.
template <int S_v, int cols_per_warp, int N>
__launch_bounds__((ggml_cuda_get_physical_warp_size() < S_v ? ggml_cuda_get_physical_warp_size() : S_v) * 4, 2)
static __global__ void q35moe_gdnr(
        const float * q, const float * k, const float * v, const float * g, const float * beta,
        const float * states, const int32_t * ids, const int32_t * rep, float * pend, float * dst, float * state,
        const int64_t state_stride, const int64_t slot_rows, const int64_t pend_stride, const int64_t n_half, const int64_t c_dst,
        const int64_t H, const int64_t nqk, const int64_t sq2, const int64_t sv2, const uint3 neqk1_magic, const float scale) {
    const uint32_t h_idx = blockIdx.x;

    constexpr int warp_size = ggml_cuda_get_physical_warp_size() < S_v ? ggml_cuda_get_physical_warp_size() : S_v;
    static_assert(S_v % warp_size == 0, "S_v must be a multiple of warp_size");
    constexpr int lanes_per_col = warp_size / cols_per_warp;
    constexpr int rows_per_lane = S_v / lanes_per_col;
    static_assert(S_v % lanes_per_col == 0, "S_v must be a multiple of lanes_per_col");

    const int lane        = threadIdx.x;
    const int col_in_warp = lane / lanes_per_col;
    const int lane_in_col = lane - col_in_warp * lanes_per_col;
    const int col = (blockIdx.z * blockDim.y + threadIdx.y) * cols_per_warp + col_in_warp;

    const uint32_t iq1 = fastmodulo(h_idx, neqk1_magic);

    const q35moe_pend_offs po = q35moe_pend_offsets(H, nqk);

    const int     n_keep = q35moe_rep_count(rep);
    const int     half   = rep[1] == 1 ? 1 : 0;
    const int64_t row    = ids[0];
    const int64_t c_src  = row % slot_rows;

    float * attn_data = dst;

    const float * curr_state = states + (n_keep > 0 ? c_src : row) * state_stride + h_idx * S_v * S_v + col * S_v;
    state += h_idx * S_v * S_v;
    attn_data += h_idx * S_v;

    float s_shard[rows_per_lane];

#pragma unroll
    for (int r = 0; r < rows_per_lane; r++) {
        const int i = r * lanes_per_col + lane_in_col;
        s_shard[r]  = curr_state[i];
    }

    float k_reg[N][rows_per_lane];
    float q_reg[N][rows_per_lane];
    float v_val[N];
    float g_in[N];
    float beta_in[N];
#pragma unroll
    for (int t = 0; t < N; t++) {
        const float * q_t = q + t * sq2 + iq1 * S_v;
        const float * k_t = k + t * sq2 + iq1 * S_v;
        const float * v_t = v + t * sv2 + h_idx * S_v;
#pragma unroll
        for (int r = 0; r < rows_per_lane; r++) {
            const int i = r * lanes_per_col + lane_in_col;
            k_reg[t][r] = k_t[i];
            q_reg[t][r] = q_t[i];
        }
        v_val[t]   = v_t[col];
        g_in[t]    = g[t * H + h_idx];
        beta_in[t] = beta[t * H + h_idx];
    }

    q35moe_gdn_replay<S_v, lanes_per_col, rows_per_lane>(s_shard, pend + c_src * pend_stride + half * n_half, n_keep, po, H, nqk, h_idx, iq1,
            col, lane_in_col);

    // the state before the batch; a thread writes the values that it read
#pragma unroll
    for (int r = 0; r < rows_per_lane; r++) {
        const int i = r * lanes_per_col + lane_in_col;
        state[col * S_v + i] = s_shard[r];
    }

#pragma unroll
    for (int t = 0; t < N; t++) {
        const float beta_val = beta_in[t];

        const float g_val = expf(g_in[t]);

        float kv_shard = 0.0f;
#pragma unroll
        for (int r = 0; r < rows_per_lane; r++) {
            kv_shard += s_shard[r] * k_reg[t][r];
        }
        float kv_col = warp_reduce_sum<lanes_per_col>(kv_shard);

        float delta_col = (v_val[t] - g_val * kv_col) * beta_val;

        float attn_partial = 0.0f;
#pragma unroll
        for (int r = 0; r < rows_per_lane; r++) {
            s_shard[r]  = g_val * s_shard[r] + k_reg[t][r] * delta_col;
            attn_partial += s_shard[r] * q_reg[t][r];
        }

        float attn_col = warp_reduce_sum<lanes_per_col>(attn_partial);

        if (lane_in_col == 0) {
            attn_data[col] = attn_col * scale;
        }

        attn_data += S_v * H;
    }

    // the inputs of the N tokens: k by the first column group of the first value head of each key head, v by the lane of its column
    float * p_dst = pend + c_dst * pend_stride + (1 - half) * n_half;
#pragma unroll
    for (int t = 0; t < N; t++) {
        if (h_idx < nqk && blockIdx.z == 0 && threadIdx.y == 0 && col_in_warp == 0) {
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                p_dst[(t * nqk + iq1) * S_v + r * lanes_per_col + lane_in_col] = k_reg[t][r];
            }
        }
        if (lane_in_col == 0) {
            p_dst[po.v + (t * H + h_idx) * S_v + col] = v_val[t];
        }
        if (blockIdx.z == 0 && threadIdx.y == 0 && lane == 0) {
            p_dst[po.g + t * H + h_idx] = g_in[t];
            p_dst[po.b + t * H + h_idx] = beta_in[t];
        }
    }
}

// qwen35moe.gdnr_dpp: q35moe_gdnr with the same statements on the same values, three changes: the sums over the 8 lanes of a column go through DPP
// moves instead of ds_bpermute, q of the batch is loaded after the replay (fewer registers live during the replay: 219 -> 160 VGPRs for 4 tokens),
// and k, v, gate and beta of the batch go to the pend row right after the state before the batch, before the token loop. The pend half that the
// replay reads is never the one that the op writes (another cell, or the other half of the same cell).
template <int S_v, int cols_per_warp, int N>
__launch_bounds__((ggml_cuda_get_physical_warp_size() < S_v ? ggml_cuda_get_physical_warp_size() : S_v) * 4, 2)
static __global__ void q35moe_gdnrx(
        const float * q, const float * k, const float * v, const float * g, const float * beta,
        const float * states, const int32_t * ids, const int32_t * rep, float * pend, float * dst, float * state,
        const int64_t state_stride, const int64_t slot_rows, const int64_t pend_stride, const int64_t n_half, const int64_t c_dst,
        const int64_t H, const int64_t nqk, const int64_t sq2, const int64_t sv2, const uint3 neqk1_magic, const float scale) {
    const uint32_t h_idx = blockIdx.x;

    constexpr int warp_size = ggml_cuda_get_physical_warp_size() < S_v ? ggml_cuda_get_physical_warp_size() : S_v;
    static_assert(S_v % warp_size == 0, "S_v must be a multiple of warp_size");
    constexpr int lanes_per_col = warp_size / cols_per_warp;
    constexpr int rows_per_lane = S_v / lanes_per_col;
    static_assert(S_v % lanes_per_col == 0, "S_v must be a multiple of lanes_per_col");

    const int lane        = threadIdx.x;
    const int col_in_warp = lane / lanes_per_col;
    const int lane_in_col = lane - col_in_warp * lanes_per_col;
    const int col = (blockIdx.z * blockDim.y + threadIdx.y) * cols_per_warp + col_in_warp;

    const uint32_t iq1 = fastmodulo(h_idx, neqk1_magic);

    const q35moe_pend_offs po = q35moe_pend_offsets(H, nqk);

    const int     n_keep = q35moe_rep_count(rep);
    const int     half   = rep[1] == 1 ? 1 : 0;
    const int64_t row    = ids[0];
    const int64_t c_src  = row % slot_rows;

    float * attn_data = dst;

    const float * curr_state = states + (n_keep > 0 ? c_src : row) * state_stride + h_idx * S_v * S_v + col * S_v;
    state += h_idx * S_v * S_v;
    attn_data += h_idx * S_v;

    float s_shard[rows_per_lane];

#pragma unroll
    for (int r = 0; r < rows_per_lane; r++) {
        const int i = r * lanes_per_col + lane_in_col;
        s_shard[r]  = curr_state[i];
    }

    float k_reg[N][rows_per_lane];
    float q_reg[N][rows_per_lane];
    float v_val[N];
    float g_in[N];
    float beta_in[N];
#pragma unroll
    for (int t = 0; t < N; t++) {
        const float * k_t = k + t * sq2 + iq1 * S_v;
        const float * v_t = v + t * sv2 + h_idx * S_v;
#pragma unroll
        for (int r = 0; r < rows_per_lane; r++) {
            const int i = r * lanes_per_col + lane_in_col;
            k_reg[t][r] = k_t[i];
        }
        v_val[t]   = v_t[col];
        g_in[t]    = g[t * H + h_idx];
        beta_in[t] = beta[t * H + h_idx];
    }

    q35moe_gdn_replay<S_v, lanes_per_col, rows_per_lane, true>(s_shard, pend + c_src * pend_stride + half * n_half, n_keep, po, H, nqk,
            h_idx, iq1, col, lane_in_col);

    // q of the batch
#pragma unroll
    for (int t = 0; t < N; t++) {
        const float * q_t = q + t * sq2 + iq1 * S_v;
#pragma unroll
        for (int r = 0; r < rows_per_lane; r++) {
            q_reg[t][r] = q_t[r * lanes_per_col + lane_in_col];
        }
    }

    // the state before the batch; a thread writes the values that it read
#pragma unroll
    for (int r = 0; r < rows_per_lane; r++) {
        const int i = r * lanes_per_col + lane_in_col;
        state[col * S_v + i] = s_shard[r];
    }

    // the inputs of the N tokens: k by the first column group of the first value head of each key head, v by the lane of its column
    float * p_dst = pend + c_dst * pend_stride + (1 - half) * n_half;
#pragma unroll
    for (int t = 0; t < N; t++) {
        if (h_idx < nqk && blockIdx.z == 0 && threadIdx.y == 0 && col_in_warp == 0) {
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                p_dst[(t * nqk + iq1) * S_v + r * lanes_per_col + lane_in_col] = k_reg[t][r];
            }
        }
        if (lane_in_col == 0) {
            p_dst[po.v + (t * H + h_idx) * S_v + col] = v_val[t];
        }
        if (blockIdx.z == 0 && threadIdx.y == 0 && lane == 0) {
            p_dst[po.g + t * H + h_idx] = g_in[t];
            p_dst[po.b + t * H + h_idx] = beta_in[t];
        }
    }

#pragma unroll
    for (int t = 0; t < N; t++) {
        const float beta_val = beta_in[t];

        const float g_val = expf(g_in[t]);

        float kv_shard = 0.0f;
#pragma unroll
        for (int r = 0; r < rows_per_lane; r++) {
            kv_shard += s_shard[r] * k_reg[t][r];
        }
        float kv_col = q35moe_dec_reduce<lanes_per_col, true>(kv_shard);

        float delta_col = (v_val[t] - g_val * kv_col) * beta_val;

        float attn_partial = 0.0f;
#pragma unroll
        for (int r = 0; r < rows_per_lane; r++) {
            s_shard[r]  = g_val * s_shard[r] + k_reg[t][r] * delta_col;
            attn_partial += s_shard[r] * q_reg[t][r];
        }

        float attn_col = q35moe_dec_reduce<lanes_per_col, true>(attn_partial);

        if (lane_in_col == 0) {
            attn_data[col] = attn_col * scale;
        }

        attn_data += S_v * H;
    }
}

// qwen35moe.gdn8: q35moe_gdnrx for N = 6 to 8 tokens. The inputs of the batch are loaded in chunks of up to 4 tokens: k, v, gate and beta of a
// chunk, the replay (first chunk), q of the chunk, the state before the batch (first chunk), the kept inputs of the chunk, the token loop of
// the chunk. The statements of a token and their order are those of q35moe_gdnrx (dpp) or q35moe_gdnr (no dpp); only the loads and stores move.
template <int S_v, int cols_per_warp, int N, bool dpp>
__launch_bounds__((ggml_cuda_get_physical_warp_size() < S_v ? ggml_cuda_get_physical_warp_size() : S_v) * 4, 2)
static __global__ void q35moe_gdnr8(
        const float * q, const float * k, const float * v, const float * g, const float * beta,
        const float * states, const int32_t * ids, const int32_t * rep, float * pend, float * dst, float * state,
        const int64_t state_stride, const int64_t slot_rows, const int64_t pend_stride, const int64_t n_half, const int64_t c_dst,
        const int64_t H, const int64_t nqk, const int64_t sq2, const int64_t sv2, const uint3 neqk1_magic, const float scale) {
    const uint32_t h_idx = blockIdx.x;

    constexpr int warp_size = ggml_cuda_get_physical_warp_size() < S_v ? ggml_cuda_get_physical_warp_size() : S_v;
    static_assert(S_v % warp_size == 0, "S_v must be a multiple of warp_size");
    constexpr int lanes_per_col = warp_size / cols_per_warp;
    constexpr int rows_per_lane = S_v / lanes_per_col;
    static_assert(S_v % lanes_per_col == 0, "S_v must be a multiple of lanes_per_col");
    constexpr int CH = 4;
    static_assert(N > CH && N <= 2*CH, "two chunks");

    const int lane        = threadIdx.x;
    const int col_in_warp = lane / lanes_per_col;
    const int lane_in_col = lane - col_in_warp * lanes_per_col;
    const int col = (blockIdx.z * blockDim.y + threadIdx.y) * cols_per_warp + col_in_warp;

    const uint32_t iq1 = fastmodulo(h_idx, neqk1_magic);

    const q35moe_pend_offs po = q35moe_pend_offsets(H, nqk);

    const int     n_keep = q35moe_rep_count(rep);
    const int     half   = rep[1] == 1 ? 1 : 0;
    const int64_t row    = ids[0];
    const int64_t c_src  = row % slot_rows;

    float * attn_data = dst;

    const float * curr_state = states + (n_keep > 0 ? c_src : row) * state_stride + h_idx * S_v * S_v + col * S_v;
    state += h_idx * S_v * S_v;
    attn_data += h_idx * S_v;

    float s_shard[rows_per_lane];

#pragma unroll
    for (int r = 0; r < rows_per_lane; r++) {
        const int i = r * lanes_per_col + lane_in_col;
        s_shard[r]  = curr_state[i];
    }

    float * p_dst = pend + c_dst * pend_stride + (1 - half) * n_half;

#pragma unroll
    for (int t0 = 0; t0 < N; t0 += CH) {
        float k_reg[CH][rows_per_lane];
        float q_reg[CH][rows_per_lane];
        float v_val[CH];
        float g_in[CH];
        float beta_in[CH];
#pragma unroll
        for (int j = 0; j < CH; j++) {
            const int t = t0 + j;
            if (t < N) {
                const float * k_t = k + t * sq2 + iq1 * S_v;
                const float * v_t = v + t * sv2 + h_idx * S_v;
#pragma unroll
                for (int r = 0; r < rows_per_lane; r++) {
                    k_reg[j][r] = k_t[r * lanes_per_col + lane_in_col];
                }
                v_val[j]   = v_t[col];
                g_in[j]    = g[t * H + h_idx];
                beta_in[j] = beta[t * H + h_idx];
            }
        }

        if (t0 == 0) {
            q35moe_gdn_replay<S_v, lanes_per_col, rows_per_lane, dpp>(s_shard, pend + c_src * pend_stride + half * n_half, n_keep, po, H, nqk,
                    h_idx, iq1, col, lane_in_col);
        }

#pragma unroll
        for (int j = 0; j < CH; j++) {
            const int t = t0 + j;
            if (t < N) {
                const float * q_t = q + t * sq2 + iq1 * S_v;
#pragma unroll
                for (int r = 0; r < rows_per_lane; r++) {
                    q_reg[j][r] = q_t[r * lanes_per_col + lane_in_col];
                }
            }
        }

        // the state before the batch; a thread writes the values that it read
        if (t0 == 0) {
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                const int i = r * lanes_per_col + lane_in_col;
                state[col * S_v + i] = s_shard[r];
            }
        }

        // the inputs of the tokens of the chunk, as in q35moe_gdnrx
#pragma unroll
        for (int j = 0; j < CH; j++) {
            const int t = t0 + j;
            if (t < N) {
                if (h_idx < nqk && blockIdx.z == 0 && threadIdx.y == 0 && col_in_warp == 0) {
#pragma unroll
                    for (int r = 0; r < rows_per_lane; r++) {
                        p_dst[(t * nqk + iq1) * S_v + r * lanes_per_col + lane_in_col] = k_reg[j][r];
                    }
                }
                if (lane_in_col == 0) {
                    p_dst[po.v + (t * H + h_idx) * S_v + col] = v_val[j];
                }
                if (blockIdx.z == 0 && threadIdx.y == 0 && lane == 0) {
                    p_dst[po.g + t * H + h_idx] = g_in[j];
                    p_dst[po.b + t * H + h_idx] = beta_in[j];
                }
            }
        }

#pragma unroll
        for (int j = 0; j < CH; j++) {
            if (t0 + j < N) {
                const float beta_val = beta_in[j];

                const float g_val = expf(g_in[j]);

                float kv_shard = 0.0f;
#pragma unroll
                for (int r = 0; r < rows_per_lane; r++) {
                    kv_shard += s_shard[r] * k_reg[j][r];
                }
                float kv_col = q35moe_dec_reduce<lanes_per_col, dpp>(kv_shard);

                float delta_col = (v_val[j] - g_val * kv_col) * beta_val;

                float attn_partial = 0.0f;
#pragma unroll
                for (int r = 0; r < rows_per_lane; r++) {
                    s_shard[r]  = g_val * s_shard[r] + k_reg[j][r] * delta_col;
                    attn_partial += s_shard[r] * q_reg[j][r];
                }

                float attn_col = q35moe_dec_reduce<lanes_per_col, dpp>(attn_partial);

                if (lane_in_col == 0) {
                    attn_data[col] = attn_col * scale;
                }

                attn_data += S_v * H;
            }
        }
    }
}

// the replay alone, block row y is sequence y: the kept tokens of the cell c = ids[y] % slot_rows on its row of slot 0, written to row ids[y]
template <int S_v, int cols_per_warp>
__launch_bounds__((ggml_cuda_get_physical_warp_size() < S_v ? ggml_cuda_get_physical_warp_size() : S_v) * 4, 2)
static __global__ void q35moe_gdnm(
        float * states, const float * pend, const int32_t * ids, const int32_t * rep,
        const int64_t state_stride, const int64_t slot_rows, const int64_t pend_stride, const int64_t n_half,
        const int64_t H, const int64_t nqk, const uint3 neqk1_magic) {
    const uint32_t h_idx = blockIdx.x;
    const int      seq   = blockIdx.y;

    constexpr int warp_size = ggml_cuda_get_physical_warp_size() < S_v ? ggml_cuda_get_physical_warp_size() : S_v;
    constexpr int lanes_per_col = warp_size / cols_per_warp;
    constexpr int rows_per_lane = S_v / lanes_per_col;

    const int n_keep = q35moe_rep_count(rep + 2 * seq);
    if (n_keep == 0) {
        return;
    }
    const int     half = rep[2 * seq + 1] == 1 ? 1 : 0;
    const int64_t row  = ids[seq];
    const int64_t c    = row % slot_rows;

    const int lane        = threadIdx.x;
    const int col_in_warp = lane / lanes_per_col;
    const int lane_in_col = lane - col_in_warp * lanes_per_col;
    const int col = (blockIdx.z * blockDim.y + threadIdx.y) * cols_per_warp + col_in_warp;

    const uint32_t iq1 = fastmodulo(h_idx, neqk1_magic);

    const q35moe_pend_offs po = q35moe_pend_offsets(H, nqk);

    const float * curr_state = states + c * state_stride + h_idx * S_v * S_v + col * S_v;

    float s_shard[rows_per_lane];

#pragma unroll
    for (int r = 0; r < rows_per_lane; r++) {
        const int i = r * lanes_per_col + lane_in_col;
        s_shard[r]  = curr_state[i];
    }

    q35moe_gdn_replay<S_v, lanes_per_col, rows_per_lane>(s_shard, pend + c * pend_stride + half * n_half, n_keep, po, H, nqk, h_idx, iq1,
            col, lane_in_col);

    float * out = states + row * state_stride + h_idx * S_v * S_v + col * S_v;
#pragma unroll
    for (int r = 0; r < rows_per_lane; r++) {
        const int i = r * lanes_per_col + lane_in_col;
        out[i] = s_shard[r];
    }
}

static bool q35moe_gdnr_supported(int device, const ggml_tensor * op) {
    return qwen35_decode_device(device) && ggml_q35moe_gdn_replay_enabled() && ggml_q35moe_is_gdnr(op) &&
        qwen35_state_on_device(device, op->src[5]) && qwen35_state_on_device(device, op->src[8]);
}

static bool q35moe_gdnm_supported(int device, const ggml_tensor * op) {
    return qwen35_decode_device(device) && ggml_q35moe_gdn_replay_enabled() && ggml_q35moe_is_gdnm(op) &&
        qwen35_state_on_device(device, op->src[0]) && qwen35_state_on_device(device, op->src[1]);
}

// the block layout of launch_gated_delta_net, as in q35moe_gdnn_launch
static void q35moe_gdn_blocks(ggml_backend_cuda_context & ctx, const int64_t H, const int64_t n_seqs, dim3 & grid_dims, dim3 & block_dims) {
    constexpr int S_v           = ggml_qwen35_head_dim;
    constexpr int cols_per_warp = 4; // gdn_cols_per_warp
    const int warp_size = ggml_cuda_info().devices[ctx.device].warp_size;
    const int nsm       = ggml_cuda_info().devices[ctx.device].nsm;
    int num_warps = 4;
    while (num_warps > 1 && H*(S_v / (cols_per_warp * num_warps)) < nsm) {
        num_warps /= 2;
    }
    grid_dims  = dim3(H, n_seqs, (S_v + cols_per_warp * num_warps - 1) / (cols_per_warp * num_warps));
    block_dims = dim3(warp_size, num_warps, 1);
}

static void q35moe_gdnr_launch(ggml_backend_cuda_context & ctx, ggml_tensor * op) {
    constexpr int S_v           = ggml_qwen35_head_dim;
    constexpr int cols_per_warp = 4;
    const ggml_tensor * states = op->src[5];
    const ggml_tensor * pend   = op->src[8];
    const int64_t H         = op->src[2]->ne[1];
    const int64_t neqk1     = op->src[0]->ne[1];
    const int64_t n_tokens  = op->src[2]->ne[2];
    const int64_t slot_rows = ggml_get_op_params_i32(op, ggml_q35moe_gdnr_slot_slot_rows);
    const int64_t c_dst     = ggml_get_op_params_i32(op, ggml_q35moe_gdnr_slot_cell);

    dim3 grid_dims;
    dim3 block_dims;
    q35moe_gdn_blocks(ctx, H, 1, grid_dims, block_dims);

    const bool x = ggml_kperf_on(GGML_KPERF_QWEN35MOE_GDNR_DPP);
    static_assert(ggml_q35moe_few_max == 8, "one kernel per token count");
    decltype(&q35moe_gdnr<S_v, cols_per_warp, 2>) kernel = nullptr;
    switch (n_tokens) {
        case 2: kernel = x ? q35moe_gdnrx<S_v, cols_per_warp, 2> : q35moe_gdnr<S_v, cols_per_warp, 2>; break;
        case 3: kernel = x ? q35moe_gdnrx<S_v, cols_per_warp, 3> : q35moe_gdnr<S_v, cols_per_warp, 3>; break;
        case 4: kernel = x ? q35moe_gdnrx<S_v, cols_per_warp, 4> : q35moe_gdnr<S_v, cols_per_warp, 4>; break;
        case 5: kernel = x ? q35moe_gdnrx<S_v, cols_per_warp, 5> : q35moe_gdnr<S_v, cols_per_warp, 5>; break;
        case 6: kernel = x ? q35moe_gdnr8<S_v, cols_per_warp, 6, true> : q35moe_gdnr8<S_v, cols_per_warp, 6, false>; break;
        case 7: kernel = x ? q35moe_gdnr8<S_v, cols_per_warp, 7, true> : q35moe_gdnr8<S_v, cols_per_warp, 7, false>; break;
        case 8: kernel = x ? q35moe_gdnr8<S_v, cols_per_warp, 8, true> : q35moe_gdnr8<S_v, cols_per_warp, 8, false>; break;
        default: GGML_ABORT("fatal error");
    }
    q35moe_gdn8_trace("gdnr", n_tokens);
    if (ggml_kperf_trace(GGML_KPERF_QWEN35MOE_GDN_REPLAY)) {
        GGML_LOG_INFO("Q35MOE_GDNR_HIT tokens=%lld heads=%lld\n", (long long) n_tokens, (long long) H);
    }
    if (x && ggml_kperf_trace(GGML_KPERF_QWEN35MOE_GDNR_DPP)) {
        GGML_LOG_INFO("Q35MOE_GDNR_DPP_HIT tokens=%lld heads=%lld\n", (long long) n_tokens, (long long) H);
    }
    kernel<<<grid_dims, block_dims, 0, ctx.stream()>>>(
        static_cast<const float *>(op->src[0]->data), static_cast<const float *>(op->src[1]->data), static_cast<const float *>(op->src[2]->data),
        static_cast<const float *>(op->src[3]->data), static_cast<const float *>(op->src[4]->data),
        static_cast<const float *>(states->data), static_cast<const int32_t *>(op->src[6]->data), static_cast<const int32_t *>(op->src[7]->data),
        static_cast<float *>(pend->data), static_cast<float *>(op->data), static_cast<float *>(states->data) + c_dst*states->ne[0],
        states->ne[0], slot_rows, pend->ne[0], ggml_q35moe_gdnr_pend_half(H, neqk1), c_dst, H, neqk1,
        (int64_t) (op->src[0]->nb[2]/sizeof(float)), (int64_t) (op->src[2]->nb[2]/sizeof(float)), init_fastdiv_values(neqk1),
        1.0f / sqrtf((float) S_v));
    CUDA_CHECK(cudaGetLastError());
}

static void q35moe_gdnm_launch(ggml_backend_cuda_context & ctx, ggml_tensor * op) {
    constexpr int S_v           = ggml_qwen35_head_dim;
    constexpr int cols_per_warp = 4;
    ggml_tensor *       states = op->src[0];
    const ggml_tensor * pend   = op->src[1];
    const int64_t H         = states->ne[0]/(S_v*S_v);
    const int64_t n_seqs    = ggml_nelements(op->src[2]);
    const int64_t slot_rows = ggml_get_op_params_i32(op, ggml_q35moe_gdnr_slot_slot_rows);
    // the key head count that gives the row size of pend
    int64_t neqk1 = 0;
    for (int64_t n = 1; n <= H; ++n) {
        if (H % n == 0 && pend->ne[0] == ggml_q35moe_gdnr_pend_row(H, n)) {
            neqk1 = n;
            break;
        }
    }
    GGML_ASSERT(neqk1 > 0);

    dim3 grid_dims;
    dim3 block_dims;
    q35moe_gdn_blocks(ctx, H, n_seqs, grid_dims, block_dims);

    if (ggml_kperf_trace(GGML_KPERF_QWEN35MOE_GDN_REPLAY)) {
        GGML_LOG_INFO("Q35MOE_GDNM_HIT seqs=%lld heads=%lld\n", (long long) n_seqs, (long long) H);
    }
    q35moe_gdnm<S_v, cols_per_warp><<<grid_dims, block_dims, 0, ctx.stream()>>>(
        static_cast<float *>(states->data), static_cast<const float *>(pend->data), static_cast<const int32_t *>(op->src[2]->data),
        static_cast<const int32_t *>(op->src[3]->data), states->ne[0], slot_rows, pend->ne[0], ggml_q35moe_gdnr_pend_half(H, neqk1),
        H, neqk1, init_fastdiv_values(neqk1));
    CUDA_CHECK(cudaGetLastError());
}

//
// post1
//

// one warp per head, a thread owns 4 values in a row
// the norm follows rms_norm_f32<32, 1, true, true>, the gate follows unary_gated_op_kernel<op_silu>
__launch_bounds__(WARP_SIZE, 1)
static __global__ void qwen35_post1(const float * x_ptr, const float * w_ptr, const float * z_ptr, float * dst_ptr, const int ncols, const float eps) {
    constexpr int vec = ggml_qwen35_head_dim / WARP_SIZE;
    static_assert(vec == 4, "the norm reads one float4 per thread");
    const float * GGML_CUDA_RESTRICT x   = x_ptr;
    const float * GGML_CUDA_RESTRICT w   = w_ptr;
    const float * GGML_CUDA_RESTRICT z   = z_ptr;
    float       * GGML_CUDA_RESTRICT dst = dst_ptr;

    const int i0 = blockIdx.x*ggml_qwen35_head_dim + threadIdx.x*vec;

    const float4 xs = make_float4(x[i0 + 0], x[i0 + 1], x[i0 + 2], x[i0 + 3]);
    float tmp = 0.0f;
    tmp += xs.x*xs.x + xs.y*xs.y + xs.z*xs.z + xs.w*xs.w;
    tmp = warp_reduce_sum(tmp);
    const float scale = rsqrtf(tmp / ncols + eps);

    float4 r = make_float4(scale*xs.x, scale*xs.y, scale*xs.z, scale*xs.w);
    const float4 m = make_float4(w[threadIdx.x*vec + 0], w[threadIdx.x*vec + 1], w[threadIdx.x*vec + 2], w[threadIdx.x*vec + 3]);
    r.x *= m.x;
    r.y *= m.y;
    r.z *= m.z;
    r.w *= m.w;

    dst[i0 + 0] = ggml_cuda_op_silu_single(z[i0 + 0]) * r.x;
    dst[i0 + 1] = ggml_cuda_op_silu_single(z[i0 + 1]) * r.y;
    dst[i0 + 2] = ggml_cuda_op_silu_single(z[i0 + 2]) * r.z;
    dst[i0 + 3] = ggml_cuda_op_silu_single(z[i0 + 3]) * r.w;
}

static bool qwen35_post1_supported(int device, const ggml_tensor * op) {
    return qwen35_decode_device(device) && (ggml_qwen35_post1_enabled() || ggml_q35moe_post1_enabled() || ggml_q35moe_postn_enabled()) &&
        ggml_qwen35_is_post1(op) &&
        qwen35_weight_on_device(device, op->src[1]);
}

static void qwen35_post1_launch(ggml_backend_cuda_context & ctx, ggml_tensor * op) {
    const int n = ggml_nelements(op->src[0]);
    qwen35_post1<<<n/ggml_qwen35_head_dim, WARP_SIZE, 0, ctx.stream()>>>(
        static_cast<const float *>(op->src[0]->data), static_cast<const float *>(op->src[1]->data), static_cast<const float *>(op->src[2]->data),
        static_cast<float *>(op->data), ggml_qwen35_head_dim, ggml_get_op_params_f32(op, ggml_qwen35_post1_slot_eps));
    CUDA_CHECK(cudaGetLastError());
}

//
// mvf
//

// the block size of mul_mat_vec_f for the row lengths that this op takes
constexpr int q35moe_mvf_block_size = 256;

struct q35moe_mvf_weights {
    const float * w[ggml_q35moe_mvf_max];
    int           row_begin[ggml_q35moe_mvf_max]; // first row of matrix j in the result, INT32_MAX for an unused slot
};

// one block per row of one of the matrices, the product follows mul_mat_vec_f<float, float, 1, 256> without fusion
static __global__ void q35moe_mvf(const q35moe_mvf_weights weights, const float * y_ptr, float * dst_ptr, const int ncols2, const int stride_row) {
    constexpr int block_size = q35moe_mvf_block_size;
    constexpr int warp_size  = WARP_SIZE;
    const float * GGML_CUDA_RESTRICT y   = y_ptr;
    float       * GGML_CUDA_RESTRICT dst = dst_ptr;
    const int tid = threadIdx.x;

    int j = 0;
#pragma unroll
    for (int i = 1; i < ggml_q35moe_mvf_max; i++) {
        j += (int) blockIdx.x >= weights.row_begin[i];
    }
    const int row = blockIdx.x - weights.row_begin[j];
    const float * GGML_CUDA_RESTRICT x = weights.w[j] + (int64_t) row*stride_row;

    __shared__ float buf_iw[warp_size];
    if (tid < warp_size) {
        buf_iw[tid] = 0.0f;
    }
    __syncthreads();

    const float2 * y2 = (const float2 *) y;
    const float2 * x2 = (const float2 *) x;

    float sumf = 0.0f;
    for (int col2 = tid; col2 < ncols2; col2 += block_size) {
        const float2 tmpx = x2[col2];
        const float2 tmpy = y2[col2];
        ggml_cuda_mad(sumf, tmpx.x, tmpy.x);
        ggml_cuda_mad(sumf, tmpx.y, tmpy.y);
    }

    sumf = warp_reduce_sum<warp_size>(sumf);
    buf_iw[tid/warp_size] = sumf;
    __syncthreads();
    if (tid >= warp_size) {
        return;
    }
    sumf = buf_iw[tid];
    sumf = warp_reduce_sum<warp_size>(sumf);

    if (tid == 0) {
        dst[blockIdx.x] = sumf;
    }
}

// qwen35moe.ban: one block per stacked row, ncols columns; the product follows mul_mat_vec_f<float, float, ncols, 256> without fusion:
// the same column loop, the reduction of each column through warp_reduce_sum, the shared buffer and warp_reduce_sum, and the write by thread j
template <int ncols>
static __global__ void q35moe_mvfn(const q35moe_mvf_weights weights, const float * y_ptr, float * dst_ptr, const int ncols2, const int stride_row,
        const int stride_col_y2) {
    constexpr int block_size = q35moe_mvf_block_size;
    constexpr int warp_size  = WARP_SIZE;
    const float * GGML_CUDA_RESTRICT y   = y_ptr;
    float       * GGML_CUDA_RESTRICT dst = dst_ptr;
    const int tid = threadIdx.x;

    int j = 0;
#pragma unroll
    for (int i = 1; i < ggml_q35moe_mvf_max; i++) {
        j += (int) blockIdx.x >= weights.row_begin[i];
    }
    const int row = blockIdx.x - weights.row_begin[j];
    const float * GGML_CUDA_RESTRICT x = weights.w[j] + (int64_t) row*stride_row;
    // the [rows of matrix j, ncols] block of matrix j
    int rows_j = 0;
    int base   = 0;
#pragma unroll
    for (int i = 0; i < ggml_q35moe_mvf_max; i++) {
        const int b = weights.row_begin[i];
        const int e = i + 1 < ggml_q35moe_mvf_max && weights.row_begin[i + 1] != INT32_MAX ? weights.row_begin[i + 1] : (int) gridDim.x;
        if (i == j) {
            rows_j = e - b;
            base   = b*ncols;
        }
    }
    dst += base;

    __shared__ float buf_iw[warp_size];
    if (tid < warp_size) {
        buf_iw[tid] = 0.0f;
    }
    __syncthreads();

    float sumf[ncols] = {0.0f};

    const float2 * y2 = (const float2 *) y;
    const float2 * x2 = (const float2 *) x;
    for (int col2 = tid; col2 < ncols2; col2 += block_size) {
        const float2 tmpx = x2[col2];
#pragma unroll
        for (int c = 0; c < ncols; ++c) {
            const float2 tmpy = y2[c*stride_col_y2 + col2];
            ggml_cuda_mad(sumf[c], tmpx.x, tmpy.x);
            ggml_cuda_mad(sumf[c], tmpx.y, tmpy.y);
        }
    }

#pragma unroll
    for (int c = 0; c < ncols; ++c) {
        sumf[c] = warp_reduce_sum<warp_size>(sumf[c]);
        buf_iw[tid/warp_size] = sumf[c];
        __syncthreads();
        if (tid < warp_size) {
            sumf[c] = buf_iw[tid];
            sumf[c] = warp_reduce_sum<warp_size>(sumf[c]);
        }
        __syncthreads();
    }

    if (tid >= ncols) {
        return;
    }
    dst[tid*rows_j + row] = sumf[tid];
}

// qwen35moe.ban_dpp: q35moe_mvfn with the same sums in the same order, two changes: the warp sums go through v_permlanex16 and DPP moves instead of
// ds_bpermute, and the warp sums of all columns go through shared memory together (one barrier instead of two per column; buf_iw has one row of
// warp_size values per column, zero beyond the warps of the block, as the one row of q35moe_mvfn)
template <int ncols>
static __global__ void q35moe_mvfnx(const q35moe_mvf_weights weights, const float * y_ptr, float * dst_ptr, const int ncols2, const int stride_row,
        const int stride_col_y2) {
    constexpr int block_size = q35moe_mvf_block_size;
    constexpr int warp_size  = WARP_SIZE;
    const float * GGML_CUDA_RESTRICT y   = y_ptr;
    float       * GGML_CUDA_RESTRICT dst = dst_ptr;
    const int tid = threadIdx.x;

    int j = 0;
#pragma unroll
    for (int i = 1; i < ggml_q35moe_mvf_max; i++) {
        j += (int) blockIdx.x >= weights.row_begin[i];
    }
    const int row = blockIdx.x - weights.row_begin[j];
    const float * GGML_CUDA_RESTRICT x = weights.w[j] + (int64_t) row*stride_row;
    // the [rows of matrix j, ncols] block of matrix j
    int rows_j = 0;
    int base   = 0;
#pragma unroll
    for (int i = 0; i < ggml_q35moe_mvf_max; i++) {
        const int b = weights.row_begin[i];
        const int e = i + 1 < ggml_q35moe_mvf_max && weights.row_begin[i + 1] != INT32_MAX ? weights.row_begin[i + 1] : (int) gridDim.x;
        if (i == j) {
            rows_j = e - b;
            base   = b*ncols;
        }
    }
    dst += base;

    __shared__ float buf_iw[ncols][warp_size];
    for (int i = tid; i < ncols*warp_size; i += block_size) {
        buf_iw[i / warp_size][i % warp_size] = 0.0f;
    }
    __syncthreads();

    float sumf[ncols] = {0.0f};

    const float2 * y2 = (const float2 *) y;
    const float2 * x2 = (const float2 *) x;
    for (int col2 = tid; col2 < ncols2; col2 += block_size) {
        const float2 tmpx = x2[col2];
#pragma unroll
        for (int c = 0; c < ncols; ++c) {
            const float2 tmpy = y2[c*stride_col_y2 + col2];
            ggml_cuda_mad(sumf[c], tmpx.x, tmpy.x);
            ggml_cuda_mad(sumf[c], tmpx.y, tmpy.y);
        }
    }

#pragma unroll
    for (int c = 0; c < ncols; ++c) {
        buf_iw[c][tid/warp_size] = q35moe_dec_reduce<warp_size, true>(sumf[c]);
    }
    __syncthreads();
    if (tid >= warp_size) {
        return;
    }
#pragma unroll
    for (int c = 0; c < ncols; ++c) {
        sumf[c] = q35moe_dec_reduce<warp_size, true>(buf_iw[c][tid]);
    }

    if (tid >= ncols) {
        return;
    }
    // every lane of warp 0 has the sums of all columns: thread c writes column c
    float v = sumf[0];
#pragma unroll
    for (int c = 1; c < ncols; ++c) {
        v = tid == c ? sumf[c] : v;
    }
    dst[tid*rows_j + row] = v;
}

// loop turns of a thread of mul_mat_vec_f with this block size
static int64_t q35moe_mvf_niter(int64_t ncols, int block_size) {
    return (ncols + 2*block_size - 1) / (2*block_size);
}

static bool q35moe_mvf_supported(int device, const ggml_tensor * op) {
    if (!qwen35_decode_device(device) || !ggml_q35moe_ba1_enabled() || !ggml_q35moe_is_mvf(op)) {
        return false;
    }
    // launch_mul_mat_vec_f_cuda takes the biggest block only when the next smaller one needs more loop turns
    const int64_t ncols = op->src[0]->ne[0];
    if (q35moe_mvf_niter(ncols, q35moe_mvf_block_size) >= q35moe_mvf_niter(ncols, q35moe_mvf_block_size - WARP_SIZE)) {
        return false;
    }
    const auto & info = ggml_cuda_info().devices[device];
    for (int j = 1; j < GGML_MAX_SRC && op->src[j]; ++j) {
        // only the products that ggml_cuda_mul_mat gives to ggml_cuda_mul_mat_vec_f, with the weight in memory of this device
        if (!qwen35_weight_on_device(device, op->src[j]) || !ggml_cuda_should_use_mmvf(op->src[j], info.cc, info.warp_size, 1)) {
            return false;
        }
    }
    return true;
}

static bool q35moe_mvfn_supported(int device, const ggml_tensor * op) {
    if (!qwen35_decode_device(device) || !ggml_q35moe_ban_enabled() || !ggml_q35moe_is_mvfn(op)) {
        return false;
    }
    // launch_mul_mat_vec_f_cuda takes the biggest block only when the next smaller one needs more loop turns
    const int64_t ncols = op->src[0]->ne[0];
    if (q35moe_mvf_niter(ncols, q35moe_mvf_block_size) >= q35moe_mvf_niter(ncols, q35moe_mvf_block_size - WARP_SIZE)) {
        return false;
    }
    const auto & info = ggml_cuda_info().devices[device];
    for (int j = 1; j < GGML_MAX_SRC && op->src[j]; ++j) {
        // only the products that ggml_cuda_mul_mat gives to ggml_cuda_mul_mat_vec_f, with the weight in memory of this device
        if (!qwen35_weight_on_device(device, op->src[j]) || !ggml_cuda_should_use_mmvf(op->src[j], info.cc, info.warp_size, op->src[0]->ne[1])) {
            return false;
        }
    }
    return true;
}

template <bool X>
static void q35moe_mvfn_launch_x(ggml_backend_cuda_context & ctx, const q35moe_mvf_weights & weights, const ggml_tensor * x, float * dst,
        const int n_rows, const int ncols2, const int stride_col_y2) {
    const float * y = static_cast<const float *>(x->data);
    decltype(&q35moe_mvfn<2>) kernel = nullptr;
    static_assert(ggml_q35moe_few_max == 8, "one kernel per column count");
    switch (x->ne[1]) {
        case 2: kernel = X ? q35moe_mvfnx<2> : q35moe_mvfn<2>; break;
        case 3: kernel = X ? q35moe_mvfnx<3> : q35moe_mvfn<3>; break;
        case 4: kernel = X ? q35moe_mvfnx<4> : q35moe_mvfn<4>; break;
        case 5: kernel = X ? q35moe_mvfnx<5> : q35moe_mvfn<5>; break;
        case 6: kernel = X ? q35moe_mvfnx<6> : q35moe_mvfn<6>; break;
        case 7: kernel = X ? q35moe_mvfnx<7> : q35moe_mvfn<7>; break;
        case 8: kernel = X ? q35moe_mvfnx<8> : q35moe_mvfn<8>; break;
        default: GGML_ABORT("fatal error");
    }
    kernel<<<n_rows, q35moe_mvf_block_size, 0, ctx.stream()>>>(weights, y, dst, ncols2, (int) x->ne[0], stride_col_y2);
}

static void q35moe_mvfn_launch(ggml_backend_cuda_context & ctx, ggml_tensor * op) {
    const ggml_tensor * x = op->src[0];
    q35moe_mvf_weights weights;
    int n_rows = 0;
    for (int j = 0; j < ggml_q35moe_mvf_max; ++j) {
        const ggml_tensor * w = op->src[j + 1];
        weights.w[j]         = w ? static_cast<const float *>(w->data) : nullptr;
        weights.row_begin[j] = w ? n_rows : INT32_MAX;
        n_rows += w ? (int) w->ne[1] : 0;
    }
    if (ggml_kperf_trace(GGML_KPERF_QWEN35MOE_BAN)) {
        GGML_LOG_INFO("Q35MOE_BAN_HIT rows=%d tokens=%lld\n", n_rows, (long long) x->ne[1]);
    }
    q35moe_gdn8_trace("ban", x->ne[1]);
    const int ncols2 = (int) (x->ne[0]/2);
    const int stride_col_y2 = (int) (x->nb[1]/sizeof(float2));
    float * dst = static_cast<float *>(op->data);
    if (ggml_kperf_on(GGML_KPERF_QWEN35MOE_BAN_DPP)) {
        if (ggml_kperf_trace(GGML_KPERF_QWEN35MOE_BAN_DPP)) {
            GGML_LOG_INFO("Q35MOE_BAN_DPP_HIT rows=%d tokens=%lld\n", n_rows, (long long) x->ne[1]);
        }
        q35moe_mvfn_launch_x<true>(ctx, weights, x, dst, n_rows, ncols2, stride_col_y2);
    } else {
        q35moe_mvfn_launch_x<false>(ctx, weights, x, dst, n_rows, ncols2, stride_col_y2);
    }
    CUDA_CHECK(cudaGetLastError());
}

static void q35moe_mvf_launch(ggml_backend_cuda_context & ctx, ggml_tensor * op) {
    const ggml_tensor * x = op->src[0];
    q35moe_mvf_weights weights;
    int n_rows = 0;
    for (int j = 0; j < ggml_q35moe_mvf_max; ++j) {
        const ggml_tensor * w = op->src[j + 1];
        weights.w[j]         = w ? static_cast<const float *>(w->data) : nullptr;
        weights.row_begin[j] = w ? n_rows : INT32_MAX;
        n_rows += w ? (int) w->ne[1] : 0;
    }
    q35moe_mvf<<<n_rows, q35moe_mvf_block_size, 0, ctx.stream()>>>(
        weights, static_cast<const float *>(x->data), static_cast<float *>(op->data), (int) (x->ne[0]/2), (int) x->ne[0]);
    CUDA_CHECK(cudaGetLastError());
}
