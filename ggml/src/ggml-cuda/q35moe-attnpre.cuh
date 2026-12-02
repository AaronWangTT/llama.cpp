#pragma once

// Include from ggml-cuda.cu after q35moe-lfuse.cuh.

// qwen35moe.attnpre: in a prompt ubatch the norm, the RoPE and the Hadamard product of 256 of the attention q (and of k) in one kernel.
// Nodes: RMS_NORM (marked by the graph code), MUL by the norm weight, ROPE (multi), views, MUL_MAT with the Hadamard hint; each intermediate
// node has one reader, the next node of the chain. One warp per row of 256 values runs the statements of the stock kernels in their order:
//   norm  rms_norm_f32<float, 128, 1, true, true> (do_vec): virtual thread t of the 128-thread block holds the 4 values 4t..4t+3, t < 64;
//         lane l takes t = l and t = l + 32 (warps 0 and 1 of the block), the second sum of block_reduce gets 0 from warps 2 and 3
//   rope  rope_multi<true, false>: pair (j, j + n_dims/2), j < n_dims/2, with theta of i0 = 2j
//   fwht  fwht_cuda<256>: value i*32 + lane of the row in register i, the same butterflies
// The rows go through shared memory between the parts (values in F32, as in the tensors of the stock nodes).

constexpr int q35moe_attnpre_n     = 256; // row size: head size of qwen35moe and size of its Hadamard product
constexpr int q35moe_attnpre_warps = 4;

struct q35moe_attnpre_rope {
    int   n_dims;
    float freq_scale;
    float ext_factor;
    float attn_factor;
    float corr_dims[2];
    float theta_scale;
    int   sections[4];
    bool  is_imrope;
};

// rope_yarn_ramp, rope_yarn<true> and rope_mrope_pos_idx of rope.cu
static __device__ float q35moe_attnpre_yarn_ramp(const float low, const float high, const int i0) {
    const float y = (i0 / 2 - low) / max(0.001f, high - low);
    return 1.0f - min(1.0f, max(0.0f, y));
}

static __device__ void q35moe_attnpre_yarn(
        const float theta_extrap, const float freq_scale, const float corr_dims0, const float corr_dims1, const int64_t i0, const float ext_factor,
        float mscale, float & cos_theta, float & sin_theta) {
    float theta_interp = freq_scale * theta_extrap;
    float theta = theta_interp;
    if (ext_factor != 0.0f) {
        float ramp_mix = q35moe_attnpre_yarn_ramp(corr_dims0, corr_dims1, i0) * ext_factor;
        theta = theta_interp * (1 - ramp_mix) + theta_extrap * ramp_mix;

        mscale *= 1.0f + 0.1f * logf(1.0f / freq_scale);
    }
    cos_theta = cosf(theta) * mscale;
    sin_theta = sinf(theta) * mscale;
}

static __device__ __forceinline__ int q35moe_attnpre_pos_idx(const int iw, const int channel, const int nchannels, const int * sections, const bool is_imrope) {
    const int sect_dims = sections[0] + sections[1] + sections[2] + sections[3];
    const int sec_w     = sections[1] + sections[0];
    const int sector    = (iw / 2) % sect_dims;

    if (is_imrope) {
        if (sector % 3 == 1 && sector < 3 * sections[1]) {
            return channel + nchannels * 1;
        } else if (sector % 3 == 2 && sector < 3 * sections[2]) {
            return channel + nchannels * 2;
        } else if (sector % 3 == 0 && sector < 3 * sections[0]) {
            return channel;
        } else {
            return channel + nchannels * 3;
        }
    } else {
        if (sector < sections[0]) {
            return channel;
        } else if (sector < sec_w) {
            return channel + nchannels * 1;
        } else if (sector < sec_w + sections[2]) {
            return channel + nchannels * 2;
        } else {
            return channel + nchannels * 3;
        }
    }
}

// x: row (head h, token t) at x + t*s_tok + h*s_head (16-byte aligned); dst: row t*n_head + h of the Hadamard product
__launch_bounds__(WARP_SIZE * q35moe_attnpre_warps, 1)
static __global__ void q35moe_attnpre(const float * x, const float * w, const int32_t * pos, float * dst, const int n_head, const int n_tokens,
        const int64_t s_head, const int64_t s_tok, const int ncols, const float eps, const q35moe_attnpre_rope rp, const float scale_h) {
    constexpr int N = q35moe_attnpre_n;
    __shared__ float row_s[q35moe_attnpre_warps][N];

    const int lane = threadIdx.x;
    // a warp past the last row repeats the last one and does not store it (all warps reach the barriers)
    const int  n_rows = n_head * n_tokens;
    const bool active = blockIdx.x * q35moe_attnpre_warps + threadIdx.y < n_rows;
    const int  row    = active ? blockIdx.x * q35moe_attnpre_warps + threadIdx.y : n_rows - 1;
    const int t = row / n_head;
    const int h = row - t * n_head;
    float * rs = row_s[threadIdx.y];

    // norm and weight
    const float4 * x4 = (const float4 *) (x + t * s_tok + h * s_head);
    const float4   xa = x4[lane];
    const float4   xb = x4[lane + WARP_SIZE];
    float ta = 0.0f;
    ta += xa.x*xa.x + xa.y*xa.y + xa.z*xa.z + xa.w*xa.w;
    float tb = 0.0f;
    tb += xb.x*xb.x + xb.y*xb.y + xb.z*xb.z + xb.w*xb.w;
    ta = warp_reduce_sum(ta);
    tb = warp_reduce_sum(tb);
    float tmp = lane == 0 ? ta : (lane == 1 ? tb : 0.0f);
    tmp = warp_reduce_sum(tmp);
    const float scale = rsqrtf(tmp / ncols + eps);

    const float4 * w4 = (const float4 *) w;
    {
        float4 r = make_float4(scale*xa.x, scale*xa.y, scale*xa.z, scale*xa.w);
        const float4 m = w4[lane];
        r.x *= m.x;
        r.y *= m.y;
        r.z *= m.z;
        r.w *= m.w;
        *(float4 *) &rs[4*lane] = r;
    }
    {
        float4 r = make_float4(scale*xb.x, scale*xb.y, scale*xb.z, scale*xb.w);
        const float4 m = w4[lane + WARP_SIZE];
        r.x *= m.x;
        r.y *= m.y;
        r.z *= m.z;
        r.w *= m.w;
        *(float4 *) &rs[4*(lane + WARP_SIZE)] = r;
    }
    __syncthreads();

    // rope: pair j = i0/2 of the rotated dims (n_offs 0); the other values stay
    for (int j = lane; j < rp.n_dims / 2; j += WARP_SIZE) {
        const int iw = 2 * j;
        const float theta_base = pos[q35moe_attnpre_pos_idx(iw, t, n_tokens, rp.sections, rp.is_imrope)] * powf(rp.theta_scale, iw / 2.0f);

        float cos_theta;
        float sin_theta;
        q35moe_attnpre_yarn(theta_base, rp.freq_scale, rp.corr_dims[0], rp.corr_dims[1], iw, rp.ext_factor, rp.attn_factor, cos_theta, sin_theta);

        const float x0 = rs[j];
        const float x1 = rs[j + rp.n_dims/2];

        rs[j]               = x0*cos_theta - x1*sin_theta;
        rs[j + rp.n_dims/2] = x0*sin_theta + x1*cos_theta;
    }
    __syncthreads();

    // Hadamard product of 256
    constexpr int el_w = N / WARP_SIZE;
    float reg[el_w];
#pragma unroll
    for (int i = 0; i < el_w; ++i) {
        reg[i] = rs[i * WARP_SIZE + lane] * scale_h;
    }

#pragma unroll
    for (int hh = 1; hh < WARP_SIZE; hh *= 2) {
#pragma unroll
        for (int j = 0; j < el_w; j++) {
            const float val  = reg[j];
            const float val2 = ggml_cuda_shfl_xor(val, hh, WARP_SIZE);

            reg[j] = (lane & hh) == 0 ? val + val2 : val2 - val;
        }
    }

#pragma unroll
    for (int hh = WARP_SIZE; hh < N; hh *= 2) {
        const int step = hh / WARP_SIZE;
#pragma unroll
        for (int j = 0; j < el_w; j += 2 * step) {
#pragma unroll
            for (int k = 0; k < step; k++) {
                const float a = reg[j + k];
                const float b = reg[j + k + step];

                reg[j + k]        = a + b;
                reg[j + k + step] = a - b;
            }
        }
    }

    if (active) {
        float * d = dst + (int64_t) row * N;
#pragma unroll
        for (int i = 0; i < el_w; ++i) {
            d[i * WARP_SIZE + lane] = reg[i];
        }
    }
}

// RMS_NORM (marked) at node i, MUL, ROPE, views, MUL_MAT (Hadamard of 256); returns the nodes to skip, 0 if not taken
static int q35moe_attnpre_try(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, const int i) {
    constexpr int N = q35moe_attnpre_n;
    const ggml_tensor * norm = cgraph->nodes[i];
    if (norm->op != GGML_OP_RMS_NORM || ggml_q35moe_fuse_entry(norm) != GGML_KPERF_QWEN35MOE_ATTNPRE || !ggml_kperf_on(GGML_KPERF_QWEN35MOE_ATTNPRE) ||
            !q35moe_lf_device(ctx) || i + 3 >= cgraph->n_nodes) {
        return 0;
    }
    const ggml_tensor * x    = norm->src[0];
    const ggml_tensor * mul  = cgraph->nodes[i + 1];
    const ggml_tensor * rope = cgraph->nodes[i + 2];
    // the norm takes the vec path with 128 threads: rows of 256 F32 values, 16-byte aligned rows, weight and output
    if (x->type != GGML_TYPE_F32 || norm->type != GGML_TYPE_F32 || x->ne[0] != N || x->nb[0] != sizeof(float) || x->ne[3] != 1 ||
            !ggml_cuda_is_aligned(x, 16) || !ggml_is_contiguous(norm)) {
        return 0;
    }
    if (mul->op != GGML_OP_MUL || mul->src[0] != norm || mul->type != GGML_TYPE_F32 || !ggml_are_same_shape(mul, norm) || !ggml_is_contiguous(mul) ||
            (uintptr_t) mul->data % 16 != 0) {
        return 0;
    }
    const ggml_tensor * w = mul->src[1];
    if (w->type != GGML_TYPE_F32 || w->ne[0] != N || ggml_nelements(w) != N || !ggml_is_contiguous(w) || (uintptr_t) w->data % 16 != 0) {
        return 0;
    }
    if (rope->op != GGML_OP_ROPE || rope->src[0] != mul || rope->src[2] != nullptr || rope->type != GGML_TYPE_F32 || !ggml_are_same_shape(rope, mul) ||
            !ggml_is_contiguous(rope) || rope->src[1]->type != GGML_TYPE_I32 || rope->src[1]->ne[0] != 4 * x->ne[2]) {
        return 0;
    }
    const int n_dims = ggml_get_op_params_i32(rope, 1);
    const int mode   = ggml_get_op_params_i32(rope, 2);
    const int n_offs = ggml_get_op_params_i32(rope, 15);
    // stock takes rope_neox first when the NEOX bit is set; the lossy hip.rope_fuse_mrope keeps its own fused norm and rope
    if (!(mode & GGML_ROPE_TYPE_MROPE) || (mode & GGML_ROPE_TYPE_NEOX) || mode == GGML_ROPE_TYPE_VISION || n_offs != 0 || n_dims <= 0 || n_dims % 2 != 0 || n_dims > N ||
            ggml_kperf_on(GGML_KPERF_HIP_ROPE_FUSE_MROPE)) {
        return 0;
    }
    int sections[4];
    memcpy(sections, (const int32_t *) rope->op_params + 11, sizeof(int)*4);
    if ((sections[0] <= 0 && sections[1] <= 0 && sections[2] <= 0) || sections[0] + sections[1] + sections[2] + sections[3] <= 0) {
        return 0;
    }
    // the views after the rope, then the product
    int k = i + 3;
    while (k < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[k])) {
        ++k;
    }
    if (k >= cgraph->n_nodes) {
        return 0;
    }
    const ggml_tensor * mm = cgraph->nodes[k];
    if (mm->op != GGML_OP_MUL_MAT || !ggml_cuda_op_mul_mat_use_fwht(mm) || mm->ne[0] != N || mm->src[1]->type != GGML_TYPE_F32 ||
            mm->src[1]->data != rope->data || ggml_nelements(mm) != ggml_nelements(rope)) {
        return 0;
    }
    // the readers: each node of the chain only by the next one, the rope only by its views up to the product
    if (q35moe_lf_only_reader(cgraph, i + 1, norm) != mul || q35moe_lf_only_reader(cgraph, i + 2, mul) != rope) {
        return 0;
    }
    const ggml_tensor * t = rope;
    while (t != mm->src[1]) {
        const ggml_tensor * rd = q35moe_lf_only_reader(cgraph, i + 3, t);
        if (rd == nullptr || rd->view_src != rope) {
            return 0;
        }
        t = rd;
    }
    if (q35moe_lf_only_reader(cgraph, i + 3, mm->src[1]) != mm || !q35moe_disjoint(mm, x, false)) {
        return 0;
    }

    float eps;
    memcpy(&eps, norm->op_params, sizeof(float));
    q35moe_attnpre_rope rp;
    float freq_base, beta_fast, beta_slow;
    const int n_ctx_orig = ggml_get_op_params_i32(rope, 4);
    memcpy(&freq_base,      (const int32_t *) rope->op_params +  5, sizeof(float));
    memcpy(&rp.freq_scale,  (const int32_t *) rope->op_params +  6, sizeof(float));
    memcpy(&rp.ext_factor,  (const int32_t *) rope->op_params +  7, sizeof(float));
    memcpy(&rp.attn_factor, (const int32_t *) rope->op_params +  8, sizeof(float));
    memcpy(&beta_fast,      (const int32_t *) rope->op_params +  9, sizeof(float));
    memcpy(&beta_slow,      (const int32_t *) rope->op_params + 10, sizeof(float));
    memcpy(rp.sections,     sections,                                  sizeof(int)*4);
    rp.n_dims      = n_dims;
    rp.is_imrope   = mode == GGML_ROPE_TYPE_IMROPE;
    rp.theta_scale = powf(freq_base, -2.0f / n_dims);
    ggml_rope_yarn_corr_dims(n_dims, n_ctx_orig, freq_base, beta_fast, beta_slow, ggml_rope_get_truncate(rope), rp.corr_dims);

    const int n_head   = (int) x->ne[1];
    const int n_tokens = (int) x->ne[2];
    if (ggml_kperf_trace(GGML_KPERF_QWEN35MOE_ATTNPRE)) {
        GGML_LOG_INFO("Q35MOE_ATTNPRE_HIT %s heads=%d tokens=%d n_dims=%d\n", mm->name, n_head, n_tokens, n_dims);
    }
    const int64_t n_rows = (int64_t) n_head * n_tokens;
    const dim3 grid((n_rows + q35moe_attnpre_warps - 1) / q35moe_attnpre_warps, 1, 1);
    const dim3 block(WARP_SIZE, q35moe_attnpre_warps, 1);
    const float scale_h = 1 / sqrtf(N);
    q35moe_attnpre<<<grid, block, 0, ctx.stream()>>>((const float *) x->data, (const float *) w->data, (const int32_t *) rope->src[1]->data,
        (float *) mm->data, n_head, n_tokens, x->nb[1] / sizeof(float), x->nb[2] / sizeof(float), N, eps, rp, scale_h);
    CUDA_CHECK(cudaGetLastError());
    return k - i;
}
