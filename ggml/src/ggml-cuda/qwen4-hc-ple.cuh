#pragma once

// Include from ggml-cuda.cu after q35moe-pfq8.cuh and q35moe-lfuse.cuh.
// Native gfx1103 optimizations for qwen4exp:
//   1. qwen4.hc_fuse:
//      - qwen4_hc_post_try: fuses SIGMOID(inject) -> SCALE(s) -> DSV4_HC_POST(no comb)
//        (+ optional grouped RMS_NORM -> MUL(w_norm) + Q8_1 copy for w_down_inject via pfq8/decq8).
//      - qwen4_hc_pre_try: float4 vectorized DSV4_HC_PRE(gated) + optional Q8_1 copies
//        (pfq8 for dense Q8_0 products, actq8 for routed MoE Q4_K/Q5_K products, decq8 for decode).
//   2. qwen4.ple_conv:
//      - direct dilated causal depthwise conv1d + SiLU replacing concat/im2col/mul_mat/permute/cont/silu.

#include "ggml-qwen4-qsa.h"
#include "q35moe-common.cuh"

static bool qwen4_hc_device(ggml_backend_cuda_context & ctx) {
    const auto & info = ggml_cuda_info().devices[ctx.device];
    return info.cc == GGML_CUDA_CC_OFFSET_AMD + 0x1103 && info.warp_size == WARP_SIZE &&
        ctx.curr_stream_no == 0 && ctx.stream_context().concurrent_events.empty();
}

//
// 1. qwen4.hc_fuse: HC post (+ grouped RMSNorm + MUL + Q8_1)
//

// Vectorized float4 fused SIGMOID(inject) -> SCALE(scale_out) -> DSV4_HC_POST (no comb).
// Grid: ((n_embd4 + 255) / 256, hc, n_tokens), Block: 256.
__launch_bounds__(256, 2)
static __global__ void qwen4_hc_post_only_f32(
        const float * __restrict__ x,
        const float * __restrict__ residual,
        const float * __restrict__ inject,
        float * __restrict__ dst,
        const int64_t n_embd4,
        const int64_t hc,
        const int64_t sp0,
        const int64_t sp1,
        const float   scale_out) {
    const int64_t col4 = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (col4 >= n_embd4) {
        return;
    }
    const int64_t ih = blockIdx.y;
    const int64_t it = blockIdx.z;

    const float v = inject[ih * sp0 + it * sp1];
    const float p = (1.0f / (1.0f + expf(-v))) * scale_out;

    const float4 xv = ((const float4 *) x)[it * n_embd4 + col4];
    const float4 rv = ((const float4 *) residual)[(it * hc + ih) * n_embd4 + col4];
    float4 out;
    out.x = xv.x * p + rv.x;
    out.y = xv.y * p + rv.y;
    out.z = xv.z * p + rv.z;
    out.w = xv.w * p + rv.w;
    ((float4 *) dst)[(it * hc + ih) * n_embd4 + col4] = out;
}

// Fused SIGMOID(inject) -> SCALE(scale_out) -> DSV4_HC_POST (no comb) -> grouped RMS_NORM -> MUL(w_norm)
// + optional Q8_1 copy of xn reshaped as [hc * n_embd, n_tokens] (pfq8 D4 for prefill or decq8 for decode).
// Matches rms_norm_f32<float, 512, 1, true, true> bit-for-bit for n_embd == 2048.
// Grid: (hc, n_tokens, 1), Block: 512.
template <bool pfq8, bool decq8>
__launch_bounds__(512, 1)
static __global__ void qwen4_hc_post_norm_q8(
        const float * __restrict__ x,
        const float * __restrict__ residual,
        const float * __restrict__ inject,
        const float * __restrict__ w_norm,
        float * __restrict__ dst_post,
        float * __restrict__ dst_norm,
        block_q8_1_mmq * __restrict__ y_pf,
        block_q8_1 * __restrict__ y_dec,
        const int64_t n_embd,
        const int64_t hc,
        const int64_t n_tokens,
        const int64_t sp0,
        const int64_t sp1,
        const float   scale_out,
        const float   eps) {
    constexpr int block_size = 512;
    const int     tid        = threadIdx.x;
    const int64_t ih         = blockIdx.x;
    const int64_t it         = blockIdx.y;
    const int64_t n_embd4    = n_embd / 4;

    extern __shared__ float s_sum[];

    const float v = inject[ih * sp0 + it * sp1];
    const float p = (1.0f / (1.0f + expf(-v))) * scale_out;

    const float4 xv = ((const float4 *) x)[it * n_embd4 + tid];
    const float4 rv = ((const float4 *) residual)[(it * hc + ih) * n_embd4 + tid];
    float4 res_v;
    res_v.x = xv.x * p + rv.x;
    res_v.y = xv.y * p + rv.y;
    res_v.z = xv.z * p + rv.z;
    res_v.w = xv.w * p + rv.w;
    ((float4 *) dst_post)[(it * hc + ih) * n_embd4 + tid] = res_v;

    float tmp = res_v.x*res_v.x + res_v.y*res_v.y + res_v.z*res_v.z + res_v.w*res_v.w;
    tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);
    const float scale = rsqrtf(tmp / (float) n_embd + eps);

    const float4 m = ((const float4 *) w_norm)[ih * n_embd4 + tid];
    float4 r = make_float4(scale * res_v.x, scale * res_v.y, scale * res_v.z, scale * res_v.w);
    r.x *= m.x;
    r.y *= m.y;
    r.z *= m.z;
    r.w *= m.w;
    ((float4 *) dst_norm)[(it * hc + ih) * n_embd4 + tid] = r;

    if constexpr (pfq8) {
        const int64_t col = ih * n_embd + 4 * tid;
        q35moe_pfq8_store(r, y_pf, (col / QK8_1_MMQ) * n_tokens + it, (int) (col % QK8_1_MMQ));
    }
    if constexpr (decq8) {
        const int64_t col = ih * n_embd + 4 * tid;
        q35moe_decq8_store4(r, y_dec, (it * hc * n_embd + col) / QK8_1, (int) ((col % QK8_1) / 4));
    }
}

// Find the first dense Q8_0 MUL_MAT consuming out (or a contiguous reshape of out) for pfq8.
static const ggml_tensor * qwen4_hc_pfq8_consumer(
        const ggml_cgraph * cgraph, const int first, const ggml_tensor * out,
        const bool allow_readonly_mm, const int max_lookahead = 48) {
    const auto reads_out = [out](const ggml_tensor * t) {
        return t != nullptr && (t == out || t->view_src == out ||
                (t->data == out->data && ggml_is_contiguous(t) && ggml_nelements(t) == ggml_nelements(out)));
    };
    for (int k = first; k < cgraph->n_nodes && k < first + max_lookahead; ++k) {
        const ggml_tensor * node = cgraph->nodes[k];
        if (ggml_cuda_is_view_or_noop(node)) {
            continue;
        }
        if (node->op == GGML_OP_MUL_MAT && reads_out(node->src[1])) {
            const ggml_tensor * src0 = node->src[0];
            const ggml_tensor * src1 = node->src[1];
            const bool same = (src1 == out || (src1->op == GGML_OP_RESHAPE && src1->data == out->data &&
                ggml_is_contiguous(src1) && ggml_is_contiguous(out) && ggml_nelements(src1) == ggml_nelements(out)));
            if (same && src1->ne[2] == 1 && src1->ne[3] == 1 && src1->ne[0] % MATRIX_ROW_PADDING == 0 &&
                    src0->type == GGML_TYPE_Q8_0 && !src0->view_src && ggml_is_contiguous(src0) &&
                    src0->ne[0] == src1->ne[0] && src0->ne[2] == 1 && src0->ne[3] == 1) {
                return src1;
            }
            if (!allow_readonly_mm) {
                return nullptr;
            }
            // Read-only MUL_MAT (e.g. BF16 indexer q/k proj) does not overwrite out unless dst overlaps out.
            if (!q35moe_disjoint(node, out, false)) {
                return nullptr;
            }
            continue;
        }
        // Stop if any node might overwrite out's buffer.
        if (!q35moe_disjoint(node, out, false)) {
            return nullptr;
        }
        if (!allow_readonly_mm) {
            for (int j = 0; j < GGML_MAX_SRC; ++j) {
                if (reads_out(node->src[j])) {
                    return nullptr;
                }
            }
        }
    }
    return nullptr;
}

// Allocate actq8 DS4 buffer if a routed MoE Q4_K/Q5_K MUL_MAT_ID reads out before anything overwrites out.
static block_q8_1_mmq * qwen4_hc_actq8_keep(
        ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, const int first, const ggml_tensor * out) {
    if (!ggml_kperf_on(GGML_KPERF_QWEN4_HC_FUSE) || !ggml_kperf_on(GGML_KPERF_QWEN35MOE_EXPTAIL) ||
            ctx.qshare.captured || ctx.curr_stream_no != 0 || out->ne[0] % QK8_1_MMQ != 0) {
        return nullptr;
    }
    const ggml_tensor * prod = nullptr;
    for (int k = first; k < cgraph->n_nodes && k < first + 64 && prod == nullptr; ++k) {
        const ggml_tensor * node = cgraph->nodes[k];
        if (!ggml_cuda_is_view_or_noop(node) && !q35moe_disjoint(node, out, false)) {
            return nullptr;
        }
        if (node->op == GGML_OP_MUL_MAT_ID) {
            prod = node;
        }
    }
    if (prod == nullptr) {
        return nullptr;
    }
    const ggml_tensor * w    = prod->src[0];
    const ggml_tensor * src1 = prod->src[1];
    const ggml_tensor * ids  = prod->src[2];
    if ((w->type != GGML_TYPE_Q4_K && w->type != GGML_TYPE_Q5_K) || w->ne[0] != out->ne[0] || w->ne[2] != 256 ||
            ids->ne[0] != 8 || (src1 != out && src1->view_src != out) || src1->data != out->data ||
            src1->ne[0] != out->ne[0] || src1->ne[1] != 1 || src1->ne[2] != out->ne[1]) {
        return nullptr;
    }
    ggml_cuda_actq8 & aq = ctx.q35moe_actq8;
    const size_t nbytes = out->ne[1] * (out->ne[0] / QK8_1_MMQ) * sizeof(block_q8_1_mmq);
    aq.valid = false;
    if (aq.size < nbytes) {
        if (aq.ptr != nullptr) {
            CUDA_CHECK(cudaStreamSynchronize(ctx.stream()));
            CUDA_CHECK(cudaFree(aq.ptr));
            aq.ptr  = nullptr;
            aq.size = 0;
        }
        const size_t size_alloc = GGML_PAD(nbytes, 4096);
        CUDA_CHECK(cudaMalloc(&aq.ptr, size_alloc));
        aq.size = size_alloc;
    }
    aq.lo       = (const char *) out->data;
    aq.hi       = aq.lo + ggml_nbytes(out);
    aq.n_tokens = out->ne[1];
    aq.valid    = true;
    aq.producer = out;
    aq.n_made_graph++;
    if (ggml_kperf_trace(GGML_KPERF_QWEN4_HC_FUSE)) {
        GGML_LOG_INFO("QWEN4_HC_ACTQ8_HIT %s k=%lld tokens=%lld\n", out->name, (long long) out->ne[0], (long long) out->ne[1]);
    }
    return (block_q8_1_mmq *) aq.ptr;
}

// Match UNARY(SIGMOID, marked) -> SCALE(bias==0) -> DSV4_HC_POST(no comb) [+ optional RMS_NORM -> MUL].
// Returns nodes to skip (2 or 4), 0 if not taken.
static int qwen4_hc_post_try(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, const int i) {
    if (!ggml_kperf_on(GGML_KPERF_QWEN4_HC_FUSE) || !qwen4_hc_device(ctx) || i + 2 >= cgraph->n_nodes) {
        return 0;
    }
    const ggml_tensor * sig  = cgraph->nodes[i];
    const ggml_tensor * sc   = cgraph->nodes[i + 1];
    ggml_tensor *       post = cgraph->nodes[i + 2];
    if (sig->op != GGML_OP_UNARY || ggml_get_unary_op(sig) != GGML_UNARY_OP_SIGMOID ||
            ggml_q35moe_fuse_entry(sig) != GGML_KPERF_QWEN4_HC_FUSE) {
        return 0;
    }
    if (sc->op != GGML_OP_SCALE || sc->src[0] != sig || ggml_get_op_params_f32(sc, 1) != 0.0f) {
        return 0;
    }
    if (post->op != GGML_OP_DSV4_HC_POST || post->src[2] != sc || post->src[3] != nullptr) {
        return 0;
    }

    const ggml_tensor * x   = post->src[0];
    const ggml_tensor * res = post->src[1];
    const ggml_tensor * inj = sig->src[0];
    if (x->type != GGML_TYPE_F32 || res->type != GGML_TYPE_F32 || inj->type != GGML_TYPE_F32 || post->type != GGML_TYPE_F32) {
        return 0;
    }
    const int64_t n_embd = x->ne[0];
    const int64_t nt     = x->ne[1];
    const int64_t hc     = res->ne[1];
    if (n_embd % 4 != 0 || x->ne[2] != 1 || x->ne[3] != 1 ||
            res->ne[0] != n_embd || res->ne[2] != nt || res->ne[3] != 1 ||
            post->ne[0] != n_embd || post->ne[1] != hc || post->ne[2] != nt || post->ne[3] != 1 ||
            inj->ne[0] != hc || inj->ne[1] != nt || inj->ne[2] != 1 || inj->ne[3] != 1 ||
            inj->nb[0] != sizeof(float) || inj->nb[1] % sizeof(float) != 0) {
        return 0;
    }
    if (!ggml_is_contiguous(x) || !ggml_is_contiguous(res) || !ggml_is_contiguous(post) ||
            !q35moe_pfq8_aligned(x->data) || !q35moe_pfq8_aligned(res->data) || !q35moe_pfq8_aligned(post->data)) {
        return 0;
    }
    // post may share memory with res (elementwise in-place), never with x or inj
    if (!q35moe_disjoint(post, res, true) || !q35moe_disjoint(post, x, false) || !q35moe_disjoint(post, inj, false)) {
        return 0;
    }

    const float scale_out = ggml_get_op_params_f32(sc, 0);
    const int64_t sp0 = inj->nb[0] / sizeof(float);
    const int64_t sp1 = inj->nb[1] / sizeof(float);

    // Try 5-node fusion: SIGMOID, SCALE, DSV4_HC_POST, RMS_NORM, MUL (+ Q8_1) when n_embd == 2048
    if (n_embd == 2048 && i + 4 < cgraph->n_nodes) {
        const ggml_tensor * norm = cgraph->nodes[i + 3];
        ggml_tensor *       mul  = cgraph->nodes[i + 4];
        if (norm->op == GGML_OP_RMS_NORM && norm->src[0] == post &&
                mul->op == GGML_OP_MUL && (mul->src[0] == norm || mul->src[1] == norm)) {
            const ggml_tensor * w = mul->src[0] == norm ? mul->src[1] : mul->src[0];
            const bool shape_ok =
                norm->type == GGML_TYPE_F32 && mul->type == GGML_TYPE_F32 && w->type == GGML_TYPE_F32 &&
                ggml_are_same_shape(norm, post) && ggml_are_same_shape(mul, post) &&
                w->ne[0] == n_embd && w->ne[1] == hc && w->ne[2] == 1 && w->ne[3] == 1 &&
                ggml_is_contiguous(mul) && ggml_is_contiguous(w) &&
                q35moe_pfq8_aligned(mul->data) && q35moe_pfq8_aligned(w->data) &&
                q35moe_disjoint(mul, post, false) && q35moe_disjoint(mul, res, true) &&
                q35moe_disjoint(mul, x, false) && q35moe_disjoint(mul, inj, false) &&
                q35moe_disjoint(mul, w, false) && q35moe_disjoint(post, w, false);
            if (shape_ok) {
                const int idxs[5]    = { i, i + 1, i + 2, i + 3, i + 4 };
                const ggml_op ops[5] = { GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_DSV4_HC_POST, GGML_OP_RMS_NORM, GGML_OP_MUL };
                const int outs[2]    = { i + 2, i + 4 };
                if (ggml_can_fuse_subgraph_ext(cgraph, idxs, 5, ops, outs, 2)) {
                    float eps = 0.0f;
                    memcpy(&eps, norm->op_params, sizeof(float));

                    block_q8_1_mmq * y_pf  = nullptr;
                    block_q8_1 *     y_dec = nullptr;
                    if (nt >= q35moe_pfq8_min_tokens && ggml_kperf_on(GGML_KPERF_QWEN35MOE_PFQ8)) {
                        const ggml_tensor * src1 = qwen4_hc_pfq8_consumer(cgraph, i + 5, mul, false);
                        if (src1 != nullptr && src1->ne[0] == hc * n_embd && src1->ne[1] == nt) {
                            y_pf = q35moe_pfq8_keep(ctx, src1, mul);
                        }
                    } else if (nt >= 1 && nt <= q35moe_lf_max_rows && ggml_kperf_on(GGML_KPERF_QWEN35MOE_DECQ8)) {
                        const ggml_tensor * src1 = q35moe_decq8_consumer(cgraph, i + 5, mul);
                        if (src1 != nullptr && src1->ne[0] == hc * n_embd && ggml_nrows(src1) == nt) {
                            y_dec = q35moe_decq8_keep(ctx, mul, hc * n_embd, nt, mul);
                        }
                    }

                    if (ggml_kperf_trace(GGML_KPERF_QWEN4_HC_FUSE)) {
                        GGML_LOG_INFO("QWEN4_HC_POST_NORM_HIT %s hc=%lld tokens=%lld pfq8=%d decq8=%d\n",
                                mul->name, (long long) hc, (long long) nt, y_pf != nullptr, y_dec != nullptr);
                    }
                    const dim3 grid((unsigned) hc, (unsigned) nt, 1);
                    const size_t smem = 32 * sizeof(float);
                    if (y_pf != nullptr) {
                        qwen4_hc_post_norm_q8<true, false><<<grid, 512, smem, ctx.stream()>>>(
                            (const float *) x->data, (const float *) res->data, (const float *) inj->data, (const float *) w->data,
                            (float *) post->data, (float *) mul->data, y_pf, nullptr,
                            n_embd, hc, nt, sp0, sp1, scale_out, eps);
                    } else if (y_dec != nullptr) {
                        qwen4_hc_post_norm_q8<false, true><<<grid, 512, smem, ctx.stream()>>>(
                            (const float *) x->data, (const float *) res->data, (const float *) inj->data, (const float *) w->data,
                            (float *) post->data, (float *) mul->data, nullptr, y_dec,
                            n_embd, hc, nt, sp0, sp1, scale_out, eps);
                    } else {
                        qwen4_hc_post_norm_q8<false, false><<<grid, 512, smem, ctx.stream()>>>(
                            (const float *) x->data, (const float *) res->data, (const float *) inj->data, (const float *) w->data,
                            (float *) post->data, (float *) mul->data, nullptr, nullptr,
                            n_embd, hc, nt, sp0, sp1, scale_out, eps);
                    }
                    CUDA_CHECK(cudaGetLastError());
                    return 4;
                }
            }
        }
    }

    // Fallback 3-node vectorized fusion: SIGMOID, SCALE, DSV4_HC_POST
    const int idxs3[3]    = { i, i + 1, i + 2 };
    const ggml_op ops3[3] = { GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_DSV4_HC_POST };
    const int out3        = i + 2;
    if (!ggml_can_fuse_subgraph_ext(cgraph, idxs3, 3, ops3, &out3, 1)) {
        return 0;
    }
    if (ggml_kperf_trace(GGML_KPERF_QWEN4_HC_FUSE)) {
        GGML_LOG_INFO("QWEN4_HC_POST_ONLY_HIT %s hc=%lld tokens=%lld\n", post->name, (long long) hc, (long long) nt);
    }
    const int64_t n_embd4 = n_embd / 4;
    const dim3 grid((unsigned) ((n_embd4 + 255) / 256), (unsigned) hc, (unsigned) nt);
    qwen4_hc_post_only_f32<<<grid, 256, 0, ctx.stream()>>>(
        (const float *) x->data, (const float *) res->data, (const float *) inj->data, (float *) post->data,
        n_embd4, hc, sp0, sp1, scale_out);
    CUDA_CHECK(cudaGetLastError());
    return 2;
}

//
// 2. qwen4.hc_fuse: vectorized float4 DSV4_HC_PRE(gated) + pfq8/actq8/decq8 Q8_1 copies
//

// Grid: (n_tokens, 1, 1), Block: 256 (each warp of 32 threads handles 128 consecutive floats = 1 block_q8_1_mmq).
template <bool pfq8, bool actq8, bool decq8>
__launch_bounds__(256, 2)
static __global__ void qwen4_hc_pre_q8(
        const float * __restrict__ x,
        const float * __restrict__ gate,
        float * __restrict__ dst,
        block_q8_1_mmq * __restrict__ y_pf,
        block_q8_1_mmq * __restrict__ y_act,
        block_q8_1 * __restrict__ y_dec,
        const int64_t n_embd,
        const int64_t hc,
        const int64_t n_tokens,
        const float   scale) {
    const int64_t it      = blockIdx.x;
    const int64_t n_embd4 = n_embd / 4;
    const float4 * x4     = (const float4 *) x;
    const float4 * g4     = (const float4 *) gate;
    float4 *       dst4   = (float4 *) dst;

    for (int64_t col4 = threadIdx.x; col4 < n_embd4; col4 += blockDim.x) {
        float4 sum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int64_t ih = 0; ih < hc; ++ih) {
            const int64_t idx = (it * hc + ih) * n_embd4 + col4;
            const float4 xv = x4[idx];
            const float4 gv = g4[idx];
            sum.x += xv.x * (1.0f / (1.0f + expf(-gv.x)));
            sum.y += xv.y * (1.0f / (1.0f + expf(-gv.y)));
            sum.z += xv.z * (1.0f / (1.0f + expf(-gv.z)));
            sum.w += xv.w * (1.0f / (1.0f + expf(-gv.w)));
        }
        float4 out = make_float4(scale * sum.x, scale * sum.y, scale * sum.z, scale * sum.w);
        dst4[it * n_embd4 + col4] = out;

        const int64_t col = 4 * col4;
        if constexpr (actq8) {
            const int64_t ib  = (col / QK8_1_MMQ) * n_tokens + it;
            const int64_t ibs = it * (n_embd / QK8_1_MMQ) + (col / QK8_1_MMQ);
            q35moe_actq8_store(out, pfq8 ? y_pf : nullptr, ib, y_act, ibs, (int) (col % QK8_1_MMQ));
        } else if constexpr (pfq8) {
            const int64_t ib = (col / QK8_1_MMQ) * n_tokens + it;
            q35moe_pfq8_store(out, y_pf, ib, (int) (col % QK8_1_MMQ));
        }
        if constexpr (decq8) {
            q35moe_decq8_store4(out, y_dec, (it * n_embd + col) / QK8_1, (int) ((col % QK8_1) / 4));
        }
    }
}

// Intercept single-node GGML_OP_DSV4_HC_PRE (gated=true). Returns true if handled.
static bool qwen4_hc_pre_try(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, const int i) {
    ggml_tensor * dst = cgraph->nodes[i];
    if (dst->op != GGML_OP_DSV4_HC_PRE || !ggml_kperf_on(GGML_KPERF_QWEN4_HC_FUSE) || !qwen4_hc_device(ctx)) {
        return false;
    }
    const bool gated = ggml_get_op_params_i32(dst, 1) != 0;
    if (!gated) {
        return false;
    }
    const ggml_tensor * x    = dst->src[0];
    const ggml_tensor * gate = dst->src[1];
    if (x->type != GGML_TYPE_F32 || gate->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    const int64_t n_embd = x->ne[0];
    const int64_t hc     = x->ne[1];
    const int64_t nt     = x->ne[2];
    if (n_embd % MATRIX_ROW_PADDING != 0 || x->ne[3] != 1 ||
            !ggml_are_same_shape(x, gate) || dst->ne[0] != n_embd || dst->ne[1] != nt || dst->ne[2] != 1 || dst->ne[3] != 1 ||
            !ggml_is_contiguous(x) || !ggml_is_contiguous(gate) || !ggml_is_contiguous(dst) ||
            !q35moe_pfq8_aligned(x->data) || !q35moe_pfq8_aligned(gate->data) || !q35moe_pfq8_aligned(dst->data) ||
            !q35moe_disjoint(dst, x, false) || !q35moe_disjoint(dst, gate, false)) {
        return false;
    }

    const float scale = ggml_get_op_params_f32(dst, 0);
    block_q8_1_mmq * y_pf  = nullptr;
    block_q8_1_mmq * y_act = nullptr;
    block_q8_1 *     y_dec = nullptr;

    if (nt >= q35moe_pfq8_min_tokens) {
        if (ggml_kperf_on(GGML_KPERF_QWEN35MOE_PFQ8)) {
            const ggml_tensor * src1 = qwen4_hc_pfq8_consumer(cgraph, i + 1, dst, true);
            if (src1 == dst) {
                y_pf = q35moe_pfq8_keep(ctx, dst, dst);
            }
        }
        y_act = qwen4_hc_actq8_keep(ctx, cgraph, i + 1, dst);
    } else if (nt >= 1 && nt <= q35moe_lf_max_rows && ggml_kperf_on(GGML_KPERF_QWEN35MOE_DECQ8)) {
        if (q35moe_decq8_rows(cgraph, i + 1, dst)) {
            y_dec = q35moe_decq8_keep(ctx, dst, n_embd, nt, dst);
        }
    }

    if (ggml_kperf_trace(GGML_KPERF_QWEN4_HC_FUSE)) {
        GGML_LOG_INFO("QWEN4_HC_PRE_HIT %s hc=%lld tokens=%lld pfq8=%d actq8=%d decq8=%d\n",
                dst->name, (long long) hc, (long long) nt, y_pf != nullptr, y_act != nullptr, y_dec != nullptr);
    }

    const dim3 grid((unsigned) nt, 1, 1);
    if (y_act != nullptr) {
        if (y_pf != nullptr) {
            qwen4_hc_pre_q8<true, true, false><<<grid, 256, 0, ctx.stream()>>>(
                (const float *) x->data, (const float *) gate->data, (float *) dst->data, y_pf, y_act, nullptr, n_embd, hc, nt, scale);
        } else {
            qwen4_hc_pre_q8<false, true, false><<<grid, 256, 0, ctx.stream()>>>(
                (const float *) x->data, (const float *) gate->data, (float *) dst->data, nullptr, y_act, nullptr, n_embd, hc, nt, scale);
        }
    } else if (y_pf != nullptr) {
        qwen4_hc_pre_q8<true, false, false><<<grid, 256, 0, ctx.stream()>>>(
            (const float *) x->data, (const float *) gate->data, (float *) dst->data, y_pf, nullptr, nullptr, n_embd, hc, nt, scale);
    } else if (y_dec != nullptr) {
        qwen4_hc_pre_q8<false, false, true><<<grid, 256, 0, ctx.stream()>>>(
            (const float *) x->data, (const float *) gate->data, (float *) dst->data, nullptr, nullptr, y_dec, n_embd, hc, nt, scale);
    } else {
        qwen4_hc_pre_q8<false, false, false><<<grid, 256, 0, ctx.stream()>>>(
            (const float *) x->data, (const float *) gate->data, (float *) dst->data, nullptr, nullptr, nullptr, n_embd, hc, nt, scale);
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}

//
// 3. qwen4.ple_conv: direct dilated causal depthwise conv1d + SiLU
//

// Coalesced along channel dimension c:
//   Grid: ((n_ch + 127) / 128, n_tok, n_seq), Block: 128.
// Accumulates in F32 for all weight types (F32/F16/BF16) and all T, matching
// im2col + mul_mat(GGML_PREC_F32) + permute + silu and ggml_ssm_conv (avoiding
// RDNA3's CUBLAS_COMPUTE_16F v_wmma_f16_16x16x16_f16 low-precision path on F16 weights).
template <bool has_state, typename W_T>
__launch_bounds__(128, 2)
static __global__ void qwen4_ple_conv_f32(
        const float * __restrict__ x_or_padded,
        const float * __restrict__ state,
        const W_T * __restrict__ w,
        float * __restrict__ dst,
        const int64_t n_ch,
        const int64_t n_tok,
        const int     kern,
        const int     dil,
        const int     hist) {
    const int64_t c = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= n_ch) {
        return;
    }
    const int64_t t = blockIdx.y;
    const int64_t s = blockIdx.z;

    const W_T * wc = w + c * kern;
    auto load_v = [&](int k) -> float {
        const int64_t pos = t + (int64_t) k * dil;
        if constexpr (has_state) {
            if (pos < hist) {
                return state[(s * n_ch + c) * hist + pos];
            }
            return x_or_padded[(s * n_tok + (pos - hist)) * n_ch + c];
        } else {
            return x_or_padded[(s * n_ch + c) * (hist + n_tok) + pos];
        }
    };

    float sum = 0.0f;
    for (int k = 0; k < kern; ++k) {
        sum = fmaf(ggml_cuda_cast<float>(wc[k]), load_v(k), sum);
    }
    dst[(s * n_tok + t) * n_ch + c] = sum / (1.0f + expf(-sum));
}

static bool qwen4_ple_conv_supported(int device, const ggml_tensor * op) {
    const auto & info = ggml_cuda_info().devices[device];
    if (info.cc != GGML_CUDA_CC_OFFSET_AMD + 0x1103 || info.warp_size != WARP_SIZE ||
            !ggml_qwen4_ple_conv_enabled() || !ggml_qwen4_is_ple_conv(op)) {
        return false;
    }
    const ggml_tensor * w = op->src[2] ? op->src[2] : op->src[1];
    return qwen35_weight_on_device(device, w);
}

template <bool has_state>
static void qwen4_ple_conv_launch_t(
        cudaStream_t stream, const float * src0, const float * state, const ggml_tensor * w,
        float * dst, int64_t n_ch, int64_t n_tok, int64_t n_seq, int kern, int dil, int hist) {
    const dim3 grid((unsigned) ((n_ch + 127) / 128), (unsigned) n_tok, (unsigned) n_seq);
    if (w->type == GGML_TYPE_F16) {
        qwen4_ple_conv_f32<has_state, half><<<grid, 128, 0, stream>>>(
            src0, state, (const half *) w->data, dst, n_ch, n_tok, kern, dil, hist);
    } else if (w->type == GGML_TYPE_BF16) {
        qwen4_ple_conv_f32<has_state, nv_bfloat16><<<grid, 128, 0, stream>>>(
            src0, state, (const nv_bfloat16 *) w->data, dst, n_ch, n_tok, kern, dil, hist);
    } else {
        qwen4_ple_conv_f32<has_state, float><<<grid, 128, 0, stream>>>(
            src0, state, (const float *) w->data, dst, n_ch, n_tok, kern, dil, hist);
    }
}

static void qwen4_ple_conv_launch(ggml_backend_cuda_context & ctx, ggml_tensor * op) {
    const bool has_state = op->src[2] != nullptr;
    const ggml_tensor * src0  = op->src[0];
    const ggml_tensor * state = has_state ? op->src[1] : nullptr;
    const ggml_tensor * w     = has_state ? op->src[2] : op->src[1];
    const int           dil   = ggml_get_op_params_i32(op, ggml_qwen4_ple_conv_slot_dil);
    const int           kern  = (int) w->ne[0];
    const int           hist  = (kern - 1) * dil;
    const int64_t       n_ch  = op->ne[0];
    const int64_t       n_tok = op->ne[1];
    const int64_t       n_seq = op->ne[2];

    if (ggml_kperf_trace(GGML_KPERF_QWEN4_PLE_CONV)) {
        GGML_LOG_INFO("QWEN4_PLE_CONV_HIT has_state=%d wtype=%s ch=%lld tokens=%lld seqs=%lld kern=%d dil=%d\n",
                has_state, ggml_type_name(w->type), (long long) n_ch, (long long) n_tok, (long long) n_seq, kern, dil);
    }

    if (has_state) {
        qwen4_ple_conv_launch_t<true>(ctx.stream(), (const float *) src0->data, (const float *) state->data,
                w, (float *) op->data, n_ch, n_tok, n_seq, kern, dil, hist);
    } else {
        qwen4_ple_conv_launch_t<false>(ctx.stream(), (const float *) src0->data, nullptr,
                w, (float *) op->data, n_ch, n_tok, n_seq, kern, dil, hist);
    }
    CUDA_CHECK(cudaGetLastError());
}
