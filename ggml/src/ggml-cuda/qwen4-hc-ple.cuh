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

#include "ggml-q35moe-ffn.h"
#include "ggml-qwen4-prefill.h"
#include "ggml-qwen4-qsa.h"
#include "q35moe-common.cuh"
#include "qwen4-q8-layout.h"
#include "sumrows.cuh"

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
    out.x = fmaf(xv.x, p, rv.x);
    out.y = fmaf(xv.y, p, rv.y);
    out.z = fmaf(xv.z, p, rv.z);
    out.w = fmaf(xv.w, p, rv.w);
    ((float4 *) dst)[(it * hc + ih) * n_embd4 + col4] = out;
}

// Fused SIGMOID(inject) -> SCALE(scale_out) -> DSV4_HC_POST (no comb) -> grouped RMS_NORM -> MUL(w_norm)
// + optional Q8_1 copy of xn reshaped as [hc * n_embd, n_tokens] (pfq8 D4 for prefill or decq8 for decode).
// When nof32 == true (qwen4.hc_post_nof32), skips the [n_embd, hc, T] F32 dst_norm write and writes only
// inv_rms[it * hc + ih] = scale so the matching qwen4_hc_up_pre_q8 applies (scale * post) * w_norm inline (0-ULP).
// Matches rms_norm_f32<float, 512, 1, true, true> bit-for-bit for n_embd == 2048.
// Grid: (hc, n_tokens, 1), Block: 512.
template <bool pfq8, bool decq8, bool nof32 = false>
__launch_bounds__(512, 1)
static __global__ void qwen4_hc_post_norm_q8(
        const float * __restrict__ x,
        const float * __restrict__ residual,
        const float * __restrict__ inject,
        const float * __restrict__ w_norm,
        float * __restrict__ dst_post,
        float * __restrict__ dst_norm,
        float * __restrict__ inv_rms,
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
    res_v.x = fmaf(xv.x, p, rv.x);
    res_v.y = fmaf(xv.y, p, rv.y);
    res_v.z = fmaf(xv.z, p, rv.z);
    res_v.w = fmaf(xv.w, p, rv.w);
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
    if constexpr (nof32) {
        if (tid == 0) {
            inv_rms[it * hc + ih] = scale;
        }
    } else {
        ((float4 *) dst_norm)[(it * hc + ih) * n_embd4 + tid] = r;
    }

    if constexpr (pfq8) {
        const int64_t col = ih * n_embd + 4 * tid;
        q35moe_pfq8_store(r, y_pf, (col / QK8_1_MMQ) * n_tokens + it, (int) (col % QK8_1_MMQ));
    }
    if constexpr (decq8) {
        const int64_t col = ih * n_embd + 4 * tid;
        q35moe_decq8_store4(r, y_dec, (it * hc * n_embd + col) / QK8_1, (int) ((col % QK8_1) / 4));
    }
}

static int qwen4_hc_up_pre_match(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, const int i);

// Shared alias check used by BOTH decision time (qwen4_hc_post_can_nof32) and runtime
// (ggml_cuda_qshare_written): returns true if node may write into [post_lo, post_hi) or [w_lo, w_hi).
static bool qwen4_hc_rms_node_conflicts(
        const ggml_tensor * node, const bool is_single_node,
        const char * post_lo, const char * post_hi,
        const char * w_lo, const char * w_hi) {
    if (ggml_cuda_is_view_or_noop(node)) {
        return false;
    }
    const bool output_only = is_single_node &&
        (node->op == GGML_OP_MUL_MAT || node->op == GGML_OP_MUL_MAT_ID) && node->view_src == nullptr;
    for (int j = -1; j < (output_only ? 0 : GGML_MAX_SRC); ++j) {
        const ggml_tensor * t = j < 0 ? node : node->src[j];
        if (t != nullptr && t->data != nullptr) {
            const char * lo = (const char *) t->data;
            const char * hi = lo + ggml_nbytes(t);
            if ((lo < post_hi && post_lo < hi) || (lo < w_hi && w_lo < hi)) {
                return true;
            }
        }
    }
    return false;
}

static bool qwen4_hc_post_can_nof32(
        ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, const int i_mul,
        const ggml_tensor * post, const ggml_tensor * mul, const ggml_tensor * w, const ggml_tensor * src1_down,
        const ggml_tensor ** out_mm_down, const ggml_tensor ** out_pre_gate) {
    if (!ggml_kperf_on(GGML_KPERF_QWEN4_HC_POST_NOF32) || ctx.qshare.captured || src1_down == nullptr || ctx.qwen4_hc_rms.valid) {
        return false;
    }
    if ((mul->flags & GGML_TENSOR_FLAG_OUTPUT) || mul->view_src != nullptr) {
        return false;
    }
    // Graph topology in build_hc_mix():
    //   mul [n_embd, hc, nt] (use_count == 1) -> src1_down = RESHAPE [hc*n_embd, nt] (use_count == 2)
    //     -> Consumer #1: mm_down = MUL_MAT(w_down_inject, src1_down) (takes ctx.qshare.q8)
    //     -> Consumer #2: xn_3d = RESHAPE(src1_down) [n_embd, hc, nt] (use_count == 1) -> dst_pre = DSV4_HC_PRE(xn_3d, ...)
    // Also accept direct mul (use_count == 2) -> { src1_down (use_count == 1), dst_pre(mul, ...) }.
    const int mul_uses  = q35moe_use_count(cgraph, mul);
    const int flat_uses = q35moe_use_count(cgraph, src1_down);
    const bool chained_3d = (mul_uses == 1 && flat_uses == 2);
    const bool direct_2u  = (mul_uses == 2 && flat_uses == 1);
    if (!chained_3d && !direct_2u) {
        return false;
    }
    if (src1_down->op != GGML_OP_RESHAPE || src1_down->view_src != mul || src1_down->view_offs != 0 ||
            (src1_down->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return false;
    }
    const char * post_lo = (const char *) post->data;
    const char * post_hi = post_lo + ggml_nbytes(post);
    const char * w_lo    = (const char *) w->data;
    const char * w_hi    = w_lo + ggml_nbytes(w);

    // Consumer #1: immediately following views, mm_down = MUL_MAT(w_down_inject, src1_down) must take ctx.qshare.q8.
    int k_down = i_mul + 1;
    while (k_down < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[k_down])) {
        ++k_down;
    }
    if (k_down >= cgraph->n_nodes) {
        return false;
    }
    const ggml_tensor * mm_down = cgraph->nodes[k_down];
    if (mm_down->op != GGML_OP_MUL_MAT || (mm_down->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 ||
            mm_down->src[1] != src1_down || mm_down->view_src != nullptr ||
            !ggml_cuda_mul_mat_takes_pfq8(ctx, mm_down) ||
            qwen4_hc_rms_node_conflicts(mm_down, true, post_lo, post_hi, w_lo, w_hi)) {
        return false;
    }
    // Consumer #2: scan forward to the matching hc_up_pre site, confirming no intervening node conflicts
    // with post or w_norm using the exact same qwen4_hc_rms_node_conflicts() check as runtime.
    const int k_max = std::min(cgraph->n_nodes, k_down + 24);
    for (int k = k_down + 1; k < k_max; ++k) {
        const ggml_tensor * node = cgraph->nodes[k];
        if (ggml_cuda_is_view_or_noop(node)) {
            continue;
        }
        if (node->op == GGML_OP_MUL_MAT && ggml_q35moe_fuse_entry(node) == GGML_KPERF_QWEN4_HC_UP_PRE) {
            const int k_pre = qwen4_hc_up_pre_match(ctx, cgraph, k);
            if (k_pre > k) {
                const ggml_tensor * dst_pre = cgraph->nodes[k_pre];
                const ggml_tensor * pre_x   = dst_pre->src[0];
                const bool x_ok = direct_2u
                    ? (pre_x == mul)
                    : (pre_x != nullptr && pre_x->op == GGML_OP_RESHAPE && pre_x->src[0] == src1_down &&
                       pre_x->view_src == mul && pre_x->view_offs == 0 &&
                       !(pre_x->flags & GGML_TENSOR_FLAG_OUTPUT) && q35moe_use_count(cgraph, pre_x) == 1);
                if (x_ok &&
                        q35moe_disjoint(dst_pre, post, false) && q35moe_disjoint(dst_pre, w, false)) {
                    *out_mm_down  = mm_down;
                    *out_pre_gate = node;
                    return true;
                }
            }
            return false;
        }
        if (qwen4_hc_rms_node_conflicts(node, false, post_lo, post_hi, w_lo, w_hi)) {
            return false;
        }
    }
    return false;
}

static float * qwen4_hc_rms_keep(
        ggml_backend_cuda_context & ctx, const ggml_tensor * post, const ggml_tensor * mul, const ggml_tensor * w,
        const ggml_tensor * mm_down, const ggml_tensor * pre_gate,
        const int64_t hc, const int64_t nt) {
    ggml_cuda_qwen4_hc_rms & hr = ctx.qwen4_hc_rms;
    GGML_ASSERT(!hr.valid && "qwen4.hc_post_nof32: previous unwritten xn was never consumed");
    const size_t need = (size_t) hc * (size_t) nt * sizeof(float);
    if (need > hr.size) {
        if (hr.ptr != nullptr) {
            CUDA_CHECK(cudaFree(hr.ptr));
            hr.ptr  = nullptr;
            hr.size = 0;
        }
        CUDA_CHECK(cudaMalloc(&hr.ptr, need));
        hr.size = need;
    }
    hr.valid           = true;
    hr.mul             = mul;
    hr.producer        = mul;
    hr.mm_down         = mm_down;
    hr.pre_gate        = pre_gate;
    hr.post_lo         = (const char *) post->data;
    hr.post_hi         = hr.post_lo + ggml_nbytes(post);
    hr.w_lo            = (const char *) w->data;
    hr.w_hi            = hr.w_lo + ggml_nbytes(w);
    hr.hc              = hc;
    hr.n_tokens        = nt;
    hr.pf_taken_before = ctx.qshare.n_pf_taken_graph;
    hr.mm_down_done    = false;
    hr.n_made_graph++;
    return (float *) hr.ptr;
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

// qwen4.ple_query: the hc_post before a PLE block and the PLE query chain that reads it. post = x*p + residual (written, as
// qwen4_hc_post_norm_q8), query = rms_norm(post) * w_q (as qwen4_hc_post_norm_q8), prod = key * query (k_bin_bcast), s = sum_rows(prod):
// the row sum in the order of reduce_rows_f32 with 128 threads (thread t adds the values t + 128*j and t + 1024 + 128*j into 8 partial
// sums, adds those in order, block_reduce over 128 threads). query and prod are not written. Grid: (hc, n_tokens, 1), Block: 512, n_embd == 2048.
__launch_bounds__(512, 1)
static __global__ void qwen4_ple_query_f32(
        const float * __restrict__ x,
        const float * __restrict__ residual,
        const float * __restrict__ inject,
        const float * __restrict__ w_q,
        const float * __restrict__ key,
        float * __restrict__ dst_post,
        float * __restrict__ dst_s,
        const int64_t n_embd,
        const int64_t hc,
        const int64_t sp0,
        const int64_t sp1,
        const float   scale_out,
        const float   eps) {
    constexpr int block_size = 512;
    constexpr int ncols      = 2048;
    constexpr int rs_threads = 128;
    const int     tid        = threadIdx.x;
    const int     lane       = tid % WARP_SIZE;
    const int64_t ih         = blockIdx.x;
    const int64_t it         = blockIdx.y;
    const int64_t n_embd4    = n_embd / 4;
    const int64_t i4         = (it * hc + ih) * n_embd4 + tid;

    __shared__ float s_sum[32];
    __shared__ __align__(16) float s_prod[ncols]; // written as float4
    __shared__ float s_red[rs_threads / WARP_SIZE];

    const float v = inject[ih * sp0 + it * sp1];
    const float p = (1.0f / (1.0f + expf(-v))) * scale_out;

    const float4 xv = ((const float4 *) x)[it * n_embd4 + tid];
    const float4 rv = ((const float4 *) residual)[i4];
    float4 res_v;
    res_v.x = fmaf(xv.x, p, rv.x);
    res_v.y = fmaf(xv.y, p, rv.y);
    res_v.z = fmaf(xv.z, p, rv.z);
    res_v.w = fmaf(xv.w, p, rv.w);
    ((float4 *) dst_post)[i4] = res_v;

    float tmp = res_v.x*res_v.x + res_v.y*res_v.y + res_v.z*res_v.z + res_v.w*res_v.w;
    tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);
    const float scale = rsqrtf(tmp / (float) n_embd + eps);

    const float4 m = ((const float4 *) w_q)[ih * n_embd4 + tid];
    float4 q = make_float4(scale * res_v.x, scale * res_v.y, scale * res_v.z, scale * res_v.w);
    q.x *= m.x;
    q.y *= m.y;
    q.z *= m.z;
    q.w *= m.w;
    const float4 k = ((const float4 *) key)[i4];
    ((float4 *) s_prod)[tid] = make_float4(k.x * q.x, k.y * q.y, k.z * q.z, k.w * q.w);
    __syncthreads();

    if (tid < rs_threads) {
        float sum = 0.0f;
        float sum_temp[8] = { 0.0f };
        for (int i = tid; i < ncols;) {
            float temp[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                temp[j] = i < ncols ? s_prod[i] : 0.0f;
                i += rs_threads;
            }
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                sum_temp[j] += temp[j];
            }
        }
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            sum += sum_temp[j];
        }
        sum = warp_reduce_sum(sum);
        if (lane == 0) {
            s_red[tid / WARP_SIZE] = sum;
        }
    }
    __syncthreads();
    if (tid < WARP_SIZE) {
        float val = lane < rs_threads / WARP_SIZE ? s_red[lane] : 0.0f;
        val = warp_reduce_sum(val);
        if (tid == 0) {
            dst_s[it * hc + ih] = val;
        }
    }
}

// Match the PLE query chain after the hc_post at i + 2: RESHAPE(post) -> RMS_NORM -> MUL(w_q) -> MUL(key, query) -> SUM_ROWS at i + 3 .. i + 7.
// Returns the nodes to skip (7), 0 if not taken.
static int qwen4_ple_query_try(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, const int i,
        const ggml_tensor * x, const ggml_tensor * res, const ggml_tensor * inj, ggml_tensor * post, const float scale_out,
        const int64_t sp0, const int64_t sp1) {
    if (!ggml_kperf_on(GGML_KPERF_QWEN4_PLE_QUERY) || i + 7 >= cgraph->n_nodes) {
        return 0;
    }
    const ggml_tensor * rsh  = cgraph->nodes[i + 3];
    const ggml_tensor * norm = cgraph->nodes[i + 4];
    const ggml_tensor * qry  = cgraph->nodes[i + 5];
    const ggml_tensor * prod = cgraph->nodes[i + 6];
    ggml_tensor *       srow = cgraph->nodes[i + 7];
    if (rsh->op != GGML_OP_RESHAPE || rsh->src[0] != post || rsh->view_src != post || rsh->view_offs != 0 || !ggml_are_same_shape(rsh, post) ||
            norm->op != GGML_OP_RMS_NORM || norm->src[0] != rsh ||
            qry->op != GGML_OP_MUL || (qry->src[0] != norm && qry->src[1] != norm) ||
            prod->op != GGML_OP_MUL || (prod->src[0] != qry && prod->src[1] != qry) ||
            srow->op != GGML_OP_SUM_ROWS || srow->src[0] != prod) {
        return 0;
    }
    const ggml_tensor * wq  = qry->src[0] == norm ? qry->src[1] : qry->src[0];
    const ggml_tensor * key = prod->src[0] == qry ? prod->src[1] : prod->src[0];
    // query * query would read the query, which the kernel does not write
    if (key == qry) {
        return 0;
    }
    const int64_t n_embd = post->ne[0];
    const int64_t hc     = post->ne[1];
    const int64_t nt     = post->ne[2];
    // the kernel sums a row in the order of the stock SUM_ROWS with 128 threads, so it runs only where that node takes 128 threads
    const int nsm = ggml_cuda_info().devices[ctx.device].nsm;
    if (n_embd != 2048 || nt < q35moe_pfq8_min_tokens ||
            ggml_cuda_sum_rows_block_size(n_embd, hc * nt, nsm, ggml_q35moe_fixed_order(srow)) != 128) {
        return 0;
    }
    for (const ggml_tensor * t : { norm, qry, prod, key }) {
        if (t->type != GGML_TYPE_F32 || !ggml_are_same_shape(t, post) || !ggml_is_contiguous(t)) {
            return 0;
        }
    }
    if (!q35moe_pfq8_aligned(key->data) || srow->type != GGML_TYPE_F32 || !ggml_is_contiguous(srow) ||
            srow->ne[0] != 1 || srow->ne[1] != hc || srow->ne[2] != nt || srow->ne[3] != 1 ||
            wq->type != GGML_TYPE_F32 || wq->ne[0] != n_embd || wq->ne[1] != hc || wq->ne[2] != 1 || wq->ne[3] != 1 ||
            !ggml_is_contiguous(wq) || !q35moe_pfq8_aligned(wq->data)) {
        return 0;
    }
    // key, w_q are read by all blocks: post must not overlap them, nor the row sums post
    if (!q35moe_disjoint(post, key, false) || !q35moe_disjoint(post, wq, false) || !q35moe_disjoint(srow, post, false)) {
        return 0;
    }
    // gallocr may give the row sums memory of x or res, which the hc_post frees and later blocks still read: then the kernel writes
    // them into a pool buffer, copied into place after it
    const bool srow_free =
        q35moe_disjoint(srow, x, false) && q35moe_disjoint(srow, res, false) && q35moe_disjoint(srow, inj, false) &&
        q35moe_disjoint(srow, key, false) && q35moe_disjoint(srow, wq, false);
    // the reshape is a view of post (not listed): RMS_NORM, the two MUL and SUM_ROWS have no readers outside the chain
    if (q35moe_use_count(cgraph, rsh) != 1) {
        return 0;
    }
    const int idxs[7]    = { i, i + 1, i + 2, i + 4, i + 5, i + 6, i + 7 };
    const ggml_op ops[7] = { GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_DSV4_HC_POST, GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_MUL, GGML_OP_SUM_ROWS };
    const int outs[2]    = { i + 2, i + 7 };
    if (!ggml_can_fuse_subgraph_ext(cgraph, idxs, 7, ops, outs, 2)) {
        return 0;
    }
    float eps = 0.0f;
    memcpy(&eps, norm->op_params, sizeof(float));
    if (ggml_kperf_trace(GGML_KPERF_QWEN4_PLE_QUERY)) {
        GGML_LOG_INFO("QWEN4_PLE_QUERY_HIT %s hc=%lld tokens=%lld tmp=%d\n", srow->name, (long long) hc, (long long) nt, (int) !srow_free);
    }
    ggml_cuda_pool_alloc<float> s_tmp(ctx.pool());
    float * dst_s = srow_free ? (float *) srow->data : s_tmp.alloc(hc * nt);
    const dim3 grid((unsigned) hc, (unsigned) nt, 1);
    qwen4_ple_query_f32<<<grid, 512, 0, ctx.stream()>>>(
        (const float *) x->data, (const float *) res->data, (const float *) inj->data, (const float *) wq->data, (const float *) key->data,
        (float *) post->data, dst_s, n_embd, hc, sp0, sp1, scale_out, eps);
    CUDA_CHECK(cudaGetLastError());
    if (!srow_free) {
        CUDA_CHECK(cudaMemcpyAsync(srow->data, dst_s, ggml_nbytes(srow), cudaMemcpyDeviceToDevice, ctx.stream()));
    }
    return 7;
}

// The 3-node form SIGMOID, SCALE, DSV4_HC_POST at node i. Returns the nodes to skip (2), 0 if not taken.
static int qwen4_hc_post_only_run(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, const int i,
        const ggml_tensor * x, const ggml_tensor * res, const ggml_tensor * inj, ggml_tensor * post,
        const int64_t n_embd, const int64_t hc, const int64_t nt, const int64_t sp0, const int64_t sp1, const float scale_out) {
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

// Match the marked SIGMOID -> SCALE -> HC_POST before allocation and again at dispatch.
static ggml_tensor * qwen4_hc_post_match(const ggml_cgraph * graph, int i) {
    if (i + 2 >= graph->n_nodes) {
        return nullptr;
    }
    const ggml_tensor * sig = graph->nodes[i];
    const ggml_tensor * sc  = graph->nodes[i + 1];
    ggml_tensor * post = graph->nodes[i + 2];
    if (sig->op != GGML_OP_UNARY || ggml_get_unary_op(sig) != GGML_UNARY_OP_SIGMOID || !sig->src[0] ||
            ggml_q35moe_fuse_entry(sig) != GGML_KPERF_QWEN4_HC_FUSE || sc->op != GGML_OP_SCALE || sc->src[0] != sig ||
            ggml_get_op_params_f32(sc, 1) != 0.0f || post->op != GGML_OP_DSV4_HC_POST || !post->src[0] || !post->src[1] ||
            post->src[2] != sc || post->src[3] != nullptr) {
        return nullptr;
    }
    return post;
}

static bool qwen4_hc_post_norm_match(const ggml_tensor * post, const ggml_tensor * norm, const ggml_tensor * mul) {
    return norm->op == GGML_OP_RMS_NORM && norm->src[0] == post && mul->op == GGML_OP_MUL &&
        (mul->src[0] == norm || mul->src[1] == norm);
}

static void qwen4_hc_post_keep(const ggml_cgraph * graph, int i, ggml_backend_graph_optimize_params * params) {
    ggml_tensor * post = qwen4_hc_post_match(graph, i);
    if (!post || post->ne[3] != 1 || post->ne[2] < 1 || post->ne[2] > 4 ||
            (post->ne[2] > 1 && !ggml_kperf_on(GGML_KPERF_QWEN4_HC_KEEP_FEW))) {
        return;
    }

    // The fused kernel reads the sigmoid input through post, and both post inputs through the optional norm.
    ggml_tensor * last = post;
    if (post->ne[0] == 2048 && i + 4 < graph->n_nodes && qwen4_hc_post_norm_match(post, graph->nodes[i + 3], graph->nodes[i + 4])) {
        last = graph->nodes[i + 4];
        params->add_alloc_dep(params->user_data, post->src[0], last);
        params->add_alloc_dep(params->user_data, post->src[1], last);
    }
    params->add_alloc_dep(params->user_data, graph->nodes[i]->src[0], last);
    if (ggml_kperf_trace(GGML_KPERF_QWEN4_HC_KEEP)) {
        GGML_LOG_INFO("QWEN4_HC_KEEP_HIT norm=%d\n", last != post);
    }
}

// Returns nodes to skip (2 or 4), 0 if not taken. Always check the allocated buffers, even with hc_keep.
static int qwen4_hc_post_try(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, const int i) {
    if (!ggml_kperf_on(GGML_KPERF_QWEN4_HC_FUSE) || !qwen4_hc_device(ctx)) {
        return 0;
    }
    ggml_tensor * post = qwen4_hc_post_match(cgraph, i);
    if (!post) {
        return 0;
    }
    const ggml_tensor * sig = cgraph->nodes[i];
    const ggml_tensor * sc  = cgraph->nodes[i + 1];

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
        if (qwen4_hc_post_norm_match(post, norm, mul)) {
            const ggml_tensor * w = mul->src[0] == norm ? mul->src[1] : mul->src[0];
            const bool shape_ok =
                norm->type == GGML_TYPE_F32 && mul->type == GGML_TYPE_F32 && w->type == GGML_TYPE_F32 &&
                ggml_are_same_shape(norm, post) && ggml_are_same_shape(mul, post) &&
                w->ne[0] == n_embd && w->ne[1] == hc && w->ne[2] == 1 && w->ne[3] == 1 &&
                ggml_is_contiguous(mul) && ggml_is_contiguous(w) &&
                q35moe_pfq8_aligned(mul->data) && q35moe_pfq8_aligned(w->data) &&
                q35moe_disjoint(mul, post, false) && q35moe_disjoint(mul, w, false) && q35moe_disjoint(post, w, false);
            // the kernel writes the norm output unless it takes the qwen4.hc_post_nof32 form. gallocr may give the norm output memory of
            // x or res, which the hc_post frees and the blocks of the kernel still read: then only the nof32 form (qwen4.hc_nof32_alias).
            // The norm output stays disjoint from post and the weight (above): the graph-loop check of the nof32 form reads the input of
            // the down product (a view of the norm output) against them when qwen4.hc_down_q8 runs the product with the nodes after it.
            const bool mul_free =
                q35moe_disjoint(mul, res, true) && q35moe_disjoint(mul, x, false) && q35moe_disjoint(mul, inj, false);
            const bool nof32_only = !mul_free && ggml_kperf_on(GGML_KPERF_QWEN4_HC_NOF32_ALIAS) &&
                nt >= q35moe_pfq8_min_tokens && ggml_kperf_on(GGML_KPERF_QWEN35MOE_PFQ8);
            if (shape_ok && (mul_free || nof32_only)) {
                const int idxs[5]    = { i, i + 1, i + 2, i + 3, i + 4 };
                const ggml_op ops[5] = { GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_DSV4_HC_POST, GGML_OP_RMS_NORM, GGML_OP_MUL };
                const int outs[2]    = { i + 2, i + 4 };
                if (ggml_can_fuse_subgraph_ext(cgraph, idxs, 5, ops, outs, 2)) {
                    float eps = 0.0f;
                    memcpy(&eps, norm->op_params, sizeof(float));

                    block_q8_1_mmq * y_pf  = nullptr;
                    block_q8_1 *     y_dec = nullptr;
                    float *          inv_rms = nullptr;
                    if (nt >= q35moe_pfq8_min_tokens && ggml_kperf_on(GGML_KPERF_QWEN35MOE_PFQ8)) {
                        const ggml_tensor * src1 = qwen4_hc_pfq8_consumer(cgraph, i + 5, mul, false);
                        if (src1 != nullptr && src1->ne[0] == hc * n_embd && src1->ne[1] == nt) {
                            y_pf = q35moe_pfq8_keep(ctx, src1, mul);
                            const ggml_tensor * mm_down  = nullptr;
                            const ggml_tensor * pre_gate = nullptr;
                            if (y_pf != nullptr && qwen4_hc_post_can_nof32(ctx, cgraph, i + 4, post, mul, w, src1, &mm_down, &pre_gate)) {
                                inv_rms = qwen4_hc_rms_keep(ctx, post, mul, w, mm_down, pre_gate, hc, nt);
                            }
                        }
                        if (nof32_only && inv_rms == nullptr) {
                            // the nof32 form is not possible here: drop the copy, the hc_post alone
                            if (y_pf != nullptr) {
                                q35moe_pfq8_unkeep(ctx);
                            }
                            return qwen4_hc_post_only_run(ctx, cgraph, i, x, res, inj, post, n_embd, hc, nt, sp0, sp1, scale_out);
                        }
                    } else if (nt >= 1 && nt <= q35moe_lf_max_rows && ggml_kperf_on(GGML_KPERF_QWEN35MOE_DECQ8)) {
                        const ggml_tensor * src1 = q35moe_decq8_consumer(cgraph, i + 5, mul);
                        if (src1 != nullptr && src1->ne[0] == hc * n_embd && ggml_nrows(src1) == nt) {
                            y_dec = q35moe_decq8_keep(ctx, mul, hc * n_embd, nt, mul);
                        }
                    }

                    if (ggml_kperf_trace(GGML_KPERF_QWEN4_HC_FUSE)) {
                        GGML_LOG_INFO("QWEN4_HC_POST_NORM_HIT %s hc=%lld tokens=%lld pfq8=%d decq8=%d nof32=%d\n",
                                mul->name, (long long) hc, (long long) nt, y_pf != nullptr, y_dec != nullptr, inv_rms != nullptr);
                    }
                    if (nof32_only && ggml_kperf_trace(GGML_KPERF_QWEN4_HC_NOF32_ALIAS)) {
                        GGML_LOG_INFO("QWEN4_HC_NOF32_ALIAS_HIT %s hc=%lld tokens=%lld\n", mul->name, (long long) hc, (long long) nt);
                    }
                    if (inv_rms != nullptr && ggml_kperf_trace(GGML_KPERF_QWEN4_HC_POST_NOF32)) {
                        GGML_LOG_INFO("QWEN4_HC_POST_NOF32_HIT %s hc=%lld tokens=%lld\n",
                                mul->name, (long long) hc, (long long) nt);
                    }
                    const dim3 grid((unsigned) hc, (unsigned) nt, 1);
                    const size_t smem = 32 * sizeof(float);
                    if (inv_rms != nullptr) {
                        qwen4_hc_post_norm_q8<true, false, true><<<grid, 512, smem, ctx.stream()>>>(
                            (const float *) x->data, (const float *) res->data, (const float *) inj->data, (const float *) w->data,
                            (float *) post->data, nullptr, inv_rms, y_pf, nullptr,
                            n_embd, hc, nt, sp0, sp1, scale_out, eps);
                    } else if (y_pf != nullptr) {
                        qwen4_hc_post_norm_q8<true, false, false><<<grid, 512, smem, ctx.stream()>>>(
                            (const float *) x->data, (const float *) res->data, (const float *) inj->data, (const float *) w->data,
                            (float *) post->data, (float *) mul->data, nullptr, y_pf, nullptr,
                            n_embd, hc, nt, sp0, sp1, scale_out, eps);
                    } else if (y_dec != nullptr) {
                        qwen4_hc_post_norm_q8<false, true, false><<<grid, 512, smem, ctx.stream()>>>(
                            (const float *) x->data, (const float *) res->data, (const float *) inj->data, (const float *) w->data,
                            (float *) post->data, (float *) mul->data, nullptr, nullptr, y_dec,
                            n_embd, hc, nt, sp0, sp1, scale_out, eps);
                    } else {
                        qwen4_hc_post_norm_q8<false, false, false><<<grid, 512, smem, ctx.stream()>>>(
                            (const float *) x->data, (const float *) res->data, (const float *) inj->data, (const float *) w->data,
                            (float *) post->data, (float *) mul->data, nullptr, nullptr, nullptr,
                            n_embd, hc, nt, sp0, sp1, scale_out, eps);
                    }
                    CUDA_CHECK(cudaGetLastError());
                    return 4;
                }
            }
        }
    }

    // qwen4.ple_query: the hc_post before a PLE block and the PLE query chain after it
    if (n_embd == 2048) {
        if (const int skip = qwen4_ple_query_try(ctx, cgraph, i, x, res, inj, post, scale_out, sp0, sp1)) {
            return skip;
        }
    }
    // Fallback 3-node vectorized fusion: SIGMOID, SCALE, DSV4_HC_POST
    return qwen4_hc_post_only_run(ctx, cgraph, i, x, res, inj, post, n_embd, hc, nt, sp0, sp1, scale_out);
}

//
// 1b. qwen4.ple_tail: out = hidden + (gated + conv_out) at the end of the PLE block, then the grouped RMS_NORM -> MUL (+ Q8_1) of the
//     hc mix that reads out, as qwen4_hc_post_norm_q8 does it for the hc_post output.
//

// The adds of the two k_bin_bcast nodes (gated + conv_out, then hidden + that), then the statements of qwen4_hc_post_norm_q8 from the
// row sum on. Grid: (hc, n_tokens, 1), Block: 512, n_embd == 2048.
template <bool pfq8, bool nof32>
__launch_bounds__(512, 1)
static __global__ void qwen4_ple_tail_norm_q8(
        const float * __restrict__ hidden,
        const float * __restrict__ gated,
        const float * __restrict__ conv,
        const float * __restrict__ w_norm,
        float * __restrict__ dst_out,
        float * __restrict__ dst_norm,
        float * __restrict__ inv_rms,
        block_q8_1_mmq * __restrict__ y_pf,
        const int64_t n_embd,
        const int64_t hc,
        const int64_t n_tokens,
        const float   eps) {
    constexpr int block_size = 512;
    const int     tid        = threadIdx.x;
    const int64_t ih         = blockIdx.x;
    const int64_t it         = blockIdx.y;
    const int64_t n_embd4    = n_embd / 4;
    const int64_t i4         = (it * hc + ih) * n_embd4 + tid;

    extern __shared__ float s_sum[];

    const float4 hv = ((const float4 *) hidden)[i4];
    const float4 gv = ((const float4 *) gated)[i4];
    const float4 cv = ((const float4 *) conv)[i4];
    float4 res_v;
    res_v.x = hv.x + (gv.x + cv.x);
    res_v.y = hv.y + (gv.y + cv.y);
    res_v.z = hv.z + (gv.z + cv.z);
    res_v.w = hv.w + (gv.w + cv.w);
    ((float4 *) dst_out)[i4] = res_v;

    float tmp = res_v.x*res_v.x + res_v.y*res_v.y + res_v.z*res_v.z + res_v.w*res_v.w;
    tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);
    const float scale = rsqrtf(tmp / (float) n_embd + eps);

    const float4 m = ((const float4 *) w_norm)[ih * n_embd4 + tid];
    float4 r = make_float4(scale * res_v.x, scale * res_v.y, scale * res_v.z, scale * res_v.w);
    r.x *= m.x;
    r.y *= m.y;
    r.z *= m.z;
    r.w *= m.w;
    if constexpr (nof32) {
        if (tid == 0) {
            inv_rms[it * hc + ih] = scale;
        }
    } else {
        ((float4 *) dst_norm)[i4] = r;
    }

    if constexpr (pfq8) {
        const int64_t col = ih * n_embd + 4 * tid;
        q35moe_pfq8_store(r, y_pf, (col / QK8_1_MMQ) * n_tokens + it, (int) (col % QK8_1_MMQ));
    }
}

// Match ADD(gated, conv_out) (marked) -> ADD(hidden, that) -> RMS_NORM -> MUL(w_norm) of a prompt ubatch. Returns the nodes to skip (3), 0 if
// not taken.
static int qwen4_ple_tail_try(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, const int i) {
    if (!ggml_kperf_on(GGML_KPERF_QWEN4_PLE_TAIL) || !qwen4_hc_device(ctx) || i + 3 >= cgraph->n_nodes) {
        return 0;
    }
    const ggml_tensor * add1 = cgraph->nodes[i];
    ggml_tensor *       out  = cgraph->nodes[i + 1];
    const ggml_tensor * norm = cgraph->nodes[i + 2];
    ggml_tensor *       mul  = cgraph->nodes[i + 3];
    if (add1->op != GGML_OP_ADD || ggml_q35moe_fuse_entry(add1) != GGML_KPERF_QWEN4_PLE_TAIL ||
            out->op != GGML_OP_ADD || (out->src[0] != add1 && out->src[1] != add1) ||
            norm->op != GGML_OP_RMS_NORM || norm->src[0] != out ||
            mul->op != GGML_OP_MUL || (mul->src[0] != norm && mul->src[1] != norm)) {
        return 0;
    }
    const ggml_tensor * hidden = out->src[0] == add1 ? out->src[1] : out->src[0];
    const ggml_tensor * gated  = add1->src[0];
    const ggml_tensor * conv   = add1->src[1];
    // out = add1 + add1 would read add1, which the kernel does not write
    if (hidden == add1) {
        return 0;
    }
    const ggml_tensor * w      = mul->src[0] == norm ? mul->src[1] : mul->src[0];
    const int64_t n_embd = out->ne[0];
    const int64_t hc     = out->ne[1];
    const int64_t nt     = out->ne[2];
    if (n_embd != 2048 || out->ne[3] != 1 || nt < q35moe_pfq8_min_tokens) {
        return 0;
    }
    for (const ggml_tensor * t : { add1, (const ggml_tensor *) out, norm, (const ggml_tensor *) mul, hidden, gated, conv }) {
        if (t->type != GGML_TYPE_F32 || !ggml_are_same_shape(t, out) || !ggml_is_contiguous(t) || !q35moe_pfq8_aligned(t->data)) {
            return 0;
        }
    }
    if (w->type != GGML_TYPE_F32 || w->ne[0] != n_embd || w->ne[1] != hc || w->ne[2] != 1 || w->ne[3] != 1 ||
            !ggml_is_contiguous(w) || !q35moe_pfq8_aligned(w->data)) {
        return 0;
    }
    // out and the norm output may take the memory of a source (in place): a thread reads its 4 values of the sources before it writes them;
    // add1 is not written
    if (!q35moe_disjoint(out, hidden, true) || !q35moe_disjoint(out, gated, true) || !q35moe_disjoint(out, conv, true) ||
            !q35moe_disjoint(mul, hidden, true) || !q35moe_disjoint(mul, gated, true) || !q35moe_disjoint(mul, conv, true) ||
            !q35moe_disjoint(mul, out, false) || !q35moe_disjoint(mul, w, false) || !q35moe_disjoint(out, w, false)) {
        return 0;
    }
    const int idxs[4]    = { i, i + 1, i + 2, i + 3 };
    const ggml_op ops[4] = { GGML_OP_ADD, GGML_OP_ADD, GGML_OP_RMS_NORM, GGML_OP_MUL };
    const int outs[2]    = { i + 1, i + 3 };
    if (!ggml_can_fuse_subgraph_ext(cgraph, idxs, 4, ops, outs, 2)) {
        return 0;
    }
    float eps = 0.0f;
    memcpy(&eps, norm->op_params, sizeof(float));

    block_q8_1_mmq * y_pf    = nullptr;
    float *          inv_rms = nullptr;
    if (ggml_kperf_on(GGML_KPERF_QWEN35MOE_PFQ8)) {
        const ggml_tensor * src1 = qwen4_hc_pfq8_consumer(cgraph, i + 4, mul, false);
        if (src1 != nullptr && src1->ne[0] == hc * n_embd && src1->ne[1] == nt) {
            y_pf = q35moe_pfq8_keep(ctx, src1, mul);
            const ggml_tensor * mm_down  = nullptr;
            const ggml_tensor * pre_gate = nullptr;
            if (y_pf != nullptr && qwen4_hc_post_can_nof32(ctx, cgraph, i + 3, out, mul, w, src1, &mm_down, &pre_gate)) {
                inv_rms = qwen4_hc_rms_keep(ctx, out, mul, w, mm_down, pre_gate, hc, nt);
            }
        }
    }
    if (ggml_kperf_trace(GGML_KPERF_QWEN4_PLE_TAIL)) {
        GGML_LOG_INFO("QWEN4_PLE_TAIL_HIT %s hc=%lld tokens=%lld pfq8=%d nof32=%d\n",
                mul->name, (long long) hc, (long long) nt, y_pf != nullptr, inv_rms != nullptr);
    }
    const dim3 grid((unsigned) hc, (unsigned) nt, 1);
    const size_t smem = 32 * sizeof(float);
    if (inv_rms != nullptr) {
        qwen4_ple_tail_norm_q8<true, true><<<grid, 512, smem, ctx.stream()>>>(
            (const float *) hidden->data, (const float *) gated->data, (const float *) conv->data, (const float *) w->data,
            (float *) out->data, nullptr, inv_rms, y_pf, n_embd, hc, nt, eps);
    } else if (y_pf != nullptr) {
        qwen4_ple_tail_norm_q8<true, false><<<grid, 512, smem, ctx.stream()>>>(
            (const float *) hidden->data, (const float *) gated->data, (const float *) conv->data, (const float *) w->data,
            (float *) out->data, (float *) mul->data, nullptr, y_pf, n_embd, hc, nt, eps);
    } else {
        qwen4_ple_tail_norm_q8<false, false><<<grid, 512, smem, ctx.stream()>>>(
            (const float *) hidden->data, (const float *) gated->data, (const float *) conv->data, (const float *) w->data,
            (float *) out->data, (float *) mul->data, nullptr, nullptr, n_embd, hc, nt, eps);
    }
    CUDA_CHECK(cudaGetLastError());
    return 3;
}

//
// 1c. qwen4.hc_init_norm: res = REPEAT(emb) (the hc copies of the embedding that start the residual streams), then the grouped
//     RMS_NORM -> MUL (+ Q8_1) of the first hc mix, as qwen4_hc_post_norm_q8 does it for the hc_post output.
//

// Grid: (hc, n_tokens, 1), Block: 512, n_embd == 2048.
template <bool pfq8, bool nof32>
__launch_bounds__(512, 1)
static __global__ void qwen4_hc_init_norm_q8(
        const float * __restrict__ emb,
        const float * __restrict__ w_norm,
        float * __restrict__ dst_res,
        float * __restrict__ dst_norm,
        float * __restrict__ inv_rms,
        block_q8_1_mmq * __restrict__ y_pf,
        const int64_t n_embd,
        const int64_t hc,
        const int64_t n_tokens,
        const float   eps) {
    constexpr int block_size = 512;
    const int     tid        = threadIdx.x;
    const int64_t ih         = blockIdx.x;
    const int64_t it         = blockIdx.y;
    const int64_t n_embd4    = n_embd / 4;
    const int64_t i4         = (it * hc + ih) * n_embd4 + tid;

    extern __shared__ float s_sum[];

    const float4 res_v = ((const float4 *) emb)[it * n_embd4 + tid];
    ((float4 *) dst_res)[i4] = res_v;

    float tmp = res_v.x*res_v.x + res_v.y*res_v.y + res_v.z*res_v.z + res_v.w*res_v.w;
    tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);
    const float scale = rsqrtf(tmp / (float) n_embd + eps);

    const float4 m = ((const float4 *) w_norm)[ih * n_embd4 + tid];
    float4 r = make_float4(scale * res_v.x, scale * res_v.y, scale * res_v.z, scale * res_v.w);
    r.x *= m.x;
    r.y *= m.y;
    r.z *= m.z;
    r.w *= m.w;
    if constexpr (nof32) {
        if (tid == 0) {
            inv_rms[it * hc + ih] = scale;
        }
    } else {
        ((float4 *) dst_norm)[i4] = r;
    }

    if constexpr (pfq8) {
        const int64_t col = ih * n_embd + 4 * tid;
        q35moe_pfq8_store(r, y_pf, (col / QK8_1_MMQ) * n_tokens + it, (int) (col % QK8_1_MMQ));
    }
}

// Match REPEAT(emb [n_embd, 1, T]) (marked) -> RMS_NORM -> MUL(w_norm) of a prompt ubatch. Returns the nodes to skip (2), 0 if not taken.
static int qwen4_hc_init_try(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, const int i) {
    if (!ggml_kperf_on(GGML_KPERF_QWEN4_HC_INIT_NORM) || !qwen4_hc_device(ctx) || i + 2 >= cgraph->n_nodes) {
        return 0;
    }
    ggml_tensor *       rep  = cgraph->nodes[i];
    const ggml_tensor * norm = cgraph->nodes[i + 1];
    ggml_tensor *       mul  = cgraph->nodes[i + 2];
    if (rep->op != GGML_OP_REPEAT || ggml_q35moe_fuse_entry(rep) != GGML_KPERF_QWEN4_HC_INIT_NORM ||
            norm->op != GGML_OP_RMS_NORM || norm->src[0] != rep ||
            mul->op != GGML_OP_MUL || (mul->src[0] != norm && mul->src[1] != norm)) {
        return 0;
    }
    const ggml_tensor * emb = rep->src[0];
    const ggml_tensor * w   = mul->src[0] == norm ? mul->src[1] : mul->src[0];
    const int64_t n_embd = rep->ne[0];
    const int64_t hc     = rep->ne[1];
    const int64_t nt     = rep->ne[2];
    if (n_embd != 2048 || rep->ne[3] != 1 || nt < q35moe_pfq8_min_tokens ||
            emb->type != GGML_TYPE_F32 || emb->ne[0] != n_embd || emb->ne[1] != 1 || emb->ne[2] != nt || emb->ne[3] != 1 ||
            !ggml_is_contiguous(emb) || !q35moe_pfq8_aligned(emb->data)) {
        return 0;
    }
    for (const ggml_tensor * t : { (const ggml_tensor *) rep, norm, (const ggml_tensor *) mul }) {
        if (t->type != GGML_TYPE_F32 || !ggml_are_same_shape(t, rep) || !ggml_is_contiguous(t) || !q35moe_pfq8_aligned(t->data)) {
            return 0;
        }
    }
    if (w->type != GGML_TYPE_F32 || w->ne[0] != n_embd || w->ne[1] != hc || w->ne[2] != 1 || w->ne[3] != 1 ||
            !ggml_is_contiguous(w) || !q35moe_pfq8_aligned(w->data)) {
        return 0;
    }
    // the embedding row of a token is read by the hc blocks of the token: no output may overlap it
    if (!q35moe_disjoint(rep, emb, false) || !q35moe_disjoint(mul, emb, false) || !q35moe_disjoint(mul, rep, false) ||
            !q35moe_disjoint(mul, w, false) || !q35moe_disjoint(rep, w, false)) {
        return 0;
    }
    const int idxs[3]    = { i, i + 1, i + 2 };
    const ggml_op ops[3] = { GGML_OP_REPEAT, GGML_OP_RMS_NORM, GGML_OP_MUL };
    const int outs[2]    = { i, i + 2 };
    if (!ggml_can_fuse_subgraph_ext(cgraph, idxs, 3, ops, outs, 2)) {
        return 0;
    }
    float eps = 0.0f;
    memcpy(&eps, norm->op_params, sizeof(float));

    block_q8_1_mmq * y_pf    = nullptr;
    float *          inv_rms = nullptr;
    if (ggml_kperf_on(GGML_KPERF_QWEN35MOE_PFQ8)) {
        const ggml_tensor * src1 = qwen4_hc_pfq8_consumer(cgraph, i + 3, mul, false);
        if (src1 != nullptr && src1->ne[0] == hc * n_embd && src1->ne[1] == nt) {
            y_pf = q35moe_pfq8_keep(ctx, src1, mul);
            const ggml_tensor * mm_down  = nullptr;
            const ggml_tensor * pre_gate = nullptr;
            if (y_pf != nullptr && qwen4_hc_post_can_nof32(ctx, cgraph, i + 2, rep, mul, w, src1, &mm_down, &pre_gate)) {
                inv_rms = qwen4_hc_rms_keep(ctx, rep, mul, w, mm_down, pre_gate, hc, nt);
            }
        }
    }
    if (ggml_kperf_trace(GGML_KPERF_QWEN4_HC_INIT_NORM)) {
        GGML_LOG_INFO("QWEN4_HC_INIT_NORM_HIT %s hc=%lld tokens=%lld pfq8=%d nof32=%d\n",
                mul->name, (long long) hc, (long long) nt, y_pf != nullptr, inv_rms != nullptr);
    }
    const dim3 grid((unsigned) hc, (unsigned) nt, 1);
    const size_t smem = 32 * sizeof(float);
    if (inv_rms != nullptr) {
        qwen4_hc_init_norm_q8<true, true><<<grid, 512, smem, ctx.stream()>>>(
            (const float *) emb->data, (const float *) w->data, (float *) rep->data, nullptr, inv_rms, y_pf, n_embd, hc, nt, eps);
    } else if (y_pf != nullptr) {
        qwen4_hc_init_norm_q8<true, false><<<grid, 512, smem, ctx.stream()>>>(
            (const float *) emb->data, (const float *) w->data, (float *) rep->data, (float *) mul->data, nullptr, y_pf, n_embd, hc, nt, eps);
    } else {
        qwen4_hc_init_norm_q8<false, false><<<grid, 512, smem, ctx.stream()>>>(
            (const float *) emb->data, (const float *) w->data, (float *) rep->data, (float *) mul->data, nullptr, nullptr, n_embd, hc, nt, eps);
    }
    CUDA_CHECK(cudaGetLastError());
    return 2;
}

//
// 2. qwen4.hc_fuse: vectorized float4 DSV4_HC_PRE(gated) + pfq8/actq8/decq8 Q8_1 copies
// Sync note: qwen4_hc_up_pre_q8() mirrors this exact fmaf + 1/(1+expf(-g)) + scale + pfq8/actq8
// arithmetic for 0-ULP parity; keep both in sync and verify with hip-qwen4-hc-ple.
//

// Grid x indexes tokens. Split a single token over grid y in whole waves, never across the HC sum or a Q8_1 block.
template <bool pfq8, bool actq8, bool decq8, bool split = false>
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

    const int64_t base = split ? (int64_t) blockIdx.y * blockDim.x : 0;
    const int64_t step = split ? (int64_t) gridDim.y * blockDim.x : blockDim.x;
    for (int64_t col4 = base + threadIdx.x; col4 < n_embd4; col4 += step) {
        float4 sum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int64_t ih = 0; ih < hc; ++ih) {
            const int64_t idx = (it * hc + ih) * n_embd4 + col4;
            const float4 xv = x4[idx];
            const float4 gv = g4[idx];
            sum.x = fmaf(xv.x, 1.0f / (1.0f + expf(-gv.x)), sum.x);
            sum.y = fmaf(xv.y, 1.0f / (1.0f + expf(-gv.y)), sum.y);
            sum.z = fmaf(xv.z, 1.0f / (1.0f + expf(-gv.z)), sum.z);
            sum.w = fmaf(xv.w, 1.0f / (1.0f + expf(-gv.w)), sum.w);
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
        // Note: q35moe_actq8_keep uses ctx.q35moe_actq8 (device cudaMalloc outside gallocr compute buffer, shared with qwen35moe.pfres).
        y_act = q35moe_actq8_keep(ctx, cgraph, i + 1, dst);
    } else if (nt >= 1 && nt <= q35moe_lf_max_rows && ggml_kperf_on(GGML_KPERF_QWEN35MOE_DECQ8)) {
        if (q35moe_decq8_rows(cgraph, i + 1, dst)) {
            y_dec = q35moe_decq8_keep(ctx, dst, n_embd, nt, dst);
        }
    }

    if (ggml_kperf_trace(GGML_KPERF_QWEN4_HC_FUSE)) {
        GGML_LOG_INFO("QWEN4_HC_PRE_HIT %s hc=%lld tokens=%lld pfq8=%d actq8=%d decq8=%d\n",
                dst->name, (long long) hc, (long long) nt, y_pf != nullptr, y_act != nullptr, y_dec != nullptr);
    }

    // On gfx1103, 32 led the 32/64/128 thread scan at width 2048, saving 0.07 ms/token on top of hc_keep.
    constexpr int cols = 4 * WARP_SIZE;
    static_assert(cols % QK8_1 == 0, "each wave must write whole decode blocks");
    const dim3 grid((unsigned) nt, 1, 1);
    if (nt == 1 && !y_act && !y_pf && n_embd > 0 && n_embd % cols == 0 && n_embd / cols <= 65535 &&
            ggml_kperf_on(GGML_KPERF_QWEN4_HC_COLS)) {
        const dim3 split(1, (unsigned) (n_embd / cols), 1);
        if (y_dec) {
            qwen4_hc_pre_q8<false, false, true, true><<<split, WARP_SIZE, 0, ctx.stream()>>>(
                (const float *) x->data, (const float *) gate->data, (float *) dst->data, nullptr, nullptr, y_dec, n_embd, hc, nt, scale);
        } else {
            qwen4_hc_pre_q8<false, false, false, true><<<split, WARP_SIZE, 0, ctx.stream()>>>(
                (const float *) x->data, (const float *) gate->data, (float *) dst->data, nullptr, nullptr, nullptr, n_embd, hc, nt, scale);
        }
        if (ggml_kperf_trace(GGML_KPERF_QWEN4_HC_COLS)) {
            GGML_LOG_INFO("QWEN4_HC_COLS_HIT groups=%u decq8=%d\n", split.y, y_dec != nullptr);
        }
    } else if (y_act != nullptr) {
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
// 2b. qwen4.hc_up_pre: fused hc_*_up (Q8_0 MMQ [n_lo, hc*n_embd]) + DSV4_HC_PRE(gated) + pfq8/actq8 Q8_1 copies
//
// Eliminates writing and re-reading the [hc*n_embd, T] F32 gate tensor (~21.5 GB per 4096 tokens on Qwen4).
// Tile: 128 embd channels (= 1 block_q8_1_mmq = 512B coalesced burst) x 32 tokens, 8 warps (nwr=8, nwc=1, 16x32 per warp, NJ=2).
// LDS: 27,648 bytes (27 KiB -> 4 blocks/WGP) when pin_y (n_lo == 256, both K stages pinned across all hc streams),
//      23,040 bytes when !pin_y (general n_lo % 256 == 0).
// Grid swizzle (G adjacent ie tiles x jt tiles per group) streams wider contiguous DDR5 bursts of x while keeping G*139 KB of w_up in L2.
// Sync note: arithmetic order mirrors mmq_dense_pipe_compute() in mmq-dense-pipe.cuh (K in blocks of 32, int32->float magic subtraction)
// and qwen4_hc_pre_q8() above (fmaf over ih=0..hc-1, scale*sum, pfq8/actq8). Keep all three in sync and verify with hip-qwen4-hc-ple.
// Note: in a 40-layer Qwen4 prefill ubatch, 79 of 80 marked HC blocks hit this kernel; the 80th (blk.39 FFN) runs on n_outputs (1 < 64)
// tokens after final-layer output slicing and falls through to qwen4_hc_pre_q8.
//

// qwen4.hc_up_occ (pin_y only): occ is a bit mask of the parts below; the entry runs all of them (qwen4_hc_up_occ_all), 0 is the kernel
// without the entry. Each part only changes register allocation, the time a load is issued, or where a read-only word is read from:
// the same statements run on the same words in the same order.
//   QWEN4_HCUP_LB6      __launch_bounds__(256, 6): at most 160 VGPRs, so 3 blocks of 8 warps per WGP instead of 2 (168 VGPRs before)
//   QWEN4_HCUP_NORM_LDS inline_norm: the block's w_norm slice (hc x 128 floats) and the inv_rms of its tokens (32 x hc) are read into
//                       shared memory at block start instead of global loads after the barrier of every ih
//   QWEN4_HCUP_PF_W     the stage-0 w_up loads of the next ih are issued before the stage-1 products (into the then dead xq/xd)
//   QWEN4_HCUP_PF_X     the x loads of the next ih are issued before the sigmoid loop (into the then dead xr)
//   QWEN4_HCUP_RFL      the warp index through readfirstlane: wave-uniform address terms in scalar registers
//   QWEN4_HCUP_FMA      qwen4.hc_up_fma: float(C)*dA as fma(as_float(C), dA, -1.5*2^23*dA) (see qwen4_hc_down_q8_kernel)
enum : int { QWEN4_HCUP_LB6 = 1, QWEN4_HCUP_NORM_LDS = 2, QWEN4_HCUP_PF_W = 4, QWEN4_HCUP_PF_X = 8, QWEN4_HCUP_RFL = 16, QWEN4_HCUP_FMA = 32 };
constexpr int qwen4_hc_up_occ_all = QWEN4_HCUP_LB6 | QWEN4_HCUP_NORM_LDS | QWEN4_HCUP_PF_W | QWEN4_HCUP_PF_X | QWEN4_HCUP_RFL;

template <bool pin_y, bool pfq8, bool actq8, bool inline_norm = false, int occ = 0>
__launch_bounds__(256, (occ & QWEN4_HCUP_LB6) ? 6 : 4)
static __global__ void qwen4_hc_up_pre_q8(
        const char * __restrict__ w_up,
        const int * __restrict__ y_lo,
        const float * __restrict__ x,
        const float * __restrict__ w_norm,
        const float * __restrict__ inv_rms,
        float * __restrict__ dst,
        block_q8_1_mmq * __restrict__ y_pf,
        block_q8_1_mmq * __restrict__ y_act,
        const int64_t n_embd,
        const int64_t hc,
        const int64_t n_tokens,
        const int     stride_row_x,
        const int     ns,
        const float   scale) {
#if defined(AMD_WMMA_AVAILABLE) && defined(RDNA3)
    using namespace ggml_cuda_mma;
    typedef tile<16,  8, int, DATA_LAYOUT_I_MAJOR_MIRRORED> tile_A;
    typedef tile<16,  8, int, DATA_LAYOUT_I_MAJOR_MIRRORED> tile_B;
    typedef tile<16, 16, int, DATA_LAYOUT_J_MAJOR>          tile_C;
    static_assert(occ == 0 || pin_y, "qwen4_hc_up_pre_q8: occ needs pin_y");
    constexpr bool  norm_lds  = inline_norm && (occ & QWEN4_HCUP_NORM_LDS);
    constexpr bool  pf_w      = (occ & QWEN4_HCUP_PF_W) != 0;
    constexpr bool  pf_x      = (occ & QWEN4_HCUP_PF_X) != 0;
    constexpr bool  fma_c     = (occ & QWEN4_HCUP_FMA) != 0;

    constexpr int   I         = 128;
    constexpr int   J         = 32;
    constexpr int   NJ        = J / tile_C::J; // 2
    constexpr int   xs_stride = 36;            // 32 qs ints + 4 float scales
    constexpr int   ys_stride = MMQ_TILE_Y_K;  // 4 float scales + 32 qs ints (36)
    constexpr int   sm_stride = 132;           // 128 floats + 4 float pad (16-byte aligned for float4)
    constexpr int   magic_i   = 0x4B400000;
    constexpr float magic_f   = 12582912.0f;

    const int     ie      = blockIdx.z * gridDim.x + blockIdx.x;
    const int     jt      = blockIdx.y;
    if (ie >= (int) (n_embd / I)) {
        return;
    }
    const int     col_low = jt * J;
    const int     j_sup   = min(J, (int) (n_tokens - col_low));
    const int     e0      = ie * I;
    const int64_t n_embd4 = n_embd / 4;
    const int64_t e0_4    = e0 / 4;

    const int w    = (occ & QWEN4_HCUP_RFL) ? __builtin_amdgcn_readfirstlane((int) threadIdx.y) : (int) threadIdx.y; // 0..7 (= wr)
    const int lane = threadIdx.x; // 0..31
    const int t    = w * 32 + lane;

    extern __shared__ int qwen4_hc_up_pre_smem[];
    int * ys0     = qwen4_hc_up_pre_smem;
    int * ys1     = ys0 + J * ys_stride;
    int * scratch = pin_y ? (ys1 + J * ys_stride) : ys1; // 4608 ints = 18,432 bytes (>= 32*132 floats = 16,896 bytes)
    float * sm    = (float *) scratch;
    // norm_lds: hc x 128 floats of w_norm (float4 aligned: the area starts at 27,648 bytes), then inv_rms of the 32 tokens x hc
    float * s_wn  = (float *) (scratch + 4608);
    float * s_rms = s_wn + hc * I;

    const int * yt = y_lo + (size_t) col_low * ys_stride;

    auto load_ys_to_smem = [&](int * __restrict__ ys_dst, const int s) {
        const int2 * ys_src = (const int2 *) (yt + (size_t) s * n_tokens * ys_stride);
        int2 * ys_d2 = (int2 *) ys_dst;
        ys_d2[t]       = ys_src[t];
        ys_d2[256 + t] = ys_src[256 + t];
        if (t < 64) {
            ys_d2[512 + t] = ys_src[512 + t];
        }
    };

    if constexpr (pin_y) {
        load_ys_to_smem(ys0, 0);
        load_ys_to_smem(ys1, 1);
    }

    const uint32_t o_xq = (w * stride_row_x + lane / QI8_0) * sizeof(block_q8_0) + offsetof(block_q8_0, qs) + (lane % QI8_0) * sizeof(int);
    const uint32_t o_xd = ((t / 4) * stride_row_x + t % 4) * sizeof(block_q8_0) + offsetof(block_q8_0, d);

    auto load_xs_regs = [&](int xq[16], half xd[2], const int row0, const int s) {
        const char * xs_base = w_up + (size_t) s * 4 * sizeof(block_q8_0);
#pragma unroll
        for (int p = 0; p < 16; ++p) {
            const char * xp = xs_base + (size_t) (row0 + p * 8) * stride_row_x * sizeof(block_q8_0);
            xq[p] = get_int_b2(xp + o_xq, 0);
        }
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const char * xp = xs_base + (size_t) (row0 + p * 64) * stride_row_x * sizeof(block_q8_0);
            xd[p] = *(const half *) (xp + o_xd);
        }
    };

    auto store_xs_smem = [&](const int xq[16], const half xd[2], int * __restrict__ xs_dst) {
#pragma unroll
        for (int p = 0; p < 16; ++p) {
            xs_dst[(p * 8 + w) * xs_stride + lane] = xq[p];
        }
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int e = p * 256 + t;
            ((float *) xs_dst)[(e / 4) * xs_stride + 32 + e % 4] = __half2float(xd[p]);
        }
    };

    // fma_c: the C start value in 8 registers for the whole kernel (opaque, so it is not copied in again for each block of 32)
    [[maybe_unused]] int c0[tile_C::ne];
    if constexpr (fma_c) {
#pragma unroll
        for (int l = 0; l < tile_C::ne; ++l) {
            c0[l] = magic_i;
            asm volatile("" : "+v"(c0[l]));
        }
    }

    auto compute_stage = [&](const int * __restrict__ xs_cur, const int * __restrict__ ys_cur, float gate_acc[NJ * tile_C::ne]) {
        const float * xf = (const float *) xs_cur;
        const float * yf = (const float *) ys_cur;
#pragma unroll 1
        for (int k01 = 0; k01 < MMQ_TILE_NE_K; k01 += QI8_0) {
            tile_A A;
            load_ldmatrix(A, xs_cur + (w * tile_A::I) * xs_stride + k01, xs_stride);
            float dA[tile_C::ne];
            [[maybe_unused]] float mdA[tile_C::ne];
#pragma unroll
            for (int l = 0; l < tile_C::ne; ++l) {
                dA[l] = xf[(w * tile_A::I + tile_C::get_i(l)) * xs_stride + 32 + k01 / QI8_0];
                if constexpr (fma_c) {
                    mdA[l] = -magic_f * dA[l];
                }
            }
#pragma unroll
            for (int jj = 0; jj < NJ; ++jj) {
                const int j0 = jj * tile_C::J;
                tile_B B;
                load_ldmatrix(B, ys_cur + j0 * ys_stride + 4 + k01, ys_stride);
                const float dB = yf[(j0 + tile_C::get_j(0)) * ys_stride + k01 / QI8_1];

                tile_C C;
#pragma unroll
                for (int l = 0; l < tile_C::ne; ++l) {
                    C.x[l] = fma_c ? c0[l] : magic_i;
                }
                mma(C, A, B);
#pragma unroll
                for (int l = 0; l < tile_C::ne; ++l) {
                    if constexpr (fma_c) {
                        const float cA = fmaf(__int_as_float(C.x[l]), dA[l], mdA[l]);
                        gate_acc[jj * tile_C::ne + l] = fmaf(cA, dB, gate_acc[jj * tile_C::ne + l]);
                    } else {
                        const float c = __int_as_float(C.x[l]) - magic_f;
                        gate_acc[jj * tile_C::ne + l] += c * dA[l] * dB;
                    }
                }
            }
        }
    };

    const float4 * x4   = (const float4 *) x;
    float4 *       dst4 = (float4 *) dst;

    float mixed_acc[NJ * tile_C::ne] = { 0.0f };
    int   xq[16];
    half  xd[2];
    float4 xr[4];

    // pf_x: the x loads of the loop below, issued one ih earlier
    auto load_x_regs = [&](const int ih) {
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int tl = p * 8 + w;
            if (tl < j_sup) {
                const int64_t x_idx4 = ((int64_t) (col_low + tl) * hc + ih) * n_embd4 + e0_4 + lane;
                xr[p] = x4[x_idx4];
            } else {
                xr[p] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
        }
    };

    if constexpr (norm_lds) {
        // the same words as the global reads of the epilogue below; tokens past j_sup are not read (their slots are never used)
        for (int i = t; i < (int) hc * (I / 4); i += 256) {
            ((float4 *) s_wn)[i] = ((const float4 *) w_norm)[(i / (I / 4)) * n_embd4 + e0_4 + i % (I / 4)];
        }
        for (int i = t; i < J * (int) hc; i += 256) {
            if (i / (int) hc < j_sup) {
                s_rms[i] = inv_rms[(int64_t) col_low * hc + i];
            }
        }
    }
    if constexpr (pf_w) {
        load_xs_regs(xq, xd, e0, 0);
    }
    if constexpr (pf_x) {
        load_x_regs(0);
    }

    for (int ih = 0; ih < (int) hc; ++ih) {
        const int row0 = ih * (int) n_embd + e0;
        float gate_acc[NJ * tile_C::ne] = { 0.0f };

        if constexpr (pin_y) {
            if constexpr (!pf_w) {
                load_xs_regs(xq, xd, row0, 0);
            }
            // Issue coalesced float4 x[ih] loads before stage 0 so DDR5 latency overlaps with BOTH WMMA stages!
            if constexpr (!pf_x) {
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const int tl = p * 8 + w;
                    if (tl < j_sup) {
                        const int64_t x_idx4 = ((int64_t) (col_low + tl) * hc + ih) * n_embd4 + e0_4 + lane;
                        xr[p] = x4[x_idx4];
                    } else {
                        xr[p] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    }
                }
            }
            if (ih > 0) {
                __syncthreads();
            }
            store_xs_smem(xq, xd, scratch);
            __syncthreads();
            load_xs_regs(xq, xd, row0, 1);
            compute_stage(scratch, ys0, gate_acc);
            __syncthreads();
            store_xs_smem(xq, xd, scratch);
            __syncthreads();
            if constexpr (pf_w) {
                // xq/xd are free after the store: the next stage-0 loads run during the stage-1 products
                if (ih + 1 < (int) hc) {
                    load_xs_regs(xq, xd, row0 + (int) n_embd, 0);
                }
            }
            compute_stage(scratch, ys1, gate_acc);
        } else {
            for (int s = 0; s < ns; ++s) {
                load_xs_regs(xq, xd, row0, s);
                int2 yv0, yv1, yv2;
                const int2 * ys_src = (const int2 *) (yt + (size_t) s * n_tokens * ys_stride);
                yv0 = ys_src[t];
                yv1 = ys_src[256 + t];
                if (t < 64) {
                    yv2 = ys_src[512 + t];
                }
                if (s == 0) {
#pragma unroll
                    for (int p = 0; p < 4; ++p) {
                        const int tl = p * 8 + w;
                        if (tl < j_sup) {
                            const int64_t x_idx4 = ((int64_t) (col_low + tl) * hc + ih) * n_embd4 + e0_4 + lane;
                            xr[p] = x4[x_idx4];
                        } else {
                            xr[p] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                        }
                    }
                }
                if (s > 0 || ih > 0) {
                    __syncthreads();
                }
                store_xs_smem(xq, xd, scratch);
                int2 * ys_d2 = (int2 *) ys0;
                ys_d2[t]       = yv0;
                ys_d2[256 + t] = yv1;
                if (t < 64) {
                    ys_d2[512 + t] = yv2;
                }
                __syncthreads();
                compute_stage(scratch, ys0, gate_acc);
            }
        }

        __syncthreads();
        if constexpr (inline_norm) {
            // Exact 2-mul order matching qwen4_hc_post_norm_q8 lines 106-110: (scale * res_v) * w_norm (0-ULP).
            const float4 w4 = norm_lds ? ((const float4 *) s_wn)[ih * (I / 4) + lane] : ((const float4 *) w_norm)[ih * n_embd4 + e0_4 + lane];
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                const int tl = p * 8 + w;
                float4 xv = xr[p];
                if (tl < j_sup) {
                    const float sc = norm_lds ? s_rms[tl * (int) hc + ih] : inv_rms[(int64_t) (col_low + tl) * hc + ih];
                    xv.x = (sc * xv.x) * w4.x;
                    xv.y = (sc * xv.y) * w4.y;
                    xv.z = (sc * xv.z) * w4.z;
                    xv.w = (sc * xv.w) * w4.w;
                }
                ((float4 *) (sm + tl * sm_stride))[lane] = xv;
            }
        } else {
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                const int tl = p * 8 + w;
                ((float4 *) (sm + tl * sm_stride))[lane] = xr[p];
            }
        }
        if constexpr (pf_x) {
            // xr is free after the store: the next x loads run during the sigmoid loop
            if (ih + 1 < (int) hc) {
                load_x_regs(ih + 1);
            }
        }
        __syncthreads();

#pragma unroll
        for (int jj = 0; jj < NJ; ++jj) {
#pragma unroll
            for (int l = 0; l < tile_C::ne; ++l) {
                const int tl = jj * tile_C::J + tile_C::get_j(l);
                const int ei = w * tile_A::I + tile_C::get_i(l);
                const float xv = sm[tl * sm_stride + ei];
                mixed_acc[jj * tile_C::ne + l] = fmaf(xv, 1.0f / (1.0f + expf(-gate_acc[jj * tile_C::ne + l])), mixed_acc[jj * tile_C::ne + l]);
            }
        }
    }

    __syncthreads();
#pragma unroll
    for (int jj = 0; jj < NJ; ++jj) {
#pragma unroll
        for (int l = 0; l < tile_C::ne; ++l) {
            const int tl = jj * tile_C::J + tile_C::get_j(l);
            const int ei = w * tile_A::I + tile_C::get_i(l);
            sm[tl * sm_stride + ei] = scale * mixed_acc[jj * tile_C::ne + l];
        }
    }
    __syncthreads();

#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const int tl = p * 8 + w;
        if (tl < j_sup) {
            const int64_t it = col_low + tl;
            const float4 out = ((const float4 *) (sm + tl * sm_stride))[lane];
            dst4[it * n_embd4 + e0_4 + lane] = out;
            if constexpr (actq8) {
                const int64_t ib  = (int64_t) ie * n_tokens + it;
                const int64_t ibs = it * (n_embd / QK8_1_MMQ) + ie;
                q35moe_actq8_store(out, pfq8 ? y_pf : nullptr, ib, y_act, ibs, lane * 4);
            } else if constexpr (pfq8) {
                const int64_t ib = (int64_t) ie * n_tokens + it;
                q35moe_pfq8_store(out, y_pf, ib, lane * 4);
            }
        }
    }
#else
    GGML_UNUSED_VARS(w_up, y_lo, x, w_norm, inv_rms, dst, y_pf, y_act, n_embd, hc, n_tokens, stride_row_x, ns, scale);
    NO_DEVICE_CODE;
#endif // defined(AMD_WMMA_AVAILABLE) && defined(RDNA3)
}

// Shared eligibility check for MUL_MAT(w_up, lo) -> [view/noop] -> DSV4_HC_PRE(gated).
// Returns index k of the DSV4_HC_PRE node if fusable, else -1.
static int qwen4_hc_up_pre_match(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, const int i) {
    ggml_tensor * gate = cgraph->nodes[i];
    if (gate->op != GGML_OP_MUL_MAT || !ggml_kperf_on(GGML_KPERF_QWEN4_HC_UP_PRE) || !qwen4_hc_device(ctx)) {
        return -1;
    }
    if (ggml_q35moe_fuse_entry(gate) != GGML_KPERF_QWEN4_HC_UP_PRE) {
        return -1;
    }
    if ((gate->flags & GGML_TENSOR_FLAG_OUTPUT) || gate->view_src != nullptr || q35moe_use_count(cgraph, gate) != 1) {
        return -1;
    }
    const ggml_tensor * w_up = gate->src[0];
    const ggml_tensor * lo   = gate->src[1];
    if (w_up == nullptr || lo == nullptr || w_up->type != GGML_TYPE_Q8_0 || lo->type != GGML_TYPE_F32 || gate->type != GGML_TYPE_F32) {
        return -1;
    }
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    const int64_t n_lo = w_up->ne[0];
    const int64_t nt   = lo->ne[1];
    if (nt < q35moe_pfq8_min_tokens || n_lo <= 0 || n_lo % QK8_1_MMQ != 0 || !ggml_cuda_should_use_mmq(w_up->type, cc, nt, 0)) {
        return -1;
    }
    const ggml_prec prec1 = ggml_prec_get_src(gate, 1);
    if (w_up->view_src != nullptr || !ggml_is_contiguous(w_up) || w_up->ne[2] != 1 || w_up->ne[3] != 1 ||
            !ggml_is_contiguous(lo) || lo->ne[0] != n_lo || lo->ne[2] != 1 || lo->ne[3] != 1 ||
            (prec1 != GGML_PREC_UNDEFINED && prec1 != GGML_PREC_Q8)) {
        return -1;
    }
    if (ggml_backend_buffer_get_usage(w_up->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE || qwen4_q8::packed(w_up)) {
        return -1;
    }

    // Find the downstream DSV4_HC_PRE(gated) separated only by view/noop nodes (reshapes of xn and gate).
    int k = i + 1;
    const int k_max = std::min(cgraph->n_nodes, i + 8);
    while (k < k_max && ggml_cuda_is_view_or_noop(cgraph->nodes[k])) {
        ++k;
    }
    if (k >= k_max) {
        return -1;
    }
    ggml_tensor * dst = cgraph->nodes[k];
    if (dst->op != GGML_OP_DSV4_HC_PRE || ggml_get_op_params_i32(dst, 1) == 0) {
        return -1;
    }
    const ggml_tensor * x       = dst->src[0];
    const ggml_tensor * gate_3d = dst->src[1];
    if (x == nullptr || gate_3d == nullptr || x->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return -1;
    }
    if (gate_3d->op != GGML_OP_RESHAPE || gate_3d->view_src != gate || gate_3d->view_offs != 0 ||
            (gate_3d->flags & GGML_TENSOR_FLAG_OUTPUT) || q35moe_use_count(cgraph, gate_3d) != 1) {
        return -1;
    }
    const int64_t n_embd = x->ne[0];
    const int64_t hc     = x->ne[1];
    if (n_embd <= 0 || n_embd % 128 != 0 || hc < 1 || x->ne[2] != nt || x->ne[3] != 1 ||
            w_up->ne[1] != hc * n_embd || !ggml_are_same_shape(x, gate_3d) ||
            dst->ne[0] != n_embd || dst->ne[1] != nt || dst->ne[2] != 1 || dst->ne[3] != 1 ||
            !ggml_is_contiguous(x) || !ggml_is_contiguous(dst) ||
            !q35moe_pfq8_aligned(x->data) || !q35moe_pfq8_aligned(dst->data) ||
            !q35moe_disjoint(dst, x, false)) {
        return -1;
    }
    const int64_t n_ie      = n_embd / 128;
    const int64_t n_jt      = (nt + 31) / 32;
    const size_t ie_w_bytes = (size_t) hc * 128 * (size_t) (n_lo / QK8_0) * sizeof(block_q8_0);
    const int64_t G         = std::max<int64_t>(1, std::min<int64_t>(n_ie, (int64_t) ((600 * 1024) / std::max<size_t>(1, ie_w_bytes))));
    const int64_t n_ig      = (n_ie + G - 1) / G;
    if (n_jt > 65535 || n_ig > 65535) {
        return -1;
    }
    return k;
}

// Match MUL_MAT(w_up, lo) -> [view/noop] -> DSV4_HC_PRE(gated) in prompt ubatches (>= 64 tokens).
// Returns nodes_to_skip (> 0) if fused, else 0.
static int qwen4_hc_up_pre_try(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, const int i) {
    const int k = qwen4_hc_up_pre_match(ctx, cgraph, i);
    if (k < 0) {
        return 0;
    }
    ggml_tensor *       gate   = cgraph->nodes[i];
    const ggml_tensor * w_up   = gate->src[0];
    const ggml_tensor * lo     = gate->src[1];
    ggml_tensor *       dst    = cgraph->nodes[k];
    const ggml_tensor * x      = dst->src[0];
    const int64_t       n_lo   = w_up->ne[0];
    const int64_t       nt     = lo->ne[1];
    const int64_t       n_embd = x->ne[0];
    const int64_t       hc     = x->ne[1];

    const int64_t n_ie      = n_embd / 128;
    const int64_t n_jt      = (nt + 31) / 32;
    // Keep G adjacent ie tiles of w_up within ~600 KiB (< 1/3 of 2 MiB L2) while widening contiguous DDR5 bursts of x.
    const size_t ie_w_bytes = (size_t) hc * 128 * (size_t) (n_lo / QK8_0) * sizeof(block_q8_0);
    const int64_t G         = std::max<int64_t>(1, std::min<int64_t>(n_ie, (int64_t) ((600 * 1024) / std::max<size_t>(1, ie_w_bytes))));
    const int64_t n_ig      = (n_ie + G - 1) / G;

    // Consume deferred inv_rms from qwen4_hc_post_norm_q8 (qwen4.hc_post_nof32) if present for this x (xn).
    ggml_cuda_qwen4_hc_rms & hr = ctx.qwen4_hc_rms;
    const bool x_matches_hr = (x == hr.mul) || (x->view_src == hr.mul && x->view_offs == 0);
    const bool use_inline_norm = hr.valid && x_matches_hr && hr.hc == hc && hr.n_tokens == nt;
    if (hr.valid && (gate == hr.pre_gate || x_matches_hr)) {
        if (!use_inline_norm || !hr.mm_down_done) {
            GGML_ABORT("qwen4.hc_post_nof32: hc_up_pre %s failed to consume deferred inv_rms cleanly (inline=%d mm_down_done=%d)",
                gate->name, (int) use_inline_norm, (int) hr.mm_down_done);
        }
    }
    const float * x_src_ptr = use_inline_norm ? (const float *) hr.post_lo : (const float *) x->data;
    const float * w_n_ptr   = use_inline_norm ? (const float *) hr.w_lo    : nullptr;
    const float * rms_ptr   = use_inline_norm ? (const float *) hr.ptr     : nullptr;
    if (use_inline_norm) {
        hr.valid        = false;
        hr.mul          = nullptr;
        hr.mm_down      = nullptr;
        hr.pre_gate     = nullptr;
        hr.mm_down_done = false;
        hr.n_taken_graph++;
    }

    // Consume pre-quantized SiLU(scale * lo) Q8_1(D4) copy from qwen4_hc_down_q8_try (qwen4.hc_down_q8) if present.
    ggml_cuda_qwen4_hc_lo & hl = ctx.qwen4_hc_lo;
    const bool use_hc_lo = hl.valid && hl.gate == gate && hl.silu == lo && hl.n_lo == n_lo && hl.n_tokens == nt;
    if (hl.valid && !use_hc_lo) {
        GGML_ABORT("qwen4.hc_down_q8: hc_up_pre %s failed to consume deferred lo Q8_1 cleanly (gate_match=%d silu_match=%d)",
            gate->name, (int) (hl.gate == gate), (int) (hl.silu == lo));
    }
    ggml_cuda_pool_alloc<char> y_lo_q8_pool;
    const int * y_lo_ptr = nullptr;
    if (use_hc_lo) {
        y_lo_ptr     = (const int *) hl.q8;
        hl.valid     = false;
        hl.silu      = nullptr;
        hl.gate      = nullptr;
        hl.n_taken_graph++;
    } else {
        // Quantize lo [n_lo, nt] -> MMQ Q8_1 (D4) in pool buffer before writing dst (lo may alias dst via gallocr).
        const size_t nbytes_y_q8 = (size_t) nt * (n_lo / QK8_1_MMQ) * sizeof(block_q8_1_mmq) + 32 * sizeof(block_q8_1_mmq);
        y_lo_q8_pool.alloc(ctx.pool(), nbytes_y_q8);
        const int64_t s11 = lo->nb[1] / ggml_type_size(lo->type);
        const int64_t s12 = lo->nb[2] / ggml_type_size(lo->type);
        const int64_t s13 = lo->nb[3] / ggml_type_size(lo->type);
        quantize_mmq_q8_1_cuda((const float *) lo->data, nullptr, y_lo_q8_pool.ptr, GGML_TYPE_Q8_0,
                n_lo, s11, s12, s13, n_lo, nt, 1, 1, ctx.stream());
        y_lo_ptr = (const int *) y_lo_q8_pool.ptr;
    }

    const float scale = ggml_get_op_params_f32(dst, 0);
    block_q8_1_mmq * y_pf  = nullptr;
    block_q8_1_mmq * y_act = nullptr;
    if (ggml_kperf_on(GGML_KPERF_QWEN35MOE_PFQ8)) {
        const ggml_tensor * src1 = qwen4_hc_pfq8_consumer(cgraph, k + 1, dst, true);
        if (src1 == dst) {
            y_pf = q35moe_pfq8_keep(ctx, dst, dst);
        }
    }
    y_act = q35moe_actq8_keep(ctx, cgraph, k + 1, dst);

    if (ggml_kperf_trace(GGML_KPERF_QWEN4_HC_UP_PRE)) {
        GGML_LOG_INFO("QWEN4_HC_UP_PRE_HIT %s k=%lld embd=%lld hc=%lld tokens=%lld pfq8=%d actq8=%d inorm=%d loq8=%d\n",
                dst->name, (long long) n_lo, (long long) n_embd, (long long) hc, (long long) nt,
                y_pf != nullptr, y_act != nullptr, use_inline_norm, use_hc_lo);
    }

    const int ns           = (int) (n_lo / 128);
    const int stride_row_x = (int) (w_up->nb[1] / ggml_type_size(w_up->type));
    const dim3 grid((unsigned) G, (unsigned) n_jt, (unsigned) n_ig);
    const dim3 block(32, 8, 1);
    const bool pin_y = (ns == 2);
    const size_t smem = (size_t) ((pin_y ? 2 : 1) * 32 * MMQ_TILE_Y_K + 128 * 36) * sizeof(int);
    // qwen4.hc_up_occ: pin_y only; the shared memory of the inline_norm operands must fit (hc * 640 bytes more)
    const size_t smem_norm = use_inline_norm ? (size_t) (hc * 128 + 32 * hc) * sizeof(float) : 0;
    const bool   occ_on    = pin_y && ggml_kperf_on(GGML_KPERF_QWEN4_HC_UP_OCC) &&
                             smem + smem_norm <= ggml_cuda_info().devices[ctx.device].smpb;
    const int occ = occ_on ? (use_inline_norm ? qwen4_hc_up_occ_all : (qwen4_hc_up_occ_all & ~QWEN4_HCUP_NORM_LDS)) : 0;
    // qwen4.hc_up_fma: the occ instances with float(C)*dA as one FMA
    const bool fma_c = occ != 0 && ggml_kperf_on(GGML_KPERF_QWEN4_HC_UP_FMA);
    if (fma_c && ggml_kperf_trace(GGML_KPERF_QWEN4_HC_UP_FMA)) {
        GGML_LOG_INFO("QWEN4_HC_UP_FMA_HIT %s\n", dst->name);
    }
    const size_t smem_occ = smem + ((occ & QWEN4_HCUP_NORM_LDS) ? smem_norm : 0);
    if (occ != 0 && ggml_kperf_trace(GGML_KPERF_QWEN4_HC_UP_OCC)) {
        GGML_LOG_INFO("QWEN4_HC_UP_OCC_HIT %s occ=%d inorm=%d smem=%zu\n", dst->name, occ, (int) use_inline_norm, smem_occ);
    }

    auto launch = [&](auto tag_pin, auto tag_inorm, auto tag_occ) {
        constexpr bool P = decltype(tag_pin)::value;
        constexpr bool N = decltype(tag_inorm)::value;
        constexpr int  O = decltype(tag_occ)::value;
        const size_t sm_b = O ? smem_occ : smem;
        if (y_act != nullptr) {
            if (y_pf != nullptr) {
                qwen4_hc_up_pre_q8<P, true, true, N, O><<<grid, block, sm_b, ctx.stream()>>>(
                    (const char *) w_up->data, y_lo_ptr, x_src_ptr, w_n_ptr, rms_ptr, (float *) dst->data,
                    y_pf, y_act, n_embd, hc, nt, stride_row_x, ns, scale);
            } else {
                qwen4_hc_up_pre_q8<P, false, true, N, O><<<grid, block, sm_b, ctx.stream()>>>(
                    (const char *) w_up->data, y_lo_ptr, x_src_ptr, w_n_ptr, rms_ptr, (float *) dst->data,
                    nullptr, y_act, n_embd, hc, nt, stride_row_x, ns, scale);
            }
        } else if (y_pf != nullptr) {
            qwen4_hc_up_pre_q8<P, true, false, N, O><<<grid, block, sm_b, ctx.stream()>>>(
                (const char *) w_up->data, y_lo_ptr, x_src_ptr, w_n_ptr, rms_ptr, (float *) dst->data,
                y_pf, nullptr, n_embd, hc, nt, stride_row_x, ns, scale);
        } else {
            qwen4_hc_up_pre_q8<P, false, false, N, O><<<grid, block, sm_b, ctx.stream()>>>(
                (const char *) w_up->data, y_lo_ptr, x_src_ptr, w_n_ptr, rms_ptr, (float *) dst->data,
                nullptr, nullptr, n_embd, hc, nt, stride_row_x, ns, scale);
        }
    };
    using O0 = std::integral_constant<int, 0>;
    using OA = std::integral_constant<int, qwen4_hc_up_occ_all>;
    using OB = std::integral_constant<int, qwen4_hc_up_occ_all & ~QWEN4_HCUP_NORM_LDS>;
    using OAF = std::integral_constant<int, qwen4_hc_up_occ_all | QWEN4_HCUP_FMA>;
    using OBF = std::integral_constant<int, (qwen4_hc_up_occ_all & ~QWEN4_HCUP_NORM_LDS) | QWEN4_HCUP_FMA>;
    using T1 = std::true_type;
    using F0 = std::false_type;
    if (pin_y) {
        if (use_inline_norm) { if (fma_c) { launch(T1{}, T1{}, OAF{}); } else if (occ) { launch(T1{}, T1{}, OA{}); } else { launch(T1{}, T1{}, O0{}); } }
        else                 { if (fma_c) { launch(T1{}, F0{}, OBF{}); } else if (occ) { launch(T1{}, F0{}, OB{}); } else { launch(T1{}, F0{}, O0{}); } }
    } else {
        if (use_inline_norm) { launch(F0{}, T1{}, O0{});  }
        else                 { launch(F0{}, F0{}, O0{}); }
    }
    CUDA_CHECK(cudaGetLastError());
    return k - i;
}

//
// qwen4.hc_lo: keep the entire scale output, including the inject suffix. Only the Q8_1 copy has a padded stride.
template <bool four>
static __global__ void qwen4_hc_lo(const float * down, float * scaled, float * lo, block_q8_1 * y,
        int n_lo, int hc, float scale, float bias) {
    if constexpr (four) {
        down   += blockIdx.y * (n_lo + hc);
        scaled += blockIdx.y * (n_lo + hc);
        lo     += blockIdx.y * n_lo;
        y      += blockIdx.y * (GGML_PAD(n_lo, MATRIX_ROW_PADDING) / QK8_1);
    }
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int col = 4 * tid;
    float4 a = make_float4(0, 0, 0, 0);
    if (col < n_lo) {
        const float4 x = ((const float4 *) down)[tid];
        const float4 s = make_float4(scale*x.x + bias, scale*x.y + bias, scale*x.z + bias, scale*x.w + bias);
        ((float4 *) scaled)[tid] = s;
        a = make_float4(ggml_cuda_op_silu_single(s.x), ggml_cuda_op_silu_single(s.y),
                        ggml_cuda_op_silu_single(s.z), ggml_cuda_op_silu_single(s.w));
        ((float4 *) lo)[tid] = a;
    }
    if (tid < hc) {
        scaled[n_lo + tid] = scale * down[n_lo + tid] + bias;
    }
    q35moe_decq8_store4(a, y, col / QK8_1, (col % QK8_1) / 4);
}

// Decode HC Up + PRE: one or four tokens, with a private padded Lo per token.
constexpr int qwen4_hc_one_k = 256;
constexpr int qwen4_hc_one_e = 2048;
constexpr int qwen4_hc_one_h = 4;
constexpr int qwen4_hc_one_waves = 8;
constexpr int qwen4_hc_lo_stride = GGML_PAD(qwen4_hc_one_k, MATRIX_ROW_PADDING) / QK8_1;
constexpr int qwen4_hc_mix_stride = qwen4_hc_one_e / QK8_1;

// One group owns one Q8_1 block of the mix. Two waves per stream, 16 consecutive gate rows per wave.
__launch_bounds__(qwen4_hc_one_waves * WARP_SIZE, 2)
static __global__ void qwen4_hc_up_one(
        const block_q8_0 * __restrict__ w, const block_q8_1 * __restrict__ lo,
        const float4 * __restrict__ x, float4 * __restrict__ dst, block_q8_1 * __restrict__ y_dec, float scale) {
    constexpr int vdr = VDR_Q8_0_Q8_1_MMVQ;
    constexpr int lanes = QI8_0 / vdr;
    constexpr int blocks = qwen4_hc_one_k / QK8_0;
    constexpr int rows = QK8_1 * qwen4_hc_one_h / qwen4_hc_one_waves;
    static_assert(blocks * lanes == WARP_SIZE && QK8_0 == QK8_1, "one MMVQ tail per lane");
    __shared__ __align__(16) float gate[qwen4_hc_one_h * QK8_1];
    const int lane = threadIdx.x;
    const int base = threadIdx.y * rows;
    const int row = (base / QK8_1) * qwen4_hc_one_e + blockIdx.x * QK8_1 + base % QK8_1;
    const int kb = lane / lanes;
    const int kqs = vdr * (lane % lanes);

    // mmvq_q8_0_row_unroll4 at K=256: just the tail, then mmvq_dpp_reduce_sum32 (xor 16, 8, 4, 2, 1).
    float dots[rows];
#pragma unroll
    for (int r = 0; r < rows; ++r) {
        float dot = 0.0f;
        dot += vec_dot_q8_0_q8_1(w, lo + kb, (row + r) * blocks + kb, kqs);
        dots[r] = q35moe_dec_reduce<WARP_SIZE, true>(dot);
    }
    if (lane == 0) {
#pragma unroll
        for (int r = 0; r < rows; ++r) {
            gate[base + r] = dots[r];
        }
    }
    __syncthreads();

    if (threadIdx.y == 0 && lane < QK8_1 / 4) {
        const int col4 = blockIdx.x * (QK8_1 / 4) + lane;
        float4 sum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
        for (int ih = 0; ih < qwen4_hc_one_h; ++ih) {
            const float4 xv = x[ih * (qwen4_hc_one_e / 4) + col4];
            const float4 gv = ((const float4 *) gate)[ih * (QK8_1 / 4) + lane];
            sum.x = fmaf(xv.x, 1.0f / (1.0f + expf(-gv.x)), sum.x);
            sum.y = fmaf(xv.y, 1.0f / (1.0f + expf(-gv.y)), sum.y);
            sum.z = fmaf(xv.z, 1.0f / (1.0f + expf(-gv.z)), sum.z);
            sum.w = fmaf(xv.w, 1.0f / (1.0f + expf(-gv.w)), sum.w);
        }
        const float4 out = make_float4(scale * sum.x, scale * sum.y, scale * sum.z, scale * sum.w);
        dst[col4] = out;
        if (y_dec) {
            q35moe_decq8_store4(out, y_dec, blockIdx.x, lane);
        }
    }
}

// Eight lanes mix one Q8_1 block in the stream order of qwen4_hc_pre_q8.
static __device__ __forceinline__ void qwen4_hc_up_mix(const float4 * x, const float4 * gate, float4 * dst,
        block_q8_1 * y_dec, float scale, int it, int lane) {
    const int col4 = blockIdx.x * (QK8_1 / 4) + lane;
    float4 sum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
    for (int ih = 0; ih < qwen4_hc_one_h; ++ih) {
        const float4 xv = x[(it * qwen4_hc_one_h + ih) * (qwen4_hc_one_e / 4) + col4];
        const float4 gv = gate[ih * (QK8_1 / 4) + lane];
        sum.x = fmaf(xv.x, 1.0f / (1.0f + expf(-gv.x)), sum.x);
        sum.y = fmaf(xv.y, 1.0f / (1.0f + expf(-gv.y)), sum.y);
        sum.z = fmaf(xv.z, 1.0f / (1.0f + expf(-gv.z)), sum.z);
        sum.w = fmaf(xv.w, 1.0f / (1.0f + expf(-gv.w)), sum.w);
    }
    const float4 out = make_float4(scale * sum.x, scale * sum.y, scale * sum.z, scale * sum.w);
    dst[it * (qwen4_hc_one_e / 4) + col4] = out;
    if (y_dec) {
        q35moe_decq8_store4(out, y_dec, it * qwen4_hc_mix_stride + blockIdx.x, lane);
    }
}

// Four-column MMVQ at K=256: one weight fragment per lane and row, shared by all four tokens.
__launch_bounds__(qwen4_hc_one_waves * WARP_SIZE, 2)
static __global__ void qwen4_hc_up_four(
        const block_q8_0 * __restrict__ w, const block_q8_1 * __restrict__ lo,
        const float4 * __restrict__ x, float4 * __restrict__ dst, block_q8_1 * __restrict__ y_dec, float scale) {
    constexpr int tokens = 4;
    constexpr int vdr = VDR_Q8_0_Q8_1_MMVQ;
    constexpr int lanes = QI8_0 / vdr;
    constexpr int blocks = qwen4_hc_one_k / QK8_0;
    constexpr int rows = QK8_1 * qwen4_hc_one_h / qwen4_hc_one_waves;
    constexpr int lanes_mix = QK8_1 / 4;
    static_assert(blocks * lanes == WARP_SIZE && QK8_0 == QK8_1 && vdr == 2, "one MMVQ fragment per lane");
    static_assert(rows == 16 && lanes_mix * tokens == WARP_SIZE, "two waves per stream, one wave for PRE");
    __shared__ float4 gate[tokens][qwen4_hc_one_h * lanes_mix];
    const int lane = threadIdx.x;
    const int base = threadIdx.y * rows;
    const int row = (base / QK8_1) * qwen4_hc_one_e + blockIdx.x * QK8_1 + base % QK8_1;
    const int kb = lane / lanes;
    const int offset = vdr * (lane % lanes) * sizeof(int);
    int input[tokens][vdr];
    float scales[tokens];
#pragma unroll
    for (int it = 0; it < tokens; ++it) {
        const auto & a = lo[it * qwen4_hc_lo_stride + kb];
        __builtin_memcpy(input[it], (const char *) a.qs + offset, sizeof(input[it]));
        scales[it] = __low2float(a.ds);
    }

    // Stage four rows at a time so the wave need not keep all 64 sums live.
#pragma unroll 1
    for (int r = 0; r < rows; r += 4) {
        float dots[tokens][4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const auto & b = w[(row + r + j) * blocks + kb];
            int weights[vdr];
            __builtin_memcpy(weights, (const char *) b.qs + offset, sizeof(weights));
            const float d = (float) b.d;
#pragma unroll
            for (int it = 0; it < tokens; ++it) {
                float dot = 0.0f;
                dot += vec_dot_q8_0_q8_1_impl<float, vdr>(weights, input[it], d, scales[it]);
                dots[it][j] = q35moe_dec_reduce<WARP_SIZE, true>(dot);
            }
        }
        if (lane == 0) {
#pragma unroll
            for (int it = 0; it < tokens; ++it) {
                gate[it][(base + r) / 4] = make_float4(dots[it][0], dots[it][1], dots[it][2], dots[it][3]);
            }
        }
    }
    __syncthreads();

    if (threadIdx.y == 0) {
        const int it = lane / lanes_mix;
        qwen4_hc_up_mix(x, gate[it], dst, y_dec, scale, it, lane % lanes_mix);
    }
}

static bool qwen4_hc_up_mmvq(ggml_backend_cuda_context & ctx, const ggml_tensor * gate) {
    const ggml_tensor * w  = gate->src[0];
    const ggml_tensor * lo = gate->src[1];
    const int cc        = ggml_cuda_info().devices[ctx.device].cc;
    const ggml_prec src = ggml_prec_get_src(gate, 1);
    const ggml_prec acc = ggml_prec_get_acc(gate);
    return !w->view_src && ggml_is_matrix(w) && ggml_is_contiguous(w) && qwen35_weight_on_device(ctx.device, w) &&
           w->ne[0] == qwen4_hc_one_k && w->ne[1] == qwen4_hc_one_e * qwen4_hc_one_h && ggml_cuda_should_use_mmvq(w->type, cc, lo->ne[1]) &&
           !ggml_cuda_should_use_mmq_few(w, lo, nullptr, cc) && !ggml_qwen4_ordered(gate) && gate->op_params[1] == GGML_HINT_NONE &&
           (src == GGML_PREC_UNDEFINED || src == GGML_PREC_Q8) && (acc == GGML_PREC_UNDEFINED || acc == GGML_PREC_F32) &&
           gate->type == GGML_TYPE_F32 && !gate->view_src && !gate->src[2] && ggml_is_matrix(gate) && ggml_is_contiguous(gate) &&
           gate->ne[0] == w->ne[1] && gate->ne[1] == lo->ne[1] && gate->data && q35moe_disjoint(gate, lo, false);
}

// The packed Lo match already checked the product marks, MMVQ, the SiLU and gate compute flags and the stream.
static int qwen4_hc_up_decode_match(ggml_backend_cuda_context & ctx, const ggml_cgraph * graph, int i, int k) {
    const ggml_tensor * sc   = graph->nodes[i];
    const ggml_tensor * gate = graph->nodes[k];
    const ggml_tensor * w    = gate->src[0];
    const ggml_tensor * lo   = gate->src[1];
    const int64_t nt = lo->ne[1];
    constexpr size_t bytes = (qwen4_hc_mix_stride + qwen4_hc_lo_stride) * sizeof(block_q8_1);
    static_assert(4 * bytes <= ggml_cuda_decq8::size, "space for four mix rows and four private Lo rows");
    static_assert(qwen4_hc_one_e % MATRIX_ROW_PADDING == 0 && qwen4_hc_mix_stride * sizeof(block_q8_1) % 16 == 0,
                  "the private Lo starts at an aligned boundary after the last mix block");
    if (!ctx.decq8.ptr || !q35moe_lf_aligned(ctx.decq8.ptr) || ctx.qwen4_hc_rms.valid || ctx.qwen4_hc_lo.valid ||
            !(sc->flags & GGML_TENSOR_FLAG_COMPUTE) || !(sc->src[0]->flags & GGML_TENSOR_FLAG_COMPUTE) ||
            (nt != 1 && nt != 4) || (size_t) nt > ggml_cuda_decq8::size / bytes || qwen4_q8::packed(w)) {
        return -1;
    }
    int p = k + 1;
    while (p < graph->n_nodes && ggml_cuda_is_view_or_noop(graph->nodes[p])) {
        ++p;
    }
    if (p == graph->n_nodes) {
        return -1;
    }
    const ggml_tensor * dst = graph->nodes[p];
    const ggml_tensor * x = dst->src[0];
    const ggml_tensor * rsh = dst->src[1];
    if (!(dst->flags & GGML_TENSOR_FLAG_COMPUTE) || dst->op != GGML_OP_DSV4_HC_PRE || ggml_get_op_params_i32(dst, 1) != 1 ||
            dst->view_src || dst->src[2] || !ggml_is_matrix(dst) || dst->ne[0] != qwen4_hc_one_e || dst->ne[1] != nt ||
            !x || x->ne[0] != qwen4_hc_one_e || x->ne[1] != qwen4_hc_one_h || x->ne[2] != nt || x->ne[3] != 1 ||
            !rsh || rsh->op != GGML_OP_RESHAPE || rsh->src[0] != gate || rsh->view_src != gate || rsh->view_offs ||
            rsh->data != gate->data || !ggml_are_same_shape(rsh, x) || !q35moe_read_only_by(graph, gate, rsh) ||
            !q35moe_read_only_by(graph, rsh, dst)) {
        return -1;
    }
    const auto buft = w->buffer->buft;
    for (const ggml_tensor * t : { w, gate, rsh, x, dst, lo, sc }) {
        const auto buf = t->view_src ? t->view_src->buffer : t->buffer;
        if (!buf || buf->buft != buft || !t->data || (t != w && t->type != GGML_TYPE_F32) ||
                !ggml_is_contiguous(t) || !q35moe_lf_aligned(t->data)) {
            return -1;
        }
    }
    for (const ggml_tensor * out : { sc, lo, gate, dst }) {
        if (!q35moe_disjoint(out, x, false) || !q35moe_disjoint(out, w, false)) {
            return -1;
        }
    }
    return q35moe_disjoint(dst, gate, false) ? p : -1;
}

static int qwen4_hc_lo_try(ggml_backend_cuda_context & ctx, const ggml_cgraph * graph, int i) {
    if (!ggml_kperf_on(GGML_KPERF_QWEN4_HC_LO) || !ggml_kperf_on(GGML_KPERF_QWEN35MOE_DECQ8) || !qwen4_hc_device(ctx)) {
        return 0;
    }
    const ggml_tensor * sc = graph->nodes[i];
    const ggml_tensor * mm = sc->src[0];
    if (!mm || mm->op != GGML_OP_MUL_MAT || ggml_q35moe_fuse_entry(mm) != GGML_KPERF_QWEN4_HC_DOWN_Q8 ||
            !mm->src[0] || mm->src[0]->type != GGML_TYPE_Q8_0 || !ggml_is_matrix(sc) || !ggml_are_same_shape(mm, sc)) {
        return 0;
    }
    const bool four = sc->ne[1] == 4;
    if (four) {
        if (!ggml_kperf_on(GGML_KPERF_QWEN4_HC_LO_FEW) || sc->ne[0] != qwen4_hc_one_k + qwen4_hc_one_h ||
                mm->src[0]->ne[0] != qwen4_hc_one_e * qwen4_hc_one_h ||
                !(sc->flags & GGML_TENSOR_FLAG_COMPUTE) || !(mm->flags & GGML_TENSOR_FLAG_COMPUTE)) {
            return 0;
        }
    } else if (!ggml_is_vector(sc)) {
        return 0;
    }
    int j = i + 1;
    while (j < graph->n_nodes && ggml_cuda_is_view_or_noop(graph->nodes[j])) {
        ++j;
    }
    if (j >= graph->n_nodes) {
        return 0;
    }
    const ggml_tensor * lo = graph->nodes[j];
    const ggml_tensor * view = lo->src[0];
    if (!(lo->flags & GGML_TENSOR_FLAG_COMPUTE) || lo->op != GGML_OP_UNARY || ggml_get_unary_op(lo) != GGML_UNARY_OP_SILU ||
            !view || view->op != GGML_OP_VIEW || view->view_src != sc || view->view_offs != 0 || view->data != sc->data ||
            view->type != GGML_TYPE_F32 || view->nb[0] != sizeof(float) || !ggml_is_matrix(lo) || lo->ne[1] != sc->ne[1] ||
            !ggml_are_same_shape(view, lo) || (four && (view->src[0] != sc || view->nb[1] != sc->nb[1]))) {
        return 0;
    }
    int k = j + 1;
    while (k < graph->n_nodes && ggml_cuda_is_view_or_noop(graph->nodes[k])) {
        ++k;
    }
    if (k >= graph->n_nodes) {
        return 0;
    }
    const ggml_tensor * gate = graph->nodes[k];
    if (!(gate->flags & GGML_TENSOR_FLAG_COMPUTE) || gate->op != GGML_OP_MUL_MAT || gate->src[1] != lo ||
            ggml_q35moe_fuse_entry(gate) != GGML_KPERF_QWEN4_HC_UP_PRE || !gate->src[0] || gate->src[0]->type != GGML_TYPE_Q8_0 ||
            q35moe_decq8_consumer(graph, k, lo) != lo) {
        return 0;
    }
    for (const ggml_tensor * t : { mm, sc, lo }) {
        if (t->type != GGML_TYPE_F32 || !t->data || t->view_src || !ggml_is_contiguous(t) || !q35moe_lf_aligned(t->data)) {
            return 0;
        }
    }
    const int64_t n_lo = lo->ne[0];
    const int64_t hc = sc->ne[0] - n_lo;
    constexpr int64_t capacity = ggml_cuda_decq8::size / sizeof(block_q8_1) * QK8_1;
    if (n_lo <= 0 || n_lo > capacity || n_lo % QK8_1 || hc < 1 || hc > WARP_SIZE ||
            !q35moe_disjoint(sc, mm, true) || !q35moe_disjoint(lo, sc, false) || !q35moe_disjoint(lo, mm, false)) {
        return 0;
    }
    const bool up = ggml_kperf_on(GGML_KPERF_QWEN4_HC_UP_ONE);
    const bool mmvq = (four || up) && n_lo == qwen4_hc_one_k && hc == qwen4_hc_one_h && qwen4_hc_up_mmvq(ctx, gate);
    // Lo packing alone also requires the next product to consume exactly these four contiguous rows.
    if (four && (!mmvq || q35moe_use_count(graph, lo) != 1)) {
        return 0;
    }
    const bool fuse = up && mmvq && (!four || (ggml_kperf_on(GGML_KPERF_QWEN4_HC_UP_FEW) && ggml_kperf_on(GGML_KPERF_HIP_MMVQ_RDNA3)));
    int pre = fuse ? qwen4_hc_up_decode_match(ctx, graph, i, k) : -1;
    block_q8_1 * y_dec = nullptr;
    if (pre >= 0 && q35moe_decq8_rows(graph, pre + 1, graph->nodes[pre])) {
        const ggml_tensor * dst = graph->nodes[pre];
        y_dec = q35moe_decq8_keep(ctx, dst, qwen4_hc_one_e, lo->ne[1], dst);
        if (!y_dec) {
            pre = -1;
        }
    }
    block_q8_1 * y = nullptr;
    if (pre >= 0) {
        // All groups read all padded Lo rows. Only the mix at the front of decq8 can be published to the graph.
        y = (block_q8_1 *) ctx.decq8.ptr + lo->ne[1] * qwen4_hc_mix_stride;
    } else {
        y = q35moe_decq8_keep(ctx, lo, n_lo, lo->ne[1], lo, true);
        if (!y) {
            return 0;
        }
    }
    if (ggml_kperf_trace(four ? GGML_KPERF_QWEN4_HC_LO_FEW : GGML_KPERF_QWEN4_HC_LO)) {
        GGML_LOG_INFO("QWEN4_HC_LO_HIT nlo=%lld hc=%lld decq8=1%s\n", (long long) n_lo, (long long) hc, four ? " tokens=4" : "");
    }
    static_assert(MATRIX_ROW_PADDING % (4 * WARP_SIZE) == 0, "whole waves");
    const int groups = GGML_PAD(n_lo, MATRIX_ROW_PADDING) / (4 * WARP_SIZE);
    auto kernel = four ? qwen4_hc_lo<true> : qwen4_hc_lo<false>;
    kernel<<<dim3(groups, four ? 4 : 1), WARP_SIZE, 0, ctx.stream()>>>((const float *) mm->data, (float *) sc->data, (float *) lo->data,
            y, n_lo, hc, ggml_get_op_params_f32(sc, 0), ggml_get_op_params_f32(sc, 1));
    if (pre >= 0) {
        CUDA_CHECK(cudaGetLastError());
        const ggml_tensor * dst = graph->nodes[pre];
        const dim3 threads(WARP_SIZE, qwen4_hc_one_waves);
        auto up_kernel = four ? qwen4_hc_up_four : qwen4_hc_up_one;
        up_kernel<<<qwen4_hc_mix_stride, threads, 0, ctx.stream()>>>(
                (const block_q8_0 *) gate->src[0]->data, y, (const float4 *) dst->src[0]->data,
                (float4 *) dst->data, y_dec, ggml_get_op_params_f32(dst, 0));
        CUDA_CHECK(cudaGetLastError());
        if (ggml_kperf_trace(four ? GGML_KPERF_QWEN4_HC_UP_FEW : GGML_KPERF_QWEN4_HC_UP_ONE)) {
            GGML_LOG_INFO("%s decq8=%d\n", four ? "QWEN4_HC_UP_FEW_HIT" : "QWEN4_HC_UP_ONE_HIT", y_dec != nullptr);
        }
        return pre - i;
    }
    return j - i;
}

// 2c. qwen4.hc_down_q8: I=64 x J=128 Q8_0 MMQ for hc_*_down_inject + scale + SiLU + Q8_1(D4)
//     straight into ctx.qwen4_hc_lo.q8 for qwen4_hc_up_pre_q8.
//
// Swizzled grid (G, n_lo/64, n_jg) runs all 4 I-tiles (rows 0..63, 64..127, 128..191, 192..255+hc)
// of each G=2 group of 128-token J-tiles concurrently so W stays L2-warm across adjacent J-tiles while
// all 4 I-tiles share xn Q8_1 in L2, eliminates the 5th 4/64 tail tile (-20% blocks) via 8-warp-parallel
// inject on the last I-tile (1 MMA col-tile per warp, 0% idle warps), and writes Q8_1(D4) directly in
// the epilogue (disjoint 64-row halves of each 128-elem block_q8_1_mmq), eliminating SCALE + SILU + quantize_mmq_q8_1.
// LDS: xs (80*36 ints = 11,520 B) + ys (128*36 ints = 18,432 B) = 29,952 B (< 32 KiB -> 2 blocks/CU).
// Sync note: arithmetic order mirrors mmq_dense_pipe_compute() (K in 128-elem stages / 32-elem Q8_0 blocks,
// int32->float magic subtraction), scale.cu (scale * x), unary.cu (ggml_cuda_op_silu_single), and q35moe_pfq8_store.
//

// qwen4.hc_down_split (split = true): the inject rows get their own blocks after all row tiles or at the end of each J group.
// The adjacent layout counts inject as the last row tile of each group. A row-tile block then has
// no inject work (the last row tile was 25% longer than the others) and the kernel fits in 160 VGPRs (211 with the inject MMA in the
// loop of the row tiles), so __launch_bounds__(256, 6) gives 3 blocks of 8 warps per WGP instead of 2. Each output keeps its accumulator, K order and
// statements: the same bits. G_lin and n_ib_lin are only read with split.
// qwen4.hc_down_fma (fma_c = true): float(C)*dA is fma(as_float(C), dA, -1.5*2^23*dA) as in hip.mmq_dense_fma: one rounding of the same exact
// value, 2 VALU per value and block of 32 instead of 3 (1.5*2^23*dA is exact in F32 for the half scales of Q8_0). The same bits for finite
// scales: a zero product can change its sign, which the sums (from +0) do not keep.
// Specialize only the four-stream split FMA path. Each step keeps the original K order.
template <bool split = false, bool fma_c = false, bool lean = false>
__launch_bounds__(256, split ? 6 : 4)
static __global__ void qwen4_hc_down_q8_kernel(
        const char * __restrict__ w_di,
        const int * __restrict__ y_xn,
        float * __restrict__ dst_sc,
        block_q8_1_mmq * __restrict__ y_lo_q8,
        const int64_t n_lo,
        const int64_t hc,
        const int64_t n_tokens,
        const int     stride_row_x,
        const int     ns,
        const int     n_jt,
        const float   scale_hc,
        const int     G_lin,
        const int     n_ib_lin) {
#if defined(AMD_WMMA_AVAILABLE) && defined(RDNA3)
    using namespace ggml_cuda_mma;
    typedef tile<16,  8, int, DATA_LAYOUT_I_MAJOR_MIRRORED> tile_A;
    typedef tile<16,  8, int, DATA_LAYOUT_I_MAJOR_MIRRORED> tile_B;
    typedef tile<16, 16, int, DATA_LAYOUT_J_MAJOR>          tile_C;

    constexpr int   nwr       = 4;
    constexpr int   nwc       = 2;
    constexpr int   I         = 16 * nwr;          // 64 rows per block
    constexpr int   J         = 128;               // 128 tokens per block
    constexpr int   JW        = J / nwc;           // 64 tokens per col-warp
    constexpr int   NJ        = JW / tile_C::J;    // 4 MMA col tiles per warp
    constexpr int   xs_stride = 36;                // 32 qs ints + 4 float scales
    constexpr int   ys_stride = MMQ_TILE_Y_K;      // 4 float scales + 32 qs ints (36)
    constexpr int   sm_stride = 68;                // 64 floats + 4 float pad (16B aligned)
    constexpr int   magic_i   = 0x4B400000;
    constexpr float magic_f   = 12582912.0f;

    static_assert(!lean || (split && fma_c));
    constexpr int inject = lean ? 2 : tile_C::ne; // Rows 2*l + lane/16 below four.
    int  jt, ib;
    bool do_inj, do_lo = true;
    if constexpr (split) {
        const int n_main = G_lin * n_ib_lin * ((n_jt + G_lin - 1) / G_lin);
        const int b      = blockIdx.x;
        if (b < n_main) {
            const int rem = b % (G_lin * n_ib_lin);
            ib = rem / G_lin;
            jt = (b / (G_lin * n_ib_lin)) * G_lin + rem % G_lin;
            if constexpr (lean) {
                do_lo = ib < (int) (n_lo / I);
            }
        } else {
            ib    = n_ib_lin;
            jt    = b - n_main;
            do_lo = false;
        }
        if (jt >= n_jt) {
            return;
        }
        do_inj = !do_lo;
    } else {
        jt = blockIdx.z * gridDim.x + blockIdx.x;
        ib = blockIdx.y;               // 0 .. n_lo/64 - 1
        if (jt >= n_jt) {
            return;
        }
        do_inj = (ib == (int) gridDim.y - 1);
    }
    const int  row0    = ib * I;
    const int  col_low = jt * J;
    const int  j_sup   = min(J, (int) (n_tokens - col_low));

    const int w    = threadIdx.y;                  // 0..7
    const int wr   = w % nwr;                      // 0..3
    const int wc   = w / nwr;                      // 0..1
    const int lane = threadIdx.x;                  // 0..31
    const int t    = w * 32 + lane;

    extern __shared__ int qwen4_hc_down_smem[];
    int   * xs = qwen4_hc_down_smem;               // 80 * 36 ints = 11,520 B (64 lo + 16 padded inj)
    int   * ys = xs + 80 * xs_stride;              // 128 * 36 ints = 18,432 B
    float * sm = (float *) qwen4_hc_down_smem;     // epilogue: 64 * 68 floats = 17,408 B (<= 29,952 B)

    if (do_inj) {
        // Zero only padding rows [hc, 16) and synchronize before stage 0 writes [0, hc) (no LDS WAW race).
        for (int i = (int) hc * xs_stride + t; i < 16 * xs_stride; i += 256) {
            xs[I * xs_stride + i] = 0;
        }
        __syncthreads();
    }

    // 32-bit unaligned load helper (1 global_load_dword on RDNA3 instead of 2 ushorts).
    auto load_i32_u = [](const char * p) -> int {
        int v;
        __builtin_memcpy(&v, p, sizeof(int));
        return v;
    };

    const uint32_t o_xq = (w * stride_row_x + lane / QI8_0) * sizeof(block_q8_0) + offsetof(block_q8_0, qs) + (lane % QI8_0) * sizeof(int);
    const uint32_t o_xd = ((t / 4) * stride_row_x + t % 4) * sizeof(block_q8_0) + offsetof(block_q8_0, d);

    constexpr int total_y_i2 = J * (ys_stride / 2); // 2304 int2s = 9 per thread
    constexpr int ny_regs    = total_y_i2 / 256;    // 9
    static_assert(total_y_i2 % 256 == 0, "y tile");
    const int valid_y_i2 = j_sup * (ys_stride / 2);
    const bool full_j    = (j_sup == J);

    struct stage_regs {
        int  xq[8];      // 64 rows / 8 warps = 8 ints/thread
        half xd;         // 64*4 / 256 = 1 half/thread
        int  inj_q[2];   // up to 16 inject rows * 32 / 256 = 2 ints/thread
        half inj_d;      // up to 16 inject rows * 4 <= 64 < 256
        int2 yv[ny_regs];
    };

    auto load_stage = [&](stage_regs & r, const int s) {
        const char * xs_base = w_di + (size_t) s * 4 * sizeof(block_q8_0);
        if (do_lo) {
#pragma unroll
            for (int p = 0; p < 8; ++p) {
                const char * xp = xs_base + (size_t) (row0 + p * 8) * stride_row_x * sizeof(block_q8_0);
                r.xq[p] = load_i32_u(xp + o_xq);
            }
            {
                const char * xp = xs_base + (size_t) row0 * stride_row_x * sizeof(block_q8_0);
                r.xd = *(const half *) (xp + o_xd);
            }
        }
        if (do_inj) {
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int idx = p * 256 + t;
                if (idx < (int) hc * 32) {
                    const int ri = idx >> 5;
                    const int cl = idx & 31;
                    const char * xp = xs_base + ((size_t) (n_lo + ri) * stride_row_x + cl / QI8_0) * sizeof(block_q8_0) +
                                      offsetof(block_q8_0, qs) + (cl % QI8_0) * sizeof(int);
                    r.inj_q[p] = load_i32_u(xp);
                }
            }
            if (t < (int) hc * 4) {
                const int ri = t >> 2;
                const int cb = t & 3;
                const char * xp = xs_base + ((size_t) (n_lo + ri) * stride_row_x + cb) * sizeof(block_q8_0) + offsetof(block_q8_0, d);
                r.inj_d = *(const half *) xp;
            }
        }
        const int2 * ys_src = (const int2 *) (y_xn + ((size_t) s * n_tokens + col_low) * ys_stride);
        if (full_j) {
#pragma unroll
            for (int p = 0; p < ny_regs; ++p) {
                r.yv[p] = ys_src[p * 256 + t];
            }
        } else {
#pragma unroll
            for (int p = 0; p < ny_regs; ++p) {
                const int i = p * 256 + t;
                r.yv[p] = (i < valid_y_i2) ? ys_src[i] : make_int2(0, 0);
            }
        }
    };

    // Only a split main block can reuse the idle inject slab for scale pairs.
    static_assert(2 * I * 4 <= 16 * xs_stride);
    float2 * das = (float2 *) (xs + I * xs_stride);
    auto store_stage = [&](const stage_regs & r) {
        if (do_lo) {
#pragma unroll
            for (int p = 0; p < 8; ++p) {
                xs[(p * 8 + w) * xs_stride + lane] = r.xq[p];
            }
            if constexpr (lean) {
                const float d = __half2float(r.xd);
                das[t] = make_float2(d, -magic_f * d);
            } else {
                ((float *) xs)[(t / 4) * xs_stride + 32 + t % 4] = __half2float(r.xd);
            }
        }
        if (do_inj) {
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int idx = p * 256 + t;
                if (idx < (int) hc * 32) {
                    const int ri = idx >> 5;
                    const int cl = idx & 31;
                    xs[(I + ri) * xs_stride + cl] = r.inj_q[p];
                }
            }
            if (t < (int) hc * 4) {
                const int ri = t >> 2;
                const int cb = t & 3;
                ((float *) xs)[(I + ri) * xs_stride + 32 + cb] = __half2float(r.inj_d);
            }
        }
        int2 * ys_d2 = (int2 *) ys;
#pragma unroll
        for (int p = 0; p < ny_regs; ++p) {
            ys_d2[p * 256 + t] = r.yv[p];
        }
    };

    int magic[tile_C::ne];
    if constexpr (lean) {
#pragma unroll
        for (int l = 0; l < tile_C::ne; ++l) {
            magic[l] = magic_i;
            asm volatile("" : "+v"(magic[l]));
        }
    }
    float sum[NJ * tile_C::ne]  = { 0.0f };
    float sum_inj[inject]   = { 0.0f }; // 8-warp-parallel inject: warp w computes cols [w*16 .. w*16+15]!
    stage_regs r;
    load_stage(r, 0);

    for (int s = 0; s < ns; ++s) {
        if (s > 0) {
            __syncthreads();
        }
        store_stage(r);
        __syncthreads();
        if (s + 1 < ns) {
            load_stage(r, s + 1);
        }

        const float * xf = (const float *) xs;
        const float * yf = (const float *) ys;
#pragma unroll 1
        for (int k01 = 0; k01 < MMQ_TILE_NE_K; k01 += QI8_0) {
          if (do_lo) {
            tile_A A;
            load_ldmatrix(A, xs + (wr * tile_A::I) * xs_stride + k01, xs_stride);
            float dA[tile_C::ne];
            [[maybe_unused]] float mdA[tile_C::ne];
#pragma unroll
            for (int l = 0; l < tile_C::ne; ++l) {
                const int row = wr * tile_A::I + tile_C::get_i(l);
                if constexpr (lean) {
                    const float2 dm = das[row * 4 + k01 / QI8_0];
                    dA[l] = dm.x;
                    mdA[l] = dm.y;
                } else {
                    dA[l] = xf[row * xs_stride + 32 + k01 / QI8_0];
                    if constexpr (fma_c) {
                        mdA[l] = -magic_f * dA[l];
                    }
                }
            }
#pragma unroll
            for (int jj = 0; jj < NJ; ++jj) {
                const int j0 = wc * JW + jj * tile_C::J;
                tile_B B;
                load_ldmatrix(B, ys + j0 * ys_stride + 4 + k01, ys_stride);
                const float dB = yf[(j0 + tile_C::get_j(0)) * ys_stride + k01 / QI8_1];

                tile_C C;
#pragma unroll
                for (int l = 0; l < tile_C::ne; ++l) {
                    C.x[l] = lean ? magic[l] : magic_i;
                }
                mma(C, A, B);
#pragma unroll
                for (int l = 0; l < tile_C::ne; ++l) {
                    if constexpr (fma_c) {
                        const float cA = fmaf(__int_as_float(C.x[l]), dA[l], mdA[l]);
                        sum[jj * tile_C::ne + l] = fmaf(cA, dB, sum[jj * tile_C::ne + l]);
                    } else {
                        const float c = __int_as_float(C.x[l]) - magic_f;
                        sum[jj * tile_C::ne + l] += c * dA[l] * dB;
                    }
                }
            }
          }
            // All 8 warps compute 1 inject MMA tile (16 cols each = 128 cols total, 0% idle warps!).
            if (do_inj) {
                tile_A Ai;
                load_ldmatrix(Ai, xs + I * xs_stride + k01, xs_stride);
                float dAi[inject];
#pragma unroll
                for (int l = 0; l < inject; ++l) {
                    dAi[l] = xf[(I + tile_C::get_i(l)) * xs_stride + 32 + k01 / QI8_0];
                }
                const int j0_i = w * tile_C::J;
                tile_B Bi;
                load_ldmatrix(Bi, ys + j0_i * ys_stride + 4 + k01, ys_stride);
                const float dBi = yf[(j0_i + tile_C::get_j(0)) * ys_stride + k01 / QI8_1];

                tile_C Ci;
#pragma unroll
                for (int l = 0; l < tile_C::ne; ++l) {
                    Ci.x[l] = magic_i;
                }
                mma(Ci, Ai, Bi);
#pragma unroll
                for (int l = 0; l < inject; ++l) {
                    if constexpr (fma_c) {
                        const float cA = fmaf(__int_as_float(Ci.x[l]), dAi[l], -magic_f * dAi[l]);
                        sum_inj[l] = fmaf(cA, dBi, sum_inj[l]);
                    } else {
                        const float c = __int_as_float(Ci.x[l]) - magic_f;
                        sum_inj[l] += c * dAi[l] * dBi;
                    }
                }
            }
        }
    }

    // Write scaled inject rows [n_lo .. n_lo + hc) directly into dst_sc (all 8 warps in parallel).
    if (do_inj) {
        const int64_t stride_sc = n_lo + hc;
#pragma unroll
        for (int l = 0; l < inject; ++l) {
            const int tl = w * tile_C::J + tile_C::get_j(l);
            const int ri = tile_C::get_i(l);
            if (tl < j_sup && ri < (int) hc) {
                dst_sc[(int64_t) (col_low + tl) * stride_sc + n_lo + ri] = scale_hc * sum_inj[l];
            }
        }
    }
    if (!do_lo) {
        return;
    }

    // Epilogue: emit 64 lo rows into their disjoint 64-element half (iqs_base = 0 or 64) of block_q8_1_mmq
    // in two 64-token batches (each batch = 64*68 floats = 17,408 B in sm).
    const int64_t hh       = ib >> 1;          // 0 or 1 (which 128-elem Q8_1 block)
    const int     iqs_base = (ib & 1) * 64;    // 0 (d4[0..1], qs[0..63]) or 64 (d4[2..3], qs[64..127])
    const int     half_w   = lane >> 4;        // 0 or 1 (2 tokens per warp)
    const int     lane16   = lane & 15;        // 0..15 -> 16 float4s = 64 floats per token

#pragma unroll
    for (int jb = 0; jb < 2; ++jb) {
        const int j_off = jb * JW;
        const int j_cnt = min(JW, max(0, j_sup - j_off));
        if (j_cnt == 0) {
            break;
        }
        __syncthreads();
        if (wc == jb) {
#pragma unroll
            for (int jj = 0; jj < NJ; ++jj) {
#pragma unroll
                for (int l = 0; l < tile_C::ne; ++l) {
                    const int tl_loc = jj * tile_C::J + tile_C::get_j(l);
                    const int ei     = wr * tile_A::I + tile_C::get_i(l);
                    if (tl_loc < j_cnt) {
                        sm[tl_loc * sm_stride + ei] = ggml_cuda_op_silu_single(scale_hc * sum[jj * tile_C::ne + l]);
                    }
                }
            }
        }
        __syncthreads();
        for (int tl_base = w * 2; tl_base < j_cnt; tl_base += 16) {
            const int    tl_loc = tl_base + half_w;
            const bool   valid  = tl_loc < j_cnt;
            const float4 out    = valid ? ((const float4 *) (sm + tl_loc * sm_stride))[lane16] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);

            float amax = fmaxf(fmaxf(fabsf(out.x), fabsf(out.y)), fmaxf(fabsf(out.z), fabsf(out.w)));
#pragma unroll
            for (int offset = 32 / 8; offset > 0; offset >>= 1) {
                amax = fmaxf(amax, __shfl_xor(amax, offset, WARP_SIZE));
            }
            if (valid) {
                const float d_inv = 127.0f / amax;
                char4 q;
                q.x = roundf(out.x * d_inv);
                q.y = roundf(out.y * d_inv);
                q.z = roundf(out.z * d_inv);
                q.w = roundf(out.w * d_inv);
                const float   d   = 1.0f / d_inv;
                const int64_t ibq = hh * n_tokens + (col_low + j_off + tl_loc);
                const int     iqs = iqs_base + lane16 * 4;
                ((char4 *) y_lo_q8[ibq].qs)[iqs / 4] = q;
                if (iqs % 32 == 0) {
                    y_lo_q8[ibq].d4[iqs / 32] = d;
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(w_di, y_xn, dst_sc, y_lo_q8, n_lo, hc, n_tokens, stride_row_x, ns, n_jt, scale_hc, G_lin, n_ib_lin);
    NO_DEVICE_CODE;
#endif // defined(AMD_WMMA_AVAILABLE) && defined(RDNA3)
}

static block_q8_1_mmq * qwen4_hc_lo_keep(
        ggml_backend_cuda_context & ctx, const ggml_tensor * silu, const ggml_tensor * gate,
        const int64_t n_lo, const int64_t nt) {
    ggml_cuda_qwen4_hc_lo & hl = ctx.qwen4_hc_lo;
    GGML_ASSERT(!hl.valid && "qwen4.hc_down_q8: previous unwritten lo Q8_1 was never consumed");
    // Match qwen4_hc_up_pre_try padding (+ 32 blocks for unguarded J=32 tail load in qwen4_hc_up_pre_q8).
    const size_t need = (size_t) nt * (size_t) (n_lo / QK8_1_MMQ) * sizeof(block_q8_1_mmq) + 32 * sizeof(block_q8_1_mmq);
    if (need > hl.size) {
        if (hl.q8 != nullptr) {
            CUDA_CHECK(cudaStreamSynchronize(ctx.stream()));
            CUDA_CHECK(cudaFree(hl.q8));
            hl.q8   = nullptr;
            hl.size = 0;
        }
        const size_t alloc_sz = GGML_PAD(need, 4096);
        CUDA_CHECK(cudaMalloc(&hl.q8, alloc_sz));
        hl.size = alloc_sz;
    }
    hl.valid    = true;
    hl.silu     = silu;
    hl.producer = silu;
    hl.gate     = gate;
    hl.n_lo     = n_lo;
    hl.n_tokens = nt;
    hl.n_made_graph++;
    return (block_q8_1_mmq *) hl.q8;
}

// Match marked MUL_MAT(w_down_inject, xn) -> SCALE(bias==0) -> [views] -> SILU(lo_view) immediately followed
// by a fusable qwen4.hc_up_pre MUL_MAT(w_up, silu) in prompt ubatches (>= 64 tokens).
// Returns nodes_to_skip (> 0, landing on silu so next iteration is gate) if fused, else 0.
static int qwen4_hc_down_q8_try(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, const int i) {
    ggml_tensor * mm_down = cgraph->nodes[i];
    if (mm_down->op != GGML_OP_MUL_MAT || !ggml_kperf_on(GGML_KPERF_QWEN4_HC_DOWN_Q8) || !qwen4_hc_device(ctx) ||
            ctx.qshare.captured || ctx.qwen4_hc_lo.valid) {
        return 0;
    }
    if (ggml_q35moe_fuse_entry(mm_down) != GGML_KPERF_QWEN4_HC_DOWN_Q8) {
        return 0;
    }
    if ((mm_down->flags & GGML_TENSOR_FLAG_OUTPUT) || mm_down->view_src != nullptr || q35moe_use_count(cgraph, mm_down) != 1) {
        return 0;
    }
    const ggml_tensor * w_di = mm_down->src[0];
    const ggml_tensor * xn   = mm_down->src[1];
    if (w_di == nullptr || xn == nullptr || w_di->type != GGML_TYPE_Q8_0 || xn->type != GGML_TYPE_F32 || mm_down->type != GGML_TYPE_F32) {
        return 0;
    }
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    const int64_t K  = w_di->ne[0];
    const int64_t nt = xn->ne[1];
    if (nt < q35moe_pfq8_min_tokens || K <= 0 || K % MMQ_ITER_K != 0 || !ggml_cuda_should_use_mmq(w_di->type, cc, nt, 0)) {
        return 0;
    }
    const ggml_prec prec1 = ggml_prec_get_src(mm_down, 1);
    if (w_di->view_src != nullptr || !ggml_is_contiguous(w_di) || w_di->ne[2] != 1 || w_di->ne[3] != 1 ||
            !ggml_is_contiguous(xn) || xn->ne[0] != K || xn->ne[2] != 1 || xn->ne[3] != 1 ||
            (prec1 != GGML_PREC_UNDEFINED && prec1 != GGML_PREC_Q8) ||
            ggml_backend_buffer_get_usage(w_di->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE || qwen4_q8::packed(w_di)) {
        return 0;
    }

    // Next compute node must be SCALE(mm_down, scale_hc, bias == 0).
    if (i + 1 >= cgraph->n_nodes) {
        return 0;
    }
    ggml_tensor * sc = cgraph->nodes[i + 1];
    if (sc->op != GGML_OP_SCALE || sc->src[0] != mm_down || sc->type != GGML_TYPE_F32 ||
            sc->view_src != nullptr || (sc->flags & GGML_TENSOR_FLAG_OUTPUT) ||
            !ggml_is_contiguous(sc) || ggml_get_op_params_f32(sc, 1) != 0.0f) {
        return 0;
    }

    // Skip view/noop nodes after sc to find SILU(lo_view).
    int k_silu = i + 2;
    const int k_silu_max = std::min(cgraph->n_nodes, i + 8);
    while (k_silu < k_silu_max && ggml_cuda_is_view_or_noop(cgraph->nodes[k_silu])) {
        ++k_silu;
    }
    if (k_silu >= k_silu_max) {
        return 0;
    }
    ggml_tensor * lo_silu = cgraph->nodes[k_silu];
    if (lo_silu->op != GGML_OP_UNARY || ggml_get_unary_op(lo_silu) != GGML_UNARY_OP_SILU ||
            lo_silu->type != GGML_TYPE_F32 || lo_silu->view_src != nullptr ||
            (lo_silu->flags & GGML_TENSOR_FLAG_OUTPUT) || q35moe_use_count(cgraph, lo_silu) != 1) {
        return 0;
    }
    const ggml_tensor * lo_view = lo_silu->src[0];
    if (lo_view == nullptr || lo_view->op != GGML_OP_VIEW || lo_view->view_src != sc || lo_view->view_offs != 0 ||
            (lo_view->flags & GGML_TENSOR_FLAG_OUTPUT) || q35moe_use_count(cgraph, lo_view) != 1 ||
            lo_view->ne[1] != nt || lo_view->ne[2] != 1 || lo_view->ne[3] != 1 || lo_view->nb[1] != sc->nb[1]) {
        return 0;
    }
    const int64_t n_lo = lo_view->ne[0];
    const int64_t hc   = sc->ne[0] - n_lo;
    if (n_lo <= 0 || n_lo % QK8_1_MMQ != 0 || hc < 1 || hc > 16 || sc->ne[1] != nt || sc->ne[2] != 1 || sc->ne[3] != 1) {
        return 0;
    }
    if (!q35moe_disjoint(sc, xn, false)) {
        return 0;
    }

    // Verify EVERY reader of sc in cgraph is either lo_view or a VIEW strictly inside the [n_lo..n_lo+hc) inject slice
    // (because rows [0..n_lo) of sc are NOT materialized in F32).
    for (int u = 0; u < cgraph->n_nodes; ++u) {
        const ggml_tensor * n = cgraph->nodes[u];
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            if (n->src[s] == sc) {
                if (n == lo_view) {
                    continue;
                }
                const bool ok_inj_view = (n->op == GGML_OP_VIEW && n->view_src == sc &&
                        n->view_offs >= (size_t) n_lo * sizeof(float) &&
                        n->ne[0] > 0 && n->ne[0] <= hc &&
                        n->view_offs + (size_t) n->ne[0] * sizeof(float) <= (size_t) (n_lo + hc) * sizeof(float) &&
                        n->ne[1] <= nt && n->ne[2] == 1 && n->ne[3] == 1 && n->nb[1] == sc->nb[1]);
                if (!ok_inj_view) {
                    return 0;
                }
            }
        }
    }

    // Next non-view node after lo_silu MUST be a fusable qwen4.hc_up_pre gate consuming lo_silu.
    int k_gate = k_silu + 1;
    const int k_gate_max = std::min(cgraph->n_nodes, k_silu + 8);
    while (k_gate < k_gate_max && ggml_cuda_is_view_or_noop(cgraph->nodes[k_gate])) {
        ++k_gate;
    }
    if (k_gate >= k_gate_max) {
        return 0;
    }
    const ggml_tensor * gate = cgraph->nodes[k_gate];
    if (gate->op != GGML_OP_MUL_MAT || gate->src[1] != lo_silu || qwen4_hc_up_pre_match(ctx, cgraph, k_gate) < 0) {
        return 0;
    }

    // Guard grid dimension fits uint16_t.
    constexpr int J = 128;
    const int64_t n_ib = n_lo / 64;
    const int64_t n_jt = (nt + J - 1) / J;
    if (n_ib > 65535 || n_jt > 65535) {
        return 0;
    }

    // Consume ctx.qshare.q8 if already produced for xn (e.g. by qwen4_hc_post_norm_q8), else quantize xn into pool.
    const size_t nbytes_xn_q8 = (size_t) nt * (K / QK8_1_MMQ) * sizeof(block_q8_1_mmq) + 32 * sizeof(block_q8_1_mmq);
    ggml_cuda_pool_alloc<char> xn_q8_pool;
    const int * y_xn_ptr = nullptr;
    bool took_pfq8 = false;
    if (ggml_cuda_mul_mat_takes_pfq8(ctx, mm_down) && ctx.qshare.q8.size >= nbytes_xn_q8) {
        ctx.qshare.n_pf_taken++;
        ctx.qshare.n_pf_taken_graph++;
        y_xn_ptr  = (const int *) ctx.qshare.q8.ptr;
        took_pfq8 = true;
    } else {
        // Must never run on unwritten xn from hc_post_nof32 without consuming pfq8.
        if (ctx.qwen4_hc_rms.valid && ctx.qwen4_hc_rms.mm_down == mm_down) {
            return 0;
        }
        xn_q8_pool.alloc(ctx.pool(), nbytes_xn_q8);
        const int64_t s11 = xn->nb[1] / ggml_type_size(xn->type);
        const int64_t s12 = xn->nb[2] / ggml_type_size(xn->type);
        const int64_t s13 = xn->nb[3] / ggml_type_size(xn->type);
        quantize_mmq_q8_1_cuda((const float *) xn->data, nullptr, xn_q8_pool.ptr, GGML_TYPE_Q8_0,
                K, s11, s12, s13, K, nt, 1, 1, ctx.stream());
        y_xn_ptr = (const int *) xn_q8_pool.ptr;
    }

    block_q8_1_mmq * y_lo_q8 = qwen4_hc_lo_keep(ctx, lo_silu, gate, n_lo, nt);

    if (ggml_kperf_trace(GGML_KPERF_QWEN4_HC_DOWN_Q8)) {
        GGML_LOG_INFO("QWEN4_HC_DOWN_Q8_HIT %s k=%lld n_lo=%lld hc=%lld tokens=%lld pfq8=%d\n",
                mm_down->name, (long long) K, (long long) n_lo, (long long) hc, (long long) nt, (int) took_pfq8);
    }

    const int   ns           = (int) (K / 128);
    const int   stride_row_x = (int) (w_di->nb[1] / ggml_type_size(w_di->type));
    const float scale_hc     = ggml_get_op_params_f32(sc, 0);
    // qwen4.hc_down_split: the inject rows in their own blocks, 3 blocks per WGP (G = 2 as before: G = 1 the same, G = 4 slower in situ)
    const bool split = ggml_kperf_on(GGML_KPERF_QWEN4_HC_DOWN_SPLIT);
    if (split && ggml_kperf_trace(GGML_KPERF_QWEN4_HC_DOWN_SPLIT)) {
        GGML_LOG_INFO("QWEN4_HC_DOWN_SPLIT_HIT %s n_jt=%lld n_ib=%lld\n", mm_down->name, (long long) n_jt, (long long) n_ib);
    }
    // Swizzled grid (G, n_ib, n_jg) matching mmq_dense_pipe col_group so G=2 adjacent J-tiles share W
    // while all 4 I-tiles share xn Q8_1 in the 2 MiB L2 cache.
    const int64_t G    = std::min<int64_t>(n_jt, 2);
    const int64_t n_jg = (n_jt + G - 1) / G;
    const dim3  block(32, 8, 1);
    constexpr size_t smem = (size_t) (80 * 36 + J * MMQ_TILE_Y_K) * sizeof(int);

    // qwen4.hc_down_fma: the split kernel with float(C)*dA as one FMA
    const bool fma_c = split && ggml_kperf_on(GGML_KPERF_QWEN4_HC_DOWN_FMA);
    if (fma_c && ggml_kperf_trace(GGML_KPERF_QWEN4_HC_DOWN_FMA)) {
        GGML_LOG_INFO("QWEN4_HC_DOWN_FMA_HIT %s\n", mm_down->name);
    }
    if (split) {
        // The same block count works for both orders. A partial last group has only its valid inject blocks.
        const dim3 grid((unsigned) (G * n_ib * n_jg + n_jt), 1, 1);
        if (fma_c) {
            const bool lean = K == 8192 && n_lo == 256 && hc == 4 && nt <= 2048;
            const bool adjacent = lean && n_jg > 1 && ggml_kperf_on(GGML_KPERF_QWEN4_PP_LAYOUT);
            if (lean && ggml_kperf_trace(GGML_KPERF_QWEN4_HC_DOWN_FMA)) {
                GGML_LOG_INFO("QWEN4_HC_DOWN_LEAN_HIT tokens=%lld\n", (long long) nt);
                if (adjacent) {
                    GGML_LOG_INFO("QWEN4_HC_DOWN_ADJACENT_HIT tokens=%lld\n", (long long) nt);
                }
            }
            const auto kernel = lean ? qwen4_hc_down_q8_kernel<true, true, true> : qwen4_hc_down_q8_kernel<true, true>;
            kernel<<<grid, block, smem, ctx.stream()>>>(
                (const char *) w_di->data, y_xn_ptr, (float *) sc->data, y_lo_q8,
                n_lo, hc, nt, stride_row_x, ns, (int) n_jt, scale_hc, (int) G, (int) n_ib + int(adjacent));
        } else {
            qwen4_hc_down_q8_kernel<true><<<grid, block, smem, ctx.stream()>>>(
                (const char *) w_di->data, y_xn_ptr, (float *) sc->data, y_lo_q8,
                n_lo, hc, nt, stride_row_x, ns, (int) n_jt, scale_hc, (int) G, (int) n_ib);
        }
    } else {
        const dim3 grid((unsigned) G, (unsigned) n_ib, (unsigned) n_jg);
        qwen4_hc_down_q8_kernel<false><<<grid, block, smem, ctx.stream()>>>(
            (const char *) w_di->data, y_xn_ptr, (float *) sc->data, y_lo_q8,
            n_lo, hc, nt, stride_row_x, ns, (int) n_jt, scale_hc, 0, 0);
    }
    CUDA_CHECK(cudaGetLastError());
    return k_silu - i;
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
