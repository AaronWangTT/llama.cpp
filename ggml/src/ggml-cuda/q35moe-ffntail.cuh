#pragma once

#include "ggml-q35moe-ffn.h"

// qwen35moe.ffntail: the end of the MoE feed-forward of a prompt ubatch in one kernel. With the entry on, src/models/qwen35moe.cpp
// builds the shared expert and its gate product before the routed experts, so that these nodes follow each other:
//   MUL(experts, weights), VIEW x n_used, ADD x (n_used - 1)              (the stock fusion moe_weighted_reduction_f32)
//   UNARY sigmoid(g), MUL(shexp, sigmoid), ADD(moe, shexp_gated), ADD(.., residual)
// A value gets the operations of the stock kernels in their order: the weighted sum of moe_weighted_reduction_f32 (product, then a
// fused multiply-add per expert), the sigmoid of the unary kernel, then one rounding for the product and for each sum.
// Only the last add is written, so the graph code marks the sigmoid node (ggml_q35moe_fuse_mark) only where no eval callback is set.

static bool q35moe_ffntail_enabled() {
    return ggml_kperf_on(GGML_KPERF_QWEN35MOE_FFNTAIL);
}

constexpr int q35moe_ffntail_n_used = 8;

// one thread: 4 columns of one token
static __global__ void q35moe_ffntail_f32(const float4 * __restrict__ experts, const float * __restrict__ weights,
        const float * __restrict__ gate, const float4 * __restrict__ shexp, const float4 * __restrict__ res, float4 * __restrict__ dst,
        const int n_embd4) {
#pragma clang fp contract(off)
    const int64_t token = blockIdx.y;
    const int     col   = blockIdx.x*blockDim.x + threadIdx.x;
    if (col >= n_embd4) {
        return;
    }

    const float  * w = weights + token*q35moe_ffntail_n_used;
    const float4 * e = experts + token*q35moe_ffntail_n_used*n_embd4 + col;

    // moe_weighted_reduction_f32: sum = x_0*w_0; sum = fma(x_k, w_k, sum)
    float4 x = e[0];
    float4 sum;
    sum.x = x.x*w[0];
    sum.y = x.y*w[0];
    sum.z = x.z*w[0];
    sum.w = x.w*w[0];
#pragma unroll
    for (int k = 1; k < q35moe_ffntail_n_used; ++k) {
        x = e[k*n_embd4];
        sum.x = fmaf(x.x, w[k], sum.x);
        sum.y = fmaf(x.y, w[k], sum.y);
        sum.z = fmaf(x.z, w[k], sum.z);
        sum.w = fmaf(x.w, w[k], sum.w);
    }

    // op_sigmoid of unary.cu
    const float s = 1.0f / (1.0f + expf(-gate[token]));

    const float4 h = shexp[token*n_embd4 + col];
    float4 out;
    if (res != nullptr) {
        const float4 r = res[token*n_embd4 + col];
        out.x = (sum.x + h.x*s) + r.x;
        out.y = (sum.y + h.y*s) + r.y;
        out.z = (sum.z + h.z*s) + r.z;
        out.w = (sum.w + h.w*s) + r.w;
    } else {
        out.x = sum.x + h.x*s;
        out.y = sum.y + h.y*s;
        out.z = sum.z + h.z*s;
        out.w = sum.w + h.w*s;
    }
    dst[token*n_embd4 + col] = out;
}

struct q35moe_ffntail_args {
    const ggml_tensor * experts = nullptr;
    const ggml_tensor * weights = nullptr;
    const ggml_tensor * gate    = nullptr; // the product of the shared expert gate, [1, n_tokens]
    const ggml_tensor * shexp   = nullptr;
    const ggml_tensor * res     = nullptr;
    ggml_tensor *       dst     = nullptr;
    int                 n_nodes = 0;
};

static bool q35moe_ffntail_f32_rows(const ggml_tensor * t, const int64_t ne0, const int64_t ne1) {
    return t && t->type == GGML_TYPE_F32 && ggml_is_contiguous(t) && t->ne[0] == ne0 && t->ne[1] == ne1 && t->ne[2] == 1 && t->ne[3] == 1 &&
        t->data != nullptr && ((uintptr_t) t->data % 16) == 0;
}

// Nodes i .. i + n_wr - 1 are the weighted sum that ggml_cuda_match_moe_weighted_reduction() found (experts, weights, moe = its output).
// True if the 4 nodes after it are the gate, the shared expert and the residual of the pattern and the whole span can be one kernel.
static bool q35moe_ffntail_match(const ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, const int i, const int n_wr,
        const ggml_tensor * experts, const ggml_tensor * expert_scale, const ggml_tensor * weights, const ggml_tensor * moe, q35moe_ffntail_args & args) {
    if (!q35moe_ffntail_enabled() || expert_scale != nullptr || ggml_cuda_info().devices[ctx.device].cc != GGML_CUDA_CC_OFFSET_AMD + 0x1103 ||
            ctx.curr_stream_no != 0) {
        return false;
    }
    const int j = i + n_wr;
    if (j + 2 >= cgraph->n_nodes) {
        return false;
    }
    const int64_t n_embd   = experts->ne[0];
    const int64_t n_tokens = experts->ne[2]*experts->ne[3];
    if (experts->ne[1] != q35moe_ffntail_n_used || n_embd % 4 != 0 || experts->type != GGML_TYPE_F32 || !ggml_is_contiguous(experts) ||
            ((uintptr_t) experts->data % 16) != 0 || weights->type != GGML_TYPE_F32 || !ggml_is_contiguous(weights) ||
            ggml_nelements(weights) != q35moe_ffntail_n_used*n_tokens || !q35moe_ffntail_f32_rows(moe, n_embd, n_tokens)) {
        return false;
    }

    const ggml_tensor * sig  = cgraph->nodes[j];
    const ggml_tensor * mul  = cgraph->nodes[j + 1];
    ggml_tensor *       add1 = cgraph->nodes[j + 2];
    const bool want_no_res = ggml_q35moe_fuse_marked_no_res(sig);
    if (sig->op != GGML_OP_UNARY || ggml_get_unary_op(sig) != GGML_UNARY_OP_SIGMOID ||
            (!want_no_res && !ggml_q35moe_fuse_marked(sig)) || !q35moe_ffntail_f32_rows(sig, 1, n_tokens) ||
            !q35moe_ffntail_f32_rows(sig->src[0], 1, n_tokens)) {
        return false;
    }
    if (mul->op != GGML_OP_MUL || mul->src[1] != sig || !q35moe_ffntail_f32_rows(mul, n_embd, n_tokens) ||
            !q35moe_ffntail_f32_rows(mul->src[0], n_embd, n_tokens)) {
        return false;
    }
    if (add1->op != GGML_OP_ADD || add1->src[0] != moe || add1->src[1] != mul || !q35moe_ffntail_f32_rows(add1, n_embd, n_tokens)) {
        return false;
    }

    // Standard mark (qwen35moe) strictly requires the 4-node trailing residual ADD;
    // explicit no-res mark (qwen4exp, residual updated later in dsv4_hc_post) takes only the 3-node path.
    ggml_tensor *       dst = nullptr;
    const ggml_tensor * res = nullptr;
    int                 n   = 0;
    if (!want_no_res) {
        if (j + 3 >= cgraph->n_nodes) {
            return false;
        }
        ggml_tensor * add2 = cgraph->nodes[j + 3];
        if (add2->op == GGML_OP_ADD && add2->src[0] == add1 &&
                q35moe_ffntail_f32_rows(add2, n_embd, n_tokens) &&
                q35moe_ffntail_f32_rows(add2->src[1], n_embd, n_tokens)) {
            const int n4 = n_wr + 4;
            std::vector<ggml_op> ops4(n4);
            for (int k = 0; k < n4; ++k) {
                ops4[k] = cgraph->nodes[i + k]->op;
            }
            const int out_idx4 = j + 3;
            if (ggml_can_fuse_subgraph(cgraph, i, n4, ops4.data(), &out_idx4, 1)) {
                dst = add2;
                res = add2->src[1];
                n   = n4;
            }
        }
        if (dst == nullptr) {
            return false;
        }
    } else {
        const int n3 = n_wr + 3;
        std::vector<ggml_op> ops3(n3);
        for (int k = 0; k < n3; ++k) {
            ops3[k] = cgraph->nodes[i + k]->op;
        }
        const int out_idx3 = j + 2;
        if (!ggml_can_fuse_subgraph(cgraph, i, n3, ops3.data(), &out_idx3, 1)) {
            return false;
        }
        dst = add1;
        res = nullptr;
        n   = n3;
    }

    // The kernel reads every source before it writes the value of the same index: the output may take the memory of the shared expert
    // or of the residual (same layout), it must not overlap the other sources.
    const auto overlaps = [](const ggml_tensor * a, const ggml_tensor * b) {
        const char * a0 = (const char *) a->data;
        const char * b0 = (const char *) b->data;
        const char * a1 = a0 + ggml_backend_buft_get_alloc_size(a->buffer->buft, a);
        const char * b1 = b0 + ggml_backend_buft_get_alloc_size(b->buffer->buft, b);
        return a0 < b1 && b0 < a1;
    };
    for (const ggml_tensor * src : { experts, weights, (const ggml_tensor *) sig->src[0] }) {
        if (overlaps(dst, src)) {
            return false;
        }
    }
    if (overlaps(dst, mul->src[0]) && mul->src[0]->data != dst->data) {
        return false;
    }
    if (res != nullptr && overlaps(dst, res) && res->data != dst->data) {
        return false;
    }

    args.experts = experts;
    args.weights = weights;
    args.gate    = sig->src[0];
    args.shexp   = mul->src[0];
    args.res     = res;
    args.dst     = dst;
    args.n_nodes = n;
    return true;
}

static void q35moe_ffntail_launch(ggml_backend_cuda_context & ctx, const q35moe_ffntail_args & args) {
    const int     n_embd4  = args.dst->ne[0]/4;
    const int64_t n_tokens = args.dst->ne[1];
    if (ggml_kperf_trace(GGML_KPERF_QWEN35MOE_FFNTAIL)) {
        GGML_LOG_INFO("Q35MOE_FFNTAIL_HIT %s tokens=%lld res=%d\n", args.dst->name, (long long) n_tokens, args.res != nullptr);
    }
    constexpr int block = 256;
    const dim3 grid((n_embd4 + block - 1)/block, n_tokens, 1);
    q35moe_ffntail_f32<<<grid, block, 0, ctx.stream()>>>((const float4 *) args.experts->data, (const float *) args.weights->data,
        (const float *) args.gate->data, (const float4 *) args.shexp->data,
        args.res ? (const float4 *) args.res->data : nullptr, (float4 *) args.dst->data, n_embd4);
    CUDA_CHECK(cudaGetLastError());
}
