#pragma once

// Include from ggml-cuda.cu after mmq.cuh and unary.cuh.

#include "ggml-q35moe-ffn.h"

// qwen35moe.pfq8: in a prompt ubatch the node that makes the input of a dense Q8_0 product also writes the Q8_1 copy of that input,
// with the values, scales and layout of quantize_mmq_q8_1<MMQ_Q8_1_DS_LAYOUT_D4> (blocks of 128 values per column, 32 values per scale).
// The product then takes the copy (q35moe_pfq8_take in q35moe-qshare.cuh) and does not quantize. The producers:
//   block norms:          RMS_NORM, MUL(norm weight) of 2048 values -> attn_qkv + attn_gate, attn_q / k / v, ffn_up_shexp + ffn_gate_shexp
//   gated norm (delta net blocks): RMS_NORM, MUL(ssm_norm), SILU(z), MUL of heads of 128 values -> ssm_out; the kernel writes the last
//                         MUL only, so it takes a node that the graph code marked (ggml_q35moe_fuse_mark: not with an eval callback)
//   attention gate:       SIGMOID(gate), MUL(attention) -> attn_output
// The copy sits in the buffers of qwen35moe.qshare (ggml_cuda_qshare in common.cuh) and is kept like a copy that a product made: the
// graph loop drops it when a later node may write into the input. The F32 output is still written. The products of 2048 values share
// the copy as with qwen35moe.qshare; the shared expert reads the norm of the routed experts only if it runs first (qwen35moe.ffntail).

static bool q35moe_pfq8_enabled() {
    return ggml_kperf_on(GGML_KPERF_QWEN35MOE_PFQ8);
}

// fewer tokens take other product kernels than MMQ
constexpr int64_t q35moe_pfq8_min_tokens = 64;

// the 4 values of a thread as quantize_mmq_q8_1<MMQ_Q8_1_DS_LAYOUT_D4> stores them: 8 lanes share the scale of 32 values, all lanes of the warp take part
static __device__ __forceinline__ void q35moe_pfq8_store(const float4 xi, block_q8_1_mmq * y, const int64_t ib, const int iqs) {
    float amax = fabsf(xi.x);
    amax = fmaxf(amax, fabsf(xi.y));
    amax = fmaxf(amax, fabsf(xi.z));
    amax = fmaxf(amax, fabsf(xi.w));

#pragma unroll
    for (int offset = 32/8; offset > 0; offset >>= 1) {
        amax = fmaxf(amax, __shfl_xor(amax, offset, WARP_SIZE));
    }

    const float d_inv = 127.0f / amax;
    char4 q;
    q.x = roundf(xi.x*d_inv);
    q.y = roundf(xi.y*d_inv);
    q.z = roundf(xi.z*d_inv);
    q.w = roundf(xi.w*d_inv);
    const float d = 1.0f / d_inv;

    char4 * yqs4 = (char4 *) y[ib].qs;
    yqs4[iqs/4] = q;
    if (iqs % 32 == 0) {
        y[ib].d4[iqs/32] = d;
    }
}

// block norm: the do_vec path of rms_norm_f32<512, 1, true, true> for one row of 2048 values per block and a weight row that all rows share
static __global__ void q35moe_pfq8_norm(const float * x, float * dst, const int ncols, const int64_t stride_row, const float eps,
        const float * mul, block_q8_1_mmq * y, const int nrows) {
    constexpr int block_size = 512;
    ggml_cuda_pdl_lc();
    const int row = blockIdx.x;
    const int tid = threadIdx.x;

    extern __shared__ float s_sum[];

    ggml_cuda_pdl_sync();

    const float * xc   = x   + row*stride_row;
    float       * dstc = dst + (int64_t) row*ncols;

    const int      ncols4 = ncols / 4;
    const float4 * x4     = (const float4 *) xc;
    const float4 * mul4   = (const float4 *) mul;
    float4 *       dst4   = (float4 *) dstc;

    float4 xs[1];
    float  tmp = 0.0f;

#pragma unroll
    for (int k = 0; k < 1; k++) {
        const int i = tid + k*block_size;
        if (i < ncols4) {
            xs[k] = x4[i];
            tmp += xs[k].x*xs[k].x + xs[k].y*xs[k].y + xs[k].z*xs[k].z + xs[k].w*xs[k].w;
        }
    }
    tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);
    const float scale = rsqrtf(tmp / ncols + eps);

    float4 r = make_float4(scale*xs[0].x, scale*xs[0].y, scale*xs[0].z, scale*xs[0].w);
    const float4 m = mul4[tid];
    r.x *= m.x;
    r.y *= m.y;
    r.z *= m.z;
    r.w *= m.w;
    dst4[tid] = r;

    // a warp holds the 128 values of one block_q8_1_mmq
    q35moe_pfq8_store(r, y, (int64_t) (tid/32)*nrows + row, (4*tid) % QK8_1_MMQ);
}

// gated norm of the delta net blocks: the do_vec path of rms_norm_f32<32, 1, true, true> for one head of 128 values per warp, then
// unary_gated_op_kernel<op_silu>: silu(z)*norm. x: [128, n_heads, n_seq_tokens, n_seqs] with row strides, z and dst contiguous.
static __global__ void q35moe_pfq8_gnorm(const float * x, const float * z, float * dst, const int ncols, const int n_heads, const int n_seq_tokens,
        const int64_t stride_row, const int64_t stride_channel, const int64_t stride_sample, const float eps, const float * mul,
        block_q8_1_mmq * y, const int n_tokens) {
    const int lane  = threadIdx.x % WARP_SIZE;
    const int head  = blockIdx.x*(blockDim.x/WARP_SIZE) + threadIdx.x/WARP_SIZE;
    const int token = blockIdx.y; // channel + sample*n_seq_tokens
    if (head >= n_heads) {
        return;
    }
    const int channel = token % n_seq_tokens;
    const int sample  = token / n_seq_tokens;

    const float * xc   = x + sample*stride_sample + channel*stride_channel + head*stride_row;
    const int64_t i_row = ((int64_t) token*n_heads + head)*ncols;

    const float4 * x4   = (const float4 *) xc;
    const float4 * mul4 = (const float4 *) mul;

    float4 xs[1];
    float  tmp = 0.0f;

#pragma unroll
    for (int k = 0; k < 1; k++) {
        const int i = lane + k*WARP_SIZE;
        if (i < ncols/4) {
            xs[k] = x4[i];
            tmp += xs[k].x*xs[k].x + xs[k].y*xs[k].y + xs[k].z*xs[k].z + xs[k].w*xs[k].w;
        }
    }
    tmp = block_reduce<block_reduce_method::SUM, WARP_SIZE>(tmp, (float *) nullptr);
    const float scale = rsqrtf(tmp / ncols + eps);

    float4 r = make_float4(scale*xs[0].x, scale*xs[0].y, scale*xs[0].z, scale*xs[0].w);
    const float4 m = mul4[lane];
    r.x *= m.x;
    r.y *= m.y;
    r.z *= m.z;
    r.w *= m.w;

    const float4 g = ((const float4 *) (z + i_row))[lane];
    float4 o;
    o.x = ggml_cuda_op_silu_single(g.x) * r.x;
    o.y = ggml_cuda_op_silu_single(g.y) * r.y;
    o.z = ggml_cuda_op_silu_single(g.z) * r.z;
    o.w = ggml_cuda_op_silu_single(g.w) * r.w;
    ((float4 *) (dst + i_row))[lane] = o;

    // a head is one block of 128 values of the product input
    q35moe_pfq8_store(o, y, (int64_t) head*n_tokens + token, 4*lane);
}

// attention gate: unary_gated_op_kernel<op_sigmoid>, sigmoid(gate)*attn, rows of ncols values, 4 values per thread
static __global__ void q35moe_pfq8_sgate(const float * gate, const float * attn, float * dst, const int ncols, block_q8_1_mmq * y, const int n_tokens) {
    const int token = blockIdx.y;
    const int i0    = 4*(blockIdx.x*blockDim.x + threadIdx.x);
    if (i0 >= ncols) {
        return;
    }
    const int64_t i_row = (int64_t) token*ncols + i0;
    const float4 g = *(const float4 *) (gate + i_row);
    const float4 a = *(const float4 *) (attn + i_row);
    float4 o;
    o.x = (1.0f / (1.0f + expf(-g.x))) * a.x;
    o.y = (1.0f / (1.0f + expf(-g.y))) * a.y;
    o.z = (1.0f / (1.0f + expf(-g.z))) * a.z;
    o.w = (1.0f / (1.0f + expf(-g.w))) * a.w;
    *(float4 *) (dst + i_row) = o;

    q35moe_pfq8_store(o, y, (int64_t) (i0/QK8_1_MMQ)*n_tokens + token, i0 % QK8_1_MMQ);
}

static bool q35moe_pfq8_aligned(const void * p) {
    return ((uintptr_t) p % 16) == 0;
}

// a dense Q8_0 weight of the architecture with one of the name suffixes
static bool q35moe_pfq8_weight(const ggml_tensor * w, const int64_t ne0, const char * const * suffixes, const int n_suffixes) {
    if (w->type != GGML_TYPE_Q8_0 || w->view_src || !ggml_is_contiguous(w) || w->ne[0] != ne0 || w->ne[2] != 1 || w->ne[3] != 1) {
        return false;
    }
    const size_t n = strlen(w->name);
    for (int k = 0; k < n_suffixes; ++k) {
        const size_t m = strlen(suffixes[k]);
        if (n >= m && strcmp(w->name + n - m, suffixes[k]) == 0) {
            return true;
        }
    }
    return false;
}

// The src1 of the first dense product of a listed weight that reads out (out itself or a contiguous reshape of it), else nullptr.
// Before it only views and products that do not read out may run; any other node that reads out ends the search, so does the end of the graph.
static const ggml_tensor * q35moe_pfq8_consumer(const ggml_cgraph * cgraph, const int first, const ggml_tensor * out,
        const char * const * suffixes, const int n_suffixes) {
    const auto reads = [out](const ggml_tensor * t) {
        return t != nullptr && (t == out || t->view_src == out);
    };
    for (int k = first; k < cgraph->n_nodes && k < first + 48; ++k) {
        const ggml_tensor * node = cgraph->nodes[k];
        if (node->op == GGML_OP_RESHAPE || node->op == GGML_OP_VIEW || node->op == GGML_OP_NONE) {
            continue;
        }
        const ggml_tensor * src1 = node->src[1];
        if (node->op == GGML_OP_MUL_MAT && reads(src1)) {
            const bool same = src1 == out || (src1->op == GGML_OP_RESHAPE && src1->data == out->data && ggml_is_contiguous(src1) &&
                ggml_is_contiguous(out) && ggml_nelements(src1) == ggml_nelements(out));
            if (!same || src1->ne[2] != 1 || src1->ne[3] != 1 || !q35moe_pfq8_weight(node->src[0], src1->ne[0], suffixes, n_suffixes)) {
                return nullptr;
            }
            return src1;
        }
        if (node == out || node->view_src == out) {
            return nullptr;
        }
        for (int j = 0; j < GGML_MAX_SRC; ++j) {
            if (reads(node->src[j])) {
                return nullptr;
            }
        }
    }
    return nullptr;
}

// Makes src1 the kept input of qwen35moe.qshare and returns the buffer of its Q8_1 copy; nullptr if nothing may be kept now.
// last: the last node of the producer, the graph loop does not drop the copy for that node.
static block_q8_1_mmq * q35moe_pfq8_keep(ggml_backend_cuda_context & ctx, const ggml_tensor * src1, const ggml_tensor * last) {
    ggml_cuda_qshare & qs = ctx.qshare;
    if (qs.captured || ctx.curr_stream_no != 0) {
        return nullptr;
    }
    const int64_t ne10_padded = GGML_PAD(src1->ne[0], MATRIX_ROW_PADDING);
    const size_t  nbytes      = src1->ne[1]*ne10_padded*sizeof(block_q8_1_mmq)/QK8_1_MMQ;

    qs.valid = false;
    // as q35moe_qshare_reserve: room for the padding of any tile width, which the product checks
    if (qs.q8.size < nbytes + 128*sizeof(block_q8_1_mmq)) {
        if (qs.q8.ptr != nullptr) {
            CUDA_CHECK(cudaStreamSynchronize(ctx.stream()));
            CUDA_CHECK(cudaFree(qs.q8.ptr));
            qs.q8.ptr  = nullptr;
            qs.q8.size = 0;
        }
        const size_t size_alloc = GGML_PAD(nbytes + 128*sizeof(block_q8_1_mmq), 4096);
        CUDA_CHECK(cudaMalloc(&qs.q8.ptr, size_alloc));
        qs.q8.size = size_alloc;
    }

    qs.src1    = src1;
    qs.src1_lo = (const char *) src1->data;
    qs.src1_hi = qs.src1_lo + ggml_nbytes(src1);
    for (int i = 0; i < GGML_MAX_DIMS; ++i) {
        qs.src1_ne[i] = src1->ne[i];
        qs.src1_nb[i] = src1->nb[i];
    }
    qs.ds_layout   = MMQ_Q8_1_DS_LAYOUT_D4;
    qs.ne10_padded = ne10_padded;
    qs.ids         = nullptr;
    qs.valid       = true;
    qs.producer    = last;
    qs.n_made_graph++;
    qs.n_made++;
    return (block_q8_1_mmq *) qs.q8.ptr;
}

// A fused kernel writes the output of the last node of its chain (qwen35moe.pfq8 here, the decode kernels of q35moe-lfuse.cuh), and the
// allocator may have given that output memory of a source that an earlier node of the chain was the last reader of. out and src may share
// memory only as the same rows (same address, both contiguous, the same size) and only where alias says that each thread reads the values
// of src that it then writes in out (or src is an output that the same thread wrote before at the same index), and no other thread reads
// them. Any other overlap makes the caller take the stock nodes.
static bool q35moe_disjoint(const ggml_tensor * out, const ggml_tensor * src, const bool alias) {
    const char * o0 = (const char *) out->data;
    const char * s0 = (const char *) src->data;
    const char * o1 = o0 + ggml_nbytes(out);
    const char * s1 = s0 + ggml_nbytes(src);
    if (o1 <= s0 || s1 <= o0) {
        return true;
    }
    return alias && o0 == s0 && o1 == s1 && ggml_is_contiguous(out) && ggml_is_contiguous(src);
}

static bool q35moe_pfq8_device(ggml_backend_cuda_context & ctx) {
    return q35moe_pfq8_enabled() && ggml_cuda_info().devices[ctx.device].cc == GGML_CUDA_CC_OFFSET_AMD + 0x1103 &&
        ggml_cuda_info().devices[ctx.device].warp_size == WARP_SIZE && ctx.stream_context().concurrent_events.empty();
}

static void q35moe_pfq8_trace(const char * what, const ggml_tensor * src1) {
    if (ggml_kperf_trace(GGML_KPERF_QWEN35MOE_PFQ8)) {
        GGML_LOG_INFO("Q35MOE_PFQ8_HIT %s %s k=%lld tokens=%lld\n", what, src1->name, (long long) src1->ne[0], (long long) src1->ne[1]);
    }
}

// block norm: nodes i, i + 1 = RMS_NORM, MUL(norm, weight row) that ggml_cuda_can_fuse() accepted
static bool q35moe_pfq8_norm_try(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, const int i) {
    static const char * const suffixes[] = {
        ".attn_qkv.weight", ".attn_gate.weight", ".attn_q.weight", ".attn_k.weight", ".attn_v.weight", ".ffn_up_shexp.weight", ".ffn_gate_shexp.weight",
    };
    const ggml_tensor * norm = cgraph->nodes[i];
    const ggml_tensor * mul  = cgraph->nodes[i + 1];
    const ggml_tensor * x    = norm->src[0];
    const ggml_tensor * w    = mul->src[0] == norm ? mul->src[1] : mul->src[0];
    if (!q35moe_pfq8_device(ctx) || x->type != GGML_TYPE_F32 || x->ne[0] != 2048 || x->ne[1] < q35moe_pfq8_min_tokens || x->ne[2] != 1 || x->ne[3] != 1 ||
            x->nb[0] != sizeof(float) || x->nb[1] % 16 != 0 || !q35moe_pfq8_aligned(x->data) ||
            w->type != GGML_TYPE_F32 || !ggml_is_contiguous(w) || ggml_nelements(w) != 2048 || !q35moe_pfq8_aligned(w->data) ||
            !ggml_is_contiguous(mul) || !ggml_are_same_shape(mul, x) || !q35moe_pfq8_aligned(mul->data)) {
        return false;
    }
    // a block reads its row of x before it writes that row of the output
    if (!q35moe_disjoint(mul, x, true) || !q35moe_disjoint(mul, w, false)) {
        return false;
    }
    const ggml_tensor * src1 = q35moe_pfq8_consumer(cgraph, i + 2, mul, suffixes, sizeof(suffixes)/sizeof(suffixes[0]));
    if (src1 == nullptr || src1 != mul) {
        return false;
    }
    block_q8_1_mmq * y = q35moe_pfq8_keep(ctx, src1, mul);
    if (y == nullptr) {
        return false;
    }
    q35moe_pfq8_trace("norm", src1);
    float eps = 0.0f;
    memcpy(&eps, norm->op_params, sizeof(float));
    const int nrows = x->ne[1];
    q35moe_pfq8_norm<<<nrows, 512, 32*sizeof(float), ctx.stream()>>>((const float *) x->data, (float *) mul->data, 2048, x->nb[1]/sizeof(float), eps,
        (const float *) w->data, y, nrows);
    CUDA_CHECK(cudaGetLastError());
    return true;
}

// gated norm: nodes i, i + 1 = RMS_NORM(x), MUL(norm, ssm_norm), views, UNARY silu(z), MUL(norm, silu); returns the nodes to skip, 0 if not taken
static int q35moe_pfq8_gnorm_try(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, const int i) {
    static const char * const suffixes[] = { ".ssm_out.weight" };
    if (!q35moe_pfq8_device(ctx) || i + 3 >= cgraph->n_nodes) {
        return 0;
    }
    const ggml_tensor * norm = cgraph->nodes[i];
    const ggml_tensor * mul1 = cgraph->nodes[i + 1];
    int k = i + 2;
    while (k < cgraph->n_nodes - 1 && (cgraph->nodes[k]->op == GGML_OP_RESHAPE || cgraph->nodes[k]->op == GGML_OP_VIEW)) {
        ++k;
    }
    const ggml_tensor * silu = cgraph->nodes[k];
    const ggml_tensor * mul2 = cgraph->nodes[k + 1];
    if (mul1->op != GGML_OP_MUL || silu->op != GGML_OP_UNARY || ggml_get_unary_op(silu) != GGML_UNARY_OP_SILU || mul2->op != GGML_OP_MUL ||
            !ggml_q35moe_fuse_marked(mul2) || mul1->src[0] != norm || mul2->src[0] != mul1 || mul2->src[1] != silu) {
        return 0;
    }
    const ggml_tensor * x = norm->src[0];
    const ggml_tensor * w = mul1->src[1];
    const ggml_tensor * z = silu->src[0];
    const int64_t n_tokens = x->ne[2]*x->ne[3];
    if (x->type != GGML_TYPE_F32 || x->ne[0] != 128 || x->ne[1] > 1024 || x->nb[0] != sizeof(float) ||
            x->nb[1] % 16 != 0 || x->nb[2] % 16 != 0 || x->nb[3] % 16 != 0 || !q35moe_pfq8_aligned(x->data) || n_tokens < q35moe_pfq8_min_tokens ||
            w->type != GGML_TYPE_F32 || !ggml_is_contiguous(w) || ggml_nelements(w) != 128 || !q35moe_pfq8_aligned(w->data) ||
            mul1->type != GGML_TYPE_F32 || silu->type != GGML_TYPE_F32 || mul2->type != GGML_TYPE_F32 ||
            z->type != GGML_TYPE_F32 || !ggml_is_contiguous(z) || !ggml_are_same_shape(z, x) || !q35moe_pfq8_aligned(z->data) ||
            !ggml_is_contiguous(mul2) || !ggml_are_same_shape(mul2, x) || !q35moe_pfq8_aligned(mul2->data) ||
            (x->ne[1]*128) % MATRIX_ROW_PADDING != 0) {
        return 0;
    }
    const int idxs[4] = { i, i + 1, k, k + 1 };
    const ggml_op ops[4] = { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_UNARY, GGML_OP_MUL };
    const int out_idx = k + 1;
    if (!ggml_can_fuse_subgraph_ext(cgraph, idxs, 4, ops, &out_idx, 1)) {
        return 0;
    }
    // the norm frees x and the SiLU frees z before the output is made: a warp reads its head row of x and z before it writes that row
    if (!q35moe_disjoint(mul2, x, true) || !q35moe_disjoint(mul2, z, true) || !q35moe_disjoint(mul2, w, false)) {
        return 0;
    }
    const ggml_tensor * src1 = q35moe_pfq8_consumer(cgraph, k + 2, mul2, suffixes, 1);
    if (src1 == nullptr || src1->ne[0] != x->ne[0]*x->ne[1] || src1->ne[1] != n_tokens) {
        return 0;
    }
    block_q8_1_mmq * y = q35moe_pfq8_keep(ctx, src1, mul2);
    if (y == nullptr) {
        return 0;
    }
    q35moe_pfq8_trace("gnorm", src1);
    float eps = 0.0f;
    memcpy(&eps, norm->op_params, sizeof(float));
    const int n_heads = x->ne[1];
    constexpr int warps = 4;
    const dim3 grid((n_heads + warps - 1)/warps, n_tokens, 1);
    q35moe_pfq8_gnorm<<<grid, warps*WARP_SIZE, 0, ctx.stream()>>>((const float *) x->data, (const float *) z->data, (float *) mul2->data, 128,
        n_heads, x->ne[2], x->nb[1]/sizeof(float), x->nb[2]/sizeof(float), x->nb[3]/sizeof(float), eps, (const float *) w->data, y, n_tokens);
    CUDA_CHECK(cudaGetLastError());
    return k + 1 - i;
}

// attention gate: nodes i, i + 1 = UNARY sigmoid(gate), MUL(attn, sigmoid) that ggml_cuda_can_fuse() accepted
static bool q35moe_pfq8_sgate_try(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, const int i) {
    static const char * const suffixes[] = { ".attn_output.weight" };
    const ggml_tensor * sig  = cgraph->nodes[i];
    const ggml_tensor * mul  = cgraph->nodes[i + 1];
    const ggml_tensor * gate = sig->src[0];
    const ggml_tensor * attn = mul->src[0] == sig ? mul->src[1] : mul->src[0];
    if (!q35moe_pfq8_device(ctx) || ggml_get_unary_op(sig) != GGML_UNARY_OP_SIGMOID || mul->type != GGML_TYPE_F32 ||
            gate->type != GGML_TYPE_F32 || attn->type != GGML_TYPE_F32 || !ggml_is_contiguous(gate) || !ggml_is_contiguous(attn) ||
            !ggml_is_contiguous(mul) || !ggml_are_same_shape(gate, attn) || !ggml_are_same_shape(mul, attn) ||
            mul->ne[0] % MATRIX_ROW_PADDING != 0 || mul->ne[1] < q35moe_pfq8_min_tokens || mul->ne[2] != 1 || mul->ne[3] != 1 ||
            !q35moe_pfq8_aligned(gate->data) || !q35moe_pfq8_aligned(attn->data) || !q35moe_pfq8_aligned(mul->data)) {
        return false;
    }
    // a thread reads the values of gate and attn that it then writes in the output
    if (!q35moe_disjoint(mul, gate, true) || !q35moe_disjoint(mul, attn, true)) {
        return false;
    }
    const ggml_tensor * src1 = q35moe_pfq8_consumer(cgraph, i + 2, mul, suffixes, 1);
    if (src1 == nullptr || src1 != mul) {
        return false;
    }
    block_q8_1_mmq * y = q35moe_pfq8_keep(ctx, src1, mul);
    if (y == nullptr) {
        return false;
    }
    q35moe_pfq8_trace("sgate", src1);
    const int ncols = mul->ne[0];
    const dim3 grid(ncols/(4*128), mul->ne[1], 1);
    q35moe_pfq8_sgate<<<grid, 128, 0, ctx.stream()>>>((const float *) gate->data, (const float *) attn->data, (float *) mul->data, ncols, y, mul->ne[1]);
    CUDA_CHECK(cudaGetLastError());
    return true;
}
