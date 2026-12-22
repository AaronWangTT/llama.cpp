#pragma once

// Include from ggml-cuda.cu after q35moe-pfq8.cuh, q35moe-ffnm.cuh and qwen35-decode.cuh.

#include "ggml-q35moe-ffn.h"
#include "ggml-qwen35-decode.h"
#include "q35moe-common.cuh"
#include "q35moe-decq8.cuh"

#include <functional>
#include <initializer_list>

// ggml-cuda.cu
static bool ggml_cuda_is_view_or_noop(const ggml_tensor * t);
static bool ggml_cuda_can_fuse(const struct ggml_cgraph * cgraph, int node_idx, std::initializer_list<enum ggml_op> ops,
                               std::initializer_list<enum ggml_unary_op> unary_ops);

// Fewer launches in the decode graphs of qwen35moe (batches of 1 to 8 tokens, one or more sequences). The graph code of qwen35moe marks the
// nodes (ggml_q35moe_fuse_mark) only where q35moe_rocm_dev() passes, i.e. never with an eval callback. Every output keeps the operations,
// their order and the reduction tree of the stock kernels:
//   qwen35moe.decq8    a producer also writes the Q8_1 copy of its output in the layout of quantize_q8_1, when the next computed node is a
//                      vector product that reads that output (q35moe-decq8.cuh); the F32 output is still written. Producers:
//                        block norm      RMS_NORM, MUL (marked) of 2048 values: rms_norm_f32<512, 1, true, true> (do_vec)
//                        gated norm      the post1 op (marked) of the delta net blocks: qwen35_post1
//                        attention gate  UNARY sigmoid, MUL (marked): unary_gated_op_kernel<op_sigmoid>
//   qwen35moe.addnorm  ADD (marked), RMS_NORM, MUL: k_bin_bcast<op_add> and rms_norm_f32<512, 1, true, true> in one kernel, both outputs written
//   qwen35moe.sumnorm  the ffnm op (marked), RMS_NORM, MUL of the next block: q35moe_ffnm_sum and the norm in one kernel, both outputs written
// The quantization of a value follows quantize_q8_1: amax of 32 values, d = amax/127, q = roundf(x/d), sum of the q, ds = (d, d*sum).

constexpr int64_t q35moe_lf_max_rows = 8;    // decode batches; a prompt batch takes the paths of qwen35moe.pfq8 and qwen35moe.ffntail
constexpr int     q35moe_lf_n_embd   = 2048; // row of the norms: rms_norm_f32 takes 512 threads with one float4 each

static bool q35moe_lf_device(ggml_backend_cuda_context & ctx) {
    const auto & info = ggml_cuda_info().devices[ctx.device];
    return info.cc == GGML_CUDA_CC_OFFSET_AMD + 0x1103 && info.warp_size == WARP_SIZE && ctx.curr_stream_no == 0 &&
        ctx.stream_context().concurrent_events.empty();
}

static bool q35moe_lf_aligned(const void * p) {
    return ((uintptr_t) p % 16) == 0;
}

//
// Q8_1 copy
//

// the 4 values of a lane, 8 lanes hold the 32 values of one block_q8_1; amax and the sum of the q do not depend on the order
static __device__ __forceinline__ void q35moe_decq8_store4(const float4 xi, block_q8_1 * y, const int64_t ib, const int lane8) {
    float amax = fabsf(xi.x);
    amax = fmaxf(amax, fabsf(xi.y));
    amax = fmaxf(amax, fabsf(xi.z));
    amax = fmaxf(amax, fabsf(xi.w));
#pragma unroll
    for (int offset = 4; offset > 0; offset >>= 1) {
        amax = fmaxf(amax, __shfl_xor(amax, offset, WARP_SIZE));
    }

    const float d = amax / 127.0f;
    const int8_t q0 = amax == 0.0f ? 0 : roundf(xi.x / d);
    const int8_t q1 = amax == 0.0f ? 0 : roundf(xi.y / d);
    const int8_t q2 = amax == 0.0f ? 0 : roundf(xi.z / d);
    const int8_t q3 = amax == 0.0f ? 0 : roundf(xi.w / d);

    int sum = (int) q0 + (int) q1 + (int) q2 + (int) q3;
#pragma unroll
    for (int offset = 4; offset > 0; offset >>= 1) {
        sum += __shfl_xor(sum, offset, WARP_SIZE);
    }

    char4 q;
    q.x = q0;
    q.y = q1;
    q.z = q2;
    q.w = q3;
    ((char4 *) y[ib].qs)[lane8] = q;
    if (lane8 == 0) {
        y[ib].ds = make_half2(d, d * sum);
    }
}

// The first node that the graph loop computes after node first must be a vector product that reads all values of out as its F32 input
// (the same address, contiguous): MUL_MAT of a quantized weight or the shared-input ops of ggml-qwen35-decode.h. Returns that input,
// nullptr otherwise or if that product of one column will run inside the fusion with the ADD after it (it takes no copy there).
static const ggml_tensor * q35moe_decq8_consumer(const ggml_cgraph * cgraph, const int first, const ggml_tensor * out) {
    const auto reads = [&](const ggml_tensor * t) {
        return t != nullptr && t->type == GGML_TYPE_F32 && t->data == out->data && ggml_is_contiguous(t) && ggml_nelements(t) == ggml_nelements(out);
    };
    for (int k = first; k < cgraph->n_nodes; ++k) {
        const ggml_tensor * node = cgraph->nodes[k];
        if (ggml_cuda_is_view_or_noop(node) || (node->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
            continue;
        }
        if (node->op == GGML_OP_MUL_MAT && ggml_is_quantized(node->src[0]->type) && reads(node->src[1])) {
            if (node->ne[1] == 1) {
                for (int k2 = k + 1; k2 < cgraph->n_nodes; ++k2) {
                    const ggml_tensor * next = cgraph->nodes[k2];
                    if (ggml_cuda_is_view_or_noop(next) || (next->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
                        continue;
                    }
                    return next->op == GGML_OP_ADD && (next->src[0] == node || next->src[1] == node) ? nullptr : node->src[1];
                }
            }
            return node->src[1];
        }
        if (node->op == GGML_OP_CUSTOM && (ggml_q35moe_is_mvsharen(node) || ggml_qwen35_is_mvshare(node)) && reads(node->src[0])) {
            return node->src[0];
        }
        return nullptr;
    }
    return nullptr;
}

// the consumer reads the rows of a norm output as they are
static bool q35moe_decq8_rows(const ggml_cgraph * cgraph, const int first, const ggml_tensor * out) {
    const ggml_tensor * src = q35moe_decq8_consumer(cgraph, first, out);
    return src != nullptr && src->ne[0] == out->ne[0] && ggml_nrows(src) == ggml_nrows(out);
}

// Makes the rows of out the kept copy and returns its buffer; nullptr if there is no room. last: the last node of the producer.
// With pad_row the HC producer pads each Q8_1 row separately. dq.ne0 still describes the original F32 output.
static block_q8_1 * q35moe_decq8_keep(ggml_backend_cuda_context & ctx, const ggml_tensor * out, const int64_t ne0, const int64_t nrows,
        const ggml_tensor * last, bool pad_row = false) {
    ggml_cuda_decq8 & dq = ctx.decq8;
    dq.valid = false;
    constexpr int64_t capacity = ggml_cuda_decq8::size / sizeof(block_q8_1) * QK8_1;
    if (dq.ptr == nullptr || ne0 <= 0 || ne0 > capacity || nrows <= 0 || (pad_row && nrows != 1 && !(nrows == 4 && ne0 == 256))) {
        return nullptr;
    }
    const int64_t stride = pad_row ? GGML_PAD(ne0, MATRIX_ROW_PADDING) : ne0;
    if (stride % MATRIX_ROW_PADDING != 0 || nrows > capacity / stride) {
        return nullptr;
    }
    dq.valid    = true;
    dq.data     = (const char *) out->data;
    dq.ne0      = ne0;
    dq.nrows    = nrows;
    dq.producer = last;
    dq.n_made_graph++;
    dq.n_made++;
    return (block_q8_1 *) dq.ptr;
}

static void q35moe_lf_trace(const ggml_kperf entry, const char * what, const ggml_tensor * out) {
    if (ggml_kperf_trace(entry)) {
        GGML_LOG_INFO("Q35MOE_%s_HIT %s %s n=%lld rows=%lld\n", entry == GGML_KPERF_QWEN35MOE_DECQ8 ? "DECQ8" :
            entry == GGML_KPERF_QWEN35MOE_ADDNORM ? "ADDNORM" : "SUMNORM", what, out->name, (long long) out->ne[0], (long long) ggml_nrows(out));
    }
}

// the graph loop: before any capture of a graph (the buffer of the copy has a fixed address)
static void q35moe_lf_prepare(ggml_backend_cuda_context & ctx) {
    ggml_cuda_decq8 & dq = ctx.decq8;
    if (dq.ptr == nullptr && ggml_kperf_on(GGML_KPERF_QWEN35MOE_DECQ8) && ggml_cuda_info().devices[ctx.device].cc == GGML_CUDA_CC_OFFSET_AMD + 0x1103) {
        CUDA_CHECK(cudaMalloc(&dq.ptr, ggml_cuda_decq8::size));
    }
}

// the graph loop: start and end of a graph run, no copy is kept across it
static void q35moe_lf_reset(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph) {
    ggml_cuda_decq8 & dq = ctx.decq8;
    if (ggml_kperf_trace(GGML_KPERF_QWEN35MOE_DECQ8) && dq.n_made_graph > 0) {
        GGML_LOG_INFO("%s: qwen35moe.decq8: graph of %d nodes, %d producers wrote a Q8_1 copy, %d products took one\n",
            __func__, cgraph->n_nodes, dq.n_made_graph, dq.n_taken_graph);
    }
    dq.valid         = false;
    dq.producer      = nullptr;
    dq.n_made_graph  = 0;
    dq.n_taken_graph = 0;
}

// the graph loop computed nodes first..last: the copy stays only after its producer, and after a product node of its own (MUL_MAT,
// MUL_MAT_ID or a shared-input op) that writes its output only, if that output does not overlap the rows of the copy
static void q35moe_lf_after(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, const int first, const int last) {
    ggml_cuda_decq8 & dq = ctx.decq8;
    const bool producer = dq.producer != nullptr && cgraph->nodes[last] == dq.producer;
    dq.producer = nullptr;
    if (!dq.valid || producer) {
        return;
    }
    const ggml_tensor * node = cgraph->nodes[first];
    const bool product = first == last && node->view_src == nullptr && node->type == GGML_TYPE_F32 &&
        (node->op == GGML_OP_MUL_MAT || node->op == GGML_OP_MUL_MAT_ID ||
         (node->op == GGML_OP_CUSTOM && (ggml_q35moe_is_mvsharen(node) || ggml_qwen35_is_mvshare(node) || ggml_q35moe_is_mvfn(node) ||
                                         ggml_q35moe_is_mvf(node))));
    if (product) {
        const char * lo = (const char *) node->data;
        const char * hi = lo + ggml_nbytes(node);
        const char * c_lo = dq.data;
        const char * c_hi = dq.data + dq.nrows*dq.ne0*sizeof(float);
        if (hi <= c_lo || c_hi <= lo) {
            return;
        }
    }
    dq.valid = false;
}

//
// block norm, residual add and norm
//

// One row of 2048 values per block of 512 threads: the do_vec path of rms_norm_f32<512, 1, true, true> (the same loads, the same statement
// for the squares, block_reduce, the scale and the products). add: x = a + b as k_bin_bcast<op_add>, x is written to sum.
template <bool add, bool q8>
__launch_bounds__(512, 1)
static __global__ void q35moe_lf_norm(const float * a, const float * b, float * sum, const int64_t stride_a, const int64_t stride_b,
        float * dst, const float * mul, const int ncols, const float eps, block_q8_1 * y) {
    constexpr int block_size = 512;
    const int row = blockIdx.x;
    const int tid = threadIdx.x;

    extern __shared__ float s_sum[];

    const int      ncols4 = ncols / 4;
    const float4 * a4     = (const float4 *) (a + row*stride_a);
    const float4 * mul4   = (const float4 *) mul;
    float4 *       dst4   = (float4 *) (dst + (int64_t) row*ncols);

    float4 xs[1];
    float  tmp = 0.0f;

#pragma unroll
    for (int k = 0; k < 1; k++) {
        const int i = tid + k*block_size;
        if (i < ncols4) {
            if constexpr (add) {
                const float4 u = a4[i];
                const float4 v = ((const float4 *) (b + row*stride_b))[i];
                xs[k].x = u.x + v.x;
                xs[k].y = u.y + v.y;
                xs[k].z = u.z + v.z;
                xs[k].w = u.w + v.w;
                ((float4 *) (sum + (int64_t) row*ncols))[i] = xs[k];
            } else {
                xs[k] = a4[i];
            }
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

    if constexpr (q8) {
        q35moe_decq8_store4(r, y, ((int64_t) row*ncols + 4*tid)/QK8_1, tid % 8);
    }
}

// RMS_NORM at node i, MUL at node i + 1 with a weight row of ncols values; the same tests as ggml_cuda_can_fuse() and the vec path of
// rms_norm_f32_dispatch (row length 2048, 16-byte aligned rows, the weight not broadcast in a row)
static bool q35moe_lf_norm_nodes(const ggml_cgraph * cgraph, const int i, const ggml_tensor ** x_out, const ggml_tensor ** w_out) {
    if (i + 1 >= cgraph->n_nodes) {
        return false;
    }
    const ggml_tensor * norm = cgraph->nodes[i];
    const ggml_tensor * mul  = cgraph->nodes[i + 1];
    if (norm->op != GGML_OP_RMS_NORM || mul->op != GGML_OP_MUL || mul->src[0] != norm || !ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL }, {})) {
        return false;
    }
    // the stock graph loop takes RMS_NORM, MUL, ADD and RMS_NORM, MUL, ROPE as other fused kernels
    if (i + 2 < cgraph->n_nodes && (cgraph->nodes[i + 2]->op == GGML_OP_ADD || cgraph->nodes[i + 2]->op == GGML_OP_ROPE)) {
        return false;
    }
    const ggml_tensor * x = norm->src[0];
    const ggml_tensor * w = mul->src[1];
    if (x->type != GGML_TYPE_F32 || x->ne[0] != q35moe_lf_n_embd || x->ne[1] < 1 || x->ne[1] > q35moe_lf_max_rows || x->ne[2] != 1 || x->ne[3] != 1 ||
            x->nb[0] != sizeof(float) || !ggml_cuda_is_aligned(x, 16) ||
            w->type != GGML_TYPE_F32 || !ggml_is_contiguous(w) || ggml_nelements(w) != q35moe_lf_n_embd || !q35moe_lf_aligned(w->data) ||
            mul->type != GGML_TYPE_F32 || !ggml_is_contiguous(mul) || !ggml_are_same_shape(mul, x) || !q35moe_lf_aligned(mul->data) ||
            !q35moe_disjoint(mul, w, false)) {
        return false;
    }
    *x_out = x;
    *w_out = w;
    return true;
}

static float q35moe_lf_eps(const ggml_tensor * norm) {
    float eps = 0.0f;
    memcpy(&eps, norm->op_params, sizeof(float));
    return eps;
}

// qwen35moe.decq8, block norm: RMS_NORM, MUL (marked) at nodes i, i + 1; true if the kernel ran
static bool q35moe_lf_norm_try(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, const int i) {
    const ggml_tensor * x = nullptr;
    const ggml_tensor * w = nullptr;
    if (!ggml_kperf_on(GGML_KPERF_QWEN35MOE_DECQ8) || !q35moe_lf_device(ctx) || !q35moe_lf_norm_nodes(cgraph, i, &x, &w)) {
        return false;
    }
    const ggml_tensor * mul = cgraph->nodes[i + 1];
    // a block reads its row of x before it writes that row of the output
    if (!ggml_q35moe_fuse_marked(mul) || !q35moe_decq8_rows(cgraph, i + 2, mul) || !q35moe_disjoint(mul, x, true)) {
        return false;
    }
    block_q8_1 * y = q35moe_decq8_keep(ctx, mul, mul->ne[0], mul->ne[1], mul);
    if (y == nullptr) {
        return false;
    }
    q35moe_lf_trace(GGML_KPERF_QWEN35MOE_DECQ8, "norm", mul);
    q35moe_lf_norm<false, true><<<x->ne[1], 512, 32*sizeof(float), ctx.stream()>>>((const float *) x->data, nullptr, nullptr,
        x->nb[1]/sizeof(float), 0, (float *) mul->data, (const float *) w->data, q35moe_lf_n_embd, q35moe_lf_eps(cgraph->nodes[i]), y);
    CUDA_CHECK(cudaGetLastError());
    return true;
}

// qwen35moe.addnorm: ADD (marked), RMS_NORM, MUL at nodes i..i + 2; returns the nodes to skip, 0 if not taken
static int q35moe_lf_addnorm_try(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, const int i) {
    const ggml_tensor * add = cgraph->nodes[i];
    if (!ggml_kperf_on(GGML_KPERF_QWEN35MOE_ADDNORM) || !ggml_q35moe_fuse_marked(add) || !q35moe_lf_device(ctx) || i + 2 >= cgraph->n_nodes) {
        return 0;
    }
    const ggml_tensor * x = nullptr;
    const ggml_tensor * w = nullptr;
    if (cgraph->nodes[i + 1]->src[0] != add || !q35moe_lf_norm_nodes(cgraph, i + 1, &x, &w)) {
        return 0;
    }
    const ggml_tensor * a = add->src[0];
    const ggml_tensor * b = add->src[1];
    if (add->type != GGML_TYPE_F32 || a->type != GGML_TYPE_F32 || b->type != GGML_TYPE_F32 || !ggml_are_same_shape(a, add) || !ggml_are_same_shape(b, add) ||
            !ggml_is_contiguous(add) || !q35moe_lf_aligned(add->data) || a->nb[0] != sizeof(float) || b->nb[0] != sizeof(float) ||
            !ggml_cuda_is_aligned(a, 16) || !ggml_cuda_is_aligned(b, 16)) {
        return 0;
    }
    const ggml_tensor * mul = cgraph->nodes[i + 2];
    // the sum and the output of the norm may take the memory of a or b (the allocator makes the add in place, or gives the norm the memory of a
    // source that the add read last): a thread reads its 4 values of both sources before it writes those 4 values of the sum and of the output,
    // as k_bin_bcast and rms_norm_f32 do. The output may also take the rows of the sum (norm and product in place when nothing else reads the
    // sum): a thread writes its 4 values of the sum, then those of the output, as the stock nodes leave that memory.
    if (!q35moe_disjoint(add, a, true) || !q35moe_disjoint(add, b, true) || !q35moe_disjoint(mul, a, true) || !q35moe_disjoint(mul, b, true) ||
            !q35moe_disjoint(mul, add, true)) {
        return 0;
    }
    block_q8_1 * y = nullptr;
    if (ggml_kperf_on(GGML_KPERF_QWEN35MOE_DECQ8) && ggml_q35moe_fuse_marked(mul) && q35moe_decq8_rows(cgraph, i + 3, mul)) {
        y = q35moe_decq8_keep(ctx, mul, mul->ne[0], mul->ne[1], mul);
    }
    q35moe_lf_trace(GGML_KPERF_QWEN35MOE_ADDNORM, "addnorm", mul);
    const dim3 grid(add->ne[1], 1, 1);
    const float eps = q35moe_lf_eps(cgraph->nodes[i + 1]);
    if (y != nullptr) {
        q35moe_lf_trace(GGML_KPERF_QWEN35MOE_DECQ8, "addnorm", mul);
        q35moe_lf_norm<true, true><<<grid, 512, 32*sizeof(float), ctx.stream()>>>((const float *) a->data, (const float *) b->data, (float *) add->data,
            a->nb[1]/sizeof(float), b->nb[1]/sizeof(float), (float *) mul->data, (const float *) w->data, q35moe_lf_n_embd, eps, y);
    } else {
        q35moe_lf_norm<true, false><<<grid, 512, 32*sizeof(float), ctx.stream()>>>((const float *) a->data, (const float *) b->data, (float *) add->data,
            a->nb[1]/sizeof(float), b->nb[1]/sizeof(float), (float *) mul->data, (const float *) w->data, q35moe_lf_n_embd, eps, nullptr);
    }
    CUDA_CHECK(cudaGetLastError());
    return 2;
}

//
// gated norm of the delta net blocks
//

// qwen35_post1 (one warp per head of 128 values, 4 values per lane) that also writes the Q8_1 copy of its output
template <bool use_sigmoid>
__launch_bounds__(WARP_SIZE, 1)
static __global__ void q35moe_lf_post1(const float * x_ptr, const float * w_ptr, const float * z_ptr, float * dst_ptr, const int ncols, const float eps,
        const int n_heads_tok, const int z_stride_tok, block_q8_1 * y) {
    constexpr int vec = ggml_qwen35_head_dim / WARP_SIZE;
    static_assert(vec == 4, "the norm reads one float4 per thread");
    const float * GGML_CUDA_RESTRICT x   = x_ptr;
    const float * GGML_CUDA_RESTRICT w   = w_ptr;
    const float * GGML_CUDA_RESTRICT z   = z_ptr;
    float       * GGML_CUDA_RESTRICT dst = dst_ptr;

    const int i0  = blockIdx.x*ggml_qwen35_head_dim + threadIdx.x*vec;
    const int tok = blockIdx.x / n_heads_tok;
    const int hl  = blockIdx.x % n_heads_tok;
    const int zi0 = tok*z_stride_tok + hl*ggml_qwen35_head_dim + threadIdx.x*vec;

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

    auto gate = [](const float g) {
        if constexpr (use_sigmoid) {
            return 1.0f / (1.0f + expf(-g));
        } else {
            return ggml_cuda_op_silu_single(g);
        }
    };

    float4 o;
    o.x = gate(z[zi0 + 0]) * r.x;
    o.y = gate(z[zi0 + 1]) * r.y;
    o.z = gate(z[zi0 + 2]) * r.z;
    o.w = gate(z[zi0 + 3]) * r.w;
    dst[i0 + 0] = o.x;
    dst[i0 + 1] = o.y;
    dst[i0 + 2] = o.z;
    dst[i0 + 3] = o.w;

    q35moe_decq8_store4(o, y, i0/QK8_1, threadIdx.x % 8);
}

// qwen35moe.decq8, gated norm: the post1 op (marked) at node i; true if the kernel ran (the graph loop then does not compute the node)
static bool q35moe_lf_post1_try(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, const int i) {
    const ggml_tensor * op = cgraph->nodes[i];
    if (op->op != GGML_OP_CUSTOM || !ggml_q35moe_fuse_marked(op) || !ggml_kperf_on(GGML_KPERF_QWEN35MOE_DECQ8) || !q35moe_lf_device(ctx) ||
            !qwen35_post1_supported(ctx.device, op)) {
        return false;
    }
    // the consumer reads the heads of a token as one row
    const ggml_tensor * src = q35moe_decq8_consumer(cgraph, i + 1, op);
    if (src == nullptr) {
        return false;
    }
    const int64_t ne0   = src->ne[0];
    const int64_t nrows = ggml_nrows(src);
    if (ne0 % ggml_qwen35_head_dim != 0 || nrows < 1 || nrows > q35moe_lf_max_rows) {
        return false;
    }
    block_q8_1 * y = q35moe_decq8_keep(ctx, op, ne0, nrows, op);
    if (y == nullptr) {
        return false;
    }
    q35moe_lf_trace(GGML_KPERF_QWEN35MOE_DECQ8, "post1", op);
    const int   n           = ggml_nelements(op->src[0]);
    const float eps         = ggml_get_op_params_f32(op, ggml_qwen35_post1_slot_eps);
    const bool  use_sigmoid = (ggml_get_op_params_i32(op, ggml_qwen35_post1_slot_flags) & ggml_qwen35_post1_flag_sigmoid) != 0;
    int n_heads_tok = 0, z_stride_tok = 0;
    qwen35_post1_z_strides(op->src[2], n, n_heads_tok, z_stride_tok);
    if (use_sigmoid) {
        q35moe_lf_post1<true><<<n/ggml_qwen35_head_dim, WARP_SIZE, 0, ctx.stream()>>>(
            static_cast<const float *>(op->src[0]->data), static_cast<const float *>(op->src[1]->data), static_cast<const float *>(op->src[2]->data),
            static_cast<float *>(op->data), ggml_qwen35_head_dim, eps, n_heads_tok, z_stride_tok, y);
    } else {
        q35moe_lf_post1<false><<<n/ggml_qwen35_head_dim, WARP_SIZE, 0, ctx.stream()>>>(
            static_cast<const float *>(op->src[0]->data), static_cast<const float *>(op->src[1]->data), static_cast<const float *>(op->src[2]->data),
            static_cast<float *>(op->data), ggml_qwen35_head_dim, eps, n_heads_tok, z_stride_tok, y);
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}

//
// attention gate
//

// unary_gated_op_kernel<op_sigmoid>: sigmoid(gate)*attn, rows of ncols values, 4 values per thread
static __global__ void q35moe_lf_sgate(const float * gate, const float * attn, float * dst, const int ncols, block_q8_1 * y) {
    const int row = blockIdx.y;
    const int i0  = 4*(blockIdx.x*blockDim.x + threadIdx.x);
    if (i0 >= ncols) {
        return;
    }
    const int64_t i_row = (int64_t) row*ncols + i0;
    const float4 g = *(const float4 *) (gate + i_row);
    const float4 a = *(const float4 *) (attn + i_row);
    float4 o;
    o.x = (1.0f / (1.0f + expf(-g.x))) * a.x;
    o.y = (1.0f / (1.0f + expf(-g.y))) * a.y;
    o.z = (1.0f / (1.0f + expf(-g.z))) * a.z;
    o.w = (1.0f / (1.0f + expf(-g.w))) * a.w;
    *(float4 *) (dst + i_row) = o;

    q35moe_decq8_store4(o, y, i_row/QK8_1, (i0 % QK8_1)/4);
}

// qwen35moe.decq8, attention gate: UNARY sigmoid at node i, MUL (marked) at node i + 1 that ggml_cuda_can_fuse() accepted; true if the kernel ran
static bool q35moe_lf_sgate_try(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, const int i) {
    const ggml_tensor * sig  = cgraph->nodes[i];
    const ggml_tensor * mul  = cgraph->nodes[i + 1];
    if (!ggml_kperf_on(GGML_KPERF_QWEN35MOE_DECQ8) || !ggml_q35moe_fuse_marked(mul) || !q35moe_lf_device(ctx) ||
            ggml_get_unary_op(sig) != GGML_UNARY_OP_SIGMOID || (mul->src[0] != sig && mul->src[1] != sig)) {
        return false;
    }
    const ggml_tensor * gate = sig->src[0];
    const ggml_tensor * attn = mul->src[0] == sig ? mul->src[1] : mul->src[0];
    if (mul->type != GGML_TYPE_F32 || gate->type != GGML_TYPE_F32 || attn->type != GGML_TYPE_F32 || !ggml_is_contiguous(gate) || !ggml_is_contiguous(attn) ||
            !ggml_is_contiguous(mul) || !ggml_are_same_shape(gate, attn) || !ggml_are_same_shape(mul, attn) ||
            mul->ne[0] % 512 != 0 || ggml_nrows(mul) < 1 || ggml_nrows(mul) > q35moe_lf_max_rows ||
            !q35moe_lf_aligned(gate->data) || !q35moe_lf_aligned(attn->data) || !q35moe_lf_aligned(mul->data)) {
        return false;
    }
    // a thread reads the 4 values of gate and attn that it then writes in the output
    if (!q35moe_decq8_rows(cgraph, i + 2, mul) || !q35moe_disjoint(mul, gate, true) || !q35moe_disjoint(mul, attn, true)) {
        return false;
    }
    block_q8_1 * y = q35moe_decq8_keep(ctx, mul, mul->ne[0], ggml_nrows(mul), mul);
    if (y == nullptr) {
        return false;
    }
    q35moe_lf_trace(GGML_KPERF_QWEN35MOE_DECQ8, "sgate", mul);
    const int ncols = mul->ne[0];
    const dim3 grid(ncols/(4*128), ggml_nrows(mul), 1);
    q35moe_lf_sgate<<<grid, 128, 0, ctx.stream()>>>((const float *) gate->data, (const float *) attn->data, (float *) mul->data, ncols, y);
    CUDA_CHECK(cudaGetLastError());
    return true;
}

//
// end of the feed-forward and the norm of the next block
//

// One token per block of 512 threads, a thread owns the 4 values 4*tid..4*tid + 3: each value as q35moe_ffnm_sum, then the norm of the token
// as q35moe_lf_norm (rms_norm_f32<512, 1, true, true>)
template <bool q8>
__launch_bounds__(512, 1)
static __global__ void q35moe_lf_sumnorm(const float * d_exps, const float * weights_ptr, const float * d_shexp, const float * gate, const float * res,
        float * out, float * dst, const float * mul, const int ncols, const float eps, block_q8_1 * y) {
    constexpr int block_size = 512;
    const int t   = blockIdx.x;
    const int tid = threadIdx.x;

    extern __shared__ float s_sum[];

    const float * weights = weights_ptr + t*q35moe_n_used;
    const float   g       = gate[t];

    float v[4];
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        const int row = 4*tid + c;
        const float * experts = d_exps + t*q35moe_n_used*q35moe_n_embd + row;

        float s = experts[0] * weights[0];
#pragma unroll
        for (int k = 1; k < q35moe_n_used; ++k) {
            s = fmaf(experts[k*q35moe_n_embd], weights[k], s);
        }

        const float shexp = d_shexp[t*q35moe_n_embd + row];
        const float r     = res[t*q35moe_n_embd + row];
        float prod, part, o;
        // explicit instructions, the stock nodes are a MUL and two ADD: no contraction
        asm("v_mul_f32_e32 %0, %1, %2" : "=v"(prod) : "v"(shexp), "v"(g));
        asm("v_add_f32_e32 %0, %1, %2" : "=v"(part) : "v"(s), "v"(prod));
        asm("v_add_f32_e32 %0, %1, %2" : "=v"(o) : "v"(part), "v"(r));
        v[c] = o;
    }

    const int      ncols4 = ncols / 4;
    const float4 * mul4   = (const float4 *) mul;
    float4 *       dst4   = (float4 *) (dst + (int64_t) t*ncols);

    float4 xs[1];
    float  tmp = 0.0f;

#pragma unroll
    for (int k = 0; k < 1; k++) {
        const int i = tid + k*block_size;
        if (i < ncols4) {
            xs[k] = make_float4(v[0], v[1], v[2], v[3]);
            ((float4 *) (out + (int64_t) t*ncols))[i] = xs[k];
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

    if constexpr (q8) {
        q35moe_decq8_store4(r, y, ((int64_t) t*ncols + 4*tid)/QK8_1, tid % 8);
    }
}

// qwen35moe.sumnorm: the ffnm op (marked) at node i, RMS_NORM and MUL of the next block at nodes i + 1, i + 2; returns the nodes to skip, 0 if not taken
static int q35moe_lf_sumnorm_try(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, const int i) {
    ggml_tensor * op = cgraph->nodes[i];
    if (op->op != GGML_OP_CUSTOM || !ggml_q35moe_fuse_marked(op) || !ggml_kperf_on(GGML_KPERF_QWEN35MOE_SUMNORM) || !q35moe_lf_device(ctx) ||
            i + 2 >= cgraph->n_nodes || !q35moe_ffnm_supported(ctx.device, op) || ggml_q35moe_ffn_no_res(op)) {
        return 0;
    }
    const ggml_tensor * x = nullptr;
    const ggml_tensor * w = nullptr;
    if (cgraph->nodes[i + 1]->src[0] != op || !q35moe_lf_norm_nodes(cgraph, i + 1, &x, &w)) {
        return 0;
    }
    const ggml_tensor * res = op->src[GGML_Q35MOE_FFN1_RES];
    const ggml_tensor * mul = cgraph->nodes[i + 2];
    if (!ggml_is_contiguous(op) || op->ne[0] != q35moe_n_embd || !q35moe_lf_aligned(op->data) || !ggml_is_contiguous(res)) {
        return 0;
    }
    // the last launch reads res (the other inputs are scratch of the op) and writes the op output and the norm output; both may take the
    // memory of res (a thread reads its 4 values of res before it writes those 4 values), and the norm output the rows of the op output (the
    // output norm of the last block runs in place: a thread writes its 4 values of the op output, then those of the norm output)
    if (!q35moe_disjoint(op, res, true) || !q35moe_disjoint(mul, res, true) || !q35moe_disjoint(mul, op, true)) {
        return 0;
    }
    block_q8_1 * y = nullptr;
    if (ggml_kperf_on(GGML_KPERF_QWEN35MOE_DECQ8) && ggml_q35moe_fuse_marked(mul) && q35moe_decq8_rows(cgraph, i + 3, mul)) {
        y = q35moe_decq8_keep(ctx, mul, mul->ne[0], mul->ne[1], mul);
    }
    q35moe_lf_trace(GGML_KPERF_QWEN35MOE_SUMNORM, "sumnorm", mul);
    if (y != nullptr) {
        q35moe_lf_trace(GGML_KPERF_QWEN35MOE_DECQ8, "sumnorm", mul);
    }
    const float eps = q35moe_lf_eps(cgraph->nodes[i + 1]);
    float * out = (float *) op->data;
    float * dst = (float *) mul->data;
    const float * mw = (const float *) w->data;
    cudaStream_t stream = ctx.stream();
    const q35moe_ffnm_last last = [&](const float * d_exps, const float * weights, const float * d_shexp, const float * gate, const float * r, const int n_tok) {
        if (y != nullptr) {
            q35moe_lf_sumnorm<true><<<n_tok, 512, 32*sizeof(float), stream>>>(d_exps, weights, d_shexp, gate, r, out, dst, mw, q35moe_lf_n_embd, eps, y);
        } else {
            q35moe_lf_sumnorm<false><<<n_tok, 512, 32*sizeof(float), stream>>>(d_exps, weights, d_shexp, gate, r, out, dst, mw, q35moe_lf_n_embd, eps, nullptr);
        }
    };
    q35moe_ffnm_launch(ctx, op, &last);
    return 2;
}

//
// end of the attention blocks
//

// One warp per row of 64 values of the attention output: fwht_cuda<64, float> (2 values per lane, the scale, the shuffle stages, the last
// stage in registers), then unary_gated_op_kernel<op_sigmoid>: sigmoid(gate)*value, the gate read where the CPY of the stock graph reads it.
// q8: the Q8_1 copy of the product in the layout of quantize_q8_1, one value per lane as there.
template <bool q8>
__launch_bounds__(4*WARP_SIZE, 1)
static __global__ void q35moe_lf_attnpost(const float * src, const char * gate, const int64_t g_ne0, const int64_t g_ne1,
        const int64_t g_nb0, const int64_t g_nb1, const int64_t g_nb2, float * dst, const int64_t n_rows, const float scale, block_q8_1 * y) {
    constexpr int N = 64;
    constexpr int warp_size = WARP_SIZE;
    constexpr int el_w = N / warp_size;
    static_assert(WARP_SIZE == QK8_1 && N % QK8_1 == 0, "q8: a row is whole Q8_1 blocks, one register of the warp holds the values of a block and a lane writes one of them");

    const int64_t r = (int64_t) blockIdx.x * blockDim.y + threadIdx.y;
    if (r >= n_rows) {
        return;
    }
    src += r * N;

    float     reg[el_w];
    const int lane = threadIdx.x;
    q35moe_fwht64_row(src, scale, lane, reg);

#pragma unroll
    for (int i = 0; i < el_w; ++i) {
        const int64_t e  = r * N + i * warp_size + lane;
        const int64_t i0 = e % g_ne0;
        const int64_t i1 = (e / g_ne0) % g_ne1;
        const int64_t i2 = e / (g_ne0 * g_ne1);
        const float   g  = *(const float *) (gate + i0*g_nb0 + i1*g_nb1 + i2*g_nb2);
        const float   o  = (1.0f / (1.0f + expf(-g))) * reg[i];
        dst[e] = o;

        if constexpr (q8) {
            float amax = fabsf(o);
            amax = warp_reduce_max<QK8_1>(amax);
            const float  d = amax / 127.0f;
            const int8_t q = amax == 0.0f ? 0 : roundf(o / d);
            const int  sum = warp_reduce_sum<QK8_1>((int) q);
            const int64_t ib = e / QK8_1;
            y[ib].qs[lane] = q;
            if (lane == 0) {
                y[ib].ds = make_half2(d, d * sum);
            }
        }
    }
}

// True if the views from view back to base (each one a view of the one before it, src[0]) have one reader each: base only the first view,
// each view only the next one, view only reader. view == base: base has only reader.
static bool q35moe_lf_view_chain(const ggml_cgraph * cgraph, const ggml_tensor * base, const ggml_tensor * view, const ggml_tensor * reader) {
    const ggml_tensor * t = view;
    while (t != base) {
        if (!ggml_cuda_is_view_or_noop(t) || t->view_src != base || t->src[0] == nullptr || !q35moe_read_only_by(cgraph, t, reader)) {
            return false;
        }
        reader = t;
        t      = t->src[0];
    }
    return q35moe_read_only_by(cgraph, base, reader);
}

// The chain of qwen35moe.attnpost and qwen35moe.pfattnpost: MUL_MAT (Hadamard of 64) at node i, views, CONT (the gate made contiguous), UNARY sigmoid, MUL (marked) of the attention output and the sigmoid.
// Each intermediate node has one reader, the next node of the chain.
struct q35moe_lf_attnpost_chain {
    const ggml_tensor * src = nullptr; // the attention output before the rotation
    const ggml_tensor * g   = nullptr; // the gate before its copy
    const ggml_tensor * mul = nullptr; // the output
    int                 k   = 0;       // node of the copy, the MUL is node k + 2
};

static bool q35moe_lf_attnpost_match(const ggml_cgraph * cgraph, const int i, q35moe_lf_attnpost_chain & c) {
    const ggml_tensor * mm = cgraph->nodes[i];
    if (!ggml_cuda_op_mul_mat_use_fwht(mm) || mm->ne[0] != 64) {
        return false;
    }
    const ggml_tensor * src = mm->src[1];
    if (src->type != GGML_TYPE_F32 || mm->type != GGML_TYPE_F32 || !ggml_is_contiguous(src) || !ggml_is_contiguous(mm)) {
        return false;
    }
    // the views after the product, then the three nodes
    int k = i + 1;
    while (k < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[k])) {
        ++k;
    }
    if (k + 2 >= cgraph->n_nodes) {
        return false;
    }
    const ggml_tensor * cpy = cgraph->nodes[k];
    const ggml_tensor * sig = cgraph->nodes[k + 1];
    const ggml_tensor * mul = cgraph->nodes[k + 2];
    // the copy of the gate has memory of its own: a CPY writes into its second source, which other nodes may read
    if (cpy->op != GGML_OP_CONT || cpy->view_src != nullptr) {
        return false;
    }
    if (sig->op != GGML_OP_UNARY || ggml_get_unary_op(sig) != GGML_UNARY_OP_SIGMOID || sig->src[0] != cpy || mul->op != GGML_OP_MUL ||
            !ggml_q35moe_fuse_marked(mul) || mul->src[1] != sig) {
        return false;
    }
    // the attention value: a contiguous view of the product with the shape of the gate
    const ggml_tensor * val = mul->src[0];
    if (val->data != mm->data || val->view_src != mm || !ggml_is_contiguous(val) || ggml_nelements(val) != ggml_nelements(mm)) {
        return false;
    }
    const ggml_tensor * g = cpy->src[0];
    if (g->type != GGML_TYPE_F32 || cpy->type != GGML_TYPE_F32 || sig->type != GGML_TYPE_F32 || mul->type != GGML_TYPE_F32 ||
            !ggml_is_contiguous(cpy) || !ggml_is_contiguous(mul) || !ggml_are_same_shape(cpy, val) || !ggml_are_same_shape(mul, val) ||
            ggml_nelements(g) != ggml_nelements(cpy) || g->ne[3] != 1 || g->nb[0] != sizeof(float)) {
        return false;
    }
    // the readers in the whole graph: the product only by its views up to the MUL, the copy only by the sigmoid, the sigmoid only by the MUL
    if (!q35moe_lf_view_chain(cgraph, mm, val, mul) || !q35moe_read_only_by(cgraph, cpy, sig) || !q35moe_read_only_by(cgraph, sig, mul)) {
        return false;
    }
    // the output may take the memory of the attention output that the product read last (a warp reads its row of 64 values before it
    // writes that row), never memory of the gate: the gate rows of other warps are read from it at other offsets
    if (!q35moe_disjoint(mul, src, true) || !q35moe_disjoint(mul, g, false)) {
        return false;
    }
    c.src = src;
    c.g   = g;
    c.mul = mul;
    c.k   = k;
    return true;
}

// qwen35moe.attnpost: the chain in a decode batch; returns the nodes to skip, 0 if not taken
static int q35moe_lf_attnpost_try(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, const int i) {
    q35moe_lf_attnpost_chain c;
    if ((!ggml_kperf_on(GGML_KPERF_QWEN35MOE_ATTNPOST) && !ggml_kperf_on(GGML_KPERF_QWEN35MOE_PFATTNPOST)) || !q35moe_lf_device(ctx) ||
            !q35moe_lf_attnpost_match(cgraph, i, c)) {
        return 0;
    }
    // qwen35moe.pfattnpost: the chain in a prompt ubatch, the graph code marks the MUL with the entry
    if (ggml_q35moe_fuse_entry(c.mul) == GGML_KPERF_QWEN35MOE_PFATTNPOST) {
        return q35moe_pfq8_attnpost_try(ctx, cgraph, i, c.k, c.src, c.g, c.mul);
    }
    if (!ggml_kperf_on(GGML_KPERF_QWEN35MOE_ATTNPOST) || ggml_nrows(c.mul) > q35moe_lf_max_rows) {
        return 0;
    }
    const ggml_tensor * g   = c.g;
    const ggml_tensor * mul = c.mul;
    block_q8_1 * y = nullptr;
    if (ggml_kperf_on(GGML_KPERF_QWEN35MOE_DECQ8) && mul->ne[0] % MATRIX_ROW_PADDING == 0 && q35moe_decq8_rows(cgraph, c.k + 3, mul)) {
        y = q35moe_decq8_keep(ctx, mul, mul->ne[0], ggml_nrows(mul), mul);
    }
    if (ggml_kperf_trace(GGML_KPERF_QWEN35MOE_ATTNPOST)) {
        GGML_LOG_INFO("Q35MOE_ATTNPOST_HIT %s n=%lld rows=%lld copy=%d\n", mul->name, (long long) mul->ne[0], (long long) ggml_nrows(mul), y != nullptr);
    }
    if (y != nullptr) {
        q35moe_lf_trace(GGML_KPERF_QWEN35MOE_DECQ8, "attnpost", mul);
    }
    const int64_t n_rows = ggml_nelements(mul) / 64;
    const dim3 grid((n_rows + 3) / 4, 1, 1);
    const dim3 block(WARP_SIZE, 4, 1);
    const float scale = 1 / sqrtf(64);
    if (y != nullptr) {
        q35moe_lf_attnpost<true><<<grid, block, 0, ctx.stream()>>>((const float *) c.src->data, (const char *) g->data, g->ne[0], g->ne[1],
            g->nb[0], g->nb[1], g->nb[2], (float *) mul->data, n_rows, scale, y);
    } else {
        q35moe_lf_attnpost<false><<<grid, block, 0, ctx.stream()>>>((const float *) c.src->data, (const char *) g->data, g->ne[0], g->ne[1],
            g->nb[0], g->nb[1], g->nb[2], (float *) mul->data, n_rows, scale, nullptr);
    }
    CUDA_CHECK(cudaGetLastError());
    return c.k + 2 - i;
}
