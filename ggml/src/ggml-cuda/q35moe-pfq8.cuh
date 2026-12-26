#pragma once

// Include from ggml-cuda.cu after mmq.cuh and unary.cuh.

#include "ggml-q35moe-ffn.h"
#include "q35moe-common.cuh"
#include "qwen4-gdn-ring.h"

// qwen35moe.pfq8: in a prompt ubatch the node that makes the input of a dense Q8_0 product also writes the Q8_1 copy of that input,
// with the values, scales and layout of quantize_mmq_q8_1<MMQ_Q8_1_DS_LAYOUT_D4> (blocks of 128 values per column, 32 values per scale).
// The product then takes the copy (q35moe_pfq8_take in q35moe-qshare.cuh) and does not quantize. The producers:
//   block norms:          RMS_NORM, MUL(norm weight) of 2048 values -> attn_qkv + attn_gate, attn_q / k / v, ffn_up_shexp + ffn_gate_shexp
//   gated norm (delta net blocks): RMS_NORM, MUL(ssm_norm), SILU(z), MUL of heads of 128 values -> ssm_out; the kernel writes the last
//                         MUL only, so it takes a node that the graph code marked (ggml_q35moe_fuse_mark: not with an eval callback)
//   attention gate:       SIGMOID(gate), MUL(attention) -> attn_output
// qwen35moe.pfattnpost: the attention gate kernel also runs the Hadamard product of the attention output and reads the gate where its copy node reads it (q35moe_pfq8_attnpost_try, the nodes are matched in q35moe-lfuse.cuh).
// The copy sits in the buffers of qwen35moe.qshare (ggml_cuda_qshare in common.cuh) and is kept like a copy that a product made: the
// graph loop drops it when a later node may write into the input. The F32 output is still written. The products of 2048 values share
// the copy as with qwen35moe.qshare; the shared expert reads the norm of the routed experts only if it runs first (qwen35moe.ffntail).
// qwen35moe.pfq8_nof32: the gated norm and the attention gate of pfattnpost write no F32 output when the product is its only reader, and run that product in their own step (q35moe_pfq8_nof32).
// qwen35.pfaddnorm: the residual add before a block norm of qwen35 (2560 values per token, from 9 tokens) runs in the norm kernel
// (k_bin_bcast<op_add>: one float add per value), which writes the sum (the residual stream) and the norm; the RMS_NORM node is not written,
// so the graph code marks the ADD with the entry (ggml_q35moe_fuse_mark_entry). At 2560 values rms_norm_f32 takes 1024 threads: threads 0..639 hold one float4,
// the others add 0 to the block sum.
// qwen35moe.pfres: the same for the residual add after the attention of qwen35moe prompts (2048 values, from 64 tokens); with
// qwen35moe.pfq8 on, the kernel also writes the Q8_1 copy of the norm for the shared expert gate and up.
// qwen35moe.actq8: the kernel of qwen35moe.pfres also writes the Q8_1 blocks with sums of the norm, the blocks of a token in a row (ggml_cuda_actq8 in common.cuh).
// The gate and up products of the routed experts read the blocks of the token of a column (q35moe-exptail.cuh), so no scatter quantize runs.

// ggml-cuda.cu
static bool ggml_cuda_is_view_or_noop(const ggml_tensor * t);
static bool ggml_cuda_mul_mat_takes_pfq8(ggml_backend_cuda_context & ctx, const ggml_tensor * node);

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

// qwen35moe.actq8: the 4 values of a thread as quantize_mmq_q8_1<MMQ_Q8_1_DS_LAYOUT_DS4> stores them in block ibs of ys, and as q35moe_pfq8_store stores them in block ib of y (nullptr for none).
// The two layouts have the same scale and the same quantized values; the block with sums also holds scale * sum of the 32 quantized values.
static __device__ __forceinline__ void q35moe_actq8_store(const float4 xi, block_q8_1_mmq * y, const int64_t ib, block_q8_1_mmq * ys, const int64_t ibs, const int iqs) {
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

    int sum_q = int(q.x) + int(q.y) + int(q.z) + int(q.w);

#pragma unroll
    for (int offset = 32/8; offset > 0; offset >>= 1) {
        sum_q += __shfl_xor(sum_q, offset, WARP_SIZE);
    }

    const float sum = d * float(sum_q);

    ((char4 *) ys[ibs].qs)[iqs/4] = q;
    if (iqs % 32 == 0) {
        ys[ibs].ds4[iqs/32] = make_half2(d, sum);
    }
    if (y != nullptr) {
        ((char4 *) y[ib].qs)[iqs/4] = q;
        if (iqs % 32 == 0) {
            y[ib].d4[iqs/32] = d;
        }
    }
}

// block norm: the do_vec path of rms_norm_f32<block_size, 1, true, true> for one row of ncols <= 4*block_size values per block and a
// weight row that all rows share (512 threads for 2048 values, 1024 for 2560). add: x = x + b as k_bin_bcast<op_add>, x is written to sum.
// y: the Q8_1 copy, nullptr for none.
template <int block_size, bool add, bool ds4 = false, bool f32 = true>
static __global__ void q35moe_pfq8_norm(const float * x, const float * b, float * sum, const int64_t stride_b, float * dst, const int ncols,
        const int64_t stride_row, const float eps, const float * mul, block_q8_1_mmq * y, const int nrows) {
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
            if constexpr (add) {
                const float4 u = x4[i];
                const float4 v = ((const float4 *) (b + row*stride_b))[i];
                xs[k].x = u.x + v.x;
                xs[k].y = u.y + v.y;
                xs[k].z = u.z + v.z;
                xs[k].w = u.w + v.w;
                ((float4 *) (sum + (int64_t) row*ncols))[i] = xs[k];
            } else {
                xs[k] = x4[i];
            }
            tmp += xs[k].x*xs[k].x + xs[k].y*xs[k].y + xs[k].z*xs[k].z + xs[k].w*xs[k].w;
        }
    }
    tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);
    const float scale = rsqrtf(tmp / ncols + eps);

    // ncols4 is a multiple of 32: a warp has values in all lanes or in none
    if (tid >= ncols4) {
        return;
    }
    float4 r = make_float4(scale*xs[0].x, scale*xs[0].y, scale*xs[0].z, scale*xs[0].w);
    const float4 m = mul4[tid];
    r.x *= m.x;
    r.y *= m.y;
    r.z *= m.z;
    r.w *= m.w;
    if constexpr (f32) {
        dst4[tid] = r;
    }

    // A warp holds one block. Dense XS indexes the blocks by K first, then token.
    if constexpr (ds4) {
        q35moe_actq8_store(r, nullptr, 0, y, (int64_t) (tid/32)*nrows + row, (4*tid) % QK8_1_MMQ);
    } else if (y != nullptr) {
        q35moe_pfq8_store(r, y, (int64_t) (tid/32)*nrows + row, (4*tid) % QK8_1_MMQ);
    }
}

// qwen35moe.actq8: q35moe_pfq8_norm<512, true> (the same statements) that also writes the blocks with sums of the norm to ys, the ncols/128 blocks of a row one after the other.
static __global__ void q35moe_actq8_norm(const float * x, const float * b, float * sum, const int64_t stride_b, float * dst, const int ncols,
        const int64_t stride_row, const float eps, const float * mul, block_q8_1_mmq * y, block_q8_1_mmq * ys, const int nrows) {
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
            const float4 u = x4[i];
            const float4 v = ((const float4 *) (b + row*stride_b))[i];
            xs[k].x = u.x + v.x;
            xs[k].y = u.y + v.y;
            xs[k].z = u.z + v.z;
            xs[k].w = u.w + v.w;
            ((float4 *) (sum + (int64_t) row*ncols))[i] = xs[k];
            tmp += xs[k].x*xs[k].x + xs[k].y*xs[k].y + xs[k].z*xs[k].z + xs[k].w*xs[k].w;
        }
    }
    tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);
    const float scale = rsqrtf(tmp / ncols + eps);

    // ncols4 is a multiple of 32: a warp has values in all lanes or in none
    if (tid >= ncols4) {
        return;
    }
    float4 r = make_float4(scale*xs[0].x, scale*xs[0].y, scale*xs[0].z, scale*xs[0].w);
    const float4 m = mul4[tid];
    r.x *= m.x;
    r.y *= m.y;
    r.z *= m.z;
    r.w *= m.w;
    dst4[tid] = r;

    // a warp holds the 128 values of one block_q8_1_mmq
    q35moe_actq8_store(r, y, (int64_t) (tid/32)*nrows + row, ys, (int64_t) row*(ncols/QK8_1_MMQ) + tid/32, (4*tid) % QK8_1_MMQ);
}

// gated norm of the delta net blocks: the do_vec path of rms_norm_f32<32, 1, true, true> for one head of 128 values per warp, then
// unary_gated_op_kernel<op_silu / op_sigmoid>: gate(z)*norm. x, z: [128, n_heads, n_seq_tokens, n_seqs] with row strides, dst contiguous.
// f32: the F32 output is written (not with qwen35moe.pfq8_nof32).
template <bool f32, bool use_sigmoid, bool ds4 = false>
static __global__ void q35moe_pfq8_gnorm(const float * x, const float * z, float * dst, const int ncols, const int n_heads, const int n_seq_tokens,
        const int64_t stride_row, const int64_t stride_channel, const int64_t stride_sample,
        const int64_t z_stride_row, const int64_t z_stride_channel, const int64_t z_stride_sample,
        const float eps, const float * mul, block_q8_1_mmq * y, const int n_tokens) {
    const int lane  = threadIdx.x % WARP_SIZE;
    const int head  = blockIdx.x*(blockDim.x/WARP_SIZE) + threadIdx.x/WARP_SIZE;
    const int token = blockIdx.y; // channel + sample*n_seq_tokens
    if (head >= n_heads) {
        return;
    }
    const int channel = token % n_seq_tokens;
    const int sample  = token / n_seq_tokens;

    const float * xc   = x + sample*stride_sample + channel*stride_channel + head*stride_row;
    const float * zc   = z + sample*z_stride_sample + channel*z_stride_channel + head*z_stride_row;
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

    const float4 g = ((const float4 *) zc)[lane];
    auto gate = [](const float v) {
        if constexpr (use_sigmoid) {
            return 1.0f / (1.0f + expf(-v));
        } else {
            return ggml_cuda_op_silu_single(v);
        }
    };
    float4 o;
    o.x = gate(g.x) * r.x;
    o.y = gate(g.y) * r.y;
    o.z = gate(g.z) * r.z;
    o.w = gate(g.w) * r.w;
    if constexpr (f32) {
        ((float4 *) (dst + i_row))[lane] = o;
    }

    // A head is one block of 128 values. Both dense layouts store tokens next to each other.
    if constexpr (ds4) {
        q35moe_actq8_store(o, nullptr, 0, y, (int64_t) head*n_tokens + token, 4*lane);
    } else {
        q35moe_pfq8_store(o, y, (int64_t) head*n_tokens + token, 4*lane);
    }
}

// attention gate: unary_gated_op_kernel<op_sigmoid>, sigmoid(gate)*attn, rows of ncols values, 4 values per thread
template <bool ds4>
static __global__ void q35moe_pfq8_sgate(const float * gate, const float * attn, float * dst, const int ncols, block_q8_1_mmq * y, const int n_tokens,
        const int64_t stride_head, const int64_t stride_token) {
    const int token = blockIdx.y;
    const int i0    = 4*(blockIdx.x*blockDim.x + threadIdx.x);
    if (i0 >= ncols) {
        return;
    }
    const int64_t i_row = (int64_t) token*ncols + i0;
    // The DS4 producer reads each 256-value gate head directly from the joint query/gate projection.
    const int64_t ig = ds4 ? token*stride_token + (i0/256)*stride_head + i0%256 : i_row;
    const float4 g = *(const float4 *) (gate + ig);
    const float4 a = *(const float4 *) (attn + i_row);
    float4 o;
    o.x = (1.0f / (1.0f + expf(-g.x))) * a.x;
    o.y = (1.0f / (1.0f + expf(-g.y))) * a.y;
    o.z = (1.0f / (1.0f + expf(-g.z))) * a.z;
    o.w = (1.0f / (1.0f + expf(-g.w))) * a.w;
    const int64_t ib = (int64_t) (i0/QK8_1_MMQ)*n_tokens + token;
    if constexpr (ds4) {
        q35moe_actq8_store(o, nullptr, 0, y, ib, i0 % QK8_1_MMQ);
    } else {
        *(float4 *) (dst + i_row) = o;
        q35moe_pfq8_store(o, y, ib, i0 % QK8_1_MMQ);
    }
}

// The statements of fwht_cuda<64, float> for the row of 64 values at src in one warp: reg[i] holds value i*32 + lane.
// Used by q35moe_pfq8_attnpost and by q35moe_lf_attnpost (q35moe-lfuse.cuh).
static __device__ __forceinline__ void q35moe_fwht64_row(const float * src, const float scale, const int lane, float * reg) {
    constexpr int N         = 64;
    constexpr int warp_size = WARP_SIZE;
    constexpr int el_w      = N / warp_size;

#pragma unroll
    for (int i = 0; i < el_w; ++i) {
        reg[i] = src[i * warp_size + lane] * scale;
    }

#pragma unroll
    for (int h = 1; h < warp_size; h *= 2) {
#pragma unroll
        for (int j = 0; j < el_w; j++) {
            const float val  = reg[j];
            const float val2 = __shfl_xor(val, h, warp_size);

            reg[j] = (lane & h) == 0 ? val + val2 : val2 - val;
        }
    }

#pragma unroll
    for (int h = warp_size; h < N; h *= 2) {
        const int step = h / warp_size;
#pragma unroll
        for (int j = 0; j < el_w; j += 2 * step) {
#pragma unroll
            for (int k = 0; k < step; k++) {
                const float x  = reg[j + k];
                const float yv = reg[j + k + step];

                reg[j + k]        = x + yv;
                reg[j + k + step] = x - yv;
            }
        }
    }
}

// qwen35moe.pfattnpost: one warp per row of 64 values of the attention output runs fwht_cuda<64, float>, then the statements of q35moe_pfq8_sgate.
// gate: the strided view [g_ne0, g_ne1, n_tokens] that the CONT of the stock graph makes contiguous, read at the addresses the CONT reads (g_ne0 is a multiple of 64, so a row stays inside one row of the view).
// The 32 values of a scale of the copy are one register of the warp. f32: the F32 output is written.
template <bool f32>
__launch_bounds__(4*WARP_SIZE, 1)
static __global__ void q35moe_pfq8_attnpost(const float * src, const float * gate, const int g_ne0, const int64_t g_s1, const int64_t g_s2,
        float * dst, const int ncols, const int n_tokens, const float scale, block_q8_1_mmq * y) {
    constexpr int N         = 64;
    constexpr int warp_size = WARP_SIZE;
    constexpr int el_w      = N / warp_size;
    static_assert(WARP_SIZE == 32, "one register of the warp holds the 32 values of a scale");

    const int rows_per_token = ncols / N;
    const int r = blockIdx.x * blockDim.y + threadIdx.y;
    if (r >= n_tokens*rows_per_token) {
        return;
    }
    src += (int64_t) r * N;

    float     reg[el_w];
    const int lane = threadIdx.x;
    q35moe_fwht64_row(src, scale, lane, reg);

    const int token = r / rows_per_token;
    const int col0  = (r % rows_per_token) * N; // first column of the row in its token
    const float * g = gate + token*g_s2 + (col0 / g_ne0)*g_s1 + col0 % g_ne0;

#pragma unroll
    for (int i = 0; i < el_w; ++i) {
        const int   col = col0 + i * warp_size + lane;
        const float o   = (1.0f / (1.0f + expf(-g[i * warp_size + lane]))) * reg[i];
        if constexpr (f32) {
            dst[(int64_t) token*ncols + col] = o;
        }

        // q35moe_pfq8_store for one value per lane
        float amax = fabsf(o);
#pragma unroll
        for (int offset = warp_size/2; offset > 0; offset >>= 1) {
            amax = fmaxf(amax, __shfl_xor(amax, offset, warp_size));
        }
        const float   d_inv = 127.0f / amax;
        const int64_t ib    = (int64_t) (col/QK8_1_MMQ)*n_tokens + token;
        const int     iqs   = col % QK8_1_MMQ;
        y[ib].qs[iqs] = roundf(o*d_inv);
        if (lane == 0) {
            y[ib].d4[iqs/32] = 1.0f / d_inv;
        }
    }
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
// k_prod: the node of that product.
static const ggml_tensor * q35moe_pfq8_consumer(const ggml_cgraph * cgraph, const int first, const ggml_tensor * out,
        const char * const * suffixes, const int n_suffixes, int * k_prod = nullptr) {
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
            if (k_prod != nullptr) {
                *k_prod = k;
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

// Drops the copy that q35moe_pfq8_keep just made for a producer that does not run after all (nothing was written into it).
static void q35moe_pfq8_unkeep(ggml_backend_cuda_context & ctx) {
    ggml_cuda_qshare & qs = ctx.qshare;
    GGML_ASSERT(qs.valid && qs.n_made_graph > 0 && qs.n_made > 0);
    qs.valid    = false;
    qs.producer = nullptr;
    qs.src1     = nullptr;
    qs.n_made_graph--;
    qs.n_made--;
}

static bool q35moe_pfq8_gfx1103(ggml_backend_cuda_context & ctx) {
    return ggml_cuda_info().devices[ctx.device].cc == GGML_CUDA_CC_OFFSET_AMD + 0x1103 &&
        ggml_cuda_info().devices[ctx.device].warp_size == WARP_SIZE && ctx.stream_context().concurrent_events.empty();
}

static bool q35moe_pfq8_device(ggml_backend_cuda_context & ctx) {
    return q35moe_pfq8_enabled() && q35moe_pfq8_gfx1103(ctx);
}

static void q35moe_pfq8_trace(const char * what, const ggml_tensor * src1) {
    if (ggml_kperf_trace(GGML_KPERF_QWEN35MOE_PFQ8)) {
        GGML_LOG_INFO("Q35MOE_PFQ8_HIT %s %s k=%lld tokens=%lld\n", what, src1->name, (long long) src1->ne[0], (long long) src1->ne[1]);
    }
}

// qwen35moe.pfq8_nof32: true if the producer of out, which just kept the copy for src1, may leave the F32 values of out unwritten and run the product at node k_prod in its own step, as ggml_cuda_q35moe_gluq8 does for a SwiGLU.
// The caller took a marked node (no eval callback). Between node first and the product there are only views and nodes that are not computed.
// out and src1 (out itself or one reshape of it) have no other reader in the whole graph and are no graph outputs.
// The graph loop would compute the product as a node of its own on plain MMQ and take the copy there: ggml_cuda_mul_mat_takes_pfq8 (ggml-cuda.cu)
// is what the graph loop, ggml_cuda_mul_mat() and ggml_cuda_mul_mat_q() decide with, so this guard holds no copy of their rules.
static bool q35moe_pfq8_nof32(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, const int first, const ggml_tensor * out,
        const ggml_tensor * src1, const int k_prod) {
    if (!ggml_kperf_on(GGML_KPERF_QWEN35MOE_PFQ8_NOF32) || k_prod < first || k_prod >= cgraph->n_nodes) {
        return false;
    }
    for (int k = first; k < k_prod; ++k) {
        const ggml_tensor * node = cgraph->nodes[k];
        if (!ggml_cuda_is_view_or_noop(node) && (node->flags & GGML_TENSOR_FLAG_COMPUTE) != 0) {
            return false;
        }
    }
    const ggml_tensor * prod = cgraph->nodes[k_prod];
    if (prod->op != GGML_OP_MUL_MAT || (prod->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 || prod->src[1] != src1 || prod->view_src != nullptr) {
        return false;
    }
    if ((out->flags & GGML_TENSOR_FLAG_OUTPUT) || out->view_src != nullptr || q35moe_use_count(cgraph, out) != 1) {
        return false;
    }
    if (src1 != out && (src1->op != GGML_OP_RESHAPE || src1->src[0] != out || (src1->flags & GGML_TENSOR_FLAG_OUTPUT) ||
            q35moe_use_count(cgraph, src1) != 1)) {
        return false;
    }
    return ggml_cuda_mul_mat_takes_pfq8(ctx, prod);
}

// qwen35moe.pfq8_nof32: the producer of out wrote the Q8_1 copy and no F32 values, the product at node k_prod takes the copy here
static void q35moe_pfq8_nof32_product(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, const int k_prod, const ggml_tensor * out, const char * what) {
    ggml_tensor * prod  = cgraph->nodes[k_prod];
    const int     taken = ctx.qshare.n_pf_taken_graph;
    // qwen35moe.qshare: the product is the node that the graph loop computes
    ctx.qshare.node = prod;
    ggml_cuda_mul_mat_q(ctx, prod->src[0], prod->src[1], nullptr, prod);
    GGML_ASSERT(ctx.qshare.n_pf_taken_graph == taken + 1 && "the product did not take the Q8_1 copy of an input without F32 values");
    ctx.qshare.node = nullptr;
    if (ggml_kperf_trace(GGML_KPERF_QWEN35MOE_PFQ8_NOF32)) {
        GGML_LOG_INFO("Q35MOE_PFQ8_NOF32_HIT %s %s -> %s took the copy\n", what, out->name, prod->name);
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
    q35moe_pfq8_norm<512, false><<<nrows, 512, 32*sizeof(float), ctx.stream()>>>((const float *) x->data, nullptr, nullptr, 0, (float *) mul->data,
        2048, x->nb[1]/sizeof(float), eps, (const float *) w->data, y, nrows);
    CUDA_CHECK(cudaGetLastError());
    return true;
}

// gated norm: nodes i, i + 1 = RMS_NORM(x), MUL(norm, ssm_norm), views, UNARY silu/sigmoid(z), MUL(norm, act); returns the nodes to skip, 0 if not taken.
// With qwen35moe.pfq8_nof32 the skipped nodes include the product.
static int q35moe_pfq8_gnorm_try(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, const int i,
        const qwen4_gdn_ring * ring = nullptr) {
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
    if (k + 1 >= cgraph->n_nodes) {
        return 0;
    }
    const ggml_tensor * act  = cgraph->nodes[k];
    const ggml_tensor * mul2 = cgraph->nodes[k + 1];
    const bool use_silu    = act->op == GGML_OP_UNARY && ggml_get_unary_op(act) == GGML_UNARY_OP_SILU;
    const bool use_sigmoid = act->op == GGML_OP_UNARY && ggml_get_unary_op(act) == GGML_UNARY_OP_SIGMOID;
    if (mul1->op != GGML_OP_MUL || (!use_silu && !use_sigmoid) || mul2->op != GGML_OP_MUL ||
            !ggml_q35moe_fuse_marked(mul2) || mul1->src[0] != norm || mul2->src[0] != mul1 || mul2->src[1] != act) {
        return 0;
    }
    const ggml_tensor * x = norm->src[0];
    const ggml_tensor * w = mul1->src[1];
    const ggml_tensor * z = act->src[0];
    const int64_t n_tokens = x->ne[2]*x->ne[3];
    if (x->type != GGML_TYPE_F32 || x->ne[0] != 128 || x->ne[1] > 1024 || x->nb[0] != sizeof(float) ||
            x->nb[1] % 16 != 0 || x->nb[2] % 16 != 0 || x->nb[3] % 16 != 0 || !q35moe_pfq8_aligned(x->data) || n_tokens < q35moe_pfq8_min_tokens ||
            w->type != GGML_TYPE_F32 || !ggml_is_contiguous(w) || ggml_nelements(w) != 128 || !q35moe_pfq8_aligned(w->data) ||
            mul1->type != GGML_TYPE_F32 || act->type != GGML_TYPE_F32 || mul2->type != GGML_TYPE_F32 ||
            z->type != GGML_TYPE_F32 || z->nb[0] != sizeof(float) ||
            z->nb[1] % 16 != 0 || z->nb[2] % 16 != 0 || z->nb[3] % 16 != 0 || !ggml_are_same_shape(z, x) || !q35moe_pfq8_aligned(z->data) ||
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
    // the norm frees x and the gate op frees z before the output is made: a warp reads its head row of x and z before it writes that row
    if (!q35moe_disjoint(mul2, x, true) || !q35moe_disjoint(mul2, z, ggml_is_contiguous(z)) || !q35moe_disjoint(mul2, w, false)) {
        return 0;
    }
    int k_prod = -1;
    const ggml_tensor * src1 = q35moe_pfq8_consumer(cgraph, k + 2, mul2, suffixes, 1, &k_prod);
    if (src1 == nullptr || src1->ne[0] != x->ne[0]*x->ne[1] || src1->ne[1] != n_tokens) {
        return 0;
    }
    if (ring && (!use_sigmoid || !qwen4_gdn_ring_inputs(cgraph, *ring, norm, z, w))) {
        return 0;
    }
    block_q8_1_mmq * y = q35moe_pfq8_keep(ctx, src1, mul2);
    if (y == nullptr) {
        return 0;
    }
    float eps = 0.0f;
    memcpy(&eps, norm->op_params, sizeof(float));
    const int n_heads = x->ne[1];
    constexpr int warps = 4;
    const dim3 grid((n_heads + warps - 1)/warps, n_tokens, 1);
    const bool nof32 = q35moe_pfq8_nof32(ctx, cgraph, k + 2, mul2, src1, k_prod);
    if (ring && !nof32) {
        q35moe_pfq8_unkeep(ctx);
        return 0;
    }
    q35moe_pfq8_trace("gnorm", src1);
    auto launch = [&](auto f32_tag, auto sig_tag) {
        constexpr bool F = decltype(f32_tag)::value;
        constexpr bool S = decltype(sig_tag)::value;
        q35moe_pfq8_gnorm<F, S><<<grid, warps*WARP_SIZE, 0, ctx.stream()>>>(
            (const float *) x->data, (const float *) z->data, F ? (float *) mul2->data : nullptr, 128,
            n_heads, x->ne[2], x->nb[1]/sizeof(float), x->nb[2]/sizeof(float), x->nb[3]/sizeof(float),
            z->nb[1]/sizeof(float), z->nb[2]/sizeof(float), z->nb[3]/sizeof(float),
            eps, (const float *) w->data, y, n_tokens);
    };
    if (ring) {
        ggml_cuda_q35moe_gdnpf_ring(ctx, ring->op, (float *) ring->state_cpy->src[1]->data, z, w, y, eps);
        ggml_cuda_cpy(ctx, ring->conv_cpy->src[0], ring->conv_cpy->src[1]);
        if (ggml_kperf_trace(GGML_KPERF_QWEN4_GDN_RING)) {
            GGML_LOG_INFO("QWEN4_GDN_RING_HIT heads=%d tokens=%lld\n", n_heads, (long long) n_tokens);
        }
    } else if (nof32) {
        if (use_sigmoid) { launch(std::false_type{}, std::true_type{}); }
        else             { launch(std::false_type{}, std::false_type{}); }
    } else {
        if (use_sigmoid) { launch(std::true_type{}, std::true_type{}); }
        else             { launch(std::true_type{}, std::false_type{}); }
    }
    CUDA_CHECK(cudaGetLastError());
    if (nof32) {
        q35moe_pfq8_nof32_product(ctx, cgraph, k_prod, mul2, "gnorm");
        return k_prod - i;
    }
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
    q35moe_pfq8_sgate<false><<<grid, 128, 0, ctx.stream()>>>((const float *) gate->data, (const float *) attn->data, (float *) mul->data, ncols, y, mul->ne[1], 0, 0);
    CUDA_CHECK(cudaGetLastError());
    return true;
}

// qwen35moe.pfattnpost: the chain that q35moe_lf_attnpost_match (q35moe-lfuse.cuh) found at node i in a prompt ubatch: src the attention output before the rotation, g the gate before its copy at node k, mul the output at node k + 2.
// Returns the nodes to skip, 0 if not taken. With qwen35moe.pfq8_nof32 the skipped nodes include the output product.
static int q35moe_pfq8_attnpost_try(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, const int i, const int k, const ggml_tensor * src,
        const ggml_tensor * g, const ggml_tensor * mul) {
    static const char * const suffixes[] = { ".attn_output.weight" };
    // the rows of the output as q35moe_pfq8_sgate_try takes them; a row of 64 values of the kernel is inside one row of the gate view
    if (!ggml_kperf_on(GGML_KPERF_QWEN35MOE_PFATTNPOST) || !q35moe_pfq8_device(ctx) || mul->ne[0] % MATRIX_ROW_PADDING != 0 ||
            mul->ne[1] < q35moe_pfq8_min_tokens || mul->ne[2] != 1 || mul->ne[3] != 1 || ggml_nelements(mul) > INT_MAX ||
            g->ne[0] % 64 != 0 || g->ne[0]*g->ne[1] != mul->ne[0] || g->ne[2] != mul->ne[1] ||
            g->nb[1] % sizeof(float) != 0 || g->nb[2] % sizeof(float) != 0) {
        return 0;
    }
    int k_prod = -1;
    if (q35moe_pfq8_consumer(cgraph, k + 3, mul, suffixes, 1, &k_prod) != mul) {
        return 0;
    }
    block_q8_1_mmq * y = q35moe_pfq8_keep(ctx, mul, mul);
    if (y == nullptr) {
        return 0;
    }
    q35moe_pfq8_trace("attnpost", mul);
    if (ggml_kperf_trace(GGML_KPERF_QWEN35MOE_PFATTNPOST)) {
        GGML_LOG_INFO("Q35MOE_PFATTNPOST_HIT %s n=%lld tokens=%lld\n", mul->name, (long long) mul->ne[0], (long long) mul->ne[1]);
    }
    const int ncols    = mul->ne[0];
    const int n_tokens = mul->ne[1];
    const dim3 grid((n_tokens*(ncols/64) + 3) / 4, 1, 1);
    const dim3 block(WARP_SIZE, 4, 1);
    const float scale = 1 / sqrtf(64);
    const bool nof32 = q35moe_pfq8_nof32(ctx, cgraph, k + 3, mul, mul, k_prod);
    if (nof32) {
        q35moe_pfq8_attnpost<false><<<grid, block, 0, ctx.stream()>>>((const float *) src->data, (const float *) g->data, g->ne[0],
            g->nb[1]/sizeof(float), g->nb[2]/sizeof(float), nullptr, ncols, n_tokens, scale, y);
    } else {
        q35moe_pfq8_attnpost<true><<<grid, block, 0, ctx.stream()>>>((const float *) src->data, (const float *) g->data, g->ne[0],
            g->nb[1]/sizeof(float), g->nb[2]/sizeof(float), (float *) mul->data, ncols, n_tokens, scale, y);
    }
    CUDA_CHECK(cudaGetLastError());
    if (nof32) {
        q35moe_pfq8_nof32_product(ctx, cgraph, k_prod, mul, "attnpost");
        return k_prod - i;
    }
    return k + 2 - i;
}

// qwen35moe.actq8: the buffer for the blocks with sums of the norm output out, nullptr if they are not wanted.
// Wanted: the first MUL_MAT_ID after node first is a gate or up product of the routed experts that reads out (one activation per token, Q4_K or Q5_K weights: blocks with sums, 8 experts per token).
// The product checks the rest (q35moe_actq8_take); if it does not take the copy it quantizes as before.
static block_q8_1_mmq * q35moe_actq8_keep(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, const int first, const ggml_tensor * out) {
    if (!ggml_kperf_on(GGML_KPERF_QWEN35MOE_ACTQ8) || !ggml_kperf_on(GGML_KPERF_QWEN35MOE_EXPTAIL) || ctx.qshare.captured || ctx.curr_stream_no != 0 ||
            out->ne[0] % QK8_1_MMQ != 0) {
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
    if ((w->type != GGML_TYPE_Q4_K && w->type != GGML_TYPE_Q5_K) || w->ne[0] != out->ne[0] || w->ne[2] != 256 || ids->ne[0] != 8 ||
            (src1 != out && src1->view_src != out) || src1->data != out->data || src1->ne[0] != out->ne[0] || src1->ne[1] != 1 || src1->ne[2] != out->ne[1]) {
        return nullptr;
    }
    ggml_cuda_actq8 & aq = ctx.q35moe_actq8;
    const size_t nbytes = out->ne[1]*(out->ne[0]/QK8_1_MMQ)*sizeof(block_q8_1_mmq);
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
    if (ggml_kperf_trace(GGML_KPERF_QWEN35MOE_ACTQ8)) {
        GGML_LOG_INFO("Q35MOE_ACTQ8_HIT norm %s k=%lld tokens=%lld\n", out->name, (long long) out->ne[0], (long long) out->ne[1]);
    }
    return (block_q8_1_mmq *) aq.ptr;
}

// the residual add before a block norm of a model: entry, row length, threads, fewest tokens
struct q35moe_pfq8_addnorm_rules {
    ggml_kperf entry;
    int64_t    n_embd;
    int        block_size;
    int64_t    min_tokens; // fewer tokens take the decode kernels
};

static const q35moe_pfq8_addnorm_rules q35moe_pfq8_addnorm_qwen35 = { GGML_KPERF_QWEN35_PFADDNORM, 2560, 1024, 9 };
static const q35moe_pfq8_addnorm_rules q35moe_pfq8_addnorm_moe    = { GGML_KPERF_QWEN35MOE_PFRES,  2048, 512,  q35moe_pfq8_min_tokens };

static int qwen35_normq_try(ggml_backend_cuda_context & ctx, const ggml_cgraph * graph, int i);

// residual add and block norm: nodes i..i + 2 = ADD (marked), RMS_NORM, MUL(norm, weight row); returns the nodes to skip, 0 if not taken
static int q35moe_pfq8_addnorm_try(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, const int i) {
    const ggml_tensor * add = cgraph->nodes[i];
    if (!ggml_q35moe_fuse_marked(add) || i + 2 >= cgraph->n_nodes || !q35moe_pfq8_gfx1103(ctx) || ctx.curr_stream_no != 0) {
        return 0;
    }
    const ggml_tensor * norm = cgraph->nodes[i + 1];
    const ggml_tensor * mul  = cgraph->nodes[i + 2];
    if (norm->op != GGML_OP_RMS_NORM || norm->src[0] != add || mul->op != GGML_OP_MUL || mul->src[0] != norm) {
        return 0;
    }
    // the stock graph loop takes RMS_NORM, MUL, ADD and RMS_NORM, MUL, ROPE as other fused kernels
    if (i + 3 < cgraph->n_nodes && (cgraph->nodes[i + 3]->op == GGML_OP_ADD || cgraph->nodes[i + 3]->op == GGML_OP_ROPE)) {
        return 0;
    }
    // the rules of the model that marked the add
    const int32_t entry = ggml_q35moe_fuse_entry(add);
    const q35moe_pfq8_addnorm_rules * r = entry == q35moe_pfq8_addnorm_qwen35.entry ? &q35moe_pfq8_addnorm_qwen35 :
                                          entry == q35moe_pfq8_addnorm_moe.entry    ? &q35moe_pfq8_addnorm_moe    : nullptr;
    const int64_t ne0 = add->ne[0];
    if (r == nullptr || ne0 != r->n_embd || !ggml_kperf_on(r->entry) || add->ne[1] < r->min_tokens) {
        return 0;
    }
    const ggml_tensor * a = add->src[0];
    const ggml_tensor * b = add->src[1];
    const ggml_tensor * w = mul->src[1];
    if (add->type != GGML_TYPE_F32 || a->type != GGML_TYPE_F32 || b->type != GGML_TYPE_F32 || norm->type != GGML_TYPE_F32 || mul->type != GGML_TYPE_F32 ||
            !ggml_is_contiguous(add) || add->ne[2] != 1 || add->ne[3] != 1 || !ggml_are_same_shape(a, add) || !ggml_are_same_shape(b, add) ||
            a->nb[0] != sizeof(float) || b->nb[0] != sizeof(float) || a->nb[1] % 16 != 0 || b->nb[1] % 16 != 0 ||
            !q35moe_pfq8_aligned(a->data) || !q35moe_pfq8_aligned(b->data) || !q35moe_pfq8_aligned(add->data) ||
            w->type != GGML_TYPE_F32 || !ggml_is_contiguous(w) || ggml_nelements(w) != ne0 || !q35moe_pfq8_aligned(w->data) ||
            !ggml_is_contiguous(mul) || !ggml_are_same_shape(mul, add) || !q35moe_pfq8_aligned(mul->data)) {
        return 0;
    }
    // the sum is an output (the residual stream), the norm is read by the MUL only
    const int idxs[3]    = { i, i + 1, i + 2 };
    const ggml_op ops[3] = { GGML_OP_ADD, GGML_OP_RMS_NORM, GGML_OP_MUL };
    const int outs[2]    = { i, i + 2 };
    if (!ggml_can_fuse_subgraph_ext(cgraph, idxs, 3, ops, outs, 2)) {
        return 0;
    }
    // the sum and the output of the norm may take the memory of a or b (an add in place, or the memory of a source that the add read last):
    // a thread reads its 4 values of both sources before it writes those 4 values of the sum and of the output, as k_bin_bcast and rms_norm_f32
    // do. The output may also take the rows of the sum: a thread writes its 4 values of the sum, then those of the output.
    if (!q35moe_disjoint(add, a, true) || !q35moe_disjoint(add, b, true) || !q35moe_disjoint(mul, a, true) || !q35moe_disjoint(mul, b, true) ||
            !q35moe_disjoint(mul, add, true) || !q35moe_disjoint(mul, w, false) || !q35moe_disjoint(add, w, false)) {
        return 0;
    }
    if (r == &q35moe_pfq8_addnorm_qwen35) {
        if (const int skip = qwen35_normq_try(ctx, cgraph, i)) {
            return skip;
        }
    }
    // qwen35moe: the copy of the norm for the dense Q8_0 products after it, as q35moe_pfq8_norm_try makes it
    static const char * const suffixes[] = {
        ".attn_qkv.weight", ".attn_gate.weight", ".attn_q.weight", ".attn_k.weight", ".attn_v.weight", ".ffn_up_shexp.weight", ".ffn_gate_shexp.weight",
    };
    block_q8_1_mmq * y = nullptr;
    if (r == &q35moe_pfq8_addnorm_moe && q35moe_pfq8_enabled() &&
            q35moe_pfq8_consumer(cgraph, i + 3, mul, suffixes, sizeof(suffixes)/sizeof(suffixes[0])) == mul) {
        y = q35moe_pfq8_keep(ctx, mul, mul);
        if (y != nullptr) {
            q35moe_pfq8_trace("addnorm", mul);
        }
    }
    if (ggml_kperf_trace(r->entry)) {
        GGML_LOG_INFO("%s %s k=%lld tokens=%lld copy=%d\n", r == &q35moe_pfq8_addnorm_moe ? "Q35MOE_PFRES_HIT" : "QWEN35_PFADDNORM_HIT", mul->name,
            (long long) ne0, (long long) add->ne[1], int(y != nullptr));
    }
    // qwen35moe.actq8: also the blocks with sums of the norm for the gate and up products of the routed experts; q35moe_actq8_norm is the form with 512 threads only
    block_q8_1_mmq * ys = r == &q35moe_pfq8_addnorm_moe && r->block_size == 512 ? q35moe_actq8_keep(ctx, cgraph, i + 3, mul) : nullptr;
    float eps = 0.0f;
    memcpy(&eps, norm->op_params, sizeof(float));
    const int nrows = add->ne[1];
    if (ys != nullptr) {
        q35moe_actq8_norm<<<nrows, 512, 32*sizeof(float), ctx.stream()>>>((const float *) a->data, (const float *) b->data,
            (float *) add->data, b->nb[1]/sizeof(float), (float *) mul->data, ne0, a->nb[1]/sizeof(float), eps, (const float *) w->data, y, ys, nrows);
    } else if (r->block_size == 512) {
        q35moe_pfq8_norm<512, true><<<nrows, 512, 32*sizeof(float), ctx.stream()>>>((const float *) a->data, (const float *) b->data,
            (float *) add->data, b->nb[1]/sizeof(float), (float *) mul->data, ne0, a->nb[1]/sizeof(float), eps, (const float *) w->data, y, nrows);
    } else {
        q35moe_pfq8_norm<1024, true><<<nrows, 1024, 32*sizeof(float), ctx.stream()>>>((const float *) a->data, (const float *) b->data,
            (float *) add->data, b->nb[1]/sizeof(float), (float *) mul->data, ne0, a->nb[1]/sizeof(float), eps, (const float *) w->data, y, nrows);
    }
    CUDA_CHECK(cudaGetLastError());
    return 2;
}
