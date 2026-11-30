#pragma once
#include "q35moe-ffn.cuh"
#include "ggml-kperf.h"

#include <functional>

// The feed-forward of 2 to ggml_q35moe_ffnm_max tokens in six launches (qwen35moe.ffnm). Every token gets the value that the stock kernels of a batch of that size give it:
//   router, gate of the shared expert   mul_mat_vec_f<float, float, n, 256>: the sum of a column does not depend on the other columns
//   quantized vectors, top-k            quantize_q8_1, topk_moe_cuda<256, false>: one warp per block or row, as for one token
//   routed experts                      mul_mat_vec_q_moe<type, 2, fusion>: one warp sums a row for a token as mul_mat_vec_q<type, 1> does
//   shared expert                       mul_mat_vec_q<type, n, false> and the SWIGLU kernel: the same sums and the same product as the fused one-token form
//   sum                                 moe_weighted_reduction_f32, MUL, ADD of three values, per token
// The device functions are those of the one-token op.
// qwen35moe.exponce: tokens of the batch that selected the same expert share one warp, which loads the rows of the expert once. The sums of a token stay the same.
// qwen35moe.ffnm_topk: the top-k block of launch 2 is the first block and has one warp per token; the shared expert rows run in blocks of 4 warps.
// qwen35moe.ffnm_list: launch 2 also writes the list of the owner slots, and launches 3 and 5 have one warp per block for each list entry
// (an expert of the batch) instead of 4 warps per block of which only the owners work; down takes 4 rows per warp. A sum keeps its lanes and order.
// qwen35moe.ffnm_q32: a block of launch 3 makes 32 rows of an expert and writes the Q8_1 blocks of its hidden values (q35moe_quantize on the same floats),
// so launch 4 goes away and the rows of the shared expert down run as extra blocks of launch 5 (5 launches; the same sums, products and quantized values).

constexpr int q35moe_ffnm_max  = ggml_q35moe_ffnm_max;
constexpr int q35moe_ffnm_rows = 2; // rows of a routed expert per warp, as in mul_mat_vec_q_moe
constexpr int q35moe_ffnm_list_rows_down = 4; // rows of down per warp with qwen35moe.ffnm_list

// The owner word of slot s = token*n_used + place: 0 if an earlier token selected the same expert.
// Else bits 0..2 are the number of tokens m that share the expert. Sharer 0 is the slot itself, bits 3 + 6*(j - 1) are the slot of sharer j.
constexpr int q35moe_ffnm_slot_bits = 6;
static_assert(q35moe_ffnm_max*q35moe_n_used <= (1 << q35moe_ffnm_slot_bits) && q35moe_ffnm_max < 8 &&
              3 + q35moe_ffnm_slot_bits*(q35moe_ffnm_max - 1) <= 32, "owner word layout");

// slot of sharer j of the owner slot s
static __device__ __forceinline__ int q35moe_ffnm_slot(const uint32_t own, const int s, const int j) {
    return j == 0 ? s : (own >> (3 + q35moe_ffnm_slot_bits*(j - 1))) & ((1 << q35moe_ffnm_slot_bits) - 1);
}

// one warp makes the owner words, lane l those of the slots l, l + 32, ..; once: tokens share experts
// list (if not null): an entry (owner word, slot | expert << 8) for each owner slot in slot order, then entries with a zero word up to n_tok*n_used
static __device__ __forceinline__ void q35moe_ffnm_owners(const int32_t * ids, int32_t * own, const int n_tok, const bool once, uint2 * list) {
    for (int s = threadIdx.x; s < n_tok*q35moe_n_used; s += q35moe_warp) {
        const int t = s / q35moe_n_used;
        const int e = ids[s];

        uint32_t word  = 0;
        int      m     = 1;
        bool     first = true;
        for (int j = 0; once && j < n_tok; ++j) {
            for (int k = 0; j != t && k < q35moe_n_used; ++k) {
                if (ids[j*q35moe_n_used + k] == e) {
                    first = first && j > t;
                    word |= (uint32_t) (j*q35moe_n_used + k) << (3 + q35moe_ffnm_slot_bits*(m - 1));
                    m++;
                }
            }
        }
        own[s] = first ? word | m : 0;
    }

    if (list == nullptr) {
        return;
    }
    static_assert(q35moe_ffnm_max*q35moe_n_used <= q35moe_warp, "one slot per lane");
    const int      s     = threadIdx.x;
    const bool     in    = s < n_tok*q35moe_n_used;
    const uint32_t word  = in ? own[s] : 0;
    const uint64_t mask  = __ballot_sync(0xFFFFFFFFULL, word != 0);
    if (word != 0) {
        list[__popcll(mask & ((1ull << s) - 1))] = make_uint2(word, s | ids[s] << 8);
    }
    // an owner of a later slot writes its entry further up, so every lane past the owners clears its own place
    if (in && s >= __popcll(mask)) {
        list[s] = make_uint2(0, 0);
    }
}

// launch 1, blocks of 256 threads: n_expert router rows and the row of the shared expert gate for n_tok tokens, then n_tok*n_embd/256 blocks that quantize x
template <int n_tok>
__launch_bounds__(256, 1)
static __global__ void q35moe_ffnm_router(
        const float * w_router, const float * w_gate, const float * y_ptr, float * logits, float * gate, block_q8_1 * xq) {
    constexpr int warp_size  = q35moe_warp;
    constexpr int block_size = 256;
    constexpr int ncols2     = q35moe_n_embd / 2;

    const int row = blockIdx.x;
    const int tid = threadIdx.x;

    if (row > q35moe_n_expert) {
        q35moe_quantize(y_ptr, xq, (block_size*(row - q35moe_n_expert - 1) + tid) / QK8_1);
        return;
    }

    const float * GGML_CUDA_RESTRICT x = row < q35moe_n_expert ? w_router + row*q35moe_n_embd : w_gate;
    const float * GGML_CUDA_RESTRICT y = y_ptr;

    __shared__ float buf_iw[warp_size];

    if (tid < warp_size) {
        buf_iw[tid] = 0.0f;
    }
    __syncthreads();

    float sumf[n_tok] = {0.0f};

    const float2 * y2 = (const float2 *) y;
    const float2 * x2 = (const float2 *) x;

    for (int col2 = tid; col2 < ncols2; col2 += block_size) {
        const float2 tmpx = x2[col2];

#pragma unroll
        for (int j = 0; j < n_tok; ++j) {
            const float2 tmpy = y2[j*ncols2 + col2];
            ggml_cuda_mad(sumf[j], tmpx.x, tmpy.x);
            ggml_cuda_mad(sumf[j], tmpx.y, tmpy.y);
        }
    }

#pragma unroll
    for (int j = 0; j < n_tok; ++j) {
        sumf[j] = warp_reduce_sum<warp_size>(sumf[j]);

        buf_iw[tid/warp_size] = sumf[j];
        __syncthreads();
        if (tid < warp_size) {
            sumf[j] = buf_iw[tid];
            sumf[j] = warp_reduce_sum<warp_size>(sumf[j]);
        }
        __syncthreads();
    }

    if (tid >= n_tok) {
        return;
    }

    if (row < q35moe_n_expert) {
        logits[tid*q35moe_n_expert + row] = sumf[tid];
    } else {
        gate[tid] = 1.0f / (1.0f + expf(-sumf[tid]));
    }
}

// launch 2: one warp per row of the shared expert gate/up for n_tok tokens, the last block is the top-k of every token and the owner words
// topk_first (qwen35moe.ffnm_topk): blocks of q35moe_ffnm_max warps, the first block makes the top-k with one warp per token
template <ggml_type type, int n_tok, bool topk_first>
__launch_bounds__(q35moe_warp * (topk_first ? q35moe_ffnm_max : 1), 1)
static __global__ void q35moe_ffnm_shexp_up(
        const void * vup, const void * vgate, const block_q8_1 * xq, const float * logits,
        float * h, int32_t * ids, float * weights, int32_t * own, const bool once, uint2 * list) {
    constexpr int blocks_per_row = q35moe_n_embd / ggml_cuda_type_traits<type>::qk;
    constexpr int blocks_per_y   = q35moe_n_embd / QK8_1;

    int row;
    if constexpr (topk_first) {
        static_assert(n_tok <= q35moe_ffnm_max, "one warp per token");
        if (blockIdx.x == 0) {
            const int j = threadIdx.y;
            if (j < n_tok) {
                q35moe_topk(logits + j*q35moe_n_expert, ids + j*q35moe_n_used, weights + j*q35moe_n_used);
            }
            __syncthreads();
            if (j == 0) {
                q35moe_ffnm_owners(ids, own, n_tok, once, list);
            }
            return;
        }
        row = (blockIdx.x - 1)*q35moe_ffnm_max + threadIdx.y;
    } else {
        if (blockIdx.x == q35moe_n_ff) {
#pragma unroll
            for (int j = 0; j < n_tok; ++j) {
                q35moe_topk(logits + j*q35moe_n_expert, ids + j*q35moe_n_used, weights + j*q35moe_n_used);
            }
            q35moe_ffnm_owners(ids, own, n_tok, once, list);
            return;
        }
        row = blockIdx.x;
    }

    const void *       vx[2*n_tok];
    const block_q8_1 * vy[2*n_tok];
    int                kbx[2*n_tok];
#pragma unroll
    for (int j = 0; j < n_tok; ++j) {
        vx[2*j]      = vup;
        vx[2*j + 1]  = vgate;
        vy[2*j]      = xq + j*blocks_per_y;
        vy[2*j + 1]  = xq + j*blocks_per_y;
        kbx[2*j]     = row*blocks_per_row;
        kbx[2*j + 1] = row*blocks_per_row;
    }

    float tmp[2*n_tok];
    q35moe_dots<type, q35moe_n_embd, 2*n_tok>(vx, vy, kbx, tmp);

    if (threadIdx.x == 0) {
#pragma unroll
        for (int j = 0; j < n_tok; ++j) {
            float result = tmp[2*j];
            result *= ggml_cuda_op_silu_single(tmp[2*j + 1]);
            h[j*q35moe_n_ff + row] = result;
        }
    }
}

// rows row0 .. row0 + rows - 1 of the gate/up of one expert for the m tokens of an owner word, with SWIGLU
// q32: the value of token j and row row0 + i goes to h[j*QK8_1 + row0 % QK8_1 + i] (shared memory of qwen35moe.ffnm_q32), not to the row of its slot
template <ggml_type type, int m, int rows = q35moe_ffnm_rows, bool q32 = false>
static __device__ __forceinline__ void q35moe_ffnm_up_rows(
        const void * vup, const void * vgate, const block_q8_1 * xq, const int kbx0, const uint32_t own, const int s, const int row0, float * h) {
    constexpr int blocks_per_row = q35moe_n_embd / ggml_cuda_type_traits<type>::qk;
    constexpr int blocks_per_y   = q35moe_n_embd / QK8_1;

    const void *       vx[2*rows*m];
    const block_q8_1 * vy[2*rows*m];
    int                kbx[2*rows*m];
#pragma unroll
    for (int j = 0; j < m; ++j) {
        const block_q8_1 * y = xq + (q35moe_ffnm_slot(own, s, j)/q35moe_n_used)*blocks_per_y;
#pragma unroll
        for (int i = 0; i < rows; ++i) {
            const int l = 2*(j*rows + i);
            vx[l]      = vup;
            vx[l + 1]  = vgate;
            vy[l]      = y;
            vy[l + 1]  = y;
            kbx[l]     = kbx0 + i*blocks_per_row;
            kbx[l + 1] = kbx0 + i*blocks_per_row;
        }
    }

    float tmp[2*rows*m];
    q35moe_dots<type, q35moe_n_embd, 2*rows*m>(vx, vy, kbx, tmp);

#pragma unroll
    for (int i = 0; i < rows; ++i) {
        if (threadIdx.x == i) {
#pragma unroll
            for (int j = 0; j < m; ++j) {
                const int l = 2*(j*rows + i);
                float result = tmp[l];
                result *= ggml_cuda_op_silu_single(tmp[l + 1]);
                if constexpr (q32) {
                    h[j*QK8_1 + row0 % QK8_1 + i] = result;
                } else {
                    h[q35moe_ffnm_slot(own, s, j)*q35moe_n_ff + row0 + i] = result;
                }
            }
        }
    }
}

// launch 3, grid (n_ff/2 + 2, n_used), one warp per token: the warp of an owner makes two rows of the gate/up of its expert for the tokens that share it
// the last two columns quantize the hidden vectors of the shared expert
template <ggml_type type>
__launch_bounds__(q35moe_warp * q35moe_ffnm_max, 1)
static __global__ void q35moe_ffnm_exps_up(
        const void * vup, const void * vgate, const block_q8_1 * xq, const int32_t * ids, const int32_t * own_ptr,
        const float * h_shexp, block_q8_1 * hq_shexp, float * h) {
    constexpr int rows           = q35moe_ffnm_rows;
    constexpr int blocks_per_row = q35moe_n_embd / ggml_cuda_type_traits<type>::qk;
    static_assert(2*q35moe_n_used == q35moe_n_ff / QK8_1, "two columns hold the blocks of a shared hidden vector");
    static_assert(q35moe_ffnm_max == 4, "one case for each number of tokens that share an expert");

    const int t = threadIdx.y;
    const int k = blockIdx.y;

    if (blockIdx.x >= q35moe_n_ff/rows) {
        q35moe_quantize(h_shexp, hq_shexp, t*(q35moe_n_ff/QK8_1) + (blockIdx.x - q35moe_n_ff/rows)*q35moe_n_used + k);
        return;
    }

    const int      s   = t*q35moe_n_used + k;
    const uint32_t own = own_ptr[s];

    const int row0 = rows*blockIdx.x;
    const int kbx0 = (ids[s]*q35moe_n_ff + row0)*blocks_per_row;

    switch (own & 7) {
        case 1: q35moe_ffnm_up_rows<type, 1>(vup, vgate, xq, kbx0, own, s, row0, h); break;
        case 2: q35moe_ffnm_up_rows<type, 2>(vup, vgate, xq, kbx0, own, s, row0, h); break;
        case 3: q35moe_ffnm_up_rows<type, 3>(vup, vgate, xq, kbx0, own, s, row0, h); break;
        case 4: q35moe_ffnm_up_rows<type, 4>(vup, vgate, xq, kbx0, own, s, row0, h); break;
        default: break;
    }
}

// launch 3 with qwen35moe.ffnm_list, grid (n_ff/2 + 2, n_tok*n_used), one warp per block: the warp of list entry blockIdx.y makes two rows of its expert
// for the tokens that share it, as in q35moe_ffnm_exps_up; the last two columns quantize the hidden vectors of the shared expert
template <ggml_type type>
__launch_bounds__(q35moe_warp, 1)
static __global__ void q35moe_ffnm_exps_up_list(
        const void * vup, const void * vgate, const block_q8_1 * xq, const uint2 * list, const float * h_shexp, block_q8_1 * hq_shexp, float * h) {
    constexpr int rows           = q35moe_ffnm_rows;
    constexpr int blocks_per_row = q35moe_n_embd / ggml_cuda_type_traits<type>::qk;
    static_assert(q35moe_ffnm_max == 4, "one case for each number of tokens that share an expert");

    const int i = blockIdx.y;

    if (blockIdx.x >= q35moe_n_ff/rows) {
        q35moe_quantize(h_shexp, hq_shexp, (i/q35moe_n_used)*(q35moe_n_ff/QK8_1) + (blockIdx.x - q35moe_n_ff/rows)*q35moe_n_used + i%q35moe_n_used);
        return;
    }

    const uint2    e   = list[i];
    const uint32_t own = e.x;
    const int      s   = e.y & 0xff;

    const int row0 = rows*blockIdx.x;
    const int kbx0 = ((int) (e.y >> 8)*q35moe_n_ff + row0)*blocks_per_row;

    switch (own & 7) {
        case 1: q35moe_ffnm_up_rows<type, 1>(vup, vgate, xq, kbx0, own, s, row0, h); break;
        case 2: q35moe_ffnm_up_rows<type, 2>(vup, vgate, xq, kbx0, own, s, row0, h); break;
        case 3: q35moe_ffnm_up_rows<type, 3>(vup, vgate, xq, kbx0, own, s, row0, h); break;
        case 4: q35moe_ffnm_up_rows<type, 4>(vup, vgate, xq, kbx0, own, s, row0, h); break;
        default: break;
    }
}

// launch 3 with qwen35moe.ffnm_q32, grid (n_ff/32 + 1, n_tok*n_used), blocks of 32/R warps: the warps of list entry blockIdx.y make 32 rows of its expert
// (R rows per warp, the sums of q35moe_ffnm_exps_up_list) for the tokens that share it, then warp j writes the Q8_1 block of these 32 values of token j
// (q35moe_quantize, what launch 4 did with the F32 values); the last column quantizes the hidden vectors of the shared expert
template <ggml_type type, int R>
__launch_bounds__(q35moe_warp * (QK8_1 / R), 1)
static __global__ void q35moe_ffnm_exps_up_q32(
        const void * vup, const void * vgate, const block_q8_1 * xq, const uint2 * list, const float * h_shexp, block_q8_1 * hq_shexp, block_q8_1 * hq_exps) {
    constexpr int nw             = QK8_1 / R;
    constexpr int blocks_per_row = q35moe_n_embd / ggml_cuda_type_traits<type>::qk;
    static_assert(q35moe_ffnm_max == 4 && QK8_1 % R == 0 && q35moe_n_ff % QK8_1 == 0, "one case for each number of tokens that share an expert");
    static_assert(nw*q35moe_n_used >= q35moe_n_ff/QK8_1, "the last column has a warp for each block of the shared hidden vectors");

    const int i = blockIdx.y;
    const int w = threadIdx.y;

    if (blockIdx.x >= q35moe_n_ff/QK8_1) {
        // gridDim.y*nw warps for the n_tok*n_ff/QK8_1 blocks of the shared hidden vectors
        const int ib = i*nw + w;
        if (ib < (gridDim.y/q35moe_n_used)*(q35moe_n_ff/QK8_1)) {
            q35moe_quantize(h_shexp, hq_shexp, ib);
        }
        return;
    }

    const uint2    e   = list[i];
    const uint32_t own = e.x;
    const int      s   = e.y & 0xff;
    const int      m   = own & 7;

    if (m == 0) {
        return; // the same for every warp of the block
    }

    __shared__ float h[q35moe_ffnm_max*QK8_1];

    const int row0 = QK8_1*blockIdx.x + R*w;
    const int kbx0 = ((int) (e.y >> 8)*q35moe_n_ff + row0)*blocks_per_row;

    switch (m) {
        case 1: q35moe_ffnm_up_rows<type, 1, R, true>(vup, vgate, xq, kbx0, own, s, row0, h); break;
        case 2: q35moe_ffnm_up_rows<type, 2, R, true>(vup, vgate, xq, kbx0, own, s, row0, h); break;
        case 3: q35moe_ffnm_up_rows<type, 3, R, true>(vup, vgate, xq, kbx0, own, s, row0, h); break;
        case 4: q35moe_ffnm_up_rows<type, 4, R, true>(vup, vgate, xq, kbx0, own, s, row0, h); break;
        default: break;
    }

    __syncthreads();

    if (w < m) {
        q35moe_quantize(h + w*QK8_1, hq_exps + q35moe_ffnm_slot(own, s, w)*(q35moe_n_ff/QK8_1) + blockIdx.x, 0);
    }
}

// one warp: row of the shared expert down for n_tok tokens
template <ggml_type type, int n_tok>
static __device__ __forceinline__ void q35moe_ffnm_shexp_down_row(const void * vdown, const block_q8_1 * hq_shexp, const int row, float * dst) {
    constexpr int blocks_per_row = q35moe_n_ff / ggml_cuda_type_traits<type>::qk;
    constexpr int blocks_per_y   = q35moe_n_ff / QK8_1;

    const void *       vx[n_tok];
    const block_q8_1 * vy[n_tok];
    int                kbx[n_tok];
#pragma unroll
    for (int j = 0; j < n_tok; ++j) {
        vx[j]  = vdown;
        vy[j]  = hq_shexp + j*blocks_per_y;
        kbx[j] = row*blocks_per_row;
    }

    float tmp[n_tok];
    q35moe_dots<type, q35moe_n_ff, n_tok>(vx, vy, kbx, tmp);

    if (threadIdx.x == 0) {
#pragma unroll
        for (int j = 0; j < n_tok; ++j) {
            dst[j*q35moe_n_embd + row] = tmp[j];
        }
    }
}

// launch 4: one warp per row of the shared expert down for n_tok tokens, the last blocks quantize the hidden vectors of the routed experts
template <ggml_type type, int n_tok>
__launch_bounds__(q35moe_warp, 1)
static __global__ void q35moe_ffnm_shexp_down(
        const void * vdown, const block_q8_1 * hq_shexp, const float * h_exps, block_q8_1 * hq_exps, float * dst) {
    const int row = blockIdx.x;

    if (row >= q35moe_n_embd) {
        q35moe_quantize(h_exps, hq_exps, row - q35moe_n_embd);
        return;
    }

    q35moe_ffnm_shexp_down_row<type, n_tok>(vdown, hq_shexp, row, dst);
}

// rows row0 .. row0 + rows - 1 of the down of one expert for the m tokens of an owner word
template <ggml_type type, int m, int rows = q35moe_ffnm_rows>
static __device__ __forceinline__ void q35moe_ffnm_down_rows(
        const void * vdown, const block_q8_1 * hq, const int kbx0, const uint32_t own, const int s, const int row0, float * d) {
    constexpr int blocks_per_row = q35moe_n_ff / ggml_cuda_type_traits<type>::qk;
    constexpr int blocks_per_y   = q35moe_n_ff / QK8_1;

    const void *       vx[rows*m];
    const block_q8_1 * vy[rows*m];
    int                kbx[rows*m];
#pragma unroll
    for (int j = 0; j < m; ++j) {
#pragma unroll
        for (int i = 0; i < rows; ++i) {
            vx[j*rows + i]  = vdown;
            vy[j*rows + i]  = hq + q35moe_ffnm_slot(own, s, j)*blocks_per_y;
            kbx[j*rows + i] = kbx0 + i*blocks_per_row;
        }
    }

    float tmp[rows*m];
    q35moe_dots<type, q35moe_n_ff, rows*m>(vx, vy, kbx, tmp);

#pragma unroll
    for (int i = 0; i < rows; ++i) {
        if (threadIdx.x == i) {
#pragma unroll
            for (int j = 0; j < m; ++j) {
                d[q35moe_ffnm_slot(own, s, j)*q35moe_n_embd + row0 + i] = tmp[j*rows + i];
            }
        }
    }
}

// launch 5, grid (n_embd/2, n_used), one warp per token: the warp of an owner makes two rows of the down of its expert for the tokens that share it
template <ggml_type type>
__launch_bounds__(q35moe_warp * q35moe_ffnm_max, 1)
static __global__ void q35moe_ffnm_exps_down(
        const void * vdown, const block_q8_1 * hq, const int32_t * ids, const int32_t * own_ptr, float * d) {
    constexpr int rows           = q35moe_ffnm_rows;
    constexpr int blocks_per_row = q35moe_n_ff / ggml_cuda_type_traits<type>::qk;

    const int      s   = threadIdx.y*q35moe_n_used + blockIdx.y;
    const uint32_t own = own_ptr[s];

    const int row0 = rows*blockIdx.x;
    const int kbx0 = (ids[s]*q35moe_n_embd + row0)*blocks_per_row;

    switch (own & 7) {
        case 1: q35moe_ffnm_down_rows<type, 1>(vdown, hq, kbx0, own, s, row0, d); break;
        case 2: q35moe_ffnm_down_rows<type, 2>(vdown, hq, kbx0, own, s, row0, d); break;
        case 3: q35moe_ffnm_down_rows<type, 3>(vdown, hq, kbx0, own, s, row0, d); break;
        case 4: q35moe_ffnm_down_rows<type, 4>(vdown, hq, kbx0, own, s, row0, d); break;
        default: break;
    }
}

// launch 5 with qwen35moe.ffnm_list, grid (n_embd/4, n_tok*n_used), one warp per block: the warp of list entry blockIdx.y makes 4 rows of the down
// of its expert for the tokens that share it
template <ggml_type type>
__launch_bounds__(q35moe_warp, 1)
static __global__ void q35moe_ffnm_exps_down_list(const void * vdown, const block_q8_1 * hq, const uint2 * list, float * d) {
    constexpr int rows           = q35moe_ffnm_list_rows_down;
    constexpr int blocks_per_row = q35moe_n_ff / ggml_cuda_type_traits<type>::qk;

    const uint2    e   = list[blockIdx.y];
    const uint32_t own = e.x;
    const int      s   = e.y & 0xff;

    const int row0 = rows*blockIdx.x;
    const int kbx0 = ((int) (e.y >> 8)*q35moe_n_embd + row0)*blocks_per_row;

    switch (own & 7) {
        case 1: q35moe_ffnm_down_rows<type, 1, rows>(vdown, hq, kbx0, own, s, row0, d); break;
        case 2: q35moe_ffnm_down_rows<type, 2, rows>(vdown, hq, kbx0, own, s, row0, d); break;
        case 3: q35moe_ffnm_down_rows<type, 3, rows>(vdown, hq, kbx0, own, s, row0, d); break;
        case 4: q35moe_ffnm_down_rows<type, 4, rows>(vdown, hq, kbx0, own, s, row0, d); break;
        default: break;
    }
}

// launch 5 with qwen35moe.ffnm_q32, grid (n_embd/4 + ceil(n_embd/(n_tok*n_used)), n_tok*n_used), one warp per block: the blocks of q35moe_ffnm_exps_down_list,
// then one block per row of the shared expert down for the n_tok tokens (q35moe_ffnm_shexp_down without the quantize blocks)
template <ggml_type type, ggml_type type_sh, int n_tok>
__launch_bounds__(q35moe_warp, 1)
static __global__ void q35moe_ffnm_exps_down_sh(
        const void * vdown, const block_q8_1 * hq, const uint2 * list, float * d, const void * vdown_sh, const block_q8_1 * hq_shexp, float * d_shexp) {
    constexpr int rows = q35moe_ffnm_list_rows_down;

    if (blockIdx.x >= q35moe_n_embd/rows) {
        const int row = (blockIdx.x - q35moe_n_embd/rows)*gridDim.y + blockIdx.y;
        if (row < q35moe_n_embd) {
            q35moe_ffnm_shexp_down_row<type_sh, n_tok>(vdown_sh, hq_shexp, row, d_shexp);
        }
        return;
    }

    constexpr int blocks_per_row = q35moe_n_ff / ggml_cuda_type_traits<type>::qk;

    const uint2    e   = list[blockIdx.y];
    const uint32_t own = e.x;
    const int      s   = e.y & 0xff;

    const int row0 = rows*blockIdx.x;
    const int kbx0 = ((int) (e.y >> 8)*q35moe_n_embd + row0)*blocks_per_row;

    switch (own & 7) {
        case 1: q35moe_ffnm_down_rows<type, 1, rows>(vdown, hq, kbx0, own, s, row0, d); break;
        case 2: q35moe_ffnm_down_rows<type, 2, rows>(vdown, hq, kbx0, own, s, row0, d); break;
        case 3: q35moe_ffnm_down_rows<type, 3, rows>(vdown, hq, kbx0, own, s, row0, d); break;
        case 4: q35moe_ffnm_down_rows<type, 4, rows>(vdown, hq, kbx0, own, s, row0, d); break;
        default: break;
    }
}

// launch 6, grid (n_embd/256, n_tok), one thread per output value: the weighted sum of the routed experts, the gated shared expert and the residual
__launch_bounds__(256, 1)
static __global__ void q35moe_ffnm_sum(
        const float * d_exps, const float * weights_ptr, const float * d_shexp, const float * gate, const float * res, float * dst) {
    const int row = blockIdx.x*blockDim.x + threadIdx.x;
    const int t   = blockIdx.y;

    const float * experts = d_exps + t*q35moe_n_used*q35moe_n_embd + row;
    const float * weights = weights_ptr + t*q35moe_n_used;

    float sum = experts[0] * weights[0];
#pragma unroll
    for (int k = 1; k < q35moe_n_used; ++k) {
        sum = fmaf(experts[k*q35moe_n_embd], weights[k], sum);
    }

    const float shexp = d_shexp[t*q35moe_n_embd + row];
    const float g     = gate[t];
    const float r     = res[t*q35moe_n_embd + row];
    float prod, part, out;
    // explicit instructions, the stock nodes are a MUL and two ADD: no contraction
    asm("v_mul_f32_e32 %0, %1, %2" : "=v"(prod) : "v"(shexp), "v"(g));
    asm("v_add_f32_e32 %0, %1, %2" : "=v"(part) : "v"(sum), "v"(prod));
    asm("v_add_f32_e32 %0, %1, %2" : "=v"(out) : "v"(part), "v"(r));
    dst[t*q35moe_n_embd + row] = out;
}

static bool q35moe_ffnm_supported(int device, const ggml_tensor * op) {
    const auto & info = ggml_cuda_info().devices[device];
    if (info.cc != GGML_CUDA_CC_OFFSET_AMD + 0x1103 || info.warp_size != q35moe_warp || !ggml_q35moe_ffnm_enabled() || !ggml_q35moe_is_ffnm(op)) {
        return false;
    }
    // as for the one-token op: the kernels replay the fused kernels of the stock nodes
    if (ggml_cuda_fusion_disabled()) {
        return false;
    }
    const ggml_backend_buffer_type_t buft = ggml_backend_cuda_buffer_type(device);
    for (int j = GGML_Q35MOE_FFN1_GATE_INP; j < GGML_Q35MOE_FFN1_N_SRC; ++j) {
        const ggml_backend_buffer_t buf = op->src[j]->buffer;
        if (!buf || buf->buft != buft || ggml_backend_buffer_get_usage(buf) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
            return false;
        }
    }
    return true;
}

// calls f with the token count as a constant
template <typename F>
static void q35moe_ffnm_with_count(int n_tok, F && f) {
    static_assert(q35moe_ffnm_max == 4, "one case for each token count");
    switch (n_tok) {
        case 2:  f(std::integral_constant<int, 2>{}); break;
        case 3:  f(std::integral_constant<int, 3>{}); break;
        case 4:  f(std::integral_constant<int, 4>{}); break;
        default: GGML_ABORT("fatal error");
    }
}

// the last launch in place of q35moe_ffnm_sum (qwen35moe.sumnorm, q35moe-lfuse.cuh): d_exps, weights, d_shexp, gate, res, n_tok
using q35moe_ffnm_last = std::function<void(const float *, const float *, const float *, const float *, const float *, int)>;

static void q35moe_ffnm_launch(ggml_backend_cuda_context & ctx, ggml_tensor * op, const q35moe_ffnm_last * last = nullptr) {
    cudaStream_t stream = ctx.stream();

    const int  n_tok = op->ne[1];
    const bool once  = ggml_q35moe_exponce_enabled();
    const bool topk  = ggml_kperf_on(GGML_KPERF_QWEN35MOE_FFNM_TOPK);
    const bool listw = ggml_kperf_on(GGML_KPERF_QWEN35MOE_FFNM_LIST);

    const float * x   = static_cast<const float *>(op->src[GGML_Q35MOE_FFN1_X]->data);
    const float * res = static_cast<const float *>(op->src[GGML_Q35MOE_FFN1_RES]->data);

    const ggml_tensor * up_exps    = op->src[GGML_Q35MOE_FFN1_UP_EXPS];
    const ggml_tensor * down_exps  = op->src[GGML_Q35MOE_FFN1_DOWN_EXPS];
    const ggml_tensor * up_shexp   = op->src[GGML_Q35MOE_FFN1_UP_SHEXP];
    const ggml_tensor * down_shexp = op->src[GGML_Q35MOE_FFN1_DOWN_SHEXP];

    const void * w_router     = op->src[GGML_Q35MOE_FFN1_GATE_INP]->data;
    const void * w_gate       = op->src[GGML_Q35MOE_FFN1_GATE_INP_SHEXP]->data;
    const void * w_gate_exps  = op->src[GGML_Q35MOE_FFN1_GATE_EXPS]->data;
    const void * w_gate_shexp = op->src[GGML_Q35MOE_FFN1_GATE_SHEXP]->data;

    // scratch, each part holds the tokens one after the other:
    // router logits, gates, weights, ids and owner words of the selected experts, list of the owners (two words per slot),
    // hidden vectors, outputs of the shared and the routed experts, quantized vectors
    constexpr int n_h      = q35moe_n_ff*q35moe_n_used;
    constexpr int n_d      = q35moe_n_embd*q35moe_n_used;
    constexpr int n_floats = q35moe_n_expert + 6*q35moe_n_used + q35moe_n_ff + n_h + q35moe_n_embd + n_d;
    constexpr int n_q8     = (q35moe_n_embd + q35moe_n_ff + n_h) / QK8_1;
    ggml_cuda_pool_alloc<float> scratch(ctx.pool(), n_tok*(n_floats + 9*n_q8));

    float *      logits   = scratch.get();
    float *      gate     = logits + n_tok*q35moe_n_expert;
    float *      weights  = gate + n_tok*q35moe_n_used;
    int32_t *    ids      = reinterpret_cast<int32_t *>(weights + n_tok*q35moe_n_used);
    int32_t *    own      = ids + n_tok*q35moe_n_used;
    uint2 *      list     = listw ? reinterpret_cast<uint2 *>(own + n_tok*q35moe_n_used) : nullptr;
    float *      h_shexp  = weights + 5*n_tok*q35moe_n_used;
    float *      h_exps   = h_shexp + n_tok*q35moe_n_ff;
    float *      d_shexp  = h_exps + n_tok*n_h;
    float *      d_exps   = d_shexp + n_tok*q35moe_n_embd;
    block_q8_1 * xq       = reinterpret_cast<block_q8_1 *>(d_exps + n_tok*n_d);
    block_q8_1 * hq_shexp = xq + n_tok*(q35moe_n_embd/QK8_1);
    block_q8_1 * hq_exps  = hq_shexp + n_tok*(q35moe_n_ff/QK8_1);

    q35moe_ffnm_with_count(n_tok, [&](auto n) {
        q35moe_ffnm_router<decltype(n)::value><<<q35moe_n_expert + 1 + n_tok*(q35moe_n_embd/256), 256, 0, stream>>>(
            static_cast<const float *>(w_router), static_cast<const float *>(w_gate), x, logits, gate, xq);
    });
    CUDA_CHECK(cudaGetLastError());

    q35moe_ffn_with_type(up_shexp->type, [&](auto t) {
        q35moe_ffnm_with_count(n_tok, [&](auto n) {
            if (topk) {
                q35moe_ffnm_shexp_up<decltype(t)::value, decltype(n)::value, true><<<q35moe_n_ff/q35moe_ffnm_max + 1, dim3(q35moe_warp, q35moe_ffnm_max), 0, stream>>>(
                    up_shexp->data, w_gate_shexp, xq, logits, h_shexp, ids, weights, own, once, list);
            } else {
                q35moe_ffnm_shexp_up<decltype(t)::value, decltype(n)::value, false><<<q35moe_n_ff + 1, q35moe_warp, 0, stream>>>(
                    up_shexp->data, w_gate_shexp, xq, logits, h_shexp, ids, weights, own, once, list);
            }
        });
    });
    CUDA_CHECK(cudaGetLastError());

    // qwen35moe.ffnm_q32: the gate/up of the routed experts writes their Q8_1 copy, launch 4 goes away and the shared expert down runs in launch 5
    // (only for a Q8_0 shared expert down, the type of the model; the other types keep launch 4)
    const bool q32 = listw && ggml_kperf_on(GGML_KPERF_QWEN35MOE_FFNM_Q32) && down_shexp->type == GGML_TYPE_Q8_0;

    q35moe_ffn_with_type(up_exps->type, [&](auto t) {
        if (q32) {
            q35moe_ffnm_exps_up_q32<decltype(t)::value, q35moe_ffnm_rows>
                <<<dim3(q35moe_n_ff/QK8_1 + 1, n_tok*q35moe_n_used), dim3(q35moe_warp, QK8_1/q35moe_ffnm_rows), 0, stream>>>(
                up_exps->data, w_gate_exps, xq, list, h_shexp, hq_shexp, hq_exps);
        } else if (listw) {
            q35moe_ffnm_exps_up_list<decltype(t)::value><<<dim3(q35moe_n_ff/q35moe_ffnm_rows + 2, n_tok*q35moe_n_used), q35moe_warp, 0, stream>>>(
                up_exps->data, w_gate_exps, xq, list, h_shexp, hq_shexp, h_exps);
        } else {
            q35moe_ffnm_exps_up<decltype(t)::value><<<dim3(q35moe_n_ff/q35moe_ffnm_rows + 2, q35moe_n_used), dim3(q35moe_warp, n_tok), 0, stream>>>(
                up_exps->data, w_gate_exps, xq, ids, own, h_shexp, hq_shexp, h_exps);
        }
    });
    CUDA_CHECK(cudaGetLastError());

    if (!q32) {
        q35moe_ffn_with_type(down_shexp->type, [&](auto t) {
            q35moe_ffnm_with_count(n_tok, [&](auto n) {
                q35moe_ffnm_shexp_down<decltype(t)::value, decltype(n)::value><<<q35moe_n_embd + n_tok*(n_h/QK8_1), q35moe_warp, 0, stream>>>(
                    down_shexp->data, hq_shexp, h_exps, hq_exps, d_shexp);
            });
        });
        CUDA_CHECK(cudaGetLastError());
    }

    q35moe_ffn_with_type(down_exps->type, [&](auto t) {
        if (q32) {
            const int n_y  = n_tok*q35moe_n_used;
            const int n_sh = (q35moe_n_embd + n_y - 1) / n_y; // columns of the shared expert rows
            q35moe_ffnm_with_count(n_tok, [&](auto n) {
                q35moe_ffnm_exps_down_sh<decltype(t)::value, GGML_TYPE_Q8_0, decltype(n)::value>
                    <<<dim3(q35moe_n_embd/q35moe_ffnm_list_rows_down + n_sh, n_y), q35moe_warp, 0, stream>>>(
                    down_exps->data, hq_exps, list, d_exps, down_shexp->data, hq_shexp, d_shexp);
            });
        } else if (listw) {
            q35moe_ffnm_exps_down_list<decltype(t)::value><<<dim3(q35moe_n_embd/q35moe_ffnm_list_rows_down, n_tok*q35moe_n_used), q35moe_warp, 0, stream>>>(
                down_exps->data, hq_exps, list, d_exps);
        } else {
            q35moe_ffnm_exps_down<decltype(t)::value><<<dim3(q35moe_n_embd/q35moe_ffnm_rows, q35moe_n_used), dim3(q35moe_warp, n_tok), 0, stream>>>(
                down_exps->data, hq_exps, ids, own, d_exps);
        }
    });
    CUDA_CHECK(cudaGetLastError());

    if (last != nullptr) {
        (*last)(d_exps, weights, d_shexp, gate, res, n_tok);
    } else {
        q35moe_ffnm_sum<<<dim3(q35moe_n_embd/256, n_tok), 256, 0, stream>>>(
            d_exps, weights, d_shexp, gate, res, static_cast<float *>(op->data));
    }
    CUDA_CHECK(cudaGetLastError());

    // for the fixtures: one line per op
    if (topk && ggml_kperf_trace(GGML_KPERF_QWEN35MOE_FFNM_TOPK)) {
        GGML_LOG_INFO("Q35MOE_FFNM_TOPK_HIT tokens=%d\n", n_tok);
    }
    if (q32 && ggml_kperf_trace(GGML_KPERF_QWEN35MOE_FFNM_Q32)) {
        GGML_LOG_INFO("Q35MOE_FFNM_Q32_HIT tokens=%d %s %s\n", n_tok, ggml_type_name(up_exps->type), ggml_type_name(down_exps->type));
    }
    if (listw && ggml_kperf_trace(GGML_KPERF_QWEN35MOE_FFNM_LIST)) {
        GGML_LOG_INFO("Q35MOE_FFNM_LIST_HIT tokens=%d %s %s\n", n_tok, ggml_type_name(up_exps->type), ggml_type_name(down_exps->type));
    }
}
