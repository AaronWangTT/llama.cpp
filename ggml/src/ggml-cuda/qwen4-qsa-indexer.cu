#include "qwen4-qsa-indexer.cuh"

#if defined(GGML_USE_HIP) && defined(GGML_HIP_GFX1103_FAST)

#include "ggml-kperf.h"
#include "ggml-qwen4-qsa.h"
#include "mma.cuh"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <vector>

namespace {

constexpr int QSA_IDX_EMBD    = 128;
constexpr int QSA_CERT_K_CAP  = 512;
constexpr int QSA_CERT_B_CAP  = 2048;

// Exact F32 lane-wise K dequantization shared by qwen4_qsa_indexer_vec, certified boundary refinement
// (qwen4_qsa_cert_refine), and conditional fallback (qwen4_qsa_indexer_vec_cond) for 0-ULP parity.
// Sync note: keep in sync with upstream lightning_indexer_kernel_vec and verify with hip-qsa-indexer.
template <ggml_type TYPE_K>
static __device__ __forceinline__ float4 qsa_load_k_f32(
        const char * __restrict__ K_table,
        const int32_t cell,
        const int     n_cells,
        const size_t  nbk1,
        const int     i_lane) {
    if (cell >= 0 && cell < n_cells) {
        const char * row = K_table + int64_t(cell) * nbk1;
        if constexpr (TYPE_K == GGML_TYPE_Q8_0) {
            const block_q8_0 * blk = reinterpret_cast<const block_q8_0 *>(row) + (i_lane >> 3);
            const float d = __half2float(blk->d);
            const int8_t * qs = blk->qs + (i_lane & 7) * 4;
            return make_float4(d * qs[0], d * qs[1], d * qs[2], d * qs[3]);
        } else if constexpr (TYPE_K == GGML_TYPE_F16) {
            const half2 * kh = reinterpret_cast<const half2 *>(row) + i_lane * 2;
            const float2 lo = __half22float2(kh[0]);
            const float2 hi = __half22float2(kh[1]);
            return make_float4(lo.x, lo.y, hi.x, hi.y);
        } else if constexpr (TYPE_K == GGML_TYPE_BF16) {
            const nv_bfloat162 * kb = reinterpret_cast<const nv_bfloat162 *>(row) + i_lane * 2;
            const float2 lo = __bfloat1622float2(kb[0]);
            const float2 hi = __bfloat1622float2(kb[1]);
            return make_float4(lo.x, lo.y, hi.x, hi.y);
        } else {
            return reinterpret_cast<const float4 *>(row)[i_lane];
        }
    }
    return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
}

// Exact half2 key staging matching upstream lightning_indexer_kernel_tile (lightning-indexer.cu:379-396).
// Sync note: shared by qwen4_qsa_indexer_wmma_cert_v2, qwen4_qsa_stream_topk_refine, and qwen4_qsa_exact_fallback_row
// for 0-ULP bit-exact parity with stock ggml_lightning_indexer on T >= 8; verify with hip-qsa-indexer.
template <ggml_type TYPE_K>
static __device__ __forceinline__ void qsa_load_k_tile_h2(
        const char * __restrict__ K_table,
        const int32_t cell,
        const int     n_cells,
        const size_t  nbk1,
        const int     c4,
        half2       & lo,
        half2       & hi) {
    if (cell >= 0 && cell < n_cells) {
        const char * row = K_table + int64_t(cell) * nbk1;
        if constexpr (TYPE_K == GGML_TYPE_F16) {
            const half2 * kh = reinterpret_cast<const half2 *>(row) + c4 * 2;
            lo = kh[0];
            hi = kh[1];
        } else if constexpr (TYPE_K == GGML_TYPE_Q8_0) {
            const block_q8_0 * blk = reinterpret_cast<const block_q8_0 *>(row) + (c4 >> 3);
            const float d = __half2float(blk->d);
            const int8_t * qs = blk->qs + (c4 & 7) * 4;
            lo = make_half2(d * qs[0], d * qs[1]);
            hi = make_half2(d * qs[2], d * qs[3]);
        } else if constexpr (TYPE_K == GGML_TYPE_BF16) {
            const nv_bfloat162 * kb = reinterpret_cast<const nv_bfloat162 *>(row) + c4 * 2;
            const float2 fl = __bfloat1622float2(kb[0]);
            const float2 fh = __bfloat1622float2(kb[1]);
            lo = make_half2(fl.x, fl.y);
            hi = make_half2(fh.x, fh.y);
        } else {
            const float4 kv = reinterpret_cast<const float4 *>(row)[c4];
            lo = make_half2(kv.x, kv.y);
            hi = make_half2(kv.z, kv.w);
        }
    } else {
        lo = make_half2(0.0f, 0.0f);
        hi = lo;
    }
}

// Exact sequential 128-element FMA score for one (token, pool) matching lightning_indexer_kernel_tile
// (lightning-indexer.cu:442-484) instruction-for-instruction (half-staged K, F32 Q, sequential c=0..63 fmaf).
template <ggml_type TYPE_K>
static __device__ __forceinline__ float qsa_score_tile_exact(
        const char    * __restrict__ q_tok,
        const char    * __restrict__ K_table,
        const int32_t                cell,
        const float   * __restrict__ w_tok,
        const float                  m_val,
        const int                    n_head,
        const int                    n_cells,
        const size_t                 nbq1,
        const size_t                 nbk1) {
    float score = 0.0f;
    for (int h0 = 0; h0 < n_head; h0 += 4) {
        const int nh = min(4, n_head - h0);
        float qk[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        for (int c4 = 0; c4 < 32; ++c4) {
            half2 lo, hi;
            qsa_load_k_tile_h2<TYPE_K>(K_table, cell, n_cells, nbk1, c4, lo, hi);
            const float2 k0 = __half22float2(lo);
            const float2 k1 = __half22float2(hi);
#pragma unroll
            for (int dh = 0; dh < 4; ++dh) {
                if (dh < nh) {
                    const float4 qv = reinterpret_cast<const float4 *>(q_tok + (h0 + dh) * nbq1)[c4];
                    qk[dh] = fmaf(k0.x, qv.x, qk[dh]);
                    qk[dh] = fmaf(k0.y, qv.y, qk[dh]);
                    qk[dh] = fmaf(k1.x, qv.z, qk[dh]);
                    qk[dh] = fmaf(k1.y, qv.w, qk[dh]);
                }
            }
        }
#pragma unroll
        for (int dh = 0; dh < 4; ++dh) {
            if (dh < nh) {
                score += fmaxf(qk[dh], 0.0f) * w_tok[h0 + dh];
            }
        }
    }
    return score + m_val;
}

static __device__ __forceinline__ uint32_t qsa_float_to_ordered(float value) {
    const uint32_t bits = __float_as_uint(value);
    const uint32_t mask = uint32_t(-int32_t(bits >> 31)) | 0x80000000u;
    return bits ^ mask;
}

static __device__ __forceinline__ float qsa_ordered_to_float(uint32_t ord) {
    const uint32_t mask = (ord & 0x80000000u) ? 0x80000000u : 0xFFFFFFFFu;
    return __uint_as_float(ord ^ mask);
}

// Convert F32 -> normal FP16 (flushing FP16 subnormals < 2^-14 to 0.0h so RDNA3 WMMA FTZ matches
// residual = v - float(h_out) exactly) and flag NaN/Inf/|v|>65504 for exact F32 fallback.
static __device__ __forceinline__ void qsa_f32_to_f16_ftz(float v, half & h_out, float & res_out, bool & bad) {
    const float av = fabsf(v);
    if (!(av <= 65504.0f)) {
        bad     = true;
        h_out   = __float2half(0.0f);
        res_out = 0.0f;
        return;
    }
    if (av < 6.103515625e-5f) {
        h_out   = __float2half(0.0f);
        res_out = v;
    } else {
        h_out   = __float2half(v);
        res_out = v - __half2float(h_out);
    }
}

static __device__ __forceinline__ float qsa_cert_delta(float A_t, float B_t, float N_k, float E_k) {
    return fmaf(1.001f, fmaf(A_t, N_k, B_t * E_k), 1e-12f);
}

static __device__ __forceinline__ float qsa_cert_eps(float s, float delta) {
    return fmaf(1e-6f, fabsf(s), delta);
}

// Evaluate pool_mask entry for (token, pool): either compact I32 [2] range {p0, nv} or dense F16 [n_pool].
static __device__ __forceinline__ float qsa_mask_val(
        const char * __restrict__ m_row, const bool range_mask, const int i_kv) {
    if (range_mask) {
        const int2 pr = *reinterpret_cast<const int2 *>(m_row);
        return (i_kv >= pr.x && i_kv < pr.x + pr.y) ? 0.0f : -INFINITY;
    }
    return __half2float(reinterpret_cast<const half *>(m_row)[i_kv]);
}

// Exact F32 multi-token direct indexer for decode/verify and small batches (T < 8).
// Reads each pooled key from k_table via pool_cells ONCE across all T tokens (skipping gather_pooled
// and eliminating T-fold key re-reads) while preserving 0-ULP bit-exactness with upstream
// gather_pooled + lightning_indexer_kernel_vec.
template <int WARPS_PER_BLOCK, int K_VECS_PER_WARP, ggml_type TYPE_K>
static __global__ void qwen4_qsa_indexer_vec(
        const float   * __restrict__ Q,
        const char    * __restrict__ K_table,
        const int32_t * __restrict__ pool_cells,
        const float   * __restrict__ W,
        const char    * __restrict__ M,
        float         * __restrict__ dst,
        const int n_head,
        const int n_batch,
        const int n_pool,
        const int n_cells,
        const int nem3,
        const bool range_mask,
        const size_t nb1,  const size_t nb3,
        const size_t nbq1, const size_t nbq2, const size_t nbq3,
        const size_t nbk1,
        const size_t nbw1, const size_t nbw3,
        const size_t nbm1, const size_t nbm3) {
    constexpr int K_VECS_PER_BLOCK = WARPS_PER_BLOCK * K_VECS_PER_WARP;

    const int i_stream       = blockIdx.z;
    const int i_warp         = threadIdx.y;
    const int i_lane         = threadIdx.x;
    const int tid            = i_warp * WARP_SIZE + i_lane;
    const int start_kv_block = blockIdx.x * K_VECS_PER_BLOCK;
    const int start_kv       = start_kv_block + i_warp * K_VECS_PER_WARP;

    // Phase 1: load and dequantize K_VECS_PER_WARP pooled keys ONCE into registers (exact F32).
    float4 k_reg[K_VECS_PER_WARP];
#pragma unroll
    for (int k = 0; k < K_VECS_PER_WARP; ++k) {
        const int i_kv = start_kv + k;
        const int32_t cell = (i_kv < n_pool) ? pool_cells[i_kv] : -1;
        k_reg[k] = qsa_load_k_f32<TYPE_K>(K_table, cell, n_cells, nbk1, i_lane);
    }

    const char * q_stream   = reinterpret_cast<const char *>(Q)   + i_stream * nbq3;
    const char * w_stream   = reinterpret_cast<const char *>(W)   + i_stream * nbw3;
    const char * m_stream   = reinterpret_cast<const char *>(M)   + (i_stream % nem3) * nbm3;
    char       * dst_stream = reinterpret_cast<char *>(dst)       + i_stream * nb3;

    __shared__ float dst_shared[K_VECS_PER_BLOCK];

    // Phase 2: score all n_batch tokens reusing register-resident keys.
    for (int i_batch = 0; i_batch < n_batch; ++i_batch) {
        float score_k[K_VECS_PER_WARP] = { 0.0f };
        const char  * q_tok = q_stream + i_batch * nbq2;
        const float * w_tok = reinterpret_cast<const float *>(w_stream + i_batch * nbw1);

        for (int h = 0; h < n_head; ++h) {
            const float  w_val = w_tok[h];
            const float4 q_vec = reinterpret_cast<const float4 *>(q_tok + h * nbq1)[i_lane];

#pragma unroll
            for (int k = 0; k < K_VECS_PER_WARP; ++k) {
                float qk = 0.0f;
                ggml_cuda_mad(qk, q_vec.x, k_reg[k].x);
                ggml_cuda_mad(qk, q_vec.y, k_reg[k].y);
                ggml_cuda_mad(qk, q_vec.z, k_reg[k].z);
                ggml_cuda_mad(qk, q_vec.w, k_reg[k].w);
                float sum = warp_reduce_sum(qk);
                if (i_lane == 0) {
                    sum = (sum > 0.0f) ? sum : 0.0f;
                    score_k[k] += sum * w_val;
                }
            }
        }

        if (i_lane == 0) {
#pragma unroll
            for (int k = 0; k < K_VECS_PER_WARP; ++k) {
                dst_shared[i_warp * K_VECS_PER_WARP + k] = score_k[k];
            }
        }
        __syncthreads();

        if (tid < K_VECS_PER_BLOCK) {
            const int i_kv = start_kv_block + tid;
            if (i_kv < n_pool) {
                const char * m_row   = m_stream + i_batch * nbm1;
                float      * dst_row = reinterpret_cast<float *>(dst_stream + i_batch * nb1);
                dst_row[i_kv] = dst_shared[tid] + qsa_mask_val(m_row, range_mask, i_kv);
            }
        }
        if (i_batch + 1 < n_batch) {
            __syncthreads();
        }
    }
}

// Same lane pairs as warp_reduce_sum (xor 16, 8, 4, 2, 1), so the same bits; copy of mmvq_dpp_reduce_sum32 (mmvq.cu).
static __device__ __forceinline__ float qsa_dpp_reduce_sum32(float x) {
#if defined(__gfx1103__)
    x += __uint_as_float(__builtin_amdgcn_permlanex16(__float_as_uint(x), __float_as_uint(x), 0x76543210u, 0xfedcba98u, false, false));
    x += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, x), 0x168, 0xF, 0xF, true));
    x += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, x), 0x164, 0xF, 0xF, true));
    x += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, x), 0x162, 0xF, 0xF, true));
    x += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, x), 0x161, 0xF, 0xF, true));
    return x;
#else
    return warp_reduce_sum(x);
#endif
}

static_assert(sizeof(block_q8_0) == 2 + QK8_0 && QK8_0 == 32, "qwen4_qsa_indexer_kcmp copies Q8_0 blocks of 32 values with the scale first");
static_assert(QSA_IDX_EMBD == 4 * WARP_SIZE, "qwen4_qsa_indexer_kcmp: each lane holds 4 values of a key");

// qwen4.qsa_kcompact tables in groups of 4 slots: cmp_qs holds 512 B per group, the 16 B at 16*l are the quant bytes 4l..4l+3
// of the 4 slots in slot order (one 16 B load gives lane l its part of 4 keys); cmp_d holds 16 scales per group, [block][slot].
static __device__ __forceinline__ int64_t kcmp_qs_i32(const int64_t slot, const int lane) {
    return (slot >> 2) * QSA_IDX_EMBD + lane * 4 + (slot & 3);
}

static __device__ __forceinline__ int64_t kcmp_d_half(const int64_t slot, const int blk) {
    return (slot >> 2) * (4 * (QSA_IDX_EMBD / QK8_0)) + blk * 4 + (slot & 3);
}

// the expression of qsa_load_k_f32<GGML_TYPE_Q8_0> on 4 stored quant bytes
static __device__ __forceinline__ float4 kcmp_deq(const uint32_t u, const half dh) {
    const float d = __half2float(dh);
    return make_float4(d * int8_t(u & 0xff), d * int8_t((u >> 8) & 0xff), d * int8_t((u >> 16) & 0xff), d * int8_t(u >> 24));
}

typedef uint32_t kcmp_u32x4 __attribute__((ext_vector_type(4)));
typedef uint32_t kcmp_u32x2 __attribute__((ext_vector_type(2)));

// lane part of the 4 keys of group g (streamed once, so non-temporal)
static __device__ __forceinline__ void kcmp_load_group(uint4 & qs, uint2 & d, const int32_t * cmp_qs, const half * cmp_d, const int64_t g, const int lane) {
    const kcmp_u32x4 q4 = __builtin_nontemporal_load(reinterpret_cast<const kcmp_u32x4 *>(cmp_qs + kcmp_qs_i32(4 * g, lane)));
    const kcmp_u32x2 d2 = __builtin_nontemporal_load(reinterpret_cast<const kcmp_u32x2 *>(cmp_d + kcmp_d_half(4 * g, lane >> 3)));
    qs = make_uint4(q4.x, q4.y, q4.z, q4.w);
    d  = make_uint2(d2.x, d2.y);
}

// keys of 4 pools whose codes are not one group in slot order: slots one by one, and the K_table row for a code < 0
// (copied into slot -2 - code for a code <= -2)
static __device__ __forceinline__ void kcmp_keys_slow(
        float4 * k, const int32_t * code, const int64_t i0,
        const char * __restrict__ K_table, const int32_t * __restrict__ pool_cells, int32_t * cmp_qs, half * cmp_d,
        const int n_pool, const int n_cells, const size_t nbk1, const int lane) {
    if (code[0] >= 0 && code[1] >= 0 && code[2] >= 0 && code[3] >= 0) {
        uint32_t u[4];
        half     dh[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            u[j]  = uint32_t(cmp_qs[kcmp_qs_i32(code[j], lane)]);
            dh[j] = cmp_d[kcmp_d_half(code[j], lane >> 3)];
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            k[j] = kcmp_deq(u[j], dh[j]);
        }
        return;
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        if (code[j] >= 0) {
            k[j] = kcmp_deq(uint32_t(cmp_qs[kcmp_qs_i32(code[j], lane)]), cmp_d[kcmp_d_half(code[j], lane >> 3)]);
            continue;
        }
        const int64_t i_kv = i0 + j;
        const int32_t cell = (i_kv < n_pool) ? pool_cells[i_kv] : -1;
        half   dh = __float2half(0.0f);
        int8_t q0 = 0, q1 = 0, q2 = 0, q3 = 0;
        if (cell >= 0 && cell < n_cells) {
            // the expression of qsa_load_k_f32<GGML_TYPE_Q8_0>, with the bytes kept for the copy
            const block_q8_0 * blk = reinterpret_cast<const block_q8_0 *>(K_table + int64_t(cell) * nbk1) + (lane >> 3);
            dh = blk->d;
            const int8_t * qs = blk->qs + (lane & 7) * 4;
            q0 = qs[0];
            q1 = qs[1];
            q2 = qs[2];
            q3 = qs[3];
            const float d = __half2float(dh);
            k[j] = make_float4(d * q0, d * q1, d * q2, d * q3);
        } else {
            k[j] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
        if (code[j] <= -2) {
            const int64_t slot = -2 - int64_t(code[j]);
            cmp_qs[kcmp_qs_i32(slot, lane)] = int32_t(uint32_t(uint8_t(q0)) | uint32_t(uint8_t(q1)) << 8 |
                                                      uint32_t(uint8_t(q2)) << 16 | uint32_t(uint8_t(q3)) << 24);
            if ((lane & 7) == 0) {
                cmp_d[kcmp_d_half(slot, lane >> 3)] = dh;
            }
        }
    }
}

// x of lane ^ O (the lane pairs of warp_reduce_sum)
template <int O>
static __device__ __forceinline__ float kcmp_xor_lane(const float x) {
#if defined(__gfx1103__)
    if constexpr (O == 16) {
        return __uint_as_float(__builtin_amdgcn_permlanex16(__float_as_uint(x), __float_as_uint(x), 0x76543210u, 0xfedcba98u, false, false));
    } else {
        return __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, x), 0x160 + O, 0xF, 0xF, true));
    }
#else
    return ggml_cuda_shfl_xor(x, O, WARP_SIZE);
#endif
}

// x of lane + O within a row of 16 lanes (row_shl O). Lanes whose lane + O leaves the row get 0 on gfx1103 and
// their own x otherwise; the callers read only lanes that stay in their row.
template <int O>
static __device__ __forceinline__ float kcmp_row_shl(const float x) {
#if defined(__gfx1103__)
    return __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, x), 0x100 + O, 0xF, 0xF, true));
#else
    return __shfl_down(x, O, 16);
#endif
}

// one step of a transposed butterfly: N sums per lane -> N/2, the lane with bit O set keeps the upper half.
// Each kept sum adds the same two lanes as warp_reduce_sum at that step, so every final sum has its bits
// (the add may swap its operands: equal bits except a NaN payload, and the relu after it maps any NaN to 0).
template <int O, int N>
static __device__ __forceinline__ void kcmp_tr_step(float * v, const int lane) {
    const bool hi = (lane & O) != 0;
#pragma unroll
    for (int j = 0; j < N / 2; ++j) {
        const float send = hi ? v[j] : v[j + N / 2];
        const float keep = hi ? v[j + N / 2] : v[j];
        v[j] = keep + kcmp_xor_lane<O>(send);
    }
}

// the 4 codes of pools i0 .. i0 + 3 (-1 past n_pool); true when they are the slots of one group in order
static __device__ __forceinline__ bool kcmp_codes(int32_t * code, const int32_t * __restrict__ pool_slot, const int64_t i0, const int n_pool, const bool slot_vec) {
    if (slot_vec && i0 + 3 < n_pool) {
        const int4 c4 = *reinterpret_cast<const int4 *>(pool_slot + i0);
        code[0] = c4.x;
        code[1] = c4.y;
        code[2] = c4.z;
        code[3] = c4.w;
    } else {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            code[j] = (i0 + j < n_pool) ? pool_slot[i0 + j] : -1;
        }
    }
    return code[0] >= 0 && (code[0] & 3) == 0 && code[1] == code[0] + 1 && code[2] == code[0] + 2 && code[3] == code[0] + 3;
}

// qwen4.qsa_kcompact: qwen4_qsa_indexer_vec<.., Q8_0> for one stream that reads each pooled key from the compact tables
// and refreshes stale slots from K_table in the same pass. Per pool code v: v >= 0 reads slot v, -1 reads K_table at
// pool_cells, v <= -2 reads K_table and copies the row into slot -2 - v.
// A warp scores chunks of 4 pools with a grid stride. The codes of a chunk load two chunks ahead; a chunk whose codes are
// one group in slot order loads its table bytes (16 B + 8 B per lane) one chunk ahead, other chunks read slot by slot.
// Same dequantization expression as qsa_load_k_f32, same lane pairs in the reductions and the same head order:
// 0-ULP equal to qwen4_qsa_indexer_vec. n_head == 4 uses a transposed reduction (16 sums per lane), else one butterfly per
// head and key.
template <int WARPS_PER_BLOCK>
static __global__ void __launch_bounds__(WARPS_PER_BLOCK * WARP_SIZE) qwen4_qsa_indexer_kcmp(
        const float   * __restrict__ Q,
        const char    * __restrict__ K_table,
        const int32_t * __restrict__ pool_cells,
        const int32_t * __restrict__ pool_slot,
        int32_t       *              cmp_qs,
        half          *              cmp_d,
        const float   * __restrict__ W,
        const char    * __restrict__ M,
        float         * __restrict__ dst,
        const int n_head,
        const int n_batch,
        const int n_pool,
        const int n_cells,
        const bool range_mask,
        const size_t nb1,
        const size_t nbq1, const size_t nbq2,
        const size_t nbk1,
        const size_t nbw1,
        const size_t nbm1) {
    const int     i_warp   = __builtin_amdgcn_readfirstlane(threadIdx.y);
    const int     i_lane   = threadIdx.x;
    const int64_t n_chunk  = (int64_t(n_pool) + 3) / 4;
    const int64_t stride   = int64_t(gridDim.x) * WARPS_PER_BLOCK;
    const bool    slot_vec = (reinterpret_cast<uintptr_t>(pool_slot) % sizeof(int4)) == 0;

    int64_t c = int64_t(blockIdx.x) * WARPS_PER_BLOCK + i_warp;
    if (c >= n_chunk) {
        return;
    }

    // token 0 of the n_head == 4 path: q, w and the range mask stay in registers
    const bool h4 = n_head == 4;
    float4 q_first[4];
    float  w_first[4];
    if (h4) {
#pragma unroll
        for (int h = 0; h < 4; ++h) {
            q_first[h] = reinterpret_cast<const float4 *>(reinterpret_cast<const char *>(Q) + h * nbq1)[i_lane];
            w_first[h] = W[h];
        }
    }
    int2 r_first = make_int2(0, 0);
    if (range_mask) {
        r_first = *reinterpret_cast<const int2 *>(M);
    }

    int32_t code[4], code_nxt[4];
    bool grp     = kcmp_codes(code,     pool_slot, 4 * c,            n_pool, slot_vec);
    bool grp_nxt = kcmp_codes(code_nxt, pool_slot, 4 * (c + stride), n_pool, slot_vec);
    // A chunk that is not a group loads the first 512 B of Q instead (the bytes are not used): another warp of the same
    // launch may be refreshing any table slot that is not in this chunk's codes, and Q is not written in the launch.
    // The load stays unconditional, so the wait counts stay static (a conditional load costs 2-5% on all-group chunks).
    // Q row 0 is 128 floats = 512 B and 16 B aligned (the float4 loads of q_first need that too).
    const int32_t * q_as_qs = reinterpret_cast<const int32_t *>(Q);
    const half    * q_as_d  = reinterpret_cast<const half    *>(Q);
    uint4 qs_cur;
    uint2 d_cur;
    kcmp_load_group(qs_cur, d_cur, grp ? cmp_qs : q_as_qs, grp ? cmp_d : q_as_d, grp ? int64_t(code[0]) >> 2 : 0, i_lane);

#pragma unroll 1
    for (; c < n_chunk; c += stride) {
        const int64_t i0 = 4 * c;
        uint4 qs_nxt;
        uint2 d_nxt;
        kcmp_load_group(qs_nxt, d_nxt, grp_nxt ? cmp_qs : q_as_qs, grp_nxt ? cmp_d : q_as_d, grp_nxt ? int64_t(code_nxt[0]) >> 2 : 0, i_lane);
        int32_t code_nn[4];
        const bool grp_nn = kcmp_codes(code_nn, pool_slot, 4 * (c + 2 * stride), n_pool, slot_vec);

        float4 k[4];
        if (grp) {
            k[0] = kcmp_deq(qs_cur.x, __ushort_as_half(uint16_t(d_cur.x & 0xffff)));
            k[1] = kcmp_deq(qs_cur.y, __ushort_as_half(uint16_t(d_cur.x >> 16)));
            k[2] = kcmp_deq(qs_cur.z, __ushort_as_half(uint16_t(d_cur.y & 0xffff)));
            k[3] = kcmp_deq(qs_cur.w, __ushort_as_half(uint16_t(d_cur.y >> 16)));
        } else {
            kcmp_keys_slow(k, code, i0, K_table, pool_cells, cmp_qs, cmp_d, n_pool, n_cells, nbk1, i_lane);
        }

        for (int i_batch = 0; i_batch < n_batch; ++i_batch) {
            const char  * q_tok   = reinterpret_cast<const char *>(Q) + i_batch * nbq2;
            const float * w_tok   = reinterpret_cast<const float *>(reinterpret_cast<const char *>(W) + i_batch * nbw1);
            const char  * m_row   = M + i_batch * nbm1;
            float       * dst_row = reinterpret_cast<float *>(reinterpret_cast<char *>(dst) + i_batch * nb1);
            if (h4) {
                float4 qh[4];
                float  wh[4];
                if (i_batch == 0) {
#pragma unroll
                    for (int h = 0; h < 4; ++h) {
                        qh[h] = q_first[h];
                        wh[h] = w_first[h];
                    }
                } else {
#pragma unroll
                    for (int h = 0; h < 4; ++h) {
                        qh[h] = reinterpret_cast<const float4 *>(q_tok + h * nbq1)[i_lane];
                        wh[h] = w_tok[h];
                    }
                }
                // v[4*j + h]: partial dot product of key j and head h
                float v[16];
#pragma unroll
                for (int h = 0; h < 4; ++h) {
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        float qk = 0.0f;
                        ggml_cuda_mad(qk, qh[h].x, k[j].x);
                        ggml_cuda_mad(qk, qh[h].y, k[j].y);
                        ggml_cuda_mad(qk, qh[h].z, k[j].z);
                        ggml_cuda_mad(qk, qh[h].w, k[j].w);
                        v[4 * j + h] = qk;
                    }
                }
                kcmp_tr_step<16, 16>(v, i_lane);
                kcmp_tr_step<8, 8>(v, i_lane);
                kcmp_tr_step<4, 4>(v, i_lane);
                kcmp_tr_step<2, 2>(v, i_lane);
                v[0] += kcmp_xor_lane<1>(v[0]);
                // lane l holds the sum of head (l >> 1) & 3 of key l >> 3; lane 8*j takes the 4 heads of key j (row_shl 2, 4, 6)
                float sum = v[0];
                sum = (sum > 0.0f) ? sum : 0.0f;
                const float s1 = kcmp_row_shl<2>(sum);
                const float s2 = kcmp_row_shl<4>(sum);
                const float s3 = kcmp_row_shl<6>(sum);
                if ((i_lane & 7) == 0) {
                    float score = 0.0f;
                    score += sum * wh[0];
                    score += s1 * wh[1];
                    score += s2 * wh[2];
                    score += s3 * wh[3];
                    const int64_t i_kv = i0 + (i_lane >> 3);
                    if (i_kv < n_pool) {
                        const int p = int(i_kv);
                        float m_val;
                        if (range_mask && i_batch == 0) {
                            m_val = (p >= r_first.x && p < r_first.x + r_first.y) ? 0.0f : -INFINITY;
                        } else {
                            m_val = qsa_mask_val(m_row, range_mask, p);
                        }
                        dst_row[p] = score + m_val;
                    }
                }
            } else {
                float score_k[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
                for (int h = 0; h < n_head; ++h) {
                    const float  w_val = w_tok[h];
                    const float4 q_vec = reinterpret_cast<const float4 *>(q_tok + h * nbq1)[i_lane];
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        float qk = 0.0f;
                        ggml_cuda_mad(qk, q_vec.x, k[j].x);
                        ggml_cuda_mad(qk, q_vec.y, k[j].y);
                        ggml_cuda_mad(qk, q_vec.z, k[j].z);
                        ggml_cuda_mad(qk, q_vec.w, k[j].w);
                        float sum = qsa_dpp_reduce_sum32(qk);
                        if (i_lane == 0) {
                            sum = (sum > 0.0f) ? sum : 0.0f;
                            score_k[j] += sum * w_val;
                        }
                    }
                }
                if (i_lane == 0) {
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const int64_t i_kv = i0 + j;
                        if (i_kv < n_pool) {
                            dst_row[i_kv] = score_k[j] + qsa_mask_val(m_row, range_mask, int(i_kv));
                        }
                    }
                }
            }
        }

        grp     = grp_nxt;
        grp_nxt = grp_nn;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            code[j]     = code_nxt[j];
            code_nxt[j] = code_nn[j];
        }
        qs_cur = qs_nxt;
        d_cur  = d_nxt;
    }
}

// Lossy RDNA3 WMMA token-x-key tiled direct indexer for prefill (T >= 8, opt-in via GGML_QWEN4_INDEXER_WMMA=1).
// Converts Q (F32) and K (Q8_0/F16/BF16/F32) to half for v_wmma_f32_16x16x16_f16 (in qwen4exp, pooled keys are
// RMS-normed and well within FP16 range, so BF16/F32 inputs do not overflow half).
// D(i, j) has i = tok_local = 2*l + lane/16 and j = key_local = lane % 16 (RDNA3 WMMA layout, coalesced),
// eliminating LDS epilogue staging completely. Grid maps blockIdx.x = key tile, blockIdx.y = token tile
// so consecutive workgroups stream through dst/M rows sequentially without L2/TLB thrashing while keeping Q_tile L2-resident.
template <int BM, int BN, int WARPS_M, int WARPS_N, ggml_type TYPE_K>
static __global__ void qwen4_qsa_indexer_wmma(
        const float   * __restrict__ Q,
        const char    * __restrict__ K_table,
        const int32_t * __restrict__ pool_cells,
        const float   * __restrict__ W,
        const char    * __restrict__ M,
        float         * __restrict__ dst,
        const int n_head,
        const int n_batch,
        const int n_pool,
        const int n_cells,
        const int nem3,
        const bool range_mask,
        const size_t nb1,  const size_t nb3,
        const size_t nbq1, const size_t nbq2, const size_t nbq3,
        const size_t nbk1,
        const size_t nbw1, const size_t nbw3,
        const size_t nbm1, const size_t nbm3) {
    constexpr int MMA_DIM           = 16;
    constexpr int WARPS_PER_BLOCK   = WARPS_M * WARPS_N;
    constexpr int THREADS_PER_BLOCK = WARPS_PER_BLOCK * WARP_SIZE;
    constexpr int TM                = BM / (WARPS_M * MMA_DIM);
    constexpr int TN                = BN / (WARPS_N * MMA_DIM);
    constexpr int N_EMBD_PADDED     = QSA_IDX_EMBD + 8;
    constexpr int N_EMBD_TILES      = QSA_IDX_EMBD / MMA_DIM;

    static_assert(BM % (WARPS_M * MMA_DIM) == 0, "BM must divide WARPS_M * 16");
    static_assert(BN % (WARPS_N * MMA_DIM) == 0, "BN must divide WARPS_N * 16");

    using tile_qk = ggml_cuda_mma::tile<MMA_DIM, MMA_DIM, float, ggml_cuda_mma::DATA_LAYOUT_J_MAJOR>;
    constexpr ggml_cuda_mma::data_layout input_layout = ggml_cuda_mma::get_input_data_layout();
    using tile_ab = ggml_cuda_mma::tile<MMA_DIM, MMA_DIM / 2, half2, input_layout>;

    const int start_kv    = blockIdx.x * BN;
    const int start_batch = blockIdx.y * BM;
    const int i_stream    = blockIdx.z;
    const int i_warp      = threadIdx.y;
    const int i_lane      = threadIdx.x;
    const int tid         = i_warp * WARP_SIZE + i_lane;
    const int warp_m      = i_warp / WARPS_N;
    const int warp_n      = i_warp % WARPS_N;

    __shared__ int32_t cell_shared[BN];
    __shared__ half    k_shared[BN][N_EMBD_PADDED];
    __shared__ half    q_shared[BM][N_EMBD_PADDED];
    __shared__ float   w_shared[BM];

    // Phase 1: stage BN cell indices and dequantize BN keys ONCE into k_shared.
    for (int i = tid; i < BN; i += THREADS_PER_BLOCK) {
        const int i_kv = start_kv + i;
        cell_shared[i] = (i_kv < n_pool) ? pool_cells[i_kv] : -1;
    }
    __syncthreads();

    if constexpr (TYPE_K == GGML_TYPE_Q8_0) {
        constexpr int N_K_VEC8 = BN * (QSA_IDX_EMBD / 8);
#pragma unroll
        for (int i = tid; i < N_K_VEC8; i += THREADS_PER_BLOCK) {
            const int r  = i >> 4;
            const int c8 = i & 15;
            const int32_t cell = cell_shared[r];
            __align__(16) half2 h2[4];
            if (cell >= 0 && cell < n_cells) {
                const block_q8_0 * blk = reinterpret_cast<const block_q8_0 *>(K_table + int64_t(cell) * nbk1) + (c8 >> 2);
                const float d = __half2float(blk->d);
                const int8_t * qs = blk->qs + (c8 & 3) * 8;
                h2[0] = make_half2(d * qs[0], d * qs[1]);
                h2[1] = make_half2(d * qs[2], d * qs[3]);
                h2[2] = make_half2(d * qs[4], d * qs[5]);
                h2[3] = make_half2(d * qs[6], d * qs[7]);
            } else {
                h2[0] = make_half2(0.0f, 0.0f);
                h2[1] = h2[0];
                h2[2] = h2[0];
                h2[3] = h2[0];
            }
            ggml_cuda_memcpy_1<16>(&k_shared[r][c8 * 8], h2);
        }
    } else if constexpr (TYPE_K == GGML_TYPE_F16) {
        constexpr int N_K_VEC8 = BN * (QSA_IDX_EMBD / 8);
#pragma unroll
        for (int i = tid; i < N_K_VEC8; i += THREADS_PER_BLOCK) {
            const int r  = i >> 4;
            const int c8 = i & 15;
            const int32_t cell = cell_shared[r];
            if (cell >= 0 && cell < n_cells) {
                const int4 * src = reinterpret_cast<const int4 *>(K_table + int64_t(cell) * nbk1);
                *reinterpret_cast<int4 *>(&k_shared[r][c8 * 8]) = src[c8];
            } else {
                *reinterpret_cast<int4 *>(&k_shared[r][c8 * 8]) = make_int4(0, 0, 0, 0);
            }
        }
    } else if constexpr (TYPE_K == GGML_TYPE_BF16) {
        constexpr int N_K_VEC4 = BN * (QSA_IDX_EMBD / 4);
#pragma unroll
        for (int i = tid; i < N_K_VEC4; i += THREADS_PER_BLOCK) {
            const int r  = i >> 5;
            const int c4 = i & 31;
            const int32_t cell = cell_shared[r];
            __align__(8) half2 h2[2];
            if (cell >= 0 && cell < n_cells) {
                const nv_bfloat162 * kb = reinterpret_cast<const nv_bfloat162 *>(K_table + int64_t(cell) * nbk1) + c4 * 2;
                const float2 lo = __bfloat1622float2(kb[0]);
                const float2 hi = __bfloat1622float2(kb[1]);
                h2[0] = make_half2(lo.x, lo.y);
                h2[1] = make_half2(hi.x, hi.y);
            } else {
                h2[0] = make_half2(0.0f, 0.0f);
                h2[1] = h2[0];
            }
            ggml_cuda_memcpy_1<8>(&k_shared[r][c4 * 4], h2);
        }
    } else {
        constexpr int N_K_VEC4 = BN * (QSA_IDX_EMBD / 4);
#pragma unroll
        for (int i = tid; i < N_K_VEC4; i += THREADS_PER_BLOCK) {
            const int r  = i >> 5;
            const int c4 = i & 31;
            const int32_t cell = cell_shared[r];
            __align__(8) half2 h2[2];
            if (cell >= 0 && cell < n_cells) {
                const float4 kv = reinterpret_cast<const float4 *>(K_table + int64_t(cell) * nbk1)[c4];
                h2[0] = make_half2(kv.x, kv.y);
                h2[1] = make_half2(kv.z, kv.w);
            } else {
                h2[0] = make_half2(0.0f, 0.0f);
                h2[1] = h2[0];
            }
            ggml_cuda_memcpy_1<8>(&k_shared[r][c4 * 4], h2);
        }
    }

    const char * q_stream   = reinterpret_cast<const char *>(Q)   + i_stream * nbq3;
    const char * w_stream   = reinterpret_cast<const char *>(W)   + i_stream * nbw3;
    const char * m_stream   = reinterpret_cast<const char *>(M)   + (i_stream % nem3) * nbm3;
    char       * dst_stream = reinterpret_cast<char *>(dst)       + i_stream * nb3;

    tile_qk score[TN][TM]; // zero-initialized

    // Phase 2: iterate over heads, staging Q_h and W_h, accumulating ReLU(K @ Q_h^T) * W_h via WMMA.
    constexpr int N_Q_VEC4 = BM * (QSA_IDX_EMBD / 4);
    for (int h = 0; h < n_head; ++h) {
        if (tid < BM) {
            const int i_batch = start_batch + tid;
            w_shared[tid] = (i_batch < n_batch)
                ? reinterpret_cast<const float *>(w_stream + i_batch * nbw1)[h]
                : 0.0f;
        }

#pragma unroll
        for (int i = tid; i < N_Q_VEC4; i += THREADS_PER_BLOCK) {
            const int r  = i >> 5;
            const int c4 = i & 31;
            const int i_batch = start_batch + r;
            __align__(8) half2 h2[2];
            if (i_batch < n_batch) {
                const float4 qv = *reinterpret_cast<const float4 *>(q_stream + h * nbq1 + i_batch * nbq2 + c4 * sizeof(float4));
                h2[0] = make_half2(qv.x, qv.y);
                h2[1] = make_half2(qv.z, qv.w);
            } else {
                h2[0] = make_half2(0.0f, 0.0f);
                h2[1] = h2[0];
            }
            ggml_cuda_memcpy_1<8>(&q_shared[r][c4 * 4], h2);
        }

        __syncthreads();

        tile_qk qk[TN][TM]; // zero-initialized
#pragma unroll
        for (int et = 0; et < N_EMBD_TILES; ++et) {
            tile_ab Aq[TM];
            tile_ab Bk[TN];
#pragma unroll
            for (int tm = 0; tm < TM; ++tm) {
                const int t_row = (warp_m * TM + tm) * MMA_DIM;
                ggml_cuda_mma::load_generic(Aq[tm], reinterpret_cast<const half2 *>(&q_shared[t_row][et * MMA_DIM]), N_EMBD_PADDED / 2);
            }
#pragma unroll
            for (int tn = 0; tn < TN; ++tn) {
                const int k_row = (warp_n * TN + tn) * MMA_DIM;
                ggml_cuda_mma::load_generic(Bk[tn], reinterpret_cast<const half2 *>(&k_shared[k_row][et * MMA_DIM]), N_EMBD_PADDED / 2);
            }
#pragma unroll
            for (int tn = 0; tn < TN; ++tn) {
#pragma unroll
                for (int tm = 0; tm < TM; ++tm) {
                    // DATA_LAYOUT_J_MAJOR: get_i(l) = 2*l + lane/16 (row of Aq = token), get_j(l) = lane%16 (row of Bk = key).
                    ggml_cuda_mma::mma(qk[tn][tm], Aq[tm], Bk[tn]);
                }
            }
        }

#pragma unroll
        for (int tm = 0; tm < TM; ++tm) {
            const int t_base = (warp_m * TM + tm) * MMA_DIM;
#pragma unroll
            for (int l = 0; l < tile_qk::ne; ++l) {
                const float w_val = w_shared[t_base + tile_qk::get_i(l)];
#pragma unroll
                for (int tn = 0; tn < TN; ++tn) {
                    const float v = qk[tn][tm].x[l];
                    score[tn][tm].x[l] += (v > 0.0f ? v : 0.0f) * w_val;
                }
            }
        }

        if (h + 1 < n_head) {
            __syncthreads();
        }
    }

    // Phase 3: direct coalesced epilogue from WMMA registers (get_j(l) = lane % 16 -> 16 consecutive keys per half-warp).
#pragma unroll
    for (int tm = 0; tm < TM; ++tm) {
        const int t_base = start_batch + (warp_m * TM + tm) * MMA_DIM;
#pragma unroll
        for (int l = 0; l < tile_qk::ne; ++l) {
            const int i_batch = t_base + tile_qk::get_i(l);
            if (i_batch >= n_batch) {
                continue;
            }
            const char * m_row   = m_stream + i_batch * nbm1;
            float      * dst_row = reinterpret_cast<float *>(dst_stream + i_batch * nb1);
            const int    k_lane  = tile_qk::get_j(l);
#pragma unroll
            for (int tn = 0; tn < TN; ++tn) {
                const int i_kv = start_kv + (warp_n * TN + tn) * MMA_DIM + k_lane;
                if (i_kv < n_pool) {
                    dst_row[i_kv] = score[tn][tm].x[l] + qsa_mask_val(m_row, range_mask, i_kv);
                }
            }
        }
    }
}

template <ggml_type TYPE_K>
void launch_typed(
        cudaStream_t stream,
        const float * q_d, const char * k_d, const int32_t * cells_d, const float * w_d, const char * m_d, float * dst_d,
        const int n_head, const int n_batch, const int n_pool, const int n_cells, const int n_stream, const int nem3,
        const bool range_mask,
        const size_t nb1,  const size_t nb3,
        const size_t nbq1, const size_t nbq2, const size_t nbq3,
        const size_t nbk1,
        const size_t nbw1, const size_t nbw3,
        const size_t nbm1, const size_t nbm3) {
    if (n_batch < 8) {
        constexpr int WARPS = 8;
        constexpr int KV_W  = 4;
        constexpr int KV_B  = WARPS * KV_W;
        const dim3 block(32, WARPS);
        const dim3 grid((n_pool + KV_B - 1) / KV_B, 1, n_stream);
        ggml_cuda_kernel_launch(qwen4_qsa_indexer_vec<WARPS, KV_W, TYPE_K>,
            ggml_cuda_kernel_launch_params(grid, block, 0, stream),
            q_d, k_d, cells_d, w_d, m_d, dst_d,
            n_head, n_batch, n_pool, n_cells, nem3, range_mask,
            nb1, nb3, nbq1, nbq2, nbq3, nbk1, nbw1, nbw3, nbm1, nbm3);
    } else if (n_batch < 48) {
        constexpr int BM = 32, BN = 64, WM = 2, WN = 2;
        const dim3 block(32, WM * WN);
        const dim3 grid((n_pool + BN - 1) / BN, (n_batch + BM - 1) / BM, n_stream);
        ggml_cuda_kernel_launch(qwen4_qsa_indexer_wmma<BM, BN, WM, WN, TYPE_K>,
            ggml_cuda_kernel_launch_params(grid, block, 0, stream),
            q_d, k_d, cells_d, w_d, m_d, dst_d,
            n_head, n_batch, n_pool, n_cells, nem3, range_mask,
            nb1, nb3, nbq1, nbq2, nbq3, nbk1, nbw1, nbw3, nbm1, nbm3);
    } else {
        constexpr int BM = 64, BN = 128, WM = 2, WN = 4;
        const dim3 block(32, WM * WN);
        const dim3 grid((n_pool + BN - 1) / BN, (n_batch + BM - 1) / BM, n_stream);
        ggml_cuda_kernel_launch(qwen4_qsa_indexer_wmma<BM, BN, WM, WN, TYPE_K>,
            ggml_cuda_kernel_launch_params(grid, block, 0, stream),
            q_d, k_d, cells_d, w_d, m_d, dst_d,
            n_head, n_batch, n_pool, n_cells, nem3, range_mask,
            nb1, nb3, nbq1, nbq2, nbq3, nbk1, nbw1, nbw3, nbm1, nbm3);
    }
}

} // namespace

bool qwen4_qsa_indexer_supported(int device, const ggml_tensor * dst) {
    if (!ggml_qwen4_is_qsa_indexer(dst)) {
        return false;
    }
    const auto & info = ggml_cuda_info().devices[device];
    if (info.warp_size != 32 || info.cc != GGML_CUDA_CC_OFFSET_AMD + 0x1103) {
        return false;
    }

    const ggml_tensor * q          = dst->src[0];
    const ggml_tensor * k_table    = dst->src[1];
    const ggml_tensor * pool_cells = dst->src[2];
    const ggml_tensor * weights    = dst->src[3];
    const ggml_tensor * pool_mask  = dst->src[4];

    if (!q || !k_table || !pool_cells || !weights || !pool_mask) {
        return false;
    }
    const bool use_wmma = q->ne[2] >= 8;
    if (use_wmma ? !ggml_kperf_on(GGML_KPERF_QWEN4_QSA_INDEXER_WMMA) : !ggml_kperf_on(GGML_KPERF_QWEN4_QSA_INDEXER)) {
        return false;
    }
    const bool range_mask = pool_mask->type == GGML_TYPE_I32;
    if (dst->type != GGML_TYPE_F32 || q->type != GGML_TYPE_F32 ||
            pool_cells->type != GGML_TYPE_I32 || weights->type != GGML_TYPE_F32 ||
            (pool_mask->type != GGML_TYPE_F16 && !range_mask)) {
        return false;
    }
    if (range_mask && (pool_mask->ne[0] != 2 || (pool_mask->nb[1] % 8) != 0 || (pool_mask->nb[3] % 8) != 0)) {
        return false;
    }
    if (k_table->type != GGML_TYPE_Q8_0 && k_table->type != GGML_TYPE_F16 &&
            k_table->type != GGML_TYPE_BF16 && k_table->type != GGML_TYPE_F32) {
        return false;
    }
    if (q->ne[0] != QSA_IDX_EMBD || k_table->ne[0] != QSA_IDX_EMBD) {
        return false;
    }
    if (dst->nb[0] != sizeof(float) || q->nb[0] != sizeof(float) ||
            weights->nb[0] != sizeof(float) || pool_mask->nb[0] != (range_mask ? sizeof(int32_t) : sizeof(half))) {
        return false;
    }
    if (q->nb[1] % 16 != 0 || q->nb[2] % 16 != 0 || q->nb[3] % 16 != 0) {
        return false;
    }
    const size_t k_align = (k_table->type == GGML_TYPE_Q8_0) ? 2 : 16;
    if (k_table->nb[0] != ggml_type_size(k_table->type) ||
            k_table->nb[1] < ggml_row_size(k_table->type, QSA_IDX_EMBD) ||
            (k_table->nb[1] % k_align) != 0) {
        return false;
    }
    if (!ggml_is_contiguous(pool_cells)) {
        return false;
    }
    return true;
}

void qwen4_qsa_indexer_launch(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * q          = dst->src[0];
    const ggml_tensor * k_table    = dst->src[1];
    const ggml_tensor * pool_cells = dst->src[2];
    const ggml_tensor * weights    = dst->src[3];
    const ggml_tensor * pool_mask  = dst->src[4];

    const int n_head   = int(q->ne[1]);
    const int n_batch  = int(q->ne[2]);
    const int n_stream = int(q->ne[3]);
    const int n_pool   = int(pool_cells->ne[0]);
    const int n_cells  = int(k_table->ne[1]);
    const int nem3     = int(pool_mask->ne[3]);

    const float   * q_d     = reinterpret_cast<const float *>(q->data);
    const char    * k_d     = reinterpret_cast<const char *>(k_table->data);
    const int32_t * cells_d = reinterpret_cast<const int32_t *>(pool_cells->data);
    const float   * w_d     = reinterpret_cast<const float *>(weights->data);
    const char    * m_d     = reinterpret_cast<const char *>(pool_mask->data);
    float         * dst_d   = reinterpret_cast<float *>(dst->data);
    const bool      range_mask = pool_mask->type == GGML_TYPE_I32;

    const size_t k_align = (k_table->type == GGML_TYPE_Q8_0) ? 2 : 16;
    GGML_ASSERT((reinterpret_cast<uintptr_t>(q_d) % 16) == 0);
    GGML_ASSERT((reinterpret_cast<uintptr_t>(k_d) % k_align) == 0);
    GGML_ASSERT(!range_mask || (reinterpret_cast<uintptr_t>(m_d) % 8) == 0);

    if (n_batch < 8 ? ggml_kperf_trace(GGML_KPERF_QWEN4_QSA_INDEXER) : ggml_kperf_trace(GGML_KPERF_QWEN4_QSA_INDEXER_WMMA)) {
        GGML_LOG_INFO("QWEN4_QSA_INDEXER_HIT %s T=%d H=%d pool=%d s=%d K %s mode=%s range=%d\n",
            dst->name, n_batch, n_head, n_pool, n_stream, ggml_type_name(k_table->type),
            n_batch < 8 ? "vec" : (n_batch < 48 ? "wmma32x64" : "wmma64x128"), int(range_mask));
    }

    cudaStream_t stream = ctx.stream();
    switch (k_table->type) {
        case GGML_TYPE_Q8_0:
            launch_typed<GGML_TYPE_Q8_0>(stream, q_d, k_d, cells_d, w_d, m_d, dst_d,
                n_head, n_batch, n_pool, n_cells, n_stream, nem3, range_mask,
                dst->nb[1], dst->nb[3], q->nb[1], q->nb[2], q->nb[3],
                k_table->nb[1], weights->nb[1], weights->nb[3], pool_mask->nb[1], pool_mask->nb[3]);
            break;
        case GGML_TYPE_F16:
            launch_typed<GGML_TYPE_F16>(stream, q_d, k_d, cells_d, w_d, m_d, dst_d,
                n_head, n_batch, n_pool, n_cells, n_stream, nem3, range_mask,
                dst->nb[1], dst->nb[3], q->nb[1], q->nb[2], q->nb[3],
                k_table->nb[1], weights->nb[1], weights->nb[3], pool_mask->nb[1], pool_mask->nb[3]);
            break;
        case GGML_TYPE_BF16:
            launch_typed<GGML_TYPE_BF16>(stream, q_d, k_d, cells_d, w_d, m_d, dst_d,
                n_head, n_batch, n_pool, n_cells, n_stream, nem3, range_mask,
                dst->nb[1], dst->nb[3], q->nb[1], q->nb[2], q->nb[3],
                k_table->nb[1], weights->nb[1], weights->nb[3], pool_mask->nb[1], pool_mask->nb[3]);
            break;
        case GGML_TYPE_F32:
            launch_typed<GGML_TYPE_F32>(stream, q_d, k_d, cells_d, w_d, m_d, dst_d,
                n_head, n_batch, n_pool, n_cells, n_stream, nem3, range_mask,
                dst->nb[1], dst->nb[3], q->nb[1], q->nb[2], q->nb[3],
                k_table->nb[1], weights->nb[1], weights->nb[3], pool_mask->nb[1], pool_mask->nb[3]);
            break;
        default:
            GGML_ABORT("unsupported k_table type in qwen4_qsa_indexer_launch");
    }
    CUDA_CHECK(cudaGetLastError());
}

bool qwen4_qsa_indexer_kcmp_supported(int device, const ggml_tensor * dst) {
    // the identity check also checks the layout (Q8_0 k_table, T < 8, one stream, table shapes)
    if (!ggml_qwen4_is_qsa_indexer_kcmp(dst) || !ggml_kperf_on(GGML_KPERF_QWEN4_QSA_KCOMPACT)) {
        return false;
    }
    const auto & info = ggml_cuda_info().devices[device];
    if (info.warp_size != 32 || info.cc != GGML_CUDA_CC_OFFSET_AMD + 0x1103) {
        return false;
    }
    const ggml_tensor * q          = dst->src[0];
    const ggml_tensor * k_table    = dst->src[1];
    const ggml_tensor * pool_cells = dst->src[2];
    const ggml_tensor * pool_mask  = dst->src[4];
    const ggml_tensor * cmp_qs     = dst->src[5];
    const ggml_tensor * cmp_d      = dst->src[6];
    // the launch keeps n_pool and n_cells in int
    if (pool_cells->ne[0] > INT32_MAX || k_table->ne[1] > INT32_MAX) {
        return false;
    }
    if (dst->type != GGML_TYPE_F32 || dst->nb[0] != sizeof(float) || q->ne[0] != QSA_IDX_EMBD || k_table->ne[0] != QSA_IDX_EMBD) {
        return false;
    }
    if (pool_mask->type == GGML_TYPE_I32 && (pool_mask->nb[1] % 8) != 0) {
        return false;
    }
    // the tables are persistent, so their data is known here (16 B and 8 B group loads); the other pointers are checked at launch
    if ((reinterpret_cast<uintptr_t>(cmp_qs->data) % 16) != 0 || (reinterpret_cast<uintptr_t>(cmp_d->data) % 8) != 0) {
        return false;
    }
    return (k_table->nb[1] % 2) == 0;
}

void qwen4_qsa_indexer_kcmp_launch(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * q          = dst->src[0];
    const ggml_tensor * k_table    = dst->src[1];
    const ggml_tensor * pool_cells = dst->src[2];
    const ggml_tensor * weights    = dst->src[3];
    const ggml_tensor * pool_mask  = dst->src[4];
    ggml_tensor       * cmp_qs     = dst->src[5];
    ggml_tensor       * cmp_d      = dst->src[6];
    const ggml_tensor * pool_slot  = dst->src[7];

    const int  n_head     = int(q->ne[1]);
    const int  n_batch    = int(q->ne[2]);
    const int  n_pool     = int(pool_cells->ne[0]);
    const int  n_cells    = int(k_table->ne[1]);
    const bool range_mask = pool_mask->type == GGML_TYPE_I32;

    GGML_ASSERT(q->ne[3] == 1 && n_batch < ggml_qwen4_qsa_vec_max_t);
    GGML_ASSERT((reinterpret_cast<uintptr_t>(q->data) % 16) == 0);
    GGML_ASSERT((reinterpret_cast<uintptr_t>(k_table->data) % 2) == 0);
    GGML_ASSERT((reinterpret_cast<uintptr_t>(cmp_qs->data) % 16) == 0);
    GGML_ASSERT((reinterpret_cast<uintptr_t>(cmp_d->data) % 8) == 0);
    GGML_ASSERT(!range_mask || (reinterpret_cast<uintptr_t>(pool_mask->data) % 8) == 0);

    // one warp per chunk of 4 pools, at most the blocks that are resident at once; the warps loop over the other chunks
    // (780M scan, n_pool 6400 .. 126976: within 2% of the best grid of 2 .. 32 blocks per CU)
    constexpr int WARPS = 8;
    int max_blocks_per_sm = 1;
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&max_blocks_per_sm, qwen4_qsa_indexer_kcmp<WARPS>, WARPS * WARP_SIZE, 0));
    const int64_t n_chunk  = (int64_t(n_pool) + 3) / 4;
    const int64_t n_blocks = std::min<int64_t>((n_chunk + WARPS - 1) / WARPS,
                                               int64_t(std::max(max_blocks_per_sm, 1)) * ggml_cuda_info().devices[ctx.device].nsm);

    if (ggml_kperf_trace(GGML_KPERF_QWEN4_QSA_KCOMPACT)) {
        GGML_LOG_INFO("QWEN4_QSA_KCMP_HIT %s T=%d H=%d pool=%d slots=%lld range=%d blocks=%lld (%d per SM)\n",
            dst->name, n_batch, n_head, n_pool, (long long) cmp_qs->ne[1], int(range_mask), (long long) n_blocks, max_blocks_per_sm);
    }

    const dim3 block(WARP_SIZE, WARPS);
    const dim3 grid(unsigned(n_blocks), 1, 1);
    ggml_cuda_kernel_launch(qwen4_qsa_indexer_kcmp<WARPS>,
        ggml_cuda_kernel_launch_params(grid, block, 0, ctx.stream()),
        reinterpret_cast<const float *>(q->data), reinterpret_cast<const char *>(k_table->data),
        reinterpret_cast<const int32_t *>(pool_cells->data), reinterpret_cast<const int32_t *>(pool_slot->data),
        reinterpret_cast<int32_t *>(cmp_qs->data), reinterpret_cast<half *>(cmp_d->data),
        reinterpret_cast<const float *>(weights->data), reinterpret_cast<const char *>(pool_mask->data),
        reinterpret_cast<float *>(dst->data),
        n_head, n_batch, n_pool, n_cells, range_mask,
        dst->nb[1], q->nb[1], q->nb[2], k_table->nb[1], weights->nb[1], pool_mask->nb[1]);
    CUDA_CHECK(cudaGetLastError());
}

// ============================================================================
// Certified Coarse-to-Exact WMMA Indexer v2 fused with Top-K (qwen4.qsa_indexer_topk)
// ============================================================================
// 4-stage pipeline (0 host syncs, HIP-graph capturable, 0-ULP bit-exact live top-k set vs stock
// gather_pooled + lightning_indexer_kernel_tile + top_k_radix_cuda on n_head == 4, T >= 8, k <= 512):
//   1) qwen4_qsa_pack_q_f16_bound: packs F32 Q once into subnormal-flushed contiguous Q_packed_f16
//      (1.00 MiB at T=1024, 100% L2-resident on gfx1103) + W_packed + per-token Cauchy-Schwarz
//      error bounds (A_t, B_t) + per-token NaN/Inf/FP16-range overflow flags.
//   2) qwen4_qsa_indexer_wmma_cert_v2 (Persistent-K): each block owns BN pooled keys, reads K_table
//      EXACTLY ONCE (fused with per-pool k_norm (N_k, E_k) & global max k_max_norms + overflow flag),
//      then loops over token tiles t0 reading L2-hot Q_packed_f16 via int4 loads (skipping tiles
//      strictly outside [min_p0, max_p1) under compact range_mask), writing coarse scores s_coarse
//      (half or float, padded row stride s_stride = GGML_PAD(n_pool, 8)).
//   3) qwen4_qsa_stream_topk_refine (1 block/row, 256 threads, <= 28.8 KiB LDS -> 2 blocks/CU):
//      1-pass reverse streaming dynamic-threshold Top-K + certified boundary capture (newest pools
//      first via aligned int4/float4 loads). Strictly monotonic cut_out discards >98% of pools in
//      one comparison (strict '<', never dropping ties); maintains exact S_in in LDS sh_merge[1024]
//      and captures evicted/near-boundary pools in sh_cand_out[2048] (overflow cleanly triggers one
//      exact rescan of s_coarse with final m_in). Stages Q once into LDS for exact sequential FMA
//      refinement (matching lightning_indexer_kernel_tile 0-ULP) and descending bitonic sort with
//      ascending pool-index tie-breaking.
//   4) qwen4_qsa_exact_fallback_row: 0-extra-VRAM conditional exact F32 streaming top-k per row for
//      any global K overflow, per-token Q/score overflow, or |B| > 2048 fallback row.

namespace {

static __device__ __forceinline__ uint16_t qsa_half_to_ordered(half h) {
    const uint16_t bits = __half_as_ushort(h);
    const uint16_t mask = (bits & 0x8000u) ? 0xFFFFu : 0x8000u;
    return uint16_t(bits ^ mask);
}

static __device__ __forceinline__ half qsa_ordered_to_half(uint16_t ord) {
    const uint16_t mask = (ord & 0x8000u) ? 0x8000u : 0xFFFFu;
    return __ushort_as_half(uint16_t(ord ^ mask));
}

// |s_exact - s_h| <= (1e-6*|s_f32| + delta) + (2^-11*|s_h| + 2^-14) <= 5.02e-4*|s_h| + delta + 6.3e-5.
static __device__ __forceinline__ float qsa_cert_eps_f16(float s, float delta) {
    return fmaf(5.02e-4f, fabsf(s), delta + 6.3e-5f);
}

// Conservative coarse-score cutoff strictly below any excluded pool that could reach m_in_final:
// proven: s < qsa_cut_out_f16(s_tau_cur, d_max)  ==>  s + qsa_cert_eps_f16(s, d_max) < m_in_final.
static __device__ __forceinline__ float qsa_cut_out_f16(float s_tau_cur, float d_max) {
    const float tau_lo = s_tau_cur - qsa_cert_eps_f16(s_tau_cur, d_max) - fmaf(1e-5f, fabsf(s_tau_cur), 1e-11f);
    const float r      = tau_lo - d_max - 6.4e-5f;
    return (r >= 0.0f) ? (r * 0.9994f) : (r * 1.0006f);
}

static __device__ __forceinline__ void qsa_decode_coarse_f16(half v, float & sf, uint32_t & ord, bool & is_ninf) {
    const uint16_t bits = __half_as_ushort(v);
    is_ninf = (bits == 0xFC00u);
    sf      = __half2float(v);
    ord     = uint32_t(qsa_half_to_ordered(v));
}

static __device__ __forceinline__ float qsa_unpack_coarse_f16(uint64_t kv) {
    return __half2float(qsa_ordered_to_half(uint16_t(kv >> 32)));
}

// Exact 1-head sequential 128-element FMA dot product (matching lightning_indexer_kernel_tile 0-ULP)
// using fast 32-bit unaligned Q8_0 loads (4 blk->d + 32 int32 instead of 32 blk->d + 128 sbyte loads).
template <ggml_type TYPE_K>
static __device__ __forceinline__ float qsa_head_dot_tile_exact_lds(
        const float   * __restrict__ sh_q_h, // [128] contiguous F32 in LDS for one head
        const char    * __restrict__ K_table,
        const int32_t                cell,
        const int                    n_cells,
        const size_t                 nbk1) {
    if (cell < 0 || cell >= n_cells) {
        return 0.0f;
    }
    const char * row = K_table + int64_t(cell) * nbk1;
    float qk = 0.0f;
    if constexpr (TYPE_K == GGML_TYPE_Q8_0) {
        const block_q8_0 * blks = reinterpret_cast<const block_q8_0 *>(row);
#pragma unroll 1
        for (int b = 0; b < 4; ++b) {
            const float d = __half2float(blks[b].d);
            const char * qs_b = reinterpret_cast<const char *>(blks[b].qs);
#pragma unroll
            for (int c = 0; c < 8; ++c) {
                uint32_t q4;
                __builtin_memcpy(&q4, qs_b + c * 4, sizeof(q4));
                const int8_t q0 = int8_t(q4);
                const int8_t q1 = int8_t(q4 >> 8);
                const int8_t q2 = int8_t(q4 >> 16);
                const int8_t q3 = int8_t(q4 >> 24);
                const float2 k0 = __half22float2(make_half2(d * q0, d * q1));
                const float2 k1 = __half22float2(make_half2(d * q2, d * q3));
                const float4 qv = reinterpret_cast<const float4 *>(sh_q_h)[b * 8 + c];
                qk = fmaf(k0.x, qv.x, qk);
                qk = fmaf(k0.y, qv.y, qk);
                qk = fmaf(k1.x, qv.z, qk);
                qk = fmaf(k1.y, qv.w, qk);
            }
        }
    } else {
#pragma unroll 1
        for (int c4 = 0; c4 < 32; ++c4) {
            half2 lo, hi;
            qsa_load_k_tile_h2<TYPE_K>(K_table, cell, n_cells, nbk1, c4, lo, hi);
            const float2 k0 = __half22float2(lo);
            const float2 k1 = __half22float2(hi);
            const float4 qv = reinterpret_cast<const float4 *>(sh_q_h)[c4];
            qk = fmaf(k0.x, qv.x, qk);
            qk = fmaf(k0.y, qv.y, qk);
            qk = fmaf(k1.x, qv.z, qk);
            qk = fmaf(k1.y, qv.w, qk);
        }
    }
    return qk;
}

// Exact sequential 128-element FMA score reading Q/W from LDS (0-ULP identical to qsa_score_tile_exact
// and upstream lightning_indexer_kernel_tile on n_head == 4).
template <ggml_type TYPE_K>
static __device__ __forceinline__ float qsa_score_tile_exact_lds(
        const float   * __restrict__ sh_q,
        const char    * __restrict__ K_table,
        const int32_t                cell,
        const float   * __restrict__ sh_w,
        const float                  m_val,
        const int                    n_cells,
        const size_t                 nbk1) {
    float score = 0.0f;
#pragma unroll
    for (int dh = 0; dh < 4; ++dh) {
        const float qk = qsa_head_dot_tile_exact_lds<TYPE_K>(sh_q + dh * QSA_IDX_EMBD, K_table, cell, n_cells, nbk1);
        score += fmaxf(qk, 0.0f) * sh_w[dh];
    }
    return score + m_val;
}

// Parallel bitonic sort on power-of-2 sort_n (<= 2048) across 256 threads (8 wave32 warps).
// Bit-shift index arithmetic avoids software integer division; for s <= 5 (stride <= 32), each wave's
// idx range [warp*32..warp*32+31] maps to a strictly disjoint 64-element segment [warp*64..warp*64+63],
// so wave32 lockstep needs no cross-warp __syncthreads().
static __device__ __forceinline__ void qsa_bitonic_sort(
        uint64_t * arr, const int sort_n, const int tid, const bool descending) {
    for (int k = 1; (1 << k) <= sort_n; ++k) {
        const int size = 1 << k;
        for (int s = k - 1; s >= 0; --s) {
            const int stride = 1 << s;
            const int mask   = stride - 1;
            for (int idx = tid; idx < (sort_n >> 1); idx += 256) {
                const int      i0   = ((idx & ~mask) << 1) | (idx & mask);
                const int      i1   = i0 | stride;
                const bool     desc = descending ? ((i0 & size) == 0) : ((i0 & size) != 0);
                const uint64_t a    = arr[i0];
                const uint64_t b    = arr[i1];
                if (desc ? (a < b) : (a > b)) {
                    arr[i0] = b;
                    arr[i1] = a;
                }
            }
            __syncthreads();
        }
    }
}

// Fast 1024-element descending merge when arr[0..511] is ALREADY sorted descending and arr[512..1023]
// is unsorted: sort only arr[512..1023] ascending (1 op/thread), forming a 1024-elem bitonic sequence,
// then run a single 10-step descending bitonic merge pass (cuts merge work ~2x vs full 1024 sort).
static __device__ __forceinline__ void qsa_bitonic_merge_1024_desc(uint64_t * arr, const int tid) {
    qsa_bitonic_sort(arr + QSA_CERT_K_CAP, QSA_CERT_K_CAP, tid, /*descending=*/ false);
    for (int s = 9; s >= 0; --s) {
        const int stride = 1 << s;
        const int mask   = stride - 1;
#pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int      idx = tid + pass * 256;
            const int      i0  = ((idx & ~mask) << 1) | (idx & mask);
            const int      i1  = i0 | stride;
            const uint64_t a   = arr[i0];
            const uint64_t b   = arr[i1];
            if (a < b) {
                arr[i0] = b;
                arr[i1] = a;
            }
        }
        __syncthreads();
    }
}

// Stage 1: Pack Q once into L2-resident subnormal-flushed Q_packed_f16 [n_rows, 4, 128] + W_packed [n_rows, 4]
// and compute exact per-token Cauchy-Schwarz error-bound constants (A_t, B_t) and overflow flags.
__launch_bounds__(128, 4)
static __global__ void qwen4_qsa_pack_q_f16_bound(
        const float * __restrict__ Q,
        const float * __restrict__ W,
        half        * __restrict__ Q_packed,
        float       * __restrict__ W_packed,
        float2      * __restrict__ tok_bound,
        int32_t     * __restrict__ fallback_tok,
        const int n_batch,
        const size_t nbq1, const size_t nbq2, const size_t nbq3,
        const size_t nbw1, const size_t nbw3) {
    const int row      = blockIdx.x;
    const int i_stream = row / n_batch;
    const int i_batch  = row - i_stream * n_batch;
    const int h        = threadIdx.y; // 0..3
    const int c4       = threadIdx.x; // 0..31

    const float4 qv = *reinterpret_cast<const float4 *>(
        reinterpret_cast<const char *>(Q) + i_stream * nbq3 + i_batch * nbq2 + h * nbq1 + c4 * sizeof(float4));
    const float w_val = reinterpret_cast<const float *>(
        reinterpret_cast<const char *>(W) + i_stream * nbw3 + i_batch * nbw1)[h];
    const float aw = fabsf(w_val);

    bool bad = !(aw <= 1e10f);
    half  h0, h1, h2s, h3;
    float r0, r1, r2, r3;
    qsa_f32_to_f16_ftz(qv.x, h0,  r0, bad);
    qsa_f32_to_f16_ftz(qv.y, h1,  r1, bad);
    qsa_f32_to_f16_ftz(qv.z, h2s, r2, bad);
    qsa_f32_to_f16_ftz(qv.w, h3,  r3, bad);

    __align__(8) half2 h2[2];
    h2[0] = make_half2(h0,  h1);
    h2[1] = make_half2(h2s, h3);
    ggml_cuda_memcpy_1<8>(Q_packed + (size_t(row) * 4 + h) * QSA_IDX_EMBD + c4 * 4, h2);

    const float fh0 = __half2float(h0);
    const float fh1 = __half2float(h1);
    const float fh2 = __half2float(h2s);
    const float fh3 = __half2float(h3);

    float q_sq  = fmaf(qv.x, qv.x, fmaf(qv.y, qv.y, fmaf(qv.z, qv.z, qv.w * qv.w)));
    float qh_sq = fmaf(fh0,  fh0,  fmaf(fh1,  fh1,  fmaf(fh2,  fh2,  fh3  * fh3)));
    float eq_sq = fmaf(r0,   r0,   fmaf(r1,   r1,   fmaf(r2,   r2,   r3   * r3)));
    int   bad_i = bad ? 1 : 0;

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        q_sq  += __shfl_xor(q_sq,  off, 32);
        qh_sq += __shfl_xor(qh_sq, off, 32);
        eq_sq += __shfl_xor(eq_sq, off, 32);
        bad_i |= __shfl_xor(bad_i, off, 32);
    }

    __shared__ float sh_A[4];
    __shared__ float sh_B[4];
    __shared__ int   sh_bad[4];

    if (c4 == 0) {
        W_packed[size_t(row) * 4 + h] = w_val;
        sh_bad[h] = bad_i;
        if (bad_i) {
            sh_A[h] = 0.0f;
            sh_B[h] = 0.0f;
        } else {
            constexpr float C_F32 = 1.6e-5f;
            const float qn  = sqrtf(q_sq);
            const float qhn = sqrtf(qh_sq);
            const float eqn = sqrtf(eq_sq);
            sh_A[h] = aw * fmaf(C_F32, qn + qhn, eqn);
            sh_B[h] = aw * ((1.0f + C_F32) * qhn);
        }
    }
    __syncthreads();

    if (h == 0 && c4 == 0) {
        const int any_bad = sh_bad[0] | sh_bad[1] | sh_bad[2] | sh_bad[3];
        tok_bound[row] = make_float2(sh_A[0] + sh_A[1] + sh_A[2] + sh_A[3],
                                     sh_B[0] + sh_B[1] + sh_B[2] + sh_B[3]);
        if (any_bad) {
            fallback_tok[row] = 1;
        }
    }
}

// Stage 2: Persistent-K certified FP16 WMMA scorer.
// Reads each pooled key from K_table ONCE (fused with k_norm/k_max_norms), then loops across all
// token tiles reading L2-resident Q_packed_f16 via 128-bit int4 loads, staging half scores through
// q_shared for full 128-bit coalesced int4 writes to s_coarse.
template <int BM, int BN, int WARPS_M, int WARPS_N, ggml_type TYPE_K>
__launch_bounds__(WARPS_M * WARPS_N * WARP_SIZE, 1)
static __global__ void qwen4_qsa_indexer_wmma_cert_v2(
        const half    * __restrict__ Q_packed,
        const float   * __restrict__ W_packed,
        const char    * __restrict__ K_table,
        const int32_t * __restrict__ pool_cells,
        const char    * __restrict__ M,
        half          * __restrict__ s_coarse,
        float2        * __restrict__ k_norm,
        uint32_t      * __restrict__ k_max_norms,
        int32_t       * __restrict__ global_k_overflow,
        int32_t       * __restrict__ fallback_tok,
        const int n_batch,
        const int n_pool,
        const int s_stride,
        const int n_cells,
        const int nem3,
        const bool range_mask,
        const size_t nbk1,
        const size_t nbm1, const size_t nbm3) {
    constexpr int MMA_DIM           = 16;
    constexpr int WARPS_PER_BLOCK   = WARPS_M * WARPS_N;
    constexpr int THREADS_PER_BLOCK = WARPS_PER_BLOCK * WARP_SIZE;
    constexpr int TM                = BM / (WARPS_M * MMA_DIM);
    constexpr int TN                = BN / (WARPS_N * MMA_DIM);
    constexpr int N_EMBD_PADDED     = QSA_IDX_EMBD + 8;
    constexpr int N_EMBD_TILES      = QSA_IDX_EMBD / MMA_DIM;

    static_assert(BM % (WARPS_M * MMA_DIM) == 0, "BM must divide WARPS_M * 16");
    static_assert(BN % (WARPS_N * MMA_DIM) == 0, "BN must divide WARPS_N * 16");
    static_assert(THREADS_PER_BLOCK == 2 * BN,   "2 threads per key for single-pass K_table + norm");

    using tile_qk = ggml_cuda_mma::tile<MMA_DIM, MMA_DIM, float, ggml_cuda_mma::DATA_LAYOUT_J_MAJOR>;
    constexpr ggml_cuda_mma::data_layout input_layout = ggml_cuda_mma::get_input_data_layout();
    using tile_ab = ggml_cuda_mma::tile<MMA_DIM, MMA_DIM / 2, half2, input_layout>;

    const int start_kv = blockIdx.x * BN;
    const int i_stream = blockIdx.z;
    const int i_warp   = threadIdx.y;
    const int i_lane   = threadIdx.x;
    const int tid      = i_warp * WARP_SIZE + i_lane;
    const int warp_m   = i_warp / WARPS_N;
    const int warp_n   = i_warp % WARPS_N;

    __shared__ int32_t cell_shared[BN];
    __shared__ half    k_shared[BN][N_EMBD_PADDED];
    __shared__ half    q_shared[BM][N_EMBD_PADDED];
    __shared__ float   w_shared[BM][4];
    __shared__ int2    pr_shared[BM];
    __shared__ int     sh_tile_active;

    // Phase 1: Single-pass K_table load -> k_shared + k_norm + k_max_norms (2 threads per key).
    if (tid < BN) {
        const int i_kv = start_kv + tid;
        cell_shared[tid] = (i_kv < n_pool) ? pool_cells[i_kv] : -1;
    }
    __syncthreads();

    {
        const int     r      = tid >> 1; // 0..BN-1
        const int     half_k = tid & 1;  // 0: c4=0..15, 1: c4=16..31
        const int     i_kv   = start_kv + r;
        const int32_t cell   = (i_kv < n_pool) ? cell_shared[r] : -1;
        float n_sq = 0.0f;
        float e_sq = 0.0f;
        bool  local_bad = false;

#pragma unroll 1
        for (int c4 = half_k * 16; c4 < half_k * 16 + 16; ++c4) {
            half2 lo, hi;
            qsa_load_k_tile_h2<TYPE_K>(K_table, cell, n_cells, nbk1, c4, lo, hi);
            const float2 fl = __half22float2(lo);
            const float2 fh = __half22float2(hi);
            half  h0, h1, h2s, h3;
            float r0, r1, r2, r3;
            qsa_f32_to_f16_ftz(fl.x, h0,  r0, local_bad);
            qsa_f32_to_f16_ftz(fl.y, h1,  r1, local_bad);
            qsa_f32_to_f16_ftz(fh.x, h2s, r2, local_bad);
            qsa_f32_to_f16_ftz(fh.y, h3,  r3, local_bad);
            __align__(8) half2 h2[2];
            h2[0] = make_half2(h0,  h1);
            h2[1] = make_half2(h2s, h3);
            ggml_cuda_memcpy_1<8>(&k_shared[r][c4 * 4], h2);

            if (i_stream == 0 && cell >= 0 && cell < n_cells) {
                n_sq = fmaf(fl.x, fl.x, fmaf(fl.y, fl.y, fmaf(fh.x, fh.x, fmaf(fh.y, fh.y, n_sq))));
                e_sq = fmaf(r0,   r0,   fmaf(r1,   r1,   fmaf(r2,   r2,   fmaf(r3,   r3,   e_sq))));
            }
        }

        if (i_stream == 0) {
            n_sq += __shfl_xor(n_sq, 1, 32);
            e_sq += __shfl_xor(e_sq, 1, 32);
            float local_max_n = 0.0f;
            float local_max_e = 0.0f;
            if (half_k == 0 && i_kv < n_pool) {
                const float nk = sqrtf(n_sq);
                const float ek = sqrtf(e_sq);
                k_norm[i_kv] = make_float2(nk, ek);
                local_max_n  = nk;
                local_max_e  = ek;
            }
            if (local_bad) {
                *global_k_overflow = 1;
            }
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                local_max_n = fmaxf(local_max_n, __shfl_xor(local_max_n, off, 32));
                local_max_e = fmaxf(local_max_e, __shfl_xor(local_max_e, off, 32));
            }
            if (i_lane == 0) {
                if (local_max_n > 0.0f) {
                    atomicMax(&k_max_norms[0], __float_as_uint(local_max_n));
                }
                if (local_max_e > 0.0f) {
                    atomicMax(&k_max_norms[1], __float_as_uint(local_max_e));
                }
            }
        }
    }
    __syncthreads();

    const char * m_stream = M + (i_stream % nem3) * nbm3;

    // Phase 2: Loop over BM-sized token tiles reusing LDS-resident k_shared and L2-resident Q_packed.
    constexpr int N_Q_VEC8 = BM * (QSA_IDX_EMBD / 8); // 8 halves per int4 load
    for (int start_batch = 0; start_batch < n_batch; start_batch += BM) {
        if (range_mask) {
            if (tid == 0) {
                sh_tile_active = 0;
            }
            __syncthreads();
            if (tid < BM) {
                const int i_batch = start_batch + tid;
                if (i_batch < n_batch) {
                    const int2 pr = *reinterpret_cast<const int2 *>(m_stream + i_batch * nbm1);
                    pr_shared[tid] = pr;
                    const int64_t p0 = pr.x;
                    const int64_t p1 = int64_t(pr.x) + (pr.y > 0 ? int64_t(pr.y) : 0);
                    if (p1 > start_kv && p0 < start_kv + BN) {
                        sh_tile_active = 1;
                    }
                } else {
                    pr_shared[tid] = make_int2(0, 0);
                }
            }
            __syncthreads();
            const int tile_active = sh_tile_active;
            __syncthreads();
            if (tile_active == 0) {
                continue;
            }
        }

        // Load BM x 4 weights from L2-hot W_packed.
        for (int i = tid; i < BM * 4; i += THREADS_PER_BLOCK) {
            const int r = i >> 2;
            const int h = i & 3;
            const int i_batch = start_batch + r;
            w_shared[r][h] = (i_batch < n_batch)
                ? W_packed[size_t(i_stream * n_batch + i_batch) * 4 + h]
                : 0.0f;
        }

        tile_qk score[TN][TM]; // zero-initialized

        for (int h = 0; h < 4; ++h) {
            if (h > 0) {
                __syncthreads();
            }
#pragma unroll
            for (int i = tid; i < N_Q_VEC8; i += THREADS_PER_BLOCK) {
                const int r  = i >> 4; // 0..BM-1 (16 int4s per 128 halves)
                const int c8 = i & 15; // 0..15
                const int i_batch = start_batch + r;
                int4 q8;
                if (i_batch < n_batch) {
                    const int row = i_stream * n_batch + i_batch;
                    q8 = reinterpret_cast<const int4 *>(Q_packed + (size_t(row) * 4 + h) * QSA_IDX_EMBD)[c8];
                } else {
                    q8 = make_int4(0, 0, 0, 0);
                }
                *reinterpret_cast<int4 *>(&q_shared[r][c8 * 8]) = q8;
            }
            __syncthreads();

            tile_qk qk[TN][TM]; // zero-initialized
#pragma unroll
            for (int et = 0; et < N_EMBD_TILES; ++et) {
                tile_ab Aq[TM];
                tile_ab Bk[TN];
#pragma unroll
                for (int tm = 0; tm < TM; ++tm) {
                    const int t_row = (warp_m * TM + tm) * MMA_DIM;
                    ggml_cuda_mma::load_generic(Aq[tm], reinterpret_cast<const half2 *>(&q_shared[t_row][et * MMA_DIM]), N_EMBD_PADDED / 2);
                }
#pragma unroll
                for (int tn = 0; tn < TN; ++tn) {
                    const int k_row = (warp_n * TN + tn) * MMA_DIM;
                    ggml_cuda_mma::load_generic(Bk[tn], reinterpret_cast<const half2 *>(&k_shared[k_row][et * MMA_DIM]), N_EMBD_PADDED / 2);
                }
#pragma unroll
                for (int tn = 0; tn < TN; ++tn) {
#pragma unroll
                    for (int tm = 0; tm < TM; ++tm) {
                        ggml_cuda_mma::mma(qk[tn][tm], Aq[tm], Bk[tn]);
                    }
                }
            }

#pragma unroll
            for (int tm = 0; tm < TM; ++tm) {
                const int t_base = (warp_m * TM + tm) * MMA_DIM;
#pragma unroll
                for (int l = 0; l < tile_qk::ne; ++l) {
                    const float w_val = w_shared[t_base + tile_qk::get_i(l)][h];
#pragma unroll
                    for (int tn = 0; tn < TN; ++tn) {
                        const float v = qk[tn][tm].x[l];
                        score[tn][tm].x[l] += (v > 0.0f ? v : 0.0f) * w_val;
                    }
                }
            }
        }

        // Phase 3: Stage BM x BN half scores into q_shared (now dead after head 3) and dump via
        // coalesced 128-bit int4 stores (256B = 2 full cache lines per row at BN=128, 0 extra LDS).
        __syncthreads();
#pragma unroll
        for (int tm = 0; tm < TM; ++tm) {
            const int t_base = (warp_m * TM + tm) * MMA_DIM;
#pragma unroll
            for (int l = 0; l < tile_qk::ne; ++l) {
                const int t_loc   = t_base + tile_qk::get_i(l);
                const int i_batch = start_batch + t_loc;
                if (i_batch >= n_batch) {
                    continue;
                }
                const int    row    = i_stream * n_batch + i_batch;
                const char * m_row  = m_stream + i_batch * nbm1;
                const int2   pr     = range_mask ? pr_shared[t_loc] : make_int2(0, 0);
                const int    k_lane = tile_qk::get_j(l);
#pragma unroll
                for (int tn = 0; tn < TN; ++tn) {
                    const int k_loc = (warp_n * TN + tn) * MMA_DIM + k_lane;
                    const int i_kv  = start_kv + k_loc;
                    half sh = __float2half(-INFINITY);
                    if (i_kv < n_pool) {
                        const float mv = range_mask
                            ? ((i_kv >= pr.x && i_kv < pr.x + pr.y) ? 0.0f : -INFINITY)
                            : __half2float(reinterpret_cast<const half *>(m_row)[i_kv]);
                        if (!range_mask && !(mv == -INFINITY) && !isfinite(mv)) {
                            fallback_tok[row] = 1;
                        }
                        const float sf = score[tn][tm].x[l] + mv;
                        if (sf != -INFINITY && !(fabsf(sf) <= 65504.0f)) {
                            fallback_tok[row] = 1;
                            sh = __float2half(0.0f);
                        } else {
                            sh = __float2half(sf);
                        }
                    }
                    q_shared[t_loc][k_loc] = sh;
                }
            }
        }
        __syncthreads();

        constexpr int BN_VEC8  = BN / 8; // 8 halves = 16B int4
        constexpr int N_S_VEC8 = BM * BN_VEC8;
#pragma unroll
        for (int i = tid; i < N_S_VEC8; i += THREADS_PER_BLOCK) {
            const int t_loc = i / BN_VEC8;
            const int c8    = i - t_loc * BN_VEC8;
            const int i_batch = start_batch + t_loc;
            const int i_kv8   = start_kv + c8 * 8;
            if (i_batch < n_batch && i_kv8 < s_stride) {
                const int row = i_stream * n_batch + i_batch;
                *reinterpret_cast<int4 *>(s_coarse + size_t(row) * s_stride + i_kv8) =
                    *reinterpret_cast<const int4 *>(&q_shared[t_loc][c8 * 8]);
            }
        }
        __syncthreads();
    }
}

// Stage 3: 1-Pass Reverse Streaming Dynamic-Threshold Top-K + Certified Boundary Capture & LDS-Q Refine.
// 1 block (256 threads) per token row -> zero cross-block concurrency, 100% deterministic, <= 28.8 KiB LDS (2 blocks/CU).
template <ggml_type TYPE_K>
__launch_bounds__(256, 2)
static __global__ void qwen4_qsa_stream_topk_refine(
        const float   * __restrict__ Q,
        const char    * __restrict__ K_table,
        const int32_t * __restrict__ pool_cells,
        const float   * __restrict__ W,
        const char    * __restrict__ M,
        const half    * __restrict__ s_coarse,
        const float2  * __restrict__ k_norm,
        const uint32_t* __restrict__ k_max_norms,
        const float2  * __restrict__ tok_bound,
        const int32_t * __restrict__ global_k_overflow,
        int32_t       * __restrict__ fallback_tok,
        int32_t       * __restrict__ any_fallback,
        int32_t       * __restrict__ top_k,
        uint32_t      * __restrict__ trace_stats, // optional (nullptr when trace off): [sum_band, max_band, fast_exit, fb_rows, cand_ovf, sum_merges]
        const int n_batch,
        const int n_pool,
        const int s_stride,
        const int n_cells,
        const int nem3,
        const int k_top,
        const bool range_mask,
        const size_t nbq1, const size_t nbq2, const size_t nbq3,
        const size_t nbk1,
        const size_t nbw1, const size_t nbw3,
        const size_t nbm1, const size_t nbm3) {
    constexpr int NWARPS = 8;
    const int row    = blockIdx.x;
    const int i_lane = threadIdx.x;
    const int i_warp = threadIdx.y;
    const int tid    = i_warp * WARP_SIZE + i_lane;

    if (*global_k_overflow != 0 || fallback_tok[row] != 0) {
        if (tid == 0) {
            *any_fallback = 1;
            if (trace_stats != nullptr) {
                atomicAdd(&trace_stats[3], 1u);
            }
        }
        return;
    }

    const int i_stream = row / n_batch;
    const int i_batch  = row - i_stream * n_batch;

    const half * s_row     = s_coarse + size_t(row) * s_stride;
    int32_t    * top_k_row = top_k    + size_t(row) * k_top;
    const char * m_row     = M + (i_stream % nem3) * nbm3 + i_batch * nbm1;

    int p_lo = 0;
    int p_hi = n_pool;
    if (range_mask) {
        const int2 pr = *reinterpret_cast<const int2 *>(m_row);
        const int64_t lo64 = pr.x > 0 ? int64_t(pr.x) : 0;
        const int64_t hi64 = int64_t(pr.x) + (pr.y > 0 ? int64_t(pr.y) : 0);
        p_lo = int(lo64 < n_pool ? lo64 : n_pool);
        p_hi = int(hi64 < n_pool ? (hi64 > p_lo ? hi64 : p_lo) : n_pool);
        const int nv = p_hi - p_lo;
        if (nv <= k_top) {
            for (int slot = tid; slot < k_top; slot += 256) {
                top_k_row[slot] = (slot < nv) ? (p_lo + slot) : -1;
            }
            if (tid == 0 && trace_stats != nullptr) {
                atomicAdd(&trace_stats[2], 1u);
            }
            return;
        }
    }

    const float2 tb     = tok_bound[row];
    const float  A_t    = tb.x;
    const float  B_t    = tb.y;
    const float  nk_max = __uint_as_float(k_max_norms[0]);
    const float  ek_max = __uint_as_float(k_max_norms[1]);
    const float  d_max  = qsa_cert_delta(A_t, B_t, nk_max, ek_max);

    __shared__ int32_t sh_in_slots[QSA_CERT_K_CAP];    //  2,048 B
    __shared__ int32_t sh_band_pool[QSA_CERT_B_CAP];   //  8,192 B
    __shared__ union {
        struct {
            uint64_t merge[2 * QSA_CERT_K_CAP];        //  8,192 B
            int32_t  cand_out[QSA_CERT_B_CAP];         //  8,192 B
        } s;
        uint64_t sort_keys[QSA_CERT_B_CAP];            // 16,384 B (Phase C/D only)
    } u;
    __shared__ float    sh_q_lds[4 * QSA_IDX_EMBD];    //  2,048 B
    __shared__ float    sh_w_lds[4];                   //     16 B
    __shared__ float    sh_warp_r[NWARPS];
    __shared__ uint64_t sh_top_min_key;
    __shared__ float    sh_cut_f32;
    __shared__ float    sh_m_in;
    __shared__ float    sh_M_out;
    __shared__ int      sh_cand_cnt;
    __shared__ int      sh_cand_out_cnt;
    __shared__ int      sh_cand_overflow;
    __shared__ int      sh_chunk_top_cnt;
    __shared__ int      sh_n_bin;
    __shared__ int      sh_n_bout;
    __shared__ int      sh_band_overflow;
    __shared__ uint32_t sh_n_merges;

    // Seed u.s.merge[0..k_top-1] with the newest k_top pools [p_seed, p_hi) to establish high initial threshold.
    const int p_seed = max(p_lo, p_hi - k_top);
    for (int i = tid; i < 2 * QSA_CERT_K_CAP; i += 256) {
        uint64_t kv = 0ULL;
        if (i < p_hi - p_seed) {
            const int p = p_seed + i;
            float    sf;
            uint32_t ord;
            bool     is_ninf;
            qsa_decode_coarse_f16(s_row[p], sf, ord, is_ninf);
            if (!is_ninf) {
                kv = (uint64_t(ord) << 32) | uint64_t(~uint32_t(p));
            }
        }
        u.s.merge[i] = kv;
    }
    if (tid == 0) {
        sh_cand_cnt      = 0;
        sh_cand_out_cnt  = 0;
        sh_cand_overflow = 0;
        sh_chunk_top_cnt = 0;
        sh_n_merges      = 0;
    }
    __syncthreads();

    qsa_bitonic_sort(u.s.merge, QSA_CERT_K_CAP, tid, /*descending=*/ true);
    if (tid == 0) {
        const uint64_t mk = u.s.merge[k_top - 1];
        sh_top_min_key = mk;
        sh_cut_f32     = (mk == 0ULL) ? -INFINITY : qsa_cut_out_f16(qsa_unpack_coarse_f16(mk), d_max);
    }
    __syncthreads();

    auto flush_merge = [&]() {
        const int n_cand = sh_cand_cnt;
        qsa_bitonic_merge_1024_desc(u.s.merge, tid);
        if (tid == 0) {
            const uint64_t mk = u.s.merge[k_top - 1];
            sh_top_min_key = mk;
            sh_cut_f32     = (mk == 0ULL) ? -INFINITY : qsa_cut_out_f16(qsa_unpack_coarse_f16(mk), d_max);
            sh_cand_cnt    = 0;
            sh_n_merges   += 1u;
        }
        __syncthreads();
        const float new_cut = sh_cut_f32;
        for (int i = tid; i < 2 * QSA_CERT_K_CAP - k_top; i += 256) {
            const uint64_t kv = u.s.merge[k_top + i];
            u.s.merge[k_top + i] = 0ULL;
            if (i < n_cand && kv != 0ULL) {
                const float sf = qsa_unpack_coarse_f16(kv);
                if (!(sf < new_cut)) {
                    const int pos = atomicAdd(&sh_cand_out_cnt, 1);
                    if (pos < QSA_CERT_B_CAP) {
                        u.s.cand_out[pos] = int32_t(~uint32_t(kv & 0xFFFFFFFFu));
                    } else {
                        sh_cand_overflow = 1;
                    }
                }
            }
        }
        __syncthreads();
    };

    auto eval_one = [&](const int p, const half raw_v, const uint64_t top_mk, const float cut_f) {
        float    sf;
        uint32_t ord;
        bool     is_ninf;
        qsa_decode_coarse_f16(raw_v, sf, ord, is_ninf);
        if (is_ninf || sf < cut_f) {
            return;
        }
        const uint64_t key = (uint64_t(ord) << 32) | uint64_t(~uint32_t(p));
        if (key > top_mk) {
            const int idx = atomicAdd(&sh_cand_cnt, 1);
            u.s.merge[QSA_CERT_K_CAP + idx] = key;
        } else {
            const int pos = atomicAdd(&sh_cand_out_cnt, 1);
            if (pos < QSA_CERT_B_CAP) {
                u.s.cand_out[pos] = p;
            } else {
                sh_cand_overflow = 1;
            }
        }
    };

    // Phase A: Reverse 1-pass streaming over [p_lo, p_seed) in aligned 128-bit int4 chunks (2048 pools/iter).
    if (p_seed > p_lo) {
        const int p_al_hi = p_seed & ~7;
        const int p_al_lo = min(p_al_hi, (p_lo + 7) & ~7);

        // Tail peel [max(p_lo, p_al_hi), p_seed) (< 8 elements).
        {
            const int p0 = max(p_lo, p_al_hi);
            const int p  = p0 + tid;
            if (p < p_seed) {
                eval_one(p, s_row[p], sh_top_min_key, sh_cut_f32);
            }
            __syncthreads();
            const int c = sh_cand_cnt;
            __syncthreads();
            if (c > 256) {
                flush_merge();
            }
        }

        // Main aligned reverse loop: 128-bit int4 loads (2048 pools/iter = 8 halves/thread).
        // 1 barrier per chunk when no pool beats top_mk (the >98% common case after warmup).
        for (int chunk_hi = p_al_hi; chunk_hi > p_al_lo; chunk_hi -= 2048) {
            const int      base     = max(p_al_lo, chunk_hi - 2048);
            const int      p8       = base + tid * 8;
            const bool     active   = (p8 < chunk_hi);
            const uint64_t top_mk   = sh_top_min_key;
            const float    cut_f    = sh_cut_f32;
            half           vals[8];
            uint32_t       top_mask = 0u;
            if (active) {
                const int4 raw = *reinterpret_cast<const int4 *>(s_row + p8);
                __builtin_memcpy(vals, &raw, sizeof(vals));
#pragma unroll
                for (int j = 7; j >= 0; --j) {
                    float    sf;
                    uint32_t ord;
                    bool     is_ninf;
                    qsa_decode_coarse_f16(vals[j], sf, ord, is_ninf);
                    if (!is_ninf && !(sf < cut_f)) {
                        const uint64_t key = (uint64_t(ord) << 32) | uint64_t(~uint32_t(p8 + j));
                        if (key > top_mk) {
                            top_mask |= (1u << j);
                        } else {
                            const int pos = atomicAdd(&sh_cand_out_cnt, 1);
                            if (pos < QSA_CERT_B_CAP) {
                                u.s.cand_out[pos] = p8 + j;
                            } else {
                                sh_cand_overflow = 1;
                            }
                        }
                    }
                }
            }
            if (top_mask != 0u) {
                atomicAdd(&sh_chunk_top_cnt, __popc(top_mask));
            }
            __syncthreads();
            const int chunk_top = sh_chunk_top_cnt;
            __syncthreads();
            if (chunk_top == 0) {
                continue;
            }
            if (tid == 0) {
                sh_chunk_top_cnt = 0;
            }
            const int cur_c = sh_cand_cnt;
            __syncthreads();
            if (cur_c + chunk_top <= QSA_CERT_K_CAP) {
                if (top_mask != 0u) {
#pragma unroll
                    for (int j = 7; j >= 0; --j) {
                        if (top_mask & (1u << j)) {
                            float    sf;
                            uint32_t ord;
                            bool     is_ninf;
                            qsa_decode_coarse_f16(vals[j], sf, ord, is_ninf);
                            const uint64_t key = (uint64_t(ord) << 32) | uint64_t(~uint32_t(p8 + j));
                            const int idx = atomicAdd(&sh_cand_cnt, 1);
                            u.s.merge[QSA_CERT_K_CAP + idx] = key;
                        }
                    }
                }
                __syncthreads();
                const int c = sh_cand_cnt;
                __syncthreads();
                if (c > 256) {
                    flush_merge();
                }
            } else {
#pragma unroll
                for (int j = 7; j >= 0; --j) {
                    if (top_mask & (1u << j)) {
                        eval_one(p8 + j, vals[j], sh_top_min_key, sh_cut_f32);
                    }
                    __syncthreads();
                    const int c = sh_cand_cnt;
                    __syncthreads();
                    if (c > 256) {
                        flush_merge();
                    }
                }
            }
        }

        // Head peel [p_lo, p_al_lo) (< 8 elements).
        if (p_al_lo > p_lo) {
            const int p = p_lo + tid;
            if (p < p_al_lo) {
                eval_one(p, s_row[p], sh_top_min_key, sh_cut_f32);
            }
            __syncthreads();
        }
        const int final_cand = sh_cand_cnt;
        __syncthreads();
        if (final_cand > 0) {
            flush_merge();
        }
    }
    __syncthreads();

    if (tid == 0 && trace_stats != nullptr) {
        atomicAdd(&trace_stats[5], sh_n_merges);
    }

    // Write coarse top-k S_in to top_k_row (0ULL slots -> -1).
    for (int slot = tid; slot < k_top; slot += 256) {
        const uint64_t kv = u.s.merge[slot];
        top_k_row[slot] = (kv != 0ULL) ? int32_t(~uint32_t(kv & 0xFFFFFFFFu)) : -1;
    }

    const uint64_t top_min_key = u.s.merge[k_top - 1];
    if (top_min_key == 0ULL) {
        if (tid == 0 && trace_stats != nullptr) {
            atomicAdd(&trace_stats[2], 1u);
        }
        return;
    }

    // Phase B0: Compute exact m_in = min_{p in S_in} L_p over u.s.merge[0..k_top-1].
    float th_min_in = INFINITY;
    for (int slot = tid; slot < k_top; slot += 256) {
        const uint64_t kv = u.s.merge[slot];
        const float    sf = qsa_unpack_coarse_f16(kv);
        const int32_t  p  = int32_t(~uint32_t(kv & 0xFFFFFFFFu));
        const float2   kn = k_norm[p];
        const float    Lp = sf - qsa_cert_eps_f16(sf, qsa_cert_delta(A_t, B_t, kn.x, kn.y));
        th_min_in = fminf(th_min_in, Lp);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        th_min_in = fminf(th_min_in, __shfl_xor(th_min_in, off, 32));
    }
    if (i_lane == 0) {
        sh_warp_r[i_warp] = th_min_in;
    }
    __syncthreads();
    if (tid == 0) {
        float m_in = INFINITY;
#pragma unroll
        for (int w = 0; w < NWARPS; ++w) {
            m_in = fminf(m_in, sh_warp_r[w]);
        }
        sh_m_in          = m_in;
        sh_n_bout        = 0;
        sh_n_bin         = 0;
        sh_band_overflow = 0;
        if (sh_cand_overflow != 0 && trace_stats != nullptr) {
            atomicAdd(&trace_stats[4], 1u);
        }
    }
    __syncthreads();

    const float m_in = sh_m_in;

    // Phase B1: Compute exact M_out and collect B_out = { p in S_out : U_p >= m_in } into sh_band_pool[0..n_bout-1].
    float th_max_out = -INFINITY;
    if (sh_cand_overflow == 0) {
        const int n_cand_out = sh_cand_out_cnt;
        for (int i = tid; i < n_cand_out; i += 256) {
            const int32_t p = u.s.cand_out[i];
            float    sf;
            uint32_t ord;
            bool     is_ninf;
            qsa_decode_coarse_f16(s_row[p], sf, ord, is_ninf);
            if (!is_ninf) {
                const float2 kn = k_norm[p];
                const float  Up = sf + qsa_cert_eps_f16(sf, qsa_cert_delta(A_t, B_t, kn.x, kn.y));
                th_max_out = fmaxf(th_max_out, Up);
                if (Up >= m_in) {
                    const int pos = atomicAdd(&sh_n_bout, 1);
                    if (pos < QSA_CERT_B_CAP) {
                        sh_band_pool[pos] = p;
                    } else {
                        sh_band_overflow = 1;
                    }
                }
            }
        }
    } else {
        for (int p = p_lo + tid; p < p_hi; p += 256) {
            float    sf;
            uint32_t ord;
            bool     is_ninf;
            qsa_decode_coarse_f16(s_row[p], sf, ord, is_ninf);
            if (!is_ninf) {
                const uint64_t key = (uint64_t(ord) << 32) | uint64_t(~uint32_t(p));
                if (key < top_min_key) {
                    const float2 kn = k_norm[p];
                    const float  Up = sf + qsa_cert_eps_f16(sf, qsa_cert_delta(A_t, B_t, kn.x, kn.y));
                    th_max_out = fmaxf(th_max_out, Up);
                    if (Up >= m_in) {
                        const int pos = atomicAdd(&sh_n_bout, 1);
                        if (pos < QSA_CERT_B_CAP) {
                            sh_band_pool[pos] = p;
                        } else {
                            sh_band_overflow = 1;
                        }
                    }
                }
            }
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        th_max_out = fmaxf(th_max_out, __shfl_xor(th_max_out, off, 32));
    }
    if (i_lane == 0) {
        sh_warp_r[i_warp] = th_max_out;
    }
    __syncthreads();
    if (tid == 0) {
        float M_out = -INFINITY;
#pragma unroll
        for (int w = 0; w < NWARPS; ++w) {
            M_out = fmaxf(M_out, sh_warp_r[w]);
        }
        sh_M_out = M_out;
    }
    __syncthreads();

    const int   n_bout = sh_n_bout;
    const float M_out  = sh_M_out;

    if (sh_band_overflow == 0 && (n_bout == 0 || m_in > M_out)) {
        if (tid == 0 && trace_stats != nullptr) {
            atomicAdd(&trace_stats[2], 1u);
        }
        return;
    }

    // Phase B2: Collect B_in = { slot in S_in : L_p <= M_out } into sh_band_pool[n_bout .. n_bout+n_bin-1].
    if (sh_band_overflow == 0) {
        for (int slot = tid; slot < k_top; slot += 256) {
            const uint64_t kv = u.s.merge[slot];
            const float    sf = qsa_unpack_coarse_f16(kv);
            const int32_t  p  = int32_t(~uint32_t(kv & 0xFFFFFFFFu));
            const float2   kn = k_norm[p];
            const float    Lp = sf - qsa_cert_eps_f16(sf, qsa_cert_delta(A_t, B_t, kn.x, kn.y));
            if (Lp <= M_out) {
                const int bi  = atomicAdd(&sh_n_bin, 1);
                sh_in_slots[bi] = slot;
                const int pos = n_bout + bi;
                if (pos < QSA_CERT_B_CAP) {
                    sh_band_pool[pos] = p;
                } else {
                    sh_band_overflow = 1;
                }
            }
        }
    }
    __syncthreads();

    const int n_bin  = sh_n_bin;
    const int n_band = n_bout + n_bin;
    if (sh_band_overflow != 0 || n_band > QSA_CERT_B_CAP) {
        if (tid == 0) {
            fallback_tok[row] = 1;
            *any_fallback     = 1;
            if (trace_stats != nullptr) {
                atomicAdd(&trace_stats[3], 1u);
            }
        }
        return;
    }
    if (n_bin == 0) {
        if (tid == 0 && trace_stats != nullptr) {
            atomicAdd(&trace_stats[2], 1u);
        }
        return;
    }
    if (tid == 0 && trace_stats != nullptr) {
        atomicAdd(&trace_stats[0], uint32_t(n_band));
        atomicMax(&trace_stats[1], uint32_t(n_band));
    }

    // Phase C: Stage Q[0..3][0..127] and W[0..3] ONCE into LDS, then refine sh_band_pool[0..n_band-1]
    // with exact sequential FMA matching lightning_indexer_kernel_tile. u.s is dead after the barrier above.
    const char  * q_tok = reinterpret_cast<const char *>(Q) + i_stream * nbq3 + i_batch * nbq2;
    const float * w_tok = reinterpret_cast<const float *>(reinterpret_cast<const char *>(W) + i_stream * nbw3 + i_batch * nbw1);

    for (int i = tid; i < 4 * QSA_IDX_EMBD; i += 256) {
        const int h = i >> 7;
        const int d = i & 127;
        sh_q_lds[i] = reinterpret_cast<const float *>(q_tok + h * nbq1)[d];
    }
    if (tid < 4) {
        sh_w_lds[tid] = w_tok[tid];
    }
    __syncthreads();

    // Phase C: 4 threads per pool (1 thread per head h=0..3, adjacent lanes 4k+0..3 share the same
    // K_table cache line fetch -> 4x parallelism & 4x fewer K_table misses). Shuffle ReLU(qk) BEFORE
    // weighting so score += r_h * w_h contracts to the exact same FMA chain as lightning_indexer_kernel_tile.
    const int head_h     = tid & 3;
    const int pool_slot  = tid >> 2; // 0..63
    const int n_band_pad = (n_band + 63) & ~63; // keep all 4 lanes of every 4-lane group active for __shfl
    for (int base = 0; base < n_band_pad; base += 64) {
        const int bi = base + pool_slot;
        int32_t p = 0;
        float   r = 0.0f;
        if (bi < n_band) {
            p = sh_band_pool[bi];
            const float qk = qsa_head_dot_tile_exact_lds<TYPE_K>(
                sh_q_lds + head_h * QSA_IDX_EMBD, K_table, pool_cells[p], n_cells, nbk1);
            r = fmaxf(qk, 0.0f);
        }
        const float r0 = __shfl(r, (i_lane & ~3) + 0, 32);
        const float r1 = __shfl(r, (i_lane & ~3) + 1, 32);
        const float r2 = __shfl(r, (i_lane & ~3) + 2, 32);
        const float r3 = __shfl(r, (i_lane & ~3) + 3, 32);
        if (head_h == 0 && bi < n_band) {
            const float m_val = qsa_mask_val(m_row, range_mask, p);
            float score = 0.0f;
            score += r0 * sh_w_lds[0];
            score += r1 * sh_w_lds[1];
            score += r2 * sh_w_lds[2];
            score += r3 * sh_w_lds[3];
            const float    s_exact = score + m_val;
            const uint32_t ord     = qsa_float_to_ordered(s_exact);
            u.sort_keys[bi] = (uint64_t(ord) << 32) | uint64_t(~uint32_t(p));
        }
    }

    int sort_n = 1;
    while (sort_n < n_band) {
        sort_n <<= 1;
    }
    for (int i = n_band + tid; i < sort_n; i += 256) {
        u.sort_keys[i] = 0ULL;
    }
    __syncthreads();

    // Phase D: Parallel descending LDS bitonic sort (exact F32 score desc, pool index asc).
    qsa_bitonic_sort(u.sort_keys, sort_n, tid, /*descending=*/ true);

    // Phase E: Overwrite only the n_bin boundary slots in top_k_row with the exact top n_bin winners.
    for (int j = tid; j < n_bin; j += 256) {
        const uint64_t kv  = u.sort_keys[j];
        const float    val = qsa_ordered_to_float(uint32_t(kv >> 32));
        const int32_t  p   = int32_t(~uint32_t(kv & 0xFFFFFFFFu));
        top_k_row[sh_in_slots[j]] = (val > -INFINITY) ? p : -1;
    }
}

// Stage 4: Conditional exact F32 streaming top-k fallback per row (0 extra global memory;
// matches lightning_indexer_kernel_tile + top_k_radix_cuda bit-for-bit on live top-k set).
template <ggml_type TYPE_K>
__launch_bounds__(256, 2)
static __global__ void qwen4_qsa_exact_fallback_row(
        const float   * __restrict__ Q,
        const char    * __restrict__ K_table,
        const int32_t * __restrict__ pool_cells,
        const float   * __restrict__ W,
        const char    * __restrict__ M,
        const int32_t * __restrict__ global_k_overflow,
        const int32_t * __restrict__ fallback_tok,
        const int32_t * __restrict__ any_fallback,
        int32_t       * __restrict__ top_k,
        const int n_batch,
        const int n_pool,
        const int n_cells,
        const int nem3,
        const int k_top,
        const bool range_mask,
        const size_t nbq1, const size_t nbq2, const size_t nbq3,
        const size_t nbk1,
        const size_t nbw1, const size_t nbw3,
        const size_t nbm1, const size_t nbm3) {
    if (*global_k_overflow == 0 && *any_fallback == 0) {
        return;
    }
    const int row = blockIdx.x;
    if (*global_k_overflow == 0 && fallback_tok[row] == 0) {
        return;
    }

    const int tid      = threadIdx.x;
    const int i_stream = row / n_batch;
    const int i_batch  = row - i_stream * n_batch;

    const char  * q_tok     = reinterpret_cast<const char *>(Q) + i_stream * nbq3 + i_batch * nbq2;
    const float * w_tok     = reinterpret_cast<const float *>(reinterpret_cast<const char *>(W) + i_stream * nbw3 + i_batch * nbw1);
    const char  * m_row     = M + (i_stream % nem3) * nbm3 + i_batch * nbm1;
    int32_t     * top_k_row = top_k + size_t(row) * k_top;

    __shared__ float    sh_q_lds[4 * QSA_IDX_EMBD];
    __shared__ float    sh_w_lds[4];
    __shared__ uint64_t sh_merge[2 * QSA_CERT_K_CAP];
    __shared__ uint64_t sh_top_min_key;
    __shared__ int      sh_cand_cnt;

    for (int i = tid; i < 4 * QSA_IDX_EMBD; i += 256) {
        const int h = i >> 7;
        const int d = i & 127;
        sh_q_lds[i] = reinterpret_cast<const float *>(q_tok + h * nbq1)[d];
    }
    if (tid < 4) {
        sh_w_lds[tid] = w_tok[tid];
    }
    for (int i = tid; i < 2 * QSA_CERT_K_CAP; i += 256) {
        sh_merge[i] = 0ULL;
    }
    if (tid == 0) {
        sh_top_min_key = 0ULL;
        sh_cand_cnt    = 0;
    }
    __syncthreads();

    int p_lo = 0;
    int p_hi = n_pool;
    if (range_mask) {
        const int2 pr = *reinterpret_cast<const int2 *>(m_row);
        const int64_t lo64 = pr.x > 0 ? int64_t(pr.x) : 0;
        const int64_t hi64 = int64_t(pr.x) + (pr.y > 0 ? int64_t(pr.y) : 0);
        p_lo = int(lo64 < n_pool ? lo64 : n_pool);
        p_hi = int(hi64 < n_pool ? (hi64 > p_lo ? hi64 : p_lo) : n_pool);
    }

    auto flush_exact = [&]() {
        qsa_bitonic_merge_1024_desc(sh_merge, tid);
        if (tid == 0) {
            sh_top_min_key = sh_merge[k_top - 1];
            sh_cand_cnt    = 0;
        }
        for (int i = k_top + tid; i < 2 * QSA_CERT_K_CAP; i += 256) {
            sh_merge[i] = 0ULL;
        }
        __syncthreads();
    };

    for (int base = p_lo; base < p_hi; base += 256) {
        const int p = base + tid;
        if (p < p_hi) {
            const float m_val   = qsa_mask_val(m_row, range_mask, p);
            const float s_exact = qsa_score_tile_exact_lds<TYPE_K>(
                sh_q_lds, K_table, pool_cells[p], sh_w_lds, m_val, n_cells, nbk1);
            if (s_exact > -INFINITY) {
                const uint64_t key = (uint64_t(qsa_float_to_ordered(s_exact)) << 32) | uint64_t(~uint32_t(p));
                if (key > sh_top_min_key) {
                    const int idx = atomicAdd(&sh_cand_cnt, 1);
                    sh_merge[QSA_CERT_K_CAP + idx] = key;
                }
            }
        }
        __syncthreads();
        // Fix warp-skew race on sh_cand_cnt in exact_fallback_row too!
        const int c = sh_cand_cnt;
        __syncthreads();
        if (c > 256) {
            flush_exact();
        }
    }
    const int fc = sh_cand_cnt;
    __syncthreads();
    if (fc > 0) {
        flush_exact();
    }

    for (int slot = tid; slot < k_top; slot += 256) {
        const uint64_t kv = sh_merge[slot];
        top_k_row[slot] = (kv != 0ULL) ? int32_t(~uint32_t(kv & 0xFFFFFFFFu)) : -1;
    }
}

template <ggml_type TYPE_K>
void launch_cert_v2_typed(
        ggml_backend_cuda_context & ctx,
        const char * op_name,
        const float * q_d, const char * k_d, const int32_t * cells_d, const float * w_d, const char * m_d,
        int32_t * top_k_d,
        const int n_batch, const int n_pool, const int n_cells, const int n_stream, const int nem3, const int k_top,
        const bool range_mask,
        const size_t nbq1, const size_t nbq2, const size_t nbq3,
        const size_t nbk1,
        const size_t nbw1, const size_t nbw3,
        const size_t nbm1, const size_t nbm3) {
    cudaStream_t stream = ctx.stream();
    const int64_t n_rows   = int64_t(n_batch) * n_stream;
    const int     s_stride = int(GGML_PAD(n_pool, 8));
    const bool    do_trace = ggml_kperf_trace(GGML_KPERF_QWEN4_QSA_INDEXER_TOPK);

    // Single contiguous 256-byte-aligned pool workspace (LIFO VMM-safe, HIP-graph capturable).
    const size_t sz_s_coarse  = GGML_PAD(size_t(n_rows) * s_stride * sizeof(half),            256);
    const size_t sz_q_packed  = GGML_PAD(size_t(n_rows) * 4 * QSA_IDX_EMBD * sizeof(half),    256);
    const size_t sz_w_packed  = GGML_PAD(size_t(n_rows) * 4 * sizeof(float),                  256);
    const size_t sz_k_norm    = GGML_PAD(size_t(n_pool) * sizeof(float2),                     256);
    const size_t sz_tok_bound = GGML_PAD(size_t(n_rows) * sizeof(float2),                     256);
    const size_t sz_fb_tok    = GGML_PAD(size_t(n_rows) * sizeof(int32_t),                    256);
    const size_t sz_ctrl      = 256; // k_max_norms[2], global_k_overflow, any_fallback, trace_stats[6]

    ggml_cuda_pool_alloc<uint8_t> ws(ctx.pool(),
        sz_s_coarse + sz_q_packed + sz_w_packed + sz_k_norm + sz_tok_bound + sz_fb_tok + sz_ctrl);
    size_t off = 0;
    half     * s_coarse  = reinterpret_cast<half     *>(ws.ptr + off); off += sz_s_coarse;
    half     * q_packed  = reinterpret_cast<half     *>(ws.ptr + off); off += sz_q_packed;
    float    * w_packed  = reinterpret_cast<float    *>(ws.ptr + off); off += sz_w_packed;
    float2   * k_norm    = reinterpret_cast<float2   *>(ws.ptr + off); off += sz_k_norm;
    float2   * tok_bound = reinterpret_cast<float2   *>(ws.ptr + off); off += sz_tok_bound;
    int32_t  * fb_tok    = reinterpret_cast<int32_t  *>(ws.ptr + off); off += sz_fb_tok;
    uint32_t * ctrl      = reinterpret_cast<uint32_t *>(ws.ptr + off);

    uint32_t * k_max_norms       = ctrl;
    int32_t  * global_k_overflow = reinterpret_cast<int32_t *>(ctrl + 2);
    int32_t  * any_fallback      = reinterpret_cast<int32_t *>(ctrl + 3);
    uint32_t * trace_stats       = do_trace ? (ctrl + 4) : nullptr;

    CUDA_CHECK(cudaMemsetAsync(fb_tok, 0, sz_fb_tok + sz_ctrl, stream));

    // Stage 1: Pack Q once into 1 MiB L2-hot Q_packed_f16 + per-token error bounds.
    {
        const dim3 grid(uint32_t(n_rows), 1, 1);
        const dim3 block(32, 4, 1);
        ggml_cuda_kernel_launch(qwen4_qsa_pack_q_f16_bound,
            ggml_cuda_kernel_launch_params(grid, block, 0, stream),
            q_d, w_d, q_packed, w_packed, tok_bound, fb_tok,
            n_batch, nbq1, nbq2, nbq3, nbw1, nbw3);
        CUDA_CHECK(cudaGetLastError());
    }

    // Stage 2: Persistent-K FP16 WMMA coarse scorer (reads K_table exactly 1x, coalesced int4 s_coarse stores).
    if (n_batch < 48 || n_pool < 4096) {
        constexpr int BM = 32, BN = 64, WM = 2, WN = 2;
        const dim3 block(32, WM * WN);
        const dim3 grid((n_pool + BN - 1) / BN, 1, n_stream);
        ggml_cuda_kernel_launch(qwen4_qsa_indexer_wmma_cert_v2<BM, BN, WM, WN, TYPE_K>,
            ggml_cuda_kernel_launch_params(grid, block, 0, stream),
            q_packed, w_packed, k_d, cells_d, m_d, s_coarse, k_norm, k_max_norms, global_k_overflow, fb_tok,
            n_batch, n_pool, s_stride, n_cells, nem3, range_mask, nbk1, nbm1, nbm3);
    } else {
        constexpr int BM = 64, BN = 128, WM = 2, WN = 4;
        const dim3 block(32, WM * WN);
        const dim3 grid((n_pool + BN - 1) / BN, 1, n_stream);
        ggml_cuda_kernel_launch(qwen4_qsa_indexer_wmma_cert_v2<BM, BN, WM, WN, TYPE_K>,
            ggml_cuda_kernel_launch_params(grid, block, 0, stream),
            q_packed, w_packed, k_d, cells_d, m_d, s_coarse, k_norm, k_max_norms, global_k_overflow, fb_tok,
            n_batch, n_pool, s_stride, n_cells, nem3, range_mask, nbk1, nbm1, nbm3);
    }
    CUDA_CHECK(cudaGetLastError());

    // Stage 3: 1-pass reverse streaming dynamic-threshold Top-K + certified boundary-band refine.
    {
        const dim3 grid(uint32_t(n_rows), 1, 1);
        const dim3 block(32, 8, 1);
        ggml_cuda_kernel_launch(qwen4_qsa_stream_topk_refine<TYPE_K>,
            ggml_cuda_kernel_launch_params(grid, block, 0, stream),
            q_d, k_d, cells_d, w_d, m_d, s_coarse, k_norm, k_max_norms, tok_bound,
            global_k_overflow, fb_tok, any_fallback, top_k_d, trace_stats,
            n_batch, n_pool, s_stride, n_cells, nem3, k_top, range_mask,
            nbq1, nbq2, nbq3, nbk1, nbw1, nbw3, nbm1, nbm3);
        CUDA_CHECK(cudaGetLastError());
    }

    // Stage 4: Conditional exact F32 streaming fallback for overflow / |B| > 2048 rows (0 host syncs when trace off).
    {
        const dim3 grid(uint32_t(n_rows), 1, 1);
        const dim3 block(256, 1, 1);
        ggml_cuda_kernel_launch(qwen4_qsa_exact_fallback_row<TYPE_K>,
            ggml_cuda_kernel_launch_params(grid, block, 0, stream),
            q_d, k_d, cells_d, w_d, m_d, global_k_overflow, fb_tok, any_fallback, top_k_d,
            n_batch, n_pool, n_cells, nem3, k_top, range_mask,
            nbq1, nbq2, nbq3, nbk1, nbw1, nbw3, nbm1, nbm3);
        CUDA_CHECK(cudaGetLastError());
    }

    // Trace-only stats readback: never runs when GGML_KPERF_TRACE does not enable qwen4.qsa_indexer_topk,
    // nor while the stream is captured into a HIP graph (a synchronize there aborts the capture).
    bool stats_readback = do_trace;
#ifdef USE_CUDA_GRAPH
    if (stats_readback) {
        cudaStreamCaptureStatus capture_status = cudaStreamCaptureStatusNone;
        CUDA_CHECK(cudaStreamIsCapturing(stream, &capture_status));
        stats_readback = capture_status == cudaStreamCaptureStatusNone;
    }
#endif // USE_CUDA_GRAPH
    if (stats_readback) {
        uint32_t st[6] = { 0 };
        CUDA_CHECK(cudaMemcpyAsync(st, trace_stats, sizeof(st), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        const double refined_rows = double(std::max<int64_t>(1, n_rows - int64_t(st[2]) - int64_t(st[3])));
        GGML_LOG_INFO("QWEN4_QSA_INDEXER_TOPK_STATS %s rows=%ld k=%d pool=%d avg_band=%.1f max_band=%u fast_exit=%u fb_rows=%u cand_ovf=%u avg_merges=%.2f\n",
            op_name, long(n_rows), k_top, n_pool,
            double(st[0]) / refined_rows, st[1], st[2], st[3], st[4], double(st[5]) / double(n_rows));
    }
}

} // namespace

bool qwen4_qsa_indexer_topk_supported(int device, const ggml_tensor * dst) {
    if (!ggml_qwen4_is_qsa_indexer_topk(dst) || !ggml_qwen4_qsa_indexer_topk_enabled()) {
        return false;
    }
    const auto & info = ggml_cuda_info().devices[device];
    if (info.warp_size != 32 || info.cc != GGML_CUDA_CC_OFFSET_AMD + 0x1103) {
        return false;
    }

    const ggml_tensor * q          = dst->src[0];
    const ggml_tensor * k_table    = dst->src[1];
    const ggml_tensor * pool_cells = dst->src[2];
    const ggml_tensor * weights    = dst->src[3];
    const ggml_tensor * pool_mask  = dst->src[4];

    if (!q || !k_table || !pool_cells || !weights || !pool_mask) {
        return false;
    }
    if (dst->type != GGML_TYPE_I32 || !ggml_is_contiguous(dst)) {
        return false;
    }
    const bool range_mask = pool_mask->type == GGML_TYPE_I32;
    if (q->type != GGML_TYPE_F32 || pool_cells->type != GGML_TYPE_I32 ||
            weights->type != GGML_TYPE_F32 || (pool_mask->type != GGML_TYPE_F16 && !range_mask)) {
        return false;
    }
    if (range_mask && (pool_mask->ne[0] != 2 || (pool_mask->nb[1] % 8) != 0 || (pool_mask->nb[3] % 8) != 0)) {
        return false;
    }
    if (k_table->type != GGML_TYPE_Q8_0 && k_table->type != GGML_TYPE_F16 &&
            k_table->type != GGML_TYPE_BF16 && k_table->type != GGML_TYPE_F32) {
        return false;
    }
    if (q->ne[0] != QSA_IDX_EMBD || k_table->ne[0] != QSA_IDX_EMBD) {
        return false;
    }
    const int64_t n_head   = q->ne[1];
    const int64_t n_batch  = q->ne[2];
    const int64_t n_stream = q->ne[3];
    const int64_t n_pool   = pool_cells->ne[0];
    const int64_t k_top    = dst->ne[0];

    // Match upstream lightning_indexer_kernel_tile (lightning-indexer.cu:661: n_embd==128, n_head==4, n_batch>=8);
    // streaming LDS top-k supports 1 <= k_top <= QSA_CERT_K_CAP (512) and crossover n_pool >= max(2048, 4*k_top).
    if (n_head != 4 || n_batch < 8 || n_stream < 1 ||
            k_top < 1 || k_top > QSA_CERT_K_CAP || n_pool < std::max<int64_t>(2048, 4 * k_top)) {
        return false;
    }
    // Check 16-bit HIP gridDim.z bound.
    if (n_stream > 65535) {
        return false;
    }
    if (q->nb[0] != sizeof(float) || weights->nb[0] != sizeof(float) ||
            pool_mask->nb[0] != (range_mask ? sizeof(int32_t) : sizeof(half))) {
        return false;
    }
    if (q->nb[1] % 16 != 0 || q->nb[2] % 16 != 0 || q->nb[3] % 16 != 0) {
        return false;
    }
    const size_t k_align = (k_table->type == GGML_TYPE_Q8_0) ? 2 : 16;
    if (k_table->nb[0] != ggml_type_size(k_table->type) ||
            k_table->nb[1] < ggml_row_size(k_table->type, QSA_IDX_EMBD) ||
            (k_table->nb[1] % k_align) != 0) {
        return false;
    }
    if (!ggml_is_contiguous(pool_cells)) {
        return false;
    }
    return true;
}

void qwen4_qsa_indexer_topk_launch(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * q          = dst->src[0];
    const ggml_tensor * k_table    = dst->src[1];
    const ggml_tensor * pool_cells = dst->src[2];
    const ggml_tensor * weights    = dst->src[3];
    const ggml_tensor * pool_mask  = dst->src[4];

    const int n_head   = int(q->ne[1]);
    const int n_batch  = int(q->ne[2]);
    const int n_stream = int(q->ne[3]);
    const int n_pool   = int(pool_cells->ne[0]);
    const int n_cells  = int(k_table->ne[1]);
    const int nem3     = int(pool_mask->ne[3]);
    const int k_top    = int(dst->ne[0]);

    const float   * q_d     = reinterpret_cast<const float *>(q->data);
    const char    * k_d     = reinterpret_cast<const char *>(k_table->data);
    const int32_t * cells_d = reinterpret_cast<const int32_t *>(pool_cells->data);
    const float   * w_d     = reinterpret_cast<const float *>(weights->data);
    const char    * m_d     = reinterpret_cast<const char *>(pool_mask->data);
    int32_t       * top_k_d = reinterpret_cast<int32_t *>(dst->data);
    const bool      range_mask = pool_mask->type == GGML_TYPE_I32;

    const size_t k_align = (k_table->type == GGML_TYPE_Q8_0) ? 2 : 16;
    GGML_ASSERT((reinterpret_cast<uintptr_t>(q_d) % 16) == 0);
    GGML_ASSERT((reinterpret_cast<uintptr_t>(k_d) % k_align) == 0);
    GGML_ASSERT(!range_mask || (reinterpret_cast<uintptr_t>(m_d) % 8) == 0);

    if (ggml_kperf_trace(GGML_KPERF_QWEN4_QSA_INDEXER_TOPK)) {
        GGML_LOG_INFO("QWEN4_QSA_INDEXER_TOPK_HIT %s T=%d H=%d pool=%d k=%d s=%d K %s mode=%s range=%d\n",
            dst->name, n_batch, n_head, n_pool, k_top, n_stream, ggml_type_name(k_table->type),
            (n_batch < 48 || n_pool < 4096) ? "v2_persk32x64" : "v2_persk64x128", int(range_mask));
    }

    switch (k_table->type) {
        case GGML_TYPE_Q8_0:
            launch_cert_v2_typed<GGML_TYPE_Q8_0>(ctx, dst->name, q_d, k_d, cells_d, w_d, m_d, top_k_d,
                n_batch, n_pool, n_cells, n_stream, nem3, k_top, range_mask,
                q->nb[1], q->nb[2], q->nb[3], k_table->nb[1], weights->nb[1], weights->nb[3], pool_mask->nb[1], pool_mask->nb[3]);
            break;
        case GGML_TYPE_F16:
            launch_cert_v2_typed<GGML_TYPE_F16>(ctx, dst->name, q_d, k_d, cells_d, w_d, m_d, top_k_d,
                n_batch, n_pool, n_cells, n_stream, nem3, k_top, range_mask,
                q->nb[1], q->nb[2], q->nb[3], k_table->nb[1], weights->nb[1], weights->nb[3], pool_mask->nb[1], pool_mask->nb[3]);
            break;
        case GGML_TYPE_BF16:
            launch_cert_v2_typed<GGML_TYPE_BF16>(ctx, dst->name, q_d, k_d, cells_d, w_d, m_d, top_k_d,
                n_batch, n_pool, n_cells, n_stream, nem3, k_top, range_mask,
                q->nb[1], q->nb[2], q->nb[3], k_table->nb[1], weights->nb[1], weights->nb[3], pool_mask->nb[1], pool_mask->nb[3]);
            break;
        case GGML_TYPE_F32:
            launch_cert_v2_typed<GGML_TYPE_F32>(ctx, dst->name, q_d, k_d, cells_d, w_d, m_d, top_k_d,
                n_batch, n_pool, n_cells, n_stream, nem3, k_top, range_mask,
                q->nb[1], q->nb[2], q->nb[3], k_table->nb[1], weights->nb[1], weights->nb[3], pool_mask->nb[1], pool_mask->nb[3]);
            break;
        default:
            GGML_ABORT("unsupported k_table type in qwen4_qsa_indexer_topk_launch");
    }
}

#endif // defined(GGML_USE_HIP) && defined(GGML_HIP_GFX1103_FAST)
