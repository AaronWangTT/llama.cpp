#include "qwen4-qsa-indexer.cuh"

#if defined(GGML_USE_HIP) && defined(GGML_HIP_GFX1103_FAST)

#include "ggml-kperf.h"
#include "ggml-qwen4-qsa.h"
#include "mma.cuh"
#include "qwen4-qsa-ws.cuh"

#include <algorithm>
#include <atomic>
#include <cinttypes>
#include <cstdint>
#include <cstdlib>
#include <type_traits>
#include <vector>

namespace {

constexpr int QSA_IDX_EMBD    = 128;
constexpr int QSA_CERT_K_CAP  = ggml_qwen4_qsa_indexer_topk_max_k; // the host rule of the selector reads the same cap
constexpr int QSA_CERT_B_CAP  = 2048;
constexpr int QSA_GM          = 8;    // pools per group maximum written by the coarse kernel for qwen4.qsa_topk_stream2
static_assert(QSA_GM % 8 == 0, "the top-k stage reads a group with 16 B loads");

// a pool masked with -inf scores -inf whatever its product: an infinite product plus -inf would give NaN, and the sign of a
// generated NaN decides whether top-k ranks it above the visible pools
static __device__ __forceinline__ float qsa_mask_join(const float score, const float m_val) {
    return m_val == -INFINITY ? -INFINITY : score + m_val;
}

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
    return qsa_mask_join(score, m_val);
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
        const size_t nbm1, const size_t nbm3,
        unsigned long long * checks) {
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

    int n_visible   = 0;
    int n_nonfinite = 0;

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
                const float  m_val   = qsa_mask_val(m_row, range_mask, i_kv);
                const float  s       = qsa_mask_join(dst_shared[tid], m_val);
                dst_row[i_kv] = s;
                if (m_val != -INFINITY) {
                    n_visible++;
                    n_nonfinite += ggml_cuda_nonfinite(s);
                }
            }
        }
        if (i_batch + 1 < n_batch) {
            __syncthreads();
        }
    }
    ggml_cuda_score_check_add(checks, n_visible, n_nonfinite);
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

// F16 draft: each slot holds one contiguous row. Copy the half bits before conversion, including for masked pools.
static __global__ void qwen4_qsa_indexer_kcmp_f16(
        const float * __restrict__ q, const char * __restrict__ table, const int32_t * __restrict__ cells,
        const float * __restrict__ weights, const char * __restrict__ mask, uint2 * compact,
        const int32_t * __restrict__ slots, float * __restrict__ dst,
        const int n_pool, const int n_cells, const int n_slot, const size_t nbq1, const size_t nbk1,
        unsigned long long * checks_cold, unsigned long long * checks_warm) {
    constexpr int keys = 4;
    const int first = (blockIdx.x * blockDim.y + threadIdx.y) * keys;
    const int lane  = threadIdx.x;
    if (first >= n_pool) {
        return;
    }

    int32_t code[keys];
    uint2 raw[keys];
    bool warm = true;
#pragma unroll
    for (int j = 0; j < keys; ++j) {
        code[j] = first + j < n_pool ? slots[first + j] : -1;
        warm &= uint32_t(code[j]) < uint32_t(n_slot);
    }
    if (warm) {
#pragma unroll
        for (int j = 0; j < keys; ++j) {
            raw[j] = compact[int64_t(code[j]) * WARP_SIZE + lane];
        }
    } else {
#pragma unroll
        for (int j = 0; j < keys; ++j) {
            const int slot = code[j];
            if (uint32_t(slot) < uint32_t(n_slot)) {
                raw[j] = compact[int64_t(slot) * WARP_SIZE + lane];
            } else {
                const int cell = first + j < n_pool ? cells[first + j] : -1;
                raw[j] = make_uint2(0, 0);
                if (uint32_t(cell) < uint32_t(n_cells)) {
                    raw[j] = reinterpret_cast<const uint2 *>(table + int64_t(cell) * nbk1)[lane];
                }
                const int64_t copy = -2 - int64_t(slot);
                if (copy >= 0 && copy < n_slot) {
                    compact[copy * WARP_SIZE + lane] = raw[j];
                }
            }
        }
    }

    float4 k[keys];
#pragma unroll
    for (int j = 0; j < keys; ++j) {
        const float2 lo = __half22float2(__builtin_bit_cast(half2, raw[j].x));
        const float2 hi = __half22float2(__builtin_bit_cast(half2, raw[j].y));
        k[j] = make_float4(lo.x, lo.y, hi.x, hi.y);
    }
    float score[keys] = {};
#pragma unroll
    for (int h = 0; h < 4; ++h) {
        const float4 x = reinterpret_cast<const float4 *>(reinterpret_cast<const char *>(q) + h * nbq1)[lane];
#pragma unroll
        for (int j = 0; j < keys; ++j) {
            float dot = 0.0f;
            ggml_cuda_mad(dot, x.x, k[j].x);
            ggml_cuda_mad(dot, x.y, k[j].y);
            ggml_cuda_mad(dot, x.z, k[j].z);
            ggml_cuda_mad(dot, x.w, k[j].w);
            const float sum = qsa_dpp_reduce_sum32(dot);
            if (lane == 0) {
                score[j] += (sum > 0.0f ? sum : 0.0f) * weights[h];
            }
        }
    }
    int visible[2] = {}, nonfinite[2] = {};
    if (lane == 0) {
#pragma unroll
        for (int j = 0; j < keys; ++j) {
            if (first + j < n_pool) {
                const float m = qsa_mask_val(mask, true, first + j);
                const float s = qsa_mask_join(score[j], m);
                dst[first + j] = s;
                if (m != -INFINITY) {
                    const int from_slot = code[j] >= 0;
                    visible[from_slot]++;
                    nonfinite[from_slot] += ggml_cuda_nonfinite(s);
                }
            }
        }
    }
    ggml_cuda_score_check_add(checks_cold, visible[0], nonfinite[0]);
    ggml_cuda_score_check_add(checks_warm, visible[1], nonfinite[1]);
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
        const size_t nbm1,
        unsigned long long * checks_cold,
        unsigned long long * checks_warm) {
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

    // score checks by the key source: [0] the indexer cache (code < 0), [1] the compact copy (code >= 0)
    int n_visible[2]   = { 0, 0 };
    int n_nonfinite[2] = { 0, 0 };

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
                        const float s = qsa_mask_join(score, m_val);
                        dst_row[p] = s;
                        if (m_val != -INFINITY) {
                            const int     j    = i_lane >> 3;
                            const int32_t cj   = j == 0 ? code[0] : j == 1 ? code[1] : j == 2 ? code[2] : code[3];
                            const int     warm = cj >= 0;
                            n_visible[warm]++;
                            n_nonfinite[warm] += ggml_cuda_nonfinite(s);
                        }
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
                            const float m_val = qsa_mask_val(m_row, range_mask, int(i_kv));
                            const float s     = qsa_mask_join(score_k[j], m_val);
                            dst_row[i_kv] = s;
                            if (m_val != -INFINITY) {
                                const int warm = code[j] >= 0;
                                n_visible[warm]++;
                                n_nonfinite[warm] += ggml_cuda_nonfinite(s);
                            }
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
    ggml_cuda_score_check_add(checks_cold, n_visible[0], n_nonfinite[0]);
    ggml_cuda_score_check_add(checks_warm, n_visible[1], n_nonfinite[1]);
}

// Four queries, four heads and a range mask. Rotate logical lanes so XOR 16,8,4,2,1 becomes physical XOR 8,4,2,1,16.
// Each half-wave keeps one token of a pair. Only the last reduction crosses the half-wave boundary.
template <int WARPS_PER_BLOCK>
static __global__ void __launch_bounds__(WARPS_PER_BLOCK * WARP_SIZE) qwen4_qsa_indexer_kcmp_rot(
        const float   * __restrict__ Q,
        const char    * __restrict__ K_table,
        const int32_t * __restrict__ pool_cells,
        const int32_t * __restrict__ pool_slot,
        int32_t       *              cmp_qs,
        half          *              cmp_d,
        const float   * __restrict__ W,
        const char    * __restrict__ M,
        float         * __restrict__ dst,
        const int heads,
        const int tokens,
        const int n_pool,
        const int n_cells,
        const bool range,
        const size_t nb1,
        const size_t nbq1, const size_t nbq2,
        const size_t nbk1,
        const size_t nbw1,
        const size_t nbm1,
        unsigned long long * checks_cold,
        unsigned long long * checks_warm) {
    (void) heads;
    (void) tokens;
    (void) range;
    (void) nbm1;
    const int     i_warp   = __builtin_amdgcn_readfirstlane(threadIdx.y);
    const int     lane     = threadIdx.x;
    const int     i_lane   = ((lane & 15) << 1) | (lane >> 4);
    const int64_t n_chunk  = (int64_t(n_pool) + 3) / 4;
    const int64_t stride   = int64_t(gridDim.x) * WARPS_PER_BLOCK;
    const bool    slot_vec = (reinterpret_cast<uintptr_t>(pool_slot) % sizeof(int4)) == 0;
    int64_t c = int64_t(blockIdx.x) * WARPS_PER_BLOCK + i_warp;
    if (c >= n_chunk) {
        return;
    }

    const int half_wave = lane >> 4;
    float w[2][4];
    int2 ranges[2];
    float4 q[4][4];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int token = 2 * i + half_wave;
        ranges[i] = *reinterpret_cast<const int2 *>(M + token * nbm1);
#pragma unroll
        for (int h = 0; h < 4; ++h) {
            w[i][h] = reinterpret_cast<const float *>(reinterpret_cast<const char *>(W) + token * nbw1)[h];
        }
    }
#pragma unroll
    for (int t = 0; t < 4; ++t) {
        const char * row = reinterpret_cast<const char *>(Q) + (t ^ half_wave) * nbq2;
#pragma unroll
        for (int h = 0; h < 4; ++h) {
            q[t][h] = reinterpret_cast<const float4 *>(row + (h ^ (lane & 3)) * nbq1)[i_lane];
        }
    }

    int n_visible[2] = {};
    int n_nonfinite[2] = {};
    int32_t code[4], code_nxt[4];
    bool grp     = kcmp_codes(code,     pool_slot, 4 * c,            n_pool, slot_vec);
    bool grp_nxt = kcmp_codes(code_nxt, pool_slot, 4 * (c + stride), n_pool, slot_vec);
    // As in kcmp, use read-only Q for dummy prefetches. A different warp may be writing a slot.
    const int32_t * q_as_qs = reinterpret_cast<const int32_t *>(Q);
    const half    * q_as_d  = reinterpret_cast<const half *>(Q);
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
            // Apply the key XOR to the packed bytes and their scales before widening.
            const bool lo = (i_lane & 8) != 0;
            const bool hi = (i_lane & 16) != 0;
            const uint32_t x = lo ? qs_cur.y : qs_cur.x;
            const uint32_t y = lo ? qs_cur.x : qs_cur.y;
            const uint32_t z = lo ? qs_cur.w : qs_cur.z;
            const uint32_t last = lo ? qs_cur.z : qs_cur.w;
            qs_cur = make_uint4(hi ? z : x, hi ? last : y, hi ? x : z, hi ? y : last);
            const uint32_t a = hi ? d_cur.y : d_cur.x;
            const uint32_t b = hi ? d_cur.x : d_cur.y;
            d_cur.x = lo ? ((a << 16) | (a >> 16)) : a;
            d_cur.y = lo ? ((b << 16) | (b >> 16)) : b;
            k[0] = kcmp_deq(qs_cur.x, __ushort_as_half(uint16_t(d_cur.x & 0xffff)));
            k[1] = kcmp_deq(qs_cur.y, __ushort_as_half(uint16_t(d_cur.x >> 16)));
            k[2] = kcmp_deq(qs_cur.z, __ushort_as_half(uint16_t(d_cur.y & 0xffff)));
            k[3] = kcmp_deq(qs_cur.w, __ushort_as_half(uint16_t(d_cur.y >> 16)));
        } else {
            kcmp_keys_slow(k, code, i0, K_table, pool_cells, cmp_qs, cmp_d, n_pool, n_cells, nbk1, i_lane);
            auto pick = [](bool take, float4 a, float4 b) {
                return make_float4(take ? a.x : b.x, take ? a.y : b.y, take ? a.z : b.z, take ? a.w : b.w);
            };
#pragma unroll
            for (int j = 0; j < 4; j += 2) {
                const float4 a = k[j];
                k[j]     = pick(i_lane & 8, k[j + 1], a);
                k[j + 1] = pick(i_lane & 8, a, k[j + 1]);
            }
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const float4 a = k[j];
                k[j]     = pick(i_lane & 16, k[j + 2], a);
                k[j + 2] = pick(i_lane & 16, a, k[j + 2]);
            }
        }

        // Physical lane 4*j + h within a half holds head h of key j after the butterfly.
        const int key = i_lane >> 3;
        const int64_t i_kv = i0 + key;
        const int32_t cj = key == 0 ? code[0] : key == 1 ? code[1] : key == 2 ? code[2] : code[3];
        const int warm = cj >= 0;
#pragma unroll
        for (int t = 0; t < 4; t += 2) {
            float part[2];
#pragma unroll
            for (int u = 0; u < 2; ++u) {
                float v[16];
#pragma unroll
                for (int h = 0; h < 4; ++h) {
                    const float4 qh = q[t + u][h];
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        float qk = 0.0f;
                        ggml_cuda_mad(qk, qh.x, k[j].x);
                        ggml_cuda_mad(qk, qh.y, k[j].y);
                        ggml_cuda_mad(qk, qh.z, k[j].z);
                        ggml_cuda_mad(qk, qh.w, k[j].w);
                        v[4 * j + h] = qk;
                    }
                }
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    v[j] += kcmp_xor_lane<8>(v[j + 8]);
                }
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    v[j] += kcmp_xor_lane<4>(v[j + 4]);
                }
                v[0] += kcmp_xor_lane<2>(v[2]);
                v[1] += kcmp_xor_lane<2>(v[3]);
                v[0] += kcmp_xor_lane<1>(v[1]);
                part[u] = v[0];
            }
            const int token = t + half_wave;
            float sum = part[0] + kcmp_xor_lane<16>(part[1]);
            sum = (sum > 0.0f) ? sum : 0.0f;
            const float s1 = kcmp_row_shl<1>(sum);
            const float s2 = kcmp_row_shl<2>(sum);
            const float s3 = kcmp_row_shl<3>(sum);
            if ((lane & 3) == 0 && i_kv < n_pool) {
                const float * wh = w[t >> 1];
                float score = 0.0f;
                score += sum * wh[0];
                score += s1 * wh[1];
                score += s2 * wh[2];
                score += s3 * wh[3];
                const int2 pr = ranges[t >> 1];
                const float m_val = i_kv >= pr.x && i_kv < pr.x + pr.y ? 0.0f : -INFINITY;
                const float s = qsa_mask_join(score, m_val);
                reinterpret_cast<float *>(reinterpret_cast<char *>(dst) + token * nb1)[i_kv] = s;
                if (m_val != -INFINITY) {
                    n_visible[warm]++;
                    n_nonfinite[warm] += ggml_cuda_nonfinite(s);
                }
            }
        }

        grp = grp_nxt;
        grp_nxt = grp_nn;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            code[j] = code_nxt[j];
            code_nxt[j] = code_nn[j];
        }
        qs_cur = qs_nxt;
        d_cur = d_nxt;
    }
    ggml_cuda_score_check_add(checks_cold, n_visible[0], n_nonfinite[0]);
    ggml_cuda_score_check_add(checks_warm, n_visible[1], n_nonfinite[1]);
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
        const size_t nbm1, const size_t nbm3,
        unsigned long long * checks) {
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
    int n_visible   = 0;
    int n_nonfinite = 0;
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
                    const float m_val = qsa_mask_val(m_row, range_mask, i_kv);
                    const float s     = qsa_mask_join(score[tn][tm].x[l], m_val);
                    dst_row[i_kv] = s;
                    if (m_val != -INFINITY) {
                        n_visible++;
                        n_nonfinite += ggml_cuda_nonfinite(s);
                    }
                }
            }
        }
    }
    ggml_cuda_score_check_add(checks, n_visible, n_nonfinite);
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
        const size_t nbm1, const size_t nbm3,
        unsigned long long * checks_vec, unsigned long long * checks_wmma) {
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
            nb1, nb3, nbq1, nbq2, nbq3, nbk1, nbw1, nbw3, nbm1, nbm3, checks_vec);
    } else if (n_batch < 48) {
        constexpr int BM = 32, BN = 64, WM = 2, WN = 2;
        const dim3 block(32, WM * WN);
        const dim3 grid((n_pool + BN - 1) / BN, (n_batch + BM - 1) / BM, n_stream);
        ggml_cuda_kernel_launch(qwen4_qsa_indexer_wmma<BM, BN, WM, WN, TYPE_K>,
            ggml_cuda_kernel_launch_params(grid, block, 0, stream),
            q_d, k_d, cells_d, w_d, m_d, dst_d,
            n_head, n_batch, n_pool, n_cells, nem3, range_mask,
            nb1, nb3, nbq1, nbq2, nbq3, nbk1, nbw1, nbw3, nbm1, nbm3, checks_wmma);
    } else {
        constexpr int BM = 64, BN = 128, WM = 2, WN = 4;
        const dim3 block(32, WM * WN);
        const dim3 grid((n_pool + BN - 1) / BN, (n_batch + BM - 1) / BM, n_stream);
        ggml_cuda_kernel_launch(qwen4_qsa_indexer_wmma<BM, BN, WM, WN, TYPE_K>,
            ggml_cuda_kernel_launch_params(grid, block, 0, stream),
            q_d, k_d, cells_d, w_d, m_d, dst_d,
            n_head, n_batch, n_pool, n_cells, nem3, range_mask,
            nb1, nb3, nbq1, nbq2, nbq3, nbk1, nbw1, nbw3, nbm1, nbm3, checks_wmma);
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
                k_table->nb[1], weights->nb[1], weights->nb[3], pool_mask->nb[1], pool_mask->nb[3],
                ctx.score_check_kind(GGML_CUDA_SCORE_CHECK_QSA_VEC), ctx.score_check_kind(GGML_CUDA_SCORE_CHECK_QSA_WMMA));
            break;
        case GGML_TYPE_F16:
            launch_typed<GGML_TYPE_F16>(stream, q_d, k_d, cells_d, w_d, m_d, dst_d,
                n_head, n_batch, n_pool, n_cells, n_stream, nem3, range_mask,
                dst->nb[1], dst->nb[3], q->nb[1], q->nb[2], q->nb[3],
                k_table->nb[1], weights->nb[1], weights->nb[3], pool_mask->nb[1], pool_mask->nb[3],
                ctx.score_check_kind(GGML_CUDA_SCORE_CHECK_QSA_VEC), ctx.score_check_kind(GGML_CUDA_SCORE_CHECK_QSA_WMMA));
            break;
        case GGML_TYPE_BF16:
            launch_typed<GGML_TYPE_BF16>(stream, q_d, k_d, cells_d, w_d, m_d, dst_d,
                n_head, n_batch, n_pool, n_cells, n_stream, nem3, range_mask,
                dst->nb[1], dst->nb[3], q->nb[1], q->nb[2], q->nb[3],
                k_table->nb[1], weights->nb[1], weights->nb[3], pool_mask->nb[1], pool_mask->nb[3],
                ctx.score_check_kind(GGML_CUDA_SCORE_CHECK_QSA_VEC), ctx.score_check_kind(GGML_CUDA_SCORE_CHECK_QSA_WMMA));
            break;
        case GGML_TYPE_F32:
            launch_typed<GGML_TYPE_F32>(stream, q_d, k_d, cells_d, w_d, m_d, dst_d,
                n_head, n_batch, n_pool, n_cells, n_stream, nem3, range_mask,
                dst->nb[1], dst->nb[3], q->nb[1], q->nb[2], q->nb[3],
                k_table->nb[1], weights->nb[1], weights->nb[3], pool_mask->nb[1], pool_mask->nb[3],
                ctx.score_check_kind(GGML_CUDA_SCORE_CHECK_QSA_VEC), ctx.score_check_kind(GGML_CUDA_SCORE_CHECK_QSA_WMMA));
            break;
        default:
            GGML_ABORT("unsupported k_table type in qwen4_qsa_indexer_launch");
    }
    CUDA_CHECK(cudaGetLastError());
}

bool qwen4_qsa_indexer_kcmp_supported(int device, const ggml_tensor * dst) {
    // The identity check includes the table shapes and the F16 T1/H4/range guard.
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
    if (k_table->type == GGML_TYPE_F16) {
        // A view can have a valid row stride but an unaligned first row, even before allocation.
        auto aligned = [](const ggml_tensor * t, size_t bytes) {
            return (t->data ? reinterpret_cast<uintptr_t>(t->data) : t->view_offs) % bytes == 0;
        };
        return ggml_kperf_on(GGML_KPERF_QWEN4_QSA_KCOMPACT_F16) && cmp_qs->type == GGML_TYPE_F16 &&
               q->nb[1] % 16 == 0 && k_table->nb[1] % sizeof(uint2) == 0 &&
               aligned(q, sizeof(float4)) && aligned(pool_mask, sizeof(int2)) &&
               aligned(cmp_qs, sizeof(uint2)) && aligned(k_table, sizeof(uint2));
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
    if (k_table->type == GGML_TYPE_F16) {
        GGML_ASSERT(n_batch == 1 && n_head == 4 && range_mask && q->nb[1] % 16 == 0);
        GGML_ASSERT(reinterpret_cast<uintptr_t>(pool_mask->data) % 8 == 0);
        GGML_ASSERT(reinterpret_cast<uintptr_t>(k_table->data) % sizeof(uint2) == 0 && k_table->nb[1] % sizeof(uint2) == 0);
        GGML_ASSERT(reinterpret_cast<uintptr_t>(cmp_qs->data) % sizeof(uint2) == 0);
        if (ggml_kperf_trace(GGML_KPERF_QWEN4_QSA_KCOMPACT)) {
            GGML_LOG_INFO("QWEN4_QSA_KCMP_F16_HIT T=1 H=4 pool=%d slots=%lld range=1\n", n_pool, (long long) cmp_qs->ne[1]);
        }
        constexpr int warps = 8;
        const dim3 grid((int64_t(n_pool) + 4 * warps - 1) / (4 * warps), 1, 1);
        const dim3 block(WARP_SIZE, warps);
        ggml_cuda_kernel_launch(qwen4_qsa_indexer_kcmp_f16,
            ggml_cuda_kernel_launch_params(grid, block, 0, ctx.stream()),
            reinterpret_cast<const float *>(q->data), reinterpret_cast<const char *>(k_table->data),
            reinterpret_cast<const int32_t *>(pool_cells->data), reinterpret_cast<const float *>(weights->data),
            reinterpret_cast<const char *>(pool_mask->data), reinterpret_cast<uint2 *>(cmp_qs->data),
            reinterpret_cast<const int32_t *>(dst->src[6]->data), reinterpret_cast<float *>(dst->data),
            n_pool, n_cells, int(cmp_qs->ne[1]), q->nb[1], k_table->nb[1],
            ctx.score_check_kind(GGML_CUDA_SCORE_CHECK_QSA_KCMP_COLD), ctx.score_check_kind(GGML_CUDA_SCORE_CHECK_QSA_KCMP_WARM));
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    GGML_ASSERT((reinterpret_cast<uintptr_t>(k_table->data) % 2) == 0);
    GGML_ASSERT((reinterpret_cast<uintptr_t>(cmp_qs->data) % 16) == 0);
    GGML_ASSERT((reinterpret_cast<uintptr_t>(cmp_d->data) % 8) == 0);
    GGML_ASSERT(!range_mask || (reinterpret_cast<uintptr_t>(pool_mask->data) % 8) == 0);

    // one warp per chunk of 4 pools, at most the blocks that are resident at once; the warps loop over the other chunks
    // (780M scan, n_pool 6400 .. 126976: within 2% of the best grid of 2 .. 32 blocks per CU)
    constexpr int WARPS = 8;
    const bool four = n_batch == 4 && n_head == 4 && range_mask;
    auto kernel = four ? qwen4_qsa_indexer_kcmp_rot<WARPS> : qwen4_qsa_indexer_kcmp<WARPS>;
    int max_blocks_per_sm = 1;
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&max_blocks_per_sm, kernel, WARPS * WARP_SIZE, 0));
    const int64_t n_chunk  = (int64_t(n_pool) + 3) / 4;
    const int64_t n_blocks = std::min<int64_t>((n_chunk + WARPS - 1) / WARPS,
                                               int64_t(std::max(max_blocks_per_sm, 1)) * ggml_cuda_info().devices[ctx.device].nsm);

    if (ggml_kperf_trace(GGML_KPERF_QWEN4_QSA_KCOMPACT)) {
        GGML_LOG_INFO("QWEN4_QSA_KCMP_HIT %s T=%d H=%d pool=%d slots=%lld range=%d blocks=%lld (%d per SM)\n",
            dst->name, n_batch, n_head, n_pool, (long long) cmp_qs->ne[1], int(range_mask), (long long) n_blocks, max_blocks_per_sm);
    }

    const dim3 block(WARP_SIZE, WARPS);
    const dim3 grid(unsigned(n_blocks), 1, 1);
    ggml_cuda_kernel_launch(kernel,
        ggml_cuda_kernel_launch_params(grid, block, 0, ctx.stream()),
        reinterpret_cast<const float *>(q->data), reinterpret_cast<const char *>(k_table->data),
        reinterpret_cast<const int32_t *>(pool_cells->data), reinterpret_cast<const int32_t *>(pool_slot->data),
        reinterpret_cast<int32_t *>(cmp_qs->data), reinterpret_cast<half *>(cmp_d->data),
        reinterpret_cast<const float *>(weights->data), reinterpret_cast<const char *>(pool_mask->data),
        reinterpret_cast<float *>(dst->data),
        n_head, n_batch, n_pool, n_cells, range_mask,
        dst->nb[1], q->nb[1], q->nb[2], k_table->nb[1], weights->nb[1], pool_mask->nb[1],
        ctx.score_check_kind(GGML_CUDA_SCORE_CHECK_QSA_KCMP_COLD), ctx.score_check_kind(GGML_CUDA_SCORE_CHECK_QSA_KCMP_WARM));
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
    return qsa_mask_join(score, m_val);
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
            atomicOr(&fallback_tok[row], 1);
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
        const size_t nbm1, const size_t nbm3,
        half          * __restrict__ gmax,     // optional: [n_rows, g_stride] max of each QSA_GM stored scores
        const int g_stride) {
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
                atomicOr(global_k_overflow, 1);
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
                        atomicOr(&sh_tile_active, 1);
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
                            atomicOr(&fallback_tok[row], 1);
                        }
                        const float sf = qsa_mask_join(score[tn][tm].x[l], mv);
                        if (sf != -INFINITY && !(fabsf(sf) <= 65504.0f)) {
                            atomicOr(&fallback_tok[row], 1);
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
        if (gmax != nullptr) {
            // qwen4.qsa_topk_stream2: max of each QSA_GM stored scores (after mask and overflow substitution, -inf if empty)
            static_assert(BN % QSA_GM == 0, "group maxima need BN % QSA_GM == 0");
            constexpr int BN_G = BN / QSA_GM;
            for (int i = tid; i < BM * BN_G; i += THREADS_PER_BLOCK) {
                const int t_loc   = i / BN_G;
                const int gi      = i - t_loc * BN_G;
                const int i_batch = start_batch + t_loc;
                const int i_kv    = start_kv + gi * QSA_GM;
                if (i_batch < n_batch && i_kv < s_stride) {
                    float m = -INFINITY;
#pragma unroll
                    for (int j = 0; j < QSA_GM; ++j) {
                        m = fmaxf(m, __half2float(q_shared[t_loc][gi * QSA_GM + j]));
                    }
                    const int row = i_stream * n_batch + i_batch;
                    gmax[size_t(row) * g_stride + i_kv / QSA_GM] = __float2half(m);
                }
            }
        }
        __syncthreads();
    }
}

// trace_stats slots: [0..5] sum_band, max_band, fast_exit, fb_rows, cand_ovf, sum_merges; then the trace-only split:
// wall clock ticks of thread 0 per phase (summed over rows) and the P-A counts of qwen4.qsa_topk_stream2
enum {
    QSA_TK_ST_T_SEED = 6, QSA_TK_ST_T_SCAN, QSA_TK_ST_T_FLUSH, QSA_TK_ST_T_BAND, QSA_TK_ST_T_REFINE, QSA_TK_ST_T_SORT,
    QSA_TK_ST_PA_ROWS, QSA_TK_ST_PA_OVF, QSA_TK_ST_PA_FEW, QSA_TK_ST_PA_CAND, QSA_TK_ST_PA_GROUPS,
    QSA_TK_ST_T_PA1, QSA_TK_ST_T_PA2, QSA_TK_ST_T_PA3, QSA_TK_ST_T_PA4, QSA_TK_ST_T_PA,
    QSA_TK_ST_PA_GOVF, // the PA_OVF rows with more groups than glist holds: no pass 4, no candidates counted
    QSA_TK_ST_PA_SPAN, QSA_TK_ST_PA_VALUE,
    QSA_TK_ST_COUNT,
};
constexpr size_t QSA_TK_CTRL_BYTES = 256;
static_assert((4 + QSA_TK_ST_COUNT)*sizeof(uint32_t) <= QSA_TK_CTRL_BYTES, "top-k counters exceed the workspace control block");

// adds the wall clock ticks since t_ph to trace_stats[slot] (trace only, thread 0)
static __device__ __forceinline__ void qsa_phase_clock(uint32_t * trace_stats, long long & t_ph, const int slot) {
    const long long t = wall_clock64();
    atomicAdd(&trace_stats[slot], uint32_t(t - t_ph));
    t_ph = t;
}

// The 64 values [64*hk, 64*hk + 64) of a pooled key as qsa_load_k_tile_h2 gives them for c4 = 16*hk .. 16*hk + 15,
// with all loads issued before the first use (Q8_0: 2 scales and 16 unaligned 32-bit loads).
template <ggml_type TYPE_K>
static __device__ __forceinline__ void qsa_load_k_half_h2(
        const char * __restrict__ K_table,
        const int32_t cell,
        const int     n_cells,
        const size_t  nbk1,
        const int     hk,
        half2       * kh) {
    if constexpr (TYPE_K == GGML_TYPE_Q8_0) {
        if (cell >= 0 && cell < n_cells) {
            const block_q8_0 * blk = reinterpret_cast<const block_q8_0 *>(K_table + int64_t(cell) * nbk1) + 2 * hk;
            half     dh[2];
            uint32_t q4[16];
#pragma unroll
            for (int b = 0; b < 2; ++b) {
                dh[b] = blk[b].d;
#pragma unroll
                for (int c = 0; c < 8; ++c) {
                    __builtin_memcpy(&q4[b * 8 + c], reinterpret_cast<const char *>(blk[b].qs) + c * 4, sizeof(uint32_t));
                }
            }
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                const float  d  = __half2float(dh[j >> 3]);
                const int8_t q0 = int8_t(q4[j]);
                const int8_t q1 = int8_t(q4[j] >> 8);
                const int8_t q2 = int8_t(q4[j] >> 16);
                const int8_t q3 = int8_t(q4[j] >> 24);
                kh[2 * j + 0] = make_half2(d * q0, d * q1);
                kh[2 * j + 1] = make_half2(d * q2, d * q3);
            }
        } else {
#pragma unroll
            for (int j = 0; j < 32; ++j) {
                kh[j] = make_half2(0.0f, 0.0f);
            }
        }
    } else {
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            qsa_load_k_tile_h2<TYPE_K>(K_table, cell, n_cells, nbk1, 16 * hk + j, kh[2 * j + 0], kh[2 * j + 1]);
        }
    }
}

// a global pointer that is the same for all lanes, as a value of scalar registers the compiler cannot take apart (as
// mmq_dense_pipe_sbase): a lane offset is added in the store (scalar base + 32-bit vector offset), the address space stays global
static __device__ __forceinline__ char * qsa_sbase_global(char * p) {
    uint64_t u = (uint64_t) p;
    asm volatile("" : "+s"(u));
    return (char *) (__attribute__((address_space(1))) char *) u;
}

// two F16 values in one register (low half: element 0), for v_pk_max_f16
typedef _Float16 qsa_h2v __attribute__((ext_vector_type(2)));

// v of lane ^ O (O = 1, 2, 4: DPP row_xmask)
template <int O>
static __device__ __forceinline__ qsa_h2v qsa_xor_lane_h2v(const qsa_h2v v) {
    return __builtin_bit_cast(qsa_h2v, kcmp_xor_lane<O>(__builtin_bit_cast(float, v)));
}

static __device__ __forceinline__ half2 qsa_xor16_h2(const half2 v) {
    float f;
    __builtin_memcpy(&f, &v, sizeof(f));
    f = kcmp_xor_lane<16>(f);
    half2 r;
    __builtin_memcpy(&r, &f, sizeof(r));
    return r;
}

// Stage 2 with qwen4.qsa_coarse_v3: the scorer of qwen4_qsa_indexer_wmma_cert_v2 with the keys in registers.
// 8 warps x 32 pools per block; a warp keeps the B fragments of its 32 pools (128 VGPRs) for all tokens.
// Tokens go in steps of 16: Q (4 heads), W and the ranges of the next step go through a 2-stage LDS ring, one barrier per step.
// PAIR: lane j holds keys 2*j and 2*j+1 instead of j and j+16. The first level of the group maximum is local to the lane.
// Each output has the operations of cert_v2: the same F16 keys and norm chains, WMMA chains (A = Q, B = K, et = 0..7 from 0),
// head sum in order h = 0..3 and epilogue. Only the range-mask skip differs (steps of 16 tokens x 256 pools): skipped entries
// are outside the range of their token, which stage 3 does not read.
// RANGE: compact I32 range mask (else dense F16). STORE = false: no epilogue (test hook only: the ceiling of the WMMA part,
// outputs not valid).
// FAST (qwen4.qsa_coarse_epi, RANGE only, needs n_pool <= 2^26): a step whose 16 tokens are all < n_batch and whose ranges all
// cover the 256 pools of the block (all < n_pool) stores with a short epilogue, see the comment there; any other step, and a
// step in which a score is not finite or above 65504, takes the cert_v2 epilogue below.
// GMAX2 (qwen4.qsa_coarse_gmax2, with FAST): in the short epilogue the group maxima of the two 16-pool tiles of a lane are one
// half2 max tree (v_pk_max_f16 over lanes xor 1, 2, 4, the same operand order) instead of two F32 trees on the converted halves.
// HLOOP (qwen4.qsa_coarse_hloop, with GMAX2): fewer VALU in the head loop, the same scores. The relu is one v_max_i32 on the bits of
// the WMMA score: every WMMA input is a finite F16 (qsa_f32_to_f16_ftz gives 0 for NaN, Inf and |x| > 65504, padding is 0), so a
// score is finite (|score| <= 128 * 65504^2), and for a non-NaN x, max(bits(x), 0) as int32 is bits(x > 0 ? x : 0), also for -0 and
// subnormals. The Q rows of the ring have 17 chunks instead of 16 with an XOR swizzle: one address per head, immediate offsets.
template <ggml_type TYPE_K, bool RANGE, bool STORE, bool FAST = false, bool GMAX2 = false, bool HLOOP = false, bool PAIR = false>
__launch_bounds__(256, 1)
static __global__ void qwen4_qsa_indexer_wmma_cert_v3(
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
        const size_t nbm1, const size_t nbm3,
        half          * __restrict__ gmax,     // optional: [n_rows, g_stride] max of each QSA_GM stored scores
        const int g_stride) {
#if defined(AMD_WMMA_256B_AVAILABLE)
    constexpr int MMA_DIM = 16;
    constexpr int NWARPS  = 8;
    constexpr int TN      = 2;                      // 16-pool tiles per warp
    constexpr int BN      = NWARPS * TN * MMA_DIM;  // 256 pools per block
    constexpr int TS      = 16;                     // tokens per step
    constexpr int N_ET    = QSA_IDX_EMBD / MMA_DIM;
    constexpr int N_C16   = QSA_IDX_EMBD / 8;       // 16 B chunks per head row

    using tile_qk = ggml_cuda_mma::tile<MMA_DIM, MMA_DIM, float, ggml_cuda_mma::DATA_LAYOUT_J_MAJOR>;
    constexpr ggml_cuda_mma::data_layout input_layout = ggml_cuda_mma::get_input_data_layout();
    using tile_ab = ggml_cuda_mma::tile<MMA_DIM, MMA_DIM / 2, half2, input_layout>;
    static_assert(tile_ab::ne == 8 && tile_qk::ne == 8, "RDNA3 WMMA layout: 16 halves of one row per lane, 8 floats of one column");
    static_assert(TS * 4 * N_C16 == 4 * NWARPS * WARP_SIZE, "4 int4 of Q per thread and step");
    static_assert(QSA_GM == 8 && MMA_DIM % QSA_GM == 0, "eight keys per group maximum");
    static_assert(!HLOOP || GMAX2, "qwen4.qsa_coarse_hloop is an instance of qwen4.qsa_coarse_gmax2");
    static_assert(!PAIR || (TYPE_K == GGML_TYPE_Q8_0 && HLOOP && GMAX2 && FAST && STORE && RANGE), "paired HLOOP only");
    constexpr int KEYS_PER_LANE = PAIR ? TN : 1;
    constexpr int GROUP_LANES = QSA_GM / KEYS_PER_LANE;
    constexpr int QROW = HLOOP ? N_C16 + 1 : N_C16; // 16 B chunks per Q row of the ring
    GGML_UNUSED(range_mask); // RANGE

    const int i_lane   = threadIdx.x;
    const int i_warp   = threadIdx.y;
    const int tid      = i_warp * WARP_SIZE + i_lane;
    const int lrow     = i_lane % 16;  // pool row of B, token row of A
    const int hk       = i_lane / 16;  // half of the key this lane loads; parity of the output tokens
    const int start_kv = blockIdx.x * BN;
    const int i_stream = blockIdx.z;

    // [stage][h][token][chunk]; chunk c of token t at c ^ t (HLOOP: rows of 17 chunks); the 16 lanes of an A load read 16 different bank groups
    __shared__ int4  q_ring[2][4 * TS * QROW];
    __shared__ __align__(16) float w_ring[2][4 * TS];  // [stage][h][8 * (t & 1) + t / 2]: the 8 tokens of a lane are contiguous
    __shared__ int2  pr_ring[2][TS];     // [stage][8 * (t & 1) + t / 2]
    __shared__ int   act_ring[2];
    __shared__ int   full_ring[2];       // FAST: 1 when the 16 tokens of the step are < n_batch and their ranges cover the block

    // Phase 1: the keys of the 32 pools of the warp into B fragments + k_norm + k_max_norms (cert_v2 arithmetic).
    tile_ab Bk[TN][N_ET];
    {
        float local_max_n = 0.0f;
        float local_max_e = 0.0f;
        bool  local_bad   = false;
#pragma unroll
        for (int tn = 0; tn < TN; ++tn) {
            const int     i_kv = start_kv + i_warp * (TN * MMA_DIM) + (PAIR ? TN * lrow + tn : tn * MMA_DIM + lrow);
            const int32_t cell = (i_kv < n_pool) ? pool_cells[i_kv] : -1;
            half2 kv[32];
            qsa_load_k_half_h2<TYPE_K>(K_table, cell, n_cells, nbk1, hk, kv);

            float n_sq = 0.0f;
            float e_sq = 0.0f;
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                const float2 fl = __half22float2(kv[2 * j + 0]);
                const float2 fh = __half22float2(kv[2 * j + 1]);
                half  h0, h1, h2s, h3;
                float r0, r1, r2, r3;
                // HLOOP needs these halves finite (and Q_packed, from the same function): its relu is exact only for scores that are
                // not NaN. A faster key load (e.g. F16 keys stored as they are) must not skip this conversion.
                qsa_f32_to_f16_ftz(fl.x, h0,  r0, local_bad);
                qsa_f32_to_f16_ftz(fl.y, h1,  r1, local_bad);
                qsa_f32_to_f16_ftz(fh.x, h2s, r2, local_bad);
                qsa_f32_to_f16_ftz(fh.y, h3,  r3, local_bad);
                kv[2 * j + 0] = make_half2(h0,  h1);
                kv[2 * j + 1] = make_half2(h2s, h3);

                if (i_stream == 0 && cell >= 0 && cell < n_cells) {
                    n_sq = fmaf(fl.x, fl.x, fmaf(fl.y, fl.y, fmaf(fh.x, fh.x, fmaf(fh.y, fh.y, n_sq))));
                    e_sq = fmaf(r0,   r0,   fmaf(r1,   r1,   fmaf(r2,   r2,   fmaf(r3,   r3,   e_sq))));
                }
            }

            // lanes l and l + 16 hold the two halves of one key: half2 p of the key is kv[p - 32*hk] of lane hk
#pragma unroll
            for (int p = 0; p < 32; ++p) {
                const half2 other = qsa_xor16_h2(kv[p]);
                Bk[tn][p / 8 + 0].x[p % 8] = hk == 0 ? kv[p] : other;
                Bk[tn][p / 8 + 4].x[p % 8] = hk == 0 ? other : kv[p];
            }

            if (i_stream == 0) {
                n_sq += kcmp_xor_lane<16>(n_sq);
                e_sq += kcmp_xor_lane<16>(e_sq);
                if (hk == 0 && i_kv < n_pool) {
                    const float nk = sqrtf(n_sq);
                    const float ek = sqrtf(e_sq);
                    k_norm[i_kv] = make_float2(nk, ek);
                    local_max_n  = fmaxf(local_max_n, nk);
                    local_max_e  = fmaxf(local_max_e, ek);
                }
            }
        }
        if (i_stream == 0) {
            if (local_bad) {
                atomicOr(global_k_overflow, 1);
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

    // Phase 2: token steps. The loads of step s + 1 are in flight during the WMMAs of step s.
    const char * m_stream = M + (i_stream % nem3) * nbm3;
    const int64_t row0    = int64_t(i_stream) * n_batch;
    const int n_steps     = (n_batch + TS - 1) / TS;

    int4  q_pf[4];
    float w_pf   = 0.0f;
    int2  pr_pf  = make_int2(0, 0);
    bool  act_pf = false;
    bool  full_pf = false;

    auto fetch = [&](const int s) {
        const int t0 = s * TS;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int i       = tid + k * (NWARPS * WARP_SIZE);
            const int i_batch = t0 + (i >> 6);
            q_pf[k] = i_batch < n_batch
                ? reinterpret_cast<const int4 *>(Q_packed + (row0 + i_batch) * (4 * QSA_IDX_EMBD))[i & 63]
                : make_int4(0, 0, 0, 0);
        }
        if (tid < 4 * TS) {
            const int i_batch = t0 + (tid >> 2);
            w_pf = i_batch < n_batch ? W_packed[(row0 + i_batch) * 4 + (tid & 3)] : 0.0f;
        } else if (RANGE && i_warp == 2) {
            const int i_batch = t0 + i_lane;
            act_pf  = false;
            full_pf = i_lane >= TS; // lanes past the 16 tokens of the step do not count
            if (i_lane < TS && i_batch < n_batch) {
                pr_pf = *reinterpret_cast<const int2 *>(m_stream + i_batch * nbm1);
                const int64_t p0 = pr_pf.x;
                const int64_t p1 = int64_t(pr_pf.x) + (pr_pf.y > 0 ? int64_t(pr_pf.y) : 0);
                act_pf = p1 > start_kv && p0 < start_kv + BN;
                if constexpr (FAST) {
                    // the int sum pr.x + pr.y of the cert_v2 mask does not overflow, and every pool of the block is inside it
                    const int64_t p1s = int64_t(pr_pf.x) + int64_t(pr_pf.y);
                    full_pf = p0 <= start_kv && p1s >= int64_t(start_kv) + BN && p1s <= INT32_MAX;
                }
            } else {
                pr_pf = make_int2(0, 0);
            }
        }
    };
    auto stash = [&](const int st) {
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int i = tid + k * (NWARPS * WARP_SIZE);
            const int t = i >> 6;
            const int h = (i >> 4) & 3;
            const int c = i & 15;
            q_ring[st][(h * TS + t) * QROW + (HLOOP ? c : (c ^ t))] = q_pf[k];
        }
        if (tid < 4 * TS) {
            const int t = tid >> 2;
            w_ring[st][(tid & 3) * TS + 8 * (t & 1) + t / 2] = w_pf;
        } else if (RANGE && i_warp == 2) {
            if (i_lane < TS) {
                pr_ring[st][8 * (i_lane & 1) + i_lane / 2] = pr_pf;
            }
            const bool any_act = __ballot(act_pf) != 0;
            const bool all_full = FAST && __ballot(!full_pf) == 0;
            if (i_lane == 0) {
                act_ring[st] = any_act ? 1 : 0;
                if constexpr (FAST) {
                    full_ring[st] = all_full ? 1 : 0;
                }
            }
        }
    };

    fetch(0);
    stash(0);
    __syncthreads();

    for (int s = 0; s < n_steps; ++s) {
        const int  st       = s & 1;
        const bool has_next = s + 1 < n_steps;
        if (has_next) {
            fetch(s + 1);
        }

        if (!RANGE || act_ring[st] != 0) {
            tile_qk score[TN]; // zero-initialized
            // one head at a time: with the heads interleaved the B fragments do not fit in the registers
#pragma unroll 1
            for (int h = 0; h < 4; ++h) {
                const int4 * qa = q_ring[st] + (h * TS + lrow) * QROW;
                tile_qk qk[TN]; // zero-initialized
#pragma unroll
                for (int et = 0; et < N_ET; ++et) {
                    tile_ab Aq;
                    const int4 a_lo = qa[HLOOP ? 2 * et + 0 : (2 * et + 0) ^ lrow];
                    const int4 a_hi = qa[HLOOP ? 2 * et + 1 : (2 * et + 1) ^ lrow];
                    __builtin_memcpy(Aq.x + 0, &a_lo, sizeof(int4));
                    __builtin_memcpy(Aq.x + 4, &a_hi, sizeof(int4));
#pragma unroll
                    for (int tn = 0; tn < TN; ++tn) {
                        ggml_cuda_mma::mma(qk[tn], Aq, Bk[tn][et]);
                    }
                }

                const float4 w_lo = *reinterpret_cast<const float4 *>(&w_ring[st][h * TS + 8 * hk + 0]);
                const float4 w_hi = *reinterpret_cast<const float4 *>(&w_ring[st][h * TS + 8 * hk + 4]);
                const float  wv[8] = { w_lo.x, w_lo.y, w_lo.z, w_lo.w, w_hi.x, w_hi.y, w_hi.z, w_hi.w };
#pragma unroll
                for (int l = 0; l < tile_qk::ne; ++l) {
                    const float w_val = wv[l];
#pragma unroll
                    for (int tn = 0; tn < TN; ++tn) {
                        const float v = qk[tn].x[l];
                        const float r = HLOOP ? __int_as_float(max(__float_as_int(v), 0)) : (v > 0.0f ? v : 0.0f);
                        score[tn].x[l] += r * w_val;
                    }
                }
            }

            if constexpr (!STORE) {
                // keep all scores alive with one store that does not happen for finite scores
                float sum = 0.0f;
#pragma unroll
                for (int tn = 0; tn < TN; ++tn) {
#pragma unroll
                    for (int l = 0; l < tile_qk::ne; ++l) {
                        sum += score[tn].x[l];
                    }
                }
                if (__float_as_uint(sum) == 0x7fc0dead) {
                    s_coarse[tid] = __float2half(sum);
                }
            }
            const int t0 = s * TS;
            bool done = false;
            if constexpr (STORE && FAST) {
                // qwen4.qsa_coarse_epi: the 16 tokens of the step are < n_batch and the ranges of all of them cover the 256 pools of the
                // block (all < n_pool <= s_stride). The cert_v2 epilogue then has mask value 0, so sf = score + 0 (kept as an add: with
                // contracted FMAs and F32 denormals a head sum can round to -0, and -0 + 0 = +0), and in_pool, tok_ok and i_kv < s_stride
                // are true. If no score of the warp is non-finite or above 65504 (else the cert_v2 epilogue below runs), there is no
                // overflow substitution and no fallback flag: every entry is __float2half(score + 0); the group maxima take the cert_v2
                // statements on these halves.
                // Byte offsets inside the 16 rows of the step are 32-bit (the launcher takes FAST for n_pool <= 2^26 only).
                if (full_ring[st] != 0 && start_kv + BN <= n_pool) {
                    bool bad = false;
                    uint32_t peak = 0;
#pragma unroll
                    for (int tn = 0; tn < TN; ++tn) {
#pragma unroll
                        for (int l = 0; l < tile_qk::ne; ++l) {
                            if constexpr (PAIR) {
                                peak = max(peak, __float_as_uint(score[tn].x[l]));
                            } else {
                                bad = bad || !(fabsf(score[tn].x[l]) <= 65504.0f);
                            }
                        }
                    }
                    if constexpr (PAIR) {
                        // A negative sign bit (even -0), infinity or NaN also forces the general epilogue.
                        bad = peak > __float_as_uint(65504.0f);
                    }
                    if (__ballot(bad) == 0) {
                        done = true;
                        const int      k_w    = start_kv + __builtin_amdgcn_readfirstlane(i_warp) * (TN * MMA_DIM);
                        const int64_t  row_t0 = int64_t(i_stream) * n_batch + t0;
                        char * const   s_base = reinterpret_cast<char *>(s_coarse + row_t0 * s_stride + k_w);
                        const uint32_t row_b  = uint32_t(s_stride) * uint32_t(sizeof(half));
                        const uint32_t lane_b = uint32_t(hk) * row_b + uint32_t(lrow * KEYS_PER_LANE) * uint32_t(sizeof(half));
                        const bool     has_g   = PAIR || gmax != nullptr; // without group maxima g_row stays at s_base and is never written
                        char * const   g_base  = has_g ? reinterpret_cast<char *>(gmax + row_t0 * g_stride + k_w / QSA_GM) : s_base;
                        const uint32_t grow_b  = has_g ? uint32_t(g_stride) * uint32_t(sizeof(half)) : 0u;
                        const uint32_t glane_b = uint32_t(hk) * grow_b + uint32_t(lrow / GROUP_LANES) * uint32_t(sizeof(half));
                        // the row of entry l goes into a scalar base (opaque, so the compiler does not keep 8 or 16 loop-invariant
                        // lane offsets alive across the token loop); the lane offset is one VGPR
#pragma unroll
                        for (int l = 0; l < tile_qk::ne; ++l) {
                            char * const s_row = qsa_sbase_global(s_base + size_t(2 * l) * row_b);
                            char * const g_row = qsa_sbase_global(g_base + size_t(2 * l) * grow_b);
                            half sh2[TN];
#pragma unroll
                            for (int tn = 0; tn < TN; ++tn) {
                                const half sh = __float2half(PAIR ? score[tn].x[l] : score[tn].x[l] + 0.0f);
                                sh2[tn] = sh;
                                if constexpr (!PAIR) {
                                    *reinterpret_cast<half *>(s_row + lane_b + tn * MMA_DIM * sizeof(half)) = sh;
                                }
                                if (!GMAX2 && has_g) {
                                    float m = __half2float(sh);
                                    m = fmaxf(m, kcmp_xor_lane<1>(m));
                                    m = fmaxf(m, kcmp_xor_lane<2>(m));
                                    m = fmaxf(m, kcmp_xor_lane<4>(m));
                                    if (lrow % QSA_GM == 0) {
                                        *reinterpret_cast<half *>(g_row + glane_b + tn * (MMA_DIM / QSA_GM) * sizeof(half)) = __float2half(m);
                                    }
                                }
                            }
                            if constexpr (PAIR) {
                                // s_stride is a multiple of eight halves and k_w is a multiple of 32.
                                *reinterpret_cast<half2 *>(s_row + lane_b) = make_half2(sh2[0], sh2[1]);
                                // All scores in the short path have nonnegative bits. Their F16 bits have the same order.
                                const uint32_t x = __half_as_ushort(sh2[0]);
                                const uint32_t y = __half_as_ushort(sh2[1]);
                                uint32_t m = max(x, y);
                                m = max(m, __float_as_uint(kcmp_xor_lane<1>(__uint_as_float(m))));
                                m = max(m, __float_as_uint(kcmp_xor_lane<2>(__uint_as_float(m))));
                                if (lrow % GROUP_LANES == 0) {
                                    *reinterpret_cast<uint16_t *>(g_row + glane_b) = uint16_t(m);
                                }
                            } else if (GMAX2 && has_g) {
                                // the stored halves are finite (checked above), so the max picks one of them: the F32 tree on the
                                // exact conversions picks the same value, also for subnormal halves (F16 denormals are not flushed)
                                static_assert(TN == 2, "one half2 per lane: tile 0 low, tile 1 high");
                                const half2 h2 = make_half2(sh2[0], sh2[1]);
                                uint32_t    hb;
                                __builtin_memcpy(&hb, &h2, sizeof(hb));
                                qsa_h2v m = __builtin_bit_cast(qsa_h2v, hb);
                                m = __builtin_elementwise_maxnum(m, qsa_xor_lane_h2v<1>(m));
                                m = __builtin_elementwise_maxnum(m, qsa_xor_lane_h2v<2>(m));
                                m = __builtin_elementwise_maxnum(m, qsa_xor_lane_h2v<4>(m));
                                if (lrow % QSA_GM == 0) {
                                    const uint32_t mb = __builtin_bit_cast(uint32_t, m);
                                    *reinterpret_cast<uint16_t *>(g_row + glane_b) = uint16_t(mb);
                                    *reinterpret_cast<uint16_t *>(g_row + glane_b + (MMA_DIM / QSA_GM) * sizeof(half)) = uint16_t(mb >> 16);
                                }
                            }
                        }
                    }
                }
            }
            // the values and flags of the cert_v2 epilogue, with selects instead of branches
            if (!done) {
                uint32_t fb_bits = 0; // bit l: token get_i(l) needs the exact fallback
#pragma unroll
                for (int l = 0; l < (STORE ? tile_qk::ne : 0); ++l) {
                    const int    t_loc   = tile_qk::get_i(l);
                    const int    i_batch = t0 + t_loc;
                    const bool   tok_ok  = i_batch < n_batch;
                    const half * m_row   = reinterpret_cast<const half *>(m_stream + i_batch * nbm1);
                    const int2   pr      = RANGE ? pr_ring[st][8 * hk + l] : make_int2(0, 0);
                    bool fb = false;
                    float first = -INFINITY;
#pragma unroll
                    for (int tn = 0; tn < TN; ++tn) {
                        const int  col     = tile_qk::get_j(l);
                        const int  k_loc   = i_warp * (TN * MMA_DIM) + (PAIR ? TN * col + tn : tn * MMA_DIM + col);
                        const int  i_kv    = start_kv + k_loc;
                        const bool in_pool = i_kv < n_pool;
                        float mv;
                        if constexpr (RANGE) {
                            mv = (i_kv >= pr.x && i_kv < pr.x + pr.y) ? 0.0f : -INFINITY;
                        } else {
                            mv = (tok_ok && in_pool) ? __half2float(m_row[i_kv]) : 0.0f;
                            fb = fb || (in_pool && !(mv == -INFINITY) && !isfinite(mv));
                        }
                        const float sf  = qsa_mask_join(score[tn].x[l], mv);
                        const bool  ovf = sf != -INFINITY && !(fabsf(sf) <= 65504.0f);
                        fb = fb || (in_pool && ovf);
                        const half sh = !in_pool ? __float2half(-INFINITY) : (ovf ? __float2half(0.0f) : __float2half(sf));
                        if (tok_ok && i_kv < s_stride) {
                            s_coarse[size_t(i_stream * n_batch + i_batch) * s_stride + i_kv] = sh;
                        }
                        if constexpr (PAIR) {
                            if (tn == 0) {
                                first = __half2float(sh);
                            } else {
                                float m = fmaxf(first, __half2float(sh));
                                m = fmaxf(m, kcmp_xor_lane<1>(m));
                                m = fmaxf(m, kcmp_xor_lane<2>(m));
                                if (lrow % GROUP_LANES == 0 && tok_ok && i_kv < s_stride) {
                                    gmax[size_t(i_stream * n_batch + i_batch) * g_stride + i_kv / QSA_GM] = __float2half(m);
                                }
                            }
                        } else if (gmax != nullptr) {
                            // qwen4.qsa_topk_stream2: the max of the QSA_GM stored scores of 8 adjacent lanes, as cert_v2 writes it
                            // (the stored values are never NaN; a tiny negative score is stored as -0, and where -0 and +0 meet the order of
                            // fmaxf can give the max the other sign bit than cert_v2: the same float value, so the same cut of qwen4.qsa_topk_stream2)
                            float m = __half2float(sh);
                            m = fmaxf(m, kcmp_xor_lane<1>(m));
                            m = fmaxf(m, kcmp_xor_lane<2>(m));
                            m = fmaxf(m, kcmp_xor_lane<4>(m));
                            if (lrow % QSA_GM == 0 && tok_ok && i_kv < s_stride) {
                                gmax[size_t(i_stream * n_batch + i_batch) * g_stride + i_kv / QSA_GM] = __float2half(m);
                            }
                        }
                    }
                    fb_bits |= (tok_ok && fb) ? 1u << l : 0u;
                }
                if (fb_bits != 0) {
#pragma unroll
                    for (int l = 0; l < tile_qk::ne; ++l) {
                        if (fb_bits & (1u << l)) {
                            atomicOr(&fallback_tok[i_stream * n_batch + t0 + tile_qk::get_i(l)], 1);
                        }
                    }
                }
            }
        }

        if (has_next) {
            stash(st ^ 1);
        }
        __syncthreads();
    }
#else
    GGML_UNUSED_VARS(Q_packed, W_packed, K_table, pool_cells, M, s_coarse, k_norm, k_max_norms, global_k_overflow, fallback_tok,
        n_batch, n_pool, s_stride, n_cells, nem3, range_mask, nbk1, nbm1, nbm3, gmax, g_stride);
    NO_DEVICE_CODE;
#endif // defined(AMD_WMMA_256B_AVAILABLE)
}

// Stage 3: 1-Pass Reverse Streaming Dynamic-Threshold Top-K + Certified Boundary Capture & LDS-Q Refine.
// 1 block (256 threads) per token row -> zero cross-block concurrency, 100% deterministic, <= 28.8 KiB LDS (2 blocks/CU).
// CLK (trace only, needs trace_stats): phase split into trace_stats[QSA_TK_ST_T_*].
template <ggml_type TYPE_K, bool CLK = false>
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
        const int32_t * __restrict__ row_todo,    // optional: only the rows with row_todo[row] != 0 (the rest are done)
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
        const size_t nbm1, const size_t nbm3,
        unsigned long long * checks) {
    constexpr int NWARPS = 8;
    const int row    = blockIdx.x;
    const int i_lane = threadIdx.x;
    const int i_warp = threadIdx.y;
    const int tid    = i_warp * WARP_SIZE + i_lane;

    if (row_todo != nullptr && row_todo[row] == 0) {
        return;
    }
    if (*global_k_overflow != 0 || fallback_tok[row] != 0) {
        if (tid == 0) {
            atomicOr(any_fallback, 1);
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

    long long t_ph = 0;
    if constexpr (CLK) {
        if (tid == 0) {
            t_ph = wall_clock64();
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
    if constexpr (CLK) {
        if (tid == 0) {
            qsa_phase_clock(trace_stats, t_ph, QSA_TK_ST_T_SEED);
        }
    }

    long long t_flush = 0;
    auto flush_merge = [&]() {
        long long tf0 = 0;
        if constexpr (CLK) {
            if (tid == 0) {
                tf0 = wall_clock64();
            }
        }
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
                        atomicOr(&sh_cand_overflow, 1);
                    }
                }
            }
        }
        __syncthreads();
        if constexpr (CLK) {
            if (tid == 0) {
                t_flush += wall_clock64() - tf0;
            }
        }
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
                atomicOr(&sh_cand_overflow, 1);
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
                                atomicOr(&sh_cand_overflow, 1);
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
    if constexpr (CLK) {
        if (tid == 0) {
            atomicAdd(&trace_stats[QSA_TK_ST_T_FLUSH], uint32_t(t_flush));
            qsa_phase_clock(trace_stats, t_ph, QSA_TK_ST_T_SCAN);
        }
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
                        atomicOr(&sh_band_overflow, 1);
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
                            atomicOr(&sh_band_overflow, 1);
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

    // phase B2 below sets the flag while slower threads may still read it here: read it once, atomically
    const bool band_ovf = atomicOr(&sh_band_overflow, 0) != 0;
    if (!band_ovf && (n_bout == 0 || m_in > M_out)) {
        if (tid == 0 && trace_stats != nullptr) {
            atomicAdd(&trace_stats[2], 1u);
        }
        return;
    }

    // Phase B2: Collect B_in = { slot in S_in : L_p <= M_out } into sh_band_pool[n_bout .. n_bout+n_bin-1].
    if (!band_ovf) {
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
                    atomicOr(&sh_band_overflow, 1);
                }
            }
        }
    }
    __syncthreads();

    const int n_bin  = sh_n_bin;
    const int n_band = n_bout + n_bin;
    if (sh_band_overflow != 0 || n_band > QSA_CERT_B_CAP) {
        if (tid == 0) {
            atomicOr(&fallback_tok[row], 1);
            atomicOr(any_fallback, 1);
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
    if constexpr (CLK) {
        if (tid == 0) {
            qsa_phase_clock(trace_stats, t_ph, QSA_TK_ST_T_BAND);
        }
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
    int n_visible   = 0;
    int n_nonfinite = 0;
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
            const float    s_exact = qsa_mask_join(score, m_val);
            const uint32_t ord     = qsa_float_to_ordered(s_exact);
            if (m_val != -INFINITY) {
                n_visible++;
                n_nonfinite += ggml_cuda_nonfinite(s_exact);
            }
            u.sort_keys[bi] = (uint64_t(ord) << 32) | uint64_t(~uint32_t(p));
        }
    }

    ggml_cuda_score_check_add(checks, n_visible, n_nonfinite);

    int sort_n = 1;
    while (sort_n < n_band) {
        sort_n <<= 1;
    }
    for (int i = n_band + tid; i < sort_n; i += 256) {
        u.sort_keys[i] = 0ULL;
    }
    __syncthreads();
    if constexpr (CLK) {
        if (tid == 0) {
            qsa_phase_clock(trace_stats, t_ph, QSA_TK_ST_T_REFINE);
        }
    }

    // Phase D: Parallel descending LDS bitonic sort (exact F32 score desc, pool index asc).
    qsa_bitonic_sort(u.sort_keys, sort_n, tid, /*descending=*/ true);

    // Phase E: Overwrite only the n_bin boundary slots in top_k_row with the exact top n_bin winners.
    for (int j = tid; j < n_bin; j += 256) {
        const uint64_t kv  = u.sort_keys[j];
        const float    val = qsa_ordered_to_float(uint32_t(kv >> 32));
        const int32_t  p   = int32_t(~uint32_t(kv & 0xFFFFFFFFu));
        top_k_row[sh_in_slots[j]] = (val > -INFINITY) ? p : -1;
    }
    if constexpr (CLK) {
        if (tid == 0) {
            qsa_phase_clock(trace_stats, t_ph, QSA_TK_ST_T_SORT);
        }
    }
}

// qwen4.qsa_topk_stream2: stage 3 with the same top-k as qwen4_qsa_stream_topk_refine:
//   - P-A: the coarse kernel writes the max of each QSA_GM stored scores; the k_top-th largest group max gives a certified
//     cut, only the groups at or above it are read and their pools >= cut are sorted once (S_in, then the S_out candidates)
//   - rows without room for that (or with fewer than k_top live groups) are left to qwen4_qsa_stream_topk_refine (row_todo)
//   - the bitonic sorts run the strides <= 32 in registers (DPP / permlanex16) of the wave that owns the 64-key segment:
//     same compare-exchange pairs, directions and order as qsa_bitonic_sort
//   - Q / W are staged at the start, B2 reuses the L_p of B0, the 4 Q8_0 blocks of a band key are loaded in one go

// in wave 0: the bin of a 256-bin histogram (bins in value order) that holds the k-th largest entry, the count in the
// bins above it and the total count -> out[0..2]
static __device__ __forceinline__ void qsa_pa_select(const int * hist, const int k, const int lane, int * out) {
    int c[8];
    int sum = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        c[j] = hist[255 - 8 * lane - j];
        sum += c[j];
    }
    int incl = sum;
#pragma unroll
    for (int off = 1; off < WARP_SIZE; off <<= 1) {
        const int y = __shfl_up(incl, off, WARP_SIZE);
        if (lane >= off) {
            incl += y;
        }
    }
    const int                total = __shfl(incl, WARP_SIZE - 1, WARP_SIZE);
    const unsigned long long hit   = __ballot(incl >= k);
    const int                l0    = hit != 0 ? __ffsll(hit) - 1 : WARP_SIZE - 1;
    if (lane == l0) {
        int acc = incl - sum;
        int bin = 248 - 8 * lane;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            if (acc + c[j] >= k) {
                bin = 255 - 8 * lane - j;
                break;
            }
            acc += c[j];
        }
        out[0] = bin;
        out[1] = acc;
        out[2] = total;
    }
}

// x of lane ^ O (O <= 16)
template <int O>
static __device__ __forceinline__ uint64_t qsa_s2_xor_lane(const uint64_t x) {
#if defined(__gfx1103__)
    const uint32_t lo = uint32_t(x);
    const uint32_t hi = uint32_t(x >> 32);
    uint32_t rlo;
    uint32_t rhi;
    if constexpr (O == 16) {
        rlo = __builtin_amdgcn_permlanex16(lo, lo, 0x76543210u, 0xfedcba98u, false, false);
        rhi = __builtin_amdgcn_permlanex16(hi, hi, 0x76543210u, 0xfedcba98u, false, false);
    } else {
        rlo = uint32_t(__builtin_amdgcn_mov_dpp(int(lo), 0x160 + O, 0xF, 0xF, true));
        rhi = uint32_t(__builtin_amdgcn_mov_dpp(int(hi), 0x160 + O, 0xF, 0xF, true));
    }
    return (uint64_t(rhi) << 32) | uint64_t(rlo);
#else
    return __shfl_xor(x, O, WARP_SIZE);
#endif
}

template <int O>
static __device__ __forceinline__ uint32_t qsa_s2_xor_lane(const uint32_t x) {
    return __float_as_uint(kcmp_xor_lane<O>(__uint_as_float(x)));
}

// compare-exchange of the key at index i with the key at i ^ (1 << S) (lane ^ (1 << S)); the lower index keeps
// the larger key when desc_blk, as in qsa_bitonic_sort
template <int S, typename Key>
static __device__ __forceinline__ Key qsa_s2_cx(const Key v, const int i, const bool desc_blk) {
    const Key  p  = qsa_s2_xor_lane<(1 << S)>(v);
    const bool lo = (i & (1 << S)) == 0;
    return (lo == desc_blk) ? (v > p ? v : p) : (v < p ? v : p);
}

template <typename Key>
static __device__ __forceinline__ Key qsa_s2_cx_s(const Key v, const int s, const int i, const bool desc_blk) {
    switch (s) {
        case 0:  return qsa_s2_cx<0>(v, i, desc_blk);
        case 1:  return qsa_s2_cx<1>(v, i, desc_blk);
        case 2:  return qsa_s2_cx<2>(v, i, desc_blk);
        case 3:  return qsa_s2_cx<3>(v, i, desc_blk);
        default: return qsa_s2_cx<4>(v, i, desc_blk);
    }
}

// strides min(k - 1, 5) .. 0 of bitonic stage k (block size 1 << k) on e0 = key i0 and (two) e1 = key i0 + 32, i0 = 64 * wave + lane
template <typename Key>
static __device__ __forceinline__ void qsa_s2_reg_stage(
        Key & e0, Key & e1, const bool two, const int i0, const int k, const bool descending) {
    const int  size = 1 << k;
    const bool d0   = descending == ((i0 & size) == 0);
    const bool d1   = descending == (((i0 + 32) & size) == 0);
    for (int s = min(k - 1, 5); s >= 0; --s) {
        if (s == 5) {
            const Key mx = e0 > e1 ? e0 : e1;
            const Key mn = e0 > e1 ? e1 : e0;
            e0 = d0 ? mx : mn;
            e1 = d0 ? mn : mx;
        } else {
            e0 = qsa_s2_cx_s(e0, s, i0, d0);
            if (two) {
                e1 = qsa_s2_cx_s(e1, s, i0 + 32, d1);
            }
        }
    }
}

// qsa_bitonic_sort with the same network and result for sort_n <= 512 (NSEG == 1) or sort_n == 512 * NSEG: wave w keeps
// the 64-key segments w, w + 8, ... in registers for the strides <= 32, the strides >= 64 run in LDS between barriers
// (10 barriers for 512 keys instead of 45, 21 for 2048 instead of 66).
template <int NSEG, typename Key>
static __device__ __forceinline__ void qsa_s2_bitonic_sort_n(Key * arr, const int sort_n, const int tid, const bool descending) {
    const int  lane = tid & (WARP_SIZE - 1);
    const int  w    = tid / WARP_SIZE;
    const bool two  = sort_n >= 64;
    int      i0[NSEG];
    bool     own[NSEG];
    Key      e[2 * NSEG];
#pragma unroll
    for (int j = 0; j < NSEG; ++j) {
        i0[j]        = 64 * (w + 8 * j) + lane;
        own[j]       = 64 * (w + 8 * j) < sort_n;
        e[2 * j]     = 0;
        e[2 * j + 1] = 0;
        if (own[j]) {
            if (two) {
                e[2 * j]     = arr[i0[j]];
                e[2 * j + 1] = arr[i0[j] + 32];
            } else if (lane < sort_n) {
                e[2 * j] = arr[lane];
            }
        }
    }
    int k = 1;
    for (; k <= 6 && (1 << k) <= sort_n; ++k) {
#pragma unroll
        for (int j = 0; j < NSEG; ++j) {
            if (own[j]) {
                qsa_s2_reg_stage(e[2 * j], e[2 * j + 1], two, i0[j], k, descending);
            }
        }
    }
    for (; (1 << k) <= sort_n; ++k) {
        const int size = 1 << k;
#pragma unroll
        for (int j = 0; j < NSEG; ++j) {
            if (own[j]) {
                arr[i0[j]]      = e[2 * j];
                arr[i0[j] + 32] = e[2 * j + 1];
            }
        }
        __syncthreads();
        for (int s = k - 1; s >= 6; --s) {
            const int stride = 1 << s;
            const int mask   = stride - 1;
            for (int idx = tid; idx < (sort_n >> 1); idx += 256) {
                const int      j0   = ((idx & ~mask) << 1) | (idx & mask);
                const int      j1   = j0 | stride;
                const bool     desc = descending ? ((j0 & size) == 0) : ((j0 & size) != 0);
                const Key      a    = arr[j0];
                const Key      b    = arr[j1];
                if (desc ? (a < b) : (a > b)) {
                    arr[j0] = b;
                    arr[j1] = a;
                }
            }
            __syncthreads();
        }
#pragma unroll
        for (int j = 0; j < NSEG; ++j) {
            if (own[j]) {
                e[2 * j]     = arr[i0[j]];
                e[2 * j + 1] = arr[i0[j] + 32];
                qsa_s2_reg_stage(e[2 * j], e[2 * j + 1], true, i0[j], k, descending);
            }
        }
    }
#pragma unroll
    for (int j = 0; j < NSEG; ++j) {
        if (own[j]) {
            if (two) {
                arr[i0[j]]      = e[2 * j];
                arr[i0[j] + 32] = e[2 * j + 1];
            } else if (lane < sort_n) {
                arr[lane] = e[2 * j];
            }
        }
    }
    __syncthreads();
}

// qsa_bitonic_sort for a power of 2 sort_n <= 2048
template <typename Key>
static __device__ __forceinline__ void qsa_s2_bitonic_sort(Key * arr, const int sort_n, const int tid, const bool descending) {
    if (sort_n <= 512) {
        qsa_s2_bitonic_sort_n<1>(arr, sort_n, tid, descending);
    } else if (sort_n == 1024) {
        qsa_s2_bitonic_sort_n<2>(arr, sort_n, tid, descending);
    } else {
        qsa_s2_bitonic_sort_n<4>(arr, sort_n, tid, descending);
    }
}

// qsa_head_dot_tile_exact_lds for Q8_0 with the loads of the 4 blocks issued before the FMAs (same FMA order)
static __device__ __forceinline__ float qsa_s2_head_dot_q8_0(
        const float   * __restrict__ sh_q_h,
        const char    * __restrict__ K_table,
        const int32_t                cell,
        const int                    n_cells,
        const size_t                 nbk1) {
    if (cell < 0 || cell >= n_cells) {
        return 0.0f;
    }
    const block_q8_0 * blks = reinterpret_cast<const block_q8_0 *>(K_table + int64_t(cell) * nbk1);
    float    d[4];
    uint32_t q4[4][8];
#pragma unroll
    for (int b = 0; b < 4; ++b) {
        d[b] = __half2float(blks[b].d);
        const char * qs_b = reinterpret_cast<const char *>(blks[b].qs);
#pragma unroll
        for (int c = 0; c < 8; ++c) {
            __builtin_memcpy(&q4[b][c], qs_b + c * 4, sizeof(uint32_t));
        }
    }
    float qk = 0.0f;
#pragma unroll
    for (int b = 0; b < 4; ++b) {
        // the Q loads of one block at a time: all 32 float4 of Q in flight would need 128 VGPRs
        __builtin_amdgcn_sched_barrier(0);
#pragma unroll
        for (int c = 0; c < 8; ++c) {
            const int8_t q0 = int8_t(q4[b][c]);
            const int8_t q1 = int8_t(q4[b][c] >> 8);
            const int8_t q2 = int8_t(q4[b][c] >> 16);
            const int8_t q3 = int8_t(q4[b][c] >> 24);
            const float2 k0 = __half22float2(make_half2(d[b] * q0, d[b] * q1));
            const float2 k1 = __half22float2(make_half2(d[b] * q2, d[b] * q3));
            const float4 qv = reinterpret_cast<const float4 *>(sh_q_h)[b * 8 + c];
            qk = fmaf(k0.x, qv.x, qk);
            qk = fmaf(k0.y, qv.y, qk);
            qk = fmaf(k1.x, qv.z, qk);
            qk = fmaf(k1.y, qv.w, qk);
        }
    }
    return qk;
}

// half j (0..7) of the 8 coarse scores of one int4 load
static __device__ __forceinline__ half qsa_s2_half(const int4 v, const int j) {
    const int      w = j >> 1;
    const uint32_t x = uint32_t(w == 0 ? v.x : (w == 1 ? v.y : (w == 2 ? v.z : v.w)));
    return __ushort_as_half(uint16_t((j & 1) ? (x >> 16) : x));
}

// PA32: the biased half rank (-0 .. 65504) takes 15 bits. The low 17 bits reverse the pool offset for ties.
// Rank zero is padding. A candidate that cannot be packed sends the row to the streaming selector.
constexpr uint32_t QSA_PA_SPAN = 1u << 17;

static __host__ __device__ constexpr uint32_t qsa_pa_pack(uint32_t ord, uint32_t rel) {
    return ord >= 0x7fffu && ord <= 0xfbffu && rel < QSA_PA_SPAN ?
        ((ord - 0x7ffeu) << 17) | (QSA_PA_SPAN - 1 - rel) : 0;
}

static __host__ __device__ constexpr uint64_t qsa_pa_unpack(uint32_t key, uint32_t first) {
    const uint32_t p = first + (~key & (QSA_PA_SPAN - 1));
    return key ? (uint64_t((key >> 17) + 0x7ffeu) << 32) | ~p : 0;
}

static_assert(qsa_pa_pack(0x7fff, QSA_PA_SPAN - 1) > 0, "negative zero is a valid candidate");
static_assert(qsa_pa_pack(0x7ffe, 0) == 0 && qsa_pa_pack(0x8000, QSA_PA_SPAN) == 0, "out-of-range keys require fallback");
static_assert(qsa_pa_unpack(qsa_pa_pack(0xfbff, QSA_PA_SPAN - 1), 1) == ((uint64_t(0xfbff) << 32) | ~QSA_PA_SPAN), "largest key fields");

// Stage 3 of qwen4.qsa_topk_stream2 (see above); the arguments of qwen4_qsa_stream_topk_refine plus the group maxima.
// A row that P-A cannot finish gets row_todo[row] = 1 and nothing else; qwen4_qsa_stream_topk_refine runs it afterwards.
// 8 waves per SIMD (<= 128 VGPRs): 4 blocks per WGP, as many as the LDS allows.
template <ggml_type TYPE_K, bool PA32 = false>
__launch_bounds__(256, 8)
static __global__ void qwen4_qsa_stream_topk_refine2(
        const float   * __restrict__ Q,
        const char    * __restrict__ K_table,
        const int32_t * __restrict__ pool_cells,
        const float   * __restrict__ W,
        const char    * __restrict__ M,
        const half    * __restrict__ s_coarse,
        const half    * __restrict__ gmax,        // [n_rows, g_stride] max of each QSA_GM stored scores
        const float2  * __restrict__ k_norm,
        const uint32_t* __restrict__ k_max_norms,
        const float2  * __restrict__ tok_bound,
        const int32_t * __restrict__ global_k_overflow,
        int32_t       * __restrict__ fallback_tok,
        int32_t       * __restrict__ any_fallback,
        int32_t       * __restrict__ row_todo,
        int32_t       * __restrict__ top_k,
        uint32_t      * __restrict__ trace_stats, // optional: QSA_TK_ST_COUNT slots
        const int n_batch,
        const int n_pool,
        const int s_stride,
        const int g_stride,
        const int n_cells,
        const int nem3,
        const int k_top,
        const bool range_mask,
        const size_t nbq1, const size_t nbq2, const size_t nbq3,
        const size_t nbk1,
        const size_t nbw1, const size_t nbw3,
        const size_t nbm1, const size_t nbm3,
        unsigned long long * checks) {
    constexpr int NWARPS = 8;
    const int  row    = blockIdx.x;
    const int  i_lane = threadIdx.x;
    const int  i_warp = threadIdx.y;
    const int  tid    = i_warp * WARP_SIZE + i_lane;
    const bool trace  = trace_stats != nullptr;

    if (*global_k_overflow != 0 || fallback_tok[row] != 0) {
        if (tid == 0) {
            atomicOr(any_fallback, 1);
            if (trace) {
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
            if (tid == 0 && trace) {
                atomicAdd(&trace_stats[2], 1u);
            }
            return;
        }
    }

    if (PA32 && uint32_t(p_hi - p_lo) > QSA_PA_SPAN) {
        if (tid == 0) {
            row_todo[row] = 1;
            if (trace) {
                atomicAdd(&trace_stats[QSA_TK_ST_PA_SPAN], 1u);
            }
        }
        return;
    }

    long long t_ph = (trace && tid == 0) ? wall_clock64() : 0;
    auto phase_end = [&](const int slot) {
        if (trace && tid == 0) {
            qsa_phase_clock(trace_stats, t_ph, slot);
        }
    };

    const float2 tb     = tok_bound[row];
    const float  A_t    = tb.x;
    const float  B_t    = tb.y;
    const float  nk_max = __uint_as_float(k_max_norms[0]);
    const float  ek_max = __uint_as_float(k_max_norms[1]);
    const float  d_max  = qsa_cert_delta(A_t, B_t, nk_max, ek_max);

    __shared__ int32_t  sh_in_slots[QSA_CERT_K_CAP];   //  2,048 B
    __shared__ int32_t  sh_band_pool[QSA_CERT_B_CAP];  //  8,192 B
    using pa_key = std::conditional_t<PA32, uint32_t, uint64_t>;
    __shared__ union {
        pa_key   coarse[QSA_CERT_B_CAP];
        uint64_t exact[QSA_CERT_B_CAP];
    } keys; // Phase C reuses the storage after all P-A readers finish.
    __shared__ float    sh_q_lds[4 * QSA_IDX_EMBD];    //  2,048 B
    __shared__ float    sh_w_lds[4];                   //     16 B
    __shared__ float    sh_warp_r[NWARPS];
    __shared__ float    sh_m_in;
    __shared__ float    sh_M_out;
    __shared__ int      sh_cand_cnt;
    __shared__ int      sh_n_bin;
    __shared__ int      sh_n_bout;
    __shared__ int      sh_band_overflow;
    __shared__ int      sh_pa_sel[8];
    __shared__ int      sh_pa_groups;

    // Q and W of the token for Phase C (sh_q_lds / sh_w_lds are not used before)
    {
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
    }

    // P-A: s_bm = k_top-th largest group maximum over the live groups that intersect [p_lo, p_hi) (the stored scores outside
    // [p_lo, p_hi) and past n_pool are -inf). At least k_top pools score >= s_bm, so s_bm <= the final k_top-th coarse score and
    // cut(s_bm) is a valid cut. Every pool >= cut is a candidate; one sort gives S_in (the first k_top) and the S_out candidates.
    int * hist  = sh_band_pool; // [0, 256) high byte, [256, 512) low byte of the ordered maxima
    int * glist = sh_band_pool; // the groups >= cut, after the selection
    for (int i = tid; i < 512; i += 256) {
        hist[i] = 0;
    }
    if (tid == 0) {
        sh_cand_cnt  = 0;
        sh_pa_groups = 0;
        if constexpr (PA32) {
            // Reuse this flag for unpackable candidates until phase B resets it.
            sh_band_overflow = 0;
        }
    }
    __syncthreads();
    const half * gm_row = gmax + size_t(row) * g_stride;
    const int    g_lo   = p_lo / QSA_GM;
    const int    g_hi   = (p_hi + QSA_GM - 1) / QSA_GM;
    const int    ga_lo  = g_lo & ~7; // 16 B loads of 8 maxima; the groups outside [g_lo, g_hi) are ignored
    constexpr uint32_t ORD_NINF = 0x03FFu; // qsa_half_to_ordered(-inf)

    // ordered maxima of the groups gb + 8 * (tid + 256 * q) + 0..7, 0 outside [g_lo, g_hi)
    auto load_gm = [&](const int gb, const int q, uint32_t * o) {
        const int g8  = gb + 8 * (tid + 256 * q);
        int4      raw = make_int4(0, 0, 0, 0);
        if (g8 < g_hi) {
            raw = *reinterpret_cast<const int4 *>(gm_row + g8);
        }
        const uint32_t wd[4] = { uint32_t(raw.x), uint32_t(raw.y), uint32_t(raw.z), uint32_t(raw.w) };
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int      g = g8 + j;
            const uint32_t h = (j & 1) ? (wd[j >> 1] >> 16) : (wd[j >> 1] & 0xFFFFu);
            o[j] = (g >= g_lo && g < g_hi) ? uint32_t(qsa_half_to_ordered(__ushort_as_half(uint16_t(h)))) : 0u;
        }
    };

    for (int gb = ga_lo; gb < g_hi; gb += 8 * 256 * 4) {
        uint32_t o[4][8];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            load_gm(gb, q, o[q]);
        }
#pragma unroll
        for (int q = 0; q < 4; ++q) {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                if (o[q][j] > ORD_NINF) {
                    atomicAdd(&hist[o[q][j] >> 8], 1);
                }
            }
        }
    }
    __syncthreads();
    if (i_warp == 0) {
        qsa_pa_select(hist, k_top, i_lane, sh_pa_sel);
    }
    __syncthreads();
    phase_end(QSA_TK_ST_T_PA1);
    if (sh_pa_sel[2] < k_top) {
        // fewer than k_top live groups
        if (tid == 0) {
            row_todo[row] = 1;
            if (trace) {
                atomicAdd(&trace_stats[QSA_TK_ST_PA_FEW], 1u);
            }
        }
        return;
    }
    const uint32_t b1 = uint32_t(sh_pa_sel[0]);
    const int      k1 = k_top - sh_pa_sel[1];
    for (int gb = ga_lo; gb < g_hi; gb += 8 * 256 * 4) {
        uint32_t o[4][8];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            load_gm(gb, q, o[q]);
        }
#pragma unroll
        for (int q = 0; q < 4; ++q) {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                if (o[q][j] > ORD_NINF && (o[q][j] >> 8) == b1) {
                    atomicAdd(&hist[256 + (o[q][j] & 0xFFu)], 1);
                }
            }
        }
    }
    __syncthreads();
    if (i_warp == 0) {
        qsa_pa_select(hist + 256, k1, i_lane, sh_pa_sel + 4);
    }
    __syncthreads();
    phase_end(QSA_TK_ST_T_PA2);
    const uint32_t o_bm = (b1 << 8) | uint32_t(sh_pa_sel[4]);
    const float    cut  = qsa_cut_out_f16(__half2float(qsa_ordered_to_half(uint16_t(o_bm))), d_max);
    // the groups whose maximum passes the cut, compared like the pools
    for (int gb = ga_lo; gb < g_hi; gb += 8 * 256 * 4) {
        uint32_t o[4][8];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            load_gm(gb, q, o[q]);
        }
#pragma unroll
        for (int q = 0; q < 4; ++q) {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                if (o[q][j] > ORD_NINF && !(__half2float(qsa_ordered_to_half(uint16_t(o[q][j]))) < cut)) {
                    const int pos = atomicAdd(&sh_pa_groups, 1);
                    if (pos < QSA_CERT_B_CAP) {
                        glist[pos] = gb + 8 * (tid + 256 * q) + j;
                    }
                }
            }
        }
    }
    __syncthreads();
    phase_end(QSA_TK_ST_T_PA3);
    const int n_groups = sh_pa_groups;
    if (n_groups <= QSA_CERT_B_CAP) {
        // the pools >= cut of those groups, 4 groups per thread and round
        for (int ib = 0; ib < n_groups; ib += 4 * 256) {
            int4 v[4][QSA_GM / 8];
            int  gq[4];
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const int i = ib + tid + 256 * q;
                gq[q] = i < n_groups ? glist[i] : -1;
                if (gq[q] >= 0) {
                    const int4 * src = reinterpret_cast<const int4 *>(s_row + size_t(gq[q]) * QSA_GM);
#pragma unroll
                    for (int h = 0; h < QSA_GM / 8; ++h) {
                        v[q][h] = src[h];
                    }
                }
            }
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                if (gq[q] < 0) {
                    continue;
                }
#pragma unroll
                for (int j = 0; j < QSA_GM; ++j) {
                    const int p = gq[q] * QSA_GM + j;
                    if (p < p_lo || p >= p_hi) {
                        continue;
                    }
                    float    sf;
                    uint32_t ord;
                    bool     is_ninf;
                    qsa_decode_coarse_f16(qsa_s2_half(v[q][j >> 3], j & 7), sf, ord, is_ninf);
                    if (!is_ninf && !(sf < cut)) {
                        const int idx = atomicAdd(&sh_cand_cnt, 1);
                        if (idx < QSA_CERT_B_CAP) {
                            if constexpr (PA32) {
                                const uint32_t key = qsa_pa_pack(ord, uint32_t(p - p_lo));
                                if (key == 0) {
                                    atomicOr(&sh_band_overflow, 1);
                                }
                                keys.coarse[idx] = key;
                            } else {
                                keys.coarse[idx] = (uint64_t(ord) << 32) | uint64_t(~uint32_t(p));
                            }
                        }
                    }
                }
            }
        }
    }
    __syncthreads();
    phase_end(QSA_TK_ST_T_PA4);
    // An unsupported coarse score goes to the original full-range streaming selector.
    if (PA32 && sh_band_overflow) {
        if (tid == 0) {
            if (trace) {
                atomicAdd(&trace_stats[QSA_TK_ST_PA_VALUE], 1u);
            }
            row_todo[row] = 1;
        }
        return;
    }
    const int n_pa = sh_cand_cnt;
    if (trace && tid == 0) {
        const bool pass4 = n_groups <= QSA_CERT_B_CAP;
        atomicAdd(&trace_stats[QSA_TK_ST_PA_GROUPS], uint32_t(n_groups));
        atomicAdd(&trace_stats[pass4 ? QSA_TK_ST_PA_CAND : QSA_TK_ST_PA_GOVF], pass4 ? uint32_t(n_pa) : 1u);
        atomicAdd(&trace_stats[pass4 && n_pa <= QSA_CERT_B_CAP ? QSA_TK_ST_PA_ROWS : QSA_TK_ST_PA_OVF], 1u);
    }
    if (n_groups > QSA_CERT_B_CAP || n_pa > QSA_CERT_B_CAP) {
        // Too many groups or candidates for the shared arrays.
        if (tid == 0) {
            row_todo[row] = 1;
        }
        return;
    }
    {
        int sort_n = 1;
        while (sort_n < n_pa) {
            sort_n <<= 1;
        }
        for (int i = n_pa + tid; i < sort_n; i += 256) {
            keys.coarse[i] = 0;
        }
        __syncthreads();
        qsa_s2_bitonic_sort(keys.coarse, sort_n, tid, /*descending=*/ true);
    }
    phase_end(QSA_TK_ST_T_PA);

    // S_in = keys.coarse[0 .. k_top - 1] (n_pa >= k_top: every live group with max >= s_bm holds a pool >= cut)
    for (int slot = tid; slot < k_top; slot += 256) {
        const uint64_t kv = PA32 ? qsa_pa_unpack(uint32_t(keys.coarse[slot]), p_lo) : keys.coarse[slot];
        top_k_row[slot] = (kv != 0ULL) ? int32_t(~uint32_t(kv & 0xFFFFFFFFu)) : -1;
    }

    // Phase B0: Compute exact m_in = min_{p in S_in} L_p; L_p and p stay in registers for B2.
    static_assert(QSA_CERT_K_CAP <= 2 * 256, "Phase B0 and B2 hold the k_top slots of a row as 2 per thread");
    float   lp_slot[2];
    int32_t p_slot[2];
    float   th_min_in = INFINITY;
#pragma unroll
    for (int q = 0; q < 2; ++q) {
        const int slot = tid + q * 256;
        lp_slot[q] = INFINITY;
        p_slot[q]  = 0;
        if (slot < k_top) {
            const uint64_t kv = PA32 ? qsa_pa_unpack(uint32_t(keys.coarse[slot]), p_lo) : keys.coarse[slot];
            const float    sf = qsa_unpack_coarse_f16(kv);
            const int32_t  p  = int32_t(~uint32_t(kv & 0xFFFFFFFFu));
            const float2   kn = k_norm[p];
            const float    Lp = sf - qsa_cert_eps_f16(sf, qsa_cert_delta(A_t, B_t, kn.x, kn.y));
            lp_slot[q] = Lp;
            p_slot[q]  = p;
            th_min_in  = fminf(th_min_in, Lp);
        }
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
    }
    __syncthreads();

    const float m_in = sh_m_in;

    // Phase B1: exact M_out and B_out = { p in S_out : U_p >= m_in } over the S_out candidates keys.coarse[k_top .. n_pa)
    // (every pool >= cut outside S_in; the pools below the cut have U_p < m_in).
    float th_max_out = -INFINITY;
    for (int i = k_top + tid; i < n_pa; i += 256) {
        const uint64_t kv = PA32 ? qsa_pa_unpack(uint32_t(keys.coarse[i]), p_lo) : keys.coarse[i];
        const int32_t  p  = int32_t(~uint32_t(kv & 0xFFFFFFFFu));
        const float    sf = qsa_unpack_coarse_f16(kv);
        const float2   kn = k_norm[p];
        const float    Up = sf + qsa_cert_eps_f16(sf, qsa_cert_delta(A_t, B_t, kn.x, kn.y));
        th_max_out = fmaxf(th_max_out, Up);
        if (Up >= m_in) {
            const int pos = atomicAdd(&sh_n_bout, 1);
            if (pos < QSA_CERT_B_CAP) {
                sh_band_pool[pos] = p;
            } else {
                atomicOr(&sh_band_overflow, 1);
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

    // phase B2 below sets the flag while slower threads may still read it here: read it once, atomically
    const bool band_ovf = atomicOr(&sh_band_overflow, 0) != 0;
    if (!band_ovf && (n_bout == 0 || m_in > M_out)) {
        if (tid == 0 && trace) {
            atomicAdd(&trace_stats[2], 1u);
        }
        return;
    }

    // Phase B2: Collect B_in = { slot in S_in : L_p <= M_out } into sh_band_pool[n_bout .. n_bout+n_bin-1].
    if (!band_ovf) {
#pragma unroll
        for (int q = 0; q < 2; ++q) {
            const int slot = tid + q * 256;
            if (slot < k_top && lp_slot[q] <= M_out) {
                const int bi  = atomicAdd(&sh_n_bin, 1);
                sh_in_slots[bi] = slot;
                const int pos = n_bout + bi;
                if (pos < QSA_CERT_B_CAP) {
                    sh_band_pool[pos] = p_slot[q];
                } else {
                    atomicOr(&sh_band_overflow, 1);
                }
            }
        }
    }
    __syncthreads();

    const int n_bin  = sh_n_bin;
    const int n_band = n_bout + n_bin;
    if (sh_band_overflow != 0 || n_band > QSA_CERT_B_CAP) {
        if (tid == 0) {
            atomicOr(&fallback_tok[row], 1);
            atomicOr(any_fallback, 1);
            if (trace) {
                atomicAdd(&trace_stats[3], 1u);
            }
        }
        return;
    }
    if (n_bin == 0) {
        if (tid == 0 && trace) {
            atomicAdd(&trace_stats[2], 1u);
        }
        return;
    }
    if (tid == 0 && trace) {
        atomicAdd(&trace_stats[0], uint32_t(n_band));
        atomicMax(&trace_stats[1], uint32_t(n_band));
    }
    phase_end(QSA_TK_ST_T_BAND);

    // Phase C: 4 threads per pool (1 thread per head), Q / W staged at the start; keys.exact is free after B1.
    const int head_h     = tid & 3;
    const int pool_slot  = tid >> 2; // 0..63
    int n_visible   = 0;
    int n_nonfinite = 0;
    const int n_band_pad = (n_band + 63) & ~63; // keep all 4 lanes of every 4-lane group active for __shfl
    for (int base = 0; base < n_band_pad; base += 64) {
        const int bi = base + pool_slot;
        int32_t p = 0;
        float   r = 0.0f;
        if (bi < n_band) {
            p = sh_band_pool[bi];
            float qk;
            if constexpr (TYPE_K == GGML_TYPE_Q8_0) {
                qk = qsa_s2_head_dot_q8_0(sh_q_lds + head_h * QSA_IDX_EMBD, K_table, pool_cells[p], n_cells, nbk1);
            } else {
                qk = qsa_head_dot_tile_exact_lds<TYPE_K>(sh_q_lds + head_h * QSA_IDX_EMBD, K_table, pool_cells[p], n_cells, nbk1);
            }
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
            const float    s_exact = qsa_mask_join(score, m_val);
            const uint32_t ord     = qsa_float_to_ordered(s_exact);
            if (m_val != -INFINITY) {
                n_visible++;
                n_nonfinite += ggml_cuda_nonfinite(s_exact);
            }
            keys.exact[bi] = (uint64_t(ord) << 32) | uint64_t(~uint32_t(p));
        }
    }

    ggml_cuda_score_check_add(checks, n_visible, n_nonfinite);

    int sort_n = 1;
    while (sort_n < n_band) {
        sort_n <<= 1;
    }
    for (int i = n_band + tid; i < sort_n; i += 256) {
        keys.exact[i] = 0ULL;
    }
    __syncthreads();
    phase_end(QSA_TK_ST_T_REFINE);

    // Phase D: Parallel descending bitonic sort (exact F32 score desc, pool index asc).
    qsa_s2_bitonic_sort(keys.exact, sort_n, tid, /*descending=*/ true);

    // Phase E: Overwrite only the n_bin boundary slots in top_k_row with the exact top n_bin winners.
    for (int j = tid; j < n_bin; j += 256) {
        const uint64_t kv  = keys.exact[j];
        const float    val = qsa_ordered_to_float(uint32_t(kv >> 32));
        const int32_t  p   = int32_t(~uint32_t(kv & 0xFFFFFFFFu));
        top_k_row[sh_in_slots[j]] = (val > -INFINITY) ? p : -1;
    }
    phase_end(QSA_TK_ST_T_SORT);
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
        const size_t nbm1, const size_t nbm3,
        unsigned long long * checks) {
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

    int n_visible   = 0;
    int n_nonfinite = 0;
    for (int base = p_lo; base < p_hi; base += 256) {
        const int p = base + tid;
        if (p < p_hi) {
            const float m_val   = qsa_mask_val(m_row, range_mask, p);
            const float s_exact = qsa_score_tile_exact_lds<TYPE_K>(
                sh_q_lds, K_table, pool_cells[p], sh_w_lds, m_val, n_cells, nbk1);
            if (m_val != -INFINITY) {
                n_visible++;
                n_nonfinite += ggml_cuda_nonfinite(s_exact);
            }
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
    ggml_cuda_score_check_add(checks, n_visible, n_nonfinite);
}

// qwen4.qsa_coarse_v3 takes the shapes of the 64x128 cert_v2 instance
static bool qsa_coarse_v3_on(const int n_batch, const int n_pool) {
    return n_batch >= 48 && n_pool >= 4096 && ggml_kperf_on(GGML_KPERF_QWEN4_QSA_COARSE_V3);
}

// qwen4.qsa_coarse_epi: the short epilogue of qwen4.qsa_coarse_v3 for steps inside the range of all their tokens (range mask only;
// 32-bit byte offsets within the 16 rows of a step need s_stride <= 2^26)
static bool qsa_coarse_epi_ok(const bool range_mask, const int n_pool) {
    return range_mask && n_pool <= (1 << 26);
}

// test only: qwen4_qsa_indexer_topk_debug sets it for one launch and clears it, nullptr otherwise
static const qwen4_qsa_topk_debug * qsa_topk_debug_req = nullptr;

// workspace of launch_cert_v2_typed: one block of these parts in this order, each 256-byte aligned
struct qsa_topk_ws {
    int    s_stride;
    int    g_stride;
    size_t sz_s_coarse;
    size_t sz_gmax;
    size_t sz_q_packed;
    size_t sz_w_packed;
    size_t sz_k_norm;
    size_t sz_tok_bound;
    size_t sz_fb_tok;
    size_t sz_todo;
    size_t sz_ctrl;

    size_t size() const {
        return sz_s_coarse + sz_gmax + sz_q_packed + sz_w_packed + sz_k_norm + sz_tok_bound + sz_fb_tok + sz_todo + sz_ctrl;
    }
};

static qsa_topk_ws qsa_topk_ws_layout(const int64_t n_rows, const int n_pool, const bool stream2) {
    qsa_topk_ws w;
    // qwen4.qsa_topk_stream2: s_coarse rows hold whole groups, rows of group maxima are padded to 16 B
    w.s_stride     = int(GGML_PAD(n_pool, stream2 ? QSA_GM : 8));
    w.g_stride     = stream2 ? int(GGML_PAD(w.s_stride / QSA_GM, 8)) : 0;
    w.sz_s_coarse  = GGML_PAD(size_t(n_rows) * w.s_stride * sizeof(half),          256);
    w.sz_gmax      = GGML_PAD(size_t(n_rows) * w.g_stride * sizeof(half),          256);
    w.sz_q_packed  = GGML_PAD(size_t(n_rows) * 4 * QSA_IDX_EMBD * sizeof(half),    256);
    w.sz_w_packed  = GGML_PAD(size_t(n_rows) * 4 * sizeof(float),                  256);
    w.sz_k_norm    = GGML_PAD(size_t(n_pool) * sizeof(float2),                     256);
    w.sz_tok_bound = GGML_PAD(size_t(n_rows) * sizeof(float2),                     256);
    w.sz_fb_tok    = GGML_PAD(size_t(n_rows) * sizeof(int32_t),                    256);
    w.sz_todo      = stream2 ? w.sz_fb_tok : 0; // rows that qwen4.qsa_topk_stream2 leaves to stage 3
    w.sz_ctrl      = QSA_TK_CTRL_BYTES; // k_max_norms[2], global_k_overflow, any_fallback, trace_stats[QSA_TK_ST_COUNT]
    return w;
}

template <ggml_type TYPE_K>
void launch_cert_v2_typed(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * dst,
        const float * q_d, const char * k_d, const int32_t * cells_d, const float * w_d, const char * m_d,
        int32_t * top_k_d,
        const int n_batch, const int n_pool, const int n_cells, const int n_stream, const int nem3, const int k_top,
        const bool range_mask,
        const size_t nbq1, const size_t nbq2, const size_t nbq3,
        const size_t nbk1,
        const size_t nbw1, const size_t nbw3,
        const size_t nbm1, const size_t nbm3) {
    cudaStream_t stream = ctx.stream();
    const char  * op_name  = dst->name;
    const int64_t n_rows   = int64_t(n_batch) * n_stream;
    const bool    stream2  = ggml_kperf_on(GGML_KPERF_QWEN4_QSA_TOPK_STREAM2);
    const qwen4_qsa_topk_debug * dbg = qsa_topk_debug_req;
    // Wider tables keep the 64-bit selector instead of falling back to streaming on every row.
    const bool pa32 = TYPE_K == GGML_TYPE_Q8_0 && stream2 && range_mask && n_stream == 1 && uint32_t(n_pool) <= QSA_PA_SPAN &&
            (!dbg || dbg->coarse == 3) && qsa_coarse_v3_on(n_batch, n_pool) && ggml_kperf_on(GGML_KPERF_QWEN4_QSA_PA32);
    const bool    trace_pa = pa32 && ggml_kperf_trace(GGML_KPERF_QWEN4_QSA_PA32);
    const bool    do_trace = trace_pa || ggml_kperf_trace(GGML_KPERF_QWEN4_QSA_INDEXER_TOPK) || (stream2 && ggml_kperf_trace(GGML_KPERF_QWEN4_QSA_TOPK_STREAM2));
    const qsa_topk_ws ws_lay = qsa_topk_ws_layout(n_rows, n_pool, stream2);
    const int     s_stride = ws_lay.s_stride;
    const int     g_stride = ws_lay.g_stride;

    const size_t sz_s_coarse  = ws_lay.sz_s_coarse;
    const size_t sz_gmax      = ws_lay.sz_gmax;
    const size_t sz_k_norm    = ws_lay.sz_k_norm;
    const size_t sz_fb_tok    = ws_lay.sz_fb_tok;
    const size_t sz_todo      = ws_lay.sz_todo;
    const size_t sz_ctrl      = ws_lay.sz_ctrl;

    // Single contiguous 256-byte-aligned workspace: behind the output (qwen4.qsa_ws_alloc), else one pool buffer (LIFO VMM-safe, HIP-graph capturable).
    ggml_cuda_pool_alloc<uint8_t> ws_pool(ctx.pool());
    uint8_t * ws = qwen4_qsa_ws_tail(dst, ggml_qwen4_qsa_indexer_topk_slot_ws, ws_lay.size());
    if (ws == nullptr) {
        ws = ws_pool.alloc(ws_lay.size());
    }
    size_t off = 0;
    half     * s_coarse  = reinterpret_cast<half     *>(ws + off); off += sz_s_coarse;
    half     * gmax      = stream2 ? reinterpret_cast<half *>(ws + off) : nullptr; off += sz_gmax;
    half     * q_packed  = reinterpret_cast<half     *>(ws + off); off += ws_lay.sz_q_packed;
    float    * w_packed  = reinterpret_cast<float    *>(ws + off); off += ws_lay.sz_w_packed;
    float2   * k_norm    = reinterpret_cast<float2   *>(ws + off); off += sz_k_norm;
    float2   * tok_bound = reinterpret_cast<float2   *>(ws + off); off += ws_lay.sz_tok_bound;
    int32_t  * fb_tok    = reinterpret_cast<int32_t  *>(ws + off); off += sz_fb_tok;
    int32_t  * row_todo  = stream2 ? reinterpret_cast<int32_t *>(ws + off) : nullptr; off += sz_todo;
    uint32_t * ctrl      = reinterpret_cast<uint32_t *>(ws + off);

    uint32_t * k_max_norms       = ctrl;
    int32_t  * global_k_overflow = reinterpret_cast<int32_t *>(ctrl + 2);
    int32_t  * any_fallback      = reinterpret_cast<int32_t *>(ctrl + 3);
    uint32_t * trace_stats       = do_trace ? (ctrl + 4) : nullptr;

    unsigned long long * checks_cert = ctx.score_check_kind(GGML_CUDA_SCORE_CHECK_QSA_CERT);

    // fb_tok, global_k_overflow and any_fallback are only set to 1, with atomicOr (lanes and blocks of one kernel set the same flag),
    // and read by the later kernels of the stream
    CUDA_CHECK(cudaMemsetAsync(fb_tok, 0, sz_fb_tok + sz_todo + sz_ctrl, stream));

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
    const bool dbg_copy = dbg != nullptr && (dbg->s_coarse || dbg->k_norm || dbg->ctrl || dbg->fb_tok || dbg->gmax);
    if (dbg_copy && gmax != nullptr) {
        CUDA_CHECK(cudaMemsetAsync(gmax, 0xFF, sz_gmax, stream));
    }
    if (dbg_copy) {
        // an entry that stage 2 does not write reads as NaN, a value it never stores
        CUDA_CHECK(cudaMemsetAsync(s_coarse, 0xFF, sz_s_coarse, stream));
        CUDA_CHECK(cudaMemsetAsync(k_norm, 0xFF, sz_k_norm, stream));
    }
    cudaEvent_t dbg_ev[2] = { nullptr, nullptr };
    if (dbg != nullptr && dbg->stage2_ms != nullptr) {
        CUDA_CHECK(hipEventCreate(&dbg_ev[0]));
        CUDA_CHECK(hipEventCreate(&dbg_ev[1]));
        CUDA_CHECK(cudaEventRecord(dbg_ev[0], stream));
    }
    auto dbg_stage2_done = [&]() {
        if (dbg_ev[0] != nullptr) {
            CUDA_CHECK(cudaEventRecord(dbg_ev[1], stream));
            CUDA_CHECK(cudaEventSynchronize(dbg_ev[1]));
            CUDA_CHECK(hipEventElapsedTime(dbg->stage2_ms, dbg_ev[0], dbg_ev[1]));
            CUDA_CHECK(cudaEventDestroy(dbg_ev[0]));
            CUDA_CHECK(cudaEventDestroy(dbg_ev[1]));
        }
    };
    // qwen4.qsa_coarse_gmax2: in the FAST instance, the group maxima as one half2 max tree per lane; qwen4.qsa_coarse_hloop: its head loop
    const bool gmax2 = ggml_kperf_on(GGML_KPERF_QWEN4_QSA_COARSE_GMAX2);
    const bool hloop = ggml_kperf_on(GGML_KPERF_QWEN4_QSA_COARSE_HLOOP);
    auto launch_v3 = [&](auto store, const bool fast, half * gmax_v3) {
        constexpr bool STORE = decltype(store)::value;
        const dim3 block(32, 8);
        const dim3 grid((n_pool + 255) / 256, 1, n_stream);
        if (STORE && range_mask && fast && gmax2 && hloop && qsa_coarse_epi_ok(range_mask, n_pool)) {
            if constexpr (TYPE_K == GGML_TYPE_Q8_0 && STORE) {
                if (gmax_v3 != nullptr && qsa_coarse_v3_on(n_batch, n_pool) && ggml_kperf_on(GGML_KPERF_QWEN4_QSA_COARSE_PAIR)) {
                    if (ggml_kperf_trace(GGML_KPERF_QWEN4_QSA_COARSE_PAIR)) {
                        GGML_LOG_INFO("QWEN4_QSA_COARSE_PAIR_HIT T=%d P=%d\n", n_batch, n_pool);
                    }
                    ggml_cuda_kernel_launch(qwen4_qsa_indexer_wmma_cert_v3<TYPE_K, true, STORE, STORE, STORE, STORE, true>,
                        ggml_cuda_kernel_launch_params(grid, block, 0, stream),
                        q_packed, w_packed, k_d, cells_d, m_d, s_coarse, k_norm, k_max_norms, global_k_overflow, fb_tok,
                        n_batch, n_pool, s_stride, n_cells, nem3, range_mask, nbk1, nbm1, nbm3, gmax_v3, g_stride);
                    return;
                }
            }
            ggml_cuda_kernel_launch(qwen4_qsa_indexer_wmma_cert_v3<TYPE_K, true, STORE, STORE, STORE, STORE>,
                ggml_cuda_kernel_launch_params(grid, block, 0, stream),
                q_packed, w_packed, k_d, cells_d, m_d, s_coarse, k_norm, k_max_norms, global_k_overflow, fb_tok,
                n_batch, n_pool, s_stride, n_cells, nem3, range_mask, nbk1, nbm1, nbm3, gmax_v3, g_stride);
        } else if (STORE && range_mask && fast && gmax2 && qsa_coarse_epi_ok(range_mask, n_pool)) {
            ggml_cuda_kernel_launch(qwen4_qsa_indexer_wmma_cert_v3<TYPE_K, true, STORE, STORE, STORE>,
                ggml_cuda_kernel_launch_params(grid, block, 0, stream),
                q_packed, w_packed, k_d, cells_d, m_d, s_coarse, k_norm, k_max_norms, global_k_overflow, fb_tok,
                n_batch, n_pool, s_stride, n_cells, nem3, range_mask, nbk1, nbm1, nbm3, gmax_v3, g_stride);
        } else if (STORE && range_mask && fast && qsa_coarse_epi_ok(range_mask, n_pool)) {
            ggml_cuda_kernel_launch(qwen4_qsa_indexer_wmma_cert_v3<TYPE_K, true, STORE, STORE>,
                ggml_cuda_kernel_launch_params(grid, block, 0, stream),
                q_packed, w_packed, k_d, cells_d, m_d, s_coarse, k_norm, k_max_norms, global_k_overflow, fb_tok,
                n_batch, n_pool, s_stride, n_cells, nem3, range_mask, nbk1, nbm1, nbm3, gmax_v3, g_stride);
        } else if (range_mask) {
            ggml_cuda_kernel_launch(qwen4_qsa_indexer_wmma_cert_v3<TYPE_K, true, STORE>,
                ggml_cuda_kernel_launch_params(grid, block, 0, stream),
                q_packed, w_packed, k_d, cells_d, m_d, s_coarse, k_norm, k_max_norms, global_k_overflow, fb_tok,
                n_batch, n_pool, s_stride, n_cells, nem3, range_mask, nbk1, nbm1, nbm3, gmax_v3, g_stride);
        } else {
            ggml_cuda_kernel_launch(qwen4_qsa_indexer_wmma_cert_v3<TYPE_K, false, STORE>,
                ggml_cuda_kernel_launch_params(grid, block, 0, stream),
                q_packed, w_packed, k_d, cells_d, m_d, s_coarse, k_norm, k_max_norms, global_k_overflow, fb_tok,
                n_batch, n_pool, s_stride, n_cells, nem3, range_mask, nbk1, nbm1, nbm3, gmax_v3, g_stride);
        }
    };
    if constexpr (TYPE_K == GGML_TYPE_Q8_0) {
        // test hook: v3 without epilogue, stage 2 only (timing)
        if (dbg != nullptr && dbg->coarse == 2) {
            launch_v3(std::false_type(), false, gmax);
            CUDA_CHECK(cudaGetLastError());
            dbg_stage2_done();
            return;
        }
        // test hook, timing only (outputs not valid): v3 (4) or v3 with qwen4.qsa_coarse_epi (5) without the group maxima
        if (dbg != nullptr && (dbg->coarse == 4 || dbg->coarse == 5)) {
            launch_v3(std::true_type(), dbg->coarse == 5, nullptr);
            CUDA_CHECK(cudaGetLastError());
            dbg_stage2_done();
            return;
        }
    }
    if (dbg != nullptr ? (dbg->coarse == 1 || dbg->coarse == 3) : qsa_coarse_v3_on(n_batch, n_pool)) {
        launch_v3(std::true_type(), dbg != nullptr ? dbg->coarse == 3 : ggml_kperf_on(GGML_KPERF_QWEN4_QSA_COARSE_EPI), gmax);
    } else if (n_batch < 48 || n_pool < 4096) {
        constexpr int BM = 32, BN = 64, WM = 2, WN = 2;
        const dim3 block(32, WM * WN);
        const dim3 grid((n_pool + BN - 1) / BN, 1, n_stream);
        ggml_cuda_kernel_launch(qwen4_qsa_indexer_wmma_cert_v2<BM, BN, WM, WN, TYPE_K>,
            ggml_cuda_kernel_launch_params(grid, block, 0, stream),
            q_packed, w_packed, k_d, cells_d, m_d, s_coarse, k_norm, k_max_norms, global_k_overflow, fb_tok,
            n_batch, n_pool, s_stride, n_cells, nem3, range_mask, nbk1, nbm1, nbm3, gmax, g_stride);
    } else {
        constexpr int BM = 64, BN = 128, WM = 2, WN = 4;
        const dim3 block(32, WM * WN);
        const dim3 grid((n_pool + BN - 1) / BN, 1, n_stream);
        ggml_cuda_kernel_launch(qwen4_qsa_indexer_wmma_cert_v2<BM, BN, WM, WN, TYPE_K>,
            ggml_cuda_kernel_launch_params(grid, block, 0, stream),
            q_packed, w_packed, k_d, cells_d, m_d, s_coarse, k_norm, k_max_norms, global_k_overflow, fb_tok,
            n_batch, n_pool, s_stride, n_cells, nem3, range_mask, nbk1, nbm1, nbm3, gmax, g_stride);
    }
    CUDA_CHECK(cudaGetLastError());
    dbg_stage2_done();

    // Stage 3: 1-pass reverse streaming dynamic-threshold Top-K + certified boundary-band refine.
    // qwen4.qsa_topk_stream2 first: the rows it cannot finish (row_todo) then take the streaming kernel.
    {
        const dim3 grid(uint32_t(n_rows), 1, 1);
        const dim3 block(32, 8, 1);
        if (stream2) {
            auto refine = qwen4_qsa_stream_topk_refine2<TYPE_K>;
            if constexpr (TYPE_K == GGML_TYPE_Q8_0) {
                if (pa32) {
                    if (trace_pa) {
                        GGML_LOG_INFO("QWEN4_QSA_PA32_HIT T=%d P=%d\n", n_batch, n_pool);
                    }
                    refine = qwen4_qsa_stream_topk_refine2<TYPE_K, true>;
                }
            }
            ggml_cuda_kernel_launch(refine,
                ggml_cuda_kernel_launch_params(grid, block, 0, stream),
                q_d, k_d, cells_d, w_d, m_d, s_coarse, gmax, k_norm, k_max_norms, tok_bound,
                global_k_overflow, fb_tok, any_fallback, row_todo, top_k_d, trace_stats,
                n_batch, n_pool, s_stride, g_stride, n_cells, nem3, k_top, range_mask,
                nbq1, nbq2, nbq3, nbk1, nbw1, nbw3, nbm1, nbm3, checks_cert);
            CUDA_CHECK(cudaGetLastError());
        }
        ggml_cuda_kernel_launch(do_trace ? qwen4_qsa_stream_topk_refine<TYPE_K, true> : qwen4_qsa_stream_topk_refine<TYPE_K, false>,
            ggml_cuda_kernel_launch_params(grid, block, 0, stream),
            q_d, k_d, cells_d, w_d, m_d, s_coarse, k_norm, k_max_norms, tok_bound,
            global_k_overflow, fb_tok, any_fallback, top_k_d, trace_stats, row_todo,
            n_batch, n_pool, s_stride, n_cells, nem3, k_top, range_mask,
            nbq1, nbq2, nbq3, nbk1, nbw1, nbw3, nbm1, nbm3, checks_cert);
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
            nbq1, nbq2, nbq3, nbk1, nbw1, nbw3, nbm1, nbm3, checks_cert);
        CUDA_CHECK(cudaGetLastError());
    }

    if (dbg_copy) {
        if (dbg->s_coarse) {
            CUDA_CHECK(cudaMemcpyAsync(dbg->s_coarse, s_coarse, size_t(n_rows) * s_stride * sizeof(half), cudaMemcpyDeviceToHost, stream));
        }
        if (dbg->k_norm) {
            CUDA_CHECK(cudaMemcpyAsync(dbg->k_norm, k_norm, size_t(n_pool) * sizeof(float2), cudaMemcpyDeviceToHost, stream));
        }
        if (dbg->ctrl) {
            CUDA_CHECK(cudaMemcpyAsync(dbg->ctrl, ctrl, 4 * sizeof(uint32_t), cudaMemcpyDeviceToHost, stream));
        }
        if (dbg->gmax && gmax != nullptr) {
            CUDA_CHECK(cudaMemcpyAsync(dbg->gmax, gmax, size_t(n_rows) * g_stride * sizeof(half), cudaMemcpyDeviceToHost, stream));
        }
        if (dbg->fb_tok) {
            CUDA_CHECK(cudaMemcpyAsync(dbg->fb_tok, fb_tok, size_t(n_rows) * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }

    // Trace readback synchronizes the stream, which would abort a graph capture.
    bool stats_readback = do_trace;
#ifdef USE_CUDA_GRAPH
    if (stats_readback) {
        cudaStreamCaptureStatus capture_status = cudaStreamCaptureStatusNone;
        CUDA_CHECK(cudaStreamIsCapturing(stream, &capture_status));
        stats_readback = capture_status == cudaStreamCaptureStatusNone;
    }
#endif // USE_CUDA_GRAPH
    if (stats_readback) {
        uint32_t st[QSA_TK_ST_COUNT] = { 0 };
        CUDA_CHECK(cudaMemcpyAsync(st, trace_stats, sizeof(st), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        if (trace_pa) {
            GGML_LOG_INFO("QWEN4_QSA_PA32_RETRY %s span=%u value=%u\n", op_name, st[QSA_TK_ST_PA_SPAN], st[QSA_TK_ST_PA_VALUE]);
        }
        const double refined_rows = double(std::max<int64_t>(1, n_rows - int64_t(st[2]) - int64_t(st[3])));
        GGML_LOG_INFO("QWEN4_QSA_INDEXER_TOPK_STATS %s rows=%ld k=%d pool=%d avg_band=%.1f max_band=%u fast_exit=%u fb_rows=%u cand_ovf=%u avg_merges=%.2f\n",
            op_name, long(n_rows), k_top, n_pool,
            double(st[0]) / refined_rows, st[1], st[2], st[3], st[4], double(st[5]) / double(n_rows));
        {
            // block time of thread 0 per phase (wall clock), summed over the rows of the call
            static int wall_khz = 0;
            if (wall_khz == 0) {
                CUDA_CHECK(hipDeviceGetAttribute(&wall_khz, hipDeviceAttributeWallClockRate, ctx.device));
            }
            const double ms = 1.0 / std::max(1, wall_khz);
            const double pa      = double(std::max<uint32_t>(1, st[QSA_TK_ST_PA_ROWS] + st[QSA_TK_ST_PA_OVF]));
            const double pa_cand = double(std::max<uint32_t>(1, st[QSA_TK_ST_PA_ROWS] + st[QSA_TK_ST_PA_OVF] - st[QSA_TK_ST_PA_GOVF]));
            GGML_LOG_INFO("QWEN4_QSA_TOPK_SPLIT_STATS %s kernel=%s rows=%ld pool=%d pa_rows=%u pa_ovf=%u pa_few=%u pa_avg_cand=%.1f pa_avg_groups=%.1f "
                "blk_ms_seed=%.3f blk_ms_scan=%.3f blk_ms_flush=%.3f blk_ms_band=%.3f blk_ms_refine=%.3f blk_ms_sort=%.3f "
                "blk_ms_pa1=%.3f blk_ms_pa2=%.3f blk_ms_pa3=%.3f blk_ms_pa4=%.3f blk_ms_pa=%.3f pa_govf=%u\n",
                op_name, stream2 ? "stream2" : "stream", long(n_rows), n_pool, st[QSA_TK_ST_PA_ROWS], st[QSA_TK_ST_PA_OVF], st[QSA_TK_ST_PA_FEW],
                st[QSA_TK_ST_PA_CAND] / pa_cand, st[QSA_TK_ST_PA_GROUPS] / pa,
                st[QSA_TK_ST_T_SEED] * ms, st[QSA_TK_ST_T_SCAN] * ms, st[QSA_TK_ST_T_FLUSH] * ms, st[QSA_TK_ST_T_BAND] * ms,
                st[QSA_TK_ST_T_REFINE] * ms, st[QSA_TK_ST_T_SORT] * ms,
                st[QSA_TK_ST_T_PA1] * ms, st[QSA_TK_ST_T_PA2] * ms, st[QSA_TK_ST_T_PA3] * ms, st[QSA_TK_ST_T_PA4] * ms, st[QSA_TK_ST_T_PA] * ms,
                st[QSA_TK_ST_PA_GOVF]);
        }
    }
}

} // namespace

uint8_t * qwen4_qsa_ws_tail(const ggml_tensor * dst, const int slot_ws, const size_t ws) {
    const int32_t flag = ggml_get_op_params_i32(dst, slot_ws);
    if (flag == 0) {
        return nullptr;
    }
    const char * why   = nullptr;
    size_t       alloc = 0;
    uintptr_t    ptr   = 0;
    if (flag != ggml_qwen4_qsa_ws_granted) {
        why = "the allocation of the output did not include the workspace (flag set after the allocation)";
    } else if (dst->view_src != nullptr || dst->buffer == nullptr || dst->data == nullptr) {
        why = "the output is a view or has no buffer";
    } else {
        // the launch must fit in what the buffer granted at the allocation (its record), not in a size computed again from the
        // descriptor now: the op params or shapes may have changed since (the layout of the launch and that of the allocation size are
        // computed apart)
        const qwen4_qsa_ws_record * rec = ggml_cuda_qsa_ws_record(dst);
        alloc = rec != nullptr ? rec->alloc : 0;
        why = qwen4_qsa_ws_tail_check(rec, reinterpret_cast<uintptr_t>(dst->data), ggml_nbytes(dst), ws,
            reinterpret_cast<uintptr_t>(ggml_backend_buffer_get_base(dst->buffer)), ggml_backend_buffer_get_size(dst->buffer), ptr);
    }
    if (why != nullptr) {
        static std::atomic<int> n_miss { 0 };
        const int n = ++n_miss;
        if (n == 1 || ggml_kperf_trace(GGML_KPERF_QWEN4_QSA_WS_ALLOC)) {
            GGML_LOG_WARN("QWEN4_QSA_WS_MISS %s ws=%zu alloc=%zu nbytes=%zu miss=%d ne=%" PRId64 "x%" PRId64 "x%" PRId64 "x%" PRId64 ": %s, the workspace comes from the pool\n",
                dst->name, ws, alloc, ggml_nbytes(dst), n, dst->ne[0], dst->ne[1], dst->ne[2], dst->ne[3], why);
        }
        return nullptr;
    }
    if (ggml_kperf_trace(GGML_KPERF_QWEN4_QSA_WS_ALLOC)) {
        GGML_LOG_INFO("QWEN4_QSA_WS_HIT %s ws=%zu alloc=%zu nbytes=%zu ne=%" PRId64 "x%" PRId64 "x%" PRId64 "x%" PRId64 "\n",
            dst->name, ws, alloc, ggml_nbytes(dst), dst->ne[0], dst->ne[1], dst->ne[2], dst->ne[3]);
    }
    return reinterpret_cast<uint8_t *>(ptr);
}

bool qwen4_qsa_ws_grant(ggml_tensor * tensor) {
    const int slot = ggml_qwen4_is_qsa_indexer_topk(tensor) ? ggml_qwen4_qsa_indexer_topk_slot_ws :
                     ggml_qwen4_is_qsa_pfattn(tensor)       ? ggml_qwen4_qsa_pfattn_slot_ws :
                     ggml_qwen4_is_qsa_tok(tensor)          ? ggml_qwen4_qsa_tok_slot_ws : -1;
    if (slot >= 0 && ggml_get_op_params_i32(tensor, slot) != 0) {
        ggml_set_op_params_i32(tensor, slot, ggml_qwen4_qsa_ws_granted);
        return true;
    }
    return false;
}

size_t qwen4_qsa_indexer_topk_ws_size(const int device, const ggml_tensor * dst) {
    if (!ggml_qwen4_is_qsa_indexer_topk(dst) || ggml_get_op_params_i32(dst, ggml_qwen4_qsa_indexer_topk_slot_ws) == 0) {
        return 0;
    }
    // the launch runs on gfx1103 only (qwen4_qsa_indexer_topk_supported): no workspace on other devices
    const auto & info = ggml_cuda_info().devices[device];
    if (info.warp_size != 32 || info.cc != GGML_CUDA_CC_OFFSET_AMD + 0x1103) {
        return 0;
    }
    const ggml_tensor * q          = dst->src[0];
    const ggml_tensor * pool_cells = dst->src[2];
    if (q == nullptr || pool_cells == nullptr || q->ne[2] <= 0 || q->ne[3] <= 0 || pool_cells->ne[0] <= 0) {
        return 0;
    }
    // with the parts of qwen4.qsa_topk_stream2, the larger layout: the size does not depend on the entries that are on
    return qsa_topk_ws_layout(q->ne[2] * q->ne[3], int(pool_cells->ne[0]), true).size();
}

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

    const bool stream2 = ggml_kperf_on(GGML_KPERF_QWEN4_QSA_TOPK_STREAM2);
    if (ggml_kperf_trace(GGML_KPERF_QWEN4_QSA_INDEXER_TOPK) || (stream2 && ggml_kperf_trace(GGML_KPERF_QWEN4_QSA_TOPK_STREAM2))) {
        // the coarse kernel of launch_cert_v2_typed, also the one that the test hook chooses (v3e: with qwen4.qsa_coarse_epi;
        // stage2 / stage2_nogmax: the timing hooks without the later stages, nogmax without the group maxima)
        const qwen4_qsa_topk_debug * dbg = qsa_topk_debug_req;
        const int  hook   = dbg != nullptr && k_table->type == GGML_TYPE_Q8_0 ? dbg->coarse : 0;
        const bool epi_ok = range_mask && qsa_coarse_epi_ok(range_mask, n_pool);
        const bool v3     = dbg != nullptr ? dbg->coarse == 1 || dbg->coarse == 3 : qsa_coarse_v3_on(n_batch, n_pool);
        const bool epi    = epi_ok && (dbg != nullptr ? dbg->coarse == 3 : ggml_kperf_on(GGML_KPERF_QWEN4_QSA_COARSE_EPI));
        const char * mode =
            hook == 2 ? "v3_stage2" :
            hook == 4 ? "v3_stage2_nogmax" :
            hook == 5 ? (epi_ok ? "v3e_stage2_nogmax" : "v3_stage2_nogmax") :
            v3 ? (epi ? "v3e_kreg16x256" : "v3_kreg16x256") :
            (n_batch < 48 || n_pool < 4096) ? "v2_persk32x64" : "v2_persk64x128";
        GGML_LOG_INFO("QWEN4_QSA_INDEXER_TOPK_HIT %s T=%d H=%d pool=%d k=%d s=%d K %s mode=%s range=%d stream2=%d\n",
            dst->name, n_batch, n_head, n_pool, k_top, n_stream, ggml_type_name(k_table->type), mode, int(range_mask), int(stream2));
    }

    switch (k_table->type) {
        case GGML_TYPE_Q8_0:
            launch_cert_v2_typed<GGML_TYPE_Q8_0>(ctx, dst, q_d, k_d, cells_d, w_d, m_d, top_k_d,
                n_batch, n_pool, n_cells, n_stream, nem3, k_top, range_mask,
                q->nb[1], q->nb[2], q->nb[3], k_table->nb[1], weights->nb[1], weights->nb[3], pool_mask->nb[1], pool_mask->nb[3]);
            break;
        case GGML_TYPE_F16:
            launch_cert_v2_typed<GGML_TYPE_F16>(ctx, dst, q_d, k_d, cells_d, w_d, m_d, top_k_d,
                n_batch, n_pool, n_cells, n_stream, nem3, k_top, range_mask,
                q->nb[1], q->nb[2], q->nb[3], k_table->nb[1], weights->nb[1], weights->nb[3], pool_mask->nb[1], pool_mask->nb[3]);
            break;
        case GGML_TYPE_BF16:
            launch_cert_v2_typed<GGML_TYPE_BF16>(ctx, dst, q_d, k_d, cells_d, w_d, m_d, top_k_d,
                n_batch, n_pool, n_cells, n_stream, nem3, k_top, range_mask,
                q->nb[1], q->nb[2], q->nb[3], k_table->nb[1], weights->nb[1], weights->nb[3], pool_mask->nb[1], pool_mask->nb[3]);
            break;
        case GGML_TYPE_F32:
            launch_cert_v2_typed<GGML_TYPE_F32>(ctx, dst, q_d, k_d, cells_d, w_d, m_d, top_k_d,
                n_batch, n_pool, n_cells, n_stream, nem3, k_top, range_mask,
                q->nb[1], q->nb[2], q->nb[3], k_table->nb[1], weights->nb[1], weights->nb[3], pool_mask->nb[1], pool_mask->nb[3]);
            break;
        default:
            GGML_ABORT("unsupported k_table type in qwen4_qsa_indexer_topk_launch");
    }
}

bool qwen4_qsa_indexer_topk_debug(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const qwen4_qsa_topk_debug & dbg) {
    if (!qwen4_qsa_indexer_topk_supported(ctx.device, dst) || dbg.coarse < 0 || dbg.coarse > 5 ||
            ((dbg.coarse == 2 || dbg.coarse >= 4) && dst->src[1]->type != GGML_TYPE_Q8_0)) {
        return false;
    }
    qsa_topk_debug_req = &dbg;
    qwen4_qsa_indexer_topk_launch(ctx, dst);
    qsa_topk_debug_req = nullptr;
    return true;
}

#endif // defined(GGML_USE_HIP) && defined(GGML_HIP_GFX1103_FAST)
