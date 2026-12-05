#include "qwen4-qsa-indexer.cuh"

#if defined(GGML_USE_HIP) && defined(GGML_HIP_GFX1103_FAST)

#include "ggml-kperf.h"
#include "ggml-qwen4-qsa.h"
#include "mma.cuh"
#include "top-k.cuh"

#include <cstdint>

namespace {

constexpr int QSA_IDX_EMBD   = 128;
constexpr int QSA_CERT_B_CAP = 2048;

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
// Sync note: shared by qwen4_qsa_indexer_wmma_cert, qwen4_qsa_cert_refine, and qwen4_qsa_indexer_tile_cond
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

// ============================================================================
// Certified Coarse-to-Exact WMMA Indexer fused with Top-K (qwen4.qsa_indexer_topk)
// ============================================================================
// Pipeline (0 host syncs, HIP-graph capturable, 0-ULP bit-exact live top-k set vs stock
// gather_pooled + lightning_indexer_kernel_tile + top_k_radix_cuda on n_head == 4, T >= 8):
//   1) qwen4_qsa_indexer_wmma_cert: FP16 WMMA coarse scores s_wmma[n_rows, n_pool]
//      using the exact half-staged K of lightning_indexer_kernel_tile (E_k(p) == 0 for all normal
//      keys across Q8_0/F16/BF16/F32; E_k(p) captures only FP16 subnormal K FTZ residuals!)
//      + per-pool (N_k, E_k) & global max (N_{k,max}, E_{k,max}) in blockIdx.y==0,z==0
//      + per-token (A_t, B_t) Cauchy-Schwarz bound constants in blockIdx.x==0
//      + NaN/Inf/FP16-range overflow flags -> global_k_overflow / fallback_tok[row].
//   2) ggml_cuda_top_k_radix_with_threshold: exact radix top-k on s_wmma -> top_k + tau_wmma[row].
//   3) qwen4_qsa_cert_refine: 1-pass exact (m_in, M_out) certificate with monotonic pre-filter
//      (zero second scan of s_wmma!) -> exact sequential FMA refinement (qsa_score_tile_exact)
//      of boundary band B = B_in U B_out -> descending LDS bitonic sort with lowest-index
//      tie-breaking -> in-place top_k update (invisible -inf slots encoded as -1).
//   4) qwen4_qsa_indexer_tile_cond + qwen4_qsa_fallback_topk: device-side conditional exact
//      fallback matching lightning_indexer_kernel_tile if global_k_overflow || any_fallback.

namespace {

template <int BM, int BN, int WARPS_M, int WARPS_N, ggml_type TYPE_K>
__launch_bounds__(WARPS_M * WARPS_N * WARP_SIZE, 1)
static __global__ void qwen4_qsa_indexer_wmma_cert(
        const float   * __restrict__ Q,
        const char    * __restrict__ K_table,
        const int32_t * __restrict__ pool_cells,
        const float   * __restrict__ W,
        const char    * __restrict__ M,
        float         * __restrict__ s_wmma,
        float2        * __restrict__ k_norm,
        uint32_t      * __restrict__ k_max_norms,
        float2        * __restrict__ tok_bound,
        int32_t       * __restrict__ global_k_overflow,
        int32_t       * __restrict__ fallback_tok,
        const int n_head,
        const int n_batch,
        const int n_pool,
        const int n_cells,
        const int nem3,
        const bool range_mask,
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
    const bool do_k_norm    = (blockIdx.y == 0 && blockIdx.z == 0);
    const bool do_tok_bound = (blockIdx.x == 0);

    __shared__ int32_t cell_shared[BN];
    __shared__ half    k_shared[BN][N_EMBD_PADDED];
    __shared__ half    q_shared[BM][N_EMBD_PADDED];
    __shared__ float   w_shared[BM];
    __shared__ float   tok_A[BM];
    __shared__ float   tok_B[BM];
    __shared__ int32_t tok_bad[BM];

    // Phase 1: stage BN cell indices and half-staged keys (exact match to lightning_indexer_kernel_tile,
    // with FP16 subnormals flushed to 0.0h for WMMA and captured in E_k(p)).
    for (int i = tid; i < BN; i += THREADS_PER_BLOCK) {
        const int i_kv = start_kv + i;
        cell_shared[i] = (i_kv < n_pool) ? pool_cells[i_kv] : -1;
    }
    if (do_tok_bound && tid < BM) {
        tok_A[tid]   = 0.0f;
        tok_B[tid]   = 0.0f;
        tok_bad[tid] = 0;
    }
    __syncthreads();

    constexpr int N_K_VEC4 = BN * (QSA_IDX_EMBD / 4);
#pragma unroll 1
    for (int i = tid; i < N_K_VEC4; i += THREADS_PER_BLOCK) {
        const int r  = i >> 5;
        const int c4 = i & 31;
        const int32_t cell = cell_shared[r];
        half2 lo, hi;
        qsa_load_k_tile_h2<TYPE_K>(K_table, cell, n_cells, nbk1, c4, lo, hi);
        const float2 fl = __half22float2(lo);
        const float2 fh = __half22float2(hi);
        half h0, h1, h2s, h3;
        bool bad = false;
        float dummy;
        qsa_f32_to_f16_ftz(fl.x, h0,  dummy, bad);
        qsa_f32_to_f16_ftz(fl.y, h1,  dummy, bad);
        qsa_f32_to_f16_ftz(fh.x, h2s, dummy, bad);
        qsa_f32_to_f16_ftz(fh.y, h3,  dummy, bad);
        __align__(8) half2 h2[2];
        h2[0] = make_half2(h0,  h1);
        h2[1] = make_half2(h2s, h3);
        ggml_cuda_memcpy_1<8>(&k_shared[r][c4 * 4], h2);
    }

    if (do_k_norm) {
        float local_max_n = 0.0f;
        float local_max_e = 0.0f;
        bool  local_bad   = false;
        for (int r = tid; r < BN; r += THREADS_PER_BLOCK) {
            const int i_kv = start_kv + r;
            if (i_kv >= n_pool) {
                continue;
            }
            const int32_t cell = cell_shared[r];
            float n_sq = 0.0f;
            float e_sq = 0.0f;
            if (cell >= 0 && cell < n_cells) {
                for (int c4 = 0; c4 < 32; ++c4) {
                    half2 lo, hi;
                    qsa_load_k_tile_h2<TYPE_K>(K_table, cell, n_cells, nbk1, c4, lo, hi);
                    const float2 fl = __half22float2(lo);
                    const float2 fh = __half22float2(hi);
                    auto acc_k = [&](float v) {
                        half  hh;
                        float rr;
                        qsa_f32_to_f16_ftz(v, hh, rr, local_bad);
                        n_sq = fmaf(v,  v,  n_sq);
                        e_sq = fmaf(rr, rr, e_sq);
                    };
                    acc_k(fl.x); acc_k(fl.y); acc_k(fh.x); acc_k(fh.y);
                }
            }
            const float nk = sqrtf(n_sq);
            const float ek = sqrtf(e_sq);
            k_norm[i_kv] = make_float2(nk, ek);
            local_max_n  = fmaxf(local_max_n, nk);
            local_max_e  = fmaxf(local_max_e, ek);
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

    const char * q_stream = reinterpret_cast<const char *>(Q) + i_stream * nbq3;
    const char * w_stream = reinterpret_cast<const char *>(W) + i_stream * nbw3;
    const char * m_stream = reinterpret_cast<const char *>(M) + (i_stream % nem3) * nbm3;

    tile_qk score[TN][TM]; // zero-initialized

    // Phase 2: iterate over heads, staging subnormal-flushed Q_h and W_h, accumulating ReLU(K @ Q_h^T) * W_h.
    constexpr int N_Q_VEC4 = BM * (QSA_IDX_EMBD / 4);
    for (int h = 0; h < n_head; ++h) {
        if (tid < BM) {
            const int i_batch = start_batch + tid;
            w_shared[tid] = (i_batch < n_batch)
                ? reinterpret_cast<const float *>(w_stream + i_batch * nbw1)[h]
                : 0.0f;
        }

#pragma unroll 1
        for (int i = tid; i < N_Q_VEC4; i += THREADS_PER_BLOCK) {
            const int r  = i >> 5;
            const int c4 = i & 31;
            const int i_batch = start_batch + r;
            __align__(8) half2 h2[2];
            if (i_batch < n_batch) {
                const float4 qv = *reinterpret_cast<const float4 *>(q_stream + h * nbq1 + i_batch * nbq2 + c4 * sizeof(float4));
                half h0, h1, h2s, h3;
                bool bad = false;
                float dummy;
                qsa_f32_to_f16_ftz(qv.x, h0,  dummy, bad);
                qsa_f32_to_f16_ftz(qv.y, h1,  dummy, bad);
                qsa_f32_to_f16_ftz(qv.z, h2s, dummy, bad);
                qsa_f32_to_f16_ftz(qv.w, h3,  dummy, bad);
                h2[0] = make_half2(h0,  h1);
                h2[1] = make_half2(h2s, h3);
            } else {
                h2[0] = make_half2(0.0f, 0.0f);
                h2[1] = h2[0];
            }
            ggml_cuda_memcpy_1<8>(&q_shared[r][c4 * 4], h2);
        }

        __syncthreads();

        if (do_tok_bound && tid < BM) {
            const int i_batch = start_batch + tid;
            if (i_batch < n_batch) {
                const float aw = fabsf(w_shared[tid]);
                bool bad = !(aw <= 1e10f);
                const float4 * qp = reinterpret_cast<const float4 *>(q_stream + h * nbq1 + i_batch * nbq2);
                float q_sq = 0.0f, qh_sq = 0.0f, eq_sq = 0.0f;
                auto acc_q = [&](float v) {
                    half  hh;
                    float rr;
                    qsa_f32_to_f16_ftz(v, hh, rr, bad);
                    const float fh = __half2float(hh);
                    q_sq  = fmaf(v,  v,  q_sq);
                    qh_sq = fmaf(fh, fh, qh_sq);
                    eq_sq = fmaf(rr, rr, eq_sq);
                };
                for (int c4 = 0; c4 < 32; ++c4) {
                    const float4 qv = qp[c4];
                    acc_q(qv.x); acc_q(qv.y); acc_q(qv.z); acc_q(qv.w);
                }
                if (bad) {
                    tok_bad[tid] = 1;
                } else {
                    constexpr float C_F32 = 1.6e-5f;
                    const float qn  = sqrtf(q_sq);
                    const float qhn = sqrtf(qh_sq);
                    const float eqn = sqrtf(eq_sq);
                    tok_A[tid] += aw * fmaf(C_F32, qn + qhn, eqn);
                    tok_B[tid] += aw * ((1.0f + C_F32) * qhn);
                }
            }
        }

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

    if (do_tok_bound && tid < BM) {
        const int i_batch = start_batch + tid;
        if (i_batch < n_batch) {
            const int row = i_stream * n_batch + i_batch;
            tok_bound[row] = make_float2(tok_A[tid], tok_B[tid]);
            if (tok_bad[tid]) {
                fallback_tok[row] = 1;
            }
        }
    }

    // Phase 3: write contiguous s_wmma[row, i_kv] and check M for non-(-inf) non-finite values.
#pragma unroll
    for (int tm = 0; tm < TM; ++tm) {
        const int t_base = start_batch + (warp_m * TM + tm) * MMA_DIM;
#pragma unroll
        for (int l = 0; l < tile_qk::ne; ++l) {
            const int i_batch = t_base + tile_qk::get_i(l);
            if (i_batch >= n_batch) {
                continue;
            }
            const int    row    = i_stream * n_batch + i_batch;
            const char * m_row  = m_stream + i_batch * nbm1;
            const int2   pr     = range_mask ? *reinterpret_cast<const int2 *>(m_row) : make_int2(0, 0);
            float      * s_row  = s_wmma + size_t(row) * n_pool;
            const int    k_lane = tile_qk::get_j(l);
#pragma unroll
            for (int tn = 0; tn < TN; ++tn) {
                const int i_kv = start_kv + (warp_n * TN + tn) * MMA_DIM + k_lane;
                if (i_kv < n_pool) {
                    const float mv = range_mask
                        ? ((i_kv >= pr.x && i_kv < pr.x + pr.y) ? 0.0f : -INFINITY)
                        : __half2float(reinterpret_cast<const half *>(m_row)[i_kv]);
                    if (!range_mask && !(mv == -INFINITY) && !isfinite(mv)) {
                        fallback_tok[row] = 1;
                    }
                    s_row[i_kv] = score[tn][tm].x[l] + mv;
                }
            }
        }
    }
}

// Kernel 3: 1-pass certificate + exact F32 boundary-band refinement + LDS bitonic tie-exact merge.
template <ggml_type TYPE_K>
static __global__ void qwen4_qsa_cert_refine(
        const float   * __restrict__ Q,
        const char    * __restrict__ K_table,
        const int32_t * __restrict__ pool_cells,
        const float   * __restrict__ W,
        const char    * __restrict__ M,
        const float   * __restrict__ s_wmma,
        const float2  * __restrict__ k_norm,
        const uint32_t* __restrict__ k_max_norms,
        const float2  * __restrict__ tok_bound,
        const uint32_t* __restrict__ tau_wmma,
        const int32_t * __restrict__ global_k_overflow,
        int32_t       * __restrict__ fallback_tok,
        int32_t       * __restrict__ any_fallback,
        int32_t       * __restrict__ top_k,
        const int n_head,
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
    constexpr int NWARPS = 8;
    const int row      = blockIdx.x;
    const int i_lane   = threadIdx.x;
    const int i_warp   = threadIdx.y;
    const int tid      = i_warp * WARP_SIZE + i_lane;

    if (*global_k_overflow != 0 || fallback_tok[row] != 0) {
        if (tid == 0) {
            *any_fallback = 1;
        }
        return;
    }

    const int i_stream = row / n_batch;
    const int i_batch  = row - i_stream * n_batch;

    const float * s_row     = s_wmma + size_t(row) * n_pool;
    int32_t     * top_k_row = top_k  + size_t(row) * k_top;

    const uint32_t tau    = tau_wmma[row];
    const int32_t  p_tie  = top_k_row[k_top - 1];
    const float2   tb     = tok_bound[row];
    const float    A_t    = tb.x;
    const float    B_t    = tb.y;
    const float    nk_max = __uint_as_float(k_max_norms[0]);
    const float    ek_max = __uint_as_float(k_max_norms[1]);
    const float    s_tau  = qsa_ordered_to_float(tau);
    const float    d_max  = qsa_cert_delta(A_t, B_t, nk_max, ek_max);
    // Monotonic lower bound on m_in = min_{p in S_in} L_p (with extra 1e-5 relative guard for F32 subtraction rounding).
    const float    m_lo   = (s_tau == -INFINITY)
        ? -INFINITY
        : (s_tau - qsa_cert_eps(s_tau, d_max) - fmaf(1e-5f, fabsf(s_tau), 1e-11f));

    __shared__ int32_t sh_in_slots[QSA_CERT_B_CAP];
    __shared__ int32_t sh_band_pool[QSA_CERT_B_CAP];
    __shared__ union {
        int32_t  cand_out[QSA_CERT_B_CAP];
        uint64_t sort_keys[QSA_CERT_B_CAP];
    } sh;
    __shared__ float sh_warp_min[NWARPS];
    __shared__ float sh_warp_max[NWARPS];
    __shared__ float sh_m_in;
    __shared__ float sh_M_out;
    __shared__ int   sh_cand_cnt;
    __shared__ int   sh_cand_overflow;
    __shared__ int   sh_n_bin;
    __shared__ int   sh_n_bout;
    __shared__ int   sh_band_overflow;

    if (tid == 0) {
        sh_cand_cnt      = 0;
        sh_cand_overflow = 0;
    }
    __syncthreads();

    // Phase A: 1-pass scan over visible s_row range to compute exact (m_in, M_out) and pre-filter cand_out.
    const char * m_row_a = M + (i_stream % nem3) * nbm3 + i_batch * nbm1;
    int p_lo = 0;
    int p_hi = n_pool;
    if (range_mask) {
        const int2 pr = *reinterpret_cast<const int2 *>(m_row_a);
        const int64_t lo64 = pr.x > 0 ? int64_t(pr.x) : 0;
        const int64_t hi64 = int64_t(pr.x) + (pr.y > 0 ? int64_t(pr.y) : 0);
        p_lo = int(lo64 < n_pool ? lo64 : n_pool);
        p_hi = int(hi64 < n_pool ? (hi64 > p_lo ? hi64 : p_lo) : n_pool);
    }

    float th_min_in  =  INFINITY;
    float th_max_out = -INFINITY;
    for (int p = p_lo + tid; p < p_hi; p += 256) {
        const float    s    = s_row[p];
        const uint32_t ord  = qsa_float_to_ordered(s);
        const bool     in_s = (ord > tau) || (ord == tau && p <= p_tie);
        float L_p = -INFINITY;
        float U_p = -INFINITY;
        if (s != -INFINITY) {
            const float2 kn  = k_norm[p];
            const float  eps = qsa_cert_eps(s, qsa_cert_delta(A_t, B_t, kn.x, kn.y));
            L_p = s - eps;
            U_p = s + eps;
        }
        if (in_s) {
            th_min_in = fminf(th_min_in, L_p);
        } else {
            th_max_out = fmaxf(th_max_out, U_p);
            if (s != -INFINITY && U_p >= m_lo) {
                const int idx = atomicAdd(&sh_cand_cnt, 1);
                if (idx < QSA_CERT_B_CAP) {
                    sh.cand_out[idx] = p;
                } else {
                    sh_cand_overflow = 1;
                }
            }
        }
    }

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        th_min_in  = fminf(th_min_in,  __shfl_xor(th_min_in,  off, 32));
        th_max_out = fmaxf(th_max_out, __shfl_xor(th_max_out, off, 32));
    }
    if (i_lane == 0) {
        sh_warp_min[i_warp] = th_min_in;
        sh_warp_max[i_warp] = th_max_out;
    }
    __syncthreads();

    if (tid == 0) {
        float m_in  =  INFINITY;
        float M_out = -INFINITY;
#pragma unroll
        for (int w = 0; w < NWARPS; ++w) {
            m_in  = fminf(m_in,  sh_warp_min[w]);
            M_out = fmaxf(M_out, sh_warp_max[w]);
        }
        sh_m_in          = m_in;
        sh_M_out         = M_out;
        sh_n_bin         = 0;
        sh_n_bout        = 0;
        sh_band_overflow = 0;
    }
    __syncthreads();

    const float m_in  = sh_m_in;
    const float M_out = sh_M_out;

    // Fast certified exit: either all S_out are -inf (nv <= k) or every S_in strictly beats every S_out.
    if (M_out == -INFINITY || m_in > M_out) {
        for (int slot = tid; slot < k_top; slot += 256) {
            const int32_t p = top_k_row[slot];
            if (p < 0 || p >= n_pool || !(s_row[p] > -INFINITY)) {
                top_k_row[slot] = -1;
            }
        }
        return;
    }

    // Phase B1: collect B_in directly from top_k_row[0..k_top-1].
    for (int slot = tid; slot < k_top; slot += 256) {
        const int32_t p = top_k_row[slot];
        const float   s = s_row[p];
        float L_p = -INFINITY;
        if (s != -INFINITY) {
            const float2 kn = k_norm[p];
            L_p = s - qsa_cert_eps(s, qsa_cert_delta(A_t, B_t, kn.x, kn.y));
        }
        if (L_p <= M_out) {
            const int pos = atomicAdd(&sh_n_bin, 1);
            if (pos < QSA_CERT_B_CAP) {
                sh_in_slots[pos]  = slot;
                sh_band_pool[pos] = p;
            } else {
                sh_band_overflow = 1;
            }
        }
    }
    __syncthreads();

    const int n_bin = sh_n_bin;

    // Phase B2: filter cand_out (or exact re-scan if outlier N_{k,max} overflowed cand_out) into B_out.
    if (sh_band_overflow == 0) {
        if (sh_cand_overflow == 0) {
            const int n_cand = sh_cand_cnt;
            for (int i = tid; i < n_cand; i += 256) {
                const int32_t p  = sh.cand_out[i];
                const float   s  = s_row[p];
                const float2  kn = k_norm[p];
                const float   U_p = s + qsa_cert_eps(s, qsa_cert_delta(A_t, B_t, kn.x, kn.y));
                if (U_p >= m_in) {
                    const int pos = n_bin + atomicAdd(&sh_n_bout, 1);
                    if (pos < QSA_CERT_B_CAP) {
                        sh_band_pool[pos] = p;
                    } else {
                        sh_band_overflow = 1;
                    }
                }
            }
        } else {
            for (int p = p_lo + tid; p < p_hi; p += 256) {
                const float    s    = s_row[p];
                const uint32_t ord  = qsa_float_to_ordered(s);
                const bool     in_s = (ord > tau) || (ord == tau && p <= p_tie);
                if (!in_s && s != -INFINITY) {
                    const float2 kn  = k_norm[p];
                    const float  U_p = s + qsa_cert_eps(s, qsa_cert_delta(A_t, B_t, kn.x, kn.y));
                    if (U_p >= m_in) {
                        const int pos = n_bin + atomicAdd(&sh_n_bout, 1);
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
    __syncthreads();

    const int n_bout = sh_n_bout;
    const int n_band = n_bin + n_bout;
    if (sh_band_overflow != 0 || n_band > QSA_CERT_B_CAP) {
        if (tid == 0) {
            fallback_tok[row] = 1;
            *any_fallback     = 1;
        }
        return;
    }
    if (n_bin == 0 || n_bout == 0) {
        for (int slot = tid; slot < k_top; slot += 256) {
            const int32_t p = top_k_row[slot];
            if (p < 0 || p >= n_pool || !(s_row[p] > -INFINITY)) {
                top_k_row[slot] = -1;
            }
        }
        return;
    }

    // Phase C: exact sequential FMA refinement of sh_band_pool[0..n_band-1] (1 thread/pool, matching
    // lightning_indexer_kernel_tile instruction-for-instruction). sh.cand_out is dead after the barrier above.
    const char  * q_tok = reinterpret_cast<const char *>(Q) + i_stream * nbq3 + i_batch * nbq2;
    const float * w_tok = reinterpret_cast<const float *>(reinterpret_cast<const char *>(W) + i_stream * nbw3 + i_batch * nbw1);
    const char  * m_row = M + (i_stream % nem3) * nbm3 + i_batch * nbm1;

    for (int bi = tid; bi < n_band; bi += 256) {
        const int32_t  p       = sh_band_pool[bi];
        const float    m_val   = qsa_mask_val(m_row, range_mask, p);
        const float    s_exact = qsa_score_tile_exact<TYPE_K>(
            q_tok, K_table, pool_cells[p], w_tok, m_val, n_head, n_cells, nbq1, nbk1);
        const uint32_t ord     = qsa_float_to_ordered(s_exact);
        // Descending sort key: higher ord first; ties broken by smaller p (~uint32_t(p) larger).
        sh.sort_keys[bi] = (uint64_t(ord) << 32) | uint64_t(~uint32_t(p));
    }

    int sort_n = 1;
    while (sort_n < n_band) {
        sort_n <<= 1;
    }
    for (int i = n_band + tid; i < sort_n; i += 256) {
        sh.sort_keys[i] = 0ULL;
    }
    __syncthreads();

    // Phase D: parallel descending LDS bitonic sort on sh.sort_keys[0..sort_n-1].
    for (int size = 2; size <= sort_n; size <<= 1) {
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            for (int idx = tid; idx < (sort_n >> 1); idx += 256) {
                const int      block = idx / stride;
                const int      rem   = idx - block * stride;
                const int      i0    = block * (stride << 1) + rem;
                const int      i1    = i0 + stride;
                const bool     desc  = ((i0 & size) == 0);
                const uint64_t a     = sh.sort_keys[i0];
                const uint64_t b     = sh.sort_keys[i1];
                if (desc ? (a < b) : (a > b)) {
                    sh.sort_keys[i0] = b;
                    sh.sort_keys[i1] = a;
                }
            }
            __syncthreads();
        }
    }

    // Phase E: overwrite only the n_bin boundary slots in top_k_row with the exact top n_bin winners.
    for (int j = tid; j < n_bin; j += 256) {
        const uint64_t kv  = sh.sort_keys[j];
        const float    val = qsa_ordered_to_float(uint32_t(kv >> 32));
        const int32_t  p   = int32_t(~uint32_t(kv & 0xFFFFFFFFu));
        top_k_row[sh_in_slots[j]] = (val > -INFINITY) ? p : -1;
    }
}

// Kernel 4a: conditional exact score recomputation matching lightning_indexer_kernel_tile for fallback rows.
template <ggml_type TYPE_K>
static __global__ void qwen4_qsa_indexer_tile_cond(
        const float   * __restrict__ Q,
        const char    * __restrict__ K_table,
        const int32_t * __restrict__ pool_cells,
        const float   * __restrict__ W,
        const char    * __restrict__ M,
        const int32_t * __restrict__ global_k_overflow,
        const int32_t * __restrict__ fallback_tok,
        const int32_t * __restrict__ any_fallback,
        float         * __restrict__ s_out,
        const int n_head,
        const int n_batch,
        const int n_pool,
        const int n_cells,
        const int nem3,
        const bool range_mask,
        const size_t nbq1, const size_t nbq2, const size_t nbq3,
        const size_t nbk1,
        const size_t nbw1, const size_t nbw3,
        const size_t nbm1, const size_t nbm3) {
    if (*global_k_overflow == 0 && *any_fallback == 0) {
        return;
    }
    const int i_stream = blockIdx.z;
    const int i_kv     = blockIdx.x * blockDim.x + threadIdx.x;
    if (i_kv >= n_pool) {
        return;
    }
    const bool    all_rows = (*global_k_overflow != 0);
    const int32_t cell     = pool_cells[i_kv];

    const char * q_stream = reinterpret_cast<const char *>(Q) + i_stream * nbq3;
    const char * w_stream = reinterpret_cast<const char *>(W) + i_stream * nbw3;
    const char * m_stream = M + (i_stream % nem3) * nbm3;

    for (int i_batch = 0; i_batch < n_batch; ++i_batch) {
        const int row = i_stream * n_batch + i_batch;
        if (!all_rows && fallback_tok[row] == 0) {
            continue;
        }
        const char  * q_tok = q_stream + i_batch * nbq2;
        const float * w_tok = reinterpret_cast<const float *>(w_stream + i_batch * nbw1);
        const char  * m_row = m_stream + i_batch * nbm1;
        s_out[size_t(row) * n_pool + i_kv] = qsa_score_tile_exact<TYPE_K>(
            q_tok, K_table, cell, w_tok, qsa_mask_val(m_row, range_mask, i_kv), n_head, n_cells, nbq1, nbk1);
    }
}

// Kernel 4b: conditional exact 4-pass radix top-k on fallback rows (lowest-index tie-breaking, -1 for !(v > -inf)).
static __global__ void qwen4_qsa_fallback_topk(
        const float   * __restrict__ s_exact,
        const int32_t * __restrict__ global_k_overflow,
        const int32_t * __restrict__ fallback_tok,
        int32_t       * __restrict__ top_k,
        const int n_pool,
        const int k_top) {
    const int row = blockIdx.x;
    if (*global_k_overflow == 0 && fallback_tok[row] == 0) {
        return;
    }
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const float * s_row     = s_exact + size_t(row) * n_pool;
    int32_t     * top_k_row = top_k   + size_t(row) * k_top;

    __shared__ int      hist[256];
    __shared__ uint32_t sh_prefix;
    __shared__ uint32_t sh_mask;
    __shared__ int      sh_rank;
    __shared__ int      sh_greater;
    __shared__ int      sh_warp_ties[8];

    uint32_t prefix      = 0;
    uint32_t prefix_mask = 0;
    int      rank        = k_top;

    for (int shift = 24; shift >= 0; shift -= 8) {
        hist[tid] = 0;
        __syncthreads();
        for (int p = tid; p < n_pool; p += 256) {
            const uint32_t key = qsa_float_to_ordered(s_row[p]);
            if ((key & prefix_mask) == prefix) {
                atomicAdd(&hist[(key >> shift) & 255u], 1);
            }
        }
        __syncthreads();
        if (tid == 0) {
            int bin = 255;
            while (bin > 0 && hist[bin] < rank) {
                rank -= hist[bin--];
            }
            prefix      |= uint32_t(bin) << shift;
            prefix_mask |= 255u << shift;
            sh_prefix    = prefix;
            sh_mask      = prefix_mask;
            sh_rank      = rank;
        }
        __syncthreads();
        prefix      = sh_prefix;
        prefix_mask = sh_mask;
        rank        = sh_rank;
    }

    if (tid == 0) {
        sh_greater = 0;
    }
    __syncthreads();

    for (int p = tid; p < n_pool; p += 256) {
        const float    val = s_row[p];
        const uint32_t key = qsa_float_to_ordered(val);
        if (key > prefix) {
            const int pos = atomicAdd(&sh_greater, 1);
            top_k_row[pos] = (val > -INFINITY) ? p : -1;
        }
    }

    int ties_written = 0;
    for (int base = 0; base < n_pool && ties_written < rank; base += 256) {
        const int  p      = base + tid;
        const bool is_tie = (p < n_pool) && (qsa_float_to_ordered(s_row[p]) == prefix);
        const ggml_cuda_thread_mask_t mask = ggml_cuda_ballot(is_tie);
        const int w_cnt = ggml_cuda_popc(mask);
        if (lane == 0) {
            sh_warp_ties[warp] = w_cnt;
        }
        __syncthreads();
        int w_off = 0;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (w < warp) {
                w_off += sh_warp_ties[w];
            }
        }
        const int lane_off = ggml_cuda_popc(mask & ((ggml_cuda_thread_mask_t(1) << lane) - 1));
        const int tie_pos  = ties_written + w_off + lane_off;
        if (is_tie && tie_pos < rank) {
            top_k_row[k_top - rank + tie_pos] = (s_row[p] > -INFINITY) ? p : -1;
        }
        int chunk_total = 0;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            chunk_total += sh_warp_ties[w];
        }
        ties_written += chunk_total;
        __syncthreads();
    }
}

template <ggml_type TYPE_K>
void launch_cert_typed(
        ggml_backend_cuda_context & ctx,
        const float * q_d, const char * k_d, const int32_t * cells_d, const float * w_d, const char * m_d,
        int32_t * top_k_d,
        const int n_head, const int n_batch, const int n_pool, const int n_cells, const int n_stream, const int nem3, const int k_top,
        const bool range_mask,
        const size_t nbq1, const size_t nbq2, const size_t nbq3,
        const size_t nbk1,
        const size_t nbw1, const size_t nbw3,
        const size_t nbm1, const size_t nbm3) {
    cudaStream_t stream = ctx.stream();
    const int64_t n_rows = int64_t(n_batch) * n_stream;

    // Single contiguous 256-byte-aligned pool workspace (LIFO VMM-safe, HIP-graph capturable).
    const size_t sz_s_wmma    = GGML_PAD(size_t(n_rows) * n_pool * sizeof(float), 256);
    const size_t sz_k_norm    = GGML_PAD(size_t(n_pool) * sizeof(float2),         256);
    const size_t sz_tok_bound = GGML_PAD(size_t(n_rows) * sizeof(float2),         256);
    const size_t sz_tau       = GGML_PAD(size_t(n_rows) * sizeof(uint32_t),       256);
    const size_t sz_fb_tok    = GGML_PAD(size_t(n_rows) * sizeof(int32_t),        256);
    const size_t sz_ctrl      = 256; // k_max_norms[2], global_k_overflow, any_fallback

    ggml_cuda_pool_alloc<uint8_t> ws(ctx.pool(), sz_s_wmma + sz_k_norm + sz_tok_bound + sz_tau + sz_fb_tok + sz_ctrl);
    float    * s_wmma    = reinterpret_cast<float    *>(ws.ptr);
    float2   * k_norm    = reinterpret_cast<float2   *>(ws.ptr + sz_s_wmma);
    float2   * tok_bound = reinterpret_cast<float2   *>(ws.ptr + sz_s_wmma + sz_k_norm);
    uint32_t * tau_wmma  = reinterpret_cast<uint32_t *>(ws.ptr + sz_s_wmma + sz_k_norm + sz_tok_bound);
    int32_t  * fb_tok    = reinterpret_cast<int32_t  *>(ws.ptr + sz_s_wmma + sz_k_norm + sz_tok_bound + sz_tau);
    uint32_t * ctrl      = reinterpret_cast<uint32_t *>(ws.ptr + sz_s_wmma + sz_k_norm + sz_tok_bound + sz_tau + sz_fb_tok);

    uint32_t * k_max_norms       = ctrl;
    int32_t  * global_k_overflow = reinterpret_cast<int32_t *>(ctrl + 2);
    int32_t  * any_fallback      = reinterpret_cast<int32_t *>(ctrl + 3);

    CUDA_CHECK(cudaMemsetAsync(fb_tok, 0, sz_fb_tok + sz_ctrl, stream));

    // Kernel 1: coarse FP16 WMMA scores + exact error-bound norms & overflow detection.
    if (n_batch < 48) {
        constexpr int BM = 32, BN = 64, WM = 2, WN = 2;
        const dim3 block(32, WM * WN);
        const dim3 grid((n_pool + BN - 1) / BN, (n_batch + BM - 1) / BM, n_stream);
        ggml_cuda_kernel_launch(qwen4_qsa_indexer_wmma_cert<BM, BN, WM, WN, TYPE_K>,
            ggml_cuda_kernel_launch_params(grid, block, 0, stream),
            q_d, k_d, cells_d, w_d, m_d, s_wmma, k_norm, k_max_norms, tok_bound, global_k_overflow, fb_tok,
            n_head, n_batch, n_pool, n_cells, nem3, range_mask,
            nbq1, nbq2, nbq3, nbk1, nbw1, nbw3, nbm1, nbm3);
    } else {
        constexpr int BM = 64, BN = 128, WM = 2, WN = 4;
        const dim3 block(32, WM * WN);
        const dim3 grid((n_pool + BN - 1) / BN, (n_batch + BM - 1) / BM, n_stream);
        ggml_cuda_kernel_launch(qwen4_qsa_indexer_wmma_cert<BM, BN, WM, WN, TYPE_K>,
            ggml_cuda_kernel_launch_params(grid, block, 0, stream),
            q_d, k_d, cells_d, w_d, m_d, s_wmma, k_norm, k_max_norms, tok_bound, global_k_overflow, fb_tok,
            n_head, n_batch, n_pool, n_cells, nem3, range_mask,
            nbq1, nbq2, nbq3, nbk1, nbw1, nbw3, nbm1, nbm3);
    }
    CUDA_CHECK(cudaGetLastError());

    // Kernel 2: exact radix top-k on coarse WMMA scores, capturing per-row threshold tau_wmma.
    ggml_cuda_top_k_radix_with_threshold(ctx.pool(), s_wmma, top_k_d, tau_wmma, n_pool, n_rows, k_top, stream);

    // Kernel 3: 1-pass certificate + exact F32 boundary-band refinement + tie-exact merge.
    {
        const dim3 grid(uint32_t(n_rows), 1, 1);
        const dim3 block(32, 8, 1);
        ggml_cuda_kernel_launch(qwen4_qsa_cert_refine<TYPE_K>,
            ggml_cuda_kernel_launch_params(grid, block, 0, stream),
            q_d, k_d, cells_d, w_d, m_d, s_wmma, k_norm, k_max_norms, tok_bound, tau_wmma,
            global_k_overflow, fb_tok, any_fallback, top_k_d,
            n_head, n_batch, n_pool, n_cells, nem3, k_top, range_mask,
            nbq1, nbq2, nbq3, nbk1, nbw1, nbw3, nbm1, nbm3);
        CUDA_CHECK(cudaGetLastError());
    }

    // Kernel 4a + 4b: conditional exact fallback matching lightning_indexer_kernel_tile (0 host syncs).
    {
        const dim3 block(64, 1, 1);
        const dim3 grid((n_pool + 63) / 64, 1, n_stream);
        ggml_cuda_kernel_launch(qwen4_qsa_indexer_tile_cond<TYPE_K>,
            ggml_cuda_kernel_launch_params(grid, block, 0, stream),
            q_d, k_d, cells_d, w_d, m_d, global_k_overflow, fb_tok, any_fallback, s_wmma,
            n_head, n_batch, n_pool, n_cells, nem3, range_mask,
            nbq1, nbq2, nbq3, nbk1, nbw1, nbw3, nbm1, nbm3);
        CUDA_CHECK(cudaGetLastError());
    }
    {
        const dim3 grid(uint32_t(n_rows), 1, 1);
        const dim3 block(256, 1, 1);
        ggml_cuda_kernel_launch(qwen4_qsa_fallback_topk,
            ggml_cuda_kernel_launch_params(grid, block, 0, stream),
            s_wmma, global_k_overflow, fb_tok, top_k_d, n_pool, k_top);
        CUDA_CHECK(cudaGetLastError());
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

    // Match upstream lightning_indexer_kernel_tile (lightning-indexer.cu:661: n_embd==128, n_head==4, n_batch>=8)
    // and top_k_radix_cuda (n_pool > 1024 on HIP); scan-backed crossover n_pool >= max(2048, 4*k_top) avoids
    // dense-boundary overhead at shallow depth (1088 pools = 0.81x) while winning 1.52x..2.49x from 2048..50176 pools.
    if (n_head != 4 || n_batch < 8 || n_stream < 1 ||
            k_top < 1 || n_pool < std::max<int64_t>(2048, 4 * k_top)) {
        return false;
    }
    // Check 16-bit HIP gridDim.y / gridDim.z bounds.
    const int64_t bm = n_batch < 48 ? 32 : 64;
    if ((n_batch + bm - 1) / bm > 65535 || n_stream > 65535) {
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
            n_batch < 48 ? "cert_wmma32x64" : "cert_wmma64x128", int(range_mask));
    }

    switch (k_table->type) {
        case GGML_TYPE_Q8_0:
            launch_cert_typed<GGML_TYPE_Q8_0>(ctx, q_d, k_d, cells_d, w_d, m_d, top_k_d,
                n_head, n_batch, n_pool, n_cells, n_stream, nem3, k_top, range_mask,
                q->nb[1], q->nb[2], q->nb[3], k_table->nb[1], weights->nb[1], weights->nb[3], pool_mask->nb[1], pool_mask->nb[3]);
            break;
        case GGML_TYPE_F16:
            launch_cert_typed<GGML_TYPE_F16>(ctx, q_d, k_d, cells_d, w_d, m_d, top_k_d,
                n_head, n_batch, n_pool, n_cells, n_stream, nem3, k_top, range_mask,
                q->nb[1], q->nb[2], q->nb[3], k_table->nb[1], weights->nb[1], weights->nb[3], pool_mask->nb[1], pool_mask->nb[3]);
            break;
        case GGML_TYPE_BF16:
            launch_cert_typed<GGML_TYPE_BF16>(ctx, q_d, k_d, cells_d, w_d, m_d, top_k_d,
                n_head, n_batch, n_pool, n_cells, n_stream, nem3, k_top, range_mask,
                q->nb[1], q->nb[2], q->nb[3], k_table->nb[1], weights->nb[1], weights->nb[3], pool_mask->nb[1], pool_mask->nb[3]);
            break;
        case GGML_TYPE_F32:
            launch_cert_typed<GGML_TYPE_F32>(ctx, q_d, k_d, cells_d, w_d, m_d, top_k_d,
                n_head, n_batch, n_pool, n_cells, n_stream, nem3, k_top, range_mask,
                q->nb[1], q->nb[2], q->nb[3], k_table->nb[1], weights->nb[1], weights->nb[3], pool_mask->nb[1], pool_mask->nb[3]);
            break;
        default:
            GGML_ABORT("unsupported k_table type in qwen4_qsa_indexer_topk_launch");
    }
}

#endif // defined(GGML_USE_HIP) && defined(GGML_HIP_GFX1103_FAST)
