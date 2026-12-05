#include "qwen4-qsa-indexer.cuh"

#if defined(GGML_USE_HIP) && defined(GGML_HIP_GFX1103_FAST)

#include "ggml-kperf.h"
#include "ggml-qwen4-qsa.h"
#include "mma.cuh"

#include <cstdint>

namespace {

constexpr int QSA_IDX_EMBD = 128;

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
        const half    * __restrict__ M,
        float         * __restrict__ dst,
        const int n_head,
        const int n_batch,
        const int n_pool,
        const int n_cells,
        const int nem3,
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
        if (cell >= 0 && cell < n_cells) {
            const char * row = K_table + int64_t(cell) * nbk1;
            if constexpr (TYPE_K == GGML_TYPE_Q8_0) {
                const block_q8_0 * blk = reinterpret_cast<const block_q8_0 *>(row) + (i_lane >> 3);
                const float d = __half2float(blk->d);
                const int8_t * qs = blk->qs + (i_lane & 7) * 4;
                k_reg[k] = make_float4(d * qs[0], d * qs[1], d * qs[2], d * qs[3]);
            } else if constexpr (TYPE_K == GGML_TYPE_F16) {
                const half2 * kh = reinterpret_cast<const half2 *>(row) + i_lane * 2;
                const float2 lo = __half22float2(kh[0]);
                const float2 hi = __half22float2(kh[1]);
                k_reg[k] = make_float4(lo.x, lo.y, hi.x, hi.y);
            } else if constexpr (TYPE_K == GGML_TYPE_BF16) {
                const nv_bfloat162 * kb = reinterpret_cast<const nv_bfloat162 *>(row) + i_lane * 2;
                const float2 lo = __bfloat1622float2(kb[0]);
                const float2 hi = __bfloat1622float2(kb[1]);
                k_reg[k] = make_float4(lo.x, lo.y, hi.x, hi.y);
            } else {
                k_reg[k] = reinterpret_cast<const float4 *>(row)[i_lane];
            }
        } else {
            k_reg[k] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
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
                const half * m_row   = reinterpret_cast<const half *>(m_stream + i_batch * nbm1);
                float      * dst_row = reinterpret_cast<float *>(dst_stream + i_batch * nb1);
                dst_row[i_kv] = dst_shared[tid] + __half2float(m_row[i_kv]);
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
        const half    * __restrict__ M,
        float         * __restrict__ dst,
        const int n_head,
        const int n_batch,
        const int n_pool,
        const int n_cells,
        const int nem3,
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
            const half * m_row   = reinterpret_cast<const half *>(m_stream + i_batch * nbm1);
            float      * dst_row = reinterpret_cast<float *>(dst_stream + i_batch * nb1);
            const int    k_lane  = tile_qk::get_j(l);
#pragma unroll
            for (int tn = 0; tn < TN; ++tn) {
                const int i_kv = start_kv + (warp_n * TN + tn) * MMA_DIM + k_lane;
                if (i_kv < n_pool) {
                    dst_row[i_kv] = score[tn][tm].x[l] + __half2float(m_row[i_kv]);
                }
            }
        }
    }
}

template <ggml_type TYPE_K>
void launch_typed(
        cudaStream_t stream,
        const float * q_d, const char * k_d, const int32_t * cells_d, const float * w_d, const half * m_d, float * dst_d,
        const int n_head, const int n_batch, const int n_pool, const int n_cells, const int n_stream, const int nem3,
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
            n_head, n_batch, n_pool, n_cells, nem3,
            nb1, nb3, nbq1, nbq2, nbq3, nbk1, nbw1, nbw3, nbm1, nbm3);
    } else if (n_batch < 48) {
        constexpr int BM = 32, BN = 64, WM = 2, WN = 2;
        const dim3 block(32, WM * WN);
        const dim3 grid((n_pool + BN - 1) / BN, (n_batch + BM - 1) / BM, n_stream);
        ggml_cuda_kernel_launch(qwen4_qsa_indexer_wmma<BM, BN, WM, WN, TYPE_K>,
            ggml_cuda_kernel_launch_params(grid, block, 0, stream),
            q_d, k_d, cells_d, w_d, m_d, dst_d,
            n_head, n_batch, n_pool, n_cells, nem3,
            nb1, nb3, nbq1, nbq2, nbq3, nbk1, nbw1, nbw3, nbm1, nbm3);
    } else {
        constexpr int BM = 64, BN = 128, WM = 2, WN = 4;
        const dim3 block(32, WM * WN);
        const dim3 grid((n_pool + BN - 1) / BN, (n_batch + BM - 1) / BM, n_stream);
        ggml_cuda_kernel_launch(qwen4_qsa_indexer_wmma<BM, BN, WM, WN, TYPE_K>,
            ggml_cuda_kernel_launch_params(grid, block, 0, stream),
            q_d, k_d, cells_d, w_d, m_d, dst_d,
            n_head, n_batch, n_pool, n_cells, nem3,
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
    if (dst->type != GGML_TYPE_F32 || q->type != GGML_TYPE_F32 ||
            pool_cells->type != GGML_TYPE_I32 || weights->type != GGML_TYPE_F32 || pool_mask->type != GGML_TYPE_F16) {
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
            weights->nb[0] != sizeof(float) || pool_mask->nb[0] != sizeof(half)) {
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
    const half    * m_d     = reinterpret_cast<const half *>(pool_mask->data);
    float         * dst_d   = reinterpret_cast<float *>(dst->data);

    const size_t k_align = (k_table->type == GGML_TYPE_Q8_0) ? 2 : 16;
    GGML_ASSERT((reinterpret_cast<uintptr_t>(q_d) % 16) == 0);
    GGML_ASSERT((reinterpret_cast<uintptr_t>(k_d) % k_align) == 0);

    if (n_batch < 8 ? ggml_kperf_trace(GGML_KPERF_QWEN4_QSA_INDEXER) : ggml_kperf_trace(GGML_KPERF_QWEN4_QSA_INDEXER_WMMA)) {
        GGML_LOG_INFO("QWEN4_QSA_INDEXER_HIT %s T=%d H=%d pool=%d s=%d K %s mode=%s\n",
            dst->name, n_batch, n_head, n_pool, n_stream, ggml_type_name(k_table->type),
            n_batch < 8 ? "vec" : (n_batch < 48 ? "wmma32x64" : "wmma64x128"));
    }

    cudaStream_t stream = ctx.stream();
    switch (k_table->type) {
        case GGML_TYPE_Q8_0:
            launch_typed<GGML_TYPE_Q8_0>(stream, q_d, k_d, cells_d, w_d, m_d, dst_d,
                n_head, n_batch, n_pool, n_cells, n_stream, nem3,
                dst->nb[1], dst->nb[3], q->nb[1], q->nb[2], q->nb[3],
                k_table->nb[1], weights->nb[1], weights->nb[3], pool_mask->nb[1], pool_mask->nb[3]);
            break;
        case GGML_TYPE_F16:
            launch_typed<GGML_TYPE_F16>(stream, q_d, k_d, cells_d, w_d, m_d, dst_d,
                n_head, n_batch, n_pool, n_cells, n_stream, nem3,
                dst->nb[1], dst->nb[3], q->nb[1], q->nb[2], q->nb[3],
                k_table->nb[1], weights->nb[1], weights->nb[3], pool_mask->nb[1], pool_mask->nb[3]);
            break;
        case GGML_TYPE_BF16:
            launch_typed<GGML_TYPE_BF16>(stream, q_d, k_d, cells_d, w_d, m_d, dst_d,
                n_head, n_batch, n_pool, n_cells, n_stream, nem3,
                dst->nb[1], dst->nb[3], q->nb[1], q->nb[2], q->nb[3],
                k_table->nb[1], weights->nb[1], weights->nb[3], pool_mask->nb[1], pool_mask->nb[3]);
            break;
        case GGML_TYPE_F32:
            launch_typed<GGML_TYPE_F32>(stream, q_d, k_d, cells_d, w_d, m_d, dst_d,
                n_head, n_batch, n_pool, n_cells, n_stream, nem3,
                dst->nb[1], dst->nb[3], q->nb[1], q->nb[2], q->nb[3],
                k_table->nb[1], weights->nb[1], weights->nb[3], pool_mask->nb[1], pool_mask->nb[3]);
            break;
        default:
            GGML_ABORT("unsupported k_table type in qwen4_qsa_indexer_launch");
    }
    CUDA_CHECK(cudaGetLastError());
}

#endif // defined(GGML_USE_HIP) && defined(GGML_HIP_GFX1103_FAST)
