#pragma once

// Include from fattn-mma-f16.cuh after qwen35-pfattn.cuh: it has the row, mask and softmax helpers.

#if defined(GGML_USE_HIP)

// k steps of the QK products whose Q fragment stays in registers, 8 registers each. The K/V loop has 219 of 256 registers live at its peak.
#define QWEN35_PS_NKEEP 6
// The other Q fragments are in shared memory, padded like the rows of QWEN35_PF_STRIDE.
#define QWEN35_PS_STRIDE_Q ((16 - QWEN35_PS_NKEEP)*8 + 4)

// GQA4 pairs 32 queries instead of 16. Store only the 32 keys of the current pass to stay within 64 KiB.
#define QWEN35_PS_QKV_BYTES ((128*QWEN35_PS_STRIDE_Q + 128*QWEN35_PF_STRIDE_VT)*sizeof(half2))
#define QWEN35_PS_NBYTES_SHARED (QWEN35_PS_QKV_BYTES + 16*(64 + 8)*sizeof(half))
#define QWEN35_PS4_NBYTES_SHARED (QWEN35_PS_QKV_BYTES + 32*(32 + 8)*sizeof(half))
static_assert(QWEN35_PS4_NBYTES_SHARED <= 64*1024, "GQA4 shared memory");

// The original dispatcher requires both limits. qwen35.pfplan replaces the block limit for eligible GQA4 grids.
// Measured on gfx1103 with 2 KV heads: 32 blocks are 1 to 2 ms per ubatch slower than pfkeep at 4k to 102k rows, and a list of up to 2048 rows 0.3 to 2 ms.
#define QWEN35_PS_MIN_BLOCKS 64
#define QWEN35_PS_MIN_ROWS   4096

// Registers of a lane that wait in the pool between the two passes: the 64 accumulators, KQ_max and KQ_rowsum.
#define QWEN35_PS_NPOOL 66
#define QWEN35_PS_POOL_F2_PER_BLOCK (8*QWEN35_PS_NPOOL*32*sizeof(float)/sizeof(float2))

// Row numbers of the 4 rows of a warp from row0 on, in one 16-byte load when indices is set, or identity row0 + q when indices is null.
static __device__ __forceinline__ void qwen35_ps_load_index(int32_t * const __restrict__ idx, const uint32_t row0, const int32_t * const __restrict__ indices) {
    if (indices) {
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            idx[q] = indices[row0 + q];
        }
    } else {
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            idx[q] = int32_t(row0 + q);
        }
    }
}

// The combined row sum as qwen35_pfattn_f16 makes it in the lanes below 16: the product of the second parallel warp is rounded, the one of the first is fused.
static __device__ __forceinline__ float qwen35_ps_crs(const float cms0, const float rs0, const float cms1, const float rs1) {
#pragma clang fp contract(off)
    const float p1 = rs1*cms1;
    return __builtin_fmaf(rs0, cms0, p1);
}

// One half-wave loads a query for the two slices r0..r0+15 and 32+r0..47+r0. Keep the even and odd keys separate.
static __device__ __forceinline__ void qwen35_ps4_load_mask(uint32_t * M, const half * mask, const int stride, const int k0,
        const int j0, const uint3 ne01, const int r0) {
    const int key = r0 + (threadIdx.x % 16)/8*32 + (threadIdx.x % 8)*2;
#pragma unroll
    for (int q = 0; q < 2; ++q) {
        const int j = fastmodulo(j0 + q*16 + threadIdx.y*2 + threadIdx.x/16, ne01);
        ggml_cuda_memcpy_1<sizeof(half2)>(M + q, mask + int64_t(j)*stride + k0 + key);
    }
}

static __device__ __forceinline__ void qwen35_ps4_store_mask(half * tile, const uint32_t * M) {
#pragma unroll
    for (int q = 0; q < 2; ++q) {
        const int j = q*16 + threadIdx.y*2 + threadIdx.x/16;
        uint16_t * row = (uint16_t *) (tile + j*(32 + 8));
        row[threadIdx.x % 16]      = M[q] & 0xffffu;
        row[16 + threadIdx.x % 16] = M[q] >> 16;
    }
}

// Pair two whole output tiles (8 x 8 or 16 x 4) in one block of eight waves.
// Wave y is the column group y % 4 of output tile 2*J + y/4.
// All waves of a block work on the same row slice set of a K/V tile of 64 rows: the rows r0 .. r0 + 15 and 32 + r0 .. 32 + r0 + 15.
// The block runs its K/V tiles with r0 = 0, then again with r0 = 16.
// So a wave in a pass does the statements of one parallel warp of a column group of qwen35_pfattn_f16 on the same values in the same order.
// Which rows a set of accumulators sums is the same; only the Q columns of a block are other ones, and a Q column does not depend on the others.
// Per K/V tile a block stores one K and one V row slice set (32 rows each) and has 4 barriers; the softmax runs between the two barriers of the V stores.
// The accumulators of the first pass wait in pool (QWEN35_PS_POOL_F2_PER_BLOCK float2 per block); the combine of the two passes is the one of the two parallel warps.
// Launch with (iter_j + 1)/2 blocks per KV head and sequence; the last block of an odd number of output tiles has one.
// The caller makes sure of what the pfvalu kernel needs (qwen35_pfattn_f16 with pfx).
// none: the list has no first entry (indices[0] < 0), its padding entries load nothing (ggml_cuda_fa_row); qwen35_pfslice_f16 below takes the copy.
template<int DKQ, int DV, int ncols1, int ncols2, bool none, bool fill_missing>
static __device__ __forceinline__ void qwen35_pfslice_tile(
        const float2 * Q_in,
        const char   * K_ptr,
        const char   * V_ptr,
        const half   * mask_in,
        const float  * sinks_in,
        const int    * KV_max_ptr,
        const int  * KV_rows_ptr,
        float      * dst_ptr,
        float2     * pool_ptr,
        const float scale,
        const float max_bias,
        const float m0_,
        const float m1_,
        const uint32_t n_head_log2,
        const float logit_softcap,
        const int32_t ne00, const uint3   ne01, const int32_t ne02, const int32_t ne03,
                            const int32_t s01,  const int32_t s02,  const int32_t s03,
        const int32_t ne10, const int32_t ne11, const int32_t ne12, const int32_t ne13,
                            const int32_t s11,  const int32_t s12,  const int64_t s13,
                            const int32_t s21,  const int32_t s22,  const int64_t s23,
                            const int32_t ne31, const int32_t ne32, const int32_t ne33,
                            const int32_t s31,  const int64_t s32,  const int64_t s33) {
    GGML_UNUSED_VARS(sinks_in, max_bias, m0_, m1_, n_head_log2, logit_softcap, ne00, ne03, ne10, ne13, ne31);
#if defined(FLASH_ATTN_AVAILABLE) && defined(AMD_WMMA_256B_AVAILABLE)
    static_assert(DKQ == 256 && DV == 256 && ((ncols1 == 8 && ncols2 == 8) || (ncols1 == 16 && ncols2 == 4)), "paired tiles");
    constexpr int mask_cols = ncols2 == 4 ? 32 : 64;
    constexpr int ncols  = ncols1 * ncols2;
    constexpr int nwarps = 8;
    constexpr int nkeep  = QWEN35_PS_NKEEP;
    static_assert(nwarps <= 8, "qwen35_pf_put_neg: one byte per warp in the padding of mask row 0");

    using     T_A_KQ    = typename mma_tile_sizes<DKQ, ncols>::T_A_KQ;
    using     T_B_KQ    = typename mma_tile_sizes<DKQ, ncols>::T_B_KQ;
    using     T_C_KQ    = typename mma_tile_sizes<DKQ, ncols>::T_C_KQ;
    using     T_A_VKQ   = typename mma_tile_sizes<DKQ, ncols>::T_A_VKQ;
    using     T_B_VKQ   = typename mma_tile_sizes<DKQ, ncols>::T_B_VKQ;
    using     T_C_VKQ   = typename mma_tile_sizes<DKQ, ncols>::T_C_VKQ;

    constexpr int cols_per_thread = get_cols_per_thread();
    constexpr int nbatch_fa       = ggml_cuda_fattn_mma_get_nbatch_fa(DKQ, DV, ncols);
    constexpr int stride_tile_Q   = QWEN35_PS_STRIDE_Q;
    constexpr int stride_tile_K   = QWEN35_PF_STRIDE;

    static_assert(ggml_cuda_fattn_mma_get_nthreads(DKQ, DV, ncols) == nwarps*32 && nbatch_fa == 64 && cols_per_thread == 1 && T_B_KQ::I == 16 && T_A_KQ::J == 8 &&
        T_A_KQ::I == 16 && T_C_KQ::ne == 8 && T_C_KQ::J == 16 && T_A_VKQ::I == 32 && T_B_VKQ::ne == 8, "the kernel is written for this config");
    static_assert(std::is_same_v<T_C_VKQ, tile<16, 16, half2, DATA_LAYOUT_I_MAJOR>>, "the lane numbers of the combine are written for this tile");
    static_assert(nkeep + 1 < DKQ/(2*T_A_KQ::J) && 32*stride_tile_K <= (DV/2)*QWEN35_PF_STRIDE_VT, "bad sizes");

    const int gqa_ratio = ne02 / ne12;

    const int stride_Q1   = s01;
    const int stride_Q2   = s02;
    const int stride_mask = s31;
    const uint32_t stride_K_b = s11*sizeof(half2);
    const uint32_t stride_V_b = s21*sizeof(half2);

    const int iter_k     = (ne11      + (nbatch_fa - 1)) / nbatch_fa;
    const int iter_j     = (ne01.z    + (ncols1    - 1)) / ncols1;
    const int iter_j2    = (iter_j + 1) / 2;
    const int iter_z_gqa = (gqa_ratio + (ncols2    - 1)) / ncols2;

    const int J        =   blockIdx.x % iter_j2;
    const int zt_gqa   =  (blockIdx.x / iter_j2) % iter_z_gqa;
    const int z_KV     =  (blockIdx.x / (iter_j2*iter_z_gqa)) % ne12;
    const int sequence =   blockIdx.x / (iter_j2*iter_z_gqa*ne12);

    const int zt_Q = z_KV*gqa_ratio + zt_gqa*ncols2; // Global Q head start index.

    const float2  * Q_f2    = Q_in + (int64_t(s03)*sequence + int64_t(s02)*zt_Q);
    const char    * K_c     = K_ptr + (s13*sequence + int64_t(s12)*z_KV)*int64_t(sizeof(half2));
    const char    * V_c     = V_ptr + (s23*sequence + int64_t(s22)*z_KV)*int64_t(sizeof(half2));
    const half    * mask_h  = mask_in + s33*(sequence % ne33) + s32*(zt_Q % ne32);
    float2        * dstk    = ((float2 *) dst_ptr) + (int64_t(sequence)*ne01.z*ne02 + zt_Q) * (DV/2);
    const int32_t * indices = KV_rows_ptr ? KV_rows_ptr + int64_t(sequence)*ne11 : nullptr;

    const int pad = indices ? max(indices[0], 0) : 0; // the row of a padding entry, see ggml_cuda_fa_row

    // K/V tiles of the two output tiles: tile 0 always, then the tiles below the stop of the output tile, as in qwen35_pfattn_f16. A missing second output tile only has tile 0. Without a mask scan all tiles run, as in qwen35_pfattn_f16.
    int stop0 = iter_k;
    int stop1 = 0;
    if (KV_max_ptr) {
        stop0 = min(iter_k, KV_max_ptr[sequence*iter_j + 2*J] / nbatch_fa);
    }
    if (2*J + 1 < iter_j) {
        stop1 = KV_max_ptr ? min(iter_k, KV_max_ptr[sequence*iter_j + 2*J + 1] / nbatch_fa) : iter_k;
    } else if (fill_missing) {
        // Missing partner only, never a real masked tile. Q is zero-filled and the stores check the query bound.
        stop1 = stop0;
    }
    const int stop_blk = max(max(stop0, stop1), 1);

    extern __shared__ half2 tile_Q[];
    half2 * tile_KV   = tile_Q + 2*ncols * stride_tile_Q;
    half  * tile_mask = (half *) (tile_KV + (DV/2) * QWEN35_PF_STRIDE_VT);

    // Thread ids of the Q load: values that the compiler cannot follow, so that nothing made from them lives through the K/V loop.
    const uint32_t qx = qwen35_pf_opaque(threadIdx.x) & 31;
    const uint32_t qy = qwen35_pf_opaque(threadIdx.y) & 7;

    // Q without the kept k steps into tile_Q, it stays there for all K/V rows.
    const half2 scale_h2 = make_half2(scale, scale);
#pragma unroll
    for (int jc0 = 0; jc0 < 2*ncols; jc0 += nwarps) {
        const int jc = jc0 + qy;

        const int jt = 2*J + jc / ncols;
        const int j  = (jc % ncols) / ncols2;
        const int c  = jc % ncols2;

        if (jt*ncols1 + j < int(ne01.z) && zt_gqa*ncols2 + c < gqa_ratio) {
#pragma unroll
            for (int k0 = nkeep*T_A_KQ::J; k0 < DKQ/2; k0 += 32) {
                const int k = k0 + qx;

                if (k < DKQ/2) {
                    const float2 tmp = Q_f2[(jt*ncols1 + j)*stride_Q1 + c*stride_Q2 + k];
                    tile_Q[jc*stride_tile_Q + k - nkeep*T_A_KQ::J] = scale_h2 * make_half2(tmp.x, tmp.y);
                }
            }
        } else {
#pragma unroll
            for (int k0 = nkeep*T_A_KQ::J; k0 < DKQ/2; k0 += 32) {
                const int k = k0 + qx;

                if (k < DKQ/2) {
                    tile_Q[jc*stride_tile_Q + k - nkeep*T_A_KQ::J] = make_half2(0.0f, 0.0f);
                }
            }
        }
    }

    // The kept Q fragments of the 16 columns of the wave, the same values as in tile_Q of qwen35_pfattn_f16.
    T_B_KQ Q_R[nkeep];
    {
        const int jc = (qy % 4)*16 + qx % 16;
        const int jt = 2*J + qy / 4;
        const int j  = jc / ncols2;
        const int c  = jc % ncols2;

        if (jt*ncols1 + j < int(ne01.z) && zt_gqa*ncols2 + c < gqa_ratio) {
            const float2 * src = Q_f2 + ((jt*ncols1 + j)*stride_Q1 + c*stride_Q2);
#pragma unroll
            for (int k = 0; k < nkeep; ++k) {
#pragma unroll
                for (int e = 0; e < T_B_KQ::ne; ++e) {
                    const float2 tmp = src[k*T_A_KQ::J + e];
                    Q_R[k].x[e] = scale_h2 * make_half2(tmp.x, tmp.y);
                }
            }
        } else {
#pragma unroll
            for (int k = 0; k < nkeep; ++k) {
#pragma unroll
                for (int e = 0; e < T_B_KQ::ne; ++e) {
                    Q_R[k].x[e] = make_half2(0.0f, 0.0f);
                }
            }
        }
    }

    // K/V tiles of the output tile of the wave.
    const int stop_own = threadIdx.y < 4 ? stop0 : stop1;

    T_C_VKQ VKQ_C[DV/(2*T_C_VKQ::J)];
    float KQ_rowsum[cols_per_thread];
    float KQ_max[cols_per_thread];

    uint32_t pass_r0 = 0;
    while (true) {
        // First row of the slice set in a half tile: 0, then 16. The compiler does not know it, so both passes run the same code.
        const uint32_t r0 = qwen35_pf_opaque(pass_r0) & 16;

#pragma unroll
        for (int i = 0; i < DV/(2*T_C_VKQ::J); ++i) {
#pragma unroll
            for (int l = 0; l < T_C_VKQ::ne; ++l) {
                VKQ_C[i].x[l] = make_half2(0.0f, 0.0f);
            }
        }
        KQ_rowsum[0] = 0.0f;
        KQ_max[0]    = -FLT_MAX/2.0f;

        int kb0 = 0;

        // Rows and mask values on their way from global to shared memory, and the row numbers of the 4 rows of the warp.
        // Row l of the slice set is row (l/16)*32 + r0 + l%16 of the K/V tile, warp y has the rows 4*y .. 4*y + 3.
        __align__(16) half2 R[4][4];
        uint32_t M[2];
        int32_t idx[4];
        const uint32_t row0 = (threadIdx.y / 4)*32 + r0 + (threadIdx.y % 4)*4;
        qwen35_ps_load_index(idx, row0, indices);
        qwen35_pf_load_rows_off<none>(R, K_c, stride_K_b, idx, pad);
        if constexpr (ncols2 == 4) {
            qwen35_ps4_load_mask(M, mask_h, stride_mask, 0, 2*J*ncols1, ne01, r0);
        } else {
            qwen35_pf_load_mask<16, nwarps>(M, mask_h, stride_mask, 0, 2*J*ncols1, ne01);
        }

        __syncthreads();

        // No peeled first K/V tile: in the copy with none the compiler peels it, and there the PV products of the accumulators that are still
        // +0 take a shared zero register as C and write other registers as D. The F16 WMMA with op_sel writes one half of D and keeps the other
        // half of D, not of C: the high halves of the accumulators were then the bits of other values (the KQ values, -inf with a masked tile).
#pragma nounroll
        do {
            const int  k_VKQ_0  = kb0 * nbatch_fa;
            const bool has_next = kb0 + 1 < stop_blk;
            // a test of the whole wave: the softmax cannot move across a barrier on its own
            const bool active = __builtin_amdgcn_ballot_w32(kb0 == 0 || kb0 < stop_own) != 0;
            T_C_KQ  KQ_C[2];
            T_B_VKQ B[2];

            if constexpr (ncols2 == 4) {
                qwen35_ps4_store_mask(tile_mask, M);
            } else {
                qwen35_pf_store_mask_eo<16, nwarps, nbatch_fa>(tile_mask, M);
            }

            // tile_Q does not change in the loop, so the first fragment that is not kept can be read before the barrier
            T_B_KQ Q_B0;
            load_ldmatrix(Q_B0, tile_Q + (threadIdx.y*16)*stride_tile_Q, stride_tile_Q);

            qwen35_pf_store_rows(tile_KV, R);
            qwen35_pf_sync<true>();

            qwen35_pf_load_rows_off<none>(R, V_c, stride_V_b, idx, pad);
            // V rows of padding entries get +0 at the store, see qwen35_pf_put_neg
            qwen35_pf_put_neg<mask_cols>(tile_mask, 0, idx);
            if (has_next) {
                qwen35_ps_load_index(idx, k_VKQ_0 + nbatch_fa + row0, indices);
            }
            // otherwise the compiler moves these loads behind the QK products
            __builtin_amdgcn_sched_barrier(0);

            // Mask, softmax, scale of the accumulators and the B tiles of the PV products: a copy of the statements of qwen35_pfattn_process_tile with EXP, MASK and CVT, for one Q column per lane. A change there must be made here too (a shared helper changes the instruction text of the base kernels). It runs between the two barriers of the V stores.
            const auto softmax = [&]() __attribute__((always_inline)) {
                float KQ_max_new[cols_per_thread];
                KQ_max_new[0] = KQ_max[0];
                float KQ_rowsum_add[cols_per_thread] = {0.0f};

                {
                    // A lane reads eight keys of one parity. GQA4 has already selected the pass at load time.
                    const int j = (threadIdx.y*16 + threadIdx.x % 16) / ncols2;
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        __align__(16) half mv[T_C_KQ::ne];
                        const int offset = ncols2 == 4 ? h*8 : h*16 + r0/2;
                        ggml_cuda_memcpy_1<sizeof(mv)>(mv, tile_mask + j*(mask_cols + 8) + (threadIdx.x / 16)*(mask_cols/2) + offset);
#pragma unroll
                        for (int l = 0; l < T_C_KQ::ne; ++l) {
                            KQ_C[h].x[l] += __half2float(mv[l]);
                        }
                    }
                }

                // Calculate softmax for each KQ column using the current max. value.
                // The divisor is stored in KQ_rowsum and will be applied at the end.
#pragma unroll
                for (int h = 0; h < 2; ++h) {
#pragma unroll
                    for (int l = 0; l < T_C_KQ::ne; ++l) {
                        KQ_max_new[0] = fmaxf(KQ_max_new[0], KQ_C[h].x[l] + FATTN_KQ_MAX_OFFSET);
                    }
                }

                // Values per KQ column are spread across 2 threads:
                KQ_max_new[0] = fmaxf(KQ_max_new[0], qwen35_pf_swap16(KQ_max_new[0]));

#pragma unroll
                for (int h = 0; h < 2; ++h) {
#pragma unroll
                    for (int l = 0; l < T_C_KQ::ne; ++l) {
                        KQ_C[h].x[l] = qwen35_pf_expf_nonpos(KQ_C[h].x[l] - KQ_max_new[0]);
                        KQ_rowsum_add[0] += KQ_C[h].x[l];
                    }
                }

                {
                    float KQ_max_scale[cols_per_thread];
                    const float KQ_max_diff = KQ_max[0] - KQ_max_new[0];
                    KQ_max_scale[0] = qwen35_pf_expf_nonpos(KQ_max_diff);
                    KQ_max[0] = KQ_max_new[0];

                    *((uint32_t *) &KQ_max_scale[0]) *= KQ_max_diff >= SOFTMAX_FTZ_THRESHOLD;

                    // Scale previous KQ_rowsum to account for a potential increase in KQ_max:
                    KQ_rowsum[0] = KQ_max_scale[0]*KQ_rowsum[0] + KQ_rowsum_add[0];

                    const half2 KQ_max_scale_h2 = make_half2(KQ_max_scale[0], KQ_max_scale[0]);
#pragma unroll
                    for (int i = 0; i < (DV/2)/T_C_VKQ::J; ++i) {
#pragma unroll
                        for (int l = 0; l < T_C_VKQ::ne; ++l) {
                            VKQ_C[i].x[l] *= KQ_max_scale_h2;
                        }
                    }
                }

                // Convert KQ C tiles into B tiles for VKQ calculation:
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    B[h] = qwen35_pf_get_half2<T_B_VKQ>(KQ_C[h]);
                }
            };

            if (active) {
                // KQ_C[h]: the rows h*32 + r0 .. of the K/V tile, its 16 k steps in order.
#pragma unroll
                for (int k = 0; k < DKQ/(2*T_A_KQ::J); ++k) {
                    T_B_KQ Q_B;
                    if (k < nkeep) {
                        Q_B = Q_R[k];
                    } else if (k == nkeep) {
                        Q_B = Q_B0;
                    } else {
                        load_ldmatrix(Q_B, tile_Q + (threadIdx.y*16)*stride_tile_Q + (k - nkeep)*T_A_KQ::J, stride_tile_Q);
                    }
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        T_A_KQ K_A;
                        load_ldmatrix(K_A, tile_KV + (h*16)*stride_tile_K + k*T_A_KQ::J, stride_tile_K);
                        mma(KQ_C[h], K_A, Q_B);
                    }
                }
            }

            qwen35_pf_sync<true>();

            qwen35_pf_zero_rows(R, qwen35_pf_get_neg<mask_cols>(tile_mask, 0));
            qwen35_pf_store_rows_t(tile_KV, R);

            if (active) {
                softmax();
            }
            qwen35_pf_sync<true>();

            if (has_next) {
                qwen35_pf_load_rows_off<none>(R, K_c, stride_K_b, idx, pad);
                if constexpr (ncols2 == 4) {
                    qwen35_ps4_load_mask(M, mask_h, stride_mask, k_VKQ_0 + nbatch_fa, 2*J*ncols1, ne01, r0);
                } else {
                    qwen35_pf_load_mask<16, nwarps>(M, mask_h, stride_mask, k_VKQ_0 + nbatch_fa, 2*J*ncols1, ne01);
                }
            }

            if (active) {
                // VKQ_C[i]: the rows h*32 + r0 .. of the K/V tile, half 0 then half 1.
#pragma unroll
                for (int h = 0; h < 2; ++h) {
#pragma unroll
                    for (int i_VKQ_0 = 0; i_VKQ_0 < DV; i_VKQ_0 += T_A_VKQ::I) {
                        // The elements i_VKQ_0 + 2*(lane % 16) and the one after it, 16 rows each.
                        const half2 * src = tile_KV + qwen35_pf_pair_pos(i_VKQ_0/2 + threadIdx.x % 16)*QWEN35_PF_STRIDE_VT + h*8;
                        T_A_VKQ A;
                        ggml_cuda_memcpy_1<16>(A.x +  0, src);
                        ggml_cuda_memcpy_1<16>(A.x +  4, src + 4);
                        ggml_cuda_memcpy_1<16>(A.x +  8, src + 16);
                        ggml_cuda_memcpy_1<16>(A.x + 12, src + 16 + 4);
                        mma(VKQ_C[i_VKQ_0/T_A_VKQ::I], A, B[h]);
                    }
                }
            }

            qwen35_pf_sync<true>();
        } while (++kb0 < stop_blk);

        // Finally, sum up partial KQ rowsums. The partial sums are spread across 2 threads.
        KQ_rowsum[0] += __shfl_xor(KQ_rowsum[0], 16, 32);

        // a test of the whole wave: after the second pass
        if (__builtin_amdgcn_ballot_w32(r0 != 0) != 0) {
            break;
        }

        // The results of the first pass wait in the pool.
        {
            const uint32_t px = qwen35_pf_opaque(threadIdx.x) & 31;
            const uint32_t py = qwen35_pf_opaque(threadIdx.y) & 7;
            uint32_t * pool = (uint32_t *) pool_ptr + (int64_t(blockIdx.x)*nwarps + py)*(QWEN35_PS_NPOOL*32) + px;
#pragma unroll
            for (int i = 0; i < DV/(2*T_C_VKQ::J); ++i) {
#pragma unroll
                for (int l = 0; l < T_C_VKQ::ne; ++l) {
                    pool[(i*T_C_VKQ::ne + l)*32] = *((const uint32_t *) &VKQ_C[i].x[l]);
                }
            }
            pool[64*32] = __float_as_uint(KQ_max[0]);
            pool[65*32] = __float_as_uint(KQ_rowsum[0]);
        }
        pass_r0 = 16;
    }

    // Combine the two passes of each Q column as qwen35_pfattn_f16 combines its two parallel warps. Each lane has both accumulator sets of its column.
    {
        const uint32_t ex = qwen35_pf_opaque(threadIdx.x) & 31;
        const uint32_t ey = qwen35_pf_opaque(threadIdx.y) & 7;
        const uint32_t * pool = (const uint32_t *) pool_ptr + (int64_t(blockIdx.x)*nwarps + ey)*(QWEN35_PS_NPOOL*32) + ex;

        const int jc = (ey % 4)*16 + ex % 16;
        const int jt = 2*J + ey / 4;
        const int j  = jc / ncols2;
        const int c  = jc % ncols2;

        // KQ max and row sum of a column: the values of the lanes below 16, they are the ones that qwen35_pfattn_f16 hands over.
        // The swaps run in all lanes, in front of the test of the lane number: the lanes below 16 that they read must be active.
        float m0  = __uint_as_float(pool[64*32]);
        float rs0 = __uint_as_float(pool[65*32]);
        float m1  = KQ_max[0];
        float rs1 = KQ_rowsum[0];
        const float m0_lo  = qwen35_pf_swap16(m0);
        const float rs0_lo = qwen35_pf_swap16(rs0);
        const float m1_lo  = qwen35_pf_swap16(m1);
        const float rs1_lo = qwen35_pf_swap16(rs1);
        if (ex >= 16) {
            m0  = m0_lo;
            rs0 = rs0_lo;
            m1  = m1_lo;
            rs1 = rs1_lo;
        }

        // KQ combine max new of the first and of the second parallel warp, their scales, the combined row sum.
        // Two maxima as in qwen35_pfattn_f16 (own value first): the compiler makes one of them if it can see that the operands are the same.
        float m1_own = m1;
        asm volatile("" : "+v"(m1_own));
        const float cmn0 = fmaxf(m0, m1);
        const float cmn1 = fmaxf(m1_own, m0);
        const float cms0 = expf(m0 - cmn0);
        const float cms1 = expf(m1 - cmn1);
        const float crs  = qwen35_ps_crs(cms0, rs0, cms1, rs1);

        if (jt*ncols1 + j < int(ne01.z) && zt_gqa*ncols2 + c < gqa_ratio) {
            float2 * dst_j = dstk + ((jt*ncols1 + j)*ne02 + c)*(DV/2) + ex / 16;
#pragma unroll
            for (int i = 0; i < DV/(2*T_C_VKQ::J); ++i) {
#pragma unroll
                for (int l = 0; l < T_C_VKQ::ne; ++l) {
                    half2 v0;
                    __builtin_memcpy(&v0, &pool[(i*T_C_VKQ::ne + l)*32], sizeof(v0));
                    const float2 a0 = __half22float2(v0);
                    const float2 a1 = __half22float2(VKQ_C[i].x[l]);

                    float2 dstk_val;
                    dstk_val.x = __builtin_fmaf(cms1, a1.x, __builtin_fmaf(cms0, a0.x, 0.0f));
                    dstk_val.y = __builtin_fmaf(cms1, a1.y, __builtin_fmaf(cms0, a0.y, 0.0f));
                    dstk_val.x /= crs;
                    dstk_val.y /= crs;

                    dst_j[i*T_C_VKQ::J + l*2] = dstk_val;
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(Q_in, K_ptr, V_ptr, mask_in, KV_max_ptr, KV_rows_ptr, dst_ptr, pool_ptr, scale, ne01, ne02, s01, s02, s03, ne11, ne12, s11, s12, s13, s21, s22, s23,
        ne32, ne33, s31, s32, s33);
    NO_DEVICE_CODE;
#endif // defined(FLASH_ATTN_AVAILABLE) && defined(AMD_WMMA_256B_AVAILABLE)
}

// qwen35_pfslice_tile for the row list of the slice of the block (Q->ne[3]): a list without a first entry (ggml_cuda_fa_row) takes the copy whose loads check
// the entries. A branch in the K/V loop instead changes the basic blocks of the copy of a list with a first entry, and with them the bits of its result.
template<int DKQ, int DV, int ncols1, int ncols2, bool fill_missing = false>
__launch_bounds__(ggml_cuda_fattn_mma_get_nthreads(DKQ, DV, ncols1*ncols2), ggml_cuda_fattn_mma_get_occupancy(DKQ, DV, ncols1*ncols2))
static __global__ void qwen35_pfslice_f16(
        const float2 * Q_in,
        const char   * K_ptr,
        const char   * V_ptr,
        const half   * mask_in,
        const float  * sinks_in,
        const int    * KV_max_ptr,
        const int  * KV_rows_ptr,
        float      * dst_ptr,
        float2     * pool_ptr,
        const float scale,
        const float max_bias,
        const float m0_,
        const float m1_,
        const uint32_t n_head_log2,
        const float logit_softcap,
        const int32_t ne00, const uint3   ne01, const int32_t ne02, const int32_t ne03,
                            const int32_t s01,  const int32_t s02,  const int32_t s03,
        const int32_t ne10, const int32_t ne11, const int32_t ne12, const int32_t ne13,
                            const int32_t s11,  const int32_t s12,  const int64_t s13,
                            const int32_t s21,  const int32_t s22,  const int64_t s23,
                            const int32_t ne31, const int32_t ne32, const int32_t ne33,
                            const int32_t s31,  const int64_t s32,  const int64_t s33) {
    ggml_cuda_pdl_sync();
    // the slice of the block (sequence in qwen35_pfslice_tile)
    const int iter_j2    = ((int(ne01.z) + ncols1 - 1)/ncols1 + 1) / 2;
    const int iter_z_gqa = (ne02/ne12 + ncols2 - 1) / ncols2;
    const int sequence   = blockIdx.x / (iter_j2*iter_z_gqa*ne12);
    const auto run = [&](auto none) {
        qwen35_pfslice_tile<DKQ, DV, ncols1, ncols2, decltype(none)::value, fill_missing>(Q_in, K_ptr, V_ptr, mask_in, sinks_in, KV_max_ptr, KV_rows_ptr, dst_ptr, pool_ptr,
            scale, max_bias, m0_, m1_, n_head_log2, logit_softcap, ne00, ne01, ne02, ne03, s01, s02, s03, ne10, ne11, ne12, ne13, s11, s12, s13,
            s21, s22, s23, ne31, ne32, ne33, s31, s32, s33);
    };
    if (!KV_rows_ptr || KV_rows_ptr[int64_t(sequence)*ne11] >= 0) {
        run(std::false_type());
    } else {
        run(std::true_type());
    }
}

#endif // defined(GGML_USE_HIP)
