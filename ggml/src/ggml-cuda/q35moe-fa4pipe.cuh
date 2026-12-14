#pragma once

// Included by q35moe-fagqa4.cuh after its kernels: this kernel takes the place of q35moe_fagqa4_wmma<ncols1, ncols2, 2, 8, 20, 132, true, FX> with FX 0 or Q35MOE_FA4X_BURST (qwen35moe.fa4pipe).
#include "common.cuh"
#include "fattn-common.cuh"

#if defined(GGML_USE_HIP)

// half2 of the 16 A tile records of a VKQ step: 4 records of 16 half2, then 4 half2 of skew.
// The 16 lanes of a step are at 16 different offsets modulo 256 bytes when they load, and the threads of a half wave when they store.
#define Q35MOE_FA4PIPE_STEP_NE (4*68)

// The layout comes from the WMMA config of the kernel that this one replaces (ggml_cuda_fattn_mma_get_config_rdna, the config of every device with AMD_WMMA_256B_AVAILABLE).
// The host code needs these numbers too, so they do not use the device-only functions. q35moe_fa4pipe_tile checks them against those.

// Threads of a block: one wave has both groups of 16 Q columns, as q35moe_fagqa4_wmma with G 2.
template<int ncols>
static constexpr __host__ __device__ int q35moe_fa4pipe_nthreads() {
    return ggml_cuda_fattn_mma_get_config_rdna(256, 256, ncols).nthreads/2;
}

// half2 of the shared tile before the parked chunks: A tiles and Q rows of 132 half2, or the result of all waves in the layout of flash_attn_ext_f16 if that is more.
template<int ncols>
static constexpr __host__ __device__ int q35moe_fa4pipe_park0() {
    const int nwarps_ref = ggml_cuda_fattn_mma_get_config_rdna(256, 256, ncols).nthreads/32;
    const int ne_loop    = (nwarps_ref/2)*4*Q35MOE_FA4PIPE_STEP_NE + ncols*132;
    const int ne_combine = nwarps_ref*16*(ggml_cuda_fattn_mma_get_config_rdna(256, 256, ncols).nbatch_combine + 4);
    return ne_loop > ne_combine ? ne_loop : ne_combine;
}

// half2 of the shared tile. A parked chunk is 4 half2 of one VKQ accumulator, a slot has one chunk of each thread of the block.
template<int ncols, int NPK>
static constexpr __host__ __device__ int q35moe_fa4pipe_tile_ne() {
    return q35moe_fa4pipe_park0<ncols>() + NPK*q35moe_fa4pipe_nthreads<ncols>()*4;
}

// Shared memory of one block on gfx11.
#define Q35MOE_FA4PIPE_LDS_BYTES 65536

// No shortest list of K/V rows of its own: the host code takes this kernel for each list that took the kernel of qwen35moe.fagqa4_burst (16384 rows or more).
// On gfx1103 it is faster than the kernels of before from about 8192 rows (2 KV heads, one sequence), and slower at 4096 rows.

// The number of parked chunks: whole accumulators (2 chunks), as many as the shared memory of a block holds. The accumulators of the first VKQ step stay in registers.
// Each parked chunk gives 4 registers to the loads that are on the way. The rule is a bound, not a tuned number: on gfx1103 8 to 14 chunks are within 0.5%.
template<int ncols>
static constexpr __host__ __device__ int q35moe_fa4pipe_npk() {
    const int n_fit = (Q35MOE_FA4PIPE_LDS_BYTES/int(sizeof(half2)) - q35moe_fa4pipe_park0<ncols>())/(q35moe_fa4pipe_nthreads<ncols>()*4);
    const int n_max = 2*2*(256/32 - 1); // 2 chunks for each of the 2 groups of Q columns in 7 of the 8 VKQ steps
    return (n_fit < n_max ? n_fit : n_max) & ~1;
}

#if defined(AMD_WMMA_256B_AVAILABLE)
// q35moe_perm_b32 with sel as a literal of the instruction: no register holds the selector.
static __device__ __forceinline__ uint32_t q35moe_fa4pipe_perm(const uint32_t s0, const uint32_t s1, const uint32_t sel) {
    uint32_t d;
    asm("v_perm_b32 %0, %1, %2, %3" : "=v"(d) : "v"(s0), "v"(s1), "i"(sel));
    return d;
}

// q35moe_q8_part::d2 with q35moe_fa4pipe_perm.
static __device__ __forceinline__ half2 q35moe_fa4pipe_d2(const q35moe_q8_part & k, const int b) {
    const uint32_t w = k.word(b/4);
    const uint32_t d = q35moe_fa4pipe_perm(w, w, b % 4 == 0 ? 0x01000100u : 0x03020302u);
    half2 r;
    __builtin_memcpy(&r, &d, sizeof(r));
    return r;
}

// q35moe_q8_part::h2 with q35moe_fa4pipe_perm.
static __device__ __forceinline__ half2 q35moe_fa4pipe_h2(const q35moe_q8_part & k, const int b, const half2 d) {
    const uint32_t p = q35moe_fa4pipe_perm(0x64646464u, k.word(b/4) ^ 0x80808080u, b % 4 == 0 ? 0x04010400u : 0x04030402u);
    half2 q;
    __builtin_memcpy(&q, &p, sizeof(q));
    return (q + make_half2(-1152.0f, -1152.0f)) * d;
}

// No code. A use of each load of the part that cannot go before the value dep is there, and no code that reads the part can go before this use.
// Without it the compiler moves the first steps of the conversion up to the loads, and the wait with them.
static __device__ __forceinline__ void q35moe_fa4pipe_use_after(q35moe_q8_part & k, const float dep) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        asm volatile("" : "+v"(k.c[i]) : "v"(dep));
    }
    asm volatile("" : "+v"(k.t) : "v"(dep));
}

// half2 from the start of the A tiles of a VKQ step to record r of the step (r is 0 to 15). A load or store is one address per thread plus a constant.
static constexpr __device__ int q35moe_fa4pipe_rec(const int r) {
    return (r >> 2)*(Q35MOE_FA4PIPE_STEP_NE/4) + (r & 3)*16;
}

// q35moe_fagqa4_q8_store_A with the records of q35moe_fa4pipe_rec: the same values. u: the VKQ step of the block, m: place of the pair of rows in a record.
static __device__ __forceinline__ void q35moe_fa4pipe_q8_store_A(
        half2 * __restrict__ tile_A, const int u, const int m, const q35moe_q8_blk & a, const q35moe_q8_blk & b) {
    const uint32_t ds = q35moe_fa4pipe_perm(b.word(0), a.word(0), 0x05040100u);
    half2 d;
    __builtin_memcpy(&d, &ds, sizeof(d));
    half2 * const base = tile_A + u*Q35MOE_FA4PIPE_STEP_NE + m;
#pragma unroll
    for (int p = 0; p < QK8_0/2; ++p) {
        const int  w  = (2 + 2*p)/4;
        const bool lo = (2 + 2*p) % 4 == 0; // the two int8 are the low half of their word
        const uint32_t x0 = q35moe_fa4pipe_perm(b.word(w), a.word(w), lo ? 0x0C040C00u : 0x0C060C02u) ^ 0x64806480u;
        const uint32_t x1 = q35moe_fa4pipe_perm(b.word(w), a.word(w), lo ? 0x0C050C01u : 0x0C070C03u) ^ 0x64806480u;
        half2 q0;
        half2 q1;
        __builtin_memcpy(&q0, &x0, sizeof(q0));
        __builtin_memcpy(&q1, &x1, sizeof(q1));
        half2 * dst = base + q35moe_fa4pipe_rec(p);
        dst[0] = (q0 + make_half2(-1152.0f, -1152.0f)) * d;
        dst[8] = (q1 + make_half2(-1152.0f, -1152.0f)) * d;
    }
}

// q35moe_fagqa4_wmma_tile<ncols1, ncols2, 2, 4, SA, 132, needs_fixup, is_fixup, true, Q35MOE_FA4X_BURST> with other loads and waits, see there.
// No WMMA or float statement differs for a value of the result, so the result has the same bits. The differences:
// - The loads of a tile go out in an order with fixed waits: the second half of V and the first K part of the next tile at the start of the last K burst,
//   the first half of V of the next tile after it. The warp waits for the first two after the last K burst, so the loads of the next tile are on the way
//   during the softmax and the VKQ steps. Statements with no code keep each group of loads at its place. With another order the result is the same.
// - NPK: the last NPK chunks of the VKQ accumulators (in the order step, group, half of the accumulator) are in shared memory between their VKQ steps,
//   each thread has its own 16 bytes per chunk. A parked chunk gets the scale of the softmax right before its WMMA, not in the softmax:
//   the same multiply on the same value, then the same WMMA.
// - needs_fixup and is_fixup are run-time values, they only say where the results of the part go. The kernel has one copy of the K/V tile loop
//   (and one with none for a list without a first entry).
//   The lines after the tile loop are the ones of that function, with these two values.
// - The A tiles have the records of q35moe_fa4pipe_rec, the selectors of v_perm_b32 are literals.
// The caller gives a tile of q35moe_fa4pipe_tile_ne() half2.
// none: the list has no first entry (rows[0] < 0), its padding entries load nothing (ggml_cuda_fa_row).
template<int ncols1, int ncols2, int NPK, bool none>
static __device__ __forceinline__ void q35moe_fa4pipe_tile(
        const float2  * const __restrict__ Q_f2,
        const half2   * const __restrict__ K_h2,
        const half2   * const __restrict__ V_h2,
        const half    * const __restrict__ mask_h,
        const int32_t * const __restrict__ rows,
        float2        * const __restrict__ dstk,
        float2        * const __restrict__ dstk_fixup,
        half2         * const __restrict__ tile,
        const float scale,
        const int ne01,
        const int ne02,
        const int stride_Q1,
        const int stride_Q2,
        const int stride_K,
        const int stride_V,
        const int stride_mask,
        const int kb0_start,
        const int kb0_stop,
        const bool needs_fixup,
        const bool is_fixup) {
    constexpr int DKQ    = 256;
    constexpr int DV     = 256;
    constexpr int ncols  = ncols1*ncols2;
    constexpr int G      = 2;
    constexpr int NB     = 4;
    using     T_A_KQ     = typename mma_tile_sizes<DKQ, ncols>::T_A_KQ;
    using     T_B_KQ     = typename mma_tile_sizes<DKQ, ncols>::T_B_KQ;
    using     T_C_KQ     = typename mma_tile_sizes<DKQ, ncols>::T_C_KQ;
    using     T_A_VKQ    = typename mma_tile_sizes<DKQ, ncols>::T_A_VKQ;
    using     T_B_VKQ    = typename mma_tile_sizes<DKQ, ncols>::T_B_VKQ;
    using     T_C_VKQ    = typename mma_tile_sizes<DKQ, ncols>::T_C_VKQ;

    constexpr int warp_size      = ggml_cuda_get_physical_warp_size();
    constexpr int cols_per_warp  = T_B_KQ::I;
    constexpr int nwarps_ref     = ggml_cuda_fattn_mma_get_nthreads(DKQ, DV, ncols) / warp_size;
    constexpr int np             = nwarps_ref * cols_per_warp/ncols; // Number of parallel warps per Q column in the kernel that this one replaces.
    constexpr int nwarps         = q35moe_fagqa4_nwarps<ncols, G>();
    constexpr int nbatch_fa      = ggml_cuda_fattn_mma_get_nbatch_fa     (DKQ, DV, ncols);
    constexpr int nbatch_K2      = ggml_cuda_fattn_mma_get_nbatch_K2     (DKQ, DV, ncols);
    constexpr int nbatch_V2      = ggml_cuda_fattn_mma_get_nbatch_V2     (DKQ, DV, ncols);
    constexpr int nbatch_combine = ggml_cuda_fattn_mma_get_nbatch_combine(DKQ, DV, ncols);

    constexpr int stride_tile_Q = 132;
    constexpr int ne_wave_A     = 4*Q35MOE_FA4PIPE_STEP_NE;   // A tiles of one wave: the VKQ steps of half a V row
    constexpr int tile_stride   = nbatch_combine + 4;
    constexpr int NVKQ          = DV/(2*T_C_VKQ::J);          // VKQ steps of a tile
    constexpr int ne_slot       = nwarps*warp_size*4;         // half2 of one slot of parked chunks
    constexpr int q_park        = 2*G*NVKQ - NPK;             // first parked chunk

    static_assert(warp_size == 32 && cols_per_warp == 16 && ncols % cols_per_warp == 0 && (ncols/cols_per_warp) % G == 0, "other split of the Q columns");
    static_assert(np >= 2 && np*T_A_KQ::I == nbatch_fa && nwarps*G == nwarps_ref, "other split of the KV rows");
    static_assert(nbatch_K2 == DKQ/2 && nbatch_V2 == DV/2, "other tile sizes");
    static_assert((DV/2) % nbatch_combine == 0 && nbatch_combine % warp_size == 0 && np*cols_per_warp % warp_size == 0, "other layout of the result");
    static_assert(T_A_KQ::I == 16 && T_A_KQ::J == 8 && T_B_KQ::J == 8 && T_C_KQ::ne == 8 && T_A_VKQ::I == 32 && T_A_VKQ::ne == 16 && T_C_VKQ::J == 16, "other WMMA tiles");
    static_assert(DKQ/2 == T_A_KQ::I*T_A_KQ::J, "a warp must have as many WMMA steps of K as rows of V");
    static_assert(ncols % nwarps == 0, "each warp must put the same number of Q rows in shared memory");
    static_assert(DKQ == 4*QK8_0*2 && DV == DKQ && T_A_KQ::J*4 == QK8_0, "bad row size");
    static_assert(T_C_VKQ::ne == 8 && NVKQ == 8 && DV/T_A_VKQ::I == NVKQ && nbatch_fa == 2*warp_size, "bad size of the accumulators");
    static_assert(ne_slot == q35moe_fa4pipe_nthreads<ncols>()*4 && q35moe_fa4pipe_park0<ncols>() % 4 == 0, "bad slot of parked chunks");
    static_assert(q35moe_fa4pipe_park0<ncols>() >= nwarps*ne_wave_A + ncols*stride_tile_Q && q35moe_fa4pipe_park0<ncols>() >= nwarps_ref*16*(nbatch_combine + 4),
        "the parked chunks must be after the A tiles, the Q rows and the result of the waves");
    static_assert(NPK >= 0 && NPK <= 2*G*(NVKQ - 1) && q35moe_fa4pipe_tile_ne<ncols, NPK>()*sizeof(half2) <= Q35MOE_FA4PIPE_LDS_BYTES, "bad number of parked chunks");

    const int lane   = threadIdx.x % T_A_KQ::I;         // K row of this thread in the rows of the warp, also its Q column in each group.
    const int ip_w   = threadIdx.y % np;                // The parallel warp of the kernel that this one replaces whose K/V rows this warp has.
    const int g0     = (threadIdx.y / np)*G;            // First group of 16 Q columns of this warp.
    const int i_warp = ip_w*T_A_KQ::I;                  // First row of this warp in a tile of nbatch_fa rows.

    half2 * const tile_A = tile + threadIdx.y*ne_wave_A; // A tiles of this warp
    half2 * const tile_Q = tile + nwarps*ne_wave_A;
    // The A tile of this lane in the first VKQ step of a half of V.
    const half2 * const tile_A_lane = tile_A + q35moe_fa4pipe_rec(lane);

    // Chunk l/4 of the accumulator of group g and VKQ step i is parked.
    const auto parked = [](const int g, const int i, const int l) {
        return (G*i + g)*2 + l/4 >= q_park;
    };

    T_C_VKQ VKQ_C[G][NVKQ];
    // The parked chunks of this thread: slot c is at c*ne_slot. The 32 lanes of a wave have 512 bytes side by side in each slot.
    [[maybe_unused]] half2 * const tile_P = tile + q35moe_fa4pipe_park0<ncols>() + (threadIdx.y*warp_size + threadIdx.x)*4;
    [[maybe_unused]] half2 scale_P[G];
    const auto park_io = [&](const int g, const int i, const bool store) {
#pragma unroll
        for (int l = 0; l < T_C_VKQ::ne; l += 4) {
            if (parked(g, i, l)) {
                half2 * dst = tile_P + ((G*i + g)*2 + l/4 - q_park)*ne_slot;
                if (store) {
                    ggml_cuda_memcpy_1<16>(dst, VKQ_C[g][i].x + l);
                } else {
                    ggml_cuda_memcpy_1<16>(VKQ_C[g][i].x + l, dst);
                }
            }
        }
    };
#pragma unroll
    for (int i = 0; i < NVKQ; ++i) {
#pragma unroll
        for (int g = 0; g < G; ++g) {
            park_io(g, i, true);
        }
    }

    float KQ_rowsum[G];
    float KQ_max[G];
#pragma unroll
    for (int g = 0; g < G; ++g) {
        KQ_rowsum[g] = 0.0f;
        KQ_max[g]    = -FLT_MAX/2.0f;
    }

    // Q of all columns to shared memory, each thread takes 16 bytes of a row. A column of a token that is not there takes the last token,
    // the kernel that this one replaces has zeros there. No value of these columns goes to the result.
    {
        const half2 scale_h2 = make_half2(scale, scale);
#pragma unroll
        for (int jc0 = 0; jc0 < ncols; jc0 += nwarps) {
            const int jc = jc0 + threadIdx.y;
            const int j  = min(jc / ncols2, ne01 - 1);
            const int c  = jc % ncols2;
            const float2 * src = Q_f2 + j*stride_Q1 + c*stride_Q2 + threadIdx.x*4;
            __align__(16) float2 tmp[4];
            ggml_cuda_memcpy_1<16>(tmp + 0, src + 0);
            ggml_cuda_memcpy_1<16>(tmp + 2, src + 2);
            __align__(16) half2 q[4];
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                q[l] = scale_h2 * make_half2(tmp[l].x, tmp[l].y);
            }
            ggml_cuda_memcpy_1<16>(tile_Q + jc*stride_tile_Q + threadIdx.x*4, q);
        }
    }

    __syncthreads();

    // Q row and mask row of this thread for each of its groups.
    const half2 * Q_lane[G];
    const half  * mask_lane[G];
#pragma unroll
    for (int g = 0; g < G; ++g) {
        const int jc = (g0 + g)*cols_per_warp + lane;
        Q_lane[g]    = tile_Q + jc*stride_tile_Q;
        mask_lane[g] = mask_h + int64_t(min(jc / ncols2, ne01 - 1))*stride_mask;
    }

    // Row numbers of the next tile (K row of this thread, the two V rows of its blocks). The last tile loads its own ones again, so no load is behind a branch.
    // kq: K parts that are on the way, by turns. V_n: the first half of the V blocks of the next tile.
    const int row_pad = max(rows[0], 0); // the row of a padding entry, see ggml_cuda_fa_row
    int row_K_n = 0;
    int r2_n[2] = {0, 0};
    q35moe_q8_part kq[2];
    q35moe_q8_blk  V_n[2];
    const auto pipe_rows = [&](const int k_w) {
        row_K_n = rows[k_w + lane];
        __builtin_memcpy(r2_n, rows + k_w + 2*(threadIdx.x / 4), 2*sizeof(int));
    };
    const auto pipe_K0 = [&]() {
        q35moe_q8_load_row<none>(kq[0], (const char *) (K_h2 + int64_t(ggml_cuda_fa_row(row_K_n, row_pad))*stride_K), row_K_n < 0);
    };
    const auto pipe_V0 = [&]() {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            q35moe_q8_load_row<none>(V_n[i], (const char *) (V_h2 + int64_t(ggml_cuda_fa_row(r2_n[i], row_pad))*stride_V) + (threadIdx.x % 4)*sizeof(block_q8_0), r2_n[i] < 0);
        }
    };
    pipe_rows(kb0_start*nbatch_fa + i_warp);
    pipe_K0();
    pipe_V0();

    // The last tile is done also if kb0_start >= kb0_stop, as in flash_attn_ext_f16_process_tile.
    for (int kb0 = kb0_start; ; ++kb0) {
        const int k_warp = kb0*nbatch_fa + i_warp; // First list entry of this warp.

        // K row of this thread and the mask of the rows of the warp. A negative row is padding, its mask is -inf.
        const int r_K   = row_K_n;
        const int row_K = ggml_cuda_fa_row(r_K, row_pad);
        __align__(16) half mask_w[G][T_A_KQ::I];
        const auto load_mask = [&]() {
#pragma unroll
            for (int g = 0; g < G; ++g) {
#pragma unroll
                for (int i = 0; i < T_A_KQ::I; i += 8) {
                    ggml_cuda_memcpy_1<16>(mask_w[g] + i, mask_lane[g] + k_warp + i);
                }
            }
        };

        // This thread takes one block of each half of two V rows of the warp that are side by side in the A tiles.
        const int m_Vq = threadIdx.x / 4;
        const int u_Vq = threadIdx.x % 4;
        const char * V_row[2];
        uint32_t V_neg = 0; // bit i: the list entry of V_row[i] is padding, +0 for its V values (q35moe_q8_blk::zero_if)
        q35moe_q8_blk V_b[2];

        // Calculate tile of KQ. On the way the first half of the values of the V rows of this warp goes to the shared tile.
        T_C_KQ KQ_C[G];
        // A K row is 4 parts of 2 blocks, one part has the values of 4 WMMA steps. One burst has one K part.
        const char * K_row = (const char *) (K_h2 + int64_t(row_K)*stride_K);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            V_row[i] = (const char *) (V_h2 + int64_t(ggml_cuda_fa_row(r2_n[i], row_pad))*stride_V) + u_Vq*sizeof(block_q8_0);
            V_neg |= uint32_t(r2_n[i] < 0) << i;
        }

        constexpr int i0_L = T_A_KQ::I - NB; // the last burst
        constexpr int i0_M = i0_L - NB;      // the burst at whose start the mask goes out
#pragma unroll
        for (int i0 = 0; i0 < T_A_KQ::I; i0 += NB) {
            // The loads of this burst go out after the last product of the burst before it.
            if (i0 > 0) {
                asm volatile("" : : "v"(KQ_C[G - 1].x[0]));
            }
            // The next K part goes out here.
            if (i0 + NB < T_A_KQ::I) {
                q35moe_q8_load_row<none>(kq[(i0/NB + 1) % 2], K_row + (i0/4 + 1)*2*sizeof(block_q8_0), r_K < 0);
            }
            if (i0 == i0_L) {
                q35moe_q8_load_row<none>(V_b[0], V_row[0] + (DV/(2*QK8_0))*sizeof(block_q8_0), V_neg & 1u);
                q35moe_q8_load_row<none>(V_b[1], V_row[1] + (DV/(2*QK8_0))*sizeof(block_q8_0), V_neg & 2u);
                // The first K part of the next tile is its own group of loads.
                asm volatile("");
                pipe_K0();
            }
            if (i0 == i0_M) {
                load_mask();
            }
            if (i0 == 0) {
                pipe_rows(kb0 + 1 < kb0_stop ? k_warp + nbatch_fa : k_warp);
            }

            // The part of this burst. Its wait cannot go before the last product of the burst before it, and its conversion not before the wait.
            q35moe_q8_part & K_c = kq[(i0/NB) % 2];
            if (i0 == 0) {
                K_c.use();
            } else {
                q35moe_fa4pipe_use_after(K_c, KQ_C[G - 1].x[0]);
            }
            if (i0 == 0) {
                V_n[0].use();
                V_n[1].use();
                V_n[0].zero_if(V_neg & 1u);
                V_n[1].zero_if(V_neg & 2u);
                q35moe_fa4pipe_q8_store_A(tile_A, u_Vq, m_Vq, V_n[0], V_n[1]);
            }
#pragma unroll
            for (int b = 0; b < NB; ++b) {
                const int s  = i0 + b;                        // WMMA step, it has T_A_KQ::J half2 of the K row
                const int bs = ((s/2) % 2)*sizeof(block_q8_0); // first byte of the block of this step in its part
                const half2 d = q35moe_fa4pipe_d2(K_c, bs);
                T_A_KQ K_A;
#pragma unroll
                for (int l = 0; l < T_A_KQ::J; ++l) {
                    K_A.x[l] = q35moe_fa4pipe_h2(K_c, bs + 2 + 2*((s % 2)*T_A_KQ::J + l), d);
                }
#pragma unroll
                for (int g = 0; g < G; ++g) {
                    T_B_KQ Q_B;
                    ggml_cuda_memcpy_1<16>(Q_B.x + 0, Q_lane[g] + s*T_B_KQ::J + 0);
                    ggml_cuda_memcpy_1<16>(Q_B.x + 4, Q_lane[g] + s*T_B_KQ::J + 4);
                    mma(KQ_C[g], K_A, Q_B);
                }
            }
        }
        // The wait for the second half of V and for the first K part of the next tile. Without it the kernel is as slow as the one that it replaces on long lists.
        V_b[0].use();
        V_b[1].use();
        kq[0].use();
        // The first half of V of the next tile goes out after the last K burst and before the softmax.
        asm volatile("" : : "v"(KQ_C[G - 1].x[0]));
        pipe_V0();
        asm volatile("" : "+v"(KQ_C[0].x[0]));

        T_B_VKQ B[G];
#pragma unroll
        for (int g = 0; g < G; ++g) {
            // Value l of KQ_C is row 2*l + threadIdx.x/16 of the warp, see T_C_KQ::get_j.
#pragma unroll
            for (int l = 0; l < T_C_KQ::ne; ++l) {
                KQ_C[g].x[l] += __half2float(threadIdx.x < 16 ? mask_w[g][2*l] : mask_w[g][2*l + 1]);
            }

            // Calculate softmax for each KQ column using the current max. value.
            // The divisor is stored in KQ_rowsum and will be applied at the end.
            float KQ_max_new = KQ_max[g];
#pragma unroll
            for (int l = 0; l < T_C_KQ::ne; ++l) {
                KQ_max_new = fmaxf(KQ_max_new, KQ_C[g].x[l] + FATTN_KQ_MAX_OFFSET);
            }
            // Values per KQ column are spread across 2 threads:
            KQ_max_new = fmaxf(KQ_max_new, __shfl_xor(KQ_max_new, 16, warp_size));

            // Both exp arguments are not above 0 (or NaN), see QWEN35_PFX_EXP in q35moe_fagqa4_wmma_tile.
            float KQ_rowsum_add = 0.0f;
#pragma unroll
            for (int l = 0; l < T_C_KQ::ne; ++l) {
                KQ_C[g].x[l] = qwen35_pf_expf_nonpos(KQ_C[g].x[l] - KQ_max_new);
                KQ_rowsum_add += KQ_C[g].x[l];
            }

            {
                const float KQ_max_diff = KQ_max[g] - KQ_max_new;
                float KQ_max_scale = qwen35_pf_expf_nonpos(KQ_max_diff);
                KQ_max[g] = KQ_max_new;

                *((uint32_t *) &KQ_max_scale) *= KQ_max_diff >= SOFTMAX_FTZ_THRESHOLD;

                // Scale previous KQ_rowsum to account for a potential increase in KQ_max:
                KQ_rowsum[g] = KQ_max_scale*KQ_rowsum[g] + KQ_rowsum_add;

                // A parked chunk gets this scale at its VKQ step.
                const half2 KQ_max_scale_h2 = make_half2(KQ_max_scale, KQ_max_scale);
                scale_P[g] = KQ_max_scale_h2;
#pragma unroll
                for (int i = 0; i < NVKQ; ++i) {
#pragma unroll
                    for (int l = 0; l < T_C_VKQ::ne; ++l) {
                        if (!parked(g, i, l)) {
                            VKQ_C[g][i].x[l] *= KQ_max_scale_h2;
                        }
                    }
                }
            }

            // Convert KQ C tile into B tile for VKQ calculation:
            B[g] = get_half2(KQ_C[g]);
        }

        // Calculate VKQ tile, need to use logical rather than physical elements for i0 due to transposition of V:
#pragma unroll
        for (int i_VKQ_0 = 0; i_VKQ_0 < DV; i_VKQ_0 += T_A_VKQ::I) {
            const int iv = i_VKQ_0/T_A_VKQ::I; // VKQ step
            if (i_VKQ_0 == DV/2) {
                // A use of each load of V_b that cannot go before the last product of the step before, and no code that reads V_b can go before this use.
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    asm volatile("" : "+v"(V_b[i].c[0]) : "v"(VKQ_C[G - 1][iv - 1].x[0]));
                    asm volatile("" : "+v"(V_b[i].c[1]) : "v"(VKQ_C[G - 1][iv - 1].x[0]));
                    asm volatile("" : "+v"(V_b[i].t)    : "v"(VKQ_C[G - 1][iv - 1].x[0]));
                }
                V_b[0].zero_if(V_neg & 1u);
                V_b[1].zero_if(V_neg & 2u);
                q35moe_fa4pipe_q8_store_A(tile_A, u_Vq, m_Vq, V_b[0], V_b[1]);
            }

            // The A tile of this lane for the step, see q35moe_store_A.
            const half2 * src = tile_A_lane + (iv % (NVKQ/2))*Q35MOE_FA4PIPE_STEP_NE;
            T_A_VKQ A;
#pragma unroll
            for (int l = 0; l < T_A_VKQ::ne; l += 4) {
                ggml_cuda_memcpy_1<16>(A.x + l, src + l);
            }
#pragma unroll
            for (int g = 0; g < G; ++g) {
                park_io(g, iv, false);
#pragma unroll
                for (int l = 0; l < T_C_VKQ::ne; ++l) {
                    if (parked(g, iv, l)) {
                        VKQ_C[g][iv].x[l] *= scale_P[g];
                    }
                }
                mma(VKQ_C[g][iv], A, B[g]);
                park_io(g, iv, true);
            }
        }

        // A use in this block, or the compiler moves the loads of the next tile behind the last VKQ step.
        kq[0].use();
        V_n[0].use();
        V_n[1].use();
        asm volatile("" : : "v"(row_K_n), "v"(r2_n[0]), "v"(r2_n[1]));

        if (kb0 >= kb0_stop - 1) {
            break;
        }
    }

#pragma unroll
    for (int i = 0; i < NVKQ; ++i) {
#pragma unroll
        for (int g = 0; g < G; ++g) {
            park_io(g, i, false);
        }
    }

    // From here on the lines are those of q35moe_fagqa4_wmma_tile, with a zero in the indexes of the stores. The compiler does not know that it is zero,
    // so the addresses of the stores are made here. Made before the tiles they stay in scratch memory during the tiles, and a kernel with about
    // 2000 bytes of it per thread is 90 us slower per launch. A helper for both tile functions gives the kernels of before another instruction text.
    int zero = 0;
    asm volatile("" : "+v"(zero));

    // Finally, sum up partial KQ rowsums. The partial sums are spread across 2 threads.
#pragma unroll
    for (int g = 0; g < G; ++g) {
        KQ_rowsum[g] += __shfl_xor(KQ_rowsum[g], 16, warp_size);
    }

    // Combine VKQ accumulator values of the np parallel warps as flash_attn_ext_f16 does it, in the same shared memory layout:
    // the warp with the number w there is group w / np and parallel warp w % np.
    // This takes the whole shared tile, so the other warps must be done with their rows.
    __syncthreads();

    {
        if (threadIdx.x / 16 < 1) {
#pragma unroll
            for (int g = 0; g < G; ++g) {
                const int jc_cwm = ((g0 + g)*np + ip_w)*cols_per_warp + T_C_VKQ::get_i(0) + zero;
                const float2 KQ_cmr = make_float2(KQ_max[g], KQ_rowsum[g]);
                ((float2 *) tile)[jc_cwm*(tile_stride/2) + nbatch_combine/2] = KQ_cmr;
            }
        }

        __syncthreads();
    }

    {
        constexpr int nmeta = np*cols_per_warp/warp_size;

        float KQ_cmn[G];
        float KQ_cms[G][nmeta];
        float KQ_crs[G];

        if (ip_w == 0) {
#pragma unroll
            for (int g = 0; g < G; ++g) {
                const int jc_meta = (g0 + g)*np*cols_per_warp + threadIdx.x + zero;
                const float2 * const meta_ptr = ((const float2 *) tile) + jc_meta*(tile_stride/2) + nbatch_combine/2;

                // Combine the meta data for parallel warps via shared memory.
                float2 meta[nmeta];
#pragma unroll
                for (int imeta = 0; imeta < nmeta; ++imeta) {
                    meta[imeta] = meta_ptr[imeta * warp_size * tile_stride/2];
                }

                KQ_cmn[g] = meta[0].x; // KQ combine max new, max between all parallel warps.
#pragma unroll
                for (int imeta = 1; imeta < nmeta; ++imeta) {
                    KQ_cmn[g] = fmaxf(KQ_cmn[g], meta[imeta].x);
                }
#pragma unroll
                for (int offset = np*cols_per_warp/2; offset >= cols_per_warp; offset >>= 1) {
                    if (offset < warp_size) {
                        KQ_cmn[g] = fmaxf(KQ_cmn[g], __shfl_xor(KQ_cmn[g], offset, warp_size));
                    }
                }

#pragma unroll
                for (int imeta = 0; imeta < nmeta; ++imeta) {
                    KQ_cms[g][imeta] = expf(meta[imeta].x - KQ_cmn[g]);
                }

                KQ_crs[g] = KQ_cms[g][0]*meta[0].y; // KQ combine rowsum, scaled sum of all parallel warps.
#pragma unroll
                for (int imeta = 1; imeta < nmeta; ++imeta) {
                    KQ_crs[g] += KQ_cms[g][imeta]*meta[imeta].y;
                }
#pragma unroll
                for (int offset = np*cols_per_warp/2; offset >= cols_per_warp; offset >>= 1) {
                    if (offset < warp_size) {
                        KQ_crs[g] += __shfl_xor(KQ_crs[g], offset, warp_size);
                    }
                }
            }
        }

        __syncthreads();

        if (ip_w == 0) {
#pragma unroll
            for (int g = 0; g < G; ++g) {
                const int jc_meta = (g0 + g)*np*cols_per_warp + threadIdx.x + zero;
                float2 * const meta_ptr = ((float2 *) tile) + jc_meta*(tile_stride/2) + nbatch_combine/2;

                // Write back combined meta data: combined KQ max scale + rowsum.
#pragma unroll
                for (int imeta = 0; imeta < nmeta; ++imeta) {
                    meta_ptr[imeta * warp_size * tile_stride/2] = make_float2(KQ_cms[g][imeta], KQ_crs[g]);
                }

                // Combined KQ max + rowsum.
                if (needs_fixup && threadIdx.x < cols_per_warp) {
                    float2 * dstk_fixup_meta = dstk_fixup + blockIdx.x*ncols;
                    dstk_fixup_meta[(g0 + g)*cols_per_warp + threadIdx.x + zero] = make_float2(KQ_cmn[g], KQ_crs[g]);
                }
                if (is_fixup && threadIdx.x < cols_per_warp) {
                    float2 * dstk_fixup_meta = dstk_fixup + (gridDim.x + blockIdx.x)*ncols;
                    dstk_fixup_meta[(g0 + g)*cols_per_warp + threadIdx.x + zero] = make_float2(KQ_cmn[g], KQ_crs[g]);
                }
            }
        }
    }

#pragma unroll
    for (int k00 = 0; k00 < DV/2; k00 += nbatch_combine) {
#pragma unroll
        for (int g = 0; g < G; ++g) {
            const int j0 = ((g0 + g)*np + ip_w)*cols_per_warp;
#pragma unroll
            for (int k1 = 0; k1 < nbatch_combine; k1 += T_C_VKQ::J) {
#pragma unroll
                for (int l = 0; l < T_C_VKQ::ne; ++l) {
                    const int j = j0 + T_C_VKQ::get_i(l) + zero;
                    const int k = k1 + T_C_VKQ::get_j(l);

                    tile[j*tile_stride + k] = VKQ_C[g][(k00 + k1)/T_C_VKQ::J].x[l];
                }
            }
        }

        __syncthreads();

        if (ip_w == 0) {
            // The first 2*2*gridDim.x*ncols floats in dstk_fixup are for storing max. values and row sums.
            // The values after that are for the partial results of the individual blocks.
            float2 * dstk_fixup_data = dstk_fixup + gridDim.x*(2*ncols) + blockIdx.x*(ncols*(DV/2));

#pragma unroll
            for (int jc0_dst = 0; jc0_dst < G*cols_per_warp; ++jc0_dst) {
                const int jc_dst = g0*cols_per_warp + jc0_dst;

                const int jc_tile_K = (jc_dst/cols_per_warp)*(np*cols_per_warp) + jc_dst % cols_per_warp;

                const int j_dst = jc_dst / ncols2;
                const int c_dst = jc_dst % ncols2;

                // Only the columns of the tokens that are there, the fixup kernels read no other column.
                if (j_dst >= ne01) {
                    continue;
                }

                const float * meta_j = (const float *) tile + jc_tile_K*tile_stride + nbatch_combine;
#pragma unroll
                for (int k0 = 0; k0 < nbatch_combine; k0 += warp_size) {
                    const int k = k0 + threadIdx.x + zero;

                    float2 dstk_val = make_float2(0.0f, 0.0f);
#pragma unroll
                    for (int ip = 0; ip < np; ++ip) {
                        const float KQ_crs = meta_j[ip*cols_per_warp * tile_stride + 0];
                        const float2 dstk_val_add = __half22float2(tile[(jc_tile_K + ip*cols_per_warp) * tile_stride + k]);
                        dstk_val.x += dstk_val_add.x*KQ_crs;
                        dstk_val.y += dstk_val_add.y*KQ_crs;
                    }

                    if (!needs_fixup && !is_fixup) {
                        const float KQ_rowsum_j = meta_j[1];
                        dstk_val.x /= KQ_rowsum_j;
                        dstk_val.y /= KQ_rowsum_j;
                    }

                    if (is_fixup) {
                        dstk_fixup_data[jc_dst*(DV/2) + k00 + k] = dstk_val;
                    } else {
                        dstk[(j_dst*ne02 + c_dst)*(DV/2) + k00 + k] = dstk_val;
                    }
                }
            }
        }

        __syncthreads();
    }
}
#endif // defined(AMD_WMMA_256B_AVAILABLE)

// q35moe_fagqa4_wmma<ncols1, ncols2, 2, 8, 20, 132, true, Q35MOE_FA4X_BURST> with q35moe_fa4pipe_tile: same arguments, same grid, same K/V rows per block and per part,
// the same bits in dst and in the fixup buffer. The parts of a block go through one call of the tile function in a loop.
// NPK does not change the result: the number of chunks of the VKQ accumulators that are in shared memory between their VKQ steps.
template<int ncols1, int ncols2, int NPK>
__launch_bounds__(q35moe_fa4pipe_nthreads<ncols1*ncols2>(), 1)
static __global__ void q35moe_fa4pipe_wmma(
        const char * Q_ptr,
        const char * K_ptr,
        const char * V_ptr,
        const char * mask_ptr,
        const int  * KV_max_ptr,
        const int  * KV_rows_ptr,
        float      * dst_ptr,
        float2     * dst_meta_ptr,
        const float scale,
        const int32_t ne01, const int32_t ne02, const int32_t ne03, const int32_t nb01, const int32_t nb02, const int32_t nb03,
        const int32_t ne11, const int32_t ne12,
        const int32_t nb11, const int32_t nb12,
        const int32_t nb21, const int32_t nb22,
        const int32_t ne33, const int32_t nb31, const int64_t nb33) {
#if defined(FLASH_ATTN_AVAILABLE) && defined(AMD_WMMA_256B_AVAILABLE)
    constexpr int DV        = 256;
    constexpr int nbatch_fa = ggml_cuda_fattn_mma_get_nbatch_fa(256, DV, ncols1*ncols2);

    __shared__ half2 tile[q35moe_fa4pipe_tile_ne<ncols1*ncols2, NPK>()];

    const int iter_k = ne11 / nbatch_fa;

    // kbc == k block continuous, current index in continuous ijk space.
    int       kbc      = int64_t(blockIdx.x + 0)*(iter_k*ne12*ne03) / gridDim.x;
    const int kbc_stop = int64_t(blockIdx.x + 1)*(iter_k*ne12*ne03) / gridDim.x;

    // kb0 == k start index when in the output tile.
    int kb0_start = kbc % iter_k;
    int kb0_stop  = min(iter_k, kb0_start + kbc_stop - kbc);

    for (;;) {
        // head_end: this part finishes a KV head, it goes to dst (with the fixup when the block does not have the whole head). Else it is the last part of the block.
        const bool head_end = kbc < kbc_stop && kb0_stop == iter_k;
        if (!head_end && kbc >= kbc_stop) {
            break;
        }

        // As q35moe_fagqa4_wmma_part.
        const int gqa_ratio = ne02 / ne12;
        const int sequence  =  kbc /(iter_k*ne12);
        const int z_KV      = (kbc - iter_k*ne12 * sequence)/iter_k;
        const int zt_Q      = z_KV*gqa_ratio; // First query head of the KV head.

        const float2  * Q_f2   = (const float2 *) (Q_ptr + nb03*sequence + nb02*zt_Q);
        const half2   * K_h2   = (const half2  *) (K_ptr + nb12*z_KV);
        const half2   * V_h2   = (const half2  *) (V_ptr + nb22*z_KV);
        const half    * mask_h = (const half   *) (mask_ptr + nb33*(sequence % ne33));
        const int32_t * rows   = KV_rows_ptr + int64_t(sequence)*ne11;
        float2        * dstk   = ((float2 *) dst_ptr) + (sequence*ne01*ne02 + zt_Q) * (DV/2);

        // a list without a first entry (ggml_cuda_fa_row) takes the copy of the tile function whose loads check the entries, out of line
        const auto run = [=](auto none) {
            q35moe_fa4pipe_tile<ncols1, ncols2, NPK, decltype(none)::value>
                (Q_f2, K_h2, V_h2, mask_h, rows, dstk, dst_meta_ptr, tile, scale, ne01, ne02,
                 nb01 / sizeof(float2), nb02 / sizeof(float2), nb11 / sizeof(half2), nb21 / sizeof(half2), nb31 / sizeof(half),
                 kb0_start, min(kb0_stop, KV_max_ptr[sequence] / nbatch_fa), head_end && kb0_start != 0, !head_end);
        };
        if (rows[0] >= 0) {
            run(std::false_type());
        } else {
            ggml_cuda_fa_run_none(run);
        }

        if (!head_end) {
            break;
        }

        kbc += iter_k;
        kbc -= kbc % iter_k;

        kb0_start = 0;
        kb0_stop  = min(iter_k, kbc_stop - kbc);
    }
#else
    GGML_UNUSED_VARS(Q_ptr, K_ptr, V_ptr, mask_ptr, KV_max_ptr, KV_rows_ptr, dst_ptr, dst_meta_ptr, scale,
        ne01, ne02, ne03, nb01, nb02, nb03,
        ne11, ne12,
        nb11, nb12,
        nb21, nb22,
        ne33, nb31, nb33);
    NO_DEVICE_CODE;
#endif // defined(FLASH_ATTN_AVAILABLE) && defined(AMD_WMMA_256B_AVAILABLE)
}

#endif // defined(GGML_USE_HIP)
