#pragma once

// Include from fattn-mma-f16.cuh after flash_attn_ext_f16: it has the tile types and the mask tile load, and it has no include guard.

#if defined(GGML_USE_HIP)

// Rows in shared memory are padded by 16 bytes like in flash_attn_ext_f16: the lanes of a warp read rows that are one stride apart, and without the padding these loads are 7 times slower.
#define QWEN35_PF_STRIDE (128 + 4)
// A V half tile is transposed in shared memory, so a warp reads a WMMA operand with 4 loads of 16 bytes: 128 pairs of elements, 2*16 half2 (32 rows) and the padding per pair.
#define QWEN35_PF_STRIDE_VT (2*16 + 4)

// Shared memory: Q of 64 columns, one half tile of K or V (32 rows, or 128 pairs of elements), the mask tile of up to 16 queries.
#define QWEN35_PF_NBYTES_SHARED ((64*QWEN35_PF_STRIDE + 128*QWEN35_PF_STRIDE_VT)*sizeof(half2) + 16*(64 + 8)*sizeof(half))

// K/V row numbers of 4 rows of a half tile. Warp w takes the rows 4*w .. 4*w + 3 from row0.
// valu (the pfvalu kernel): when indices is set, one 16-byte load of the 4 numbers (16-byte aligned, padding rows see ggml_cuda_fa_row);
// when indices is null, identity row numbers row0 + 4*w .. row0 + 4*w + 3 (caller guarantees ne11 % 64 == 0).
template<bool valu>
static __device__ __forceinline__ void qwen35_pf_load_index(
        int32_t * const __restrict__ idx, const int row0, const int32_t * const __restrict__ indices) {
    if constexpr (valu) {
        if (indices) {
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                idx[q] = indices[row0 + threadIdx.y*4 + q];
            }
        } else {
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                idx[q] = row0 + threadIdx.y*4 + q;
            }
        }
    } else {
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int i = row0 + threadIdx.y*4 + q;
            // K/V rows given per mask column, negative rows are padding (the loads take the row of ggml_cuda_fa_row)
            idx[q] = indices ? indices[i] : i;
        }
    }
}

// Global loads of 4 rows of K or V, 16 bytes per lane and row (base kernel).
// The loads of this file: a padding entry (negative row) loads the row pad, or with none nothing (ggml_cuda_fa_row, ggml_cuda_fa_load_row) or the zero row (qwen35_pf_none_src).
template<bool none>
static __device__ __forceinline__ void qwen35_pf_load_rows(
        half2 (* __restrict__ R)[4], const half2 * const __restrict__ KV, const int stride_KV, const int32_t * const __restrict__ idx, const int pad) {
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const int i = ggml_cuda_fa_row(idx[q], pad);
        ggml_cuda_fa_load_row<16, none>(R[q], KV + int64_t(i)*stride_KV + threadIdx.x*4, idx[q] < 0);
    }
}

// pfvalu kernels, copy for a list without a first entry (none): a padding entry reads at lane_b in the zero row (ggml_cuda_fa_zero_row, as the MMA kernel), not K/V.
// A select of the address, not a branch per row: with the branches the copy for the last tile of a Stream-K block (is_fixup) spilled to scratch memory.
static __device__ __forceinline__ const char * qwen35_pf_none_src(const char * src, const uint32_t lane_b, const bool is_pad) {
    return is_pad ? (const char *) ggml_cuda_fa_zero_row + lane_b : src;
}

// Global loads of the mask tile, 2 queries per warp and 2 keys per lane. Same layout in shared memory as flash_attn_ext_f16_load_mask.
template<int ncols1, int nwarps>
static __device__ __forceinline__ void qwen35_pf_load_mask(
        uint32_t * const __restrict__ M, const half * const __restrict__ mask_h, const int stride_mask, const int k_VKQ_0, const int j0, const uint3 ne01) {
#pragma unroll
    for (int j1 = 0; j1 < ncols1; j1 += nwarps) {
        const int j_vram = fastmodulo(j0 + j1 + threadIdx.y, ne01);
        ggml_cuda_memcpy_1<sizeof(half2)>(M + j1/nwarps, mask_h + int64_t(j_vram)*stride_mask + k_VKQ_0 + 2*threadIdx.x);
    }
}

template<int ncols1, int nwarps, int nbatch_fa>
static __device__ __forceinline__ void qwen35_pf_store_mask(half * const __restrict__ tile_mask, const uint32_t * const __restrict__ M) {
#pragma unroll
    for (int j1 = 0; j1 < ncols1; j1 += nwarps) {
        ggml_cuda_memcpy_1<sizeof(half2)>(tile_mask + (j1 + threadIdx.y)*(nbatch_fa + 8) + 2*threadIdx.x, M + j1/nwarps);
    }
}

// K rows as they are: tile[row][element].
static __device__ __forceinline__ void qwen35_pf_store_rows(half2 * const __restrict__ tile, const half2 (* __restrict__ R)[4]) {
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        ggml_cuda_memcpy_1<16>(tile + (threadIdx.y*4 + q)*QWEN35_PF_STRIDE + threadIdx.x*4, R[q]);
    }
}

// Place of the pair of elements p in the transposed V half tile. The 16 lanes of a half warp store the pairs 4*lane + d and load the pairs p0 + lane.
// The pairs of each group of 16 are rotated by the group number, so that both sets of 16 accesses are at different offsets modulo 256 bytes (the same offset costs 4 times as much).
static __device__ __forceinline__ int qwen35_pf_pair_pos(const int p) {
    return (p & ~15) | ((p + (p >> 4)) & 15);
}

// V rows transposed: tile[pair of elements][element%2][row], 32 rows. One store of 8 bytes holds an element of the 4 rows of the warp.
static __device__ __forceinline__ void qwen35_pf_store_rows_t(half2 * const __restrict__ tile, const half2 (* __restrict__ R)[4]) {
    const uint32_t * r = (const uint32_t *) R;
#pragma unroll
    for (int d = 0; d < 4; ++d) {
        const uint32_t a = r[0*4 + d];
        const uint32_t b = r[1*4 + d];
        const uint32_t c = r[2*4 + d];
        const uint32_t g = r[3*4 + d];
        __align__(8) const uint32_t lo[2] = {(a & 0xFFFFu) | (b << 16), (c & 0xFFFFu) | (g << 16)};
        __align__(8) const uint32_t hi[2] = {(a >> 16) | (b & 0xFFFF0000u), (c >> 16) | (g & 0xFFFF0000u)};
        half2 * dst = tile + qwen35_pf_pair_pos(threadIdx.x*4 + d)*QWEN35_PF_STRIDE_VT + threadIdx.y*2;
        ggml_cuda_memcpy_1<8>(dst +  0, lo);
        ggml_cuda_memcpy_1<8>(dst + 16, hi);
    }
}

// Barrier of the K/V loop. With lds_only (the pfvalu kernel) it only orders shared memory: __syncthreads() also waits for all global loads of the wave and
// invalidates the L0 cache (workgroup scope in WGP mode), but the loop shares data only through shared memory, so the global loads of the next half tile
// stay in flight across it.
template<bool lds_only>
static __device__ __forceinline__ void qwen35_pf_sync() {
    if constexpr (lds_only) {
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
        __builtin_amdgcn_s_barrier();
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
    } else {
        __syncthreads();
    }
}

// pfvalu: a K stage is the elements 0-127 or 128-255 of all 64 rows of a tile, 64 half2 per row and the padding.
#define QWEN35_PF_STRIDE_KS (64 + 4)

// pfx: parts of the pfvalu kernel (qwen35.pfvalu, qwen35moe.pfvalu) with fewer instructions for the same values; the pfvalu kernel has all four.
// The verification attention of qwen35moe.fa4valu (q35moe-fagqa4.cuh) takes some of them.
#define QWEN35_PFX_EXP   1 // exp of the softmax without the overflow test, its arguments are not above 0
#define QWEN35_PFX_MASK  2 // mask rows in shared memory with the even keys first: 2 loads of 16 bytes per lane instead of 16 loads of 2 bytes
#define QWEN35_PFX_CVT   4 // KQ to the B tiles of the PV products: pairs converted to half, swapped across the half warps with permlanex16 instead of shared memory
#define QWEN35_PFX_ADDR  8 // K/V rows at 32-bit offsets from the base of the head: one 24-bit multiply-add per row instead of 64-bit arithmetic
#define QWEN35_PFX_VALU (QWEN35_PFX_EXP | QWEN35_PFX_MASK | QWEN35_PFX_CVT | QWEN35_PFX_ADDR)
#define QWEN35_PFX_Q8   16 // qwen35moe.fa8q8, with ADDR: K/V are Q8_0 rows, each lane makes in registers the halves of the F16 copy that it would load
#define QWEN35_PFX_QPRE 32 // qwen35.pfqpre, qwen35moe.pfqpre: the Q fragment of the first k step of a K stage is read before the barrier of the stage
#define QWEN35_PFX_KEEP 64 // qwen35moe.pfkeep and qwen35.pfplan, with QPRE: the Q fragments of the first QWEN35_PF_NKEEP k steps of each K stage stay in registers for all K/V tiles

// pfx KEEP: k steps of a K stage whose Q fragment stays in registers, 8 registers each for both stages. With 2 the K/V loop has 216 of 256 registers live at its peak (4: 248).
#define QWEN35_PF_NKEEP 2

// pfx KEEP: n tiles in registers. No object for n = 0: an array that is not used changes the instruction order of the kernels without KEEP.
template<typename T, int n>
struct qwen35_pf_frags {
    T x[n];
    __device__ __forceinline__ T & at(const int i) { return x[i]; }
};
template<typename T>
struct qwen35_pf_frags<T, 0> {
    __device__ __forceinline__ T at(const int) const { return T(); }
};

// pfx KEEP: the value stays, the compiler does not know it. A lane number made from such a thread id is made again where it is used: it does not hold a register through the K/V loop.
static __device__ __forceinline__ uint32_t qwen35_pf_opaque(uint32_t v) {
    asm volatile("" : "+v"(v));
    return v;
}

// expf as the compiler expands it for gfx1103 (llvm.exp.f32 without fast-math flags: x*log2(e) as a sum of two parts, v_exp_f32 of the fraction, ldexp, 0 below the underflow limit),
// without the test for the overflow limit: the softmax only takes arguments that are not above 0 (or NaN). The same operations on the same values otherwise.
static __device__ __forceinline__ float qwen35_pf_expf_nonpos(const float x) {
#pragma clang fp contract(off)
    const float ph = x * 0x1.715476p+0f;
    const float pl = __builtin_fmaf(x, 0x1.4ae0bep-26f, __builtin_fmaf(x, 0x1.715476p+0f, -ph));
    const float e  = __builtin_rintf(ph);
    const float r  = __builtin_amdgcn_ldexpf(__builtin_amdgcn_exp2f((ph - e) + pl), int(e));
    return x < -0x1.9d1da0p+6f ? 0.0f : r;
}

// The value of lane i^16 (__shfl_xor_sync with offset 16 in a warp of 32) without shared memory.
static __device__ __forceinline__ uint32_t qwen35_pf_swap16(const uint32_t v) {
    return __builtin_amdgcn_permlanex16(v, v, 0x76543210u, 0xfedcba98u, false, false);
}

static __device__ __forceinline__ float qwen35_pf_swap16(const float v) {
    return __uint_as_float(qwen35_pf_swap16(__float_as_uint(v)));
}

// pfx ADDR: global loads of 4 rows of K or V, 16 bytes per lane and row, at offset row*stride_b + lane_b from KV. The caller makes sure that the rows and strides
// are below 2^24 and that the offsets fit into 31 bits. sel: with none a padding entry reads the zero row (qwen35_pf_none_src) instead of loading nothing.
template<bool none, bool sel = false>
static __device__ __forceinline__ void qwen35_pf_load_rows_off(
        half2 (* __restrict__ R)[4], const char * const __restrict__ KV, const uint32_t stride_b, const int32_t * const __restrict__ idx, const int pad) {
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        // unsigned offsets: the base stays in scalar registers and the load takes the 32-bit offset
        const uint32_t off = uint32_t(__umul24(ggml_cuda_fa_row(idx[q], pad), stride_b)) + threadIdx.x*16;
        if constexpr (none && sel) {
            ggml_cuda_memcpy_1<16>(R[q], qwen35_pf_none_src(KV + off, threadIdx.x*16, idx[q] < 0));
        } else {
            ggml_cuda_fa_load_row<16, none>(R[q], KV + off, idx[q] < 0);
        }
    }
}

// pfx ADDR: global loads of stage s of K for the 8 rows of a warp. Load q: lanes 0-15 take the row q of the first half tile, lanes 16-31 the row q of the
// second one, 16 bytes per lane.
template<bool none>
static __device__ __forceinline__ void qwen35_pf_load_rows_ks_off(
        half2 (* __restrict__ R)[4], const char * const __restrict__ K, const uint32_t stride_b, const int32_t (* __restrict__ idx)[4], const int s,
        const int pad) {
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        // both numbers first and a select of the values: a select of idx[0][q] or idx[1][q] as places becomes a lane-dependent index into idx (compares and selects)
        const int i0 = idx[0][q];
        const int i1 = idx[1][q];
        const int i  = threadIdx.x < 16 ? i0 : i1;
        const uint32_t off = uint32_t(__umul24(ggml_cuda_fa_row(i, pad), stride_b)) + uint32_t(s*256) + (threadIdx.x % 16)*16;
        if constexpr (none) {
            ggml_cuda_memcpy_1<16>(R[q], qwen35_pf_none_src(K + off, uint32_t(s*256) + (threadIdx.x % 16)*16, i < 0));
        } else {
            ggml_cuda_fa_load_row<16, none>(R[q], K + off, i < 0);
        }
    }
}

// pfx Q8: the K/V data of a lane as Q8_0 for the 4 rows of a load: the 8 int8 of its elements and the scale of their block.
// The lanes, rows and elements are the ones of R in the F16 kernel. A Q8_0 block has 34 bytes (half d, 32 int8), so these loads are only 2-byte aligned.
struct qwen35_pf_q8 {
    uint32_t qs[4][2];
    uint32_t d[4];
};

// pfx Q8: load q of a lane, the elements 8*e .. 8*e + 7 of the row at byte off_row: the scale of block e/4 and the int8 8*(e%4) .. 8*(e%4) + 7 of that block.
// none and is_pad: the bytes of the zero row (qwen35_pf_none_src), scale and int8 0 give the halves +0.
template<bool none>
static __device__ __forceinline__ void qwen35_pf_q8_load(
        qwen35_pf_q8 & Rq, const int q, const char * __restrict__ KV, const uint32_t off_row, const int e, const bool is_pad) {
    const char * src = KV;
    uint32_t     off = off_row + uint32_t((e/4)*int(sizeof(block_q8_0)));
    if constexpr (none) {
        src = qwen35_pf_none_src(KV, 0, is_pad);
        off = (is_pad ? 0u : off_row) + uint32_t((e/4)*int(sizeof(block_q8_0)));
    }
    uint16_t d;
    __builtin_memcpy(&d, src + off, sizeof(d));
    Rq.d[q] = d;
    __builtin_memcpy(Rq.qs[q], src + (off + uint32_t(sizeof(half) + (e%4)*8)), sizeof(Rq.qs[q]));
}

// pfx Q8: as qwen35_pf_load_rows_ks_off, stage s of K.
template<bool none>
static __device__ __forceinline__ void qwen35_pf_q8_load_ks(
        qwen35_pf_q8 & Rq, const char * const __restrict__ K, const uint32_t stride_b, const int32_t (* __restrict__ idx)[4], const int s, const int pad) {
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const int i0 = idx[0][q];
        const int i1 = idx[1][q];
        const int i  = threadIdx.x < 16 ? i0 : i1;
        qwen35_pf_q8_load<none>(Rq, q, K, uint32_t(__umul24(ggml_cuda_fa_row(i, pad), stride_b)), 16*s + threadIdx.x % 16, i < 0);
    }
}

// pfx Q8: as qwen35_pf_load_rows_off, 4 rows of a V half tile.
template<bool none>
static __device__ __forceinline__ void qwen35_pf_q8_load_rows(
        qwen35_pf_q8 & Rq, const char * const __restrict__ V, const uint32_t stride_b, const int32_t * const __restrict__ idx, const int pad) {
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        qwen35_pf_q8_load<none>(Rq, q, V, uint32_t(__umul24(ggml_cuda_fa_row(idx[q], pad), stride_b)), threadIdx.x, idx[q] < 0);
    }
}

// pfx Q8: R gets the halves that dequantize_block_q8_0_f16 writes to the F16 copy, __hmul2(half(q), d). The bits 0x6400 | (q ^ 0x80) are the half 1152 + q,
// the sum with -1152 is exact and gives half(q), then the same product with d (one rounding: the exact product of an int8 and a half has at most 19 bits).
// Only these halves go to shared memory and to the WMMA products, as in the F16 kernel: d must not be applied in float or after the products.
static __device__ __forceinline__ void qwen35_pf_q8_to_h2(half2 (* __restrict__ R)[4], const qwen35_pf_q8 & Rq) {
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const uint32_t dd = ggml_hip_perm(Rq.d[q], Rq.d[q], 0x01000100u);
        half2 d;
        __builtin_memcpy(&d, &dd, sizeof(d));
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const uint32_t p = ggml_hip_perm(0x64646464u, Rq.qs[q][c/2] ^ 0x80808080u, c % 2 == 0 ? 0x04010400u : 0x04030402u);
            half2 h;
            __builtin_memcpy(&h, &p, sizeof(h));
            R[q][c] = (h + make_half2(-1152.0f, -1152.0f)) * d;
        }
    }
}

// The rows of a load (bit q: idx[q]) whose list entry is negative, the padding of a row list: their V rows get +0 before the stores to shared
// memory, as in flash_attn_load_tile (zero_neg) and in the copies of hip.fa_rows_f16. With WMMA a product of P = +0 and V < 0 is -0, and the
// sums round differently, so the V of the row that a padding entry reads (ggml_cuda_fa_row) must not reach the products.
static __device__ __forceinline__ uint32_t qwen35_pf_neg_rows(const int32_t * const __restrict__ idx) {
    uint32_t b = 0;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        b |= uint32_t(idx[q] < 0) << q;
    }
    return b;
}

// The bits of qwen35_pf_neg_rows wait in shared memory from the load of the rows to their store, not in registers (the kernels need nearly all
// 256 of them): one byte per warp and V half tile h in the padding of mask row 0, behind its nbatch_fa keys (16 bytes, nothing else uses them).
template<int nbatch_fa>
static __device__ __forceinline__ void qwen35_pf_put_neg(half * const __restrict__ tile_mask, const int h, const int32_t * const __restrict__ idx) {
    const uint32_t b = qwen35_pf_neg_rows(idx);
    if (threadIdx.x == 0) {
        ((uint8_t *) (tile_mask + nbatch_fa))[h*8 + threadIdx.y] = uint8_t(b);
    }
}

template<int nbatch_fa>
static __device__ __forceinline__ uint32_t qwen35_pf_get_neg(const half * const __restrict__ tile_mask, const int h) {
    return ((const uint8_t *) (tile_mask + nbatch_fa))[h*8 + threadIdx.y];
}

// +0 in the rows q of R with bit q of b, as an AND of the bits (no branch)
static __device__ __forceinline__ void qwen35_pf_zero_rows(half2 (* __restrict__ R)[4], const uint32_t b) {
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const uint32_t keep = (b >> q) & 1u ? 0u : 0xFFFFFFFFu;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            uint32_t x;
            __builtin_memcpy(&x, &R[q][c], sizeof(x));
            x &= keep;
            __builtin_memcpy(&R[q][c], &x, sizeof(x));
        }
    }
}

// pfx MASK: the keys 2*lane (low half of M) and 2*lane + 1 (high half) at the places lane and 32 + lane of the row: a lane of a KQ tile reads its 8 keys of one parity at once.
template<int ncols1, int nwarps, int nbatch_fa>
static __device__ __forceinline__ void qwen35_pf_store_mask_eo(half * const __restrict__ tile_mask, const uint32_t * const __restrict__ M) {
#pragma unroll
    for (int j1 = 0; j1 < ncols1; j1 += nwarps) {
        uint16_t * row = (uint16_t *) (tile_mask + (j1 + threadIdx.y)*(nbatch_fa + 8));
        row[threadIdx.x]      = M[j1/nwarps] & 0xFFFFu;
        row[32 + threadIdx.x] = M[j1/nwarps] >> 16;
    }
}

// pfx CVT: get_half2 of a KQ tile for the PV products. Lane i < 16 gets (x[l] of lane i, x[l] of lane i + 16), lane i >= 16 the same pair.
// Each value is converted to half by itself as in get_half2 (make_half2 of two floats), the conversions of a pair come first and the halves are then moved.
template<typename T_B, typename T_C>
static __device__ __forceinline__ T_B qwen35_pf_get_half2(const T_C & c) {
    static_assert(T_B::ne == T_C::ne && T_C::ne % 2 == 0, "bad tiles");
    // own halves at the bottom (lanes < 16) or at the top (lanes >= 16) of each half2
    const uint32_t sel = threadIdx.x < 16 ? 0x05040100u : 0x01000504u;
    T_B ret;
#pragma unroll
    for (int l = 0; l < T_C::ne; l += 2) {
        const half2    own2 = make_half2(c.x[l + 0], c.x[l + 1]);
        const uint32_t own  = *((const uint32_t *) &own2);
        const uint32_t oth  = qwen35_pf_swap16(own);
        const uint32_t r0   = ggml_hip_perm(oth, own, sel);
        const uint32_t r1   = ggml_hip_perm(oth, own, sel + 0x02020202u);
        ret.x[l + 0] = *((const half2 *) &r0);
        ret.x[l + 1] = *((const half2 *) &r1);
    }
    return ret;
}

// pfvalu: one stage of K as tile[row][element of the stage], rows 0-31 from the first half tile, 32-63 from the second one.
static __device__ __forceinline__ void qwen35_pf_store_rows_ks(half2 * const __restrict__ tile, const half2 (* __restrict__ R)[4]) {
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const int row = (threadIdx.x / 16)*32 + threadIdx.y*4 + q;
        ggml_cuda_memcpy_1<16>(tile + row*QWEN35_PF_STRIDE_KS + (threadIdx.x % 16)*4, R[q]);
    }
}

// One output tile of 64 Q columns: 16 queries and 4 query heads of a KV head, or 8 queries and 8 query heads.
// For each query the float operations and their order are the same as in flash_attn_ext_f16_process_tile<256, 256, ncols1, ncols2, 8, false, false, false>.
// Q stays in shared memory. K and V come in half tiles of 32 rows. The global loads of a half tile go out before the product of the half tile before it, and their row numbers one step earlier.
// pfx 0 is the base kernel (qwen35.pfattn, qwen35moe.pfattn). Otherwise pfx has all parts of QWEN35_PFX_VALU: the pfvalu kernel (qwen35.pfvalu, qwen35moe.pfvalu), the same results:
// - the row numbers come in 16-byte loads and the loads of the second K half tile stay before the QK products of the first one;
// - K comes in two stages of 128 elements of all 64 rows instead of two half tiles, so that each Q fragment is read once for the products of both row slices of a warp
//   (rows r0 and nrows + r0); each KQ_C[h] still sums its 16 k steps in the same order;
// - the barriers of the K/V loop only order shared memory (qwen35_pf_sync);
// - the parts of QWEN35_PFX_VALU: fewer instructions for the same operations on the same values.
// pfx Q8 (qwen35moe.fa8q8): K_h2 and V_h2 point to Q8_0 rows, stride_K and stride_V are still in units of 4 bytes. Each lane loads the int8 and the scales
// of the elements that it would load from the F16 copy and makes the same halves before the stores to shared memory, the rest is the same.
// pfx QPRE (qwen35.pfqpre, qwen35moe.pfqpre): one shared memory read of Q is issued earlier, the same operations in the same order.
// pfx KEEP (qwen35moe.pfkeep, qwen35.pfplan): a block that runs a whole output tile reads the Q fragments of the first QWEN35_PF_NKEEP k steps of each K stage once, after the barrier that follows the Q stores.
// The pre-read fragment of QPRE is then the one of the next k step; tile_Q is not written again before the K/V loop ends, so each product gets the bits that its own read would return.
// The lane numbers of the Q stores and of the combine are the same numbers, made from thread ids that the compiler does not follow.
// none: the list has no first entry (indices[0] < 0), its padding entries load nothing (ggml_cuda_fa_row) or, in the pfvalu kernels, the zero row
// (qwen35_pf_none_src): the K stages and the Q8_0 rows always, the F16 V rows in pfkeep. The F16 V rows of pfvalu and pfqpre keep the branch: with the
// 64-bit addresses of the select their copy for the last tile of a Stream-K block spilled to scratch memory.
template<int ncols1, int ncols2, bool needs_fixup, bool is_fixup, int pfx, bool none>
static __device__ __forceinline__ void qwen35_pfattn_process_tile(
        const float2 * const __restrict__ Q_f2,
        const half2  * const __restrict__ K_h2,
        const half2  * const __restrict__ V_h2,
        const half   * const __restrict__ mask_h,
        const int32_t * const __restrict__ indices,
        float2       * const __restrict__ dstk,
        float2       * const __restrict__ dstk_fixup,
        const float scale,
        const uint3 ne01,
        const int ne02,
        const int gqa_ratio,
        const int stride_Q1,
        const int stride_Q2,
        const int stride_K,
        const int stride_V,
        const int stride_mask,
        const int jt,
        const int zt_gqa,
        const int kb0_start,
        const int kb0_stop) {
#if defined(FLASH_ATTN_AVAILABLE) && defined(AMD_WMMA_256B_AVAILABLE)
    constexpr int DKQ    = 256;
    constexpr int DV     = 256;
    constexpr int ncols  = ncols1 * ncols2;
    constexpr int nwarps = 8;

    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    using     T_A_KQ    = typename mma_tile_sizes<DKQ, ncols>::T_A_KQ;
    using     T_B_KQ    = typename mma_tile_sizes<DKQ, ncols>::T_B_KQ;
    using     T_C_KQ    = typename mma_tile_sizes<DKQ, ncols>::T_C_KQ;
    using     T_A_VKQ   = typename mma_tile_sizes<DKQ, ncols>::T_A_VKQ;
    using     T_B_VKQ   = typename mma_tile_sizes<DKQ, ncols>::T_B_VKQ;
    using     T_C_VKQ   = typename mma_tile_sizes<DKQ, ncols>::T_C_VKQ;

    constexpr int  cols_per_warp   = T_B_KQ::I;
    constexpr int  cols_per_thread = get_cols_per_thread();
    constexpr int  np              = nwarps * cols_per_warp/ncols; // Number of parallel warps per Q column.
    constexpr int  nbatch_fa       = ggml_cuda_fattn_mma_get_nbatch_fa     (DKQ, DV, ncols);
    constexpr int  nbatch_combine  = ggml_cuda_fattn_mma_get_nbatch_combine(DKQ, DV, ncols);
    constexpr int  nrows           = nbatch_fa/2; // K/V rows of a half tile.

    static_assert(ggml_cuda_fattn_mma_get_nthreads(DKQ, DV, ncols) == nwarps*warp_size && np == 2 && nbatch_fa == 64 && nbatch_combine == 64 &&
        cols_per_warp == 16 && cols_per_thread == 1 && warp_size == 32, "the kernel is written for this config");
    static_assert(nrows == np*T_A_KQ::I && nrows == np*2*T_A_VKQ::J && nrows == nwarps*4, "a half tile is one WMMA tile per parallel warp");
    static_assert(ncols1 % nwarps == 0 && ncols1 <= 16 && nbatch_fa == 2*warp_size, "the mask tile is 1 or 2 queries per warp and 2 keys per lane");
    static_assert(nwarps <= 8, "qwen35_pf_put_neg: one byte per warp and half tile in the 16 padding bytes of mask row 0");

    constexpr int stride_tile_Q = QWEN35_PF_STRIDE;
    constexpr int stride_tile_K = QWEN35_PF_STRIDE;
    static_assert(stride_tile_Q == DKQ/2 + 4 && QWEN35_PF_STRIDE_VT == nrows + 4 && nrows*stride_tile_K <= (DV/2)*QWEN35_PF_STRIDE_VT, "bad tile strides");
    static_assert(DKQ/2 <= GGML_CUDA_FA_ZERO_ROW_NE2 && DV/2 <= GGML_CUDA_FA_ZERO_ROW_NE2, "qwen35_pf_none_src: the zero row is shorter than a K/V row");
    static_assert(pfx == 0 || (pfx & QWEN35_PFX_VALU) == QWEN35_PFX_VALU, "pfx: 0 or all parts of the pfvalu kernel");
    constexpr bool valu = pfx != 0; // the pfvalu kernel
    static_assert(!valu || (QWEN35_PF_STRIDE_KS == DKQ/4 + 4 && nbatch_fa*QWEN35_PF_STRIDE_KS <= (DV/2)*QWEN35_PF_STRIDE_VT),
        "pfvalu: a K stage must fit into the K/V buffer");
    constexpr bool x_exp   = pfx & QWEN35_PFX_EXP;
    constexpr bool x_mask  = pfx & QWEN35_PFX_MASK;
    constexpr bool x_cvt   = pfx & QWEN35_PFX_CVT;
    constexpr bool x_addr  = pfx & QWEN35_PFX_ADDR;
    constexpr bool x_q8    = pfx & QWEN35_PFX_Q8;
    constexpr bool x_qpre  = pfx & QWEN35_PFX_QPRE;
    constexpr bool x_keep  = pfx & QWEN35_PFX_KEEP;
    constexpr int  nkeep   = x_keep && !needs_fixup && !is_fixup ? QWEN35_PF_NKEEP : 0; // the copies for a part of an output tile keep the loop of pfqpre
    static_assert(!x_q8 || x_addr, "pfx Q8: needs the 32-bit row offsets");
    static_assert(!x_keep || (x_qpre && !x_q8 && nkeep < DKQ/(4*T_A_KQ::J)), "pfx KEEP: with QPRE, a K stage has 8 k steps");
    static_assert(!x_keep || std::is_same_v<T_C_VKQ, tile<16, 16, half2, DATA_LAYOUT_I_MAJOR>>, "pfx KEEP: the lane numbers of the combine are written for this tile");
    static_assert(!x_mask || (np*T_C_KQ::J == nbatch_fa/2 && T_C_KQ::ne == 8), "pfx MASK: a lane reads 8 keys of one parity per KQ tile");
    // pfx ADDR: byte strides of the K/V rows
    const uint32_t stride_K_b = stride_K*sizeof(half2);
    const uint32_t stride_V_b = stride_V*sizeof(half2);
    const int pad = indices ? max(indices[0], 0) : 0; // the row of a padding entry, see ggml_cuda_fa_row

    extern __shared__ half2 tile_Q[];
    half2 * tile_KV   = tile_Q + ncols * stride_tile_Q;
    half  * tile_mask = (half *) (tile_KV + (DV/2) * QWEN35_PF_STRIDE_VT);

    T_C_VKQ VKQ_C[DV/(2*T_C_VKQ::J)];

    float KQ_rowsum[cols_per_thread] = {0.0f};
    float KQ_max[cols_per_thread];
#pragma unroll
    for (int col = 0; col < cols_per_thread; ++col) {
        KQ_max[col] = -FLT_MAX/2.0f;
    }

    // pfx KEEP: thread ids of the Q stores. The other kernels read threadIdx where they use it.
    uint32_t qx = 0;
    uint32_t qy = 0;
    if constexpr (x_keep) {
        qx = qwen35_pf_opaque(threadIdx.x) & (warp_size - 1);
        qy = qwen35_pf_opaque(threadIdx.y) & (nwarps - 1);
    }
    const auto q_tx = [&]() -> uint32_t {
        if constexpr (x_keep) {
            return qx;
        } else {
            return threadIdx.x;
        }
    };
    const auto q_ty = [&]() -> uint32_t {
        if constexpr (x_keep) {
            return qy;
        } else {
            return threadIdx.y;
        }
    };

    // Load Q data into tile_Q, it stays there for all K/V rows.
    const half2 scale_h2 = make_half2(scale, scale);
#pragma unroll
    for (int jc0 = 0; jc0 < ncols; jc0 += nwarps) {
        const int jc = jc0 + q_ty();

        const int j = jc / ncols2;
        const int c = jc % ncols2;

        if (jt*ncols1 + j < int(ne01.z) && zt_gqa*ncols2 + c < gqa_ratio) {
#pragma unroll
            for (int k0 = 0; k0 < DKQ/2; k0 += warp_size) {
                const int k = k0 + q_tx();

                const float2 tmp = Q_f2[(jt*ncols1 + j)*stride_Q1 + c*stride_Q2 + k];
                tile_Q[jc*stride_tile_Q + k] = scale_h2 * make_half2(tmp.x, tmp.y);
            }
        } else {
#pragma unroll
            for (int k0 = 0; k0 < DKQ/2; k0 += warp_size) {
                const int k = k0 + q_tx();

                tile_Q[jc*stride_tile_Q + k] = make_half2(0.0f, 0.0f);
            }
        }
    }

    const int j0 = (threadIdx.y / np)*cols_per_warp; // First Q column of the warp.
    const int r0 = (threadIdx.y % np)*T_A_KQ::I;     // First row of the warp in a half tile.

    int kb0 = kb0_start;

    // Rows and mask values on their way from global to shared memory, and the row numbers of the two half tiles.
    __align__(16) half2 R[4][4];
    [[maybe_unused]] qwen35_pf_q8 Rq; // pfx Q8: the rows on their way, R only gets their halves before the stores
    uint32_t M[ncols1/nwarps];
    int32_t idx[2][4];
    qwen35_pf_load_index<valu>(idx[0], kb0*nbatch_fa,         indices);
    qwen35_pf_load_index<valu>(idx[1], kb0*nbatch_fa + nrows, indices);
    if constexpr (x_q8) {
        qwen35_pf_q8_load_ks<none>(Rq, (const char *) K_h2, stride_K_b, idx, 0, pad);
    } else if constexpr (x_addr) {
        qwen35_pf_load_rows_ks_off<none>(R, (const char *) K_h2, stride_K_b, idx, 0, pad);
    } else {
        qwen35_pf_load_rows<none>(R, K_h2, stride_K, idx[0], pad);
    }
    qwen35_pf_load_mask<ncols1, nwarps>(M, mask_h, stride_mask, kb0*nbatch_fa, jt*ncols1, ne01);

    __syncthreads();

    // pfx KEEP: tile_Q is complete and does not change in the K/V loop, these fragments are read once
    [[maybe_unused]] qwen35_pf_frags<T_B_KQ, 2*nkeep> Q_R;
    if constexpr (nkeep > 0) {
#pragma unroll
        for (int s = 0; s < 2; ++s) {
#pragma unroll
            for (int i = 0; i < nkeep; ++i) {
                load_ldmatrix(Q_R.at(s*nkeep + i), tile_Q + j0*stride_tile_Q + s*(DKQ/4) + i*T_A_KQ::J, stride_tile_Q);
            }
        }
    }

    // The first iteration runs unconditionally, like the last one of flash_attn_ext_f16_process_tile.
    do {
        const int  k_VKQ_0  = kb0 * nbatch_fa;
        const bool has_next = kb0 + 1 < kb0_stop;
        T_C_KQ KQ_C[nbatch_fa/(np*T_C_KQ::J)];

        if constexpr (x_mask) {
            qwen35_pf_store_mask_eo<ncols1, nwarps, nbatch_fa>(tile_mask, M);
        } else {
            qwen35_pf_store_mask<ncols1, nwarps, nbatch_fa>(tile_mask, M);
        }

        // Calculate tile of KQ:
        if constexpr (valu) {
            // Stage s holds the k steps 8*s .. 8*s + 7 of both row slices: one Q fragment for two products, each KQ_C[h] gets its k steps in order.
#pragma unroll
            for (int s = 0; s < 2; ++s) {
                // pfx QPRE: tile_Q does not change in the loop, so its first fragment of the stage that is not kept can be read before the barrier
                [[maybe_unused]] T_B_KQ Q_B0;
                if constexpr (x_qpre) {
                    load_ldmatrix(Q_B0, tile_Q + j0*stride_tile_Q + s*(DKQ/4) + nkeep*T_A_KQ::J, stride_tile_Q);
                }
                if constexpr (x_q8) {
                    qwen35_pf_q8_to_h2(R, Rq);
                }
                qwen35_pf_store_rows_ks(tile_KV, R);
                qwen35_pf_sync<valu>();

                if (s == 0) {
                    if constexpr (x_q8) {
                        qwen35_pf_q8_load_ks<none>(Rq, (const char *) K_h2, stride_K_b, idx, 1, pad);
                    } else {
                        qwen35_pf_load_rows_ks_off<none>(R, (const char *) K_h2, stride_K_b, idx, 1, pad);
                    }
                    // otherwise the compiler moves these loads behind the QK products
                    __builtin_amdgcn_sched_barrier(0);
                } else {
                    if constexpr (x_q8) {
                        qwen35_pf_q8_load_rows<none>(Rq, (const char *) V_h2, stride_V_b, idx[0], pad);
                    } else {
                        qwen35_pf_load_rows_off<none, x_keep>(R, (const char *) V_h2, stride_V_b, idx[0], pad);
                    }
                    qwen35_pf_put_neg<nbatch_fa>(tile_mask, 0, idx[0]);
                    if (has_next) {
                        qwen35_pf_load_index<valu>(idx[0], k_VKQ_0 + nbatch_fa, indices);
                    }
                }

#pragma unroll
                for (int k_KQ_0 = 0; k_KQ_0 < DKQ/4; k_KQ_0 += T_A_KQ::J) {
                    const int ks = k_KQ_0/T_A_KQ::J;
                    T_B_KQ Q_B;
                    if (ks < nkeep) {
                        Q_B = Q_R.at(s*nkeep + ks);
                    } else if (x_qpre && ks == nkeep) {
                        Q_B = Q_B0;
                    } else {
                        load_ldmatrix(Q_B, tile_Q + j0*stride_tile_Q + s*(DKQ/4) + k_KQ_0, stride_tile_Q);
                    }
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        T_A_KQ K_A;
                        load_ldmatrix(K_A, tile_KV + (h*nrows + r0)*QWEN35_PF_STRIDE_KS + k_KQ_0, QWEN35_PF_STRIDE_KS);
                        mma(KQ_C[h], K_A, Q_B);
                    }
                }

                if (s == 0) {
                    qwen35_pf_sync<valu>();
                }
            }
        } else {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                qwen35_pf_store_rows(tile_KV, R);
                __syncthreads();

                if (h == 0) {
                    qwen35_pf_load_rows<none>(R, K_h2, stride_K, idx[1], pad);
                } else {
                    qwen35_pf_load_rows<none>(R, V_h2, stride_V, idx[0], pad);
                    qwen35_pf_put_neg<nbatch_fa>(tile_mask, 0, idx[0]);
                    if (has_next) {
                        qwen35_pf_load_index<false>(idx[0], k_VKQ_0 + nbatch_fa, indices);
                    }
                }

#pragma unroll
                for (int k_KQ_0 = 0; k_KQ_0 < DKQ/2; k_KQ_0 += T_A_KQ::J) {
                    T_B_KQ Q_B;
                    load_ldmatrix(Q_B, tile_Q + j0*stride_tile_Q + k_KQ_0, stride_tile_Q);
                    T_A_KQ K_A;
                    load_ldmatrix(K_A, tile_KV + r0*stride_tile_K + k_KQ_0, stride_tile_K);
                    mma(KQ_C[h], K_A, Q_B);
                }

                if (h == 0) {
                    __syncthreads();
                }
            }
        }

        float KQ_max_new[cols_per_thread];
#pragma unroll
        for (int col = 0; col < cols_per_thread; ++col) {
            KQ_max_new[col] = KQ_max[col];
        }
        float KQ_rowsum_add[cols_per_thread] = {0.0f};

        if constexpr (x_mask) {
            // the keys i0 + 2*l + lane/16 of KQ_C[i00/(np*T_C_KQ::J)] are at (lane/16)*32 + i0/2 + l, the query of the lane is the same for all l
            const int j = ((threadIdx.y / np)*cols_per_warp + T_C_KQ::get_i(0)) / ncols2;
#pragma unroll
            for (int i00 = 0; i00 < nbatch_fa; i00 += np*T_C_KQ::J) {
                const int i0 = i00 + (threadIdx.y % np)*T_C_KQ::J;
                __align__(16) half mv[T_C_KQ::ne];
                ggml_cuda_memcpy_1<sizeof(mv)>(mv, tile_mask + j*(nbatch_fa + 8) + (threadIdx.x / 16)*(nbatch_fa/2) + i0/2);
#pragma unroll
                for (int l = 0; l < T_C_KQ::ne; ++l) {
                    KQ_C[i00/(np*T_C_KQ::J)].x[l] += __half2float(mv[l]);
                }
            }
        } else {
#pragma unroll
        for (int i00 = 0; i00 < nbatch_fa; i00 += np*T_C_KQ::J) {
            const int i0 = i00 + (threadIdx.y % np)*T_C_KQ::J;

#pragma unroll
            for (int l = 0; l < T_C_KQ::ne; ++l) {
                const int i = i0 + T_C_KQ::get_j(l);
                const int j = ((threadIdx.y / np)*cols_per_warp + T_C_KQ::get_i(l)) / ncols2;

                KQ_C[i00/(np*T_C_KQ::J)].x[l] += __half2float(tile_mask[j*(nbatch_fa + 8) + i]);
            }
        }
        }

        // Calculate softmax for each KQ column using the current max. value.
        // The divisor is stored in KQ_rowsum and will be applied at the end. qwen35_pfslice_f16 (qwen35-pfslice.cuh) has a copy of the statements from the mask to the B tiles of the PV products, with EXP, MASK and CVT: a change here must be made there too.
#pragma unroll
        for (int k0 = 0; k0 < nbatch_fa; k0 += np*T_C_KQ::J) {
#pragma unroll
            for (int l = 0; l < T_C_KQ::ne; ++l) {
                constexpr int KQ_idx = 0;
                KQ_max_new[KQ_idx] = fmaxf(KQ_max_new[KQ_idx], KQ_C[(k0/(np*T_C_KQ::J))].x[l] + FATTN_KQ_MAX_OFFSET);
            }
        }

#pragma unroll
        for (int col = 0; col < cols_per_thread; ++col) {
            // Values per KQ column are spread across 2 threads:
            constexpr int offset_first = 16;
            constexpr int offset_last  = 16;
#pragma unroll
            for (int offset = offset_first; offset >= offset_last; offset >>= 1) {
                if constexpr (x_cvt) {
                    KQ_max_new[col] = fmaxf(KQ_max_new[col], qwen35_pf_swap16(KQ_max_new[col]));
                } else {
                    KQ_max_new[col] = fmaxf(KQ_max_new[col], __shfl_xor(KQ_max_new[col], offset, warp_size));
                }
            }
        }

#pragma unroll
        for (int k0 = 0; k0 < nbatch_fa; k0 += np*T_C_KQ::J) {
#pragma unroll
            for (int l = 0; l < T_C_KQ::ne; ++l) {
                constexpr int KQ_idx = 0;
                if constexpr (x_exp) {
                    KQ_C[(k0/(np*T_C_KQ::J))].x[l] = qwen35_pf_expf_nonpos(KQ_C[(k0/(np*T_C_KQ::J))].x[l] - KQ_max_new[KQ_idx]);
                } else {
                    KQ_C[(k0/(np*T_C_KQ::J))].x[l] = expf(KQ_C[(k0/(np*T_C_KQ::J))].x[l] - KQ_max_new[KQ_idx]);
                }
                KQ_rowsum_add[KQ_idx] += KQ_C[(k0/(np*T_C_KQ::J))].x[l];
            }
        }

        {
            float KQ_max_scale[cols_per_thread];
#pragma unroll
            for (int col = 0; col < cols_per_thread; ++col) {
                const float KQ_max_diff = KQ_max[col] - KQ_max_new[col];
                KQ_max_scale[col] = x_exp ? qwen35_pf_expf_nonpos(KQ_max_diff) : expf(KQ_max_diff);
                KQ_max[col] = KQ_max_new[col];

                *((uint32_t *) &KQ_max_scale[col]) *= KQ_max_diff >= SOFTMAX_FTZ_THRESHOLD;

                // Scale previous KQ_rowsum to account for a potential increase in KQ_max:
                KQ_rowsum[col] = KQ_max_scale[col]*KQ_rowsum[col] + KQ_rowsum_add[col];
            }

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
        T_B_VKQ B[nbatch_fa/(np*2*T_B_VKQ::J)];
#pragma unroll
        for (int k = 0; k < nbatch_fa/(np*2*T_B_VKQ::J); ++k) {
            if constexpr (x_cvt) {
                B[k] = qwen35_pf_get_half2<T_B_VKQ>(KQ_C[k]);
            } else {
                B[k] = get_half2(KQ_C[k]);
            }
        }

        qwen35_pf_sync<valu>();

        // Calculate VKQ tile:
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            if constexpr (x_q8) {
                qwen35_pf_q8_to_h2(R, Rq);
            }
            qwen35_pf_zero_rows(R, qwen35_pf_get_neg<nbatch_fa>(tile_mask, h));
            qwen35_pf_store_rows_t(tile_KV, R);
            qwen35_pf_sync<valu>();

            if (h == 0) {
                if constexpr (x_q8) {
                    qwen35_pf_q8_load_rows<none>(Rq, (const char *) V_h2, stride_V_b, idx[1], pad);
                } else if constexpr (x_addr) {
                    qwen35_pf_load_rows_off<none, x_keep>(R, (const char *) V_h2, stride_V_b, idx[1], pad);
                } else {
                    qwen35_pf_load_rows<none>(R, V_h2, stride_V, idx[1], pad);
                }
                qwen35_pf_put_neg<nbatch_fa>(tile_mask, 1, idx[1]);
                if (has_next) {
                    qwen35_pf_load_index<valu>(idx[1], k_VKQ_0 + nbatch_fa + nrows, indices);
                }
            } else if (has_next) {
                if constexpr (x_q8) {
                    qwen35_pf_q8_load_ks<none>(Rq, (const char *) K_h2, stride_K_b, idx, 0, pad);
                } else if constexpr (x_addr) {
                    qwen35_pf_load_rows_ks_off<none>(R, (const char *) K_h2, stride_K_b, idx, 0, pad);
                } else {
                    qwen35_pf_load_rows<none>(R, K_h2, stride_K, idx[0], pad);
                }
                qwen35_pf_load_mask<ncols1, nwarps>(M, mask_h, stride_mask, k_VKQ_0 + nbatch_fa, jt*ncols1, ne01);
            }

#pragma unroll
            for (int i_VKQ_0 = 0; i_VKQ_0 < DV; i_VKQ_0 += T_A_VKQ::I) {
                // The elements i_VKQ_0 + 2*(lane % 16) and the one after it, 16 rows each.
                const half2 * src = tile_KV + qwen35_pf_pair_pos(i_VKQ_0/2 + threadIdx.x % 16)*QWEN35_PF_STRIDE_VT + r0/2;
                T_A_VKQ A;
                ggml_cuda_memcpy_1<16>(A.x +  0, src);
                ggml_cuda_memcpy_1<16>(A.x +  4, src + 4);
                ggml_cuda_memcpy_1<16>(A.x +  8, src + nrows/2);
                ggml_cuda_memcpy_1<16>(A.x + 12, src + nrows/2 + 4);
                mma(VKQ_C[i_VKQ_0/T_A_VKQ::I], A, B[h]);
            }

            qwen35_pf_sync<valu>();
        }
    } while (++kb0 < kb0_stop);

    // pfx KEEP: thread ids and lane numbers of the combine, T_C_VKQ::get_i and get_j of RDNA3 written out (tests/q35moe-hip-pfkeep.cpp fails if they change in mma.cuh)
    uint32_t ex = threadIdx.x;
    uint32_t ey = threadIdx.y;
    if constexpr (x_keep) {
        ex = qwen35_pf_opaque(ex) & (warp_size - 1);
        ey = qwen35_pf_opaque(ey) & (nwarps - 1);
    }
    const auto vkq_i = [&](const int l) -> int {
        if constexpr (x_keep) {
            return ex % 16;
        } else {
            return T_C_VKQ::get_i(l);
        }
    };
    const auto vkq_j = [&](const int l) -> int {
        if constexpr (x_keep) {
            return l*2 + ex / 16;
        } else {
            return T_C_VKQ::get_j(l);
        }
    };

    // Finally, sum up partial KQ rowsums.
    {
        // The partial sums are spread across 2 threads.
        constexpr int offset_first = 16;
        constexpr int offset_last  = 16;
#pragma unroll
        for (int col = 0; col < cols_per_thread; ++col) {
#pragma unroll
            for (int offset = offset_first; offset >= offset_last; offset >>= 1) {
                KQ_rowsum[col] += __shfl_xor(KQ_rowsum[col], offset, warp_size);
            }
        }
    }

    // Combine VKQ accumulator values of the parallel warps.
    // It's also faster to do small writes to shared memory, then large write to VRAM than to do small writes to VRAM.

    constexpr int tile_stride = nbatch_combine + 4;
    static_assert((DV/2) % nbatch_combine == 0, "bad nbatch_combine");

    {
        // jc_cwm = jc combine write meta
        // KQ_cmr = KQ combine max rowsum
        // Use the 16 bytes of padding in each Q column to store the meta data: KQ max, KQ rowsum, KQ max scale.
        const int jc_cwm = ey*cols_per_warp + vkq_i(0);
        const float2 KQ_cmr = make_float2(KQ_max[0], KQ_rowsum[0]);
        const bool thread_should_write = ex / 16 < cols_per_thread;

        if (thread_should_write) {
            ((float2 *) tile_Q)[jc_cwm*(tile_stride/2) + nbatch_combine/2] = KQ_cmr;
        }

        __syncthreads();
    }

    {
        constexpr int nmeta = np*cols_per_warp/warp_size;
        static_assert(nmeta == 1, "bad nmeta");

        float KQ_cmn;
        float KQ_cms[nmeta];
        float KQ_crs;

        const int jc_meta = ey*cols_per_warp + ex;
        float2 * const meta_ptr = ((float2 *) tile_Q) + jc_meta*(tile_stride/2) + nbatch_combine/2;

        if (ey % np == 0) {
            // Combine the meta data for parallel warps via shared memory.
            float2 meta[nmeta];
#pragma unroll
            for (int imeta = 0; imeta < nmeta; ++imeta) {
                meta[imeta] = meta_ptr[imeta * warp_size * tile_stride/2];
            }

            KQ_cmn = meta[0].x; // KQ combine max new, max between all parallel warps.
#pragma unroll
            for (int offset = np*cols_per_warp/2; offset >= cols_per_warp; offset >>= 1) {
                KQ_cmn = fmaxf(KQ_cmn, __shfl_xor(KQ_cmn, offset, warp_size));
            }

#pragma unroll
            for (int imeta = 0; imeta < nmeta; ++imeta) {
                KQ_cms[imeta] = expf(meta[imeta].x - KQ_cmn);
            }

            KQ_crs = KQ_cms[0]*meta[0].y; // KQ combine rowsum, scaled sum of all parallel warps.
#pragma unroll
            for (int offset = np*cols_per_warp/2; offset >= cols_per_warp; offset >>= 1) {
                KQ_crs += __shfl_xor(KQ_crs, offset, warp_size);
            }
        }

        __syncthreads();

        if (ey % np == 0) {
            // Write back combined meta data:
#pragma unroll
            for (int imeta = 0; imeta < nmeta; ++imeta) {
                // Combined KQ max scale + rowsum.
                meta_ptr[imeta * warp_size * tile_stride/2] = make_float2(KQ_cms[imeta], KQ_crs);
            }

            // Combined KQ max + rowsum.
            if (needs_fixup && ex < cols_per_warp) {
                float2 * dstk_fixup_meta = dstk_fixup + blockIdx.x*ncols;
                dstk_fixup_meta[(ey/np)*cols_per_warp + ex] = make_float2(KQ_cmn, KQ_crs);
            }
            if (is_fixup && ex < cols_per_warp) {
                float2 * dstk_fixup_meta = dstk_fixup + (gridDim.x + blockIdx.x)*ncols;
                dstk_fixup_meta[(ey/np)*cols_per_warp + ex] = make_float2(KQ_cmn, KQ_crs);
            }
        }
    }

#pragma unroll
    for (int k00 = 0; k00 < DV/2; k00 += nbatch_combine) {
        const int j0 = ey*cols_per_warp;
#pragma unroll
        for (int k1 = 0; k1 < nbatch_combine; k1 += T_C_VKQ::J) {
#pragma unroll
            for (int l = 0; l < T_C_VKQ::ne; ++l) {
                const int j = j0 + vkq_i(l);
                const int k = k1 + vkq_j(l);

                tile_Q[j*tile_stride + k] = VKQ_C[(k00 + k1)/T_C_VKQ::J].x[l];
            }
        }

        __syncthreads();

        if (ey % np == 0) {
            // The first 2*2*gridDim.x*ncols floats in dstk_fixup are for storing max. values and row sums.
            // The values after that are for the partial results of the individual blocks.
            float2 * dstk_fixup_data = dstk_fixup + gridDim.x*(2*ncols) + blockIdx.x*(ncols*(DV/2));

#pragma unroll
            for (int jc0_dst = 0; jc0_dst < ncols; jc0_dst += nwarps/np) {
                const int jc_dst = jc0_dst + ey/np;

                const int jc_tile_K = (jc_dst/cols_per_warp)*(np*cols_per_warp) + jc_dst % cols_per_warp;

                const int j_dst = jc_dst / ncols2;
                const int c_dst = jc_dst % ncols2;

                if (!is_fixup && (jt*ncols1 + j_dst >= int(ne01.z) || zt_gqa*ncols2 + c_dst >= gqa_ratio)) {
                    continue;
                }

                const float * meta_j = (const float *) tile_Q + jc_tile_K*tile_stride + nbatch_combine;
#pragma unroll
                for (int k0 = 0; k0 < nbatch_combine; k0 += warp_size) {
                    const int k = k0 + ex;

                    float2 dstk_val = make_float2(0.0f, 0.0f);
#pragma unroll
                    for (int ip = 0; ip < np; ++ip) {
                        const float KQ_crs = meta_j[ip*cols_per_warp * tile_stride + 0];
                        const float2 dstk_val_add = __half22float2(tile_Q[(jc_tile_K + ip*cols_per_warp) * tile_stride + k]);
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
                        dstk[((jt*ncols1 + j_dst)*ne02 + c_dst)*(DV/2) + k00 + k] = dstk_val;
                    }
                }
            }
        }
        __syncthreads();
    }
#else
    GGML_UNUSED_VARS(Q_f2, K_h2, V_h2, mask_h, indices, dstk, dstk_fixup, scale, ne01, ne02, gqa_ratio,
        stride_Q1, stride_Q2, stride_K, stride_V, stride_mask, jt, zt_gqa, kb0_start, kb0_stop);
    NO_DEVICE_CODE;
#endif // defined(FLASH_ATTN_AVAILABLE) && defined(AMD_WMMA_256B_AVAILABLE)
}

// pfx ADDR on the host: the rows and the byte strides of K or V are below 2^24 and the offsets of the rows of a head below 2^31, as they are and as F16 copies.
static bool qwen35_pf_offsets_fit(const ggml_tensor * t) {
    const int64_t bs  = ggml_blck_size(t->type);
    const int64_t ts  = ggml_type_size(t->type);
    const int64_t nb1 = std::max({int64_t(t->nb[1]), int64_t(t->nb[1])*bs*int64_t(sizeof(half))/ts, t->ne[0]*int64_t(sizeof(half))});
    return t->ne[1] < (int64_t(1) << 24) && nb1 < (int64_t(1) << 24) && t->ne[1]*nb1 + 1024 <= INT32_MAX;
}

// Same work split over the blocks as flash_attn_ext_f16<256, 256, ncols1, ncols2, false, false, false>. The caller makes sure that there is a mask, no sinks and no logit softcap.
// With pfx (the pfvalu kernel) the caller makes sure that KV_rows is set, 16-byte aligned, that ne11 is a multiple of 4 and that qwen35_pf_offsets_fit holds
// for K and V. With pfx Q8 K and V are Q8_0, their strides are multiples of 4 bytes.
template<int DKQ, int DV, int ncols1, int ncols2, int pfx = 0>
__launch_bounds__(ggml_cuda_fattn_mma_get_nthreads(DKQ, DV, ncols1*ncols2), ggml_cuda_fattn_mma_get_occupancy(DKQ, DV, ncols1*ncols2))
static __global__ void qwen35_pfattn_f16(
        const float2 * Q_in,
        const char   * K_ptr,
        const char   * V_ptr,
        const half   * mask_in,
        const float  * sinks_in,
        const int    * KV_max_ptr,
        const int  * KV_rows_ptr,
        float      * dst_ptr,
        float2     * dst_meta_ptr,
        const float scale,
        const float max_bias,
        const float m0,
        const float m1,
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
    // launch_fattn passes the strides in elements (Q float2, K/V half2, mask half), the kernel works with bytes
    const char * Q_ptr     = (const char *) Q_in;
    const char * mask_ptr  = (const char *) mask_in;
    const char * sinks_ptr = (const char *) sinks_in;
    const int32_t nb01 = s01*int32_t(sizeof(float2)), nb02 = s02*int32_t(sizeof(float2)), nb03 = s03*int32_t(sizeof(float2));
    const int32_t nb11 = s11*int32_t(sizeof(half2)),  nb12 = s12*int32_t(sizeof(half2));  const int64_t nb13 = s13*int64_t(sizeof(half2));
    const int32_t nb21 = s21*int32_t(sizeof(half2)),  nb22 = s22*int32_t(sizeof(half2));  const int64_t nb23 = s23*int64_t(sizeof(half2));
    const int32_t nb31 = s31*int32_t(sizeof(half));   const int64_t nb32 = s32*int64_t(sizeof(half)), nb33 = s33*int64_t(sizeof(half));
#if defined(FLASH_ATTN_AVAILABLE) && defined(AMD_WMMA_256B_AVAILABLE)
    const char * GGML_CUDA_RESTRICT Q        = Q_ptr;
    const char * GGML_CUDA_RESTRICT K        = K_ptr;
    const char * GGML_CUDA_RESTRICT V        = V_ptr;
    const char * GGML_CUDA_RESTRICT mask     = mask_ptr;
    const int  * GGML_CUDA_RESTRICT KV_max   = KV_max_ptr;
    float      * GGML_CUDA_RESTRICT dst      = dst_ptr;
    float2     * GGML_CUDA_RESTRICT dst_meta = dst_meta_ptr;
    GGML_UNUSED_VARS(sinks_ptr, max_bias, m0, m1, n_head_log2, logit_softcap, ne00, ne10, ne13, ne31);

    static_assert(DKQ == 256 && DV == 256 && ((ncols1 == 16 && ncols2 == 4) || (ncols1 == 8 && ncols2 == 8)), "the kernel is written for these shapes");
    constexpr int nbatch_fa = ggml_cuda_fattn_mma_get_nbatch_fa(DKQ, DV, ncols1*ncols2);

    const int gqa_ratio = ne02 / ne12; // With grouped query attention there are > 1 Q matrices per K, V matrix.

    const int stride_Q1   = nb01 / sizeof(float2);
    const int stride_Q2   = nb02 / sizeof(float2);
    const int stride_K    = nb11 / sizeof(half2);
    const int stride_V    = nb21 / sizeof(half2);
    const int stride_mask = nb31 / sizeof(half);

    const int iter_k     = (ne11      + (nbatch_fa - 1)) / nbatch_fa;
    const int iter_j     = (ne01.z    + (ncols1    - 1)) / ncols1;
    const int iter_z_gqa = (gqa_ratio + (ncols2    - 1)) / ncols2;

    // kbc == k block continuous, current index in continuous ijk space.
    int       kbc      = int64_t(blockIdx.x + 0)*(iter_k*iter_j*iter_z_gqa*ne12*ne03) / gridDim.x;
    const int kbc_stop = int64_t(blockIdx.x + 1)*(iter_k*iter_j*iter_z_gqa*ne12*ne03) / gridDim.x;

    // If the seams of 2 blocks fall within an output tile their results need to be combined.
    // For this we need to track both the block that starts the tile (needs_fixup) and the block that finishes the tile (is_fixup).

    // kb0 == k start index when in the output tile.
    int kb0_start = kbc % iter_k;
    int kb0_stop  = min(iter_k, kb0_start + kbc_stop - kbc);

    while (kbc < kbc_stop && kb0_stop == iter_k) {
        // z_KV == K/V head index, zt_gqa = Q head start index per K/V head, jt = token position start index
        const int sequence =  kbc /(iter_k*iter_j*iter_z_gqa*ne12);
        const int z_KV     = (kbc - iter_k*iter_j*iter_z_gqa*ne12 * sequence)/(iter_k*iter_j*iter_z_gqa);
        const int zt_gqa   = (kbc - iter_k*iter_j*iter_z_gqa*ne12 * sequence - iter_k*iter_j*iter_z_gqa * z_KV)/(iter_k*iter_j);
        const int jt       = (kbc - iter_k*iter_j*iter_z_gqa*ne12 * sequence - iter_k*iter_j*iter_z_gqa * z_KV - iter_k*iter_j * zt_gqa) / iter_k;

        const int zt_Q = z_KV*gqa_ratio + zt_gqa*ncols2; // Global Q head start index.

        const float2 * Q_f2   = (const float2 *) (Q + nb03*sequence + nb02*zt_Q);
        const half2  * K_h2   = (const half2  *) (K + nb13*sequence + nb12*z_KV);
        const half   * mask_h = (const half *) (mask + nb33*(sequence % ne33) + nb32*(zt_Q % ne32));
        float2       * dstk   = ((float2 *) dst) + (sequence*ne01.z*ne02 + zt_Q) * (DV/2);

        const half2 * V_h2 = (const half2 *) (V + nb23*sequence + nb22*z_KV);
        const int32_t * indices = KV_rows_ptr ? KV_rows_ptr + int64_t(sequence)*ne11 : nullptr;

        if (KV_max) {
            kb0_stop = min(kb0_stop, KV_max[sequence*iter_j + jt] / nbatch_fa);
        }
        constexpr bool is_fixup = false; // All but (potentially) the last iterations write their data to dst rather than the fixup buffer.
        // a list without a first entry (ggml_cuda_fa_row) takes the copy of the tile function whose loads check the entries
        const auto run = [&](auto none) {
            if (kb0_start == 0) {
                constexpr bool needs_fixup = false; // The block is working on an entire tile.
                qwen35_pfattn_process_tile<ncols1, ncols2, needs_fixup, is_fixup, pfx, decltype(none)::value>
                    (Q_f2, K_h2, V_h2, mask_h, indices, dstk, dst_meta, scale,
                     ne01, ne02, gqa_ratio, stride_Q1, stride_Q2, stride_K, stride_V, stride_mask, jt, zt_gqa, kb0_start, kb0_stop);
            } else {
                constexpr bool needs_fixup = true; // The block is missing the beginning of a tile.
                qwen35_pfattn_process_tile<ncols1, ncols2, needs_fixup, is_fixup, pfx, decltype(none)::value>
                    (Q_f2, K_h2, V_h2, mask_h, indices, dstk, dst_meta, scale,
                     ne01, ne02, gqa_ratio, stride_Q1, stride_Q2, stride_K, stride_V, stride_mask, jt, zt_gqa, kb0_start, kb0_stop);
            }
        };
        if (!indices || indices[0] >= 0) {
            run(std::false_type());
        } else {
            run(std::true_type());
        }

        kbc += iter_k;
        kbc -= kbc % iter_k;

        kb0_start = 0;
        kb0_stop  = min(iter_k, kbc_stop - kbc);
    }

    if (kbc >= kbc_stop) {
        return;
    }

    // z_KV == K/V head index, zt_gqa = Q head start index per K/V head, jt = token position start index.
    const int sequence =  kbc /(iter_k*iter_j*iter_z_gqa*ne12);
    const int z_KV     = (kbc - iter_k*iter_j*iter_z_gqa*ne12 * sequence)/(iter_k*iter_j*iter_z_gqa);
    const int zt_gqa   = (kbc - iter_k*iter_j*iter_z_gqa*ne12 * sequence - iter_k*iter_j*iter_z_gqa * z_KV)/(iter_k*iter_j);
    const int jt       = (kbc - iter_k*iter_j*iter_z_gqa*ne12 * sequence - iter_k*iter_j*iter_z_gqa * z_KV - iter_k*iter_j * zt_gqa) / iter_k;

    const int zt_Q = z_KV*gqa_ratio + zt_gqa*ncols2; // Global Q head start index.

    const float2 * Q_f2   = (const float2 *) (Q + nb03*sequence + nb02*zt_Q);
    const half2  * K_h2   = (const half2  *) (K + nb13*sequence + nb12*z_KV);
    const half   * mask_h = (const half *) (mask + nb33*(sequence % ne33) + nb32*(zt_Q % ne32));
    float2       * dstk   = ((float2 *) dst) + (sequence*ne01.z*ne02 + zt_Q) * (DV/2);

    const half2 * V_h2 = (const half2 *) (V + nb23*sequence + nb22*z_KV);
    const int32_t * indices = KV_rows_ptr ? KV_rows_ptr + int64_t(sequence)*ne11 : nullptr;

    if (KV_max) {
        kb0_stop = min(kb0_stop, KV_max[sequence*iter_j + jt] / nbatch_fa);
    }

    constexpr bool is_fixup = true; // Last index writes its data to fixup buffer to avoid data races with other blocks.
    constexpr bool needs_fixup = false;
    const auto run = [&](auto none) {
        qwen35_pfattn_process_tile<ncols1, ncols2, needs_fixup, is_fixup, pfx, decltype(none)::value>
            (Q_f2, K_h2, V_h2, mask_h, indices, dstk, dst_meta, scale,
             ne01, ne02, gqa_ratio, stride_Q1, stride_Q2, stride_K, stride_V, stride_mask, jt, zt_gqa, kb0_start, kb0_stop);
    };
    if (!indices || indices[0] >= 0) {
        run(std::false_type());
    } else {
        run(std::true_type());
    }
#else
    GGML_UNUSED_VARS(Q_ptr, K_ptr, V_ptr, mask_ptr, sinks_ptr, KV_max_ptr, KV_rows_ptr, dst_ptr, dst_meta_ptr, scale,
        max_bias, m0, m1, n_head_log2, logit_softcap,
        ne00, ne01, ne02, ne03,
              nb01, nb02, nb03,
        ne10, ne11, ne12, ne13,
              nb11, nb12, nb13,
              nb21, nb22, nb23,
              ne31, ne32, ne33,
              nb31, nb32, nb33);
    NO_DEVICE_CODE;
#endif // defined(FLASH_ATTN_AVAILABLE) && defined(AMD_WMMA_256B_AVAILABLE)
}

// A kernel of this file for one call of ggml_cuda_flash_attn_ext_mma_f16_case.
struct qwen35_pf_candidate {
    ggml_kperf     entry;
    int            base;   // the candidate that this kernel is a variant of, -1 for none
    bool           guard;  // the shapes, types and strides that the kernel needs
    bool           q8;     // the kernel reads Q8_0 K/V: launch_fattn makes no F16 copy
    bool           planar; // the kernel may get the F16 copies of Q8_0 K/V with the KV heads apart (qwen35moe.pfplanar)
    bool           pair;   // qwen35_pfslice_f16 (qwen35-pfslice.cuh): it does not take the place of its base in the list; launch_fattn runs it instead of the base when that one has a block per output tile. It gets the K/V that launch_fattn makes for the base: q8 and planar of a pair row are not read
    fattn_kernel_t kernel;
    const char *   hit;    // name in the trace line, nullptr for no line
};

// The work split of launch_fattn depends on the occupancy: a kernel of this file is taken only if it splits like the generic kernel ref.
// nbytes: the shared memory of a block of the kernel. For qwen35_pfslice_f16 the same occupancy means that as many of its blocks run at once as of the others.
// split: per kernel and device, 0 (not checked yet), 1 (same split) or -1 (not used, logged once with the name of the caller).
static bool qwen35_pf_same_split(int & split, const fattn_kernel_t ref, const int nthreads, const size_t nbytes_ref, const fattn_kernel_t kernel, const size_t nbytes,
        const ggml_kperf entry, const char * caller) {
    if (split == 0) {
        int occupancy_ref = 0;
        int occupancy     = 0;
        CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occupancy_ref, ref,    nthreads, nbytes_ref));
        CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occupancy,     kernel, nthreads, nbytes));
        CUDA_CHECK(cudaFuncSetAttribute(reinterpret_cast<const void *>(kernel), cudaFuncAttributeMaxDynamicSharedMemorySize, nbytes));
        split = occupancy_ref == occupancy ? 1 : -1;
        if (split < 0) {
            GGML_LOG_WARN("%s: %s is not used, occupancy %d instead of %d\n", caller, ggml_kperf_name(entry), occupancy, occupancy_ref);
        }
    }
    return split > 0;
}

#endif // defined(GGML_USE_HIP)
