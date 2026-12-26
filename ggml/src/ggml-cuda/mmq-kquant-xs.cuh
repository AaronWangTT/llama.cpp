#pragma once

// Include after mmq.cuh. The kernels are instantiated in mmq-kquant-xs.cu only.

// hip.mmq_kquant_xs: dense K-quant products on gfx1103 with tiles of 64 rows x J columns (J = nw*jw, one warp per jw columns, all 64 rows)
// that take K in stages of 128 values (half a K-quant block). Each output gets the same values in the same order as in mul_mat_q.
// Only the work layout differs:
//   - x is unpacked once per tile into one of two LDS buffers (one barrier per stage); the raw x of the next stage goes to registers
//     before the products of the current stage;
//   - y never goes to LDS: each warp loads the B fragments and scales of its columns from the Q8_1 copy into registers, one stage
//     ahead (a fragment is loaded for the next stage right after its last use);
//   - the row and stage parts of the x addresses are scalar.
// Q4_K/Q5_K: dm*(sc, m) is made in the unpack with the half2 expressions of mul_mat_q, the epilogue is its source expression
// sum += dmA.x*dsB.x*C; sum += dmA.y*dsB.y.
// Q6_K: s = float(sc)*d is made in the unpack (exact: 8 x 11 significant bits), the product is (float(C)*s)*dB, the same value as
// (float(C*sc)*d)*dB of mul_mat_q (float(C*sc) is exact, |C*sc| < 2^23). With e2, C starts at the bits of M = 1.5*2^23 in the WMMA,
// so as_float(C) = M + C (|C| < 2^16), and float(C)*s = fma(as_float(C), s, -M*s): -M*s is exact (at most 21 significant bits) and the
// fma rounds once. This needs a finite d: with an infinite d, e2 gives NaN (inf - inf) where mul_mat_q gives +-inf.

#include <type_traits>
#include "unary.cuh"

#if defined(GGML_USE_HIP)

static constexpr int   mmq_kquant_xs_I       = 64;          // rows per tile
static constexpr int   mmq_kquant_xs_qs      = 36;          // LDS row stride (ints) of the quants of a stage: 32 + 4
static constexpr int   mmq_kquant_xs_magic_i = 0x4B400000;  // bits of 1.5*2^23
static constexpr float mmq_kquant_xs_magic_f = 12582912.0f;

// Columns per tile and column tiles per group (0: no groups). 64 columns up to 64 columns and where 128-column tiles leave more
// columns empty (n % 128 in 1..64), else 128; the row tiles run for pairs of column tiles from 3 tiles of 128.
// Warps per tile: 4. Q5_K at 128 columns: 8 warps of 16 columns (4 warps of 32 spill).
struct mmq_kquant_xs_tiling {
    int J;
    int G;
    int tail; // columns served by a separate 64-column tile, or zero
};

static inline mmq_kquant_xs_tiling mmq_kquant_xs_get_tiling(const int64_t ncols, const bool split) {
    const int rem = ncols % 128;
    if (ncols <= 64 || (rem != 0 && rem <= 64)) {
        // Only split if the full tiles can use the paired column order.
        if (split && ncols / 128 >= 3) {
            return { 128, 2, rem };
        }
        return { 64, 0, 0 };
    }
    return { 128, (ncols + 127)/128 >= 3 ? 2 : 0, 0 };
}

// mmq-kquant-xs.cu: nrows % 64 == 0, ncols >= 64, y is the Q8_1 copy of mul_mat_q for the type
void ggml_cuda_mmq_kquant_xs(ggml_type type, const char * x, const int * y, void * dst, int64_t nrows, int64_t stride_row_x,
        int64_t ncols, int64_t stride_col_dst, int64_t nkb, mmq_kquant_xs_tiling t, cudaStream_t stream, const float * gate = nullptr, bool d4 = false,
        const char * packed = nullptr);

const char * ggml_cuda_xs_packed_find(int device, const ggml_tensor * w);

template <ggml_type type> struct mmq_kquant_xs_traits;
template <> struct mmq_kquant_xs_traits<GGML_TYPE_Q4_K> {
    static constexpr int nsb = 4; // scales per row and stage
    typedef block_q4_K block;
};
template <> struct mmq_kquant_xs_traits<GGML_TYPE_Q5_K> {
    static constexpr int nsb = 4;
    typedef block_q5_K block;
};
template <> struct mmq_kquant_xs_traits<GGML_TYPE_Q6_K> {
    static constexpr int nsb = 8; // scales per row and stage
    typedef block_q6_K block;
};

// LDS ints of one stage: the quants (64 rows x 36), then the scales in the lane order of the C tile: [sb][row tile 4][row % 2][8]
// (row = 16*row tile + 2*l + row % 2 for l = 0..7). Q4_K/Q5_K: dm*(sc, m) as half2; Q6_K: s as float; with e2 also -M*s in the same layout.
template <ggml_type type, bool e2>
static constexpr int mmq_kquant_xs_stage_ints() {
    return mmq_kquant_xs_I*mmq_kquant_xs_qs + (e2 ? 2 : 1)*mmq_kquant_xs_traits<type>::nsb*mmq_kquant_xs_I + 4;
}

static __device__ __forceinline__ int mmq_kquant_xs_sc_index(const int sb, const int row) {
    return ((sb*4 + row/16)*2 + row%2)*8 + (row%16)/2;
}

// raw x of one stage in registers
template <ggml_type type, int nt> struct mmq_kquant_xs_raw;
template <int nt> struct mmq_kquant_xs_raw<GGML_TYPE_Q4_K, nt> {
    static constexpr int nq = mmq_kquant_xs_I*4/nt; // units (row, c): 16 quant bytes, c = 0..3
    int4 q[nq];
    int4 h; // dm and scales of row t % 64
};
template <int nt> struct mmq_kquant_xs_raw<GGML_TYPE_Q5_K, nt> {
    static constexpr int nq = mmq_kquant_xs_I*4/nt;
    int4 q[nq];
    int4 qh[nq]; // the 16 qh bytes of the same value positions
    int4 h;
};
template <int nt> struct mmq_kquant_xs_raw<GGML_TYPE_Q6_K, nt> {
    static constexpr int nq = mmq_kquant_xs_I*16/nt; // units (row, txi): one ql int and one qh int
    int  ql[nq];
    int  qh[nq];
    int  sc[2];
    half d;
};

// stage s = half s % 2 of block s/2; a scalar base per p plus one 32-bit lane offset
template <ggml_type type, int nt>
static __device__ __forceinline__ void mmq_kquant_xs_load_x(mmq_kquant_xs_raw<type, nt> & r, const char * __restrict__ x, const int row0,
        const int stride_row_bytes, const int s) {
    typedef typename mmq_kquant_xs_traits<type>::block block;
    const int t  = threadIdx.y*32 + threadIdx.x;
    const int hh = s % 2;
    const char * xb = x + (size_t) row0*stride_row_bytes + (size_t) (s/2)*sizeof(block);
    if constexpr (type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K) {
        const uint32_t oq = (uint32_t) ((t/4)*stride_row_bytes) + offsetof(block, qs) + 16*(t%4);
#pragma unroll
        for (int p = 0; p < r.nq; ++p) {
            const char * xp = xb + (size_t) (p*(nt/4))*stride_row_bytes;
            r.q[p] = *(const int4 *) (xp + 64*hh + oq);
        }
        if constexpr (type == GGML_TYPE_Q5_K) {
            const uint32_t ohq = (uint32_t) ((t/4)*stride_row_bytes) + offsetof(block_q5_K, qh) + 16*(t%2);
#pragma unroll
            for (int p = 0; p < r.nq; ++p) {
                const char * xp = xb + (size_t) (p*(nt/4))*stride_row_bytes;
                r.qh[p] = *(const int4 *) (xp + ohq);
            }
        }
        r.h = *(const int4 *) (xb + (uint32_t) ((t % mmq_kquant_xs_I)*stride_row_bytes));
    } else {
        static_assert(type == GGML_TYPE_Q6_K, "type");
        const uint32_t ol = (uint32_t) ((t/16)*stride_row_bytes) + offsetof(block_q6_K, ql) + 4*(t%16);
        const uint32_t oh = (uint32_t) ((t/16)*stride_row_bytes) + offsetof(block_q6_K, qh) + 4*(t%8);
#pragma unroll
        for (int p = 0; p < r.nq; ++p) {
            const char * xp = xb + (size_t) (p*(nt/16))*stride_row_bytes;
            r.ql[p] = get_int_b2(xp + 64*hh + ol, 0);
            r.qh[p] = get_int_b2(xp + 32*hh + oh, 0);
        }
        const uint32_t os = (uint32_t) ((t % mmq_kquant_xs_I)*stride_row_bytes);
        r.sc[0] = get_int_b2(xb + os + offsetof(block_q6_K, scales) + 8*hh + 0, 0);
        r.sc[1] = get_int_b2(xb + os + offsetof(block_q6_K, scales) + 8*hh + 4, 0);
        r.d     = *(const half *) (xb + os + offsetof(block_q6_K, d));
    }
}

// the expressions of ggml_cuda_mmq_load_tiles_q4_K / q5_K / q6_K for stage s
template <ggml_type type, int nt, bool e2>
static __device__ __forceinline__ void mmq_kquant_xs_store_x(const mmq_kquant_xs_raw<type, nt> & r, int * __restrict__ buf, const int s) {
    const int t = threadIdx.y*32 + threadIdx.x;
    if constexpr (type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K) {
        const int hh = s % 2;
#pragma unroll
        for (int p = 0; p < r.nq; ++p) {
            const int u = p*nt + t, row = u/4, c = u%4;
            const int4 v = r.q[p];
            int4 lo = make_int4((v.x >> 0) & 0x0F0F0F0F, (v.y >> 0) & 0x0F0F0F0F, (v.z >> 0) & 0x0F0F0F0F, (v.w >> 0) & 0x0F0F0F0F);
            int4 hi = make_int4((v.x >> 4) & 0x0F0F0F0F, (v.y >> 4) & 0x0F0F0F0F, (v.z >> 4) & 0x0F0F0F0F, (v.w >> 4) & 0x0F0F0F0F);
            if constexpr (type == GGML_TYPE_Q5_K) {
                // group g = 2*hh + c/2 of the block takes qh bit 2*g (low nibbles) and 2*g + 1 (high nibbles)
                const int4 q  = r.qh[p];
                const int  sh = 2*(2*hh + c/2);
                lo.x |= ((q.x >> (sh + 0)) << 4) & 0x10101010;
                lo.y |= ((q.y >> (sh + 0)) << 4) & 0x10101010;
                lo.z |= ((q.z >> (sh + 0)) << 4) & 0x10101010;
                lo.w |= ((q.w >> (sh + 0)) << 4) & 0x10101010;
                hi.x |= ((q.x >> (sh + 1)) << 4) & 0x10101010;
                hi.y |= ((q.y >> (sh + 1)) << 4) & 0x10101010;
                hi.z |= ((q.z >> (sh + 1)) << 4) & 0x10101010;
                hi.w |= ((q.w >> (sh + 1)) << 4) & 0x10101010;
            }
            // sub-blocks 2*(c/2) (low nibbles) and 2*(c/2) + 1 (high nibbles) of the stage
            *(int4 *) (buf + row*mmq_kquant_xs_qs + 16*(c/2) + 4*(c%2) + 0) = lo;
            *(int4 *) (buf + row*mmq_kquant_xs_qs + 16*(c/2) + 4*(c%2) + 8) = hi;
        }
        constexpr int L = 4*mmq_kquant_xs_I/nt;
        const int row = t % mmq_kquant_xs_I, l0 = (t / mmq_kquant_xs_I)*L;
        const int scales[3] = { r.h.y, r.h.z, r.h.w };
        const int sc32 = unpack_scales_q45_K(scales, hh + 0) >> (8*l0);
        const int  m32 = unpack_scales_q45_K(scales, hh + 2) >> (8*l0);
        const uint8_t * sc8 = (const uint8_t *) &sc32;
        const uint8_t *  m8 = (const uint8_t *)  &m32;
        half2 dm0;
        memcpy(&dm0, &r.h.x, sizeof(half2));
        const half2 dm = dm0 * make_half2(1.0f, -1.0f);
        half2 * xdm = (half2 *) (buf + mmq_kquant_xs_I*mmq_kquant_xs_qs);
#pragma unroll
        for (int l = 0; l < L; ++l) {
            xdm[mmq_kquant_xs_sc_index(l0 + l, row)] = dm*make_half2(sc8[l], m8[l]);
        }
    } else {
        static_assert(type == GGML_TYPE_Q6_K, "type");
        GGML_UNUSED(s); // the raw x holds the half of the stage
#pragma unroll
        for (int p = 0; p < r.nq; ++p) {
            const int u = p*nt + t, row = u/16, txi = u%16;
            const int ql0 = (r.ql[p] >> 0) & 0x0F0F0F0F;
            const int ql1 = (r.ql[p] >> 4) & 0x0F0F0F0F;
            const int qh0 = ((r.qh[p] >> ((txi & 0x08) >> 2)) << 4) & 0x30303030;
            const int qh1 =  (r.qh[p] >> ((txi & 0x08) >> 2))       & 0x30303030;
            buf[row*mmq_kquant_xs_qs + txi +  0] = __vsub4(ql0 | qh0, 0x20202020);
            buf[row*mmq_kquant_xs_qs + txi + 16] = __vsub4(ql1 | qh1, 0x20202020);
        }
        float * xsf = (float *) (buf + mmq_kquant_xs_I*mmq_kquant_xs_qs);
        constexpr int L = 8*mmq_kquant_xs_I/nt;
        const int row = t % mmq_kquant_xs_I, l0 = (t / mmq_kquant_xs_I)*L;
        const uint64_t sc64 = ((uint64_t) (uint32_t) r.sc[1] << 32 | (uint32_t) r.sc[0]) >> (8*l0);
        const float d = r.d;
#pragma unroll
        for (int l = 0; l < L; ++l) {
            const float sv = (float) (int8_t) (sc64 >> (8*l)) * d;
            xsf[mmq_kquant_xs_sc_index(l0 + l, row)] = sv;
            if constexpr (e2) {
                xsf[8*mmq_kquant_xs_I + mmq_kquant_xs_sc_index(l0 + l, row)] = -mmq_kquant_xs_magic_f*sv;
            }
        }
    }
}

// B fragments and scales of the nct column tiles of a warp for one stage
template <ggml_type type, int nct> struct mmq_kquant_xs_regs_y {
    tile<16, 8, int, DATA_LAYOUT_I_MAJOR_MIRRORED> q[4][nct];
    int ds[4][nct]; // half2
};
template <int nct> struct mmq_kquant_xs_regs_y<GGML_TYPE_Q6_K, nct> {
    tile<16, 4, int, DATA_LAYOUT_I_MAJOR_MIRRORED> q[8][nct];
    float d[4][nct];
};

// unit u of column tile ct for stage s: Q4_K/Q5_K the 32 values of scale u and their ds; Q6_K the 16 values of scale u and, after the
// second unit of a block of 32, its d
template <ggml_type type, int nct>
static __device__ __forceinline__ void mmq_kquant_xs_load_y(mmq_kquant_xs_regs_y<type, nct> & b, const int * __restrict__ y,
        const uint32_t (&yoff)[nct], const int ncols_y, const int s, const int u, const int ct) {
    const char * p = (const char *) (y + (size_t) s*ncols_y*MMQ_TILE_Y_K) + yoff[ct];
    if constexpr (type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K) {
        const int4 v0 = *(const int4 *) (p + 4*(4 + 8*u + 0));
        const int4 v1 = *(const int4 *) (p + 4*(4 + 8*u + 4));
        b.q[u][ct].x[0] = v0.x;
        b.q[u][ct].x[1] = v0.y;
        b.q[u][ct].x[2] = v0.z;
        b.q[u][ct].x[3] = v0.w;
        b.q[u][ct].x[4] = v1.x;
        b.q[u][ct].x[5] = v1.y;
        b.q[u][ct].x[6] = v1.z;
        b.q[u][ct].x[7] = v1.w;
        b.ds[u][ct] = *(const int *) (p + 4*u);
    } else {
        static_assert(type == GGML_TYPE_Q6_K, "type");
        const int4 v = *(const int4 *) (p + 4*(4 + 4*u));
        b.q[u][ct].x[0] = v.x;
        b.q[u][ct].x[1] = v.y;
        b.q[u][ct].x[2] = v.z;
        b.q[u][ct].x[3] = v.w;
        if (u % 2 == 1) {
            b.d[u/2][ct] = *(const float *) (p + 4*(u/2));
        }
    }
}

// the products of one stage for the 64 rows x 16*nct columns of a warp; the y units of stage s_next are loaded as they are freed
template <ggml_type type, int nct, bool e2, bool prefetch_dm>
static __device__ __forceinline__ void mmq_kquant_xs_compute(const int * __restrict__ buf, mmq_kquant_xs_regs_y<type, nct> & b,
        float * __restrict__ sum, const int * __restrict__ y, const uint32_t (&yoff)[nct], const int ncols_y, const int s_next) {
    typedef tile<16,  4, int, DATA_LAYOUT_I_MAJOR_MIRRORED> tile_A;
    typedef tile<16,  8, int, DATA_LAYOUT_I_MAJOR_MIRRORED> tile_A8;
    typedef tile<16, 16, int, DATA_LAYOUT_J_MAJOR>          tile_C;
    const int h = threadIdx.x / 16;
    if constexpr (type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K) {
        const half2 * xdm = (const half2 *) (buf + mmq_kquant_xs_I*mmq_kquant_xs_qs);
        // Prefetch the next row tile and its scale pairs, never across the stage barrier.
        tile_A8 next_a;
        alignas(16) half2 next_dm[8];
        const auto read = [&](tile_A8 & A, half2 * dmr, int u, int rt) {
            load_ldmatrix(A, buf + rt*16*mmq_kquant_xs_qs + 8*u, mmq_kquant_xs_qs);
            *(int4 *) (dmr + 0) = *(const int4 *) (xdm + ((u*4 + rt)*2 + h)*8 + 0);
            *(int4 *) (dmr + 4) = *(const int4 *) (xdm + ((u*4 + rt)*2 + h)*8 + 4);
        };
        if constexpr (prefetch_dm) {
            read(next_a, next_dm, 0, 0);
            __builtin_amdgcn_sched_barrier(0);
        }
#pragma unroll
        for (int u = 0; u < 4; ++u) {
#pragma unroll
            for (int rt = 0; rt < 4; ++rt) {
                tile_A8 A;
                alignas(16) half2 dmr[8];
                if constexpr (prefetch_dm) {
                    A = next_a;
                    memcpy(dmr, next_dm, sizeof(dmr));
                    if (u != 3 || rt != 3) {
                        read(next_a, next_dm, u + (rt == 3), (rt + 1) % 4);
                    }
                } else {
                    read(A, dmr, u, rt);
                }
#pragma unroll
                for (int ct = 0; ct < nct; ++ct) {
                    tile_C C;
                    mma(C, A, b.q[u][ct]);
                    half2 ds;
                    memcpy(&ds, &b.ds[u][ct], sizeof(half2));
                    const float2 dsB = __half22float2(ds);
#pragma unroll
                    for (int l = 0; l < tile_C::ne; ++l) {
                        const float2 dmA = __half22float2(dmr[l]);
                        sum[(rt*nct + ct)*tile_C::ne + l] += dmA.x*dsB.x*C.x[l];
                        sum[(rt*nct + ct)*tile_C::ne + l] += dmA.y*dsB.y;
                    }
                }
                // Bound live accumulators so the compiler can issue the next LDS loads early.
                if constexpr (prefetch_dm) {
#pragma unroll
                    for (int l = 0; l < nct*tile_C::ne; ++l) {
                        asm volatile("" : "+v"(sum[rt*nct*tile_C::ne + l]));
                    }
                }
                __builtin_amdgcn_sched_barrier(0);
            }
#pragma unroll
            for (int ct = 0; ct < nct; ++ct) {
                mmq_kquant_xs_load_y<type, nct>(b, y, yoff, ncols_y, s_next, u, ct);
            }
        }
    } else {
        static_assert(type == GGML_TYPE_Q6_K, "type");
        const float * xsf = (const float *) (buf + mmq_kquant_xs_I*mmq_kquant_xs_qs);
#pragma unroll
        for (int u = 0; u < 8; ++u) {
#pragma unroll
            for (int rt = 0; rt < 4; ++rt) {
                tile_A A;
                load_ldmatrix(A, buf + rt*16*mmq_kquant_xs_qs + 4*u, mmq_kquant_xs_qs);
                float sr[8];
                *(float4 *) (sr + 0) = *(const float4 *) (xsf + ((u*4 + rt)*2 + h)*8 + 0);
                *(float4 *) (sr + 4) = *(const float4 *) (xsf + ((u*4 + rt)*2 + h)*8 + 4);
                float nm[8];
                if constexpr (e2) {
                    *(float4 *) (nm + 0) = *(const float4 *) (xsf + 8*mmq_kquant_xs_I + ((u*4 + rt)*2 + h)*8 + 0);
                    *(float4 *) (nm + 4) = *(const float4 *) (xsf + 8*mmq_kquant_xs_I + ((u*4 + rt)*2 + h)*8 + 4);
                }
#pragma unroll
                for (int ct = 0; ct < nct; ++ct) {
                    tile_C C;
                    if constexpr (e2) {
#pragma unroll
                        for (int l = 0; l < tile_C::ne; ++l) {
                            C.x[l] = mmq_kquant_xs_magic_i;
                        }
                    }
                    mma(C, A, b.q[u][ct]);
                    const float dB = b.d[u/2][ct];
#pragma unroll
                    for (int l = 0; l < tile_C::ne; ++l) {
                        float & acc = sum[(rt*nct + ct)*tile_C::ne + l];
                        if constexpr (e2) {
                            const float c = __builtin_fmaf(__int_as_float(C.x[l]), sr[l], nm[l]);
                            acc = __builtin_fmaf(c, dB, acc);
                        } else {
                            acc += ((float) C.x[l] * sr[l]) * dB;
                        }
                    }
                    // keep the accumulators in place, the scheduler would otherwise move the epilogue across the next WMMAs
#pragma unroll
                    for (int l = 0; l < tile_C::ne; ++l) {
                        asm volatile("" : "+v"(sum[(rt*nct + ct)*tile_C::ne + l]));
                    }
                }
                __builtin_amdgcn_sched_barrier(0);
            }
#pragma unroll
            for (int ct = 0; ct < nct; ++ct) {
                mmq_kquant_xs_load_y<type, nct>(b, y, yoff, ncols_y, s_next, u, ct);
            }
        }
    }
}

// qwen35.upq8: transpose one 16-column tile per wave in the now unused X buffers. Each half-wave then
// reads one column as 16 groups of four contiguous rows, as in the dense q35moe_gluq8 kernel.
static constexpr int mmq_kquant_xs_up_stride = 66;

template <int nct, bool check_cols = false, bool mask_waves = false>
static __device__ __forceinline__ void mmq_kquant_xs_write_up(const float * __restrict__ sum, float * __restrict__ tile,
        const float * __restrict__ gate, block_q8_1_mmq * __restrict__ yq, const int row0, const int colw, const int rows,
        const int ncols, const bool d4, const bool active = true) {
    constexpr int S = mmq_kquant_xs_up_stride;
    const int h  = threadIdx.x / 16;
    const int jl = threadIdx.x % 16;
    float * xs = tile + threadIdx.y*16*S;
#pragma unroll
    for (int ct = 0; ct < nct; ++ct) {
        if constexpr (nct > 1) {
            if (ct != 0) {
                __syncthreads();
            }
        }
#pragma unroll
        for (int rt = 0; rt < 4; ++rt) {
#pragma unroll
            for (int l = 0; l < 8; ++l) {
                xs[jl*S + rt*16 + 2*l + h] = sum[(rt*nct + ct)*8 + l];
            }
        }
        __syncthreads();
        // A loader-only wave must reach both transpose barriers, but cannot own output columns.
        if constexpr (mask_waves) {
            if (!active) { continue; }
        }

        // Two consecutive 64-row tiles own disjoint halves of the same 128-row block.
        const int row = row0 + 4*jl;
        const int iqs = row % QK8_1_MMQ;
        // Stop on a wave boundary. For an odd last pair both halves must still shuffle.
        const int cols = check_cols ? min(16, ncols - colw - ct*16) : 16;
#pragma unroll 1
        for (int j = 0; j < cols; j += 2) {
            const int col = colw + ct*16 + j + h;
            const int gcol = check_cols ? min(col, ncols - 1) : col;
            const float4 g = *(const float4 *) (gate + (size_t) gcol*rows + row);
            const float * u = xs + (j + h)*S + 4*jl;
            const float4 v = make_float4(ggml_cuda_op_silu_single(g.x)*u[0], ggml_cuda_op_silu_single(g.y)*u[1],
                                         ggml_cuda_op_silu_single(g.z)*u[2], ggml_cuda_op_silu_single(g.w)*u[3]);
            float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
#pragma unroll
            for (int offset = 4; offset > 0; offset >>= 1) {
                amax = fmaxf(amax, __shfl_xor(amax, offset, WARP_SIZE));
            }
            const float inv = amax == 0.0f ? 0.0f : 127.0f / amax;
            char4 q;
            q.x = roundf(v.x*inv);
            q.y = roundf(v.y*inv);
            q.z = roundf(v.z*inv);
            q.w = roundf(v.w*inv);
            const float scale = amax == 0.0f ? 0.0f : 1.0f / inv;
            int total = 0;
            if (!d4) {
                total = int(q.x) + int(q.y) + int(q.z) + int(q.w);
#pragma unroll
                for (int offset = 4; offset > 0; offset >>= 1) {
                    total += __shfl_xor(total, offset, WARP_SIZE);
                }
            }
            if (!check_cols || col < ncols) {
                block_q8_1_mmq & b = yq[(size_t) (row/QK8_1_MMQ)*ncols + col];
                memcpy(b.qs + iqs, &q, sizeof(q));
                if (iqs % 32 == 0) {
                    if (d4) {
                        b.d4[iqs/32] = scale;
                    } else {
                        b.ds4[iqs/32] = make_half2(scale, scale*float(total));
                    }
                }
            }
        }
    }
}

// grid (G, row tiles, column groups): block (x, y, z) takes column tile z*G + x and row tile y (G = number of column tiles: no groups)
// sk: a warp whose columns all lie past the end skips its products (it still loads and unpacks x)
template <ggml_type type, int nw, int jw, bool e2, bool sk, bool upq8, bool tail, bool prefetch_dm>
__launch_bounds__(32*nw) __attribute__((amdgpu_waves_per_eu(4)))
static __global__ void mmq_kquant_xs(const char * __restrict__ x, const int * __restrict__ y, void * __restrict__ out,
        const int stride_row_x, const int ncols_y, const int stride_col_dst, const int nkb, const int ntj, const float * gate, const bool d4) {
#if defined(AMD_WMMA_AVAILABLE) && defined(RDNA3)
    typedef tile<16, 16, int, DATA_LAYOUT_J_MAJOR> tile_C;
    constexpr int nt  = 32*nw;
    constexpr int J   = nw*jw;
    constexpr int nct = jw/16;
    constexpr int si  = mmq_kquant_xs_stage_ints<type, e2>();
    extern __shared__ int mmq_kquant_xs_smem[];

    const int jt = blockIdx.z*gridDim.x + blockIdx.x;
    if (jt >= ntj) {
        return;
    }
    const int row0 = blockIdx.y*mmq_kquant_xs_I;
    // Use absolute columns for gate, packed outputs and F32 stores. Q8_1 stages keep the full pitch.
    static_assert(!prefetch_dm || (J == 128 && (type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K)), "scale prefetch tile");
    static_assert(!tail || ((J == 32 && sk) || (J == 64 && type != GGML_TYPE_Q6_K && (sk || upq8))), "short K-quant tail");
    const int col0 = tail ? ncols_y/128*128 : 0;
    const int colw = col0 + jt*J + threadIdx.y*jw;
    const int jl   = threadIdx.x % 16;
    const int stride_row_bytes = stride_row_x*sizeof(typename mmq_kquant_xs_traits<type>::block);
    const int ns = 2*nkb;
    const bool active = !sk || colw < ncols_y;
    // columns past the end read the last column, their outputs are not written
    uint32_t yoff[nct];
#pragma unroll
    for (int ct = 0; ct < nct; ++ct) {
        yoff[ct] = (uint32_t) (min(colw + ct*16 + jl, ncols_y - 1)*MMQ_TILE_Y_K*sizeof(int));
    }

    float sum[4*nct*tile_C::ne] = {0.0f};
    mmq_kquant_xs_raw<type, nt> r;
    mmq_kquant_xs_regs_y<type, nct> b;

    mmq_kquant_xs_load_x<type, nt>(r, x, row0, stride_row_bytes, 0);
#pragma unroll
    for (int u = 0; u < mmq_kquant_xs_traits<type>::nsb; ++u) {
#pragma unroll
        for (int ct = 0; ct < nct; ++ct) {
            mmq_kquant_xs_load_y<type, nct>(b, y, yoff, ncols_y, 0, u, ct);
        }
    }
    mmq_kquant_xs_store_x<type, nt, e2>(r, mmq_kquant_xs_smem, 0);
    __syncthreads();

    // the last stage loads its own x and y again instead of a branch
#pragma unroll 1
    for (int s = 0; s < ns; ++s) {
        const int sn = min(s + 1, ns - 1);
        mmq_kquant_xs_load_x<type, nt>(r, x, row0, stride_row_bytes, sn);
        if (active) {
            mmq_kquant_xs_compute<type, nct, e2, prefetch_dm>(mmq_kquant_xs_smem + (s % 2)*si, b, sum, y, yoff, ncols_y, sn);
        }
        mmq_kquant_xs_store_x<type, nt, e2>(r, mmq_kquant_xs_smem + ((s + 1) % 2)*si, sn);
        __syncthreads();
    }

    if constexpr (upq8) {
        static_assert(type == GGML_TYPE_Q4_K && (nw == 4 || (nw == 2 && tail)) && tile_C::ne == 8, "Q4_K up tiles");
        static_assert(nw*16*mmq_kquant_xs_up_stride <= 2*si, "reuse X buffers");
        mmq_kquant_xs_write_up<nct, sk>(sum, (float *) mmq_kquant_xs_smem, gate, (block_q8_1_mmq *) out, row0, colw,
                                   stride_col_dst, ncols_y, d4);
        return;
    }
    float * dst = (float *) out;
    const int h = threadIdx.x / 16;
#pragma unroll
    for (int rt = 0; rt < 4; ++rt) {
#pragma unroll
        for (int ct = 0; ct < nct; ++ct) {
            const int col = colw + ct*16 + jl;
            if (col >= ncols_y) {
                continue;
            }
#pragma unroll
            for (int l = 0; l < tile_C::ne; ++l) {
                const int row = row0 + rt*16 + 2*l + h;
                dst[(size_t) col*stride_col_dst + row] = sum[(rt*nct + ct)*tile_C::ne + l];
            }
        }
    }
#else
    GGML_UNUSED_VARS(x, y, out, stride_row_x, ncols_y, stride_col_dst, nkb, ntj, gate, d4);
    NO_DEVICE_CODE;
#endif // defined(AMD_WMMA_AVAILABLE) && defined(RDNA3)
}

#endif // defined(GGML_USE_HIP)
