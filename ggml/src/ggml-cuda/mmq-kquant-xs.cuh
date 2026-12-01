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
// Q6_K: s = float(sc)*d is made in the unpack (exact: 8 x 11 significant bits), the product is (float(C)*s)*dB, the same value as
// (float(C*sc)*d)*dB of mul_mat_q (float(C*sc) is exact, |C*sc| < 2^23). With e2, C starts at the bits of M = 1.5*2^23 in the WMMA,
// so as_float(C) = M + C (|C| < 2^16), and float(C)*s = fma(as_float(C), s, -M*s): -M*s is exact (at most 21 significant bits) and the
// fma rounds once. This needs a finite d: with an infinite d, e2 gives NaN (inf - inf) where mul_mat_q gives +-inf.

#include <type_traits>

#if defined(GGML_USE_HIP)

static constexpr int   mmq_kquant_xs_I       = 64;          // rows per tile
static constexpr int   mmq_kquant_xs_qs      = 36;          // LDS row stride (ints) of the quants of a stage: 32 + 4
static constexpr int   mmq_kquant_xs_magic_i = 0x4B400000;  // bits of 1.5*2^23
static constexpr float mmq_kquant_xs_magic_f = 12582912.0f;

// Columns per tile and column tiles per group (0: no groups). 64 columns up to 64 columns and where 128-column tiles leave more
// columns empty (n % 128 in 1..64), else 128; the row tiles run for pairs of column tiles from 3 tiles of 128.
struct mmq_kquant_xs_tiling {
    int J;
    int G;
};

static mmq_kquant_xs_tiling mmq_kquant_xs_get_tiling(const int64_t ncols) {
    if (ncols <= 64 || (ncols % 128 != 0 && ncols % 128 <= 64)) {
        return { 64, 0 };
    }
    return { 128, (ncols + 127)/128 >= 3 ? 2 : 0 };
}

// mmq-kquant-xs.cu: nrows % 64 == 0, ncols >= 64, y is the Q8_1 copy of mul_mat_q for the type
void ggml_cuda_mmq_kquant_xs(ggml_type type, const char * x, const int * y, float * dst, int64_t nrows, int64_t stride_row_x,
        int64_t ncols, int64_t stride_col_dst, int64_t nkb, cudaStream_t stream);

template <ggml_type type> struct mmq_kquant_xs_traits;
template <> struct mmq_kquant_xs_traits<GGML_TYPE_Q6_K> {
    static constexpr int nsb = 8; // scales per row and stage
    typedef block_q6_K block;
};

// LDS ints of one stage: the quants (64 rows x 36), then the scales in the lane order of the C tile: [sb][row tile 4][row % 2][8]
// (row = 16*row tile + 2*l + row % 2 for l = 0..7). Q6_K: s as float; with e2 also -M*s in the same layout.
template <ggml_type type, bool e2>
static constexpr int mmq_kquant_xs_stage_ints() {
    return mmq_kquant_xs_I*mmq_kquant_xs_qs + (e2 ? 2 : 1)*mmq_kquant_xs_traits<type>::nsb*mmq_kquant_xs_I + 4;
}

static __device__ __forceinline__ int mmq_kquant_xs_sc_index(const int sb, const int row) {
    return ((sb*4 + row/16)*2 + row%2)*8 + (row%16)/2;
}

// raw x of one stage in registers
template <ggml_type type, int nt> struct mmq_kquant_xs_raw;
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

// the integer expressions of ggml_cuda_mmq_load_tiles_q6_K
template <ggml_type type, int nt, bool e2>
static __device__ __forceinline__ void mmq_kquant_xs_store_x(const mmq_kquant_xs_raw<type, nt> & r, int * __restrict__ buf) {
    const int t = threadIdx.y*32 + threadIdx.x;
    static_assert(type == GGML_TYPE_Q6_K, "type");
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

// B fragments and scales of the nct column tiles of a warp for one stage
template <ggml_type type, int nct> struct mmq_kquant_xs_regs_y;
template <int nct> struct mmq_kquant_xs_regs_y<GGML_TYPE_Q6_K, nct> {
    tile<16, 4, int, DATA_LAYOUT_I_MAJOR_MIRRORED> q[8][nct];
    float d[4][nct];
};

// unit u of column tile ct for stage s: the 16 values of scale u (Q6_K) and, after the second unit of a block of 32, its d
template <ggml_type type, int nct>
static __device__ __forceinline__ void mmq_kquant_xs_load_y(mmq_kquant_xs_regs_y<type, nct> & b, const int * __restrict__ y,
        const uint32_t (&yoff)[nct], const int ncols_y, const int s, const int u, const int ct) {
    const char * p = (const char *) (y + (size_t) s*ncols_y*MMQ_TILE_Y_K) + yoff[ct];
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

// the products of one stage for the 64 rows x 16*nct columns of a warp; the y units of stage s_next are loaded as they are freed
template <ggml_type type, int nct, bool e2>
static __device__ __forceinline__ void mmq_kquant_xs_compute(const int * __restrict__ buf, mmq_kquant_xs_regs_y<type, nct> & b,
        float * __restrict__ sum, const int * __restrict__ y, const uint32_t (&yoff)[nct], const int ncols_y, const int s_next) {
    typedef tile<16,  4, int, DATA_LAYOUT_I_MAJOR_MIRRORED> tile_A;
    typedef tile<16, 16, int, DATA_LAYOUT_J_MAJOR>          tile_C;
    static_assert(type == GGML_TYPE_Q6_K, "type");
    const int h = threadIdx.x / 16;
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

// grid (G, row tiles, column groups): block (x, y, z) takes column tile z*G + x and row tile y (G = number of column tiles: no groups)
template <ggml_type type, int nw, int jw, bool e2>
__launch_bounds__(32*nw) __attribute__((amdgpu_waves_per_eu(4)))
static __global__ void mmq_kquant_xs(const char * __restrict__ x, const int * __restrict__ y, float * __restrict__ dst,
        const int stride_row_x, const int ncols_y, const int stride_col_dst, const int nkb, const int ntj) {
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
    const int colw = jt*J + threadIdx.y*jw;
    const int jl   = threadIdx.x % 16;
    const int stride_row_bytes = stride_row_x*sizeof(typename mmq_kquant_xs_traits<type>::block);
    const int ns = 2*nkb;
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
    mmq_kquant_xs_store_x<type, nt, e2>(r, mmq_kquant_xs_smem);
    __syncthreads();

    // the last stage loads its own x and y again instead of a branch
#pragma unroll 1
    for (int s = 0; s < ns; ++s) {
        const int sn = min(s + 1, ns - 1);
        mmq_kquant_xs_load_x<type, nt>(r, x, row0, stride_row_bytes, sn);
        mmq_kquant_xs_compute<type, nct, e2>(mmq_kquant_xs_smem + (s % 2)*si, b, sum, y, yoff, ncols_y, sn);
        mmq_kquant_xs_store_x<type, nt, e2>(r, mmq_kquant_xs_smem + ((s + 1) % 2)*si);
        __syncthreads();
    }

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
    GGML_UNUSED_VARS(x, y, dst, stride_row_x, ncols_y, stride_col_dst, nkb, ntj);
    NO_DEVICE_CODE;
#endif // defined(AMD_WMMA_AVAILABLE) && defined(RDNA3)
}

#endif // defined(GGML_USE_HIP)
