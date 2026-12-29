#pragma once

// Include from mmq.cu after mmq.cuh.

// hip.mmq_dense_pipe: dense Q8_0 products on gfx1103 with tiles of 64 rows x 128 columns in 8 warps of 16 x 64 that take K in stages
// of 128 values. Each output gets the same values in the same order as in mul_mat_q: for each block of 32 values in K order
// sum += float(C)*dA*dB, C being the int32 product of the block. Only the work layout differs:
//   - the loads of the next stage go to registers before the products of the current stage;
//   - a stage takes 27 KiB of LDS instead of 38 KiB, so 4 tiles fit in a WGP instead of 3;
//   - the row and stage parts of the load addresses are scalar;
//   - C starts at the bits of 1.5*2^23 in the WMMA and float(C) is as_float(C) - 1.5*2^23, exact for |C| < 2^22 (32 products of two
//     int8 are at most 2^19 in size): a subtraction that pairs with the multiplications (VOPD) instead of v_cvt_f32_i32.
// hip.mmq_dense_fma (fma_c): float(C)*dA is fma(as_float(C), dA, -1.5*2^23*dA), one rounding of the same exact value, so 2 VALU per value and
// block instead of 3. 1.5*2^23*dA is exact in F32 (2 + 11 significant bits). The same bits for finite scales; a zero product can change
// its sign, which sum (from +0) does not keep. An inf scale gives nan here where float(C)*dA is +-inf.
// hip.mmq_dense_valu (lean, only with fma_c): the same statements on the same values with fewer VALU in the K loop:
//   - every global load takes its row and stage part from a scalar base (uniform pointer per row group and stage) plus the 32-bit
//     offset of the lane, so no 64-bit vector addresses live across the stage loop;
//   - the C start value 1.5*2^23 sits in 8 registers for the whole kernel instead of being copied in for each block;
//   - the LDS writer puts dA and -1.5*2^23*dA (the same multiplication of the same float) side by side into a 2 KiB array per buffer
//     (8 bytes per row and block), the K loop reads both with one load instead of multiplying;
// With dbuf the kernel has two LDS buffers and one barrier per stage, for products of few tiles (see mmq_dense_pipe_launch).

#if defined(GGML_USE_HIP)

#include "qwen4-q8-layout.h"

#include <type_traits>

static constexpr int   mmq_dense_pipe_J       = 128;
static constexpr int   mmq_dense_pipe_xs      = 36;           // x tile row stride (ints): 32 qs + 4 float scales
static constexpr int   mmq_dense_pipe_ys      = MMQ_TILE_Y_K; // 4 float scales + 32 qs per column
static constexpr int   mmq_dense_pipe_magic_i = 0x4B400000;
static constexpr float mmq_dense_pipe_magic_f = 12582912.0f;

template <int nwr, int nwc>
struct mmq_dense_pipe_regs {
    static constexpr int nt  = 32*nwr*nwc;
    static constexpr int I   = 16*nwr;
    static constexpr int nxq = I / (nwr*nwc);
    static constexpr int nxd = (I*4 + nt - 1) / nt;
    static constexpr bool y2 = mmq_dense_pipe_J*mmq_dense_pipe_ys % (2*nt) == 0;
    static constexpr int ny  = y2 ? mmq_dense_pipe_J*mmq_dense_pipe_ys / (2*nt) : mmq_dense_pipe_J*mmq_dense_pipe_ys / nt;
    static_assert(mmq_dense_pipe_J*mmq_dense_pipe_ys % nt == 0, "y tile");
    typedef typename std::conditional<y2, int2, int>::type ytype;

    int   xq[nxq];
    half  xd[nxd];
    ytype yv[ny];
};

// Byte offsets of the loads of a thread, the same for every stage. The row and stage parts of an address are uniform (scalar), so
// each load is one instruction with a scalar base and this offset.
template <bool packed>
struct mmq_dense_pipe_offsets {
    uint32_t xq;
    uint32_t xd;
    uint32_t y;
};

template <int nwr, int nwc, bool packed>
static __device__ __forceinline__ mmq_dense_pipe_offsets<packed> mmq_dense_pipe_get_offsets(const int stride_row_x) {
    typedef mmq_dense_pipe_regs<nwr, nwc> R;
    const int w    = threadIdx.y;
    const int lane = threadIdx.x;
    const int t    = w*32 + lane;
    mmq_dense_pipe_offsets<packed> o;
    if constexpr (packed) {
        static_assert(QK8_0 == 32 && QI8_0 == 8 && sizeof(half) == sizeof(uint16_t), "packed Q8 row");
        o.xq = w*stride_row_x*QK8_0 + qwen4_q8::quant_offset(lane/QI8_0, (lane%QI8_0)*sizeof(int));
        o.xd = t*sizeof(uint16_t);
    } else {
        o.xq = (w*stride_row_x + lane/QI8_0)*sizeof(block_q8_0) + offsetof(block_q8_0, qs) + (lane % QI8_0)*sizeof(int);
        o.xd = ((t/4)*stride_row_x + t%4)*sizeof(block_q8_0) + offsetof(block_q8_0, d);
    }
    o.y  = t*sizeof(typename R::ytype);
    return o;
}

// hip.mmq_dense_valu: a pointer into global memory that is the same for all lanes, as a value of scalar registers that the compiler cannot
// take apart, so the per-lane offset is added in the load (scalar base + 32-bit vector offset) and not folded into a 64-bit vector address.
static __device__ __forceinline__ const char * mmq_dense_pipe_sbase(const char * p) {
    uint64_t u = (uint64_t) p;
    asm("" : "+s"(u));
    // the global address space, so the loads stay global loads (with a scalar base) and do not become flat loads
    return (const char *) (const __attribute__((address_space(1))) char *) u;
}

// stage s: the blocks 4*s .. 4*s + 3 of the I rows from row0, and the y blocks of 128 values of the 128 columns of the tile
template <int nwr, int nwc, bool check_rows, bool lean, bool packed>
static __device__ __forceinline__ void mmq_dense_pipe_load(mmq_dense_pipe_regs<nwr, nwc> & r, const char * __restrict__ x,
        const int * __restrict__ y, const mmq_dense_pipe_offsets<packed> & o, const int row0, const int nrows, const int stride_row_x, const int s, const int ncols_y) {
    typedef mmq_dense_pipe_regs<nwr, nwc> R;
    // lean: the lane offsets as values of this stage, so that their zero extension stays next to the loads in the loop and each load is
    // one instruction with a scalar base and a 32-bit vector offset
    auto ol = o;
    if constexpr (lean) {
        asm("" : "+v"(ol.xq), "+v"(ol.xd), "+v"(ol.y));
    }
    const char * xs = x + (size_t) s*4*sizeof(block_q8_0);
    bool full_rows = true;
    if constexpr (check_rows) {
        full_rows = row0 + R::I <= nrows;
    }
    if constexpr (packed) {
        static_assert(lean && R::nt == 256 && R::I == 64 && R::nxd == 1, "packed Q8 tile");
        // The lane offset covers four consecutive blocks. The stage advances in groups of four blocks across all chunks.
        const int k = stride_row_x*QK8_0;
        const int stage = qwen4_q8::quant_offset(4*s, 0);
#pragma unroll
        for (int p = 0; p < R::nxq; ++p) {
            const int row = row0 + p*nwr*nwc;
            if (!check_rows || row + (int) threadIdx.y < nrows) {
                const char * xp = mmq_dense_pipe_sbase(x + row*k + stage);
                __builtin_memcpy(&r.xq[p], xp + ol.xq, sizeof(int));
            } else {
                r.xq[p] = 0;
            }
        }
        const int t = threadIdx.y*32 + threadIdx.x;
        if (!check_rows || row0 + t/4 < nrows) {
            const char * ds = x + qwen4_q8::scale_base(k, nrows) + qwen4_q8::scale_index(nrows, row0, 4*s)*sizeof(uint16_t);
            __builtin_memcpy(&r.xd[0], mmq_dense_pipe_sbase(ds) + ol.xd, sizeof(half));
        } else {
            r.xd[0] = __float2half(0.0f);
        }
    } else if (full_rows) {
#pragma unroll
        for (int p = 0; p < R::nxq; ++p) {
            const char * xp = xs + (size_t) (row0 + p*nwr*nwc)*stride_row_x*sizeof(block_q8_0);
            if constexpr (lean) {
                xp = mmq_dense_pipe_sbase(xp);
            }
            r.xq[p] = get_int_b2(xp + ol.xq, 0);
        }
#pragma unroll
        for (int p = 0; p < R::nxd; ++p) {
            if (R::I*4 % R::nt == 0 || p*R::nt + (int) (threadIdx.y*32 + threadIdx.x) < R::I*4) {
                const char * xp = xs + (size_t) (row0 + p*R::nt/4)*stride_row_x*sizeof(block_q8_0);
                if constexpr (lean) {
                    xp = mmq_dense_pipe_sbase(xp);
                }
                r.xd[p] = *(const half *) (xp + ol.xd);
            }
        }
    } else {
        const int w = threadIdx.y;
        const int t = w*32 + threadIdx.x;
#pragma unroll
        for (int p = 0; p < R::nxq; ++p) {
            if (row0 + p*nwr*nwc + w < nrows) {
                const char * xp = xs + (size_t) (row0 + p*nwr*nwc)*stride_row_x*sizeof(block_q8_0);
                if constexpr (lean) {
                    xp = mmq_dense_pipe_sbase(xp);
                }
                r.xq[p] = get_int_b2(xp + ol.xq, 0);
            } else {
                r.xq[p] = 0;
            }
        }
#pragma unroll
        for (int p = 0; p < R::nxd; ++p) {
            const int e = p*R::nt + t;
            if (R::I*4 % R::nt == 0 || e < R::I*4) {
                if (row0 + e/4 < nrows) {
                    const char * xp = xs + (size_t) (row0 + p*R::nt/4)*stride_row_x*sizeof(block_q8_0);
                    if constexpr (lean) {
                        xp = mmq_dense_pipe_sbase(xp);
                    }
                    r.xd[p] = *(const half *) (xp + ol.xd);
                } else {
                    r.xd[p] = __float2half(0.0f);
                }
            }
        }
    }
    const char * ys = (const char *) (y + (size_t) s*ncols_y*mmq_dense_pipe_ys);
#pragma unroll
    for (int p = 0; p < R::ny; ++p) {
        if constexpr (lean) {
            const char * yp = mmq_dense_pipe_sbase(ys + p*R::nt*sizeof(typename R::ytype));
            r.yv[p] = *(const typename R::ytype *) (yp + ol.y);
        } else {
            r.yv[p] = *(const typename R::ytype *) (ys + p*R::nt*sizeof(typename R::ytype) + ol.y);
        }
    }
}

// lean: das gets (dA, -1.5*2^23*dA) of the I rows x 4 blocks of the stage (row-major) instead of the scales in the x tile
template <int nwr, int nwc, bool lean>
static __device__ __forceinline__ void mmq_dense_pipe_store(const mmq_dense_pipe_regs<nwr, nwc> & r, int * __restrict__ xs, int * __restrict__ ys,
        float2 * __restrict__ das) {
    typedef mmq_dense_pipe_regs<nwr, nwc> R;
    const int w    = threadIdx.y;
    const int lane = threadIdx.x;
#pragma unroll
    for (int p = 0; p < R::nxq; ++p) {
        const int i = p*(nwr*nwc) + w;
        xs[i*mmq_dense_pipe_xs + lane] = r.xq[p];
    }
    const int t = w*32 + lane;
#pragma unroll
    for (int p = 0; p < R::nxd; ++p) {
        const int e = p*R::nt + t;
        if (R::I*4 % R::nt == 0 || e < R::I*4) {
            if constexpr (lean) {
                const float d = __half2float(r.xd[p]);
                das[e] = make_float2(d, -mmq_dense_pipe_magic_f*d);
            } else {
                ((float *) xs)[(e/4)*mmq_dense_pipe_xs + 32 + e%4] = __half2float(r.xd[p]);
            }
        }
    }
    if constexpr (!lean) {
        GGML_UNUSED(das);
    }
#pragma unroll
    for (int p = 0; p < R::ny; ++p) {
        ((typename R::ytype *) ys)[p*R::nt + t] = r.yv[p];
    }
}

// The products of one stage (4 blocks of 32 in K order) for the 16 rows x 128/nwc columns of a warp.
// Sync note: qwen4_hc_up_pre_q8() in qwen4-hc-ple.cuh mirrors this exact K-order + magic-subtraction arithmetic
// for 0-ULP parity; keep both in sync and verify with hip-qwen4-hc-ple.
template <int nwr, int nwc, bool check_rows, bool fma_c>
static __device__ __forceinline__ void mmq_dense_pipe_compute(const int * __restrict__ xs, const int * __restrict__ ys,
        float * __restrict__ sum, const int row0, const int nrows) {
    typedef tile<16,  8, int, DATA_LAYOUT_I_MAJOR_MIRRORED> tile_A;
    typedef tile<16,  8, int, DATA_LAYOUT_I_MAJOR_MIRRORED> tile_B;
    typedef tile<16, 16, int, DATA_LAYOUT_J_MAJOR>          tile_C;
    constexpr int JW = mmq_dense_pipe_J / nwc;
    constexpr int NJ = JW / tile_C::J;

    const int wr = threadIdx.y % nwr;
    if constexpr (check_rows) {
        if (row0 + wr*tile_A::I >= nrows) {
            return;
        }
    } else {
        GGML_UNUSED_VARS(row0, nrows);
    }
    const int wc = threadIdx.y / nwr;
    const float * xf = (const float *) xs;
    const float * yf = (const float *) ys;

#pragma unroll 1
    for (int k01 = 0; k01 < MMQ_TILE_NE_K; k01 += QI8_0) {
        tile_A A;
        load_ldmatrix(A, xs + (wr*tile_A::I)*mmq_dense_pipe_xs + k01, mmq_dense_pipe_xs);
        float dA[tile_C::ne];
        [[maybe_unused]] float mdA[tile_C::ne];
#pragma unroll
        for (int l = 0; l < tile_C::ne; ++l) {
            dA[l] = xf[(wr*tile_A::I + tile_C::get_i(l))*mmq_dense_pipe_xs + 32 + k01/QI8_0];
            if constexpr (fma_c) {
                mdA[l] = -mmq_dense_pipe_magic_f*dA[l];
            }
        }
#pragma unroll
        for (int jj = 0; jj < NJ; ++jj) {
            const int j0 = wc*JW + jj*tile_C::J;
            tile_B B;
            load_ldmatrix(B, ys + j0*mmq_dense_pipe_ys + 4 + k01, mmq_dense_pipe_ys);
            const float dB = yf[(j0 + tile_C::get_j(0))*mmq_dense_pipe_ys + k01/QI8_1];

            tile_C C;
#pragma unroll
            for (int l = 0; l < tile_C::ne; ++l) {
                C.x[l] = mmq_dense_pipe_magic_i;
            }
            mma(C, A, B);
#pragma unroll
            for (int l = 0; l < tile_C::ne; ++l) {
                if constexpr (fma_c) {
                    const float cA = fmaf(__int_as_float(C.x[l]), dA[l], mdA[l]);
                    sum[jj*tile_C::ne + l] = fmaf(cA, dB, sum[jj*tile_C::ne + l]);
                } else {
                    const float c = __int_as_float(C.x[l]) - mmq_dense_pipe_magic_f;
                    sum[jj*tile_C::ne + l] += c*dA[l]*dB;
                }
            }
        }
    }
}

// hip.mmq_dense_valu: mmq_dense_pipe_compute<nwr, nwc, check_rows, true> with dA and -1.5*2^23*dA from das and C from the registers of
// magic. The same statements in the same order. The block loop stays rolled: unrolled (with a scheduling barrier per block to stay at
// 160 VGPRs) it was 3-4% slower, the LDS latency of the next block is then no longer hidden behind the products of this one.
template <int nwr, int nwc, bool check_rows>
static __device__ __forceinline__ void mmq_dense_pipe_compute_lean(const int * __restrict__ xs, const int * __restrict__ ys,
        const float2 * __restrict__ das, const int * __restrict__ magic, float * __restrict__ sum, const int row0, const int nrows) {
    typedef tile<16,  8, int, DATA_LAYOUT_I_MAJOR_MIRRORED> tile_A;
    typedef tile<16,  8, int, DATA_LAYOUT_I_MAJOR_MIRRORED> tile_B;
    typedef tile<16, 16, int, DATA_LAYOUT_J_MAJOR>          tile_C;
    constexpr int JW = mmq_dense_pipe_J / nwc;
    constexpr int NJ = JW / tile_C::J;

    const int wr = threadIdx.y % nwr;
    if constexpr (check_rows) {
        if (row0 + wr*tile_A::I >= nrows) {
            return;
        }
    } else {
        GGML_UNUSED_VARS(row0, nrows);
    }
    const int wc = threadIdx.y / nwr;
    const float * yf = (const float *) ys;

#pragma unroll 1
    for (int k01 = 0; k01 < MMQ_TILE_NE_K; k01 += QI8_0) {
        tile_A A;
        load_ldmatrix(A, xs + (wr*tile_A::I)*mmq_dense_pipe_xs + k01, mmq_dense_pipe_xs);
        float dA[tile_C::ne];
        float mdA[tile_C::ne];
#pragma unroll
        for (int l = 0; l < tile_C::ne; ++l) {
            const float2 dm = das[(wr*tile_A::I + tile_C::get_i(l))*4 + k01/QI8_0];
            dA[l]  = dm.x;
            mdA[l] = dm.y;
        }
#pragma unroll
        for (int jj = 0; jj < NJ; ++jj) {
            const int j0 = wc*JW + jj*tile_C::J;
            tile_B B;
            load_ldmatrix(B, ys + j0*mmq_dense_pipe_ys + 4 + k01, mmq_dense_pipe_ys);
            const float dB = yf[(j0 + tile_C::get_j(0))*mmq_dense_pipe_ys + k01/QI8_1];

            tile_C C;
#pragma unroll
            for (int l = 0; l < tile_C::ne; ++l) {
                C.x[l] = magic[l];
            }
            mma(C, A, B);
#pragma unroll
            for (int l = 0; l < tile_C::ne; ++l) {
                const float cA = fmaf(__int_as_float(C.x[l]), dA[l], mdA[l]);
                sum[jj*tile_C::ne + l] = fmaf(cA, dB, sum[jj*tile_C::ne + l]);
            }
        }
    }
}

// grid (G, row tiles, column groups): block (x, y, z) takes column tile z*G + x and row tile y, see mmq_dense_col_group
// lean (hip.mmq_dense_valu, needs fma_c): (dbuf ? 2 : 1)*I*4 float2 more LDS behind the stage buffers
template <int nwr, int nwc, bool dbuf, int min_waves, bool check_rows, bool fma_c, bool lean, bool packed = false, int share_cols = 0>
__launch_bounds__(32*nwr*nwc, min_waves)
static __global__ void mmq_dense_pipe(const char * __restrict__ x, const int * __restrict__ y, float * __restrict__ dst,
        const int nrows, const int ncols, const int stride_row_x, const int ncols_y, const int stride_col_dst, const int nkb, const int ntj) {
#if defined(AMD_WMMA_AVAILABLE) && defined(RDNA3)
    typedef tile<16, 16, int, DATA_LAYOUT_J_MAJOR> tile_C;
    constexpr int I  = 16*nwr;
    constexpr int JW = mmq_dense_pipe_J / nwc;
    constexpr int NJ = JW / tile_C::J;
    static_assert(!lean || fma_c, "hip.mmq_dense_valu needs hip.mmq_dense_fma");
    static_assert(share_cols == 0 || share_cols == 1 || share_cols == 2 || share_cols == 4, "invalid extra width");
    static_assert(!share_cols || (packed && lean && !dbuf && !check_rows && nwr == 4 && nwc == 2), "resident dot layout");

    const int jt = blockIdx.z*gridDim.x + blockIdx.x;
    const int it = blockIdx.y;
    if (jt >= ntj) {
        return;
    }
    const int col_low = jt*mmq_dense_pipe_J;
    const int j_sup   = min(mmq_dense_pipe_J, ncols - col_low);

    extern __shared__ int mmq_dense_pipe_smem[];
    int * xs0 = mmq_dense_pipe_smem;
    int * ys0 = xs0 + I*mmq_dense_pipe_xs;
    int * xs1 = ys0 + mmq_dense_pipe_J*mmq_dense_pipe_ys;
    int * ys1 = xs1 + I*mmq_dense_pipe_xs;
    float2 * das0 = (float2 *) (dbuf ? ys1 + mmq_dense_pipe_J*mmq_dense_pipe_ys : xs1);
    float2 * das1 = das0 + I*4;

    // lean: the C start value in 8 registers for the whole kernel (opaque values, so the compiler keeps them instead of making them again)
    int magic[tile_C::ne];
#pragma unroll
    for (int l = 0; l < tile_C::ne; ++l) {
        magic[l] = mmq_dense_pipe_magic_i;
        if constexpr (lean) {
            asm volatile("" : "+v"(magic[l]));
        }
    }

    const int * yt = y + col_low*mmq_dense_pipe_ys;
    const int row0 = it*I;
    const int ns   = nkb / 4;

    float sum[NJ*tile_C::ne] = {0.0f};
    mmq_dense_pipe_regs<nwr, nwc> r;
    const auto o = mmq_dense_pipe_get_offsets<nwr, nwc, packed>(stride_row_x);

#define MMQ_DENSE_PIPE_COMPUTE(xs_, ys_, das_)                                                      \
    if constexpr (lean) {                                                                           \
        mmq_dense_pipe_compute_lean<nwr, nwc, check_rows>(xs_, ys_, das_, magic, sum, row0, nrows); \
    } else {                                                                                        \
        mmq_dense_pipe_compute<nwr, nwc, check_rows, fma_c>(xs_, ys_, sum, row0, nrows);            \
    }

    if constexpr (dbuf) {
        mmq_dense_pipe_load<nwr, nwc, check_rows, lean>(r, x, yt, o, row0, nrows, stride_row_x, 0, ncols_y);
        mmq_dense_pipe_store<nwr, nwc, lean>(r, xs0, ys0, das0);
        __syncthreads();
        for (int s = 0; s < ns; ++s) {
            if (s + 1 < ns) {
                mmq_dense_pipe_load<nwr, nwc, check_rows, lean>(r, x, yt, o, row0, nrows, stride_row_x, s + 1, ncols_y);
            }
            MMQ_DENSE_PIPE_COMPUTE(s % 2 == 0 ? xs0 : xs1, s % 2 == 0 ? ys0 : ys1, s % 2 == 0 ? das0 : das1)
            if (s + 1 < ns) {
                mmq_dense_pipe_store<nwr, nwc, lean>(r, s % 2 == 0 ? xs1 : xs0, s % 2 == 0 ? ys1 : ys0, s % 2 == 0 ? das1 : das0);
            }
            __syncthreads();
        }
    } else {
        // Four lanes per row. A group of lanes reduces one extra column before scaling.
        constexpr int lanes = share_cols ? 4/share_cols : 1;
        const int tid = threadIdx.y*32 + threadIdx.x;
        // Keep the constant column and first two dot products explicit for the DOT1 instruction schedule.
        const int col = share_cols == 1 ? mmq_dense_pipe_J : mmq_dense_pipe_J + (tid%4)/lanes;
        float extra = 0.0f;
        mmq_dense_pipe_load<nwr, nwc, check_rows, lean>(r, x, yt, o, row0, nrows, stride_row_x, 0, ncols_y);
        for (int s = 0; s < ns; ++s) {
            if (s > 0) {
                __syncthreads();
            }
            mmq_dense_pipe_store<nwr, nwc, lean>(r, xs0, ys0, das0);
            __syncthreads();
            if (s + 1 < ns) {
                mmq_dense_pipe_load<nwr, nwc, check_rows, lean>(r, x, yt, o, row0, nrows, stride_row_x, s + 1, ncols_y);
            }
            MMQ_DENSE_PIPE_COMPUTE(xs0, ys0, das0)
            if constexpr (share_cols > 0) {
                // Only DOT4 can have an inactive lane. It uses no shuffles.
                if (share_cols != 4 || col < ncols) {
                    const int * v = yt + (size_t(s)*ncols_y + col)*mmq_dense_pipe_ys;
                    const int * q = xs0 + (tid/4)*mmq_dense_pipe_xs;
#pragma unroll 1
                    for (int b = 0; b < 4; ++b) {
                        const int e = 8*b + tid%lanes;
                        int dot = ggml_cuda_dp4a(q[e],         v[4 + e],         0);
                        dot     = ggml_cuda_dp4a(q[e + lanes], v[4 + e + lanes], dot);
#pragma unroll
                        for (int k = 2*lanes; k < 8; k += lanes) {
                            dot = ggml_cuda_dp4a(q[e + k], v[4 + e + k], dot);
                        }
                        if constexpr (lanes == 4) {
                            dot += __shfl_xor(dot, 2, WARP_SIZE);
                        }
                        if constexpr (lanes >= 2) {
                            dot += __shfl_xor(dot, 1, WARP_SIZE);
                        }
                        const float2 dm = das0[(tid/4)*4 + b];
                        const float ca = fmaf(__int_as_float(mmq_dense_pipe_magic_i + dot), dm.x, dm.y);
                        extra = fmaf(ca, __int_as_float(v[b]), extra);
                    }
                }
            }
        }
        if constexpr (share_cols > 0) {
            if (tid%lanes == 0 && (share_cols != 4 || col < ncols)) {
                dst[col*stride_col_dst + row0 + tid/4] = extra;
            }
        }
    }
#undef MMQ_DENSE_PIPE_COMPUTE

    const int wr = threadIdx.y % nwr;
    const int wc = threadIdx.y / nwr;
#pragma unroll
    for (int jj = 0; jj < NJ; ++jj) {
#pragma unroll
        for (int l = 0; l < tile_C::ne; ++l) {
            const int j = wc*JW + jj*tile_C::J + tile_C::get_j(l);
            if (j >= j_sup) {
                continue;
            }
            const int i = row0 + wr*16 + tile_C::get_i(l);
            if constexpr (check_rows) {
                if (i >= nrows) {
                    continue;
                }
            }
            dst[(col_low + j)*stride_col_dst + i] = sum[jj*tile_C::ne + l];
        }
    }
#else
    GGML_UNUSED_VARS(x, y, dst, nrows, ncols, stride_row_x, ncols_y, stride_col_dst, nkb, ntj);
    NO_DEVICE_CODE;
#endif // defined(AMD_WMMA_AVAILABLE) && defined(RDNA3)
}

#endif // defined(GGML_USE_HIP)
