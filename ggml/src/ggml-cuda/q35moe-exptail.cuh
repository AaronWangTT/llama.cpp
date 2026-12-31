#pragma once

// Include from mmq.cu after mmq.cuh.

#if defined(__HIP_DEVICE_COMPILE__) && !defined(__gfx1103__)
#error "Compile this kernel for gfx1103 only"
#endif

#include "ggml-q35moe-ffn.h"
#include "qwen4-moe-grid.h"
#include "qwen4-q6-layout.h"

#include <type_traits>

// qwen35moe.exptail: expert products of qwen35moe (256 experts, 8 used) with K-quant weights.
// The tile specs are 64 columns wide. A tile takes the narrowest body that holds its valid columns, so the weights of an expert are
// unpacked once for up to 64 columns and the products and the y loads follow the columns in steps of 16. Same results as mul_mat_q.
// A block takes 2 row tiles of 64 rows (the k steps of both tiles run as one sequence of steps). At the start of a step the registers of the
// step are stored into shared memory and the weights and the first activation half of the next step are loaded into registers; the second
// activation half of the next step is loaded after the second half of the current one is stored. The barriers only wait for shared memory,
// so these loads stay in flight across them (__syncthreads also waits for every global load and invalidates L0).
// The weight words are unpacked with the expressions of ggml_cuda_mmq_load_tiles_q4_K / q5_K / q6_K (MMA layout, 64 rows, 4 warps of 32)
// and every output keeps its k order, dot products and write-back, so the results are those of mul_mat_q.
constexpr int q35moe_exptail_width = 64;
constexpr int q35moe_exptail_rows  = 2; // row tiles per block
// experts per token: q35moe_mm_ids reads this many ids of a token, and qwen35moe.actq8 takes the token of a column as ids_dst >> log2
constexpr int q35moe_exptail_n_used      = ggml_q35moe_n_used;
constexpr int q35moe_exptail_n_used_log2 = 3;
static_assert(q35moe_exptail_n_used == 1 << q35moe_exptail_n_used_log2, "experts per token must be a power of two");

static bool q35moe_exptail_enabled() {
    return ggml_kperf_on(GGML_KPERF_QWEN35MOE_EXPTAIL);
}

static __device__ __forceinline__ void q35moe_lds_barrier() {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}

// the weight words of one k step (one super block of 64 rows) in registers
template <ggml_type type> struct q35moe_xraw;

static_assert(sizeof(block_q4_K) % 16 == 0 && offsetof(block_q4_K, qs) % 16 == 0, "Q4_K words not on 16 bytes");
static_assert(sizeof(block_q5_K) % 16 == 0 && offsetof(block_q5_K, qs) % 16 == 0 && offsetof(block_q5_K, qh) % 16 == 0, "Q5_K words not on 16 bytes");

template <> struct q35moe_xraw<GGML_TYPE_Q6_K> {
    int  ql[16];
    int  qh[16];
    int  sc[2];
    half d;
    __device__ __forceinline__ void fetch(const char * __restrict__ x, const int kbx0, const int stride) {
        const int txi = threadIdx.x;
#pragma unroll
        for (int it = 0; it < 16; ++it) {
            const block_q6_K * bxi = (const block_q6_K *) x + kbx0 + (it*4 + threadIdx.y)*stride;
            ql[it] = get_int_b2(bxi->ql, txi);
            qh[it] = get_int_b2(bxi->qh, (QI6_K/4) * (txi / (QI6_K/2)) + txi % (QI6_K/4));
        }
        d = ((const block_q6_K *) x + kbx0 + ((threadIdx.y*32 + threadIdx.x) % 64)*stride)->d;
#pragma unroll
        for (int i0 = 0; i0 < 64; i0 += 32) {
            const int i = (i0 + threadIdx.y*8 + threadIdx.x/(MMQ_TILE_NE_K/8)) % 64;
            const block_q6_K * bxi = (const block_q6_K *) x + kbx0 + i*stride + (threadIdx.x % (MMQ_TILE_NE_K/8)) / 4;
            sc[i0/32] = get_int_b2(bxi->scales, threadIdx.x % (MMQ_TILE_NE_K/8));
        }
    }
    __device__ __forceinline__ void store(int * __restrict__ x_tile) const {
        constexpr int sram_stride = ggml_cuda_mmq_get_sram_stride(GGML_CUDA_MMQ_SRAM_LAYOUT_Q6_K);
        int   * x_qs = (int   *)  x_tile;
        float * x_df = (float *) (x_qs + MMQ_TILE_NE_K*2);
        int   * x_sc = (int   *) (x_df + MMQ_TILE_NE_K/QI6_K);
        const int txi = threadIdx.x;
#pragma unroll
        for (int it = 0; it < 16; ++it) {
            const int i = it*4 + threadIdx.y;
            const int ql0 = (ql[it] >> 0) & 0x0F0F0F0F;
            const int ql1 = (ql[it] >> 4) & 0x0F0F0F0F;
            const int qh0 = ((qh[it] >> ((txi & 0x08) >> 2)) << 4) & 0x30303030;
            const int qh1 =  (qh[it] >> ((txi & 0x08) >> 2))       & 0x30303030;
            const int kq0 = 2*txi - txi % (QI6_K/2) + 0;
            const int kq1 = 2*txi - txi % (QI6_K/2) + QI6_K/2;
            x_qs[i*sram_stride + kq0] = __vsub4(ql0 | qh0, 0x20202020);
            x_qs[i*sram_stride + kq1] = __vsub4(ql1 | qh1, 0x20202020);
        }
        x_df[((threadIdx.y*32 + threadIdx.x) % 64)*sram_stride] = d;
#pragma unroll
        for (int i0 = 0; i0 < 64; i0 += 32) {
            const int i = (i0 + threadIdx.y*8 + threadIdx.x/(MMQ_TILE_NE_K/8)) % 64;
            x_sc[i*sram_stride + threadIdx.x%4] = sc[i0/32];
        }
    }
};

// Each lane loads four consecutive words. Stage one scale per row and group of 16 weights.
struct qwen4_down_q6_panel {
    static_assert(QI6_K == 32 && QK_K == 256 && sizeof(block_q6_K) == 210, "unexpected Q6_K layout");
    static constexpr int words = 4;
    static constexpr int steps = 16/words;
    int4 ql[steps];
    int4 qh[steps];
    int  sc[2];
    half d;
    static __device__ __forceinline__ int word() {
        return words*(threadIdx.x%8);
    }
    static __device__ __forceinline__ int row_index(int it) {
        return it*16 + threadIdx.y*4 + threadIdx.x/8;
    }
    __device__ __forceinline__ void fetch_words(const char * __restrict__ x, const int kbx0, const int stride) {
        const int k = word();
        const int h = (k/16)*8 + k%8;
#pragma unroll
        for (int it = 0; it < steps; ++it) {
            const int row = row_index(it);
            const block_q6_K * bxi = (const block_q6_K *) x + kbx0 + row*stride;
            // Q6_K has 210 bytes per block. Even the second block of a row can start at a two-byte offset.
            __builtin_memcpy(&ql[it], bxi->ql + 4*k, sizeof(ql[it]));
            __builtin_memcpy(&qh[it], bxi->qh + 4*h, sizeof(qh[it]));
        }
    }
    static constexpr int qs_stride = 68;
    static constexpr int scale_offset = 64*qs_stride;
    static constexpr int x_words = scale_offset + 16*64;
    static constexpr size_t shared = sizeof(int)*(q35moe_exptail_width + GGML_PAD(q35moe_exptail_width*MMQ_TILE_Y_K, 128) + x_words);
    static_assert(shared <= 32*1024, "scaled Q6 panel LDS");

    __device__ __forceinline__ void fetch(const char * __restrict__ x, int kbx0, int stride) {
        fetch_words(x, kbx0, stride);
        const int lane = threadIdx.x%8;
        const block_q6_K * b = (const block_q6_K *) x + kbx0 + row_index(lane/2)*stride;
        sc[0] = get_int_b2(b->scales, 2*(lane%2));
        sc[1] = get_int_b2(b->scales, 2*(lane%2) + 1);
        d = b->d;
    }

    // Fold the sign before WMMA. A negative scale after WMMA changes some signed zeros.
    static __device__ __forceinline__ int fold(unsigned int v, int scale) {
        // For a negative scale, 32 - v = (63 - v) - 31 in each byte. Negating -32 fits in int8.
        const unsigned int flip = scale < 0 ? 0x3f3f3f3fu : 0;
        return scale == 0 ? 0 : __vsub4(v ^ flip, scale < 0 ? 0x1f1f1f1f : 0x20202020);
    }

    __device__ __forceinline__ void store(int * __restrict__ tile_x) const {
        const int lane = threadIdx.x%8;
        const int slot = 32*(lane/4) + 4*(lane%4);
        const int shift = (lane & 2);
#pragma unroll
        for (int it = 0; it < steps; ++it) {
            // Each pair of lanes owns the two scale halves of one of the four panel rows.
            const int owner = 2*it + lane/4;
            const int sl = (int8_t) ((unsigned) __shfl(sc[0], owner, 8) >> (8*(lane%4)));
            const int sh = (int8_t) ((unsigned) __shfl(sc[1], owner, 8) >> (8*(lane%4)));
            unsigned int low[words], high[words];
            __builtin_memcpy(low, &ql[it], sizeof(low));
            __builtin_memcpy(high, &qh[it], sizeof(high));
            int lo[words], hi[words];
#pragma unroll
            for (int i = 0; i < words; ++i) {
                const unsigned int h = high[i] >> shift;
                lo[i] = fold((low[i] & 0x0f0f0f0f) | ((h << 4) & 0x30303030), sl);
                hi[i] = fold(((low[i] >> 4) & 0x0f0f0f0f) | (h & 0x30303030), sh);
            }
            int * out = (int *) __builtin_assume_aligned(tile_x + row_index(it)*qs_stride + slot, 16);
            __builtin_memcpy(out, lo, sizeof(lo));
            __builtin_memcpy(out + 16, hi, sizeof(hi));
        }
        const int row = row_index(lane/2);
        float * scales = (float *) (tile_x + scale_offset);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int s = (int8_t) ((unsigned) sc[i/4] >> (8*(i%4)));
            const int u = 8*(lane%2) + i;
            scales[u*64 + (row/16)*16 + (row%2)*8 + (row%16)/2] = float(s < 0 ? -s : s)*float(d);
        }
    }

    template <int W>
    static __device__ __forceinline__ void dot(const int * __restrict__ x, const int * __restrict__ y, float * __restrict__ sum, int k00) {
#if defined(AMD_WMMA_256B_AVAILABLE)
        using namespace ggml_cuda_mma;
        using input = tile<16, 4, int, get_input_data_layout()>;
        using result = tile<16, 16, int, DATA_LAYOUT_J_MAJOR>;
        static_assert(result::ne == 8 && MMQ_TILE_NE_K == 32 && QI8_1 == 8, "Q6 WMMA layout");
        const float * scales = (const float *) (x + scale_offset) + threadIdx.y*16 + (threadIdx.x/16)*8;
        for (int k = 0; k < MMQ_TILE_NE_K; k += 4) {
            input a;
            load_ldmatrix(a, x + threadIdx.y*16*qs_stride + k00 + k, qs_stride);
            float s[8];
            __builtin_memcpy(s, __builtin_assume_aligned(scales + (k00 + k)/4*64, 16), sizeof(s));
#pragma unroll
            for (int j = 0; j < W; j += 16) {
                input b;
                load_ldmatrix(b, y + j*MMQ_TILE_Y_K + 4 + k, MMQ_TILE_Y_K);
                const float db = ((const float *) y)[(j + result::get_j(0))*MMQ_TILE_Y_K + k/QI8_1];
                result c;
                mma(c, a, b);
                // abs(sc)*d and C*sc are both exact in FP32. Keep the same first rounding, final FMA and K order.
#pragma unroll
                for (int l = 0; l < result::ne; ++l) {
                    sum[j/16*result::ne + l] += (float(c.x[l])*s[l])*db;
                }
            }
        }
#else
        NO_DEVICE_CODE;
#endif
    }
};

// Both readers start on row zero of a panel. Keep the lane ownership of each original LDS store.
static_assert(qwen4_q6::rows == 64 && qwen4_q6::blocks == 2 && MMQ_TILE_NE_K == 32);

struct qwen4_down_q6_planes : q35moe_xraw<GGML_TYPE_Q6_K> {
    __device__ __forceinline__ void fetch(const char * __restrict__ x, int kbx0, int /*stride*/) {
        const char * base = x + qwen4_q6::panel(kbx0);
        const int txi = threadIdx.x;
#pragma unroll
        for (int it = 0; it < 16; ++it) {
            const int r = it*4 + threadIdx.y;
            ql[it] = get_int_b4(base + qwen4_q6::ql, 32*r + txi);
            qh[it] = get_int_b4(base + qwen4_q6::qh, 16*r + 8*(txi/16) + txi%8);
        }
        d = ((const half *) (base + qwen4_q6::d))[(threadIdx.y*32 + txi)%64];
#pragma unroll
        for (int i0 = 0; i0 < 64; i0 += 32) {
            const int r = i0 + threadIdx.y*8 + txi/4;
            sc[i0/32] = get_int_b4(base + qwen4_q6::scales, 4*r + txi%4);
        }
    }
};

struct qwen4_down_q6_scaled_planes : qwen4_down_q6_panel {
    __device__ __forceinline__ void fetch(const char * __restrict__ x, int kbx0, int /*stride*/) {
        const char * base = x + qwen4_q6::panel(kbx0);
        const int lane = threadIdx.x%8;
#pragma unroll
        for (int it = 0; it < steps; ++it) {
            const int r = row_index(it);
            ql[it] = ((const int4 *) (base + qwen4_q6::ql))[8*r + lane];
            qh[it] = ((const int4 *) (base + qwen4_q6::qh))[4*r + 2*(lane/4) + lane%2];
        }
        const int r = row_index(lane/2);
        const int2 pair = ((const int2 *) (base + qwen4_q6::scales))[2*r + lane%2];
        sc[0] = pair.x;
        sc[1] = pair.y;
        d = ((const half *) (base + qwen4_q6::d))[r];
    }
};

// Q4_K and Q5_K: the weight words are loaded and stored in 16-byte pieces (the weights start on 16 bytes, see q35moe_exptail_wanted). A lane takes
// 4 consecutive words k = 4*(threadIdx.x % 8) + j of one row; in shared memory the word k is at 16*(k/8) + k%8 (+ 8 for the high half), as in
// ggml_cuda_mmq_load_tiles_q4_K / q5_K. The rows of a warp: it*16 + threadIdx.y*4 + threadIdx.x/8.
template <> struct q35moe_xraw<GGML_TYPE_Q4_K> {
    int4  qs[4];
    int   sc[4];
    half2 dm;
    __device__ __forceinline__ void fetch(const char * __restrict__ x, const int kbx0, const int stride) {
#pragma unroll
        for (int it = 0; it < 4; ++it) {
            const block_q4_K * bxi = (const block_q4_K *) x + kbx0 + (it*16 + threadIdx.y*4 + threadIdx.x/8)*stride;
            qs[it] = ((const int4 *) bxi->qs)[threadIdx.x % 8];
        }
        const block_q4_K * bxi = (const block_q4_K *) x + kbx0 + (threadIdx.y*16 + threadIdx.x/2)*stride;
        const int * scales = (const int *) bxi->scales;
        const int ksc = threadIdx.x % 2;
        sc[0] = scales[((ksc + 0)%2) + ((ksc + 0) != 0)];
        sc[1] = scales[(ksc + 0)/2];
        sc[2] = scales[((ksc + 2)%2) + ((ksc + 2) != 0)];
        sc[3] = scales[(ksc + 2)/2];
        dm = bxi->dm;
    }
    __device__ __forceinline__ void store(int * __restrict__ x_tile) const {
        constexpr int sram_stride = ggml_cuda_mmq_get_sram_stride(GGML_CUDA_MMQ_SRAM_LAYOUT_Q8_1);
        int   * x_qs = (int   *)  x_tile;
        half2 * x_dm = (half2 *) (x_qs + 2*MMQ_TILE_NE_K);
        const int q = threadIdx.x % 8;
#pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int i    = it*16 + threadIdx.y*4 + threadIdx.x/8;
            const int base = i*sram_stride + 16*(q/2) + 4*(q%2);
            int4 lo;
            int4 hi;
            lo.x = (qs[it].x >> 0) & 0x0F0F0F0F;
            lo.y = (qs[it].y >> 0) & 0x0F0F0F0F;
            lo.z = (qs[it].z >> 0) & 0x0F0F0F0F;
            lo.w = (qs[it].w >> 0) & 0x0F0F0F0F;
            hi.x = (qs[it].x >> 4) & 0x0F0F0F0F;
            hi.y = (qs[it].y >> 4) & 0x0F0F0F0F;
            hi.z = (qs[it].z >> 4) & 0x0F0F0F0F;
            hi.w = (qs[it].w >> 4) & 0x0F0F0F0F;
            *(int4 *) (x_qs + base + 0) = lo;
            *(int4 *) (x_qs + base + 8) = hi;
        }
        const int i   = threadIdx.y*16 + threadIdx.x/2;
        const int ksc = threadIdx.x % 2;
        const int sc32 = ((sc[0] >> (4 * ((ksc + 0) & ((ksc + 0)/2)))) & 0x0F0F0F0F) | ((sc[1] >> (2 * ((ksc + 0) % 2))) & 0x30303030);
        const int  m32 = ((sc[2] >> (4 * ((ksc + 2) & ((ksc + 2)/2)))) & 0x0F0F0F0F) | ((sc[3] >> (2 * ((ksc + 2) % 2))) & 0x30303030);
        const uint8_t * sc8 = (const uint8_t *) &sc32;
        const uint8_t *  m8 = (const uint8_t *)  &m32;
        const half2 dmx = dm * make_half2(1.0f, -1.0f);
#pragma unroll
        for (int l = 0; l < int(sizeof(int)); ++l) {
            x_dm[i*sram_stride + sizeof(int)*ksc + l] = dmx*make_half2(sc8[l], m8[l]);
        }
    }
};

template <> struct q35moe_xraw<GGML_TYPE_Q5_K> {
    int4 ql[4];
    int4 qh[4];
    int   sc[4];
    half2 dm;
    __device__ __forceinline__ void fetch(const char * __restrict__ x, const int kbx0, const int stride) {
#pragma unroll
        for (int it = 0; it < 4; ++it) {
            const block_q5_K * bxi = (const block_q5_K *) x + kbx0 + (it*16 + threadIdx.y*4 + threadIdx.x/8)*stride;
            ql[it] = ((const int4 *) bxi->qs)[threadIdx.x % 8];
            qh[it] = ((const int4 *) bxi->qh)[threadIdx.x % 2];
        }
        const block_q5_K * bxi = (const block_q5_K *) x + kbx0 + (threadIdx.y*16 + threadIdx.x/2)*stride;
        const int * scales = (const int *) bxi->scales;
        const int ksc = threadIdx.x % 2;
        sc[0] = scales[((ksc + 0)%2) + ((ksc + 0) != 0)];
        sc[1] = scales[(ksc + 0)/2];
        sc[2] = scales[((ksc + 2)%2) + ((ksc + 2) != 0)];
        sc[3] = scales[(ksc + 2)/2];
        dm = bxi->dm;
    }
    // the word k = 4*q + j of a row: ql, and the qh word k % 8 = 4*(q % 2) + j shifted by 2*(k/8) = 2*(q/2)
    static __device__ __forceinline__ void unpack(const int ql, const int qh, const int q, int & v0, int & v1) {
        const int ql0 = (ql >> 0) & 0x0F0F0F0F;
        const int ql1 = (ql >> 4) & 0x0F0F0F0F;
        const int qh0 = ((qh >> (2 * (q / 2) + 0)) << 4) & 0x10101010;
        const int qh1 = ((qh >> (2 * (q / 2) + 1)) << 4) & 0x10101010;
        v0 = ql0 | qh0;
        v1 = ql1 | qh1;
    }
    __device__ __forceinline__ void store(int * __restrict__ x_tile) const {
        constexpr int sram_stride = ggml_cuda_mmq_get_sram_stride(GGML_CUDA_MMQ_SRAM_LAYOUT_Q8_1);
        int   * x_qs = (int   *)  x_tile;
        half2 * x_dm = (half2 *) (x_qs + MMQ_TILE_NE_K*2);
        const int q = threadIdx.x % 8;
#pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int i    = it*16 + threadIdx.y*4 + threadIdx.x/8;
            const int base = i*sram_stride + 16*(q/2) + 4*(q%2);
            int4 lo;
            int4 hi;
            unpack(ql[it].x, qh[it].x, q, lo.x, hi.x);
            unpack(ql[it].y, qh[it].y, q, lo.y, hi.y);
            unpack(ql[it].z, qh[it].z, q, lo.z, hi.z);
            unpack(ql[it].w, qh[it].w, q, lo.w, hi.w);
            *(int4 *) (x_qs + base + 0) = lo;
            *(int4 *) (x_qs + base + 8) = hi;
        }
        const int i   = threadIdx.y*16 + threadIdx.x/2;
        const int ksc = threadIdx.x % 2;
        const int sc32 = ((sc[0] >> (4 * ((ksc + 0) & ((ksc + 0)/2)))) & 0x0F0F0F0F) | ((sc[1] >> (2 * ((ksc + 0) % 2))) & 0x30303030);
        const int  m32 = ((sc[2] >> (4 * ((ksc + 2) & ((ksc + 2)/2)))) & 0x0F0F0F0F) | ((sc[3] >> (2 * ((ksc + 2) % 2))) & 0x30303030);
        const uint8_t * sc8 = (const uint8_t *) &sc32;
        const uint8_t *  m8 = (const uint8_t *)  &m32;
        const half2 dmx = dm * make_half2(1.0f, -1.0f);
#pragma unroll
        for (int l = 0; l < int(sizeof(int)); ++l) {
            x_dm[i*sram_stride + sizeof(int)*ksc + l] = dmx*make_half2(sc8[l], m8[l]);
        }
    }
};

// qwen35moe.upq8: the write-back of a row tile (64 rows) of the up product, with the statements of q35moe_gluq8.
// The SwiGLU values go to shared memory (xs), then a lane takes 4 rows of a column and 8 lanes take the 32 rows of a Q8_1 group.
// gate: the gate values of these rows, yq: the Q8_1 blocks of the columns of the tile, iqs0: the first of the 64 rows in the block.
constexpr int q35moe_upq8_stride = 66; // words per column in xs; a warp stores 2 rows of 16 columns per step: 32 banks

// lane i of a row of 16 lanes gets the value of lane i ^ mask (row_xmask); all lanes of the row must be active
template <int mask>
static __device__ __forceinline__ int q35moe_upq8_xor(const int x) {
    static_assert(mask > 0 && mask < 16, "row_xmask stays in a row of 16 lanes");
    return __builtin_amdgcn_mov_dpp(x, 0x160 + mask, 0xF, 0xF, true);
}

template <int mask>
static __device__ __forceinline__ float q35moe_upq8_xor(const float x) {
    return __builtin_bit_cast(float, q35moe_upq8_xor<mask>(__builtin_bit_cast(int, x)));
}

template <int W>
static __device__ __forceinline__ void q35moe_upq8_write_back(const float * __restrict__ sum, const int * __restrict__ ids,
        const float * __restrict__ gate, block_q8_1_mmq * __restrict__ yq, float * __restrict__ xs,
        const int iqs0, const int sd, const int useful, const bool d4) {
    typedef tile<16, 16, int, DATA_LAYOUT_J_MAJOR> tile_C; // the layout of the sums, see ggml_cuda_mmq_write_back_mma
    static_assert(tile_C::I == 16 && tile_C::J == 16 && W % 16 == 0, "bad tile");
    constexpr int S = q35moe_upq8_stride;

#pragma unroll
    for (int j0 = 0; j0 < W; j0 += tile_C::J) {
#pragma unroll
        for (int l = 0; l < tile_C::ne; ++l) {
            const int j = j0 + tile_C::get_j(l);
            const int i = threadIdx.y*tile_C::I + tile_C::get_i(l);
            if (j < useful) {
                // the index with which ggml_cuda_mmq_write_back_mma stored the gate values: an int product in both places, it holds while the gate tensor has fewer than 2^31 values
                xs[j*S + i] = ggml_cuda_op_silu_single(gate[ids[j]*sd + i]) * sum[(j0/tile_C::J)*tile_C::ne + l];
            }
        }
    }
    q35moe_lds_barrier();

    // step n: this lane takes rows 4*(u % 16) to 4*(u % 16) + 3 of column u / 16, u = n*128 + thread; a row of 16 lanes takes one column
    const int tid = threadIdx.y*32 + threadIdx.x;
#pragma unroll
    for (int n = 0; n < W/8; ++n) {
        const int u   = n*128 + tid;
        const int j   = u / 16;
        const int iqs = iqs0 + (u % 16)*4;
        // xs has no values of a column past the last one
        if (j >= useful) {
            continue;
        }
        const float * x4 = xs + j*S + (u % 16)*4;

        // the expressions of quantize_mmq_q8_1; the values of the 8 lanes of a group come through DPP moves
        float4 xi;
        xi.x = x4[0];
        xi.y = x4[1];
        xi.z = x4[2];
        xi.w = x4[3];
        float amax = fabsf(xi.x);
        amax = fmaxf(amax, fabsf(xi.y));
        amax = fmaxf(amax, fabsf(xi.z));
        amax = fmaxf(amax, fabsf(xi.w));
        amax = fmaxf(amax, q35moe_upq8_xor<4>(amax));
        amax = fmaxf(amax, q35moe_upq8_xor<2>(amax));
        amax = fmaxf(amax, q35moe_upq8_xor<1>(amax));

        const float d_inv = 127.0f / amax;
        char4 q;
        q.x = roundf(xi.x*d_inv);
        q.y = roundf(xi.y*d_inv);
        q.z = roundf(xi.z*d_inv);
        q.w = roundf(xi.w*d_inv);
        const float d = 1.0f / d_inv;

        int sum_q = int(q.x) + int(q.y) + int(q.z) + int(q.w);
        sum_q += q35moe_upq8_xor<4>(sum_q);
        sum_q += q35moe_upq8_xor<2>(sum_q);
        sum_q += q35moe_upq8_xor<1>(sum_q);

        ((char4 *) yq[j].qs)[iqs/4] = q;
        if (iqs % 32 == 0) {
            if (d4) {
                yq[j].d4[iqs/32] = d;
            } else {
                yq[j].ds4[iqs/32] = make_half2(d, d * float(sum_q));
            }
        }
    }
    // the next k step stores into the same shared memory
    q35moe_lds_barrier();
}

// qwen35moe.actq8: one activation half of a tile (W blocks of 36 words) in registers, loaded from the Q8_1 blocks of the tokens of the columns.
// A thread takes words of one column: 128/W threads per column for W = 16, 32, 64; for W = 48 two threads per column and the last warp loads columns 0 to 15 again.
// With 8 threads per column a thread takes 5 words and shares one word with the next thread. The words go to the places of the stock loader: word w of column j at tile_y[j*36 + w].
template <int W, bool act> struct q35moe_actq8_half {
    static constexpr int tpc = W == 16 ? 8 : W == 32 ? 4 : 2; // threads per column
    static constexpr int nw  = (MMQ_TILE_Y_K + tpc - 1)/tpc;   // words per thread

    int w[nw];

    // the column of the thread and the first of its words in the block
    static __device__ __forceinline__ int column(const int tid) {
        return (tid/tpc) % W;
    }
    static __device__ __forceinline__ int word(const int tid) {
        return (tid % tpc)*MMQ_TILE_Y_K/tpc;
    }

    // b: the block of the token of the column
    __device__ __forceinline__ void fetch(const int * __restrict__ b, const int tid) {
#pragma unroll
        for (int n = 0; n < nw; ++n) {
            w[n] = b[word(tid) + n];
        }
    }

    __device__ __forceinline__ void store(int * __restrict__ tile_y, const int tid) const {
        int * t = tile_y + column(tid)*MMQ_TILE_Y_K;
#pragma unroll
        for (int n = 0; n < nw; ++n) {
            t[word(tid) + n] = w[n];
        }
    }
};

template <int W> struct q35moe_actq8_half<W, false> {};

// Row tiles [row, row + 64*R) of one tile spec, W columns.
// upq8 (qwen35moe.upq8): a row tile goes to the Q8_1 blocks yq with the gate values (q35moe_upq8_write_back), not to dst.
// act (qwen35moe.actq8): y holds the Q8_1 blocks of the tokens, block kb*sy + token*st, not compact rows.
template <ggml_type type, int W, int R, bool upq8, bool act, class Raw = q35moe_xraw<type>>
static __device__ __forceinline__ void q35moe_exptail_body(const char * __restrict__ x, const int * __restrict__ y, const int * __restrict__ ids,
        float * __restrict__ dst, const int xoff, const int sx, const int sy, const int sd, const int imax, const int useful, const int nbk,
        const float * __restrict__ gate, block_q8_1_mmq * __restrict__ yq, const bool d4, const int st) {
#if defined(__HIP_DEVICE_COMPILE__)
    constexpr auto c = ggml_cuda_mmq_get_config(type, W, false, GGML_PREC_Q8);
    static_assert(c.type == type && c.J == W && W % 16 == 0 && W <= q35moe_exptail_width && !c.fallback && !c.stream_k, "bad config");
    static_assert(c.I == 64 && c.nthreads == 128 && ggml_cuda_get_physical_warp_size() == 32 && c.rows_per_warp() == 16 && c.use_mma_data_layout(), "bad tile");
    // a narrow body runs in the shared memory of the launch for 64 columns
    static_assert(ggml_cuda_mmq_get_sram_stride(c.sram_layout) == 76 && MMQ_TILE_Y_K == 36 && sizeof(block_q8_1_mmq) == 144, "bad tile sizes");
    // qwen35moe.upq8: the sums of a row tile fit in the shared memory of the weights
    static_assert(W*q35moe_upq8_stride <= 64*76, "bad tile sizes");
#endif
    constexpr int nthreads = 128;
    constexpr int I        = 64;
    constexpr int sz       = sizeof(block_q8_1_mmq) / sizeof(int);
    constexpr int NY       = GGML_PAD(W*MMQ_TILE_Y_K, nthreads) / nthreads;
    constexpr bool scaled = std::is_base_of_v<qwen4_down_q6_panel, Raw>;
    static_assert(!scaled || (type == GGML_TYPE_Q6_K && !upq8 && !act), "scaled Q6 down only");
    constexpr ggml_cuda_mmq_vec_dot_t vec_dot = scaled ? qwen4_down_q6_panel::dot<W> : ggml_cuda_mmq_get_vec_dot<type, W, false, GGML_PREC_Q8>();
    constexpr ggml_cuda_mmq_write_back_t write_back = ggml_cuda_mmq_get_write_back<type, W, false, GGML_PREC_Q8, false>();

    // same shared memory layout as mul_mat_q_process_tile
    extern __shared__ int data_mul_mat_q[];
    int * tile_y = data_mul_mat_q + W;
    int * tile_x = tile_y + GGML_PAD(W*MMQ_TILE_Y_K, nthreads);

    const int tid = threadIdx.y*32 + threadIdx.x;

    Raw xr;
    int y0r[act ? 1 : NY];
    int y1r[act ? 1 : NY];
    q35moe_actq8_half<W, act> a0;
    q35moe_actq8_half<W, act> a1;
    // qwen35moe.actq8: the blocks of the token of the thread's column; a column past the last one takes the token of the last one, its sums are not stored. The offset is an int product, it holds while the blocks of all tokens have fewer than 2^31 words (3.7 million tokens of 16 blocks)
    const int * ya = y;
    if constexpr (act) {
        ya = y + (ids[min(q35moe_actq8_half<W, act>::column(tid), useful - 1)] >> q35moe_exptail_n_used_log2)*st*sz;
    }
    xr.fetch(x, xoff, sx);
    if constexpr (act) {
        a0.fetch(ya, tid);
        a1.fetch(ya + sy*sz, tid);
    } else {
#pragma unroll
        for (int l0 = 0; l0 < W*MMQ_TILE_Y_K; l0 += nthreads) {
            y0r[l0/nthreads] = y[l0 + tid];
        }
#pragma unroll
        for (int l0 = 0; l0 < W*MMQ_TILE_Y_K; l0 += nthreads) {
            y1r[l0/nthreads] = y[sy*sz + l0 + tid];
        }
    }

    float sum[W*I/nthreads] = {0.0f};
    const int nstep = R*nbk;
    for (int s = 0; s < nstep; ++s) {
        const int r   = s / nbk;
        const int kb0 = s - r*nbk;
        xr.store(tile_x);
        if constexpr (act) {
            a0.store(tile_y, tid);
        } else {
#pragma unroll
            for (int l0 = 0; l0 < W*MMQ_TILE_Y_K; l0 += nthreads) {
                tile_y[l0 + tid] = y0r[l0/nthreads];
            }
        }
        const int rn  = (s + 1) / nbk;
        const int kbn = (s + 1) - rn*nbk;
        if (s + 1 < nstep) {
            xr.fetch(x, xoff + rn*I*sx + kbn, sx);
            if constexpr (act) {
                a0.fetch(ya + sy*(kbn*2)*sz, tid);
            } else {
                const int * by0 = y + sy*(kbn*2)*sz;
#pragma unroll
                for (int l0 = 0; l0 < W*MMQ_TILE_Y_K; l0 += nthreads) {
                    y0r[l0/nthreads] = by0[l0 + tid];
                }
            }
        }
        q35moe_lds_barrier();
        vec_dot(tile_x, tile_y, sum, 0);
        q35moe_lds_barrier();
        if constexpr (act) {
            a1.store(tile_y, tid);
        } else {
#pragma unroll
            for (int l0 = 0; l0 < W*MMQ_TILE_Y_K; l0 += nthreads) {
                tile_y[l0 + tid] = y1r[l0/nthreads];
            }
        }
        if (s + 1 < nstep) {
            if constexpr (act) {
                a1.fetch(ya + sy*((kbn*2)*sz + sz), tid);
            } else {
                const int * by1 = y + sy*((kbn*2)*sz + sz);
#pragma unroll
                for (int l0 = 0; l0 < W*MMQ_TILE_Y_K; l0 += nthreads) {
                    y1r[l0/nthreads] = by1[l0 + tid];
                }
            }
        }
        q35moe_lds_barrier();
        vec_dot(tile_x, tile_y, sum, MMQ_TILE_NE_K);
        q35moe_lds_barrier();
        if (kb0 == nbk - 1) {
            if constexpr (upq8) {
                q35moe_upq8_write_back<W>(sum, ids, gate + r*I, yq, (float *) tile_x, r*I, sd, useful, d4);
            } else {
                write_back(sum, ids, dst + r*I, nullptr, sd, imax - r*I, useful, GGML_GLU_OP_SWIGLU, 0.0f, nullptr, nullptr);
            }
#pragma unroll
            for (int l = 0; l < W*I/nthreads; ++l) {
                sum[l] = 0.0f;
            }
        }
    }
}

// Grid: blocks of q35moe_exptail_rows row tiles times the tile specs of mm_ids_helper for a tile width of 64, like mul_mat_q for MoE on HIP.
template <ggml_type type, class Raw>
static __device__ __forceinline__ void q35moe_exptail_product(const char * __restrict__ x, const int * __restrict__ y,
        const int * __restrict__ ids, const ggml_cuda_mm_id_tile_spec * __restrict__ specs, float * __restrict__ dst,
        int sx, int sex, int sy, int sd, int nrow, int nbk) {
    constexpr int R = q35moe_exptail_rows;
    const ggml_cuda_mm_id_tile_spec spec = specs[blockIdx.y];
    const int useful = spec.col_high - spec.col_low;
    if (useful == 0) {
        return;
    }
    const int row  = int(blockIdx.x)*64*R;
    const int xoff = spec.expert*sex + row*sx;
    const int imax = nrow - row - 1;
    y   += spec.col_low*(sizeof(block_q8_1_mmq)/sizeof(int));
    dst += row;

    extern __shared__ int data_mul_mat_q[];
    const int j = threadIdx.y*32 + threadIdx.x;
    if (j < useful) {
        data_mul_mat_q[j] = ids[spec.col_low + j];
    }
    q35moe_lds_barrier();

    if (useful <= 16) {
        q35moe_exptail_body<type, 16, R, false, false, Raw>(x, y, data_mul_mat_q, dst, xoff, sx, sy, sd, imax, useful, nbk, nullptr, nullptr, false, 0);
    } else if (useful <= 32) {
        q35moe_exptail_body<type, 32, R, false, false, Raw>(x, y, data_mul_mat_q, dst, xoff, sx, sy, sd, imax, useful, nbk, nullptr, nullptr, false, 0);
    } else if (useful <= 48) {
        q35moe_exptail_body<type, 48, R, false, false, Raw>(x, y, data_mul_mat_q, dst, xoff, sx, sy, sd, imax, useful, nbk, nullptr, nullptr, false, 0);
    } else {
        q35moe_exptail_body<type, 64, R, false, false, Raw>(x, y, data_mul_mat_q, dst, xoff, sx, sy, sd, imax, useful, nbk, nullptr, nullptr, false, 0);
    }
}

template <ggml_type type>
__launch_bounds__(128, 1)
static __global__ void q35moe_exptail(const char * __restrict__ x, const int * __restrict__ y,
        const int * __restrict__ ids, const ggml_cuda_mm_id_tile_spec * __restrict__ specs, float * __restrict__ dst,
        int sx, int sex, int sy, int sd, int nrow, int nbk) {
    q35moe_exptail_product<type, q35moe_xraw<type>>(x, y, ids, specs, dst, sx, sex, sy, sd, nrow, nbk);
}

__launch_bounds__(128, 1)
static __global__ void qwen4_down_q6(const char * __restrict__ x, const int * __restrict__ y,
        const int * __restrict__ ids, const ggml_cuda_mm_id_tile_spec * __restrict__ specs, float * __restrict__ dst,
        int sx, int sex, int sy, int sd, int nrow, int nbk) {
    q35moe_exptail_product<GGML_TYPE_Q6_K, qwen4_down_q6_panel>(x, y, ids, specs, dst, sx, sex, sy, sd, nrow, nbk);
}

template <class Raw>
__launch_bounds__(128, 1)
static __global__ void qwen4_down_q6_resident(const char * __restrict__ x, const int * __restrict__ y,
        const int * __restrict__ ids, const ggml_cuda_mm_id_tile_spec * __restrict__ specs, float * __restrict__ dst,
        int sx, int sex, int sy, int sd, int nrow, int nbk) {
    q35moe_exptail_product<GGML_TYPE_Q6_K, Raw>(x, y, ids, specs, dst, sx, sex, sy, sd, nrow, nbk);
}

// qwen35moe.upq8: the weight types of the up product that have a kernel.
// A Q6_K kernel would take all 256 vector registers of a thread, and its up product would gain nothing.
static constexpr bool q35moe_upq8_type(const ggml_type type) {
    return type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K;
}

// qwen35moe.upq8: q35moe_exptail for the up product when only the down product reads SwiGLU(gate, up).
// gate: the gate product of the same ids, in the layout of dst.
// vy: the Q8_1 copy of the SwiGLU values in the column order of this product (block k_block*sy + column), d4: its layout has no sums.
template <ggml_type type>
__launch_bounds__(128, 1)
static __global__ void q35moe_exptail_upq8(const char * __restrict__ x, const int * __restrict__ y,
        const int * __restrict__ ids, const ggml_cuda_mm_id_tile_spec * __restrict__ specs, const float * __restrict__ gate, void * __restrict__ vy,
        int sx, int sex, int sy, int sd, int nrow, int nbk, bool d4) {
    constexpr int R = q35moe_exptail_rows;
    static_assert(q35moe_upq8_type(type), "no kernel for this weight type");
    static_assert(64*R == QK8_1_MMQ, "a block must make whole Q8_1 blocks");
    const ggml_cuda_mm_id_tile_spec spec = specs[blockIdx.y];
    const int useful = spec.col_high - spec.col_low;
    if (useful == 0) {
        return;
    }
    const int row  = int(blockIdx.x)*64*R;
    const int xoff = spec.expert*sex + row*sx;
    const int imax = nrow - row - 1;
    y    += spec.col_low*(sizeof(block_q8_1_mmq)/sizeof(int));
    gate += row;
    block_q8_1_mmq * yq = (block_q8_1_mmq *) vy + int64_t(blockIdx.x)*sy + spec.col_low;

    extern __shared__ int data_mul_mat_q[];
    const int j = threadIdx.y*32 + threadIdx.x;
    if (j < useful) {
        data_mul_mat_q[j] = ids[spec.col_low + j];
    }
    q35moe_lds_barrier();

    if (useful <= 16) {
        q35moe_exptail_body<type, 16, R, true, false>(x, y, data_mul_mat_q, nullptr, xoff, sx, sy, sd, imax, useful, nbk, gate, yq, d4, 0);
    } else if (useful <= 32) {
        q35moe_exptail_body<type, 32, R, true, false>(x, y, data_mul_mat_q, nullptr, xoff, sx, sy, sd, imax, useful, nbk, gate, yq, d4, 0);
    } else if (useful <= 48) {
        q35moe_exptail_body<type, 48, R, true, false>(x, y, data_mul_mat_q, nullptr, xoff, sx, sy, sd, imax, useful, nbk, gate, yq, d4, 0);
    } else {
        q35moe_exptail_body<type, 64, R, true, false>(x, y, data_mul_mat_q, nullptr, xoff, sx, sy, sd, imax, useful, nbk, gate, yq, d4, 0);
    }
}

// qwen35moe.actq8: q35moe_exptail (upq8 false: dst) or q35moe_exptail_upq8 (true: gate, vy, d4) for a gate or up product whose activations are the Q8_1 blocks of the tokens.
// ya: block kb*sy + token*st holds values 128*kb to 128*kb + 127 of the token; the token of column j is ids[j] / q35moe_exptail_n_used. sq: columns of vy.
template <ggml_type type, bool upq8>
__launch_bounds__(128, 1)
static __global__ void q35moe_exptail_act(const char * __restrict__ x, const int * __restrict__ ya,
        const int * __restrict__ ids, const ggml_cuda_mm_id_tile_spec * __restrict__ specs, float * __restrict__ dst, const float * __restrict__ gate,
        void * __restrict__ vy, int sx, int sex, int sy, int st, int sd, int sq, int nrow, int nbk, bool d4) {
    constexpr int R = q35moe_exptail_rows;
    // the blocks of the tokens have sums (q35moe_actq8_take), and the up product has the weight types of qwen35moe.upq8
    static_assert(type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K, "no kernel for this weight type");
    static_assert(!upq8 || q35moe_upq8_type(type), "no kernel for this weight type");
    static_assert(64*R == QK8_1_MMQ, "a block must make whole Q8_1 blocks");
    const ggml_cuda_mm_id_tile_spec spec = specs[blockIdx.y];
    const int useful = spec.col_high - spec.col_low;
    if (useful == 0) {
        return;
    }
    const int row  = int(blockIdx.x)*64*R;
    const int xoff = spec.expert*sex + row*sx;
    const int imax = nrow - row - 1;
    block_q8_1_mmq * yq = nullptr;
    if constexpr (upq8) {
        gate += row;
        yq    = (block_q8_1_mmq *) vy + int64_t(blockIdx.x)*sq + spec.col_low;
    } else {
        dst += row;
    }

    extern __shared__ int data_mul_mat_q[];
    const int j = threadIdx.y*32 + threadIdx.x;
    if (j < useful) {
        data_mul_mat_q[j] = ids[spec.col_low + j];
    }
    q35moe_lds_barrier();

    if (useful <= 16) {
        q35moe_exptail_body<type, 16, R, upq8, true>(x, ya, data_mul_mat_q, dst, xoff, sx, sy, sd, imax, useful, nbk, gate, yq, d4, st);
    } else if (useful <= 32) {
        q35moe_exptail_body<type, 32, R, upq8, true>(x, ya, data_mul_mat_q, dst, xoff, sx, sy, sd, imax, useful, nbk, gate, yq, d4, st);
    } else if (useful <= 48) {
        q35moe_exptail_body<type, 48, R, upq8, true>(x, ya, data_mul_mat_q, dst, xoff, sx, sy, sd, imax, useful, nbk, gate, yq, d4, st);
    } else {
        q35moe_exptail_body<type, 64, R, upq8, true>(x, ya, data_mul_mat_q, dst, xoff, sx, sy, sd, imax, useful, nbk, gate, yq, d4, st);
    }
}

// Stage one K128 half for all 128 rows. Both halves use the same scale header and Q5 high bits.
constexpr int qwen4_q45_rows_stride = 36;
constexpr int qwen4_q45_rows_words = 128*(qwen4_q45_rows_stride + 4);
constexpr size_t qwen4_q45_rows_shared = sizeof(int)*(80*(1 + MMQ_TILE_Y_K) + qwen4_q45_rows_words);
static_assert(qwen4_q45_rows_shared == 32320 && sizeof(block_q8_1_mmq) == 9*sizeof(int4), "Q4/Q5 pair LDS");
static_assert(qwen4_q45_rows_words >= 2*32*q35moe_upq8_stride, "Q4/Q5 rows LDS");

// Let eight lanes write eight rows to separate LDS banks. Keep the row headers in order.
static __device__ __forceinline__ int qwen4_q45_quant_lane(int t) {
    return (t & ~15) + 2*(t%8) + (t/8)%2;
}

// Swap adjacent scale words in alternate groups of eight Gate and Up columns.
static __device__ __forceinline__ int qwen4_q45_scale_word(int col, int u) {
    return u ^ ((col/8)%2);
}

template <ggml_type type>
struct qwen4_q45_rows_panel {
    static_assert(type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K, "Q4/Q5 experts only");
    using block = std::conditional_t<type == GGML_TYPE_Q4_K, block_q4_K, block_q5_K>;
    int4 ql[2];
    int4 qh;
    int4 header;

    __device__ __forceinline__ void fetch(const char * __restrict__ x, int sx, int t, int step) {
        const block * b = (const block *) x + step/2;
        const int lane = qwen4_q45_quant_lane(t);
        const block * row = b + (lane/2)*sx;
        if (step%2 == 0) {
            if (t < 128) {
                __builtin_memcpy(&header, b + t*sx, sizeof(header));
            }
            if constexpr (type == GGML_TYPE_Q5_K) {
                qh = ((const int4 *) row->qh)[lane%2];
            }
        }
        const int q = 4*(step%2) + lane%2;
        ql[0] = ((const int4 *) row->qs)[q];
        ql[1] = ((const int4 *) row->qs)[q + 2];
    }

    __device__ __forceinline__ void store(int * __restrict__ x, int t, int step) const {
        const int h = step%2;
        unsigned int high[4];
        if constexpr (type == GGML_TYPE_Q5_K) {
            __builtin_memcpy(high, &qh, sizeof(high));
        }
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            unsigned int low[4], lo[4], hi[4];
            __builtin_memcpy(low, &ql[i], sizeof(low));
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                lo[k] = low[k] & 0x0f0f0f0fu;
                hi[k] = (low[k] >> 4) & 0x0f0f0f0fu;
                if constexpr (type == GGML_TYPE_Q5_K) {
                    const unsigned int bits = high[k] >> (4*h + 2*i);
                    lo[k] |= (bits << 4) & 0x10101010u;
                    hi[k] |= (bits << 3) & 0x10101010u;
                }
            }
            const int lane = qwen4_q45_quant_lane(t);
            int * dst = (int *) __builtin_assume_aligned(x + (lane/2)*qwen4_q45_rows_stride + 16*i + 4*(lane%2), 16);
            __builtin_memcpy(dst, lo, sizeof(lo));
            __builtin_memcpy(dst + 8, hi, sizeof(hi));
        }
        if (t < 128) {
            const int scales[] = { header.y, header.z, header.w };
            const unsigned int sc = unpack_scales_q45_K(scales, h);
            const unsigned int mn = unpack_scales_q45_K(scales, h + 2);
            half2 dm;
            __builtin_memcpy(&dm, &header.x, sizeof(dm));
            const half2 dmx = dm * make_half2(1.0f, -1.0f);
            half2 * out = (half2 *) (x + 128*qwen4_q45_rows_stride);
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const int index = 128*u + 16*(t/16) + 8*(t%2) + (t%16)/2;
                out[index] = dmx*make_half2((uint8_t) (sc >> (8*u)), (uint8_t) (mn >> (8*u)));
            }
        }
    }
};

template <int W, bool compact>
static __device__ __forceinline__ void qwen4_q45_rows_dot(const int * __restrict__ x, const int * __restrict__ y, float * __restrict__ sum, int wave, const int * seed) {
#if defined(AMD_WMMA_256B_AVAILABLE)
    using namespace ggml_cuda_mma;
    using input = tile<16, 8, int, get_input_data_layout()>;
    using result = tile<16, 16, int, DATA_LAYOUT_J_MAJOR>;
    static_assert(result::ne == 8 && QI8_1 == 8 && MMQ_TILE_Y_K == 36, "Q4/Q5 WMMA layout");
    constexpr int stride = qwen4_q45_rows_stride;
    const half2 * scales = (const half2 *) (x + 128*stride) + wave*16 + (threadIdx.x/16)*8;
#pragma unroll 1
    for (int u = 0; u < 4; ++u) {
        input a;
        load_ldmatrix(a, x + wave*16*stride + u*8, stride);
        half2 dm[8];
        __builtin_memcpy(dm, __builtin_assume_aligned(scales + 128*u, 16), sizeof(dm));
#pragma unroll
        for (int j = 0; j < W; j += 16) {
            input b;
            load_ldmatrix(b, y + j*MMQ_TILE_Y_K + 4 + u*8, MMQ_TILE_Y_K);
            const int word = compact ? u : qwen4_q45_scale_word(result::get_j(0), u);
            const float2 ds = __half22float2(((const half2 *) y)[(j + result::get_j(0))*MMQ_TILE_Y_K + word]);
            result c;
            if (seed) {
#pragma unroll
                for (int l = 0; l < result::ne; ++l) {
                    c.x[l] = seed[l];
                }
            }
            mma(c, a, b);
#pragma unroll
            for (int l = 0; l < result::ne; ++l) {
                const float2 pair = __half22float2(dm[l]);
                sum[j/16*result::ne + l] += pair.x*ds.x*c.x[l];
                sum[j/16*result::ne + l] += pair.y*ds.y;
            }
        }
    }
#else
    NO_DEVICE_CODE;
#endif
}

template <ggml_type type, int W, bool upq8, bool compact>
static __device__ __forceinline__ void qwen4_q45_rows_body(const char * __restrict__ x, const int * __restrict__ ya,
        int * __restrict__ ids, float * __restrict__ dst, const float * __restrict__ gate, block_q8_1_mmq * __restrict__ yq,
        int sx, int st, int sd, int useful, bool d4, int sy) {
    const int wave = threadIdx.z*4 + threadIdx.y;
    const int tid = 32*wave + threadIdx.x;
    // Three lanes copy nine int4 vectors for each column of the 80-column panel.
    static_assert(W == 16 || W == 32 || W == 48 || W == 64 || W == 80);
    constexpr int capacity = W == 80 ? 80 : 64;
    constexpr int lanes = W == 80 ? 3 : 4;
    const int j = tid/lanes;
    const int p = tid%lanes;
    const int col = min(j, useful - 1);
    const int block = compact ? col : (ids[col] >> q35moe_exptail_n_used_log2)*st;
    const int * base = ya + block*MMQ_TILE_Y_K;
    int * tile_y = ids + capacity;
    int * tile_x = tile_y + capacity*MMQ_TILE_Y_K;
    int ds;
    int4 y0, y1, y2;
    auto fetch_y = [&](int step) {
        if (j < W) {
            const int * b = base + step*(compact ? sy : 1)*MMQ_TILE_Y_K;
            if constexpr (W == 80) {
                const int4 * v = (const int4 *) b + 3*p;
                y0 = v[0];
                y1 = v[1];
                y2 = v[2];
            } else {
                ds = b[p];
                y0 = ((const int4 *) (b + 4))[2*p];
                y1 = ((const int4 *) (b + 4))[2*p + 1];
            }
        }
    };
    qwen4_q45_rows_panel<type> raw;
    raw.fetch(x, sx, tid, 0);
    fetch_y(0);
    int seed[8] = {};
    if constexpr (!compact) {
        // Keep one zero accumulator in VGPRs across K steps.
#pragma unroll
        for (int l = 0; l < 8; ++l) {
            asm volatile("" : "+v"(seed[l]));
        }
    }
    float sum[W/2] = {};
#pragma unroll 1
    for (int step = 0; step < st; ++step) {
        raw.store(tile_x, tid, step);
        if (j < W) {
            if constexpr (W == 80) {
                int4 * v = (int4 *) tile_y + 3*tid;
                // Only the first lane of each column carries its four scale words.
                if constexpr (!compact) {
                    v[0] = p == 0 && (j & 8) ? make_int4(y0.y, y0.x, y0.w, y0.z) : y0;
                } else {
                    v[0] = y0;
                }
                v[1] = y1;
                v[2] = y2;
            } else {
                int * b = tile_y + j*MMQ_TILE_Y_K;
                b[compact ? p : qwen4_q45_scale_word(j, p)] = ds;
                ((int4 *) (b + 4))[2*p] = y0;
                ((int4 *) (b + 4))[2*p + 1] = y1;
            }
        }
        if (step + 1 < st) {
            raw.fetch(x, sx, tid, step + 1);
            fetch_y(step + 1);
        }
        q35moe_lds_barrier();
        qwen4_q45_rows_dot<W, compact>(tile_x, tile_y, sum, wave, compact ? nullptr : seed);
        q35moe_lds_barrier();
    }
    const int first = 64*threadIdx.z;
    if constexpr (upq8) {
        // The two 64-row writers reuse separate slabs of the retired X panel. Both groups take every barrier.
        float * xs = (float *) tile_x + threadIdx.z*32*q35moe_upq8_stride;
        if constexpr (W == 80) {
            q35moe_upq8_write_back<32>(sum, ids, gate + first, yq, xs, first, sd, 32, d4);
            q35moe_upq8_write_back<32>(sum + 16, ids + 32, gate + first, yq + 32, xs, first, sd, 32, d4);
            q35moe_upq8_write_back<16>(sum + 32, ids + 64, gate + first, yq + 64, xs, first, sd, useful - 64, d4);
        } else {
            q35moe_upq8_write_back<(W < 32 ? W : 32)>(sum, ids, gate + first, yq, xs, first, sd, min(32, useful), d4);
            if constexpr (W > 32) {
                q35moe_upq8_write_back<W - 32>(sum + 16, ids + 32, gate + first, yq + 32, xs, first, sd, useful - 32, d4);
            }
        }
    } else {
        constexpr auto write_back = ggml_cuda_mmq_get_write_back<type, (W == 80 ? 64 : W), false, GGML_PREC_Q8, false>();
        write_back(sum, ids, dst + first, nullptr, sd, 63, W == 80 ? 64 : useful, GGML_GLU_OP_SWIGLU, 0.0f, nullptr, nullptr);
        if constexpr (W == 80) {
            constexpr auto tail = ggml_cuda_mmq_get_write_back<type, 16, false, GGML_PREC_Q8, false>();
            tail(sum + 32, ids + 64, dst + first, nullptr, sd, 63, useful - 64, GGML_GLU_OP_SWIGLU, 0.0f, nullptr, nullptr);
        }
    }
}

template <ggml_type type, bool upq8, bool compact = false>
__launch_bounds__(256, 6)
static __global__ void qwen4_q45_rows(const char * __restrict__ x, const int * __restrict__ ya,
        const int * __restrict__ ids, const ggml_cuda_mm_id_tile_spec * __restrict__ specs, float * __restrict__ dst,
        const float * __restrict__ gate, void * __restrict__ vy, int sx, int sex, int st, int sd, int sq, bool d4) {
    static_assert(q35moe_exptail_rows == 2 && QK8_1_MMQ == 128 && q35moe_exptail_width == 64, "Q4/Q5 rows shape");
    static_assert(!compact || (!upq8 && type == GGML_TYPE_Q5_K));
    const auto spec = qwen4_moe::q45_tile(specs, gridDim.y, blockIdx.y);
    const int useful = spec.col_high - spec.col_low;
    if (!useful) {
        return;
    }
    if constexpr (compact) {
        ya += spec.col_low*MMQ_TILE_Y_K;
    }
    const int row = 128*blockIdx.x;
    x += (spec.expert*sex + row*sx)*sizeof(typename qwen4_q45_rows_panel<type>::block);
    block_q8_1_mmq * yq = nullptr;
    if constexpr (upq8) {
        gate += row;
        yq = (block_q8_1_mmq *) vy + int64_t(blockIdx.x)*sq + spec.col_low;
    } else {
        dst += row;
    }
    extern __shared__ int data_mul_mat_q[];
    const int tid = (threadIdx.z*4 + threadIdx.y)*32 + threadIdx.x;
    if (tid < useful) {
        data_mul_mat_q[tid] = ids[spec.col_low + tid];
    }
    q35moe_lds_barrier();
    if (useful <= 16) {
        qwen4_q45_rows_body<type, 16, upq8, compact>(x, ya, data_mul_mat_q, dst, gate, yq, sx, st, sd, useful, d4, sq);
    } else if (useful <= 32) {
        qwen4_q45_rows_body<type, 32, upq8, compact>(x, ya, data_mul_mat_q, dst, gate, yq, sx, st, sd, useful, d4, sq);
    } else if (useful <= 48) {
        qwen4_q45_rows_body<type, 48, upq8, compact>(x, ya, data_mul_mat_q, dst, gate, yq, sx, st, sd, useful, d4, sq);
    } else if (useful <= 64) {
        qwen4_q45_rows_body<type, 64, upq8, compact>(x, ya, data_mul_mat_q, dst, gate, yq, sx, st, sd, useful, d4, sq);
    } else {
        qwen4_q45_rows_body<type, 80, upq8, compact>(x, ya, data_mul_mat_q, dst, gate, yq, sx, st, sd, useful, d4, sq);
    }
}

// the expert tensors of the architecture: [n_in, n_out, 256 experts]
static bool q35moe_exptail_weight(const ggml_tensor * w) {
    const auto ends_with = [w](const char * suffix) {
        const size_t n = strlen(w->name), m = strlen(suffix);
        return n >= m && strcmp(w->name + n - m, suffix) == 0;
    };
    if (w->type != GGML_TYPE_Q4_K && w->type != GGML_TYPE_Q5_K && w->type != GGML_TYPE_Q6_K) {
        return false;
    }
    if (w->view_src || !ggml_is_contiguous(w) || w->ne[2] != 256 || w->ne[3] != 1) {
        return false;
    }
    if (w->ne[0] == 2048 && w->ne[1] == 512) {
        return ends_with(".ffn_gate_exps.weight") || ends_with(".ffn_up_exps.weight");
    }
    return w->ne[0] == 512 && w->ne[1] == 2048 && ends_with(".ffn_down_exps.weight");
}

// True if the product takes the kernel; the caller then asks mm_ids_helper for tile specs of q35moe_exptail_width columns.
static bool q35moe_exptail_wanted(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, const ggml_tensor * dst,
        const int cc, const int warp_size, const bool fallback, const ggml_prec prec_src1, const bool has_fusion) {
    if (!q35moe_exptail_enabled() || cc != GGML_CUDA_CC_OFFSET_AMD + 0x1103 || warp_size != 32 || has_fusion || fallback || prec_src1 != GGML_PREC_Q8) {
        return false;
    }
    // gate and up read one activation per token, down reads one per used expert
    if (!q35moe_exptail_weight(src0) || dst->op != GGML_OP_MUL_MAT_ID || dst->src[0] != src0 || dst->src[1] != src1 || dst->src[2] != ids ||
            !ggml_is_contiguous(dst) || ids->ne[0] != q35moe_exptail_n_used || src1->ne[0] != src0->ne[0] || src1->ne[1] != (src0->ne[0] == 2048 ? 1 : q35moe_exptail_n_used)) {
        return false;
    }
    // whole blocks of row tiles (the weights have 512 or 2048 rows); Q4_K and Q5_K blocks (144 and 176 bytes) keep qs and qh on 16 bytes if the weights
    // start on 16 bytes
    if (src0->ne[1] % (64*q35moe_exptail_rows) != 0 || ((src0->type == GGML_TYPE_Q4_K || src0->type == GGML_TYPE_Q5_K) && (uintptr_t) src0->data % 16 != 0)) {
        return false;
    }
    for (int J = 16; J <= q35moe_exptail_width; J += 16) {
        const ggml_cuda_mmq_config config = ggml_cuda_mmq_get_config(src0->type, J, false, cc, prec_src1);
        if (config.type != src0->type || config.I != 64 || config.nthreads != 128 || config.stream_k) {
            return false;
        }
    }
    return true;
}

// qwen35moe.actq8: true if the gate or up product dst of the routed experts (one activation per token) may read the Q8_1 blocks that the norm kernel wrote for the rows of src1 (q35moe_actq8_keep in q35moe-pfq8.cuh).
// The copy has blocks with sums (Q4_K and Q5_K weights) and is the copy of the bytes of src1: same memory, rows of whole blocks, not written since.
static bool q35moe_actq8_take(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst) {
    ggml_cuda_actq8 & aq = ctx.q35moe_actq8;
    if (!aq.valid || !ggml_kperf_on(GGML_KPERF_QWEN35MOE_ACTQ8) ||
            ctx.qshare.captured || ctx.qshare.node != dst || ctx.curr_stream_no != 0 ||
            mmq_get_q8_1_ds_layout(src0->type) != MMQ_Q8_1_DS_LAYOUT_DS4) {
        return false;
    }
    if (src1->type != GGML_TYPE_F32 || (const char *) src1->data != aq.lo || !ggml_is_contiguous(src1) || src1->ne[0] % QK8_1_MMQ != 0 ||
            src1->ne[1] != 1 || src1->ne[2] != aq.n_tokens || src1->ne[3] != 1 || (const char *) src1->data + ggml_nbytes(src1) != aq.hi) {
        return false;
    }
    aq.n_taken_graph++;
    if (ggml_kperf_trace(GGML_KPERF_QWEN35MOE_ACTQ8)) {
        GGML_LOG_INFO("Q35MOE_ACTQ8_HIT product %s type=%s tokens=%lld\n", dst->name, ggml_type_name(src0->type), (long long) src1->ne[2]);
    }
    return true;
}

// args are the ones of mul_mat_q for tile specs of q35moe_exptail_width columns
// vy (qwen35moe.upq8): the product is the up product and writes the Q8_1 copy vy, not dst; gate, vy and d4 as in q35moe_exptail_upq8
// ya (qwen35moe.actq8): the activations are the Q8_1 blocks of the tokens, the ncols_x/128 blocks of a token in a row, not the compact rows args.y
static void q35moe_exptail_launch(const mmq_args & args, const int cc, const ggml_prec prec_src1, cudaStream_t stream,
        const float * gate = nullptr, void * vy = nullptr, const bool d4 = false, const int * ya = nullptr, bool down_q6 = false, bool resident_q6 = false) {
    GGML_ASSERT(args.J_best == q35moe_exptail_width && args.nchannels_y == 1 && args.nsamples_y == 1 && args.nrows_x % (64*q35moe_exptail_rows) == 0);
    // q35moe_exptail_wanted checked it: the Q4_K and Q5_K kernels read the weights in 16-byte words
    GGML_ASSERT((args.type_x != GGML_TYPE_Q4_K && args.type_x != GGML_TYPE_Q5_K) || (uintptr_t) args.x % 16 == 0);
    const dim3   grid(args.nrows_x/(64*q35moe_exptail_rows), args.ntj);
    const dim3   block(32, 4);
    const size_t bytes = down_q6 ? qwen4_down_q6_panel::shared : mmq_get_nbytes_shared(ggml_cuda_mmq_get_config(args.type_x, args.J_best, false, cc, prec_src1), cc);
    if (ggml_kperf_trace(GGML_KPERF_QWEN35MOE_EXPTAIL)) {
        GGML_LOG_INFO("Q35MOE_EXPTAIL_HIT type=%s rows=%lld k=%lld cols=%lld\n", ggml_type_name(args.type_x),
            (long long) args.nrows_x, (long long) args.ncols_x, (long long) args.ncols_y);
    }
    const int nbk = args.ncols_x/ggml_blck_size(args.type_x);
    if (ya != nullptr) {
        GGML_ASSERT(args.type_x == GGML_TYPE_Q4_K || args.type_x == GGML_TYPE_Q5_K);
        const int st = args.ncols_x/QK8_1_MMQ;
        if (vy != nullptr) {
            // q35moe_upq8_site checked the type
            GGML_ASSERT(q35moe_upq8_type(args.type_x));
            const auto kernel = args.type_x == GGML_TYPE_Q4_K ? q35moe_exptail_act<GGML_TYPE_Q4_K, true> : q35moe_exptail_act<GGML_TYPE_Q5_K, true>;
            kernel<<<grid, block, bytes, stream>>>(args.x, ya, args.ids_dst, args.tile_spec, nullptr, gate, vy,
                args.stride_row_x, args.stride_channel_x, 1, st, args.nrows_dst, args.ncols_y, args.nrows_x, nbk, d4);
        } else {
            const auto kernel = args.type_x == GGML_TYPE_Q4_K ? q35moe_exptail_act<GGML_TYPE_Q4_K, false> : q35moe_exptail_act<GGML_TYPE_Q5_K, false>;
            kernel<<<grid, block, bytes, stream>>>(args.x, ya, args.ids_dst, args.tile_spec, args.dst, nullptr, nullptr,
                args.stride_row_x, args.stride_channel_x, 1, st, args.nrows_dst, args.ncols_y, args.nrows_x, nbk, false);
        }
    } else if (vy != nullptr) {
        // one case per type of q35moe_upq8_type (the kernel has a static_assert on it); q35moe_upq8_site refused every other type
        decltype(&q35moe_exptail_upq8<GGML_TYPE_Q4_K>) kernel = nullptr;
        switch (args.type_x) {
            case GGML_TYPE_Q4_K: kernel = q35moe_exptail_upq8<GGML_TYPE_Q4_K>; break;
            case GGML_TYPE_Q5_K: kernel = q35moe_exptail_upq8<GGML_TYPE_Q5_K>; break;
            default: GGML_ABORT("fatal error");
        }
        kernel<<<grid, block, bytes, stream>>>(args.x, args.y, args.ids_dst, args.tile_spec, gate, vy,
            args.stride_row_x, args.stride_channel_x, args.ncols_y, args.nrows_dst, args.nrows_x, nbk, d4);
    } else {
        decltype(&q35moe_exptail<GGML_TYPE_Q4_K>) kernel = nullptr;
        switch (args.type_x) {
            case GGML_TYPE_Q4_K: kernel = q35moe_exptail<GGML_TYPE_Q4_K>; break;
            case GGML_TYPE_Q5_K: kernel = q35moe_exptail<GGML_TYPE_Q5_K>; break;
            case GGML_TYPE_Q6_K:
                if (resident_q6) {
                    kernel = down_q6 ? qwen4_down_q6_resident<qwen4_down_q6_scaled_planes> : qwen4_down_q6_resident<qwen4_down_q6_planes>;
                } else {
                    kernel = down_q6 ? qwen4_down_q6 : q35moe_exptail<GGML_TYPE_Q6_K>;
                }
                break;
            default: GGML_ABORT("fatal error");
        }
        kernel<<<grid, block, bytes, stream>>>(args.x, args.y, args.ids_dst, args.tile_spec, args.dst,
            args.stride_row_x, args.stride_channel_x, args.ncols_y, args.nrows_dst, args.nrows_x, nbk);
    }
    CUDA_CHECK(cudaGetLastError());
}

// qwen35moe.mmids: the column lists of the exptail products (ids_src1, ids_dst and tile specs) made with the results of mm_ids_helper.
// mm_ids_helper walks the tokens of an expert with one warp (4 tokens per step, 256 steps for a ubatch of 1024 tokens). Here a block of
// 256 threads takes 256 tokens per step: every thread reads the neu ids of one token, a block scan gives the compact position of the tokens
// that use the expert, in token order. The count of ids below the expert is a sum of integers. A token lists an expert at most once (top-k).
static bool q35moe_mmids_enabled() {
    return ggml_kperf_on(GGML_KPERF_QWEN35MOE_MMIDS);
}

// fewest tokens for q35moe_mm_ids: below, mm_ids_helper is faster (median us per call with random ids: 8 tokens 4.4-5.7 against 15-22,
// 64 tokens 7.7-8.0 against 9.3-10.9, 96 tokens 10.8-11.1 against 9.3; verification ubatches of 2 to 4 slots have 8 to 16 tokens)
constexpr int q35moe_mmids_min_tokens = 80;

// shared memory of a q35moe_mm_ids block: one word per token and the static warp_count and warp_prev
static size_t q35moe_mmids_shared_size(const int64_t n_tokens) {
    return n_tokens*sizeof(uint32_t) + 3*(256/32)*sizeof(int);
}

// above this many tokens the store does not fit and mm_ids_helper makes the lists
static bool q35moe_mmids_fits(const int64_t n_tokens) {
    return q35moe_mmids_shared_size(n_tokens) <= ggml_cuda_info().devices[ggml_cuda_get_device()].smpbo;
}

template <int neu, bool adjacent>
__launch_bounds__(256, 1)
static __global__ void q35moe_mm_ids(const int32_t * __restrict__ ids, int32_t * __restrict__ ids_src1, int32_t * __restrict__ ids_dst,
        ggml_cuda_mm_id_tile_spec * __restrict__ tile_spec, const int n_tokens, const int nchannels_y, const int tile_width,
        const int si1, const int sis1, const bool write_inverse) {
    constexpr int nthreads = 256;
    constexpr int nwarps   = nthreads/32;
    const int expert = blockIdx.x;
    const int lane   = threadIdx.x % 32;
    const int warp   = threadIdx.x / 32;

    // it and iex_used of every token that uses the expert, packed like mm_ids_helper_store
    extern __shared__ uint32_t q35moe_mm_ids_store[];
    __shared__ int warp_count[2][nwarps];
    __shared__ int warp_prev[nwarps];

    int nex_prev   = 0; // ids below the expert (this thread)
    int it_compact = 0; // tokens of the expert so far
    for (int it0 = 0, b = 0; it0 < n_tokens; it0 += nthreads, b ^= 1) {
        const int it = it0 + int(threadIdx.x);
        int iex_used = -1;
        if (it < n_tokens) {
#pragma unroll
            for (int iex = 0; iex < neu; ++iex) {
                const int expert_used = ids[it*si1 + iex];
                nex_prev += expert_used < expert;
                iex_used  = expert_used == expert ? iex : iex_used;
            }
        }
        const int use = iex_used != -1;
        int incl = use;
#pragma unroll
        for (int offset = 1; offset < 32; offset <<= 1) {
            const int tmp = __shfl_up(incl, offset, 32);
            if (lane >= offset) {
                incl += tmp;
            }
        }
        if (lane == 31) {
            warp_count[b][warp] = incl;
        }
        __syncthreads();
        int before = 0;
        int total  = 0;
#pragma unroll
        for (int w = 0; w < nwarps; ++w) {
            const int c = warp_count[b][w];
            before += w < warp ? c : 0;
            total  += c;
        }
        if (use) {
            q35moe_mm_ids_store[it_compact + before + incl - 1] = (uint32_t(it) & 0x003FFFFF) | (uint32_t(iex_used) << 22);
        }
        it_compact += total;
    }
    nex_prev = warp_reduce_sum<32>(nex_prev);
    if (lane == 0) {
        warp_prev[warp] = nex_prev;
    }
    __syncthreads();
    nex_prev = 0;
#pragma unroll
    for (int w = 0; w < nwarps; ++w) {
        nex_prev += warp_prev[w];
    }

    for (int itc = threadIdx.x; itc < it_compact; itc += nthreads) {
        const uint32_t store_it = q35moe_mm_ids_store[itc];
        const int it       = store_it & 0x003FFFFF;
        const int iex_used = store_it >> 22;
        ids_dst[nex_prev + itc] = it*neu + iex_used;
        if (write_inverse) {
            ids_src1[it*neu + iex_used] = nex_prev + itc;
        } else {
            ids_src1[nex_prev + itc] = it*sis1 + iex_used % nchannels_y;
        }
    }

    if (threadIdx.x != 0) {
        return;
    }

    // For [L,H), adjacent uses slots expert + ceil(L/J) through expert + ceil(H/J), including the last (possibly empty) tile.
    int col_low  = nex_prev;
    int col_high = nex_prev + min(tile_width, it_compact);
    while (col_high > (col_low + tile_width - 1) / tile_width * tile_width) {
        const int slot = (col_low + tile_width - 1) / tile_width + (adjacent ? expert : 0);
        tile_spec[slot] = {expert, col_low, col_high, /*padding =*/ 0};
        col_low  = col_high;
        col_high = min(col_high + tile_width, nex_prev + it_compact);
    }
    const int end = adjacent ? col_high : n_tokens*neu;
    tile_spec[(end + tile_width - 1) / tile_width + expert] = {expert, col_low, col_high, /*padding =*/ 0};
}

static void q35moe_mm_ids_launch(const int32_t * ids, int32_t * ids_src1, int32_t * ids_dst, ggml_cuda_mm_id_tile_spec * tile_spec,
        const int n_experts, const int n_tokens, const int n_expert_used, const int nchannels_y, const int tile_width,
        const int si1, const int sis1, const bool write_inverse, cudaStream_t stream, bool adjacent) {
    GGML_ASSERT(n_expert_used == q35moe_exptail_n_used && n_tokens < (1 << 22));
    const size_t smpbo = ggml_cuda_info().devices[ggml_cuda_get_device()].smpbo;
    const size_t nbytes_shared = n_tokens*sizeof(uint32_t);
    GGML_ASSERT(q35moe_mmids_shared_size(n_tokens) <= smpbo);
    const auto kernel = adjacent ? q35moe_mm_ids<q35moe_exptail_n_used, true> : q35moe_mm_ids<q35moe_exptail_n_used, false>;
    CUDA_SET_SHARED_MEMORY_LIMIT(kernel, smpbo);
    if (ggml_kperf_trace(GGML_KPERF_QWEN35MOE_MMIDS)) {
        if (adjacent) {
            GGML_LOG_INFO("QWEN4_MOE_ADJACENT_HIT tokens=%d\n", n_tokens);
        }
        GGML_LOG_INFO("Q35MOE_MMIDS_HIT experts=%d tokens=%d width=%d inverse=%d\n", n_experts, n_tokens, tile_width, int(write_inverse));
    }
    kernel<<<n_experts, 256, nbytes_shared, stream>>>(ids, ids_src1, ids_dst, tile_spec, n_tokens, nchannels_y, tile_width,
        si1, sis1, write_inverse);
}

// qwen35moe.gluq8: quantize_mmq_q8_1 (no scatter, one channel) for the down product of the routed experts, where every value is the
// SwiGLU value of unary_gated_op_kernel<op_silu>: op_silu(gate) * up of the same element. The GLU output itself is not written.
// qwen35.gluq8: the same for a dense down product (no ids: row i01 = column blockIdx.x, as quantize_mmq_q8_1 without ids).
static bool q35moe_gluq8_enabled() {
    return ggml_kperf_on(GGML_KPERF_QWEN35MOE_GLUQ8);
}

template <mmq_q8_1_ds_layout ds_layout, bool has_ids>
static __global__ void q35moe_gluq8(const float * __restrict__ gate, const float * __restrict__ up, const int32_t * __restrict__ ids,
        void * __restrict__ vy, const int64_t ne00, const int64_t s01, const int64_t ne0, const int ne1) {

    constexpr int vals_per_scale = ds_layout == MMQ_Q8_1_DS_LAYOUT_D2S6 ? 64 : 32;
    constexpr int vals_per_sum   = ds_layout == MMQ_Q8_1_DS_LAYOUT_D2S6 ? 16 : 32;

    const int64_t i0 = ((int64_t)blockDim.x*blockIdx.y + threadIdx.x)*4;

    if (i0 >= ne0) {
        return;
    }

    const int64_t i00 = i0;

    const int64_t i01      = has_ids ? ids[blockIdx.x] : blockIdx.x;
    const int64_t base_idx = i01*s01;

    const float4 * g4 = (const float4 *) gate;
    const float4 * u4 = (const float4 *) up;
    block_q8_1_mmq * y = (block_q8_1_mmq *) vy;

    const int64_t k_block = i0 / QK8_1_MMQ; // column block in the channel
    const int64_t iqs     = i0 % QK8_1_MMQ; // quant index in block

    // the 4 values of unary_gated_op_kernel, then the expressions of quantize_mmq_q8_1
    float4 xi = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (i0 < ne00) {
        const float4 g = g4[(base_idx + i00)/4];
        const float4 u = u4[(base_idx + i00)/4];
        xi.x = ggml_cuda_op_silu_single(g.x) * u.x;
        xi.y = ggml_cuda_op_silu_single(g.y) * u.y;
        xi.z = ggml_cuda_op_silu_single(g.z) * u.z;
        xi.w = ggml_cuda_op_silu_single(g.w) * u.w;
    }
    float amax = fabsf(xi.x);
    amax = fmaxf(amax, fabsf(xi.y));
    amax = fmaxf(amax, fabsf(xi.z));
    amax = fmaxf(amax, fabsf(xi.w));

#pragma unroll
    for (int offset = vals_per_scale/8; offset > 0; offset >>= 1) {
        amax = fmaxf(amax, __shfl_xor(amax, offset, WARP_SIZE));
    }

    const float d_inv = 127.0f / amax;
    char4 q;
    q.x = roundf(xi.x*d_inv);
    q.y = roundf(xi.y*d_inv);
    q.z = roundf(xi.z*d_inv);
    q.w = roundf(xi.w*d_inv);
    const float d = 1.0f / d_inv;

    float sum = 0.0f;
    if (ds_layout != MMQ_Q8_1_DS_LAYOUT_D4) {
        int sum_q = int(q.x) + int(q.y) + int(q.z) + int(q.w);

#pragma unroll
        for (int offset = vals_per_sum/8; offset > 0; offset >>= 1) {
            sum_q += __shfl_xor(sum_q, offset, WARP_SIZE);
        }

        sum = d * float(sum_q);
    }

    const int64_t ib = k_block*ne1 + blockIdx.x;

    char4 * yqs4 = (char4 *) y[ib].qs;
    yqs4[iqs/4] = q;

    if (ds_layout == MMQ_Q8_1_DS_LAYOUT_D2S6) {
        if (iqs % 16 == 0 && iqs < 96) {
            y[ib].d2s6[2 + iqs/16] = sum;
            if (iqs % 64 == 0) {
                y[ib].d2s6[iqs/64] = d;
            }
        }
    } else if (iqs % 32 == 0) {
        if (ds_layout == MMQ_Q8_1_DS_LAYOUT_DS4) {
            y[ib].ds4[iqs/32] = make_half2(d, sum);
        } else {
            y[ib].d4[iqs/32]  = d;
        }
    }
}

// the call of quantize_mmq_q8_1_cuda in ggml_cuda_mul_mat_q for one channel, src1 = glu: the MUL_MAT_ID branch (ids) or the dense branch (no ids)
static void q35moe_gluq8_launch(const ggml_tensor * glu, const int32_t * ids, void * vy, const ggml_type type_src0,
        const int64_t ne00, const int64_t s01, const int64_t ne0, const int64_t ne1, cudaStream_t stream) {
    GGML_ASSERT(ne00 % 4 == 0);
    GGML_ASSERT(ne0 % QK8_1_MMQ == 0);
    const float * gate = (const float *) glu->src[0]->data;
    const float * up   = (const float *) glu->src[1]->data;
    const int64_t block_num_y = (ne0 + 4*CUDA_QUANTIZE_BLOCK_SIZE_MMQ - 1) / (4*CUDA_QUANTIZE_BLOCK_SIZE_MMQ);
    const dim3 num_blocks(ne1, block_num_y, 1);
    const dim3 block_size(CUDA_QUANTIZE_BLOCK_SIZE_MMQ, 1, 1);
    switch (mmq_get_q8_1_ds_layout(type_src0)) {
        case MMQ_Q8_1_DS_LAYOUT_D4:
            if (ids) {
                q35moe_gluq8<MMQ_Q8_1_DS_LAYOUT_D4, true><<<num_blocks, block_size, 0, stream>>>(gate, up, ids, vy, ne00, s01, ne0, ne1);
            } else {
                q35moe_gluq8<MMQ_Q8_1_DS_LAYOUT_D4, false><<<num_blocks, block_size, 0, stream>>>(gate, up, ids, vy, ne00, s01, ne0, ne1);
            }
            break;
        case MMQ_Q8_1_DS_LAYOUT_DS4:
            if (ids) {
                q35moe_gluq8<MMQ_Q8_1_DS_LAYOUT_DS4, true><<<num_blocks, block_size, 0, stream>>>(gate, up, ids, vy, ne00, s01, ne0, ne1);
            } else {
                q35moe_gluq8<MMQ_Q8_1_DS_LAYOUT_DS4, false><<<num_blocks, block_size, 0, stream>>>(gate, up, ids, vy, ne00, s01, ne0, ne1);
            }
            break;
        default:
            GGML_ABORT("fatal error");
    }
}

// True if node i of the graph is the marked SwiGLU of the routed experts, its only reader is node i + 1, the down product of the experts,
// and that product runs on exptail (ggml_cuda_mul_mat_id -> ggml_cuda_mul_mat_q): the down product may then read gate and up directly.
static bool q35moe_gluq8_site(const ggml_cgraph * cgraph, const int i, const int cc, const int warp_size) {
    if (!q35moe_gluq8_enabled() || cc != GGML_CUDA_CC_OFFSET_AMD + 0x1103 || i + 1 >= cgraph->n_nodes) {
        return false;
    }
    const ggml_tensor * glu  = cgraph->nodes[i];
    const ggml_tensor * down = cgraph->nodes[i + 1];
    // the graph code marks the node only without an eval callback (ggml_q35moe_fuse_mark), which could read the SwiGLU output
    if (glu->op != GGML_OP_GLU || !ggml_q35moe_fuse_marked(glu) || ggml_get_glu_op(glu) != GGML_GLU_OP_SWIGLU || ((const int32_t *) glu->op_params)[1] != 0 ||
            down->op != GGML_OP_MUL_MAT_ID || down->src[1] != glu || (down->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 ||
            !ggml_node_has_n_uses(cgraph, i, 1)) {
        return false;
    }
    const ggml_tensor * gate = glu->src[0];
    const ggml_tensor * up   = glu->src[1];
    if (gate == nullptr || up == nullptr || gate->type != GGML_TYPE_F32 || up->type != GGML_TYPE_F32 || glu->type != GGML_TYPE_F32 ||
            !ggml_is_contiguous(gate) || !ggml_is_contiguous(up) || !ggml_is_contiguous(glu) ||
            !ggml_are_same_shape(gate, glu) || !ggml_are_same_shape(up, glu) || gate->data == nullptr || up->data == nullptr) {
        return false;
    }
    const ggml_tensor * src0 = down->src[0];
    const ggml_tensor * ids  = down->src[2];
    if (down->ne[2] <= MMVQ_MAX_BATCH_SIZE || !ggml_cuda_should_use_mmq(src0->type, cc, glu->ne[2], src0->ne[2])) {
        return false;
    }
    const bool      fallback  = ggml_cuda_mmq_needs_fallback(src0->ne[1]);
    const ggml_prec prec_src1 = ggml_cuda_mmq_get_prec_src1(src0->type, ggml_prec_get_src(down, 1), cc);
    return q35moe_exptail_wanted(src0, glu, ids, down, cc, warp_size, fallback, prec_src1, false) &&
        glu->ne[1] == ids->ne[0] && (uintptr_t) gate->data % 16 == 0 && (uintptr_t) up->data % 16 == 0;
}

// qwen35moe.upq8: true if node i is the up product of the routed experts on exptail, node i + 1 the SwiGLU of q35moe_gluq8_site and node i + 2 the down product for the same ids.
// Only the SwiGLU reads the up output, so the up product may write the Q8_1 copy that the down product reads and no F32 output.
static bool q35moe_upq8_site(const ggml_cgraph * cgraph, const int i, const int cc, const int warp_size) {
    if (!ggml_kperf_on(GGML_KPERF_QWEN35MOE_UPQ8) || i + 2 >= cgraph->n_nodes || !q35moe_gluq8_site(cgraph, i + 1, cc, warp_size)) {
        return false;
    }
    const ggml_tensor * up   = cgraph->nodes[i];
    const ggml_tensor * glu  = cgraph->nodes[i + 1];
    const ggml_tensor * down = cgraph->nodes[i + 2];
    // gate is not up: its values are in memory when the up product runs (a SwiGLU of up with itself also counts as two uses of up)
    if (up->op != GGML_OP_MUL_MAT_ID || glu->src[1] != up || glu->src[0] == up || (up->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 ||
            (up->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 || up->view_src != nullptr || !ggml_node_has_n_uses(cgraph, i, 1)) {
        return false;
    }
    // the up product takes exptail as ggml_cuda_mul_mat_id -> ggml_cuda_mul_mat_q would run it, with the column lists of the ids of down
    // (q35moe_gluq8_site: up is F32 and has the shape of the SwiGLU, more than MMVQ_MAX_BATCH_SIZE tokens)
    const ggml_tensor * src0 = up->src[0];
    const ggml_tensor * src1 = up->src[1];
    const ggml_tensor * ids  = up->src[2];
    if (ids != down->src[2] || src1->type != GGML_TYPE_F32 || !q35moe_upq8_type(src0->type) || !ggml_cuda_should_use_mmq(src0->type, cc, src1->ne[2], src0->ne[2])) {
        return false;
    }
    const bool      fallback  = ggml_cuda_mmq_needs_fallback(src0->ne[1]);
    const ggml_prec prec_src1 = ggml_cuda_mmq_get_prec_src1(src0->type, ggml_prec_get_src(up, 1), cc);
    // a block of the kernel makes the Q8_1 blocks of 128 rows: no padded rows, and the layouts of the down weight that q35moe_gluq8 writes
    const mmq_q8_1_ds_layout ds_layout = mmq_get_q8_1_ds_layout(down->src[0]->type);
    return q35moe_exptail_wanted(src0, src1, ids, up, cc, warp_size, fallback, prec_src1, false) && src1->ne[1] == 1 &&
        glu->ne[0] % MATRIX_ROW_PADDING == 0 && glu->ne[3] == 1 && (ds_layout == MMQ_Q8_1_DS_LAYOUT_D4 || ds_layout == MMQ_Q8_1_DS_LAYOUT_DS4);
}

// qwen35.gluq8: the entry if node i is the marked SwiGLU of a dense feed-forward, its only reader is node i + 1, the down product of a weight of
// the architecture, and ggml_cuda_mul_mat sends that product to ggml_cuda_mul_mat_q (not MMVQ, not hipBLAS: with qwen35.q6k_mmq off a Q6_K
// down of more than 128 columns stays on hipBLAS), else GGML_KPERF_COUNT. The down product may then read gate and up directly.
// qwen35moe.shgluq8: the same for the Q8_0 down product of the shared expert of qwen35moe.
static ggml_kperf qwen35_gluq8_site(const ggml_cgraph * cgraph, const int i, const int cc) {
    if ((!ggml_kperf_on(GGML_KPERF_QWEN35_GLUQ8) && !ggml_kperf_on(GGML_KPERF_QWEN35MOE_SHGLUQ8)) || cc != GGML_CUDA_CC_OFFSET_AMD + 0x1103 ||
            i + 1 >= cgraph->n_nodes) {
        return GGML_KPERF_COUNT;
    }
    const ggml_tensor * glu  = cgraph->nodes[i];
    const ggml_tensor * down = cgraph->nodes[i + 1];
    // the graph code marks the node only without an eval callback (ggml_q35moe_fuse_mark), which could read the SwiGLU output
    if (glu->op != GGML_OP_GLU || !ggml_q35moe_fuse_marked(glu) || ggml_get_glu_op(glu) != GGML_GLU_OP_SWIGLU || ((const int32_t *) glu->op_params)[1] != 0 ||
            down->op != GGML_OP_MUL_MAT || down->src[1] != glu || (down->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 || !ggml_node_has_n_uses(cgraph, i, 1)) {
        return GGML_KPERF_COUNT;
    }
    const ggml_tensor * gate = glu->src[0];
    const ggml_tensor * up   = glu->src[1];
    if (gate == nullptr || up == nullptr || gate->type != GGML_TYPE_F32 || up->type != GGML_TYPE_F32 || glu->type != GGML_TYPE_F32 ||
            !ggml_is_contiguous(gate) || !ggml_is_contiguous(up) || !ggml_is_contiguous(glu) ||
            !ggml_are_same_shape(gate, glu) || !ggml_are_same_shape(up, glu) || gate->data == nullptr || up->data == nullptr ||
            (uintptr_t) gate->data % 16 != 0 || (uintptr_t) up->data % 16 != 0 || glu->ne[0] % 4 != 0 || glu->ne[2] != 1 || glu->ne[3] != 1) {
        return GGML_KPERF_COUNT;
    }
    // the down weight of the qwen35 feed-forward (K-quant) or of the qwen35moe shared expert (Q8_0), a weight buffer (no padding to clear)
    const ggml_tensor * src0 = down->src[0];
    const bool kquant = src0->type == GGML_TYPE_Q4_K || src0->type == GGML_TYPE_Q5_K || src0->type == GGML_TYPE_Q6_K;
    const ggml_kperf entry = kquant ? GGML_KPERF_QWEN35_GLUQ8 : GGML_KPERF_QWEN35MOE_SHGLUQ8;
    const char * suffix = kquant ? ".ffn_down.weight" : ".ffn_down_shexp.weight";
    const size_t n = strlen(src0->name);
    const size_t m = strlen(suffix);
    if ((!kquant && src0->type != GGML_TYPE_Q8_0) || !ggml_kperf_on(entry) || src0->view_src != nullptr ||
            !ggml_is_contiguous(src0) || src0->ne[2] != 1 || src0->ne[3] != 1 || src0->ne[0] != glu->ne[0] || src0->buffer == nullptr ||
            ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE ||
            n < m || strcmp(src0->name + n - m, suffix) != 0 || down->type != GGML_TYPE_F32 || down->ne[2] != 1 || down->ne[3] != 1) {
        return GGML_KPERF_COUNT;
    }
    // the dispatch of ggml_cuda_mul_mat for a quantized weight on gfx1103: MMVQ up to 8 columns, else MMQ if ggml_cuda_should_use_mmq
    const int64_t ncols = glu->ne[1];
    if (ncols <= MMVQ_MAX_BATCH_SIZE || ggml_cuda_should_use_mmvq(src0->type, cc, ncols) || !ggml_cuda_should_use_mmq(src0->type, cc, ncols, 0)) {
        return GGML_KPERF_COUNT;
    }
    return ggml_cuda_mmq_get_prec_src1(src0->type, ggml_prec_get_src(down, 1), cc) == GGML_PREC_Q8 ? entry : GGML_KPERF_COUNT;
}
