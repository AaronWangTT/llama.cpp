#pragma once

#include "common.cuh"
#include "qwen4-qsa-tok-limits.h"

#include <cfloat>
#include <cstdint>

#if defined(GGML_USE_HIP) && defined(GGML_HIP_GFX1103_FAST)
// The per-token attention F of qwen4 qsa_tok (F v4): the arithmetic that every form shares and the rules to read an own list. This is
// the one definition. A form adds only where the operand halves come from and which wave runs a step, never other values, other
// places in a WMMA operand or another order of the operations.
//
// F of token t and KV head h (query heads 8h..8h+7), head_dim 256, one wave of 32 lanes. Lane l holds column n = l % 16 of a WMMA
// tile; lanes l and l ^ 16 hold the same column (lane l < 16 the key slots 2v, lane l ^ 16 the key slots 2v + 1 of S, v = 0..7).
// The helpers take the lane from threadIdx.x (threadIdx.x % 8, % 16, % 32 and / 16), so a block must have x = 32 (dim3(32, waves)):
// then threadIdx.x is the lane 0..31 of its wave. A wave32 device alone is not enough. Builds without NDEBUG assert blockDim.x == 32
// in the helpers that split the lanes by threadIdx.x / 16 (mask_amax, softmax_own, softmax, finish).
//   own list: the first n = own_len(n_t, n_pack) entries of the token's row of rows, cut in steps of 16; key slot j of step s is
//     entry 16s + j. The entries >= n of the last step are padding.
//   Q halves: half(scale) * half(q). B column n holds head n % 8, so columns 8-15 are copies of columns 0-7.
//   K / V halves: Q8_0 RN_f16(q * d) (half(q) is exact, then one f16 multiply), F16 as stored.
//   step: S = 16 f32 WMMAs over the d-steps k = 0..15 from +0, A = K rows (row m = key slot m), B = Q.
//     Rule M: the lanes of columns 8-15 take the S of column n - 8 bit for bit before the padding mask (smirror, or a form that
//     keeps only columns 0-7 of S and reads column n - 8 back). Columns 8-15 are never output; with rule M their m, sc, rs, P and
//     the rescale decision are those of column n - 8 in every form.
//     Padding mask: S = -inf for the key slots >= n. m' = max(m, max(S) + OFF) over the lane and lane ^ 16.
//     P = exp2(fmaf(S, L2E, -(m' * L2E))), rs_add = ((P0 + P1) + P2) ... + P7, sc = exp2((m - m') * L2E) and 0 when m - m' < FTZ,
//     rs = fmaf(sc, rs, rs_add), m = m'. O *= sc (skipped when sc == 1 in every lane), then two f32 WMMAs per slab p of 32 dims:
//     O[2p] += V^T (even dims) half(P), O[2p + 1] += V^T (odd dims) half(P).
//   FIN: rs_t = rs + rs of lane ^ 16 (one f32 add after the last step), out = O / rs_t with the correctly rounded f32 division (no
//     reciprocal, no branch on n). An empty list (n = 0) has O = +0 and rs_t = +0: every output value of (t, h) is NaN.
// fp contract is off for this header and for the rest of the translation unit that includes it; the forms rely on that.
//
// Reading the own list:
//   - n = own_len(n_t, n_pack), for this token and for every other token whose length a block uses (its neighbours in the block).
//   - only the entries j < n are read. An entry j >= n is padding and is not read, not even as a value; n = 0 reads no entry and loads
//     nothing (the token goes to FIN).
//   - an entry is an address only after own_cell() took it as a cell of [0, n_kv); else nothing is loaded and its K / V halves are +0.
//     own_cell() checks the range only, not that the cell is in the token's own sequence (the builder checks that).
//   - H1 padding: a padding slot of a non-empty list loads entry 0 when it is a cell (h1_cell) and ANDs the halves to +0, else nothing.
//   - the padding mask is by position (j >= n) only. A real entry that is not a cell keeps S = +0 from its +0 K halves and takes
//     softmax mass: the +0 halves keep the reads inside K and V, they do not take the entry out of F. Such a list is a list fault
//     (the builder sets its fault word) and the caller must fail the call and use no output of it.

#pragma clang fp contract(off)

static_assert(WARP_SIZE == 32, "F is for wave32");

typedef _Float16 fc_h16 __attribute__((ext_vector_type(16)));
typedef float    fc_f8  __attribute__((ext_vector_type(8)));
typedef uint32_t fc_u8  __attribute__((ext_vector_type(8)));

__device__ __forceinline__ fc_h16 fc_as_h16(const fc_u8 x) { return __builtin_bit_cast(fc_h16, x); }
__device__ __forceinline__ fc_u8  fc_as_u8(const fc_h16 x) { return __builtin_bit_cast(fc_u8, x); }

// two 16-byte loads (LDS or global), p 16-byte aligned
__device__ __forceinline__ fc_u8 fc_ld_u8(const void * p) {
    typedef uint32_t v4u __attribute__((ext_vector_type(4)));
    const v4u a = ((const v4u *) p)[0], b = ((const v4u *) p)[1];
    fc_u8 r;
    r.s0 = a.x; r.s1 = a.y; r.s2 = a.z; r.s3 = a.w; r.s4 = b.x; r.s5 = b.y; r.s6 = b.z; r.s7 = b.w;
    return r;
}

namespace fc {

constexpr float OFF  = 3.0f * 0.6931f;      // FATTN_KQ_MAX_OFFSET
constexpr float FTZ  = -20.0f;              // SOFTMAX_FTZ_THRESHOLD
constexpr float L2E  = 1.4426950408889634f;
constexpr int   QSTR = 264;                 // LDS halves per Q head row (256 + 8)
constexpr int   TAS  = 264;                 // words per staged V^T tile (256 + 8: the 4 tiles of a group start in different banks)

// ---------------------------------------------------------------- reading the own list (see the top of this file)

// the entries of the own list that a form reads: n_t cut to [0, n_pack]. n_pack must be a value that qwen4_qsa_tok_f_refusal took
// (0 <= n_pack <= INT_MAX - 15).
__device__ __forceinline__ int own_len(const int n_t, const int n_pack) {
    return qwen4_qsa_tok_f_len(n_t, n_pack);
}

// the cell of entry j of the own list L (n = own_len(...) entries), or -1: j is padding (j outside [0, n), L[j] is not read) or the
// entry is not a cell of [0, n_kv) (fill or a list fault)
__device__ __forceinline__ int own_cell(const int32_t * __restrict__ L, const int j, const int n, const int n_kv) {
    if ((unsigned) j >= (unsigned) n) {
        return -1;
    }
    const int c = L[j];
    return qwen4_qsa_tok_f_cell(c, n_kv) ? c : -1;
}

// the source of an H1 padding slot: entry 0 when the list is not empty and entry 0 is a cell, else -1 (load nothing)
__device__ __forceinline__ int h1_cell(const int32_t * __restrict__ L, const int n, const int n_kv) {
    return own_cell(L, 0, n, n_kv);
}

// KV head h of cell c (c >= 0 from own_cell / h1_cell); the offsets in size_t
__device__ __forceinline__ const uint8_t * kv_row(const uint8_t * base, const int c, const int cell_bytes, const int h, const int row_bytes) {
    return base + size_t(c) * cell_bytes + size_t(h) * row_bytes;
}

// ---------------------------------------------------------------- operands

// one Q8_0 value pair -> two halves RN_f16(q * d): half(q) is exact, then one f16 multiply
__device__ __forceinline__ uint32_t dq2(const int8_t q0, const int8_t q1, const _Float16 d) {
    const _Float16 a = (_Float16) (float) q0 * d;
    const _Float16 b = (_Float16) (float) q1 * d;
    const uint32_t lo = __builtin_bit_cast(uint16_t, a), hi = __builtin_bit_cast(uint16_t, b);
    return lo | (hi << 16);
}

__device__ __forceinline__ _Float16 lo16(const uint32_t w) { return __builtin_bit_cast(_Float16, uint16_t(w & 0xFFFFu)); }
__device__ __forceinline__ _Float16 hi16(const uint32_t w) { return __builtin_bit_cast(_Float16, uint16_t(w >> 16)); }

// Q B tiles of token t, KV head h in registers: Qb[k] of lane l = column n = l % 16 (head 8h + n % 8), dims 16k..16k+15
__device__ __forceinline__ void q_tiles(fc_h16 (&Qb)[16], const float * __restrict__ q_tok /* [16][256] */, const int h, const float scale) {
    const int n = threadIdx.x % 16;
    const float * qp = q_tok + (8 * h + n % 8) * 256;
    const _Float16 sh = (_Float16) scale;
#pragma unroll
    for (int k = 0; k < 16; ++k) {
#pragma unroll
        for (int e = 0; e < 16; ++e) {
            Qb[k][e] = sh * (_Float16) qp[16 * k + e];
        }
    }
}

// Q halves of token t, KV head h into LDS by one wave: dst[c][d] = half(scale) * half(q[8h + c][d]), c = 0..7
__device__ __forceinline__ void q_to_lds(_Float16 * __restrict__ dst, const float * __restrict__ q_tok, const int h, const float scale) {
    const _Float16 sh = (_Float16) scale;
    const int l = threadIdx.x % 32;
    for (int i = l; i < 8 * 64; i += 32) {
        const int c = i / 64, d4 = (i % 64) * 4;
        const float4 x = *(const float4 *) (q_tok + (8 * h + c) * 256 + d4);
        dst[c * QSTR + d4 + 0] = sh * (_Float16) x.x;
        dst[c * QSTR + d4 + 1] = sh * (_Float16) x.y;
        dst[c * QSTR + d4 + 2] = sh * (_Float16) x.z;
        dst[c * QSTR + d4 + 3] = sh * (_Float16) x.w;
    }
}

// Q B tile of d-step k from the LDS rows of q_to_lds (lane l: column n = l % 16, head n % 8)
__device__ __forceinline__ fc_h16 q_tile_lds(const _Float16 * __restrict__ ql, const int k) {
    const int n = threadIdx.x % 8;
    return fc_as_h16(fc_ld_u8(ql + n * QSTR + 16 * k));
}

// A tile of d-step k of a Q8_0 K row in global memory; row == nullptr: +0 (no load)
__device__ __forceinline__ fc_h16 k_tile_q8(const uint8_t * __restrict__ row, const int k) {
    fc_h16 a;
    if (row == nullptr) {
#pragma unroll
        for (int e = 0; e < 16; ++e) a[e] = (_Float16) 0.0f;
        return a;
    }
    const uint8_t * blk = row + (k / 2) * 34;
    const _Float16 d = __builtin_bit_cast(_Float16, *(const uint16_t *) blk);
    const int8_t * qs = (const int8_t *) (blk + 2) + (k % 2) * 16;
#pragma unroll
    for (int e = 0; e < 16; e += 2) {
        const uint32_t w = dq2(qs[e], qs[e + 1], d);
        a[e] = lo16(w);
        a[e + 1] = hi16(w);
    }
    return a;
}

// Q8_0 part (2 blocks = 68 bytes, 4-byte aligned) -> halves RN_f16(q * d), the values of dq2: 0x64 | (q ^ 0x80) is the half 1152 + q,
// minus 1152 is exact, then one f16 multiply
struct q8part {
    uint32_t wd[17];
    __device__ __forceinline__ void load(const uint8_t * __restrict__ src) {
        typedef uint32_t v4u __attribute__((ext_vector_type(4)));
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            v4u x;
            __builtin_memcpy(&x, src + 16 * i, 16);
            wd[4 * i + 0] = x[0]; wd[4 * i + 1] = x[1]; wd[4 * i + 2] = x[2]; wd[4 * i + 3] = x[3];
        }
        __builtin_memcpy(&wd[16], src + 64, 4);
    }
    // half2 word of the two int8 at byte b (b even) times the scale of their block
    __device__ __forceinline__ uint32_t h2(const int b) const {
        const int blk = b >= 34 ? 1 : 0;
        const uint32_t dw = wd[(34 * blk) / 4];
        const uint16_t dbits = (34 * blk) % 4 == 0 ? uint16_t(dw & 0xFFFF) : uint16_t(dw >> 16);
        const _Float16 d = __builtin_bit_cast(_Float16, dbits);
        const uint32_t p = __builtin_amdgcn_perm(0x64646464u, wd[b / 4] ^ 0x80808080u, b % 4 == 0 ? 0x04010400u : 0x04030402u);
        typedef _Float16 h2t __attribute__((ext_vector_type(2)));
        h2t q = __builtin_bit_cast(h2t, p);
        const h2t c = { (_Float16) -1152.0f, (_Float16) -1152.0f };
        const h2t dd = { d, d };
        q = (q + c) * dd;
        return __builtin_bit_cast(uint32_t, q);
    }
    // the A tile of d-step kk (0..3), each word ANDed with mask
    __device__ __forceinline__ fc_h16 ktile(const int kk, const uint32_t mask) const {
        const int base = 34 * (kk / 2) + 2 + 16 * (kk % 2);
        fc_u8 r;
#pragma unroll
        for (int e = 0; e < 8; ++e) r[e] = h2(base + 2 * e) & mask;
        return fc_as_h16(r);
    }
    // the 16 halves of d-step kk (0..3) of this part as 8 words (the words of ktile without the mask)
    __device__ __forceinline__ void kstep(const int kk, uint32_t (&o)[8]) const {
        const int base = 34 * (kk / 2) + 2 + 16 * (kk % 2);
#pragma unroll
        for (int e = 0; e < 8; ++e) o[e] = h2(base + 2 * e);
    }
};

// K row of one head for one lane: Q8_0 = 4 parts of 64 dims
template <bool Q8> struct krow;
template <> struct krow<true> {
    q8part p[4];
    // part i of row; row == nullptr: +0 (no load)
    __device__ __forceinline__ void load_part(const uint8_t * __restrict__ row, const int i) {
        if (row) {
            p[i].load(row + 68 * i);
        } else {
#pragma unroll
            for (int j = 0; j < 17; ++j) p[i].wd[j] = 0u;
        }
    }
    __device__ __forceinline__ void load(const uint8_t * __restrict__ row) {
#pragma unroll
        for (int i = 0; i < 4; ++i) load_part(row, i);
    }
    // the A tile of d-step k (dims 16k..16k+15)
    __device__ __forceinline__ fc_h16 tile(const int k) const { return p[k / 4].ktile(k % 4, 0xFFFFFFFFu); }
};

__device__ __forceinline__ uint32_t perm(const uint32_t hi, const uint32_t lo, const uint32_t sel) {
    return __builtin_amdgcn_perm(hi, lo, sel);
}

// LDS order inside one wave
__device__ __forceinline__ void wave_sync() {
    asm volatile("" ::: "memory");
    __builtin_amdgcn_wave_barrier();
    asm volatile("" ::: "memory");
}

// one 32-dim block of one V row: Q8_0 (34 bytes: half d, 32 int8) or F16 (64 bytes)
template <bool Q8> struct vblk;
template <> struct vblk<true> {
    typedef uint32_t v4u __attribute__((ext_vector_type(4)));
    v4u c[2];
    uint32_t t;
    __device__ __forceinline__ void load(const uint8_t * __restrict__ src) {
        __builtin_memcpy(&c[0], src + 0, 16);
        __builtin_memcpy(&c[1], src + 16, 16);
        uint16_t t16;
        __builtin_memcpy(&t16, src + 32, 2);
        t = t16;
    }
    __device__ __forceinline__ void zero() { c[0] = v4u{0, 0, 0, 0}; c[1] = v4u{0, 0, 0, 0}; t = 0; }
    __device__ __forceinline__ void use() const { asm volatile("" : : "v"(c[0]), "v"(c[1]), "v"(t)); }
    __device__ __forceinline__ uint32_t word(const int w) const { return w < 8 ? c[w / 4][w % 4] : t; }
    __device__ __forceinline__ void andm(const uint32_t mk) { c[0] &= mk; c[1] &= mk; t &= mk; }
};
template <> struct vblk<false> {
    typedef uint32_t v4u __attribute__((ext_vector_type(4)));
    v4u c[4];
    __device__ __forceinline__ void load(const uint8_t * __restrict__ src) {
#pragma unroll
        for (int i = 0; i < 4; ++i) __builtin_memcpy(&c[i], src + 16 * i, 16);
    }
    __device__ __forceinline__ void zero() {
#pragma unroll
        for (int i = 0; i < 4; ++i) c[i] = v4u{0, 0, 0, 0};
    }
    __device__ __forceinline__ void use() const {
#pragma unroll
        for (int i = 0; i < 4; ++i) asm volatile("" : : "v"(c[i]));
    }
    __device__ __forceinline__ uint32_t word(const int w) const { return c[w / 4][w % 4]; }
    __device__ __forceinline__ void andm(const uint32_t mk) {
#pragma unroll
        for (int i = 0; i < 4; ++i) c[i] &= mk;
    }
};

// The V^T A tile words of rows a and b (key slots 2mm, 2mm + 1) of one (step, slab) into a staged tile: tile[m][0..15] = lo row m
// (V[key k][dim 2m], k = 0..15), tile[m][16..31] = hi row m (V[key k][dim 2m + 1]); as half2: the lo word of (a, b) at m * 16 + mm,
// the hi word at m * 16 + 8 + mm. Q8_0: the halves of dq2 / q8part.
__device__ __forceinline__ void vstore(uint32_t * __restrict__ dst, const vblk<true> & a, const vblk<true> & b) {
    typedef _Float16 h2t __attribute__((ext_vector_type(2)));
    const uint32_t ds = perm(b.word(0), a.word(0), 0x05040100u);
    const h2t d = __builtin_bit_cast(h2t, ds);
    const h2t c = { (_Float16) -1152.0f, (_Float16) -1152.0f };
#pragma unroll
    for (int p = 0; p < 16; ++p) {
        const int  w  = (2 + 2 * p) / 4;
        const bool lo = (2 + 2 * p) % 4 == 0;
        const uint32_t x0 = perm(b.word(w), a.word(w), lo ? 0x0C040C00u : 0x0C060C02u) ^ 0x64806480u;
        const uint32_t x1 = perm(b.word(w), a.word(w), lo ? 0x0C050C01u : 0x0C070C03u) ^ 0x64806480u;
        const h2t q0 = (__builtin_bit_cast(h2t, x0) + c) * d;
        const h2t q1 = (__builtin_bit_cast(h2t, x1) + c) * d;
        dst[p * 16 + 0] = __builtin_bit_cast(uint32_t, q0);
        dst[p * 16 + 8] = __builtin_bit_cast(uint32_t, q1);
    }
}
__device__ __forceinline__ void vstore(uint32_t * __restrict__ dst, const vblk<false> & a, const vblk<false> & b) {
#pragma unroll
    for (int p = 0; p < 16; ++p) {
        dst[p * 16 + 0] = perm(b.word(p), a.word(p), 0x05040100u);
        dst[p * 16 + 8] = perm(b.word(p), a.word(p), 0x07060302u);
    }
}

// V^T A tiles of one slab from the 16 words w[j] = (V[key j][dim 2m], V[key j][dim 2m + 1]) of lane m: lo = even dims, hi = odd dims
__device__ __forceinline__ void vt_from_words(const uint32_t (&w)[16], fc_h16 & lo, fc_h16 & hi) {
    fc_u8 a, b;
#pragma unroll
    for (int p = 0; p < 8; ++p) {
        a[p] = __builtin_amdgcn_perm(w[2 * p + 1], w[2 * p], 0x05040100u);
        b[p] = __builtin_amdgcn_perm(w[2 * p + 1], w[2 * p], 0x07060302u);
    }
    lo = fc_as_h16(a);
    hi = fc_as_h16(b);
}

// ---------------------------------------------------------------- the step

__device__ __forceinline__ fc_f8 wmma_f32(const fc_h16 a, const fc_h16 b, const fc_f8 c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
}

// the state of (t, h) in one wave
struct state {
    fc_f8  O[16];
    float  m, rs;
    __device__ __forceinline__ void init() {
#pragma unroll
        for (int i = 0; i < 16; ++i) {
#pragma unroll
            for (int e = 0; e < 8; ++e) O[i][e] = 0.0f;
        }
        m  = -FLT_MAX / 2.0f;
        rs = 0.0f;
    }
};

// the raw S of one step: kload(k) gives the A tile of d-step k of this lane (row m = lane % 16), qload(k) the Q B tile. The loads run
// two d-steps ahead of the WMMA chain (the sched barriers keep that order); the chain is k = 0..15 from +0.
template <class KL, class QL>
__device__ __forceinline__ fc_f8 kq(KL && kload, QL && qload) {
    fc_f8 S;
#pragma unroll
    for (int v = 0; v < 8; ++v) S[v] = 0.0f;
    fc_h16 a0 = kload(0), a1 = kload(1);
    fc_h16 q0 = qload(0), q1 = qload(1);
#pragma unroll
    for (int k = 0; k < 16; ++k) {
        fc_h16 a2 = a0, q2 = q0;
        if (k + 2 < 16) { a2 = kload(k + 2); q2 = qload(k + 2); }
        S = wmma_f32(a0, q0, S);
        __builtin_amdgcn_sched_barrier(0);
        a0 = a1; a1 = a2; q0 = q1; q1 = q2;
    }
    return S;
}

// the value of lane l ^ 16: the same column, the other 8 key slots (the partner of the max and of rs; not the rule M copy)
__device__ __forceinline__ float xswap(const float x) {
    return __builtin_bit_cast(float, __builtin_amdgcn_permlanex16(__builtin_bit_cast(int, x), __builtin_bit_cast(int, x), 0x76543210, 0xfedcba98, false, false));
}
__device__ __forceinline__ uint32_t xswap_u(const uint32_t x) {
    return uint32_t(__builtin_amdgcn_permlanex16(int(x), int(x), 0x76543210, 0xfedcba98, false, false));
}

// Rule M. In: the raw S of the KQ chain in every lane. Out: the lanes of columns 8-15 hold the S of column n - 8 of the same 16 lanes
// (DPP row_shr:8), the lanes of columns 0-7 keep their own S. Every function below that takes S wants this rule-M S.
__device__ __forceinline__ void smirror(fc_f8 & S) {
#pragma unroll
    for (int v = 0; v < 8; ++v) {
        // copy the element first: __builtin_bit_cast of an ext-vector element lvalue reads element 0 on this toolchain
        const float f = S[v];
        const int x = __builtin_bit_cast(int, f);
        S[v] = __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(x, x, 0x118, 0xF, 0xF, false));
    }
}

// In: rule-M S of a step with nvalid (1..16) own key slots. Sets S = -inf for the key slots >= nvalid (only when nvalid < 16) and
// returns a = max(S of the lane) + OFF.
__device__ __forceinline__ float mask_amax(fc_f8 & S, const int nvalid) {
    assert(blockDim.x == 32);
    const int lh = threadIdx.x / 16;
    if (nvalid < 16) {
#pragma unroll
        for (int v = 0; v < 8; ++v) S[v] = (2 * v + lh < nvalid) ? S[v] : -INFINITY;
    }
    const float smax = fmaxf(fmaxf(fmaxf(S[0], S[1]), fmaxf(S[2], S[3])), fmaxf(fmaxf(S[4], S[5]), fmaxf(S[6], S[7])));
    return smax + OFF;
}

// one step of the m chain: m' from the carried m and the a of a step (mask_amax of that step, also of a step another wave ran)
__device__ __forceinline__ float m_step(const float m, const float a) {
    float mx = fmaxf(m, a);
    mx = fmaxf(mx, xswap(mx));
    return mx;
}

// The softmax of a step. In: S = rule-M S after mask_amax, a = its return value, m = the carried max before the step. Out: S = P, the
// B tile words of half(P) (lane l of column n holds the key slots 2v, 2v + 1 as one half2; the lanes < 16 the even slots), sc, rs_add
// and m'. The caller then sets rs = fmaf(sc, rs, rs_add) and m = m', and runs pv_rescale(sc) before the slabs of the step.
__device__ __forceinline__ fc_u8 softmax_own(fc_f8 & S, const float m, const float a, float & sc_out, float & rs_add_out, float & m_out) {
    assert(blockDim.x == 32);
    const int lh = threadIdx.x / 16;
    float mx = fmaxf(m, a);
    mx = fmaxf(mx, xswap(mx));
    const float nmxl = -(mx * L2E);
    float rs_add = 0.0f;
#pragma unroll
    for (int v = 0; v < 8; ++v) {
        S[v] = __builtin_amdgcn_exp2f(fmaf(S[v], L2E, nmxl));
        rs_add = rs_add + S[v];
    }
    const float diff = m - mx;
    float sc = __builtin_amdgcn_exp2f(diff * L2E);
    sc = (diff >= FTZ) ? sc : 0.0f;
    const uint32_t sel = lh == 0 ? 0x05040100u : 0x01000504u;
    fc_u8 Bw;
#pragma unroll
    for (int v = 0; v < 8; ++v) {
        const uint32_t hown = uint32_t(__builtin_bit_cast(uint16_t, (_Float16) S[v]));
        const uint32_t hoth = xswap_u(hown);
        Bw[v] = perm(hoth, hown, sel);
    }
    sc_out = sc;
    rs_add_out = rs_add;
    m_out = mx;
    return Bw;
}

// The softmax of a step for a wave that runs the whole step: the operations of mask_amax, then of softmax_own, and the update of st
// (m = m', rs = fmaf(sc, rs, rs_add)). In: rule-M S, nvalid (1..16) own key slots. Out: S = P, the B tile of half(P), sc.
__device__ __forceinline__ fc_h16 softmax(fc_f8 & S, state & st, const int nvalid, float & sc_out) {
    assert(blockDim.x == 32);
    const int lh = threadIdx.x / 16;
    if (nvalid < 16) {
#pragma unroll
        for (int v = 0; v < 8; ++v) S[v] = (2 * v + lh < nvalid) ? S[v] : -INFINITY;
    }
    float smax = fmaxf(fmaxf(fmaxf(S[0], S[1]), fmaxf(S[2], S[3])), fmaxf(fmaxf(S[4], S[5]), fmaxf(S[6], S[7])));
    float mx = fmaxf(st.m, smax + OFF);
    mx = fmaxf(mx, xswap(mx));
    const float nmxl = -(mx * L2E);
    float rs_add = 0.0f;
#pragma unroll
    for (int v = 0; v < 8; ++v) {
        S[v] = __builtin_amdgcn_exp2f(fmaf(S[v], L2E, nmxl));
        rs_add = rs_add + S[v];
    }
    const float diff = st.m - mx;
    float sc = __builtin_amdgcn_exp2f(diff * L2E);
    sc = (diff >= FTZ) ? sc : 0.0f;
    st.m = mx;
    st.rs = fmaf(sc, st.rs, rs_add);
    const uint32_t sel = lh == 0 ? 0x05040100u : 0x01000504u;
    fc_u8 Bw;
#pragma unroll
    for (int v = 0; v < 8; ++v) {
        const uint32_t hown = uint32_t(__builtin_bit_cast(uint16_t, (_Float16) S[v]));
        const uint32_t hoth = xswap_u(hown);
        Bw[v] = __builtin_amdgcn_perm(hoth, hown, sel);
    }
    sc_out = sc;
    return fc_as_h16(Bw);
}

// O *= sc, skipped when sc == 1 in every lane (x * 1 == x, so the skip changes no bit)
__device__ __forceinline__ void pv_rescale(state & st, const float sc) {
    if (__builtin_amdgcn_ballot_w32(sc != 1.0f) != 0u) {
#pragma unroll
        for (int i = 0; i < 16; ++i) {
#pragma unroll
            for (int e = 0; e < 8; ++e) st.O[i][e] = st.O[i][e] * sc;
        }
    }
}

// the two f32 WMMAs of slab i: O[2i] += V^T (even dims) B, O[2i + 1] += V^T (odd dims) B, w = the words of vfetch below
__device__ __forceinline__ void pv_slab(state & st, const fc_h16 B, const int i, const uint32_t (&w)[16]) {
    fc_h16 alo, ahi;
    vt_from_words(w, alo, ahi);
    st.O[2 * i]     = wmma_f32(alo, B, st.O[2 * i]);
    st.O[2 * i + 1] = wmma_f32(ahi, B, st.O[2 * i + 1]);
}

// the PV of one step: the operations of pv_rescale, then of pv_slab for i = 0..7 in order. vfetch(i, w) gives the 16 words w[j] = (V[key slot j][dim 32i +
// 2m], V[key slot j][dim 32i + 2m + 1]) of lane m; the words of slab i + 1 are fetched before the WMMAs of slab i.
template <class VF>
__device__ __forceinline__ void pv(state & st, const float sc, const fc_h16 B, VF && vfetch) {
    if (__builtin_amdgcn_ballot_w32(sc != 1.0f) != 0u) {
#pragma unroll
        for (int i = 0; i < 16; ++i) {
#pragma unroll
            for (int e = 0; e < 8; ++e) st.O[i][e] = st.O[i][e] * sc;
        }
    }
    uint32_t w0[16], w1[16];
    vfetch(0, w0);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        uint32_t (&cur)[16] = (i % 2 == 0) ? w0 : w1;
        uint32_t (&nxt)[16] = (i % 2 == 0) ? w1 : w0;
        if (i + 1 < 8) vfetch(i + 1, nxt);
        fc_h16 alo, ahi;
        vt_from_words(cur, alo, ahi);
        st.O[2 * i]     = wmma_f32(alo, B, st.O[2 * i]);
        st.O[2 * i + 1] = wmma_f32(ahi, B, st.O[2 * i + 1]);
        __builtin_amdgcn_sched_barrier(0);
    }
}

// FIN of a wave that holds every slab: out_tok = &out[t][0][0] ([16][256]), writes heads 8h..8h+7
__device__ __forceinline__ void finish(const state & st, float * __restrict__ out_tok, const int h) {
    assert(blockDim.x == 32);
    const float rst = st.rs + __shfl_xor(st.rs, 16, 32);
    const int l = threadIdx.x % 32, n = l % 16, lh = l / 16;
    if (n >= 8) return;
    float * o = out_tok + (8 * h + n) * 256;
#pragma unroll
    for (int p = 0; p < 8; ++p) {
#pragma unroll
        for (int v = 0; v < 8; ++v) {
            const int d = 32 * p + 4 * v + 2 * lh;
            float2 r;
            r.x = st.O[2 * p][v] / rst;
            r.y = st.O[2 * p + 1][v] / rst;
            *(float2 *) (o + d) = r;
        }
    }
}

} // namespace fc
#endif // defined(GGML_USE_HIP) && defined(GGML_HIP_GFX1103_FAST)
