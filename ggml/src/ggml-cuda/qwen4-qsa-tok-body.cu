#include "qwen4-qsa-tok-body.cuh"

#if defined(GGML_USE_HIP) && defined(GGML_HIP_GFX1103_FAST)

#include "ggml-kperf.h"
#include "qwen4-qsa-tok-f.cuh"

#include <mutex>

// The body forms of F v4 (qwen4-qsa-tok-f.cuh: rule M by fc::smirror after the KQ chain, the B operands of columns 8-15 are the copies
// of columns 0-7, the finalizer O / rs_t). A warp stages the rows of a step in LDS as halves in four phases: K dims 0-127, K dims
// 128-255, V dims 0-127, V dims 128-255; a lane holds 68 bytes of row r, one part or slices of both in paired PW. The own list is read by the
// rules of qwen4-qsa-tok-f.cuh (fc::own_len, fc::own_cell, fc::h1_cell, fc::kv_row): a row of a step past the own list is a padding
// row (masked in the softmax): it loads the first own entry when that is a cell (H1), else nothing. An own entry that is not a cell of
// [0, n_kv) loads nothing (not masked: a list fault, the call fails). The halves of both are ANDed to +0. So every load is inside K and
// V, whatever the list holds.
// WIT (test only, qwen4_qsa_tok_body with a witness): the same kernels also write the words of qwen4-qsa-tok-body-limits.h: the identity
// of the kernel, the blocks that ran and the byte offset of each staged 68-byte part (-1: nothing loaded).
// In paired PW each lane reports one part, even though the pair loads both parts together.

static constexpr int QSA_BODY_XS   = 4096; // LDS bytes per warp: the staged halves of one phase of a step (16 rows)
static constexpr int QSA_BODY_QS   = 4096; // LDS bytes per token: Q halves of the 8 heads of a KV head
static constexpr int QSA_BODY_W2EX = 1536; // LDS bytes per token of w2qBm: P tiles of 2 steps, column maxima, rs_add, rs

// CU mode for one kernel of a WGP-mode library (gfx10 and later): every warp of a block runs on one CU; device pass only, the host pass
// does not know the feature
#if defined(__HIP_DEVICE_COMPILE__)
#define QSA_BODY_CU_MODE __attribute__((target("cumode")))
#else
#define QSA_BODY_CU_MODE
#endif

static constexpr size_t QSA_BODY_PW_LDS = size_t(QWEN4_QSA_TOK_BODY_PW_TOK)*(QSA_BODY_XS + QSA_BODY_QS);
static constexpr size_t QSA_BODY_W2_LDS = size_t(QWEN4_QSA_TOK_BODY_W2_TOK)*(QSA_BODY_QS + 2*QSA_BODY_XS + QSA_BODY_W2EX);

// a WMMA operand from two 16-byte LDS words
static __device__ __forceinline__ fc_h16 qsa_body_ld2x16(const uint8_t * p0, const uint8_t * p1) {
    typedef uint32_t v4u __attribute__((ext_vector_type(4)));
    const v4u a = *(const v4u *) p0;
    const v4u b = *(const v4u *) p1;
    fc_u8 x;
    x.s0 = a.x; x.s1 = a.y; x.s2 = a.z; x.s3 = a.w; x.s4 = b.x; x.s5 = b.y; x.s6 = b.z; x.s7 = b.w;
    return fc_as_h16(x);
}

static_assert(GGML_TYPE_Q8_0 == 8, "the identity word of the witness takes the type 8 for Q8_0");

// WIT: the identity word (block 0) and the count of the blocks that ran
static __device__ __forceinline__ void qsa_body_wit_start(int32_t * wit, const int form) {
    if (threadIdx.x == 0 && threadIdx.y == 0) {
        atomicAdd(&wit[QWEN4_QSA_TOK_BODY_WIT_BLOCKS], 1);
        if (blockIdx.x == 0) {
            wit[QWEN4_QSA_TOK_BODY_WIT_ID] = qwen4_qsa_tok_body_wit_id(form);
        }
    }
}

// WIT: the record of the load of (t, h, s, r, ph, pl): off = the byte offset of part pl from the K or V pointer, -1 when
// nothing is loaded (two words, low first); a load without a record is counted
static __device__ __forceinline__ void qsa_body_wit_load(int32_t * wit, const bool live, const int t, const int h, const int s, const int r,
        const int ph, const int pl, const int n_pack, const int64_t off) {
    const int S = (n_pack + 15) / 16;
    if (live && s < S) {
        const size_t at = qwen4_qsa_tok_body_wit_at(t, h, s, r, ph, pl, S);
        wit[at]     = int32_t(uint32_t(uint64_t(off)));
        wit[at + 1] = int32_t(uint32_t(uint64_t(off) >> 32));
    } else if (off >= 0) {
        atomicAdd(&wit[QWEN4_QSA_TOK_BODY_WIT_FAR], 1);
    }
}

// The row that a lane stages for own entry j of a list of n entries, as a code: the cell (fc::own_cell), -1 when the entry is not a
// cell (nothing is loaded), or QSA_BODY_H1 for a padding row (j >= n: the H1 source fc::h1_cell is loaded, if any). -1 also stands
// for a step that the token does not have.
static constexpr int QSA_BODY_H1 = -2;
static __device__ __forceinline__ int qsa_body_row(const int32_t * __restrict__ L, const int j, const int n, const int n_kv) {
    return j < n ? fc::own_cell(L, j, n, n_kv) : QSA_BODY_H1;
}

// the KQ chain of fc::kq (d-steps k = 0..15 from +0), but the operands of d-step k + 1 (not k + 2) are loaded before the WMMA of d-step k:
// pwBm stages K dims 128-255 when it loads d-step 8
template <class KL, class QL>
static __device__ __forceinline__ fc_f8 qsa_body_kq(KL && kload, QL && qload) {
    fc_f8 S;
#pragma unroll
    for (int v = 0; v < 8; ++v) {
        S[v] = 0.0f;
    }
    fc_h16 a0 = kload(0);
    fc_h16 q0 = qload(0);
#pragma unroll
    for (int k = 0; k < 16; ++k) {
        fc_h16 a1 = a0;
        fc_h16 q1 = q0;
        if (k + 1 < 16) {
            a1 = kload(k + 1);
            q1 = qload(k + 1);
        }
        S = fc::wmma_f32(a0, q0, S);
        __builtin_amdgcn_sched_barrier(0);
        a0 = a1;
        q0 = q1;
    }
    return S;
}

// Q halves half(scale) * half(q) of the 8 heads of KV head h of token t into LDS: d-step k, head n, half hh at
// k*256 + 32*n + 16*(hh ^ ((n >> 2) & 1)); lane l writes the 8-half chunks i = i0 + l, i0 + l + 32, ... below i1
static __device__ __forceinline__ void qsa_body_q_to_lds(uint8_t * Qb, const float * __restrict__ qt, const float scale, const int i0, const int i1) {
    const _Float16 sh = (_Float16) scale;
    for (int i = i0 + (int) threadIdx.x; i < i1; i += 32) {
        const int hn = i / 32, k = (i % 32) / 2, hh = i % 2;
        const float * src = qt + hn * 256 + 16 * k + 8 * hh;
        const float4 a = *(const float4 *) src;
        const float4 b = *(const float4 *) (src + 4);
        typedef _Float16 h8 __attribute__((ext_vector_type(8)));
        h8 x;
        x[0] = sh * (_Float16) a.x; x[1] = sh * (_Float16) a.y; x[2] = sh * (_Float16) a.z; x[3] = sh * (_Float16) a.w;
        x[4] = sh * (_Float16) b.x; x[5] = sh * (_Float16) b.y; x[6] = sh * (_Float16) b.z; x[7] = sh * (_Float16) b.w;
        *(uint4 *) (Qb + k * 256 + 32 * hn + 16 * (hh ^ ((hn >> 2) & 1))) = __builtin_bit_cast(uint4, x);
    }
}

// Two lanes own one 136-byte phase row. Each reads two 16-byte slices of each part and one middle word.
static __device__ __forceinline__ void qsa_body_pair_load(fc::q8part & raw, const uint8_t * base, int pl) {
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const uint8_t * p = base + 68 * j + 16 * (pl ^ j);
        __builtin_memcpy(raw.wd + 8 * j,     p,      16);
        __builtin_memcpy(raw.wd + 8 * j + 4, p + 36, 16);
    }
    __builtin_memcpy(raw.wd + 16, base + 68 * pl + 32, 4);
}

// DPP row_xmask:1 exchanges adjacent lanes without crossing a row.
static __device__ __forceinline__ uint32_t qsa_body_peer(uint32_t x) {
#if defined(__gfx1103__)
    return __builtin_bit_cast(uint32_t, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, x), 0x161, 0xF, 0xF, true));
#else
    return __shfl_xor(x, 1, 32);
#endif
}

// Rebuild only the words kstep reads. The two block scales are in word 0 low and word 8 high.
static __device__ __forceinline__ int qsa_body_pair_step(const fc::q8part & raw, int pl, int kk, uint32_t (&o)[8]) {
    const int j = kk >> 1;
    const int side = pl ^ j;
    const uint32_t * p = raw.wd + 8 * j;
    const uint32_t peer = qsa_body_peer(p[0]);
    const uint32_t other = qsa_body_peer(raw.wd[16]);
    const uint32_t mid = side ? other : raw.wd[16];
    fc::q8part part = {};
    part.wd[0] = (p[0] & 0xffff0000u) | ((side ? peer : p[0]) & 0xffffu);
    part.wd[1] = p[1];
    part.wd[2] = p[2];
    part.wd[3] = p[3];
    part.wd[4] = side ? mid : peer;
    part.wd[8] = mid;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        part.wd[9 + i] = p[4 + i];
    }
    part.kstep(2 * (kk & 1), o);
    return 4 * j + 2 * (kk & 1) + side;
}

// pwBm: a block holds 8 tokens of one KV head h, one warp per token (blockIdx.x = 2 * group + h), and runs in CU mode (all its warps
// on one CU). A barrier of the block every 8 steps keeps the warps close together for the L2; it does not change the bits. LDS per
// warp: staging (K phases: d-step k, half hh, row r at k*512 + hh*256 + 16*r; V phases: 16-byte chunk c of row r at r*256 + 16*(c ^ (r & 7)))
// and Q (qsa_body_q_to_lds).
template <bool WIT, bool PAIR>
__launch_bounds__(32*QWEN4_QSA_TOK_BODY_PW_TOK, 1) QSA_BODY_CU_MODE
static __global__ void qwen4_qsa_tok_pw(const float * __restrict__ q, const uint8_t * __restrict__ K, const uint8_t * __restrict__ V,
        const int32_t * __restrict__ rows, const int32_t * __restrict__ n_t, float * __restrict__ out, const int T, const int n_pack,
        const int n_kv, const int row_bytes, const int cell_bytes, const float scale, int32_t * __restrict__ wit) {
    constexpr int G     = QWEN4_QSA_TOK_BODY_PW_TOK;
    constexpr int EPOCH = 8;
    extern __shared__ __align__(16) uint8_t smem[];
    const int g = blockIdx.x / 2, h = blockIdx.x % 2, w = __builtin_amdgcn_readfirstlane(threadIdx.y), l = threadIdx.x, m = l % 16;
    const int t = g * G + w;
    uint8_t * Xb = smem + w * QSA_BODY_XS;
    uint8_t * Qb = smem + G * QSA_BODY_XS + w * QSA_BODY_QS;
    const bool live = t < T;
    const int32_t * L = rows + size_t(live ? t : 0) * n_pack;
    if constexpr (WIT) {
        qsa_body_wit_start(wit, QWEN4_QSA_TOK_FORM_PW);
    }
    // the entries of a list, also of the other tokens of the block: n_t cut to [0, n_pack] (n_pack taken by qwen4_qsa_tok_body_refusal)
    const int n = live ? fc::own_len(n_t[t], n_pack) : 0;
    const int ns = (n + 15) / 16;
    int nsmax = 0;
    for (int i = 0; i < G; ++i) {
        const int ti = g * G + i;
        if (ti < T) {
            nsmax = max(nsmax, (fc::own_len(n_t[ti], n_pack) + 15) / 16);
        }
    }
    if (live) {
        qsa_body_q_to_lds(Qb, q + (size_t(t) * 16 + 8 * h) * 256, scale, 0, 256);
    }
    fc::wave_sync();
    // Swap row bits 1 and 2. The two V chunks of a pair differ by 2, so eight lanes cover 32 LDS banks.
    const int jrow = l >> 1;
    const int r = PAIR ? (jrow & 9) | ((jrow & 2) << 1) | ((jrow & 4) >> 1) : l % 16;
    const int pl = PAIR ? l & 1 : l / 16;
    const int hq = l % 8;
    const uint32_t qa = uint32_t(32 * hq + 16 * ((hq >> 2) & 1)), qb = qa ^ 16u; // Q halves 0 / 1 of head hq
    const uint32_t kr = uint32_t(16 * m);                                          // K tile read (row m)
    const uint32_t kw = uint32_t((PAIR ? 0 : 2048 * pl) + 16 * r);                 // K staging base
    const uint32_t vw = uint32_t(r * 256 + (PAIR ? 0 : 128 * pl) + 16 * (r & 7));   // V staging write base (chunk XOR by r & 7)
    uint32_t vo[4];                                                                // V word read (dim pair m), by j & 3
#pragma unroll
    for (int b = 0; b < 4; ++b) {
        vo[b] = uint32_t(16 * ((m / 4) ^ b) + 4 * (m % 4));
    }
    fc::state st;
    st.init();
    // H1: the row that a padding row loads, the first own entry when it is a cell, else -1 (no load)
    const int cf = fc::h1_cell(L, n, n_kv);
    // the row of lane r in step s < ns
    const auto row_of = [&](int s) -> int { return qsa_body_row(L, 16 * s + r, n, n_kv); };
    fc::q8part pt;
    uint32_t ptm = 0xFFFFFFFFu; // the AND mask of the row in pt
    const auto ld = [&](const int cell, const int ph, const int s) { // ph 0, 1: K dims 0-127, 128-255; 2, 3: V dims 0-127, 128-255
        const int src = cell >= 0 ? cell : (cell == QSA_BODY_H1 ? cf : -1);
        if constexpr (PAIR) {
            const uint8_t * plane = ph < 2 ? K : V;
            const uint8_t * base = src >= 0 ? fc::kv_row(plane, src, cell_bytes, h, row_bytes) + 136 * (ph % 2) : nullptr;
            if constexpr (WIT) {
                qsa_body_wit_load(wit, live, t, h, s, r, ph, pl, n_pack, base ? int64_t(base + 68 * pl - plane) : -1);
            }
            if (base) {
                qsa_body_pair_load(pt, base, pl);
            } else {
#pragma unroll
                for (int i = 0; i < 17; ++i) {
                    pt.wd[i] = 0u;
                }
            }
        } else if constexpr (WIT) {
            const uint8_t * p = src >= 0 ? fc::kv_row(ph < 2 ? K : V, src, cell_bytes, h, row_bytes) + 68 * (2 * (ph % 2) + pl) : nullptr;
            qsa_body_wit_load(wit, live, t, h, s, r, ph, pl, n_pack, p != nullptr ? int64_t(p - (ph < 2 ? K : V)) : -1);
            if (p != nullptr) {
                pt.load(p);
            } else {
#pragma unroll
                for (int i = 0; i < 17; ++i) {
                    pt.wd[i] = 0u;
                }
            }
        } else {
            if (src >= 0) {
                pt.load(fc::kv_row(ph < 2 ? K : V, src, cell_bytes, h, row_bytes) + 68 * (2 * (ph % 2) + pl));
            } else {
#pragma unroll
                for (int i = 0; i < 17; ++i) {
                    pt.wd[i] = 0u;
                }
            }
        }
        ptm = cell >= 0 ? 0xFFFFFFFFu : 0u;
    };
    const auto putk = [&]() {
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            uint32_t o[8];
            int step = kk;
            if constexpr (PAIR) {
                step = qsa_body_pair_step(pt, pl, kk, o);
            } else {
                pt.kstep(kk, o);
            }
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                o[e] &= ptm;
            }
            *(uint4 *) (Xb + kw + step * 512)       = make_uint4(o[0], o[1], o[2], o[3]);
            *(uint4 *) (Xb + kw + step * 512 + 256) = make_uint4(o[4], o[5], o[6], o[7]);
        }
    };
    const auto putv = [&]() {
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            uint32_t o[8];
            int step = kk;
            if constexpr (PAIR) {
                step = qsa_body_pair_step(pt, pl, kk, o);
            } else {
                pt.kstep(kk, o);
            }
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                o[e] &= ptm;
            }
            *(uint4 *) (Xb + (vw ^ uint32_t(16 * (2 * step))))     = make_uint4(o[0], o[1], o[2], o[3]);
            *(uint4 *) (Xb + (vw ^ uint32_t(16 * (2 * step + 1)))) = make_uint4(o[4], o[5], o[6], o[7]);
        }
    };
    int ci = ns > 0 ? row_of(0) : -1;
    if (ns > 0) {
        ld(ci, 0, 0);
    }
    for (int s = 0; s < nsmax; ++s) {
        if (s % EPOCH == 0) {
            __syncthreads();
        }
        if (s >= ns) {
            continue;
        }
        const int nv = min(16, n - 16 * s);
        const int cin = s + 1 < ns ? row_of(s + 1) : -1;
        fc::wave_sync();
        putk();
        ld(ci, 1, s);
        fc::wave_sync();
        fc_f8 Sv = qsa_body_kq([&](int k) {
            if (k == 8) { // K dims 128-255; the tile of d-step 7 is already in registers
                fc::wave_sync();
                putk();
                ld(ci, 2, s);
                fc::wave_sync();
            }
            const int kp = k % 8;
            return qsa_body_ld2x16(Xb + kr + kp * 512, Xb + kr + kp * 512 + 256);
        }, [&](int k) { return qsa_body_ld2x16(Qb + qa + k * 256, Qb + qb + k * 256); });
        fc::smirror(Sv);
        float sc;
        const fc_h16 B = fc::softmax(Sv, st, nv, sc);
        fc::pv_rescale(st, sc);
#pragma unroll
        for (int hv = 0; hv < 2; ++hv) {
            fc::wave_sync();
            putv();
            if (hv == 0) {
                ld(ci, 3, s);
            } else if (s + 1 < ns) {
                ld(cin, 0, s + 1);
            }
            fc::wave_sync();
#pragma unroll
            for (int i4 = 0; i4 < 4; ++i4) {
                uint32_t wv[16];
#pragma unroll
                for (int j = 0; j < 16; ++j) {
                    wv[j] = *(const uint32_t *) (Xb + j * 256 + 64 * (i4 ^ ((j >> 2) & 1)) + vo[j & 3]);
                }
                fc::pv_slab(st, B, 4 * hv + i4, wv);
                __builtin_amdgcn_sched_barrier(0);
            }
        }
        ci = cin;
    }
    if (live) {
        fc::finish(st, out + size_t(t) * 16 * 256, h);
    }
}

// w2qBm: two warps per (token, KV head) split the steps. Of the pair of steps (2j, 2j + 1) warp w runs the KQ chain of step 2j + w; the
// column maxima go through LDS; warp w forms P of its step with the running max of that step (the values of the one-warp loop); the
// B tiles and rs_add of warp 1 go through LDS; then warp w runs the PV of slabs 4w..4w+3 over both steps in order (O of 4 slabs).
// A block holds 4 tokens of one KV head h (blockIdx.x = 2 * group + h), two barriers per pair of steps. LDS per token: Q
// (qsa_body_q_to_lds), the staging of each warp (the pwBm layouts), the exchange of the two warps.
template <bool WIT>
__launch_bounds__(64*QWEN4_QSA_TOK_BODY_W2_TOK, 1)
static __global__ void qwen4_qsa_tok_w2q(const float * __restrict__ q, const uint8_t * __restrict__ K, const uint8_t * __restrict__ V,
        const int32_t * __restrict__ rows, const int32_t * __restrict__ n_t, float * __restrict__ out, const int T, const int n_pack,
        const int n_kv, const int row_bytes, const int cell_bytes, const float scale, int32_t * __restrict__ wit) {
    constexpr int GP = QWEN4_QSA_TOK_BODY_W2_TOK;
    extern __shared__ __align__(16) uint8_t smem[];
    const int g = blockIdx.x / 2, h = blockIdx.x % 2, wi = threadIdx.y, pi = wi / 2, w = wi % 2, l = threadIdx.x, m = l % 16;
    const int t = g * GP + pi;
    uint8_t * Qb = smem + pi * QSA_BODY_QS;
    uint8_t * Xb = smem + GP * QSA_BODY_QS + wi * QSA_BODY_XS;
    // P tiles [2][512] at 0, column maxima [2][16] f32 at 1024, rs_add [32] at 1152, rs [32] at 1280
    uint8_t * Eb = smem + GP * QSA_BODY_QS + 2 * GP * QSA_BODY_XS + pi * QSA_BODY_W2EX;
    const bool live = t < T;
    const int32_t * L = rows + size_t(live ? t : 0) * n_pack;
    if constexpr (WIT) {
        qsa_body_wit_start(wit, QWEN4_QSA_TOK_FORM_W2);
    }
    // the entries of a list, also of the other tokens of the block: n_t cut to [0, n_pack] (n_pack taken by qwen4_qsa_tok_body_refusal)
    const int n = live ? fc::own_len(n_t[t], n_pack) : 0;
    const int ns = (n + 15) / 16;
    int nsmax = 0;
    for (int i = 0; i < GP; ++i) {
        const int ti = g * GP + i;
        if (ti < T) {
            nsmax = max(nsmax, (fc::own_len(n_t[ti], n_pack) + 15) / 16);
        }
    }
    if (live) {
        qsa_body_q_to_lds(Qb, q + (size_t(t) * 16 + 8 * h) * 256, scale, 128 * w, 128 * w + 128);
    }
    __syncthreads();
    const int r = l % 16, pl = l / 16, hq = l % 8, lh = l / 16;
    const uint32_t qa = uint32_t(32 * hq + 16 * ((hq >> 2) & 1)), qb = qa ^ 16u;
    const uint32_t kr = uint32_t(16 * m), kw = uint32_t(2048 * pl + 16 * r), vw = uint32_t(r * 256 + 128 * pl + 16 * (r & 7));
    uint32_t vo[4];
#pragma unroll
    for (int b = 0; b < 4; ++b) {
        vo[b] = uint32_t(16 * ((m / 4) ^ b) + 4 * (m % 4));
    }
    fc_f8 O[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            O[i][e] = 0.0f;
        }
    }
    float mrun = -FLT_MAX / 2.0f, rs = 0.0f;
    // H1: the row that a padding row loads, the first own entry when it is a cell, else -1 (no load)
    const int cf = fc::h1_cell(L, n, n_kv);
    // the row of lane r in step s, -1 past the last step
    const auto row_of = [&](int s) -> int { return s < ns ? qsa_body_row(L, 16 * s + r, n, n_kv) : -1; };
    fc::q8part pt;
    uint32_t ptm = 0xFFFFFFFFu; // the AND mask of the row in pt
    const auto ld = [&](const int cell, const int ph, const int s) {
        const int src = cell >= 0 ? cell : (cell == QSA_BODY_H1 ? cf : -1);
        if constexpr (WIT) {
            const uint8_t * p = src >= 0 ? fc::kv_row(ph < 2 ? K : V, src, cell_bytes, h, row_bytes) + 68 * (2 * (ph % 2) + pl) : nullptr;
            qsa_body_wit_load(wit, live, t, h, s, r, ph, pl, n_pack, p != nullptr ? int64_t(p - (ph < 2 ? K : V)) : -1);
            if (p != nullptr) {
                pt.load(p);
            } else {
#pragma unroll
                for (int i = 0; i < 17; ++i) {
                    pt.wd[i] = 0u;
                }
            }
        } else {
            if (src >= 0) {
                pt.load(fc::kv_row(ph < 2 ? K : V, src, cell_bytes, h, row_bytes) + 68 * (2 * (ph % 2) + pl));
            } else {
#pragma unroll
                for (int i = 0; i < 17; ++i) {
                    pt.wd[i] = 0u;
                }
            }
        }
        ptm = cell >= 0 ? 0xFFFFFFFFu : 0u;
    };
    const auto putk = [&]() {
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            uint32_t o[8];
            pt.kstep(kk, o);
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                o[e] &= ptm;
            }
            *(uint4 *) (Xb + kw + kk * 512)       = make_uint4(o[0], o[1], o[2], o[3]);
            *(uint4 *) (Xb + kw + kk * 512 + 256) = make_uint4(o[4], o[5], o[6], o[7]);
        }
    };
    const auto putv = [&]() {
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            uint32_t o[8];
            pt.kstep(kk, o);
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                o[e] &= ptm;
            }
            *(uint4 *) (Xb + (vw ^ uint32_t(16 * (2 * kk))))     = make_uint4(o[0], o[1], o[2], o[3]);
            *(uint4 *) (Xb + (vw ^ uint32_t(16 * (2 * kk + 1)))) = make_uint4(o[4], o[5], o[6], o[7]);
        }
    };
    // O *= sc (skipped when sc is 1 in every lane), then the 4 slabs of this warp from the staged V phase
    const auto pv4 = [&](const fc_h16 B, const float sc) {
        const bool dec = __builtin_amdgcn_ballot_w32(sc != 1.0f) != 0u;
        if (dec) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    O[i][e] = O[i][e] * sc;
                }
            }
        }
#pragma unroll
        for (int i4 = 0; i4 < 4; ++i4) {
            uint32_t wv[16];
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                wv[j] = *(const uint32_t *) (Xb + j * 256 + 64 * (i4 ^ ((j >> 2) & 1)) + vo[j & 3]);
            }
            fc_h16 alo;
            fc_h16 ahi;
            fc::vt_from_words(wv, alo, ahi);
            O[2 * i4]     = fc::wmma_f32(alo, B, O[2 * i4]);
            O[2 * i4 + 1] = fc::wmma_f32(ahi, B, O[2 * i4 + 1]);
        }
    };
    // d-steps k0..k0+7 of the KQ chain, the operands of d-step k + 1 loaded before the WMMA of d-step k
    const auto kqh = [&](fc_f8 & S, const int k0) {
        fc_h16 a0 = qsa_body_ld2x16(Xb + kr, Xb + kr + 256);
        fc_h16 b0 = qsa_body_ld2x16(Qb + qa + k0 * 256, Qb + qb + k0 * 256);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            fc_h16 a1 = a0;
            fc_h16 b1 = b0;
            if (k + 1 < 8) {
                a1 = qsa_body_ld2x16(Xb + kr + (k + 1) * 512, Xb + kr + (k + 1) * 512 + 256);
                b1 = qsa_body_ld2x16(Qb + qa + (k0 + k + 1) * 256, Qb + qb + (k0 + k + 1) * 256);
            }
            S = fc::wmma_f32(a0, b0, S);
            __builtin_amdgcn_sched_barrier(0);
            a0 = a1;
            b0 = b1;
        }
    };
    const int npmax = (nsmax + 1) / 2;
    int c0 = row_of(0);
    int c1 = row_of(1);
    ld(w == 0 ? c0 : c1, 0, w);
    for (int jp = 0; jp < npmax; ++jp) {
        const int s0 = 2 * jp, s1 = 2 * jp + 1, sk = s0 + w;
        const bool v0 = s0 < ns, v1 = s1 < ns, vk = sk < ns;
        const int ck = w == 0 ? c0 : c1;
        const int c0n = row_of(s0 + 2), c1n = row_of(s1 + 2);
        // KQ of the step of this warp (K phases 0 and 1), the chain k = 0..15 from +0
        fc_f8 S;
#pragma unroll
        for (int v = 0; v < 8; ++v) {
            S[v] = 0.0f;
        }
        fc::wave_sync();
        putk();
        ld(ck, 1, sk);
        fc::wave_sync();
        if (vk) {
            kqh(S, 0);
        }
        fc::wave_sync();
        putk();
        ld(c0, 2 + w, s0);
        fc::wave_sync();
        if (vk) {
            kqh(S, 8);
        }
        // column maxima of the step of this warp
        const int nvk = min(16, n - 16 * sk);
        if (vk) {
            fc::smirror(S);
            if (nvk < 16) {
#pragma unroll
                for (int v = 0; v < 8; ++v) {
                    S[v] = (2 * v + lh < nvk) ? S[v] : -INFINITY;
                }
            }
            const float smax = fmaxf(fmaxf(fmaxf(S[0], S[1]), fmaxf(S[2], S[3])), fmaxf(fmaxf(S[4], S[5]), fmaxf(S[6], S[7])));
            float mx = smax + fc::OFF;
            mx = fmaxf(mx, fc::xswap(mx));
            if (l < 16) {
                ((float *) (Eb + 1024))[16 * w + l] = mx;
            }
        }
        __syncthreads();
        const float mx0 = v0 ? ((const float *) (Eb + 1024))[m] : -INFINITY;
        const float mx1 = v1 ? ((const float *) (Eb + 1024))[16 + m] : -INFINITY;
        const float m1 = v0 ? fmaxf(mrun, mx0) : mrun;
        const float m2 = v1 ? fmaxf(m1, mx1) : m1;
        const float d0 = mrun - m1, d1 = m1 - m2;
        float sc0 = __builtin_amdgcn_exp2f(d0 * fc::L2E);
        float sc1 = __builtin_amdgcn_exp2f(d1 * fc::L2E);
        sc0 = (d0 >= fc::FTZ) ? sc0 : 0.0f;
        sc1 = (d1 >= fc::FTZ) ? sc1 : 0.0f;
        fc_h16 Bown;
        float rsa = 0.0f;
        if (vk) {
            const float nmxl = -((w == 0 ? m1 : m2) * fc::L2E);
#pragma unroll
            for (int v = 0; v < 8; ++v) {
                S[v] = __builtin_amdgcn_exp2f(fmaf(S[v], fc::L2E, nmxl));
                rsa = rsa + S[v];
            }
            const uint32_t sel = lh == 0 ? 0x05040100u : 0x01000504u;
            fc_u8 Bw;
#pragma unroll
            for (int v = 0; v < 8; ++v) {
                const uint32_t hown = uint32_t(__builtin_bit_cast(uint16_t, (_Float16) S[v]));
                const uint32_t hoth = fc::xswap_u(hown);
                Bw[v] = __builtin_amdgcn_perm(hoth, hown, sel);
            }
            Bown = fc_as_h16(Bw);
            if (l < 16) {
                uint4 * pb = (uint4 *) (Eb + 512 * w + 32 * l);
                pb[0] = make_uint4(Bw[0], Bw[1], Bw[2], Bw[3]);
                pb[1] = make_uint4(Bw[4], Bw[5], Bw[6], Bw[7]);
            }
            if (w == 1) {
                ((float *) (Eb + 1152))[l] = rsa;
            }
        }
        mrun = m2;
        __syncthreads();
        if (w == 0) {
            if (v0) {
                rs = fmaf(sc0, rs, rsa);
            }
            if (v1) {
                rs = fmaf(sc1, rs, ((const float *) (Eb + 1152))[l]);
            }
        }
        // PV of step s0, then of step s1, the slabs of this warp
        fc::wave_sync();
        putv();
        ld(c1, 2 + w, s1);
        fc::wave_sync();
        if (v0) {
            const fc_h16 B0 = w == 0 ? Bown : qsa_body_ld2x16(Eb + 32 * m, Eb + 32 * m + 16);
            pv4(B0, sc0);
        }
        fc::wave_sync();
        putv();
        ld(w == 0 ? c0n : c1n, 0, sk + 2);
        fc::wave_sync();
        if (v1) {
            const fc_h16 B1 = w == 1 ? Bown : qsa_body_ld2x16(Eb + 512 + 32 * m, Eb + 512 + 32 * m + 16);
            pv4(B1, sc1);
        }
        c0 = c0n;
        c1 = c1n;
    }
    if (w == 0) {
        ((float *) (Eb + 1280))[l] = rs;
    }
    __syncthreads();
    if (live) {
        const float rr = ((const float *) (Eb + 1280))[l];
        const float rst = rr + __shfl_xor(rr, 16, 32);
        if (m < 8) {
            float * o = out + size_t(t) * 16 * 256 + (8 * h + m) * 256;
#pragma unroll
            for (int p = 0; p < 4; ++p) {
#pragma unroll
                for (int v = 0; v < 8; ++v) {
                    const int dd = 32 * (4 * w + p) + 4 * v + 2 * lh;
                    float2 x;
                    x.x = O[2 * p][v] / rst;
                    x.y = O[2 * p + 1][v] / rst;
                    *(float2 *) (o + dd) = x;
                }
            }
        }
    }
}

// raises the dynamic LDS limit of a kernel once per device, also when several threads launch the form for the first time
static void qsa_body_lds_limit(const void * kernel, const size_t nbytes, std::once_flag (&once)[GGML_CUDA_MAX_DEVICES], const int id) {
    std::call_once(once[id], [kernel, nbytes] {
        CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) nbytes));
    });
}

template <bool WIT, bool PAIR>
static void qsa_body_launch_pw(const size_t nbytes, const int id, const int n_blk, cudaStream_t stream, const float * q,
        const uint8_t * k, const uint8_t * v, const int32_t * rows, const int32_t * n_t, float * out, const int n_tok, const int n_pack,
        const int n_kv, const int row_bytes, const int cell_bytes, const float scale, int32_t * wit) {
    static std::once_flag once[GGML_CUDA_MAX_DEVICES];
    qsa_body_lds_limit((const void *) qwen4_qsa_tok_pw<WIT, PAIR>, nbytes, once, id);
    qwen4_qsa_tok_pw<WIT, PAIR><<<n_blk, dim3(32, QWEN4_QSA_TOK_BODY_PW_TOK), nbytes, stream>>>(
        q, k, v, rows, n_t, out, n_tok, n_pack, n_kv, row_bytes, cell_bytes, scale, wit);
}

// the kernel of the form (pw: pwBm, else w2qBm), its WIT instance or not
template <bool WIT>
static void qsa_body_launch(const bool pw, const size_t nbytes, const int id, const int n_blk, cudaStream_t stream, const float * q,
        const uint8_t * k, const uint8_t * v, const int32_t * rows, const int32_t * n_t, float * out, const int n_tok, const int n_pack,
        const int n_kv, const int row_bytes, const int cell_bytes, const float scale, int32_t * wit) {
    if (pw) {
        if (ggml_kperf_on(GGML_KPERF_QWEN4_QSA_PW_PAIR)) {
            if (ggml_kperf_trace(GGML_KPERF_QWEN4_QSA_PW_PAIR)) {
                GGML_LOG_INFO("QWEN4_QSA_PW_PAIR_HIT T=%d\n", n_tok);
            }
            qsa_body_launch_pw<WIT, true>(nbytes, id, n_blk, stream, q, k, v, rows, n_t, out, n_tok, n_pack, n_kv, row_bytes, cell_bytes, scale, wit);
        } else {
            qsa_body_launch_pw<WIT, false>(nbytes, id, n_blk, stream, q, k, v, rows, n_t, out, n_tok, n_pack, n_kv, row_bytes, cell_bytes, scale, wit);
        }
    } else {
        static std::once_flag once[GGML_CUDA_MAX_DEVICES];
        qsa_body_lds_limit((const void *) qwen4_qsa_tok_w2q<WIT>, nbytes, once, id);
        qwen4_qsa_tok_w2q<WIT><<<n_blk, dim3(32, 2*QWEN4_QSA_TOK_BODY_W2_TOK), nbytes, stream>>>(
            q, k, v, rows, n_t, out, n_tok, n_pack, n_kv, row_bytes, cell_bytes, scale, wit);
    }
}

const char * qwen4_qsa_tok_body(qwen4_qsa_tok_body_form f, const qwen4_qsa_tok_f_shape & s, const float * q, const uint8_t * k,
        const uint8_t * v, const int32_t * rows, const int32_t * n_t, float * out, float scale, cudaStream_t stream, int32_t * wit) {
    // the limits are checked here for every caller
    const char * why = qwen4_qsa_tok_body_refusal(s, f);
    if (why != nullptr) {
        return why;
    }
    const int id = ggml_cuda_get_device();
    if (ggml_cuda_info().devices[id].warp_size != 32) {
        return "the device does not run wave32";
    }
    const bool   pw     = f == QWEN4_QSA_TOK_BODY_PW;
    const size_t nbytes = pw ? QSA_BODY_PW_LDS : QSA_BODY_W2_LDS;
    if (nbytes > ggml_cuda_info().devices[id].smpbo) {
        return "the device has less shared memory per block than the form";
    }
    if (s.n_tok == 0) {
        return nullptr;
    }
    if (q == nullptr || out == nullptr || n_t == nullptr || (s.n_pack > 0 && rows == nullptr) || (s.n_kv > 0 && (k == nullptr || v == nullptr))) {
        return "a null pointer of a non-empty input or output";
    }
    if ((uintptr_t) q % 16 != 0 || (uintptr_t) out % 16 != 0 || (uintptr_t) k % 4 != 0 || (uintptr_t) v % 4 != 0 ||
        (uintptr_t) rows % 4 != 0 || (uintptr_t) n_t % 4 != 0) {
        return "q / out not 16-byte aligned, or K / V / rows / n_t not 4-byte aligned";
    }
    if ((uintptr_t) wit % 4 != 0) {
        return "wit not 4-byte aligned";
    }
    // the shape is in the limits: n_tok <= 2^24, n_pack <= INT_MAX - 15, n_kv <= INT_MAX, row bytes 272, cell bytes <= INT_MAX
    const int n_tok      = (int) s.n_tok;
    const int n_pack     = (int) s.n_pack;
    const int n_kv       = (int) s.n_kv;
    const int row_bytes  = (int) s.row_bytes;
    const int cell_bytes = (int) s.cell_bytes;
    const int nt_blk = pw ? QWEN4_QSA_TOK_BODY_PW_TOK : QWEN4_QSA_TOK_BODY_W2_TOK;
    const int n_blk  = 2*((n_tok + nt_blk - 1)/nt_blk);
    if (wit != nullptr) {
        // the blocks add to words [1] and [2] of the witness: they start at 0
        static_assert(QWEN4_QSA_TOK_BODY_WIT_FAR == QWEN4_QSA_TOK_BODY_WIT_BLOCKS + 1, "the two counter words are adjacent");
        CUDA_CHECK(cudaMemsetAsync(wit + QWEN4_QSA_TOK_BODY_WIT_BLOCKS, 0, 2*sizeof(int32_t), stream));
        qsa_body_launch<true>(pw, nbytes, id, n_blk, stream, q, k, v, rows, n_t, out, n_tok, n_pack, n_kv, row_bytes, cell_bytes, scale, wit);
    } else {
        qsa_body_launch<false>(pw, nbytes, id, n_blk, stream, q, k, v, rows, n_t, out, n_tok, n_pack, n_kv, row_bytes, cell_bytes, scale, nullptr);
    }
    CUDA_CHECK(cudaGetLastError());
    return nullptr;
}

#endif // defined(GGML_USE_HIP) && defined(GGML_HIP_GFX1103_FAST)
