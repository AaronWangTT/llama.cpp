#include "qwen4-qsa-tok-fy.cuh"

#if defined(GGML_USE_HIP) && defined(GGML_HIP_GFX1103_FAST)

#include "qwen4-qsa-tok-f.cuh"

static_assert(WARP_SIZE == 32, "the lanes and ballots of these kernels are for wave32");

static constexpr int FY_SL = (int) QWEN4_QSA_TOK_FY_SL;

// the cell whose K / V row key slot j (j >= 0) of the own list L (n entries) loads, or -1 (nothing is loaded, the halves are +0):
// entry j when j < n and it is a cell; for a padding slot of the last step (n <= j < 16 * ceil(n / 16)) the H1 source ch1 =
// fc::h1_cell(L, n, n_kv); each entry on its own, so an entry that is not a cell takes nothing from the other entries
static __device__ __forceinline__ int fy_src(const int32_t * __restrict__ L, const int j, const int n, const int n_kv, const int ch1) {
    if (j < n) {
        return fc::own_cell(L, j, n, n_kv);
    }
    return j < 16 * ((n + 15) / 16) ? ch1 : -1;
}

// the row of KV head h of cell c (c from fy_src), nullptr for c = -1
static __device__ __forceinline__ const uint8_t * fy_row(const uint8_t * base, const int c, const int cell_bytes, const int h, const int row_bytes) {
    return c >= 0 ? fc::kv_row(base, c, cell_bytes, h, row_bytes) : nullptr;
}

// the 32 dims at byte off of V row r, or +0 without a load for r == nullptr; rec(r) right after the load (the witness)
template <bool Q8, typename REC>
static __device__ __forceinline__ void fy_vload(fc::vblk<Q8> & v, const uint8_t * __restrict__ r, const int off, const REC & rec) {
    if (r) {
        v.load(r + off);
        rec(r);
    } else {
        v.zero();
    }
}
// the words of the V row of a padding slot ANDed to +0 before the V^T tile is built
template <bool Q8>
static __device__ __forceinline__ void fy_vmask(fc::vblk<Q8> & v, const bool ok) {
    const uint32_t mk = ok ? 0xFFFFFFFFu : 0u;
    if constexpr (Q8) {
        v.c[0] &= mk; v.c[1] &= mk; v.t &= mk;
    } else {
#pragma unroll
        for (int i = 0; i < 4; ++i) v.c[i] &= mk;
    }
}

// test only (WIT): the record of a K / V row load in the witness (qwen4-qsa-tok-fy-limits.h), made right after the load with the address
// the load got (krow::load, fy_kq_q8, fy_kq_f16 and fy_vload load only for a row that is not null); the cell comes from that address.
// e == nullptr (a key slot >= n_pack): the load is counted in *ovf only. part >= 0: K, the bit of the part; part < 0: V, a count.
static __device__ __forceinline__ void fy_wrec(int32_t * e, int32_t * ovf, const uint8_t * base, const uint8_t * row, const int hoff,
        const int cell_bytes, const int part) {
    if (row == nullptr) {
        return;
    }
    if (e == nullptr) {
        atomicAdd(ovf, 1);
        return;
    }
    const int64_t d = (int64_t) (row - base) - hoff;
    e[0] = d >= 0 && d % cell_bytes == 0 ? (int32_t) (d / cell_bytes) : QWEN4_QSA_TOK_FY_WIT_BADROW;
    if (part >= 0) {
        e[1] |= 1 << part;
    } else {
        e[1] += 1;
    }
}

// the KQ chain of a step on Q8_0: the halves of this row ANDed with mcur; part i of the next row goes out right after part i of this row
// is used (nxt == nullptr: +0, no load)
static __device__ __forceinline__ fc_f8 fy_kq_q8(fc::krow<true> & kr, const _Float16 * __restrict__ qb, const uint8_t * __restrict__ nxt,
        const bool has_nxt, const uint32_t mcur) {
    fc_f8 S;
#pragma unroll
    for (int v = 0; v < 8; ++v) S[v] = 0.0f;
#pragma unroll
    for (int k = 0; k < 16; ++k) {
        const fc_h16 a = kr.p[k / 4].ktile(k % 4, mcur);
        const fc_h16 b = fc_as_h16(fc_ld_u8(qb + 16 * k));
        S = fc::wmma_f32(a, b, S);
        if (k % 4 == 3 && has_nxt) kr.load_part(nxt, k / 4);
    }
    return S;
}
// the KQ chain of a step on F16: the words of the row ANDed with mcur (row == nullptr: +0, no load); wk(row, chunk) after each load of
// 4 d-steps (the witness)
template <typename WK>
static __device__ __forceinline__ fc_f8 fy_kq_f16(const uint8_t * __restrict__ row, const _Float16 * __restrict__ qb, const uint32_t mcur,
        const WK & wk) {
    fc_f8 S;
#pragma unroll
    for (int v = 0; v < 8; ++v) S[v] = 0.0f;
    fc_u8 buf[2][4];
    const auto ldc = [&](fc_u8 (&b)[4], const int c) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (row) b[j] = fc_ld_u8(row + 32 * (4 * c + j));
            else b[j] = fc_u8{0, 0, 0, 0, 0, 0, 0, 0};
        }
        if (row) wk(row, c);
    };
    ldc(buf[0], 0);
    ldc(buf[1], 1);
#pragma unroll
    for (int c = 0; c < 4; ++c) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int k = 4 * c + j;
            fc_u8 x = buf[c % 2][j];
            x &= mcur;
            S = fc::wmma_f32(fc_as_h16(x), fc_as_h16(fc_ld_u8(qb + 16 * k)), S);
        }
        if (c + 2 < 4) ldc(buf[c % 2], c + 2);
    }
    return S;
}

// branch-free step bodies (the same bits as fc::mask_amax and a skipped O *= sc): the select runs for every step, the skip of
// O *= sc (sc == 1 in every lane) is a select on the product
static __device__ __forceinline__ float mask_amax_bf(fc_f8 & S, const int nvalid) {
    const int lh = threadIdx.x / 16;
#pragma unroll
    for (int v = 0; v < 8; ++v) S[v] = (2 * v + lh < nvalid) ? S[v] : -INFINITY;
    const float smax = fmaxf(fmaxf(fmaxf(S[0], S[1]), fmaxf(S[2], S[3])), fmaxf(fmaxf(S[4], S[5]), fmaxf(S[6], S[7])));
    return smax + fc::OFF;
}
static __device__ __forceinline__ void oscale_bf(fc_f8 & O0, fc_f8 & O1, const float sc) {
    const bool any = __builtin_amdgcn_ballot_w32(sc != 1.0f) != 0u;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        const float a = O0[e] * sc, b = O1[e] * sc;
        O0[e] = any ? a : O0[e];
        O1[e] = any ? b : O1[e];
    }
}

// Y1: the S of every step into the S buffer. Grid (n_head_kv, T, chunks), block (32, NW1); chunk c = steps c*2*NW1 .. c*2*NW1 + 2*NW1 - 1,
// warp w the steps 2w, 2w + 1 of it. Lanes of columns 0-7 store their 8 f32 (columns 8-15 read column n - 8 in the PV kernels).
// WIT (test only): the witness of the K loads and of this kernel in wit.
template <bool Q8, int NW1, bool WIT>
static __global__ __launch_bounds__(32 * NW1) void qwen4_qsa_tok_y1(const float * __restrict__ q, const uint8_t * __restrict__ K,
        const int32_t * __restrict__ rows, const int32_t * __restrict__ n_t_arr, float * __restrict__ sbuf, const int n_pack,
        const int n_kv, const int cell_bytes, const int row_bytes, const float scale, const int n_head_kv, int32_t * __restrict__ wit) {
    constexpr int SPC = 2 * NW1;
    __shared__ __align__(16) _Float16 Ql[8 * fc::QSTR];
    const int h = blockIdx.x, t = blockIdx.y, c = blockIdx.z;
    const int w = threadIdx.y, l = threadIdx.x, tid = w * 32 + l, m16 = l % 16;
    if constexpr (WIT) {
        if (h == 0 && t == 0 && c == 0 && tid == 0) wit[0] = qwen4_qsa_tok_fy_wit_id(QWEN4_QSA_TOK_FY_WIT_S, Q8);
    }
    const int n_t = fc::own_len(n_t_arr[t], n_pack);
    const int32_t * rt = rows + size_t(t) * n_pack;
    const int ns = (n_t + 15) / 16;
    if (c * SPC >= ns) return;   // block-uniform
    const int s0 = c * SPC + 2 * w;
    const int i0 = 16 * s0 + m16, i1 = i0 + 16;
    // the cells of both key slots first (one wait covers them and the Q loads below); no entry past n_t is read
    const int ch1 = fc::h1_cell(rt, n_t, n_kv);
    const int c0 = fy_src(rt, i0, n_t, n_kv, ch1);
    const int c1 = fy_src(rt, i1, n_t, n_kv, ch1);
    const int nsp = n_pack / 16;
    float * sb = sbuf + (size_t(t) * n_head_kv + h) * size_t(nsp) * FY_SL;
    {
        const _Float16 sh = (_Float16) scale;
        const float * q_tok = q + size_t(t) * 16 * 256;
        for (int i = tid; i < 8 * 64; i += 32 * NW1) {
            const int cc = i / 64, d4 = (i % 64) * 4;
            const float4 x = *(const float4 *) (q_tok + (8 * h + cc) * 256 + d4);
            Ql[cc * fc::QSTR + d4 + 0] = sh * (_Float16) x.x;
            Ql[cc * fc::QSTR + d4 + 1] = sh * (_Float16) x.y;
            Ql[cc * fc::QSTR + d4 + 2] = sh * (_Float16) x.z;
            Ql[cc * fc::QSTR + d4 + 3] = sh * (_Float16) x.w;
        }
    }
    // a key slot without a cell loads nothing (+0 halves); the halves of a padding slot are ANDed to +0
    const uint8_t * p0 = fy_row(K, c0, cell_bytes, h, row_bytes);
    const uint8_t * p1 = fy_row(K, c1, cell_bytes, h, row_bytes);
    const uint32_t mk0 = i0 < n_t ? 0xFFFFFFFFu : 0u, mk1 = i1 < n_t ? 0xFFFFFFFFu : 0u;
    // the witness of the K row loads of key slot j by this lane's half-wave
    [[maybe_unused]] const auto wk = [&](const int j, const uint8_t * row, const int part) {
        if constexpr (WIT) {
            fy_wrec(j < n_pack ? wit + qwen4_qsa_tok_fy_wit_k(n_head_kv, n_pack, t, h, j, l / 16) : nullptr, wit + 2, K, row,
                h * row_bytes, cell_bytes, part);
        }
    };
    [[maybe_unused]] fc::krow<true> kr;
    if constexpr (Q8) {
        kr.load(p0);
        if (p0) {
#pragma unroll
            for (int i = 0; i < 4; ++i) wk(i0, p0, i);   // krow::load loads the 4 parts of p0
        }
    }
    __syncthreads();
#pragma unroll
    for (int u = 0; u < 2; ++u) {
        const int s = s0 + u;
        if (s >= ns) break;   // wave-uniform
        fc_f8 S;
        const _Float16 * qb = Ql + (l % 8) * fc::QSTR;
        if constexpr (Q8) {
            S = fy_kq_q8(kr, qb, p1, u == 0, u == 0 ? mk0 : mk1);
            if (u == 0 && p1) {
#pragma unroll
                for (int i = 0; i < 4; ++i) wk(i1, p1, i);   // fy_kq_q8 loaded the 4 parts of p1 (has_nxt)
            }
        } else {
            S = fy_kq_f16(u == 0 ? p0 : p1, qb, u == 0 ? mk0 : mk1, [&](const uint8_t * row, const int part) { wk(u == 0 ? i0 : i1, row, part); });
        }
        if (m16 < 8) {
            float4 * d = (float4 *) (sb + size_t(s) * FY_SL + ((l / 16) * 8 + m16) * 8);
            d[0] = make_float4(S[0], S[1], S[2], S[3]);
            d[1] = make_float4(S[4], S[5], S[6], S[7]);
        }
    }
}

// the V loads of the PV kernels: lane (qq = l / 8, mm = l % 8) takes rows 2mm, 2mm + 1 of step g0 + qq (ok: a key slot of the list,
// not padding), and the lane's 8 S values of the 4 steps g0 .. g0 + 3 (a step >= ns reads the last written step and is never used)
template <bool Q8>
struct fy_buf {
    fc::vblk<Q8> v[2];
    fc_f8 S[4];
    bool ok[2];
};

// Yp1 / Yb: the PV of the steps of one (token, KV head); grid (n_head_kv, T, 8 / NWX), block (32, NWX); warp w of CTA z runs slab
// p = z * NWX + w. BF: branch-free step bodies (Yb). WIT (test only): the witness of the V loads and of this kernel in wit.
template <bool Q8, int NWX, bool BF, bool WIT>
static __global__ __launch_bounds__(32 * NWX) void qwen4_qsa_tok_y2(const uint8_t * __restrict__ V, const int32_t * __restrict__ rows,
        const int32_t * __restrict__ n_t_arr, const float * __restrict__ sbuf, float * __restrict__ out, const int n_pack, const int n_kv,
        const int cell_bytes, const int row_bytes, const int n_head_kv, int32_t * __restrict__ wit) {
    __shared__ __align__(16) uint32_t TA[NWX][4][fc::TAS];
    __shared__ int32_t RL[QWEN4_QSA_TOK_F_Y_MAX_PACK];
    const int h = blockIdx.x, t = blockIdx.y;
    const int w = threadIdx.y, l = threadIdx.x, tid = w * 32 + l, m16 = l % 16, lh = l / 16;
    const int p = blockIdx.z * NWX + w;
    if constexpr (WIT) {
        if (h == 0 && t == 0 && blockIdx.z == 0 && tid == 0) wit[1] = qwen4_qsa_tok_fy_wit_id(BF ? QWEN4_QSA_TOK_FORM_YB2 : QWEN4_QSA_TOK_FORM_YP1, Q8);
    }
    const int n_t = fc::own_len(n_t_arr[t], n_pack);
    {
        const int32_t * rt = rows + size_t(t) * n_pack;
        for (int i = tid; i < n_t; i += 32 * NWX) RL[i] = rt[i];
    }
    const int ns = (n_t + 15) / 16;
    __syncthreads();
    const int voff = Q8 ? p * 34 : p * 64;
    const int nsp = n_pack / 16;
    // the lanes of columns 8-15 read the S of column n - 8 (rule M): mask_amax / softmax_own get the mirrored S
    const float * sb = sbuf + (size_t(t) * n_head_kv + h) * size_t(nsp) * FY_SL + (lh * 8 + (m16 & 7)) * 8;
    const int mm = l % 8, qq = l / 8;
    // the H1 source of the padding slots of the last step
    const int ch1 = fc::h1_cell(RL, n_t, n_kv);
    const auto ld = [&](fy_buf<Q8> & b, const int g0) {
        const int s = g0 + qq;
#pragma unroll
        for (int x = 0; x < 2; ++x) {
            const int j = 16 * s + 2 * mm + x;
            b.ok[x] = j < n_t;
            fy_vload<Q8>(b.v[x], fy_row(V, fy_src(RL, j, n_t, n_kv, ch1), cell_bytes, h, row_bytes), voff, [&](const uint8_t * r) {
                if constexpr (WIT) {
                    fy_wrec(j < n_pack ? wit + qwen4_qsa_tok_fy_wit_v(gridDim.y, n_head_kv, n_pack, t, h, p, j) : nullptr, wit + 3, V, r,
                        h * row_bytes, cell_bytes, -1);
                }
            });
        }
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float4 * src = (const float4 *) (sb + size_t(min(g0 + k, ns - 1)) * FY_SL);   // a step >= ns: the last written one, never used
            const float4 a = src[0], c = src[1];
            b.S[k][0] = a.x; b.S[k][1] = a.y; b.S[k][2] = a.z; b.S[k][3] = a.w;
            b.S[k][4] = c.x; b.S[k][5] = c.y; b.S[k][6] = c.z; b.S[k][7] = c.w;
        }
    };
    fc_f8 O0, O1;
#pragma unroll
    for (int e = 0; e < 8; ++e) { O0[e] = 0.0f; O1[e] = 0.0f; }
    float m = -FLT_MAX / 2.0f, rs = 0.0f;
    const auto step = [&](const fc_f8 & Sin, const int s, const int k) {
        fc_f8 S = Sin;
        const float a = BF ? mask_amax_bf(S, min(16, n_t - 16 * s)) : fc::mask_amax(S, min(16, n_t - 16 * s));
        float sc, rsa, mn;
        const fc_u8 Bw = fc::softmax_own(S, m, a, sc, rsa, mn);
        m = mn;
        rs = fmaf(sc, rs, rsa);
        const fc_h16 B = fc_as_h16(Bw);
        const fc_h16 alo = fc_as_h16(fc_ld_u8(&TA[w][k][m16 * 16]));
        const fc_h16 ahi = fc_as_h16(fc_ld_u8(&TA[w][k][m16 * 16 + 8]));
        if constexpr (BF) {
            oscale_bf(O0, O1, sc);
        } else {
            if (__builtin_amdgcn_ballot_w32(sc != 1.0f) != 0u) {
#pragma unroll
                for (int e = 0; e < 8; ++e) { O0[e] = O0[e] * sc; O1[e] = O1[e] * sc; }
            }
        }
        O0 = fc::wmma_f32(alo, B, O0);
        O1 = fc::wmma_f32(ahi, B, O1);
    };
    const auto group = [&](fy_buf<Q8> & b, const int g0) {
        fc::wave_sync();
        b.v[0].use();
        b.v[1].use();
        fy_vmask<Q8>(b.v[0], b.ok[0]);
        fy_vmask<Q8>(b.v[1], b.ok[1]);
        fc::vstore(&TA[w][qq][0] + mm, b.v[0], b.v[1]);
        fc::wave_sync();
        if (BF && g0 + 4 <= ns) {
#pragma unroll
            for (int k = 0; k < 4; ++k) step(b.S[k], g0 + k, k);
        } else {
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                if (g0 + k >= ns) break;   // wave-uniform
                step(b.S[k], g0 + k, k);
            }
        }
    };
    // an empty list (block-uniform) reads no list entry, S or V: O and rs stay +0 and the finalizer gives NaN
    if (ns > 0) {
        fy_buf<Q8> A, B;
        ld(A, 0);
        for (int g0 = 0; g0 < ns; g0 += 8) {
            ld(B, g0 + 4);
            group(A, g0);
            if (g0 + 4 >= ns) break;
            ld(A, g0 + 8);
            group(B, g0 + 4);
        }
    }
    const float rst = rs + __shfl_xor(rs, 16, 32);
    if (m16 < 8) {
        float * o = out + (size_t(t) * 16 + 8 * h + m16) * 256;
#pragma unroll
        for (int v = 0; v < 8; ++v) {
            const int d = 32 * p + 4 * v + 2 * lh;
            float2 r;
            r.x = O0[v] / rst;
            r.y = O1[v] / rst;
            *(float2 *) (o + d) = r;
        }
    }
}

// SW: the PV of one (token, KV head) with NW warps per CTA (slab z * NW + w), 8 / NW CTAs; every CTA runs the softmax of the steps
// itself (the same operations on the same values in every CTA): per segment of SEG = 2 * NW steps, warp w masks its steps 2w, 2w + 1,
// then walks the m chain of the segment and writes P, sc, rs_add of its steps to LDS; then every warp runs the PV of its slab over the
// segment's steps in order (branch-free on full segments). WIT (test only): the witness of the V loads and of this kernel in wit.
template <bool Q8, int NW, bool WIT>
static __global__ __launch_bounds__(32 * NW, 1) void qwen4_qsa_tok_sw(const uint8_t * __restrict__ V, const int32_t * __restrict__ rows,
        const int32_t * __restrict__ n_t_arr, const float * __restrict__ sbuf, float * __restrict__ out, const int n_pack, const int n_kv,
        const int cell_bytes, const int row_bytes, const int n_head_kv, int32_t * __restrict__ wit) {
    constexpr int SEG = 2 * NW, NG = SEG / 4;
    static_assert(NG >= 1, "NW >= 2");
    struct smv {
        float    amax[SEG][32];
        uint32_t PB[SEG][16][8];
        float    SC[SEG][32];
        float    RS[SEG][32];
        uint32_t TA[NW][4][fc::TAS];
    };
    __shared__ __align__(16) smv sm;
    const int h = blockIdx.x, t = blockIdx.y;
    const int w = threadIdx.y, l = threadIdx.x, m16 = l % 16, lh = l / 16;
    const int slab = blockIdx.z * NW + w;
    if constexpr (WIT) {
        if (h == 0 && t == 0 && blockIdx.z == 0 && w == 0 && l == 0) wit[1] = qwen4_qsa_tok_fy_wit_id(QWEN4_QSA_TOK_FORM_SW4, Q8);
    }
    const int n = fc::own_len(n_t_arr[t], n_pack);
    const int32_t * rt = rows + size_t(t) * n_pack;
    const int E = (n + 15) / 16;
    const int voff = Q8 ? slab * 34 : slab * 64;
    const int nsp = n_pack / 16;
    // the lanes of columns 8-15 read the S of column n - 8 (rule M): mask_amax / softmax_own get the mirrored S
    const float * sbl = sbuf + (size_t(t) * n_head_kv + h) * size_t(nsp) * FY_SL + (lh * 8 + (m16 & 7)) * 8;
    // the H1 source of the padding slots of the last step
    const int ch1 = fc::h1_cell(rt, n, n_kv);
    fc_f8 O0, O1;
#pragma unroll
    for (int e = 0; e < 8; ++e) { O0[e] = 0.0f; O1[e] = 0.0f; }
    float m  = -FLT_MAX / 2.0f;
    float rs = 0.0f;
    const int mm = l % 8, qq = l / 8;
    // the cells (fy_src) of the rows 2mm, 2mm + 1 of step e0 + 4g + qq
    const auto ijob = [&](int (&ix)[2], const int e0, const int g) {
        const int e = e0 + 4 * g + qq;
#pragma unroll
        for (int x = 0; x < 2; ++x) {
            ix[x] = fy_src(rt, 16 * e + 2 * mm + x, n, n_kv, ch1);
        }
    };
    // the V blocks of those rows (ijob of the same e0, g); okv: a key slot of the list, not padding
    const auto vjob = [&](fc::vblk<Q8> (&jb)[2], const int (&ix)[2], bool (&okv)[2], const int e0, const int g) {
        const int e = e0 + 4 * g + qq;
#pragma unroll
        for (int x = 0; x < 2; ++x) {
            const int j = 16 * e + 2 * mm + x;
            okv[x] = j < n;
            fy_vload<Q8>(jb[x], fy_row(V, ix[x], cell_bytes, h, row_bytes), voff, [&](const uint8_t * r) {
                if constexpr (WIT) {
                    fy_wrec(j < n_pack ? wit + qwen4_qsa_tok_fy_wit_v(gridDim.y, n_head_kv, n_pack, t, h, slab, j) : nullptr, wit + 3, V, r,
                        h * row_bytes, cell_bytes, -1);
                }
            });
        }
    };
    const auto sload = [&](fc_f8 (&Sx)[2], const int e0) {
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            const int s = e0 + 2 * w + u;
            const float4 * src = (const float4 *) (sbl + size_t(min(s, E - 1)) * FY_SL);   // a step >= E: the last written one, never used
            const float4 a = src[0], c = src[1];
            Sx[u][0] = a.x; Sx[u][1] = a.y; Sx[u][2] = a.z; Sx[u][3] = a.w;
            Sx[u][4] = c.x; Sx[u][5] = c.y; Sx[u][6] = c.z; Sx[u][7] = c.w;
        }
    };
    // an empty list (block-uniform) reads no list entry, S or V: O and rs stay +0 and the finalizer gives NaN
    if (E > 0) {
        fc::vblk<Q8> vb[NG][2];
        int ix[NG][2];
        bool okv[NG][2];
        fc_f8 Sn[2];
#pragma unroll
        for (int g = 0; g < NG; ++g) ijob(ix[g], 0, g);
#pragma unroll
        for (int g = 0; g < NG; ++g) { vjob(vb[g], ix[g], okv[g], 0, g); ijob(ix[g], SEG, g); }
        sload(Sn, 0);
        for (int e0 = 0; e0 < E; e0 += SEG) {
            fc_f8 S[2];
            float A[2] = { 0.0f, 0.0f };
#pragma unroll
            for (int u = 0; u < 2; ++u) {
                const int e = e0 + 2 * w + u;
                S[u] = Sn[u];
                if (e < E) {
                    A[u] = fc::mask_amax(S[u], min(16, n - 16 * e));
                    sm.amax[2 * w + u][l] = A[u];
                }
            }
            __syncthreads();
            {
                float mr = m;
                for (int e2 = 0; e2 < 2 * w && e0 + e2 < E; ++e2) mr = fc::m_step(mr, sm.amax[e2][l]);
#pragma unroll
                for (int u = 0; u < 2; ++u) {
                    const int e2 = 2 * w + u;
                    if (e0 + e2 < E) {
                        float sc, rsa, mn;
                        const fc_u8 Bw = fc::softmax_own(S[u], mr, A[u], sc, rsa, mn);
                        if (l < 16) {
                            uint4 * pb = (uint4 *) &sm.PB[e2][l][0];
                            pb[0] = make_uint4(Bw[0], Bw[1], Bw[2], Bw[3]);
                            pb[1] = make_uint4(Bw[4], Bw[5], Bw[6], Bw[7]);
                        }
                        sm.SC[e2][l] = sc;
                        sm.RS[e2][l] = rsa;
                        mr = mn;
                    }
                }
                for (int e2 = 2 * w + 2; e2 < SEG && e0 + e2 < E; ++e2) mr = fc::m_step(mr, sm.amax[e2][l]);
                m = mr;
            }
            __syncthreads();
            sload(Sn, e0 + SEG);
            const int nent = min(SEG, E - e0);
            const auto pent = [&](const int e2, const int k) {
                const float sc = sm.SC[e2][l];
                rs = fmaf(sc, rs, sm.RS[e2][l]);
                const fc_h16 B = fc_as_h16(fc_ld_u8(&sm.PB[e2][m16][0]));
                const fc_h16 alo = fc_as_h16(fc_ld_u8(&sm.TA[w][k][m16 * 16]));
                const fc_h16 ahi = fc_as_h16(fc_ld_u8(&sm.TA[w][k][m16 * 16 + 8]));
                oscale_bf(O0, O1, sc);
                O0 = fc::wmma_f32(alo, B, O0);
                O1 = fc::wmma_f32(ahi, B, O1);
            };
#pragma unroll
            for (int g = 0; g < NG; ++g) {
                fc::wave_sync();
                vb[g][0].use();
                vb[g][1].use();
                fy_vmask<Q8>(vb[g][0], okv[g][0]);
                fy_vmask<Q8>(vb[g][1], okv[g][1]);
                fc::vstore(&sm.TA[w][qq][0] + mm, vb[g][0], vb[g][1]);
                fc::wave_sync();
                vjob(vb[g], ix[g], okv[g], e0 + SEG, g);
                ijob(ix[g], e0 + 2 * SEG, g);
                if (nent == SEG) {
#pragma unroll
                    for (int k = 0; k < 4; ++k) pent(4 * g + k, k);
                } else {
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        if (4 * g + k >= nent) break;   // wave-uniform
                        pent(4 * g + k, k);
                    }
                }
            }
        }
    }
    const float rst = rs + __shfl_xor(rs, 16, 32);
    if (m16 < 8) {
        float * o = out + (size_t(t) * 16 + 8 * h + m16) * 256;
#pragma unroll
        for (int v = 0; v < 8; ++v) {
            const int d = 32 * slab + 4 * v + 2 * lh;
            float2 r;
            r.x = O0[v] / rst;
            r.y = O1[v] / rst;
            *(float2 *) (o + d) = r;
        }
    }
}

const char * qwen4_qsa_tok_fy(int form, const qwen4_qsa_tok_f_shape & s, const float * q, const uint8_t * K, const uint8_t * V,
        const int32_t * rows, const int32_t * n_t, float * sbuf, float * out, float scale, cudaStream_t stream, int32_t * wit) {
    const char * why = qwen4_qsa_tok_fy_refusal(s, form);
    if (why != nullptr) {
        return why;
    }
    if (ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size != 32) {
        return "the device does not run wave32";
    }
    if (s.n_tok == 0) {
        return nullptr;
    }
    if (q == nullptr || K == nullptr || V == nullptr || rows == nullptr || n_t == nullptr || sbuf == nullptr || out == nullptr) {
        return "a null pointer";
    }
    // float4 loads of q and of the S buffer, float2 stores of out, 16-byte loads of F16 K / V rows, 4-byte words of Q8_0 parts
    const uintptr_t kv_align = s.q8 ? 4 : 16;
    if ((uintptr_t) q % 16 != 0 || (uintptr_t) sbuf % 16 != 0 || (uintptr_t) out % 8 != 0 || (uintptr_t) rows % 4 != 0 ||
        (uintptr_t) n_t % 4 != 0 || (uintptr_t) K % kv_align != 0 || (uintptr_t) V % kv_align != 0 || (uintptr_t) wit % 4 != 0) {
        return "a pointer not aligned for its loads";
    }
    // the refusal took every extent into the int domain
    const int n_tok      = (int) s.n_tok;
    const int n_pack     = (int) s.n_pack;
    const int n_kv       = (int) s.n_kv;
    const int cell_bytes = (int) s.cell_bytes;
    const int row_bytes  = (int) s.row_bytes;
    const int n_head_kv  = (int) s.n_head_kv;
    constexpr int NW1 = 4;
    const int nch = (n_pack / 16 + 2 * NW1 - 1) / (2 * NW1);
    // one dispatch for the kernels and for their witness instances (WIT)
    const auto run = [&](auto q8c, auto witc) {
        constexpr bool Q8  = decltype(q8c)::value;
        constexpr bool WIT = decltype(witc)::value;
        qwen4_qsa_tok_y1<Q8, NW1, WIT><<<dim3(n_head_kv, n_tok, nch), dim3(32, NW1), 0, stream>>>(q, K, rows, n_t, sbuf, n_pack, n_kv,
            cell_bytes, row_bytes, scale, n_head_kv, wit);
        CUDA_CHECK(cudaGetLastError());
        if (form == QWEN4_QSA_TOK_FY_YP1) {
            qwen4_qsa_tok_y2<Q8, 2, false, WIT><<<dim3(n_head_kv, n_tok, 4), dim3(32, 2), 0, stream>>>(V, rows, n_t, sbuf, out, n_pack, n_kv,
                cell_bytes, row_bytes, n_head_kv, wit);
        } else if (form == QWEN4_QSA_TOK_FY_YB2) {
            qwen4_qsa_tok_y2<Q8, 2, true, WIT><<<dim3(n_head_kv, n_tok, 4), dim3(32, 2), 0, stream>>>(V, rows, n_t, sbuf, out, n_pack, n_kv,
                cell_bytes, row_bytes, n_head_kv, wit);
        } else {
            qwen4_qsa_tok_sw<Q8, 4, WIT><<<dim3(n_head_kv, n_tok, 2), dim3(32, 4), 0, stream>>>(V, rows, n_t, sbuf, out, n_pack, n_kv,
                cell_bytes, row_bytes, n_head_kv, wit);
        }
        CUDA_CHECK(cudaGetLastError());
    };
    if (wit == nullptr) {
        if (s.q8) {
            run(std::true_type(), std::false_type());
        } else {
            run(std::false_type(), std::false_type());
        }
    } else {
        if (s.q8) {
            run(std::true_type(), std::true_type());
        } else {
            run(std::false_type(), std::true_type());
        }
    }
    return nullptr;
}

#endif // defined(GGML_USE_HIP) && defined(GGML_HIP_GFX1103_FAST)
