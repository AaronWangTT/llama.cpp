#include "qwen4-qsa-tok-fs.cuh"

#if defined(GGML_USE_HIP) && defined(GGML_HIP_GFX1103_FAST)
#include "qwen4-qsa-tok-f.cuh"

// Om and Form S. Every value that reaches an output comes from the operations of qwen4-qsa-tok-f.cuh on the same operand halves at the
// same WMMA places, in the same order; only where an operand comes from (global, LDS) and which wave runs it differ. The list rules of
// qwen4-qsa-tok-f.cuh: the first n = own_len(n_t, n_pack) entries are read, an entry is an address only when it is a cell of [0, n_kv),
// and its K / V halves are +0 otherwise (its S is +0 and it takes softmax mass; the caller refuses such a list). Om and Form S give the
// same bits for any list.

// Om: one wave per (token, KV head), block (32, 2) = the two KV heads of a token, operands from global memory per lane
template <bool Q8>
static __global__ __launch_bounds__(64) void qwen4_qsa_tok_om(const float * __restrict__ q, const uint8_t * __restrict__ K,
        const uint8_t * __restrict__ V, const int32_t * __restrict__ rows, const int32_t * __restrict__ n_t_arr, float * __restrict__ out,
        const int n_pack, const int cell_bytes, const int row_bytes, const float scale, const int n_kv) {
    const int t = blockIdx.x, h = threadIdx.y;
    const int l = threadIdx.x, m = l % 16;
    fc_h16 Qb[16];
    fc::q_tiles(Qb, q + size_t(t) * 16 * 256, h, scale);
    fc::state st;
    st.init();
    const int32_t * L = rows + size_t(t) * n_pack;
    const int n = fc::own_len(n_t_arr[t], n_pack);
    for (int s0 = 0; s0 < n; s0 += 16) {
        const int nv = min(16, n - s0);
        const uint8_t * rk = m < nv && qwen4_qsa_tok_f_cell(L[s0 + m], n_kv) ? K + size_t(L[s0 + m]) * cell_bytes + size_t(h) * row_bytes : nullptr;
        fc_f8 S;
        if constexpr (Q8) {
            S = fc::kq([&](int k) { return fc::k_tile_q8(rk, k); }, [&](int k) { return Qb[k]; });
        } else {
            S = fc::kq([&](int k) {
                fc_h16 a;
                if (rk == nullptr) {
#pragma unroll
                    for (int e = 0; e < 16; ++e) a[e] = (_Float16) 0.0f;
                } else {
                    a = fc_as_h16(fc_ld_u8(rk + 32 * k));
                }
                return a;
            }, [&](int k) { return Qb[k]; });
        }
        fc::smirror(S);
        float sc;
        const fc_h16 B = fc::softmax(S, st, nv, sc);
        const auto vf = [&](int i, uint32_t (&wv)[16]) {
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                uint32_t wd = 0;
                if (j < nv && qwen4_qsa_tok_f_cell(L[s0 + j], n_kv)) {
                    if constexpr (Q8) {
                        const uint8_t * blk = V + size_t(L[s0 + j]) * cell_bytes + size_t(h) * row_bytes + i * 34;
                        const _Float16 d = __builtin_bit_cast(_Float16, *(const uint16_t *) blk);
                        wd = fc::dq2(int8_t(blk[2 + 2 * m]), int8_t(blk[3 + 2 * m]), d);
                    } else {
                        wd = *(const uint32_t *) (V + size_t(L[s0 + j]) * cell_bytes + size_t(h) * row_bytes + 64 * i + 4 * m);
                    }
                }
                wv[j] = wd;
            }
        };
        fc::pv(st, sc, B, vf);
    }
    fc::finish(st, out + size_t(t) * 16 * 256, h);
}

// Form S: one block of 8 waves per (token, KV head). The own list is cut in segments of 16 steps of 16 entries.
//   phase A: wave w runs the KQ chain of the steps 2w and 2w + 1 of the segment, rule M, the padding mask, and writes a = max + OFF.
//   phase B: each wave walks the m chain over the segment's steps in order and runs the softmax of its own two steps (B words, sc and
//            rs_add to LDS).
//   phase C: wave w runs the PV of its slab w over the segment's steps in order: O *= sc (skipped when sc == 1 in every lane), then the
//            two f32 WMMAs with the V^T tiles staged in LDS. rs = fmaf(sc, rs, rs_add) runs in step order in every wave.
//   end:     out = O / (rs + rs of lane ^ 16) for the lanes of columns 0-7.
// H1 padding: a padding slot of the last step loads entry 0 when it is a cell and its K halves and V words are ANDed to +0 at use;
// the steps >= ns and an empty list load nothing. Two barriers per segment (after phase A, after phase B).
static constexpr int QWEN4_QSA_TOK_FS_NW = 8;

struct qwen4_qsa_tok_fs_smem {
    static constexpr int NW  = QWEN4_QSA_TOK_FS_NW;
    static constexpr int SEG = 2 * NW;
    _Float16 Ql[8 * fc::QSTR];
    float    amax[SEG][32];
    uint32_t PB[SEG][16][8];
    float    SC[SEG][32];
    float    RS[SEG][32];
    uint32_t TA[NW][4][fc::TAS]; // per wave 4 (step, slab) V^T tiles of 16 x 32 halves
};

// the KQ chain of one Q8_0 step from the K row parts kr (Q from LDS); nxt: part i of the next row is loaded right after part i of this
// row is used. MK: the 17 words of part k / 4 are ANDed with mcur before their first use (H1 padding: +0 halves). Inline without
// static, as the functions of qwen4-qsa-tok-f.cuh (with static, Form S compiles to other code than the prototype's).
template <bool MK>
__device__ __forceinline__ fc_f8 qwen4_qsa_tok_fs_kq_q8(fc::krow<true> & kr, const _Float16 * __restrict__ ql,
        const uint8_t * __restrict__ nxt, const bool has_nxt, const uint32_t mcur) {
    fc_f8 S;
#pragma unroll
    for (int v = 0; v < 8; ++v) S[v] = 0.0f;
#pragma unroll
    for (int k = 0; k < 16; ++k) {
        if constexpr (MK) {
            if (k % 4 == 0) {
#pragma unroll
                for (int j = 0; j < 17; ++j) kr.p[k / 4].wd[j] &= mcur;
            }
        }
        const fc_h16 a = kr.tile(k);
        const fc_h16 b = fc::q_tile_lds(ql, k);
        S = fc::wmma_f32(a, b, S);
        if (k % 4 == 3 && has_nxt) kr.load_part(nxt, k / 4);
    }
    return S;
}

// the KQ chain of one F16 step: the A tile of d-step k = 32 bytes of the row at 32k, loaded in 4 chunks of 4 d-steps, double-buffered;
// row == nullptr: +0. MK: each A tile ANDed with mcur.
template <bool MK>
__device__ __forceinline__ fc_f8 qwen4_qsa_tok_fs_kq_f16(const uint8_t * __restrict__ row, const _Float16 * __restrict__ ql,
        const uint32_t mcur) {
    fc_f8 S;
#pragma unroll
    for (int v = 0; v < 8; ++v) S[v] = 0.0f;
    fc_u8 buf[2][4];
    const auto ld = [&](fc_u8 (&b)[4], const int c) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (row) b[j] = fc_ld_u8(row + 32 * (4 * c + j));
            else b[j] = fc_u8{0, 0, 0, 0, 0, 0, 0, 0};
        }
    };
    ld(buf[0], 0);
    ld(buf[1], 1);
#pragma unroll
    for (int c = 0; c < 4; ++c) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int k = 4 * c + j;
            fc_u8 x = buf[c % 2][j];
            if constexpr (MK) x &= mcur;
            const fc_h16 a = fc_as_h16(x), b = fc::q_tile_lds(ql, k);
            S = fc::wmma_f32(a, b, S);
        }
        if (c + 2 < 4) ld(buf[c % 2], c + 2);
    }
    return S;
}

// grid (n_head_kv, n_tok), block (32, 8)
template <bool Q8>
static __global__ __launch_bounds__(32 * QWEN4_QSA_TOK_FS_NW, 1) void qwen4_qsa_tok_sm(const float * __restrict__ q,
        const uint8_t * __restrict__ K, const uint8_t * __restrict__ V, const int32_t * __restrict__ rows,
        const int32_t * __restrict__ n_t_arr, float * __restrict__ out, const int n_pack, const int cell_bytes, const int row_bytes,
        const float scale, const int n_kv) {
    constexpr int NW  = QWEN4_QSA_TOK_FS_NW;
    constexpr int SEG = 2 * NW;
    constexpr int SPW = 8 / NW;
    constexpr int QSTR = fc::QSTR;
    __shared__ __align__(16) qwen4_qsa_tok_fs_smem sm;
    const int h = blockIdx.x, t = blockIdx.y;
    const int w = threadIdx.y, l = threadIdx.x, tid = w * 32 + l, m16 = l % 16;
    const int n_t = fc::own_len(n_t_arr[t], n_pack);
    const int ns = (n_t + 15) / 16;
    const int32_t * rt = rows + size_t(t) * n_pack;
    // Q halves of the 8 heads of KV head h (the arithmetic of fc::q_to_lds)
    {
        const _Float16 sh = (_Float16) scale;
        const float * q_tok = q + size_t(t) * 16 * 256;
        for (int i = tid; i < 8 * 64; i += 32 * NW) {
            const int c = i / 64, d4 = (i % 64) * 4;
            const float4 x = *(const float4 *) (q_tok + (8 * h + c) * 256 + d4);
            sm.Ql[c * QSTR + d4 + 0] = sh * (_Float16) x.x;
            sm.Ql[c * QSTR + d4 + 1] = sh * (_Float16) x.y;
            sm.Ql[c * QSTR + d4 + 2] = sh * (_Float16) x.z;
            sm.Ql[c * QSTR + d4 + 3] = sh * (_Float16) x.w;
        }
    }
    __syncthreads();
    const size_t hoff = size_t(h) * row_bytes;
    // the row of key slot r of step s: an own entry that is a cell, else the H1 source (entry 0 when it is a cell), else nothing
    const auto row_ptr = [&](const uint8_t * base, const int s, const int r) -> const uint8_t * {
        int i;
        if (!qwen4_qsa_tok_f_slot(s, r, ns, i)) return nullptr; // a step past the list, also the prefetch of the next segment
        if (i < n_t) return qwen4_qsa_tok_f_cell(rt[i], n_kv) ? base + size_t(rt[i]) * cell_bytes + hoff : nullptr;
        return qwen4_qsa_tok_f_cell(rt[0], n_kv) ? base + size_t(rt[0]) * cell_bytes + hoff : nullptr; // n_t >= 1 here (s < ns)
    };
    const auto row_mk = [&](const int s, const int r) -> uint32_t { return (s < ns && 16 * s + r < n_t) ? 0xFFFFFFFFu : 0u; };

    fc_f8 O[SPW][2];
#pragma unroll
    for (int j = 0; j < SPW; ++j) {
#pragma unroll
        for (int e = 0; e < 8; ++e) { O[j][0][e] = 0.0f; O[j][1][e] = 0.0f; }
    }
    float m  = -FLT_MAX / 2.0f; // the carried max (fc::state m, per lane)
    float rs = 0.0f;            // fc::state rs (per lane)
    // V jobs: lane (qq = l / 8, mm = l % 8) of group g takes rows 2mm, 2mm + 1 of tile ti = 4g + qq; tile ti = (step ti / SPW, slab ti % SPW)
    const int mm = l % 8, qq = l / 8;
    [[maybe_unused]] fc::krow<true> kr;
    if constexpr (Q8) kr.load(row_ptr(K, 2 * w, m16));
    for (int seg0 = 0; seg0 < ns; seg0 += SEG) {
        fc::vblk<Q8> vb[Q8 ? 4 : 2][2];
        uint32_t vm[Q8 ? 4 : 2][2];
        const auto vjob = [&](fc::vblk<Q8> (&jb)[2], uint32_t (&jm)[2], const int g) {
            const int ti = 4 * g + qq, s = seg0 + ti / SPW, slab = w + NW * (ti % SPW);
            const int off = Q8 ? slab * 34 : slab * 64;
#pragma unroll
            for (int x = 0; x < 2; ++x) {
                const uint8_t * p = row_ptr(V, s, 2 * mm + x);
                if (p) jb[x].load(p + off); else jb[x].zero();
                jm[x] = row_mk(s, 2 * mm + x);
            }
        };
        vjob(vb[0], vm[0], 0);
        vjob(vb[1], vm[1], 1);
        if constexpr (Q8) { vjob(vb[2], vm[2], 2); vjob(vb[3], vm[3], 3); }
        // phase A
        fc_f8 S[2];
        float A[2] = { 0.0f, 0.0f };
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            const int s = seg0 + 2 * w + u;
            if (s < ns) {
                const uint32_t mcur = row_mk(s, m16);
                const bool lastp = 16 * (s + 1) > n_t; // wave-uniform: the step with padding slots
                if constexpr (Q8) {
                    const uint8_t * nx = u == 0 ? row_ptr(K, s + 1, m16) : nullptr;
                    S[u] = qwen4_qsa_tok_fs_kq_q8<true>(kr, sm.Ql, nx, u == 0, mcur);
                } else {
                    if (lastp) S[u] = qwen4_qsa_tok_fs_kq_f16<true>(row_ptr(K, s, m16), sm.Ql, mcur);
                    else S[u] = qwen4_qsa_tok_fs_kq_f16<false>(row_ptr(K, s, m16), sm.Ql, mcur);
                }
                fc::smirror(S[u]);
                A[u] = fc::mask_amax(S[u], min(16, n_t - 16 * s));
                sm.amax[2 * w + u][l] = A[u];
            }
        }
        __syncthreads();
        // phase B: the m chain over the segment's steps in order; the softmax of the own steps 2w, 2w + 1
        {
            float mr = m;
            for (int s2 = 0; s2 < 2 * w && seg0 + s2 < ns; ++s2) mr = fc::m_step(mr, sm.amax[s2][l]);
#pragma unroll
            for (int u = 0; u < 2; ++u) {
                const int s2 = 2 * w + u;
                if (seg0 + s2 < ns) {
                    float sc, rsa, mn;
                    const fc_u8 Bw = fc::softmax_own(S[u], mr, A[u], sc, rsa, mn);
                    if (l < 16) {
                        uint4 * pb = (uint4 *) &sm.PB[s2][l][0];
                        pb[0] = make_uint4(Bw[0], Bw[1], Bw[2], Bw[3]);
                        pb[1] = make_uint4(Bw[4], Bw[5], Bw[6], Bw[7]);
                    }
                    sm.SC[s2][l] = sc;
                    sm.RS[s2][l] = rsa;
                    mr = mn;
                }
            }
            for (int s2 = 2 * w + 2; s2 < SEG && seg0 + s2 < ns; ++s2) mr = fc::m_step(mr, sm.amax[s2][l]);
            m = mr;
        }
        __syncthreads();
        // K of the first own step of the next segment (Q8_0: its parts are in flight during phase C)
        if constexpr (Q8) kr.load(row_ptr(K, seg0 + SEG + 2 * w, m16));
        // phase C
        const int nstep = min(SEG, ns - seg0);
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            fc::vblk<Q8> (&jb)[2] = vb[Q8 ? g : g % 2];
            uint32_t (&jm)[2] = vm[Q8 ? g : g % 2];
            fc::wave_sync();
            jb[0].use();
            jb[1].use();
            jb[0].andm(jm[0]);
            jb[1].andm(jm[1]);
            fc::vstore(&sm.TA[w][qq][0] + mm, jb[0], jb[1]);
            fc::wave_sync();
            if constexpr (!Q8) {
                if (g < 2) vjob(jb, jm, g + 2); // F16: the jobs of groups 2, 3 go out once groups 0, 1 are in LDS
            }
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int ti = 4 * g + k, s2 = ti / SPW, j = ti % SPW;
                if (s2 >= nstep) continue;
                const float sc = sm.SC[s2][l];
                if (j == 0) {
                    rs = fmaf(sc, rs, sm.RS[s2][l]);
                }
                const fc_h16 B = fc_as_h16(fc_ld_u8(&sm.PB[s2][m16][0]));
                const fc_h16 alo = fc_as_h16(fc_ld_u8(&sm.TA[w][k][m16 * 16]));
                const fc_h16 ahi = fc_as_h16(fc_ld_u8(&sm.TA[w][k][m16 * 16 + 8]));
                const bool dec = __builtin_amdgcn_ballot_w32(sc != 1.0f) != 0u;
                if (dec) {
#pragma unroll
                    for (int e = 0; e < 8; ++e) { O[j][0][e] = O[j][0][e] * sc; O[j][1][e] = O[j][1][e] * sc; }
                }
                O[j][0] = fc::wmma_f32(alo, B, O[j][0]);
                O[j][1] = fc::wmma_f32(ahi, B, O[j][1]);
            }
        }
    }
    // FIN of this wave's slabs
    const float rst = rs + __shfl_xor(rs, 16, 32);
    const int lh = l / 16;
    if (m16 < 8) {
        float * o = out + (size_t(t) * 16 + 8 * h + m16) * 256;
#pragma unroll
        for (int j = 0; j < SPW; ++j) {
            const int p = w + NW * j;
#pragma unroll
            for (int v = 0; v < 8; ++v) {
                const int d = 32 * p + 4 * v + 2 * lh;
                float2 r;
                r.x = O[j][0][v] / rst;
                r.y = O[j][1][v] / rst;
                *(float2 *) (o + d) = r;
            }
        }
    }
}

const char * qwen4_qsa_tok_fs(int form, const qwen4_qsa_tok_f_shape & s, const float * q, const uint8_t * K, const uint8_t * V,
        const int32_t * rows, const int32_t * n_t, float * out, float scale, cudaStream_t stream) {
    if (form != QWEN4_QSA_TOK_FORM_OM && form != QWEN4_QSA_TOK_FORM_SM) {
        return "not a form of this launcher (Om, Form S)";
    }
    const char * why = qwen4_qsa_tok_f_refusal(s, form);
    if (why != nullptr) {
        return why;
    }
    if (ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size != 32) {
        return "the device does not run wave32";
    }
    if (s.n_tok == 0) {
        return nullptr;
    }
    if (q == nullptr || K == nullptr || V == nullptr || rows == nullptr || n_t == nullptr || out == nullptr) {
        return "a null pointer";
    }
    // q: float4 loads; out: float2 stores; K / V: 4-byte words (Q8_0) or 16-byte loads (F16) at cell_bytes and row_bytes steps
    const uintptr_t kv_align = s.q8 ? 4 : 16;
    if ((uintptr_t) q % 16 != 0 || (uintptr_t) out % 8 != 0 || (uintptr_t) K % kv_align != 0 || (uintptr_t) V % kv_align != 0 ||
        (uintptr_t) rows % 4 != 0 || (uintptr_t) n_t % 4 != 0) {
        return "a pointer that is not aligned for its loads";
    }
    const int n_tok = (int) s.n_tok, n_pack = (int) s.n_pack, n_kv = (int) s.n_kv, cell_bytes = (int) s.cell_bytes;
    const int row_bytes = (int) s.row_bytes;
    if (form == QWEN4_QSA_TOK_FORM_OM) {
        const auto go = [&](auto k) {
            k<<<dim3(n_tok), dim3(32, 2), 0, stream>>>(q, K, V, rows, n_t, out, n_pack, cell_bytes, row_bytes, scale, n_kv);
        };
        if (s.q8) go(qwen4_qsa_tok_om<true>); else go(qwen4_qsa_tok_om<false>);
    } else {
        const auto go = [&](auto k) {
            k<<<dim3(2, n_tok), dim3(32, QWEN4_QSA_TOK_FS_NW), 0, stream>>>(q, K, V, rows, n_t, out, n_pack, cell_bytes, row_bytes, scale, n_kv);
        };
        if (s.q8) go(qwen4_qsa_tok_sm<true>); else go(qwen4_qsa_tok_sm<false>);
    }
    CUDA_CHECK(cudaGetLastError());
    return nullptr;
}
#endif // defined(GGML_USE_HIP) && defined(GGML_HIP_GFX1103_FAST)
