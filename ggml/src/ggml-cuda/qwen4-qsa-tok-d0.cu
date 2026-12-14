#include "qwen4-qsa-tok-d0.cuh"
#include "qwen4-qsa-tok-f.cuh"

#include <type_traits>
#include <utility>

#if defined(GGML_USE_HIP) && defined(GGML_HIP_GFX1103_FAST)

static_assert(WARP_SIZE == 32, "the lanes, ballots and scans of this kernel are for wave32");
static_assert(QWEN4_QSA_TOK_DZ_MAX_TAIL <= 32, "the tails of a token are one wave32 ballot");

// One warp per token, no block barrier. The pools are listed 32 per round (one pool per lane, its live members counted, an exclusive
// warp scan gives the offsets); at most n_top pools, so a list is at most kpool*n_top + n_tail <= n_pack entries long. Then lane k
// writes tail k after the live tails with a larger k, and the rest of the row gets -1.
__launch_bounds__(WARP_SIZE*QWEN4_QSA_TOK_DZ_TPB)
static __global__ void qwen4_qsa_tok_rows_dz(
        const int32_t * __restrict__ range, const int32_t * __restrict__ pool, const int32_t * __restrict__ tail,
        int32_t * __restrict__ rows, int32_t * __restrict__ n_out, int32_t * __restrict__ fault, const int n_tok, const int n_kv,
        const int n_pool, const int n_top, const int kpool, const int n_tail, const int n_pack) {
    const int     lane = threadIdx.x;
    const int64_t tw   = qwen4_qsa_tok_dz_token(blockIdx.x, threadIdx.y);
    if (tw >= n_tok) {
        return;
    }
    const int t = (int) tw;
    const int p0 = range[qwen4_qsa_tok_range_offset(t) + 0];
    const int nv = range[qwen4_qsa_tok_range_offset(t) + 1];
    int lo;
    int hi;
    const bool rbad  = qwen4_qsa_tok_visible(p0, nv, n_pool, lo, hi);
    const bool over  = hi - lo > n_top;
    const int  p_end = over ? lo + n_top : hi;
    int32_t * r = rows + int64_t(t)*n_pack;
    int  n_m  = 0;
    bool mbad = false;
    // int64 pool ids: p_end may be close to INT_MAX
    for (int64_t pb = lo; pb < p_end; pb += WARP_SIZE) {
        const int64_t p  = pb + lane;
        const bool    in = p < p_end;
        int x[4] = { -1, -1, -1, -1 };
        if (in) {
            if (kpool == 4) {
                const int4 m = *(const int4 *) (pool + p*4);
                x[0] = m.x;
                x[1] = m.y;
                x[2] = m.z;
                x[3] = m.w;
            } else {
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    if (k < kpool) {
                        x[k] = pool[p*kpool + k];
                    }
                }
            }
        }
        int cnt = 0;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            x[k] = (k < kpool && x[k] >= 0 && x[k] < n_kv) ? x[k] : -1;
            cnt += x[k] >= 0;
        }
        mbad |= in && cnt < kpool;
        int incl = cnt;
#pragma unroll
        for (int o = 1; o < WARP_SIZE; o <<= 1) {
            const int y = __shfl_up(incl, o, WARP_SIZE);
            if (lane >= o) {
                incl += y;
            }
        }
        int off = n_m + incl - cnt;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            if (x[k] >= 0) {
                r[off] = x[k];
                ++off;
            }
        }
        n_m += __shfl(incl, WARP_SIZE - 1, WARP_SIZE);
    }
    const int  tl    = lane < n_tail ? tail[int64_t(t)*n_tail + lane] : -1;
    const bool tlive = lane < n_tail && tl >= 0 && tl < n_kv;
    const bool tsent = lane < n_tail && tl == n_kv;
    const unsigned long long live = __ballot(tlive);
    const unsigned long long sent = __ballot(tsent);
    if (tlive) {
        r[n_m + __popcll(live >> (lane + 1))] = tl;
    }
    const int n_w = n_m + __popcll(live);
    for (int64_t j = qwen4_qsa_tok_dz_fill_start(n_w, lane); j < n_pack; j += WARP_SIZE) {
        r[j] = -1;
    }
    const bool tbad = __popcll(live) + __popcll(sent) != n_tail || (live & (live + 1)) != 0;
    mbad = __ballot(mbad) != 0;
    if (lane == 0) {
        int f = 0;
        f |= rbad      ? QWEN4_QSA_TOK_FAULT_RANGE  : 0;
        f |= mbad      ? QWEN4_QSA_TOK_FAULT_MEMBER : 0;
        f |= tbad      ? QWEN4_QSA_TOK_FAULT_TAIL   : 0;
        f |= n_w == 0  ? QWEN4_QSA_TOK_FAULT_EMPTY  : 0;
        f |= over      ? QWEN4_QSA_TOK_FAULT_ROWS   : 0;
        n_out[t] = n_w;
        fault[t] = f;
    }
}

const char * qwen4_qsa_tok_dz_build(const qwen4_qsa_tok_shape & s, const int32_t * pool_range, const int32_t * pool_idxs,
        const int32_t * tail_idxs, int32_t * rows, int32_t * n_t, int32_t * fault, cudaStream_t stream) {
    const char * why = qwen4_qsa_tok_dz_refusal(s);
    if (why != nullptr) {
        return why;
    }
    if (ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size != 32) {
        return "the device does not run wave32";
    }
    const bool any = s.n_tok > 0;
    if ((any && pool_range == nullptr) || (s.n_pool > 0 && pool_idxs == nullptr) || (any && s.n_tail > 0 && tail_idxs == nullptr) ||
        (any && (rows == nullptr || n_t == nullptr || fault == nullptr))) {
        return "a null pointer of a non-empty input or output";
    }
    if (s.kpool == 4 && (uintptr_t) pool_idxs % 16 != 0) {
        return "pool_idxs is not 16-byte aligned (one int4 of members per pool)";
    }
    if (!any) {
        return nullptr;
    }
    const int n_blk = (int) ((s.n_tok + QWEN4_QSA_TOK_DZ_TPB - 1) / QWEN4_QSA_TOK_DZ_TPB);
    qwen4_qsa_tok_rows_dz<<<n_blk, dim3(WARP_SIZE, QWEN4_QSA_TOK_DZ_TPB), 0, stream>>>(
        pool_range, pool_idxs, tail_idxs, rows, n_t, fault, (int) s.n_tok, (int) s.n_kv, (int) s.n_pool, (int) s.n_top, (int) s.kpool,
        (int) s.n_tail, (int) s.n_pack);
    CUDA_CHECK(cudaGetLastError());
    return nullptr;
}

// ------------------------------------------------------------------ gf4n

namespace qwen4_gf {

template <class F, int... I> __device__ __forceinline__ void sf_impl(F & f, std::integer_sequence<int, I...>) { (f(std::integral_constant<int, I>{}), ...); }
template <int N, class F> __device__ __forceinline__ void static_for(F && f) { sf_impl(f, std::make_integer_sequence<int, N>{}); }

typedef uint32_t v2u __attribute__((ext_vector_type(2)));

// 4 runs of 4 halves (8-byte loads) as one 16-half operand. The loads are inline asm (else the compiler moves each loaded dword through
// 16-bit halves) and the compiler does not track them: the caller waits with vm_wait2 before any use.
template <int OFF>   // OFF in halves
__device__ __forceinline__ fc_u8 ld_runs(const _Float16 * const (&b)[4]) {
    v2u a0, a1, a2, a3;
    asm volatile("global_load_b64 %0, %4, off offset:%8\n\tglobal_load_b64 %1, %5, off offset:%8\n\tglobal_load_b64 %2, %6, off offset:%8\n\t"
                 "global_load_b64 %3, %7, off offset:%8"
                 : "=&v"(a0), "=&v"(a1), "=&v"(a2), "=&v"(a3)
                 : "v"(b[0]), "v"(b[1]), "v"(b[2]), "v"(b[3]), "n"(2 * OFF) : "memory");
    typedef uint32_t v4 __attribute__((ext_vector_type(4)));
    const v4 lo = __builtin_shufflevector(a0, a1, 0, 1, 2, 3), hi = __builtin_shufflevector(a2, a3, 0, 1, 2, 3);
    return __builtin_shufflevector(lo, hi, 0, 1, 2, 3, 4, 5, 6, 7);
}

// at most N vector loads outstanding; the operands pass through the asm so that their uses stay after the wait
template <int N> __device__ __forceinline__ void vm_wait2(fc_u8 & a, fc_u8 & b) {
    asm volatile("s_waitcnt vmcnt(%2)" : "+v"(a), "+v"(b) : "n"(N) : "memory");
}

// the PV WMMA of the fast steps as inline asm on i32 vectors (the builtin takes v16f16 and the compiler then moves each half); D == C
__device__ __forceinline__ fc_f8 wmma_u(const fc_u8 a, const fc_u8 b, fc_f8 c) {
    asm volatile("v_wmma_f32_16x16x16_f16 %0, %1, %2, %0" : "+v"(c) : "v"(a), "v"(b));
    return c;
}

} // namespace qwen4_gf

// K planes: per (KV head, block of 4 cells) 1024 halves [k 16][r4 4][16 halves], the A tiles of KQ; cells past n_kv are +0
static __global__ __launch_bounds__(256) void qwen4_qsa_tok_gf_prep_k(const uint8_t * __restrict__ K, const int n_kv, const int nblk,
        const int row_bytes, const int cell_bytes, _Float16 * __restrict__ Kp) {
    const int blk = blockIdx.x, h = blockIdx.y, tid = threadIdx.x;
    _Float16 * kd = Kp + (size_t(h)*nblk + blk)*1024;
    const int k = tid / 16, r4 = (tid / 4) % 4, e0 = (tid % 4)*4;
    const int row = 4*blk + r4, dd = 16*k + e0;
    uint32_t w0 = 0, w1 = 0;
    if (row < n_kv) {
        const uint8_t * blk8 = fc::kv_row(K, row, cell_bytes, h, row_bytes) + (dd / 32)*34;
        const _Float16 d = __builtin_bit_cast(_Float16, *(const uint16_t *) blk8);
        const int8_t * qs = (const int8_t *) (blk8 + 2) + dd % 32;
        w0 = fc::dq2(qs[0], qs[1], d);
        w1 = fc::dq2(qs[2], qs[3], d);
    }
    uint2 o;
    o.x = w0;
    o.y = w1;
    *(uint2 *) (kd + tid*4) = o;
}

// V planes: per (KV head, block of 4 cells) 1024 halves [par 2][q 128][r4 4], par 0 the even dims, par 1 the odd dims; cells past n_kv
// are +0
static __global__ __launch_bounds__(256) void qwen4_qsa_tok_gf_prep_v(const uint8_t * __restrict__ V, const int n_kv, const int nblk,
        const int row_bytes, const int cell_bytes, _Float16 * __restrict__ Vq) {
    const int blk = blockIdx.x, h = blockIdx.y, tid = threadIdx.x;
    const int q = tid / 2, par = tid % 2, dim = 2*q + par;
    _Float16 hv[4];
#pragma unroll
    for (int r4 = 0; r4 < 4; ++r4) {
        const int row = 4*blk + r4;
        hv[r4] = (_Float16) 0.0f;
        if (row < n_kv) {
            const uint8_t * blk8 = fc::kv_row(V, row, cell_bytes, h, row_bytes) + (dim / 32)*34;
            const _Float16 d = __builtin_bit_cast(_Float16, *(const uint16_t *) blk8);
            hv[r4] = (_Float16) (float) ((const int8_t *) (blk8 + 2))[dim % 32] * d;
        }
    }
    uint2 o;
    o.x = uint32_t(__builtin_bit_cast(uint16_t, hv[0])) | (uint32_t(__builtin_bit_cast(uint16_t, hv[1])) << 16);
    o.y = uint32_t(__builtin_bit_cast(uint16_t, hv[2])) | (uint32_t(__builtin_bit_cast(uint16_t, hv[3])) << 16);
    *(uint2 *) (Vq + (size_t(h)*nblk + blk)*1024 + par*512 + q*4) = o;
}

// gf4n: one warp per (token, KV head), QWEN4_QSA_TOK_GF_TPB tokens per block, block b runs KV head b % 2. The steps from step 0 on are
// fast steps (K and V from the planes in runs) while a step is 16 own rows in 4 aligned runs of 4 consecutive cells; from the first step
// that is not (a list out of runs, the last step with its padding), every later step loads row by row, even a step in runs. Rule M
// (fc::smirror after the KQ chain of every step), B columns 8-15 = heads 0-7, H1 padding. No block barrier: a warp past n_tok returns alone.
static __global__ __launch_bounds__(WARP_SIZE*QWEN4_QSA_TOK_GF_TPB, 1) void qwen4_qsa_tok_attn_gf4n(
        const float * __restrict__ q, const _Float16 * __restrict__ Kp, const _Float16 * __restrict__ Vq, const int32_t * __restrict__ rows,
        const int32_t * __restrict__ n_t, float * __restrict__ out, const int n_tok, const int nblk, const int n_kv, const int n_pack,
        const float scale) {
    __shared__ __align__(16) _Float16 Qs[QWEN4_QSA_TOK_GF_TPB][8*fc::QSTR];
    const int h = blockIdx.x % 2;
    const int w = threadIdx.y, l = threadIdx.x, m = l % 16;
    const int64_t tw = qwen4_qsa_tok_gf_token(blockIdx.x, threadIdx.y);
    if (tw >= n_tok) {
        return;
    }
    const int t = (int) tw;
    fc::q_to_lds(&Qs[w][0], q + int64_t(t)*16*256, h, scale);
    fc::wave_sync();
    const int32_t * L = rows + int64_t(t)*n_pack;
    const int n = fc::own_len(n_t[t], n_pack);
    const _Float16 * Kh = Kp + size_t(h)*nblk*1024;
    const _Float16 * Vh = Vq + size_t(h)*nblk*1024;
    const _Float16 * Qw = &Qs[w][(l % 8)*fc::QSTR];
    fc::state st;
    st.init();
    // the 16 rows of a step are 4 aligned runs of 4 consecutive cells (every row a cell)
    const auto runs_of = [&](const int row) {
        const int base = __shfl(row, m & ~3, 32);
        const bool ok = row >= 0 && (base & 3) == 0 && row == base + (m & 3);
        return __builtin_amdgcn_ballot_w32(ok) & 0xFFFFu;
    };
    const auto qt = [&](const int k) { return fc_as_h16(fc_ld_u8(Qw + 16*k)); };
    const auto smx = [&](fc_f8 & S, const int nv, float & sc) -> fc_h16 {
        fc::smirror(S);
        const fc_h16 B = fc::softmax(S, st, nv, sc);
        fc::pv_rescale(st, sc);
        return B;
    };
    int s0 = 0;
    int row_nx = fc::own_cell(L, m, n, n_kv);
    // fast steps
    for (; s0 < n; s0 += 16) {
        const int row = row_nx;
        if (n - s0 < 16 || runs_of(row) != 0xFFFFu) {
            break;
        }
        row_nx = fc::own_cell(L, s0 + 16 + m, n, n_kv);
        const _Float16 * kb = Kh + size_t(row) / 4*1024 + (row & 3)*16;
        fc_f8 S = fc::kq([&](int k) { return fc_as_h16(fc_ld_u8(kb + k*64)); }, qt);
        float sc;
        const fc_h16 B = smx(S, 16, sc);
        const _Float16 * vb[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            vb[i] = Vh + size_t(__builtin_amdgcn_readlane(row, 4*i) / 4)*1024 + m*4;
        }
        fc_u8 lo[2], hi[2];
        lo[0] = qwen4_gf::ld_runs<0>(vb);
        hi[0] = qwen4_gf::ld_runs<512>(vb);
        qwen4_gf::static_for<8>([&](auto pc) {
            constexpr int p = decltype(pc)::value;
            if constexpr (p + 1 < 8) {
                lo[(p + 1) & 1] = qwen4_gf::ld_runs<64*(p + 1)>(vb);
                hi[(p + 1) & 1] = qwen4_gf::ld_runs<512 + 64*(p + 1)>(vb);
                qwen4_gf::vm_wait2<8>(lo[p & 1], hi[p & 1]);
            } else {
                qwen4_gf::vm_wait2<0>(lo[p & 1], hi[p & 1]);
            }
            st.O[2*p]     = qwen4_gf::wmma_u(lo[p & 1], fc_as_u8(B), st.O[2*p]);
            st.O[2*p + 1] = qwen4_gf::wmma_u(hi[p & 1], fc_as_u8(B), st.O[2*p + 1]);
            __builtin_amdgcn_sched_barrier(0);
        });
    }
    // generic steps: a real entry loads its cell, or nothing when it is not a cell (+0 halves); a padding slot (m >= nv) loads the H1
    // source (entry 0 when it is a cell) and ANDs its halves to +0
    for (; s0 < n; s0 += 16) {
        const int nv = min(16, n - s0);
        const bool okr = m < nv;
        const int row = okr ? fc::own_cell(L, s0 + m, n, n_kv) : fc::h1_cell(L, n, n_kv);
        const uint32_t mk = okr ? 0xFFFFFFFFu : 0u;
        // a slot that loads nothing keeps the plane base (no address from a value that is not a cell)
        const int ra = row >= 0 ? row : 0;
        const _Float16 * kb = Kh + size_t(ra) / 4*1024 + (ra & 3)*16;
        fc_f8 S = fc::kq([&](int k) {
            fc_u8 a = { 0, 0, 0, 0, 0, 0, 0, 0 };
            if (row >= 0) {
                a = fc_ld_u8(kb + k*64);
            }
            a &= mk;
            return fc_as_h16(a);
        }, qt);
        float sc;
        const fc_h16 B = smx(S, nv, sc);
#pragma unroll
        for (int p = 0; p < 8; ++p) {
            fc_u8 lo, hi;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                uint32_t wl[2] = { 0, 0 }, wh[2] = { 0, 0 };
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int  rj  = __builtin_amdgcn_readlane(row, 4*i + j);
                    const bool okj = 4*i + j < nv;   // wave-uniform
                    if (rj >= 0) {
                        const uint16_t * vp = (const uint16_t *) (Vh + size_t(rj / 4)*1024 + (16*p + m)*4 + (rj & 3));
                        const uint32_t mj = okj ? 0xFFFFu : 0u;
                        wl[j / 2] |= (uint32_t(vp[0]) & mj) << (16*(j % 2));
                        wh[j / 2] |= (uint32_t(vp[512]) & mj) << (16*(j % 2));
                    }
                }
                lo[2*i] = wl[0];
                lo[2*i + 1] = wl[1];
                hi[2*i] = wh[0];
                hi[2*i + 1] = wh[1];
            }
            st.O[2*p]     = fc::wmma_f32(fc_as_h16(lo), B, st.O[2*p]);
            st.O[2*p + 1] = fc::wmma_f32(fc_as_h16(hi), B, st.O[2*p + 1]);
            __builtin_amdgcn_sched_barrier(0);
        }
    }
    fc::finish(st, out + int64_t(t)*16*256, h);
}

const char * qwen4_qsa_tok_gf4n(const qwen4_qsa_tok_f_shape & s, const float * q, const uint8_t * k, const uint8_t * v, const int32_t * rows,
        const int32_t * n_t, float * out, void * ws, size_t ws_bytes, float scale, cudaStream_t stream) {
    const char * why = qwen4_qsa_tok_f_refusal(s, QWEN4_QSA_TOK_FORM_GF);
    if (why != nullptr) {
        return why;
    }
    if (ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size != 32) {
        return "the device does not run wave32";
    }
    if (ws_bytes < (size_t) qwen4_qsa_tok_f_ws_bytes(s, QWEN4_QSA_TOK_FORM_GF)) {
        return "gf4n: workspace smaller than the planes of the window";
    }
    const bool any = s.n_tok > 0;
    if ((any && (q == nullptr || out == nullptr || n_t == nullptr || (s.n_pack > 0 && rows == nullptr))) ||
        (s.n_kv > 0 && (k == nullptr || v == nullptr || ws == nullptr))) {
        return "a null pointer of a non-empty input or output";
    }
    if ((uintptr_t) q % 16 != 0 || (uintptr_t) out % 16 != 0 || (uintptr_t) ws % 16 != 0 || (uintptr_t) k % 4 != 0 || (uintptr_t) v % 4 != 0 ||
        (uintptr_t) rows % 4 != 0 || (uintptr_t) n_t % 4 != 0) {
        return "q / out / workspace not 16-byte aligned or K / V / rows / n_t not 4-byte aligned";
    }
    if (!any) {
        return nullptr;
    }
    const int n_kv = (int) s.n_kv;
    const int nblk = (int) qwen4_qsa_tok_gf_blocks(s.n_kv);
    _Float16 * Kp = (_Float16 *) ws;
    _Float16 * Vq = Kp + size_t(2)*nblk*1024;
    if (nblk > 0) {
        qwen4_qsa_tok_gf_prep_k<<<dim3(nblk, 2), dim3(256), 0, stream>>>(k, n_kv, nblk, (int) s.row_bytes, (int) s.cell_bytes, Kp);
        qwen4_qsa_tok_gf_prep_v<<<dim3(nblk, 2), dim3(256), 0, stream>>>(v, n_kv, nblk, (int) s.row_bytes, (int) s.cell_bytes, Vq);
    }
    qwen4_qsa_tok_attn_gf4n<<<dim3((unsigned int) qwen4_qsa_tok_gf_grid(s.n_tok)), dim3(WARP_SIZE, QWEN4_QSA_TOK_GF_TPB), 0, stream>>>(
        q, Kp, Vq, rows, n_t, out, (int) s.n_tok, nblk, n_kv, (int) s.n_pack, scale);
    CUDA_CHECK(cudaGetLastError());
    return nullptr;
}

#endif // defined(GGML_USE_HIP) && defined(GGML_HIP_GFX1103_FAST)
