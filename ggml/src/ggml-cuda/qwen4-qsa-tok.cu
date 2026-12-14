#include "qwen4-qsa-tok.cuh"

#include <climits>

#if defined(GGML_USE_HIP) && defined(GGML_HIP_GFX1103_FAST)

// builder BM: one block of QWEN4_QSA_TOK_BM_NT threads per token, n_top <= 1024 picks (4 per thread), a bitmap of
// QWEN4_QSA_TOK_BM_WORDS words in LDS (qwen4-qsa-tok-limits.h)
static constexpr int QWEN4_QSA_TOK_BM_NT = 256;
static_assert(QWEN4_QSA_TOK_BM_MAX_TOP % QWEN4_QSA_TOK_BM_NT == 0, "whole picks per thread");

static constexpr int QWEN4_QSA_TOK_CNT_NT = 256;

static_assert(WARP_SIZE == 32, "the lanes, ballots and scans of these kernels are for wave32");

// The fault bits of the tails of a token in warp 0 (lanes < n_tail): each slot a cell in [0, n_kv) or the n_kv sentinel, the cells first
static __device__ __forceinline__ int qwen4_qsa_tok_tail_fault(const unsigned long long live, const bool sent, const int n_tail) {
    const unsigned long long bs = __ballot(sent);
    const bool bad = __popcll(live) + __popcll(bs) != min(n_tail, 32) || (live & (live + 1)) != 0;
    return bad ? QWEN4_QSA_TOK_FAULT_TAIL : 0;
}

// the fault bits of a token known at the end (thread 0)
static __device__ __forceinline__ int qwen4_qsa_tok_end_fault(const bool rbad, const int nv, const int n_top,
        const int n_val, const int n_dist, const int n_t, const int n_pack) {
    int f = 0;
    f |= rbad ? QWEN4_QSA_TOK_FAULT_RANGE : 0;
    f |= n_dist < min(max(nv, 0), n_top) ? QWEN4_QSA_TOK_FAULT_SHORT : 0;
    f |= n_val != n_dist ? QWEN4_QSA_TOK_FAULT_DUP : 0;
    f |= n_t > n_pack ? QWEN4_QSA_TOK_FAULT_PACK : 0;
    f |= n_t == 0 ? QWEN4_QSA_TOK_FAULT_EMPTY : 0;
    return f;
}

// Builder v4: block = next_pow2(max(n_top, 32)) threads (32 to 1024), thread i holds pick slot i. The key (pool id << 10 | slot) of a
// valid pick (in [p0, p0 + nv); INT_MAX for fill) is sorted by a bitonic sort (strides below 32 by shuffles, larger ones through a
// ping-pong LDS buffer). After the sort, a key whose pool id equals the one before is dropped; each kept pick writes its live members at
// the offset that a block scan of the member counts gives. The keys need n_pool < 2^21 and n_top <= 1024, one int4 per pick needs
// kpool <= 4, one ballot of warp 0 for the tails needs n_tail <= 32.
static __global__ void qwen4_qsa_tok_rows_v4(
        const int32_t * __restrict__ top_k, const int32_t * __restrict__ range, const int32_t * __restrict__ pool,
        const int32_t * __restrict__ tail, int32_t * __restrict__ rows, int32_t * __restrict__ fault, half * __restrict__ mask,
        int32_t * __restrict__ kv_max, int32_t * __restrict__ n_out, const int n_kv, const int n_pool, const int n_top, const int kpool,
        const int n_tail, const int n_pack) {
    __shared__ int  keys[1024];
    __shared__ int  keys2[2][1024];
    __shared__ int4 memc[1024];
    __shared__ int  wsum[32];
    __shared__ int  s_total;
    __shared__ int  s_tl;
    __shared__ int  s_nval, s_ndist, s_flags;
    const int t = blockIdx.x, i = threadIdx.x, W = blockDim.x, lane = i % 32, warp = i / 32, nw = W / 32;
    const int p0 = range[qwen4_qsa_tok_range_offset(t) + 0];
    const int nv = range[qwen4_qsa_tok_range_offset(t) + 1];
    int lo;
    int hi;
    const bool rbad = qwen4_qsa_tok_visible(p0, nv, n_pool, lo, hi);
    if (i == 0) {
        s_nval  = 0;
        s_ndist = 0;
        s_flags = 0;
    }
    const int  p  = i < n_top  ? top_k[int64_t(t)*n_top + i]  : -1;
    const int  tl = i < n_tail ? tail[int64_t(t)*n_tail + i] : -1;
    const bool valid = p >= lo && p < hi;
    const bool pout  = qwen4_qsa_tok_pick_out(p, n_pool); // an id no selector writes: RANGE, never read
    int4 m = make_int4(-1, -1, -1, -1);
    if (valid) {
        if (kpool == 4) {
            m = *(const int4 *) (pool + int64_t(p)*4);
        } else {
            int x[4] = { -1, -1, -1, -1 };
            for (int k = 0; k < kpool && k < 4; ++k) {
                x[k] = pool[int64_t(p)*kpool + k];
            }
            m = make_int4(x[0], x[1], x[2], x[3]);
        }
    }
    memc[i] = m;
    int key = valid ? (p << 10) | i : INT_MAX;
    int pp = 0;
    for (int size = 2; size <= W; size <<= 1) {
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            int other;
            if (stride >= 32) {
                keys2[pp][i] = key;
                __syncthreads();
                other = keys2[pp][i ^ stride];
                pp ^= 1;
            } else {
                other = __shfl_xor(key, stride, 32);
            }
            const bool up    = (i & size) == 0;
            const bool lower = (i & stride) == 0;
            key = (lower == up) ? min(key, other) : max(key, other);
        }
    }
    keys[i] = key;
    __syncthreads();
    const int  prev = i > 0 ? keys[i - 1] : INT_MAX;
    const bool ok   = key != INT_MAX && !(prev != INT_MAX && (prev >> 10) == (key >> 10));
    int4 mm = ok ? memc[key & 1023] : make_int4(-1, -1, -1, -1);
    mm.x = (mm.x >= 0 && mm.x < n_kv) ? mm.x : -1;
    mm.y = (mm.y >= 0 && mm.y < n_kv) ? mm.y : -1;
    mm.z = (mm.z >= 0 && mm.z < n_kv) ? mm.z : -1;
    mm.w = (mm.w >= 0 && mm.w < n_kv) ? mm.w : -1;
    const int cnt = (mm.x >= 0) + (mm.y >= 0) + (mm.z >= 0) + (mm.w >= 0);
    {
        // the valid and the distinct picks, a member that is not a cell, and a pick outside the table
        const int n_val  = __popcll(__ballot(key != INT_MAX));
        const int n_dist = __popcll(__ballot(ok));
        const bool mbad  = __ballot(ok && cnt < min(kpool, 4)) != 0;
        const bool obad  = __ballot(pout) != 0;
        if (lane == 0) {
            atomicAdd(&s_nval, n_val);
            atomicAdd(&s_ndist, n_dist);
            if (mbad) {
                atomicOr(&s_flags, QWEN4_QSA_TOK_FAULT_MEMBER);
            }
            if (obad) {
                atomicOr(&s_flags, QWEN4_QSA_TOK_FAULT_RANGE);
            }
        }
    }
    int incl = cnt;
    for (int o = 1; o < 32; o <<= 1) {
        const int y = __shfl_up(incl, o, 32);
        if (lane >= o) {
            incl += y;
        }
    }
    if (lane == 31) {
        wsum[warp] = incl;
    }
    __syncthreads();
    if (warp == 0) {
        const int v = lane < nw ? wsum[lane] : 0;
        int vi = v;
        for (int o = 1; o < 32; o <<= 1) {
            const int y = __shfl_up(vi, o, 32);
            if (lane >= o) {
                vi += y;
            }
        }
        if (lane < nw) {
            wsum[lane] = vi - v;
        }
        if (lane == 31) {
            s_total = vi;
        }
    }
    __syncthreads();
    int off = wsum[warp] + incl - cnt;
    int32_t * r = rows + int64_t(t)*n_pack;
    const int xs[4] = { mm.x, mm.y, mm.z, mm.w };
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        if (xs[k] >= 0) {
            if (off < n_pack) {
                r[off] = xs[k];
            }
            ++off;
        }
    }
    const int n_pools_rows = s_total;
    // tail k goes after the live tails with a larger k
    const bool tlive = i < n_tail && tl >= 0 && tl < n_kv;
    const unsigned long long bal = __ballot(tlive);
    if (warp == 0 && tlive) {
        const int pos = __popcll(bal >> (i + 1));
        if (n_pools_rows + pos < n_pack) {
            r[n_pools_rows + pos] = tl;
        }
    }
    if (warp == 0) {
        const int tf = qwen4_qsa_tok_tail_fault(bal, i < n_tail && tl == n_kv, n_tail);
        if (i == 0) {
            s_tl = __popcll(bal);
            if (tf) {
                atomicOr(&s_flags, tf);
            }
        }
    }
    __syncthreads();
    const int n_t = n_pools_rows + s_tl;
    const int n_w = n_t < n_pack ? n_t : n_pack;
    // int64 index: n_pack may be close to INT_MAX, the step is the block size
    for (int64_t jj = n_w + i; jj < n_pack; jj += W) {
        r[jj] = -1;
    }
    if (mask) {
        half * mk = mask + int64_t(t)*n_pack;
        const half z = __float2half(0.0f), ni = __float2half(-INFINITY);
        for (int64_t jj = i; jj < n_pack; jj += W) {
            mk[jj] = jj < n_w ? z : ni;
        }
    }
    if (i == 0) {
        if (kv_max) {
            kv_max[t] = (n_w + 255) / 256 * 256;
        }
        n_out[t] = n_t;
        fault[t] = s_flags | qwen4_qsa_tok_end_fault(rbad, nv, n_top, s_nval, s_ndist, n_t, n_pack);
    }
}

// Builder BM: the same lists as v4 without a sort. A valid pick sets the bit of its pool id in an LDS bitmap (atomicOr); the thread that
// sets the bit owns the pool, so a pool id picked twice counts once (and is a DUP fault). A block scan of the popcounts of the bitmap
// words gives each owned pool its rank. When every owned pool has kpool = 4 live members, the members go to rows[4*rank]; else the offset
// is the number of live members of the owned pools with a smaller id (a scan of per-word counts, then the lower bits of the same word).
template <int NTH>
__launch_bounds__(NTH)
static __global__ void qwen4_qsa_tok_rows_bm(
        const int32_t * __restrict__ top_k, const int32_t * __restrict__ range, const int32_t * __restrict__ pool,
        const int32_t * __restrict__ tail, int32_t * __restrict__ rows, int32_t * __restrict__ fault, half * __restrict__ mask,
        int32_t * __restrict__ kv_max, int32_t * __restrict__ n_out, const int n_kv, const int n_pool, const int n_top, const int kpool,
        const int n_tail, const int n_pack) {
    constexpr int NW  = NTH / 32;
    constexpr int PPT = 1024 / NTH; // picks per thread (n_top <= 1024)
    __shared__ uint32_t bm[QWEN4_QSA_TOK_BM_WORDS];
    __shared__ int pre[NTH + 1];
    __shared__ int pre2[NTH];
    __shared__ int wsum[NW];
    __shared__ int s_all4, s_total, s_tl, s_flags;
    const int t = blockIdx.x, i = threadIdx.x, lane = i % 32, warp = i / 32;
    const int W  = (n_pool + 31) / 32;
    const int CH = (W + NTH - 1) / NTH; // bitmap words per thread in the scan
    const int p0 = range[qwen4_qsa_tok_range_offset(t) + 0];
    const int nv = range[qwen4_qsa_tok_range_offset(t) + 1];
    int lo;
    int hi;
    const bool rbad = qwen4_qsa_tok_visible(p0, nv, n_pool, lo, hi);
    for (int w = i; w < W; w += NTH) {
        bm[w] = 0u;
    }
    if (i == 0) {
        s_all4  = 1;
        s_flags = 0;
    }
    __syncthreads();
    int  pp[PPT];
    bool own[PPT];
    int4 mem[PPT];
    int  cnt[PPT];
    bool bad  = false;
    bool dup  = false;
    bool mbad = false;
    bool pout = false;
#pragma unroll
    for (int j = 0; j < PPT; ++j) {
        const int  k     = i + j*NTH;
        const int  p     = k < n_top ? top_k[int64_t(t)*n_top + k] : -1;
        const bool valid = p >= lo && p < hi;
        pout |= qwen4_qsa_tok_pick_out(p, n_pool); // an id no selector writes: RANGE, never read
        pp[j]  = valid ? p : -1;
        own[j] = false;
        mem[j] = make_int4(-1, -1, -1, -1);
        cnt[j] = 0;
        if (valid) {
            const uint32_t bit = 1u << (p & 31);
            const uint32_t old = atomicOr(&bm[p >> 5], bit);
            own[j] = !(old & bit);
            dup |= !own[j];
            if (own[j]) {
                int4 m;
                if (kpool == 4) {
                    m = *(const int4 *) (pool + int64_t(p)*4);
                } else {
                    int x[4] = { -1, -1, -1, -1 };
                    for (int q = 0; q < kpool && q < 4; ++q) {
                        x[q] = pool[int64_t(p)*kpool + q];
                    }
                    m = make_int4(x[0], x[1], x[2], x[3]);
                }
                m.x = (m.x >= 0 && m.x < n_kv) ? m.x : -1;
                m.y = (m.y >= 0 && m.y < n_kv) ? m.y : -1;
                m.z = (m.z >= 0 && m.z < n_kv) ? m.z : -1;
                m.w = (m.w >= 0 && m.w < n_kv) ? m.w : -1;
                mem[j] = m;
                cnt[j] = (m.x >= 0) + (m.y >= 0) + (m.z >= 0) + (m.w >= 0);
                bad  |= cnt[j] != 4;
                mbad |= cnt[j] < min(kpool, 4);
            }
        }
    }
    if (bad) {
        atomicAnd(&s_all4, 0);
    }
    if (dup) {
        atomicOr(&s_flags, QWEN4_QSA_TOK_FAULT_DUP);
    }
    if (mbad) {
        atomicOr(&s_flags, QWEN4_QSA_TOK_FAULT_MEMBER);
    }
    if (pout) {
        atomicOr(&s_flags, QWEN4_QSA_TOK_FAULT_RANGE);
    }
    __syncthreads();
    // popcount of the words of this thread, block exclusive scan -> pre[i]
    int ps = 0;
    for (int c = 0; c < CH; ++c) {
        const int w = i*CH + c;
        if (w < W) {
            ps += __popc(bm[w]);
        }
    }
    int incl = ps;
    for (int o = 1; o < 32; o <<= 1) {
        const int y = __shfl_up(incl, o, 32);
        if (lane >= o) {
            incl += y;
        }
    }
    if (lane == 31) {
        wsum[warp] = incl;
    }
    __syncthreads();
    if (warp == 0) {
        const int v = lane < NW ? wsum[lane] : 0;
        int vi = v;
        for (int o = 1; o < 32; o <<= 1) {
            const int y = __shfl_up(vi, o, 32);
            if (lane >= o) {
                vi += y;
            }
        }
        if (lane < NW) {
            wsum[lane] = vi - v;
        }
        if (lane == NW - 1) {
            s_total = vi;
        }
    }
    __syncthreads();
    pre[i] = wsum[warp] + incl - ps;
    __syncthreads();
    const int  n_dist = s_total; // the distinct valid picks (s_total is the member count after the scan of the else branch)
    const bool all4   = s_all4 != 0;
    int32_t * r = rows + int64_t(t)*n_pack;
    int n_pools_rows;
    if (all4) {
        n_pools_rows = 4*s_total;
#pragma unroll
        for (int j = 0; j < PPT; ++j) {
            if (!own[j]) {
                continue;
            }
            const int p = pp[j], w = p >> 5, tw = w / CH;
            int rank = pre[tw];
            for (int w2 = tw*CH; w2 < w; ++w2) {
                rank += __popc(bm[w2]);
            }
            rank += __popc(bm[w] & ((1u << (p & 31)) - 1u));
            const int o = 4*rank;
            const int xs[4] = { mem[j].x, mem[j].y, mem[j].z, mem[j].w };
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                if (o + k < n_pack) {
                    r[o + k] = xs[k];
                }
            }
        }
    } else {
        // the offset of a pool: the live members of every owned pool with a smaller id (lower words by a scan of per-thread member
        // sums, the same word by its lower set bits, whose pools are read again)
        int ms = 0;
        for (int c = 0; c < CH; ++c) {
            const int w = i*CH + c;
            if (w >= W) {
                continue;
            }
            uint32_t b = bm[w];
            while (b) {
                const int p = w*32 + __ffs(b) - 1;
                b &= b - 1u;
                for (int q = 0; q < kpool && q < 4; ++q) {
                    const int x = pool[int64_t(p)*kpool + q];
                    ms += x >= 0 && x < n_kv;
                }
            }
        }
        int inc2 = ms;
        for (int o = 1; o < 32; o <<= 1) {
            const int y = __shfl_up(inc2, o, 32);
            if (lane >= o) {
                inc2 += y;
            }
        }
        __syncthreads();
        if (lane == 31) {
            wsum[warp] = inc2;
        }
        __syncthreads();
        if (warp == 0) {
            const int v = lane < NW ? wsum[lane] : 0;
            int vi = v;
            for (int o = 1; o < 32; o <<= 1) {
                const int y = __shfl_up(vi, o, 32);
                if (lane >= o) {
                    vi += y;
                }
            }
            if (lane < NW) {
                wsum[lane] = vi - v;
            }
            if (lane == NW - 1) {
                s_total = vi;
            }
        }
        __syncthreads();
        pre2[i] = wsum[warp] + inc2 - ms;
        __syncthreads();
        n_pools_rows = s_total;
#pragma unroll
        for (int j = 0; j < PPT; ++j) {
            if (!own[j]) {
                continue;
            }
            const int p = pp[j], w = p >> 5, tw = w / CH;
            int o = pre2[tw];
            for (int w2 = tw*CH; w2 <= w; ++w2) {
                uint32_t b = bm[w2];
                if (w2 == w) {
                    b &= (1u << (p & 31)) - 1u;
                }
                while (b) {
                    const int p2 = w2*32 + __ffs(b) - 1;
                    b &= b - 1u;
                    for (int q = 0; q < kpool && q < 4; ++q) {
                        const int x = pool[int64_t(p2)*kpool + q];
                        o += x >= 0 && x < n_kv;
                    }
                }
            }
            const int xs[4] = { mem[j].x, mem[j].y, mem[j].z, mem[j].w };
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                if (xs[k] >= 0) {
                    if (o < n_pack) {
                        r[o] = xs[k];
                    }
                    ++o;
                }
            }
        }
    }
    // tails as v4: tail k goes after the live tails with a larger k
    const int  tl    = i < n_tail ? tail[int64_t(t)*n_tail + i] : -1;
    const bool tlive = i < n_tail && tl >= 0 && tl < n_kv;
    const unsigned long long bal = __ballot(tlive);
    if (warp == 0 && tlive) {
        const int pos = __popcll(bal >> (i + 1));
        if (n_pools_rows + pos < n_pack) {
            r[n_pools_rows + pos] = tl;
        }
    }
    if (warp == 0) {
        const int tf = qwen4_qsa_tok_tail_fault(bal, i < n_tail && tl == n_kv, n_tail);
        if (i == 0) {
            s_tl = __popcll(bal);
            if (tf) {
                atomicOr(&s_flags, tf);
            }
        }
    }
    __syncthreads();
    const int n_t = n_pools_rows + s_tl;
    const int n_w = n_t < n_pack ? n_t : n_pack;
    for (int64_t jj = n_w + i; jj < n_pack; jj += NTH) {
        r[jj] = -1;
    }
    if (mask) {
        half * mk = mask + int64_t(t)*n_pack;
        const half z = __float2half(0.0f), ni = __float2half(-INFINITY);
        for (int64_t jj = i; jj < n_pack; jj += NTH) {
            mk[jj] = jj < n_w ? z : ni;
        }
    }
    if (i == 0) {
        if (kv_max) {
            kv_max[t] = (n_w + 255) / 256 * 256;
        }
        n_out[t] = n_t;
        // a pick twice is in s_flags, so the count of valid picks is given as the distinct count
        fault[t] = s_flags | qwen4_qsa_tok_end_fault(rbad, nv, n_top, n_dist, n_dist, n_t, n_pack);
    }
}

// The counters of the built lists, one block per token. The tail part is the last (live tails) entries of the list; a pool part whose
// cells rise holds no cell twice, else each entry looks for an equal one before it.
static __global__ void qwen4_qsa_tok_count(
        const int32_t * __restrict__ rows, const int32_t * __restrict__ n_out, const int32_t * __restrict__ fault,
        const int32_t * __restrict__ tail, int32_t * __restrict__ counters, const int n_kv, const int n_tail, const int n_pack) {
    __shared__ int32_t s_tail[32];
    __shared__ int s_ovl[32];
    __shared__ int s_dup, s_nonrise, s_pool_nonrise;
    const int t = blockIdx.x, i = threadIdx.x, nt = blockDim.x;
    const int32_t * r = rows + int64_t(t)*n_pack;
    const int n_w = min(n_out[t], n_pack);
    int n_tl = 0;
    for (int k = 0; k < n_tail; ++k) {
        const int32_t x = tail[int64_t(t)*n_tail + k];
        n_tl += x >= 0 && x < n_kv;
    }
    const int n_pr = max(n_w - n_tl, 0);
    if (i == 0) {
        s_dup = 0;
        s_nonrise = 0;
        s_pool_nonrise = 0;
    }
    if (i < 32) {
        s_tail[i] = n_pr + i < n_w ? r[n_pr + i] : -1;
        s_ovl[i]  = 0;
    }
    __syncthreads();
    int nonrise = 0;
    int pool_nonrise = 0;
    for (int64_t j = 1 + i; j < n_w; j += nt) {
        const bool down = r[j] <= r[j - 1];
        nonrise      += down;
        pool_nonrise += down && j < n_pr;
    }
    if (nonrise > 0) {
        atomicAdd(&s_nonrise, nonrise);
    }
    if (pool_nonrise > 0) {
        atomicAdd(&s_pool_nonrise, pool_nonrise);
    }
    __syncthreads();
    int dup = 0;
    if (s_pool_nonrise > 0) {
        for (int64_t j = i; j < n_pr; j += nt) {
            const int32_t x = r[j];
            for (int64_t k = 0; k < j; ++k) {
                if (r[k] == x) {
                    ++dup;
                    break;
                }
            }
        }
    }
    const int n_tw = min(n_w - n_pr, 32);
    for (int64_t j = i; j < n_pr; j += nt) {
        const int32_t x = r[j];
        for (int k = 0; k < n_tw; ++k) {
            if (s_tail[k] == x) {
                atomicOr(&s_ovl[k], 1);
            }
        }
    }
    if (i < n_tw) {
        for (int k = 0; k < i; ++k) {
            if (s_tail[k] == s_tail[i]) {
                ++dup;
                break;
            }
        }
    }
    if (dup > 0) {
        atomicAdd(&s_dup, dup);
    }
    __syncthreads();
    if (i == 0) {
        int ovl = 0;
        for (int k = 0; k < n_tw; ++k) {
            ovl += s_ovl[k];
        }
        if (s_dup > 0) {
            atomicAdd(&counters[QWEN4_QSA_TOK_CNT_DUP], s_dup);
        }
        if (ovl > 0) {
            atomicAdd(&counters[QWEN4_QSA_TOK_CNT_OVERLAP], ovl);
        }
        if (s_nonrise > 0) {
            atomicAdd(&counters[QWEN4_QSA_TOK_CNT_NONRISE], s_nonrise);
        }
        if (fault[t] != 0) {
            atomicAdd(&counters[QWEN4_QSA_TOK_CNT_FAULT], 1);
        }
    }
}

const char * qwen4_qsa_tok_build(qwen4_qsa_tok_builder b, const qwen4_qsa_tok_shape & s, bool check,
        const int32_t * top_k, const int32_t * pool_range, const int32_t * pool_idxs, const int32_t * tail_idxs,
        int32_t * rows, int32_t * n_t, int32_t * fault, half * mask, int32_t * kv_max, int32_t * counters, cudaStream_t stream) {
    // the memory limits are checked here for every caller, whatever check is
    const char * why = qwen4_qsa_tok_build_refusal(s, b, check, counters != nullptr);
    if (why != nullptr) {
        return why;
    }
    if (ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size != 32) {
        return "the device does not run wave32";
    }
    const bool any = s.n_tok > 0;
    if ((any && s.n_top > 0 && top_k == nullptr) || (any && pool_range == nullptr) || (s.n_pool > 0 && s.kpool > 0 && pool_idxs == nullptr) ||
        (any && s.n_tail > 0 && tail_idxs == nullptr) || (any && s.n_pack > 0 && rows == nullptr) || (any && (n_t == nullptr || fault == nullptr))) {
        return "a null pointer of a non-empty input or output";
    }
    if (s.kpool == 4 && (uintptr_t) pool_idxs % 16 != 0) {
        return "pool_idxs is not 16-byte aligned (one int4 of members per pick)";
    }
    if (!any) {
        return nullptr;
    }
    const int n_kv   = (int) s.n_kv;
    const int n_pool = (int) s.n_pool;
    const int n_top  = (int) s.n_top;
    const int kpool  = (int) s.kpool;
    const int n_tail = (int) s.n_tail;
    const int n_pack = (int) s.n_pack;
    if (b == QWEN4_QSA_TOK_BUILDER_BM) {
        qwen4_qsa_tok_rows_bm<QWEN4_QSA_TOK_BM_NT><<<(int) s.n_tok, QWEN4_QSA_TOK_BM_NT, 0, stream>>>(
            top_k, pool_range, pool_idxs, tail_idxs, rows, fault, mask, kv_max, n_t, n_kv, n_pool, n_top, kpool, n_tail, n_pack);
    } else {
        int nt = 32;
        while (nt < n_top) {
            nt <<= 1;
        }
        GGML_ASSERT(nt <= 1024);
        qwen4_qsa_tok_rows_v4<<<(int) s.n_tok, nt, 0, stream>>>(
            top_k, pool_range, pool_idxs, tail_idxs, rows, fault, mask, kv_max, n_t, n_kv, n_pool, n_top, kpool, n_tail, n_pack);
    }
    CUDA_CHECK(cudaGetLastError());
    if (counters != nullptr) {
        qwen4_qsa_tok_count<<<(int) s.n_tok, QWEN4_QSA_TOK_CNT_NT, 0, stream>>>(rows, n_t, fault, tail_idxs, counters, n_kv, n_tail, n_pack);
        CUDA_CHECK(cudaGetLastError());
    }
    return nullptr;
}

#endif // defined(GGML_USE_HIP) && defined(GGML_HIP_GFX1103_FAST)
