#include "top-k-rows.cuh"

#if defined(GGML_USE_HIP) && defined(GGML_HIP_GFX1103_FAST)

#include "ggml-kperf.h"

#include <type_traits>

namespace {

constexpr int TKR_WARP    = 32;
constexpr int TKR_NWARPS  = 32;
constexpr int TKR_VPT_MAX = 64;
constexpr int TKR_NBINS   = 256;
// 16 copies of each bin side by side, lane l adds to copy l % 16: 32 lanes with one digit (ties) make 2-way LDS conflicts, not 32-way
constexpr int TKR_NSUB    = 16;

// rows of up to 1024 values take the bitonic argsort of the stock op (the same set: its ties also take the lowest columns)
constexpr int64_t TKR_NCOLS_MIN = 1025;
constexpr int64_t TKR_NCOLS_MAX = (int64_t) TKR_NWARPS * TKR_WARP * TKR_VPT_MAX;
// decode and verify batches of 1 to 8 tokens (the one-block path beat stock up to 1024 rows in hip-topk-rows --bench)
constexpr int64_t TKR_NROWS_MAX = 8;

constexpr int TKR_PARTS     = 4;
constexpr int TKR_PART_VPT  = 33;
constexpr int TKR_MERGE_VPT = 4;
constexpr int TKR_SPLIT_NCOLS_MAX = TKR_PARTS * TKR_NWARPS * TKR_WARP * TKR_PART_VPT;
constexpr int TKR_SPLIT_K_MAX     = TKR_NWARPS * TKR_WARP * TKR_MERGE_VPT / TKR_PARTS;

// Only the first pass on long rows writes (ordered key, original column) pairs.
template <typename dst_t>
constexpr int tkr_parts = std::is_same_v<dst_t, uint2> ? TKR_PARTS : 1;

// the order of top_k_float_to_ordered (top-k.cu)
static __device__ __forceinline__ uint32_t tkr_key(const float v) {
    const uint32_t bits = __float_as_uint(v);
    const uint32_t mask = (uint32_t) (-(int32_t) (bits >> 31)) | 0x80000000U;
    return bits ^ mask;
}

static __device__ __forceinline__ uint32_t tkr_key(const uint2 & candidate) {
    return candidate.x;
}

static __device__ __forceinline__ uint32_t tkr_warp_max(uint32_t x) {
#pragma unroll
    for (int off = TKR_WARP / 2; off > 0; off /= 2) {
        x = max(x, (uint32_t) __shfl_xor((int) x, off, TKR_WARP));
    }
    return x;
}

static __device__ __forceinline__ uint32_t tkr_warp_sum(uint32_t x) {
#pragma unroll
    for (int off = TKR_WARP / 2; off > 0; off /= 2) {
        x += (uint32_t) __shfl_xor((int) x, off, TKR_WARP);
    }
    return x;
}

// all threads, warps 0-7 with one bin each (thread t: bin 255 - t): the bin of h that holds the rank-th largest key with
// the given prefix, counted from the top bin down. Has a barrier; the caller syncs again before it reads the result.
static __device__ __forceinline__ void tkr_select(
        const int * h, const uint32_t prefix, const int rank, const int shift, const int tid, const int lane, const int warp,
        int * warp_sum, uint32_t * sel_prefix, int * sel_rank, int * sel_ok) {
    const int bin = TKR_NBINS - 1 - tid;
    int v    = 0;
    int incl = 0;
    if (warp < TKR_NBINS / TKR_WARP) {
#pragma unroll
        for (int q = 0; q < TKR_NSUB / 4; ++q) {
            const int4 c = ((const int4 *) (h + bin * TKR_NSUB))[q];
            v += c.x + c.y + c.z + c.w;
        }
        incl = v;
#pragma unroll
        for (int off = 1; off < TKR_WARP; off *= 2) {
            const int y = __shfl_up(incl, off, TKR_WARP);
            if (lane >= off) {
                incl += y;
            }
        }
        if (lane == TKR_WARP - 1) {
            warp_sum[warp] = incl;
        }
    }
    __syncthreads();
    if (warp < TKR_NBINS / TKR_WARP) {
        for (int w = 0; w < warp; ++w) {
            incl += warp_sum[w];
        }
        const int excl = incl - v;
        if (excl < rank && incl >= rank) {
            *sel_prefix = prefix | ((uint32_t) bin << shift);
            *sel_rank   = rank - excl;
            *sel_ok     = 1;
        }
    }
}

// One block per row or segment. Warp w keeps the columns [w*32*VPT, (w+1)*32*VPT) in registers, column w*32*VPT + 32*j + lane in key[j].
// The 4 radix passes of 8 bits find the k-th largest key thr and the number of its ties to take (rank), as top_k_radix_* does.
// Pass 0 first counts in registers the 4 top-byte bins from the one of the largest key down; only if they hold fewer than k keys
// it counts the other keys in LDS. Output as the stock gather: the keys above thr in [0, k - rank), the first rank ties in column
// order in [k - rank, k); here the keys above thr are in column order too (stock: the order of its atomics).
template <int VPT, typename src_t, typename dst_t>
static __global__ void __launch_bounds__(TKR_NWARPS * TKR_WARP, 1)
top_k_rows_kernel(const src_t * __restrict__ src, dst_t * __restrict__ dst, const int stride, const int k) {
    __shared__ __align__(16) int hist[2][TKR_NBINS * TKR_NSUB];
    __shared__ int      warp_cnt[2][TKR_NWARPS];
    __shared__ uint32_t warp_max[TKR_NWARPS];
    __shared__ int      warp_sel[TKR_NBINS / TKR_WARP];
    __shared__ uint32_t sel_prefix;
    __shared__ int      sel_rank;
    __shared__ int      sel_ok;

    const int tid    = threadIdx.x;
    const int lane   = tid % TKR_WARP;
    const int warp   = __builtin_amdgcn_readfirstlane(tid / TKR_WARP);
    const int nwarps = blockDim.x / TKR_WARP;

    constexpr int parts = tkr_parts<dst_t>;
    const int part  = blockIdx.x % parts;
    const int first = part * stride / parts;
    const int ncols = (part + 1) * stride / parts - first;
    const src_t * row_src = src + (int64_t) (blockIdx.x / parts) * stride + first;
    dst_t       * row_dst = dst + (int64_t) blockIdx.x * k;

    const int col0 = warp * (TKR_WARP * VPT) + lane;
    const int lim  = ncols - col0;

    // a padding cell has the smallest key 0: with k <= ncols it can only be a tie, after all real columns.
    // an AND, not a select: the compiler makes a branch with a wait per load from a select of a loaded value
    uint32_t key[VPT];
    if ((warp + 1) * (TKR_WARP * VPT) <= ncols) {
#pragma unroll
        for (int j = 0; j < VPT; ++j) {
            key[j] = tkr_key(row_src[col0 + j * TKR_WARP]);
        }
    } else {
#pragma unroll
        for (int j = 0; j < VPT; ++j) {
            const bool    valid = j * TKR_WARP < lim;
            const src_t & v     = row_src[valid ? col0 + j * TKR_WARP : 0];
            key[j] = tkr_key(v) & (0u - (uint32_t) valid);
        }
    }

    uint32_t kmax = 0;
#pragma unroll
    for (int j = 0; j < VPT; ++j) {
        kmax = max(kmax, key[j]);
    }
    kmax = tkr_warp_max(kmax);
    if (lane == 0) {
        warp_max[warp] = kmax;
    }
    for (int i = tid; i < 2 * TKR_NBINS * TKR_NSUB; i += blockDim.x) {
        hist[i / (TKR_NBINS * TKR_NSUB)][i % (TKR_NBINS * TKR_NSUB)] = 0;
    }
    const int sub = lane % TKR_NSUB;
    if (tid == 0) {
        sel_ok = 0;
    }
    __syncthreads();

    const uint32_t top = (uint32_t) __builtin_amdgcn_readfirstlane(tkr_warp_max(lane < nwarps ? warp_max[lane] : 0u)) >> 24;

    // pass 0: the counts of the top bytes top, top - 1, top - 2 and top - 3 in 8-bit fields (at most VPT <= 64 keys per lane)
    uint32_t packed = 0;
#pragma unroll
    for (int j = 0; j < VPT; ++j) {
        const uint32_t dd = top - (key[j] >> 24);
        packed += dd < 4 ? 1u << (8 * dd) : 0u;
    }
    // 16-bit fields for the sums of a warp (at most 32*64)
    const uint32_t lo = tkr_warp_sum((packed & 0xFFu) | ((packed & 0xFF00u) << 8));
    const uint32_t hi = tkr_warp_sum(((packed >> 16) & 0xFFu) | ((packed >> 24) << 16));
    if (lane < 4) {
        const uint32_t c = ((lane < 2 ? lo : hi) >> (16 * (lane & 1))) & 0xFFFFu;
        if (c != 0) {
            atomicAdd(&hist[0][(top - lane) * TKR_NSUB], (int) c);
        }
    }
    __syncthreads();

    tkr_select(hist[0], 0u, k, 24, tid, lane, warp, warp_sel, &sel_prefix, &sel_rank, &sel_ok);
    __syncthreads();

    if (__builtin_amdgcn_readfirstlane(sel_ok) == 0) {
        // fewer than k keys in these 4 bins: count the other keys, one LDS atomic per distinct top byte of a warp.
        // an opaque 0 in the top bytes, so that the ones of the loop above are not kept in a register per key until here
        uint32_t zero = 0;
#if defined(__gfx1103__)
        asm volatile("" : "+v"(zero));
#endif // defined(__gfx1103__)
#pragma unroll
        for (int j = 0; j < VPT; ++j) {
            const uint32_t d = (key[j] ^ zero) >> 24;
            uint32_t todo = __builtin_amdgcn_ballot_w32(top - d >= 4);
            while (todo != 0) {
                const int      leader = __builtin_ctz(todo);
                const uint32_t dl     = __builtin_amdgcn_readlane(d, leader);
                const uint32_t same   = todo & __builtin_amdgcn_ballot_w32(d == dl);
                // the address of the lane, not dl: with a uniform address the compiler adds its own wave reduction
                if (lane == leader) {
                    atomicAdd(&hist[0][d * TKR_NSUB + sub], __popc(same));
                }
                todo &= ~same;
            }
        }
        __syncthreads();
        tkr_select(hist[0], 0u, k, 24, tid, lane, warp, warp_sel, &sel_prefix, &sel_rank, &sel_ok);
        __syncthreads();
    }

    uint32_t prefix = __builtin_amdgcn_readfirstlane(sel_prefix);
    int      rank   = __builtin_amdgcn_readfirstlane(sel_rank);
    uint32_t pmask  = 0xFF000000u;

    // not unrolled: one copy of the code of a pass (the I-cache misses of a cold L2 cost more than the loop)
#pragma unroll 1
    for (int pass = 1; pass < 4; ++pass) {
        const int shift = 24 - 8 * pass;
        int * h = hist[pass & 1];

#pragma unroll
        for (int j = 0; j < VPT; ++j) {
            if ((key[j] & pmask) == prefix) {
                atomicAdd(&h[((key[j] >> shift) & (TKR_NBINS - 1)) * TKR_NSUB + sub], 1);
            }
        }
        // the select of the pass before read this buffer before its last barrier; the last pass has no next histogram
        if (pass < 3) {
            for (int i = tid; i < TKR_NBINS * TKR_NSUB; i += blockDim.x) {
                hist[(pass + 1) & 1][i] = 0;
            }
        }
        __syncthreads();

        tkr_select(h, prefix, rank, shift, tid, lane, warp, warp_sel, &sel_prefix, &sel_rank, &sel_ok);
        __syncthreads();

        prefix = __builtin_amdgcn_readfirstlane(sel_prefix);
        rank   = __builtin_amdgcn_readfirstlane(sel_rank);
        pmask |= (uint32_t) (TKR_NBINS - 1) << shift;
    }

    const uint32_t thr  = prefix;
    const uint32_t n_gt = k - rank;

    // per lane counts, not ballots: the ballots of the write loop stay out of scalar registers until then
    int n_gt_warp = 0;
    int n_eq_warp = 0;
#pragma unroll
    for (int j = 0; j < VPT; ++j) {
        n_gt_warp += key[j] >  thr;
        n_eq_warp += key[j] == thr;
    }
#pragma unroll
    for (int off = TKR_WARP / 2; off > 0; off /= 2) {
        n_gt_warp += __shfl_xor(n_gt_warp, off, TKR_WARP);
        n_eq_warp += __shfl_xor(n_eq_warp, off, TKR_WARP);
    }
    if (lane == 0) {
        warp_cnt[0][warp] = n_gt_warp;
        warp_cnt[1][warp] = n_eq_warp;
    }
    __syncthreads();

    // the counts of the warps before this one
    int gt_pos_l = lane < warp ? warp_cnt[0][lane] : 0;
    int eq_pos_l = lane < warp ? warp_cnt[1][lane] : 0;
#pragma unroll
    for (int off = TKR_WARP / 2; off > 0; off /= 2) {
        gt_pos_l += __shfl_xor(gt_pos_l, off, TKR_WARP);
        eq_pos_l += __shfl_xor(eq_pos_l, off, TKR_WARP);
    }
    uint32_t gt_pos = __builtin_amdgcn_readfirstlane(gt_pos_l);
    uint32_t eq_pos = __builtin_amdgcn_readfirstlane(eq_pos_l);

    // the column of key[j] made again here, not kept from the loads in a register per j;
    // an opaque copy of thr, so that the compares of the count loop are not kept in scalar registers until here
    const int col_base = warp * (TKR_WARP * VPT) + (int) __builtin_amdgcn_mbcnt_lo(0xFFFFFFFFu, 0u);
    uint32_t thr_w = thr;
#if defined(__gfx1103__)
    asm volatile("" : "+s"(thr_w));
#endif // defined(__gfx1103__)
#pragma unroll
    for (int j = 0; j < VPT; ++j) {
        const bool     gt = key[j] > thr_w;
        const bool     eq = key[j] == thr_w;
        const uint32_t bg = __builtin_amdgcn_ballot_w32(gt);
        const uint32_t be = __builtin_amdgcn_ballot_w32(eq);
        if ((bg | be) != 0) {
            // one store per lane: a key above thr goes to gt_pos + its rank in bg, a tie to n_gt + eq_pos + its rank in be if below k
            const uint32_t m    = gt ? bg : be;
            const uint32_t base = gt ? gt_pos : n_gt + eq_pos;
            const uint32_t slot = __builtin_amdgcn_mbcnt_lo(m, base);
            if (gt || (eq && slot < (uint32_t) k)) {
                // a 32-bit byte offset: a store with the row in scalar registers, no 64-bit address math
                if constexpr (parts > 1) {
                    *(dst_t *) ((char *) row_dst + slot * (uint32_t) sizeof(dst_t)) = make_uint2(key[j], first + col_base + j * TKR_WARP);
                } else if constexpr (std::is_same_v<src_t, uint2>) {
                    *(dst_t *) ((char *) row_dst + slot * (uint32_t) sizeof(dst_t)) = (int) row_src[col_base + j * TKR_WARP].y;
                } else {
                    *(int *) ((char *) row_dst + slot * (uint32_t) sizeof(int)) = col_base + j * TKR_WARP;
                }
            }
            gt_pos += __popc(bg);
            eq_pos += __popc(be);
        }
    }
}

template <int VPT, typename src_t, typename dst_t>
static void top_k_rows_launch(const src_t * src, dst_t * dst, const int ncols, const int nrows, const int k, cudaStream_t stream) {
    constexpr int parts = tkr_parts<dst_t>;
    constexpr int span  = parts * TKR_WARP * VPT;
    // tkr_select needs warps 0-7 even when the merge has few candidates.
    const int nwarps = std::max(TKR_NBINS / TKR_WARP, (ncols + span - 1) / span);
    GGML_ASSERT(nwarps <= TKR_NWARPS);
    top_k_rows_kernel<VPT><<<nrows * parts, nwarps * TKR_WARP, 0, stream>>>(src, dst, ncols, k);
}

} // namespace

bool ggml_cuda_top_k_rows(ggml_backend_cuda_context & ctx, const float * src, int * dst, int64_t ncols, int64_t nrows, int64_t k) {
    if (!ggml_kperf_on(GGML_KPERF_HIP_TOPK_ROWS)) {
        return false;
    }
    const auto & info = ggml_cuda_info().devices[ctx.device];
    if (info.warp_size != TKR_WARP || info.cc != GGML_CUDA_CC_OFFSET_AMD + 0x1103) {
        return false;
    }
    const bool split = ncols > TKR_NCOLS_MAX;
    if (ncols < TKR_NCOLS_MIN || ncols > TKR_SPLIT_NCOLS_MAX || nrows < 1 || nrows > TKR_NROWS_MAX ||
        k < 1 || k > ncols || (split && k > TKR_SPLIT_K_MAX)) {
        return false;
    }

    int vpt = split ? TKR_PART_VPT : 4;
    while (!split && (int64_t) TKR_NWARPS * TKR_WARP * vpt < ncols) {
        vpt *= 2;
    }

    if (ggml_kperf_trace(GGML_KPERF_HIP_TOPK_ROWS)) {
        GGML_LOG_INFO("HIP_TOPK_ROWS_HIT ncols=%lld nrows=%lld k=%lld vpt=%d\n", (long long) ncols, (long long) nrows, (long long) k, vpt);
    }

    cudaStream_t stream = ctx.stream();
    switch (vpt) {
        case  4: top_k_rows_launch< 4>(src, dst, (int) ncols, (int) nrows, (int) k, stream); break;
        case  8: top_k_rows_launch< 8>(src, dst, (int) ncols, (int) nrows, (int) k, stream); break;
        case 16: top_k_rows_launch<16>(src, dst, (int) ncols, (int) nrows, (int) k, stream); break;
        case 32: top_k_rows_launch<32>(src, dst, (int) ncols, (int) nrows, (int) k, stream); break;
        case 64: top_k_rows_launch<64>(src, dst, (int) ncols, (int) nrows, (int) k, stream); break;
        case TKR_PART_VPT: {
            // No segment threshold exceeds the global one. Both the winners and the ties at the global cut
            // stay in column order within each segment, so the merge takes the lowest columns across segments.
            const int count = TKR_PARTS * (int) k;
            ggml_cuda_pool_alloc<uint2> candidates(ctx.pool(), (size_t) nrows * count);
            top_k_rows_launch<TKR_PART_VPT>(src, candidates.get(), (int) ncols, (int) nrows, (int) k, stream);
            CUDA_CHECK(cudaGetLastError());
            top_k_rows_launch<TKR_MERGE_VPT>(candidates.get(), dst, count, (int) nrows, (int) k, stream);
            break;
        }
        default: GGML_ABORT("hip.topk_rows: no kernel for %d values per thread", vpt);
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}

#endif // defined(GGML_USE_HIP) && defined(GGML_HIP_GFX1103_FAST)
