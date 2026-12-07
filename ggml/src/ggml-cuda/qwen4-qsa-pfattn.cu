#include "qwen4-qsa-pfattn.cuh"

#if defined(GGML_USE_HIP) && defined(GGML_HIP_GFX1103_FAST)

#include "ggml-qwen4-qsa.h"
#include "ggml-kperf.h"
#include "mma.cuh"
#include "fattn-common.cuh"
#include "qwen4-qsa-ws.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>

using namespace ggml_cuda_mma;

namespace {

// Shared memory layout for Kernel A (qwen4_qsa_build_tile_sparse), total 61,440 bytes:
//   Stage 1 (pool dedup):
//     hash_key[8192] (32 KB) + hash_qmask[2048] (8 KB) + u_pool[4096] (16 KB) + u_qmask[4096] (4 KB) = 60 KB.
//   Stage 2p (Fast Path A: pool-level 8-bit LDS radix sort + strict-monotonicity expansion, zero DDR5 sort_tmp):
//     pbuf0[4096] (16 KB) + pbuf1[4096] (16 KB) + hist[8][256] (8 KB) = 40 KB (strictly before s1.u_pool at 40 KB!),
//     followed by mono_qmask[5120] (20 KB = 20,480 unique-row bytes, disjoint from pbuf0/pbuf1).
//   Stage 2 (General fallback: cell-level 4-bit radix sort when pools/tails are non-monotonic or 8*n_top_pool > 4096):
//     buf0[7168] (28 KB, strictly before s1.u_pool at 40 KB) + buf1[7168] (28 KB) + warp_hist[8][16] (512 B).
//   Stage 3 (Overflow fallback):
//     qmask_u32[15360] (60 KB) when sorted cell keys reside in global sort_tmp.
constexpr int QSA_HASH_CAP       = 8192;
constexpr int QSA_UPOOL_CAP      = 4096;
constexpr int QSA_LDS_CAP        = 7168;
constexpr int QSA_MONO_MAX_ROWS  = 20480; // 5120 uint32_t = 20,480 bytes in s2p.mono_qmask
constexpr int QSA_MONO_MAX_TAILS = 64;
constexpr int QSA_QMASK_MAX_ROWS = 61440; // 1 byte per unique row -> 61440 bytes in LDS

union qsa_build_lds_t {
    struct {
        int32_t  hash_key[QSA_HASH_CAP];        // [0     .. 32768)
        uint32_t hash_qmask[QSA_HASH_CAP / 4];  // [32768 .. 40960)
        int32_t  u_pool[QSA_UPOOL_CAP];         // [40960 .. 57344)
        uint8_t  u_qmask[QSA_UPOOL_CAP];        // [57344 .. 61440)
    } s1;
    struct {
        uint32_t pbuf0[QSA_UPOOL_CAP];          // [0     .. 16384)
        uint32_t pbuf1[QSA_UPOOL_CAP];          // [16384 .. 32768)
        int32_t  hist[8][256];                  // [32768 .. 40960) -- strictly before s1.u_pool (40960)
        uint32_t mono_qmask[QSA_MONO_MAX_ROWS / 4]; // [40960 .. 61440)
    } s2p;
    struct {
        uint32_t buf0[QSA_LDS_CAP];             // [0     .. 28672) -- strictly before s1.u_pool (40960)
        uint32_t buf1[QSA_LDS_CAP];             // [28672 .. 57344)
        int32_t  warp_hist[8][16];              // [57344 .. 57856)
    } s2;
    struct {
        uint32_t qmask_u32[QSA_QMASK_MAX_ROWS / 4]; // [0 .. 61440)
    } s3_ovf;
};

static_assert(sizeof(qsa_build_lds_t) == 61440, "unexpected qsa_build_lds_t size");
static_assert(offsetof(qsa_build_lds_t, s2.buf0) + sizeof(((qsa_build_lds_t *) 0)->s2.buf0) <=
              offsetof(qsa_build_lds_t, s1.u_pool), "s2.buf0 must not overlap s1.u_pool");
static_assert(offsetof(qsa_build_lds_t, s2p.hist) + sizeof(((qsa_build_lds_t *) 0)->s2p.hist) <=
              offsetof(qsa_build_lds_t, s1.u_pool), "s2p.hist must not overlap s1.u_pool");

// Stable 8-bit (256-bin) LSD radix sort in LDS on key >> 8 (pool_id) for 8 wave32 warps (256 threads).
// Zero atomics (8-ballot per-warp histogram + scatter) and 256-way parallel prefix sum over the 256 bins.
// The keys are (pool_id << 8) | qmask with pool_id < 2^24, so the digits are bits 8..31: 2 passes for n_pool <= 65536, 3 otherwise
// (a 4th pass would shift by 32: callers must pass n_passes <= 3). After an odd number of passes the sorted keys are copied
// back, so they always end in buf0.
static __device__ __forceinline__ void qsa_radix_sort_8bit_lds(
        uint32_t * buf0,
        uint32_t * buf1,
        int32_t  (* warp_hist)[256],
        int32_t  * sm_warp_sum,
        const int  N,
        const int  n_passes,
        const int  tid,
        const int  warp,
        const int  lane) {
    const uint32_t lane_lt = lane == 0 ? 0u : ((1u << lane) - 1u);
    const int w_start = int((int64_t(warp)     * N) / 8);
    const int w_end   = int((int64_t(warp + 1) * N) / 8);

    for (int pass = 0; pass < n_passes; ++pass) {
        const int shift = 8 + 8 * pass;
        const uint32_t * __restrict__ src = (pass & 1) ? buf1 : buf0;
        uint32_t       * __restrict__ dst = (pass & 1) ? buf0 : buf1;

        for (int b = lane; b < 256; b += 32) {
            warp_hist[warp][b] = 0;
        }
        asm volatile("" ::: "memory");

        // Step 1: 8-ballot per-warp histogram (0 atomics).
        for (int base = w_start; base < w_end; base += 32) {
            const int      i     = base + lane;
            const bool     valid = i < w_end;
            const uint32_t d     = valid ? ((src[i] >> shift) & 0xFFu) : 0u;

            uint32_t eq = __ballot(valid);
#pragma unroll
            for (int bit = 0; bit < 8; ++bit) {
                const bool     b = (d >> bit) & 1u;
                const uint32_t m = __ballot(valid && b);
                eq &= (b ? m : ~m);
            }
            if (valid && (eq & lane_lt) == 0u) {
                warp_hist[warp][d] += __popc(eq);
            }
        }
        __syncthreads();

        // Step 2: 256-way parallel exclusive prefix sum across the 256 bins (thread tid owns bin tid).
        int bin_total = 0;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            bin_total += warp_hist[w][tid];
        }
        int w_scan = bin_total;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const int v = __shfl_up(w_scan, off, 32);
            if (lane >= off) {
                w_scan += v;
            }
        }
        if (lane == 31) {
            sm_warp_sum[warp] = w_scan;
        }
        __syncthreads();
        if (tid == 0) {
            int acc = 0;
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                const int c = sm_warp_sum[w];
                sm_warp_sum[w] = acc;
                acc += c;
            }
        }
        __syncthreads();

        int off = sm_warp_sum[warp] + (w_scan - bin_total);
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            const int c = warp_hist[w][tid];
            warp_hist[w][tid] = off;
            off += c;
        }
        __syncthreads();

        // Step 3: Stable 8-ballot scatter preserving warp order and intra-warp lane order.
        for (int base = w_start; base < w_end; base += 32) {
            const int      i     = base + lane;
            const bool     valid = i < w_end;
            const uint32_t val   = valid ? src[i] : 0u;
            const uint32_t d     = valid ? ((val >> shift) & 0xFFu) : 0u;

            uint32_t eq = __ballot(valid);
#pragma unroll
            for (int bit = 0; bit < 8; ++bit) {
                const bool     b = (d >> bit) & 1u;
                const uint32_t m = __ballot(valid && b);
                eq &= (b ? m : ~m);
            }
            const int rank   = __popc(eq & lane_lt);
            const int cnt    = __popc(eq);
            const int base_d = valid ? warp_hist[warp][d] : 0;
            asm volatile("" ::: "memory");
            if (valid) {
                dst[base_d + rank] = val;
                if (rank == 0) {
                    warp_hist[warp][d] = base_d + cnt;
                }
            }
            asm volatile("" ::: "memory");
        }
        __syncthreads();
    }
    if (n_passes & 1) {
        for (int i = tid; i < N; i += blockDim.x) {
            buf0[i] = buf1[i];
        }
        __syncthreads();
    }
}

// Stable 4-bit (16-bin) LSD radix sort on key >> 8 (cell_id) for general cell-level fallback.
// Always runs an even number of passes (4 for n_kv <= 65536, 6 for n_kv < 2^24) so sorted output is in buf0; callers must pass
// an even n_passes <= 6 (shift 8 + 4 * pass stays <= 28).
static __device__ __forceinline__ void qsa_radix_sort_4bit(
        uint32_t * buf0,
        uint32_t * buf1,
        int32_t  (* warp_hist)[16],
        const int  N,
        const int  n_passes,
        const int  tid,
        const int  warp,
        const int  lane) {
    const uint32_t lane_lt = lane == 0 ? 0u : ((1u << lane) - 1u);
    const int w_start = int((int64_t(warp)     * N) / 8);
    const int w_end   = int((int64_t(warp + 1) * N) / 8);

    for (int pass = 0; pass < n_passes; ++pass) {
        const int shift = 8 + 4 * pass;
        const uint32_t * __restrict__ src = (pass & 1) ? buf1 : buf0;
        uint32_t       * __restrict__ dst = (pass & 1) ? buf0 : buf1;

        if (lane < 16) {
            warp_hist[warp][lane] = 0;
        }
        asm volatile("" ::: "memory");

        // Step 1: 4-ballot per-warp histogram (0 atomics).
        for (int base = w_start; base < w_end; base += 32) {
            const int  i     = base + lane;
            const bool valid = i < w_end;
            const uint32_t d = valid ? ((src[i] >> shift) & 0xFu) : 0u;

            uint32_t eq = __ballot(valid);
#pragma unroll
            for (int bit = 0; bit < 4; ++bit) {
                const bool     b = (d >> bit) & 1u;
                const uint32_t m = __ballot(valid && b);
                eq &= (b ? m : ~m);
            }
            if (valid && (eq & lane_lt) == 0u) {
                warp_hist[warp][d] += __popc(eq);
            }
        }
        __syncthreads();

        // Step 2: Bin-major, then warp-major exclusive prefix sum over 128 counts.
        if (tid == 0) {
            int off = 0;
            for (int b = 0; b < 16; ++b) {
#pragma unroll
                for (int w = 0; w < 8; ++w) {
                    const int c = warp_hist[w][b];
                    warp_hist[w][b] = off;
                    off += c;
                }
            }
        }
        __syncthreads();

        // Step 3: Stable 4-ballot scatter preserving warp order and intra-warp lane order.
        for (int base = w_start; base < w_end; base += 32) {
            const int      i     = base + lane;
            const bool     valid = i < w_end;
            const uint32_t val   = valid ? src[i] : 0u;
            const uint32_t d     = valid ? ((val >> shift) & 0xFu) : 0u;

            uint32_t eq = __ballot(valid);
#pragma unroll
            for (int bit = 0; bit < 4; ++bit) {
                const bool     b = (d >> bit) & 1u;
                const uint32_t m = __ballot(valid && b);
                eq &= (b ? m : ~m);
            }
            const int rank   = __popc(eq & lane_lt);
            const int cnt    = __popc(eq);
            const int base_d = valid ? warp_hist[warp][d] : 0;
            asm volatile("" ::: "memory");
            if (valid) {
                dst[base_d + rank] = val;
                if (rank == 0) {
                    warp_hist[warp][d] = base_d + cnt;
                }
            }
            asm volatile("" ::: "memory");
        }
        __syncthreads();
    }
}

// Kernel A: Build per-8-query-tile strictly ascending unique row indices + even/odd 32-bit query bitmasks
// directly from (pool_idxs, tail_idxs, top_k, score) without materializing [n_kv, n_tokens] F16 mask.
__launch_bounds__(256, 1)
static __global__ void qwen4_qsa_build_tile_sparse(
        const int32_t * __restrict__ pool_idxs,
        const int32_t * __restrict__ tail_idxs,
        const int32_t * __restrict__ top_k,
        const float   * __restrict__ score,
        int32_t       * __restrict__ tile_rows,
        uint32_t      * __restrict__ tile_mask_eo,
        int32_t       * __restrict__ tile_counts,
        uint32_t      * __restrict__ sort_tmp,
        const int n_seq_tokens,
        const int n_kv,
        const int kpool,
        const int n_pool,
        const int n_tail,
        const int n_top_pool,
        const int stride_rows,
        const int stride_k_tiles,
        const int sort_stride,
        uint32_t      * __restrict__ trace_stats) {   // trace only (else nullptr): [0] tiles, [1] fast path A, [2] fallback, [3] fallback in sort_tmp
    const int tid    = threadIdx.x;
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int jt     = blockIdx.x;
    const int stream = blockIdx.y;
    const int n_tiles_stream = gridDim.x;
    const int tile_idx       = stream * n_tiles_stream + jt;

    __shared__ qsa_build_lds_t lds;
    __shared__ int32_t  sm_thread_off[256];
    __shared__ int32_t  sm_warp_sum[8];
    __shared__ uint32_t sm_tail[QSA_MONO_MAX_TAILS];
    __shared__ int32_t  sm_n_up;
    __shared__ int32_t  sm_u_cand;
    __shared__ int32_t  sm_n_unique;
    __shared__ int32_t  sm_mono_ok;
    __shared__ int32_t  sm_n_tail_raw;
    __shared__ int32_t  sm_n_tail_uniq;

    const int64_t tile_row_base  = int64_t(tile_idx) * stride_rows;
    const int64_t tile_mask_base = int64_t(tile_idx) * stride_k_tiles * 16;

    const bool use_s1 = (8 * n_top_pool <= QSA_UPOOL_CAP);

    // Stage 1: Deduplicate top_k pool picks across the 8 queries of this tile in LDS when 8 * n_top_pool <= 4096.
    int n_up = 0;
    if (use_s1) {
        for (int i = tid; i < QSA_HASH_CAP; i += 256) {
            lds.s1.hash_key[i] = -1;
        }
        for (int i = tid; i < QSA_HASH_CAP / 4; i += 256) {
            lds.s1.hash_qmask[i] = 0u;
        }
        __syncthreads();

        const int total_picks = 8 * n_top_pool;
        for (int idx = tid; idx < total_picks; idx += 256) {
            const int q     = idx / n_top_pool;
            const int i     = idx - q * n_top_pool;
            const int t_seq = jt * 8 + q;
            if (t_seq >= n_seq_tokens) {
                continue;
            }
            const int     t_glob = stream * n_seq_tokens + t_seq;
            const int32_t p      = top_k[int64_t(t_glob) * n_top_pool + i];
            if (p < 0 || p >= n_pool) {
                continue;
            }
            if (score != nullptr && !(score[int64_t(t_glob) * n_pool + p] > -INFINITY)) {
                continue;
            }
            uint32_t slot = (uint32_t(p) * 2654435761u) & (QSA_HASH_CAP - 1u);
            while (true) {
                const int32_t prev = atomicCAS(&lds.s1.hash_key[slot], -1, p);
                if (prev == -1 || prev == p) {
                    atomicOr(&lds.s1.hash_qmask[slot >> 2], (1u << q) << ((slot & 3u) * 8u));
                    break;
                }
                slot = (slot + 1u) & (QSA_HASH_CAP - 1u);
            }
        }
        __syncthreads();

        // Compact occupied hash slots into [s1.u_pool, s1.u_qmask] (at LDS offset >= 40960).
        constexpr int slots_per_thread = QSA_HASH_CAP / 256; // 32
        int my_cnt = 0;
        const int s_start = tid * slots_per_thread;
        for (int k = 0; k < slots_per_thread; ++k) {
            if (lds.s1.hash_key[s_start + k] >= 0) {
                ++my_cnt;
            }
        }
        int w_scan = my_cnt;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const int v = __shfl_up(w_scan, off, 32);
            if (lane >= off) {
                w_scan += v;
            }
        }
        if (lane == 31) {
            sm_warp_sum[warp] = w_scan;
        }
        __syncthreads();
        if (tid == 0) {
            int acc = 0;
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                const int c = sm_warp_sum[w];
                sm_warp_sum[w] = acc;
                acc += c;
            }
            sm_n_up = acc;
        }
        __syncthreads();

        int out_pos = sm_warp_sum[warp] + (w_scan - my_cnt);
        for (int k = 0; k < slots_per_thread; ++k) {
            const int     slot = s_start + k;
            const int32_t p    = lds.s1.hash_key[slot];
            if (p >= 0) {
                lds.s1.u_pool[out_pos]  = p;
                lds.s1.u_qmask[out_pos] = uint8_t((lds.s1.hash_qmask[slot >> 2] >> ((slot & 3) * 8)) & 0xFFu);
                ++out_pos;
            }
        }
        __syncthreads();
        n_up = sm_n_up;
    }

    // Fast Path A: Sort the <= 4096 unique pools in LDS via 8-bit radix sort (2 passes up to 256K ctx)
    // and expand directly when pool cells are strictly ascending and tails either fall inside an already
    // selected pool or append strictly after the last pool cell (zero DDR5 sort_tmp traffic).
    const bool try_mono = use_s1 && n_up > 0 && n_pool <= (1 << 24) &&
                          (8 * n_tail <= QSA_MONO_MAX_TAILS) &&
                          (int64_t(n_up) * kpool + int64_t(8) * n_tail <= QSA_MONO_MAX_ROWS);
    bool     fast_done      = false;
    int      n_unique       = 0;
    uint32_t * qmask_u32    = nullptr;

    if (try_mono) {
        // Pack (pool_id << 8) | qmask into s2p.pbuf0 [0..16384), strictly before s1.u_pool [40960..61440).
        for (int i = tid; i < n_up; i += 256) {
            lds.s2p.pbuf0[i] = (uint32_t(lds.s1.u_pool[i]) << 8) | uint32_t(lds.s1.u_qmask[i]);
        }
        if (tid == 0) {
            sm_mono_ok    = 1;
            sm_n_tail_raw = 0;
        }
        __syncthreads();

        // Collect the <= 64 raw tail cells while sorting pools.
        const int total_tails = 8 * n_tail;
        if (tid < total_tails) {
            const int q     = tid / n_tail;
            const int e     = tid - q * n_tail;
            const int t_seq = jt * 8 + q;
            if (t_seq < n_seq_tokens) {
                const int     t_glob = stream * n_seq_tokens + t_seq;
                const int32_t c      = tail_idxs[int64_t(t_glob) * n_tail + e];
                if (c >= 0 && c < n_kv) {
                    const int pos = atomicAdd(&sm_n_tail_raw, 1);
                    sm_tail[pos] = (uint32_t(c) << 8) | (1u << q);
                }
            }
        }

        // try_mono requires n_pool <= 2^24, so pool_id < 2^24 sits in key bits 8..31: 3 digits at most (n_passes must stay <= 3)
        const int pool_passes = (n_pool <= 65536) ? 2 : 3;
        qsa_radix_sort_8bit_lds(lds.s2p.pbuf0, lds.s2p.pbuf1, lds.s2p.hist, sm_warp_sum,
                                n_up, pool_passes, tid, warp, lane);

        // Verify strict cell monotonicity across all sorted pools (0 <= c_0 < ... < c_{kpool-1} < n_kv,
        // and first_cell(u) > last_cell(u-1)). Also sort & deduplicate the <= 64 tail cells on tid == 0.
        for (int u = tid; u < n_up; u += 256) {
            const int32_t p    = int32_t(lds.s2p.pbuf0[u] >> 8);
            const int32_t c0   = pool_idxs[int64_t(p) * kpool];
            bool ok = (c0 >= 0 && c0 < n_kv);
            int32_t prev_c = c0;
            for (int m = 1; m < kpool; ++m) {
                const int32_t cm = pool_idxs[int64_t(p) * kpool + m];
                if (cm <= prev_c || cm >= n_kv) {
                    ok = false;
                }
                prev_c = cm;
            }
            if (ok && u > 0) {
                const int32_t p_prev  = int32_t(lds.s2p.pbuf0[u - 1] >> 8);
                const int32_t prev_hi = pool_idxs[int64_t(p_prev) * kpool + (kpool - 1)];
                if (c0 <= prev_hi) {
                    ok = false;
                }
            }
            if (!ok) {
                sm_mono_ok = 0;
            }
        }
        if (tid == 0) {
            const int ntr = sm_n_tail_raw;
            for (int i = 1; i < ntr; ++i) {
                const uint32_t key = sm_tail[i];
                int j = i - 1;
                while (j >= 0 && (sm_tail[j] >> 8) > (key >> 8)) {
                    sm_tail[j + 1] = sm_tail[j];
                    --j;
                }
                sm_tail[j + 1] = key;
            }
            int ntu = 0;
            for (int i = 0; i < ntr; ++i) {
                if (ntu > 0 && (sm_tail[ntu - 1] >> 8) == (sm_tail[i] >> 8)) {
                    sm_tail[ntu - 1] |= (sm_tail[i] & 0xFFu);
                } else {
                    sm_tail[ntu++] = sm_tail[i];
                }
            }
            sm_n_tail_uniq = ntu;
        }
        __syncthreads();

        if (sm_mono_ok != 0) {
            // Check every deduped tail cell (<= 24 on Qwen4): must either match a cell in a selected pool
            // (merged into mono_qmask) or lie strictly after the last pool cell (appended in ascending order).
            const int     n_pool_cells = n_up * kpool;
            const int     ntu          = sm_n_tail_uniq;
            const int32_t p_last       = int32_t(lds.s2p.pbuf0[n_up - 1] >> 8);
            const int32_t last_pool_c  = pool_idxs[int64_t(p_last) * kpool + (kpool - 1)];

            // Zero mono_qmask for all pool cells + up to ntu appended tails.
            const int n_qm_u32 = (n_pool_cells + ntu + 3) / 4;
            for (int i = tid; i < n_qm_u32; i += 256) {
                lds.s2p.mono_qmask[i] = 0u;
            }
            __syncthreads();

            // Thread 0 classifies each tail entry into:
            //   - matched pool cell index in [0, n_pool_cells) (stored in sm_thread_off[t])
            //   - strictly > last_pool_c -> append position >= n_pool_cells (stored in sm_thread_off[t])
            //   - strictly between two selected pools -> sm_mono_ok = 0 (fall back to cell sort)
            if (tid == 0) {
                int n_append = 0;
                for (int ti = 0; ti < ntu; ++ti) {
                    const int32_t ct = int32_t(sm_tail[ti] >> 8);
                    if (ct > last_pool_c) {
                        sm_thread_off[ti] = n_pool_cells + n_append;
                        ++n_append;
                    } else {
                        // Binary search for largest u with pool_idxs[p(u)*kpool] <= ct.
                        int lo = 0, hi = n_up - 1, hit = -1;
                        while (lo <= hi) {
                            const int     mid = (lo + hi) >> 1;
                            const int32_t pm  = int32_t(lds.s2p.pbuf0[mid] >> 8);
                            const int32_t c0  = pool_idxs[int64_t(pm) * kpool];
                            if (c0 <= ct) {
                                hit = mid;
                                lo  = mid + 1;
                            } else {
                                hi  = mid - 1;
                            }
                        }
                        int matched_pos = -1;
                        if (hit >= 0) {
                            const int32_t ph = int32_t(lds.s2p.pbuf0[hit] >> 8);
                            for (int m = 0; m < kpool; ++m) {
                                if (pool_idxs[int64_t(ph) * kpool + m] == ct) {
                                    matched_pos = hit * kpool + m;
                                    break;
                                }
                            }
                        }
                        if (matched_pos >= 0) {
                            sm_thread_off[ti] = matched_pos;
                        } else {
                            sm_mono_ok = 0;
                            break;
                        }
                    }
                }
                sm_n_unique = n_pool_cells + n_append;
            }
            __syncthreads();

            if (sm_mono_ok != 0) {
                // Direct 1-pass coalesced expansion into tile_rows + mono_qmask (0 cell-sort passes, 0 DDR5 sort_tmp!).
                uint8_t * mono_qm_b = reinterpret_cast<uint8_t *>(lds.s2p.mono_qmask);
                for (int idx = tid; idx < n_pool_cells; idx += 256) {
                    const int      u  = idx / kpool;
                    const int      m  = idx - u * kpool;
                    const uint32_t pk = lds.s2p.pbuf0[u];
                    const int32_t  p  = int32_t(pk >> 8);
                    tile_rows[tile_row_base + idx] = pool_idxs[int64_t(p) * kpool + m];
                    mono_qm_b[idx]                 = uint8_t(pk & 0xFFu);
                }
                __syncthreads();

                if (tid < ntu) {
                    const int      pos = sm_thread_off[tid];
                    const int32_t  ct  = int32_t(sm_tail[tid] >> 8);
                    const uint32_t qmt = sm_tail[tid] & 0xFFu;
                    if (pos >= n_pool_cells) {
                        tile_rows[tile_row_base + pos] = ct;
                    }
                    atomicOr(&lds.s2p.mono_qmask[pos >> 2], qmt << ((pos & 3) * 8));
                }
                __syncthreads();

                n_unique  = sm_n_unique;
                qmask_u32 = lds.s2p.mono_qmask;
                fast_done = true;
            }
        }
    }

    if (trace_stats != nullptr && tid == 0) {
        atomicAdd(&trace_stats[0], 1u);
        atomicAdd(&trace_stats[fast_done ? 1 : 2], 1u);
    }

    if (!fast_done) {
        // General fallback (non-monotonic pools/tails, tail between unselected pools, n_up == 0, or 8*n_top_pool > 4096):
        // Expand live pools + valid tails into (cell_id << 8) | qmask, sort ascending by cell_id, deduplicate.
        const int64_t u_upper  = (use_s1 ? int64_t(n_up) * kpool : int64_t(8) * n_top_pool * kpool) + int64_t(8) * n_tail;
        const bool    overflow = u_upper > QSA_LDS_CAP;
        if (trace_stats != nullptr && tid == 0 && overflow) {
            atomicAdd(&trace_stats[3], 1u);
        }

        // If try_mono ran and fell back, pbuf0[0..n_up-1] still holds (pool << 8) | qm (while s1.u_pool was overwritten by mono_qmask).
        uint32_t * buf0 = overflow ? (sort_tmp + int64_t(tile_idx) * (2 * int64_t(sort_stride))) : lds.s2.buf0;
        uint32_t * buf1 = overflow ? (buf0 + sort_stride)                                         : lds.s2.buf1;

        if (tid == 0) {
            sm_u_cand = 0;
        }
        __syncthreads();

        if (use_s1) {
            if (try_mono) {
                // Save sorted (pool<<8)|qm from s2p.pbuf0 [0..16384) back into s1.u_pool/u_qmask [40960..61440)
                // before writing cell entries into lds.s2.buf0 [0..28672).
                for (int i = tid; i < n_up; i += 256) {
                    const uint32_t pk = lds.s2p.pbuf0[i];
                    lds.s1.u_pool[i]  = int32_t(pk >> 8);
                    lds.s1.u_qmask[i] = uint8_t(pk & 0xFFu);
                }
                __syncthreads();
            }
            const int total_pool_cells = n_up * kpool;
            for (int idx = tid; idx < total_pool_cells; idx += 256) {
                const int      u  = idx / kpool;
                const int      m  = idx - u * kpool;
                const int32_t  p  = lds.s1.u_pool[u];
                const uint32_t qm = lds.s1.u_qmask[u];
                const int32_t  c  = pool_idxs[int64_t(p) * kpool + m];
                if (c >= 0 && c < n_kv) {
                    const int pos = atomicAdd(&sm_u_cand, 1);
                    buf0[pos] = (uint32_t(c) << 8) | qm;
                }
            }
        } else {
            const int64_t total_raw = int64_t(8) * n_top_pool * kpool;
            for (int64_t idx = tid; idx < total_raw; idx += 256) {
                const int m     = int(idx % kpool);
                const int pi    = int(idx / kpool);
                const int q     = pi / n_top_pool;
                const int i     = pi - q * n_top_pool;
                const int t_seq = jt * 8 + q;
                if (t_seq >= n_seq_tokens) {
                    continue;
                }
                const int     t_glob = stream * n_seq_tokens + t_seq;
                const int32_t p      = top_k[int64_t(t_glob) * n_top_pool + i];
                if (p < 0 || p >= n_pool) {
                    continue;
                }
                if (score != nullptr && !(score[int64_t(t_glob) * n_pool + p] > -INFINITY)) {
                    continue;
                }
                const int32_t c = pool_idxs[int64_t(p) * kpool + m];
                if (c >= 0 && c < n_kv) {
                    const int pos = atomicAdd(&sm_u_cand, 1);
                    buf0[pos] = (uint32_t(c) << 8) | (1u << q);
                }
            }
        }

        const int total_tails = 8 * n_tail;
        for (int idx = tid; idx < total_tails; idx += 256) {
            const int q     = idx / n_tail;
            const int e     = idx - q * n_tail;
            const int t_seq = jt * 8 + q;
            if (t_seq >= n_seq_tokens) {
                continue;
            }
            const int     t_glob = stream * n_seq_tokens + t_seq;
            const int32_t c      = tail_idxs[int64_t(t_glob) * n_tail + e];
            if (c >= 0 && c < n_kv) {
                const int pos = atomicAdd(&sm_u_cand, 1);
                buf0[pos] = (uint32_t(c) << 8) | (1u << q);
            }
        }
        __syncthreads();

        const int u_cand = sm_u_cand;
        if (u_cand == 0) {
            if (tid == 0) {
                tile_counts[tile_idx] = 0;
            }
            if (tid < 64) {
                tile_rows[tile_row_base + tid] = 0;
            }
            if (tid < 16) {
                tile_mask_eo[tile_mask_base + tid] = 0u;
            }
            return;
        }

        const int n_passes = (n_kv <= 65536) ? 4 : 6;
        qsa_radix_sort_4bit(buf0, buf1, lds.s2.warp_hist, u_cand, n_passes, tid, warp, lane);

        const int t_start = int((int64_t(tid)     * u_cand) / 256);
        const int t_end   = int((int64_t(tid + 1) * u_cand) / 256);

        int my_starts = 0;
        for (int i = t_start; i < t_end; ++i) {
            if (i == 0 || (buf0[i] >> 8) != (buf0[i - 1] >> 8)) {
                ++my_starts;
            }
        }
        int w_scan = my_starts;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const int v = __shfl_up(w_scan, off, 32);
            if (lane >= off) {
                w_scan += v;
            }
        }
        if (lane == 31) {
            sm_warp_sum[warp] = w_scan;
        }
        __syncthreads();
        if (tid == 0) {
            int acc = 0;
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                const int c = sm_warp_sum[w];
                sm_warp_sum[w] = acc;
                acc += c;
            }
            sm_n_unique = acc;
        }
        __syncthreads();

        n_unique = sm_n_unique;
        sm_thread_off[tid] = sm_warp_sum[warp] + (w_scan - my_starts);

        qmask_u32 = overflow ? lds.s3_ovf.qmask_u32 : lds.s2.buf1;
        const int n_qmask_u32 = (n_unique + 3) / 4;
        for (int i = tid; i < n_qmask_u32; i += 256) {
            qmask_u32[i] = 0u;
        }
        __syncthreads();

        if (t_start < t_end) {
            int      out_idx  = sm_thread_off[tid] - 1;
            uint32_t acc_mask = 0u;
            bool     has_acc  = false;
            for (int i = t_start; i < t_end; ++i) {
                const uint32_t key      = buf0[i];
                const int32_t  cell     = int32_t(key >> 8);
                const uint32_t qm       = key & 0xFFu;
                const bool     is_start = (i == 0) || ((buf0[i - 1] >> 8) != (key >> 8));
                if (is_start) {
                    if (has_acc) {
                        atomicOr(&qmask_u32[out_idx >> 2], acc_mask << ((out_idx & 3) * 8));
                    }
                    ++out_idx;
                    tile_rows[tile_row_base + out_idx] = cell;
                    acc_mask = qm;
                    has_acc  = true;
                } else {
                    acc_mask |= qm;
                    has_acc   = true;
                }
            }
            if (has_acc) {
                atomicOr(&qmask_u32[out_idx >> 2], acc_mask << ((out_idx & 3) * 8));
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
        tile_counts[tile_idx] = n_unique;
    }

    // Pad tail rows to a multiple of 64 using tile_rows[tile_row_base] (guaranteed live, finite, in-bounds, L2-hot).
    const int     n_pad   = int(GGML_PAD(n_unique, 64));
    const int32_t pad_row = tile_rows[tile_row_base];
    for (int i = n_unique + tid; i < n_pad; i += 256) {
        tile_rows[tile_row_base + i] = pad_row;
    }

    // Pack 16 uint32_t (q0_even, q0_odd, ..., q7_even, q7_odd) per 64-row KV tile via wave32 ballot.
    const uint8_t * qmask_bytes = reinterpret_cast<const uint8_t *>(qmask_u32);
    const int n_k_tiles = n_pad / 64;
    for (int kb0 = warp; kb0 < n_k_tiles; kb0 += 8) {
        const int     i_even = kb0 * 64 + 2 * lane;
        const int     i_odd  = i_even + 1;
        const uint8_t me     = i_even < n_unique ? qmask_bytes[i_even] : 0u;
        const uint8_t mo     = i_odd  < n_unique ? qmask_bytes[i_odd]  : 0u;

        uint32_t out_word = 0u;
#pragma unroll
        for (int q = 0; q < 8; ++q) {
            const uint32_t m_even = __ballot((me >> q) & 1u);
            const uint32_t m_odd  = __ballot((mo >> q) & 1u);
            if (lane == 2 * q + 0) {
                out_word = m_even;
            }
            if (lane == 2 * q + 1) {
                out_word = m_odd;
            }
        }
        if (lane < 16) {
            tile_mask_eo[tile_mask_base + int64_t(kb0) * 16 + lane] = out_word;
        }
    }
}

// ------------------------------------------------------------------------------------------------------------------
// Kernel B: Direct tile-sparse prefill attention on gfx1103 (D256, ncols1=8, ncols2=8, Q8_0 or F16 K/V,
// both whole-tile and Stream-K schedules matching upstream flash_attn_ext_f16<256,256,8,8,...,true> 0-ULP).
//   - Zero LDS mask bytes (4-SGPR scalar uint4 load from tile_mask_eo per 64-row KV tile).
//   - Quad-lane blk->d load + RDNA3 DPP quad_perm broadcast on Q8_0 (4x fewer scale loads, Rq 12 -> 9 VGPRs).
//   - Overlapped store_vt(V0) + load_v(V1) before softmax, plus Tier-1 warp_active skip when mw == {0,0,0,0}.
//   - Grid order (n_head_kv, n_tiles_stream, n_stream) on !use_stream_k for adjacent-tile L2 KV sharing.
//   - Stream-K schedule (tiles_efficiency_percent < 75, T >= 5) using upstream flash_attn_stream_k_fixup_{uniform,general}.
//   - qwen4.qsa_pfattn_pipe (Q8_0): two register sets of gathered K/V quarters, each issued two phases before its LDS store.
// ------------------------------------------------------------------------------------------------------------------

#define QWEN4_PF_STRIDE     (128 + 4)
#define QWEN4_PF_STRIDE_KS  (64 + 4)
#define QWEN4_PF_STRIDE_VT  (2 * 16 + 4)
#define QWEN4_PF_NBYTES_LDS ((64 * QWEN4_PF_STRIDE + 128 * QWEN4_PF_STRIDE_VT) * sizeof(half2))

static __device__ __forceinline__ uint32_t qwen4_pf_opaque(uint32_t v) {
    asm volatile("" : "+v"(v));
    return v;
}

static __device__ __forceinline__ int qwen4_pf_pair_pos(const int p) {
    return (p & ~15) | ((p + (p >> 4)) & 15);
}

static __device__ __forceinline__ void qwen4_pf_sync_lds() {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}

// Matches OCML expf on non-positive inputs bit-for-bit on ROCm 10.1 / gfx1103 (same polynomial as qwen35-pfattn.cuh).
// Re-verify tests/hip-qsa-pfattn on any ROCm upgrade to confirm OCML expf parity.
static __device__ __forceinline__ float qwen4_pf_expf_nonpos(const float x) {
#pragma clang fp contract(off)
    const float ph = x * 0x1.715476p+0f;
    const float pl = __builtin_fmaf(x, 0x1.4ae0bep-26f, __builtin_fmaf(x, 0x1.715476p+0f, -ph));
    const float e  = __builtin_rintf(ph);
    const float r  = __builtin_amdgcn_ldexpf(__builtin_amdgcn_exp2f((ph - e) + pl), int(e));
    return x < -0x1.9d1da0p+6f ? 0.0f : r;
}

static __device__ __forceinline__ uint32_t qwen4_pf_swap16(const uint32_t v) {
    return __builtin_amdgcn_permlanex16(v, v, 0x76543210u, 0xfedcba98u, false, false);
}

static __device__ __forceinline__ float qwen4_pf_swap16(const float v) {
    return __uint_as_float(qwen4_pf_swap16(__float_as_uint(v)));
}

static __device__ __forceinline__ uint32_t qwen4_pf_dpp_quad_bcast(const uint32_t v, const int q) {
    // RDNA3 DPP quad_perm: broadcast lane q (0..3) of each 4-lane quad to all 4 lanes in 1 cycle.
    if (q == 0) return __builtin_amdgcn_mov_dpp(v, 0x00, 0xF, 0xF, true);
    if (q == 1) return __builtin_amdgcn_mov_dpp(v, 0x55, 0xF, 0xF, true);
    if (q == 2) return __builtin_amdgcn_mov_dpp(v, 0xAA, 0xF, 0xF, true);
    return             __builtin_amdgcn_mov_dpp(v, 0xFF, 0xF, 0xF, true);
}

template<typename T_B, typename T_C>
static __device__ __forceinline__ T_B qwen4_pf_get_half2(const T_C & c) {
    const uint32_t sel = threadIdx.x < 16 ? 0x05040100u : 0x01000504u;
    T_B ret;
#pragma unroll
    for (int l = 0; l < T_C::ne; l += 2) {
        const half2    own2 = make_half2(c.x[l + 0], c.x[l + 1]);
        const uint32_t own  = *((const uint32_t *) &own2);
        const uint32_t oth  = qwen4_pf_swap16(own);
        const uint32_t r0   = ggml_hip_perm(oth, own, sel);
        const uint32_t r1   = ggml_hip_perm(oth, own, sel + 0x02020202u);
        ret.x[l + 0] = *((const half2 *) &r0);
        ret.x[l + 1] = *((const half2 *) &r1);
    }
    return ret;
}

static __device__ __forceinline__ void qwen4_pf_load_index(
        int32_t * const __restrict__ idx, const int row0, const int32_t * const __restrict__ indices) {
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        idx[q] = indices[row0 + threadIdx.y * 4 + q];
    }
}

// F16 path loads + stores
static __device__ __forceinline__ void qwen4_pf_f16_load_ks(
        half2 (* __restrict__ R)[4], const char * const __restrict__ K, const uint32_t stride_b,
        const int32_t (* __restrict__ idx)[4], const int s) {
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const int i0 = idx[0][q];
        const int i1 = idx[1][q];
        const uint32_t off = uint32_t(__umul24(threadIdx.x < 16 ? i0 : i1, stride_b)) + uint32_t(s * 256) + (threadIdx.x % 16) * 16;
        ggml_cuda_memcpy_1<16>(R[q], K + off);
    }
}

static __device__ __forceinline__ void qwen4_pf_f16_load_v(
        half2 (* __restrict__ R)[4], const char * const __restrict__ V, const uint32_t stride_b,
        const int32_t * const __restrict__ idx) {
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const uint32_t off = uint32_t(__umul24(idx[q], stride_b)) + threadIdx.x * 16;
        ggml_cuda_memcpy_1<16>(R[q], V + off);
    }
}

static __device__ __forceinline__ void qwen4_pf_f16_store_ks(half2 * const __restrict__ tile, const half2 (* __restrict__ R)[4]) {
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const int row = (threadIdx.x / 16) * 32 + threadIdx.y * 4 + q;
        ggml_cuda_memcpy_1<16>(tile + row * QWEN4_PF_STRIDE_KS + (threadIdx.x % 16) * 4, R[q]);
    }
    asm volatile("" ::: "memory");
}

static __device__ __forceinline__ void qwen4_pf_f16_store_vt(
        half2 * const __restrict__ tile, const half2 (* __restrict__ R)[4], const int valid_rows) {
    const uint32_t * r = (const uint32_t *) R;
    const uint32_t m0 = valid_rows > 0 ? 0xFFFFFFFFu : 0u;
    const uint32_t m1 = valid_rows > 1 ? 0xFFFFFFFFu : 0u;
    const uint32_t m2 = valid_rows > 2 ? 0xFFFFFFFFu : 0u;
    const uint32_t m3 = valid_rows > 3 ? 0xFFFFFFFFu : 0u;
#pragma unroll
    for (int d = 0; d < 4; ++d) {
        const uint32_t a = r[0 * 4 + d] & m0;
        const uint32_t b = r[1 * 4 + d] & m1;
        const uint32_t c = r[2 * 4 + d] & m2;
        const uint32_t g = r[3 * 4 + d] & m3;
        __align__(8) const uint32_t lo[2] = { (a & 0xFFFFu) | (b << 16), (c & 0xFFFFu) | (g << 16) };
        __align__(8) const uint32_t hi[2] = { (a >> 16) | (b & 0xFFFF0000u), (c >> 16) | (g & 0xFFFF0000u) };
        half2 * dst = tile + qwen4_pf_pair_pos(threadIdx.x * 4 + d) * QWEN4_PF_STRIDE_VT + threadIdx.y * 2;
        ggml_cuda_memcpy_1<8>(dst +  0, lo);
        ggml_cuda_memcpy_1<8>(dst + 16, hi);
    }
    asm volatile("" ::: "memory");
}

// Q8_0 path: quad-lane scale load (lane & 3 == q loads blk->d for row q) shrinks Rq from 12 -> 9 VGPRs
// and cuts blk->d loads 4x; DPP quad_perm broadcasts each row's scale across the 4 lanes of the quad in 1 cycle.
struct qwen4_pf_q8 {
    uint32_t qs[4][2];
    uint32_t d;
};

static __device__ __forceinline__ void qwen4_pf_q8_load_ks(
        qwen4_pf_q8 & Rq, const char * const __restrict__ K, const uint32_t stride_b,
        const int32_t (* __restrict__ idx)[4], const int s) {
    const int      lane    = threadIdx.x;
    const bool     lo_half = (lane < 16);
    const int      e       = 16 * s + (lane & 15);
    const uint32_t blk_off = uint32_t((e >> 2) * int(sizeof(block_q8_0)));
    const uint32_t qs_off  = blk_off + uint32_t(sizeof(half) + (e & 3) * 8);

    const int row0 = lo_half ? idx[0][0] : idx[1][0];
    const int row1 = lo_half ? idx[0][1] : idx[1][1];
    const int row2 = lo_half ? idx[0][2] : idx[1][2];
    const int row3 = lo_half ? idx[0][3] : idx[1][3];

    const uint32_t o0 = uint32_t(__umul24(row0, stride_b));
    const uint32_t o1 = uint32_t(__umul24(row1, stride_b));
    const uint32_t o2 = uint32_t(__umul24(row2, stride_b));
    const uint32_t o3 = uint32_t(__umul24(row3, stride_b));

    __builtin_memcpy(Rq.qs[0], K + (o0 + qs_off), sizeof(Rq.qs[0]));
    __builtin_memcpy(Rq.qs[1], K + (o1 + qs_off), sizeof(Rq.qs[1]));
    __builtin_memcpy(Rq.qs[2], K + (o2 + qs_off), sizeof(Rq.qs[2]));
    __builtin_memcpy(Rq.qs[3], K + (o3 + qs_off), sizeof(Rq.qs[3]));

    const int      qd = lane & 3;
    const uint32_t od = (qd == 0) ? o0 : ((qd == 1) ? o1 : ((qd == 2) ? o2 : o3));
    uint16_t d16;
    __builtin_memcpy(&d16, K + (od + blk_off), sizeof(d16));
    Rq.d = d16;
}

static __device__ __forceinline__ void qwen4_pf_q8_load_v(
        qwen4_pf_q8 & Rq, const char * const __restrict__ V, const uint32_t stride_b,
        const int32_t * const __restrict__ idx) {
    const int      lane    = threadIdx.x;
    const uint32_t blk_off = uint32_t((lane >> 2) * int(sizeof(block_q8_0)));
    const uint32_t qs_off  = blk_off + uint32_t(sizeof(half) + (lane & 3) * 8);

    const uint32_t o0 = uint32_t(__umul24(idx[0], stride_b));
    const uint32_t o1 = uint32_t(__umul24(idx[1], stride_b));
    const uint32_t o2 = uint32_t(__umul24(idx[2], stride_b));
    const uint32_t o3 = uint32_t(__umul24(idx[3], stride_b));

    __builtin_memcpy(Rq.qs[0], V + (o0 + qs_off), sizeof(Rq.qs[0]));
    __builtin_memcpy(Rq.qs[1], V + (o1 + qs_off), sizeof(Rq.qs[1]));
    __builtin_memcpy(Rq.qs[2], V + (o2 + qs_off), sizeof(Rq.qs[2]));
    __builtin_memcpy(Rq.qs[3], V + (o3 + qs_off), sizeof(Rq.qs[3]));

    const int      qd = lane & 3;
    const uint32_t od = (qd == 0) ? o0 : ((qd == 1) ? o1 : ((qd == 2) ? o2 : o3));
    uint16_t d16;
    __builtin_memcpy(&d16, V + (od + blk_off), sizeof(d16));
    Rq.d = d16;
}

// qwen4.qsa_pfattn_pipe: the 8 rows a warp gathers of a 64-row block (rows y*4+q and 32+y*4+q) are wave-uniform: one per-lane load
// brings them (lanes 0-7) and the 4 mask words of the warp pair (lanes 8-11, tile_mask_eo), v_readlane moves them to scalar registers.
// Byte offsets equal __umul24(row, stride_b) of the loads above (stride_b < 2^24, qwen4_pf_offsets_fit).
static __device__ __forceinline__ uint32_t qwen4_pf_row_off(const int32_t row, const uint32_t stride_b) {
    return (uint32_t(row) & 0xFFFFFFu) * stride_b;
}

static __device__ __forceinline__ void qwen4_pf_rows_readlane(int32_t (&rows)[8], uint4 & mw, const int32_t vrows) {
#pragma unroll
    for (int q = 0; q < 8; ++q) {
        rows[q] = __builtin_amdgcn_readlane(vrows, q);
    }
    mw.x = uint32_t(__builtin_amdgcn_readlane(vrows,  8));
    mw.y = uint32_t(__builtin_amdgcn_readlane(vrows,  9));
    mw.z = uint32_t(__builtin_amdgcn_readlane(vrows, 10));
    mw.w = uint32_t(__builtin_amdgcn_readlane(vrows, 11));
}

// qwen4_pf_q8_load_ks / qwen4_pf_q8_load_v with the rows in scalar registers. The scale is loaded as 4 bytes (the scale and 2 quants
// of the same block): with 16-bit loads the compiler packs the scales of two register sets into the halves of one VGPR (d16 / d16_hi),
// and the store of one set then waits for the newer load of the other. The stores read bytes 0-1 only.
static __device__ __forceinline__ void qwen4_pf_q8_load_ks_u(
        qwen4_pf_q8 & Rq, const char * const __restrict__ K, const uint32_t stride_b, const int32_t (&rows)[8], const int s) {
    const int      lane    = threadIdx.x;
    const bool     lo_half = (lane < 16);
    const int      e       = 16 * s + (lane & 15);
    const uint32_t blk_off = uint32_t((e >> 2) * int(sizeof(block_q8_0)));
    const uint32_t qs_off  = blk_off + uint32_t(sizeof(half) + (e & 3) * 8);

    uint32_t o[4];
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const uint32_t a = qwen4_pf_row_off(rows[q],     stride_b);
        const uint32_t b = qwen4_pf_row_off(rows[4 + q], stride_b);
        o[q] = lo_half ? a : b;
    }
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        __builtin_memcpy(Rq.qs[q], K + (o[q] + qs_off), sizeof(Rq.qs[q]));
    }
    const int      qd = lane & 3;
    const uint32_t od = (qd == 0) ? o[0] : ((qd == 1) ? o[1] : ((qd == 2) ? o[2] : o[3]));
    __builtin_memcpy(&Rq.d, K + (od + blk_off), sizeof(Rq.d));
}

static __device__ __forceinline__ void qwen4_pf_q8_load_v_u(
        qwen4_pf_q8 & Rq, const char * const __restrict__ V, const uint32_t stride_b, const int32_t * const rows) {
    const int      lane    = threadIdx.x;
    const uint32_t blk_off = uint32_t((lane >> 2) * int(sizeof(block_q8_0)));
    const uint32_t qs_off  = blk_off + uint32_t(sizeof(half) + (lane & 3) * 8);

    uint32_t o[4];
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        o[q] = qwen4_pf_row_off(rows[q], stride_b);
    }
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        __builtin_memcpy(Rq.qs[q], V + (o[q] + qs_off), sizeof(Rq.qs[q]));
    }
    const int      qd = lane & 3;
    const uint32_t od = (qd == 0) ? o[0] : ((qd == 1) ? o[1] : ((qd == 2) ? o[2] : o[3]));
    __builtin_memcpy(&Rq.d, V + (od + blk_off), sizeof(Rq.d));
}

static __device__ __forceinline__ half2 qwen4_pf_q8_deq_pair(const uint32_t qs_word, const half2 d, const bool hi) {
    const uint32_t p = ggml_hip_perm(0x64646464u, qs_word ^ 0x80808080u, hi ? 0x04030402u : 0x04010400u);
    half2 h;
    __builtin_memcpy(&h, &p, sizeof(h));
    return (h + make_half2(-1152.0f, -1152.0f)) * d;
}

static __device__ __forceinline__ void qwen4_pf_q8_store_ks(half2 * const __restrict__ tile, const qwen4_pf_q8 & Rq) {
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const uint32_t dq = qwen4_pf_dpp_quad_bcast(Rq.d, q);
        const uint32_t dd = ggml_hip_perm(dq, dq, 0x01000100u);
        half2 d;
        __builtin_memcpy(&d, &dd, sizeof(d));
        __align__(16) half2 row_h2[4];
        row_h2[0] = qwen4_pf_q8_deq_pair(Rq.qs[q][0], d, false);
        row_h2[1] = qwen4_pf_q8_deq_pair(Rq.qs[q][0], d, true);
        row_h2[2] = qwen4_pf_q8_deq_pair(Rq.qs[q][1], d, false);
        row_h2[3] = qwen4_pf_q8_deq_pair(Rq.qs[q][1], d, true);
        const int row = (threadIdx.x / 16) * 32 + threadIdx.y * 4 + q;
        ggml_cuda_memcpy_1<16>(tile + row * QWEN4_PF_STRIDE_KS + (threadIdx.x % 16) * 4, row_h2);
    }
    asm volatile("" ::: "memory");
}

static __device__ __forceinline__ void qwen4_pf_q8_store_vt(
        half2 * const __restrict__ tile, const qwen4_pf_q8 & Rq, const int valid_rows) {
    half2 d_vec[4];
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const uint32_t dq = qwen4_pf_dpp_quad_bcast(Rq.d, q);
        const uint32_t dd = (q < valid_rows) ? ggml_hip_perm(dq, dq, 0x01000100u) : 0u;
        __builtin_memcpy(&d_vec[q], &dd, sizeof(half2));
    }
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        uint32_t r[4];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            if (q < valid_rows) {
                const half2 h2 = qwen4_pf_q8_deq_pair(Rq.qs[q][c / 2], d_vec[q], (c & 1) != 0);
                __builtin_memcpy(&r[q], &h2, sizeof(uint32_t));
            } else {
                r[q] = 0u;
            }
        }
        __align__(8) const uint32_t lo[2] = { (r[0] & 0xFFFFu) | (r[1] << 16), (r[2] & 0xFFFFu) | (r[3] << 16) };
        __align__(8) const uint32_t hi[2] = { (r[0] >> 16) | (r[1] & 0xFFFF0000u), (r[2] >> 16) | (r[3] & 0xFFFF0000u) };
        half2 * dst = tile + qwen4_pf_pair_pos(threadIdx.x * 4 + c) * QWEN4_PF_STRIDE_VT + threadIdx.y * 2;
        ggml_cuda_memcpy_1<8>(dst +  0, lo);
        ggml_cuda_memcpy_1<8>(dst + 16, hi);
    }
    asm volatile("" ::: "memory");
}

template<typename T, int n>
struct qwen4_pf_frags {
    T x[n];
    __device__ __forceinline__ T & at(const int i) { return x[i]; }
};
template<typename T>
struct qwen4_pf_frags<T, 0> {
    __device__ __forceinline__ T at(const int) const { return T(); }
};

static bool qwen4_pf_offsets_fit(const ggml_tensor * t) {
    return t->ne[1] < (int64_t(1) << 24) && int64_t(t->nb[1]) < (int64_t(1) << 24) &&
           t->ne[1] * int64_t(t->nb[1]) + 1024 <= INT32_MAX;
}

// Q of the tile (ncols1 tokens x ncols2 heads) into LDS as scaled F16, with opaque thread IDs so Q-load temporaries do not stay live
// across the K/V loop.
template<int DKQ, int ncols1, int ncols2>
static __device__ __forceinline__ void qwen4_pf_load_q_tile(
        half2 * const __restrict__ tile_Q, const float2 * const __restrict__ Q_f2, const float scale,
        const int jt, const int32_t ne01, const int stride_Q1, const int stride_Q2) {
    constexpr int ncols         = ncols1 * ncols2;
    constexpr int nwarps        = 8;
    constexpr int warp_size     = 32;
    constexpr int stride_tile_Q = QWEN4_PF_STRIDE;

    const uint32_t qx = qwen4_pf_opaque(threadIdx.x) & (warp_size - 1);
    const uint32_t qy = qwen4_pf_opaque(threadIdx.y) & (nwarps - 1);
    const half2 scale_h2 = make_half2(scale, scale);
#pragma unroll
    for (int jc0 = 0; jc0 < ncols; jc0 += nwarps) {
        const int jc = jc0 + qy;
        const int j  = jc / ncols2;
        const int c  = jc % ncols2;
        if (jt * ncols1 + j < ne01) {
#pragma unroll
            for (int k0 = 0; k0 < DKQ / 2; k0 += warp_size) {
                const int    k   = k0 + qx;
                const float2 tmp = Q_f2[(jt * ncols1 + j) * stride_Q1 + c * stride_Q2 + k];
                tile_Q[jc * stride_tile_Q + k] = scale_h2 * make_half2(tmp.x, tmp.y);
            }
        } else {
#pragma unroll
            for (int k0 = 0; k0 < DKQ / 2; k0 += warp_size) {
                const int k = k0 + qx;
                tile_Q[jc * stride_tile_Q + k] = make_half2(0.0f, 0.0f);
            }
        }
    }
}

template<int DKQ, int DV, int ncols1, int ncols2, bool x_q8, bool use_stream_k, bool pipe>
static __device__ __forceinline__ void qwen4_qsa_pfattn_process_tile(
        const char     * __restrict__ Q_ptr,
        const char     * __restrict__ K_ptr,
        const char     * __restrict__ V_ptr,
        const int32_t  * __restrict__ tile_rows,
        const uint32_t * __restrict__ tile_mask_eo,
        const int32_t  * __restrict__ tile_counts,
        float          * __restrict__ dst_ptr,
        float2         * __restrict__ dst_meta,
        half2          * __restrict__ tile_Q,
        const float scale,
        const int32_t ne01,
        const int32_t ne02,
        const int32_t nb01, const int32_t nb02, const int64_t nb03,
        const uint32_t stride_K_b, const int64_t nb12, const int64_t nb13,
        const uint32_t stride_V_b, const int64_t nb22, const int64_t nb23,
        const int32_t stride_rows,
        const int32_t stride_k_tiles,
        const int n_tiles_stream,
        const int jt,
        const int z_KV,
        const int sequence,
        const int kb0_start,
        const int kb0_stop_sched,
        const bool needs_fixup,
        const bool is_fixup) {
#if defined(FLASH_ATTN_AVAILABLE) && defined(AMD_WMMA_256B_AVAILABLE)
    static_assert(DKQ == 256 && DV == 256 && ncols1 == 8 && ncols2 == 8, "written for 8x8 D256");

    constexpr int ncols          = ncols1 * ncols2; // 64
    constexpr int nwarps         = 8;
    constexpr int warp_size      = 32;
    constexpr int np             = 2;
    constexpr int nbatch_fa      = 64;
    constexpr int nbatch_combine = 64;
    constexpr int nrows          = nbatch_fa / 2;   // 32
    constexpr int cols_per_warp  = 16;
    constexpr int stride_tile_Q  = QWEN4_PF_STRIDE;

    using T_A_KQ  = tile<16,  8, half2, DATA_LAYOUT_I_MAJOR_MIRRORED>;
    using T_B_KQ  = tile<16,  8, half2, DATA_LAYOUT_I_MAJOR_MIRRORED>;
    using T_C_KQ  = tile<16, 16, float, DATA_LAYOUT_I_MAJOR>;
    using T_A_VKQ = tile<32,  8, half2, DATA_LAYOUT_I_MAJOR_MIRRORED>;
    using T_B_VKQ = tile<16,  8, half2, DATA_LAYOUT_I_MAJOR_MIRRORED>;
    using T_C_VKQ = tile<16, 16, half2, DATA_LAYOUT_I_MAJOR>;

    const int tile_idx = sequence * n_tiles_stream + jt;
    const int zt_Q     = z_KV * ncols2;

    const float2 * Q_f2   = (const float2 *) (Q_ptr + nb03 * sequence + int64_t(nb02) * zt_Q);
    const char   * K_base = K_ptr + nb13 * sequence + nb12 * z_KV;
    const char   * V_base = V_ptr + nb23 * sequence + nb22 * z_KV;
    float2       * dstk   = ((float2 *) dst_ptr) + (int64_t(sequence) * ne01 * ne02 + zt_Q) * (DV / 2);

    const int32_t  * indices = tile_rows    + int64_t(tile_idx) * stride_rows;
    const uint32_t * mask_eo = tile_mask_eo + int64_t(tile_idx) * stride_k_tiles * 16;
    const int        n_uniq  = tile_counts[tile_idx];
    const int        kb0_uniq_stop = (n_uniq + nbatch_fa - 1) / nbatch_fa;
    const int        kb0_stop_eff  = use_stream_k ? min(kb0_stop_sched, kb0_uniq_stop) : kb0_uniq_stop;

    const int stride_Q1 = nb01 / int(sizeof(float2));
    const int stride_Q2 = nb02 / int(sizeof(float2));

    half2 * tile_KV = tile_Q + ncols * stride_tile_Q;

    T_C_VKQ VKQ_C[DV / (2 * T_C_VKQ::J)];
    float KQ_rowsum = 0.0f;
    float KQ_max    = -FLT_MAX / 2.0f;

    if constexpr (pipe) {
        if (kb0_start < kb0_stop_eff) {
            qwen4_pf_load_q_tile<DKQ, ncols1, ncols2>(tile_Q, Q_f2, scale, jt, ne01, stride_Q1, stride_Q2);

            const int j0 = (threadIdx.y / np) * cols_per_warp;
            const int r0 = (threadIdx.y % np) * T_A_KQ::I;

            // qwen4.qsa_pfattn_pipe (Q8_0 K/V): two register sets of gathered quarters (K half 0, K half 1, V rows 0-31,
            // V rows 32-63), each load issued two phases before its LDS store, so a gather overlaps two WMMA phases instead of one:
            //   K0(b) store -> V0(b) load | K1(b) store -> V1(b) load | V0(b) store -> K0(b+1) load | V1(b) store -> K1(b+1) load.
            // The rows, LDS tiles, stores, WMMA, mask, softmax and combine are those of the loop below (bit-identical results).
            // The vmcnt counter retires loads in order, so nothing else may wait on it inside the loop: the 8 row indices and the
            // 4 mask words of a block come in one per-lane load (lanes 0-7 rows, lanes 8-11 mask words of the warp pair) issued
            // between the gathers and read back with v_readlane, and the loads of the block after the last one re-read the last
            // block (clamped index) so that every iteration has the same loads in flight.
            static_assert(x_q8, "qwen4.qsa_pfattn_pipe is written for Q8_0 K/V");
            constexpr int nkeep = 2;

            const int  lr      = threadIdx.x & 7;
            const int  idx_row = (lr < 4 ? 0 : nrows - 4) + int(threadIdx.y) * 4 + lr;
            const bool mw_lane = threadIdx.x >= 8 && threadIdx.x < 12;
            const int  mw_off  = int(threadIdx.y / np) * 4 + (int(threadIdx.x) & 3);
            const int  kb_last = kb0_stop_eff - 1;
            const auto load_rows = [&](const int kb) -> int32_t {
                const int32_t * src = mw_lane ? (const int32_t *) (mask_eo + int64_t(kb) * 16 + mw_off) : indices + kb * nbatch_fa + idx_row;
                return *src;
            };

            int32_t rows[8];
            uint4   mw_next;
            int32_t vrows = load_rows(kb0_start);
            qwen4_pf_rows_readlane(rows, mw_next, vrows);

            qwen4_pf_q8 S0, S1;
            qwen4_pf_q8_load_ks_u(S0, K_base, stride_K_b, rows, 0);
            vrows = load_rows(min(kb0_start + 1, kb_last));
            qwen4_pf_q8_load_ks_u(S1, K_base, stride_K_b, rows, 1);

            qwen4_pf_sync_lds(); // the Q tile is visible; an LDS-only fence keeps the gathers in flight

            qwen4_pf_frags<T_B_KQ, 2 * nkeep> Q_R;
#pragma unroll
            for (int s = 0; s < 2; ++s) {
#pragma unroll
                for (int i = 0; i < nkeep; ++i) {
                    load_ldmatrix(Q_R.at(s * nkeep + i), tile_Q + j0 * stride_tile_Q + s * (DKQ / 4) + i * T_A_KQ::J, stride_tile_Q);
                }
            }

            int kb0 = kb0_start;
            do {
                const int  k_VKQ_0      = kb0 * nbatch_fa;
                const bool is_last_uniq = (kb0 + 1 >= kb0_uniq_stop);
                const int  kb_n2        = min(kb0 + 2, kb_last);
                T_C_KQ KQ_C[nbatch_fa / (np * T_C_KQ::J)];

                const uint4 mw          = mw_next;
                const bool  warp_active = (mw.x | mw.y | mw.z | mw.w) != 0u;

#pragma unroll
                for (int s = 0; s < 2; ++s) {
                    T_B_KQ Q_B0;
                    if (warp_active) {
                        load_ldmatrix(Q_B0, tile_Q + j0 * stride_tile_Q + s * (DKQ / 4) + nkeep * T_A_KQ::J, stride_tile_Q);
                    }

                    if (s == 0) {
                        qwen4_pf_q8_store_ks(tile_KV, S0);
                    } else {
                        qwen4_pf_q8_store_ks(tile_KV, S1);
                    }
                    qwen4_pf_sync_lds();

                    if (s == 0) {
                        qwen4_pf_q8_load_v_u(S0, V_base, stride_V_b, rows + 0);
                    } else {
                        qwen4_pf_q8_load_v_u(S1, V_base, stride_V_b, rows + 4);
                    }
                    __builtin_amdgcn_sched_barrier(0);

                    if (warp_active) {
#pragma unroll
                        for (int k_KQ_0 = 0; k_KQ_0 < DKQ / 4; k_KQ_0 += T_A_KQ::J) {
                            const int ks = k_KQ_0 / T_A_KQ::J;
                            T_B_KQ Q_B;
                            if (ks < nkeep) {
                                Q_B = Q_R.at(s * nkeep + ks);
                            } else if (ks == nkeep) {
                                Q_B = Q_B0;
                            } else {
                                load_ldmatrix(Q_B, tile_Q + j0 * stride_tile_Q + s * (DKQ / 4) + k_KQ_0, stride_tile_Q);
                            }
#pragma unroll
                            for (int h = 0; h < 2; ++h) {
                                T_A_KQ K_A;
                                load_ldmatrix(K_A, tile_KV + (h * nrows + r0) * QWEN4_PF_STRIDE_KS + k_KQ_0, QWEN4_PF_STRIDE_KS);
                                mma(KQ_C[h], K_A, Q_B);
                            }
                        }
                    }

                    qwen4_pf_sync_lds();
                }

                // V0 to LDS, then the rows of the next block (its index load is older than the V1 gather) and its K half 0.
                {
                    const int valid_v0 = is_last_uniq ? (n_uniq - (k_VKQ_0 + int(threadIdx.y) * 4)) : 4;
                    qwen4_pf_q8_store_vt(tile_KV, S0, valid_v0);
                    qwen4_pf_rows_readlane(rows, mw_next, vrows);
                    qwen4_pf_q8_load_ks_u(S0, K_base, stride_K_b, rows, 0);
                    vrows = load_rows(kb_n2);
                }

                T_B_VKQ B[2];
                if (warp_active) {
                    {
                        const bool     q1_sel = ((threadIdx.x & 15) >= 8);
                        const bool     odd    = (threadIdx.x >= 16);
                        const uint32_t m_q    = q1_sel ? (odd ? mw.w : mw.z) : (odd ? mw.y : mw.x);
                        const int      b_base = (threadIdx.y & 1) * 8;
#pragma unroll
                        for (int h = 0; h < 2; ++h) {
#pragma unroll
                            for (int l = 0; l < 8; ++l) {
                                KQ_C[h].x[l] += ((m_q >> (h * 16 + b_base + l)) & 1u) ? 0.0f : -INFINITY;
                            }
                        }
                    }

                    float KQ_max_new = KQ_max;
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
#pragma unroll
                        for (int l = 0; l < 8; ++l) {
                            KQ_max_new = fmaxf(KQ_max_new, KQ_C[h].x[l] + FATTN_KQ_MAX_OFFSET);
                        }
                    }
                    KQ_max_new = fmaxf(KQ_max_new, qwen4_pf_swap16(KQ_max_new));

                    float KQ_rowsum_add = 0.0f;
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
#pragma unroll
                        for (int l = 0; l < 8; ++l) {
                            KQ_C[h].x[l] = qwen4_pf_expf_nonpos(KQ_C[h].x[l] - KQ_max_new);
                            KQ_rowsum_add += KQ_C[h].x[l];
                        }
                    }

                    {
                        const float KQ_max_diff = KQ_max - KQ_max_new;
                        float       KQ_max_scale = qwen4_pf_expf_nonpos(KQ_max_diff);
                        KQ_max = KQ_max_new;
                        *((uint32_t *) &KQ_max_scale) *= KQ_max_diff >= SOFTMAX_FTZ_THRESHOLD;
                        KQ_rowsum = KQ_max_scale * KQ_rowsum + KQ_rowsum_add;

                        const half2 KQ_max_scale_h2 = make_half2(KQ_max_scale, KQ_max_scale);
#pragma unroll
                        for (int i = 0; i < (DV / 2) / T_C_VKQ::J; ++i) {
#pragma unroll
                            for (int l = 0; l < T_C_VKQ::ne; ++l) {
                                VKQ_C[i].x[l] *= KQ_max_scale_h2;
                            }
                        }
                    }

                    B[0] = qwen4_pf_get_half2<T_B_VKQ>(KQ_C[0]);
                    B[1] = qwen4_pf_get_half2<T_B_VKQ>(KQ_C[1]);
                }

                qwen4_pf_sync_lds();

                if (warp_active) {
#pragma unroll
                    for (int i_VKQ_0 = 0; i_VKQ_0 < DV; i_VKQ_0 += T_A_VKQ::I) {
                        const half2 * src = tile_KV + qwen4_pf_pair_pos(i_VKQ_0 / 2 + threadIdx.x % 16) * QWEN4_PF_STRIDE_VT + r0 / 2;
                        T_A_VKQ A;
                        ggml_cuda_memcpy_1<16>(A.x +  0, src);
                        ggml_cuda_memcpy_1<16>(A.x +  4, src + 4);
                        ggml_cuda_memcpy_1<16>(A.x +  8, src + nrows / 2);
                        ggml_cuda_memcpy_1<16>(A.x + 12, src + nrows / 2 + 4);
                        mma(VKQ_C[i_VKQ_0 / T_A_VKQ::I], A, B[0]);
                    }
                }
                qwen4_pf_sync_lds();

                {
                    const int valid_v1 = is_last_uniq ? (n_uniq - (k_VKQ_0 + nrows + int(threadIdx.y) * 4)) : 4;
                    qwen4_pf_q8_store_vt(tile_KV, S1, valid_v1);
                    qwen4_pf_sync_lds();

                    qwen4_pf_q8_load_ks_u(S1, K_base, stride_K_b, rows, 1);
                    if (warp_active) {
#pragma unroll
                        for (int i_VKQ_0 = 0; i_VKQ_0 < DV; i_VKQ_0 += T_A_VKQ::I) {
                            const half2 * src = tile_KV + qwen4_pf_pair_pos(i_VKQ_0 / 2 + threadIdx.x % 16) * QWEN4_PF_STRIDE_VT + r0 / 2;
                            T_A_VKQ A;
                            ggml_cuda_memcpy_1<16>(A.x +  0, src);
                            ggml_cuda_memcpy_1<16>(A.x +  4, src + 4);
                            ggml_cuda_memcpy_1<16>(A.x +  8, src + nrows / 2);
                            ggml_cuda_memcpy_1<16>(A.x + 12, src + nrows / 2 + 4);
                            mma(VKQ_C[i_VKQ_0 / T_A_VKQ::I], A, B[1]);
                        }
                    }
                    qwen4_pf_sync_lds();
                }
            } while (++kb0 < kb0_stop_eff);
        }
    } else if (kb0_start < kb0_stop_eff) {
        qwen4_pf_load_q_tile<DKQ, ncols1, ncols2>(tile_Q, Q_f2, scale, jt, ne01, stride_Q1, stride_Q2);

        const int j0 = (threadIdx.y / np) * cols_per_warp;
        const int r0 = (threadIdx.y % np) * T_A_KQ::I;

        // Preload indices + stage 0 of K for kb0 = kb0_start before the first barrier.
        [[maybe_unused]] __align__(16) half2 R[x_q8 ? 1 : 4][4];
        [[maybe_unused]] qwen4_pf_q8 Rq;
        int32_t idx[2][4];

        qwen4_pf_load_index(idx[0], kb0_start * nbatch_fa,         indices);
        qwen4_pf_load_index(idx[1], kb0_start * nbatch_fa + nrows, indices);
        if constexpr (x_q8) {
            qwen4_pf_q8_load_ks(Rq, K_base, stride_K_b, idx, 0);
        } else {
            qwen4_pf_f16_load_ks(R, K_base, stride_K_b, idx, 0);
        }

        __syncthreads();

        // Keep first 2 k-steps of Q in registers for both F16 and Q8_0 (unlocked by quad-lane Rq 12->9 VGPRs).
        constexpr int nkeep = 2;
        [[maybe_unused]] qwen4_pf_frags<T_B_KQ, 2 * nkeep> Q_R;
        if constexpr (nkeep > 0) {
#pragma unroll
            for (int s = 0; s < 2; ++s) {
#pragma unroll
                for (int i = 0; i < nkeep; ++i) {
                    load_ldmatrix(Q_R.at(s * nkeep + i), tile_Q + j0 * stride_tile_Q + s * (DKQ / 4) + i * T_A_KQ::J, stride_tile_Q);
                }
            }
        }

        int kb0 = kb0_start;
        do {
            const int  k_VKQ_0      = kb0 * nbatch_fa;
            const bool has_next     = kb0 + 1 < kb0_stop_eff;
            const bool is_last_uniq = (kb0 + 1 >= kb0_uniq_stop);
            T_C_KQ KQ_C[nbatch_fa / (np * T_C_KQ::J)];

            // Scalar 16-byte load of 4 uint32_t bitmasks for this warp's 2 queries (0 LDS, 4 SGPRs).
            const uint4 mw          = ((const uint4 *) (mask_eo + int64_t(kb0) * 16))[threadIdx.y / np];
            const bool  warp_active = (mw.x | mw.y | mw.z | mw.w) != 0u;

            // 2-stage KQ WMMA (elements 0..127 then 128..255 of all 64 rows).
#pragma unroll
            for (int s = 0; s < 2; ++s) {
                T_B_KQ Q_B0;
                if (warp_active) {
                    load_ldmatrix(Q_B0, tile_Q + j0 * stride_tile_Q + s * (DKQ / 4) + nkeep * T_A_KQ::J, stride_tile_Q);
                }

                if constexpr (x_q8) {
                    qwen4_pf_q8_store_ks(tile_KV, Rq);
                } else {
                    qwen4_pf_f16_store_ks(tile_KV, R);
                }
                qwen4_pf_sync_lds();

                if (s == 0) {
                    if constexpr (x_q8) {
                        qwen4_pf_q8_load_ks(Rq, K_base, stride_K_b, idx, 1);
                    } else {
                        qwen4_pf_f16_load_ks(R, K_base, stride_K_b, idx, 1);
                    }
                    __builtin_amdgcn_sched_barrier(0);
                } else {
                    if constexpr (x_q8) {
                        qwen4_pf_q8_load_v(Rq, V_base, stride_V_b, idx[0]);
                    } else {
                        qwen4_pf_f16_load_v(R, V_base, stride_V_b, idx[0]);
                    }
                    if (has_next) {
                        qwen4_pf_load_index(idx[0], k_VKQ_0 + nbatch_fa, indices);
                    }
                }

                if (warp_active) {
#pragma unroll
                    for (int k_KQ_0 = 0; k_KQ_0 < DKQ / 4; k_KQ_0 += T_A_KQ::J) {
                        const int ks = k_KQ_0 / T_A_KQ::J;
                        T_B_KQ Q_B;
                        if constexpr (nkeep > 0) {
                            if (ks < nkeep) {
                                Q_B = Q_R.at(s * nkeep + ks);
                            } else if (ks == nkeep) {
                                Q_B = Q_B0;
                            } else {
                                load_ldmatrix(Q_B, tile_Q + j0 * stride_tile_Q + s * (DKQ / 4) + k_KQ_0, stride_tile_Q);
                            }
                        } else {
                            if (ks == 0) {
                                Q_B = Q_B0;
                            } else {
                                load_ldmatrix(Q_B, tile_Q + j0 * stride_tile_Q + s * (DKQ / 4) + k_KQ_0, stride_tile_Q);
                            }
                        }
#pragma unroll
                        for (int h = 0; h < 2; ++h) {
                            T_A_KQ K_A;
                            load_ldmatrix(K_A, tile_KV + (h * nrows + r0) * QWEN4_PF_STRIDE_KS + k_KQ_0, QWEN4_PF_STRIDE_KS);
                            mma(KQ_C[h], K_A, Q_B);
                        }
                    }
                }

                qwen4_pf_sync_lds();
            }

            // Overlapped V0 LDS store + V1 DRAM prefetch BEFORE softmax (hides V1 latency behind softmax!).
            {
                const int valid_v0 = is_last_uniq ? (n_uniq - (k_VKQ_0 + int(threadIdx.y) * 4)) : 4;
                if constexpr (x_q8) {
                    qwen4_pf_q8_store_vt(tile_KV, Rq, valid_v0);
                    qwen4_pf_q8_load_v(Rq, V_base, stride_V_b, idx[1]);
                } else {
                    qwen4_pf_f16_store_vt(tile_KV, R, valid_v0);
                    qwen4_pf_f16_load_v(R, V_base, stride_V_b, idx[1]);
                }
                if (has_next) {
                    qwen4_pf_load_index(idx[1], k_VKQ_0 + nbatch_fa + nrows, indices);
                }
            }

            T_B_VKQ B[2];
            if (warp_active) {
                // Apply bitmask: exact IEEE-754 equivalence to adding half(0.0f) or half(-INFINITY).
                {
                    const bool     q1_sel = ((threadIdx.x & 15) >= 8);
                    const bool     odd    = (threadIdx.x >= 16);
                    const uint32_t m_q    = q1_sel ? (odd ? mw.w : mw.z) : (odd ? mw.y : mw.x);
                    const int      b_base = (threadIdx.y & 1) * 8;
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
#pragma unroll
                        for (int l = 0; l < 8; ++l) {
                            KQ_C[h].x[l] += ((m_q >> (h * 16 + b_base + l)) & 1u) ? 0.0f : -INFINITY;
                        }
                    }
                }

                // Online softmax matching qwen35-pfattn.cuh bit-for-bit.
                float KQ_max_new = KQ_max;
#pragma unroll
                for (int h = 0; h < 2; ++h) {
#pragma unroll
                    for (int l = 0; l < 8; ++l) {
                        KQ_max_new = fmaxf(KQ_max_new, KQ_C[h].x[l] + FATTN_KQ_MAX_OFFSET);
                    }
                }
                KQ_max_new = fmaxf(KQ_max_new, qwen4_pf_swap16(KQ_max_new));

                float KQ_rowsum_add = 0.0f;
#pragma unroll
                for (int h = 0; h < 2; ++h) {
#pragma unroll
                    for (int l = 0; l < 8; ++l) {
                        KQ_C[h].x[l] = qwen4_pf_expf_nonpos(KQ_C[h].x[l] - KQ_max_new);
                        KQ_rowsum_add += KQ_C[h].x[l];
                    }
                }

                {
                    const float KQ_max_diff = KQ_max - KQ_max_new;
                    float       KQ_max_scale = qwen4_pf_expf_nonpos(KQ_max_diff);
                    KQ_max = KQ_max_new;
                    *((uint32_t *) &KQ_max_scale) *= KQ_max_diff >= SOFTMAX_FTZ_THRESHOLD;
                    KQ_rowsum = KQ_max_scale * KQ_rowsum + KQ_rowsum_add;

                    const half2 KQ_max_scale_h2 = make_half2(KQ_max_scale, KQ_max_scale);
#pragma unroll
                    for (int i = 0; i < (DV / 2) / T_C_VKQ::J; ++i) {
#pragma unroll
                        for (int l = 0; l < T_C_VKQ::ne; ++l) {
                            VKQ_C[i].x[l] *= KQ_max_scale_h2;
                        }
                    }
                }

                B[0] = qwen4_pf_get_half2<T_B_VKQ>(KQ_C[0]);
                B[1] = qwen4_pf_get_half2<T_B_VKQ>(KQ_C[1]);
            }

            qwen4_pf_sync_lds();

            // VKQ WMMA h = 0 (V0 already in tile_KV).
            if (warp_active) {
#pragma unroll
                for (int i_VKQ_0 = 0; i_VKQ_0 < DV; i_VKQ_0 += T_A_VKQ::I) {
                    const half2 * src = tile_KV + qwen4_pf_pair_pos(i_VKQ_0 / 2 + threadIdx.x % 16) * QWEN4_PF_STRIDE_VT + r0 / 2;
                    T_A_VKQ A;
                    ggml_cuda_memcpy_1<16>(A.x +  0, src);
                    ggml_cuda_memcpy_1<16>(A.x +  4, src + 4);
                    ggml_cuda_memcpy_1<16>(A.x +  8, src + nrows / 2);
                    ggml_cuda_memcpy_1<16>(A.x + 12, src + nrows / 2 + 4);
                    mma(VKQ_C[i_VKQ_0 / T_A_VKQ::I], A, B[0]);
                }
            }
            qwen4_pf_sync_lds();

            // VKQ WMMA h = 1 (store V1, prefetch next K0, compute V1 WMMA).
            {
                const int valid_v1 = is_last_uniq ? (n_uniq - (k_VKQ_0 + nrows + int(threadIdx.y) * 4)) : 4;
                if constexpr (x_q8) {
                    qwen4_pf_q8_store_vt(tile_KV, Rq, valid_v1);
                } else {
                    qwen4_pf_f16_store_vt(tile_KV, R, valid_v1);
                }
                qwen4_pf_sync_lds();

                if (has_next) {
                    if constexpr (x_q8) {
                        qwen4_pf_q8_load_ks(Rq, K_base, stride_K_b, idx, 0);
                    } else {
                        qwen4_pf_f16_load_ks(R, K_base, stride_K_b, idx, 0);
                    }
                }
                if (warp_active) {
#pragma unroll
                    for (int i_VKQ_0 = 0; i_VKQ_0 < DV; i_VKQ_0 += T_A_VKQ::I) {
                        const half2 * src = tile_KV + qwen4_pf_pair_pos(i_VKQ_0 / 2 + threadIdx.x % 16) * QWEN4_PF_STRIDE_VT + r0 / 2;
                        T_A_VKQ A;
                        ggml_cuda_memcpy_1<16>(A.x +  0, src);
                        ggml_cuda_memcpy_1<16>(A.x +  4, src + 4);
                        ggml_cuda_memcpy_1<16>(A.x +  8, src + nrows / 2);
                        ggml_cuda_memcpy_1<16>(A.x + 12, src + nrows / 2 + 4);
                        mma(VKQ_C[i_VKQ_0 / T_A_VKQ::I], A, B[1]);
                    }
                }
                qwen4_pf_sync_lds();
            }
        } while (++kb0 < kb0_stop_eff);
    }

    // Sum partial KQ rowsums split across lanes i and i ^ 16 (even vs odd keys).
    KQ_rowsum += __shfl_xor(KQ_rowsum, 16, warp_size);

    // Combine parallel warps (np = 2) through tile_Q using opaque thread IDs (0 scratch).
    const uint32_t ex = qwen4_pf_opaque(threadIdx.x) & (warp_size - 1);
    const uint32_t ey = qwen4_pf_opaque(threadIdx.y) & (nwarps - 1);
    constexpr int tile_stride = nbatch_combine + 4;

    {
        const int    jc_cwm = ey * cols_per_warp + (ex % 16);
        const float2 KQ_cmr = make_float2(KQ_max, KQ_rowsum);
        if (ex < 16) {
            ((float2 *) tile_Q)[jc_cwm * (tile_stride / 2) + nbatch_combine / 2] = KQ_cmr;
        }
        __syncthreads();
    }

    {
        const int    jc_meta    = ey * cols_per_warp + ex;
        float2 * const meta_ptr = ((float2 *) tile_Q) + jc_meta * (tile_stride / 2) + nbatch_combine / 2;
        float KQ_cmn = 0.0f;
        float KQ_cms = 0.0f;
        float KQ_crs = 0.0f;

        if ((ey & 1) == 0) {
            const float2 meta = meta_ptr[0];
            KQ_cmn = fmaxf(meta.x, __shfl_xor(meta.x, 16, warp_size));
            KQ_cms = expf(meta.x - KQ_cmn);
            KQ_crs = KQ_cms * meta.y;
            KQ_crs += __shfl_xor(KQ_crs, 16, warp_size);
        }
        __syncthreads();
        if ((ey & 1) == 0) {
            meta_ptr[0] = make_float2(KQ_cms, KQ_crs);
            if constexpr (use_stream_k) {
                if (ex < cols_per_warp) {
                    if (needs_fixup) {
                        dst_meta[int64_t(blockIdx.x) * ncols + (ey / np) * cols_per_warp + ex] = make_float2(KQ_cmn, KQ_crs);
                    }
                    if (is_fixup) {
                        dst_meta[int64_t(gridDim.x + blockIdx.x) * ncols + (ey / np) * cols_per_warp + ex] = make_float2(KQ_cmn, KQ_crs);
                    }
                }
            }
        }
    }

    float2 * dstk_fixup_data = nullptr;
    if constexpr (use_stream_k) {
        dstk_fixup_data = dst_meta + int64_t(gridDim.x) * (2 * ncols) + int64_t(blockIdx.x) * (ncols * (DV / 2));
    }

#pragma unroll
    for (int k00 = 0; k00 < DV / 2; k00 += nbatch_combine) {
        const int j0_c = ey * cols_per_warp;
#pragma unroll
        for (int k1 = 0; k1 < nbatch_combine; k1 += T_C_VKQ::J) {
#pragma unroll
            for (int l = 0; l < T_C_VKQ::ne; ++l) {
                const int j = j0_c + (ex % 16);
                const int k = k1 + (ex / 16) + 2 * l;
                tile_Q[j * tile_stride + k] = VKQ_C[(k00 + k1) / T_C_VKQ::J].x[l];
            }
        }
        __syncthreads();

        if ((ey & 1) == 0) {
#pragma unroll
            for (int jc0_dst = 0; jc0_dst < ncols; jc0_dst += nwarps / np) {
                const int jc_dst    = jc0_dst + ey / np;
                const int jc_tile_K = (jc_dst / cols_per_warp) * (np * cols_per_warp) + (jc_dst % cols_per_warp);
                const int j_dst     = jc_dst / ncols2;
                const int c_dst     = jc_dst % ncols2;
                if (!(use_stream_k && is_fixup) && jt * ncols1 + j_dst >= ne01) {
                    continue;
                }
                const float * meta_j = (const float *) tile_Q + jc_tile_K * tile_stride + nbatch_combine;
#pragma unroll
                for (int k0 = 0; k0 < nbatch_combine; k0 += warp_size) {
                    const int k = k0 + ex;
                    float2 dstk_val = make_float2(0.0f, 0.0f);
#pragma unroll
                    for (int ip = 0; ip < np; ++ip) {
                        const float  KQ_crs       = meta_j[ip * cols_per_warp * tile_stride + 0];
                        const float2 dstk_val_add = __half22float2(tile_Q[(jc_tile_K + ip * cols_per_warp) * tile_stride + k]);
                        dstk_val.x += dstk_val_add.x * KQ_crs;
                        dstk_val.y += dstk_val_add.y * KQ_crs;
                    }
                    if (!(use_stream_k && (needs_fixup || is_fixup))) {
                        const float KQ_rowsum_j = meta_j[1];
                        dstk_val.x /= KQ_rowsum_j;
                        dstk_val.y /= KQ_rowsum_j;
                    }
                    if (use_stream_k && is_fixup) {
                        dstk_fixup_data[jc_dst * (DV / 2) + k00 + k] = dstk_val;
                    } else {
                        dstk[((jt * ncols1 + j_dst) * ne02 + c_dst) * (DV / 2) + k00 + k] = dstk_val;
                    }
                }
            }
        }
        __syncthreads();
    }
#else
    GGML_UNUSED_VARS(Q_ptr, K_ptr, V_ptr, tile_rows, tile_mask_eo, tile_counts, dst_ptr, dst_meta, tile_Q, scale,
        ne01, ne02, nb01, nb02, nb03, stride_K_b, nb12, nb13, stride_V_b, nb22, nb23, stride_rows, stride_k_tiles,
        n_tiles_stream, jt, z_KV, sequence, kb0_start, kb0_stop_sched, needs_fixup, is_fixup);
    NO_DEVICE_CODE;
#endif
}

} // namespace

// Exported global kernel name matched by tests/test-hip-kernel-scratch.cpp:
//   qwen4_qsa_pfattn_f16ILi256ELi256ELi8ELi8E (matches all 6 {F16, Q8_0, Q8_0 + qwen4.qsa_pfattn_pipe} x {whole-tile, Stream-K} instantiations)
template<int DKQ, int DV, int ncols1, int ncols2, bool x_q8, bool use_stream_k, bool pipe>
__launch_bounds__(256, 1)
__global__ void qwen4_qsa_pfattn_f16(
        const char     * __restrict__ Q_ptr,
        const char     * __restrict__ K_ptr,
        const char     * __restrict__ V_ptr,
        const int32_t  * __restrict__ tile_rows,
        const uint32_t * __restrict__ tile_mask_eo,
        const int32_t  * __restrict__ tile_counts,
        float          * __restrict__ dst_ptr,
        float2         * __restrict__ dst_meta,
        const float scale,
        const int32_t ne01,
        const int32_t ne02,
        const int32_t ne12,
        const int32_t ne03,
        const int32_t nb01, const int32_t nb02, const int64_t nb03,
        const uint32_t stride_K_b, const int64_t nb12, const int64_t nb13,
        const uint32_t stride_V_b, const int64_t nb22, const int64_t nb23,
        const int32_t stride_rows,
        const int32_t stride_k_tiles) {
#if defined(FLASH_ATTN_AVAILABLE) && defined(AMD_WMMA_256B_AVAILABLE)
    extern __shared__ half2 tile_Q[];
    if constexpr (!use_stream_k) {
        // Flipped grid (n_head_kv, n_tiles_stream, n_stream) runs both KV heads for the same jt concurrently:
        // K/V cache layout [D, n_head_kv, n_kv] places head 0 and head 1 adjacent in DDR5/L2 (-43 ms/4k @ 200k).
        const int z_KV           = blockIdx.x;
        const int jt             = blockIdx.y;
        const int sequence       = blockIdx.z;
        const int n_tiles_stream = gridDim.y;
        qwen4_qsa_pfattn_process_tile<DKQ, DV, ncols1, ncols2, x_q8, false, pipe>(
            Q_ptr, K_ptr, V_ptr, tile_rows, tile_mask_eo, tile_counts, dst_ptr, nullptr, tile_Q, scale,
            ne01, ne02, nb01, nb02, nb03, stride_K_b, nb12, nb13, stride_V_b, nb22, nb23,
            stride_rows, stride_k_tiles, n_tiles_stream, jt, z_KV, sequence, 0, stride_k_tiles, false, false);
    } else {
        // Stream-K schedule matching upstream flash_attn_ext_f16<256,256,8,8,...,true> 0-ULP
        // (iter_z_gqa == 1 since gqa_ratio == 8 == ncols2, iter_k == stride_k_tiles == (n_kv_max+63)/64).
        const int iter_k = stride_k_tiles;
        const int iter_j = (ne01 + ncols1 - 1) / ncols1;
        const int64_t total_work = int64_t(iter_k) * iter_j * ne12 * ne03;

        int       kbc      = int((int64_t(blockIdx.x + 0) * total_work) / gridDim.x);
        const int kbc_stop = int((int64_t(blockIdx.x + 1) * total_work) / gridDim.x);

        int kb0_start = kbc % iter_k;
        int kb0_stop  = min(iter_k, kb0_start + kbc_stop - kbc);

        while (kbc < kbc_stop) {
            const bool is_fixup    = (kb0_stop < iter_k);
            const bool needs_fixup = (!is_fixup && kb0_start > 0);

            const int sequence =  kbc / (iter_k * iter_j * ne12);
            const int rem_seq  =  kbc - (iter_k * iter_j * ne12) * sequence;
            const int z_KV     =  rem_seq / (iter_k * iter_j);
            const int rem_z    =  rem_seq - (iter_k * iter_j) * z_KV;
            const int jt       =  rem_z / iter_k;

            qwen4_qsa_pfattn_process_tile<DKQ, DV, ncols1, ncols2, x_q8, true, pipe>(
                Q_ptr, K_ptr, V_ptr, tile_rows, tile_mask_eo, tile_counts, dst_ptr, dst_meta, tile_Q, scale,
                ne01, ne02, nb01, nb02, nb03, stride_K_b, nb12, nb13, stride_V_b, nb22, nb23,
                stride_rows, stride_k_tiles, iter_j, jt, z_KV, sequence, kb0_start, kb0_stop, needs_fixup, is_fixup);

            if (is_fixup) {
                break;
            }
            kbc += iter_k;
            kbc -= kbc % iter_k;
            kb0_start = 0;
            kb0_stop  = min(iter_k, kbc_stop - kbc);
        }
    }
#else
    GGML_UNUSED_VARS(Q_ptr, K_ptr, V_ptr, tile_rows, tile_mask_eo, tile_counts, dst_ptr, dst_meta, scale,
        ne01, ne02, ne12, ne03, nb01, nb02, nb03, stride_K_b, nb12, nb13, stride_V_b, nb22, nb23,
        stride_rows, stride_k_tiles);
    NO_DEVICE_CODE;
#endif
}

namespace {

// workspace of qwen4_qsa_pfattn_launch (one block of these parts in this order, each 256-byte aligned) and its schedule
struct qsa_pf_ws {
    int    n_tiles_stream;
    int    n_tiles;
    int    stride_rows;
    int    stride_k_tiles;
    bool   need_sort_tmp;
    int    sort_stride;
    int    ntiles_dst;
    bool   use_stream_k;
    int    nblocks_sk;
    bool   need_fixup;
    size_t sz_rows;
    size_t sz_mask;
    size_t sz_counts;
    size_t sz_sort;
    size_t sz_meta;

    size_t size() const {
        return sz_rows + sz_mask + sz_counts + sz_sort + sz_meta;
    }
};

qsa_pf_ws qsa_pf_ws_layout(const int device, const int n_seq_tokens, const int n_stream, const int n_kv, const int n_head_kv, const int32_t n_sel) {
    qsa_pf_ws w;
    w.n_tiles_stream = (n_seq_tokens + 7) / 8;
    w.n_tiles        = n_stream * w.n_tiles_stream;

    const int64_t max_raw_cand = int64_t(8) * n_sel;
    w.stride_rows    = int(GGML_PAD(std::min<int64_t>(n_kv, max_raw_cand), 64));
    w.stride_k_tiles = w.stride_rows / 64;
    w.need_sort_tmp  = max_raw_cand > QSA_LDS_CAP;
    w.sort_stride    = w.need_sort_tmp ? int(GGML_PAD(max_raw_cand, 64)) : 0;

    // Match Layer 1 (fattn-common.cuh) Stream-K trigger & block count exactly for 0-ULP parity.
    const int max_blocks               = ggml_cuda_fattn_mma_sparse_256_8x8_max_blocks(device);
    w.ntiles_dst                       = w.n_tiles_stream * n_head_kv * n_stream;
    const int tiles_nwaves             = (w.ntiles_dst + max_blocks - 1) / max_blocks;
    const int tiles_efficiency_percent = 100 * w.ntiles_dst / (max_blocks * tiles_nwaves);
    w.use_stream_k                     = tiles_efficiency_percent < 75;

    w.nblocks_sk = w.ntiles_dst;
    w.need_fixup = false;
    if (w.use_stream_k) {
        const int nblocks_raw     = std::min(max_blocks, w.stride_k_tiles * w.ntiles_dst);
        const int nblocks_rounded = (nblocks_raw / w.ntiles_dst) * w.ntiles_dst;
        const int eff_loss_pct    = nblocks_rounded > 0
            ? 100 * (nblocks_raw - nblocks_rounded) / nblocks_raw
            : 100;
        w.nblocks_sk = (eff_loss_pct <= 5) ? nblocks_rounded : nblocks_raw;
        w.need_fixup = (w.ntiles_dst % w.nblocks_sk != 0);
    }

    w.sz_rows   = GGML_PAD(size_t(w.n_tiles) * w.stride_rows * sizeof(int32_t),            256);
    w.sz_mask   = GGML_PAD(size_t(w.n_tiles) * w.stride_k_tiles * 16 * sizeof(uint32_t),   256);
    w.sz_counts = GGML_PAD(size_t(w.n_tiles) * sizeof(int32_t),                            256);
    w.sz_sort   = w.need_sort_tmp ? GGML_PAD(size_t(w.n_tiles) * 2 * w.sort_stride * sizeof(uint32_t), 256) : 0;
    w.sz_meta   = w.need_fixup    ? GGML_PAD(size_t(w.nblocks_sk) * 64 * (2 + 128) * sizeof(float2), 256) : 0;
    return w;
}

} // namespace

size_t qwen4_qsa_pfattn_ws_size(const int device, const ggml_tensor * dst) {
    if (!ggml_qwen4_is_qsa_pfattn(dst) || ggml_get_op_params_i32(dst, ggml_qwen4_qsa_pfattn_slot_ws) == 0) {
        return 0;
    }
    // the launch runs on gfx1103 only (qwen4_qsa_pfattn_supported): no workspace and no kernel query on other devices
    const auto & info = ggml_cuda_info().devices[device];
    if (info.warp_size != 32 || info.cc != GGML_CUDA_CC_OFFSET_AMD + 0x1103) {
        return 0;
    }
    const ggml_tensor * q = dst->src[0];
    const ggml_tensor * k = dst->src[1];
    const int32_t n_sel   = ggml_get_op_params_i32(dst, ggml_qwen4_qsa_pfattn_slot_n_sel);
    // T <= 4 is not launched here (hip.fasparse_dec and qwen4.qsa_dec_direct); the layout divides by the tile and block counts
    if (q == nullptr || k == nullptr || n_sel <= 0 || q->ne[1] <= 4 || q->ne[3] <= 0 || k->ne[1] <= 0 || k->ne[2] <= 0) {
        return 0;
    }
    return qsa_pf_ws_layout(device, int(q->ne[1]), int(q->ne[3]), int(k->ne[1]), int(k->ne[2]), n_sel).size();
}

bool qwen4_qsa_pfattn_supported(const int device, const ggml_tensor * dst) {
    if (!ggml_qwen4_is_qsa_pfattn(dst) || !ggml_qwen4_qsa_pfattn_enabled() || !ggml_kperf_on(GGML_KPERF_HIP_SPARSE_WMMA)) {
        return false;
    }
    if (ggml_cuda_info().devices[device].cc != GGML_CUDA_CC_OFFSET_AMD + 0x1103 ||
            ggml_cuda_info().devices[device].warp_size != 32) {
        return false;
    }
    const ggml_tensor * q         = dst->src[0];
    const ggml_tensor * k         = dst->src[1];
    const ggml_tensor * v         = dst->src[2];
    const ggml_tensor * pool_idxs = dst->src[3];
    const ggml_tensor * tail_idxs = dst->src[4];
    const ggml_tensor * top_k     = dst->src[5];
    const ggml_tensor * score     = dst->src[6];
    if (!q || !k || !v || !pool_idxs || !tail_idxs || !top_k) {
        return false;
    }
    // Keep T=1..4 on hip.fasparse_dec + q35moe.fagqa/fagqa4 decode fast paths.
    if (q->ne[1] <= 4) {
        return false;
    }
    if (q->type != GGML_TYPE_F32 || k->type != v->type || (k->type != GGML_TYPE_Q8_0 && k->type != GGML_TYPE_F16)) {
        return false;
    }
    if (q->ne[0] != 256 || k->ne[0] != 256 || v->ne[0] != 256 || q->ne[2] != 8 * k->ne[2] || v->ne[2] != k->ne[2]) {
        return false;
    }
    if (!qwen4_pf_offsets_fit(k) || !qwen4_pf_offsets_fit(v)) {
        return false;
    }
    const size_t kv_align = k->type == GGML_TYPE_F16 ? 16 : 4;
    if (q->nb[0] != sizeof(float) || q->nb[1] % 8 != 0 || q->nb[2] % 8 != 0 || q->nb[3] % 8 != 0) {
        return false;
    }
    if (k->nb[0] != ggml_type_size(k->type) || v->nb[0] != ggml_type_size(v->type)) {
        return false;
    }
    if (k->nb[1] % kv_align != 0 || k->nb[2] % kv_align != 0 || k->nb[3] % kv_align != 0 ||
            v->nb[1] % kv_align != 0 || v->nb[2] % kv_align != 0 || v->nb[3] % kv_align != 0) {
        return false;
    }
    if (score != nullptr && (score->type != GGML_TYPE_F32 || !ggml_is_contiguous(score))) {
        return false;
    }
    const int64_t n_sel = ggml_get_op_params_i32(dst, ggml_qwen4_qsa_pfattn_slot_n_sel);
    // Match Layer 1 (hip.sparse_wmma) shallow-depth threshold: below max(4096, 2*n_sel), Layer 1 is dense.
    if (k->ne[1] < std::max<int64_t>(4096, 2LL * n_sel)) {
        return false;
    }
    // Layer 1 runs other stock FA kernels when n_kv is not a multiple of 256 (no GQA kernel, no vector kernel), with another
    // summation order: the 0-ULP contract holds for multiples of 256 only. llama pads n_ctx and the attended n_kv to 256.
    if (k->ne[1] % FATTN_KQ_STRIDE != 0) {
        return false;
    }
    const int64_t max_raw_cand = 8 * n_sel;
    const int64_t stride_rows  = GGML_PAD(std::min<int64_t>(k->ne[1], max_raw_cand), 64);
    if (stride_rows <= 0 || stride_rows > QSA_QMASK_MAX_ROWS) {
        return false;
    }
    return true;
}

void qwen4_qsa_pfattn_launch(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * q         = dst->src[0];
    const ggml_tensor * k         = dst->src[1];
    const ggml_tensor * v         = dst->src[2];
    const ggml_tensor * pool_idxs = dst->src[3];
    const ggml_tensor * tail_idxs = dst->src[4];
    const ggml_tensor * top_k     = dst->src[5];
    const ggml_tensor * score     = dst->src[6];

    const int32_t n_sel = ggml_get_op_params_i32(dst, ggml_qwen4_qsa_pfattn_slot_n_sel);
    const float   scale = ggml_get_op_params_f32(dst, ggml_qwen4_qsa_pfattn_slot_scale);

    const int n_seq_tokens   = int(q->ne[1]);
    const int n_head         = int(q->ne[2]);
    const int n_stream       = int(q->ne[3]);
    const int n_kv           = int(k->ne[1]);
    const int n_head_kv      = int(k->ne[2]);
    const int kpool          = int(pool_idxs->ne[0]);
    const int n_pool         = int(pool_idxs->ne[1]);
    const int n_tail         = int(tail_idxs->ne[0]);
    const int n_top_pool     = int(top_k->ne[0]);

    const qsa_pf_ws ws_lay = qsa_pf_ws_layout(ctx.device, n_seq_tokens, n_stream, n_kv, n_head_kv, n_sel);

    const int  n_tiles_stream = ws_lay.n_tiles_stream;
    const int  stride_rows    = ws_lay.stride_rows;
    const int  stride_k_tiles = ws_lay.stride_k_tiles;
    const bool need_sort_tmp  = ws_lay.need_sort_tmp;
    const int  sort_stride    = ws_lay.sort_stride;
    const int  ntiles_dst     = ws_lay.ntiles_dst;
    const bool use_stream_k   = ws_lay.use_stream_k;
    const int  nblocks_sk     = ws_lay.nblocks_sk;
    const bool need_fixup     = ws_lay.need_fixup;

    // Single contiguous 256-byte-aligned workspace: behind the output (qwen4.qsa_ws_alloc), else one pool buffer (zero fragmentation, strict LIFO VMM-safe, HIP-graph capturable).
    ggml_cuda_pool_alloc<uint8_t> ws_pool(ctx.pool());
    uint8_t * ws = qwen4_qsa_ws_tail(dst, ggml_qwen4_qsa_pfattn_slot_ws, ws_lay.size());
    if (ws == nullptr) {
        ws = ws_pool.alloc(ws_lay.size());
    }
    size_t off = 0;
    int32_t  * tile_rows    = reinterpret_cast<int32_t  *>(ws + off); off += ws_lay.sz_rows;
    uint32_t * tile_mask_eo = reinterpret_cast<uint32_t *>(ws + off); off += ws_lay.sz_mask;
    int32_t  * tile_counts  = reinterpret_cast<int32_t  *>(ws + off); off += ws_lay.sz_counts;
    uint32_t * sort_tmp     = need_sort_tmp ? reinterpret_cast<uint32_t *>(ws + off) : nullptr; off += ws_lay.sz_sort;
    float2   * dst_meta     = need_fixup    ? reinterpret_cast<float2   *>(ws + off) : nullptr;

    cudaStream_t stream = ctx.stream();

    // Verify runtime pointer alignments match kernel load requirements.
    const size_t kv_align = k->type == GGML_TYPE_F16 ? 16 : 4;
    GGML_ASSERT((reinterpret_cast<uintptr_t>(q->data) % 8) == 0);
    GGML_ASSERT((reinterpret_cast<uintptr_t>(k->data) % kv_align) == 0);
    GGML_ASSERT((reinterpret_cast<uintptr_t>(v->data) % kv_align) == 0);

    // qwen4.qsa_pfattn_pipe: Kernel B with the Q8_0 K/V gathers issued two phases ahead (else the loop of qwen4.qsa_pfattn)
    const bool pipe = k->type == GGML_TYPE_Q8_0 && ggml_kperf_on(GGML_KPERF_QWEN4_QSA_PFATTN_PIPE);

    const bool do_trace = ggml_kperf_trace(GGML_KPERF_QWEN4_QSA_PFATTN);
    // the trace of qwen4.qsa_pfattn_pipe prints the HIT line only (no stats readback)
    if (do_trace || (pipe && ggml_kperf_trace(GGML_KPERF_QWEN4_QSA_PFATTN_PIPE))) {
        GGML_LOG_INFO("QWEN4_QSA_PFATTN_HIT %s T=%d kv=%d s=%d n_sel=%d K %s sk=%d nb=%d pipe=%d\n",
            dst->name, n_seq_tokens, n_kv, n_stream, n_sel, ggml_type_name(k->type), int(use_stream_k), nblocks_sk, int(pipe));
    }
    // Trace only: which tile-build path ran (no stats buffer and no host sync when the trace is off or the stream is captured).
    bool stats_readback = false;
    if (do_trace) {
#ifdef USE_CUDA_GRAPH
        cudaStreamCaptureStatus capture_status = cudaStreamCaptureStatusNone;
        CUDA_CHECK(cudaStreamIsCapturing(stream, &capture_status));
        stats_readback = capture_status == cudaStreamCaptureStatusNone;
#else
        stats_readback = true;
#endif // USE_CUDA_GRAPH
    }
    ggml_cuda_pool_alloc<uint32_t> trace_stats_buf(ctx.pool());   // freed before ws (LIFO)
    uint32_t * trace_stats = nullptr;
    if (stats_readback) {
        trace_stats = trace_stats_buf.alloc(4);
        CUDA_CHECK(cudaMemsetAsync(trace_stats, 0, 4 * sizeof(uint32_t), stream));
    }

    // Kernel A: build per-tile sorted unique row indices & packed bitmasks.
    {
        const dim3 grid(n_tiles_stream, n_stream, 1);
        const dim3 block(256, 1, 1);
        ggml_cuda_kernel_launch(qwen4_qsa_build_tile_sparse,
            ggml_cuda_kernel_launch_params(grid, block, 0, stream),
            (const int32_t *) pool_idxs->data,
            (const int32_t *) tail_idxs->data,
            (const int32_t *) top_k->data,
            score != nullptr ? (const float *) score->data : nullptr,
            tile_rows, tile_mask_eo, tile_counts, sort_tmp,
            n_seq_tokens, n_kv, kpool, n_pool, n_tail, n_top_pool,
            stride_rows, stride_k_tiles, sort_stride, trace_stats);
        CUDA_CHECK(cudaGetLastError());
    }
    if (stats_readback) {
        uint32_t st[4] = { 0, 0, 0, 0 };
        CUDA_CHECK(cudaMemcpyAsync(st, trace_stats, sizeof(st), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        GGML_LOG_INFO("QWEN4_QSA_PFATTN_STATS %s n_pool=%d tiles=%u fast_a=%u fallback=%u fallback_sort_tmp=%u\n",
            dst->name, n_pool, st[0], st[1], st[2], st[3]);
    }

    // Kernel B: direct sparse prefill attention (Q8_0 or F16 K/V, whole-tile or Stream-K).
    {
        const dim3 grid  = use_stream_k ? dim3(nblocks_sk, 1, 1) : dim3(n_head_kv, n_tiles_stream, n_stream);
        const dim3 block(32, 8, 1);
        const auto launch_b = [&](auto tag_q8, auto tag_sk, auto tag_pipe) {
            constexpr bool q8 = decltype(tag_q8)::value;
            constexpr bool sk = decltype(tag_sk)::value;
            constexpr bool pp = decltype(tag_pipe)::value;
            ggml_cuda_kernel_launch(qwen4_qsa_pfattn_f16<256, 256, 8, 8, q8, sk, pp>,
                ggml_cuda_kernel_launch_params(grid, block, QWEN4_PF_NBYTES_LDS, stream),
                (const char *) q->data, (const char *) k->data, (const char *) v->data,
                tile_rows, tile_mask_eo, tile_counts, (float *) dst->data, dst_meta,
                scale, n_seq_tokens, n_head, n_head_kv, n_stream,
                int32_t(q->nb[1]), int32_t(q->nb[2]), int64_t(q->nb[3]),
                uint32_t(k->nb[1]), int64_t(k->nb[2]), int64_t(k->nb[3]),
                uint32_t(v->nb[1]), int64_t(v->nb[2]), int64_t(v->nb[3]),
                stride_rows, stride_k_tiles);
        };
        if (k->type == GGML_TYPE_Q8_0 && pipe) {
            if (use_stream_k) launch_b(std::true_type{},  std::true_type{},  std::true_type{});
            else              launch_b(std::true_type{},  std::false_type{}, std::true_type{});
        } else if (k->type == GGML_TYPE_Q8_0) {
            if (use_stream_k) launch_b(std::true_type{},  std::true_type{},  std::false_type{});
            else              launch_b(std::true_type{},  std::false_type{}, std::false_type{});
        } else {
            if (use_stream_k) launch_b(std::false_type{}, std::true_type{},  std::false_type{});
            else              launch_b(std::false_type{}, std::false_type{}, std::false_type{});
        }
        CUDA_CHECK(cudaGetLastError());
    }

    // Stream-K fixup reusing upstream flash_attn_stream_k_fixup_{uniform,general} (0-ULP vs Layer 1).
    if (use_stream_k) {
        const int gqa_ratio = 8;
        if (nblocks_sk % ntiles_dst == 0 && nblocks_sk > ntiles_dst) {
            const int   bpt = nblocks_sk / ntiles_dst;
            const uint3 fd0 = init_fastdiv_values(n_tiles_stream * n_head_kv);
            const uint3 fd1 = init_fastdiv_values(n_tiles_stream);
            const uint3 fd2 = init_fastdiv_values(n_tiles_stream);
            const dim3  block_fix(256, 1, 1);
            const dim3  grid_fix(uint32_t(ntiles_dst), 8, 8);
            ggml_cuda_kernel_launch(flash_attn_stream_k_fixup_uniform<256, 8, 8>,
                ggml_cuda_kernel_launch_params(grid_fix, block_fix, 0, stream),
                (float *) dst->data, dst_meta,
                n_seq_tokens, n_head, n_head_kv, nblocks_sk,
                gqa_ratio, bpt, fd0, fd1, fd2);
            CUDA_CHECK(cudaGetLastError());
        } else if (need_fixup) {
            const int   total_work     = stride_k_tiles * ntiles_dst;
            const uint3 fd_k_j_z_ne12  = init_fastdiv_values(stride_k_tiles * n_tiles_stream * n_head_kv);
            const uint3 fd_k_j_z       = init_fastdiv_values(stride_k_tiles * n_tiles_stream);
            const uint3 fd_k_j         = init_fastdiv_values(stride_k_tiles * n_tiles_stream);
            const uint3 fd_k           = init_fastdiv_values(stride_k_tiles);
            const dim3  block_fix(256, 1, 1);
            const dim3  grid_fix(uint32_t(nblocks_sk), 8, 8);
            ggml_cuda_kernel_launch(flash_attn_stream_k_fixup_general<256, 8, 8>,
                ggml_cuda_kernel_launch_params(grid_fix, block_fix, 0, stream),
                (float *) dst->data, dst_meta,
                n_seq_tokens, n_head, gqa_ratio, total_work,
                fd_k_j_z_ne12, fd_k_j_z, fd_k_j, fd_k);
            CUDA_CHECK(cudaGetLastError());
        }
    }
}

#endif // defined(GGML_USE_HIP) && defined(GGML_HIP_GFX1103_FAST)
