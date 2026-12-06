#include "qwen4-qsa-dec.cuh"
#include "fattn.cuh"
#include "fattn-common.cuh"
#include "ggml-kperf.h"
#include "ggml-qwen4-qsa.h"

#include <algorithm>
#include <cstring>
#include <iterator>

#if defined(GGML_USE_HIP) && defined(GGML_HIP_GFX1103_FAST)

// qwen4.qsa_dec_direct. The reference is fill + top_k_mask (F16 [n_kv, T] mask, 0 at the kept cells, -inf elsewhere) + the sparse
// FLASH_ATTN_EXT (n_kv_max = n_sel) that hip.fasparse_dec compacts into the ascending list of the cells that any token of the stream keeps.
// One block per stream builds that list from a bitmap of the cells in LDS, one pass per range of 262144 cells: the same rows, mask values
// and KV_max as the compaction and the mask scan, then the same fagqa/fagqa4 dispatch runs.

static constexpr int QWEN4_QSA_DEC_NT         = 1024;
static constexpr int QWEN4_QSA_DEC_PASS_WORDS = 8192; // bitmap words of one pass: 262144 cells, 32 KB (T > 1: + 16 KB word and 1 KB group offsets)
static constexpr int QWEN4_QSA_DEC_KP_MAX     = 8;    // pool sizes up to this one load the members and the score together
static constexpr int QWEN4_QSA_DEC_JOBS_REG   = 4;    // (token, slot) jobs per thread whose slot values stay in registers

// job j of stream s: token t = j / n_slot of the stream, slot i = j % n_slot (the picks, then the tail)
static __device__ __forceinline__ int32_t qwen4_qsa_dec_slot(
        const int32_t * __restrict__ top_k, const int32_t * __restrict__ tail_idxs,
        const int64_t tok, const int i, const int n_top, const int n_tail) {
    return i < n_top ? top_k[tok*n_top + i] : tail_idxs[tok*n_tail + (i - n_top)];
}

// f(c) for each cell that top_k_mask keeps for slot i of token tok with slot value v: the members of a live picked pool, or one tail cell
template <typename F>
static __device__ __forceinline__ void qwen4_qsa_dec_cells(
        const int32_t * __restrict__ pool_idxs, const float * __restrict__ score,
        const int64_t tok, const int i, const int32_t v, const int n_kv, const int kpool, const int n_pool, const int n_top, F && f) {
    if (i >= n_top) {
        if (v >= 0 && v < n_kv) {
            f(v);
        }
        return;
    }
    if (v < 0 || v >= n_pool) {
        return;
    }

    const int32_t * cells = pool_idxs + int64_t(v)*kpool;
    if (kpool <= QWEN4_QSA_DEC_KP_MAX) {
        int32_t cs[QWEN4_QSA_DEC_KP_MAX];
#pragma unroll
        for (int m = 0; m < QWEN4_QSA_DEC_KP_MAX; ++m) {
            cs[m] = m < kpool ? cells[m] : -1;
        }
        const float sc = score ? score[tok*n_pool + v] : 0.0f;
        if (score && !(sc > -INFINITY)) {
            return;
        }
#pragma unroll
        for (int m = 0; m < QWEN4_QSA_DEC_KP_MAX; ++m) {
            if (cs[m] >= 0 && cs[m] < n_kv) {
                f(cs[m]);
            }
        }
        return;
    }
    if (score && !(score[tok*n_pool + v] > -INFINITY)) {
        return;
    }
    for (int m = 0; m < kpool; ++m) {
        const int32_t c = cells[m];
        if (c >= 0 && c < n_kv) {
            f(c);
        }
    }
}

template <int T>
__launch_bounds__(QWEN4_QSA_DEC_NT, 1)
static __global__ void qwen4_qsa_dec_rows(
        const int32_t * __restrict__ pool_idxs,
        const int32_t * __restrict__ tail_idxs,
        const int32_t * __restrict__ top_k,
        const float   * __restrict__ score,
        int32_t       * __restrict__ rows_out,
        half          * __restrict__ mask_out,
        int           * __restrict__ kv_max_out,
        const int n_kv, const int n_pack, const int kpool, const int n_pool, const int n_top, const int n_tail) {
    constexpr int NT      = QWEN4_QSA_DEC_NT;
    constexpr int n_warps = NT / WARP_SIZE;
    constexpr int JR      = QWEN4_QSA_DEC_JOBS_REG;
    static_assert(WARP_SIZE == 32, "one bitmap word per lane, a group of 32 words per warp step");
    static_assert(n_warps <= WARP_SIZE, "one warp scans the counts of all warps");

    extern __shared__ uint32_t qwen4_qsa_dec_smem[];
    __shared__ int warp_base[n_warps];
    __shared__ int pass_rows_s;

    // T > 1: the first row of each group of 32 words and of each word in its group, the row of a cell is its rank in the bitmap
    const int n_w_max = min((n_kv + 31) / 32, QWEN4_QSA_DEC_PASS_WORDS);
    const int n_g_max = (n_w_max + 31) / 32;
    uint32_t * bits   = qwen4_qsa_dec_smem;
    int      * g_base = (int *) (bits + n_w_max);
    uint16_t * w_base = (uint16_t *) (g_base + n_g_max);

    const int tid    = threadIdx.x;
    const int lane   = tid % WARP_SIZE;
    const int warp   = tid / WARP_SIZE;
    const int s      = blockIdx.x;
    const int n_slot = n_top + n_tail;
    const int n_jobs = T*n_slot;

    int32_t * rows_s = rows_out + int64_t(s)*n_pack;
    half    * mask_s = mask_out + int64_t(s)*T*n_pack;

    const half zero = __float2half(0.0f);
    const half ninf = __float2half(-INFINITY);

    // the slot values of the first jobs, loaded while the bitmap is cleared and kept for all passes
    int32_t v_reg[JR];
#pragma unroll
    for (int k = 0; k < JR; ++k) {
        const int j = tid + k*NT;
        v_reg[k] = j < n_jobs ? qwen4_qsa_dec_slot(top_k, tail_idxs, int64_t(s)*T + j / n_slot, j % n_slot, n_top, n_tail) : -1;
    }

    // f(t, c) for each kept cell c of each token t of the stream
    auto for_each_cell = [&](auto && f) {
#pragma unroll
        for (int k = 0; k < JR; ++k) {
            const int j = tid + k*NT;
            if (j < n_jobs) {
                const int t = j / n_slot;
                qwen4_qsa_dec_cells(pool_idxs, score, int64_t(s)*T + t, j % n_slot, v_reg[k], n_kv, kpool, n_pool, n_top,
                    [&](const int c) { f(t, c); });
            }
        }
        for (int j = tid + JR*NT; j < n_jobs; j += NT) {
            const int t = j / n_slot;
            const int64_t tok = int64_t(s)*T + t;
            const int32_t v = qwen4_qsa_dec_slot(top_k, tail_idxs, tok, j % n_slot, n_top, n_tail);
            qwen4_qsa_dec_cells(pool_idxs, score, tok, j % n_slot, v, n_kv, kpool, n_pool, n_top, [&](const int c) { f(t, c); });
        }
    };

    // rows of the earlier passes
    int row_base = 0;
    for (int c0 = 0; c0 < n_kv; c0 += QWEN4_QSA_DEC_PASS_WORDS*32) {
        const int n_c = min(n_kv - c0, QWEN4_QSA_DEC_PASS_WORDS*32); // cells of this pass
        const int n_w = (n_c + 31) / 32;
        const int n_g = (n_w + 31) / 32;

        for (int w = tid; w < n_w; w += NT) {
            bits[w] = 0;
        }
        __syncthreads();

        for_each_cell([&](const int, const int c) {
            if (c >= c0 && c - c0 < n_c) {
                atomicOr(&bits[(c - c0)/32], 1u << ((c - c0)%32));
            }
        });
        __syncthreads();

        // each warp takes a contiguous range of groups, so the rows come out in ascending cell order
        const int g_per_warp = (n_g + n_warps - 1) / n_warps;
        const int g0 = min(warp*g_per_warp, n_g);
        const int g1 = min(g0 + g_per_warp, n_g);

        int cnt = 0;
        for (int g = g0; g < g1; ++g) {
            const int w = g*32 + lane;
            cnt += w < n_w ? __popc(bits[w]) : 0;
        }
        cnt = warp_reduce_sum<WARP_SIZE>(cnt);
        if (lane == 0) {
            warp_base[warp] = cnt;
        }
        __syncthreads();
        if (warp == 0) {
            const int c    = lane < n_warps ? warp_base[lane] : 0;
            const int incl = warp_prefix_inclusive_sum<int, WARP_SIZE>(c);
            if (lane < n_warps) {
                warp_base[lane] = row_base + incl - c;
            }
            if (lane == WARP_SIZE - 1) {
                pass_rows_s = incl;
            }
        }
        __syncthreads();
        const int pass_rows = pass_rows_s;

        int base = warp_base[warp];
        for (int g = g0; g < g1; ++g) {
            const int w = g*32 + lane;
            uint32_t b = w < n_w ? bits[w] : 0;
            const int incl = warp_prefix_inclusive_sum<int, WARP_SIZE>(__popc(b));
            if (T > 1) {
                if (lane == 0) {
                    g_base[g] = base;
                }
                if (w < n_w) {
                    w_base[w] = uint16_t(incl - __popc(b));
                }
            }
            int pos = base + incl - __popc(b);
            while (b != 0) {
                const int bit = __ffs(b) - 1;
                b &= b - 1;
                if (pos < n_pack) {
                    rows_s[pos] = c0 + w*32 + bit;
#pragma unroll
                    for (int t = 0; t < T; ++t) {
                        mask_s[int64_t(t)*n_pack + pos] = T == 1 ? zero : ninf;
                    }
                }
                ++pos;
            }
            base += ggml_cuda_shfl(incl, WARP_SIZE - 1, WARP_SIZE);
        }

        if constexpr (T > 1) {
            // the entry of token t is 0 at the rows of its own cells: the row of a cell is its rank in the bitmap
            __syncthreads();
            for_each_cell([&](const int t, const int c) {
                if (c < c0 || c - c0 >= n_c) {
                    return;
                }
                const int w = (c - c0)/32;
                const int r = g_base[w/32] + w_base[w] + __popc(bits[w] & ((1u << ((c - c0)%32)) - 1));
                if (r < n_pack) {
                    mask_s[int64_t(t)*n_pack + r] = zero;
                }
            });
        }

        row_base += pass_rows;
        if (n_kv - c0 > QWEN4_QSA_DEC_PASS_WORDS*32) {
            // the next pass clears the bitmap and the offsets
            __syncthreads();
        }
    }

    const int n_rows = min(row_base, n_pack);
    for (int j = n_rows + tid; j < n_pack; j += NT) {
        rows_s[j] = -1;
#pragma unroll
        for (int t = 0; t < T; ++t) {
            mask_s[int64_t(t)*n_pack + j] = ninf;
        }
    }

    // the mask scan of launch_fattn: the end of the last tile of FATTN_KQ_STRIDE columns with a finite entry
    if (tid == 0) {
        kv_max_out[s] = (n_rows + FATTN_KQ_STRIDE - 1) / FATTN_KQ_STRIDE * FATTN_KQ_STRIDE;
    }
}

// The FLASH_ATTN_EXT op of the reference graph (build_attn_mha with the top_k_mask selection): q, k and v of the op, the scale,
// no ALiBi, no softcap, F32 precision, n_kv_max = n_sel and an F16 mask [n_kv, T, 1, n_stream] (shape only, no data).
static void qwen4_qsa_dec_make_ref(const ggml_tensor * dst, ggml_tensor & fa, ggml_tensor & mask) {
    const ggml_tensor * q = dst->src[0];
    const ggml_tensor * k = dst->src[1];

    mask = {};
    mask.type  = GGML_TYPE_F16;
    mask.ne[0] = k->ne[1];
    mask.ne[1] = q->ne[1];
    mask.ne[2] = 1;
    mask.ne[3] = q->ne[3];
    mask.nb[0] = sizeof(half);
    mask.nb[1] = mask.nb[0]*mask.ne[0];
    mask.nb[2] = mask.nb[1]*mask.ne[1];
    mask.nb[3] = mask.nb[2]*mask.ne[2];

    fa = *dst;
    fa.op = GGML_OP_FLASH_ATTN_EXT;
    std::memset(fa.op_params, 0, sizeof(fa.op_params));
    const float params[3] = { ggml_get_op_params_f32(dst, ggml_qwen4_qsa_pfattn_slot_scale), 0.0f, 0.0f };
    std::memcpy(fa.op_params, params, sizeof(params));
    ggml_set_op_params_i32(&fa, 3, GGML_PREC_F32);
    ggml_set_op_params_i32(&fa, 4, ggml_get_op_params_i32(dst, ggml_qwen4_qsa_pfattn_slot_n_sel));
    std::fill(std::begin(fa.src), std::end(fa.src), nullptr);
    fa.src[0] = dst->src[0];
    fa.src[1] = dst->src[1];
    fa.src[2] = dst->src[2];
    fa.src[3] = &mask;
}

static size_t qwen4_qsa_dec_smem_bytes(const int64_t n_kv, const int64_t T) {
    const int64_t n_w = std::min<int64_t>((n_kv + 31) / 32, QWEN4_QSA_DEC_PASS_WORDS);
    const int64_t n_g = (n_w + 31) / 32;
    return T == 1 ? size_t(n_w)*sizeof(uint32_t) : size_t(n_w + n_g)*sizeof(uint32_t) + size_t(n_w)*sizeof(uint16_t);
}

bool qwen4_qsa_dec_supported(const int device, const ggml_tensor * dst) {
    if (!ggml_qwen4_is_qsa_dec(dst) || !ggml_qwen4_qsa_dec_enabled()) {
        return false;
    }
    const auto & info = ggml_cuda_info().devices[device];
    if (info.cc != GGML_CUDA_CC_OFFSET_AMD + 0x1103 || info.warp_size != WARP_SIZE) {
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

    // the row build: contiguous I32 pools, tail and picks, F32 scores, one token per column
    const int64_t T        = q->ne[1];
    const int64_t n_stream = q->ne[3];
    const int64_t n_kv     = k->ne[1];
    if (T < 1 || T > 4 || n_stream < 1 || n_kv < 1 || n_kv > INT32_MAX - QWEN4_QSA_DEC_PASS_WORDS*32) {
        return false;
    }
    if (pool_idxs->type != GGML_TYPE_I32 || tail_idxs->type != GGML_TYPE_I32 || top_k->type != GGML_TYPE_I32 ||
            (score && score->type != GGML_TYPE_F32)) {
        return false;
    }
    if (!ggml_is_contiguous(pool_idxs) || !ggml_is_contiguous(tail_idxs) || !ggml_is_contiguous(top_k) ||
            (score && !ggml_is_contiguous(score))) {
        return false;
    }
    // the row build reads ne[0] x ne[1] of each index input
    if (pool_idxs->ne[2] != 1 || pool_idxs->ne[3] != 1 || tail_idxs->ne[2] != 1 || tail_idxs->ne[3] != 1 ||
            top_k->ne[2] != 1 || top_k->ne[3] != 1 || (score && (score->ne[2] != 1 || score->ne[3] != 1))) {
        return false;
    }
    const int64_t kpool  = pool_idxs->ne[0];
    const int64_t n_pool = pool_idxs->ne[1];
    const int64_t n_top  = top_k->ne[0];
    const int64_t n_tail = tail_idxs->ne[0];
    if (kpool < 1 || n_pool < 1 || n_pool > INT32_MAX || n_top < 1 || n_tail < 0 ||
            4*(n_top + n_tail) > INT32_MAX - QWEN4_QSA_DEC_NT*QWEN4_QSA_DEC_JOBS_REG ||
            top_k->ne[1] != T*n_stream || tail_idxs->ne[1] != T*n_stream ||
            (score && (score->ne[0] != n_pool || score->ne[1] != T*n_stream))) {
        return false;
    }
    const int64_t n_sel = ggml_get_op_params_i32(dst, ggml_qwen4_qsa_pfattn_slot_n_sel);
    if (n_sel != kpool*n_top + n_tail) {
        return false;
    }

    // the bitmap of one pass, its group offsets and the static part
    if (qwen4_qsa_dec_smem_bytes(n_kv, T) + 1024 > info.smpb) {
        return false;
    }

    // the reference op must take hip.fasparse_dec
    ggml_tensor fa;
    ggml_tensor mask;
    qwen4_qsa_dec_make_ref(dst, fa, mask);
    int64_t n_pack = 0;
    return ggml_cuda_flash_attn_ext_supported(device, &fa) &&
        ggml_cuda_flash_attn_ext_hip_fasparse_dec_ok(device, &fa, /*check_ptrs=*/ false, &n_pack);
}

void qwen4_qsa_dec_launch(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * q         = dst->src[0];
    const ggml_tensor * k         = dst->src[1];
    const ggml_tensor * pool_idxs = dst->src[3];
    const ggml_tensor * tail_idxs = dst->src[4];
    const ggml_tensor * top_k     = dst->src[5];
    const ggml_tensor * score     = dst->src[6];

    ggml_tensor fa;
    ggml_tensor mask;
    qwen4_qsa_dec_make_ref(dst, fa, mask);
    int64_t n_pack = 0;
    if (!ggml_cuda_flash_attn_ext_hip_fasparse_dec_ok(ctx.device, &fa, /*check_ptrs=*/ true, &n_pack)) {
        GGML_ABORT("qwen4.qsa_dec_direct: hip.fasparse_dec refuses the op at run time (T=%lld kv=%lld)",
            (long long) q->ne[1], (long long) k->ne[1]);
    }

    const int T     = int(q->ne[1]);
    const int n_seq = int(q->ne[3]);
    const int n_kv  = int(k->ne[1]);

    ggml_cuda_pool_alloc<int32_t> rows_buf  (ctx.pool(), size_t(n_pack)*n_seq);
    ggml_cuda_pool_alloc<half>    mask_buf  (ctx.pool(), size_t(n_pack)*T*n_seq);
    ggml_cuda_pool_alloc<int>     kv_max_buf(ctx.pool(), size_t(n_seq));

    const dim3   grid(n_seq, 1, 1);
    const dim3   block(QWEN4_QSA_DEC_NT, 1, 1);
    const size_t smem = qwen4_qsa_dec_smem_bytes(n_kv, T);
    const ggml_cuda_kernel_launch_params params(grid, block, smem, ctx.stream());

    const int32_t * pool_p  = (const int32_t *) pool_idxs->data;
    const int32_t * tail_p  = (const int32_t *) tail_idxs->data;
    const int32_t * top_p   = (const int32_t *) top_k->data;
    const float   * score_p = score ? (const float *) score->data : nullptr;
    const int kpool  = int(pool_idxs->ne[0]);
    const int n_pool = int(pool_idxs->ne[1]);
    const int n_top  = int(top_k->ne[0]);
    const int n_tail = int(tail_idxs->ne[0]);

    switch (T) {
        case 1: ggml_cuda_kernel_launch(qwen4_qsa_dec_rows<1>, params, pool_p, tail_p, top_p, score_p, rows_buf.ptr, mask_buf.ptr, kv_max_buf.ptr,
                    n_kv, int(n_pack), kpool, n_pool, n_top, n_tail); break;
        case 2: ggml_cuda_kernel_launch(qwen4_qsa_dec_rows<2>, params, pool_p, tail_p, top_p, score_p, rows_buf.ptr, mask_buf.ptr, kv_max_buf.ptr,
                    n_kv, int(n_pack), kpool, n_pool, n_top, n_tail); break;
        case 3: ggml_cuda_kernel_launch(qwen4_qsa_dec_rows<3>, params, pool_p, tail_p, top_p, score_p, rows_buf.ptr, mask_buf.ptr, kv_max_buf.ptr,
                    n_kv, int(n_pack), kpool, n_pool, n_top, n_tail); break;
        case 4: ggml_cuda_kernel_launch(qwen4_qsa_dec_rows<4>, params, pool_p, tail_p, top_p, score_p, rows_buf.ptr, mask_buf.ptr, kv_max_buf.ptr,
                    n_kv, int(n_pack), kpool, n_pool, n_top, n_tail); break;
        default: GGML_ABORT("qwen4.qsa_dec_direct: unexpected token count %d", T);
    }
    CUDA_CHECK(cudaGetLastError());

    if (ggml_kperf_trace(GGML_KPERF_QWEN4_QSA_DEC_DIRECT)) {
        GGML_LOG_INFO("QWEN4_QSA_DEC_DIRECT_HIT kv=%d pack=%lld tokens=%d sequences=%d K %s\n",
            n_kv, (long long) n_pack, T, n_seq, ggml_type_name(k->type));
    }

    ggml_cuda_flash_attn_ext_hip_fasparse_dec_run(ctx, &fa, rows_buf.ptr, mask_buf.ptr, n_pack, kv_max_buf.ptr, "qwen4.qsa_dec_direct");
}

#endif // defined(GGML_USE_HIP) && defined(GGML_HIP_GFX1103_FAST)
