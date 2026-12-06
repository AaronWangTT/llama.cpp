#pragma once

// Include from fattn.cu after q35moe-fagqa.cuh and q35moe-fagqa4.cuh.
#include "common.cuh"
#include "fattn-common.cuh"

#if defined(GGML_USE_HIP)

static __device__ __forceinline__ bool q35moe_half_isfinite(const half h) {
    uint16_t bits;
    __builtin_memcpy(&bits, &h, sizeof(bits));
    return (bits & 0x7FFFu) < 0x7C00u;
}

// Single-block deterministic ascending compaction of a sparse mask [n_kv_full, T, 1, n_seq]
// into rows_out [n_pack, n_seq] (padded with -1) and mask_out [n_pack, T, 1, n_seq] (padded with -inf).
template<int T>
__launch_bounds__(256, 1)
static __global__ void q35moe_fasparse_pack_1block(
        const half * __restrict__ mask_ptr,
        int32_t    * __restrict__ rows_out,
        half       * __restrict__ mask_out,
        const int n_kv_full,
        const int n_pack,
        const int ne33,
        const int64_t s31,
        const int64_t s33) {
    constexpr int warp_size       = ggml_cuda_get_physical_warp_size();
    constexpr int values_per_lane = 8;

    const int tid  = threadIdx.x;
    const int warp = tid / warp_size;
    const int lane = tid % warp_size;
    const int s    = blockIdx.y;

    const half * mask_s = mask_ptr + int64_t(s % ne33)*s33;
    int32_t    * rows_s = rows_out + int64_t(s)*n_pack;
    half       * m_out  = mask_out + int64_t(s)*T*n_pack;

    __shared__ int warp_offsets[256 / warp_size];
    __shared__ int row_count;
    __shared__ int chunk_count;

    if (tid == 0) {
        row_count = 0;
    }
    __syncthreads();

    const ggml_cuda_thread_mask_t lane_mask = lane == 0 ? 0 : ((ggml_cuda_thread_mask_t) 1 << lane) - 1;

    for (int i0 = 0; i0 < n_kv_full; i0 += 256*values_per_lane) {
        if (row_count >= n_pack) {
            break;
        }
        ggml_cuda_thread_mask_t selected_warp[values_per_lane];
        int warp_count = 0;
#pragma unroll
        for (int item = 0; item < values_per_lane; ++item) {
            const int i = i0 + (warp*values_per_lane + item)*warp_size + lane;
            bool sel = false;
            if (i < n_kv_full) {
#pragma unroll
                for (int q = 0; q < T; ++q) {
                    sel |= q35moe_half_isfinite(mask_s[int64_t(q)*s31 + i]);
                }
            }
            selected_warp[item] = ggml_cuda_ballot((int) sel);
            warp_count += ggml_cuda_popc(selected_warp[item]);
        }

        if (lane == 0) {
            warp_offsets[warp] = warp_count;
        }
        __syncthreads();

        if (tid == 0) {
            int off = 0;
#pragma unroll
            for (int w = 0; w < 256 / warp_size; ++w) {
                const int cnt = warp_offsets[w];
                warp_offsets[w] = off;
                off += cnt;
            }
            chunk_count = off;
        }
        __syncthreads();

        if (chunk_count > 0) {
            int warp_item_off = 0;
#pragma unroll
            for (int item = 0; item < values_per_lane; ++item) {
                const ggml_cuda_thread_mask_t m = selected_warp[item];
                if (m & ((ggml_cuda_thread_mask_t) 1 << lane)) {
                    const int i   = i0 + (warp*values_per_lane + item)*warp_size + lane;
                    const int dst = row_count + warp_offsets[warp] + warp_item_off + ggml_cuda_popc(m & lane_mask);
                    if (dst < n_pack) {
                        rows_s[dst] = i;
#pragma unroll
                        for (int q = 0; q < T; ++q) {
                            m_out[int64_t(q)*n_pack + dst] = mask_s[int64_t(q)*s31 + i];
                        }
                    }
                }
                warp_item_off += ggml_cuda_popc(m);
            }
        }
        __syncthreads();

        if (tid == 0) {
            row_count += chunk_count;
        }
        __syncthreads();
    }

    const int filled = min(row_count, n_pack);
    const half ninf  = half(-INFINITY);
    for (int i = filled + tid; i < n_pack; i += 256) {
        rows_s[i] = -1;
#pragma unroll
        for (int q = 0; q < T; ++q) {
            m_out[int64_t(q)*n_pack + i] = ninf;
        }
    }
}

// Pass 1 of multi-CU compaction: count visible columns in each chunk across all sequences.
template<int T>
__launch_bounds__(256, 1)
static __global__ void q35moe_fasparse_count_chunks(
        const half * __restrict__ mask_ptr,
        int32_t    * __restrict__ chunk_counts,
        const int n_kv_full,
        const int chunk_size,
        const int n_chunks,
        const int ne33,
        const int64_t s31,
        const int64_t s33) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();

    const int tid     = threadIdx.x;
    const int c       = blockIdx.x;
    const int s       = blockIdx.y;
    const int c_start = c*chunk_size;
    const int c_end   = min(c_start + chunk_size, n_kv_full);

    const half * mask_s = mask_ptr + int64_t(s % ne33)*s33;

    int cnt = 0;
    for (int i = c_start + tid; i < c_end; i += 256) {
        bool sel = false;
#pragma unroll
        for (int q = 0; q < T; ++q) {
            sel |= q35moe_half_isfinite(mask_s[int64_t(q)*s31 + i]);
        }
        cnt += sel ? 1 : 0;
    }

    cnt = warp_reduce_sum<warp_size>(cnt);

    __shared__ int wsum[256 / warp_size];
    if (tid % warp_size == 0) {
        wsum[tid / warp_size] = cnt;
    }
    __syncthreads();

    if (tid == 0) {
        int total = 0;
#pragma unroll
        for (int w = 0; w < 256 / warp_size; ++w) {
            total += wsum[w];
        }
        chunk_counts[int64_t(s)*n_chunks + c] = total;
    }
}

// Pass 2 of multi-CU compaction: scatter each non-empty chunk's visible columns in deterministic ascending order.
template<int T>
__launch_bounds__(256, 1)
static __global__ void q35moe_fasparse_scatter_chunks(
        const half    * __restrict__ mask_ptr,
        const int32_t * __restrict__ chunk_counts,
        int32_t       * __restrict__ rows_out,
        half          * __restrict__ mask_out,
        const int n_kv_full,
        const int chunk_size,
        const int n_chunks,
        const int n_pack,
        const int ne33,
        const int64_t s31,
        const int64_t s33) {
    constexpr int warp_size       = ggml_cuda_get_physical_warp_size();
    constexpr int values_per_lane = 8;

    const int tid  = threadIdx.x;
    const int warp = tid / warp_size;
    const int lane = tid % warp_size;
    const int c    = blockIdx.x;
    const int s    = blockIdx.y;

    __shared__ int smem_cnt[32];
    if (tid < n_chunks) {
        smem_cnt[tid] = chunk_counts[int64_t(s)*n_chunks + tid];
    }
    __syncthreads();

    int base_off  = 0;
    int total_cnt = 0;
    for (int k = 0; k < n_chunks; ++k) {
        const int ck = smem_cnt[k];
        if (k < c) {
            base_off += ck;
        }
        total_cnt += ck;
    }
    const int my_cnt = smem_cnt[c];

    int32_t * rows_s = rows_out + int64_t(s)*n_pack;
    half    * m_out  = mask_out + int64_t(s)*T*n_pack;

    // Last chunk fills the padding tail [min(total_cnt, n_pack) .. n_pack - 1].
    if (c == n_chunks - 1) {
        const int  filled = min(total_cnt, n_pack);
        const half ninf   = half(-INFINITY);
        for (int i = filled + tid; i < n_pack; i += 256) {
            rows_s[i] = -1;
#pragma unroll
            for (int q = 0; q < T; ++q) {
                m_out[int64_t(q)*n_pack + i] = ninf;
            }
        }
    }

    if (my_cnt == 0 || base_off >= n_pack) {
        return;
    }

    const int c_start = c*chunk_size;
    const int c_end   = min(c_start + chunk_size, n_kv_full);
    const half * mask_s = mask_ptr + int64_t(s % ne33)*s33;

    __shared__ int warp_offsets[256 / warp_size];
    __shared__ int row_count;
    __shared__ int chunk_written;

    if (tid == 0) {
        row_count = base_off;
    }
    __syncthreads();

    const ggml_cuda_thread_mask_t lane_mask = lane == 0 ? 0 : ((ggml_cuda_thread_mask_t) 1 << lane) - 1;

    for (int i0 = c_start; i0 < c_end; i0 += 256*values_per_lane) {
        if (row_count >= n_pack) {
            break;
        }
        ggml_cuda_thread_mask_t selected_warp[values_per_lane];
        int warp_count = 0;
#pragma unroll
        for (int item = 0; item < values_per_lane; ++item) {
            const int i = i0 + (warp*values_per_lane + item)*warp_size + lane;
            bool sel = false;
            if (i < c_end) {
#pragma unroll
                for (int q = 0; q < T; ++q) {
                    sel |= q35moe_half_isfinite(mask_s[int64_t(q)*s31 + i]);
                }
            }
            selected_warp[item] = ggml_cuda_ballot((int) sel);
            warp_count += ggml_cuda_popc(selected_warp[item]);
        }

        if (lane == 0) {
            warp_offsets[warp] = warp_count;
        }
        __syncthreads();

        if (tid == 0) {
            int off = 0;
#pragma unroll
            for (int w = 0; w < 256 / warp_size; ++w) {
                const int cnt = warp_offsets[w];
                warp_offsets[w] = off;
                off += cnt;
            }
            chunk_written = off;
        }
        __syncthreads();

        if (chunk_written > 0) {
            int warp_item_off = 0;
#pragma unroll
            for (int item = 0; item < values_per_lane; ++item) {
                const ggml_cuda_thread_mask_t m = selected_warp[item];
                if (m & ((ggml_cuda_thread_mask_t) 1 << lane)) {
                    const int i   = i0 + (warp*values_per_lane + item)*warp_size + lane;
                    const int dst = row_count + warp_offsets[warp] + warp_item_off + ggml_cuda_popc(m & lane_mask);
                    if (dst < n_pack) {
                        rows_s[dst] = i;
#pragma unroll
                        for (int q = 0; q < T; ++q) {
                            m_out[int64_t(q)*n_pack + dst] = mask_s[int64_t(q)*s31 + i];
                        }
                    }
                }
                warp_item_off += ggml_cuda_popc(m);
            }
        }
        __syncthreads();

        if (tid == 0) {
            row_count += chunk_written;
        }
        __syncthreads();
    }
}

template<int T>
static void q35moe_fasparse_pack_launch(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * mask,
        int32_t * rows_out,
        half    * mask_out,
        const int n_kv_full,
        const int n_pack,
        const int n_seq) {
    cudaStream_t stream = ctx.stream();
    const int64_t s31 = mask->nb[1] / sizeof(half);
    const int64_t s33 = mask->nb[3] / sizeof(half);
    const int ne33    = int(mask->ne[3]);

    if (n_kv_full <= 4096) {
        const dim3 grid(1, n_seq, 1);
        const dim3 block(256, 1, 1);
        ggml_cuda_kernel_launch(q35moe_fasparse_pack_1block<T>,
            ggml_cuda_kernel_launch_params(grid, block, 0, stream),
            (const half *) mask->data, rows_out, mask_out,
            n_kv_full, n_pack, ne33, s31, s33);
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    const int n_chunks   = std::min<int>(24, (n_kv_full + 4095) / 4096);
    const int chunk_size = int(GGML_PAD((n_kv_full + n_chunks - 1) / n_chunks, 256));

    ggml_cuda_pool_alloc<int32_t> chunk_counts(ctx.pool(), size_t(n_chunks)*n_seq);
    const dim3 grid(n_chunks, n_seq, 1);
    const dim3 block(256, 1, 1);

    ggml_cuda_kernel_launch(q35moe_fasparse_count_chunks<T>,
        ggml_cuda_kernel_launch_params(grid, block, 0, stream),
        (const half *) mask->data, chunk_counts.ptr,
        n_kv_full, chunk_size, n_chunks, ne33, s31, s33);
    CUDA_CHECK(cudaGetLastError());

    ggml_cuda_kernel_launch(q35moe_fasparse_scatter_chunks<T>,
        ggml_cuda_kernel_launch_params(grid, block, 0, stream),
        (const half *) mask->data, chunk_counts.ptr, rows_out, mask_out,
        n_kv_full, chunk_size, n_chunks, n_pack, ne33, s31, s33);
    CUDA_CHECK(cudaGetLastError());
}

// Single shared eligibility & compaction planner for hip.fasparse_dec (called by both get_alloc_size with
// check_ptrs=false and runtime dispatch with check_ptrs=true, delegating directly to q35moe_fagqa_plan_rows /
// q35moe_fagqa4_plan_rows so eligibility and dispatch cannot drift).
static bool ggml_cuda_flash_attn_ext_hip_fasparse_dec_eligible(
        const int id,
        const ggml_tensor * dst,
        const bool check_ptrs,
        int64_t * n_pack_out = nullptr) {
    if (!ggml_kperf_on(GGML_KPERF_HIP_FASPARSE_DEC)) {
        return false;
    }

    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];

    if (dst->src[4] != nullptr || dst->src[5] != nullptr || mask == nullptr) {
        return false;
    }

    const int32_t n_kv_max = ggml_get_op_params_i32(dst, 4);
    if (n_kv_max <= 0) {
        return false;
    }

    const int64_t T = Q->ne[1];
    if (T < 1 || T > 4) {
        return false;
    }

    // fagqa/fagqa4 address K and V without a stream stride (unified KV: K->ne[3] == 1 && V->ne[3] == 1).
    if (K->ne[3] != 1 || V->ne[3] != 1 || Q->ne[3] < 1 || Q->ne[3] > INT32_MAX) {
        return false;
    }

    const int64_t n_kv_full = mask->ne[0];
    // Share the shallow-depth threshold with hip.sparse_wmma (fattn.cu:166): below max(4096, 2*n_kv_max),
    // the sparse reference itself is dense, so stay on the dense stock path.
    if (n_kv_full < std::max<int64_t>(4096, 2LL * int64_t(n_kv_max)) || n_kv_full > INT32_MAX ||
            K->ne[1] != n_kv_full || V->ne[1] != n_kv_full ||
            mask->ne[1] < T || mask->ne[2] != 1 || (mask->ne[3] != 1 && mask->ne[3] != Q->ne[3])) {
        return false;
    }
    if (mask->nb[0] != sizeof(half) || mask->nb[1] % sizeof(half) != 0 || mask->nb[3] % sizeof(half) != 0) {
        return false;
    }

    const int64_t n_union = std::min<int64_t>(n_kv_full, T * int64_t(n_kv_max));
    const int64_t n_pack  = GGML_PAD(n_union, FATTN_KQ_STRIDE);
    if (n_pack <= 0 || n_pack > INT32_MAX) {
        return false;
    }

    if (T == 1) {
        if (!q35moe_fagqa_plan_rows(id, dst, /*mma_f16=*/ true, n_pack, /*require_rows_tensor=*/ false, check_ptrs).ok) {
            return false;
        }
    } else {
        if (!q35moe_fagqa4_plan_rows(id, dst, /*mma_f16=*/ true, n_pack, /*require_rows_tensor=*/ false, check_ptrs).ok) {
            return false;
        }
    }

    if (n_pack_out != nullptr) {
        *n_pack_out = n_pack;
    }
    return true;
}

// Runs fagqa (1 token) or fagqa4 (2 to 4 tokens) of hip.fasparse_dec on a compacted row list rows [n_pack, n_seq] and mask
// [n_pack, T, 1, n_seq]. KV_max [n_seq] is the result of the mask scan if the caller has it, nullptr runs the scan.
// dst is an op that _eligible() accepted: get_alloc_size() gave it no F16 K/V buffers, so a refusal here aborts.
static void ggml_cuda_flash_attn_ext_hip_fasparse_dec_rows(
        ggml_backend_cuda_context & ctx, ggml_tensor * dst, int32_t * rows, half * mask, const int64_t n_pack,
        const int * KV_max, const char * entry_name) {
    const ggml_tensor * Q = dst->src[0];
    const int64_t T       = Q->ne[1];
    const int64_t n_seq   = Q->ne[3];

    ggml_tensor rows_tmp = {};
    rows_tmp.type  = GGML_TYPE_I32;
    rows_tmp.ne[0] = n_pack;
    rows_tmp.ne[1] = n_seq;
    rows_tmp.ne[2] = 1;
    rows_tmp.ne[3] = 1;
    rows_tmp.nb[0] = sizeof(int32_t);
    rows_tmp.nb[1] = rows_tmp.nb[0]*rows_tmp.ne[0];
    rows_tmp.nb[2] = rows_tmp.nb[1]*rows_tmp.ne[1];
    rows_tmp.nb[3] = rows_tmp.nb[2];
    rows_tmp.data  = rows;

    ggml_tensor mask_tmp = {};
    mask_tmp.type  = GGML_TYPE_F16;
    mask_tmp.ne[0] = n_pack;
    mask_tmp.ne[1] = T;
    mask_tmp.ne[2] = 1;
    mask_tmp.ne[3] = n_seq;
    mask_tmp.nb[0] = sizeof(half);
    mask_tmp.nb[1] = mask_tmp.nb[0]*mask_tmp.ne[0];
    mask_tmp.nb[2] = mask_tmp.nb[1]*mask_tmp.ne[1];
    mask_tmp.nb[3] = mask_tmp.nb[2];
    mask_tmp.data  = mask;

    ggml_tensor dst_tmp = *dst;
    dst_tmp.src[3] = &mask_tmp;
    dst_tmp.src[5] = &rows_tmp;

    // one "use" log per entry and token class: hip.fasparse_dec and qwen4.qsa_dec_direct share this tail
    static bool logged_use[2][2] = {};
    const int   i_entry = (entry_name != nullptr && strcmp(entry_name, "hip.fasparse_dec") == 0) ? 0 : 1;
    const bool dispatched = (T == 1)
        ? ggml_cuda_flash_attn_ext_q35moe_fagqa_dispatch(ctx, &dst_tmp, true, entry_name, false, &logged_use[i_entry][0], KV_max)
        : ggml_cuda_flash_attn_ext_q35moe_fagqa4_dispatch(
              ctx, &dst_tmp, true, entry_name, ggml_kperf_on(GGML_KPERF_QWEN35MOE_FA4VALU), false, &logged_use[i_entry][1], KV_max);
    if (!dispatched) {
        // get_alloc_size() skipped F16 K/V buffer allocation when _eligible() returned true;
        // falling back to stock here would overwrite adjacent compute buffers.
        GGML_ABORT("%s: eligible op refused at dispatch (T=%lld kv=%lld pack=%lld seq=%lld)",
            entry_name, (long long) T, (long long) dst->src[1]->ne[1], (long long) n_pack, (long long) n_seq);
    }
}

// hip.fasparse_dec: compact sparse FLASH_ATTN_EXT (n_kv_max > 0, no row list, D256, GQA 8) for 1 to 4 tokens
// into a compact row list + mask and dispatch to q35moe_fagqa (1 tok) or q35moe_fagqa4 (2..4 tok) directly on F16 or Q8_0 K/V.
static bool ggml_cuda_flash_attn_ext_hip_fasparse_dec(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const int id = ggml_cuda_get_device();
    int64_t n_pack = 0;
    if (!ggml_cuda_flash_attn_ext_hip_fasparse_dec_eligible(id, dst, /*check_ptrs=*/true, &n_pack)) {
        return false;
    }

    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * mask = dst->src[3];
    const int64_t T          = Q->ne[1];
    const int64_t n_kv_full  = mask->ne[0];

    const int n_seq = int(Q->ne[3]);
    ggml_cuda_pool_alloc<int32_t> rows_buf(ctx.pool(), size_t(n_pack)*n_seq);
    ggml_cuda_pool_alloc<half>    mask_buf(ctx.pool(), size_t(n_pack)*T*n_seq);

    switch (T) {
        case 1: q35moe_fasparse_pack_launch<1>(ctx, mask, rows_buf.ptr, mask_buf.ptr, int(n_kv_full), int(n_pack), n_seq); break;
        case 2: q35moe_fasparse_pack_launch<2>(ctx, mask, rows_buf.ptr, mask_buf.ptr, int(n_kv_full), int(n_pack), n_seq); break;
        case 3: q35moe_fasparse_pack_launch<3>(ctx, mask, rows_buf.ptr, mask_buf.ptr, int(n_kv_full), int(n_pack), n_seq); break;
        case 4: q35moe_fasparse_pack_launch<4>(ctx, mask, rows_buf.ptr, mask_buf.ptr, int(n_kv_full), int(n_pack), n_seq); break;
        default: GGML_ABORT("hip.fasparse_dec: unexpected token count %lld", (long long) T);
    }

    if (ggml_kperf_trace(GGML_KPERF_HIP_FASPARSE_DEC)) {
        GGML_LOG_INFO("HIP_FASPARSE_DEC_HIT kv=%lld pack=%lld tokens=%lld sequences=%d K %s\n",
            (long long) n_kv_full, (long long) n_pack, (long long) T, n_seq, ggml_type_name(K->type));
    }

    ggml_cuda_flash_attn_ext_hip_fasparse_dec_rows(ctx, dst, rows_buf.ptr, mask_buf.ptr, n_pack, nullptr, "hip.fasparse_dec");
    return true;
}

#endif // defined(GGML_USE_HIP)
