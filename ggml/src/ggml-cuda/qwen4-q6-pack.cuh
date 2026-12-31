#pragma once

#include "qwen4-q6.cuh"

namespace qwen4_q6 {

static bool overlaps(uintptr_t weight, uintptr_t addr, size_t size) {
    return size && (addr < weight ? weight - addr < size : addr - weight < bytes);
}

// Views and descriptor copies refer to logical offsets, even if made before the conversion.
static const ggml_tensor * owner(const ggml_tensor * w) {
    const auto * base = w && w->view_src ? w->view_src : w;
    if (!base || !base->data || !base->buffer || !ggml_backend_buffer_is_cuda(base->buffer)) {
        return nullptr;
    }
    const auto * ctx = (const ggml_backend_cuda_buffer_context *) base->buffer->context;
    if (ctx->q6_grants.empty()) {
        return nullptr;
    }
    const uintptr_t addr = (uintptr_t) base->data;
    auto it = ctx->q6_grants.upper_bound(addr);
    if (it == ctx->q6_grants.begin() || addr - (--it)->first >= bytes) {
        return nullptr;
    }
    return &it->second;
}

bool packed(const ggml_tensor * w) {
    if (!w || w->type != GGML_TYPE_Q6_K || w->view_src || !supported(w->ne[0], w->ne[1], w->ne[2], w->ne[3]) ||
            !ggml_is_contiguous(w)) {
        return false;
    }
    const auto * base = owner(w);
    return base && base->data == w->data;
}

static ggml_backend_cuda_buffer_context * eligible(ggml_tensor * w) {
    if (!w || w->type != GGML_TYPE_Q6_K || w->op != GGML_OP_NONE || w->extra || w->view_src || !w->data ||
            !supported(w->ne[0], w->ne[1], w->ne[2], w->ne[3]) || !ggml_is_contiguous(w) || ggml_nbytes(w) != bytes ||
            (uintptr_t) w->data%16 || !w->buffer || !ggml_backend_buffer_is_cuda(w->buffer) ||
            ggml_backend_buffer_get_usage(w->buffer) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS ||
            !q35moe_pfmmn_name_ends_with(w, ".ffn_down_exps.weight")) {
        return nullptr;
    }
    auto * ctx = (ggml_backend_cuda_buffer_context *) w->buffer->context;
    const auto & dev = ggml_cuda_info().devices[ctx->device];
    const size_t size = ggml_backend_buffer_get_size(w->buffer);
    const uintptr_t start = (uintptr_t) ctx->dev_ptr;
    const uintptr_t addr = (uintptr_t) w->data;
    if (dev.cc != GGML_CUDA_CC_OFFSET_AMD + 0x1103 || dev.warp_size != 32 || addr < start || addr - start > size ||
            bytes > size - (addr - start)) {
        return nullptr;
    }
    for (const auto & entry : ctx->q8_grants) {
        if (overlaps(addr, (uintptr_t) entry.first, entry.second.second)) {
            return nullptr;
        }
    }
    for (const auto & entry : ctx->q6_grants) {
        if (overlaps(addr, entry.first, bytes)) {
            return nullptr;
        }
    }
    return ctx;
}

// One warp moves one logical block. Keep all bits, including the sign bit of zero scales.
template <bool reverse>
static __global__ void move(const char * __restrict__ src, char * __restrict__ dst) {
    const int kbx = blockIdx.x*8 + threadIdx.x/32;
#pragma unroll
    for (int i = threadIdx.x%32; i < (int) sizeof(block_q6_K); i += 32) {
        const int a = kbx*sizeof(block_q6_K) + i, b = offset(kbx, i);
        dst[reverse ? a : b] = src[reverse ? b : a];
    }
}

// Walk the physical panels in order. Check the inverse before changing the live allocation.
static __global__ void verify(const char * __restrict__ plain, const char * __restrict__ data, unsigned * mismatch) {
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    const int group = i/group_bytes;
    const int k = i/panel_bytes%blocks;
    const int j = i%panel_bytes;
    const int size = j < qh ? 128 : j < scales ? 64 : j < d ? 16 : 2;
    const int start = j < qh ? ql : j < scales ? qh : j < d ? scales : d;
    const int r = (j - start)/size;
    const int byte = start/rows + (j - start)%size;
    if (data[i] != plain[((group*rows + r)*blocks + k)*sizeof(block_q6_K) + byte]) {
        atomicOr(mismatch, 1u);
    }
}

static_assert(bytes%256 == 0 && bytes%(8*sizeof(block_q6_K)) == 0);

void unpack(const ggml_tensor * w, void * dst, cudaStream_t stream) {
    GGML_ASSERT(packed(w) && w->data != dst && ggml_nbytes(w) == bytes);
    move<true><<<bytes/(8*sizeof(block_q6_K)), 256, 0, stream>>>((const char *) w->data, (char *) dst);
    CUDA_CHECK(cudaGetLastError());
    if (ggml_kperf_trace(GGML_KPERF_QWEN4_DOWN_Q6)) {
        GGML_LOG_INFO("QWEN4_Q6_UNPACK bytes=%d\n", bytes);
    }
}

// Reset releases allocation grants without overwriting the underlying bytes.
static void reset(ggml_backend_cuda_buffer_context * ctx) {
    if (ctx->q6_grants.empty()) {
        return;
    }
    const int previous = ggml_cuda_get_device();
    ggml_cuda_set_device(ctx->device);
    void * tmp = nullptr;
    CUDA_CHECK(ggml_cuda_device_malloc(&tmp, bytes, ctx->device));
    for (const auto & entry : ctx->q6_grants) {
        unpack(&entry.second, tmp, cudaStreamPerThread);
        CUDA_CHECK(cudaMemcpyAsync(entry.second.data, tmp, bytes, cudaMemcpyDeviceToDevice, cudaStreamPerThread));
    }
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
    CUDA_CHECK(cudaFree(tmp));
    ctx->clear_q6();
    CUDA_CHECK(cudaSetDevice(previous));
}

static bool convert(ggml_tensor * w, char * temp, cudaStream_t stream) {
    auto * status = (unsigned *) (temp + bytes);
    CUDA_CHECK(cudaMemsetAsync(status, 0, sizeof(unsigned), stream));
    move<false><<<bytes/(8*sizeof(block_q6_K)), 256, 0, stream>>>((const char *) w->data, temp);
    CUDA_CHECK(cudaGetLastError());
    verify<<<bytes/256, 256, 0, stream>>>((const char *) w->data, temp, status);
    CUDA_CHECK(cudaGetLastError());
    unsigned bad;
    CUDA_CHECK(cudaMemcpyAsync(&bad, status, sizeof(bad), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    if (bad) {
        return false;
    }
    CUDA_CHECK(cudaMemcpyAsync(w->data, temp, bytes, cudaMemcpyDeviceToDevice, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    return true;
}

// The caller owns all uploads. Share one temporary across the group and publish only verified tensors.
static size_t prepare_many(ggml_tensor * const * weights, size_t count, size_t * sizes) {
    int device = -1;
    std::fill_n(sizes, count, 0);
    for (size_t i = 0; i < count; ++i) {
        const auto * w = weights[i];
        if (const auto * ctx = eligible(weights[i])) {
            // Reject the entire overlapping batch before converting the first allocation.
            for (size_t j = 0; j < count; ++j) {
                const auto * other = weights[j];
                if (i != j && other && !other->view_src && other->buffer == w->buffer &&
                        overlaps((uintptr_t) w->data, (uintptr_t) other->data, ggml_nbytes(other))) {
                    return 0;
                }
            }
            device = ctx->device;
        }
    }
    if (device < 0) {
        return 0;
    }
    const int previous = ggml_cuda_get_device();
    ggml_cuda_set_device(device);
    CUDA_CHECK(cudaDeviceSynchronize());
    void * temp = nullptr;
    const cudaError_t err = ggml_cuda_device_malloc(&temp, bytes + sizeof(unsigned), device);
    if (err == cudaErrorMemoryAllocation) {
        (void) cudaGetLastError();
        CUDA_CHECK(cudaSetDevice(previous));
        return 0;
    }
    CUDA_CHECK(err);
    size_t used = 0;
    for (size_t i = 0; i < count; ++i) {
        auto * w = weights[i];
        auto * ctx = eligible(w);
        if (!ctx || ctx->device != device) {
            continue;
        }
        ctx->q6_grants.emplace((uintptr_t) w->data, *w);
        if (!convert(w, (char *) temp, cudaStreamPerThread)) {
            ctx->q6_grants.erase((uintptr_t) w->data);
            continue;
        }
        q6_packed_weights[device].fetch_add(1, std::memory_order_release);
        sizes[i] = bytes;
        used += bytes;
    }
    if (used) {
        ggml_cuda_layout_changed(device);
    }
    CUDA_CHECK(cudaFree(temp));
    CUDA_CHECK(cudaSetDevice(previous));
    return used;
}

} // namespace qwen4_q6
