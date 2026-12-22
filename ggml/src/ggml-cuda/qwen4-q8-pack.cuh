#pragma once

#include "qwen4-q8-layout.h"

namespace qwen4_q8 {

static_assert(QK8_0 == 32 && sizeof(block_q8_0) == 34, "Q8 block format");

// Only reserve before allocation. Only publish after the final upload, before starting inference.
static char requested, allocated, active, retired;

static bool eligible(const ggml_tensor * w) {
    return w && w->type == GGML_TYPE_Q8_0 && w->op == GGML_OP_NONE && !w->view_src &&
        supported(w->ne[0], w->ne[1]) && ggml_is_matrix(w) && ggml_is_contiguous(w);
}

static size_t allocation(const ggml_tensor * w) {
    if ((w->extra == &requested || w->extra == &allocated || w->extra == &active || w->extra == &retired) && eligible(w)) {
        return bytes(w->ne[0], w->ne[1]);
    }
    return 0;
}

bool packed(const ggml_tensor * w) {
    if (!w || w->extra != &active || !w->buffer) {
        return false;
    }
    const auto * ctx = (const ggml_backend_cuda_buffer_context *) w->buffer->context;
    return ctx->has_q8_layout && ctx->q8_grants.count(w->data) != 0;
}

static const ggml_tensor * owner(const ggml_tensor * w) {
    const ggml_tensor * base = w && w->view_src ? w->view_src : w;
    return packed(base) ? base : nullptr;
}

static __device__ __forceinline__ uint16_t raw_scale(const block_q8_0 & b) {
    uint16_t s;
    __builtin_memcpy(&s, &b.d, sizeof(s));
    return s;
}

// Use the start of the temporary integer plane for the inverse table until all codes are built.
static __global__ void dictionary(const block_q8_0 * src, unsigned * slots, uint16_t * dict, unsigned * count) {
    const unsigned raw = raw_scale(src[blockIdx.x*blocks + threadIdx.x]);
    if (atomicCAS(slots + raw, 0u, ~0u) == 0u) {
        const unsigned id = atomicAdd(count, 1u);
        if (id < capacity) {
            dict[id] = raw;
            atomicExch(slots + raw, id + 1);
        }
    }
}

static __global__ void encode(const block_q8_0 * src, const unsigned * slots, codes * index, uint16_t * scales, int n) {
    const int row = blockIdx.x*4 + threadIdx.x/8;
    const int group = threadIdx.x%8;
    uint8_t lo[8];
    unsigned hi = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int b = 8*i + group;
        const uint16_t raw = raw_scale(src[row*blocks + b]);
        scales[scale_index(n, row, b)] = raw;
        const unsigned id = slots[raw] - 1;
        lo[i] = (uint8_t) id;
        hi |= (id >> 8) << (2*i);
    }
    __builtin_memcpy(index[row].lo[group], lo, sizeof(lo));
    index[row].hi[group] = (uint16_t) hi;
}

static __global__ void interleave(const block_q8_0 * src, char * dst) {
    const int lane = threadIdx.x;
    const int row = blockIdx.x;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const auto & b = src[row*blocks + 8*i + lane/4];
        __builtin_memcpy(dst + row*chunk + (i/2*32 + lane)*16 + (i%2)*8, b.qs + 8*(lane%4), 8);
    }
}

// Compare the independently addressed integer slices and both scale representations with the original bytes.
static __global__ void verify(const block_q8_0 * src, const char * data, int k, int n, unsigned * mismatch) {
    const int row = blockIdx.x;
    const int col = threadIdx.x;
    const int i = col/8, group = col%8;
    const auto * index = (const codes *) (data + k*n);
    const auto * dict = (const uint16_t *) (index + gridDim.x);
    const auto * scales = dict + capacity;
    const int id = index[row].lo[group][i] | (((index[row].hi[group] >> (2*i)) & 3) << 8);
    const auto & b = src[row*blocks + col];
    const int stage = col/4;
    bool bad = raw_scale(b) != dict[id] || raw_scale(b) != scales[4*(stage*n + row) + col%4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        uint64_t a, c;
        __builtin_memcpy(&a, b.qs + 8*j, 8);
        __builtin_memcpy(&c, data + row*chunk + quant_offset(col, 8*j), 8);
        bad |= a != c;
    }
    if (bad) {
        atomicOr(mismatch, 1u);
    }
}

static __global__ void restore(const char * data, block_q8_0 * dst, int k, int n) {
    const int row = blockIdx.x;
    const int col = threadIdx.x;
    auto & b = dst[row*blocks + col];
    const auto * scales = (const uint16_t *) (data + scale_base(k, n));
    const uint16_t scale = scales[scale_index(n, row, col)];
    __builtin_memcpy(&b.d, &scale, sizeof(scale));
#pragma unroll
    for (int i = 0; i < 32; i += 8) {
        __builtin_memcpy(b.qs + i, data + row*chunk + quant_offset(col, i), 8);
    }
}

void unpack(const ggml_tensor * w, void * dst, cudaStream_t stream) {
    GGML_ASSERT(packed(w) && eligible(w) && w->data != dst);
    if (ggml_kperf_trace(GGML_KPERF_QWEN4_GDN_Q8)) {
        GGML_LOG_INFO("QWEN4_Q8_UNPACK k=%lld n=%lld\n", (long long) w->ne[0], (long long) w->ne[1]);
    }
    const int k = w->ne[0], n = w->ne[1];
    restore<<<n, blocks, 0, stream>>>((const char *) w->data, (block_q8_0 *) dst, k, n);
    CUDA_CHECK(cudaGetLastError());
}

// The original stays readable until the dictionary fits and every block has passed verification.
static bool convert(const ggml_tensor * w, char * tmp, cudaStream_t stream, bool * test_mismatch = nullptr) {
    GGML_ASSERT(w->extra == &allocated && eligible(w) && tmp != w->data);
    const int k = w->ne[0], n = w->ne[1];
    const auto * src = (const block_q8_0 *) w->data;
    auto * slots = (unsigned *) tmp;
    auto * index = (codes *) (tmp + k*n);
    auto * dict = (uint16_t *) (index + n);
    auto * status = (unsigned *) (tmp + bytes(k, n));
    const auto read = [&]() {
        unsigned value;
        CUDA_CHECK(cudaMemcpyAsync(&value, status, sizeof(value), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        return value;
    };
    GGML_ASSERT(k*n >= int(65536*sizeof(unsigned)) && n%4 == 0);
    CUDA_CHECK(cudaMemsetAsync(slots, 0, 65536*sizeof(unsigned), stream));
    CUDA_CHECK(cudaMemsetAsync(dict, 0, table_bytes, stream));
    CUDA_CHECK(cudaMemsetAsync(status, 0, sizeof(unsigned), stream));
    dictionary<<<n, blocks, 0, stream>>>(src, slots, dict, status);
    CUDA_CHECK(cudaGetLastError());
    if (read() > capacity) {
        return false;
    }
    encode<<<n/4, 32, 0, stream>>>(src, slots, index, dict + capacity, n);
    CUDA_CHECK(cudaGetLastError());
    interleave<<<n, 32, 0, stream>>>(src, tmp);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemsetAsync(status, 0, sizeof(unsigned), stream));
    if (test_mismatch) {
        uint8_t first;
        CUDA_CHECK(cudaMemcpyAsync(&first, tmp, 1, cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        first ^= 1;
        CUDA_CHECK(cudaMemcpyAsync(tmp, &first, 1, cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }
    verify<<<n, blocks, 0, stream>>>(src, tmp, k, n, status);
    CUDA_CHECK(cudaGetLastError());
    if (test_mismatch) {
        *test_mismatch = read() != 0;
        return false;
    }
    if (read()) {
        GGML_LOG_ERROR("%s: shared Q8 layout failed verification, keeping original\n", __func__);
        return false;
    }
    CUDA_CHECK(cudaMemcpyAsync(w->data, tmp, bytes(k, n), cudaMemcpyDeviceToDevice, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    return true;
}

} // namespace qwen4_q8
