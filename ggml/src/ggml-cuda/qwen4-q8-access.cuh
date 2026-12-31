#pragma once

namespace qwen4_resident {

static const ggml_tensor * owner(const ggml_tensor * w) {
    if (const auto * q6 = qwen4_q6::owner(w)) {
        return q6;
    }
    return qwen4_q8::owner(w);
}

static void unpack(const ggml_tensor * w, void * dst, cudaStream_t stream) {
    if (qwen4_q6::packed(w)) {
        qwen4_q6::unpack(w, dst, stream);
    } else {
        qwen4_q8::unpack(w, dst, stream);
    }
}

// External transfers use the logical GGUF bytes. Only cold accessors need a temporary.
struct canonical_copy {
    cudaStream_t stream;
    void * data = nullptr;

    canonical_copy(const ggml_tensor * w, cudaStream_t stream) : stream(stream) {
        const auto * ctx = (const ggml_backend_cuda_buffer_context *) w->buffer->context;
        CUDA_CHECK(ggml_cuda_device_malloc(&data, ggml_nbytes(w), ctx->device));
        unpack(w, data, stream);
    }

    canonical_copy(const canonical_copy &) = delete;
    canonical_copy & operator=(const canonical_copy &) = delete;

    ~canonical_copy() {
        CUDA_CHECK(cudaStreamSynchronize(stream));
        CUDA_CHECK(cudaFree(data));
    }
};

static bool read_canonical(const ggml_tensor * tensor, void * output, size_t offset, size_t size, size_t rows,
                           size_t stride_tensor, size_t stride_data, cudaStream_t stream) {
    const ggml_tensor * w = owner(tensor);
    if (!w) {
        return false;
    }
    const size_t total = ggml_nbytes(w);
    const size_t start = (uintptr_t) tensor->data - (uintptr_t) w->data;
    GGML_ASSERT(start <= total && offset <= total - start && size <= total - start - offset);
    GGML_ASSERT(rows < 2 || stride_tensor <= (total - start - offset - size)/(rows - 1));
    canonical_copy copy(w, stream);
    for (size_t i = 0; i < rows; ++i) {
        CUDA_CHECK(cudaMemcpyAsync((char *) output + i*stride_data, (const char *) copy.data + start + offset + i*stride_tensor,
                size, cudaMemcpyDeviceToHost, stream));
    }
    return true;
}

// As for a standard weight write, no other stream may still be using the tensor.
static void before_write(ggml_tensor * tensor, cudaStream_t stream) {
    const auto * w = owner(tensor);
    if (!w) {
        return;
    }
    auto * ctx = (ggml_backend_cuda_buffer_context *) w->buffer->context;
    {
        canonical_copy copy(w, stream);
        CUDA_CHECK(cudaMemcpyAsync(w->data, copy.data, ggml_nbytes(w), cudaMemcpyDeviceToDevice, stream));
    }
    if (w->type == GGML_TYPE_Q6_K) {
        ctx->q6_grants.erase((uintptr_t) w->data);
        q6_packed_weights[ctx->device].fetch_sub(1, std::memory_order_relaxed);
    } else {
        ctx->q8_grants.erase(w->data);
        (tensor->view_src ? tensor->view_src : tensor)->extra = &qwen4_q8::retired;
        if (ggml_kperf_trace(GGML_KPERF_QWEN4_GDN_Q8)) {
            GGML_LOG_INFO("QWEN4_Q8_RETIRED k=%lld n=%lld\n", (long long) w->ne[0], (long long) w->ne[1]);
        }
    }
    ggml_cuda_layout_changed(ctx->device);
}

} // namespace qwen4_resident
