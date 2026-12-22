#pragma once

// Included after the device buffer type is known. A reservation does not change the format of an upload.
static bool ggml_cuda_q8_reserve(ggml_backend_buffer_type_t buft, ggml_tensor * w) {
    if (!buft || !ggml_backend_buft_is_cuda(buft) || !qwen4_q8::eligible(w) || w->buffer || w->data || w->extra) {
        return false;
    }
    if (!ggml_kperf_on_for(GGML_KPERF_QWEN4_GDN_Q8, "qwen4exp")) {
        return false;
    }
    const int device = ((ggml_backend_cuda_buffer_type_context *) buft->context)->device;
    const auto & dev = ggml_cuda_info().devices[device];
    if (dev.cc != GGML_CUDA_CC_OFFSET_AMD + 0x1103 || dev.warp_size != 32 || buft != ggml_backend_cuda_buffer_type(device)) {
        return false;
    }
    w->extra = &qwen4_q8::requested;
    return true;
}

static ggml_backend_cuda_buffer_context * ggml_cuda_q8_grant(ggml_tensor * w) {
    if (!qwen4_q8::eligible(w) || w->extra != &qwen4_q8::allocated || !w->buffer || !w->data ||
            !ggml_backend_buffer_is_cuda(w->buffer) || ggml_backend_buffer_get_usage(w->buffer) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
        return nullptr;
    }
    auto * ctx = (ggml_backend_cuda_buffer_context *) w->buffer->context;
    const auto grant = ctx->q8_grants.find(w->data);
    if (grant == ctx->q8_grants.end() || grant->second.first != w || grant->second.second != qwen4_q8::allocation(w)) {
        return nullptr;
    }
    return ctx;
}

// Weights in one group belong to one device and have already received their final writes.
// The scratch allocation is shared across the group and never captured by a graph.
static size_t ggml_cuda_q8_prepare_group(ggml_tensor * const * weights, size_t count, size_t * sizes, bool * test_mismatch = nullptr) {
    int device = -1;
    size_t largest = 0;
    for (size_t i = 0; i < count; ++i) {
        sizes[i] = 0;
        const auto * ctx = ggml_cuda_q8_grant(weights[i]);
        if (!ctx) {
            continue;
        }
        if (device < 0) {
            device = ctx->device;
        }
        if (ctx->device == device) {
            largest = std::max(largest, qwen4_q8::allocation(weights[i]));
        }
    }
    if (!largest) {
        return 0;
    }
    const int previous = ggml_cuda_get_device();
    ggml_cuda_set_device(device);
    // Upload can be asynchronous on a different stream. Never convert during upload or graph capture.
    CUDA_CHECK(cudaDeviceSynchronize());
    void * tmp = nullptr;
    const cudaError_t err = ggml_cuda_device_malloc(&tmp, largest + sizeof(unsigned), device);
    if (err == cudaErrorMemoryAllocation) {
        (void) cudaGetLastError();
        CUDA_CHECK(cudaSetDevice(previous));
        return 0;
    }
    CUDA_CHECK(err);
    size_t used = 0;
    for (size_t i = 0; i < count; ++i) {
        auto * w = weights[i];
        auto * ctx = ggml_cuda_q8_grant(w);
        if (!ctx || ctx->device != device || !qwen4_q8::convert(w, (char *) tmp, cudaStreamPerThread, test_mismatch)) {
            continue;
        }
        w->extra = &qwen4_q8::active;
        ctx->has_q8_layout = true;
        sizes[i] = qwen4_q8::allocation(w);
        used += sizes[i];
    }
    if (used) {
        ggml_cuda_layout_changed(device);
    }
    CUDA_CHECK(cudaFree(tmp));
    CUDA_CHECK(cudaSetDevice(previous));
    return used;
}

static size_t ggml_cuda_q8_prepare_many(ggml_tensor * const * weights, size_t count, size_t * sizes) {
    return ggml_cuda_q8_prepare_group(weights, count, sizes);
}

// Negative device check: corrupt only the temporary. This entry point never publishes a layout.
static bool ggml_cuda_q8_test_verify_failure(ggml_tensor * w) {
    size_t size;
    bool mismatch = false;
    ggml_cuda_q8_prepare_group(&w, 1, &size, &mismatch);
    return mismatch && size == 0;
}
