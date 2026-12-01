#pragma once

#include "common.cuh"
#include "ggml-backend.h"

bool ggml_cuda_get_tensor_n(int device,
        const ggml_tensor * const * tensors, void * const * data, const size_t * offsets,
        const size_t * sizes, size_t n_tensors);

bool ggml_cuda_set_tensor_n(int device,
        ggml_tensor * const * tensors, const void * const * data, const size_t * offsets,
        const size_t * sizes, size_t n_tensors);

// hip.inputs_n: copies the host inputs of a graph split (pinned host memory, src[i]->data) to their device copies (dst[i]) in one kernel on stream
// false when it does nothing (entry off, not gfx1103, a source that is not pinned host memory, a size of 0), then the caller copies each input
bool ggml_cuda_set_inputs_n(int device, cudaStream_t stream, const ggml_tensor * const * src, ggml_tensor * const * dst, int n);
