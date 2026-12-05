#pragma once

#include "common.cuh"

void ggml_cuda_op_top_k(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// Run the exact radix top-k kernel on contiguous F32 [ncols, nrows] -> I32 [k, nrows]
// and optionally emit each row's ordered uint32_t selection threshold (state.prefix) into out_thresholds[nrows].
void ggml_cuda_top_k_radix_with_threshold(
        ggml_cuda_pool & pool,
        const float * src,
        int * dst,
        uint32_t * out_thresholds,
        int ncols,
        int64_t nrows,
        int k,
        cudaStream_t stream);
