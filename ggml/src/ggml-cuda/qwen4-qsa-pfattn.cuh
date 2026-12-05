#pragma once

#include "common.cuh"

#if defined(GGML_USE_HIP) && defined(GGML_HIP_GFX1103_FAST)

int  ggml_cuda_fattn_mma_sparse_256_8x8_max_blocks(int device);
bool qwen4_qsa_pfattn_supported(int device, const ggml_tensor * dst);
void qwen4_qsa_pfattn_launch(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

#endif
