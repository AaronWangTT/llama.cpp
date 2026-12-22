#pragma once

#include "common.cuh"

#if defined(GGML_USE_HIP) && defined(GGML_HIP_GFX1103_FAST)
// hip.topk_rows: select in one kernel per batch, or in two for long rows.
// Returns false (nothing launched) when the entry is off or the shape, the device or the layout is outside its guards.
bool ggml_cuda_top_k_rows(ggml_backend_cuda_context & ctx, const float * src, int * dst, int64_t ncols, int64_t nrows, int64_t k);
#endif
