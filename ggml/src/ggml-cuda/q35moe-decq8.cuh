#pragma once

#include "common.cuh"
#include "ggml-kperf.h"

// qwen35moe.decq8: a vector product takes the Q8_1 copy that a decode producer wrote of its src1 (q35moe-lfuse.cuh) and does not quantize.
// The copy has the values, scales and layout of quantize_row_q8_1_cuda for a contiguous src1, including any zero padding.
// Row j starts at block j*ne10_padded/QK8_1. Only the node that the graph loop computes now may take it (not inside a fused op).
// Returns the copy, nullptr if the product quantizes src1 itself.
static const void * q35moe_decq8_take(ggml_backend_cuda_context & ctx, const ggml_tensor * src1, const int64_t ne10_padded) {
    ggml_cuda_decq8 & dq = ctx.decq8;
    if (!dq.valid || ctx.qshare.node == nullptr || ctx.curr_stream_no != 0 || !ggml_kperf_on(GGML_KPERF_QWEN35MOE_DECQ8)) {
        return nullptr;
    }
    if (src1->type != GGML_TYPE_F32 || (const char *) src1->data != dq.data || !ggml_is_contiguous(src1) || src1->ne[0] != dq.ne0 ||
            ne10_padded != GGML_PAD(dq.ne0, MATRIX_ROW_PADDING) || ggml_nrows(src1) != dq.nrows) {
        return nullptr;
    }
    dq.n_taken_graph++;
    dq.n_taken++;
    return dq.ptr;
}
