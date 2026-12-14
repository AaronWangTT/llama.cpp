#pragma once

// the copy paths of ggml_cuda_cpy (cpy.cu) as host code without CUDA / HIP types, so that a CPU test (test-cuda-cpy-path) checks them

#include "ggml.h"

#include <cstddef>

// check if a same-type copy reduces to a 2D strided copy (height rows of width
// contiguous bytes), so it can use cudaMemcpy2DAsync instead of the scalar kernel
static inline bool ggml_cuda_cpy_as_memcpy_2d(const ggml_tensor * src0, const ggml_tensor * src1,
        size_t & width, size_t & height, size_t & spitch, size_t & dpitch) {
    // require matching shape: a reshaped copy maps elements by flat order, which the
    // prefix walk below does not handle
    if (src0->type != src1->type || !ggml_are_same_shape(src0, src1)) {
        return false;
    }

    // the walk below multiplies the size of one block by ne[0]: that is the row size only when a block holds one element
    if (ggml_blck_size(src0->type) != 1) {
        return false;
    }

    // grow the contiguous prefix block shared by both tensors
    size_t block_nb = ggml_element_size(src0);
    int d = 0;
    for (; d < GGML_MAX_DIMS; ++d) {
        if (src0->nb[d] != block_nb || src1->nb[d] != block_nb) {
            break;
        }
        block_nb *= src0->ne[d];
    }

    // d == 0: nothing contiguous; d == GGML_MAX_DIMS: fully contiguous (handled by memcpy)
    if (d == 0 || d == GGML_MAX_DIMS) {
        return false;
    }

    // dim d carries the rows; everything above it must be a single element
    for (int i = d + 1; i < GGML_MAX_DIMS; ++i) {
        if (src0->ne[i] != 1) {
            return false;
        }
    }

    width  = block_nb;
    height = src0->ne[d];
    spitch = src0->nb[d];
    dpitch = src1->nb[d];

    return spitch >= width && dpitch >= width;
}

// GGML_OP_DUP / GGML_OP_CONT: ggml_cuda_dup copies src0 to dst with ggml_cuda_cpy, which has a path when both tensors are contiguous,
// when the copy is one 2D copy, or when the type has a strided copy kernel; for any other pair it aborts
static inline bool ggml_cuda_dup_supported(const ggml_tensor * src0, const ggml_tensor * dst) {
    if (src0->type != dst->type) {
        return false;
    }
    if (ggml_is_contiguous(src0) && ggml_is_contiguous(dst)) {
        return true;
    }
    switch (src0->type) {
        case GGML_TYPE_F32:
        case GGML_TYPE_F16:
        case GGML_TYPE_BF16:
        case GGML_TYPE_F8_E4M3:
        case GGML_TYPE_I32:
        case GGML_TYPE_I16:
            return true;
        default:
            break;
    }
    size_t width, height, spitch, dpitch;
    return ggml_cuda_cpy_as_memcpy_2d(src0, dst, width, height, spitch, dpitch);
}
