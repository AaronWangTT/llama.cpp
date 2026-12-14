#pragma once

#include "common.cuh"

#if defined(GGML_USE_HIP) && defined(GGML_HIP_GFX1103_FAST)
// The two WMMA instructions of gfx11 as the kernels of this backend use them, on n tiles of 16 x 16, for the device test
// hip-wmma-facts (no graph uses this):
//   WMMA_FACTS_F32: D = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(A, B, C), C and D f32;
//   WMMA_FACTS_F16: __builtin_amdgcn_wmma_f16_16x16x16_f16_tied_w32 with opsel 0 and then opsel 1 on the same accumulator (the
//                   pattern of mma.cuh), C f16 in both halves; D holds the low half | the high half << 16 of each value.
// D[m][n] = sum over k of A[m][k] B[n][k] + C[m][n]. Per tile: A and B 256 halves (A row m and B column n each 16 consecutive k), C and
// D 256 values of row m at 16 m + n.
enum wmma_facts_path {
    WMMA_FACTS_F32 = 0,
    WMMA_FACTS_F16 = 1,
};

// nullptr after the launch on the stream, else why nothing was launched: an unknown path, n_tiles outside [1, 2^20], a device that does
// not run wave32, a null pointer or one that is not aligned for its loads. The caller passes device buffers of these extents on the
// stream's device, D not overlapping an input.
const char * ggml_cuda_wmma_facts(int path, int64_t n_tiles, const uint16_t * A, const uint16_t * B, const void * C, void * D,
        cudaStream_t stream);
#endif // defined(GGML_USE_HIP) && defined(GGML_HIP_GFX1103_FAST)
