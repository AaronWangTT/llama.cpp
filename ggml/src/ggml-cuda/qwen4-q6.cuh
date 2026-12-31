#pragma once

#include "qwen4-q6-layout.h"
#include "vecdotq.cuh"

namespace qwen4_q6 {

static_assert(QK_K == 256 && QI6_K == 32 && QR6_K == 2 && VDR_Q6_K_Q8_1_MMVQ == 2 && QI8_1 == 8);
static_assert(sizeof(block_q6_K) == 210 && offsetof(block_q6_K, ql) == 0 && offsetof(block_q6_K, qh) == 128);
static_assert(offsetof(block_q6_K, scales) == 192 && offsetof(block_q6_K, d) == 208 && sizeof(half) == 2);
static_assert(panel_bytes == rows*sizeof(block_q6_K) && panel_bytes%16 == 0);

bool packed(const ggml_tensor * w);
void unpack(const ggml_tensor * w, void * dst, cudaStream_t stream);

// Keep the lane mapping and the arithmetic of vec_dot_q6_K_q8_1. Only the weight addresses differ.
static __device__ __forceinline__ float dot(const void * __restrict__ vx, const block_q8_1 * __restrict__ y,
                                           const int & kbx, const int & iqs) {
    const auto * base = (const char *) vx + panel(kbx);
    const int r = row(kbx);
    const int b = 4*(iqs/16) + (iqs%16)/8;
    const int shift = 2*(b%2);
    const auto * s = (const int8_t *) (base + scales + 16*r) + 8*(iqs/16) + (iqs%16)/4;
    int vl[2], vh[2], u[4];
    float d8[2];
    half delta;
    __builtin_memcpy(vl, base + ql + 128*r + 4*iqs, sizeof(vl));
    __builtin_memcpy(vh, base + qh + 64*r + 4*(8*(iqs/16) + iqs%8), sizeof(vh));
    __builtin_memcpy(&delta, base + d + 2*r, sizeof(delta));
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        vh[i] >>= shift;
        __builtin_memcpy(u + 2*i, y[b + 2*i].qs + 4*(iqs%8), sizeof(int2));
        d8[i] = __low2float(y[b + 2*i].ds);
    }
    return vec_dot_q6_K_q8_1_impl_mmvq(vl, vh, u, s, delta, d8);
}

} // namespace qwen4_q6
