#pragma once

#include "mmq.cuh"

// Copied from q35moe-pfq8.cuh: keep the D4 stores and gated RMS arithmetic identical to the separate kernel.
// The 4 values of a thread as quantize_mmq_q8_1<MMQ_Q8_1_DS_LAYOUT_D4> stores them: 8 lanes share the scale of 32 values, all lanes of the warp take part.
static __device__ __forceinline__ void q35moe_pfq8_store(const float4 xi, block_q8_1_mmq * y, const int64_t ib, const int iqs) {
    float amax = fabsf(xi.x);
    amax = fmaxf(amax, fabsf(xi.y));
    amax = fmaxf(amax, fabsf(xi.z));
    amax = fmaxf(amax, fabsf(xi.w));

#pragma unroll
    for (int offset = 32/8; offset > 0; offset >>= 1) {
        amax = fmaxf(amax, __shfl_xor(amax, offset, WARP_SIZE));
    }

    const float d_inv = 127.0f / amax;
    char4 q;
    q.x = roundf(xi.x*d_inv);
    q.y = roundf(xi.y*d_inv);
    q.z = roundf(xi.z*d_inv);
    q.w = roundf(xi.w*d_inv);
    const float d = 1.0f / d_inv;

    char4 * yqs4 = (char4 *) y[ib].qs;
    yqs4[iqs/4] = q;
    if (iqs % 32 == 0) {
        y[ib].d4[iqs/32] = d;
    }
}

// q35moe_pfq8_gnorm with one warp per head row in the convolution ring.
template <bool use_sigmoid, bool early = false>
static __device__ __forceinline__ float4 q35moe_pfq8_gnorm_row(const float * xc, const float * zc, const float * mul,
        const int ncols, const int lane, const float eps, const float4 preloaded = {}) {
    const float4 * x4   = (const float4 *) xc;
    const float4 * mul4 = (const float4 *) mul;

    float4 xs[1];
    float  tmp = 0.0f;

#pragma unroll
    for (int k = 0; k < 1; k++) {
        const int i = lane + k*WARP_SIZE;
        if (i < ncols/4) {
            xs[k] = x4[i];
            tmp += xs[k].x*xs[k].x + xs[k].y*xs[k].y + xs[k].z*xs[k].z + xs[k].w*xs[k].w;
        }
    }
    tmp = block_reduce<block_reduce_method::SUM, WARP_SIZE>(tmp, (float *) nullptr);
    const float scale = rsqrtf(tmp / ncols + eps);

    float4 r = make_float4(scale*xs[0].x, scale*xs[0].y, scale*xs[0].z, scale*xs[0].w);
    const float4 m = mul4[lane];
    r.x *= m.x;
    r.y *= m.y;
    r.z *= m.z;
    r.w *= m.w;

    const float4 g = early ? preloaded : ((const float4 *) zc)[lane];
    auto gate = [](const float v) {
        if constexpr (use_sigmoid) {
            return 1.0f / (1.0f + expf(-v));
        } else {
            return ggml_cuda_op_silu_single(v);
        }
    };
    float4 o;
    o.x = gate(g.x) * r.x;
    o.y = gate(g.y) * r.y;
    o.z = gate(g.z) * r.z;
    o.w = gate(g.w) * r.w;
    return o;
}
