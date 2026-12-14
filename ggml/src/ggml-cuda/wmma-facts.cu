#include "wmma-facts.cuh"

#if defined(GGML_USE_HIP) && defined(GGML_HIP_GFX1103_FAST)
typedef _Float16 wmma_facts_h16 __attribute__((ext_vector_type(16)));
typedef float    wmma_facts_f8  __attribute__((ext_vector_type(8)));

// one wave per tile, block (32, 4). Lane l takes A row l % 16 and B column l % 16 (all 16 k, in both half-waves); element (m, n) of C
// and D is value v = m / 2 of lane 16 (m % 2) + n.
template <int PATH>
static __global__ __launch_bounds__(128) void wmma_facts_tiles(const int n_tiles, const uint16_t * __restrict__ A,
        const uint16_t * __restrict__ B, const void * __restrict__ C, void * __restrict__ D) {
    const int t = blockIdx.x * 4 + threadIdx.y;
    if (t >= n_tiles) {
        return; // the same for the whole wave
    }
    const int l = threadIdx.x, r = l % 16, hi = l / 16;
    const size_t base = size_t(t) * 256;
    wmma_facts_h16 a;
    wmma_facts_h16 b;
#pragma unroll
    for (int k = 0; k < 16; ++k) {
        a[k] = __builtin_bit_cast(_Float16, A[base + 16 * r + k]);
        b[k] = __builtin_bit_cast(_Float16, B[base + 16 * r + k]);
    }
    if constexpr (PATH == WMMA_FACTS_F32) {
        const float * c = (const float *) C;
        wmma_facts_f8 acc;
#pragma unroll
        for (int v = 0; v < 8; ++v) {
            acc[v] = c[base + 16 * (2 * v + hi) + r];
        }
        acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, acc);
        float * d = (float *) D;
#pragma unroll
        for (int v = 0; v < 8; ++v) {
            d[base + 16 * (2 * v + hi) + r] = acc[v];
        }
    } else {
        const uint16_t * c = (const uint16_t *) C;
        wmma_facts_h16 acc;
#pragma unroll
        for (int v = 0; v < 8; ++v) {
            const _Float16 x = __builtin_bit_cast(_Float16, c[base + 16 * (2 * v + hi) + r]);
            acc[2 * v + 0] = x;
            acc[2 * v + 1] = x;
        }
        // the tied builtin, as mma.cuh: D is C, so the half that an opsel does not write keeps C
        acc = __builtin_amdgcn_wmma_f16_16x16x16_f16_tied_w32(a, b, acc, false);
        acc = __builtin_amdgcn_wmma_f16_16x16x16_f16_tied_w32(a, b, acc, true);
        uint32_t * d = (uint32_t *) D;
#pragma unroll
        for (int v = 0; v < 8; ++v) {
            // copies first: a bit_cast of a vector element lvalue reads element 0 with this compiler
            const _Float16 x0 = acc[2 * v + 0];
            const _Float16 x1 = acc[2 * v + 1];
            const uint32_t lo = __builtin_bit_cast(uint16_t, x0);
            const uint32_t hv = __builtin_bit_cast(uint16_t, x1);
            d[base + 16 * (2 * v + hi) + r] = lo | (hv << 16);
        }
    }
}

const char * ggml_cuda_wmma_facts(int path, int64_t n_tiles, const uint16_t * A, const uint16_t * B, const void * C, void * D,
        cudaStream_t stream) {
    if (path != WMMA_FACTS_F32 && path != WMMA_FACTS_F16) {
        return "unknown path";
    }
    if (n_tiles < 1 || n_tiles > (1 << 20)) {
        return "n_tiles outside [1, 2^20]";
    }
    if (ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size != 32) {
        return "the device does not run wave32";
    }
    if (A == nullptr || B == nullptr || C == nullptr || D == nullptr) {
        return "a null pointer";
    }
    if ((uintptr_t) A % 2 != 0 || (uintptr_t) B % 2 != 0 || (uintptr_t) C % 4 != 0 || (uintptr_t) D % 4 != 0) {
        return "a pointer that is not aligned for its loads";
    }
    const int n = (int) n_tiles;
    const dim3 grid((n + 3) / 4), block(32, 4);
    if (path == WMMA_FACTS_F32) {
        wmma_facts_tiles<WMMA_FACTS_F32><<<grid, block, 0, stream>>>(n, A, B, C, D);
    } else {
        wmma_facts_tiles<WMMA_FACTS_F16><<<grid, block, 0, stream>>>(n, A, B, C, D);
    }
    CUDA_CHECK(cudaGetLastError());
    return nullptr;
}
#endif // defined(GGML_USE_HIP) && defined(GGML_HIP_GFX1103_FAST)
