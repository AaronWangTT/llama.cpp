#include "mmq.cuh"
#include "mmq-kquant-xs.cuh"

#if defined(GGML_USE_HIP) && defined(GGML_HIP_GFX1103_FAST)
// hip.mmq_kquant_xs: the kernels of mmq-kquant-xs.cuh are compiled here, not in mmq.cu (the code of a kernel depends on its translation unit)

template <ggml_type type, int nw, int jw, bool e2, bool sk, bool upq8 = false>
static void mmq_kquant_xs_launch(const char * x, const int * y, void * dst, const int nrows, const int stride_row_x, const int ncols,
        const int stride_col_dst, const int nkb, const int G, cudaStream_t stream, const float * gate = nullptr, const bool d4 = false) {
    constexpr int J = nw*jw;
    const int ntj = (ncols + J - 1) / J;
    const int g   = G > 0 ? G : ntj;
    const dim3 block_nums(g, nrows / mmq_kquant_xs_I, (ntj + g - 1) / g);
    const dim3 block_dims(32, nw, 1);
    const size_t nbytes_shared = 2*mmq_kquant_xs_stage_ints<type, e2>()*sizeof(int);
    mmq_kquant_xs<type, nw, jw, e2, sk, upq8><<<block_nums, block_dims, nbytes_shared, stream>>>(x, y, dst, stride_row_x, ncols, stride_col_dst, nkb, ntj, gate, d4);
}

void ggml_cuda_mmq_kquant_xs(const ggml_type type, const char * x, const int * y, void * dst, const int64_t nrows, const int64_t stride_row_x,
        const int64_t ncols, const int64_t stride_col_dst, const int64_t nkb, cudaStream_t stream, const float * gate, const bool d4) {
    const mmq_kquant_xs_tiling t = mmq_kquant_xs_get_tiling(ncols);
    if (gate != nullptr) {
        GGML_ASSERT(type == GGML_TYPE_Q4_K && ncols % t.J == 0 && stride_col_dst == nrows);
        if (t.J == 64) {
            mmq_kquant_xs_launch<GGML_TYPE_Q4_K, 4, 16, false, false, true>(x, y, dst, nrows, stride_row_x, ncols, stride_col_dst, nkb, t.G, stream, gate, d4);
        } else {
            mmq_kquant_xs_launch<GGML_TYPE_Q4_K, 4, 32, false, false, true>(x, y, dst, nrows, stride_row_x, ncols, stride_col_dst, nkb, t.G, stream, gate, d4);
        }
        return;
    }
    switch (type) {
        case GGML_TYPE_Q4_K:
            // 64 columns: 4 warps of 16, the warps past the last column skip their products; 128 columns: 4 warps of 32
            if (t.J == 64) {
                mmq_kquant_xs_launch<GGML_TYPE_Q4_K, 4, 16, false, true>(x, y, dst, nrows, stride_row_x, ncols, stride_col_dst, nkb, t.G, stream);
            } else {
                mmq_kquant_xs_launch<GGML_TYPE_Q4_K, 4, 32, false, false>(x, y, dst, nrows, stride_row_x, ncols, stride_col_dst, nkb, t.G, stream);
            }
            break;
        case GGML_TYPE_Q5_K:
            // as Q4_K, but 128 columns with 8 warps of 16 (4 warps of 32 spill)
            if (t.J == 64) {
                mmq_kquant_xs_launch<GGML_TYPE_Q5_K, 4, 16, false, true>(x, y, dst, nrows, stride_row_x, ncols, stride_col_dst, nkb, t.G, stream);
            } else {
                mmq_kquant_xs_launch<GGML_TYPE_Q5_K, 8, 16, false, false>(x, y, dst, nrows, stride_row_x, ncols, stride_col_dst, nkb, t.G, stream);
            }
            break;
        case GGML_TYPE_Q6_K:
            // 128 columns: 4 warps of 32 with the biased accumulator; 64 columns: 4 warps of 16 with float(C)*s
            if (t.J == 64) {
                mmq_kquant_xs_launch<GGML_TYPE_Q6_K, 4, 16, false, false>(x, y, dst, nrows, stride_row_x, ncols, stride_col_dst, nkb, t.G, stream);
            } else {
                mmq_kquant_xs_launch<GGML_TYPE_Q6_K, 4, 32, true, false>(x, y, dst, nrows, stride_row_x, ncols, stride_col_dst, nkb, t.G, stream);
            }
            break;
        default:
            GGML_ABORT("fatal error");
    }
}
#endif // defined(GGML_USE_HIP) && defined(GGML_HIP_GFX1103_FAST)
