#include "reduce_rows.cuh"
#include "sumrows.cuh"

#ifdef GGML_HIP_GFX1103_FAST
#include "ggml-q35moe-ffn.h"
#endif

int ggml_cuda_sum_rows_block_size(const int64_t ncols, const int64_t nrows, const int nsm, const bool fixed_order) {
    if (!fixed_order && (nrows / nsm) < 2) {
        // Increase num threads to 512 for small nrows to better hide the latency
        return 512;
    }
    // Enough active SMs to hide latency, use smaller blocks to allow better scheduling
    return ncols < 1024 ? 32 : 128;
}

void sum_rows_f32_cuda(const float * x, float * dst, const int ncols, const int nrows, cudaStream_t stream, const bool fixed_order) {
    const int  id  = ggml_cuda_get_device();
    const int  nsm = ggml_cuda_info().devices[id].nsm;
    const dim3 block_nums(nrows, 1, 1);
    const dim3 block_dims(ggml_cuda_sum_rows_block_size(ncols, nrows, nsm, fixed_order), 1, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(block_nums, block_dims, 0, stream);
    ggml_cuda_kernel_launch(reduce_rows_f32</*norm=*/false>, launch_params, x, dst, ncols);
}

void ggml_cuda_op_sum_rows(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const float * src0_d = (const float *)src0->data;
    float * dst_d = (float *)dst->data;
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_F32);
    GGML_ASSERT(ggml_is_contiguous_rows(src0));

    const int64_t ncols = src0->ne[0];
    const int64_t nrows = ggml_nrows(src0);

#ifdef GGML_HIP_GFX1103_FAST
    const bool fixed_order = ggml_q35moe_fixed_order(dst);
#else
    const bool fixed_order = false; // other builds keep the stock rule for a marked node too
#endif

    if (ggml_is_contiguous(src0)) {
        sum_rows_f32_cuda(src0_d, dst_d, ncols, nrows, stream, fixed_order);
        return;
    }

    const dim3 block_nums(nrows, 1, 1);

    const int id  = ggml_cuda_get_device();
    const int nsm = ggml_cuda_info().devices[id].nsm;
    const dim3 block_dims(ggml_cuda_sum_rows_block_size(ncols, nrows, nsm, fixed_order), 1, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(block_nums, block_dims, 0, stream);
    const char * src0_d_bytes = (const char *) src0->data;
    ggml_cuda_kernel_launch(reduce_rows_f32_strided</*norm=*/false>, launch_params, src0_d_bytes, dst_d, ncols,
            src0->ne[1], src0->ne[2], src0->nb[1], src0->nb[2], src0->nb[3]);
}
