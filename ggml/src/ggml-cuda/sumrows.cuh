#include "common.cuh"

// threads per row of SUM_ROWS; fixed_order (a node with ggml_q35moe_mark_fixed_order) gives the same order for any row count
int ggml_cuda_sum_rows_block_size(int64_t ncols, int64_t nrows, int nsm, bool fixed_order);

void sum_rows_f32_cuda(const float * x, float * dst, const int ncols, const int nrows, cudaStream_t stream, bool fixed_order);
void ggml_cuda_op_sum_rows(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
