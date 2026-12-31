#include "common.cuh"

#define MMVQ_MAX_BATCH_SIZE 8 // Max. batch size for which to use MMVQ kernels.

bool ggml_cuda_should_use_mmvq(enum ggml_type type, int cc, int64_t ne11);

#if defined(GGML_USE_HIP) && defined(GGML_HIP_GFX1103_FAST)
// The caller verified the single-use REPEAT -> CONCAT -> VIEW chain of the marked EH projection.
bool ggml_cuda_mmvq_eh_split(ggml_backend_cuda_context & ctx, const ggml_tensor * e, const ggml_tensor * h, ggml_tensor * dst);

// A packed weight must not reach ordinary MMVQ on a refusal. The caller supplies canonical data instead.
bool ggml_cuda_mmvq_packed_supported(int device, const ggml_tensor * w, const ggml_tensor * x, const ggml_tensor * dst,
        const ggml_tensor * ids = nullptr, const ggml_cuda_mm_fusion_args_host * fusion = nullptr);
#endif

// Returns the maximum batch size for which MMVQ should be used for MUL_MAT_ID,
// based on the quantization type and GPU architecture (compute capability).
int get_mmvq_mmid_max_batch(ggml_type type, int cc);

void ggml_cuda_mul_mat_vec_q(ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst, const ggml_cuda_mm_fusion_args_host * fusion = nullptr);

// n_w weight matrices times the same F32 vector: src1 is quantized once, the rows of w[j] follow those of w[j - 1] in dst.
// Each product is the one of ggml_cuda_mul_mat_vec_q.
void ggml_cuda_mul_mat_vec_q_shared(ggml_backend_cuda_context & ctx,
    const ggml_tensor * const * w, int n_w, const ggml_tensor * src1, float * dst);

// qwen35moe.mvsharen: n_w Q8_0 matrices times the same 2 to 8 F32 columns (6 to 8: qwen35moe.mv8), src1 is quantized once and one launch takes the rows of all matrices.
// dst holds the [ne01 of w[j], ncols] result of w[j] after that of w[j - 1]. Each row is the product of the one-warp block of mul_mat_vec_q.
// n_w <= 4, Q8_0 only, gfx1103 (one warp and one row per block of mul_mat_vec_q for 2 to 8 columns).
void ggml_cuda_mul_mat_vec_q_stack(ggml_backend_cuda_context & ctx,
    const ggml_tensor * const * w, int n_w, const ggml_tensor * src1, float * dst);

void ggml_cuda_op_mul_mat_vec_q(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst, const char * src0_dd_i, const float * src1_ddf_i,
    const char * src1_ddq_i, float * dst_dd_i, const int64_t row_low, const int64_t row_high, const int64_t src1_ncols,
    const int64_t src1_padded_row_size, cudaStream_t stream);
