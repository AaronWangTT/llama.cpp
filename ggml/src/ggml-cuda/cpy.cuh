#include "common.cuh"

#define CUDA_CPY_BLOCK_SIZE 64

void ggml_cuda_cpy(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, ggml_tensor * src1);

// cudaMemcpy2DAsync from device to device memory; on HIP a stream capture records a copy kernel instead (see cpy.cu)
// the rows (height rows of width bytes at the pitches) must lie inside their allocations, and source and destination must not overlap
void ggml_cuda_memcpy_2d_d2d(void * dst, size_t dpitch, const void * src, size_t spitch, size_t width, size_t height, cudaStream_t stream);

void ggml_cuda_dup(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
