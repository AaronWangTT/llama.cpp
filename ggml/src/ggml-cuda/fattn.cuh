#include "common.cuh"

void ggml_cuda_flash_attn_ext(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

bool ggml_cuda_flash_attn_ext_supported(int device, const ggml_tensor * dst);

size_t ggml_cuda_flash_attn_ext_get_alloc_size(int device, const ggml_tensor * dst);

#ifdef GGML_USE_HIP
// hip.fasparse_dec for an op that builds the compacted K/V row list itself. dst is the sparse FLASH_ATTN_EXT op that the
// compaction would serve: its mask (src[3]) only gives the shape. _ok() is the eligibility of hip.fasparse_dec and gives n_pack.
// _run() takes rows [n_pack, n_seq], mask [n_pack, T, 1, n_seq] and KV_max [n_seq] (nullptr: scan the mask) and aborts on a refusal.
bool ggml_cuda_flash_attn_ext_hip_fasparse_dec_ok(int device, const ggml_tensor * dst, bool check_ptrs, int64_t * n_pack);
void ggml_cuda_flash_attn_ext_hip_fasparse_dec_run(
        ggml_backend_cuda_context & ctx, ggml_tensor * dst, int32_t * rows, half * mask, int64_t n_pack,
        const int * KV_max, const char * entry_name);
#endif // GGML_USE_HIP
