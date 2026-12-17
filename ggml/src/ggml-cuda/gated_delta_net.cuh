#include "common.cuh"
#include "ggml.h"

// fused-kernel recurrent-state output; strides in elements (per-seq stride is always D, set in-kernel)
struct ggml_cuda_gated_delta_net_fused_cache {
    float * data;        // rollback slot 0
    int64_t slot_stride; // between rollback slots (0 when K==1)

    // rs_replay: the cpys of the k, v, g, beta inputs into the pending rows, null when not fused
    float * in_dst[4] = {};
    int64_t in_nb2[4] = {}; // token stride in elements
    int64_t in_nb3[4] = {}; // seq stride in elements
};

void ggml_cuda_op_gated_delta_net(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// same op, but writes the snapshot(s) into the cache instead of dst (see ggml_cuda_try_gdn_cache_fusion)
void ggml_cuda_op_gated_delta_net_fused_cache(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
                                              ggml_cuda_gated_delta_net_fused_cache cache);

// qwen35moe.gdnpf_conv: the custom op of ggml_q35moe_try_gdnpf_conv (gfx1103 builds with GGML_HIP_GFX1103_FAST only)
bool ggml_cuda_q35moe_gdnpf_conv_supported(int device, const ggml_tensor * op);
// state_dst: where the new state goes (the cache row of a fused cpy), nullptr: the tail of the op
void ggml_cuda_q35moe_gdnpf_conv(ggml_backend_cuda_context & ctx, ggml_tensor * op, float * state_dst = nullptr);

#if defined(GGML_USE_HIP) && defined(GGML_HIP_GFX1103_FAST)
struct block_q8_1_mmq;
// Packed QKVZ, one sequence, 16 key heads and 32 value heads. Writes the cache row and D4 blocks, not the F32 attention output.
void ggml_cuda_q35moe_gdnpf_ring(ggml_backend_cuda_context & ctx, ggml_tensor * op, float * state_dst,
        const ggml_tensor * z, const ggml_tensor * weight, block_q8_1_mmq * y, float eps);
#endif
