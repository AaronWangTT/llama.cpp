#pragma once

#include "ggml.h"

// Native gfx1103 build only. Causal convolution of the recurrent block for many tokens of one sequence in one op:
// out[c, t] = silu(sum_j x[t + j, c]*weight[j, c]), x = past followed by cur along the tokens. It replaces TRANSPOSE, CONCAT, SSM_CONV and SILU.
extern "C" {
GGML_API bool ggml_qwen35_convpf_enabled();
// qwen35.convpf_small: the qwen35 graph also takes the op for 3 to 31 tokens
GGML_API bool ggml_qwen35_convpf_small_enabled();
// qwen35moe.convpf: the same op in the qwen35moe graph
GGML_API bool ggml_q35moe_convpf_enabled();
// qwen35moe.convpfrs: qwen35moe.convpf also acts in a context that keeps rollback snapshots (n_rs_seq > 0)
GGML_API bool ggml_q35moe_convpfrs_enabled();
// cur: [n_channels, n_tokens] (rows may have a stride), past: [n_conv - 1, n_channels], weight: [n_conv, n_channels], all F32
GGML_API ggml_tensor * ggml_qwen35_try_convpf(ggml_context * ctx, ggml_tensor * cur, ggml_tensor * past, ggml_tensor * weight);
GGML_API bool ggml_qwen35_is_convpf(const ggml_tensor * op);
// qwen35.convl2, qwen35moe.convl2: the same op that also runs the L2 norms of q and k (build_gdn_l2_norm: RMS_NORM with eps, SCALE with scale)
// on its first n_norm channels (heads of 128) and writes their results in place of the conv output of these channels. A graph asks for it only
// where no eval callback can read the nodes of the norms. model: ggml_qwen35_convl2_model_*; nullptr if the entry of the model is off.
GGML_API bool ggml_qwen35_convl2_enabled();
GGML_API bool ggml_q35moe_convl2_enabled();
GGML_API ggml_tensor * ggml_qwen35_try_convpf_l2(ggml_context * ctx, ggml_tensor * cur, ggml_tensor * past, ggml_tensor * weight, int64_t n_norm, float eps,
        float scale, int32_t model);
// qwen35.gdnpf_conv and qwen35moe.gdnpf_conv: the convl2 op and the delta net of a prompt batch of one sequence in one op (the conv of q, k and v and the L2 norms
// of q and k run in the staging of the delta net kernel). cur: the qkv rows before the conv [n_channels, n_tokens] (q and k of n_k_heads heads
// of 128, then v), past and weight as above, g and beta [1, H, n_tokens, 1], state [128, 128, H, 1]. The result has the layout of
// GGML_OP_GATED_DELTA_NET with one slot: [128*H, n_tokens + 128], the attention output, then the new state. nullptr if the entry is off.
GGML_API bool ggml_q35moe_gdnpf_conv_enabled();
GGML_API ggml_tensor * ggml_q35moe_try_gdnpf_conv(ggml_context * ctx, ggml_tensor * cur, ggml_tensor * past, ggml_tensor * weight, ggml_tensor * g,
        ggml_tensor * beta, ggml_tensor * state, int64_t n_k_heads, float eps, float scale);
GGML_API bool ggml_qwen35_gdnpf_conv_enabled();
GGML_API ggml_tensor * ggml_qwen35_try_gdnpf_conv(ggml_context * ctx, ggml_tensor * cur, ggml_tensor * past, ggml_tensor * weight, ggml_tensor * g,
        ggml_tensor * beta, ggml_tensor * state, int64_t n_k_heads, float eps, float scale);
GGML_API bool ggml_q35moe_is_gdnpf_conv(const ggml_tensor * op);
}

constexpr int ggml_qwen35_convpf_n_conv       = 4;
constexpr int ggml_qwen35_convpf_min_n_tokens = 32;
// the op itself takes from n_conv - 1 tokens: then the new conv state is the last tokens of cur
constexpr int ggml_qwen35_convpf_small_min_n_tokens = ggml_qwen35_convpf_n_conv - 1;
// op_params slots after ggml_custom_op_params
constexpr int     ggml_qwen35_convpf_slot_n_norm   = 8;
constexpr int     ggml_qwen35_convpf_slot_model    = 9;
constexpr int     ggml_qwen35_convpf_slot_eps      = 10;
constexpr int     ggml_qwen35_convpf_slot_scale    = 11;
constexpr int32_t ggml_qwen35_convl2_model_qwen35moe = 1;
constexpr int32_t ggml_qwen35_convl2_model_qwen35    = 2;
// op_params slots of the gdnpf_conv op after ggml_custom_op_params
constexpr int     ggml_q35moe_gdnpf_conv_slot_n_k_heads = 8;
constexpr int     ggml_q35moe_gdnpf_conv_slot_eps       = 9;
constexpr int     ggml_q35moe_gdnpf_conv_slot_scale     = 10;
constexpr int     ggml_q35moe_gdnpf_conv_slot_model     = 11; // ggml_qwen35_convl2_model_*
