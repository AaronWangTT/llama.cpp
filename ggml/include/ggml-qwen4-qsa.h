#pragma once

#include "ggml.h"

// Native gfx1103 build only. Direct tile-sparse QSA prefill attention without materializing
// the [n_kv, n_tokens] F16 top_k_mask or converting quantized Q8_0 K/V to F16.
//
// Inputs (no NULL holes in src[]):
//   src[0] q         : F32  [DKQ, n_seq_tokens, n_head, n_stream]
//   src[1] k         : Q8_0 or F16 [DKQ, n_kv, n_head_kv, n_stream]
//   src[2] v         : same type as k [DV, n_kv, n_head_kv, n_stream]
//   src[3] pool_idxs : I32  [kpool, n_pool]
//   src[4] tail_idxs : I32  [n_tail, n_tokens]   (n_tokens == n_seq_tokens * n_stream)
//   src[5] top_k     : I32  [n_top_pool, n_tokens]
//   src[6] score     : F32  [n_pool, n_tokens]   (optional; omit when nullptr -> 6 sources)
// Output:
//   dst              : F32  [DV, n_head, n_seq_tokens, n_stream] (same layout as ggml_flash_attn_ext)
extern "C" {
GGML_API bool ggml_qwen4_qsa_pfattn_enabled();
GGML_API ggml_tensor * ggml_qwen4_try_qsa_pfattn(
        ggml_context * ctx,
        ggml_tensor  * q,
        ggml_tensor  * k,
        ggml_tensor  * v,
        ggml_tensor  * pool_idxs,
        ggml_tensor  * tail_idxs,
        ggml_tensor  * top_k,
        ggml_tensor  * score,
        int32_t        n_sel,
        float          scale);
GGML_API bool ggml_qwen4_is_qsa_pfattn(const ggml_tensor * op);
}

// op_params slots after ggml_custom_op_params (24 bytes on 64-bit -> slots 0..5, reserve 0..7)
constexpr int ggml_qwen4_qsa_pfattn_slot_n_sel = 8;
constexpr int ggml_qwen4_qsa_pfattn_slot_scale = 9;
