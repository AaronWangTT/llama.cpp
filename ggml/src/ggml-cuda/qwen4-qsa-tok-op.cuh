#pragma once

#include "common.cuh"

#if defined(GGML_USE_HIP) && defined(GGML_HIP_GFX1103_FAST)
// qwen4.qsa_tok (ggml-qwen4-qsa.h): the own lists of the tokens (a builder of qwen4-qsa-tok.cuh from the picks, or the dz list of
// qwen4-qsa-tok-d0.cuh), then the form of the op params on them. supported: the entry is on, the device is gfx1103 with wave32 and
// qwen4_qsa_tok_op_refusal (qwen4-qsa-tok-op.h) takes the op.
bool qwen4_qsa_tok_supported(int device, const ggml_tensor * dst);
void qwen4_qsa_tok_launch(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
// qwen4.qsa_ws_alloc: bytes of the workspace behind the output of a qwen4.qsa_tok op with the flag on a gfx1103 wave32 device, else 0
size_t qwen4_qsa_tok_ws_size(int device, const ggml_tensor * dst);
#endif
