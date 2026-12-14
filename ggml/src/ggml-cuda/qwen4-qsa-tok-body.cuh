#pragma once

#include "common.cuh"
#include "qwen4-qsa-tok-body-limits.h"

#if defined(GGML_USE_HIP) && defined(GGML_HIP_GFX1103_FAST)
// The body forms w2qBm and pwBm of the per-token attention F (fcanon F v4) for the tokens of a prompt piece, Q8_0 K / V.
// Inputs: q F32 [256, 16, n_tok]; K and V: n_kv cells of cell_bytes, KV head h of a cell at h * row_bytes; rows I32 [n_pack, n_tok]
// (the own list of each token, as the builders of qwen4-qsa-tok.cuh write it) and n_t I32 [n_tok] (its length). Output: out F32
// [256, 16, n_tok]. A form reads the first qwen4_qsa_tok_f_len(n_t, n_pack) entries of a list and loads only the entries that are
// cells of [0, n_kv); any other entry has +0 halves in K and V. That only keeps the loads inside K and V: such an entry still takes
// part in the softmax (score +0), so a list fault must fail the call (the fault word of the builder). A token with an empty list gets
// NaN (O / rs_t with O = rs_t = +0).
// Returns nullptr after the launch on the stream (nothing is launched for 0 tokens), else why nothing was launched (out untouched):
// qwen4_qsa_tok_body_refusal, a device that does not run wave32 or has less shared memory per block than the form, a null pointer of a
// non-empty input or output, or q / out not 16-byte aligned or K / V / rows / n_t not 4-byte aligned. The caller passes device
// buffers of the shape's extents on the stream's device, out not overlapping an input.
// Test only: with wit (qwen4_qsa_tok_body_wit_words(s, f) int32 words on the device, 4-byte aligned, not overlapping another buffer) the same dispatch
// runs the WIT instances of the kernels, which also write the witness of qwen4-qsa-tok-body-limits.h.
const char * qwen4_qsa_tok_body(qwen4_qsa_tok_body_form f, const qwen4_qsa_tok_f_shape & s, const float * q, const uint8_t * k,
        const uint8_t * v, const int32_t * rows, const int32_t * n_t, float * out, float scale, cudaStream_t stream, int32_t * wit = nullptr);
#endif // defined(GGML_USE_HIP) && defined(GGML_HIP_GFX1103_FAST)
