#pragma once

#include "common.cuh"
#include "qwen4-qsa-tok-limits.h"

#if defined(GGML_USE_HIP) && defined(GGML_HIP_GFX1103_FAST)
// Om and Form S of the per-token attention F (qwen4-qsa-tok-f.cuh), which no graph uses yet.
//   QWEN4_QSA_TOK_FORM_OM: the oracle, one wave per (token, KV head), the operands from global memory (tests).
//   QWEN4_QSA_TOK_FORM_SM: Form S, one block of 8 waves per (token, KV head), the steps staged in LDS, H1 padding.
// Both read an own list by the rules of qwen4-qsa-tok-f.cuh: the first n = qwen4_qsa_tok_f_len(n_t, n_pack) entries; an entry is an
// address only when it is a cell in [0, n_kv), else its K halves and V words are +0 and its score (+0) is NOT masked; the entries >= n
// are padding (score -inf). That is Om's definition; Form S computes the same operations on the same halves. An empty list gives NaN
// in every value of the token. A list with an entry that is not a cell is a list fault: the caller fails the call and uses no output,
// and on such a list the other forms of F need not give Om's values.
// Inputs: q F32 [256, 16, n_tok] (contiguous), K and V of n_kv cells of cell_bytes bytes (2 KV heads of row_bytes, Q8_0 or F16),
// rows I32 [n_pack, n_tok], n_t I32 [n_tok]. Output: out F32 [256, 16, n_tok].
// nullptr after the launch on the stream (nothing is launched for 0 tokens); else why nothing was launched (out untouched):
// qwen4_qsa_tok_f_refusal, a device that does not run wave32, a null pointer or a pointer that is not aligned for its loads. The caller
// passes device buffers of these extents on the stream's device, out not overlapping an input.
const char * qwen4_qsa_tok_fs(int form, const qwen4_qsa_tok_f_shape & s, const float * q, const uint8_t * K, const uint8_t * V,
        const int32_t * rows, const int32_t * n_t, float * out, float scale, cudaStream_t stream);
#endif // defined(GGML_USE_HIP) && defined(GGML_HIP_GFX1103_FAST)
