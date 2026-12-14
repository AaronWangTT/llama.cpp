#pragma once

#include "common.cuh"
#include "qwen4-qsa-tok-fy-limits.h"

#if defined(GGML_USE_HIP) && defined(GGML_HIP_GFX1103_FAST)
// The Y forms of the per-token attention F (qwen4-qsa-tok-fy-limits.h) with the list rules of qwen4-qsa-tok-f.cuh: each list entry on
// its own, an entry that is not a cell in [0, n_kv) loads nothing (+0 K halves and V words; its S is +0 and takes softmax mass, as in
// Om); H1 padding: a padding slot of the last step loads rows[0] of the token's own list when it is a cell, ANDed to +0 before use, else
// nothing. Only the first qwen4_qsa_tok_f_len(n_t, n_pack) entries of a list are read, and only the S steps written for them; an empty
// list (n_t <= 0) reads no entry, S or K / V and gives NaN.
// Inputs: q F32 [256, 16, n_tok] (contiguous), K and V of n_kv cells of cell_bytes bytes (2 KV heads of row_bytes, Q8_0 or F16),
// rows I32 [n_pack, n_tok], n_t I32 [n_tok]. Work: sbuf F32 [qwen4_qsa_tok_fy_sbuf_floats(s, form)] (36 MiB at 256 tokens and n_pack 2304).
// Output: out F32 [256, 16, n_tok].
// nullptr after the launches on the stream (nothing is launched for 0 tokens); else why nothing was launched (outputs untouched):
// qwen4_qsa_tok_fy_refusal, a device that does not run wave32, a null pointer or a pointer that is not aligned for its loads. The
// caller passes device buffers of these extents on the stream's device, sbuf, out and wit not overlapping each other or an input;
// nothing here can check that for raw pointers. wit: nullptr, or (test only) int32 words of qwen4_qsa_tok_fy_wit_words(s), set by the caller:
// the witness instances of the kernels run and record their K / V row loads and their identity (qwen4-qsa-tok-fy-limits.h).
const char * qwen4_qsa_tok_fy(int form, const qwen4_qsa_tok_f_shape & s, const float * q, const uint8_t * K, const uint8_t * V,
        const int32_t * rows, const int32_t * n_t, float * sbuf, float * out, float scale, cudaStream_t stream, int32_t * wit);
#endif // defined(GGML_USE_HIP) && defined(GGML_HIP_GFX1103_FAST)
