#pragma once

#include "common.cuh"
#include "qwen4-qsa-tok.cuh"
#include "qwen4-qsa-tok-d0.h"

#if defined(GGML_USE_HIP) && defined(GGML_HIP_GFX1103_FAST)
// The dz list of each token (ROWS_ONLY): the members of every visible pool [p0, p0 + nv) of its pool range in pool order (members in
// member order), then its live tails from k = n_tail - 1 down to k = 0; no picks and no scores are read. It is the list of the own-list
// builders when every visible pool is picked: the same rows, n_t and fill. Faults: RANGE (the range is not in the pool table: the part
// in the table is listed; the cut keeps the reads inside the table, it does not show that the pools are the token's own), MEMBER (a
// member that is not a cell in [0, n_kv): left out), TAIL, EMPTY, ROWS (more than n_top visible pools: only the first n_top are
// listed). ROWS is an invariant fault: the class decision takes a ubatch as dz only when no row of it sees more than n_top pools (else
// the ubatch is scored), so ROWS means dz was dispatched where it must not be; the list it leaves must be neither published nor used for
// attention. A list never passes n_pack (the shape is refused if kpool*n_top + n_tail > n_pack).
// Inputs: pool_range I32 [2, n_tok] ({p0, nv}), pool_idxs I32 [kpool, n_pool], tail_idxs I32 [n_tail, n_tok]. Outputs: rows I32
// [n_pack, n_tok] (the list, then -1), n_t I32 [n_tok] (the list length), fault I32 [n_tok].
// nullptr after the launch on the stream (nothing is launched for 0 tokens); else why nothing was launched (outputs untouched):
// qwen4_qsa_tok_dz_refusal, a device that does not run wave32, a null pointer of a non-empty input or output, or a pool_idxs that is
// not 16-byte aligned for kpool 4. The caller passes device buffers of the shape's extents on the stream's device, the outputs not
// overlapping each other or an input.
const char * qwen4_qsa_tok_dz_build(const qwen4_qsa_tok_shape & s, const int32_t * pool_range, const int32_t * pool_idxs,
        const int32_t * tail_idxs, int32_t * rows, int32_t * n_t, int32_t * fault, cudaStream_t stream);

// The gf4n form of the per-token attention F (F v4) for Q8_0 K / V windows of at most QWEN4_QSA_TOK_F_GF_MAX_KV cells: K and V of the
// window are converted to f16 planes in the workspace ws (qwen4_qsa_tok_f_ws_bytes(s, QWEN4_QSA_TOK_FORM_GF) bytes), then one warp per (token, KV head)
// runs F on the own list of the token. Inputs: q F32 [256, 16, n_tok]; K and V: n_kv cells of cell_bytes, KV head h of a cell at
// h * row_bytes; rows I32 [n_pack, n_tok] (the own list of each token, as a list builder writes it) and n_t I32 [n_tok] (its length).
// Output: out F32 [256, 16, n_tok]. The planes are made from every cell of the window (the pre-pass reads all of K and V). F reads the
// first qwen4_qsa_tok_f_len(n_t, n_pack) entries of a list and loads from the planes only the entries that are cells of [0, n_kv); any
// other entry has +0 halves in K and V. That only keeps the loads inside the planes: such an entry still takes part in the softmax (score
// +0), so a list fault must fail the call (the fault word of the list builder). A token with an empty list gets NaN.
// Returns nullptr after the launches on the stream (nothing is launched for 0 tokens), else why nothing was launched (out and ws
// untouched): qwen4_qsa_tok_f_refusal of QWEN4_QSA_TOK_FORM_GF, a device that does not run wave32, a workspace smaller than the planes, a null pointer of a
// non-empty input or output, q / out / ws not 16-byte aligned or K / V / rows / n_t not 4-byte aligned. The caller passes device buffers
// of the shape's extents on the stream's device, out and ws not overlapping each other or an input.
const char * qwen4_qsa_tok_gf4n(const qwen4_qsa_tok_f_shape & s, const float * q, const uint8_t * k, const uint8_t * v, const int32_t * rows,
        const int32_t * n_t, float * out, void * ws, size_t ws_bytes, float scale, cudaStream_t stream);
#endif // defined(GGML_USE_HIP) && defined(GGML_HIP_GFX1103_FAST)
