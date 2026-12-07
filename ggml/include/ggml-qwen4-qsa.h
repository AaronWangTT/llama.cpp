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
//   src[5] top_k     : I32  [n_top_pool, n_tokens] (invisible slots may be pre-encoded as -1 when score == nullptr)
//   src[6] score     : F32  [n_pool, n_tokens]   (optional; if non-null, filters invisible -inf pools)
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

// Direct QSA decode attention for 1 to 4 tokens per stream: the same inputs, op params and output as qwen4.qsa_pfattn.
// The HIP backend builds the K/V row list and mask of hip.fasparse_dec straight from top_k, pool_idxs and tail_idxs
// (no [n_kv, T] F16 mask, no fill/top_k_mask/compaction kernels) and runs the same fagqa/fagqa4 dispatch.
GGML_API bool ggml_qwen4_qsa_dec_enabled();
GGML_API ggml_tensor * ggml_qwen4_try_qsa_dec(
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
GGML_API bool ggml_qwen4_is_qsa_dec(const ggml_tensor * op);

// Direct k-pool lightning indexer bypassing gather_pooled: reads pooled keys directly from
// k_table via pool_cells (Q8_0, F16, BF16, or F32) and scores all n_head heads against Q.
//
// Inputs (no NULL holes in src[]):
//   src[0] q          : F32  [128, n_head, n_batch, n_stream]
//   src[1] k_table    : Q8_0/F16/BF16/F32 [128, n_cells] (pooled-key view into mem_idx)
//   src[2] pool_cells : I32  [n_pool]
//   src[3] weights    : F32  [n_head, n_batch, 1, n_stream]
//   src[4] pool_mask  : F16  [n_pool, n_batch, 1, nem3] or compact I32 [2, n_batch, 1, nem3] ({p0, nv})
// Output:
//   dst               : F32  [n_pool, n_batch, 1, n_stream] (same layout as ggml_lightning_indexer)
GGML_API bool ggml_qwen4_qsa_indexer_enabled();
GGML_API ggml_tensor * ggml_qwen4_try_qsa_indexer(
        ggml_context * ctx,
        ggml_tensor  * q,
        ggml_tensor  * k_table,
        ggml_tensor  * pool_cells,
        ggml_tensor  * weights,
        ggml_tensor  * pool_mask);
GGML_API bool ggml_qwen4_is_qsa_indexer(const ggml_tensor * op);

// qwen4.qsa_indexer (T < ggml_qwen4_qsa_vec_max_t, Q8_0 k_table) that reads pooled keys from a persistent split copy.
// src[0..4] as ggml_qwen4_try_qsa_indexer, plus (the op writes src[5] and src[6] in place):
//   src[5] cmp_qs    : I8   [128, n_slot]  quant bytes of the copied pooled keys
//   src[6] cmp_d     : F16  [4, n_slot]    Q8_0 scales of the copied pooled keys
// The tables hold groups of 4 slots (n_slot % 4 == 0). In group g = slot/4, byte i of a slot is cmp_qs byte
// 512*g + 16*(i/4) + 4*(slot%4) + i%4, and the scale of block b is cmp_d element 16*g + 4*b + slot%4.
//   src[7] pool_slot : I32  [n_pool]       per pool: v >= 0 reads slot v, -1 reads k_table at pool_cells,
//                                          v <= -2 reads k_table at pool_cells and copies the row into slot -2 - v
// A slot must not appear twice in one pool_slot. Output: as ggml_qwen4_try_qsa_indexer (0-ULP equal).
GGML_API bool ggml_qwen4_qsa_kcmp_enabled(void);
GGML_API ggml_tensor * ggml_qwen4_try_qsa_indexer_kcmp(
        ggml_context * ctx,
        ggml_tensor  * q,
        ggml_tensor  * k_table,
        ggml_tensor  * pool_cells,
        ggml_tensor  * weights,
        ggml_tensor  * pool_mask,
        ggml_tensor  * cmp_qs,
        ggml_tensor  * cmp_d,
        ggml_tensor  * pool_slot);
GGML_API bool ggml_qwen4_is_qsa_indexer_kcmp(const ggml_tensor * op);

// Certified coarse-to-exact RDNA3 FP16 WMMA + exact F32 boundary-band k-pool lightning indexer fused with top-k.
// Inputs (no NULL holes in src[]):
//   src[0] q          : F32  [128, n_head, n_batch, n_stream]
//   src[1] k_table    : Q8_0/F16/BF16/F32 [128, n_cells] (pooled-key view into mem_idx)
//   src[2] pool_cells : I32  [n_pool]
//   src[3] weights    : F32  [n_head, n_batch, 1, n_stream]
//   src[4] pool_mask  : F16  [n_pool, n_batch, 1, nem3] or compact I32 [2, n_batch, 1, nem3] ({p0, nv})
// Output:
//   dst               : I32  [n_top_pool, n_batch, 1, n_stream] (unordered exact live top-k pool indices;
//                       invisible -inf picks are encoded as -1 so downstream TOP_K_MASK / qsa_pfattn need no score tensor)
GGML_API bool ggml_qwen4_qsa_indexer_topk_enabled();
GGML_API ggml_tensor * ggml_qwen4_try_qsa_indexer_topk(
        ggml_context * ctx,
        ggml_tensor  * q,
        ggml_tensor  * k_table,
        ggml_tensor  * pool_cells,
        ggml_tensor  * weights,
        ggml_tensor  * pool_mask,
        int32_t        n_top_pool);
GGML_API bool ggml_qwen4_is_qsa_indexer_topk(const ggml_tensor * op);

// Direct dilated causal depthwise conv1d + SiLU for n-gram PLE (replaces concat/im2col/mul_mat/permute/cont/silu).
// Mode A (state != nullptr, 3 sources: x, state, w):
//   src[0] x     : F32 [n_ch, n_seq_tokens, n_seqs] contiguous
//   src[1] state : F32 [hist, n_ch, n_seqs] contiguous, hist = (kern - 1) * dil
//   src[2] w     : F32 [kern, 1, n_ch] contiguous
// Mode B (state == nullptr, 2 sources: padded, w):
//   src[0] padded: F32 [hist + n_seq_tokens, n_ch, n_seqs] contiguous
//   src[1] w     : F32 [kern, 1, n_ch] contiguous
// Output:
//   dst          : F32 [n_ch, n_seq_tokens, n_seqs]
GGML_API bool ggml_qwen4_ple_conv_enabled();
GGML_API ggml_tensor * ggml_qwen4_try_ple_conv(
        ggml_context * ctx,
        ggml_tensor  * x_or_padded,
        ggml_tensor  * state,
        ggml_tensor  * w,
        int32_t        dil);
GGML_API bool ggml_qwen4_is_ple_conv(const ggml_tensor * op);
}

// op_params slots after ggml_custom_op_params (24 bytes on 64-bit -> slots 0..5, reserve 0..7)
constexpr int ggml_qwen4_qsa_pfattn_slot_n_sel   = 8;
constexpr int ggml_qwen4_qsa_pfattn_slot_scale   = 9;
constexpr int ggml_qwen4_ple_conv_slot_dil       = 8;
constexpr int ggml_qwen4_qsa_indexer_topk_slot_k = 8;
// qwen4.qsa_ws_alloc, the workspace of the op: 0 from the pool; 1 the op was made with the entry on, the allocation size of the
// HIP buffer type includes the workspace behind the output; 2 the HIP buffer allocated the op with that size (set by its init_tensor,
// the launch takes the workspace behind the output only then, else the pool)
constexpr int ggml_qwen4_qsa_pfattn_slot_ws       = 10;
constexpr int ggml_qwen4_qsa_indexer_topk_slot_ws = 9;
constexpr int32_t ggml_qwen4_qsa_ws_flag    = 1;
constexpr int32_t ggml_qwen4_qsa_ws_granted = 2;
// token count from which the qwen4.qsa_indexer vec kernel (and qwen4.qsa_kcompact) is not used
constexpr int ggml_qwen4_qsa_vec_max_t = 8;
