#pragma once

#include "common.cuh"

#if defined(GGML_USE_HIP) && defined(GGML_HIP_GFX1103_FAST)
bool qwen4_qsa_indexer_supported(int device, const ggml_tensor * dst);
void qwen4_qsa_indexer_launch(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
bool qwen4_qsa_indexer_kcmp_supported(int device, const ggml_tensor * dst);
void qwen4_qsa_indexer_kcmp_launch(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
bool qwen4_qsa_indexer_topk_supported(int device, const ggml_tensor * dst);
void qwen4_qsa_indexer_topk_launch(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
// qwen4.qsa_ws_alloc: bytes of the workspace behind the output of a qwen4.qsa_indexer_topk op with the flag on a gfx1103 device, else 0
size_t qwen4_qsa_indexer_topk_ws_size(int device, const ggml_tensor * dst);

// test only: one launch of qwen4.qsa_indexer_topk with a chosen coarse kernel, then host copies of its stage 2 outputs
struct qwen4_qsa_topk_debug {
    int    coarse;   // 0: cert_v2 (the instance the shape takes), 1: qwen4.qsa_coarse_v3 (any shape),
                     // 2: v3 without epilogue, stage 2 only (timing, Q8_0 only),
                     // 3: v3 with qwen4.qsa_coarse_epi (range mask, n_pool <= 2^26; else as 1),
                     // 4 / 5: 1 / 3 without the group maxima, stage 2 only (timing, Q8_0 only)
    void * s_coarse; // F16 [n_rows, GGML_PAD(n_pool, 8)] or nullptr
    void * k_norm;   // float2 [n_pool] or nullptr
    void * ctrl;     // uint32 [4]: k_max_norms[2], global_k_overflow, any_fallback; or nullptr
    void * fb_tok;   // I32 [n_rows] or nullptr
    void * gmax;     // F16 [n_rows, GGML_PAD(GGML_PAD(n_pool, 8) / 8, 8)] group maxima of qwen4.qsa_topk_stream2 (when on) or nullptr
    float * stage2_ms; // time of the coarse kernel (events, synchronizes) or nullptr
};
bool qwen4_qsa_indexer_topk_debug(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const qwen4_qsa_topk_debug & dbg);
#endif
