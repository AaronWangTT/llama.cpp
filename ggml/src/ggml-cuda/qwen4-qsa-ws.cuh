#pragma once

#include "common.cuh"

#if defined(GGML_USE_HIP) && defined(GGML_HIP_GFX1103_FAST)

// qwen4.qsa_ws_alloc: a QSA op with the flag in its op params takes its workspace from the tail of its own allocation, 256-byte
// aligned as a pool buffer; the buffer type adds the workspace and this alignment to the allocation size (the output itself
// starts at the alignment of the buffer type only)
constexpr size_t QWEN4_QSA_WS_ALIGN = 256;

// the workspace of ws bytes behind the output of dst, or nullptr: the op takes it from the pool (no flag, the allocation did not grant
// it, or no room for this launch)
uint8_t * qwen4_qsa_ws_tail(const ggml_tensor * dst, int slot_ws, size_t ws);

// called by the HIP buffer when it allocates tensor (init_tensor): a QSA op with the flag was allocated with the size of the buffer
// type, which includes its workspace; the flag becomes ggml_qwen4_qsa_ws_granted. A flag set after the allocation stays 1 and the
// launch takes the pool.
void qwen4_qsa_ws_grant(ggml_tensor * tensor);

#endif
