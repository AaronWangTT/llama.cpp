#pragma once

#include "common.cuh"
#include "qwen4-qsa-ws-grant.h"

#if defined(GGML_USE_HIP) && defined(GGML_HIP_GFX1103_FAST)

// qwen4.qsa_ws_alloc: a QSA op with the flag in its op params takes its workspace from the tail of its own allocation,
// QWEN4_QSA_WS_ALIGN-aligned as a pool buffer; the buffer type adds the workspace and this alignment to the allocation size
// (qwen4_qsa_ws_alloc_extra, qwen4-qsa-ws-grant.h)

// the workspace of ws bytes behind the output of dst, or nullptr: the op takes it from the pool (no flag, no grant recorded by the
// buffer, or the launch does not fit in the recorded grant, qwen4_qsa_ws_tail_check)
uint8_t * qwen4_qsa_ws_tail(const ggml_tensor * dst, int slot_ws, size_t ws);

// called by the HIP buffer when it allocates tensor (init_tensor): a QSA op with the flag was allocated with the size of the buffer
// type, which includes its workspace; the flag becomes ggml_qwen4_qsa_ws_granted and the return is true, the buffer then records the
// grant (ggml_cuda_qsa_ws_record). A flag set after the allocation stays 1 and the launch takes the pool.
bool qwen4_qsa_ws_grant(ggml_tensor * tensor);

// the grant the HIP buffer of tensor recorded when it allocated tensor in its current allocation epoch, or nullptr (not a HIP buffer, no
// grant, the buffer was reset or tensor allocated again without a grant since, or the record could not be stored)
const qwen4_qsa_ws_record * ggml_cuda_qsa_ws_record(const ggml_tensor * tensor);

#endif
