#include "llama-cparams.h"

size_t llama_max_parallel_sequences(void) {
    return LLAMA_MAX_SEQ;
}

bool llama_kqv_wmma_risk(bool flash_attn, ggml_type type_v, bool offload_kqv, bool layer_on_rocm, bool rocm_wmma) {
    // no WMMA path takes an F32 V on AMD (MMF F32 needs MFMA), and a quantized V cache requires flash attention
    const bool v_wmma = type_v == GGML_TYPE_F16 || type_v == GGML_TYPE_BF16;

    // without offload_kqv the attention runs on the CPU (build_attn_mha)
    return !flash_attn && v_wmma && offload_kqv && layer_on_rocm && rocm_wmma;
}
