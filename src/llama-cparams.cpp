#include "llama-cparams.h"

#include <cstdlib>
#include <cstring>

size_t llama_max_parallel_sequences(void) {
    return LLAMA_MAX_SEQ;
}

bool llama_kqv_wmma_risk(bool flash_attn, ggml_type type_v, bool offload_kqv, bool layer_on_rocm, bool rocm_wmma) {
    // no WMMA path takes an F32 V on AMD (MMF F32 needs MFMA), and a quantized V cache requires flash attention
    const bool v_wmma = type_v == GGML_TYPE_F16 || type_v == GGML_TYPE_BF16;

    // without offload_kqv the attention runs on the CPU (build_attn_mha)
    return !flash_attn && v_wmma && offload_kqv && layer_on_rocm && rocm_wmma;
}

uint32_t llama_qwen4_cfg_u(bool attn_gfx1103, bool flash_attn, bool cb_eval, uint32_t n_stream, ggml_type type_k, ggml_type type_v, uint32_t kpool) {
    const bool kv_ok = (type_k == GGML_TYPE_Q8_0 && type_v == GGML_TYPE_Q8_0) || (type_k == GGML_TYPE_F16 && type_v == GGML_TYPE_F16);

    uint32_t res = 0;
    if (!attn_gfx1103) { res |= LLAMA_QWEN4_CFG_U_DEVICE;   }
    if (!flash_attn)   { res |= LLAMA_QWEN4_CFG_U_NO_FA;    }
    if (cb_eval)       { res |= LLAMA_QWEN4_CFG_U_EVAL_CB;  }
    if (n_stream > 1)  { res |= LLAMA_QWEN4_CFG_U_N_STREAM; }
    if (!kv_ok)        { res |= LLAMA_QWEN4_CFG_U_KV_TYPE;  }
    if (kpool > 4)     { res |= LLAMA_QWEN4_CFG_U_KPOOL;    }
    return res;
}

std::string llama_qwen4_cfg_u_str(uint32_t cfg_u) {
    static const char * names[] = {
        "an attention layer not on a gfx1103 wave32 device", "no flash attention", "an eval callback", "more than one KV stream",
        "K and V not both Q8_0 or both F16", "a k-pool of more than 4 cells",
        "a build that does not include the gfx1103 specialization",
    };
    std::string res;
    for (size_t i = 0; i < sizeof(names)/sizeof(names[0]); ++i) {
        if (cfg_u & (1u << i)) {
            res += (res.empty() ? "" : ", ") + std::string(names[i]);
        }
    }
    return res;
}

bool llama_test_flag(void) {
    const char * LLAMA_TEST_FLAG = getenv("LLAMA_TEST_FLAG");
    return LLAMA_TEST_FLAG && std::strcmp(LLAMA_TEST_FLAG, "1") == 0;
}
