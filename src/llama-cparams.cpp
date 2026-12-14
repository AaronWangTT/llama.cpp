#include "llama-cparams.h"

#include "llama-impl.h"

#include "ggml-kperf.h"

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

llama_qwen4_u25 llama_qwen4_u25_of(bool test_flag, bool tok_on, bool body_on, const char * force) {
    llama_qwen4_u25 r;
    const auto ignore = [&r](const std::string & what) {
        r.ignored += (r.ignored.empty() ? "" : ", ") + what;
    };
    if (!tok_on) {
        if (test_flag) {
            r.qsa_tok_off = true;
        } else {
            r.off_ignored = true;
            ignore("qwen4.qsa_tok off");
        }
    }
    if (!body_on) {
        if (test_flag) {
            r.qsa_tok_body_off = true;
        } else {
            r.off_ignored = true;
            ignore("qwen4.qsa_tok_body off");
        }
    }
    if (force != nullptr && *force != '\0') {
        if (!test_flag) {
            ignore(std::string("LLAMA_TEST_KPOOL_FORCE=") + force);
        } else if (std::strcmp(force, "scored") == 0) {
            r.force_scored = true;
        } else {
            ignore(std::string("LLAMA_TEST_KPOOL_FORCE=") + force + " (the mode force is scored)");
        }
    }
    return r;
}

const llama_qwen4_u25 & llama_qwen4_u25_get(void) {
    // the entries of qwen4exp, whatever model is current on this thread
    static const llama_qwen4_u25 r = [] {
        llama_qwen4_u25 u = llama_qwen4_u25_of(llama_test_flag(), ggml_kperf_on_for(GGML_KPERF_QWEN4_QSA_TOK, "qwen4exp"),
                ggml_kperf_on_for(GGML_KPERF_QWEN4_QSA_TOK_BODY, "qwen4exp"), getenv("LLAMA_TEST_KPOOL_FORCE"));
        if (!u.ignored.empty()) {
            LLAMA_LOG_WARN("%s: ignored (the U25 switch acts only with LLAMA_TEST_FLAG=1): %s\n", __func__, u.ignored.c_str());
        }
        return u;
    }();
    return r;
}
