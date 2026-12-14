#include "common.h"
#include "fit.h"
#include "log.h"
#include "sampling.h"
#include "speculative.h"
#include "ggml-backend.h"
#include "../ggml/src/ggml-backend-impl.h"
#include "ggml.h"
#include "gguf.h"
#include "ggml-cpp.h"
#include "llama.h"
#include "llama-cpp.h"
#include "../src/llama-ext.h"
#include "ggml-kperf.h"
#include "ggml-q35moe-ffn.h"

#include <algorithm>
#include <cinttypes>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
#include <memory>
#include <random>
#include <regex>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#ifndef _WIN32
#include <sys/wait.h>
#include <unistd.h>
#endif

#if defined(__linux__)
#include <sys/resource.h>
#endif

#if defined(__GLIBC__)
#include <malloc.h>
#endif

static bool arch_matches(const std::string & filter, llm_arch arch) {
    if (filter.empty()) {
        return true;
    }
    return std::regex_search(llama_arch_name(arch), std::regex(filter));
}

// normalized mean squared error = mse(a, b) / mse(a, 0)
static double nmse(const std::vector<float> & a, const std::vector<float> & b) {
    GGML_ASSERT(a.size() == b.size());
    double mse_a_b = 0.0;
    double mse_a_0 = 0.0;

    for (size_t i = 0; i < a.size(); i++) {
        float a_i = a[i];
        float b_i = b[i];

        mse_a_b += (a_i - b_i) * (a_i - b_i);
        mse_a_0 += a_i * a_i;
    }

    return mse_a_b / mse_a_0;
}

struct tensor_data_params {
    size_t seed;
    float  stdev;
};

// fills the values of one tensor, the name carries whatever the property needs
typedef void (*tensor_filler)(std::vector<float> & dst, const char * name, const tensor_data_params & params);

// a pool of normal draws, generated once and reused for every model
static std::vector<float> g_normal_pool;
static const size_t NORMAL_POOL_SIZE = 16 * 1024 * 1024;

// fill the pool once; each tensor copies a slice of it
static void init_normal_pool(const size_t seed, const float stdev) {
    g_normal_pool.resize(NORMAL_POOL_SIZE);
    std::mt19937 gen(seed);
    std::normal_distribution<float> dist(0.0f, stdev);
    for (float & v : g_normal_pool) {
        v = dist(gen);
    }
}

// a normal draw keyed on a name, so that tensors which share a draw ask for the same key
static void fill_normal(std::vector<float> & dst, const char * key, const tensor_data_params &) {
    const size_t n = dst.size();
    const size_t pool_size = g_normal_pool.size();
    const size_t start = std::hash<std::string>{}(key) % pool_size;

    // copy a cyclic slice of the pool, so a tensor larger than the pool still fills
    size_t i = 0;
    size_t pos = start;
    while (i < n) {
        const size_t chunk = std::min(pool_size - pos, n - i);
        std::memcpy(dst.data() + i, g_normal_pool.data() + pos, chunk * sizeof(float));
        i += chunk;
        pos = 0;
    }
}

// Mamba A must be negative (state decay)
static void fill_ssm_a(std::vector<float> & dst, const char * name, const tensor_data_params & params) {
    fill_normal(dst, name, params);
    for (float & v : dst) {
        v = -fabsf(v);
    }
}

// RoPE factors divide the frequencies, a value close to 0 gives angles too large for F32 sin/cos to stay accurate
static void fill_rope_factors(std::vector<float> & dst, const char * name, const tensor_data_params & params) {
    fill_normal(dst, name, params);
    for (float & v : dst) {
        v = 1.0f + fabsf(v);
    }
}

// FFN act scales divide the activation, a value close to 0 overflows the F16 staging of the Metal mul-mat kernel
static void fill_ffn_act(std::vector<float> & dst, const char * name, const tensor_data_params & params) {
    fill_normal(dst, name, params);
    for (float & v : dst) {
        v = copysignf(1.0f + fabsf(v), v);
    }
}

// a norm preserving residual gate holds alpha^2 + beta^2 == 1, and the conversion resolves both from one raw weight
// the alpha and the beta of a block share that weight, so the key drops the suffix and keeps the block
static void fill_resid_gate(std::vector<float> & dst, const char * name, const tensor_data_params & params) {
    const char * suffix = strstr(name, "_resid_");
    const bool is_beta = strstr(suffix, "_resid_beta") != nullptr;
    fill_normal(dst, std::string(name, suffix - name).c_str(), params);
    for (float & v : dst) {
        const float beta = 1.0f / (1.0f + expf(-v));
        v = is_beta ? beta : sqrtf(1.0f - beta*beta);
    }
}

// a random router bias can tie within the noise between the backends, a ramp keeps the top-k selection the same
static void fill_exp_probs_b(std::vector<float> & dst, const char *, const tensor_data_params &) {
    for (size_t i = 0; i < dst.size(); i++) {
        dst[i] = 2.0f*i;
    }
}

// a tensor whose values hold a property of their own, matched on a substring of its name, first match wins
static const struct { const char * match; tensor_filler fill; } TENSOR_FILLERS[] = {
    { "ssm_a",        fill_ssm_a        },
    { "_resid_",      fill_resid_gate   },
    { "exp_probs_b",  fill_exp_probs_b  },
    { "ffn.act",      fill_ffn_act      },
    { "rope_freqs",   fill_rope_factors },
    { "rope_factors", fill_rope_factors },
};

static void set_tensor_data(struct ggml_tensor * tensor, void * userdata) {
    const tensor_data_params & params = *(const tensor_data_params *) userdata;

    tensor_filler fill = fill_normal;
    for (const auto & filler : TENSOR_FILLERS) {
        if (strstr(tensor->name, filler.match) != nullptr) {
            fill = filler.fill;
            break;
        }
    }

    std::vector<float> tmp(ggml_nelements(tensor));
    fill(tmp, tensor->name, params);

    if (tensor->type == GGML_TYPE_F32) {
        ggml_backend_tensor_set(tensor, tmp.data(), 0, ggml_nbytes(tensor));
    } else if (tensor->type == GGML_TYPE_F16) {
        std::vector<ggml_fp16_t> tmp16(tmp.size());
        for (size_t i = 0; i < tmp.size(); i++) {
            tmp16[i] = ggml_fp32_to_fp16(tmp[i]);
        }
        ggml_backend_tensor_set(tensor, tmp16.data(), 0, ggml_nbytes(tensor));
    } else if (ggml_is_quantized(tensor->type) && !ggml_quantize_requires_imatrix(tensor->type)) {
        // a weight type set in the metadata by a test
        std::vector<uint8_t> q(ggml_nbytes(tensor));
        ggml_quantize_chunk(tensor->type, tmp.data(), q.data(), 0, ggml_nrows(tensor), tensor->ne[0], nullptr);
        ggml_backend_tensor_set(tensor, q.data(), 0, q.size());
    } else {
        GGML_ABORT("fatal error");
    }
}

static void usage(char ** argv) {
    LOG("Usage: %s [options]\n\n", argv[0]);
    LOG("Options:\n");
    LOG("  -a, --arch <arch|regex>  Run only matching LLM architectures (default: all supported)\n");
    LOG("  -s, --seed <seed>        Set the random seed for tensor initialization and token generation\n");
    LOG("  -d, --stdev <stdev>      Set the standard deviation of the tensor initialization distribution (default: 0.1f)\n");
    LOG("  -o, --out <dir>          Save generated test models to <dir> instead of running backend tests\n");
    LOG("  --mtp                    With -o: the models of the architectures with an MTP head get one MTP layer (<arch>-moe-mtp.gguf)\n");
    LOG("  -v <N>                   Set log verbosity level\n");
    LOG("  -b, --backend <backend>  Run only on the given backend device\n");
    LOG("  --kv-shift               Check K-shift against a decode at the shifted positions (CPU only)\n");
    LOG("  --leaves                 Check that qwen4exp graphs read no leaf from a compute buffer (qwen4.fill_noleaf, CPU only)\n");
    LOG("  --target-io              Check the contexts of a qwen4exp MTP draft model without token embedding and output head (CPU only)\n");
    LOG("  --kqv-wmma-warn          Check the warning of a context without flash attention on an F16/BF16 V cache on AMD WMMA (CPU only)\n");
    LOG("  --ple-mlock              Check the lock of the qwen4exp PLE table in RAM (qwen4.ple_mlock, CPU only, Linux)\n");
    LOG("  --mtp-reserve            Check that the compute buffers of an MTP draft and its target do not grow (CPU only)\n");
    LOG("  --qsa-window             Check that a qwen4exp request gives the same logits alone and next to another sequence (CPU only)\n");
    LOG("  --ple-order              Check that qwen4exp marks the SUM_ROWS of its PLE query for one summation order (CPU only)\n");
    LOG("  --ckpt-staged            Check the copies of context checkpoints with host.ckpt_staged (CPU only)\n");
    LOG("  --prewarm                Check the full-ubatch warm-up of host.prewarm against the default one (CPU only)\n");
    LOG("  --eh-pairs               Check that the guards of qwen4.mtp_eh_pairs keep the MTP eh_proj per token (CPU)\n");
    LOG("  --eh-pairs-gpu           The same on the ROCm device, where the reference case must take the products of 2 tokens\n");
    LOG("  -h, --help               Show this help message\n\n");
    LOG("Examples:\n");
    LOG("  %s\n", argv[0]);
    LOG("  %s -a qwen35moe\n", argv[0]);
    LOG("  %s -a deepseek4 -o tests/test-models/\n", argv[0]);
    LOG("  %s -a cohere2moe -v 5\n", argv[0]);
}

static std::vector<llama_token> get_tokens(const uint32_t n_tokens, const uint32_t n_vocab, const size_t seed){
    std::mt19937 gen(seed);
    std::uniform_int_distribution<> dis(0, n_vocab - 1);
    std::vector<llama_token> ret;
    ret.reserve(n_tokens);
    for (uint32_t i = 0; i < n_tokens; i++) {
        ret.push_back(dis(gen));
    }
    return ret;
}

// MoE archs that are also tested with the experts in host memory
static bool host_experts_test(const llm_arch arch) {
    switch (arch) {
        case LLM_ARCH_DEEPSEEK2:
            return true;
        default:
            return false;
    }
}

// writes arch-resolved GGUF keys into the fixture context, the test-side equivalent of llama_model_saver
struct kv_writer {
    struct gguf_context * gguf_ctx;
    const llm_arch        arch;

    kv_writer(enum llm_arch arch, struct gguf_context * gguf_ctx) : gguf_ctx(gguf_ctx), arch(arch) {}

    void add_kv(enum llm_kv key, uint32_t     value) { gguf_set_val_u32 (gguf_ctx, llama_arch_kv_name(arch, key).c_str(), value); }
    void add_kv(enum llm_kv key, int32_t      value) { gguf_set_val_i32 (gguf_ctx, llama_arch_kv_name(arch, key).c_str(), value); }
    void add_kv(enum llm_kv key, uint64_t     value) { gguf_set_val_u64 (gguf_ctx, llama_arch_kv_name(arch, key).c_str(), value); }
    void add_kv(enum llm_kv key, float        value) { gguf_set_val_f32 (gguf_ctx, llama_arch_kv_name(arch, key).c_str(), value); }
    void add_kv(enum llm_kv key, bool         value) { gguf_set_val_bool(gguf_ctx, llama_arch_kv_name(arch, key).c_str(), value); }
    void add_kv(enum llm_kv key, const char * value) { gguf_set_val_str (gguf_ctx, llama_arch_kv_name(arch, key).c_str(), value); }

    template <typename T>
    void add_kv(enum llm_kv key, const std::vector<T> & value) {
        if (value.empty()) {
            return;
        }
        if (std::is_same<T, uint32_t>::value) {
            gguf_set_arr_data(gguf_ctx, llama_arch_kv_name(arch, key).c_str(), GGUF_TYPE_UINT32, value.data(), value.size());
        } else if (std::is_same<T, int32_t>::value) {
            gguf_set_arr_data(gguf_ctx, llama_arch_kv_name(arch, key).c_str(), GGUF_TYPE_INT32, value.data(), value.size());
        } else if (std::is_same<T, uint64_t>::value) {
            gguf_set_arr_data(gguf_ctx, llama_arch_kv_name(arch, key).c_str(), GGUF_TYPE_UINT64, value.data(), value.size());
        } else if (std::is_same<T, float>::value) {
            gguf_set_arr_data(gguf_ctx, llama_arch_kv_name(arch, key).c_str(), GGUF_TYPE_FLOAT32, value.data(), value.size());
        } else {
            GGML_ABORT("fatal error");
        }
    }

    void add_kv(enum llm_kv key, const std::vector<std::string> & value) {
        std::vector<const char *> tmp(value.size());
        for (size_t i = 0; i < value.size(); ++i) {
            tmp[i] = value[i].c_str();
        }
        gguf_set_arr_str(gguf_ctx, llama_arch_kv_name(arch, key).c_str(), tmp.data(), tmp.size());
    }
};

// n_layer_nextn: MTP blocks after the layers of the model (qwen35moe, qwen4exp)
static gguf_context_ptr get_gguf_ctx(const llm_arch arch, const bool moe, const uint32_t n_layer_min = 0, const uint32_t n_layer_nextn = 0) {
    gguf_context_ptr ret(gguf_init_empty());
    kv_writer ms(arch, ret.get());
    const uint32_t n_ctx = 256;

    uint32_t n_vocab = 128;
    uint32_t n_embd  = 256;
    uint32_t n_head  = 2;
    uint32_t n_ff    = 384;
    uint32_t n_layer = 2;
    if (arch == LLM_ARCH_LLAMA4) {
        n_layer = 4; // hparams.n_no_rope_layer_step is hard-coded to 4
    } else if (arch == LLM_ARCH_MAION_CODER) {
        n_head = 4;
        n_layer = 4; // dense and MoE layers, each with local and full attention
    } else if (arch == LLM_ARCH_GEMMA4) {
        // TODO: expand coverage to both GQA and MQA (see https://github.com/ggml-org/llama.cpp/pull/31401#pullrequestreview-5710165130)
        n_head = 4;
        n_layer = 10; // last 5 layers reuse KV, both SWA and full attention
    } else if (arch == LLM_ARCH_GEMMA3N) {
        n_embd = 64;
        n_head = 1;
        n_ff   = 96;
        n_layer = 22; // hparams.n_layer_kv_from_start = 20 is hardcoded
    } else if (arch == LLM_ARCH_LFM3) {
        n_layer = 3;
    } else if (arch == LLM_ARCH_DEEPSEEK4) {
        // head size 64 so that GPU flash attention kernels support the model
        n_embd  = 512;
        n_head  = 8;
        n_ff    = 1024;
        n_layer = 4;
    } else if (arch == LLM_ARCH_DEEPSEEK41) {
        // window-only, Engram, ratio-2 and ratio-1 sources, top-k reuse and a candidate-masked index layer
        n_embd  = 512;
        n_head  = 8;
        n_ff    = 1024;
        n_layer = 6;
    } else if (arch == LLM_ARCH_STEP35 || arch == LLM_ARCH_LAGUNA) {
        n_embd = 160; // exercise per-head tensor split granularity with head size 80
    } else if (arch == LLM_ARCH_QWEN3 || arch == LLM_ARCH_MUSE_GLIMMER || arch == LLM_ARCH_AFMOE || arch == LLM_ARCH_RICURSIVE) {
        n_head = 4;
    } else if (arch == LLM_ARCH_LIMITE) {
        n_head  = 4;
        n_layer = 4; // dense connections on the last two layers
    } else if (arch == LLM_ARCH_DEEPSEEK2
            || arch == LLM_ARCH_DEEPSEEK32
            || arch == LLM_ARCH_GLM_DSA
            || arch == LLM_ARCH_DOTS3NOTE
            || arch == LLM_ARCH_KIMI_LINEAR
            || arch == LLM_ARCH_BAILINGMOE3
            || arch == LLM_ARCH_KIMI_K3
            || arch == LLM_ARCH_KIMI_K31
            || arch == LLM_ARCH_RAON1_MINI
            || arch == LLM_ARCH_MISTRAL4
            || arch == LLM_ARCH_MISTRAL_LARGE4
            || arch == LLM_ARCH_HY_V4
            || arch == LLM_ARCH_HY_V4_FLASH
            || arch == LLM_ARCH_XING4_0) {
        n_embd = 128;
        n_head = 1;
        n_ff   = 192;
        if (arch == LLM_ARCH_MISTRAL_LARGE4) {
            n_layer = 4; // cover NoPE, shared indexer and KV sharing layers
        }
        if (arch == LLM_ARCH_HY_V4_FLASH) {
            n_layer = 4; // dense + MoE across both sparse and sliding attention layers
        }
    } else if (arch == LLM_ARCH_GLM5_NEXT) {
        // several heads so that -sm tensor can split them and the MLA flash attention has GQA > 1
        n_embd = 128;
        n_head = 16;
        n_ff   = 192;
    } else if (arch == LLM_ARCH_NEMOTRON_H || arch == LLM_ARCH_NEMOTRON_H_MOE) {
        n_layer = 3;
    } else if (arch == LLM_ARCH_METIS16) {
        n_layer = 4; // 2 passes over 2 physical layers, one attention and one Mamba-2
    } else if (arch == LLM_ARCH_CHAMELEON) {
        n_vocab = 10240;
    } else if (arch == LLM_ARCH_QWEN3TTS) {
        //n_vocab = 4096; // must be >= the hard-coded codec head size (3072)
        n_vocab = 3072; // TODO: should be 4096, but user code cannot get `n_vocab_out` yet [TAG_LLAMA_N_VOCAB_OUT]
    } else if (arch == LLM_ARCH_HRM_TEXT) {
        n_layer = 6; // 1 layer per stack x 2 h-cycles x (2 l-cycles + 1) cache slots
    } else if (arch == LLM_ARCH_INKLING2 || arch == LLM_ARCH_INKLING2_LOOP) {
        n_embd  = 128;
        n_head  = 4;
        n_ff    = 24;
        n_layer = 3;
    }

    uint32_t n_head_kv = n_head;
    if (arch == LLM_ARCH_QWEN3) {
        n_head_kv = 1; // MQA coverage
    } else if (arch == LLM_ARCH_MUSE_GLIMMER || arch == LLM_ARCH_MUSE_SPARK || arch == LLM_ARCH_AFMOE || arch == LLM_ARCH_MAION_CODER ||
            arch == LLM_ARCH_KOLIBRI1 || arch == LLM_ARCH_LIMITE || arch == LLM_ARCH_GEMMA4 || arch == LLM_ARCH_RICURSIVE ||
            arch == LLM_ARCH_ZAYA1) {
        n_head_kv = 2; // GQA coverage
    }
    if (arch == LLM_ARCH_BEAM) {
        n_head    = 4;
        n_head_kv = 2;
        n_layer   = 4;
    }
    n_layer = std::max(n_layer, n_layer_min) + n_layer_nextn;
    const uint32_t n_embd_head = n_embd / n_head;

    ms.add_kv(LLM_KV_GENERAL_ARCHITECTURE,      llama_arch_name(arch));
    ms.add_kv(LLM_KV_VOCAB_SIZE,                n_vocab);
    ms.add_kv(LLM_KV_CONTEXT_LENGTH,            n_ctx);
    ms.add_kv(LLM_KV_EMBEDDING_LENGTH,          n_embd);
    ms.add_kv(LLM_KV_FEATURES_LENGTH,           n_embd);
    ms.add_kv(LLM_KV_BLOCK_COUNT,               n_layer);
    ms.add_kv(LLM_KV_LEADING_DENSE_BLOCK_COUNT, uint32_t(1));
    if (n_layer_nextn > 0) {
        ms.add_kv(LLM_KV_NEXTN_PREDICT_LAYERS, n_layer_nextn);
    }

    if (arch == LLM_ARCH_K2_HORIZON) {
        ms.add_kv(LLM_KV_ROPE_SCALING_YARN_BETA_FAST, 128.0f);
        ms.add_kv(LLM_KV_ROPE_SCALING_YARN_BETA_SLOW,   4.0f);
    }

    if (arch == LLM_ARCH_NEMOTRON_H || arch == LLM_ARCH_NEMOTRON_H_MOE) {
        std::vector<uint32_t> n_ff_per_layer;
        n_ff_per_layer.reserve(n_layer);
        for (uint32_t il = 0; il < n_layer; il++) {
            n_ff_per_layer.push_back(il <= 1 ? 0 : n_ff);
        }
        ms.add_kv(LLM_KV_FEED_FORWARD_LENGTH, n_ff_per_layer);
    } else {
        ms.add_kv(LLM_KV_FEED_FORWARD_LENGTH, n_ff);
    }

    ms.add_kv(LLM_KV_USE_PARALLEL_RESIDUAL,   false);
    ms.add_kv(LLM_KV_LOGIT_SCALE,             1.0f);
    ms.add_kv(LLM_KV_TIME_MIX_EXTRA_DIM,      uint32_t(64));
    ms.add_kv(LLM_KV_TIME_DECAY_EXTRA_DIM,    uint32_t(128));
    ms.add_kv(LLM_KV_FULL_ATTENTION_INTERVAL, uint32_t(2));

    if (arch == LLM_ARCH_PLAMO2 || arch == LLM_ARCH_JAMBA || arch == LLM_ARCH_NEMOTRON_H || arch == LLM_ARCH_NEMOTRON_H_MOE ||
            arch == LLM_ARCH_GRANITE_HYBRID || arch == LLM_ARCH_LFM2 || arch == LLM_ARCH_LFM2MOE || arch == LLM_ARCH_LFM3 ||
            arch == LLM_ARCH_KIMI_LINEAR || arch == LLM_ARCH_BAILINGMOE3 || arch == LLM_ARCH_KIMI_K3 || arch == LLM_ARCH_KIMI_K31 ||
            arch == LLM_ARCH_GLM5_NEXT || arch == LLM_ARCH_HY_V4_FLASH || arch == LLM_ARCH_RAON1_MINI
            ) {
        GGML_ASSERT(n_layer >= 2);
        std::vector<uint32_t> n_head_per_layer;
        n_head_per_layer.reserve(n_layer);
        for (uint32_t il = 0; il < n_layer; il++) {
            // hy_v4_flash: the odd layers are sliding-window, with twice the heads
            n_head_per_layer.push_back(arch == LLM_ARCH_HY_V4_FLASH
                    ? (il % 2 ? 2*n_head : n_head)
                    : (il == 1 ? 0 : n_head));
        }
        // GLM5 next KDA heads come from the uniform head count, only head_count_kv is per layer.
        if (arch == LLM_ARCH_GLM5_NEXT || arch == LLM_ARCH_RAON1_MINI) {
            ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT, n_head);
            // the MLA cache holds one latent head
            for (uint32_t & n : n_head_per_layer) {
                n = std::min(n, uint32_t(1));
            }
        } else {
            ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT, n_head_per_layer);
        }
        if (arch == LLM_ARCH_HY_V4_FLASH) {
            // MLA-as-MQA: one latent KV head on every layer, whatever the query head count
            ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV, uint32_t(1));
        } else {
            ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV, n_head_per_layer);
        }
    } else if (arch == LLM_ARCH_METIS16) {
        // the layer types repeat in every pass
        std::vector<uint32_t> n_head_kv_per_layer;
        n_head_kv_per_layer.reserve(n_layer);
        for (uint32_t il = 0; il < n_layer; il++) {
            n_head_kv_per_layer.push_back(il % 2 == 0 ? n_head_kv : 0);
        }
        ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT, n_head);
        ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV, n_head_kv_per_layer);
    } else {
        ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT, n_head);
        ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV, (arch == LLM_ARCH_DEEPSEEK4 || arch == LLM_ARCH_DEEPSEEK41) ? uint32_t(1) : n_head_kv);
    }

    ms.add_kv(LLM_KV_ATTENTION_MAX_ALIBI_BIAS, 8.0f);
    if (arch == LLM_ARCH_DEEPSEEK4 || arch == LLM_ARCH_DEEPSEEK41) {
        ms.add_kv(LLM_KV_ATTENTION_KEY_LENGTH,   n_embd_head);
        ms.add_kv(LLM_KV_ATTENTION_VALUE_LENGTH, n_embd_head);
        ms.add_kv(LLM_KV_ROPE_DIMENSION_COUNT,   n_embd_head/2);
    } else if (arch == LLM_ARCH_DEEPSEEK2
            || arch == LLM_ARCH_DEEPSEEK32
            || arch == LLM_ARCH_GLM_DSA
            || arch == LLM_ARCH_DOTS3NOTE
            || arch == LLM_ARCH_KIMI_LINEAR
            || arch == LLM_ARCH_BAILINGMOE3
            || arch == LLM_ARCH_KIMI_K3
            || arch == LLM_ARCH_KIMI_K31
            || arch == LLM_ARCH_RAON1_MINI
            || arch == LLM_ARCH_GLM5_NEXT
            || arch == LLM_ARCH_HY_V4
            || arch == LLM_ARCH_HY_V4_FLASH
            || arch == LLM_ARCH_MISTRAL4
            || arch == LLM_ARCH_MISTRAL_LARGE4
            || arch == LLM_ARCH_XING4_0) {
        // GLM5 next MLA is nope only, the cache row is the compressed latent alone.
        ms.add_kv(LLM_KV_ATTENTION_KEY_LENGTH,       arch == LLM_ARCH_GLM5_NEXT ? uint32_t(512) : uint32_t(576));
        ms.add_kv(LLM_KV_ATTENTION_VALUE_LENGTH,     uint32_t(512));
        ms.add_kv(LLM_KV_ROPE_DIMENSION_COUNT,       arch == LLM_ARCH_GLM5_NEXT ? uint32_t(0) : uint32_t(64));
        ms.add_kv(LLM_KV_ATTENTION_KEY_LENGTH_MLA,   uint32_t(192));
        ms.add_kv(LLM_KV_ATTENTION_VALUE_LENGTH_MLA, uint32_t(128));
        if (arch == LLM_ARCH_DOTS3NOTE) {
            // SWA layers reuse the same MLA geometry as the full layers in this fixture
            ms.add_kv(LLM_KV_ATTENTION_KV_LORA_RANK_SWA,     uint32_t(512));
            ms.add_kv(LLM_KV_ATTENTION_KEY_LENGTH_SWA,       uint32_t(576));
            ms.add_kv(LLM_KV_ATTENTION_VALUE_LENGTH_SWA,     uint32_t(512));
            ms.add_kv(LLM_KV_ATTENTION_KEY_LENGTH_MLA_SWA,   uint32_t(192));
            ms.add_kv(LLM_KV_ATTENTION_VALUE_LENGTH_MLA_SWA, uint32_t(128));
            ms.add_kv(LLM_KV_ROPE_FREQ_BASE_SWA,             10000.0f);
            // indexer on the full-attention layers (inverse of the swa pattern)
            std::vector<uint32_t> indexer_types;
            indexer_types.reserve(n_layer);
            for (uint32_t il = 0; il < n_layer; il++) {
                indexer_types.push_back(il % 2 ? 0 : 1);
            }
            ms.add_kv(LLM_KV_ATTENTION_INDEXER_TYPES, indexer_types);
        }
    } else if (arch == LLM_ARCH_MINIMAX_M3) {
        // partial rotary: n_rot must not exceed the indexer key length (64)
        ms.add_kv(LLM_KV_ROPE_DIMENSION_COUNT,       uint32_t(64));
    }
    if (arch == LLM_ARCH_SENSENOVA_U1) {
        ms.add_kv(LLM_KV_ROPE_FREQ_BASE_SPATIAL, 10000.0f);
    }

    if (arch == LLM_ARCH_XING4_0) {
        // Manifold-Constrained Hyper-Connections (MHC) multi-residual-stream blocks
        ms.add_kv(LLM_KV_HYPER_CONNECTION_COUNT,               uint32_t(4));
        ms.add_kv(LLM_KV_HYPER_CONNECTION_SINKHORN_ITERATIONS, uint32_t(20));
        ms.add_kv(LLM_KV_HYPER_CONNECTION_EPSILON,             1e-6f);
    }
    ms.add_kv(LLM_KV_ATTENTION_CLAMP_KQV,              1.0f);
    ms.add_kv(LLM_KV_ATTENTION_LAYERNORM_EPS,          1e-5f);
    ms.add_kv(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS,      1e-5f);
    ms.add_kv(LLM_KV_ATTENTION_LATENT_NORM_RMS_EPS,    1e-6f);
    ms.add_kv(LLM_KV_ATTENTION_GROUPNORM_EPS,          1e-5f);
    ms.add_kv(LLM_KV_ATTENTION_GROUPNORM_GROUPS,       uint32_t(8));
    ms.add_kv(LLM_KV_ATTENTION_Q_LORA_RANK,            (arch == LLM_ARCH_DEEPSEEK4 || arch == LLM_ARCH_DEEPSEEK41) ? uint32_t(64) : uint32_t(512));
    ms.add_kv(LLM_KV_ATTENTION_KV_LORA_RANK,           uint32_t(512));
    ms.add_kv(LLM_KV_ATTENTION_RELATIVE_BUCKETS_COUNT, uint32_t(8));
    ms.add_kv(LLM_KV_ATTENTION_SLIDING_WINDOW,         n_ctx/8);

    if (arch == LLM_ARCH_MAION_CODER) {
        ms.add_kv(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, std::vector<uint32_t>{1, 1, 0, 0});
    } else if (arch == LLM_ARCH_GEMMA4) {
        ms.add_kv(LLM_KV_EMBEDDING_LENGTH_PER_LAYER,      n_embd/2);
        ms.add_kv(LLM_KV_ATTENTION_SHARED_KV_LAYERS,      uint32_t(5));
        ms.add_kv(LLM_KV_ATTENTION_KEY_LENGTH_SWA,        n_embd_head);
        ms.add_kv(LLM_KV_ATTENTION_VALUE_LENGTH_SWA,      n_embd_head);
        ms.add_kv(LLM_KV_ROPE_FREQ_BASE_SWA,              10000.0f);
        // SWA pattern: every 5th layer is full attention (matches E2B layer_types)
        std::vector<uint32_t> pattern;
        pattern.reserve(n_layer);
        for (uint32_t il = 0; il < n_layer; il++) {
            pattern.push_back((il + 1) % 5 != 0);
        }
        ms.add_kv(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, pattern);
    } else if (arch == LLM_ARCH_COHERE2MOE || arch == LLM_ARCH_MIMO2 || arch == LLM_ARCH_STEP35 || arch == LLM_ARCH_SPARK2_5 ||
            arch == LLM_ARCH_MUSE_GLIMMER || arch == LLM_ARCH_MUSE_SPARK || arch == LLM_ARCH_GRANITE_SWA || arch == LLM_ARCH_DOTS3NOTE ||
            arch == LLM_ARCH_KOLIBRI1 || arch == LLM_ARCH_MAPLE || arch == LLM_ARCH_FLINT || arch == LLM_ARCH_BEAM || arch == LLM_ARCH_RICURSIVE || arch == LLM_ARCH_DOMYN_EDGE ||
            arch == LLM_ARCH_HY_V4_FLASH) {
        std::vector<uint32_t> pattern;
        pattern.reserve(n_layer);
        for (uint32_t il = 0; il < n_layer; il++) {
            pattern.push_back(il % 2);
        }
        ms.add_kv(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, pattern);
        if (arch == LLM_ARCH_FLINT || arch == LLM_ARCH_DOMYN_EDGE) {
            ms.add_kv(LLM_KV_ATTENTION_ROPE_PATTERN, pattern);
        }
        if (arch == LLM_ARCH_DOMYN_EDGE) {
            // SWA (rope) layers use a smaller head dim than the full-attention (nope) layers
            ms.add_kv(LLM_KV_ATTENTION_KEY_LENGTH_SWA,   n_embd_head/2);
            ms.add_kv(LLM_KV_ATTENTION_VALUE_LENGTH_SWA, n_embd_head/2);
            ms.add_kv(LLM_KV_ROPE_DIMENSION_COUNT_SWA, n_embd_head/2);
        }
    } else if (arch == LLM_ARCH_LFM3) {
        ms.add_kv(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, std::vector<uint32_t>({0, 0, 1}));
        ms.add_kv(LLM_KV_ROPE_FREQ_BASE_SWA,               10000.0f);
    } else {
        ms.add_kv(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, uint32_t(2));
    }

    if (arch == LLM_ARCH_MUSE_SPARK) {
        ms.add_kv(LLM_KV_POST_NORM_EPS,           1e-5f);
        ms.add_kv(LLM_KV_ROPE_FREQ_BASE_SWA,      10000.0f);
        ms.add_kv(LLM_KV_FINAL_LOGIT_SOFTCAPPING, 30.0f);
        ms.add_kv(LLM_KV_MOE_LATENT_SIZE,         n_embd/2);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_SCALE,    1.0f);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_NORM,     true);
    }

    if (arch == LLM_ARCH_KOLIBRI1 || arch == LLM_ARCH_LIMITE) {
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_NORM, false);
    }

    if (arch == LLM_ARCH_RAON1_MINI) {
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_SCALE, 1.0f);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_NORM, true);
        ms.add_kv(LLM_KV_HYPER_CONNECTION_COUNT, uint32_t(4));
        ms.add_kv(LLM_KV_HYPER_CONNECTION_EPSILON, 1e-5f);
        ms.add_kv(LLM_KV_HYPER_CONNECTION_MAGNITUDE, 2.0f);
    }

    // MSA requires one indexer head per GQA (KV) head, unlike the DSA archs where the
    // indexer head count is independent of the main attention head count.
    if (arch == LLM_ARCH_QWEN4EXP || arch == LLM_ARCH_GLM5_NEXT) {
        ms.add_kv(LLM_KV_HYPER_CONNECTION_COUNT,    uint32_t(4));
        ms.add_kv(LLM_KV_HYPER_CONNECTION_SINKHORN_ITERATIONS, uint32_t(2));
        ms.add_kv(LLM_KV_HYPER_CONNECTION_EPSILON,  1.0e-6f);
        ms.add_kv(LLM_KV_HYPER_CONNECTION_LOW_RANK, uint32_t(8));
        // without this the QSA layers fall back to dense and go uncovered
        ms.add_kv(LLM_KV_ATTENTION_COMPRESS_RATIOS, std::vector<uint32_t>(n_layer, 4));

        // has_cell_ext() needs ple_n_heads here: the indexer cache serializes no ext without it
        const uint32_t ple_ngram_size      = 3;
        const uint32_t ple_heads_per_ngram = 2;
        const uint32_t ple_n_heads         = (ple_ngram_size - 1)*ple_heads_per_ngram;
        GGML_ASSERT(n_embd % ple_n_heads == 0);
        const uint32_t ple_head_dim = n_embd/ple_n_heads;

        std::vector<uint64_t> ple_head_offsets(ple_n_heads);
        std::vector<uint64_t> ple_head_vocab_sizes(ple_n_heads, n_vocab);
        for (uint32_t h = 0; h < ple_n_heads; h++) {
            ple_head_offsets[h] = uint64_t(h)*n_vocab;
        }

        // the PLE history lives in the recurrent cache, so it must sit on a linear attention layer
        ms.add_kv(LLM_KV_PLE_LAYERS,                  std::vector<uint32_t>({ 0 }));
        ms.add_kv(LLM_KV_PLE_NGRAM_SIZE,              ple_ngram_size);
        ms.add_kv(LLM_KV_PLE_HEADS_PER_NGRAM,         ple_heads_per_ngram);
        ms.add_kv(LLM_KV_PLE_CONV_KERNEL,             uint32_t(4));
        ms.add_kv(LLM_KV_PLE_EOS_TOKEN_ID,            uint32_t(0));
        ms.add_kv(LLM_KV_EMBEDDING_LENGTH_PER_LAYER,  ple_head_dim);
        ms.add_kv(LLM_KV_PLE_LAYER_MULTIPLIERS,       std::vector<uint64_t>({ 1, 3, 5 }));
        ms.add_kv(LLM_KV_PLE_HEAD_OFFSETS,            ple_head_offsets);
        ms.add_kv(LLM_KV_PLE_HEAD_VOCAB_SIZES,        ple_head_vocab_sizes);
    }

    // minimax-m3 keeps one indexer head per GQA head; the rest use a fixed 64 to match the fused
    ms.add_kv(LLM_KV_ATTENTION_INDEXER_HEAD_COUNT,   arch == LLM_ARCH_MINIMAX_M3 ? n_head : uint32_t(64));
    // qwen4exp ropes indexer keys with the main rotary width, so its head can't be < n_rot
    ms.add_kv(LLM_KV_ATTENTION_INDEXER_KEY_LENGTH,
              arch == LLM_ARCH_QWEN4EXP ? n_embd_head : uint32_t(128));

    // note: using a realistic top-k here makes the results unstable and hard to match between CPU and GPU
    //       a large value makes things deterministic since all data is selected by the indexer
    //ms.add_kv(LLM_KV_ATTENTION_INDEXER_TOP_K,        uint32_t(8));
    ms.add_kv(LLM_KV_ATTENTION_INDEXER_TOP_K,        uint32_t(131072));

    ms.add_kv(LLM_KV_ATTENTION_INDEXER_BLOCK_SIZE,   uint32_t(4));
    ms.add_kv(LLM_KV_ATTENTION_INDEXER_KPOOL,        uint32_t(4));
    ms.add_kv(LLM_KV_ATTENTION_INDEXER_KPOOL_SELECT_TAIL, true);
    ms.add_kv(LLM_KV_ATTENTION_INDEXER_LOCAL_BLOCKS, uint32_t(1));
    // mrope sections count rope pairs; Ling 3.0 VL files carry [t, h, w] sections
    // summing to n_rot / 2 (n_rot is 64 in this fixture)
    if (arch == LLM_ARCH_BAILINGMOE3) {
        ms.add_kv(LLM_KV_ROPE_DIMENSION_SECTIONS, std::vector<uint32_t>({8, 12, 12, 0}));
    } else if (arch == LLM_ARCH_HY_V4_FLASH) {
        // the published files carry the VL sections, so the text model runs the M-RoPE path
        ms.add_kv(LLM_KV_ROPE_DIMENSION_SECTIONS, std::vector<uint32_t>({12, 10, 10, 0}));
    } else {
        ms.add_kv(LLM_KV_ROPE_DIMENSION_SECTIONS, std::vector<uint32_t>({n_embd_head/4, n_embd_head/4, n_embd_head/4, n_embd_head/4}));
    }

    if (arch == LLM_ARCH_HY_V4) {
        ms.add_kv(LLM_KV_HYPER_CONNECTION_COUNT,     uint32_t(4));
        ms.add_kv(LLM_KV_HYPER_CONNECTION_EPSILON,   1.0e-6f);
        ms.add_kv(LLM_KV_HYPER_CONNECTION_MAGNITUDE, 2.0f);
        ms.add_kv(LLM_KV_SWIGLU_CLAMP_EXP,           10.0f);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_SCALE,       1.0f);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_NORM,        true);
        // layer 0 must own an indexer, the odd layers share it
        std::vector<uint32_t> indexer_types;
        indexer_types.reserve(n_layer);
        for (uint32_t il = 0; il < n_layer; il++) {
            indexer_types.push_back(il % 2 ? 0 : 1);
        }
        ms.add_kv(LLM_KV_ATTENTION_INDEXER_TYPES, indexer_types);
    }

    if (arch == LLM_ARCH_HY_V4_FLASH) {
        ms.add_kv(LLM_KV_HYPER_CONNECTION_COUNT,     uint32_t(4));
        ms.add_kv(LLM_KV_HYPER_CONNECTION_EPSILON,   1.0e-6f);
        ms.add_kv(LLM_KV_HYPER_CONNECTION_MAGNITUDE, 2.0f);
        ms.add_kv(LLM_KV_SWIGLU_CLAMP_EXP,           10.0f);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_SCALE,       1.0f);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_NORM,        true);
        ms.add_kv(LLM_KV_ROPE_FREQ_BASE_SWA,         10000.0f);
        // the indexer lives on the non-SWA layers, the even ones here
        {
            std::vector<uint32_t> indexer_types;
            indexer_types.reserve(n_layer);
            for (uint32_t il = 0; il < n_layer; il++) {
                indexer_types.push_back(il % 2 ? 0 : 1);
            }
            ms.add_kv(LLM_KV_ATTENTION_INDEXER_TYPES, indexer_types);
        }
        ms.add_kv(LLM_KV_ATTENTION_INDEXER_HEAD_COUNT, uint32_t(2));
        ms.add_kv(LLM_KV_ATTENTION_INDEXER_KEY_LENGTH, uint32_t(96));

        // one Engram module on layer 1, the head offsets are the running sum of the bucket counts
        {
            // the loader reads the bucket ranges as u64 arrays
            const std::vector<uint64_t> primes = {7, 11, 13, 17};
            std::vector<uint64_t> offsets;
            uint64_t base = 0;
            for (uint64_t p : primes) {
                offsets.push_back(base);
                base += p;
            }
            ms.add_kv(LLM_KV_PLE_LAYERS,                  std::vector<uint32_t>({1}));
            ms.add_kv(LLM_KV_PLE_NGRAM_SIZE,              uint32_t(3));
            ms.add_kv(LLM_KV_PLE_HEADS_PER_NGRAM,         uint32_t(2));
            ms.add_kv(LLM_KV_EMBEDDING_LENGTH_PER_LAYER,  uint32_t(32));
            // n_modules * ngram_size multipliers, odd as the reference derives them
            ms.add_kv(LLM_KV_PLE_LAYER_MULTIPLIERS,       std::vector<uint64_t>({3, 5, 7}));
            ms.add_kv(LLM_KV_PLE_HEAD_OFFSETS,            offsets);
            ms.add_kv(LLM_KV_PLE_HEAD_VOCAB_SIZES,        primes);
            ms.add_kv(LLM_KV_ENGRAM_PAD_TOKEN_ID,         uint32_t(1));
            std::vector<int32_t> token_map(n_vocab);
            for (uint32_t t = 0; t < n_vocab; t++) {
                token_map[t] = (int32_t) t;
            }
            ms.add_kv(LLM_KV_ENGRAM_TOKEN_MAP,            token_map);
        }
    }

    if (arch == LLM_ARCH_MISTRAL_LARGE4) {
        // layer 3 reads the KV cache of layer 2, both are NoPE
        ms.add_kv(LLM_KV_ATTENTION_ROPE_PATTERN,     std::vector<uint32_t>({1, 1, 0, 0}));
        ms.add_kv(LLM_KV_ATTENTION_INDEXER_TYPES,    std::vector<uint32_t>({1, 0, 1, 1}));
        ms.add_kv(LLM_KV_ATTENTION_KV_SOURCE_MAP,    std::vector<uint32_t>({0, 1, 2, 2}));
        ms.add_kv(LLM_KV_FINAL_LOGIT_SOFTCAPPING,    30.0f);
    }

    if (arch == LLM_ARCH_DEEPSEEK4) {
        ms.add_kv(LLM_KV_ATTENTION_OUTPUT_GROUP_COUNT,          uint32_t(8));
        ms.add_kv(LLM_KV_ATTENTION_OUTPUT_LORA_RANK,            uint32_t(32));
        ms.add_kv(LLM_KV_ATTENTION_COMPRESS_RATIOS,             std::vector<uint32_t>({0, 0, 4, 128}));
        ms.add_kv(LLM_KV_ATTENTION_COMPRESS_ROPE_FREQ_BASE,     160000.0f);
        ms.add_kv(LLM_KV_HYPER_CONNECTION_COUNT,                uint32_t(4));
        ms.add_kv(LLM_KV_HYPER_CONNECTION_SINKHORN_ITERATIONS,  uint32_t(2));
        ms.add_kv(LLM_KV_HYPER_CONNECTION_EPSILON,              1.0e-6f);
        ms.add_kv(LLM_KV_HASH_LAYER_COUNT,                      uint32_t(0));
        ms.add_kv(LLM_KV_SWIGLU_CLAMP_EXP,                      10.0f);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_SCALE,                  1.0f);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_NORM,                   true);
    }

    if (arch == LLM_ARCH_DEEPSEEK41) {
        ms.add_kv(LLM_KV_ATTENTION_OUTPUT_GROUP_COUNT,          uint32_t(8));
        ms.add_kv(LLM_KV_ATTENTION_OUTPUT_LORA_RANK,            uint32_t(32));
        ms.add_kv(LLM_KV_ATTENTION_COMPRESS_RATIOS,             std::vector<uint32_t>({0, 0, 2, 2, 1, 1}));
        ms.add_kv(LLM_KV_ATTENTION_COMPRESS_ROPE_FREQ_BASE,     160000.0f);
        ms.add_kv(LLM_KV_ATTENTION_KV_SOURCE_LAYERS,            std::vector<uint32_t>({2, 4}));
        ms.add_kv(LLM_KV_ATTENTION_INDEXER_SOURCE_LAYERS,       std::vector<uint32_t>({2, 4, 5}));
        ms.add_kv(LLM_KV_ATTENTION_INDEXER_CANDIDATE_SOURCE_LAYER, int32_t(4));
        ms.add_kv(LLM_KV_ATTENTION_INDEXER_CANDIDATE_TOP_K_BLOCKS, uint32_t(4096));
        ms.add_kv(LLM_KV_ATTENTION_INDEXER_CANDIDATE_BLOCK_SIZE,   uint32_t(4));
        ms.add_kv(LLM_KV_HYPER_CONNECTION_COUNT,                uint32_t(4));
        ms.add_kv(LLM_KV_HYPER_CONNECTION_SINKHORN_ITERATIONS,  uint32_t(2));
        ms.add_kv(LLM_KV_HYPER_CONNECTION_EPSILON,              1.0e-6f);
        ms.add_kv(LLM_KV_HASH_LAYER_COUNT,                      uint32_t(0));
        ms.add_kv(LLM_KV_SWIGLU_CLAMP_EXP,                      10.0f);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_SCALE,                  1.0f);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_NORM,                   true);
        std::vector<int32_t> token_map(n_vocab);
        for (uint32_t i = 0; i < n_vocab; ++i) {
            token_map[i] = (int32_t) (i % 61);
        }
        ms.add_kv(LLM_KV_PLE_LAYERS,                   std::vector<uint32_t>({1, 3}));
        ms.add_kv(LLM_KV_PLE_NGRAM_SIZE,               uint32_t(3));
        ms.add_kv(LLM_KV_PLE_HEADS_PER_NGRAM,          uint32_t(2));
        ms.add_kv(LLM_KV_EMBEDDING_LENGTH_PER_LAYER,   uint32_t(64));
        ms.add_kv(LLM_KV_PLE_LAYER_MULTIPLIERS,        std::vector<uint64_t>({ 76632096046245ull, 4839876093313ull, 35959672319349ull,
                                                                               67716810739261ull, 51510806800915ull, 30921347202721ull }));
        ms.add_kv(LLM_KV_PLE_HEAD_OFFSETS,             std::vector<uint64_t>({0, 101, 204, 311, 420, 533, 660, 791}));
        ms.add_kv(LLM_KV_PLE_HEAD_VOCAB_SIZES,         std::vector<uint64_t>({101, 103, 107, 109, 113, 127, 131, 137}));
        ms.add_kv(LLM_KV_ENGRAM_PAD_TOKEN_ID,          uint32_t(2));
        ms.add_kv(LLM_KV_ENGRAM_TOKEN_MAP,             token_map);
    }

    if (arch == LLM_ARCH_HRM_TEXT) {
        // 6 cache slots alias 2 physical blocks: 1 low-stack layer + 1 high-stack layer
        ms.add_kv(LLM_KV_HRM_LAYERS_PER_STACK, uint32_t(1));
        ms.add_kv(LLM_KV_HRM_H_CYCLES,         uint32_t(2));
        ms.add_kv(LLM_KV_HRM_L_CYCLES,         uint32_t(2));
    }

    if (arch == LLM_ARCH_MAPLE) {
        ms.add_kv(LLM_KV_SWIGLU_CLAMP_EXP, 7.0f);
    }

    if (arch == LLM_ARCH_RICURSIVE) {
        std::vector<float> swiglu_clamp;
        swiglu_clamp.reserve(n_layer);
        for (uint32_t il = 0; il < n_layer; il++) {
            // the random weight scales keep the FFN activations small, a small limit still clamps so the roundtrip checks the per-layer values
            swiglu_clamp.push_back(il % 3 == 1 ? 0.0f : 1e-3f);
        }
        ms.add_kv(LLM_KV_EMBEDDING_SCALE, 16.0f);
        ms.add_kv(LLM_KV_SWIGLU_CLAMP,    swiglu_clamp);
    }

    if (arch == LLM_ARCH_METIS16) {
        ms.add_kv(LLM_KV_METIS_PASS_COUNT,               uint32_t(2));
        ms.add_kv(LLM_KV_HYPER_CONNECTION_COUNT,         uint32_t(4));
        ms.add_kv(LLM_KV_METIS_MEMORY_LENGTH,            uint32_t(64));
        ms.add_kv(LLM_KV_METIS_ROUTE_LENGTH,             uint32_t(32));
        ms.add_kv(LLM_KV_ATTENTION_PASS_LORA_RANK,       uint32_t(8));
        ms.add_kv(LLM_KV_METIS_CONTINUATION_LOGIT_LIMIT, 4.0f);
        ms.add_kv(LLM_KV_SSM_NORM_EPS,                   1e-5f);
        ms.add_kv(LLM_KV_MOE_LATENT_SIZE,                n_embd/2);
    }

    if (arch == LLM_ARCH_LIMITE) {
        ms.add_kv(LLM_KV_ATTENTION_SCALE,             0.1f);
        ms.add_kv(LLM_KV_ATTENTION_XSA_EPS,           1e-4f);
        ms.add_kv(LLM_KV_FINAL_LOGIT_SIGMOID_CAPPING, std::vector<float>({23.0f, 5.0f, 7.5f}));
        ms.add_kv(LLM_KV_MUDD_FEED_FORWARD_LENGTH,    uint32_t(8));
        ms.add_kv(LLM_KV_MUDD_TAP_COUNT,              uint32_t(2));
        ms.add_kv(LLM_KV_MUDD_TAP_INDICES,            std::vector<int32_t>({-1, -1, -1, -1, 0, 2, 1, 3}));
    }

    if (arch == LLM_ARCH_INKLING2 || arch == LLM_ARCH_INKLING2_LOOP) {
        const bool loop = arch == LLM_ARCH_INKLING2_LOOP;
        ms.add_kv(LLM_KV_ATTENTION_RELATIVE_LENGTH,   uint32_t(4));
        ms.add_kv(LLM_KV_ATTENTION_RELATIVE_EXTENT,   uint32_t(16));
        ms.add_kv(LLM_KV_ATTENTION_QK_CLIP,           0.25f);
        ms.add_kv(LLM_KV_ATTENTION_RELATIVE_CLIP,     0.1f);
        ms.add_kv(LLM_KV_ATTENTION_LOG_SCALE_FLOOR,   uint32_t(4));
        ms.add_kv(LLM_KV_ATTENTION_LOG_SCALE_ALPHA,   0.1f);
        ms.add_kv(LLM_KV_ATTN_RES_BLOCK_SIZE,         uint32_t(2));
        if (loop) {
            // prelude 0, core 1, coda 2; the loader adds slot 3 for the second pass over the core
            ms.add_kv(LLM_KV_LOOP_START,     uint32_t(1));
            ms.add_kv(LLM_KV_LOOP_END,       uint32_t(2));
            ms.add_kv(LLM_KV_LOOP_COUNT,     uint32_t(2));
            ms.add_kv(LLM_KV_LOOP_GATE_RANK, uint32_t(8));
            ms.add_kv(LLM_KV_LOOP_VARYING,   false);
        }
        ms.add_kv(LLM_KV_SHORTCONV_L_CACHE,           uint32_t(4));
        ms.add_kv(LLM_KV_VOCAB_SIZE,                  n_vocab + 2);
        ms.add_kv(LLM_KV_VOCAB_SIZE_UNPADDED,         n_vocab);
        ms.add_kv(LLM_KV_ACTIVATION_SITU_BETA,        0.2f);
        ms.add_kv(LLM_KV_ACTIVATION_SITU_LINEAR_BETA, 0.3f);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_SCALE,        8.0f);
        ms.add_kv(LLM_KV_FINAL_LOGIT_SOFTCAPPING,     30.0f);
        ms.add_kv(LLM_KV_EXPERT_COUNT,                uint32_t(4));
        ms.add_kv(LLM_KV_EXPERT_USED_COUNT,           uint32_t(2));
        std::vector<bool> pattern(n_layer);
        for (uint32_t i = 0; i < n_layer; ++i) {
            pattern[i] = i % 2 == 0;
        }
        std::vector<uint8_t> values(pattern.begin(), pattern.end());
        gguf_set_arr_data(ret.get(), llama_arch_kv_name(arch, LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN).c_str(), GGUF_TYPE_BOOL, values.data(), values.size());
    }

    // dummy tokenizer: token ids are derived from fixed-size chunks and detokenized as hex ids
    {
        std::vector<std::string> tokenizer_list(n_vocab);
        std::vector<float>       tokenizer_scores(n_vocab, 0.0f);

        ms.add_kv(LLM_KV_TOKENIZER_MODEL,         "test");
        for (uint32_t i = 0; i < n_vocab; i++) {
            tokenizer_list[i] = "tok_" + std::to_string(i);
        }
        ms.add_kv(LLM_KV_TOKENIZER_LIST,   tokenizer_list);
        ms.add_kv(LLM_KV_TOKENIZER_SCORES, tokenizer_scores);
    }

    // ms.add_kv(LLM_KV_DENSE_2_FEAT_OUT,     n_embd);
    // ms.add_kv(LLM_KV_DENSE_3_FEAT_IN,      n_embd);

    if (moe) {
        ms.add_kv(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, n_ff);
        ms.add_kv(LLM_KV_EXPERT_SHARED_FEED_FORWARD_LENGTH, n_ff / 2);  // distinct from n_ff so a saver key-clobber surfaces on reload
        // a latent width distinct from n_ff_exp catches a transposed routed_down / routed_up
        ms.add_kv(LLM_KV_EXPERT_LATENT_LENGTH,       arch == LLM_ARCH_HY_V4_FLASH ? uint32_t(64) : n_ff);
        ms.add_kv(LLM_KV_INTERLEAVE_MOE_LAYER_STEP,  uint32_t(2));
        // with more experts than a ubatch uses, the copy of the used experts in host memory skips some of them
        ms.add_kv(LLM_KV_EXPERT_COUNT,               uint32_t(host_experts_test(arch) ? 64 : arch == LLM_ARCH_CLOVER_MOE ? 4 : 2));
        ms.add_kv(LLM_KV_EXPERT_USED_COUNT,          uint32_t(arch == LLM_ARCH_ZAYA1 ? 1 : 2)); // ZAYA routes top-1
        ms.add_kv(LLM_KV_EXPERT_SHARED_COUNT,        uint32_t(1));

        uint32_t gating_func = 2;
        switch (arch) {
            case LLM_ARCH_MELLUM:
                gating_func = 1;
                break;
            case LLM_ARCH_DEEPSEEK4:
            case LLM_ARCH_DEEPSEEK41:
                gating_func = 4;
                break;
            default:
                break;
        }

        ms.add_kv(LLM_KV_EXPERT_GATING_FUNC,         gating_func); // sigmoid : softmax : sqrtsoftplus
        ms.add_kv(LLM_KV_EXPERT_GROUP_SCALE,         1.0f);
        ms.add_kv(LLM_KV_EXPERTS_PER_GROUP,          uint32_t(1));
        if (arch == LLM_ARCH_FLINT) {
            ms.add_kv(LLM_KV_EXPERT_WEIGHTS_NORM, true);
        }
        if (arch == LLM_ARCH_K2_HORIZON) {
            ms.add_kv(LLM_KV_ATTENTION_VALUE_EXPERT_COUNT,      uint32_t(2));
            ms.add_kv(LLM_KV_ATTENTION_VALUE_EXPERT_USED_COUNT, uint32_t(2));
        }
    }

    if (arch == LLM_ARCH_BEAM) {
        ms.add_kv(LLM_KV_EXPERT_COUNT,            uint32_t(8));
        ms.add_kv(LLM_KV_EXPERT_GROUP_COUNT,      uint32_t(4));
        ms.add_kv(LLM_KV_EXPERT_GROUP_USED_COUNT, uint32_t(2));
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_SCALE,    2.5f);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_NORM,     true);
    }

    if (arch == LLM_ARCH_MAION_CODER) {
        ms.add_kv(LLM_KV_MOE_LATENT_SIZE, n_embd / 2);
        ms.add_kv(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, std::vector<uint32_t>{n_ff, n_ff / 2, n_ff, n_ff});
    }

    if (arch == LLM_ARCH_ZONOS3) {
        ms.add_kv(LLM_KV_MOE_LATENT_SIZE,            n_embd / 2);
        ms.add_kv(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, n_ff);
    }

    ms.add_kv(LLM_KV_POSNET_EMBEDDING_LENGTH,   n_embd);
    ms.add_kv(LLM_KV_POSNET_BLOCK_COUNT,        n_layer);
    ms.add_kv(LLM_KV_CONVNEXT_EMBEDDING_LENGTH, n_embd);
    ms.add_kv(LLM_KV_CONVNEXT_BLOCK_COUNT,      n_layer);
    ms.add_kv(LLM_KV_XIELU_ALPHA_N,             1.0f);
    ms.add_kv(LLM_KV_XIELU_ALPHA_P,             1.0f);
    ms.add_kv(LLM_KV_XIELU_BETA,                1.0f);
    ms.add_kv(LLM_KV_XIELU_EPS,                 1.0e-7f);
    ms.add_kv(LLM_KV_SSM_INNER_SIZE,            arch == LLM_ARCH_QWEN3NEXT || arch == LLM_ARCH_QWEN35 || arch == LLM_ARCH_QWEN35MOE || arch == LLM_ARCH_QWEN4EXP || arch == LLM_ARCH_CLOVER_MOE || arch == LLM_ARCH_ZONOS3 ? 256 : 2*n_embd);
    ms.add_kv(LLM_KV_ROUTER_HIDDEN_SIZE,        n_embd);
    ms.add_kv(LLM_KV_SSM_CONV_KERNEL,           uint32_t(arch == LLM_ARCH_ZAYA1 ? 2 : 4)); // ZAYA CCA convs have kernel 2
    ms.add_kv(LLM_KV_SSM_STATE_SIZE,            uint32_t(128));
    ms.add_kv(LLM_KV_SSM_TIME_STEP_RANK,        n_head);
    ms.add_kv(LLM_KV_SSM_GROUP_COUNT,           arch == LLM_ARCH_PLAMO2 ? 0 : uint32_t(2));
    ms.add_kv(LLM_KV_KDA_HEAD_DIM,              uint32_t(128));
    ms.add_kv(LLM_KV_KDA_SAFE_GATE,             true);
    ms.add_kv(LLM_KV_KDA_GATE_LOWER_BOUND,      -5.0f);
    if (arch == LLM_ARCH_BAILINGMOE3) {
        std::vector<float> clamp_exp;
        std::vector<float> clamp_shexp;
        for (uint32_t il = 0; il < n_layer; il++) {
            clamp_exp  .push_back(il % 2 ? 4.0f : 0.0f);
            clamp_shexp.push_back(il % 2 ? 5.0f : 0.0f);
        }
        ms.add_kv(LLM_KV_SWIGLU_CLAMP_EXP,   clamp_exp);
        ms.add_kv(LLM_KV_SWIGLU_CLAMP_SHEXP, clamp_shexp);
    }
    ms.add_kv(LLM_KV_WKV_HEAD_SIZE,               n_embd/n_head);
    ms.add_kv(LLM_KV_SHORTCONV_L_CACHE,           uint32_t(3));
    ms.add_kv(LLM_KV_RESIDUAL_SCALE,              3.5565588200778455f);
    // the inkling2_loop core boundaries must be multiples of the block size
    ms.add_kv(LLM_KV_ATTN_RES_BLOCK_SIZE,         uint32_t(arch == LLM_ARCH_INKLING2_LOOP ? 1 : 12));
    ms.add_kv(LLM_KV_ACTIVATION_SITU_BETA,        4.0f);
    ms.add_kv(LLM_KV_ACTIVATION_SITU_LINEAR_BETA, 25.0f);
    ms.add_kv(LLM_KV_KDA_GATE_LOWER_BOUND,        -5.0f);

    for (uint32_t il = 0; il < n_layer; il++) {
        ggml_tensor t;
        memset(&t, 0, sizeof(ggml_tensor));
        t.type = GGML_TYPE_F16;
        ggml_format_name(&t, "conv%" PRIu32 "d.weight", il);
        gguf_add_tensor(ms.gguf_ctx, &t);
        ggml_format_name(&t, "posnet.%" PRIu32 ".conv1.weight", il);
        gguf_add_tensor(ms.gguf_ctx, &t);
        ggml_format_name(&t, "posnet.%" PRIu32 ".conv2.weight", il);
        gguf_add_tensor(ms.gguf_ctx, &t);
        ggml_format_name(&t, "convnext.%" PRIu32 ".dw.weight", il);
        gguf_add_tensor(ms.gguf_ctx, &t);
    }
    return ret;
}

static bool silent_model_load_progress(float /*progress*/, void * /*user_data*/) {
    return true;
}

// a new empty file in the temporary directory, made by mkstemps so that no other user can create it first (Windows: a counter)
static std::string get_tmp_gguf_path() {
#ifndef _WIN32
    const std::string tmpl = (std::filesystem::temp_directory_path() / "test-llama-archs-XXXXXX.gguf").string();
    std::string path = tmpl;
    const int fd = mkstemps(path.data(), 5);
    if (fd < 0) {
        throw std::runtime_error("failed to create " + tmpl);
    }
    close(fd);
    return path;
#else
    static size_t id = 0;
    return (std::filesystem::temp_directory_path() / ("test-llama-archs-" + std::to_string(++id) + ".gguf")).string();
#endif
}

static llama_model_ptr get_model(
        struct gguf_context * gguf_ctx, FILE * file, const size_t seed, const float stdev,
        const std::vector<ggml_backend_dev_t> & devs,
        const llama_split_mode split_mode = LLAMA_SPLIT_MODE_LAYER,
        const llama_model_tensor_buft_override * tensor_buft_overrides = nullptr, const bool load_mtp = false) {
    GGML_ASSERT((gguf_ctx == nullptr) != (file == nullptr));
    llama_model_params model_params = llama_model_default_params();
    model_params.progress_callback = silent_model_load_progress;
    model_params.load_mtp = load_mtp;
    std::vector<ggml_backend_dev_t> devs_copy = devs;
    devs_copy.push_back(nullptr);
    model_params.devices = devs_copy.data();
    model_params.split_mode = split_mode;
    model_params.tensor_buft_overrides = tensor_buft_overrides;

    tensor_data_params tensor_params = { seed, stdev };
    llama_model_ptr model(gguf_ctx != nullptr ?
        llama_model_init_from_user(gguf_ctx, set_tensor_data, &tensor_params, model_params) :
        llama_model_load_from_file_ptr(file, model_params));
    if (!model) {
        throw std::runtime_error("failed to create llama model");
    }
    return model;
}

static std::pair<llama_model_ptr, llama_context_ptr> get_model_and_ctx(
        struct gguf_context * gguf_ctx, FILE * file, const size_t seed, const float stdev,
        const std::vector<ggml_backend_dev_t> & devs,
        const llama_split_mode split_mode = LLAMA_SPLIT_MODE_LAYER, bool encode = false,
        const llama_model_tensor_buft_override * tensor_buft_overrides = nullptr, const size_t moe_cache_size = 0) {
    llama_model_ptr model = get_model(gguf_ctx, file, seed, stdev, devs, split_mode, tensor_buft_overrides);

    llama_context_params ctx_params = llama_context_default_params();
    ctx_params.n_ctx = 0;
    ctx_params.n_threads = 4;
    ctx_params.n_threads_batch = 4;
    if (!encode) {
        ctx_params.n_ubatch = 64;
    }
    if (moe_cache_size > 0) {
        // the MoE cache is only used for small ubatches
        ctx_params.moe_cache_size = moe_cache_size;
        ctx_params.n_ubatch = 2;
    }

    llama_context_ptr lctx(llama_init_from_model(model.get(), ctx_params));
    if (!lctx) {
        throw std::runtime_error("failed to create llama context");
    }
    return std::make_pair(std::move(model), std::move(lctx));
}

static std::vector<float> get_logits(
        llama_model * model, llama_context * lctx, const std::vector<llama_token> & tokens, bool encode = false) {
    const uint32_t n_vocab  = llama_vocab_n_tokens(llama_model_get_vocab(model));
    const uint32_t n_ctx    = llama_n_ctx(lctx);
    const uint32_t n_tokens = tokens.size();
    common_batch batch(lctx);
    GGML_ASSERT(n_tokens <= n_ctx);
    for (uint32_t pos = 0; pos < n_tokens; pos++) {
        batch.add(tokens[pos], pos, 0, true);
    }
    if (encode) {
        if (llama_process(lctx, LLAMA_PROCESS_TYPE_ENCODE, batch.get())) {
            throw std::runtime_error("failed to encode batch");
        }
    }
    if (llama_process(lctx, LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
        throw std::runtime_error("failed to decode batch");
    }

    std::vector<float> ret;
    ret.reserve(n_tokens*n_vocab);
    for (uint32_t i = 0; i < n_tokens; i++) {
        const float * logits_ith = llama_get_logits_ith(lctx, i);
        for (uint32_t j = 0; j < n_vocab; j++) {
            ret.push_back(logits_ith[j]);
        }
    }
    return ret;
}

// entries [n/4, n/2) are embd rows, decoded either as token/embd/token chunks or as one mixed batch
// returns the llama_process() error code
static int32_t get_logits_mixed(
        llama_model * model, llama_context * lctx, const std::vector<llama_token> & tokens, const std::vector<float> & embd, bool mixed,
        std::vector<float> & ret) {
    const uint32_t n_vocab  = llama_vocab_n_tokens(llama_model_get_vocab(model));
    const uint32_t n_embd   = llama_model_n_embd_inp(model);
    const uint32_t n_tokens = tokens.size();
    const uint32_t i_embd_0 = n_tokens/4;
    const uint32_t i_embd_1 = n_tokens/2;

    const std::vector<uint32_t> bounds = mixed
        ? std::vector<uint32_t>{0, n_tokens}
        : std::vector<uint32_t>{0, i_embd_0, i_embd_1, n_tokens};

    llama_memory_clear(llama_get_memory(lctx), true);
    llama_batch_ext_ptr batch(llama_batch_ext_init(lctx));

    ret.clear();
    ret.reserve(n_tokens*n_vocab);
    for (size_t c = 0; c + 1 < bounds.size(); c++) {
        llama_batch_ext_clear(batch.get());
        for (uint32_t i = bounds[c]; i < bounds[c + 1]; i++) {
            const bool is_embd = i >= i_embd_0 && i < i_embd_1;
            const int32_t idx = is_embd
                ? llama_batch_ext_add_embd(batch.get(), 0, { embd.data() + (size_t) (i - i_embd_0)*n_embd, 1, n_embd })
                : llama_batch_ext_add_token(batch.get(), 0, tokens[i]);
            GGML_ASSERT(idx >= 0);
            const llama_pos pos[4] = { (llama_pos) i, (llama_pos) i, (llama_pos) i, 0 };
            llama_batch_ext_set_pos(batch.get(), idx, pos);
            llama_batch_ext_set_output_logits(batch.get(), idx, true);
        }
        const int32_t err = llama_process(lctx, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        if (err != 0) {
            return err;
        }
        for (uint32_t i = 0; i < bounds[c + 1] - bounds[c]; i++) {
            const float * logits_ith = llama_get_logits_ith(lctx, i);
            ret.insert(ret.end(), logits_ith, logits_ith + n_vocab);
        }
    }
    return 0;
}

static bool check_causal_attn_toggle(
        llama_model * model, llama_context * lctx, const std::vector<llama_token> & tokens) {
    const uint32_t n_vocab  = llama_vocab_n_tokens(llama_model_get_vocab(model));
    const uint32_t n_past   = tokens.size();
    const uint32_t n_ubatch = llama_n_ubatch(lctx);

    GGML_ASSERT(n_past + n_ubatch/2 + n_ubatch <= llama_n_ctx(lctx));

    llama_set_causal_attn(lctx, false);

    common_batch batch(lctx);

    bool ok = true;
    uint32_t pos = n_past;
    for (const uint32_t n_tokens : { n_ubatch/2, n_ubatch }) {
        batch.clear();
        for (uint32_t i = 0; i < n_tokens; i++) {
            batch.add(tokens[i], pos++, 0, true);
        }

        const int32_t rc = llama_process(lctx, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        if (rc != 0) {
            LOG_ERR("%s: n_tokens=%u: llama_process returned %d\n", __func__, n_tokens, rc);
            ok = false;
            break;
        }

        const float * logits = llama_get_logits_ith(lctx, n_tokens - 1);
        if (logits == nullptr) {
            LOG_ERR("%s: n_tokens=%u: no logits\n", __func__, n_tokens);
            ok = false;
            break;
        }
        for (uint32_t j = 0; j < n_vocab; j++) {
            if (std::isnan(logits[j])) {
                LOG_ERR("%s: n_tokens=%u: nan logit\n", __func__, n_tokens);
                ok = false;
                break;
            }
        }
    }

    return ok;
}

// speculative decoding: each step decodes a token and 0 to n_draft_max drafts, then rejects the drafts
// the logits of the token must match a decode without drafts
static double check_draft_rollback(llama_model * model, const std::vector<llama_token> & tokens, const std::vector<float> & logits_ref) {
    const uint32_t n_vocab     = llama_vocab_n_tokens(llama_model_get_vocab(model));
    const uint32_t n_tokens    = tokens.size();
    const uint32_t n_draft_max = 2;

    llama_context_params ctx_params = llama_context_default_params();
    ctx_params.n_ctx           = 0;
    ctx_params.n_threads       = 4;
    ctx_params.n_threads_batch = 4;
    ctx_params.n_ubatch        = 64;
    ctx_params.n_rs_seq        = n_draft_max;

    llama_context_ptr lctx(llama_init_from_model(model, ctx_params));
    if (!lctx) {
        throw std::runtime_error("failed to create llama context");
    }

    common_batch batch(lctx.get());
    for (uint32_t pos = 0; pos < n_tokens/2; pos++) {
        batch.add(tokens[pos], pos, 0, false);
    }
    if (llama_process(lctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
        throw std::runtime_error("failed to decode batch");
    }

    std::vector<float> logits;
    std::vector<float> ref;
    for (uint32_t pos = n_tokens/2; pos < n_tokens; pos++) {
        batch.clear();
        batch.add(tokens[pos], pos, 0, true);
        const uint32_t n_draft = pos % (n_draft_max + 1);
        for (uint32_t i = 1; i <= n_draft; i++) {
            batch.add((tokens[pos] + i) % n_vocab, pos + i, 0, true);
        }
        if (llama_process(lctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
            throw std::runtime_error("failed to decode batch");
        }

        const float * logits_ith = llama_get_logits_ith(lctx.get(), 0);
        logits.insert(logits.end(), logits_ith, logits_ith + n_vocab);
        ref.insert(ref.end(), logits_ref.begin() + (size_t) pos*n_vocab, logits_ref.begin() + (size_t) (pos + 1)*n_vocab);

        if (!llama_memory_seq_rm(llama_get_memory(lctx.get()), 0, pos + 1, -1)) {
            throw std::runtime_error("failed to reject the drafts");
        }
    }

    return nmse(ref, logits);
}

static bool moe_mandatory(const llm_arch arch) {
    switch (arch) {
        case LLM_ARCH_FLINT:
        case LLM_ARCH_ZAYA1:
        case LLM_ARCH_LLAMA4:
        case LLM_ARCH_MAION_CODER:
        case LLM_ARCH_COHERE2MOE:
        case LLM_ARCH_GROK:
        case LLM_ARCH_QWEN2MOE:
        case LLM_ARCH_QWEN3MOE:
        case LLM_ARCH_QWEN3NEXT:
        case LLM_ARCH_QWEN3VLMOE:
        case LLM_ARCH_QWEN35MOE:
        case LLM_ARCH_CLOVER_MOE:
        case LLM_ARCH_QWEN4EXP:
        case LLM_ARCH_PHIMOE:
        case LLM_ARCH_DBRX:
        case LLM_ARCH_OLMOE:
        case LLM_ARCH_ARCTIC:
        case LLM_ARCH_DEEPSEEK:
        case LLM_ARCH_DEEPSEEK2:
        case LLM_ARCH_DEEPSEEK32:
        case LLM_ARCH_DOTS3NOTE:
        case LLM_ARCH_DEEPSEEK4:
        case LLM_ARCH_DEEPSEEK41:
        case LLM_ARCH_XING4_0:
        case LLM_ARCH_GLM4_MOE:
        case LLM_ARCH_GLM_DSA:
        case LLM_ARCH_EXAONE_MOE:
        case LLM_ARCH_BAILINGMOE:
        case LLM_ARCH_BAILINGMOE2:
        case LLM_ARCH_BAILINGMOE3:
        case LLM_ARCH_DOTS1:
        case LLM_ARCH_AFMOE:
        case LLM_ARCH_BEAM:
        case LLM_ARCH_ERNIE4_5:
        case LLM_ARCH_ERNIE4_5_MOE:
        case LLM_ARCH_HUNYUAN_MOE:
        case LLM_ARCH_HY_V3:
        case LLM_ARCH_HY_V4:
        case LLM_ARCH_HY_V4_FLASH:
        case LLM_ARCH_OPENAI_MOE:
        case LLM_ARCH_LFM2MOE:
        case LLM_ARCH_SMALLTHINKER:
        case LLM_ARCH_LLADA_MOE:
        case LLM_ARCH_GROVEMOE:
        case LLM_ARCH_MINIMAX_01:
        case LLM_ARCH_MINIMAX_M2:
        case LLM_ARCH_MINIMAX_M3:
        case LLM_ARCH_RND1:
        case LLM_ARCH_PADDLEOCR:
        case LLM_ARCH_MIMO2:
        case LLM_ARCH_KIMI_LINEAR:
        case LLM_ARCH_KIMI_K3:
        case LLM_ARCH_KIMI_K31:
        case LLM_ARCH_RAON1_MINI:
        case LLM_ARCH_GLM5_NEXT:
        case LLM_ARCH_STEP35:
        case LLM_ARCH_MISTRAL4:
        case LLM_ARCH_MISTRAL_LARGE4:
        case LLM_ARCH_MELLUM:
        case LLM_ARCH_LAGUNA:
        case LLM_ARCH_MAPLE:
        case LLM_ARCH_MUSE_SPARK:
        case LLM_ARCH_KOLIBRI1:
        case LLM_ARCH_METIS16:
        case LLM_ARCH_ZONOS3:
        case LLM_ARCH_INKLING2:
        case LLM_ARCH_INKLING2_LOOP:
            return true;
        default:
            return false;
    }
}

static bool moe_implemented(const llm_arch arch) {
    if (moe_mandatory(arch)) {
        return true;
    }
    switch (arch) {
        case LLM_ARCH_LLAMA:
        case LLM_ARCH_REFACT:
        case LLM_ARCH_MINICPM:
        case LLM_ARCH_GRANITE:
        case LLM_ARCH_GRANITE_MOE:
        case LLM_ARCH_MISTRAL3:
        case LLM_ARCH_LLAMA_EMBED:
        case LLM_ARCH_K2_HORIZON:
            return true;
        default:
            return false;
    }
}

static bool arch_supported(const llm_arch arch) {
    if (arch == LLM_ARCH_CLIP || arch == LLM_ARCH_GPTJ || arch == LLM_ARCH_UNKNOWN) {
        return false; // These models don't have usable implementations.
    }
    if (arch == LLM_ARCH_CHAMELEON) {
        return false; // Only half-implemented and to be removed in the future.
    }
    if (arch == LLM_ARCH_WAVTOKENIZER_DEC) {
        return false; // FIXME CUDA backend crashes.
    }
    if (arch == LLM_ARCH_GRANITE_SWITCH) {
        return false; // FIXME adapter fixture
    }
    if (arch == LLM_ARCH_LLAMA_EMBED || arch == LLM_ARCH_GEMMA_EMBEDDING || arch == LLM_ARCH_GEMMA_EMBEDDING2 || arch == LLM_ARCH_T5ENCODER) {
        return false; // FIXME Embedding (?) models produce inconsistent results.
    }
    if (arch == LLM_ARCH_RWKV6 || arch == LLM_ARCH_RWKV6QWEN2 || arch == LLM_ARCH_RWKV7 || arch == LLM_ARCH_ARWKV7) {
        return false; // FIXME RWKV models hang indefinitely.
    }
    if (arch == LLM_ARCH_BERT || arch == LLM_ARCH_MODERN_BERT || arch == LLM_ARCH_NOMIC_BERT || arch == LLM_ARCH_NOMIC_BERT_MOE ||
            arch == LLM_ARCH_NEO_BERT || arch == LLM_ARCH_JINA_BERT_V2 || arch == LLM_ARCH_JINA_BERT_V3 || arch == LLM_ARCH_EUROBERT) {
        return false; // TODO vocab
    }
    if (arch == LLM_ARCH_KOKORO || arch == LLM_ARCH_TINY_VOCA) {
        return false; // TODO encoder without memory, a sequence must fit in one ubatch
    }
    if (arch == LLM_ARCH_PLM) {
        return false; // TODO tensor shapes
    }
    if (arch == LLM_ARCH_CLEF || arch == LLM_ARCH_VLLM_DECISION2) {
        return false; // TODO decision head tensors
    }
    if (arch == LLM_ARCH_DEEPSEEK2OCR) {
        return false;
    }
    // FIXME: these hit scheduler/view-backed-output issues with WebGPU on CI.
#ifdef GGML_USE_WEBGPU
    if (arch == LLM_ARCH_DEEPSEEK32 || arch == LLM_ARCH_GLM_DSA || arch == LLM_ARCH_DOTS3NOTE || arch == LLM_ARCH_QWEN4EXP ||
            arch == LLM_ARCH_HY_V4 || arch == LLM_ARCH_HY_V4_FLASH) {
        return false;
    }
#endif // GGML_USE_WEBGPU

    // FIXME: jamba produces incorrect output (~0.55 NMSE vs CPU) on the HIP
    // backend on RDNA3.5 (gfx1151); the SSM kernels need investigation.
#ifdef GGML_USE_HIP
    if (arch == LLM_ARCH_JAMBA) {
        return false;
    }
#endif // GGML_USE_HIP

    return true;
}

// the architectures whose test model can carry one MTP layer (nextn), for --mtp
static bool mtp_implemented(const llm_arch arch) {
    return arch == LLM_ARCH_QWEN35MOE || arch == LLM_ARCH_QWEN4EXP;
}

// --mtp: the logits of the target context and of the MTP draft context (h rows of zeros) for tokens (CPU)
static std::vector<float> mtp_logits(llama_model * model, const std::vector<llama_token> & tokens) {
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx           = 256;
    cp.n_threads       = 4;
    cp.n_threads_batch = 4;
    cp.n_ubatch        = 64;
    llama_context_ptr ctx_tgt(llama_init_from_model(model, cp));
    if (!ctx_tgt) {
        throw std::runtime_error("failed to create the target context");
    }
    cp.ctx_type  = LLAMA_CONTEXT_TYPE_MTP;
    cp.ctx_other = ctx_tgt.get();
    llama_context_ptr ctx_dft(llama_init_from_model(model, cp));
    if (!ctx_dft) {
        throw std::runtime_error("failed to create the MTP context");
    }

    std::vector<float> res = get_logits(model, ctx_tgt.get(), tokens);
    const uint32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    const std::vector<float> h(llama_model_n_embd_out(model), 0.0f);
    common_batch batch(ctx_dft.get());
    for (size_t i = 0; i < tokens.size(); i++) {
        const int32_t idx = batch.add(tokens[i], (llama_pos) i, 0, true);
        batch.set_embd_state(idx, { h.data(), 1, h.size() });
    }
    if (llama_process(ctx_dft.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
        throw std::runtime_error("failed to decode the draft batch");
    }
    for (size_t i = 0; i < tokens.size(); i++) {
        const float * logits = llama_get_logits_ith(ctx_dft.get(), (int32_t) i);
        res.insert(res.end(), logits, logits + n_vocab);
    }
    return res;
}

// --mtp: the file saved from model loads with its MTP layer and gives the logits of model, target and draft (CPU)
static bool mtp_roundtrip_ok(llama_model * model, const std::string & path, const size_t seed, const float stdev) {
    FILE * file = fopen(path.c_str(), "rb");
    GGML_ASSERT(file != nullptr);
    llama_model_ptr loaded;
    try {
        loaded = get_model(nullptr, file, seed, stdev, {}, LLAMA_SPLIT_MODE_LAYER, nullptr, true);
    } catch (const std::exception & err) {
        LOG_ERR("%s: %s: %s\n", __func__, path.c_str(), err.what());
    }
    fclose(file);
    if (!loaded) {
        return false;
    }
    const std::vector<llama_token> tokens = get_tokens(32, llama_vocab_n_tokens(llama_model_get_vocab(model)), seed);
    return mtp_logits(model, tokens) == mtp_logits(loaded.get(), tokens);
}

static int save_models(const std::string & arch_filter, const size_t seed, const float stdev, const int verbosity, const std::string & dir,
        const bool mtp) {
    struct user_data_t {
        struct {
            ggml_log_callback callback;
            void * user_data;
        } log_old;

        int verbosity;

        user_data_t(int verbosity) : verbosity(verbosity) {
            llama_log_get(&log_old.callback, &log_old.user_data);
        }
    };
    user_data_t ud(verbosity);

    llama_log_set([](ggml_log_level level, const char * text, void * user_data) {
        const user_data_t * ud = (const user_data_t *) user_data;
        int verbosity = common_log_get_verbosity(level);
        if (verbosity <= ud->verbosity) {
            ud->log_old.callback(level, text, ud->log_old.user_data);
        }
    }, &ud);

    size_t n_failed = 0;
    for (const llm_arch & arch : llama_arch_all()) {
        if (arch == LLM_ARCH_UNKNOWN) {
            continue;
        }
        if (!arch_matches(arch_filter, arch)) {
            continue;
        }
        if (arch == LLM_ARCH_EAGLE3 || arch == LLM_ARCH_DFLASH || arch == LLM_ARCH_GEMMA4_ASSISTANT) {
            continue;
        }
        if (mtp && !mtp_implemented(arch)) {
            continue;
        }
        for (bool moe : {false, true}) {
            if (moe && !moe_implemented(arch)) {
                continue;
            }
            if (!moe && moe_mandatory(arch)) {
                continue;
            }
            if (mtp && !moe) {
                continue;
            }
            if (!llama_arch_supports_save(arch) || !arch_supported(arch)) {
                LOG_INF("%s: %s model (%s) is unsupported, skipping\n", __func__, llama_arch_name(arch), moe ? "MoE" : "dense");
                continue;
            }
            gguf_context_ptr gguf_ctx = get_gguf_ctx(arch, moe, 0, mtp ? 1 : 0);
            llama_model_ptr model = get_model(gguf_ctx.get(), nullptr, seed, stdev, {}, LLAMA_SPLIT_MODE_LAYER, nullptr, mtp);
            const std::string path = dir + "/" + llama_arch_name(arch) + (moe ? (mtp ? "-moe-mtp.gguf" : "-moe.gguf") : "-dense.gguf");
            LOG_INF("%s: '%s %s' -> %s ...", __func__, llama_arch_name(arch), moe ? "MoE" : "dense", path.c_str());
            llama_model_save_to_file(model.get(), path.c_str());
            const std::uintmax_t size = std::filesystem::file_size(path);
            LOG_CNT(" (%.2f MB)\n", (double) size / (1024.0 * 1024.0));
            if (mtp) {
                const bool ok = mtp_roundtrip_ok(model.get(), path, seed, stdev);
                LOG_INF("%s: %s: the saved file loads with its MTP layer, the same target and draft logits: %s\n", __func__, path.c_str(), ok ? "OK" : "FAIL");
                n_failed += !ok;
            }
        }
    }
    llama_log_set(ud.log_old.callback, ud.log_old.user_data);
    return n_failed == 0 ? 0 : 1;
}

// the CPU and the GPU of an Apple SoC carry the same description, the name tells them apart (CPU, MTL0)
static std::string get_device_label(ggml_backend_dev_t dev) {
    const char * desc = ggml_backend_dev_description(dev);
    const char * name = ggml_backend_dev_name(dev);

    if (strcmp(desc, name) == 0) {
        return desc;
    }

    return std::string(desc) + " (" + name + ")";
}

static int test_backends(const std::string & arch_filter, const size_t seed, const float stdev, const int verbosity, const char * target_backend) {
    struct user_data_t {
        struct {
            ggml_log_callback callback;
            void * user_data;
        } log_old;

        int verbosity;

        user_data_t(int verbosity) : verbosity(verbosity) {
            llama_log_get(&log_old.callback, &log_old.user_data);
        }
    };
    user_data_t ud(verbosity);

    llama_log_set([](ggml_log_level level, const char * text, void * user_data) {
        const user_data_t * ud = (const user_data_t *) user_data;
        int verbosity = common_log_get_verbosity(level);
        if (verbosity <= ud->verbosity) {
            ud->log_old.callback(level, text, ud->log_old.user_data);
        }
    }, &ud);

    const std::vector<llama_token> tokens = get_tokens(128, 128, seed);

    struct device_config {
        std::vector<ggml_backend_dev_t> devs;
        std::string                     label;
        llama_split_mode                split_mode;
        bool                            host_experts; // keep the experts in host memory, see host_experts_test
        size_t                          moe_cache_size;

        device_config(std::vector<ggml_backend_dev_t> devs, std::string name, llama_split_mode split_mode, bool host_experts = false, size_t moe_cache_size = 0)
            : devs(std::move(devs)), label(std::move(name)), split_mode(split_mode), host_experts(host_experts), moe_cache_size(moe_cache_size) {}
    };

    const llama_model_tensor_buft_override host_experts_overrides[] = {
        { LLM_FFN_EXPS_REGEX, ggml_backend_cpu_buffer_type() },
        { nullptr, nullptr },
    };

    std::vector<device_config> dev_configs;
    size_t max_device_label_length = 4;
    {
        std::vector<ggml_backend_dev_t> devices_meta;
        {
            const size_t device_count = ggml_backend_dev_count();
            for (size_t i = 0; i < device_count; i++) {
                ggml_backend_dev_t dev = ggml_backend_dev_get(i);
                if (target_backend != nullptr && strcmp(target_backend, ggml_backend_dev_name(dev)) != 0) {
                    continue;
                }
                dev_configs.emplace_back(std::vector<ggml_backend_dev_t>{dev}, get_device_label(dev), LLAMA_SPLIT_MODE_LAYER);
                max_device_label_length = std::max(max_device_label_length, dev_configs.back().label.length());

                // cpu-based devices cannot be used in tensor split mode
                if (ggml_backend_dev_buffer_type(dev) != ggml_backend_cpu_buffer_type()) {
                    devices_meta.push_back(dev);
                }
            }
        }

        if (target_backend == nullptr) {
            dev_configs.emplace_back(devices_meta, "Meta", LLAMA_SPLIT_MODE_TENSOR);
        }

        // the ops that use the experts are offloaded to the first device and the scheduler copies the used experts
        if (!devices_meta.empty()) {
            dev_configs.emplace_back(devices_meta, "Host experts", LLAMA_SPLIT_MODE_LAYER, true);
            max_device_label_length = std::max(max_device_label_length, dev_configs.back().label.length());
        }

        // the ops that use the host experts run on a GPU and read the experts from a cache
        // the cache has only a few slots (4 for 288 KiB experts), so the experts are evicted and uploaded again
        if (!devices_meta.empty()) {
            const enum ggml_backend_dev_type type = ggml_backend_dev_type(devices_meta[0]);
            if (type == GGML_BACKEND_DEVICE_TYPE_GPU || type == GGML_BACKEND_DEVICE_TYPE_IGPU) {
                dev_configs.emplace_back(std::vector<ggml_backend_dev_t>{devices_meta[0]}, "MoE cache", LLAMA_SPLIT_MODE_LAYER, true, 1536*1024);
                max_device_label_length = std::max(max_device_label_length, dev_configs.back().label.length());
                // each GPU caches the layers assigned to it
                if (devices_meta.size() > 1) {
                    dev_configs.emplace_back(devices_meta, "MoE cache, layer split", LLAMA_SPLIT_MODE_LAYER, true, 1536*1024);
                    max_device_label_length = std::max(max_device_label_length, dev_configs.back().label.length());
                }
            }
        }
    }

    size_t max_arch_name_length = 0;
    for (const llm_arch & arch : llama_arch_all()) {
        max_arch_name_length = std::max(max_arch_name_length, strlen(llama_arch_name(arch)));
    }

    const std::string template_header  = std::string("|%" + std::to_string(max_arch_name_length) + "s|%") + std::to_string(max_device_label_length) + "s|%6s|%15s|%9s|%15s|\n";
    const std::string template_row_cfg = std::string("|%" + std::to_string(max_arch_name_length) + "s|%") + std::to_string(max_device_label_length) + "s|%6s|";
    const std::string template_row_res = "%15s %10s|%20s|%15s %10s|\n";

    bool all_ok = true;
    size_t n_tests = 0;
    size_t n_failed = 0;
    common_log_flush(common_log_main());
    LOG(template_header.c_str(), "Model arch.", "Device", "Config", "NMSE vs. CPU", "Roundtrip", "Mixed batch");
    LOG("|");
    for (size_t i = 0; i < max_arch_name_length; i++) {
        LOG("-");
    }
    LOG("|");
    for (size_t i = 0; i < max_device_label_length; i++) {
        LOG("-");
    }
    LOG("|------|---------------|---------|---------------|\n");
    for (const llm_arch & arch : llama_arch_all()) {
        if (arch == LLM_ARCH_UNKNOWN) {
            continue;
        }
        if (!arch_matches(arch_filter, arch)) {
            continue;
        }
        if (arch == LLM_ARCH_EAGLE3 || arch == LLM_ARCH_DFLASH || arch == LLM_ARCH_GEMMA4_ASSISTANT) {
            continue;
        }

        const bool encode = arch == LLM_ARCH_T5 || arch == LLM_ARCH_DREAM || arch == LLM_ARCH_LLADA || arch == LLM_ARCH_LLADA_MOE || arch == LLM_ARCH_RND1;
        for (bool moe : {false, true}) {
            if (moe && !moe_implemented(arch)) {
                continue;
            }
            if (!moe && moe_mandatory(arch)) {
                continue;
            }
            const std::string config_name = moe ? "MoE" : "Dense";
            gguf_context_ptr gguf_ctx = get_gguf_ctx(arch, moe);
            if (arch == LLM_ARCH_BAILINGMOE3) {
                GGML_ASSERT(gguf_remove_key(gguf_ctx.get(), "bailingmoe3.kda.safe_gate") >= 0);
            }
            std::pair<llama_model_ptr, llama_context_ptr> model_and_ctx_cpu;
            std::vector<float> logits_cpu;
            for (device_config & dc : dev_configs) {
                if (dc.host_experts && (!moe || !host_experts_test(arch))) {
                    continue;
                }
                const llama_model_tensor_buft_override * overrides = dc.host_experts ? host_experts_overrides : nullptr;

                // print test config first; should anything fail during model loading or inference, at least we know which test case caused it
                LOG(template_row_cfg.c_str(), llama_arch_name(arch), dc.label.c_str(), config_name.c_str());
                fflush(stdout);

                std::pair<llama_model_ptr, llama_context_ptr> model_and_ctx_dev;
                std::vector<float> logits_dev;
                std::string status_nmse      = "\033[1;33mSKIP\033[0m";
                std::string status_roundtrip = "\033[1;33mSKIP\033[0m";
                std::string status_mixed     = "\033[1;33mSKIP\033[0m";
                char nmse_str[12] = {0};
                char mixed_str[12] = {0};

                bool skip = !arch_supported(arch) || (dc.split_mode == LLAMA_SPLIT_MODE_TENSOR && dc.devs.empty());
                bool test_executed = false;
                bool test_ok = true;
                if (!skip) {
                    if (logits_cpu.empty()) {
                        model_and_ctx_cpu = get_model_and_ctx(gguf_ctx.get(), nullptr, seed, stdev, {}, LLAMA_SPLIT_MODE_LAYER, encode);
                        logits_cpu = get_logits(model_and_ctx_cpu.first.get(), model_and_ctx_cpu.second.get(), tokens, encode);
                    }
                    if (dc.split_mode != LLAMA_SPLIT_MODE_TENSOR || llama_arch_supports_sm_tensor(arch)) {
                        test_executed = true;
                        model_and_ctx_dev = get_model_and_ctx(gguf_ctx.get(), nullptr, seed, stdev, dc.devs, dc.split_mode, encode, overrides, dc.moe_cache_size);
                        logits_dev = get_logits(model_and_ctx_dev.first.get(), model_and_ctx_dev.second.get(), tokens, encode);
                        const double nmse_val = nmse(logits_cpu, logits_dev);
                        snprintf(nmse_str, sizeof(nmse_str), "(%.2e)", nmse_val);
                        status_nmse = "\033[1;32mOK\033[0m";
                        if (nmse_val > 1e-4) {
                            test_ok = false;
                            status_nmse = "\033[1;31mFAIL\033[0m";
                        }

                        // chunked decode matches a single batch only with causal attention over a memory
                        llama_context * lctx_dev = model_and_ctx_dev.second.get();
                        if (!encode && llama_get_memory(lctx_dev) != nullptr) {
                            std::vector<float> embd_mixed((size_t) llama_model_n_embd_inp(model_and_ctx_dev.first.get())*tokens.size()/4);
                            std::mt19937 gen(seed);
                            std::normal_distribution<float> dis(0.0f, stdev);
                            for (float & v : embd_mixed) {
                                v = dis(gen);
                            }
                            std::vector<float> logits_mixed;
                            std::vector<float> logits_chunks;
                            if (llama_arch_supports_mixed_batch(arch)) {
                                if (get_logits_mixed(model_and_ctx_dev.first.get(), lctx_dev, tokens, embd_mixed, false, logits_chunks) != 0 ||
                                    get_logits_mixed(model_and_ctx_dev.first.get(), lctx_dev, tokens, embd_mixed, true,  logits_mixed)  != 0) {
                                    throw std::runtime_error("failed to decode mixed batch");
                                }
                                const double nmse_mixed = nmse(logits_chunks, logits_mixed);
                                snprintf(mixed_str, sizeof(mixed_str), "(%.2e)", nmse_mixed);
                                status_mixed = "\033[1;32mOK\033[0m";
                                if (nmse_mixed > 1e-4) {
                                    test_ok = false;
                                    status_mixed = "\033[1;31mFAIL\033[0m";
                                }
                            } else {
                                // must be rejected as an invalid batch, mute the expected error log
                                ud.verbosity = LOG_LEVEL_OUTPUT;
                                const int32_t err = get_logits_mixed(model_and_ctx_cpu.first.get(), model_and_ctx_cpu.second.get(), tokens, embd_mixed, true, logits_mixed);
                                ud.verbosity = verbosity;
                                if (err != -1) {
                                    test_ok = false;
                                    status_mixed = "\033[1;31mFAIL\033[0m";
                                }
                            }
                        }

                        // runs after the mixed batch check, as it leaves the context with non-causal attention
                        if (!encode && !check_causal_attn_toggle(model_and_ctx_dev.first.get(), model_and_ctx_dev.second.get(), tokens)) {
                            if (test_ok) {
                                status_nmse = "\033[1;31mFAIL\033[0m (toggle)";
                            }
                            test_ok = false;
                        }

                        // the k-pool layout is updated in place when drafts are rejected
                        // TODO: the meta backend aborts with n_rs_seq > 0 (view of permuted tensor not implemented)
                        if ((arch == LLM_ARCH_QWEN4EXP || arch == LLM_ARCH_GLM5_NEXT) && dc.split_mode != LLAMA_SPLIT_MODE_TENSOR) {
                            const double nmse_rollback = check_draft_rollback(model_and_ctx_dev.first.get(), tokens, logits_dev);
                            if (!(nmse_rollback <= 1e-4)) {
                                if (test_ok) {
                                    status_nmse = "\033[1;31mFAIL\033[0m (rollback)";
                                }
                                test_ok = false;
                            }
                        }
                    }

                    if (llama_arch_supports_save(arch) && dc.split_mode != LLAMA_SPLIT_MODE_TENSOR) {
                        test_executed = true;
                        GGML_ASSERT(model_and_ctx_dev.first && model_and_ctx_dev.second);
                        // FIXME: when adding a tensor to a gguf_context a copy is made, this changes the pointer which the meta backend
                        //     in turn uses to map the tensors to their simple equivalents - this is fundamentally incompatible
                        const std::string path = get_tmp_gguf_path();
                        llama_model_save_to_file(model_and_ctx_dev.first.get(), path.c_str());
                        FILE * file = fopen(path.c_str(), "rb");
                        GGML_ASSERT(file != nullptr);

                        {
                            auto model_and_ctx_roundtrip = get_model_and_ctx(nullptr, file, seed, stdev, dc.devs, dc.split_mode, encode, overrides, dc.moe_cache_size);
                            const std::vector<float> logits_roundtrip = get_logits(
                                model_and_ctx_roundtrip.first.get(), model_and_ctx_roundtrip.second.get(), tokens, encode);
                            status_roundtrip = "\033[1;32mOK\033[0m";
                            GGML_ASSERT(logits_roundtrip.size() == logits_dev.size());
                            for (size_t i = 0; i < logits_roundtrip.size(); i++) {
                                if (logits_roundtrip[i] != logits_dev[i]) {
                                    test_ok = false;
                                    status_roundtrip = "\033[1;31mFAIL\033[0m";
                                    break;
                                }
                            }
                        }

                        fclose(file);
                        std::filesystem::remove(path);
                    }
                }

                if (test_executed) {
                    n_tests++;
                    if (!test_ok) {
                        n_failed++;
                        all_ok = false;
                    }
                }

                // log the results for this test case
                LOG(template_row_res.c_str(), status_nmse.c_str(), nmse_str, status_roundtrip.c_str(), status_mixed.c_str(), mixed_str);
            }
        }
    }

    if (n_tests == 0) {
        LOG("Summary: no tests executed\n");
    } else if (n_failed == 0) {
        LOG("Summary: all %zu test(s) passed\n", n_tests);
    } else {
        LOG("Summary: %zu test(s) executed, %zu failed\n", n_tests, n_failed);
    }

    llama_log_set(ud.log_old.callback, ud.log_old.user_data);
    return all_ok ? 0 : 1;
}

struct kv_shift_move {
    llama_pos p0;
    llama_pos p1;
    llama_pos delta;
};

static void decode_range(llama_context * lctx, const llama_token * tokens, uint32_t n_tokens, llama_pos pos0, llama_seq_id seq_id, bool output) {
    common_batch batch(lctx);
    for (uint32_t i = 0; i < n_tokens; i++) {
        batch.add(tokens[i], pos0 + i, seq_id, output || i == n_tokens - 1);
    }
    if (llama_process(lctx, LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
        throw std::runtime_error("failed to decode batch");
    }
}

// the raw attention scores of each layer are linear in K, unlike the logits they do not depend on how sharp the attention is
struct kq_capture {
    bool active = false;
    std::vector<std::pair<std::string, std::vector<float>>> data;
};

// the scores are compared cell by cell, so the cells of the probe must match: prefix and probe fit in the SWA window,
// otherwise the probe can reuse a masked SWA cell in one run and not in the other
static bool kq_capture_cb(struct ggml_tensor * t, bool ask, void * user_data) {
    kq_capture * cap = (kq_capture *) user_data;
    const char * name = ggml_get_name(t);
    const bool want = cap->active && t->type == GGML_TYPE_F32 && ggml_is_contiguous(t) &&
        (strncmp(name, "kq-", 3) == 0 || strncmp(name, "indexer_kq-", 11) == 0 || strncmp(name, "indexer_score-", 14) == 0);
    if (ask) {
        return want;
    }
    if (want) {
        std::vector<float> buf(ggml_nelements(t));
        ggml_backend_tensor_get(t, buf.data(), 0, ggml_nbytes(t));
        auto it = std::find_if(cap->data.begin(), cap->data.end(), [&](const auto & e) { return e.first == name; });
        if (it == cap->data.end()) {
            cap->data.emplace_back(name, std::move(buf));
        } else {
            it->second = std::move(buf);
        }
    }
    return true;
}

struct kq_diff {
    double      worst = 0.0;
    std::string first_bad; // first tensor above the threshold, later layers can inherit its error through Q
    std::string bad;       // all tensors above the threshold, with their nmse
};

static kq_diff compare_kq(const std::vector<std::pair<std::string, std::vector<float>>> & ref,
                          const std::vector<std::pair<std::string, std::vector<float>>> & cur, double thold) {
    if (ref.size() != cur.size()) {
        throw std::runtime_error("kq tensor count mismatch");
    }
    kq_diff res;
    for (size_t i = 0; i < ref.size(); i++) {
        if (ref[i].first != cur[i].first || ref[i].second.size() != cur[i].second.size()) {
            throw std::runtime_error("kq tensor mismatch: " + ref[i].first);
        }
        double mse_a_b = 0.0;
        double mse_a_0 = 0.0;
        for (size_t j = 0; j < ref[i].second.size(); j++) {
            const double a = ref[i].second[j];
            const double b = cur[i].second[j];
            // masked rows may hold -inf in both
            if (!std::isfinite(a) && a == b) {
                continue;
            }
            mse_a_b += (a - b)*(a - b);
            mse_a_0 += a*a;
        }
        const double val = mse_a_b == 0.0 ? 0.0 : mse_a_0 == 0.0 ? INFINITY : mse_a_b/mse_a_0;
        res.worst = std::max(res.worst, std::isnan(val) ? INFINITY : val);
        if (!(val <= thold)) {
            if (res.first_bad.empty()) {
                res.first_bad = ref[i].first;
            }
            char buf[64];
            snprintf(buf, sizeof(buf), " %s=%.1e", ref[i].first.c_str(), val);
            res.bad += buf;
        }
    }
    return res;
}

// decodes the prefix at pos_prefix, applies each step of moves with its own K-shift and returns the logits of the probe at pos_probe
static std::vector<float> get_logits_kv_shift(
        llama_model * model, llama_context * lctx, kq_capture & cap, const std::vector<llama_token> & prefix, const std::vector<llama_token> & probe,
        llama_pos pos_prefix, const std::vector<std::vector<kv_shift_move>> & steps, llama_pos pos_probe) {
    const uint32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    llama_memory_t mem = llama_get_memory(lctx);

    cap.data.clear();
    llama_memory_clear(mem, true);
    decode_range(lctx, prefix.data(), prefix.size(), pos_prefix, 0, false);

    for (size_t i = 0; i < steps.size(); i++) {
        for (const kv_shift_move & mv : steps[i]) {
            llama_memory_seq_add(mem, 0, mv.p0, mv.p1, mv.delta);
        }
        // there is no public API to apply a pending shift, a decode of a throwaway token in seq 1 does it
        if (i + 1 < steps.size()) {
            decode_range(lctx, probe.data(), 1, 0, 1, false);
            llama_memory_seq_rm(mem, 1, -1, -1);
        }
    }

    cap.active = true;
    decode_range(lctx, probe.data(), probe.size(), pos_probe, 0, true);
    cap.active = false;

    std::vector<float> ret;
    ret.reserve(probe.size()*n_vocab);
    for (uint32_t i = 0; i < probe.size(); i++) {
        const float * logits_ith = llama_get_logits_ith(lctx, i);
        ret.insert(ret.end(), logits_ith, logits_ith + n_vocab);
    }
    return ret;
}

// qwen4.fill_noleaf: a leaf that a node reads and that is no input, no view and has no data of its own is placed by ggml-alloc
// in the compute buffer; the scheduler does not take host.replan_async with such a leaf in a device buffer
struct leaf_check {
    std::vector<std::string> leaves;
};

static bool leaf_check_cb(struct ggml_tensor * t, bool ask, void * user_data) {
    if (!ask) {
        return true;
    }
    auto * lc = (leaf_check *) user_data;
    for (int j = 0; j < GGML_MAX_SRC; j++) {
        const ggml_tensor * s = t->src[j];
        if (s != nullptr && s->op == GGML_OP_NONE && s->view_src == nullptr && !(s->flags & GGML_TENSOR_FLAG_INPUT) &&
                s->buffer != nullptr && ggml_backend_buffer_get_usage(s->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
            const std::string desc = std::string(ggml_op_desc(t)) + " <- " + ggml_type_name(s->type) + "[" + std::to_string(ggml_nelements(s)) + "]";
            if (std::find(lc->leaves.begin(), lc->leaves.end(), desc) == lc->leaves.end()) {
                lc->leaves.push_back(desc);
            }
        }
    }
    return false;
}

#ifndef _WIN32
// one process per kperf setting (the table reads the environment once): decode a qwen4exp prompt of 2 ubatches, single tokens and
// a batch of 3 on the CPU, write the leaves and a hash of all logits to fd
static int test_leaves_child(const size_t seed, const float stdev, const bool fa, const int fd) {
    // qwen4.fill_noleaf needs host.replan_async, which may be on only with a gfx1103 device: the check of the graph runs on any
    // backend, so the device rule is taken as met here
    ggml_kperf_set_device_ok(true);
    llama_log_set([](ggml_log_level level, const char * text, void *) {
        if (level == GGML_LOG_LEVEL_ERROR) {
            fputs(text, stderr);
        }
    }, nullptr);

    gguf_context_ptr gguf_ctx = get_gguf_ctx(LLM_ARCH_QWEN4EXP, true);
    llama_model_ptr model = get_model(gguf_ctx.get(), nullptr, seed, stdev, {});

    leaf_check lc;
    llama_context_params ctx_params = llama_context_default_params();
    ctx_params.n_ctx           = 0;
    ctx_params.n_threads       = 4;
    ctx_params.n_threads_batch = 4;
    ctx_params.n_ubatch        = 64;
    ctx_params.flash_attn_type = fa ? LLAMA_FLASH_ATTN_TYPE_ENABLED : LLAMA_FLASH_ATTN_TYPE_DISABLED;
    ctx_params.cb_eval           = leaf_check_cb;
    ctx_params.cb_eval_user_data = &lc;
    llama_context_ptr lctx(llama_init_from_model(model.get(), ctx_params));
    if (!lctx) {
        return 1;
    }

    const uint32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));
    const std::vector<llama_token> tokens = get_tokens(135, n_vocab, seed);
    common_batch batch(lctx.get());
    uint64_t hash = 1469598103934665603ULL;
    uint32_t pos = 0;
    for (const uint32_t n : { 128u, 1u, 1u, 1u, 1u, 3u }) {
        batch.clear();
        for (uint32_t i = 0; i < n; i++) {
            batch.add(tokens[pos + i], pos + i, 0, true);
        }
        if (llama_process(lctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
            return 1;
        }
        for (uint32_t i = 0; i < n; i++) {
            const float * logits = llama_get_logits_ith(lctx.get(), i);
            for (uint32_t j = 0; j < n_vocab; j++) {
                uint32_t bits;
                memcpy(&bits, &logits[j], sizeof(bits));
                hash = (hash ^ bits) * 1099511628211ULL;
            }
        }
        pos += n;
    }

    FILE * out = fdopen(fd, "w");
    if (out == nullptr) {
        return 1;
    }
    fprintf(out, "noleaf %d\n", (int) ggml_kperf_on_for(GGML_KPERF_QWEN4_FILL_NOLEAF, "qwen4exp"));
    fprintf(out, "logits %016" PRIx64 "\n", hash);
    fprintf(out, "leaves %zu\n", lc.leaves.size());
    for (const std::string & leaf : lc.leaves) {
        fprintf(out, "  %s\n", leaf.c_str());
    }
    fclose(out);
    return 0;
}

// the output of a child (self: the path of this binary) with --leaves-child, GGML_KPERF_OFF=qwen4.fill_noleaf if off
static std::string run_leaves_child(const char * self, const size_t seed, const float stdev, const bool fa, const bool off) {
    int fds[2];
    GGML_ASSERT(pipe(fds) == 0);
    fflush(stdout);
    fflush(stderr);
    const pid_t pid = fork();
    GGML_ASSERT(pid >= 0);
    if (pid == 0) {
        close(fds[0]);
        // the check runs on the CPU: a CUDA or HIP build does not register its backend in the child, the GPU runtime is not started
        setenv("GGML_DISABLE_CUDA", "1", 1);
        unsetenv("GGML_KPERF_TRACE");
        if (off) {
            setenv("GGML_KPERF_OFF", "qwen4.fill_noleaf", 1);
        } else {
            unsetenv("GGML_KPERF_OFF");
        }
        const std::string fd_s    = std::to_string(fds[1]);
        const std::string seed_s  = std::to_string(seed);
        const std::string stdev_s = std::to_string(stdev);
        execl(self, self, "--leaves-child", fd_s.c_str(), fa ? "1" : "0",
                "-s", seed_s.c_str(), "-d", stdev_s.c_str(), (char *) nullptr);
        _exit(127);
    }
    close(fds[1]);
    std::string res;
    char buf[4096];
    ssize_t n;
    while ((n = read(fds[0], buf, sizeof(buf))) > 0) {
        res.append(buf, (size_t) n);
    }
    close(fds[0]);
    int status = 0;
    waitpid(pid, &status, 0);
    if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) {
        return "child failed, status " + std::to_string(status) + "\n";
    }
    return res;
}

static std::string leaves_field(const std::string & out, const std::string & key) {
    const size_t a = out.find(key + " ");
    if (a == std::string::npos) {
        return "";
    }
    const size_t b = a + key.size() + 1;
    return out.substr(b, out.find('\n', b) - b);
}

static int test_leaves(const char * self, const size_t seed, const float stdev) {
    bool ok = true;
    for (const bool fa : { false, true }) {
        const std::string on  = run_leaves_child(self, seed, stdev, fa, false);
        const std::string off = run_leaves_child(self, seed, stdev, fa, true);
        LOG("qwen4exp, flash attention %s, qwen4.fill_noleaf on:\n%s", fa ? "on" : "off", on.c_str());
        LOG("qwen4exp, flash attention %s, GGML_KPERF_OFF=qwen4.fill_noleaf:\n%s", fa ? "on" : "off", off.c_str());
        const bool this_ok =
            leaves_field(on, "noleaf") == "1" && leaves_field(off, "noleaf") == "0" &&
            // the constants of the reference are leaves in the compute buffer, so the check sees them
            leaves_field(on, "leaves") == "0" && !leaves_field(off, "leaves").empty() && leaves_field(off, "leaves") != "0" &&
            !leaves_field(on, "logits").empty() && leaves_field(on, "logits") == leaves_field(off, "logits");
        LOG("qwen4exp, flash attention %s: %s\n", fa ? "on" : "off", this_ok ? "OK" : "FAIL");
        ok = ok && this_ok;
    }
    return ok ? 0 : 1;
}
#else
static int test_leaves_child(const size_t, const float, const bool, const int) {
    return 1;
}

static int test_leaves(const char *, const size_t, const float) {
    LOG("--leaves needs fork, skipped\n");
    return 0;
}
#endif

// qwen35moe.mtpstore_reserve: the MTP draft context of the server reserves every graph that it runs when it is created, its compute
// buffer does not grow (qwen35moe and qwen4exp with an MTP block, CPU)
struct mtp_reserve_log {
    std::vector<std::string> grew;    // the warnings of decode about a compute buffer that grew
    std::vector<std::string> reserve; // the graphs of the reserves
    std::vector<std::string> dense;   // the graphs with the dense attention of qwen4.qsa_dense_shallow (its trace)
};

static void mtp_reserve_log_cb(ggml_log_level level, const char * text, void * user_data) {
    auto * ml = (mtp_reserve_log *) user_data;
    if (level == GGML_LOG_LEVEL_WARN && strstr(text, " compute buffer grew from ") != nullptr) {
        ml->grew.emplace_back(text, strcspn(text, "\n"));
    }
    if (strstr(text, "graph_reserve: reserving a graph for ubatch with ") != nullptr) {
        ml->reserve.emplace_back(text, strcspn(text, "\n"));
    }
    if (strstr(text, "QWEN4_QSA_DENSE_SHALLOW_HIT ") != nullptr) {
        ml->dense.emplace_back(text, strcspn(text, "\n"));
    }
    if (level == GGML_LOG_LEVEL_ERROR) {
        fputs(text, stderr);
    }
}

static size_t compute_size(const llama_context * ctx) {
    size_t res = 0;
    for (const auto & [buft, mb] : llama_get_memory_breakdown(ctx)) {
        res += mb.compute;
    }
    return res;
}

// a reserve line of a graph of n_tokens tokens of n_seqs sequences (the format of llama_context::graph_reserve)
static bool has_reserve(const std::vector<std::string> & lines, uint32_t n_tokens, uint32_t n_seqs, int32_t n_outputs = -1) {
    char want[96];
    snprintf(want, sizeof(want), "n_tokens = %4u, n_seqs = %2u, n_outputs = ", n_tokens, n_seqs);
    char outs[16];
    snprintf(outs, sizeof(outs), "%4d", n_outputs);
    for (const auto & l : lines) {
        const size_t p = l.find(want);
        if (p != std::string::npos && (n_outputs < 0 || l.compare(p + strlen(want), strlen(outs), outs) == 0)) {
            return true;
        }
    }
    return false;
}

static int test_mtp_reserve(const size_t seed, const float stdev) {
    mtp_reserve_log ml;
    llama_log_set(mtp_reserve_log_cb, &ml);

    const uint32_t n_seq = 4;
    const int32_t  n_max = 3;

    bool ok = true;
    for (const llm_arch arch : { LLM_ARCH_QWEN35MOE, LLM_ARCH_QWEN4EXP }) {
        ml = {};

        gguf_context_ptr gguf_ctx = get_gguf_ctx(arch, true, 0, 1);
        llama_model_params mparams = llama_model_default_params();
        ggml_backend_dev_t no_devs[] = { nullptr };
        mparams.devices           = no_devs;
        mparams.progress_callback = silent_model_load_progress;
        mparams.load_mtp          = true;
        tensor_data_params tensor_params = { seed, stdev };
        llama_model_ptr model(llama_model_init_from_user(gguf_ctx.get(), set_tensor_data, &tensor_params, mparams));
        if (!model) {
            throw std::runtime_error("failed to create llama model");
        }
        const uint32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));

        // the server: a unified cache of n_seq slots, the target keeps n_max rollback states, the draft one output per sequence
        llama_context_params cparams = llama_context_default_params();
        cparams.n_ctx           = 1024;
        cparams.n_batch         = 128;
        cparams.n_ubatch        = 64;
        cparams.n_seq_max       = n_seq;
        cparams.kv_unified      = true;
        cparams.n_threads       = 4;
        cparams.n_threads_batch = 4;
        cparams.n_rs_seq        = n_max;
        llama_context_ptr ctx_tgt(llama_init_from_model(model.get(), cparams));
        const std::vector<std::string> reserve_tgt = ml.reserve;
        ml.reserve.clear();

        llama_context_params cparams_dft = cparams;
        cparams_dft.ctx_type              = LLAMA_CONTEXT_TYPE_MTP;
        cparams_dft.ctx_other             = ctx_tgt.get();
        cparams_dft.n_rs_seq              = 0;
        cparams_dft.n_outputs_max         = n_seq;
        cparams_dft.n_outputs_max_per_seq = 1;
        llama_context_ptr ctx_dft(llama_init_from_model(model.get(), cparams_dft));
        if (!ctx_tgt || !ctx_dft) {
            throw std::runtime_error("failed to create the llama contexts");
        }

        // the prompt ubatches of the server are often one sequence: the reserves take that graph too (the target with its
        // outputs, the qwen4exp draft with its store-only graph; the qwen35moe draft has an attention cache only, whose graph
        // does not change with the sequences), next to the graph of n_seq sequences
        const bool ok_one = has_reserve(reserve_tgt, cparams.n_ubatch, n_seq) && has_reserve(reserve_tgt, cparams.n_ubatch, 1) &&
                            has_reserve(ml.reserve, cparams.n_ubatch, n_seq, 0) &&
                            (arch != LLM_ARCH_QWEN4EXP || has_reserve(ml.reserve, cparams.n_ubatch, 1, 0));
        LOG("%s: mtp reserve: the pp graphs of %u sequences and of one sequence reserved in the target and the draft: %s\n",
            llm_arch_name(arch), n_seq, ok_one ? "OK" : "FAIL");
        ok = ok && ok_one;

        common_params_speculative sparams;
        sparams.types               = { COMMON_SPECULATIVE_TYPE_DRAFT_MTP };
        sparams.draft.n_max         = n_max;
        sparams.draft.probabilistic = true;
        sparams.draft.ctx_tgt       = ctx_tgt.get();
        sparams.draft.ctx_dft       = ctx_dft.get();
        common_speculative_ptr spec(common_speculative_init(sparams, n_seq));

        const std::vector<llama_token> tokens = get_tokens(4096, n_vocab, seed);
        size_t i_tok = 0;
        llama_tokens seq_tokens[n_seq];
        llama_token  id_last[n_seq] = {};
        common_batch batch(ctx_tgt.get());

        auto decode = [&]() {
            if (llama_process(ctx_tgt.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0 || !common_speculative_process(spec.get(), batch)) {
                throw std::runtime_error("failed to decode");
            }
        };
        auto argmax = [&](int32_t idx) {
            const float * logits = llama_get_logits_ith(ctx_tgt.get(), idx);
            return (llama_token) (std::max_element(logits, logits + n_vocab) - logits);
        };
        // a prompt chunk of each listed sequence in one batch, only the last token of a chunk has an output
        auto prompt = [&](const std::vector<std::pair<llama_seq_id, uint32_t>> & parts) {
            batch.clear();
            std::vector<std::pair<llama_seq_id, int32_t>> outs;
            for (const auto & [s, n] : parts) {
                for (uint32_t i = 0; i < n; i++) {
                    const int32_t idx = batch.add(tokens[i_tok], (llama_pos) seq_tokens[s].size(), s, i + 1 == n);
                    seq_tokens[s].push_back(tokens[i_tok++]);
                    if (i + 1 == n) {
                        outs.emplace_back(s, idx);
                    }
                }
            }
            decode();
            for (const auto & [s, idx] : outs) {
                id_last[s] = argmax(idx);
                common_speculative_begin(spec.get(), s, seq_tokens[s]);
            }
        };
        // a draft of each listed sequence, a target batch of the last tokens and the drafts, n_acc[s] drafts accepted
        auto step = [&](const std::vector<llama_seq_id> & seqs, const int * n_acc) {
            llama_tokens draft[n_seq];
            std::vector<std::vector<llama_token_data>> draft_q[n_seq];
            for (llama_seq_id s : seqs) {
                auto & dp = common_speculative_get_draft_params(spec.get(), s);
                dp = {};
                dp.drafting = true;
                dp.n_max    = n_max;
                dp.pos0     = (llama_pos) seq_tokens[s].size();
                dp.id_last  = id_last[s];
                dp.prompt   = &seq_tokens[s];
                dp.result   = &draft[s];
                dp.result_q = &draft_q[s];
                dp.temp     = 0.6f;
                dp.seed     = 1234;
            }
            common_speculative_draft(spec.get());
            for (llama_seq_id s : seqs) {
                llama_memory_seq_rm(llama_get_memory(ctx_dft.get()), s, (llama_pos) seq_tokens[s].size(), -1);
            }
            batch.clear();
            int32_t i_beg[n_seq] = {};
            for (llama_seq_id s : seqs) {
                const llama_pos pos0 = (llama_pos) seq_tokens[s].size();
                i_beg[s] = batch.add(id_last[s], pos0, s, true);
                for (size_t i = 0; i < draft[s].size(); i++) {
                    batch.add(draft[s][i], pos0 + 1 + (llama_pos) i, s, true);
                }
            }
            decode();
            for (llama_seq_id s : seqs) {
                const int n = std::min<int>(n_acc[s], (int) draft[s].size());
                const llama_token next = argmax(i_beg[s] + n);
                common_speculative_accept(spec.get(), s, (uint16_t) n);
                seq_tokens[s].push_back(id_last[s]);
                seq_tokens[s].insert(seq_tokens[s].end(), draft[s].begin(), draft[s].begin() + n);
                id_last[s] = next;
                llama_memory_seq_rm(llama_get_memory(ctx_tgt.get()), s, (llama_pos) seq_tokens[s].size(), -1);
                llama_memory_seq_rm(llama_get_memory(ctx_dft.get()), s, (llama_pos) seq_tokens[s].size(), -1);
            }
        };

        static const int n_acc[6][n_seq] = { { 3, 0, 1, 2 }, { 0, 3, 2, 1 }, { 1, 1, 3, 0 }, { 2, 2, 0, 3 }, { 3, 3, 3, 3 }, { 0, 0, 0, 0 } };

        // four requests, their prompts in batches of two
        prompt({ { 0, 100 }, { 1, 28 } });

        // the sizes of the reserve of the first decode (the samplers of the draft ask for one); a growth in that decode is in the warnings
        const size_t size_tgt0 = compute_size(ctx_tgt.get());
        const size_t size_dft0 = compute_size(ctx_dft.get());

        prompt({ { 2, 64 }, { 3, 37 } });
        for (int i = 0; i < 6; i++) {
            step({ 0, 1, 2, 3 }, n_acc[i]);
        }
        step({ 1 }, n_acc[0]);
        step({ 0, 2 }, n_acc[1]);

        // one request for n_seq completions: the other slots take the cells of the prompt (copy_state_to of the server)
        common_memory mem;
        mem.init(ctx_tgt.get(), ctx_dft.get());
        for (llama_seq_id s = 0; s < (llama_seq_id) n_seq; s++) {
            mem.seq_rm(s, -1, -1);
            common_speculative_reset(spec.get(), s);
            seq_tokens[s].clear();
        }
        prompt({ { 0, 128 } });
        prompt({ { 0, 128 } });
        prompt({ { 0, 100 } });
        for (llama_seq_id s = 1; s < (llama_seq_id) n_seq; s++) {
            mem.seq_cp(0, s, -1, -1);
            std::vector<uint8_t> data;
            common_speculative_reset(spec.get(), s);
            if (common_speculative_get_state(spec.get(), 0, data)) {
                common_speculative_set_state(spec.get(), s, data);
            }
            seq_tokens[s] = seq_tokens[0];
            id_last[s]    = id_last[0];
            common_speculative_begin(spec.get(), s, seq_tokens[s]);
        }
        for (int i = 0; i < 6; i++) {
            step({ 0, 1, 2, 3 }, n_acc[i]);
        }

        const size_t size_tgt1 = compute_size(ctx_tgt.get());
        const size_t size_dft1 = compute_size(ctx_dft.get());
        const bool ok_dft  = size_dft1 == size_dft0;
        const bool ok_tgt  = size_tgt1 == size_tgt0;
        const bool ok_warn = ml.grew.empty();
        LOG("%s: mtp reserve: draft compute %zu -> %zu bytes: %s; target compute %zu -> %zu bytes: %s; growth warnings %zu: %s\n",
            llm_arch_name(arch), size_dft0, size_dft1, ok_dft ? "OK" : "FAIL", size_tgt0, size_tgt1, ok_tgt ? "OK" : "FAIL",
            ml.grew.size(), ok_warn ? "OK" : "FAIL");

        // a draft graph that the reserve does not hold (the whole MTP block at n_ubatch tokens): decode names its ubatch
        const int32_t n_embd_h = llama_model_n_embd_out(model.get());
        const std::vector<float> h(n_embd_h, 0.0f);
        common_batch batch_dft(ctx_dft.get());
        for (uint32_t i = 0; i < cparams.n_ubatch; i++) {
            const int32_t idx = batch_dft.add(tokens[i], (llama_pos) (seq_tokens[0].size() + i), 0, i + 1 == cparams.n_ubatch);
            batch_dft.set_embd_state(idx, { h.data(), 1, (size_t) n_embd_h });
        }
        if (llama_process(ctx_dft.get(), LLAMA_PROCESS_TYPE_DECODE, batch_dft.get()) != 0) {
            throw std::runtime_error("failed to decode the draft batch");
        }
        char want[64];
        snprintf(want, sizeof(want), "at a ubatch of %u tokens (1 sequences, 1 outputs)", cparams.n_ubatch);
        const bool ok_grew = compute_size(ctx_dft.get()) > size_dft1 && ml.grew.size() == 1 && ml.grew[0].find(want) != std::string::npos;
        LOG("%s: mtp reserve: a draft batch above the reserve: draft compute %zu -> %zu bytes, warning '%s': %s\n", llm_arch_name(arch),
            size_dft1, compute_size(ctx_dft.get()), ml.grew.empty() ? "" : ml.grew.back().c_str(), ok_grew ? "OK" : "FAIL");

        ok = ok && ok_dft && ok_tgt && ok_warn && ok_grew;
    }

    // qwen4.qsa_dense_shallow: the reserve takes the dense attention of a shallow prompt, its mask over the cells of the pools of the
    // top-k budget (a top-k of 16 pools of 4 cells here: 256 cells after padding, a quarter of the cache); a mask over more cells
    // (all the cells of the cache without kv rows, those of the other sequences too) takes the sparse path the reserve holds
    if (!ggml_kperf_on_for(GGML_KPERF_QWEN4_QSA_DENSE_SHALLOW, "qwen4exp")) {
        LOG("qwen4exp: dense shallow reserve: qwen4.qsa_dense_shallow is off, skipped\n");
    } else if (!ggml_kperf_trace(GGML_KPERF_QWEN4_QSA_DENSE_SHALLOW)) {
        LOG("qwen4exp: dense shallow reserve: needs GGML_KPERF_TRACE=qwen4.qsa_dense_shallow (ctest sets it): FAIL\n");
        ok = false;
    } else {
        gguf_context_ptr gguf_ctx = get_gguf_ctx(LLM_ARCH_QWEN4EXP, true);
        gguf_set_val_u32(gguf_ctx.get(), llama_arch_kv_name(LLM_ARCH_QWEN4EXP, LLM_KV_ATTENTION_INDEXER_TOP_K).c_str(), 64);
        llama_model_ptr model = get_model(gguf_ctx.get(), nullptr, seed, stdev, {});
        const std::vector<llama_token> tokens = get_tokens(512, llama_vocab_n_tokens(llama_model_get_vocab(model.get())), seed);

        for (const bool fa : { true, false }) {
            ml = {};
            llama_context_params cparams = llama_context_default_params();
            cparams.n_ctx           = 1024;
            cparams.n_batch         = 64;
            cparams.n_ubatch        = 64;
            cparams.n_seq_max       = 2;
            cparams.kv_unified      = true;
            cparams.n_threads       = 4;
            cparams.n_threads_batch = 4;
            cparams.flash_attn_type = fa ? LLAMA_FLASH_ATTN_TYPE_ENABLED : LLAMA_FLASH_ATTN_TYPE_DISABLED;
            llama_context_ptr ctx(llama_init_from_model(model.get(), cparams));
            if (!ctx) {
                throw std::runtime_error("failed to create the llama context");
            }
            // the reserve: a dense graph of n_ubatch tokens at the mask width of the budget
            const bool ok_res = std::any_of(ml.dense.begin(), ml.dense.end(), [](const std::string & l) {
                return l.find("T=64 ") != std::string::npos && l.find(" kv=256") != std::string::npos;
            });

            common_batch batch(ctx.get());
            size_t i_tok = 0;
            auto decode = [&](llama_seq_id s, uint32_t n, llama_pos pos0) {
                batch.clear();
                for (uint32_t i = 0; i < n; i++) {
                    batch.add(tokens[i_tok++], pos0 + (llama_pos) i, s, i + 1 == n);
                }
                if (llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
                    throw std::runtime_error("failed to decode");
                }
            };
            // sequence 0 takes 320 cells (dense for its first 64 tokens), then sequence 1 starts a prompt of one ubatch
            for (uint32_t i = 0; i < 320; i += 64) {
                decode(0, 64, (llama_pos) i);
            }
            ml.dense.clear();
            decode(1, 64, 0);
            const bool dense1 = !ml.dense.empty();
            // with kv rows the mask of sequence 1 spans its own 64 cells (256 after padding): dense; without them it spans the
            // 384 cells of both sequences (512 after padding), wider than the reserve: sparse
            const bool ok_path = dense1 == fa;
            const bool ok_warn = ml.grew.empty();
            LOG("qwen4exp: dense shallow reserve, flash attention %s: dense graph in the reserve: %s; prompt of sequence 1 after 320 "
                "cells of sequence 0: %s (want %s): %s; growth warnings %zu: %s\n", fa ? "on" : "off", ok_res ? "OK" : "FAIL",
                dense1 ? "dense" : "sparse", fa ? "dense" : "sparse", ok_path ? "OK" : "FAIL", ml.grew.size(), ok_warn ? "OK" : "FAIL");
            ok = ok && ok_res && ok_path && ok_warn;
        }
    }

    // a memory update that grows the compute buffer (the K-shift of a Q8_0 cache makes F32 copies of K) is not a growth of decode
    {
        ml = {};
        gguf_context_ptr gguf_ctx = get_gguf_ctx(LLM_ARCH_LLAMA, false);
        llama_model_ptr model = get_model(gguf_ctx.get(), nullptr, seed, stdev, {});
        llama_context_params cparams = llama_context_default_params();
        cparams.n_ctx           = 2048;
        cparams.n_batch         = 8;
        cparams.n_ubatch        = 8;
        cparams.n_threads       = 4;
        cparams.n_threads_batch = 4;
        cparams.type_k          = GGML_TYPE_Q8_0;
        llama_context_ptr ctx(llama_init_from_model(model.get(), cparams));
        if (!ctx) {
            throw std::runtime_error("failed to create the llama context");
        }
        const std::vector<llama_token> tokens = get_tokens(64, llama_vocab_n_tokens(llama_model_get_vocab(model.get())), seed);
        common_batch batch(ctx.get());
        auto decode = [&](uint32_t i0, uint32_t n, llama_pos pos0) {
            batch.clear();
            for (uint32_t i = 0; i < n; i++) {
                batch.add(tokens[i0 + i], pos0 + (llama_pos) i, 0, i + 1 == n);
            }
            if (llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
                throw std::runtime_error("failed to decode");
            }
        };
        for (uint32_t i = 0; i < 64; i += 8) {
            decode(i, 8, (llama_pos) i);
        }
        ml.grew.clear();
        const size_t size0 = compute_size(ctx.get());
        llama_memory_seq_add(llama_get_memory(ctx.get()), 0, 0, -1, 16);
        decode(0, 1, 64 + 16);
        const size_t size1 = compute_size(ctx.get());
        const bool ok_upd = size1 > size0 && ml.grew.empty();
        LOG("llama: memory update: compute %zu -> %zu bytes in the K-shift, growth warnings %zu: %s\n", size0, size1, ml.grew.size(),
            ok_upd ? "OK" : "FAIL");
        ok = ok && ok_upd;
    }
    llama_log_set(nullptr, nullptr);
    return ok ? 0 : 1;
}

// qwen4exp marks the SUM_ROWS of its PLE query with ggml_q35moe_mark_fixed_order, so that a device that reads the mark adds the row of
// a token in one order at every token count. The check reads the graphs the model builds: an eval callback sees every node, and the
// SUM_ROWS nodes that each ple_gate-<il> node is computed from (its sources up to 6 levels) must be one node with the mark. Batches of 1, 2,
// 3, 4 and 64 tokens on the CPU.
struct ple_order_data {
    int n_gate   = 0; // ple_gate nodes
    int n_marked = 0; // of them, computed from one marked SUM_ROWS
};

static bool ple_order_cb(ggml_tensor * t, bool ask, void * user_data) {
    if (!ask || strncmp(t->name, "ple_gate-", 9) != 0) {
        return false;
    }
    auto * d = (ple_order_data *) user_data;
    std::vector<const ggml_tensor *> sums;
    std::vector<const ggml_tensor *> level = { t };
    for (int depth = 0; depth < 6 && !level.empty(); depth++) {
        std::vector<const ggml_tensor *> next;
        for (const ggml_tensor * n : level) {
            for (const ggml_tensor * src : n->src) {
                if (src == nullptr) {
                    continue;
                }
                if (src->op == GGML_OP_SUM_ROWS) {
                    if (std::find(sums.begin(), sums.end(), src) == sums.end()) {
                        sums.push_back(src);
                    }
                } else {
                    next.push_back(src);
                }
            }
        }
        level = std::move(next);
    }
    d->n_gate++;
    d->n_marked += sums.size() == 1 && ggml_q35moe_fixed_order(sums[0]);
    return false;
}

static int test_ple_order(const size_t seed, const float stdev) {
    gguf_context_ptr gguf_ctx = get_gguf_ctx(LLM_ARCH_QWEN4EXP, true);
    llama_model_ptr model = get_model(gguf_ctx.get(), nullptr, seed, stdev, {});
    const uint32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));
    const std::vector<llama_token> tokens = get_tokens(256, n_vocab, seed);

    ple_order_data data;
    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx              = 256;
    cparams.n_batch            = 64;
    cparams.n_ubatch           = 64;
    cparams.n_threads          = 4;
    cparams.n_threads_batch    = 4;
    cparams.cb_eval            = ple_order_cb;
    cparams.cb_eval_user_data  = &data;
    llama_context_ptr ctx(llama_init_from_model(model.get(), cparams));
    if (!ctx) {
        throw std::runtime_error("failed to create the llama context");
    }

    bool ok = true;
    common_batch batch(ctx.get());
    llama_pos pos = 0;
    for (const uint32_t n : { 1u, 2u, 3u, 4u, 64u }) {
        batch.clear();
        for (uint32_t i = 0; i < n; i++) {
            batch.add(tokens[pos], pos, 0, i + 1 == n);
            pos++;
        }
        data = {};
        const int ret = llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get());
        const bool this_ok = ret == 0 && data.n_gate > 0 && data.n_marked == data.n_gate;
        LOG("qwen4exp: ple order, a batch of %u tokens: decode %d, %d ple_gate nodes, %d of them from one marked SUM_ROWS: %s\n", n, ret,
            data.n_gate, data.n_marked, this_ok ? "OK" : "FAIL");
        ok = ok && this_ok;
    }
    return ok ? 0 : 1;
}

// qwen4.qsa_kv_window: a request (sequence 1) in a unified cache gives the same logits, bit for bit, alone and next to another
// sequence (sequence 0, filled first): the sparse QSA attention spans the window of the cells of the ubatch's sequences, not all
// the cells of the cache, so neither the kernel nor its launch (the split of the flash attention of one token over the threads of
// the CPU, by the width of K) sees the other sequence. A qwen4exp model with a top-k of 16 pools of 4 cells; prompts within and above
// the budget in ubatches of 64 tokens, a batch of 4 tokens and single tokens; with and without flash attention.
// With GGML_KPERF_TRACE=qwen4.qsa_kv_window (ctest) the window is taken next to the other sequence and never alone; a window that
// starts before the request (its first cell rounded down to keep the alignment of the K/V views, here the transposed V without
// flash attention) is not compared bit for bit.
struct qsa_window_log {
    std::vector<std::string> hit; // QWEN4_QSA_KV_WINDOW_HIT lines
    long c0_min = -1;             // the first cell of the windows in them
};

static void qsa_window_log_cb(ggml_log_level level, const char * text, void * user_data) {
    auto * wl = (qsa_window_log *) user_data;
    if (const char * p = strstr(text, "QWEN4_QSA_KV_WINDOW_HIT ")) {
        wl->hit.emplace_back(text, strcspn(text, "\n"));
        if (const char * c = strstr(p, " c0=")) {
            const long c0 = strtol(c + 4, nullptr, 10);
            wl->c0_min = wl->c0_min < 0 ? c0 : std::min(wl->c0_min, c0);
        }
    }
    if (level == GGML_LOG_LEVEL_ERROR) {
        fputs(text, stderr);
    }
}

static int test_qsa_window(const size_t seed, const float stdev) {
    qsa_window_log wl;
    llama_log_set(qsa_window_log_cb, &wl);

    const bool on    = ggml_kperf_on_for(GGML_KPERF_QWEN4_QSA_KV_WINDOW, "qwen4exp");
    const bool trace = ggml_kperf_trace(GGML_KPERF_QWEN4_QSA_KV_WINDOW);

    gguf_context_ptr gguf_ctx = get_gguf_ctx(LLM_ARCH_QWEN4EXP, true);
    gguf_set_val_u32(gguf_ctx.get(), llama_arch_kv_name(LLM_ARCH_QWEN4EXP, LLM_KV_ATTENTION_INDEXER_TOP_K).c_str(), 64);
    llama_model_ptr model = get_model(gguf_ctx.get(), nullptr, seed, stdev, {});
    const uint32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));
    const std::vector<llama_token> tokens = get_tokens(4096, n_vocab, seed);

    const uint32_t n_ctx  = 2048;
    const uint32_t n_ub   = 64;
    const uint32_t n_tail = 4; // one batch of 4 tokens, as the checkpoint tail of a server prompt
    const uint32_t n_one  = 6; // then single tokens

    // the logits of sequence 1: the last prompt token, the batch of n_tail tokens, the single tokens; the window lines of the run
    auto run = [&](bool fa, uint32_t n_other, uint32_t n_req, size_t & n_hit) {
        llama_context_params cparams = llama_context_default_params();
        cparams.n_ctx           = n_ctx;
        cparams.n_batch         = n_ub;
        cparams.n_ubatch        = n_ub;
        cparams.n_seq_max       = 2;
        cparams.kv_unified      = true;
        cparams.n_threads       = 4;
        cparams.n_threads_batch = 4;
        cparams.flash_attn_type = fa ? LLAMA_FLASH_ATTN_TYPE_ENABLED : LLAMA_FLASH_ATTN_TYPE_DISABLED;
        llama_context_ptr ctx(llama_init_from_model(model.get(), cparams));
        if (!ctx) {
            throw std::runtime_error("failed to create the llama context");
        }
        common_batch batch(ctx.get());
        std::vector<float> res;
        auto decode = [&](llama_seq_id s, size_t i_tok, uint32_t n, llama_pos pos0, bool all_out) {
            batch.clear();
            for (uint32_t i = 0; i < n; i++) {
                batch.add(tokens[i_tok + i], pos0 + (llama_pos) i, s, all_out || i + 1 == n);
            }
            if (llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
                throw std::runtime_error("failed to decode");
            }
        };
        // the logits of the last n_out tokens of the batch
        auto keep = [&](int32_t n_out) {
            for (int32_t i = -n_out; i < 0; i++) {
                const float * logits = llama_get_logits_ith(ctx.get(), i);
                if (logits == nullptr) {
                    throw std::runtime_error("no logits");
                }
                res.insert(res.end(), logits, logits + n_vocab);
            }
        };
        // sequence 0: other text
        for (uint32_t i = 0; i < n_other; i += n_ub) {
            decode(0, i, std::min(n_ub, n_other - i), (llama_pos) i, false);
        }
        wl.hit.clear();
        wl.c0_min = -1;
        // sequence 1: the request, the same tokens and positions in every run
        const size_t t0 = 2048;
        for (uint32_t i = 0; i < n_req; i += n_ub) {
            decode(1, t0 + i, std::min(n_ub, n_req - i), (llama_pos) i, false);
        }
        keep(1);
        decode(1, t0 + n_req, n_tail, (llama_pos) n_req, true);
        keep((int32_t) n_tail);
        for (uint32_t i = 0; i < n_one; i++) {
            decode(1, t0 + n_req + n_tail + i, 1, (llama_pos) (n_req + n_tail + i), false);
            keep(1);
        }
        n_hit = wl.hit.size();
        return res;
    };

    bool ok = true;
    for (const bool fa : { true, false }) {
        // a request within the top-k budget (dense prompt, sparse single tokens) and one above it (sparse prompt ubatches)
        for (const uint32_t n_req : { 40u, 200u }) {
            size_t n_hit_alone = 0;
            const std::vector<float> alone = run(fa, 0, n_req, n_hit_alone);
            // FNV-1a of the logits alone: the entry does not change them (compare with GGML_KPERF_OFF=qwen4.qsa_kv_window)
            uint64_t h = 1469598103934665603ull;
            for (const uint8_t b : std::vector<uint8_t>((const uint8_t *) alone.data(), (const uint8_t *) (alone.data() + alone.size()))) {
                h = (h ^ b)*1099511628211ull;
            }
            LOG("qwen4exp: qsa window, flash attention %s, request of %u tokens alone: logits hash %016llx\n", fa ? "on" : "off", n_req,
                (unsigned long long) h);
            // the other sequence ends before a thread boundary of the split of one token over K (4 threads), across one, far before;
            // at a cell that is not a multiple of 8; and so near the end of the cache that the window (padded to 256 cells) does not
            // fit after the first cell of the request and moves down (it then starts in the other sequence: not compared; the request
            // ends 8 cells before the end of the cache)
            const uint32_t n_win = (n_req + n_tail + n_one + 255)/256*256;
            for (const uint32_t n_other : { 304u, 368u, 1008u, 300u, n_ctx - (n_req + n_tail + n_one) - 8 }) {
                size_t n_hit = 0;
                const bool near_end = n_other + n_win > n_ctx;
                const std::vector<float> next = run(fa, n_other, n_req, n_hit);
                // the windows start at the first cell of the request (n_other), else they are not compared; without the trace a
                // start at a multiple of 16 cells is taken to be one (the windows keep 16-byte views), unless the window moved down
                const bool cmp = on && trace ? wl.c0_min == (long) n_other : n_other % 16 == 0 && !near_end;
                size_t n_diff = 0;
                float max_diff = 0.0f;
                for (size_t i = 0; i < alone.size() && i < next.size(); i++) {
                    if (memcmp(&alone[i], &next[i], sizeof(float)) != 0) {
                        n_diff++;
                        max_diff = std::max(max_diff, std::fabs(alone[i] - next[i]));
                    }
                }
                const bool ok_same = next.size() == alone.size() && (n_diff == 0 || !cmp);
                // the window is taken next to the other sequence only (with the trace, and the entry on)
                const bool ok_path = !trace || !on || (n_hit > 0 && n_hit_alone == 0 && (!near_end || (wl.c0_min >= 0 && wl.c0_min < (long) n_other)));
                LOG("qwen4exp: qsa window, flash attention %s, request of %u tokens next to %u cells of sequence 0: %zu of %zu logits differ "
                    "from the request alone (max %g): %s; window lines %zu (alone %zu)%s, from cell %ld\n", fa ? "on" : "off", n_req, n_other,
                    n_diff, alone.size(), (double) max_diff, !cmp ? "not compared" : ok_same ? "OK" : "FAIL", n_hit, n_hit_alone,
                    !trace || !on ? "" : ok_path ? ": OK" : ": FAIL", wl.c0_min);
                ok = ok && ok_same && ok_path;
            }
        }
    }
    LOG("qwen4exp: qsa window (qwen4.qsa_kv_window %s): %s\n", on ? "on" : "off", ok ? "OK" : "FAIL");

    llama_log_set(nullptr, nullptr);
    return ok ? 0 : 1;
}

// --spec-draft-target-io: a qwen4exp MTP draft model loaded with no_tok_embd_output has no token embedding and no output head and
// takes those of the model of ctx_other; the context constructor refuses what it cannot take (no MTP context, no ctx_other, a model
// of another n_embd or vocabulary, a model without them) with an error, before the graphs are reserved; --fit measures such a draft
// next to a context of the target (CPU only)
struct target_io_log {
    std::string errors;
    std::string all; // every level (--fit passes the lines below its level on as debug lines)
};

static void target_io_log_cb(ggml_log_level level, const char * text, void * user_data) {
    target_io_log * log = static_cast<target_io_log *>(user_data);
    if (level == GGML_LOG_LEVEL_ERROR) {
        log->errors += text;
    }
    log->all += text;
}

static int test_target_io(const size_t seed, const float stdev) {
    bool ok = true;
    auto check = [&](bool cond, const std::string & what) {
        LOG("%s: %s\n", cond ? "OK  " : "FAIL", what.c_str());
        ok = ok && cond;
    };

    // the qwen4exp model with an MTP layer, written to a file: no_tok_embd_output acts at a load from a file
    const std::string path = get_tmp_gguf_path();
    {
        gguf_context_ptr gguf_ctx = get_gguf_ctx(LLM_ARCH_QWEN4EXP, true, 0, 1);
        llama_model_ptr model = get_model(gguf_ctx.get(), nullptr, seed, stdev, {}, LLAMA_SPLIT_MODE_LAYER, nullptr, true);
        llama_model_save_to_file(model.get(), path.c_str());
    }

    ggml_backend_dev_t no_devs[] = { nullptr };
    auto load = [&](bool no_io) {
        llama_model_params mp = llama_model_default_params();
        mp.devices            = no_devs;
        mp.progress_callback  = silent_model_load_progress;
        mp.load_mtp           = true;
        mp.no_tok_embd_output = no_io;
        return llama_model_ptr(llama_model_load_from_file(path.c_str(), mp));
    };
    llama_model_ptr target = load(false);
    llama_model_ptr draft  = load(true);
    if (!target || !draft) {
        std::filesystem::remove(path);
        check(false, "the target and the draft model load");
        return 1;
    }

    auto params = [](llama_context_type type, llama_context * other) {
        llama_context_params cp = llama_context_default_params();
        cp.n_ctx           = 256;
        cp.n_threads       = 4;
        cp.n_threads_batch = 4;
        cp.n_ubatch        = 64;
        cp.ctx_type        = type;
        cp.ctx_other       = other;
        return cp;
    };
    llama_context_ptr ctx_tgt(llama_init_from_model(target.get(), params(LLAMA_CONTEXT_TYPE_DEFAULT, nullptr)));
    check(ctx_tgt != nullptr, "the target context");

    // targets that do not fit: a model of another n_embd (step35), of another vocabulary (chameleon)
    std::vector<std::pair<std::string, std::pair<llama_model_ptr, llama_context_ptr>>> others;
    for (const llm_arch arch : { LLM_ARCH_STEP35, LLM_ARCH_CHAMELEON }) {
        gguf_context_ptr gguf_ctx = get_gguf_ctx(arch, moe_mandatory(arch));
        others.emplace_back(llama_arch_name(arch), get_model_and_ctx(gguf_ctx.get(), nullptr, seed, stdev, {}));
    }

    target_io_log log;
    llama_log_set(target_io_log_cb, &log);
    auto refused = [&](const std::string & what, llama_context_type type, llama_context * other, const std::string & want) {
        log.errors.clear();
        llama_context_ptr ctx(llama_init_from_model(draft.get(), params(type, other)));
        check(ctx == nullptr && log.errors.find(want) != std::string::npos, what + ": refused (" + want + ")");
    };
    const std::string no_other = "needs an MTP context with ctx_other";
    const std::string no_fit   = "has no token embedding or output head of";
    refused("a context that is not an MTP context", LLAMA_CONTEXT_TYPE_DEFAULT, ctx_tgt.get(), no_other);
    refused("an MTP context without ctx_other", LLAMA_CONTEXT_TYPE_MTP, nullptr, no_other);
    for (auto & [name, mc] : others) {
        refused("an MTP context with the " + name + " model as ctx_other", LLAMA_CONTEXT_TYPE_MTP, mc.second.get(), no_fit);
    }
    log.errors.clear();
    llama_context_ptr ctx_dft(llama_init_from_model(draft.get(), params(LLAMA_CONTEXT_TYPE_MTP, ctx_tgt.get())));
    check(ctx_dft != nullptr && log.errors.empty(), "an MTP context with the target as ctx_other is made, the graphs take its token embedding and output head");

    // --fit with the draft as the extra model (-md and --spec-draft-target-io): the draft context needs the target as ctx_other, so the
    // fit makes it next to a context of the target model (an MTP context logs its hnorm mode); before, the fit went on without the
    // memory of the draft
    {
        llama_model_params mp_tgt = llama_model_default_params();
        mp_tgt.devices           = no_devs;
        mp_tgt.progress_callback = silent_model_load_progress;
        mp_tgt.load_mtp          = true; // the file has the MTP layer, as the load above
        llama_model_params mp_dft = mp_tgt;
        mp_dft.no_tok_embd_output = true;
        llama_context_params cp_tgt = params(LLAMA_CONTEXT_TYPE_DEFAULT, nullptr);
        llama_context_params cp_dft = params(LLAMA_CONTEXT_TYPE_MTP, nullptr);
        std::vector<float>                            tensor_split(llama_max_devices(), 0.0f);
        std::vector<llama_model_tensor_buft_override> tbo(llama_max_tensor_buft_overrides(), { nullptr, nullptr });
        std::vector<size_t>                           margins(llama_max_devices(), 0);
        const common_fit_extra_model extra = { { path }, &mp_dft, &cp_dft, /*.shares_model =*/ false };
        log.errors.clear();
        log.all.clear();
        const common_params_fit_status status = common_fit_params({ path }, &mp_tgt, &cp_tgt, tensor_split.data(), tbo.data(),
            margins.data(), cp_tgt.n_ctx, &extra, GGML_LOG_LEVEL_ERROR);
        const bool fit_ok = status == COMMON_PARAMS_FIT_STATUS_SUCCESS && log.errors.find(no_other) == std::string::npos &&
            log.all.find("mtp_hnorm") != std::string::npos;
        if (!fit_ok) {
            LOG("fit status %d, errors: %s\n", int(status), log.errors.c_str());
        }
        check(fit_ok, "--fit measures the draft context, made next to a context of the target model as ctx_other");
    }
    std::filesystem::remove(path);
    llama_log_set(nullptr, nullptr);

    // the draft context goes before the target model (ctx_other and its model outlive the draft context)
    ctx_dft.reset();
    LOG("qwen4exp target io: %s\n", ok ? "OK" : "FAIL");
    return ok ? 0 : 1;
}

// the warning of the context constructor for attention without flash attention on an F16/BF16 V cache on AMD WMMA (CPU only, no
// decode): a copy of the CPU device under a registry named "ROCm" stands for a ROCm device, ggml_kperf_set_device_ok for the gfx1103
// device that the HIP backend finds
struct kqv_wmma_log {
    int         n_warn       = 0;
    std::string warn;
    bool        fa_probe_off = false;
};

static void kqv_wmma_log_cb(ggml_log_level level, const char * text, void * user_data) {
    auto * wl = (kqv_wmma_log *) user_data;
    if (level == GGML_LOG_LEVEL_WARN && strstr(text, "V cache on an AMD WMMA device") != nullptr) {
        wl->n_warn++;
        wl->warn = text;
    }
    if (strstr(text, "Flash Attention not supported, set to disabled") != nullptr) {
        wl->fa_probe_off = true;
    }
    if (level == GGML_LOG_LEVEL_ERROR) {
        fputs(text, stderr);
    }
}

static const char * kqv_wmma_reg_name(ggml_backend_reg_t) {
    return "ROCm";
}

static const char * kqv_wmma_dev_name(ggml_backend_dev_t) {
    return "ROCm0";
}

static int test_kqv_wmma_warn(const size_t seed, const float stdev) {
    bool ok = true;
    auto check = [&](bool cond, const std::string & what) {
        LOG("%s: %s\n", cond ? "OK  " : "FAIL", what.c_str());
        ok = ok && cond;
    };

    // the functions and the context of the CPU device: CPU buffers and backends, so the flash attention probe sees another device
    // than the one of the layers and turns flash_attn = auto off
    ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    ggml_backend_reg rocm_reg = {};
    rocm_reg.api_version    = GGML_BACKEND_API_VERSION;
    rocm_reg.iface.get_name = kqv_wmma_reg_name;
    ggml_backend_device rocm_dev = { cpu_dev->iface, &rocm_reg, cpu_dev->context };
    rocm_dev.iface.get_name = kqv_wmma_dev_name;

    std::vector<gguf_context_ptr> gguf_ctxs;
    // n_gpu_layers counts the output layer: the last n_gpu_layers - 1 layers are on dev
    auto load = [&](llm_arch arch, ggml_backend_dev_t dev, int32_t n_gpu_layers) {
        gguf_ctxs.push_back(get_gguf_ctx(arch, moe_mandatory(arch)));
        ggml_backend_dev_t devs[] = { dev, nullptr };
        llama_model_params mp = llama_model_default_params();
        mp.devices           = devs;
        mp.n_gpu_layers      = n_gpu_layers;
        mp.progress_callback = silent_model_load_progress;
        tensor_data_params tp = { seed, stdev };
        llama_model_ptr model(llama_model_init_from_user(gguf_ctxs.back().get(), set_tensor_data, &tp, mp));
        if (!model) {
            throw std::runtime_error("failed to create llama model");
        }
        return model;
    };
    const llama_model_ptr llama_rocm = load(LLM_ARCH_LLAMA, &rocm_dev, -1);
    const llama_model_ptr llama_cpu  = load(LLM_ARCH_LLAMA, cpu_dev, -1);
    const llama_model_ptr llama_out  = load(LLM_ARCH_LLAMA, &rocm_dev, 1);
    const llama_model_ptr llama_last = load(LLM_ARCH_LLAMA, &rocm_dev, 2);
    // gemma4: layers 5 to 9 read the KV cache of layer 3 or 4
    const llama_model_ptr gemma4_shared = load(LLM_ARCH_GEMMA4, &rocm_dev, 6);
    const llama_model_ptr llada_rocm    = load(LLM_ARCH_LLADA, &rocm_dev, -1);

    kqv_wmma_log wl;
    llama_log_set(kqv_wmma_log_cb, &wl);
    const bool device_ok = ggml_kperf_device_ok();

    // the number of warning lines of one context
    auto warns = [&](const llama_model_ptr & model, llama_flash_attn_type fa, ggml_type type_v, bool offload_kqv = true, bool gfx1103 = true) {
        llama_context_params cp = llama_context_default_params();
        cp.n_ctx           = 256;
        cp.n_batch         = 64;
        cp.n_ubatch        = 64;
        cp.n_threads       = 4;
        cp.n_threads_batch = 4;
        cp.flash_attn_type = fa;
        cp.type_k          = type_v;
        cp.type_v          = type_v;
        cp.offload_kqv     = offload_kqv;
        wl = {};
        ggml_kperf_set_device_ok(gfx1103);
        llama_context_ptr ctx(llama_init_from_model(model.get(), cp));
        ggml_kperf_set_device_ok(device_ok);
        if (!ctx) {
            throw std::runtime_error("failed to create llama context");
        }
        return wl.n_warn;
    };
    const auto fa_off  = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    const auto fa_auto = LLAMA_FLASH_ATTN_TYPE_AUTO;
    const auto fa_on   = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    auto warned = [&](const char * label) { return wl.warn.find(label) != std::string::npos; };

    check(warns(llama_rocm, fa_off, GGML_TYPE_F16) == 1 && warned("flash_attn = off with a f16 V cache"), "flash_attn off, F16 V: one warning");
    check(warns(llama_rocm, fa_off, GGML_TYPE_BF16) == 1 && warned("flash_attn = off with a bf16 V cache"), "flash_attn off, BF16 V: one warning");
    check(warns(llama_rocm, fa_auto, GGML_TYPE_F16) == 1 && wl.fa_probe_off && warned("flash_attn = auto (resolved to off) with a f16 V cache"),
            "flash_attn auto that the probe turns off, F16 V: one warning");
    check(warns(llama_rocm, fa_on, GGML_TYPE_F16) == 0, "flash_attn on: no warning");
    check(warns(llama_rocm, fa_off, GGML_TYPE_F32) == 0, "F32 V: no warning");
    check(warns(llama_rocm, fa_off, GGML_TYPE_F16, false) == 0, "no offload_kqv: no warning");
    check(warns(llama_rocm, fa_off, GGML_TYPE_F16, true, false) == 0, "no gfx1103 device: no warning");
    check(warns(llama_cpu, fa_off, GGML_TYPE_F16) == 0, "the layers on the CPU device: no warning");
    check(warns(llama_out, fa_off, GGML_TYPE_F16) == 0, "only the output layer on the ROCm device: no warning");
    check(warns(llama_last, fa_off, GGML_TYPE_F16) == 1, "only the last layer on the ROCm device: one warning");
    check(warns(gemma4_shared, fa_off, GGML_TYPE_F16) == 1, "gemma4, only the layers that read the KV cache of another layer on the ROCm device: one warning");
    check(warns(llada_rocm, fa_off, GGML_TYPE_F16) == 0, "llada (no KV cache): no warning");

    llama_log_set(nullptr, nullptr);
    LOG("kqv wmma warning: %s\n", ok ? "OK" : "FAIL");
    return ok ? 0 : 1;
}

#if defined(__linux__)
// qwen4.ple_mlock: one process per setting (the kperf table reads the environment once, VmLck and RLIMIT_MEMLOCK belong to the
// process). A child loads the qwen4exp model of the test on the CPU (its PLE table has 512 rows of 64 values, far below a memlock
// limit of 8 MiB, so the lock can succeed here), decodes, frees the model and writes what it saw to fd. One setting loads the same
// model with a PLE table above 8 MiB under a limit of 8 MiB (the limit of a service without LimitMEMLOCK=). The entry locks the
// token embedding table too, with a lock of its own
static constexpr long ple_limit_8mib = 8*1024*1024;
// a limit with room for the locked range of the PLE table only (computed from the file), not for the token embedding table too
static constexpr long ple_limit_ple_only = -2;

struct ple_setting {
    const char *         name;
    const char *         on;        // GGML_KPERF_ON, nullptr: unset
    const char *         off;       // GGML_KPERF_OFF, nullptr: unset
    bool                 device;    // the device rule of the entry is met (a gfx1103 HIP device)
    long                 limit;     // soft RLIMIT_MEMLOCK in bytes, -1: unchanged, ple_limit_ple_only
    bool                 big;       // the model with the PLE table above 8 MiB (a file)
    bool                 file;      // load a GGUF file of the test with llama_model_load_from_file, else the model from metadata
    enum llama_load_mode load_mode; // of the file
    enum llama_lazy_mode lazy_mode; // of the file
    bool                 locked;    // expected: the PLE table is locked
    bool                 tok;       // expected: the token embedding table is locked
    bool                 warned;    // expected: one warning of the entry
};

static const ple_setting ple_settings[] = {
    // name              on                 off                device limit               big    file   load_mode              lazy_mode            locked tok    warned
    { "on",              "qwen4.ple_mlock", nullptr,           false, -1,                 false, false, LLAMA_LOAD_MODE_NONE,  LLAMA_LAZY_MODE_OFF, true,  true,  false },
    { "device",          nullptr,           nullptr,           true,  -1,                 false, false, LLAMA_LOAD_MODE_NONE,  LLAMA_LAZY_MODE_OFF, true,  true,  false },
    { "limit0",          "qwen4.ple_mlock", nullptr,           false, 0,                  false, false, LLAMA_LOAD_MODE_NONE,  LLAMA_LAZY_MODE_OFF, false, false, true  },
    { "off",             "qwen4.ple_mlock", "qwen4.ple_mlock", false, -1,                 false, false, LLAMA_LOAD_MODE_NONE,  LLAMA_LAZY_MODE_OFF, false, false, false },
    { "device-off",      nullptr,           "qwen4.ple_mlock", true,  -1,                 false, false, LLAMA_LOAD_MODE_NONE,  LLAMA_LAZY_MODE_OFF, false, false, false },
    { "no-device",       nullptr,           nullptr,           false, -1,                 false, false, LLAMA_LOAD_MODE_NONE,  LLAMA_LAZY_MODE_OFF, false, false, false },
    // the file read into an anonymous CPU buffer: the path of the server on an APU (no mmap, no lazy table)
    { "file",            "qwen4.ple_mlock", nullptr,           false, -1,                 false, true,  LLAMA_LOAD_MODE_NONE,  LLAMA_LAZY_MODE_OFF, true,  true,  false },
    // the same path with the PLE table above the limit of 8 MiB and the device (on by default, no variable): one warning, the PLE
    // table stays pageable, the token embedding table (far below 8 MiB here) is locked
    { "file-limit-8mib", nullptr,           nullptr,           true,  ple_limit_8mib,     true,  true,  LLAMA_LOAD_MODE_NONE,  LLAMA_LAZY_MODE_OFF, false, true,  true  },
    // room for the PLE table only: one warning, the token embedding table stays pageable, its failed lock leaves the PLE lock whole
    { "file-limit-ple",  "qwen4.ple_mlock", nullptr,           false, ple_limit_ple_only, false, true,  LLAMA_LOAD_MODE_NONE,  LLAMA_LAZY_MODE_OFF, true,  false, true  },
    // the load mode locks the whole buffer itself: no second lock of the entry
    { "file-mlock",      "qwen4.ple_mlock", nullptr,           false, -1,                 false, true,  LLAMA_LOAD_MODE_MLOCK, LLAMA_LAZY_MODE_OFF, false, false, false },
    // a lazy table (rows read on demand from the file) and a mapped file are not anonymous memory
    { "file-mmap-lazy",  "qwen4.ple_mlock", nullptr,           false, -1,                 false, true,  LLAMA_LOAD_MODE_MMAP,  LLAMA_LAZY_MODE_ON,  false, false, false },
    { "file-mmap",       "qwen4.ple_mlock", nullptr,           false, -1,                 false, true,  LLAMA_LOAD_MODE_MMAP,  LLAMA_LAZY_MODE_OFF, false, false, false },
};

static const ple_setting * find_ple_setting(const std::string & name) {
    for (const ple_setting & ps : ple_settings) {
        if (name == ps.name) {
            return &ps;
        }
    }
    return nullptr;
}

static const char * ple_tensor_name = "per_layer_token_embd.weight";
static const char * tok_tensor_name = "token_embd.weight";

// the size of a table (the PLE table by default) in a GGUF file
static size_t ple_bytes_of_file(const std::string & path, const char * name = ple_tensor_name) {
    gguf_init_params gparams = { /*.no_alloc =*/ true, /*.ctx =*/ nullptr };
    gguf_context_ptr gfile(gguf_init_from_file(path.c_str(), gparams));
    const int64_t tid = gfile ? gguf_find_tensor(gfile.get(), name) : -1;
    return tid >= 0 ? gguf_get_tensor_size(gfile.get(), tid) : 0;
}

// RLIMIT_MEMLOCK as the warning prints it (llama_mlock_limit_str), for a limit of whole pages
static std::string ple_limit_str(const long v) {
    if (v == 0) {
        return "0 bytes";
    }
    if (v < 1024*1024) {
        return std::to_string(v/1024) + " KiB";
    }
    if (v % (1024*1024) == 0) {
        return std::to_string(v/(1024*1024)) + " MiB";
    }
    char buf[64];
    snprintf(buf, sizeof(buf), "%.2f MiB", v/1024.0/1024.0);
    return buf;
}

static long ple_vmlck_kb() {
    FILE * f = fopen("/proc/self/status", "r");
    if (f == nullptr) {
        return -1;
    }
    char line[256];
    long kb = -1;
    while (fgets(line, sizeof(line), f)) {
        if (strncmp(line, "VmLck:", 6) == 0) {
            kb = strtol(line + 6, nullptr, 10);
            break;
        }
    }
    fclose(f);
    return kb;
}

// the name of the mapping of /proc/self/maps that holds addr ("[heap]", "" for anonymous memory), "-" if none does
static std::string ple_mapping_of(uintptr_t addr) {
    FILE * f = fopen("/proc/self/maps", "r");
    if (f == nullptr) {
        return "?";
    }
    char line[1024];
    std::string res = "-";
    while (fgets(line, sizeof(line), f)) {
        unsigned long lo = 0;
        unsigned long hi = 0;
        int name_pos = 0;
        if (sscanf(line, "%lx-%lx %*s %*s %*s %*s %n", &lo, &hi, &name_pos) >= 2 && addr >= lo && addr < hi) {
            res = std::string(line + name_pos);
            while (!res.empty() && (res.back() == '\n' || res.back() == ' ')) {
                res.pop_back();
            }
            break;
        }
    }
    fclose(f);
    return res;
}

struct ple_log {
    int         n_locked = 0; // INFO lines of a successful lock of the PLE table
    int         n_range  = 0; // trace lines with its locked range
    int         n_tok_locked = 0; // the same for the token embedding table
    int         n_tok_range  = 0;
    int         n_warn   = 0; // WARN lines of the entry
    int         n_other  = 0; // other lines of the entry
    int         n_mlock_warn = 0; // warnings of the lock of --load-mode mlock (llama_mlock)
    std::string warn;
    std::string cpu_buffer; // the size line of the CPU model buffer
    uintptr_t   range_addr = 0; // the locked ranges of the trace lines
    size_t      range_size = 0;
    uintptr_t   tok_range_addr = 0;
    size_t      tok_range_size = 0;
};

// "<addr> + <size> bytes" of a trace line, after its text
static void ple_parse_range(const char * p, const char * text, uintptr_t & addr, size_t & size) {
    void * a = nullptr;
    size_t n = 0;
    if (sscanf(strstr(p, text) + strlen(text), "%p + %zu", &a, &n) == 2) {
        addr = (uintptr_t) a;
        size = n;
    }
}

static void ple_log_cb(ggml_log_level level, const char * text, void * user_data) {
    auto * pl = (ple_log *) user_data;
    if (level == GGML_LOG_LEVEL_ERROR) {
        fputs(text, stderr);
    }
    if (strstr(text, "failed to mlock")) {
        pl->n_mlock_warn++;
    }
    if (strstr(text, "CPU model buffer size =")) {
        pl->cpu_buffer = text;
        while (!pl->cpu_buffer.empty() && pl->cpu_buffer.back() == '\n') {
            pl->cpu_buffer.pop_back();
        }
    }
    const char * p = strstr(text, "load_tensors: qwen4.ple_mlock: ");
    if (p == nullptr) {
        return;
    }
    if (level == GGML_LOG_LEVEL_INFO && strstr(p, "locked the PLE table in RAM (")) {
        pl->n_locked++;
    } else if (level == GGML_LOG_LEVEL_INFO && strstr(p, "locked the token embedding table in RAM (")) {
        pl->n_tok_locked++;
    } else if (level == GGML_LOG_LEVEL_INFO && strstr(p, "locked range ")) {
        pl->n_range++;
        ple_parse_range(p, "locked range ", pl->range_addr, pl->range_size);
    } else if (level == GGML_LOG_LEVEL_INFO && strstr(p, "locked token embedding range ")) {
        pl->n_tok_range++;
        ple_parse_range(p, "locked token embedding range ", pl->tok_range_addr, pl->tok_range_size);
    } else if (level == GGML_LOG_LEVEL_WARN) {
        pl->n_warn++;
        pl->warn = text;
        while (!pl->warn.empty() && pl->warn.back() == '\n') {
            pl->warn.pop_back();
        }
    } else {
        pl->n_other++;
    }
}

static int test_ple_mlock_child(const size_t seed, const float stdev, const int fd, const std::string & name, const std::string & path) {
    const ple_setting * ps = find_ple_setting(name);
    if (ps == nullptr) {
        return 1;
    }
#if defined(__GLIBC__)
    // the CPU buffer of the model comes from the heap, and stays mapped after free (no trim): a range that is not unlocked before
    // the buffer is freed stays in VmLck after llama_model_free
    mallopt(M_MMAP_THRESHOLD, 32*1024*1024);
    mallopt(M_TRIM_THRESHOLD, 1024*1024*1024);
#endif
    ple_log pl;
    llama_log_set(ple_log_cb, &pl);

    // the device rule as the setting says, whatever backends this build has: a HIP backend sets it when it registers
    ggml_backend_dev_count();
    ggml_kperf_set_device_ok(ps->device);

    const long vmlck_base = ple_vmlck_kb();
    llama_model_ptr model;
    if (ps->file) {
        llama_model_params mparams = llama_model_default_params();
        ggml_backend_dev_t no_devs[] = { nullptr };
        mparams.devices           = no_devs;
        mparams.progress_callback = silent_model_load_progress;
        mparams.load_mode         = ps->load_mode;
        mparams.lazy_mode         = ps->lazy_mode;
        model.reset(llama_model_load_from_file(path.c_str(), mparams));
    } else {
        gguf_context_ptr gguf_ctx = get_gguf_ctx(LLM_ARCH_QWEN4EXP, true);
        model = get_model(gguf_ctx.get(), nullptr, seed, stdev, {});
    }
    if (!model) {
        return 1;
    }
    const long vmlck_loaded = ple_vmlck_kb();

    llama_context_params ctx_params = llama_context_default_params();
    ctx_params.n_ctx           = 0;
    ctx_params.n_threads       = 4;
    ctx_params.n_threads_batch = 4;
    ctx_params.n_ubatch        = 64;
    llama_context_ptr lctx(llama_init_from_model(model.get(), ctx_params));
    if (!lctx) {
        return 1;
    }
    const uint32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));
    const std::vector<llama_token> tokens = get_tokens(72, n_vocab, seed);
    common_batch batch(lctx.get());
    uint64_t hash = 1469598103934665603ULL;
    uint32_t pos = 0;
    for (const uint32_t n : { 70u, 1u, 1u }) {
        batch.clear();
        for (uint32_t i = 0; i < n; i++) {
            batch.add(tokens[pos + i], pos + i, 0, true);
        }
        if (llama_process(lctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
            return 1;
        }
        for (uint32_t i = 0; i < n; i++) {
            const float * logits = llama_get_logits_ith(lctx.get(), i);
            for (uint32_t j = 0; j < n_vocab; j++) {
                uint32_t bits;
                memcpy(&bits, &logits[j], sizeof(bits));
                hash = (hash ^ bits) * 1099511628211ULL;
            }
        }
        pos += n;
    }
    const long vmlck_decoded = ple_vmlck_kb();
    lctx.reset();
    model.reset();
    const long vmlck_freed = ple_vmlck_kb();

    // the sizes of the tables, from the file of the setting (the same model for the settings that do not load a file)
    const size_t ple_bytes = ple_bytes_of_file(path);
    const size_t tok_bytes = ple_bytes_of_file(path, tok_tensor_name);

    FILE * out = fdopen(fd, "w");
    if (out == nullptr) {
        return 1;
    }
    fprintf(out, "locked %d\n", pl.n_locked);
    fprintf(out, "range %d\n", pl.n_range);
    fprintf(out, "warned %d\n", pl.n_warn);
    fprintf(out, "other %d\n", pl.n_other);
    fprintf(out, "warn %s\n", pl.warn.c_str());
    fprintf(out, "mlock_warned %d\n", pl.n_mlock_warn);
    fprintf(out, "cpu_buffer %s\n", pl.cpu_buffer.c_str());
    fprintf(out, "ple_bytes %zu\n", ple_bytes);
    fprintf(out, "page %ld\n", sysconf(_SC_PAGESIZE));
    fprintf(out, "vmlck_base %ld\n", vmlck_base);
    fprintf(out, "vmlck_loaded %ld\n", vmlck_loaded);
    fprintf(out, "vmlck_decoded %ld\n", vmlck_decoded);
    fprintf(out, "vmlck_freed %ld\n", vmlck_freed);
    // where a locked range was, after the free (the trace line gives its start)
    const uintptr_t freed_addr = pl.range_addr ? pl.range_addr : pl.tok_range_addr;
    fprintf(out, "freed_mapping %s\n", freed_addr ? ple_mapping_of(freed_addr).c_str() : "?");
    fprintf(out, "logits %016" PRIx64 "\n", hash);
    fprintf(out, "tok_locked %d\n", pl.n_tok_locked);
    fprintf(out, "tok_range %d\n", pl.n_tok_range);
    fprintf(out, "tok_bytes %zu\n", tok_bytes);
    fprintf(out, "ple_range_addr %" PRIuPTR "\n", pl.range_addr);
    fprintf(out, "ple_range_size %zu\n", pl.range_size);
    fprintf(out, "tok_range_addr %" PRIuPTR "\n", pl.tok_range_addr);
    fprintf(out, "tok_range_size %zu\n", pl.tok_range_size);
    fclose(out);
    return 0;
}

// the output of a child (self: the path of this binary) with --ple-mlock-child for one setting
static std::string run_ple_mlock_child(const char * self, const size_t seed, const float stdev, const char * name, const std::string & path,
        const char * on, const char * off, const char * trace, const long limit) {
    int fds[2];
    GGML_ASSERT(pipe(fds) == 0);
    fflush(stdout);
    fflush(stderr);
    const pid_t pid = fork();
    GGML_ASSERT(pid >= 0);
    if (pid == 0) {
        close(fds[0]);
        for (const auto & [var, value] : { std::make_pair("GGML_KPERF_ON", on), std::make_pair("GGML_KPERF_OFF", off),
                                            std::make_pair("GGML_KPERF_TRACE", trace) }) {
            if (value) {
                setenv(var, value, 1);
            } else {
                unsetenv(var);
            }
        }
        if (limit >= 0) {
            // lowering the soft limit needs no privilege
            struct rlimit lim;
            if (getrlimit(RLIMIT_MEMLOCK, &lim) != 0) {
                _exit(126);
            }
            lim.rlim_cur = (rlim_t) limit;
            if (setrlimit(RLIMIT_MEMLOCK, &lim) != 0) {
                _exit(126);
            }
        }
        const std::string fd_s    = std::to_string(fds[1]);
        const std::string seed_s  = std::to_string(seed);
        const std::string stdev_s = std::to_string(stdev);
        execl(self, self, "--ple-mlock-child", fd_s.c_str(), name, path.c_str(),
                "-s", seed_s.c_str(), "-d", stdev_s.c_str(), (char *) nullptr);
        _exit(127);
    }
    close(fds[1]);
    std::string res;
    char buf[4096];
    ssize_t n;
    while ((n = read(fds[0], buf, sizeof(buf))) > 0) {
        res.append(buf, (size_t) n);
    }
    close(fds[0]);
    int status = 0;
    waitpid(pid, &status, 0);
    if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) {
        return "child failed, status " + std::to_string(status) + "\n";
    }
    return res;
}

// root or CAP_IPC_LOCK: RLIMIT_MEMLOCK does not limit mlock
static bool ple_mlock_without_limit() {
    if (geteuid() == 0) {
        return true;
    }
    FILE * f = fopen("/proc/self/status", "r");
    if (f == nullptr) {
        return false;
    }
    char line[256];
    unsigned long long cap = 0;
    while (fgets(line, sizeof(line), f)) {
        if (strncmp(line, "CapEff:", 7) == 0) {
            cap = strtoull(line + 7, nullptr, 16);
            break;
        }
    }
    fclose(f);
    return (cap >> 14) & 1; // CAP_IPC_LOCK
}

// the GGUF file of the test, in TMPDIR; removed at the end
struct ple_tmp_file {
    std::string path;

    ple_tmp_file() {
        const char * dir = getenv("TMPDIR");
        std::string tmpl = std::string(dir && dir[0] ? dir : "/tmp") + "/test-llama-archs-ple-XXXXXX.gguf";
        std::vector<char> buf(tmpl.begin(), tmpl.end());
        buf.push_back('\0');
        const int fd = mkstemps(buf.data(), 5);
        if (fd >= 0) {
            close(fd);
            path = buf.data();
        }
    }
    ~ple_tmp_file() {
        if (!path.empty()) {
            unlink(path.c_str());
        }
    }
    ple_tmp_file(const ple_tmp_file &) = delete;
    ple_tmp_file & operator=(const ple_tmp_file &) = delete;
};

// the model of the test with each PLE head range scale times as long (the same rows of the hashed gather, a larger table)
static gguf_context_ptr get_gguf_ctx_scaled_ple(const uint64_t scale) {
    gguf_context_ptr ctx = get_gguf_ctx(LLM_ARCH_QWEN4EXP, true);
    const std::string key_off = llama_arch_kv_name(LLM_ARCH_QWEN4EXP, LLM_KV_PLE_HEAD_OFFSETS);
    const std::string key_voc = llama_arch_kv_name(LLM_ARCH_QWEN4EXP, LLM_KV_PLE_HEAD_VOCAB_SIZES);
    const int64_t id_voc = gguf_find_key(ctx.get(), key_voc.c_str());
    GGML_ASSERT(id_voc >= 0 && gguf_get_arr_type(ctx.get(), id_voc) == GGUF_TYPE_UINT64);
    const size_t n = gguf_get_arr_n(ctx.get(), id_voc);
    const uint64_t * voc = (const uint64_t *) gguf_get_arr_data(ctx.get(), id_voc);
    std::vector<uint64_t> sizes(n);
    std::vector<uint64_t> offsets(n);
    uint64_t row = 0;
    for (size_t h = 0; h < n; h++) {
        sizes[h]   = voc[h]*scale;
        offsets[h] = row;
        row += sizes[h];
    }
    gguf_set_arr_data(ctx.get(), key_voc.c_str(), GGUF_TYPE_UINT64, sizes.data(), n);
    gguf_set_arr_data(ctx.get(), key_off.c_str(), GGUF_TYPE_UINT64, offsets.data(), n);
    return ctx;
}

static int test_ple_mlock(const char * self, const size_t seed, const float stdev) {
    // the models of the test as GGUF files, for the settings that load a file (llama_model_init_from_user always loads
    // with LLAMA_LOAD_MODE_NONE): the model of the test, and the same model with a PLE table above 8 MiB
    ple_tmp_file file;
    ple_tmp_file file_big;
    if (file.path.empty() || file_big.path.empty()) {
        LOG_ERR("%s: cannot create a temporary file: %s\n", __func__, strerror(errno));
        return 1;
    }
    size_t ple_bytes_big = 0;
    {
        llama_log_set([](ggml_log_level level, const char * text, void *) {
            if (level == GGML_LOG_LEVEL_ERROR) {
                fputs(text, stderr);
            }
        }, nullptr);
        {
            gguf_context_ptr gguf_ctx = get_gguf_ctx(LLM_ARCH_QWEN4EXP, true);
            llama_model_ptr model = get_model(gguf_ctx.get(), nullptr, seed, stdev, {});
            llama_model_save_to_file(model.get(), file.path.c_str());
        }
        const size_t ple_bytes = ple_bytes_of_file(file.path);
        if (ple_bytes == 0) {
            LOG_ERR("%s: the file of the test has no %s\n", __func__, ple_tensor_name);
            return 1;
        }
        const uint64_t scale = (ple_limit_8mib + 1024*1024)/ple_bytes + 1;
        gguf_context_ptr gguf_ctx = get_gguf_ctx_scaled_ple(scale);
        llama_model_ptr model = get_model(gguf_ctx.get(), nullptr, seed, stdev, {});
        llama_model_save_to_file(model.get(), file_big.path.c_str());
        ple_bytes_big = ple_bytes_of_file(file_big.path);
        if (ple_bytes_big <= (size_t) ple_limit_8mib) {
            LOG_ERR("%s: the large PLE table has %zu bytes, not above 8 MiB\n", __func__, ple_bytes_big);
            return 1;
        }
    }
    const bool no_limit = ple_mlock_without_limit();
    struct rlimit lim;
    const bool lim_ok = getrlimit(RLIMIT_MEMLOCK, &lim) == 0;

    // ple_limit_ple_only: the PLE table of the test model rounded out to pages, at most one page more than its whole pages
    const long page = sysconf(_SC_PAGESIZE);
    const long limit_ple_only = ((long) ple_bytes_of_file(file.path) + page - 1)/page*page + page;
    if ((long) ple_bytes_of_file(file.path, tok_tensor_name) <= 2*page) {
        LOG_ERR("%s: the token embedding table of the test model fits in 2 pages, it would fit next to the PLE table\n", __func__);
        return 1;
    }

    bool ok = true;
    std::map<std::string, std::string> logits_ref;
    for (const ple_setting & ps : ple_settings) {
        const long limit = ps.limit == ple_limit_ple_only ? limit_ple_only : ps.limit;
        if (limit >= 0 && no_limit) {
            LOG("qwen4.ple_mlock, %s: skipped (root or CAP_IPC_LOCK, RLIMIT_MEMLOCK does not apply)\n", ps.name);
            continue;
        }
        if (limit >= 0 && (!lim_ok || (lim.rlim_max != RLIM_INFINITY && (uint64_t) limit > (uint64_t) lim.rlim_max))) {
            LOG("qwen4.ple_mlock, %s: skipped (the hard RLIMIT_MEMLOCK is below %ld bytes)\n", ps.name, limit);
            continue;
        }
        // the trace lines give the locked ranges
        const std::string res = run_ple_mlock_child(self, seed, stdev, ps.name, ps.big ? file_big.path : file.path, ps.on, ps.off,
            (ps.locked || ps.tok) ? "qwen4.ple_mlock" : nullptr, limit);
        LOG("qwen4.ple_mlock, %s:\n%s", ps.name, res.c_str());

        auto num = [&](const char * key) {
            const std::string v = leaves_field(res, key);
            return v.empty() ? -1L : std::stol(v);
        };
        std::vector<std::string> bad;
        auto check = [&](const char * what, bool cond) {
            if (!cond) {
                bad.push_back(what);
            }
        };
        const long page_kb    = num("page")/1024;
        const long ple_bytes  = num("ple_bytes");
        const long tok_bytes  = num("tok_bytes");
        const long base       = num("vmlck_base");
        const long d_loaded   = num("vmlck_loaded")  - base;
        const long d_decoded  = num("vmlck_decoded") - base;
        const long d_freed    = num("vmlck_freed")   - base;
        check("the child ran", base >= 0 && ple_bytes > 0 && tok_bytes > 0 && page_kb > 0);
        check("the table of the setting", !ps.big || ple_bytes == (long) ple_bytes_big);
        check("lines of a lock", num("locked") == (ps.locked ? 1 : 0) && num("range") == (ps.locked ? 1 : 0) &&
            num("tok_locked") == (ps.tok ? 1 : 0) && num("tok_range") == (ps.tok ? 1 : 0));
        check("warnings", num("warned") == (ps.warned ? 1 : 0) && num("other") == 0);
        if (ps.warned) {
            // the tables that stay pageable with their sizes, the error and the limit: "0 bytes" (EPERM or ENOMEM), else ENOMEM
            std::string names;
            std::string sizes;
            char size[64];
            if (!ps.locked) {
                snprintf(size, sizeof(size), "%.2f", ple_bytes/1024.0/1024.0);
                names = "the PLE table";
                sizes = size;
            }
            if (!ps.tok) {
                snprintf(size, sizeof(size), "%.2f", tok_bytes/1024.0/1024.0);
                names += std::string(names.empty() ? "" : " and ") + "the token embedding table";
                sizes += std::string(sizes.empty() ? "" : " + ") + size;
            }
            const std::string warn = leaves_field(res, "warn");
            const bool err_ok = warn.find(strerror(ENOMEM)) != std::string::npos ||
                (limit == 0 && warn.find(strerror(EPERM)) != std::string::npos);
            check("the warning names the entry, the tables that stay pageable with their sizes, the error and the limit",
                warn.find("qwen4.ple_mlock: could not lock " + names + " in RAM (" + sizes + " MiB): ") != std::string::npos && err_ok &&
                warn.find("RLIMIT_MEMLOCK is " + ple_limit_str(limit) + " (") != std::string::npos);
        }
        if (ps.locked || ps.tok) {
            // each table rounded out to pages, at most one page more than its whole pages; the token embedding table can leave
            // the page at the seam to the PLE lock, so the ranges share no page and VmLck grows by both
            auto want_kb = [&](long bytes) { return (bytes + page_kb*1024 - 1)/(page_kb*1024)*page_kb; };
            const long ple_addr = num("ple_range_addr");
            const long ple_kb   = num("ple_range_size")/1024;
            const long tok_addr = num("tok_range_addr");
            const long tok_kb   = num("tok_range_size")/1024;
            check("the locked range of the PLE table", ps.locked ?
                (ple_addr > 0 && ple_kb >= want_kb(ple_bytes) && ple_kb <= want_kb(ple_bytes) + page_kb) : ple_kb == 0);
            check("the locked range of the token embedding table", ps.tok ?
                (tok_addr > 0 && tok_kb >= want_kb(tok_bytes) - page_kb && tok_kb <= want_kb(tok_bytes) + page_kb) : tok_kb == 0);
            check("the ranges share no page", !ps.locked || !ps.tok || ple_addr + ple_kb*1024 <= tok_addr || tok_addr + tok_kb*1024 <= ple_addr);
            check("VmLck grows by the locked ranges", d_loaded == ple_kb + tok_kb);
            check("the context locks nothing more", d_decoded == d_loaded);
            check("unlocked when the model is freed", d_freed == 0);
#if defined(__GLIBC__)
            // otherwise the check above would pass without the unlock too
            const std::string mapping = leaves_field(res, "freed_mapping");
            check("the freed table stays mapped (heap)", mapping != "-" && mapping != "?");
#endif
        } else if (ps.load_mode == LLAMA_LOAD_MODE_MLOCK) {
            // the load mode locked the whole CPU buffer, or warned that it could not (a limit below the buffer size)
            check("the lock of the load mode ran", d_loaded > 0 || num("mlock_warned") > 0);
            // the buffer comes from the heap and stays mapped after the free (see the child), so only an unlock gives this
            check("the load mode unlocks the buffer when the model is freed", d_loaded == 0 || d_freed == 0);
        } else {
            check("VmLck unchanged", d_loaded == 0 && d_decoded == 0 && d_freed == 0);
        }
        // the lock changes no value: the same logits for each model, from the metadata or from the file
        const std::string logits = leaves_field(res, "logits");
        std::string & ref = logits_ref[ps.big ? "big" : "test"];
        if (ref.empty()) {
            ref = logits;
        }
        check("the same logits", !logits.empty() && logits == ref);

        for (const std::string & b : bad) {
            LOG("qwen4.ple_mlock, %s: FAIL: %s\n", ps.name, b.c_str());
        }
        LOG("qwen4.ple_mlock, %s: %s\n", ps.name, bad.empty() ? "OK" : "FAIL");
        ok = ok && bad.empty();
    }
    return ok ? 0 : 1;
}
#else
static int test_ple_mlock_child(const size_t, const float, const int, const std::string &, const std::string &) {
    return 1;
}

static int test_ple_mlock(const char *, const size_t, const float) {
    LOG("--ple-mlock needs Linux, skipped\n");
    return 0;
}
#endif

#ifndef _WIN32
// the output of `self <mode> <fd> [args] -s seed -d stdev` as a child process on the CPU (with gpu: with the GPU backends of the
// build), with the variables of env set (the kperf variables of the caller are unset first); the child writes its results to the fd
static std::string run_check_child(const char * self, const char * mode, const size_t seed, const float stdev,
        const std::vector<std::pair<std::string, std::string>> & env, const std::vector<std::string> & args = {}, const bool gpu = false) {
    int fds[2];
    GGML_ASSERT(pipe(fds) == 0);
    fflush(stdout);
    fflush(stderr);
    const pid_t pid = fork();
    GGML_ASSERT(pid >= 0);
    if (pid == 0) {
        close(fds[0]);
        // the check runs on the CPU: a CUDA or HIP build does not register its backend in the child, the GPU runtime is not started
        if (!gpu) {
            setenv("GGML_DISABLE_CUDA", "1", 1);
        }
        for (const char * v : { "GGML_KPERF_OFF", "GGML_KPERF_ON", "GGML_KPERF_TRACE" }) {
            unsetenv(v);
        }
        for (const auto & e : env) {
            setenv(e.first.c_str(), e.second.c_str(), 1);
        }
        std::vector<std::string> argv_s = { self, mode, std::to_string(fds[1]) };
        argv_s.insert(argv_s.end(), args.begin(), args.end());
        argv_s.insert(argv_s.end(), { "-s", std::to_string(seed), "-d", std::to_string(stdev) });
        std::vector<char *> argv_c;
        for (std::string & a : argv_s) {
            argv_c.push_back(a.data());
        }
        argv_c.push_back(nullptr);
        execv(self, argv_c.data());
        _exit(127);
    }
    close(fds[1]);
    std::string res;
    char buf[4096];
    ssize_t n;
    while ((n = read(fds[0], buf, sizeof(buf))) > 0) {
        res.append(buf, (size_t) n);
    }
    close(fds[0]);
    int status = 0;
    waitpid(pid, &status, 0);
    if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) {
        return "child failed, status " + std::to_string(status) + "\n";
    }
    return res;
}

static uint64_t logits_hash(llama_context * lctx, const uint32_t n_vocab) {
    const float * logits = llama_get_logits_ith(lctx, -1);
    uint64_t hash = 1469598103934665603ULL;
    for (uint32_t j = 0; j < n_vocab; j++) {
        uint32_t bits;
        memcpy(&bits, &logits[j], sizeof(bits));
        hash = (hash ^ bits) * 1099511628211ULL;
    }
    return hash;
}

// the common log goes to a temporary file as well, its lines can be counted
struct log_capture {
    std::string path;

    log_capture() {
        const char * dir = getenv("TMPDIR");
        std::string tmpl = std::string(dir && dir[0] ? dir : "/tmp") + "/test-llama-archs-log-XXXXXX";
        std::vector<char> buf(tmpl.begin(), tmpl.end());
        buf.push_back('\0');
        const int fd = mkstemp(buf.data());
        if (fd >= 0) {
            close(fd);
            path = buf.data();
            common_log_set_file(common_log_main(), path.c_str());
        }
    }
    ~log_capture() {
        if (!path.empty()) {
            common_log_set_file(common_log_main(), nullptr);
            unlink(path.c_str());
        }
    }
    log_capture(const log_capture &) = delete;
    log_capture & operator=(const log_capture &) = delete;

    int count(const std::string & text) const {
        common_log_flush(common_log_main());
        std::ifstream f(path);
        const std::string s((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        int n = 0;
        for (size_t p = s.find(text); p != std::string::npos; p = s.find(text, p + text.size())) {
            n++;
        }
        return n;
    }
};

// host.ckpt_staged: one line per model, see test_ckpt_staged
static int test_ckpt_staged_child(const size_t seed, const float stdev, const int fd) {
    llama_log_set([](ggml_log_level level, const char * text, void *) {
        if (level == GGML_LOG_LEVEL_ERROR) {
            fputs(text, stderr);
        }
    }, nullptr);

    log_capture log;
    FILE * out = fdopen(fd, "w");
    if (log.path.empty() || out == nullptr) {
        return 1;
    }

    const llama_state_seq_flags flags = LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY;
    for (const auto & am : { std::make_pair(LLM_ARCH_QWEN35, false), std::make_pair(LLM_ARCH_QWEN4EXP, true) }) {
        gguf_context_ptr gguf_ctx = get_gguf_ctx(am.first, am.second);
        auto mc = get_model_and_ctx(gguf_ctx.get(), nullptr, seed, stdev, {});
        llama_context * lctx = mc.second.get();
        const uint32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(mc.first.get()));
        const std::vector<llama_token> tokens = get_tokens(41, n_vocab, seed);
        decode_range(lctx, tokens.data(), 40, 0, 0, false);

        // the partial state of 40 tokens: directly and through the staged path
        const size_t size = llama_state_seq_get_size_ext(lctx, 0, flags);
        std::vector<uint8_t> ref(size);
        std::vector<uint8_t> staged(size);
        const bool raw = size > 0 && llama_state_seq_get_data_ext(lctx, ref.data(), size, 0, flags) == size &&
            llama_state_seq_get_data_ext(lctx, staged.data(), size, 0, flags | LLAMA_STATE_SEQ_FLAGS_STAGED) == size && ref == staged;
        auto same = [&](const common_state_data & d) {
            return d.size() == size && memcmp(d.data(), ref.data(), size) == 0;
        };

        // checkpoints in pageable memory and in "pinned" memory (the CPU buffer type in place of the host buffer type of a GPU)
        common_state_pool pool(8);
        common_state_pool pool_pin(8, ggml_backend_cpu_buffer_type(), 4*size);
        common_prompt_checkpoint a;
        common_prompt_checkpoint b;
        int n = log.count("HOST_CKPT_STAGED_HIT get");
        a.update_tgt(lctx, 0, flags, &pool);
        const int get_a = log.count("HOST_CKPT_STAGED_HIT get") - n;
        n += get_a;
        b.update_tgt(lctx, 0, flags, &pool_pin);
        const int get_b = log.count("HOST_CKPT_STAGED_HIT get") - n;
        n += get_b;
        a.update_dft(lctx, 0, flags, &pool);
        const int get_d = log.count("HOST_CKPT_STAGED_HIT get") - n;
        n += get_d;
        // a copy with LLAMA_STATE_SEQ_FLAGS_ON_DEVICE keeps its flags: the tensor data stays in the memory of the context
        common_prompt_checkpoint dev;
        dev.update_tgt(lctx, 0, flags | LLAMA_STATE_SEQ_FLAGS_ON_DEVICE);
        const int get_dev = log.count("HOST_CKPT_STAGED_HIT get") - n;

        decode_range(lctx, &tokens[40], 1, 40, 0, true);
        const uint64_t h_ref = logits_hash(lctx, n_vocab);

        // each checkpoint restores the state of 40 tokens: the next token gives the same logits
        // (the target side of a and b, the draft side of a, and the copy on the device)
        int set[4];
        bool restored[4];
        bool logits[4];
        for (int i = 0; i < 4; i++) {
            const int n0 = log.count("HOST_CKPT_STAGED_HIT set");
            bool ok_load = false;
            switch (i) {
                case 0: ok_load = a.load_tgt(lctx, 0, flags); break;
                case 1: ok_load = b.load_tgt(lctx, 0, flags); break;
                case 2: ok_load = a.load_dft(lctx, 0, flags); break;
                case 3: ok_load = dev.load_tgt(lctx, 0, flags | LLAMA_STATE_SEQ_FLAGS_ON_DEVICE); break;
            }
            restored[i] = ok_load && llama_memory_seq_rm(llama_get_memory(lctx), 0, 40, -1);
            set[i] = log.count("HOST_CKPT_STAGED_HIT set") - n0;
            decode_range(lctx, &tokens[40], 1, 40, 0, true);
            logits[i] = logits_hash(lctx, n_vocab) == h_ref;
        }

        fprintf(out, "%s raw %d same %d %d %d pinned %d %d get %d %d %d %d set %d %d %d %d restore %d %d %d %d logits %d %d %d %d %016" PRIx64 "\n",
                llama_arch_name(am.first), (int) raw, (int) same(a.data_tgt), (int) same(b.data_tgt), (int) same(a.data_dft),
                (int) a.data_tgt.is_pinned(), (int) b.data_tgt.is_pinned(), get_a, get_b, get_d, get_dev, set[0], set[1], set[2], set[3],
                (int) restored[0], (int) restored[1], (int) restored[2], (int) restored[3],
                (int) logits[0], (int) logits[1], (int) logits[2], (int) logits[3], h_ref);
    }
    fclose(out);
    return 0;
}

// host.ckpt_staged: a context checkpoint in pageable memory is copied with LLAMA_STATE_SEQ_FLAGS_STAGED (one trace line per copy, target
// and draft side), one in pinned memory and one with LLAMA_STATE_SEQ_FLAGS_ON_DEVICE without it; the bytes and the restored state are the
// same as without the entry. On the CPU there is no staging buffer, so
// this checks the block path of the state copies and the choice of the flag; the copies through a staging buffer are in test-backend-staged
static int test_ckpt_staged(const char * self, const size_t seed, const float stdev) {
    const std::string on  = run_check_child(self, "--ckpt-staged-child", seed, stdev, { { "GGML_KPERF_TRACE", "host.ckpt_staged" } });
    const std::string off = run_check_child(self, "--ckpt-staged-child", seed, stdev,
            { { "GGML_KPERF_TRACE", "host.ckpt_staged" }, { "GGML_KPERF_OFF", "host.ckpt_staged" } });
    LOG("host.ckpt_staged on:\n%s", on.c_str());
    LOG("GGML_KPERF_OFF=host.ckpt_staged:\n%s", off.c_str());

    bool ok = true;
    for (const char * arch : { "qwen35", "qwen4exp" }) {
        const std::string l_on  = leaves_field(on,  arch);
        const std::string l_off = leaves_field(off, arch);
        const std::string common_part = "raw 1 same 1 1 1 pinned 0 1 ";
        const bool this_ok =
            l_on.rfind(common_part + "get 1 0 1 0 set 1 0 1 0 restore 1 1 1 1 logits 1 1 1 1 ", 0) == 0 &&
            l_off.rfind(common_part + "get 0 0 0 0 set 0 0 0 0 restore 1 1 1 1 logits 1 1 1 1 ", 0) == 0 &&
            l_on.substr(l_on.rfind(' ') + 1) == l_off.substr(l_off.rfind(' ') + 1);
        LOG("host.ckpt_staged, %s: %s\n", arch, this_ok ? "OK" : "FAIL");
        ok = ok && this_ok;
    }
    return ok ? 0 : 1;
}

// the word after "key " in s, "" if there is none
static std::string word_after(const std::string & s, const std::string & key) {
    const size_t a = s.find(key + " ");
    if (a == std::string::npos) {
        return "";
    }
    const size_t b = a + key.size() + 1;
    return s.substr(b, s.find_first_of(" \n", b) - b);
}

// host.prewarm: one line per context setting, see test_prewarm
static int test_prewarm_child(const size_t seed, const float stdev, const int fd) {
    llama_log_set([](ggml_log_level level, const char * text, void *) {
        if (level == GGML_LOG_LEVEL_ERROR) {
            fputs(text, stderr);
        }
    }, nullptr);

    // common_init_from_params loads a file
    const char * dir = getenv("TMPDIR");
    std::string tmpl = std::string(dir && dir[0] ? dir : "/tmp") + "/test-llama-archs-prewarm-XXXXXX.gguf";
    std::vector<char> buf(tmpl.begin(), tmpl.end());
    buf.push_back('\0');
    const int fd_model = mkstemps(buf.data(), 5);
    if (fd_model < 0) {
        return 1;
    }
    close(fd_model);
    const std::string path = buf.data();
    {
        gguf_context_ptr gguf_ctx = get_gguf_ctx(LLM_ARCH_QWEN35, false);
        llama_model_ptr model = get_model(gguf_ctx.get(), nullptr, seed, stdev, {});
        llama_model_save_to_file(model.get(), path.c_str());
    }

    FILE * out = fdopen(fd, "w");
    if (out == nullptr) {
        unlink(path.c_str());
        return 1;
    }
    // { n_ctx, n_parallel, n_ubatch }: one sequence of the training context with an ubatch of 64, and 4 sequences of 256 cells with an
    // ubatch of 512 (the context of a sequence is below the ubatch; n_ctx_seq is a multiple of 256)
    struct prewarm_cfg {
        int32_t n_ctx;
        int32_t n_parallel;
        int32_t n_ubatch;
    };
    for (const prewarm_cfg & cfg : { prewarm_cfg { 0, 1, 64 }, prewarm_cfg { 1024, 4, 512 } }) {
        common_params params;
        params.model.path              = path;
        params.n_ctx                   = cfg.n_ctx;
        params.n_parallel              = cfg.n_parallel;
        params.n_batch                 = cfg.n_ubatch;
        params.n_ubatch                = cfg.n_ubatch;
        params.fit_params              = false;
        params.cpuparams.n_threads     = 4;
        params.cpuparams_batch.n_threads = 4;
        params.sampling.seed           = 42;
        params.sampling.temp           = 0.8f;

        common_init_result_ptr init = common_init_from_params(params);
        llama_context * lctx = init->context();
        if (lctx == nullptr) {
            unlink(path.c_str());
            return 1;
        }
        llama_memory_t mem = llama_get_memory(lctx);
        bool empty = true;
        for (int s = 0; s < cfg.n_parallel; s++) {
            empty = empty && llama_memory_seq_pos_max(mem, s) == -1;
        }
        const llama_perf_context_data perf = llama_perf_context(lctx);
        const bool perf_reset = perf.t_p_eval_ms == 0.0 && perf.t_eval_ms == 0.0;

        // a prompt, then tokens of the sampler of the init result
        const uint32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(init->model()));
        const std::vector<llama_token> tokens = get_tokens(16, n_vocab, seed);
        decode_range(lctx, tokens.data(), (uint32_t) tokens.size(), 0, 0, false);
        const uint64_t h = logits_hash(lctx, n_vocab);
        common_sampler * smpl = init->sampler(0);
        std::string sampled;
        for (int i = 0; i < 8; i++) {
            const llama_token id = common_sampler_sample(smpl, lctx, -1);
            common_sampler_accept(smpl, id, true);
            sampled += " " + std::to_string(id);
            decode_range(lctx, &id, 1, (llama_pos) tokens.size() + i, 0, true);
        }
        fprintf(out, "ctx%d ubatch %u ctx_seq %u warmup %zu empty %d perf_reset %d size %zu logits %016" PRIx64 " sampled%s\n", cfg.n_ctx,
                llama_n_ubatch(lctx), llama_n_ctx_seq(lctx), init->warmup_n_tokens, (int) empty, (int) perf_reset,
                init->warmup_state_size_partial, h, sampled.c_str());
    }
    fclose(out);
    unlink(path.c_str());
    return 0;
}

// host.prewarm (device-validated, on here through GGML_KPERF_ON): the warm-up of common_init_from_params decodes one full ubatch, at most
// the context of one sequence; after it the memory is empty, the perf times are reset, and the warm-up state size, the logits of a
// prompt and the sampled tokens are the ones of the default warm-up of 1 or 2 tokens (without a gfx1103 device)
static int test_prewarm(const char * self, const size_t seed, const float stdev) {
    const std::string on  = run_check_child(self, "--prewarm-child", seed, stdev, { { "GGML_KPERF_ON", "host.prewarm" } });
    const std::string off = run_check_child(self, "--prewarm-child", seed, stdev, {});
    LOG("host.prewarm on (GGML_KPERF_ON):\n%s", on.c_str());
    LOG("host.prewarm off (no gfx1103 device):\n%s", off.c_str());

    bool ok = true;
    for (const auto & cfg : { std::make_pair("ctx0", "64"), std::make_pair("ctx1024", "256") }) {
        const std::string l_on  = leaves_field(on,  cfg.first);
        const std::string l_off = leaves_field(off, cfg.first);
        const std::string rest_on  = l_on.substr(std::min(l_on.size(), l_on.find(" empty ")));
        const std::string rest_off = l_off.substr(std::min(l_off.size(), l_off.find(" empty ")));
        const std::string n_off = word_after(l_off, "warmup");
        const bool this_ok =
            word_after(l_on, "warmup") == cfg.second && (n_off == "1" || n_off == "2") &&
            rest_on.rfind(" empty 1 perf_reset 1 size ", 0) == 0 && rest_on == rest_off;
        LOG("host.prewarm, %s: %s\n", cfg.first, this_ok ? "OK" : "FAIL");
        ok = ok && this_ok;
    }
    return ok ? 0 : 1;
}

// qwen4.mtp_eh_pairs: the MTP eh_proj of a draft batch runs as products of 8 / hc tokens only on a gfx1103 device, with hc <= 8, a
// weight type of hip-mmvq-cols, no LoRA adapter and no eval callback. Each case is a qwen4exp model with an MTP block, decoded in a
// child process per setting (the kperf table reads the environment once): one draft batch of 37 tokens with random h rows (at hc 4:
// 18 pairs and a token alone). The child writes the hash of the draft logits and the number of HIT lines of the trace.
struct eh_pairs_case {
    const char * name;
    uint32_t     hc;
    ggml_type    type; // of eh_proj
    bool         cb;   // an eval callback on the draft context
    bool         lora; // a LoRA adapter of eh_proj on the draft context
};

static const eh_pairs_case eh_pairs_cases[] = {
    { "pairs", 4,  GGML_TYPE_Q8_0, false, false }, // the reference case: pairs where the device allows them
    { "hc16",  16, GGML_TYPE_Q8_0, false, false },
    { "f16",   4,  GGML_TYPE_F16,  false, false },
    { "cb",    4,  GGML_TYPE_Q8_0, true,  false },
    { "lora",  4,  GGML_TYPE_Q8_0, false, true  },
};

struct eh_pairs_state {
    int         n_hit = 0; // QWEN4_MTP_EH_PAIRS_HIT lines
    std::string weight;    // the name of eh_proj
    std::string products;  // with the eval callback: the weight type and [columns x products] of src1 of each eh_proj product
};

static void eh_pairs_log_cb(ggml_log_level level, const char * text, void * user_data) {
    if (strstr(text, "QWEN4_MTP_EH_PAIRS_HIT ") != nullptr) {
        ((eh_pairs_state *) user_data)->n_hit++;
    }
    if (level == GGML_LOG_LEVEL_ERROR) {
        fputs(text, stderr);
    }
}

static bool eh_pairs_eval_cb(struct ggml_tensor * t, bool ask, void * user_data) {
    auto * st = (eh_pairs_state *) user_data;
    if (ask && t->op == GGML_OP_MUL_MAT && st->weight == t->src[0]->name) {
        st->products += (st->products.empty() ? std::string(ggml_type_name(t->src[0]->type)) + " " : std::string(",")) +
            std::to_string(t->src[1]->ne[1]) + "x" + std::to_string(t->src[1]->ne[2]);
    }
    return false;
}

// a LoRA adapter of rank 4 (F32 A and B) for the weight of that name, [n_in, n_out]
static bool write_eh_pairs_lora(const std::string & path, const std::string & name, const int64_t n_in, const int64_t n_out) {
    const int64_t r = 4;
    ggml_init_params ip = { 2*ggml_tensor_overhead() + (size_t) (n_in + n_out)*r*sizeof(float) + 1024, nullptr, false };
    ggml_context_ptr ctx(ggml_init(ip));
    ggml_tensor * a = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, n_in, r);
    ggml_tensor * b = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, r, n_out);
    ggml_format_name(a, "%s.lora_a", name.c_str());
    ggml_format_name(b, "%s.lora_b", name.c_str());
    for (ggml_tensor * t : { a, b }) {
        std::vector<float> v(ggml_nelements(t));
        fill_normal(v, t->name, {});
        memcpy(t->data, v.data(), ggml_nbytes(t));
    }
    gguf_context_ptr g(gguf_init_empty());
    gguf_set_val_str(g.get(), "general.type", "adapter");
    gguf_set_val_str(g.get(), "general.architecture", llama_arch_name(LLM_ARCH_QWEN4EXP));
    gguf_set_val_str(g.get(), "adapter.type", "lora");
    gguf_set_val_f32(g.get(), "adapter.lora.alpha", (float) r);
    gguf_add_tensor(g.get(), a);
    gguf_add_tensor(g.get(), b);
    return gguf_write_to_file(g.get(), path.c_str(), false);
}

static int test_eh_pairs_child(const size_t seed, const float stdev, const int fd, const std::string & name, const bool gpu) {
    const eh_pairs_case * c = nullptr;
    for (const eh_pairs_case & ec : eh_pairs_cases) {
        if (name == ec.name) {
            c = &ec;
        }
    }
    FILE * out = fdopen(fd, "w");
    if (c == nullptr || out == nullptr) {
        return 1;
    }
    // static: the log callback may still run at the exit of a child that failed
    static eh_pairs_state st;
    llama_log_set(eh_pairs_log_cb, &st);

    std::vector<ggml_backend_dev_t> devs;
    if (gpu) {
        for (size_t i = 0; i < ggml_backend_dev_count() && devs.empty(); i++) {
            // a ROCm device of any type: the gfx1103 of an APU is an IGPU
            ggml_backend_dev_t dev = ggml_backend_dev_get(i);
            if (strcmp(ggml_backend_reg_name(ggml_backend_dev_backend_reg(dev)), "ROCm") == 0) {
                devs.push_back(dev);
            }
        }
        if (devs.empty()) {
            fprintf(stderr, "no ROCm device\n");
            return 1;
        }
    }

    gguf_context_ptr gguf_ctx = get_gguf_ctx(LLM_ARCH_QWEN4EXP, true, 0, 1);
    gguf_set_val_u32(gguf_ctx.get(), llama_arch_kv_name(LLM_ARCH_QWEN4EXP, LLM_KV_HYPER_CONNECTION_COUNT).c_str(), c->hc);
    const int64_t kid = gguf_find_key(gguf_ctx.get(), llama_arch_kv_name(LLM_ARCH_QWEN4EXP, LLM_KV_BLOCK_COUNT).c_str());
    st.weight = "blk." + std::to_string(gguf_get_val_u32(gguf_ctx.get(), kid) - 1) + ".nextn.eh_proj.weight";
    {
        ggml_tensor t;
        memset(&t, 0, sizeof(ggml_tensor));
        t.type = c->type;
        ggml_set_name(&t, st.weight.c_str());
        gguf_add_tensor(gguf_ctx.get(), &t);
    }
    llama_model_ptr model = get_model(gguf_ctx.get(), nullptr, seed, stdev, devs, LLAMA_SPLIT_MODE_LAYER, nullptr, true);
    const int64_t n_embd = llama_model_n_embd(model.get());

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx           = 256;
    cp.n_threads       = 4;
    cp.n_threads_batch = 4;
    cp.n_ubatch        = 64;
    llama_context_ptr ctx_tgt(llama_init_from_model(model.get(), cp));
    cp.ctx_type  = LLAMA_CONTEXT_TYPE_MTP;
    cp.ctx_other = ctx_tgt.get();
    if (c->cb) {
        cp.cb_eval           = eh_pairs_eval_cb;
        cp.cb_eval_user_data = &st;
    }
    llama_context_ptr ctx_dft(ctx_tgt ? llama_init_from_model(model.get(), cp) : nullptr);
    if (!ctx_dft) {
        return 1;
    }
    if (c->lora) {
        const char * dir = getenv("TMPDIR");
        std::string tmpl = std::string(dir && dir[0] ? dir : "/tmp") + "/test-llama-archs-lora-XXXXXX.gguf";
        std::vector<char> buf(tmpl.begin(), tmpl.end());
        buf.push_back('\0');
        const int fd_lora = mkstemps(buf.data(), 5);
        if (fd_lora < 0) {
            fprintf(stderr, "%s: cannot create %s\n", c->name, tmpl.c_str());
            return 1;
        }
        close(fd_lora);
        const std::string path = buf.data();
        const bool written = write_eh_pairs_lora(path, st.weight, 2*n_embd, n_embd);
        llama_adapter_lora * lora = written ? llama_adapter_lora_init(model.get(), path.c_str()) : nullptr;
        unlink(path.c_str());
        float scale = 1.0f;
        if (lora == nullptr || llama_set_adapters_lora(ctx_dft.get(), &lora, 1, &scale) != 0) {
            fprintf(stderr, "%s: the LoRA adapter of %s was not set\n", c->name, st.weight.c_str());
            return 1;
        }
    }

    const uint32_t n_vocab  = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));
    const uint32_t n_tokens = 37;
    const std::vector<llama_token> tokens = get_tokens(n_tokens, n_vocab, seed);
    std::vector<float> h(n_tokens*llama_model_n_embd_out(model.get()));
    fill_normal(h, "eh_pairs.h", {});
    common_batch batch(ctx_dft.get());
    for (uint32_t i = 0; i < n_tokens; i++) {
        const int32_t idx = batch.add(tokens[i], (llama_pos) i, 0, true);
        batch.set_embd_state(idx, { h.data() + i*llama_model_n_embd_out(model.get()), 1, (size_t) llama_model_n_embd_out(model.get()) });
    }
    // only the graph of the batch counts, not the ones of the reserve at the context creation
    st.n_hit = 0;
    if (llama_process(ctx_dft.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
        return 1;
    }
    uint64_t hash = 1469598103934665603ULL;
    for (uint32_t i = 0; i < n_tokens; i++) {
        const float * logits = llama_get_logits_ith(ctx_dft.get(), (int32_t) i);
        for (uint32_t j = 0; j < n_vocab; j++) {
            uint32_t bits;
            memcpy(&bits, &logits[j], sizeof(bits));
            hash = (hash ^ bits) * 1099511628211ULL;
        }
    }
    llama_log_set(nullptr, nullptr);

    fprintf(out, "entry %d\n", (int) ggml_kperf_on_for(GGML_KPERF_QWEN4_MTP_EH_PAIRS, "qwen4exp"));
    fprintf(out, "device %s\n", gpu ? ggml_backend_dev_name(devs[0]) : "CPU");
    fprintf(out, "device_ok %d\n", (int) ggml_kperf_device_ok());
    fprintf(out, "hits %d\n", st.n_hit);
    fprintf(out, "products %s\n", c->cb ? st.products.c_str() : "-");
    fprintf(out, "logits %016" PRIx64 "\n", hash);
    fclose(out);
    return 0;
}

// gpu: the models on the ROCm device (the hip-gfx1103 ctest); the reference case must take the pairs there, and every case must give the
// logits of GGML_KPERF_OFF=qwen4.mtp_eh_pairs. Without gpu every case runs on the CPU, where the products of 2 tokens never run.
static int test_eh_pairs(const char * self, const size_t seed, const float stdev, const bool gpu) {
    const std::pair<std::string, std::string> trace = { "GGML_KPERF_TRACE", "qwen4.mtp_eh_pairs" };
    bool ok = true;
    for (const eh_pairs_case & c : eh_pairs_cases) {
        const std::vector<std::string> args = { c.name, gpu ? "1" : "0" };
        const std::string on  = run_check_child(self, "--eh-pairs-child", seed, stdev, { trace }, args, gpu);
        const std::string off = run_check_child(self, "--eh-pairs-child", seed, stdev, { trace, { "GGML_KPERF_OFF", "qwen4.mtp_eh_pairs" } }, args, gpu);
        LOG("qwen4.mtp_eh_pairs, case %s (hc %u, eh_proj %s%s%s), on:\n%s", c.name, c.hc, ggml_type_name(c.type), c.cb ? ", eval callback" : "",
            c.lora ? ", LoRA adapter" : "", on.c_str());
        LOG("GGML_KPERF_OFF=qwen4.mtp_eh_pairs:\n%s", off.c_str());

        const bool pairs = gpu && strcmp(c.name, "pairs") == 0;
        const std::string hits_on = leaves_field(on, "hits");
        // with the eval callback the graph has the product of hc columns per token (the 37 tokens of the batch)
        const std::string products = std::string(ggml_type_name(c.type)) + " " + std::to_string(c.hc) + "x37";
        const bool this_ok =
            leaves_field(on, "entry") == "1" && leaves_field(off, "entry") == "0" &&
            (!gpu || (leaves_field(on, "device_ok") == "1" && leaves_field(off, "device_ok") == "1")) &&
            (pairs ? !hits_on.empty() && hits_on != "0" : hits_on == "0") && leaves_field(off, "hits") == "0" &&
            (!c.cb || (leaves_field(on, "products") == products && leaves_field(off, "products") == products)) &&
            !leaves_field(on, "logits").empty() && leaves_field(on, "logits") == leaves_field(off, "logits");
        LOG("qwen4.mtp_eh_pairs, case %s: %s\n", c.name, this_ok ? "OK" : "FAIL");
        ok = ok && this_ok;
    }
    return ok ? 0 : 1;
}
#else
static int test_ckpt_staged_child(const size_t, const float, const int) {
    return 1;
}

static int test_ckpt_staged(const char *, const size_t, const float) {
    LOG("--ckpt-staged needs fork, skipped\n");
    return 0;
}

static int test_prewarm_child(const size_t, const float, const int) {
    return 1;
}

static int test_prewarm(const char *, const size_t, const float) {
    LOG("--prewarm needs fork, skipped\n");
    return 0;
}

static int test_eh_pairs_child(const size_t, const float, const int, const std::string &, const bool) {
    return 1;
}

static int test_eh_pairs(const char *, const size_t, const float, const bool) {
    LOG("--eh-pairs needs fork, skipped\n");
    return 0;
}
#endif

// a K-shift is correct if decoding at [d, d+n) and shifting by -d gives the same probe logits as decoding at [0, n)
static int test_kv_shift(const std::string & arch_filter, const size_t seed, const float stdev, const int verbosity) {
    struct user_data_t {
        struct {
            ggml_log_callback callback;
            void * user_data;
        } log_old;

        int verbosity;

        user_data_t(int verbosity) : verbosity(verbosity) {
            llama_log_get(&log_old.callback, &log_old.user_data);
        }
    };
    user_data_t ud(verbosity);

    llama_log_set([](ggml_log_level level, const char * text, void * user_data) {
        const user_data_t * ud = (const user_data_t *) user_data;
        int verbosity = common_log_get_verbosity(level);
        if (verbosity <= ud->verbosity) {
            ud->log_old.callback(level, text, ud->log_old.user_data);
        }
    }, &ud);

    // n_prefix + n_probe stays below the fixture SWA window (n_ctx/8 = 32)
    const uint32_t  n_prefix = 20;
    const uint32_t  n_probe  = 8;
    const llama_pos d        = 64;
    const llama_pos gap      = 4;

    const std::vector<llama_token> tokens = get_tokens(n_prefix + n_probe, 128, seed);
    const std::vector<llama_token> prefix(tokens.begin(), tokens.begin() + n_prefix);
    const std::vector<llama_token> probe (tokens.begin() + n_prefix, tokens.end());

    const std::vector<std::vector<kv_shift_move>> steps_shift  = { { { d, d + (llama_pos) n_prefix, -d } } };
    const std::vector<std::vector<kv_shift_move>> steps_shift2 = { { { d, d + (llama_pos) n_prefix, -d/2 } }, { { d/2, d/2 + (llama_pos) n_prefix, -d/2 } } };
    // control: the second half of the prefix ends up gap positions too far, which tells if the probe is sensitive to K positions at all
    const std::vector<std::vector<kv_shift_move>> steps_ctrl   = { {
        { d,                           d + (llama_pos) n_prefix/2, -d       },
        { d + (llama_pos) n_prefix/2,  d + (llama_pos) n_prefix,   -d + gap },
    } };

    size_t max_arch_name_length = 0;
    for (const llm_arch & arch : llama_arch_all()) {
        max_arch_name_length = std::max(max_arch_name_length, strlen(llama_arch_name(arch)));
    }
    const std::string template_row = "|%" + std::to_string(max_arch_name_length) + "s|%6s|%10s|%10s|%10s|%10s|%s\n";

    size_t n_tests  = 0;
    size_t n_failed = 0;
    common_log_flush(common_log_main());
    LOG(template_row.c_str(), "Model arch.", "Config", "Shift kq", "Shift2 kq", "Logits", "Control kq", "Status");

    for (const llm_arch & arch : llama_arch_all()) {
        if (arch == LLM_ARCH_UNKNOWN || !arch_matches(arch_filter, arch) || !arch_supported(arch)) {
            continue;
        }
        if (arch == LLM_ARCH_EAGLE3 || arch == LLM_ARCH_DFLASH || arch == LLM_ARCH_GEMMA4_ASSISTANT) {
            continue;
        }
        const bool encode = arch == LLM_ARCH_T5 || arch == LLM_ARCH_DREAM || arch == LLM_ARCH_LLADA || arch == LLM_ARCH_LLADA_MOE || arch == LLM_ARCH_RND1;
        if (encode) {
            continue;
        }
        for (bool moe : {false, true}) {
            if (moe && !moe_implemented(arch)) {
                continue;
            }
            if (!moe && moe_mandatory(arch)) {
                continue;
            }
            const char * config_name = moe ? "MoE" : "Dense";

            // the attention scale depends on the absolute position, so the hidden states of the prefix do too
            const double thold = arch == LLM_ARCH_MISTRAL_LARGE4 ? 1e-4 : 1e-6;

            // at least 4 layers, so that "every 4th layer" patterns (NoPE, full attention) are covered
            // exaone4 is SWA only with 64 layers, smallthinker always ropes with 4
            const uint32_t n_layer_min = arch == LLM_ARCH_EXAONE4 ? 64 : arch == LLM_ARCH_SMALLTHINKER ? 8 : 4;
            gguf_context_ptr gguf_ctx = get_gguf_ctx(arch, moe, n_layer_min);
            // different bases, so that a shift using the wrong one is caught
            gguf_set_val_f32(gguf_ctx.get(), llama_arch_kv_name(arch, LLM_KV_ROPE_FREQ_BASE).c_str(),     20000.0f);
            gguf_set_val_f32(gguf_ctx.get(), llama_arch_kv_name(arch, LLM_KV_ROPE_FREQ_BASE_SWA).c_str(), 10000.0f);
            if (arch == LLM_ARCH_BAILINGMOE3) {
                GGML_ASSERT(gguf_remove_key(gguf_ctx.get(), "bailingmoe3.kda.safe_gate") >= 0);
            }

            llama_model_ptr model;
            try {
                model = get_model(gguf_ctx.get(), nullptr, seed, stdev, {});
            } catch (const std::exception & err) {
                LOG(template_row.c_str(), llama_arch_name(arch), config_name, "", "", "", "", "\033[1;31mERROR\033[0m (model load)");
                n_tests++;
                n_failed++;
                continue;
            }
            // absolute position embeddings are not translation invariant, the comparison does not hold
            if (llama_model_rope_type(model.get()) == LLAMA_ROPE_TYPE_NONE) {
                LOG(template_row.c_str(), llama_arch_name(arch), config_name, "", "", "", "", "\033[1;33mSKIP\033[0m (no rope)");
                continue;
            }

            LOG("|%*s|%6s|", (int) max_arch_name_length, llama_arch_name(arch), config_name);
            fflush(stdout);

            llama_context_params ctx_params = llama_context_default_params();
            ctx_params.n_ctx           = 0;
            ctx_params.n_threads       = 4;
            ctx_params.n_threads_batch = 4;
            ctx_params.n_seq_max       = 2;
            ctx_params.kv_unified      = true;
            ctx_params.type_k          = GGML_TYPE_F32;
            ctx_params.type_v          = GGML_TYPE_F32;
            ctx_params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
            // differs from the SWA default, so that a shift using the wrong scale is caught
            ctx_params.rope_scaling_type = LLAMA_ROPE_SCALING_TYPE_LINEAR;
            ctx_params.rope_freq_scale   = 0.5f;
            kq_capture cap;
            ctx_params.cb_eval           = kq_capture_cb;
            ctx_params.cb_eval_user_data = &cap;

            ud.verbosity = LOG_LEVEL_OUTPUT;
            llama_context_ptr lctx(llama_init_from_model(model.get(), ctx_params));
            ud.verbosity = verbosity;
            if (!lctx) {
                LOG("%10s|%10s|%10s|%10s|\033[1;33mSKIP\033[0m (context)\n", "", "", "", "");
                continue;
            }
            llama_memory_t mem = llama_get_memory(lctx.get());
            if (mem == nullptr || !llama_memory_can_shift(mem)) {
                LOG("%10s|%10s|%10s|%10s|\033[1;33mSKIP\033[0m (no shift)\n", "", "", "", "");
                continue;
            }

            std::string status;
            char shift_str[16]  = "";
            char shift2_str[16] = "";
            char logits_str[16] = "";
            char ctrl_str[16]   = "";
            n_tests++;
            try {
                const std::vector<float> logits_ref = get_logits_kv_shift(model.get(), lctx.get(), cap, prefix, probe, 0, {}, n_prefix);
                const auto kq_ref = cap.data;
                if (verbosity >= LOG_LEVEL_INFO) {
                    for (const auto & e : kq_ref) {
                        LOG("[%s: %zu] ", e.first.c_str(), e.second.size());
                    }
                }
                const std::vector<float> logits_shift = get_logits_kv_shift(model.get(), lctx.get(), cap, prefix, probe, d, steps_shift, n_prefix);
                const kq_diff diff_shift = compare_kq(kq_ref, cap.data, thold);
                get_logits_kv_shift(model.get(), lctx.get(), cap, prefix, probe, d, steps_shift2, n_prefix);
                const kq_diff diff_shift2 = compare_kq(kq_ref, cap.data, thold);
                const std::vector<float> logits_ctrl = get_logits_kv_shift(model.get(), lctx.get(), cap, prefix, probe, d, steps_ctrl, n_prefix + gap);
                const kq_diff diff_ctrl = compare_kq(kq_ref, cap.data, thold);

                const double nmse_logits = nmse(logits_ref, logits_shift);
                snprintf(shift_str,  sizeof(shift_str),  "%.2e", diff_shift.worst);
                snprintf(shift2_str, sizeof(shift2_str), "%.2e", diff_shift2.worst);
                snprintf(logits_str, sizeof(logits_str), "%.2e", nmse_logits);
                snprintf(ctrl_str,   sizeof(ctrl_str),   "%.2e", diff_ctrl.worst);

                if (kq_ref.empty()) {
                    status = "\033[1;33mSKIP\033[0m (no kq captured)";
                } else if (!diff_shift.first_bad.empty() || !diff_shift2.first_bad.empty()) {
                    n_failed++;
                    status = "\033[1;31mFAIL\033[0m" + (diff_shift.bad.empty() ? " x2:" + diff_shift2.bad : diff_shift.bad);
                } else if (!(diff_ctrl.worst > 10*thold)) {
                    status = "\033[1;33mOK\033[0m (low sensitivity)";
                } else {
                    status = "\033[1;32mOK\033[0m";
                }
            } catch (const std::exception & err) {
                n_failed++;
                status = std::string("\033[1;31mERROR\033[0m (") + err.what() + ")";
            }
            LOG("%10s|%10s|%10s|%10s|%s\n", shift_str, shift2_str, logits_str, ctrl_str, status.c_str());
        }
    }

    if (n_tests == 0) {
        LOG("Summary: no tests executed\n");
    } else if (n_failed == 0) {
        LOG("Summary: all %zu test(s) passed\n", n_tests);
    } else {
        LOG("Summary: %zu test(s) executed, %zu failed\n", n_tests, n_failed);
    }

    llama_log_set(ud.log_old.callback, ud.log_old.user_data);
    return n_failed == 0 ? 0 : 1;
}

int main(int argc, char ** argv) {
    // init the logger at max verbosity. filter with a custom callback respecting the user-configure verbosity
    common_log_set_verbosity_thold(LOG_LEVEL_DEBUG);
    common_init();
    llama_backend_init();

    std::random_device rd;

    std::string arch_filter;
    size_t seed = rd();
    float stdev = 0.1f;
    std::string out;
    const char * target_backend = nullptr;
    bool kv_shift = false;
    bool mtp = false;
    bool leaves = false;
    bool target_io = false;
    bool kqv_wmma_warn = false;
    int  leaves_child_fd = -1;
    bool leaves_child_fa = false;
    bool ple_mlock = false;
    bool mtp_reserve = false;
    bool qsa_window = false;
    bool ple_order = false;
    bool ckpt_staged = false;
    int  ckpt_staged_child_fd = -1;
    bool prewarm = false;
    int  prewarm_child_fd = -1;
    int  eh_pairs = 0; // 1: CPU, 2: ROCm device
    int  eh_pairs_child_fd = -1;
    std::string eh_pairs_child_case;
    bool eh_pairs_child_gpu = false;
    int  ple_mlock_child_fd = -1;
    std::string ple_mlock_child_name;
    std::string ple_mlock_child_path;

    int verbosity = LOG_LEVEL_ERROR;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "-h") == 0 || strcmp(argv[i], "--help") == 0) {
            usage(argv);
            return 0;
        } else if (strcmp(argv[i], "-a") == 0 || strcmp(argv[i], "--arch") == 0) {
            if (i + 1 < argc) {
                const std::string arch_name = argv[++i];
                if (llama_arch_from_string(arch_name) != LLM_ARCH_UNKNOWN) {
                    // exact architecture name
                    arch_filter = "^" + arch_name + "$";
                } else {
                    try {
                        std::regex re(arch_name);
                        arch_filter = arch_name;
                    } catch (const std::regex_error & err) {
                        LOG_ERR("%s: invalid architecture regex: %s (%s)\n", __func__, arch_name.c_str(), err.what());
                        return 1;
                    }
                }
            } else {
                usage(argv);
                return 1;
            }
        } else if (strcmp(argv[i], "-s") == 0 || strcmp(argv[i], "--seed") == 0) {
            if (i + 1 < argc) {
                seed = std::stoull(argv[++i]);
            } else {
                usage(argv);
                return 1;
            }
        } else if (strcmp(argv[i], "-d") == 0 || strcmp(argv[i], "--stdev") == 0) {
            if (i + 1 < argc) {
                stdev = std::stof(argv[++i]);
            } else {
                usage(argv);
                return 1;
            }
        } else if (strcmp(argv[i], "-v") == 0) {
            if (i + 1 < argc) {
                verbosity = std::stoull(argv[++i]);
            } else {
                usage(argv);
                return 1;
            }
        } else if (strcmp(argv[i], "-o") == 0 || strcmp(argv[i], "--out") == 0) {
            if (i + 1 < argc) {
                out = argv[++i];
            } else {
                usage(argv);
                return 1;
            }
        } else if (strcmp(argv[i], "-b") == 0 || strcmp(argv[i], "--backend") == 0) {
            if (i + 1 < argc) {
                const char * backend_name = argv[++i];
                ggml_backend_dev_t dev = ggml_backend_dev_by_name(backend_name);
                if (dev == nullptr) {
                    LOG_ERR("%s: unknown backend device: %s\n", __func__, backend_name);
                    return 1;
                }
                target_backend = ggml_backend_dev_name(dev);
            } else {
                usage(argv);
                return 1;
            }
        } else if (strcmp(argv[i], "--kv-shift") == 0) {
            kv_shift = true;
        } else if (strcmp(argv[i], "--mtp") == 0) {
            mtp = true;
        } else if (strcmp(argv[i], "--leaves") == 0) {
            leaves = true;
        } else if (strcmp(argv[i], "--target-io") == 0) {
            target_io = true;
        } else if (strcmp(argv[i], "--kqv-wmma-warn") == 0) {
            kqv_wmma_warn = true;
        } else if (strcmp(argv[i], "--leaves-child") == 0) {
            if (i + 2 < argc) {
                leaves_child_fd = std::stoi(argv[++i]);
                leaves_child_fa = strcmp(argv[++i], "1") == 0;
            } else {
                usage(argv);
                return 1;
            }
        } else if (strcmp(argv[i], "--ple-mlock") == 0) {
            ple_mlock = true;
        } else if (strcmp(argv[i], "--mtp-reserve") == 0) {
            mtp_reserve = true;
        } else if (strcmp(argv[i], "--qsa-window") == 0) {
            qsa_window = true;
        } else if (strcmp(argv[i], "--ple-order") == 0) {
            ple_order = true;
        } else if (strcmp(argv[i], "--ckpt-staged") == 0) {
            ckpt_staged = true;
        } else if (strcmp(argv[i], "--ckpt-staged-child") == 0) {
            if (i + 1 < argc) {
                ckpt_staged_child_fd = std::stoi(argv[++i]);
            } else {
                usage(argv);
                return 1;
            }
        } else if (strcmp(argv[i], "--prewarm") == 0) {
            prewarm = true;
        } else if (strcmp(argv[i], "--prewarm-child") == 0) {
            if (i + 1 < argc) {
                prewarm_child_fd = std::stoi(argv[++i]);
            } else {
                usage(argv);
                return 1;
            }
        } else if (strcmp(argv[i], "--eh-pairs") == 0) {
            eh_pairs = 1;
        } else if (strcmp(argv[i], "--eh-pairs-gpu") == 0) {
            eh_pairs = 2;
        } else if (strcmp(argv[i], "--eh-pairs-child") == 0) {
            if (i + 3 < argc) {
                eh_pairs_child_fd   = std::stoi(argv[++i]);
                eh_pairs_child_case = argv[++i];
                eh_pairs_child_gpu  = strcmp(argv[++i], "1") == 0;
            } else {
                usage(argv);
                return 1;
            }
        } else if (strcmp(argv[i], "--ple-mlock-child") == 0) {
            if (i + 3 < argc) {
                ple_mlock_child_fd   = std::stoi(argv[++i]);
                ple_mlock_child_name = argv[++i];
                ple_mlock_child_path = argv[++i];
            } else {
                usage(argv);
                return 1;
            }
        } else {
            LOG_ERR("%s: unknown argument: %s\n", __func__, argv[i]);
            usage(argv);
            return 1;
        }
    }
    if (stdev <= 0.0f) {
        LOG_ERR("%s: stdev must be > 0\n", __func__);
        return 1;
    }
    LOG_INF("%s: using seed %zu, stdev %f\n", __func__, seed, stdev);

    init_normal_pool(seed, stdev);

    try {
        if (!out.empty()) {
            return save_models(arch_filter, seed, stdev, verbosity, out, mtp);
        }
        if (kv_shift) {
            return test_kv_shift(arch_filter, seed, stdev, verbosity);
        }
        if (leaves_child_fd >= 0) {
            return test_leaves_child(seed, stdev, leaves_child_fa, leaves_child_fd);
        }
        if (leaves) {
            return test_leaves(argv[0], seed, stdev);
        }
        if (target_io) {
            return test_target_io(seed, stdev);
        }
        if (kqv_wmma_warn) {
            return test_kqv_wmma_warn(seed, stdev);
        }
        if (ple_mlock_child_fd >= 0) {
            return test_ple_mlock_child(seed, stdev, ple_mlock_child_fd, ple_mlock_child_name, ple_mlock_child_path);
        }
        if (ple_mlock) {
            return test_ple_mlock(argv[0], seed, stdev);
        }
        if (mtp_reserve) {
            return test_mtp_reserve(seed, stdev);
        }
        if (qsa_window) {
            return test_qsa_window(seed, stdev);
        }
        if (ple_order) {
            return test_ple_order(seed, stdev);
        }
        if (ckpt_staged_child_fd >= 0) {
            return test_ckpt_staged_child(seed, stdev, ckpt_staged_child_fd);
        }
        if (ckpt_staged) {
            return test_ckpt_staged(argv[0], seed, stdev);
        }
        if (prewarm_child_fd >= 0) {
            return test_prewarm_child(seed, stdev, prewarm_child_fd);
        }
        if (prewarm) {
            return test_prewarm(argv[0], seed, stdev);
        }
        if (eh_pairs_child_fd >= 0) {
            return test_eh_pairs_child(seed, stdev, eh_pairs_child_fd, eh_pairs_child_case, eh_pairs_child_gpu);
        }
        if (eh_pairs > 0) {
            return test_eh_pairs(argv[0], seed, stdev, eh_pairs == 2);
        }
        return test_backends(arch_filter, seed, stdev, verbosity, target_backend);
    } catch (const std::exception & err) {
        fprintf(stderr, "encountered runtime error: %s\n", err.what());
        return -1;
    }
}
