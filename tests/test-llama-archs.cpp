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
#include "../src/llama-io.h"
#include "../src/llama-memory-hybrid-idx.h"
#include "../src/llama-memory-hybrid-iswa.h"
#include "../src/llama-batch.h"
#include "../src/llama-context.h"
#include "../src/llama-model.h"
#include "ggml-kperf.h"
#include "ggml-q35moe-ffn.h"
#include "ggml-qwen4-qsa.h"

#include <algorithm>
#include <array>
#include <cerrno>
#include <cinttypes>
#include <csignal>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iterator>
#include <map>
#include <memory>
#include <new>
#include <random>
#include <regex>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#ifndef _WIN32
#include <fcntl.h>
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
    LOG("  --mtp-reserve-model <f>  The same on the model file f on the default devices, in the shape of the server (a device check)\n");
    LOG("  --mtp-reserve-arm <a>    With --mtp-reserve-model: the arm, on or off, that qwen35moe.gdn_replay and the replay of the run must\n");
    LOG("                           match (needed: a run without it, or that does not match it, is INVALID)\n");
    LOG("  --mtp-reserve-fault span A negative check of --mtp-reserve(-model): observe a ubatch of another span (the run must not pass)\n");
    LOG("  --qsa-window             Check that a qwen4exp request gives the same logits alone and next to another sequence (CPU only)\n");
    LOG("  --qsa-tok-settle         Check that a qwen4exp ubatch whose eval callback cancels the compute counts as failed (CPU only)\n");
    LOG("  --ple-order              Check that qwen4exp marks the SUM_ROWS of its PLE query for one summation order (CPU only)\n");
    LOG("  --poolshare              Check that qwen4exp seq_rm takes only a suffix or all of a sequence, seq_cp only an empty one (CPU only)\n");
    LOG("  --qsa-checks             Check that a visible non-finite qwen4exp indexer score fails its decode call (CPU only)\n");
    LOG("  --qsa-checks-nan         Same, with a NaN in the scores that the unfused selection reads (CPU only)\n");
    LOG("  --qsa-checks-poison      Check that a failed qwen4exp score check whose removal fails leaves the context unusable (CPU only)\n");
    LOG("  --kpool-pad-full         Check that the padded new pools of a qwen4exp / glm5-next call write no row of a sequence (CPU only)\n");
    LOG("  --kpool-pad-full-gpu     The same on the ROCm device, with every qwen4exp indexer K cache in a device buffer\n");
    LOG("  --kpool-pad-residual     Check that a padded new pool of a glm5-next / qwen4exp call reads no row of the empty cell it writes (CPU only)\n");
    LOG("  --ckpt-staged            Check the copies of context checkpoints with host.ckpt_staged (CPU only)\n");
    LOG("  --prewarm                Check the full-ubatch warm-up of host.prewarm against the default one (CPU only)\n");
    LOG("  --eh-pairs               Check that the guards of qwen4.mtp_eh_pairs keep the MTP eh_proj per token (CPU)\n");
    LOG("  --eh-pairs-gpu           The same on the ROCm device, where the reference case must take the products of 2 tokens\n");
    LOG("  --one-seq-rows           Check the output rows of a qwen4exp call split per sequence (ubatch_one_seq) by batch index (CPU only)\n");
    LOG("  --one-seq-split          Check when a qwen4exp context splits its calls per sequence: forced, requested, the test override (CPU only)\n");
    LOG("  --sched-check            Check the creation check of a qwen4exp context under sched_invariant and its test arms (CPU only)\n");
    LOG("  --qsa-tok-sched-only     Check that the scheduler-only fixture arm makes every qwen4exp ubatch class U with that one reason (CPU only)\n");
    LOG("  --qsa-store-only-count   Check the STORE_ONLY witness of the qwen4exp MTP mirror graphs against the stores of their graphs (CPU only)\n");
    LOG("  --kpool-h13              Check a qwen4exp request after a prior occupant of its cells against the request on fresh cells (CPU only)\n");
    LOG("  --kpool-pad1             Check that the padded new pools of a qwen4exp call take empty cells only and that no non-rep pooled slot feeds a request (CPU only)\n");
    LOG("  --one-owner              Check that a qwen4exp context under sched_invariant refuses a token of two sequences and a repeated position (CPU only)\n");
    LOG("  --embd-refusal           Check that a qwen4exp context refuses embeddings at creation and in llama_set_embeddings (CPU only)\n");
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

// model_path: the same on a model file on the default devices (the GPU), in the shape of the server (ubatch 1024, Q8_0 K and V, flash
// attention), as a device check: one run with qwen35moe.gdn_replay on (arm "on") and one with it off (arm "off",
// GGML_KPERF_OFF=qwen35moe.gdn_replay), whose outputs hashes and coverage counts must be equal; qwen4exp needs LLAMA_TEST_FLAG=1
// LLAMA_TEST_ONE_SEQ_OFF=1 for the ubatch of two sequences. The arm is a precondition: the switch and the replay state that the run
// observes must match it, else the run is INVALID (rc 2; a FAIL, rc 1, is never turned into INVALID). The checks of the synthetic
// models only (the draft batch above the reserve, the dense shallow reserve) are left out.
// fault "span" (a negative check, the run must not pass): the observed ubatch is the one of the sequences 0 and 2 (3 cells), not of
// 0 and n_seq - 1. The machine-readable lines start with "MTPRSV <arch> ".
static int test_mtp_reserve(const size_t seed, const float stdev, const char * model_path, const char * arm, const char * fault) {
    mtp_reserve_log ml;
    llama_log_set(mtp_reserve_log_cb, &ml);

    const uint32_t n_seq = 4;
    const int32_t  n_max = 3;
    const bool     on_model = model_path != nullptr;
    const bool     fault_span = fault != nullptr && strcmp(fault, "span") == 0;
    // the replay state the arm asks for: 1 on, 0 off, -1 no arm given
    const int      arm_replay = arm == nullptr ? -1 : strcmp(arm, "on") == 0 ? 1 : strcmp(arm, "off") == 0 ? 0 : -1;

    bool ok = true;
    bool valid = true;
    for (llm_arch arch : on_model ? std::vector<llm_arch>{ LLM_ARCH_UNKNOWN } : std::vector<llm_arch>{ LLM_ARCH_QWEN35MOE, LLM_ARCH_QWEN4EXP }) {
        ml = {};

        llama_model_ptr model;
        if (on_model) {
            llama_model_params mparams = llama_model_default_params();
            mparams.n_gpu_layers      = 999;
            mparams.progress_callback = silent_model_load_progress;
            mparams.load_mtp          = true;
            model.reset(llama_model_load_from_file(model_path, mparams));
            if (!model) {
                throw std::runtime_error(std::string("failed to load the model ") + model_path);
            }
            char arch_name[64] = {};
            llama_model_meta_val_str(model.get(), "general.architecture", arch_name, sizeof(arch_name));
            arch = llm_arch_from_string(arch_name);
        } else {
            gguf_context_ptr gguf_ctx = get_gguf_ctx(arch, true, 0, 1);
            llama_model_params mparams = llama_model_default_params();
            ggml_backend_dev_t no_devs[] = { nullptr };
            mparams.devices           = no_devs;
            mparams.progress_callback = silent_model_load_progress;
            mparams.load_mtp          = true;
            tensor_data_params tensor_params = { seed, stdev };
            model.reset(llama_model_init_from_user(gguf_ctx.get(), set_tensor_data, &tensor_params, mparams));
            if (!model) {
                throw std::runtime_error("failed to create llama model");
            }
        }
        const uint32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));

        // the server: a unified cache of n_seq slots, the target keeps n_max rollback states, the draft one output per sequence
        llama_context_params cparams = llama_context_default_params();
        cparams.n_ctx           = on_model ? 8192 : 1024;
        cparams.n_batch         = on_model ? 2048 : 128;
        cparams.n_ubatch        = on_model ? 1024 : 64;
        cparams.n_seq_max       = n_seq;
        cparams.kv_unified      = true;
        cparams.n_threads       = 4;
        cparams.n_threads_batch = 4;
        cparams.n_rs_seq        = n_max;
        // the output limits of the server (server_output_limits): n_max + 1 per sequence, n_seq times that in all; the reserve sizes the
        // outputs of its graphs from them (else from the batch), so the no-growth check below holds for the buffers the server reserves
        const common_speculative_output_limits out_lim = common_speculative_get_output_limits((int32_t) cparams.n_batch, (int32_t) n_seq, n_max);
        cparams.n_outputs_max         = (uint32_t) out_lim.total;
        cparams.n_outputs_max_per_seq = (uint32_t) out_lim.per_seq;
        if (on_model) {
            cparams.type_k          = GGML_TYPE_Q8_0;
            cparams.type_v          = GGML_TYPE_Q8_0;
            cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        }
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

        // the reserve states of the target cover the recurrent topologies of decode (llama_memory_hybrid::push_recr_alt):
        // - one sequence: the recurrent cells of such a ubatch in decode, one at 0 (the replay ubatch of gdn_replay, device only, is built on
        //   one cell only; on n_seq cells the class-F reserve of qwen4exp aborted, GGML_ASSERT(!replay_ub)), and a state of every T of 2 to
        //   rs_replay_t_max() tokens (the replay graph and the few-token graphs of a verification ubatch);
        // - k sequences, 2 <= k < n_seq: all n_seq cells, the extra rows of a mixed ubatch (find_slot spans the cells from the first to the
        //   last tail of its sequences), whose gathers no state with as many cells as sequences builds;
        // - n_seq sequences on all cells.
        // The class-F states are made here as a class-F context on the device makes them
        auto * mem_hyb  = dynamic_cast<llama_memory_hybrid *>(llama_get_memory(ctx_tgt.get()));
        auto * mem_recr = mem_hyb ? mem_hyb->get_mem_recr() : nullptr;
        // the replay state of the context once it is made (the context sets it after its device check), before any decode
        const int replay_ctx = mem_recr && mem_recr->gdn_replay ? 1 : 0;
        {
            auto * mem_hyb_idx = dynamic_cast<llama_memory_hybrid_idx *>(mem_hyb);
            const bool set_rsv = mem_hyb_idx && mem_hyb_idx->get_qsa_tok_reserve_shape().n_tokens == 0;
            if (set_rsv) {
                mem_hyb_idx->set_qsa_tok_reserve(false, cparams.n_ubatch, ctx_tgt->get_cparams().n_outputs_max);
            }
            const uint32_t t_max = mem_recr ? std::min<uint32_t>(mem_recr->rs_replay_t_max(), cparams.n_ubatch) : 0;
            std::vector<uint32_t> n_t(t_max + 1, 0);   // states of one sequence of T tokens
            std::vector<uint32_t> n_k(n_seq, 0);       // states of k sequences over more cells than sequences
            std::vector<int>      n_gather(n_seq, -1); // the moves of the extra rows in the reserved graph of such a state, the fewest
            // the short states of k sequences: n_rs_seq + 1 tokens each, the longest ubatch that keeps its rollback states (a longer
            // one does not), and the delta net nodes of their reserved graphs that keep them
            const uint32_t t_short = cparams.n_rs_seq + 1;
            std::vector<uint32_t> n_ks(n_seq, 0);
            std::vector<int>      n_keep(n_seq, -1);   // keeping nodes of the short states, the fewest
            std::vector<int>      n_keep_long(n_seq, -1); // keeping nodes of the states at the largest ubatch (none), the most
            uint32_t n_states   = 0;
            uint32_t n_one      = 0;
            uint32_t n_all      = 0;
            uint32_t n_bad      = 0;
            uint32_t n_no_graph = 0; // the reserved graphs of the states that the checks below need and did not get
            // a count over several states that checks each of them: the fewest or the most, -1 if the graph of one is missing
            auto fewest = [](int acc, int n, bool first) { return first ? n : std::min(acc, n); };
            auto most   = [](int acc, int n, bool first) { return first ? n : acc < 0 || n < 0 ? -1 : std::max(acc, n); };
            // the recurrent rows of the cache: states, snapshots, pending inputs, pend rows
            std::vector<const ggml_tensor *> rs_cache;
            if (mem_recr) {
                for (const auto * l : { &mem_recr->r_l, &mem_recr->s_l, &mem_recr->p_l, &mem_recr->spk_l, &mem_recr->spv_l, &mem_recr->spgb_l, &mem_recr->rp_l }) {
                    rs_cache.insert(rs_cache.end(), l->begin(), l->end());
                }
            }
            // rs_s_copy, a view of it, or a copy of either that the split makes for another backend (backend#name#copy, no view_src)
            auto is_s_copy = [](const ggml_tensor * t) {
                const ggml_tensor * v = t->view_src ? t->view_src : t;
                return strcmp(v->name, "rs_s_copy") == 0 || (t->op == GGML_OP_NONE && !t->view_src && strstr(t->name, "#rs_s_copy"));
            };
            // the moves of the extra rows in the reserved graph of a state (only split, not allocated): a cpy into the cells after the
            // ubatch (head + n_seqs and on) out of a gather by rs_s_copy, the copy of the extra states and the moves of their snapshot rows
            // (build_rs) and pend rows (the settle of gdn_replay); 0 without extra rows. A cpy is a view of its destination in the cache, the
            // split keeps both on the backend of the cache; the gather can read rs_s_copy through a copy made by the split
            auto moves = [&](ggml_cgraph * gf, const llama_memory_recurrent_context * recr, uint32_t n_seqs) {
                int n = 0;
                for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
                    const ggml_tensor * t   = ggml_graph_node(gf, i);
                    const ggml_tensor * dst = t->view_src;
                    if (t->op != GGML_OP_CPY || !dst || std::find(rs_cache.begin(), rs_cache.end(), dst) == rs_cache.end() || ggml_nelements(t) == 0 ||
                        ggml_nrows(t) != t->ne[1] || t->nb[1] != dst->nb[1] || t->view_offs % dst->nb[1] != 0) {
                        continue;
                    }
                    const ggml_tensor * rows = t->src[0]->view_src ? t->src[0]->view_src : t->src[0];
                    n += rows->op == GGML_OP_GET_ROWS && is_s_copy(rows->src[1]) &&
                         (t->view_offs / dst->nb[1]) % recr->get_size() >= recr->get_head() + n_seqs;
                }
                return n;
            };
            // the sources of the nodes (views excepted) that pick() selects read a tensor of the same layout, until undo; split: named as the
            // copies of ggml_backend_sched_split_graph, else other indices
            struct srcs_swap {
                std::vector<std::pair<ggml_tensor **, ggml_tensor *>> srcs;
                ggml_context_ptr ctx;
            };
            auto swap = [](ggml_cgraph * gf, bool split, const std::function<bool(const ggml_tensor *)> & pick) {
                srcs_swap sw;
                for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
                    ggml_tensor * t = ggml_graph_node(gf, i);
                    if (t->op == GGML_OP_VIEW || t->op == GGML_OP_RESHAPE || t->op == GGML_OP_PERMUTE || t->op == GGML_OP_TRANSPOSE) {
                        continue;
                    }
                    for (auto & src : t->src) {
                        if (src && pick(src)) {
                            sw.srcs.emplace_back(&src, src);
                        }
                    }
                }
                sw.ctx.reset(ggml_init({(sw.srcs.size() + 1)*ggml_tensor_overhead(), nullptr, true}));
                for (auto & [p, src] : sw.srcs) {
                    ggml_tensor * other = ggml_dup_tensor(sw.ctx.get(), src);
                    std::copy(src->nb, src->nb + GGML_MAX_DIMS, other->nb);
                    if (split) {
                        ggml_format_name(other, "split#%s#0", src->name);
                    } else {
                        ggml_set_name(other, "other_ids");
                    }
                    *p = other;
                }
                return sw;
            };
            auto undo = [](srcs_swap & sw) {
                for (auto it = sw.srcs.rbegin(); it != sw.srcs.rend(); ++it) {
                    *it->first = it->second;
                }
            };
            auto is_input = [](const ggml_tensor * t) {
                return (t->flags & GGML_TENSOR_FLAG_INPUT) || (t->view_src && (t->view_src->flags & GGML_TENSOR_FLAG_INPUT));
            };
            // the controls of a count: the same after a split onto another backend (every node but a view reads the inputs through copies),
            // and 0 without the gather edge (the nodes that read rs_s_copy read other indices), before and after that split. Each state
            // counts, and passes only with its graph and its own count: > 0 with extra rows (n_rs > n_seqs), else 0
            uint32_t n_counts = 0;
            uint32_t n_ctl_ok = 0;
            auto gathers = [&](const llama_memory_context_i * mctx, const llama_memory_recurrent_context * recr, uint32_t n_seqs, uint32_t n_tokens) {
                n_counts++;
                ggml_cgraph * gf = ctx_tgt->graph_reserve(n_tokens, n_seqs, n_seqs, mctx, true);
                if (!gf) {
                    n_no_graph++;
                    return -1;
                }
                const int n = moves(gf, recr, n_seqs);
                srcs_swap cut = swap(gf, false, is_s_copy);
                const int n_cut = moves(gf, recr, n_seqs);
                undo(cut);
                srcs_swap split = swap(gf, true, is_input);
                const int n_split = moves(gf, recr, n_seqs);
                srcs_swap split_cut = swap(gf, false, is_s_copy);
                const int n_split_cut = moves(gf, recr, n_seqs);
                undo(split_cut);
                undo(split);
                const bool extra = recr->get_n_rs() > n_seqs;
                n_ctl_ok += (extra ? n > 0 : n == 0) && n_split == n && n_cut == 0 && n_split_cut == 0;
                return n;
            };
            // the delta net nodes of n_seqs sequences that keep the states of their tokens for a rollback: the stock op with n_rs_seq + 1
            // snapshot slots (op param 0, the device), or the replay op that keeps the inputs of its tokens (op params 1 and 2, the CPU)
            auto keeping = [&](const llama_memory_context_i * mctx, uint32_t n_seqs, uint32_t n_tokens) {
                ggml_cgraph * gf = ctx_tgt->graph_reserve(n_tokens, n_seqs, n_seqs, mctx, true);
                int n = gf ? 0 : -1;
                n_no_graph += gf == nullptr;
                for (int i = 0; gf && i < ggml_graph_n_nodes(gf); ++i) {
                    const ggml_tensor * t = ggml_graph_node(gf, i);
                    if (t->op != GGML_OP_GATED_DELTA_NET || !t->src[2] || t->src[2]->ne[3] != (int64_t) n_seqs) {
                        continue;
                    }
                    const int32_t * op_params = (const int32_t *) t->op_params;
                    const int32_t   slots     = op_params[0];
                    const bool      keep      = op_params[1] > 0 && op_params[2] == 1;
                    n += (slots == (int32_t) t_short && slots > 1) || keep;
                }
                return n;
            };
            int n_gather_all = -1; // the moves of the states of n_seq sequences on all cells, the most
            auto check = [&](const llama_memory_context_i * mctx, uint32_t n_seqs, uint32_t n_tokens) {
                const auto * hctx = dynamic_cast<const llama_memory_hybrid_context *>(mctx);
                const auto * recr = hctx ? hctx->get_recr() : nullptr;
                const uint32_t want = n_seqs == 1 ? 1 : n_seq;
                const uint32_t n_rs = recr ? recr->get_n_rs() : 0;
                n_states++;
                n_one += n_seqs == 1;
                if (n_seqs == 1 && n_tokens >= 2 && n_tokens <= t_max) {
                    n_t[n_tokens]++;
                }
                if (n_seqs >= 2 && n_seqs < n_seq && n_rs > n_seqs) {
                    n_k[n_seqs]++;
                    n_gather[n_seqs] = fewest(n_gather[n_seqs], gathers(mctx, recr, n_seqs, n_tokens), n_k[n_seqs] == 1);
                    if (n_tokens == n_seqs*t_short && n_tokens < cparams.n_ubatch / n_seqs * n_seqs) {
                        n_ks[n_seqs]++;
                        n_keep[n_seqs] = fewest(n_keep[n_seqs], keeping(mctx, n_seqs, n_tokens), n_ks[n_seqs] == 1);
                    } else {
                        n_keep_long[n_seqs] = most(n_keep_long[n_seqs], keeping(mctx, n_seqs, n_tokens), n_k[n_seqs] - n_ks[n_seqs] == 1);
                    }
                }
                if (n_seqs == n_seq && n_rs == n_seq) {
                    n_all++;
                    n_gather_all = most(n_gather_all, gathers(mctx, recr, n_seqs, n_tokens), n_all == 1);
                }
                if (!recr || n_rs != want || recr->get_head() != 0) {
                    n_bad++;
                    LOG("%s: mtp reserve: a state of %u sequences, %u tokens: %d recurrent cells at %d, want %u at 0\n", llm_arch_name(arch),
                        n_seqs, n_tokens, recr ? (int) n_rs : -1, recr ? (int) recr->get_head() : -1, want);
                }
            };
            if (mem_hyb) {
                check(mem_hyb->init_full().get(), n_seq, cparams.n_ubatch);
                for (const auto & alt : mem_hyb->init_full_alt()) {
                    // as the context reserves it: a ubatch of 2 to n_seq - 1 sequences has as many tokens of each, at most the ubatch
                    const uint32_t n_seqs_alt = alt.n_seqs > 0 ? alt.n_seqs : n_seq;
                    const uint32_t n_tok_max  = n_seqs_alt < n_seq ? cparams.n_ubatch / n_seqs_alt * n_seqs_alt : cparams.n_ubatch;
                    check(alt.mctx.get(), n_seqs_alt, alt.n_tokens > 0 ? std::min(alt.n_tokens, n_tok_max) : n_tok_max);
                }
            }
            if (set_rsv) {
                mem_hyb_idx->set_qsa_tok_reserve(false, 0, 0);
            }
            bool ok_t = t_max >= 2;
            std::string str_t;
            for (uint32_t t = 2; t <= t_max; t++) {
                // the state and its reserved graph (the reserve lines of the context)
                const bool ok_one_t = n_t[t] > 0 && has_reserve(reserve_tgt, t, 1);
                str_t += (str_t.empty() ? "" : ", ") + std::to_string(t) + (ok_one_t ? "" : " (missing)");
                ok_t = ok_t && ok_one_t;
            }
            bool ok_k = n_seq > 2 && n_gather_all == 0 && n_no_graph == 0;
            std::string str_k;
            for (uint32_t k = 2; k < n_seq; k++) {
                // with rollback states, the short state is reserved too and its graph keeps them (the CPU checks the nodes; on the device
                // they are printed: the delta net of a device may be another op)
                const bool short_ok = cparams.n_rs_seq == 0 || k*t_short >= cparams.n_ubatch / k * k ||
                                      (n_ks[k] > 0 && has_reserve(reserve_tgt, k*t_short, k) && (on_model || (n_keep[k] > 0 && n_keep_long[k] == 0)));
                const bool ok_one_k = n_k[k] > 0 && n_gather[k] > 0 && has_reserve(reserve_tgt, cparams.n_ubatch / k * k, k) && short_ok;
                str_k += (str_k.empty() ? "" : ", ") + std::to_string(k) + " (" + std::to_string(n_k[k]) + " states, " +
                         std::to_string(n_gather[k]) + " extra-row nodes; " + std::to_string(n_ks[k]) + " at " + std::to_string(t_short) +
                         " tokens each, " + std::to_string(n_keep[k]) + " nodes keeping the states, " + std::to_string(n_keep_long[k]) +
                         " at the largest ubatch)";
                ok_k = ok_k && ok_one_k;
            }
            const bool ok_rs = mem_hyb && n_bad == 0 && n_one > 0 && n_all > 0;
            LOG("%s: mtp reserve: %u reserve states, %u of one sequence: recurrent cells 1 for one sequence, %u else: %s\n",
                llm_arch_name(arch), n_states, n_one, n_seq, ok_rs ? "OK" : "FAIL");
            LOG("%s: mtp reserve: one sequence on one cell at T = 2 to %u (the replay ubatches): %s: %s\n", llm_arch_name(arch), t_max,
                str_t.empty() ? "none" : str_t.c_str(), ok_t ? "OK" : "FAIL");
            LOG("%s: mtp reserve: k sequences on all %u cells (the extra rows of a mixed ubatch), k = %s; %u sequences on all cells: %u states, "
                "%d extra-row nodes: %s\n", llm_arch_name(arch), n_seq, str_k.empty() ? "none" : str_k.c_str(), n_seq, n_all, n_gather_all,
                ok_k ? "OK" : "FAIL");
            // the controls of the extra-row counts above, per state (a k state has extra rows: its count > 0, and 0 without the gather edge;
            // a state on as many cells as sequences counts 0; a state without its graph fails)
            const bool ok_ctl = n_counts > 0 && n_ctl_ok == n_counts;
            LOG("%s: mtp reserve: extra-row nodes of the %u states above: the same count after a split of the inputs, and 0 when the gathers "
                "read other indices than rs_s_copy (with and without that split), in %u of them: %s\n", llm_arch_name(arch), n_counts, n_ctl_ok,
                ok_ctl ? "OK" : "FAIL");
            ok = ok && ok_rs && ok_t && ok_k && ok_ctl;
        }

#ifndef _WIN32
        // a context whose every ubatch is one sequence (cparams.ubatch_one_seq, requested here; the forced split of qwen4exp on gfx1103
        // is decided at the same point, in the first reserve before its first graph) reserves no graph of 2 .. n_seq - 1 sequences in any
        // reserve. The test override of the split (LLAMA_TEST_ONE_SEQ_OFF), decided at that point too, gives them back: with the
        // decision after the first reserve they would stay out (the CPU has one reserve)
        if (!on_model) {
            auto n_mixed = [&](const std::vector<std::string> & lines) {
                int n = 0;
                for (const auto & l : lines) {
                    for (uint32_t k = 2; k < n_seq; k++) {
                        char want[48];
                        snprintf(want, sizeof(want), ", n_seqs = %2u, n_outputs = ", k);
                        n += l.find(want) != std::string::npos;
                    }
                }
                return n;
            };
            const std::vector<std::string> reserve_keep = ml.reserve;
            auto make_one_seq = [&](bool split_off, int & n_lines, size_t & size, int & one_seq) {
                const char * names[2] = { "LLAMA_TEST_FLAG", "LLAMA_TEST_ONE_SEQ_OFF" };
                std::string old[2];
                bool        had[2];
                for (int i = 0; i < 2; i++) {
                    const char * v = getenv(names[i]);
                    had[i] = v != nullptr;
                    old[i] = v ? v : "";
                    if (split_off) {
                        setenv(names[i], "1", 1);
                    } else {
                        unsetenv(names[i]);
                    }
                }
                ml.reserve.clear();
                llama_context_params cp = cparams;
                cp.ubatch_one_seq = true;
                llama_context_ptr c(llama_init_from_model(model.get(), cp));
                n_lines = c ? n_mixed(ml.reserve) : -1;
                size    = c ? compute_size(c.get()) : 0;
                one_seq = c ? (c->get_cparams().ubatch_one_seq ? 1 : 0) : -1;
                for (int i = 0; i < 2; i++) {
                    if (had[i]) {
                        setenv(names[i], old[i].c_str(), 1);
                    } else {
                        unsetenv(names[i]);
                    }
                }
            };
            int n_req = -1, n_off = -1, one_req = -1, one_off = -1;
            size_t size_req = 0, size_off = 0;
            make_one_seq(false, n_req, size_req, one_req);
            make_one_seq(true,  n_off, size_off, one_off);
            ml.reserve = reserve_keep;
            const int    n_tgt    = n_mixed(reserve_tgt);
            const size_t size_tgt = compute_size(ctx_tgt.get());
            const bool ok_split = one_req == 1 && n_req == 0 && one_off == 0 && n_off > 0 && n_off == n_tgt && size_off == size_tgt;
            LOG("%s: mtp reserve: graphs of 2 to %u sequences reserved: split requested %d (compute %zu bytes), split requested and "
                "LLAMA_TEST_ONE_SEQ_OFF %d (compute %zu bytes), no split %d (compute %zu bytes): %s\n", llm_arch_name(arch), n_seq - 1, n_req,
                size_req, n_off, size_off, n_tgt, size_tgt, ok_split ? "OK" : "FAIL");
            ok = ok && ok_split;
        }
#endif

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
        // FNV-1a of the outputs, paired by the device check with the run with gdn_replay off: h_tgt over every output row of the target
        // (all n_vocab logits), h_dft over every draft as common_speculative_draft returns it (before the cut of an observed step): its
        // sequence, its proposal ids and, per proposed token, every candidate (id, logit, p) of the draft distribution the verification
        // reads. The full-vocabulary logits of the draft are not reachable: each draft decode call inside common_speculative_draft
        // overwrites the logits of the draft context, and the call returns the candidates only (the top 10 after the temperature,
        // spec_retune), so these are the draft probabilities hashed
        uint64_t h_tgt    = 1469598103934665603ull;
        uint64_t h_dft    = 1469598103934665603ull;
        uint32_t n_h_rows = 0;
        uint64_t * h_also = nullptr; // a second hash of the target rows (the rows of one step)
        auto hash = [](uint64_t & h, const void * p, size_t n) {
            for (size_t i = 0; i < n; i++) {
                h = (h ^ ((const uint8_t *) p)[i])*1099511628211ull;
            }
        };
        auto hash_row = [&](int32_t idx) {
            hash(h_tgt, llama_get_logits_ith(ctx_tgt.get(), idx), n_vocab*sizeof(float));
            if (h_also) {
                hash(*h_also, llama_get_logits_ith(ctx_tgt.get(), idx), n_vocab*sizeof(float));
            }
            n_h_rows++;
        };
        // the drafts of the run: common_speculative_draft() returns false when a draft decode call failed (the sequences of that call
        // get `failed` and no draft); a failed call, a failed sequence, a drafting sequence without a draft, a run without drafts or an
        // observed ubatch without drafts fails the run
        struct {
            uint32_t calls        = 0; // calls of common_speculative_draft
            uint32_t failed_calls = 0; // calls that returned false
            uint32_t failed_seqs  = 0; // sequences with `failed` after a call
            uint32_t asked        = 0; // drafting sequences over all calls
            uint32_t empty        = 0; // drafting sequences, not failed, without a draft
            uint32_t tokens       = 0; // proposal ids
            uint32_t cand_rows    = 0; // candidate lists (one per proposal id when drafting is probabilistic)
            uint32_t cands        = 0; // candidates
            int32_t  obs_min      = -1; // the drafts of each sequence of the observed ubatch (the shortest)
            uint32_t obs_cut      = 0;  // proposal ids cut at the observed ubatch (hashed before the cut)
        } dc;
        // the decoded sequences whose cell keeps its tokens in the replay form of qwen35moe.gdn_replay right after the decode (a replay
        // ubatch ran): the observed replay state, > 0 with replay on, 0 with it off
        uint32_t replay_kept = 0;
        // the ubatches of two or more sequences that step() observes: their sequences, the tails of these sequences before the batch,
        // and the recurrent cells of the ubatch (find_slot: from the first to the last tail) read back after it
        struct mixed_ub {
            std::vector<llama_seq_id> seqs;
            std::vector<int32_t>      tails;
            uint32_t n_tok;  // tokens per sequence
            uint32_t n_rs;
            uint32_t head;
            int      replay; // gdn_replay at the ubatch
        };
        std::vector<mixed_ub> mixed;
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
                hash_row(idx);
                id_last[s] = argmax(idx);
                common_speculative_begin(spec.get(), s, seq_tokens[s]);
            }
        };
        // a draft of each listed sequence, a target batch of the last tokens and the drafts, n_acc[s] drafts accepted
        // observe: the drafts are cut to the shortest one, so the batch is one ubatch of all the sequences, whose cells are read back
        auto step = [&](const std::vector<llama_seq_id> & seqs, const int * n_acc, bool observe = false) {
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
            dc.calls++;
            dc.failed_calls += common_speculative_draft(spec.get()) ? 0 : 1;
            for (llama_seq_id s : seqs) {
                dc.asked++;
                if (common_speculative_get_draft_params(spec.get(), s).failed) {
                    dc.failed_seqs++;
                } else if (draft[s].empty()) {
                    dc.empty++;
                }
                const uint32_t n_d = (uint32_t) draft[s].size();
                hash(h_dft, &s, sizeof(s));
                hash(h_dft, &n_d, sizeof(n_d));
                hash(h_dft, draft[s].data(), draft[s].size()*sizeof(llama_token));
                for (const auto & q : draft_q[s]) {
                    const uint32_t n_q = (uint32_t) q.size();
                    hash(h_dft, &n_q, sizeof(n_q));
                    for (const llama_token_data & td : q) {
                        hash(h_dft, &td.id,    sizeof(td.id));
                        hash(h_dft, &td.logit, sizeof(td.logit));
                        hash(h_dft, &td.p,     sizeof(td.p));
                    }
                    dc.cands += n_q;
                }
                dc.tokens    += n_d;
                dc.cand_rows += (uint32_t) draft_q[s].size();
            }
            for (llama_seq_id s : seqs) {
                llama_memory_seq_rm(llama_get_memory(ctx_dft.get()), s, (llama_pos) seq_tokens[s].size(), -1);
            }
            mixed_ub ub = {};
            if (observe) {
                size_t n_d = SIZE_MAX;
                for (llama_seq_id s : seqs) {
                    n_d = std::min(n_d, draft[s].size());
                }
                for (llama_seq_id s : seqs) {
                    dc.obs_cut += (uint32_t) (draft[s].size() - n_d);
                    draft[s].resize(n_d);
                    ub.seqs.push_back(s);
                    ub.tails.push_back(mem_recr ? mem_recr->cells[s].tail : -1);
                }
                ub.n_tok   = 1 + (uint32_t) n_d;
                dc.obs_min = (int32_t) n_d;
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
            if (observe) {
                ub.n_rs   = mem_recr ? mem_recr->n : 0;
                ub.head   = mem_recr ? mem_recr->head : 0;
                ub.replay = mem_recr && mem_recr->gdn_replay ? 1 : 0;
                mixed.push_back(ub);
            }
            for (llama_seq_id s : seqs) {
                const int32_t tail = mem_recr ? mem_recr->cells[s].tail : -1;
                replay_kept += mem_recr && mem_recr->gdn_replay && tail >= 0 && mem_recr->cells[tail].rs_pend > 0;
            }
            for (llama_seq_id s : seqs) {
                for (size_t i = 0; i <= draft[s].size(); i++) {
                    hash_row(i_beg[s] + (int32_t) i);
                }
            }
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
        step({ 0, 2 }, n_acc[1], fault_span);
        // the tails of 0 and 3 at the first and the last cell: one ubatch of the two sequences over all cells, two of them extra rows
        // (1 and 2, with the tokens their last steps kept), the topology of the reserve states of k sequences on all cells
        step({ 0, 3 }, n_acc[2], !fault_span);
        // the owners of the extra rows of that ubatch go on before the slots are cleared: their next outputs read the states the ubatch
        // moved (the replay arm the pend rows of the settle, the reference the snapshot moves), so the pairing of these rows (also in
        // h_tgt) compares the values of the displaced rows of both arms
        uint64_t h_resume = 1469598103934665603ull;
        const uint32_t n_rows_resume0 = n_h_rows;
        h_also = &h_resume;
        step({ 1, 2 }, n_acc[3]);
        h_also = nullptr;
        const uint32_t n_rows_resume = n_h_rows - n_rows_resume0;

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
        for (const auto & g : ml.grew) {
            LOG("%s: mtp reserve: %s\n", llm_arch_name(arch), g.c_str());
        }

        const char * an = llm_arch_name(arch);
        auto join = [](const auto & v) {
            std::string s;
            for (const auto & x : v) {
                s += (s.empty() ? "" : ",") + std::to_string(x);
            }
            return s.empty() ? std::string("none") : s;
        };

        // the intended mixed span, read back: exactly one observed ubatch, of the sequences 0 and n_seq - 1 whose tails were the first and
        // the last cell, over all n_seq cells from cell 0 (a ubatch of one sequence spans one cell, so n_rs n_seq also shows that the two
        // sequences were in one ubatch)
        const std::vector<llama_seq_id> want_seqs  = { 0, (llama_seq_id) n_seq - 1 };
        const std::vector<int32_t>      want_tails = { 0, (int32_t) n_seq - 1 };
        const mixed_ub ub_obs = mixed.size() == 1 ? mixed[0] : mixed_ub{ {}, {}, 0, 0, 0, -1 };
        const bool ok_span = mixed.size() == 1 && ub_obs.seqs == want_seqs && ub_obs.tails == want_tails && ub_obs.n_rs == n_seq &&
                             ub_obs.head == 0;
        LOG("MTPRSV %s span observed=%zu seqs=%s tails=%s n_rs=%u head=%u tokens_per_seq=%u want_seqs=%s want_tails=%s want_n_rs=%u "
            "want_head=0 status=%s\n", an, mixed.size(), join(ub_obs.seqs).c_str(), join(ub_obs.tails).c_str(), ub_obs.n_rs, ub_obs.head,
            ub_obs.n_tok, join(want_seqs).c_str(), join(want_tails).c_str(), n_seq, ok_span ? "OK" : "FAIL");

        const bool ok_drafts = dc.failed_calls == 0 && dc.failed_seqs == 0 && dc.empty == 0 && dc.tokens > 0 && dc.obs_min >= 1 &&
                               dc.cand_rows == dc.tokens && dc.cands > 0;
        LOG("MTPRSV %s drafts calls=%u failed_calls=%u failed_seqs=%u asked=%u empty=%u tokens=%u cand_rows=%u cands=%u observed_min=%d "
            "observed_cut=%u status=%s\n", an, dc.calls, dc.failed_calls, dc.failed_seqs, dc.asked, dc.empty, dc.tokens, dc.cand_rows,
            dc.cands, dc.obs_min, dc.obs_cut, ok_drafts ? "OK" : "FAIL");
        LOG("MTPRSV %s outputs rows=%u drafts=%u cand_rows=%u cands=%u h_tgt=%016llx h_dft=%016llx\n", an, n_h_rows, dc.tokens,
            dc.cand_rows, dc.cands, (unsigned long long) h_tgt, (unsigned long long) h_dft);
        LOG("MTPRSV %s resume seqs=1,2 rows=%u h_resume=%016llx\n", an, n_rows_resume, (unsigned long long) h_resume);
        ok = ok && ok_dft && ok_tgt && ok_warn && ok_span && ok_drafts;

        // the device check: the arm locks the switch and the observed replay state (the context after it was made, the observed ubatch,
        // the end of the run, and the replay ubatches that kept their tokens), and the run takes no draft test hook and no fault
        if (on_model) {
            const int kperf      = ggml_kperf_on_for(GGML_KPERF_QWEN35MOE_GDN_REPLAY, an) ? 1 : 0;
            const int replay_end = mem_recr && mem_recr->gdn_replay ? 1 : 0;
            std::string hooks;
            for (const char * v : { "LLAMA_TEST_DRAFT_FAIL", "LLAMA_TEST_DRAFT_FULL", "LLAMA_TEST_DRAFT_PMIN", "LLAMA_TEST_FR_NO_RETRY" }) {
                if (getenv(v) != nullptr) {
                    hooks += (hooks.empty() ? "" : ",") + std::string(v);
                }
            }
            const bool this_valid = arm_replay >= 0 && kperf == arm_replay && replay_ctx == arm_replay && ub_obs.replay == arm_replay &&
                                    replay_end == arm_replay && (arm_replay == 1 ? replay_kept > 0 : replay_kept == 0) && hooks.empty() &&
                                    fault == nullptr;
            LOG("MTPRSV %s precondition arm=%s want_replay=%d kperf_gdn_replay=%d replay_ctx=%d replay_observed=%d replay_end=%d "
                "replay_kept=%u rs_replay=%d draft_hooks=%s fault=%s status=%s\n", an, arm ? arm : "none", arm_replay, kperf, replay_ctx,
                ub_obs.replay, replay_end, replay_kept, mem_recr && mem_recr->rs_replay ? 1 : 0, hooks.empty() ? "none" : hooks.c_str(),
                fault ? fault : "none", this_valid ? "VALID" : "INVALID");
            valid = valid && this_valid;
            LOG("MTPRSV %s result precondition=%s checks=%s run=%s\n", an, valid ? "VALID" : "INVALID", ok ? "OK" : "FAIL",
                !ok ? "FAIL" : !valid ? "INVALID" : "OK");
            continue;
        }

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

        // the exported reserve (llama_graph_reserve) of one sequence takes the recurrent cells of such a ubatch, as the reserve states of
        // the context do: one (T 1 to n_max + 1, the shapes of a replay ubatch among them); a graph of n_seq sequences keeps n_seq. The
        // input rs_s_copy of the graph has get_n_rs() rows. Last in this loop: the call resets the scheduler of the target
        bool ok_api = true;
        for (const uint32_t n_seqs : { 1u, n_seq }) {
            const uint32_t n_tokens_max = n_seqs == 1 ? (uint32_t) n_max + 1 : n_seq;
            for (uint32_t n_tokens = n_seqs; n_tokens <= n_tokens_max; n_tokens++) {
                ggml_cgraph * gf = llama_graph_reserve(ctx_tgt.get(), n_tokens, n_seqs, 1);
                const ggml_tensor * s_copy = gf ? ggml_graph_get_tensor(gf, "rs_s_copy") : nullptr;
                const int64_t want = n_seqs == 1 ? 1 : n_seq;
                if (!s_copy || s_copy->ne[0] != want) {
                    ok_api = false;
                    LOG("%s: mtp reserve: llama_graph_reserve(%u tokens, %u sequences): %d recurrent cells, want %d\n", llm_arch_name(arch),
                        n_tokens, n_seqs, s_copy ? (int) s_copy->ne[0] : -1, (int) want);
                }
            }
        }
        LOG("%s: mtp reserve: llama_graph_reserve, recurrent cells 1 for one sequence (1 to %d tokens), %u for %u sequences: %s\n",
            llm_arch_name(arch), n_max + 1, n_seq, n_seq, ok_api ? "OK" : "FAIL");

        ok = ok && ok_grew && ok_api;
    }
    if (on_model) {
        LOG("mtp reserve on %s: %s\n", model_path, !ok ? "FAIL" : !valid ? "INVALID" : "OK");
        return !ok ? 1 : !valid ? 2 : 0;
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

// --qsa-tok-settle: the route counters of qwen4.qsa_tok count a ubatch as computed only when its whole graph ran. An eval callback that
// returns false when it observes a node cancels the compute, while the scheduler still returns success: that ubatch settles as failed.
// A qwen4exp target context decodes one ubatch of 8 tokens with an eval callback that observes the first node it is asked about and
// returns true (control) or false (cancel); the ATTEMPT line printed at the end of the context is compared exactly.
struct qsa_settle_log {
    std::vector<std::string> attempt; // QWEN4_QSA_TOK_ATTEMPT lines
};

static void qsa_settle_log_cb(ggml_log_level level, const char * text, void * user_data) {
    auto * sl = (qsa_settle_log *) user_data;
    if (strstr(text, "QWEN4_QSA_TOK_ATTEMPT ") != nullptr) {
        sl->attempt.emplace_back(text, strcspn(text, "\n"));
    }
    if (level == GGML_LOG_LEVEL_ERROR) {
        fputs(text, stderr);
    }
}

struct qsa_settle_cb {
    bool keep_going; // the answer of the observe call
    int  n_ask = 0;  // nodes asked about
    int  n_obs = 0;  // observe calls
};

static bool qsa_settle_eval_cb(ggml_tensor * t, bool ask, void * user_data) {
    GGML_UNUSED(t);
    auto * cb = (qsa_settle_cb *) user_data;
    if (ask) {
        return cb->n_ask++ == 0; // observe the first node only
    }
    cb->n_obs++;
    return cb->keep_going;
}

static int test_qsa_tok_settle(const size_t seed, const float stdev) {
    qsa_settle_log sl;
    llama_log_set(qsa_settle_log_cb, &sl);

    gguf_context_ptr gguf_ctx = get_gguf_ctx(LLM_ARCH_QWEN4EXP, true);
    llama_model_ptr model = get_model(gguf_ctx.get(), nullptr, seed, stdev, {});
    const uint32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));
    const std::vector<llama_token> tokens = get_tokens(8, n_vocab, seed);

    bool ok = true;
    for (const bool keep_going : { true, false }) {
        qsa_settle_cb cb { keep_going };
        int rc = -1;
        sl.attempt.clear();
        {
            llama_context_params cparams = llama_context_default_params();
            cparams.n_ctx             = 256;
            cparams.n_batch           = 64;
            cparams.n_ubatch          = 64;
            cparams.n_threads         = 4;
            cparams.n_threads_batch   = 4;
            cparams.cb_eval           = qsa_settle_eval_cb;
            cparams.cb_eval_user_data = &cb;
            llama_context_ptr ctx(llama_init_from_model(model.get(), cparams));
            if (!ctx) {
                throw std::runtime_error("failed to create the llama context");
            }
            cb.n_ask = 0;
            cb.n_obs = 0;
            common_batch batch(ctx.get());
            for (uint32_t i = 0; i < tokens.size(); i++) {
                batch.add(tokens[i], (llama_pos) i, 0, i + 1 == tokens.size());
            }
            rc = llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get());
        }
        // the decode returns 0 in both: the scheduler reports success also for a cancelled compute
        const std::string want = keep_going ?
            "QWEN4_QSA_TOK_ATTEMPT ctx=target staged=1 computed=1 failed=0 zero_output=0 zero_output_f=0" :
            "QWEN4_QSA_TOK_ATTEMPT ctx=target staged=1 computed=0 failed=1 zero_output=0 zero_output_f=0";
        const bool ok_case = rc == 0 && cb.n_obs == 1 && sl.attempt.size() == 1 && sl.attempt[0] == want;
        LOG("qwen4exp: qsa_tok settle, eval callback %s: decode rc %d, observe calls %d, attempt line '%s' (want '%s'): %s\n",
            keep_going ? "keeps going" : "cancels", rc, cb.n_obs, sl.attempt.empty() ? "none" : sl.attempt[0].c_str(), want.c_str(),
            ok_case ? "OK" : "FAIL");
        ok = ok && ok_case;
    }
    LOG("qwen4exp: qsa_tok settle: %s\n", ok ? "OK" : "FAIL");

    llama_log_set(nullptr, nullptr);
    return ok ? 0 : 1;
}

// --one-seq-rows: with ubatch_one_seq the call [A0, B0, A1] (A = seq 0, B = seq 1) is computed as the ubatches [A0 A1] and [B0], so its rows
// come in the order [0, 2, 1]. The logits (by batch index, also negative, with sparse outputs) and the unmasked h_nextn rows (every row)
// must be those of the same rows decoded in a call of A and then a call of B, which take the same cells.
static int test_one_seq_rows(const size_t seed, const float stdev) {
    gguf_context_ptr gguf_ctx = get_gguf_ctx(LLM_ARCH_QWEN4EXP, true, 0, 1);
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
    const int64_t  n_embd  = llama_model_n_embd_out(model.get());
    const std::vector<llama_token> tok = get_tokens(64, n_vocab, seed);

    struct row_t {
        llama_seq_id s;
        llama_pos    pos;
        bool         out;
    };
    // the rows of a call: logits (empty without an output) and h_nextn of each row, by batch index; also the logits of index -1 and -2
    struct res_t {
        std::vector<std::vector<float>> logits, h;
        std::vector<float> last, last2;
    };
    auto make_ctx = [&]() {
        llama_context_params cparams = llama_context_default_params();
        cparams.n_ctx           = 256;
        cparams.n_batch         = 64;
        cparams.n_ubatch        = 64;
        cparams.n_seq_max       = 2;
        cparams.kv_unified      = true;
        cparams.n_threads       = 4;
        cparams.n_threads_batch = 4;
        cparams.ubatch_one_seq  = true;
        llama_context_ptr ctx(llama_init_from_model(model.get(), cparams));
        if (!ctx) {
            throw std::runtime_error("failed to create the llama context");
        }
        llama_set_embeddings_nextn(ctx.get(), true, /*masked*/ false);
        return ctx;
    };
    auto decode = [&](llama_context * ctx, const std::vector<row_t> & rows) {
        common_batch batch(ctx);
        for (const auto & r : rows) {
            batch.add(tok[r.s*32 + r.pos], r.pos, r.s, r.out);
        }
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
            throw std::runtime_error("failed to decode");
        }
        res_t res;
        int n_out = 0;
        for (size_t i = 0; i < rows.size(); i++) {
            const float * h = llama_get_embeddings_nextn_ith(ctx, (int32_t) i);
            if (h == nullptr) {
                throw std::runtime_error("no h_nextn row");
            }
            res.h.emplace_back(h, h + n_embd);
            res.logits.emplace_back();
            if (rows[i].out) {
                const float * l = llama_get_logits_ith(ctx, (int32_t) i);
                if (l == nullptr) {
                    throw std::runtime_error("no logits row");
                }
                res.logits.back().assign(l, l + n_vocab);
                n_out++;
            }
        }
        if (n_out > 0) {
            const float * l1 = llama_get_logits_ith(ctx, -1);
            res.last.assign(l1, l1 + n_vocab);
        }
        if (n_out > 1) {
            const float * l2 = llama_get_logits_ith(ctx, -2);
            res.last2.assign(l2, l2 + n_vocab);
        }
        return res;
    };
    auto same = [](const std::vector<float> & a, const std::vector<float> & b) {
        return a.size() == b.size() && (a.empty() || memcmp(a.data(), b.data(), a.size()*sizeof(float)) == 0);
    };

    bool ok = true;
    // outputs of A0, B0, A1
    for (const auto & o : std::vector<std::array<bool, 3>>{ { false, true, true }, { true, true, true }, { true, false, true }, { false, true, false } }) {
        std::vector<row_t> pre_a, pre_b;
        for (llama_pos p = 0; p < 8; p++) {
            pre_a.push_back({ 0, p, p == 7 });
            pre_b.push_back({ 1, p, p == 7 });
        }
        const row_t a0 = { 0, 8, o[0] }, b0 = { 1, 8, o[1] }, a1 = { 0, 9, o[2] };

        llama_context_ptr ctx = make_ctx();
        decode(ctx.get(), pre_a);
        decode(ctx.get(), pre_b);
        const res_t mix = decode(ctx.get(), { a0, b0, a1 });

        llama_context_ptr ref = make_ctx();
        decode(ref.get(), pre_a);
        decode(ref.get(), pre_b);
        const res_t ra = decode(ref.get(), { a0, a1 });
        const res_t rb = decode(ref.get(), { b0 });

        // batch index -> (reference call, its index)
        const std::pair<const res_t *, int> map[3] = { { &ra, 0 }, { &rb, 0 }, { &ra, 1 } };
        bool ok_l = true, ok_h = true;
        std::vector<const std::vector<float> *> outs;
        for (int i = 0; i < 3; i++) {
            ok_l = ok_l && same(mix.logits[i], map[i].first->logits[map[i].second]);
            ok_h = ok_h && same(mix.h[i], map[i].first->h[map[i].second]);
            if (o[i]) {
                outs.push_back(&map[i].first->logits[map[i].second]);
            }
        }
        const bool ok_neg = !outs.empty() && same(mix.last, *outs.back()) && (outs.size() < 2 || same(mix.last2, *outs[outs.size() - 2]));
        LOG("qwen4exp: one-seq rows, outputs A0 %d B0 %d A1 %d: logits by batch index %s, h_nextn rows %s, logits of index -1 / -2 %s\n",
            o[0], o[1], o[2], ok_l ? "OK" : "FAIL", ok_h ? "OK" : "FAIL", ok_neg ? "OK" : "FAIL");
        ok = ok && ok_l && ok_h && ok_neg;
    }
    LOG("qwen4exp: one-seq rows: %s\n", ok ? "OK" : "FAIL");
    return ok ? 0 : 1;
}

// --one-seq-split: when a qwen4exp context splits a call per sequence. Part 1 (CPU device, decodes): the ubatches of the call
// [A0, B0, A1, B1] (one of both sequences, or one per sequence) and the reason of the creation line; nothing is forced on the CPU, the
// split comes from ubatch_one_seq or sched_invariant; LLAMA_TEST_ONE_SEQ_OFF=1 turns it off only with LLAMA_TEST_FLAG=1 (else a
// warning). Part 2 (creation only): a copy of the CPU device under a registry named "ROCm" stands for the ROCm device and
// ggml_kperf_set_device_ok for gfx1103; the creation line shows the forced split of a target and an MTP draft context and each
// configuration that keeps it off.
#ifndef _WIN32
struct one_seq_log {
    int         n_ubatch = 0;  // "added ubatch to split" lines (LLAMA_BATCH_DEBUG=1)
    std::string why;           // the creation line of ubatch_one_seq
    bool        ignored = false;
    std::string witness;       // the witness line (LLAMA_CTX_WITNESS) of the context
};

static void one_seq_log_cb(ggml_log_level level, const char * text, void * user_data) {
    GGML_UNUSED(level);
    one_seq_log * log = static_cast<one_seq_log *>(user_data);
    if (strstr(text, "added ubatch to split") != nullptr) {
        log->n_ubatch++;
    }
    if (const char * p = strstr(text, "ubatch_one_seq        = ")) {
        log->why = p + strlen("ubatch_one_seq        = ");
        while (!log->why.empty() && log->why.back() == '\n') {
            log->why.pop_back();
        }
    }
    if (strstr(text, "LLAMA_TEST_ONE_SEQ_OFF is ignored") != nullptr) {
        log->ignored = true;
    }
    if (strncmp(text, "LLAMA_CTX_WITNESS ", 18) == 0) {
        log->witness = text;
    }
}

static const char * one_seq_reg_name(ggml_backend_reg_t) {
    return "ROCm";
}

// what the "ROCm" copy of the CPU device answers to the per-device gfx1103 query of the backend: 1 gfx1103, 0 another device, -1 a build
// without the gfx1103 specialization
static bool g_fake_gfx1103 = false;
static bool g_fake_no_spec = false;

static int one_seq_dev_gfx1103(ggml_backend_dev_t) {
    return g_fake_no_spec ? -1 : g_fake_gfx1103 ? 1 : 0;
}

static void * one_seq_reg_proc(ggml_backend_reg_t, const char * name) {
    return strcmp(name, "ggml_backend_dev_gfx1103") == 0 ? (void *) one_seq_dev_gfx1103 : nullptr;
}

static const char * one_seq_dev_name(ggml_backend_dev_t) {
    return "ROCm0";
}

// two devices whose names are a prefix of each other (attn_devs names each device once, by handle, not by text)
static const char * one_seq_dev_name10(ggml_backend_dev_t) {
    return "ROCm10";
}

static const char * one_seq_dev_name1(ggml_backend_dev_t) {
    return "ROCm1";
}

static bool one_seq_eval_cb(struct ggml_tensor *, bool, void *) {
    return true;
}

static int test_one_seq_split(const size_t seed, const float stdev) {
    gguf_context_ptr gguf_ctx = get_gguf_ctx(LLM_ARCH_QWEN4EXP, true, 0, 1);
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
    const std::vector<llama_token> tok = get_tokens(16, n_vocab, seed);

    struct case_t {
        const char * name;
        bool sched_inv, one_seq;
        const char * flag, * off; // LLAMA_TEST_FLAG, LLAMA_TEST_ONE_SEQ_OFF (nullptr: unset)
        int n_ub;                 // expected ubatches of the call
        const char * why;         // expected start of the reason
        bool ignored;             // expected warning: the override without the flag
    };
    const case_t cases[] = {
        { "default (CPU: not forced)",                false, false, nullptr, nullptr, 1, "false (not forced: qwen4exp with an attention layer not on a gfx1103", false },
        { "ubatch_one_seq",                           false, true,  nullptr, nullptr, 2, "true (requested)",                      false },
        { "sched_invariant",                          true,  false, "1",     nullptr, 2, "true (sched_invariant)",                false },
        { "ubatch_one_seq, override without flag",    false, true,  nullptr, "1",     2, "true (requested)",                      true  },
        { "sched_invariant, override with flag",      true,  false, "1",     "1",     1, "false (off: test override",             false },
        { "ubatch_one_seq, override with flag",       false, true,  "1",     "1",     1, "false (off: test override",             false },
        { "ubatch_one_seq, flag without override",    false, true,  "1",     nullptr, 2, "true (requested)",                      false },
        { "sched_invariant, override 0 with flag",    true,  false, "1",     "0",     2, "true (sched_invariant)",                false },
        { "sched_invariant, override 2 with flag",    true,  false, "1",     "2",     2, "true (sched_invariant)",                false },
        { "ubatch_one_seq, override with flag 2",     false, true,  "2",     "1",     2, "true (requested)",                      true  },
    };
    // a qwen4exp context under sched_invariant on the CPU is made only under the scheduler-only test arm (with the flag)

    bool ok = true;
    setenv("LLAMA_BATCH_DEBUG", "1", 1);
    for (const auto & c : cases) {
        auto env = [](const char * name, const char * v) { if (v) { setenv(name, v, 1); } else { unsetenv(name); } };
        env("LLAMA_TEST_FLAG", c.flag);
        env("LLAMA_TEST_ONE_SEQ_OFF", c.off);
        env("LLAMA_TEST_SCHED_ARM", c.sched_inv ? "sched-only" : nullptr);
        one_seq_log log;
        llama_log_set(one_seq_log_cb, &log);
        llama_context_params cparams = llama_context_default_params();
        cparams.n_ctx           = 256;
        cparams.n_batch         = 64;
        cparams.n_ubatch        = 64;
        cparams.n_seq_max       = 2;
        cparams.kv_unified      = true;
        cparams.n_threads       = 4;
        cparams.n_threads_batch = 4;
        cparams.sched_invariant = c.sched_inv;
        cparams.ubatch_one_seq  = c.one_seq;
        llama_context_ptr ctx(llama_init_from_model(model.get(), cparams));
        if (!ctx) {
            llama_log_set(nullptr, nullptr);
            throw std::runtime_error("failed to create the llama context");
        }
        common_batch batch(ctx.get());
        for (int i = 0; i < 4; i++) {
            batch.add(tok[i], i / 2, i % 2, true); // A0 B0 A1 B1
        }
        log.n_ubatch = 0;
        const int rc = llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get());
        llama_log_set(nullptr, nullptr);
        const bool ok_c = rc == 0 && log.n_ubatch == c.n_ub && log.why.rfind(c.why, 0) == 0 && log.ignored == c.ignored;
        LOG("qwen4exp: one-seq split, %-40s: ubatches %d (expected %d), \"%s\", warning %d (expected %d): %s\n", c.name, log.n_ubatch, c.n_ub,
            log.why.c_str(), (int) log.ignored, (int) c.ignored, ok_c ? "OK" : "FAIL");
        ok = ok && ok_c;
    }
    unsetenv("LLAMA_BATCH_DEBUG");
    unsetenv("LLAMA_TEST_FLAG");
    unsetenv("LLAMA_TEST_ONE_SEQ_OFF");
    unsetenv("LLAMA_TEST_SCHED_ARM");

    // part 2: the forced split, on the "ROCm" copy of the CPU device
    ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    ggml_backend_reg rocm_reg = {};
    rocm_reg.api_version    = GGML_BACKEND_API_VERSION;
    rocm_reg.iface.get_name = one_seq_reg_name;
    rocm_reg.iface.get_proc_address = one_seq_reg_proc;
    ggml_backend_device rocm_dev = { cpu_dev->iface, &rocm_reg, cpu_dev->context };
    rocm_dev.iface.get_name = one_seq_dev_name;
    // n_gpu_layers counts the output layer: 2 puts only the last layer (the MTP block) and the output on dev
    // a model of 4 layers + the MTP block (attention layers 1 and 3): 3 puts layer 3, the MTP block and the output on dev, layer 1 on
    // the CPU, so the target's attention layers are on two devices
    gguf_context_ptr gguf_ctx4 = get_gguf_ctx(LLM_ARCH_QWEN4EXP, true, 4, 1);
    auto load = [&](ggml_backend_dev_t dev, int32_t n_gpu_layers = -1, gguf_context * g = nullptr, ggml_backend_dev_t dev2 = nullptr) {
        ggml_backend_dev_t devs[] = { dev, dev2, nullptr };
        llama_model_params mp = llama_model_default_params();
        mp.devices           = devs;
        mp.n_gpu_layers      = n_gpu_layers;
        mp.progress_callback = silent_model_load_progress;
        mp.load_mtp          = true;
        llama_model_ptr m(llama_model_init_from_user(g ? g : gguf_ctx.get(), set_tensor_data, &tensor_params, mp));
        if (!m) {
            throw std::runtime_error("failed to create llama model");
        }
        return m;
    };
    const llama_model_ptr model_rocm = load(&rocm_dev);
    const llama_model_ptr model_cpu  = load(cpu_dev);
    const llama_model_ptr model_mtp_rocm = load(&rocm_dev, 2);
    // a "ROCm" copy whose registry has no per-device query: no answer = class U
    ggml_backend_reg rocm_reg_noproc = rocm_reg;
    rocm_reg_noproc.iface.get_proc_address = nullptr;
    ggml_backend_device rocm_dev_noproc = rocm_dev;
    rocm_dev_noproc.reg = &rocm_reg_noproc;
    const llama_model_ptr model_noproc = load(&rocm_dev_noproc);
    const llama_model_ptr model_mixed  = load(&rocm_dev, 3, gguf_ctx4.get());
    // the 4-layer model on two "ROCm" copies named ROCm10 and ROCm1 (layers split between them: attention layer 1 on the first, 3 on
    // the second)
    ggml_backend_device rocm_dev10 = rocm_dev;
    rocm_dev10.iface.get_name = one_seq_dev_name10;
    ggml_backend_device rocm_dev1 = rocm_dev;
    rocm_dev1.iface.get_name = one_seq_dev_name1;
    const llama_model_ptr model_two = load(&rocm_dev10, -1, gguf_ctx4.get(), &rocm_dev1);
    const bool device_ok = ggml_kperf_device_ok();

    struct fcase_t {
        const char * name;
        llama_model * model;
        bool gfx1103, offload_kqv, unified, cb, mtp;
        ggml_type tk, tv;
        llama_flash_attn_type fa;
        const char * flag, * off;
        const char * why;
        bool ignored;
        bool no_spec = false;     // the query answers -1 (a build without the gfx1103 specialization)
    };
    const auto Q8 = GGML_TYPE_Q8_0, F16 = GGML_TYPE_F16;
    const auto FA_ON = LLAMA_FLASH_ATTN_TYPE_ENABLED, FA_OFF = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    const fcase_t fcases[] = {
        { "target, gfx1103, FA, Q8_0, unified",       model_rocm.get(), true,  true,  true,  false, false, Q8,  Q8,  FA_ON,  nullptr, nullptr, "true (forced: qwen4exp on gfx1103)", false },
        { "MTP draft of that target",                 model_rocm.get(), true,  true,  true,  false, true,  Q8,  Q8,  FA_ON,  nullptr, nullptr, "true (forced: qwen4exp on gfx1103)", false },
        { "target, F16 K and V",                      model_rocm.get(), true,  true,  true,  false, false, F16, F16, FA_ON,  nullptr, nullptr, "true (forced: qwen4exp on gfx1103)", false },
        { "target, override with flag",               model_rocm.get(), true,  true,  true,  false, false, Q8,  Q8,  FA_ON,  "1",     "1",     "false (off: test override", false },
        { "MTP draft, override with flag",            model_rocm.get(), true,  true,  true,  false, true,  Q8,  Q8,  FA_ON,  "1",     "1",     "false (off: test override", false },
        { "target, override without flag",            model_rocm.get(), true,  true,  true,  false, false, Q8,  Q8,  FA_ON,  nullptr, "1",     "true (forced: qwen4exp on gfx1103)", true },
        { "target, its ROCm device not gfx1103 (a gfx1103 in the process)", model_rocm.get(), false, true,  true,  false, false, Q8,  Q8,  FA_ON,  nullptr, nullptr, "false (not forced: qwen4exp with an attention layer not on a gfx1103 wave32 device)", false },
        { "target, layers on the CPU (a gfx1103 in the process)", model_cpu.get(),  true,  true,  true,  false, false, Q8,  Q8,  FA_ON,  nullptr, nullptr, "false (not forced: qwen4exp with an attention layer not on a gfx1103 wave32 device)", false },
        { "target, no offload_kqv",                   model_rocm.get(), true,  false, true,  false, false, Q8,  Q8,  FA_ON,  nullptr, nullptr, "false (not forced: qwen4exp with an attention layer not on a gfx1103 wave32 device)", false },
        { "target, no flash attention (F16 K and V)", model_rocm.get(), true,  true,  true,  false, false, F16, F16, FA_OFF, nullptr, nullptr, "false (not forced: qwen4exp with no flash attention)", false },
        { "target, an eval callback",                 model_rocm.get(), true,  true,  true,  true,  false, Q8,  Q8,  FA_ON,  nullptr, nullptr, "false (not forced: qwen4exp with an eval callback)", false },
        { "target, 2 KV streams",                     model_rocm.get(), true,  true,  false, false, false, Q8,  Q8,  FA_ON,  nullptr, nullptr, "false (not forced: qwen4exp with more than one KV stream)", false },
        { "target, Q8_0 K and F16 V",                 model_rocm.get(), true,  true,  true,  false, false, Q8,  F16, FA_ON,  nullptr, nullptr, "false (not forced: qwen4exp with K and V not both Q8_0 or both F16)", false },
        { "target, only the MTP block on ROCm",       model_mtp_rocm.get(), true, true, true, false, false, Q8,  Q8,  FA_ON,  nullptr, nullptr, "false (not forced: qwen4exp with an attention layer not on a gfx1103 wave32 device)", false },
        { "MTP draft, only the MTP block on ROCm",    model_mtp_rocm.get(), true, true, true, false, true,  Q8,  Q8,  FA_ON,  nullptr, nullptr, "true (forced: qwen4exp on gfx1103)", false },
        { "target, override 1 with flag 2",           model_rocm.get(), true,  true,  true,  false, false, Q8,  Q8,  FA_ON,  "2",     "1",     "true (forced: qwen4exp on gfx1103)", true },
        { "target, a ROCm registry without the device query", model_noproc.get(), true, true, true, false, false, Q8, Q8, FA_ON, nullptr, nullptr, "false (not forced: qwen4exp with an attention layer not on a gfx1103 wave32 device)", false },
        { "MTP draft, a ROCm registry without the device query", model_noproc.get(), true, true, true, false, true, Q8, Q8, FA_ON, nullptr, nullptr, "false (not forced: qwen4exp with an attention layer not on a gfx1103 wave32 device)", false },
        { "target, attention layers on the CPU and on a gfx1103 device", model_mixed.get(), true, true, true, false, false, Q8, Q8, FA_ON, nullptr, nullptr, "false (not forced: qwen4exp with an attention layer not on a gfx1103 wave32 device)", false },
        { "MTP draft of that model (nextn block on the gfx1103 device)", model_mixed.get(), true, true, true, false, true, Q8, Q8, FA_ON, nullptr, nullptr, "true (forced: qwen4exp on gfx1103)", false },
        { "target, attention layers on ROCm10 and ROCm1 (not gfx1103)", model_two.get(), false, true, true, false, false, Q8, Q8, FA_ON, nullptr, nullptr, "false (not forced: qwen4exp with an attention layer not on a gfx1103 wave32 device)", false },
        { "target, a build without the gfx1103 specialization", model_rocm.get(), true, true, true, false, false, Q8, Q8, FA_ON, nullptr, nullptr, "false (not forced: qwen4exp with a build that does not include the gfx1103 specialization)", false, true },
        { "MTP draft, a build without the gfx1103 specialization", model_rocm.get(), true, true, true, false, true, Q8, Q8, FA_ON, nullptr, nullptr, "false (not forced: qwen4exp with a build that does not include the gfx1103 specialization)", false, true },
    };
    for (const auto & c : fcases) {
        auto env = [](const char * name, const char * v) { if (v) { setenv(name, v, 1); } else { unsetenv(name); } };
        env("LLAMA_TEST_FLAG", c.flag);
        env("LLAMA_TEST_ONE_SEQ_OFF", c.off);
        auto make = [&](llama_context_type type, llama_context * other) {
            llama_context_params cp = llama_context_default_params();
            cp.n_ctx           = 256;
            cp.n_batch         = 64;
            cp.n_ubatch        = 64;
            cp.n_seq_max       = 2;
            cp.kv_unified      = c.unified;
            cp.n_threads       = 4;
            cp.n_threads_batch = 4;
            cp.flash_attn_type = c.fa;
            cp.type_k          = c.tk;
            cp.type_v          = c.tv;
            cp.offload_kqv     = c.offload_kqv;
            cp.cb_eval         = c.cb ? one_seq_eval_cb : nullptr;
            cp.ctx_type        = type;
            cp.ctx_other       = other;
            return llama_context_ptr(llama_init_from_model(c.model, cp));
        };
        // a gfx1103 device is in the process; the device of the layers answers for itself
        ggml_kperf_set_device_ok(true);
        g_fake_gfx1103 = c.gfx1103;
        g_fake_no_spec = c.no_spec;
        one_seq_log tlog;
        llama_log_set(one_seq_log_cb, &tlog);
        llama_context_ptr tgt = make(LLAMA_CONTEXT_TYPE_DEFAULT, nullptr);
        one_seq_log log = tlog;
        llama_context_ptr dft;
        if (c.mtp && tgt) {
            log = {};
            llama_log_set(one_seq_log_cb, &log);
            dft = make(LLAMA_CONTEXT_TYPE_MTP, tgt.get());
        }
        llama_log_set(nullptr, nullptr);
        ggml_kperf_set_device_ok(device_ok);
        g_fake_no_spec = false;
        const bool made = tgt && (!c.mtp || dft);
        // the mixed model: the witness line names the devices the decision saw, per role
        const char * want_devs = c.no_spec ? "attn_devs=ROCm0(no gfx1103 build) " : c.model == model_two.get() ? "attn_devs=ROCm10,ROCm1 " :
            c.model != model_mixed.get() ? nullptr : c.mtp ? "attn_devs=ROCm0(gfx1103) " : "attn_devs=CPU,ROCm0(gfx1103) ";
        const bool ok_w = want_devs == nullptr || log.witness.find(want_devs) != std::string::npos;
        const bool ok_c = made && log.why.rfind(c.why, 0) == 0 && log.ignored == c.ignored && ok_w;
        LOG("qwen4exp: one-seq split, %-40s: %s\"%s\", warning %d (expected %d)%s%s: %s\n", c.name, made ? "" : "NOT CREATED, ", log.why.c_str(),
            (int) log.ignored, (int) c.ignored, want_devs ? ", witness " : "", want_devs ? (ok_w ? want_devs : ("NOT the expected one: " + log.witness).c_str()) : "",
            ok_c ? "OK" : "FAIL");
        ok = ok && ok_c;
    }
    unsetenv("LLAMA_TEST_FLAG");
    unsetenv("LLAMA_TEST_ONE_SEQ_OFF");
    LOG("qwen4exp: one-seq split: %s\n", ok ? "OK" : "FAIL");
    return ok ? 0 : 1;
}
#endif

// --sched-check: a qwen4exp context under sched_invariant is made only in the configuration of the switch: each reason alone refuses
// it with exactly that reason, several reasons are all printed; another architecture is not checked. On a copy of the CPU device named
// "ROCm" with the gfx1103 flag (ggml_kperf_set_device_ok). The test arms (LLAMA_TEST_SCHED_ARM, only with LLAMA_TEST_FLAG=1):
// sched-only skips the device, flash attention, F16 target K/V and n_stream > 1 of 2 sequences in 2 streams only; observe skips an
// eval callback and a draft without mtpstore when the eval callback is its only reason; without the flag an arm is ignored (CPU only)
#ifndef _WIN32
struct sched_check_log {
    std::string line;    // "sched_invariant check = ..."
    std::string witness; // "LLAMA_CTX_WITNESS ..."
    bool        warn_ignored = false;
};

static void sched_check_log_cb(ggml_log_level level, const char * text, void * user_data) {
    GGML_UNUSED(level);
    auto * l = static_cast<sched_check_log *>(user_data);
    if (const char * p = strstr(text, "sched_invariant check = ")) {
        l->line = p + strlen("sched_invariant check = ");
        while (!l->line.empty() && l->line.back() == '\n') {
            l->line.pop_back();
        }
    }
    if (strstr(text, "LLAMA_TEST_SCHED_ARM") != nullptr && strstr(text, "ignored") != nullptr) {
        l->warn_ignored = true;
    }
    if (strncmp(text, "LLAMA_CTX_WITNESS ", 18) == 0) {
        l->witness = text;
        while (!l->witness.empty() && l->witness.back() == '\n') {
            l->witness.pop_back();
        }
    }
}

static int test_sched_check(const size_t seed, const float stdev) {
    bool ok = true;
    auto check = [&](bool cond, const std::string & what) {
        LOG("%s: %s\n", cond ? "OK  " : "FAIL", what.c_str());
        ok = ok && cond;
    };
    ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    ggml_backend_reg rocm_reg = {};
    rocm_reg.api_version    = GGML_BACKEND_API_VERSION;
    rocm_reg.iface.get_name = one_seq_reg_name;
    rocm_reg.iface.get_proc_address = one_seq_reg_proc;
    ggml_backend_device rocm_dev = { cpu_dev->iface, &rocm_reg, cpu_dev->context };
    rocm_dev.iface.get_name = one_seq_dev_name;

    tensor_data_params tensor_params = { seed, stdev };
    std::vector<gguf_context_ptr> ggufs;
    auto load = [&](llm_arch arch, ggml_backend_dev_t dev, uint32_t kpool) {
        ggufs.push_back(get_gguf_ctx(arch, moe_mandatory(arch), 0, arch == LLM_ARCH_QWEN4EXP ? 1 : 0));
        if (kpool > 0) {
            // the k-pool of qwen4exp is the compress ratio of its QSA layers (one for the whole model; it must divide the top-k)
            gguf_context * g = ggufs.back().get();
            const std::string key = llama_arch_kv_name(arch, LLM_KV_ATTENTION_COMPRESS_RATIOS);
            const int64_t id = gguf_find_key(g, key.c_str());
            GGML_ASSERT(id >= 0);
            const std::vector<uint32_t> ratios(gguf_get_arr_n(g, id), kpool);
            gguf_set_arr_data(g, key.c_str(), GGUF_TYPE_UINT32, ratios.data(), ratios.size());
            gguf_set_val_u32(g, llama_arch_kv_name(arch, LLM_KV_ATTENTION_INDEXER_TOP_K).c_str(), 64);
        }
        ggml_backend_dev_t devs[] = { dev, nullptr };
        llama_model_params mp = llama_model_default_params();
        mp.devices           = devs;
        mp.n_gpu_layers      = -1;
        mp.progress_callback = silent_model_load_progress;
        mp.load_mtp          = arch == LLM_ARCH_QWEN4EXP;
        llama_model_ptr m(llama_model_init_from_user(ggufs.back().get(), set_tensor_data, &tensor_params, mp));
        if (!m) {
            throw std::runtime_error("failed to create llama model");
        }
        return m;
    };
    const llama_model_ptr q4_rocm  = load(LLM_ARCH_QWEN4EXP, &rocm_dev, 0);
    const llama_model_ptr q4_cpu   = load(LLM_ARCH_QWEN4EXP, cpu_dev, 0);
    const llama_model_ptr q4_k8    = load(LLM_ARCH_QWEN4EXP, &rocm_dev, 8);
    ggml_backend_reg rocm_reg_noproc = rocm_reg;
    rocm_reg_noproc.iface.get_proc_address = nullptr;
    ggml_backend_device rocm_dev_noproc = rocm_dev;
    rocm_dev_noproc.reg = &rocm_reg_noproc;
    const llama_model_ptr q4_noproc = load(LLM_ARCH_QWEN4EXP, &rocm_dev_noproc, 0);
    const llama_model_ptr llama_m  = load(LLM_ARCH_LLAMA, cpu_dev, 0);
    const bool device_ok = ggml_kperf_device_ok();

    struct cfg_t {
        bool gfx1103 = true, unified = true, cb = false, mtp = false, embd = false, no_spec = false;
        uint32_t n_seq = 2;
        ggml_type tk = GGML_TYPE_Q8_0, tv = GGML_TYPE_Q8_0;
        llama_flash_attn_type fa = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        const char * flag = nullptr, * arm = nullptr, * off = nullptr; // LLAMA_TEST_FLAG, LLAMA_TEST_SCHED_ARM, LLAMA_TEST_ONE_SEQ_OFF
    };
    // creates the context (an MTP draft next to a target of the same model made under the base configuration); the check line of
    // the checked context, "" when it has none
    auto make = [&](const llama_model_ptr & model, const cfg_t & c, sched_check_log & log) {
        auto params = [&](const cfg_t & k, llama_context_type type, llama_context * other) {
            llama_context_params cp = llama_context_default_params();
            cp.n_ctx           = 256;
            cp.n_batch         = 64;
            cp.n_ubatch        = 64;
            cp.n_seq_max       = k.n_seq;
            cp.kv_unified      = k.unified;
            cp.n_threads       = 4;
            cp.n_threads_batch = 4;
            cp.flash_attn_type = k.fa;
            cp.type_k          = k.tk;
            cp.type_v          = k.tv;
            cp.cb_eval         = k.cb ? one_seq_eval_cb : nullptr;
            cp.embeddings      = k.embd;
            cp.ctx_type        = type;
            cp.ctx_other       = other;
            cp.sched_invariant = true;
            return cp;
        };
        auto env = [](const char * name, const char * v) { if (v) { setenv(name, v, 1); } else { unsetenv(name); } };
        // a gfx1103 device is in the process; the device of the layers answers for itself
        ggml_kperf_set_device_ok(true);
        g_fake_gfx1103 = c.gfx1103;
        g_fake_no_spec = c.no_spec;
        llama_context_ptr tgt;
        if (c.mtp) {
            env("LLAMA_TEST_FLAG", nullptr);
            env("LLAMA_TEST_SCHED_ARM", nullptr);
            sched_check_log tl;
            llama_log_set(sched_check_log_cb, &tl);
            tgt.reset(llama_init_from_model(model.get(), params(cfg_t{}, LLAMA_CONTEXT_TYPE_DEFAULT, nullptr)));
        }
        env("LLAMA_TEST_FLAG", c.flag);
        env("LLAMA_TEST_SCHED_ARM", c.arm);
        env("LLAMA_TEST_ONE_SEQ_OFF", c.off);
        log = {};
        llama_log_set(sched_check_log_cb, &log);
        llama_context_ptr ctx;
        if (!c.mtp || tgt) {
            ctx.reset(llama_init_from_model(model.get(), params(c, c.mtp ? LLAMA_CONTEXT_TYPE_MTP : LLAMA_CONTEXT_TYPE_DEFAULT, tgt.get())));
        }
        llama_log_set(nullptr, nullptr);
        g_fake_no_spec = false;
        ggml_kperf_set_device_ok(device_ok);
        unsetenv("LLAMA_TEST_FLAG");
        unsetenv("LLAMA_TEST_SCHED_ARM");
        unsetenv("LLAMA_TEST_ONE_SEQ_OFF");
        return ctx != nullptr;
    };
    // a case: the expected check line exactly ("refused (test arm none): ..." or "passed (test arm none)" ...); made = not refused
    auto run = [&](const char * name, const llama_model_ptr & model, const cfg_t & c, const std::string & want, bool want_warn = false) {
        sched_check_log log;
        const bool made = make(model, c, log);
        const bool want_made = want.rfind("passed", 0) == 0;
        check(made == want_made && log.line == want && log.warn_ignored == want_warn,
                std::string(name) + ": " + (made ? "made" : "refused") + ", \"" + log.line + "\"" + (log.warn_ignored ? ", arm ignored (warning)" : ""));
        return log.witness;
    };
    // the witness line of a context holds each of the fields
    auto has = [](const std::string & w, const std::vector<std::string> & fields) {
        return std::all_of(fields.begin(), fields.end(), [&](const std::string & f) { return w.find(f) != std::string::npos; });
    };
    const auto F16 = GGML_TYPE_F16, Q8 = GGML_TYPE_Q8_0;
    const auto FA_OFF = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    auto C = [](std::function<void(cfg_t &)> f) { cfg_t c; f(c); return c; };

    {
        const std::string w = run("target, the configuration of the switch",  q4_rocm, cfg_t{}, "passed (test arm none)");
        check(has(w, { "arch=qwen4exp ctx=target attn_devs=ROCm0(gfx1103) sched_invariant=1 ubatch_one_seq=1 (sched_invariant) override=off flash_attn=1", " test_flag=0 ",
                "u25=idle class=F cfg_u=none qsa_tok=on qsa_tok_body=on mode_force=off test_arm=none check=passed" }),
                "witness line of that target: " + w);
    }
    run("MTP draft, the configuration of the switch", q4_rocm, C([](cfg_t & c) { c.mtp = true; }), "passed (test arm none)");
    {
        const std::string w = run("target, its ROCm device not gfx1103 (a gfx1103 in the process)", q4_rocm, C([](cfg_t & c) { c.gfx1103 = false; }), "refused (test arm none): not gfx1103 / wave32");
        check(has(w, { "arch=qwen4exp ctx=target attn_devs=ROCm0 ", "cfg_u=an attention layer not on a gfx1103 wave32 device", "check=refused: not gfx1103 / wave32" }),
                "witness line of the refused target: " + w);
    }
    run("target, layers on the CPU (a gfx1103 in the process)", q4_cpu, cfg_t{}, "refused (test arm none): not gfx1103 / wave32");
    run("draft, no flash attention",    q4_rocm, C([&](cfg_t & c) { c.mtp = true; c.fa = FA_OFF; c.tk = c.tv = F16; }), "refused (test arm none): no flash attention");
    run("target, an eval callback",     q4_rocm, C([](cfg_t & c) { c.cb = true; }), "refused (test arm none): an eval callback");
    run("draft, an eval callback",      q4_rocm, C([](cfg_t & c) { c.mtp = true; c.cb = true; }), "refused (test arm none): an eval callback, a draft context without mtpstore");
    run("target, 2 KV streams",         q4_rocm, C([](cfg_t & c) { c.unified = false; }), "refused (test arm none): n_stream > 1");
    run("draft, Q8_0 K and F16 V",      q4_rocm, C([&](cfg_t & c) { c.mtp = true; c.tv = F16; }), "refused (test arm none): K/V types outside the supported set (both Q8_0 or both F16)");
    run("target, Q8_0 K and F16 V",     q4_rocm, C([&](cfg_t & c) { c.tv = F16; }), "refused (test arm none): K/V types outside the supported set (both Q8_0 or both F16), F16 target K/V");
    run("target, F16 K and V",          q4_rocm, C([&](cfg_t & c) { c.tk = c.tv = F16; }), "refused (test arm none): F16 target K/V");
    run("draft, F16 K and V",           q4_rocm, C([&](cfg_t & c) { c.mtp = true; c.tk = c.tv = F16; }), "passed (test arm none)");
    run("draft, embeddings (no mtpstore)", q4_rocm, C([](cfg_t & c) { c.mtp = true; c.embd = true; }), "refused (test arm none): a draft context without mtpstore");
    run("target, a k-pool of 8 cells",  q4_k8,   cfg_t{}, "refused (test arm none): kpool > 4");
    // the split override of the tests: a refusal comes before it, its witness line says override=off; applied, override=on
    {
        const std::string w = run("target, 2 KV streams, the split override with the flag", q4_rocm,
                C([](cfg_t & c) { c.unified = false; c.flag = "1"; c.off = "1"; }), "refused (test arm none): n_stream > 1");
        check(has(w, { " override=off ", "check=refused: n_stream > 1" }), "witness line of the target refused before the split override: " + w);
    }
    {
        const std::string w = run("target, the configuration of the switch, the split override with the flag", q4_rocm,
                C([](cfg_t & c) { c.flag = "1"; c.off = "1"; }), "passed (test arm none)");
        check(has(w, { "ubatch_one_seq=0 (off: test override LLAMA_TEST_ONE_SEQ_OFF) override=on ", "check=passed" }),
                "witness line of the target with the split override applied: " + w);
    }
    run("target, a ROCm registry without the device query", q4_noproc, cfg_t{}, "refused (test arm none): not gfx1103 / wave32");
    {
        const std::string w = run("target, a build without the gfx1103 specialization", q4_rocm, C([](cfg_t & c) { c.no_spec = true; }),
                "refused (test arm none): this build does not include the gfx1103 specialization");
        check(has(w, { "arch=qwen4exp ctx=target attn_devs=ROCm0(no gfx1103 build) ", "cfg_u=a build that does not include the gfx1103 specialization ",
                "check=refused: this build does not include the gfx1103 specialization" }), "witness line of that target: " + w);
    }
    run("target, not gfx1103, no flash attention, F16", q4_rocm, C([&](cfg_t & c) { c.gfx1103 = false; c.fa = FA_OFF; c.tk = c.tv = F16; }),
            "refused (test arm none): not gfx1103 / wave32, no flash attention, F16 target K/V");
    {
        sched_check_log log;
        llama_context_params cp = llama_context_default_params();
        cp.n_ctx = 256; cp.n_threads = 4; cp.n_threads_batch = 4; cp.sched_invariant = true;
        llama_log_set(sched_check_log_cb, &log);
        llama_context_ptr ctx(llama_init_from_model(llama_m.get(), cp));
        llama_log_set(nullptr, nullptr);
        check(ctx != nullptr && log.line.empty(), "llama under sched_invariant: made, not checked (scheduler invariance only)");
        check(has(log.witness, { "arch=llama ctx=target attn_devs=", " sched_invariant=1 ", "override=n/a", "class=n/a cfg_u=n/a qsa_tok=n/a qsa_tok_body=n/a mode_force=n/a test_arm=n/a check=n/a" }),
                "witness line of llama: the Qwen4-only fields n/a: " + log.witness);
    }
    // the scheduler-only arm: the CPU fixture (CPU device, F16 K / V of common)
    const auto CPU_F16 = [&](cfg_t & c) { c.gfx1103 = false; c.tk = c.tv = F16; c.flag = "1"; c.arm = "sched-only"; };
    {
        const std::string w = run("sched-only: CPU, F16, unified", q4_cpu, C(CPU_F16), "passed (test arm sched-only, skipped: not gfx1103 / wave32, F16 target K/V)");
        check(has(w, { " test_flag=1 ", "test_arm=sched-only check=passed" }), "witness line under the sched-only arm: " + w);
    }
    run("sched-only: CPU, F16, 2 sequences in 2 streams", q4_cpu, C([&](cfg_t & c) { CPU_F16(c); c.unified = false; }),
            "passed (test arm sched-only, skipped: not gfx1103 / wave32, n_stream > 1, F16 target K/V)");
    run("sched-only: CPU, F16, 3 sequences in 3 streams", q4_cpu, C([&](cfg_t & c) { CPU_F16(c); c.unified = false; c.n_seq = 3; }),
            "refused (test arm sched-only): n_stream > 1");
    run("no arm: CPU, F16, 2 sequences in 2 streams", q4_cpu, C([&](cfg_t & c) { CPU_F16(c); c.unified = false; c.flag = nullptr; c.arm = nullptr; }),
            "refused (test arm none): not gfx1103 / wave32, n_stream > 1, F16 target K/V");
    run("sched-only: CPU, F16, an eval callback",   q4_cpu, C([&](cfg_t & c) { CPU_F16(c); c.cb = true; }), "refused (test arm sched-only): an eval callback");
    run("sched-only: a k-pool of 8 cells",          q4_k8,  C([](cfg_t & c) { c.flag = "1"; c.arm = "sched-only"; }), "refused (test arm sched-only): kpool > 4");
    run("sched-only: CPU, no flash attention",      q4_cpu, C([&](cfg_t & c) { CPU_F16(c); c.fa = FA_OFF; }),
            "passed (test arm sched-only, skipped: not gfx1103 / wave32, no flash attention, F16 target K/V)");
    run("sched-only without the flag: CPU, F16",    q4_cpu, C([&](cfg_t & c) { CPU_F16(c); c.flag = nullptr; }),
            "refused (test arm none): not gfx1103 / wave32, F16 target K/V", true);
    // the observation arm
    run("observe: target, an eval callback",        q4_rocm, C([](cfg_t & c) { c.cb = true; c.flag = "1"; c.arm = "observe"; }), "passed (test arm observe, skipped: an eval callback)");
    run("observe: draft, an eval callback",         q4_rocm, C([](cfg_t & c) { c.mtp = true; c.cb = true; c.flag = "1"; c.arm = "observe"; }),
            "passed (test arm observe, skipped: an eval callback, a draft context without mtpstore)");
    run("observe: draft, an eval callback and embeddings", q4_rocm, C([](cfg_t & c) { c.mtp = true; c.cb = true; c.embd = true; c.flag = "1"; c.arm = "observe"; }),
            "refused (test arm observe): a draft context without mtpstore");
    run("observe: target, F16 K and V",             q4_rocm, C([&](cfg_t & c) { c.tk = c.tv = F16; c.flag = "1"; c.arm = "observe"; }), "refused (test arm observe): F16 target K/V");
    run("observe: CPU (not gfx1103)",               q4_cpu,  C([](cfg_t & c) { c.cb = true; c.flag = "1"; c.arm = "observe"; }), "refused (test arm observe): not gfx1103 / wave32");
    run("observe without the flag: an eval callback", q4_rocm, C([](cfg_t & c) { c.cb = true; c.arm = "observe"; }), "refused (test arm none): an eval callback", true);
    run("an unknown arm with the flag",             q4_rocm, C([](cfg_t & c) { c.cb = true; c.flag = "1"; c.arm = "all"; }), "refused (test arm none): an eval callback", true);
    GGML_UNUSED(Q8);

    LOG("qwen4exp: sched_invariant check: %s\n", ok ? "OK" : "FAIL");
    return ok ? 0 : 1;
}

// --qsa-tok-sched-only: under sched_invariant with the scheduler-only CPU fixture arm (LLAMA_TEST_FLAG=1, LLAMA_TEST_SCHED_ARM=sched-only)
// every qwen4exp ubatch runs class U with the one reason sched_only, also on a configuration that could run class F: the
// witness line and the route lines of the context say the same. A target on the "ROCm" copy of the CPU device that answers as gfx1103
// (Q8_0 K / V, flash attention, one stream) and a target in the CPU fixture configuration (F16 K / V, as test-server-sched) each decode
// one ubatch of 8 tokens under the arm. Without the arm, the control has class F at configuration time, but its CPU-backed
// device refuses the op at the ubatch probe (shape_guard, not sched_only). Read the route lines when the context ends.
struct sched_only_log {
    std::string witness;
    std::vector<std::string> route; // QWEN4_QSA_TOK_HIT / QWEN4_QSA_TOK_MISS lines
};

static void sched_only_log_cb(ggml_log_level level, const char * text, void * user_data) {
    auto * sl = (sched_only_log *) user_data;
    for (const char * tag : { "LLAMA_CTX_WITNESS ", "QWEN4_QSA_TOK_HIT ", "QWEN4_QSA_TOK_MISS " }) {
        const char * at = strstr(text, tag);
        if (at != nullptr) {
            const std::string line(at, strcspn(at, "\n"));
            if (tag[0] == 'L') {
                sl->witness = line;
            } else {
                sl->route.push_back(line);
            }
        }
    }
    if (level == GGML_LOG_LEVEL_ERROR) {
        fputs(text, stderr);
    }
}

static int test_qsa_tok_sched_only(const size_t seed, const float stdev) {
    ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    ggml_backend_reg rocm_reg = {};
    rocm_reg.api_version    = GGML_BACKEND_API_VERSION;
    rocm_reg.iface.get_name = one_seq_reg_name;
    rocm_reg.iface.get_proc_address = one_seq_reg_proc;
    ggml_backend_device rocm_dev = { cpu_dev->iface, &rocm_reg, cpu_dev->context };
    rocm_dev.iface.get_name = one_seq_dev_name;
    // The control probes the simulated GPU but executes on the CPU. qsa_tok has no CPU implementation.
    rocm_dev.iface.supports_op = [](ggml_backend_dev_t, const ggml_tensor * op) {
        return !ggml_qwen4_is_qsa_tok(op) && ggml_backend_dev_supports_op(ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU), op);
    };

    tensor_data_params tensor_params = { seed, stdev };
    std::vector<gguf_context_ptr> ggufs;
    auto load = [&](ggml_backend_dev_t dev) {
        ggufs.push_back(get_gguf_ctx(LLM_ARCH_QWEN4EXP, moe_mandatory(LLM_ARCH_QWEN4EXP), 0, 1));
        ggml_backend_dev_t devs[] = { dev, nullptr };
        llama_model_params mp = llama_model_default_params();
        mp.devices           = devs;
        mp.n_gpu_layers      = -1;
        mp.progress_callback = silent_model_load_progress;
        mp.load_mtp          = true; // the file has the MTP layer
        llama_model_ptr m(llama_model_init_from_user(ggufs.back().get(), set_tensor_data, &tensor_params, mp));
        if (!m) {
            throw std::runtime_error("failed to create llama model");
        }
        return m;
    };
    const llama_model_ptr q4_rocm = load(&rocm_dev);
    const llama_model_ptr q4_cpu  = load(cpu_dev);
    const bool device_ok = ggml_kperf_device_ok();
    const uint32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(q4_rocm.get()));
    const std::vector<llama_token> tokens = get_tokens(8, n_vocab, seed);
    static const char * const ids[] = { "device", "no_fa", "eval_cb", "n_stream", "kv_type", "kpool", "build", "f16_runs", "multi_seq",
                                        "shape_guard", "sched_only" };

    struct case_t { const char * name; const llama_model_ptr * model; bool arm; ggml_type kv; };
    const case_t cases[] = {
        { "gfx1103 configuration, sched-only arm",            &q4_rocm, true,  GGML_TYPE_Q8_0 },
        { "CPU fixture configuration (F16), sched-only arm",  &q4_cpu,  true,  GGML_TYPE_F16  },
        { "gfx1103 configuration without the arm (control)", &q4_rocm, false, GGML_TYPE_Q8_0 },
    };
    bool ok = true;
    for (const case_t & c : cases) {
        sched_only_log sl;
        setenv("LLAMA_TEST_FLAG", "1", 1);
        if (c.arm) {
            setenv("LLAMA_TEST_SCHED_ARM", "sched-only", 1);
        } else {
            unsetenv("LLAMA_TEST_SCHED_ARM");
        }
        ggml_kperf_set_device_ok(true);
        g_fake_gfx1103 = true;
        llama_log_set(sched_only_log_cb, &sl);
        int rc = -1;
        bool made = false;
        {
            llama_context_params cp = llama_context_default_params();
            cp.n_ctx           = 256;
            cp.n_batch         = 64;
            cp.n_ubatch        = 64;
            cp.n_seq_max       = 1;
            cp.kv_unified      = true;
            cp.n_threads       = 4;
            cp.n_threads_batch = 4;
            cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
            cp.type_k          = c.kv;
            cp.type_v          = c.kv;
            cp.sched_invariant = true;
            llama_context_ptr ctx(llama_init_from_model(c.model->get(), cp));
            made = ctx != nullptr;
            if (made) {
                common_batch batch(ctx.get());
                for (uint32_t i = 0; i < tokens.size(); i++) {
                    batch.add(tokens[i], (llama_pos) i, 0, i + 1 == tokens.size());
                }
                rc = llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get());
            }
        }
        llama_log_set(nullptr, nullptr);
        ggml_kperf_set_device_ok(device_ok);
        unsetenv("LLAMA_TEST_FLAG");
        unsetenv("LLAMA_TEST_SCHED_ARM");

        auto has = [&](const std::string & line) {
            return std::count(sl.route.begin(), sl.route.end(), line) == 1;
        };
        auto miss = [](const char * reason, int n) {
            return std::string("QWEN4_QSA_TOK_MISS ctx=target reason=") + reason + " count=" + std::to_string(n) + " inspected=1";
        };
        std::string bad;
        if (!made || rc != 0) {
            bad = std::string(made ? "decode rc " + std::to_string(rc) : "not made");
        } else {
            const char * expected_class = c.arm ? " class=U " : " class=F ";
            const char * expected_arm   = c.arm ? " test_arm=sched-only " : " test_arm=none ";
            const char * expected_miss  = c.arm ? "sched_only" : "shape_guard";
            if (sl.witness.find(expected_class) == std::string::npos || sl.witness.find(expected_arm) == std::string::npos ||
                    sl.witness.find(" check=passed") == std::string::npos) {
                bad = "witness: " + sl.witness;
            }
            std::vector<std::string> want = { "QWEN4_QSA_TOK_HIT ctx=target kind=target count=0 inspected=1", miss("all", 1), miss("u25", 0),
                                              miss("other", 1) };
            for (const char * id : ids) {
                want.push_back(miss(id, strcmp(id, expected_miss) == 0 ? 1 : 0));
            }
            for (const std::string & w : want) {
                if (!has(w)) {
                    bad += (bad.empty() ? "" : "; ") + std::string("no line '") + w + "'";
                }
            }
            if (sl.route.size() != want.size()) {
                bad += (bad.empty() ? "" : "; ") + std::to_string(sl.route.size()) + " route lines, want " + std::to_string(want.size());
            }
        }
        LOG("qwen4exp: qsa_tok sched-only, %s: %s%s\n", c.name, bad.empty() ? "OK" : "FAIL: ", bad.c_str());
        for (const std::string & l : sl.route) {
            LOG("    %s\n", l.c_str());
        }
        ok = ok && bad.empty();
    }
    LOG("qwen4exp: qsa_tok sched-only: %s\n", ok ? "OK" : "FAIL");
    return ok ? 0 : 1;
}
#endif

// --qsa-store-only-count: the STORE_ONLY witness of the MTP mirror graphs of qwen4exp, exact on the CPU. A target and an MTP draft context
// (flash attention, F16 K / V, one sequence, no eval callback, so qwen35moe.mtpstore is used) take three prompt chunks of 8, 5 and 1
// tokens: the target decodes each, the draft catches it up (common_speculative_process: one ubatch of the same tokens without outputs,
// a mirror graph). The count is predicted from the graph a mirror builds (qwen4exp.cpp, the store-only branch): one stored row per
// token for K and V (store_attn_kv; with flash attention V is not transposed) and for the indexer K (build_qsa_store), and the rows of
// the pooled-K scatter, n_new_g of llama-memory-hybrid-idx.cpp: the pools the ubatch completes (kpool 4), padded to min(T / 4 + 1,
// kpool_pad - 1, cells / 4). T 8 at positions 0..7 completes 2 pools, n_new_g 3: 27 rows; T 5 at 8..12 completes 1, n_new_g 2: 17
// rows; T 1 at 13 completes none, n_new_g 1: 4 rows. So the draft context prints stores 48 and attention nodes 0 in 3 mirror graphs,
// and its 3 staged ubatches all computed.
struct store_only_count_log {
    std::vector<std::string> lines; // QWEN4_QSA_STORE_ONLY and QWEN4_QSA_TOK_ATTEMPT lines
};

static void store_only_count_log_cb(ggml_log_level level, const char * text, void * user_data) {
    auto * sl = (store_only_count_log *) user_data;
    for (const char * tag : { "QWEN4_QSA_STORE_ONLY ", "QWEN4_QSA_TOK_ATTEMPT " }) {
        const char * at = strstr(text, tag);
        if (at != nullptr) {
            sl->lines.emplace_back(at, strcspn(at, "\n"));
        }
    }
    if (level == GGML_LOG_LEVEL_ERROR) {
        fputs(text, stderr);
    }
}

static int test_qsa_store_only_count(const size_t seed, const float stdev) {
    store_only_count_log sl;
    llama_log_set(store_only_count_log_cb, &sl);
    std::string bad;
    {
        gguf_context_ptr gguf_ctx = get_gguf_ctx(LLM_ARCH_QWEN4EXP, true, 0, 1);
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

        llama_context_params cparams = llama_context_default_params();
        cparams.n_ctx           = 256;
        cparams.n_batch         = 64;
        cparams.n_ubatch        = 64;
        cparams.n_seq_max       = 1;
        cparams.kv_unified      = true;
        cparams.n_threads       = 4;
        cparams.n_threads_batch = 4;
        cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        cparams.type_k          = GGML_TYPE_F16;
        cparams.type_v          = GGML_TYPE_F16;
        llama_context_ptr ctx_tgt(llama_init_from_model(model.get(), cparams));

        llama_context_params cparams_dft = cparams;
        cparams_dft.ctx_type              = LLAMA_CONTEXT_TYPE_MTP;
        cparams_dft.ctx_other             = ctx_tgt.get();
        cparams_dft.n_rs_seq              = 0;
        cparams_dft.n_outputs_max         = 1;
        cparams_dft.n_outputs_max_per_seq = 1;
        llama_context_ptr ctx_dft(llama_init_from_model(model.get(), cparams_dft));
        if (!ctx_tgt || !ctx_dft) {
            throw std::runtime_error("failed to create the llama contexts");
        }

        common_params_speculative sparams;
        sparams.types         = { COMMON_SPECULATIVE_TYPE_DRAFT_MTP };
        sparams.draft.n_max   = 3;
        sparams.draft.ctx_tgt = ctx_tgt.get();
        sparams.draft.ctx_dft = ctx_dft.get();
        common_speculative_ptr spec(common_speculative_init(sparams, 1));

        const std::vector<llama_token> tokens = get_tokens(14, n_vocab, seed);
        common_batch batch(ctx_tgt.get());
        uint32_t i_tok = 0;
        for (const uint32_t n : { 8u, 5u, 1u }) {
            batch.clear();
            for (uint32_t i = 0; i < n; i++, i_tok++) {
                batch.add(tokens[i_tok], (llama_pos) i_tok, 0, i + 1 == n);
            }
            if (llama_process(ctx_tgt.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0 || !common_speculative_process(spec.get(), batch)) {
                bad = "the chunk of " + std::to_string(n) + " tokens was not decoded";
                break;
            }
        }
    } // the contexts end here and print their lines
    llama_log_set(nullptr, nullptr);

    const std::vector<std::string> want = {
        "QWEN4_QSA_STORE_ONLY ctx=mtp what=stores count=48 inspected=3",
        "QWEN4_QSA_STORE_ONLY ctx=mtp what=attention_nodes count=0 inspected=3",
        "QWEN4_QSA_TOK_ATTEMPT ctx=mtp staged=3 computed=3 failed=0 zero_output=0 zero_output_f=0",
    };
    if (bad.empty()) {
        for (const std::string & w : want) {
            if (std::count(sl.lines.begin(), sl.lines.end(), w) != 1) {
                bad += (bad.empty() ? "" : "; ") + std::string("not exactly once: '") + w + "'";
            }
        }
        size_t n_so = 0;
        for (const std::string & l : sl.lines) {
            n_so += l.rfind("QWEN4_QSA_STORE_ONLY ", 0) == 0;
        }
        if (n_so != 2) {
            bad += (bad.empty() ? "" : "; ") + std::to_string(n_so) + " STORE_ONLY lines, want 2 (the draft context only)";
        }
    }
    for (const std::string & l : sl.lines) {
        LOG("    %s\n", l.c_str());
    }
    LOG("qwen4exp: qsa store-only count: %s%s\n", bad.empty() ? "OK" : "FAIL: ", bad.c_str());
    return bad.empty() ? 0 : 1;
}

// setenv / unsetenv in the parts of the tests that are compiled on Windows too (MSVC: _putenv_s, an empty value removes the variable)
static void test_set_env(const char * name, const char * value) {
#ifdef _WIN32
    _putenv_s(name, value ? value : "");
#else
    if (value) {
        setenv(name, value, 1);
    } else {
        unsetenv(name);
    }
#endif
}

// --one-owner: a qwen4exp context with sched_invariant refuses a call with a token of two sequences or with a position twice in a
// sequence (-1 with a log line) and leaves its memory as it was: the next call gives the logits of a context that never got the
// refused calls, in the unified layout and after a copy of a sequence to another KV stream. Without the switch qwen4exp still refuses
// the token of two sequences (its PLE n-gram input reads one sequence per token) but accepts a position twice; a fork (a copied prefix,
// then rows of one sequence each) is accepted with and without the switch; llama accepts the token of two sequences (CPU only)
struct one_owner_log {
    std::string errors;
};

static void one_owner_log_cb(ggml_log_level level, const char * text, void * user_data) {
    if (level == GGML_LOG_LEVEL_ERROR) {
        static_cast<one_owner_log *>(user_data)->errors += text;
    }
}

static int test_one_owner(const size_t seed, const float stdev) {
    bool ok = true;
    auto check = [&](bool cond, const std::string & what) {
        LOG("%s: %s\n", cond ? "OK  " : "FAIL", what.c_str());
        ok = ok && cond;
    };
    ggml_backend_dev_t no_devs[] = { nullptr };
    tensor_data_params tensor_params = { seed, stdev };
    auto load = [&](llm_arch arch, gguf_context_ptr & g) {
        g = get_gguf_ctx(arch, moe_mandatory(arch));
        llama_model_params mparams = llama_model_default_params();
        mparams.devices           = no_devs;
        mparams.progress_callback = silent_model_load_progress;
        llama_model_ptr m(llama_model_init_from_user(g.get(), set_tensor_data, &tensor_params, mparams));
        if (!m) {
            throw std::runtime_error("failed to create llama model");
        }
        return m;
    };
    gguf_context_ptr g_q4, g_llama;
    llama_model_ptr model = load(LLM_ARCH_QWEN4EXP, g_q4);
    llama_model_ptr model_llama = load(LLM_ARCH_LLAMA, g_llama);
    const uint32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));
    const std::vector<llama_token> tok = get_tokens(32, n_vocab, seed);

    struct row_t {
        std::vector<llama_seq_id> seqs;
        llama_pos pos;
    };
    auto make_ctx = [&](llama_model * m, bool sched_inv, bool unified) {
        llama_context_params cparams = llama_context_default_params();
        cparams.n_ctx           = 256;
        cparams.n_batch         = 64;
        cparams.n_ubatch        = 64;
        cparams.n_seq_max       = 2;
        cparams.kv_unified      = unified;
        cparams.n_threads       = 4;
        cparams.n_threads_batch = 4;
        cparams.sched_invariant = sched_inv;
        llama_context_ptr ctx(llama_init_from_model(m, cparams));
        if (!ctx) {
            throw std::runtime_error("failed to create the llama context");
        }
        return ctx;
    };
    // the rc of a call, its error lines and the logits of its rows (all are outputs)
    auto decode = [&](llama_context * ctx, const std::vector<row_t> & rows, std::string * errors, std::vector<std::vector<float>> * logits) {
        common_batch batch(ctx);
        for (const auto & r : rows) {
            batch.add(tok[r.pos % 32], r.pos, r.seqs, true);
        }
        one_owner_log log;
        llama_log_set(one_owner_log_cb, &log);
        const int rc = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        llama_log_set(nullptr, nullptr);
        if (errors) {
            *errors = log.errors;
        }
        if (logits && rc == 0) {
            for (size_t i = 0; i < rows.size(); i++) {
                const float * l = llama_get_logits_ith(ctx, (int32_t) i);
                if (l == nullptr) {
                    // missing evidence: the caller's row count no longer matches
                    printf("one-owner: no logits for row %zu\n", i);
                    break;
                }
                logits->emplace_back(l, l + n_vocab);
            }
        }
        return rc;
    };
    // the rows as float bits (the sign of zero counts)
    auto same_bits = [](const std::vector<std::vector<float>> & a, const std::vector<std::vector<float>> & b) {
        if (a.size() != b.size()) {
            return false;
        }
        for (size_t i = 0; i < a.size(); i++) {
            if (a[i].size() != b[i].size() || memcmp(a[i].data(), b[i].data(), a[i].size() * sizeof(float)) != 0) {
                return false;
            }
        }
        return true;
    };
    // control of the compare: -0 and +0 differ (operator== takes them as equal), a missing row is a difference
    check(!same_bits({ { 0.0f } }, { { -0.0f } }) && std::vector<float>({ 0.0f }) == std::vector<float>({ -0.0f }) && !same_bits({ { 1.0f } }, {}),
            "one-owner: the row compare tells -0 from +0 (operator== does not) and a missing row from a present one");
    auto prefix = [&](llama_context * ctx, llama_seq_id s) {
        std::vector<row_t> rows;
        for (llama_pos p = 0; p < 8; p++) {
            rows.push_back({ { s }, p });
        }
        if (decode(ctx, rows, nullptr, nullptr) != 0) {
            throw std::runtime_error("prefix decode failed");
        }
    };
    auto positions = [&](llama_context * ctx) {
        llama_memory_t mem = llama_get_memory(ctx);
        return std::vector<llama_pos>{ llama_memory_seq_pos_min(mem, 0), llama_memory_seq_pos_max(mem, 0), llama_memory_seq_pos_min(mem, 1),
                                       llama_memory_seq_pos_max(mem, 1) };
    };

    const std::vector<std::pair<std::string, std::vector<row_t>>> refused = {
        { "a token of seq 0 and 1",                  { { { 0, 1 }, 8 } } },
        { "seq 0 at position 8 twice",               { { { 0 }, 8 }, { { 0 }, 8 } } },
        { "seq 0 at position 8 next to a token of seq 0 and 1", { { { 0 }, 8 }, { { 0, 1 }, 9 } } },
        { "seq 0 at positions 9, 8 (decreasing)",    { { { 0 }, 9 }, { { 0 }, 8 } } },
    };
    const char * reason[] = { "belongs to 2 sequences", "has position 8 twice", "belongs to 2 sequences", "positions are decreasing" };
    const std::vector<row_t> next = { { { 0 }, 8 }, { { 1 }, 8 } };
    // the CPU contexts of qwen4exp under sched_invariant: the scheduler-only test arm (one KV stream, or one per sequence of 2)
    test_set_env("LLAMA_TEST_FLAG", "1");
    test_set_env("LLAMA_TEST_SCHED_ARM", "sched-only");

    for (const bool unified : { true, false }) {
        const char * layout = unified ? "unified" : "2 streams, after a copy of seq 0 to seq 1";
        llama_context_ptr ctx = make_ctx(model.get(), true, unified);
        llama_context_ptr ref = make_ctx(model.get(), true, unified);
        for (llama_context * c : { ctx.get(), ref.get() }) {
            prefix(c, 0);
            if (unified) {
                prefix(c, 1);
            } else {
                llama_memory_seq_cp(llama_get_memory(c), 0, 1, -1, -1);
            }
        }
        const std::vector<llama_pos> pos0 = positions(ctx.get());
        for (size_t k = 0; k < refused.size(); k++) {
            std::string err;
            const int rc = decode(ctx.get(), refused[k].second, &err, nullptr);
            check(rc == -1 && err.find(reason[k]) != std::string::npos && positions(ctx.get()) == pos0,
                    std::string(layout) + ": " + refused[k].first + ": refused (rc " + std::to_string(rc) + ", \"" + reason[k] + "\"), memory positions unchanged");
        }
        std::vector<std::vector<float>> l_ctx, l_ref;
        const int rc1 = decode(ctx.get(), next, nullptr, &l_ctx);
        const int rc2 = decode(ref.get(), next, nullptr, &l_ref);
        check(rc1 == 0 && rc2 == 0 && l_ctx.size() == 2 && same_bits(l_ctx, l_ref) && positions(ctx.get()) == positions(ref.get()),
                std::string(layout) + ": the next call after the refused ones gives the logits and positions of a context without them");
    }
    {
        // qwen4exp without the switch: the token of two sequences is refused (memory unchanged), a position twice is accepted
        llama_context_ptr ctx = make_ctx(model.get(), false, true);
        llama_context_ptr ref = make_ctx(model.get(), false, true);
        for (llama_context * c : { ctx.get(), ref.get() }) {
            prefix(c, 0);
            llama_memory_seq_cp(llama_get_memory(c), 0, 1, -1, -1);
        }
        const std::vector<llama_pos> pos0 = positions(ctx.get());
        std::string err;
        const int rc = decode(ctx.get(), refused[0].second, &err, nullptr);
        check(rc == -1 && err.find(reason[0]) != std::string::npos && positions(ctx.get()) == pos0,
                "qwen4exp without sched_invariant: a token of seq 0 and 1 is refused (rc " + std::to_string(rc) + "), memory positions unchanged");
        // a fork: the prefix of seq 0 copied to seq 1, then a row of each sequence
        std::vector<std::vector<float>> l_ctx, l_ref;
        const int rc1 = decode(ctx.get(), next, nullptr, &l_ctx);
        const int rc2 = decode(ref.get(), next, nullptr, &l_ref);
        check(rc1 == 0 && rc2 == 0 && l_ctx.size() == 2 && same_bits(l_ctx, l_ref),
                "qwen4exp without sched_invariant: a fork (copied prefix, then a row of each sequence) is accepted, the logits of a context without the refused call");
        std::string err2;
        const int rc3 = decode(ctx.get(), { { { 0 }, 9 }, { { 0 }, 9 } }, &err2, nullptr);
        check(rc3 == 0, "qwen4exp without sched_invariant: seq 0 at position 9 twice is accepted (rc " + std::to_string(rc3) + ")");
    }
    {
        // a fork under the switch, after a refused call, against a context that never got the refused call
        llama_context_ptr ctx = make_ctx(model.get(), true, true);
        llama_context_ptr ref = make_ctx(model.get(), true, true);
        for (llama_context * c : { ctx.get(), ref.get() }) {
            prefix(c, 0);
            llama_memory_seq_cp(llama_get_memory(c), 0, 1, -1, -1);
        }
        const int rc0 = decode(ctx.get(), refused[0].second, nullptr, nullptr);
        std::vector<std::vector<float>> l_ctx, l_ref;
        const int rc1 = decode(ctx.get(), next, nullptr, &l_ctx);
        const int rc2 = decode(ref.get(), next, nullptr, &l_ref);
        check(rc0 == -1 && rc1 == 0 && rc2 == 0 && l_ctx.size() == 2 && same_bits(l_ctx, l_ref),
                "qwen4exp with sched_invariant: a fork (copied prefix, then a row of each sequence) after a refused call is accepted, the logits of a context without the refused call");
    }
    for (const bool sched_inv : { true, false }) {
        // llama: the token of two sequences is accepted, with and without the switch
        llama_context_ptr ctx = make_ctx(model_llama.get(), sched_inv, true);
        prefix(ctx.get(), 0);
        llama_memory_seq_cp(llama_get_memory(ctx.get()), 0, 1, -1, -1);
        std::string err;
        const int rc = decode(ctx.get(), refused[0].second, &err, nullptr);
        check(rc == 0, std::string("llama ") + (sched_inv ? "with" : "without") + " sched_invariant: a token of seq 0 and 1 is accepted (rc " + std::to_string(rc) + ")");
    }
    test_set_env("LLAMA_TEST_FLAG", nullptr);
    test_set_env("LLAMA_TEST_SCHED_ARM", nullptr);
    LOG("qwen4exp: one owner per token: %s\n", ok ? "OK" : "FAIL");
    return ok ? 0 : 1;
}

// qwen4exp score checks: a visible non-finite indexer score fails the decode call (rc -3, no logits) and removes the sequences of
// that call from the memory; a later call does not fail because of it, and another sequence then gives the logits of the same
// history without the fault, bit for bit (CPU). The fault: after a first prompt piece of sequence 0, one element of the pooled key of
// each row it wrote in the indexer cache is set to +inf, so the next piece (above the top-k budget of 16 pools of 4 cells: scored)
// sees +inf scores for the old pools wherever a head of its query is positive there; the cache rows are then restored.
// The owners and counts of a call are its own: two calls refused before they run (an empty batch, a token at a position its sequence
// already holds) after a failed call return their own -1 and change no sequence and no count, against the same run without them; a
// call whose first ubatch scores the fault and whose second ubatch is aborted fails as a whole (-3, not the 2 of the abort) and
// removes its sequence; a call with the fault in its first ubatch and an exception in its second removes its sequence before the
// exception goes on to the caller, and a sequence outside the call keeps its state.
struct qsa_checks_log {
    std::vector<std::string> all;   // every QWEN4_QSA_SCORE_CHECKS line of the run
    std::vector<std::string> lines; // QWEN4_QSA_SCORE_CHECKS lines
    std::vector<std::string> fails; // the decode error lines of a failed call
    std::vector<std::string> other; // the other error lines of the score checks (none expected)
};

static void qsa_checks_log_cb(ggml_log_level level, const char * text, void * user_data) {
    auto * cl = (qsa_checks_log *) user_data;
    if (strstr(text, "QWEN4_QSA_SCORE_CHECKS ") != nullptr) {
        cl->lines.emplace_back(text, strcspn(text, "\n"));
        cl->all.emplace_back(text, strcspn(text, "\n"));
    }
    if (strstr(text, "visible non-finite indexer scores in this call") != nullptr) {
        cl->fails.emplace_back(text, strcspn(text, "\n"));
    }
    if (strstr(text, "outside a decode call") != nullptr || strstr(text, "submitted no graph") != nullptr ||
            strstr(text, "fault counters") != nullptr || strstr(text, "could not be removed from the memory") != nullptr ||
            strstr(text, "the context is unusable") != nullptr) {
        cl->other.emplace_back(text, strcspn(text, "\n"));
    }
    if (level == GGML_LOG_LEVEL_ERROR) {
        fputs(text, stderr);
    }
}

// the eval callback of the arms 3 to 5: it counts the NaN scores of every indexer node (the selection that reads them has no order for
// a NaN before Stage S), and in the abort arm, while armed, the second indexer node of the call (the one of its second ubatch) sets
// stop: the abort callback then stops that ubatch before its indexer runs. With sel (throw2) it also reads every indexer output in the
// domain of the CPU op: a masked score (mask entry -inf) must have the bits of -inf; the visible ones are counted as the score checks do
struct qsa_checks_eval {
    int  stop_at   = 0; // 0: no abort
    int  throw_at  = 0; // 0: no exception
    bool armed     = false;
    int  n_indexer = 0; // indexer nodes of the armed call
    bool stop      = false;
    int  n_stopped = 0; // times the abort callback returned true
    int64_t n_nan  = 0;
    bool    sel              = false;
    int64_t sel_nodes        = 0;
    int64_t sel_shape        = 0; // outputs not read (not in host memory, other types)
    int64_t sel_masked       = 0;
    int64_t sel_masked_inf_k = 0; // masked scores at a pooled key that holds an inf
    int64_t sel_bad_bits     = 0; // masked scores whose bits are not those of -inf
    int64_t sel_vis          = 0;
    int64_t sel_vis_bad      = 0; // visible scores with all exponent bits set
};

static void qsa_checks_sel_read(const ggml_tensor * t, qsa_checks_eval & ev) {
    const ggml_tensor * q = t->src[0];
    const ggml_tensor * k = t->src[1];
    const ggml_tensor * m = t->src[3];
    ev.sel_nodes++;
    if (t->type != GGML_TYPE_F32 || m->type != GGML_TYPE_F16 || (k->type != GGML_TYPE_F16 && k->type != GGML_TYPE_F32) ||
            !ggml_backend_buffer_is_host(t->buffer) || !ggml_backend_buffer_is_host(k->buffer) || !ggml_backend_buffer_is_host(m->buffer)) {
        ev.sel_shape++;
        return;
    }
    const int64_t n_embd = q->ne[0];
    const int64_t n_tok  = q->ne[2];
    const int64_t n_kv   = k->ne[2];
    for (int64_t s = 0; s < q->ne[3]; s++) {
        std::vector<bool> inf_k(n_kv, false);
        for (int64_t ik = 0; ik < n_kv; ik++) {
            const char * row = (const char *) k->data + ik*k->nb[2] + s*k->nb[3];
            for (int64_t e = 0; e < n_embd && !inf_k[ik]; e++) {
                const float v = k->type == GGML_TYPE_F16 ? ggml_fp16_to_fp32(((const ggml_fp16_t *) row)[e]) : ((const float *) row)[e];
                inf_k[ik] = std::isinf(v);
            }
        }
        for (int64_t i = 0; i < n_tok; i++) {
            const auto * m_row = (const ggml_fp16_t *) ((const char *) m->data + i*m->nb[1] + (s % m->ne[3])*m->nb[3]);
            const auto * d_row = (const float *) ((const char *) t->data + i*t->nb[1] + s*t->nb[3]);
            for (int64_t ik = 0; ik < n_kv; ik++) {
                uint32_t bits;
                memcpy(&bits, &d_row[ik], sizeof(bits));
                if (ggml_fp16_to_fp32(m_row[ik]) == -INFINITY) {
                    ev.sel_masked++;
                    ev.sel_masked_inf_k += inf_k[ik];
                    ev.sel_bad_bits += bits != 0xff800000u;
                } else {
                    ev.sel_vis++;
                    ev.sel_vis_bad += (bits & 0x7f800000u) == 0x7f800000u;
                }
            }
        }
    }
}

static bool qsa_checks_eval_cb(ggml_tensor * t, bool ask, void * user_data) {
    auto * ev = (qsa_checks_eval *) user_data;
    if (t->op != GGML_OP_LIGHTNING_INDEXER) {
        return !ask;
    }
    if (ask) {
        if (ev->armed) {
            ev->n_indexer++;
            ev->stop = ev->stop || ev->n_indexer == ev->stop_at;
            if (ev->n_indexer == ev->throw_at) {
                throw std::runtime_error("qsa-checks: an exception before the indexer of the second ubatch");
            }
        }
        return true;
    }
    for (int64_t i = 0; i < ggml_nelements(t); ++i) {
        uint32_t bits;
        memcpy(&bits, (const float *) t->data + i, sizeof(bits));
        ev->n_nan += (bits & 0x7fffffffu) > 0x7f800000u;
    }
    if (ev->sel) {
        qsa_checks_sel_read(t, *ev);
    }
    return true;
}

static bool qsa_checks_abort_cb(void * user_data) {
    auto * ev = (qsa_checks_eval *) user_data;
    if (!ev->stop) {
        return false;
    }
    ev->stop = false;
    ev->n_stopped++;
    return true;
}

static int test_qsa_checks(const size_t seed, const float stdev) {
    qsa_checks_log cl;
    llama_log_set(qsa_checks_log_cb, &cl);

    int n_checks = 0;
    int n_failed = 0;
    auto check = [&](bool ok, const std::string & what) {
        n_checks++;
        n_failed += ok ? 0 : 1;
        LOG("%s %s\n", ok ? "PASS" : "FAIL", what.c_str());
    };

    gguf_context_ptr gguf_ctx = get_gguf_ctx(LLM_ARCH_QWEN4EXP, true);
    gguf_set_val_u32(gguf_ctx.get(), llama_arch_kv_name(LLM_ARCH_QWEN4EXP, LLM_KV_ATTENTION_INDEXER_TOP_K).c_str(), 64);
    llama_model_ptr model = get_model(gguf_ctx.get(), nullptr, seed, stdev, {});
    const uint32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));
    const std::vector<llama_token> tokens = get_tokens(1024, n_vocab, seed);

    const uint32_t n_ub  = 64;
    const uint32_t n_one = 4;

    // the counts of the QWEN4_QSA_SCORE_CHECKS lines a context printed when it was freed
    auto sum_lines = [&](int64_t & vis, int64_t & bad) {
        vis = 0;
        bad = 0;
        for (const auto & l : cl.lines) {
            const char * v = strstr(l.c_str(), " visible=");
            const char * b = strstr(l.c_str(), " nonfinite=");
            if (v && b) {
                vis += strtoll(v + 9, nullptr, 10);
                bad += strtoll(b + 11, nullptr, 10);
            }
        }
        return !cl.lines.empty();
    };

    // arm: 0 reference (piece 1 of sequence 0, which is then removed, then sequence 1), 1 fault (piece 2 of sequence 0 on the poisoned
    // cache, then the same sequence 1), 2 clean (pieces 1 and 2 of sequence 0), 3 refused (as 1, with the two refused calls after the
    // first piece of sequence 1), 4 as 3 without the refused calls, 5 abort (pieces 2 and 3 of sequence 0 in one call on the poisoned
    // cache, its second ubatch aborted, then a first piece of sequence 1); returns the logits of sequence 1
    struct arm_out {
        std::vector<int>   rc;
        std::vector<float> logits;
        bool  no_logits_after_fail = false;
        llama_pos pos_max_0 = -2;
        llama_pos pos_max_1 = -2; // arms 3, 4: sequence 1 before its second piece
        int64_t n_poisoned = 0; // rows
        qsa_checks_eval ev;
    };
    auto run = [&](int arm) {
        arm_out out;
        qsa_checks_eval ev;
        ev.stop_at = arm == 5 ? 2 : 0;
        llama_context_params cparams = llama_context_default_params();
        cparams.n_ctx           = 1024;
        cparams.n_batch         = arm == 5 ? 2*n_ub : n_ub;
        cparams.n_ubatch        = n_ub;
        if (arm >= 3) {
            cparams.cb_eval             = qsa_checks_eval_cb;
            cparams.cb_eval_user_data   = &ev;
            cparams.abort_callback      = qsa_checks_abort_cb;
            cparams.abort_callback_data = &ev;
        }
        cparams.n_seq_max       = 2;
        cparams.kv_unified      = true;
        cparams.n_threads       = 4;
        cparams.n_threads_batch = 4;
        cparams.type_k          = GGML_TYPE_F16;
        llama_context_ptr ctx(llama_init_from_model(model.get(), cparams));
        if (!ctx) {
            throw std::runtime_error("failed to create the llama context");
        }
        common_batch batch(ctx.get());
        auto decode = [&](llama_seq_id s, size_t i_tok, uint32_t n, llama_pos pos0) {
            batch.clear();
            for (uint32_t i = 0; i < n; i++) {
                batch.add(tokens[i_tok + i], pos0 + (llama_pos) i, s, i + 1 == n);
            }
            const int rc = llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get());
            out.rc.push_back(rc);
            return rc;
        };
        llama_memory_t mem = llama_get_memory(ctx.get());
        decode(0, 0, n_ub, 0);
        if (arm == 0) {
            llama_memory_seq_rm(mem, 0, -1, -1);
        } else {
            // the pooled half of the rows the first piece wrote (the cache starts as zeros: their key half is not all zero): the saved
            // bytes, then +inf in element 0. Only those rows: a pooled half of another row read as a masked column (the padded columns
            // read a cell of the ubatch) would give +inf + -inf = NaN
            std::vector<std::pair<ggml_tensor *, std::vector<uint8_t>>> saved;
            if (arm != 2) {
                for (ggml_tensor * t : llama_memory_get_tensors(mem)) {
                    if (strncmp(t->name, "cache_idx_k_l", 13) != 0) {
                        continue;
                    }
                    if (t->type != GGML_TYPE_F16 || t->ne[0] % 2 != 0) {
                        LOG("qwen4exp: score checks: %s is %s with rows of %" PRId64 ", not F16 key | pooled key\n", t->name, ggml_type_name(t->type), t->ne[0]);
                        saved.clear();
                        break;
                    }
                    saved.emplace_back(t, std::vector<uint8_t>(ggml_nbytes(t)));
                    ggml_backend_tensor_get(t, saved.back().second.data(), 0, ggml_nbytes(t));
                    std::vector<uint8_t> bad = saved.back().second;
                    const ggml_fp16_t inf = ggml_fp32_to_fp16(INFINITY);
                    const size_t      n_k = (t->ne[0]/2)*sizeof(ggml_fp16_t);
                    for (int64_t r = 0; r < ggml_nrows(t); r++) {
                        const uint8_t * row = bad.data() + r*t->nb[1];
                        if (std::any_of(row, row + n_k, [](uint8_t b) { return b != 0; })) {
                            memcpy(bad.data() + r*t->nb[1] + n_k, &inf, sizeof(inf));
                            out.n_poisoned++;
                        }
                    }
                    ggml_backend_tensor_set(t, bad.data(), 0, bad.size());
                }
            }
            ev.armed = arm == 5;
            const int rc = decode(0, n_ub, arm == 5 ? 2*n_ub : n_ub, (llama_pos) n_ub);
            ev.armed = false;
            if (arm != 2) {
                out.no_logits_after_fail = rc != 0 && ctx->get_n_outputs() == 0;
                out.pos_max_0 = llama_memory_seq_pos_max(mem, 0);
                for (auto & [t, data] : saved) {
                    ggml_backend_tensor_set(t, data.data(), 0, data.size());
                }
            }
        }
        if (arm == 5) {
            decode(1, 512, n_ub, 0);
        } else if (arm != 2) {
            // sequence 1: two prompt pieces (the second one scored), then single tokens; the logits of the last token of each call
            const size_t t0 = 512;
            for (uint32_t i = 0; i < 2*n_ub; i += n_ub) {
                if (i > 0 && arm == 3) {
                    // refused before they run: an empty batch, and a token of sequence 1 at a position it already holds
                    batch.clear();
                    out.rc.push_back(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()));
                    batch.clear();
                    batch.add(tokens[t0 + i], 10, 1, true);
                    out.rc.push_back(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()));
                }
                if (i > 0) {
                    out.pos_max_1 = llama_memory_seq_pos_max(mem, 1);
                }
                decode(1, t0 + i, n_ub, (llama_pos) i);
                const float * lg = llama_get_logits_ith(ctx.get(), -1);
                out.logits.insert(out.logits.end(), lg ? lg : nullptr, lg ? lg + n_vocab : nullptr);
            }
            for (uint32_t i = 0; i < n_one; i++) {
                decode(1, t0 + 2*n_ub + i, 1, (llama_pos) (2*n_ub + i));
                const float * lg = llama_get_logits_ith(ctx.get(), -1);
                out.logits.insert(out.logits.end(), lg ? lg : nullptr, lg ? lg + n_vocab : nullptr);
            }
        }
        cl.lines.clear();
        ctx.reset();
        out.ev = ev;
        return out;
    };

    int64_t vis = 0;
    int64_t bad = 0;

    cl.fails.clear();
    const arm_out ref = run(0);
    bool have = sum_lines(vis, bad);
    check(std::all_of(ref.rc.begin(), ref.rc.end(), [](int rc) { return rc == 0; }), "reference: every call returns 0");
    check(have && vis > 0 && bad == 0 && cl.fails.empty(), "reference: score check lines, visible " + std::to_string(vis) + " > 0, non-finite " +
        std::to_string(bad) + " = 0");
    check(ref.logits.size() == (size_t) (2 + n_one)*n_vocab, "reference: logits of sequence 1 (" + std::to_string(ref.logits.size()) + ")");

    cl.fails.clear();
    const arm_out clean = run(2);
    have = sum_lines(vis, bad);
    check(clean.rc.size() == 2 && clean.rc[0] == 0 && clean.rc[1] == 0, "clean: both pieces of sequence 0 return 0");
    check(have && vis > 0 && bad == 0 && cl.fails.empty(), "clean: visible " + std::to_string(vis) + " > 0, non-finite " + std::to_string(bad) + " = 0");

    cl.fails.clear();
    const arm_out fault = run(1);
    const std::vector<std::string> fails = cl.fails;
    have = sum_lines(vis, bad);
    check(fault.n_poisoned == n_ub, "fault: the pooled keys of the " + std::to_string(fault.n_poisoned) +
        " rows the first piece wrote in the F16 indexer caches are set to +inf");
    check(fault.rc.size() == 2 + 2 + n_one && fault.rc[0] == 0 && fault.rc[1] == -3, "fault: piece 1 returns 0, the scored piece 2 returns -3 (" +
        std::to_string(fault.rc.size() > 1 ? fault.rc[1] : 99) + ")");
    int64_t n_line = -1;
    if (fails.size() == 1) {
        const char * p = strstr(fails[0].c_str(), "decode: ");
        n_line = p ? strtoll(p + 8, nullptr, 10) : -1;
    }
    check(fails.size() == 1 && n_line > 0 && n_line == bad, "fault: one error line for the failed call, its " + std::to_string(n_line) +
        " non-finite scores are all the context counted (" + std::to_string(bad) + "), visible " + std::to_string(vis));
    check(fault.no_logits_after_fail, "fault: the failed call has no output rows (n_outputs 0)");
    check(fault.pos_max_0 == -1, "fault: sequence 0 is removed from the memory (pos max " + std::to_string(fault.pos_max_0) + ")");
    check(std::all_of(fault.rc.begin() + 2, fault.rc.end(), [](int rc) { return rc == 0; }), "fault: the later calls of sequence 1 return 0");
    size_t n_diff = 0;
    for (size_t i = 0; i < ref.logits.size() && i < fault.logits.size(); i++) {
        n_diff += memcmp(&ref.logits[i], &fault.logits[i], sizeof(float)) != 0;
    }
    check(fault.logits.size() == ref.logits.size() && n_diff == 0, "fault: sequence 1 gives the logits of the reference bit for bit (" +
        std::to_string(n_diff) + " of " + std::to_string(ref.logits.size()) + " differ)");

    auto rc_str = [](const std::vector<int> & rc) {
        std::string s;
        for (int r : rc) {
            s += (s.empty() ? "" : " ") + std::to_string(r);
        }
        return s;
    };
    auto fail_n = [](const std::vector<std::string> & f) -> int64_t {
        const char * p = f.size() == 1 ? strstr(f[0].c_str(), "decode: ") : nullptr;
        return p ? strtoll(p + 8, nullptr, 10) : -1;
    };

    // the refused calls: the run with them against the same run without them
    cl.fails.clear();
    cl.other.clear();
    const arm_out twin = run(4);
    const std::vector<std::string> lines_twin = cl.lines;
    check(twin.rc == std::vector<int>({ 0, -3, 0, 0, 0, 0, 0, 0 }) && cl.fails.size() == 1 && cl.other.empty(),
        "twin: the faulty piece of sequence 0 returns -3 with one error line, the other calls 0 (" + rc_str(twin.rc) + ")");
    check(twin.ev.n_nan == 0, "twin: no indexer score is NaN (" + std::to_string(twin.ev.n_nan) + ")");

    cl.fails.clear();
    cl.other.clear();
    const arm_out refused = run(3);
    const std::vector<std::string> fails_r = cl.fails;
    have = sum_lines(vis, bad);
    check(refused.rc == std::vector<int>({ 0, -3, 0, -1, -1, 0, 0, 0, 0, 0 }),
        "refused: the faulty piece returns -3, the two refused calls -1 and -1, the other calls 0 (" + rc_str(refused.rc) + ")");
    n_line = fail_n(fails_r);
    check(fails_r.size() == 1 && n_line > 0 && n_line == bad && cl.other.empty(), "refused: one error line, the faulty piece's, its " +
        std::to_string(n_line) + " non-finite scores are all the context counted (" + std::to_string(bad) + "), no other score check error");
    check(refused.pos_max_1 == (llama_pos) n_ub - 1, "refused: sequence 1 keeps its first piece through the refused calls (pos max " +
        std::to_string(refused.pos_max_1) + ")");
    n_diff = 0;
    for (size_t i = 0; i < refused.logits.size() && i < twin.logits.size(); i++) {
        n_diff += memcmp(&refused.logits[i], &twin.logits[i], sizeof(float)) != 0;
    }
    check(refused.logits.size() == (size_t) (2 + n_one)*n_vocab && twin.logits.size() == refused.logits.size() && n_diff == 0,
        "refused: sequence 1 gives the logits of the run without the refused calls bit for bit (" + std::to_string(n_diff) + " of " +
        std::to_string(refused.logits.size()) + " differ)");
    // the lines of two contexts differ in their ctx field only
    auto no_ctx = [](std::vector<std::string> v) {
        for (auto & l : v) {
            const size_t p = l.rfind(" ctx=");
            l = l.substr(0, p);
        }
        return v;
    };
    check(have && no_ctx(cl.lines) == no_ctx(lines_twin), "refused: the score check lines equal those of the run without the refused calls (" +
        std::to_string(cl.lines.size()) + " and " + std::to_string(lines_twin.size()) + " lines)");
    check(refused.ev.n_nan == 0, "refused: no indexer score is NaN (" + std::to_string(refused.ev.n_nan) + ")");

    // the fault in the first ubatch of a call, the abort in its second
    cl.fails.clear();
    cl.other.clear();
    const arm_out abrt = run(5);
    const std::vector<std::string> fails_a = cl.fails;
    have = sum_lines(vis, bad);
    check(abrt.rc.size() == 3 && abrt.rc[1] == -3, "abort: the call with the fault in its first ubatch and the abort in its second returns -3 (" +
        rc_str(abrt.rc) + ")");
    n_line = fail_n(fails_a);
    check(have && fails_a.size() == 1 && n_line > 0 && n_line == bad && cl.other.empty(), "abort: one error line for that call, its " +
        std::to_string(n_line) + " non-finite scores are all the context counted (" + std::to_string(bad) + "), no other score check error");
    check(abrt.pos_max_0 == -1, "abort: sequence 0 is removed from the memory (pos max " + std::to_string(abrt.pos_max_0) + ")");
    check(abrt.no_logits_after_fail, "abort: the failed call has no output rows (n_outputs 0)");
    check(abrt.ev.n_indexer == 2 && abrt.ev.n_stopped == 1, "abort: the abort stopped the second ubatch (indexer nodes of the call " +
        std::to_string(abrt.ev.n_indexer) + ", aborts " + std::to_string(abrt.ev.n_stopped) + ")");
    check(abrt.rc.size() == 3 && abrt.rc[2] == 0, "abort: a later call of sequence 1 returns 0");
    check(abrt.ev.n_nan == 0, "abort: no indexer score is NaN (" + std::to_string(abrt.ev.n_nan) + ")");

    // one call with the fault in its first ubatch and an exception in its second; sequence 1 is not in it. throw: 128 tokens of
    // sequence 0. throw2: 64 tokens of sequence 0 and 64 of sequence 2, both poisoned: each sees the poisoned pools of the other one
    // masked, and the select join must give those scores exactly -inf (an add join gives +inf + -inf = NaN), while the score checks
    // count the visible scores (mask entry not -inf) as the eval callback does
    for (const bool two : { false, true }) {
        const std::string name = two ? "throw2" : "throw";
        cl.fails.clear();
        cl.other.clear();
        qsa_checks_eval ev;
        ev.throw_at = 2;
        ev.sel      = two;
        llama_context_params cparams = llama_context_default_params();
        cparams.n_ctx             = 1024;
        cparams.n_batch           = 2*n_ub;
        cparams.n_ubatch          = n_ub;
        cparams.n_seq_max         = two ? 3 : 2;
        cparams.kv_unified        = true;
        cparams.n_threads         = 4;
        cparams.n_threads_batch   = 4;
        cparams.type_k            = GGML_TYPE_F16;
        cparams.cb_eval           = qsa_checks_eval_cb;
        cparams.cb_eval_user_data = &ev;
        llama_context_ptr ctx(llama_init_from_model(model.get(), cparams));
        if (!ctx) {
            throw std::runtime_error("failed to create the llama context");
        }
        llama_memory_t mem = llama_get_memory(ctx.get());
        common_batch batch(ctx.get());
        std::vector<int> rc;
        auto piece = [&](llama_seq_id s, size_t i_tok, llama_pos pos0) {
            batch.clear();
            for (uint32_t i = 0; i < n_ub; i++) {
                batch.add(tokens[i_tok + i], pos0 + (llama_pos) i, s, i + 1 == n_ub);
            }
            rc.push_back(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()));
        };
        // the rows of the indexer cache that sequence 1 wrote stay clean
        auto idx_rows = [&]() {
            std::vector<std::pair<ggml_tensor *, std::vector<uint8_t>>> rows;
            for (ggml_tensor * t : llama_memory_get_tensors(mem)) {
                if (strncmp(t->name, "cache_idx_k_l", 13) == 0 && t->type == GGML_TYPE_F16 && t->ne[0] % 2 == 0) {
                    rows.emplace_back(t, std::vector<uint8_t>(ggml_nbytes(t)));
                    ggml_backend_tensor_get(t, rows.back().second.data(), 0, ggml_nbytes(t));
                }
            }
            return rows;
        };
        piece(1, 512, 0);
        const auto rows_1 = idx_rows();
        piece(0, 0, 0);
        if (two) {
            piece(2, 256, 0);
        }
        const auto saved = idx_rows();
        int64_t n_poisoned = 0;
        for (size_t i = 0; i < saved.size() && i < rows_1.size(); i++) {
            ggml_tensor * t = saved[i].first;
            std::vector<uint8_t> bad = saved[i].second;
            const size_t n_k = (t->ne[0]/2)*sizeof(ggml_fp16_t);
            const ggml_fp16_t inf = ggml_fp32_to_fp16(INFINITY);
            for (int64_t r = 0; r < ggml_nrows(t); r++) {
                const uint8_t * now = bad.data() + r*t->nb[1];
                const uint8_t * was = rows_1[i].second.data() + r*t->nb[1];
                const auto nz = [](uint8_t b) { return b != 0; };
                if (std::any_of(now, now + n_k, nz) && !std::any_of(was, was + n_k, nz)) {
                    memcpy(bad.data() + r*t->nb[1] + n_k, &inf, sizeof(inf));
                    n_poisoned++;
                }
            }
            ggml_backend_tensor_set(t, bad.data(), 0, bad.size());
        }
        batch.clear();
        if (two) {
            for (const llama_seq_id s : { 0, 2 }) {
                for (uint32_t i = 0; i < n_ub; i++) {
                    batch.add(tokens[(s == 0 ? 0 : 256) + n_ub + i], (llama_pos) (n_ub + i), s, i + 1 == n_ub);
                }
            }
        } else {
            for (uint32_t i = 0; i < 2*n_ub; i++) {
                batch.add(tokens[n_ub + i], (llama_pos) (n_ub + i), 0, i + 1 == 2*n_ub);
            }
        }
        // the state of sequence 1 before the call and after it, both read before any repair of the cache
        auto seq1_state = [&]() {
            std::vector<uint8_t> st(llama_state_seq_get_size(ctx.get(), 1));
            st.resize(llama_state_seq_get_data(ctx.get(), st.data(), st.size(), 1));
            return st;
        };
        const std::vector<uint8_t> st1_before = seq1_state();
        std::string what;
        bool what_runtime = false;
        ev.armed = true;
        try {
            llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get());
        } catch (const std::runtime_error & e) {
            what = e.what();
            what_runtime = true;
        } catch (const std::exception & e) {
            what = e.what();
        }
        ev.armed = false;
        const llama_pos pm0 = llama_memory_seq_pos_max(mem, 0);
        const llama_pos pm1 = llama_memory_seq_pos_max(mem, 1);
        const llama_pos pm2 = two ? llama_memory_seq_pos_max(mem, 2) : -1;
        const std::vector<uint8_t> st1_after = seq1_state();
        for (const auto & [t, data] : saved) {
            ggml_backend_tensor_set(t, data.data(), 0, data.size());
        }
        piece(1, 512 + n_ub, (llama_pos) n_ub);
        const bool lg1 = rc.back() == 0 && llama_get_logits_ith(ctx.get(), -1) != nullptr;
        // control of the state compare: the next piece of sequence 1 changes its state
        const std::vector<uint8_t> st1_next = seq1_state();
        const std::vector<std::string> fails_t = cl.fails;
        const std::vector<std::string> other_t = cl.other;
        cl.lines.clear();
        ctx.reset();
        have = sum_lines(vis, bad);
        n_line = fail_n(fails_t);
        const int64_t n_owner_rows = (two ? 2 : 1)*(int64_t) n_ub;
        check(what_runtime && what == "qsa-checks: an exception before the indexer of the second ubatch" && ev.n_indexer == 2 &&
            n_poisoned == n_owner_rows, name + ": the runtime_error of the second ubatch reaches the caller unchanged (\"" + what +
            "\", indexer nodes " + std::to_string(ev.n_indexer) + ", " + std::to_string(n_poisoned) + " rows of the call's sequences poisoned)");
        // the first ubatch scores 64 tokens, each against the 16 poisoned pools of the first piece of its sequence
        check(have && fails_t.size() == 1 && n_line == 1024 && bad == 1024 && other_t.empty(), name + ": one error line for that call, its " +
            std::to_string(n_line) + " non-finite scores = 1024 = all the context counted (" + std::to_string(bad) + "), no other score check error");
        check(!st1_before.empty() && st1_after == st1_before, name + ": the state of sequence 1 is the same bytes before and after the failed call (" +
            std::to_string(st1_before.size()) + " and " + std::to_string(st1_after.size()) + " bytes, read before the cache is restored)");
        check(!st1_next.empty() && st1_next != st1_before, name + ": the state of sequence 1 changes with its next piece (" +
            std::to_string(st1_next.size()) + " bytes): the compare above sees a change");
        check(pm0 == -1 && pm2 == -1, name + ": the sequences of the call are removed from the memory (pos max of 0 " + std::to_string(pm0) +
            (two ? ", of 2 " + std::to_string(pm2) : std::string()) + ")");
        check(pm1 == (llama_pos) n_ub - 1 && rc.size() == (two ? 4u : 3u) && std::all_of(rc.begin(), rc.end(), [](int r) { return r == 0; }) && lg1,
            name + ": sequence 1, not in the call, keeps its piece (pos max " + std::to_string(pm1) + ") and its next call returns 0 with logits");
        check(ev.n_nan == 0, name + ": no indexer score is NaN (" + std::to_string(ev.n_nan) + ")");
        if (two) {
            // the masked scores at the poisoned pools of the other sequence: 64 tokens x 16 pools
            check(ev.sel_nodes > 0 && ev.sel_shape == 0 && ev.sel_masked_inf_k == 1024 && ev.sel_bad_bits == 0, name + ": in the " +
                std::to_string(ev.sel_nodes) + " indexer outputs of the context every masked score is exactly -inf (" + std::to_string(ev.sel_masked) +
                " masked, " + std::to_string(ev.sel_masked_inf_k) + " of them at a pooled key with an inf, " + std::to_string(ev.sel_bad_bits) +
                " with other bits, " + std::to_string(ev.sel_shape) + " outputs not read)");
            check(have && vis > 0 && ev.sel_vis == vis && ev.sel_vis_bad == bad, name + ": the score checks count the visible scores of those outputs (" +
                std::to_string(vis) + " visible, " + std::to_string(bad) + " non-finite; the outputs give " + std::to_string(ev.sel_vis) + " and " +
                std::to_string(ev.sel_vis_bad) + ")");
        }
    }

    // the counter lines name their context: 8 contexts above (6 arms and the two exception arms), each frees after the one before, each
    // with one CPU kind: 8 lines "CPU/cpu ... ctx=<id>" with 8 increasing ids
    {
        std::vector<unsigned long long> ids;
        bool fmt = true;
        for (const auto & l : cl.all) {
            unsigned long long v = 0, b = 0, id = 0;
            char tail = 0;
            fmt = fmt && sscanf(l.c_str(), "QWEN4_QSA_SCORE_CHECKS CPU/cpu visible=%llu nonfinite=%llu ctx=%llu%c", &v, &b, &id, &tail) == 3;
            ids.push_back(id);
        }
        const bool inc = std::is_sorted(ids.begin(), ids.end()) && std::adjacent_find(ids.begin(), ids.end()) == ids.end();
        check(fmt && ids.size() == 8 && inc && ids.front() > 0, "lines: " + std::to_string(cl.all.size()) +
            " counter lines \"CPU/cpu visible=<v> nonfinite=<f> ctx=<id>\", the ids increase, one per context");
    }

    LOG("qwen4exp: score checks: checks: %d executed, %d failed\n", n_checks, n_failed);
    llama_log_set(nullptr, nullptr);
    return n_failed == 0 && n_checks > 0 ? 0 : 1;
}

// --qsa-checks-poison: the score checks fail their call through the context's cleanup (fail_owners), so a removal that fails leaves the
// context unusable with the same latch as any failed decode. Sequence 1 writes a first piece, sequence 0 a first piece whose pooled
// keys are then set to +inf (as in --qsa-checks), and the next piece of sequence 0 scores them in a call of its own while the memory
// refuses every seq_rm (refuse: it returns false; throw: it throws), or not at all (control). A refused or throwing removal: the call
// returns -3 (no exception), its outputs are dropped, the context is unusable - a later decode and encode return -3, the state functions
// refuse - and the two lines say so. Control: the call returns -3, sequence 0 is removed and sequence 1 decodes on.
struct qsa_poison_log {
    std::vector<std::string> fails;  // the decode error line of a failed call
    std::vector<std::string> owners; // fail_owners' line of a removal that failed
    std::vector<std::string> incomplete; // "QWEN4_QSA_SCORE_CHECKS incomplete (" lines
    bool throw_score = false; // the next counter line of the score checks throws, once
    int  n_thrown    = 0;
};

static void qsa_poison_log_cb(ggml_log_level level, const char * text, void * user_data) {
    auto * pl = (qsa_poison_log *) user_data;
    if (strstr(text, "visible non-finite indexer scores in this call") != nullptr) {
        pl->fails.emplace_back(text, strcspn(text, "\n"));
    }
    if (strstr(text, "fail_owners: seq_id ") != nullptr) {
        pl->owners.emplace_back(text, strcspn(text, "\n"));
    }
    if (strstr(text, "QWEN4_QSA_SCORE_CHECKS incomplete (") != nullptr) {
        pl->incomplete.emplace_back(text, strcspn(text, "\n"));
    }
    if (pl->throw_score && strstr(text, "QWEN4_QSA_SCORE_CHECKS CPU/") != nullptr) {
        pl->throw_score = false;
        pl->n_thrown++;
        throw std::runtime_error("qsa-checks-poison: a log callback that throws");
    }
    if (level == GGML_LOG_LEVEL_ERROR) {
        fputs(text, stderr);
    }
}

static int test_qsa_checks_poison(const size_t seed, const float stdev) {
    qsa_poison_log pl;
    llama_log_set(qsa_poison_log_cb, &pl);

    int n_checks = 0;
    int n_failed = 0;
    auto check = [&](bool ok, const std::string & what) {
        n_checks++;
        n_failed += ok ? 0 : 1;
        LOG("%s %s\n", ok ? "PASS" : "FAIL", what.c_str());
    };

    gguf_context_ptr gguf_ctx = get_gguf_ctx(LLM_ARCH_QWEN4EXP, true);
    gguf_set_val_u32(gguf_ctx.get(), llama_arch_kv_name(LLM_ARCH_QWEN4EXP, LLM_KV_ATTENTION_INDEXER_TOP_K).c_str(), 64);
    llama_model_ptr model = get_model(gguf_ctx.get(), nullptr, seed, stdev, {});
    const uint32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));
    const std::vector<llama_token> tokens = get_tokens(1024, n_vocab, seed);
    const uint32_t n_ub = 64;

    // mode: 0 control, 1 refuse, 2 throw (llama_memory_hybrid_idx::test_refuse_seq_rm)
    for (const int mode : { 1, 2, 0 }) {
        const std::string name = mode == 1 ? "refuse" : mode == 2 ? "throw" : "control";
        pl.fails.clear();
        pl.owners.clear();
        llama_context_params cparams = llama_context_default_params();
        cparams.n_ctx           = 1024;
        cparams.n_batch         = n_ub;
        cparams.n_ubatch        = n_ub;
        cparams.n_seq_max       = 2;
        cparams.kv_unified      = true;
        cparams.n_threads       = 4;
        cparams.n_threads_batch = 4;
        cparams.type_k          = GGML_TYPE_F16;
        llama_context_ptr ctx(llama_init_from_model(model.get(), cparams));
        if (!ctx) {
            throw std::runtime_error("failed to create the llama context");
        }
        llama_memory_t mem = llama_get_memory(ctx.get());
        auto * hm = dynamic_cast<llama_memory_hybrid_idx *>(mem);
        if (hm == nullptr) {
            throw std::runtime_error("the memory of qwen4exp is not a hybrid-idx memory");
        }
        common_batch batch(ctx.get());
        auto piece = [&](llama_seq_id s, size_t i_tok, llama_pos pos0) {
            batch.clear();
            for (uint32_t i = 0; i < n_ub; i++) {
                batch.add(tokens[i_tok + i], pos0 + (llama_pos) i, s, i + 1 == n_ub);
            }
            return llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get());
        };
        auto idx_rows = [&]() {
            std::vector<std::pair<ggml_tensor *, std::vector<uint8_t>>> rows;
            for (ggml_tensor * t : llama_memory_get_tensors(mem)) {
                if (strncmp(t->name, "cache_idx_k_l", 13) == 0 && t->type == GGML_TYPE_F16 && t->ne[0] % 2 == 0) {
                    rows.emplace_back(t, std::vector<uint8_t>(ggml_nbytes(t)));
                    ggml_backend_tensor_get(t, rows.back().second.data(), 0, ggml_nbytes(t));
                }
            }
            return rows;
        };
        if (piece(1, 512, 0) != 0) {
            throw std::runtime_error("failed to decode the first piece of sequence 1");
        }
        const auto rows_1 = idx_rows();
        if (piece(0, 0, 0) != 0) {
            throw std::runtime_error("failed to decode the first piece of sequence 0");
        }
        // +inf in the pooled half of the rows sequence 0 wrote (not those of sequence 1)
        const auto saved = idx_rows();
        int64_t n_poisoned = 0;
        for (size_t i = 0; i < saved.size() && i < rows_1.size(); i++) {
            ggml_tensor * t = saved[i].first;
            std::vector<uint8_t> bad = saved[i].second;
            const size_t n_k = (t->ne[0]/2)*sizeof(ggml_fp16_t);
            const ggml_fp16_t inf = ggml_fp32_to_fp16(INFINITY);
            for (int64_t r = 0; r < ggml_nrows(t); r++) {
                const uint8_t * now = bad.data() + r*t->nb[1];
                const uint8_t * was = rows_1[i].second.data() + r*t->nb[1];
                const auto nz = [](uint8_t b) { return b != 0; };
                if (std::any_of(now, now + n_k, nz) && !std::any_of(was, was + n_k, nz)) {
                    memcpy(bad.data() + r*t->nb[1] + n_k, &inf, sizeof(inf));
                    n_poisoned++;
                }
            }
            ggml_backend_tensor_set(t, bad.data(), 0, bad.size());
        }

        // the scored piece of sequence 0, in a call of its own
        hm->test_refuse_seq_rm(mode);
        int rc = 99;
        std::string thrown;
        try {
            rc = piece(0, n_ub, (llama_pos) n_ub);
        } catch (const std::exception & e) {
            thrown = e.what();
        }
        const int n_rm = hm->test_seq_rm_calls();
        hm->test_refuse_seq_rm(0);
        const bool no_logits = ctx->get_n_outputs() == 0;
        const llama_pos pm0 = llama_memory_seq_pos_max(mem, 0);
        const llama_pos pm1 = llama_memory_seq_pos_max(mem, 1);
        const bool usable = llama_context_usable(ctx.get());
        for (const auto & [t, data] : saved) {
            ggml_backend_tensor_set(t, data.data(), 0, data.size());
        }
        int64_t n_line = -1;
        if (pl.fails.size() == 1) {
            const char * p = strstr(pl.fails[0].c_str(), "decode: ");
            n_line = p ? strtoll(p + 8, nullptr, 10) : -1;
        }

        check(rc == -3 && thrown.empty() && n_poisoned == n_ub, name + ": the scored call returns " + std::to_string(rc) +
            (thrown.empty() ? std::string(", no exception") : ", exception \"" + thrown + "\"") + " (" + std::to_string(n_poisoned) +
            " rows of sequence 0 poisoned)");
        check(no_logits, name + ": the failed call has no output rows (n_outputs 0)");
        if (mode == 0) {
            check(n_rm == 0 && pm0 == -1 && pm1 == (llama_pos) n_ub - 1 && usable && pl.owners.empty() && pl.fails.size() == 1 && n_line > 0 &&
                pl.fails[0].find("the context is unusable") == std::string::npos,
                name + ": sequence 0 is removed (pos max " + std::to_string(pm0) + "), sequence 1 keeps its piece (" + std::to_string(pm1) +
                "), the context is usable, one error line (" + std::to_string(pl.fails.size()) + ") and no fail_owners line (" +
                std::to_string(pl.owners.size()) + ")");
            const int rc1 = piece(1, 512 + n_ub, (llama_pos) n_ub);
            check(rc1 == 0 && llama_get_logits_ith(ctx.get(), -1) != nullptr, name + ": a later decode of sequence 1 returns " +
                std::to_string(rc1) + " with logits");
            ctx.reset();
            continue;
        }
        check(n_rm == 1 && pm0 == 2*(llama_pos) n_ub - 1 && pm1 == (llama_pos) n_ub - 1, name + ": one removal was tried (seq_rm calls " +
            std::to_string(n_rm) + "), the memory kept its cells (pos max 0 " + std::to_string(pm0) + ", 1 " + std::to_string(pm1) + ")");
        check(!usable, name + ": the context is unusable (llama_context_usable " + std::to_string(usable) + ")");
        const std::string suffix = "; a sequence of the call could not be removed from the memory: the context is unusable";
        const bool line_ok = pl.fails.size() == 1 && n_line > 0 && pl.fails[0].size() >= suffix.size() &&
            pl.fails[0].compare(pl.fails[0].size() - suffix.size(), suffix.size(), suffix) == 0;
        const bool own_ok = pl.owners.size() == 1 &&
            pl.owners[0].find("fail_owners: seq_id 0 of a failed call could not be removed from the memory: the context is unusable") != std::string::npos;
        check(line_ok && own_ok, name + ": the call's line ends with \"" + suffix + "\" (" + (pl.fails.empty() ? std::string("none") : pl.fails[0]) +
            "), and fail_owners names seq_id 0 (" + std::to_string(pl.owners.size()) + " lines)");
        const int rc1 = piece(1, 512 + n_ub, (llama_pos) n_ub);
        const llama_pos pm1_after = llama_memory_seq_pos_max(mem, 1);
        check(rc1 == -3 && pm1_after == (llama_pos) n_ub - 1, name + ": a later decode of sequence 1 returns " + std::to_string(rc1) +
            ", its pos max stays " + std::to_string(pm1_after));
        // encode only on a context that refuses decode (this decoder graph has no encoder input)
        if (mode == 1) {
            int rc_enc = 0;
            if (!usable) {
                common_batch be(ctx.get());
                be.add(tokens[600], 600, 1, true);
                rc_enc = llama_process(ctx.get(), LLAMA_PROCESS_TYPE_ENCODE, be.get());
            }
            check(rc_enc == -3, !usable ? name + ": a later encode returns " + std::to_string(rc_enc) : name + ": a later encode: not run, the context is usable");
            const size_t n_state = llama_state_get_size(ctx.get());
            const size_t n_seq   = llama_state_seq_get_size(ctx.get(), 1);
            check(n_state == 0 && n_seq == 0, name + ": the state functions refuse (state size " + std::to_string(n_state) +
                ", size of sequence 1 " + std::to_string(n_seq) + ")");
        }
        ctx.reset();
    }

    // the final counter lines of a context are best effort: a log callback that throws on the first one ends the report with one
    // "incomplete" line, and the context is freed (no std::terminate)
    {
        llama_context_params cparams = llama_context_default_params();
        cparams.n_ctx           = 1024;
        cparams.n_batch         = n_ub;
        cparams.n_ubatch        = n_ub;
        cparams.n_threads       = 4;
        cparams.n_threads_batch = 4;
        llama_context_ptr ctx(llama_init_from_model(model.get(), cparams));
        if (!ctx) {
            throw std::runtime_error("failed to create the llama context");
        }
        pl.incomplete.clear();
        pl.n_thrown    = 0;
        pl.throw_score = true;
        ctx.reset();
        pl.throw_score = false;
        const bool line_ok = pl.incomplete.size() == 1 &&
            pl.incomplete[0].find("qsa-checks-poison: a log callback that throws") != std::string::npos;
        check(pl.n_thrown == 1 && line_ok, "free: a log callback that throws on the first counter line (" + std::to_string(pl.n_thrown) +
            " throw) ends the report with one incomplete line (" + (pl.incomplete.empty() ? std::string("none") : pl.incomplete[0]) +
            "), the context is freed");
    }

    LOG("qwen4exp: score checks poison: checks: %d executed, %d failed\n", n_checks, n_failed);
    llama_log_set(nullptr, nullptr);
    return n_failed == 0 && n_checks > 0 ? 0 : 1;
}

// --qsa-checks-nan: a NaN in the scores that the unfused selection (lightning indexer + TOP_K) of qwen4exp reads. The arithmetic of
// the model gives no NaN on a visible pool (ReLU flushes a NaN dot product, the head weights are a constant), so the test writes it: in
// the scored piece of sequence 0 the eval callback sets the mask entries of two visible pools of the last token to NaN before the
// indexer runs. The indexer counts them as visible non-finite scores, the row the selection reads holds NaN and finite values, and the
// call fails as any visible fault: -3, no logits, sequence 0 removed, sequence 1 kept and still usable. Which pools TOP_K picks from
// such a row is not checked (that order is the sort's: Stage S gives NaN a place by its bits). CPU only.
struct qsa_nan_eval {
    bool armed     = false;
    int  n_indexer = 0; // indexer nodes while armed
    int  n_vis     = 0; // visible pools of the row
    std::vector<int64_t> cols; // the pools set to NaN
    int  n_out_nan = 0; // in the indexer output row: NaN at those pools
    int  n_out_fin = 0; // and finite at the other visible pools
};

static bool qsa_nan_eval_cb(ggml_tensor * t, bool ask, void * user_data) {
    auto * ev = (qsa_nan_eval *) user_data;
    if (!ev->armed || t->op != GGML_OP_LIGHTNING_INDEXER) {
        return !ask;
    }
    ggml_tensor * m = t->src[3];
    if (ask) {
        if (++ev->n_indexer == 1 && m->type == GGML_TYPE_F16 && ggml_backend_buffer_is_host(m->buffer)) {
            auto * row = (ggml_fp16_t *) ((char *) m->data + (m->ne[1] - 1)*m->nb[1]);
            for (int64_t p = 0; p < m->ne[0]; p++) {
                if (ggml_fp16_to_fp32(row[p]) == -INFINITY) {
                    continue;
                }
                ev->n_vis++;
                if (ev->cols.size() < 2) {
                    ev->cols.push_back(p);
                }
            }
            for (int64_t p : ev->cols) {
                row[p] = ggml_fp32_to_fp16(NAN);
            }
        }
        return true;
    }
    if (ev->n_indexer == 1) {
        const auto * mrow = (const ggml_fp16_t *) ((const char *) m->data + (m->ne[1] - 1)*m->nb[1]);
        const auto * srow = (const float *) ((const char *) t->data + (t->ne[1] - 1)*t->nb[1]);
        for (int64_t p = 0; p < t->ne[0]; p++) {
            const bool is_nan = std::isnan(srow[p]);
            if (std::find(ev->cols.begin(), ev->cols.end(), p) != ev->cols.end()) {
                ev->n_out_nan += is_nan;
            } else if (ggml_fp16_to_fp32(mrow[p]) != -INFINITY) {
                ev->n_out_fin += std::isfinite(srow[p]);
            }
        }
    }
    return true;
}

static int test_qsa_checks_nan(const size_t seed, const float stdev) {
    qsa_checks_log cl;
    llama_log_set(qsa_checks_log_cb, &cl);

    int n_checks = 0;
    int n_failed = 0;
    auto check = [&](bool ok, const std::string & what) {
        n_checks++;
        n_failed += ok ? 0 : 1;
        LOG("%s %s\n", ok ? "PASS" : "FAIL", what.c_str());
    };

    gguf_context_ptr gguf_ctx = get_gguf_ctx(LLM_ARCH_QWEN4EXP, true);
    gguf_set_val_u32(gguf_ctx.get(), llama_arch_kv_name(LLM_ARCH_QWEN4EXP, LLM_KV_ATTENTION_INDEXER_TOP_K).c_str(), 64);
    llama_model_ptr model = get_model(gguf_ctx.get(), nullptr, seed, stdev, {});
    const uint32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));
    const std::vector<llama_token> tokens = get_tokens(1024, n_vocab, seed);
    const uint32_t n_ub = 64;

    qsa_nan_eval ev;
    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx             = 1024;
    cparams.n_batch           = n_ub;
    cparams.n_ubatch          = n_ub;
    cparams.n_seq_max         = 2;
    cparams.kv_unified        = true;
    cparams.n_threads         = 4;
    cparams.n_threads_batch   = 4;
    cparams.type_k            = GGML_TYPE_F16;
    cparams.cb_eval           = qsa_nan_eval_cb;
    cparams.cb_eval_user_data = &ev;
    llama_context_ptr ctx(llama_init_from_model(model.get(), cparams));
    if (!ctx) {
        throw std::runtime_error("failed to create the llama context");
    }
    common_batch batch(ctx.get());
    std::vector<int> rc;
    auto decode = [&](llama_seq_id s, size_t i_tok, uint32_t n, llama_pos pos0) {
        batch.clear();
        for (uint32_t i = 0; i < n; i++) {
            batch.add(tokens[i_tok + i], pos0 + (llama_pos) i, s, i + 1 == n);
        }
        rc.push_back(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()));
        return rc.back();
    };
    llama_memory_t mem = llama_get_memory(ctx.get());
    decode(1, 512, n_ub, 0);
    decode(0, 0, n_ub, 0);
    ev.armed = true;
    const int rc_nan = decode(0, n_ub, n_ub, (llama_pos) n_ub);
    ev.armed = false;
    const bool no_logits = rc_nan != 0 && ctx->get_n_outputs() == 0;
    const llama_pos pos_max_0 = llama_memory_seq_pos_max(mem, 0);
    const llama_pos pos_max_1 = llama_memory_seq_pos_max(mem, 1);
    decode(1, 512 + n_ub, n_ub, (llama_pos) n_ub);
    const std::vector<std::string> fails = cl.fails;
    cl.lines.clear();
    ctx.reset();
    int64_t bad = 0;
    for (const auto & l : cl.lines) {
        const char * b = strstr(l.c_str(), " nonfinite=");
        bad += b ? strtoll(b + 11, nullptr, 10) : 0;
    }

    check(ev.n_indexer == 1 && ev.cols.size() == 2, "nan row: the mask of the last token of the scored piece gets NaN in " +
        std::to_string(ev.cols.size()) + " of its " + std::to_string(ev.n_vis) + " visible pools (indexer nodes of the call " +
        std::to_string(ev.n_indexer) + ")");
    check(ev.n_out_nan == 2 && ev.n_out_fin == ev.n_vis - 2 && ev.n_out_fin > 0, "nan row: the indexer row the selection reads holds " +
        std::to_string(ev.n_out_nan) + " NaN and " + std::to_string(ev.n_out_fin) + " finite visible scores");
    check(rc.size() == 4 && rc[0] == 0 && rc[1] == 0 && rc_nan == -3, "nan row: the scored piece returns -3 (" + std::to_string(rc_nan) + ")");
    const char * pl = fails.size() == 1 ? strstr(fails[0].c_str(), "decode: ") : nullptr;
    const int64_t n_line = pl ? strtoll(pl + 8, nullptr, 10) : -1;
    check(n_line == 2 && n_line == bad && cl.other.empty(), "nan row: one error line, its " + std::to_string(n_line) +
        " non-finite scores are all the context counted (" + std::to_string(bad) + ")");
    check(no_logits, "nan row: the failed call has no output rows (n_outputs 0)");
    check(pos_max_0 == -1 && pos_max_1 == (llama_pos) n_ub - 1, "nan row: sequence 0 is removed (pos max " + std::to_string(pos_max_0) +
        "), sequence 1 keeps its piece (pos max " + std::to_string(pos_max_1) + ")");
    check(rc.size() == 4 && rc[3] == 0, "nan row: a later call of sequence 1 returns 0");

    LOG("qwen4exp: score checks, nan row: checks: %d executed, %d failed\n", n_checks, n_failed);
    llama_log_set(nullptr, nullptr);
    return n_failed == 0 && n_checks > 0 ? 0 : 1;
}

// --kpool-pad-full: the list of new pools of a ubatch is padded to a stable bound (tokens / kpool + sequences) with entries that re-pool one
// cell each, and such an entry writes the pooled half of that cell's row. A padded entry takes an empty cell only, never a cell of a
// sequence (also not one of the call). A call of 4 one-token sequences (no complete pool, a bound of 5) after 252 tokens of sequence 0:
// in a full cache (256 cells) the list is empty and the call computes; with free cells (512) it keeps its bound of 5. In both, sequence 0
// keeps the same state bytes, and the rows of the 4 sequences hold their keys with a zero pooled half, as cpy_k writes them (they have
// no complete pool). qwen4exp: the list size from the trace line of qwen4.kpool_inc (GGML_KPERF_TRACE, set by ctest) and the rows of
// every indexer K cache (key | pooled key, F16); glm5-next (rows key | gate | pooled): the call and the state of sequence 0. qwen4exp runs
// the call in two shapes, the same on the CPU and on the device: in one ubatch with flash attention off (no forced split on any device),
// and per sequence with ubatch_one_seq (the shape of a gfx1103 context with flash attention: 4 ubatches with a bound of 1/4 + 1 = 1; in
// the full cache 1, 1, 1, 0, as the cells of the later ubatches of the call are still empty when a ubatch is placed). Each arm checks its
// split (the ubatch_one_seq line of the context, the trace lines per ubatch). With gpu the models are on the ROCm device (the hip-gfx1103
// ctest) and every qwen4exp indexer K cache must be in a device buffer.
struct kpool_pad_log {
    std::vector<std::string> hits;
    std::string one_seq; // the ubatch_one_seq line of the last context made
};

static void kpool_pad_log_cb(ggml_log_level level, const char * text, void * user_data) {
    if (strstr(text, "QWEN4_KPOOL_INC_HIT") != nullptr) {
        static_cast<kpool_pad_log *>(user_data)->hits.emplace_back(text, strcspn(text, "\n"));
    }
    if (const char * p = strstr(text, "ubatch_one_seq        = ")) {
        static_cast<kpool_pad_log *>(user_data)->one_seq.assign(p, strcspn(p, "\n"));
    }
    if (level == GGML_LOG_LEVEL_ERROR) {
        fputs(text, stderr);
    }
}

static int test_kpool_pad_full(const size_t seed, const float stdev, const bool gpu) {
    kpool_pad_log pl;
    llama_log_set(kpool_pad_log_cb, &pl);

    int n_checks = 0;
    int n_failed = 0;
    auto check = [&](bool ok, const std::string & what) {
        n_checks++;
        n_failed += ok ? 0 : 1;
        LOG("%s %s\n", ok ? "PASS" : "FAIL", what.c_str());
    };

    std::vector<ggml_backend_dev_t> devs;
    if (gpu) {
        for (size_t i = 0; i < ggml_backend_dev_count() && devs.empty(); i++) {
            // a ROCm device of any type: the gfx1103 of an APU is an IGPU
            ggml_backend_dev_t dev = ggml_backend_dev_get(i);
            if (strcmp(ggml_backend_reg_name(ggml_backend_dev_backend_reg(dev)), "ROCm") == 0) {
                devs.push_back(dev);
            }
        }
        check(!devs.empty(), "a ROCm device");
        if (devs.empty()) {
            LOG("k-pool pad, full cache: checks: %d executed, %d failed\n", n_checks, n_failed);
            llama_log_set(nullptr, nullptr);
            return 1;
        }
    }

    const uint32_t n_ub   = 64;
    const uint32_t n_one  = 4;            // one-token sequences 1 .. n_one
    const uint32_t n_fill = 256 - n_one;  // tokens of sequence 0

    for (const llm_arch arch : { LLM_ARCH_QWEN4EXP, LLM_ARCH_GLM5_NEXT }) {
        const bool q4 = arch == LLM_ARCH_QWEN4EXP;
        gguf_context_ptr gguf_ctx = get_gguf_ctx(arch, q4 || moe_mandatory(arch));
        if (q4) {
            gguf_set_val_u32(gguf_ctx.get(), llama_arch_kv_name(arch, LLM_KV_ATTENTION_INDEXER_TOP_K).c_str(), 64);
        }
        llama_model_ptr model = get_model(gguf_ctx.get(), nullptr, seed, stdev, devs);
        const uint32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));
        const std::vector<llama_token> tokens = get_tokens(256, n_vocab, seed);

        // (n_ctx, split per sequence); the trace lines of the call in one ubatch, by n_ctx
        std::vector<std::pair<uint32_t, bool>> shapes = { { 256u, false }, { 512u, false } };
        if (q4) {
            shapes.push_back({ 256u, true });
            shapes.push_back({ 512u, true });
        }
        std::map<uint32_t, size_t> n_hits_one;
        for (const auto & [n_ctx, per_seq] : shapes) {
            const bool full = n_ctx == 256;
            const std::string arm = std::string(llm_arch_name(arch)) + (!q4 ? "" : per_seq ? ", per sequence" : ", one ubatch") +
                (full ? ", full cache" : ", free cells");

            llama_context_params cparams = llama_context_default_params();
            cparams.n_ctx           = n_ctx;
            cparams.n_batch         = n_ub;
            cparams.n_ubatch        = n_ub;
            cparams.n_seq_max       = n_one + 1;
            cparams.kv_unified      = true;
            cparams.n_threads       = 4;
            cparams.n_threads_batch = 4;
            cparams.type_k          = GGML_TYPE_F16;
            if (q4) {
                cparams.flash_attn_type = per_seq ? LLAMA_FLASH_ATTN_TYPE_AUTO : LLAMA_FLASH_ATTN_TYPE_DISABLED;
                cparams.ubatch_one_seq  = per_seq;
            }
            pl.one_seq.clear();
            llama_context_ptr ctx(llama_init_from_model(model.get(), cparams));
            if (!ctx) {
                check(false, arm + ": the context is created");
                continue;
            }
            common_batch batch(ctx.get());
            if (q4) {
                const std::string want = std::string("ubatch_one_seq        = ") + (per_seq ? "true" : "false");
                check(pl.one_seq.rfind(want, 0) == 0, arm + ": the context " + (per_seq ? "splits a call per sequence" : "does not split a call") +
                    " ('" + pl.one_seq + "')");
            }

            bool fill_ok = true;
            for (uint32_t i0 = 0; i0 < n_fill; i0 += n_ub) {
                batch.clear();
                for (uint32_t i = i0; i < std::min(i0 + n_ub, n_fill); i++) {
                    batch.add(tokens[i], (llama_pos) i, 0, i + 1 == n_fill);
                }
                fill_ok = fill_ok && llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0;
            }
            check(fill_ok, arm + ": sequence 0 takes " + std::to_string(n_fill) + " tokens");

            if (gpu && q4) {
                // after the fill: llama_memory_get_tensors walks a state write, which visits the tensors of non-empty cells only
                // (an empty cache gives no tensor)
                int64_t n_idx = 0, n_dev = 0;
                for (ggml_tensor * t : llama_memory_get_tensors(llama_get_memory(ctx.get()))) {
                    if (strncmp(t->name, "cache_idx_k_l", 13) == 0) {
                        n_idx++;
                        n_dev += t->buffer != nullptr && !ggml_backend_buffer_is_host(t->buffer);
                    }
                }
                check(n_idx > 0 && n_dev == n_idx, arm + ": the " + std::to_string(n_idx) + " indexer K caches are in device buffers (" +
                    std::to_string(n_dev) + ")");
            }

            auto seq0_state = [&]() {
                std::vector<uint8_t> st(llama_state_seq_get_size(ctx.get(), 0));
                st.resize(llama_state_seq_get_data(ctx.get(), st.data(), st.size(), 0));
                return st;
            };
            // the rows of the indexer K caches
            auto idx_rows = [&]() {
                std::vector<std::pair<ggml_tensor *, std::vector<uint8_t>>> res;
                for (ggml_tensor * t : llama_memory_get_tensors(llama_get_memory(ctx.get()))) {
                    if (strncmp(t->name, "cache_idx_k_l", 13) == 0) {
                        res.emplace_back(t, std::vector<uint8_t>(ggml_nbytes(t)));
                        ggml_backend_tensor_get(t, res.back().second.data(), 0, ggml_nbytes(t));
                    }
                }
                return res;
            };
            const std::vector<uint8_t> st0_before = seq0_state();
            const auto rows_before = idx_rows();

            batch.clear();
            for (uint32_t s = 1; s <= n_one; s++) {
                batch.add(tokens[n_fill + s - 1], 0, (llama_seq_id) s, true);
            }
            pl.hits.clear();
            const int rc = llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get());
            const std::vector<std::string> hits = pl.hits;

            if (q4) {
                // the list size of each ubatch of the call: its bound (tokens / kpool + sequences: 4/4 + 4 in one ubatch, 1/4 + 1 per
                // sequence) as far as empty cells are left once the ubatch is placed
                const uint32_t n_ub_call = per_seq ? n_one : 1;
                const size_t   per_ub    = hits.size() / n_ub_call;
                bool hits_ok = per_ub > 0 && hits.size() == per_ub*n_ub_call;
                std::string want, got;
                for (size_t i = 0; i < hits.size(); i++) {
                    const uint32_t k     = per_ub > 0 ? (uint32_t) (i / per_ub) : 0;
                    const uint32_t empty = n_ctx - n_fill - (per_seq ? k + 1 : n_one);
                    const std::string w  = " n_new 0 n_new_g " + std::to_string(std::min(per_seq ? 1u : n_one + n_one/4, empty));
                    const size_t p = hits[i].rfind(" n_new ");
                    hits_ok = hits_ok && p != std::string::npos && hits[i].substr(p) == w;
                    want += (i ? "," : "") + w.substr(w.rfind(' ') + 1);
                    got  += (i ? "," : "") + hits[i].substr(hits[i].rfind(' ') + 1);
                }
                check(hits_ok, arm + ": the new-pool lists of the " + std::to_string(n_ub_call) + " ubatch(es) of the call of " +
                    std::to_string(n_one) + " one-token sequences, n_new 0, n_new_g " + (want.empty() ? "?" : want) + " (" +
                    std::to_string(hits.size()) + " trace lines: " +
                    (hits.empty() ? std::string("none; GGML_KPERF_TRACE=qwen4.kpool_inc is set by ctest") : got) + ")");
                if (!per_seq) {
                    n_hits_one[n_ctx] = hits.size();
                } else {
                    check(n_hits_one.count(n_ctx) && hits.size() == n_one*n_hits_one[n_ctx], arm + ": the call gives " +
                        std::to_string(n_one) + " times the trace lines of the call in one ubatch (" + std::to_string(hits.size()) + ")");
                }
            }
            check(rc == 0, arm + ": the call returns 0 (" + std::to_string(rc) + ")");

            bool finite = rc == 0;
            for (int32_t i = 0; i < (int32_t) n_one && finite; i++) {
                const float * l = llama_get_logits_ith(ctx.get(), i);
                finite = l != nullptr && std::all_of(l, l + n_vocab, [](float v) { return std::isfinite(v); });
            }
            check(finite, arm + ": the " + std::to_string(n_one) + " rows of the call have finite logits");

            const std::vector<uint8_t> st0_after = seq0_state();
            size_t n_diff = st0_before.size() == st0_after.size() ? 0 : SIZE_MAX;
            for (size_t i = 0; n_diff != SIZE_MAX && i < st0_before.size(); i++) {
                n_diff += st0_before[i] != st0_after[i];
            }
            check(!st0_before.empty() && n_diff == 0, arm + ": the state of sequence 0, outside the call, is the same " +
                std::to_string(st0_before.size()) + " bytes after it (" +
                (n_diff == SIZE_MAX ? std::string("other size") : std::to_string(n_diff) + " bytes differ") + ")");

            if (q4) {
                // per row: the key half changed (a token of the call), its pooled half then all zero; the pooled half changed alone
                const auto rows_after = idx_rows();
                int64_t n_tensors = 0, n_bad_format = 0, n_key = 0, n_key_pooled = 0, n_pooled_only = 0;
                for (size_t it = 0; it < rows_before.size() && it < rows_after.size(); it++) {
                    const ggml_tensor * t = rows_before[it].first;
                    if (t->type != GGML_TYPE_F16 || t->ne[0] % 2 != 0 || t->nb[1] != ggml_row_size(t->type, t->ne[0])) {
                        n_bad_format++;
                        continue;
                    }
                    n_tensors++;
                    const size_t half = t->nb[1]/2;
                    for (int64_t r = 0; r < ggml_nrows(t); r++) {
                        const uint8_t * was = rows_before[it].second.data() + r*t->nb[1];
                        const uint8_t * now = rows_after[it].second.data()  + r*t->nb[1];
                        const bool key    = memcmp(was, now, half) != 0;
                        const bool pooled = memcmp(was + half, now + half, half) != 0;
                        n_key         += key;
                        n_key_pooled  += key && std::any_of(now + half, now + 2*half, [](uint8_t b) { return b != 0; });
                        n_pooled_only += !key && pooled && r < 256;
                    }
                }
                check(n_tensors > 0 && n_bad_format == 0 && rows_after.size() == rows_before.size() && n_key == (int64_t) n_one*n_tensors &&
                    n_key_pooled == 0, arm + ": in the " + std::to_string(n_tensors) + " indexer K caches the call writes the keys of " +
                    std::to_string(n_key) + " rows (4 per cache), " + std::to_string(n_key_pooled) + " of them with a pooled half that is not zero");
                check(n_pooled_only == 0, arm + ": no row of the first 256 cells changes in its pooled half alone (" +
                    std::to_string(n_pooled_only) + " rows)");
            }

            if (full) {
                // no cell is left: one more token of sequence 1 finds no slot
                batch.clear();
                batch.add(tokens[0], 1, 1, true);
                const int rc_more = llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get());
                check(rc_more == 1, arm + ": the cache is full, one more token of sequence 1 finds no memory slot (" + std::to_string(rc_more) + ")");
            }
        }
    }

    LOG("k-pool pad, full cache: checks: %d executed, %d failed\n", n_checks, n_failed);
    llama_log_set(nullptr, nullptr);
    return n_failed == 0 && n_checks > 0 ? 0 : 1;
}

// --kpool-pad-residual: a padded new-pool entry re-pools no pool, its scatter writes the pooled part of an empty cell (see --kpool-pad-full).
// The rows it gathers must not be that cell's: an empty cell keeps the bytes of its last occupant (seq_rm and clear(false) release the
// cells, they do not clear the rows), and a non-finite value there makes the pooled key of the padded entry non-finite (glm5-next: a gate
// through the softmax of the pool, which the CPU soft_max asserts on without NDEBUG; qwen4exp: a key through the mean). Per arch (rows
// glm5-next key | gate | pooled, qwen4exp key | pooled, F16) and per release (seq_rm of sequence 0, clear(false)): sequence 0 takes 64
// tokens; in every indexer cache the rows of its cells get a NaN gate (glm5-next) or key (qwen4exp), a finite key otherwise and the
// pooled part 100; the cells are released; then two calls of sequence 1: one token (no complete pool, a bound of 1) and 16 tokens (4
// complete pools, a bound of 5), one padded entry each, on the released cells past the call's own. The rows of a padded entry are the
// rows whose pooled part changes and the rest does not: one per call, a released cell, its pooled part finite (CPU only).
static int test_kpool_pad_residual(const size_t seed, const float stdev) {
    int n_checks = 0;
    int n_failed = 0;
    auto check = [&](bool ok, const std::string & what) {
        n_checks++;
        n_failed += ok ? 0 : 1;
        LOG("%s %s\n", ok ? "PASS" : "FAIL", what.c_str());
    };

    const uint32_t n_fill = 64;

    for (const llm_arch arch : { LLM_ARCH_GLM5_NEXT, LLM_ARCH_QWEN4EXP }) {
        const bool q4 = arch == LLM_ARCH_QWEN4EXP;
        gguf_context_ptr gguf_ctx = get_gguf_ctx(arch, q4 || moe_mandatory(arch));
        if (q4) {
            gguf_set_val_u32(gguf_ctx.get(), llama_arch_kv_name(arch, LLM_KV_ATTENTION_INDEXER_TOP_K).c_str(), 64);
        }
        llama_model_ptr model = get_model(gguf_ctx.get(), nullptr, seed, stdev, {});
        const uint32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));
        const std::vector<llama_token> tokens = get_tokens(n_fill + 17, n_vocab, seed);
        // the row parts: [0, n_tok) per token (key, glm5-next key | gate), [n_tok, ne0) pooled; the poisoned part and its width
        const int64_t n_part = q4 ? 2 : 3;

        for (const bool by_clear : { false, true }) {
            const std::string arm = std::string(llm_arch_name(arch)) + (by_clear ? ", clear(false)" : ", seq_rm");

            llama_context_params cparams = llama_context_default_params();
            cparams.n_ctx           = 256;
            cparams.n_batch         = 64;
            cparams.n_ubatch        = 64;
            cparams.n_seq_max       = 2;
            cparams.kv_unified      = true;
            cparams.n_threads       = 4;
            cparams.n_threads_batch = 4;
            cparams.type_k          = GGML_TYPE_F16;
            llama_context_ptr ctx(llama_init_from_model(model.get(), cparams));
            auto * mem = ctx ? dynamic_cast<llama_memory_hybrid_idx *>(llama_get_memory(ctx.get())) : nullptr;
            if (mem == nullptr || mem->get_mem_idx() == nullptr) {
                check(false, arm + ": a context with a hybrid-idx memory");
                continue;
            }
            const llama_kv_cache * idx = mem->get_mem_idx();
            common_batch batch(ctx.get());

            batch.clear();
            for (uint32_t i = 0; i < n_fill; i++) {
                batch.add(tokens[i], (llama_pos) i, 0, i + 1 == n_fill);
            }
            const bool fill_ok = llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0;
            llama_synchronize(ctx.get());
            std::vector<uint32_t> released;
            for (const auto & pc : idx->get_cells(0).seq_pos_get(0)) {
                released.push_back(pc.second);
            }
            std::sort(released.begin(), released.end());
            check(fill_ok && released.size() == n_fill, arm + ": sequence 0 takes " + std::to_string(released.size()) + " cells");

            // the indexer caches, F16 rows of n_part equal parts
            std::vector<ggml_tensor *> caches;
            bool format_ok = true;
            for (const uint32_t il : idx->get_layer_ids()) {
                ggml_tensor * k = idx->get_k_storage((int32_t) il);
                format_ok = format_ok && k->type == GGML_TYPE_F16 && k->ne[0] % n_part == 0 && k->nb[1] == ggml_row_size(k->type, k->ne[0]);
                caches.push_back(k);
            }
            check(!caches.empty() && format_ok, arm + ": " + std::to_string(caches.size()) + " indexer caches with F16 rows of " +
                std::to_string(n_part) + " parts");
            if (caches.empty() || !format_ok) {
                continue;
            }

            // the poison: NaN in the gate (glm5-next) or the key (qwen4exp), 1 in the rest of the per-token part, 100 in the pooled part
            const ggml_fp16_t h_nan = ggml_fp32_to_fp16(NAN), h_one = ggml_fp32_to_fp16(1.0f), h_100 = ggml_fp32_to_fp16(100.0f);
            for (ggml_tensor * k : caches) {
                const int64_t n_embd = k->ne[0]/n_part;
                std::vector<ggml_fp16_t> row(k->ne[0]);
                for (int64_t i = 0; i < k->ne[0]; i++) {
                    const int64_t part = i / n_embd;
                    row[i] = part == n_part - 1 ? h_100 : part == n_part - 2 ? h_nan : h_one;
                }
                for (const uint32_t c : released) {
                    ggml_backend_tensor_set(k, row.data(), (size_t) c*k->nb[1], k->nb[1]);
                }
            }
            mem->kcmp_invalidate();

            const bool rel_ok = by_clear ? (llama_memory_clear(llama_get_memory(ctx.get()), false), true) :
                llama_memory_seq_rm(llama_get_memory(ctx.get()), 0, -1, -1);
            llama_synchronize(ctx.get());
            size_t n_empty = 0;
            for (const uint32_t c : released) {
                n_empty += idx->get_cells(0).is_empty(c);
            }
            check(rel_ok && n_empty == released.size(), arm + ": the " + std::to_string(released.size()) + " cells of sequence 0 are released (" +
                std::to_string(n_empty) + " empty)");

            auto rows_of = [&]() {
                std::vector<std::vector<uint8_t>> res;
                llama_synchronize(ctx.get());
                for (ggml_tensor * k : caches) {
                    res.emplace_back(ggml_nbytes(k));
                    ggml_backend_tensor_get(k, res.back().data(), 0, ggml_nbytes(k));
                }
                return res;
            };

            // call 1: one token at position 0; call 2: 16 tokens at positions 1 to 16
            const uint32_t n_call[2] = { 1, 16 };
            uint32_t i_tok = n_fill;
            llama_pos pos = 0;
            for (int ic = 0; ic < 2; ic++) {
                const std::string call = arm + ", call " + std::to_string(ic + 1) + " (" + std::to_string(n_call[ic]) + " tokens of sequence 1)";
                const auto before = rows_of();
                batch.clear();
                for (uint32_t i = 0; i < n_call[ic]; i++) {
                    batch.add(tokens[i_tok++], pos++, 1, i + 1 == n_call[ic]);
                }
                const int rc = llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get());
                const auto after = rows_of();
                const float * l = rc == 0 ? llama_get_logits_ith(ctx.get(), -1) : nullptr;
                check(rc == 0 && l != nullptr && std::all_of(l, l + n_vocab, [](float v) { return std::isfinite(v); }),
                    call + ": returns 0 (" + std::to_string(rc) + ") with finite logits");

                // per cache: the rows whose pooled part changed alone (the padded entry), on a released cell, with a finite pooled part
                std::string pads;
                int64_t n_pad = 0, n_released = 0, n_finite = 0;
                for (size_t it = 0; it < caches.size(); it++) {
                    const ggml_tensor * k = caches[it];
                    const size_t n_tok_b = ggml_row_size(k->type, k->ne[0] - k->ne[0]/n_part);
                    const int64_t n_embd = k->ne[0]/n_part;
                    for (int64_t r = 0; r < ggml_nrows(k); r++) {
                        const uint8_t * was = before[it].data() + r*k->nb[1];
                        const uint8_t * now = after[it].data()  + r*k->nb[1];
                        if (memcmp(was, now, n_tok_b) != 0 || memcmp(was + n_tok_b, now + n_tok_b, k->nb[1] - n_tok_b) == 0) {
                            continue;
                        }
                        n_pad++;
                        n_released += std::binary_search(released.begin(), released.end(), (uint32_t) r);
                        const ggml_fp16_t * p = (const ggml_fp16_t *) (now + n_tok_b);
                        n_finite += std::all_of(p, p + n_embd, [](ggml_fp16_t h) { return std::isfinite(ggml_fp16_to_fp32(h)); });
                        if (it == 0) {
                            pads += (pads.empty() ? "" : " ") + std::to_string(r);
                        }
                    }
                }
                const int64_t n_want = (int64_t) caches.size();
                check(n_pad == n_want && n_released == n_want, call + ": one padded row per cache (" + std::to_string(n_pad) + " in " +
                    std::to_string(caches.size()) + " caches, " + std::to_string(n_released) + " on a released cell; cell " +
                    (pads.empty() ? std::string("none") : pads) + " in the first)");
                check(n_pad > 0 && n_finite == n_pad, call + ": the pooled part of the padded rows is finite (" + std::to_string(n_finite) +
                    " of " + std::to_string(n_pad) + " rows)");
            }
        }
    }

    LOG("k-pool pad, released rows: checks: %d executed, %d failed\n", n_checks, n_failed);
    return n_failed == 0 && n_checks > 0 ? 0 : 1;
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
        target_io_log backend_log;
        const ggml_log_callback backend_cb = [](ggml_log_level, const char *, void *) {};
        ggml_log_set(backend_cb, &backend_log);
        const common_params_fit_status status = common_fit_params({ path }, &mp_tgt, &cp_tgt, tensor_split.data(), tbo.data(),
            margins.data(), cp_tgt.n_ctx, &extra, GGML_LOG_LEVEL_ERROR);
        ggml_log_callback cb = nullptr;
        void * ud = nullptr;
        llama_log_get(&cb, &ud);
        check(cb == target_io_log_cb && ud == &log, "--fit restores the llama logger");
        ggml_log_get(&cb, &ud);
        check(cb == backend_cb && ud == &backend_log, "--fit restores the separate ggml logger");
        ggml_log_set(target_io_log_cb, &log);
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
// build), with the variables of env set (the kperf variables of the caller are unset first); the child writes its results to the fd.
// With wstatus the wait status of the child is stored there and the output is returned as it is, also when the child failed;
// a failed read of the output or wait for the child then throws (without wstatus it is a failed child)
static std::string run_check_child(const char * self, const char * mode, const size_t seed, const float stdev,
        const std::vector<std::pair<std::string, std::string>> & env, const std::vector<std::string> & args = {}, const bool gpu = false,
        int * wstatus = nullptr) {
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
    while ((n = read(fds[0], buf, sizeof(buf))) != 0) {
        if (n > 0) {
            res.append(buf, (size_t) n);
        } else if (errno != EINTR) {
            break;
        }
    }
    const int read_errno = n < 0 ? errno : 0;
    close(fds[0]);
    int status = 0;
    pid_t w;
    while ((w = waitpid(pid, &status, 0)) < 0 && errno == EINTR) {
    }
    if (read_errno != 0 || w != pid) {
        const std::string what = "reading the output of or waiting for the child failed: " + std::string(strerror(read_errno ? read_errno : errno));
        if (wstatus != nullptr) {
            throw std::runtime_error(what);
        }
        return "child failed, " + what + "\n";
    }
    if (wstatus != nullptr) {
        *wstatus = status;
        return res;
    }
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
    bool         store = false; // no output until the next token
    bool         stream = false;
    bool         scaled = false; // keep the virtual model's extra scale on the projection
};

static const eh_pairs_case eh_pairs_cases[] = {
    { "pairs", 4,  GGML_TYPE_Q8_0, false, false }, // the reference case: pairs where the device allows them
    { "hc16",  16, GGML_TYPE_Q8_0, false, false },
    { "f16",   4,  GGML_TYPE_F16,  false, false },
    { "cb",    4,  GGML_TYPE_Q8_0, true,  false },
    { "lora",  4,  GGML_TYPE_Q8_0, false, true  },
    { "store",         4, GGML_TYPE_Q8_0, false, false, true,  true  },
    { "store-hc2",     2, GGML_TYPE_Q8_0, false, false, true,  true  },
    { "store-q4",      4, GGML_TYPE_Q4_0, false, false, true,  true  },
    { "store-global",  4, GGML_TYPE_Q8_0, false, false, true,  false },
    { "stream-logits", 4, GGML_TYPE_Q8_0, false, false, false, true  },
    { "store-scale",   4, GGML_TYPE_Q8_0, false, false, true,  true, true },
};

struct eh_pairs_state {
    int         n_hit = 0; // QWEN4_MTP_EH_PAIRS_HIT lines
    int         n_mark = 0;
    int         n_launch = 0;
    std::string weight;    // the name of eh_proj
    std::string products;  // with the eval callback: the weight type and [columns x products] of src1 of each eh_proj product
};

static void eh_pairs_log_cb(ggml_log_level level, const char * text, void * user_data) {
    if (strstr(text, "QWEN4_MTP_EH_PAIRS_HIT ") != nullptr) {
        ((eh_pairs_state *) user_data)->n_hit++;
    }
    if (strstr(text, "QWEN4_MTP_EH_Q8_MARK ") != nullptr) {
        ((eh_pairs_state *) user_data)->n_mark++;
    }
    if (strstr(text, "QWEN4_MTP_EH_Q8_HIT ") != nullptr) {
        ((eh_pairs_state *) user_data)->n_launch++;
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

static int run_eh_pairs_case(size_t seed, float stdev, FILE * out, const eh_pairs_case * c, bool gpu, eh_pairs_state & st) {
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

    // Virtual models also create optional scales. With one, build_lora_mm returns MUL instead of MUL_MAT.
    auto & nextn = model->layers.back().nextn;
    if ((c->store || c->stream) && !c->scaled) {
        model->w_scales.erase(nextn.eh_proj);
        nextn.eh_proj_s = nullptr;
    }
    const auto scale = model->w_scales.find(nextn.eh_proj);
    const bool scaled = scale != model->w_scales.end();
    if (!nextn.eh_proj || nextn.eh_proj->type != c->type || (scaled && (!nextn.eh_proj_s || scale->second != nextn.eh_proj_s))) {
        return 1;
    }
    fprintf(out, "scaled %d\n", int(scaled));

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx           = 256;
    cp.n_threads       = 4;
    cp.n_threads_batch = 4;
    cp.n_ubatch        = 64;
    llama_context_ptr ctx_tgt(llama_init_from_model(model.get(), cp));
    cp.ctx_type  = LLAMA_CONTEXT_TYPE_MTP;
    cp.ctx_other = ctx_tgt.get();
    if (c->store || c->stream) {
        cp.mtp_hnorm_type = c->stream ? LLAMA_MTP_HNORM_TYPE_STREAM : LLAMA_MTP_HNORM_TYPE_GLOBAL;
    }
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
    const uint32_t total = n_tokens + (c->store ? 1 : 0);
    const std::vector<llama_token> tokens = get_tokens(total, n_vocab, seed);
    std::vector<float> h(total*llama_model_n_embd_out(model.get()));
    fill_normal(h, "eh_pairs.h", {});
    common_batch batch(ctx_dft.get());
    auto add = [&](uint32_t i, bool output) {
        const int32_t idx = batch.add(tokens[i], (llama_pos) i, 0, output);
        batch.set_embd_state(idx, { h.data() + i*llama_model_n_embd_out(model.get()), 1, (size_t) llama_model_n_embd_out(model.get()) });
    };
    for (uint32_t i = 0; i < n_tokens; i++) {
        add(i, !c->store);
    }
    // only the graph of the batch counts, not the ones of the reserve at the context creation
    st.n_hit = st.n_mark = st.n_launch = 0;
    st.products.clear();
    if (llama_process(ctx_dft.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
        return 1;
    }
    if (c->store) {
        batch.clear();
        add(n_tokens, true);
        if (llama_process(ctx_dft.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
            return 1;
        }
    }
    uint64_t hash = 1469598103934665603ULL;
    for (uint32_t i = 0; i < (c->store ? 1u : n_tokens); i++) {
        const float * logits = llama_get_logits_ith(ctx_dft.get(), (int32_t) i);
        if (!logits) {
            return 1;
        }
        for (uint32_t j = 0; j < n_vocab; j++) {
            if (!std::isfinite(logits[j])) {
                return 1;
            }
            uint32_t bits;
            memcpy(&bits, &logits[j], sizeof(bits));
            hash = (hash ^ bits) * 1099511628211ULL;
        }
    }
    fprintf(out, "entry %d\n", (int) ggml_kperf_on_for(GGML_KPERF_QWEN4_MTP_EH_PAIRS, "qwen4exp"));
    fprintf(out, "device %s\n", gpu ? ggml_backend_dev_name(devs[0]) : "CPU");
    fprintf(out, "device_ok %d\n", (int) ggml_kperf_device_ok());
    fprintf(out, "hits %d\n", st.n_hit);
    fprintf(out, "marks %d\n", st.n_mark);
    fprintf(out, "launches %d\n", st.n_launch);
    fprintf(out, "products %s\n", c->cb ? st.products.c_str() : "-");
    fprintf(out, "logits %016" PRIx64 "\n", hash);
    return 0;
}

// Kperf reads its settings once. Keep one process per setting but new model and context objects per case.
static int test_eh_pairs_child(size_t seed, float stdev, int fd, const std::string & group, bool gpu) {
    FILE * out = fdopen(fd, "w");
    if (!out) {
        return 1;
    }
    struct restore_log {
        ggml_log_callback old_llama, old_ggml;
        void * llama_data;
        void * ggml_data;
        restore_log() {
            llama_log_get(&old_llama, &llama_data);
            ggml_log_get(&old_ggml, &ggml_data);
        }
        ~restore_log() {
            llama_log_set(old_llama, llama_data);
            ggml_log_set(old_ggml, ggml_data);
        }
    };
    int rc = group == "on" || group == "pairs-off" || group == "q8-off" ? 0 : 1;
    const size_t count = sizeof(eh_pairs_cases)/sizeof(eh_pairs_cases[0]);
    for (size_t i = 0; i < count && rc == 0; ++i) {
        const auto & c = eh_pairs_cases[group == "on" ? i : count-1-i];
        if (group != "on" && group != (c.store || c.stream ? "q8-off" : "pairs-off")) {
            continue;
        }
        eh_pairs_state st;
        fprintf(out, "case %s\ninitial %d %d %d\n", c.name, st.n_hit, st.n_mark, st.n_launch);
        restore_log restore;
        llama_log_set(eh_pairs_log_cb, &st);
        rc = run_eh_pairs_case(seed, stdev, out, &c, gpu, st);
        fprintf(out, "end\n");
    }
    return fclose(out) == 0 ? rc : 1;
}

static std::string eh_pairs_result(const std::string & group, const char * name) {
    const std::string key = std::string("case ") + name + "\n";
    const size_t start = group.find(key);
    if (start == std::string::npos || group.find(key, start+1) != std::string::npos) {
        return {};
    }
    const size_t first = start + key.size();
    const size_t end = group.find("\nend\n", first);
    return end == std::string::npos ? std::string() : group.substr(first, end+1-first);
}

// The mark cases keep pairs enabled on ROCm, changing only qwen4.mtp_eh_q8. Compare the logits after any zero-output batch.
// The original cases compare with pairs off. CPU runs must use neither pairs nor marks.
static int test_eh_pairs(const char * self, const size_t seed, const float stdev, const bool gpu) {
    auto run = [&](const char * group, const char * disabled) {
        std::vector<std::pair<std::string, std::string>> env = { { "GGML_KPERF_TRACE", "qwen4.mtp_eh_pairs,qwen4.mtp_eh_q8" } };
        if (disabled) {
            env.emplace_back("GGML_KPERF_OFF", disabled);
        }
        return run_check_child(self, "--eh-pairs-child", seed, stdev, env, { group, gpu ? "1" : "0" }, gpu);
    };
    const auto enabled = run("on", nullptr);
    const auto no_pairs = run("pairs-off", "qwen4.mtp_eh_pairs");
    const auto no_reuse = run("q8-off", "qwen4.mtp_eh_q8");
    bool ok = true;
    for (const eh_pairs_case & c : eh_pairs_cases) {
        const bool check_mark = c.store || c.stream;
        const char * disabled = check_mark ? "qwen4.mtp_eh_q8" : "qwen4.mtp_eh_pairs";
        const auto on = eh_pairs_result(enabled, c.name);
        const auto off = eh_pairs_result(check_mark ? no_reuse : no_pairs, c.name);
        LOG("qwen4.mtp_eh_pairs, case %s (hc %u, eh_proj %s%s%s), on:\n%s", c.name, c.hc, ggml_type_name(c.type), c.cb ? ", eval callback" : "",
            c.lora ? ", LoRA adapter" : "", on.c_str());
        LOG("GGML_KPERF_OFF=%s:\n%s", disabled, off.c_str());

        const bool pairs = gpu && (check_mark || strcmp(c.name, "pairs") == 0);
        const bool marked = gpu && strcmp(c.name, "store") == 0;
        const std::string hits_on = leaves_field(on, "hits");
        // with the eval callback the graph has the product of hc columns per token (the 37 tokens of the batch)
        const std::string products = std::string(ggml_type_name(c.type)) + " " + std::to_string(c.hc) + "x37";
        const bool this_ok =
            leaves_field(on, "initial") == "0 0 0" && leaves_field(off, "initial") == "0 0 0" &&
            (!check_mark || (leaves_field(on, "scaled") == (c.scaled ? "1" : "0") && leaves_field(off, "scaled") == leaves_field(on, "scaled"))) &&
            leaves_field(on, "entry") == "1" && leaves_field(off, "entry") == (check_mark ? "1" : "0") &&
            (!gpu || (leaves_field(on, "device_ok") == "1" && leaves_field(off, "device_ok") == "1")) &&
            (pairs ? !hits_on.empty() && hits_on != "0" : hits_on == "0") && leaves_field(off, "hits") == (check_mark ? hits_on : "0") &&
            leaves_field(on, "marks") == (marked ? hits_on : "0") && leaves_field(off, "marks") == "0" &&
            leaves_field(on, "launches") == (marked ? "1" : "0") && leaves_field(off, "launches") == "0" &&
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

// qwen4exp seq_rm takes only a suffix or all of a sequence. In a unified cache a full fork shares the cells, and the pooled key
// of a pool sits in the cell of its last member: P = [0..7], C = fork of P, delete [2, 6) in C and append 8 gives P the pool
// [4, 5, 6, 7] and C the pool [0, 1, 6, 7] on the same cell 7, and C's re-pool overwrites P's pooled key. A refused range
// leaves the memory as it was; suffixes (rollbacks), whole sequences, an empty-child fork and ranges that hold no position
// (empty, in a hole, or after the last position) still work, and a suffix still meets the rollback limits of the recurrent
// cache. seq_cp into a sequence with cells of its own aborts before any cache changes: in a child process, whose abort callback
// runs in the thread of the call before abort() (not in a signal handler) and records the memory at that point.
// The first ubatch of a call clears the stale marks of every sequence, so it must re-pool the stale pools of every sequence, not
// only of its own (stale-cross): B with other bytes in the pooled keys of its pools and the mark of a restore without a usable
// record, then a call of P alone must give B back its memory and keep no mark.
// A call aborted in its second piece (abort-first / abort-mid) must leave no cell of the call: the recurrent cache cannot take back
// only that piece, so its sequence goes as a whole, the other sequence keeps its memory, the sequence decodes again from 0 as in a
// reference without the abort, and the other sequence's next token is the reference's. With an attention cache only (abort-kv, a llama
// model, every token in two sequences) the cleanup takes back the second piece of both sequences and keeps the first. An exception
// from the second piece (abort-throw) leaves the memory as the abort does. With a memory that refuses every seq_rm (a test hook), the
// failed call returns -3 and the context stays unusable: later decode and encode calls return -3, state saves and loads fail (latch).
// The cleanup itself is exception safe: with a seq_rm that throws, fail_owners tries every owner and leaves the context unusable, and
// a later cleanup that removes every owner, or none, does not make it usable again (helper-throw); a log callback that throws skips no
// removal (log-throw); an allocation that fails at any allocation of the cleanup leaves the context unusable all the same (oom-latch);
// the caller of a failed call gets the original exception (exc-original); an unusable context refuses the legacy entries, every C
// state function before it synchronizes and the staging reserve, without touching the caller's outputs, also when every allocation
// of the refusal fails (state-entry); a batch with the position INT32_MAX is invalid (pos-max), also when automatic positions reach
// it: their step stops at INT32_MAX (pos-step), a token decodes at INT32_MAX - 1 and the next one is refused (pos-decode). A failed
// short ubatch whose M-RoPE positions repeat loses its owner as a whole in a memory with a recurrent state: a trim by position would
// roll back the state to a slot the failed graph did not write (rs-dup). A recurrent state names the layout of its cells (with or
// without the pending inputs of rs_replay) in a format word: a reader of the other layout refuses it by name before any recurrent cell,
// and a state without the word (written before it) loads only with rs_replay off (rs-format, a clover-moe model: rs_replay is on with
// n_rs_seq > 0 in every build). An allocation that fails while the memory places the ubatches of a call (init_batch, before any
// graph) leaves the memory as it was, at each allocation of init_batch in turn, for a sequence that goes on and for a new one
// (prep-throw, prep-throw-new; in a child process, as a broken restore can crash it).
// The k-pool record of a state has the same bytes for the same meaning: a sequence saved before or after a call of another sequence
// (whose first ubatch clears every mark, record-o1), a never used sequence and one removed as a whole (record-empty); and records
// that older writers left (INT32_MAX, or a position after the last one), patched into states of the current format, still load
// (read-max, read-12; not states written by each released version). record-bound checks the canonical position at the int32 limit.
// M-RoPE embeddings continued at the last position of a sequence can take cells with lower indices than the sequence's cells at that
// position: the pools of the sequence then regroup without an edit, and every pool must re-pool (dup-regroup, unified cache only: a
// stream of its own gives a sequence no lower free cell). Sequences that share cells after a whole seq_cp must not get pools with one
// rep and other members: M-RoPE rows of the copy at its last position that sort before a common cell, and a token of several
// sequences, are refused before the memory changes, and the pooled keys of both stay those of their own history (pshare, unified).
// "The memory" is what the attention, recurrent and indexer caches write as their state, and the public state: a comparison
// of these serialized parts in these cases, not of every internal field or of every rollback result. Each export must hold rows
// where the sequence has positions. Each case runs in a context of its own, with the unified cache in F16 and Q8_0 and with one
// stream per sequence. Not on Windows (the parts are read through the internal memory types): there it returns 77, not a pass.
#ifndef _WIN32
// the allocations of this program: a test can make the at-th allocation of its thread throw std::bad_alloc (n counts them while at > 0)
struct poolshare_alloc_fault {
    int64_t at = 0;
    int64_t n  = 0;
};

static thread_local poolshare_alloc_fault poolshare_alloc;

void * operator new(std::size_t size) {
    if (poolshare_alloc.at > 0 && ++poolshare_alloc.n == poolshare_alloc.at) {
        throw std::bad_alloc();
    }
    if (void * p = std::malloc(size > 0 ? size : 1)) {
        return p;
    }
    throw std::bad_alloc();
}

void operator delete(void * p) noexcept {
    std::free(p);
}

void operator delete(void * p, std::size_t) noexcept {
    std::free(p);
}

struct poolshare_log {
    int n_refused = 0; // refusal lines of seq_rm
    int n_whole   = 0; // whole-sequence removals of the cleanup of a failed decode call
    int n_trim    = 0; // trims of the cleanup of a failed decode call
    int n_staging = 0; // refusals of llama_state_staging_reserve
    std::string load_err; // the last "error loading state" line
};

static void poolshare_log_cb(ggml_log_level level, const char * text, void * user_data) {
    auto * pl = (poolshare_log *) user_data;
    if (strstr(text, "removes only a suffix or the whole sequence")) {
        pl->n_refused++;
    }
    if (strstr(text, "removing the whole sequence")) {
        pl->n_whole++;
    }
    if (strstr(text, "removing memory module entries")) {
        pl->n_trim++;
    }
    if (strstr(text, "llama_state_staging_reserve: the context is unusable")) {
        pl->n_staging++;
    }
    if (strstr(text, "error loading state")) {
        pl->load_err = text;
    }
    if (level == GGML_LOG_LEVEL_ERROR) {
        fputs(text, stderr);
    }
}

// log-throw: throws at the first line of the cleanup of a failed call
static void poolshare_log_throw_cb(ggml_log_level level, const char * text, void * user_data) {
    if (strstr(text, "removing memory module entries")) {
        throw std::runtime_error("poolshare: a log callback that throws");
    }
    poolshare_log_cb(level, text, user_data);
}

struct poolshare_cfg {
    const char * name;
    bool         unified;
    ggml_type    type_kv;
};

static const poolshare_cfg poolshare_cfgs[] = {
    { "unified f16",  true,  GGML_TYPE_F16  },
    { "unified q8_0", true,  GGML_TYPE_Q8_0 },
    { "split f16",    false, GGML_TYPE_F16  },
};

struct poolshare_io : llama_io_write_i {
    std::vector<uint8_t> buf;

    void write(const void * src, size_t size) override {
        buf.insert(buf.end(), (const uint8_t *) src, (const uint8_t *) src + size);
    }
    void write_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        const size_t n = buf.size();
        buf.resize(n + size);
        ggml_backend_tensor_get(tensor, buf.data() + n, offset, size);
    }
    size_t n_bytes() override {
        return buf.size();
    }
};

// the parts of the memory of one sequence (all of them if seq < 0): the attention, recurrent and indexer caches as each writes
// its state, and the public state of the sequence or of the whole context
static const char * const poolshare_parts[] = { "attention", "recurrent", "indexer", "public state" };

struct poolshare_snap {
    std::vector<uint8_t> part[4];
};

static llama_memory_hybrid_idx * poolshare_mem(llama_context * ctx) {
    auto * mem = dynamic_cast<llama_memory_hybrid_idx *>(llama_get_memory(ctx));
    if (mem == nullptr || mem->get_mem_idx() == nullptr) {
        throw std::runtime_error("the memory is not a hybrid-idx memory with an indexer cache");
    }
    return mem;
}

static poolshare_snap poolshare_export(llama_context * ctx, llama_seq_id seq) {
    llama_synchronize(ctx);
    const llama_memory_hybrid_idx * mem = poolshare_mem(ctx);
    const llama_memory_i * caches[3] = { mem->get_mem_attn(), mem->get_mem_recr(), mem->get_mem_idx() };
    poolshare_snap res;
    for (int i = 0; i < 3; i++) {
        poolshare_io io;
        caches[i]->state_write(io, seq);
        res.part[i] = std::move(io.buf);
    }
    std::vector<uint8_t> & st = res.part[3];
    st.resize(seq < 0 ? llama_state_get_size(ctx) : llama_state_seq_get_size(ctx, seq));
    st.resize(seq < 0 ? llama_state_get_data(ctx, st.data(), st.size()) : llama_state_seq_get_data(ctx, st.data(), st.size(), seq));
    return res;
}

// "same", or per part that differs its differing bytes and the first one; an export without rows (not longer than the export
// of an empty sequence, empty) never compares the same
static std::string poolshare_diff(const poolshare_snap & a, const poolshare_snap & b, const poolshare_snap & empty) {
    std::string res;
    for (int i = 0; i < 4; i++) {
        const std::vector<uint8_t> & x = a.part[i];
        const std::vector<uint8_t> & y = b.part[i];
        std::string d;
        if (x.size() <= empty.part[i].size() || y.size() <= empty.part[i].size()) {
            d = "no rows (" + std::to_string(x.size()) + " and " + std::to_string(y.size()) + " bytes, empty sequence " +
                std::to_string(empty.part[i].size()) + ")";
        } else if (x.size() != y.size()) {
            d = "size " + std::to_string(x.size()) + " -> " + std::to_string(y.size());
        } else {
            size_t n = 0;
            size_t first = 0;
            for (size_t j = 0; j < x.size(); j++) {
                if (x[j] != y[j] && n++ == 0) {
                    first = j;
                }
            }
            if (n > 0) {
                d = std::to_string(n) + " of " + std::to_string(x.size()) + " bytes differ, first at " + std::to_string(first);
            }
        }
        if (!d.empty()) {
            res += (res.empty() ? "" : "; ") + std::string(poolshare_parts[i]) + ": " + d;
        }
    }
    return res.empty() ? "same" : res;
}

// the last position of seq in each cache, "attention a, recurrent r, indexer i"
static std::string poolshare_pos(llama_context * ctx, llama_seq_id seq) {
    const llama_memory_hybrid_idx * mem = poolshare_mem(ctx);
    return "attention " + std::to_string(mem->get_mem_attn()->seq_pos_max(seq)) + ", recurrent " +
        std::to_string(mem->get_mem_recr()->seq_pos_max(seq)) + ", indexer " + std::to_string(mem->get_mem_idx()->seq_pos_max(seq));
}

static std::string poolshare_pos_all(llama_pos p) {
    return "attention " + std::to_string(p) + ", recurrent " + std::to_string(p) + ", indexer " + std::to_string(p);
}

static llama_context_ptr poolshare_ctx(llama_model * model, const poolshare_cfg & cfg, uint32_t n_ubatch = 16,
        ggml_backend_sched_eval_callback cb_eval = nullptr, void * cb_eval_data = nullptr) {
    llama_context_params cparams = llama_context_default_params();
    cparams.cb_eval           = cb_eval;
    cparams.cb_eval_user_data = cb_eval_data;
    cparams.n_ctx           = 256;
    cparams.n_batch         = 16;
    cparams.n_ubatch        = n_ubatch;
    cparams.n_seq_max       = 2;
    cparams.n_rs_seq        = 4;
    cparams.kv_unified      = cfg.unified;
    cparams.type_k          = cfg.type_kv;
    cparams.type_v          = cfg.type_kv;
    cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cparams.n_threads       = 4;
    cparams.n_threads_batch = 4;
    llama_context_ptr ctx(llama_init_from_model(model, cparams));
    if (!ctx) {
        throw std::runtime_error("failed to create the llama context");
    }
    return ctx;
}

// tokens [i_tok, i_tok + n) of the sequences seqs at positions pos0.., one batch, the last token with logits: the return code
static int poolshare_decode_rc(llama_context * ctx, const std::vector<llama_token> & tokens, const std::vector<llama_seq_id> & seqs, size_t i_tok, uint32_t n, llama_pos pos0) {
    common_batch batch(ctx);
    for (uint32_t i = 0; i < n; i++) {
        batch.add(tokens.at(i_tok + i), pos0 + (llama_pos) i, seqs, i + 1 == n);
    }
    return llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get());
}

static bool poolshare_decode(llama_context * ctx, const std::vector<llama_token> & tokens, llama_seq_id s, size_t i_tok, uint32_t n, llama_pos pos0) {
    return poolshare_decode_rc(ctx, tokens, { s }, i_tok, n, pos0) == 0;
}

// "same", or per cache (attention, recurrent, indexer) that differs its sizes or differing bytes: an exact comparison, also of exports
// without rows (for a sequence that must be empty)
static std::string poolshare_diff_caches(const poolshare_snap & a, const poolshare_snap & b) {
    std::string res;
    for (int i = 0; i < 3; i++) {
        const std::vector<uint8_t> & x = a.part[i];
        const std::vector<uint8_t> & y = b.part[i];
        std::string d;
        if (x.empty() || y.empty()) {
            d = "no export (" + std::to_string(x.size()) + " and " + std::to_string(y.size()) + " bytes)";
        } else if (x.size() != y.size()) {
            d = "size " + std::to_string(x.size()) + " -> " + std::to_string(y.size());
        } else if (x != y) {
            size_t n = 0;
            for (size_t j = 0; j < x.size(); j++) {
                n += x[j] != y[j];
            }
            d = std::to_string(n) + " of " + std::to_string(x.size()) + " bytes differ";
        }
        if (!d.empty()) {
            res += (res.empty() ? "" : "; ") + std::string(poolshare_parts[i]) + ": " + d;
        }
    }
    return res.empty() ? "same" : res;
}

// "same", or the sizes or the number of differing bytes of two non-empty byte strings
static std::string poolshare_bytes_diff(const std::vector<uint8_t> & a, const std::vector<uint8_t> & b) {
    if (a.empty() || b.empty()) {
        return "no bytes (" + std::to_string(a.size()) + " and " + std::to_string(b.size()) + ")";
    }
    if (a.size() != b.size()) {
        return "size " + std::to_string(a.size()) + " -> " + std::to_string(b.size());
    }
    size_t n = 0;
    for (size_t i = 0; i < a.size(); i++) {
        n += a[i] != b[i];
    }
    return n == 0 ? "same" : std::to_string(n) + " of " + std::to_string(a.size()) + " bytes differ";
}

// the offset of the valid position in the k-pool record of a public state of seq: the state must hold the record magic "QKPP" once,
// followed by a version, the size 28, five header words with one entry, then seq and the position (else the fixture is broken)
static size_t poolshare_record_off(const std::vector<uint8_t> & st, llama_seq_id seq) {
    static const uint8_t magic[4] = { 'Q', 'K', 'P', 'P' };
    size_t off = 0;
    int    n   = 0;
    for (size_t i = 0; i + sizeof(magic) <= st.size(); i++) {
        if (memcmp(st.data() + i, magic, sizeof(magic)) == 0) {
            off = i;
            n++;
        }
    }
    uint32_t w[8] = {}; // version, size, kpool, key size, row size, order mode, n, seq
    if (n == 1 && off + 40 <= st.size()) {
        memcpy(w, st.data() + off + 4, sizeof(w));
    }
    if (n != 1 || off + 40 > st.size() || w[1] != 28 || w[6] != 1 || (int32_t) w[7] != seq) {
        throw std::runtime_error("the state of sequence " + std::to_string(seq) + " does not hold one k-pool record of it (" +
            std::to_string(n) + " record magics in " + std::to_string(st.size()) + " bytes)");
    }
    return off + 36;
}

static llama_pos poolshare_record(const std::vector<uint8_t> & st, llama_seq_id seq) {
    llama_pos res;
    memcpy(&res, st.data() + poolshare_record_off(st, seq), sizeof(res));
    return res;
}

// the logits of the last output of the last call
// the pooled keys of the pools of seq in every indexer layer, in pool order (the layout of the last ubatch)
static std::vector<uint8_t> poolshare_pooled(llama_context * ctx, llama_seq_id seq) {
    llama_synchronize(ctx);
    const llama_memory_hybrid_idx * mem = poolshare_mem(ctx);
    std::vector<uint8_t> res;
    for (const uint32_t il : mem->get_mem_idx()->get_layer_ids()) {
        const std::vector<uint8_t> r = mem->kpool_pooled_rows(seq, (int32_t) il);
        res.insert(res.end(), r.begin(), r.end());
    }
    return res;
}

static std::vector<float> poolshare_logits(llama_context * ctx) {
    const float * l = llama_get_logits_ith(ctx, -1);
    if (l == nullptr) {
        throw std::runtime_error("no logits of the last token");
    }
    return std::vector<float>(l, l + llama_vocab_n_tokens(llama_model_get_vocab(llama_get_model(ctx))));
}

// the same bits (a float comparison takes -0 for 0 and never a NaN for itself)
static bool poolshare_same_bits(const std::vector<float> & a, const std::vector<float> & b) {
    return !a.empty() && a.size() == b.size() && memcmp(a.data(), b.data(), a.size()*sizeof(float)) == 0;
}

// the abort callback of a call of seq whose second piece ends at pos_last: once the memory holds pos_last of seq (the second piece is
// placed), it aborts at its at-th call (one per node the CPU computes), at < 0: at half the calls of the first piece
struct poolshare_abort {
    llama_context * ctx       = nullptr;
    llama_seq_id    seq       = 0;
    llama_pos       pos_last  = 0;
    int64_t         at        = 1;
    bool            armed     = false;
    llama_pos       pos_first = -1; // the last position of seq before the second piece was placed
    int64_t         n_first   = 0;  // calls before the second piece was placed
    int64_t         n_second  = 0;  // calls after it
    int             n_fired   = 0;
};

static bool poolshare_abort_cb(void * data) {
    auto * ab = (poolshare_abort *) data;
    if (!ab->armed) {
        return false;
    }
    const llama_pos pos = llama_memory_seq_pos_max(llama_get_memory(ab->ctx), ab->seq);
    if (pos < ab->pos_last) {
        ab->pos_first = std::max(ab->pos_first, pos);
        ab->n_first++;
        return false;
    }
    if (++ab->n_second < (ab->at > 0 ? ab->at : std::max<int64_t>(1, ab->n_first/2))) {
        return false;
    }
    ab->n_fired++;
    return true;
}

// the eval callback of abort-throw: it asks for no data, and throws where poolshare_abort_cb would abort (the asks of a graph come
// before its nodes compute, so the first one of the second piece comes before any node of it)
static bool poolshare_throw_cb(ggml_tensor *, bool ask, void * data) {
    if (ask && poolshare_abort_cb(data)) {
        throw std::runtime_error("poolshare: an exception in the second piece of the call");
    }
    return !ask;
}

// the abort came exactly once, in the second piece, after a first piece that computed and ended at pos_split
static void poolshare_abort_control(const poolshare_abort & ab, const char * name, int rc, llama_pos pos_split) {
    if (ab.n_fired != 1 || ab.n_first == 0 || ab.n_second == 0 || ab.pos_first != pos_split) {
        throw std::runtime_error(std::string(name) + ": the abort did not come once in the second piece of the call (fired " +
            std::to_string(ab.n_fired) + " times, " + std::to_string(ab.n_first) + " calls in the first piece, which ended at " +
            std::to_string(ab.pos_first) + ", " + std::to_string(ab.n_second) + " in the second, rc " + std::to_string(rc) + ")");
    }
}

// other bytes in the pooled half of the rows of the pools of seq in every indexer layer, as rows that a restore cannot trust; seq
// must hold one cell per position from 0, so that its pools are the cells of positions kpool*i .. kpool*i + kpool - 1. Throws when
// these are not the rows the memory reads the pooled keys from (kpool_pooled_rows); returns the rows written
static size_t poolshare_untrust(llama_context * ctx, llama_seq_id seq) {
    llama_synchronize(ctx);
    llama_memory_hybrid_idx * mem = poolshare_mem(ctx);
    const llama_kv_cache * idx = mem->get_mem_idx();
    const uint32_t kpool = mem->get_kpool();
    if (kpool == 0) {
        throw std::runtime_error("the indexer cache has no pools");
    }

    std::vector<size_t> reps; // the global row of the last member of each pool
    llama_pos pos_next = 0;
    for (const auto & [pos, cell] : idx->get_cells(seq).seq_pos_get(seq)) {
        if (pos != pos_next++) {
            throw std::runtime_error("the untrusted rows need one cell per position from 0");
        }
        if ((pos + 1) % (llama_pos) kpool == 0) {
            reps.push_back((size_t) idx->get_stream(seq)*idx->get_size() + cell);
        }
    }

    size_t n = 0;
    for (const uint32_t il : idx->get_layer_ids()) {
        ggml_tensor * k = idx->get_k_storage((int32_t) il);
        // qwen4exp rows are the key, then the pooled key of the same size
        if (k->ne[0] % 2 != 0) {
            throw std::runtime_error("odd indexer row in layer " + std::to_string(il));
        }
        const size_t off   = ggml_row_size(k->type, k->ne[0]/2);
        const size_t n_row = ggml_row_size(k->type, k->ne[0]/2);
        std::vector<uint8_t> rows;
        for (const size_t r : reps) {
            const size_t n0 = rows.size();
            rows.resize(n0 + n_row);
            ggml_backend_tensor_get(k, rows.data() + n0, r*k->nb[1] + off, n_row);
        }
        if (rows.empty() || rows != mem->kpool_pooled_rows(seq, (int32_t) il)) {
            throw std::runtime_error("the untrusted rows are not the pooled keys of the memory in layer " + std::to_string(il));
        }
        // every byte changes, and an F16 or Q8_0 value stays finite
        for (uint8_t & b : rows) {
            b = b == 0x3c ? 0x3d : 0x3c;
        }
        for (size_t i = 0; i < reps.size(); i++) {
            ggml_backend_tensor_set(k, rows.data() + i*n_row, reps[i]*k->nb[1] + off, n_row);
            n++;
        }
    }
    // a write outside a graph drops the compact copies
    mem->kcmp_invalidate();
    return n;
}

// The stale-state channels of a prior occupant on the CPU (class U). One schedule for the request B: 96 prompt tokens in
// 6 calls of 16, then 4 single-token steps, the logits of the last token of each call. The model's indexer top-k is 64 (16 pools of
// kpool 4), so a call of B whose sequence has more than 16 pools runs the SCORED pool path (the lightning indexer reads the pooled keys
// of the pools, then TOP_K, TOP_K_MASK and the attention over the picked pools); the calls before run the dense shallow path: calls
// 5 to 10 are SCORED. Poison: a finite value (100) that a read would show, written into rows of the caches outside a graph.
static constexpr uint32_t PRIOR_N_A = 112, PRIOR_N_B = 96, PRIOR_STEPS = 4, PRIOR_CALLS = PRIOR_N_B/16 + PRIOR_STEPS;
static constexpr size_t   PRIOR_TOK_B = 256; // B's tokens start here in the token list (A's at 0)

// the (position, cell) pairs of seq in the indexer cache
static std::vector<std::pair<llama_pos, uint32_t>> prior_cells(llama_context * ctx, llama_seq_id seq) {
    llama_synchronize(ctx);
    const llama_kv_cache * idx = poolshare_mem(ctx)->get_mem_idx();
    const auto & pc = idx->get_cells(seq).seq_pos_get(seq);
    return std::vector<std::pair<llama_pos, uint32_t>>(pc.begin(), pc.end());
}

// the empty cells of the stream of seq
static std::vector<uint32_t> prior_free_cells(llama_context * ctx, llama_seq_id seq) {
    llama_synchronize(ctx);
    const llama_kv_cache * idx = poolshare_mem(ctx)->get_mem_idx();
    const llama_kv_cells & cells = idx->get_cells(seq);
    std::vector<uint32_t> res;
    for (uint32_t i = 0; i < cells.size(); i++) {
        if (cells.is_empty(i)) {
            res.push_back(i);
        }
    }
    return res;
}

// the poison into the rows of cells (stream of seq): the attention K of every attention layer, and the indexer rows (raw key | pooled
// key) whole or the pooled half only
enum prior_part { PRIOR_ATTN_K = 1, PRIOR_IDX_ROW = 2, PRIOR_IDX_POOLED = 4 };

static void prior_poison(llama_context * ctx, llama_seq_id seq, const std::vector<uint32_t> & cells, int parts) {
    llama_synchronize(ctx);
    llama_memory_hybrid_idx * mem = poolshare_mem(ctx);
    const auto put = [](ggml_tensor * t, size_t row, size_t off, size_t n) {
        std::vector<uint8_t> b(n, 0x3c);
        if (t->type == GGML_TYPE_F16) {
            const ggml_fp16_t h = ggml_fp32_to_fp16(100.0f);
            for (size_t i = 0; i + 2 <= n; i += 2) memcpy(&b[i], &h, 2);
        } else if (t->type == GGML_TYPE_F32) {
            const float f = 100.0f;
            for (size_t i = 0; i + 4 <= n; i += 4) memcpy(&b[i], &f, 4);
        }
        ggml_backend_tensor_set(t, b.data(), row*t->nb[1] + off, n);
    };
    const auto do_cache = [&](const llama_kv_cache * kv, bool pooled_only) {
        const size_t row0 = (size_t) kv->get_stream(seq)*kv->get_size();
        for (const uint32_t il : kv->get_layer_ids()) {
            ggml_tensor * k = kv->get_k_storage((int32_t) il);
            const size_t half = ggml_row_size(k->type, k->ne[0]/2);
            for (const uint32_t c : cells) {
                if (pooled_only) {
                    put(k, row0 + c, half, half); // qwen4exp indexer rows: the key, then the pooled key of the same size
                } else {
                    put(k, row0 + c, 0, ggml_row_size(k->type, k->ne[0]));
                }
            }
        }
    };
    if (parts & PRIOR_ATTN_K) {
        do_cache(mem->get_mem_attn(), false);
    }
    if (parts & (PRIOR_IDX_ROW | PRIOR_IDX_POOLED)) {
        do_cache(mem->get_mem_idx(), !(parts & PRIOR_IDX_ROW));
    }
    // a write outside a graph drops the compact copies
    mem->kcmp_invalidate();
}

// n tokens of tokens[i0..] of seq at positions pos0.. in calls of at most 16
static bool prior_prompt(llama_context * ctx, const std::vector<llama_token> & tokens, llama_seq_id s, size_t i0, uint32_t n, llama_pos pos0) {
    for (uint32_t i = 0; i < n; i += 16) {
        if (!poolshare_decode(ctx, tokens, s, i0 + i, std::min(16u, n - i), pos0 + (llama_pos) i)) {
            return false;
        }
    }
    return true;
}

// the calls of B on seq s from position 0, before(call) first and after(call) once it returned; the logits of each call (empty on a
// failed call)
static std::vector<std::vector<float>> prior_run_b(llama_context * ctx, const std::vector<llama_token> & tokens, llama_seq_id s,
        const std::function<void(uint32_t)> & before, const std::function<void(uint32_t)> & after = {}) {
    std::vector<std::vector<float>> res;
    for (uint32_t c = 0; c < PRIOR_CALLS; c++) {
        before(c);
        const uint32_t n = c < PRIOR_N_B/16 ? 16 : 1;
        const llama_pos pos = c < PRIOR_N_B/16 ? (llama_pos) (16*c) : (llama_pos) (PRIOR_N_B + c - PRIOR_N_B/16);
        if (!poolshare_decode(ctx, tokens, s, PRIOR_TOK_B + (size_t) pos, n, pos)) {
            return {};
        }
        res.push_back(poolshare_logits(ctx));
        if (after) {
            after(c);
        }
    }
    return res;
}

// the calls whose logits differ in bits, "-" for none; a run without every call is "incomplete"
static std::string prior_diff(const std::vector<std::vector<float>> & a, const std::vector<std::vector<float>> & b, uint32_t c0 = 0,
        uint32_t c1 = PRIOR_CALLS) {
    if (a.size() != PRIOR_CALLS || b.size() != PRIOR_CALLS) {
        return "incomplete";
    }
    std::string res;
    for (uint32_t c = c0; c < c1; c++) {
        if (!poolshare_same_bits(a[c], b[c])) {
            res += (res.empty() ? "" : ",") + std::to_string(c + 1);
        }
    }
    return res.empty() ? "-" : res;
}

static llama_model_ptr prior_model(const size_t seed, const float stdev) {
    gguf_context_ptr gguf_ctx = get_gguf_ctx(LLM_ARCH_QWEN4EXP, true);
    gguf_set_val_u32(gguf_ctx.get(), llama_arch_kv_name(LLM_ARCH_QWEN4EXP, LLM_KV_ATTENTION_INDEXER_TOP_K).c_str(), 64);
    return get_model(gguf_ctx.get(), nullptr, seed, stdev, {});
}

// --kpool-h13: B after a prior occupant A on the same cells == B on fresh cells (the CPU class-U arm; the class-F arm
// and the kcompact copies run on gfx1103 only). Arms (unified F16 cache of 256 cells, 2 sequences, flash attention):
//   F  B alone in a fresh context;
//   S  A (114 tokens) on the same sequence, then A removed whole, the empty cells (A's) poisoned in the attention K and
//      the indexer rows, then B: the logits of every call == F, B's cells those of F and every one a cell of A (reclaim-reuse), and B
//      past the top-k (more than 16 pools, the SCORED calls 5 to 10);
//   N  A (112 prompt tokens, then one call of 4) on the other sequence, the last 2 positions of that call removed (a suffix, as a
//      rejected draft), the empty cells poisoned, then B; R  A's 112 prompt tokens and one call of the 2 kept tokens, then B (the same
//      logical start): N == R, the same cells for B, 2 of them A's removed cells;
//   C  the control of S: the attention K rows of B's 96 prompt cells poisoned after its prompt (an injected stale member that B reads):
//      calls 1 to 6 == F, call 7 differs.
static int test_kpool_h13(const size_t seed, const float stdev) {
    poolshare_log pl;
    llama_log_set(poolshare_log_cb, &pl);
    const llama_model_ptr model = prior_model(seed, stdev);
    const std::vector<llama_token> tokens = get_tokens(512, llama_vocab_n_tokens(llama_model_get_vocab(model.get())), seed);
    const poolshare_cfg cfg = poolshare_cfgs[0];
    int n_pass = 0, n_fail = 0;
    const auto check = [&](bool ok, const std::string & what, const std::string & detail) {
        LOG("%s kpool-h13 %s: %s\n", ok ? "PASS" : "FAIL", what.c_str(), detail.c_str());
        (ok ? n_pass : n_fail)++;
    };
    const auto none = [](uint32_t) {};
    const auto cells_of = [](const std::vector<std::pair<llama_pos, uint32_t>> & pc) {
        std::vector<uint32_t> c;
        for (const auto & p : pc) c.push_back(p.second);
        std::sort(c.begin(), c.end());
        return c;
    };

    std::vector<std::vector<float>> rf;
    std::vector<uint32_t> cells_f;
    {
        llama_context_ptr ctx = poolshare_ctx(model.get(), cfg);
        rf = prior_run_b(ctx.get(), tokens, 0, none);
        cells_f = cells_of(prior_cells(ctx.get(), 0));
    }

    // S: A removed whole, B on A's cells
    {
        llama_context_ptr ctx = poolshare_ctx(model.get(), cfg);
        llama_memory_t mem = llama_get_memory(ctx.get());
        bool ok = prior_prompt(ctx.get(), tokens, 0, 0, PRIOR_N_A + 2, 0);
        const std::vector<uint32_t> cells_a = cells_of(prior_cells(ctx.get(), 0));
        ok = ok && llama_memory_seq_rm(mem, 0, -1, -1);
        const std::vector<uint32_t> empty = prior_free_cells(ctx.get(), 0);
        prior_poison(ctx.get(), 0, empty, PRIOR_ATTN_K | PRIOR_IDX_ROW);
        const auto rs = ok ? prior_run_b(ctx.get(), tokens, 0, none) : std::vector<std::vector<float>>();
        const std::vector<uint32_t> cells_s = cells_of(prior_cells(ctx.get(), 0));
        size_t n_reuse = 0;
        for (const uint32_t c : cells_s) n_reuse += std::binary_search(cells_a.begin(), cells_a.end(), c);
        check(ok && prior_diff(rs, rf) == "-", "same-cells", "A " + std::to_string(cells_a.size()) + " cells removed whole, " +
            std::to_string(empty.size()) + " empty cells poisoned; calls of B that differ from B alone: " + (ok ? prior_diff(rs, rf) : "A not placed or removed"));
        check(cells_s == cells_f && n_reuse == cells_s.size() && cells_s.size() == PRIOR_N_B + PRIOR_STEPS, "same-cells-reuse",
            std::to_string(n_reuse) + " of B's " + std::to_string(cells_s.size()) + " cells were A's, the cells of B alone: " + (cells_s == cells_f ? "yes" : "no"));
        const uint32_t n_top_pools = 64/4;
        check(cells_s.size()/4 > n_top_pools && (PRIOR_N_B - 16)/4 > n_top_pools && (PRIOR_N_B - 32)/4 <= n_top_pools, "same-cells-scored",
            std::to_string(cells_s.size()/4) + " pools of B at the end, more than the 16 of the top-k from call 5 on");
    }

    // N: A on the other sequence, the last 2 of its last call removed; R: A without them
    {
        std::vector<std::vector<float>> rn, rr;
        std::vector<uint32_t> cells_n, cells_r, freed;
        bool ok = true;
        {
            llama_context_ptr ctx = poolshare_ctx(model.get(), cfg);
            ok = prior_prompt(ctx.get(), tokens, 1, 0, PRIOR_N_A, 0) && poolshare_decode(ctx.get(), tokens, 1, PRIOR_N_A, 4, (llama_pos) PRIOR_N_A);
            for (const auto & [pos, cell] : prior_cells(ctx.get(), 1)) {
                if (pos >= (llama_pos) PRIOR_N_A + 2) freed.push_back(cell);
            }
            ok = ok && llama_memory_seq_rm(llama_get_memory(ctx.get()), 1, (llama_pos) PRIOR_N_A + 2, -1);
            prior_poison(ctx.get(), 0, prior_free_cells(ctx.get(), 0), PRIOR_ATTN_K | PRIOR_IDX_ROW);
            if (ok) rn = prior_run_b(ctx.get(), tokens, 0, none);
            cells_n = cells_of(prior_cells(ctx.get(), 0));
        }
        {
            llama_context_ptr ctx = poolshare_ctx(model.get(), cfg);
            if (prior_prompt(ctx.get(), tokens, 1, 0, PRIOR_N_A, 0) && poolshare_decode(ctx.get(), tokens, 1, PRIOR_N_A, 2, (llama_pos) PRIOR_N_A)) {
                rr = prior_run_b(ctx.get(), tokens, 0, none);
            }
            cells_r = cells_of(prior_cells(ctx.get(), 0));
        }
        std::sort(freed.begin(), freed.end());
        size_t n_reuse = 0;
        for (const uint32_t c : cells_n) n_reuse += std::binary_search(freed.begin(), freed.end(), c);
        check(ok && prior_diff(rn, rr) == "-", "neighbor", std::string("A's suffix of 2 removed, the empty cells poisoned; calls of B that differ from ") +
            "B after A without them: " + (ok ? prior_diff(rn, rr) : "A not placed or its suffix not removed"));
        check(cells_n == cells_r && n_reuse == 2 && freed.size() == 2, "neighbor-reuse", std::to_string(n_reuse) + " of B's cells were A's removed cells (of " +
            std::to_string(freed.size()) + "), the cells of the reference: " + (cells_n == cells_r ? "yes" : "no"));
    }

    // C: the control, a stale value in members B reads
    {
        llama_context_ptr ctx = poolshare_ctx(model.get(), cfg);
        bool ok = prior_prompt(ctx.get(), tokens, 0, 0, PRIOR_N_A + 2, 0) && llama_memory_seq_rm(llama_get_memory(ctx.get()), 0, -1, -1);
        llama_context * c = ctx.get();
        const auto rc = ok ? prior_run_b(c, tokens, 0, [&](uint32_t call) {
            if (call == PRIOR_N_B/16) {
                prior_poison(c, 0, cells_of(prior_cells(c, 0)), PRIOR_ATTN_K);
            }
        }) : std::vector<std::vector<float>>();
        const std::string before = prior_diff(rc, rf, 0, PRIOR_N_B/16), at = prior_diff(rc, rf, PRIOR_N_B/16, PRIOR_N_B/16 + 1);
        check(ok && before == "-" && at == std::to_string(PRIOR_N_B/16 + 1), "control-stale-member",
            "calls 1 to 6 that differ from B alone: " + before + "; call 7 after the K rows of B's prompt were poisoned differs: " + (at == "-" ? "no" : "yes"));
    }

    llama_log_set(nullptr, nullptr);
    LOG("qwen4exp kpool h13: %d checks, %d failed\n", n_pass + n_fail, n_fail);
    return n_fail == 0 ? 0 : 1;
}

// the cells of the stream of seq that are the rep of no pool of a live sequence (the last member of a complete pool: one cell per
// position from 0, so the positions 3, 7, ... of each sequence), and the reps of seq
static std::vector<uint32_t> prior_non_rep(llama_context * ctx, llama_seq_id seq, std::vector<uint32_t> * reps_of_seq = nullptr) {
    llama_synchronize(ctx);
    llama_memory_hybrid_idx * mem = poolshare_mem(ctx);
    const llama_kv_cache * idx = mem->get_mem_idx();
    const llama_kv_cells & cells = idx->get_cells(seq);
    const uint32_t kpool = mem->get_kpool();
    std::vector<uint8_t> rep(cells.size(), 0);
    for (llama_seq_id s = 0; s < (llama_seq_id) idx->get_n_seq_max(); s++) {
        llama_pos pos_next = 0;
        for (const auto & [pos, cell] : idx->get_cells(s).seq_pos_get(s)) {
            if (pos != pos_next++) {
                throw std::runtime_error("the reps need one cell per position from 0");
            }
            if ((pos + 1) % (llama_pos) kpool == 0) {
                rep[cell] = 1;
                if (reps_of_seq != nullptr && s == seq) reps_of_seq->push_back(cell);
            }
        }
    }
    std::vector<uint32_t> res;
    for (uint32_t i = 0; i < cells.size(); i++) {
        if (!rep[i]) res.push_back(i);
    }
    return res;
}

// The new-pool scatters of the calls of B as they run: the eval callback stops at every set_rows of the fresh pooled keys
// (indexer_pool_k_new) and reads its rep cells (new_pool_rep: the pools the call completes first, then the padded entries) together
// with the owner of each of those cells in the indexer cache at that moment. One list per scatter (every QSA layer scatters the list).
struct pad1_rep {
    int64_t   cell;
    int32_t   n_owner; // the sequences that hold the cell, 0 for an empty cell
    int32_t   seq;     // the first of them, -1 for none
    llama_pos pos;     // its position, -1 for an empty cell
};

struct pad1_scatters {
    llama_context * ctx = nullptr;
    std::vector<std::vector<pad1_rep>> lists;
};

// the owner of cell c of the one stream of the unified indexer cache, as the scatter of a call finds it
static pad1_rep pad1_owner(llama_context * ctx, int64_t c) {
    const llama_kv_cache * idx = poolshare_mem(ctx)->get_mem_idx();
    const llama_kv_cells & kc  = idx->get_cells(0);
    pad1_rep r = { c, -1, -1, -1 };
    if (c >= 0 && c < (int64_t) kc.size()) {
        r.n_owner = kc.is_empty((uint32_t) c) ? 0 : kc.seq_count((uint32_t) c);
        for (llama_seq_id s = 0; s < (llama_seq_id) idx->get_n_seq_max() && r.n_owner > 0 && r.seq < 0; s++) {
            if (kc.seq_has((uint32_t) c, s)) {
                r.seq = s;
            }
        }
        r.pos = r.n_owner > 0 ? kc.pos_get((uint32_t) c) : -1;
    }
    return r;
}

static bool pad1_scatter_cb(ggml_tensor * t, bool ask, void * user_data) {
    const bool scatter = t->op == GGML_OP_SET_ROWS && t->src[0] != nullptr && t->src[1] != nullptr &&
        strncmp(t->src[0]->name, "indexer_pool_k_new", strlen("indexer_pool_k_new")) == 0;
    if (ask) {
        return scatter;
    }
    if (!scatter) {
        return true;
    }
    auto * ps = (pad1_scatters *) user_data;
    const ggml_tensor * idxs = t->src[1];
    std::vector<int64_t> cells(ggml_nelements(idxs), -1);
    if (idxs->type == GGML_TYPE_I64) {
        ggml_backend_tensor_get(idxs, cells.data(), 0, ggml_nbytes(idxs));
    }
    std::vector<pad1_rep> list;
    for (const int64_t c : cells) {
        list.push_back(pad1_owner(ps->ctx, c));
    }
    ps->lists.push_back(std::move(list));
    return true;
}

// The binding of the scatters of one run of B (prior_run_b, its after hook): per call every scatter has the same list, the list starts
// with the reps of the pools the call completes (B's cells at the positions 3, 7, ... of the call, in that order), and the padded
// entries after them take empty cells, each its own.
struct pad1_binding {
    uint32_t n_calls = 0, n_calls_scatter = 0, n_same = 0, n_real_ok = 0;
    uint32_t n_pad = 0, n_pad_empty = 0, n_pad_own = 0, n_pad_other = 0, n_pad_bad = 0, n_pad_dup = 0;
    std::string pads; // per call the padded cells: cell (empty) / cell (seq s pos p)

    void add(llama_context * ctx, const pad1_scatters & ps, llama_seq_id s_b, uint32_t call) {
        n_calls++;
        if (ps.lists.empty()) {
            pads += " c" + std::to_string(call + 1) + ": no scatter;";
            return;
        }
        n_calls_scatter++;
        const auto & l = ps.lists[0];
        bool same = true;
        for (const auto & o : ps.lists) {
            same = same && o.size() == l.size() && std::equal(o.begin(), o.end(), l.begin(), [](const pad1_rep & a, const pad1_rep & b) {
                return a.cell == b.cell;
            });
        }
        n_same += same;
        // the call's positions (prior_run_b) and the cells of B at its pool ends
        const uint32_t n = call < PRIOR_N_B/16 ? 16 : 1;
        const llama_pos p0 = call < PRIOR_N_B/16 ? (llama_pos) (16*call) : (llama_pos) (PRIOR_N_B + call - PRIOR_N_B/16);
        const uint32_t kpool = poolshare_mem(ctx)->get_kpool();
        std::vector<int64_t> real;
        for (const auto & [pos, cell] : prior_cells(ctx, s_b)) {
            if (pos >= p0 && pos < p0 + (llama_pos) n && (pos + 1) % (llama_pos) kpool == 0) {
                real.push_back(cell);
            }
        }
        bool real_ok = l.size() >= real.size();
        for (size_t i = 0; real_ok && i < real.size(); i++) {
            real_ok = l[i].cell == real[i] && l[i].n_owner == 1 && l[i].seq == s_b;
        }
        n_real_ok += real_ok;
        pads += " c" + std::to_string(call + 1) + ":";
        std::vector<int64_t> seen;
        for (size_t i = real.size(); i < l.size(); i++) {
            const pad1_rep & r = l[i];
            n_pad++;
            n_pad_empty += r.n_owner == 0;
            n_pad_own   += r.n_owner > 0 && r.seq == s_b;
            n_pad_other += r.n_owner > 0 && r.seq != s_b;
            n_pad_bad   += r.n_owner < 0;
            n_pad_dup   += std::find(seen.begin(), seen.end(), r.cell) != seen.end();
            seen.push_back(r.cell);
            pads += " " + std::to_string(r.cell) + (r.n_owner == 0 ? " (empty)" : r.n_owner < 0 ? " (outside the stream)" :
                " (seq " + std::to_string(r.seq) + " pos " + std::to_string(r.pos) + ")");
        }
        pads += real_ok ? ";" : " [the real entries are not B's completed pools];";
    }
};

// --kpool-pad1: PAD-1, the model part on the CPU (class U; the class-F arm and the device mutants run on gfx1103). The re-pool
// of a call pads its list of new pools to a stable bound with entries that re-pool no pool; the scatter of such an entry writes the
// pooled half of its cell. A padded entry takes an empty cell of its own (past the last used cell, then the holes), never a cell of a
// sequence: B's pads do not land in B's cells nor in A's, also not in non-rep cells. Binding: the eval callback reads the rep cells of
// every new-pool scatter of B's calls where it runs (pad1_scatters) and the owner of each of those cells at that moment; the padded
// entries (after the reps of the pools the call completes) must be empty cells, each its own. The judge has a control: a list of B's
// last call with padded entries put on a live cell of A and of B must count them there.
// Output experiment (no binding: cpy_k and the scatter of a call can overwrite a poisoned slot before the selection reads it): before
// every call of B (the schedule of --kpool-h13) the pooled half of every non-rep cell of the stream is poisoned (100), A's and B's live
// non-rep cells and the empty cells, so a read of one of them that survives the call's own writes would show in B's logits. Arms
// (unified F16, 2 sequences, the scatter callback in every context):
//   P0 B alone, no poison;  P1 B alone, poisoned;  P2 A (112 tokens) on the other sequence first, then B poisoned;
//   PA A alone, then one step of A; P2 then that step of A (A reads its pools after B's calls and the poison of its non-rep cells);
//   PC the control of the experiment: B alone, the pooled half of B's reps poisoned before each SCORED call (5 to 10).
// Checks: P1 == P0 and P2 == P0 at all 10 calls; the binding in P1 and P2: 10 calls, each with one list in all its scatters that starts
// with B's completed pools, 9 padded entries (calls 1 to 6: 4 complete pools, a bound of 16/4 + 1 = 5, one pad; calls 7 to 9: none
// complete, a bound of 1, one pad; call 10: one complete pool, no pad), every one an empty cell, none on a cell of A; the judge control;
// A's step in P2 == PA; PC: calls 1 to 4 == P0 and at least one SCORED call differs.
static int test_kpool_pad1(const size_t seed, const float stdev) {
    poolshare_log pl;
    llama_log_set(poolshare_log_cb, &pl);
    const llama_model_ptr model = prior_model(seed, stdev);
    const std::vector<llama_token> tokens = get_tokens(512, llama_vocab_n_tokens(llama_model_get_vocab(model.get())), seed);
    const poolshare_cfg cfg = poolshare_cfgs[0];
    int n_pass = 0, n_fail = 0;
    const auto check = [&](bool ok, const std::string & what, const std::string & detail) {
        LOG("%s kpool-pad1 %s: %s\n", ok ? "PASS" : "FAIL", what.c_str(), detail.c_str());
        (ok ? n_pass : n_fail)++;
    };
    pad1_scatters ps;
    const auto ctx_cb = [&]() {
        llama_context_ptr ctx = poolshare_ctx(model.get(), cfg, 16, pad1_scatter_cb, &ps);
        ps.ctx = ctx.get();
        ps.lists.clear();
        return ctx;
    };
    const uint32_t n_pad_want = 9;

    std::vector<std::vector<float>> r0, r1, r2, rc;
    pad1_binding b1, b2, bctl;
    std::vector<float> a2, aa;
    {
        llama_context_ptr ctx = ctx_cb();
        r0 = prior_run_b(ctx.get(), tokens, 0, [](uint32_t) {});
    }
    {
        llama_context_ptr ctx = ctx_cb();
        llama_context * c = ctx.get();
        r1 = prior_run_b(c, tokens, 0, [&](uint32_t) { prior_poison(c, 0, prior_non_rep(c, 0), PRIOR_IDX_POOLED); ps.lists.clear(); },
            [&](uint32_t call) { b1.add(c, ps, 0, call); });
    }
    {
        llama_context_ptr ctx = ctx_cb();
        llama_context * c = ctx.get();
        if (prior_prompt(c, tokens, 1, 0, PRIOR_N_A, 0)) {
            r2 = prior_run_b(c, tokens, 0, [&](uint32_t) { prior_poison(c, 0, prior_non_rep(c, 0), PRIOR_IDX_POOLED); ps.lists.clear(); },
                [&](uint32_t call) { b2.add(c, ps, 0, call); });
            // the control of the judge: the list of B's last call (its one completed pool) with two padded entries put on live cells,
            // A's position 0 and B's position 0; the judge must count one on a cell of A and one on a cell of B
            if (!r2.empty()) {
                pad1_scatters ctl;
                ctl.ctx = c;
                std::vector<pad1_rep> l;
                for (const auto & [pos, cell] : prior_cells(c, 0)) {
                    if (pos == (llama_pos) (PRIOR_N_B + PRIOR_STEPS - 1)) l.push_back(pad1_owner(c, cell));
                }
                for (const llama_seq_id s : { 1, 0 }) {
                    for (const auto & [pos, cell] : prior_cells(c, s)) {
                        if (pos == 0) l.push_back(pad1_owner(c, cell));
                    }
                }
                ctl.lists.push_back(l);
                bctl.add(c, ctl, 0, PRIOR_CALLS - 1);
            }
            if (poolshare_decode(c, tokens, 1, PRIOR_N_A, 1, (llama_pos) PRIOR_N_A)) a2 = poolshare_logits(c);
        }
    }
    {
        llama_context_ptr ctx = ctx_cb();
        llama_context * c = ctx.get();
        if (prior_prompt(c, tokens, 1, 0, PRIOR_N_A, 0) && poolshare_decode(c, tokens, 1, PRIOR_N_A, 1, (llama_pos) PRIOR_N_A)) {
            aa = poolshare_logits(c);
        }
    }
    {
        llama_context_ptr ctx = ctx_cb();
        llama_context * c = ctx.get();
        rc = prior_run_b(c, tokens, 0, [&](uint32_t call) {
            if (call >= 4) {
                std::vector<uint32_t> reps;
                prior_non_rep(c, 0, &reps);
                prior_poison(c, 0, reps, PRIOR_IDX_POOLED);
            }
        });
    }
    check(prior_diff(r1, r0) == "-", "alone", "calls of B (non-rep pooled slots poisoned before each call) that differ from B unpoisoned: " + prior_diff(r1, r0));
    check(prior_diff(r2, r0) == "-", "after-a", "calls of B after A (A's and B's non-rep pooled slots and the empty cells poisoned) that differ from B alone: " + prior_diff(r2, r0));
    for (const auto & [arm, b] : { std::make_pair(std::string("alone"), &b1), std::make_pair(std::string("after-a"), &b2) }) {
        check(b->n_calls == PRIOR_CALLS && b->n_calls_scatter == PRIOR_CALLS && b->n_same == PRIOR_CALLS && b->n_real_ok == PRIOR_CALLS,
            "scatter-" + arm, std::to_string(b->n_calls) + " calls of B, " + std::to_string(b->n_calls_scatter) + " with a new-pool scatter, " +
            std::to_string(b->n_same) + " with one list in all its scatters, " + std::to_string(b->n_real_ok) + " whose list starts with B's completed pools");
        check(b->n_pad == n_pad_want && b->n_pad_empty == b->n_pad && b->n_pad_own == 0 && b->n_pad_bad == 0 && b->n_pad_dup == 0,
            "pads-empty-" + arm, std::to_string(b->n_pad) + " padded entries (want " + std::to_string(n_pad_want) + "): " +
            std::to_string(b->n_pad_empty) + " on an empty cell, " + std::to_string(b->n_pad_own) + " on a live cell of B, " +
            std::to_string(b->n_pad_other) + " on a live cell of A, " + std::to_string(b->n_pad_bad) + " outside the stream, " +
            std::to_string(b->n_pad_dup) + " repeated;" + b->pads);
    }
    check(bctl.n_real_ok == 1 && bctl.n_pad == 2 && bctl.n_pad_other == 1 && bctl.n_pad_own == 1 && bctl.n_pad_empty == 0, "judge-control",
        "a list of B's last call with its padded entries put on A's and B's cells at position 0: " + std::to_string(bctl.n_pad_other) +
        " counted on a live cell of A, " + std::to_string(bctl.n_pad_own) + " on a live cell of B, " + std::to_string(bctl.n_pad_empty) +
        " on an empty cell;" + bctl.pads);
    check(b2.n_pad > 0 && b2.n_pad_other == 0, "pads-not-in-a", "padded entries of B's calls on a live cell of A: " + std::to_string(b2.n_pad_other) +
        " of " + std::to_string(b2.n_pad));
    check(!a2.empty() && poolshare_same_bits(a2, aa), "a-after-b", std::string("A's step after B's calls (and the poison of A's non-rep pooled slots) == A's step without B: ") +
        (a2.empty() || aa.empty() ? "not run" : poolshare_same_bits(a2, aa) ? "yes" : "no"));
    const std::string dense = prior_diff(rc, r0, 0, 4), scored = prior_diff(rc, r0, 4, PRIOR_CALLS);
    check(dense == "-" && scored != "-" && scored != "incomplete", "control-rep", "B's rep pooled slots poisoned before calls 5 to 10: calls 1 to 4 that differ: " + dense +
        ", SCORED calls that differ: " + scored);

    llama_log_set(nullptr, nullptr);
    LOG("qwen4exp kpool pad1: %d checks, %d failed\n", n_pass + n_fail, n_fail);
    return n_fail == 0 ? 0 : 1;
}

static llama_context * poolshare_cp_ctx = nullptr;
static int             poolshare_cp_fd  = -1;

// the size and a hash of each part of the memory of seq (all of it if seq < 0), "size:hash" per part
static std::string poolshare_sums(llama_context * ctx, llama_seq_id seq) {
    const poolshare_snap snap = poolshare_export(ctx, seq);
    std::string res;
    for (const std::vector<uint8_t> & part : snap.part) {
        uint64_t h = 1469598103934665603ULL;
        for (const uint8_t b : part) {
            h = (h ^ b) * 1099511628211ULL;
        }
        char buf[64];
        snprintf(buf, sizeof(buf), "%s%zu:%016" PRIx64, res.empty() ? "" : " ", part.size(), h);
        res += buf;
    }
    return res;
}

// the abort of seq_cp: the memory at that point and the message
static void poolshare_cp_abort(const char * msg) {
    const std::string sums = poolshare_sums(poolshare_cp_ctx, -1);
    dprintf(poolshare_cp_fd, "abort %s\nmessage %s\n", sums.c_str(), msg);
}

// P at positions 0..7 and C with 4 tokens of its own at 0..3, then seq_cp(P, C) (the order pools of C would rank two cells at one
// position by their index): it must abort before any cache changes. The memory goes to the fd before the call and at the abort
static int test_poolshare_cp_child(const size_t seed, const float stdev, const int fd, const int i_cfg) {
    // the abort can cut a line of this process's log: its own output goes to /dev/null, the results to fd
    const int fd_null = open("/dev/null", O_WRONLY);
    if (fd_null >= 0) {
        fflush(stdout);
        fflush(stderr);
        dup2(fd_null, STDOUT_FILENO);
        dup2(fd_null, STDERR_FILENO);
        close(fd_null);
    }
    if (i_cfg < 0 || i_cfg >= (int) std::size(poolshare_cfgs)) {
        return 1;
    }

    gguf_context_ptr gguf_ctx = get_gguf_ctx(LLM_ARCH_QWEN4EXP, true);
    llama_model_ptr model = get_model(gguf_ctx.get(), nullptr, seed, stdev, {});
    const uint32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));
    const std::vector<llama_token> tokens = get_tokens(64, n_vocab, seed);
    llama_context_ptr ctx = poolshare_ctx(model.get(), poolshare_cfgs[i_cfg]);
    dprintf(fd, "empty %s\n", poolshare_sums(ctx.get(), 1).c_str());
    if (!poolshare_decode(ctx.get(), tokens, 0, 0, 8, 0) || !poolshare_decode(ctx.get(), tokens, 1, 16, 4, 0)) {
        return 1;
    }
    poolshare_cp_ctx = ctx.get();
    poolshare_cp_fd  = fd;
    dprintf(fd, "before %s\n", poolshare_sums(ctx.get(), -1).c_str());
    ggml_set_abort_callback(poolshare_cp_abort);
    llama_memory_seq_cp(llama_get_memory(ctx.get()), 0, 1, -1, -1);
    ggml_set_abort_callback(nullptr);
    dprintf(fd, "returned %s\n", poolshare_sums(ctx.get(), -1).c_str());
    return 0;
}

// the field of the "key value" line of a child's output, empty if no line starts with the key; a key on more than one line
// throws (the fixture is broken)
static std::string poolshare_field(const std::string & out, const std::string & key) {
    std::string res;
    int n = 0;
    size_t a = 0;
    while (a < out.size()) {
        const size_t e = std::min(out.find('\n', a), out.size());
        if (out.compare(a, key.size() + 1, key + " ") == 0) {
            res = out.substr(a + key.size() + 1, e - a - key.size() - 1);
            n++;
        }
        a = e + 1;
    }
    if (n > 1) {
        throw std::runtime_error("the seq_cp child wrote the record '" + key + "' " + std::to_string(n) + " times");
    }
    return res;
}

using poolshare_sums_t = std::vector<std::pair<size_t, std::string>>;

// the 4 fields "<size>:<16 hex digits>" of a digest record of the seq_cp child; anything else throws (the fixture is broken)
static poolshare_sums_t poolshare_sums_parse(const std::string & s, const char * what) {
    poolshare_sums_t res;
    size_t a = 0;
    while (a < s.size()) {
        size_t e = s.find(' ', a);
        e = e == std::string::npos ? s.size() : e;
        const std::string f = s.substr(a, e - a);
        const size_t c = f.find(':');
        const bool ok = c != std::string::npos && c > 0 && c <= 19 && f.size() == c + 17 &&
            f.find_first_not_of("0123456789") == c && f.find_first_not_of("0123456789abcdef", c + 1) == std::string::npos;
        if (!ok) {
            throw std::runtime_error(std::string("malformed digest of the seq_cp child (") + what + "): '" + s + "'");
        }
        res.emplace_back(std::stoull(f.substr(0, c)), f.substr(c + 1));
        a = e + 1;
    }
    if (res.size() != 4) {
        throw std::runtime_error(std::string("the seq_cp child wrote ") + std::to_string(res.size()) + " digests (" + what + "), not 4");
    }
    return res;
}

// "same" when the memory at the abort is the memory before the call, every part longer than the part of an empty sequence;
// else what differs, per part
static std::string poolshare_sums_diff(const poolshare_sums_t & b, const poolshare_sums_t & x, const poolshare_sums_t & z) {
    std::string res;
    for (int i = 0; i < 4; i++) {
        std::string d;
        if (b[i].first <= z[i].first || x[i].first <= z[i].first) {
            d = "no rows";
        } else if (b[i] != x[i]) {
            d = std::to_string(b[i].first) + ":" + b[i].second + " -> " + std::to_string(x[i].first) + ":" + x[i].second;
        }
        if (!d.empty()) {
            res += (res.empty() ? "" : "; ") + std::string(poolshare_parts[i]) + ": " + d;
        }
    }
    return res.empty() ? "same" : res;
}

// the seq_cp child of config i_cfg ends by SIGABRT with the message of the check, and the memory at the abort is the memory before
// the call. The baselines are read first; a child that returned from seq_cp (exit 0, no record at an abort) fails the memory check;
// a child that lost the record at the abort, or wrote a record twice or malformed, throws (the fixture is broken)
static void poolshare_cp_arm(const char * self, const size_t seed, const float stdev, const int i_cfg,
        const std::function<void(bool, const std::string &)> & check) {
    int status = 0;
    const std::string out = run_check_child(self, "--poolshare-cp-child", seed, stdev, {}, { std::to_string(i_cfg) }, false, &status);
    const std::string s_empty  = poolshare_field(out, "empty");
    const std::string s_before = poolshare_field(out, "before");
    if (s_empty.empty() || s_before.empty()) {
        throw std::runtime_error("the seq_cp child did not reach the call (wait status " + std::to_string(status) + ")");
    }
    const poolshare_sums_t z = poolshare_sums_parse(s_empty,  "empty");
    const poolshare_sums_t b = poolshare_sums_parse(s_before, "before");
    const std::string s_at = poolshare_field(out, "abort");
    const std::string msg  = poolshare_field(out, "message");
    const bool returned = !poolshare_field(out, "returned").empty();
    const bool sig = WIFSIGNALED(status) && WTERMSIG(status) == SIGABRT;
    check(sig, "seq_cp(0, 1) into C with cells of its own: the child " +
        (WIFSIGNALED(status) ? "ends by signal " + std::to_string(WTERMSIG(status)) : "exits with " + std::to_string(WEXITSTATUS(status))) +
        (returned ? " after seq_cp returned" : ""));
    check(msg.find("seq_cp into a non-empty sequence") != std::string::npos, "abort message: " + (msg.empty() ? std::string("none") : msg));
    if (returned && s_at.empty() && WIFEXITED(status) && WEXITSTATUS(status) == 0) {
        check(false, "memory at the abort: none, seq_cp returned");
        return;
    }
    if (returned || s_at.empty()) {
        throw std::runtime_error("the seq_cp child lost the record of the memory at the abort (wait status " + std::to_string(status) +
            (returned ? ", seq_cp returned" : "") + ")");
    }
    const std::string diff = poolshare_sums_diff(b, poolshare_sums_parse(s_at, "abort"), z);
    check(diff == "same", "memory at the abort: " + diff);
}

// prep-throw: P at 0..7, then a call of 16 tokens (two ubatches of 8) of P at 8..23 (is_new 0) or of the new sequence C at 0..15
// (is_new 1). Each allocation of init_batch fails once in turn, and the memory must be as it was after each; the call then decodes as
// in a context without the failures. A child process: a restore that breaks the cells can crash it. Results to fd
static int test_poolshare_prep_child(const size_t seed, const float stdev, const int fd, const int i_cfg, const int is_new) {
    const int fd_null = open("/dev/null", O_WRONLY);
    if (fd_null >= 0) {
        fflush(stdout);
        fflush(stderr);
        dup2(fd_null, STDOUT_FILENO);
        dup2(fd_null, STDERR_FILENO);
        close(fd_null);
    }
    if (i_cfg < 0 || i_cfg >= (int) std::size(poolshare_cfgs) || (is_new != 0 && is_new != 1)) {
        return 1;
    }

    gguf_context_ptr gguf_ctx = get_gguf_ctx(LLM_ARCH_QWEN4EXP, true);
    llama_model_ptr model = get_model(gguf_ctx.get(), nullptr, seed, stdev, {});
    const uint32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));
    const std::vector<llama_token> tokens = get_tokens(64, n_vocab, seed);
    const llama_seq_id s    = is_new ? 1 : 0;
    const llama_pos    pos0 = is_new ? 0 : 8;

    llama_context_ptr ref = poolshare_ctx(model.get(), poolshare_cfgs[i_cfg], 8);
    llama_context_ptr ctx = poolshare_ctx(model.get(), poolshare_cfgs[i_cfg], 8);
    for (llama_context * lc : { ref.get(), ctx.get() }) {
        if (!poolshare_decode(lc, tokens, 0, 0, 8, 0)) {
            return 1;
        }
    }
    if (poolshare_decode_rc(ref.get(), tokens, { s }, 16, 16, pos0) != 0) {
        return 1;
    }
    const poolshare_snap empty = poolshare_export(ctx.get(), 1);

    common_batch batch(ctx.get());
    for (uint32_t i = 0; i < 16; i++) {
        batch.add(tokens[16 + i], pos0 + (llama_pos) i, s, i == 15);
    }
    llama_batch_allocr balloc((uint32_t) batch.get()->n_pos_per_embd);
    if (!balloc.init(*batch.get(), *llama_model_get_vocab(model.get()), false)) {
        return 1;
    }
    llama_memory_i * mem = llama_get_memory(ctx.get());
    const poolshare_snap before = poolshare_export(ctx.get(), -1);

    // allocation k fails in call k, until a call makes fewer than k allocations: then each one has failed once
    int64_t k       = 0;
    int64_t n_threw = 0;
    for (;;) {
        k++;
        bool threw = false;
        int  status  = -1;
        int  n_first = -1;
        poolshare_alloc = { k, 0 };
        try {
            llama_memory_context_ptr mctx = mem->init_batch(balloc, 8, false);
            status  = (int) mctx->get_status();
            n_first = mctx->get_status() == LLAMA_MEMORY_STATUS_SUCCESS ? (int) mctx->get_ubatch().n_tokens : -1;
        } catch (...) {
            threw = true;
        }
        const int64_t n_alloc = poolshare_alloc.n;
        poolshare_alloc = {};
        if (n_alloc < k) {
            dprintf(fd, "split status %d, first ubatch %d of 16 tokens\n", status, n_first);
            break;
        }
        n_threw += threw;
        const std::string d = poolshare_diff(before, poolshare_export(ctx.get(), -1), empty);
        if (d != "same") {
            dprintf(fd, "differ %lld: %s\n", (long long) k, d.c_str());
            return 0;
        }
    }
    dprintf(fd, "sweep %lld %lld\n", (long long) (k - 1), (long long) n_threw);

    const int rc = poolshare_decode_rc(ctx.get(), tokens, { s }, 16, 16, pos0);
    const std::string d = rc == 0 ? poolshare_diff(poolshare_export(ref.get(), -1), poolshare_export(ctx.get(), -1), empty) : "-";
    dprintf(fd, "after rc %d, usable %s, memory vs a context without the failures: %s\n", rc, llama_context_usable(ctx.get()) ? "true" : "false",
        d.c_str());
    return 0;
}

// seq-get-alloc (child): allocation k of a state save of sequence 0 fails, for k = 1, 2, .. until a save makes fewer than k allocations
// (then each allocation of the save has failed once). The saves: 0 llama_state_seq_get_data_ext() into one buffer, 1 the same with
// LLAMA_STATE_SEQ_FLAGS_STAGED (one block), 2 llama_state_seq_get_data_blocks() with STAGED in blocks of 256 bytes (the prompt cache
// of llama-server), 3 common_prompt_checkpoint::update_tgt() with PARTIAL_ONLY (a context checkpoint of llama-server). Lines:
// "sweep <saves> <failed> <full>", "bad <k>: <what>" at the first save that is neither a failure (0 with an error line; 3: an
// exception) nor the bytes of a save without a failure, or after which the memory differs, and "after <...>".
static std::string poolshare_get_err; // the last "error saving state" line

static void poolshare_get_log_cb(ggml_log_level, const char * text, void *) {
    if (strstr(text, "error saving state")) {
        poolshare_get_err = text;
    }
}

static int test_poolshare_get_child(const size_t seed, const float stdev, const int fd, const int variant) {
    const int fd_null = open("/dev/null", O_WRONLY);
    if (fd_null >= 0) {
        fflush(stdout);
        dup2(fd_null, STDOUT_FILENO);
        close(fd_null);
    }
    if (variant < 0 || variant > 3) {
        return 1;
    }
    llama_log_set(poolshare_get_log_cb, nullptr);

    gguf_context_ptr gguf_ctx = get_gguf_ctx(LLM_ARCH_QWEN4EXP, true);
    llama_model_ptr model = get_model(gguf_ctx.get(), nullptr, seed, stdev, {});
    const uint32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));
    const std::vector<llama_token> tokens = get_tokens(64, n_vocab, seed);

    llama_context_ptr ctx = poolshare_ctx(model.get(), poolshare_cfgs[0]);
    if (!poolshare_decode(ctx.get(), tokens, 0, 0, 6, 0) || !poolshare_decode(ctx.get(), tokens, 1, 8, 4, 0)) {
        return 1;
    }

    const llama_state_seq_flags flags = variant == 0 ? 0 : variant == 3 ? LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY : LLAMA_STATE_SEQ_FLAGS_STAGED;
    const size_t size = llama_state_seq_get_size_ext(ctx.get(), 0, flags);
    constexpr size_t block_size = 256;

    // one save, its allocation k failing (k 0: none): its result (3: the size of the checkpoint), its bytes, "threw <what>" if it threw,
    // the number of allocations it made; the destination is made and read with the hook off
    auto save = [&](int64_t k, std::vector<uint8_t> & out, std::string & threw, int64_t & n_alloc) -> size_t {
        std::vector<uint8_t> dst(size, 0xa5);
        std::vector<std::vector<uint8_t>> blocks(variant == 2 ? (size + block_size - 1) / block_size : 0, std::vector<uint8_t>(block_size, 0xa5));
        std::vector<uint8_t *> ptrs;
        for (auto & b : blocks) {
            ptrs.push_back(b.data());
        }
        common_prompt_checkpoint ckpt;
        poolshare_get_err.clear();
        threw.clear();
        size_t rc = 0;
        poolshare_alloc = { k > 0 ? k : INT64_MAX, 0 };
        try {
            switch (variant) {
                case 0:
                case 1: rc = llama_state_seq_get_data_ext(ctx.get(), dst.data(), size, 0, flags); break;
                case 2: rc = llama_state_seq_get_data_blocks(ctx.get(), ptrs.data(), block_size, size, 0, flags); break;
                case 3: ckpt.update_tgt(ctx.get(), 0, flags); rc = ckpt.data_tgt.size(); break;
            }
        } catch (const std::exception & e) {
            threw = std::string("threw ") + e.what();
        } catch (...) {
            threw = "threw an exception that is not a std::exception";
        }
        n_alloc = poolshare_alloc.n;
        poolshare_alloc = {};
        out.clear();
        if (variant == 2) {
            for (const auto & b : blocks) {
                out.insert(out.end(), b.begin(), b.end());
            }
            out.resize(size);
        } else if (variant == 3) {
            out.assign(ckpt.data_tgt.data(), ckpt.data_tgt.data() + ckpt.data_tgt.size());
        } else {
            out = std::move(dst);
        }
        return rc;
    };

    std::vector<uint8_t> ref;
    std::string          threw;
    int64_t              n_alloc = 0;
    if (save(0, ref, threw, n_alloc) != size || !threw.empty() || size == 0) {
        dprintf(fd, "bad 0: the save without a failure: %s\n", threw.empty() ? "a short result" : threw.c_str());
        return 0;
    }
    const poolshare_snap before = poolshare_export(ctx.get(), -1);

    int64_t k        = 0;
    int64_t n_failed = 0;
    int64_t n_full   = 0;
    bool    bad      = false;
    size_t  rc_last  = 0;
    std::vector<uint8_t> out;
    for (;;) {
        k++;
        const size_t rc = save(k, out, threw, n_alloc);
        if (n_alloc < k) {
            rc_last = threw.empty() && out == ref ? rc : 0; // no allocation failed: the save without a failure
            break;
        }
        const bool failed = variant == 3 ? !threw.empty() : threw.empty() && rc == 0 && !poolshare_get_err.empty();
        const bool full   = threw.empty() && rc == size && out == ref;
        n_failed += failed;
        n_full   += full;
        const poolshare_snap now = poolshare_export(ctx.get(), -1);
        bool same = true;
        for (int i = 0; i < 4; i++) {
            same = same && now.part[i] == before.part[i];
        }
        if (!bad && (!(failed || full) || !same)) {
            bad = true;
            dprintf(fd, "bad %lld: %s, %zu of %zu bytes%s; the memory %s\n", (long long) k, threw.empty() ? "returns" : threw.c_str(), rc, size,
                rc == size ? (out == ref ? " (the same)" : " (other bytes)") : "", same ? "as before" : "differs");
        }
    }
    dprintf(fd, "sweep %lld %lld %lld\n", (long long) (k - 1), (long long) n_failed, (long long) n_full);

    // then: the save without a failure, the state of 0 loaded into 0 and the next token of 0
    const size_t rc_l = llama_state_seq_set_data_ext(ctx.get(), ref.data(), ref.size(), 0, flags & LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
    const int    rc_d = poolshare_decode_rc(ctx.get(), tokens, { 0 }, 6, 1, 6);
    const std::string load = rc_l == ref.size() ? std::string("all bytes") : std::to_string(rc_l) + " of " + std::to_string(ref.size()) + " bytes";
    dprintf(fd, "after save %s, load %s, decode %d\n", rc_last == size ? "same" : "differs", load.c_str(), rc_d);
    return 0;
}

static void poolshare_prep_arm(const char * self, const size_t seed, const float stdev, const int i_cfg, const int is_new,
        const std::function<void(bool, const std::string &)> & check) {
    int status = 0;
    const std::string out = run_check_child(self, "--poolshare-prep-child", seed, stdev, {},
        { std::to_string(i_cfg), std::to_string(is_new) }, false, &status);
    check(WIFEXITED(status) && WEXITSTATUS(status) == 0, "the child of the call " +
        (WIFSIGNALED(status) ? "ends by signal " + std::to_string(WTERMSIG(status)) : "exits with " + std::to_string(WEXITSTATUS(status))));
    const std::string split  = poolshare_field(out, "split");
    const std::string sweep  = poolshare_field(out, "sweep");
    const std::string differ = poolshare_field(out, "differ");
    const std::string after  = poolshare_field(out, "after");
    const std::string split_ok = "status " + std::to_string((int) LLAMA_MEMORY_STATUS_SUCCESS) + ", first ubatch 8 of 16 tokens";
    check(split == split_ok, "init_batch of the call without a failure: " + (split.empty() ? std::string("no result") : split));
    long long n_tried = 0;
    long long n_threw = 0;
    if (!sweep.empty() && (sscanf(sweep.c_str(), "%lld %lld", &n_tried, &n_threw) != 2 || n_tried <= 0)) {
        // no allocation of init_batch was counted: the operator new of this program does not reach the library
        throw std::runtime_error("prep-throw: the sweep counted no allocation of init_batch: " + sweep);
    }
    check(!sweep.empty() && differ.empty(), "a failed allocation at each allocation of init_batch leaves the memory as it was: " +
        (!differ.empty() ? "no, at allocation " + differ : sweep.empty() ? std::string("no result") :
            "yes, " + std::to_string(n_tried) + " allocations (" + std::to_string(n_threw) + " threw)"));
    check(after == "rc 0, usable true, memory vs a context without the failures: same", "the call after them: " +
        (after.empty() ? std::string("no result") : after));
}

// rs-load: the kind of the memory of ctx and the last position of seq in each of its parts
static std::string rsload_parts(llama_context * ctx, llama_seq_id seq, std::string * kind = nullptr) {
    llama_memory_i * mem = llama_get_memory(ctx);
    std::string k = "other";
    std::string res;
    if (auto * mi = dynamic_cast<llama_memory_hybrid_idx *>(mem)) {
        k   = "hybrid-idx";
        res = "attention " + std::to_string(mi->get_mem_attn()->seq_pos_max(seq)) + ", recurrent " +
            std::to_string(mi->get_mem_recr()->seq_pos_max(seq)) + ", indexer " +
            (mi->get_mem_idx() ? std::to_string(mi->get_mem_idx()->seq_pos_max(seq)) : std::string("none"));
    } else if (auto * mh = dynamic_cast<llama_memory_hybrid *>(mem)) {
        k   = "hybrid";
        res = "attention " + std::to_string(mh->get_mem_attn()->seq_pos_max(seq)) + ", recurrent " +
            std::to_string(mh->get_mem_recr()->seq_pos_max(seq));
    } else if (auto * ms = dynamic_cast<llama_memory_hybrid_iswa *>(mem)) {
        k   = "hybrid-iswa";
        res = "attention base " + std::to_string(ms->get_mem_attn()->get_base()->seq_pos_max(seq)) + ", swa " +
            std::to_string(ms->get_mem_attn()->get_swa()->seq_pos_max(seq)) + ", recurrent " +
            std::to_string(ms->get_mem_recr()->seq_pos_max(seq));
    } else if (auto * mr = dynamic_cast<llama_memory_recurrent *>(mem)) {
        k   = "recurrent";
        res = "recurrent " + std::to_string(mr->seq_pos_max(seq));
    }
    if (kind) {
        *kind = k;
    }
    return res;
}

// tok: P at 0..3, a whole seq_cp P -> C, then a token of P and C at 4. It must be refused by name before any state change - by the
// memory, or before it by the batch allocator (qwen4exp takes one sequence per token) - (the qwen4exp graph asserts on a token of
// several sequences: a child process), and the next token of P must be taken
static int test_poolshare_tok_child(const size_t seed, const float stdev, const int fd, const int i_cfg) {
    const int fd_null = open("/dev/null", O_WRONLY);
    if (fd_null >= 0) {
        fflush(stdout);
        fflush(stderr);
        dup2(fd_null, STDOUT_FILENO);
        dup2(fd_null, STDERR_FILENO);
        close(fd_null);
    }
    if (i_cfg < 0 || i_cfg >= (int) std::size(poolshare_cfgs)) {
        return 1;
    }
    // the reason of the refusal line of decode (the memory's), or of the batch allocator
    static std::string reason;
    llama_log_set([](ggml_log_level, const char * text, void *) {
        const std::string t   = text;
        const std::string key = "the memory refuses the batch: ";
        const size_t      a   = t.find(key);
        if (a != std::string::npos) {
            reason += t.substr(a + key.size(), t.find_last_not_of('\n') + 1 - a - key.size());
        } else if (t.find("one sequence per token is required") != std::string::npos) {
            const size_t b = t.find("token ");
            reason += t.substr(b, t.find_last_not_of('\n') + 1 - b);
        }
    }, nullptr);

    gguf_context_ptr gguf_ctx = get_gguf_ctx(LLM_ARCH_QWEN4EXP, true);
    llama_model_ptr model = get_model(gguf_ctx.get(), nullptr, seed, stdev, {});
    const uint32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));
    const std::vector<llama_token> tokens = get_tokens(64, n_vocab, seed);

    llama_context_ptr ctx = poolshare_ctx(model.get(), poolshare_cfgs[i_cfg]);
    const poolshare_snap empty = poolshare_export(ctx.get(), 1);
    if (!poolshare_decode(ctx.get(), tokens, 0, 0, 4, 0)) {
        return 1;
    }
    llama_memory_seq_cp(llama_get_memory(ctx.get()), 0, 1, -1, -1);
    const poolshare_snap before = poolshare_export(ctx.get(), -1);
    const int rc = poolshare_decode_rc(ctx.get(), tokens, { 0, 1 }, 4, 1, 4);
    const std::string d = poolshare_diff(before, poolshare_export(ctx.get(), -1), empty);
    dprintf(fd, "tok rc %d, memory after it: %s, usable %s, reason: %s\n", rc, d.c_str(), llama_context_usable(ctx.get()) ? "true" : "false",
        reason.empty() ? "none" : reason.c_str());
    dprintf(fd, "next rc %d\n", poolshare_decode_rc(ctx.get(), tokens, { 0 }, 4, 1, 4));
    return 0;
}

static void poolshare_tok_arm(const char * self, const size_t seed, const float stdev, const int i_cfg,
        const std::function<void(bool, const std::string &)> & check) {
    int status = 0;
    const std::string out = run_check_child(self, "--poolshare-tok-child", seed, stdev, {}, { std::to_string(i_cfg) }, false, &status);
    const std::string tok  = poolshare_field(out, "tok");
    const std::string next = poolshare_field(out, "next");
    // either refusal names the input: the memory's, or the batch allocator's before it
    const std::string tok_ok    = "rc -1, memory after it: same, usable true, reason: a token of several sequences (order pools need one sequence per token)";
    const std::string tok_alloc = "rc -1, memory after it: same, usable true, reason: token 0 belongs to 2 sequences, one sequence per token is required";
    check(WIFEXITED(status) && WEXITSTATUS(status) == 0 && (tok == tok_ok || tok == tok_alloc) && next == "rc 0", "the child of a token of P and C at 4 " +
        (WIFSIGNALED(status) ? "ends by signal " + std::to_string(WTERMSIG(status)) : "exits with " + std::to_string(WEXITSTATUS(status))) +
        "; the token: " + (tok.empty() ? std::string("no result") : tok) + "; the next token of P: " + (next.empty() ? std::string("no result") : next));
}

static int test_poolshare(const char * self, const size_t seed, const float stdev) {
    poolshare_log pl;
    llama_log_set(poolshare_log_cb, &pl);

    gguf_context_ptr gguf_ctx = get_gguf_ctx(LLM_ARCH_QWEN4EXP, true);
    llama_model_ptr model = get_model(gguf_ctx.get(), nullptr, seed, stdev, {});
    const uint32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));
    const std::vector<llama_token> tokens = get_tokens(64, n_vocab, seed);

    const llama_seq_id P = 0;
    const llama_seq_id C = 1;

    int n_checks = 0;
    int n_failed = 0;
    auto check = [&](const poolshare_cfg & cfg, const char * name, bool ok, const std::string & what) {
        LOG("%s: qwen4exp poolshare, %s, %s: %s\n", ok ? "OK  " : "FAIL", cfg.name, name, what.c_str());
        n_checks++;
        n_failed += !ok;
    };

    for (const poolshare_cfg & cfg : poolshare_cfgs) {
        llama_context_ptr ctx;
        poolshare_snap empty; // the export of the empty sequence C of a new context
        auto decode = [&](llama_seq_id s, size_t i_tok, uint32_t n, llama_pos pos0) {
            return poolshare_decode(ctx.get(), tokens, s, i_tok, n, pos0);
        };
        // a new context with P at positions 0..7 (with a hole: 0..3 and 10..13), without (fork false) or with a full fork into C
        auto start = [&](bool fork, bool hole = false) {
            ctx.reset();
            ctx = poolshare_ctx(model.get(), cfg);
            empty = poolshare_export(ctx.get(), C);
            if (!(hole ? decode(P, 0, 4, 0) && decode(P, 4, 4, 10) : decode(P, 0, 8, 0))) {
                throw std::runtime_error("failed to decode P");
            }
            if (fork) {
                llama_memory_seq_cp(llama_get_memory(ctx.get()), P, C, -1, -1);
            }
        };
        auto mem = [&]() { return llama_get_memory(ctx.get()); };
        auto rm = [&](llama_seq_id s, llama_pos p0, llama_pos p1, bool & res) {
            res = llama_memory_seq_rm(mem(), s, p0, p1);
            return "seq_rm(" + std::to_string(s) + ", " + std::to_string(p0) + ", " + std::to_string(p1) + ") returns " + (res ? "true" : "false");
        };
        // a call that must leave the memory as it was: its result, the memory of the context, the refusal lines (n_refused)
        auto unchanged = [&](const char * name, llama_seq_id s, llama_pos p0, llama_pos p1, bool want, int n_refused) {
            const poolshare_snap before = poolshare_export(ctx.get(), -1);
            const int n0 = pl.n_refused;
            bool res = false;
            const std::string call = rm(s, p0, p1, res);
            const std::string diff = poolshare_diff(before, poolshare_export(ctx.get(), -1), empty);
            check(cfg, name, res == want, call);
            check(cfg, name, diff == "same", "memory after it: " + diff);
            check(cfg, name, pl.n_refused - n0 == n_refused, "refusal lines " + std::to_string(pl.n_refused - n0));
        };

        // an empty-child fork, then C appends: P keeps its state
        {
            start(true);
            check(cfg, "fork", poolshare_pos(ctx.get(), C) == poolshare_pos_all(7), "last position of C after the fork: " + poolshare_pos(ctx.get(), C));
            const poolshare_snap st_p = poolshare_export(ctx.get(), P);
            check(cfg, "fork", decode(C, 8, 1, 8), "C decodes position 8");
            const std::string diff = poolshare_diff(st_p, poolshare_export(ctx.get(), P), empty);
            check(cfg, "fork", diff == "same", "state of P after C's position 8: " + diff);
        }

        // the counterexample: delete [2, 6) in C, then C appends position 8
        {
            start(true);
            const poolshare_snap st_p = poolshare_export(ctx.get(), P);
            unchanged("mid", C, 2, 6, false, 1);
            check(cfg, "mid", decode(C, 8, 1, 8), "C decodes position 8");
            const std::string diff = poolshare_diff(st_p, poolshare_export(ctx.get(), P), empty);
            check(cfg, "mid", diff == "same", "state of P after C's position 8: " + diff);
        }

        // a prefix of C, a range that keeps only the last position of C, a middle range of P
        start(true);
        unchanged("prefix", C, 0, 2, false, 1);
        start(true);
        unchanged("keeplast", C, 2, 7, false, 1);
        start(true);
        unchanged("parent", P, 3, 5, false, 1);

        // ranges with no position of the sequence remove nothing: empty, inside the hole 4..9 of P, and after the last position of P
        // alone (no shared cell, no stale pool: a stale mark would show in the kpool record of the public state)
        start(true);
        unchanged("noop-empty", C, 5, 5, true, 0);
        start(false, true);
        unchanged("noop-hole", P, 5, 9, true, 0);
        start(false);
        unchanged("noop-end", P, 8, -1, true, 0);
        start(false);
        unchanged("noop-end-empty", P, 8, 8, true, 0);

        // a suffix of C while C shares its recurrent cell with P: the recurrent cache refuses the rollback (not a refusal of the range)
        start(true);
        unchanged("suffix-shared", C, 6, -1, false, 0);

        // a rollback of C after a batch of 4: to the end, and with an end past the last position
        for (const llama_pos p1 : { -1, 1000 }) {
            const char * name = p1 < 0 ? "suffix" : "suffix-finite";
            start(true);
            if (!decode(C, 8, 4, 8)) {
                throw std::runtime_error("failed to decode C");
            }
            const poolshare_snap st_p = poolshare_export(ctx.get(), P);
            bool res = false;
            const std::string call = rm(C, 10, p1, res);
            check(cfg, name, res, call);
            check(cfg, name, poolshare_pos(ctx.get(), C) == poolshare_pos_all(9), "last position of C: " + poolshare_pos(ctx.get(), C));
            if (p1 < 0) {
                const std::string diff = poolshare_diff(st_p, poolshare_export(ctx.get(), P), empty);
                check(cfg, name, diff == "same", "state of P after the rollback of C: " + diff);
            }
        }

        // a rollback of the last position of C only
        {
            start(true);
            if (!decode(C, 8, 4, 8)) {
                throw std::runtime_error("failed to decode C");
            }
            bool res = false;
            const std::string call = rm(C, 11, -1, res);
            check(cfg, "suffix-last", res, call);
            check(cfg, "suffix-last", poolshare_pos(ctx.get(), C) == poolshare_pos_all(10), "last position of C: " + poolshare_pos(ctx.get(), C));
        }

        // all of C, also with an end past the last position
        for (const llama_pos p1 : { -1, 8 }) {
            const char * name = p1 < 0 ? "whole" : "whole-finite";
            start(true);
            bool res = false;
            const std::string call = rm(C, p1 < 0 ? -1 : 0, p1, res);
            check(cfg, name, res, call);
            check(cfg, name, poolshare_pos(ctx.get(), C) == poolshare_pos_all(-1), "last position of C: " + poolshare_pos(ctx.get(), C));
        }

        // stale-cross: P and B (= C) from the same start, the same 8 tokens in cells of their own; B's pooled keys untrusted and marked;
        // then a call of P alone, of 1 token (a scored ubatch) or of 8 (a prompt ubatch)
        for (const uint32_t n_p : { 1u, 8u }) {
            const char * name = n_p == 1 ? "stale-cross-decode" : "stale-cross-prompt";
            start(false);
            if (!decode(C, 0, 8, 0)) {
                throw std::runtime_error("failed to decode B");
            }
            const poolshare_snap st_b = poolshare_export(ctx.get(), C);
            llama_memory_hybrid_idx * hm = poolshare_mem(ctx.get());
            const size_t n_rows = poolshare_untrust(ctx.get(), C);
            hm->kpool_repool_all(C);
            const std::string untrusted = poolshare_diff(st_b, poolshare_export(ctx.get(), C), empty);
            // the untrusted rows must show in the indexer cache and in the public state of B as other bytes in exports of the same size
            // ("N of M bytes differ": not missing rows, not another size), and in no other cache
            auto differs = [&](const std::string & part) {
                const size_t i = untrusted.find(part + ": ");
                if (i == std::string::npos) {
                    return false;
                }
                const size_t j = i + part.size() + 2;
                const size_t e = untrusted.find("; ", j);
                const std::string d = untrusted.substr(j, e == std::string::npos ? std::string::npos : e - j);
                return !d.empty() && d[0] >= '0' && d[0] <= '9' && d.find(" bytes differ") != std::string::npos;
            };
            if (hm->mem_idx_stale_get()[C] != 0 || !differs("indexer") || !differs("public state") ||
                    untrusted.find("attention:") != std::string::npos || untrusted.find("recurrent:") != std::string::npos) {
                throw std::runtime_error(std::string(name) + ": B is not marked from 0 or its untrusted rows (" + std::to_string(n_rows) +
                    ") are not where they must be (other bytes of the same size in the indexer and the public state, no other cache): " +
                    untrusted);
            }
            LOG("      qwen4exp poolshare, %s, %s: %zu untrusted rows of B: %s\n", cfg.name, name, n_rows, untrusted.c_str());
            if (!decode(P, 8, n_p, 8)) {
                throw std::runtime_error("failed to decode P");
            }
            std::string kept;
            for (llama_seq_id s = 0; s < LLAMA_MAX_SEQ; s++) {
                const llama_pos m = hm->mem_idx_stale_get()[s];
                if (m != llama_memory_hybrid_idx::POS_CLEAN) {
                    kept += (kept.empty() ? "" : ", ") + std::to_string(s) + " at " + std::to_string(m);
                }
            }
            check(cfg, name, kept.empty(), "marks kept after the call of P: " + (kept.empty() ? std::string("none") : kept));
            const std::string diff = poolshare_diff(st_b, poolshare_export(ctx.get(), C), empty);
            check(cfg, name, diff == "same", "memory of B after the call of P: " + diff);
        }

        // abort-first / abort-mid: B (= C) at 0..7, then a call of P at 0..15 in two pieces of 8, aborted in its second piece after
        // its first node / in the middle of its nodes. The reference: the same calls without the abort, then P removed (seq_rm whole)
        {
            llama_context_ptr ref = poolshare_ctx(model.get(), cfg, 8);
            if (!poolshare_decode(ref.get(), tokens, C, 0, 8, 0) || !poolshare_decode(ref.get(), tokens, P, 16, 16, 0) ||
                    !llama_memory_seq_rm(llama_get_memory(ref.get()), P, -1, -1) || !poolshare_decode(ref.get(), tokens, P, 16, 16, 0)) {
                throw std::runtime_error("failed to decode the reference of the aborted call");
            }
            const poolshare_snap ref_p = poolshare_export(ref.get(), P);
            if (!poolshare_decode(ref.get(), tokens, C, 8, 1, 8)) {
                throw std::runtime_error("failed to decode the next token of B in the reference");
            }
            const std::vector<float> ref_logits = poolshare_logits(ref.get());
            const poolshare_snap     ref_b      = poolshare_export(ref.get(), C);

            for (const int64_t at : { 1, -1 }) {
                const char * name = at > 0 ? "abort-first" : "abort-mid";
                ctx.reset();
                ctx = poolshare_ctx(model.get(), cfg, 8);
                empty = poolshare_export(ctx.get(), P);
                poolshare_abort ab;
                ab.ctx      = ctx.get();
                ab.seq      = P;
                ab.pos_last = 15;
                ab.at       = at;
                llama_set_abort_callback(ctx.get(), poolshare_abort_cb, &ab);
                if (!decode(C, 0, 8, 0)) {
                    throw std::runtime_error("failed to decode B");
                }
                const poolshare_snap st_b = poolshare_export(ctx.get(), C);
                const int n_whole0 = pl.n_whole;
                ab.armed = true;
                const int rc = poolshare_decode_rc(ctx.get(), tokens, { P }, 16, 16, 0);
                ab.armed = false;
                poolshare_abort_control(ab, name, rc, 7);
                LOG("      qwen4exp poolshare, %s, %s: abort at call %lld of the second piece, %lld calls in the first\n",
                    cfg.name, name, (long long) ab.n_second, (long long) ab.n_first);
                check(cfg, name, rc == 2, "the failed call of P returns " + std::to_string(rc));
                check(cfg, name, poolshare_pos(ctx.get(), P) == poolshare_pos_all(-1), "last position of P after the failed call: " + poolshare_pos(ctx.get(), P));
                const std::string cells = poolshare_diff_caches(empty, poolshare_export(ctx.get(), P));
                check(cfg, name, cells == "same", "caches of P after the failed call vs an empty sequence: " + cells);
                const std::string diff_b = poolshare_diff(st_b, poolshare_export(ctx.get(), C), empty);
                check(cfg, name, diff_b == "same", "memory of B after the failed call: " + diff_b);
                check(cfg, name, pl.n_whole - n_whole0 == 1, "whole-sequence removals logged: " + std::to_string(pl.n_whole - n_whole0));
                const int rc_again = poolshare_decode_rc(ctx.get(), tokens, { P }, 16, 16, 0);
                check(cfg, name, rc_again == 0, "the call of P again returns " + std::to_string(rc_again));
                const std::string reuse = poolshare_diff(ref_p, poolshare_export(ctx.get(), P), empty);
                check(cfg, name, reuse == "same", "memory of P after the call again vs the reference: " + reuse);
                const int rc_b = poolshare_decode_rc(ctx.get(), tokens, { C }, 8, 1, 8);
                const bool logits_same = rc_b == 0 && poolshare_same_bits(poolshare_logits(ctx.get()), ref_logits);
                const std::string diff_bn = rc_b == 0 ? poolshare_diff(ref_b, poolshare_export(ctx.get(), C), empty) : std::string("-");
                check(cfg, name, logits_same && diff_bn == "same", "next token of B vs the reference: rc " + std::to_string(rc_b) +
                    ", logits " + (logits_same ? "same" : "differ") + ", memory " + diff_bn);
                llama_set_abort_callback(ctx.get(), nullptr, nullptr);
            }
        }

        // abort-throw: the call of abort-first with an exception from the eval callback (before the first node of the second piece)
        {
            const char *    name = "abort-throw";
            poolshare_abort ab;
            ab.seq      = P;
            ab.pos_last = 15;
            ab.at       = 1;
            ctx.reset();
            ctx = poolshare_ctx(model.get(), cfg, 8, poolshare_throw_cb, &ab);
            ab.ctx = ctx.get();
            empty = poolshare_export(ctx.get(), P);
            if (!decode(C, 0, 8, 0)) {
                throw std::runtime_error("failed to decode B");
            }
            const poolshare_snap st_b = poolshare_export(ctx.get(), C);
            std::string what = "none";
            ab.armed = true;
            try {
                poolshare_decode_rc(ctx.get(), tokens, { P }, 16, 16, 0);
            } catch (const std::exception & e) {
                what = e.what();
            }
            ab.armed = false;
            poolshare_abort_control(ab, name, 0, 7);
            check(cfg, name, what == "poolshare: an exception in the second piece of the call", "the exception of the call of P: " + what);
            check(cfg, name, poolshare_pos(ctx.get(), P) == poolshare_pos_all(-1), "last position of P after the failed call: " + poolshare_pos(ctx.get(), P));
            const std::string cells = poolshare_diff_caches(empty, poolshare_export(ctx.get(), P));
            check(cfg, name, cells == "same", "caches of P after the failed call vs an empty sequence: " + cells);
            const std::string diff_b = poolshare_diff(st_b, poolshare_export(ctx.get(), C), empty);
            check(cfg, name, diff_b == "same", "memory of B after the failed call: " + diff_b);
            ctx.reset();
        }

        // latch (unified F16): the call of abort-first while the memory refuses every seq_rm: the call returns -3, and the context stays
        // unusable - a later decode and encode return -3 and change nothing, state saves and loads fail, also after the memory is cleared
        if (&cfg == &poolshare_cfgs[0]) {
            const char * name = "latch";
            ctx.reset();
            ctx = poolshare_ctx(model.get(), cfg, 8);
            poolshare_abort ab;
            ab.ctx      = ctx.get();
            ab.seq      = P;
            ab.pos_last = 15;
            ab.at       = 1;
            llama_set_abort_callback(ctx.get(), poolshare_abort_cb, &ab);
            if (!decode(C, 0, 8, 0)) {
                throw std::runtime_error("failed to decode B");
            }
            std::vector<uint8_t> st_saved(llama_state_seq_get_size(ctx.get(), C));
            if (st_saved.empty() || llama_state_seq_get_data(ctx.get(), st_saved.data(), st_saved.size(), C) != st_saved.size()) {
                throw std::runtime_error("latch: the state of B does not save before the failure");
            }
            const poolshare_snap st_b = poolshare_export(ctx.get(), C);
            llama_memory_hybrid_idx * hm = poolshare_mem(ctx.get());
            hm->test_refuse_seq_rm(true);
            ab.armed = true;
            const int rc = poolshare_decode_rc(ctx.get(), tokens, { P }, 16, 16, 0);
            ab.armed = false;
            hm->test_refuse_seq_rm(false);
            poolshare_abort_control(ab, name, rc, 7);
            check(cfg, name, rc == -3, "the failed call of P with a memory that refuses seq_rm returns " + std::to_string(rc));
            const int rc_dec = poolshare_decode_rc(ctx.get(), tokens, { C }, 8, 1, 8);
            const std::string diff_b = poolshare_diff_caches(st_b, poolshare_export(ctx.get(), C));
            check(cfg, name, rc_dec == -3 && diff_b == "same", "a later decode of B returns " + std::to_string(rc_dec) + ", caches of B " + diff_b);
            // encode runs only on a context that refuses decode (this decoder graph has no encoder input)
            int rc_enc = 0;
            if (rc_dec == -3) {
                common_batch be(ctx.get());
                be.add(tokens[9], 9, C, true);
                rc_enc = llama_process(ctx.get(), LLAMA_PROCESS_TYPE_ENCODE, be.get());
            }
            check(cfg, name, rc_enc == -3, rc_dec == -3 ? "a later encode returns " + std::to_string(rc_enc) : std::string("a later encode: not run, the context still decodes"));
            const size_t n_state = llama_state_get_size(ctx.get());
            const size_t n_seq   = llama_state_seq_get_size(ctx.get(), C);
            const size_t n_load  = llama_state_seq_set_data(ctx.get(), st_saved.data(), st_saved.size(), C);
            check(cfg, name, n_state == 0 && n_seq == 0 && n_load == 0, "state size " + std::to_string(n_state) + ", state size of B " +
                std::to_string(n_seq) + ", load of B's saved state " + std::to_string(n_load));
            llama_memory_clear(llama_get_memory(ctx.get()), true);
            const int rc_clr = poolshare_decode_rc(ctx.get(), tokens, { C }, 0, 8, 0);
            check(cfg, name, rc_clr == -3, "a decode of B from 0 after the memory is cleared returns " + std::to_string(rc_clr));
            llama_set_abort_callback(ctx.get(), nullptr, nullptr);
            ctx.reset();
        }

        // record-o1: P at 0..11 (the last 4 in one call), then the suffix from 10 removed (mark 10, P holds 0..9); its public state saved
        // at once, and in a second context after a call of B (= C) of one token, whose first ubatch clears the mark of P. Both must hold
        // the record 10
        std::vector<uint8_t> st_o1; // P's public state of the second history, for the reads below
        {
            auto hist = [&](bool other) {
                start(false);
                if (!decode(P, 8, 4, 8) || !llama_memory_seq_rm(mem(), P, 10, -1) || (other && !decode(C, 32, 1, 0))) {
                    throw std::runtime_error("failed to make the history of record-o1");
                }
                return poolshare_export(ctx.get(), P).part[3];
            };
            const std::vector<uint8_t> h1 = hist(false);
            st_o1 = hist(true);
            const llama_pos r1 = poolshare_record(h1, P);
            const llama_pos r2 = poolshare_record(st_o1, P);
            const std::string d = poolshare_bytes_diff(h1, st_o1);
            check(cfg, "record-o1", d == "same" && r1 == 10 && r2 == 10, "public state of P saved at once vs after a call of B: " + d +
                ", records " + std::to_string(r1) + " and " + std::to_string(r2));
        }

        // record-empty: the public state of P never used vs P after 8 tokens and a whole removal (mark 0): both record 0
        {
            start(false);
            bool res = false;
            rm(P, -1, -1, res);
            const std::vector<uint8_t> st_rm = poolshare_export(ctx.get(), P).part[3];
            const std::string pos_rm = poolshare_pos(ctx.get(), P);
            ctx.reset();
            ctx = poolshare_ctx(model.get(), cfg);
            const std::vector<uint8_t> st_new = poolshare_export(ctx.get(), P).part[3];
            const llama_pos r_new = poolshare_record(st_new, P);
            const llama_pos r_rm  = poolshare_record(st_rm, P);
            const std::string d = poolshare_bytes_diff(st_new, st_rm);
            check(cfg, "record-empty", res && pos_rm == poolshare_pos_all(-1) && d == "same" && r_new == 0 && r_rm == 0,
                "public state of P never used vs removed (" + pos_rm + "): " + d + ", records " + std::to_string(r_new) + " and " +
                std::to_string(r_rm));
        }

        // read-max / read-12: the state of record-o1 (current format) with the record patched to what an older writer left (INT32_MAX:
        // the mark was cleared; 12: a position after the last one) loads into a new context as the state as written: the same state after the load (the
        // record written again), the same logits and memory after P's next token
        {
            auto load = [&](const std::vector<uint8_t> & st, poolshare_snap & after, std::vector<float> & logits) {
                ctx.reset();
                ctx = poolshare_ctx(model.get(), cfg);
                const size_t n = llama_state_seq_set_data(ctx.get(), st.data(), st.size(), P);
                const std::vector<uint8_t> loaded = poolshare_export(ctx.get(), P).part[3];
                if (n > 0 && poolshare_decode(ctx.get(), tokens, P, 10, 1, 10)) {
                    after  = poolshare_export(ctx.get(), P);
                    logits = poolshare_logits(ctx.get());
                }
                return std::make_pair(n, loaded);
            };
            poolshare_snap     ref_after;
            std::vector<float> ref_logits;
            const auto ref = load(st_o1, ref_after, ref_logits);
            if (ref.first == 0 || ref_logits.empty()) {
                throw std::runtime_error("the state of record-o1 does not load as written");
            }
            for (const llama_pos v : { std::numeric_limits<llama_pos>::max(), 12 }) {
                const char * name = v == 12 ? "read-12" : "read-max";
                std::vector<uint8_t> st = st_o1;
                memcpy(st.data() + poolshare_record_off(st, P), &v, sizeof(v));
                poolshare_snap     after;
                std::vector<float> logits;
                const auto got = load(st, after, logits);
                const std::string d_load = poolshare_bytes_diff(ref.second, got.second);
                const std::string d_next = logits.empty() ? std::string("-") : poolshare_diff(ref_after, after, empty);
                const bool logits_same = poolshare_same_bits(logits, ref_logits);
                check(cfg, name, got.first == st.size() && d_load == "same" && logits_same && d_next == "same",
                    "load of the record " + std::to_string(v) + " reads " + std::to_string(got.first) + " of " + std::to_string(st.size()) +
                    " bytes, state after the load vs the state as written: " + d_load + ", next token: logits " +
                    (logits_same ? "same" : "differ") + ", memory " + d_next);
            }
        }

        // dup-regroup: C at 0..3 in cells 0..3, P at positions 0, 1, 2, 3, 4, 4, 4, 4, 4, 4 in cells 4..13, C removed, then two
        // embedding rows of P at position 4 take cells 0 and 1. In (position, cell) order they come first at position 4, so the
        // pools of P are [0..3], {0, 1, 8, 9} and {10, 11, 12, 13}: the last one holds no new cell and was no pool before. The
        // reference marks every pool of P for the re-pool (kpool_repool_all) before the embeddings; P's memory must be the reference's
        if (cfg.unified) {
            const char *  name   = "dup-regroup";
            const int64_t n_embd = llama_model_n_embd_inp(model.get());
            std::vector<float> rows(2*n_embd);
            for (size_t i = 0; i < rows.size(); i++) {
                rows[i] = 0.01f*(float) ((int) (i % 13) - 6);
            }
            auto run = [&](bool repool_all, std::string & at4, std::vector<float> & logits) {
                ctx.reset();
                ctx = poolshare_ctx(model.get(), cfg);
                empty = poolshare_export(ctx.get(), C);
                common_batch b(ctx.get());
                const llama_pos pos_p[10] = { 0, 1, 2, 3, 4, 4, 4, 4, 4, 4 };
                for (int i = 0; i < 10; i++) {
                    b.add(tokens[40 + i], pos_p[i], P, i == 9);
                }
                if (!decode(C, 0, 4, 0) || llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, b.get()) != 0 ||
                        !llama_memory_seq_rm(mem(), C, -1, -1)) {
                    throw std::runtime_error(std::string(name) + ": failed to decode P and C");
                }
                if (repool_all) {
                    poolshare_mem(ctx.get())->kpool_repool_all(P);
                }
                common_batch e(ctx.get());
                const llama_pos pos_e[4] = { 4, 4, 4, 0 };
                for (int k = 0; k < 2; k++) {
                    e.add_embd({ rows.data() + k*n_embd, 1, (size_t) n_embd }, pos_e, P, k == 1);
                }
                if (llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, e.get()) != 0) {
                    throw std::runtime_error(std::string(name) + ": failed to decode the embeddings of P");
                }
                logits = poolshare_logits(ctx.get());
                // the cells of P at position 4 in (position, cell) order: the two new ones (0 and 1) first, else this is not the case
                std::vector<uint32_t> c4;
                const llama_kv_cache * idx = poolshare_mem(ctx.get())->get_mem_idx();
                for (const auto & [pos, cell] : idx->get_cells(P).seq_pos_get(P)) {
                    if (pos == 4) {
                        c4.push_back(cell);
                    }
                }
                at4.clear();
                for (const uint32_t c : c4) {
                    at4 += (at4.empty() ? "" : " ") + std::to_string(c);
                }
                if (c4.size() != 8 || c4[0] != 0 || c4[1] != 1 || c4[2] < 2) {
                    throw std::runtime_error(std::string(name) + ": the cells of P at position 4 are not the new cells 0 and 1 first: " + at4);
                }
                return poolshare_export(ctx.get(), P);
            };
            std::string        at4_ref, at4;
            std::vector<float> logits_ref, logits;
            const poolshare_snap ref = run(true, at4_ref, logits_ref);
            const poolshare_snap got = run(false, at4, logits);
            LOG("      qwen4exp poolshare, %s, %s: cells of P at position 4: %s (reference %s), logits %s\n", cfg.name, name, at4.c_str(),
                at4_ref.c_str(), poolshare_same_bits(logits, logits_ref) ? "same" : "differ");
            const std::string d = poolshare_diff(ref, got, empty);
            check(cfg, name, d == "same", "memory of P after the embeddings at position 4 vs the reference that re-pools every pool: " + d);
        }

        // pshare: C at 0..3, P at 0..3 in cells 4..7 (pool [4, 5, 6, 7], rep 7), C removed, a whole seq_cp P -> C, then four
        // embedding rows of C at its last position 3. They would take the free cells 0..3 and sort before C's common cell 7: C's pools
        // [4, 5, 6, 0] and [1, 2, 3, 7], the second with P's rep 7 and other members. The call must be refused with
        // the memory, the context state and the counters unchanged, and P's pooled keys must stay those of a context with P's history
        // alone. Then the paths that keep the common pools stay accepted and equal single-history contexts (placed the same): (a) text
        // tokens of P and C at 4 (the next valid calls), (b) a suffix removal of C and new tokens after it. A token of P and C: in a child
        if (cfg.unified) {
            const char *  name   = "pshare";
            const int64_t n_embd = llama_model_n_embd_inp(model.get());
            std::vector<float> rows(4*n_embd);
            for (size_t i = 0; i < rows.size(); i++) {
                rows[i] = 0.01f*(float) ((int) (i % 7) - 3);
            }
            const llama_pos pos_e[4] = { 3, 3, 3, 0 };
            // s at 0..3 in cells 4..7 (other at 0..3 first, then removed)
            auto history = [&](llama_context * lc, llama_seq_id s, llama_seq_id other) {
                if (!poolshare_decode(lc, tokens, other, 32, 4, 0) || !poolshare_decode(lc, tokens, s, 0, 4, 0) ||
                        !llama_memory_seq_rm(llama_get_memory(lc), other, -1, -1)) {
                    throw std::runtime_error(std::string(name) + ": failed to decode a history");
                }
            };
            auto rows_rc = [&](llama_context * lc, llama_seq_id s) {
                common_batch e(lc);
                for (int k = 0; k < 4; k++) {
                    e.add_embd({ rows.data() + k*n_embd, 1, (size_t) n_embd }, pos_e, s, k == 3);
                }
                return llama_process(lc, LLAMA_PROCESS_TYPE_DECODE, e.get());
            };
            auto counters = [](llama_context * lc) {
                const llama_perf_context_data d = llama_perf_context(lc);
                return std::to_string(d.n_p_eval) + "/" + std::to_string(d.n_eval) + "/" + std::to_string(d.n_reused) + "/" +
                    std::to_string(d.n_reallocs_same) + "/" + std::to_string(d.n_reallocs_diff);
            };
            ctx.reset();
            ctx = poolshare_ctx(model.get(), cfg);
            empty = poolshare_export(ctx.get(), C);
            history(ctx.get(), P, C);
            llama_memory_seq_cp(mem(), P, C, -1, -1);
            const poolshare_snap before = poolshare_export(ctx.get(), -1);
            const std::string    cnt0   = counters(ctx.get());
            const int rc = rows_rc(ctx.get(), C);
            const std::string d    = poolshare_diff(before, poolshare_export(ctx.get(), -1), empty);
            const std::string cnt1 = counters(ctx.get());
            const bool        use  = llama_context_usable(ctx.get());
            check(cfg, name, rc == -1 && d == "same" && cnt1 == cnt0 && use, "the embedding rows of the fork C at its last position return " +
                std::to_string(rc) + ", memory and context state after it: " + d + ", counters " + (cnt1 == cnt0 ? "same" : cnt0 + " -> " + cnt1) +
                ", usable " + (use ? "true" : "false"));

            // a context with the history of s alone, then steps (C: with the rows if the call took them)
            auto solo = [&](llama_seq_id s, const std::function<void(llama_context *)> & steps) {
                llama_context_ptr lc = poolshare_ctx(model.get(), cfg);
                history(lc.get(), s, s == P ? C : P);
                if (s == C && rc == 0 && rows_rc(lc.get(), C) != 0) {
                    throw std::runtime_error(std::string(name) + ": failed to decode the rows of C alone");
                }
                steps(lc.get());
                return lc;
            };
            auto must = [&](bool ok) {
                if (!ok) {
                    throw std::runtime_error(std::string(name) + ": a reference step failed");
                }
            };
            auto same = [](const std::vector<uint8_t> & a, const std::vector<uint8_t> & b) {
                return std::string(a.empty() ? "none" : a == b ? "same" : "differ");
            };
            {
                llama_context_ptr ref = solo(P, [](llama_context *) {});
                const std::string sp = same(poolshare_pooled(ctx.get(), P), poolshare_pooled(ref.get(), P));
                check(cfg, name, sp == "same", "pooled keys of P after it vs a context with P alone: " + sp);
            }

            // (a) text tokens at 4: P first (the same cell as in its reference), then C
            const int rc_pa = poolshare_decode_rc(ctx.get(), tokens, { P }, 4, 1, 4);
            const std::vector<float> lp = rc_pa == 0 ? poolshare_logits(ctx.get()) : std::vector<float>();
            const int rc_ca = poolshare_decode_rc(ctx.get(), tokens, { C }, 4, 1, 4);
            {
                llama_context_ptr ref_p = solo(P, [&](llama_context * lc) { must(poolshare_decode(lc, tokens, P, 4, 1, 4)); });
                const bool lsame = poolshare_same_bits(lp, poolshare_logits(ref_p.get()));
                llama_context_ptr ref_c = solo(C, [&](llama_context * lc) { must(poolshare_decode(lc, tokens, C, 4, 1, 4)); });
                const std::string sc = same(poolshare_pooled(ctx.get(), C), poolshare_pooled(ref_c.get(), C));
                check(cfg, name, rc_pa == 0 && rc_ca == 0 && lsame && sc == "same", "(a) text tokens of P and C at 4 return " + std::to_string(rc_pa) +
                    " and " + std::to_string(rc_ca) + ", next token of P vs P alone: logits " + (lsame ? "same" : "differ") +
                    ", pooled keys of C vs C alone: " + sc);
            }

            // (b) a suffix removal: C decodes 5..8 in one call, removes 7.. and decodes 7, 8 again with other tokens
            const int  rc_c5 = poolshare_decode_rc(ctx.get(), tokens, { C }, 12, 4, 5);
            const bool rm_ok = rc_c5 == 0 && llama_memory_seq_rm(mem(), C, 7, -1);
            const int  rc_cb = rm_ok ? poolshare_decode_rc(ctx.get(), tokens, { C }, 20, 2, 7) : -9;
            {
                llama_context_ptr ref_c = solo(C, [&](llama_context * lc) {
                    must(poolshare_decode(lc, tokens, C, 4, 1, 4) && poolshare_decode(lc, tokens, C, 12, 4, 5) &&
                         llama_memory_seq_rm(llama_get_memory(lc), C, 7, -1) && poolshare_decode(lc, tokens, C, 20, 2, 7));
                });
                llama_context_ptr ref_p = solo(P, [&](llama_context * lc) { must(poolshare_decode(lc, tokens, P, 4, 1, 4)); });
                const std::string sc = same(poolshare_pooled(ctx.get(), C), poolshare_pooled(ref_c.get(), C));
                const std::string sp = same(poolshare_pooled(ctx.get(), P), poolshare_pooled(ref_p.get(), P));
                check(cfg, name, rc_c5 == 0 && rm_ok && rc_cb == 0 && sc == "same" && sp == "same", "(b) C at 5..8 returns " +
                    std::to_string(rc_c5) + ", removes 7.. (" + (rm_ok ? "true" : "false") + ") and decodes 7, 8 again: returns " +
                    std::to_string(rc_cb) + ", pooled keys of C vs C alone: " + sc + ", of P vs P alone: " + sp);
            }

            // the same rows at the last position of a sequence without a copy are taken
            llama_context_ptr nocp = poolshare_ctx(model.get(), cfg);
            history(nocp.get(), P, C);
            const int rc_nocp = rows_rc(nocp.get(), P);
            check(cfg, name, rc_nocp == 0, "control: the rows at the last position of P without a copy return " + std::to_string(rc_nocp));

            // a token of P and C (the qwen4exp PLE graph asserts on one: in a child process)
            poolshare_tok_arm(self, seed, stdev, (int) (&cfg - poolshare_cfgs),
                [&](bool ok, const std::string & what) { check(cfg, name, ok, what); });
        }

        // wimport: a whole state is checked when it is read. The layout of pshare that decode refuses (C's pools [4, 5, 6, 0] and
        // [1, 2, 3, 7] next to P's [4, 5, 6, 7], rep 7), placed through the memory without decode as an older writer could have left
        // it: its whole state is refused by name in a new context, which is empty afterwards, usable, and decodes. A good shared
        // prefix (P at 0..7, a whole copy to C, C appends 8, 9) imports as written
        if (cfg.unified) {
            const char *  name   = "wimport";
            const int64_t n_embd = llama_model_n_embd_inp(model.get());
            std::vector<float> rows(4*n_embd);
            for (size_t i = 0; i < rows.size(); i++) {
                rows[i] = 0.01f*(float) ((int) (i % 7) - 3);
            }
            const llama_pos pos_e[4] = { 3, 3, 3, 0 };
            auto whole_state = [](llama_context * lc) {
                std::vector<uint8_t> st(llama_state_get_size(lc));
                st.resize(llama_state_get_data(lc, st.data(), st.size()));
                return st;
            };

            llama_context_ptr src = poolshare_ctx(model.get(), cfg);
            if (!poolshare_decode(src.get(), tokens, C, 32, 4, 0) || !poolshare_decode(src.get(), tokens, P, 0, 4, 0) ||
                    !llama_memory_seq_rm(llama_get_memory(src.get()), C, -1, -1)) {
                throw std::runtime_error(std::string(name) + ": failed to decode the history");
            }
            llama_memory_seq_cp(llama_get_memory(src.get()), P, C, -1, -1);
            {
                common_batch e(src.get());
                for (int k = 0; k < 4; k++) {
                    e.add_embd({ rows.data() + k*n_embd, 1, (size_t) n_embd }, pos_e, C, k == 3);
                }
                llama_batch_allocr balloc((uint32_t) e.get()->n_pos_per_embd);
                if (!balloc.init(*e.get(), *llama_model_get_vocab(model.get()), false)) {
                    throw std::runtime_error(std::string(name) + ": the rows do not make a batch");
                }
                llama_memory_context_ptr mctx = llama_get_memory(src.get())->init_batch(balloc, 16, false);
                if (mctx->get_status() != LLAMA_MEMORY_STATUS_SUCCESS) {
                    throw std::runtime_error(std::string(name) + ": the memory does not place the rows");
                }
                do {
                    if (!mctx->apply()) {
                        throw std::runtime_error(std::string(name) + ": the memory does not place the rows");
                    }
                } while (mctx->next());
            }
            const std::vector<uint8_t> bad = whole_state(src.get());

            llama_context_ptr dst = poolshare_ctx(model.get(), cfg);
            pl.load_err.clear();
            const size_t n_bad = llama_state_set_data(dst.get(), bad.data(), bad.size());
            std::string err = pl.load_err;
            while (!err.empty() && err.back() == '\n') {
                err.pop_back();
            }
            const std::string pos_p = poolshare_pos(dst.get(), P);
            const std::string pos_c = poolshare_pos(dst.get(), C);
            const bool        use   = llama_context_usable(dst.get());
            const int         rc_d  = poolshare_decode_rc(dst.get(), tokens, { P }, 0, 4, 0);
            const std::string why   = "the state is refused: sequences 0 and 1 have pools that end on cell 7 of stream 0 with other members";
            check(cfg, name, n_bad == 0 && err.find(why) != std::string::npos && pos_p == poolshare_pos_all(-1) && pos_c == poolshare_pos_all(-1) &&
                use && rc_d == 0, "the whole state of the layout decode refuses, read into a new context, returns " + std::to_string(n_bad) +
                ": " + (err.empty() ? std::string("no error line") : err.substr(err.find(": ") == std::string::npos ? 0 : err.find(": ") + 2)) +
                "; P after it: " + pos_p + ", C: " + pos_c + ", usable " + (use ? "true" : "false") + ", a decode of P from 0 returns " +
                std::to_string(rc_d));

            llama_context_ptr good = poolshare_ctx(model.get(), cfg);
            if (!poolshare_decode(good.get(), tokens, P, 0, 8, 0)) {
                throw std::runtime_error(std::string(name) + ": failed to decode P");
            }
            llama_memory_seq_cp(llama_get_memory(good.get()), P, C, -1, -1);
            if (!poolshare_decode(good.get(), tokens, C, 40, 2, 8)) {
                throw std::runtime_error(std::string(name) + ": failed to decode C");
            }
            const std::vector<uint8_t> st_good = whole_state(good.get());
            llama_context_ptr dst2 = poolshare_ctx(model.get(), cfg);
            const size_t n_good = llama_state_set_data(dst2.get(), st_good.data(), st_good.size());
            const std::string g_p = poolshare_pos(dst2.get(), P);
            const std::string g_c = poolshare_pos(dst2.get(), C);
            // the next token of C in the writer and in the reader
            const bool next_ok = poolshare_decode(good.get(), tokens, C, 42, 1, 10) && poolshare_decode(dst2.get(), tokens, C, 42, 1, 10);
            const bool lsame   = next_ok && poolshare_same_bits(poolshare_logits(good.get()), poolshare_logits(dst2.get()));
            check(cfg, name, n_good == st_good.size() && g_p == poolshare_pos_all(7) && g_c == poolshare_pos_all(9) && lsame,
                "the whole state of a good shared prefix (P at 0..7, C a whole copy with 8, 9) returns " + std::to_string(n_good) + " of " +
                std::to_string(st_good.size()) + " bytes; P after it: " + g_p + ", C: " + g_c + "; the next token of C vs the writer: " +
                (!next_ok ? "a decode failed" : lsame ? "logits same" : "logits differ"));
        }

        // prep-throw, prep-throw-new: an allocation that fails in init_batch leaves the memory as it was (in a child process)
        for (const int is_new : { 0, 1 }) {
            poolshare_prep_arm(self, seed, stdev, (int) (&cfg - poolshare_cfgs), is_new,
                [&](bool ok, const std::string & what) { check(cfg, is_new ? "prep-throw-new" : "prep-throw", ok, what); });
        }

        // seq_cp into C with cells of its own (the fork of every case above is the copy into an empty C)
        poolshare_cp_arm(self, seed, stdev, (int) (&cfg - poolshare_cfgs),
            [&](bool ok, const std::string & what) { check(cfg, "cp-nonempty", ok, what); });
    }

    // the cleanup under exceptions and the entries of an unusable context, unified F16
    {
        const poolshare_cfg & cfg = poolshare_cfgs[0];

        // helper-throw: fail_owners of P (from 3) and C (from 2) while every seq_rm throws: no exception leaves it, both owners are tried,
        // it returns false and the context is unusable
        {
            const char * name = "helper-throw";
            llama_context_ptr lc = poolshare_ctx(model.get(), cfg, 8);
            if (!poolshare_decode(lc.get(), tokens, P, 0, 8, 0) || !poolshare_decode(lc.get(), tokens, C, 16, 8, 0)) {
                throw std::runtime_error(std::string(name) + ": failed to decode P and C");
            }
            const bool usable0 = llama_context_usable(lc.get());
            llama_memory_hybrid_idx * hm = poolshare_mem(lc.get());
            hm->test_refuse_seq_rm(2);
            std::string what = "none";
            int ret = -1; // stays -1 if the call writes no value
            try {
                ret = lc->fail_owners({ { P, 3 }, { C, 2 } }) ? 1 : 0;
            } catch (const std::exception & e) {
                what = e.what();
            }
            const int n_calls = hm->test_seq_rm_calls();
            hm->test_refuse_seq_rm(0);
            const bool usable1 = llama_context_usable(lc.get());
            check(cfg, name, ret == 0 && what == "none", "fail_owners returns " + std::to_string(ret) + (ret < 0 ? " (no value)" : "") +
                ", exception: " + what);
            check(cfg, name, n_calls == 2, "seq_rm calls of the cleanup: " + std::to_string(n_calls));
            check(cfg, name, usable0 && !usable1, std::string("llama_context_usable before / after: ") + (usable0 ? "true" : "false") + " / " +
                (usable1 ? "true" : "false"));
            // the latch stays: a later cleanup without owners, and one that removes C (seq_rm works again)
            int ret_empty = -1;
            int ret_c     = -1;
            try {
                ret_empty = lc->fail_owners({}) ? 1 : 0;
                ret_c     = lc->fail_owners({ { C, -1 } }) ? 1 : 0;
            } catch (const std::exception &) {
            }
            const std::string pos_c   = poolshare_pos(lc.get(), C);
            const bool        usable2 = llama_context_usable(lc.get());
            check(cfg, name, ret_empty == 0 && ret_c == 0 && pos_c == poolshare_pos_all(-1) && !usable2, "a later empty cleanup returns " +
                std::to_string(ret_empty) + ", one that removes C returns " + std::to_string(ret_c) + " (C: " + pos_c + "), llama_context_usable " +
                (usable2 ? "true" : "false"));
        }

        // log-throw: fail_owners of P (from 3) while every seq_rm refuses and the log callback throws at the first line: both removals are
        // tried, no exception leaves it, it returns 0
        {
            const char * name = "log-throw";
            llama_context_ptr lc = poolshare_ctx(model.get(), cfg, 8);
            if (!poolshare_decode(lc.get(), tokens, P, 0, 8, 0)) {
                throw std::runtime_error(std::string(name) + ": failed to decode P");
            }
            llama_memory_hybrid_idx * hm = poolshare_mem(lc.get());
            hm->test_refuse_seq_rm(1);
            llama_log_set(poolshare_log_throw_cb, &pl);
            std::string what = "none";
            int ret = -1;
            try {
                ret = lc->fail_owners({ { P, 3 } }) ? 1 : 0;
            } catch (const std::exception & e) {
                what = e.what();
            }
            llama_log_set(poolshare_log_cb, &pl);
            const int n_calls = hm->test_seq_rm_calls();
            hm->test_refuse_seq_rm(0);
            check(cfg, name, ret == 0 && what == "none" && n_calls == 2, "with a log callback that throws, fail_owners returns " +
                std::to_string(ret) + ", exception: " + what + ", seq_rm calls " + std::to_string(n_calls));
        }

        // oom-latch: the call of helper-throw with allocation k of fail_owners failing (k = 1, 2, ..., a context of its own each, until a
        // call makes fewer than k allocations): the context is unusable at every k, also after a later empty cleanup
        {
            const char * name = "oom-latch";
            std::string bad;
            int64_t k = 0;
            for (;;) {
                k++;
                if (k > 10000) {
                    throw std::runtime_error(std::string(name) + ": no end after 10000 allocations");
                }
                llama_context_ptr lc = poolshare_ctx(model.get(), cfg, 8);
                if (!poolshare_decode(lc.get(), tokens, P, 0, 8, 0) || !poolshare_decode(lc.get(), tokens, C, 16, 8, 0)) {
                    throw std::runtime_error(std::string(name) + ": failed to decode P and C");
                }
                llama_memory_hybrid_idx * hm = poolshare_mem(lc.get());
                hm->test_refuse_seq_rm(2);
                int  ret   = -1;
                bool threw = false;
                // the owners before the fault is armed: their vector allocates
                const std::vector<std::pair<llama_seq_id, llama_pos>> owners = { { P, 3 }, { C, 2 } };
                poolshare_alloc = { k, 0 };
                try {
                    ret = lc->fail_owners(owners) ? 1 : 0;
                } catch (...) {
                    threw = true;
                }
                const int64_t n_alloc = poolshare_alloc.n;
                poolshare_alloc = {};
                hm->test_refuse_seq_rm(0);
                const bool usable1 = llama_context_usable(lc.get());
                int ret_empty = -1;
                try {
                    ret_empty = lc->fail_owners({}) ? 1 : 0;
                } catch (...) {
                }
                const bool usable2 = llama_context_usable(lc.get());
                if (threw || ret != 0 || usable1 || ret_empty != 0 || usable2) {
                    bad = "no, at allocation " + std::to_string(k) + ": returns " + std::to_string(ret) + (threw ? " (an exception)" : "") + ", usable " +
                        (usable1 ? "true" : "false") + ", after an empty cleanup " + std::to_string(ret_empty) + " / usable " + (usable2 ? "true" : "false");
                    break;
                }
                if (n_alloc < k) {
                    break;
                }
            }
            if (bad.empty() && k == 1) {
                throw std::runtime_error(std::string(name) + ": no allocation of fail_owners was counted, the test cannot fail one");
            }
            check(cfg, name, bad.empty(), "an allocation that fails at each allocation of fail_owners leaves the context unusable, also after a " +
                std::string("later empty cleanup: ") + (bad.empty() ? "yes, " + std::to_string(k - 1) + " allocations" : bad));
        }

        // exc-original: the call of abort-throw (the eval callback throws in the second piece) while every seq_rm throws: the caller gets
        // the eval callback's exception, the context is unusable, and a later decode, llama_decode and llama_encode return -3; state-entry:
        // then a probe of a saved sequence state and a load of a saved state fail at their entry and leave the caller's outputs alone
        {
            const char *    name = "exc-original";
            poolshare_abort ab;
            ab.seq      = P;
            ab.pos_last = 15;
            ab.at       = 1;
            llama_context_ptr lc = poolshare_ctx(model.get(), cfg, 8, poolshare_throw_cb, &ab);
            ab.ctx = lc.get();
            if (!poolshare_decode(lc.get(), tokens, C, 0, 8, 0)) {
                throw std::runtime_error(std::string(name) + ": failed to decode B");
            }
            const std::filesystem::path dir = std::filesystem::temp_directory_path();
            const std::string f_seq = (dir / ("test-qwen4-poolshare-" + std::to_string(getpid()) + "-seq.bin")).string();
            const std::string f_all = (dir / ("test-qwen4-poolshare-" + std::to_string(getpid()) + "-all.bin")).string();
            if (llama_state_seq_save_file(lc.get(), f_seq.c_str(), C, tokens.data(), 8) == 0 ||
                    !llama_state_save_file(lc.get(), f_all.c_str(), tokens.data(), 8)) {
                throw std::runtime_error(std::string(name) + ": the states do not save before the failure");
            }
            llama_memory_hybrid_idx * hm = poolshare_mem(lc.get());
            hm->test_refuse_seq_rm(2);
            std::string what = "none";
            ab.armed = true;
            try {
                poolshare_decode_rc(lc.get(), tokens, { P }, 16, 16, 0);
            } catch (const std::exception & e) {
                what = e.what();
            }
            ab.armed = false;
            hm->test_refuse_seq_rm(0);
            poolshare_abort_control(ab, name, 0, 7);
            check(cfg, name, what == "poolshare: an exception in the second piece of the call", "the exception the caller gets: " + what);
            const bool usable1 = llama_context_usable(lc.get());
            check(cfg, name, !usable1, std::string("llama_context_usable after it: ") + (usable1 ? "true" : "false"));
            // the legacy entries run only on a context that refuses decode (this decoder graph has no encoder input)
            const int rc_dec = poolshare_decode_rc(lc.get(), tokens, { C }, 8, 1, 8);
            std::string legacy = "not run, the context still decodes";
            bool legacy_ok = false;
            if (rc_dec == -3) {
                llama_token tok = tokens[8];
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
                const int rc_ldec = llama_decode(lc.get(), llama_batch_get_one(&tok, 1));
                const int rc_lenc = llama_encode(lc.get(), llama_batch_get_one(&tok, 1));
#pragma GCC diagnostic pop
                legacy    = "llama_decode " + std::to_string(rc_ldec) + ", llama_encode " + std::to_string(rc_lenc);
                legacy_ok = rc_ldec == -3 && rc_lenc == -3;
            }
            check(cfg, name, rc_dec == -3 && legacy_ok, "a later decode returns " + std::to_string(rc_dec) + "; " + legacy);
            // the C state functions refuse before they synchronize: a synchronize would count the tokens of the failed call as evaluated
            // (n_p_eval); each returns 0 / false and leaves the caller's outputs alone
            std::string wrap_bad;
            if (!llama_context_usable(lc.get())) {
                std::vector<uint8_t> buf(64, 0xa5);
                uint8_t * const       blocks[1]  = { buf.data() };
                const uint8_t * const cblocks[1] = { buf.data() };
                std::vector<llama_token> toks_w(8, -5);
                size_t n_w = 777;
                const std::string f_tmp = (dir / ("test-qwen4-poolshare-" + std::to_string(getpid()) + "-wrap.bin")).string();
                std::filesystem::remove(f_tmp);
                const std::pair<const char *, std::function<size_t()>> calls[] = {
                    { "llama_state_get_data",            [&]() { return llama_state_get_data(lc.get(), buf.data(), buf.size()); } },
                    { "llama_state_set_data",            [&]() { return llama_state_set_data(lc.get(), buf.data(), buf.size()); } },
                    { "llama_state_load_file",           [&]() { return (size_t) llama_state_load_file(lc.get(), f_all.c_str(), toks_w.data(), toks_w.size(), &n_w); } },
                    { "llama_state_save_file",           [&]() { return (size_t) llama_state_save_file(lc.get(), f_tmp.c_str(), tokens.data(), 8); } },
                    { "llama_state_seq_get_data",        [&]() { return llama_state_seq_get_data(lc.get(), buf.data(), buf.size(), C); } },
                    { "llama_state_seq_set_data",        [&]() { return llama_state_seq_set_data(lc.get(), buf.data(), buf.size(), C); } },
                    { "llama_state_seq_get_data_blocks", [&]() { return llama_state_seq_get_data_blocks(lc.get(), blocks, buf.size(), buf.size(), C, 0); } },
                    { "llama_state_seq_set_data_blocks", [&]() { return llama_state_seq_set_data_blocks(lc.get(), cblocks, buf.size(), buf.size(), C, 0); } },
                    { "llama_state_seq_save_file",       [&]() { return llama_state_seq_save_file(lc.get(), f_tmp.c_str(), C, tokens.data(), 8); } },
                    { "llama_state_seq_load_file",       [&]() { return llama_state_seq_load_file(lc.get(), f_seq.c_str(), C, toks_w.data(), toks_w.size(), &n_w); } },
                };
                for (const auto & c : calls) {
                    const int    n0 = llama_perf_context(lc.get()).n_p_eval;
                    const size_t r  = c.second();
                    const int    n1 = llama_perf_context(lc.get()).n_p_eval;
                    if (r != 0 || n1 != n0) {
                        wrap_bad += (wrap_bad.empty() ? "" : "; ") + std::string(c.first) + " returns " + std::to_string(r) + ", n_p_eval " +
                            std::to_string(n0) + " -> " + std::to_string(n1);
                    }
                }
                const bool untouched = std::all_of(buf.begin(), buf.end(), [](uint8_t b) { return b == 0xa5; }) &&
                    std::all_of(toks_w.begin(), toks_w.end(), [](llama_token t) { return t == -5; }) && n_w == 777 && !std::filesystem::exists(f_tmp);
                if (!untouched) {
                    wrap_bad += (wrap_bad.empty() ? "" : "; ") + std::string("outputs written");
                }
                std::filesystem::remove(f_tmp);
            } else {
                wrap_bad = "not run, the context is usable";
            }
            check(cfg, "state-entry", wrap_bad.empty(), "the C state functions on the unusable context: " +
                (wrap_bad.empty() ? std::string("all 10 return 0 / false before they synchronize, outputs untouched") : wrap_bad));
            const int  n_st0 = pl.n_staging;
            const bool st    = llama_state_staging_reserve(lc.get());
            check(cfg, "state-entry", !st && pl.n_staging - n_st0 == 1, std::string("llama_state_staging_reserve on the unusable context returns ") +
                (st ? "true" : "false") + ", refusal lines " + std::to_string(pl.n_staging - n_st0));
            // each entry refuses with allocation k of its refusal failing (k = 1, 2, ... until a call makes fewer than k): the promised
            // result, no exception
            std::string diag_bad;
            if (!llama_context_usable(lc.get())) {
                common_batch bd(lc.get());
                bd.add(tokens[8], 8, C, true);
                llama_batch_ext * bde = bd.get();
                llama_token tok = tokens[8];
                std::vector<uint8_t> dbuf(64);
                size_t n_d = 777;
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
                const std::tuple<const char *, long long, std::function<long long()>> dcalls[] = {
                    { "llama_process decode",        -3, [&]() { return (long long) llama_process(lc.get(), LLAMA_PROCESS_TYPE_DECODE, bde); } },
                    { "llama_process encode",        -3, [&]() { return (long long) llama_process(lc.get(), LLAMA_PROCESS_TYPE_ENCODE, bde); } },
                    { "llama_decode",                -3, [&]() { return (long long) llama_decode(lc.get(), llama_batch_get_one(&tok, 1)); } },
                    { "llama_encode",                -3, [&]() { return (long long) llama_encode(lc.get(), llama_batch_get_one(&tok, 1)); } },
                    { "llama_state_get_size",         0, [&]() { return (long long) llama_state_get_size(lc.get()); } },
                    { "llama_state_get_data",         0, [&]() { return (long long) llama_state_get_data(lc.get(), dbuf.data(), dbuf.size()); } },
                    { "llama_state_seq_get_size",     0, [&]() { return (long long) llama_state_seq_get_size(lc.get(), C); } },
                    { "llama_state_seq_get_data",     0, [&]() { return (long long) llama_state_seq_get_data(lc.get(), dbuf.data(), dbuf.size(), C); } },
                    { "llama_state_seq_load_file",    0, [&]() { return (long long) llama_state_seq_load_file(lc.get(), f_seq.c_str(), C, nullptr, 0, &n_d); } },
                    { "llama_state_load_file",        0, [&]() { return (long long) llama_state_load_file(lc.get(), f_all.c_str(), nullptr, 0, &n_d); } },
                    { "llama_state_staging_reserve",  0, [&]() { return (long long) llama_state_staging_reserve(lc.get()); } },
                };
#pragma GCC diagnostic pop
                for (const auto & [dname, want, fn] : dcalls) {
                    for (int64_t k = 1; k <= 10000; k++) {
                        long long r     = 0;
                        bool      threw = false;
                        poolshare_alloc = { k, 0 };
                        try {
                            r = fn();
                        } catch (...) {
                            threw = true;
                        }
                        const int64_t n_alloc = poolshare_alloc.n;
                        poolshare_alloc = {};
                        if (threw || r != want) {
                            diag_bad += (diag_bad.empty() ? "" : "; ") + std::string(dname) + " at allocation " + std::to_string(k) + ": " +
                                (threw ? std::string("an exception") : "returns " + std::to_string(r));
                            break;
                        }
                        if (n_alloc < k) {
                            break;
                        }
                    }
                }
            } else {
                diag_bad = "not run, the context is usable";
            }
            check(cfg, "state-entry", diag_bad.empty(), "the refusals with every allocation in them failing in turn: " +
                (diag_bad.empty() ? std::string("all 11 entries refuse, no exception") : diag_bad));
            size_t n_seq_out = 777;
            const size_t n_probe = llama_state_seq_load_file(lc.get(), f_seq.c_str(), C, nullptr, 0, &n_seq_out);
            check(cfg, "state-entry", n_probe == 0 && n_seq_out == 777, "a probe of the saved sequence state returns " +
                std::to_string(n_probe) + ", token count out " + std::to_string(n_seq_out));
            std::vector<llama_token> toks_out(8, -5);
            size_t n_all_out = 777;
            const bool loaded = llama_state_load_file(lc.get(), f_all.c_str(), toks_out.data(), toks_out.size(), &n_all_out);
            const bool untouched = std::all_of(toks_out.begin(), toks_out.end(), [](llama_token t) { return t == -5; });
            check(cfg, "state-entry", !loaded && untouched && n_all_out == 777, std::string("a load of the saved state returns ") +
                (loaded ? "true" : "false") + ", tokens out " + (untouched ? "untouched" : "written") + ", token count out " +
                std::to_string(n_all_out));
            std::filesystem::remove(f_seq);
            std::filesystem::remove(f_all);
        }

        // pos-max: a batch with the position INT32_MAX is invalid when the batch is validated (no decode), INT32_MAX - 1 is not
        {
            llama_context_ptr lc = poolshare_ctx(model.get(), cfg);
            auto accepted = [&](llama_pos pos) {
                common_batch b(lc.get());
                b.add(tokens[0], pos, P, true);
                llama_batch_ext * be = b.get();
                llama_batch_allocr ba((uint32_t) be->n_pos_per_embd);
                return ba.init(*be, *llama_model_get_vocab(model.get()), false);
            };
            const llama_pos imax = std::numeric_limits<llama_pos>::max();
            const bool a_max   = accepted(imax);
            const bool a_below = accepted(imax - 1);
            check(cfg, "pos-max", !a_max && a_below, std::string("a batch at position 2147483647 is ") + (a_max ? "accepted" : "refused") +
                ", at 2147483646 " + (a_below ? "accepted" : "refused"));
        }

        // pos-step: the automatic position after p (llama_batch_compat, positions read at run time), host only
        {
            const llama_pos imax = std::numeric_limits<llama_pos>::max();
            const std::vector<llama_pos> ps = { -1, 0, imax - 2, imax - 1, imax };
            std::string got;
            for (const llama_pos p : ps) {
                got += (got.empty() ? "" : ", ") + std::to_string(llama_batch_compat::pos_after(p));
            }
            check(cfg, "pos-step", got == "0, 1, 2147483646, 2147483647, 2147483647", "the automatic positions after -1, 0, 2147483645, 2147483646, "
                "2147483647: " + got);
        }

        // pos-decode: P with one token at 2147483645, then llama_decode with automatic positions: the token at 2147483646 decodes, the
        // next one (2147483647) is refused (-1) and changes nothing, the context stays usable
        {
            llama_context_ptr lc = poolshare_ctx(model.get(), cfg);
            const llama_pos imax = std::numeric_limits<llama_pos>::max();
            common_batch b(lc.get());
            b.add(tokens[0], imax - 2, P, true);
            if (llama_process(lc.get(), LLAMA_PROCESS_TYPE_DECODE, b.get()) != 0) {
                throw std::runtime_error("pos-decode: failed to decode P at 2147483645");
            }
            llama_token tok[2] = { tokens[1], tokens[2] };
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
            const int rc1 = llama_decode(lc.get(), llama_batch_get_one(&tok[0], 1));
            const std::string pos1 = poolshare_pos(lc.get(), P);
            const int rc2 = llama_decode(lc.get(), llama_batch_get_one(&tok[1], 1));
#pragma GCC diagnostic pop
            const std::string pos2 = poolshare_pos(lc.get(), P);
            const bool usable = llama_context_usable(lc.get());
            check(cfg, "pos-decode", rc1 == 0 && pos1 == poolshare_pos_all(imax - 1) && rc2 == -1 && pos2 == pos1 && usable,
                "the automatic positions after 2147483645: the first returns " + std::to_string(rc1) + " (P: " + pos1 + "), the next returns " +
                std::to_string(rc2) + " (P: " + pos2 + "), llama_context_usable " + (usable ? "true" : "false"));
        }

        // rs-dup: P at 0..7, then three embedding rows of P at the M-RoPE positions 8, 8, 9 (one short ubatch) aborted before its first
        // node. The trim from 8 would roll the recurrent state back by two positions = two rows, to a slot the graph did not write; P must
        // go as a whole. Then P decodes again (from 0 if it is empty) and its next token at 8 gives the logits of a context without the
        // failure
        {
            const char *  name   = "rs-dup";
            const int64_t n_embd = llama_model_n_embd_inp(model.get());
            std::vector<float> rows(3*n_embd);
            for (size_t i = 0; i < rows.size(); i++) {
                rows[i] = 0.01f*(float) ((int) (i % 11) - 5);
            }
            llama_context_ptr ref = poolshare_ctx(model.get(), cfg, 8);
            if (!poolshare_decode(ref.get(), tokens, P, 0, 8, 0) || !poolshare_decode(ref.get(), tokens, P, 8, 1, 8)) {
                throw std::runtime_error(std::string(name) + ": failed to decode the reference");
            }
            const std::vector<float> ref_logits = poolshare_logits(ref.get());

            llama_context_ptr lc = poolshare_ctx(model.get(), cfg, 8);
            poolshare_abort ab;
            ab.ctx      = lc.get();
            ab.seq      = P;
            ab.pos_last = 9;
            ab.at       = 1;
            llama_set_abort_callback(lc.get(), poolshare_abort_cb, &ab);
            if (!poolshare_decode(lc.get(), tokens, P, 0, 8, 0)) {
                throw std::runtime_error(std::string(name) + ": failed to decode P");
            }
            common_batch e(lc.get());
            const llama_pos pos_e[3][4] = { { 8, 8, 8, 0 }, { 8, 8, 8, 0 }, { 9, 9, 9, 0 } };
            for (int k = 0; k < 3; k++) {
                e.add_embd({ rows.data() + k*n_embd, 1, (size_t) n_embd }, pos_e[k], P, k == 2);
            }
            const int n_trim0  = pl.n_trim;
            const int n_whole0 = pl.n_whole;
            ab.armed = true;
            const int rc = llama_process(lc.get(), LLAMA_PROCESS_TYPE_DECODE, e.get());
            ab.armed = false;
            llama_set_abort_callback(lc.get(), nullptr, nullptr);
            if (ab.n_fired != 1 || ab.n_first != 0) {
                throw std::runtime_error(std::string(name) + ": the abort did not fire at the first node of the call of the rows (" +
                    std::to_string(ab.n_fired) + " aborts, " + std::to_string(ab.n_first) + " nodes before)");
            }
            const std::string pos = poolshare_pos(lc.get(), P);
            check(cfg, name, rc == 2 && pos == poolshare_pos_all(-1), "the call of the rows at 8, 8, 9 returns " + std::to_string(rc) +
                ", last position of P after it: " + pos);
            check(cfg, name, pl.n_trim - n_trim0 == 0 && pl.n_whole - n_whole0 == 1, "cleanup lines: removing memory module entries " +
                std::to_string(pl.n_trim - n_trim0) + ", removing the whole sequence " + std::to_string(pl.n_whole - n_whole0));
            const bool again  = llama_memory_seq_pos_max(llama_get_memory(lc.get()), P) < 0;
            const bool dec_ok = (!again || poolshare_decode(lc.get(), tokens, P, 0, 8, 0)) && poolshare_decode(lc.get(), tokens, P, 8, 1, 8);
            const bool same   = dec_ok && poolshare_same_bits(poolshare_logits(lc.get()), ref_logits);
            check(cfg, name, same, std::string("P decoded again ") + (again ? "from 0" : "from 8 only") + ", next token at 8 vs a context without the " +
                "failure: " + (!dec_ok ? "a decode failed" : same ? "logits same" : "logits differ"));
        }
    }

    // record-bound: the canonical valid position (kpool_valid_canon) at the int32 limit and below it, host only: (position, last
    // position of the sequence) -> record
    {
        const llama_pos imax = std::numeric_limits<llama_pos>::max();
        const llama_pos cases[][3] = {
            { imax, imax,     imax }, { imax, imax - 1, imax }, { 5, imax, 5 }, { imax, 9, 10 }, { 12, 9, 10 }, { 10, 9, 10 },
            { 8, 9, 8 }, { imax, -1, 0 }, { 0, -1, 0 },
        };
        for (const auto & c : cases) {
            const llama_pos got = llama_memory_hybrid_idx::kpool_valid_canon(c[0], c[1]);
            check(poolshare_cfgs[0], "record-bound", got == c[2], "record of position " + std::to_string(c[0]) + " with last position " +
                std::to_string(c[1]) + ": " + std::to_string(got));
        }
    }

    // rs-format: the states of sequence 0 (positions 0..7) of a clover-moe context with rs_replay (n_rs_seq 4) and of one without it
    // (n_rs_seq 0), loaded into fresh contexts of both kinds
    {
        const poolshare_cfg & cfg  = poolshare_cfgs[0];
        const char *          name = "rs-format";
        gguf_context_ptr gguf_rs  = get_gguf_ctx(LLM_ARCH_CLOVER_MOE, true);
        llama_model_ptr  model_rs = get_model(gguf_rs.get(), nullptr, seed, stdev, {});
        const std::vector<llama_token> tokens_rs = get_tokens(8, llama_vocab_n_tokens(llama_model_get_vocab(model_rs.get())), seed);
        auto ctx_rs = [&](uint32_t n_rs_seq) {
            llama_context_params cparams = llama_context_default_params();
            cparams.n_ctx           = 256;
            cparams.n_batch         = 16;
            cparams.n_ubatch        = 16;
            cparams.n_seq_max       = 1;
            cparams.n_rs_seq        = n_rs_seq;
            cparams.n_threads       = 4;
            cparams.n_threads_batch = 4;
            llama_context_ptr lc(llama_init_from_model(model_rs.get(), cparams));
            if (!lc) {
                throw std::runtime_error(std::string(name) + ": failed to create a context");
            }
            return lc;
        };
        auto state_of = [&](uint32_t n_rs_seq) {
            llama_context_ptr lc = ctx_rs(n_rs_seq);
            if (!poolshare_decode(lc.get(), tokens_rs, 0, 0, 8, 0)) {
                throw std::runtime_error(std::string(name) + ": failed to decode the writer");
            }
            std::vector<uint8_t> st(llama_state_seq_get_size(lc.get(), 0));
            if (st.empty() || llama_state_seq_get_data(lc.get(), st.data(), st.size(), 0) != st.size()) {
                throw std::runtime_error(std::string(name) + ": the writer's state does not save");
            }
            return st;
        };
        // the bytes read by a fresh reader, and its error line
        auto load = [&](uint32_t n_rs_seq, const std::vector<uint8_t> & st, std::string & err) {
            llama_context_ptr lc = ctx_rs(n_rs_seq);
            pl.load_err.clear();
            const size_t n = llama_state_seq_set_data(lc.get(), st.data(), st.size(), 0);
            err = pl.load_err;
            while (!err.empty() && err.back() == '\n') {
                err.pop_back();
            }
            return n;
        };
        const std::vector<uint8_t> st_on  = state_of(4);
        const std::vector<uint8_t> st_off = state_of(0);
        // the format word, little endian: flags, version 1, 'S', 'R' - once in each state
        auto word_at = [](const std::vector<uint8_t> & st, uint8_t flags, int & n_found) {
            const uint8_t w[4] = { flags, 1, 'S', 'R' };
            size_t at = 0;
            n_found = 0;
            for (size_t i = 0; i + 4 <= st.size(); i++) {
                if (memcmp(st.data() + i, w, 4) == 0) {
                    at = i;
                    n_found++;
                }
            }
            return at;
        };
        int n_on  = 0;
        int n_off = 0;
        word_at(st_on, 1, n_on);
        const size_t at_off = word_at(st_off, 0, n_off);
        check(cfg, name, n_on == 1 && n_off == 1, "format words in the state with rs_replay (flags 1): " + std::to_string(n_on) +
            ", without (flags 0): " + std::to_string(n_off));
        std::string err;
        const size_t n_cross = load(0, st_on, err);
        check(cfg, name, n_cross == 0 && err.find("the recurrent state was written with rs_replay on, this context has rs_replay off") != std::string::npos,
            "the state with rs_replay into a reader without it returns " + std::to_string(n_cross) + ": " + (err.empty() ? "no error line" : err));
        std::string err_on, err_off;
        const size_t n_on_on   = load(4, st_on, err_on);
        const size_t n_off_off = load(0, st_off, err_off);
        check(cfg, name, n_on_on == st_on.size() && n_off_off == st_off.size(), "the same layout: rs_replay -> rs_replay returns " +
            std::to_string(n_on_on) + " of " + std::to_string(st_on.size()) + " bytes, without -> without " + std::to_string(n_off_off) + " of " +
            std::to_string(st_off.size()));
        // a state written before the format word: the one without rs_replay with its word removed (as it is if it holds none)
        std::vector<uint8_t> st_old = st_off;
        if (n_off == 1) {
            st_old.erase(st_old.begin() + at_off, st_old.begin() + at_off + 4);
        }
        std::string err_old_on, err_old_off;
        const size_t n_old_off = load(0, st_old, err_old_off);
        const size_t n_old_on  = load(4, st_old, err_old_on);
        check(cfg, name, n_old_off == st_old.size() && n_old_on == 0 &&
            err_old_on.find("a recurrent state without its format word is read only with rs_replay off") != std::string::npos,
            "a state without the format word: a reader without rs_replay returns " + std::to_string(n_old_off) + " of " +
            std::to_string(st_old.size()) + " bytes, one with rs_replay " + std::to_string(n_old_on) + ": " +
            (err_old_on.empty() ? "no error line" : err_old_on));
    }

    // rs-load: for each memory with a recurrent part, a refused state read into sequence 0 while it holds cells (0..5), next to
    // sequence 1 (0..3) in the same unified cache: the recurrent format word of the state names version 2, or (memories with an
    // attention part) the state comes from a Q8_0 cache and the F16 cache refuses its keys. Rule: a refused read leaves the
    // destination empty in every part and the other sequence as it was, and the destination decodes again; a whole-context state
    // refused the same way leaves the whole memory empty
    for (const llm_arch arch : { LLM_ARCH_CLOVER_MOE, LLM_ARCH_LFM2, LLM_ARCH_QWEN4EXP, LLM_ARCH_MAMBA }) {
        const poolshare_cfg & cfg  = poolshare_cfgs[0];
        gguf_context_ptr gguf_rl  = get_gguf_ctx(arch, moe_mandatory(arch));
        llama_model_ptr  model_rl = get_model(gguf_rl.get(), nullptr, seed, stdev, {});
        const std::vector<llama_token> tokens_rl = get_tokens(16, llama_vocab_n_tokens(llama_model_get_vocab(model_rl.get())), seed);
        // a context (the K and V cache in type_kv, flash attention as the default resolves it), with 0 at 0..5 and 1 at 0..3 if fill
        auto ctx_rl = [&](ggml_type type_kv, bool fill = true) {
            llama_context_params cparams = llama_context_default_params();
            cparams.n_ctx           = 256;
            cparams.n_batch         = 16;
            cparams.n_ubatch        = 16;
            cparams.n_seq_max       = 2;
            cparams.kv_unified      = true;
            cparams.type_k          = type_kv;
            cparams.type_v          = type_kv;
            cparams.n_threads       = 4;
            cparams.n_threads_batch = 4;
            llama_context_ptr lc(llama_init_from_model(model_rl.get(), cparams));
            if (!lc) {
                throw std::runtime_error("rs-load: failed to create a context");
            }
            if (fill && (!poolshare_decode(lc.get(), tokens_rl, 0, 0, 6, 0) || !poolshare_decode(lc.get(), tokens_rl, 1, 8, 4, 0))) {
                throw std::runtime_error("rs-load: failed to decode the sequences");
            }
            return lc;
        };
        auto seq_state = [](llama_context * lc, llama_seq_id seq) {
            std::vector<uint8_t> st(llama_state_seq_get_size(lc, seq));
            st.resize(llama_state_seq_get_data(lc, st.data(), st.size(), seq));
            return st;
        };
        // the recurrent format word (little endian: flags 0 or 1, version 1, 'S', 'R') once in st, with version 2
        auto version_2 = [](std::vector<uint8_t> st) {
            size_t at = 0;
            int    n  = 0;
            for (size_t i = 0; i + 4 <= st.size(); i++) {
                if (st[i] <= 1 && st[i + 1] == 1 && st[i + 2] == 'S' && st[i + 3] == 'R') {
                    at = i;
                    n++;
                }
            }
            if (n != 1) {
                throw std::runtime_error("rs-load: " + std::to_string(n) + " recurrent format words in a state");
            }
            st[at + 1] = 2;
            return st;
        };
        std::string kind;
        const std::string empty = rsload_parts(ctx_rl(GGML_TYPE_F16, false).get(), 0, &kind);
        const std::string name  = "rs-load " + kind;

        // a refused read of st into 0
        auto refused = [&](const char * what, const std::vector<uint8_t> & st) {
            llama_context_ptr lc = ctx_rl(GGML_TYPE_F16);
            const std::string          before = rsload_parts(lc.get(), 0);
            const std::vector<uint8_t> other  = seq_state(lc.get(), 1);
            const size_t      rc    = llama_state_seq_set_data(lc.get(), st.data(), st.size(), 0);
            const std::string after = rsload_parts(lc.get(), 0);
            const bool        same  = seq_state(lc.get(), 1) == other;
            const int         rc_d  = poolshare_decode_rc(lc.get(), tokens_rl, { 0 }, 0, 4, 0);
            check(cfg, name.c_str(), rc == 0 && after == empty && same && rc_d == 0, std::string(what) + " into 0 (" + before + ") returns " +
                std::to_string(rc) + "; 0 after it: " + after + "; 1 (the other sequence): " + (same ? "same" : "differ") +
                "; 0 decodes again from 0: " + std::to_string(rc_d));
        };
        refused("a state of 0 with the recurrent format version 2", version_2(seq_state(ctx_rl(GGML_TYPE_F16).get(), 0)));
        {
            llama_context_ptr lc = ctx_rl(GGML_TYPE_F16);
            std::vector<uint8_t> st(llama_state_get_size(lc.get()));
            st.resize(llama_state_get_data(lc.get(), st.data(), st.size()));
            st = version_2(st);
            const size_t      rc = llama_state_set_data(lc.get(), st.data(), st.size());
            const std::string a0 = rsload_parts(lc.get(), 0);
            const std::string a1 = rsload_parts(lc.get(), 1);
            check(cfg, name.c_str(), rc == 0 && a0 == empty && a1 == empty, "a whole state with the recurrent format version 2 returns " +
                std::to_string(rc) + "; 0 after it: " + a0 + "; 1 after it: " + a1);
        }
        if (kind != "recurrent") {
            refused("a state of 0 from a Q8_0 cache", seq_state(ctx_rl(GGML_TYPE_Q8_0).get(), 0));
        }

        // rs-load, a state that ends inside the recurrent metadata (an exception in state_read_meta): a whole state after the first cell
        // and 6 bytes of the second, so one cell already holds its position and owner, leaves the whole memory empty (every recurrent
        // cell too) and 0 decodes from 0; a state of 0 that ends inside its cell leaves 0 empty and 1 as it was
        auto cut_meta = [](const std::vector<uint8_t> & st, bool whole) {
            size_t at = 0;
            int    n  = 0;
            for (size_t i = 0; i + 4 <= st.size(); i++) {
                if (st[i] <= 1 && st[i + 1] == 1 && st[i + 2] == 'S' && st[i + 3] == 'R') {
                    at = i;
                    n++;
                }
            }
            if (n != 1 || at + 8 > st.size()) {
                throw std::runtime_error("rs-load: " + std::to_string(n) + " recurrent format words in a state");
            }
            // after the word: the cell count, then per cell its position, its owner count, its owners (whole states), its pending count
            // (rs_replay, flag 1)
            uint32_t n_cells = 0;
            memcpy(&n_cells, st.data() + at + 4, sizeof(n_cells));
            size_t end = at + 8 + 6;
            if (whole) {
                uint32_t n_seq = 0;
                if (n_cells < 2 || at + 16 > st.size()) {
                    throw std::runtime_error("rs-load: a whole state with " + std::to_string(n_cells) + " recurrent cells");
                }
                memcpy(&n_seq, st.data() + at + 12, sizeof(n_seq));
                end = at + 8 + 8 + 4*(size_t) n_seq + (st[at] & 1 ? 4 : 0) + 6;
            }
            if (end > st.size()) {
                throw std::runtime_error("rs-load: the cut is after the end of the state");
            }
            return std::vector<uint8_t>(st.begin(), st.begin() + end);
        };
        {
            llama_context_ptr lc = ctx_rl(GGML_TYPE_F16);
            std::vector<uint8_t> st(llama_state_get_size(lc.get()));
            st.resize(llama_state_get_data(lc.get(), st.data(), st.size()));
            st = cut_meta(st, true);
            const size_t      rc = llama_state_set_data(lc.get(), st.data(), st.size());
            const std::string a0 = rsload_parts(lc.get(), 0);
            const std::string a1 = rsload_parts(lc.get(), 1);
            // the recurrent part: used cells, and cells with a position, an owner or a tail
            llama_memory_i *         mem = llama_get_memory(lc.get());
            llama_memory_recurrent * mr  = dynamic_cast<llama_memory_recurrent *>(mem);
            if (auto * mi = dynamic_cast<llama_memory_hybrid_idx *>(mem)) {
                mr = mi->get_mem_recr();
            } else if (auto * mh = dynamic_cast<llama_memory_hybrid *>(mem)) {
                mr = mh->get_mem_recr();
            } else if (auto * ms = dynamic_cast<llama_memory_hybrid_iswa *>(mem)) {
                mr = ms->get_mem_recr();
            }
            // taken before the decode below, which uses a cell
            int n_set = 0;
            for (uint32_t i = 0; mr && i < mr->size; i++) {
                n_set += mr->cells[i].pos != -1 || !mr->cells[i].seq_id.empty() || mr->cells[i].tail != -1;
            }
            const int64_t     used  = mr ? (int64_t) mr->used : -1;
            const std::string cells = mr ? "used " + std::to_string(used) + ", cells with a position, owner or tail " + std::to_string(n_set) :
                std::string("no recurrent part");
            const int rc_d = poolshare_decode_rc(lc.get(), tokens_rl, { 0 }, 0, 4, 0);
            check(cfg, name.c_str(), rc == 0 && a0 == empty && a1 == empty && used == 0 && n_set == 0 && rc_d == 0,
                "a whole state that ends inside the recurrent metadata returns " + std::to_string(rc) + "; 0 after it: " + a0 + "; 1 after it: " +
                a1 + "; recurrent part: " + cells + "; 0 decodes from 0: " + std::to_string(rc_d));
        }
        refused("a state of 0 that ends inside the recurrent metadata", cut_meta(seq_state(ctx_rl(GGML_TYPE_F16).get(), 0), false));
    }

    // swa-load: an LFM2 (hybrid-iswa, SWA window 32, an SWA cache of 256 cells), sequence 1 with positions 0..15 in cells 184..199 and
    // 16..63 in cells 16..63, cells 0..15 free and the search head at 0 (sequences 2 and 3 placed and removed). A state of sequence 0
    // (32 cells, written by another context) loaded into 0 takes cells 0..15 and the cells of 1 outside its window from 16 on
    // (positions 16..31), and removes 0..15 of 1 below them. Control: accepted, 1 loses those cells. Refused by the recurrent format
    // version 2 (after the SWA part) or by a state that ends inside the rows of the SWA part: the whole context state (every cell of
    // every part with its rows, masked ones too) is as before (0 was empty), and after a token of 1 at 64 in this context and in one
    // without the load the two whole states are the same; with flash attention on and off (V transposed)
    {
        const poolshare_cfg & cfg   = poolshare_cfgs[0];
        gguf_context_ptr gguf_sw  = get_gguf_ctx(LLM_ARCH_LFM2, moe_mandatory(LLM_ARCH_LFM2));
        llama_model_ptr  model_sw = get_model(gguf_sw.get(), nullptr, seed, stdev, {});
        const std::vector<llama_token> tokens_sw = get_tokens(256, llama_vocab_n_tokens(llama_model_get_vocab(model_sw.get())), seed);
        for (const bool fa : { true, false }) {
            const std::string name = std::string("swa-load fa ") + (fa ? "on" : "off");
            auto ctx_sw = [&](bool setup) {
                llama_context_params cparams = llama_context_default_params();
                cparams.n_ctx           = 256;
                cparams.n_batch         = 256;
                cparams.n_ubatch        = 16;
                cparams.n_seq_max       = 4;
                cparams.kv_unified      = true;
                cparams.type_k          = GGML_TYPE_F16;
                cparams.type_v          = GGML_TYPE_F16;
                cparams.flash_attn_type = fa ? LLAMA_FLASH_ATTN_TYPE_ENABLED : LLAMA_FLASH_ATTN_TYPE_DISABLED;
                cparams.n_threads       = 4;
                cparams.n_threads_batch = 4;
                llama_context_ptr lc(llama_init_from_model(model_sw.get(), cparams));
                if (!lc) {
                    throw std::runtime_error("swa-load: failed to create a context");
                }
                llama_memory_t mem = llama_get_memory(lc.get());
                // 2 in cells 0..15, 3 in 16..183, 1 at 0..15 in 184..199; without 3, 1 at 16..63 in 16..63; without 2 (a removal moves
                // the search head down to the first cell it frees)
                const bool ok = !setup || (
                    poolshare_decode(lc.get(), tokens_sw, 2, 0, 16, 0) && poolshare_decode(lc.get(), tokens_sw, 3, 16, 168, 0) &&
                    poolshare_decode(lc.get(), tokens_sw, 1, 184, 16, 0) && llama_memory_seq_rm(mem, 3, -1, -1) &&
                    poolshare_decode(lc.get(), tokens_sw, 1, 200, 48, 16) && llama_memory_seq_rm(mem, 2, -1, -1));
                if (!ok) {
                    throw std::runtime_error("swa-load: failed to build the cache");
                }
                return lc;
            };
            auto whole = [](llama_context * lc) {
                std::vector<uint8_t> st(llama_state_get_size(lc));
                st.resize(llama_state_get_data(lc, st.data(), st.size()));
                return st;
            };
            // sequence 1 in the SWA cache: its positions and cells
            auto swa_1 = [](llama_context * lc) {
                auto * ms = dynamic_cast<llama_memory_hybrid_iswa *>(llama_get_memory(lc));
                if (!ms) {
                    throw std::runtime_error("swa-load: the memory is not hybrid-iswa");
                }
                const llama_kv_cache * kv = ms->get_mem_attn()->get_swa();
                return std::to_string(kv->seq_pos_min(1)) + ".." + std::to_string(kv->seq_pos_max(1)) + " (" +
                    std::to_string(kv->get_cells(1).seq_pos_get(1).size()) + " cells)";
            };
            std::vector<uint8_t> st0;
            {
                llama_context_ptr src = ctx_sw(false);
                if (!poolshare_decode(src.get(), tokens_sw, 0, 32, 32, 0)) {
                    throw std::runtime_error("swa-load: failed to decode the state of 0");
                }
                st0.resize(llama_state_seq_get_size(src.get(), 0));
                st0.resize(llama_state_seq_get_data(src.get(), st0.data(), st0.size(), 0));
            }
            // the recurrent format word in st0 (as version_2 of rs-load)
            size_t at = 0;
            int    n_at = 0;
            for (size_t i = 0; i + 4 <= st0.size(); i++) {
                if (st0[i] <= 1 && st0[i + 1] == 1 && st0[i + 2] == 'S' && st0[i + 3] == 'R') {
                    at = i;
                    n_at++;
                }
            }
            if (n_at != 1 || at == 0) {
                throw std::runtime_error("swa-load: " + std::to_string(n_at) + " recurrent format words in the state of 0");
            }
            {
                llama_context_ptr lc = ctx_sw(true);
                const std::string b  = swa_1(lc.get());
                const size_t      rc = llama_state_seq_set_data(lc.get(), st0.data(), st0.size(), 0);
                const std::string a  = swa_1(lc.get());
                check(cfg, name.c_str(), rc == st0.size() && a != b, "control: the state of 0 accepted returns " + std::to_string(rc) +
                    " of " + std::to_string(st0.size()) + " bytes; 1 in the SWA cache: " + b + " -> " + a);
            }
            auto refused_sw = [&](const char * what, const std::vector<uint8_t> & st) {
                llama_context_ptr lc     = ctx_sw(true);
                llama_context_ptr ref    = ctx_sw(true);
                const std::vector<uint8_t> before = whole(lc.get());
                const std::string b  = swa_1(lc.get());
                const size_t      rc = llama_state_seq_set_data(lc.get(), st.data(), st.size(), 0);
                const std::string a  = swa_1(lc.get());
                const bool same = whole(lc.get()) == before;
                check(cfg, name.c_str(), rc == 0 && same && a == b, std::string(what) + " returns " + std::to_string(rc) +
                    "; the whole state after it vs before: " + (same ? "same" : "differ") + "; 1 in the SWA cache: " + b + " -> " + a);
                const int  rc_l = poolshare_decode_rc(lc.get(),  tokens_sw, { 1 }, 248, 1, 64);
                const int  rc_r = poolshare_decode_rc(ref.get(), tokens_sw, { 1 }, 248, 1, 64);
                const bool next = whole(lc.get()) == whole(ref.get());
                check(cfg, name.c_str(), rc_l == 0 && rc_r == 0 && next, std::string("then a token of 1 at 64 returns ") +
                    std::to_string(rc_l) + " (without the load " + std::to_string(rc_r) + "), the whole state vs without the load: " +
                    (next ? "same" : "differ") + " (" + what + ")");
            };
            {
                std::vector<uint8_t> st = st0;
                st[at + 1] = 2;
                refused_sw("the state of 0 with the recurrent format version 2", st);
            }
            refused_sw("the state of 0 that ends inside the rows of its SWA part", std::vector<uint8_t>(st0.begin(), st0.begin() + at - 1));
        }
    }

    // rs-legacy: qwen4exp refuses a state whose recurrent part has no format word (written before it; such a state is the one with the
    // word removed), of a sequence or whole, by name: the destination (whole: the memory) is empty afterwards, the other sequence as
    // it was, and the context decodes; the same states with the word load, and the next token equals a context that decoded it. Other
    // models keep the rule of rs-format (a state without the word is read with rs_replay off)
    {
        const poolshare_cfg & cfg  = poolshare_cfgs[0];
        const char *          name = "rs-legacy";
        // a qwen4exp context, unified F16, with 0 at 0..5 and 1 at 0..3 if fill
        auto ctx_lg = [&](bool fill) {
            llama_context_params cparams = llama_context_default_params();
            cparams.n_ctx           = 256;
            cparams.n_batch         = 16;
            cparams.n_ubatch        = 16;
            cparams.n_seq_max       = 2;
            cparams.kv_unified      = true;
            cparams.type_k          = GGML_TYPE_F16;
            cparams.type_v          = GGML_TYPE_F16;
            cparams.n_threads       = 4;
            cparams.n_threads_batch = 4;
            llama_context_ptr lc(llama_init_from_model(model.get(), cparams));
            if (!lc) {
                throw std::runtime_error("rs-legacy: failed to create a context");
            }
            if (fill && (!poolshare_decode(lc.get(), tokens, 0, 0, 6, 0) || !poolshare_decode(lc.get(), tokens, 1, 8, 4, 0))) {
                throw std::runtime_error("rs-legacy: failed to decode the sequences");
            }
            return lc;
        };
        // st without its recurrent format word (flags 0 or 1, version 1, 'S', 'R'; once in st)
        auto old_writer = [](std::vector<uint8_t> st) {
            size_t at = 0;
            int    n  = 0;
            for (size_t i = 0; i + 4 <= st.size(); i++) {
                if (st[i] <= 1 && st[i + 1] == 1 && st[i + 2] == 'S' && st[i + 3] == 'R') {
                    at = i;
                    n++;
                }
            }
            if (n != 1) {
                throw std::runtime_error("rs-legacy: " + std::to_string(n) + " recurrent format words in a state");
            }
            st.erase(st.begin() + at, st.begin() + at + 4);
            return st;
        };
        auto last_err = [&]() {
            std::string err = pl.load_err;
            while (!err.empty() && err.back() == '\n') {
                err.pop_back();
            }
            return err.empty() ? std::string("no error line") : err;
        };
        // the logits of a token of 0 at 6 (the token after the history of 0)
        auto next_logits = [&](llama_context * lc) {
            if (!poolshare_decode(lc, tokens, 0, 6, 1, 6)) {
                return std::vector<float>();
            }
            const float * l = llama_get_logits_ith(lc, -1);
            return std::vector<float>(l, l + n_vocab);
        };
        const std::string reason = "a qwen4exp state without the recurrent format word comes from an older writer and is refused";
        std::vector<uint8_t> st_new;
        {
            llama_context_ptr writer = ctx_lg(true);
            st_new.resize(llama_state_seq_get_size(writer.get(), 0));
            st_new.resize(llama_state_seq_get_data(writer.get(), st_new.data(), st_new.size(), 0));
        }
        {
            const std::vector<uint8_t> st = old_writer(st_new);
            llama_context_ptr lc = ctx_lg(true);
            const std::string          before = rsload_parts(lc.get(), 0);
            std::vector<uint8_t>       other(llama_state_seq_get_size(lc.get(), 1));
            other.resize(llama_state_seq_get_data(lc.get(), other.data(), other.size(), 1));
            pl.load_err.clear();
            const size_t      rc    = llama_state_seq_set_data(lc.get(), st.data(), st.size(), 0);
            const std::string err   = last_err();
            const std::string after = rsload_parts(lc.get(), 0);
            std::vector<uint8_t> other_after(llama_state_seq_get_size(lc.get(), 1));
            other_after.resize(llama_state_seq_get_data(lc.get(), other_after.data(), other_after.size(), 1));
            const bool same = other_after == other;
            const int  rc_d = poolshare_decode_rc(lc.get(), tokens, { 0 }, 0, 4, 0);
            check(cfg, name, rc == 0 && err.find(reason) != std::string::npos && after == "attention -1, recurrent -1, indexer -1" && same && rc_d == 0,
                "the state of 0 without the format word into 0 (" + before + ") returns " + std::to_string(rc) + ": " + err + "; 0 after it: " +
                after + "; 1: " + (same ? "same" : "differ") + "; 0 decodes again from 0: " + std::to_string(rc_d));
        }
        {
            llama_context_ptr ref = ctx_lg(false);
            if (!poolshare_decode(ref.get(), tokens, 0, 0, 6, 0)) {
                throw std::runtime_error("rs-legacy: failed to decode the reference");
            }
            const std::vector<float> l_ref = next_logits(ref.get());
            llama_context_ptr lc = ctx_lg(false);
            const size_t      rc    = llama_state_seq_set_data(lc.get(), st_new.data(), st_new.size(), 0);
            const std::string after = rsload_parts(lc.get(), 0);
            const std::vector<float> l = next_logits(lc.get());
            const bool same = !l.empty() && l.size() == l_ref.size() && memcmp(l.data(), l_ref.data(), l.size()*sizeof(float)) == 0;
            check(cfg, name, rc == st_new.size() && same, "the state of 0 with the format word into a new context returns " + std::to_string(rc) +
                " of " + std::to_string(st_new.size()) + " bytes; 0 after it: " + after + "; its next token vs a context that decoded 0: logits " +
                (l.empty() ? std::string("none") : same ? "same" : "differ"));
        }
        std::vector<uint8_t> wst_new;
        std::vector<float>   l_writer;
        {
            llama_context_ptr writer = ctx_lg(true);
            wst_new.resize(llama_state_get_size(writer.get()));
            wst_new.resize(llama_state_get_data(writer.get(), wst_new.data(), wst_new.size()));
            l_writer = next_logits(writer.get());
        }
        {
            const std::vector<uint8_t> st = old_writer(wst_new);
            llama_context_ptr lc = ctx_lg(true);
            pl.load_err.clear();
            const size_t      rc   = llama_state_set_data(lc.get(), st.data(), st.size());
            const std::string err  = last_err();
            const std::string a0   = rsload_parts(lc.get(), 0);
            const std::string a1   = rsload_parts(lc.get(), 1);
            const int         rc_d = poolshare_decode_rc(lc.get(), tokens, { 0 }, 0, 4, 0);
            check(cfg, name, rc == 0 && err.find(reason) != std::string::npos && a0 == "attention -1, recurrent -1, indexer -1" && a1 == a0 && rc_d == 0,
                "the whole state without the format word returns " + std::to_string(rc) + ": " + err + "; 0 after it: " + a0 + "; 1 after it: " +
                a1 + "; 0 decodes from 0: " + std::to_string(rc_d));
        }
        {
            llama_context_ptr lc = ctx_lg(false);
            const size_t      rc = llama_state_set_data(lc.get(), wst_new.data(), wst_new.size());
            const std::string a0 = rsload_parts(lc.get(), 0);
            const std::string a1 = rsload_parts(lc.get(), 1);
            const std::vector<float> l = next_logits(lc.get());
            const bool same = !l.empty() && l.size() == l_writer.size() && memcmp(l.data(), l_writer.data(), l.size()*sizeof(float)) == 0;
            check(cfg, name, rc == wst_new.size() && same, "the whole state with the format word into a new context returns " + std::to_string(rc) +
                " of " + std::to_string(wst_new.size()) + " bytes; 0 after it: " + a0 + "; 1 after it: " + a1 +
                "; the next token of 0 vs the writer: logits " + (l.empty() ? std::string("none") : same ? "same" : "differ"));
        }
    }

    // seq-set-alloc: llama_state_seq_set_data() whose first allocation (its reader) fails returns 0 with an error line and throws
    // nothing; the reader is made before any change, so 0 and 1 are as before, and the same state then loads
    {
        const poolshare_cfg & cfg  = poolshare_cfgs[0];
        const char *          name = "seq-set-alloc";
        llama_context_params cparams = llama_context_default_params();
        cparams.n_ctx           = 256;
        cparams.n_batch         = 16;
        cparams.n_ubatch        = 16;
        cparams.n_seq_max       = 2;
        cparams.kv_unified      = true;
        cparams.type_k          = GGML_TYPE_F16;
        cparams.type_v          = GGML_TYPE_F16;
        cparams.n_threads       = 4;
        cparams.n_threads_batch = 4;
        llama_context_ptr lc(llama_init_from_model(model.get(), cparams));
        if (!lc || !poolshare_decode(lc.get(), tokens, 0, 0, 6, 0) || !poolshare_decode(lc.get(), tokens, 1, 8, 4, 0)) {
            throw std::runtime_error("seq-set-alloc: failed to create or fill a context");
        }
        std::vector<uint8_t> st(llama_state_seq_get_size(lc.get(), 0));
        st.resize(llama_state_seq_get_data(lc.get(), st.data(), st.size(), 0));
        const std::string p0 = rsload_parts(lc.get(), 0);
        const std::string p1 = rsload_parts(lc.get(), 1);
        pl.load_err.clear();
        size_t      rc = 1;
        std::string threw;
        poolshare_alloc = { 1, 0 };
        try {
            rc = llama_state_seq_set_data(lc.get(), st.data(), st.size(), 0);
        } catch (const std::exception & e) {
            threw = std::string("threw ") + e.what();
        } catch (...) {
            threw = "threw an exception that is not a std::exception";
        }
        const int64_t n_alloc = poolshare_alloc.n;
        poolshare_alloc = {};
        std::string err = pl.load_err;
        while (!err.empty() && err.back() == '\n') {
            err.pop_back();
        }
        const std::string a0 = rsload_parts(lc.get(), 0);
        const std::string a1 = rsload_parts(lc.get(), 1);
        check(cfg, name, n_alloc >= 1 && threw.empty() && rc == 0 && err.find("state_seq_set_data: error loading state: ") != std::string::npos &&
            a0 == p0 && a1 == p1, "the state of 0 into 0 with its first allocation failing: " + (threw.empty() ? "returns " + std::to_string(rc) : threw) +
            "; " + (err.empty() ? std::string("no error line") : err) + "; 0: " + (a0 == p0 ? "as before" : a0) + "; 1: " + (a1 == p1 ? "as before" : a1));
        const size_t      rc2  = llama_state_seq_set_data(lc.get(), st.data(), st.size(), 0);
        const std::string b0   = rsload_parts(lc.get(), 0);
        const int         rc_d = poolshare_decode_rc(lc.get(), tokens, { 0 }, 6, 1, 6);
        check(cfg, name, rc2 == st.size() && b0 == p0 && rc_d == 0, "the same state then returns " + std::to_string(rc2) + " of " +
            std::to_string(st.size()) + " bytes; 0 after it: " + (b0 == p0 ? "as before" : b0) + "; 0 decodes at 6: " + std::to_string(rc_d));
    }

    // seq-get-alloc: each allocation of a state save of sequence 0 fails in turn, in the four forms of the saves of llama-server (a child
    // process per form: a save that fails in a destructor ends the process): every save returns 0 with an error line and throws nothing
    // (a context checkpoint: throws, it does not abort) or gives the bytes of a save without a failure, the memory stays as it was, and
    // then the save gives those bytes, they load into 0 and 0 decodes its next token
    for (int v = 0; v < 4; v++) {
        static const char * const forms[4] = { "get_data_ext", "get_data_ext staged", "get_data_blocks staged", "checkpoint update_tgt" };
        int status = 0;
        const std::string out   = run_check_child(self, "--poolshare-get-child", seed, stdev, {}, { std::to_string(v) }, false, &status);
        const std::string sweep = poolshare_field(out, "sweep");
        const std::string bad   = poolshare_field(out, "bad");
        const std::string after = poolshare_field(out, "after");
        long long n_saves  = 0;
        long long n_failed = 0;
        long long n_full   = 0;
        const bool parsed = sscanf(sweep.c_str(), "%lld %lld %lld", &n_saves, &n_failed, &n_full) == 3;
        const bool exited = WIFEXITED(status) && WEXITSTATUS(status) == 0;
        check(poolshare_cfgs[0], "seq-get-alloc", exited && parsed && n_saves > 0 && n_failed + n_full == n_saves && bad.empty() &&
            after == "save same, load all bytes, decode 0", std::string(forms[v]) + ": the child " +
            (WIFSIGNALED(status) ? "ends by signal " + std::to_string(WTERMSIG(status)) : "exits with " + std::to_string(WEXITSTATUS(status))) +
            "; " + (parsed ? std::to_string(n_saves) + " saves with a failed allocation, " + std::to_string(n_failed) + " failed, " +
                std::to_string(n_full) + " full" : std::string("no sweep line")) + "; " + (bad.empty() ? std::string("no bad save") : "bad save " + bad) +
            "; then: " + (after.empty() ? std::string("no result") : after));
    }

    // abort-kv: a llama model (attention cache only), unified F16, every token in the sequences 0 and 1: a call at 0..15 in two pieces
    // of 8 aborted after the first node of its second piece keeps the first piece of both sequences; the rest goes on from 8
    {
        const poolshare_cfg & cfg  = poolshare_cfgs[0];
        const char *          name = "abort-kv";
        gguf_context_ptr gguf_kv  = get_gguf_ctx(LLM_ARCH_LLAMA, false);
        llama_model_ptr  model_kv = get_model(gguf_kv.get(), nullptr, seed, stdev, {});
        const std::vector<llama_token> tokens_kv = get_tokens(16, llama_vocab_n_tokens(llama_model_get_vocab(model_kv.get())), seed);
        llama_context_params cparams = llama_context_default_params();
        cparams.n_ctx           = 256;
        cparams.n_batch         = 16;
        cparams.n_ubatch        = 8;
        cparams.n_seq_max       = 2;
        cparams.kv_unified      = true;
        cparams.type_k          = GGML_TYPE_F16;
        cparams.type_v          = GGML_TYPE_F16;
        cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        cparams.n_threads       = 4;
        cparams.n_threads_batch = 4;
        llama_context_ptr kv(llama_init_from_model(model_kv.get(), cparams));
        if (!kv) {
            throw std::runtime_error("failed to create the llama context of abort-kv");
        }
        llama_memory_t mem_kv = llama_get_memory(kv.get());
        if (dynamic_cast<llama_kv_cache *>(mem_kv) == nullptr) {
            throw std::runtime_error("abort-kv: the memory is not an attention cache only");
        }
        auto span = [&](llama_seq_id s) {
            return "[" + std::to_string(llama_memory_seq_pos_min(mem_kv, s)) + ", " + std::to_string(llama_memory_seq_pos_max(mem_kv, s)) + "]";
        };
        poolshare_abort ab;
        ab.ctx      = kv.get();
        ab.seq      = 0;
        ab.pos_last = 15;
        ab.at       = 1;
        llama_set_abort_callback(kv.get(), poolshare_abort_cb, &ab);
        const int n_whole0 = pl.n_whole;
        ab.armed = true;
        const int rc = poolshare_decode_rc(kv.get(), tokens_kv, { 0, 1 }, 0, 16, 0);
        ab.armed = false;
        poolshare_abort_control(ab, name, rc, 7);
        LOG("      qwen4exp poolshare, %s, %s: abort at call %lld of the second piece, %lld calls in the first\n",
            cfg.name, name, (long long) ab.n_second, (long long) ab.n_first);
        check(cfg, name, rc == 2, "the failed call of 0 and 1 returns " + std::to_string(rc));
        check(cfg, name, span(0) == "[0, 7]", "positions of 0 after the failed call: " + span(0));
        check(cfg, name, span(1) == "[0, 7]", "positions of 1 after the failed call: " + span(1));
        check(cfg, name, pl.n_whole - n_whole0 == 0, "whole-sequence removals logged: " + std::to_string(pl.n_whole - n_whole0));
        const int rc_again = poolshare_decode_rc(kv.get(), tokens_kv, { 0, 1 }, 8, 8, 8);
        check(cfg, name, rc_again == 0 && span(0) == "[0, 15]" && span(1) == "[0, 15]", "the call again of 8..15 returns " +
            std::to_string(rc_again) + ", positions of 0 " + span(0) + ", of 1 " + span(1));
        llama_set_abort_callback(kv.get(), nullptr, nullptr);
    }

    LOG("qwen4exp poolshare: %d checks, %d failed\n", n_checks, n_failed);

    llama_log_set(nullptr, nullptr);
    return n_failed == 0 && n_checks > 0 ? 0 : 1;
}
#else
static int test_poolshare_cp_child(const size_t, const float, const int, const int) {
    return 1;
}

static int test_poolshare_prep_child(const size_t, const float, const int, const int, const int) {
    return 1;
}

static int test_poolshare_get_child(const size_t, const float, const int, const int) {
    return 1;
}

static int test_poolshare(const char *, const size_t, const float) {
    LOG("--poolshare reads the internal memory types and forks, not on Windows: skipped, not a pass\n");
    return 77;
}
#endif

#ifndef _WIN32
// --embd-refusal: a qwen4exp context without embeddings ("chat") and with embeddings and each pooling type; a qwen4exp chat context
// that asks llama_set_embeddings to turn embeddings on ("setter"); a llama chat context that does the same ("control"). One child
// process per case, so that a case that aborts in decode does not end the test
static const char * const embd_cases[] = { "chat", "none", "mean", "cls", "last", "rank", "setter", "control" };

// the lines a child logs: the error lines (also on stderr) and the number of graph reserves
struct embd_log {
    std::string errors;
    int32_t     n_reserve = 0;

    // the error lines of qwen4exp embeddings: at creation and in llama_set_embeddings
    size_t n_refused() const {
        size_t n = 0;
        for (size_t pos = errors.find("not supported for architecture 'qwen4exp'"); pos != std::string::npos;
                pos = errors.find("not supported for architecture 'qwen4exp'", pos + 1)) {
            n++;
        }
        return n;
    }
};

// what embd_decode reads after each decode: the logits of each row, the embeddings of each row, the pooled embeddings of the sequence
enum embd_read { EMBD_READ_LOGITS, EMBD_READ_ROWS, EMBD_READ_SEQ };

struct embd_run {
    uint64_t hash  = 1469598103934665603ULL;
    int64_t  n_out = 0;
    int64_t  n_bad = 0; // missing or not finite
};

// a piece of 64 tokens of sequence 1, then one of sequence 0, every row an output; the FNV hash of what is read; false if a decode fails
static bool embd_decode(llama_context * ctx, const llama_model * model, const std::vector<llama_token> & tokens, const embd_read read,
        embd_run & run) {
    auto take = [&](const float * v, int64_t n) {
        if (v == nullptr) {
            run.n_bad++;
            return;
        }
        for (int64_t j = 0; j < n; j++) {
            uint32_t bits;
            memcpy(&bits, &v[j], sizeof(bits));
            run.hash = (run.hash ^ bits)*1099511628211ULL;
            run.n_bad += std::isfinite(v[j]) ? 0 : 1;
        }
        run.n_out++;
    };
    const int64_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    common_batch batch(ctx);
    for (const llama_seq_id s : { 1, 0 }) {
        batch.clear();
        for (uint32_t i = 0; i < 64; i++) {
            batch.add(tokens[64*s + i], (llama_pos) i, s, true);
        }
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
            printf("embd-refusal: the decode of sequence %d failed\n", s);
            return false;
        }
        if (read == EMBD_READ_LOGITS) {
            for (int32_t i = 0; i < 64; i++) {
                take(llama_get_logits_ith(ctx, i), n_vocab);
            }
        } else if (read == EMBD_READ_ROWS) {
            for (int32_t i = 0; i < 64; i++) {
                take(llama_get_embeddings_ith(ctx, i), llama_model_n_embd_out(model));
            }
        } else {
            take(llama_get_embeddings_seq(ctx, s), llama_pooling_type(ctx) == LLAMA_POOLING_TYPE_RANK ?
                llama_model_n_cls_out(model) : llama_model_n_embd_out(model));
        }
    }
    return true;
}

// rc 0: decoded, every output there and finite, every check of the case held; 2: context refused with the error line of qwen4exp
// embeddings; 1: other failure
static int test_embd_refusal_child(const size_t seed, const float stdev, const std::string & name) {
    embd_log log;
    llama_log_set([](ggml_log_level level, const char * text, void * user_data) {
        embd_log * log = (embd_log *) user_data;
        if (strstr(text, "sched_reserve: reserving") != nullptr) {
            log->n_reserve++;
        }
        if (level == GGML_LOG_LEVEL_ERROR) {
            log->errors.append(text);
            fputs(text, stderr);
        }
    }, &log);

    const bool control = name == "control";
    const llm_arch arch = control ? LLM_ARCH_LLAMA : LLM_ARCH_QWEN4EXP;
    gguf_context_ptr gguf_ctx = get_gguf_ctx(arch, !control);
    if (!control) {
        gguf_set_val_u32(gguf_ctx.get(), llama_arch_kv_name(LLM_ARCH_QWEN4EXP, LLM_KV_ATTENTION_INDEXER_TOP_K).c_str(), 64);
    }
    llama_model_ptr model = get_model(gguf_ctx.get(), nullptr, seed, stdev, {});
    const std::vector<llama_token> tokens = get_tokens(128, llama_vocab_n_tokens(llama_model_get_vocab(model.get())), seed);

    // "setter" and "control" make their contexts without embeddings, as "chat"
    const bool embd = name != "chat" && name != "setter" && !control;
    const enum llama_pooling_type pooling =
        name == "none" ? LLAMA_POOLING_TYPE_NONE :
        name == "mean" ? LLAMA_POOLING_TYPE_MEAN :
        name == "cls"  ? LLAMA_POOLING_TYPE_CLS  :
        name == "last" ? LLAMA_POOLING_TYPE_LAST :
        name == "rank" ? LLAMA_POOLING_TYPE_RANK : LLAMA_POOLING_TYPE_UNSPECIFIED;
    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx           = 1024;
    cparams.n_batch         = 64;
    cparams.n_ubatch        = 64;
    cparams.n_seq_max       = 2;
    cparams.kv_unified      = true;
    cparams.n_threads       = 4;
    cparams.n_threads_batch = 4;
    cparams.embeddings      = embd;
    cparams.pooling_type    = pooling;

    // setter: first the chat context as the reference (logits hash, graph reserves of its decodes)
    embd_run ref;
    int32_t n_reserve_ref = 0;
    if (name == "setter") {
        llama_context_ptr ctx_ref(llama_init_from_model(model.get(), cparams));
        if (!ctx_ref) {
            printf("embd-refusal setter: the reference context failed\n");
            return 1;
        }
        const int32_t n_reserve0 = log.n_reserve;
        if (!embd_decode(ctx_ref.get(), model.get(), tokens, EMBD_READ_LOGITS, ref)) {
            return 1;
        }
        n_reserve_ref = log.n_reserve - n_reserve0;
        printf("embd-refusal setter: reference chat context: %" PRId64 " outputs, %" PRId64 " missing or not finite, hash %016" PRIx64
            ", %d graph reserves in decode\n", ref.n_out, ref.n_bad, ref.hash, n_reserve_ref);
        fflush(stdout);
    }

    llama_context_ptr ctx(llama_init_from_model(model.get(), cparams));
    if (!ctx) {
        const bool named = log.n_refused() > 0;
        printf("embd-refusal %s: context refused, %s\n", name.c_str(), named ? "with the qwen4exp line" : "without the qwen4exp line");
        fflush(stdout);
        return named ? 2 : 1;
    }

    bool ok = true;
    auto check = [&](bool cond, const char * what) {
        printf("embd-refusal %s: %s: %s\n", name.c_str(), what, cond ? "OK" : "FAIL");
        fflush(stdout);
        ok = ok && cond;
    };

    embd_read read = !embd ? EMBD_READ_LOGITS : pooling == LLAMA_POOLING_TYPE_NONE ? EMBD_READ_ROWS : EMBD_READ_SEQ;
    if (name == "setter") {
        // turning embeddings off changes nothing; turning them on is refused with one line and leaves the context as made
        llama_set_embeddings(ctx.get(), false);
        check(log.n_refused() == 0 && !ctx->get_cparams().embeddings, "set_embeddings(false): no error line, embeddings off");
        llama_set_embeddings(ctx.get(), true);
        check(log.n_refused() == 1, "set_embeddings(true): one error line naming qwen4exp");
        check(!ctx->get_cparams().embeddings, "set_embeddings(true): embeddings still off");
    } else if (control) {
        const size_t n_errors = log.errors.size();
        llama_set_embeddings(ctx.get(), true);
        check(log.errors.size() == n_errors && ctx->get_cparams().embeddings, "llama: set_embeddings(true): no error line, embeddings on");
        read = llama_pooling_type(ctx.get()) == LLAMA_POOLING_TYPE_NONE ? EMBD_READ_ROWS : EMBD_READ_SEQ;
    }

    const int32_t n_reserve0 = log.n_reserve;
    embd_run run;
    if (!embd_decode(ctx.get(), model.get(), tokens, read, run)) {
        fflush(stdout);
        return 1;
    }
    printf("embd-refusal %s: decoded, %" PRId64 " outputs, %" PRId64 " missing or not finite, hash %016" PRIx64 "\n", name.c_str(),
        run.n_out, run.n_bad, run.hash);
    fflush(stdout);

    if (name == "setter") {
        check(run.n_out == ref.n_out && run.n_bad == 0 && run.hash == ref.hash, "decode: the logits of the reference (same hash)");
        check(log.n_reserve - n_reserve0 == n_reserve_ref, "decode: as many graph reserves as the reference");
        // no embeddings, no older rows: every getter returns NULL
        bool none = llama_get_embeddings(ctx.get()) == nullptr;
        for (const llama_seq_id s : { 0, 1 }) {
            none = none && llama_get_embeddings_seq(ctx.get(), s) == nullptr;
        }
#ifdef NDEBUG
        // invalid ids abort in a debug build
        for (const int32_t i : { 0, 63, -1 }) {
            none = none && llama_get_embeddings_ith(ctx.get(), i) == nullptr;
        }
#endif
        check(none, "llama_get_embeddings / _seq / _ith (NDEBUG) return NULL");
        llama_set_embeddings(ctx.get(), false);
        check(log.n_refused() == 1 && !ctx->get_cparams().embeddings, "set_embeddings(false) after the refusal: no error line");
    } else if (control) {
        check(run.n_out == (read == EMBD_READ_ROWS ? 128 : 2), "llama: an embeddings output for every row (or sequence)");
    }
    return ok && run.n_bad == 0 && run.n_out > 0 ? 0 : 1;
}

static int test_embd_refusal(const char * self, const size_t seed, const float stdev) {
    bool ok = true;
    for (const char * name : embd_cases) {
        fflush(stdout);
        fflush(stderr);
        const pid_t pid = fork();
        GGML_ASSERT(pid >= 0);
        if (pid == 0) {
            setenv("GGML_DISABLE_CUDA", "1", 1);
            const std::string seed_s  = std::to_string(seed);
            const std::string stdev_s = std::to_string(stdev);
            execl(self, self, "--embd-refusal-child", name, "-s", seed_s.c_str(), "-d", stdev_s.c_str(), (char *) nullptr);
            _exit(127);
        }
        int status = 0;
        waitpid(pid, &status, 0);
        const int rc = WIFEXITED(status) ? WEXITSTATUS(status) : -1;
        // the contexts without embeddings decode (setter: refused and unchanged, control: embeddings on); every embeddings case is
        // refused at creation
        const bool decodes = strcmp(name, "chat") == 0 || strcmp(name, "setter") == 0 || strcmp(name, "control") == 0;
        const int want = decodes ? 0 : 2;
        const std::string got = WIFSIGNALED(status) ? "killed by signal " + std::to_string(WTERMSIG(status)) :
            rc == 0 ? "decoded" : rc == 2 ? "refused with the qwen4exp line" : "failed, rc " + std::to_string(rc);
        const std::string what =
            strcmp(name, "chat")    == 0 ? "qwen4exp without embeddings" :
            strcmp(name, "setter")  == 0 ? "qwen4exp without embeddings, llama_set_embeddings(true) refused" :
            strcmp(name, "control") == 0 ? "llama without embeddings, llama_set_embeddings(true) turns them on" :
            std::string("qwen4exp embeddings, pooling ") + name;
        LOG("%s: %s: %s\n", what.c_str(), got.c_str(), rc == want ? "OK" : "FAIL");
        ok = ok && rc == want;
    }
    LOG("qwen4exp embeddings refusal: %s\n", ok ? "OK" : "FAIL");
    return ok ? 0 : 1;
}
#else
static int test_embd_refusal_child(const size_t, const float, const std::string &) {
    return 1;
}

static int test_embd_refusal(const char *, const size_t, const float) {
    LOG("--embd-refusal forks, not on Windows: skipped, not a pass\n");
    return 77;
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
    const char * mtp_reserve_model = nullptr;
    const char * mtp_reserve_arm   = nullptr;
    const char * mtp_reserve_fault = nullptr;
    bool qsa_window = false;
    bool qsa_tok_settle = false;
    bool ple_order = false;
    bool poolshare = false;
    int  poolshare_cp_child_fd  = -1;
    int  poolshare_cp_child_cfg = -1;
    int  poolshare_prep_child_fd  = -1;
    int  poolshare_prep_child_cfg = -1;
    int  poolshare_prep_child_new = -1;
    int  poolshare_get_child_fd   = -1;
    int  poolshare_get_child_form = -1;
    int  poolshare_tok_child_fd   = -1;
    int  poolshare_tok_child_cfg  = -1;
    bool one_seq_rows = false;
    bool one_seq_split = false;
    bool one_owner = false;
    bool sched_chk = false;
    bool qsa_tok_sched_only = false;
    bool qsa_store_only_count = false;
    bool kpool_h13 = false;
    bool kpool_pad1 = false;
    bool qsa_checks = false;
    bool qsa_checks_nan = false;
    bool qsa_checks_poison = false;
    int  kpool_pad_full = 0; // 1: CPU, 2: the ROCm device
    bool kpool_pad_residual = false;
    bool ckpt_staged = false;
    int  ckpt_staged_child_fd = -1;
    bool prewarm = false;
    int  prewarm_child_fd = -1;
    int  eh_pairs = 0; // 1: CPU, 2: ROCm device
    int  eh_pairs_child_fd = -1;
    std::string eh_pairs_child_group;
    bool eh_pairs_child_gpu = false;
    int  ple_mlock_child_fd = -1;
    std::string ple_mlock_child_name;
    std::string ple_mlock_child_path;
    bool embd_refusal = false;
    std::string embd_refusal_child;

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
        } else if (strcmp(argv[i], "--mtp-reserve-model") == 0) {
            if (i + 1 >= argc) {
                usage(argv);
                return 1;
            }
            mtp_reserve       = true;
            mtp_reserve_model = argv[++i];
        } else if (strcmp(argv[i], "--mtp-reserve-arm") == 0) {
            if (i + 1 >= argc || (strcmp(argv[i + 1], "on") != 0 && strcmp(argv[i + 1], "off") != 0)) {
                usage(argv);
                return 1;
            }
            mtp_reserve_arm = argv[++i];
        } else if (strcmp(argv[i], "--mtp-reserve-fault") == 0) {
            if (i + 1 >= argc || strcmp(argv[i + 1], "span") != 0) {
                usage(argv);
                return 1;
            }
            mtp_reserve_fault = argv[++i];
        } else if (strcmp(argv[i], "--qsa-window") == 0) {
            qsa_window = true;
        } else if (strcmp(argv[i], "--qsa-tok-settle") == 0) {
            qsa_tok_settle = true;
        } else if (strcmp(argv[i], "--ple-order") == 0) {
            ple_order = true;
        } else if (strcmp(argv[i], "--poolshare") == 0) {
            poolshare = true;
        } else if (strcmp(argv[i], "--poolshare-cp-child") == 0) {
            if (i + 2 < argc) {
                poolshare_cp_child_fd  = std::stoi(argv[++i]);
                poolshare_cp_child_cfg = std::stoi(argv[++i]);
            } else {
                usage(argv);
                return 1;
            }
        } else if (strcmp(argv[i], "--poolshare-tok-child") == 0) {
            if (i + 2 < argc) {
                poolshare_tok_child_fd  = std::stoi(argv[++i]);
                poolshare_tok_child_cfg = std::stoi(argv[++i]);
            } else {
                usage(argv);
                return 1;
            }
        } else if (strcmp(argv[i], "--poolshare-get-child") == 0) {
            if (i + 2 < argc) {
                poolshare_get_child_fd   = std::stoi(argv[++i]);
                poolshare_get_child_form = std::stoi(argv[++i]);
            } else {
                usage(argv);
                return 1;
            }
        } else if (strcmp(argv[i], "--poolshare-prep-child") == 0) {
            if (i + 3 < argc) {
                poolshare_prep_child_fd  = std::stoi(argv[++i]);
                poolshare_prep_child_cfg = std::stoi(argv[++i]);
                poolshare_prep_child_new = std::stoi(argv[++i]);
            } else {
                usage(argv);
                return 1;
            }
        } else if (strcmp(argv[i], "--one-seq-rows") == 0) {
            one_seq_rows = true;
        } else if (strcmp(argv[i], "--one-seq-split") == 0) {
            one_seq_split = true;
        } else if (strcmp(argv[i], "--one-owner") == 0) {
            one_owner = true;
        } else if (strcmp(argv[i], "--sched-check") == 0) {
            sched_chk = true;
        } else if (strcmp(argv[i], "--qsa-tok-sched-only") == 0) {
            qsa_tok_sched_only = true;
        } else if (strcmp(argv[i], "--qsa-store-only-count") == 0) {
            qsa_store_only_count = true;
        } else if (strcmp(argv[i], "--kpool-h13") == 0) {
            kpool_h13 = true;
        } else if (strcmp(argv[i], "--kpool-pad1") == 0) {
            kpool_pad1 = true;
        } else if (strcmp(argv[i], "--qsa-checks") == 0) {
            qsa_checks = true;
        } else if (strcmp(argv[i], "--qsa-checks-nan") == 0) {
            qsa_checks_nan = true;
        } else if (strcmp(argv[i], "--kpool-pad-full") == 0) {
            kpool_pad_full = 1;
        } else if (strcmp(argv[i], "--kpool-pad-full-gpu") == 0) {
            kpool_pad_full = 2;
        } else if (strcmp(argv[i], "--kpool-pad-residual") == 0) {
            kpool_pad_residual = true;
        } else if (strcmp(argv[i], "--qsa-checks-poison") == 0) {
            qsa_checks_poison = true;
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
                eh_pairs_child_group = argv[++i];
                eh_pairs_child_gpu  = strcmp(argv[++i], "1") == 0;
            } else {
                usage(argv);
                return 1;
            }
        } else if (strcmp(argv[i], "--embd-refusal") == 0) {
            embd_refusal = true;
        } else if (strcmp(argv[i], "--embd-refusal-child") == 0) {
            if (i + 1 < argc) {
                embd_refusal_child = argv[++i];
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
            return test_mtp_reserve(seed, stdev, mtp_reserve_model, mtp_reserve_arm, mtp_reserve_fault);
        }
        if (qsa_window) {
            return test_qsa_window(seed, stdev);
        }
        if (qsa_tok_settle) {
            return test_qsa_tok_settle(seed, stdev);
        }
        if (ple_order) {
            return test_ple_order(seed, stdev);
        }
        if (poolshare_cp_child_fd >= 0) {
            return test_poolshare_cp_child(seed, stdev, poolshare_cp_child_fd, poolshare_cp_child_cfg);
        }
        if (poolshare_tok_child_fd >= 0) {
            return test_poolshare_tok_child(seed, stdev, poolshare_tok_child_fd, poolshare_tok_child_cfg);
        }
        if (poolshare_prep_child_fd >= 0) {
            return test_poolshare_prep_child(seed, stdev, poolshare_prep_child_fd, poolshare_prep_child_cfg, poolshare_prep_child_new);
        }
        if (poolshare_get_child_fd >= 0) {
            return test_poolshare_get_child(seed, stdev, poolshare_get_child_fd, poolshare_get_child_form);
        }
        if (poolshare) {
            return test_poolshare(argv[0], seed, stdev);
        }
        if (one_seq_rows) {
            return test_one_seq_rows(seed, stdev);
        }
        if (one_owner) {
            return test_one_owner(seed, stdev);
        }
        if (qsa_store_only_count) {
            return test_qsa_store_only_count(seed, stdev);
        }
        if (kpool_h13) {
            return test_kpool_h13(seed, stdev);
        }
        if (kpool_pad1) {
            return test_kpool_pad1(seed, stdev);
        }
#ifndef _WIN32
        if (sched_chk) {
            return test_sched_check(seed, stdev);
        }
        if (qsa_tok_sched_only) {
            return test_qsa_tok_sched_only(seed, stdev);
        }
        if (one_seq_split) {
            return test_one_seq_split(seed, stdev);
        }
#endif
        if (qsa_checks) {
            return test_qsa_checks(seed, stdev);
        }
        if (qsa_checks_nan) {
            return test_qsa_checks_nan(seed, stdev);
        }
        if (qsa_checks_poison) {
            return test_qsa_checks_poison(seed, stdev);
        }
        if (kpool_pad_full > 0) {
            return test_kpool_pad_full(seed, stdev, kpool_pad_full == 2);
        }
        if (kpool_pad_residual) {
            return test_kpool_pad_residual(seed, stdev);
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
            return test_eh_pairs_child(seed, stdev, eh_pairs_child_fd, eh_pairs_child_group, eh_pairs_child_gpu);
        }
        if (eh_pairs > 0) {
            return test_eh_pairs(argv[0], seed, stdev, eh_pairs == 2);
        }
        if (!embd_refusal_child.empty()) {
            return test_embd_refusal_child(seed, stdev, embd_refusal_child);
        }
        if (embd_refusal) {
            return test_embd_refusal(argv[0], seed, stdev);
        }
        return test_backends(arch_filter, seed, stdev, verbosity, target_backend);
    } catch (const std::exception & err) {
        fprintf(stderr, "encountered runtime error: %s\n", err.what());
        return -1;
    }
}
