#include "llama-context.h"

#include "ggml.h"
#include "llama-arch.h"
#include "llama-graph.h"
#include "llama-impl.h"
#include "llama-batch.h"
#include "llama-io.h"
#include "llama-memory.h"
#include "llama-memory-hybrid.h"
#include "llama-memory-hybrid-idx.h"
#include "llama-qsa-tok-reserve.h"
#include "llama-sched-piece.h"
#include "llama-memory-hybrid-iswa.h"
#include "llama-memory-recurrent.h"
#include "llama-mmap.h"
#include "llama-model.h"
#include "llama-moe-cache.h"
#include "llama-ext.h"
#include "llama-sampler.h"
#include "llama-witness.h"
#include "llama.h"

#include "ggml-alloc.h"
#include "ggml-cpp.h"
#include "ggml-kperf.h"

#ifdef GGML_HIP_GFX1103_FAST
#include "ggml-qwen35-decode.h"
#endif

#include <algorithm>
#include <atomic>
#include <cinttypes>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>

//
// llama_context
//

// check that each folded weight in the graph gets its Hadamard transform, and each latent lookup gets the inverse
// without this check, an arch that skips the transform helpers loads and computes wrong results
static void llama_verify_hadamard_graph(
        ggml_cgraph * gf,
        const llama_hadamard_rotations & rotations,
        const llama_hadamard_rotations & inverses,
        const llama_moe_cache * moe_cache) {
    // the MoE cache gives the matmul a copy of the expert weights, so the copy also needs the transform of its source
    llama_hadamard_rotations forward = rotations;
    for (const auto & [w, t] : rotations) {
        if (const ggml_tensor * cached = moe_cache ? moe_cache->get_experts(w) : nullptr) {
            forward.emplace(cached, t);
        }
    }

    auto unwrap = [](const ggml_tensor * t) {
        while (t && (t->op == GGML_OP_RESHAPE || t->op == GGML_OP_VIEW)) {
            t = t->src[0];
        }
        return t;
    };

    std::map<const ggml_tensor *, bool> lookups; // get_rows results of latent tables

    for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
        const ggml_tensor * node = ggml_graph_node(gf, i);

        if (node->op == GGML_OP_GET_ROWS && inverses.count(node->src[0])) {
            lookups.emplace(node, false);
            continue;
        }

        if (node->op != GGML_OP_MUL_MAT && node->op != GGML_OP_MUL_MAT_ID) {
            continue;
        }

        if (node->op == GGML_OP_MUL_MAT && ((const int32_t *) node->op_params)[1] == GGML_HINT_SRC0_IS_HADAMARD) {
            const auto lk = lookups.find(unwrap(node->src[1]));
            if (lk != lookups.end()) {
                lk->second = true;
            }
            continue;
        }

        const auto it = forward.find(node->src[0]);
        if (it == forward.end()) {
            if (inverses.count(node->src[0])) {
                throw std::runtime_error(format(
                    "Hadamard-latent table '%s' is used as a head without a forward transform", node->src[0]->name));
            }
            continue;
        }
        const ggml_tensor * src = unwrap(node->src[1]);
        const bool transformed = src && src->op == GGML_OP_MUL_MAT &&
            ((const int32_t *) src->op_params)[1] == GGML_HINT_SRC0_IS_HADAMARD &&
            src->src[0] == it->second.rot;
        if (!transformed) {
            throw std::runtime_error(format(
                "Hadamard-folded weight '%s' is consumed without its activation transform; "
                "this graph's matmul path does not support prism.hadamard folding",
                node->src[0]->name));
        }
    }

    for (const auto & [node, ok] : lookups) {
        if (!ok) {
            for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
                const ggml_tensor * n2 = ggml_graph_node(gf, i);
                for (int s = 0; s < GGML_MAX_SRC && n2->src[s]; ++s) {
                    if (unwrap(n2->src[s]) == node) {
                        LLAMA_LOG_WARN("%s: latent lookup '%s' consumed by op=%s name='%s' src%d hint=%d\n",
                                __func__, node->name, ggml_op_name(n2->op), n2->name, s,
                                ((const int32_t *) n2->op_params)[1]);
                    }
                }
            }
            throw std::runtime_error(format(
                "Hadamard-latent table '%s' is read without the inverse transform",
                node->src[0]->name));
        }
    }
}

static llm_graph_type ctx_type_to_graph_type(llama_context_type ctx_type) {
    switch (ctx_type) {
        case LLAMA_CONTEXT_TYPE_DEFAULT: return LLM_GRAPH_TYPE_DEFAULT;
        case LLAMA_CONTEXT_TYPE_MTP    : return LLM_GRAPH_TYPE_DECODER_MTP;
    }
    throw std::runtime_error("Unsupported ctx type");
}

// contexts that do not support embeddings: llama_init_from_model refuses them with embeddings on, llama_context::set_embeddings does not
// turn embeddings on for them. qwen4exp target contexts for now: with pooling NONE, MEAN, CLS and LAST the context aborted in the graph
// reserve or in decode; RANK decoded, but qwen4exp has no classification head, so it is refused as a capability. MTP draft contexts are
// not checked.
static bool llama_embeddings_refused(llm_arch arch, llama_context_type ctx_type) {
    return arch == LLM_ARCH_QWEN4EXP && ctx_type != LLAMA_CONTEXT_TYPE_MTP;
}

struct llm_fused_op_probe {
    llm_fused_op op;
    const char * name;
    uint32_t n_tokens_per_seq;
};

static const llm_fused_op_probe llm_fused_op_flash_attn_probe = {
    /*.op               =*/ LLM_FUSED_OP_FLASH_ATTN,
    /*.name             =*/ "Flash Attention",
    /*.n_tokens_per_seq =*/ 1,
};

static const llm_fused_op_probe llm_fused_op_flash_attn_kv_rows_probe = {
    /*.op               =*/ LLM_FUSED_OP_FLASH_ATTN_KV_ROWS,
    /*.name             =*/ "Flash Attention over K/V rows",
    /*.n_tokens_per_seq =*/ 1,
};

static const llm_fused_op_probe llm_fused_op_dsv4_hc_pre_probe = {
    /*.op               =*/ LLM_FUSED_OP_DSV4_HC_PRE,
    /*.name             =*/ "fused DeepSeek V4 HC pre",
    /*.n_tokens_per_seq =*/ 1,
};

static const llm_fused_op_probe llm_fused_op_dsv4_hc_comb_probe = {
    /*.op               =*/ LLM_FUSED_OP_DSV4_HC_COMB,
    /*.name             =*/ "fused DeepSeek V4 HC comb",
    /*.n_tokens_per_seq =*/ 1,
};

static const llm_fused_op_probe llm_fused_op_dsv4_hc_post_probe = {
    /*.op               =*/ LLM_FUSED_OP_DSV4_HC_POST,
    /*.name             =*/ "fused DeepSeek V4 HC post",
    /*.n_tokens_per_seq =*/ 1,
};

static const llm_fused_op_probe llm_fused_op_top_k_mask_probe = {
    /*.op               =*/ LLM_FUSED_OP_TOP_K_MASK,
    /*.name             =*/ "fused top-k mask",
    /*.n_tokens_per_seq =*/ 1,
};

namespace {
struct kperf_model_scope {
    const char * prev;
    explicit kperf_model_scope(const char * arch) : prev(ggml_kperf_set_thread_model(arch)) {}
    ~kperf_model_scope() { ggml_kperf_set_thread_model(prev); }
};
} // namespace

// GGML_DISPATCH_WITNESS=1: the dispatch witness lines (llama_context::dispatch_witness)
static bool llama_dispatch_witness_on() {
    static const bool on = [] {
        const char * e = getenv("GGML_DISPATCH_WITNESS");
        return e != nullptr && strcmp(e, "1") == 0;
    }();
    return on;
}

namespace {
// GGML_DISPATCH_WITNESS=1: the end line of the record of a ubatch, written on every exit of its graph compute: close() with the status
// when the compute returns, the destructor with status=exception when it throws. Nothing here throws: a log callback that throws loses
// the line (the record then has no end line, which a judge of the records refuses), it does not fail the ubatch
struct dispatch_witness_end {
    const uint64_t id; // 0: the witness is off
    bool closed = false;

    explicit dispatch_witness_end(uint64_t id) : id(id) {}

    void close(ggml_status status) noexcept {
        closed = true;
        if (id != 0) {
            try {
                LLAMA_LOG_INFO("DISPATCH_WITNESS llama-end id=%llu status=%d\n", (unsigned long long) id, (int) status);
            } catch (...) {
            }
        }
    }

    ~dispatch_witness_end() {
        if (id != 0 && !closed) {
            try {
                LLAMA_LOG_INFO("DISPATCH_WITNESS llama-end id=%llu status=exception\n", (unsigned long long) id);
            } catch (...) {
            }
        }
    }
};
} // namespace

llama_context::llama_context(
        const llama_model & model,
              llama_context_params params) :
    model(model),
    cvec(std::make_unique<llama_adapter_cvec>()),
    loras(std::make_unique<llama_adapter_loras>()),
    // MTP uses the embd input for the hidden state
    balloc(std::make_unique<llama_batch_allocr>(model.hparams.n_pos_per_embd(),
                llm_arch_supports_mixed_batch(model.arch) && params.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT)) {
    // TODO warning when creating llama_context with awkward ctx size that is not a power of 2,
    //     may need to be backend-dependent
    LLAMA_LOG_INFO("%s: constructing llama_context\n", __func__);

    if (llama_dispatch_witness_on()) {
        static std::atomic<int32_t> n_created{0};
        witness_ctx_id = n_created++;
    }

    ggml_kperf_set_model(llm_arch_name(model.arch));
    kperf_model_scope kperf_scope(llm_arch_name(model.arch));

    t_start_us = model.t_start_us;
    t_load_us  = model.t_load_us;

    const auto & hparams = model.hparams;

    cparams.n_seq_max = std::max(1u, params.n_seq_max);
    if (cparams.n_seq_max > LLAMA_MAX_SEQ) {
        throw std::runtime_error("n_seq_max must be <= " + std::to_string(LLAMA_MAX_SEQ));
    }

    cparams.n_rs_seq = params.n_rs_seq;
    if (cparams.n_rs_seq > 0 && (!llm_arch_supports_rs_rollback(model.arch) || !hparams.causal_attn)) {
        LLAMA_LOG_DEBUG("%s: n_rs_seq=%u requested but model does not support recurrent partial rollback; clamping to 0\n",
                        __func__, cparams.n_rs_seq);
        cparams.n_rs_seq = 0;
    }

    // delta-net rollback keeps one state and the inputs of the last ubatch; the gdn op replays the kept tokens before the new ones
    cparams.rs_replay = cparams.n_rs_seq > 0 && (
            model.arch == LLM_ARCH_QWEN35 || model.arch == LLM_ARCH_QWEN35MOE || model.arch == LLM_ARCH_QWEN4EXP ||
            model.arch == LLM_ARCH_CLOVER_MOE ||
            // KDA
            model.arch == LLM_ARCH_KIMI_K3 || model.arch == LLM_ARCH_KIMI_K31 || model.arch == LLM_ARCH_GLM5_NEXT ||
            model.arch == LLM_ARCH_BAILINGMOE3 || model.arch == LLM_ARCH_RAON1_MINI);
#ifdef GGML_HIP_GFX1103_FAST
    // gfx1103 build: the fused recurrent ops of qwen35, qwen35moe and qwen4exp read and write rollback snapshots
    // (gated on kperf entries so GGML_KPERF_OFF=all restores upstream rs_replay=true behavior)
    {
        const char * arch = llm_arch_name(model.arch);
        if (model.arch == LLM_ARCH_QWEN35) {
            if (ggml_kperf_on_for(GGML_KPERF_QWEN35_GDN1, arch)) {
                cparams.rs_replay = false;
            }
        } else if (model.arch == LLM_ARCH_QWEN35MOE || model.arch == LLM_ARCH_QWEN4EXP) {
            if (ggml_kperf_on_for(GGML_KPERF_QWEN35MOE_GDNN, arch) || ggml_kperf_on_for(GGML_KPERF_QWEN35MOE_RS1, arch)) {
                cparams.rs_replay = false;
            }
        }
    }
#endif

    cparams.n_threads               = params.n_threads;
    cparams.n_threads_batch         = params.n_threads_batch;
    cparams.yarn_ext_factor         = params.yarn_ext_factor  >= 0.0f ? params.yarn_ext_factor  : hparams.yarn_ext_factor;
    cparams.yarn_attn_factor        = params.yarn_attn_factor >= 0.0f ? params.yarn_attn_factor : hparams.yarn_attn_factor;
    cparams.yarn_beta_fast          = params.yarn_beta_fast   >= 0.0f ? params.yarn_beta_fast   : hparams.yarn_beta_fast;
    cparams.yarn_beta_slow          = params.yarn_beta_slow   >= 0.0f ? params.yarn_beta_slow   : hparams.yarn_beta_slow;
    cparams.embeddings              = params.embeddings;
    cparams.embeddings_nextn        = false;
    cparams.embeddings_nextn_masked = false;
    cparams.offload_kqv             = params.offload_kqv;
    cparams.no_perf                 = params.no_perf;

    // +1: id n_layer() taps the output of the last layer ("input" of the head)
    cparams.embeddings_layer_inp.resize(hparams.n_layer() + 1, false);
    cparams.embeddings_layer_inp_dev = false;
    cparams.embeddings_nextn_dev     = false;
    cparams.ctx_state_src            = nullptr;
    embd_layer_inp.resize(hparams.n_layer() + 1);

    cparams.ctx_type          = params.ctx_type;
    cparams.mtp_hnorm_type    = params.mtp_hnorm_type;
    if (model.arch == LLM_ARCH_QWEN4EXP) {
        // the role and the HIT kind of the route lines: the target, or the MTP draft by the type of its K cache
        qsa_tok_routes.mtp      = params.ctx_type == LLAMA_CONTEXT_TYPE_MTP;
        qsa_tok_routes.hit_kind = qsa_tok_routes.mtp ? std::string("draft_") + ggml_type_name(params.type_k) : "target";
        cparams.qsa_tok_routes  = &qsa_tok_routes;
    }
    if (cparams.mtp_hnorm_type == LLAMA_MTP_HNORM_TYPE_AUTO) {
        cparams.mtp_hnorm_type = hparams.nextn_hnorm_per_stream ? LLAMA_MTP_HNORM_TYPE_STREAM : LLAMA_MTP_HNORM_TYPE_GLOBAL;
    }
    cparams.rope_scaling_type = params.rope_scaling_type;
    cparams.pooling_type      = params.pooling_type;

    cparams.n_ctx            = params.n_ctx           == 0    ? hparams.n_ctx_train           : params.n_ctx;
    cparams.rope_freq_base   = params.rope_freq_base  == 0.0f ? hparams.rope_freq_base_train  : params.rope_freq_base;
    cparams.rope_freq_scale  = params.rope_freq_scale == 0.0f ? hparams.rope_freq_scale_train : params.rope_freq_scale;

    cparams.n_ctx_orig_yarn  = params.yarn_orig_ctx    != 0 ? params.yarn_orig_ctx    :
                               hparams.n_ctx_orig_yarn != 0 ? hparams.n_ctx_orig_yarn :
                                                              hparams.n_ctx_train;

    cparams.cb_eval           = params.cb_eval;
    cparams.cb_eval_user_data = params.cb_eval_user_data;

    cparams.ctx_other = nullptr;

    // TODO: more generic
    if (model.arch == LLM_ARCH_GEMMA4_ASSISTANT) {
        if (params.ctx_other == nullptr) {
            // TODO: change from runtime_error to llama_exception to avoid printing error message
            throw std::runtime_error("Gemma4Assistant requires ctx_other to be set (this warning is normal during memory fitting)");
        }

        cparams.ctx_other = params.ctx_other;
    }

    if (model.arch == LLM_ARCH_EAGLE3 || model.arch == LLM_ARCH_DFLASH) {
        if (model.tok_embd == nullptr || model.output == nullptr) {
            if (params.ctx_other == nullptr) {
                throw std::runtime_error(model.arch_name() + " requires ctx_other to be set (this warning is normal during memory fitting)");
            }
            cparams.ctx_other = params.ctx_other;
        } else if (model.arch == LLM_ARCH_DFLASH) {
            // used to read the target's layer input device buffer
            cparams.ctx_other = params.ctx_other;
        }
    }

    // a qwen4exp MTP draft model loaded with no_tok_embd_output takes the token embedding and the output head of ctx_other
    if (model.arch == LLM_ARCH_QWEN4EXP && (model.tok_embd == nullptr || model.output == nullptr)) {
        if (params.ctx_type != LLAMA_CONTEXT_TYPE_MTP || params.ctx_other == nullptr) {
            throw std::runtime_error("a qwen4exp model without token embedding or output head needs an MTP context with ctx_other (this warning is normal during memory fitting)");
        }
        const llama_model & io = params.ctx_other->get_model();
        const int64_t n_embd  = hparams.n_embd;
        const int64_t n_vocab = model.vocab.n_tokens();
        const auto shape_ok = [&](const ggml_tensor * t) {
            return t != nullptr && t->ne[0] == n_embd && t->ne[1] == n_vocab;
        };
        if (!shape_ok(io.tok_embd) || !shape_ok(io.output)) {
            throw std::runtime_error(format("the model of ctx_other has no token embedding or output head of %" PRId64 " x %" PRId64
                    " (n_embd x n_vocab of this model) to take", n_embd, n_vocab));
        }
        // cparams.ctx_other stays unset: the MTP drafter reads a set ctx_other as memory shared with the target
        cparams.model_io = &io;
    }

    if (cparams.rope_scaling_type == LLAMA_ROPE_SCALING_TYPE_UNSPECIFIED) {
        cparams.rope_scaling_type = hparams.rope_scaling_type_train;
    }

    if (cparams.rope_scaling_type == LLAMA_ROPE_SCALING_TYPE_NONE) {
        cparams.rope_freq_scale = 1.0f; // never scale if scaling type is none
    }

    if (cparams.yarn_ext_factor < 0.0f) { // negative indicates 'not set'
        cparams.yarn_ext_factor = cparams.rope_scaling_type == LLAMA_ROPE_SCALING_TYPE_YARN ? 1.0f : 0.0f;
    }

    if (cparams.yarn_ext_factor != 0) {
        static auto get_mscale = [](float scale, float mscale) {
            return scale <= 1.0f ? 1.0f : (0.1f * mscale * logf(scale) + 1.0f);
        };

        const float factor = 1.0f / cparams.rope_freq_scale;

        // ref: https://github.com/huggingface/transformers/blob/6d00f6b0a5679c36510f203e4226e36f517c3032/src/transformers/modeling_rope_utils.py#L336-L348
        if (hparams.rope_yarn_log_mul != 0.0f) {
            // note: here we assume `mscale == 1.0f`
            // TODO: start reading the actual value of mscale and handle the case where it is not 1.0f
                  float mscale          = 1.0f;
            const float mscale_all_dims = hparams.rope_yarn_log_mul;

            // [TAG_DEEPSEEK2_YARN_LOG_MUL_FIX]
            // special-case DEEPSEEK v2:
            // https://huggingface.co/deepseek-ai/DeepSeek-V2-Lite-Chat/blob/main/config.json#L42-L43
            if (model.arch == LLM_ARCH_DEEPSEEK2 && mscale_all_dims != 1.0f) {
                mscale = mscale_all_dims;
            }

            cparams.yarn_attn_factor = get_mscale(factor, mscale) / get_mscale(factor, mscale_all_dims);

            LLAMA_LOG_WARN("%s: setting new yarn_attn_factor = %.4f (mscale == %.1f, mscale_all_dim = %.1f)\n",
                    __func__, cparams.yarn_attn_factor, mscale, mscale_all_dims);
        } else {
            cparams.yarn_attn_factor = get_mscale(factor, 1.0f);
        }

        // when YARN is applied with yarn_ext_factor != 0.0f, we need to cancel this factor:
        // https://github.com/ggml-org/llama.cpp/blob/a81a569577cc38b32558958b048228150be63eae/ggml/src/ggml-cpu/ops.cpp#L5541-L5544
        //
        // ref: https://github.com/ggml-org/llama.cpp/discussions/7416
        //      https://github.com/ggml-org/llama.cpp/pull/17945
        cparams.yarn_attn_factor *= 1.0f / (1.0f + 0.1f * logf(factor));
    }

    cparams.yarn_attn_factor *= hparams.rope_attn_factor;

    if (cparams.pooling_type == LLAMA_POOLING_TYPE_UNSPECIFIED) {
        if (hparams.pooling_type == LLAMA_POOLING_TYPE_UNSPECIFIED) {
            cparams.pooling_type = LLAMA_POOLING_TYPE_NONE;
        } else {
            cparams.pooling_type = hparams.pooling_type;
        }
    }

    if (params.attention_type == LLAMA_ATTENTION_TYPE_UNSPECIFIED) {
        cparams.causal_attn = hparams.causal_attn;
    } else {
        cparams.causal_attn = params.attention_type == LLAMA_ATTENTION_TYPE_CAUSAL;
    }

    cparams.flash_attn = params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_DISABLED;
    cparams.auto_fa    = params.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_AUTO;

    // the KV cache is shared with ctx_other, so follow its flash attention setting instead of resolving it here:
    // the probe disables it when the layers and the shared KV are on different devices, which breaks a quantized V cache
    if (model.arch == LLM_ARCH_GEMMA4_ASSISTANT) {
        const bool flash_attn_other = cparams.ctx_other->get_cparams().flash_attn;
        if (!cparams.auto_fa && cparams.flash_attn != flash_attn_other) {
            LLAMA_LOG_WARN("%s: flash_attn = %d does not match the context the KV cache is shared with, using %d\n",
                    __func__, cparams.flash_attn, flash_attn_other);
        }
        cparams.flash_attn = flash_attn_other;
        cparams.auto_fa    = false;
    }

    cparams.fused_dsv4_hc_pre  = true;
    cparams.fused_dsv4_hc_comb = true;
    cparams.fused_dsv4_hc_post = true;
    cparams.auto_fhc           = true;

    // only the indexer models build this mask, skip the probe for the others
    cparams.fused_top_k_mask = true;
    cparams.auto_ftkm        = hparams.indexer_top_k > 0;

    // with causal attention, the batch size is limited by the context size
    cparams.n_batch = cparams.causal_attn ? std::min(cparams.n_ctx, params.n_batch) : params.n_batch;

    cparams.n_ubatch = std::min(cparams.n_batch, params.n_ubatch == 0 ? params.n_batch : params.n_ubatch);

    cparams.n_outputs_max = params.n_outputs_max == 0 || llama_model_has_encoder(&model) ? cparams.n_batch : params.n_outputs_max;
    cparams.n_outputs_max_per_seq = params.n_outputs_max_per_seq == 0 ?
            cparams.n_outputs_max : std::min(params.n_outputs_max_per_seq, cparams.n_outputs_max);

    // Initialize backend samplers here so they are part of the sampling graph
    // before the reserve passes run later in this function. This avoids a later
    // re-reserve when graph nodes change.
    if (params.samplers != nullptr && params.n_samplers > 0) {
        for (size_t i = 0; i < params.n_samplers; ++i) {
            const auto & config = params.samplers[i];

            if (llama_sampler_chain_get(config.sampler, -1) == nullptr) {
                throw std::runtime_error("the backend samplers must be of type llama_sampler_chain");
            }

            if (set_sampler(config.seq_id, config.sampler)) {
                const int n_samplers = llama_sampler_chain_n(config.sampler);

                LLAMA_LOG_INFO("%s: setting backend sampler for seq_id %d (n = %d)\n", __func__, config.seq_id, n_samplers);
            }
        }
    }

    cparams.op_offload      = params.op_offload;
    cparams.kv_unified      = params.kv_unified;
    cparams.sched_invariant = params.sched_invariant;
    cparams.ubatch_one_seq  = params.ubatch_one_seq || params.sched_invariant;
    cparams.ubatch_one_seq_why = params.sched_invariant ? "sched_invariant" : params.ubatch_one_seq ? "requested" : "not requested";

    // the Hy4 flash pools gather their members from a single KV stream
    if (model.arch == LLM_ARCH_HY_V4_FLASH && !cparams.kv_unified && cparams.n_seq_max > 1) {
        LLAMA_LOG_WARN("%s: %s needs a unified KV cache, the sequences share n_ctx\n", __func__, llm_arch_name(model.arch));
        cparams.kv_unified = true;
    }

    cparams.moe_cache_size      = params.moe_cache_size;
    cparams.moe_cache_cpu_share = params.moe_cache_cpu_share;

    // resolved after flash attention, see resolve_fused_ops()
    {
        cparams.fused_kv_rows = false;

        const char * LLAMA_KV_ROWS_DISABLE = getenv("LLAMA_KV_ROWS_DISABLE");
        if (!LLAMA_KV_ROWS_DISABLE) {
            cparams.auto_fkvr = cparams.kv_unified;
        } else {
            LLAMA_LOG_INFO("%s: LLAMA_KV_ROWS_DISABLE set, disabling kv_rows\n", __func__);
            cparams.auto_fkvr = false;
        }
    }

    // initialized later
    cparams.pipeline_parallel = false;
    cparams.training = false;

    {
        const char * LLAMA_GRAPH_REUSE_DISABLE = getenv("LLAMA_GRAPH_REUSE_DISABLE");
        graph_reuse_disable = LLAMA_GRAPH_REUSE_DISABLE ? (atoi(LLAMA_GRAPH_REUSE_DISABLE) != 0) : graph_reuse_disable;

        if (graph_reuse_disable) {
            LLAMA_LOG_WARN("%s: graph reuse disabled\n", __func__);
        }

        // host.graph_cache: speculative decoding verifies (and catches up) batches of 1 to n_rs_seq + 1 tokens per sequence,
        // n_rs_seq of this context or of the target it drafts for, between the draft steps and the prompt ubatches; keep that
        // many more graphs built, plus 4 for the prompt shapes. LLAMA_GRAPH_CACHE=<n> (diagnostics) sets the number while the
        // entry is on (0: off). The graphs past the first two are made when first needed.
        uint32_t n_rs = cparams.n_rs_seq;
        if (params.ctx_other != nullptr) {
            n_rs = std::max(n_rs, params.ctx_other->get_cparams().n_rs_seq);
        }
        n_gf_cache = ggml_kperf_on(GGML_KPERF_HOST_GRAPH_CACHE) && n_rs > 0 ? n_rs + 1 + 4 : 0;
        const char * LLAMA_GRAPH_CACHE = getenv("LLAMA_GRAPH_CACHE");
        if (n_gf_cache > 0 && LLAMA_GRAPH_CACHE) {
            n_gf_cache = (uint32_t) std::max(0, atoi(LLAMA_GRAPH_CACHE));
        }
        if (n_gf_cache > 0) {
            LLAMA_LOG_INFO("%s: host.graph_cache: up to %u more graphs (n_rs_seq %u)\n", __func__, n_gf_cache, n_rs);
        }
        const char * LLAMA_GRAPH_CACHE_PERMUTE = getenv("LLAMA_GRAPH_CACHE_PERMUTE");
        const char * LLAMA_GRAPH_CACHE_FAIL    = getenv("LLAMA_GRAPH_CACHE_FAIL");
        const bool test_cache = n_gf_cache > 0 && llama_test_flag();
        if (n_gf_cache > 0 && !test_cache && (LLAMA_GRAPH_CACHE_PERMUTE || LLAMA_GRAPH_CACHE_FAIL)) {
            LLAMA_LOG_WARN("%s: LLAMA_GRAPH_CACHE_PERMUTE and LLAMA_GRAPH_CACHE_FAIL are ignored without LLAMA_TEST_FLAG=1\n", __func__);
        }
        // Reorder nodes as a backend graph_optimize may, or fail allocations in gf_cache_test_fail().
        gf_cache_permute = test_cache && LLAMA_GRAPH_CACHE_PERMUTE && atoi(LLAMA_GRAPH_CACHE_PERMUTE) != 0;
        if (test_cache && LLAMA_GRAPH_CACHE_FAIL) {
            char * end = nullptr;
            gf_cache_fail.on = true;
            gf_cache_fail.n  = (uint32_t) strtoul(LLAMA_GRAPH_CACHE_FAIL, &end, 10);
            gf_cache_fail.m  = *end == ',' ? (uint32_t) strtoul(end + 1, nullptr, 10) : 0;
            LLAMA_LOG_WARN("%s: LLAMA_GRAPH_CACHE_FAIL=%s (tests only): allocations of graphs fail on purpose (cached graphs: every %u-th, new graphs: the %u-th; 0: none)\n",
                    __func__, LLAMA_GRAPH_CACHE_FAIL, gf_cache_fail.n, gf_cache_fail.m);
        }
    }

    {
        const char * LLAMA_MOE_RANDOM_ROUTING = getenv("LLAMA_MOE_RANDOM_ROUTING");
        cparams.moe_random_routing = LLAMA_MOE_RANDOM_ROUTING ? (atoi(LLAMA_MOE_RANDOM_ROUTING) != 0) : false;

        if (cparams.moe_random_routing && hparams.n_expert > 0) {
            LLAMA_LOG_WARN("%s: MoE random routing enabled - the output is not valid, use for benchmarks only\n", __func__);
        }
    }

    // ref: https://github.com/ggml-org/llama.cpp/pull/17046#discussion_r2503085732
    cparams.n_ctx = GGML_PAD(cparams.n_ctx, 256);

    if (cparams.kv_unified) {
        cparams.n_ctx_seq = cparams.n_ctx;
    } else {
        cparams.n_ctx_seq = cparams.n_ctx / cparams.n_seq_max;
        cparams.n_ctx_seq = GGML_PAD(cparams.n_ctx_seq, 256);

        if (cparams.n_ctx_seq == 0) {
            throw std::runtime_error("n_ctx_seq == 0");
        }

        if (cparams.n_ctx != cparams.n_ctx_seq * cparams.n_seq_max) {
            cparams.n_ctx =  cparams.n_ctx_seq * cparams.n_seq_max;
            LLAMA_LOG_WARN("%s: n_ctx is not divisible by n_seq_max - rounding down to %u\n", __func__, cparams.n_ctx);
        }
    }

    LLAMA_LOG_INFO("%s: n_seq_max             = %u\n",   __func__, cparams.n_seq_max);
    LLAMA_LOG_INFO("%s: n_ctx                 = %u\n",   __func__, cparams.n_ctx);
    LLAMA_LOG_INFO("%s: n_ctx_seq             = %u\n",   __func__, cparams.n_ctx_seq);
    LLAMA_LOG_INFO("%s: n_batch               = %u\n",   __func__, cparams.n_batch);
    LLAMA_LOG_INFO("%s: n_ubatch              = %u\n",   __func__, cparams.n_ubatch);
    LLAMA_LOG_INFO("%s: causal_attn           = %d\n",   __func__, cparams.causal_attn);
    LLAMA_LOG_INFO("%s: flash_attn            = %s\n",   __func__, llama_flash_attn_type_name(params.flash_attn_type));
    LLAMA_LOG_INFO("%s: kv_unified            = %s\n",   __func__, cparams.kv_unified ? "true" : "false");
    LLAMA_LOG_INFO("%s: sched_invariant       = %s\n",   __func__, cparams.sched_invariant ? "true" : "false");
    LLAMA_LOG_INFO("%s: freq_base             = %.1f\n", __func__, cparams.rope_freq_base);
    LLAMA_LOG_INFO("%s: freq_scale            = %g\n",   __func__, cparams.rope_freq_scale);
    LLAMA_LOG_INFO("%s: n_rs_seq              = %u\n",   __func__, cparams.n_rs_seq);
    LLAMA_LOG_INFO("%s: rs_replay             = %s\n",   __func__, cparams.rs_replay ? "true" : "false");
    LLAMA_LOG_INFO("%s: n_outputs_max         = %u\n",   __func__, cparams.n_outputs_max);
    LLAMA_LOG_INFO("%s: n_outputs_max_per_seq = %u\n",   __func__, cparams.n_outputs_max_per_seq);
    if (cparams.ctx_type == LLAMA_CONTEXT_TYPE_MTP) {
        LLAMA_LOG_INFO("%s: mtp_hnorm             = %s (%s)\n", __func__, cparams.mtp_hnorm_type == LLAMA_MTP_HNORM_TYPE_STREAM ? "stream" : "global",
                params.mtp_hnorm_type != LLAMA_MTP_HNORM_TYPE_AUTO ? "context params" : hparams.nextn_hnorm_per_stream ? "model file" : "default");
    }

    if (cparams.n_ctx_seq < hparams.n_ctx_train) {
        LLAMA_LOG_INFO("%s: n_ctx_seq (%u) < n_ctx_train (%u) -- the full capacity of the model will not be utilized\n",
                __func__, cparams.n_ctx_seq, hparams.n_ctx_train);
    }

    if (cparams.n_ctx_seq > hparams.n_ctx_train) {
        LLAMA_LOG_WARN("%s: n_ctx_seq (%u) > n_ctx_train (%u) -- possible training context overflow\n",
                __func__, cparams.n_ctx_seq, hparams.n_ctx_train);
    }

    {
        const int64_t max_nodes = graph_max_nodes();

        gf_res_reserve = std::make_unique<llm_graph_result>(max_nodes);
        gf_res_prev.resize(2 + n_gf_cache);
        for (size_t i = 0; i < 2; ++i) {
            gf_res_prev[i] = std::make_unique<llm_graph_result>(max_nodes);
        }
        gf_cache.assign(gf_res_prev.size(), {});
    }

    if (!hparams.vocab_only) {
        // GPU backends
        for (const auto & dev : model.devices) {
            ggml_backend_t backend = ggml_backend_dev_init(dev.dev, nullptr);
            if (backend == nullptr) {
                throw std::runtime_error(format("failed to initialize %s backend", ggml_backend_dev_name(dev.dev)));
            }
            backends.emplace_back(backend);
        }

        // tensors of ctx_other (e.g. a shared KV cache) or of model_io (the output head of the target) can be on devices that this model does not use
        const llama_model * other_model = cparams.ctx_other ? &cparams.ctx_other->get_model() : cparams.model_io;
        if (other_model) {
            for (const auto & dev_other : other_model->devices) {
                const bool found = std::any_of(model.devices.begin(), model.devices.end(),
                        [&](const llama_device & dev) { return dev.dev == dev_other.dev; });
                if (found) {
                    continue;
                }
                ggml_backend_t backend = ggml_backend_dev_init(dev_other.dev, nullptr);
                if (backend == nullptr) {
                    throw std::runtime_error(format("failed to initialize %s backend", ggml_backend_dev_name(dev_other.dev)));
                }
                backends.emplace_back(backend);
            }
        }

        // add ACCEL backends (such as BLAS)
        for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
            ggml_backend_dev_t dev = ggml_backend_dev_get(i);
            if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_ACCEL) {
                ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
                if (backend == nullptr) {
                    throw std::runtime_error(format("failed to initialize %s backend", ggml_backend_dev_name(dev)));
                }
                backends.emplace_back(backend);
            }
        }

        // add CPU backend
        backend_cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
        if (backend_cpu == nullptr) {
            throw std::runtime_error("failed to initialize CPU backend");
        }
        backends.emplace_back(backend_cpu);

        // create a list of the set_n_threads functions in the backends
        for (auto & backend : backends) {
            ggml_backend_dev_t dev = ggml_backend_get_device(backend.get());
            ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
            if (reg) {
                auto ggml_backend_set_n_threads_fn = (ggml_backend_set_n_threads_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_n_threads");
                if (ggml_backend_set_n_threads_fn) {
                    set_n_threads_fns.emplace_back(backend.get(), ggml_backend_set_n_threads_fn);
                }
            }
        }

        // qwen4exp: the backends that check the scores of the indexer, and their kinds; a backend whose kinds a read cannot hold is
        // refused here, not at a decode call; a backend with the proc and no kind stays a source (its kinds are checked at every read)
        score_check_on = model.arch == LLM_ARCH_QWEN4EXP;
        static std::atomic<uint64_t> score_check_n_ctx { 0 };
        score_check_ctx = ++score_check_n_ctx;
        std::vector<llama_fault_source> score_sources;
        for (auto & backend : backends) {
            ggml_backend_dev_t dev = score_check_on ? ggml_backend_get_device(backend.get()) : nullptr;
            ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
            auto * fn = reg ? (ggml_backend_get_score_checks_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_get_score_checks") : nullptr;
            if (fn) {
                ggml_backend_t be = backend.get();
                score_sources.push_back({ ggml_backend_name(be), [be, fn](const char ** names, int64_t * n_vis, int64_t * n_bad, int cap) {
                    ggml_backend_synchronize(be);
                    return fn(be, names, n_vis, n_bad, cap);
                } });
            } else if (score_check_on) {
                score_check_none.push_back(backend.get());
            }
            // the information counters of the qwen4.qsa_tok lists (never a fault), for the lines at the end of the context
            auto * fn_info = reg ? (ggml_backend_get_qsa_tok_info_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_get_qsa_tok_info") : nullptr;
            if (fn_info) {
                qsa_tok_info_fns.emplace_back(backend.get(), fn_info);
            }
        }
        std::string score_why;
        if (!score_checks.init(std::move(score_sources), score_why)) {
            throw std::runtime_error("the indexer score checks: " + score_why);
        }

        llama_set_abort_callback(this, params.abort_callback, params.abort_callback_data);

        // graph outputs buffer
        {
            if (output_reserve(params.n_seq_max) < params.n_seq_max) {
                throw std::runtime_error("failed to reserve initial output buffer");
            }

            LLAMA_LOG_INFO("%s: %10s  output buffer size = %8.2f MiB\n", __func__,
                    ggml_backend_buffer_name    (buf_output.get()),
                    ggml_backend_buffer_get_size(buf_output.get()) / 1024.0 / 1024.0);
        }
    }

    // init the memory module
    if (!hparams.vocab_only) {
        llama_memory_params params_mem = {
            /*.type_k    =*/ params.type_k,
            /*.type_v    =*/ params.type_v,
            /*.swa_full  =*/ params.swa_full,
            /*.ctx_type  =*/ cparams.ctx_type,
            /*.mem_other =*/ llama_get_memory(cparams.ctx_other),
            /*.no_alloc  =*/ model.no_alloc(),
        };

        memory.reset(model.create_memory(params_mem, cparams));

        rs_replay_init();
    }

    // init backends
    if (!hparams.vocab_only) {
        LLAMA_LOG_DEBUG("%s: enumerating backends\n", __func__);

        backend_buft.clear();
        backend_ptrs.clear();
        backend_buf_exp_size.clear();

        for (auto & backend : backends) {
            auto * buft = ggml_backend_get_default_buffer_type(backend.get());
            auto backend_type = ggml_backend_dev_type(ggml_backend_get_device(backend.get()));

            if (backend_type == GGML_BACKEND_DEVICE_TYPE_CPU && !model.devices.empty()) {
                // use the host buffer of the first device CPU for faster transfer of the intermediate state
                const auto & dev = model.devices[0];
                auto * host_buft = ggml_backend_dev_host_buffer_type(dev.dev);
                if (host_buft) {
                    buft = host_buft;
                }
            }

            backend_buft.push_back(buft);
            backend_ptrs.push_back(backend.get());
            backend_buf_exp_size.push_back(0);
        }

        LLAMA_LOG_DEBUG("%s: backend_ptrs.size() = %zu\n", __func__, backend_ptrs.size());

        // TODO: move these checks to ggml_backend_sched
        // enabling pipeline parallelism in the scheduler increases memory usage, so it is only done when necessary
        bool pipeline_parallel =
            model.n_devices() > 1 &&
            model.n_gpu_layers() > model.hparams.n_layer_all &&
            model.split_mode() == LLAMA_SPLIT_MODE_LAYER &&
            cparams.offload_kqv &&
            !model.has_tensor_overrides() &&
            cparams.moe_cache_size == 0; // not supported by the MoE cache

        // pipeline parallelism requires support for async compute and events in all devices
        if (pipeline_parallel) {
            for (auto & backend : backends) {
                auto dev_type = ggml_backend_dev_type(ggml_backend_get_device(backend.get()));
                if (dev_type == GGML_BACKEND_DEVICE_TYPE_CPU) {
                    // ignore CPU backend
                    // TODO: should we ignore ACCEL types too?
                    continue;
                }
                auto * dev = ggml_backend_get_device(backend.get());
                ggml_backend_dev_props props;
                ggml_backend_dev_get_props(dev, &props);
                if (!props.caps.async || !props.caps.events) {
                    // device does not support async compute or events
                    pipeline_parallel = false;
                    break;
                }
            }
        }

        cparams.pipeline_parallel = pipeline_parallel;

        if (cparams.pipeline_parallel) {
            LLAMA_LOG_INFO("%s: pipeline parallelism enabled\n", __func__);
        }

        if (cparams.moe_cache_size > 0) {
            moe_cache = std::make_unique<llama_moe_cache>(model, model.no_alloc(), backend_ptrs, backend_buft, cparams.moe_cache_size, cparams.moe_cache_cpu_share);
        }

        // the split of the ubatches (cparams.ubatch_one_seq), decided once flash attention is resolved: the first sched_reserve runs
        // split_decide after it resolves flash attention and before it reserves any graph, which gives every reserve of this context
        // the final split (reserve_one_seq: a context whose every ubatch is one sequence reserves no graph of 2 .. n_seq_max - 1
        // sequences, see sched_reserve; ggml-alloc keeps the high-water of every reserve). The constructor applies that decision after
        // the first reserve in the order of before (the forced split, the sched_invariant check - a refusal comes before the test
        // override -, the override); nothing changes the split later.
        // qwen4exp on gfx1103 with flash attention, one KV stream, Q8_0 or F16 K and V and a k-pool of at most 4 cells:
        // the target and the MTP draft context split every call per sequence by default; other contexts only on request
        // the attention layers this context runs (the MTP draft its nextn block, the target the attention layers before it) must all
        // be on a device that the device's own backend reports as gfx1103 wave32 (answer 1); a device whose backend answers -1 runs a
        // build without the gfx1103 specialization (its own reason); attn_devs names them for the witness line
        const uint32_t n_stream = cparams.kv_unified ? 1 : cparams.n_seq_max;
        uint32_t cfg_u = 0;
        bool     one_seq_off        = false; // the test override applies
        bool     one_seq_off_ignored = false;
        split_decide = [&]() {
            bool attn_gfx1103 = memory && cparams.offload_kqv;
            bool attn_no_spec = false; // a device of the role answered -1
            attn_devs.clear();
            std::vector<ggml_backend_dev_t> attn_dev_seen; // attn_devs names each device once (by handle)
            {
                const bool is_mtp = cparams.ctx_type == LLAMA_CONTEXT_TYPE_MTP;
                const uint32_t il0 = is_mtp ? hparams.n_layer() : 0;
                const uint32_t il1 = is_mtp ? hparams.n_layer_all : hparams.n_layer();
                uint32_t n_attn = 0;
                for (uint32_t il = il0; il < il1; ++il) {
                    if (!is_mtp && hparams.is_recr(il)) {
                        continue;
                    }
                    n_attn++;
                    ggml_backend_dev_t dev = model.dev_layer(il);
                    ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
                    auto * is_gfx1103 = reg ? (int (*)(ggml_backend_dev_t)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_dev_gfx1103") : nullptr;
                    const int answer = is_gfx1103 ? is_gfx1103(dev) : 0;
                    const bool ok = answer == 1;
                    attn_no_spec = attn_no_spec || answer == -1;
                    attn_gfx1103 = attn_gfx1103 && (ok || answer == -1);
                    if (std::find(attn_dev_seen.begin(), attn_dev_seen.end(), dev) == attn_dev_seen.end()) {
                        attn_dev_seen.push_back(dev);
                        attn_devs += (attn_devs.empty() ? "" : ",") + std::string(dev ? ggml_backend_dev_name(dev) : "none") +
                            (ok ? "(gfx1103)" : answer == -1 ? "(no gfx1103 build)" : "");
                    }
                }
                attn_gfx1103 = attn_gfx1103 && n_attn > 0;
                if (!cparams.offload_kqv) {
                    attn_devs += attn_devs.empty() ? "CPU (no offload_kqv)" : " (no offload_kqv: CPU)";
                }
            }
            // the device reason only for a device that is not gfx1103 (or none); a build without the specialization has its own reason
            cfg_u = llama_qwen4_cfg_u(attn_gfx1103, cparams.flash_attn, cparams.cb_eval != nullptr, n_stream,
                    params.type_k, params.type_v, hparams.indexer_kpool) | (attn_no_spec ? LLAMA_QWEN4_CFG_U_BUILD : 0u);
            // tests only: the fail-before arms of the tests turn the split off, also under sched_invariant
            const char * LLAMA_TEST_ONE_SEQ_OFF = getenv("LLAMA_TEST_ONE_SEQ_OFF");
            if (LLAMA_TEST_ONE_SEQ_OFF && std::strcmp(LLAMA_TEST_ONE_SEQ_OFF, "1") == 0) {
                one_seq_off         = llama_test_flag();
                one_seq_off_ignored = !one_seq_off;
            }
            reserve_one_seq = (cparams.ubatch_one_seq || (model.arch == LLM_ARCH_QWEN4EXP && cfg_u == 0)) && !one_seq_off;
        };

        sched_reserve();

        // a first reserve that did not run it (it always runs at construction; kept so that the split is never left undecided)
        if (split_decide) {
            std::exchange(split_decide, nullptr)();
        }

        // the configuration part of the class of every qwen4exp graph of this context (0: class F unless a reason of the ubatch holds);
        // the graphs reserved above saw "not computed" (class U)
        if (model.arch == LLM_ARCH_QWEN4EXP) {
            cparams.qwen4_cfg_u = cfg_u;
            if (cparams.ctx_type == LLAMA_CONTEXT_TYPE_MTP && cfg_u == 0 && !cparams.pipeline_parallel &&
                    model.devices.size() == 1 && !model.devices.front().is_meta && !model.has_tensor_overrides() &&
                    n_gf_cache && !graph_reuse_disable && !gf_cache_permute && !gf_cache_fail.on && !score_checks.empty()) {
                const char * opt = getenv("GGML_CUDA_GRAPH_OPT");
                // The concurrent-stream optimizer retains only the last graph's event table. The first private graph needs a replan.
                mtp_mirror.enabled = ggml_kperf_on_for(GGML_KPERF_QWEN4_MTP_MIRROR4, llm_arch_name(model.arch)) &&
                        (!opt || atoi(opt) != 1) && !model.no_alloc() && !getenv("GGML_SCHED_DEBUG_REALLOC");
            }
            if (cparams.ctx_type == LLAMA_CONTEXT_TYPE_MTP) {
                LLAMA_LOG_INFO("%s: qwen4.mtp_mirror4     = %s\n", __func__, mtp_mirror.enabled ? "private on demand" : "shared");
            }
        }
        if (model.arch == LLM_ARCH_QWEN4EXP && !cparams.ubatch_one_seq) {
            cparams.ubatch_one_seq     = cfg_u == 0;
            cparams.ubatch_one_seq_why = cfg_u == 0 ? "forced: qwen4exp on gfx1103" : "not forced: qwen4exp with " + llama_qwen4_cfg_u_str(cfg_u);
        }

        // qwen4exp under sched_invariant: the context is made only in the configuration the switch is for; every reason is printed
        if (model.arch == LLM_ARCH_QWEN4EXP && cparams.sched_invariant) {
            check_sched_invariant(params, cfg_u, n_stream);
        }

        // tests only: the fail-before arms of the tests turn the split off, also under sched_invariant
        if (one_seq_off) {
            cparams.ubatch_one_seq     = false;
            cparams.ubatch_one_seq_why = "off: test override LLAMA_TEST_ONE_SEQ_OFF";
            split_override             = true;
        } else if (one_seq_off_ignored) {
            LLAMA_LOG_WARN("%s: LLAMA_TEST_ONE_SEQ_OFF is ignored without LLAMA_TEST_FLAG=1\n", __func__);
        }
        // the reserves took this split
        GGML_ASSERT(cparams.ubatch_one_seq == reserve_one_seq);
        LLAMA_LOG_INFO("%s: ubatch_one_seq        = %s (%s)\n", __func__, cparams.ubatch_one_seq ? "true" : "false", cparams.ubatch_one_seq_why.c_str());
        log_witness(cfg_u);

        // qwen4.qsa_tok: with no configuration reason a qwen4exp graph can be class F. The reserve above ran before the
        // configuration was known (it resolves flash attention, which the configuration reads) and so reserved class U only: reserve
        // again, now with every class-F topology too (llama_qsa_tok_reserve_list; each reserve state pins its class, never through the
        // dummy ubatch). The second reserve also takes every graph of the first one.
        if (model.arch == LLM_ARCH_QWEN4EXP && cfg_u == 0 && !cparams.training) {
            if (auto * mem_hyb_idx = dynamic_cast<llama_memory_hybrid_idx *>(memory.get())) {
                // the largest graph that can be class F: the ubatch of the reserve (no ubatch is larger), for an MTP draft context too -
                // its draft graphs with outputs have at most n_outputs_max outputs, but their tokens are limited by the ubatch only (the
                // reserve's n_tokens_tg is the size of its tg graph, not a limit), see llama_qsa_tok_reserve_list
                const uint32_t n_tokens = std::min(cparams.n_ctx, cparams.n_ubatch);
                mem_hyb_idx->set_qsa_tok_reserve(cparams.ctx_type == LLAMA_CONTEXT_TYPE_MTP, n_tokens, cparams.n_outputs_max);
                sched_need_reserve = true;
                sched_reserve();
            }
        }

        if (!cparams.flash_attn) {
            if (ggml_is_quantized(params.type_v)) {
                throw std::runtime_error("quantized V cache was requested, but this requires Flash Attention");
            }

            // the attention of a layer runs on the device of the layer, also when it reads the KV cache of another layer (no cache: F32 K/V, no WMMA);
            // of the AMD WMMA devices only gfx1103 is known here (ggml_kperf_device_ok)
            bool layer_on_rocm = false;
            if (memory) {
                for (uint32_t il = 0; il < hparams.n_layer_all && !layer_on_rocm; ++il) {
                    ggml_backend_dev_t dev = model.dev_layer(il);
                    layer_on_rocm = dev && std::strcmp(ggml_backend_reg_name(ggml_backend_dev_backend_reg(dev)), "ROCm") == 0;
                }
            }

            if (llama_kqv_wmma_risk(cparams.flash_attn, params.type_v, cparams.offload_kqv, layer_on_rocm, ggml_kperf_device_ok())) {
                // a Gemma4Assistant context takes the setting of ctx_other, whatever flash_attn_type is
                const char * fa_label = model.arch == LLM_ARCH_GEMMA4_ASSISTANT ? "off (as in the context the KV cache is shared with)" :
                                        params.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_AUTO ? "auto (resolved to off)" : "off";
                LLAMA_LOG_WARN("%s: flash_attn = %s with a %s V cache on an AMD WMMA device: the KQV product multiplies the +0 weights of masked cells with V on WMMA, "
                        "so results can depend on masked cells and on the cells of other sequences; use flash attention (-fa on) to avoid this\n",
                        __func__, fa_label, ggml_type_name(params.type_v));
            }
        }
    }

    // Initialize the full vocabulary token ids for backend samplers.
    {
        const int n_vocab = model.vocab.n_tokens();

        sampling.token_ids_full_vocab.resize(n_vocab);
        for (int i = 0; i < n_vocab; ++i) {
            sampling.token_ids_full_vocab[i] = i;
        }
    }
}

llama_context::~llama_context() {
    // qwen4exp: the route lines of qwen4.qsa_tok, unless a caller printed them already (host counters, no device work to wait for)
    print_qsa_tok_routes();

    // wait for any pending asynchronous copies into the output buffers before they are freed
    synchronize();

    // best effort: a getter, an allocation or a log callback that throws ends the report with one "incomplete" line instead of std::terminate
    if (score_check_on) {
        auto incomplete = [this](const char * what) noexcept {
            try {
                LLAMA_LOG_ERROR("QWEN4_QSA_SCORE_CHECKS incomplete (the final report threw: %s): the counter lines of this context are not complete ctx=%" PRIu64 "\n",
                        what, score_check_ctx);
            } catch (...) {
            }
        };
        // the counts of the final read, also for the list lines below: only a read (or its fallback) that returned gives them
        llama_fault_counts c;
        bool c_read = false;
        try {
            std::string why;
            if (!score_checks.read_all(c, why) || score_checks.new_faults(c, why) < 0) {
                LLAMA_LOG_ERROR("QWEN4_QSA_SCORE_CHECKS incomplete (%s): the counts of the last valid read follow ctx=%" PRIu64 "\n", why.c_str(), score_check_ctx);
                c = score_checks.get_base();
            }
            c_read = true;
            const auto & srcs = score_checks.get_sources();
            for (size_t i = 0; i < srcs.size(); ++i) {
                for (const auto & k : c[i]) {
                    LLAMA_LOG_INFO("QWEN4_QSA_SCORE_CHECKS %s/%s visible=%" PRId64 " nonfinite=%" PRId64 " ctx=%" PRIu64 "\n", srcs[i].label.c_str(),
                            k.name.c_str(), k.n_seen, k.n_fault, score_check_ctx);
                }
                if (c[i].empty()) {
                    LLAMA_LOG_INFO("QWEN4_QSA_SCORE_CHECKS %s/none: this backend gives no scorer kind ctx=%" PRIu64 "\n", srcs[i].label.c_str(), score_check_ctx);
                }
            }
            for (ggml_backend_t backend : score_check_none) {
                LLAMA_LOG_INFO("QWEN4_QSA_SCORE_CHECKS %s/none: this backend does not check indexer scores ctx=%" PRIu64 "\n", ggml_backend_name(backend),
                        score_check_ctx);
            }
        } catch (const std::exception & e) {
            incomplete(e.what());
        } catch (...) {
            incomplete("an exception that is not a std::exception");
        }

        // the own lists of qwen4.qsa_tok: the kind qsa_tok_list of the read above, then the information counters of the backends; best
        // effort in the destructor: a getter, an allocation or the log that throws drops the rest of these lines (named when it can be)
        try {
            if (!c_read) {
                throw std::runtime_error("the final read of the score checks did not return");
            }
            llama_qsa_tok_info info;
            for (const auto & [be, fn] : qsa_tok_info_fns) {
                const char * names[8] = {};
                int64_t      values[8] = {};
                ggml_backend_synchronize(be);
                info.add(ggml_backend_name(be), names, values, fn(be, names, values, 8));
            }
            if (!info.valid && info.n_src == 0) {
                // no backend has the getter (f.ex. a CPU context): the counters are not known, named instead of 0 / 0
                LLAMA_LOG_INFO("QWEN4_QSA_TOK_LIST incomplete (%s): no information lines ctx=%" PRIu64 "\n", info.why.c_str(), score_check_ctx);
            } else if (!info.valid) {
                LLAMA_LOG_ERROR("QWEN4_QSA_TOK_LIST incomplete (%s): no information lines ctx=%" PRIu64 "\n", info.why.c_str(), score_check_ctx);
            }
            for (const auto & line : llama_qsa_tok_list_lines(cparams.ctx_type == LLAMA_CONTEXT_TYPE_MTP, c, info, score_check_ctx)) {
                LLAMA_LOG_INFO("%s\n", line.c_str());
            }
        } catch (...) {
            try {
                LLAMA_LOG_ERROR("QWEN4_QSA_TOK_LIST incomplete (an exception at the end of the context): lines dropped ctx=%" PRIu64 "\n",
                        score_check_ctx);
            } catch (...) {
            }
        }
    }

    // when training, ggml_opt allocates extra buffers through the scheduler, so the sizes no longer match the expectation
    if (!model.no_alloc() && !opt_ctx) {
        for (size_t i = 0; i < backend_ptrs.size(); ++i) {
            ggml_backend_t             backend = backend_ptrs[i];
            ggml_backend_buffer_type_t buft    = backend_buft[i];

            const size_t size_exp = backend_buf_exp_size[i];
            const size_t size_act = ggml_backend_sched_get_buffer_size(sched.get(), backend);
            if (size_exp == size_act) {
                LLAMA_LOG_DEBUG("%s: %10s compute buffer size is %8.4f MiB, matches expectation of %8.4f MiB\n",
                    __func__, ggml_backend_buft_name(buft), size_act / (1024.0*1024.0), size_exp / (1024.0*1024.0));
            } else {
                LLAMA_LOG_WARN("%s: %10s compute buffer size of %8.4f MiB, does not match expectation of %8.4f MiB\n",
                    __func__, ggml_backend_buft_name(buft), size_act / (1024.0*1024.0), size_exp / (1024.0*1024.0));
            }
        }
    }
    ggml_opt_free(opt_ctx);
}

// one line per context with the settings a gate reads from the process that gives the result; the Qwen4-only fields are n/a for other
// models. override= is the split override as applied to this context. test_flag is the flag of the process (every model); u25 the
// effective state of the U25 switch on this context (llama_qwen4_u25_state: acts / body / ignored / idle); class whether a graph of it
// can be class F (llama_qwen4_witness_class; the reasons of a ubatch - a prompt body with qwen4.qsa_tok_body off, F16 runs, several
// sequences, a shape refusal - are in the route lines); qsa_tok / qsa_tok_body the effective entries, mode_force the mode force
void llama_context::log_witness(uint32_t cfg_u) const {
    const bool q4 = model.arch == LLM_ARCH_QWEN4EXP;
    const auto & u25 = llama_qwen4_u25_get();
    const bool sched_only = cparams.sched_invariant && sched_arm == "sched-only";
    const char * trace = getenv("GGML_KPERF_TRACE");
    const std::string cfg = cfg_u == 0 ? "none" : llama_qwen4_cfg_u_str(cfg_u);
    LLAMA_LOG_INFO("LLAMA_CTX_WITNESS arch=%s ctx=%s attn_devs=%s sched_invariant=%d ubatch_one_seq=%d (%s) override=%s flash_attn=%d trace=%s "
            "test_flag=%d u25=%s class=%s cfg_u=%s qsa_tok=%s qsa_tok_body=%s mode_force=%s test_arm=%s check=%s\n",
            llm_arch_name(model.arch), cparams.ctx_type == LLAMA_CONTEXT_TYPE_MTP ? "mtp" : "target", attn_devs.empty() ? "none" : attn_devs.c_str(),
            (int) cparams.sched_invariant,
            (int) cparams.ubatch_one_seq, cparams.ubatch_one_seq_why.c_str(), q4 ? (split_override ? "on" : "off") : "n/a",
            (int) cparams.flash_attn, trace && *trace ? trace : "none", (int) llama_test_flag(), q4 ? llama_qwen4_u25_state(u25) : "n/a",
            q4 ? llama_qwen4_witness_class(cfg_u, u25, sched_only) : "n/a",
            q4 ? cfg.c_str() : "n/a", q4 ? (u25.qsa_tok_off ? "off" : "on") : "n/a", q4 ? (u25.qsa_tok_body_off ? "off" : "on") : "n/a",
            q4 ? (u25.force_scored ? "scored" : "off") : "n/a",
            q4 && cparams.sched_invariant ? sched_arm.c_str() : "n/a", q4 && cparams.sched_invariant ? sched_check.c_str() : "n/a");
}

void llama_context::check_sched_invariant(const llama_context_params & params, uint32_t cfg_u, uint32_t n_stream) {
    const bool is_mtp = cparams.ctx_type == LLAMA_CONTEXT_TYPE_MTP;
    const bool f16_kv = params.type_k == GGML_TYPE_F16 || params.type_v == GGML_TYPE_F16;

    // the MTP draft must store K / V without outputs (mtpstore); no_store_eval_only: an eval callback is the only reason it does not
    bool no_store = false, no_store_eval_only = false;
    if (is_mtp) {
        no_store = !model.graph_store_only(cparams);
        if (no_store && cparams.cb_eval != nullptr) {
            llama_cparams c = cparams;
            c.cb_eval = nullptr;
            no_store_eval_only = model.graph_store_only(c);
        }
    }

    enum { R_DEVICE, R_NO_FA, R_EVAL, R_N_STREAM, R_KV_TYPE, R_F16, R_STORE, R_KPOOL, R_BUILD, R_COUNT };
    static const char * names[R_COUNT] = {
        "not gfx1103 / wave32", "no flash attention", "an eval callback", "n_stream > 1",
        "K/V types outside the supported set (both Q8_0 or both F16)", "F16 target K/V", "a draft context without mtpstore", "kpool > 4",
        "this build does not include the gfx1103 specialization",
    };
    bool r[R_COUNT] = {};
    r[R_DEVICE]   = cfg_u & LLAMA_QWEN4_CFG_U_DEVICE;
    r[R_NO_FA]    = cfg_u & LLAMA_QWEN4_CFG_U_NO_FA;
    r[R_EVAL]     = cfg_u & LLAMA_QWEN4_CFG_U_EVAL_CB;
    r[R_N_STREAM] = cfg_u & LLAMA_QWEN4_CFG_U_N_STREAM;
    r[R_KV_TYPE]  = cfg_u & LLAMA_QWEN4_CFG_U_KV_TYPE;
    r[R_F16]      = !is_mtp && f16_kv;
    r[R_STORE]    = no_store;
    r[R_KPOOL]    = cfg_u & LLAMA_QWEN4_CFG_U_KPOOL;
    r[R_BUILD]    = cfg_u & LLAMA_QWEN4_CFG_U_BUILD;

    // tests only, with LLAMA_TEST_FLAG=1: LLAMA_TEST_SCHED_ARM=sched-only (the CPU scheduler fixtures: skips the device, flash
    // attention and F16 target K/V, and n_stream > 1 for the split layout of one stream per sequence of 2 sequences) or observe (an
    // eval callback, and a draft without mtpstore when the eval callback is its only reason); one arm per process, never a fallback
    std::string arm = "none";
    if (const char * LLAMA_TEST_SCHED_ARM = getenv("LLAMA_TEST_SCHED_ARM")) {
        const std::string a = LLAMA_TEST_SCHED_ARM;
        if (!llama_test_flag()) {
            LLAMA_LOG_WARN("%s: LLAMA_TEST_SCHED_ARM=%s is ignored without LLAMA_TEST_FLAG=1\n", __func__, a.c_str());
        } else if (a == "sched-only" || a == "observe") {
            arm = a;
        } else {
            LLAMA_LOG_WARN("%s: LLAMA_TEST_SCHED_ARM=%s is not an arm (sched-only, observe), ignored\n", __func__, a.c_str());
        }
    }
    bool skip[R_COUNT] = {};
    if (arm == "sched-only") {
        skip[R_DEVICE] = skip[R_BUILD] = skip[R_NO_FA] = skip[R_F16] = true;
        skip[R_N_STREAM] = n_stream == 2 && cparams.n_seq_max == 2 && !cparams.kv_unified;
    } else if (arm == "observe") {
        skip[R_EVAL]  = true;
        skip[R_STORE] = no_store_eval_only;
    }

    std::string refused, skipped;
    for (int i = 0; i < R_COUNT; ++i) {
        if (r[i]) {
            std::string & dst = skip[i] ? skipped : refused;
            dst += (dst.empty() ? "" : ", ") + std::string(names[i]);
        }
    }
    sched_arm   = arm;
    sched_check = refused.empty() ? "passed" : "refused: " + refused;
    // the scheduler-only fixture arm also decides the class of the graphs and the reason the route counters report (class U
    // with the one reason sched_only), not only the witness
    cparams.qwen4_sched_only = arm == "sched-only";
    qsa_tok_routes.sched_only = cparams.qwen4_sched_only;
    if (!refused.empty()) {
        LLAMA_LOG_ERROR("%s: sched_invariant check = refused (test arm %s): %s\n", __func__, arm.c_str(), refused.c_str());
        log_witness(cfg_u);
        throw std::runtime_error("sched_invariant: this qwen4exp context is refused: " + refused);
    }
    LLAMA_LOG_INFO("%s: sched_invariant check = passed (test arm %s%s%s)\n", __func__, arm.c_str(), skipped.empty() ? "" : ", skipped: ",
            skipped.c_str());
}

void llama_context::resolve_fused_ops(const llama_memory_context_i * mctx, uint32_t n_seqs) {
    const char * func = __func__;
    auto resolve = [&](const llm_fused_op_probe & probe, bool & enabled) {
        if (!enabled) {
            return;
        }

        const uint32_t n_tokens_probe = probe.n_tokens_per_seq*n_seqs;

        auto * gf = graph_reserve(n_tokens_probe, n_seqs, n_tokens_probe, mctx, true);
        if (!gf) {
            throw std::runtime_error(std::string("failed to reserve graph for ") + probe.name + " check");
        }

        bool device_mismatch = false;
        for (const auto & node : get_gf_res_reserve()->get_fused_nodes()) {
            if (node.op != probe.op) {
                continue;
            }

            GGML_ASSERT(node.il >= 0);

            ggml_backend_t backend_fused = ggml_backend_sched_get_tensor_backend(sched.get(), node.tensor);
            ggml_backend_dev_t device_fused = backend_fused ? ggml_backend_get_device(backend_fused) : nullptr;

            // TODO: make this descriptor-specific; model.dev_layer() preserves the current behavior,
            // but is still wrong for cases like --no-kv-offload.
            ggml_backend_dev_t device_layer = model.dev_layer(node.il);

            if (device_fused != device_layer) {
                LLAMA_LOG_WARN("%s: layer %d is assigned to device %s but %s "
                        "is assigned to device %s (usually due to missing support)\n",
                        func, node.il,
                        device_layer ? ggml_backend_dev_name(device_layer) : "none",
                        probe.name,
                        device_fused ? ggml_backend_dev_name(device_fused) : "none");
                device_mismatch = true;
                break;
            }
        }

        if (device_mismatch) {
            enabled = false;
            LLAMA_LOG_WARN("%s: %s not supported, set to disabled\n", func, probe.name);
        } else {
            enabled = true;
            LLAMA_LOG_INFO("%s: %s enabled\n", func, probe.name);
        }
    };

    if (cparams.auto_fa) {
        resolve(llm_fused_op_flash_attn_probe, cparams.flash_attn);
        cparams.auto_fa = false;
    }

    // the fallback attends to the whole unified cache with a dense mask
    if (cparams.auto_fkvr) {
        cparams.fused_kv_rows = cparams.flash_attn;
        resolve(llm_fused_op_flash_attn_kv_rows_probe, cparams.fused_kv_rows);
        cparams.auto_fkvr = false;
    }

    if (cparams.auto_fhc) {
        LLAMA_LOG_INFO("%s: resolving fused DeepSeek V4 HC support:\n", func);
        resolve(llm_fused_op_dsv4_hc_pre_probe,  cparams.fused_dsv4_hc_pre);
        resolve(llm_fused_op_dsv4_hc_comb_probe, cparams.fused_dsv4_hc_comb);
        resolve(llm_fused_op_dsv4_hc_post_probe, cparams.fused_dsv4_hc_post);
        cparams.auto_fhc = false;
    }

    if (cparams.auto_ftkm) {
        LLAMA_LOG_INFO("%s: resolving fused top-k mask support:\n", func);
        resolve(llm_fused_op_top_k_mask_probe, cparams.fused_top_k_mask);
        cparams.auto_ftkm = false;
    }
}

static int llama_graph_n_input_tensors(ggml_cgraph * gf) {
    std::unordered_map<const ggml_tensor *, std::vector<ggml_tensor *>> users;
    for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
        ggml_tensor * node = ggml_graph_node(gf, i);
        if (node->flags & GGML_TENSOR_FLAG_INPUT) {
            users[node].push_back(node);
        }
        for (int j = 0; j < GGML_MAX_SRC; ++j) {
            ggml_tensor * src = node->src[j];
            if (!src) {
                break;
            }
            if (src->flags & GGML_TENSOR_FLAG_INPUT) {
                users[src].push_back(node);
            }
        }
    }

    for (const auto & [tensor, nodes] : users) {
        GGML_ASSERT(tensor->op == GGML_OP_NONE);
        for (const ggml_tensor * node : nodes) {
            LLAMA_LOG_DEBUG("%s: input tensor '%32s' [%s, ne = { %5" PRId64 ", %5" PRId64 ", %5" PRId64 ", %5" PRId64 " }] is used by node '%s' (%s)\n",
                    __func__, tensor->name, ggml_type_name(tensor->type),
                    tensor->ne[0], tensor->ne[1], tensor->ne[2], tensor->ne[3],
                    node->name, ggml_op_name(node->op));
        }
    }

    return (int) users.size();
}

ggml_backend_sched_ptr llama_context::make_sched(const sched_params & params) {
    ggml_backend_sched_ptr runner(ggml_backend_sched_new(
            backend_ptrs.data(), backend_buft.data(), backend_ptrs.size(), params.max_nodes, params.parallel, params.op_offload));

    ggml_backend_sched_set_copy_callback(runner.get(), sched_copy_experts, this);
    ggml_backend_sched_set_realloc_callback(runner.get(), sched_graph_realloc, this);

    // host.input_defer: the inputs of a graph are written only by set_inputs, which waits for the copies of the previous graph
    ggml_backend_sched_set_defer_input_wait(runner.get(), ggml_kperf_on(GGML_KPERF_HOST_INPUT_DEFER));
    return runner;
}

void llama_context::sched_new(const sched_params & params) {
    // reusing the scheduler avoids reallocating its buffers (incl. the compute buffers)
    if (sched && params.can_reuse(sched_params_cur)) {
        LLAMA_LOG_DEBUG("%s: reusing scheduler: max_nodes = %zu (current max_nodes = %zu)\n",
                __func__, params.max_nodes, sched_params_cur.max_nodes);
        return;
    }

    mtp_mirror.active = nullptr;
    mtp_mirror.result.reset();
    mtp_mirror.sched.reset();
    sched = make_sched(params);
    sched_params_cur = params;
}

void llama_context::sched_reserve() {
    if (!sched_need_reserve) {
        return;
    }

    sched_need_reserve = false;

    LLAMA_LOG_INFO("%s: reserving ...\n", __func__);

    synchronize();

    const int64_t t_start_us = ggml_time_us();

    const uint32_t n_seqs = cparams.n_seq_max;
    const uint32_t n_tokens = std::min(cparams.n_ctx, cparams.n_ubatch);

    const size_t max_nodes = this->graph_max_nodes();

    LLAMA_LOG_DEBUG("%s: max_nodes = %zu\n", __func__, max_nodes);

    gf_res_prev_active = nullptr;
    gf_cache_forget();

    gf_res_reserve->set_max_nodes(max_nodes);
    gf_res_reserve->reset();
    for (auto & res : gf_res_prev) {
        if (!res) { continue; }
        res->set_max_nodes(max_nodes);
        res->reset();
    }

    sched_new({
        /*.max_nodes  =*/ max_nodes,
        /*.parallel   =*/ cparams.pipeline_parallel,
        /*.op_offload =*/ cparams.op_offload,
    });

    llama_memory_context_ptr mctx;
    if (memory) {
        LLAMA_LOG_DEBUG("%s: reserving full memory module\n", __func__);
        mctx = memory->init_full();
        if (!mctx) {
            throw std::runtime_error("failed to initialize memory module");
        }
    }

    // avoid reserving graphs with zero outputs - assume one output per sequence
    const int n_outputs = n_seqs;

    LLAMA_LOG_DEBUG("%s: worst-case: n_tokens = %d, n_seqs = %d, n_outputs = %d\n", __func__, n_tokens, n_seqs, n_outputs);

    resolve_fused_ops(mctx.get(), n_seqs);

    // the split decision of the constructor, with flash attention resolved and before any graph is reserved (see split_decide)
    if (split_decide) {
        std::exchange(split_decide, nullptr)();
    }

    // reserve worst-case graph
    int n_splits_pp        = -1;
    int n_nodes_pp         = -1;
    int n_inputs_pp        = -1;
    int n_input_tensors_pp = -1;

    int n_splits_tg        = -1;
    int n_nodes_tg         = -1;
    int n_inputs_tg        = -1;
    int n_input_tensors_tg = -1;

    const reserve_shape rs = get_reserve_shape(n_tokens, n_seqs);

    const bool     pp_store_only = rs.store_only;
    const uint32_t n_outputs_pp  = rs.n_outputs_pp;
    const uint32_t n_tokens_tg   = rs.n_tokens_tg;

    // reserve pp (prompt processing) graph first so that buffers are only allocated once
    {
        auto * gf = graph_reserve(n_tokens, n_seqs, n_outputs_pp, mctx.get(),
                model.no_alloc(), model.no_alloc() ? backend_buf_exp_size.data() : nullptr);
        if (!gf) {
            if (cparams.pipeline_parallel) {
                LLAMA_LOG_WARN("%s: compute buffer allocation failed, retrying without pipeline parallelism\n", __func__);
                cparams.pipeline_parallel = false;
                sched_new({
                    /*.max_nodes  =*/ max_nodes,
                    /*.parallel   =*/ false,
                    /*.op_offload =*/ cparams.op_offload,
                });
                gf = graph_reserve(n_tokens, n_seqs, n_outputs_pp, mctx.get());
            }
            if (!gf) {
                throw std::runtime_error("failed to allocate compute pp buffers");
            }
        }

        n_splits_pp        = ggml_backend_sched_get_n_splits(sched.get());
        n_nodes_pp         = ggml_graph_n_nodes(gf);
        n_inputs_pp        = get_gf_res_reserve()->inputs.size();
        n_input_tensors_pp = this->n_input_tensors;

        if (!pp_store_only) {
            graph_has_logits = get_gf_res_reserve()->get_logits() != nullptr;
        }
    }

    // reserve with tg (token generation) graph to get the number of splits and nodes
    if (cparams.training) {
        // no tg graph for training
        n_splits_tg = n_splits_pp;
        n_nodes_tg  = n_nodes_pp;
    } else {
        // with pp_store_only the measure of the pp graph has no outputs, the expected size takes this graph too
        std::vector<size_t> sizes_tg(backend_buf_exp_size.size(), 0);
        const bool measure_tg = pp_store_only && model.no_alloc();

        auto * gf = graph_reserve(n_tokens_tg, n_seqs, n_tokens_tg, mctx.get(), model.no_alloc(), measure_tg ? sizes_tg.data() : nullptr);
        if (!gf) {
            throw std::runtime_error("failed to allocate compute tg buffers");
        }

        n_splits_tg        = ggml_backend_sched_get_n_splits(sched.get());
        n_nodes_tg         = ggml_graph_n_nodes(gf);
        n_inputs_tg        = get_gf_res_reserve()->inputs.size();
        n_input_tensors_tg = this->n_input_tensors;

        if (pp_store_only) {
            graph_has_logits = get_gf_res_reserve()->get_logits() != nullptr;
        }
        if (measure_tg) {
            for (size_t i = 0; i < sizes_tg.size(); ++i) {
                backend_buf_exp_size[i] = std::max(backend_buf_exp_size[i], sizes_tg[i]);
            }
        }
    }

    // graph_reserve rounds the tokens up to a multiple of n_seqs
    if (pp_store_only) {
        LLAMA_LOG_INFO("%s: graphs without outputs only store K and V: pp graph reserved without outputs, graphs with outputs up to %u tokens\n",
                __func__, (n_tokens_tg + n_seqs - 1)/n_seqs*n_seqs);
    }

    // the other pp graphs of the memory: a graph can take another form there (f.ex. the kernels of a prompt of one sequence, the
    // dense attention of a shallow prompt) and need more; the buffers keep the largest
    if (memory && !cparams.training) {
        std::vector<size_t> sizes(backend_buf_exp_size.size(), 0);
        for (const auto & alt : memory->init_full_alt()) {
            const uint32_t n_seqs_alt    = alt.n_seqs > 0 ? std::min(alt.n_seqs, n_seqs) : n_seqs;
            // every ubatch of a context with the split (cparams.ubatch_one_seq: requested, sched_invariant, or forced for qwen4exp on
            // gfx1103; reserve_one_seq is the decision before the first graph of the first reserve, never changed; a class-U ubatch of
            // such a context is one sequence too) holds one sequence: decode builds no graph of 2 .. n_seq_max - 1 sequences there, the
            // reserve takes none
            if (reserve_one_seq && n_seqs_alt >= 2 && n_seqs_alt < n_seqs) {
                continue;
            }
            // a ubatch of fewer sequences than n_seq_max has as many tokens of each and at most n_tokens in all (graph_reserve would
            // round up past the ubatch)
            const uint32_t n_tokens_max  = n_seqs_alt < n_seqs ? std::max(n_tokens / n_seqs_alt, 1u)*n_seqs_alt : n_tokens;
            const uint32_t n_tokens_alt  = alt.n_tokens > 0 ? std::min(alt.n_tokens, n_tokens_max) : n_tokens_max;
            const uint32_t n_outputs_alt = std::min(n_tokens_alt, alt.n_outputs >= 0 ? (uint32_t) alt.n_outputs :
                    n_seqs_alt < n_seqs ? std::min(n_outputs_pp, n_seqs_alt*cparams.n_outputs_max_per_seq) : n_outputs_pp);
            // the graphs of this state: (outputs, sequence of a one-sequence ubatch). A one-sequence state with its own outputs (an MTP
            // draft graph of the class-F reserve) is reserved once per kind of sequence the context has, with the outputs such a
            // sequence can have and ubatch_prepare_reserve marks: a sequence with a backend sampler at most n_outputs_max_per_seq (decode
            // refuses more), one without up to the state's outputs - the two take other output heads (the shortlist needs a sampler)
            // the shortlist head (a sampled sequence, the rows of llama_set_logits_rows) takes at most this many outputs: 8, and not more
            // rows than the vocabulary
            const uint32_t rows       = logits_rows != nullptr && logits_rows->ne[0] > 0 ? (uint32_t) logits_rows->ne[0] : 0;
            const uint32_t n_vocab    = (uint32_t) std::max<int32_t>(model.vocab.n_tokens(), 0);
            const uint32_t n_out_rows = rows > 0 ? std::min<uint32_t>(LLAMA_QWEN4_SHORTLIST_MAX_OUT, n_vocab / rows) :
                                                   (uint32_t) LLAMA_QWEN4_SHORTLIST_MAX_OUT;
            std::vector<std::pair<uint32_t, llama_seq_id>> graphs;
            if (alt.n_outputs >= 0 && n_seqs_alt == 1) {
                graphs = llama_qsa_tok_reserve_out_graphs(n_outputs_alt, cparams.n_outputs_max_per_seq, cparams.n_seq_max, n_out_rows,
                        [this](llama_seq_id s) { return sampling.samplers.count(s) > 0; });
            } else {
                graphs.emplace_back(n_outputs_alt, -1);
            }
            for (const auto & g : graphs) {
                if (!graph_reserve(n_tokens_alt, n_seqs_alt, g.first, alt.mctx.get(), model.no_alloc(), model.no_alloc() ? sizes.data() : nullptr,
                        g.second)) {
                    throw std::runtime_error("failed to allocate compute pp buffers");
                }
                // no_alloc: graph_reserve sets the sizes of this graph (not a maximum), so every graph is folded in at once
                if (model.no_alloc()) {
                    for (size_t i = 0; i < sizes.size(); ++i) {
                        backend_buf_exp_size[i] = std::max(backend_buf_exp_size[i], sizes[i]);
                    }
                }
            }
        }
    }

    // reserve again with pp graph to avoid ggml-alloc reallocations during inference
    {
        // TODO: the worst case graph is not always reached for `n_seqs > 1`
        //       need to implement a more robust mechanism that tries a few different inputs and analyzes the results
        ggml_cgraph * gf = nullptr;
        switch (model.arch) {
            case LLM_ARCH_KIMI_LINEAR:
            case LLM_ARCH_MINIMAX_01:
                // [TAG_RESERVE_DIAG_DECAY]
                // the `inp_diag_decay` tensor size scales with `n_seq_tokens^2` which
                // makes `n_seqs == 1` use more memory for the compute graph compared to `n_seqs > 1`
                gf = graph_reserve(n_tokens, 1,      n_outputs_pp, mctx.get(), model.no_alloc());
                break;
            default:
                gf = graph_reserve(n_tokens, n_seqs, n_outputs_pp, mctx.get(), model.no_alloc());
        };

        if (!gf) {
            throw std::runtime_error("failed to allocate compute pp buffers");
        }
    }

    for (size_t i = 0; i < backend_ptrs.size(); ++i) {
        ggml_backend_t             backend = backend_ptrs[i];
        ggml_backend_buffer_type_t buft    = backend_buft[i];
        if (!model.no_alloc()) {
            backend_buf_exp_size[i] = ggml_backend_sched_get_buffer_size(sched.get(), backend);
        }
        if (backend_buf_exp_size[i] > 1) {
            LLAMA_LOG_INFO("%s: %10s compute buffer size = %8.2f MiB\n", __func__,
                    ggml_backend_buft_name(buft),
                    backend_buf_exp_size[i] / 1024.0 / 1024.0);
        }
    }
    backend_buf_seen = backend_buf_exp_size;

    {
        const bool diff = n_nodes_pp != n_nodes_tg || n_splits_pp != n_splits_tg ||
                          n_inputs_pp != n_inputs_tg || n_input_tensors_pp != n_input_tensors_tg;

        const auto val = [diff](int v_pp, int v_tg) -> std::string {
            return diff ? format("%d / %d", v_pp, v_tg) : format("%d", v_pp);
        };

        LLAMA_LOG_INFO("%s: graph%s: nodes = %s, splits = %s, input objects = %s, input tensors = %s\n",
                __func__,
                diff ? format(" (pp bs=%d, tg bs=%d)", n_tokens, n_tokens_tg).c_str() : "",
                val(n_nodes_pp, n_nodes_tg).c_str(),
                val(n_splits_pp, n_splits_tg).c_str(),
                val(n_inputs_pp, n_inputs_tg).c_str(),
                val(n_input_tensors_pp, n_input_tensors_tg).c_str());
    }

    const int64_t t_end_us = ggml_time_us();

    LLAMA_LOG_INFO("%s: reserve took %.2f ms, sched copies = %d\n",
            __func__, (t_end_us - t_start_us)/1000.0, ggml_backend_sched_get_n_copies(sched.get()));
}

llama_context::reserve_shape llama_context::get_reserve_shape(uint32_t n_tokens, uint32_t n_seqs) const {
    // an MTP context whose graphs without outputs only store K and V runs its prompt ubatches without outputs (the catch-up
    // after a target batch) and its draft steps with at most n_outputs_max tokens: the reserve takes these two graphs, a larger
    // graph with outputs grows the compute buffer when it comes (see decode)
    reserve_shape rs = {};
    {
        kperf_model_scope kperf_scope(llm_arch_name(model.arch));
        rs.store_only = !cparams.training && ggml_kperf_on(GGML_KPERF_QWEN35MOE_MTPSTORE_RESERVE) && model.graph_store_only(cparams);
    }

    rs.n_outputs_pp = rs.store_only ? 0 : std::min(n_tokens, cparams.n_outputs_max);
    rs.n_tokens_tg  = rs.store_only ? std::max(n_seqs, std::min(n_tokens, cparams.n_outputs_max)) : n_seqs;

    return rs;
}

void llama_context::synchronize() {
    if (!sched) {
        return;
    }

    ggml_backend_sched_synchronize(sched.get());

    // FIXME: if multiple single tokens are evaluated without a synchronization,
    // the stats will be added to the prompt evaluation stats
    // this should only happen when using batch size 1 to evaluate a batch

    // add the evaluation to the stats
    if (n_queued_tokens == 1) {
        if (!cparams.no_perf) {
            t_eval_us += ggml_time_us() - t_compute_start_us;
        }
        n_eval++;
    } else if (n_queued_tokens > 1) {
        if (!cparams.no_perf) {
            t_p_eval_us += ggml_time_us() - t_compute_start_us;
        }
        n_p_eval += n_queued_tokens;
    }

    // get a more accurate load time, upon first eval
    if (n_queued_tokens > 0 && !has_evaluated_once) {
        t_load_us = ggml_time_us() - t_start_us;
        has_evaluated_once = true;
    }

    n_queued_tokens = 0;
    t_compute_start_us = 0;
}

const llama_model & llama_context::get_model() const {
    return model;
}

const llama_cparams & llama_context::get_cparams() const {
    return cparams;
}

ggml_backend_sched_t llama_context::get_sched() const {
    return sched.get();
}

uint32_t llama_context::n_ctx() const {
    return cparams.n_ctx;
}

uint32_t llama_context::n_ctx_seq() const {
    return cparams.n_ctx_seq;
}

uint32_t llama_context::n_batch() const {
    return cparams.n_batch;
}

uint32_t llama_context::n_ubatch() const {
    return cparams.n_ubatch;
}

uint32_t llama_context::n_seq_max() const {
    return cparams.n_seq_max;
}

uint32_t llama_context::n_threads() const {
    return cparams.n_threads;
}

uint32_t llama_context::n_threads_batch() const {
    return cparams.n_threads_batch;
}

llama_memory_t llama_context::get_memory() const {
    return memory.get();
}

bool llama_context::memory_update(bool optimize) {
    if (!memory) {
        return false;
    }

    {
        const auto mctx = memory->init_update(this, optimize);
        switch (mctx->get_status()) {
            case LLAMA_MEMORY_STATUS_SUCCESS:
                {
                    // noop
                } break;
            case LLAMA_MEMORY_STATUS_NO_UPDATE:
                {
                    // no updates need to be performed
                    return false;
                }
            case LLAMA_MEMORY_STATUS_FAILED_PREPARE:
            case LLAMA_MEMORY_STATUS_FAILED_COMPUTE:
                {
                    LLAMA_LOG_ERROR("%s: failed to prepare memory update\n", __func__);
                    return false;
                }
        }

        // reset the previous graph results to make sure that they won't be reused
        // TODO: make mctx->apply() report if a graph reserve is needed, then reset graph results only if the memory module reset the scheduler
        for (auto & res : gf_res_prev) {
            if (res) { res->reset(); }
        }
        gf_res_prev_active = nullptr;
        gf_cache_forget();

        if (!mctx->apply()) {
            LLAMA_LOG_ERROR("%s: failed to apply memory update\n", __func__);
        }
    }

    // if the memory module did any computation, we have to reserve a new worst-case graph
    {
        const auto mctx = memory->init_full();
        if (!mctx) {
            throw std::runtime_error("failed to initialize memory context");
        }

        const uint32_t n_seqs = cparams.n_seq_max;
        const uint32_t n_tokens = std::min(cparams.n_ctx, cparams.n_ubatch);

        // the pp graph of sched_reserve (without outputs for an MTP context whose graphs without outputs only store K and V);
        // the compute buffer keeps the size of the tg graph from sched_reserve, ggml-alloc does not shrink it
        const reserve_shape rs = get_reserve_shape(n_tokens, n_seqs);

        auto * gf = graph_reserve(n_tokens, n_seqs, rs.n_outputs_pp, mctx.get());
        if (!gf) {
            LLAMA_LOG_ERROR("%s: failed to reserve graph after the memory update\n", __func__);
        }
    }

    // the graph of the update and the reserve can grow the compute buffers: decode names only the growth of its own graphs
    if (!model.no_alloc()) {
        for (size_t i = 0; i < backend_ptrs.size() && i < backend_buf_seen.size(); ++i) {
            backend_buf_seen[i] = ggml_backend_sched_get_buffer_size(sched.get(), backend_ptrs[i]);
        }
    }

    return true;
}

enum llama_pooling_type llama_context::pooling_type() const {
    return cparams.pooling_type;
}

float * llama_context::get_logits() {
    output_reorder();

    return logits.data;
}

int64_t llama_context::output_resolve_row(int32_t i) const {
    int64_t j = -1;

    // support negative indices (last output row)
    if (i < 0) {
        j = n_outputs + i;
        if (j < 0) {
            throw std::runtime_error(format("negative index out of range [0, %d)", n_outputs));
        }
    } else if ((size_t) i >= output_ids.size()) {
        throw std::runtime_error(format("out of range [0, %zu)", output_ids.size()));
    } else {
        // use output_ids to translate the batch token index into a row number
        // that holds this token's data.
        j = output_ids[i];
    }

    if (j < 0) {
        // the batch token was not configured to output anything
        throw std::runtime_error(format("batch.logits[%d] != true", i));
    }

    if (j >= n_outputs) {
        throw std::runtime_error(format("corrupt output buffer (j=%" PRId64 ", n_outputs=%d)", j, n_outputs));
    }

    return j;
}

float * llama_context::get_logits_ith(int32_t i) {
    output_reorder();

    try {
        if (logits.data == nullptr) {
            throw std::runtime_error("no logits");
        }

        const int64_t j = output_resolve_row(i);
        return logits.data + j*model.vocab.n_tokens();
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid logits id %d, reason: %s\n", __func__, i, err.what());
#ifndef NDEBUG
        GGML_ABORT("fatal error");
#else
        return nullptr;
#endif
    }
}

float * llama_context::get_embeddings() {
    output_reorder();

    return embd.data;
}

llama_token * llama_context::get_sampled_tokens()  const{
    return sampling.sampled.data;
}

float * llama_context::get_embeddings_ith(int32_t i) {
    output_reorder();

    try {
        if (embd.data == nullptr) {
            throw std::runtime_error("no embeddings");
        }

        const int64_t j = output_resolve_row(i);
        const uint32_t n_embd_out = model.hparams.n_embd_out();
        return embd.data + j*n_embd_out;
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid embeddings id %d, reason: %s\n", __func__, i, err.what());
#ifndef NDEBUG
        GGML_ABORT("fatal error");
#else
        return nullptr;
#endif
    }
}

float * llama_context::get_embeddings_seq(llama_seq_id seq_id) {
    auto it = embd_seq.find(seq_id);
    if (it == embd_seq.end()) {
        return nullptr;
    }

    return it->second.data();
}

float * llama_context::get_embeddings_nextn() {
    output_reorder();

    return embd_nextn.data;
}

float * llama_context::get_embeddings_nextn_ith(int32_t i) {
    output_reorder();

    try {
        if (embd_nextn.data == nullptr) {
            throw std::runtime_error("no nextn embeddings");
        }

        const uint32_t n_embd = model.hparams.n_embd_out();

        if (!cparams.embeddings_nextn_masked) {
            // unmasked: nextn rows are stored densely, indexed by raw token position.
            if (i < 0 || (size_t)(i + 1) * n_embd > embd_nextn.size) {
                throw std::runtime_error(format("out of range [0, %zu)", embd_nextn.size / n_embd));
            }
            return embd_nextn.data + (size_t) i * n_embd;
        }

        const int64_t j = output_resolve_row(i);
        return embd_nextn.data + j*n_embd;
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid nextn embeddings id %d, reason: %s\n", __func__, i, err.what());
#ifndef NDEBUG
        GGML_ABORT("fatal error");
#else
        return nullptr;
#endif
    }
}

float * llama_context::get_embeddings_layer_inp(uint32_t lid) {
    output_reorder();

    GGML_ASSERT(lid < embd_layer_inp.size() && embd_layer_inp[lid].has_data());

    return embd_layer_inp[lid].data;
}

llama_token llama_context::get_sampled_token_ith(int32_t idx) {
    output_reorder();

    if (!sampling.sampled.has_data()) {
        return LLAMA_TOKEN_NULL;
    }

    try {
        const int64_t row = output_resolve_row(idx);
        GGML_ASSERT(row < (int64_t) sampling.sampled.size);
        return sampling.sampled.data[row];
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled token id %d, reason: %s\n", __func__, idx, err.what());
        return LLAMA_TOKEN_NULL;
    }
}

float * llama_context::get_sampled_probs_ith(int32_t idx) {
    output_reorder();

    if (!sampling.probs.has_data()) {
        return nullptr;
    }

    try {
        const int64_t row = output_resolve_row(idx);
        if ((size_t) row >= sampling.probs_count.size() || sampling.probs_count[row] == 0) {
            return nullptr;
        }
        return sampling.probs.data + row*model.vocab.n_tokens();
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled probs id %d, reason: %s\n", __func__, idx, err.what());
        return nullptr;
    }
}

float * llama_context::get_sampled_logits_ith(int32_t idx) {
    output_reorder();

    if (!sampling.logits.has_data()) {
        return nullptr;
    }

    try {
        const int64_t row = output_resolve_row(idx);
        if ((size_t) row >= sampling.logits_count.size() || sampling.logits_count[row] == 0) {
            return nullptr;
        }
        return sampling.logits.data + row*model.vocab.n_tokens();
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled logits id %d, reason: %s\n", __func__, idx, err.what());
        return nullptr;
    }
}

const llama_token * llama_context::get_sampled_candidates_ith(int32_t idx) {
    output_reorder();

    try {
        const int64_t row = output_resolve_row(idx);
        if (sampling.candidates.has_data() &&
            (size_t) row < sampling.candidates_count.size() &&
            sampling.candidates_count[row] > 0) {
            return sampling.candidates.data + row*model.vocab.n_tokens();
        }
    } catch (const std::exception & err) {
        // fallback to full vocab list
        GGML_UNUSED(err);
    }

    return sampling.token_ids_full_vocab.data();
}

size_t llama_context::get_sampled_candidates_count(int32_t idx) {
    output_reorder();

    if (!sampling.candidates.has_data()) {
        return 0;
    }

    try {
        const int64_t row = output_resolve_row(idx);
        if ((size_t) row >= sampling.candidates_count.size()) {
            return 0;
        }
        return sampling.candidates_count[row];
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled candidates count id %d, reason: %s\n", __func__, idx, err.what());
        return 0;
    }
}

size_t llama_context::get_sampled_logits_count(int32_t idx) {
    output_reorder();

    if (!sampling.logits.has_data()) {
        return model.vocab.n_tokens();
    }

    try {
        const int64_t row = output_resolve_row(idx);
        if ((size_t) row >= sampling.logits_count.size()) {
            return 0;
        }
        return sampling.logits_count[row];
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled logits count id %d, reason: %s\n", __func__, idx, err.what());
        return 0;
    }
}

size_t llama_context::get_sampled_probs_count(int32_t idx) {
    output_reorder();

    if (!sampling.probs.has_data()) {
        return 0;
    }

    try {
        const int64_t row = output_resolve_row(idx);
        if ((size_t) row >= sampling.probs_count.size()) {
            return 0;
        }
        return sampling.probs_count[row];
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled probs count id %d, reason: %s\n", __func__, idx, err.what());
        return 0;
    }
}


void llama_context::attach_threadpool(
           ggml_threadpool_t threadpool,
           ggml_threadpool_t threadpool_batch) {
    LLAMA_LOG_DEBUG("%s: call\n", __func__);

    this->threadpool       = threadpool;
    this->threadpool_batch = threadpool_batch ? threadpool_batch : threadpool;
}

void llama_context::detach_threadpool() {
    LLAMA_LOG_DEBUG("%s: call\n", __func__);

    this->threadpool       = nullptr;
    this->threadpool_batch = nullptr;
}

void llama_context::set_n_threads(int32_t n_threads, int32_t n_threads_batch) {
    LLAMA_LOG_DEBUG("%s: n_threads = %d, n_threads_batch = %d\n", __func__, n_threads, n_threads_batch);

    cparams.n_threads       = n_threads;
    cparams.n_threads_batch = n_threads_batch;
}

void llama_context::set_abort_callback(bool (*abort_callback)(void * data), void * abort_callback_data) {
    LLAMA_LOG_DEBUG("%s: call\n", __func__);

    this->abort_callback      = abort_callback;
    this->abort_callback_data = abort_callback_data;

    bool no_proc = false;
    for (auto & backend : backends) {
        auto * reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend.get()));
        auto * set_abort_callback_fn = reg ? (ggml_backend_set_abort_callback_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_abort_callback") : nullptr;
        if (set_abort_callback_fn) {
            set_abort_callback_fn(backend.get(), this->abort_callback, this->abort_callback_data);
        } else {
            no_proc = true;
        }
    }
    // such a backend never polls the callback (a GPU backend): decode() polls it before each ubatch; a CPU-only context is unchanged
    abort_poll_ubatch = no_proc && abort_callback != nullptr;
}

void llama_context::set_embeddings(bool value) {
    LLAMA_LOG_DEBUG("%s: value = %d\n", __func__, value);

    // the check of llama_init_from_model: the setting and the reserve state stay as they are, so the next decode outputs no embeddings
    if (value && !cparams.embeddings && llama_embeddings_refused(model.arch, cparams.ctx_type)) {
        LLAMA_LOG_ERROR("%s: embeddings (any pooling type) are not supported for architecture '%s', they stay off\n", __func__,
            llm_arch_name(model.arch));
        return;
    }

    // the toggle changes the graph shape (pooled: logits only; pooling NONE: the reserve graph outputs all tokens,
    // which crashed ggml_gallocr on the first /completion), so re-reserve on every toggle
    if (cparams.embeddings != value) {
        sched_need_reserve = true;
    }

    cparams.embeddings = value;
}

bool llama_context::set_sched_piece(uint32_t piece) {
#ifdef GGML_HIP_GFX1103_FAST
    // The physical reserve already covers both pieces. Only enable the two-piece graph after MTP has set up the device rows.
    const auto & hparams = model.hparams;
    const auto * mem = dynamic_cast<const llama_memory_hybrid_idx *>(memory.get());
    if (cparams.sched_piece || !llama_sched_piece_supported(cparams, piece) || !mem || !mem->get_mem_idx() ||
            mem->get_mem_attn()->type_k() != GGML_TYPE_Q8_0 || mem->get_mem_attn()->type_v() != GGML_TYPE_Q8_0 ||
            model.arch != LLM_ARCH_QWEN4EXP || hparams.n_embd != 2048 || hparams.dsv4_hc_mult != 4 ||
            hparams.indexer_kpool != 4 || hparams.indexer_top_k != 2048 || !mem->get_kpool_by_order() ||
            hparams.indexer_head_size != 128 || hparams.indexer_n_head != 4 ||
            !h_nextn_dev || !loras->empty() || model.devices.size() != 1 || model.devices.front().is_meta ||
            model.has_tensor_overrides() || (model.split_mode() != LLAMA_SPLIT_MODE_NONE && model.split_mode() != LLAMA_SPLIT_MODE_LAYER) ||
            !ggml_kperf_device_ok() || !ggml_kperf_on_for(GGML_KPERF_QWEN4_QSA_TOK, "qwen4exp") ||
            !ggml_kperf_on_for(GGML_KPERF_QWEN4_QSA_TOK_BODY, "qwen4exp") || llama_qwen4_u25_get().force_scored ||
            ggml_kperf_on_for(GGML_KPERF_QWEN4_QSA_INDEXER_WMMA, "qwen4exp")) {
        return false;
    }
    const auto dev = model.devices.front().dev;
    auto weight_ok = [&](const ggml_tensor * w, int64_t rows) {
        return w && w->type == GGML_TYPE_BF16 && w->ne[0] == hparams.n_embd && w->ne[1] == rows &&
               ggml_is_matrix(w) && ggml_is_contiguous(w) && w->data && (uintptr_t) w->data % 16 == 0 &&
               w->buffer && ggml_backend_buft_get_device(ggml_backend_buffer_get_type(w->buffer)) == dev &&
               !model.w_scales.count(w) && !model.hdmd.rot.count(w) && !model.prec_policy.prec_acc.count(w) &&
               !model.prec_policy.prec_src1.count(w);
    };
    bool has_ple = false;
    for (uint32_t il = 0; il < hparams.n_layer(); ++il) {
        if (model.dev_layer(il) != dev || cvec->tensor_for(il)) {
            return false;
        }
        const auto & layer = model.layers[il];
        if (!hparams.is_recr(il) && (!weight_ok(layer.index_q_proj, hparams.indexer_head_size*hparams.indexer_n_head) ||
                                    !weight_ok(layer.index_k_proj, hparams.indexer_head_size))) {
            return false;
        }
        if (hparams.is_ple(il)) {
            if (!weight_ok(layer.ple_key, hparams.n_embd*hparams.dsv4_hc_mult) || !weight_ok(layer.ple_value, hparams.n_embd)) {
                return false;
            }
            has_ple = true;
        }
    }
    if (!has_ple) {
        return false;
    }
    cparams.sched_piece = piece;
    sched_need_reserve = true; // forget any graphs from warmup before the first paired call
    return true;
#else
    GGML_UNUSED(piece);
    return false;
#endif
}

bool llama_context::can_pair_prompt(const llama_batch_ext & batch) const {
    const auto & hparams = model.hparams;
    const uint32_t p = cparams.sched_piece;
    const bool partial = batch.tokens.size() != 2ull*p;
    if ((partial && (!ggml_qwen4_short_pair(p, batch.tokens.size()) || cparams.rs_replay || !ggml_kperf_on(GGML_KPERF_QWEN35MOE_GDNPF))) ||
            !llama_sched_piece_supported(cparams, p) || !loras->empty() ||
            std::any_of(cparams.embeddings_layer_inp.begin(), cparams.embeddings_layer_inp.end(), [](bool v) { return v; })) {
        return false;
    }
    for (uint32_t il = 0; il < hparams.n_layer(); ++il) {
        if (cvec->tensor_for(il)) {
            return false;
        }
    }
    const auto & input = balloc->get_batch();
    if (!llama_sched_piece_prompt(batch.tokens, input, p, balloc->get_n_outputs(), cparams.n_seq_max, partial)) {
        return false;
    }
    const auto * mem = static_cast<const llama_memory_hybrid_idx *>(memory.get());
    const auto * kv = mem->get_mem_attn();
    const llama_seq_id owner = input.seq_id[0][0];
    const auto & cells = kv->get_cells(owner);
    const uint32_t prefix = cells.seq_n_cells(owner);
    if ((uint32_t) input.pos[0] != prefix ||
            (prefix && (kv->seq_pos_min(owner) != 0 || kv->seq_pos_max(owner) != (int64_t) prefix - 1))) {
        return false;
    }

    const uint32_t n = input.n_tokens;
    if (partial && (prefix > hparams.indexer_top_k || !llama_sched_short_prefix(cells, owner, prefix))) {
        return false;
    }
    const auto slot = kv->find_paired_slot(owner, p, n - p);
    if (slot.empty()) {
        return false;
    }
    // Pool counts use the owner's logical prefix. The attention window uses the actual cells, including holes.
    const bool window = ggml_kperf_on(GGML_KPERF_QWEN4_QSA_KV_WINDOW);
    const auto range = cells.seq_cell_range(owner);
    uint32_t lo = prefix ? range.first : UINT32_MAX;
    uint32_t hi = range.second;
    auto add_piece = [&](uint32_t first, uint32_t end) {
        for (uint32_t i = first; i < end; ++i) {
            lo = std::min(lo, slot.idxs[0][i]);
            hi = std::max(hi, slot.idxs[0][i] + 1);
        }
        const uint32_t full = kv->get_n_kv_pad(std::max(cells.used_max_p1(), hi));
        return window ? mem->kv_window(lo, hi, full).second : full;
    };
    const uint32_t kv_first = add_piece(0, p);
    const uint32_t kv_both  = add_piece(p, n);
    if (partial) {
        return llama_sched_short_pair(p, n, cparams.n_rs_seq, prefix, hparams.indexer_kpool, hparams.indexer_top_k,
                kv_first, kv_both, ggml_qwen4_qsa_tok_gf_max_kv());
    }
    return llama_sched_piece_same_route(p, prefix, hparams.indexer_kpool, hparams.indexer_top_k,
            kv_first, kv_both, ggml_qwen4_qsa_tok_gf_max_kv());
}

void llama_context::set_embeddings_nextn(bool value, bool masked) {
    LLAMA_LOG_DEBUG("%s: value = %d, masked = %d\n", __func__, value, masked);

    if (cparams.embeddings_nextn != value || cparams.embeddings_nextn_masked != masked) {
        // these flags change the graph shape
        sched_need_reserve = true;
    }

    cparams.embeddings_nextn        = value;
    cparams.embeddings_nextn_masked = masked;

    // the device rows are batch rows of the unmasked extraction
    if (cparams.embeddings_nextn_dev && (!value || masked)) {
        cparams.embeddings_nextn_dev = false;
        h_nextn_dev_alloc();
    }
}

void llama_context::set_embeddings_layer_inp(uint32_t lid, bool enable) {
    LLAMA_LOG_DEBUG("%s: lid = %d, enable = %d\n", __func__, lid, enable);

    GGML_ASSERT(lid <= model.hparams.n_layer());

    cparams.embeddings_layer_inp[lid] = enable;

    // note: without this reserve, the draft acceptance drops to zero. not sure why - this is unexpected
    sched_need_reserve = true;

    if (cparams.embeddings_layer_inp_dev) {
        layer_inp_dev_alloc();
    }
}

void llama_context::set_embeddings_layer_inp_dev(bool value) {
    LLAMA_LOG_DEBUG("%s: value = %d\n", __func__, value);

    if (cparams.embeddings_layer_inp_dev != value) {
        sched_need_reserve = true;
    }

    cparams.embeddings_layer_inp_dev = value;

    layer_inp_dev_alloc();
}

bool llama_context::supports_embd_row() const {
    // the DFlash/DSpark decoder graphs read the device buffer
    if (model.arch != LLM_ARCH_DFLASH) {
        return false;
    }

    const ggml_tensor * src = cparams.ctx_other ? cparams.ctx_other->get_layer_inp_dev() : nullptr;
    if (src == nullptr) {
        return false;
    }

    // one of our backends must be able to read the buffer, e.g. not a draft on another GPU than the target output
    ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(src->buffer);
    for (const auto & backend : backends) {
        if (ggml_backend_supports_buft(backend.get(), buft)) {
            return true;
        }
    }

    return false;
}

ggml_backend_t llama_context::backend_from_dev(ggml_backend_dev_t dev) const {
    for (const auto & backend : backends) {
        if (ggml_backend_get_device(backend.get()) == dev) {
            return backend.get();
        }
    }
    return nullptr;
}

llama_memory_recurrent * llama_context::rs_mem() const {
    if (auto * mr = dynamic_cast<llama_memory_recurrent *>(memory.get())) {
        return mr;
    }
    if (auto * mh = dynamic_cast<llama_memory_hybrid *>(memory.get())) {
        return mh->get_mem_recr();
    }
    if (auto * mh = dynamic_cast<llama_memory_hybrid_iswa *>(memory.get())) {
        return mh->get_mem_recr();
    }
    return nullptr;
}

void llama_context::rs_replay_init() {
    kperf_model_scope kperf_scope(llm_arch_name(model.arch));
#ifdef GGML_HIP_GFX1103_FAST
    llama_memory_recurrent * mr = rs_mem();
    if (!mr || std::none_of(mr->rp_l.begin(), mr->rp_l.end(), [](const ggml_tensor * t) { return t != nullptr; })) {
        return;
    }
    // the conditions of q35moe_rocm_dev() in the qwen35moe graph that hold for the whole context; a LoRA adapter does not matter, the replay
    // ops read no weight
    const char * why = nullptr;
    if (cparams.cb_eval) {
        why = "an eval callback is set";
    } else if (cparams.optimizer_graph) {
        why = "the graph is for training";
    } else if (model.devices.size() != 1 || model.devices.front().is_meta) {
        why = "the model is not on one plain device";
    } else if (model.has_tensor_overrides()) {
        why = "tensor overrides are set (-ot, --cpu-moe)";
    } else if (model.split_mode() != LLAMA_SPLIT_MODE_NONE && model.split_mode() != LLAMA_SPLIT_MODE_LAYER) {
        why = "the split mode is not none or layer";
    } else if (std::strcmp(ggml_backend_reg_name(ggml_backend_dev_backend_reg(model.devices.front().dev)), "ROCm") != 0) {
        why = "the device is not a ROCm device";
    } else if (!backend_from_dev(model.devices.front().dev)) {
        why = "no backend of the device";
    }
    const int64_t n_h   = model.hparams.ssm_dt_rank;
    const int64_t n_h_k = model.hparams.ssm_n_group;
    for (int il = 0; !why && il < (int) mr->rp_l.size(); ++il) {
        ggml_tensor * states = mr->s_l[il];
        ggml_tensor * pend   = mr->rp_l[il];
        if (!pend) {
            continue;
        }
        if (model.dev_layer(il) != model.devices.front().dev) {
            why = "a delta net block is not on the device";
            break;
        }
        // the ops of a verification ubatch and of the replay alone, with the cache tensors of the layer
        ggml_context_ptr probe{ggml_init({16*ggml_tensor_overhead(), nullptr, true})};
        ggml_context * pc = probe.get();
        ggml_tensor * q    = ggml_new_tensor_3d(pc, GGML_TYPE_F32, ggml_qwen35_head_dim, n_h_k, 2);
        ggml_tensor * k    = ggml_new_tensor_3d(pc, GGML_TYPE_F32, ggml_qwen35_head_dim, n_h_k, 2);
        ggml_tensor * v    = ggml_new_tensor_3d(pc, GGML_TYPE_F32, ggml_qwen35_head_dim, n_h, 2);
        ggml_tensor * g    = ggml_new_tensor_1d(pc, GGML_TYPE_F32, n_h*2);
        ggml_tensor * b    = ggml_new_tensor_1d(pc, GGML_TYPE_F32, n_h*2);
        ggml_tensor * ids  = ggml_new_tensor_1d(pc, GGML_TYPE_I32, 1);
        ggml_tensor * rep  = ggml_new_tensor_1d(pc, GGML_TYPE_I32, 2);
        ggml_tensor * gdnr = ggml_q35moe_try_gdnr(pc, q, k, v, g, b, states, ids, rep, pend, 0, mr->size);
        ggml_tensor * gdnm = ggml_q35moe_try_gdnm(pc, states, pend, ids, rep, mr->size);
        if (!gdnr || !gdnm || !ggml_backend_dev_supports_op(model.devices.front().dev, gdnr) ||
                !ggml_backend_dev_supports_op(model.devices.front().dev, gdnm)) {
            why = "the device does not take the replay ops";
        }
    }
    // the replay graphs of rs_replay_run(), one per item count, and their inputs: a replay allocates nothing
    if (!why) {
        const int     n_layer    = (int) mr->rp_l.size();
        const int64_t n_max      = mr->rs_replay_items_max();
        const size_t  graph_size = 2*(size_t) n_layer + 8;
        ctx_rs_replay.reset(ggml_init({(size_t) (2 + n_max*(n_layer + 2))*ggml_tensor_overhead() + n_max*ggml_graph_overhead_custom(graph_size, false),
                nullptr, true}));
        ggml_context * ctx = ctx_rs_replay.get();
        rs_replay_ids = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_max);
        rs_replay_rep = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 2*n_max);
        rs_replay_gf.resize(n_max);
        for (int64_t n = 1; !why && n <= n_max; ++n) {
            ggml_tensor * ids = ggml_view_1d(ctx, rs_replay_ids, n,   0);
            ggml_tensor * rep = ggml_view_1d(ctx, rs_replay_rep, 2*n, 0);
            ggml_cgraph * gf  = ggml_new_graph_custom(ctx, graph_size, false);
            for (int il = 0; !why && il < n_layer; ++il) {
                if (mr->rp_l[il]) {
                    ggml_tensor * op = ggml_q35moe_try_gdnm(ctx, mr->s_l[il], mr->rp_l[il], ids, rep, mr->size);
                    if (!op) {
                        why = "the device does not take the replay ops";
                        break;
                    }
                    ggml_build_forward_expand(gf, op);
                }
            }
            rs_replay_gf[n - 1] = gf;
        }
        rs_replay_backend = backend_from_dev(model.devices.front().dev);
        if (!why) {
            buf_rs_replay.reset(ggml_backend_alloc_ctx_tensors_from_buft(ctx, ggml_backend_get_default_buffer_type(rs_replay_backend)));
            if (!buf_rs_replay) {
                why = "no device memory for the replay graphs";
            } else {
                rs_replay_inp.resize(3*n_max);
                mr->rs_items.reserve(n_max);
            }
        }
    }
    if (why) {
        LLAMA_LOG_WARN("%s: no effect of qwen35moe.gdn_replay: %s\n", __func__, why);
        return;
    }
    mr->gdn_replay = true;
    LLAMA_LOG_INFO("%s: qwen35moe.gdn_replay: verification ubatches keep the delta net inputs of their tokens instead of one state snapshot per token\n", __func__);
#endif
}

bool llama_context::rs_replay_run(llama_memory_recurrent * mr) {
    kperf_model_scope kperf_scope(llm_arch_name(model.arch));
#ifdef GGML_HIP_GFX1103_FAST
    const auto & items = mr->rs_items;
    if (items.empty()) {
        return true;
    }
    const size_t n     = items.size();
    const size_t n_max = rs_replay_gf.size();
    GGML_ASSERT(n <= n_max);

    int32_t * ids = rs_replay_inp.data();
    int32_t * rep = ids + n_max;
    for (size_t i = 0; i < n; ++i) {
        ids[i]       = items[i].row;
        rep[2*i]     = items[i].n_keep;
        rep[2*i + 1] = items[i].half;
    }
    // the inputs go on the stream of the compute, the compute waits for them on the device; it ends with a synchronize, so the host copy is free again
    ggml_backend_tensor_set_async(rs_replay_backend, rs_replay_ids, ids, 0, n*sizeof(int32_t));
    ggml_backend_tensor_set_async(rs_replay_backend, rs_replay_rep, rep, 0, 2*n*sizeof(int32_t));
    if (ggml_backend_graph_compute(rs_replay_backend, rs_replay_gf[n - 1]) != GGML_STATUS_SUCCESS) {
        LLAMA_LOG_ERROR("%s: qwen35moe.gdn_replay: failed to compute the replay graph\n", __func__);
        return false;
    }
    return true;
#else
    GGML_UNUSED(mr);
    // the replay inputs exist in gfx1103 builds only (clang -Wunused-private-field)
    GGML_UNUSED(rs_replay_backend);
    GGML_UNUSED(rs_replay_ids);
    GGML_UNUSED(rs_replay_rep);
    return true;
#endif
}

bool llama_context::rs_replay_resolve(llama_seq_id seq_id, bool fix) {
    // the state saves call it first: no replay on the memory of an unusable context
    throw_if_unusable();
#ifdef GGML_HIP_GFX1103_FAST
    llama_memory_recurrent * mr = rs_mem();
    if (!mr || !mr->gdn_replay) {
        return true;
    }
    if (mr->rs_fix) {
        // the cells that seq_cp() shared get the rows of the snapshot form: first the rollback slots, which read the row of slot 0 and the kept
        // tokens, then in a second graph slot 0 in place (one op must not read a row that another of its blocks writes)
        mr->rs_fix_items(false);
        if (!rs_replay_run(mr)) {
            return false;
        }
        mr->rs_fix_items(true);
        if (!rs_replay_run(mr)) {
            return false;
        }
        mr->rs_replay_fixed();
    }
    if (!fix) {
        mr->rs_replay_items(seq_id);
        if (!rs_replay_run(mr)) {
            return false;
        }
    }
#else
    GGML_UNUSED(seq_id);
    GGML_UNUSED(fix);
#endif
    return true;
}

void llama_context::layer_inp_dev_alloc() {
    synchronize();

    layer_inp_dev     = nullptr;
    layer_inp_dev_dev = nullptr;
    layer_inp_backend = nullptr;
    buf_layer_inp_dev.reset();
    ctx_layer_inp_dev.reset();

    if (!cparams.embeddings_layer_inp_dev) {
        return;
    }

    int64_t n_layer_inp = 0;
    for (bool enabled : cparams.embeddings_layer_inp) {
        n_layer_inp += enabled ? 1 : 0;
    }
    if (n_layer_inp == 0) {
        return;
    }

    ggml_init_params params = {
        /*.mem_size   =*/ ggml_tensor_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ctx_layer_inp_dev.reset(ggml_init(params));

    layer_inp_dev = ggml_new_tensor_2d(ctx_layer_inp_dev.get(), GGML_TYPE_F32, n_layer_inp*model.hparams.n_embd, cparams.n_batch);
    ggml_set_name(layer_inp_dev, "layer_inp_dev");

    layer_inp_dev_dev = model.dev_output();
    auto * buft = layer_inp_dev_dev ? ggml_backend_dev_buffer_type(layer_inp_dev_dev) : ggml_backend_cpu_buffer_type();

    buf_layer_inp_dev.reset(ggml_backend_alloc_ctx_tensors_from_buft(ctx_layer_inp_dev.get(), buft));
    if (!buf_layer_inp_dev) {
        // e.g. a large n_batch that does not fit next to the model, keep the host copies
        LLAMA_LOG_WARN("%s: failed to allocate the layer input device buffer, using host copies\n", __func__);
        cparams.embeddings_layer_inp_dev = false;
        layer_inp_dev     = nullptr;
        layer_inp_dev_dev = nullptr;
        ctx_layer_inp_dev.reset();
        return;
    }

    LLAMA_LOG_INFO("%s: %10s layer input buffer size = %8.2f MiB (%d layers)\n", __func__,
            ggml_backend_buffer_name(buf_layer_inp_dev.get()), ggml_backend_buffer_get_size(buf_layer_inp_dev.get())/1024.0/1024.0, (int) n_layer_inp);

    layer_inp_backend = layer_inp_dev_dev ? backend_from_dev(layer_inp_dev_dev) : nullptr;
    if (layer_inp_backend && !ev_layer_inp_written) {
        ev_layer_inp_written.reset(ggml_backend_event_new(layer_inp_dev_dev));
        ev_layer_inp_read.reset(ggml_backend_event_new(layer_inp_dev_dev));
        ev_layer_inp_read_recorded = false;
    }
}

bool llama_context::h_nextn_dev_alloc() {
    synchronize();

    auto reset = [&]() {
        h_nextn_dev     = nullptr;
        h_nextn_dev_dev = nullptr;
        h_nextn_backend = nullptr;
        buf_h_nextn_dev.reset();
        ctx_h_nextn_dev.reset();
        ev_h_nextn_written_recorded = false;
        ev_h_nextn_read_recorded    = false;
    };

    // __func__ inside the lambda would be "operator()"
    const char * func = __func__;
    auto fail = [&](const char * why) {
        LLAMA_LOG_WARN("%s: %s, extracting the h_nextn rows to host memory\n", func, why);
        cparams.embeddings_nextn_dev = false;
        reset();
        return false;
    };

    reset();

    if (!cparams.embeddings_nextn_dev) {
        return true;
    }

    h_nextn_dev_dev = model.dev_output();
    h_nextn_backend = h_nextn_dev_dev ? backend_from_dev(h_nextn_dev_dev) : nullptr;
    if (h_nextn_backend == nullptr) {
        return fail("no device backend for the model output");
    }

    ggml_init_params params = {
        /*.mem_size   =*/ ggml_tensor_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ctx_h_nextn_dev.reset(ggml_init(params));

    h_nextn_dev = ggml_new_tensor_2d(ctx_h_nextn_dev.get(), GGML_TYPE_F32, model.hparams.n_embd_out(), cparams.n_batch + cparams.n_seq_max);
    ggml_set_name(h_nextn_dev, "h_nextn_dev");

    buf_h_nextn_dev.reset(ggml_backend_alloc_ctx_tensors_from_buft(ctx_h_nextn_dev.get(), ggml_backend_dev_buffer_type(h_nextn_dev_dev)));
    if (!buf_h_nextn_dev) {
        return fail("failed to allocate the h_nextn device buffer");
    }

    if (!ev_h_nextn_written) {
        ev_h_nextn_written.reset(ggml_backend_event_new(h_nextn_dev_dev));
        ev_h_nextn_read.reset(ggml_backend_event_new(h_nextn_dev_dev));
    }
    if (!ev_h_nextn_written || !ev_h_nextn_read) {
        return fail("the device has no events");
    }

    LLAMA_LOG_INFO("%s: %10s h_nextn buffer size = %8.2f MiB\n", __func__,
            ggml_backend_buffer_name(buf_h_nextn_dev.get()), ggml_backend_buffer_get_size(buf_h_nextn_dev.get())/1024.0/1024.0);

    return true;
}

bool llama_context::set_embeddings_nextn_dev(bool value) {
    LLAMA_LOG_DEBUG("%s: value = %d\n", __func__, value);

    // the device rows are batch rows, so the extraction must not be masked
    if (value && (!cparams.embeddings_nextn || cparams.embeddings_nextn_masked)) {
        return false;
    }

    if (cparams.embeddings_nextn_dev != value) {
        sched_need_reserve = true;
    }

    cparams.embeddings_nextn_dev = value;

    return h_nextn_dev_alloc() && cparams.embeddings_nextn_dev == value;
}

bool llama_context::get_h_nextn_rows(int64_t row0, int64_t n_rows, float * out) {
    if (h_nextn_dev == nullptr || row0 < 0 || n_rows < 0 || row0 + n_rows > h_nextn_dev->ne[1]) {
        return false;
    }
    if (ev_h_nextn_written_recorded) {
        ggml_backend_event_synchronize(ev_h_nextn_written.get());
    } else {
        synchronize();
    }
    ggml_backend_tensor_get(h_nextn_dev, out, row0*h_nextn_dev->nb[1], n_rows*h_nextn_dev->nb[1]);
    return true;
}

bool llama_context::set_h_nextn_rows(int64_t row0, int64_t n_rows, const float * data) {
    if (h_nextn_dev == nullptr || row0 < 0 || n_rows < 0 || row0 + n_rows > h_nextn_dev->ne[1]) {
        return false;
    }
    // a reader may still read these rows
    if (ev_h_nextn_read_recorded) {
        ggml_backend_event_synchronize(ev_h_nextn_read.get());
    }
    ggml_backend_tensor_set(h_nextn_dev, data, row0*h_nextn_dev->nb[1], n_rows*h_nextn_dev->nb[1]);
    return true;
}

bool llama_context::set_logits_rows(llama_seq_id seq_id, const llama_token * rows, int32_t n_rows) {
    // the graphs in flight read the list
    synchronize();

    auto reset = [&]() {
        if (logits_rows != nullptr) {
            sched_need_reserve = true;
        }
        logits_rows = nullptr;
        buf_logits_rows.reset();
        ctx_logits_rows.reset();
    };

    if (seq_id < 0 && (rows == nullptr || n_rows <= 0)) {
        reset();
        return n_rows == 0;
    }

    const int32_t n_vocab = model.vocab.n_tokens();

    // the MTP graphs of qwen35moe and qwen4exp take the row list, verified for Q8_0 and Q6_K heads on a ROCm device
    // (both have rows_per_block == 1 in mmvq.cu for ncols_dst == 1; low-bit types read two rows per block)
    const bool arch_ok = model.arch == LLM_ARCH_QWEN35MOE || model.arch == LLM_ARCH_QWEN4EXP;
    const ggml_tensor * head = nullptr;
    // the model that holds the head: a qwen4exp MTP draft model loaded with no_tok_embd_output computes the output head of the target
    const llama_model * hm = &model;
    if (arch_ok && model.layers.size() > (size_t) model.hparams.n_layer()) {
        const auto & nextn = model.layers[model.hparams.n_layer()].nextn;
        head = nextn.shared_head_head ? nextn.shared_head_head : model.output;
        if (head == nullptr && cparams.model_io != nullptr) {
            head = cparams.model_io->output;
            hm   = cparams.model_io;
        }
    }

    ggml_backend_dev_t dev = hm->dev_output();

    const bool head_type_ok = head != nullptr && (head->type == GGML_TYPE_Q8_0 || head->type == GGML_TYPE_Q6_K);

    const char * why =
        cparams.ctx_type != LLAMA_CONTEXT_TYPE_MTP                           ? "the context is not an MTP context" :
        !arch_ok                                                             ? "only the MTP head of qwen35moe and qwen4exp takes a row list" :
        hm->devices.size() != 1 || hm->devices.front().is_meta               ? "the model of the output head is not on one plain device" :
        hm->has_tensor_overrides()                                           ? "tensor overrides are set (-ot, --cpu-moe)" :
        dev == nullptr || dev != hm->devices.front().dev                     ? "the output head is not on the device" :
        std::strcmp(ggml_backend_reg_name(ggml_backend_dev_backend_reg(dev)), "ROCm") != 0 ? "the device is not a ROCm device" :
        backend_from_dev(dev) == nullptr                                     ? "the context has no backend for the device" :
        !head_type_ok                                                        ? "the output head is not a Q8_0 or Q6_K tensor" :
        head->type == GGML_TYPE_Q6_K && !ggml_kperf_device_ok()              ? "Q6_K row list requires gfx1103 (rows_per_block == 1)" :
        rows == nullptr || n_rows < 256 || n_rows > n_vocab                  ? "the list must have 256 to n_vocab rows" :
        seq_id >= (llama_seq_id) cparams.n_seq_max                           ? "the sequence id is out of range" :
        seq_id >= 0 && (logits_rows == nullptr || logits_rows->ne[0] != n_rows) ? "no list of all sequences with this number of rows is set" : nullptr;

    if (why == nullptr) {
        std::vector<bool> seen(n_vocab, false);
        for (int32_t i = 0; i < n_rows && why == nullptr; ++i) {
            if (rows[i] < 0 || rows[i] >= n_vocab || seen[rows[i]]) {
                why = "a token id of the list is out of range or repeated";
            } else {
                seen[rows[i]] = true;
            }
        }
    }

    if (why != nullptr) {
        LLAMA_LOG_WARN("%s: the row list (%d rows) is not used, the logits keep the whole vocabulary: %s\n", __func__, n_rows, why);
        reset();
        return false;
    }

    if (seq_id < 0 && (logits_rows == nullptr || logits_rows->ne[0] != n_rows)) {
        reset();

        ggml_init_params params = {
            /*.mem_size   =*/ ggml_tensor_overhead(),
            /*.mem_buffer =*/ nullptr,
            /*.no_alloc   =*/ true,
        };
        ctx_logits_rows.reset(ggml_init(params));

        logits_rows = ggml_new_tensor_2d(ctx_logits_rows.get(), GGML_TYPE_I32, n_rows, cparams.n_seq_max);
        ggml_set_name(logits_rows, "logits_rows");

        buf_logits_rows.reset(ggml_backend_alloc_ctx_tensors_from_buft(ctx_logits_rows.get(), ggml_backend_dev_buffer_type(dev)));
        if (!buf_logits_rows) {
            LLAMA_LOG_WARN("%s: failed to allocate the row list, the logits keep the whole vocabulary\n", __func__);
            reset();
            return false;
        }

        sched_need_reserve = true;

        LLAMA_LOG_INFO("%s: logits for %d of %d vocabulary rows\n", __func__, n_rows, n_vocab);
    }

    static_assert(sizeof(llama_token) == sizeof(int32_t), "the row list is a tensor of token ids");
    for (int64_t s = 0; s < logits_rows->ne[1]; ++s) {
        if (seq_id < 0 || s == seq_id) {
            ggml_backend_tensor_set(logits_rows, rows, s*logits_rows->nb[1], logits_rows->nb[1]);
        }
    }

    return true;
}

bool llama_context::set_ctx_state_src(llama_context * ctx_src) {
    if (cparams.ctx_state_src != ctx_src) {
        sched_need_reserve = true;
    }
    cparams.ctx_state_src = ctx_src;
    return supports_state_row();
}

bool llama_context::supports_state_row() const {
    // the MTP graphs read the rows, see llm_graph_context::build_inp_embd_state()
    if (cparams.ctx_type != LLAMA_CONTEXT_TYPE_MTP) {
        return false;
    }

    // the rows replace the host state rows, so they must have the width the graph takes for those
    const ggml_tensor * src = cparams.ctx_state_src ? cparams.ctx_state_src->get_h_nextn_dev() : nullptr;
    if (src == nullptr || src->ne[0] != (int64_t) llama_batch_ext_select_n_embd_state(cparams.ctx_type, model.hparams)) {
        return false;
    }

    // one of our backends must be able to read the buffer
    ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(src->buffer);
    for (const auto & backend : backends) {
        if (ggml_backend_supports_buft(backend.get(), buft)) {
            return true;
        }
    }

    return false;
}

void llama_context::set_nextn_layer_offset(int32_t offset) {
    cparams.nextn_layer_offset = offset;
}

void llama_context::set_causal_attn(bool value) {
    LLAMA_LOG_DEBUG("%s: value = %d\n", __func__, value);

    // no scheduler reserve needed because graph shapes must not depend on causal_attn, a flip only rebuilds the graph

    cparams.causal_attn = value;
}

bool llama_context::get_causal_attn() const {
    return cparams.causal_attn;
}

bool llama_context::set_sampler(llama_seq_id seq_id, llama_sampler * sampler) {
    if (!sampler && sampling.samplers.count(seq_id) == 0) {
        return true;
    }

    LLAMA_LOG_DEBUG("%s: seq_id = %d, sampler = %p\n", __func__, (int) seq_id, (void *) sampler);

    if (sampler && model.split_mode() == LLAMA_SPLIT_MODE_TENSOR) {
        static bool warned = false;
        if (!warned) {
            LLAMA_LOG_WARN("%s: backend sampling not supported with SPLIT_MODE_TENSOR; using CPU\n", __func__);
            warned = true;
        }
        if (sampling.samplers.count(seq_id) > 0) {
            sched_need_reserve = true;
        }
        sampling.samplers.erase(seq_id);
        return false;
    }

    const bool can_offload =
        sampler &&
        sampler->iface->backend_init &&
        sampler->iface->backend_apply &&
        llama_sampler_chain_n(sampler) > 0;

    if (sampler && can_offload) {
        auto * buft = ggml_backend_dev_buffer_type(model.dev_output());

        sampler->iface->backend_init(sampler, buft, cparams.n_outputs_max_per_seq);

        sampling.samplers[seq_id] = sampler;

        sched_need_reserve = true;

        LLAMA_LOG_DEBUG("%s: seq_id = %d, backend sampler set\n", __func__, (int) seq_id);

        return true;
    }

    if (sampler && !can_offload) {
        LLAMA_LOG_WARN("%s: sampler '%s' for seq_id = %d, cannot be offloaded to the backend\n", __func__, llama_sampler_name(sampler), seq_id);

        if (sampling.samplers.count(seq_id) > 0) {
            sched_need_reserve = true;
        }

        sampling.samplers.erase(seq_id);

        return false;
    }

    sampling.samplers.erase(seq_id);

    sched_need_reserve = true;

    return true;
}

void llama_context::set_adapters_lora(llama_adapter_lora ** adapters, size_t n_adapters, float * scales) {
    LLAMA_LOG_DEBUG("%s: adapters = %p\n", __func__, (void *) adapters);

    if (adapters_lora_are_same(adapters, n_adapters, scales)) {
        return;
    }

    loras.reset(new llama_adapter_loras());

    for (size_t i = 0; i < n_adapters; i ++) {
        if (scales[i] != 0.0f) {
            loras->insert({adapters[i], scales[i]});
        }
    }

    sched_need_reserve = true;
}

bool llama_context::adapters_lora_are_same(llama_adapter_lora ** adapters, size_t n_adapters, float * scales) {
    LLAMA_LOG_DEBUG("%s: adapters = %p\n", __func__, (void *) adapters);

    // Adapters with a zero scale are never added to `loras`, so also ignore them for the comparison.
    size_t n_non_zero = 0;

    for (size_t i = 0; i < n_adapters; i ++) {
        if (scales[i] == 0.0f) {
            continue;
        }
        n_non_zero++;

        auto it = loras->find(adapters[i]);

        if (it == loras->end() || it->second != scales[i]) {
            return false;
        }
    }

    if (n_non_zero != loras->size()) {
        return false;
    }

    return true;
}

bool llama_context::set_adapter_cvec(
            const float * data,
                 size_t   len,
                int32_t   n_embd,
                int32_t   il_start,
                int32_t   il_end) {
    LLAMA_LOG_DEBUG("%s: il_start = %d, il_end = %d\n", __func__, il_start, il_end);

    bool res = cvec->apply(model, data, len, n_embd, il_start, il_end);

    sched_need_reserve = true;

    return res;
}

llm_graph_result * llama_context::process_ubatch(const llama_ubatch & ubatch, llm_graph_type gtype, llama_memory_context_i * mctx, ggml_status & ret) {
    const llm_graph_result * witness_active  = gf_res_prev_active;
    const int32_t            witness_replans = n_replans;

    if (mctx && !mctx->apply()) {
        LLAMA_LOG_ERROR("%s: failed to apply memory context\n", __func__);
        ret = GGML_STATUS_FAILED;
        return nullptr;
    }

    // Only the four-row STORE_ONLY graph uses the private scheduler. It has no outputs to fetch via the draft scheduler.
    const bool mirror = mtp_mirror.enabled && gtype == LLM_GRAPH_TYPE_DECODER_MTP && mctx && n_outputs == 0 &&
            ubatch.n_tokens == 4 && ubatch.n_seqs_unq == 1 && ubatch.data && !ubatch.data->embd_state_row.empty() &&
            !cparams.optimizer_graph && !cparams.embeddings_layer_inp_dev &&
            std::none_of(cparams.embeddings_layer_inp.begin(), cparams.embeddings_layer_inp.end(), [](bool v) { return v; }) &&
            model.graph_store_only(cparams);
    bool reuse = false;
    llm_graph_result * res = nullptr;
    if (mirror) {
        res = prepare_ubatch(ubatch, gtype, mctx, true, reuse, ret);
        if (!res) {
            if (ret != GGML_STATUS_ALLOC_FAILED) {
                return nullptr;
            }
            // Only allocation can fall back: memory was applied once, and no inputs or stores have been submitted yet.
            if (mtp_mirror.sched) {
                ggml_backend_sched_synchronize(mtp_mirror.sched.get());
            }
            mtp_mirror.enabled = false;
            mtp_mirror.active = nullptr;
            mtp_mirror.result.reset();
            mtp_mirror.sched.reset();
            LLAMA_LOG_WARN("%s: qwen4.mtp_mirror4 allocation failed, using the shared scheduler for this context\n", __func__);
        }
    }
    if (!res) {
        res = prepare_ubatch(ubatch, gtype, mctx, false, reuse, ret);
        if (!res) {
            return nullptr;
        }
    }
    const bool private_graph = res == mtp_mirror.result.get();
    ggml_backend_sched_t runner = private_graph ? mtp_mirror.sched.get() : sched.get();
    if (private_graph && ggml_kperf_trace(GGML_KPERF_QWEN4_MTP_MIRROR4)) {
        LLAMA_LOG_INFO("QWEN4_MTP_MIRROR_SCHED reuse=%d\n", (int) reuse);
    }

    // set the input data for the input tensors
    {
        //const auto t_start_us = ggml_time_us();

        // FIXME this call causes a crash if any model inputs were not used in the graph and were therefore not allocated
        ggml_backend_sched_wait_inputs(runner);
        res->set_inputs(&ubatch);

        //LLAMA_LOG_INFO("graph set inputs time: %.3f ms\n", (ggml_time_us() - t_start_us)/1000.0);
    }

    // the backend lines of this graph compute come between the witness line and its end line, which carry the same id; the end line
    // is written on every exit of the compute, and nothing of the witness can fail the ubatch (both are noexcept)
    static std::atomic<uint64_t> witness_id{0};
    const uint64_t wid = llama_dispatch_witness_on() ? ++witness_id : 0;
    if (wid != 0) {
        dispatch_witness(wid, ubatch, res->get_gf(), !reuse ? "build" : (private_graph || res == witness_active) ? "reuse" : "cache", n_replans - witness_replans);
    }
    dispatch_witness_end witness_end(wid);

    eval_cb_cancelled = false;
    const auto status = graph_compute(res->get_gf(), ubatch.n_tokens > 1, runner);
    witness_end.close(status);
    // qwen4exp: the ubatch that set_inputs staged in the route counters counts only now, as computed or as failed: graph_compute
    // returned the status of the whole graph (async: its submission; a device fault found later, at a synchronization, is not seen
    // here), and an eval callback that cancelled the compute leaves it SUCCESS
    qsa_tok_routes_settle(status == GGML_STATUS_SUCCESS && !eval_cb_cancelled);
    if (status != GGML_STATUS_SUCCESS) {
        LLAMA_LOG_ERROR("%s: failed to compute graph, compute status: %d\n", __func__, status);
        ret = status;
        return nullptr;
    }

    ret = GGML_STATUS_SUCCESS;

    return res;
}

llm_graph_result * llama_context::prepare_ubatch(const llama_ubatch & ubatch, llm_graph_type gtype, const llama_memory_context_i * mctx,
        bool mirror, bool & reuse, ggml_status & ret) {
    if (mirror && !mtp_mirror.sched) {
        mtp_mirror.result = std::make_unique<llm_graph_result>(sched_params_cur.max_nodes);
        mtp_mirror.sched = make_sched(sched_params_cur);
    }
    auto * res = mirror ? mtp_mirror.result.get() : get_gf_res_prev();
    auto * gf  = res->get_gf();
    auto *& active = mirror ? mtp_mirror.active : gf_res_prev_active;
    const bool cache = !mirror && n_gf_cache > 0;

    // the new graph parameters
    // in order to correctly reuse a graph, it's full topology has to be uniquely determined by these parameters
    auto gparams = graph_params(res, ubatch, mctx, gtype);

    reuse = !graph_reuse_disable && active == res && res->can_reuse(gparams);

    // host.graph_cache: the active graph, then the other built graphs from the most recently used one; a built graph that is
    // not the active one is allocated again as its first split placed it (gf_cache_realloc), not built again, and the backend
    // keeps its own device graph of it (keyed by the first node)
    if (!reuse && !graph_reuse_disable && cache) {
        std::vector<size_t> order;
        for (size_t i = 0; i < gf_res_prev.size(); ++i) {
            if (gf_cache[i].used > 0) {
                order.push_back(i);
            }
        }
        std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
            const bool aa = gf_res_prev[a].get() == gf_res_prev_active, ab = gf_res_prev[b].get() == gf_res_prev_active;
            return aa != ab ? aa : gf_cache[a].used > gf_cache[b].used;
        });
        for (const size_t i : order) {
            llm_graph_result * cand = gf_res_prev[i].get();
            // backend samplers that write graph inputs keep pointers into the graph they were applied to last (gf_res_sampling):
            // another graph with such samplers is built again, which applies them to it
            if (cand->sampling_has_inputs && cand != gf_res_sampling) {
                continue;
            }
            auto gp = graph_params(cand, ubatch, mctx, gtype);
            if (!cand->can_reuse(gp)) {
                continue;
            }
            if (cand == gf_res_prev_active || gf_cache_realloc(i)) {
                res     = cand;
                gparams = gp;
                reuse   = true;
            }
            // else: the graph could not be allocated as before, it is built again below
            break;
        }
        if (!reuse) {
            // build into a slot that is not built, else into the least recently used one
            size_t victim = 0;
            for (size_t i = 0; i < gf_res_prev.size(); ++i) {
                if (gf_cache[i].used < gf_cache[victim].used) {
                    victim = i;
                }
            }
            if (!gf_res_prev[victim]) {
                gf_res_prev[victim] = std::make_unique<llm_graph_result>(graph_max_nodes());
            }
            res     = gf_res_prev[victim].get();
            gparams = graph_params(res, ubatch, mctx, gtype);
        }
    }

    // the slot of res in gf_res_prev (host.graph_cache)
    size_t i_res = 0;
    if (cache) {
        while (gf_res_prev[i_res].get() != res) {
            ++i_res;
        }
    }

    if (reuse) {
        //LLAMA_LOG_DEBUG("%s: reusing previous graph\n", __func__);

        n_reused++;
    } else {
        active = nullptr;
        if (cache) {
            // the graph of the slot is gone: the slot counts as built again only after the allocation of the new one; a graph
            // with outputs applies the backend samplers to itself (build_sampling), so they no longer point into another graph
            gf_cache[i_res].used = 0;
            if (gf_res_sampling == res || (!sampling.samplers.empty() && n_outputs > 0)) {
                gf_res_sampling = nullptr;
            }
        }
        res->reset();

        ggml_backend_sched_reset(gparams.sched);
        if (!mirror) {
            sched_set_eval_cb();
        }

        //const auto t_start_us = ggml_time_us();

        gf = model.build_graph(gparams);

        //LLAMA_LOG_INFO("graph build time: %.3f ms\n", (ggml_time_us() - t_start_us)/1000.0);

        if (!gf) {
            LLAMA_LOG_ERROR("%s: failed to initialize graph\n", __func__);
            ret = GGML_STATUS_FAILED;
            return nullptr;
        }

        // host.graph_cache: the nodes and their sources as built, before the split reorders nodes or points sources at copies of
        // the scheduler
        if (cache) {
            if (res->sampling_has_inputs) {
                gf_res_sampling = nullptr; // the samplers point into this graph, which is allocated only below
            }
            auto & e = gf_cache[i_res];
            ggml_tensor ** nodes = ggml_graph_nodes(gf);
            e.nodes.assign(nodes, nodes + ggml_graph_n_nodes(gf));
            e.src.resize(e.nodes.size()*GGML_MAX_SRC);
            for (size_t k = 0; k < e.nodes.size(); ++k) {
                std::copy(e.nodes[k]->src, e.nodes[k]->src + GGML_MAX_SRC, e.src.begin() + k*GGML_MAX_SRC);
            }
            if (gf_cache_permute) {
                gf_cache_test_permute(gf);
            }
        }

        if (gf_cache_test_fail(res, false) != 0 || !ggml_backend_sched_alloc_graph(gparams.sched, gf)) {
            LLAMA_LOG_ERROR("%s: failed to allocate graph\n", __func__);
            ret = GGML_STATUS_ALLOC_FAILED;
            return nullptr;
        }

        if (cache) {
            gf_cache_record(i_res);
            if (res->sampling_has_inputs) {
                gf_res_sampling = res;
            }
        }

        active = res;
    }

    if (cache) {
        gf_cache[i_res].used = ++gf_res_clock;
    }

    return res;
}

// GGML_DISPATCH_WITNESS=1: one line per ubatch: the ubatch, how its graph was obtained, the re-plans the scheduler reported for its
// allocation (a scheduler with one buffer re-plans inside the allocator without reporting it), the backend samplers in the graph, and
// the digests of the graph and of its placement (llama_dispatch_witness_digest, llama-witness.h); the backend adds its decisions
// (ggml-cuda); an end line with the same id follows the graph compute. The whole body is one try block: a failure (an allocation of
// the maps or strings, or of the log line, or a log callback that throws) gives the line "DISPATCH_WITNESS llama id=N lost" instead,
// which a judge of the records refuses, and never an exception out of the ubatch
void llama_context::dispatch_witness(uint64_t id, const llama_ubatch & ubatch, ggml_cgraph * gf, const char * event, int32_t n_replan) const noexcept try {
    const llama_witness_digest digest = llama_dispatch_witness_digest(gf);
    const int n_nodes = ggml_graph_n_nodes(gf);

    std::string seq = "multi";
    if (ubatch.n_seqs_unq == 1) {
        seq = std::to_string(ubatch.seq_id_unq[0]);
    }
    std::string smp = std::to_string(sampling.samplers.size()) + ":";
    for (const auto & [s, _] : sampling.samplers) {
        smp += (smp.back() == ':' ? "" : ",") + std::to_string(s);
    }
    if (sampling.samplers.empty()) {
        smp += "-";
    }

    LLAMA_LOG_INFO("DISPATCH_WITNESS llama id=%llu ctx=%d seq=%s pos=%d..%d n=%u out=%d graph=%s replan=%d samplers=%s topo=%016llx "
            "place=%016llx nodes=%d bufs=%zu\n", (unsigned long long) id,
            witness_ctx_id, seq.c_str(), ubatch.n_tokens > 0 ? ubatch.pos[0] : -1, ubatch.n_tokens > 0 ? ubatch.pos[ubatch.n_tokens - 1] : -1,
            ubatch.n_tokens, n_outputs, event, n_replan, smp.c_str(), (unsigned long long) digest.topo, (unsigned long long) digest.place, n_nodes,
            digest.n_bufs);
} catch (...) {
    try {
        LLAMA_LOG_INFO("DISPATCH_WITNESS llama id=%llu lost\n", (unsigned long long) id);
    } catch (...) {
    }
}

int llama_context::encode(const llama_batch_ext & batch_inp) {
    if (!usable()) {
        log_unusable(__func__);
        return -3;
    }

    kperf_model_scope kperf_scope(llm_arch_name(model.arch));

    if (batch_inp.tokens.empty()) {
        LLAMA_LOG_ERROR("%s: n_tokens == 0\n", __func__);
        return -1;
    }

    const auto & hparams = model.hparams;

    if (batch_inp.n_embd > 0 && batch_inp.n_embd != hparams.n_embd_inp_enc()) {
        LLAMA_LOG_ERROR("%s: embd row width %zu does not match the encoder input %u\n",
                __func__, batch_inp.n_embd, hparams.n_embd_inp_enc());
        return -1;
    }

    if (!batch_inp.tokens.empty() && batch_inp.tokens[0].embd_row >= 0) {
        LLAMA_LOG_ERROR("%s: embd row batches are not supported by encode\n", __func__);
        return -1;
    }

    // eagle3/DFlash: features as encoder input, and non-draft paths fall back to model's input dim
    const int64_t n_vocab = model.vocab.n_tokens();

    // note: during encode, we skip position continuity checks and output all tokens
    //       a decoder without memory (see decode()) outputs the marked tokens, unless it extracts embeddings
    if (!balloc->init(batch_inp, model.vocab, memory || cparams.embeddings)) {
        LLAMA_LOG_ERROR("%s: failed to initialize batch\n", __func__);
        return -1;
    }

    const uint32_t n_tokens = balloc->get_n_tokens();

    // [TAG_NO_CACHE_PAD]
    // TODO: add new split mode where we pad the input sequences so that ubatch.equal_seqs == true
    const llama_ubatch ubatch = balloc->split_simple(n_tokens);

    // micro-batching is not possible for non-causal encoding, so we process the batch in a single shot
    if (n_tokens > cparams.n_ubatch) {
        LLAMA_LOG_ERROR("%s: the encoder reads the batch in one pass, n_tokens = %u > n_ubatch = %u, increase n_ubatch (-ub)\n",
                __func__, n_tokens, cparams.n_ubatch);
        return -1;
    }

    // TODO: this clear of the buffer can easily be forgotten - need something better
    // sync first so any in-flight async copies into embd_seq complete before it is freed
    if (!embd_seq.empty()) {
        synchronize();
    }
    embd_seq.clear();

    if (t_compute_start_us == 0) {
        t_compute_start_us = ggml_time_us();
    }

    sched_reserve();

    n_queued_tokens += n_tokens;

    const uint32_t n_outputs_all = balloc->get_n_outputs();

    // reserve output buffer
    if (output_reserve(n_outputs_all) < n_outputs_all) {
        LLAMA_LOG_ERROR("%s: could not reserve space for batch with %u outputs\n", __func__, n_outputs_all);
        return -2;
    };

    const auto & out_ids = balloc->get_out_ids();
    for (uint32_t i = 0; i < n_outputs_all; ++i) {
        output_ids[out_ids[i]] = i;
    }

    n_outputs = n_outputs_all;

    const auto causal_attn_org = cparams.causal_attn;

    // always use non-causal attention for encoder graphs
    // TODO: this is a tmp solution until we have a proper way to support enc-dec models
    //       ref: https://github.com/ggml-org/llama.cpp/pull/12181#issuecomment-2730451223
    cparams.causal_attn = false;

    ggml_status status;
    const auto * res = process_ubatch(ubatch, LLM_GRAPH_TYPE_ENCODER, nullptr, status);

    cparams.causal_attn = causal_attn_org;

    if (!res) {
        switch (status) {
            case GGML_STATUS_ABORTED:      return  2;
            case GGML_STATUS_ALLOC_FAILED: return -2;
            case GGML_STATUS_FAILED:       return -3;
            case GGML_STATUS_SUCCESS:      GGML_ABORT("should not happen");
        }
    }

    auto * t_logits  = res->get_logits();
    auto * t_embd    = res->get_embd_pooled() ? res->get_embd_pooled() : res->get_embd();
    auto * t_h_nextn = cparams.embeddings_nextn ? res->get_h_nextn() : nullptr;

    // extract logits
    if (logits.data && t_logits) {
        ggml_backend_t backend_res = ggml_backend_sched_get_tensor_backend(sched.get(), t_logits);
        GGML_ASSERT(backend_res != nullptr);
        GGML_ASSERT(logits.data != nullptr);

        ggml_backend_tensor_get_async(backend_res, t_logits, logits.data, 0, n_outputs*n_vocab*sizeof(float));
    }

    // extract embeddings
    if (embd.data && t_embd) {
        ggml_backend_t backend_embd = ggml_backend_sched_get_tensor_backend(sched.get(), t_embd);
        GGML_ASSERT(backend_embd != nullptr);

        switch (cparams.pooling_type) {
            case LLAMA_POOLING_TYPE_NONE:
                {
                    // extract token embeddings
                    GGML_ASSERT(embd.data != nullptr);
                    const uint32_t n_embd_out = hparams.n_embd_out();

                    GGML_ASSERT(n_outputs*n_embd_out <= (int64_t) embd.size);
                    ggml_backend_tensor_get_async(backend_embd, t_embd, embd.data, 0, n_outputs*n_embd_out*sizeof(float));
                } break;
            case LLAMA_POOLING_TYPE_MEAN:
            case LLAMA_POOLING_TYPE_CLS:
            case LLAMA_POOLING_TYPE_LAST:
                {
                    // extract sequence embeddings
                    auto & embd_seq_out = embd_seq;

                    for (uint32_t s = 0; s < ubatch.n_seqs_unq; ++s) {
                        const llama_seq_id seq_id  = ubatch.seq_id_unq[s];
                        const int32_t      seq_idx = ubatch.seq_idx[seq_id];

                        // use n_embd_out (not n_embd_inp) - the pooled embedding has the model's
                        // output dimension, which differs from input dimension for deepstack models (e.g. qwen3vl)
                        const uint32_t n_embd_out = hparams.n_embd_out();
                        embd_seq_out[seq_id].resize(n_embd_out);
                        ggml_backend_tensor_get_async(backend_embd, t_embd, embd_seq_out[seq_id].data(), (n_embd_out*seq_idx)*sizeof(float), n_embd_out*sizeof(float));
                    }
                } break;
            case LLAMA_POOLING_TYPE_RANK:
                {
                    // extract the rerank score - n_cls_out floats per sequence
                    auto & embd_seq_out = embd_seq;

                    const uint32_t n_cls_out = hparams.n_cls_out;

                    for (uint32_t s = 0; s < ubatch.n_seqs_unq; ++s) {
                        const llama_seq_id seq_id  = ubatch.seq_id_unq[s];
                        const int32_t      seq_idx = ubatch.seq_idx[seq_id];

                        embd_seq_out[seq_id].resize(n_cls_out);
                        ggml_backend_tensor_get_async(backend_embd, t_embd, embd_seq_out[seq_id].data(), (n_cls_out*seq_idx)*sizeof(float), n_cls_out*sizeof(float));
                    }
                } break;
            case LLAMA_POOLING_TYPE_UNSPECIFIED:
                {
                    GGML_ABORT("unknown pooling type");
                }
        }
    }

    // extract nextn embeddings (hidden state before the final output norm)
    if (embd_nextn.data && t_h_nextn && cparams.pooling_type == LLAMA_POOLING_TYPE_NONE) {
        ggml_backend_t backend_h = ggml_backend_sched_get_tensor_backend(sched.get(), t_h_nextn);
        GGML_ASSERT(backend_h != nullptr);

        const uint32_t n_embd = hparams.n_embd_out();
        GGML_ASSERT(n_outputs*n_embd <= (int64_t) embd_nextn.size);
        ggml_backend_tensor_get_async(backend_h, t_h_nextn, embd_nextn.data, 0, n_outputs*n_embd*sizeof(float));
    }

    // TODO: hacky solution
    if (model.arch == LLM_ARCH_T5 && t_embd) {
        //cross.t_embd = t_embd;

        synchronize();

        cross.n_embd = t_embd->ne[0];
        cross.n_enc  = t_embd->ne[1];
        cross.v_embd.resize(cross.n_embd*cross.n_enc);
        memcpy(cross.v_embd.data(), embd.data, ggml_nbytes(t_embd));

        const auto & batch = balloc->get_batch();

        // remember the sequence ids used during the encoding - needed for cross attention later
        cross.seq_ids_enc.resize(n_tokens);
        for (uint32_t i = 0; i < n_tokens; i++) {
            cross.seq_ids_enc[i].clear();

            for (int s = 0; s < batch.n_seq_id[i]; s++) {
                const llama_seq_id seq_id = batch.seq_id[i][s];

                cross.seq_ids_enc[i].insert(seq_id);
            }
        }
    }

    return 0;
}

template<typename T>
static void copy_tensor_async_rows(
    const std::vector<ggml_tensor *> & tensors,
    const buffer_view<T> & dst,
    size_t stride,
    uint32_t row_offset,
    ggml_backend_sched_t sched,
    std::vector<uint32_t> * counts = nullptr) {
    if (!dst.has_data()) {
        return;
    }

    for (size_t i = 0; i < tensors.size(); ++i) {
        auto * tensor = tensors[i];
        if (tensor == nullptr) {
            continue;
        }

        const uint32_t row = row_offset + i;
        const size_t n_elements = ggml_nelements(tensor);
        GGML_ASSERT(ggml_is_contiguous(tensor) && "sampling tensor must be contiguous for async copy");
        GGML_ASSERT(n_elements <= stride);
        GGML_ASSERT((size_t) row * stride + n_elements <= dst.size);

        ggml_backend_t backend = ggml_backend_sched_get_tensor_backend(sched, tensor);
        T * row_ptr = dst.data + (size_t) row * stride;
        ggml_backend_tensor_get_async(backend, tensor, row_ptr, 0, ggml_nbytes(tensor));

        if (counts) {
            GGML_ASSERT(row < counts->size());
            (*counts)[row] = n_elements;
        }
    }
}

static bool needs_raw_logits(const llama_ubatch & ubatch, const std::map<llama_seq_id, llama_sampler *> & samplers) {
    for (uint32_t i = 0; i < ubatch.n_tokens; i++) {
        if (!ubatch.output[i]) {
            continue;
        }

        // Check if the output token has at least one sequence without a backend sampler.
        for (int32_t j = 0; j < ubatch.n_seq_id[i]; ++j) {
            llama_seq_id seq_id = ubatch.seq_id[i][j];
            if (samplers.find(seq_id) == samplers.end()) {
                return true;
            }
        }
    }
    return false; // all sequences use backend sampling
}

// the sequences of a ubatch, each with its first position in it (every sequence of a token holds its cell), or with -1 (the whole
// sequence) if whole, into res
static void llama_ubatch_owners(const llama_ubatch & ubatch, bool whole, std::vector<std::pair<llama_seq_id, llama_pos>> & res) {
    llama_pos pos_min[LLAMA_MAX_SEQ];
    for (int s = 0; s < LLAMA_MAX_SEQ; ++s) {
        pos_min[s] = std::numeric_limits<llama_pos>::max();
    }

    for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
        for (int32_t j = 0; j < ubatch.n_seq_id[i]; ++j) {
            const llama_seq_id seq_id = ubatch.seq_id[i][j];

            pos_min[seq_id] = std::min(pos_min[seq_id], ubatch.pos[i]);
        }
    }

    // the batch refuses the position INT32_MAX (llama_batch_allocr::init), so it means "none" here
    res.clear();
    for (int s = 0; s < LLAMA_MAX_SEQ; ++s) {
        if (pos_min[s] != std::numeric_limits<llama_pos>::max()) {
            res.emplace_back(s, whole ? -1 : pos_min[s]);
        }
    }
}

// A memory that refuses the trim (a recurrent state cannot go back into its last ubatch) loses the sequence as a whole; decode passes
// (s, -1) at once for a memory with a recurrent state with layers (see decode). Memories that take the trim keep the ubatches before it.
bool llama_context::fail_owners(const std::vector<std::pair<llama_seq_id, llama_pos>> & owners) noexcept {
    llama_seq_id s_failed = -1;
    for (const auto & [s, p0] : owners) {
        if (!memory) {
            break;
        }

        // every log and every removal in a try of its own: a log callback that throws skips no removal
        bool done  = false;
        bool threw = false;

        if (p0 >= 0) {
            try {
                LLAMA_LOG_WARN("%s: removing memory module entries for seq_id = %d, pos = [%d, +inf)\n", __func__, s, p0);
            } catch (...) {
            }

            try {
                done = memory->seq_rm(s, p0, -1);
            } catch (...) {
                threw = true;
            }

            if (!done && !threw) {
                try {
                    LLAMA_LOG_WARN("%s: the memory cannot remove only pos >= %d of seq_id = %d, removing the whole sequence\n", __func__, p0, s);
                } catch (...) {
                }
            }
        } else {
            try {
                LLAMA_LOG_WARN("%s: removing the whole sequence seq_id = %d\n", __func__, s);
            } catch (...) {
            }
        }

        // after a removal that threw, the state of the sequence is not known: no second removal, the context goes unusable
        if (!done && !threw) {
            try {
                done = memory->seq_rm(s, -1, -1);
            } catch (...) {
            }
        }

        if (!done && s_failed < 0) {
            s_failed = s;
        }
    }

    if (s_failed >= 0) {
        // for good and without an allocation: a later cleanup that removes every owner does not clear it
        poisoned = true;

        try {
            LLAMA_LOG_ERROR("%s: seq_id %d of a failed call could not be removed from the memory: the context is unusable\n", __func__, s_failed);
        } catch (...) {
        }
    }

    return usable();
}

const char * llama_context::unusable_reason() const noexcept {
    return poisoned ? "a sequence of a failed call could not be removed from the memory" : "";
}

void llama_context::log_unusable(const char * func) const noexcept {
    try {
        LLAMA_LOG_ERROR("%s: the context is unusable: %s\n", func, unusable_reason());
    } catch (...) {
    }
}

// qwen4exp: the owners of a call (the sequences of its batch) and the counts of the score checks are taken before anything of the call
// runs. After every exit of the call (the end, an error return or an abort after some ubatches computed, an exception) the counts are
// read again once the call's work is done; a visible non-finite indexer score fails a call that handed a graph to the scheduler: none
// of its results are used, and its sequences leave the memory as a whole, since any ubatch of the call may have written state from that
// score (src/llama-score-checks.h). They leave through fail_owners, the cleanup of every failed decode: a removal that fails or throws
// makes the context unusable with its latch, and the context then refuses decode, encode and the state functions.
int llama_context::decode(const llama_batch_ext & batch_inp) {
    if (!usable()) {
        log_unusable(__func__);
        return -3;
    }

    if (!score_check_on || score_checks.empty()) {
        return decode_impl(batch_inp);
    }

    const char * func = __func__;

    // the owners of the call, each as a whole sequence (s, -1); made before the call, so its cleanup allocates nothing
    std::array<bool, LLAMA_MAX_SEQ> seen = {};
    std::vector<std::pair<llama_seq_id, llama_pos>> owners;
    for (const auto & tok : batch_inp.tokens) {
        for (const llama_seq_id s : tok.seq_ids) {
            if (s >= 0 && s < LLAMA_MAX_SEQ && !seen[s]) {
                seen[s] = true;
                owners.emplace_back(s, -1);
            }
        }
    }

    // a failed call removes its owners (also when an exception goes on to the caller) and has no valid output; do not consume it.
    // n_outputs is set to 0, but a getter can still return null, data of an earlier call or data that the failed call wrote
    return llama_fault_checked_call(score_checks,
        [&]() { return decode_impl(batch_inp); },
        [&]() { synchronize(); },
        [&]() noexcept { n_outputs = 0; return fail_owners(owners); },
        [&](const std::string & msg) { LLAMA_LOG_ERROR("%s: %s\n", func, msg.c_str()); });
}

int llama_context::decode_impl(const llama_batch_ext & batch_inp) {
    kperf_model_scope kperf_scope(llm_arch_name(model.arch));

    if (!memory) {
        LLAMA_LOG_DEBUG("%s: cannot decode batches with this context (calling encode() instead)\n", __func__);
        return encode(batch_inp);
    }

    if (batch_inp.tokens.empty()) {
        LLAMA_LOG_ERROR("%s: n_tokens == 0\n", __func__);
        return -1;
    }

    if (batch_inp.n_embd > 0 && batch_inp.n_embd != batch_inp.n_embd_inp) {
        LLAMA_LOG_ERROR("%s: embd row width %zu does not match the decoder input %zu\n",
                __func__, batch_inp.n_embd, batch_inp.n_embd_inp);
        return -1;
    }

    const bool has_embd_row = !batch_inp.tokens.empty() && batch_inp.tokens[0].embd_row >= 0;
    if (has_embd_row && !supports_embd_row()) {
        LLAMA_LOG_ERROR("%s: this context cannot read embd rows (needs a DFlash/DSpark decoder and a layer input device buffer in ctx_other)\n", __func__);
        return -1;
    }

    const bool has_state_row = !batch_inp.tokens.empty() && batch_inp.tokens[0].state_row >= 0;
    if (has_state_row && !supports_state_row()) {
        LLAMA_LOG_ERROR("%s: this context cannot read state rows (needs an MTP context and an h_nextn device buffer in ctx_state_src)\n", __func__);
        return -1;
    }

    const auto & vocab   = model.vocab;
    const auto & hparams = model.hparams;

    const int64_t n_vocab = vocab.n_tokens();

    // when computing embeddings, all tokens are output
    const bool output_all   = cparams.embeddings;
    // non-causal attention needs the whole sequence in one ubatch
    const bool embd_all     = output_all || !cparams.causal_attn;
    const bool has_samplers = !sampling.samplers.empty();

    const uint32_t n_seq_max = cparams.kv_unified ? LLAMA_MAX_SEQ : cparams.n_seq_max;

    // TODO: avoid this workaround in the future
    // embedding contexts output every token even when no token is explicitly marked as output
    if (has_samplers) {
        std::vector<int32_t> seq_output_count(n_seq_max, 0);

        for (const auto & tok : batch_inp.tokens) {
            if (!output_all && !tok.output) {
                continue;
            }

            for (auto seq_id : tok.seq_ids) {
                if (seq_id < 0 || (uint32_t) seq_id >= n_seq_max) {
                    continue;
                }

                seq_output_count[seq_id]++;
                auto sampler = sampling.samplers.find(seq_id);
                if (sampler != sampling.samplers.end() &&
                        seq_output_count[seq_id] > (int32_t) cparams.n_outputs_max_per_seq) {
                    LLAMA_LOG_ERROR("%s: backend sampling supports at most %u outputs per sequence "
                            "(seq_id %d had %d)\n", __func__, cparams.n_outputs_max_per_seq,
                            seq_id, seq_output_count[seq_id]);
                    return -1;
                }
            }
        }
    }

    // qwen4exp: a token belongs to one sequence (the PLE n-gram input reads the tokens before it in one sequence); under sched_invariant
    // also the positions of a sequence rise within the call (the pooled keys of the indexer break a position tie by cell). A refused
    // call returns before any memory or state change (the allocator's own scratch is reset)
    const bool one_owner  = model.arch == LLM_ARCH_QWEN4EXP;
    const bool rising_pos = cparams.sched_invariant && model.arch == LLM_ARCH_QWEN4EXP;
    if (!balloc->init(batch_inp, vocab, output_all, cparams.ubatch_one_seq, one_owner, rising_pos)) {
        LLAMA_LOG_ERROR("%s: failed to initialize batch\n", __func__);
        return -1;
    }

    if (const char * why = memory->batch_refusal(balloc->get_batch())) {
        LLAMA_LOG_ERROR("%s: the memory refuses the batch: %s\n", __func__, why);
        return -1;
    }

    const uint32_t n_tokens_all  = balloc->get_n_tokens();
    const uint32_t n_outputs_all = balloc->get_n_outputs();

    if (output_all) {
        // require that all tokens are output
        if (n_outputs_all != n_tokens_all) {
            LLAMA_LOG_ERROR("%s: pooled embedding requires that all tokens are output (n_outputs_all = %d, n_tokens_all = %d)\n",
                    __func__, n_outputs_all, n_tokens_all);
            return -1;
        }
    }

    GGML_ASSERT(n_tokens_all <= cparams.n_batch);

    GGML_ASSERT((cparams.causal_attn || cparams.n_ubatch >= n_tokens_all) && "non-causal attention requires n_ubatch >= n_tokens");

    // TODO: this clear of the buffer can easily be forgotten - need something better
    // sync first so any in-flight async copies into embd_seq complete before it is freed
    if (!embd_seq.empty()) {
        synchronize();
    }
    embd_seq.clear();

    if (t_compute_start_us == 0) {
        t_compute_start_us = ggml_time_us();
    }
    n_queued_tokens += n_tokens_all;

    output_swaps.clear();
    embd_batch_idxs.clear();

    sched_reserve();

    bool did_optimize = false;

    // handle any pending shifts/copies
    memory_update(false);

    // qwen35moe.gdn_replay: a cell that seq_cp() shared holds its state in the row of slot 0 before a graph reads it
    if (llama_memory_recurrent * mr = rs_mem(); mr && mr->rs_fix) {
        if (!rs_replay_resolve(-1, true)) {
            return -3;
        }
    }

    // a recurrent state with layers keeps no state from before its last ubatch, and a failed graph may have written a part of it; a
    // short ubatch whose (M-RoPE) positions repeat could still be rolled back by position: the owners of a failed ubatch go as a whole
    const llama_memory_recurrent * mr_fail = rs_mem();
    const bool fail_whole = mr_fail != nullptr && mr_fail->has_layers();

    llama_memory_context_ptr mctx;

    // Keep the caller's logical split unless the entire prompt call can be paired.
    uint32_t limit;
    while (true) {
        // A retry after cache optimization can have a different placement.
        limit = cparams.sched_piece && !can_pair_prompt(batch_inp) ? cparams.sched_piece : cparams.n_ubatch;
        mctx = memory->init_batch(*balloc, limit, embd_all);
        if (!mctx) {
            return -2;
        }

        switch (mctx->get_status()) {
            case LLAMA_MEMORY_STATUS_SUCCESS:
                {
                } break;
            case LLAMA_MEMORY_STATUS_NO_UPDATE:
                {
                    LLAMA_LOG_ERROR("%s: unexpected memory context status: %d\n", __func__, mctx->get_status());

                    return -2;
                }
            case LLAMA_MEMORY_STATUS_FAILED_PREPARE:
                {
                    if (!did_optimize) {
                        did_optimize = true;

                        if (memory_update(true)) {
                            LLAMA_LOG_DEBUG("%s: retrying batch size %d after cache optimization\n", __func__, balloc->get_n_tokens());

                            continue;
                        }
                    }

                    LLAMA_LOG_WARN("%s: failed to find a memory slot for batch of size %d\n", __func__, balloc->get_n_tokens());

                    return 1;
                }
            case LLAMA_MEMORY_STATUS_FAILED_COMPUTE:
                {
                    LLAMA_LOG_ERROR("%s: compute failed while preparing batch of size %d\n", __func__, balloc->get_n_tokens());

                    return -2;
                }
        }

        break;
    }

    // reserve output buffer
    if (output_reserve(n_outputs_all) < n_outputs_all) {
        LLAMA_LOG_ERROR("%s: could not reserve space for batch with %d outputs\n", __func__, n_outputs_all);
        return -2;
    };

    // start a new sampling transaction for this logical batch
    for (const auto & entry : sampling.samplers) {
        llama_sampler_backend_begin(entry.second);
    }

    int64_t n_outputs_prev = 0;
    int64_t n_tokens_prev  = 0;

    // ordering for the layer input device buffer
    llama_context * inject_src     = has_embd_row ? cparams.ctx_other : nullptr;
    ggml_backend_t  inject_backend = nullptr;
    if (inject_src) {
        inject_backend = inject_src->ev_layer_inp_written ? backend_from_dev(inject_src->layer_inp_dev_dev) : nullptr;
        if (inject_backend) {
            // wait on the host: a device-side wait would stall our queue for the whole target batch,
            // which trips the Metal command buffer timeout on long prompts
            ggml_backend_event_synchronize(inject_src->ev_layer_inp_written.get());
        } else {
            inject_src->synchronize();
        }
    }
    if (layer_inp_dev && ev_layer_inp_read && ev_layer_inp_read_recorded) {
        // do not overwrite rows the reader has not consumed yet
        ggml_backend_event_wait(layer_inp_backend, ev_layer_inp_read.get());
    }

    // ordering for the h_nextn device buffer, as for the layer input buffer
    llama_context * state_src     = has_state_row ? cparams.ctx_state_src : nullptr;
    ggml_backend_t  state_backend = nullptr;
    if (state_src) {
        state_backend = backend_from_dev(state_src->h_nextn_dev_dev);
        if (state_src->ev_h_nextn_written_recorded) {
            ggml_backend_event_synchronize(state_src->ev_h_nextn_written.get());
        } else {
            state_src->synchronize();
        }
    }
    const bool write_h_nextn = cparams.embeddings_nextn_dev && h_nextn_dev != nullptr;
    if (write_h_nextn && ev_h_nextn_read_recorded) {
        ggml_backend_event_wait(h_nextn_backend, ev_h_nextn_read.get());
    }

    do {
        const auto & ubatch = mctx->get_ubatch();

        // count the outputs in this ubatch
        {
            int32_t n_outputs_new = 0;

            if (n_outputs_all == n_tokens_all) {
                n_outputs_new = ubatch.n_tokens;
            } else {
                for (uint32_t i = 0; i < ubatch.n_tokens; i++) {
                    n_outputs_new += (int32_t) (ubatch.output[i] != 0);
                }
            }

            // needs to happen before the graph is built
            n_outputs = n_outputs_new;
        }

        if (cparams.sched_piece && ubatch.n_tokens > cparams.sched_piece) {
            GGML_ASSERT(ubatch.n_tokens == batch_inp.tokens.size() && limit == 2*cparams.sched_piece &&
                        ggml_qwen4_pair_width(cparams.sched_piece, ubatch.n_tokens) && ubatch.n_seqs_unq == 1 &&
                        (n_outputs == 0 || (n_outputs == 1 && ubatch.output[ubatch.n_tokens - 1])));
        }
        ggml_status status;

        // the owners of the ubatch, before process_ubatch places it in the memory
        llama_ubatch_owners(ubatch, fail_whole, ubatch_owners);

        llm_graph_result * res = nullptr;
        if (abort_poll_ubatch && abort_callback(abort_callback_data)) {
            // the abort callback before the ubatch (a backend of this context does not poll it): the aborted path below
            status = GGML_STATUS_ABORTED;
        } else {
            try {
                res = process_ubatch(ubatch, ctx_type_to_graph_type(cparams.ctx_type), mctx.get(), status);
            } catch (...) {
                // an exception from process_ubatch (apply, the graph build, an eval callback, the compute) leaves the ubatch as a failure
                // does; the caller gets the original exception. Not covered: the rest of decode (outputs, samplers) after a ubatch computed
                fail_owners(ubatch_owners);
                throw;
            }
        }

        // a graph that the reserve does not hold grows a compute buffer: name its ubatch
        if (res && !model.no_alloc()) {
            for (size_t i = 0; i < backend_ptrs.size(); ++i) {
                const size_t size = ggml_backend_sched_get_buffer_size(sched.get(), backend_ptrs[i]);
                if (size > backend_buf_seen[i]) {
                    LLAMA_LOG_WARN("%s: %s compute buffer grew from %.2f MiB to %.2f MiB at a ubatch of %u tokens (%u sequences, %d outputs%s)\n",
                            __func__, ggml_backend_buft_name(backend_buft[i]), backend_buf_seen[i]/1024.0/1024.0, size/1024.0/1024.0,
                            ubatch.n_tokens, ubatch.n_seqs_unq, n_outputs,
                            ubatch.data && !ubatch.data->embd_state_row.empty() ? ", h rows of the target" : "");
                    backend_buf_seen[i] = size;
                }
            }
        }

        if (!res) {
            // the last ubatch failed or was aborted: its owners leave the memory from its positions on; a memory that keeps cells of
            // it makes the call (and every later one) fail with -3, whatever the status of the ubatch
            if (!fail_owners(ubatch_owners)) {
                return -3;
            }

            switch (status) {
                case GGML_STATUS_ABORTED:      return  2;
                case GGML_STATUS_ALLOC_FAILED: return -2;
                case GGML_STATUS_FAILED:       return -3;
                case GGML_STATUS_SUCCESS:      GGML_ABORT("should not happen");
            }
        }

        // plot the computation graph in dot format (for debugging purposes)
        //if (n_past%100 == 0) {
        //    ggml_graph_dump_dot(gf, NULL, "llama.dot");
        //}

        auto * t_logits  = res->get_logits();
        auto * t_embd    = cparams.embeddings       ? res->get_embd()     : nullptr;
        auto * t_h_nextn = cparams.embeddings_nextn ? res->get_h_nextn()  : nullptr;

        if (t_embd && res->get_embd_pooled()) {
            t_embd = res->get_embd_pooled();
        }

        // extract logits
        if (logits.data && t_logits && n_outputs > 0 && needs_raw_logits(ubatch, sampling.samplers)) {
            ggml_backend_t backend_res = ggml_backend_sched_get_tensor_backend(sched.get(), t_logits);
            GGML_ASSERT(backend_res != nullptr);
            GGML_ASSERT(logits.data != nullptr);

            float * logits_out = logits.data + n_outputs_prev*n_vocab;

            if (n_outputs) {
                GGML_ASSERT( n_outputs_prev + n_outputs <= n_outputs_all);
                GGML_ASSERT((n_outputs_prev + n_outputs)*n_vocab <= (int64_t) logits.size);
                ggml_backend_tensor_get_async(backend_res, t_logits, logits_out, 0, n_outputs*n_vocab*sizeof(float));
            }
        }

        // extract embeddings
        if (embd.data && t_embd && n_outputs > 0) {
            ggml_backend_t backend_embd = ggml_backend_sched_get_tensor_backend(sched.get(), t_embd);
            GGML_ASSERT(backend_embd != nullptr);

            switch (cparams.pooling_type) {
                case LLAMA_POOLING_TYPE_NONE:
                    {
                        // extract token embeddings
                        GGML_ASSERT(embd.data != nullptr);
                        const uint32_t n_embd_out = hparams.n_embd_out();
                        float * embd_out = embd.data + n_outputs_prev*n_embd_out;

                        if (n_outputs) {
                            GGML_ASSERT( n_outputs_prev + n_outputs <= n_outputs_all);
                            GGML_ASSERT((n_outputs_prev + n_outputs)*n_embd_out <= (int64_t) embd.size);
                            ggml_backend_tensor_get_async(backend_embd, t_embd, embd_out, 0, n_outputs*n_embd_out*sizeof(float));
                        }
                    } break;
                case LLAMA_POOLING_TYPE_MEAN:
                case LLAMA_POOLING_TYPE_CLS:
                case LLAMA_POOLING_TYPE_LAST:
                    {
                        // extract sequence embeddings (cleared before processing each batch)
                        auto & embd_seq_out = embd_seq;

                        // use n_embd_out (not n_embd_inp) - the pooled embedding has the model's
                        // output dimension, which differs from input dimension for deepstack models (e.g. qwen3vl)
                        const uint32_t n_embd_out = hparams.n_embd_out();

                        for (uint32_t s = 0; s < ubatch.n_seqs_unq; ++s) {
                            const llama_seq_id seq_id  = ubatch.seq_id_unq[s];
                            const int32_t      seq_idx = ubatch.seq_idx[seq_id];

                            embd_seq_out[seq_id].resize(n_embd_out);
                            ggml_backend_tensor_get_async(backend_embd, t_embd, embd_seq_out[seq_id].data(), (n_embd_out*seq_idx)*sizeof(float), n_embd_out*sizeof(float));
                        }
                    } break;
                case LLAMA_POOLING_TYPE_RANK:
                    {
                        // extract the rerank score - n_cls_out floats per sequence
                        auto & embd_seq_out = embd_seq;

                        const uint32_t n_cls_out = hparams.n_cls_out;

                        for (uint32_t s = 0; s < ubatch.n_seqs_unq; ++s) {
                            const llama_seq_id seq_id  = ubatch.seq_id_unq[s];
                            const int32_t      seq_idx = ubatch.seq_idx[seq_id];

                            embd_seq_out[seq_id].resize(n_cls_out);
                            ggml_backend_tensor_get_async(backend_embd, t_embd, embd_seq_out[seq_id].data(), (n_cls_out*seq_idx)*sizeof(float), n_cls_out*sizeof(float));
                        }
                    } break;
                case LLAMA_POOLING_TYPE_UNSPECIFIED:
                    {
                        GGML_ABORT("unknown pooling type");
                    }
            }
        }

        // [TAG_EXTRACT_TARGET_EMBEDDINGS]
        bool extract_all_idxs = extract_layer_inputs(res, n_tokens_prev, ubatch.n_tokens);

        // extract nextn embeddings before
        // only meaningful in LLAMA_POOLING_TYPE_NONE (per-token); other pooling modes are ignored.
        {
            const bool masked    = cparams.embeddings_nextn_masked;
            const int64_t n_rows = masked ? n_outputs       : (int64_t) ubatch.n_tokens;
            const int64_t offset = masked ? n_outputs_prev  : n_tokens_prev;

            // the device buffer replaces the host extraction, see build_h_nextn_dev()
            if (embd_nextn.data && t_h_nextn && n_rows > 0 && cparams.pooling_type == LLAMA_POOLING_TYPE_NONE && !write_h_nextn) {
                ggml_backend_t backend_h = ggml_backend_sched_get_tensor_backend(sched.get(), t_h_nextn);
                GGML_ASSERT(backend_h != nullptr);

                const uint32_t n_embd  = hparams.n_embd_out();
                float * embd_nextn_out = embd_nextn.data + offset*n_embd;

                GGML_ASSERT((offset + n_rows)*n_embd <= (int64_t) embd_nextn.size);
                ggml_backend_tensor_get_async(backend_h, t_h_nextn, embd_nextn_out, 0, n_rows*n_embd*sizeof(float));
                extract_all_idxs = extract_all_idxs || !masked;
            }
        }

        if (extract_all_idxs) {
            GGML_ASSERT(ubatch.data && ubatch.data->batch_idxs.size() == ubatch.n_tokens);
            GGML_ASSERT(embd_batch_idxs.size() == (size_t) n_tokens_prev);
            const auto & batch_idxs = ubatch.data->batch_idxs;
            embd_batch_idxs.insert(embd_batch_idxs.end(), batch_idxs.begin(), batch_idxs.end());
        }

        if (has_samplers) {
            const auto stride = n_vocab;

            // async copy the sampling data from the backend to the host
            copy_tensor_async_rows(res->t_sampled,        sampling.sampled,    1,      n_outputs_prev, sched.get());
            copy_tensor_async_rows(res->t_sampled_logits, sampling.logits,     stride, n_outputs_prev, sched.get(), &sampling.logits_count);
            copy_tensor_async_rows(res->t_sampled_probs,  sampling.probs,      stride, n_outputs_prev, sched.get(), &sampling.probs_count);
            copy_tensor_async_rows(res->t_candidates,     sampling.candidates, stride, n_outputs_prev, sched.get(), &sampling.candidates_count);
        }

        n_outputs_prev += n_outputs;
        n_tokens_prev  += ubatch.n_tokens;
    } while (mctx->next());

    if (layer_inp_dev && ev_layer_inp_written) {
        ggml_backend_event_record(ev_layer_inp_written.get(), layer_inp_backend);
    }
    if (write_h_nextn) {
        ggml_backend_event_record(ev_h_nextn_written.get(), h_nextn_backend);
        ev_h_nextn_written_recorded = true;
    }
    if (state_src) {
        if (state_backend) {
            ggml_backend_event_record(state_src->ev_h_nextn_read.get(), state_backend);
            state_src->ev_h_nextn_read_recorded = true;
        } else {
            synchronize();
        }
    }
    if (inject_src) {
        if (inject_backend) {
            ggml_backend_event_record(inject_src->ev_layer_inp_read.get(), inject_backend);
            inject_src->ev_layer_inp_read_recorded = true;
        } else {
            synchronize();
        }
    }

    // set to total number of outputs in the batch, for use in llama_get_logits_ith
    n_outputs = n_outputs_all;

    // set output mappings
    if (n_outputs > 0) {
        bool sorted_output = true;

        auto & out_ids = balloc->get_out_ids();

        GGML_ASSERT(out_ids.size() == (size_t) n_outputs);

        for (int64_t i = 0; i < n_outputs; ++i) {
            int64_t out_id = out_ids[i];
            output_ids[out_id] = i;
            if (out_id != i) {
                sorted_output = false;
            }
        }

        // make the outputs have the same order they had in the user-provided batch
        // note: this is mostly relevant for recurrent models atm
        if (!sorted_output && n_outputs > 1) {
            GGML_ASSERT((size_t) n_outputs == out_ids.size());

            // TODO: is there something more efficient which also minimizes swaps?
            // selection sort, to minimize swaps (from https://en.wikipedia.org/wiki/Selection_sort)
            for (uint32_t i = 0; i < n_outputs - 1; ++i) {
                uint32_t j_min = i;
                for (uint32_t j = i + 1; j < n_outputs; ++j) {
                    if (out_ids[j] < out_ids[j_min]) {
                        j_min = j;
                    }
                }
                if (j_min == i) {
                    continue;
                }
                std::swap(out_ids[i], out_ids[j_min]);

                // remember the swaps and apply them lazily upon logits/embeddings access
                output_swaps.push_back({ i, j_min });
            }

            std::fill(output_ids.begin(), output_ids.end(), -1);

            for (uint32_t i = 0; i < n_outputs; ++i) {
                output_ids[out_ids[i]] = i;
            }
        }
    }

    // wait for the computation to finish (automatically done when obtaining the model output)
    //synchronize();

    return 0;
}

//
// output
//

uint32_t llama_context::output_reserve(int32_t n_outputs) {
    const auto & hparams = model.hparams;
    const auto & vocab   = model.vocab;

    const int64_t n_outputs_max = std::max<int64_t>(n_outputs, n_seq_max());

    const auto n_batch    = cparams.n_batch;
    const auto n_vocab    = vocab.n_tokens();
    const auto n_embd     = hparams.n_embd;
    const auto n_embd_out = hparams.n_embd_out();

    bool has_logits     = !cparams.embeddings || graph_has_logits;
    bool has_embd       = cparams.embeddings;
    bool has_embd_nextn = cparams.embeddings_nextn;

    // TODO: hacky enc-dec support
    if (model.arch == LLM_ARCH_T5) {
        has_logits = true;
        has_embd   = true;
    }

    size_t backend_float_count = 0;
    size_t backend_token_count = 0;
    size_t embd_layer_inp_float_count = 0;

    logits.size     = has_logits     ? n_vocab*n_outputs_max     : 0;
    embd.size       = has_embd       ? n_embd_out*n_outputs_max  : 0;
    embd_nextn.size = has_embd_nextn ? n_embd_out*n_outputs_max  : 0;

    if (has_embd_nextn && !cparams.embeddings_nextn_masked) {
        // unmasked: nextn row exists for every token in the batch, not just
        // those flagged via batch.logits[i] -> size by token count instead.
        embd_nextn.size = (size_t) n_embd_out * n_batch;
    }

    for (bool enabled : cparams.embeddings_layer_inp) {
        if (enabled && !cparams.embeddings_layer_inp_dev) {
            embd_layer_inp_float_count += (size_t) n_embd * n_batch;
        }
    }

    // Allocate backend sampling output buffers if there are backend samplers configured.
    const bool has_sampling = !sampling.samplers.empty();
    if (has_sampling) {
        backend_float_count = 2 * n_vocab * n_outputs_max;      // logits + probs
        backend_token_count = (1 + n_vocab) * n_outputs_max;    // sampled + candidates
    }

    if (output_ids.empty()) {
        // init, never resized afterwards
        output_ids.resize(n_batch);
    }

    const size_t prev_size = buf_output ? ggml_backend_buffer_get_size(buf_output.get()) : 0;
    const size_t new_size  =
        (logits.size + embd.size + embd_nextn.size + embd_layer_inp_float_count + backend_float_count) * sizeof(float) +
        (                                                                         backend_token_count) * sizeof(llama_token);

    // alloc only when more than the current capacity is required
    // TODO: also consider shrinking the buffer
    if (!buf_output || prev_size < new_size) {
        if (buf_output) {
#ifndef NDEBUG
            // This doesn't happen often, but may be annoying in some cases (like the HellaSwag benchmark)
            LLAMA_LOG_DEBUG("%s: reallocating output buffer from size %.02f MiB to %.02f MiB\n", __func__, prev_size / 1024.0 / 1024.0, new_size / 1024.0 / 1024.0);
#endif
            synchronize();

            // TODO: not needed?
            buf_output = nullptr;
            logits.data = nullptr;
            embd.data = nullptr;
            embd_nextn.data = nullptr;
            for (auto & layer_inp : embd_layer_inp) {
                layer_inp = {nullptr, 0};
            }
        }

        auto * buft = ggml_backend_cpu_buffer_type();
        // try to use the host buffer of the device where the output tensor is allocated for faster transfer to system memory
        auto * output_dev = model.dev_output();
        auto * output_dev_host_buft = output_dev ? ggml_backend_dev_host_buffer_type(output_dev) : nullptr;
        if (output_dev_host_buft) {
            buft = output_dev_host_buft;
        }
        buf_output.reset(ggml_backend_buft_alloc_buffer(buft, new_size));
        if (buf_output == nullptr) {
            LLAMA_LOG_ERROR("%s: failed to allocate output buffer of size %.2f MiB\n", __func__, new_size / (1024.0 * 1024.0));
            return 0;
        }
        ggml_backend_buffer_clear(buf_output.get(), 0);
    }

    float * output_base = (float *) ggml_backend_buffer_get_base(buf_output.get());

    size_t offset = 0;
    uint8_t * base = (uint8_t *) output_base;

    logits = has_logits ? buffer_view<float>{output_base, logits.size} : buffer_view<float>{nullptr, 0};
    offset += logits.size * sizeof(float);

    embd = has_embd ? buffer_view<float>{(float *) (base + offset), embd.size} : buffer_view<float>{nullptr, 0};
    offset += embd.size * sizeof(float);

    embd_nextn = has_embd_nextn ? buffer_view<float>{(float *) (base + offset), embd_nextn.size} : buffer_view<float>{nullptr, 0};
    offset += embd_nextn.size * sizeof(float);

    for (uint32_t il = 0; il < embd_layer_inp.size(); ++il) {
        if (cparams.embeddings_layer_inp[il] && !cparams.embeddings_layer_inp_dev) {
            embd_layer_inp[il] = buffer_view<float>{(float *) (base + offset), (size_t) n_embd * n_batch};
            offset += embd_layer_inp[il].size * sizeof(float);
        } else {
            embd_layer_inp[il] = buffer_view<float>{nullptr, 0};
        }
    }

    if (has_sampling) {
        sampling.logits = {(float *) (base + offset), (size_t)(n_vocab*n_outputs_max)};
        offset += sampling.logits.size * sizeof(float);

        sampling.probs = {(float *) (base + offset), (size_t)(n_vocab*n_outputs_max)};
        offset += sampling.probs.size * sizeof(float);

        sampling.sampled = {(llama_token *) (base + offset), (size_t)n_outputs_max};
        offset += sampling.sampled.size * sizeof(llama_token);

        sampling.candidates = {(llama_token *) (base + offset), (size_t)(n_vocab*n_outputs_max)};
        offset += sampling.candidates.size * sizeof(llama_token);

        // The count vectors keep track of the actual number of logits/probs/candidates
        // copied from the backend for each output row.

        sampling.logits_count.resize(n_outputs_max);
        sampling.probs_count.resize(n_outputs_max);
        sampling.candidates_count.resize(n_outputs_max);

        std::fill(sampling.logits_count.begin(),     sampling.logits_count.end(),     0);
        std::fill(sampling.probs_count.begin(),      sampling.probs_count.end(),      0);
        std::fill(sampling.candidates_count.begin(), sampling.candidates_count.end(), 0);

        std::fill_n(sampling.sampled.data, sampling.sampled.size, LLAMA_TOKEN_NULL);
    } else {
        sampling.logits     = {nullptr, 0};
        sampling.probs      = {nullptr, 0};
        sampling.sampled    = {nullptr, 0};
        sampling.candidates = {nullptr, 0};

        sampling.logits_count.clear();
        sampling.probs_count.clear();
        sampling.candidates_count.clear();
    }

    // set all ids as invalid (negative)
    std::fill(output_ids.begin(), output_ids.end(), -1);

    this->n_outputs = 0;

    GGML_ASSERT(n_outputs_max <= cparams.n_outputs_max);

    return n_outputs_max;
}

bool llama_context::extract_layer_inputs(const llm_graph_result * res, size_t token_offset, size_t n_tokens) {
    bool extracted = false;
    if (cparams.embeddings_layer_inp_dev) {
        return extracted;
    }
    for (uint32_t il = 0; il < cparams.embeddings_layer_inp.size(); ++il) {
        if (!cparams.embeddings_layer_inp[il]) {
            continue;
        }
        if (!embd_layer_inp[il].has_data()) {
            GGML_ABORT("output layer input buffer not allocated");
        }
        ggml_tensor * t = res->get_layer_inp((int) il);
        if (!t) {
            GGML_ABORT("layer input tensor not found");
        }

        const size_t nbytes = ggml_nbytes(t);
        const size_t nfloats = nbytes / sizeof(float);
        GGML_ASSERT(n_tokens > 0);
        GGML_ASSERT(nfloats % n_tokens == 0);

        const size_t row_floats = nfloats / n_tokens;
        GGML_ASSERT(row_floats == model.hparams.n_embd);
        const size_t dst_offset = token_offset * row_floats;
        GGML_ASSERT(dst_offset + nfloats <= embd_layer_inp[il].size);

        ggml_backend_t backend = ggml_backend_sched_get_tensor_backend(sched.get(), t);
        GGML_ASSERT(backend != nullptr);
        // Tensor-split backends require a zero source offset.
        ggml_backend_tensor_get_async(backend, t, embd_layer_inp[il].data + dst_offset, 0, nbytes);
        extracted = true;
    }
    return extracted;
}

void llama_context::output_reorder() {
    const uint64_t n_vocab     = model.vocab.n_tokens();
    const uint64_t n_embd      = model.hparams.n_embd;
    const uint64_t n_embd_out  = model.hparams.n_embd_out();

    for (size_t s = 0; s < output_swaps.size(); ++s) {
        const uint64_t i0 = output_swaps[s].i0;
        const uint64_t i1 = output_swaps[s].i1;

        if (logits.size > 0) {
            for (uint64_t k = 0; k < n_vocab; k++) {
                std::swap(logits.data[i0*n_vocab + k], logits.data[i1*n_vocab + k]);
            }
        }

        if (embd.size > 0) {
            for (uint64_t k = 0; k < n_embd_out; k++) {
                std::swap(embd.data[i0*n_embd_out + k], embd.data[i1*n_embd_out + k]);
            }
        }

        if (embd_nextn.size > 0 && cparams.embeddings_nextn_masked) {
            for (uint64_t k = 0; k < n_embd_out; k++) {
                std::swap(embd_nextn.data[i0*n_embd_out + k], embd_nextn.data[i1*n_embd_out + k]);
            }
        }

        if (!sampling.samplers.empty()) {
            assert(sampling.logits.size > 0);
            assert(sampling.probs.size > 0);
            assert(sampling.candidates.size > 0);
            assert(sampling.sampled.size > 0);
            assert(sampling.logits_count.size() > 0);
            assert(sampling.probs_count.size() > 0);
            assert(sampling.candidates_count.size() > 0);

            for (uint64_t k = 0; k < n_vocab; ++k) {
                std::swap(sampling.logits.data[i0*n_vocab + k], sampling.logits.data[i1*n_vocab + k]);
            }

            for (uint64_t k = 0; k < n_vocab; ++k) {
                std::swap(sampling.probs.data[i0*n_vocab + k], sampling.probs.data[i1*n_vocab + k]);
            }

            for (uint64_t k = 0; k < n_vocab; ++k) {
                std::swap(sampling.candidates.data[i0*n_vocab + k], sampling.candidates.data[i1*n_vocab + k]);
            }

            std::swap(sampling.sampled.data[i0],     sampling.sampled.data[i1]);
            std::swap(sampling.logits_count[i0],     sampling.logits_count[i1]);
            std::swap(sampling.probs_count[i0],      sampling.probs_count[i1]);
            std::swap(sampling.candidates_count[i0], sampling.candidates_count[i1]);
        }
    }

    output_swaps.clear();

    // [TAG_EXTRACT_TARGET_EMBEDDINGS]
    // Layer inputs and unmasked NextN embeddings contain all token rows, independent of logits selection.
    for (size_t i = 0; i < embd_batch_idxs.size(); ++i) {
        while (embd_batch_idxs[i] != (int32_t) i) {
            const int32_t j = embd_batch_idxs[i];
            GGML_ASSERT(j >= 0 && (size_t) j < embd_batch_idxs.size());
            if (embd_nextn.has_data() && !cparams.embeddings_nextn_masked) {
                for (size_t k = 0; k < n_embd_out; ++k) {
                    std::swap(embd_nextn.data[i*n_embd_out + k], embd_nextn.data[j*n_embd_out + k]);
                }
            }
            for (auto & layer : embd_layer_inp) {
                if (layer.has_data()) {
                    for (size_t k = 0; k < n_embd; ++k) {
                        std::swap(layer.data[i*n_embd + k], layer.data[j*n_embd + k]);
                    }
                }
            }
            std::swap(embd_batch_idxs[i], embd_batch_idxs[j]);
        }
    }
    embd_batch_idxs.clear();
}

//
// graph
//

void llama_context::print_qsa_tok_routes() noexcept {
    if (cparams.qsa_tok_routes == nullptr || qsa_tok_routes.printed) {
        return;
    }
    qsa_tok_routes.printed = true;
    qsa_tok_routes.drop(); // a staged ubatch that never settled
    // the lines are formed in strings and logged: a failure drops the rest with a line that says so (this runs in the destructor too)
    const char * role = qsa_tok_routes.mtp ? "mtp" : "target";
    try {
        for (const auto & line : qsa_tok_routes.lines()) {
            LLAMA_LOG_INFO("%s\n", line.c_str());
        }
        LLAMA_LOG_INFO("%s\n", qsa_tok_routes.attempt_line().c_str());
        if (qsa_tok_routes.warn_dropped) {
            LLAMA_LOG_WARN("QWEN4_QSA_TOK_DROP ctx=%s what=warn\n", role);
        }
    } catch (...) {
        try {
            LLAMA_LOG_WARN("QWEN4_QSA_TOK_DROP ctx=%s what=lines\n", role);
        } catch (...) {
        }
    }
}

void llama_context::qsa_tok_routes_settle(bool computed) noexcept {
    if (cparams.qsa_tok_routes == nullptr) {
        return;
    }
    if (!computed) {
        qsa_tok_routes.drop();
        return;
    }
    // the counts are whole before anything that can throw; the warning is formed without allocation, a failed log of it is named at
    // the end of the context
    if (qsa_tok_routes.commit()) {
        char warn[256];
        qsa_tok_routes.warn_line(qsa_tok_routes.p_miss, qsa_tok_routes.p_cfg_u, warn, sizeof(warn));
        try {
            LLAMA_LOG_WARN("%s\n", warn);
        } catch (...) {
            qsa_tok_routes.warn_dropped = true;
        }
    }
}

bool llama_context::eval_cb_seen(ggml_tensor * t, bool ask, void * user_data) {
    auto * lctx = static_cast<llama_context *>(user_data);
    const bool res = lctx->cparams.cb_eval(t, ask, lctx->cparams.cb_eval_user_data);
    if (!ask && !res) {
        lctx->eval_cb_cancelled = true;
    }
    return res;
}

void llama_context::sched_set_eval_cb() {
    // qwen4exp (route counters): the callback of the user through eval_cb_seen, which sees a cancel; else the callback as given
    if (cparams.cb_eval != nullptr && cparams.qsa_tok_routes != nullptr) {
        ggml_backend_sched_set_eval_callback(sched.get(), eval_cb_seen, this);
    } else {
        ggml_backend_sched_set_eval_callback(sched.get(), cparams.cb_eval, cparams.cb_eval_user_data);
    }
}

uint32_t llama_context::graph_max_nodes() const {
    uint32_t res = std::max<uint32_t>(1024u, model.graph_nodes_per_tensor()*model.n_tensors());
    res += model.graph_nodes_ctx(cparams);
    for (const auto & lora : model.loras) {
        res += lora->get_n_nodes();
    }

    // the MoE cache adds a lookup to each MoE layer, and a second expert path with a CPU share (up to ~16 tensors per layer),
    // which the per-tensor estimates above do not cover for models with few tensors per layer
    if (cparams.moe_cache_size > 0) {
        res += 32u*model.hparams.n_layer_all;
    }

    // every sampler builds n_outputs_max_per_seq chains, see llm_graph_context::build_sampling
    for (const auto & [seq_id, sampler] : sampling.samplers) {
        res += llama_sampler_backend_n_nodes(sampler) * cparams.n_outputs_max_per_seq;
    }

    if (cparams.training) {
        res *= 4;
    }

    return res;
}

llm_graph_result * llama_context::get_gf_res_reserve() const {
    return static_cast<llm_graph_result *>(gf_res_reserve.get());
}

llm_graph_result * llama_context::get_gf_res_prev() {
    return gf_res_prev[n_outputs > 0].get();
}

void llama_context::gf_cache_forget() {
    mtp_mirror.active = nullptr;
    for (auto & e : gf_cache) {
        e.used = 0;
    }
    gf_res_sampling = nullptr;
}

void llama_context::gf_cache_record(size_t i) {
    auto & e = gf_cache[i];
    ggml_cgraph * gf = gf_res_prev[i]->get_gf();
    const size_t n_nodes = e.nodes.size();
    GGML_ASSERT(n_nodes == (size_t) ggml_graph_n_nodes(gf) && e.src.size() == n_nodes*GGML_MAX_SRC);

    // the backend of every node after the split, by node: the split may have reordered gf->nodes
    e.backend.resize(n_nodes);
    for (size_t k = 0; k < n_nodes; ++k) {
        e.backend[k] = ggml_backend_sched_get_tensor_backend(sched.get(), e.nodes[k]);
    }
    e.n_splits = ggml_backend_sched_get_n_splits(sched.get());

    // the tensors of this graph that the scheduler placed in its compute buffers: every tensor of the arena of the graph (the
    // nodes, the leafs - also the ones that no node reads, e.g. inputs expanded on their own - and the views), so not the tensors
    // of the model or of another context (e.g. the target of a draft context); read now, while these buffers exist (the scheduler
    // frees a buffer when it grows it)
    const ggml_context * ctx = gf_res_prev[i]->get_ctx();
    e.compute.clear();
    for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
        if (t->buffer != nullptr && ggml_backend_buffer_get_usage(t->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
            e.compute.push_back(t);
        }
    }
}

// LLAMA_GRAPH_CACHE_PERMUTE=1 (tests only, see test-graph-cache): before each allocation of a cached graph, its first MUL_MAT
// with a leaf weight that reads the same input as an earlier MUL_MAT moves in front of that one, as a backend graph_optimize may
// reorder the nodes (the CUDA backend moves the shared expert next to the routed experts). The order stays valid: the moved node
// reads only its weight (a leaf) and an input computed before, and no node in between is a view of that input
void llama_context::gf_cache_test_permute(ggml_cgraph * gf) {
    ggml_tensor ** nodes = ggml_graph_nodes(gf);
    const int n_nodes = ggml_graph_n_nodes(gf);
    const auto root = [](const ggml_tensor * t) {
        while (t->view_src != nullptr) {
            t = t->view_src;
        }
        return t;
    };
    for (int j = 1; j < n_nodes; ++j) {
        const ggml_tensor * b = nodes[j];
        if (b->op != GGML_OP_MUL_MAT || b->view_src != nullptr || b->src[0]->op != GGML_OP_NONE) {
            continue;
        }
        for (int i = 0; i < j; ++i) {
            const ggml_tensor * a = nodes[i];
            if (a->op != GGML_OP_MUL_MAT || a->src[1] != b->src[1]) {
                continue;
            }
            bool ok = true;
            for (int k = i; ok && k < j; ++k) {
                ok = nodes[k]->view_src == nullptr || root(nodes[k]) != root(b->src[1]);
            }
            if (ok) {
                LLAMA_LOG_DEBUG("%s: LLAMA_GRAPH_CACHE_PERMUTE: %s moved in front of %s (graph of %d nodes)\n", __func__, b->name, a->name, n_nodes);
                std::rotate(nodes + i, nodes + j, nodes + j + 1);
                return;
            }
            break;
        }
    }
}

// LLAMA_GRAPH_CACHE_FAIL=<n>[,<m>] (tests only, see test-graph-cache and test-speculative-mtp; 0: none): every n-th allocation of a
// cached graph fails, by turns as an allocation that fails (1) and as a graph that splits otherwise (2), so it is built again; the
// m-th allocation of a new graph fails (1), so the decode fails. Each counted allocation logs a line, from which a test finds m
int llama_context::gf_cache_test_fail(const llm_graph_result * res, bool cached) {
    if (!gf_cache_fail.on) {
        return 0;
    }
    int fail = 0;
    uint32_t k = 0;
    if (cached) {
        k = ++gf_cache_fail.n_cached;
        if (gf_cache_fail.n > 0 && k % gf_cache_fail.n == 0) {
            fail = ++gf_cache_fail.n_failed % 2 == 1 ? 1 : 2;
        }
    } else {
        k = ++gf_cache_fail.n_new;
        fail = k == gf_cache_fail.m ? 1 : 0;
    }
    // "samplers": a cached graph that the samplers point into (gf_res_sampling), a new graph that the samplers were applied to
    static const char * what[3] = { "", ": fails, not allocated", ": fails, allocated, splits otherwise" };
    const bool smpl = cached ? res == gf_res_sampling : res->sampling_has_inputs;
    LLAMA_LOG_DEBUG("%s: LLAMA_GRAPH_CACHE_FAIL: %s graph %u%s%s\n", __func__, cached ? "cached" : "new", k, smpl ? " (samplers)" : "", what[fail]);
    return fail;
}

bool llama_context::gf_cache_realloc(size_t i) {
    llm_graph_result * res = gf_res_prev[i].get();
    auto & e = gf_cache[i];
    ggml_cgraph * gf = res->get_gf();
    const size_t n_nodes = e.nodes.size();
    GGML_ASSERT(n_nodes == (size_t) ggml_graph_n_nodes(gf) && e.src.size() == n_nodes*GGML_MAX_SRC && e.backend.size() == n_nodes);

    gf_res_prev_active = nullptr;
    ggml_backend_sched_reset(sched.get());
    sched_set_eval_cb();

    // the compute tensors of the first allocation lose their addresses, the scheduler places them again: another graph may
    // have moved or freed these buffers since (a larger reserve, a buffer that grew), so their buffer is not read here
    for (ggml_tensor * t : e.compute) {
        t->data   = nullptr;
        t->buffer = nullptr;
    }
    // the nodes in the order as built (the last split may have reordered them), their sources as built, and the backends of the
    // first split (also the ones set while the graph was built); the backend reorders the nodes again from this order
    std::copy(e.nodes.begin(), e.nodes.end(), ggml_graph_nodes(gf));
    for (size_t k = 0; k < n_nodes; ++k) {
        std::copy(e.src.begin() + k*GGML_MAX_SRC, e.src.begin() + (k + 1)*GGML_MAX_SRC, e.nodes[k]->src);
    }
    for (size_t k = 0; k < n_nodes; ++k) {
        if (e.backend[k] != nullptr) {
            ggml_backend_sched_set_tensor_backend(sched.get(), e.nodes[k], e.backend[k]);
        }
    }
    if (gf_cache_permute) {
        gf_cache_test_permute(gf);
    }

    // tests only (LLAMA_GRAPH_CACHE_FAIL): 1 - as if the scheduler could not allocate the graph, 2 - as if it split otherwise
    const int fail = gf_cache_test_fail(res, true);
    bool same = fail != 1 && ggml_backend_sched_alloc_graph(sched.get(), gf);
    if (same) {
        same = fail == 0 && ggml_backend_sched_get_n_splits(sched.get()) == e.n_splits;
        for (size_t k = 0; same && k < n_nodes; ++k) {
            same = ggml_backend_sched_get_tensor_backend(sched.get(), e.nodes[k]) == e.backend[k];
        }
        if (!same) {
            static std::atomic<bool> logged { false };
            if (!logged.exchange(true)) {
                LLAMA_LOG_WARN("%s: host.graph_cache: a built graph splits otherwise when allocated again, it is built again\n", __func__);
            }
        }
    }
    if (!same) {
        e.used = 0;
        if (gf_res_sampling == res) {
            gf_res_sampling = nullptr;
        }
        ggml_backend_sched_reset(sched.get());
        return false;
    }

    gf_res_prev_active = res;
    return true;
}

// pack sampler outputs into as few sequences as possible before using sequences without samplers
static void ubatch_prepare_reserve(
              llama_ubatch                            & ubatch,
              uint32_t                                  n_outputs,
        const std::map<llama_seq_id, llama_sampler *> & samplers,
              uint32_t                                  n_outputs_max_per_seq) {
    const uint32_t n_seqs       = ubatch.n_seqs;
    const uint32_t n_seq_tokens = ubatch.n_seq_tokens;

    for (uint32_t s = 0; s < n_seqs; ++s) {
        for (uint32_t t = 0; t < n_seq_tokens; ++t) {
            const uint32_t i = s * n_seq_tokens + t;
            ubatch.n_seq_id[i] = 1;
            ubatch.seq_id[i] = &ubatch.seq_id_unq[s];
        }
    }

    // sequences of this ubatch with a sampler (by their ids: 0 .. n_seqs - 1, or the one sequence of graph_reserve's seq_one)
    std::vector<uint32_t> sampler_seqs;
    std::vector<bool> has_sampler(n_seqs, false);
    for (uint32_t s = 0; s < n_seqs; ++s) {
        if (samplers.count(ubatch.seq_id_unq[s]) > 0) {
            sampler_seqs.push_back(s);
            has_sampler[s] = true;
        }
    }

    uint32_t n_outputs_set = 0;

    const uint32_t n_outputs_per_seq = std::min(n_seq_tokens, n_outputs_max_per_seq);
    for (uint32_t s : sampler_seqs) {
        if (n_outputs_set >= n_outputs) {
            break;
        }

        for (uint32_t t = 0; t < n_outputs_per_seq && n_outputs_set < n_outputs; ++t) {
            ubatch.output[s * n_seq_tokens + t] = true;
            ++n_outputs_set;
        }
    }

    // use sequences without samplers for any remaining outputs
    for (uint32_t t = 0; t < n_seq_tokens && n_outputs_set < n_outputs; ++t) {
        for (uint32_t s = 0; s < n_seqs && n_outputs_set < n_outputs; ++s) {
            if (has_sampler[s]) {
                continue;
            }

            ubatch.output[s * n_seq_tokens + t] = true;
            ++n_outputs_set;
        }
    }
}

ggml_cgraph * llama_context::graph_reserve(
        uint32_t n_tokens, uint32_t n_seqs, uint32_t n_outputs, const llama_memory_context_i * mctx, bool split_only, size_t * sizes,
        llama_seq_id seq_one) {
    kperf_model_scope kperf_scope(llm_arch_name(model.arch));
    LLAMA_LOG_DEBUG("%s: reserving a graph for ubatch with n_tokens = %4u, n_seqs = %2u, n_outputs = %4u\n", __func__, n_tokens, n_seqs, n_outputs);
    GGML_ASSERT(n_outputs >= 1 || model.graph_store_only(cparams));

    if (n_tokens % n_seqs != 0) {
        n_tokens = ((n_tokens + (n_seqs - 1)) / n_seqs) * n_seqs; // round to next multiple of n_seqs
        LLAMA_LOG_DEBUG("%s: making n_tokens a multiple of n_seqs - n_tokens = %u, n_seqs = %u, n_outputs = %u\n", __func__, n_tokens, n_seqs, n_outputs);
    }

    ggml_backend_sched_reset(sched.get());

    // when the scheduler is reset, we cannot reuse old graphs, so we reset the previous graph results
    for (auto & res : gf_res_prev) {
        if (res) { res->reset(); }
    }
    gf_res_prev_active = nullptr;
    gf_cache_forget();

    // store the n_outputs as it is, and restore it afterwards
    // TODO: not sure if needed, might simplify in the future by removing this
    const auto save_n_outputs = this->n_outputs;

    this->n_outputs = n_outputs;

    llama_batch_allocr balloc(model.hparams.n_pos_per_embd());
    llama_ubatch ubatch = balloc.ubatch_reserve(n_tokens/n_seqs, n_seqs);

    // a one-sequence ubatch of the sequence seq_one (a sequence with or without a backend sampler)
    if (seq_one >= 0 && n_seqs == 1 && (uint32_t) seq_one < cparams.n_seq_max) {
        ubatch.seq_idx[ubatch.seq_id_unq[0]] = -1;
        ubatch.seq_id_unq[0] = seq_one;
        ubatch.seq_idx[seq_one] = 0;
    }

    ubatch_prepare_reserve(ubatch, n_outputs, sampling.samplers, cparams.n_outputs_max_per_seq);

    // a context that reads the state rows of its source on the device reads them for tokens without output (the catch-up of an
    // MTP draft, see common_speculative), a graph of another form than the one of a host state input
    if (n_outputs < ubatch.n_tokens && supports_state_row()) {
        ubatch.data->embd_state_row.assign(ubatch.n_tokens, 0);
    }

    auto * res = gf_res_reserve.get();

    const auto gparams = graph_params(res, ubatch, mctx, ctx_type_to_graph_type(cparams.ctx_type));

    res->reset();

    auto * gf = model.build_graph(gparams);

    // check the graph before scheduling: cross-backend copies break the producer chain that the check follows
    if (!hadamard_verified && gf && (!model.hdmd.rot.empty() || !model.hdmd.inv.empty())) {
        llama_verify_hadamard_graph(gf, model.hdmd.rot, model.hdmd.inv, moe_cache.get());
        hadamard_verified = true;
    }

    this->n_input_tensors = llama_graph_n_input_tensors(gf);
    this->n_outputs = save_n_outputs;

    // initialize scheduler with the specified graph
    if (split_only) {
        if (sizes) {
            ggml_backend_sched_reserve_size(sched.get(), gf, sizes);
        } else {
            ggml_backend_sched_split_graph(sched.get(), gf);
        }
    } else if (!ggml_backend_sched_reserve(sched.get(), gf)) {
        GGML_ASSERT(!sizes);
        LLAMA_LOG_ERROR("%s: failed to allocate compute buffers\n", __func__);
        return nullptr;
    }

    return gf;
}

llm_graph_params llama_context::graph_params(
                        llm_graph_result * res,
                      const llama_ubatch & ubatch,
            const llama_memory_context_i * mctx,
                          llm_graph_type   gtype) const {
    ggml_backend_sched_t runner = res == mtp_mirror.result.get() ? mtp_mirror.sched.get() : sched.get();
    return {
        /*.model       =*/ &model,
        /*.cparams     =*/ cparams,
        /*.ubatch      =*/ ubatch,
        /*.gtype       =*/ gtype,
        /*.sched       =*/ runner,
        /*.backend_cpu =*/ backend_cpu,
        /*.cvec        =*/ cvec.get(),
        /*.loras       =*/ loras.get(),
        /*.mctx        =*/ mctx,
        /*.cross       =*/ &cross,
        /*.moe_cache   =*/ moe_cache.get(),
        /*.layer_inp_dev =*/ layer_inp_dev,
        /*.layer_inp_src =*/ supports_embd_row() ? cparams.ctx_other->get_layer_inp_dev() : nullptr,
        /*.h_nextn_dev   =*/ cparams.embeddings_nextn_dev ? h_nextn_dev : nullptr,
        /*.h_nextn_src   =*/ supports_state_row() ? cparams.ctx_state_src->get_h_nextn_dev() : nullptr,
        /*.logits_rows   =*/ logits_rows,
        /*.samplers    =*/ sampling.samplers,
        /*.n_outputs   =*/ n_outputs,
        /*.cb          =*/ graph_get_cb(runner),
        /*.res         =*/ res,
    };
}

void llama_context::sched_graph_realloc(ggml_backend_sched_t sched, ggml_cgraph * gf, bool backend_ids_changed, bool graph_size_changed, void * user_data) {
    auto * lctx = static_cast<llama_context *>(user_data);

    if (llama_dispatch_witness_on()) {
        lctx->n_replans++;
    }

    // reallocating after the backend assignments changed is expected, trace only the unexpected ones
    if (backend_ids_changed) {
        return;
    }

    if (graph_size_changed) {
        lctx->n_reallocs_diff++;
    } else {
        lctx->n_reallocs_same++;
    }

    LLAMA_LOG_INFO("%s: graph reallocation: nodes = %d (changed = %d), splits = %d, n_same = %d, n_diff = %d\n",
            __func__, ggml_graph_n_nodes(gf), graph_size_changed, ggml_backend_sched_get_n_splits(sched),
            lctx->n_reallocs_same, lctx->n_reallocs_diff);
}

ggml_status llama_context::graph_compute(ggml_cgraph * gf, bool batched, ggml_backend_sched_t runner) {
    if (!runner) {
        runner = sched.get();
    }
    kperf_model_scope kperf_scope(llm_arch_name(model.arch));
    int n_threads        = batched ? cparams.n_threads_batch : cparams.n_threads;
    ggml_threadpool_t tp = batched ? threadpool_batch        : threadpool;

    decltype(ggml_threadpool_pause) * pause_fn = nullptr;

    if (backend_cpu != nullptr) {
        auto * reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend_cpu));
        auto * set_threadpool_fn = (decltype(ggml_backend_cpu_set_threadpool) *) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cpu_set_threadpool");
        if (set_threadpool_fn) {
            set_threadpool_fn(backend_cpu, tp);
        }
        pause_fn = (decltype(ggml_threadpool_pause) *) ggml_backend_reg_get_proc_address(reg, "ggml_threadpool_pause");
    }

    // set the number of threads for all the backends
    for (const auto & set_n_threads_fn : set_n_threads_fns) {
        set_n_threads_fn.second(set_n_threads_fn.first, n_threads);
    }

    copy_experts.reset();

    // a decode call counts as computed from here on, also when the scheduler fails part way
    score_checks.submitted();
    auto status = ggml_backend_sched_graph_compute_async(runner, gf);
    if (status != GGML_STATUS_SUCCESS) {
        LLAMA_LOG_ERROR("%s: ggml_backend_sched_graph_compute_async failed with error %d\n", __func__, status);
    }

    // stop polling while the other backends wrap up
    if (tp != nullptr && pause_fn != nullptr && ggml_backend_sched_get_n_splits(runner) > 1) {
        pause_fn(tp);
    }

    // fprintf(stderr, "splits: %d\n", ggml_backend_sched_get_n_splits(sched));

    return status;
}

bool llama_context::sched_copy_experts(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph, void * user_data) {
    auto * lctx = static_cast<llama_context *>(user_data);

    // the slot maps of the MoE cache
    if (lctx->moe_cache && lctx->moe_cache->copy(backend, src, dst, graph)) {
        return true;
    }

    auto & st = lctx->copy_experts;

    // the ids must be computed before the split starts, so only the first node of the split is considered
    if (ggml_graph_n_nodes(graph) == 0) {
        return false;
    }
    const ggml_tensor * node = ggml_graph_node(graph, 0);
    if (node->op != GGML_OP_MUL_MAT_ID || node->src[0] != dst) {
        return false;
    }

    // Later loop passes can select different experts from the same device copy.
    // TODO: copy only the experts needed by each pass (see #32807 and #32809).
    if (lctx->model.arch == LLM_ARCH_INKLING2_LOOP) {
        return false;
    }

    const ggml_tensor * ids = node->src[2];
    if (ggml_nelements(ids) == 0) {
        return true;
    }

    const int64_t n_expert    = src->ne[2];
    const size_t  expert_size = src->nb[2];

    if (ids != st.ids || (int64_t) st.used.size() != n_expert) {
        st.ids_data.resize(ggml_nbytes(ids)/sizeof(int32_t));
        ggml_backend_tensor_get_async(backend, ids, st.ids_data.data(), 0, ggml_nbytes(ids));
        ggml_backend_synchronize(backend);

        st.used.assign(n_expert, false);
        for (int64_t i1 = 0; i1 < ids->ne[1]; i1++) {
            for (int64_t i0 = 0; i0 < ids->ne[0]; i0++) {
                const int32_t id = st.ids_data[i1*ids->nb[1]/sizeof(int32_t) + i0*ids->nb[0]/sizeof(int32_t)];
                GGML_ASSERT(id >= 0 && id < n_expert);
                st.used[id] = true;
            }
        }

        st.ids = ids;
    }

    // group consecutive experts and copy them together
    for (int64_t first = 0; first < n_expert; ) {
        if (!st.used[first]) {
            first++;
            continue;
        }
        int64_t last = first;
        while (last + 1 < n_expert && st.used[last + 1]) {
            last++;
        }

        // the experts in the MoE cache are copied from device memory, the others are uploaded
        int64_t next = first;
        for (int64_t e = first; e <= last && lctx->moe_cache; ) {
            const int64_t n = lctx->moe_cache->copy_experts(backend, src, dst, e, last);
            if (n == 0) {
                e++;
                continue;
            }
            if (next < e) {
                ggml_backend_tensor_set_async(backend, dst, (const uint8_t *) src->data + next*expert_size, next*expert_size, (e - next)*expert_size);
            }
            e   += n;
            next = e;
        }

        // copy a bit extra to ensure there are no NaNs in the padding of the last expert, this is necessary for MMQ in the CUDA backend
        const size_t offset  = next*expert_size;
        const size_t padding = last < n_expert - 1 ? std::min<size_t>(expert_size, 512) : 0;
        const size_t size    = (last + 1 - next)*expert_size + padding;
        if (size > 0) {
            ggml_backend_tensor_set_async(backend, dst, (const uint8_t *) src->data + offset, offset, size);
        }

        first = last + 1;
    }

    return true;
}

llm_graph_cb llama_context::graph_get_cb(ggml_backend_sched_t runner) const {
    return [this, runner](const llama_ubatch & ubatch, ggml_tensor * cur, const char * name, int il) {
        if (il >= 0) {
            ggml_format_name(cur, "%s-%d", name, il);
        } else {
            ggml_set_name(cur, name);
        }

        // - norm may be automatically assigned to the backend of the previous layer, increasing data transfer between backends
        // - force the last op of the layer on the specified backend to avoid running it on the backend of the next layer due to scheduling
        // FIXME: fix in ggml_backend_sched
        const bool full_offload = model.n_gpu_layers() > model.hparams.n_layer_all;
        if (ubatch.n_tokens < 32 || full_offload) {
            if (il != -1 && (strcmp(name, "norm") == 0 || strcmp(name, "l_last") == 0)) {
                const auto & dev_layer = model.dev_layer(il);
                for (const auto & backend : backends) {
                    if (ggml_backend_get_device(backend.get()) == dev_layer) {
                        if (ggml_backend_supports_op(backend.get(), cur)) {
                            ggml_backend_sched_set_tensor_backend(runner, cur, backend.get());
                        }
                    }
                }
            }
        }
    };
}

//
// state save/load
//

class llama_io_write_dummy : public llama_io_write_i {
public:
    llama_io_write_dummy(bool skip_tensors) : skip_tensors(skip_tensors) {}

    void write(const void * /* src */, size_t size) override {
        size_written += size;
    }

    void write_tensor(ggml_tensor * /* tensor */, size_t /* offset */, size_t size) override {
        if (skip_tensors) {
            return;
        }

        size_written += size;
    }

    size_t n_bytes() override {
        return size_written;
    }

private:
    const bool skip_tensors;

    size_t size_written = 0;
};

// the host memory of a state: one range, or blocks of block_size bytes (block i holds the bytes [i*block_size, (i+1)*block_size) of the state)
struct llama_io_host_mem {
    uint8_t * const * blocks;
    size_t block_size;

    uint8_t * at(size_t offset) const {
        return blocks[offset / block_size] + offset % block_size;
    }

    // calls f(offset, ptr, n) for the parts of [offset, offset + size) in each block
    template <typename F>
    void parts(size_t offset, size_t size, F && f) const {
        while (size > 0) {
            const size_t n = std::min(size, block_size - offset % block_size);
            f(offset, at(offset), n);
            offset += n;
            size   -= n;
        }
    }
};

// the deferred tensor copies of a host state: one per tensor range and block of the host memory
struct llama_io_host_copies {
    std::vector<ggml_tensor *> tensors;
    std::vector<size_t> offsets;
    std::vector<size_t> sizes;
    std::vector<size_t> blks;     // block of the host memory
    std::vector<size_t> blk_offs; // offset in that block

    void add(const llama_io_host_mem & mem, ggml_tensor * tensor, size_t tensor_offset, size_t data_offset, size_t size) {
        mem.parts(data_offset, size, [&](size_t offset, uint8_t * /* ptr */, size_t n) {
            tensors.push_back(tensor);
            offsets.push_back(tensor_offset + (offset - data_offset));
            sizes.push_back(n);
            blks.push_back(offset / mem.block_size);
            blk_offs.push_back(offset % mem.block_size);
        });
    }

    // copies from or to tensors in device memory through the staging buffer (staging != nullptr), the others directly with one call per block
    void run(const llama_io_host_mem & mem, bool to_host, uint8_t * staging, size_t staging_size) {
        std::vector<size_t> idx_dev;
        std::vector<size_t> idx_dir;
        for (size_t i = 0; i < tensors.size(); i++) {
            const ggml_backend_buffer_t buf = tensors[i]->view_src ? tensors[i]->view_src->buffer : tensors[i]->buffer;
            if (staging != nullptr && buf != nullptr && !ggml_backend_buffer_is_host(buf)) {
                idx_dev.push_back(i);
            } else {
                idx_dir.push_back(i);
            }
        }

        std::vector<ggml_tensor *> t;
        std::vector<size_t> o, n, d;

        for (size_t i0 = 0; i0 < idx_dir.size(); ) {
            const size_t blk = blks[idx_dir[i0]];
            t.clear(); o.clear(); n.clear(); d.clear();
            size_t i1 = i0;
            for (; i1 < idx_dir.size() && blks[idx_dir[i1]] == blk; i1++) {
                const size_t i = idx_dir[i1];
                t.push_back(tensors[i]);
                o.push_back(offsets[i]);
                n.push_back(sizes[i]);
                d.push_back(blk_offs[i]);
            }
            if (to_host) {
                std::vector<const ggml_tensor *> tc(t.begin(), t.end());
                ggml_backend_tensor_get_n(tc.data(), mem.blocks[blk], o.data(), n.data(), d.data(), t.size());
            } else {
                ggml_backend_tensor_set_n(t.data(), mem.blocks[blk], o.data(), n.data(), d.data(), t.size());
            }
            i0 = i1;
        }

        if (!idx_dev.empty()) {
            t.clear(); o.clear(); n.clear();
            std::vector<uint8_t *> p;
            for (const size_t i : idx_dev) {
                t.push_back(tensors[i]);
                o.push_back(offsets[i]);
                n.push_back(sizes[i]);
                p.push_back(mem.blocks[blks[i]] + blk_offs[i]);
            }
            if (to_host) {
                std::vector<const ggml_tensor *> tc(t.begin(), t.end());
                std::vector<void *> pv(p.begin(), p.end());
                ggml_backend_tensor_get_n_staged(tc.data(), pv.data(), o.data(), n.data(), t.size(), staging, staging_size);
            } else {
                std::vector<const void *> pv(p.begin(), p.end());
                ggml_backend_tensor_set_n_staged(t.data(), pv.data(), o.data(), n.data(), t.size(), staging, staging_size);
            }
        }
    }
};

class llama_io_write_host : public llama_io_write_i {
public:
    llama_io_write_host(
            uint8_t * p, size_t len) : ptr(p), base_ptr(p), buf_size(len) {}

    // the state in blocks and/or through a staging buffer (nullptr: direct copies)
    llama_io_write_host(
            uint8_t * const * blocks, size_t block_size, size_t len, uint8_t * staging, size_t staging_size) :
        base_ptr(nullptr), buf_size(len), mem{blocks, block_size}, staging(staging), staging_size(staging_size) {}

    // the tensor writes saved by write_tensor(), called by the owner at the end of its try (not in the destructor: a failed allocation
    // here returns 0 like any other failed write; after a failed write the saved writes are not copied)
    void flush() {
        if (mem.blocks != nullptr) {
            copies.run(mem, true, staging, staging_size);
            return;
        }

        if (winfos.empty()) {
            return;
        }

        std::vector<ggml_tensor *> tensors;
        std::vector<size_t> offsets;
        std::vector<size_t> sizes;
        std::vector<size_t> data_offsets;
        tensors.reserve(winfos.size());
        offsets.reserve(winfos.size());
        sizes.reserve(winfos.size());
        data_offsets.reserve(winfos.size());

        for (const auto & winfo : winfos) {
            tensors.push_back(winfo.tensor);
            offsets.push_back(winfo.offset);
            sizes.push_back(winfo.size);
            data_offsets.push_back(winfo.data_offset);
        }

        std::vector<const ggml_tensor *> const_tensors(tensors.begin(), tensors.end());
        ggml_backend_tensor_get_n(const_tensors.data(), base_ptr, offsets.data(), sizes.data(), data_offsets.data(), winfos.size());
    }

    void write(const void * src, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }
        if (mem.blocks != nullptr) {
            mem.parts(size_written, size, [&](size_t offset, uint8_t * p, size_t n) {
                memcpy(p, (const uint8_t *) src + (offset - size_written), n);
            });
        } else {
            memcpy(ptr, src, size);
            ptr += size;
        }
        size_written += size;
        buf_size -= size;
    }

    void write_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }

        // save the write for later, flush()
        if (mem.blocks != nullptr) {
            copies.add(mem, tensor, offset, size_written, size);
        } else {
            winfos.push_back({tensor, (size_t) (ptr - base_ptr), size, offset});
            ptr += size;
        }

        size_written += size;
        buf_size -= size;
    }

    size_t n_bytes() override {
        return size_written;
    }

private:
    uint8_t * ptr = nullptr;
    uint8_t * base_ptr;
    size_t buf_size = 0;
    size_t size_written = 0;

    struct write_info {
        ggml_tensor * tensor;
        size_t data_offset;
        size_t size;
        size_t offset;
    };
    std::vector<write_info> winfos;

    // blocks or staging
    llama_io_host_mem mem = {nullptr, 0};
    uint8_t * staging = nullptr;
    size_t staging_size = 0;
    llama_io_host_copies copies;
};

class llama_io_read_host : public llama_io_read_i {
public:
    llama_io_read_host(const uint8_t * p, size_t len) : ptr(p), base_ptr(p), buf_size(len) {}

    // the state in blocks and/or through a staging buffer (nullptr: direct copies)
    llama_io_read_host(const uint8_t * const * blocks, size_t block_size, size_t len, uint8_t * staging, size_t staging_size) :
        base_ptr(nullptr), buf_size(len), mem{const_cast<uint8_t * const *>(blocks), block_size}, staging(staging), staging_size(staging_size) {}

    ~llama_io_read_host() {
        if (mem.blocks != nullptr) {
            copies.run(mem, false, staging, staging_size);
            return;
        }

        if (rinfos.empty()) {
            return;
        }

        std::vector<ggml_tensor *> tensors;
        std::vector<size_t> offsets;
        std::vector<size_t> sizes;
        std::vector<size_t> data_offsets;
        tensors.reserve(rinfos.size());
        offsets.reserve(rinfos.size());
        sizes.reserve(rinfos.size());
        data_offsets.reserve(rinfos.size());

        for (const auto & rinfo : rinfos) {
            tensors.push_back(rinfo.tensor);
            offsets.push_back(rinfo.offset);
            sizes.push_back(rinfo.size);
            data_offsets.push_back(rinfo.data_offset);
        }

        ggml_backend_tensor_set_n(tensors.data(), base_ptr, offsets.data(), sizes.data(), data_offsets.data(), rinfos.size());
    }

    void read(void * dst, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }
        if (mem.blocks != nullptr) {
            mem.parts(size_read, size, [&](size_t offset, const uint8_t * p, size_t n) {
                memcpy((uint8_t *) dst + (offset - size_read), p, n);
            });
        } else {
            memcpy(dst, ptr, size);
            ptr += size;
        }
        size_read += size;
        buf_size -= size;
    }

    void read_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }

        // save for later during destruction
        if (mem.blocks != nullptr) {
            copies.add(mem, tensor, offset, size_read, size);
        } else {
            rinfos.push_back({tensor, (size_t) (ptr - base_ptr), size, offset});
            ptr += size;
        }

        size_read += size;
        buf_size -= size;
    }

    void discard() override {
        rinfos.clear();
        copies = {};
    }

    size_t n_bytes() override {
        return size_read;
    }

private:
    const uint8_t * ptr = nullptr;
    const uint8_t * base_ptr;
    size_t buf_size = 0;
    size_t size_read = 0;

    struct read_info {
        ggml_tensor * tensor;
        size_t data_offset;
        size_t size;
        size_t offset;
    };
    std::vector<read_info> rinfos;

    // blocks or staging
    llama_io_host_mem mem = {nullptr, 0};
    uint8_t * staging = nullptr;
    size_t staging_size = 0;
    llama_io_host_copies copies;
};

// is the tensor in device memory: a copy to or from pageable host memory maps that memory for the device
static bool llama_io_tensor_on_device(const ggml_tensor * tensor) {
    const ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;
    return buf != nullptr && !ggml_backend_buffer_is_host(buf);
}

class llama_io_write_file : public llama_io_write_i {
public:
    llama_io_write_file(llama_file * f) : file(f) {}

    void write(const void * src, size_t size) override {
        file->write_raw(src, size);
        size_written += size;
    }

    void write_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        temp_buffer.resize(size);
        ggml_backend_tensor_get(tensor, temp_buffer.data(), offset, size);
        write(temp_buffer.data(), temp_buffer.size());
    }

    size_t n_bytes() override {
        return size_written;
    }

private:
    llama_file * file;
    size_t size_written = 0;
    std::vector<uint8_t> temp_buffer;
};

class llama_io_read_file : public llama_io_read_i {
public:
    // staging: pinned host memory for the tensors in device memory (host.slot_io_pool), nullptr: a temporary buffer
    llama_io_read_file(llama_file * f, uint8_t * staging = nullptr, size_t staging_size = 0) : file(f), staging(staging), staging_size(staging_size) {}

    void read(void * dst, size_t size) override {
        file->read_raw(dst, size);
        size_read += size;
    }

    void read_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        if (staging != nullptr && llama_io_tensor_on_device(tensor)) {
            for (size_t done = 0; done < size; ) {
                const size_t n = std::min(size - done, staging_size);
                read(staging, n);
                ggml_backend_tensor_set(tensor, staging, offset + done, n);
                done += n;
            }
            return;
        }
        temp_buffer.resize(size);
        read(temp_buffer.data(), size);
        ggml_backend_tensor_set(tensor, temp_buffer.data(), offset, size);
    }

    size_t n_bytes() override {
        return size_read;
    }

private:
    llama_file * file;
    size_t size_read = 0;
    std::vector<uint8_t> temp_buffer;
    uint8_t * staging;
    size_t staging_size;
};

class llama_io_write_device : public llama_io_write_i {
public:
    llama_io_write_device(uint8_t * p, size_t len, llama_memory_buffers & mbufs) : ptr(p), buf_size(len), mbufs(mbufs)  {
    }

    ~llama_io_write_device() {
        llama_memory_buffers mbufs_new;

        for (const auto & winfo : winfos) {
            auto * buft = ggml_backend_buffer_get_type(winfo.tensor->buffer);

            mbufs_new[buft].n_tensors++;
            mbufs_new[buft].total_size += winfo.size;
        }

        for (auto & [buft, mbuf] : mbufs_new) {
            ggml_init_params params = {
                /*.mem_size   =*/ 2*mbuf.n_tensors*ggml_tensor_overhead(),
                /*.mem_buffer =*/ NULL,
                /*.no_alloc   =*/ true,
            };

            mbuf.ctx.reset(ggml_init(params));

            mbuf.org.reserve(mbuf.n_tensors);
            mbuf.cpy.reserve(mbuf.n_tensors);
        }

        for (const auto & winfo : winfos) {
            auto * buft = ggml_backend_buffer_get_type(winfo.tensor->buffer);

            GGML_ASSERT(winfo.size % ggml_type_size(winfo.tensor->type) == 0);
            const int64_t n = winfo.size/ggml_type_size(winfo.tensor->type)*ggml_blck_size(winfo.tensor->type);

            auto & mbuf = mbufs_new[buft];

            mbuf.org.push_back(ggml_view_1d      (mbuf.ctx.get(), winfo.tensor, n, winfo.offset));
            mbuf.cpy.push_back(ggml_new_tensor_1d(mbuf.ctx.get(), winfo.tensor->type, n));
        }

        for (auto & [buft, mbuf] : mbufs_new) {
            auto & mbuf_cur = mbufs[buft];

            bool need_alloc = false;

            need_alloc = need_alloc || (!mbuf_cur.buf);
            need_alloc = need_alloc || (mbuf_cur.org.size() != mbuf.org.size());
            need_alloc = need_alloc || (mbuf_cur.total_size != mbuf.total_size);

            if (!need_alloc) {
                for (size_t i = 0; i < mbuf_cur.org.size(); ++i) {
                    auto * org0 = mbuf_cur.org[i];
                    auto * org1 = mbuf.org[i];

                    if (!ggml_are_same_shape(org0, org1)) {
                        need_alloc = true;
                        break;
                    }

                    if (org0->view_src != org1->view_src || org0->view_offs != org1->view_offs) {
                        need_alloc = true;
                        break;
                    }
                }
            }

            if (need_alloc) {
                if (!mbuf_cur.buf || mbuf_cur.total_size != mbuf.total_size) {
                    mbuf_cur = std::move(mbuf);

                    mbuf_cur.buf.reset(ggml_backend_alloc_ctx_tensors_from_buft(mbuf_cur.ctx.get(), buft));

                    LLAMA_LOG_INFO("%s: allocated '%s' buffer %.3f MiB\n", __func__, ggml_backend_buft_name(buft), mbuf.total_size/1024.0/1024.0);
                } else {
                    //LLAMA_LOG_INFO("%s: reallocating tensors in '%s' buffer %.3f MiB\n", __func__, ggml_backend_buft_name(buft), mbuf.total_size/1024.0/1024.0);

                    // save the old buffer and allocate the new tensors in it
                    auto buf = std::move(mbuf_cur.buf);

                    mbuf_cur = std::move(mbuf);

                    ggml_tallocr talloc = ggml_tallocr_new(buf.get());

                    for (size_t i = 0; i < mbuf_cur.org.size(); ++i) {
                        ggml_backend_view_init(mbuf_cur.org[i]);
                        ggml_tallocr_alloc(&talloc, mbuf_cur.cpy[i]);
                    }

                    mbuf_cur.buf = std::move(buf);
                }
            }

            std::vector<const ggml_tensor *> srcs(mbuf_cur.org.begin(), mbuf_cur.org.end());
            std::vector<ggml_tensor *> dsts(mbuf_cur.cpy.begin(), mbuf_cur.cpy.end());
            ggml_backend_tensor_copy_n(srcs.data(), dsts.data(), mbuf_cur.org.size());
        }
    }

    void write(const void * src, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }
        memcpy(ptr, src, size);
        ptr += size;
        size_written += size;
        buf_size -= size;
    }

    void write_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        // save the write for later during destruction
        winfos.push_back({tensor, ptr, size, offset});
    }

    size_t n_bytes() override {
        return size_written;
    }

private:
    uint8_t * ptr;
    size_t buf_size = 0;
    size_t size_written = 0;

    struct write_info {
        ggml_tensor * tensor;
        uint8_t * ptr;
        size_t size;
        size_t offset;
    };
    std::vector<write_info> winfos;

    llama_memory_buffers & mbufs;
};

class llama_io_read_device : public llama_io_read_i {
public:
    llama_io_read_device(const uint8_t * p, size_t len, const llama_memory_buffers & mbufs) : ptr(p), buf_size(len), mbufs(mbufs) {
    }

    ~llama_io_read_device() {
        llama_memory_buffers mbufs_new;

        for (const auto & rinfo : rinfos) {
            auto * buft = ggml_backend_buffer_get_type(rinfo.tensor->buffer);

            mbufs_new[buft].n_tensors++;
            mbufs_new[buft].total_size += rinfo.size;
        }

        for (auto & [buft, mbuf] : mbufs_new) {
            ggml_init_params params = {
                /*.mem_size   =*/ mbuf.n_tensors*ggml_tensor_overhead(),
                /*.mem_buffer =*/ NULL,
                /*.no_alloc   =*/ true,
            };

            mbuf.ctx.reset(ggml_init(params));

            mbuf.org.reserve(mbuf.n_tensors);
        }

        for (const auto & rinfo : rinfos) {
            auto * buft = ggml_backend_buffer_get_type(rinfo.tensor->buffer);

            GGML_ASSERT(rinfo.size % ggml_type_size(rinfo.tensor->type) == 0);
            const int64_t n = rinfo.size/ggml_type_size(rinfo.tensor->type)*ggml_blck_size(rinfo.tensor->type);

            auto & mbuf = mbufs_new[buft];

            mbuf.org.push_back(ggml_view_1d(mbuf.ctx.get(), rinfo.tensor, n, rinfo.offset));

            ggml_backend_view_init(mbuf.org.back());
        }

        for (auto & [buft, mbuf] : mbufs_new) {
            const auto & mbuf_cur = mbufs.at(buft);

            if (!mbuf_cur.buf || mbuf_cur.total_size != mbuf.total_size) {
                GGML_ABORT("%s: memory buffer mismatch\n", __func__);
            }

            if (mbuf_cur.n_tensors == mbuf.n_tensors) {
                // an equal tensor count does not imply the same chunking, e.g. save ranges [2,1] vs restore runs [1,2]
                bool same_chunking = true;
                for (size_t i = 0; i < mbuf_cur.org.size(); ++i) {
                    if (ggml_nbytes(mbuf_cur.cpy[i]) != ggml_nbytes(mbuf.org[i])) {
                        same_chunking = false;
                        break;
                    }
                }

                if (same_chunking) {
                    // same chunking: copy 1:1 by index
                    std::vector<const ggml_tensor *> srcs(mbuf_cur.cpy.begin(), mbuf_cur.cpy.end());
                    std::vector<ggml_tensor *> dsts(mbuf.org.begin(), mbuf.org.end());
                    ggml_backend_tensor_copy_n(srcs.data(), dsts.data(), mbuf_cur.cpy.size());
                    continue;
                }
            }

            // different chunking: copy the write-side data (mbuf_cur.cpy) into the read-side targets (mbuf.org)
            // with a byte cursor. Write and read enumerate the same logical data in the same order but may chunk
            // it differently (even with an equal number of tensors), so copy across tensor boundaries rather than
            // 1:1 by index.
            const size_t total = mbuf_cur.total_size;

            ggml_init_params params_scratch = {
                /*.mem_size   =*/ 2*(mbuf_cur.cpy.size() + mbuf.org.size())*ggml_tensor_overhead(),
                /*.mem_buffer =*/ NULL,
                /*.no_alloc   =*/ true,
            };
            ggml_context * ctx_scratch = ggml_init(params_scratch);

            size_t src_pos  = 0;
            size_t dst_pos  = 0;
            size_t src_j    = 0;
            size_t dst_i    = 0;
            size_t src_base = 0;
            size_t dst_base = 0;

            std::vector<const ggml_tensor *> chunk_srcs;
            std::vector<ggml_tensor *> chunk_dsts;
            chunk_srcs.reserve(mbuf_cur.cpy.size() + mbuf.org.size());
            chunk_dsts.reserve(mbuf_cur.cpy.size() + mbuf.org.size());

            while (src_pos < total) {
                const auto & src_t = mbuf_cur.cpy[src_j];
                const auto & dst_t = mbuf.org[dst_i];

                const size_t src_size = ggml_nbytes(src_t);
                const size_t dst_size = ggml_nbytes(dst_t);

                const size_t src_off  = src_pos - src_base;
                const size_t dst_off  = dst_pos - dst_base;

                const size_t n_copy = std::min(src_size - src_off, dst_size - dst_off);

                GGML_ASSERT(n_copy % ggml_type_size(src_t->type) == 0);
                const int64_t n_el = n_copy / ggml_type_size(src_t->type) * ggml_blck_size(src_t->type);

                auto * src_v = ggml_view_1d(ctx_scratch, src_t, n_el, src_off);
                ggml_backend_view_init(src_v);
                auto * dst_v = ggml_view_1d(ctx_scratch, dst_t, n_el, dst_off);
                ggml_backend_view_init(dst_v);

                chunk_srcs.push_back(src_v);
                chunk_dsts.push_back(dst_v);

                src_pos += n_copy;
                dst_pos += n_copy;

                if (src_pos - src_base == src_size) {
                    src_base = src_pos;
                    ++src_j;
                }
                if (dst_pos - dst_base == dst_size) {
                    dst_base = dst_pos;
                    ++dst_i;
                }
            }

            GGML_ASSERT(src_pos == total && dst_pos == total);
            // any tensors left unvisited hold no data
            for (size_t i = src_j; i < mbuf_cur.cpy.size(); ++i) {
                GGML_ASSERT(ggml_nbytes(mbuf_cur.cpy[i]) == 0);
            }
            for (size_t i = dst_i; i < mbuf.org.size(); ++i) {
                GGML_ASSERT(ggml_nbytes(mbuf.org[i]) == 0);
            }

            ggml_backend_tensor_copy_n(chunk_srcs.data(), chunk_dsts.data(), chunk_srcs.size());

            ggml_free(ctx_scratch);
        }

        GGML_ASSERT(buf_size == 0);
    }

    void read(void * dst, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }
        memcpy(dst, ptr, size);
        ptr += size;
        size_read += size;
        buf_size -= size;
    }

    void read_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        // save for later during destruction
        rinfos.push_back({tensor, ptr, size, offset});
    }

    void discard() override {
        rinfos.clear();
        buf_size = 0;
    }

    size_t n_bytes() override {
        return size_read;
    }

private:
    const uint8_t * ptr;
    size_t buf_size = 0;
    size_t size_read = 0;

    struct read_info {
        ggml_tensor * tensor;
        const uint8_t * ptr;
        size_t size;
        size_t offset;
    };
    std::vector<read_info> rinfos;

    const llama_memory_buffers & mbufs;
};

size_t llama_context::state_get_size() {
    if (state_refused(__func__)) {
        return 0;
    }

    llama_io_write_dummy io(false);
    try {
        return state_write_data(io);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error getting state size: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_context::state_get_data(uint8_t * dst, size_t size) {
    if (state_refused(__func__)) {
        return 0;
    }

    llama_io_write_host io(dst, size);
    try {
        if (!rs_replay_resolve(-1, false)) {
            LLAMA_LOG_ERROR("%s: error saving state: the replay of kept tokens failed\n", __func__);
            return 0;
        }
        const size_t n = state_write_data(io);
        io.flush();
        return n;
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error saving state: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_context::state_set_data(const uint8_t * src, size_t size) {
    if (state_refused(__func__)) {
        return 0;
    }

    llama_io_read_host io(src, size);
    try {
        return state_read_data(io);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error loading state: %s\n", __func__, err.what());
        io.discard();
        return 0;
    }
}

static constexpr uint32_t io_magic = 0xaf143cd8;

size_t llama_context::state_seq_get_size(llama_seq_id seq_id, llama_state_seq_flags flags) {
    if (state_refused(__func__)) {
        return 0;
    }

    llama_io_write_dummy io(flags & LLAMA_STATE_SEQ_FLAGS_ON_DEVICE);
    try {
        io.write(&io_magic, sizeof(io_magic));
        io.write(&seq_id, sizeof(seq_id));

        return state_seq_write_data(io, seq_id, flags);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error getting state size: %s\n", __func__, err.what());
        return 0;
    }
}

uint8_t * llama_context::state_staging() {
    if (!buf_state_staging && !state_staging_failed) {
        ggml_backend_buffer_type_t buft = llama_model_host_buft(&model);
        if (buft != nullptr) {
            buf_state_staging.reset(ggml_backend_buft_alloc_buffer(buft, state_staging_size));
            if (buf_state_staging && ggml_backend_buffer_get_type(buf_state_staging.get()) != buft) {
                // the host buffer type fell back to CPU memory
                buf_state_staging.reset();
            }
        }
        if (!buf_state_staging) {
            state_staging_failed = true;
            LLAMA_LOG_DEBUG("%s: no pinned staging buffer, state copies are direct\n", __func__);
            return nullptr;
        }
        LLAMA_LOG_INFO("%s: allocated '%s' staging buffer for state copies, %.1f MiB\n", __func__,
                ggml_backend_buft_name(buft), state_staging_size / (1024.0 * 1024.0));
    }

    return buf_state_staging ? (uint8_t *) ggml_backend_buffer_get_base(buf_state_staging.get()) : nullptr;
}

size_t llama_context::state_seq_write_buffer(llama_io_write_i & io, llama_seq_id seq_id, llama_state_seq_flags flags, const char * func) {
    if (!rs_replay_resolve(seq_id, false)) {
        LLAMA_LOG_ERROR("%s: error saving state: the replay of kept tokens failed\n", func);
        return 0;
    }

    io.write(&io_magic, sizeof(io_magic));
    io.write(&seq_id, sizeof(seq_id));

    const size_t n = state_seq_write_data(io, seq_id, flags);
    if (auto * host = dynamic_cast<llama_io_write_host *>(&io)) {
        host->flush();
    }
    return n;
}

size_t llama_context::state_seq_get_data(llama_seq_id seq_id, uint8_t * dst, size_t size, llama_state_seq_flags flags) {
    if (state_refused(__func__)) {
        return 0;
    }

    if ((flags & LLAMA_STATE_SEQ_FLAGS_STAGED) && !(flags & LLAMA_STATE_SEQ_FLAGS_ON_DEVICE)) {
        uint8_t * const blocks[1] = { dst };
        return state_seq_get_data_blocks(seq_id, blocks, std::max<size_t>(size, 1), size, flags);
    }

    std::unique_ptr<llama_io_write_i> io;

    try {
        // made inside the try: a failed allocation returns 0 like any other failed write
        if (flags & LLAMA_STATE_SEQ_FLAGS_ON_DEVICE) {
            io = std::make_unique<llama_io_write_device>(dst, size, mem_storage[seq_id]);
        } else {
            io = std::make_unique<llama_io_write_host>(dst, size);
        }

        return state_seq_write_buffer(*io, seq_id, flags, __func__);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error saving state: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_context::state_seq_get_data_blocks(llama_seq_id seq_id, uint8_t * const * blocks, size_t block_size, size_t size, llama_state_seq_flags flags) {
    if (state_refused(__func__)) {
        return 0;
    }

    if ((flags & LLAMA_STATE_SEQ_FLAGS_ON_DEVICE) || block_size == 0) {
        LLAMA_LOG_ERROR("%s: a state in blocks needs host memory and a block size\n", __func__);
        return 0;
    }

    uint8_t * staging = (flags & LLAMA_STATE_SEQ_FLAGS_STAGED) ? state_staging() : nullptr;

    llama_io_write_host io(blocks, block_size, size, staging, state_staging_size);

    try {
        return state_seq_write_buffer(io, seq_id, flags, __func__);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error saving state: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_context::state_seq_set_data_blocks(llama_seq_id seq_id, const uint8_t * const * blocks, size_t block_size, size_t size, llama_state_seq_flags flags) {
    if (state_refused(__func__)) {
        return 0;
    }

    if ((flags & LLAMA_STATE_SEQ_FLAGS_ON_DEVICE) || block_size == 0) {
        LLAMA_LOG_ERROR("%s: a state in blocks needs host memory and a block size\n", __func__);
        return 0;
    }

    uint8_t * staging = (flags & LLAMA_STATE_SEQ_FLAGS_STAGED) ? state_staging() : nullptr;

    llama_io_read_host io(blocks, block_size, size, staging, state_staging_size);

    try {
        uint32_t magic_read;
        io.read(&magic_read, sizeof(magic_read));
        if (io_magic != magic_read) {
            throw std::runtime_error("wrong sequence state magic");
        }

        llama_seq_id seq_id_read;
        io.read(&seq_id_read, sizeof(seq_id_read));

        return state_seq_read_data(io, seq_id, flags);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error loading state: %s\n", __func__, err.what());
        io.discard();
        return 0;
    }
}

size_t llama_context::state_seq_set_data(llama_seq_id seq_id, const uint8_t * src, size_t size, llama_state_seq_flags flags) {
    if (state_refused(__func__)) {
        return 0;
    }

    if ((flags & LLAMA_STATE_SEQ_FLAGS_STAGED) && !(flags & LLAMA_STATE_SEQ_FLAGS_ON_DEVICE)) {
        const uint8_t * const blocks[1] = { src };
        return state_seq_set_data_blocks(seq_id, blocks, std::max<size_t>(size, 1), size, flags);
    }

    std::unique_ptr<llama_io_read_i> io;

    try {
        // made inside the try: a failed allocation returns 0 like any other failed read
        io = std::make_unique<llama_io_read_host>(src, size);

        if (flags & LLAMA_STATE_SEQ_FLAGS_ON_DEVICE) {
            // read the magic and the src seq_id with the host io, then switch to the device io
            uint32_t magic_read;
            io->read(&magic_read, sizeof(magic_read));
            if (io_magic != magic_read) {
                throw std::runtime_error("wrong sequence state magic");
            }

            llama_seq_id seq_id_read;
            io->read(&seq_id_read, sizeof(seq_id_read));

            const auto it = mem_storage.find(seq_id_read);
            if (it == mem_storage.end()) {
                throw std::runtime_error(format("no device state stored for seq_id %d", seq_id_read));
            }

            io = std::make_unique<llama_io_read_device>(src, size, it->second);
        }

        uint32_t magic_read;
        io->read(&magic_read, sizeof(magic_read));
        if (io_magic != magic_read) {
            throw std::runtime_error("wrong sequence state magic");
        }

        llama_seq_id seq_id_read;
        io->read(&seq_id_read, sizeof(seq_id_read));

        return state_seq_read_data(*io, seq_id, flags);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error loading state: %s\n", __func__, err.what());
        if (io) {
            io->discard();
        }
        return 0;
    }
}

bool llama_context::state_load_file(const char * filepath, llama_token * tokens_out, size_t n_token_capacity, size_t * n_token_count_out) {
    if (state_refused(__func__)) {
        return false;
    }

    llama_file file(filepath, "rb");

    // sanity checks
    {
        const uint32_t magic   = file.read_u32();
        const uint32_t version = file.read_u32();

        if (magic != LLAMA_SESSION_MAGIC || version != LLAMA_SESSION_VERSION) {
            LLAMA_LOG_ERROR("%s: unknown (magic, version) for session file: %08x, %08x\n", __func__, magic, version);
            return false;
        }
    }

    // load the prompt
    {
        const uint32_t n_token_count = file.read_u32();

        if (n_token_count > n_token_capacity) {
            LLAMA_LOG_ERROR("%s: token count in session file exceeded capacity! %u > %zu\n", __func__, n_token_count, n_token_capacity);
            return false;
        }

        file.read_raw(tokens_out, sizeof(llama_token) * n_token_count);
        *n_token_count_out = n_token_count;
    }

    // restore the context state
    {
        const size_t n_state_size_cur = file.size() - file.tell();

        llama_io_read_file io( &file);
        const size_t n_read = state_read_data(io);

        if (n_read != n_state_size_cur) {
            LLAMA_LOG_ERROR("%s: did not read all of the session file data! size %zu, got %zu\n", __func__, n_state_size_cur, n_read);
            return false;
        }
    }

    return true;
}

bool llama_context::state_save_file(const char * filepath, const llama_token * tokens, size_t n_token_count) {
    if (state_refused(__func__)) {
        return false;
    }

    if (!rs_replay_resolve(-1, false)) {
        LLAMA_LOG_ERROR("%s: the replay of kept tokens failed\n", __func__);
        return false;
    }

    llama_file file(filepath, "wb");

    file.write_u32(LLAMA_SESSION_MAGIC);
    file.write_u32(LLAMA_SESSION_VERSION);

    // save the prompt
    file.write_u32((uint32_t) n_token_count);
    file.write_raw(tokens, sizeof(llama_token) * n_token_count);

    // save the context state using stream saving
    llama_io_write_file io(&file);
    state_write_data(io);

    return true;
}

size_t llama_context::state_seq_load_file(llama_seq_id seq_id, const char * filepath, llama_token * tokens_out, size_t n_token_capacity, size_t * n_token_count_out) {
    if (state_refused(__func__)) {
        return 0;
    }

    llama_file file(filepath, "rb");

    // version checks
    {
        const uint32_t magic   = file.read_u32();
        const uint32_t version = file.read_u32();

        if (magic != LLAMA_STATE_SEQ_MAGIC || version != LLAMA_STATE_SEQ_VERSION) {
            LLAMA_LOG_ERROR("%s: unknown (magic, version) for sequence state file: %08x, %08x\n", __func__, magic, version);
            return 0;
        }
    }

    // load the prompt
    {
        const uint32_t n_token_count = file.read_u32();

        if (tokens_out == nullptr) {
            const size_t n_token_max = (file.size() - file.tell()) / sizeof(llama_token);
            if (n_token_count > n_token_max) {
                LLAMA_LOG_ERROR("%s: token count in sequence state file exceeds the file size! %u > %zu\n", __func__, n_token_count, n_token_max);
                return 0;
            }

            *n_token_count_out = n_token_count;
            return file.tell();
        }

        if (n_token_count > n_token_capacity) {
            LLAMA_LOG_ERROR("%s: token count in sequence state file exceeded capacity! %u > %zu\n", __func__, n_token_count, n_token_capacity);
            return 0;
        }

        file.read_raw(tokens_out, sizeof(llama_token) * n_token_count);
        *n_token_count_out = n_token_count;
    }

    // restore the context state
    {
        const size_t state_size = file.size() - file.tell();
        uint8_t * staging = ggml_kperf_on(GGML_KPERF_HOST_SLOT_IO_POOL) ? state_staging() : nullptr;
        llama_io_read_file io(&file, staging, state_staging_size);
        const size_t nread = state_seq_read_data(io, seq_id, 0);
        if (!nread) {
            LLAMA_LOG_ERROR("%s: failed to restore sequence state\n", __func__);
            return 0;
        }
        GGML_ASSERT(nread <= state_size);
        GGML_ASSERT(nread + sizeof(uint32_t) * 3 + sizeof(llama_token) * *n_token_count_out == file.tell());
    }

    return file.tell();
}

size_t llama_context::state_seq_save_file(llama_seq_id seq_id, const char * filepath, const llama_token * tokens, size_t n_token_count) {
    if (state_refused(__func__)) {
        return 0;
    }

    if (!rs_replay_resolve(seq_id, false)) {
        LLAMA_LOG_ERROR("%s: the replay of kept tokens failed\n", __func__);
        return 0;
    }

    llama_file file(filepath, "wb");

    file.write_u32(LLAMA_STATE_SEQ_MAGIC);
    file.write_u32(LLAMA_STATE_SEQ_VERSION);

    // save the prompt
    file.write_u32((uint32_t) n_token_count);
    file.write_raw(tokens, sizeof(llama_token) * n_token_count);

    // save the context state using stream saving
    // (host.slot_io_pool reads slot files through the staging buffer; a save through it was slower: 0.5 GB in 383 ms instead of 264 ms)
    llama_io_write_file io(&file);
    state_seq_write_data(io, seq_id, 0);

    const size_t res = file.tell();
    GGML_ASSERT(res == sizeof(uint32_t) * 3 + sizeof(llama_token) * n_token_count + io.n_bytes());

    return res;
}

void llama_context::throw_if_unusable() const {
    if (!usable()) {
        throw std::runtime_error(std::string("the context is unusable: ") + unusable_reason());
    }
}

bool llama_context::state_refused(const char * func) const noexcept {
    if (usable()) {
        return false;
    }

    log_unusable(func);

    return true;
}

size_t llama_context::state_write_data(llama_io_write_i & io) {
    throw_if_unusable();

    LLAMA_LOG_DEBUG("%s: writing state\n", __func__);

    // write model info
    {
        LLAMA_LOG_DEBUG("%s: - writing model info\n", __func__);

        const std::string arch_str = llm_arch_name(model.arch);
        io.write_string(arch_str);
        // TODO: add more model-specific info which should prevent loading the session file if not identical
    }

    if (memory != nullptr) {
        LLAMA_LOG_DEBUG("%s: - writing memory module\n", __func__);
        memory->state_write(io);
    }

    return io.n_bytes();
}

size_t llama_context::state_read_data(llama_io_read_i & io) {
    throw_if_unusable();

    LLAMA_LOG_DEBUG("%s: reading state\n", __func__);

    // read model info
    {
        LLAMA_LOG_DEBUG("%s: - reading model info\n", __func__);

        const std::string cur_arch_str = llm_arch_name(model.arch);

        std::string arch_str;
        io.read_string(arch_str);
        if (cur_arch_str != arch_str) {
            throw std::runtime_error(format("wrong model arch: '%s' instead of '%s'", arch_str.c_str(), cur_arch_str.c_str()));
        }
        // TODO: add more info which needs to be identical but which is not verified otherwise
    }

    if (memory) {
        LLAMA_LOG_DEBUG("%s: - reading memory module\n", __func__);

        memory->state_read(io);
    }

    return io.n_bytes();
}

size_t llama_context::state_seq_write_data(llama_io_write_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) {
    throw_if_unusable();

    if (memory) {
        memory->state_write(io, seq_id, flags);
    }

    return io.n_bytes();
}

size_t llama_context::state_seq_read_data(llama_io_read_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) {
    throw_if_unusable();

    if (memory) {
        memory->state_read(io, seq_id, flags);
    }

    return io.n_bytes();
}

//
// perf
//

llama_perf_context_data llama_context::perf_get_data() const {
    llama_perf_context_data data = {};

    data.t_start_ms  = 1e-3 * t_start_us;
    data.t_load_ms   = 1e-3 * t_load_us;
    data.t_p_eval_ms = 1e-3 * t_p_eval_us;
    data.t_eval_ms   = 1e-3 * t_eval_us;
    data.n_p_eval    = std::max(1, n_p_eval);
    data.n_eval      = std::max(1, n_eval);
    data.n_reused    = std::max(0, n_reused);

    data.n_reallocs_same = n_reallocs_same;
    data.n_reallocs_diff = n_reallocs_diff;

    return data;
}

void llama_context::perf_reset() {
    t_start_us  = ggml_time_us();
    t_eval_us   = n_eval = 0;
    t_p_eval_us = n_p_eval = 0;
    n_reused    = 0;

    // note: the reallocation counters are not reset - they track the lifetime totals for this context
}

llama_memory_breakdown llama_context::memory_breakdown() const {
    std::map<ggml_backend_buffer_type_t, llama_memory_breakdown_data> ret;
    for (const auto & [buft, size] : model.memory_breakdown()) {
        ret[buft].model += size;
    }
    if (memory) {
        for (const auto & [buft, size] : memory->memory_breakdown()) {
            ret[buft].context += size;
        }
    }
    if (moe_cache) {
        for (const auto & [buft, size] : moe_cache->memory_breakdown()) {
            ret[buft].context += size;
        }
    }
    if (model.no_alloc()) {
        for (size_t i = 0; i < backends.size(); ++i) {
            ggml_backend_t             backend = backends[i].get();
            ggml_backend_buffer_type_t buft    = ggml_backend_sched_get_buffer_type(sched.get(), backend);
            ret[buft].compute += backend_buf_exp_size[i];
        }
    } else {
        for (const auto & backend_ptr : backends) {
            ggml_backend_t             backend = backend_ptr.get();
            ggml_backend_buffer_type_t buft    = ggml_backend_sched_get_buffer_type(sched.get(), backend);
            ret[buft].compute += ggml_backend_sched_get_buffer_size(sched.get(), backend);
            if (mtp_mirror.sched) {
                ret[buft].compute += ggml_backend_sched_get_buffer_size(mtp_mirror.sched.get(), backend);
            }
        }
    }
    return ret;
}

//
// training
//

static void llama_set_param(struct ggml_tensor * tensor, llama_opt_param_filter param_filter, void * userdata) {
    if (!tensor || tensor->type != GGML_TYPE_F32) {
        return;
    }
    if (!param_filter(tensor, userdata)) {
        return;
    }
    if (strcmp(tensor->name, "token_embd.weight") == 0) {
        return; // FIXME
    }
    if (strcmp(tensor->name, "rope_freqs.weight") == 0) {
        return; // FIXME
    }
    ggml_set_param(tensor);
}

void llama_context::opt_init(struct llama_model * model, struct llama_opt_params lopt_params) {
    GGML_ASSERT(!opt_ctx);
    cparams.optimizer_graph = true;
    model->hparams.n_ctx_train = lopt_params.n_ctx_train > 0 ? lopt_params.n_ctx_train : n_ctx();
    const uint32_t n_batch     = std::min(this->n_batch(),  model->hparams.n_ctx_train);
    const uint32_t n_ubatch    = std::min(this->n_ubatch(), n_batch);
    GGML_ASSERT(model->hparams.n_ctx_train % n_batch  == 0);
    GGML_ASSERT(n_batch                    % n_ubatch == 0);

    if (cparams.flash_attn) {
        LLAMA_LOG_INFO("%s: disabling flash attention, FLASH_ATTN_EXT has no backward pass\n", __func__);
        cparams.flash_attn = false;
    }

    // gradients cannot flow through the KV cache, so the attention reads the K and V of the current ubatch directly
    if (n_ubatch == cparams.n_ctx) {
        cparams.training = true;
    } else {
        LLAMA_LOG_WARN("%s: n_ubatch (%u) != n_ctx (%u), the K and V projections will not receive gradients\n", __func__, n_ubatch, cparams.n_ctx);
    }

    // the training graph is different, need to reserve again
    sched_need_reserve = true;
    sched_reserve();

    ggml_opt_params opt_params = ggml_opt_default_params(sched.get(), GGML_OPT_LOSS_TYPE_CROSS_ENTROPY);
    opt_params.opt_period      = n_batch / n_ubatch;
    opt_params.get_opt_pars    = lopt_params.get_opt_pars;
    opt_params.get_opt_pars_ud = lopt_params.get_opt_pars_ud;
    opt_params.optimizer       = lopt_params.optimizer_type;
    opt_ctx = ggml_opt_init(opt_params);

    llama_opt_param_filter param_filter = lopt_params.param_filter;
    void * param_filter_ud              = lopt_params.param_filter_ud;

  //llama_set_param(model->tok_embd,        param_filter, param_filter_ud); // FIXME
    llama_set_param(model->type_embd,       param_filter, param_filter_ud);
    llama_set_param(model->pos_embd,        param_filter, param_filter_ud);
    llama_set_param(model->tok_norm,        param_filter, param_filter_ud);
    llama_set_param(model->tok_norm_b,      param_filter, param_filter_ud);
    llama_set_param(model->output_norm,     param_filter, param_filter_ud);
    llama_set_param(model->output_norm_b,   param_filter, param_filter_ud);
    llama_set_param(model->output,          param_filter, param_filter_ud);
    llama_set_param(model->output_b,        param_filter, param_filter_ud);
    llama_set_param(model->output_norm_enc, param_filter, param_filter_ud);
    llama_set_param(model->cls,             param_filter, param_filter_ud);
    llama_set_param(model->cls_b,           param_filter, param_filter_ud);
    llama_set_param(model->cls_out,         param_filter, param_filter_ud);
    llama_set_param(model->cls_out_b,       param_filter, param_filter_ud);
    llama_set_param(model->cls_norm,        param_filter, param_filter_ud);

    for (struct llama_layer & layer : model->layers) {
        for (size_t i = 0; i < sizeof(layer)/sizeof(struct ggml_tensor *); ++i) {
            llama_set_param(reinterpret_cast<struct ggml_tensor **>(&layer)[i], param_filter, param_filter_ud);
        }
    }
}

void llama_context::opt_epoch_iter(
        ggml_opt_dataset_t               dataset,
        ggml_opt_result_t                result,
        const std::vector<llama_token> & tokens,
        const std::vector<llama_token> & labels_sparse,
        llama_batch_ext                & batch,
        ggml_opt_epoch_callback          callback,
        bool                             train,
        int64_t                          idata_in_loop,
        int64_t                          ndata_in_loop,
        int64_t                          t_loop_start) {
    GGML_ASSERT(opt_ctx);
    const uint32_t n_ctx    = llama_model_n_ctx_train(&model);
    const uint32_t n_batch  = std::min(this->n_batch(),  n_ctx);
    const uint32_t n_ubatch = std::min(this->n_ubatch(), n_batch);

    memory->clear(true);

    for (uint32_t pos_ctx = 0; pos_ctx < n_ctx; pos_ctx += n_batch) {
        batch.clear();
        for (uint32_t pos_batch = 0; pos_batch < n_batch; ++pos_batch) {
            const int32_t   idx = batch.add_token(0);
            const llama_pos pos = pos_ctx + pos_batch;
            if (idx < 0 || !batch.set_token_id(idx, tokens[pos_ctx + pos_batch])) {
                LLAMA_LOG_ERROR("%s: failed to initialize batch\n", __func__);
                return;
            }
            batch.set_token_pos(idx, &pos);
            batch.set_output(idx, true);
        }

        if (!balloc->init(batch, model.vocab, true)) {
            LLAMA_LOG_ERROR("%s: failed to initialize batch\n", __func__);
            return;
        }

        const uint32_t n_tokens_all = balloc->get_n_tokens();

        n_queued_tokens += n_tokens_all;

        embd_seq.clear();

        uint32_t n_outputs_all = n_tokens_all;

        auto mctx = memory->init_batch(*balloc, cparams.n_ubatch, true);
        if (!mctx || mctx->get_status() != LLAMA_MEMORY_STATUS_SUCCESS) {
            LLAMA_LOG_ERROR("%s: could not initialize batch\n", __func__);
            break;
        }

        // reserve output buffer
        if (output_reserve(n_outputs_all) < n_outputs_all) {
            LLAMA_LOG_ERROR("%s: could not reserve space for batch with %d outputs\n", __func__, n_outputs_all);
            GGML_ABORT("TODO: handle this error");
        };

        uint32_t pos_batch = 0;
        do {
            const auto & ubatch = mctx->get_ubatch();

            n_outputs = ubatch.n_tokens;

            if (!mctx->apply()) {
                LLAMA_LOG_ERROR("%s: failed to update the memory context\n", __func__);
                break;
            }

            auto * res = get_gf_res_prev();

            auto gparams = graph_params(res, ubatch, mctx.get(), ctx_type_to_graph_type(cparams.ctx_type));
            // qwen4exp: ggml_opt_eval returns no status of its compute, so the graphs of the optimizer do not stage in the route counters
            gparams.cparams.qsa_tok_routes = nullptr;

            // the optimizer graph is allocated outside sched, so the next decode must rebuild
            gf_res_prev_active = nullptr;
            gf_cache_forget();
            res->reset();

            auto * gf = model.build_graph(gparams);

            struct ggml_context * ctx_compute_opt;
            {
                const size_t size_gf = ggml_graph_size(gf);
                const size_t size_meta = 4*size_gf*ggml_tensor_overhead() + 2*ggml_graph_overhead_custom(size_gf, /*grads = */ true);
                struct ggml_init_params params = {
                    /*.mem_size   =*/ size_meta,
                    /*.mem_buffer =*/ nullptr,
                    /*.no_alloc   =*/ true,
                };
                ctx_compute_opt = ggml_init(params);
            }
            ggml_opt_prepare_alloc(opt_ctx, ctx_compute_opt, gf, res->get_inp_tokens(), res->get_logits());
            ggml_opt_alloc(opt_ctx, train);

            ggml_backend_sched_wait_inputs(sched.get());
            res->set_inputs(&ubatch);
            {
                struct ggml_tensor * labels = ggml_opt_labels(opt_ctx);
                GGML_ASSERT(labels->ne[1] == n_ubatch);
                ggml_set_zero(labels);
                const float onef = 1.0f;
                for (uint32_t pos_ubatch = 0; pos_ubatch < n_ubatch; ++pos_ubatch) {
                    const uint32_t ilabel = pos_ctx + pos_batch + pos_ubatch;
                    GGML_ASSERT(labels_sparse[ilabel] < labels->ne[0]);
                    ggml_backend_tensor_set(labels, &onef, (pos_ubatch*labels->ne[0] + labels_sparse[ilabel])*sizeof(float), sizeof(float));
                }
            }
            copy_experts.reset();
            ggml_opt_eval(opt_ctx, result);
            if (callback) {
                callback(train, opt_ctx, dataset, result, idata_in_loop + (pos_ctx + pos_batch)/n_ubatch + 1, ndata_in_loop, t_loop_start);
            }
            ggml_free(ctx_compute_opt);

            pos_batch += ubatch.n_tokens;
        } while (mctx->next());
    }
}

void llama_context::opt_epoch(
        ggml_opt_dataset_t        dataset,
        ggml_opt_result_t         result_train,
        ggml_opt_result_t         result_eval,
        int64_t                   idata_split,
        ggml_opt_epoch_callback   callback_train,
        ggml_opt_epoch_callback   callback_eval) {
    const uint32_t n_ctx    = this->n_ctx();
    const uint32_t n_batch  = std::min(cparams.n_batch,  n_ctx);
    const uint32_t n_ubatch = std::min(cparams.n_ubatch, n_batch);
    const  int64_t ndata    = ggml_opt_dataset_ndata(dataset);

    GGML_ASSERT(idata_split >= 0);
    GGML_ASSERT(idata_split <= ndata);

    const uint32_t ubatch_per_ctx = n_ctx / n_ubatch;

    llama_batch_ext batch(this);
    std::vector<llama_token>        tokens(n_ctx);
    std::vector<llama_token> labels_sparse(n_ctx);

    int64_t idata = 0;

    int64_t t_loop_start = ggml_time_us();
    int64_t ndata_in_loop = idata_split*ubatch_per_ctx;
    for (; idata < idata_split; ++idata) {
        constexpr bool train = true;
        const int64_t idata_in_loop = idata*ubatch_per_ctx;

        ggml_opt_dataset_get_batch_host(dataset, tokens.data(), n_ctx*sizeof(llama_token), labels_sparse.data(), idata);
        opt_epoch_iter(dataset, result_train, tokens, labels_sparse, batch,
            callback_train, train, idata_in_loop, ndata_in_loop, t_loop_start);
    }

    t_loop_start = ggml_time_us();
    ndata_in_loop = (ndata - idata_split)*ubatch_per_ctx;
    for (; idata < ndata; ++idata) {
        constexpr bool train = false;
        const int64_t idata_in_loop = (idata - idata_split)*ubatch_per_ctx;

        ggml_opt_dataset_get_batch_host(dataset, tokens.data(), n_ctx*sizeof(llama_token), labels_sparse.data(), idata);
        opt_epoch_iter(dataset, result_eval, tokens, labels_sparse, batch,
            callback_eval, train, idata_in_loop, ndata_in_loop, t_loop_start);
    }
}

//
// interface implementation
//

llama_context_params llama_context_default_params() {
    llama_context_params result = {
        /*.n_ctx                       =*/ 512,
        /*.n_batch                     =*/ 2048,
        /*.n_ubatch                    =*/ 512,
        /*.n_seq_max                   =*/ 1,
        /*.n_rs_seq                    =*/ 0,
        /*.n_outputs_max               =*/ 0,
        /*.n_outputs_max_per_seq       =*/ 1,
        /*.n_threads                   =*/ GGML_DEFAULT_N_THREADS, // TODO: better default
        /*.n_threads_batch             =*/ GGML_DEFAULT_N_THREADS,
        /*.ctx_type                    =*/ LLAMA_CONTEXT_TYPE_DEFAULT,
        /*.rope_scaling_type           =*/ LLAMA_ROPE_SCALING_TYPE_UNSPECIFIED,
        /*.pooling_type                =*/ LLAMA_POOLING_TYPE_UNSPECIFIED,
        /*.attention_type              =*/ LLAMA_ATTENTION_TYPE_UNSPECIFIED,
        /*.flash_attn_type             =*/ LLAMA_FLASH_ATTN_TYPE_AUTO,
        /*.mtp_hnorm_type              =*/ LLAMA_MTP_HNORM_TYPE_AUTO,
        /*.rope_freq_base              =*/ 0.0f,
        /*.rope_freq_scale             =*/ 0.0f,
        /*.yarn_ext_factor             =*/ -1.0f,
        /*.yarn_attn_factor            =*/ -1.0f,
        /*.yarn_beta_fast              =*/ -1.0f,
        /*.yarn_beta_slow              =*/ -1.0f,
        /*.yarn_orig_ctx               =*/ 0,
        /*.cb_eval                     =*/ nullptr,
        /*.cb_eval_user_data           =*/ nullptr,
        /*.type_k                      =*/ GGML_TYPE_F16,
        /*.type_v                      =*/ GGML_TYPE_F16,
        /*.moe_cache_size              =*/ 0,
        /*.moe_cache_cpu_share         =*/ 0.0f,
        /*.abort_callback              =*/ nullptr,
        /*.abort_callback_data         =*/ nullptr,
        /*.embeddings                  =*/ false,
        /*.offload_kqv                 =*/ true,
        /*.no_perf                     =*/ true,
        /*.op_offload                  =*/ true,
        /*.swa_full                    =*/ true,
        /*.kv_unified                  =*/ false,
        /*.ubatch_one_seq              =*/ false,
        /*.sched_invariant             =*/ false,
        /*.sampler                     =*/ nullptr,
        /*.n_sampler                   =*/ 0,
        /*.ctx_other                   =*/ nullptr,
    };

    return result;
}

llama_context * llama_init_from_model(
                 llama_model * model,
        llama_context_params   params) {
    if (!model) {
        LLAMA_LOG_ERROR("%s: model cannot be NULL\n", __func__);
        return nullptr;
    }

    if (params.n_batch == 0 && params.n_ubatch == 0) {
        LLAMA_LOG_ERROR("%s: n_batch and n_ubatch cannot both be zero\n", __func__);
        return nullptr;
    }

    if (params.n_ctx == 0 && model->hparams.n_ctx_train == 0) {
        LLAMA_LOG_ERROR("%s: n_ctx and model->hparams.n_ctx_train cannot both be zero\n", __func__);
        return nullptr;
    }

    if (params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_DISABLED && model->arch == LLM_ARCH_GROK) {
        LLAMA_LOG_WARN("%s: flash_attn is not compatible with Grok - forcing off\n", __func__);
        params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    }

    if (model->split_mode() == LLAMA_SPLIT_MODE_TENSOR) {
        if (params.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_AUTO) {
            LLAMA_LOG_INFO("%s: enabling flash_attn since it is required for SPLIT_MODE_TENSOR\n", __func__);
            params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        }
        if (params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_ENABLED) {
            LLAMA_LOG_ERROR("%s: SPLIT_MODE_TENSOR requires flash_attn to be enabled\n", __func__);
            return nullptr;
        }
        if (model->get_split_state_ud.n_devices == 1) {
            LLAMA_LOG_WARN("%s: SPLIT_MODE_TENSOR being used for a single device is not recommended\n", __func__);
        }
    }

    if ((model->hparams.is_mla() || model->arch == LLM_ARCH_DEEPSEEK4 || model->arch == LLM_ARCH_DEEPSEEK41) && params.type_k != params.type_v) {
        LLAMA_LOG_ERROR("%s: model does not support different K (%s) and V (%s) cache types\n", __func__, ggml_type_name(params.type_k), ggml_type_name(params.type_v));
        return nullptr;
    }

    const bool fp8_cache = params.type_k == GGML_TYPE_F8_E4M3 || params.type_v == GGML_TYPE_F8_E4M3;
    // Direct cache consumers do not use the shared attention scaling helpers.
    if (fp8_cache && (model->hparams.is_mla() ||
            model->arch == LLM_ARCH_DEEPSEEK32 ||
            model->arch == LLM_ARCH_DEEPSEEK4 ||
            model->arch == LLM_ARCH_DEEPSEEK41 ||
            model->arch == LLM_ARCH_GLM_DSA ||
            model->arch == LLM_ARCH_GLM5_NEXT ||
            model->arch == LLM_ARCH_DOTS3NOTE ||
            model->arch == LLM_ARCH_MISTRAL_LARGE4 ||
            model->arch == LLM_ARCH_HY_V4 ||
            model->arch == LLM_ARCH_MINIMAX_M3 ||
            model->arch == LLM_ARCH_QWEN4EXP ||
            model->arch == LLM_ARCH_DFLASH)) {
        LLAMA_LOG_ERROR("%s: FP8 cache is not supported for architecture '%s'\n", __func__, llm_arch_name(model->arch));
        return nullptr;
    }

    if (fp8_cache) {
        for (uint32_t il = 0; il < model->hparams.n_layer_all; ++il) {
            if (!model->hparams.has_kv(il)) {
                continue;
            }

            for (ggml_tensor * scale : { model->layers[il].k_cache_s, model->layers[il].v_cache_s }) {
                if (!scale || !scale->data) {
                    continue;
                }

                float value;
                ggml_backend_tensor_get(scale, &value, 0, sizeof(value));
                if (!std::isfinite(value) || value == 0.0f) {
                    LLAMA_LOG_ERROR("%s: FP8 cache scale '%s' must be finite and nonzero\n", __func__, ggml_get_name(scale));
                    return nullptr;
                }
            }
        }
    }

    if (ggml_is_quantized(params.type_v) && params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_ENABLED) {
        if (params.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_AUTO) {
            LLAMA_LOG_INFO("%s: enabling flash_attn since it is required for quantized V cache\n", __func__);
            params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        }
        if (params.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_DISABLED) {
            LLAMA_LOG_ERROR("%s: quantized V cache requires flash_attn to be enabled\n", __func__);
            return nullptr;
        }
    }

    if (params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_DISABLED && ggml_is_quantized(params.type_k)) {
        const uint32_t blck_size = ggml_blck_size(params.type_k);
        for (uint32_t il = 0; il < model->hparams.n_layer(); ++il) {
            if (model->hparams.n_embd_head_k(il) % blck_size != 0) {
                LLAMA_LOG_ERROR("%s: K cache type %s with block size %u does not divide n_embd_head_k=%u\n",
                    __func__, ggml_type_name(params.type_k), blck_size, model->hparams.n_embd_head_k(il));
                return nullptr;
            }
        }
    }

    if (params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_DISABLED && ggml_is_quantized(params.type_v)) {
        const uint32_t blck_size = ggml_blck_size(params.type_v);
        for (uint32_t il = 0; il < model->hparams.n_layer(); ++il) {
            if (model->hparams.n_embd_head_v(il) % blck_size != 0) {
                LLAMA_LOG_ERROR("%s: V cache type %s with block size %u does not divide n_embd_head_v=%u\n",
                    __func__, ggml_type_name(params.type_v), blck_size, model->hparams.n_embd_head_v(il));
                return nullptr;
            }
        }
    }

    if (params.pooling_type != LLAMA_POOLING_TYPE_UNSPECIFIED &&
        params.pooling_type != model->hparams.pooling_type) {
        //user-specified pooling-type is different from the model default
        LLAMA_LOG_WARN("%s: model default pooling_type is [%d], but [%d] was specified\n", __func__,
                       model->hparams.pooling_type, params.pooling_type);
    }

    // see llama_embeddings_refused (qwen4exp target contexts)
    if (params.embeddings && llama_embeddings_refused(model->arch, params.ctx_type)) {
        LLAMA_LOG_ERROR("%s: embeddings (any pooling type) are not supported for architecture '%s'\n", __func__, llm_arch_name(model->arch));
        return nullptr;
    }

    // router_layer >= 0 means n_layer_nextn is repurposed for a router layer, not real MTP
    if (params.ctx_type == LLAMA_CONTEXT_TYPE_MTP &&
        (model->hparams.n_layer_nextn == 0 || model->hparams.router_layer >= 0)) {
        LLAMA_LOG_WARN("%s: context type MTP requested but model doesn't contain MTP layers\n", __func__);
        return nullptr;
    }

    try {
        auto * ctx = new llama_context(*model, params);
        const auto & cparams = ctx->get_cparams();

        if (cparams.rope_scaling_type == LLAMA_ROPE_SCALING_TYPE_YARN && cparams.rope_freq_scale != model->hparams.rope_freq_scale_train) {
            LLAMA_LOG_INFO("%s: custom YaRN scaling detected, re-adjusting n_ctx_train(%u)...\n", __func__, model->hparams.n_ctx_train);
            model->hparams.n_ctx_train = cparams.n_ctx_orig_yarn / cparams.rope_freq_scale;
            LLAMA_LOG_INFO("%s: n_ctx_train adjusted to %u\n", __func__, model->hparams.n_ctx_train);
        }

        return ctx;
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: failed to initialize the context: %s\n", __func__, err.what());
    }

    return nullptr;
}

void llama_free(llama_context * ctx) {
    delete ctx;
}

uint32_t llama_n_ctx(const llama_context * ctx) {
    return ctx->n_ctx();
}

uint32_t llama_n_ctx_seq(const llama_context * ctx) {
    return ctx->n_ctx_seq();
}

uint32_t llama_n_batch(const llama_context * ctx) {
    return ctx->n_batch();
}

uint32_t llama_n_ubatch(const llama_context * ctx) {
    return ctx->n_ubatch();
}

bool llama_set_sched_piece(llama_context * ctx, uint32_t piece) {
    return ctx && ctx->set_sched_piece(piece);
}

uint32_t llama_n_seq_max(const llama_context * ctx) {
    return ctx->n_seq_max();
}

uint32_t llama_n_rs_seq(const llama_context * ctx) {
    return ctx->get_cparams().n_rs_seq;
}

llama_mtp_hnorm_type llama_get_mtp_hnorm_type(const llama_context * ctx) {
    return ctx->get_cparams().mtp_hnorm_type;
}

const llama_model * llama_get_model(const llama_context * ctx) {
    return &ctx->get_model();
}

enum llama_pooling_type llama_pooling_type(const llama_context * ctx) {
    return ctx->pooling_type();
}

void llama_attach_threadpool(
            llama_context * ctx,
        ggml_threadpool_t   threadpool,
        ggml_threadpool_t   threadpool_batch) {
    ctx->attach_threadpool(threadpool, threadpool_batch);
}

void llama_detach_threadpool(llama_context * ctx) {
    ctx->detach_threadpool();
}

void llama_set_n_threads(llama_context * ctx, int32_t n_threads, int32_t n_threads_batch) {
    ctx->set_n_threads(n_threads, n_threads_batch);
}

int32_t llama_n_threads(llama_context * ctx) {
    return ctx->n_threads();
}

int32_t llama_n_threads_batch(llama_context * ctx) {
    return ctx->n_threads_batch();
}

void llama_set_abort_callback(llama_context * ctx, bool (*abort_callback)(void * data), void * abort_callback_data) {
    ctx->set_abort_callback(abort_callback, abort_callback_data);
}

void llama_set_embeddings(llama_context * ctx, bool embeddings) {
    ctx->set_embeddings(embeddings);
}

void llama_set_causal_attn(llama_context * ctx, bool causal_attn) {
    ctx->set_causal_attn(causal_attn);
}

bool llama_get_causal_attn(const llama_context * ctx) {
    return ctx->get_causal_attn();
}

void llama_synchronize(llama_context * ctx) {
    ctx->synchronize();
}

float * llama_get_logits(llama_context * ctx) {
    ctx->synchronize();

    return ctx->get_logits();
}

float * llama_get_logits_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    float * res = nullptr;

    res = ctx->get_sampled_logits_ith(i);

    if (!res) {
        res = ctx->get_logits_ith(i);
    }

    return res;
}

float * llama_get_embeddings(llama_context * ctx) {
    ctx->synchronize();

    return ctx->get_embeddings();
}

float * llama_get_embeddings_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return ctx->get_embeddings_ith(i);
}

float * llama_get_embeddings_seq(llama_context * ctx, llama_seq_id seq_id) {
    ctx->synchronize();

    return ctx->get_embeddings_seq(seq_id);
}

void llama_set_embeddings_nextn(llama_context * ctx, bool value, bool masked) {
    ctx->set_embeddings_nextn(value, masked);
}

bool llama_set_embeddings_nextn_dev(llama_context * ctx, bool value) {
    return ctx->set_embeddings_nextn_dev(value);
}

bool llama_get_embeddings_nextn_rows(llama_context * ctx, int64_t row0, int64_t n_rows, float * out) {
    return ctx->get_h_nextn_rows(row0, n_rows, out);
}

bool llama_set_embeddings_nextn_rows(llama_context * ctx, int64_t row0, int64_t n_rows, const float * data) {
    return ctx->set_h_nextn_rows(row0, n_rows, data);
}

bool llama_set_ctx_state_src(llama_context * ctx, llama_context * ctx_src) {
    return ctx->set_ctx_state_src(ctx_src);
}

bool llama_set_logits_rows(llama_context * ctx, const llama_token * rows, int32_t n_rows) {
    return ctx->set_logits_rows(-1, rows, n_rows);
}

bool llama_set_logits_rows_seq(llama_context * ctx, llama_seq_id seq_id, const llama_token * rows, int32_t n_rows) {
    return ctx->set_logits_rows(seq_id, rows, n_rows);
}

void llama_set_embeddings_layer_inp_dev(llama_context * ctx, bool value) {
    ctx->set_embeddings_layer_inp_dev(value);
}

bool llama_supports_embd_row(const llama_context * ctx) {
    return ctx->supports_embd_row();
}

void llama_set_embeddings_layer_inp(llama_context * ctx, uint32_t lid, bool value) {
    ctx->set_embeddings_layer_inp(lid, value);
}

void llama_set_nextn_layer_offset(llama_context * ctx, int32_t offset) {
    ctx->set_nextn_layer_offset(offset);
}

llama_memory_t llama_get_memory(const struct llama_context * ctx) {
    if (!ctx) {
        return nullptr;
    }

    return ctx->get_memory();
}

float * llama_get_embeddings_nextn(llama_context * ctx) {
    ctx->synchronize();

    return ctx->get_embeddings_nextn();
}

float * llama_get_embeddings_nextn_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return ctx->get_embeddings_nextn_ith(i);
}

float * llama_get_embeddings_layer_inp(llama_context * ctx, uint32_t lid) {
    ctx->synchronize();

    return ctx->get_embeddings_layer_inp(lid);
}

bool llama_set_sampler(llama_context * ctx, llama_seq_id seq_id, llama_sampler * smpl) {
    return ctx->set_sampler(seq_id, smpl);
}

llama_token llama_get_sampled_token_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return ctx->get_sampled_token_ith(i);
}

float * llama_get_sampled_probs_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return ctx->get_sampled_probs_ith(i);
}

float * llama_get_sampled_logits_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return ctx->get_sampled_logits_ith(i);
}

llama_token * llama_get_sampled_candidates_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return const_cast<llama_token *>(ctx->get_sampled_candidates_ith(i));
}

uint32_t llama_get_sampled_candidates_count_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return static_cast<uint32_t>(ctx->get_sampled_candidates_count(i));
}

uint32_t llama_get_sampled_logits_count_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return static_cast<uint32_t>(ctx->get_sampled_logits_count(i));
}

uint32_t llama_get_sampled_probs_count_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return static_cast<uint32_t>(ctx->get_sampled_probs_count(i));
}

struct ggml_cgraph * llama_graph_reserve(
        struct llama_context * ctx,
        uint32_t n_tokens,
        uint32_t n_seqs,
        uint32_t n_outputs) {
    auto memory = ctx->get_memory();
    llama_memory_context_ptr mctx;
    if (memory) {
        // a graph of one sequence takes the full context of one sequence, as the reserve states of the context do (init_full_alt): its
        // recurrent part spans one cell, as such a ubatch does in decode (the replay ubatch of gdn_replay is built on one cell only)
        auto * mem_hyb = n_seqs == 1 ? dynamic_cast<llama_memory_hybrid *>(memory) : nullptr;
        mctx = mem_hyb ? mem_hyb->init_full_one_seq() : memory->init_full();
    }
    return ctx->graph_reserve(n_tokens, n_seqs, n_outputs, mctx.get());
}

// llama adapter API

int32_t llama_set_adapters_lora(
            llama_context * ctx,
            llama_adapter_lora ** adapters,
            size_t n_adapters,
            float * scales) {
    if (adapters == nullptr || scales == nullptr) {
        GGML_ASSERT(n_adapters == 0 && "invalid llama_set_adapters_lora call");
    }

    ctx->set_adapters_lora(adapters, n_adapters, scales);

    return 0;
}

int32_t llama_set_adapter_cvec(
        llama_context * ctx,
          const float * data,
               size_t   len,
              int32_t   n_embd,
              int32_t   il_start,
              int32_t   il_end) {
    bool res = ctx->set_adapter_cvec(data, len, n_embd, il_start, il_end);

    return res ? 0 : -1;
}

//
// memory
//

void llama_memory_clear(llama_memory_t mem, bool data) {
    if (!mem) {
        return;
    }

    mem->clear(data);
}

bool llama_memory_seq_rm(
        llama_memory_t mem,
          llama_seq_id seq_id,
             llama_pos p0,
             llama_pos p1) {
    if (!mem) {
        return true;
    }

    return mem->seq_rm(seq_id, p0, p1);
}

void llama_memory_seq_cp(
        llama_memory_t mem,
          llama_seq_id seq_id_src,
          llama_seq_id seq_id_dst,
             llama_pos p0,
             llama_pos p1) {
    if (!mem) {
        return;
    }

    mem->seq_cp(seq_id_src, seq_id_dst, p0, p1);
}

void llama_memory_seq_keep(
        llama_memory_t mem,
          llama_seq_id seq_id) {
    if (!mem) {
        return;
    }

    mem->seq_keep(seq_id);
}

void llama_memory_seq_add(
        llama_memory_t mem,
          llama_seq_id seq_id,
             llama_pos p0,
             llama_pos p1,
             llama_pos delta) {
    if (!mem) {
        return;
    }

    mem->seq_add(seq_id, p0, p1, delta);
}

void llama_memory_seq_div(
        llama_memory_t mem,
          llama_seq_id seq_id,
             llama_pos p0,
             llama_pos p1,
                   int d) {
    if (!mem) {
        return;
    }

    mem->seq_div(seq_id, p0, p1, d);
}

llama_pos llama_memory_seq_pos_min(
        llama_memory_t mem,
          llama_seq_id seq_id) {
    if (!mem) {
        return -1;
    }

    return mem->seq_pos_min(seq_id);
}

llama_pos llama_memory_seq_pos_max(
        llama_memory_t mem,
          llama_seq_id seq_id) {
    if (!mem) {
        return -1;
    }

    return mem->seq_pos_max(seq_id);
}

bool llama_memory_seq_ends_at(
        llama_memory_t mem,
          llama_seq_id seq_id,
             llama_pos pos_end) {
    if (!mem) {
        return pos_end == -1;
    }

    return mem->seq_ends_at(seq_id, pos_end);
}

bool llama_memory_can_shift(llama_memory_t mem) {
    if (!mem) {
        return false;
    }

    return mem->get_can_shift();
}

// llama state API

// Returns the *actual* size of the state.
// Intended to be used when saving to state to a buffer.
size_t llama_state_get_size(llama_context * ctx) {
    return ctx->state_get_size();
}

size_t llama_state_get_data(llama_context * ctx, uint8_t * dst, size_t size) {
    // before synchronize: an unusable context does no work
    if (ctx->state_refused(__func__)) {
        return 0;
    }

    ctx->synchronize();

    return ctx->state_get_data(dst, size);
}

// Sets the state reading from the specified source address
size_t llama_state_set_data(llama_context * ctx, const uint8_t * src, size_t size) {
    if (ctx->state_refused(__func__)) {
        return 0;
    }

    ctx->synchronize();

    return ctx->state_set_data(src, size);
}

bool llama_state_load_file(llama_context * ctx, const char * path_session, llama_token * tokens_out, size_t n_token_capacity, size_t * n_token_count_out) {
    if (ctx->state_refused(__func__)) {
        return false;
    }

    ctx->synchronize();

    try {
        return ctx->state_load_file(path_session, tokens_out, n_token_capacity, n_token_count_out);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error loading session file: %s\n", __func__, err.what());
        return false;
    }
}

bool llama_state_save_file(llama_context * ctx, const char * path_session, const llama_token * tokens, size_t n_token_count) {
    if (ctx->state_refused(__func__)) {
        return false;
    }

    ctx->synchronize();

    try {
        return ctx->state_save_file(path_session, tokens, n_token_count);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error saving session file: %s\n", __func__, err.what());
        return false;
    }
}

size_t llama_state_seq_get_size(llama_context * ctx, llama_seq_id seq_id) {
    return llama_state_seq_get_size_ext(ctx, seq_id, 0);
}

size_t llama_state_seq_get_data(llama_context * ctx, uint8_t * dst, size_t size, llama_seq_id seq_id) {
    return llama_state_seq_get_data_ext(ctx, dst, size, seq_id, 0);
}

size_t llama_state_seq_set_data(llama_context * ctx, const uint8_t * src, size_t size, llama_seq_id seq_id) {
    return llama_state_seq_set_data_ext(ctx, src, size, seq_id, 0);
}

size_t llama_state_seq_get_size_ext(llama_context * ctx, llama_seq_id seq_id, llama_state_seq_flags flags) {
    return ctx->state_seq_get_size(seq_id, flags);
}

size_t llama_state_seq_get_data_ext(llama_context * ctx, uint8_t * dst, size_t size, llama_seq_id seq_id, llama_state_seq_flags flags) {
    if (ctx->state_refused(__func__)) {
        return 0;
    }

    ctx->synchronize();

    return ctx->state_seq_get_data(seq_id, dst, size, flags);
}
size_t llama_state_seq_set_data_ext(llama_context * ctx, const uint8_t * src, size_t size, llama_seq_id seq_id, llama_state_seq_flags flags) {
    if (ctx->state_refused(__func__)) {
        return 0;
    }

    ctx->synchronize();

    return ctx->state_seq_set_data(seq_id, src, size, flags);
}

size_t llama_state_seq_get_data_blocks(llama_context * ctx, uint8_t * const * blocks, size_t block_size, size_t size, llama_seq_id seq_id, llama_state_seq_flags flags) {
    if (ctx->state_refused(__func__)) {
        return 0;
    }

    ctx->synchronize();

    return ctx->state_seq_get_data_blocks(seq_id, blocks, block_size, size, flags);
}

size_t llama_state_seq_set_data_blocks(llama_context * ctx, const uint8_t * const * blocks, size_t block_size, size_t size, llama_seq_id seq_id, llama_state_seq_flags flags) {
    if (ctx->state_refused(__func__)) {
        return 0;
    }

    ctx->synchronize();

    return ctx->state_seq_set_data_blocks(seq_id, blocks, block_size, size, flags);
}

bool llama_state_staging_reserve(llama_context * ctx) {
    return ctx != nullptr && !ctx->state_refused(__func__) && ctx->state_staging_reserve();
}

size_t llama_state_seq_save_file(llama_context * ctx, const char * filepath, llama_seq_id seq_id, const llama_token * tokens, size_t n_token_count) {
    if (ctx->state_refused(__func__)) {
        return 0;
    }

    ctx->synchronize();

    try {
        return ctx->state_seq_save_file(seq_id, filepath, tokens, n_token_count);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error saving sequence state file: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_state_seq_load_file(llama_context * ctx, const char * filepath, llama_seq_id dest_seq_id, llama_token * tokens_out, size_t n_token_capacity, size_t * n_token_count_out) {
    if (ctx->state_refused(__func__)) {
        return 0;
    }

    ctx->synchronize();

    try {
        return ctx->state_seq_load_file(dest_seq_id, filepath, tokens_out, n_token_capacity, n_token_count_out);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error loading sequence state file: %s\n", __func__, err.what());
        return 0;
    }
}

// compat: llama_batch -> llama_batch_ext -> encode/decode

int llama_context::encode(const llama_batch & batch_inp) {
    // before the conversion reads the memory
    if (!usable()) {
        log_unusable(__func__);
        return -3;
    }

    llama_batch_compat compat(this, batch_inp, model.hparams.n_embd_inp_enc());
    return encode(*compat.batch_ext);
}

int llama_context::decode(const llama_batch & batch_inp) {
    // before the conversion reads the memory
    if (!usable()) {
        log_unusable(__func__);
        return -3;
    }

    llama_batch_compat compat(this, batch_inp);
    return decode(*compat.batch_ext);
}

///

int32_t llama_encode(
        llama_context * ctx,
          llama_batch   batch) {
    const int ret = ctx->encode(batch);
    if (ret != 0) {
        LLAMA_LOG_ERROR("%s: failed to encode, ret = %d\n", __func__, ret);
    }

    return ret;
}

bool llama_context_usable(const llama_context * ctx) {
    return ctx->usable();
}

int32_t llama_decode(
        llama_context * ctx,
          llama_batch   batch) {
    const int ret = ctx->decode(batch);
    if (ret != 0 && ret != 1) {
        LLAMA_LOG_ERROR("%s: failed to decode, ret = %d\n", __func__, ret);
    }

    return ret;
}

//
// perf
//

llama_perf_context_data llama_perf_context(const llama_context * ctx) {
    llama_perf_context_data data = {};

    if (ctx == nullptr) {
        return data;
    }

    data = ctx->perf_get_data();

    return data;
}

void llama_perf_context_print(const llama_context * ctx) {
    const auto data = llama_perf_context(ctx);

    const double t_end_ms = 1e-3 * ggml_time_us();

    LLAMA_LOG_INFO("%s:        load time = %10.2f ms\n", __func__, data.t_load_ms);
    LLAMA_LOG_INFO("%s: prompt eval time = %10.2f ms / %5d tokens (%8.2f ms per token, %8.2f tokens per second)\n",
            __func__, data.t_p_eval_ms, data.n_p_eval, data.t_p_eval_ms / data.n_p_eval, 1e3 / data.t_p_eval_ms * data.n_p_eval);
    LLAMA_LOG_INFO("%s:        eval time = %10.2f ms / %5d runs   (%8.2f ms per token, %8.2f tokens per second)\n",
            __func__, data.t_eval_ms, data.n_eval, data.t_eval_ms / data.n_eval, 1e3 / data.t_eval_ms * data.n_eval);
    LLAMA_LOG_INFO("%s:       total time = %10.2f ms / %5d tokens\n", __func__, (t_end_ms - data.t_start_ms), (data.n_p_eval + data.n_eval));
    LLAMA_LOG_INFO("%s:    graphs reused = %10d\n", __func__, data.n_reused);
    LLAMA_LOG_INFO("%s:   graph reallocs = %10d    / %5d        (same size) / (changed size)\n", __func__, data.n_reallocs_same, data.n_reallocs_diff);
}

void llama_perf_context_reset(llama_context * ctx) {
    ctx->perf_reset();
}

//
// training
//

bool llama_opt_param_filter_all(const struct ggml_tensor * tensor, void * userdata) {
    GGML_UNUSED(tensor);
    GGML_UNUSED(userdata);
    return true;
}

void llama_opt_init(struct llama_context * ctx, struct llama_model * model, struct llama_opt_params lopt_params) {
    ctx->opt_init(model, lopt_params);
}

void llama_opt_epoch(
        struct llama_context    * ctx,
        ggml_opt_dataset_t        dataset,
        ggml_opt_result_t         result_train,
        ggml_opt_result_t         result_eval,
        int64_t                   idata_split,
        ggml_opt_epoch_callback   callback_train,
        ggml_opt_epoch_callback   callback_eval) {
    ctx->opt_epoch(
        dataset,
        result_train,
        result_eval,
        idata_split,
        callback_train,
        callback_eval);
}

int32_t llama_process(llama_context * ctx, llama_process_type type, llama_batch_ext * batch) {
    switch (type) {
        case LLAMA_PROCESS_TYPE_ENCODE: return ctx->encode(*batch);
        case LLAMA_PROCESS_TYPE_DECODE: return ctx->decode(*batch);
    }
    return -1;
}

//
// ext
//

llama_memory_breakdown llama_get_memory_breakdown(const struct llama_context * ctx) {
    return ctx->memory_breakdown();
}

llama_context * llama_get_ctx_other(struct llama_context * ctx) {
    return ctx->get_cparams().ctx_other;
}
