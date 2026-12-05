#include "models.h"
#include "llama-kv-cache.h"
#include "llama-memory-recurrent.h"

#include "ggml-kperf.h"

#include <algorithm>
#include <atomic>
#include <mutex>
#include <vector>

#ifdef GGML_HIP_GFX1103_FAST
#include "ggml-q35moe-ffn.h"
#include "ggml-qwen35-convpf.h"
#include "ggml-qwen35-decode.h"

#include <algorithm>
#include <cstring>
#include <utility>

// the fused ops exist on a single ROCm device only; returns that device if layer il is on it, else nullptr and the reason in why
// not with tensor overrides: an op next to a weight in host memory can go to the CPU backend, the new state is then lost
// rs: the op reads or writes the recurrent state, it does not keep the copies for a rollback
static ggml_backend_dev_t q35moe_rocm_dev(const llama_cparams & cparams, const llama_model & model, const llama_adapter_loras * loras,
        const int il, const bool rs, const char ** why) {
    if (cparams.cb_eval) {
        *why = "an eval callback is set";
    } else if (cparams.optimizer_graph) {
        *why = "the graph is for training";
    } else if (!loras->empty()) {
        *why = "a LoRA adapter is in use";
    } else if (model.devices.size() != 1 || model.devices.front().is_meta) {
        *why = "the model is not on one plain device";
    } else if (model.has_tensor_overrides()) {
        *why = "tensor overrides are set (-ot, --cpu-moe)";
    } else if (model.split_mode() != LLAMA_SPLIT_MODE_NONE && model.split_mode() != LLAMA_SPLIT_MODE_LAYER) {
        *why = "the split mode is not none or layer";
    } else if (std::strcmp(ggml_backend_reg_name(ggml_backend_dev_backend_reg(model.devices.front().dev)), "ROCm") != 0) {
        *why = "the device is not a ROCm device";
    } else if (rs && cparams.n_rs_seq != 0) {
        *why = "n_rs_seq > 0 (state rollback for speculative decoding)";
    } else if (model.dev_layer(il) != model.devices.front().dev) {
        *why = "the block is not on the device";
    } else {
        return model.devices.front().dev;
    }
    return nullptr;
}

// a kperf entry that is on but cannot act in this context goes to the log, once per entry and reason (both are string literals)
static void q35moe_log_off(const char * switches, const char * why) {
    static std::mutex mutex;
    static std::vector<std::pair<const char *, const char *>> seen;
    std::lock_guard<std::mutex> lock(mutex);
    for (const auto & s : seen) {
        if (s.first == switches && s.second == why) {
            return;
        }
    }
    seen.emplace_back(switches, why);
    LLAMA_LOG_WARN("qwen35moe: no effect of %s: %s\n", switches, why);
}

// qwen35moe.gluq8: the backend may compute the SwiGLU of the routed experts inside the down product, which then never writes the F32
// SwiGLU output. Only nodes marked here take that path, and only where q35moe_rocm_dev() passes: an eval callback (it refuses them) may
// read the output (llama-imatrix reads the input of every MUL_MAT_ID). The nodes of build_moe_ffn() are the graph nodes from n_before on.
static void q35moe_gluq8_mark(ggml_cgraph * gf, const int n_before, const ggml_tensor * down_exps, const llama_cparams & cparams,
        const llama_model & model, const llama_adapter_loras * loras, const int il) {
    if (!ggml_kperf_on(GGML_KPERF_QWEN35MOE_GLUQ8)) {
        return;
    }
    const char * why = nullptr;
    if (!q35moe_rocm_dev(cparams, model, loras, il, false, &why)) {
        q35moe_log_off("qwen35moe.gluq8", why);
        return;
    }
    for (int k = n_before; k < ggml_graph_n_nodes(gf); ++k) {
        ggml_tensor * node = ggml_graph_node(gf, k);
        if (node->op == GGML_OP_MUL_MAT_ID && node->src[0] == down_exps && node->src[1]->op == GGML_OP_GLU) {
            ggml_q35moe_fuse_mark(node->src[1]);
        }
    }
}

// qwen35moe.gdnpf: a ubatch of more than n_rs_seq + 1 tokens per sequence. The memory takes no rollback after it
// (llama_memory_recurrent::find_slot() sets rs_max to 0), so the recurrent blocks write slot 0 only, and the delta net node is marked for its prompt kernel
static bool q35moe_gdnpf(const llama_cparams & cparams, const llama_model & model, const llama_adapter_loras * loras,
        const int il, const int64_t n_seq_tokens) {
    if (cparams.rs_replay || !ggml_q35moe_gdnpf_enabled() || n_seq_tokens <= (int64_t) cparams.n_rs_seq + 1) {
        return false;
    }
    const char * why = nullptr;
    if (!q35moe_rocm_dev(cparams, model, loras, il, false, &why)) {
        q35moe_log_off("qwen35moe.gdnpf", why);
        return false;
    }
    static std::atomic<bool> logged[2];
    const bool rs = cparams.n_rs_seq > 0;
    if (!logged[rs].exchange(true)) {
        LLAMA_LOG_INFO("qwen35moe: qwen35moe.gdnpf: delta net prompt kernel for ubatches of more than %u tokens per sequence%s\n",
            cparams.n_rs_seq + 1, rs ? ", they write rollback slot 0 only" : "");
    }
    return true;
}

// A prompt ubatch of n_tokens tokens builds some nodes earlier, so that the backend finds the nodes of a fused kernel next to each other.
// The order changes no value.
//   qwen35moe.ffntail: the shared expert before the routed experts (weighted sum, shared expert gate and adds, q35moe-ffntail.cuh)
//   qwen35moe.pfq8:    the joint projection and the gate z of a delta net block first (gated norm with its Q8_1 copy, q35moe-pfq8.cuh)
// Other prompt entries use the same conditions for their marks (64 tokens, no eval callback).
static bool q35moe_prompt_order(const ggml_kperf entry, const char * name, const llama_cparams & cparams, const llama_model & model,
        const llama_adapter_loras * loras, const int il, const int64_t n_tokens) {
    if (!ggml_kperf_on(entry) || n_tokens < 64) {
        return false;
    }
    const char * why = nullptr;
    if (!q35moe_rocm_dev(cparams, model, loras, il, false, &why)) {
        q35moe_log_off(name, why);
        return false;
    }
    return true;
}

// qwen35moe.shgluq8: in a prompt ubatch the SwiGLU of the shared expert may be computed inside its down product, which then reads gate and up
static void q35moe_shgluq8_mark(ggml_tensor * down, const ggml_tensor * w_down, const llama_cparams & cparams, const llama_model & model,
        const llama_adapter_loras * loras, const int il, const int64_t n_tokens) {
    if (down->op == GGML_OP_MUL_MAT && down->src[0] == w_down && down->src[1]->op == GGML_OP_GLU &&
            q35moe_prompt_order(GGML_KPERF_QWEN35MOE_SHGLUQ8, "qwen35moe.shgluq8", cparams, model, loras, il, n_tokens)) {
        ggml_q35moe_fuse_mark(down->src[1]);
    }
}

// qwen35moe.attnpre: the RMS_NORM of the attention q or k of a prompt ubatch, for the kernel that also runs the MUL, the RoPE and the Hadamard
// product after it (q35moe-attnpre.cuh); normed is the MUL by the norm weight
static void q35moe_attnpre_mark(ggml_tensor * normed, const llama_cparams & cparams, const llama_model & model, const llama_adapter_loras * loras,
        const int il, const int64_t n_tokens) {
    if (normed->op == GGML_OP_MUL && normed->src[0]->op == GGML_OP_RMS_NORM &&
            q35moe_prompt_order(GGML_KPERF_QWEN35MOE_ATTNPRE, "qwen35moe.attnpre", cparams, model, loras, il, n_tokens)) {
        ggml_q35moe_fuse_mark_entry(normed->src[0], GGML_KPERF_QWEN35MOE_ATTNPRE);
    }
}

// Fewer launches in a decode batch of up to 8 tokens (q35moe-lfuse.cuh). The backend fuses a node with the nodes next to it only if it is
// marked here, so a fused kernel that does not write an intermediate node never runs where an eval callback could read that node.
//   qwen35moe.decq8:   the MUL of a block norm, the MUL of the attention gate, the gated norm op: they also write the Q8_1 copy of their output
//   qwen35moe.addnorm: the ADD of the residual after the attention, with the RMS_NORM and MUL after it
//   qwen35moe.sumnorm: the feed-forward op of 2 to 4 tokens, with the RMS_NORM and MUL of the next block after it
//   qwen35moe.attnpost: the MUL of the attention gate, with the Hadamard product, the copy of the gate and its sigmoid before it
// entry2: a second entry that the mark is for
static void q35moe_lf_mark(ggml_tensor * node, const ggml_op op, const ggml_kperf entry, const char * name, const llama_cparams & cparams,
        const llama_model & model, const llama_adapter_loras * loras, const int il, const int64_t n_tokens, const ggml_kperf entry2 = GGML_KPERF_COUNT) {
    const bool on = ggml_kperf_on(entry) || (entry2 != GGML_KPERF_COUNT && ggml_kperf_on(entry2));
    if (node == nullptr || node->op != op || !on || n_tokens > 8) {
        return;
    }
    const char * why = nullptr;
    if (!q35moe_rocm_dev(cparams, model, loras, il, false, &why)) {
        q35moe_log_off(name, why);
        return;
    }
    ggml_q35moe_fuse_mark(node);
}
#endif

void llama_model_qwen35moe::load_arch_hparams(llama_model_loader & ml) {
    ml.get_key_or_arr(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, hparams.n_ff_exp_arr, hparams.n_layer_all, false);
    ml.get_key(LLM_KV_EXPERT_SHARED_FEED_FORWARD_LENGTH, hparams.n_ff_shexp, false);
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS,       hparams.f_norm_rms_eps);

    ml.get_key_or_arr(LLM_KV_ROPE_DIMENSION_SECTIONS,    hparams.rope_sections, 4, true);

    // Load linear attention (gated delta net) parameters
    ml.get_key(LLM_KV_SSM_CONV_KERNEL,    hparams.ssm_d_conv);
    ml.get_key(LLM_KV_SSM_INNER_SIZE,     hparams.ssm_d_inner);
    ml.get_key(LLM_KV_SSM_STATE_SIZE,     hparams.ssm_d_state);
    ml.get_key(LLM_KV_SSM_TIME_STEP_RANK, hparams.ssm_dt_rank);
    ml.get_key(LLM_KV_SSM_GROUP_COUNT,    hparams.ssm_n_group);

    // Mark recurrent layers (linear attention layers). MTP layers are dense
    // attention-only and must be flagged non-recurrent.
    if (!ml.get_key_or_arr(LLM_KV_ATTENTION_RECURRENT_LAYERS, hparams.is_recr_impl, hparams.n_layer_all, false)) {
        uint32_t full_attn_interval = 4;
        ml.get_key(LLM_KV_FULL_ATTENTION_INTERVAL, full_attn_interval, false);
        for (uint32_t i = 0; i < hparams.n_layer_all; ++i) {
            hparams.is_recr_impl[i] = (i < hparams.n_layer()) && ((i + 1) % full_attn_interval != 0);
        }
    }

    switch (hparams.n_layer()) {
        case 40: type = LLM_TYPE_35B_A3B; break;
        case 48: type = LLM_TYPE_122B_A10B; break;
        case 60: type = LLM_TYPE_397B_A17B; break;
        default: type = LLM_TYPE_UNKNOWN;
    }
}

void llama_model_qwen35moe::load_arch_tensors(llama_model_loader & ml) {
    LLAMA_LOAD_LOCALS;

    const auto nf = nextn_flags(ml);
    const int trunk_flags = nf.trunk;
    const int mtp_flags   = nf.mtp;

    tok_embd = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), { n_embd, n_vocab }, 0);

    // output
    output_norm = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM, "weight"), { n_embd }, 0);
    output = create_tensor(tn(LLM_TENSOR_OUTPUT, "weight"), { n_embd, n_vocab }, TENSOR_NOT_REQUIRED);

    // if output is NULL, init from the input tok embed
    if (output == NULL) {
        output = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), { n_embd, n_vocab }, TENSOR_DUPLICATED);
    }

    auto load_block_trunk = [&](int il, int flags) {
        auto & layer = layers[il];

        const int64_t n_ff_exp   = hparams.n_ff_exp() ? hparams.n_ff_exp() : n_ff / n_expert_used;
        const int64_t n_ff_shexp = hparams.n_ff_shexp ? hparams.n_ff_shexp : n_ff;

        // Calculate dimensions from hyperparameters
        const int64_t head_k_dim = hparams.ssm_d_state;
        const int64_t head_v_dim = hparams.ssm_d_state;
        const int64_t n_k_heads  = hparams.ssm_n_group;
        const int64_t n_v_heads  = hparams.ssm_dt_rank;
        const int64_t key_dim    = head_k_dim * n_k_heads;
        const int64_t value_dim  = head_v_dim * n_v_heads;
        const int64_t conv_dim   = key_dim * 2 + value_dim;

        layer.attn_norm      = create_tensor(tn(LLM_TENSOR_ATTN_NORM,      "weight", il), { n_embd }, flags);
        layer.attn_post_norm = create_tensor(tn(LLM_TENSOR_ATTN_POST_NORM, "weight", il), { n_embd }, flags);

        if (!hparams.is_recr(il)) {
            // Attention layers
            create_tensor_qkv(layer, il, n_embd, n_embd_head_k * n_head * 2, n_embd_k_gqa, n_embd_v_gqa, flags);
            layer.wo = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "weight", il), { n_embd_head_k * n_head, n_embd }, flags);

            // Q/K normalization for attention layers
            layer.attn_q_norm = create_tensor(tn(LLM_TENSOR_ATTN_Q_NORM, "weight", il), { n_embd_head_k }, flags);
            layer.attn_k_norm = create_tensor(tn(LLM_TENSOR_ATTN_K_NORM, "weight", il), { n_embd_head_k }, flags);
        } else {
            // Linear attention (gated delta net) specific tensors
            // Create tensors with calculated dimensions
            layer.wqkv           = create_tensor(tn(LLM_TENSOR_ATTN_QKV,       "weight", il), { n_embd, key_dim * 2 + value_dim }, TENSOR_NOT_REQUIRED);
            layer.wqkv_gate      = create_tensor(tn(LLM_TENSOR_ATTN_GATE,      "weight", il), { n_embd, value_dim }, TENSOR_NOT_REQUIRED);
            layer.ssm_conv1d     = create_tensor(tn(LLM_TENSOR_SSM_CONV1D,     "weight", il), { hparams.ssm_d_conv, conv_dim }, flags);
            layer.ssm_dt         = create_tensor(tn(LLM_TENSOR_SSM_DT,         "bias",   il), { hparams.ssm_dt_rank }, flags);
            layer.ssm_a          = create_tensor(tn(LLM_TENSOR_SSM_A_NOSCAN,             il), { hparams.ssm_dt_rank }, flags);
            layer.ssm_beta       = create_tensor(tn(LLM_TENSOR_SSM_BETA,       "weight", il), { n_embd, n_v_heads }, flags);
            layer.ssm_alpha      = create_tensor(tn(LLM_TENSOR_SSM_ALPHA,      "weight", il), { n_embd, n_v_heads }, flags);
            layer.ssm_norm       = create_tensor(tn(LLM_TENSOR_SSM_NORM,       "weight", il), { head_v_dim }, flags);
            layer.ssm_out        = create_tensor(tn(LLM_TENSOR_SSM_OUT,        "weight", il), { value_dim, n_embd }, flags);
        }

        // Routed experts
        layer.ffn_gate_inp  = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP,  "weight", il), { n_embd, n_expert }, flags);
        layer.ffn_down_exps = create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS, "weight", il), { n_ff_exp, n_embd, n_expert }, flags);
        create_tensor_gate_up_exps(layer, il, n_embd, n_ff_exp, n_expert, flags);

        // Shared experts
        layer.ffn_gate_inp_shexp = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP_SHEXP, "weight", il), { n_embd }, flags);
        layer.ffn_gate_shexp     = create_tensor(tn(LLM_TENSOR_FFN_GATE_SHEXP,     "weight", il), { n_embd, n_ff_shexp }, flags);
        layer.ffn_up_shexp       = create_tensor(tn(LLM_TENSOR_FFN_UP_SHEXP,       "weight", il), { n_embd, n_ff_shexp }, flags);
        layer.ffn_down_shexp     = create_tensor(tn(LLM_TENSOR_FFN_DOWN_SHEXP,     "weight", il), { n_ff_shexp, n_embd }, flags);
    };

    auto load_block_mtp = [&](int il) {
        auto & layer = layers[il];

        const int64_t n_ff_exp   = hparams.n_ff_exp() ? hparams.n_ff_exp() : n_ff / n_expert_used;
        const int64_t n_ff_shexp = hparams.n_ff_shexp ? hparams.n_ff_shexp : n_ff;

        // MTP block looks like a full-attention Qwen3.5 decoder block with MoE FFN.
        layer.attn_norm      = create_tensor(tn(LLM_TENSOR_ATTN_NORM,      "weight", il), { n_embd }, mtp_flags);
        layer.attn_post_norm = create_tensor(tn(LLM_TENSOR_ATTN_POST_NORM, "weight", il), { n_embd }, mtp_flags);

        create_tensor_qkv(layer, il, n_embd, n_embd_head_k * n_head * 2, n_embd_k_gqa, n_embd_v_gqa, mtp_flags);
        layer.wo          = create_tensor(tn(LLM_TENSOR_ATTN_OUT,    "weight", il), { n_embd_head_k * n_head, n_embd }, mtp_flags);
        layer.attn_q_norm = create_tensor(tn(LLM_TENSOR_ATTN_Q_NORM, "weight", il), { n_embd_head_k }, mtp_flags);
        layer.attn_k_norm = create_tensor(tn(LLM_TENSOR_ATTN_K_NORM, "weight", il), { n_embd_head_k }, mtp_flags);

        // Routed experts
        layer.ffn_gate_inp  = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP,  "weight", il), { n_embd, n_expert }, mtp_flags);
        layer.ffn_down_exps = create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS, "weight", il), { n_ff_exp, n_embd, n_expert }, mtp_flags);
        create_tensor_gate_up_exps(layer, il, n_embd, n_ff_exp, n_expert, mtp_flags);

        // Shared experts
        layer.ffn_gate_inp_shexp = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP_SHEXP, "weight", il), { n_embd }, mtp_flags);
        layer.ffn_gate_shexp     = create_tensor(tn(LLM_TENSOR_FFN_GATE_SHEXP,     "weight", il), { n_embd, n_ff_shexp }, mtp_flags);
        layer.ffn_up_shexp       = create_tensor(tn(LLM_TENSOR_FFN_UP_SHEXP,       "weight", il), { n_embd, n_ff_shexp }, mtp_flags);
        layer.ffn_down_shexp     = create_tensor(tn(LLM_TENSOR_FFN_DOWN_SHEXP,     "weight", il), { n_ff_shexp, n_embd }, mtp_flags);

        // NextN-specific tensors that define the MTP block.
        layer.nextn.eh_proj          = create_tensor(tn(LLM_TENSOR_NEXTN_EH_PROJ,          "weight", il), { 2 * n_embd, n_embd }, mtp_flags);
        layer.nextn.enorm            = create_tensor(tn(LLM_TENSOR_NEXTN_ENORM,            "weight", il), { n_embd },              mtp_flags);
        layer.nextn.hnorm            = create_tensor(tn(LLM_TENSOR_NEXTN_HNORM,            "weight", il), { n_embd },              mtp_flags);
        layer.nextn.embed_tokens     = create_tensor(tn(LLM_TENSOR_NEXTN_EMBED_TOKENS,     "weight", il), { n_embd, n_vocab },     mtp_flags|TENSOR_NOT_REQUIRED);
        layer.nextn.shared_head_head = create_tensor(tn(LLM_TENSOR_NEXTN_SHARED_HEAD_HEAD, "weight", il), { n_embd, n_vocab },     mtp_flags|TENSOR_NOT_REQUIRED);
        layer.nextn.shared_head_norm = create_tensor(tn(LLM_TENSOR_NEXTN_SHARED_HEAD_NORM, "weight", il), { n_embd },              mtp_flags|TENSOR_NOT_REQUIRED);
    };

    for (int i = 0; i < n_layer; ++i) {
        load_block_trunk(i, trunk_flags);
    }
    for (int i = n_layer; i < n_layer_all; ++i) {
        load_block_mtp(i);
    }
}

std::unique_ptr<llm_graph_context> llama_model_qwen35moe::build_arch_graph(const llm_graph_params & params) const {
    if (params.gtype == LLM_GRAPH_TYPE_DECODER_MTP) {
        return std::make_unique<graph_mtp>(params);
    }
    return std::make_unique<graph>(params);
}

llama_model_qwen35moe::graph::graph(const llm_graph_params & params) :
    llm_build_delta_net_base(params) {
    const int64_t n_embd_head = hparams.n_embd_head_v();

    GGML_ASSERT(n_embd_head == hparams.n_embd_head_k());

    ggml_tensor * cur;
    ggml_tensor * inpL;

    inpL = build_inp_embd(model.tok_embd);

    cb(inpL, "model.input_embed", -1);

    auto * inp = build_inp_mem_hybrid();

    ggml_tensor * inp_pos     = build_inp_pos();
    ggml_tensor * inp_out_ids = build_inp_out_ids();

    // MTP/NextN layers are loaded as extra decoder blocks but not executed in the main pass.
    for (int il = 0; il < n_layer; ++il) {
        res->t_layer_inp[il] = inpL;

        ggml_tensor * inpSA = inpL;

        cur = build_norm(inpL, model.layers[il].attn_norm, nullptr, LLM_NORM_RMS, il);
        cb(cur, "attn_norm", il);
#ifdef GGML_HIP_GFX1103_FAST
        q35moe_lf_mark(cur, GGML_OP_MUL, GGML_KPERF_QWEN35MOE_DECQ8, "qwen35moe.decq8", cparams, model, loras, il, n_tokens);
#endif

        ggml_build_forward_expand(gf, cur);

        // Determine layer type and build appropriate attention mechanism
        if (hparams.is_recr(il)) {
            // Linear attention layer (gated delta net)
            cur = build_layer_attn_linear(inp->get_recr(), cur, il);
        } else {
            // Full attention layer
            cur = build_layer_attn(inp->get_attn(), cur, inp_pos, il);
        }

        if (il == n_layer - 1 && crop_before_nextn(inp_out_ids)) {
            cur   = ggml_get_rows(ctx0, cur, inp_out_ids);
            inpSA = ggml_get_rows(ctx0, inpSA, inp_out_ids);
        }

        // Residual connection
        cur = ggml_add(ctx0, cur, inpSA);
        cb(cur, "attn_residual", il);
#ifdef GGML_HIP_GFX1103_FAST
        q35moe_lf_mark(cur, GGML_OP_ADD, GGML_KPERF_QWEN35MOE_ADDNORM, "qwen35moe.addnorm", cparams, model, loras, il, n_tokens);
        // qwen35moe.pfres: the add and the post-attention norm of a prompt ubatch may run as one kernel that does not write the RMS_NORM node
        if (q35moe_prompt_order(GGML_KPERF_QWEN35MOE_PFRES, "qwen35moe.pfres", cparams, model, loras, il, n_tokens)) {
            ggml_q35moe_fuse_mark_entry(cur, GGML_KPERF_QWEN35MOE_PFRES);
        }
#endif

        // Save the tensor before post-attention norm for residual connection
        ggml_tensor * ffn_residual = cur;

        // Post-attention norm
        ggml_tensor * attn_post_norm = build_norm(cur, model.layers[il].attn_post_norm, nullptr, LLM_NORM_RMS, il);
        cb(attn_post_norm, "attn_post_norm", il);

        // MOE FFN layer; 1 to 4 tokens on a ROCm device can take the feed-forward and its residual as one op
        cur = build_layer_ffn_one(attn_post_norm, ffn_residual, il);
#ifdef GGML_HIP_GFX1103_FAST
        if (cur != nullptr && cur->ne[1] > 1) {
            q35moe_lf_mark(cur, GGML_OP_CUSTOM, GGML_KPERF_QWEN35MOE_SUMNORM, "qwen35moe.sumnorm", cparams, model, loras, il, n_tokens);
        }
#endif
        if (cur == nullptr) {
            cur = build_layer_ffn(attn_post_norm, il);
            cb(cur, "ffn_out", il);

            // Residual connection for FFN - add to the tensor from before post_attention_layernorm
            cur = ggml_add(ctx0, cur, ffn_residual);
        }
        cb(cur, "post_moe", il);

        cur = build_cvec(cur, il);
        cb(cur, "l_out", il);

        // Input for next layer
        inpL = cur;
    }
    cur = inpL;

    // post-norm hidden state feeds both the LM head and the MTP seed below
    cur = build_norm(cur, model.output_norm, nullptr, LLM_NORM_RMS, -1);
#ifdef GGML_HIP_GFX1103_FAST
    q35moe_lf_mark(cur, GGML_OP_MUL, GGML_KPERF_QWEN35MOE_DECQ8, "qwen35moe.decq8", cparams, model, loras, n_layer - 1, n_tokens);
#endif

    cb(cur, "h_nextn", -1);
    res->t_h_nextn = cur;

    if (crop_after_nextn(inp_out_ids)) {
        cur = ggml_get_rows(ctx0, cur, inp_out_ids);
    }

    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    // LM head
    cur = build_lora_mm(model.output, cur, model.output_s);

    cb(cur, "result_output", -1);
    res->t_logits = cur;
}

bool llama_model_qwen35moe::graph::build_mvsharen(ggml_tensor * const * w, const ggml_tensor * const * w_s, int n_w, ggml_tensor * cur, int il,
        ggml_tensor ** out) {
#ifdef GGML_HIP_GFX1103_FAST
    if (cur->ne[1] < 2) {
        return false;
    }
    return build_q35moe_mvshare(w, w_s, n_w, cur, il, out, "qwen35moe");
#else
    GGML_UNUSED(w);
    GGML_UNUSED(w_s);
    GGML_UNUSED(n_w);
    GGML_UNUSED(cur);
    GGML_UNUSED(il);
    GGML_UNUSED(out);
    return false;
#endif
}

std::pair<ggml_tensor *, ggml_tensor *> llama_model_qwen35moe::graph::build_qkvz(
                ggml_tensor * input,
                        int   il) {
    const int64_t n_seqs       = ubatch.n_seqs;
    const int64_t n_seq_tokens = ubatch.n_seq_tokens;

    {
        ggml_tensor * const w[]   = { model.layers[il].wqkv,   model.layers[il].wqkv_gate };
        ggml_tensor * const w_s[] = { model.layers[il].wqkv_s, model.layers[il].wqkv_gate_s };
        ggml_tensor * out[2] = {};
        if (build_mvsharen(w, w_s, 2, input, il, out)) {
            ggml_tensor * qkv_mixed = ggml_reshape_3d(ctx0, out[0], out[0]->ne[0], n_seq_tokens, n_seqs);
            cb(qkv_mixed, "linear_attn_qkv_mixed", il);
            cb(out[1], "z", il);
            return { qkv_mixed, out[1] };
        }
    }

    ggml_tensor * qkv_mixed = build_lora_mm(model.layers[il].wqkv, input, model.layers[il].wqkv_s);
    qkv_mixed = ggml_reshape_3d(ctx0, qkv_mixed, qkv_mixed->ne[0], n_seq_tokens, n_seqs);
    cb(qkv_mixed, "linear_attn_qkv_mixed", il);

    ggml_tensor * z = build_lora_mm(model.layers[il].wqkv_gate, input, model.layers[il].wqkv_gate_s);
    cb(z, "z", il);

    return { qkv_mixed, z };
}

ggml_tensor * llama_model_qwen35moe::graph::build_norm_gated(
        ggml_tensor * input,
        ggml_tensor * weights,
        ggml_tensor * gate,
        int           layer) {
    ggml_tensor * normalized = build_norm(input, weights, nullptr, LLM_NORM_RMS, layer);
    ggml_tensor * gated_silu = ggml_silu(ctx0, gate);

    return ggml_mul(ctx0, normalized, gated_silu);
}

ggml_tensor * llama_model_qwen35moe::graph::build_layer_attn(
        llm_graph_input_attn_kv * inp,
        ggml_tensor *             cur,
        ggml_tensor *             inp_pos,
        int                       il) {
    const int64_t n_embd_head = hparams.n_embd_head_v();
    GGML_ASSERT(n_embd_head == hparams.n_embd_head_k());

    // Order: joint QG projection, QG split, Q norm, KV projection, K norm, RoPE, attention

    // Qwen3Next uses a single Q projection that outputs query + gate
    ggml_tensor * Qcur_full = nullptr;
    ggml_tensor * Kcur      = nullptr;
    ggml_tensor * Vcur      = nullptr;
    {
        const auto & layer = model.layers[il];
        ggml_tensor * const w[]   = { layer.wq,   layer.wk,   layer.wv };
        ggml_tensor * const w_s[] = { layer.wq_s, layer.wk_s, layer.wv_s };
        ggml_tensor * out[3] = {};
        // the separate Q/K/V path of build_qkv() without biases: three plain products
        if (!layer.wqkv && !layer.wq_b && !layer.wk_b && !layer.wv_b && build_mvsharen(w, w_s, 3, cur, il, out)) {
            Qcur_full = out[0];
            Kcur      = out[1];
            Vcur      = out[2];
        } else {
            auto qkv = build_qkv(layer, cur,
                    n_embd_head * 2, n_head,
                    n_embd_head,     n_head_kv,
                    n_embd_head,     n_head_kv,
                    il, false);
            Qcur_full = qkv.q;
            Kcur      = qkv.k;
            Vcur      = qkv.v;
        }
    }
    cb(Qcur_full, "Qcur_full", il);
    cb(Kcur, "Kcur", il);
    cb(Vcur, "Vcur", il);

    ggml_tensor * Qcur = ggml_view_3d(ctx0, Qcur_full, n_embd_head, n_head, n_tokens,
        ggml_element_size(Qcur_full) * n_embd_head * 2,
        ggml_element_size(Qcur_full) * n_embd_head * 2 * n_head, 0);
    cb(Qcur, "Qcur_reshaped", il);

    // Apply Q normalization
    Qcur = build_norm(Qcur, model.layers[il].attn_q_norm, nullptr, LLM_NORM_RMS, il);
    cb(Qcur, "Qcur_normed", il);

    // Apply K normalization
    Kcur = ggml_reshape_3d(ctx0, Kcur, n_embd_head, n_head_kv, n_tokens);
    Kcur = build_norm(Kcur, model.layers[il].attn_k_norm, nullptr, LLM_NORM_RMS, il);
    cb(Kcur, "Kcur_normed", il);
#ifdef GGML_HIP_GFX1103_FAST
    q35moe_attnpre_mark(Qcur, cparams, model, loras, il, n_tokens);
    q35moe_attnpre_mark(Kcur, cparams, model, loras, il, n_tokens);
#endif

    ggml_tensor * gate = ggml_view_3d(ctx0, Qcur_full, n_embd_head, n_head, n_tokens,
        ggml_element_size(Qcur_full) * n_embd_head * 2,
        ggml_element_size(Qcur_full) * n_embd_head * 2 * n_head,
        ggml_element_size(Qcur_full) * n_embd_head);
    gate = ggml_cont_2d(ctx0, gate, n_embd_head * n_head, n_tokens);
    cb(gate, "gate_reshaped", il);

    Vcur = ggml_reshape_3d(ctx0, Vcur, n_embd_head, n_head_kv, n_tokens);

    // Apply IMRoPE
    Qcur = build_rope(Qcur, inp_pos, il);
    Kcur = build_rope(Kcur, inp_pos, il);

    cb(Qcur, "Qcur", il);
    cb(Kcur, "Kcur", il);
    cb(Vcur, "Vcur", il);

    // Attention computation
    const float kq_scale = hparams.f_attention_scale == 0.0f ? 1.0f / sqrtf(float(n_embd_head)) : hparams.f_attention_scale;

    cur = build_attn(inp,
                nullptr, nullptr, nullptr,
                Qcur, Kcur, Vcur, nullptr, nullptr, nullptr, kq_scale, il);
    cb(cur, "attn_pregate", il);

    ggml_tensor * gate_sigmoid = ggml_sigmoid(ctx0, gate);
    cb(gate_sigmoid, "gate_sigmoid", il);

    cur = ggml_mul(ctx0, cur, gate_sigmoid);
    cb(cur, "attn_gated", il);
#ifdef GGML_HIP_GFX1103_FAST
    q35moe_lf_mark(cur, GGML_OP_MUL, GGML_KPERF_QWEN35MOE_DECQ8, "qwen35moe.decq8", cparams, model, loras, il, n_tokens, GGML_KPERF_QWEN35MOE_ATTNPOST);
    // qwen35moe.pfattnpost: in a prompt ubatch the rotation back of the attention output, the copy of the gate, its sigmoid and this product may run as one kernel that writes this product only
    if (cur->op == GGML_OP_MUL && q35moe_prompt_order(GGML_KPERF_QWEN35MOE_PFATTNPOST, "qwen35moe.pfattnpost", cparams, model, loras, il, n_tokens)) {
        ggml_q35moe_fuse_mark_entry(cur, GGML_KPERF_QWEN35MOE_PFATTNPOST);
    }
#endif

    cur = build_lora_mm(model.layers[il].wo, cur, model.layers[il].wo_s);
    cb(cur, "attn_output", il);

    return cur;
}

ggml_tensor * llama_model_qwen35moe::graph::build_layer_attn_linear(
        llm_graph_input_rs * inp,
        ggml_tensor *        cur,
        int                  il) {
    const auto * mctx_cur = inp->mctx;

    const int64_t d_inner      = hparams.ssm_d_inner;
    const int64_t n_seqs       = ubatch.n_seqs;
    const int64_t head_k_dim   = hparams.ssm_d_state;
    const int64_t num_k_heads  = hparams.ssm_n_group;
    const int64_t num_v_heads  = hparams.ssm_dt_rank;
    const int64_t head_v_dim   = d_inner / num_v_heads;
    const int64_t n_seq_tokens = ubatch.n_seq_tokens;

    GGML_ASSERT(n_seqs != 0);
    GGML_ASSERT(ubatch.equal_seqs());
    GGML_ASSERT(ubatch.n_tokens == n_seq_tokens * n_seqs);

#ifdef GGML_HIP_GFX1103_FAST
    // qwen35moe.gdn_replay: requires snapshot mode (!cparams.rs_replay); a replay ubatch takes the few path, any other ubatch settles first
    GGML_ASSERT(!cparams.rs_replay || !mctx_cur->gdn_replay());
    const bool replay_ub = mctx_cur->gdn_replay() && mctx_cur->rs_replay_ubatch(ubatch);
    if (mctx_cur->gdn_replay() && !replay_ub) {
        build_rs_replay_settle(inp, il);
    }
    if (ggml_tensor * one = build_layer_attn_linear_one(inp, cur, il)) {
        return one;
    }
    if (ggml_tensor * few = build_layer_attn_linear_few(inp, cur, il)) {
        return few;
    }
    GGML_ASSERT(!replay_ub && "a replay ubatch takes the few path");
#endif

    // Input projections
    auto qkvz = build_qkvz(cur, il);
    ggml_tensor * qkv_mixed = qkvz.first;
    ggml_tensor * z         = qkvz.second;
#ifdef GGML_HIP_GFX1103_FAST
    const bool gnorm_q8 = q35moe_prompt_order(GGML_KPERF_QWEN35MOE_PFQ8, "qwen35moe.pfq8", cparams, model, loras, il, cur->ne[1]);
    if (gnorm_q8) {
        ggml_build_forward_expand(gf, qkv_mixed);
        ggml_build_forward_expand(gf, z);
    }
#endif

    ggml_tensor * beta  = build_lora_mm(model.layers[il].ssm_beta, cur, model.layers[il].ssm_beta_s);
    ggml_tensor * alpha = nullptr;
#ifdef GGML_HIP_GFX1103_FAST
    // qwen35moe.pfmmn_ba: the alpha product right after the beta product of the same input, the backend runs both in one launch
    if (q35moe_prompt_order(GGML_KPERF_QWEN35MOE_PFMMN_BA, "qwen35moe.pfmmn_ba", cparams, model, loras, il, cur->ne[1])) {
        alpha = build_lora_mm(model.layers[il].ssm_alpha, cur, model.layers[il].ssm_alpha_s);
        if (beta->op == GGML_OP_MUL_MAT && alpha->op == GGML_OP_MUL_MAT && beta->src[1] == alpha->src[1]) {
            ggml_build_forward_expand(gf, beta);
            ggml_build_forward_expand(gf, alpha);
            ggml_q35moe_fuse_mark_entry(beta, GGML_KPERF_QWEN35MOE_PFMMN_BA);
        }
    }
#endif
    beta = ggml_reshape_4d(ctx0, beta, 1, num_v_heads, n_seq_tokens, n_seqs);
    cb(beta, "beta", il);

    beta = ggml_sigmoid(ctx0, beta);
    cb(beta, "beta_sigmoid", il);

    if (alpha == nullptr) {
        alpha = build_lora_mm(model.layers[il].ssm_alpha, cur, model.layers[il].ssm_alpha_s);
    }
    alpha = ggml_reshape_3d(ctx0, alpha, num_v_heads, n_seq_tokens, n_seqs);
    cb(alpha, "alpha", il);

    ggml_tensor * alpha_biased   = ggml_add(ctx0, alpha, model.layers[il].ssm_dt);
    ggml_tensor * alpha_softplus = ggml_softplus(ctx0, alpha_biased);
    cb(alpha_softplus, "a_softplus", il);

    ggml_tensor * gate = ggml_mul(ctx0, alpha_softplus, model.layers[il].ssm_a);  // -A_log.exp() * softplus
    cb(gate, "gate", il);

    gate = ggml_reshape_4d(ctx0, gate, 1, num_v_heads, n_seq_tokens, n_seqs);

    ggml_tensor * conv_states_all = mctx_cur->get_r_l(il);
    ggml_tensor * ssm_states_all  = mctx_cur->get_s_l(il);

    ggml_tensor * conv_kernel      = model.layers[il].ssm_conv1d;
    const int64_t conv_kernel_size = conv_kernel->ne[0];
    const int64_t conv_channels    = d_inner + 2 * hparams.ssm_n_group * hparams.ssm_d_state;

    ggml_tensor * conv_output_silu = nullptr;

    const float eps_norm = hparams.f_norm_rms_eps;

    ggml_tensor * q_conv = nullptr;
    ggml_tensor * k_conv = nullptr;
    ggml_tensor * v_conv = nullptr;

    // the convolved Q, K, V from the conv output
    auto split_qkv = [&](ggml_tensor * conv_qkv_mix) {
        // Calculate the total conv dimension
        int64_t qkv_dim = head_k_dim * num_k_heads * 2 + head_v_dim * num_v_heads;
        int64_t nb1_qkv = ggml_row_size(conv_qkv_mix->type, qkv_dim);

        q_conv = ggml_view_4d(ctx0, conv_qkv_mix, head_k_dim, num_k_heads, n_seq_tokens, n_seqs,
                ggml_row_size(conv_qkv_mix->type, head_k_dim),
                nb1_qkv,
                nb1_qkv * n_seq_tokens,
                0);

        k_conv = ggml_view_4d(ctx0, conv_qkv_mix, head_k_dim, num_k_heads, n_seq_tokens, n_seqs,
                ggml_row_size(conv_qkv_mix->type, head_k_dim),
                nb1_qkv,
                nb1_qkv * n_seq_tokens,
                head_k_dim * num_k_heads * ggml_element_size(conv_qkv_mix));

        v_conv = ggml_view_4d(ctx0, conv_qkv_mix, head_v_dim, num_v_heads, n_seq_tokens, n_seqs,
                ggml_row_size(conv_qkv_mix->type, head_v_dim),
                nb1_qkv,
                nb1_qkv * n_seq_tokens,
                ggml_row_size(conv_qkv_mix->type, 2 * head_k_dim * num_k_heads));

        cb(q_conv, "q_conv", il);
        cb(k_conv, "k_conv", il);
        cb(v_conv, "v_conv", il);
    };

#ifdef GGML_HIP_GFX1103_FAST
    const bool gdnpf = q35moe_gdnpf(cparams, model, loras, il, n_seq_tokens);
#else
    const bool gdnpf = false;
#endif

#ifdef GGML_HIP_GFX1103_FAST
    // qwen35moe.convpf + convl2: shared direct prefill conv1d + SiLU (+ optional L2 norm) without concat tensor
    {
        bool did_l2 = false;
        conv_output_silu = build_q35moe_convpf(inp, conv_states_all, qkv_mixed, conv_kernel, conv_channels,
                head_k_dim, num_k_heads, eps_norm, gdnpf, il, "qwen35moe", did_l2);
        if (did_l2) {
            split_qkv(conv_output_silu);
        }
    }
#endif

    ggml_tensor * conv_input = conv_output_silu ? nullptr : build_conv_state(inp, conv_states_all, qkv_mixed, conv_kernel_size, conv_channels, il, gdnpf);

    ggml_tensor * state = build_rs(inp, ssm_states_all, hparams.n_embd_s(), n_seqs);
    state = ggml_reshape_4d(ctx0, state, head_v_dim, head_v_dim, num_v_heads, n_seqs);
    cb(state, "state_predelta", il);

    if (!conv_output_silu) {
        ggml_tensor * conv_output_proper = ggml_ssm_conv(ctx0, conv_input, conv_kernel);
        cb(conv_output_proper, "conv_output_raw", il);

        conv_output_silu = ggml_silu(ctx0, conv_output_proper);
    }
    cb(conv_output_silu, "conv_output_silu", il);

    if (!q_conv) {
        split_qkv(conv_output_silu);

        q_conv = build_gdn_l2_norm(ctx0, q_conv, eps_norm);
        k_conv = build_gdn_l2_norm(ctx0, k_conv, eps_norm);
    }

    //q_conv = ggml_cont_4d(ctx0, q_conv, head_k_dim, num_k_heads, n_seq_tokens, n_seqs);
    //k_conv = ggml_cont_4d(ctx0, k_conv, head_k_dim, num_k_heads, n_seq_tokens, n_seqs);
    //v_conv = ggml_cont_4d(ctx0, v_conv, head_v_dim, num_v_heads, n_seq_tokens, n_seqs);

    cb(q_conv, "q_conv_predelta", il);
    cb(k_conv, "k_conv_predelta", il);
    cb(v_conv, "v_conv_predelta", il);

    ggml_tensor * output = build_recurrent_attn(inp, ssm_states_all, q_conv, k_conv, v_conv, gate, beta, state, il, gdnpf);

#ifdef GGML_HIP_GFX1103_FAST
    if (gdnpf) {
        // output is a view of the delta net node
        ggml_q35moe_gdnpf_mark(output->view_src);
    }
#endif

    // z: [head_dim, n_heads, n_tokens, n_seqs] -> [n_heads * n_tokens * n_seqs, head_dim]
    ggml_tensor * z_2d = ggml_reshape_4d(ctx0, z, head_v_dim, num_v_heads, n_seq_tokens, n_seqs);

    // Apply gated normalization: self.norm(core_attn_out, z)
    ggml_tensor * attn_out_norm = build_norm_gated(output, model.layers[il].ssm_norm, z_2d, il);
#ifdef GGML_HIP_GFX1103_FAST
    if (gnorm_q8) {
        // qwen35moe.pfq8: the four nodes of the gated norm may run as one kernel that writes this product only
        ggml_q35moe_fuse_mark(attn_out_norm);
    }
#endif

    // Final reshape: [head_dim, n_heads, n_tokens, n_seqs] -> [n_heads * head_dim , n_tokens * n_seqs ]
    ggml_tensor * final_output = ggml_reshape_2d(ctx0, attn_out_norm, head_v_dim * num_v_heads, n_seq_tokens * n_seqs);

    // Output projection
    cur = build_lora_mm(model.layers[il].ssm_out, final_output, model.layers[il].ssm_out_s);
    cb(cur, "linear_attn_out", il);

    return cur;
}

#ifdef GGML_HIP_GFX1103_FAST
// build_layer_attn_linear() for one token of one sequence on a single ROCm device, delegating to shared llm_build_delta_net_base.
ggml_tensor * llama_model_qwen35moe::graph::build_layer_attn_linear_one(
        llm_graph_input_rs * inp,
        ggml_tensor *        cur,
        int                  il) {
    const int64_t num_v_heads = hparams.ssm_dt_rank;
    const int64_t head_v_dim  = hparams.ssm_d_inner / num_v_heads;

    q35moe_gdn_hooks hooks;
    hooks.arch_tag     = "qwen35moe";
    hooks.gate_sigmoid = false;
    hooks.has_ba_f32   = true;
    hooks.head_v_dim   = head_v_dim;
    hooks.project      = [&](ggml_tensor * x, int layer_i, int64_t, ggml_backend_dev_t dev, bool,
                             ggml_tensor * & qkv_mixed, ggml_tensor * & z, ggml_tensor * & beta, ggml_tensor * & alpha) {
        const auto & layer = model.layers[layer_i];
        const size_t fs = sizeof(float);
        auto plain = [&](const ggml_tensor * w, const ggml_tensor * w_s) {
            return w && !w_s && (!hdmd || !hdmd->rot.count(w)) && !prec_policy.prec_src1.count(w);
        };
        const bool ba_plain = plain(layer.ssm_beta, layer.ssm_beta_s) && plain(layer.ssm_alpha, layer.ssm_alpha_s) &&
            layer.ssm_beta->ne[1] == num_v_heads && layer.ssm_alpha->ne[1] == num_v_heads;
        const bool ba_quant = ba_plain && ggml_is_quantized(layer.ssm_beta->type) && ggml_is_quantized(layer.ssm_alpha->type);

        if (ggml_q35moe_mvshare_enabled() && plain(layer.wqkv, layer.wqkv_s) && plain(layer.wqkv_gate, layer.wqkv_gate_s)) {
            std::vector<ggml_tensor *> w = { layer.wqkv, layer.wqkv_gate };
            if (ba_quant) {
                w.push_back(layer.ssm_beta);
                w.push_back(layer.ssm_alpha);
            }
            ggml_context_ptr probe{ggml_init({2*ggml_tensor_overhead(), nullptr, true})};
            ggml_tensor * cand = ggml_qwen35_try_mvshare(probe.get(), w.data(), w.size(), x);
            if (cand && ggml_backend_dev_supports_op(dev, cand)) {
                ggml_tensor * shared = ggml_qwen35_try_mvshare(ctx0, w.data(), w.size(), x);
                cb(shared, "linear_attn_shared", layer_i);
                const int64_t n_qkv = layer.wqkv->ne[1];
                const int64_t n_z   = layer.wqkv_gate->ne[1];
                qkv_mixed = ggml_view_3d(ctx0, shared, n_qkv, 1, 1, n_qkv*fs, n_qkv*fs, 0);
                z         = ggml_view_2d(ctx0, shared, n_z, 1, n_z*fs, n_qkv*fs);
                if (ba_quant) {
                    beta  = ggml_view_4d(ctx0, shared, 1, num_v_heads, 1, 1, fs, num_v_heads*fs, num_v_heads*fs, (n_qkv + n_z)*fs);
                    alpha = ggml_view_3d(ctx0, shared, num_v_heads, 1, 1, num_v_heads*fs, num_v_heads*fs, (n_qkv + n_z + num_v_heads)*fs);
                }
            }
        }
        if (!qkv_mixed) {
            auto qkvz = build_qkvz(x, layer_i);
            qkv_mixed = qkvz.first;
            z         = qkvz.second;
        }
        if (!beta && ggml_q35moe_ba1_enabled() && ba_plain) {
            ggml_tensor * w[] = { layer.ssm_beta, layer.ssm_alpha };
            ggml_context_ptr probe{ggml_init({2*ggml_tensor_overhead(), nullptr, true})};
            ggml_tensor * cand = ggml_q35moe_try_mvf(probe.get(), w, 2, x);
            if (cand && ggml_backend_dev_supports_op(dev, cand)) {
                ggml_tensor * ba = ggml_q35moe_try_mvf(ctx0, w, 2, x);
                cb(ba, "beta_alpha", layer_i);
                beta  = ggml_view_4d(ctx0, ba, 1, num_v_heads, 1, 1, fs, num_v_heads*fs, num_v_heads*fs, 0);
                alpha = ggml_view_3d(ctx0, ba, num_v_heads, 1, 1, num_v_heads*fs, num_v_heads*fs, num_v_heads*fs);
            }
        }
        if (!beta) {
            beta  = ggml_reshape_4d(ctx0, build_lora_mm(layer.ssm_beta,  x, layer.ssm_beta_s),  1, num_v_heads, 1, 1);
            alpha = ggml_reshape_3d(ctx0, build_lora_mm(layer.ssm_alpha, x, layer.ssm_alpha_s), num_v_heads, 1, 1);
        }
    };
    hooks.make_conv_state = [&](llm_graph_input_rs * in, ggml_tensor * st, ggml_tensor * qkv, int64_t ksz, int64_t ch, int layer_i) {
        return build_conv_state(in, st, qkv, ksz, ch, layer_i);
    };
    hooks.norm_gated = [&](ggml_tensor * in, ggml_tensor * w, ggml_tensor * g, int layer_i) {
        return build_norm_gated(in, w, g, layer_i);
    };
    return build_q35moe_gdn_one(inp, cur, il, hooks);
}
#endif

#ifdef GGML_HIP_GFX1103_FAST
void llama_model_qwen35moe::graph::build_rs_replay_settle(
        llm_graph_input_rs * inp,
        int                  il) {
    build_q35moe_rs_replay_settle(inp, il);
}

// build_layer_attn_linear() for 2 to n_rs_seq + 1 tokens, delegating to shared llm_build_delta_net_base.
ggml_tensor * llama_model_qwen35moe::graph::build_layer_attn_linear_few(
        llm_graph_input_rs * inp,
        ggml_tensor *        cur,
        int                  il) {
    const int64_t num_v_heads = hparams.ssm_dt_rank;
    const int64_t head_v_dim  = hparams.ssm_d_inner / num_v_heads;

    q35moe_gdn_hooks hooks;
    hooks.arch_tag     = "qwen35moe";
    hooks.gate_sigmoid = false;
    hooks.has_ba_f32   = true;
    hooks.head_v_dim   = head_v_dim;
    hooks.project      = [&](ggml_tensor * x, int layer_i, int64_t n_t, ggml_backend_dev_t dev, bool parts,
                             ggml_tensor * & qkv_mixed, ggml_tensor * & z, ggml_tensor * & beta, ggml_tensor * & alpha) {
        const auto & layer = model.layers[layer_i];
        const size_t fs = sizeof(float);
        auto qkvz = build_qkvz(x, layer_i);
        qkv_mixed = qkvz.first;
        z         = qkvz.second;

        const bool ba_plain = !layer.ssm_beta_s && !layer.ssm_alpha_s && layer.ssm_beta && layer.ssm_alpha &&
            (!hdmd || (!hdmd->rot.count(layer.ssm_beta) && !hdmd->rot.count(layer.ssm_alpha))) &&
            (!prec_policy.prec_src1.count(layer.ssm_beta) && !prec_policy.prec_src1.count(layer.ssm_alpha) &&
             !prec_policy.prec_acc.count(layer.ssm_beta) && !prec_policy.prec_acc.count(layer.ssm_alpha)) &&
            layer.ssm_beta->ne[1] == num_v_heads && layer.ssm_alpha->ne[1] == num_v_heads;
        if (parts && ggml_q35moe_ban_enabled() && ba_plain) {
            ggml_tensor * w[] = { layer.ssm_beta, layer.ssm_alpha };
            ggml_context_ptr probe{ggml_init({2*ggml_tensor_overhead(), nullptr, true})};
            ggml_tensor * cand = ggml_q35moe_try_mvfn(probe.get(), w, 2, x);
            if (cand && ggml_backend_dev_supports_op(dev, cand)) {
                ggml_tensor * ba = ggml_q35moe_try_mvfn(ctx0, w, 2, x);
                cb(ba, "beta_alpha", layer_i);
                beta  = ggml_view_4d(ctx0, ba, 1, num_v_heads, n_t, 1, fs, num_v_heads*fs, num_v_heads*n_t*fs, 0);
                alpha = ggml_view_3d(ctx0, ba, num_v_heads, n_t, 1, num_v_heads*fs, num_v_heads*n_t*fs, num_v_heads*n_t*fs);
            }
        }
        if (!beta) {
            beta  = ggml_reshape_4d(ctx0, build_lora_mm(layer.ssm_beta,  x, layer.ssm_beta_s),  1, num_v_heads, n_t, 1);
            alpha = ggml_reshape_3d(ctx0, build_lora_mm(layer.ssm_alpha, x, layer.ssm_alpha_s), num_v_heads, n_t, 1);
        }
    };
    hooks.make_conv_state = [&](llm_graph_input_rs * in, ggml_tensor * st, ggml_tensor * qkv, int64_t ksz, int64_t ch, int layer_i) {
        return build_conv_state(in, st, qkv, ksz, ch, layer_i);
    };
    hooks.norm_gated = [&](ggml_tensor * in, ggml_tensor * w, ggml_tensor * g, int layer_i) {
        return build_norm_gated(in, w, g, layer_i);
    };
    return build_q35moe_gdn_few(inp, cur, il, hooks);
}
#endif

ggml_tensor * llama_model_qwen35moe::graph::build_layer_ffn(ggml_tensor * cur, const int il) {
    // Check if this is an MoE layer
    GGML_ASSERT(model.layers[il].ffn_gate_inp != nullptr);

    ggml_tensor * ffn_shexp   = nullptr;
    ggml_tensor * shared_gate = nullptr;
#ifdef GGML_HIP_GFX1103_FAST
    const bool shexp_first = model.layers[il].ffn_up_shexp != nullptr &&
        q35moe_prompt_order(GGML_KPERF_QWEN35MOE_FFNTAIL, "qwen35moe.ffntail", cparams, model, loras, il, cur->ne[1]);
    if (shexp_first) {
        ffn_shexp = build_ffn(cur,
                model.layers[il].ffn_up_shexp, NULL, model.layers[il].ffn_up_shexp_s,
                model.layers[il].ffn_gate_shexp, NULL, model.layers[il].ffn_gate_shexp_s,
                model.layers[il].ffn_down_shexp, NULL, model.layers[il].ffn_down_shexp_s,
                NULL,
                LLM_FFN_SILU, LLM_FFN_PAR, il);
        cb(ffn_shexp, "ffn_shexp", il);
        q35moe_shgluq8_mark(ffn_shexp, model.layers[il].ffn_down_shexp, cparams, model, loras, il, cur->ne[1]);
        ggml_build_forward_expand(gf, ffn_shexp);

        shared_gate = build_lora_mm(model.layers[il].ffn_gate_inp_shexp, cur);
        cb(shared_gate, "shared_expert_gate", il);
        ggml_build_forward_expand(gf, shared_gate);
    }
    const int n_before_moe = ggml_graph_n_nodes(gf);
#endif

    ggml_tensor * moe_out =
        build_moe_ffn(cur,
            model.layers[il].ffn_gate_inp,
            model.layers[il].ffn_up_exps,
            model.layers[il].ffn_gate_exps,
            model.layers[il].ffn_down_exps,
            nullptr,
            n_expert, n_expert_used,
            LLM_FFN_SILU, true,
            hparams.expert_weights_scale,
            LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX, il,
            nullptr, model.layers[il].ffn_gate_up_exps);
    cb(moe_out, "ffn_moe_out", il);
#ifdef GGML_HIP_GFX1103_FAST
    q35moe_gluq8_mark(gf, n_before_moe, model.layers[il].ffn_down_exps, cparams, model, loras, il);
#endif

    // Add shared experts if present - following Qwen3Next reference implementation
    if (model.layers[il].ffn_up_shexp != nullptr) {
        if (ffn_shexp == nullptr) {
            ffn_shexp =
                build_ffn(cur,
                    model.layers[il].ffn_up_shexp, NULL, model.layers[il].ffn_up_shexp_s,
                    model.layers[il].ffn_gate_shexp, NULL, model.layers[il].ffn_gate_shexp_s,
                    model.layers[il].ffn_down_shexp, NULL, model.layers[il].ffn_down_shexp_s,
                    NULL,
                    LLM_FFN_SILU, LLM_FFN_PAR, il);
            cb(ffn_shexp, "ffn_shexp", il);
#ifdef GGML_HIP_GFX1103_FAST
            q35moe_shgluq8_mark(ffn_shexp, model.layers[il].ffn_down_shexp, cparams, model, loras, il, cur->ne[1]);
#endif

            // Apply shared expert gating as in the reference implementation
            // The shared expert has its own gate that is sigmoided
            // Note: ffn_gate_inp_shexp is the shared expert gate (outputs 1 value per token)
            shared_gate = build_lora_mm(model.layers[il].ffn_gate_inp_shexp, cur);
            cb(shared_gate, "shared_expert_gate", il);
        }

        // Apply sigmoid to the gate
        shared_gate = ggml_sigmoid(ctx0, shared_gate);
        cb(shared_gate, "shared_expert_gate_sigmoid", il);
#ifdef GGML_HIP_GFX1103_FAST
        if (shexp_first) {
            // qwen35moe.ffntail: the sum of the experts, this gate and both adds may run as one kernel that writes the last add only
            ggml_q35moe_fuse_mark(shared_gate);
        }
#endif


        // Apply the gate to the shared expert output
        ffn_shexp = ggml_mul(ctx0, ffn_shexp, shared_gate);
        cb(ffn_shexp, "ffn_shexp_gated", il);

        cur = ggml_add(ctx0, moe_out, ffn_shexp);
        cb(cur, "ffn_out", il);
    } else {
        cur = moe_out;
    }

    return cur;
}

// build_layer_ffn() plus the residual as a fused op of ggml-q35moe-ffn.h, delegating to shared llm_build_delta_net_base.
ggml_tensor * llama_model_qwen35moe::graph::build_layer_ffn_one(ggml_tensor * cur, ggml_tensor * residual, const int il) {
#ifdef GGML_HIP_GFX1103_FAST
    return build_q35moe_ffn_one(cur, residual, il, "qwen35moe", /*report_once=*/ true);
#else
    GGML_UNUSED(cur);
    GGML_UNUSED(residual);
    GGML_UNUSED(il);
    return nullptr;
#endif
}

// qwen35moe.mtpstore: a graph of the MTP head without outputs only stores K and V
// such a graph is the catch-up after a target decode: nothing reads what the block computes for these tokens,
// later graphs only need their K and V, and those do not depend on the attention or on the feed-forward
static bool q35moe_mtpstore(const llama_cparams & cparams, const int64_t n_outputs) {
    if (!ggml_kperf_on(GGML_KPERF_QWEN35MOE_MTPSTORE) || n_outputs != 0) {
        return false;
    }

    const char * why =
        cparams.training                                             ? "the graph is for training" :
        cparams.cb_eval != nullptr                                   ? "an eval callback is set" :
        cparams.embeddings                                           ? "the context outputs embeddings" :
        cparams.embeddings_nextn && !cparams.embeddings_nextn_masked ? "the hidden rows of all tokens are read" : nullptr;

    // one line when it is used, one per reason when it is not (string literals)
    static std::atomic<const char *> logged { nullptr };
    const char * state = why != nullptr ? why : "used";
    if (logged.exchange(state) != state) {
        if (why != nullptr) {
            LLAMA_LOG_WARN("qwen35moe: no effect of qwen35moe.mtpstore: %s\n", why);
        } else {
            LLAMA_LOG_INFO("qwen35moe: qwen35moe.mtpstore is used, MTP graphs without outputs only store K and V\n");
        }
    }

    return why == nullptr;
}

// an MTP graph that keeps the whole head although a row list is set, once per reason (a string literal) with the graph it first happens for
// the graph that reserves memory has one output per sequence, so the line also comes when no decode has that many outputs yet
static void q35moe_log_rows_off(const char * why, const int64_t n_out, const int64_t n_rows) {
    static std::mutex mutex;
    static std::vector<const char *> seen;
    std::lock_guard<std::mutex> lock(mutex);
    for (const char * s : seen) {
        if (s == why) {
            return;
        }
    }
    seen.push_back(why);
    LLAMA_LOG_WARN("qwen35moe: an MTP graph with %lld outputs computes the whole output head, the logits row list (%lld rows, --spec-draft-shortlist) is not used there: %s\n",
            (long long) n_out, (long long) n_rows, why);
}

// LLM_GRAPH_TYPE_DECODER_MTP draft head for Qwen3.5/3.6 MoE
llama_model_qwen35moe::graph_mtp::graph_mtp(const llm_graph_params & params)
    : llm_graph_context(params) {
    GGML_ASSERT(hparams.n_layer_nextn > 0 && "QWEN35MOE MTP requires n_layer_nextn > 0");
    GGML_ASSERT(hparams.n_layer_nextn == 1 && "QWEN35MOE MTP currently only supports a single MTP block");

    const int64_t n_embd_head = hparams.n_embd_head_v();
    GGML_ASSERT(n_embd_head == hparams.n_embd_head_k());

    const int il = hparams.n_layer();
    const auto & layer = model.layers[il];

    GGML_ASSERT(layer.nextn.eh_proj    && "MTP block missing nextn.eh_proj");
    GGML_ASSERT(layer.nextn.enorm      && "MTP block missing nextn.enorm");
    GGML_ASSERT(layer.nextn.hnorm      && "MTP block missing nextn.hnorm");
    GGML_ASSERT(layer.ffn_gate_inp     && "MTP block missing ffn_gate_inp");

    // TODO: extract in a common llm_graph_context::build_inp_embd_h()
    auto inp = std::make_unique<llm_graph_input_embd_h>(hparams.n_embd_inp(), hparams.n_embd);

    inp->tokens = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
    ggml_set_input(inp->tokens);

    inp->embd = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, hparams.n_embd_inp(), n_tokens);
    ggml_set_input(inp->embd);

    // TODO: make static using `ggml_build_forward_select()`
    //       see llm_graph_context::build_inp_embd() for reference
    ggml_tensor * tok_embd;
    ASSERT_EMBD_OR_TOKEN(ubatch);
    if (ubatch.token) {
        ggml_tensor * tok_embd_w = layer.nextn.embed_tokens ? layer.nextn.embed_tokens : model.tok_embd;

        tok_embd = ggml_get_rows(ctx0, tok_embd_w, inp->tokens);
    } else {
        tok_embd = inp->embd;
    }
    cb(tok_embd, "mtp_tok_embd", il);

    inp->h = build_inp_embd_state(inp.get(), hparams.n_embd);

    ggml_tensor * h_embd = inp->h;

    res->add_input(std::move(inp));

    const bool store_only = q35moe_mtpstore(cparams, n_outputs);

    ggml_tensor * inp_pos     = build_inp_pos();
    ggml_tensor * inp_out_ids = store_only ? nullptr : build_inp_out_ids();

    auto * inp_attn = build_attn_inp_kv();

    ggml_tensor * h_norm = build_norm(h_embd, layer.nextn.hnorm, nullptr, LLM_NORM_RMS, il);
    cb(h_norm, "mtp_hnorm", il);

    ggml_tensor * e_norm = build_norm(tok_embd, layer.nextn.enorm, nullptr, LLM_NORM_RMS, il);
    cb(e_norm, "mtp_enorm", il);

    ggml_tensor * concat = ggml_concat(ctx0, e_norm, h_norm, /*dim=*/ 0);
    cb(concat, "mtp_concat", il);

    ggml_tensor * cur = build_lora_mm(layer.nextn.eh_proj, concat, layer.nextn.eh_proj_s);
    cb(cur, "mtp_eh_proj", il);

    ggml_tensor * inpSA = cur;

    cur = build_norm(cur, layer.attn_norm, nullptr, LLM_NORM_RMS, il);
    cb(cur, "mtp_attn_norm", il);
#ifdef GGML_HIP_GFX1103_FAST
    q35moe_lf_mark(cur, GGML_OP_MUL, GGML_KPERF_QWEN35MOE_DECQ8, "qwen35moe.decq8", cparams, model, loras, il, n_tokens);
#endif

    auto [Qcur_full, Kcur, Vcur] = build_qkv(layer, cur,
            n_embd_head * 2, n_head,
            n_embd_head,     n_head_kv,
            n_embd_head,     n_head_kv,
            il, false);
    cb(Qcur_full, "mtp_Qcur_full", il);

    ggml_tensor * Qcur = ggml_view_3d(ctx0, Qcur_full,
            n_embd_head, n_head, n_tokens,
            ggml_element_size(Qcur_full) * n_embd_head * 2,
            ggml_element_size(Qcur_full) * n_embd_head * 2 * n_head,
            0);
    Qcur = build_norm(Qcur, layer.attn_q_norm, nullptr, LLM_NORM_RMS, il);
    cb(Qcur, "mtp_Qcur_normed", il);

    ggml_tensor * gate = ggml_view_3d(ctx0, Qcur_full,
            n_embd_head, n_head, n_tokens,
            ggml_element_size(Qcur_full) * n_embd_head * 2,
            ggml_element_size(Qcur_full) * n_embd_head * 2 * n_head,
            ggml_element_size(Qcur_full) * n_embd_head);
    gate = ggml_cont_2d(ctx0, gate, n_embd_head * n_head, n_tokens);
    cb(gate, "mtp_gate", il);

    Kcur = ggml_reshape_3d(ctx0, Kcur, n_embd_head, n_head_kv, n_tokens);
    Kcur = build_norm(Kcur, layer.attn_k_norm, nullptr, LLM_NORM_RMS, il);
    cb(Kcur, "mtp_Kcur_normed", il);

    Vcur = ggml_reshape_3d(ctx0, Vcur, n_embd_head, n_head_kv, n_tokens);
    cb(Vcur, "mtp_Vcur", il);

    Qcur = build_rope(Qcur, inp_pos, il);
    Kcur = build_rope(Kcur, inp_pos, il);

    if (store_only) {
        // the K and V nodes of build_attn() in its order, without the query and the attention
        const auto * mctx_cur = inp_attn->mctx;

        if (inp_attn->self_k_rot[il]) {
            Kcur = llama_mul_mat_hadamard(ctx0, Kcur, inp_attn->self_k_rot[il]);
        }
        if (inp_attn->self_v_rot[il]) {
            Vcur = llama_mul_mat_hadamard(ctx0, Vcur, inp_attn->self_v_rot[il]);
        }
        if (ggml_tensor * scale = mctx_cur->get_k_scale(il)) {
            Kcur = ggml_div(ctx0, Kcur, scale);
        }
        if (ggml_tensor * scale = mctx_cur->get_v_scale(il)) {
            Vcur = ggml_div(ctx0, Vcur, scale);
        }

        ggml_build_forward_expand(gf, Vcur);
        ggml_build_forward_expand(gf, Kcur);

        ggml_build_forward_expand(gf, mctx_cur->cpy_k(ctx0, Kcur, inp_attn->get_k_idxs(), il));
        ggml_build_forward_expand(gf, mctx_cur->cpy_v(ctx0, Vcur, inp_attn->get_v_idxs(), il));

        return;
    }

    const float kq_scale = hparams.f_attention_scale == 0.0f
            ? 1.0f / sqrtf(float(n_embd_head)) : hparams.f_attention_scale;

    cur = build_attn(inp_attn,
            nullptr, nullptr, nullptr,
            Qcur, Kcur, Vcur, nullptr, nullptr, nullptr, kq_scale, il);
    cb(cur, "mtp_attn_pregate", il);

    cur = ggml_mul(ctx0, cur, ggml_sigmoid(ctx0, gate));
#ifdef GGML_HIP_GFX1103_FAST
    q35moe_lf_mark(cur, GGML_OP_MUL, GGML_KPERF_QWEN35MOE_DECQ8, "qwen35moe.decq8", cparams, model, loras, il, n_tokens, GGML_KPERF_QWEN35MOE_ATTNPOST);
#endif
    cur = build_lora_mm(layer.wo, cur, layer.wo_s);
    cb(cur, "mtp_attn_out", il);

    cur = ggml_add(ctx0, cur, inpSA);
    cb(cur, "mtp_attn_residual", il);
#ifdef GGML_HIP_GFX1103_FAST
    q35moe_lf_mark(cur, GGML_OP_ADD, GGML_KPERF_QWEN35MOE_ADDNORM, "qwen35moe.addnorm", cparams, model, loras, il, n_tokens);
#endif

    ggml_tensor * ffn_residual = cur;
    cur = build_norm(cur, layer.attn_post_norm, nullptr, LLM_NORM_RMS, il);
    cb(cur, "mtp_attn_post_norm", il);

    // MoE FFN — routed experts plus gated shared expert (mirrors qwen35moe).
#ifdef GGML_HIP_GFX1103_FAST
    const int n_before_moe = ggml_graph_n_nodes(gf);
#endif
    ggml_tensor * moe_out =
        build_moe_ffn(cur,
            layer.ffn_gate_inp,
            layer.ffn_up_exps,
            layer.ffn_gate_exps,
            layer.ffn_down_exps,
            nullptr,
            n_expert, n_expert_used,
            LLM_FFN_SILU, true,
            hparams.expert_weights_scale,
            LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX, il,
            nullptr, layer.ffn_gate_up_exps);
    cb(moe_out, "mtp_ffn_moe_out", il);
#ifdef GGML_HIP_GFX1103_FAST
    q35moe_gluq8_mark(gf, n_before_moe, layer.ffn_down_exps, cparams, model, loras, il);
#endif

    if (layer.ffn_up_shexp != nullptr) {
        ggml_tensor * ffn_shexp =
            build_ffn(cur,
                layer.ffn_up_shexp,   nullptr, layer.ffn_up_shexp_s,
                layer.ffn_gate_shexp, nullptr, layer.ffn_gate_shexp_s,
                layer.ffn_down_shexp, nullptr, layer.ffn_down_shexp_s,
                nullptr,
                LLM_FFN_SILU, LLM_FFN_PAR, il);
        cb(ffn_shexp, "mtp_ffn_shexp", il);

        ggml_tensor * shared_gate = build_lora_mm(layer.ffn_gate_inp_shexp, cur);
        shared_gate = ggml_sigmoid(ctx0, shared_gate);
        cb(shared_gate, "mtp_shared_expert_gate_sigmoid", il);

        ffn_shexp = ggml_mul(ctx0, ffn_shexp, shared_gate);
        cb(ffn_shexp, "mtp_ffn_shexp_gated", il);

        cur = ggml_add(ctx0, moe_out, ffn_shexp);
    } else {
        cur = moe_out;
    }
    cb(cur, "mtp_ffn_out", il);

    cur = ggml_add(ctx0, cur, ffn_residual);
    cb(cur, "mtp_post_ffn", il);

    ggml_tensor * head_norm_w = layer.nextn.shared_head_norm
            ? layer.nextn.shared_head_norm
            : model.output_norm;
    GGML_ASSERT(head_norm_w && "QWEN35MOE MTP: missing both nextn.shared_head_norm and output_norm");
    cur = build_norm(cur, head_norm_w, nullptr, LLM_NORM_RMS, -1);
#ifdef GGML_HIP_GFX1103_FAST
    q35moe_lf_mark(cur, GGML_OP_MUL, GGML_KPERF_QWEN35MOE_DECQ8, "qwen35moe.decq8", cparams, model, loras, il, n_tokens);
#endif

    cb(cur, "h_nextn", -1);
    res->t_h_nextn= cur;

    cur = ggml_get_rows(ctx0, cur, inp_out_ids);
    cb(cur, "mtp_shared_head_norm", -1);

    ggml_tensor * head_w = layer.nextn.shared_head_head ? layer.nextn.shared_head_head : model.output;
    ggml_tensor * head_s = layer.nextn.shared_head_head ? layer.nextn.shared_head_head_s : model.output_s;
    GGML_ASSERT(head_w && "QWEN35MOE MTP: missing LM head (nextn.shared_head_head or model.output)");

    // row list (llama_set_logits_rows()): the head as one 1-row matrix per token id, the list of the output's sequence picks the rows
    // the products of the picked rows are the ones of the whole head; the samplers map the list entries back to token ids
    const int64_t n_out = cur->ne[1];
    const bool head_plain = head_s == nullptr && loras->empty() && hdmd == nullptr &&
        (prec_policy.prec_acc.count(head_w) == 0 && prec_policy.prec_src1.count(head_w) == 0);
    // the raw logits of an output without a backend sampler go to the host with one value per token id
    bool all_sampled = !samplers.empty();
    std::vector<llama_seq_id> seq_out; // sequence of each output
    for (uint32_t i = 0; i < ubatch.n_tokens && all_sampled; ++i) {
        all_sampled = !ubatch.output[i] || (ubatch.n_seq_id[i] == 1 && samplers.count(ubatch.seq_id[i][0]) > 0);
        if (all_sampled && ubatch.output[i]) {
            seq_out.push_back(ubatch.seq_id[i][0]);
        }
    }
    const bool seq_ok = logits_rows != nullptr && (int64_t) seq_out.size() == n_out &&
        std::all_of(seq_out.begin(), seq_out.end(), [&](llama_seq_id s) { return s >= 0 && s < logits_rows->ne[1]; });
    // a graph with outputs that keeps the whole head although a list is set goes to the log, once per reason
    const char * rows_off = logits_rows == nullptr || n_out < 1 ? nullptr :
        !loras->empty()                                         ? "a LoRA adapter is in use" :
        !head_plain                                             ? "the output head has a scale, a rotation or a precision policy" :
        ggml_n_dims(head_w) != 2 || !ggml_is_contiguous(head_w) ? "the output head is not a plain matrix" :
        !all_sampled                                            ? "an output has no backend sampler" :
        !seq_ok                                                 ? "an output has no list of its sequence" :
        n_out > 8                                               ? "more than 8 outputs" :
        n_out*logits_rows->ne[0] > head_w->ne[1]                ? "outputs x rows is above the vocabulary size" : nullptr;
    if (rows_off != nullptr) {
        q35moe_log_rows_off(rows_off, n_out, logits_rows->ne[0]);
    }
    // one product per output: the kernels for several vectors at a time read two matrix rows per block, here a matrix is one row
    if (logits_rows != nullptr && n_out >= 1 && rows_off == nullptr) {
        const int64_t n_rows = logits_rows->ne[0];

        ggml_tensor * head_rows = ggml_reshape_3d(ctx0, head_w, head_w->ne[0], 1, head_w->ne[1]);

        ggml_tensor * h_out = cur;
        cur = nullptr;
        for (int64_t i = 0; i < n_out; ++i) {
            ggml_tensor * ids = ggml_view_2d(ctx0, logits_rows, n_rows, 1, logits_rows->nb[1], seq_out[i]*logits_rows->nb[1]);
            ggml_tensor * h_i = n_out == 1 ? h_out : ggml_view_1d(ctx0, h_out, h_out->ne[0], i*h_out->nb[1]);
            ggml_tensor * l_i = ggml_mul_mat_id(ctx0, head_rows, ggml_reshape_3d(ctx0, h_i, h_out->ne[0], 1, 1), ids);
            l_i = ggml_reshape_2d(ctx0, l_i, n_rows, 1);
            cur = cur == nullptr ? l_i : ggml_concat(ctx0, cur, l_i, 1);
        }

        res->t_logits_rows = logits_rows;
    } else {
        cur = build_lora_mm(head_w, cur, head_s);
    }
    cb(cur, "result_output", -1);

    res->t_logits = cur;
}
