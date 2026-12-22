#include "models.h"
#include "llama-impl.h"
#include "llama-memory-hybrid-idx.h"
#include "llama-qsa-tok-route.h"
#include "llama-qsa-tok-reserve.h"
#include "llama-memory-recurrent.h"
#include "ggml-kperf.h"
#include "ggml-q35moe-ffn.h"
#include "ggml-qwen4-prefill.h"

#ifdef GGML_HIP_GFX1103_FAST
#include "ggml-qwen35-convpf.h"
#include "ggml-qwen35-decode.h"
#include "ggml-qwen4-qsa.h"
#include <cstring>
#include <utility>

static ggml_backend_dev_t qwen4exp_rocm_dev(
        const llama_cparams & cparams, const llama_model & model, const llama_adapter_loras * loras,
        const int il, const bool rs = false, const char ** why = nullptr);

static bool qwen4exp_paired_prompt(int64_t piece, int64_t n_tokens, int64_t n_outputs) {
    return piece && n_tokens == 2*piece && n_outputs <= 1;
}
#endif

#include <algorithm>
#include <atomic>
#include <cinttypes>
#include <mutex>

// bad metadata must be catchable: GGML_ASSERT aborts the whole process
static void qwen4exp_require_nonzero(const llama_model_loader & ml, llm_kv kid, uint32_t value) {
    if (value == 0) {
        throw std::runtime_error(format("%s must be greater than zero, got %u", ml.llm_kv(kid).c_str(), value));
    }
}

// get_arr() copies a short array as-is, leaving a zero tail the n-gram hash silently drops
static void qwen4exp_require_arr_len(llama_model_loader & ml, llm_kv kid, uint32_t n_min) {
    uint32_t n_arr = 0;
    ml.get_arr_n(kid, n_arr, true);
    if (n_arr < n_min) {
        throw std::runtime_error(format("%s has %u entries, but at least %u are required",
                                        ml.llm_kv(kid).c_str(), n_arr, n_min));
    }
}

void llama_model_qwen4exp::load_arch_hparams(llama_model_loader & ml) {
    ml.get_key_or_arr(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, hparams.n_ff_exp_arr, hparams.n_layer_all, false);
    ml.get_key(LLM_KV_EXPERT_SHARED_FEED_FORWARD_LENGTH, hparams.n_ff_shexp, false);
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS,       hparams.f_norm_rms_eps);

    ml.get_key_or_arr(LLM_KV_ROPE_DIMENSION_SECTIONS,    hparams.rope_sections, 4, true);

    ml.get_key(LLM_KV_SSM_CONV_KERNEL,    hparams.ssm_d_conv);
    ml.get_key(LLM_KV_SSM_INNER_SIZE,     hparams.ssm_d_inner);
    ml.get_key(LLM_KV_SSM_STATE_SIZE,     hparams.ssm_d_state);
    ml.get_key(LLM_KV_SSM_TIME_STEP_RANK, hparams.ssm_dt_rank);
    ml.get_key(LLM_KV_SSM_GROUP_COUNT,    hparams.ssm_n_group);
    qwen4exp_require_nonzero(ml, LLM_KV_SSM_CONV_KERNEL,    hparams.ssm_d_conv);
    qwen4exp_require_nonzero(ml, LLM_KV_SSM_INNER_SIZE,     hparams.ssm_d_inner);
    qwen4exp_require_nonzero(ml, LLM_KV_SSM_STATE_SIZE,     hparams.ssm_d_state);
    qwen4exp_require_nonzero(ml, LLM_KV_SSM_TIME_STEP_RANK, hparams.ssm_dt_rank);
    qwen4exp_require_nonzero(ml, LLM_KV_SSM_GROUP_COUNT,    hparams.ssm_n_group);

    // HC; low_rank is qwen4exp-specific, DeepSeek-V4 leaves it absent (full rank)
    ml.get_key(LLM_KV_HYPER_CONNECTION_COUNT,    hparams.dsv4_hc_mult);
    ml.get_key(LLM_KV_HYPER_CONNECTION_LOW_RANK, hparams.hc_low_rank);
    // a count of 1 has nothing to mix: transformers configuration_qwen4_exp.py:196, vLLM
    // config.py:49 and SGLang configs/qwen4_exp.py:38 all raise on hc_count <= 1
    if (hparams.dsv4_hc_mult <= 1) {
        throw std::runtime_error(format("%s must be greater than one, got %u",
                                        ml.llm_kv(LLM_KV_HYPER_CONNECTION_COUNT).c_str(), hparams.dsv4_hc_mult));
    }
    qwen4exp_require_nonzero(ml, LLM_KV_HYPER_CONNECTION_LOW_RANK, hparams.hc_low_rank);
    hparams.n_embd_out_impl = hparams.dsv4_hc_mult * hparams.n_embd;

    // the hnorm mode of an MTP head fine-tuned on the per-stream graph; the MTP context takes it unless its params set one
    ml.get_key(LLM_KV_NEXTN_HNORM_PER_STREAM, hparams.nextn_hnorm_per_stream, false);

    ml.get_key(LLM_KV_ATTENTION_INDEXER_HEAD_COUNT, hparams.indexer_n_head);
    ml.get_key(LLM_KV_ATTENTION_INDEXER_KEY_LENGTH, hparams.indexer_head_size);
    ml.get_key(LLM_KV_ATTENTION_INDEXER_TOP_K,      hparams.indexer_top_k);
    qwen4exp_require_nonzero(ml, LLM_KV_ATTENTION_INDEXER_HEAD_COUNT, hparams.indexer_n_head);
    qwen4exp_require_nonzero(ml, LLM_KV_ATTENTION_INDEXER_KEY_LENGTH, hparams.indexer_head_size);
    qwen4exp_require_nonzero(ml, LLM_KV_ATTENTION_INDEXER_TOP_K,      hparams.indexer_top_k);
    ml.get_key_or_arr(LLM_KV_ATTENTION_COMPRESS_RATIOS, hparams.dsv4_compress_ratios, hparams.n_layer_all, false);

    // QSA pools the indexer keys of blocks of compress_ratio cells, one block size for the whole model
    hparams.indexer_kpool = 0;
    for (uint32_t il = 0; il < hparams.n_layer_all; ++il) {
        const uint32_t r = hparams.dsv4_compress_ratios[il];
        if (r == 0) {
            continue;
        }
        if (hparams.indexer_kpool != 0 && r != hparams.indexer_kpool) {
            throw std::runtime_error(format("QSA layers must share one compress ratio, got %u and %u", hparams.indexer_kpool, r));
        }
        hparams.indexer_kpool = r;
    }
    if (hparams.indexer_kpool == 1 || (hparams.indexer_kpool > 0 && hparams.indexer_top_k % hparams.indexer_kpool != 0)) {
        throw std::runtime_error(format("QSA needs a compress ratio above 1 that divides the budget, got %u and %u",
                                        hparams.indexer_kpool, hparams.indexer_top_k));
    }
    // the reference groups the visible tokens in cache order and always keeps the tail
    hparams.indexer_kpool_row         = 2; // raw key | pooled key
    hparams.indexer_kpool_by_order    = true;
    hparams.indexer_kpool_select_tail = true;

    // PLE n-gram hash embeddings; if the key group is absent every field stays zero
    hparams.is_ple_impl.reset();
    hparams.ple_n_heads = 0;

    uint32_t n_ple = 0;
    ml.get_arr_n(LLM_KV_PLE_LAYERS, n_ple, false);
    if (n_ple > 0) {
        std::vector<uint32_t> ple_layers;
        ml.get_arr(LLM_KV_PLE_LAYERS, ple_layers);
        if (n_ple != 1) {
            // hparams holds one set of hash constants, so several PLE modules cannot be represented
            throw std::runtime_error(format("%s lists %u layers, but only one PLE layer is supported",
                                            ml.llm_kv(LLM_KV_PLE_LAYERS).c_str(), n_ple));
        }
        for (uint32_t il : ple_layers) {
            if (il >= hparams.n_layer_all) {
                throw std::runtime_error(format("PLE layer %u is out of range", il));
            }
            hparams.is_ple_impl.set(il);
        }

        ml.get_key(LLM_KV_PLE_NGRAM_SIZE,      hparams.ple_ngram_size);
        ml.get_key(LLM_KV_PLE_HEADS_PER_NGRAM, hparams.ple_heads_per_ngram);
        ml.get_key(LLM_KV_PLE_CONV_KERNEL,     hparams.ple_conv_kernel);
        ml.get_key(LLM_KV_PLE_EOS_TOKEN_ID,    hparams.ple_eos_token_id);
        // optional: files written before this key fall back to the EOS token
        ml.get_key(LLM_KV_PLE_IMAGE_TOKEN_ID,  hparams.ple_image_token_id, false);
        ml.get_key(LLM_KV_EMBEDDING_LENGTH_PER_LAYER, hparams.n_embd_per_layer);
        qwen4exp_require_nonzero(ml, LLM_KV_PLE_CONV_KERNEL,             hparams.ple_conv_kernel);
        qwen4exp_require_nonzero(ml, LLM_KV_EMBEDDING_LENGTH_PER_LAYER,  hparams.n_embd_per_layer);

        hparams.ple_n_heads  = (hparams.ple_ngram_size - 1) * hparams.ple_heads_per_ngram;
        hparams.ple_head_dim = hparams.n_embd_per_layer;
        hparams.ple_embd_token = hparams.ple_image_token_id != 0
            ? (llama_token) hparams.ple_image_token_id
            : (llama_token) hparams.ple_eos_token_id;
        if (hparams.ple_ngram_size < 2 || hparams.ple_ngram_size > LLAMA_MAX_PLE_NGRAM) {
            throw std::runtime_error(format("PLE n-gram size %u is out of range", hparams.ple_ngram_size));
        }
        if (hparams.ple_n_heads == 0 || hparams.ple_n_heads > LLAMA_MAX_PLE_HEADS) {
            throw std::runtime_error(format("PLE head count %u is out of range", hparams.ple_n_heads));
        }

        qwen4exp_require_arr_len(ml, LLM_KV_PLE_LAYER_MULTIPLIERS, hparams.ple_ngram_size);
        qwen4exp_require_arr_len(ml, LLM_KV_PLE_HEAD_OFFSETS,      hparams.ple_n_heads);
        qwen4exp_require_arr_len(ml, LLM_KV_PLE_HEAD_VOCAB_SIZES,  hparams.ple_n_heads);

        ml.get_arr(LLM_KV_PLE_LAYER_MULTIPLIERS, hparams.ple_layer_multipliers);

        // the file stores the head ranges as uint64, so read at that width and narrow to the int32 the gather uses
        std::array<uint64_t, LLAMA_MAX_PLE_HEADS> head_offsets     = {};
        std::array<uint64_t, LLAMA_MAX_PLE_HEADS> head_vocab_sizes = {};
        ml.get_arr(LLM_KV_PLE_HEAD_OFFSETS,     head_offsets);
        ml.get_arr(LLM_KV_PLE_HEAD_VOCAB_SIZES, head_vocab_sizes);
        for (uint32_t h = 0; h < hparams.ple_n_heads; ++h) {
            if (head_vocab_sizes[h] == 0 ||
                head_offsets[h]     > INT32_MAX ||
                head_vocab_sizes[h] > INT32_MAX ||
                head_offsets[h] + head_vocab_sizes[h] > INT32_MAX) {
                throw std::runtime_error(format("PLE head %u range does not fit the int32 row index", h));
            }
            hparams.ple_head_offsets[h]     = (uint32_t) head_offsets[h];
            hparams.ple_head_vocab_sizes[h] = (uint32_t) head_vocab_sizes[h];
        }
    }

    // linear attention everywhere except every full_attention_interval-th layer
    if (!ml.get_key_or_arr(LLM_KV_ATTENTION_RECURRENT_LAYERS, hparams.is_recr_impl, hparams.n_layer_all, false)) {
        uint32_t full_attn_interval = 4;
        ml.get_key(LLM_KV_FULL_ATTENTION_INTERVAL, full_attn_interval, false);
        qwen4exp_require_nonzero(ml, LLM_KV_FULL_ATTENTION_INTERVAL, full_attn_interval);
        for (uint32_t i = 0; i < hparams.n_layer_all; ++i) {
            hparams.is_recr_impl[i] = (i < hparams.n_layer()) && ((i + 1) % full_attn_interval != 0);
        }
    }

    // the PLE conv history is a row of the recurrent cache, which linear layers alone have
    for (uint32_t i = 0; i < hparams.n_layer_all; ++i) {
        if (hparams.is_ple(i) && !hparams.is_recr(i)) {
            throw std::runtime_error(format("PLE layer %u is not a linear attention layer", i));
        }
    }

    switch (hparams.n_layer()) {
        case 40: type = LLM_TYPE_35B_A3B; break;
        case 48: type = LLM_TYPE_A3B; break;
        default: type = LLM_TYPE_UNKNOWN;
    }
}

void llama_model_qwen4exp::load_arch_tensors(llama_model_loader & ml) {
    LLAMA_LOAD_LOCALS;

    const int64_t hc     = hparams.dsv4_hc_mult;
    const int64_t hc_dim = hc * n_embd;
    const int64_t hc_lr  = hparams.hc_low_rank;

    const auto nf = nextn_flags(ml, LLM_TENSOR_HC_ATTN_NORM);
    const int trunk_flags = nf.trunk;
    const int mtp_flags   = nf.mtp;

    tok_embd = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), { n_embd, n_vocab }, 0);

    // there is no output_norm: the final hyper-connection mixer carries it
    // the gammas load as [n_embd, hc] so the grouped norm multiplies them without a graph reshape
    hc_head_norm = create_tensor(tn(LLM_TENSOR_HC_HEAD_NORM, "weight"), { n_embd, hc }, trunk_flags | TENSOR_ALLOW_RESHAPE);
    hc_head_down = create_tensor(tn(LLM_TENSOR_HC_HEAD_DOWN, "weight"), { hc_dim, hc_lr }, trunk_flags);
    hc_head_up   = create_tensor(tn(LLM_TENSOR_HC_HEAD_UP,   "weight"), { hc_lr, hc_dim }, trunk_flags);

    output = create_tensor(tn(LLM_TENSOR_OUTPUT, "weight"), { n_embd, n_vocab }, TENSOR_NOT_REQUIRED);
    if (output == NULL) {
        output = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), { n_embd, n_vocab }, TENSOR_DUPLICATED);
    }

    // flat [ple_head_dim, n_rows] gather target
    if (hparams.ple_n_heads > 0) {
        // the head ranges are what the gather indexes, so they set the minimum row count
        int64_t ple_rows = 0;
        for (uint32_t h = 0; h < hparams.ple_n_heads; ++h) {
            ple_rows = std::max(ple_rows, (int64_t) hparams.ple_head_offsets[h] + hparams.ple_head_vocab_sizes[h]);
        }

        // the converter pads the table; a model synthesised from metadata has no tensor to ask
        const std::string ple_name = tn(LLM_TENSOR_PER_LAYER_TOKEN_EMBD, "weight").str();
        if (const auto * ple_w = ml.get_weight(ple_name.c_str())) {
            if (ple_w->tensor->ne[1] < ple_rows) {
                throw std::runtime_error(format("%s has %" PRId64 " rows, too few for the PLE head ranges (%" PRId64 ")",
                                                ple_name.c_str(), ple_w->tensor->ne[1], ple_rows));
            }
            ple_rows = ple_w->tensor->ne[1];
        }

        per_layer_tok_embd = create_tensor(tn(LLM_TENSOR_PER_LAYER_TOKEN_EMBD, "weight"),
                                           { hparams.ple_head_dim, ple_rows }, TENSOR_READ_LAZY);
        // an FP8 table keeps its checkpoint bytes, so its per-tensor scale is applied after the gather
        per_layer_tok_embd_s = create_tensor(tn(LLM_TENSOR_PER_LAYER_TOKEN_EMBD, "scale"), { 1 }, TENSOR_NOT_REQUIRED);
        if (per_layer_tok_embd_s && per_layer_tok_embd_s->type != GGML_TYPE_F32) {
            throw std::runtime_error(format("%s must be F32", per_layer_tok_embd_s->name));
        }
    }

    auto load_block = [&](int il, int flags) {
        auto & layer = layers[il];

        const int64_t n_ff_exp   = hparams.n_ff_exp() ? hparams.n_ff_exp() : n_ff / std::max<int64_t>(n_expert_used, 1);
        const int64_t n_ff_shexp = hparams.n_ff_shexp ? hparams.n_ff_shexp : n_ff;

        const int64_t head_k_dim = hparams.ssm_d_state;
        const int64_t head_v_dim = hparams.ssm_d_state;
        const int64_t n_k_heads  = hparams.ssm_n_group;
        const int64_t n_v_heads  = hparams.ssm_dt_rank;
        const int64_t key_dim    = head_k_dim * n_k_heads;
        const int64_t value_dim  = head_v_dim * n_v_heads;
        const int64_t conv_dim   = key_dim * 2 + value_dim;

        // matmuls that read the same input: try the merged [a | b] weight the converter writes, else the separate ones
        auto create_merged = [&](llm_tensor t_merged, llm_tensor t_a, llm_tensor t_b, int64_t n_in, int64_t n_a, int64_t n_b,
                ggml_tensor *& merged, ggml_tensor *& a, ggml_tensor *& b) {
            if (flags & TENSOR_SKIP) {
                const int skip = TENSOR_NOT_REQUIRED | TENSOR_SKIP;
                create_tensor(tn(t_merged, "weight", il), { n_in, n_a + n_b }, skip | TENSOR_SKIP_IF_VIRTUAL);
                create_tensor(tn(t_a,      "weight", il), { n_in, n_a },       skip);
                create_tensor(tn(t_b,      "weight", il), { n_in, n_b },       skip);
                return;
            }
            merged = create_tensor(tn(t_merged, "weight", il), { n_in, n_a + n_b }, flags | TENSOR_NOT_REQUIRED | TENSOR_SKIP_IF_VIRTUAL);
            if (!merged) {
                a = create_tensor(tn(t_a, "weight", il), { n_in, n_a }, flags);
                b = create_tensor(tn(t_b, "weight", il), { n_in, n_b }, flags);
            }
        };

        // two HC modules per layer: before the token mixer, before the MoE
        layer.hc_attn_norm   = create_tensor(tn(LLM_TENSOR_HC_ATTN_NORM,   "weight", il), { n_embd, hc }, flags | TENSOR_ALLOW_RESHAPE);
        layer.hc_attn_up     = create_tensor(tn(LLM_TENSOR_HC_ATTN_UP,     "weight", il), { hc_lr, hc_dim }, flags);
        create_merged(LLM_TENSOR_HC_ATTN_DOWN_INJECT, LLM_TENSOR_HC_ATTN_DOWN, LLM_TENSOR_HC_ATTN_INJECT, hc_dim, hc_lr, hc,
                layer.hc_attn_down_inject, layer.hc_attn_down, layer.hc_attn_inject);
        layer.hc_ffn_norm    = create_tensor(tn(LLM_TENSOR_HC_FFN_NORM,    "weight", il), { n_embd, hc }, flags | TENSOR_ALLOW_RESHAPE);
        layer.hc_ffn_up      = create_tensor(tn(LLM_TENSOR_HC_FFN_UP,      "weight", il), { hc_lr, hc_dim }, flags);
        create_merged(LLM_TENSOR_HC_FFN_DOWN_INJECT, LLM_TENSOR_HC_FFN_DOWN, LLM_TENSOR_HC_FFN_INJECT, hc_dim, hc_lr, hc,
                layer.hc_ffn_down_inject, layer.hc_ffn_down, layer.hc_ffn_inject);

        if (!hparams.is_recr(il)) {
            // full attention: wq holds [q|gate] interleaved per head
            create_tensor_qkv(layer, il, n_embd, n_embd_head_k * n_head * 2, n_embd_k_gqa, n_embd_v_gqa, flags);
            layer.wo = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "weight", il), { n_embd_head_k * n_head, n_embd }, flags);

            layer.attn_q_norm = create_tensor(tn(LLM_TENSOR_ATTN_Q_NORM, "weight", il), { n_embd_head_k }, flags);
            layer.attn_k_norm = create_tensor(tn(LLM_TENSOR_ATTN_K_NORM, "weight", il), { n_embd_head_k }, flags);

            const int64_t idx_dim = hparams.indexer_head_size;
            layer.index_q_proj = create_tensor(tn(LLM_TENSOR_INDEXER_Q_PROJ, "weight", il), { n_embd, hparams.indexer_n_head * idx_dim }, flags);
            layer.index_k_proj = create_tensor(tn(LLM_TENSOR_INDEXER_K_PROJ, "weight", il), { n_embd, idx_dim }, flags);
            layer.index_q_norm = create_tensor(tn(LLM_TENSOR_INDEXER_Q_NORM, "weight", il), { idx_dim }, flags);
            layer.index_k_norm = create_tensor(tn(LLM_TENSOR_INDEXER_K_NORM, "weight", il), { idx_dim }, flags);
        } else {
            create_merged(LLM_TENSOR_ATTN_QKV_GATE, LLM_TENSOR_ATTN_QKV, LLM_TENSOR_ATTN_GATE, n_embd, key_dim * 2 + value_dim, value_dim,
                    layer.wqkv_z, layer.wqkv, layer.wqkv_gate);
            layer.ssm_conv1d = create_tensor(tn(LLM_TENSOR_SSM_CONV1D, "weight", il), { hparams.ssm_d_conv, conv_dim }, flags);
            layer.ssm_dt     = create_tensor(tn(LLM_TENSOR_SSM_DT,     "bias",   il), { hparams.ssm_dt_rank }, flags);
            layer.ssm_a      = create_tensor(tn(LLM_TENSOR_SSM_A_NOSCAN,         il), { hparams.ssm_dt_rank }, flags);
            create_merged(LLM_TENSOR_SSM_BETA_ALPHA_CAT, LLM_TENSOR_SSM_BETA, LLM_TENSOR_SSM_ALPHA, n_embd, n_v_heads, n_v_heads,
                    layer.ssm_beta_alpha_cat, layer.ssm_beta, layer.ssm_alpha);
            layer.ssm_norm   = create_tensor(tn(LLM_TENSOR_SSM_NORM,   "weight", il), { head_v_dim }, flags);
            layer.ssm_out    = create_tensor(tn(LLM_TENSOR_SSM_OUT,    "weight", il), { value_dim, n_embd }, flags);
        }

        if (hparams.is_ple(il)) {
            layer.ple_key        = create_tensor(tn(LLM_TENSOR_PLE_KEY,        "weight", il), { n_embd, hc_dim }, flags);
            layer.ple_value      = create_tensor(tn(LLM_TENSOR_PLE_VALUE,      "weight", il), { n_embd, n_embd }, flags);
            layer.ple_norm_key   = create_tensor(tn(LLM_TENSOR_PLE_NORM_KEY,   "weight", il), { n_embd, hc }, flags | TENSOR_ALLOW_RESHAPE);
            layer.ple_norm_query = create_tensor(tn(LLM_TENSOR_PLE_NORM_QUERY, "weight", il), { n_embd, hc }, flags | TENSOR_ALLOW_RESHAPE);
            layer.ple_norm_conv  = create_tensor(tn(LLM_TENSOR_PLE_NORM_CONV,  "weight", il), { n_embd, hc }, flags | TENSOR_ALLOW_RESHAPE);
            layer.ple_conv1d     = create_tensor(tn(LLM_TENSOR_PLE_CONV1D,     "weight", il), { hparams.ple_conv_kernel, 1, hc_dim }, flags | TENSOR_ALLOW_RESHAPE);
        }

        if (n_expert == 0) {
            layer.ffn_gate = create_tensor(tn(LLM_TENSOR_FFN_GATE, "weight", il), { n_embd, hparams.n_ff(il) }, flags);
            layer.ffn_up   = create_tensor(tn(LLM_TENSOR_FFN_UP,   "weight", il), { n_embd, hparams.n_ff(il) }, flags);
            layer.ffn_down = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "weight", il), { hparams.n_ff(il), n_embd }, flags);
            return;
        }

        layer.ffn_gate_inp  = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP,  "weight", il), { n_embd, n_expert }, flags);
        layer.ffn_down_exps = create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS, "weight", il), { n_ff_exp, n_embd, n_expert }, flags);
        create_tensor_gate_up_exps(layer, il, n_embd, n_ff_exp, n_expert, flags);

        layer.ffn_gate_inp_shexp = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP_SHEXP, "weight", il), { n_embd }, flags);
        layer.ffn_gate_shexp     = create_tensor(tn(LLM_TENSOR_FFN_GATE_SHEXP,     "weight", il), { n_embd, n_ff_shexp }, flags);
        layer.ffn_up_shexp       = create_tensor(tn(LLM_TENSOR_FFN_UP_SHEXP,       "weight", il), { n_embd, n_ff_shexp }, flags);
        layer.ffn_down_shexp     = create_tensor(tn(LLM_TENSOR_FFN_DOWN_SHEXP,     "weight", il), { n_ff_shexp, n_embd }, flags);
    };

    for (int il = 0; il < n_layer; ++il) {
        load_block(il, trunk_flags);
    }

    // the MTP block: one full-attention QSA layer fed by [enorm(e) ; hnorm(h)_s] -> eh_proj per hc stream
    for (int il = n_layer; il < n_layer_all; ++il) {
        load_block(il, mtp_flags);

        auto & nextn = layers[il].nextn;
        nextn.eh_proj      = create_tensor(tn(LLM_TENSOR_NEXTN_EH_PROJ,      "weight", il), { 2*n_embd, n_embd }, mtp_flags);
        nextn.enorm        = create_tensor(tn(LLM_TENSOR_NEXTN_ENORM,        "weight", il), { n_embd }, mtp_flags);
        // one RMS over the whole hc*n_embd trunk residual, not per hc stream (as in the reference MTP)
        nextn.hnorm        = create_tensor(tn(LLM_TENSOR_NEXTN_HNORM,        "weight", il), { hc_dim }, mtp_flags);
        nextn.hc_head_norm = create_tensor(tn(LLM_TENSOR_NEXTN_HC_HEAD_NORM, "weight", il), { n_embd, hc }, mtp_flags | TENSOR_ALLOW_RESHAPE);
        nextn.hc_head_down = create_tensor(tn(LLM_TENSOR_NEXTN_HC_HEAD_DOWN, "weight", il), { hc_dim, hc_lr }, mtp_flags);
        nextn.hc_head_up   = create_tensor(tn(LLM_TENSOR_NEXTN_HC_HEAD_UP,   "weight", il), { hc_lr, hc_dim }, mtp_flags);
    }
}

std::unique_ptr<llm_graph_context> llama_model_qwen4exp::build_arch_graph(const llm_graph_params & params) const {
    if (params.gtype == LLM_GRAPH_TYPE_DECODER_MTP) {
        return std::make_unique<graph_mtp>(params);
    }
    return std::make_unique<graph>(params);
}

// DFlash drafters read the layer inputs as [n_embd, T] rows, so collapse the streams
static ggml_tensor * hc_stream_mean(ggml_context * ctx, ggml_tensor * x) {
    const int64_t n_embd = x->ne[0];
    const int64_t hc     = x->ne[1];
    const int64_t nt     = x->ne[2];

    ggml_tensor * acc = ggml_view_2d(ctx, x, n_embd, nt, x->nb[2], 0);
    for (int64_t s = 1; s < hc; ++s) {
        acc = ggml_add(ctx, acc, ggml_view_2d(ctx, x, n_embd, nt, x->nb[2], s*x->nb[1]));
    }

    return ggml_scale(ctx, acc, 1.0f / (float) hc);
}

// Hyper-connections keep hc parallel residual streams [n_embd, hc, T] in place of layer norms.
// build_hc_mix returns the mixed [n_embd, T] stream and the [hc, T] scatter weights.
llama_model_qwen4exp::graph::hc_mix
llama_model_qwen4exp::graph::build_hc_mix(
        ggml_tensor *  x,
        ggml_tensor *  w_norm,
        ggml_tensor *  w_down,
        ggml_tensor *  w_up,
        ggml_tensor *  w_inject,
        ggml_tensor *  w_down_inject,
        int            il) {
    const int64_t hc     = hparams.dsv4_hc_mult;
    const int64_t hc_dim = hc * n_embd;
    const int64_t nt     = x->ne[2];

    // grouped RMSNorm: reduce over one stream, then scale all streams with the [n_embd, hc] gamma
    // the converter folded each gamma to (1 + w)
    ggml_tensor * xn = ggml_mul(ctx0, ggml_rms_norm(ctx0, x, hparams.f_norm_rms_eps), w_norm);
    xn = ggml_reshape_2d(ctx0, xn, hc_dim, nt);
    cb(xn, "hc_norm", il);

    ggml_tensor * lo = nullptr;
    ggml_tensor * inject = nullptr;
    if (w_down_inject) {
        // one matmul for both: the hc_down rows, then the hc_inject rows
        const int64_t n_lo = w_down_inject->ne[1] - hc;
        ggml_tensor * lo_inject = build_lora_mm(w_down_inject, xn);
#ifdef GGML_HIP_GFX1103_FAST
        if (il >= 0 && lo_inject->op == GGML_OP_MUL_MAT && ggml_kperf_on(GGML_KPERF_QWEN4_HC_DOWN_Q8) &&
                qwen4exp_rocm_dev(cparams, model, loras, il) != nullptr) {
            ggml_q35moe_fuse_mark_entry(lo_inject, GGML_KPERF_QWEN4_HC_DOWN_Q8);
        }
#endif
        // scale the combined rows before the split; both lo and inject use 1/hc
        lo_inject = ggml_scale(ctx0, lo_inject, 1.0f / (float) hc);
        lo     = ggml_view_2d(ctx0, lo_inject, n_lo, nt, lo_inject->nb[1], 0);
        inject = ggml_view_2d(ctx0, lo_inject, hc, nt, lo_inject->nb[1], ggml_row_size(lo_inject->type, n_lo));
        cb(inject, "hc_inject", il);
    } else {
        lo = ggml_scale(ctx0, build_lora_mm(w_down, xn), 1.0f / (float) hc);
    }
    lo = ggml_silu(ctx0, lo);
    ggml_tensor * gate = build_lora_mm(w_up, lo);
    cb(gate, "hc_gate", il);

    ggml_tensor * mixed = nullptr;
    if (cparams.fused_dsv4_hc_pre && il >= 0) {
#ifdef GGML_HIP_GFX1103_FAST
        if (gate->op == GGML_OP_MUL_MAT && ggml_kperf_on(GGML_KPERF_QWEN4_HC_UP_PRE) && qwen4exp_rocm_dev(cparams, model, loras, il) != nullptr) {
            ggml_q35moe_fuse_mark_entry(gate, GGML_KPERF_QWEN4_HC_UP_PRE);
        }
#endif
        // sigmoid gate and mean over the streams in one op
        mixed = ggml_dsv4_hc_pre_gated(ctx0,
                ggml_reshape_3d(ctx0, xn,   n_embd, hc, nt),
                ggml_reshape_3d(ctx0, gate, n_embd, hc, nt), 1.0f / (float) hc);
        res->add_fused_node({LLM_FUSED_OP_DSV4_HC_PRE, mixed, il});
    } else {
        ggml_tensor * gated = ggml_mul(ctx0, xn, ggml_sigmoid(ctx0, gate));
        gated = ggml_reshape_3d(ctx0, gated, n_embd, hc, nt);

        // collapse the streams by their mean
        mixed = ggml_view_2d(ctx0, gated, n_embd, nt,
                ggml_row_size(gated->type, n_embd) * hc, 0);
        mixed = ggml_cont(ctx0, mixed);
        for (int64_t c = 1; c < hc; ++c) {
            ggml_tensor * s = ggml_view_2d(ctx0, gated, n_embd, nt,
                    ggml_row_size(gated->type, n_embd) * hc,
                    ggml_row_size(gated->type, n_embd) * c);
            mixed = ggml_add(ctx0, mixed, s);
        }
        mixed = ggml_scale(ctx0, mixed, 1.0f / (float) hc);
    }
    cb(mixed, "hc_mixed", il);

    if (!w_down_inject && w_inject) {
        inject = ggml_scale(ctx0, build_lora_mm(w_inject, xn), 1.0f / (float) hc);
        cb(inject, "hc_inject", il);
    }

    return { mixed, inject };
}

ggml_tensor * llama_model_qwen4exp::graph::build_hc_combine(
        ggml_tensor * residual,
        ggml_tensor * block_out,
        ggml_tensor * inject,
        int           il) {
    const int64_t hc = hparams.dsv4_hc_mult;
    const int64_t nt = residual->ne[2];

    // 2*sigmoid centres the scatter weights on 1, so a zero injection is a plain residual add
    ggml_tensor * w_sig = ggml_sigmoid(ctx0, inject);
    ggml_tensor * w     = ggml_scale(ctx0, w_sig, 2.0f);

    ggml_tensor * cur = nullptr;
    if (cparams.fused_dsv4_hc_post && il >= 0) {
#ifdef GGML_HIP_GFX1103_FAST
        if (ggml_kperf_on(GGML_KPERF_QWEN4_HC_FUSE) && qwen4exp_rocm_dev(cparams, model, loras, il) != nullptr) {
            ggml_q35moe_fuse_mark_entry(w_sig, GGML_KPERF_QWEN4_HC_FUSE);
        }
#endif
        // identity comb: every stream adds the same block output, scaled by its own weight
        cur = ggml_dsv4_hc_post(ctx0, block_out, residual, w, nullptr);
        res->add_fused_node({LLM_FUSED_OP_DSV4_HC_POST, cur, il});
    } else {
        w = ggml_reshape_3d(ctx0, w, 1, hc, nt);

        ggml_tensor * b = ggml_reshape_3d(ctx0, block_out, n_embd, 1, nt);
        b = ggml_repeat_4d(ctx0, b, n_embd, hc, nt, 1);

        cur = ggml_add(ctx0, residual, ggml_mul(ctx0, b, w));
    }
    cb(cur, "hc_combine", il);

    return cur;
}

static bool qwen4exp_qsa_dense_shallow(
        const llm_graph_params & params,
        const llama_memory_hybrid_idx_context * mctx_hyb,
        const llama_hparams & hparams) {
    if (!ggml_kperf_on(GGML_KPERF_QWEN4_QSA_DENSE_SHALLOW)) {
        return false;
    }
    const auto & cparams = params.cparams;
    const auto & ubatch  = params.ubatch;
    if (!mctx_hyb || !mctx_hyb->get_idx() || hparams.indexer_kpool == 0 ||
            hparams.indexer_top_k < hparams.indexer_kpool) {
        return false;
    }
    // In causal text prefill (T >= 5, no image embd, strictly increasing 1D positions per sequence,
    // single-seq tokens, no eval callback), when total complete pools across sequences in this ubatch
    // fit within the top-k pool budget (n_pool_ub <= indexer_top_k / kpool), every visible causal pool
    // is guaranteed to be selected, so QSA selection is mathematically identical to dense causal attention
    // (while build_qsa_store still populates mem_idx for deeper ubatches and decode).
    if (!cparams.causal_attn || ubatch.embd != nullptr || cparams.cb_eval != nullptr ||
            ubatch.n_tokens < 5 || !mctx_hyb->kpool_ub_strict_pos()) {
        return false;
    }
    if (mctx_hyb->get_n_kpool_ub() > hparams.indexer_top_k / hparams.indexer_kpool) {
        return false;
    }
    // the dense mask spans the cell lists of the ubatch's sequences (kv rows) or all the cells: at most the width that the
    // reserve takes for it (cells outside the pools, f.ex. after a gap in the positions, can make the lists longer)
    const auto * attn = mctx_hyb->get_attn();
    const uint32_t n_kv_rows = cparams.fused_kv_rows ? attn->get_n_kv_rows() : 0;
    if ((n_kv_rows > 0 ? n_kv_rows : attn->get_n_kv()) > mctx_hyb->get_kpool_dense_n_kv()) {
        return false;
    }
    for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
        if (ubatch.n_seq_id[i] != 1) {
            return false;
        }
    }
    return true;
}

// qwen4.qsa_tok: the class of a ubatch of the QSA layers [il_begin, il_end) of a target or (draft) an MTP draft graph with outputs, and
// the calls of the op in class F, see below
static llama_model_qwen4exp::graph::qsa_tok_route qwen4exp_tok_route(const llm_graph_params & params, const llama_model & model,
        const llama_memory_hybrid_idx_context * mctx_hyb, const llama_hparams & hparams, int il_begin, int il_end, bool draft);

// qwen4.qsa_tok: the reasons of class U of a target ubatch that need no probe of the op (llama_qsa_tok_miss without the shape); a reserve
// state of a class-F topology gives one owner and no position instead of its dummy ubatch's (llama_qsa_tok_ub_of)
static uint32_t qwen4exp_tok_miss_cfg(const llm_graph_params & params, const llama_memory_hybrid_idx_context * mctx_hyb) {
    // the scheduler-only fixture arm (tests only): class U with that one reason, before any other reason or the probe
    if (params.cparams.qwen4_sched_only) {
        return LLAMA_QSA_TOK_MISS_SCHED_ONLY;
    }
    const auto & ubatch = params.ubatch;
    llama_pos pos_max = 0;
    for (uint32_t i = 0; ubatch.pos != nullptr && i < ubatch.n_tokens; ++i) {
        pos_max = std::max(pos_max, ubatch.pos[i]);
    }
    const bool kv_f16 = mctx_hyb->get_attn()->type_k() == GGML_TYPE_F16;
    const llama_qsa_tok_ub_in ub = llama_qsa_tok_ub_of(mctx_hyb->kpool_reserve_pin(), pos_max, mctx_hyb->kpool_one_owner());
    // qwen4.qsa_tok / qwen4.qsa_tok_body off: the U25 switch, which acts only with the test flag
    const auto & u25 = llama_qwen4_u25_get();
    return llama_qsa_tok_miss(params.cparams.qwen4_cfg_u, !u25.qsa_tok_off, !u25.qsa_tok_body_off,
            kv_f16, ubatch.n_tokens, ub.pos_max, ub.one_owner, /*shape_ok =*/ true);
}

// qwen4.qsa_tok: the list mode of a class-F ubatch, the k-pool mode rule (llama_kpool_mode_f): ROWS_ONLY when every row sees at most
// n_top own pools, the lists need no score; a draft graph with outputs is SCORED at every T; the mode force of the U25 switch (test
// flag only) makes it SCORED; a reserve state of a class-F topology gives its pinned mode (llama_qsa_tok_rows_only_of)
static bool qwen4exp_tok_rows_only(const llm_graph_params & params, const llama_memory_hybrid_idx_context * mctx_hyb,
        const llama_hparams & hparams, bool draft) {
    return !llama_qwen4_u25_get().force_scored && llama_qsa_tok_rows_only_of(mctx_hyb->kpool_reserve_pin(), draft,
            llama_kpool_mode_f(draft, false, params.ubatch.n_tokens, mctx_hyb->kpool_one_owner(), mctx_hyb->get_kpool_nv_max(),
                    hparams.indexer_top_k / hparams.indexer_kpool) == LLAMA_KPOOL_ROWS_ONLY);
}

llama_model_qwen4exp::graph::graph(const llm_graph_params & params) :
    llm_build_delta_net_base(params) {
    const int64_t hc = hparams.dsv4_hc_mult;

    GGML_ASSERT(hparams.n_embd_head_v() == hparams.n_embd_head_k());

    auto * inp = build_inp_mem_hybrid();

    // qwen4exp always builds llama_memory_hybrid_idx, so this downcast is safe
    // the indexer cache inside it is absent when the GGUF has no indexer tensors
    const auto * mctx_hyb = static_cast<const llama_memory_hybrid_idx_context *>(inp->mctx);

    const llama_kv_cache_context * mctx_idx = mctx_hyb->get_idx();
    if (mctx_idx) {
        GGML_ASSERT(mctx_idx->get_n_kv() == inp->mctx->get_attn()->get_n_kv() &&
                "the indexer cache must track the attention cache cell for cell");
    }

    ggml_tensor * ple_emb = nullptr;
    if (hparams.ple_n_heads > 0) {
        ple_emb = build_inp_ple(mctx_hyb);
        // make sure ple_emb and build_inp_embd are in the same graph split
        ggml_build_forward_expand(gf, ple_emb);
    }

    ggml_tensor * inpL = build_inp_embd(model.tok_embd);
    cb(inpL, "model.input_embed", -1);
    ggml_build_forward_expand(gf, inpL);

    // the QSA layers share one set of k-pool inputs
    // the CUDA lightning indexer takes 32 or 64 heads, QSA has a few, so it scores with plain ops
    llm_graph_input_kpool * inp_kpool = nullptr;
    const qsa_tok_route route = mctx_idx && hparams.indexer_kpool > 0 ? qwen4exp_tok_route(params, model, mctx_hyb, hparams, 0, n_layer, false)
                                                                      : qsa_tok_route{};
    if (mctx_idx && hparams.indexer_kpool > 0 && route.miss == 0) {
        // class F: every QSA layer runs qwen4.qsa_tok, on the picks of the selector or (ROWS_ONLY) on every visible own pool; no
        // dense_shallow
        inp_kpool = build_inp_kpool(mctx_hyb, route.rows_only ? LLAMA_KPOOL_ROWS_ONLY : LLAMA_KPOOL_SCORED, /*track_dense_shallow=*/ false,
                0, n_layer, &route);
    } else if (mctx_idx && hparams.indexer_kpool > 0) {
        const bool dense_shallow = qwen4exp_qsa_dense_shallow(params, mctx_hyb, hparams);
        inp_kpool = build_inp_kpool(mctx_hyb, dense_shallow ? LLAMA_KPOOL_STORE_ONLY : LLAMA_KPOOL_SCORED,
                /*track_dense_shallow=*/ true, 0, n_layer, &route);
        if (dense_shallow && ggml_kperf_trace(GGML_KPERF_QWEN4_QSA_DENSE_SHALLOW)) {
            LLAMA_LOG_INFO("QWEN4_QSA_DENSE_SHALLOW_HIT T=%u pools=%u budget=%u kv=%u\n",
                    ubatch.n_tokens, mctx_hyb->get_n_kpool_ub(),
                    hparams.indexer_top_k / hparams.indexer_kpool, mctx_idx->get_n_kv());
        }
    }

    ggml_tensor * inp_pos     = build_inp_pos();
    ggml_tensor * inp_out_ids = build_inp_out_ids();

    // the wide residual starts as hc identical copies of the embedding
    ggml_tensor * res_hc = ggml_repeat_4d(ctx0,
            ggml_reshape_3d(ctx0, inpL, n_embd, 1, n_tokens),
            n_embd, hc, n_tokens, 1);
#ifdef GGML_HIP_GFX1103_FAST
    // qwen4.hc_init_norm: the copies and the grouped norm of the first hc mix in one kernel
    if (ggml_kperf_on(GGML_KPERF_QWEN4_HC_INIT_NORM) && qwen4exp_rocm_dev(cparams, model, loras, 0) != nullptr) {
        ggml_q35moe_fuse_mark_entry(res_hc, GGML_KPERF_QWEN4_HC_INIT_NORM);
    }
#endif
    cb(res_hc, "hc_init", -1);
    // make sure hc_init is in the same graph split as the first layer (-sm tensor)
    ggml_build_forward_expand(gf, res_hc);

#ifdef GGML_HIP_GFX1103_FAST
    ggml_tensor * first_mix = nullptr;
#endif
    for (int il = 0; il < n_layer; ++il) {
        if ((size_t) il < cparams.embeddings_layer_inp.size() && cparams.embeddings_layer_inp[il]) {
            res->t_layer_inp[il] = hc_stream_mean(ctx0, res_hc);
            cb(res->t_layer_inp[il], "layer_inp", il);
            ggml_build_forward_expand(gf, res->t_layer_inp[il]);
        }

        if (hparams.is_ple(il)) {
            res_hc = build_ple(inp->get_recr(), ple_emb, res_hc, il);
        }

        hc_mix attn_mix = build_hc_mix(res_hc,
                model.layers[il].hc_attn_norm,
                model.layers[il].hc_attn_down,
                model.layers[il].hc_attn_up,
                model.layers[il].hc_attn_inject,
                model.layers[il].hc_attn_down_inject,
                il);
        ggml_tensor * cur = attn_mix.cur;
#ifdef GGML_HIP_GFX1103_FAST
        if (il == 0) {
            first_mix = cur;
        }
#endif

        ggml_build_forward_expand(gf, cur);

        if (hparams.is_recr(il)) {
            cur = build_layer_attn_linear(inp->get_recr(), cur, il);
        } else {
            cur = build_layer_attn(inp->get_attn(), mctx_hyb, inp_kpool, cur, inp_pos, il);
        }

        if (il == n_layer - 1 && crop_before_nextn(inp_out_ids)) {
            // everything below is per token, so drop the rows that produce no output
            cur = ggml_get_rows(ctx0, cur, inp_out_ids);
            attn_mix.inject = ggml_get_rows(ctx0, attn_mix.inject, inp_out_ids);

            res_hc = ggml_reshape_2d(ctx0, res_hc, n_embd*hc, res_hc->ne[2]);
            res_hc = ggml_get_rows(ctx0, res_hc, inp_out_ids);
            res_hc = ggml_reshape_3d(ctx0, res_hc, n_embd, hc, res_hc->ne[1]);
        }

        res_hc = build_hc_combine(res_hc, cur, attn_mix.inject, il);

        hc_mix ffn_mix = build_hc_mix(res_hc,
                model.layers[il].hc_ffn_norm,
                model.layers[il].hc_ffn_down,
                model.layers[il].hc_ffn_up,
                model.layers[il].hc_ffn_inject,
                model.layers[il].hc_ffn_down_inject,
                il);
        cur = ffn_mix.cur;

        cur = build_layer_ffn(cur, il);
        cb(cur, "ffn_out", il);

        res_hc = build_hc_combine(res_hc, cur, ffn_mix.inject, il);

        // "l_last" is the layer output name that build_cvec and imatrix look for
        cb(res_hc, "l_last", il);
    }

#ifdef GGML_HIP_GFX1103_FAST
    if (first_mix && n_tokens >= ggml_qwen4_prefill_event_min_tokens && !cparams.training &&
            ggml_kperf_on(GGML_KPERF_QWEN4_PREFILL_EVENT) &&
            qwen4exp_rocm_dev(cparams, model, loras, 0) != nullptr) {
        ggml_qwen4_mark_prefill_event(first_mix, res_hc, cparams.embeddings_nextn, cparams.embeddings_nextn_masked);
    }
#endif

    // the MTP head reads the hc-wide residual, before the final mixer
    res->t_h_nextn = ggml_reshape_2d(ctx0, res_hc, n_embd*hc, res_hc->ne[2]);
    cb(res->t_h_nextn, "h_nextn", -1);
    ggml_build_forward_expand(gf, res->t_h_nextn);

    if (crop_after_nextn(inp_out_ids)) {
        res_hc = ggml_reshape_2d(ctx0, res_hc, n_embd*hc, res_hc->ne[2]);
        res_hc = ggml_get_rows(ctx0, res_hc, inp_out_ids);
        res_hc = ggml_reshape_3d(ctx0, res_hc, n_embd, hc, res_hc->ne[1]);
    }

    // the final mixer is the output norm: there is no separate one
    hc_mix head_mix = build_hc_mix(res_hc,
            model.hc_head_norm, model.hc_head_down, model.hc_head_up,
            nullptr, nullptr, -1);
    ggml_tensor * cur = head_mix.cur;

    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    cur = build_lora_mm(model.output, cur, model.output_s);
    cb(cur, "result_output", -1);
    res->t_logits = cur;
}

// an MTP draft model loaded with no_tok_embd_output has no token embedding and no output head, it takes those of the target
// (cparams.model_io, the model of the ctx_other given at context creation; the context constructor checks it and throws, the asserts
// below are a backstop)
static const llama_model & llama_model_qwen4exp_io_model(const llama_model & model, const llama_cparams & cparams) {
    if (model.tok_embd != nullptr && model.output != nullptr) {
        return model;
    }
    GGML_ASSERT(cparams.model_io != nullptr && "qwen4exp MTP: the model has no token embedding or output head, and no target model");
    const llama_model & other = *cparams.model_io;
    GGML_ASSERT(other.tok_embd != nullptr && other.output != nullptr && "qwen4exp MTP: the target model has no token embedding or output head");
    GGML_ASSERT(other.tok_embd->ne[0] == model.hparams.n_embd && other.tok_embd->ne[1] == (int64_t) model.vocab.n_tokens() &&
            other.output->ne[0] == model.hparams.n_embd && other.output->ne[1] == (int64_t) model.vocab.n_tokens() &&
            "qwen4exp MTP: the token embedding or output head of the target model has another shape");
    return other;
}

static bool qwen4exp_mtpstore(const llama_cparams & cparams, const int64_t n_outputs) {
    if (!ggml_kperf_on(GGML_KPERF_QWEN35MOE_MTPSTORE) || n_outputs != 0) {
        return false;
    }

    const char * why =
        cparams.training                                             ? "the graph is for training" :
        cparams.cb_eval != nullptr                                   ? "an eval callback is set" :
        cparams.embeddings                                           ? "the context outputs embeddings" :
        cparams.embeddings_nextn && !cparams.embeddings_nextn_masked ? "the hidden rows of all tokens are read" : nullptr;

    static std::atomic<const char *> logged { nullptr };
    const char * state = why != nullptr ? why : "used";
    if (logged.exchange(state) != state) {
        if (why != nullptr) {
            LLAMA_LOG_WARN("qwen4exp: no effect of qwen35moe.mtpstore: %s\n", why);
        } else {
            LLAMA_LOG_INFO("qwen4exp: qwen35moe.mtpstore is used, MTP graphs without outputs only store K, V and indexer K\n");
        }
    }

    return why == nullptr;
}

bool llama_model_qwen4exp::graph_store_only(const llama_cparams & cparams) const {
    return cparams.ctx_type == LLAMA_CONTEXT_TYPE_MTP && qwen4exp_mtpstore(cparams, 0);
}

// The MTP eh_proj product, [2*n_embd, hc, T] -> [n_embd, hc, T]. The reference is the 3D product: T products of hc columns, which
// read the weight once per token (the catch-up of a prompt ubatch of 1024 tokens reads it 1024 times).
// qwen4.mtp_eh_pairs (exact): products of g = QWEN4EXP_EH_MAX_COLS / hc tokens (g*hc columns, src1 viewed as [2*n_embd, g*hc, T/g]),
// the tokens after the last full group in their own product, concatenated; the weight is read once per group. On gfx1103
// mul_mat_vec_q runs every row of a product of 2 to 8 columns as one warp with the same loop over K for each column, so every column
// is the same sum as in a product of hc columns (hip-mmvq-cols checks the types of qwen4exp_eh_pairs_type at the Qwen4 shapes).
#ifdef GGML_HIP_GFX1103_FAST
static constexpr int64_t QWEN4EXP_EH_MAX_COLS = LLAMA_QWEN4_EH_MAX_COLS; // MMVQ_MAX_BATCH_SIZE of ggml-cuda/mmvq.cuh

// the weight types of the hip-mmvq-cols checks
static bool qwen4exp_eh_pairs_type(const ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q4_0: case GGML_TYPE_Q4_1: case GGML_TYPE_Q5_0: case GGML_TYPE_Q5_1: case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q2_K: case GGML_TYPE_Q3_K: case GGML_TYPE_Q4_K: case GGML_TYPE_Q5_K: case GGML_TYPE_Q6_K:
        case GGML_TYPE_IQ4_NL: case GGML_TYPE_IQ4_XS:
            return true;
        default:
            return false;
    }
}
#endif

static void qwen4exp_log_rows_off(const char * why, const int64_t n_out, const int64_t n_rows) {
    static std::mutex mutex;
    static std::vector<const char *> seen;
    std::lock_guard<std::mutex> lock(mutex);
    for (const char * s : seen) {
        if (s == why) {
            return;
        }
    }
    seen.push_back(why);
    LLAMA_LOG_WARN("qwen4exp: an MTP graph with %lld outputs computes the whole output head, the logits row list (%lld rows, --spec-draft-shortlist) is not used there: %s\n",
            (long long) n_out, (long long) n_rows, why);
}

// the STORE_ONLY witness of an MTP mirror graph gf: its stores and attention nodes into its k-pool input, which adds them to routes per
// computed graph (defined after llm_graph_input_kpool)
static void qwen4exp_store_only_witness(llama_model_qwen4exp::llm_graph_input_kpool * inp, ggml_cgraph * gf, llama_qsa_tok_routes * routes);

llama_model_qwen4exp::graph_mtp::graph_mtp(const llm_graph_params & params) :
    graph(params, no_build{}) {
    GGML_ASSERT(hparams.n_layer_nextn == 1 && "qwen4exp MTP has a single block");
    ASSERT_EMBD_OR_TOKEN(ubatch);

    const int64_t hc = hparams.dsv4_hc_mult;
    GGML_ASSERT(hparams.n_embd_out() == (uint32_t) (n_embd*hc) && "qwen4exp MTP hidden width mismatch");

    const int il = hparams.n_layer();
    const auto & layer = model.layers[il];

    GGML_ASSERT(layer.nextn.eh_proj && layer.nextn.enorm && layer.nextn.hnorm && layer.nextn.hc_head_norm &&
            "MTP block missing, load the model with MTP enabled");

    auto inp = std::make_unique<llm_graph_input_embd_h>(hparams.n_embd_inp(), hparams.n_embd_out());

    inp->tokens = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
    ggml_set_input(inp->tokens);

    inp->embd = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, hparams.n_embd_inp(), n_tokens);
    ggml_set_input(inp->embd);

    inp->h = build_inp_embd_state(inp.get(), hparams.n_embd_out());

    const llama_model & model_io = llama_model_qwen4exp_io_model(model, cparams);

    ggml_tensor * tok_embd;
    if (ubatch.token) {
        tok_embd = ggml_get_rows(ctx0, model_io.tok_embd, inp->tokens);
    } else {
        tok_embd = inp->embd;
    }
    cb(tok_embd, "mtp_tok_embd", il);

    ggml_tensor * h = inp->h;

    res->add_input(std::move(inp));

    const bool store_only = qwen4exp_mtpstore(cparams, n_outputs);

    auto * inp_hyb = build_inp_mem_hybrid();
    const auto * mctx_hyb = static_cast<const llama_memory_hybrid_idx_context *>(inp_hyb->mctx);

    // the draft memory has no recurrent layer, but its input still has to be allocated
    ggml_build_forward_expand(gf, inp_hyb->get_recr()->s_copy);

    llm_graph_input_kpool * inp_kpool = nullptr;
    if (mctx_hyb->get_idx() && hparams.indexer_kpool > 0) {
        GGML_ASSERT(mctx_hyb->get_idx()->get_n_kv() == mctx_hyb->get_attn()->get_n_kv() &&
                "the indexer cache must track the attention cache cell for cell");
        if (store_only) {
            // the zero-output mirror runs no attention: no class (STORE_ONLY)
            inp_kpool = build_inp_kpool(mctx_hyb, LLAMA_KPOOL_STORE_ONLY, /*track_dense_shallow=*/ false, il, il + 1);
        } else {
            // a draft graph with outputs: class F runs qwen4.qsa_tok SCORED (never ROWS_ONLY), class U the route of before
            const qsa_tok_route route = qwen4exp_tok_route(params, model, mctx_hyb, hparams, il, il + 1, true);
            inp_kpool = build_inp_kpool(mctx_hyb, LLAMA_KPOOL_SCORED, /*track_dense_shallow=*/ false, il, il + 1, &route);
        }
    }

    ggml_tensor * inp_pos     = build_inp_pos();
    ggml_tensor * inp_out_ids = store_only ? nullptr : build_inp_out_ids();

    // hnorm (pre_fc_norm_hidden) is one RMS norm over the whole hc*n_embd row, the hc streams are split only after it (vLLM and
    // SGLang Qwen4 MTP, upstream #33778); per stream, the draft steps after the first one (h = the MTP block's own residual)
    // got streams of unequal size scaled to the same size
    ggml_tensor * h_norm = nullptr;
    if (cparams.mtp_hnorm_type == LLAMA_MTP_HNORM_TYPE_STREAM) {
        // one RMS norm per stream, as llama.cpp did before #33778 (MTP heads fine-tuned on that graph);
        // the weight view goes into the graph first, so the norm and its multiply stay next to each other (fusion, as before #33778)
        ggml_tensor * w = ggml_reshape_2d(ctx0, layer.nextn.hnorm, n_embd, hc);
        ggml_build_forward_expand(gf, w);
        h_norm = build_norm(ggml_reshape_3d(ctx0, h, n_embd, hc, n_tokens), w, nullptr, LLM_NORM_RMS, il);
    } else {
        h_norm = build_norm(h, layer.nextn.hnorm, nullptr, LLM_NORM_RMS, il);
        h_norm = ggml_reshape_3d(ctx0, h_norm, n_embd, hc, n_tokens);
    }
    cb(h_norm, "mtp_hnorm", il);

    ggml_tensor * e_norm = build_norm(tok_embd, layer.nextn.enorm, nullptr, LLM_NORM_RMS, il);
    e_norm = ggml_repeat_4d(ctx0, ggml_reshape_3d(ctx0, e_norm, n_embd, 1, n_tokens), n_embd, hc, n_tokens, 1);
    cb(e_norm, "mtp_enorm", il);

    // eh_proj (qwen4.mtp_eh_pairs: see QWEN4EXP_EH_MAX_COLS); the group size depends on the model and the context only, so a
    // graph of the same size is reused with the same form
    ggml_tensor * eh_in = ggml_concat(ctx0, e_norm, h_norm, 0); // [2*n_embd, hc, n_tokens]
    int64_t eh_group = 1;
#ifdef GGML_HIP_GFX1103_FAST
    if (ggml_kperf_on(GGML_KPERF_QWEN4_MTP_EH_PAIRS) && ggml_kperf_device_ok() && hc <= QWEN4EXP_EH_MAX_COLS &&
            qwen4exp_eh_pairs_type(layer.nextn.eh_proj->type) && qwen4exp_rocm_dev(cparams, model, loras, il) != nullptr) {
        eh_group = llama_qwen4_eh_group(hc); // QWEN4EXP_EH_MAX_COLS / hc
    }
#endif

    ggml_tensor * res_hc = nullptr;
    if (eh_group >= 2 && n_tokens >= eh_group) {
        // groups of eh_group tokens as [2*n_embd, eh_group*hc, n_tokens/eh_group] (the same memory), the tokens after the last full
        // group as their own 3D product
        const int64_t n_grp  = n_tokens / eh_group;
        const int64_t n_rest = n_tokens % eh_group;
        ggml_tensor * grp = ggml_view_3d(ctx0, eh_in, 2*n_embd, eh_group*hc, n_grp, eh_in->nb[1], eh_group*eh_in->nb[2], 0);
        ggml_tensor * proj = build_lora_mm(layer.nextn.eh_proj, grp);
#ifdef GGML_HIP_GFX1103_FAST
        if (store_only && cparams.mtp_hnorm_type == LLAMA_MTP_HNORM_TYPE_STREAM && hc == 4 && eh_group == 2 &&
                layer.nextn.eh_proj->type == GGML_TYPE_Q8_0 && proj->op == GGML_OP_MUL_MAT &&
                ggml_kperf_mtp_eh_q8_on()) {
            ggml_q35moe_fuse_mark_entry(proj, GGML_KPERF_QWEN4_MTP_EH_Q8);
        }
        if (ggml_kperf_trace(GGML_KPERF_QWEN4_MTP_EH_Q8) && ggml_q35moe_fuse_entry(proj) == GGML_KPERF_QWEN4_MTP_EH_Q8) {
            LLAMA_LOG_INFO("QWEN4_MTP_EH_Q8_MARK T=%ld\n", long(n_tokens));
        }
#endif
        res_hc = ggml_reshape_3d(ctx0, proj, n_embd, hc, n_grp*eh_group);
        if (n_rest > 0) {
            ggml_tensor * rest = ggml_view_3d(ctx0, eh_in, 2*n_embd, hc, n_rest, eh_in->nb[1], eh_in->nb[2], n_grp*eh_group*eh_in->nb[2]);
            res_hc = ggml_concat(ctx0, res_hc, build_lora_mm(layer.nextn.eh_proj, rest), 2);
        }
        if (ggml_kperf_trace(GGML_KPERF_QWEN4_MTP_EH_PAIRS)) {
            LLAMA_LOG_INFO("QWEN4_MTP_EH_PAIRS_HIT T=%ld hc=%ld group=%ld rest=%ld\n", long(n_tokens), long(hc), long(eh_group), long(n_rest));
        }
    } else {
        res_hc = build_lora_mm(layer.nextn.eh_proj, eh_in);
    }
    res_hc = ggml_reshape_3d(ctx0, res_hc, n_embd, hc, n_tokens);
    cb(res_hc, "mtp_eh_proj", il);

    hc_mix attn_mix = build_hc_mix(res_hc, layer.hc_attn_norm, layer.hc_attn_down, layer.hc_attn_up, layer.hc_attn_inject, layer.hc_attn_down_inject, il);
    ggml_tensor * cur    = attn_mix.cur;

    if (store_only) {
        const bool qsa = inp_kpool != nullptr && hparams.dsv4_compress_ratios[il] > 0;
        if (qsa) {
            build_qsa_store(mctx_hyb, inp_kpool, cur, il);
        }

        const int64_t n_embd_head = hparams.n_embd_head_v();
        GGML_ASSERT(n_embd_head == hparams.n_embd_head_k());

        ggml_tensor * Kcur = nullptr;
        ggml_tensor * Vcur = nullptr;
#ifdef GGML_HIP_GFX1103_FAST
        {
            ggml_tensor * const w[]         = { layer.wk,   layer.wv };
            const ggml_tensor * const w_s[] = { layer.wk_s, layer.wv_s };
            ggml_tensor * out[2] = {};
            if (build_q35moe_mvshare(w, w_s, 2, cur, il, out, "qwen4exp", "mtp_kv_shared")) {
                Kcur = out[0];
                Vcur = out[1];
            }
        }
#endif
        if (!Kcur) {
            Kcur = build_lora_mm(layer.wk, cur, layer.wk_s);
            Vcur = build_lora_mm(layer.wv, cur, layer.wv_s);
        }

        prepare_layer_attn_kv(Kcur, Vcur, inp_pos, il);

        ggml_tensor * q_none = nullptr;
        // Match normal path: QSA attention (build_attn_qsa) does not apply FP8 KV scale; dense build_attn does.
        store_attn_kv(inp_hyb->get_attn(), q_none, Kcur, Vcur, /*apply_fp8_scale=*/ !qsa, il);

        // the STORE_ONLY witness: the rows this mirror stores and its attention nodes (none), added per computed graph
        if (inp_kpool != nullptr && cparams.qsa_tok_routes != nullptr) {
            qwen4exp_store_only_witness(inp_kpool, gf, cparams.qsa_tok_routes);
        }
        return;
    }

    cur    = build_layer_attn(inp_hyb->get_attn(), mctx_hyb, inp_kpool, cur, inp_pos, il);
    res_hc = build_hc_combine(res_hc, cur, attn_mix.inject, il);

    hc_mix ffn_mix = build_hc_mix(res_hc, layer.hc_ffn_norm, layer.hc_ffn_down, layer.hc_ffn_up, layer.hc_ffn_inject, layer.hc_ffn_down_inject, il);
    cur    = ffn_mix.cur;
    cur    = build_layer_ffn(cur, il);
    res_hc = build_hc_combine(res_hc, cur, ffn_mix.inject, il);

    // the next draft step reads this residual as its h
    ggml_tensor * flat     = ggml_reshape_2d(ctx0, res_hc, n_embd*hc, n_tokens);
    ggml_tensor * flat_out = inp_out_ids ? ggml_get_rows(ctx0, flat, inp_out_ids) : flat;
    res->t_h_nextn = cparams.embeddings_nextn_masked ? flat_out : flat;
    cb(res->t_h_nextn, "h_nextn", il);
    ggml_build_forward_expand(gf, res->t_h_nextn);

    hc_mix head_mix = build_hc_mix(ggml_reshape_3d(ctx0, flat_out, n_embd, hc, flat_out->ne[1]),
            layer.nextn.hc_head_norm, layer.nextn.hc_head_down, layer.nextn.hc_head_up,
            nullptr, nullptr, il);
    cur = head_mix.cur;
    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    ggml_tensor * head_w = layer.nextn.shared_head_head ? layer.nextn.shared_head_head : model_io.output;
    ggml_tensor * head_s = layer.nextn.shared_head_head ? layer.nextn.shared_head_head_s : model_io.output_s;
    GGML_ASSERT(head_w && "QWEN4EXP MTP: missing LM head");

    const int64_t n_out = cur->ne[1];
    const bool head_plain = head_s == nullptr && loras->empty() && hdmd == nullptr &&
        (prec_policy.prec_acc.count(head_w) == 0 && prec_policy.prec_src1.count(head_w) == 0);
    bool all_sampled = !samplers.empty();
    std::vector<llama_seq_id> seq_out;
    for (uint32_t i = 0; i < ubatch.n_tokens && all_sampled; ++i) {
        all_sampled = !ubatch.output[i] || (ubatch.n_seq_id[i] == 1 && samplers.count(ubatch.seq_id[i][0]) > 0);
        if (all_sampled && ubatch.output[i]) {
            seq_out.push_back(ubatch.seq_id[i][0]);
        }
    }
    const bool seq_ok = logits_rows != nullptr && (int64_t) seq_out.size() == n_out &&
        std::all_of(seq_out.begin(), seq_out.end(), [&](llama_seq_id s) { return s >= 0 && s < logits_rows->ne[1]; });
    const char * rows_off = logits_rows == nullptr || n_out < 1 ? nullptr :
        !loras->empty()                                         ? "a LoRA adapter is in use" :
        !head_plain                                             ? "the output head has a scale, a rotation or a precision policy" :
        ggml_n_dims(head_w) != 2 || !ggml_is_contiguous(head_w) ? "the output head is not a plain matrix" :
        !all_sampled                                            ? "an output has no backend sampler" :
        !seq_ok                                                 ? "an output has no list of its sequence" :
        n_out > (int64_t) LLAMA_QWEN4_SHORTLIST_MAX_OUT          ? "more than 8 outputs" :
        n_out*logits_rows->ne[0] > head_w->ne[1]                ? "outputs x rows is above the vocabulary size" : nullptr;
    if (rows_off != nullptr) {
        qwen4exp_log_rows_off(rows_off, n_out, logits_rows->ne[0]);
    }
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

std::pair<ggml_tensor *, ggml_tensor *> llama_model_qwen4exp::graph::build_qkvz(
                ggml_tensor * input,
                        int   il) {
    const int64_t n_seqs       = ubatch.n_seqs;
    const int64_t n_seq_tokens = ubatch.n_seq_tokens;

    if (model.layers[il].wqkv_z) {
        // qkv and z read the same input: one matmul, then the qkv rows and the z rows
        ggml_tensor * qkvz = build_lora_mm(model.layers[il].wqkv_z, input);
        cb(qkvz, "linear_attn_qkvz", il);

        const int64_t n_z   = hparams.ssm_d_state * hparams.ssm_dt_rank;
        const int64_t n_qkv = qkvz->ne[0] - n_z;

        ggml_tensor * qkv_mixed = ggml_view_3d(ctx0, qkvz, n_qkv, n_seq_tokens, n_seqs, qkvz->nb[1], qkvz->nb[1] * n_seq_tokens, 0);
        cb(qkv_mixed, "linear_attn_qkv_mixed", il);

        ggml_tensor * z = ggml_view_2d(ctx0, qkvz, n_z, n_seq_tokens * n_seqs, qkvz->nb[1], ggml_row_size(qkvz->type, n_qkv));
        cb(z, "z", il);

        return { qkv_mixed, z };
    }

    ggml_tensor * qkv_mixed = build_lora_mm(model.layers[il].wqkv, input, model.layers[il].wqkv_s);
    qkv_mixed = ggml_reshape_3d(ctx0, qkv_mixed, qkv_mixed->ne[0], n_seq_tokens, n_seqs);
    cb(qkv_mixed, "linear_attn_qkv_mixed", il);

    ggml_tensor * z = build_lora_mm(model.layers[il].wqkv_gate, input, model.layers[il].wqkv_gate_s);
    cb(z, "z", il);

    return { qkv_mixed, z };
}

static constexpr bool qwen4exp_gdn_gate_sigmoid = true;

ggml_tensor * llama_model_qwen4exp::graph::build_norm_gated(
        ggml_tensor * input,
        ggml_tensor * weights,
        ggml_tensor * gate,
        int           layer) {
    // the one numerical difference from Qwen3.5's GDN: sigmoid output gate, not silu
    ggml_tensor * normalized = build_norm(input, weights, nullptr, LLM_NORM_RMS, layer);
    ggml_tensor * gated = qwen4exp_gdn_gate_sigmoid ? ggml_sigmoid(ctx0, gate) : ggml_silu(ctx0, gate);

    return ggml_mul(ctx0, normalized, gated);
}

// build_qsa_store re-pools at most this many blocks at a time (above it the gather of one piece is larger than the rest of
// the reserve), see build_inp_kpool
static constexpr uint32_t qwen4exp_kpool_chunk = 16384;

uint32_t llama_model_qwen4exp::graph_nodes_ctx(const llama_cparams & cparams) const {
    // a restore or an edit re-pools every pool of the cells, more when sequences share cells in a unified cache (see
    // kpool_n_pool_cells), in chunks of qwen4exp_kpool_chunk: a chunk adds 2*kpool + 9 nodes to each QSA layer and 3 input views
    const uint64_t n_seq = cparams.kv_unified ? std::max<uint32_t>(1, cparams.n_seq_max) : 1;
    uint64_t res = 0;
    for (uint32_t il = 0; il < hparams.n_layer_all; ++il) {
        const uint32_t r = hparams.dsv4_compress_ratios[il];
        if (r == 0 || hparams.is_recr(il)) {
            continue;
        }
        const uint64_t n_pools  = n_seq*(cparams.n_ctx/r + 1);
        const uint64_t n_chunks = (n_pools + qwen4exp_kpool_chunk - 1)/qwen4exp_kpool_chunk;
        res += n_chunks*(2*r + 24);
    }
    return (uint32_t) std::min<uint64_t>(res, UINT32_MAX/4);
}

// QSA k-pool inputs, shared by the QSA layers: blocks of compress_ratio cells in sequence order, see llama_memory_hybrid_idx
class llama_model_qwen4exp::llm_graph_input_kpool : public llm_graph_input_i {
public:
    llm_graph_input_kpool(
            const llama_memory_hybrid_idx_context * mctx,
            const llama_hparams & hparams,
            uint32_t kpool,
            llama_kpool_mode mode,
            bool track_dense_shallow,
            bool dense_shallow,
            bool pool_range,
            const graph::qsa_tok_route * route)
        : mctx(mctx), hparams(hparams), kpool(kpool), mode(mode),
          track_dense_shallow(track_dense_shallow), dense_shallow(dense_shallow),
          pool_range(pool_range), tok_routed(route != nullptr), tok(route ? *route : graph::qsa_tok_route{}) {}
    virtual ~llm_graph_input_kpool() = default;

    void set_input(const llama_ubatch * ubatch) override {
        mctx->get_idx()->set_input_k_idxs(k_idxs, ubatch);
        mctx->set_input_kpool(mode, pool_cells, pool_idxs_in, pool_mask, tail_idxs, nullptr, new_pool_idxs, new_pool_rep,
                              ubatch, new_pool_pos, pool_slot, k_idxs, n_chunk, kv_c0, kv_window ? n_kv : 0, tok_range);
        if (tok_routed && !tok.draft && !tok.miss && ubatch->n_tokens == 1 && ggml_kperf_trace(GGML_KPERF_QWEN4_QSA_ROWS_ONE)) {
            LLAMA_LOG_INFO("QWEN4_KPOOL_DECODE rows=%d visible=%u budget=%u form=%d\n", (int) tok.rows_only,
                    mctx->get_kpool_nv_max(), (unsigned) (hparams.indexer_top_k / kpool), tok.form);
        }
        // the route counters: each ubatch of a routed graph once, also when the graph is reused - staged here, counted when
        // llama_context settles it after graph_compute (llama_qsa_tok_routes::commit / drop)
        if (tok_routed && routes != nullptr) {
            routes->stage(tok.miss, cfg_u, outputs);
        }
        if (so_routes != nullptr) {
            so_routes->stage_store_only(so_stores, so_attn);
        }
    }

    bool can_reuse(const llm_graph_params & params) override {
        mctx = static_cast<const llama_memory_hybrid_idx_context *>(params.mctx);

        const auto * idx = mctx->get_idx();
        if (idx == nullptr) {
            return false;
        }

        bool res = true;

        if (track_dense_shallow) {
            res &= dense_shallow == qwen4exp_qsa_dense_shallow(params, mctx, hparams);
        }
        // the class of a routed graph and the reasons it counts are part of its key (llama_qsa_tok_reuse_ok: the reasons equal bit for
        // bit, never a graph its probe refused). The probe of a class-F graph and the form of its calls depend on the shapes compared
        // below (T, the window, the pools), on its list mode (compared at the end) and on the configuration
        if (tok_routed) {
            res &= llama_qsa_tok_reuse_ok(tok.miss, qwen4exp_tok_miss_cfg(params, mctx));
        }
        res &= k_idxs->ne[0]     == params.ubatch.n_tokens;
        res &= n_new             == mctx->get_n_kpool_new();
        // both the scatter mask and the pooled-key cache views depend on n_kv, the K/V views also on the window
        {
            uint32_t c0 = 0;
            uint32_t n  = idx->get_n_kv();
            if (kv_window) {
                mctx->get_kv_window(c0, n);
            }
            res &= n_kv  == n;
            res &= kv_c0 == c0;
            if (try_prefix) {
                res &= prefix_first == mctx->kpool_prefix_start(c0, n);
            }
        }
        // the pool lists of SCORED and ROWS_ONLY (own pools 63 -> 64 move the padded pool count at a fixed T and n_kv)
        if (pool_idxs != nullptr) {
            res &= pool_idxs->ne[1]  == mctx->get_n_kpool();
            res &= pool_mask->ne[1]  == params.ubatch.n_tokens;
            res &= tail_idxs->ne[1]  == params.ubatch.n_tokens;
        }
        if (pool_cells != nullptr) {
            res &= pool_cells->ne[0] == mctx->get_n_kpool();
            if (pool_range && params.ubatch.n_tokens >= 8 && !ggml_kperf_on(GGML_KPERF_QWEN4_QSA_INDEXER_WMMA)) {
                res &= params.cparams.fused_top_k_mask && params.cparams.cb_eval == nullptr;
            }
        }
        // the list mode of a class-F graph is part of its key (the k-pool mode rule of the new ubatch, with the mode force)
        if (tok_routed && tok.miss == 0) {
            res &= tok.rows_only == qwen4exp_tok_rows_only(params, mctx, hparams, tok.draft);
        }

        return res;
    }

    ggml_tensor * k_idxs        = nullptr; // I64 [n_tokens]
    ggml_tensor * pool_cells    = nullptr; // I32 [n_pool]         cell caching each block's pooled key
    ggml_tensor * pool_idxs     = nullptr; // I32 [kpool, n_pool]  member cells per block, n_kv sentinel for the padded blocks
    ggml_tensor * pool_idxs_in  = nullptr; // full input, or just the last padding block
    bool          try_prefix    = false;
    uint32_t      prefix_first  = UINT32_MAX;
    ggml_tensor * pool_mask     = nullptr; // F16 [n_pool, n_tokens] or compact I32 [2, n_tokens] ({p0, nv})
    ggml_tensor * tail_idxs     = nullptr; // I32 [kpool - 1, n_tokens]
    ggml_tensor * new_pool_idxs = nullptr; // I32 [kpool, n_new]   members of the blocks to re-pool this ubatch
    ggml_tensor * new_pool_flat = nullptr; // I32 [kpool*n_new]    view of new_pool_idxs, shared by the QSA layers
    ggml_tensor * new_pool_rep  = nullptr; // I64 [n_new]          cell to write each new pooled key into
    ggml_tensor * new_pool_pos  = nullptr; // I32 [4*n_new]        M-RoPE position of each new block's first member, by chunk
    ggml_tensor * pool_slot     = nullptr; // I32 [n_pool]         qwen4.qsa_kcompact code of each block, see llama_kpool_cmp_state
    ggml_tensor * tok_range     = nullptr; // I32 [2, n_tokens]    {p0, nv}: the own pool range of qwen4.qsa_tok (route own_range)

    // above n_chunk new blocks, the re-pool chunks of new_pool_flat, new_pool_rep and new_pool_pos (contiguous views, one set
    // for all QSA layers, see build_qsa_store); empty up to n_chunk, where every layer reads the whole tensors
    std::vector<ggml_tensor *> new_flat_chunks;
    std::vector<ggml_tensor *> new_rep_chunks;
    std::vector<ggml_tensor *> new_pos_chunks;

    const llama_memory_hybrid_idx_context * mctx;
    const llama_hparams & hparams;
    const uint32_t kpool;
    const llama_kpool_mode mode; // the inputs set_input_kpool fills
    const bool track_dense_shallow;
    const bool dense_shallow;
    const bool pool_range;
    const bool tok_routed;              // a target graph that decided its class (llama_qsa_tok_miss)
    const graph::qsa_tok_route tok;     // its class (tok.miss 0: class F) and the calls of qwen4.qsa_tok
    llama_qsa_tok_routes * routes = nullptr; // the route counters of the context (routed graphs only)
    uint32_t cfg_u = UINT32_MAX;             // the configuration reasons of the context, for the MISS ids
    llama_qsa_tok_routes * so_routes = nullptr; // the STORE_ONLY witness of an MTP mirror graph: its stores and attention nodes
    bool outputs = false; // the graph has outputs (n_outputs is part of the reuse key of a graph): an MTP graph without them is no draft
    int64_t so_stores = 0;
    int64_t so_attn   = 0;
    uint32_t n_new = 0; // padded to a stable bound with empty cells, 0 in a full cache with no new block (no list tensors)
    uint32_t n_chunk = 0; // new blocks per re-pool chunk, also the chunk of the new_pool_pos layout (set_input_kpool)
    uint32_t n_sel = 0;
    uint32_t n_kv  = 0; // cells of the attention views (the window of qwen4.qsa_kv_window, else the n_kv of the cache)
    uint32_t kv_c0 = 0; // first cell of the attention views
    bool kv_window = false; // qwen4.qsa_kv_window: n_kv and kv_c0 are the window of the ubatch's sequences
};

static void qwen4exp_store_only_witness(llama_model_qwen4exp::llm_graph_input_kpool * inp, ggml_cgraph * gf, llama_qsa_tok_routes * routes) {
    llama_qsa_store_only_count(gf, inp->so_stores, inp->so_attn);
    inp->so_routes = routes;
}

#ifdef GGML_HIP_GFX1103_FAST
// qwen4.qsa_kcompact inputs of one QSA layer
struct qwen4exp_kcmp_args {
    ggml_tensor * pool_slot;
    ggml_tensor * qs;
    ggml_tensor * d;
};

// Single source of truth shared by build_qsa_sel() and qwen4exp_use_pool_range():
// tries qwen4.qsa_indexer_topk first, then qwen4.qsa_indexer (vec or opt-in wmma), verifying
// ggml_backend_dev_supports_op(dev, cand) against the exact tensor shapes/types/strides.
// With kcmp (T < 8 only), the qwen4.qsa_kcompact op is the only candidate: it writes its tables in place,
// so it must run on the device that holds them.
static bool qwen4exp_try_qsa_custom(
        ggml_context * ctx,
        const llama_cparams & cparams,
        const llama_model & model,
        const llama_adapter_loras * loras,
        const int il,
        ggml_tensor * q,
        ggml_tensor * k_pool,
        ggml_tensor * pool_cells,
        ggml_tensor * weights,
        ggml_tensor * pool_mask,
        const int64_t n_top_pool,
        ggml_tensor ** out_top_k,
        ggml_tensor ** out_score,
        const qwen4exp_kcmp_args * kcmp = nullptr) {
    ggml_backend_dev_t dev = qwen4exp_rocm_dev(cparams, model, loras, il);
    if (!dev) {
        GGML_ASSERT(kcmp == nullptr || out_score == nullptr);
        return false;
    }
    const int64_t n_tokens = q->ne[2];
    const int64_t n_pool   = pool_cells->ne[0];
    if (kcmp != nullptr) {
        GGML_ASSERT(n_tokens < ggml_qwen4_qsa_vec_max_t);
        ggml_tensor * cand = ggml_qwen4_try_qsa_indexer_kcmp(
                ctx, q, k_pool, pool_cells, weights, pool_mask, kcmp->qs, kcmp->d, kcmp->pool_slot);
        const bool ok = cand != nullptr && ggml_backend_dev_supports_op(dev, cand) &&
                ggml_backend_buft_get_device(ggml_backend_buffer_get_type(kcmp->qs->buffer)) == dev &&
                (kcmp->d == nullptr || ggml_backend_buft_get_device(ggml_backend_buffer_get_type(kcmp->d->buffer)) == dev);
        if (out_score) {
            // the graph builds this op only after qwen4exp_use_kcompact passed for the same shapes
            GGML_ASSERT(ok && "qwen4.qsa_kcompact refused after its probe passed");
            *out_score = cand;
        }
        return ok;
    }
    // qwen4.qsa_indexer_topk (certified coarse-to-exact FP16 WMMA + exact F32 boundary-band):
    // requires fused_top_k_mask (TOP_K_MASK / qsa_pfattn consume score == nullptr with -1 invisible picks)
    // and no eval callback. Respects explicit opt-in lossy qwen4.qsa_indexer_wmma when enabled. The rule is llama_qsa_sel_topk (the
    // class-F reserve reads its shape part, llama_qsa_sel_topk_shape: T >= 8, n_pool >= max(2048, 4 n_top); and n_top <= the device's cap).
    if (llama_qsa_sel_topk(n_tokens, n_pool, n_top_pool, cparams.fused_top_k_mask && cparams.cb_eval == nullptr &&
            !ggml_kperf_on(GGML_KPERF_QWEN4_QSA_INDEXER_WMMA) && ggml_qwen4_qsa_indexer_topk_enabled())) {
        ggml_tensor * cand = ggml_qwen4_try_qsa_indexer_topk(
                ctx, q, k_pool, pool_cells, weights, pool_mask, static_cast<int32_t>(n_top_pool));
        if (cand != nullptr && ggml_backend_dev_supports_op(dev, cand)) {
            if (out_top_k) {
                *out_top_k = cand;
            }
            return true;
        }
    }
    // qwen4.qsa_indexer (exact F32 vec, T < 8) / qwen4.qsa_indexer_wmma (opt-in FP16 WMMA, T >= 8).
    if (ggml_qwen4_qsa_indexer_enabled()) {
        ggml_tensor * cand = ggml_qwen4_try_qsa_indexer(ctx, q, k_pool, pool_cells, weights, pool_mask);
        if (cand != nullptr && ggml_backend_dev_supports_op(dev, cand)) {
            if (out_score) {
                *out_score = cand;
            }
            return true;
        }
    }
    return false;
}

static bool qwen4exp_use_pool_range(
        const llama_cparams & cparams,
        const llama_model & model,
        const llama_adapter_loras * loras,
        const llama_memory_hybrid_idx_context * mctx_hyb,
        const llama_hparams & hparams,
        const int64_t n_tokens,
        const int il_begin,
        const int il_end) {
    // the unfused QSA mask reads the visibility of a pick from the dense pool mask
    if (!ggml_kperf_on(GGML_KPERF_QWEN4_QSA_POOL_RANGE) || !cparams.fused_top_k_mask) {
        return false;
    }
    const int64_t idx_dim = hparams.indexer_head_size;
    const int64_t n_idx_h = hparams.indexer_n_head;
    const int64_t kpool   = hparams.indexer_kpool;
    if (idx_dim < 1 || kpool < 1 || n_idx_h < 1 || n_tokens < 1) {
        return false;
    }
    const int64_t n_pool     = mctx_hyb->get_n_kpool();
    const int64_t n_top_pool = std::min<int64_t>(n_pool, hparams.indexer_top_k / kpool);
    if (n_pool < 1 || n_top_pool < 1) {
        return false;
    }

    // Dry-run descriptor probe reusing qwen4exp_try_qsa_custom() + ggml_backend_dev_supports_op()
    // verbatim (zero duplicated predicates; guaranteed in sync with every supported() guard).
    // 32 tensor slots give ample headroom over ~8 probe tensors (kpool access + 5 inputs + <=2 custom candidates).
    std::vector<uint8_t> scratch(ggml_tensor_overhead() * 32);
    bool any_qsa = false;
    for (int il = il_begin; il < il_end; ++il) {
        if (hparams.is_recr(il) || hparams.dsv4_compress_ratios[il] == 0) {
            continue;
        }
        any_qsa = true;
        if (!mctx_hyb->get_idx_k_storage(il)) {
            return false;
        }
        ggml_context * pctx = ggml_init({ scratch.size(), scratch.data(), /*no_alloc=*/ true });
        ggml_tensor * q          = ggml_new_tensor_3d(pctx, GGML_TYPE_F32, idx_dim, n_idx_h, n_tokens);
        ggml_tensor * k_pool     = mctx_hyb->get_kpool_access(pctx, il, idx_dim).get_pooled();
        ggml_tensor * pool_cells = ggml_new_tensor_1d(pctx, GGML_TYPE_I32, n_pool);
        ggml_tensor * weights    = ggml_new_tensor_2d(pctx, GGML_TYPE_F32, n_idx_h, n_tokens);
        ggml_tensor * pool_mask  = ggml_new_tensor_2d(pctx, GGML_TYPE_I32, 2, n_tokens);
        const bool ok = qwen4exp_try_qsa_custom(
                pctx, cparams, model, loras, il, q, k_pool, pool_cells, weights, pool_mask, n_top_pool, nullptr, nullptr);
        ggml_free(pctx);
        if (!ok) {
            return false;
        }
    }
    return any_qsa;
}

// qwen4.qsa_kcompact for a T < 8 graph: every QSA layer of [il_begin, il_end) must have its tables and accept the op
// with the mask type the graph uses. A refusal keeps the plain qwen4.qsa_indexer op, whose checks are a subset.
static bool qwen4exp_use_kcompact(
        const llama_cparams & cparams,
        const llama_model & model,
        const llama_adapter_loras * loras,
        const llama_memory_hybrid_idx_context * mctx_hyb,
        const llama_hparams & hparams,
        const int64_t n_tokens,
        const int il_begin,
        const int il_end,
        const bool range_mask) {
    if (!ggml_qwen4_qsa_kcmp_enabled() || !mctx_hyb->kcmp_on() || n_tokens < 1 || n_tokens >= ggml_qwen4_qsa_vec_max_t) {
        return false;
    }
    const int64_t idx_dim = hparams.indexer_head_size;
    const int64_t n_idx_h = hparams.indexer_n_head;
    const int64_t n_pool  = mctx_hyb->get_n_kpool();
    if (idx_dim < 1 || n_idx_h < 1 || n_pool < 1) {
        return false;
    }

    std::vector<uint8_t> scratch(ggml_tensor_overhead() * 32);
    bool any_qsa = false;
    for (int il = il_begin; il < il_end; ++il) {
        if (hparams.is_recr(il) || hparams.dsv4_compress_ratios[il] == 0) {
            continue;
        }
        any_qsa = true;
        const auto tab = mctx_hyb->get_kcmp(il);
        const auto * storage = mctx_hyb->get_idx_k_storage(il);
        if (!storage || !tab.qs) {
            return false;
        }
        if (storage->type == GGML_TYPE_F16) {
            if (cparams.ctx_type != LLAMA_CONTEXT_TYPE_MTP || (uint32_t) il < hparams.n_layer() ||
                    n_tokens != 1 || n_idx_h != 4 || !range_mask || tab.qs->type != GGML_TYPE_F16 || tab.d != nullptr) {
                return false;
            }
        } else if (!tab.d) {
            return false;
        }
        ggml_context * pctx = ggml_init({ scratch.size(), scratch.data(), /*no_alloc=*/ true });
        ggml_tensor * q          = ggml_new_tensor_3d(pctx, GGML_TYPE_F32, idx_dim, n_idx_h, n_tokens);
        ggml_tensor * k_pool     = mctx_hyb->get_kpool_access(pctx, il, idx_dim).get_pooled();
        ggml_tensor * pool_cells = ggml_new_tensor_1d(pctx, GGML_TYPE_I32, n_pool);
        ggml_tensor * weights    = ggml_new_tensor_2d(pctx, GGML_TYPE_F32, n_idx_h, n_tokens);
        ggml_tensor * pool_mask  = range_mask
            ? ggml_new_tensor_2d(pctx, GGML_TYPE_I32, 2, n_tokens)
            : ggml_new_tensor_2d(pctx, GGML_TYPE_F16, n_pool, n_tokens);
        ggml_tensor * pool_slot  = ggml_new_tensor_1d(pctx, GGML_TYPE_I32, n_pool);
        const qwen4exp_kcmp_args kcmp = { pool_slot, tab.qs, tab.d };
        const bool ok = qwen4exp_try_qsa_custom(
                pctx, cparams, model, loras, il, q, k_pool, pool_cells, weights, pool_mask, 1, nullptr, nullptr, &kcmp);
        ggml_free(pctx);
        if (!ok) {
            return false;
        }
    }
    return any_qsa;
}

// Whether the selector of a SCORED graph on the F16 pool mask is the stock lightning indexer + TOP_K on every QSA layer of
// [il_begin, il_end), as build_qsa_sel builds it: from ggml_qwen4_qsa_vec_max_t tokens on (no qwen4.qsa_kcompact) no custom op of
// qwen4exp_try_qsa_custom takes the F16 mask (the fused top-k indexer below its shape, qwen4.qsa_indexer at T >= 8 without the lossy
// qwen4.qsa_indexer_wmma). Asked by the probe of qwen4.qsa_tok only when the selector takes no I32 pool range (qwen4exp_use_pool_range).
static bool qwen4exp_sel_stock(
        const llama_cparams & cparams,
        const llama_model & model,
        const llama_adapter_loras * loras,
        const llama_memory_hybrid_idx_context * mctx_hyb,
        const llama_hparams & hparams,
        const int64_t n_tokens,
        const int il_begin,
        const int il_end) {
    const int64_t idx_dim = hparams.indexer_head_size;
    const int64_t n_idx_h = hparams.indexer_n_head;
    const int64_t kpool   = hparams.indexer_kpool;
    if (n_tokens < ggml_qwen4_qsa_vec_max_t || idx_dim < 1 || kpool < 1 || n_idx_h < 1) {
        return false;
    }
    const int64_t n_pool     = mctx_hyb->get_n_kpool();
    const int64_t n_top_pool = std::min<int64_t>(n_pool, hparams.indexer_top_k / kpool);
    if (n_pool < 1 || n_top_pool < 1) {
        return false;
    }

    std::vector<uint8_t> scratch(ggml_tensor_overhead() * 32);
    bool any_qsa = false;
    for (int il = il_begin; il < il_end; ++il) {
        if (hparams.is_recr(il) || hparams.dsv4_compress_ratios[il] == 0) {
            continue;
        }
        any_qsa = true;
        if (!mctx_hyb->get_idx_k_storage(il)) {
            return false;
        }
        ggml_context * pctx = ggml_init({ scratch.size(), scratch.data(), /*no_alloc=*/ true });
        ggml_tensor * q          = ggml_new_tensor_3d(pctx, GGML_TYPE_F32, idx_dim, n_idx_h, n_tokens);
        ggml_tensor * k_pool     = mctx_hyb->get_kpool_access(pctx, il, idx_dim).get_pooled();
        ggml_tensor * pool_cells = ggml_new_tensor_1d(pctx, GGML_TYPE_I32, n_pool);
        ggml_tensor * weights    = ggml_new_tensor_2d(pctx, GGML_TYPE_F32, n_idx_h, n_tokens);
        ggml_tensor * pool_mask  = ggml_new_tensor_2d(pctx, GGML_TYPE_F16, n_pool, n_tokens);
        const bool custom = qwen4exp_try_qsa_custom(
                pctx, cparams, model, loras, il, q, k_pool, pool_cells, weights, pool_mask, n_top_pool, nullptr, nullptr);
        ggml_free(pctx);
        if (custom) {
            return false;
        }
    }
    return any_qsa;
}

// qwen4.qsa_tok of a class-F target ubatch: the form, the builder and the list stride of its calls (ggml_qwen4_qsa_tok_choose), where
// its builder reads the I32 pool range (llama_qsa_tok_range_of: the pool-mask input, or with the stock selector an own input), and the
// op of the descriptors the graph builds (build_attn_qsa_tok) on the device of every QSA layer of [il_begin, il_end): q as the layer
// makes it (the roped Q, F32 [d, n_head, T] contiguous), the real K / V views of the attention cache over the window (their types and
// strides) and the model's scale. A refusal sends the whole ubatch to class U: no graph mixes the two classes.
static bool qwen4exp_tok_probe(
        const llama_cparams & cparams,
        const llama_model & model,
        const llama_adapter_loras * loras,
        const llama_memory_hybrid_idx_context * mctx_hyb,
        const llama_hparams & hparams,
        const int64_t n_tokens,
        const int il_begin,
        const int il_end,
        llama_model_qwen4exp::graph::qsa_tok_route & r) {
    const auto * mctx_idx = mctx_hyb->get_idx();
    const auto * attn     = mctx_hyb->get_attn();
    const int64_t kpool   = hparams.indexer_kpool;
    const int64_t n_pool  = mctx_hyb->get_n_kpool();
    if (kpool < 1 || n_pool < 1 || hparams.indexer_top_k < kpool || attn->type_k() != attn->type_v()) {
        return false;
    }
    const int64_t n_top  = std::min<int64_t>(n_pool, hparams.indexer_top_k / kpool);
    const int64_t n_tail = kpool - 1;
    // the attention views of build_inp_kpool: with qwen4.qsa_kv_window the window of the ubatch's sequences
    uint32_t c0   = 0;
    uint32_t n_kv = mctx_idx->get_n_kv();
    if (ggml_kperf_on(GGML_KPERF_QWEN4_QSA_KV_WINDOW)) {
        mctx_hyb->get_kv_window(c0, n_kv);
    }
    const int32_t mode = r.rows_only ? GGML_QWEN4_QSA_TOK_ROWS_ONLY : GGML_QWEN4_QSA_TOK_SCORED;
    if (!ggml_qwen4_qsa_tok_choose(n_tokens, n_kv, n_pool, kpool, n_tail, n_top, attn->type_k() == GGML_TYPE_Q8_0, mode, &r.form, &r.builder,
            &r.n_pack)) {
        return false;
    }
    r.n_top = (int32_t) n_top;
    // the builder reads the I32 pool range: ROWS_ONLY fills it always (set_input_kpool), a SCORED selector that takes it shares it; with
    // the stock lightning + TOP_K on the F16 mask the op gets its own range input (build_inp_kpool); no class F with any other selector
    const bool sel_range = !r.rows_only && qwen4exp_use_pool_range(cparams, model, loras, mctx_hyb, hparams, n_tokens, il_begin, il_end);
    const bool sel_stock = !r.rows_only && !sel_range &&
            qwen4exp_sel_stock(cparams, model, loras, mctx_hyb, hparams, n_tokens, il_begin, il_end);
    const llama_qsa_tok_range range = llama_qsa_tok_range_of(r.rows_only, sel_range, sel_stock);
    if (range == LLAMA_QSA_TOK_RANGE_NONE) {
        return false;
    }
    r.own_range = range == LLAMA_QSA_TOK_RANGE_OWN;
    std::vector<uint8_t> scratch(ggml_tensor_overhead() * 32);
    bool any_qsa = false;
    for (int il = il_begin; il < il_end; ++il) {
        if (hparams.is_recr(il) || hparams.dsv4_compress_ratios[il] == 0) {
            continue;
        }
        any_qsa = true;
        ggml_backend_dev_t dev = qwen4exp_rocm_dev(cparams, model, loras, il);
        if (!dev) {
            return false;
        }
        const int64_t d = hparams.n_embd_head_k(il);
        const float kq_scale = hparams.f_attention_scale == 0.0f ? 1.0f / sqrtf(float(d)) : hparams.f_attention_scale;
        ggml_context * pctx = ggml_init({ scratch.size(), scratch.data(), /*no_alloc=*/ true });
        ggml_tensor * q          = ggml_new_tensor_3d(pctx, GGML_TYPE_F32, d, hparams.n_head(il), n_tokens);
        ggml_tensor * k          = attn->get_k_window(pctx, il, n_kv, c0);
        ggml_tensor * v          = attn->get_v_window(pctx, il, n_kv, c0);
        ggml_tensor * pool_range = ggml_new_tensor_2d(pctx, GGML_TYPE_I32, 2, n_tokens);
        ggml_tensor * pool_idxs  = ggml_new_tensor_2d(pctx, GGML_TYPE_I32, kpool, n_pool);
        ggml_tensor * tail_idxs  = ggml_new_tensor_2d(pctx, GGML_TYPE_I32, n_tail, n_tokens);
        ggml_tensor * top_k      = r.rows_only ? nullptr : ggml_new_tensor_2d(pctx, GGML_TYPE_I32, n_top, n_tokens);
        ggml_tensor * op = ggml_qwen4_try_qsa_tok(pctx, q, k, v, pool_range, pool_idxs, tail_idxs, top_k, mode, r.form, r.builder, r.n_top,
                r.n_pack, kq_scale);
        const bool ok = op != nullptr && ggml_backend_dev_supports_op(dev, op);
        ggml_free(pctx);
        if (!ok) {
            return false;
        }
    }
    return any_qsa;
}
#endif

// a reserve state of a class-F topology (llama_qsa_tok_reserve_list): one line per reserved graph with the class it got, which T-RS1
// reads (a topology the device refuses is reserved as class U and says so)
static void qwen4exp_tok_reserve_log(const llm_graph_params & params, const llama_memory_hybrid_idx_context * mctx_hyb,
        const llama_model_qwen4exp::graph::qsa_tok_route & r) {
    const llama_qsa_tok_pin pin = mctx_hyb->kpool_reserve_pin();
    if (pin == LLAMA_QSA_TOK_PIN_NONE) {
        return;
    }
    LLAMA_LOG_INFO("%s\n", llama_qsa_tok_reserve_line(r.draft, params.ubatch.n_tokens, mctx_hyb->get_idx()->get_n_kv(),
            mctx_hyb->get_n_kpool(), pin, r.miss, r.rows_only, r.form, r.builder, r.n_pack).c_str());
}

static llama_model_qwen4exp::graph::qsa_tok_route qwen4exp_tok_route(const llm_graph_params & params, const llama_model & model,
        const llama_memory_hybrid_idx_context * mctx_hyb, const llama_hparams & hparams, int il_begin, int il_end, bool draft) {
    llama_model_qwen4exp::graph::qsa_tok_route r;
    r.draft = draft;
    r.miss  = qwen4exp_tok_miss_cfg(params, mctx_hyb);
    if (r.miss != 0) {
        qwen4exp_tok_reserve_log(params, mctx_hyb, r);
        return r;
    }
    r.rows_only = qwen4exp_tok_rows_only(params, mctx_hyb, hparams, draft);
    bool shape_ok = false;
#ifdef GGML_HIP_GFX1103_FAST
    shape_ok = qwen4exp_tok_probe(params.cparams, model, params.loras, mctx_hyb, hparams, params.ubatch.n_tokens, il_begin, il_end, r);
#else
    GGML_UNUSED(model);
    GGML_UNUSED(hparams);
    GGML_UNUSED(il_begin);
    GGML_UNUSED(il_end);
#endif
    if (!shape_ok) {
        r = llama_model_qwen4exp::graph::qsa_tok_route{};
        r.draft = draft;
        r.miss  = LLAMA_QSA_TOK_MISS_SHAPE;
    }
    qwen4exp_tok_reserve_log(params, mctx_hyb, r);
    return r;
}

llama_model_qwen4exp::llm_graph_input_kpool * llama_model_qwen4exp::graph::build_inp_kpool(
        const llama_memory_hybrid_idx_context * mctx_hyb, llama_kpool_mode mode, bool track_dense_shallow,
        int il_begin, int il_end, const qsa_tok_route * route) {
    const auto * mctx_idx = mctx_hyb->get_idx();
    GGML_ASSERT(mctx_idx != nullptr);
    // the lists of ROWS_ONLY are read only by the per-token attention: a class-F route of that mode only
    const bool store_only = mode == LLAMA_KPOOL_STORE_ONLY;
    const bool rows_only  = mode == LLAMA_KPOOL_ROWS_ONLY;
    GGML_ASSERT(store_only || mode == LLAMA_KPOOL_SCORED || (rows_only && route != nullptr && route->miss == 0 && route->rows_only));

    const uint32_t kpool  = hparams.indexer_kpool;
    const uint32_t n_pool = mctx_hyb->get_n_kpool();
    if (il_end < 0) {
        il_end = n_layer;
    }

    // ROWS_ONLY: the I32 pool range {p0, nv} of each token, no score
    bool use_pool_range = rows_only;
#ifdef GGML_HIP_GFX1103_FAST
    if (mode == LLAMA_KPOOL_SCORED) {
        use_pool_range = qwen4exp_use_pool_range(cparams, model, loras, mctx_hyb, hparams, n_tokens, il_begin, il_end);
        if (use_pool_range && ggml_kperf_trace(GGML_KPERF_QWEN4_QSA_POOL_RANGE)) {
            LLAMA_LOG_INFO("QWEN4_QSA_POOL_RANGE_HIT T=%ld pool=%u bytes=%zu (vs %zu)\n",
                long(n_tokens), n_pool, size_t(2) * n_tokens * sizeof(int32_t), size_t(n_pool) * n_tokens * sizeof(ggml_fp16_t));
        }
    }
#else
    GGML_UNUSED(il_begin);
    GGML_UNUSED(il_end);
#endif

    bool use_kcmp = false;
#ifdef GGML_HIP_GFX1103_FAST
    if (mode == LLAMA_KPOOL_SCORED && n_tokens < ggml_qwen4_qsa_vec_max_t && mctx_hyb->kcmp_on()) {
        use_kcmp = qwen4exp_use_kcompact(cparams, model, loras, mctx_hyb, hparams, n_tokens, il_begin, il_end, use_pool_range);
        if (ggml_kperf_trace(GGML_KPERF_QWEN4_QSA_KCOMPACT)) {
            LLAMA_LOG_INFO("QWEN4_QSA_KCMP_GRAPH T=%ld pool=%u use=%d\n", long(n_tokens), n_pool, int(use_kcmp));
        }
    }
#endif

    // class F: the builder of qwen4.qsa_tok reads the I32 pool range that its probe asked for (llama_qsa_tok_range_of): the pool-mask
    // input (ROWS_ONLY always, SCORED when the selector takes it), else (SCORED, the stock selector on the F16 mask) its own input
    const bool own_range = route != nullptr && route->miss == 0 && route->own_range;
    GGML_ASSERT((route == nullptr || route->miss != 0 ||
            (rows_only ? use_pool_range && !own_range : mode == LLAMA_KPOOL_SCORED && use_pool_range != own_range)) &&
            "qwen4.qsa_tok without the pool range of its probe");
    auto inp = std::make_unique<llm_graph_input_kpool>(
            mctx_hyb, hparams, kpool, mode, track_dense_shallow, track_dense_shallow && store_only, use_pool_range, route);
    if (route != nullptr) {
        inp->routes  = cparams.qsa_tok_routes;
        inp->cfg_u   = cparams.qwen4_cfg_u;
        inp->outputs = n_outputs > 0;
    }

    // qwen4.qsa_kv_window: the sparse attention attends over the window of the cells of the ubatch's sequences, so its kernels
    // and their launch read the width of these sequences, not that of the whole unified cache (the same cells are selected)
    inp->n_kv  = mctx_idx->get_n_kv();
    inp->kv_c0 = 0;
    inp->kv_window = !store_only && ggml_kperf_on(GGML_KPERF_QWEN4_QSA_KV_WINDOW);
    if (inp->kv_window) {
        mctx_hyb->get_kv_window(inp->kv_c0, inp->n_kv);
        if (inp->n_kv < mctx_idx->get_n_kv() && ggml_kperf_trace(GGML_KPERF_QWEN4_QSA_KV_WINDOW)) {
            LLAMA_LOG_INFO("QWEN4_QSA_KV_WINDOW_HIT T=%ld c0=%u kv=%u of %u\n", long(n_tokens), inp->kv_c0, inp->n_kv, mctx_idx->get_n_kv());
        }
    }
    inp->try_prefix = use_kcmp && n_tokens <= 4 && ggml_kperf_on(GGML_KPERF_QWEN4_QSA_KCOMPACT_PAGES);
    if (inp->try_prefix) {
        inp->prefix_first = mctx_hyb->kpool_prefix_start(inp->kv_c0, inp->n_kv);
    }

    inp->k_idxs = mctx_idx->build_input_k_idxs(ctx0, ubatch);
    if (!store_only) {
        // ROWS_ONLY: no pooled-key cell (no score, no qwen4.qsa_kcompact plan), see set_input_kpool
        inp->pool_cells = rows_only ? nullptr : ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_pool);
        inp->pool_idxs_in = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, kpool, inp->prefix_first == UINT32_MAX ? n_pool : llama_kpool_pad(0));
        inp->pool_idxs = inp->prefix_first == UINT32_MAX ? inp->pool_idxs_in :
                mctx_hyb->kpool_prefix_idxs(ctx0, inp->prefix_first, inp->pool_idxs_in);
        inp->pool_mask  = use_pool_range
            ? ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, 2, n_tokens)
            : ggml_new_tensor_2d(ctx0, GGML_TYPE_F16, n_pool, n_tokens);
        inp->tail_idxs  = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, kpool - 1, n_tokens);
        if (inp->pool_cells) {
            ggml_set_input(inp->pool_cells);
        }
        ggml_set_input(inp->pool_idxs_in);
        ggml_set_input(inp->pool_mask);
        ggml_set_input(inp->tail_idxs);

        // set_input fills them all, so keep them allocated even when no op reads them
        if (inp->pool_cells) {
            ggml_build_forward_expand(gf, inp->pool_cells);
        }
        // Keep only the host suffix here. Expand its ramp at first attention use, not beside the draft CPU embedding.
        ggml_build_forward_expand(gf, inp->pool_idxs_in);
        ggml_build_forward_expand(gf, inp->pool_mask);
        ggml_build_forward_expand(gf, inp->tail_idxs);
    }
    // the own I32 pool range of qwen4.qsa_tok next to the F16 pool mask of the stock selector: set_input_kpool fills it as the ROWS_ONLY
    // range, and the builder drops every pick outside it (the masked pools TOP_K returns when a token sees fewer than n_top pools)
    if (own_range) {
        inp->tok_range = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, 2, n_tokens);
        ggml_set_input(inp->tok_range);
        ggml_build_forward_expand(gf, inp->tok_range);
    }
    if (use_kcmp) {
        inp->pool_slot = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_pool);
        ggml_set_input(inp->pool_slot);
        ggml_build_forward_expand(gf, inp->pool_slot);
    }

    inp->n_new = mctx_hyb->get_n_kpool_new();
    // the top blocks plus the tail
    inp->n_sel = kpool*std::min<uint32_t>(n_pool, hparams.indexer_top_k / kpool) + kpool - 1;

    // no block to re-pool (a full cache, see kpool_build_state): no list, build_qsa_store writes only the keys of the tokens
    if (inp->n_new == 0) {
        return (llm_graph_input_kpool *) res->add_input(std::move(inp));
    }

    inp->new_pool_idxs = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, kpool, inp->n_new);
    ggml_set_input(inp->new_pool_idxs);
    // one view for all layers: each view of a host input is a separate upload
    inp->new_pool_flat = ggml_reshape_1d(ctx0, inp->new_pool_idxs, kpool*inp->n_new);
    // one scatter row per new pool, each a distinct rep row (see kpool_build_state)
    inp->new_pool_rep = ggml_new_tensor_1d(ctx0, GGML_TYPE_I64, inp->n_new);
    ggml_set_input(inp->new_pool_rep);
    inp->new_pool_pos = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, 4*inp->n_new);
    ggml_set_input(inp->new_pool_pos);

    // build_qsa_store re-pools at most n_chunk blocks at a time. A view of a host input that a GPU op reads is a split
    // input of its own (an upload and a buffer that stays allocated from the start of its split to its last reader), so the
    // chunk views are made here once for all QSA layers, and all of them are contiguous: set_input_kpool lays out the 4
    // M-RoPE sections of new_pool_pos chunk by chunk, a strided view would upload (3*n_new + nc) positions per chunk.
    inp->n_chunk = qwen4exp_kpool_chunk;
    if (inp->n_new > inp->n_chunk) {
        const size_t es_flat = ggml_element_size(inp->new_pool_flat);
        const size_t es_rep  = ggml_element_size(inp->new_pool_rep);
        const size_t es_pos  = ggml_element_size(inp->new_pool_pos);
        for (int64_t i0 = 0; i0 < (int64_t) inp->n_new; i0 += inp->n_chunk) {
            const int64_t nc = std::min<int64_t>(inp->n_chunk, inp->n_new - i0);
            inp->new_flat_chunks.push_back(ggml_view_1d(ctx0, inp->new_pool_flat, kpool*nc, i0*kpool*es_flat));
            inp->new_rep_chunks .push_back(ggml_view_1d(ctx0, inp->new_pool_rep,        nc, i0*es_rep));
            inp->new_pos_chunks .push_back(ggml_view_1d(ctx0, inp->new_pool_pos,      4*nc, 4*i0*es_pos));
        }
    }

    return (llm_graph_input_kpool *) res->add_input(std::move(inp));
}

ggml_tensor * llama_model_qwen4exp::graph::build_qsa_store(
        const llama_memory_hybrid_idx_context * mctx_hyb,
        llm_graph_input_kpool *                 inp_kpool,
        ggml_tensor *                           cur,
        int                                     il) {
    const llama_kv_cache_context * mctx_idx = mctx_hyb->get_idx();

    const int64_t idx_dim = hparams.indexer_head_size;
    const int64_t kpool   = inp_kpool->kpool;
    const int64_t n_new   = inp_kpool->n_new;

    GGML_ASSERT(hparams.dsv4_compress_ratios[il] == kpool);

    // cache rows store raw key | pooled key: pooling precedes norm and rotation, so the raw key gets neither
    ggml_tensor * k_raw = build_lora_mm(model.layers[il].index_k_proj, cur);
    cb(k_raw, "indexer_k_raw", il);

    ggml_tensor * pzero  = build_fill(k_raw, GGML_TYPE_F32, idx_dim, n_tokens, 0.0f);
    ggml_tensor * packed = ggml_reshape_3d(ctx0, ggml_concat(ctx0, k_raw, pzero, 0), 2*idx_dim, 1, n_tokens);
    ggml_build_forward_expand(gf, mctx_idx->cpy_k(ctx0, packed, inp_kpool->k_idxs, il));

    // the raw keys and the persistent pooled slots, see llama_memory_hybrid_idx::mem_idx_stale
    auto kpool_cache = mctx_hyb->get_kpool_access(ctx0, il, idx_dim);

    // nothing to re-pool: the readers get the pooled slots as they are
    if (n_new == 0) {
        return kpool_cache.get_pooled();
    }

    // pool only the blocks this ubatch completes or regroups, at most n_chunk of them at a time: a restore or an edit
    // re-pools every pool of a sequence (the graph reserve sizes for all pools of the cells), and in one piece the F32
    // gather [idx_dim, kpool, n_new] alone is 256 MiB at 131072 pools. Each chunk is scattered and expanded before the
    // next one is built, so the graph runs the chunks one after the other and a chunk's buffers are free for the next.
    // Every op is per pool (row), so a pool gets the same bytes in a chunk as in one piece; up to n_chunk new pools
    // (every prefill and decode ubatch) the graph is the one piece as before. The chunk inputs are views shared by the
    // QSA layers, see build_inp_kpool.
    const size_t n_chunks = inp_kpool->new_rep_chunks.size();
    GGML_ASSERT(n_chunks == 0 || n_new > (int64_t) inp_kpool->n_chunk);
    ggml_tensor * pooled_after = nullptr;
    for (size_t ic = 0; ic < std::max<size_t>(n_chunks, 1); ++ic) {
        ggml_tensor * idxs = n_chunks ? inp_kpool->new_flat_chunks[ic] : inp_kpool->new_pool_flat;
        ggml_tensor * rep  = n_chunks ? inp_kpool->new_rep_chunks[ic]  : inp_kpool->new_pool_rep;
        // the 4 M-RoPE position sections of the chunk, see set_input_kpool
        ggml_tensor * pos  = n_chunks ? inp_kpool->new_pos_chunks[ic]  : inp_kpool->new_pool_pos;
        const int64_t nc   = rep->ne[0];

        ggml_tensor * rows = kpool_cache.gather_key_gate(idxs);
        rows = ggml_reshape_3d(ctx0, rows, idx_dim, kpool, nc);

        // mean over the members; kpool is small, so summing slices beats a transpose plus sum_rows
        ggml_tensor * pooled_new = nullptr;
        for (int64_t i = 0; i < kpool; ++i) {
            ggml_tensor * slice = ggml_view_2d(ctx0, rows, idx_dim, nc, rows->nb[2], i*rows->nb[1]);
            pooled_new = pooled_new ? ggml_add(ctx0, pooled_new, slice) : ggml_cont(ctx0, slice);
#ifdef GGML_HIP_GFX1103_FAST
            if (i == 0 && n_tokens == 4 && kpool == 4 && idx_dim == 128 && nc >= 1 && nc <= 2 &&
                    ggml_kperf_on(GGML_KPERF_QWEN4_KPOOL_MEAN4) && qwen4exp_rocm_dev(cparams, model, loras, il) != nullptr) {
                ggml_q35moe_fuse_mark_entry(pooled_new, GGML_KPERF_QWEN4_KPOOL_MEAN4);
            }
#endif
        }
        pooled_new = ggml_scale(ctx0, pooled_new, 1.0f/(float) kpool);
        pooled_new = build_norm(pooled_new, model.layers[il].index_k_norm, nullptr, LLM_NORM_RMS, il);

        pooled_new = ggml_reshape_3d(ctx0, pooled_new, idx_dim, 1, nc);
        pooled_new = build_rope(pooled_new, pos, il);
        pooled_new = ggml_reshape_2d(ctx0, pooled_new, idx_dim, nc);
        cb(pooled_new, "indexer_pool_k_new", il);

        // scatter the fresh pooled keys into their rep rows; return the set_rows view so downstream readers hold a DAG edge
        // (a chunk scatters into the view of the chunk before it, so the last view depends on every chunk)
        // cpy_k and this scatter are the only graph writers of the idx cache: qwen4.qsa_kcompact stamps their rows (k_idxs,
        // new_pool_rep) in set_input_kpool, a new writer must be stamped there too
        pooled_after = pooled_after == nullptr ? kpool_cache.scatter_pooled(pooled_new, rep) : ggml_set_rows(ctx0, pooled_after, pooled_new, rep);
        ggml_build_forward_expand(gf, pooled_after);
    }
    return pooled_after;
}

#ifdef GGML_HIP_GFX1103_FAST
static ggml_backend_dev_t qwen4exp_rocm_dev(
        const llama_cparams & cparams, const llama_model & model, const llama_adapter_loras * loras,
        const int il, const bool rs, const char ** why) {
    return llm_build_delta_net_base::q35moe_rocm_dev_check(cparams, model, loras, il, rs, why);
}

static void qwen4exp_log_off(const char * switches, const char * why) {
    llm_build_delta_net_base::q35moe_log_off_once("qwen4exp", switches, why);
}

static bool qwen4exp_gdnpf(const llama_cparams & cparams, const llama_model & model, const llama_adapter_loras * loras,
        const int il, const int64_t n_seq_tokens) {
    if (cparams.rs_replay || !ggml_q35moe_gdnpf_enabled() || n_seq_tokens <= (int64_t) cparams.n_rs_seq + 1) {
        return false;
    }
    const char * why = nullptr;
    if (!qwen4exp_rocm_dev(cparams, model, loras, il, false, &why)) {
        qwen4exp_log_off("qwen35moe.gdnpf", why);
        return false;
    }
    static std::atomic<bool> logged[2];
    const bool rs = cparams.n_rs_seq > 0;
    if (!logged[rs].exchange(true)) {
        LLAMA_LOG_INFO("qwen4exp: qwen35moe.gdnpf: delta net prompt kernel for ubatches of more than %u tokens per sequence%s\n",
            cparams.n_rs_seq + 1, rs ? ", they write rollback slot 0 only" : "");
    }
    return true;
}

static bool qwen4exp_prompt_order(const ggml_kperf entry, const char * name, const llama_cparams & cparams, const llama_model & model,
        const llama_adapter_loras * loras, const int il, const int64_t n_tokens) {
    if (!ggml_kperf_on(entry) || n_tokens < 64) {
        return false;
    }
    const char * why = nullptr;
    if (!qwen4exp_rocm_dev(cparams, model, loras, il, false, &why)) {
        qwen4exp_log_off(name, why);
        return false;
    }
    return true;
}

static void qwen4exp_gluq8_mark(ggml_cgraph * gf, const int n_before, const ggml_tensor * down_exps, const llama_cparams & cparams,
        const llama_model & model, const llama_adapter_loras * loras, const int il) {
    if (!ggml_kperf_on(GGML_KPERF_QWEN35MOE_GLUQ8)) {
        return;
    }
    const char * why = nullptr;
    if (!qwen4exp_rocm_dev(cparams, model, loras, il, false, &why)) {
        qwen4exp_log_off("qwen35moe.gluq8", why);
        return;
    }
    for (int k = n_before; k < ggml_graph_n_nodes(gf); ++k) {
        ggml_tensor * node = ggml_graph_node(gf, k);
        if (node->op == GGML_OP_MUL_MAT_ID && node->src[0] == down_exps && node->src[1]->op == GGML_OP_GLU) {
            if (cparams.ctx_type != LLAMA_CONTEXT_TYPE_MTP && ggml_qwen4_down_q6_shape(node) &&
                    ggml_kperf_on(GGML_KPERF_QWEN4_DOWN_Q6) && !node->src[1]->op_params[ggml_q35moe_fuse_entry_slot]) {
                ggml_q35moe_fuse_mark_entry(node->src[1], GGML_KPERF_QWEN4_DOWN_Q6);
            } else {
                ggml_q35moe_fuse_mark(node->src[1]);
            }
        }
    }
}

static void qwen4exp_shgluq8_mark(ggml_tensor * down, const ggml_tensor * w_down, const llama_cparams & cparams, const llama_model & model,
        const llama_adapter_loras * loras, const int il, const int64_t n_tokens) {
    if (down->op == GGML_OP_MUL_MAT && down->src[0] == w_down && down->src[1]->op == GGML_OP_GLU &&
            qwen4exp_prompt_order(GGML_KPERF_QWEN35MOE_SHGLUQ8, "qwen35moe.shgluq8", cparams, model, loras, il, n_tokens)) {
        ggml_q35moe_fuse_mark(down->src[1]);
    }
}

static void qwen4exp_attnpre_mark(ggml_tensor * normed, const llama_cparams & cparams, const llama_model & model, const llama_adapter_loras * loras,
        const int il, const int64_t n_tokens) {
    if (normed->op == GGML_OP_MUL && normed->src[0]->op == GGML_OP_RMS_NORM &&
            qwen4exp_prompt_order(GGML_KPERF_QWEN35MOE_ATTNPRE, "qwen35moe.attnpre", cparams, model, loras, il, n_tokens)) {
        ggml_q35moe_fuse_mark_entry(normed->src[0], GGML_KPERF_QWEN35MOE_ATTNPRE);
    }
}

static void qwen4exp_lf_mark(ggml_tensor * node, const ggml_op op, const ggml_kperf entry, const char * name, const llama_cparams & cparams,
        const llama_model & model, const llama_adapter_loras * loras, const int il, const int64_t n_tokens, const ggml_kperf entry2 = GGML_KPERF_COUNT) {
    const bool on = ggml_kperf_on(entry) || (entry2 != GGML_KPERF_COUNT && ggml_kperf_on(entry2));
    if (!on || n_tokens < 1 || n_tokens > 8 || node == nullptr || node->op != op) {
        return;
    }
    const char * why = nullptr;
    if (!qwen4exp_rocm_dev(cparams, model, loras, il, false, &why)) {
        qwen4exp_log_off(name, why);
        return;
    }
    ggml_q35moe_fuse_mark(node);
}
#endif

// QSA attends to the top blocks of compress_ratio cells plus the incomplete tail, like the glm5-next k-pool indexer
// a block is scored by one pooled key: the mean of its raw indexer keys, normed and rotated to its first member
llama_model_qwen4exp::graph::qsa_sel llama_model_qwen4exp::graph::build_qsa_sel(
        const llama_memory_hybrid_idx_context * mctx_hyb,
        llm_graph_input_kpool *                 inp_kpool,
        ggml_tensor *                           cur,
        ggml_tensor *                           inp_pos,
        int                                     il) {
    const int64_t idx_dim = hparams.indexer_head_size;
    const int64_t n_idx_h = hparams.indexer_n_head;
    const int64_t kpool   = inp_kpool->kpool;
    const int64_t n_pool  = inp_kpool->pool_cells->ne[0];

    ggml_tensor * pooled_after = build_qsa_store(mctx_hyb, inp_kpool, cur, il);

    // the raw keys and persistent pooled slots
    auto kpool_cache = mctx_hyb->get_kpool_access(ctx0, il, idx_dim);

    ggml_tensor * q = build_lora_mm(model.layers[il].index_q_proj, cur);
#ifdef GGML_HIP_GFX1103_FAST
    // A change in a query can flip the last selected pool. Keep the original product before norm and RoPE.
    const int64_t piece = cparams.sched_piece;
    if (qwen4exp_paired_prompt(piece, n_tokens, n_outputs) &&
            (!qwen4exp_rocm_dev(cparams, model, loras, il) || q->ne[0] != idx_dim*n_idx_h ||
             !ggml_qwen4_mark_query(q, model.layers[il].index_q_proj, cur, piece))) {
        throw std::runtime_error("cannot preserve the indexer query order of a paired prompt");
    }
#endif
    q = ggml_reshape_3d(ctx0, q, idx_dim, n_idx_h, n_tokens);
    q = build_norm(q, model.layers[il].index_q_norm, nullptr, LLM_NORM_RMS, il);
    q = build_rope(q, inp_pos, il);
    cb(q, "indexer_q", il);

    // the reference sums the rectified head scores unweighted, scaled by 1/sqrt(head_dim),
    // which is the lightning indexer with every head weight set to that scale
    ggml_tensor * weights = build_fill(q, GGML_TYPE_F32, n_idx_h, n_tokens, 1.0f/sqrtf((float) idx_dim));

    const int64_t n_top_pool = std::min<int64_t>(n_pool, hparams.indexer_top_k / kpool);
    ggml_tensor * top_k = nullptr;
    ggml_tensor * score = nullptr;
#ifdef GGML_HIP_GFX1103_FAST
    qwen4exp_kcmp_args kcmp_args = {};
    if (inp_kpool->pool_slot != nullptr) {
        const auto tab = mctx_hyb->get_kcmp(il);
        kcmp_args = { inp_kpool->pool_slot, tab.qs, tab.d };
    }
    qwen4exp_try_qsa_custom(
            ctx0, cparams, model, loras, il, q, pooled_after, inp_kpool->pool_cells, weights, inp_kpool->pool_mask,
            n_top_pool, &top_k, &score, inp_kpool->pool_slot != nullptr ? &kcmp_args : nullptr);
#else
    GGML_UNUSED(pooled_after);
#endif
    if (top_k == nullptr) {
        if (score == nullptr) {
            GGML_ASSERT(inp_kpool->pool_mask->type != GGML_TYPE_I32 &&
                "qwen4.qsa_pool_range requires qwen4.qsa_indexer or qwen4.qsa_indexer_topk");
            // gather all n_pool pooled keys by cell: the older pools come from the rows earlier ubatches wrote
            ggml_tensor * pooled = kpool_cache.gather_pooled(inp_kpool->pool_cells);
            pooled = ggml_reshape_3d(ctx0, pooled, idx_dim, 1, n_pool);
            cb(pooled, "indexer_k", il);
            score = ggml_lightning_indexer(ctx0, q, pooled, weights, inp_kpool->pool_mask); // [n_pool, n_tokens]
        }
        cb(score, "indexer_score", il);
        top_k = ggml_top_k(ctx0, score, n_top_pool); // [n_top_pool, n_tokens], unordered
    }
    cb(top_k, "indexer_top_k", il);

    return { top_k, score };
}

// qwen4.fill_noleaf: a new tensor as the source of a fill is a leaf that ggml-alloc places in the compute buffer, and the scheduler
// does not take host.replan_async with such a leaf on a device. FILL reads only the shape of its source, so ref gives it.
static bool qwen4exp_fill_noleaf(const llama_model & model) {
    return ggml_kperf_on(GGML_KPERF_QWEN4_FILL_NOLEAF) && model.split_mode() != LLAMA_SPLIT_MODE_TENSOR;
}

ggml_tensor * llama_model_qwen4exp::graph::build_fill(ggml_tensor * ref, ggml_type type, int64_t ne0, int64_t ne1, float c) {
    // the cast gives the same bits as a fill of the type only for a value that both types hold
    const bool same_value = type == GGML_TYPE_F32 || (type == GGML_TYPE_F16 && ggml_fp16_to_fp32(ggml_fp32_to_fp16(c)) == c);
    if (!qwen4exp_fill_noleaf(model) || ref == nullptr || (ref->type != GGML_TYPE_F32 && ref->type != GGML_TYPE_F16) ||
            (ref->type != type && !same_value)) {
        return ggml_fill(ctx0, ggml_new_tensor_2d(ctx0, type, ne0, ne1), c);
    }
    // a view of ref, else one element of ref filled, cast and repeated
    if (ref->type == type && ggml_is_contiguous(ref) && ggml_nelements(ref) >= ne0*ne1) {
        const bool same_shape = ref->ne[0] == ne0 && ref->ne[1] == ne1 && ref->ne[2] == 1 && ref->ne[3] == 1;
        return ggml_fill(ctx0, same_shape ? ref : ggml_view_2d(ctx0, ref, ne0, ne1, ne0*ggml_element_size(ref), 0), c);
    }
    ggml_tensor * one = ggml_fill(ctx0, ggml_view_1d(ctx0, ref, 1, 0), c);
    if (type != ref->type) {
        one = ggml_cast(ctx0, one, type);
    }
    return ggml_repeat_4d(ctx0, one, ne0, ne1, 1, 1);
}

ggml_tensor * llama_model_qwen4exp::graph::build_qsa_mask(
        llm_graph_input_kpool * inp_kpool,
        const qsa_sel &         sel_in,
        ggml_tensor *           ref,
        int                     il) {
    const int64_t kpool      = inp_kpool->kpool;
    const int64_t n_top_pool = sel_in.top_k->ne[0];
    ggml_tensor * top_k      = sel_in.top_k;
    ggml_tensor * score      = sel_in.score;

    // flash attention requires an f16 mask
    const ggml_type type_mask = cparams.flash_attn ? GGML_TYPE_F16 : GGML_TYPE_F32;

    // keep the cells of the live picked pools and the tail, -inf elsewhere
    // all retained cells are in the token's sequence, so the kq_mask is not needed
    if (cparams.fused_top_k_mask) {
        GGML_ASSERT(kpool*n_top_pool + inp_kpool->tail_idxs->ne[0] == inp_kpool->n_sel);

        ggml_tensor * keep = build_fill(ref, type_mask, inp_kpool->n_kv, 1, 0.0f);
        ggml_tensor * sel  = ggml_top_k_mask(ctx0, keep, top_k, score, inp_kpool->pool_idxs, inp_kpool->tail_idxs); // [n_kv, n_tokens]
        res->add_fused_node({LLM_FUSED_OP_TOP_K_MASK, sel, il});
        cb(sel, "indexer_sel", il);

        return sel;
    }

    // the cells of the picked pools and the tail: -inf rows of n_kv + n_sel cells and n_sel zeros
    const int64_t n_sel = kpool*n_top_pool + inp_kpool->tail_idxs->ne[0];
    GGML_ASSERT(n_sel == inp_kpool->n_sel);
    GGML_ASSERT(inp_kpool->pool_mask->type == GGML_TYPE_F16 && "the unfused QSA mask reads the dense pool mask");

    ggml_tensor * fill_ninf = build_fill(ref, type_mask, inp_kpool->n_kv + n_sel, 1, -INFINITY);
    ggml_tensor * fill_zero = build_fill(ref, type_mask, n_sel, 1, 0.0f);

    ggml_tensor * sel = llama_model_qwen4exp::build_qsa_mask_scatter(ctx0, gf, fill_ninf, fill_zero, top_k,
            inp_kpool->pool_mask, inp_kpool->pool_idxs, inp_kpool->tail_idxs, inp_kpool->n_kv);
    cb(sel, "indexer_sel", il);

    return sel;
}

ggml_tensor * llama_model_qwen4exp::build_qsa_mask_scatter(
        ggml_context * ctx0,
        ggml_cgraph  * gf,
        ggml_tensor  * fill_ninf,
        ggml_tensor  * fill_zero,
        ggml_tensor  * top_k,
        ggml_tensor  * pool_mask,
        ggml_tensor  * pool_idxs,
        ggml_tensor  * tail_idxs,
        int64_t        n_kv) {
    const int64_t kpool      = pool_idxs->ne[0];
    const int64_t n_pool     = pool_idxs->ne[1];
    const int64_t n_top_pool = top_k->ne[0];
    const int64_t n_tokens   = top_k->ne[1];

    // the top blocks, then the incomplete tail with n_kv for missing cells
    ggml_tensor * sel_idx = ggml_get_rows(ctx0, pool_idxs,
            ggml_reshape_1d(ctx0, top_k, n_top_pool*n_tokens)); // [kpool, n_top_pool*n_tokens]
    sel_idx = ggml_reshape_2d(ctx0, sel_idx, kpool*n_top_pool, n_tokens);
    sel_idx = ggml_concat(ctx0, sel_idx, tail_idxs, 0);
    const int64_t n_sel = sel_idx->ne[0];
    GGML_ASSERT(fill_ninf->ne[0] == n_kv + n_sel && fill_zero->ne[0] == n_sel);

    ggml_build_forward_expand(gf, sel_idx);

    // TODO: figure out to reduce the large copmute buffer that this creates

    // scatter zeros for the selected cells into an all -inf row, each dead slot into its own dump row n_kv + slot
    // seeding from sel_idx ties the scatter storage lifetime to this layer
    ggml_tensor * mask_all = ggml_repeat_4d(ctx0, fill_ninf, n_kv + n_sel, n_tokens, 1, 1);
    mask_all = ggml_reshape_3d(ctx0, mask_all, 1, n_kv + n_sel, n_tokens);

    ggml_tensor * zeros = ggml_repeat_4d(ctx0, fill_zero, n_sel, n_tokens, 1, 1);
    zeros = ggml_reshape_3d(ctx0, zeros, 1, n_sel, n_tokens);

    // live slots address disjoint cells, but padded pools and missing tail cells share the n_kv sentinel, and
    // top_k fills a short selection with invisible pools that can overlap the tail, so the scatter would write
    // some cells from several threads: map every dead slot to its own dump row, idx = dump + live*(idx - dump)
    // a picked pool is live when the pool mask shows it (0, else -inf), never by its score: a NaN score clamps to 1 on the CPU
    // and to 0 on the GPU
    ggml_tensor * top_vis   = ggml_get_rows(ctx0, ggml_reshape_3d(ctx0, pool_mask, 1, n_pool, n_tokens), top_k); // [1, n_top_pool, n_tokens]
    ggml_tensor * live_pool = ggml_clamp(ctx0, ggml_scale_bias(ctx0, top_vis, 1.0f, 1.0f), 0.0f, 1.0f);
    live_pool = ggml_reshape_2d(ctx0, ggml_repeat_4d(ctx0, live_pool, kpool, n_top_pool, n_tokens, 1), kpool*n_top_pool, n_tokens);
    // a tail cell is live unless it is the n_kv sentinel
    ggml_tensor * live_tail = ggml_cast(ctx0, tail_idxs, GGML_TYPE_F32);
    live_tail = ggml_clamp(ctx0, ggml_scale_bias(ctx0, live_tail, -1.0f, (float) n_kv), 0.0f, 1.0f);
    ggml_tensor * live = ggml_concat(ctx0, live_pool, live_tail, 0); // [n_sel, n_tokens]

    // dump rows n_kv + slot as a cumulative sum: the meta backend cannot split an arange, which has no source
    ggml_tensor * dump  = ggml_scale_bias(ctx0, ggml_cumsum(ctx0, ggml_fill(ctx0, live, 1.0f)), 1.0f, (float) (n_kv - 1));
    ggml_tensor * idx_f = ggml_cast(ctx0, sel_idx, GGML_TYPE_F32);
    idx_f   = ggml_add(ctx0, ggml_mul(ctx0, ggml_sub(ctx0, idx_f, dump), live), dump);
    sel_idx = ggml_cast(ctx0, idx_f, GGML_TYPE_I32);

    ggml_tensor * sel = ggml_set_rows(ctx0, mask_all, zeros, ggml_reshape_3d(ctx0, sel_idx, n_sel, n_tokens, 1));

    sel = ggml_view_2d(ctx0, sel, n_kv, n_tokens, sel->nb[2], 0);
    sel = ggml_cont(ctx0, sel);

    return sel;
}

void llama_model_qwen4exp::graph::prepare_layer_attn_kv(
        ggml_tensor * & Kcur,
        ggml_tensor * & Vcur,
        ggml_tensor *   inp_pos,
        int             il) {
    const int64_t n_embd_head = hparams.n_embd_head_v();
    Kcur = ggml_reshape_3d(ctx0, Kcur, n_embd_head, n_head_kv, n_tokens);
    Kcur = build_norm(Kcur, model.layers[il].attn_k_norm, nullptr, LLM_NORM_RMS, il);
    cb(Kcur, "Kcur_normed", il);
#ifdef GGML_HIP_GFX1103_FAST
    qwen4exp_attnpre_mark(Kcur, cparams, model, loras, il, n_tokens);
#endif
    Vcur = ggml_reshape_3d(ctx0, Vcur, n_embd_head, n_head_kv, n_tokens);
    Kcur = build_rope(Kcur, inp_pos, il);
}

void llama_model_qwen4exp::graph::store_attn_kv(
        llm_graph_input_attn_kv * inp,
        ggml_tensor * &           q_cur,
        ggml_tensor * &           k_cur,
        ggml_tensor * &           v_cur,
        bool                      apply_fp8_scale,
        int                       il) {
    // rotate q/k/v before they reach a quantized cache, as the dense path does. the indexer
    // has already scored with its own query in build_qsa_sel, so the selection is unaffected.
    if (inp->self_k_rot[il]) {
        if (q_cur) {
            q_cur = llama_mul_mat_hadamard(ctx0, q_cur, inp->self_k_rot[il]);
        }
        k_cur = llama_mul_mat_hadamard(ctx0, k_cur, inp->self_k_rot[il]);
    }
    if (inp->self_v_rot[il]) {
        v_cur = llama_mul_mat_hadamard(ctx0, v_cur, inp->self_v_rot[il]);
    }

    const auto * mctx_cur = inp->mctx;
    if (apply_fp8_scale) {
        if (ggml_tensor * scale = mctx_cur->get_k_scale(il)) {
            k_cur = ggml_div(ctx0, k_cur, scale);
        }
        if (ggml_tensor * scale = mctx_cur->get_v_scale(il)) {
            v_cur = ggml_div(ctx0, v_cur, scale);
        }
    }

    // these nodes are added to the graph together so that they are not reordered
    // by doing so, the number of splits in the graph is reduced
    // expand k later to enable rope fusion which directly writes into k-v cache
    if (q_cur) {
        ggml_build_forward_expand(gf, q_cur);
    }
    ggml_build_forward_expand(gf, v_cur);
    ggml_build_forward_expand(gf, k_cur);

    ggml_build_forward_expand(gf, mctx_cur->cpy_k(ctx0, k_cur, inp->get_k_idxs(), il));
    ggml_build_forward_expand(gf, mctx_cur->cpy_v(ctx0, v_cur, inp->get_v_idxs(), il));
}

// Class F: the per-token attention qwen4.qsa_tok. It reads the post-rotation q against the rotated K window that store_attn_kv wrote, as
// the other QSA routes; the rotation of V is undone on the output as there.
ggml_tensor * llama_model_qwen4exp::graph::build_attn_qsa_tok(
        llm_graph_input_attn_kv * inp,
        llm_graph_input_kpool *   inp_kpool,
        ggml_tensor *             q_cur,
        ggml_tensor *             k_cur,
        ggml_tensor *             v_cur,
        const qsa_sel &           sel_in,
        float                     kq_scale,
        int                       il) {
    store_attn_kv(inp, q_cur, k_cur, v_cur, /*apply_fp8_scale=*/ false, il);

    const auto * mctx_cur = inp->mctx;
    ggml_tensor * k = mctx_cur->get_k_window(ctx0, il, inp_kpool->n_kv, inp_kpool->kv_c0);
    ggml_tensor * v = mctx_cur->get_v_window(ctx0, il, inp_kpool->n_kv, inp_kpool->kv_c0);
    ggml_tensor * cur = nullptr;
#ifdef GGML_HIP_GFX1103_FAST
    const auto & tok = inp_kpool->tok;
    // the I32 pool range of the builder: the pool-mask input, or the own input next to the F16 mask of the stock selector
    ggml_tensor * pool_range = inp_kpool->tok_range != nullptr ? inp_kpool->tok_range : inp_kpool->pool_mask;
    // one KV stream in class F: the views are [D, n_head_kv, n_kv, 1]; ROWS_ONLY has no picks
    cur = ggml_qwen4_try_qsa_tok(ctx0, q_cur, k, v, pool_range, inp_kpool->pool_idxs, inp_kpool->tail_idxs,
            tok.rows_only ? nullptr : sel_in.top_k, tok.rows_only ? GGML_QWEN4_QSA_TOK_ROWS_ONLY : GGML_QWEN4_QSA_TOK_SCORED, tok.form,
            tok.builder, tok.n_top, tok.n_pack, kq_scale);
    // the graph builds class F only after the probe of these shapes passed on this layer's device
    GGML_ASSERT(cur != nullptr && "qwen4.qsa_tok refused after its probe passed");
    cur = ggml_reshape_2d(ctx0, cur, cur->ne[0] * cur->ne[1], cur->ne[2]);
#else
    GGML_UNUSED(k);
    GGML_UNUSED(v);
    GGML_UNUSED(sel_in);
    GGML_UNUSED(kq_scale);
    GGML_ABORT("qwen4.qsa_tok needs the gfx1103 build");
#endif
    cb(cur, "kqv_out", il);

    // the rotation is its own inverse, so undo it on the value side of the output
    if (inp->self_v_rot[il]) {
        cur = llama_mul_mat_hadamard(ctx0, cur, inp->self_v_rot[il]);
    }

    return cur;
}

// Dense GQA self-attention over the cells that the QSA selection keeps.
ggml_tensor * llama_model_qwen4exp::graph::build_attn_qsa(
        llm_graph_input_attn_kv * inp,
        llm_graph_input_kpool *   inp_kpool,
        ggml_tensor *             q_cur,
        ggml_tensor *             k_cur,
        ggml_tensor *             v_cur,
        const qsa_sel &           sel_in,
        float                     kq_scale,
        int                       il) {
    store_attn_kv(inp, q_cur, k_cur, v_cur, /*apply_fp8_scale=*/ false, il);

    // the cells of the selection (qwen4.qsa_kv_window: from the window of the ubatch's sequences on), see build_inp_kpool
    const auto * mctx_cur = inp->mctx;
    ggml_tensor * q = q_cur;
    ggml_tensor * k = mctx_cur->get_k_window(ctx0, il, inp_kpool->n_kv, inp_kpool->kv_c0);
    ggml_tensor * v = mctx_cur->get_v_window(ctx0, il, inp_kpool->n_kv, inp_kpool->kv_c0);

    const int64_t n_stream = k->ne[3];
    ggml_tensor * cur = nullptr;

#ifdef GGML_HIP_GFX1103_FAST
    // qwen4.qsa_pfattn: direct tile-sparse prefill attention skipping [n_kv, T] top_k_mask and F16 KV copy.
    // Shares the n_kv >= max(4096, 2*n_sel) floor with Layer 1 (hip.sparse_wmma) and defers the exact Stream-K
    // occupancy check to ggml_backend_dev_supports_op() so every dispatched shape is 0-ULP bit-exact vs Layer 1.
    // Decode/verify T_seq <= 4 goes to qwen4.qsa_dec_direct below (hip.fasparse_dec rows built from the picks; with that entry
    // off, to the fill + top_k_mask + hip.fasparse_dec graph).
    const int64_t t_seq = n_stream > 0 ? q->ne[2] / n_stream : 0;
    if (cparams.flash_attn && cparams.offload_kqv && cparams.fused_top_k_mask &&
            hparams.f_max_alibi_bias == 0.0f && !hparams.attn_soft_cap &&
            n_stream > 0 && q->ne[2] % n_stream == 0 && t_seq >= 5 &&
            inp_kpool->n_kv >= std::max<int64_t>(4096, 2LL * inp_kpool->n_sel) &&
            v->nb[1] <= v->nb[2] && ggml_qwen4_qsa_pfattn_enabled()) {
        if (ggml_backend_dev_t dev = qwen4exp_rocm_dev(cparams, model, loras, il)) {
            ggml_tensor * q_p = ggml_view_4d(ctx0, q, q->ne[0], q->ne[1], q->ne[2] / n_stream, n_stream,
                    q->nb[1], q->nb[2], q->nb[2] * (q->ne[2] / n_stream), 0);
            q_p = ggml_permute(ctx0, q_p, 0, 2, 1, 3);
            ggml_tensor * k_p = ggml_permute(ctx0, k, 0, 2, 1, 3);
            ggml_tensor * v_p = ggml_permute(ctx0, v, 0, 2, 1, 3);

            ggml_tensor * cand = ggml_qwen4_try_qsa_pfattn(
                    ctx0, q_p, k_p, v_p,
                    inp_kpool->pool_idxs, inp_kpool->tail_idxs, sel_in.top_k, sel_in.score,
                    static_cast<int32_t>(inp_kpool->n_sel), kq_scale);
            if (cand != nullptr && ggml_backend_dev_supports_op(dev, cand)) {
                cur = ggml_reshape_2d(ctx0, cand, cand->ne[0] * cand->ne[1], cand->ne[2] * cand->ne[3]);
                cb(cur, "kqv_out", il);
            }
        }
    }

    // qwen4.qsa_dec_direct: 1 to 4 tokens per stream build the K/V row list of hip.fasparse_dec straight from the picks,
    // without the [n_kv, T] top_k_mask. The device accepts the op only when the reference op below takes hip.fasparse_dec.
    if (cur == nullptr && cparams.flash_attn && cparams.offload_kqv && cparams.fused_top_k_mask &&
            hparams.f_max_alibi_bias == 0.0f && !hparams.attn_soft_cap &&
            n_stream > 0 && q->ne[2] % n_stream == 0 && t_seq >= 1 && t_seq <= 4 &&
            v->nb[1] <= v->nb[2] && ggml_qwen4_qsa_dec_enabled()) {
        if (ggml_backend_dev_t dev = qwen4exp_rocm_dev(cparams, model, loras, il)) {
            ggml_tensor * q_p = ggml_view_4d(ctx0, q, q->ne[0], q->ne[1], q->ne[2] / n_stream, n_stream,
                    q->nb[1], q->nb[2], q->nb[2] * (q->ne[2] / n_stream), 0);
            q_p = ggml_permute(ctx0, q_p, 0, 2, 1, 3);
            ggml_tensor * k_p = ggml_permute(ctx0, k, 0, 2, 1, 3);
            ggml_tensor * v_p = ggml_permute(ctx0, v, 0, 2, 1, 3);

            ggml_tensor * cand = ggml_qwen4_try_qsa_dec(
                    ctx0, q_p, k_p, v_p,
                    inp_kpool->pool_idxs, inp_kpool->tail_idxs, sel_in.top_k, sel_in.score,
                    static_cast<int32_t>(inp_kpool->n_sel), kq_scale);
            if (cand != nullptr && ggml_backend_dev_supports_op(dev, cand)) {
                cur = ggml_reshape_2d(ctx0, cand, cand->ne[0] * cand->ne[1], cand->ne[2] * cand->ne[3]);
                cb(cur, "kqv_out", il);
            }
        }
    }
#endif

    if (cur == nullptr) {
        ggml_tensor * sel = build_qsa_mask(inp_kpool, sel_in, q, il);

        // the selection replaces the kq_mask: split it into the streams of the K view
        GGML_ASSERT(sel->ne[0] == k->ne[2] && sel->ne[1] % n_stream == 0);
        sel = ggml_reshape_4d(ctx0, sel, sel->ne[0], sel->ne[1]/n_stream, 1, n_stream);
        cb(sel, "kq_mask_qsa", il);

        cur = build_attn_mha(q, k, v, nullptr, sel, nullptr, nullptr, nullptr, inp_kpool->n_sel, kq_scale, il);
        cb(cur, "kqv_out", il);
    }

    // the rotation is its own inverse, so undo it on the value side of the output
    if (inp->self_v_rot[il]) {
        cur = llama_mul_mat_hadamard(ctx0, cur, inp->self_v_rot[il]);
    }

    return cur;
}

ggml_tensor * llama_model_qwen4exp::graph::build_layer_attn(
        llm_graph_input_attn_kv * inp,
        const llama_memory_hybrid_idx_context * mctx_hyb,
        llm_graph_input_kpool *   inp_kpool,
        ggml_tensor *             cur,
        ggml_tensor *             inp_pos,
        int                       il) {
    const int64_t n_embd_head = hparams.n_embd_head_v();
    GGML_ASSERT(n_embd_head == hparams.n_embd_head_k());

    // indexer reads the same block input as q/k/v; no cache or no ratio means dense
    const bool qsa = inp_kpool != nullptr && hparams.dsv4_compress_ratios[il] > 0;

    qsa_sel sel{};
    // class F: qwen4.qsa_tok in every QSA layer (SCORED on the picks of the selector, ROWS_ONLY on every visible own pool)
    const bool tok = qsa && inp_kpool->tok.miss == 0;
    if (qsa) {
        GGML_ASSERT(inp_kpool->mode != LLAMA_KPOOL_ROWS_ONLY || tok);
        if (inp_kpool->mode == LLAMA_KPOOL_SCORED) {
            sel = build_qsa_sel(mctx_hyb, inp_kpool, cur, inp_pos, il);
        } else {
            // qwen4.qsa_dense_shallow (class U): all visible causal pools fit in top-k budget; store indexer keys only and fall through
            // to dense causal build_attn() below. ROWS_ONLY (class F): the same stores, then qwen4.qsa_tok on the lists of the pools.
            build_qsa_store(mctx_hyb, inp_kpool, cur, il);
        }
    }

    // Qwen3Next uses a single Q projection that outputs query + gate
    ggml_tensor * Qcur_full = nullptr;
    ggml_tensor * Kcur      = nullptr;
    ggml_tensor * Vcur      = nullptr;
#ifdef GGML_HIP_GFX1103_FAST
    {
        const auto & layer = model.layers[il];
        ggml_tensor * const w[]         = { layer.wq,   layer.wk,   layer.wv };
        const ggml_tensor * const w_s[] = { layer.wq_s, layer.wk_s, layer.wv_s };
        ggml_tensor * out[3] = {};
        if (build_q35moe_mvshare(w, w_s, 3, cur, il, out, "qwen4exp", "attn_qkv_shared")) {
            Qcur_full = out[0];
            Kcur      = out[1];
            Vcur      = out[2];
        }
    }
#endif
    if (!Qcur_full) {
        Qcur_full = build_lora_mm(model.layers[il].wq, cur, model.layers[il].wq_s); // [ (n_embd_head * 2) * n_head, n_tokens ]
        Kcur      = build_lora_mm(model.layers[il].wk, cur, model.layers[il].wk_s);
        Vcur      = build_lora_mm(model.layers[il].wv, cur, model.layers[il].wv_s);
    }
    cb(Qcur_full, "Qcur_full", il);
    cb(Kcur, "Kcur", il);
    cb(Vcur, "Vcur", il);

    ggml_tensor * Qcur = ggml_view_3d(ctx0, Qcur_full, n_embd_head, n_head, n_tokens,
        ggml_element_size(Qcur_full) * n_embd_head * 2,
        ggml_element_size(Qcur_full) * n_embd_head * 2 * n_head, 0);
    cb(Qcur, "Qcur_reshaped", il);

    Qcur = build_norm(Qcur, model.layers[il].attn_q_norm, nullptr, LLM_NORM_RMS, il);
    cb(Qcur, "Qcur_normed", il);
#ifdef GGML_HIP_GFX1103_FAST
    qwen4exp_attnpre_mark(Qcur, cparams, model, loras, il, n_tokens);
#endif

    ggml_tensor * gate = ggml_view_3d(ctx0, Qcur_full, n_embd_head, n_head, n_tokens,
        ggml_element_size(Qcur_full) * n_embd_head * 2,
        ggml_element_size(Qcur_full) * n_embd_head * 2 * n_head,
        ggml_element_size(Qcur_full) * n_embd_head);
    gate = ggml_cont_2d(ctx0, gate, n_embd_head * n_head, n_tokens);
    cb(gate, "gate_reshaped", il);

    // Apply IMRoPE to Q and shared K/V prepare (reshape, k-norm, attnpre mark, rope)
    Qcur = build_rope(Qcur, inp_pos, il);
    prepare_layer_attn_kv(Kcur, Vcur, inp_pos, il);

    cb(Qcur, "Qcur", il);
    cb(Kcur, "Kcur", il);
    cb(Vcur, "Vcur", il);

    const float kq_scale = hparams.f_attention_scale == 0.0f ? 1.0f / sqrtf(float(n_embd_head)) : hparams.f_attention_scale;

    if (tok) {
        cur = build_attn_qsa_tok(inp, inp_kpool, Qcur, Kcur, Vcur, sel, kq_scale, il);
    } else if (sel.top_k) {
        cur = build_attn_qsa(inp, inp_kpool, Qcur, Kcur, Vcur, sel, kq_scale, il);
    } else {
        cur = build_attn(inp,
                    nullptr, nullptr, nullptr,
                    Qcur, Kcur, Vcur, nullptr, nullptr, nullptr, kq_scale, il);
    }
    cb(cur, "attn_pregate", il);

    ggml_tensor * gate_sigmoid = ggml_sigmoid(ctx0, gate);
    cb(gate_sigmoid, "gate_sigmoid", il);

    cur = ggml_mul(ctx0, cur, gate_sigmoid);
    cb(cur, "attn_gated", il);
#ifdef GGML_HIP_GFX1103_FAST
    qwen4exp_lf_mark(cur, GGML_OP_MUL, GGML_KPERF_QWEN35MOE_DECQ8, "qwen35moe.decq8", cparams, model, loras, il, n_tokens, GGML_KPERF_QWEN35MOE_ATTNPOST);
    if (cur->op == GGML_OP_MUL && qwen4exp_prompt_order(GGML_KPERF_QWEN35MOE_PFATTNPOST, "qwen35moe.pfattnpost", cparams, model, loras, il, n_tokens)) {
        ggml_q35moe_fuse_mark_entry(cur, GGML_KPERF_QWEN35MOE_PFATTNPOST);
    }
#endif

    cur = build_lora_mm(model.layers[il].wo, cur, model.layers[il].wo_s);
    cb(cur, "attn_output", il);

    return cur;
}

#ifdef GGML_HIP_GFX1103_FAST
bool llama_model_qwen4exp::graph::build_mvsharen(ggml_tensor * const * w, const ggml_tensor * const * w_s, int n_w, ggml_tensor * cur, int il,
        ggml_tensor ** out) {
    if (cur->ne[1] < 2) {
        return false;
    }
    return build_q35moe_mvshare(w, w_s, n_w, cur, il, out, "qwen4exp");
}

void llama_model_qwen4exp::graph::build_rs_replay_settle(
        llm_graph_input_rs * inp,
        int                  il) {
    build_q35moe_rs_replay_settle(inp, il);
}

ggml_tensor * llama_model_qwen4exp::graph::build_layer_attn_linear_one(
        llm_graph_input_rs * inp,
        ggml_tensor *        cur,
        int                  il) {
    const int64_t num_v_heads = hparams.ssm_dt_rank;
    const int64_t head_v_dim  = hparams.ssm_d_state;

    q35moe_gdn_hooks hooks;
    hooks.arch_tag     = "qwen4exp";
    hooks.gate_sigmoid = qwen4exp_gdn_gate_sigmoid;
    hooks.has_ba_f32   = false;
    hooks.head_v_dim   = head_v_dim;
    hooks.project      = [&](ggml_tensor * x, int layer_i, int64_t, ggml_backend_dev_t, bool,
                             ggml_tensor * & qkv_mixed, ggml_tensor * & z, ggml_tensor * & beta, ggml_tensor * & alpha) {
        const auto & layer = model.layers[layer_i];
        const size_t fs = sizeof(float);
        if (layer.wqkv_z && layer.ssm_beta_alpha_cat && layer.ssm_beta_alpha_cat->ne[1] == 2*num_v_heads) {
            ggml_tensor * const w[]         = { layer.wqkv_z, layer.ssm_beta_alpha_cat };
            const ggml_tensor * const w_s[] = { nullptr, nullptr };
            ggml_tensor * out[2] = {};
            if (build_q35moe_mvshare(w, w_s, 2, x, layer_i, out, "qwen4exp", "linear_attn_shared")) {
                ggml_tensor * qkvz = out[0];
                ggml_tensor * ba   = out[1];
                const int64_t n_z   = head_v_dim * num_v_heads;
                const int64_t n_qkv = qkvz->ne[0] - n_z;
                qkv_mixed = ggml_view_3d(ctx0, qkvz, n_qkv, 1, 1, qkvz->nb[1], qkvz->nb[1], 0);
                z         = ggml_view_2d(ctx0, qkvz, n_z,   1,    qkvz->nb[1], n_qkv*fs);
                beta      = ggml_view_4d(ctx0, ba, 1, num_v_heads, 1, 1, fs, ba->nb[1], ba->nb[1], 0);
                alpha     = ggml_view_3d(ctx0, ba, num_v_heads, 1, 1, ba->nb[1], ba->nb[1], num_v_heads*fs);
            }
        }
        if (!qkv_mixed) {
            auto qkvz = build_qkvz(x, layer_i);
            qkv_mixed = qkvz.first;
            z         = qkvz.second;
        }
        if (!beta) {
            if (layer.ssm_beta_alpha_cat) {
                ggml_tensor * ba = build_lora_mm(layer.ssm_beta_alpha_cat, x);
                cb(ba, "beta_alpha", layer_i);
                beta  = ggml_view_4d(ctx0, ba, 1, num_v_heads, 1, 1, ggml_element_size(ba), ba->nb[1], ba->nb[1], 0);
                alpha = ggml_view_3d(ctx0, ba, num_v_heads, 1, 1, ba->nb[1], ba->nb[1], ggml_row_size(ba->type, num_v_heads));
            } else {
                beta  = ggml_reshape_4d(ctx0, build_lora_mm(layer.ssm_beta,  x, layer.ssm_beta_s),  1, num_v_heads, 1, 1);
                alpha = ggml_reshape_3d(ctx0, build_lora_mm(layer.ssm_alpha, x, layer.ssm_alpha_s), num_v_heads, 1, 1);
            }
        }
    };
    hooks.make_conv_state = [&](llm_graph_input_rs * in, ggml_tensor * st, ggml_tensor * qkv, int64_t ksz, int64_t ch, int layer_i) {
        return build_conv_state_at(in, st, qkv, ksz - 1, ch, layer_i);
    };
    hooks.norm_gated = [&](ggml_tensor * in, ggml_tensor * w, ggml_tensor * g, int layer_i) {
        return build_norm_gated(in, w, g, layer_i);
    };
    return build_q35moe_gdn_one(inp, cur, il, hooks);
}

ggml_tensor * llama_model_qwen4exp::graph::build_layer_attn_linear_few(
        llm_graph_input_rs * inp,
        ggml_tensor *        cur,
        int                  il) {
    const int64_t num_v_heads = hparams.ssm_dt_rank;
    const int64_t head_v_dim  = hparams.ssm_d_state;

    q35moe_gdn_hooks hooks;
    hooks.arch_tag     = "qwen4exp";
    hooks.gate_sigmoid = qwen4exp_gdn_gate_sigmoid;
    hooks.has_ba_f32   = false;
    hooks.head_v_dim   = head_v_dim;
    hooks.project      = [&](ggml_tensor * x, int layer_i, int64_t n_t, ggml_backend_dev_t, bool parts,
                             ggml_tensor * & qkv_mixed, ggml_tensor * & z, ggml_tensor * & beta, ggml_tensor * & alpha) {
        const auto & layer = model.layers[layer_i];
        const size_t fs = sizeof(float);
        if (parts && layer.wqkv_z && layer.ssm_beta_alpha_cat && layer.ssm_beta_alpha_cat->ne[1] == 2*num_v_heads) {
            ggml_tensor * const w[]         = { layer.wqkv_z, layer.ssm_beta_alpha_cat };
            const ggml_tensor * const w_s[] = { nullptr, nullptr };
            ggml_tensor * out[2] = {};
            if (build_q35moe_mvshare(w, w_s, 2, x, layer_i, out, "qwen4exp")) {
                ggml_tensor * qkvz = out[0];
                ggml_tensor * ba   = out[1];
                cb(qkvz, "linear_attn_qkvz", layer_i);
                cb(ba, "beta_alpha", layer_i);
                const int64_t n_z   = head_v_dim * num_v_heads;
                const int64_t n_qkv = qkvz->ne[0] - n_z;
                qkv_mixed = ggml_view_3d(ctx0, qkvz, n_qkv, n_t, 1, qkvz->nb[1], qkvz->nb[1]*n_t, 0);
                z         = ggml_view_2d(ctx0, qkvz, n_z,   n_t,    qkvz->nb[1], n_qkv*fs);
                beta      = ggml_view_4d(ctx0, ba, 1, num_v_heads, n_t, 1, fs, ba->nb[1], ba->nb[1]*n_t, 0);
                alpha     = ggml_view_3d(ctx0, ba, num_v_heads, n_t, 1, ba->nb[1], ba->nb[1]*n_t, num_v_heads*fs);
            }
        }
        if (!qkv_mixed) {
            auto qkvz = build_qkvz(x, layer_i);
            qkv_mixed = qkvz.first;
            z         = qkvz.second;
        }
        if (!beta) {
            if (layer.ssm_beta_alpha_cat) {
                ggml_tensor * ba = build_lora_mm(layer.ssm_beta_alpha_cat, x);
                cb(ba, "beta_alpha", layer_i);
                beta  = ggml_view_4d(ctx0, ba, 1, num_v_heads, n_t, 1, ggml_element_size(ba), ba->nb[1], ba->nb[1]*n_t, 0);
                alpha = ggml_view_3d(ctx0, ba, num_v_heads, n_t, 1, ba->nb[1], ba->nb[1]*n_t, ggml_row_size(ba->type, num_v_heads));
            } else {
                beta  = ggml_reshape_4d(ctx0, build_lora_mm(layer.ssm_beta,  x, layer.ssm_beta_s),  1, num_v_heads, n_t, 1);
                alpha = ggml_reshape_3d(ctx0, build_lora_mm(layer.ssm_alpha, x, layer.ssm_alpha_s), num_v_heads, n_t, 1);
            }
        }
    };
    hooks.make_conv_state = [&](llm_graph_input_rs * in, ggml_tensor * st, ggml_tensor * qkv, int64_t ksz, int64_t ch, int layer_i) {
        return build_conv_state_at(in, st, qkv, ksz - 1, ch, layer_i);
    };
    hooks.norm_gated = [&](ggml_tensor * in, ggml_tensor * w, ggml_tensor * g, int layer_i) {
        return build_norm_gated(in, w, g, layer_i);
    };
    return build_q35moe_gdn_few(inp, cur, il, hooks);
}
#endif

ggml_tensor * llama_model_qwen4exp::graph::build_layer_attn_linear(
        llm_graph_input_rs * inp,
        ggml_tensor *        cur,
        int                  il) {
    const auto * mctx_cur = inp->mctx;

    const int64_t d_inner      = hparams.ssm_d_inner;
    const int64_t n_seqs       = ubatch.n_seqs;
    const int64_t head_k_dim   = hparams.ssm_d_state;
    const int64_t num_k_heads  = hparams.ssm_n_group;
    const int64_t num_v_heads  = hparams.ssm_dt_rank;
    const int64_t head_v_dim   = hparams.ssm_d_state;
    const int64_t n_seq_tokens = ubatch.n_seq_tokens;

    GGML_ASSERT(n_seqs != 0);
    GGML_ASSERT(ubatch.equal_seqs());
    GGML_ASSERT(ubatch.n_tokens == n_seq_tokens * n_seqs);
    GGML_ASSERT(head_v_dim * num_v_heads == d_inner);

#ifdef GGML_HIP_GFX1103_FAST
    // qwen35moe.gdn_replay: requires snapshot mode (!cparams.rs_replay); a replay ubatch takes the few path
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

    auto qkvz = build_qkvz(cur, il);
    ggml_tensor * qkv_mixed = qkvz.first;
    ggml_tensor * z         = qkvz.second;
#ifdef GGML_HIP_GFX1103_FAST
    const bool gnorm_q8 = qwen4exp_prompt_order(GGML_KPERF_QWEN35MOE_PFQ8, "qwen35moe.pfq8", cparams, model, loras, il, cur->ne[1]);
    if (gnorm_q8) {
        ggml_build_forward_expand(gf, qkv_mixed);
        ggml_build_forward_expand(gf, z);
    }
#endif

    ggml_tensor * beta  = nullptr;
    ggml_tensor * alpha = nullptr;
    if (model.layers[il].ssm_beta_alpha_cat) {
        // beta and alpha read the same input: one matmul, then the beta rows and the alpha rows
        ggml_tensor * ba = build_lora_mm(model.layers[il].ssm_beta_alpha_cat, cur);
        cb(ba, "beta_alpha", il);

        beta  = ggml_view_4d(ctx0, ba, 1, num_v_heads, n_seq_tokens, n_seqs,
                ggml_element_size(ba), ba->nb[1], ba->nb[1] * n_seq_tokens, 0);
        alpha = ggml_view_3d(ctx0, ba, num_v_heads, n_seq_tokens, n_seqs,
                ba->nb[1], ba->nb[1] * n_seq_tokens, ggml_row_size(ba->type, num_v_heads));
    } else {
        beta = build_lora_mm(model.layers[il].ssm_beta, cur, model.layers[il].ssm_beta_s);
        beta = ggml_reshape_4d(ctx0, beta, 1, num_v_heads, n_seq_tokens, n_seqs);

        alpha = build_lora_mm(model.layers[il].ssm_alpha, cur, model.layers[il].ssm_alpha_s);
        alpha = ggml_reshape_3d(ctx0, alpha, num_v_heads, n_seq_tokens, n_seqs);
    }
    cb(beta, "beta", il);
    cb(alpha, "alpha", il);

    beta = ggml_sigmoid(ctx0, beta);
    cb(beta, "beta_sigmoid", il);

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

    // the channels must match how load_arch_tensors sizes wqkv, not ssm_d_inner
    const int64_t conv_channels    = head_k_dim * num_k_heads * 2 + head_v_dim * num_v_heads;

    const float eps_norm = hparams.f_norm_rms_eps;

    ggml_tensor * output = nullptr;
#ifdef GGML_HIP_GFX1103_FAST
    // qwen35moe.gdnpf_conv: one op for the conv, the L2 norms of q and k and the delta net of a prompt ubatch of one sequence (no
    // convpf op, no q, k and v tensors). The op reads the gathered conv state; the store of the new one is the cpy of build_q35moe_convpf.
    if (n_seqs == 1 && head_k_dim == ggml_qwen35_head_dim && head_v_dim == head_k_dim && conv_kernel_size == ggml_qwen35_convpf_n_conv &&
            qkv_mixed->ne[0] == conv_channels && n_seq_tokens >= ggml_qwen35_convpf_min_n_tokens && !cparams.rs_replay &&
            ggml_q35moe_gdnpf_conv_enabled() && ggml_q35moe_convpf_enabled() && ggml_q35moe_convl2_enabled() &&
            qwen4exp_gdnpf(cparams, model, loras, il, n_seq_tokens)) {
        const char * why = nullptr;
        const auto dev = qwen4exp_rocm_dev(cparams, model, loras, il, !ggml_q35moe_convpfrs_enabled(), &why);
        const float l2_eps   = eps_norm/(float) head_k_dim;
        const float l2_scale = 1.0f/sqrtf((float) head_k_dim);
        ggml_context_ptr probe{ggml_init({4*ggml_tensor_overhead(), nullptr, true})};
        ggml_tensor * p_past  = ggml_new_tensor_2d(probe.get(), GGML_TYPE_F32, conv_kernel_size - 1, conv_channels);
        ggml_tensor * p_state = ggml_new_tensor_4d(probe.get(), GGML_TYPE_F32, head_v_dim, head_v_dim, num_v_heads, n_seqs);
        ggml_tensor * cand    = dev ? ggml_q35moe_try_gdnpf_conv(probe.get(), qkv_mixed, p_past, conv_kernel, gate, beta, p_state, num_k_heads,
                l2_eps, l2_scale) : nullptr;
        if (cand && ggml_backend_dev_supports_op(dev, cand)) {
            ggml_tensor * conv_states = build_rs(inp, conv_states_all, hparams.n_embd_r(), n_seqs);
            cb(conv_states, "conv_states", il);
            conv_states = ggml_reshape_2d(ctx0, conv_states, conv_kernel_size - 1, conv_channels);

            ggml_tensor * state = build_rs(inp, ssm_states_all, hparams.n_embd_s(), n_seqs);
            state = ggml_reshape_4d(ctx0, state, head_v_dim, head_v_dim, num_v_heads, n_seqs);
            cb(state, "state_predelta", il);

            ggml_tensor * gdn = ggml_q35moe_try_gdnpf_conv(ctx0, qkv_mixed, conv_states, conv_kernel, gate, beta, state, num_k_heads,
                    l2_eps, l2_scale);
            GGML_ASSERT(gdn != nullptr);
            ggml_build_forward_expand(gf, gdn);

            // the attention output and the new state of one slot, as build_recurrent_attn
            output = ggml_view_4d(ctx0, gdn, head_v_dim, num_v_heads, n_seq_tokens, n_seqs,
                    ggml_row_size(gdn->type, head_v_dim),
                    ggml_row_size(gdn->type, head_v_dim*num_v_heads),
                    ggml_row_size(gdn->type, head_v_dim*num_v_heads*n_seq_tokens), 0);
            cb(output, "attn_output", il);
            ggml_tensor * new_state = ggml_view_2d(ctx0, gdn, hparams.n_embd_s(), n_seqs,
                    ggml_row_size(gdn->type, hparams.n_embd_s()),
                    ggml_row_size(gdn->type, head_v_dim*num_v_heads*n_seq_tokens*n_seqs));
            cb(new_state, "new_state", il);
            ggml_build_forward_expand(gf, ggml_cpy(ctx0, new_state,
                    ggml_view_2d(ctx0, ssm_states_all, hparams.n_embd_s(), n_seqs, ssm_states_all->nb[1],
                        mctx_cur->get_head() * hparams.n_embd_s() * ggml_element_size(ssm_states_all))));

            // new conv state: the last tokens of qkv_mixed (slot 0 of build_q35moe_convpf); after the cpy of the new delta net state, so
            // that cpy is the node after the op and the backend can fuse it into the op
            ggml_tensor * last = ggml_view_3d(ctx0, qkv_mixed, conv_channels, conv_kernel_size - 1, n_seqs,
                    qkv_mixed->nb[1], qkv_mixed->nb[2], (n_seq_tokens - (conv_kernel_size - 1))*qkv_mixed->nb[1]);
            ggml_tensor * cell = ggml_view_2d(ctx0, conv_states_all, (conv_kernel_size - 1)*conv_channels, n_seqs,
                    conv_states_all->nb[1], mctx_cur->get_head()*conv_states_all->nb[1]);
            ggml_build_forward_expand(gf, ggml_cpy(ctx0, ggml_transpose(ctx0, last), cell));
        } else if (why) {
            qwen4exp_log_off("qwen35moe.gdnpf_conv", why);
        }
    }
#endif

    if (!output) {
        ggml_tensor * conv_output_silu = nullptr;
        ggml_tensor * q_conv = nullptr;
        ggml_tensor * k_conv = nullptr;
        ggml_tensor * v_conv = nullptr;

        auto split_qkv = [&](ggml_tensor * conv_qkv_mix) {
            const int64_t nb1_qkv = ggml_row_size(conv_qkv_mix->type, conv_channels);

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
        const bool gdnpf = qwen4exp_gdnpf(cparams, model, loras, il, n_seq_tokens);
#else
        const bool gdnpf = false;
#endif

#ifdef GGML_HIP_GFX1103_FAST
        // qwen35moe.convpf + convl2: shared direct prefill conv1d + SiLU (+ optional L2 norm) without concat tensor
        {
            bool did_l2 = false;
            conv_output_silu = build_q35moe_convpf(inp, conv_states_all, qkv_mixed, conv_kernel, conv_channels,
                    head_k_dim, num_k_heads, eps_norm, gdnpf, il, "qwen4exp", did_l2);
            if (did_l2) {
                split_qkv(conv_output_silu);
            }
        }
#endif

        ggml_tensor * conv_input = conv_output_silu ? nullptr : build_conv_state_at(inp, conv_states_all, qkv_mixed,
                conv_kernel_size - 1, conv_channels, il, gdnpf);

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

        cb(q_conv, "q_conv_predelta", il);
        cb(k_conv, "k_conv_predelta", il);
        cb(v_conv, "v_conv_predelta", il);

        output = build_recurrent_attn(inp, ssm_states_all, q_conv, k_conv, v_conv, gate, beta, state, il, gdnpf);

#ifdef GGML_HIP_GFX1103_FAST
        if (gdnpf) {
            ggml_q35moe_gdnpf_mark(output->view_src);
        }
#endif
    }

    ggml_tensor * z_2d = ggml_view_4d(ctx0, z, head_v_dim, num_v_heads, n_seq_tokens, n_seqs,
            ggml_row_size(z->type, head_v_dim), z->nb[1], z->nb[1] * n_seq_tokens, 0);

    // gated normalization, as self.norm(core_attn_out, z) in the reference
    ggml_tensor * attn_out_norm = build_norm_gated(output, model.layers[il].ssm_norm, z_2d, il);
#ifdef GGML_HIP_GFX1103_FAST
    if (gnorm_q8) {
        ggml_q35moe_fuse_mark(attn_out_norm);
    }
#endif

    ggml_tensor * final_output = ggml_reshape_2d(ctx0, attn_out_norm, head_v_dim * num_v_heads, n_seq_tokens * n_seqs);
    cb(final_output, "final_output", il);

    cur = build_lora_mm(model.layers[il].ssm_out, final_output, model.layers[il].ssm_out_s);
    cb(cur, "linear_attn_out", il);

    return cur;
}

#ifdef GGML_HIP_GFX1103_FAST
// build_layer_ffn() as a fused op of ggml-q35moe-ffn.h without residual add (dsv4_hc_post handles residual).
ggml_tensor * llama_model_qwen4exp::graph::build_layer_ffn_one(ggml_tensor * cur, const int il) {
    ggml_tensor * out = build_q35moe_ffn_one(cur, nullptr, il, "qwen4exp", /*report_once=*/ false);
    if (out != nullptr) {
        cb(out, "ffn_out", il);
    }
    return out;
}
#endif

ggml_tensor * llama_model_qwen4exp::graph::build_layer_ffn(ggml_tensor * cur, const int il) {
    if (model.layers[il].ffn_gate_inp == nullptr) {
        cur = build_ffn(cur,
            model.layers[il].ffn_up,   NULL, NULL,
            model.layers[il].ffn_gate, NULL, NULL,
            model.layers[il].ffn_down, NULL, NULL,
            NULL,
            LLM_FFN_SILU, LLM_FFN_PAR, il);
        cb(cur, "ffn_out", il);
        return cur;
    }

#ifdef GGML_HIP_GFX1103_FAST
    if (ggml_tensor * fused = build_layer_ffn_one(cur, il)) {
        return fused;
    }
#endif

    ggml_tensor * ffn_shexp   = nullptr;
    ggml_tensor * shared_gate = nullptr;
#ifdef GGML_HIP_GFX1103_FAST
    const bool shexp_first = model.layers[il].ffn_up_shexp != nullptr &&
        qwen4exp_prompt_order(GGML_KPERF_QWEN35MOE_FFNTAIL, "qwen35moe.ffntail", cparams, model, loras, il, cur->ne[1]);
    if (shexp_first) {
        ffn_shexp = build_ffn(cur,
            model.layers[il].ffn_up_shexp, NULL, model.layers[il].ffn_up_shexp_s,
            model.layers[il].ffn_gate_shexp, NULL, model.layers[il].ffn_gate_shexp_s,
            model.layers[il].ffn_down_shexp, NULL, model.layers[il].ffn_down_shexp_s,
            NULL,
            LLM_FFN_SILU, LLM_FFN_PAR, il);
        cb(ffn_shexp, "ffn_shexp", il);
        qwen4exp_shgluq8_mark(ffn_shexp, model.layers[il].ffn_down_shexp, cparams, model, loras, il, cur->ne[1]);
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
    qwen4exp_gluq8_mark(gf, n_before_moe, model.layers[il].ffn_down_exps, cparams, model, loras, il);
#endif

    // shared experts, as in the Qwen3Next reference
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
            qwen4exp_shgluq8_mark(ffn_shexp, model.layers[il].ffn_down_shexp, cparams, model, loras, il, cur->ne[1]);
#endif

            // shared expert has its own sigmoided gate (ffn_gate_inp_shexp, one value per token)
            shared_gate = build_lora_mm(model.layers[il].ffn_gate_inp_shexp, cur);
            cb(shared_gate, "shared_expert_gate", il);
        }

        shared_gate = ggml_sigmoid(ctx0, shared_gate);
        cb(shared_gate, "shared_expert_gate_sigmoid", il);
#ifdef GGML_HIP_GFX1103_FAST
        if (shexp_first) {
            ggml_q35moe_fuse_mark_no_res(shared_gate);
        }
#endif

        ffn_shexp = ggml_mul(ctx0, ffn_shexp, shared_gate);
        cb(ffn_shexp, "ffn_shexp_gated", il);

        cur = ggml_add(ctx0, moe_out, ffn_shexp);
        cb(cur, "ffn_out", il);
    } else {
        cur = moe_out;
    }

    return cur;
}

// PLE n-gram hash embedding: each token gathers ple_n_heads rows of a shared table.
//   mixed_n = (t[p]*m[0]) ^ ... ^ (t[p-n+1]*m[n-1]);  row = mixed_n % vocab[h] + offset[h]
// The hash runs host-side because ggml has no int64 and no xor. EOS resets the window.

class llm_graph_input_qwen4exp_ple : public llm_graph_input_i {
public:
    llm_graph_input_qwen4exp_ple(const llama_model & model,
                        const llama_kv_cache_context * mctx) : model(model), mctx(mctx) {}
    virtual ~llm_graph_input_qwen4exp_ple() = default;

    void set_input(const llama_ubatch * ubatch) override;

    bool can_reuse(const llm_graph_params & params) override {
        mctx = static_cast<const llama_memory_hybrid_idx_context *>(params.mctx)->get_attn();
        return rows->ne[0] == (int64_t) model.hparams.ple_n_heads * params.ubatch.n_tokens;
    }

    ggml_tensor * rows = nullptr;   // I32 [ple_n_heads * n_tokens]

    const llama_model & model;

    // the predecessor tokens live in the attention KV cells (ext.tok)
    const llama_kv_cache_context * mctx;

    // scratch, reused across set_input() calls
    std::vector<llama_token> prev;
    std::vector<int32_t>     idx;
    std::vector<int64_t>     ctx_heap;
};

void llm_graph_input_qwen4exp_ple::set_input(const llama_ubatch * ubatch) {
    const auto & hparams = model.hparams;

    // an image arrives as an embd batch, so ubatch->token is null, but every position still needs a row for ggml_get_rows
    // stand in the image token id that the reference hashes, or EOS if the file has no such key
    // gemma3n and gemma4 do the same with a hardcoded row 0 of per_layer_token_embd.
    const llama_token img_tok = hparams.ple_image_token_id != 0
        ? (llama_token) hparams.ple_image_token_id
        : (llama_token) hparams.ple_eos_token_id;
    auto tok_of = [&](int64_t k) -> llama_token {
        const bool is_embd = !ubatch->token || (ubatch->is_mixed() && ubatch->type[k]);
        return is_embd ? img_tok : ubatch->token[k];
    };

    const int64_t n_tokens = ubatch->n_tokens;
    const int64_t n_gram   = hparams.ple_ngram_size;
    const int64_t n_heads  = hparams.ple_n_heads;
    const int64_t per_gram = hparams.ple_heads_per_ngram;
    const int64_t eos      = hparams.ple_eos_token_id;
    const int64_t n_prev   = n_gram - 1;

    idx.resize(n_heads * n_tokens);

    GGML_ASSERT(mctx != nullptr);

    for (int64_t i = 0; i < n_tokens; ++i) {
        // the preceding tokens would be ambiguous, see get_prev_tokens()
        GGML_ASSERT(ubatch->n_seq_id[i] == 1 && "PLE n-gram embeddings do not support tokens shared by multiple sequences");
    }

    // predecessors come from the KV cells (ext.tok); apply_ubatch() already stored this ubatch, so its own tokens count too
    mctx->get_prev_tokens(*ubatch, n_prev, prev);

    int64_t ctx_stack[16];
    int64_t * ctx = ctx_stack;
    if (n_gram > 16) {
        ctx_heap.resize(n_gram);
        ctx = ctx_heap.data();
    }

    for (int64_t i = 0; i < n_tokens; ++i) {
        // an EOS in the window resets everything at or before it
        // a missing predecessor (before the sequence start, or no cached cell) reads as EOS
        // the EOS of the token itself does not cut its own context, as in the reference
        ctx[0] = tok_of(i);
        bool cut = false;
        for (int64_t s = 1; s < n_gram; ++s) {
            // predecessor s positions back; prev[] is oldest-first, missing entries are LLAMA_TOKEN_NULL
            const llama_token t = cut ? LLAMA_TOKEN_NULL : prev[i*n_prev + (n_prev - s)];
            cut = cut || t < 0 || t == eos;
            ctx[s] = cut ? eos : t;
        }

        for (int64_t n = 2; n <= n_gram; ++n) {
            uint64_t mixed = (uint64_t) ctx[0] * hparams.ple_layer_multipliers[0];
            for (int64_t j = 1; j < n; ++j) {
                mixed ^= (uint64_t) ctx[j] * hparams.ple_layer_multipliers[j];
            }
            const int64_t base = (n - 2) * per_gram;
            for (int64_t g = 0; g < per_gram; ++g) {
                const int64_t h_i = base + g;
                idx[i * n_heads + h_i] =
                    (int32_t) (mixed % hparams.ple_head_vocab_sizes[h_i] + hparams.ple_head_offsets[h_i]);
            }
        }
    }

    {
        ggml_tensor * ple = model.per_layer_tok_embd;

        const bool prefetch = model.can_prefetch.count(ple);
        if (prefetch) {
            llama_prefetch_rows(ple, idx.data(), idx.size());
        }
    }

    ggml_backend_tensor_set(rows, idx.data(), 0, idx.size()*ggml_element_size(rows));
}

// Read a conv history out of its own recurrent row and write the new tail back.
// The shared build_conv_state cannot do this: qwen4exp has two such rows per layer.
ggml_tensor * llama_model_qwen4exp::graph::build_conv_state_at(
        llm_graph_input_rs * inp,
        ggml_tensor *        conv_states_all,
        ggml_tensor *        x,
        int64_t              state_cols,
        int64_t              channels,
        int                  il,
        bool                 one_slot) {
    if (cparams.rs_replay) {
        return build_conv_state_replay(inp, conv_states_all, x, state_cols, channels, il);
    }

    const int64_t n_seqs    = ubatch.n_seqs;
    const int64_t row_total = conv_states_all->ne[0];

    // the row is exactly this convolution's state, so the gather is reused as a whole
    GGML_ASSERT(state_cols * channels == row_total);

    auto it = rs_rows.find(conv_states_all);
    if (it == rs_rows.end()) {
        it = rs_rows.emplace(conv_states_all, build_rs(inp, conv_states_all, row_total, n_seqs)).first;
    }
    ggml_tensor * rows = it->second;

    ggml_tensor * state = ggml_reshape_3d(ctx0, rows, state_cols, channels, n_seqs);
    cb(state, "conv_state_at", il);

    ggml_tensor * conv_input = ggml_concat(ctx0, state, ggml_transpose(ctx0, x), 0);

    build_conv_state_store(inp, conv_states_all, conv_input, state_cols, 0, one_slot);

    return conv_input;
}

ggml_tensor * llama_model_qwen4exp::graph::build_inp_ple(
        const llama_memory_hybrid_idx_context * mctx_hyb) {
    const int64_t n_heads = hparams.ple_n_heads;

    // the attention cells see every ubatch regardless of the layer types
    auto ple_inp = std::make_unique<llm_graph_input_qwen4exp_ple>(model, mctx_hyb->get_attn());

    ple_inp->rows = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_heads * n_tokens);
    ggml_set_input(ple_inp->rows);
    ggml_tensor * rows = ple_inp->rows;
    res->add_input(std::move(ple_inp));

    // gather then flatten the heads: get_rows lays the head dimension out slowest, as the reference does
    ggml_tensor * emb = ggml_get_rows(ctx0, model.per_layer_tok_embd, rows);
    if (model.per_layer_tok_embd_s) {
        emb = ggml_scale(ctx0, emb, model.per_layer_tok_embd_scale);
    }
    emb = ggml_reshape_2d(ctx0, emb, hparams.ple_head_dim * n_heads, n_tokens);
    cb(emb, "ple_embd", -1);

    return emb;
}

ggml_tensor * llama_model_qwen4exp::graph::build_ple(
        llm_graph_input_rs * inp,
        ggml_tensor *        emb,
        ggml_tensor *        hidden,
        int                  il) {
    const int64_t hc      = hparams.dsv4_hc_mult;
    const int64_t hc_dim  = hc * n_embd;

    ggml_tensor * key   = build_lora_mm(model.layers[il].ple_key,   emb);
    ggml_tensor * value = build_lora_mm(model.layers[il].ple_value, emb);

#ifdef GGML_HIP_GFX1103_FAST
    // The two products must use the same BLAS column counts as the separately evaluated pieces.
    const int64_t piece = cparams.sched_piece;
    if (qwen4exp_paired_prompt(piece, n_tokens, n_outputs)) {
        if (cparams.ctx_type != LLAMA_CONTEXT_TYPE_DEFAULT || cparams.training || !cparams.embeddings_nextn || cparams.embeddings_nextn_masked ||
                !cparams.sched_invariant || !cparams.ubatch_one_seq || ubatch.n_seqs != 1 || ubatch.n_seqs_unq != 1 ||
                !qwen4exp_rocm_dev(cparams, model, loras, il) || key->ne[0] != hc_dim || value->ne[0] != n_embd ||
                !ggml_qwen4_mark_ple_pair(key, value, model.layers[il].ple_key, model.layers[il].ple_value, emb, piece)) {
            throw std::runtime_error("cannot preserve the PLE projection order of a paired prompt");
        }
    }
#endif

    // both norms group over one hc stream, with a [n_embd, hc] weight
    auto grouped_norm = [&](ggml_tensor * x, ggml_tensor * w) {
        ggml_tensor * t = ggml_reshape_3d(ctx0, x, n_embd, hc, n_tokens);
        return ggml_mul(ctx0, ggml_rms_norm(ctx0, t, hparams.f_norm_rms_eps), w);
    };

    key = grouped_norm(key, model.layers[il].ple_norm_key);
    ggml_tensor * query = grouped_norm(hidden, model.layers[il].ple_norm_query);

    // per-stream dot product, then a signed square root before the sigmoid
    ggml_tensor * s = ggml_sum_rows(ctx0, ggml_mul(ctx0, key, query));
    // a token's sum must not depend on the number of tokens in the ubatch
    ggml_q35moe_mark_fixed_order(s);
    s = ggml_scale(ctx0, s, 1.0f / sqrtf((float) n_embd));

    ggml_tensor * mag  = ggml_sqrt(ctx0, ggml_clamp(ctx0, ggml_abs(ctx0, s), 1e-6f, INFINITY));
    ggml_tensor * gate = ggml_sigmoid(ctx0, ggml_mul(ctx0, ggml_sgn(ctx0, s), mag));
    cb(gate, "ple_gate", il);

    // [n_embd, 1, T] value broadcast across the hc streams, scaled by the gate
    ggml_tensor * v3 = ggml_reshape_3d(ctx0, value, n_embd, 1, n_tokens);
    v3 = ggml_repeat_4d(ctx0, v3, n_embd, hc, n_tokens, 1);

    ggml_tensor * gated = ggml_mul(ctx0, v3, gate);
    cb(gated, "ple_gated_value", il);

    ggml_tensor * normalized = grouped_norm(
            ggml_reshape_2d(ctx0, gated, hc_dim, n_tokens),
            model.layers[il].ple_norm_conv);
    normalized = ggml_reshape_2d(ctx0, normalized, hc_dim, n_tokens);

    // depthwise causal conv, dilated by the n-gram size, as a sum of shifted copies
    // ggml_conv_1d_dw is documented as unreliable:
    //   out[c, t] = sum_k w[k, c] * x[c, t - (K-1-k)*dilation]
    // The history of the earlier ubatches is prepended, so a chunked prefill matches a single-shot one.
    const int64_t kern = hparams.ple_conv_kernel;
    const int64_t dil  = hparams.ple_ngram_size;
    const int64_t hist = (kern - 1) * dil;

    // the conv history is per sequence, so the input carries the sequence axis too
    const int64_t n_seqs       = ubatch.n_seqs;
    const int64_t n_seq_tokens = ubatch.n_seq_tokens;

    ggml_tensor * w        = model.layers[il].ple_conv1d;
    ggml_tensor * x3       = ggml_reshape_3d(ctx0, normalized, hc_dim, n_seq_tokens, n_seqs);
    ggml_tensor * conv_out = nullptr;
    ggml_tensor * padded   = nullptr;

#ifdef GGML_HIP_GFX1103_FAST
    // qwen4.ple_conv: direct dilated causal depthwise conv1d + SiLU replacing concat/im2col/mul_mat/permute/cont/silu
    if (ggml_qwen4_ple_conv_enabled()) {
        if (ggml_backend_dev_t dev = qwen4exp_rocm_dev(cparams, model, loras, il)) {
            ggml_tensor * p_states = inp->mctx->get_p_l(il);
            const int64_t n_slots  = cparams.n_rs_seq == 0
                ? 1 : std::min<int64_t>(n_seq_tokens, (int64_t) cparams.n_rs_seq + 1);
            if (!cparams.rs_replay && n_seqs == 1 && n_seq_tokens >= (n_slots - 1) + hist) {
                ggml_context_ptr probe{ggml_init({3*ggml_tensor_overhead(), nullptr, true})};
                ggml_tensor * p_st = ggml_new_tensor_3d(probe.get(), GGML_TYPE_F32, hist, hc_dim, n_seqs);
                ggml_tensor * cand = ggml_qwen4_try_ple_conv(probe.get(), x3, p_st, w, (int32_t) dil);
                if (cand && ggml_backend_dev_supports_op(dev, cand)) {
                    const int64_t row_total = p_states->ne[0];
                    GGML_ASSERT(hist * hc_dim == row_total);
                    auto it = rs_rows.find(p_states);
                    if (it == rs_rows.end()) {
                        it = rs_rows.emplace(p_states, build_rs(inp, p_states, row_total, n_seqs)).first;
                    }
                    ggml_tensor * state = ggml_reshape_3d(ctx0, it->second, hist, hc_dim, n_seqs);
                    cb(state, "conv_state_at", il);
                    conv_out = ggml_qwen4_try_ple_conv(ctx0, x3, state, w, (int32_t) dil);
                    GGML_ASSERT(conv_out != nullptr);
                    ggml_build_forward_expand(gf, conv_out);
                    for (int64_t slot = 0; slot < n_slots; ++slot) {
                        ggml_tensor * last = ggml_view_3d(ctx0, x3, hc_dim, hist, n_seqs,
                                x3->nb[1], x3->nb[2], (n_seq_tokens - slot - hist) * x3->nb[1]);
                        ggml_tensor * cell = ggml_view_2d(ctx0, p_states, hist * hc_dim, n_seqs,
                                p_states->nb[1], (slot * inp->mctx->get_size() + inp->mctx->get_head()) * p_states->nb[1]);
                        ggml_build_forward_expand(gf, ggml_cpy(ctx0, ggml_transpose(ctx0, last), cell));
                    }
                }
            }
            if (conv_out == nullptr) {
                // Short ubatch or replay mode: keep build_conv_state_at (preserves rollback planes) and fuse im2col+mm+permute+silu
                padded = build_conv_state_at(inp, p_states, x3, hist, hc_dim, il);
                ggml_context_ptr probe{ggml_init({2*ggml_tensor_overhead(), nullptr, true})};
                ggml_tensor * cand = ggml_qwen4_try_ple_conv(probe.get(), padded, nullptr, w, (int32_t) dil);
                if (cand && ggml_backend_dev_supports_op(dev, cand)) {
                    conv_out = ggml_qwen4_try_ple_conv(ctx0, padded, nullptr, w, (int32_t) dil);
                }
            }
        }
    }
#endif

    if (conv_out == nullptr) {
        if (padded == nullptr) {
            // [hist + n_seq_tokens, hc_dim, n_seqs], tokens on ne[0]
            padded = build_conv_state_at(inp, inp->mctx->get_p_l(il), x3, hist, hc_dim, il);
        }
        ggml_tensor * padded2 = ggml_reshape_3d(ctx0, padded, padded->ne[0], 1, hc_dim * n_seqs);
        // im2col reads only the shape of its kernel tensor, see qwen4exp_fill_noleaf
        const bool    view_k  = qwen4exp_fill_noleaf(model) && padded2->type == GGML_TYPE_F32 && ggml_nelements(padded2) >= kern;
        ggml_tensor * kshape  = view_k ? ggml_view_2d(ctx0, padded2, kern, 1, kern*ggml_element_size(padded2), 0) :
                                         ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, kern, 1);
        ggml_tensor * im      = ggml_im2col(ctx0, kshape, padded2, 1, 0, 0, 0, dil, 0, false, GGML_TYPE_F32);
        ggml_tensor * x       = ggml_reshape_4d(ctx0, im, kern, n_seq_tokens, hc_dim, n_seqs);
        ggml_tensor * y       = ggml_mul_mat(ctx0, w, x);
        y = ggml_cont(ctx0, ggml_permute(ctx0, y, 2, 1, 0, 3));
        conv_out = ggml_reshape_3d(ctx0, y, hc_dim, n_seq_tokens, n_seqs);
        conv_out = ggml_silu(ctx0, conv_out);
    }

    conv_out = ggml_reshape_3d(ctx0, conv_out, n_embd, hc, n_tokens);
    cb(conv_out, "ple_conv_out", il);

    ggml_tensor * tail = ggml_add(ctx0, gated, conv_out);
#ifdef GGML_HIP_GFX1103_FAST
    // qwen4.ple_tail: the two adds and the grouped norm of the hc mix after them in one kernel
    if (ggml_kperf_on(GGML_KPERF_QWEN4_PLE_TAIL) && qwen4exp_rocm_dev(cparams, model, loras, il) != nullptr) {
        ggml_q35moe_fuse_mark_entry(tail, GGML_KPERF_QWEN4_PLE_TAIL);
    }
#endif
    return ggml_add(ctx0, hidden, tail);
}
