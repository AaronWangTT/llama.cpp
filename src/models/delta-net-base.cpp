#include "models.h"

#include "llama-impl.h"
#include "llama-memory-recurrent.h"

#ifdef GGML_HIP_GFX1103_FAST
#include "ggml-kperf.h"
#include "ggml-q35moe-ffn.h"
#include "ggml-qwen35-convpf.h"
#include "ggml-qwen35-decode.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <mutex>
#include <tuple>
#include <vector>
#endif

llm_build_delta_net_base::llm_build_delta_net_base(const llm_graph_params & params) : llm_graph_context(params) {}

std::pair<ggml_tensor *, ggml_tensor *> llm_build_delta_net_base::build_delta_net(
        ggml_tensor * q,
        ggml_tensor * k,
        ggml_tensor * v,
        ggml_tensor * g,
        ggml_tensor * b,
        ggml_tensor * s) {
    const int64_t S_k      = q->ne[0];
    const int64_t H_k      = q->ne[1];
    const int64_t n_tokens = q->ne[2];
    const int64_t n_seqs   = q->ne[3];

    const int64_t S_v = v->ne[0];
    const int64_t H_v = v->ne[1];

    GGML_ASSERT(S_k == S_v);
    GGML_ASSERT(H_v % H_k == 0);

    GGML_ASSERT(q->ne[0] == S_k && q->ne[1] == H_k && q->ne[2] == n_tokens && q->ne[3] == n_seqs);
    GGML_ASSERT(k->ne[0] == S_k && k->ne[1] == H_k && k->ne[2] == n_tokens && k->ne[3] == n_seqs);
    GGML_ASSERT(v->ne[0] == S_v && v->ne[1] == H_v && v->ne[2] == n_tokens && v->ne[3] == n_seqs);

    GGML_ASSERT(g->ne[0] == 1   || g->ne[0] == S_v);
    GGML_ASSERT(                   g->ne[1] == H_v && g->ne[2] == n_tokens && g->ne[3] == n_seqs);
    GGML_ASSERT(b->ne[0] == 1   && b->ne[1] == H_v && b->ne[2] == n_tokens && b->ne[3] == n_seqs);
    GGML_ASSERT(s->ne[0] == S_v && s->ne[1] == S_v && s->ne[2] == H_v      && s->ne[3] == n_seqs);

    // output carries the final state. state s is 4D [S_v, S_v, H_v, n_seqs].
    ggml_tensor * result = ggml_gated_delta_net_ext(ctx0, q, k, v, g, b, s, nullptr, nullptr, nullptr, nullptr, false);
    ggml_tensor * output = ggml_view_4d(ctx0, result,
            S_v, H_v, n_tokens, n_seqs,
            ggml_row_size(result->type, S_v),
            ggml_row_size(result->type, S_v * H_v),
            ggml_row_size(result->type, S_v * H_v * n_tokens), 0);

    ggml_tensor * new_state = ggml_view_4d(ctx0, result,
            S_v, S_v, H_v, n_seqs,
            ggml_row_size(result->type, S_v),
            ggml_row_size(result->type, S_v * S_v),
            ggml_row_size(result->type, S_v * S_v * H_v),
            ggml_row_size(result->type, S_v * H_v * n_tokens * n_seqs));

    return {output, new_state};
}

ggml_tensor * llm_build_delta_net_base::build_conv_state(
        llm_graph_input_rs * inp,
        ggml_tensor *        conv_states_all,
        ggml_tensor *        qkv_mixed,
        int64_t              conv_kernel_size,
        int64_t              conv_channels,
        int                  il,
        bool                 one_slot) {
    const int64_t n_seqs = ubatch.n_seqs;

    if (cparams.rs_replay) {
        return build_conv_state_replay(inp, conv_states_all, qkv_mixed, conv_kernel_size - 1, conv_channels, il);
    }

    ggml_tensor * conv_states = build_rs(inp, conv_states_all, hparams.n_embd_r(), n_seqs);
    cb(conv_states, "conv_states", il);

    conv_states = ggml_reshape_3d(ctx0, conv_states, conv_kernel_size - 1, conv_channels, n_seqs);
    cb(conv_states, "conv_states_reshaped", il);

    qkv_mixed = ggml_transpose(ctx0, qkv_mixed);
    cb(qkv_mixed, "qkv_mixed_transposed", il);

    ggml_tensor * conv_input = ggml_concat(ctx0, conv_states, qkv_mixed, 0);
    cb(conv_input, "conv_input", il);

    build_conv_state_store(inp, conv_states_all, conv_input, conv_kernel_size - 1, 0, one_slot);

    return conv_input;
}

// qkv selects one third of the shared convolution state row: Q, K or V.
ggml_tensor * llm_build_delta_net_base::build_kda_conv1d(
        llm_graph_input_rs * inp,
        ggml_tensor *        conv_states_all,
        ggml_tensor *        conv_states_seq,
        int64_t              qkv,
        ggml_tensor *        x_proj,
        ggml_tensor *        conv_w,
        int64_t              d_conv,
        int64_t              head_dim,
        int64_t              n_heads,
        int64_t              n_seq_tokens,
        int64_t              n_seqs,
        int                  il) {
    const int64_t d_inner         = head_dim * n_heads;
    const int64_t conv_state_size = (d_conv - 1) * d_inner;
    const int64_t n_embd_r_total  = 3 * conv_state_size;

    ggml_tensor * x_3d = ggml_reshape_3d(ctx0, x_proj, d_inner, n_seq_tokens, n_seqs);

    ggml_tensor * conv_x = nullptr;
    if (cparams.rs_replay) {
        // the row holds the q, k and v conv histories one after the other
        conv_x = build_conv_state_replay(inp, conv_states_all, x_3d, d_conv - 1, d_inner, il, conv_states_seq, qkv);
    } else {
        ggml_tensor * conv_state = ggml_view_3d(ctx0, conv_states_seq, d_conv - 1, d_inner, n_seqs,
            (d_conv - 1)   * ggml_element_size(conv_states_seq),
            n_embd_r_total * ggml_element_size(conv_states_seq),
            qkv * conv_state_size * ggml_element_size(conv_states_seq));

        conv_x = ggml_concat(ctx0, conv_state, ggml_transpose(ctx0, x_3d), 0);

        build_conv_state_store(inp, conv_states_all, conv_x, d_conv - 1,
            ggml_row_size(conv_states_all->type, qkv * conv_state_size));
    }

    ggml_tensor * conv_weight = ggml_reshape_2d(ctx0, conv_w, d_conv, d_inner);
    ggml_tensor * conv_out    = ggml_ssm_conv(ctx0, conv_x, conv_weight);
    conv_out = ggml_reshape_2d(ctx0, conv_out, d_inner, n_tokens);
    conv_out = ggml_silu(ctx0, conv_out);

    return ggml_reshape_4d(ctx0, conv_out, head_dim, n_heads, n_seq_tokens, n_seqs);
}

// [TAG_RECURRENT_REPLAY]
// rs_replay keeps one committed state per seq plus the inputs of the last ubatch when it is short enough to be rolled
// back (2 <= n_seq_tokens <= n_rs_seq + 1). The next ubatch first replays the pending tokens that seq_rm kept, commits
// the result and then runs its own tokens. Must match the rule in llama_memory_recurrent::find_slot.
// Every ubatch builds the same nodes, with or without pending tokens, so the allocation planned at reserve time
// stays valid and the scheduler never re-plans.
static bool rs_replay_keep(const llama_cparams & cparams, int64_t n_seq_tokens) {
    return n_seq_tokens >= 2 && n_seq_tokens <= (int64_t) cparams.n_rs_seq + 1;
}

ggml_tensor * llm_build_delta_net_base::build_conv_state_replay(
        llm_graph_input_rs * inp,
        ggml_tensor *        conv_states_all,
        ggml_tensor *        x,
        int64_t              n_conv,
        int64_t              channels,
        int                  il,
        ggml_tensor *        hist_rows,
        int64_t              blk) {
    const auto * mctx_cur = inp->mctx;

    const auto kv_head = mctx_cur->get_head();

    const int64_t n_hist       = n_conv + cparams.n_rs_seq + 1;
    const int64_t n_seqs       = ubatch.n_seqs;
    const int64_t n_seq_tokens = ubatch.n_seq_tokens;

    GGML_ASSERT(conv_states_all->ne[0] % (channels*n_hist) == 0);
    const int64_t n_blk = conv_states_all->ne[0] / (channels*n_hist);

    GGML_ASSERT(blk >= 0 && blk < n_blk);
    GGML_ASSERT(x->ne[0] == channels && x->ne[1] == n_seq_tokens && x->ne[2] == n_seqs);
    GGML_ASSERT(n_conv <= inp->n_conv);

    if (hist_rows == nullptr) {
        hist_rows = build_rs(inp, conv_states_all, conv_states_all->ne[0], n_seqs);
    }
    GGML_ASSERT(hist_rows->ne[0] == conv_states_all->ne[0] && hist_rows->ne[1] == n_seqs);

    // channels first: [window | pending], the histories of a row one after the other
    ggml_tensor * hist = nullptr;
    if (n_blk == 1) {
        hist = ggml_reshape_3d(ctx0, hist_rows, channels, n_hist, n_seqs);
    } else {
        hist = ggml_reshape_4d(ctx0, hist_rows, channels, n_hist, n_blk, n_seqs);
        hist = ggml_view_3d(ctx0, hist, channels, n_hist, n_seqs, hist->nb[1], hist->nb[3], blk*hist->nb[2]);
    }
    cb(hist, "conv_hist", il);

    ggml_tensor * win_cols = n_conv == inp->rep_cols_r->ne[0] ? inp->rep_cols_r : inp->rep_cols_p;
    GGML_ASSERT(win_cols && win_cols->ne[0] == n_conv);

    // [channels, n_conv + n_seq_tokens]: the window after the kept pending tokens, then the new tokens
    // (built channels first, a transposed concat is much slower than a concat and a transpose)
    ggml_tensor * cols = ggml_concat(ctx0, ggml_get_rows(ctx0, hist, win_cols), x, 1);

    ggml_tensor * conv_input = ggml_cont(ctx0, ggml_transpose(ctx0, cols));
    cb(conv_input, "conv_input", il);

    // keep: the new tokens stay pending behind the committed window, else commit the last n_conv columns
    const int64_t n_dst = rs_replay_keep(cparams, n_seq_tokens) ? n_conv + n_seq_tokens : n_conv;

    ggml_tensor * tail = ggml_view_3d(ctx0, cols, channels, n_dst, n_seqs, cols->nb[1], cols->nb[2],
            (n_conv + n_seq_tokens - n_dst)*cols->nb[1]);
    // the rows as [channels, n_blk*n_hist, cells], so that the view of the ubatch cells keeps their strides (-sm tensor)
    ggml_tensor * hist_all = ggml_reshape_3d(ctx0, conv_states_all, channels, n_blk*n_hist, conv_states_all->ne[1]);
    ggml_tensor * hist_dst = ggml_view_3d(ctx0, hist_all, channels, n_dst, n_seqs, hist_all->nb[1], hist_all->nb[2],
            kv_head*hist_all->nb[2] + blk*n_hist*hist_all->nb[1]);
    ggml_build_forward_expand(gf, ggml_cpy(ctx0, tail, hist_dst));

    return conv_input;
}

ggml_tensor * llm_build_delta_net_base::build_recurrent_attn_replay(
        llm_graph_input_rs * inp,
        ggml_tensor *        ssm_states_all,
        ggml_tensor *        q,
        ggml_tensor *        k,
        ggml_tensor *        v,
        ggml_tensor *        g,
        ggml_tensor *        b,
        ggml_tensor *        s,
        int                  il) {
    const auto * mctx_cur = inp->mctx;

    const auto kv_head = mctx_cur->get_head();

    const int64_t n_pend       = cparams.n_rs_seq + 1;
    const int64_t n_seqs       = ubatch.n_seqs;
    const int64_t n_seq_tokens = ubatch.n_seq_tokens;

    const int64_t S_k = k->ne[0];
    const int64_t H_k = k->ne[1];
    const int64_t S_v = v->ne[0];
    const int64_t H_v = v->ne[1];
    const int64_t g0  = g->ne[0];

    const size_t row_size = ggml_row_size(ssm_states_all->type, hparams.n_embd_s());

    // the pending inputs of the cells: k [S_k, H_k, n_pend], v [S_v, H_v, n_pend], gb [g0, H_v, 2*n_pend] (the gates,
    // then the betas). The views of the ubatch cells keep the strides of these 4D views, so that -sm tensor can split
    // them by heads
    ggml_tensor * spk  = mctx_cur->get_spk_l(il);
    ggml_tensor * spv  = mctx_cur->get_spv_l(il);
    ggml_tensor * spgb = mctx_cur->get_spgb_l(il);

    ggml_tensor * ck  = ggml_reshape_4d(ctx0, spk,  S_k, H_k,   n_pend, spk->ne[1]);
    ggml_tensor * cv  = ggml_reshape_4d(ctx0, spv,  S_v, H_v,   n_pend, spv->ne[1]);
    ggml_tensor * cgb = ggml_reshape_4d(ctx0, spgb, g0,  H_v, 2*n_pend, spgb->ne[1]);

    const auto gather = [&](ggml_tensor * rows, ggml_tensor * c) {
        return ggml_reshape_4d(ctx0, build_rs(inp, rows, rows->ne[0], n_seqs), c->ne[0], c->ne[1], c->ne[2], n_seqs);
    };

    ggml_tensor * pk  = gather(spk,  ck);
    ggml_tensor * pv  = gather(spv,  cv);
    ggml_tensor * pgb = gather(spgb, cgb);

    const bool keep = rs_replay_keep(cparams, n_seq_tokens);

    ggml_tensor * state_dst = ggml_view_2d(ctx0, ssm_states_all, hparams.n_embd_s(), n_seqs, ssm_states_all->nb[1], kv_head*row_size);

    // store the inputs of the new tokens as pending; only used when keep, a longer ubatch stores its first n_pend tokens
    const auto store_inputs = [&]() {
        const int64_t n_st = std::min(n_seq_tokens, n_pend);

        const auto store = [&](ggml_tensor * x, ggml_tensor * c, int64_t t0) {
            ggml_tensor * x_st = ggml_view_4d(ctx0, x, x->ne[0], x->ne[1], n_st, n_seqs, x->nb[1], x->nb[2], x->nb[3], 0);
            ggml_tensor * dst  = ggml_view_4d(ctx0, c, x->ne[0], x->ne[1], n_st, n_seqs, c->nb[1], c->nb[2], c->nb[3],
                    kv_head*c->nb[3] + t0*c->nb[2]);
            ggml_build_forward_expand(gf, ggml_cpy(ctx0, x_st, dst));
        };

        store(k, ck,  0);
        store(v, cv,  0);
        store(g, cgb, 0);
        store(b, cgb, n_pend);
    };

    // the gdn op replays the kept pending tokens, then runs the new tokens
    ggml_tensor * result = ggml_gated_delta_net_ext(ctx0, q, k, v, g, b, s, pk, pv, pgb, inp->rep_n, keep);

    ggml_tensor * output = ggml_view_4d(ctx0, result, S_v, H_v, n_seq_tokens, n_seqs,
            ggml_row_size(result->type, S_v),
            ggml_row_size(result->type, S_v*H_v),
            ggml_row_size(result->type, S_v*H_v*n_seq_tokens), 0);
    cb(output, "attn_output", il);

    // keep: the state after the replay, else the final state
    ggml_tensor * new_state = ggml_view_2d(ctx0, result, hparams.n_embd_s(), n_seqs,
            ggml_row_size(result->type, hparams.n_embd_s()),
            ggml_row_size(result->type, S_v*H_v*n_seq_tokens*n_seqs));
    ggml_build_forward_expand(gf, ggml_cpy(ctx0, new_state, state_dst));

    store_inputs();

    return output;
}

ggml_tensor * llm_build_delta_net_base::build_recurrent_attn(
        llm_graph_input_rs * inp,
        ggml_tensor *        ssm_states_all,
        ggml_tensor *        q,
        ggml_tensor *        k,
        ggml_tensor *        v,
        ggml_tensor *        g,
        ggml_tensor *        b,
        ggml_tensor *        s,
        int                  il,
        bool                 one_slot) {
    if (cparams.rs_replay) {
        return build_recurrent_attn_replay(inp, ssm_states_all, q, k, v, g, b, s, il);
    }

    const auto * mctx_cur   = inp->mctx;
    const auto   kv_head    = mctx_cur->get_head();
    const uint32_t mem_size = mctx_cur->get_size();

    const int64_t S_v          = s->ne[0];
    const int64_t H_v          = s->ne[2];
    const int64_t n_seqs       = s->ne[3];
    const int64_t n_seq_tokens = q->ne[2];

    const bool keep = cparams.n_rs_seq > 0 && !one_slot;

    if (!keep) {
        auto attn_out = build_delta_net(q, k, v, g, b, s);
        ggml_tensor * output    = attn_out.first;
        ggml_tensor * new_state = attn_out.second;
        cb(output, "attn_output", il);
        cb(new_state, "new_state", il);

        ggml_build_forward_expand(gf,
                ggml_cpy(ctx0, new_state,
                    ggml_view_2d(ctx0, ssm_states_all, hparams.n_embd_s(), n_seqs, ssm_states_all->nb[1],
                        kv_head * hparams.n_embd_s() * ggml_element_size(ssm_states_all))));

        return output;
    }

    const int64_t D = S_v * S_v * H_v;
    const int64_t K = cparams.n_rs_seq + 1;

    // state s is 4D [S_v, S_v, H_v, n_seqs]; K snapshot slots are written into the output.
    // the deprecated op on purpose: ggml_gated_delta_net_ext() has no snapshot slots
#if defined(__GNUC__)
    #pragma GCC diagnostic push
    #pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#elif defined(_MSC_VER)
    #pragma warning(push)
    #pragma warning(disable: 4996)
#endif
    ggml_tensor * gdn_out = ggml_gated_delta_net(ctx0, q, k, v, g, b, s, K);
#if defined(__GNUC__)
    #pragma GCC diagnostic pop
#elif defined(_MSC_VER)
    #pragma warning(pop)
#endif
    const int64_t attn_score_elems    = S_v * H_v * n_seq_tokens * n_seqs;
    const int64_t state_size_per_snap = S_v * S_v * H_v * n_seqs;

    ggml_tensor * output = ggml_view_4d(ctx0, gdn_out,
        S_v, H_v, n_seq_tokens, n_seqs,
        ggml_row_size(gdn_out->type, S_v),
        ggml_row_size(gdn_out->type, S_v * H_v),
        ggml_row_size(gdn_out->type, S_v * H_v * n_seq_tokens),
        0);
    cb(output, "attn_output", il);

    const size_t row_size = hparams.n_embd_s() * ggml_element_size(ssm_states_all);

    // op writes the last min(n_seq_tokens, K) snapshots; trailing slots are left unwritten
    const int64_t n_written = std::min<int64_t>(n_seq_tokens, K);

    // write the produced snapshots into the recurrent cache (snapshot slot i -> rollback group i)
    ggml_tensor * src = ggml_view_3d(ctx0, gdn_out,
        D, n_seqs, n_written,
        ggml_row_size(gdn_out->type, D),
        ggml_row_size(gdn_out->type, state_size_per_snap),
        ggml_row_size(gdn_out->type, attn_score_elems));

    ggml_tensor * dst = ggml_view_3d(ctx0, ssm_states_all,
        D, n_seqs, n_written,
        ssm_states_all->nb[1],
        (size_t) mem_size * row_size,
        (size_t) kv_head * row_size);

    ggml_build_forward_expand(gf, ggml_cpy(ctx0, src, dst));

    return output;
}

#ifdef GGML_HIP_GFX1103_FAST
ggml_backend_dev_t llm_build_delta_net_base::q35moe_rocm_dev_check(
        const llama_cparams & cparams, const llama_model & model, const llama_adapter_loras * loras,
        const int il, const bool reject_rs, const char ** why) {
    const char * reason = nullptr;
    if (cparams.cb_eval) {
        reason = "an eval callback is set";
    } else if (cparams.optimizer_graph) {
        reason = "the graph is for training";
    } else if (!loras->empty()) {
        reason = "a LoRA adapter is in use";
    } else if (model.devices.size() != 1 || model.devices.front().is_meta) {
        reason = "the model is not on one plain device";
    } else if (model.has_tensor_overrides()) {
        reason = "tensor overrides are set (-ot, --cpu-moe)";
    } else if (model.split_mode() != LLAMA_SPLIT_MODE_NONE && model.split_mode() != LLAMA_SPLIT_MODE_LAYER) {
        reason = "the split mode is not none or layer";
    } else if (std::strcmp(ggml_backend_reg_name(ggml_backend_dev_backend_reg(model.devices.front().dev)), "ROCm") != 0) {
        reason = "the device is not a ROCm device";
    } else if (reject_rs && cparams.n_rs_seq != 0) {
        reason = "n_rs_seq > 0 (state rollback for speculative decoding)";
    } else if (model.dev_layer(il) != model.devices.front().dev) {
        reason = "the block is not on the device";
    } else {
        return model.devices.front().dev;
    }
    if (why != nullptr) {
        *why = reason;
    }
    return nullptr;
}

ggml_backend_dev_t llm_build_delta_net_base::q35moe_rocm_dev_for(const int il, const bool reject_rs, const char ** why) const {
    return q35moe_rocm_dev_check(cparams, model, loras, il, reject_rs, why);
}

void llm_build_delta_net_base::q35moe_log_off_once(const char * arch_tag, const char * switches, const char * why) {
    static std::mutex mutex;
    static std::vector<std::tuple<const char *, const char *, const char *>> seen;
    std::lock_guard<std::mutex> lock(mutex);
    for (const auto & s : seen) {
        if (std::get<0>(s) == arch_tag && std::get<1>(s) == switches && std::get<2>(s) == why) {
            return;
        }
    }
    seen.emplace_back(arch_tag, switches, why);
    LLAMA_LOG_WARN("%s: no effect of %s: %s\n", arch_tag, switches, why);
}

bool llm_build_delta_net_base::build_q35moe_mvshare(
        ggml_tensor * const * w,
        const ggml_tensor * const * w_s,
        const int n_w,
        ggml_tensor * cur,
        const int il,
        ggml_tensor ** out,
        const char * arch_tag,
        const char * cb_name_1) {
    const int64_t n_t = cur->ne[1];
    const bool is_one = (n_t == 1);
    if (is_one) {
        if (!ggml_q35moe_mvshare_enabled()) {
            return false;
        }
    } else if (!ggml_q35moe_mvsharen_enabled() || n_t < 2 || n_t > ggml_q35moe_mvsharen_ncols()) {
        return false;
    }
    const char * why = nullptr;
    const auto dev = q35moe_rocm_dev_for(il, false, &why);
    if (!dev) {
        if (!is_one) {
            q35moe_log_off_once(arch_tag, "qwen35moe.mvsharen", why);
        }
        return false;
    }
    for (int j = 0; j < n_w; ++j) {
        if (!w[j] || (w_s && w_s[j]) || (hdmd && hdmd->rot.count(w[j])) ||
                prec_policy.prec_src1.count(w[j]) || prec_policy.prec_acc.count(w[j])) {
            return false;
        }
    }
    ggml_tensor * ws[ggml_q35moe_mvsharen_max] = {};
    if (n_w < 1 || n_w > ggml_q35moe_mvsharen_max) {
        return false;
    }
    std::copy(w, w + n_w, ws);
    ggml_context_ptr probe{ggml_init({2*ggml_tensor_overhead(), nullptr, true})};
    ggml_tensor * candidate = is_one
        ? ggml_qwen35_try_mvshare(probe.get(), ws, n_w, cur)
        : ggml_q35moe_try_mvsharen(probe.get(), ws, n_w, cur);
    if (!candidate || !ggml_backend_dev_supports_op(dev, candidate)) {
        return false;
    }
    ggml_tensor * shared = is_one
        ? ggml_qwen35_try_mvshare(ctx0, ws, n_w, cur)
        : ggml_q35moe_try_mvsharen(ctx0, ws, n_w, cur);
    cb(shared, is_one ? cb_name_1 : "mvsharen", il);
    size_t offs = 0;
    for (int j = 0; j < n_w; ++j) {
        const int64_t n_rows = w[j]->ne[1];
        out[j] = ggml_view_2d(ctx0, shared, n_rows, n_t, n_rows*sizeof(float), offs);
        offs += n_rows*n_t*sizeof(float);
    }
    return true;
}

void llm_build_delta_net_base::build_q35moe_rs_replay_settle(
        llm_graph_input_rs * inp,
        const int il) {
    const auto * mctx_cur = inp->mctx;

    ggml_tensor * ssm_states_all = mctx_cur->get_s_l(il);
    ggml_tensor * pend           = mctx_cur->get_rp_l(il);
    GGML_ASSERT(pend != nullptr && inp->rs_rep_main != nullptr);

    // the replay reads the pend rows before the move below writes them
    ggml_tensor * settle = ggml_q35moe_try_gdnm(ctx0, ssm_states_all, pend, inp->s_copy_main, inp->rs_rep_main, mctx_cur->get_size());
    GGML_ASSERT(settle != nullptr);
    cb(settle, "rs_replay_settle", il);
    ggml_build_forward_expand(gf, settle);

    // [TAG_RECURRENT_ROLLBACK_MOVE] the extra states keep their kept tokens: their pend rows move with them, s_copy() gives their source rows
    const int64_t n_rs   = mctx_cur->get_n_rs();
    const int64_t n_seqs = ubatch.n_seqs;
    if (n_rs > n_seqs) {
        ggml_tensor * extra_copy = ggml_view_1d(ctx0, inp->s_copy, n_rs - n_seqs, n_seqs*inp->s_copy->nb[0]);
        ggml_build_forward_expand(gf,
            ggml_cpy(ctx0,
                ggml_get_rows(ctx0, pend, extra_copy),
                ggml_view_2d(ctx0, pend, pend->ne[0], n_rs - n_seqs, pend->nb[1], (mctx_cur->get_head() + n_seqs)*pend->nb[1])));
    }
}

ggml_tensor * llm_build_delta_net_base::build_q35moe_convpf(
        llm_graph_input_rs * inp,
        ggml_tensor * conv_states_all,
        ggml_tensor * qkv_mixed,
        ggml_tensor * conv_kernel,
        const int64_t conv_channels,
        const int64_t head_k_dim,
        const int64_t num_k_heads,
        const float   eps_norm,
        const bool    gdnpf,
        const int     il,
        const char *  arch_tag,
        bool &        did_l2) {
    did_l2 = false;
    if (cparams.rs_replay || !ggml_q35moe_convpf_enabled()) {
        return nullptr;
    }
    const auto *  mctx_cur         = inp->mctx;
    const int64_t n_seqs           = ubatch.n_seqs;
    const int64_t n_seq_tokens     = ubatch.n_seq_tokens;
    const int64_t conv_kernel_size = conv_kernel->ne[0];

    // a reason that holds for the whole context goes to the log once; the shape of the batch does not
    // qwen35moe.convpfrs: also with rollback snapshots, the store below then writes the windows of all slots
    const char * why = nullptr;
    const auto dev_pf = q35moe_rocm_dev_for(il, !ggml_q35moe_convpfrs_enabled(), &why);
    if (dev_pf && (conv_kernel_size != ggml_qwen35_convpf_n_conv || qkv_mixed->ne[0] != conv_channels)) {
        why = "the conv kernel size or the channel count";
    }
    // slots that build_conv_state_store() writes; all their windows must lie in qkv_mixed
    const int64_t n_slots = gdnpf ? 1 : std::min<int64_t>(n_seq_tokens, (int64_t) cparams.n_rs_seq + 1);
    if (why) {
        q35moe_log_off_once(arch_tag, "qwen35moe.convpf", why);
        return nullptr;
    }
    if (n_seqs != 1 || n_seq_tokens < ggml_qwen35_convpf_min_n_tokens || n_seq_tokens < n_slots + conv_kernel_size - 1) {
        return nullptr;
    }

    ggml_context_ptr probe{ggml_init({3*ggml_tensor_overhead(), nullptr, true})};
    ggml_tensor * past = ggml_new_tensor_2d(probe.get(), GGML_TYPE_F32, conv_kernel_size - 1, conv_channels);
    auto * candidate = ggml_qwen35_try_convpf(probe.get(), qkv_mixed, past, conv_kernel);
    if (!candidate || !ggml_backend_dev_supports_op(dev_pf, candidate)) {
        return nullptr;
    }

    ggml_tensor * conv_states = build_rs(inp, conv_states_all, hparams.n_embd_r(), n_seqs);
    cb(conv_states, "conv_states", il);

    conv_states = ggml_reshape_2d(ctx0, conv_states, conv_kernel_size - 1, conv_channels);

    // qwen35moe.convl2: the op also runs the L2 norms of q and k
    ggml_tensor * conv_l2 = head_k_dim == ggml_qwen35_head_dim ?
        ggml_qwen35_try_convpf_l2(ctx0, qkv_mixed, conv_states, conv_kernel, 2*head_k_dim*num_k_heads, eps_norm/(float) head_k_dim,
                1.0f/sqrtf((float) head_k_dim), ggml_qwen35_convl2_model_qwen35moe) : nullptr;
    ggml_tensor * conv_output_silu = conv_l2 ? conv_l2 : ggml_qwen35_try_convpf(ctx0, qkv_mixed, conv_states, conv_kernel);
    GGML_ASSERT(conv_output_silu != nullptr);
    // the op reads the old state, so it goes into the graph before the store of the new state
    ggml_build_forward_expand(gf, conv_output_silu);
    did_l2 = (conv_l2 != nullptr);

    // new state: the last tokens of qkv_mixed, the same values as the tail of the concat tensor
    // slot s is the state of s tokens before the end, its row is s*size + head as in build_conv_state_store()
    for (int64_t slot = 0; slot < n_slots; ++slot) {
        ggml_tensor * last = ggml_view_3d(ctx0, qkv_mixed, conv_channels, conv_kernel_size - 1, n_seqs,
                qkv_mixed->nb[1], qkv_mixed->nb[2], (n_seq_tokens - slot - (conv_kernel_size - 1))*qkv_mixed->nb[1]);
        ggml_tensor * cell = ggml_view_2d(ctx0, conv_states_all, (conv_kernel_size - 1)*conv_channels, n_seqs,
                conv_states_all->nb[1], (slot*mctx_cur->get_size() + mctx_cur->get_head())*conv_states_all->nb[1]);
        ggml_build_forward_expand(gf, ggml_cpy(ctx0, ggml_transpose(ctx0, last), cell));
    }
    return conv_output_silu;
}

// Shared one-token GDN decode builder (qwen35moe.mvshare, ba1, prep1, gdn1, post1, rs1, decq8).
ggml_tensor * llm_build_delta_net_base::build_q35moe_gdn_one(
        llm_graph_input_rs * inp,
        ggml_tensor * cur,
        const int il,
        const q35moe_gdn_hooks & hooks) {
    const auto * mctx_cur = inp->mctx;
    const auto & layer    = model.layers[il];

    if (cparams.rs_replay || (!ggml_q35moe_mvshare_enabled() && !(hooks.has_ba_f32 && ggml_q35moe_ba1_enabled()) &&
            !ggml_q35moe_prep1_enabled() && !ggml_q35moe_gdn1_enabled() && !ggml_q35moe_post1_enabled())) {
        return nullptr;
    }
    // a reason that holds for the whole context goes to the log once; the shape of the batch does not
    // qwen35moe.rs1: also with rollback snapshots, one token reads the row that the memory names and writes slot 0
    const char * why = nullptr;
    const auto dev = q35moe_rocm_dev_for(il, !ggml_q35moe_rs1_enabled(), &why);

    const int64_t d_inner       = hparams.ssm_d_inner;
    const int64_t head_k_dim    = hparams.ssm_d_state;
    const int64_t num_k_heads   = hparams.ssm_n_group;
    const int64_t num_v_heads   = hparams.ssm_dt_rank;
    const int64_t head_v_dim    = hooks.head_v_dim;
    const int64_t key_dim       = head_k_dim * num_k_heads;
    const int64_t conv_channels = 2 * key_dim + head_v_dim * num_v_heads;

    // the kernels replay the stock kernels of this head size only
    if (dev && (head_k_dim != ggml_qwen35_head_dim || head_v_dim != head_k_dim || d_inner != head_v_dim * num_v_heads)) {
        why = "the head size of the recurrent blocks";
    }
    if (why) {
        q35moe_log_off_once(hooks.arch_tag, hooks.has_ba_f32 ? "qwen35moe.mvshare, ba1, prep1, gdn1, post1" : "qwen35moe.mvshare, prep1, gdn1, post1", why);
        return nullptr;
    }
    // PREP1 and GDN1 write the state cache, the backend takes them only with the cache in its memory
    if (!cparams.offload_kqv && (ggml_q35moe_prep1_enabled() || ggml_q35moe_gdn1_enabled())) {
        q35moe_log_off_once(hooks.arch_tag, "qwen35moe.prep1, gdn1", "the recurrent state is not in device memory (--no-kv-offload)");
    }
    if (ubatch.n_seq_tokens != 1 || ubatch.n_seqs != 1 || mctx_cur->get_n_rs() != 1) {
        return nullptr;
    }

    const size_t fs = sizeof(float);
    auto usable = [&](const ggml_tensor * candidate) {
        return candidate && ggml_backend_dev_supports_op(dev, candidate);
    };
    // the zero state of build_rs(); the fused ops read the state row of the sequence from the cache
    auto clear_zero_state = [&](ggml_tensor * states) {
        const int32_t rs_zero = mctx_cur->get_rs_z();
        ggml_tensor * state_zero = ggml_view_1d(ctx0, states, states->ne[0]*(rs_zero >= 0), rs_zero*states->nb[1]*(rs_zero >= 0));
        ggml_build_forward_expand(gf, ggml_fill_inplace(ctx0, state_zero, 0.0f));
    };
    auto cell_of = [&](ggml_context * ctx, ggml_tensor * states) {
        return ggml_view_2d(ctx, states, states->ne[0], 1, states->nb[1], mctx_cur->get_head()*states->nb[1]);
    };

    ggml_tensor * qkv_mixed = nullptr;
    ggml_tensor * z         = nullptr;
    ggml_tensor * beta      = nullptr;
    ggml_tensor * alpha     = nullptr;
    hooks.project(cur, il, 1, dev, true, qkv_mixed, z, beta, alpha);
    cb(beta, "beta", il);
    cb(alpha, "alpha", il);

    ggml_tensor * conv_states_all = mctx_cur->get_r_l(il);
    ggml_tensor * ssm_states_all  = mctx_cur->get_s_l(il);
    ggml_tensor * conv_kernel     = layer.ssm_conv1d;
    const float   eps_norm        = hparams.f_norm_rms_eps;

    ggml_tensor * gate   = nullptr;
    ggml_tensor * q_conv = nullptr;
    ggml_tensor * k_conv = nullptr;
    ggml_tensor * v_conv = nullptr;

    // conv, SiLU, L2 norm, beta and gate in one op, which also updates the conv state
    if (ggml_q35moe_prep1_enabled() && conv_channels == qkv_mixed->ne[0]) {
        auto make = [&](ggml_context * ctx) {
            return ggml_qwen35_try_prep1(ctx, qkv_mixed, beta, alpha, conv_kernel, layer.ssm_dt, layer.ssm_a,
                    conv_states_all, inp->s_copy_main, cell_of(ctx, conv_states_all),
                    2*key_dim, eps_norm/(float) head_k_dim, 1.0f/sqrtf((float) head_k_dim));
        };
        ggml_context_ptr probe{ggml_init({3*ggml_tensor_overhead(), nullptr, true})};
        if (usable(make(probe.get()))) {
            clear_zero_state(conv_states_all);
            ggml_tensor * prep = make(ctx0);
            cb(prep, "linear_attn_prep", il);

            q_conv = ggml_view_4d(ctx0, prep, head_k_dim, num_k_heads, 1, 1, head_k_dim*fs, key_dim*fs, key_dim*fs, 0);
            k_conv = ggml_view_4d(ctx0, prep, head_k_dim, num_k_heads, 1, 1, head_k_dim*fs, key_dim*fs, key_dim*fs, key_dim*fs);
            v_conv = ggml_view_4d(ctx0, prep, head_v_dim, num_v_heads, 1, 1, head_v_dim*fs, d_inner*fs, d_inner*fs, 2*key_dim*fs);
            beta   = ggml_view_4d(ctx0, prep, 1, num_v_heads, 1, 1, fs, num_v_heads*fs, num_v_heads*fs, conv_channels*fs);
            gate   = ggml_view_4d(ctx0, prep, 1, num_v_heads, 1, 1, fs, num_v_heads*fs, num_v_heads*fs, (conv_channels + num_v_heads)*fs);
        }
    }

    // with the fused delta net the state stays in the cache: no copy of it here
    const bool gdn_one = ggml_q35moe_gdn1_enabled();

    ggml_tensor * state = nullptr;
    if (!q_conv) {
        beta = ggml_sigmoid(ctx0, beta);
        cb(beta, "beta_sigmoid", il);

        ggml_tensor * alpha_biased   = ggml_add(ctx0, alpha, layer.ssm_dt);
        ggml_tensor * alpha_softplus = ggml_softplus(ctx0, alpha_biased);
        cb(alpha_softplus, "a_softplus", il);

        gate = ggml_mul(ctx0, alpha_softplus, layer.ssm_a);  // -A_log.exp() * softplus
        cb(gate, "gate", il);
        gate = ggml_reshape_4d(ctx0, gate, 1, num_v_heads, 1, 1);

        ggml_tensor * conv_input = hooks.make_conv_state(inp, conv_states_all, qkv_mixed, conv_kernel->ne[0], conv_channels, il);

        if (!gdn_one) {
            state = build_rs(inp, ssm_states_all, hparams.n_embd_s(), 1);
            state = ggml_reshape_4d(ctx0, state, head_v_dim, head_v_dim, num_v_heads, 1);
            cb(state, "state_predelta", il);
        }

        ggml_tensor * conv_output_proper = ggml_ssm_conv(ctx0, conv_input, conv_kernel);
        cb(conv_output_proper, "conv_output_raw", il);

        ggml_tensor * conv_output_silu = ggml_silu(ctx0, conv_output_proper);
        cb(conv_output_silu, "conv_output_silu", il);

        const int64_t nb1_qkv = ggml_row_size(conv_output_silu->type, conv_channels);
        q_conv = ggml_view_4d(ctx0, conv_output_silu, head_k_dim, num_k_heads, 1, 1, head_k_dim*fs, nb1_qkv, nb1_qkv, 0);
        k_conv = ggml_view_4d(ctx0, conv_output_silu, head_k_dim, num_k_heads, 1, 1, head_k_dim*fs, nb1_qkv, nb1_qkv, key_dim*fs);
        v_conv = ggml_view_4d(ctx0, conv_output_silu, head_v_dim, num_v_heads, 1, 1, head_v_dim*fs, nb1_qkv, nb1_qkv, 2*key_dim*fs);
        cb(q_conv, "q_conv", il);
        cb(k_conv, "k_conv", il);
        cb(v_conv, "v_conv", il);

        q_conv = build_gdn_l2_norm(ctx0, q_conv, eps_norm);
        k_conv = build_gdn_l2_norm(ctx0, k_conv, eps_norm);
    }

    cb(q_conv, "q_conv_predelta", il);
    cb(k_conv, "k_conv_predelta", il);
    cb(v_conv, "v_conv_predelta", il);

    ggml_tensor * output = nullptr;
    if (gdn_one) {
        auto make = [&](ggml_context * ctx) {
            return ggml_qwen35_try_gdn1(ctx, q_conv, k_conv, v_conv, gate, beta, ssm_states_all, inp->s_copy_main, cell_of(ctx, ssm_states_all));
        };
        ggml_context_ptr probe{ggml_init({3*ggml_tensor_overhead(), nullptr, true})};
        if (usable(make(probe.get()))) {
            clear_zero_state(ssm_states_all);
            output = make(ctx0);
            cb(output, "attn_output", il);
        }
    }
    if (!output) {
        if (!state) {
            state = build_rs(inp, ssm_states_all, hparams.n_embd_s(), 1);
            state = ggml_reshape_4d(ctx0, state, head_v_dim, head_v_dim, num_v_heads, 1);
            cb(state, "state_predelta", il);
        }
        output = build_recurrent_attn(inp, ssm_states_all, q_conv, k_conv, v_conv, gate, beta, state, il);
    }

    ggml_tensor * z_2d = ggml_is_contiguous(z)
        ? ggml_reshape_4d(ctx0, z, head_v_dim, num_v_heads, 1, 1)
        : ggml_view_4d(ctx0, z, head_v_dim, num_v_heads, 1, 1, head_v_dim*fs, z->nb[1], z->nb[1], 0);

    ggml_tensor * attn_out_norm = nullptr;
    if (ggml_q35moe_post1_enabled()) {
        ggml_context_ptr probe{ggml_init({2*ggml_tensor_overhead(), nullptr, true})};
        if (usable(ggml_qwen35_try_post1_ex(probe.get(), output, layer.ssm_norm, z_2d, eps_norm, hooks.gate_sigmoid))) {
            attn_out_norm = ggml_qwen35_try_post1_ex(ctx0, output, layer.ssm_norm, z_2d, eps_norm, hooks.gate_sigmoid);
        }
    }
    if (!attn_out_norm) {
        attn_out_norm = hooks.norm_gated(output, layer.ssm_norm, z_2d, il);
    } else if (ggml_kperf_on(GGML_KPERF_QWEN35MOE_DECQ8) && attn_out_norm->op == GGML_OP_CUSTOM && n_tokens >= 1 && n_tokens <= 8) {
        const char * mark_why = nullptr;
        if (q35moe_rocm_dev_for(il, false, &mark_why)) {
            ggml_q35moe_fuse_mark(attn_out_norm);
        } else {
            q35moe_log_off_once(hooks.arch_tag, "qwen35moe.decq8", mark_why);
        }
    }

    ggml_tensor * final_output = ggml_reshape_2d(ctx0, attn_out_norm, head_v_dim * num_v_heads, 1);
    cur = build_lora_mm(layer.ssm_out, final_output, layer.ssm_out_s);
    cb(cur, "linear_attn_out", il);
    return cur;
}

// Shared few-token GDN verify builder (qwen35moe.prepn, gdnn, gdn_replay, postn, gdn8, decq8).
ggml_tensor * llm_build_delta_net_base::build_q35moe_gdn_few(
        llm_graph_input_rs * inp,
        ggml_tensor * cur,
        const int il,
        const q35moe_gdn_hooks & hooks) {
    const auto * mctx_cur = inp->mctx;
    const auto & layer    = model.layers[il];

    // qwen35moe.gdn_replay: the memory keeps this ubatch in replay form, so the delta net must be the replay op
    const bool replay_ub = mctx_cur->gdn_replay() && mctx_cur->rs_replay_ubatch(ubatch);

    if (cparams.rs_replay || (!replay_ub && !ggml_q35moe_prepn_enabled() && !ggml_q35moe_gdnn_enabled() && !ggml_q35moe_postn_enabled())) {
        return nullptr;
    }
    // a reason that holds for the whole context goes to the log once; the shape of the batch does not
    const char * why = nullptr;
    auto dev = q35moe_rocm_dev_for(il, false, &why);
    // the other fused parts of the block; with a LoRA adapter a replay ubatch takes the stock nodes for them (the replay op reads no weight,
    // the context checked the conditions of the whole context when it turned the replay form on)
    bool parts = true;
    if (replay_ub && why) {
        q35moe_log_off_once(hooks.arch_tag, "qwen35moe.prepn, gdnn, postn", why);
        why   = nullptr;
        parts = false;
        dev   = model.devices.front().dev;
    }

    const int64_t d_inner       = hparams.ssm_d_inner;
    const int64_t head_k_dim    = hparams.ssm_d_state;
    const int64_t num_k_heads   = hparams.ssm_n_group;
    const int64_t num_v_heads   = hparams.ssm_dt_rank;
    const int64_t head_v_dim    = hooks.head_v_dim;
    const int64_t key_dim       = head_k_dim * num_k_heads;
    const int64_t conv_channels = 2 * key_dim + head_v_dim * num_v_heads;
    const int64_t n_t           = ubatch.n_seq_tokens;

    // the kernels replay the stock kernels of this head size only
    if (dev && (head_k_dim != ggml_qwen35_head_dim || head_v_dim != head_k_dim || d_inner != head_v_dim * num_v_heads)) {
        why = "the head size of the recurrent blocks";
    }
    if (dev && !why && cparams.n_rs_seq == 0) {
        why = "the context keeps no rollback snapshots (n_rs_seq is 0)";
    }
    if (why) {
        q35moe_log_off_once(hooks.arch_tag, "qwen35moe.prepn, gdnn, postn", why);
        return nullptr;
    }
    // PREPN and GDNN write the state cache, the backend takes them only with the cache in its memory
    if (!cparams.offload_kqv && (ggml_q35moe_prepn_enabled() || ggml_q35moe_gdnn_enabled())) {
        q35moe_log_off_once(hooks.arch_tag, "qwen35moe.prepn, gdnn", "the recurrent state is not in device memory (--no-kv-offload)");
    }
    // up to n_rs_seq + 1 tokens every token writes a slot and the stock delta net is the plain kernel
    // 2 to ggml_q35moe_gdn_few_max() tokens are checked against the stock graph; rs_replay_ubatch() takes the same limit
    if (n_t < 2 || n_t > (int64_t) cparams.n_rs_seq + 1 || n_t > ggml_q35moe_gdn_few_max() || ubatch.n_seqs != 1 ||
            mctx_cur->get_n_rs() != 1) {
        GGML_ASSERT(!replay_ub);
        return nullptr;
    }

    const size_t fs = sizeof(float);
    auto usable = [&](const ggml_tensor * candidate) {
        return candidate && ggml_backend_dev_supports_op(dev, candidate);
    };
    auto clear_zero_state = [&](ggml_tensor * states) {
        const int32_t rs_zero = mctx_cur->get_rs_z();
        ggml_tensor * state_zero = ggml_view_1d(ctx0, states, states->ne[0]*(rs_zero >= 0), rs_zero*states->nb[1]*(rs_zero >= 0));
        ggml_build_forward_expand(gf, ggml_fill_inplace(ctx0, state_zero, 0.0f));
    };
    // slot 0 of the cell of the sequence
    auto cell_of = [&](ggml_context * ctx, ggml_tensor * states) {
        return ggml_view_2d(ctx, states, states->ne[0], 1, states->nb[1], mctx_cur->get_head()*states->nb[1]);
    };

    ggml_tensor * qkv_mixed = nullptr;
    ggml_tensor * z         = nullptr;
    ggml_tensor * beta      = nullptr;
    ggml_tensor * alpha     = nullptr;
    hooks.project(cur, il, n_t, dev, parts, qkv_mixed, z, beta, alpha);
    cb(beta, "beta", il);
    cb(alpha, "alpha", il);

    ggml_tensor * conv_states_all = mctx_cur->get_r_l(il);
    ggml_tensor * ssm_states_all  = mctx_cur->get_s_l(il);
    ggml_tensor * conv_kernel     = layer.ssm_conv1d;
    const float   eps_norm        = hparams.f_norm_rms_eps;
    const int64_t slot_rows       = mctx_cur->get_size();

    ggml_tensor * gate   = nullptr;
    ggml_tensor * q_conv = nullptr;
    ggml_tensor * k_conv = nullptr;
    ggml_tensor * v_conv = nullptr;

    // conv, SiLU, L2 norm, beta and gate of all tokens in one op, which also writes the rollback windows of the conv state
    if (parts && ggml_q35moe_prepn_enabled() && conv_channels == qkv_mixed->ne[0]) {
        auto make = [&](ggml_context * ctx) {
            return ggml_q35moe_try_prepn(ctx, qkv_mixed, beta, alpha, conv_kernel, layer.ssm_dt, layer.ssm_a,
                    conv_states_all, inp->s_copy_main, cell_of(ctx, conv_states_all),
                    2*key_dim, eps_norm/(float) head_k_dim, 1.0f/sqrtf((float) head_k_dim), slot_rows);
        };
        ggml_context_ptr probe{ggml_init({3*ggml_tensor_overhead(), nullptr, true})};
        if (usable(make(probe.get()))) {
            clear_zero_state(conv_states_all);
            ggml_tensor * prep = make(ctx0);
            cb(prep, "linear_attn_prep", il);

            const size_t nb_t = conv_channels*fs;
            const size_t nb_h = num_v_heads*fs;

            q_conv = ggml_view_4d(ctx0, prep, head_k_dim, num_k_heads, n_t, 1, head_k_dim*fs, nb_t, nb_t*n_t, 0);
            k_conv = ggml_view_4d(ctx0, prep, head_k_dim, num_k_heads, n_t, 1, head_k_dim*fs, nb_t, nb_t*n_t, key_dim*fs);
            v_conv = ggml_view_4d(ctx0, prep, head_v_dim, num_v_heads, n_t, 1, head_v_dim*fs, nb_t, nb_t*n_t, 2*key_dim*fs);
            beta   = ggml_view_4d(ctx0, prep, 1, num_v_heads, n_t, 1, fs, nb_h, nb_h*n_t, nb_t*n_t);
            gate   = ggml_view_4d(ctx0, prep, 1, num_v_heads, n_t, 1, fs, nb_h, nb_h*n_t, nb_t*n_t + nb_h*n_t);
        }
    }

    // with the fused delta net the state stays in the cache: no copy of it here
    const bool gdn_few = replay_ub || ggml_q35moe_gdnn_enabled();

    ggml_tensor * state = nullptr;
    if (!q_conv) {
        beta = ggml_sigmoid(ctx0, beta);
        cb(beta, "beta_sigmoid", il);

        ggml_tensor * alpha_biased   = ggml_add(ctx0, alpha, layer.ssm_dt);
        ggml_tensor * alpha_softplus = ggml_softplus(ctx0, alpha_biased);
        cb(alpha_softplus, "a_softplus", il);

        gate = ggml_mul(ctx0, alpha_softplus, layer.ssm_a);  // -A_log.exp() * softplus
        cb(gate, "gate", il);
        gate = ggml_reshape_4d(ctx0, gate, 1, num_v_heads, n_t, 1);

        ggml_tensor * conv_input = hooks.make_conv_state(inp, conv_states_all, qkv_mixed, conv_kernel->ne[0], conv_channels, il);

        if (!gdn_few) {
            state = build_rs(inp, ssm_states_all, hparams.n_embd_s(), 1);
            state = ggml_reshape_4d(ctx0, state, head_v_dim, head_v_dim, num_v_heads, 1);
            cb(state, "state_predelta", il);
        }

        ggml_tensor * conv_output_proper = ggml_ssm_conv(ctx0, conv_input, conv_kernel);
        cb(conv_output_proper, "conv_output_raw", il);

        ggml_tensor * conv_output_silu = ggml_silu(ctx0, conv_output_proper);
        cb(conv_output_silu, "conv_output_silu", il);

        const int64_t nb1_qkv = ggml_row_size(conv_output_silu->type, conv_channels);
        q_conv = ggml_view_4d(ctx0, conv_output_silu, head_k_dim, num_k_heads, n_t, 1, head_k_dim*fs, nb1_qkv, nb1_qkv*n_t, 0);
        k_conv = ggml_view_4d(ctx0, conv_output_silu, head_k_dim, num_k_heads, n_t, 1, head_k_dim*fs, nb1_qkv, nb1_qkv*n_t, key_dim*fs);
        v_conv = ggml_view_4d(ctx0, conv_output_silu, head_v_dim, num_v_heads, n_t, 1, head_v_dim*fs, nb1_qkv, nb1_qkv*n_t, 2*key_dim*fs);
        cb(q_conv, "q_conv", il);
        cb(k_conv, "k_conv", il);
        cb(v_conv, "v_conv", il);

        q_conv = build_gdn_l2_norm(ctx0, q_conv, eps_norm);
        k_conv = build_gdn_l2_norm(ctx0, k_conv, eps_norm);
    }

    cb(q_conv, "q_conv_predelta", il);
    cb(k_conv, "k_conv_predelta", il);
    cb(v_conv, "v_conv_predelta", il);

    // the delta net reads the state row of the sequence and writes the snapshots of the tokens
    ggml_tensor * output = nullptr;
    if (replay_ub) {
        // qwen35moe.gdn_replay: replays the kept tokens of the cell, keeps the state before the batch and the inputs of its tokens
        ggml_tensor * pend = mctx_cur->get_rp_l(il);
        auto make = [&](ggml_context * ctx) {
            return ggml_q35moe_try_gdnr(ctx, q_conv, k_conv, v_conv, gate, beta, ssm_states_all, inp->s_copy_main, inp->rs_rep_main, pend,
                    mctx_cur->get_head(), slot_rows);
        };
        ggml_context_ptr probe{ggml_init({3*ggml_tensor_overhead(), nullptr, true})};
        if (!usable(make(probe.get()))) {
            GGML_ABORT("qwen35moe.gdn_replay: the replay op does not take the tensors of a verification ubatch");
        }
        clear_zero_state(ssm_states_all);
        output = make(ctx0);
        cb(output, "attn_output", il);
    } else if (gdn_few) {
        auto make = [&](ggml_context * ctx) {
            return ggml_q35moe_try_gdnn(ctx, q_conv, k_conv, v_conv, gate, beta, ssm_states_all, inp->s_copy_main, cell_of(ctx, ssm_states_all),
                    slot_rows);
        };
        ggml_context_ptr probe{ggml_init({3*ggml_tensor_overhead(), nullptr, true})};
        if (usable(make(probe.get()))) {
            clear_zero_state(ssm_states_all);
            output = make(ctx0);
            cb(output, "attn_output", il);
        }
    }
    if (!output) {
        if (!state) {
            state = build_rs(inp, ssm_states_all, hparams.n_embd_s(), 1);
            state = ggml_reshape_4d(ctx0, state, head_v_dim, head_v_dim, num_v_heads, 1);
            cb(state, "state_predelta", il);
        }
        output = build_recurrent_attn(inp, ssm_states_all, q_conv, k_conv, v_conv, gate, beta, state, il);
    }

    ggml_tensor * z_2d = ggml_is_contiguous(z)
        ? ggml_reshape_4d(ctx0, z, head_v_dim, num_v_heads, n_t, 1)
        : ggml_view_4d(ctx0, z, head_v_dim, num_v_heads, n_t, 1, head_v_dim*fs, z->nb[1], z->nb[1]*n_t, 0);

    ggml_tensor * attn_out_norm = nullptr;
    if (parts && ggml_q35moe_postn_enabled()) {
        ggml_context_ptr probe{ggml_init({2*ggml_tensor_overhead(), nullptr, true})};
        if (usable(ggml_qwen35_try_post1_ex(probe.get(), output, layer.ssm_norm, z_2d, eps_norm, hooks.gate_sigmoid))) {
            attn_out_norm = ggml_qwen35_try_post1_ex(ctx0, output, layer.ssm_norm, z_2d, eps_norm, hooks.gate_sigmoid);
        }
    }
    if (!attn_out_norm) {
        attn_out_norm = hooks.norm_gated(output, layer.ssm_norm, z_2d, il);
    } else if (ggml_kperf_on(GGML_KPERF_QWEN35MOE_DECQ8) && attn_out_norm->op == GGML_OP_CUSTOM && n_tokens >= 1 && n_tokens <= 8) {
        const char * mark_why = nullptr;
        if (q35moe_rocm_dev_for(il, false, &mark_why)) {
            ggml_q35moe_fuse_mark(attn_out_norm);
        } else {
            q35moe_log_off_once(hooks.arch_tag, "qwen35moe.decq8", mark_why);
        }
    }

    ggml_tensor * final_output = ggml_reshape_2d(ctx0, attn_out_norm, head_v_dim * num_v_heads, n_t);
    cur = build_lora_mm(layer.ssm_out, final_output, layer.ssm_out_s);
    cb(cur, "linear_attn_out", il);
    return cur;
}

ggml_tensor * llm_build_delta_net_base::build_q35moe_ffn_one(
        ggml_tensor * cur,
        ggml_tensor * residual,
        const int il,
        const char * arch_tag,
        const bool report_once) {
    if (!ggml_q35moe_ffn1_enabled() && !ggml_q35moe_ffnm_enabled()) {
        return nullptr;
    }

    constexpr int n_w = GGML_Q35MOE_FFN1_N_SRC - GGML_Q35MOE_FFN1_GATE_INP;
    using try_op_t = ggml_tensor * (*)(ggml_context *, ggml_tensor *, ggml_tensor *, ggml_tensor **);

    const auto refusal = [&](const int i, ggml_tensor * x, ggml_tensor * r, ggml_tensor ** w, const try_op_t try_op) -> const char * {
        const auto & layer = model.layers[i];

        if (moe_cache != nullptr) {
            return "the MoE cache is on";
        }
        const char * why = nullptr;
        const auto dev = q35moe_rocm_dev_for(i, false, &why);
        if (dev == nullptr) {
            return why;
        }

        // the op replays build_moe_ffn() and build_ffn() with these settings only
        constexpr float eps = 1e-6f;
        const bool plain_graph = n_expert == ggml_q35moe_n_expert && n_expert_used == ggml_q35moe_n_used &&
            hparams.n_expert_used(i) == (uint32_t) ggml_q35moe_n_used && hparams.n_expert_groups <= 1 &&
            (hparams.expert_weights_scale == 0.0f || hparams.expert_weights_scale == 1.0f) && hparams.expert_weights_norm_eps <= 0.0f &&
            !hparams.expert_router_f32 && !(hparams.swiglu_clamp_exp[i] > eps) && !(hparams.swiglu_clamp_shexp[i] > eps) &&
            !layer.ffn_gate_up_exps && !layer.ffn_up_exps_s && !layer.ffn_gate_exps_s && !layer.ffn_down_exps_s &&
            !layer.ffn_up_shexp_s && !layer.ffn_gate_shexp_s && !layer.ffn_down_shexp_s;
        if (!plain_graph) {
            return "feed-forward settings that the op does not replay";
        }

        ggml_tensor * const ws[n_w] = {
            layer.ffn_gate_inp, layer.ffn_up_exps, layer.ffn_gate_exps, layer.ffn_down_exps,
            layer.ffn_gate_inp_shexp, layer.ffn_up_shexp, layer.ffn_gate_shexp, layer.ffn_down_shexp,
        };
        for (int j = 0; j < n_w; ++j) {
            const ggml_tensor * m = ws[j];
            if (m == nullptr || (hdmd && hdmd->rot.count(m)) || prec_policy.prec_src1.count(m) || prec_policy.prec_acc.count(m)) {
                return "a weight is missing, rotated or has a precision request";
            }
            w[j] = ws[j];
        }

        ggml_context_ptr probe{ggml_init({2*ggml_tensor_overhead(), nullptr, true})};
        auto * candidate = try_op(probe.get(), x, r, w);
        if (candidate == nullptr) {
            return "weight types or sizes without a kernel";
        }
        if (!ggml_backend_dev_supports_op(dev, candidate)) {
            return "the backend refuses the op (a weight is not in device memory, or GGML_CUDA_DISABLE_FUSION is set)";
        }
        return nullptr;
    };

    if (report_once && !model.no_alloc()) {
        const auto report = [&](const char * name, const char * graph, const int64_t n_cols, const try_op_t try_op) {
            int          n_take    = 0;
            int          first     = -1;
            const char * first_why = nullptr;
            for (int i = 0; i < n_layer; ++i) {
                ggml_context_ptr inputs{ggml_init({3*ggml_tensor_overhead(), nullptr, true})};
                ggml_tensor * x = ggml_new_tensor_2d(inputs.get(), GGML_TYPE_F32, ggml_q35moe_n_embd, n_cols);
                ggml_tensor * r = residual ? ggml_new_tensor_2d(inputs.get(), GGML_TYPE_F32, ggml_q35moe_n_embd, n_cols) : nullptr;
                ggml_tensor * w[n_w];
                const char *  why = refusal(i, x, r, w, try_op);
                if (why == nullptr) {
                    n_take++;
                } else if (first_why == nullptr) {
                    first     = i;
                    first_why = why;
                }
            }
            if (first_why == nullptr) {
                LLAMA_LOG_INFO("%s: %s: %d of %d blocks take the op in a graph of %s\n", arch_tag, name, n_take, (int) n_layer, graph);
            } else {
                LLAMA_LOG_WARN("%s: %s: %d of %d blocks take the op in a graph of %s, block %d does not: %s\n",
                        arch_tag, name, n_take, (int) n_layer, graph, first, first_why);
            }
        };
        if (ggml_q35moe_ffn1_enabled()) {
            static std::once_flag reported;
            std::call_once(reported, [&] { report("qwen35moe.ffn1", "one token", 1, ggml_q35moe_try_ffn1); });
        }
        if (ggml_q35moe_ffnm_enabled()) {
            static std::once_flag reported;
            std::call_once(reported, [&] { report("qwen35moe.ffnm", "2 to 4 tokens", 2, ggml_q35moe_try_ffnm); });
        }
    }
    static_assert(ggml_q35moe_ffnm_max == 4, "the log line names the largest graph");

    // An op is for graphs of its token count only: the last block of a larger graph with few output rows has a small input too.
    try_op_t try_op = nullptr;
    if (ubatch.n_tokens == 1 && cur->ne[1] == 1) {
        try_op = ggml_q35moe_ffn1_enabled() ? ggml_q35moe_try_ffn1 : nullptr;
    } else if (ubatch.n_tokens >= 2 && ubatch.n_tokens <= (uint32_t) ggml_q35moe_ffnm_max && cur->ne[1] == (int64_t) ubatch.n_tokens) {
        try_op = ggml_q35moe_ffnm_enabled() ? ggml_q35moe_try_ffnm : nullptr;
    }
    if (try_op == nullptr) {
        return nullptr;
    }

    ggml_tensor * w[n_w];
    if (const char * why = refusal(il, cur, residual, w, try_op)) {
        if (!report_once) {
            q35moe_log_off_once(arch_tag, ubatch.n_tokens == 1 ? "qwen35moe.ffn1" : "qwen35moe.ffnm", why);
        }
        return nullptr;
    }

    return try_op(ctx0, cur, residual, w);
}
#endif
