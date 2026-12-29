#pragma once

#include "ggml-kperf.h"
#include "ggml-q35moe-ffn.h"

// BLAS may change its reduction order with the number of columns. Keep PLE and indexer projections at the reference widths.
// This is not a fusion permission. Leave the precision, hint and fusion words alone.
constexpr int32_t ggml_qwen4_ple_order_tag = 0x5134504c;
constexpr int32_t ggml_qwen4_query_order_tag = 0x51345152;
constexpr int32_t ggml_qwen4_key_order_tag = 0x51344b59;
constexpr int ggml_qwen4_order_slot = ggml_q35moe_fuse_entry_slot - 1;
constexpr int ggml_qwen4_width_slot = ggml_qwen4_order_slot - 1;
static_assert(ggml_qwen4_width_slot > 3, "projection order overlaps matrix precision");

static inline bool ggml_qwen4_short_pair(int64_t piece, int64_t n_tokens) {
    return piece == 1024 && n_tokens >= piece + 256 && n_tokens < 2*piece;
}

static inline bool ggml_qwen4_pair_width(int64_t piece, int64_t n_tokens) {
    return piece > 0 && piece <= INT32_MAX/2 && (n_tokens == 2*piece || ggml_qwen4_short_pair(piece, n_tokens));
}

static inline bool ggml_qwen4_ordered(const ggml_tensor * node) {
    const int32_t tag = node->op_params[ggml_qwen4_order_slot];
    return node->op == GGML_OP_MUL_MAT && (tag == ggml_qwen4_ple_order_tag || tag == ggml_qwen4_query_order_tag || tag == ggml_qwen4_key_order_tag);
}

static inline bool ggml_qwen4_order_product(const ggml_tensor * dst, const ggml_tensor * w, const ggml_tensor * x, int64_t piece) {
    return dst && w && x && dst != x && !dst->view_src && dst->op == GGML_OP_MUL_MAT && dst->src[0] == w && dst->src[1] == x && !dst->src[2] &&
        w->type == GGML_TYPE_BF16 && x->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 &&
        w->ne[0] > 0 && w->ne[0] <= INT32_MAX && w->ne[1] > 0 && w->ne[1] <= INT32_MAX &&
        w->ne[0] == x->ne[0] && dst->ne[0] == w->ne[1] && ggml_qwen4_pair_width(piece, x->ne[1]) && dst->ne[1] == x->ne[1] &&
        ggml_is_matrix(w) && ggml_is_matrix(x) && ggml_is_matrix(dst) &&
        ggml_is_contiguous(w) && ggml_is_contiguous(x) && ggml_is_contiguous(dst) &&
        ggml_prec_get_acc(dst) == GGML_PREC_UNDEFINED && ggml_prec_get_src(dst, 1) == GGML_PREC_UNDEFINED && dst->op_params[1] == GGML_HINT_NONE;
}

// Without an explicit ubatch length only two full pieces may be marked.
static inline bool ggml_qwen4_can_order(const ggml_tensor * dst, const ggml_tensor * w, const ggml_tensor * x, int64_t piece, int64_t n_tokens = 0) {
    return ggml_qwen4_order_product(dst, w, x, piece) && x->ne[1] == (n_tokens ? n_tokens : 2*piece) &&
        !dst->op_params[ggml_qwen4_order_slot] && !dst->op_params[ggml_qwen4_width_slot] &&
        !dst->op_params[ggml_q35moe_fuse_slot] && !dst->op_params[ggml_q35moe_fuse_entry_slot];
}

static inline bool ggml_qwen4_mark_query(ggml_tensor * dst, const ggml_tensor * w, const ggml_tensor * x, int64_t piece) {
    if (!ggml_qwen4_can_order(dst, w, x, piece)) {
        return false;
    }
    dst->op_params[ggml_qwen4_order_slot] = ggml_qwen4_query_order_tag;
    dst->op_params[ggml_qwen4_width_slot] = (int32_t) piece;
    return true;
}

static inline bool ggml_qwen4_mark_key(ggml_tensor * dst, const ggml_tensor * w, const ggml_tensor * x, int64_t piece, int64_t n_tokens) {
    if (!ggml_qwen4_short_pair(piece, n_tokens) || !ggml_qwen4_can_order(dst, w, x, piece, n_tokens)) {
        return false;
    }
    dst->op_params[ggml_qwen4_order_slot] = ggml_qwen4_key_order_tag;
    dst->op_params[ggml_qwen4_width_slot] = (int32_t) piece;
    return true;
}

static inline bool ggml_qwen4_mark_ple_pair(ggml_tensor * key, ggml_tensor * value, const ggml_tensor * wk,
        const ggml_tensor * wv, const ggml_tensor * x, int64_t piece, int64_t n_tokens = 0) {
    if (key == value || wk == wv || !ggml_qwen4_can_order(key, wk, x, piece, n_tokens) || !ggml_qwen4_can_order(value, wv, x, piece, n_tokens)) {
        return false;
    }
    key->op_params[ggml_qwen4_order_slot] = value->op_params[ggml_qwen4_order_slot] = ggml_qwen4_ple_order_tag;
    key->op_params[ggml_qwen4_width_slot] = value->op_params[ggml_qwen4_width_slot] = (int32_t) piece;
    return true;
}

// The Qwen4 builder marks this SwiGLU. The backend must also have taken UPQ8 and the shared expert lists.
static inline bool ggml_qwen4_down_q6_shape(const ggml_tensor * down) {
    if (!down || down->op != GGML_OP_MUL_MAT_ID || !down->src[0] || !down->src[1] || down->src[1]->op != GGML_OP_GLU) {
        return false;
    }
    const auto * w = down->src[0];
    return w->type == GGML_TYPE_Q6_K && w->ne[0] == 512 && w->ne[1] == 2048 && w->ne[2] == 256 && w->ne[3] == 1 &&
        down->ne[2] >= 64 && down->ne[2] <= 2048;
}

static inline bool ggml_qwen4_down_q6_site(const ggml_tensor * down, bool upq8, bool shared_lists) {
    return upq8 && shared_lists && ggml_qwen4_down_q6_shape(down) &&
        ggml_q35moe_fuse_entry(down->src[1]) == GGML_KPERF_QWEN4_DOWN_Q6;
}

constexpr int64_t ggml_qwen4_prefill_event_min_tokens = 256;

// Only the target graph knows whether the draft consumes the full hidden state. Mark both ends so
// the backend can reject a split through the layer stack without assuming a model-specific layer count.
static inline void ggml_qwen4_mark_prefill_event(ggml_tensor * first, ggml_tensor * last, bool nextn, bool masked) {
    if (!nextn || masked || !first || !last || first->op != GGML_OP_DSV4_HC_PRE || last->op != GGML_OP_DSV4_HC_POST ||
            first->ne[1] < ggml_qwen4_prefill_event_min_tokens || first->ne[1] != last->ne[2] || ggml_q35moe_fuse_marked(first) || ggml_q35moe_fuse_marked(last)) {
        return;
    }
    ggml_q35moe_fuse_mark_entry(first, GGML_KPERF_QWEN4_PREFILL_EVENT);
    ggml_q35moe_fuse_mark_entry(last, GGML_KPERF_QWEN4_PREFILL_EVENT);
}

static inline int64_t ggml_qwen4_prefill_event_tokens(ggml_tensor * const * nodes, int n_nodes, bool captured, bool concurrent, int stream) {
    if (captured || concurrent || stream != 0) {
        return 0;
    }
    int64_t tokens = 0;
    bool open = false, complete = false;
    for (int i = 0; i < n_nodes; ++i) {
        const ggml_tensor * node = nodes[i];
        if (node->op == GGML_OP_DSV4_HC_PRE) {
            if (open || complete || (tokens && tokens != node->ne[1])) {
                return 0;
            }
            if (!tokens) {
                if (node->ne[1] < ggml_qwen4_prefill_event_min_tokens || ggml_q35moe_fuse_entry(node) != GGML_KPERF_QWEN4_PREFILL_EVENT) {
                    return 0;
                }
                tokens = node->ne[1];
            }
            open = true;
        } else if (node->op == GGML_OP_DSV4_HC_POST) {
            if (!open || node->ne[2] != tokens) {
                return 0;
            }
            complete = ggml_q35moe_fuse_entry(node) == GGML_KPERF_QWEN4_PREFILL_EVENT;
            open = false;
        }
    }
    return complete ? tokens : 0;
}
