#pragma once

#include "ggml-kperf.h"
#include "ggml-q35moe-ffn.h"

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
