#pragma once

#include "ggml.h"

// Native gfx1103 build only. Feed-forward of a qwen35moe block in one op, for one token and for a few tokens.
extern "C" {
// qwen35moe.ffn1: router, top-k, routed experts, shared expert and optional residual of one token.
// x: n_embd F32 (the normed block input), res: n_embd F32 or nullptr (no residual add), w: the 8 weight leafs from GGML_Q35MOE_FFN1_GATE_INP on
// result: n_embd F32 = sum_k p_k*down_k(silu(gate_k*x)*(up_k*x)) + sigmoid(gate_inp_shexp*x)*down_sh(silu(gate_sh*x)*(up_sh*x)) [+ res]
// k: the n_used experts with the largest router probability, p_k: their probabilities divided by their sum
GGML_API bool ggml_q35moe_ffn1_enabled();
GGML_API ggml_tensor * ggml_q35moe_try_ffn1(ggml_context * ctx, ggml_tensor * x, ggml_tensor * res, ggml_tensor ** w);
GGML_API bool ggml_q35moe_is_ffn1(const ggml_tensor * op);

// qwen35moe.ffnm: the same feed-forward for 2 to ggml_q35moe_ffnm_max tokens in one op.
// x, res (or nullptr for no residual add) and the result: [n_embd, n_tokens] F32, the sources are those of the one-token op. Every token gets the value of the one-token formula.
GGML_API bool ggml_q35moe_ffnm_enabled();
GGML_API ggml_tensor * ggml_q35moe_try_ffnm(ggml_context * ctx, ggml_tensor * x, ggml_tensor * res, ggml_tensor ** w);
GGML_API bool ggml_q35moe_is_ffnm(const ggml_tensor * op);
}

// op_params flag slot past ggml_custom_op_params (first 24 bytes = 6 int32s) and before ggml_q35moe_fuse_entry_slot
constexpr int     ggml_q35moe_ffn_slot_flags  = 8;
constexpr int32_t ggml_q35moe_ffn_flag_no_res = 1;

static inline bool ggml_q35moe_ffn_no_res(const ggml_tensor * op) {
    return (op->op_params[ggml_q35moe_ffn_slot_flags] & ggml_q35moe_ffn_flag_no_res) != 0;
}

// sources of the op
enum ggml_q35moe_ffn1_src {
    GGML_Q35MOE_FFN1_X,
    GGML_Q35MOE_FFN1_RES,
    GGML_Q35MOE_FFN1_GATE_INP,       // [n_embd, n_expert] F32
    GGML_Q35MOE_FFN1_UP_EXPS,        // [n_embd, n_ff, n_expert]
    GGML_Q35MOE_FFN1_GATE_EXPS,      // [n_embd, n_ff, n_expert], type of UP_EXPS
    GGML_Q35MOE_FFN1_DOWN_EXPS,      // [n_ff, n_embd, n_expert]
    GGML_Q35MOE_FFN1_GATE_INP_SHEXP, // [n_embd] F32
    GGML_Q35MOE_FFN1_UP_SHEXP,       // [n_embd, n_ff]
    GGML_Q35MOE_FFN1_GATE_SHEXP,     // [n_embd, n_ff], type of UP_SHEXP
    GGML_Q35MOE_FFN1_DOWN_SHEXP,     // [n_ff, n_embd]
    GGML_Q35MOE_FFN1_N_SRC,
};

// the kernels replay the stock kernels of these sizes only
constexpr int ggml_q35moe_n_embd   = 2048;
constexpr int ggml_q35moe_n_ff     = 512;
constexpr int ggml_q35moe_n_expert = 256;
constexpr int ggml_q35moe_n_used   = 8;

// Private HIP loader hook. Limit the router copies to 64 MiB per model and per buffer.
constexpr size_t ggml_q35moe_router16_bytes = size_t(ggml_q35moe_n_embd)*ggml_q35moe_n_expert*sizeof(uint16_t);
constexpr size_t ggml_q35moe_router16_max   = 64*1024*1024/ggml_q35moe_router16_bytes;
using ggml_q35moe_router16_prepare_fn = size_t (*)(const ggml_tensor * const * weights, size_t count, bool test_logits);

// One optional packed Q4_K slab per weight buffer. Budget includes the copy, not the unchanged original.
constexpr size_t ggml_qwen35_xs_pack_limit = size_t(1536)*1024*1024;
using ggml_qwen35_xs_prepare_fn = size_t (*)(const ggml_tensor * const * weights, size_t count, size_t budget);

static inline size_t ggml_qwen35_xs_pack_bytes(const ggml_tensor * w) {
    if (!w || w->type != GGML_TYPE_Q4_K || w->op != GGML_OP_NONE || w->view_src || w->ne[0] <= 0 || w->ne[0] > INT32_MAX ||
            w->ne[1] <= 0 || w->ne[1]/64 > 65535 || w->ne[0]%256 || w->ne[1]%128 || !ggml_is_matrix(w)) {
        return 0;
    }
    // A stage holds 64 rows of 128 quants and their rounded scale pairs.
    const uint64_t stages = uint64_t(w->ne[1]/64)*uint64_t(w->ne[0]/128);
    return stages <= ggml_qwen35_xs_pack_limit/5120 && ggml_is_contiguous(w) ? size_t(stages)*5120 : 0;
}

// most tokens of the many-token op: up to here the stock routed products of Q4_K, Q5_K and Q6_K weights are vector kernels on gfx1103
constexpr int ggml_q35moe_ffnm_max  = 4;

// lower bound of the sum of the selected probabilities, the CLAMP node of build_moe_ffn
constexpr float ggml_q35moe_sum_min = 6.103515625e-5f;

// quantized weight types with a kernel
constexpr bool ggml_q35moe_ffn1_type(ggml_type type) {
    return type == GGML_TYPE_Q8_0 || type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K || type == GGML_TYPE_Q6_K;
}

// Fused prompt kernels that do not write an intermediate F32 tensor (qwen35moe.gluq8: the SwiGLU output) take a node only if the graph
// code marked it in this op_params word. src/models/qwen35moe.cpp marks it only where q35moe_rocm_dev() passes, i.e. never with an eval
// callback, which may read any tensor of the node it asked for (llama-imatrix reads the input of every MUL_MAT_ID).
constexpr int     ggml_q35moe_fuse_slot       = GGML_MAX_OP_PARAMS / sizeof(int32_t) - 1;
constexpr int32_t ggml_q35moe_fuse_tag        = 0x51384655;
constexpr int32_t ggml_q35moe_fuse_tag_no_res = 0x51384656;

static inline void ggml_q35moe_fuse_mark(ggml_tensor * node) {
    node->op_params[ggml_q35moe_fuse_slot] = ggml_q35moe_fuse_tag;
}

static inline bool ggml_q35moe_fuse_marked(const ggml_tensor * node) {
    return node->op_params[ggml_q35moe_fuse_slot] == ggml_q35moe_fuse_tag;
}

// Explicit residual-less ffntail mark (qwen4exp updates the residual later in dsv4_hc_post):
// keeps the 3-node (no trailing residual ADD) branch opt-in so standard ggml_q35moe_fuse_mark
// graphs (qwen35moe) strictly require the 4-node residual-add pattern.
static inline void ggml_q35moe_fuse_mark_no_res(ggml_tensor * node) {
    node->op_params[ggml_q35moe_fuse_slot] = ggml_q35moe_fuse_tag_no_res;
}

static inline bool ggml_q35moe_fuse_marked_no_res(const ggml_tensor * node) {
    return node->op_params[ggml_q35moe_fuse_slot] == ggml_q35moe_fuse_tag_no_res;
}

// A SUM_ROWS node with this mark adds the values of a row in one order for any number of rows (ggml-cuda: the block size follows the
// row length only), so a row gets the same bits in any batch. Every build may set it; only the native gfx1103 HIP build reads it
// (sumrows.cu, and qwen4.ple_query to match that order). It does not allow a fusion, so a graph may set it also with an eval callback.
constexpr int32_t ggml_q35moe_fuse_tag_fixed_order = 0x51384657;

static inline void ggml_q35moe_mark_fixed_order(ggml_tensor * node) {
    node->op_params[ggml_q35moe_fuse_slot] = ggml_q35moe_fuse_tag_fixed_order;
}

static inline bool ggml_q35moe_fixed_order(const ggml_tensor * node) {
    return node->op_params[ggml_q35moe_fuse_slot] == ggml_q35moe_fuse_tag_fixed_order;
}

// A kernel that takes the nodes of more than one model reads the entry (ggml_kperf) of the model that marked the node from the word before.
constexpr int ggml_q35moe_fuse_entry_slot = ggml_q35moe_fuse_slot - 1;

static inline void ggml_q35moe_fuse_mark_entry(ggml_tensor * node, const int32_t entry) {
    ggml_q35moe_fuse_mark(node);
    node->op_params[ggml_q35moe_fuse_entry_slot] = entry + 1;
}

// the entry of the mark, -1 if the node has no mark with an entry
static inline int32_t ggml_q35moe_fuse_entry(const ggml_tensor * node) {
    return ggml_q35moe_fuse_marked(node) ? node->op_params[ggml_q35moe_fuse_entry_slot] - 1 : -1;
}
