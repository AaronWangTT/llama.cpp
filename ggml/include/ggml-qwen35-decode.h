#pragma once

#include "ggml.h"

// Native gfx1103 build only. One-token ops of the gated delta net blocks (qwen35, qwen35moe), one kperf entry per op.
// The kperf entry qwen35.<op> allows an op in the qwen35 graph, qwen35moe.<op> in the qwen35moe graph (ggml-kperf.h).
extern "C" {
// qwen35.mvshare: several quantized matrices times the same vector, the vector is quantized once.
// x: n_cols F32, w[i]: [n_cols, n_rows_i] quantized weight leafs; result: [w[0]*x, w[1]*x, ...], sum of n_rows_i F32
GGML_API bool ggml_qwen35_mvshare_enabled();
GGML_API ggml_tensor * ggml_qwen35_try_mvshare(ggml_context * ctx, ggml_tensor ** w, int n_w, ggml_tensor * x);
GGML_API bool ggml_qwen35_is_mvshare(const ggml_tensor * op);

// qwen35.prep1: inputs of the gated delta net in one op.
// y = silu(conv([past, qkv], conv_w)), the first n_norm channels get the L2 norm per head of ggml_qwen35_head_dim channels.
// result: [y, sigmoid(beta), softplus(alpha + dt)*a]. past is row ids[0] of states, the new conv state is written to cell.
// qkv: n_channels, conv_w: [n_conv, n_channels], beta, alpha, dt, a: n_heads, states: [(n_conv - 1)*n_channels, n_cells],
// ids: 1 I32, cell: (n_conv - 1)*n_channels; eps and scale are the values of the stock RMS_NORM and SCALE nodes
GGML_API bool ggml_qwen35_prep1_enabled();
GGML_API ggml_tensor * ggml_qwen35_try_prep1(ggml_context * ctx, ggml_tensor * qkv, ggml_tensor * beta, ggml_tensor * alpha,
        ggml_tensor * conv_w, ggml_tensor * dt, ggml_tensor * a, ggml_tensor * states, ggml_tensor * ids, ggml_tensor * cell,
        int64_t n_norm, float eps, float scale);
GGML_API bool ggml_qwen35_is_prep1(const ggml_tensor * op);

// qwen35.gdn1: gated delta net step of one token without a copy of the state.
// The state is row ids[0] of states, the new state is written to cell (the same row or another one).
// q, k: [head_dim, n_heads_k], v: [head_dim, n_heads], g, b: n_heads, states: [head_dim*head_dim*n_heads, n_cells],
// ids: 1 I32, cell: head_dim*head_dim*n_heads; result: [head_dim, n_heads]
GGML_API bool ggml_qwen35_gdn1_enabled();
GGML_API ggml_tensor * ggml_qwen35_try_gdn1(ggml_context * ctx, ggml_tensor * q, ggml_tensor * k, ggml_tensor * v,
        ggml_tensor * g, ggml_tensor * b, ggml_tensor * states, ggml_tensor * ids, ggml_tensor * cell);
GGML_API bool ggml_qwen35_is_gdn1(const ggml_tensor * op);

// qwen35.post1: gated norm of the delta net output, result: gate(z)*(rms_norm(x)*w) per head (gate = silu or sigmoid).
// x: [head_dim, n_heads, n_tokens], z: contiguous or [head_dim, n_heads, n_tokens] with token stride nb[2], w: head_dim; eps is the value of the stock RMS_NORM node; result: head_dim*n_heads*n_tokens
GGML_API bool ggml_qwen35_post1_enabled();
GGML_API ggml_tensor * ggml_qwen35_try_post1(ggml_context * ctx, ggml_tensor * x, ggml_tensor * w, ggml_tensor * z, float eps);
GGML_API ggml_tensor * ggml_qwen35_try_post1_ex(ggml_context * ctx, ggml_tensor * x, ggml_tensor * w, ggml_tensor * z, float eps, bool use_sigmoid);
GGML_API bool ggml_qwen35_is_post1(const ggml_tensor * op);

// qwen35moe.mvshare, qwen35moe.prep1, qwen35moe.gdn1, qwen35moe.post1: the four ops above in the qwen35moe graph
GGML_API bool ggml_q35moe_mvshare_enabled();
GGML_API bool ggml_q35moe_prep1_enabled();
GGML_API bool ggml_q35moe_gdn1_enabled();
GGML_API bool ggml_q35moe_post1_enabled();

// qwen35moe.mvsharen: several Q8_0 matrices times the same n_tokens columns (2 to ggml_q35moe_mvsharen_ncols()), the columns are quantized once and
// one launch takes the rows of all matrices; every row is the product of the one-warp block of mul_mat_vec_q.
// x: [n_cols, n_tokens] F32, w[i]: [n_cols, n_rows_i] Q8_0 weight leafs; result: [w[0]*x as [n_rows_0, n_tokens], w[1]*x, ...], F32
GGML_API bool ggml_q35moe_mvsharen_enabled();
// most columns of the op: 8 with qwen35moe.mv8, else 5
GGML_API int  ggml_q35moe_mvsharen_ncols();
GGML_API ggml_tensor * ggml_q35moe_try_mvsharen(ggml_context * ctx, ggml_tensor ** w, int n_w, ggml_tensor * x);
GGML_API bool ggml_q35moe_is_mvsharen(const ggml_tensor * op);

// qwen35moe.ba1: several F32 matrices times the same vector in one launch (the beta and alpha products of qwen35moe).
// x: n_cols F32, w[i]: [n_cols, n_rows_i] F32 weight leafs; result: [w[0]*x, w[1]*x, ...], sum of n_rows_i F32
GGML_API bool ggml_q35moe_ba1_enabled();
GGML_API ggml_tensor * ggml_q35moe_try_mvf(ggml_context * ctx, ggml_tensor ** w, int n_w, ggml_tensor * x);
GGML_API bool ggml_q35moe_is_mvf(const ggml_tensor * op);

// qwen35moe.ban: ggml_q35moe_try_mvf for 2 to ggml_q35moe_gdn_few_max() columns. x: [n_cols, n_tokens] F32;
// result: [w[0]*x as [n_rows_0, n_tokens], w[1]*x, ...] F32; every product is the one of mul_mat_vec_f<float, float, n_tokens, 256>
GGML_API bool ggml_q35moe_ban_enabled();
GGML_API ggml_tensor * ggml_q35moe_try_mvfn(ggml_context * ctx, ggml_tensor ** w, int n_w, ggml_tensor * x);
GGML_API bool ggml_q35moe_is_mvfn(const ggml_tensor * op);

// qwen35moe.rs1: the five one-token ops of qwen35moe also in a context that keeps rollback snapshots (n_rs_seq > 0).
// The ops read the row that the memory names (a rollback slot or slot 0) and write slot 0, as the stock graph of one token does.
GGML_API bool ggml_q35moe_rs1_enabled();

// The ops below are for a few tokens of one sequence in a context with rollback snapshots (a draft verification batch).
// The graph of qwen35moe gives them 2 to ggml_q35moe_gdn_few_max() tokens, the counts that are checked against the stock graph.
// A state tensor holds slot s of cell c in row s*slot_rows + c. cell is the row of slot 0, a view of states. An op writes one slot
// per token: slot s gets the state of s tokens before the end of the batch. The row ids[0] can be one of these rows.

// qwen35moe.prepn: ggml_qwen35_try_prep1 for n_tokens tokens, with the rollback windows of the conv state.
// qkv: [n_channels, n_tokens], beta, alpha: n_heads*n_tokens; result: [y of all tokens, sigmoid(beta), softplus(alpha + dt)*a],
// n_channels*n_tokens + 2*n_heads*n_tokens F32
GGML_API bool ggml_q35moe_prepn_enabled();
GGML_API ggml_tensor * ggml_q35moe_try_prepn(ggml_context * ctx, ggml_tensor * qkv, ggml_tensor * beta, ggml_tensor * alpha,
        ggml_tensor * conv_w, ggml_tensor * dt, ggml_tensor * a, ggml_tensor * states, ggml_tensor * ids, ggml_tensor * cell,
        int64_t n_norm, float eps, float scale, int64_t slot_rows);
GGML_API bool ggml_q35moe_is_prepn(const ggml_tensor * op);

// qwen35moe.gdnn: gated delta net over n_tokens tokens without a copy of the state, the op writes the snapshots.
// q, k: [head_dim, n_heads_k, n_tokens], v: [head_dim, n_heads, n_tokens] (the tokens may have a stride), g, b: n_heads*n_tokens;
// result: [head_dim, n_heads, n_tokens]
GGML_API bool ggml_q35moe_gdnn_enabled();
GGML_API ggml_tensor * ggml_q35moe_try_gdnn(ggml_context * ctx, ggml_tensor * q, ggml_tensor * k, ggml_tensor * v,
        ggml_tensor * g, ggml_tensor * b, ggml_tensor * states, ggml_tensor * ids, ggml_tensor * cell, int64_t slot_rows);
GGML_API bool ggml_q35moe_is_gdnn(const ggml_tensor * op);

// qwen35moe.gdn_replay: gdnn without the snapshots. A cell in replay form keeps the state before its last batch in its row of slot 0
// and the inputs of the tokens of that batch in its row of pend; a rollback only lowers the count of the kept tokens. An op replays the
// kept tokens with the statements of the gdnn token loop, so every state value is the one that gdnn wrote to a snapshot.
// pend: [ggml_q35moe_gdnr_pend_row(n_h, n_h_k), n_cells] F32, two halves of ggml_q35moe_gdnr_pend_half() floats per row: an op reads one
// half and writes the other one, so that no block reads a value that another block of the same op writes.
// rep: I32 pairs (number of kept tokens, half of pend that holds them), one pair per sequence.
GGML_API bool ggml_q35moe_gdn_replay_enabled();
// gdnr: gdnn for n_tokens tokens of one sequence (rep: one pair). The state is the row ids[0] of states when no token is kept, else the kept
// tokens of the cell c = ids[0] % slot_rows are replayed on its row c. Row cell of states (slot 0 of the cell of the batch) gets the state
// before the n_tokens tokens, row cell of pend gets their k, v, g and beta in the other half. result: [head_dim, n_heads, n_tokens]
GGML_API ggml_tensor * ggml_q35moe_try_gdnr(ggml_context * ctx, ggml_tensor * q, ggml_tensor * k, ggml_tensor * v,
        ggml_tensor * g, ggml_tensor * b, ggml_tensor * states, ggml_tensor * ids, ggml_tensor * rep, ggml_tensor * pend,
        int64_t cell, int64_t slot_rows);
GGML_API bool ggml_q35moe_is_gdnr(const ggml_tensor * op);
// gdnm: for sequence i with a kept token count above 0, the kept tokens of the cell c = ids[i] % slot_rows are replayed on its row c and the
// state is written to row ids[i], the row that the stock graph then reads. ids: n_seqs I32, rep: n_seqs pairs; result: one F32 (not used)
GGML_API ggml_tensor * ggml_q35moe_try_gdnm(ggml_context * ctx, ggml_tensor * states, ggml_tensor * pend, ggml_tensor * ids, ggml_tensor * rep,
        int64_t slot_rows);
GGML_API bool ggml_q35moe_is_gdnm(const ggml_tensor * op);

// qwen35moe.postn: ggml_qwen35_try_post1 takes the heads of several tokens in the qwen35moe graph
GGML_API bool ggml_q35moe_postn_enabled();

// qwen35moe.gdn8: most tokens of a batch that prepn, gdnn, the replay op and ban take, ggml_q35moe_few_max with the entry on, else 5.
// The graph of qwen35moe, the memory (llama_memory_recurrent::rs_replay_ubatch) and the ops all use this limit.
GGML_API int ggml_q35moe_gdn_few_max();

// qwen35moe.gdnpf: a batch of more than n_rs_seq + 1 tokens per sequence in the qwen35moe graph (a prompt batch).
// The memory takes no rollback after such a batch, so the graph writes rollback slot 0 only, like a context without snapshots.
// The graph marks its GGML_OP_GATED_DELTA_NET node (one slot, head_dim 128, scalar gate) for the kernel of q35moe-gdnpf.cuh.
// qwen35.gdnpf: the same kernel for a batch of more than one token per sequence in the qwen35 graph (no rollback snapshots).
// The mark holds the model: a node takes the kernel only while the entry of that model is on.
GGML_API bool ggml_q35moe_gdnpf_enabled();
GGML_API bool ggml_qwen35_gdnpf_enabled();
GGML_API void ggml_q35moe_gdnpf_mark(ggml_tensor * gdn);
GGML_API void ggml_qwen35_gdnpf_mark(ggml_tensor * gdn);
// the model of the mark (ggml_gdnpf_model_*) if the node takes the kernel, else 0
GGML_API int32_t ggml_q35moe_gdnpf_model(const ggml_tensor * gdn);
GGML_API bool ggml_q35moe_is_gdnpf(const ggml_tensor * gdn);
}

constexpr int ggml_qwen35_mvshare_max = 8;
constexpr int ggml_q35moe_mvf_max     = 4;
constexpr int ggml_q35moe_mvsharen_max = 4;
// columns of the mvsharen kernels (qwen35moe.mv8 allows 6 to 8)
constexpr int ggml_q35moe_mvsharen_ncols_max = 8;
// most tokens of a batch that PREPN and GDNN have a kernel for (checked against the stock graph); the dense products of such a batch are vector kernels.
// The pend rows of gdn_replay hold this many tokens.
constexpr int ggml_q35moe_few_max     = 8;
// the limit of these ops without qwen35moe.gdn8
constexpr int ggml_q35moe_few_max_base = 5;
// the kernels replay the stock kernels of these sizes only
constexpr int ggml_qwen35_head_dim = 128;
constexpr int ggml_qwen35_n_conv   = 4;

// gdn_replay: floats of one half of a row of pend, for ggml_q35moe_few_max tokens: k of the key heads, v of the value heads, g and b of the value heads
constexpr int64_t ggml_q35moe_gdnr_pend_half(int64_t n_h, int64_t n_h_k) {
    return ggml_q35moe_few_max*(ggml_qwen35_head_dim*(n_h_k + n_h) + 2*n_h);
}
constexpr int64_t ggml_q35moe_gdnr_pend_row(int64_t n_h, int64_t n_h_k) {
    return 2*ggml_q35moe_gdnr_pend_half(n_h, n_h_k);
}

// op_params slots after ggml_custom_op_params
constexpr int ggml_qwen35_prep1_slot_n_norm = 8;
constexpr int ggml_qwen35_prep1_slot_eps    = 10;
constexpr int ggml_qwen35_prep1_slot_scale  = 11;
constexpr int ggml_qwen35_post1_slot_eps    = 8;
constexpr int ggml_qwen35_post1_slot_flags  = 9;
constexpr int32_t ggml_qwen35_post1_flag_sigmoid = 1;
constexpr int ggml_q35moe_prepn_slot_slot_rows = 12;
constexpr int ggml_q35moe_gdnn_slot_slot_rows  = 8;
constexpr int ggml_q35moe_gdnr_slot_slot_rows  = 8;
constexpr int ggml_q35moe_gdnr_slot_cell       = 9;
// op_params slot of GGML_OP_GATED_DELTA_NET after the slot count; a replay node keeps n_pend there, so the mark is read only on nodes without src[6]
constexpr int ggml_q35moe_gdnpf_slot_mark      = 1;
constexpr int32_t ggml_gdnpf_model_qwen35moe  = 1;
constexpr int32_t ggml_gdnpf_model_qwen35     = 2;
