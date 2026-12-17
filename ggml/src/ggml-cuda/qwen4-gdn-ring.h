#pragma once

#include "q35moe-common.cuh"

// The conv kernel already writes the delta state to its cache. Keep the other CPY in the same stream, after the kernel.
struct qwen4_gdn_ring {
    ggml_tensor * op;
    const ggml_tensor * state_cpy;
    const ggml_tensor * conv_cpy;
};

// The caller matched gdnpf_conv, its state copy and the gated norm. Only the two views below may read the unwritten op.
static bool qwen4_gdn_ring_inputs(const ggml_cgraph * graph, const qwen4_gdn_ring & ring,
        const ggml_tensor * norm, const ggml_tensor * z, const ggml_tensor * weight) {
    const ggml_tensor * op    = ring.op;
    const ggml_tensor * cur   = op->src[0];
    const ggml_tensor * x     = norm->src[0];
    const ggml_tensor * state = ring.state_cpy->src[0];
    const int64_t n = cur->ne[1];
    constexpr size_t fs = sizeof(float);
    if (n < 512 || n > 2048 || op->src[5]->ne[2] != 32 || cur->ne[0] != 8192 ||
            (op->flags & GGML_TENSOR_FLAG_OUTPUT) || q35moe_use_count(graph, op) != 2 ||
            x->op != GGML_OP_VIEW || x->src[0] != op || x->view_src != op || x->view_offs != 0 || x->data != op->data ||
            x->ne[0] != 128 || x->ne[1] != 32 || x->ne[2] != n || x->ne[3] != 1 || !ggml_is_contiguous(x) ||
            state->src[0] != op || state->view_offs != ggml_nbytes(x) || !(ring.state_cpy->flags & GGML_TENSOR_FLAG_COMPUTE) ||
            !q35moe_read_only_by(graph, x, norm) || !q35moe_read_only_by(graph, state, ring.state_cpy)) {
        return false;
    }

    // QKV and Z are disjoint slices of the same rows, not disjoint bounding intervals. Both are ready before the conv.
    const ggml_tensor * rows = cur->view_src;
    if (!rows || z->view_src != rows || cur->view_offs != 0 || z->view_offs != 8192*fs ||
            rows->type != GGML_TYPE_F32 || rows->ne[0] != 12288 || rows->ne[1] != n || !ggml_is_matrix(rows) || !ggml_is_contiguous(rows) ||
            cur->nb[1] != rows->nb[1] || z->nb[1] != 128*fs || z->nb[2] != cur->nb[1] ||
            cur->data != rows->data || z->data != (const char *) cur->data + z->view_offs || weight->op != GGML_OP_NONE) {
        return false;
    }

    const ggml_tensor * copy = ring.conv_cpy;
    if (copy->op != GGML_OP_CPY || !(copy->flags & GGML_TENSOR_FLAG_COMPUTE)) {
        return false;
    }
    const ggml_tensor * last = copy->src[0];
    const ggml_tensor * cell = copy->src[1];
    const ggml_tensor * dst  = ring.state_cpy->src[1];
    if (last->op != GGML_OP_TRANSPOSE || last->view_src != rows || last->type != GGML_TYPE_F32 ||
            last->ne[0] != 3 || last->ne[1] != cur->ne[0] || !ggml_is_matrix(last) || last->nb[0] != cur->nb[1] || last->nb[1] != fs ||
            last->data != (const char *) cur->data + (n - 3)*cur->nb[1] || cell->type != GGML_TYPE_F32 ||
            !ggml_is_contiguous(cell) || ggml_nelements(cell) != ggml_nelements(last)) {
        return false;
    }
    // The norm now reads z and weight before either copy. Neither cache may overwrite them.
    return q35moe_disjoint(dst, rows, false) && q35moe_disjoint(dst, weight, false) &&
           q35moe_disjoint(cell, rows, false) && q35moe_disjoint(cell, weight, false) && q35moe_disjoint(cell, dst, false);
}
