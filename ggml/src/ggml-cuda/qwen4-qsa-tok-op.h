#pragma once

// The plan of one launch of the per-token attention op qwen4.qsa_tok (ggml-qwen4-qsa.h) from its tensors and op params, host only
// (no HIP), so that a CPU test (test-qwen4-qsa-tok-op) checks the same function as supports_op and the launch of the HIP backend: the
// list part (a builder of qwen4-qsa-tok.cuh or the dz list of qwen4-qsa-tok-d0.cuh), the form and the workspace (qwen4-qsa-tok-ws.h).
// The device (gfx1103 with wave32) is checked by the backend.

#include "ggml.h"
#include "ggml-impl.h"
#include "ggml-qwen4-qsa.h"
#include "qwen4-qsa-tok-d0.h"
#include "qwen4-qsa-tok-ws.h"

#include <cmath>

struct qwen4_qsa_tok_op_plan {
    int32_t                 mode;    // GGML_QWEN4_QSA_TOK_ROWS_ONLY or GGML_QWEN4_QSA_TOK_SCORED
    qwen4_qsa_tok_form      form;    // the global form id
    qwen4_qsa_tok_builder   builder; // SCORED only
    qwen4_qsa_tok_shape     list;    // the own lists
    qwen4_qsa_tok_f_shape   f;       // the form
    qwen4_qsa_tok_ws_layout ws;      // the workspace: the own lists, n_t, the fault word, the builder counters, the part of the form
    float                   scale;
};

static inline bool qwen4_qsa_tok_op_i32(const ggml_tensor * t, int64_t ne0, int64_t ne1) {
    return t->type == GGML_TYPE_I32 && ggml_is_contiguous(t) && t->ne[0] == ne0 && t->ne[1] == ne1 && t->ne[2] == 1 && t->ne[3] == 1;
}

// nullptr and the plan of op dst when the launch takes it, else why not (plan untouched). Every value is checked here, not only by the
// constructor of the op: the op params of a tensor can be set after it was made.
static inline const char * qwen4_qsa_tok_op_refusal(const ggml_tensor * dst, qwen4_qsa_tok_op_plan & plan) {
    if (!ggml_qwen4_is_qsa_tok(dst)) {
        return "not a qwen4.qsa_tok op";
    }
    const ggml_tensor * q          = dst->src[0];
    const ggml_tensor * k          = dst->src[1];
    const ggml_tensor * v          = dst->src[2];
    const ggml_tensor * pool_range = dst->src[3];
    const ggml_tensor * pool_idxs  = dst->src[4];
    const ggml_tensor * tail_idxs  = dst->src[5];
    const ggml_tensor * top_k      = dst->src[6];
    if (!q || !k || !v || !pool_range || !pool_idxs || !tail_idxs) {
        return "an input is missing";
    }
    const int32_t mode = ggml_get_op_params_i32(dst, ggml_qwen4_qsa_tok_slot_mode);
    if (mode == GGML_QWEN4_QSA_TOK_SCORED) {
        if (!top_k) {
            return "SCORED without picks";
        }
    } else if (mode == GGML_QWEN4_QSA_TOK_ROWS_ONLY) {
        if (top_k) {
            return "ROWS_ONLY with picks";
        }
    } else {
        return "unknown list mode";
    }
    const qwen4_qsa_tok_form form = qwen4_qsa_tok_form_from_param(ggml_get_op_params_i32(dst, ggml_qwen4_qsa_tok_slot_form));
    if (form == QWEN4_QSA_TOK_FORM_N) {
        return "unknown form";
    }
    if (form == QWEN4_QSA_TOK_FORM_OM) {
        return "Om is the oracle of the tests, not a form of the op";
    }
    if (q->type != GGML_TYPE_F32 || !ggml_is_contiguous(q) || q->ne[3] != 1) {
        return "q is not F32 [D, n_head, n_tok] contiguous";
    }
    if (dst->type != GGML_TYPE_F32 || !ggml_is_contiguous(dst) || !ggml_are_same_shape(dst, q)) {
        return "the output is not F32 of the shape of q, contiguous";
    }
    const int64_t n_tok = q->ne[2];
    if ((k->type != GGML_TYPE_Q8_0 && k->type != GGML_TYPE_F16) || k->ne[0] != q->ne[0] || k->ne[3] != 1 ||
            k->nb[0] != ggml_type_size(k->type) || k->nb[1] != ggml_row_size(k->type, k->ne[0])) {
        return "k is not a Q8_0 or F16 window of rows of D values";
    }
    if (v->type != k->type || !ggml_are_same_shape(v, k) || v->nb[0] != k->nb[0] || v->nb[1] != k->nb[1] || v->nb[2] != k->nb[2]) {
        return "v has another type, shape or strides than k";
    }
    if (!qwen4_qsa_tok_op_i32(pool_range, 2, n_tok)) {
        return "pool_range is not I32 [2, n_tok] contiguous";
    }
    if (!qwen4_qsa_tok_op_i32(pool_idxs, pool_idxs->ne[0], pool_idxs->ne[1])) {
        return "pool_idxs is not I32 [kpool, n_pool] contiguous";
    }
    if (!qwen4_qsa_tok_op_i32(tail_idxs, tail_idxs->ne[0], n_tok)) {
        return "tail_idxs is not I32 [n_tail, n_tok] contiguous";
    }
    const int32_t n_top = ggml_get_op_params_i32(dst, ggml_qwen4_qsa_tok_slot_n_top);
    if (top_k && !qwen4_qsa_tok_op_i32(top_k, n_top, n_tok)) {
        return "top_k is not I32 [n_top, n_tok] contiguous";
    }
    qwen4_qsa_tok_op_plan p;
    p.mode  = mode;
    p.form  = form;
    p.scale = ggml_get_op_params_f32(dst, ggml_qwen4_qsa_tok_slot_scale);
    // the constructor refuses a nonfinite scale, but the op params can be set after the op was made
    if (!std::isfinite(p.scale)) {
        return "the scale is not finite";
    }
    p.list  = { n_tok, k->ne[2], pool_idxs->ne[1], pool_idxs->ne[0], tail_idxs->ne[0], n_top,
                ggml_get_op_params_i32(dst, ggml_qwen4_qsa_tok_slot_n_pack) };
    const int32_t builder = ggml_get_op_params_i32(dst, ggml_qwen4_qsa_tok_slot_builder);
    if (mode == GGML_QWEN4_QSA_TOK_SCORED) {
        // with the builder counters (the fault and the dup / overlap counts of the call)
        const char * why = qwen4_qsa_tok_build_refusal(p.list, builder, true, true);
        if (why != nullptr) {
            return why;
        }
        p.builder = (qwen4_qsa_tok_builder) builder;
    } else {
        if (builder != -1) {
            return "ROWS_ONLY takes no builder";
        }
        const char * why = qwen4_qsa_tok_dz_refusal(p.list);
        if (why != nullptr) {
            return why;
        }
        p.builder = QWEN4_QSA_TOK_BUILDER_V4; // not used
    }
    p.f.n_tok      = n_tok;
    p.f.n_head     = q->ne[1];
    p.f.n_head_kv  = k->ne[1];
    p.f.head_dim   = q->ne[0];
    p.f.q8         = k->type == GGML_TYPE_Q8_0;
    p.f.row_bytes  = (int64_t) k->nb[1];
    p.f.cell_bytes = (int64_t) k->nb[2];
    p.f.n_kv       = k->ne[2];
    p.f.n_pack     = p.list.n_pack;
    const char * why = qwen4_qsa_tok_ws_plan(p.f, form, p.ws);
    if (why != nullptr) {
        return why;
    }
    plan = p;
    return nullptr;
}

// qwen4.qsa_ws_alloc: the bytes of the workspace behind the output of op dst (the size of the plan of its launch): 0 for another op, an
// op without the flag of the slot or an op the plan refuses. The allocation size, the grant and the launch tail all take this size.
static inline int64_t qwen4_qsa_tok_op_ws_bytes(const ggml_tensor * dst) {
    if (!ggml_qwen4_is_qsa_tok(dst) || ggml_get_op_params_i32(dst, ggml_qwen4_qsa_tok_slot_ws) == 0) {
        return 0;
    }
    qwen4_qsa_tok_op_plan p;
    return qwen4_qsa_tok_op_refusal(dst, p) == nullptr ? p.ws.size : 0;
}
