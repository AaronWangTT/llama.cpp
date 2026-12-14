#pragma once

// The workspace of one call of the per-token attention qwen4.qsa_tok, host only (no HIP), so that a CPU test
// (test-qwen4-qsa-tok-ws) checks the same function as the allocation size, the grant and the launch tail will use; no op and no graph
// use it yet. The parts, in this order, each rounded up to QWEN4_QSA_TOK_WS_ALIGN bytes: the own lists rows I32 [n_pack, n_tok] and
// their lengths n_t I32 [n_tok] (the builder writes them, the form reads them), the list fault word I32 [n_tok] (the host reads it at
// the call's synchronization), the builder counters I32 [QWEN4_QSA_TOK_WS_N_CNT], then the part of the form (qwen4_qsa_tok_f_ws_bytes:
// the S buffer of the Y forms, the f16 planes of gf4n).

#include "qwen4-qsa-tok-limits.h"

// the alignment of every part (QWEN4_QSA_WS_ALIGN of the workspace tail)
static constexpr int64_t QWEN4_QSA_TOK_WS_ALIGN = 256;
// the counters of the builders (QWEN4_QSA_TOK_CNT_N)
static constexpr int64_t QWEN4_QSA_TOK_WS_N_CNT = 4;
// no part is larger: a shape past it is refused, so that no size wraps
static constexpr int64_t QWEN4_QSA_TOK_WS_MAX_PART = int64_t(1) << 50;

// The launchers of the Y forms and of the body forms number their forms locally; the op keeps the GLOBAL id (qwen4_qsa_tok_form) and
// converts with this one table in both directions, never by a cast: a raw local id 2 of the Y launcher would be Yp1, not SW4.
enum qwen4_qsa_tok_family : int {
    QWEN4_QSA_TOK_FAMILY_FS   = 0, // Om and Form S: their launcher takes the global ids
    QWEN4_QSA_TOK_FAMILY_Y    = 1, // Yp1 0, Yb2 1, SW4 2
    QWEN4_QSA_TOK_FAMILY_BODY = 2, // w2qBm 0, pwBm 1
    QWEN4_QSA_TOK_FAMILY_GF   = 3, // gf4n 0
};

struct qwen4_qsa_tok_form_local {
    qwen4_qsa_tok_family family;
    int                  local;
};

// by global form id
static constexpr qwen4_qsa_tok_form_local QWEN4_QSA_TOK_FORM_LOCAL[QWEN4_QSA_TOK_FORM_N] = {
    { QWEN4_QSA_TOK_FAMILY_FS,   QWEN4_QSA_TOK_FORM_OM }, { QWEN4_QSA_TOK_FAMILY_FS,   QWEN4_QSA_TOK_FORM_SM },
    { QWEN4_QSA_TOK_FAMILY_Y,    0 }, { QWEN4_QSA_TOK_FAMILY_Y,    1 }, { QWEN4_QSA_TOK_FAMILY_Y, 2 },
    { QWEN4_QSA_TOK_FAMILY_BODY, 0 }, { QWEN4_QSA_TOK_FAMILY_BODY, 1 },
    { QWEN4_QSA_TOK_FAMILY_GF,   0 },
};

// the global form id of local id `local` of launcher family `family`, QWEN4_QSA_TOK_FORM_N when the family has no such form
static inline qwen4_qsa_tok_form qwen4_qsa_tok_form_global(int family, int local) {
    for (int f = 0; f < QWEN4_QSA_TOK_FORM_N; ++f) {
        if (QWEN4_QSA_TOK_FORM_LOCAL[f].family == family && QWEN4_QSA_TOK_FORM_LOCAL[f].local == local) {
            return (qwen4_qsa_tok_form) f;
        }
    }
    return QWEN4_QSA_TOK_FORM_N;
}

// the form id in an op param (int32): QWEN4_QSA_TOK_FORM_N for a value that is no form
static inline qwen4_qsa_tok_form qwen4_qsa_tok_form_from_param(int32_t v) {
    return v >= 0 && v < QWEN4_QSA_TOK_FORM_N ? (qwen4_qsa_tok_form) v : QWEN4_QSA_TOK_FORM_N;
}

// byte offsets of the parts from the start of the workspace, and its size (a multiple of QWEN4_QSA_TOK_WS_ALIGN)
struct qwen4_qsa_tok_ws_layout {
    int64_t rows;
    int64_t n_t;
    int64_t fault;
    int64_t cnt;
    int64_t form;
    int64_t size;
};

static inline int64_t qwen4_qsa_tok_ws_pad(int64_t n) {
    return (n + QWEN4_QSA_TOK_WS_ALIGN - 1) / QWEN4_QSA_TOK_WS_ALIGN * QWEN4_QSA_TOK_WS_ALIGN;
}

// nullptr and the layout of the workspace when form f takes the shape (qwen4_qsa_tok_f_refusal), else why not, the layout untouched.
// The form takes a global id only: an int (a local id) does not convert to it. The -1 of qwen4_qsa_tok_f_ws_bytes is a refusal before
// any size is formed; a part past QWEN4_QSA_TOK_WS_MAX_PART is refused, so the int64 sums cannot wrap.
static inline const char * qwen4_qsa_tok_ws_plan(const qwen4_qsa_tok_f_shape & s, qwen4_qsa_tok_form f, qwen4_qsa_tok_ws_layout & ws) {
    const char * r = qwen4_qsa_tok_f_refusal(s, f);
    if (r != nullptr) {
        return r;
    }
    const int64_t form = qwen4_qsa_tok_f_ws_bytes(s, f);
    if (form < 0) {
        return "the form part is refused";
    }
    // the refusal took the shape: 0 <= n_tok <= INT_MAX, 0 <= n_pack <= INT_MAX - 15
    if (s.n_tok > 0 && s.n_pack > QWEN4_QSA_TOK_WS_MAX_PART / 4 / s.n_tok) {
        return "the own lists are larger than 2^50 bytes";
    }
    if (form > QWEN4_QSA_TOK_WS_MAX_PART) {
        return "the part of the form is larger than 2^50 bytes";
    }
    qwen4_qsa_tok_ws_layout w;
    w.rows  = 0;
    w.n_t   = w.rows  + qwen4_qsa_tok_ws_pad(s.n_pack*s.n_tok*4);
    w.fault = w.n_t   + qwen4_qsa_tok_ws_pad(s.n_tok*4);
    w.cnt   = w.fault + qwen4_qsa_tok_ws_pad(s.n_tok*4);
    w.form  = w.cnt   + qwen4_qsa_tok_ws_pad(QWEN4_QSA_TOK_WS_N_CNT*4);
    w.size  = w.form  + qwen4_qsa_tok_ws_pad(form);
    ws = w;
    return nullptr;
}
