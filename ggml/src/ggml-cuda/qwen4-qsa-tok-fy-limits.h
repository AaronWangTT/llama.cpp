#pragma once

// The limits of the Y forms of the per-token attention F (qwen4-qsa-tok-fy.cu), host only (no HIP), so that a CPU test
// (test-qwen4-qsa-tok-fy-limits) checks the same function as the launcher uses.
// The Y forms run F in two kernels: one writes the S of every step of every (token, KV head) to an S buffer (128 f32 per step: the 8
// columns of the 16 lanes that own them), the other runs the softmax and PV of the steps from it. They differ in the PV kernel only:
// Yp1 (2 warps per CTA, 4 CTAs per (token, KV head)), Yb2 (the same with branch-free step bodies), SW4 (4 warps per CTA, 2 CTAs, the
// softmax of a segment of 8 steps staged in LDS).

#include "qwen4-qsa-tok-limits.h"

// the ids of the Y forms in their hook and launcher; qwen4_qsa_tok_fy_global gives the id of the same form in qwen4_qsa_tok_form
enum qwen4_qsa_tok_fy_form : int {
    QWEN4_QSA_TOK_FY_YP1 = 0,
    QWEN4_QSA_TOK_FY_YB2 = 1,
    QWEN4_QSA_TOK_FY_SW4 = 2,
};

// f32 of the S buffer per (token, KV head, step of 16 rows)
static constexpr int64_t QWEN4_QSA_TOK_FY_SL = 128;

// the form id of Y form f for qwen4_qsa_tok_f_refusal / qwen4_qsa_tok_f_ws_bytes, or -1 when f is not a Y form id
static inline int qwen4_qsa_tok_fy_global(int f) {
    switch (f) {
        case QWEN4_QSA_TOK_FY_YP1: return QWEN4_QSA_TOK_FORM_YP1;
        case QWEN4_QSA_TOK_FY_YB2: return QWEN4_QSA_TOK_FORM_YB2;
        case QWEN4_QSA_TOK_FY_SW4: return QWEN4_QSA_TOK_FORM_SW4;
        default:                   return -1;
    }
}

// nullptr when Y form f (QWEN4_QSA_TOK_FY_*; any other value is refused) takes the shape, else why it does not: the limits of every
// form of F, then those of the Y forms (qwen4_qsa_tok_f_refusal of the form's id)
static inline const char * qwen4_qsa_tok_fy_refusal(const qwen4_qsa_tok_f_shape & s, int f) {
    const int g = qwen4_qsa_tok_fy_global(f);
    if (g < 0) {
        return "unknown Y form";
    }
    return qwen4_qsa_tok_f_refusal(s, g);
}

// f32 of the S buffer of Y form f for the shape: [n_tok][n_head_kv][n_pack / 16][QWEN4_QSA_TOK_FY_SL]; -1 when the form refuses it
static inline int64_t qwen4_qsa_tok_fy_sbuf_floats(const qwen4_qsa_tok_f_shape & s, int f) {
    const int g = qwen4_qsa_tok_fy_global(f);
    if (g < 0) {
        return -1;
    }
    const int64_t bytes = qwen4_qsa_tok_f_ws_bytes(s, g);
    return bytes < 0 ? -1 : bytes / (int64_t) sizeof(float);
}

// Test only: the witness of the Y kernels (the int32 words of wit in qwen4_qsa_tok_fy): which K / V rows the kernels loaded and which
// kernels ran. The caller sets the words before the call; the kernels write only these records:
//   [0] the identity of the S kernel, [1] the identity of the PV kernel (qwen4_qsa_tok_fy_wit_id), [2] / [3] the number of K / V row
//   loads of key slots >= n_pack (no record of their own);
//   K (qwen4_qsa_tok_fy_wit_k) per (token t, KV head h, key slot j < n_pack, half-wave lh): the cell of the row, the bits of its 4 parts
//   loaded (Q8_0: 68 bytes each, F16: 128 bytes each);
//   V (qwen4_qsa_tok_fy_wit_v) per (t, h, slab p of 32 dims, j): the cell of the row, the number of loads.
//   The cell is QWEN4_QSA_TOK_FY_WIT_BADROW for an address that is not the row of KV head h of a cell.
static constexpr int64_t QWEN4_QSA_TOK_FY_WIT_HDR    = 4;
static constexpr int     QWEN4_QSA_TOK_FY_WIT_S      = 16; // the identity of the S kernel: not a form id of F
static constexpr int32_t QWEN4_QSA_TOK_FY_WIT_BADROW = INT32_MIN;
static constexpr int     QWEN4_QSA_TOK_FY_N_SLAB     = 8;

// the identity word of a kernel: its form id of F (the S kernel: QWEN4_QSA_TOK_FY_WIT_S) and the KV type
static inline QWEN4_QSA_TOK_HD int32_t qwen4_qsa_tok_fy_wit_id(int id, bool q8) {
    return id | (q8 ? 0x100 : 0x200);
}

// the words of the witness of a shape that the forms take
static inline int64_t qwen4_qsa_tok_fy_wit_words(const qwen4_qsa_tok_f_shape & s) {
    return QWEN4_QSA_TOK_FY_WIT_HDR + s.n_tok*s.n_head_kv*s.n_pack*(2*2 + QWEN4_QSA_TOK_FY_N_SLAB*2);
}

// the first word of the K record of (t, h, j, lh) and of the V record of (t, h, p, j)
static inline QWEN4_QSA_TOK_HD int64_t qwen4_qsa_tok_fy_wit_k(int n_head_kv, int n_pack, int t, int h, int j, int lh) {
    return QWEN4_QSA_TOK_FY_WIT_HDR + (((int64_t) t*n_head_kv + h)*n_pack + j)*4 + 2*lh;
}
static inline QWEN4_QSA_TOK_HD int64_t qwen4_qsa_tok_fy_wit_v(int n_tok, int n_head_kv, int n_pack, int t, int h, int p, int j) {
    return QWEN4_QSA_TOK_FY_WIT_HDR + (int64_t) n_tok*n_head_kv*n_pack*4 + ((((int64_t) t*n_head_kv + h)*QWEN4_QSA_TOK_FY_N_SLAB + p)*n_pack + j)*2;
}
