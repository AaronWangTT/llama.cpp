#pragma once

// The limits of the body forms of the per-token attention F (qwen4-qsa-tok-body.cu), host only (no HIP), so that a CPU test
// (test-qwen4-qsa-tok-body-limits) checks the same function as the launcher uses. The limits are the rows of the forms
// QWEN4_QSA_TOK_FORM_W2 / _PW in qwen4_qsa_tok_f_refusal.

#include "qwen4-qsa-tok-limits.h"

enum qwen4_qsa_tok_body_form : int {
    QWEN4_QSA_TOK_BODY_W2 = 0, // w2qBm: two warps per (token, KV head) split the steps, 4 tokens per block
    QWEN4_QSA_TOK_BODY_PW = 1, // pwBm: one warp per (token, KV head), 8 tokens per block, CU mode
};

// tokens per block of each body form
static constexpr int QWEN4_QSA_TOK_BODY_W2_TOK = 4;
static constexpr int QWEN4_QSA_TOK_BODY_PW_TOK = 8;

// nullptr when body form f (QWEN4_QSA_TOK_BODY_W2 or _PW; any other value is refused) takes the shape, else why it does not
static inline const char * qwen4_qsa_tok_body_refusal(const qwen4_qsa_tok_f_shape & s, int f) {
    if (f != QWEN4_QSA_TOK_BODY_W2 && f != QWEN4_QSA_TOK_BODY_PW) {
        return "unknown body form";
    }
    return qwen4_qsa_tok_f_refusal(s, f == QWEN4_QSA_TOK_BODY_W2 ? QWEN4_QSA_TOK_FORM_W2 : QWEN4_QSA_TOK_FORM_PW);
}

// The witness of the test-only WIT instances of the body forms (qwen4_qsa_tok_body with wit), int32 words:
//   [0] the identity word of the kernel that ran, qwen4_qsa_tok_body_wit_id(global form id of F); [1] the blocks that ran;
//   [2] loads without a record (a step at or past ceil(n_pack / 16), a token past n_tok): 0; [3] not written;
//   [4 ...] per token t, KV head h, step s < ceil(n_pack / 16), row r of the step, phase ph (K dims 0-127, 128-255, V dims 0-127,
//   128-255) and part pl of the phase (68 bytes each), two words (low, high) of an int64: the byte offset of the address of the load from
//   the K (phases 0, 1) or V (2, 3) pointer of the call, -1 when nothing was loaded. A load that the form does not make keeps the value
//   of the caller.
// The blocks add to [1] and [2], so qwen4_qsa_tok_body sets both to 0 on its stream before it launches the WIT instances.
enum {
    QWEN4_QSA_TOK_BODY_WIT_ID     = 0,
    QWEN4_QSA_TOK_BODY_WIT_BLOCKS = 1,
    QWEN4_QSA_TOK_BODY_WIT_FAR    = 2,
    QWEN4_QSA_TOK_BODY_WIT_HEAD   = 4,
};

// the identity word: the global form id of F and the type of K / V (8 = GGML_TYPE_Q8_0, the only one of the body forms)
static inline QWEN4_QSA_TOK_HD int32_t qwen4_qsa_tok_body_wit_id(int form) {
    return int32_t(0x4B350000u | uint32_t(form) << 8 | 8u);
}

// the first word of the record of the load of (t, h, s, r, ph, pl), S = ceil(n_pack / 16)
static inline QWEN4_QSA_TOK_HD size_t qwen4_qsa_tok_body_wit_at(int t, int h, int s, int r, int ph, int pl, int S) {
    return QWEN4_QSA_TOK_BODY_WIT_HEAD + 2*(((((size_t) t*2 + h)*S + s)*16 + r)*8 + ph*2 + pl);
}

// the words of the witness of a shape that body form f takes, -1 for a refused shape
static inline int64_t qwen4_qsa_tok_body_wit_words(const qwen4_qsa_tok_f_shape & s, int f) {
    if (qwen4_qsa_tok_body_refusal(s, f) != nullptr) {
        return -1;
    }
    return QWEN4_QSA_TOK_BODY_WIT_HEAD + s.n_tok*2*((s.n_pack + 15)/16)*256;
}
