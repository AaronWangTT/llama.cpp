#pragma once

// The limits of the d0 parts of the per-token attention F, host only (no HIP), so that a CPU test (test-qwen4-qsa-tok-d0) checks the
// same functions as the launchers use:
//   - the dz list (ROWS_ONLY): the own list of a token from its pool range alone, without picks and scores: the members of every
//     visible own pool, then the live tails. It is the list of the own-list builders when every visible pool is picked, so it is right
//     only while a token sees at most n_top pools.
//   - the gf4n form: K and V of the window are converted once to f16 planes (2 KiB per cell), then one warp per (token, KV head). Its
//     limits and workspace bytes are those of QWEN4_QSA_TOK_FORM_GF (qwen4_qsa_tok_f_refusal, qwen4_qsa_tok_f_ws_bytes).

#include "qwen4-qsa-tok-limits.h"

// the dz list: one warp per token, QWEN4_QSA_TOK_DZ_TPB tokens per block, the tails in one wave32 ballot
static constexpr int     QWEN4_QSA_TOK_DZ_TPB      = 8;
static constexpr int64_t QWEN4_QSA_TOK_DZ_MAX_TAIL = 32;

// the token of warp y of block blk of the dz kernel, in int64 (the last one is n_blk*8 - 1 <= INT_MAX for n_tok <= INT_MAX)
static inline QWEN4_QSA_TOK_HD int64_t qwen4_qsa_tok_dz_token(unsigned int blk, unsigned int y) {
    return (int64_t) blk*QWEN4_QSA_TOK_DZ_TPB + y;
}

// the first entry of a row that lane fills with -1 after a list of n_w entries; int64: n_w may be close to INT_MAX
static inline QWEN4_QSA_TOK_HD int64_t qwen4_qsa_tok_dz_fill_start(int n_w, int lane) {
    return (int64_t) n_w + lane;
}

// nullptr when the dz list kernel takes the shape (n_top is the most pools a token may see), else why it does not. Every limit is a
// memory or address limit of the kernel or the length of the longest right list, so there is no unchecked mode.
static inline const char * qwen4_qsa_tok_dz_refusal(const qwen4_qsa_tok_shape & s) {
    if (s.n_tok < 0 || s.n_kv < 0 || s.n_pool < 0 || s.kpool < 0 || s.n_tail < 0 || s.n_top < 0 || s.n_pack < 0) {
        return "a negative extent";
    }
    if (s.n_tok > INT_MAX || s.n_kv > INT_MAX || s.n_pool > INT_MAX || s.n_top > INT_MAX || s.n_pack > INT_MAX) {
        return "an extent past INT_MAX (int kernel arguments)";
    }
    if (s.kpool < 1 || s.kpool > 4) {
        return "kpool out of [1, 4] (one int4 of members per pool)";
    }
    if (s.n_tail > QWEN4_QSA_TOK_DZ_MAX_TAIL) {
        return "n_tail > 32 (one wave32 ballot)";
    }
    if (s.n_top < 1) {
        return "n_top < 1";
    }
    if (s.n_kv < 1) {
        return "n_kv < 1";
    }
    // the extents are at most INT_MAX here: no int64 overflow
    if (s.kpool*s.n_top + s.n_tail > s.n_pack) {
        return "kpool*n_top + n_tail > n_pack (list capacity)";
    }
    return nullptr;
}

// the blocks of 4 cells of the gf4n planes for a window of n_kv cells (a shape gf4n takes): the cells rounded up to 16. The planes are
// K and V of 2 KV heads, 1024 halves per block: qwen4_qsa_tok_f_ws_bytes(s, QWEN4_QSA_TOK_FORM_GF) bytes.
static inline int64_t qwen4_qsa_tok_gf_blocks(int64_t n_kv) {
    return 4*((n_kv + 15) / 16);
}

// gf4n: one warp per (token, KV head), QWEN4_QSA_TOK_GF_TPB tokens per block; block b runs KV head b % 2 of the tokens of group b / 2
static constexpr int QWEN4_QSA_TOK_GF_TPB = 8;

// the blocks of gf4n for n_tok tokens (n_tok <= INT_MAX: at most 2^29)
static inline int64_t qwen4_qsa_tok_gf_grid(int64_t n_tok) {
    return 2*((n_tok + QWEN4_QSA_TOK_GF_TPB - 1) / QWEN4_QSA_TOK_GF_TPB);
}

// the token of warp y of block blk of gf4n, in int64
static inline QWEN4_QSA_TOK_HD int64_t qwen4_qsa_tok_gf_token(unsigned int blk, unsigned int y) {
    return (int64_t) (blk / 2)*QWEN4_QSA_TOK_GF_TPB + y;
}
