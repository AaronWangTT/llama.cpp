#pragma once

#include "common.cuh"
#include "qwen4-qsa-tok-limits.h"

#if defined(GGML_USE_HIP) && defined(GGML_HIP_GFX1103_FAST)
// The own list of each token for a per-token QSA attention: the members of its picks with the pool ids ascending (members in member
// order), then its live tails from k = n_tail - 1 down to k = 0. With the k-pool layout of qwen4exp this is position order
// (test-qwen4-kpool-layout). A pick p is valid when it is in the pool range [p0, p0 + nv) of its token; the score of a pick does not
// matter (a visible NaN or -inf pick is kept). Any other pool of the table (masked, padding) and -1 are fill; an id outside the table
// that is not -1 is not read and is a RANGE fault (qwen4_qsa_tok_pick_out).
// A member must be a cell in [0, n_kv); a tail slot holds a cell in [0, n_kv) or the n_kv sentinel, the cells first.
// Inputs: top_k I32 [n_top, n_tok], pool_range I32 [2, n_tok] ({p0, nv}), pool_idxs I32 [kpool, n_pool], tail_idxs I32 [n_tail, n_tok].
// Outputs: rows I32 [n_pack, n_tok] (the list, then -1), n_t I32 [n_tok] (the list length), fault I32 [n_tok] (QWEN4_QSA_TOK_FAULT_*
// bits, 0 for a right list), and optional: mask F16 [n_pack, n_tok] (0 for the list entries, -inf after), kv_max I32 [n_tok] (the list
// length padded to 256), counters I32 [QWEN4_QSA_TOK_CNT_N] (added).

// list faults of a token; the list is still written from the valid parts
enum {
    QWEN4_QSA_TOK_FAULT_RANGE  = 1,  // p0 < 0, nv < 0 or p0 + nv > n_pool; or a pick that is neither -1 nor a pool of [0, n_pool)
    QWEN4_QSA_TOK_FAULT_SHORT  = 2,  // fewer than min(nv, n_top) distinct picks in [p0, p0 + nv)
    QWEN4_QSA_TOK_FAULT_DUP    = 4,  // a pick in [p0, p0 + nv) twice
    QWEN4_QSA_TOK_FAULT_MEMBER = 8,  // a member of a picked pool that is not a cell in [0, n_kv) (the n_kv sentinel, -1)
    QWEN4_QSA_TOK_FAULT_TAIL   = 16, // a tail slot that is neither a cell in [0, n_kv) nor the n_kv sentinel, or a cell after a sentinel
    QWEN4_QSA_TOK_FAULT_PACK   = 32, // the list is longer than n_pack
    QWEN4_QSA_TOK_FAULT_EMPTY  = 64, // the list is empty
    QWEN4_QSA_TOK_FAULT_ROWS   = 128, // (dz list) more than n_top visible pools: only the first n_top are listed, the list must not be used
};

// every fault is a bit of its own (a new fault joins this list)
static constexpr int QWEN4_QSA_TOK_FAULTS[] = {
    QWEN4_QSA_TOK_FAULT_RANGE, QWEN4_QSA_TOK_FAULT_SHORT, QWEN4_QSA_TOK_FAULT_DUP, QWEN4_QSA_TOK_FAULT_MEMBER,
    QWEN4_QSA_TOK_FAULT_TAIL, QWEN4_QSA_TOK_FAULT_PACK, QWEN4_QSA_TOK_FAULT_EMPTY, QWEN4_QSA_TOK_FAULT_ROWS,
};
static constexpr bool qwen4_qsa_tok_faults_distinct() {
    int seen = 0;
    for (const int f : QWEN4_QSA_TOK_FAULTS) {
        if (f <= 0 || (f & (f - 1)) != 0 || (seen & f) != 0) {
            return false;
        }
        seen |= f;
    }
    return true;
}
static_assert(qwen4_qsa_tok_faults_distinct(), "each list fault is one bit, and no two faults share it");

// counters over the tokens: cells twice in the pool part or twice in the tail part of a list, tail cells that are also in the pool
// part, list entries whose cell is not above the cell before (information: lists of cells that do not rise are legal), and tokens
// with a list fault
enum {
    QWEN4_QSA_TOK_CNT_DUP     = 0,
    QWEN4_QSA_TOK_CNT_OVERLAP = 1,
    QWEN4_QSA_TOK_CNT_NONRISE = 2,
    QWEN4_QSA_TOK_CNT_FAULT   = 3,
    QWEN4_QSA_TOK_CNT_N       = 4,
};

// nullptr after the launch on the stream (nothing is launched for 0 tokens); else why nothing was launched (outputs untouched):
// qwen4_qsa_tok_build_refusal (with check false only the memory limits; check false is for the fail-before cases of the test), a
// device that does not run wave32, a null pointer of a non-empty input or output, or a pool_idxs that is not 16-byte aligned for
// kpool 4. The caller passes device buffers of the shape's extents on the stream's device, the outputs not overlapping each other or
// an input.
const char * qwen4_qsa_tok_build(qwen4_qsa_tok_builder b, const qwen4_qsa_tok_shape & s, bool check,
        const int32_t * top_k, const int32_t * pool_range, const int32_t * pool_idxs, const int32_t * tail_idxs,
        int32_t * rows, int32_t * n_t, int32_t * fault, half * mask, int32_t * kv_max, int32_t * counters, cudaStream_t stream);
#endif // defined(GGML_USE_HIP) && defined(GGML_HIP_GFX1103_FAST)
