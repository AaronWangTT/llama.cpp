#pragma once

// qwen4exp, the reserve of the per-token attention qwen4.qsa_tok (class F): the topologies a context of class F can reach,
// each reserved once with a pinned class, and the rules a pinned reserve state gives the class of its graph. Header-only and internal:
// llama_memory_hybrid_idx::init_full_alt makes the reserve states, the qwen4exp graph reads the pin and the selector rule, the tests use
// it directly.

#include "llama-memory-hybrid-idx.h"

#include "ggml-qwen4-qsa.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

// The selector of a SCORED graph (qwen4exp, build_qsa_sel) by the shape of its ubatch - n_tokens tokens, n_pool padded pools, n_top picks:
// below ggml_qwen4_qsa_vec_max_t tokens the vector indexer or qwen4.qsa_kcompact; from LLAMA_QSA_SEL_TOPK_MIN_T tokens on, at n_pool >=
// max(LLAMA_QSA_SEL_TOPK_MIN_POOL, 4 n_top), the fused top-k indexer qwen4.qsa_indexer_topk (no score); else the score of
// qwen4.qsa_indexer and ggml_top_k. The switches of the paths (cparams, kperf entries, the device) come on top. The graph and the
// reserve both read the shape part here; the paths build other nodes, so the reserve takes a graph of each one.
static constexpr int64_t LLAMA_QSA_SEL_TOPK_MIN_T    = 8;
static constexpr int64_t LLAMA_QSA_SEL_TOPK_MIN_POOL = 2048;

static inline bool llama_qsa_sel_topk_shape(int64_t n_tokens, int64_t n_pool, int64_t n_top) {
    return n_tokens >= LLAMA_QSA_SEL_TOPK_MIN_T && n_pool >= std::max<int64_t>(LLAMA_QSA_SEL_TOPK_MIN_POOL, 4*n_top);
}

// whether the selector of a SCORED graph tries the fused top-k indexer (qwen4exp_try_qsa_custom): its switches (topk_on: fused
// TOP_K_MASK, no eval callback, the entry qwen4.qsa_indexer_topk on and the lossy qwen4.qsa_indexer_wmma off), the shape and at most
// ggml_qwen4_qsa_indexer_topk_max_k picks (the HIP device takes no more). supports_op of the device still comes on top. Else, from
// ggml_qwen4_qsa_vec_max_t tokens on, the selector is the score path. The reserve list splits its graphs by the shape alone
// (llama_qsa_tok_reserve_topk); a graph whose selector refuses the top-k indexer is built through the probe as the score path it is.
static inline bool llama_qsa_sel_topk(int64_t n_tokens, int64_t n_pool, int64_t n_top, bool topk_on) {
    return topk_on && llama_qsa_sel_topk_shape(n_tokens, n_pool, n_top) && n_top <= ggml_qwen4_qsa_indexer_topk_max_k;
}

// Where the builder of a qwen4.qsa_tok call (class F) reads the pool range {p0, nv} of each token, the rule of qwen4exp's probe and graph:
// ROWS_ONLY and a SCORED selector that takes the I32 range (qwen4.qsa_indexer, qwen4.qsa_indexer_topk) share the pool-mask input;
// a SCORED selector on the F16 pool mask that is the stock lightning indexer + TOP_K (T >= 8 below the top-k indexer's shape, where
// qwen4.qsa_indexer takes no T >= 8 without the lossy qwen4.qsa_indexer_wmma) gives the op an own I32 [2, T] range input, filled as the
// ROWS_ONLY range. The builders take a pick only inside [p0, p0 + nv), so the picks of masked pools that TOP_K returns when a token sees
// fewer than n_top pools are fill. Any other SCORED selector: no range, the probe refuses (class U).
enum llama_qsa_tok_range : uint8_t {
    LLAMA_QSA_TOK_RANGE_NONE = 0,
    LLAMA_QSA_TOK_RANGE_MASK = 1, // the pool-mask input is the I32 range
    LLAMA_QSA_TOK_RANGE_OWN  = 2, // an own I32 range input of qwen4.qsa_tok next to the F16 pool mask of the stock selector
};

static inline llama_qsa_tok_range llama_qsa_tok_range_of(bool rows_only, bool sel_range, bool sel_stock) {
    if (rows_only || sel_range) {
        return LLAMA_QSA_TOK_RANGE_MASK;
    }
    return sel_stock ? LLAMA_QSA_TOK_RANGE_OWN : LLAMA_QSA_TOK_RANGE_NONE;
}

// qwen4.mtp_eh_pairs (qwen4exp's MTP graph): eh_proj in products of g = LLAMA_QWEN4_EH_MAX_COLS / hc tokens; from g tokens on the
// tokens after the last full group take their own product and a concat - another topology than a T without remainder
static constexpr int64_t LLAMA_QWEN4_EH_MAX_COLS = 8; // MMVQ_MAX_BATCH_SIZE of ggml-cuda/mmvq.cuh

static inline uint32_t llama_qwen4_eh_group(int64_t hc) {
    return hc >= 1 && hc <= LLAMA_QWEN4_EH_MAX_COLS ? (uint32_t) (LLAMA_QWEN4_EH_MAX_COLS / hc) : 1;
}

// the T edges ts (ascending) of an MTP list with the eh_pairs group g: in each range (t_prev, t] of the edges also the largest T without
// remainder and the largest T with the largest remainder g - 1 (both from g tokens on), so that every T of the range with a remainder is
// at most as large in tokens, groups and remainder as an edge with a remainder, and every T without one as an edge without one
static inline std::vector<uint32_t> llama_qsa_tok_eh_edges(const std::vector<uint32_t> & ts, uint32_t g) {
    std::vector<uint32_t> out = ts;
    if (g >= 2) {
        uint32_t t_prev = 0;
        for (uint32_t t : ts) {
            const uint32_t r0 = t % g;
            if (r0 != 0 && t - r0 > t_prev && t - r0 >= g) {
                out.push_back(t - r0);
            }
            if (r0 != g - 1 && t >= r0 + 1 && t - r0 - 1 > t_prev && t - r0 - 1 >= g) {
                out.push_back(t - r0 - 1);
            }
            t_prev = t;
        }
    }
    std::sort(out.begin(), out.end());
    out.erase(std::unique(out.begin(), out.end()), out.end());
    return out;
}

// the form of a qwen4.qsa_tok call of the graph of a reserve state, as the probe of the graph asks it: the padded pool count of the
// state, n_top = min(pools, top_k / kpool), kpool - 1 tails; -1 when the call is not admitted - the selector chooses no form, or the host
// plan of the launch refuses the lists or the form (ggml_qwen4_qsa_tok_admits; such a graph is class U)
static inline int32_t llama_qsa_tok_reserve_form(const llama_qsa_tok_reserve_shape & s, uint32_t n_tokens, uint32_t n_kv, uint32_t n_pool,
        bool rows_only) {
    const int64_t np    = llama_kpool_pad(n_pool);
    const int64_t n_top = std::min<int64_t>(np, s.top_k / s.kpool);
    const int32_t mode  = rows_only ? GGML_QWEN4_QSA_TOK_ROWS_ONLY : GGML_QWEN4_QSA_TOK_SCORED;
    int32_t form    = -1;
    int32_t builder = -1;
    int32_t n_pack  = 0;
    if (!ggml_qwen4_qsa_tok_choose(n_tokens, n_kv, np, s.kpool, (int64_t) s.kpool - 1, n_top, s.q8, mode, &form, &builder, &n_pack) ||
            !ggml_qwen4_qsa_tok_admits(n_tokens, n_kv, np, s.kpool, (int64_t) s.kpool - 1, n_top, s.q8, mode)) {
        return -1;
    }
    return form;
}

// the most complete pools, at most n_pool, with which a call of n_tokens tokens over n_kv cells in this list mode is admitted
// (llama_qsa_tok_reserve_form), 0 when none (not even one pool). Every limit of the selector and of the plan is an upper bound on a size
// that grows with the pools (the padded pools, n_top, the list stride), so the admitted pool counts are 1 .. that count: a binary search
// finds it. A reserve endpoint is clamped to it: a larger call is class U, so the largest admitted call is the largest class-F one.
static inline uint32_t llama_qsa_tok_reserve_pools(const llama_qsa_tok_reserve_shape & s, uint32_t n_tokens, uint32_t n_kv, uint32_t n_pool,
        bool rows_only) {
    if (n_pool == 0 || llama_qsa_tok_reserve_form(s, n_tokens, n_kv, 1, rows_only) < 0) {
        return 0;
    }
    if (llama_qsa_tok_reserve_form(s, n_tokens, n_kv, n_pool, rows_only) >= 0) {
        return n_pool;
    }
    uint32_t lo = 1;      // admitted
    uint32_t hi = n_pool; // not admitted
    while (hi - lo > 1) {
        const uint32_t mid = lo + (hi - lo)/2;
        if (llama_qsa_tok_reserve_form(s, n_tokens, n_kv, mid, rows_only) >= 0) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    return lo;
}

// whether the selector of a SCORED graph of n_tokens tokens with n_pool complete pools takes the fused top-k indexer
static inline bool llama_qsa_tok_reserve_topk(const llama_qsa_tok_reserve_shape & s, uint32_t n_tokens, uint32_t n_pool) {
    const int64_t np = llama_kpool_pad(n_pool);
    return llama_qsa_sel_topk_shape(n_tokens, np, std::min<int64_t>(np, s.top_k / s.kpool));
}

// the most complete pools below n_pool for which the selector of n_tokens tokens computes the score (not the fused top-k indexer), 0 when
// it takes the top-k indexer at n_pool too or at every pool count up to it. With n_top = min(padded pools, top_k / kpool) the top-k shape
// holds from one pool count on (below the budget never, above it from max(LLAMA_QSA_SEL_TOPK_MIN_POOL, 4 budget) padded pools on), so a
// binary search finds that count.
static inline uint32_t llama_qsa_tok_score_pools(const llama_qsa_tok_reserve_shape & s, uint32_t n_tokens, uint32_t n_pool) {
    if (n_pool <= 1 || !llama_qsa_tok_reserve_topk(s, n_tokens, n_pool) || llama_qsa_tok_reserve_topk(s, n_tokens, 1)) {
        return 0;
    }
    uint32_t lo = 1;      // the score
    uint32_t hi = n_pool; // the top-k indexer
    while (hi - lo > 1) {
        const uint32_t mid = lo + (hi - lo)/2;
        if (llama_qsa_tok_reserve_topk(s, n_tokens, mid)) {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    return lo;
}

// The class-F topologies of a context, each one sequence (class F has one owner). A graph of class F needs a reserved graph of the same
// nodes (its list mode and, SCORED, its selector path) that is at least as large in every part: its tokens, cells, padded pools, picks,
// list stride and the allocation of each qwen4.qsa_tok op (output and workspace). The list:
// - T: the edges of the ranges of the form selector and of the selector paths, 1, 2, 3, 4, 5, ggml_qwen4_qsa_vec_max_t - 1 and
//   ggml_qwen4_qsa_vec_max_t, LLAMA_QSA_SEL_TOPK_MIN_T - 1 and LLAMA_QSA_SEL_TOPK_MIN_T, 16, 17, T_W - 1, T_W and the largest ubatch
//   s.n_tokens (none above it), and every T of 2 .. s.rs_t_max (the replay graph of a verification ubatch has other recurrent nodes
//   than the graph of the next T past it; each T, also in the ROWS_ONLY list from s.rows_min_t on);
// - SCORED at the cells of the cache with its pools (the widest lists), then at one pool where the selector chooses another form there
//   (T 1: Yp1 below the cells of Yb2), then at the largest window at or below the gf4n cap with the pools that window holds where the
//   selector chooses another form there (gf4n from 5 tokens with Q8_0); where the pools of such a graph take the fused top-k indexer,
//   also the same graph with the most pools that still compute the score (llama_qsa_tok_score_pools);
// - ROWS_ONLY (a target only): with rows_one, T 1 at the widest lists and at the widest Yp1 lists if the form changes;
//   T >= s.rows_min_t (2, 3, 4, 7, 16, 17, T_W - 1, T_W and the largest ubatch) at the cells of the cache with the pools
//   the cells can hold and, where the form differs, at the gf4n window with the pools it holds. The k-pool mode rule takes ROWS_ONLY by
//   the pools a row SEES (at most top_k / kpool), but the lists of the graph hold every STORED pool of the sequence, which can be more;
// - an MTP draft context: SCORED only, draft graphs with outputs up to s.n_tokens, the ubatch of the reserve (a draft graph with outputs
//   has at most n_outputs_max outputs, but its tokens are limited by the ubatch only), each with llama_qsa_tok_reserve_outputs outputs
//   (llama_context reserves it once per kind of sequence: with a backend sampler, at most n_outputs_max_per_seq, and without), and the
//   T of the eh_pairs topologies (llama_qsa_tok_eh_edges with s.eh_group).
// Every endpoint (tokens, cells, pools, list mode) is clamped to the most pools that are admitted there (llama_qsa_tok_reserve_pools: the
// selector and the host plan of the launch, f.ex. n_top <= 1024 of the selector, a list stride <= 2304 of the Y forms): a call with more
// pools is class U, so the clamped graph is the largest class-F one. A shape that admits no pool count (F16 K and V above 16 tokens) is
// not a class-F topology and is left out; an entry equal to one before it is left out. Not covered (stated): the int32 counters of the
// builders (T n_pack <= INT_MAX) make the admitted pools fall with T, but only above INT_MAX / 4112 = 522248 tokens of one ubatch (n_pack
// at most 4112: kpool 4, n_top 1024, 3 tails); between two T edges there the entry of the upper edge has fewer pools than a call below it
// can have. test-qwen4-qsa-tok-reserve checks on a grid of shapes that every class-F call is covered this way (the sizes of a graph within
// one set of nodes grow with them; T-RS1 measures the buffers on the device).
static inline std::vector<llama_qsa_tok_reserve_alt> llama_qsa_tok_reserve_list(const llama_qsa_tok_reserve_shape & s) {
    std::vector<llama_qsa_tok_reserve_alt> res;
    if (s.n_tokens == 0 || s.n_kv == 0 || s.n_pool == 0 || s.kpool == 0 || s.top_k < s.kpool) {
        return res;
    }
    const uint32_t t_w  = (uint32_t) ggml_qwen4_qsa_tok_t_w;
    const uint32_t t_v  = (uint32_t) ggml_qwen4_qsa_vec_max_t;
    const uint32_t t_tk = (uint32_t) LLAMA_QSA_SEL_TOPK_MIN_T;
    // the window below the gf4n cap and the pools it holds
    const bool     win    = s.n_kv_gf > 0 && s.n_kv_gf < s.n_kv;
    const uint32_t pool_w = win ? std::max<uint32_t>(1, std::min(s.n_pool, s.n_kv_gf / s.kpool)) : 0;

    // the endpoint clamped to the most admitted pools (0: none)
    auto pools = [&](uint32_t n_tokens, uint32_t n_kv, uint32_t n_pool, bool rows_only) {
        return llama_qsa_tok_reserve_pools(s, n_tokens, n_kv, n_pool, rows_only);
    };
    // the form of the clamped endpoint, -1 when it admits no pool count
    auto form = [&](uint32_t n_tokens, uint32_t n_kv, uint32_t n_pool, bool rows_only) {
        const uint32_t p = pools(n_tokens, n_kv, n_pool, rows_only);
        return p > 0 ? llama_qsa_tok_reserve_form(s, n_tokens, n_kv, p, rows_only) : -1;
    };
    auto add = [&](uint32_t n_tokens, uint32_t n_kv, uint32_t n_pool, llama_qsa_tok_pin pin) {
        const uint32_t p = pools(n_tokens, n_kv, n_pool, pin == LLAMA_QSA_TOK_PIN_ROWS_ONLY);
        if (p == 0) {
            return;
        }
        for (const auto & a : res) {
            if (a.n_tokens == n_tokens && a.n_kv == n_kv && a.n_pool == p && a.pin == pin) {
                return;
            }
        }
        res.push_back({ n_tokens, n_kv, p, pin, s.mtp });
    };
    // a SCORED graph and, where its (clamped) pools take the fused top-k indexer, the one with the most pools that compute the score
    auto add_scored = [&](uint32_t n_tokens, uint32_t n_kv, uint32_t n_pool) {
        const uint32_t p = pools(n_tokens, n_kv, n_pool, false);
        if (p == 0) {
            return;
        }
        add(n_tokens, n_kv, p, LLAMA_QSA_TOK_PIN_SCORED);
        const uint32_t p_score = llama_qsa_tok_score_pools(s, n_tokens, p);
        if (p_score > 0) {
            add(n_tokens, n_kv, p_score, LLAMA_QSA_TOK_PIN_SCORED);
        }
    };
    auto edges = [&](std::vector<uint32_t> ts, uint32_t t_min) {
        ts.push_back(s.n_tokens);
        for (uint32_t t = 2; t <= s.rs_t_max; ++t) {
            ts.push_back(t);
        }
        std::vector<uint32_t> out;
        for (uint32_t t : ts) {
            if (t >= t_min && t <= s.n_tokens && std::find(out.begin(), out.end(), t) == out.end()) {
                out.push_back(t);
            }
        }
        std::sort(out.begin(), out.end());
        return out;
    };

    // an MTP draft context: the T of the eh_pairs topologies too (llama_qsa_tok_eh_edges)
    const std::vector<uint32_t> ts_scored = edges({ 1, 2, 3, 4, 5, t_v - 1, t_v, t_tk - 1, t_tk, 16, 17, t_w - 1, t_w }, 1);
    for (uint32_t t : s.mtp ? llama_qsa_tok_eh_edges(ts_scored, s.eh_group) : ts_scored) {
        const int32_t f = form(t, s.n_kv, s.n_pool, false);
        add_scored(t, s.n_kv, s.n_pool);
        if (form(t, s.n_kv, 1, false) != f) {
            add(t, s.n_kv, 1, LLAMA_QSA_TOK_PIN_SCORED);
        }
        if (win && form(t, s.n_kv_gf, pool_w, false) != f) {
            add_scored(t, s.n_kv_gf, pool_w);
        }
    }
    if (!s.mtp) {
        if (s.rows_one) {
            add(1, s.n_kv, s.n_pool, LLAMA_QSA_TOK_PIN_ROWS_ONLY);
            // Yp1 can span more than one padded pool count. Find the last one before the switch to Yb2.
            uint32_t lo = 1;
            uint32_t hi = pools(1, s.n_kv, s.n_pool, true);
            const int32_t first = llama_qsa_tok_reserve_form(s, 1, s.n_kv, lo, true);
            if (hi > lo && llama_qsa_tok_reserve_form(s, 1, s.n_kv, hi, true) != first) {
                while (hi - lo > 1) {
                    const uint32_t mid = lo + (hi - lo)/2;
                    if (llama_qsa_tok_reserve_form(s, 1, s.n_kv, mid, true) == first) {
                        lo = mid;
                    } else {
                        hi = mid;
                    }
                }
                add(1, s.n_kv, lo, LLAMA_QSA_TOK_PIN_ROWS_ONLY);
            }
        }
        for (uint32_t t : edges({ 2, 3, 4, 7, 16, 17, t_w - 1, t_w }, std::max<uint32_t>(s.rows_min_t, 1))) {
            const int32_t f = form(t, s.n_kv, s.n_pool, true);
            add(t, s.n_kv, s.n_pool, LLAMA_QSA_TOK_PIN_ROWS_ONLY);
            if (win && form(t, s.n_kv_gf, pool_w, true) != f) {
                add(t, s.n_kv_gf, pool_w, LLAMA_QSA_TOK_PIN_ROWS_ONLY);
            }
        }
    }
    return res;
}

// the most outputs the shortlist head of qwen4exp's MTP graph takes (more take the full head; see qwen4exp.cpp)
static constexpr uint32_t LLAMA_QWEN4_SHORTLIST_MAX_OUT = 8;

// the graphs llama_context reserves for a one-sequence reserve state with its own n_outputs outputs (an MTP draft entry): one per kind of
// sequence the context has among 0 .. n_seq_max - 1 - the first with a backend sampler (sampled(seq)), at most n_outputs_max_per_seq
// outputs (decode refuses more for such a sequence; ubatch_prepare_reserve marks no more on it), and where that is above n_out_rows (the
// most outputs the shortlist head takes) also n_out_rows outputs, the largest call with the shortlist head (n_out_rows outputs, each a
// row product and a concat) next to the full-head one; and the first sequence without a sampler, all n_outputs. Each as (outputs,
// sequence); the kinds take other output heads (the shortlist needs a sampler).
template <typename F>
static inline std::vector<std::pair<uint32_t, int32_t>> llama_qsa_tok_reserve_out_graphs(uint32_t n_outputs, uint32_t n_outputs_max_per_seq,
        uint32_t n_seq_max, uint32_t n_out_rows, F sampled) {
    int32_t seq_smp = -1;
    int32_t seq_raw = -1;
    for (uint32_t s = 0; s < n_seq_max && (seq_smp < 0 || seq_raw < 0); ++s) {
        if (sampled((int32_t) s)) {
            seq_smp = seq_smp < 0 ? (int32_t) s : seq_smp;
        } else {
            seq_raw = seq_raw < 0 ? (int32_t) s : seq_raw;
        }
    }
    std::vector<std::pair<uint32_t, int32_t>> res;
    if (seq_smp >= 0) {
        const uint32_t cap = std::min(n_outputs, std::max<uint32_t>(n_outputs_max_per_seq, 1u));
        res.emplace_back(cap, seq_smp);
        if (n_out_rows >= 1 && cap > n_out_rows) {
            res.emplace_back(n_out_rows, seq_smp);
        }
    }
    if (seq_raw >= 0) {
        res.emplace_back(n_outputs, seq_raw);
    }
    return res;
}

// the outputs of the reserved graph of entry a: an MTP draft graph with outputs has every token an output, at most s.n_outputs_max (a
// draft graph's outputs never exceed it, llama_context::output_reserve); -1 for a target entry (the outputs of the pp graph)
static inline int32_t llama_qsa_tok_reserve_outputs(const llama_qsa_tok_reserve_shape & s, const llama_qsa_tok_reserve_alt & a) {
    if (!a.outputs) {
        return -1;
    }
    return (int32_t) std::min<uint32_t>({ a.n_tokens, std::max<uint32_t>(s.n_outputs_max, 1u), (uint32_t) INT32_MAX });
}

// the inputs of the class rule (llama_qsa_tok_miss) that come from the ubatch: a pinned reserve state gives one owner and no position
struct llama_qsa_tok_ub_in {
    llama_pos pos_max   = 0;
    bool      one_owner = false;
};

static inline llama_qsa_tok_ub_in llama_qsa_tok_ub_of(llama_qsa_tok_pin pin, llama_pos pos_max, bool one_owner) {
    if (pin == LLAMA_QSA_TOK_PIN_NONE) {
        return { pos_max, one_owner };
    }
    return { 0, true };
}

// the list mode of a class-F graph: the pin of a reserve state (ROWS_ONLY for a target graph only), else rule_rows_only (the k-pool mode
// rule of the ubatch)
static inline bool llama_qsa_tok_rows_only_of(llama_qsa_tok_pin pin, bool draft, bool rule_rows_only) {
    if (pin == LLAMA_QSA_TOK_PIN_NONE) {
        return rule_rows_only;
    }
    return pin == LLAMA_QSA_TOK_PIN_ROWS_ONLY && !draft;
}

// the largest padded cell count at or below cap: pad is the padding of n_kv (llama_kv_cache::get_n_kv_pad, non-decreasing), 0 when even
// one cell pads above cap
template <typename F>
static inline uint32_t llama_qsa_tok_kv_below(uint32_t cap, F pad) {
    uint32_t best = 0;
    uint64_t lo   = 1;
    uint64_t hi   = cap;
    while (lo <= hi) {
        const uint64_t mid = lo + (hi - lo)/2;
        const uint32_t p   = pad((uint32_t) mid);
        if (p <= cap) {
            best = std::max(best, p);
            lo   = mid + 1;
        } else {
            hi   = mid - 1;
        }
    }
    return best;
}

// the line of one reserved graph of a class-F topology (T-RS1 reads it): the role, its tokens, cells and padded pools, the pin, the
// class the graph got (U: a configuration reason, or the device refused the op on this shape, miss says which), its list mode, form,
// builder and list stride (-1 / -1 / 0 in class U)
//   QWEN4_QSA_TOK_RESERVE ctx=<target|mtp> T=<n> n_kv=<n> pools=<n> pin=<scored|rows_only> class=<F|U> mode=<scored|rows_only|none>
//       form=<id> builder=<id> n_pack=<n> miss=0x<hex>
static inline std::string llama_qsa_tok_reserve_line(bool mtp, uint32_t n_tokens, uint32_t n_kv, uint32_t n_pool, llama_qsa_tok_pin pin,
        uint32_t miss, bool rows_only, int32_t form, int32_t builder, int32_t n_pack) {
    char buf[320];
    snprintf(buf, sizeof(buf), "QWEN4_QSA_TOK_RESERVE ctx=%s T=%u n_kv=%u pools=%u pin=%s class=%s mode=%s form=%d builder=%d n_pack=%d miss=0x%x",
            mtp ? "mtp" : "target", (unsigned) n_tokens, (unsigned) n_kv, (unsigned) n_pool,
            pin == LLAMA_QSA_TOK_PIN_ROWS_ONLY ? "rows_only" : "scored", miss == 0 ? "F" : "U",
            miss != 0 ? "none" : rows_only ? "rows_only" : "scored", (int) form, (int) builder, (int) n_pack, (unsigned) miss);
    return buf;
}
