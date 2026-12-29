// The reserve of the per-token attention qwen4.qsa_tok (src/llama-qsa-tok-reserve.h), on the CPU: the class-F topologies of a context
// against tables derived by hand from the rules (the edges of the selector's ranges and paths, the one-pool, gf4n-window and
// score-path variants, ROWS_ONLY for a target only with the pools the cells hold, SCORED with every token an output for an MTP draft
// context), the selector-path rule, the class rule of a pinned reserve state (one owner and no position; the configuration reasons and
// F16 runs still apply), the pinned list mode, the largest padded window below the gf4n cap, the line of a reserved graph, and the
// coverage: on a grid of contexts (kpool / top-k budget, cache size, ubatch, Q8_0 / F16) every class-F call a context can make (T, the
// cells of its window, the pools its sequence stores, the list mode the rule can give it) has a reserved graph of the same nodes (list
// mode; SCORED: the vector selector below ggml_qwen4_qsa_vec_max_t tokens, the fused top-k indexer) at least as large in tokens, cells,
// padded pools, picks, list stride, output and op workspace (the host plan of the HIP launch), MTP draft graphs with outputs up to the
// ubatch of the reserve too. Every endpoint is clamped to the most pools the selector and the host plan admit (the selector's n_top
// <= 1024 at a top-k budget above 1024 pools, the Y forms' list stride <= 2304): the admission of the reserve against the host plan on
// the grid, and the clamped lists of two such contexts by hand; MTP lists with the T of the eh_pairs topologies (groups and remainder).
// The probe against the reserve: the range rule of qwen4exp's probe (llama_qsa_tok_range_of) with the selector of the probe
// (llama_qsa_sel_topk: the switches, the shape and the n_top cap of the HIP device) takes every reserved graph and every call the plan
// admits as class F (on the hand lists and on the grid), the stock selector (T >= 8 where the fused top-k indexer is not taken: below its
// shape - the 1984 / 1088 padded pools of the test lists -, above the device's n_top cap of 512 - kpool 2 with top-k 2048 -, and
// with the top-k indexer off) with an own range input; the selector rule itself on its edges. Prints PASS / FAIL per check and the
// totals; rc 1 on a failed check.
#include "llama-qsa-tok-reserve.h"
#include "llama-sched-piece.h"

#include "ggml.h"
#include "ggml-cuda/qwen4-qsa-tok-op.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <regex>
#include <string>
#include <tuple>
#include <vector>

static int n_fail = 0;
static int n_pass = 0;

static void check(bool ok, const std::string & what, const std::string & detail = "") {
    printf("%s %s%s%s\n", ok ? "PASS" : "FAIL", what.c_str(), detail.empty() ? "" : " | ", detail.c_str());
    (ok ? n_pass : n_fail)++;
}

// T, n_kv, n_pool, pin (S: SCORED, R: ROWS_ONLY), outputs
using row = std::tuple<uint32_t, uint32_t, uint32_t, char, bool>;

static std::vector<row> rows_of(const std::vector<llama_qsa_tok_reserve_alt> & v) {
    std::vector<row> res;
    for (const auto & a : v) {
        const char p = a.pin == LLAMA_QSA_TOK_PIN_SCORED ? 'S' : a.pin == LLAMA_QSA_TOK_PIN_ROWS_ONLY ? 'R' : '-';
        res.emplace_back(a.n_tokens, a.n_kv, a.n_pool, p, a.outputs);
    }
    return res;
}

static std::string str_of(const std::vector<row> & v) {
    std::string s;
    for (const auto & r : v) {
        s += (s.empty() ? "" : " ") + std::to_string(std::get<0>(r)) + "/" + std::to_string(std::get<1>(r)) + "/" +
             std::to_string(std::get<2>(r)) + "/" + std::get<3>(r) + (std::get<4>(r) ? "o" : "");
    }
    return s.empty() ? "(none)" : s;
}

static void check_list(const char * name, const llama_qsa_tok_reserve_shape & s, const std::vector<row> & want) {
    const std::vector<row> got = rows_of(llama_qsa_tok_reserve_list(s));
    check(got == want, name, got == want ? std::to_string(got.size()) + " graphs" : "got " + str_of(got) + " want " + str_of(want));
}

static llama_qsa_tok_reserve_shape shape(bool mtp, uint32_t n_tokens, uint32_t n_kv, uint32_t n_kv_gf, uint32_t n_pool, bool q8) {
    llama_qsa_tok_reserve_shape s;
    s.mtp        = mtp;
    s.n_tokens   = n_tokens;
    s.n_kv       = n_kv;
    s.n_kv_gf    = n_kv_gf;
    s.n_pool     = n_pool;
    s.kpool      = 4;
    s.top_k      = 2048;
    s.q8         = q8;
    s.rows_min_t = 5;
    return s;
}

// the padding of n_kv of a cache of size cells (llama_kv_cache::get_n_kv_pad: 256, at most the size)
static uint32_t pad_kv(uint32_t size, uint32_t n) {
    return std::min(std::max(256u, (n + 255u)/256u*256u), size);
}

// one class-F call or reserved graph: its nodes (the list mode; SCORED: the vector selector, the fused top-k indexer) and its sizes; ok
// false when it is not class F (the selector chooses no form, or the op or the plan of its launch refuses it)
struct fsize {
    bool    ok   = false;
    bool    rows = false;
    bool    vec  = false;
    bool    topk = false;
    int32_t form = -1;
    int64_t T = 0, n_kv = 0, np = 0, n_top = 0, n_pack = 0, out = 0, ws = 0;
    // the eh_pairs topology of an MTP graph (s.eh_group g): 0 no groups (g < 2 or T < g), 1 groups only, 2 groups and a remainder
    int     eh = 0;
    int64_t grp = 0, rest = 0;
};

// the switches of the fused top-k indexer in the selector of the probe (the default configuration: on); off in the topk-off cases
static bool g_topk_on = true;

// the op of the graph as the probe of qwen4exp makes it (Qwen4: D 256, 16 heads, 2 KV heads; the K / V rows of the cache), its sizes
// from the plan of its launch; its selector path by the rule of the probe (llama_qsa_sel_topk)
static fsize fsize_of(const llama_qsa_tok_reserve_shape & s, uint32_t T, uint32_t n_kv, uint32_t n_pool, bool rows) {
    fsize r;
    r.rows   = rows;
    r.T      = T;
    r.n_kv   = n_kv;
    r.np     = llama_kpool_pad(n_pool);
    r.n_top  = std::min<int64_t>(r.np, s.top_k / s.kpool);
    r.vec    = !rows && (int64_t) T < ggml_qwen4_qsa_vec_max_t;
    r.topk   = !rows && llama_qsa_sel_topk(T, r.np, r.n_top, g_topk_on);
    const int64_t g = s.mtp ? s.eh_group : 0;
    if (g >= 2 && T >= g) {
        r.grp  = T / g;
        r.rest = T % g;
        r.eh   = r.rest > 0 ? 2 : 1;
    }
    const int64_t n_tail = (int64_t) s.kpool - 1;
    const int32_t mode   = rows ? GGML_QWEN4_QSA_TOK_ROWS_ONLY : GGML_QWEN4_QSA_TOK_SCORED;
    int32_t builder = -1;
    int32_t n_pack  = 0;
    if (!ggml_qwen4_qsa_tok_choose(T, n_kv, r.np, s.kpool, n_tail, r.n_top, s.q8, mode, &r.form, &builder, &n_pack)) {
        return r;
    }
    r.n_pack = n_pack;
    static std::vector<uint8_t> buf(ggml_tensor_overhead() * 16);
    ggml_context * ctx = ggml_init({ buf.size(), buf.data(), /*no_alloc =*/ true });
    const ggml_type kt = s.q8 ? GGML_TYPE_Q8_0 : GGML_TYPE_F16;
    ggml_tensor * q  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 256, 16, T);
    ggml_tensor * k  = ggml_new_tensor_3d(ctx, kt, 256, 2, n_kv);
    ggml_tensor * v  = ggml_new_tensor_3d(ctx, kt, 256, 2, n_kv);
    ggml_tensor * pr = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 2, T);
    ggml_tensor * pi = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, s.kpool, r.np);
    ggml_tensor * ti = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_tail, T);
    ggml_tensor * tk = rows ? nullptr : ggml_new_tensor_2d(ctx, GGML_TYPE_I32, r.n_top, T);
    ggml_tensor * op = ggml_qwen4_try_qsa_tok(ctx, q, k, v, pr, pi, ti, tk, mode, r.form, builder, (int32_t) r.n_top, n_pack, 0.0625f);
    qwen4_qsa_tok_op_plan plan;
    if (op != nullptr && qwen4_qsa_tok_op_refusal(op, plan) == nullptr) {
        r.ok  = true;
        r.out = (int64_t) ggml_nbytes(op);
        r.ws  = plan.ws.size;
    }
    ggml_free(ctx);
    return r;
}

// The probe of qwen4exp (qwen4exp_tok_probe) on the HIP device (every QSA entry on, the lossy qwen4.qsa_indexer_wmma off): the selector
// takes the I32 pool range below ggml_qwen4_qsa_vec_max_t tokens (qwen4.qsa_indexer) and where it takes the fused top-k indexer
// (llama_qsa_sel_topk with g_topk_on: the shape and n_top <= 512); from ggml_qwen4_qsa_vec_max_t tokens on else no custom op takes the
// F16 pool mask (qwen4.qsa_indexer takes no T >= 8 without wmma), so the selector is the stock lightning + TOP_K. The rule of the probe
// (llama_qsa_tok_range_of) gives where the builder reads the range; NONE is class U (the probe refuses).
static llama_qsa_tok_range probe_range(const fsize & c) {
    const bool sel_range = !c.rows && (c.vec || c.topk);
    const bool sel_stock = !c.rows && !sel_range && c.T >= ggml_qwen4_qsa_vec_max_t;
    return llama_qsa_tok_range_of(c.rows, sel_range, sel_stock);
}

static bool dominates(const fsize & e, const fsize & c) {
    if (c.rows && c.T == 1 && (e.T != 1 || e.form != c.form)) {
        return false;
    }
    return e.ok && e.rows == c.rows && e.vec == c.vec && e.topk == c.topk && e.T >= c.T && e.n_kv >= c.n_kv && e.np >= c.np &&
           e.n_top >= c.n_top && e.n_pack >= c.n_pack && e.out >= c.out && e.ws >= c.ws && e.eh == c.eh && e.grp >= c.grp &&
           e.rest >= c.rest;
}

struct cover_stats {
    int64_t calls = 0, covered = 0, rows_wide = 0, vec67 = 0, score_wide = 0, gf = 0, clamped = 0, eh_rest = 0, configs = 0;
    // the admission of the reserve (llama_qsa_tok_reserve_form) against the host plan, on every descriptor of the grid; plan_refused: the
    // selector chooses a form but the plan refuses the call
    int64_t adm_agree = 0, adm_disagree = 0, plan_refused = 0;
    // the probe against the reserve: reserved graphs and class-F calls (by the plan) that the probe's range rule sends to class U (both
    // must be 0), and of them those whose builder reads the own range (the stock selector)
    int64_t rsv_graphs = 0, rsv_u = 0, rsv_own = 0, calls_u = 0, calls_own = 0;
    // SCORED graphs and calls of T >= ggml_qwen4_qsa_vec_max_t (with the top-k indexer off each one must read the own range)
    int64_t rsv_s8 = 0, rsv_s8_own = 0, calls_s8 = 0, calls_s8_own = 0;
    std::string first, first_adm, first_probe;
};

// every class-F call of the context of shape s with at most t_max tokens against its reserve list
static void cover_config(const llama_qsa_tok_reserve_shape & s, uint32_t size, uint32_t t_max, cover_stats & st) {
    st.configs++;
    std::vector<fsize> ents;
    for (const auto & a : llama_qsa_tok_reserve_list(s)) {
        if (s.mtp && !a.outputs) {
            continue; // a draft graph with outputs needs a reserved draft graph with outputs
        }
        const fsize e = fsize_of(s, a.n_tokens, a.n_kv, a.n_pool, llama_qsa_tok_rows_only_of(a.pin, s.mtp, false));
        if (e.ok) {
            ents.push_back(e);
        }
        // a reserved graph is class F: the probe must take it (its pin gives one owner and the list mode, the rest is the shape)
        const llama_qsa_tok_range rg = probe_range(e);
        st.rsv_graphs++;
        st.rsv_u   += !e.ok || rg == LLAMA_QSA_TOK_RANGE_NONE ? 1 : 0;
        st.rsv_own += e.ok && rg == LLAMA_QSA_TOK_RANGE_OWN ? 1 : 0;
        if (e.ok && !e.rows && e.T >= ggml_qwen4_qsa_vec_max_t) {
            st.rsv_s8++;
            st.rsv_s8_own += rg == LLAMA_QSA_TOK_RANGE_OWN ? 1 : 0;
        }
        if ((!e.ok || rg == LLAMA_QSA_TOK_RANGE_NONE) && st.first_probe.empty()) {
            st.first_probe = std::string(s.mtp ? "mtp" : "target") + " kpool " + std::to_string(s.kpool) + " top_k " +
                             std::to_string(s.top_k) + ": reserved T " + std::to_string(a.n_tokens) + " n_kv " + std::to_string(a.n_kv) +
                             " pools " + std::to_string(a.n_pool) + " plan " + std::to_string(e.ok) + " range " + std::to_string((int) rg);
        }
    }
    const uint32_t budget = s.top_k / s.kpool;
    std::vector<uint32_t> ts;
    for (uint32_t t = 1; t <= std::min<uint32_t>(t_max, 40); ++t) {
        ts.push_back(t);
    }
    for (uint32_t t : { 47u, 48u, 63u, 64u, 100u, 127u, 128u, 129u, 255u, 256u, 257u, 511u, 512u, 513u, 1000u, 1023u, 1024u }) {
        if (t <= t_max) {
            ts.push_back(t);
        }
    }
    std::vector<uint32_t> kvs;
    for (uint32_t n : { 256u, 512u, 1024u, 2048u, 4096u, 4352u, 8192u, 65536u, size - 256, size, s.n_kv_gf, s.n_kv_gf + 256 }) {
        if (n >= 1 && n <= size) {
            const uint32_t p = pad_kv(size, n);
            if (std::find(kvs.begin(), kvs.end(), p) == kvs.end()) {
                kvs.push_back(p);
            }
        }
    }
    for (uint32_t t : ts) {
        for (uint32_t n_kv : kvs) {
            // the stored pools of the one sequence: at most the cells of its window hold
            const uint32_t p_max = std::min(s.n_pool, n_kv / s.kpool);
            std::vector<uint32_t> ps;
            for (uint32_t p : { 0u, 1u, 15u, 16u, 62u, 63u, 64u, 127u, 128u, budget - 1, budget, budget + 1, 2*budget, 511u, 512u, 575u, 576u,
                                1023u, 1024u, 1982u, 1983u, 1984u, 1985u, 4030u, 4031u, 4032u, 4033u, p_max - 1, p_max }) {
                if (p <= p_max && std::find(ps.begin(), ps.end(), p) == ps.end()) {
                    ps.push_back(p);
                }
            }
            for (bool rows : { false, true }) {
                if (rows && (s.mtp || (t < s.rows_min_t && !(t == 1 && s.rows_one)))) {
                    continue;
                }
                // the call with every pool the window can hold: when it is not class F, a smaller class-F call needs the clamp
                const bool full_ok = fsize_of(s, t, n_kv, p_max, rows).ok;
                for (uint32_t p : ps) {
                    const fsize c = fsize_of(s, t, n_kv, p, rows);
                    const bool adm = llama_qsa_tok_reserve_form(s, t, n_kv, p, rows) >= 0;
                    (adm == c.ok ? st.adm_agree : st.adm_disagree)++;
                    st.plan_refused += c.form >= 0 && !c.ok ? 1 : 0;
                    if (adm != c.ok && st.first_adm.empty()) {
                        st.first_adm = std::string(s.mtp ? "mtp" : "target") + " kpool " + std::to_string(s.kpool) + " top_k " +
                                       std::to_string(s.top_k) + ": T " + std::to_string(t) + " n_kv " + std::to_string(n_kv) + " pools " +
                                       std::to_string(p) + (rows ? " ROWS_ONLY" : " SCORED") + " admitted " + std::to_string(adm) +
                                       " plan " + std::to_string(c.ok);
                    }
                    if (!c.ok) {
                        continue;
                    }
                    // a call the plan admits is class F only if the probe's range rule takes it
                    const llama_qsa_tok_range rg = probe_range(c);
                    st.calls_u   += rg == LLAMA_QSA_TOK_RANGE_NONE ? 1 : 0;
                    st.calls_own += rg == LLAMA_QSA_TOK_RANGE_OWN ? 1 : 0;
                    if (!rows && t >= (uint32_t) ggml_qwen4_qsa_vec_max_t) {
                        st.calls_s8++;
                        st.calls_s8_own += rg == LLAMA_QSA_TOK_RANGE_OWN ? 1 : 0;
                    }
                    if (rg == LLAMA_QSA_TOK_RANGE_NONE && st.first_probe.empty()) {
                        st.first_probe = std::string(s.mtp ? "mtp" : "target") + " kpool " + std::to_string(s.kpool) + " top_k " +
                                         std::to_string(s.top_k) + ": call T " + std::to_string(t) + " n_kv " + std::to_string(n_kv) +
                                         " pools " + std::to_string(p) + (rows ? " ROWS_ONLY" : " SCORED") + " range NONE";
                    }
                    bool cov = false;
                    for (const auto & e : ents) {
                        cov = cov || dominates(e, c);
                    }
                    st.calls++;
                    st.clamped    += full_ok ? 0 : 1;
                    st.covered += cov ? 1 : 0;
                    st.rows_wide  += rows && p > budget ? 1 : 0;
                    st.vec67      += c.vec && t >= 6 ? 1 : 0;
                    st.score_wide += !rows && !c.vec && !c.topk && c.np > llama_kpool_pad(budget) && n_kv > s.n_kv_gf ? 1 : 0;
                    st.gf         += c.form == QWEN4_QSA_TOK_FORM_GF ? 1 : 0;
                    st.eh_rest    += c.eh == 2 ? 1 : 0;
                    if (!cov && st.first.empty()) {
                        st.first = std::string(s.mtp ? "mtp" : "target") + " kpool " + std::to_string(s.kpool) + " top_k " +
                                   std::to_string(s.top_k) + " cache " + std::to_string(size) + " ubatch " + std::to_string(s.n_tokens) +
                                   ": T " + std::to_string(t) + " n_kv " + std::to_string(n_kv) + " pools " + std::to_string(p) +
                                   (rows ? " ROWS_ONLY" : " SCORED") + " form " + std::to_string(c.form) + " ws " + std::to_string(c.ws);
                    }
                }
            }
        }
    }
}

// the admission against the plan over every family of the grid (check admits-plan)
static cover_stats adm_total;

static cover_stats cover_family(bool mtp, bool q8) {
    cover_stats st;
    const uint32_t cap = (uint32_t) QWEN4_QSA_TOK_F_GF_MAX_KV;
    // kpool / top-k: the test budget (512 pools), kpool 2, a small budget, and budgets above the Y forms' stride (1024 pools) and
    // above the selector's n_top cap (2048 pools)
    for (const auto & kt : std::vector<std::pair<uint32_t, uint32_t>>{ { 4, 2048 }, { 2, 2048 }, { 4, 512 }, { 4, 4096 }, { 4, 8192 } }) {
        for (uint32_t size : { 4096u, 8192u, 524288u }) {
            // the ubatch of the reserve: the largest graph that can be class F, an MTP draft graph with outputs too; MTP: the eh_pairs
            // groups of hc 4 / 2 / 1 (2, 4, 8) and none
            for (uint32_t n_tokens : { 6u, 8u, 64u, 1024u }) {
            for (uint32_t eh_group : mtp ? std::vector<uint32_t>{ 0, 2, 4, 8 } : std::vector<uint32_t>{ 0 }) {
                llama_qsa_tok_reserve_shape s;
                s.mtp      = mtp;
                s.n_tokens = n_tokens;
                s.n_kv     = size;
                // as llama_memory_hybrid_idx::get_qsa_tok_reserve_shape: the largest padded window at or below the gf4n cap
                s.n_kv_gf  = llama_qsa_tok_kv_below(cap, [size](uint32_t n) { return pad_kv(size, n); });
                if (s.n_kv_gf >= s.n_kv) {
                    s.n_kv_gf = 0;
                }
                s.n_pool     = size / kt.first;
                s.kpool      = kt.first;
                s.top_k      = kt.second;
                s.q8         = q8;
                s.rows_min_t = 5;
                s.rows_one   = true;
                s.eh_group   = eh_group;
                cover_config(s, size, n_tokens, st);
                if (!mtp) {
                    s.rows_min_t = 2;
                    cover_config(s, size, n_tokens, st);
                }
            }
            }
        }
    }
    adm_total.adm_agree    += st.adm_agree;
    adm_total.adm_disagree += st.adm_disagree;
    adm_total.plan_refused += st.plan_refused;
    if (adm_total.first_adm.empty()) {
        adm_total.first_adm = st.first_adm;
    }
    return st;
}

// all_s8_own: the fused top-k indexer is off, so every SCORED graph and call of T >= ggml_qwen4_qsa_vec_max_t must read the own range
static void check_cover(const char * name, bool mtp, bool q8, bool all_s8_own = false) {
    const cover_stats st = cover_family(mtp, q8);
    // the grid must hold the calls the reserve has to cover: stored pools above the budget in ROWS_ONLY (a target), the vector selector
    // at 6 and 7 tokens, the score path with more pools than the budget outside the window, gf4n (Q8_0), and class-F calls whose window
    // with all its pools is not class F (the clamp)
    const bool held = st.calls > 0 && st.vec67 > 0 && st.score_wide > 0 && (mtp || st.rows_wide > 0) && (!q8 || st.gf > 0) &&
                      st.clamped > 0 && (!mtp || st.eh_rest > 0);
    check(held && st.covered == st.calls, name,
          std::to_string(st.configs) + " contexts, " + std::to_string(st.calls) + " calls, " + std::to_string(st.covered) + " covered (" +
          std::to_string(st.rows_wide) + " ROWS_ONLY with more stored pools than the budget, " + std::to_string(st.vec67) +
          " vector selector at T 6-7, " + std::to_string(st.score_wide) + " score path above the budget, " + std::to_string(st.gf) +
          " gf4n, " + std::to_string(st.clamped) + " below a refused window, " + std::to_string(st.eh_rest) + " eh_pairs remainder)" + (st.first.empty() ? "" : "; first not covered: " + st.first));
    // the probe agrees with the reserve: every reserved graph and every call the plan admits is class F by the probe's range rule, and
    // the grid holds such graphs and calls of the stock selector (the own range)
    const bool s8_ok = !all_s8_own || (st.rsv_s8 > 0 && st.rsv_s8_own == st.rsv_s8 && st.calls_s8 > 0 && st.calls_s8_own == st.calls_s8);
    check(st.rsv_u == 0 && st.calls_u == 0 && st.rsv_own > 0 && st.calls_own > 0 && s8_ok, std::string(name) + "-probe",
          std::to_string(st.rsv_graphs) + " reserved graphs, " + std::to_string(st.rsv_u) + " refused by the probe, " +
          std::to_string(st.rsv_own) + " with the own range; " + std::to_string(st.calls) + " class-F calls, " + std::to_string(st.calls_u) +
          " refused by the probe, " + std::to_string(st.calls_own) + " with the own range; SCORED from 8 tokens: " +
          std::to_string(st.rsv_s8_own) + " of " + std::to_string(st.rsv_s8) + " graphs and " + std::to_string(st.calls_s8_own) + " of " +
          std::to_string(st.calls_s8) + " calls with the own range" + (all_s8_own ? " (all wanted)" : "") +
          (st.first_probe.empty() ? "" : "; first refused: " + st.first_probe));
}

// the reserved graphs of shape s whose builder reads the own range by the probe's rule (the stock selector), and that none is refused
static void check_probe_list(const char * name, const llama_qsa_tok_reserve_shape & s, const std::vector<row> & want_own) {
    std::vector<llama_qsa_tok_reserve_alt> own;
    int n_none = 0;
    for (const auto & a : llama_qsa_tok_reserve_list(s)) {
        const llama_qsa_tok_range rg = probe_range(fsize_of(s, a.n_tokens, a.n_kv, a.n_pool, llama_qsa_tok_rows_only_of(a.pin, s.mtp, false)));
        n_none += rg == LLAMA_QSA_TOK_RANGE_NONE ? 1 : 0;
        if (rg == LLAMA_QSA_TOK_RANGE_OWN) {
            own.push_back(a);
        }
    }
    const std::vector<row> got = rows_of(own);
    check(got == want_own && n_none == 0, name,
          "own range: " + str_of(got) + (got == want_own ? "" : " want " + str_of(want_own)) + ", refused " + std::to_string(n_none));
}

// where the selector never takes the fused top-k indexer (n_top above the device's cap, or the indexer off) the builder of every SCORED
// graph of T >= ggml_qwen4_qsa_vec_max_t reads the own range: the wanted list by hand from the reserve list; key: such a graph that the
// shape alone gives the top-k indexer (so the case is the cap or the switch, not the shape) must be in the list
static void check_probe_s8(const char * name, const llama_qsa_tok_reserve_shape & s, const row & key) {
    std::vector<row> want;
    for (const auto & r : rows_of(llama_qsa_tok_reserve_list(s))) {
        if (std::get<3>(r) == 'S' && std::get<0>(r) >= (uint32_t) ggml_qwen4_qsa_vec_max_t) {
            want.push_back(r);
        }
    }
    const int64_t np = llama_kpool_pad(std::get<2>(key));
    const bool key_ok = std::find(want.begin(), want.end(), key) != want.end() &&
                        llama_qsa_sel_topk_shape(std::get<0>(key), np, std::min<int64_t>(np, s.top_k / s.kpool));
    check(key_ok, std::string(name) + "-key", str_of({ key }) + " in the list and of the top-k shape: " + std::to_string((int) key_ok));
    check_probe_list(name, s, want);
}

static void check_sched_piece() {
    constexpr uint32_t p = 1024;
    llama_cparams c = {};
    c.n_ctx_seq = 32768;
    c.n_batch = c.n_ubatch = 2*p;
    c.n_seq_max = 1;
    c.n_rs_seq = 3;
    c.sched_invariant = c.ubatch_one_seq = c.kv_unified = true;
    c.qwen4_cfg_u = 0;
    c.causal_attn = c.flash_attn = c.offload_kqv = true;
    c.embeddings_nextn = c.embeddings_nextn_dev = true;
    check(llama_sched_piece_supported(c, p), "two complete target pieces");
    check(!llama_sched_piece_supported(c, 0) && !llama_sched_piece_supported(c, 512), "absent or untested reference width");
    for (uint32_t slots : { 2u, 4u }) {
        c.n_seq_max = slots;
        check(llama_sched_piece_supported(c, p), "allow one request in a multi-slot context");
    }
    c.ubatch_one_seq = false;
    check(!llama_sched_piece_supported(c, p), "the target still splits ubatches by sequence");
    c.ubatch_one_seq = true;
    c.ctx_type = LLAMA_CONTEXT_TYPE_MTP;
    check(!llama_sched_piece_supported(c, p), "do not change draft splits");
    c.ctx_type = LLAMA_CONTEXT_TYPE_DEFAULT;
    c.n_ubatch = p;
    check(!llama_sched_piece_supported(c, p), "do not exceed the physical limit");

    auto eligible = [](uint32_t prefix) {
        return llama_sched_piece_same_route(p, prefix, 4, 2048, GGML_PAD(prefix + p, 256), GGML_PAD(prefix + 2*p, 256),
                ggml_qwen4_qsa_tok_gf_max_kv());
    };
    check(eligible(0) && eligible(1) && eligible(2) && eligible(3) && !eligible(4), "complete pool at ROWS_ONLY boundary");
    check(!eligible(1027) && eligible(1028) && eligible(2048), "both reference pieces must score");
    check(!eligible(2049) && !eligible(3072) && eligible(3073), "padded KV crosses the GF limit");
    check(eligible(5887) && !eligible(5888) && !eligible(6911) && eligible(6912) && eligible(32769), "keep the top-k selector on both pieces");
    check(!llama_sched_piece_same_route(p, 0, 4, 2048, 1024, 2048, 1024), "do not cross the GF limit");

    constexpr uint32_t start = 3;
    std::vector<llama_batch_ext::token> tokens(2*p);
    std::vector<llama_token> ids(2*p, 1);
    std::vector<llama_pos> pos(2*p);
    std::vector<int32_t> owners(2*p, 1);
    llama_seq_id seq = 0;
    std::vector<llama_seq_id *> seqs(2*p, &seq);
    std::vector<int8_t> outputs(2*p, 0);
    llama_batch b = { (int32_t) ids.size(), ids.data(), nullptr, pos.data(), owners.data(), seqs.data(), outputs.data() };
    for (size_t i = 0; i < tokens.size(); ++i) {
        tokens[i].id = ids[i];
        pos[i] = (llama_pos) (start + i);
    }
    auto prompt = [&]() { return llama_sched_piece_prompt(tokens, b, p, 0, c.n_seq_max); };
    check(prompt() && eligible(start), "full contiguous call at an odd cached prefix");
    seq = -1;
    check(!prompt(), "negative owner");
    seq = c.n_seq_max;
    check(!prompt(), "owner outside the configured slots");
    seq = c.n_seq_max - 1;
    check(prompt(), "both pieces belong to the last slot");
    llama_seq_id other = 0;
    std::fill(seqs.begin() + p, seqs.end(), &other);
    check(!prompt(), "two individually valid pieces in different slots");
    std::fill(seqs.begin() + p, seqs.end(), &seq);
    seqs.front() = nullptr;
    check(!prompt(), "missing first owner");
    seqs.front() = &seq;
    check(!llama_sched_piece_prompt(tokens, b, p, 1, c.n_seq_max), "missing requested output");
    tokens.back().output = true;
    check(!llama_sched_piece_prompt(tokens, b, p, 1, c.n_seq_max), "allocator mask mismatch");
    outputs.back() = 1;
    check(llama_sched_piece_prompt(tokens, b, p, 1, c.n_seq_max), "only the last token requests logits");
    tokens[p - 1].output = true;
    outputs[p - 1] = 1;
    check(!llama_sched_piece_prompt(tokens, b, p, 2, c.n_seq_max), "multiple outputs");
    tokens.back().output = false;
    outputs.back() = 0;
    check(!llama_sched_piece_prompt(tokens, b, p, 1, c.n_seq_max), "output before the join");
    tokens[p - 1].output = false;
    outputs[p - 1] = 0;
    pos[p]++;
    check(!prompt(), "position gap at the join");
    pos[p]--;
    owners[p] = 2;
    check(!prompt(), "shared token at the join");
    owners[p] = 1;
    tokens[p].has_embd = true;
    check(!prompt(), "mixed embedding");
    tokens[p].has_embd = false;
    for (int n : { 2047, 1793, 1536, 1535, 1281, 1280, 1279, 1025, 1024, 4, 1 }) {
        tokens.resize(n);
        b.n_tokens = n;
        check(!prompt(), "partial call " + std::to_string(n));
        tokens.back().output = true;
        outputs[n-1] = 1;
        check(llama_sched_piece_prompt(tokens, b, p, 1, c.n_seq_max, true) == (n >= 1280), "output at actual end of short pair");
        tokens.back().output = false;
        outputs[n-1] = 0;
    }
    for (uint32_t tail : { 256u, 511u, 512u, 1023u }) {
        check(llama_sched_short_pair(p, p + tail, tail - 2, 0, 4, 2048, 1024, 2048, 4096), "last safe rollback length");
        check(!llama_sched_short_pair(p, p + tail, tail - 1, 0, 4, 2048, 1024, 2048, 4096), "tail must use prompt GDN");
    }
    check(llama_sched_short_pair(p, 1536, 3, 512, 4, 2048, 1536, 2048, 4096), "aligned prefix at unscored limit");
    check(!llama_sched_short_pair(p, 1537, 3, 512, 4, 2048, 1536, 2304, 4096), "one token beyond budget");
    check(!llama_sched_short_pair(p, 1536, 3, 511, 4, 2048, 1536, 2048, 4096), "incomplete prefix pool");
    check(!llama_sched_short_pair(p, 1280, 3, UINT32_MAX - 3, 4, 2048, 1024, 2048, 4096), "prefix sum cannot wrap");
    check(!llama_sched_short_pair(p, 2047, 3, 0, 4, 1024, 1024, 2048, 4096), "scored tail");
    check(!llama_sched_short_pair(p, 2047, 3, 0, 4, 2048, 1024, 4352, 4096), "past GF limit");
}

int main() {
    check_sched_piece();
    // the test shape: 524288 cells, kpool 4, top-k 2048 (512 pools), ubatch 1024; the largest window at or below the gf4n cap of
    // 4102 cells is 4096 (pad 256), which holds 1024 pools; the fused top-k indexer from 2048 padded pools on: 1983 pools are the most
    // that compute the score (padded 1984)
    const uint32_t KV = 524288, GF = 4096, NP = KV/4, PW = GF/4, PS = 1983;
    {
        std::vector<row> want = {
            { 1, KV, NP, 'S', false }, { 1, KV, 1, 'S', false },      // Yb2 with the cache's pools, Yp1 with one
            { 2, KV, NP, 'S', false }, { 3, KV, NP, 'S', false }, { 4, KV, NP, 'S', false },
            { 5, KV, NP, 'S', false }, { 5, GF, PW, 'S', false },     // Form S at the cache's cells, gf4n at the window
            { 7, KV, NP, 'S', false }, { 7, GF, PW, 'S', false },     // the last T of the vector selector
        };
        for (uint32_t t : { 8u, 16u, 17u, 31u, 32u, 1024u }) {   // the fused top-k indexer at the cache's pools, the score below 2048
            want.emplace_back(t, KV, NP, 'S', false);
            want.emplace_back(t, KV, PS, 'S', false);
            want.emplace_back(t, GF, PW, 'S', false);
        }
        for (uint32_t t : { 7u, 16u, 17u, 31u, 32u, 1024u }) {   // ROWS_ONLY with every pool the cells (the window) hold
            want.emplace_back(t, KV, NP, 'R', false);
            want.emplace_back(t, GF, PW, 'R', false);
        }
        check_list("list-prod-q8", shape(false, 1024, KV, GF, NP, true), want);
    }
    // T = 1 target only. Yp1 and Yb2 need separate entries even at the same KV window.
    for (bool q8 : { false, true }) {
        for (bool mtp : { false, true }) {
            for (uint32_t t : { 1u, 4u, 1024u }) {
                auto s = shape(mtp, t, KV, GF, NP, q8);
                auto want = rows_of(llama_qsa_tok_reserve_list(s));
                s.rows_one = true;
                if (!mtp) {
                    const auto first = std::find_if(want.begin(), want.end(), [](const row & a) { return std::get<3>(a) == 'R'; });
                    const auto pos = want.insert(first, { 1, KV, NP, 'R', false });
                    if (q8) {
                        want.insert(pos + 1, { 1, KV, 63, 'R', false }); // 64 stored pools pad to 128 and take Yb2
                    }
                }
                check_list("list-rows-one", s, want);
                s.rows_min_t = 2;
                if (!mtp) {
                    for (uint32_t n = 2; n <= 4 && n <= t; ++n) {
                        const auto pos = std::find_if(want.begin(), want.end(), [n](const row & a) {
                            return std::get<3>(a) == 'R' && std::get<0>(a) > n;
                        });
                        want.insert(pos, { n, KV, NP, 'R', false });
                    }
                }
                check_list("list-rows-few", s, want);
                s.rs_t_max = 4;
                check_list("list-rows-few-replay", s, want);
            }
        }
    }
    // F16 K and V: no form above 16 tokens, no Yb2, no gf4n: no one-pool or window variant
    check_list("list-prod-f16", shape(false, 1024, KV, GF, NP, false), {
        { 1, KV, NP, 'S', false }, { 2, KV, NP, 'S', false }, { 3, KV, NP, 'S', false }, { 4, KV, NP, 'S', false },
        { 5, KV, NP, 'S', false }, { 7, KV, NP, 'S', false }, { 8, KV, NP, 'S', false }, { 8, KV, PS, 'S', false },
        { 16, KV, NP, 'S', false }, { 16, KV, PS, 'S', false }, { 7, KV, NP, 'R', false }, { 16, KV, NP, 'R', false } });
    // an MTP draft context: SCORED, every token an output, up to its largest graph with outputs
    check_list("list-mtp-f16", shape(true, 4, KV, GF, NP, false), {
        { 1, KV, NP, 'S', true }, { 2, KV, NP, 'S', true }, { 3, KV, NP, 'S', true }, { 4, KV, NP, 'S', true } });
    check_list("list-mtp-q8-t1", shape(true, 1, KV, GF, NP, true), { { 1, KV, NP, 'S', true }, { 1, KV, 1, 'S', true } });
    check_list("list-mtp-q8-t8", shape(true, 8, KV, GF, NP, true), {
        { 1, KV, NP, 'S', true }, { 1, KV, 1, 'S', true }, { 2, KV, NP, 'S', true }, { 3, KV, NP, 'S', true }, { 4, KV, NP, 'S', true },
        { 5, KV, NP, 'S', true }, { 5, GF, PW, 'S', true }, { 7, KV, NP, 'S', true }, { 7, GF, PW, 'S', true },
        { 8, KV, NP, 'S', true }, { 8, KV, PS, 'S', true }, { 8, GF, PW, 'S', true } });
    // the replay ubatches of a target with rollback snapshots (s.rs_t_max, llama_memory_recurrent::rs_replay_t_max): every T of 2 ..
    // min(rs_t_max, the ubatch) has its SCORED graph at the cache's cells (and from rows_min_t on, a target, its ROWS_ONLY one) where a
    // pool count is admitted there; the list without them is kept whole and rs_t_max < 2 changes nothing (Q8_0 / F16, target / MTP,
    // several ubatches and rs_t_max, among them a T between two edges of the selector)
    {
        int n_bad = 0;
        int n_t   = 0;
        std::string first;
        for (const bool q8 : { true, false }) {
            for (const bool mtp : { false, true }) {
                for (const uint32_t nt : { 4u, 6u, 9u, 1024u }) {
                    for (const uint32_t tm : { 0u, 1u, 2u, 4u, 6u, 9u, 12u }) {
                        llama_qsa_tok_reserve_shape s0 = shape(mtp, nt, KV, GF, NP, q8);
                        llama_qsa_tok_reserve_shape s1 = s0;
                        s1.rs_t_max = tm;
                        const std::vector<row> l0 = rows_of(llama_qsa_tok_reserve_list(s0));
                        const std::vector<row> l1 = rows_of(llama_qsa_tok_reserve_list(s1));
                        bool ok = tm >= 2 || l0 == l1;
                        for (const row & r : l0) {
                            ok = ok && std::find(l1.begin(), l1.end(), r) != l1.end();
                        }
                        for (uint32_t t = 2; t <= std::min(tm, nt); t++) {
                            for (const bool rows : { false, true }) {
                                if ((rows && (mtp || t < s1.rows_min_t)) || llama_qsa_tok_reserve_pools(s1, t, KV, NP, rows) == 0) {
                                    continue;
                                }
                                const char pin = rows ? 'R' : 'S';
                                const bool has = std::any_of(l1.begin(), l1.end(), [&](const row & r) {
                                    return std::get<0>(r) == t && std::get<1>(r) == KV && std::get<3>(r) == pin;
                                });
                                ok = ok && has;
                                n_t++;
                            }
                        }
                        if (!ok && n_bad++ == 0) {
                            first = std::string(q8 ? "q8" : "f16") + (mtp ? " mtp" : " target") + " ubatch " + std::to_string(nt) +
                                    " rs_t_max " + std::to_string(tm) + ": " + str_of(l1);
                        }
                    }
                }
            }
        }
        check(n_bad == 0 && n_t > 0, "list-rs-t", std::to_string(n_t) + " replay graphs checked, " + std::to_string(n_bad) + " lists wrong" +
              (first.empty() ? "" : "; first: " + first));
    }
    // a cache of 4096 cells (no window below it): gf4n from 5 tokens already at the cache's cells; 1024 pools never take the top-k indexer
    check_list("list-small-cache", shape(false, 512, 4096, 0, 1024, true), {
        { 1, 4096, 1024, 'S', false }, { 1, 4096, 1, 'S', false }, { 2, 4096, 1024, 'S', false }, { 3, 4096, 1024, 'S', false },
        { 4, 4096, 1024, 'S', false }, { 5, 4096, 1024, 'S', false }, { 7, 4096, 1024, 'S', false }, { 8, 4096, 1024, 'S', false },
        { 16, 4096, 1024, 'S', false }, { 17, 4096, 1024, 'S', false }, { 31, 4096, 1024, 'S', false }, { 32, 4096, 1024, 'S', false },
        { 512, 4096, 1024, 'S', false },
        { 7, 4096, 1024, 'R', false }, { 16, 4096, 1024, 'R', false }, { 17, 4096, 1024, 'R', false }, { 31, 4096, 1024, 'R', false },
        { 32, 4096, 1024, 'R', false }, { 512, 4096, 1024, 'R', false } });
    // small ubatches: nothing above them, no ROWS_ONLY below 5 tokens, the largest ubatch itself an edge
    check_list("list-ubatch-3", shape(false, 3, KV, GF, NP, true), {
        { 1, KV, NP, 'S', false }, { 1, KV, 1, 'S', false }, { 2, KV, NP, 'S', false }, { 3, KV, NP, 'S', false } });
    check_list("list-ubatch-6", shape(false, 6, KV, GF, NP, true), {
        { 1, KV, NP, 'S', false }, { 1, KV, 1, 'S', false }, { 2, KV, NP, 'S', false }, { 3, KV, NP, 'S', false }, { 4, KV, NP, 'S', false },
        { 5, KV, NP, 'S', false }, { 5, GF, PW, 'S', false }, { 6, KV, NP, 'S', false }, { 6, GF, PW, 'S', false },
        { 6, KV, NP, 'R', false }, { 6, GF, PW, 'R', false } });
    // kpool 1, top-k 1024 (budget 1024): the top-k indexer from max(2048, 4096) = 4096 padded pools, so 4031 pools compute the score; the
    // window of 4096 cells holds 4096 pools (padded 4160), so its graphs take the top-k indexer and get a score-path variant too
    {
        auto s = shape(false, 32, KV, GF, KV, true);
        s.kpool = 1;
        s.top_k = 1024;
        std::vector<row> want = {
            { 1, KV, KV, 'S', false }, { 1, KV, 1, 'S', false }, { 2, KV, KV, 'S', false }, { 3, KV, KV, 'S', false },
            { 4, KV, KV, 'S', false }, { 5, KV, KV, 'S', false }, { 5, GF, 4096, 'S', false }, { 7, KV, KV, 'S', false },
            { 7, GF, 4096, 'S', false },
        };
        for (uint32_t t : { 8u, 16u, 17u, 31u, 32u }) {
            want.emplace_back(t, KV, KV, 'S', false);
            want.emplace_back(t, KV, 4031, 'S', false);
            want.emplace_back(t, GF, 4096, 'S', false);
            want.emplace_back(t, GF, 4031, 'S', false);
        }
        for (uint32_t t : { 7u, 16u, 17u, 31u, 32u }) {
            want.emplace_back(t, KV, KV, 'R', false);
            want.emplace_back(t, GF, 4096, 'R', false);
        }
        check_list("list-score-kpool1", s, want);
    }
    // Q8_0, kpool 4, top-k 8192 (budget 2048 pools), a cache of 8192 cells (2048 pools; window 4096 with 1024),
    // ubatch 6. The selector takes n_top <= 1024, so at most 1023 pools (padded 1024); the Y forms (T 1, 2, 4) a list stride <= 2304,
    // so n_top <= 575: at most 511 pools (padded 512). Every endpoint clamped to these; T 1 at one pool is Yp1 (Yb2 at 511)
    {
        auto s = shape(false, 6, 8192, 4096, 2048, true);
        s.top_k = 8192;
        check_list("list-review-case", s, {
            { 1, 8192, 511, 'S', false }, { 1, 8192, 1, 'S', false }, { 2, 8192, 511, 'S', false }, { 3, 8192, 1023, 'S', false },
            { 4, 8192, 511, 'S', false }, { 5, 8192, 1023, 'S', false }, { 5, 4096, 1023, 'S', false }, { 6, 8192, 1023, 'S', false },
            { 6, 4096, 1023, 'S', false }, { 6, 8192, 1023, 'R', false }, { 6, 4096, 1023, 'R', false } });
    }
    // top-k 4096 (budget 1024 pools, the selector's cap): only the Y forms clamp (511 pools); T 3, 5, 6 keep the cache's pools
    {
        auto s = shape(false, 6, KV, GF, NP, true);
        s.top_k = 4096;
        check_list("list-ycap", s, {
            { 1, KV, 511, 'S', false }, { 1, KV, 1, 'S', false }, { 2, KV, 511, 'S', false }, { 3, KV, NP, 'S', false },
            { 4, KV, 511, 'S', false }, { 5, KV, NP, 'S', false }, { 5, GF, 1024, 'S', false }, { 6, KV, NP, 'S', false },
            { 6, GF, 1024, 'S', false }, { 6, KV, NP, 'R', false }, { 6, GF, 1024, 'R', false } });
    }
    // the clamp itself
    {
        auto r = shape(false, 6, 8192, 4096, 2048, true);
        r.top_k = 8192;
        auto y = shape(false, 6, KV, GF, NP, true);
        y.top_k = 4096;
        const auto p = shape(false, 1024, KV, GF, NP, true);
        const auto h = shape(false, 1024, KV, GF, NP, false);
        const uint32_t a = llama_qsa_tok_reserve_pools(r, 1, 8192, 2048, false), b = llama_qsa_tok_reserve_pools(r, 5, 4096, 1024, true),
                       c = llama_qsa_tok_reserve_pools(p, 1024, KV, NP, false), d = llama_qsa_tok_reserve_pools(h, 17, KV, NP, false),
                       e = llama_qsa_tok_reserve_pools(r, 3, 8192, 600, false), f = llama_qsa_tok_reserve_pools(y, 4, KV, NP, false);
        check(a == 511 && b == 1023 && c == NP && d == 0 && e == 600 && f == 511, "reserve-pools",
              std::to_string(a) + " " + std::to_string(b) + " " + std::to_string(c) + " " + std::to_string(d) + " " + std::to_string(e) +
              " " + std::to_string(f));
    }
    // the eh_pairs topologies of an MTP list (hc 4, group 2, ubatch 64 - T 63 has a remainder product and a concat)
    {
        auto t_of = [](const llama_qsa_tok_reserve_shape & s) {
            std::vector<uint32_t> ts;
            for (const auto & a : llama_qsa_tok_reserve_list(s)) {
                if (std::find(ts.begin(), ts.end(), a.n_tokens) == ts.end()) {
                    ts.push_back(a.n_tokens);
                }
            }
            std::sort(ts.begin(), ts.end());
            return ts;
        };
        auto m2 = shape(true, 64, KV, GF, NP, true); m2.eh_group = 2;
        auto m4 = m2; m4.eh_group = 4;
        auto m0 = m2; m0.eh_group = 0;
        auto tg = shape(false, 64, KV, GF, NP, true); tg.eh_group = 2;
        const std::vector<uint32_t> base = { 1, 2, 3, 4, 5, 7, 8, 16, 17, 31, 32, 64 };
        const bool ok = t_of(m2) == std::vector<uint32_t>{ 1, 2, 3, 4, 5, 6, 7, 8, 15, 16, 17, 30, 31, 32, 63, 64 } &&
                        t_of(m4) == std::vector<uint32_t>{ 1, 2, 3, 4, 5, 7, 8, 15, 16, 17, 28, 31, 32, 63, 64 } &&
                        t_of(m0) == base && t_of(tg) == base &&
                        llama_qsa_tok_eh_edges(base, 8) == std::vector<uint32_t>{ 1, 2, 3, 4, 5, 7, 8, 15, 16, 17, 24, 31, 32, 63, 64 } &&
                        llama_qwen4_eh_group(4) == 2 && llama_qwen4_eh_group(2) == 4 && llama_qwen4_eh_group(1) == 8 &&
                        llama_qwen4_eh_group(9) == 1 && llama_qwen4_eh_group(0) == 1;
        check(ok, "mtp-eh-edges");
    }
    // the graphs of an MTP draft entry by the kind of sequence (4 sequences with a backend sampler, 4 outputs, 1 per
    // sequence: ONE graph of a sampled sequence with 1 output - what ubatch_prepare_reserve marks; mixed: also an unsampled one with all)
    {
        using og = std::vector<std::pair<uint32_t, int32_t>>;
        const og a = llama_qsa_tok_reserve_out_graphs(4, 1, 4, 8, [](int32_t) { return true; });
        const og b = llama_qsa_tok_reserve_out_graphs(4, 1, 4, 8, [](int32_t s) { return s == 2; });
        const og c = llama_qsa_tok_reserve_out_graphs(4, 1, 4, 8, [](int32_t) { return false; });
        const og d = llama_qsa_tok_reserve_out_graphs(4, 0, 2, 8, [](int32_t s) { return s == 0; });
        const og e = llama_qsa_tok_reserve_out_graphs(3, 8, 2, 8, [](int32_t s) { return s == 1; });
        // one sampled owner, T 63, 9 outputs per sequence: the full head at 9 and the shortlist head at 8
        // (8 row products and 7 concats); with 256 rows and a vocabulary of 1000 the shortlist takes at most 3
        const og f = llama_qsa_tok_reserve_out_graphs(63, 9, 1, 8, [](int32_t) { return true; });
        const og g = llama_qsa_tok_reserve_out_graphs(63, 9, 2, 1000/256, [](int32_t s) { return s == 0; });
        const bool ok = a == og{ { 1, 0 } } && b == og{ { 1, 2 }, { 4, 0 } } && c == og{ { 4, 0 } } && d == og{ { 1, 0 }, { 4, 1 } } &&
                        e == og{ { 3, 1 }, { 3, 0 } } && f == og{ { 9, 0 }, { 8, 0 } } && g == og{ { 9, 0 }, { 3, 0 }, { 63, 1 } } &&
                        LLAMA_QWEN4_SHORTLIST_MAX_OUT == 8;
        check(ok, "out-graphs");
    }
    // the outputs of a reserved graph: an MTP draft graph with outputs has every token an output, at most n_outputs_max
    {
        auto s = shape(true, 1024, KV, GF, NP, true);
        s.n_outputs_max = 4;
        auto u = s;
        u.n_outputs_max = UINT32_MAX;
        const llama_qsa_tok_reserve_alt big = { 1024, KV, NP, LLAMA_QSA_TOK_PIN_SCORED, true };
        const llama_qsa_tok_reserve_alt small = { 3, KV, NP, LLAMA_QSA_TOK_PIN_SCORED, true };
        const llama_qsa_tok_reserve_alt tgt = { 1024, KV, NP, LLAMA_QSA_TOK_PIN_SCORED, false };
        const int32_t a = llama_qsa_tok_reserve_outputs(s, big), b = llama_qsa_tok_reserve_outputs(s, small),
                      c = llama_qsa_tok_reserve_outputs(s, tgt), d = llama_qsa_tok_reserve_outputs(u, big);
        check(a == 4 && b == 3 && c == -1 && d == 1024, "outputs-cap",
              std::to_string(a) + " " + std::to_string(b) + " " + std::to_string(c) + " " + std::to_string(d));
    }
    {
        auto s0 = shape(false, 0, KV, GF, NP, true);
        auto s1 = shape(false, 1024, KV, GF, NP, true); s1.kpool = 0;
        auto s2 = shape(false, 1024, KV, GF, NP, true); s2.top_k = 3;
        auto s3 = shape(false, 1024, KV, GF, 0, true);
        auto s4 = shape(false, 1024, 0, GF, NP, true);
        const bool ok = llama_qsa_tok_reserve_list(s0).empty() && llama_qsa_tok_reserve_list(s1).empty() &&
                        llama_qsa_tok_reserve_list(s2).empty() && llama_qsa_tok_reserve_list(s3).empty() &&
                        llama_qsa_tok_reserve_list(s4).empty();
        check(ok, "list-degenerate", "no tokens / kpool 0 / top-k below kpool / no pools / no cells");
    }

    // the selector paths: the fused top-k indexer from 8 tokens on at max(2048, 4 n_top) padded pools
    {
        const bool ok = llama_qsa_sel_topk_shape(8, 2048, 512) && !llama_qsa_sel_topk_shape(8, 1984, 512) &&
                        !llama_qsa_sel_topk_shape(7, 131136, 512) && llama_qsa_sel_topk_shape(1024, 131136, 512) &&
                        llama_qsa_sel_topk_shape(8, 4096, 1024) && !llama_qsa_sel_topk_shape(8, 4032, 1024) &&
                        llama_qsa_sel_topk_shape(8, 2048, 256) && !llama_qsa_sel_topk_shape(8, 1024, 1024);
        check(ok, "sel-path-rule");
    }
    {
        auto s = shape(false, 1024, KV, GF, NP, true);
        auto s2 = s;
        s2.kpool = 2;
        const uint32_t a = llama_qsa_tok_score_pools(s, 8, NP), b = llama_qsa_tok_score_pools(s, 7, NP), c = llama_qsa_tok_score_pools(s, 8, 1983),
                       d = llama_qsa_tok_score_pools(s, 8, 1984), e = llama_qsa_tok_score_pools(s2, 16, KV/2);
        check(a == 1983 && b == 0 && c == 0 && d == 1983 && e == 4031, "score-pools",
              std::to_string(a) + " " + std::to_string(b) + " " + std::to_string(c) + " " + std::to_string(d) + " " + std::to_string(e));
    }

    // the range rule of the probe: ROWS_ONLY and a selector that takes the range read the pool-mask input, the stock selector an own
    // input, any other SCORED selector none (class U)
    {
        bool ok = true;
        for (int i = 0; i < 8; ++i) {
            const bool rows = i & 1, sel_range = i & 2, sel_stock = i & 4;
            const llama_qsa_tok_range want = rows || sel_range ? LLAMA_QSA_TOK_RANGE_MASK :
                                             sel_stock ? LLAMA_QSA_TOK_RANGE_OWN : LLAMA_QSA_TOK_RANGE_NONE;
            ok = ok && llama_qsa_tok_range_of(rows, sel_range, sel_stock) == want;
        }
        check(ok, "probe-range-rule");
    }
    // the probe against the hand lists: the stock selector (T >= 8 below 2048 padded pools: PS at the cache's cells, PW at the window)
    // reads the own range, every other graph the pool mask; none is refused (the near-cap SCORED gf4n band piece is class F)
    {
        std::vector<row> own;
        for (uint32_t t : { 8u, 16u, 17u, 31u, 32u, 1024u }) {
            own.emplace_back(t, KV, PS, 'S', false);
            own.emplace_back(t, GF, PW, 'S', false);
        }
        check_probe_list("probe-prod-q8", shape(false, 1024, KV, GF, NP, true), own);
    }
    check_probe_list("probe-prod-f16", shape(false, 1024, KV, GF, NP, false), { { 8, KV, PS, 'S', false }, { 16, KV, PS, 'S', false } });
    check_probe_list("probe-mtp-q8-t8", shape(true, 8, KV, GF, NP, true), { { 8, KV, PS, 'S', true }, { 8, GF, PW, 'S', true } });
    check_probe_list("probe-mtp-f16", shape(true, 4, KV, GF, NP, false), {});
    // the selector rule of the probe: the shape, the n_top cap of the HIP device (512) and the switches
    {
        const bool ok = ggml_qwen4_qsa_indexer_topk_max_k == 512 &&
                        llama_qsa_sel_topk(8, 2048, 512, true) && !llama_qsa_sel_topk(8, 2048, 512, false) &&
                        !llama_qsa_sel_topk(8, 1984, 512, true) && !llama_qsa_sel_topk(7, 131136, 512, true) &&
                        llama_qsa_sel_topk(1024, 131136, 512, true) && llama_qsa_sel_topk(8, 2048, 256, true) &&
                        llama_qsa_sel_topk_shape(8, 4160, 1024) && !llama_qsa_sel_topk(8, 4160, 1024, true) &&
                        llama_qsa_sel_topk_shape(8, 4096, 513) && !llama_qsa_sel_topk(8, 4096, 513, true);
        check(ok, "sel-topk-rule", "the shape, n_top <= 512 and the switches");
    }
    // n_top 1024 (kpool 2, top-k 2048), a cache of 8192 cells: 4096 pools (padded 4160) are of the top-k shape, but the device takes no
    // n_top above 512, so every SCORED graph from 8 tokens on is the stock selector with the own range
    {
        auto s = shape(false, 1024, 8192, 4096, 4096, true);
        s.kpool = 2;
        s.top_k = 2048;
        check_probe_s8("probe-ntop1024", s, { 8, 8192, 4096, 'S', false });
    }
    // the fused top-k indexer off (its entry, an eval callback, no fused TOP_K_MASK, or the lossy wmma indexer): the test lists
    g_topk_on = false;
    check_probe_s8("probe-topk-off-q8", shape(false, 1024, KV, GF, NP, true), { 8, KV, NP, 'S', false });
    check_probe_s8("probe-topk-off-mtp-q8-t8", shape(true, 8, KV, GF, NP, true), { 8, KV, NP, 'S', true });
    g_topk_on = true;

    // the class-rule inputs of a pinned reserve state
    {
        const auto a = llama_qsa_tok_ub_of(LLAMA_QSA_TOK_PIN_NONE, 5000, false);
        check(a.pos_max == 5000 && !a.one_owner, "ub-none");
        const auto b = llama_qsa_tok_ub_of(LLAMA_QSA_TOK_PIN_SCORED, 5000, false);
        check(b.pos_max == 0 && b.one_owner, "ub-pin-scored");
        const auto c = llama_qsa_tok_ub_of(LLAMA_QSA_TOK_PIN_ROWS_ONLY, 7000, false);
        check(c.pos_max == 0 && c.one_owner, "ub-pin-rows");
    }
    // the list mode
    check(llama_qsa_tok_rows_only_of(LLAMA_QSA_TOK_PIN_NONE, false, true) && !llama_qsa_tok_rows_only_of(LLAMA_QSA_TOK_PIN_NONE, false, false),
          "mode-none");
    check(!llama_qsa_tok_rows_only_of(LLAMA_QSA_TOK_PIN_SCORED, false, true), "mode-pin-scored");
    check(llama_qsa_tok_rows_only_of(LLAMA_QSA_TOK_PIN_ROWS_ONLY, false, false), "mode-pin-rows");
    check(!llama_qsa_tok_rows_only_of(LLAMA_QSA_TOK_PIN_ROWS_ONLY, true, false), "mode-pin-rows-draft");

    // the class of a reserve graph: its dummy ubatch has positions 0 (5000 here, to show that no position is read) and no single owner
    {
        const uint32_t MULTI = LLAMA_QSA_TOK_MISS_MULTI;
        auto miss = [](llama_qsa_tok_pin pin, uint32_t cfg_u, bool tok_on, bool body_on, bool kv_f16, uint32_t n_tokens, llama_pos pos,
                       bool owner) {
            const auto ub = llama_qsa_tok_ub_of(pin, pos, owner);
            return llama_qsa_tok_miss(cfg_u, tok_on, body_on, kv_f16, n_tokens, ub.pos_max, ub.one_owner, true);
        };
        const auto P = LLAMA_QSA_TOK_PIN_SCORED, N = LLAMA_QSA_TOK_PIN_NONE;
        check(miss(P, 0, true, true, false, 1024, 0, false) == 0, "class-pinned-f");
        check(miss(N, 0, true, true, false, 1024, 0, false) == MULTI, "class-unpinned-multi");
        check(miss(P, 1, true, true, false, 1024, 0, false) == LLAMA_QSA_TOK_MISS_CONFIG, "class-pinned-config");
        check(miss(P, 0, false, true, false, 1024, 0, false) == LLAMA_QSA_TOK_MISS_OFF, "class-pinned-off");
        check(miss(P, 0, true, true, true, 17, 0, false) == LLAMA_QSA_TOK_MISS_F16_RUNS && miss(P, 0, true, true, true, 16, 0, false) == 0,
              "class-pinned-f16");
        check(miss(P, 0, true, false, false, 1024, 5000, false) == 0 &&
              miss(N, 0, true, false, false, 1024, 5000, true) == LLAMA_QSA_TOK_MISS_BODY_OFF, "class-pinned-body");
    }

    // the largest padded window at or below the cap (pad 256 as llama_kv_cache::get_n_kv_pad, at most the cache's size)
    {
        auto pad_of = [](uint32_t size) {
            return [size](uint32_t n) { return pad_kv(size, n); };
        };
        check(llama_qsa_tok_kv_below(4102, pad_of(524288)) == 4096, "kv-below-pad256");
        check(llama_qsa_tok_kv_below(4102, pad_of(3000)) == 3000, "kv-below-small-cache");
        check(llama_qsa_tok_kv_below(255, pad_of(524288)) == 0, "kv-below-none");
        check(llama_qsa_tok_kv_below(4096, pad_of(524288)) == 4096, "kv-below-exact");
        check(llama_qsa_tok_kv_below(0, pad_of(524288)) == 0, "kv-below-zero");
    }

    // the line of a reserved graph
    {
        const std::string f = llama_qsa_tok_reserve_line(false, 1024, 4096, 1088, LLAMA_QSA_TOK_PIN_SCORED, 0, false, 7, 1, 2064);
        const std::string u = llama_qsa_tok_reserve_line(true, 1, 524288, 131136, LLAMA_QSA_TOK_PIN_SCORED, LLAMA_QSA_TOK_MISS_SHAPE, false,
                                                         -1, -1, 0);
        const std::string r = llama_qsa_tok_reserve_line(false, 7, 524288, 576, LLAMA_QSA_TOK_PIN_ROWS_ONLY, 0, true, 1, -1, 2064);
        const std::string fw = "QWEN4_QSA_TOK_RESERVE ctx=target T=1024 n_kv=4096 pools=1088 pin=scored class=F mode=scored form=7 builder=1 n_pack=2064 miss=0x0";
        const std::string uw = "QWEN4_QSA_TOK_RESERVE ctx=mtp T=1 n_kv=524288 pools=131136 pin=scored class=U mode=none form=-1 builder=-1 n_pack=0 miss=0x20";
        const std::string rw = "QWEN4_QSA_TOK_RESERVE ctx=target T=7 n_kv=524288 pools=576 pin=rows_only class=F mode=rows_only form=1 builder=-1 n_pack=2064 miss=0x0";
        check(f == fw, "line-f", f);
        check(u == uw, "line-u", u);
        check(r == rw, "line-rows", r);
        const std::regex re("^QWEN4_QSA_TOK_RESERVE ctx=(target|mtp) T=\\d+ n_kv=\\d+ pools=\\d+ pin=(scored|rows_only) class=(F|U) "
                            "mode=(scored|rows_only|none) form=-?\\d+ builder=-?\\d+ n_pack=\\d+ miss=0x[0-9a-f]+$");
        check(std::regex_match(f, re) && std::regex_match(u, re) && std::regex_match(r, re), "line-form");
    }

    // the coverage of the class-F calls by the reserve (every ubatch up to the one of the reserve; MTP draft graphs with outputs too)
    check_cover("cover-target-q8",  false, true);
    check_cover("cover-target-f16", false, false);
    check_cover("cover-mtp-q8",     true,  true);
    check_cover("cover-mtp-f16",    true,  false);
    // the admission of the reserve is the host plan's on every descriptor of the four families, and the plan refuses some calls the
    // selector chooses a form for (the Y forms' stride)
    check(adm_total.adm_disagree == 0 && adm_total.adm_agree > 0 && adm_total.plan_refused > 0, "admits-plan",
          std::to_string(adm_total.adm_agree) + " agree, " + std::to_string(adm_total.adm_disagree) + " differ, " +
          std::to_string(adm_total.plan_refused) + " chosen but refused by the plan" +
          (adm_total.first_adm.empty() ? "" : "; first difference: " + adm_total.first_adm));
    // the fused top-k indexer off (after admits-plan, which counts the four families above): the coverage holds, and every SCORED graph
    // and call from 8 tokens on reads the own range
    g_topk_on = false;
    check_cover("cover-target-q8-topk-off", false, true, true);
    g_topk_on = true;

    printf("test-qwen4-qsa-tok-reserve: %d checks, %d failed\n", n_pass + n_fail, n_fail);
    return n_fail == 0 ? 0 : 1;
}
