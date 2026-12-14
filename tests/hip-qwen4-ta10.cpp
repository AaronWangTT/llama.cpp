// hip-qwen4-ta10: check content-dependent dispatch boundaries in the class-F Qwen4 path.
// Each case runs the same op twice on ROCm0. The two inputs differ only in the
// inputs of LATER rows (or of a pool that only later rows see), so that an earlier row crosses the switch. The compared rows are the rows
// whose own inputs are the same in both arms; on the clean build they must be bit-equal. A sensitivity build (TA10_SENS=<case>, one
// planted per-row change in the branch of that case only, made after the dispatch decision) must differ in exactly the compared rows
// that the mirror of the dispatch rule predicts to take another branch, and nowhere else.
//   hip-qwen4-ta10 ABS_LIBDIR --case S1|S3|S4|S5a|S5b|S6 [--sens]
//   S5a: run with GGML_KPERF_OFF=qwen4.qsa_topk_stream2 (the streaming refine alone); the others with the defaults
//   GGML_KPERF_TRACE=qwen35moe.exptail,qwen35moe.mmids,qwen35moe.ffnm,qwen4.qsa_indexer_topk,qwen4.qsa_topk_stream2: the path lines read
// The cases (inputs synthetic, geometry of the test shapes):
//   S1  MUL_MAT_ID with exptail (256 experts, 8 used): gate / up 2048 -> 512 (Q4_K, Q5_K), down 512 -> 2048 (Q5_K, Q6_K), T 72 and 96.
//       W pairs: token 0 is the first member of expert 0, later tokens make its count 16 | 17, 32 | 33, 48 | 49 (width 16 -> 32 -> 48 -> 64).
//       D pair: token 0 alone on expert 1, later tokens put 63 | 64 columns on expert 0 (its segment moves to another descriptor).
//   S3  the ffnm op (T 2, 3, 4): the last token's input equal to token 0's (shares its 8 experts) vs one that shares none.
//   S4  qwen4.qsa_indexer_topk, Q8_0 pooled keys, k_top 512, 16 rows of one sequence over 2048 pools before the piece: row i sees
//       2048 + (i + 1) / 4 pools (kpool 4); the pool completed by rows 12..15 holds an element beyond the half range in arm B (global K
//       overflow: every row takes the exact fallback); compared rows 0..14.
//   S5a as S4 over 4096 pools, that pool with a large finite norm in arm B (d_max of every row rises: capture overflow, rescan).
//   S5b as S4 over 8192 pools (1024 groups), the same change (refine2 hands the rows to row_todo).
//   S6  48 rows over 4352 pools (coarse v3 with its short epilogue): pools 0..31 rank first for rows 0..14; row 15's Q (1000) puts its scores
//       on them above 65504 in arm B: the 16 rows of that wave take the cert_v2 epilogue; compared rows 0..14 and 16..47.
// Compared: S1 every output row (token, slot); S3 every output row; S4-S6 the pick set of the row (sorted pool ids, -1 kept as a value),
// the raw order of the picks is information only.
// Exit: 0 every pair as its matrix row; 1 FAIL (clean build: a compared row differs); 2 INVALID (a refused op, no device, a path line
// missing, a crossing the A arm already shows, a case input that does not hold, a sensitivity pair off its prediction).
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-q35moe-ffn.h"
#include "ggml-qwen4-qsa.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <set>
#include <string>
#include <vector>

static int g_n_check = 0, g_n_fail = 0, g_n_invalid = 0;

static void verdict(bool ok, bool fail_is_invalid, const std::string & what) {
    g_n_check++;
    if (!ok) {
        (fail_is_invalid ? g_n_invalid : g_n_fail)++;
    }
    printf("%s %s\n", ok ? "OK     " : (fail_is_invalid ? "INVALID" : "FAIL   "), what.c_str());
    fflush(stdout);
}

// the path lines of the backend (GGML_KPERF_TRACE)
static std::map<std::string, int> g_trace;
static std::vector<std::string>  g_stats; // QWEN4_QSA_INDEXER_TOPK_HIT / _STATS / QWEN4_QSA_TOPK_SPLIT_STATS lines of the current run
static std::vector<std::string>  g_sens;  // "TA10_SENS case N in this unit": the sensitivity build set its case in a unit (never in a clean build)

static void log_cb(ggml_log_level level, const char * text, void *) {
    static const char * const tags[] = { "Q35MOE_EXPTAIL_HIT", "Q35MOE_MMIDS_HIT", "Q35MOE_FFNM_HIT", "QWEN4_QSA_INDEXER_TOPK_HIT" };
    for (const char * t : tags) {
        if (strstr(text, t) != nullptr) {
            g_trace[t]++;
        }
    }
    if (strstr(text, "QWEN4_QSA_INDEXER_TOPK_") != nullptr || strstr(text, "QWEN4_QSA_TOPK_SPLIT_STATS") != nullptr) {
        g_stats.push_back(text);
    }
    if (strstr(text, "TA10_SENS case ") != nullptr) {
        g_sens.push_back(text);
    }
    if (level == GGML_LOG_LEVEL_ERROR || level == GGML_LOG_LEVEL_WARN) {
        fputs(text, stderr);
    }
}

static void fill_rand(std::vector<float> & v, uint32_t seed, float scale) {
    uint32_t x = seed * 2654435761u + 12345u;
    for (float & e : v) {
        x = x * 1664525u + 1013904223u;
        e = ((float) (int32_t) x / 2147483648.0f) * scale;
    }
}

static ggml_backend_t g_rocm = nullptr;
static int            g_n_graph_rocm = 0; // graphs computed, each of them wholly on ROCm0

// one graph forced onto ROCm0: every node must be supported by ROCm0 (else the graph is not run and the case is INVALID), every tensor
// of ctx (inputs, intermediate results, output) is allocated in ONE buffer of ROCm0 and the graph is computed by the ROCm0 backend
// itself - no scheduler, so no node can move to the CPU (a scheduler places a node whose sources are all unallocated graph inputs on
// the CPU). The weights live in ROCm0 buffers allocated before. Inputs are set after the allocation.
static bool run_graph(ggml_context * ctx, ggml_tensor * out, const std::vector<std::pair<ggml_tensor *, const void *>> & inputs,
        std::vector<uint8_t> & result) {
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);
    for (int i = 0; i < ggml_graph_n_nodes(gf); i++) {
        ggml_tensor * node = ggml_graph_node(gf, i);
        if (!ggml_backend_supports_op(g_rocm, node)) {
            printf("ROCm0 does not take node %d (%s, '%s'): the graph is not run\n", i, ggml_op_desc(node), node->name);
            return false;
        }
    }
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, g_rocm);
    if (buf == nullptr) {
        printf("no ROCm0 buffer for the graph\n");
        return false;
    }
    for (int i = 0; i < ggml_graph_n_nodes(gf); i++) {
        const ggml_tensor *   node = ggml_graph_node(gf, i);
        ggml_backend_buffer_t nb   = node->view_src ? node->view_src->buffer : node->buffer;
        if (nb == nullptr || ggml_backend_buffer_get_type(nb) != ggml_backend_get_default_buffer_type(g_rocm)) {
            printf("node %d (%s) is not in a ROCm0 buffer: the graph is not run\n", i, ggml_op_desc(node));
            ggml_backend_buffer_free(buf);
            return false;
        }
    }
    for (const auto & [t, data] : inputs) {
        ggml_backend_tensor_set(t, data, 0, ggml_nbytes(t));
    }
    const bool ok = ggml_backend_graph_compute(g_rocm, gf) == GGML_STATUS_SUCCESS;
    if (ok) {
        result.resize(ggml_nbytes(out));
        ggml_backend_tensor_get(out, result.data(), 0, result.size());
        g_n_graph_rocm++;
    }
    ggml_backend_buffer_free(buf);
    return ok;
}

// ===================================================================================================================== S1 (exptail)
static constexpr int N_EXP  = 256;
static constexpr int N_USED = 8;
static constexpr int TW     = 64; // q35moe_exptail_width

struct seg_t {
    int w    = 0; // body width 16 / 32 / 48 / 64
    int desc = 0; // descriptor index
};

// the mirror of the tile specs of q35moe_mm_ids / mm_ids_helper for a tile width of 64 (q35moe-exptail.cuh:811-819): per (token, slot)
// the width of its segment and the descriptor index of that segment
static std::vector<seg_t> mirror_specs(const std::vector<int32_t> & ids, int T) {
    std::vector<seg_t> res(size_t(T) * N_USED);
    int nex_prev = 0;
    for (int e = 0; e < N_EXP; e++) {
        std::vector<int> cols; // (token, slot) in token order
        for (int t = 0; t < T; t++) {
            for (int j = 0; j < N_USED; j++) {
                if (ids[size_t(t) * N_USED + j] == e) {
                    cols.push_back(t * N_USED + j);
                }
            }
        }
        const int n = (int) cols.size();
        int col_low  = nex_prev;
        int col_high = nex_prev + std::min(TW, n);
        std::vector<std::pair<std::pair<int, int>, int>> segs; // ([lo, hi), descriptor)
        while (col_high > (col_low + TW - 1) / TW * TW) {
            segs.push_back({ { col_low, col_high }, (col_low + TW - 1) / TW });
            col_low  = col_high;
            col_high = std::min(col_high + TW, nex_prev + n);
        }
        segs.push_back({ { col_low, col_high }, (T * N_USED + TW - 1) / TW + e });
        for (int r = 0; r < n; r++) {
            const int col = nex_prev + r;
            for (const auto & s : segs) {
                if (col >= s.first.first && col < s.first.second) {
                    const int useful = s.first.second - s.first.first;
                    res[cols[r]] = { useful <= 16 ? 16 : useful <= 32 ? 32 : useful <= 48 ? 48 : 64, s.second };
                }
            }
        }
        nex_prev += n;
    }
    return res;
}

// the ids of a pair arm: token 0 has e0 in slot 0 and 10..16 after it; token t >= 1 has 8 experts of 17..255; the tokens of `on`
// put expert `ex` into their slot 7
static std::vector<int32_t> make_ids(int T, int e0, int ex, const std::vector<int> & on) {
    std::vector<int32_t> ids(size_t(T) * N_USED);
    for (int t = 0; t < T; t++) {
        for (int j = 0; j < N_USED; j++) {
            ids[size_t(t) * N_USED + j] = t == 0 ? (j == 0 ? e0 : 9 + j) : 17 + (t * N_USED + j) % 239;
        }
    }
    for (int t : on) {
        ids[size_t(t) * N_USED + 7] = ex;
    }
    return ids;
}

struct moe_weights {
    ggml_context *        ctx = nullptr;
    ggml_backend_buffer_t buf = nullptr;
    ggml_tensor *         w   = nullptr;
    ~moe_weights() {
        if (buf) ggml_backend_buffer_free(buf);
        if (ctx) ggml_free(ctx);
    }
};

static bool make_weights(moe_weights & mw, ggml_type type, int64_t k, int64_t n) {
    mw.ctx = ggml_init({ ggml_tensor_overhead() * 4, nullptr, true });
    mw.w   = ggml_new_tensor_3d(mw.ctx, type, k, n, N_EXP);
    // exptail takes the expert weights of qwen35moe / qwen4exp by shape, type and name (q35moe_exptail_weight)
    ggml_set_name(mw.w, k == ggml_q35moe_n_embd ? "blk.0.ffn_up_exps.weight" : "blk.0.ffn_down_exps.weight");
    mw.buf = ggml_backend_alloc_ctx_tensors(mw.ctx, g_rocm);
    if (!mw.buf) {
        return false;
    }
    ggml_backend_buffer_set_usage(mw.buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    const size_t slice = ggml_row_size(type, k) * n;
    std::vector<float> f(size_t(k) * n);
    std::vector<std::vector<uint8_t>> q(8, std::vector<uint8_t>(slice)); // 8 distinct slices, expert e takes slice e % 8
    for (int i = 0; i < 8; i++) {
        fill_rand(f, 7000 + i * 97, 0.2f);
        ggml_quantize_chunk(type, f.data(), q[i].data(), 0, n, k, nullptr);
    }
    for (int e = 0; e < N_EXP; e++) {
        ggml_backend_tensor_set(mw.w, q[e % 8].data(), size_t(e) * slice, slice);
    }
    return true;
}

// one MUL_MAT_ID: src1 [k, 1 or 8, T], dst rows per (token, slot)
static bool run_mmid(const moe_weights & mw, int T, bool down, const std::vector<int32_t> & ids, std::vector<float> & out) {
    const int64_t k = mw.w->ne[0];
    ggml_context * ctx = ggml_init({ ggml_tensor_overhead() * 16 + ggml_graph_overhead(), nullptr, true });
    ggml_tensor * x  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, k, down ? N_USED : 1, T);
    ggml_tensor * ti = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, N_USED, T);
    ggml_set_input(x);
    ggml_set_input(ti);
    ggml_tensor * dst = ggml_mul_mat_id(ctx, mw.w, x, ti);
    ggml_set_output(dst);
    std::vector<float> hx(ggml_nelements(x));
    fill_rand(hx, 9100 + (uint32_t) T, 0.6f);
    std::vector<uint8_t> res;
    const bool ok = run_graph(ctx, dst, { { x, hx.data() }, { ti, ids.data() } }, res);
    ggml_free(ctx);
    if (ok) {
        out.resize(res.size() / sizeof(float));
        memcpy(out.data(), res.data(), res.size());
    }
    return ok;
}

// compares the rows of two outputs bit for bit; want_diff[r]: the sensitivity build's prediction for row r
static void judge_rows(const std::string & name, const std::vector<float> & a, const std::vector<float> & b, int64_t row_len,
        const std::vector<int> & rows, const std::vector<bool> & want_diff, bool sens) {
    int n_eq = 0, n_diff = 0, n_off = 0;
    std::string off;
    for (size_t i = 0; i < rows.size(); i++) {
        const int r = rows[i];
        const bool diff = memcmp(a.data() + size_t(r) * row_len, b.data() + size_t(r) * row_len, size_t(row_len) * sizeof(float)) != 0;
        (diff ? n_diff : n_eq)++;
        const bool want = sens ? want_diff[i] : false;
        if (diff != want) {
            n_off++;
            if (off.size() < 200) {
                off += " " + std::to_string(r) + (diff ? ":DIFF" : ":EQ");
            }
        }
    }
    int n_want = 0;
    for (size_t i = 0; i < rows.size(); i++) {
        n_want += sens && want_diff[i];
    }
    verdict(n_off == 0, sens, name + ": " + std::to_string(rows.size()) + " compared rows, " + std::to_string(n_diff) + " differ (expected " +
            std::to_string(n_want) + ")" + (off.empty() ? "" : ", off:" + off));
}

static void case_s1(bool sens) {
    struct shape_t { ggml_type type; bool down; const char * name; };
    const shape_t shapes[] = { { GGML_TYPE_Q4_K, false, "up Q4_K" }, { GGML_TYPE_Q5_K, false, "up Q5_K" },
                               { GGML_TYPE_Q5_K, true, "down Q5_K" }, { GGML_TYPE_Q6_K, true, "down Q6_K" } };
    for (const auto & sh : shapes) {
        moe_weights mw;
        const int64_t k = sh.down ? ggml_q35moe_n_ff : ggml_q35moe_n_embd;
        const int64_t n = sh.down ? ggml_q35moe_n_embd : ggml_q35moe_n_ff;
        if (!make_weights(mw, sh.type, k, n)) {
            verdict(false, true, std::string("S1 ") + sh.name + ": weights on ROCm0");
            continue;
        }
        for (const int T : { 72, 96 }) {
            struct pair_t { std::string name; int e0, ex; std::vector<int> on_a, on_b; };
            std::vector<pair_t> pairs;
            for (const int c : { 16, 32, 48 }) {
                pair_t p { "W " + std::to_string(c) + "|" + std::to_string(c + 1), 0, 0, {}, {} };
                for (int t = 1; t < c; t++) p.on_a.push_back(t);
                p.on_b = p.on_a;
                p.on_b.push_back(c);
                pairs.push_back(p);
            }
            {
                pair_t p { "D 63|64", 1, 0, {}, {} };
                for (int t = 1; t <= 63; t++) p.on_a.push_back(t);
                p.on_b = p.on_a;
                p.on_b.push_back(64);
                pairs.push_back(p);
            }
            for (const auto & p : pairs) {
                const std::string name = std::string("S1 ") + sh.name + " T" + std::to_string(T) + " " + p.name;
                const auto ids_a = make_ids(T, p.e0, p.ex, p.on_a);
                const auto ids_b = make_ids(T, p.e0, p.ex, p.on_b);
                const auto sa = mirror_specs(ids_a, T);
                const auto sb = mirror_specs(ids_b, T);
                // compared: every (token, slot) of the tokens whose ids are equal in both arms
                std::vector<int> rows;
                std::vector<bool> want;
                for (int t = 0; t < T; t++) {
                    if (!std::equal(ids_a.begin() + t * N_USED, ids_a.begin() + (t + 1) * N_USED, ids_b.begin() + t * N_USED)) {
                        continue;
                    }
                    for (int j = 0; j < N_USED; j++) {
                        const int r = t * N_USED + j;
                        rows.push_back(r);
                        want.push_back(sa[r].w != sb[r].w || sa[r].desc != sb[r].desc);
                    }
                }
                const seg_t a0 = sa[0], b0 = sb[0];
                printf("%s: mirror, row (0, 0): A width %d descriptor %d, B width %d descriptor %d\n", name.c_str(), a0.w, a0.desc, b0.w, b0.desc);
                verdict(a0.w != b0.w || a0.desc != b0.desc, true, name + ": the mirror crosses the switch at row (0, 0)");
                std::vector<float> oa, ob;
                const int hits0 = g_trace["Q35MOE_EXPTAIL_HIT"];
                if (!run_mmid(mw, T, sh.down, ids_a, oa) || !run_mmid(mw, T, sh.down, ids_b, ob)) {
                    verdict(false, true, name + ": the op ran on ROCm0");
                    continue;
                }
                verdict(g_trace["Q35MOE_EXPTAIL_HIT"] - hits0 == 2, true, name + ": both arms took qwen35moe.exptail (Q35MOE_EXPTAIL_HIT lines)");
                judge_rows(name, oa, ob, n, rows, want, sens);
                bool r0 = false;
                for (size_t i = 0; i < rows.size(); i++) {
                    r0 = r0 || (rows[i] == 0 && want[i]);
                }
                verdict(r0, true, name + ": row (0, 0) is in the predicted set of the sensitivity build");
            }
        }
    }
}

// ===================================================================================================================== S3 (ffnm)
static void case_s3(bool sens) {
    const int64_t n_embd = ggml_q35moe_n_embd, n_ff = ggml_q35moe_n_ff;
    ggml_context * wctx = ggml_init({ 16 * 1024 * 1024, nullptr, true });
    ggml_tensor * ws[8] = {
        ggml_new_tensor_2d(wctx, GGML_TYPE_F32,  n_embd, N_EXP),
        ggml_new_tensor_3d(wctx, GGML_TYPE_Q5_K, n_embd, n_ff, N_EXP),
        ggml_new_tensor_3d(wctx, GGML_TYPE_Q5_K, n_embd, n_ff, N_EXP),
        ggml_new_tensor_3d(wctx, GGML_TYPE_Q6_K, n_ff, n_embd, N_EXP),
        ggml_new_tensor_1d(wctx, GGML_TYPE_F32,  n_embd),
        ggml_new_tensor_2d(wctx, GGML_TYPE_Q8_0, n_embd, n_ff),
        ggml_new_tensor_2d(wctx, GGML_TYPE_Q8_0, n_embd, n_ff),
        ggml_new_tensor_2d(wctx, GGML_TYPE_Q8_0, n_ff, n_embd),
    };
    ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors(wctx, g_rocm);
    if (wbuf == nullptr) {
        verdict(false, true, "S3: the weights on ROCm0 (allocation failed)");
        ggml_free(wctx);
        return;
    }
    ggml_backend_buffer_set_usage(wbuf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    for (int i = 0; i < 8; i++) {
        ggml_tensor * t = ws[i];
        if (t->type == GGML_TYPE_F32) {
            std::vector<float> v(ggml_nelements(t));
            fill_rand(v, 1001 + i, 0.25f);
            ggml_backend_tensor_set(t, v.data(), 0, ggml_nbytes(t));
            continue;
        }
        const int64_t ne2 = t->ne[2];
        const size_t slice = ggml_row_size(t->type, t->ne[0]) * t->ne[1];
        std::vector<float> f(t->ne[0] * t->ne[1]);
        std::vector<std::vector<uint8_t>> q(std::min<int64_t>(8, ne2), std::vector<uint8_t>(slice)); // expert e takes slice e % 8
        for (size_t j = 0; j < q.size(); j++) {
            fill_rand(f, 2000 + i * 31 + (uint32_t) j * 97, 0.2f);
            ggml_quantize_chunk(t->type, f.data(), q[j].data(), 0, t->ne[1], t->ne[0], nullptr);
        }
        for (int64_t e = 0; e < ne2; e++) {
            ggml_backend_tensor_set(t, q[e % q.size()].data(), e * slice, slice);
        }
    }
    // the routing of each token: the stock router and top-k on ROCm0 with the same inputs
    auto route = [&](const std::vector<float> & hx, int T, std::vector<int32_t> & sel) -> bool {
        ggml_context * ctx = ggml_init({ ggml_tensor_overhead() * 16 + ggml_graph_overhead(), nullptr, true });
        ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, T);
        ggml_set_input(x);
        ggml_tensor * probs = ggml_soft_max(ctx, ggml_mul_mat(ctx, ws[0], x));
        ggml_tensor * s     = ggml_cont(ctx, ggml_argsort_top_k(ctx, probs, N_USED)); // [N_USED, T], the view made contiguous
        ggml_set_output(s);
        std::vector<uint8_t> res;
        const bool ok = run_graph(ctx, s, { { x, hx.data() } }, res);
        ggml_free(ctx);
        sel.assign((const int32_t *) res.data(), (const int32_t *) res.data() + (ok ? size_t(N_USED) * T : 0));
        return ok;
    };
    auto run_ffnm = [&](const std::vector<float> & hx, int T, std::vector<float> & out) -> bool {
        ggml_context * ctx = ggml_init({ ggml_tensor_overhead() * 16 + ggml_graph_overhead(), nullptr, true });
        ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, T);
        ggml_set_input(x);
        ggml_tensor * y = ggml_q35moe_try_ffnm(ctx, x, nullptr, ws);
        if (!y) {
            ggml_free(ctx);
            return false;
        }
        ggml_set_output(y);
        std::vector<uint8_t> res;
        const bool ok = run_graph(ctx, y, { { x, hx.data() } }, res);
        ggml_free(ctx);
        out.assign((const float *) res.data(), (const float *) res.data() + (ok ? res.size() / sizeof(float) : 0));
        return ok;
    };
    // per token: the (expert, m) pairs of the experts it owns with m > 1 (the owner is the earliest token that picked the expert)
    auto owned = [&](const std::vector<int32_t> & sel, int T) {
        std::vector<std::set<std::pair<int, int>>> res(T);
        std::map<int, std::vector<int>> by_e;
        for (int t = 0; t < T; t++) {
            for (int j = 0; j < N_USED; j++) {
                by_e[sel[size_t(t) * N_USED + j]].push_back(t);
            }
        }
        for (const auto & [e, ts] : by_e) {
            if (ts.size() > 1) {
                res[*std::min_element(ts.begin(), ts.end())].insert({ e, (int) ts.size() });
            }
        }
        return res;
    };
    for (const int T : { 2, 3, 4 }) {
        const std::string name = "S3 T" + std::to_string(T) + " later token " + std::to_string(T - 1);
        std::vector<float> hx(size_t(n_embd) * T);
        fill_rand(hx, 3100 + (uint32_t) T, 0.6f);
        std::vector<float> hb = hx; // B: the last token = token 0
        std::copy(hx.begin(), hx.begin() + n_embd, hb.begin() + size_t(T - 1) * n_embd);
        std::vector<int32_t> sel_a, sel_b;
        // A: the last token from the first seed whose routing shares none of token 0's experts
        bool found = false;
        std::vector<float> ha = hx;
        for (uint32_t seed = 0; seed < 64 && !found; seed++) {
            std::vector<float> last(n_embd);
            fill_rand(last, 5000 + seed, 0.6f);
            std::copy(last.begin(), last.end(), ha.begin() + size_t(T - 1) * n_embd);
            if (!route(ha, T, sel_a)) {
                break;
            }
            std::set<int> e0(sel_a.begin(), sel_a.begin() + N_USED);
            found = std::none_of(sel_a.begin() + size_t(T - 1) * N_USED, sel_a.begin() + size_t(T) * N_USED, [&](int e) { return e0.count(e) > 0; });
        }
        verdict(found, true, name + ": arm A: a last token that shares none of token 0's experts");
        if (!found || !route(hb, T, sel_b)) {
            verdict(false, true, name + ": the routing of both arms");
            continue;
        }
        const bool shares_all = std::is_permutation(sel_b.begin(), sel_b.begin() + N_USED, sel_b.begin() + size_t(T - 1) * N_USED);
        verdict(shares_all, true, name + ": arm B: the last token picks token 0's 8 experts");
        const auto oa = owned(sel_a, T), ob = owned(sel_b, T);
        std::vector<int> rows;
        std::vector<bool> want;
        for (int t = 0; t + 1 < T; t++) {
            rows.push_back(t);
            want.push_back(oa[t] != ob[t]);
        }
        verdict(!want.empty() && want[0], true, name + ": row 0 is in the predicted set (it owns its experts with m 1 in A, 2 in B)");
        std::vector<float> ya, yb;
        const int hits0 = g_trace["Q35MOE_FFNM_HIT"];
        if (!run_ffnm(ha, T, ya) || !run_ffnm(hb, T, yb)) {
            verdict(false, true, name + ": the ffnm op ran on ROCm0");
            continue;
        }
        verdict(g_trace["Q35MOE_FFNM_HIT"] - hits0 == 2, true, name + ": both arms took qwen35moe.ffnm on ROCm0 (Q35MOE_FFNM_HIT lines)");
        judge_rows(name, ya, yb, n_embd, rows, want, sens);
    }
    ggml_backend_buffer_free(wbuf);
    ggml_free(wctx);
}

// ===================================================================================================================== S4 S5a S5b S6
static constexpr int64_t D = 128, N_HEAD = 4;
static constexpr int32_t K_TOP = 512;

struct idx_case {
    int64_t T;
    int64_t base;        // pools before the piece
    int64_t n_pool;      // base + T / 4
    std::vector<float> q, k, w; // q [D, N_HEAD, T], k [2D, n_pool] (the pooled half second), w [N_HEAD, T]
    std::vector<int32_t> range;  // {p0, nv} per row
};

static idx_case make_idx_case(int64_t T, int64_t base, uint32_t seed) {
    idx_case c;
    c.T = T;
    c.base = base;
    c.n_pool = base + T / 4;
    c.q.resize(size_t(D) * N_HEAD * T);
    c.k.resize(size_t(2 * D) * c.n_pool);
    c.w.resize(size_t(N_HEAD) * T);
    fill_rand(c.q, seed + 1, 1.5f);
    fill_rand(c.k, seed + 2, 1.5f);
    fill_rand(c.w, seed + 3, 0.1f);
    for (float & v : c.w) v = 0.15f + v;
    c.range.resize(size_t(2) * T);
    for (int64_t i = 0; i < T; i++) {
        c.range[2 * i + 0] = 0;
        c.range[2 * i + 1] = int32_t(base + (i + 1) / 4); // kpool 4: the pools that end at or before the row
    }
    return c;
}

static float * pooled(idx_case & c, int64_t p) {
    return c.k.data() + size_t(p) * 2 * D + D;
}

static bool run_idx(const idx_case & c, std::vector<int32_t> & out) {
    ggml_context * ctx = ggml_init({ ggml_tensor_overhead() * 32 + ggml_graph_overhead(), nullptr, true });
    ggml_tensor * q       = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, D, N_HEAD, c.T, 1);
    ggml_tensor * k_store = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, 2 * D, c.n_pool);
    ggml_tensor * k_pool  = ggml_view_2d(ctx, k_store, D, c.n_pool, k_store->nb[1], ggml_row_size(GGML_TYPE_Q8_0, D));
    ggml_tensor * cells   = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, c.n_pool);
    ggml_tensor * w       = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, N_HEAD, c.T, 1, 1);
    ggml_tensor * m       = ggml_new_tensor_4d(ctx, GGML_TYPE_I32, 2, c.T, 1, 1);
    for (ggml_tensor * t : { q, k_store, cells, w, m }) {
        ggml_set_input(t);
    }
    ggml_tensor * top = ggml_qwen4_try_qsa_indexer_topk(ctx, q, k_pool, cells, w, m, K_TOP);
    if (top == nullptr) {
        ggml_free(ctx);
        return false;
    }
    ggml_set_output(top);
    std::vector<uint8_t> kq(ggml_nbytes(k_store));
    ggml_quantize_chunk(GGML_TYPE_Q8_0, c.k.data(), kq.data(), 0, c.n_pool, 2 * D, nullptr);
    std::vector<int32_t> cell(c.n_pool);
    for (int64_t p = 0; p < c.n_pool; p++) cell[p] = int32_t(p);
    std::vector<uint8_t> res;
    g_stats.clear();
    const bool ok = run_graph(ctx, top, { { q, c.q.data() }, { k_store, kq.data() }, { cells, cell.data() }, { w, c.w.data() }, { m, c.range.data() } }, res);
    ggml_free(ctx);
    out.assign((const int32_t *) res.data(), (const int32_t *) res.data() + (ok ? size_t(K_TOP) * c.T : 0));
    return ok;
}

// a number after key= in the stats lines of the last run, summed over the lines (-1: no such line)
static long stat_of(const char * line_tag, const char * key) {
    long sum = -1;
    for (const auto & l : g_stats) {
        if (l.find(line_tag) == std::string::npos) {
            continue;
        }
        const size_t p = l.find(std::string(" ") + key + "=");
        if (p != std::string::npos) {
            sum = std::max(sum, 0L) + strtol(l.c_str() + p + strlen(key) + 2, nullptr, 10);
        }
    }
    return sum;
}

// the pick sets of the compared rows (sorted ids) as float-free rows for judge_rows: one row = K_TOP ints
static void judge_picks(const std::string & name, const std::vector<int32_t> & a, const std::vector<int32_t> & b, const std::vector<int> & rows,
        const std::vector<bool> & want, bool sens) {
    std::vector<float> sa, sb; // the sorted sets bit-cast into float slots
    auto sorted = [](const std::vector<int32_t> & v, std::vector<float> & s) {
        s.resize(v.size());
        for (size_t r = 0; r < v.size() / K_TOP; r++) {
            std::vector<int32_t> row(v.begin() + r * K_TOP, v.begin() + (r + 1) * K_TOP);
            std::sort(row.begin(), row.end());
            memcpy(s.data() + r * K_TOP, row.data(), K_TOP * sizeof(int32_t));
        }
    };
    sorted(a, sa);
    sorted(b, sb);
    judge_rows(name + " (pick sets)", sa, sb, K_TOP, rows, want, sens);
    int n_order = 0;
    for (int r : rows) {
        n_order += memcmp(a.data() + size_t(r) * K_TOP, b.data() + size_t(r) * K_TOP, K_TOP * sizeof(int32_t)) != 0;
    }
    printf("%s: raw pick order differs in %d of %zu compared rows (information)\n", name.c_str(), n_order, rows.size());
}

// the largest |element| of a pooled key after the Q8_0 round trip and the F16 staging of the kernels (inf: beyond the F16 range, the
// global K overflow of the coarse kernels)
static float q8_half_max(const float * row) {
    std::vector<uint8_t> q(ggml_row_size(GGML_TYPE_Q8_0, D));
    ggml_quantize_chunk(GGML_TYPE_Q8_0, row, q.data(), 0, 1, D, nullptr);
    float mx = 0.0f;
    for (int64_t b = 0; b < D / 32; b++) {
        const uint8_t * blk = q.data() + b * 34;
        ggml_fp16_t dh;
        memcpy(&dh, blk, sizeof(dh));
        const float d = ggml_fp16_to_fp32(dh);
        for (int i = 0; i < 32; i++) {
            const float v = ggml_fp16_to_fp32(ggml_fp32_to_fp16(d * (float) (int8_t) blk[2 + i]));
            mx = std::max(mx, std::isfinite(v) ? std::fabs(v) : INFINITY);
        }
    }
    return mx;
}

static float idx_half_max(idx_case & c) {
    float mx = 0.0f;
    for (int64_t p = 0; p < c.n_pool; p++) {
        mx = std::max(mx, q8_half_max(pooled(c, p)));
    }
    return mx;
}

// the score of row t on pool p with F32 keys (host mirror for the size checks of the case; the kernels stage K in F16 after Q8_0)
static double host_score(const idx_case & c, int64_t t, int64_t p) {
    double s = 0.0;
    for (int64_t h = 0; h < N_HEAD; h++) {
        double qk = 0.0;
        for (int64_t d = 0; d < D; d++) {
            qk += double(c.q[size_t(t) * D * N_HEAD + h * D + d]) * double(c.k[size_t(p) * 2 * D + D + d]);
        }
        s += std::max(qk, 0.0) * double(c.w[size_t(t) * N_HEAD + h]);
    }
    return s;
}

// the path line of the last run holds `want`
static bool hit_has(const std::string & want) {
    for (const auto & l : g_stats) {
        if (l.find("QWEN4_QSA_INDEXER_TOPK_HIT") != std::string::npos && l.find(want) != std::string::npos) {
            return true;
        }
    }
    return false;
}

static void case_idx(const std::string & which, bool sens) {
    const bool s6 = which == "S6";
    const int64_t T    = s6 ? 48 : 16;
    const int64_t base = which == "S4" ? 2048 : which == "S5a" ? 4096 : which == "S5b" ? 8192 : 4352;
    idx_case ca = make_idx_case(T, base, 4242);
    std::vector<int> rows;
    const std::string path = std::string("mode=") + (s6 ? "v3e_kreg16x256" : "v2_persk32x64") + " range=1 stream2=" + (which == "S5a" ? "0" : "1");
    struct stats_t { long fb, ovf, pa; bool split_kernel; };
    auto stats = [&](const char * kernel) {
        return stats_t { stat_of("QWEN4_QSA_INDEXER_TOPK_STATS", "fb_rows"), stat_of("QWEN4_QSA_INDEXER_TOPK_STATS", "cand_ovf"),
            stat_of("QWEN4_QSA_TOPK_SPLIT_STATS", "pa_ovf"),
            std::any_of(g_stats.begin(), g_stats.end(), [&](const std::string & l) { return l.find(std::string("kernel=") + kernel + " ") != std::string::npos; }) };
    };
    const char * kernel = which == "S5a" ? "stream" : "stream2";
    if (!s6) {
        // row 15 sees the changed pool; its Q is negative on element 0 in every head (both arms), so that its score there stays finite
        // and small in arm B (no non-finite visible score, no fallback of row 15 through its own scores)
        for (int64_t h = 0; h < N_HEAD; h++) {
            float & q0 = ca.q[size_t(15) * D * N_HEAD + h * D];
            q0 = -std::fabs(q0) - 1.0f;
        }
        // the pool completed by rows 12..15 (only row 15 sees it): one key element beyond the F16 range (S4) or a large finite norm (S5)
        const int64_t p = base + 3;
        idx_case cb = ca;
        pooled(cb, p)[0] = which == "S4" ? 1.0e5f : 11000.0f;
        for (int r = 0; r < 15; r++) rows.push_back(r);
        verdict(ca.range[2 * 14 + 1] <= p && cb.range[2 * 15 + 1] > p, true, which + ": the changed pool " + std::to_string(p) +
                " is seen by row 15 only (nv of row 14: " + std::to_string(ca.range[2 * 14 + 1]) + ", of row 15: " + std::to_string(cb.range[2 * 15 + 1]) + ")");
        const float ha = idx_half_max(ca), hb = idx_half_max(cb);
        printf("%s: largest pooled key element after Q8_0 and F16: A %g, B %g\n", which.c_str(), ha, hb);
        verdict(ha <= 65504.0f && (which == "S4" ? std::isinf(hb) : hb <= 65504.0f), true,
                which + (which == "S4" ? ": the key of arm B (only) is beyond the F16 range" : ": no key beyond the F16 range in either arm"));
        std::vector<int32_t> oa, ob;
        if (!run_idx(ca, oa)) {
            verdict(false, true, which + ": the op ran (arm A)");
            return;
        }
        const stats_t sa = stats(kernel);
        const bool path_a = hit_has(path);
        if (!run_idx(cb, ob)) {
            verdict(false, true, which + ": the op ran (arm B)");
            return;
        }
        const stats_t sb = stats(kernel);
        printf("%s: stats A fb_rows %ld cand_ovf %ld pa_ovf %ld, B fb_rows %ld cand_ovf %ld pa_ovf %ld\n", which.c_str(), sa.fb, sa.ovf, sa.pa, sb.fb, sb.ovf, sb.pa);
        verdict(path_a && hit_has(path) && sa.split_kernel && sb.split_kernel, true, which + ": both arms took the indexer with " + path + " kernel=" + kernel);
        // the witness of the crossing (the kernels' own counters): A shows none of it, B shows it for each of the 16 rows
        if (which == "S4") {
            verdict(sa.fb == 0 && sb.fb == T, true, which + ": the exact fallback takes no row in A and every row in B (fb_rows)");
        } else if (which == "S5a") {
            verdict(sa.fb == 0 && sb.fb == 0 && sa.ovf == 0 && sb.ovf == T, true, which + ": no fallback; capture overflow (rescan) in no row of A, in every row of B (cand_ovf)");
        } else {
            verdict(sa.fb == 0 && sb.fb == 0 && sa.pa == 0 && sb.pa == T, true, which + ": no fallback; refine2 hands no row of A and every row of B to the streaming refine (pa_ovf)");
        }
        judge_picks(which, oa, ob, rows, std::vector<bool>(rows.size(), true), sens);
        return;
    }
    // S6: pools 0..31 rank first for rows 0..14 (their wave: pools 0..31 x tokens 0..15); row 15's Q puts its scores there above 65504 in B
    for (int64_t p = 0; p < 32; p++) {
        float * kp = pooled(ca, p);
        for (int64_t d = 0; d < D; d++) kp[d] = 8.0f;
    }
    for (int64_t t = 0; t < 15; t++) {
        for (int64_t i = 0; i < D * N_HEAD; i++) ca.q[size_t(t) * D * N_HEAD + i] = std::fabs(ca.q[size_t(t) * D * N_HEAD + i]) * 0.5f + 0.5f;
    }
    idx_case cb = ca;
    for (int64_t i = 0; i < D * N_HEAD; i++) cb.q[size_t(15) * D * N_HEAD + i] = 1000.0f;
    for (int r = 0; r < 48; r++) if (r != 15) rows.push_back(r);
    // mirror of the ballot of the wave (pools 0..31, tokens 0..15): A no score near 65504, B every score of token 15 far above it
    double a_max = 0.0, b15_min = INFINITY;
    for (int64_t p = 0; p < 32; p++) {
        for (int64_t t = 0; t < 16; t++) a_max = std::max(a_max, std::fabs(host_score(ca, t, p)));
        b15_min = std::min(b15_min, host_score(cb, 15, p));
    }
    printf("S6: mirror of the wave pools 0..31 x tokens 0..15: A largest |score| %.1f, B smallest score of token 15 %.1f\n", a_max, b15_min);
    verdict(a_max < 32768.0 && b15_min > 131008.0, true, "S6: the wave takes the short epilogue in A and the cert_v2 epilogue in B (mirror)");
    verdict(idx_half_max(ca) <= 65504.0f, true, "S6: no key beyond the F16 range");
    std::vector<int32_t> oa, ob;
    if (!run_idx(ca, oa)) {
        verdict(false, true, "S6: the op ran (arm A)");
        return;
    }
    const stats_t sa = stats(kernel);
    const bool path_a = hit_has(path);
    if (!run_idx(cb, ob)) {
        verdict(false, true, "S6: the op ran (arm B)");
        return;
    }
    const stats_t sb = stats(kernel);
    printf("S6: stats A fb_rows %ld, B fb_rows %ld\n", sa.fb, sb.fb);
    verdict(path_a && hit_has(path), true, "S6: both arms took the indexer with " + path);
    // no exact fallback restores a protected row. fb_rows counts each row that reaches the refine with a fallback flag once. Row 15 is
    // such a row in B for certain: its own scores on pools 0..31, which it sees, are above 65504 (the mirror above), and the cert_v2
    // epilogue flags every token with such a score. So fb_rows = 1 in B is row 15 and none of rows 0..14 (in the sensitivity build the
    // even-pool loss of each protected row in B below shows the same per row: a fallback row would get its even pools back)
    verdict(sa.fb == 0 && sb.fb == 1, true, "S6: the exact fallback takes no row in A and exactly one in B, which is row 15 (fb_rows)");
    // an even pool of the changed wave among the picks of each protected row: clean build - in both arms (the member the sensitivity takes
    // away); sensitivity build - in arm A (its wave on the short epilogue, no change) and in NO pick of arm B (the wave on the cert_v2
    // epilogue loses every even pool, and no fallback brings one back)
    int n_even_ok = 0;
    for (int r = 0; r < 15; r++) {
        bool has_a = false, has_b = false;
        for (int i = 0; i < K_TOP; i++) {
            const int32_t ia = oa[size_t(r) * K_TOP + i], ib = ob[size_t(r) * K_TOP + i];
            has_a = has_a || (ia >= 0 && ia < 32 && ia % 2 == 0);
            has_b = has_b || (ib >= 0 && ib < 32 && ib % 2 == 0);
        }
        n_even_ok += sens ? (has_a && !has_b) : (has_a && has_b);
    }
    verdict(n_even_ok == 15, true, std::string("S6: each of rows 0..14 picks an even pool of the changed wave ") +
            (sens ? "in arm A and none in arm B" : "in both arms") + " (" + std::to_string(n_even_ok) + " of 15)");
    std::vector<bool> want;
    for (int r : rows) want.push_back(r < 15);
    judge_picks("S6", oa, ob, rows, want, sens);
}

int main(int argc, char ** argv) {
    if (argc < 4 || strcmp(argv[2], "--case") != 0) {
        fprintf(stderr, "usage: %s ABS_LIBDIR --case S1|S3|S4|S5a|S5b|S6 [--sens]\n", argv[0]);
        return 2;
    }
    const std::string which = argv[3];
    const bool sens = argc > 4 && strcmp(argv[4], "--sens") == 0;
    const char * env = getenv("TA10_SENS");
    // the sensitivity build acts on TA10_SENS only: the clean run must not set it, the sensitivity run sets the case's name
    if (sens ? (env == nullptr || which != env) : env != nullptr) {
        printf("INVALID TA10_SENS=%s with --case %s%s\n", env ? env : "(unset)", which.c_str(), sens ? " --sens" : "");
        return 2;
    }
    // no HIP graphs in this process: the stats readback of the indexer (a witness of the cases) does not run under a capture, and the
    // sensitivity build sets its case in the device code before the first launch
    setenv("GGML_CUDA_DISABLE_GRAPHS", "1", 1);
    ggml_log_set(log_cb, nullptr);
    ggml_backend_load_all_from_path(argv[1]);
    ggml_backend_dev_t dev = ggml_backend_dev_by_name("ROCm0");
    g_rocm = dev ? ggml_backend_dev_init(dev, nullptr) : nullptr;
    if (!g_rocm) {
        printf("INVALID no ROCm0 backend in %s\n", argv[1]);
        return 2;
    }
    printf("hip-qwen4-ta10 case %s, %s build\n", which.c_str(), sens ? "sensitivity" : "clean");
    if (which == "S1") {
        case_s1(sens);
    } else if (which == "S3") {
        case_s3(sens);
    } else if (which == "S4" || which == "S5a" || which == "S5b" || which == "S6") {
        case_idx(which, sens);
    } else {
        printf("INVALID unknown case %s\n", which.c_str());
        return 2;
    }
    // the build: a clean build never sets a case; the sensitivity build set the case of this process in the unit(s) of its op
    static const char * const sens_names[] = { "S1", "S3", "S4", "S5a", "S5b", "S6" };
    const std::string want_line = "TA10_SENS case " + std::to_string(std::find_if(std::begin(sens_names), std::end(sens_names),
            [&](const char * n) { return which == n; }) - std::begin(sens_names) + 1) + " in this unit";
    int n_want_line = 0;
    for (const auto & l : g_sens) {
        n_want_line += l.find(want_line) != std::string::npos;
    }
    verdict(sens ? n_want_line > 0 && n_want_line == (int) g_sens.size() : g_sens.empty(), true,
            std::string(sens ? "the sensitivity build set case " : "a clean build (no TA10_SENS line)") + (sens ? which : "") +
            " (" + std::to_string(g_sens.size()) + " TA10_SENS lines)");
    printf("graphs computed wholly on ROCm0: %d\n", g_n_graph_rocm);
    ggml_backend_free(g_rocm);
    printf("hip-qwen4-ta10 %s: %d checks, %d FAIL, %d INVALID\n", which.c_str(), g_n_check, g_n_fail, g_n_invalid);
    return g_n_fail > 0 ? 1 : g_n_invalid > 0 ? 2 : 0;
}
