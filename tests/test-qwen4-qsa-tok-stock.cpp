// The selection of class F with the stock selector, on the CPU: a SCORED qwen4exp ubatch of T >= 8
// below the shape of the fused top-k indexer selects with ggml_lightning_indexer on the F16 pool mask and ggml_top_k, and qwen4.qsa_tok
// gets the pool range {p0, nv} of each token as an own input (LLAMA_QSA_TOK_RANGE_OWN, src/llama-qsa-tok-reserve.h). The builders of
// the HIP backend take a pick only in [lo, hi) of qwen4_qsa_tok_visible (ggml-cuda/qwen4-qsa-tok-limits.h, the function their kernels
// call), keep each pool once and judge no score; a pick that is neither -1 nor a pool of the table (qwen4_qsa_tok_pick_out, the same
// header) is never read and sets RANGE. The host model here is that rule with the end faults of a token that the picks decide (RANGE,
// SHORT, DUP of ggml-cuda/qwen4-qsa-tok.cuh); members and tails are not part of it (test-qwen4-kpool-mode, hip-qsa-tok).
//   cases:  three shapes - 60 pools padded to 64 with n_top 8 and the band of 1983 pools padded to 1984 with n_top 512, both with the
//           own pools of every token from p0 > 0, and the band again from p0 = 0 - nv = 0, 1, k - 1, k, k + 1, two between and every
//           own pool; padded pools with zero keys. p0 = 0 is the layout of class F: a class-F ubatch has one sequence (else
//           LLAMA_QSA_TOK_MISS_MULTI) and the pool table holds only the pools of the ubatch's sequences, so its own pools start at 0.
//           The pools before p0 > 0 (finite keys) show that the builders read p0; to a builder they are pools of the table that the
//           token does not see, like its masked own pools (it cannot tell them apart and class F never has them). Most own keys are
//           zero, so many visible pools score exactly +0 and the cut of a token with nv > k falls among equal scores. Every shape
//           takes the stock selector (T >= 8, not the top-k shape) with the own range by the probe's rule.
//   checks: per token, every masked pool scores exactly -inf; the list has exactly min(nv, k) distinct valid picks, each a
//           visible own pool, and is the top min(nv, k) visible pools by score descending, then pool ascending; the other
//           k - min(nv, k) picks are legal fill (masked pools of the table: the fill of the stock TOP_K) and no fault; nv = 0
//           gives an empty list.
//   poison: for each token, every pool it does not see (before p0, own after p0 + nv, padded) with keys of +Inf, NaN, -Inf and 65504:
//           the list of the token and the scores of its visible pools equal the clean run bit for bit (the invisible poison control).
//   picks:  crafted picks (no graph), legal fill against impossible ids: masked pools of the table (the stock TOP_K's fill) and -1
//           (qwen4.qsa_indexer_topk's fill) are fill and no fault; n_pool, n_pool + 1, 1000, -2, INT32_MIN and INT32_MAX - ids no
//           selector writes - are each a RANGE fault with the valid list unchanged (not read); in place of a valid pick RANGE and SHORT;
//           a valid pick replaced by fill is SHORT, a pick twice DUP, a range past the table RANGE; nv = 0 is no fault with legal fill
//           and RANGE with an id past the table.
//   twins:  the list without the range (every pick in the table) and the list with the range one pool late must be judged wrong for
//           every token with nv < k (nv >= 1 for the late one): the checks see a masked pool taken and a visible pool lost.
// Prints PASS / FAIL per check and the totals; rc 1 on a failed check.
#include "llama-qsa-tok-reserve.h"

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cuda/qwen4-qsa-tok-limits.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

int n_fail = 0;
int n_pass = 0;

void check(bool ok, const std::string & what, const std::string & detail = "") {
    std::printf("%s %s%s%s\n", ok ? "PASS" : "FAIL", what.c_str(), detail.empty() ? "" : " | ", detail.c_str());
    (ok ? n_pass : n_fail)++;
}

// the end faults of a token that its picks decide (ggml-cuda/qwen4-qsa-tok.cuh)
constexpr int FAULT_RANGE = 1;
constexpr int FAULT_SHORT = 2;
constexpr int FAULT_DUP   = 4;

constexpr int64_t D = 128; // the indexer head size of Qwen4
constexpr int64_t H = 4;

uint32_t bits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, sizeof(u));
    return u;
}

// the list of one token as the builders make it from its picks: the distinct picks in [lo, hi) of qwen4_qsa_tok_visible in pool
// order, the fill (every other slot) counted, and the faults
struct built {
    std::vector<int32_t> list;
    int fault  = 0;
    int n_fill = 0;
};

built build(const int32_t * picks, int k, int p0, int nv, int n_pool) {
    built b;
    int lo = 0;
    int hi = 0;
    const bool rbad = qwen4_qsa_tok_visible(p0, nv, n_pool, lo, hi);
    std::vector<int32_t> val;
    for (int j = 0; j < k; ++j) {
        const int p = picks[j];
        if (p >= lo && p < hi) {
            val.push_back(p);
        } else {
            b.n_fill++;
        }
        b.fault |= qwen4_qsa_tok_pick_out(p, n_pool) ? FAULT_RANGE : 0;
    }
    std::sort(val.begin(), val.end());
    b.list = val;
    b.list.erase(std::unique(b.list.begin(), b.list.end()), b.list.end());
    const int n_val  = (int) val.size();
    const int n_dist = (int) b.list.size();
    b.fault |= rbad ? FAULT_RANGE : 0;
    b.fault |= n_dist < std::min(std::max(nv, 0), k) ? FAULT_SHORT : 0;
    b.fault |= n_val != n_dist ? FAULT_DUP : 0;
    return b;
}

// the list without the range (twin): every distinct pick in the table
built build_no_range(const int32_t * picks, int k, int n_pool) {
    built b;
    for (int j = 0; j < k; ++j) {
        if (picks[j] >= 0 && picks[j] < n_pool) {
            b.list.push_back(picks[j]);
        }
    }
    std::sort(b.list.begin(), b.list.end());
    b.list.erase(std::unique(b.list.begin(), b.list.end()), b.list.end());
    return b;
}

struct shape {
    const char * name;
    int n_real;   // pools with cells
    int k;        // n_top
    int p0;       // the first own pool of the tokens
    std::vector<int> nvs; // one token each
};

struct sel_out {
    std::vector<float>   score; // [n_pool, T]
    std::vector<int32_t> top;   // [k, T]
};

// the stock selector on the CPU: ggml_lightning_indexer (head weights 1/sqrt(D)) on the F16 pool mask, then ggml_top_k
bool run_sel(ggml_backend_t be, int64_t n_pool, int64_t T, int64_t k, const std::vector<float> & q, const std::vector<ggml_fp16_t> & keys,
        const std::vector<ggml_fp16_t> & mask, sel_out & out) {
    ggml_init_params ip = { ggml_tensor_overhead() * 8 + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * tq = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, D, H, T, 1);
    ggml_tensor * tk = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, D, 1, n_pool, 1);
    ggml_tensor * tw = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, H, T, 1, 1);
    ggml_tensor * tm = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, n_pool, T, 1, 1);
    ggml_tensor * ts = ggml_lightning_indexer(ctx, tq, tk, tw, tm);
    ggml_tensor * tt = ggml_top_k(ctx, ts, k);
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, tt);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
    if (buf == nullptr) {
        ggml_free(ctx);
        return false;
    }
    const std::vector<float> w(H * T, 1.0f / std::sqrt((float) D));
    ggml_backend_tensor_set(tq, q.data(), 0, ggml_nbytes(tq));
    ggml_backend_tensor_set(tk, keys.data(), 0, ggml_nbytes(tk));
    ggml_backend_tensor_set(tw, w.data(), 0, ggml_nbytes(tw));
    ggml_backend_tensor_set(tm, mask.data(), 0, ggml_nbytes(tm));
    const bool ok = ggml_backend_graph_compute(be, gf) == GGML_STATUS_SUCCESS;
    if (ok) {
        out.score.resize(n_pool * T);
        out.top.resize(k * T);
        ggml_backend_tensor_get(ts, out.score.data(), 0, ggml_nbytes(ts));
        ggml_backend_tensor_get(tt, out.top.data(), 0, ggml_nbytes(tt));
    }
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return ok;
}

// the validation of the list of token t: no fault, min(nv, k) distinct visible own pools, the top ones by (score desc, pool asc)
std::string judge(const built & b, const float * score, int p0, int nv, int k) {
    if (b.fault != 0) {
        return "fault " + std::to_string(b.fault);
    }
    const int want_n = std::min(nv, k);
    if ((int) b.list.size() != want_n) {
        return std::to_string(b.list.size()) + " distinct valid picks, want " + std::to_string(want_n);
    }
    for (int32_t p : b.list) {
        if (p < p0 || p >= p0 + nv) {
            return "pick " + std::to_string(p) + " is no visible own pool";
        }
    }
    std::vector<int32_t> vis(nv);
    for (int i = 0; i < nv; ++i) {
        vis[i] = p0 + i;
    }
    std::stable_sort(vis.begin(), vis.end(), [&](int32_t a, int32_t c) { return score[a] > score[c]; });
    std::vector<int32_t> want(vis.begin(), vis.begin() + want_n);
    std::sort(want.begin(), want.end());
    if (want != b.list) {
        return "the picks are not the top " + std::to_string(want_n) + " by score, then pool";
    }
    return "";
}

void run_shape(ggml_backend_t be, const shape & sh) {
    const int n_pool = (int) llama_kpool_pad((uint32_t) sh.n_real);
    const int T      = (int) sh.nvs.size();
    const int k      = sh.k;
    const std::string nm = sh.name;

    // the shape is the stock selector's, and the probe's rule gives it the own range
    check(T >= ggml_qwen4_qsa_vec_max_t && !llama_qsa_sel_topk_shape(T, n_pool, k) &&
          llama_qsa_tok_range_of(false, false, true) == LLAMA_QSA_TOK_RANGE_OWN, nm + " stock-shape",
          "T " + std::to_string(T) + " pools " + std::to_string(n_pool) + " n_top " + std::to_string(k));

    std::mt19937 rng(1234 + n_pool);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<float> q(D * H * T);
    for (float & x : q) {
        x = dist(rng);
    }
    // keys: the pools before p0 random, own pools zero except every fourth (score exactly +0 there), padded pools zero
    std::vector<float> k32(D * n_pool, 0.0f);
    for (int p = 0; p < sh.n_real; ++p) {
        if (p < sh.p0 || p % 4 == 1) {
            for (int64_t i = 0; i < D; ++i) {
                k32[p * D + i] = dist(rng);
            }
        }
    }
    std::vector<ggml_fp16_t> keys(D * n_pool);
    for (size_t i = 0; i < k32.size(); ++i) {
        keys[i] = ggml_fp32_to_fp16(k32[i]);
    }
    std::vector<ggml_fp16_t> mask(n_pool * T);
    for (int t = 0; t < T; ++t) {
        for (int p = 0; p < n_pool; ++p) {
            const bool vis = p >= sh.p0 && p < sh.p0 + sh.nvs[t];
            mask[t * n_pool + p] = ggml_fp32_to_fp16(vis ? 0.0f : -INFINITY);
        }
    }

    sel_out clean;
    if (!run_sel(be, n_pool, T, k, q, keys, mask, clean)) {
        check(false, nm + " run", "the CPU graph did not run");
        return;
    }

    int n_ninf_bad = 0;
    int n_fill_total = 0;
    int n_tie_cut = 0;
    std::vector<built> lists(T);
    for (int t = 0; t < T; ++t) {
        const int nv = sh.nvs[t];
        const float * srow = clean.score.data() + (size_t) t * n_pool;
        for (int p = 0; p < n_pool; ++p) {
            const bool vis = p >= sh.p0 && p < sh.p0 + nv;
            n_ninf_bad += !vis && bits(srow[p]) != bits(-INFINITY);
        }
        lists[t] = build(clean.top.data() + (size_t) t * k, k, sh.p0, nv, n_pool);
        const std::string why = judge(lists[t], srow, sh.p0, nv, k);
        check(why.empty() && lists[t].n_fill == k - std::min(nv, k), nm + " list nv=" + std::to_string(nv),
              why.empty() ? std::to_string(lists[t].list.size()) + " valid, " + std::to_string(lists[t].n_fill) + " fill" : why);
        n_fill_total += lists[t].n_fill;
        // the cut among equal scores: the k-th and the (k+1)-th visible score are equal
        if (nv > k) {
            std::vector<float> v(srow + sh.p0, srow + sh.p0 + nv);
            std::sort(v.begin(), v.end(), std::greater<float>());
            n_tie_cut += v[k - 1] == v[k];
        }
    }
    check(n_ninf_bad == 0, nm + " masked-ninf", std::to_string(n_ninf_bad) + " masked scores that are not exactly -inf");
    check(n_tie_cut > 0, nm + " tie-at-cut", std::to_string(n_tie_cut) + " tokens with nv > k cut among equal scores");
    std::printf("%s: legal fill %d picks (information)\n", nm.c_str(), n_fill_total);

    // poison: per token, every pool it does not see
    const float poison[] = { INFINITY, NAN, -INFINITY, 65504.0f };
    const char * pname[] = { "+inf", "nan", "-inf", "65504" };
    for (int ip = 0; ip < 4; ++ip) {
        int n_bad = 0;
        std::string first;
        for (int t = 0; t < T; ++t) {
            const int nv = sh.nvs[t];
            std::vector<ggml_fp16_t> pk = keys;
            const ggml_fp16_t hv = ggml_fp32_to_fp16(poison[ip]);
            for (int p = 0; p < n_pool; ++p) {
                if (p >= sh.p0 && p < sh.p0 + nv) {
                    continue;
                }
                for (int64_t i = 0; i < D; ++i) {
                    pk[p * D + i] = hv;
                }
            }
            sel_out po;
            if (!run_sel(be, n_pool, T, k, q, pk, mask, po)) {
                n_bad++;
                continue;
            }
            const built b = build(po.top.data() + (size_t) t * k, k, sh.p0, nv, n_pool);
            bool same = b.list == lists[t].list && b.fault == lists[t].fault;
            for (int p = sh.p0; p < sh.p0 + nv; ++p) {
                same = same && bits(po.score[(size_t) t * n_pool + p]) == bits(clean.score[(size_t) t * n_pool + p]);
            }
            if (!same && n_bad++ == 0) {
                first = "nv " + std::to_string(nv);
            }
        }
        check(n_bad == 0, nm + " poison " + pname[ip], std::to_string(n_bad) + " tokens changed" + (first.empty() ? "" : ", first " + first));
    }

    // twins: without the range, and with the range one pool late
    int n_twin = 0;
    int n_twin_seen = 0;
    for (int t = 0; t < T; ++t) {
        const int nv = sh.nvs[t];
        if (nv >= k) {
            continue;
        }
        const float * srow = clean.score.data() + (size_t) t * n_pool;
        const int32_t * picks = clean.top.data() + (size_t) t * k;
        n_twin++;
        n_twin_seen += !judge(build_no_range(picks, k, n_pool), srow, sh.p0, nv, k).empty();
        if (nv >= 1) {
            n_twin++;
            n_twin_seen += !judge(build(picks, k, sh.p0 + 1, nv, n_pool), srow, sh.p0, nv, k).empty();
        }
    }
    check(n_twin > 0 && n_twin_seen == n_twin, nm + " twins", std::to_string(n_twin_seen) + " of " + std::to_string(n_twin) + " wrong lists seen");
}

void check_picks() {
    const int n_pool = 64;
    const int k      = 8;
    const std::vector<int32_t> own = { 5, 6, 7 };
    // p0 5, nv 3: own visible pools 5, 6, 7; legal fill: masked pools of the table (the stock TOP_K's) and -1 (qwen4.qsa_indexer_topk's)
    {
        const int32_t picks[] = { 7, 2, 5, 8, 0, 63, 6, 4 };
        const built b = build(picks, k, 5, 3, n_pool);
        check(b.fault == 0 && b.list == own && b.n_fill == 5, "picks-masked-fill",
              "masked pools of the table (2, 8, 0, 63, 4) are fill, no fault; fault " + std::to_string(b.fault));
    }
    {
        const int32_t picks[] = { 5, -1, 6, -1, 7, -1, -1, -1 };
        const built b = build(picks, k, 5, 3, n_pool);
        check(b.fault == 0 && b.list == own && b.n_fill == 5, "picks-indexer-fill", "-1 is fill, no fault; fault " + std::to_string(b.fault));
    }
    // ids no selector writes: each one a RANGE fault, the valid list unchanged (the id is not read)
    for (const int32_t bad : { (int32_t) n_pool, (int32_t) n_pool + 1, (int32_t) 1000, (int32_t) -2, (int32_t) INT32_MIN, (int32_t) INT32_MAX }) {
        const int32_t picks[] = { 7, bad, 5, 8, 0, 63, 6, 4 };
        const built b = build(picks, k, 5, 3, n_pool);
        check(b.fault == FAULT_RANGE && b.list == own && b.n_fill == 5, "picks-out " + std::to_string(bad),
              "an id outside the table among legal fill: fault " + std::to_string(b.fault) + ", " + std::to_string(b.list.size()) + " valid");
    }
    {
        const int32_t picks[] = { 5, 6, 1000, 0, 1, 2, 3, 4 };
        const built b = build(picks, k, 5, 3, n_pool);
        check(b.fault == (FAULT_RANGE | FAULT_SHORT) && b.list == std::vector<int32_t>{ 5, 6 }, "picks-out-short",
              "an id outside the table in place of a valid pick: fault " + std::to_string(b.fault));
    }
    {
        const int32_t picks[] = { 5, 6, 0, 1, 2, 3, 4, 8 };
        check(build(picks, k, 5, 3, n_pool).fault == FAULT_SHORT, "picks-short", "a valid pick replaced by masked fill");
    }
    {
        const int32_t picks[] = { 5, 6, 7, 6, 0, 1, 2, 3 };
        check(build(picks, k, 5, 3, n_pool).fault == FAULT_DUP, "picks-dup", "a pick twice");
    }
    {
        const int32_t picks[] = { 60, 61, 62, 63, -1, -1, -1, -1 };
        check((build(picks, k, 60, 8, n_pool).fault & FAULT_RANGE) != 0, "picks-range", "a range past the table");
    }
    {
        const int32_t picks[] = { 0, 1, 2, 3, 4, 63, -1, 8 };
        const built b = build(picks, k, 5, 0, n_pool);
        check(b.fault == 0 && b.list.empty() && b.n_fill == k, "picks-nv0", "nv 0: every pick is legal fill, no fault");
    }
    {
        const int32_t picks[] = { 0, 1, 2, 3, 4, 63, -1, 64 };
        const built b = build(picks, k, 5, 0, n_pool);
        check(b.fault == FAULT_RANGE && b.list.empty(), "picks-nv0-out", "nv 0 with an id past the table: RANGE");
    }
}

} // namespace

int main() {
    ggml_backend_load_all();
    ggml_backend_dev_t dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    ggml_backend_t be = dev != nullptr ? ggml_backend_dev_init(dev, nullptr) : nullptr;
    if (be == nullptr) {
        std::printf("FAIL no CPU backend\n");
        return 1;
    }

    run_shape(be, { "small", 60, 8, 5, { 0, 1, 7, 8, 9, 20, 40, 55 } });
    run_shape(be, { "band", 1983, 512, 3, { 0, 1, 511, 512, 513, 1000, 1979, 1980 } });
    run_shape(be, { "band-p0", 1983, 512, 0, { 0, 1, 511, 512, 513, 1000, 1982, 1983 } });
    check_picks();

    ggml_backend_free(be);
    std::printf("test-qwen4-qsa-tok-stock: %d checks, %d failed\n", n_pass + n_fail, n_fail);
    return n_fail == 0 ? 0 : 1;
}
