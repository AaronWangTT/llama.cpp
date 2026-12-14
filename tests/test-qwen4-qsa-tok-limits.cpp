// The limits of the own-list builders of qwen4-qsa-tok.cu and their selector (ggml-cuda/qwen4-qsa-tok-limits.h), on the CPU: the same
// functions as the launcher of the HIP builders uses, without a GPU.
//   - every limit at the limit and just past it, with the checks on and off: a memory limit (the LDS arrays, the block size, the int
//     sort key, the int arguments) refuses with both, a limit of a right list only with the checks; at a limit the shape is taken (or,
//     with the checks on, refused for the one named right-list reason of that shape);
//   - builder ids other than 0 and 1 (-1 too: the refusal has no selector) are refused;
//   - the selector: BM below 2048 pool cells where BM takes the shape, else v4, also for extents whose product would overflow;
//   - the integer bounds of the kernels at the largest shapes the memory limits take: the v4 block and its sort key, the BM bitmap,
//     the rounding of kv_max;
//   - the range read of the kernels: the offset of {p0, nv} of a token up to n_tok = INT_MAX, and the visible pool ids [lo, hi) of
//     any p0, nv (sums past the int range too): always inside [0, n_pool], equal to the range cut to the table;
//   - the picks no selector writes (qwen4_qsa_tok_pick_out, RANGE): every id but -1 and the pools of [0, n_pool), at the ends of the
//     table and of the int range, for tables of 0 to INT_MAX pools;
//   - the overlap test of the hook on the byte spans of its 10 parameters: an output that shares a byte with another parameter is
//     found, also the same tensor passed as two parameters, two outputs, and spans at the top of the address space; inputs may share.
//   - the forms of the per-token attention F (Om, Form S, the Y forms, the body forms, gf4n): every limit of qwen4_qsa_tok_f_refusal at
//     the limit and just past it, the limits of every form for each form id, ids outside [0, QWEN4_QSA_TOK_FORM_N); the list helpers:
//     the entries read are n_t cut to [0, n_pack], an entry is a cell only in [0, n_kv).
#include "ggml-cuda/qwen4-qsa-tok-limits.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <vector>

static int n_fail = 0;
static int n_pass = 0;

static void check(bool ok, const char * what, const char * detail = "") {
    printf("%s %s%s%s\n", ok ? "PASS" : "FAIL", what, detail[0] ? ": " : "", detail);
    (ok ? n_pass : n_fail)++;
}

static const char * name_of(const char * r) {
    return r ? r : "takes";
}

int main() {
    const int64_t IM = INT_MAX;
    const int V4 = QWEN4_QSA_TOK_BUILDER_V4, BM = QWEN4_QSA_TOK_BUILDER_BM;
    struct row {
        const char * name;
        int          b;
        bool         memory;     // refused also without the checks
        bool         counters;
        const char * at_checked; // the answer at the limit with the checks on (nullptr: taken)
        const char * reason;     // past the limit
        qwen4_qsa_tok_shape at, past;
    };
    std::vector<row> rows;
    for (int b : { V4, BM }) {
        const char * neg = "a negative extent";
        const char * big = "past INT_MAX";
        rows.push_back({ "n_tok < 0",   b, true, true, nullptr, neg, { 0, 100000, 1000, 4, 3, 512, 2304 }, { -1, 100000, 1000, 4, 3, 512, 2304 } });
        rows.push_back({ "n_kv < 0",    b, true, true, "n_kv < 1", neg, { 8, 0, 1000, 4, 3, 512, 2304 }, { 8, -1, 1000, 4, 3, 512, 2304 } });
        rows.push_back({ "n_pool < 0",  b, true, true, nullptr, neg, { 8, 100000, 0, 4, 3, 512, 2304 }, { 8, 100000, -1, 4, 3, 512, 2304 } });
        rows.push_back({ "kpool < 0",   b, true, true, "kpool out of [1, 4]", neg, { 8, 100000, 1000, 0, 3, 512, 2304 }, { 8, 100000, 1000, -1, 3, 512, 2304 } });
        rows.push_back({ "n_tail < 0",  b, true, true, nullptr, neg, { 8, 100000, 1000, 4, 0, 512, 2304 }, { 8, 100000, 1000, 4, -1, 512, 2304 } });
        rows.push_back({ "n_top < 0",   b, true, true, "n_top < 1", neg, { 8, 100000, 1000, 4, 3, 0, 2304 }, { 8, 100000, 1000, 4, 3, -1, 2304 } });
        rows.push_back({ "n_pack < 0",  b, true, true, "list capacity", neg, { 8, 100000, 1000, 4, 3, 512, 0 }, { 8, 100000, 1000, 4, 3, 512, -1 } });
        rows.push_back({ "n_tok int",   b, true, false, nullptr, big, { IM, 100000, 1000, 4, 3, 512, 2304 }, { IM + 1, 100000, 1000, 4, 3, 512, 2304 } });
        rows.push_back({ "n_kv int",    b, true, true, nullptr, big, { 8, IM, 1000, 4, 3, 512, 2304 }, { 8, IM + 1, 1000, 4, 3, 512, 2304 } });
        rows.push_back({ "kpool int",   b, true, true, "kpool out of [1, 4]", big, { 8, 100000, 1000, IM, 3, 512, 2304 }, { 8, 100000, 1000, IM + 1, 3, 512, 2304 } });
        rows.push_back({ "n_tail int",  b, true, true, "n_tail > 32", big, { 8, 100000, 1000, 4, IM, 512, 2304 }, { 8, 100000, 1000, 4, IM + 1, 512, 2304 } });
        rows.push_back({ "n_pack int",  b, true, false, nullptr, "n_pack > INT_MAX - 255", { 8, 100000, 1000, 4, 3, 512, IM - 255 }, { 8, 100000, 1000, 4, 3, 512, IM - 254 } });
        rows.push_back({ "kpool 1",     b, false, true, nullptr, "kpool out of [1, 4]", { 8, 100000, 1000, 1, 3, 512, 2304 }, { 8, 100000, 1000, 0, 3, 512, 2304 } });
        rows.push_back({ "kpool 4",     b, false, true, nullptr, "kpool out of [1, 4]", { 8, 100000, 1000, 4, 3, 512, 4096 }, { 8, 100000, 1000, 5, 3, 512, 4096 } });
        rows.push_back({ "n_tail 32",   b, false, true, nullptr, "n_tail > 32", { 8, 100000, 1000, 4, 32, 512, 2304 }, { 8, 100000, 1000, 4, 33, 512, 2304 } });
        rows.push_back({ "n_top 1",     b, false, true, nullptr, "n_top < 1", { 8, 100000, 1000, 4, 3, 1, 2304 }, { 8, 100000, 1000, 4, 3, 0, 2304 } });
        rows.push_back({ "n_kv 1",      b, false, true, nullptr, "n_kv < 1", { 8, 1, 1000, 4, 3, 512, 2304 }, { 8, 0, 1000, 4, 3, 512, 2304 } });
        rows.push_back({ "capacity",    b, false, true, nullptr, "list capacity", { 8, 100000, 1000, 4, 3, 512, 2051 }, { 8, 100000, 1000, 4, 3, 512, 2050 } });
        rows.push_back({ "counters",    b, false, true, nullptr, "int32 counters", { 2, 100000, 1000, 4, 3, 512, (1 << 30) - 1 }, { 2, 100000, 1000, 4, 3, 512, 1 << 30 } });
    }
    rows.push_back({ "v4 n_top 1024", V4, true, true, nullptr, "n_top > 1024 (builder v4", { 8, 100000, 1000, 4, 3, 1024, 4352 }, { 8, 100000, 1000, 4, 3, 1025, 4352 } });
    rows.push_back({ "v4 sort key",   V4, true, true, nullptr, "n_pool >= 2^21", { 8, 100000, (1 << 21) - 1, 4, 3, 512, 2304 }, { 8, 100000, 1 << 21, 4, 3, 512, 2304 } });
    rows.push_back({ "BM bitmap",     BM, true, true, nullptr, "n_pool > 262144", { 8, 100000, 262144, 4, 3, 512, 2304 }, { 8, 100000, 262145, 4, 3, 512, 2304 } });
    rows.push_back({ "BM n_top 1024", BM, false, true, nullptr, "n_top > 1024 (builder BM", { 8, 100000, 1000, 4, 3, 1024, 4352 }, { 8, 100000, 1000, 4, 3, 1025, 4352 } });
    rows.push_back({ "BM n_top int",  BM, true, true, "n_top > 1024 (builder BM", "past INT_MAX", { 8, 100000, 1000, 4, 3, IM, 2304 }, { 8, 100000, 1000, 4, 3, IM + 1, 2304 } });
    for (const row & r : rows) {
        const char * at_f   = qwen4_qsa_tok_build_refusal(r.at, r.b, false, r.counters);
        const char * at_t   = qwen4_qsa_tok_build_refusal(r.at, r.b, true, r.counters);
        const char * past_t = qwen4_qsa_tok_build_refusal(r.past, r.b, true, r.counters);
        const char * past_f = qwen4_qsa_tok_build_refusal(r.past, r.b, false, r.counters);
        const bool ok_at   = at_f == nullptr && (r.at_checked ? at_t && strstr(at_t, r.at_checked) : at_t == nullptr);
        const bool ok_past = past_t && strstr(past_t, r.reason) && (r.memory ? past_f && strstr(past_f, r.reason) : past_f == nullptr);
        char d[512];
        snprintf(d, sizeof(d), "at %s / %s, past %s / %s (checks on / off)", name_of(at_t), name_of(at_f), name_of(past_t), name_of(past_f));
        char w[128];
        snprintf(w, sizeof(w), "%s %s limit (%s)", r.b == V4 ? "v4" : "BM", r.name, r.memory ? "memory" : "right list");
        check(ok_at && ok_past, w, d);
    }
    {
        const qwen4_qsa_tok_shape s = { 2, 100000, 1000, 4, 3, 512, 1 << 30 };
        check(qwen4_qsa_tok_build_refusal(s, V4, true, false) == nullptr, "no counters, no counter range");
    }

    // builder ids: only 0 and 1
    for (int b : { -1, -2, 2, 3, INT_MIN, INT_MAX }) {
        const qwen4_qsa_tok_shape s = { 8, 100000, 1000, 4, 3, 512, 2304 };
        const char * t = qwen4_qsa_tok_build_refusal(s, b, true, true);
        const char * f = qwen4_qsa_tok_build_refusal(s, b, false, false);
        char w[64];
        snprintf(w, sizeof(w), "builder id %d refused", b);
        check(t && f && !strcmp(t, "unknown builder") && !strcmp(f, "unknown builder"), w);
    }

    // the selector: BM below 2048 cells where BM takes the shape (n_tok 4, n_top 64, n_tail 3, n_pack 512), else v4
    struct sel { int64_t n_pool, kpool, n_top; int want; };
    const sel sels[] = { { 511, 4, 64, BM }, { 512, 4, 64, V4 }, { 2047, 1, 64, BM }, { 2048, 1, 64, V4 }, { 64, 4, 64, BM },
                         { 100, 4, 1025, V4 },  // BM refuses (picks), v4 takes nothing either: the selector still answers v4
                         { 100, 5, 64, V4 },    // kpool 5: BM refuses
                         { INT64_MAX/2, 4, 64, V4 }, { 4, INT64_MAX/2, 64, V4 }, { INT64_MAX, INT64_MAX, 64, V4 } };
    for (const sel & c : sels) {
        const qwen4_qsa_tok_shape s = { 4, 100000, c.n_pool, c.kpool, 3, c.n_top, 4352 };
        const int got = qwen4_qsa_tok_build_choose(s);
        char w[160];
        snprintf(w, sizeof(w), "selector n_pool %lld kpool %lld n_top %lld: %s (want %s)", (long long) c.n_pool, (long long) c.kpool,
                 (long long) c.n_top, got == BM ? "BM" : "v4", c.want == BM ? "BM" : "v4");
        check(got == c.want, w);
    }

    // the integer bounds of the kernels at the largest shapes the memory limits take (with the checks off)
    {
        const qwen4_qsa_tok_shape v4 = { IM, IM, (1 << 21) - 1, IM, IM, QWEN4_QSA_TOK_V4_MAX_TOP, IM - 255 };
        const qwen4_qsa_tok_shape bm = { IM, IM, int64_t(32)*QWEN4_QSA_TOK_BM_WORDS, IM, IM, IM, IM - 255 };
        check(qwen4_qsa_tok_build_refusal(v4, V4, false, true) == nullptr && qwen4_qsa_tok_build_refusal(bm, BM, false, true) == nullptr,
              "the largest shapes are taken without the checks");
        int64_t nt = 32;
        while (nt < v4.n_top) {
            nt <<= 1;
        }
        check(nt <= 1024, "v4: block next_pow2(max(n_top, 32)) <= 1024 threads (keys, keys2, memc are 1024 long)");
        check(((v4.n_pool - 1) << 10 | (QWEN4_QSA_TOK_V4_MAX_TOP - 1)) <= IM, "v4: sort key (pool id << 10 | slot) fits an int");
        check((bm.n_pool + 31)/32 <= QWEN4_QSA_TOK_BM_WORDS, "BM: bitmap words (n_pool + 31) / 32 <= 8192");
        check(v4.n_pack + 255 <= IM && bm.n_pack + 255 <= IM, "kv_max: n_pack + 255 fits an int");
        const qwen4_qsa_tok_shape over = { IM, IM, (1 << 21) - 1, IM, IM, 1025, IM - 255 };
        check(qwen4_qsa_tok_build_refusal(over, V4, false, false) != nullptr, "v4: one pick more is refused without the checks");
    }

    // the range read of the kernels: the offset of {p0, nv} of token t, up to the largest n_tok the memory limits take
    {
        int bad = 0, n = 0;
        for (const int64_t n_tok : { int64_t(1), int64_t(2), int64_t(1) << 30, (int64_t(1) << 30) + 1, IM - 1, IM }) {
            for (const int64_t t : { int64_t(0), n_tok/2, n_tok - 1 }) {
                const int64_t off = qwen4_qsa_tok_range_offset((int) t);
                bad += off != t + t || off < 0 || off + 1 > 2*n_tok - 1;
                ++n;
            }
        }
        char d[160];
        snprintf(d, sizeof(d), "%d of %d wrong (n_tok 1 to INT_MAX; t = 0, n_tok / 2, n_tok - 1); offset of t = 2^30: %lld", bad, n,
                 (long long) qwen4_qsa_tok_range_offset(1 << 30));
        check(bad == 0 && qwen4_qsa_tok_range_offset(1 << 30) > IM, "range offset: 2 t exact, 2 t + 1 inside [2, n_tok]", d);
    }
    // the visible pool ids [lo, hi) of a range {p0, nv}: the range cut to [0, n_pool) for any p0, nv, never outside [0, n_pool]; RANGE
    // when the range is not in the table. Reference: int64 arithmetic without clamps.
    {
        int64_t n = 0, bad = 0, n_mem = 0, bad_mem = 0, n_fault = 0, n_empty = 0;
        char first[200] = "";
        const auto one = [&](int64_t p0, int64_t nv, int64_t np, const std::vector<int64_t> & ps) {
            int lo = INT_MIN;
            int hi = INT_MIN;
            const bool f = qwen4_qsa_tok_visible((int) p0, (int) nv, (int) np, lo, hi);
            const int64_t L = std::max<int64_t>(p0, 0), H = std::min<int64_t>(p0 + nv, np);
            const int64_t want_n = H > L ? H - L : 0;
            const bool want_f = p0 < 0 || nv < 0 || p0 + nv > np;
            bool ok = 0 <= lo && lo <= hi && hi <= np && hi - lo == want_n && (want_n == 0 || (lo == L && hi == H)) && f == want_f;
            ++n;
            n_fault += f;
            n_empty += want_n == 0;
            for (const int64_t p : ps) {
                ++n_mem;
                if ((p >= lo && p < hi) != (p >= p0 && p < p0 + nv && p >= 0 && p < np)) {
                    ++bad_mem;
                    ok = false;
                }
            }
            if (!ok && bad++ == 0) {
                snprintf(first, sizeof(first), "first: p0 %lld nv %lld n_pool %lld -> [%d, %d) fault %d", (long long) p0, (long long) nv,
                         (long long) np, lo, hi, (int) f);
            }
        };
        // every p0, nv and pool id in a small window around small tables
        for (int64_t np = 0; np <= 5; ++np) {
            for (int64_t p0 = -7; p0 <= 8; ++p0) {
                for (int64_t nv = -7; nv <= 8; ++nv) {
                    std::vector<int64_t> ps;
                    for (int64_t p = -9; p <= 10; ++p) {
                        ps.push_back(p);
                    }
                    one(p0, nv, np, ps);
                }
            }
        }
        // the int bounds: sums below INT_MIN and above INT_MAX, the table ends, the largest tables the memory limits take
        const int64_t IMN = INT_MIN;
        for (const int64_t np : { int64_t(0), int64_t(1), int64_t(1000), int64_t(32)*QWEN4_QSA_TOK_BM_WORDS, (int64_t(1) << 21) - 1, IM }) {
            const std::vector<int64_t> vals = { IMN, IMN + 1, -(int64_t(1) << 30), -np - 1, -np, -1, 0, 1, np - 1, np, np + 1,
                                                int64_t(1) << 30, IM - 1, IM };
            for (const int64_t p0 : vals) {
                for (const int64_t nv : vals) {
                    if (p0 < IMN || p0 > IM || nv < IMN || nv > IM) {
                        continue;
                    }
                    std::vector<int64_t> ps = { IMN, -1, 0, 1, np - 1, np, IM, p0 - 1, p0, p0 + nv - 1, p0 + nv };
                    ps.erase(std::remove_if(ps.begin(), ps.end(), [](int64_t p) { return p < INT_MIN || p > INT_MAX; }), ps.end());
                    one(p0, nv, np, ps);
                }
            }
        }
        char d[400];
        snprintf(d, sizeof(d), "%lld of %lld ranges wrong (%lld empty, %lld with RANGE), %lld of %lld pool ids with the wrong membership%s%s",
                 (long long) bad, (long long) n, (long long) n_empty, (long long) n_fault, (long long) bad_mem, (long long) n_mem,
                 first[0] ? "; " : "", first);
        check(bad == 0 && n > 0 && n_mem > 0 && n_empty > 0 && n_fault > 0, "visible range [lo, hi) inside [0, n_pool] and == the range cut to the table", d);
        struct pin { int p0, nv, n_pool, lo, hi; bool f; const char * what; };
        const pin pins[] = {
            { INT_MIN, -1, 1000, 0, 0, true, "p0 INT_MIN, nv -1 (sum below INT_MIN): empty, RANGE" },
            { INT_MAX, INT_MAX, 1000, 1000, 1000, true, "p0 INT_MAX, nv INT_MAX (sum above INT_MAX): empty, RANGE" },
            { -5, INT_MAX, 1000, 0, 1000, true, "p0 -5, nv INT_MAX: the whole table, RANGE" },
            { 990, 20, 1000, 990, 1000, true, "p0 990, nv 20 in a table of 1000: [990, 1000), RANGE" },
            { 10, 512, 1000, 10, 522, false, "p0 10, nv 512 in a table of 1000: [10, 522), no fault" },
        };
        for (const pin & c : pins) {
            int lo = -1;
            int hi = -1;
            const bool f = qwen4_qsa_tok_visible(c.p0, c.nv, c.n_pool, lo, hi);
            snprintf(d, sizeof(d), "[%d, %d) fault %d", lo, hi, (int) f);
            check(f == c.f && lo == c.lo && hi == c.hi, c.what, d);
        }
    }

    // the picks no selector writes: an id that is neither -1 (the fill of qwen4.qsa_indexer_topk) nor a pool of the table (the fill of
    // ggml_top_k is a masked pool of the table) is RANGE; reference: the definition in int64
    {
        const int64_t IMN = INT_MIN;
        int64_t n = 0, bad = 0, n_out = 0, n_in = 0;
        char first[160] = "";
        for (const int64_t np : { int64_t(0), int64_t(1), int64_t(64), int64_t(1984), int64_t(32)*QWEN4_QSA_TOK_BM_WORDS, (int64_t(1) << 21) - 1, IM }) {
            for (const int64_t p : { IMN, IMN + 1, -np - 1, int64_t(-3), int64_t(-2), int64_t(-1), int64_t(0), int64_t(1), np - 2, np - 1, np,
                                     np + 1, np + 7, int64_t(1000), IM - 1, IM }) {
                if (p < IMN || p > IM) {
                    continue;
                }
                const bool want = !(p == -1 || (p >= 0 && p < np));
                const bool got  = qwen4_qsa_tok_pick_out((int) p, (int) np);
                ++n;
                (want ? n_out : n_in)++;
                if (got != want && bad++ == 0) {
                    snprintf(first, sizeof(first), "first: pick %lld n_pool %lld -> %d", (long long) p, (long long) np, (int) got);
                }
            }
        }
        char d[300];
        snprintf(d, sizeof(d), "%lld of %lld wrong (%lld out of the table, %lld legal)%s%s", (long long) bad, (long long) n, (long long) n_out,
                 (long long) n_in, first[0] ? "; " : "", first);
        check(bad == 0 && n_out > 0 && n_in > 0, "pick out of the table: every id but -1 and [0, n_pool)", d);
        struct pin { int p, n_pool; bool out; const char * what; };
        const pin pins[] = {
            { -1, 64, false, "pick -1 (the fill of qwen4.qsa_indexer_topk): legal" },
            { 0, 64, false, "pick 0 of 64 pools: legal" },
            { 63, 64, false, "pick 63 of 64 pools (the last, a masked pool for TOP_K): legal" },
            { 64, 64, true, "pick n_pool (64): RANGE" },
            { 65, 64, true, "pick n_pool + 1: RANGE" },
            { 1000, 64, true, "pick 1000 of 64 pools: RANGE" },
            { -2, 64, true, "pick -2: RANGE" },
            { INT_MIN, 64, true, "pick INT_MIN: RANGE" },
            { INT_MAX, 64, true, "pick INT_MAX: RANGE" },
            { -1, 0, false, "pick -1 of an empty table: legal" },
            { 0, 0, true, "pick 0 of an empty table: RANGE" },
        };
        for (const pin & c : pins) {
            snprintf(d, sizeof(d), "%d", (int) qwen4_qsa_tok_pick_out(c.p, c.n_pool));
            check(qwen4_qsa_tok_pick_out(c.p, c.n_pool) == c.out, c.what, d);
        }
    }

    // the overlap test of the hook: parameters in its order (inputs top_k, pool_range, pool_idxs, tail_idxs; outputs rows, n_t, fault,
    // mask, kv_max, counters), 1 KiB each, 4 KiB apart; each case changes some spans and wants the index found (-1: none)
    {
        enum { TOP_K, RANGE, POOL, TAIL, ROWS, NT, FAULT, MASK, KVMAX, CNT, N_PAR };
        struct ovl_case {
            const char * name;
            int want;
            void (*edit)(qwen4_qsa_tok_span * x);
        };
        const ovl_case cases[] = {
            { "all apart", -1, [](qwen4_qsa_tok_span *) {} },
            { "inputs share bytes (top_k = pool_range, pool_idxs inside tail_idxs)", -1,
              [](qwen4_qsa_tok_span * x) { x[RANGE] = x[TOP_K]; x[POOL] = { x[TAIL].p + 16, 64 }; } },
            { "the same tensor as n_t and kv_max", NT, [](qwen4_qsa_tok_span * x) { x[KVMAX] = x[NT]; } },
            { "the same tensor as pool_idxs and counters", CNT, [](qwen4_qsa_tok_span * x) { x[CNT] = x[POOL]; } },
            { "the same tensor as top_k and rows", ROWS, [](qwen4_qsa_tok_span * x) { x[ROWS] = x[TOP_K]; } },
            { "kv_max one entry after n_t (two views)", NT, [](qwen4_qsa_tok_span * x) { x[KVMAX] = { x[NT].p + 4, x[NT].n }; } },
            { "rows over the last row of top_k", ROWS, [](qwen4_qsa_tok_span * x) { x[ROWS] = { x[TOP_K].p + x[TOP_K].n - 4, 256 }; } },
            { "counters inside rows", ROWS, [](qwen4_qsa_tok_span * x) { x[CNT] = { x[ROWS].p + 100, 16 }; } },
            { "kv_max right after n_t", -1, [](qwen4_qsa_tok_span * x) { x[KVMAX] = { x[NT].p + x[NT].n, x[NT].n }; } },
            { "n_t right after kv_max", -1, [](qwen4_qsa_tok_span * x) { x[NT] = { x[KVMAX].p + x[KVMAX].n, 64 }; } },
            { "an empty output at an input", -1, [](qwen4_qsa_tok_span * x) { x[MASK] = { x[TOP_K].p, 0 }; } },
            { "an empty input at an output", -1, [](qwen4_qsa_tok_span * x) { x[TAIL] = { x[ROWS].p + 8, 0 }; } },
            { "fault and mask at the top of the address space, sharing the last bytes", FAULT,
              [](qwen4_qsa_tok_span * x) { x[FAULT] = { UINTPTR_MAX - 15, 16 }; x[MASK] = { UINTPTR_MAX - 7, 8 }; } },
            { "pool_range at the top, counters below it", -1,
              [](qwen4_qsa_tok_span * x) { x[RANGE] = { UINTPTR_MAX - 15, 16 }; x[CNT] = { UINTPTR_MAX - 31, 16 }; } },
            { "an output of 8 GiB (n_tok = INT_MAX) over the next tensor", NT,
              [](qwen4_qsa_tok_span * x) { x[NT] = { x[NT].p, (size_t) 4*INT_MAX }; } },
#if UINTPTR_MAX > UINT32_MAX && SIZE_MAX > UINT32_MAX
            // addresses past 1 << 40 and a size of 8 GiB need more than 32 bits
            { "an output of 8 GiB whose only neighbour starts 6 GiB in (past the low 32 bits of its size)", NT,
              [](qwen4_qsa_tok_span * x) {
                  for (int i = 0; i < N_PAR; ++i) {
                      x[i].p += (uintptr_t) 1 << 40;
                  }
                  x[NT]    = { 0x100000, (size_t) 4*INT_MAX };
                  x[FAULT] = { 0x100000 + ((uintptr_t) 6 << 30), 16 };
              } },
            { "the same 8 GiB output, its neighbour right after its end", -1,
              [](qwen4_qsa_tok_span * x) {
                  for (int i = 0; i < N_PAR; ++i) {
                      x[i].p += (uintptr_t) 1 << 40;
                  }
                  x[NT]    = { 0x100000, (size_t) 4*INT_MAX };
                  x[FAULT] = { 0x100000 + (size_t) 4*INT_MAX, 16 };
              } },
#endif
        };
        for (const ovl_case & c : cases) {
            qwen4_qsa_tok_span x[N_PAR];
            for (int i = 0; i < N_PAR; ++i) {
                x[i] = { 0x100000 + (uintptr_t) i*0x1000, 0x400 };
            }
            c.edit(x);
            const int got = qwen4_qsa_tok_overlap(x, N_PAR, 4);
            char d[64];
            snprintf(d, sizeof(d), "parameter %d (want %d)", got, c.want);
            char w[160];
            snprintf(w, sizeof(w), "overlap: %s", c.name);
            check(got == c.want, w, d);
        }
    }

    // the forms of F: each limit at the limit (taken) and just past it (refused for the named reason), for both forms
    {
        using fs = qwen4_qsa_tok_f_shape;
        const int OM = QWEN4_QSA_TOK_FORM_OM, SM = QWEN4_QSA_TOK_FORM_SM;
        const fs q8  = { 8, 16, 2, 256, true, 272, 544, 100000, 2304 };
        const fs f16 = { 8, 16, 2, 256, false, 512, 1024, 100000, 2304 };
        struct frow {
            const char * name;
            int          f;    // -1: both forms
            fs           at, past;
            const char * reason;
        };
        const auto with = [](fs s, void (*edit)(fs &)) { edit(s); return s; };
        std::vector<frow> fr = {
            { "n_tok < 0",       -1, with(q8, [](fs & s) { s.n_tok = 0; }),           with(q8, [](fs & s) { s.n_tok = -1; }),           "a negative extent" },
            { "n_kv < 0",        -1, with(q8, [](fs & s) { s.n_kv = 0; }),            with(q8, [](fs & s) { s.n_kv = -1; }),            "a negative extent" },
            { "n_pack < 0",      -1, with(q8, [](fs & s) { s.n_pack = 0; }),          with(q8, [](fs & s) { s.n_pack = -1; }),          "a negative extent" },
            { "n_tok int",       OM, with(q8, [](fs & s) { s.n_tok = INT_MAX; }),     with(q8, [](fs & s) { s.n_tok = (int64_t) INT_MAX + 1; }), "past INT_MAX" },
            { "n_kv int",        -1, with(q8, [](fs & s) { s.n_kv = INT_MAX; }),      with(q8, [](fs & s) { s.n_kv = (int64_t) INT_MAX + 1; }),  "past INT_MAX" },
            { "n_pack steps",    -1, with(q8, [](fs & s) { s.n_pack = INT_MAX - 15; }), with(q8, [](fs & s) { s.n_pack = INT_MAX - 14; }), "n_pack > INT_MAX - 15" },
            { "head_dim 256",    -1, q8,                                              with(q8, [](fs & s) { s.head_dim = 257; }),       "head_dim != 256" },
            { "head_dim 128",    -1, q8,                                              with(q8, [](fs & s) { s.head_dim = 128; }),       "head_dim != 256" },
            { "n_head 16",       -1, q8,                                              with(q8, [](fs & s) { s.n_head = 17; }),          "n_head != 16" },
            { "n_head_kv 2",     -1, q8,                                              with(q8, [](fs & s) { s.n_head_kv = 1; }),        "n_head_kv != 2" },
            { "Q8_0 row bytes",  -1, q8,                                              with(q8, [](fs & s) { s.row_bytes = 273; }),      "row bytes of a head" },
            { "F16 row bytes",   -1, f16,                                             with(f16, [](fs & s) { s.row_bytes = 511; }),     "row bytes of a head" },
            { "Q8_0 cell bytes", -1, q8,                                              with(q8, [](fs & s) { s.cell_bytes = 540; }),     "cell bytes < n_head_kv" },
            { "Q8_0 cell 4",     -1, with(q8, [](fs & s) { s.cell_bytes = 548; }),    with(q8, [](fs & s) { s.cell_bytes = 546; }),     "multiple of 4" },
            { "F16 cell 16",     -1, with(f16, [](fs & s) { s.cell_bytes = 1040; }),  with(f16, [](fs & s) { s.cell_bytes = 1032; }),   "multiple of 4 (Q8_0) / 16" },
            { "F16 cell bytes",  -1, f16,                                             with(f16, [](fs & s) { s.cell_bytes = 1008; }),   "cell bytes < n_head_kv" },
            { "cell bytes int",  -1, with(q8, [](fs & s) { s.cell_bytes = INT_MAX - 3; }), with(q8, [](fs & s) { s.cell_bytes = (int64_t) INT_MAX + 1; }), "past INT_MAX" },
            { "n_tok 65535",     SM, with(q8, [](fs & s) { s.n_tok = 65535; }),       with(q8, [](fs & s) { s.n_tok = 65536; }),        "n_tok > 65535" },
        };
        for (const frow & r : fr) {
            for (int f : { OM, SM }) {
                if (r.f != -1 && r.f != f) {
                    continue;
                }
                const char * at   = qwen4_qsa_tok_f_refusal(r.at, f);
                const char * past = qwen4_qsa_tok_f_refusal(r.past, f);
                char d[256];
                snprintf(d, sizeof(d), "at %s, past %s", name_of(at), name_of(past));
                char w[128];
                snprintf(w, sizeof(w), "form %s %s limit", f == OM ? "Om" : "Sm", r.name);
                check(at == nullptr && past != nullptr && strstr(past, r.reason) != nullptr, w, d);
            }
        }
        // Om takes any n_tok up to INT_MAX, Form S only up to 65535
        check(qwen4_qsa_tok_f_refusal(with(q8, [](fs & s) { s.n_tok = 65536; }), OM) == nullptr, "form Om n_tok 65536 taken");
        for (int f : { -1, (int) QWEN4_QSA_TOK_FORM_N, INT_MIN, INT_MAX }) {
            char w[64];
            snprintf(w, sizeof(w), "form id %d refused", f);
            const char * r = qwen4_qsa_tok_f_refusal(q8, f);
            check(r && !strcmp(r, "unknown form"), w);
        }
        // every form id: its base shape is taken, and the limits that every form has refuse for the same reason
        const char * fname[QWEN4_QSA_TOK_FORM_N] = { "Om", "Sm", "Yp1", "Yb2", "SW4", "w2qBm", "pwBm", "gf4n" };
        const fs base = with(q8, [](fs & s) { s.n_kv = 1000; });
        struct scase {
            const char * name;
            fs           past;
            const char * reason;
        };
        const std::vector<scase> shared = {
            { "head_dim 257", with(base, [](fs & s) { s.head_dim = 257; }),  "head_dim != 256" },
            { "n_head_kv 1",  with(base, [](fs & s) { s.n_head_kv = 1; }),   "n_head_kv != 2" },
            { "cell bytes 540", with(base, [](fs & s) { s.cell_bytes = 540; }), "cell bytes < n_head_kv" },
            { "n_pack -1",    with(base, [](fs & s) { s.n_pack = -1; }),     "a negative extent" },
        };
        for (int f = 0; f < QWEN4_QSA_TOK_FORM_N; ++f) {
            char w[128];
            snprintf(w, sizeof(w), "form %s takes its base shape", fname[f]);
            const char * r0 = qwen4_qsa_tok_f_refusal(base, f);
            check(r0 == nullptr, w, name_of(r0));
            for (const scase & c : shared) {
                const char * r = qwen4_qsa_tok_f_refusal(c.past, f);
                snprintf(w, sizeof(w), "form %s %s refused as for every form", fname[f], c.name);
                check(r != nullptr && strstr(r, c.reason) != nullptr, w, name_of(r));
            }
        }
        // the limits of the Y forms, the body forms and gf4n: each at the limit (taken) and just past it (refused for the named reason)
        struct prow {
            const char * name;
            std::vector<int> forms;
            fs           at, past;
            const char * reason;
        };
        const std::vector<int> Y = { QWEN4_QSA_TOK_FORM_YP1, QWEN4_QSA_TOK_FORM_YB2, QWEN4_QSA_TOK_FORM_SW4 };
        const std::vector<int> B = { QWEN4_QSA_TOK_FORM_W2, QWEN4_QSA_TOK_FORM_PW };
        const std::vector<int> G = { QWEN4_QSA_TOK_FORM_GF };
        const fs f16b = with(f16, [](fs & s) { s.n_kv = 1000; });
        const std::vector<prow> pr = {
            { "n_tok 256",       Y, with(base, [](fs & s) { s.n_tok = 256; }),   with(base, [](fs & s) { s.n_tok = 257; }),   "n_tok > 256 (Y forms)" },
            { "n_pack 2304",     Y, base,                                         with(base, [](fs & s) { s.n_pack = 2320; }), "n_pack > 2304" },
            { "n_pack 16",       Y, with(base, [](fs & s) { s.n_pack = 16; }),    with(base, [](fs & s) { s.n_pack = 8; }),    "positive multiple of 16" },
            { "n_pack step 16",  Y, with(base, [](fs & s) { s.n_pack = 32; }),    with(base, [](fs & s) { s.n_pack = 40; }),   "positive multiple of 16" },
            { "n_kv 1",          Y, with(base, [](fs & s) { s.n_kv = 1; }),      with(base, [](fs & s) { s.n_kv = 0; }),      "n_kv < 1 (Y forms" },
            { "Q8_0 only",       B, base,                                         f16b,                                         "not Q8_0" },
            { "n_tok 2^24",      B, with(base, [](fs & s) { s.n_tok = (int64_t) 1 << 24; }), with(base, [](fs & s) { s.n_tok = ((int64_t) 1 << 24) + 1; }), "n_tok > 2^24" },
            { "Q8_0 only",       G, base,                                         f16b,                                         "not Q8_0" },
            { "n_kv 4102",       G, with(base, [](fs & s) { s.n_kv = 4102; }),   with(base, [](fs & s) { s.n_kv = 4103; }),   "n_kv > 4102" },
        };
        for (const prow & r : pr) {
            for (int f : r.forms) {
                const char * at   = qwen4_qsa_tok_f_refusal(r.at, f);
                const char * past = qwen4_qsa_tok_f_refusal(r.past, f);
                char d[256];
                snprintf(d, sizeof(d), "at %s, past %s", name_of(at), name_of(past));
                char w[128];
                snprintf(w, sizeof(w), "form %s %s limit", fname[f], r.name);
                check(at == nullptr && past != nullptr && strstr(past, r.reason) != nullptr, w, d);
            }
        }
        // the workspace of each form beyond the lists: Y forms the S buffer (512 bytes per token, KV head and step), gf4n 2 KiB per cell
        // rounded up to 16 cells, the others none; -1 for a shape the form refuses
        struct wrow {
            const char * name;
            int          f;
            fs           s;
            int64_t      want;
        };
        const std::vector<wrow> wr = {
            { "Om none",                    QWEN4_QSA_TOK_FORM_OM,  base,                                                         0 },
            { "Sm none",                    QWEN4_QSA_TOK_FORM_SM,  base,                                                         0 },
            { "w2qBm none",                 QWEN4_QSA_TOK_FORM_W2,  base,                                                         0 },
            { "pwBm none",                  QWEN4_QSA_TOK_FORM_PW,  base,                                                         0 },
            { "Yp1 1 token, 1 step",        QWEN4_QSA_TOK_FORM_YP1, with(base, [](fs & s) { s.n_tok = 1; s.n_pack = 16; }),        1024 },
            { "Yb2 3 tokens, 2 steps",      QWEN4_QSA_TOK_FORM_YB2, with(base, [](fs & s) { s.n_tok = 3; s.n_pack = 32; }),        6144 },
            { "SW4 256 tokens, 144 steps",  QWEN4_QSA_TOK_FORM_SW4, with(base, [](fs & s) { s.n_tok = 256; }),                     37748736 },
            { "gf4n 1 cell",                QWEN4_QSA_TOK_FORM_GF,  with(base, [](fs & s) { s.n_kv = 1; }),                         32768 },
            { "gf4n 16 cells",              QWEN4_QSA_TOK_FORM_GF,  with(base, [](fs & s) { s.n_kv = 16; }),                        32768 },
            { "gf4n 17 cells",              QWEN4_QSA_TOK_FORM_GF,  with(base, [](fs & s) { s.n_kv = 17; }),                        65536 },
            { "gf4n 4102 cells",            QWEN4_QSA_TOK_FORM_GF,  with(base, [](fs & s) { s.n_kv = 4102; }),                      8421376 },
            { "gf4n 4103 cells refused",    QWEN4_QSA_TOK_FORM_GF,  with(base, [](fs & s) { s.n_kv = 4103; }),                      -1 },
            { "Yp1 257 tokens refused",     QWEN4_QSA_TOK_FORM_YP1, with(base, [](fs & s) { s.n_tok = 257; }),                     -1 },
            { "unknown form 8 refused",     QWEN4_QSA_TOK_FORM_N,   base,                                                         -1 },
        };
        for (const wrow & r : wr) {
            const int64_t got = qwen4_qsa_tok_f_ws_bytes(r.s, r.f);
            char w[128], d[96];
            snprintf(w, sizeof(w), "form workspace: %s", r.name);
            snprintf(d, sizeof(d), "%lld bytes, want %lld", (long long) got, (long long) r.want);
            check(got == r.want, w, d);
        }
        // the list helpers against int64 references at their bounds
        int n_len = 0, bad_len = 0, n_cell = 0, bad_cell = 0;
        for (int64_t n_pack : { 0, 1, 16, 2304, INT_MAX - 15 }) {
            for (int64_t n_t : { (int64_t) INT_MIN, (int64_t) -1, (int64_t) 0, (int64_t) 1, n_pack - 1, n_pack, n_pack + 1, (int64_t) INT_MAX }) {
                if (n_t < INT_MIN || n_t > INT_MAX) {
                    continue;
                }
                const int64_t got  = qwen4_qsa_tok_f_len((int) n_t, (int) n_pack);
                const int64_t want = std::min(std::max<int64_t>(n_t, 0), n_pack);
                ++n_len;
                bad_len += got != want || got < 0 || got > n_pack;
            }
        }
        for (int64_t n_kv : { 0, 1, 64, INT_MAX }) {
            for (int64_t c : { (int64_t) INT_MIN, (int64_t) -1, (int64_t) 0, n_kv - 1, n_kv, (int64_t) INT_MAX }) {
                if (c < INT_MIN || c > INT_MAX) {
                    continue;
                }
                ++n_cell;
                bad_cell += qwen4_qsa_tok_f_cell((int) c, (int) n_kv) != (c >= 0 && c < n_kv);
            }
        }
        char d[96];
        snprintf(d, sizeof(d), "%d of %d wrong", bad_len, n_len);
        check(bad_len == 0 && n_len > 0, "form list length: n_t cut to [0, n_pack]", d);
        snprintf(d, sizeof(d), "%d of %d wrong", bad_cell, n_cell);
        check(bad_cell == 0 && n_cell > 0, "form list entry: a cell only in [0, n_kv)", d);
        check(qwen4_qsa_tok_f_cell(31, 64), "form list entry: the interior cell 31 of 64 is a cell");
        // the entry of a key slot of a step: 16 s + r for the steps of the list, false past it, at the int edge of n too (n = INT_MAX - 15:
        // ns = 134217727; Form S prefetches up to step ns + 30)
        int n_slot = 0, bad_slot = 0;
        for (int64_t n : { (int64_t) 0, (int64_t) 1, (int64_t) 16, (int64_t) 17, (int64_t) INT_MAX - 15 }) {
            const int64_t ns = (n + 15)/16;
            for (int64_t s : { (int64_t) 0, ns - 1, ns, ns + 1, ns + 14, ns + 30, (int64_t) INT_MAX/16 + 1, (int64_t) INT_MAX }) {
                for (int r : { 0, 15 }) {
                    if (s < 0 || s > INT_MAX) {
                        continue;
                    }
                    int i = -7;
                    const bool got = qwen4_qsa_tok_f_slot((int) s, r, (int) ns, i);
                    const bool want = s < ns;
                    ++n_slot;
                    bad_slot += got != want || (want && ((int64_t) i != 16*s + r || 16*s + r > INT_MAX)) || (!want && i != -7);
                }
            }
        }
        snprintf(d, sizeof(d), "%d of %d wrong", bad_slot, n_slot);
        check(bad_slot == 0 && n_slot > 0, "form step entry: 16 s + r only for s < ns, past the list false, in int at n = INT_MAX - 15", d);
    }

    printf("test-qwen4-qsa-tok-limits: %s (%d passed, %d failed)\n", n_fail == 0 && n_pass > 0 ? "OK" : "FAIL", n_pass, n_fail);
    return n_fail == 0 && n_pass > 0 ? 0 : 1;
}
