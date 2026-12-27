#include "ggml-cuda/qwen35-xs-plan.h"

#include <cstdio>
#include <cstdlib>
#include <initializer_list>

using qwen35_xs::edge;
using qwen35_xs::plan;

static void check(bool ok, int n) {
    if (!ok) {
        std::fprintf(stderr, "XS plan failure at %d columns\n", n);
        std::exit(1);
    }
}

static plan route(ggml_type type, int rows, int n, bool up = false, bool dense = true, ggml_kperf off = GGML_KPERF_COUNT) {
    const auto enabled = [off](ggml_kperf k) { return off != k; };
    const auto t = mmq_kquant_xs_get_tiling(n, type == GGML_TYPE_Q4_K && enabled(GGML_KPERF_QWEN35_XS_SPLIT));
    return qwen35_xs::select(type, rows, n, dense, up, t, enabled);
}

int main() {
    constexpr auto q4 = GGML_TYPE_Q4_K, q5 = GGML_TYPE_Q5_K, q6 = GGML_TYPE_Q6_K;
    for (int n = 1; n <= 1024; ++n) {
        check(ggml_cuda_mmq_xs_q45_width(n) == (n == 64 || n >= 100), n);
        const int r = n%128;
        const int q = n/128;
        for (auto type : { q4, q5, q6 }) {
            for (int m : { 512, 1024, 1920, 2048, 2560, 9216 }) {
                for (bool up : { false, true }) {
                    if (up && type != q4) {
                        continue;
                    }
                    const auto old = route(type, m, n, up, true, GGML_KPERF_QWEN35_XS_SHORT);
                    const auto p = route(type, m, n, up);
                    const bool compact = m >= 1024 && ((129 <= n && n <= 162) || (193 <= n && n <= 224) || (257 <= n && n <= 352)) && (type != q6 || r <= 32);
                    check(!old.compact && p.compact == compact, n);
                    if (!compact) {
                        check(p.route == old.route && p.prefix == old.prefix && p.group == old.group && p.fast == old.fast, n);
                    } else {
                        check(old.route == edge::regular && p.route != edge::regular && p.fast, n);
                        check(route(type, m, n, up, false).route == edge::regular, n);
                        const bool absorb = r <= 16 && m >= 2048;
                        check(p.prefix == q - int(absorb) && p.group == (p.prefix == 2 ? 2 : 0), n);
                        if (absorb) {
                            check(p.route == (r <= (type == q6 ? 4 : 2) ? edge::share : edge::bal144), n);
                        } else if (r <= 32) {
                            check(p.route == edge::j32, n);
                        } else if (r <= 34 || r == 65 || r == 66) {
                            check(p.route == edge::dots, n);
                        } else {
                            check(p.route == (r <= 48 ? edge::j48 : r <= 64 ? edge::j64 : edge::stripe), n);
                        }
                    }
                    if (p.route == edge::regular || p.route == edge::whole) {
                        check(p.prefix == 0, n);
                    } else {
                        const bool absorbed = p.route == edge::share || p.route == edge::bal144 || p.route == edge::bal160;
                        check(p.prefix == q - int(absorbed) && p.prefix >= 0 && r != 0, n);
                        check(!up || p.route != edge::bal160, n);
                        check(type != q6 || r <= 64, n);
                    }
                }
            }
        }
    }
    // One-tile absorption, small grids, padded rows, and individual feature fallbacks.
    check(route(q4, 2048, 129, true).prefix == 0, 129);
    check(route(q4, 2048, 129, true, true, GGML_KPERF_QWEN35_XS_SHARE).prefix == 1, 129);
    check(route(q4, 2048, 129, true, true, GGML_KPERF_QWEN35_XS_SPLIT).route == edge::regular, 129);
    check(route(q4, 2048, 257, false, true, GGML_KPERF_QWEN35_XS_DM4).route == edge::regular, 257);
    check(route(q5, 2048, 257, false, true, GGML_KPERF_QWEN35_XS_ROLL5).route == edge::regular, 257);
    check(route(q6, 2048, 257, false, true, GGML_KPERF_QWEN35_XS_EDGE6).route == edge::regular, 257);
    for (auto type : { q4, q5 }) {
        check(route(type, 2048, 162).route == edge::dots, 162);
        check(route(type, 2048, 162, false, true, GGML_KPERF_QWEN35_XS_DOTS).route == edge::regular, 162);
        check(route(type, 2048, 145, false, true, GGML_KPERF_QWEN35_XS_NARROW).route == edge::regular, 145);
        check(route(type, 2048, 161, type == q4, true, GGML_KPERF_QWEN35_XS_WIDE).route == edge::regular, 161);
        check(route(type, 2048, 257, type == q4, true, GGML_KPERF_QWEN35_XS_NARROW).route == edge::j64, 257);
        check(route(type, 2048, 289, type == q4, true, GGML_KPERF_QWEN35_XS_WIDE).route == edge::j64, 289);
        check(route(type, 2048, 163).route == edge::regular, 163);
        check(route(type, 2048, 192).route == edge::regular, 192);
        check(route(type, 2048, 193).route == edge::dots, 193);
        check(route(type, 2048, 304).route == edge::j48, 304);
        check(route(type, 2048, 320).route == edge::j64, 320);
    }
    check(route(q4, 1024, 321, false, true, GGML_KPERF_QWEN35_XS_DOTS).route == edge::regular, 321);
    check(route(q5, 2048, 321, false, true, GGML_KPERF_QWEN35_XS_DOTS).route == edge::j96, 321);
    check(route(q4, 2048, 385, false, false).route == edge::j64, 385);
    check(route(q6, 1024, 449).route == edge::whole, 449);
    check(route(q4, 2560, 537).route == edge::bal160 && route(q4, 2560, 537, true).route == edge::j32, 537);
    std::puts("PASS XS routes, short prefixes and fallbacks at 1..1024 columns");
}
