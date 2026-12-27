#pragma once

#include "ggml-kperf.h"

// MMVQ and generic MMQ keep their own narrow tiles. Fusion checks use this same boundary.
static inline bool ggml_cuda_mmq_xs_q45_width(int64_t n) {
    return n == 64 || n >= 100;
}

static inline bool ggml_cuda_mmq_xs_upq8_width(int64_t n) {
    return ggml_cuda_mmq_xs_q45_width(n) && (n % 64 == 0 || ggml_kperf_on(GGML_KPERF_QWEN35_UPQ8_TAIL));
}

struct mmq_kquant_xs_tiling {
    int J;    // nominal width; also selects the Q6_K accumulator convention
    int G;    // group of column tiles, or zero for one grid
    int tail; // Q4_K split allowed even for a padded row pitch
};

static inline mmq_kquant_xs_tiling mmq_kquant_xs_get_tiling(int64_t n, bool split) {
    const int rem = n % 128;
    if (n <= 64 || (rem != 0 && rem <= 64)) {
        if (split && n / 128 >= 3) {
            return { 128, 2, rem };
        }
        return { 64, 0, 0 };
    }
    return { 128, n > 256 ? 2 : 0, 0 };
}

namespace qwen35_xs {

enum class edge {
    regular, j32, j48, j64, j96, whole, share, bal144, bal160, dots, stripe,
};

struct plan {
    edge route = edge::regular;
    int prefix = 0; // full J128 tiles to launch before the edge, zero means skip the prefix
    int group = 0;
    bool fast = false;
    bool compact = false;
};

// Keep one decision for plain products and fused outputs. The physical pitches never change.
template<class Enabled>
static inline plan candidate(ggml_type type, int64_t m, int64_t n, bool dense, bool up, mmq_kquant_xs_tiling t, Enabled on) {
    const int r = n%128;
    const int q = n/128;
    if (q == 0 || r == 0) {
        return {};
    }
    const bool q4 = type == GGML_TYPE_Q4_K;
    const bool q5 = type == GGML_TYPE_Q5_K;
    const bool q6 = type == GGML_TYPE_Q6_K;
    const int rows = m/64;
    const bool compact = q < 3;
    const bool split = q4 && t.tail != 0;
    if ((!dense && !split) || (compact && (rows < 16 || r > (q6 ? 32 : 96) || !on(GGML_KPERF_QWEN35_XS_SHORT)))) {
        return {};
    }
    if (q4 && !split && !on(GGML_KPERF_QWEN35_XS_SPLIT)) {
        return {};
    }
    const bool fast = q6 || (on(GGML_KPERF_QWEN35_XS_BODY) && on(q4 ? GGML_KPERF_QWEN35_XS_DM4 : GGML_KPERF_QWEN35_XS_ROLL5));
    if (!fast && !split) {
        return {};
    }
    plan p = { edge::j64, q, q >= 2 ? 2 : 0, fast, compact };
    if (r <= 32) {
        if (q6 && !on(GGML_KPERF_QWEN35_XS_EDGE6)) {
            return {};
        }
        if (!q6 && (!dense || !fast || !on(GGML_KPERF_QWEN35_XS_NARROW))) {
            return p;
        }
        const int dots = q6 ? 4 : 2;
        if (q >= 4 || rows >= 32) {
            if (r <= dots && on(GGML_KPERF_QWEN35_XS_SHARE)) {
                p.route = edge::share;
            } else if (r > dots && r <= 16 && on(GGML_KPERF_QWEN35_XS_BAL144)) {
                p.route = edge::bal144;
            } else if (!up && q >= 4 && rows >= 32 && r >= (q5 ? 17 : 25) && on(GGML_KPERF_QWEN35_XS_BAL160)) {
                p.route = edge::bal160;
            }
        }
        if (p.route == edge::j64) {
            p.route = edge::j32;
        } else {
            // Absorb the final full tile. A one-tile body then disappears entirely.
            --p.prefix;
            if (p.prefix < 2) {
                p.group = 0;
            }
        }
        return p;
    }
    if (!dense || !fast || !on(GGML_KPERF_QWEN35_XS_WIDE)) {
        return r <= 64 && !q6 ? p : plan{};
    }
    if (q6) {
        // J64 uses ordinary arithmetic; J128 uses a biased accumulator, including the last partial tile.
        if (r > 64) {
            return on(GGML_KPERF_QWEN35_XS_VEC6) ? plan{edge::whole} : plan{};
        }
        if (int64_t(rows)*q < 96) {
            return {};
        }
        p.route = r <= 48 ? edge::j48 : edge::j64;
        return p;
    }
    if (r > 96) {
        return q5 ? plan{edge::whole} : plan{};
    }
    if (rows >= 16 && (r <= 34 || r == 65 || r == 66) && on(GGML_KPERF_QWEN35_XS_DOTS)) {
        p.route = edge::dots;
    } else if (rows >= 16 && r >= 67 && on(GGML_KPERF_QWEN35_XS_STRIPE)) {
        p.route = edge::stripe;
    } else if (r > 64 && q4 && rows < 32) {
        return {};
    } else {
        p.route = r <= 48 ? edge::j48 : r <= 64 ? edge::j64 : edge::j96;
    }
    return p;
}

template<class Enabled>
static inline plan select(ggml_type type, int64_t m, int64_t n, bool dense, bool up, mmq_kquant_xs_tiling t, Enabled on) {
    const plan p = candidate(type, m, n, dense, up, t, on);
    // One full tile cannot amortize a second grid of 48 or 64 columns. Keep the J32+dot route.
    if (p.compact && p.prefix == 1 && (p.route == edge::j48 || p.route == edge::j64)) {
        return {};
    }
    return p;
}

} // namespace qwen35_xs
