#pragma once

namespace qwen4_moe {

// Each CTA owns its original slot. A full tile can consume the next short tile.
template <class Spec>
#if defined(__HIPCC__) || defined(__CUDACC__)
__host__ __device__
#endif
constexpr Spec q45_tile(const Spec * src, int n, int slot) {
    const auto joins = [](const Spec & a, const Spec & b) {
        return a.expert == b.expert && a.col_high - a.col_low == 64 && a.col_high == b.col_low &&
               b.col_high > b.col_low && b.col_high - b.col_low <= 16;
    };
    Spec s = src[slot];
    const int width = s.col_high - s.col_low;
    if (width == 64 && slot + 1 < n) {
        const Spec b = src[slot + 1];
        if (joins(s, b)) {
            s.col_high = b.col_high;
        }
    } else if (width > 0 && width <= 16 && slot && joins(src[slot - 1], s)) {
        return {};
    }
    return s;
}

} // namespace qwen4_moe
