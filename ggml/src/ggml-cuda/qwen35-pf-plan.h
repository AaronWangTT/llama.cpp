#pragma once

#include <cstdint>

// One ordinary GQA4 tile covers 16 queries of one KV head, one pair covers 32.
// The caller checks layout, kernel availability and equal occupancy before using this plan.
struct qwen35_pf_plan {
    enum kind { stock, keep, pair, fill, mixed } path;
    int prefix; // queries handled by the paired launch for a mixed grid
};

static constexpr qwen35_pf_plan qwen35_plan_prefill(int64_t queries, int64_t heads, int64_t capacity, bool stream_k) {
    if (queries <= 64 || queries > INT32_MAX || heads <= 0 || capacity <= 0 || capacity > INT32_MAX ||
            capacity % heads != 0 || stream_k) {
        return { qwen35_pf_plan::stock, 0 };
    }
    const int64_t tiles = (queries + 15)/16;
    const int64_t wave = capacity/heads; // resident blocks per KV head
    const int64_t pairs = (tiles + 1)/2;

    // On small grids an incomplete round of pairs can cost more than the K/V reads it saves.
    if (pairs % wave != 0 && tiles/2 <= 2*wave) {
        return { qwen35_pf_plan::keep, 0 };
    }
    // An odd number of full single-tile rounds: leave the last one unpaired. Both grids are full.
    if (tiles >= 5*wave && tiles % (2*wave) == wave) {
        return { qwen35_pf_plan::mixed, int(16*(tiles - wave)) };
    }
    return { tiles % 2 ? qwen35_pf_plan::fill : qwen35_pf_plan::pair, 0 };
}
