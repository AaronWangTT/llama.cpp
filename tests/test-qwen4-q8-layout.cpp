#include "ggml-cuda/qwen4-q8-layout.h"
#include "ggml-cuda/qwen4-q6-layout.h"
#include "ggml-cuda/qwen4-moe-grid.h"

#include <cstdio>
#include <vector>

// Enumerate the vector reader's lanes independently of the scalar and prefill offsets.
static bool check(int k, int n, size_t extra) {
    using namespace qwen4_q8;
    if (bytes(k, n) != size_t(k/32)*n*34 + extra || bytes(k, n - 1) || bytes(k + 1, n)) {
        return false;
    }
    std::vector<bool> seen(k);
    for (int part = 0; part < k/chunk; ++part) {
        for (int lane = 0; lane < 32; ++lane) {
            for (int step = 0; step < 8; ++step) {
                for (int b = 0; b < 8; ++b) {
                    const int q = quant_offset(part*blocks + step*8 + lane/4, lane%4*8 + b);
                    const int want = part*chunk + (step/2*32 + lane)*16 + step%2*8 + b;
                    if (q != want || seen[q]) {
                        return false;
                    }
                    seen[q] = true;
                }
            }
        }
    }
    const size_t start = size_t(k)*n + (k/chunk)*n*sizeof(codes) + table_bytes;
    if (start != size_t(scale_base(k, n))) {
        return false;
    }
    size_t cursor = start;
    for (int stage = 0; stage < k/128; ++stage) {
        for (int row = 0; row < n; ++row) {
            for (int b = 0; b < 4; ++b) {
                if (start + 2*scale_index(n, row, stage*4 + b) != cursor) {
                    return false;
                }
                cursor += 2;
            }
        }
    }
    return cursor == bytes(k, n);
}

struct descriptor {
    int expert, col_low, col_high, padding;
};

static bool check_q45(const std::vector<descriptor> & src, int expected) {
    const int n = (int) src.size();
    int pairs = 0;
    for (int i = n - 1; i >= 0; --i) {
        const descriptor s = qwen4_moe::q45_tile(src.data(), n, i);
        const descriptor & a = src[i];
        if (s.col_high - s.col_low > 64) {
            if (i + 1 >= n || s.expert != a.expert || s.col_low != a.col_low || a.col_high - a.col_low != 64 ||
                    src[i + 1].expert != s.expert || src[i + 1].col_low != a.col_high || src[i + 1].col_high != s.col_high ||
                    s.col_high - s.col_low > 80) {
                return false;
            }
            const descriptor next = qwen4_moe::q45_tile(src.data(), n, i + 1);
            if (next.col_low != next.col_high) {
                return false;
            }
            ++pairs;
        } else if (s.col_low == s.col_high && a.col_low != a.col_high) {
            if (i == 0) {
                return false;
            }
            const descriptor prev = qwen4_moe::q45_tile(src.data(), n, i - 1);
            if (prev.col_high != a.col_high || prev.col_high - prev.col_low <= 64) {
                return false;
            }
        } else if (s.expert != a.expert || s.col_low != a.col_low || s.col_high != a.col_high) {
            return false;
        }
    }
    return pairs == expected;
}

static bool check_tails() {
    for (int w = 0; w <= 64; ++w) {
        for (int full = 1; full <= 4; ++full) {
            for (int pad = 0; pad <= 1; ++pad) {
                std::vector<descriptor> tiles(pad);
                int col = 13;
                for (int i = 0; i < full; ++i, col += 64) {
                    tiles.push_back({ 1, col, col + 64, 0 });
                }
                tiles.push_back({ 1, col, col + w, 0 });
                if (!check_q45(tiles, w > 0 && w <= 16)) {
                    return false;
                }
                tiles.back().expert = 2;
                if (!check_q45(tiles, 0)) {
                    return false;
                }
                tiles.back() = { 1, col + 1, col + 1 + w, 0 };
                if (!check_q45(tiles, 0)) {
                    return false;
                }
            }
        }
    }
    return check_q45({ { 1, 0, 64, 0 }, {}, { 1, 64, 72, 0 } }, 0) &&
           check_q45({ { 1, 0, 64, 0 }, { 1, 64, 80, 0 }, { 2, 80, 144, 0 }, { 2, 144, 145, 0 } }, 2);
}

// Walk the planes in physical order. Check the first and last groups of adjacent experts.
static bool check_q6() {
    using namespace qwen4_q6;
    if (!supported(512, 2048, 256, 1) || supported(256, 2048, 256, 1) || supported(512, 2047, 256, 1) ||
            supported(512, 2048, 255, 1) || supported(512, 2048, 256, 2) || bytes != 256*2048*2*210) {
        return false;
    }
    for (int group : { 0, 1, 31, 32, 8191 }) {
        int cursor = group*128*210;
        for (int k = 0; k < 2; ++k) {
            int start = 0;
            for (int size : { 128, 64, 16, 2 }) {
                for (int r = 0; r < 64; ++r) {
                    const int block = (group*64 + r)*2 + k;
                    for (int i = 0; i < size; ++i) {
                        if (offset(block, start + i) != cursor++ || cursor > bytes) {
                            return false;
                        }
                    }
                }
                start += size;
            }
        }
    }
    return true;
}

int main() {
    if (!check_q6()) {
        std::fprintf(stderr, "FAIL: Q6 expert plane offsets\n");
        return 1;
    }
    if (!check_tails()) {
        std::fprintf(stderr, "FAIL: Q4/Q5 full tile and short tail ownership\n");
        return 1;
    }
    const bool ok = check(2048, 12288, 985088) && !qwen4_q8::bytes(4096, 2048) && !qwen4_q8::bytes(8192, 260) &&
        !qwen4_q8::bytes(INT64_MAX, 12288) && !qwen4_q8::bytes(2048, -1);
    printf("%s: shared Q8 row, scale and allocation offsets\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
