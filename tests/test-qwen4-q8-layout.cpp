#include "ggml-cuda/qwen4-q8-layout.h"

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

int main() {
    const bool ok = check(2048, 12288, 985088) && !qwen4_q8::bytes(4096, 2048) && !qwen4_q8::bytes(8192, 260) &&
        !qwen4_q8::bytes(INT64_MAX, 12288) && !qwen4_q8::bytes(2048, -1);
    printf("%s: shared Q8 row, scale and allocation offsets\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
