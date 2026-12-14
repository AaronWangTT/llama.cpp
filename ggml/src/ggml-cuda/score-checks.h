#pragma once

// host side of the score checks of the CUDA / HIP backend (ggml_backend_get_score_checks_t): the sum of the per-slot counters of a kind

#include <cstdint>

// the sum of n unsigned counters (every stride-th value) as int64, or -1 when the sum does not fit in int64: the reader refuses a
// negative count, so a backend whose counts passed INT64_MAX gives only invalid reads from then on (it never reports a pinned value)
static inline int64_t ggml_cuda_score_check_sum(const unsigned long long * c, int n, int stride) {
    unsigned long long s = 0;
    for (int i = 0; i < n; ++i) {
        const unsigned long long v = c[(int64_t) i*stride];
        if (v > (unsigned long long) INT64_MAX - s) {
            return -1;
        }
        s += v;
    }
    return (int64_t) s;
}
