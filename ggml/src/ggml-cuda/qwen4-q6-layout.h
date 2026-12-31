#pragma once

#include <cstdint>

namespace qwen4_q6 {

// Each expert has 32 groups of 64 rows. Each group has two K blocks per row.
constexpr int rows = 64;
constexpr int blocks = 2;
constexpr int ql = 0;
constexpr int qh = rows*128;
constexpr int scales = qh + rows*64;
constexpr int d = scales + rows*16;
constexpr int panel_bytes = d + rows*2;
constexpr int group_bytes = blocks*panel_bytes;
constexpr int bytes = 256*2048/rows*group_bytes;

constexpr bool supported(int64_t k, int64_t n, int64_t experts, int64_t batch) {
    return k == 512 && n == 2048 && experts == 256 && batch == 1;
}

#if defined(__HIPCC__) || defined(__CUDACC__)
#define QWEN4_Q6_HD __host__ __device__
#else
#define QWEN4_Q6_HD
#endif

// The logical block index includes both the row and the expert.
QWEN4_Q6_HD constexpr int panel(int kbx) {
    return (kbx/(rows*blocks)*blocks + kbx%blocks)*panel_bytes;
}

QWEN4_Q6_HD constexpr int row(int kbx) {
    return kbx/blocks%rows;
}

QWEN4_Q6_HD constexpr int offset(int kbx, int byte) {
    const int r = row(kbx);
    return panel(kbx) + (byte < 128 ? ql + r*128 + byte :
                        byte < 192 ? qh + r*64 + byte - 128 :
                        byte < 208 ? scales + r*16 + byte - 192 : d + r*2 + byte - 208);
}

#undef QWEN4_Q6_HD

} // namespace qwen4_q6
