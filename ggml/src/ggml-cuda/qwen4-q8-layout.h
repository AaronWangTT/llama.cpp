#pragma once

#include <cstddef>
#include <cstdint>

struct ggml_tensor;

namespace qwen4_q8 {

// A GDN row is one chunk. Prefill and decode share only the integer plane.
constexpr int chunk    = 2048;
constexpr int gdn_rows = 12288;
constexpr int blocks = chunk / 32;
constexpr int capacity = 1024;
constexpr int code_bytes = blocks * 10 / 8;
constexpr int table_bytes = capacity * sizeof(uint16_t);

struct alignas(8) codes {
    uint8_t lo[8][8];
    uint16_t hi[8];
};
static_assert(sizeof(codes) == code_bytes, "eight 10-bit codes per lane group");

constexpr bool supported(int64_t k, int64_t n) {
    return k == chunk && n == gdn_rows;
}

#if defined(__HIPCC__) || defined(__CUDACC__)
#define QWEN4_Q8_HD __host__ __device__
#else
#define QWEN4_Q8_HD
#endif

// Physical order: integer rows, 10-bit codes, dictionary, then four FP16 scales per row per K stage.
QWEN4_Q8_HD constexpr int scale_base(int k, int n) {
    return n*(k + code_bytes) + table_bytes;
}

QWEN4_Q8_HD constexpr int scale_index(int n, int row, int block) {
    return ((block/4)*n + row)*4 + block%4;
}

// Byte offset within a row. The two members of a pair of eight-block steps occupy one int4 per lane.
QWEN4_Q8_HD constexpr int quant_offset(int block, int byte) {
    return (block/16)*512 + (block%8)*64 + (byte/8)*16 + ((block/8)%2)*8 + byte%8;
}

#undef QWEN4_Q8_HD

constexpr size_t bytes(int64_t k, int64_t n) {
    return supported(k, n) ? scale_base(int(k), int(n)) + size_t(k)*n/16 : 0;
}

// The shape alone never implies that a weight uses this layout.
bool packed(const ggml_tensor * w);

} // namespace qwen4_q8
