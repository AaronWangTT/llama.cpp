#pragma once

#include "ggml.h"

// A fused kernel writes the output of the last node of its chain (q35moe-pfq8.cuh, q35moe-lfuse.cuh, q35moe-attnpre.cuh), and the
// allocator may have given that output memory of a source that an earlier node of the chain was the last reader of. out and src may share
// memory only as the same rows (same address, both contiguous, the same size) and only where alias says that each thread reads the values
// of src that it then writes in out (or src is an output that the same thread wrote before at the same index), and no other thread reads
// them. Any other overlap makes the caller take the stock nodes.
static bool q35moe_disjoint(const ggml_tensor * out, const ggml_tensor * src, const bool alias) {
    const char * o0 = (const char *) out->data;
    const char * s0 = (const char *) src->data;
    const char * o1 = o0 + ggml_nbytes(out);
    const char * s1 = s0 + ggml_nbytes(src);
    if (o1 <= s0 || s1 <= o0) {
        return true;
    }
    return alias && o0 == s0 && o1 == s1 && ggml_is_contiguous(out) && ggml_is_contiguous(src);
}
