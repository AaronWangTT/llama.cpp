#pragma once

#include "ggml.h"
#include "ggml-impl.h"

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

// The uses of t in the whole graph, 0 if the graph does not know t. The graph that ggml_backend_sched gives to a backend is a view of the
// whole graph (ggml_graph_view) with its hash set and its use counts: a reader in a later split of another backend counts, and t need not be a node of this split.
static int32_t q35moe_use_count(const ggml_cgraph * cgraph, const ggml_tensor * t) {
    const size_t pos = ggml_hash_find(&cgraph->visited_hash_set, t);
    if (pos == GGML_HASHSET_FULL || !ggml_bitset_get(cgraph->visited_hash_set.used, pos)) {
        return 0;
    }
    return cgraph->use_counts[pos];
}

// True if reader is the only node of the whole graph that reads t, as one of its sources, and t is no graph output. Views count as readers.
static bool q35moe_read_only_by(const ggml_cgraph * cgraph, const ggml_tensor * t, const ggml_tensor * reader) {
    if ((t->flags & GGML_TENSOR_FLAG_OUTPUT) || q35moe_use_count(cgraph, t) != 1) {
        return false;
    }
    for (int j = 0; j < GGML_MAX_SRC; ++j) {
        if (reader->src[j] == t) {
            return true;
        }
    }
    return false;
}
