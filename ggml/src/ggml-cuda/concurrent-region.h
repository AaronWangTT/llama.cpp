#pragma once

// host side of the concurrent regions of the CUDA / HIP backend (GGML_CUDA_GRAPH_OPT=1): which region a submitted graph may run on its
// streams

#include <unordered_map>
#include <unordered_set>

struct ggml_tensor;

// whether a submitted graph holds all of a region: its join node and every node of its branches (stream_mapping). graph_optimize finds
// the regions on the whole split, but with an eval callback the scheduler submits slices of that split, and a slice can hold the fork
// of a region without its join; such a region runs on the main stream.
static inline bool ggml_cuda_region_in_graph(const std::unordered_set<const ggml_tensor *> & graph_nodes, const ggml_tensor * join_node,
        const std::unordered_map<const ggml_tensor *, int> & stream_mapping) {
    if (graph_nodes.count(join_node) == 0) {
        return false;
    }
    for (const auto & [node, stream] : stream_mapping) {
        if (graph_nodes.count(node) == 0) {
            return false;
        }
    }
    return true;
}
