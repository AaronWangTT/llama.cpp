#pragma once

// host side of the CUDA graphs of the CUDA / HIP backend: which calls of a graph key run directly, capture or replay, and what the end of
// a chunk capture does with the executable that the key already holds. No device code, so a CPU test reaches it.

#include "ggml-impl.h"

#include <atomic>
#include <cstddef>
#include <cstdint>

// Captured launches can hold private weight pointers that are not ggml graph inputs.
// Only the owning backend touches its graph map. Weight changes still require quiescent users of that buffer.
struct ggml_cuda_layout_epoch {
    std::atomic<uint64_t> value { 0 };

    void changed() {
        value.fetch_add(1, std::memory_order_release);
    }

    template <typename Cache>
    void refresh(uint64_t & seen, Cache & graphs) const {
        const uint64_t now = value.load(std::memory_order_acquire);
        if (now != seen) {
            graphs.clear();
            seen = now;
        }
    }
};

// what one call of graph_compute does with the CUDA graph of its key (nodes[0])
struct ggml_cuda_graph_step {
    bool use_graph;       // the ggml graph runs as CUDA graphs, else directly
    bool capture;         // it is captured, else the executables of the key are launched
    bool warmup_complete; // the warmup state of the key after the call
};

// a key is captured on the second of two calls with equal properties; a change of the properties after the warmup resets it, and the
// call runs directly. Only the capture that ends a warmup after such a reset meets executables of an earlier capture of the key.
static inline ggml_cuda_graph_step ggml_cuda_graph_next_step(bool warmup_complete, bool properties_changed, bool have_executables) {
    if (properties_changed) {
        return { false, false, false };
    }
    if (!warmup_complete) {
        return { true, true, true };
    }
    return { true, !have_executables, true };
}

// what the end of the capture of a chunk does with the executable of that chunk
enum ggml_cuda_graph_exec_action {
    GGML_CUDA_GRAPH_EXEC_NEW,     // the chunk has no executable yet: instantiate the capture
    GGML_CUDA_GRAPH_EXEC_UPDATE,  // cudaGraphExecUpdate of the executable of the earlier capture (instantiate when the update fails)
    GGML_CUDA_GRAPH_EXEC_REPLACE, // destroy the executable of the earlier capture and instantiate the new capture
};

// update_allowed: false on HIP while hip.graph_reinst is on. A HIP executable is then never updated: every executable that runs was
// instantiated from a capture of a graph with the properties it runs with, so no node can keep a parameter of an earlier capture (on
// gfx1103 a captured 512-byte copy once moved its row with foreign addresses, and the leading reading is an executable updated from the
// capture of another graph; that is not shown on the device). The cost is an instantiate instead of an update per chunk.
static inline ggml_cuda_graph_exec_action ggml_cuda_graph_exec_choose(bool have_executable, bool update_allowed) {
    if (!have_executable) {
        return GGML_CUDA_GRAPH_EXEC_NEW;
    }
    return update_allowed ? GGML_CUDA_GRAPH_EXEC_UPDATE : GGML_CUDA_GRAPH_EXEC_REPLACE;
}

// is_hip: a HIP build; reinst_on: the kperf entry hip.graph_reinst is on. Other backends keep the update (their runtimes are not covered
// by the gfx1103 finding).
static inline bool ggml_cuda_graph_exec_update_allowed(bool is_hip, bool reinst_on) {
    return !is_hip || !reinst_on;
}

static inline const char * ggml_cuda_graph_exec_action_name(ggml_cuda_graph_exec_action a) {
    switch (a) {
        case GGML_CUDA_GRAPH_EXEC_NEW:     return "new";
        case GGML_CUDA_GRAPH_EXEC_UPDATE:  return "update";
        case GGML_CUDA_GRAPH_EXEC_REPLACE: return "replace";
    }
    return "?";
}

// the action named in the trace line of hip.graph_reinst: an update that failed and instantiated again is "update-failed"
static inline const char * ggml_cuda_graph_exec_trace_label(ggml_cuda_graph_exec_action a, bool updated) {
    return a == GGML_CUDA_GRAPH_EXEC_UPDATE && !updated ? "update-failed" : ggml_cuda_graph_exec_action_name(a);
}

// the trace line of hip.graph_reinst for the end of the capture of chunk idx. The caller logs it after the chunk is launched and its
// captured graph destroyed. A log callback may throw (ggml_log_internal passes the exception on); the line is then lost and the exception
// stays here: leaving the graph compute at that point would leave the capture counter raised (the destruction of any backend context
// then waits for it) and the key with executables of two captures, which the next equal call replays. Returns whether it was logged.
static inline bool ggml_cuda_graph_exec_trace(ggml_cuda_graph_exec_action a, bool updated, size_t idx, size_t n_graph_nodes,
                                              int64_t t_us) {
    try {
        GGML_LOG_INFO("HIP_GRAPH_REINST %s chunk %zu graph_nodes %zu us %lld\n", ggml_cuda_graph_exec_trace_label(a, updated), idx,
                      n_graph_nodes, (long long) t_us);
    } catch (...) {
        return false;
    }
    return true;
}
