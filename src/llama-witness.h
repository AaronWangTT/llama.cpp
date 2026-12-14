#pragma once

#include <cstddef>
#include <cstdint>

struct ggml_cgraph;

// GGML_DISPATCH_WITNESS: the digests of a graph in the witness line of its ubatch (llama_context::dispatch_witness), FNV-1a:
//   topo    the graph: op, type, ne, nb, op params and source edges of each node; a source that is not a node of the graph (a leaf) by
//           its own shape and name. The function and the user data that a custom op (GGML_OP_CUSTOM, GGML_OP_MAP_CUSTOM1..3) keeps
//           in its op params count by the object that holds them and the offset in it, not by their addresses: one graph gives one
//           topo in every process of one build
//   place   the placement: the buffer (by the order in which the walk meets it) and the offset in it of each node and source, which is
//           what the address checks of the backends read
//   n_bufs  the number of buffers the walk met
struct llama_witness_digest {
    uint64_t topo   = 0;
    uint64_t place  = 0;
    size_t   n_bufs = 0;
};

// throws std::bad_alloc when an allocation of its maps fails
llama_witness_digest llama_dispatch_witness_digest(ggml_cgraph * gf);
