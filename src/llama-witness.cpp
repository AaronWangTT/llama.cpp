#include "llama-witness.h"

#include "ggml.h"
#include "ggml-backend.h"

#include <cstring>
#include <unordered_map>

#if !defined(_WIN32)
#include <dlfcn.h>
#endif

// the head of the op params of GGML_OP_CUSTOM and GGML_OP_MAP_CUSTOM1..3 as ggml_custom_4d, ggml_custom_inplace and ggml_map_custom1..3
// store it (ggml_custom_op_params and ggml_map_custom{1,2,3}_op_params of ggml-impl.h, one layout): the function, the task count and the
// user data; the parameters of the code that made the node follow it (the ops of qwen35 / qwen4 from word 8 on)
struct llama_witness_custom_head {
    ggml_custom_op_t fun;
    int              n_tasks;
    void           * userdata;
};

static_assert(sizeof(ggml_custom_op_t) == sizeof(void *), "the function of a custom op is read as an address");
static_assert(sizeof(llama_witness_custom_head) <= GGML_MAX_OP_PARAMS, "the head of a custom op fits into the op params");

// the op param words that the head covers, its padding included
static constexpr int llama_witness_custom_head_words = (int) ((sizeof(llama_witness_custom_head) + sizeof(int32_t) - 1) / sizeof(int32_t));

static bool llama_witness_is_custom(ggml_op op) {
    return op == GGML_OP_CUSTOM || op == GGML_OP_MAP_CUSTOM1 || op == GGML_OP_MAP_CUSTOM2 || op == GGML_OP_MAP_CUSTOM3;
}

llama_witness_digest llama_dispatch_witness_digest(ggml_cgraph * gf) {
    uint64_t topo  = 1469598103934665603ULL;
    uint64_t place = 1469598103934665603ULL;
    auto mix = [](uint64_t & h, uint64_t v) {
        for (int i = 0; i < 8; ++i) {
            h ^= (v >> (8*i)) & 0xff;
            h *= 1099511628211ULL;
        }
    };
    auto mix_str = [&](uint64_t & h, const char * str) {
        for (; str && *str; ++str) {
            h ^= (uint8_t) *str;
            h *= 1099511628211ULL;
        }
        mix(h, 0);
    };

    const int n_nodes = ggml_graph_n_nodes(gf);
    std::unordered_map<const ggml_tensor *, int> node_idx;
    for (int i = 0; i < n_nodes; ++i) {
        node_idx[ggml_graph_node(gf, i)] = i;
    }
    // the buffers by the order in which the walk meets them: two buffers of one type stay apart, and the ids do not depend on addresses
    std::unordered_map<ggml_backend_buffer_t, int> buf_idx;

    // an address that a custom op keeps in its op params (its function, its user data) by what does not depend on where the process
    // loaded its objects, never by its value: null; else, if it lies in a loaded object (dladdr), the file name of the object without
    // its directory and the offset of the address from the start of the object, the same in every process of one build; else (the
    // heap, a stack, or no dladdr on the platform) only that it is not null. The identities of the addresses met are kept for the walk
    std::unordered_map<const void *, uint64_t> addr_ids;
    auto mix_addr = [&](const void * p) {
        if (p == nullptr) {
            mix(topo, 0);
            return;
        }
        auto it = addr_ids.find(p);
        if (it == addr_ids.end()) {
            uint64_t h = 1469598103934665603ULL;
            bool in_object = false;
#if !defined(_WIN32)
            Dl_info info;
            if (dladdr(p, &info) != 0 && info.dli_fbase != nullptr) {
                const char * name  = info.dli_fname != nullptr ? info.dli_fname : "";
                const char * slash = strrchr(name, '/');
                mix_str(h, slash != nullptr ? slash + 1 : name);
                mix(h, (uint64_t) ((const char *) p - (const char *) info.dli_fbase));
                in_object = true;
            }
#endif
            if (!in_object) {
                mix(h, UINT64_MAX);
            }
            it = addr_ids.emplace(p, h).first;
        }
        mix(topo, 1);
        mix(topo, it->second);
    };

    // shape of a tensor: op, type, ne, nb, op params; a source is named by its node index, else by its own shape and name (a leaf).
    // The op params of a custom op start with its head (function, task count, user data): the function and the user data are mixed
    // by mix_addr, the task count as it is, the padding of the head not at all; the words after the head as those of any other op
    auto mix_shape = [&](const ggml_tensor * t) {
        mix(topo, t->op);
        mix(topo, t->type);
        for (int d = 0; d < GGML_MAX_DIMS; ++d) {
            mix(topo, (uint64_t) t->ne[d]);
            mix(topo, (uint64_t) t->nb[d]);
        }
        int k0 = 0;
        if (llama_witness_is_custom(t->op)) {
            llama_witness_custom_head head;
            memcpy(&head, t->op_params, sizeof(head));
            const void * fun = nullptr;
            memcpy(&fun, &head.fun, sizeof(fun));
            mix_addr(fun);
            mix(topo, (uint32_t) head.n_tasks);
            mix_addr(head.userdata);
            k0 = llama_witness_custom_head_words;
        }
        for (int k = k0; k < GGML_MAX_OP_PARAMS / (int) sizeof(int32_t); ++k) {
            mix(topo, (uint32_t) t->op_params[k]);
        }
    };
    auto mix_edge = [&](const ggml_tensor * t) {
        if (t == nullptr) {
            mix(topo, UINT64_MAX);
            return;
        }
        const auto it = node_idx.find(t);
        if (it != node_idx.end()) {
            mix(topo, (uint64_t) it->second);
            return;
        }
        mix(topo, UINT64_MAX - 1);
        mix_shape(t);
        mix_str(topo, t->name);
    };
    auto mix_place = [&](const ggml_tensor * t) {
        if (t == nullptr || t->buffer == nullptr || t->data == nullptr) {
            mix(place, UINT64_MAX);
            return;
        }
        const auto ins = buf_idx.emplace(t->buffer, (int) buf_idx.size());
        mix(place, (uint64_t) ins.first->second);
        mix_str(place, ggml_backend_buffer_name(t->buffer));
        mix(place, (uint64_t) ((const char *) t->data - (const char *) ggml_backend_buffer_get_base(t->buffer)));
    };

    for (int i = 0; i < n_nodes; ++i) {
        const ggml_tensor * t = ggml_graph_node(gf, i);
        mix_shape(t);
        for (int j = 0; j < GGML_MAX_SRC; ++j) {
            mix_edge(t->src[j]);
        }
        mix_edge(t->view_src);
        mix(topo, (uint64_t) t->view_offs);
        mix_place(t);
        for (int j = 0; j < GGML_MAX_SRC; ++j) {
            mix_place(t->src[j]);
        }
    }

    llama_witness_digest digest;
    digest.topo   = topo;
    digest.place  = place;
    digest.n_bufs = buf_idx.size();
    return digest;
}
