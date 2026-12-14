#pragma once

// qwen4.qsa_ws_alloc, host only (no HIP), so that a CPU test (test-qwen4-qsa-ws-grant) checks the same functions as the HIP backend: a QSA
// op with the workspace flag is allocated with its workspace behind its output. When the HIP buffer allocates the output (init_tensor) it
// records what it granted: the address of the output and the bytes of the allocation, so the end of the output's own suballocation. A
// launch takes the workspace tail only if it fits in that record - never in a size computed again from the descriptor at the launch,
// which may have changed since the allocation (op params, shapes). A record lives only as long as the allocation it describes
// (qwen4_qsa_ws_grants).

#include <cstddef>
#include <cstdint>
#include <map>

// the alignment of the workspace tail (as a pool buffer); the output itself starts at the alignment of the buffer type only
constexpr size_t QWEN4_QSA_WS_ALIGN = 256;

// the bytes the buffer type adds to the allocation of an output with a workspace of ws bytes behind it (0: no workspace)
static inline size_t qwen4_qsa_ws_alloc_extra(size_t ws) {
    return ws > 0 ? QWEN4_QSA_WS_ALIGN + ws : 0;
}

// what an allocation granted to an output (taken when the buffer allocated it)
struct qwen4_qsa_ws_record {
    uintptr_t data  = 0; // the address of the output
    size_t    alloc = 0; // the bytes of the allocation (the size of the buffer type, workspace included)
};

// nullptr and ptr = the start of the workspace when a launch of ws bytes fits in the record rec (nullptr: none) of an output now at
// data_now with nbytes_now bytes, in a buffer [buf_base, buf_base + buf_size); else why not (ptr 0). Every sum is checked for overflow.
static inline const char * qwen4_qsa_ws_tail_check(const qwen4_qsa_ws_record * rec, uintptr_t data_now, size_t nbytes_now, size_t ws,
        uintptr_t buf_base, size_t buf_size, uintptr_t & ptr) {
    ptr = 0;
    if (rec == nullptr) {
        return "no record of a grant for the output";
    }
    if (rec->data != data_now) {
        return "the output is not where the grant put it";
    }
    if (buf_size > UINTPTR_MAX - buf_base || rec->alloc > UINTPTR_MAX - rec->data) {
        return "the grant or the buffer overflows the address range";
    }
    const uintptr_t end = rec->data + rec->alloc;      // the end of the output's own suballocation
    if (rec->data < buf_base || end > buf_base + buf_size) {
        return "the grant is not inside the buffer of the output";
    }
    if (nbytes_now > rec->alloc) {
        return "the output is larger than the grant";
    }
    const uintptr_t out_end = data_now + nbytes_now;
    if (out_end > UINTPTR_MAX - (QWEN4_QSA_WS_ALIGN - 1)) {
        return "the output overflows the address range";
    }
    const uintptr_t p = (out_end + QWEN4_QSA_WS_ALIGN - 1) / QWEN4_QSA_WS_ALIGN * QWEN4_QSA_WS_ALIGN;
    if (p > end || ws > end - p) {
        return "the workspace of the launch is larger than the one in the grant";
    }
    ptr = p;
    return nullptr;
}

// the grants recorded by one buffer, by tensor (the address of its descriptor), for the current allocation epoch of the buffer:
//   reset  - the buffer is reset (ggml_backend_buffer_reset; the graph allocator resets every buffer before it allocates a graph): every
//            grant is retired, the tensors of that epoch may be placed elsewhere now
//   bind   - the buffer allocates a tensor or a view (init_tensor; the graph allocator or a direct ggml_backend_tensor_alloc): the record
//            of that descriptor is retired, then a fresh one is taken if this allocation granted the workspace
//   miss   - a launch finds no record (none taken in this epoch, retired, or not stored): it takes the workspace from the pool
//   failed - the record could not be stored (the map could not allocate): no record, bind returns why; the launch takes the pool
struct qwen4_qsa_ws_grants {
    std::map<const void *, qwen4_qsa_ws_record> by_tensor;

    void reset() noexcept {
        by_tensor.clear();
    }

    // nullptr, or why the grant of a granted tensor is not recorded
    const char * bind(const void * tensor, bool granted, uintptr_t data, size_t alloc) noexcept {
        by_tensor.erase(tensor);
        if (!granted) {
            return nullptr;
        }
        try {
            by_tensor.emplace(tensor, qwen4_qsa_ws_record { data, alloc });
        } catch (...) {
            return "the record of the grant could not be stored";
        }
        return nullptr;
    }

    const qwen4_qsa_ws_record * find(const void * tensor) const noexcept {
        const auto it = by_tensor.find(tensor);
        return it != by_tensor.end() ? &it->second : nullptr;
    }
};
