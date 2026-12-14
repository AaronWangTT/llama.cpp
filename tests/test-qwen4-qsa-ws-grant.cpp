// The workspace grant of a QSA op (ggml-cuda/qwen4-qsa-ws-grant.h), on the CPU (addresses only, nothing is allocated): the record a buffer
// takes when it allocates an output with its workspace, and the check of a launch against it. A qwen4.qsa_tok op (the host plan of its
// launch, ggml-cuda/qwen4-qsa-tok-op.h) is granted its workspace; then its op params change (a larger list stride, so a larger plan)
// and the launch must not take the tail although a size computed again from the changed descriptor would fit (the check of the code
// before the record, reproduced here, accepts it). Also: the same and a smaller launch fit, an exact fit, no record, a moved output, a
// grant outside its buffer, an output larger than its grant, sums near the end of the address range, the bytes the buffer type adds.
// The grants of a buffer live for one allocation epoch (qwen4_qsa_ws_grants): a host buffer type with the hooks of the HIP buffer
// (init_tensor binds, reset retires) under the graph allocator - two graphs with other descriptors in one buffer keep only the grants
// of the graph allocated last, a launch of the other one finds no record, the first graph allocated again takes fresh grants; a
// direct allocation of the same tensor at another address replaces its record; a record that cannot be stored (operator new fails)
// is a named refusal and leaves no record. Prints PASS / FAIL per check and the totals; rc 1 on a failed check.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-backend-impl.h"
#include "ggml-qwen4-qsa.h"
#include "ggml-cuda/qwen4-qsa-tok-op.h"
#include "ggml-cuda/qwen4-qsa-ws-grant.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <new>
#include <string>
#include <vector>

// every operator new of the process fails while fail_new is set
static bool fail_new = false;

void * operator new(size_t n) {
    if (fail_new) {
        throw std::bad_alloc();
    }
    void * p = malloc(n > 0 ? n : 1);
    if (p == nullptr) {
        throw std::bad_alloc();
    }
    return p;
}

void operator delete(void * p) noexcept {
    free(p);
}

void operator delete(void * p, size_t) noexcept {
    free(p);
}

// a host buffer with the grant hooks of the HIP buffer: init_tensor binds (a node of the graph stands for a QSA op with the flag and
// is granted its nbytes), reset retires
struct fake_buf {
    std::vector<uint8_t>  mem;
    qwen4_qsa_ws_grants   grants;
    int                   n_reset = 0;
};
static int fake_n_alloc = 0;

static void fake_free(ggml_backend_buffer_t b) {
    delete (fake_buf *) b->context;
}
static void * fake_base(ggml_backend_buffer_t b) {
    return ((fake_buf *) b->context)->mem.data();
}
static ggml_status fake_init(ggml_backend_buffer_t b, ggml_tensor * t) {
    auto * fb = (fake_buf *) b->context;
    const bool granted = t->view_src == nullptr && t->op != GGML_OP_NONE;
    fb->grants.bind(t, granted, (uintptr_t) t->data, granted ? ggml_nbytes(t) : 0); // as the HIP buffer: no record, the launch takes the pool
    return GGML_STATUS_SUCCESS;
}
static void fake_clear(ggml_backend_buffer_t, uint8_t) {
}
static void fake_reset(ggml_backend_buffer_t b) {
    auto * fb = (fake_buf *) b->context;
    fb->n_reset++;
    fb->grants.reset();
}
static const char * fake_buft_name(ggml_backend_buffer_type_t) {
    return "fake";
}
static ggml_backend_buffer_t fake_alloc(ggml_backend_buffer_type_t buft, size_t size) {
    fake_n_alloc++;
    auto * fb = new fake_buf;
    fb->mem.resize(size);
    ggml_backend_buffer_i iface = {};
    iface.free_buffer = fake_free;
    iface.get_base    = fake_base;
    iface.init_tensor = fake_init;
    iface.clear       = fake_clear;
    iface.reset       = fake_reset;
    return ggml_backend_buffer_init(buft, iface, fb, size);
}
static size_t fake_align(ggml_backend_buffer_type_t) {
    return 32;
}

static int n_fail = 0;
static int n_pass = 0;

static void check(bool ok, const std::string & what, const std::string & detail = "") {
    printf("%s %s%s%s\n", ok ? "PASS" : "FAIL", what.c_str(), detail.empty() ? "" : " | ", detail.c_str());
    (ok ? n_pass : n_fail)++;
}

// the check of the launch before the record (qwen4_qsa_ws_tail): the allocation size computed again from the descriptor at the
// launch (alloc_now), the tail after the output, the buffer end
static bool old_tail_ok(uintptr_t data, size_t nbytes, size_t ws, size_t alloc_now, uintptr_t buf_end) {
    const uintptr_t ptr = (data + nbytes + QWEN4_QSA_WS_ALIGN - 1) / QWEN4_QSA_WS_ALIGN * QWEN4_QSA_WS_ALIGN;
    return !(ptr + ws > data + alloc_now) && !(data + alloc_now > buf_end);
}

int main() {
    const size_t mem = ggml_tensor_overhead() * 32;
    ggml_init_params ip = { mem, nullptr, /*no_alloc =*/ true };
    ggml_context * ctx = ggml_init(ip);

    // a SCORED Form S call of 7 tokens (Q8_0, 9000 cells, 2048 pools, 512 picks), the list stride of the plan
    const int D = 256, NH = 16, NHKV = 2, KPOOL = 4, NTAIL = 3, T = 7, NKV = 9000, NPOOL = 2048, NTOP = 512;
    ggml_tensor * q  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, NH, T);
    ggml_tensor * k  = ggml_new_tensor_3d(ctx, GGML_TYPE_Q8_0, D, NHKV, NKV);
    ggml_tensor * v  = ggml_new_tensor_3d(ctx, GGML_TYPE_Q8_0, D, NHKV, NKV);
    ggml_tensor * pr = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 2, T);
    ggml_tensor * pi = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, KPOOL, NPOOL);
    ggml_tensor * ti = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, NTAIL, T);
    ggml_tensor * tk = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, NTOP, T);
    const int32_t np0 = (KPOOL*NTOP + NTAIL + 15)/16*16;
    ggml_tensor * op = ggml_qwen4_try_qsa_tok(ctx, q, k, v, pr, pi, ti, tk, GGML_QWEN4_QSA_TOK_SCORED, QWEN4_QSA_TOK_FORM_SM,
        QWEN4_QSA_TOK_BUILDER_V4, NTOP, np0, 0.0625f);
    if (op == nullptr || ggml_get_op_params_i32(op, ggml_qwen4_qsa_tok_slot_ws) != ggml_qwen4_qsa_ws_flag) {
        check(false, "setup", "no qwen4.qsa_tok op with the workspace flag (qwen4.qsa_ws_alloc on?)");
        printf("test-qwen4-qsa-ws-grant: %d checks, %d failed\n", n_pass + n_fail, n_fail);
        return 1;
    }
    const size_t nbytes = ggml_nbytes(op);
    const size_t ws0    = (size_t) qwen4_qsa_tok_op_ws_bytes(op);

    // the grant at the allocation: the size of the buffer type then, in a buffer with room after it
    const uintptr_t base   = 0x10000000;
    const size_t    bsize  = 1u << 28;
    const uintptr_t data   = base + 0x100000;
    const size_t    alloc0 = nbytes + qwen4_qsa_ws_alloc_extra(ws0);
    const qwen4_qsa_ws_record rec = { data, alloc0 };
    ggml_set_op_params_i32(op, ggml_qwen4_qsa_tok_slot_ws, ggml_qwen4_qsa_ws_granted);

    check(ws0 > 0 && alloc0 > nbytes + ws0, "setup", "ws " + std::to_string(ws0) + ", alloc " + std::to_string(alloc0));

    uintptr_t ptr = 1;
    const char * why = qwen4_qsa_ws_tail_check(&rec, data, nbytes, ws0, base, bsize, ptr);
    check(why == nullptr && ptr % QWEN4_QSA_WS_ALIGN == 0 && ptr >= data + nbytes && ptr + ws0 <= data + alloc0, "grant-fits",
        why ? why : "ptr - data " + std::to_string(ptr - data));

    // the descriptor changes after the grant: a larger list stride, so the plan of the launch needs more workspace
    ggml_set_op_params_i32(op, ggml_qwen4_qsa_tok_slot_n_pack, np0 + 64);
    const size_t ws1       = (size_t) qwen4_qsa_tok_op_ws_bytes(op);
    const size_t alloc_now = nbytes + qwen4_qsa_ws_alloc_extra(ws1);
    check(ws1 > ws0, "changed-grows", std::to_string(ws0) + " -> " + std::to_string(ws1));
    ptr = 1;
    why = qwen4_qsa_ws_tail_check(&rec, data, nbytes, ws1, base, bsize, ptr);
    check(why != nullptr && ptr == 0, "changed-refused", why ? why : "taken");
    check(old_tail_ok(data, nbytes, ws1, alloc_now, base + bsize), "changed-old-accepts",
        "the check before the record took the tail (the gap this record closes)");

    // a smaller launch fits; an exact fit; one byte more does not
    ggml_set_op_params_i32(op, ggml_qwen4_qsa_tok_slot_n_pack, np0);
    why = qwen4_qsa_ws_tail_check(&rec, data, nbytes, ws0 / 2, base, bsize, ptr);
    check(why == nullptr, "smaller-fits", why ? why : "");
    const uintptr_t p0 = (data + nbytes + QWEN4_QSA_WS_ALIGN - 1) / QWEN4_QSA_WS_ALIGN * QWEN4_QSA_WS_ALIGN;
    const size_t room = (size_t) (data + alloc0 - p0);
    why = qwen4_qsa_ws_tail_check(&rec, data, nbytes, room, base, bsize, ptr);
    const bool exact = why == nullptr && ptr == p0;
    why = qwen4_qsa_ws_tail_check(&rec, data, nbytes, room + 1, base, bsize, ptr);
    check(exact && why != nullptr && ptr == 0, "exact-fit", "room " + std::to_string(room));

    // no record; a moved output; a grant outside its buffer; an output larger than its grant
    why = qwen4_qsa_ws_tail_check(nullptr, data, nbytes, ws0, base, bsize, ptr);
    check(why != nullptr && ptr == 0, "no-record", why ? why : "taken");
    why = qwen4_qsa_ws_tail_check(&rec, data + QWEN4_QSA_WS_ALIGN, nbytes, ws0, base, bsize, ptr);
    check(why != nullptr && ptr == 0, "moved", why ? why : "taken");
    why = qwen4_qsa_ws_tail_check(&rec, data, nbytes, ws0, base, (size_t) (data - base) + alloc0 - 1, ptr);
    check(why != nullptr && ptr == 0, "outside-buffer", why ? why : "taken");
    const qwen4_qsa_ws_record before = { data, alloc0 };
    why = qwen4_qsa_ws_tail_check(&before, data, alloc0 + 1, 0, base, bsize, ptr);
    check(why != nullptr && ptr == 0, "output-larger", why ? why : "taken");
    // an output that does not end on the alignment: the tail starts at the next aligned address
    why = qwen4_qsa_ws_tail_check(&rec, data, nbytes - 4, ws0, base, bsize, ptr);
    check(why == nullptr && ptr == data + nbytes && ptr % QWEN4_QSA_WS_ALIGN == 0, "unaligned-out", why ? why : "ptr - data " + std::to_string(ptr - data));

    // sums near the end of the address range never wrap
    why = qwen4_qsa_ws_tail_check(&rec, data, nbytes, SIZE_MAX, base, bsize, ptr);
    check(why != nullptr && ptr == 0, "ws-max", why ? why : "taken");
    const qwen4_qsa_ws_record high = { UINTPTR_MAX - 1000, 2000 };
    why = qwen4_qsa_ws_tail_check(&high, UINTPTR_MAX - 1000, 100, 16, 0, SIZE_MAX, ptr);
    check(why != nullptr && ptr == 0, "record-wraps", why ? why : "taken");

    // the bytes the buffer type adds for a workspace (the alignment and the workspace, none without one)
    check(qwen4_qsa_ws_alloc_extra(0) == 0 && qwen4_qsa_ws_alloc_extra(1) == QWEN4_QSA_WS_ALIGN + 1 &&
          qwen4_qsa_ws_alloc_extra(ws0) == QWEN4_QSA_WS_ALIGN + ws0, "alloc-extra");

    ggml_free(ctx);

    // the grants of a buffer under the graph allocator: graph A (4 nodes) and graph B (2 nodes, smaller, so the same buffer), each in its
    // own context
    {
        ggml_backend_buffer_type fake_buft = {};
        fake_buft.iface.get_name      = fake_buft_name;
        fake_buft.iface.alloc_buffer  = fake_alloc;
        fake_buft.iface.get_alignment = fake_align;
        const auto graph_of = [](ggml_context * c, int n, std::vector<ggml_tensor *> & nodes) {
            ggml_cgraph * g = ggml_new_graph(c);
            ggml_tensor * x = ggml_new_tensor_1d(c, GGML_TYPE_F32, 1024);
            ggml_set_input(x);
            for (int i = 0; i < n; ++i) {
                x = ggml_scale(c, x, 2.0f);
                nodes.push_back(x);
            }
            ggml_set_output(x);
            ggml_build_forward_expand(g, x);
            return g;
        };
        ggml_init_params gp = { ggml_tensor_overhead() * 16 + ggml_graph_overhead(), nullptr, /*no_alloc =*/ true };
        ggml_context * ca = ggml_init(gp);
        ggml_context * cb = ggml_init(gp);
        std::vector<ggml_tensor *> na, nb;
        ggml_cgraph * ga = graph_of(ca, 4, na);
        ggml_cgraph * gb = graph_of(cb, 2, nb);
        ggml_gallocr_t galloc = ggml_gallocr_new(&fake_buft);

        const auto grants = [&]() -> fake_buf * {
            ggml_backend_buffer_t b = na.back()->buffer != nullptr ? na.back()->buffer : nb.back()->buffer;
            return b != nullptr ? (fake_buf *) b->context : nullptr;
        };
        const auto all_fresh = [](const fake_buf * fb, const std::vector<ggml_tensor *> & ts) {
            for (const ggml_tensor * t : ts) {
                const qwen4_qsa_ws_record * r = fb->grants.find(t);
                if (r == nullptr || r->data != (uintptr_t) t->data || t->data == nullptr) {
                    return false;
                }
            }
            return true;
        };

        const bool a_ok = ggml_gallocr_alloc_graph(galloc, ga);
        fake_buf * fb = grants();
        check(a_ok && fb != nullptr && fb->grants.by_tensor.size() == na.size() && all_fresh(fb, na), "epoch-a",
              fb ? std::to_string(fb->grants.by_tensor.size()) + " records" : "no buffer");

        const bool b_ok = ggml_gallocr_alloc_graph(galloc, gb);
        fb = (fake_buf *) nb.back()->buffer->context;
        bool a_gone = true;
        for (const ggml_tensor * t : na) {
            a_gone = a_gone && fb->grants.find(t) == nullptr;
        }
        check(b_ok && fake_n_alloc == 1 && fb->n_reset == 2 && fb->grants.by_tensor.size() == nb.size() && all_fresh(fb, nb) && a_gone,
              "epoch-b-only", std::to_string(fb->grants.by_tensor.size()) + " records, " + std::to_string(fake_n_alloc) + " buffers, " +
              std::to_string(fb->n_reset) + " resets");

        // a launch of graph A now: no record (not a record refused for another reason), the pool
        uintptr_t p = 1;
        const char * w = qwen4_qsa_ws_tail_check(fb->grants.find(na[0]), (uintptr_t) na[0]->data, ggml_nbytes(na[0]), 0,
            (uintptr_t) fb->mem.data(), fb->mem.size(), p);
        check(w != nullptr && std::string(w) == "no record of a grant for the output" && p == 0, "epoch-a-retired", w ? w : "taken");

        // graph A allocated again (its tensors lose their addresses first, as a cached graph of llama_context): fresh grants, B's retired
        for (ggml_tensor * t = ggml_get_first_tensor(ca); t != nullptr; t = ggml_get_next_tensor(ca, t)) {
            t->data   = nullptr;
            t->buffer = nullptr;
        }
        const bool a2_ok = ggml_gallocr_alloc_graph(galloc, ga);
        bool b_gone = true;
        for (const ggml_tensor * t : nb) {
            b_gone = b_gone && fb->grants.find(t) == nullptr;
        }
        check(a2_ok && fake_n_alloc == 1 && fb->grants.by_tensor.size() == na.size() && all_fresh(fb, na) && b_gone, "epoch-a-rebind",
              std::to_string(fb->grants.by_tensor.size()) + " records");

        ggml_gallocr_free(galloc);

        // a direct allocation (no graph allocator, no reset): the same tensor allocated again at another address replaces its record
        ggml_backend_buffer_t buf = ggml_backend_buft_alloc_buffer(&fake_buft, 1 << 16);
        auto * db = (fake_buf *) buf->context;
        ggml_tensor * t = nb[0];
        t->data   = nullptr;
        t->buffer = nullptr;
        ggml_backend_tensor_alloc(buf, t, (char *) ggml_backend_buffer_get_base(buf) + 256);
        t->data   = nullptr;
        t->buffer = nullptr;
        ggml_backend_tensor_alloc(buf, t, (char *) ggml_backend_buffer_get_base(buf) + 8192);
        const qwen4_qsa_ws_record * r = db->grants.find(t);
        check(db->grants.by_tensor.size() == 1 && r != nullptr && r->data == (uintptr_t) ggml_backend_buffer_get_base(buf) + 8192,
              "direct-rebind", r ? "data - base " + std::to_string(r->data - (uintptr_t) ggml_backend_buffer_get_base(buf)) : "no record");

        // a record that cannot be stored: a named refusal, and no record (not the one from before either)
        const char * why = nullptr;
        bool threw = false;
        fail_new = true;
        try {
            why = db->grants.bind(t, true, (uintptr_t) ggml_backend_buffer_get_base(buf) + 4096, 64);
        } catch (...) {
            threw = true;
        }
        fail_new = false;
        check(!threw && why != nullptr && std::string(why) == "the record of the grant could not be stored" && db->grants.find(t) == nullptr,
              "insert-fail", threw ? "threw" : why ? why : "stored");
        p = 1;
        w = qwen4_qsa_ws_tail_check(db->grants.find(t), (uintptr_t) t->data, ggml_nbytes(t), 0, (uintptr_t) ggml_backend_buffer_get_base(buf),
            ggml_backend_buffer_get_size(buf), p);
        check(w != nullptr && std::string(w) == "no record of a grant for the output" && p == 0, "insert-fail-pool", w ? w : "taken");
        // a tensor without a grant (an input) binds no record and drops the one from before
        db->grants.bind(t, true, (uintptr_t) t->data, 64);
        db->grants.bind(t, false, (uintptr_t) t->data, 0);
        check(db->grants.find(t) == nullptr, "bind-ungranted-retires");

        ggml_backend_buffer_free(buf);
        ggml_free(ca);
        ggml_free(cb);
    }

    printf("test-qwen4-qsa-ws-grant: %d checks, %d failed\n", n_pass + n_fail, n_fail);
    return n_fail == 0 ? 0 : 1;
}
