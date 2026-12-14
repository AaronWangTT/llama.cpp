// The op qwen4.qsa_tok (ggml-qwen4-qsa.h) and the plan of its HIP launch (ggml-cuda/qwen4-qsa-tok-op.h), on the CPU (tensor shapes and
// op params only, nothing is computed):
//   - the constructor makes the op for SCORED (with picks and a builder) and ROWS_ONLY (no picks, builder -1) with the op params it was
//     given, and refuses every input that does not fit the layout of the op (named cases);
//   - the plan takes the shapes of every form of the op in both modes and gives the list shape, the form shape and the workspace of an
//     independent derivation; it refuses Om, unknown ids, a builder in ROWS_ONLY, and every shape that the builder, the dz list or the
//     form refuses, with the reason of that function and the plan untouched; it checks the op params and inputs itself (they are
//     changed after the op was made);
//   - the workspace behind the output (qwen4.qsa_ws_alloc): the op carries the flag, and the size the allocation, the grant and the
//     launch take is the size of the plan; 0 without the flag, for a refused op and for another op;
//   - the choice of the form, the builder and n_pack (ggml_qwen4_qsa_tok_choose) at the edges of its table, and every chosen call is
//     taken by the plan;
//   - with --off (run with GGML_KPERF_OFF=qwen4.qsa_tok) the entry and qwen4.qsa_tok_body are off and the constructor makes no op;
//   - with --ws-off (run with GGML_KPERF_OFF=qwen4.qsa_ws_alloc) the op has no flag and no workspace behind its output.
// Prints PASS / FAIL per check and the totals; rc 1 on a failed check.
#include "ggml.h"
#include "ggml-kperf.h"
#include "ggml-qwen4-qsa.h"
#include "ggml-cuda/qwen4-qsa-tok-op.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

static int n_fail = 0;
static int n_pass = 0;

static void check(bool ok, const std::string & what, const std::string & detail = "") {
    printf("%s %s%s%s\n", ok ? "PASS" : "FAIL", what.c_str(), detail.empty() ? "" : ": ", detail.c_str());
    (ok ? n_pass : n_fail)++;
}

static const int D = 256, NH = 16, NHKV = 2, KPOOL = 4, NTAIL = 3;

static int64_t pad16(int64_t n) {
    return (n + 15) / 16 * 16;
}

// the inputs of one op
struct op_in {
    ggml_tensor * q;
    ggml_tensor * k;
    ggml_tensor * v;
    ggml_tensor * pool_range;
    ggml_tensor * pool_idxs;
    ggml_tensor * tail_idxs;
    ggml_tensor * top_k;
};

struct shape {
    int64_t   n_tok;
    int64_t   n_kv;
    int64_t   n_pool;
    int64_t   n_top;
    ggml_type type;
    int64_t   kpool  = KPOOL;
    int64_t   n_tail = NTAIL;
    int64_t   n_head = NH;
    int64_t   n_head_kv = NHKV;
};

static op_in make_in(ggml_context * ctx, const shape & s, bool scored) {
    op_in in;
    in.q          = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, s.n_head, s.n_tok);
    in.k          = ggml_new_tensor_3d(ctx, s.type, D, s.n_head_kv, s.n_kv);
    in.v          = ggml_new_tensor_3d(ctx, s.type, D, s.n_head_kv, s.n_kv);
    in.pool_range = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 2, s.n_tok);
    in.pool_idxs  = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, s.kpool, s.n_pool);
    in.tail_idxs  = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, s.n_tail, s.n_tok);
    in.top_k      = scored ? ggml_new_tensor_2d(ctx, GGML_TYPE_I32, s.n_top, s.n_tok) : nullptr;
    return in;
}

static ggml_tensor * make_op(ggml_context * ctx, const op_in & in, int32_t mode, int32_t form, int32_t builder, int32_t n_top,
        int32_t n_pack, float scale = 0.0625f) {
    return ggml_qwen4_try_qsa_tok(ctx, in.q, in.k, in.v, in.pool_range, in.pool_idxs, in.tail_idxs, in.top_k, mode, form, builder,
        n_top, n_pack, scale);
}

static std::string str(const char * s) {
    return s ? s : "(null)";
}

int main(int argc, char ** argv) {
    const bool off    = argc > 1 && strcmp(argv[1], "--off") == 0;
    const bool ws_off = argc > 1 && strcmp(argv[1], "--ws-off") == 0;

    ggml_init_params ip = { ggml_tensor_overhead() * 4096, nullptr, /*no_alloc =*/ true };
    ggml_context * ctx = ggml_init(ip);

    const int32_t SC = GGML_QWEN4_QSA_TOK_SCORED, RO = GGML_QWEN4_QSA_TOK_ROWS_ONLY;
    const int32_t V4 = QWEN4_QSA_TOK_BUILDER_V4, BM = QWEN4_QSA_TOK_BUILDER_BM;

    if (off) {
        check(!ggml_qwen4_qsa_tok_enabled(), "off-entry qwen4.qsa_tok is off");
        check(!ggml_kperf_on(GGML_KPERF_QWEN4_QSA_TOK_BODY), "off-entry qwen4.qsa_tok_body is off with it");
        const shape s = { 7, 9000, 2048, 512, GGML_TYPE_Q8_0 };
        const int32_t np = (int32_t) pad16(KPOOL*512 + NTAIL);
        // the entry is the U25 switch of the graph (llama, test flag only): the op does not read it
        check(make_op(ctx, make_in(ctx, s, true), SC, QWEN4_QSA_TOK_FORM_SM, V4, 512, np) != nullptr, "off-ctor the SCORED op all the same");
        check(make_op(ctx, make_in(ctx, s, false), RO, QWEN4_QSA_TOK_FORM_SM, -1, 512, np) != nullptr, "off-ctor the ROWS_ONLY op all the same");
        ggml_free(ctx);
        printf("test-qwen4-qsa-tok-op --off: %d checks, %d failed\n", n_pass + n_fail, n_fail);
        return n_fail == 0 ? 0 : 1;
    }

    if (ws_off) {
        check(!ggml_kperf_on(GGML_KPERF_QWEN4_QSA_WS_ALLOC) && ggml_qwen4_qsa_tok_enabled(), "wsoff-entry qwen4.qsa_ws_alloc is off, qwen4.qsa_tok on");
        const shape s = { 7, 9000, 2048, 512, GGML_TYPE_Q8_0 };
        ggml_tensor * op = make_op(ctx, make_in(ctx, s, true), SC, QWEN4_QSA_TOK_FORM_SM, V4, 512, (int32_t) pad16(KPOOL*512 + NTAIL));
        qwen4_qsa_tok_op_plan p;
        check(op != nullptr && ggml_get_op_params_i32(op, ggml_qwen4_qsa_tok_slot_ws) == 0 && qwen4_qsa_tok_op_refusal(op, p) == nullptr &&
            qwen4_qsa_tok_op_ws_bytes(op) == 0, "wsoff-op no flag, no workspace behind the output");
        ggml_free(ctx);
        printf("test-qwen4-qsa-tok-op --ws-off: %d checks, %d failed\n", n_pass + n_fail, n_fail);
        return n_fail == 0 ? 0 : 1;
    }

    check(ggml_qwen4_qsa_tok_enabled() && ggml_kperf_on(GGML_KPERF_QWEN4_QSA_TOK_BODY) && ggml_kperf_on(GGML_KPERF_QWEN4_QSA_WS_ALLOC),
        "on-entry qwen4.qsa_tok, qwen4.qsa_tok_body and qwen4.qsa_ws_alloc are on");

    // ---- the constructor
    const shape s0 = { 7, 9000, 2048, 512, GGML_TYPE_Q8_0 };
    const int32_t np0 = (int32_t) pad16(KPOOL*512 + NTAIL);
    for (const bool scored : { true, false }) {
        const op_in in = make_in(ctx, s0, scored);
        const int32_t mode = scored ? SC : RO, builder = scored ? BM : -1;
        ggml_tensor * op = make_op(ctx, in, mode, QWEN4_QSA_TOK_FORM_PW, builder, 512, np0, 0.125f);
        const std::string name = scored ? "scored" : "rows";
        if (op == nullptr) {
            check(false, "ctor-take " + name, "no op");
            continue;
        }
        const bool srcs = op->src[0] == in.q && op->src[1] == in.k && op->src[2] == in.v && op->src[3] == in.pool_range &&
            op->src[4] == in.pool_idxs && op->src[5] == in.tail_idxs && op->src[6] == in.top_k;
        const bool out = op->type == GGML_TYPE_F32 && ggml_are_same_shape(op, in.q) && ggml_is_contiguous(op);
        check(ggml_qwen4_is_qsa_tok(op) && !ggml_qwen4_is_qsa_pfattn(op) && !ggml_qwen4_is_qsa_dec(op) && srcs && out,
            "ctor-take " + name, "the op, its inputs and its output");
        const bool params = ggml_get_op_params_i32(op, ggml_qwen4_qsa_tok_slot_mode) == mode &&
            ggml_get_op_params_i32(op, ggml_qwen4_qsa_tok_slot_form) == QWEN4_QSA_TOK_FORM_PW &&
            ggml_get_op_params_i32(op, ggml_qwen4_qsa_tok_slot_builder) == builder &&
            ggml_get_op_params_i32(op, ggml_qwen4_qsa_tok_slot_n_top) == 512 &&
            ggml_get_op_params_i32(op, ggml_qwen4_qsa_tok_slot_n_pack) == np0 &&
            ggml_get_op_params_f32(op, ggml_qwen4_qsa_tok_slot_scale) == 0.125f &&
            ggml_get_op_params_i32(op, ggml_qwen4_qsa_tok_slot_ws) == ggml_qwen4_qsa_ws_flag;
        check(params, "ctor-params " + name);
    }
    // a list of exactly kpool*n_top + n_tail entries is taken
    check(make_op(ctx, make_in(ctx, s0, true), SC, QWEN4_QSA_TOK_FORM_SM, V4, 512, KPOOL*512 + NTAIL) != nullptr, "ctor-take npack-exact");

    struct ctor_case {
        const char * name;
        bool         scored; // the inputs: with picks or not
        int32_t      mode, form, builder, n_top, n_pack;
        float        scale;
        void (*edit)(ggml_context *, op_in &);
    };
    const float fnan = NAN, finf = INFINITY;
    const std::vector<ctor_case> ctor_cases = {
        { "scored-no-topk",  false, SC, 1, V4, 512, np0, 0.1f, nullptr },
        { "rows-topk",       true,  RO, 1, -1, 512, np0, 0.1f, nullptr },
        { "mode-0",          false, 0,  1, -1, 512, np0, 0.1f, nullptr },
        { "mode-3",          true,  3,  1, V4, 512, np0, 0.1f, nullptr },
        { "scored-builder-neg", true, SC, 1, -1, 512, np0, 0.1f, nullptr },
        { "rows-builder-0",  false, RO, 1, 0,  512, np0, 0.1f, nullptr },
        { "form-neg",        true,  SC, -1, V4, 512, np0, 0.1f, nullptr },
        { "n_top-0",         false, RO, 1, -1, 0,   np0, 0.1f, nullptr },
        { "scale-nan",       true,  SC, 1, V4, 512, np0, fnan, nullptr },
        { "scale-inf",       true,  SC, 1, V4, 512, np0, finf, nullptr },
        { "npack-short",     true,  SC, 1, V4, 512, KPOOL*512 + NTAIL - 1, 0.1f, nullptr },
        { "topk-ntop",       true,  SC, 1, V4, 511, np0, 0.1f, nullptr },
        { "q-f16",           true,  SC, 1, V4, 512, np0, 0.1f, [](ggml_context * c, op_in & in) {
            in.q = ggml_new_tensor_3d(c, GGML_TYPE_F16, D, NH, 7); } },
        { "q-4d",            true,  SC, 1, V4, 512, np0, 0.1f, [](ggml_context * c, op_in & in) {
            in.q = ggml_new_tensor_4d(c, GGML_TYPE_F32, D, NH, 7, 2); } },
        { "q-noncont",       true,  SC, 1, V4, 512, np0, 0.1f, [](ggml_context * c, op_in & in) {
            in.q = ggml_permute(c, ggml_new_tensor_3d(c, GGML_TYPE_F32, D, 7, NH), 0, 2, 1, 3); } },
        { "kv-type",         true,  SC, 1, V4, 512, np0, 0.1f, [](ggml_context * c, op_in & in) {
            in.v = ggml_new_tensor_3d(c, GGML_TYPE_F16, D, NHKV, 9000); } },
        { "k-f32",           true,  SC, 1, V4, 512, np0, 0.1f, [](ggml_context * c, op_in & in) {
            in.k = ggml_new_tensor_3d(c, GGML_TYPE_F32, D, NHKV, 9000); in.v = ggml_new_tensor_3d(c, GGML_TYPE_F32, D, NHKV, 9000); } },
        { "k-d",             true,  SC, 1, V4, 512, np0, 0.1f, [](ggml_context * c, op_in & in) {
            in.k = ggml_new_tensor_3d(c, GGML_TYPE_Q8_0, 128, NHKV, 9000); in.v = ggml_new_tensor_3d(c, GGML_TYPE_Q8_0, 128, NHKV, 9000); } },
        { "kv-heads",        true,  SC, 1, V4, 512, np0, 0.1f, [](ggml_context * c, op_in & in) {
            in.k = ggml_new_tensor_3d(c, GGML_TYPE_Q8_0, D, 3, 9000); in.v = ggml_new_tensor_3d(c, GGML_TYPE_Q8_0, D, 3, 9000); } },
        { "k-4d",            true,  SC, 1, V4, 512, np0, 0.1f, [](ggml_context * c, op_in & in) {
            in.k = ggml_new_tensor_4d(c, GGML_TYPE_Q8_0, D, NHKV, 9000, 2); in.v = ggml_new_tensor_4d(c, GGML_TYPE_Q8_0, D, NHKV, 9000, 2); } },
        { "k-heads-strided", true,  SC, 1, V4, 512, np0, 0.1f, [](ggml_context * c, op_in & in) {
            ggml_tensor * b = ggml_new_tensor_3d(c, GGML_TYPE_F16, 2*D, NHKV, 9000);
            in.k = ggml_view_3d(c, b, D, NHKV, 9000, b->nb[1], b->nb[2], 0);
            in.v = ggml_view_3d(c, b, D, NHKV, 9000, b->nb[1], b->nb[2], 0); } },
        { "v-cells",         true,  SC, 1, V4, 512, np0, 0.1f, [](ggml_context * c, op_in & in) {
            in.v = ggml_new_tensor_3d(c, GGML_TYPE_Q8_0, D, NHKV, 8999); } },
        { "v-cell-stride",   true,  SC, 1, V4, 512, np0, 0.1f, [](ggml_context * c, op_in & in) {
            ggml_tensor * b = ggml_new_tensor_3d(c, GGML_TYPE_Q8_0, D, 2*NHKV, 9000);
            in.v = ggml_view_3d(c, b, D, NHKV, 9000, b->nb[1], b->nb[2], 0); } },
        { "range-shape",     true,  SC, 1, V4, 512, np0, 0.1f, [](ggml_context * c, op_in & in) {
            in.pool_range = ggml_new_tensor_2d(c, GGML_TYPE_I32, 3, 7); } },
        { "range-type",      true,  SC, 1, V4, 512, np0, 0.1f, [](ggml_context * c, op_in & in) {
            in.pool_range = ggml_new_tensor_2d(c, GGML_TYPE_F32, 2, 7); } },
        { "range-tok",       true,  SC, 1, V4, 512, np0, 0.1f, [](ggml_context * c, op_in & in) {
            in.pool_range = ggml_new_tensor_2d(c, GGML_TYPE_I32, 2, 8); } },
        { "pidx-type",       true,  SC, 1, V4, 512, np0, 0.1f, [](ggml_context * c, op_in & in) {
            in.pool_idxs = ggml_new_tensor_2d(c, GGML_TYPE_F32, KPOOL, 2048); } },
        { "pidx-3d",         true,  SC, 1, V4, 512, np0, 0.1f, [](ggml_context * c, op_in & in) {
            in.pool_idxs = ggml_new_tensor_3d(c, GGML_TYPE_I32, KPOOL, 2048, 2); } },
        { "tail-tok",        true,  SC, 1, V4, 512, np0, 0.1f, [](ggml_context * c, op_in & in) {
            in.tail_idxs = ggml_new_tensor_2d(c, GGML_TYPE_I32, NTAIL, 8); } },
        { "topk-tok",        true,  SC, 1, V4, 512, np0, 0.1f, [](ggml_context * c, op_in & in) {
            in.top_k = ggml_new_tensor_2d(c, GGML_TYPE_I32, 512, 8); } },
        { "topk-type",       true,  SC, 1, V4, 512, np0, 0.1f, [](ggml_context * c, op_in & in) {
            in.top_k = ggml_new_tensor_2d(c, GGML_TYPE_F32, 512, 7); } },
        { "q-missing",       true,  SC, 1, V4, 512, np0, 0.1f, [](ggml_context *, op_in & in) { in.q = nullptr; } },
        { "tail-missing",    false, RO, 1, -1, 512, np0, 0.1f, [](ggml_context *, op_in & in) { in.tail_idxs = nullptr; } },
        // kpool 2^33 and n_top INT32_MAX: the capacity product is past int64 (it would wrap below n_pack); refused by the bounds first
        { "capacity-overflow", true, SC, 1, V4, INT32_MAX, np0, 0.1f, [](ggml_context * c, op_in & in) {
            in.pool_idxs = ggml_new_tensor_2d(c, GGML_TYPE_I32, int64_t(1) << 33, 2048);
            in.top_k     = ggml_new_tensor_2d(c, GGML_TYPE_I32, INT32_MAX, 7); } },
    };
    for (const auto & cc : ctor_cases) {
        op_in in = make_in(ctx, s0, cc.scored);
        if (cc.edit) {
            cc.edit(ctx, in);
        }
        check(make_op(ctx, in, cc.mode, cc.form, cc.builder, cc.n_top, cc.n_pack, cc.scale) == nullptr, std::string("ctor-refuse ") + cc.name);
    }

    // ---- the plan of the launch
    struct plan_case {
        const char * name;
        shape        s;
        bool         scored;
        int32_t      form, builder;
    };
    const auto np = [](int64_t n_top, int64_t kpool = KPOOL, int64_t n_tail = NTAIL) { return (int32_t) pad16(kpool*n_top + n_tail); };
    const std::vector<plan_case> takes = {
        { "scored-FormS-q8-T7",    { 7,    9000,   2048,  512, GGML_TYPE_Q8_0 }, true,  QWEN4_QSA_TOK_FORM_SM,  V4 },
        { "scored-FormS-f16-T3",   { 3,    9000,   2048,  512, GGML_TYPE_F16  }, true,  QWEN4_QSA_TOK_FORM_SM,  V4 },
        { "scored-Yp1-T1-bm",      { 1,    300,    64,    64,  GGML_TYPE_Q8_0 }, true,  QWEN4_QSA_TOK_FORM_YP1, BM },
        { "scored-Yb2-T1",         { 1,    9000,   600,   512, GGML_TYPE_Q8_0 }, true,  QWEN4_QSA_TOK_FORM_YB2, V4 },
        { "scored-SW4-T4",         { 4,    9000,   2048,  512, GGML_TYPE_Q8_0 }, true,  QWEN4_QSA_TOK_FORM_SW4, V4 },
        { "scored-w2qBm-T64",      { 64,   20000,  5000,  512, GGML_TYPE_Q8_0 }, true,  QWEN4_QSA_TOK_FORM_W2,  V4 },
        { "scored-pwBm-T1024",     { 1024, 524288, 131072, 512, GGML_TYPE_Q8_0 }, true, QWEN4_QSA_TOK_FORM_PW,  V4 },
        { "scored-gf4n-T5-cap",    { 5,    4102,   1025,  512, GGML_TYPE_Q8_0 }, true,  QWEN4_QSA_TOK_FORM_GF,  V4 },
        { "rows-FormS-T6",         { 6,    2048,   512,   512, GGML_TYPE_Q8_0 }, false, QWEN4_QSA_TOK_FORM_SM,  -1 },
        { "rows-Yp1-T8",           { 8,    2048,   512,   512, GGML_TYPE_F16  }, false, QWEN4_QSA_TOK_FORM_YP1, -1 },
        { "rows-gf4n-T1024",       { 1024, 4096,   1024,  512, GGML_TYPE_Q8_0 }, false, QWEN4_QSA_TOK_FORM_GF,  -1 },
        { "rows-pwBm-T1024",       { 1024, 8192,   2048,  512, GGML_TYPE_Q8_0 }, false, QWEN4_QSA_TOK_FORM_PW,  -1 },
    };
    for (const auto & pc : takes) {
        const op_in in = make_in(ctx, pc.s, pc.scored);
        const int32_t n_pack = np(pc.s.n_top, pc.s.kpool, pc.s.n_tail);
        ggml_tensor * op = make_op(ctx, in, pc.scored ? SC : RO, pc.form, pc.builder, (int32_t) pc.s.n_top, n_pack, 0.0625f);
        if (op == nullptr) {
            check(false, std::string("plan-take ") + pc.name, "no op");
            continue;
        }
        qwen4_qsa_tok_op_plan p;
        const char * why = qwen4_qsa_tok_op_refusal(op, p);
        if (why != nullptr) {
            check(false, std::string("plan-take ") + pc.name, why);
            continue;
        }
        // the expected shapes, from the case alone
        const bool q8 = pc.s.type == GGML_TYPE_Q8_0;
        const qwen4_qsa_tok_shape el = { pc.s.n_tok, pc.s.n_kv, pc.s.n_pool, pc.s.kpool, pc.s.n_tail, pc.s.n_top, n_pack };
        qwen4_qsa_tok_f_shape ef;
        ef.n_tok = pc.s.n_tok; ef.n_head = NH; ef.n_head_kv = NHKV; ef.head_dim = D; ef.q8 = q8;
        ef.row_bytes = q8 ? 272 : 512; ef.cell_bytes = q8 ? 544 : 1024; ef.n_kv = pc.s.n_kv; ef.n_pack = n_pack;
        qwen4_qsa_tok_ws_layout ew;
        const char * ewhy = qwen4_qsa_tok_ws_plan(ef, (qwen4_qsa_tok_form) pc.form, ew);
        const bool list_ok = p.list.n_tok == el.n_tok && p.list.n_kv == el.n_kv && p.list.n_pool == el.n_pool && p.list.kpool == el.kpool &&
            p.list.n_tail == el.n_tail && p.list.n_top == el.n_top && p.list.n_pack == el.n_pack;
        const bool f_ok = p.f.n_tok == ef.n_tok && p.f.n_head == ef.n_head && p.f.n_head_kv == ef.n_head_kv && p.f.head_dim == ef.head_dim &&
            p.f.q8 == ef.q8 && p.f.row_bytes == ef.row_bytes && p.f.cell_bytes == ef.cell_bytes && p.f.n_kv == ef.n_kv && p.f.n_pack == ef.n_pack;
        const bool ws_ok = ewhy == nullptr && p.ws.rows == ew.rows && p.ws.n_t == ew.n_t && p.ws.fault == ew.fault && p.ws.cnt == ew.cnt &&
            p.ws.form == ew.form && p.ws.size == ew.size;
        const bool id_ok = p.mode == (pc.scored ? SC : RO) && p.form == pc.form && (!pc.scored || p.builder == pc.builder) && p.scale == 0.0625f;
        check(list_ok, std::string("plan-list ") + pc.name);
        check(f_ok, std::string("plan-form ") + pc.name);
        check(ws_ok, std::string("plan-ws ") + pc.name, "size " + std::to_string(p.ws.size));
        check(id_ok, std::string("plan-ids ") + pc.name);
        // the workspace behind the output: the size of the plan with the flag and once granted, 0 without the flag
        const int64_t b_flag = qwen4_qsa_tok_op_ws_bytes(op);
        ggml_set_op_params_i32(op, ggml_qwen4_qsa_tok_slot_ws, ggml_qwen4_qsa_ws_granted);
        const int64_t b_granted = qwen4_qsa_tok_op_ws_bytes(op);
        ggml_set_op_params_i32(op, ggml_qwen4_qsa_tok_slot_ws, 0);
        const int64_t b_none = qwen4_qsa_tok_op_ws_bytes(op);
        check(b_flag == p.ws.size && b_granted == p.ws.size && b_none == 0, std::string("ws-bytes ") + pc.name,
            std::to_string(b_flag) + " / " + std::to_string(b_granted) + " / " + std::to_string(b_none) + ", plan " + std::to_string(p.ws.size));
    }
    {
        // a refused op (Om) and another op have no workspace behind their output
        const shape s = { 7, 9000, 2048, 512, GGML_TYPE_Q8_0 };
        ggml_tensor * om = make_op(ctx, make_in(ctx, s, true), SC, QWEN4_QSA_TOK_FORM_OM, V4, 512, (int32_t) pad16(KPOOL*512 + NTAIL));
        check(om != nullptr && ggml_get_op_params_i32(om, ggml_qwen4_qsa_tok_slot_ws) == ggml_qwen4_qsa_ws_flag && qwen4_qsa_tok_op_ws_bytes(om) == 0,
            "ws-bytes refused-op");
        ggml_tensor * a = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 16);
        check(qwen4_qsa_tok_op_ws_bytes(ggml_add(ctx, a, a)) == 0, "ws-bytes other-op");
    }

    // refusals: the reason of the plan (or of the function it asks) and the plan untouched
    struct refuse_case {
        const char * name;
        shape        s;
        bool         scored;
        int32_t      form, builder;
        int32_t      n_pack;                 // 0: kpool*n_top + n_tail rounded up to 16
        void (*edit)(ggml_context *, ggml_tensor *); // changes the op after it was made
        const char * want;                   // the reason; nullptr: the reason of the function named in `from`
        int          from;                   // 1 the builder refusal, 2 the dz refusal, 3 the form refusal
    };
    const std::vector<refuse_case> refuses = {
        { "om-scored",        { 7, 9000, 2048, 512, GGML_TYPE_Q8_0 }, true,  QWEN4_QSA_TOK_FORM_OM, V4, 0, nullptr,
            "Om is the oracle of the tests, not a form of the op", 0 },
        { "om-rows",          { 6, 2048, 512, 512, GGML_TYPE_Q8_0 },  false, QWEN4_QSA_TOK_FORM_OM, -1, 0, nullptr,
            "Om is the oracle of the tests, not a form of the op", 0 },
        { "form-8",           { 7, 9000, 2048, 512, GGML_TYPE_Q8_0 }, true,  1, V4, 0, [](ggml_context *, ggml_tensor * op) {
            ggml_set_op_params_i32(op, ggml_qwen4_qsa_tok_slot_form, QWEN4_QSA_TOK_FORM_N); }, "unknown form", 0 },
        { "form-neg",         { 7, 9000, 2048, 512, GGML_TYPE_Q8_0 }, true,  1, V4, 0, [](ggml_context *, ggml_tensor * op) {
            ggml_set_op_params_i32(op, ggml_qwen4_qsa_tok_slot_form, -1); }, "unknown form", 0 },
        { "mode-0",           { 7, 9000, 2048, 512, GGML_TYPE_Q8_0 }, true,  1, V4, 0, [](ggml_context *, ggml_tensor * op) {
            ggml_set_op_params_i32(op, ggml_qwen4_qsa_tok_slot_mode, 0); }, "unknown list mode", 0 },
        { "mode-rows-picks",  { 7, 9000, 2048, 512, GGML_TYPE_Q8_0 }, true,  1, V4, 0, [](ggml_context *, ggml_tensor * op) {
            ggml_set_op_params_i32(op, ggml_qwen4_qsa_tok_slot_mode, GGML_QWEN4_QSA_TOK_ROWS_ONLY); }, "ROWS_ONLY with picks", 0 },
        { "mode-scored-nopicks", { 6, 2048, 512, 512, GGML_TYPE_Q8_0 }, false, 1, -1, 0, [](ggml_context *, ggml_tensor * op) {
            ggml_set_op_params_i32(op, ggml_qwen4_qsa_tok_slot_mode, GGML_QWEN4_QSA_TOK_SCORED); }, "SCORED without picks", 0 },
        { "q-missing",        { 7, 9000, 2048, 512, GGML_TYPE_Q8_0 }, true,  1, V4, 0, [](ggml_context *, ggml_tensor * op) {
            op->src[0] = nullptr; }, "an input is missing", 0 },
        { "not-the-op",       { 7, 9000, 2048, 512, GGML_TYPE_Q8_0 }, true,  1, V4, 0, [](ggml_context *, ggml_tensor * op) {
            ggml_custom_op_params p; std::memcpy(&p, op->op_params, sizeof(p)); p.fun = nullptr; std::memcpy(op->op_params, &p, sizeof(p)); },
            "not a qwen4.qsa_tok op", 0 },
        { "v-cell-stride",    { 7, 9000, 2048, 512, GGML_TYPE_Q8_0 }, true,  1, V4, 0, [](ggml_context *, ggml_tensor * op) {
            op->src[2]->nb[2] += 4; op->src[2]->nb[3] += 4; }, "v has another type, shape or strides than k", 0 },
        { "q-type",           { 7, 9000, 2048, 512, GGML_TYPE_Q8_0 }, true,  1, V4, 0, [](ggml_context *, ggml_tensor * op) {
            op->src[0]->type = GGML_TYPE_F16; }, "q is not F32 [D, n_head, n_tok] contiguous", 0 },
        { "dst-type",         { 7, 9000, 2048, 512, GGML_TYPE_Q8_0 }, true,  1, V4, 0, [](ggml_context *, ggml_tensor * op) {
            op->type = GGML_TYPE_F16; }, "the output is not F32 of the shape of q, contiguous", 0 },
        { "range-tok",        { 7, 9000, 2048, 512, GGML_TYPE_Q8_0 }, true,  1, V4, 0, [](ggml_context *, ggml_tensor * op) {
            op->src[3]->ne[1] = 6; }, "pool_range is not I32 [2, n_tok] contiguous", 0 },
        { "topk-ntop",        { 7, 9000, 2048, 512, GGML_TYPE_Q8_0 }, true,  1, V4, 0, [](ggml_context *, ggml_tensor * op) {
            ggml_set_op_params_i32(op, ggml_qwen4_qsa_tok_slot_n_top, 511); }, "top_k is not I32 [n_top, n_tok] contiguous", 0 },
        { "scale-nan",        { 7, 9000, 2048, 512, GGML_TYPE_Q8_0 }, true,  1, V4, 0, [](ggml_context *, ggml_tensor * op) {
            ggml_set_op_params_f32(op, ggml_qwen4_qsa_tok_slot_scale, NAN); }, "the scale is not finite", 0 },
        { "scale-inf-rows",   { 6, 2048, 512, 512, GGML_TYPE_Q8_0 },  false, 1, -1, 0, [](ggml_context *, ggml_tensor * op) {
            ggml_set_op_params_f32(op, ggml_qwen4_qsa_tok_slot_scale, -INFINITY); }, "the scale is not finite", 0 },
        { "scored-builder-2", { 7, 9000, 2048, 512, GGML_TYPE_Q8_0 }, true,  1, V4, 0, [](ggml_context *, ggml_tensor * op) {
            ggml_set_op_params_i32(op, ggml_qwen4_qsa_tok_slot_builder, 2); }, nullptr, 1 },
        { "scored-v4-ntop1025", { 7, 9000, 2048, 1025, GGML_TYPE_Q8_0 }, true, 1, V4, 0, nullptr, nullptr, 1 },
        { "scored-v4-npool2^21", { 7, 9000, 2097152, 512, GGML_TYPE_Q8_0 }, true, 1, V4, 0, nullptr, nullptr, 1 },
        { "scored-bm-npool262145", { 7, 9000, 262145, 512, GGML_TYPE_Q8_0 }, true, 1, BM, 0, nullptr, nullptr, 1 },
        { "scored-ntail33",   { 7, 9000, 2048, 512, GGML_TYPE_Q8_0, KPOOL, 33 }, true, 1, V4, 0, nullptr, nullptr, 1 },
        { "scored-kpool5",    { 7, 9000, 2048, 512, GGML_TYPE_Q8_0, 5 }, true, 1, V4, 0, nullptr, nullptr, 1 },
        { "scored-npack-short", { 7, 9000, 2048, 512, GGML_TYPE_Q8_0 }, true, 1, V4, 0, [](ggml_context *, ggml_tensor * op) {
            ggml_set_op_params_i32(op, ggml_qwen4_qsa_tok_slot_n_pack, KPOOL*512 + NTAIL - 1); }, nullptr, 1 },
        { "rows-builder-0",   { 6, 2048, 512, 512, GGML_TYPE_Q8_0 }, false, 1, -1, 0, [](ggml_context *, ggml_tensor * op) {
            ggml_set_op_params_i32(op, ggml_qwen4_qsa_tok_slot_builder, 0); }, "ROWS_ONLY takes no builder", 0 },
        { "rows-ntail33",     { 6, 2048, 512, 512, GGML_TYPE_Q8_0, KPOOL, 33 }, false, 1, -1, 0, nullptr, nullptr, 2 },
        { "rows-kpool5",      { 6, 2048, 512, 512, GGML_TYPE_Q8_0, 5 }, false, 1, -1, 0, nullptr, nullptr, 2 },
        { "rows-npack-short", { 6, 2048, 512, 512, GGML_TYPE_Q8_0 }, false, 1, -1, 0, [](ggml_context *, ggml_tensor * op) {
            ggml_set_op_params_i32(op, ggml_qwen4_qsa_tok_slot_n_pack, KPOOL*512 + NTAIL - 1); }, nullptr, 2 },
        { "y-T257",           { 257, 9000, 2048, 512, GGML_TYPE_Q8_0 }, true, QWEN4_QSA_TOK_FORM_YP1, V4, 0, nullptr, nullptr, 3 },
        { "y-npack-2051",     { 1, 9000, 2048, 512, GGML_TYPE_Q8_0 }, true, QWEN4_QSA_TOK_FORM_YB2, V4, KPOOL*512 + NTAIL, nullptr, nullptr, 3 },
        { "body-f16",         { 64, 9000, 2048, 512, GGML_TYPE_F16 }, true, QWEN4_QSA_TOK_FORM_W2, V4, 0, nullptr, nullptr, 3 },
        { "gf4n-kv4103",      { 5, 4103, 1025, 512, GGML_TYPE_Q8_0 }, true, QWEN4_QSA_TOK_FORM_GF, V4, 0, nullptr, nullptr, 3 },
        { "heads-8",          { 7, 9000, 2048, 512, GGML_TYPE_Q8_0, KPOOL, NTAIL, 8, 1 }, true, 1, V4, 0, nullptr, nullptr, 3 },
    };
    for (const auto & rc : refuses) {
        const op_in in = make_in(ctx, rc.s, rc.scored);
        const int32_t n_pack = rc.n_pack > 0 ? rc.n_pack : np(rc.s.n_top, rc.s.kpool, rc.s.n_tail);
        ggml_tensor * op = make_op(ctx, in, rc.scored ? SC : RO, rc.form, rc.builder, (int32_t) rc.s.n_top, n_pack, 0.0625f);
        if (op == nullptr) {
            check(false, std::string("plan-refuse ") + rc.name, "no op to refuse");
            continue;
        }
        if (rc.edit) {
            rc.edit(ctx, op);
        }
        // the reason of the function the plan must ask, from the case's own shapes
        std::string want = str(rc.want);
        if (rc.from != 0) {
            const int32_t pnp = ggml_get_op_params_i32(op, ggml_qwen4_qsa_tok_slot_n_pack);
            const qwen4_qsa_tok_shape ls = { rc.s.n_tok, rc.s.n_kv, rc.s.n_pool, rc.s.kpool, rc.s.n_tail, rc.s.n_top, pnp };
            qwen4_qsa_tok_f_shape fs;
            fs.n_tok = rc.s.n_tok; fs.n_head = rc.s.n_head; fs.n_head_kv = rc.s.n_head_kv; fs.head_dim = D;
            fs.q8 = rc.s.type == GGML_TYPE_Q8_0; fs.row_bytes = fs.q8 ? 272 : 512; fs.cell_bytes = fs.row_bytes*rc.s.n_head_kv;
            fs.n_kv = rc.s.n_kv; fs.n_pack = pnp;
            const char * w = rc.from == 1 ? qwen4_qsa_tok_build_refusal(ls, ggml_get_op_params_i32(op, ggml_qwen4_qsa_tok_slot_builder), true, true)
                           : rc.from == 2 ? qwen4_qsa_tok_dz_refusal(ls)
                           :                qwen4_qsa_tok_f_refusal(fs, rc.form);
            want = str(w);
            if (w == nullptr) {
                check(false, std::string("plan-refuse ") + rc.name, "the case is not refused by the function it names");
                continue;
            }
        }
        qwen4_qsa_tok_op_plan p;
        std::memset(&p, 0x5a, sizeof(p));
        qwen4_qsa_tok_op_plan p0;
        std::memcpy(&p0, &p, sizeof(p));
        const char * why = qwen4_qsa_tok_op_refusal(op, p);
        const bool same = std::memcmp(&p, &p0, sizeof(p)) == 0;
        check(why != nullptr && want == why && same, std::string("plan-refuse ") + rc.name, "got '" + str(why) + "', want '" + want + "'" +
            (same ? "" : ", the plan was written"));
    }

    // ---- the choice of the form
    struct choose_case {
        const char * name;
        int64_t      n_tok, n_kv, n_pool, n_top;
        bool         q8;
        int32_t      mode;
        bool         chosen;
        int32_t      form, builder, n_pack;
        int64_t      kpool = KPOOL, n_tail = NTAIL;
    };
    const int32_t NP512 = (int32_t) pad16(KPOOL*512 + NTAIL), NP64 = (int32_t) pad16(KPOOL*64 + NTAIL);
    const std::vector<choose_case> chooses = {
        { "T1-q8-deep-Yb2",     1,    9000,   2048,   512, true,  SC, true,  QWEN4_QSA_TOK_FORM_YB2, V4, NP512 },
        { "T1-q8-383-Yp1",      1,    300,    95,     95,  true,  SC, true,  QWEN4_QSA_TOK_FORM_YP1, BM, (int32_t) pad16(KPOOL*95 + NTAIL) },
        { "T1-q8-387-Yb2",      1,    300,    96,     96,  true,  SC, true,  QWEN4_QSA_TOK_FORM_YB2, BM, (int32_t) pad16(KPOOL*96 + NTAIL) },
        { "T1-q8-64pools-Yp1",  1,    300,    64,     64,  true,  SC, true,  QWEN4_QSA_TOK_FORM_YP1, BM, NP64 },
        { "T1-f16-Yp1",         1,    9000,   2048,   512, false, SC, true,  QWEN4_QSA_TOK_FORM_YP1, V4, NP512 },
        { "T2-Yp1",             2,    9000,   2048,   512, true,  SC, true,  QWEN4_QSA_TOK_FORM_YP1, V4, NP512 },
        { "T3-FormS",           3,    9000,   2048,   512, true,  SC, true,  QWEN4_QSA_TOK_FORM_SM,  V4, NP512 },
        { "T4-SW4",             4,    9000,   2048,   512, true,  SC, true,  QWEN4_QSA_TOK_FORM_SW4, V4, NP512 },
        { "T4-kv4102-SW4",      4,    4102,   1025,   512, true,  SC, true,  QWEN4_QSA_TOK_FORM_SW4, V4, NP512 },
        { "T5-kv4102-gf4n",     5,    4102,   1025,   512, true,  SC, true,  QWEN4_QSA_TOK_FORM_GF,  V4, NP512 },
        { "T5-kv4103-FormS",    5,    4103,   1025,   512, true,  SC, true,  QWEN4_QSA_TOK_FORM_SM,  V4, NP512 },
        { "T5-f16-kv4000-FormS", 5,   4000,   1000,   512, false, SC, true,  QWEN4_QSA_TOK_FORM_SM,  V4, NP512 },
        { "T16-FormS",          16,   9000,   2048,   512, true,  SC, true,  QWEN4_QSA_TOK_FORM_SM,  V4, NP512 },
        { "T17-w2qBm",          17,   9000,   2048,   512, true,  SC, true,  QWEN4_QSA_TOK_FORM_W2,  V4, NP512 },
        { "T31-w2qBm",          31,   9000,   2048,   512, true,  SC, true,  QWEN4_QSA_TOK_FORM_W2,  V4, NP512 },
        { "T32-pwBm",           32,   9000,   2048,   512, true,  SC, true,  QWEN4_QSA_TOK_FORM_PW,  V4, NP512 },
        { "T1024-deep-pwBm",    1024, 524288, 131072, 512, true,  SC, true,  QWEN4_QSA_TOK_FORM_PW,  V4, NP512 },
        { "rows-T1024-gf4n",    1024, 4096,   1024,   512, true,  RO, true,  QWEN4_QSA_TOK_FORM_GF,  -1, NP512 },
        { "rows-T6-deep-FormS", 6,    9000,   512,    512, true,  RO, true,  QWEN4_QSA_TOK_FORM_SM,  -1, NP512 },
        { "T17-f16-none",       17,   9000,   2048,   512, false, SC, false, 0, 0, 0 },
        { "ntop0-none",         7,    9000,   2048,   0,   true,  SC, false, 0, 0, 0 },
        { "kpool5-none",        7,    9000,   2048,   512, true,  SC, false, 0, 0, 0, 5 },
        { "mode0-none",         7,    9000,   2048,   512, true,  0,  false, 0, 0, 0 },
    };
    for (const auto & cc : chooses) {
        int32_t form = -7, builder = -7, n_pack = -7;
        const bool chosen = ggml_qwen4_qsa_tok_choose(cc.n_tok, cc.n_kv, cc.n_pool, cc.kpool, cc.n_tail, cc.n_top, cc.q8, cc.mode,
            &form, &builder, &n_pack);
        const bool same = chosen == cc.chosen && (!chosen || (form == cc.form && builder == cc.builder && n_pack == cc.n_pack)) &&
            (chosen || (form == -7 && builder == -7 && n_pack == -7));
        check(same, std::string("choose ") + cc.name, "chosen " + std::to_string(chosen) + " form " + std::to_string(form) + " builder " +
            std::to_string(builder) + " n_pack " + std::to_string(n_pack));
        if (!cc.chosen) {
            continue;
        }
        // the chosen call is taken by the plan of the launch
        const shape s = { cc.n_tok, cc.n_kv, cc.n_pool, cc.n_top, cc.q8 ? GGML_TYPE_Q8_0 : GGML_TYPE_F16 };
        ggml_tensor * op = make_op(ctx, make_in(ctx, s, cc.mode == SC), cc.mode, form, builder, (int32_t) cc.n_top, n_pack);
        qwen4_qsa_tok_op_plan p;
        const char * why = op ? qwen4_qsa_tok_op_refusal(op, p) : "no op";
        check(why == nullptr, std::string("choose-takes ") + cc.name, str(why));
    }

    ggml_free(ctx);
    printf("test-qwen4-qsa-tok-op: %d checks, %d failed\n", n_pass + n_fail, n_fail);
    return n_fail == 0 ? 0 : 1;
}
