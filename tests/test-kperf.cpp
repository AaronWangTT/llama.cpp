// Tests of the kperf table (ggml-kperf.h): defaults, GGML_KPERF_OFF, GGML_KPERF_ON, GGML_KPERF_TRACE, lossy entries, needs, unknown names, device-validated entries.
// The table reads the environment once per process, so every case runs in a child process.
#include "ggml-kperf.h"
#include "ggml-qwen4-prefill.h"

#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

#include <atomic>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <utility>
#include <vector>

struct test_case {
    const char *                                    name;
    std::vector<std::pair<const char *, const char *>> env;
    bool                                            aborts;
    // entries that must be on and off after the case
    std::vector<ggml_kperf>                         on;
    std::vector<ggml_kperf>                         off;
    std::vector<ggml_kperf>                         trace;
    const char *                                    describe_arch;
    const char *                                    describe_part; // must appear in the line of describe_arch
    const char *                                    model_arch = nullptr; // optional: call ggml_kperf_set_model(model_arch) before checks
    bool                                            device_ok  = true;    // the HIP backend found a gfx1103 device (the default case)
    const char *                                    warn_part  = nullptr; // must appear in the warnings of the table
    const char *                                    warn_none  = nullptr; // must not appear in the warnings of the table
    const char *                                    info_part  = nullptr; // must appear in the info lines of the table (the start-up line)
};

static std::string log_warn;
static std::string log_info;

static void log_warn_cb(ggml_log_level level, const char * text, void *) {
    if (level == GGML_LOG_LEVEL_WARN) {
        log_warn += text;
    } else if (level == GGML_LOG_LEVEL_INFO) {
        log_info += text;
    }
}

extern char ** environ;

// in the child: 0 if the table matches the case
static int run_case(const test_case & tc) {
    // no variable of the table from the caller
    std::vector<std::string> names;
    for (char ** e = environ; *e; ++e) {
        const std::string kv = *e;
        for (const char * prefix : { "GGML_KPERF_", "GGML_QWEN35_", "GGML_Q35MOE_", "GGML_HIP_", "GGML_QWEN4_" }) {
            if (kv.rfind(prefix, 0) == 0) {
                names.push_back(kv.substr(0, kv.find('=')));
            }
        }
    }
    for (const std::string & n : names) {
        unsetenv(n.c_str());
    }
    setenv("GGML_NO_BACKTRACE", "1", 1);
    for (const auto & e : tc.env) {
        setenv(e.first, e.second, 1);
    }
    ggml_log_set(log_warn_cb, nullptr);
    ggml_kperf_set_device_ok(tc.device_ok);
    if (tc.model_arch) {
        ggml_kperf_set_model(tc.model_arch);
    }
    int bad = 0;
    const bool eh_q8 = ggml_kperf_mtp_eh_q8_on();
    if (eh_q8 != (ggml_kperf_on(GGML_KPERF_QWEN4_MTP_EH_Q8) && ggml_kperf_on(GGML_KPERF_HIP_MMVQ_RDNA3))) {
        fprintf(stderr, "%s: unexpected paired Q8_0 projection selection\n", tc.name);
        bad++;
    }
    if (tc.model_arch) {
        for (int k = 0; k < GGML_KPERF_COUNT; ++k) {
            const bool a = ggml_kperf_on((ggml_kperf) k);
            const bool b = ggml_kperf_on_for((ggml_kperf) k, tc.model_arch);
            if (a != b) {
                fprintf(stderr, "%s: on(%s)=%d != on_for(%s)=%d\n", tc.name, ggml_kperf_name((ggml_kperf) k), int(a), tc.model_arch, int(b));
                bad++;
            }
        }
    }
    for (ggml_kperf k : tc.on) {
        if (!ggml_kperf_on(k)) {
            fprintf(stderr, "%s: %s should be on\n", tc.name, ggml_kperf_name(k));
            bad++;
        }
    }
    for (ggml_kperf k : tc.off) {
        if (ggml_kperf_on(k)) {
            fprintf(stderr, "%s: %s should be off\n", tc.name, ggml_kperf_name(k));
            bad++;
        }
    }
    for (int k = 0; k < GGML_KPERF_COUNT; ++k) {
        bool want = false;
        for (ggml_kperf t : tc.trace) {
            want |= t == k;
        }
        if (ggml_kperf_trace((ggml_kperf) k) != want) {
            fprintf(stderr, "%s: trace of %s should be %d\n", tc.name, ggml_kperf_name((ggml_kperf) k), int(want));
            bad++;
        }
    }
    if (tc.describe_arch) {
        char line[4096];
        ggml_kperf_describe(tc.describe_arch, line, sizeof(line));
        if (!strstr(line, tc.describe_part)) {
            fprintf(stderr, "%s: describe(%s) = '%s' has no '%s'\n", tc.name, tc.describe_arch, line, tc.describe_part);
            bad++;
        }
    }
    if (tc.warn_part && log_warn.find(tc.warn_part) == std::string::npos) {
        fprintf(stderr, "%s: the warnings '%s' have no '%s'\n", tc.name, log_warn.c_str(), tc.warn_part);
        bad++;
    }
    if (tc.warn_none && log_warn.find(tc.warn_none) != std::string::npos) {
        fprintf(stderr, "%s: the warnings '%s' have '%s'\n", tc.name, log_warn.c_str(), tc.warn_none);
        bad++;
    }
    if (tc.info_part && log_info.find(tc.info_part) == std::string::npos) {
        fprintf(stderr, "%s: the info lines '%s' have no '%s'\n", tc.name, log_info.c_str(), tc.info_part);
        bad++;
    }
    return bad == 0 ? 0 : 1;
}

static bool test_prefill_event() {
    ggml_tensor first = {}, post = {}, pre = {}, last = {};
    first.op = pre.op = GGML_OP_DSV4_HC_PRE;
    post.op = last.op = GGML_OP_DSV4_HC_POST;
    ggml_tensor * nodes[] = { &first, &post, &pre, &last };
    auto width = [&](int n) { first.ne[1] = pre.ne[1] = post.ne[2] = last.ne[2] = n; };
    auto match = [&](bool capture, bool concurrent, int stream) {
        return ggml_qwen4_prefill_event_tokens(nodes, 4, capture, concurrent, stream);
    };
    width(255);
    ggml_qwen4_mark_prefill_event(&first, &last, true, false);
    width(256);
    ggml_qwen4_mark_prefill_event(&first, &last, true, true);
    ggml_qwen4_mark_prefill_event(&first, &last, false, false);
    if (ggml_q35moe_fuse_marked(&first) || ggml_q35moe_fuse_marked(&last) || match(false, false, 0)) {
        return false;
    }
    ggml_qwen4_mark_prefill_event(&first, &last, true, false);
    if (match(false, false, 0) != 256 || match(true, false, 0) || match(false, true, 0) || match(false, false, 1) ||
            ggml_qwen4_prefill_event_tokens(nodes, 2, false, false, 0) || ggml_qwen4_prefill_event_tokens(nodes+2, 2, false, false, 0)) {
        return false;
    }
    width(1020);
    if (match(false, false, 0) != 1020) {
        return false;
    }
    post.ne[2] = 1;
    return !match(false, false, 0);
}

static bool test_ple_order() {
    ggml_context * ctx = ggml_init({ 16*ggml_tensor_overhead(), nullptr, true });
    if (!ctx) {
        return false;
    }
    ggml_tensor * wk = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, 2048, 8192);
    ggml_tensor * wv = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, 2048, 2048);
    ggml_tensor * x  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2048, 2048);
    ggml_tensor * k  = ggml_mul_mat(ctx, wk, x);
    ggml_tensor * v  = ggml_mul_mat(ctx, wv, x);
    auto mark = [&](int64_t piece) { return ggml_qwen4_mark_ple_pair(k, v, wk, wv, x, piece); };
    auto clean = [&]() { return !ggml_qwen4_ordered(k) && !ggml_qwen4_ordered(v); };
    bool ok = !mark(0) && !mark(1023) && !mark(1025) && !mark(2048) && !mark(INT64_MAX) && clean();

    // A transformed input, optional scale or precision override on just one side must leave both products unmarked.
    ggml_tensor other = *x;
    v->src[1] = &other;
    ok = ok && !mark(1024) && clean();
    v->src[1] = x;
    v->op = GGML_OP_MUL;
    ok = ok && !mark(1024) && clean();
    v->op = GGML_OP_MUL_MAT;
    ggml_prec_set_acc(k, GGML_PREC_F32);
    ok = ok && !mark(1024) && clean();
    ggml_prec_set_acc(k, GGML_PREC_UNDEFINED);
    wv->type = GGML_TYPE_F16;
    ok = ok && !mark(1024) && clean();
    wv->type = GGML_TYPE_BF16;
    v->nb[1] += sizeof(float);
    ok = ok && !mark(1024) && clean();
    v->nb[1] -= sizeof(float);
    v->op_params[ggml_qwen4_width_slot] = 1;
    ok = ok && !mark(1024) && clean() && v->op_params[ggml_qwen4_width_slot] == 1;
    v->op_params[ggml_qwen4_width_slot] = 0;
    ok = ok && mark(1024) && !mark(1024);
    for (auto * t : { k, v }) {
        ok = ok && ggml_qwen4_ordered(t) && t->op_params[ggml_qwen4_order_slot] == ggml_qwen4_ple_order_tag &&
             t->op_params[ggml_qwen4_width_slot] == 1024 && !ggml_q35moe_fuse_marked(t) &&
             !t->op_params[ggml_q35moe_fuse_entry_slot] && !t->op_params[ggml_q35moe_fuse_slot];
    }
    ggml_tensor * wq = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, 2048, 512);
    ggml_tensor * q = ggml_mul_mat(ctx, wq, x);
    ok = ok && !ggml_qwen4_mark_query(k, wk, x, 1024) && !ggml_qwen4_mark_query(q, wq, &other, 1024) &&
         !ggml_qwen4_mark_query(q, wq, x, 512) && !ggml_qwen4_ordered(q);
    ggml_prec_set_acc(q, GGML_PREC_F32);
    ok = ok && !ggml_qwen4_mark_query(q, wq, x, 1024);
    ggml_prec_set_acc(q, GGML_PREC_UNDEFINED);
    ok = ok && ggml_qwen4_mark_query(q, wq, x, 1024) && !ggml_qwen4_mark_query(q, wq, x, 1024) &&
         ggml_qwen4_ordered(q) && q->op_params[ggml_qwen4_order_slot] == ggml_qwen4_query_order_tag &&
         q->op_params[ggml_qwen4_width_slot] == 1024 && !ggml_q35moe_fuse_marked(q);

    ggml_tensor * wi = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, 2048, 128);
    ggml_tensor * tail = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2048, 2047);
    ggml_tensor * raw = ggml_mul_mat(ctx, wi, tail);
    ggml_tensor * tk = ggml_mul_mat(ctx, wk, tail);
    ggml_tensor * tv = ggml_mul_mat(ctx, wv, tail);
    ok = ok && !ggml_qwen4_mark_key(raw, wi, tail, 1024, 2048) && !ggml_qwen4_mark_key(raw, wi, tail, 1024, 2046) &&
         !ggml_qwen4_mark_query(raw, wi, tail, 1024) && ggml_qwen4_mark_key(raw, wi, tail, 1024, 2047) &&
         ggml_qwen4_ordered(raw) && raw->op_params[ggml_qwen4_order_slot] == ggml_qwen4_key_order_tag &&
         !ggml_qwen4_mark_key(raw, wi, tail, 1024, 2047) && !ggml_qwen4_mark_ple_pair(tk, tv, wk, wv, tail, 1024) &&
         ggml_qwen4_mark_ple_pair(tk, tv, wk, wv, tail, 1024, 2047) && ggml_qwen4_ordered(tk) && ggml_qwen4_ordered(tv);
    ggml_free(ctx);
    return ok;
}

int main() {
    if (!test_ple_order()) {
        fprintf(stderr, "PLE order guard mismatch\n");
        return 1;
    }
    if (!test_prefill_event()) {
        fprintf(stderr, "prefill event guard mismatch\n");
        return 1;
    }
    const std::vector<test_case> cases = {
        { "defaults", {}, false,
            { GGML_KPERF_HIP_MOE_NCOLS32, GGML_KPERF_HIP_MMQ_DENSE_ORDER, GGML_KPERF_HIP_MMQ_DENSE_PIPE, GGML_KPERF_QWEN35_GDN1, GGML_KPERF_QWEN35MOE_MTPSTORE,
              GGML_KPERF_QWEN35MOE_MTPSTORE_RESERVE,
              GGML_KPERF_HOST_LAZY_CLONE, GGML_KPERF_HOST_MASK_ROWS, GGML_KPERF_QWEN35_PFATTN, GGML_KPERF_QWEN35_PFVALU, GGML_KPERF_QWEN35_PFQPRE,
              GGML_KPERF_HOST_MASK_SEQPOS, GGML_KPERF_HOST_TOPK_FIRST, GGML_KPERF_QWEN35_GLUQ8, GGML_KPERF_QWEN35_QSHARE, GGML_KPERF_QWEN35_PFADDNORM,
              GGML_KPERF_HIP_MMQ_KQUANT_ORDER, GGML_KPERF_HOST_CKPT_REUSE, GGML_KPERF_HIP_INPUTS_N, GGML_KPERF_HOST_INPUT_DEFER,
              GGML_KPERF_HIP_MMQ_KQUANT_XS, GGML_KPERF_QWEN35_XS_SHORT },
            { GGML_KPERF_QWEN35_Q6K_MMQ }, {},
            "qwen35", "on 78: hip.moe_ncols32 hip.mmq_dense_order hip.mmq_kquant_order hip.mmq_dense_pipe hip.mmq_dense_fma hip.mmq_dense_valu hip.mmq_kquant_xs qwen35.mvshare" },
        { "trace dense up and SwiGLU", { { "GGML_KPERF_TRACE", "qwen35.upq8" } }, false,
            { GGML_KPERF_QWEN35_GLUQ8, GGML_KPERF_QWEN35_UPQ8 }, {}, { GGML_KPERF_QWEN35_UPQ8 },
            nullptr, nullptr, "qwen35" },
        { "dense up off preserves gluq8", { { "GGML_KPERF_OFF", "qwen35.upq8" } }, false,
            { GGML_KPERF_QWEN35_GLUQ8, GGML_KPERF_HIP_MMQ_KQUANT_XS, GGML_KPERF_QWEN35_XS_SPLIT }, { GGML_KPERF_QWEN35_UPQ8 }, {},
            "qwen35", "hip.graph_reinst qwen35.xs_split qwen35.pfslice qwen35.gdnpf_lds4 qwen35.gdnpf_conv qwen35.xs_dm4 qwen35.xs_dm5 qwen35.xs_pack qwen35.xs_roll5 qwen35.xs_vec6 qwen35.gnorm_ds4 qwen35.normq_ffn qwen35.normq_attn qwen35.agate_ds4 qwen35.gdnpf_small qwen35.xs_body qwen35.xs_narrow qwen35.xs_edge6 qwen35.xs_wide qwen35.xs_share qwen35.xs_bal144 qwen35.xs_bal160 qwen35.xs_dots qwen35.xs_stripe qwen35.pfplan qwen35.xs_short; off: qwen35.upq8 qwen35.upq8_tail;", "qwen35" },
        { "dense up needs gluq8", { { "GGML_KPERF_OFF", "qwen35.gluq8" } }, false,
            { GGML_KPERF_HIP_MMQ_KQUANT_XS }, { GGML_KPERF_QWEN35_GLUQ8, GGML_KPERF_QWEN35_UPQ8 }, {},
            "qwen35", "off: qwen35.gluq8 qwen35.upq8 qwen35.upq8_tail;", "qwen35" },
        { "dense up is not routed up", {}, false,
            { GGML_KPERF_QWEN35MOE_UPQ8 }, { GGML_KPERF_QWEN35_UPQ8 }, {}, nullptr, nullptr, "qwen4exp" },
        { "the qwen35 prompt entries can be turned off", { { "GGML_KPERF_OFF", "qwen35.gluq8,qwen35.qshare,qwen35.pfaddnorm" } }, false,
            { GGML_KPERF_QWEN35_PFATTN, GGML_KPERF_QWEN35MOE_GLUQ8, GGML_KPERF_QWEN35MOE_QSHARE, GGML_KPERF_QWEN35MOE_PFQ8 },
            { GGML_KPERF_QWEN35_GLUQ8, GGML_KPERF_QWEN35_UPQ8, GGML_KPERF_QWEN35_QSHARE, GGML_KPERF_QWEN35_PFADDNORM }, {},
            "qwen35", "on 71: hip.moe_ncols32 hip.mmq_dense_order hip.mmq_kquant_order hip.mmq_dense_pipe hip.mmq_dense_fma hip.mmq_dense_valu hip.mmq_kquant_xs qwen35.mvshare" },
        { "defaults of qwen35moe", {}, false,
            { GGML_KPERF_QWEN35MOE_PFATTN, GGML_KPERF_QWEN35MOE_PFVALU, GGML_KPERF_QWEN35MOE_PFOFFSET, GGML_KPERF_QWEN35MOE_FAGQA4_BURST, GGML_KPERF_QWEN35MOE_FA4VALU,
              GGML_KPERF_QWEN35MOE_FA4PIPE, GGML_KPERF_QWEN35MOE_MMIDS, GGML_KPERF_QWEN35MOE_GLUQ8, GGML_KPERF_QWEN35MOE_UPQ8, GGML_KPERF_QWEN35MOE_IDSHARE, GGML_KPERF_QWEN35MOE_PFQ8, GGML_KPERF_QWEN35MOE_FFNTAIL, GGML_KPERF_QWEN35MOE_FFNM_Q32,
              GGML_KPERF_QWEN35MOE_DECQ8, GGML_KPERF_QWEN35MOE_ADDNORM, GGML_KPERF_QWEN35MOE_ATTNPOST, GGML_KPERF_QWEN35MOE_SUMNORM, GGML_KPERF_QWEN35MOE_GDN_REPLAY,
              GGML_KPERF_QWEN35MOE_PFRES, GGML_KPERF_QWEN35MOE_SHGLUQ8, GGML_KPERF_QWEN35MOE_PREPN_LOAD,
              GGML_KPERF_QWEN35MOE_FA8Q8, GGML_KPERF_QWEN35MOE_PFQPRE, GGML_KPERF_QWEN35MOE_PFKEEP, GGML_KPERF_QWEN35MOE_PFSLICE, GGML_KPERF_QWEN35MOE_PFPLANAR, GGML_KPERF_QWEN35MOE_GDN8, GGML_KPERF_QWEN35MOE_MV8,
              GGML_KPERF_QWEN35MOE_PFATTNPOST, GGML_KPERF_QWEN35MOE_PFQ8_NOF32 }, {}, {},
            "qwen35moe", "on 93: hip.moe_ncols32 hip.mmq_dense_order hip.mmq_kquant_order hip.mmq_dense_pipe hip.mmq_dense_fma hip.mmq_dense_valu hip.mmq_kquant_xs qwen35moe.mvshare qwen35moe.mvsharen qwen35moe.mv8 qwen35moe.ba1 qwen35moe.ban" },
        { "pfoffset can be turned off", { { "GGML_KPERF_OFF", "qwen35moe.pfoffset" } }, false,
            { GGML_KPERF_QWEN35MOE_PFATTN, GGML_KPERF_QWEN35MOE_PFVALU }, { GGML_KPERF_QWEN35MOE_PFOFFSET }, {},
            "qwen35moe", "on 92: hip.moe_ncols32 hip.mmq_dense_order hip.mmq_kquant_order hip.mmq_dense_pipe hip.mmq_dense_fma hip.mmq_dense_valu hip.mmq_kquant_xs qwen35moe.mvshare" },
        { "pfres and shgluq8 can be turned off", { { "GGML_KPERF_OFF", "qwen35moe.pfres,qwen35moe.shgluq8" } }, false,
            { GGML_KPERF_QWEN35MOE_PFQ8, GGML_KPERF_QWEN35MOE_GLUQ8, GGML_KPERF_QWEN35_GLUQ8, GGML_KPERF_QWEN35MOE_ACTQ8 }, { GGML_KPERF_QWEN35MOE_PFRES, GGML_KPERF_QWEN35MOE_SHGLUQ8 }, {},
            "qwen35moe", "on 91: hip.moe_ncols32 hip.mmq_dense_order hip.mmq_kquant_order hip.mmq_dense_pipe hip.mmq_dense_fma hip.mmq_dense_valu hip.mmq_kquant_xs qwen35moe.mvshare" },
        { "pfq8 and ffntail can be turned off", { { "GGML_KPERF_OFF", "qwen35moe.pfq8,qwen35moe.ffntail" } }, false,
            { GGML_KPERF_QWEN35MOE_QSHARE, GGML_KPERF_QWEN35MOE_PFMMN },
            { GGML_KPERF_QWEN35MOE_PFQ8, GGML_KPERF_QWEN35MOE_FFNTAIL, GGML_KPERF_QWEN35MOE_PFATTNPOST, GGML_KPERF_QWEN35MOE_PFQ8_NOF32 }, {},
            "qwen35moe", "on 89: hip.moe_ncols32 hip.mmq_dense_order hip.mmq_kquant_order hip.mmq_dense_pipe hip.mmq_dense_fma hip.mmq_dense_valu hip.mmq_kquant_xs qwen35moe.mvshare" },
        { "decq8, addnorm, attnpost and sumnorm can be turned off", { { "GGML_KPERF_OFF", "qwen35moe.decq8,qwen35moe.addnorm,qwen35moe.attnpost,qwen35moe.sumnorm" } }, false,
            { GGML_KPERF_QWEN35MOE_FFNM, GGML_KPERF_QWEN35MOE_POSTN, GGML_KPERF_QWEN35MOE_MVSHAREN },
            { GGML_KPERF_QWEN35MOE_DECQ8, GGML_KPERF_QWEN35MOE_ADDNORM, GGML_KPERF_QWEN35MOE_ATTNPOST, GGML_KPERF_QWEN35MOE_SUMNORM }, {},
            "qwen35moe", "on 89: hip.moe_ncols32 hip.mmq_dense_order hip.mmq_kquant_order hip.mmq_dense_pipe hip.mmq_dense_fma hip.mmq_dense_valu hip.mmq_kquant_xs qwen35moe.mvshare" },
        { "mmq_kquant_order needs mmq_dense_order", { { "GGML_KPERF_OFF", "hip.mmq_dense_order" } }, false,
            { GGML_KPERF_HIP_MOE_NCOLS32, GGML_KPERF_HIP_MMQ_DENSE_PIPE }, { GGML_KPERF_HIP_MMQ_DENSE_ORDER, GGML_KPERF_HIP_MMQ_KQUANT_ORDER }, {},
            "qwen35moe", "on 91: hip.moe_ncols32 hip.mmq_dense_pipe hip.mmq_dense_fma hip.mmq_dense_valu hip.mmq_kquant_xs qwen35moe.mvshare" },
        { "hip.mmq_kquant_order can be turned off alone", { { "GGML_KPERF_OFF", "hip.mmq_kquant_order" } }, false,
            { GGML_KPERF_HIP_MMQ_DENSE_ORDER, GGML_KPERF_HIP_MMQ_DENSE_PIPE, GGML_KPERF_QWEN35_PFVALU }, { GGML_KPERF_HIP_MMQ_KQUANT_ORDER }, {},
            "qwen35", "on 77: hip.moe_ncols32 hip.mmq_dense_order hip.mmq_dense_pipe hip.mmq_dense_fma hip.mmq_dense_valu hip.mmq_kquant_xs qwen35.mvshare qwen35.prep1 qwen35.gdn1 qwen35.post1 qwen35.convpf qwen35.convpf_small qwen35.gdnpf qwen35.gdnpf_order qwen35.gdnpf_sync qwen35.convl2 qwen35.fagqa qwen35.fagqa4 qwen35.pfattn qwen35.pfvalu qwen35.pfqpre qwen35.gluq8 qwen35.qshare qwen35.pfaddnorm host.lazy_clone host.mask_rows host.mask_seqpos host.topk_first host.ckpt_reuse hip.inputs_n host.input_defer host.ckpt_prefill host.ckpt_pinned host.ckpt_pinned_flow host.state_bounce host.pcache_pool host.slot_io_pool host.tok_cache hip.sparse_wmma hip.fasparse_dec hip.mmvq_rdna3 hip.topk_rows hip.fa_rows_f16 host.replan_async host.upload_evict host.graph_cache host.prefetch_batch host.ckpt_staged host.prewarm hip.graph_reinst qwen35.upq8 qwen35.xs_split qwen35.pfslice qwen35.gdnpf_lds4 qwen35.gdnpf_conv qwen35.xs_dm4 qwen35.xs_dm5 qwen35.xs_pack qwen35.xs_roll5 qwen35.xs_vec6 qwen35.gnorm_ds4 qwen35.normq_ffn qwen35.normq_attn qwen35.agate_ds4 qwen35.gdnpf_small qwen35.xs_body qwen35.upq8_tail qwen35.xs_narrow qwen35.xs_edge6 qwen35.xs_wide qwen35.xs_share qwen35.xs_bal144 qwen35.xs_bal160 qwen35.xs_dots qwen35.xs_stripe qwen35.pfplan qwen35.xs_short; off: hip.mmq_kquant_order;" },
        { "hip.mmq_dense_pipe can be turned off", { { "GGML_KPERF_OFF", "hip.mmq_dense_pipe" } }, false,
            { GGML_KPERF_HIP_MOE_NCOLS32, GGML_KPERF_HIP_MMQ_DENSE_ORDER, GGML_KPERF_HIP_MMQ_KQUANT_ORDER, GGML_KPERF_HIP_MMQ_KQUANT_XS }, { GGML_KPERF_HIP_MMQ_DENSE_PIPE, GGML_KPERF_HIP_MMQ_DENSE_FMA, GGML_KPERF_HIP_MMQ_DENSE_VALU }, {},
            "qwen35moe", "on 90: hip.moe_ncols32 hip.mmq_dense_order hip.mmq_kquant_order hip.mmq_kquant_xs qwen35moe.mvshare" },
        { "hip.mmq_dense_fma can be turned off alone", { { "GGML_KPERF_OFF", "hip.mmq_dense_fma" } }, false,
            { GGML_KPERF_HIP_MMQ_DENSE_ORDER, GGML_KPERF_HIP_MMQ_DENSE_PIPE, GGML_KPERF_HIP_MMQ_KQUANT_XS }, { GGML_KPERF_HIP_MMQ_DENSE_FMA, GGML_KPERF_HIP_MMQ_DENSE_VALU }, {},
            "qwen35moe", "; off: hip.mmq_dense_fma hip.mmq_dense_valu;" },
        { "hip.mmq_dense_fma and hip.mmq_dense_valu are on for every architecture", {}, false,
            { GGML_KPERF_HIP_MMQ_DENSE_PIPE, GGML_KPERF_HIP_MMQ_DENSE_FMA, GGML_KPERF_HIP_MMQ_DENSE_VALU }, {}, {},
            "gpt-oss", "hip.mmq_dense_pipe hip.mmq_dense_fma hip.mmq_dense_valu",
            "gpt-oss" },
        { "hip.mmq_dense_valu can be turned off alone", { { "GGML_KPERF_OFF", "hip.mmq_dense_valu" } }, false,
            { GGML_KPERF_HIP_MMQ_DENSE_PIPE, GGML_KPERF_HIP_MMQ_DENSE_FMA, GGML_KPERF_HIP_MMQ_KQUANT_XS }, { GGML_KPERF_HIP_MMQ_DENSE_VALU }, {},
            "qwen4exp", "hip.mmq_dense_pipe hip.mmq_dense_fma hip.mmq_kquant_xs", "qwen4exp" },
        { "hip.mmq_dense_valu needs hip.mmq_dense_fma", { { "GGML_KPERF_OFF", "hip.mmq_dense_fma" } }, false,
            { GGML_KPERF_HIP_MMQ_DENSE_PIPE }, { GGML_KPERF_HIP_MMQ_DENSE_FMA, GGML_KPERF_HIP_MMQ_DENSE_VALU }, {},
            "qwen4exp", "; off: hip.mmq_dense_fma hip.mmq_dense_valu;", "qwen4exp" },
        { "qwen35moe.gdnpf_lds can be turned off, gdnpf_lds4 needs it", { { "GGML_KPERF_OFF", "qwen35moe.gdnpf_lds" } }, false,
            { GGML_KPERF_QWEN35MOE_GDNPF_ORDER, GGML_KPERF_QWEN35MOE_GDNPF_SYNC },
            { GGML_KPERF_QWEN35MOE_GDNPF_LDS, GGML_KPERF_QWEN35MOE_GDNPF_LDS4, GGML_KPERF_QWEN35MOE_GDNPF_CONV }, {},
            "qwen4exp", "; off: qwen35moe.gdnpf_lds qwen35moe.gdnpf_lds4 qwen35moe.gdnpf_conv qwen4.gdn_ring;",
            "qwen4exp" },
        { "qwen35moe.gdnpf_lds needs qwen35moe.gdnpf_sync", { { "GGML_KPERF_OFF", "qwen35moe.gdnpf_sync" } }, false,
            { GGML_KPERF_QWEN35MOE_GDNPF_ORDER },
            { GGML_KPERF_QWEN35MOE_GDNPF_SYNC, GGML_KPERF_QWEN35MOE_GDNPF_LDS, GGML_KPERF_QWEN35MOE_GDNPF_LDS4, GGML_KPERF_QWEN35MOE_GDNPF_CONV }, {},
            "qwen4exp", "; off: qwen35moe.gdnpf_sync qwen35moe.gdnpf_lds qwen35moe.gdnpf_lds4 qwen35moe.gdnpf_conv qwen4.gdn_ring;",
            "qwen4exp" },
        { "qwen35moe.gdnpf_lds4 can be turned off, gdnpf_conv needs it", { { "GGML_KPERF_OFF", "qwen35moe.gdnpf_lds4" } }, false,
            { GGML_KPERF_QWEN35MOE_GDNPF_SYNC, GGML_KPERF_QWEN35MOE_GDNPF_LDS }, { GGML_KPERF_QWEN35MOE_GDNPF_LDS4, GGML_KPERF_QWEN35MOE_GDNPF_CONV }, {},
            "qwen4exp", "; off: qwen35moe.gdnpf_lds4 qwen35moe.gdnpf_conv qwen4.gdn_ring;",
            "qwen4exp" },
        { "qwen4.gdn_ring needs qwen35moe.gdnpf_conv", { { "GGML_KPERF_OFF", "qwen35moe.gdnpf_conv" } }, false,
            { GGML_KPERF_QWEN35MOE_GDNPF_LDS4, GGML_KPERF_QWEN35MOE_CONVPF, GGML_KPERF_QWEN35MOE_CONVL2 },
            { GGML_KPERF_QWEN35MOE_GDNPF_CONV, GGML_KPERF_QWEN4_GDN_RING }, {},
            "qwen4exp", "; off: qwen35moe.gdnpf_conv qwen4.gdn_ring;",
            "qwen4exp" },
        { "qwen4.gdn_ring can be turned off alone", { { "GGML_KPERF_OFF", "qwen4.gdn_ring" } }, false,
            { GGML_KPERF_QWEN35MOE_GDNPF_CONV, GGML_KPERF_QWEN35MOE_PFQ8_NOF32 }, { GGML_KPERF_QWEN4_GDN_RING }, {},
            "qwen4exp", "; off: qwen4.gdn_ring;", "qwen4exp" },
        { "Qwen4 row panels do not apply to qwen35moe", {}, false,
            { GGML_KPERF_QWEN35MOE_EXPTAIL }, { GGML_KPERF_QWEN4_MOE_ROWS }, {}, nullptr, nullptr, "qwen35moe" },
        { "Qwen4 row panels can fall back independently", { { "GGML_KPERF_OFF", "qwen4.moe_rows" } }, false,
            { GGML_KPERF_QWEN35MOE_EXPTAIL, GGML_KPERF_QWEN4_DOWN_Q6, GGML_KPERF_QWEN4_PP_LAYOUT }, { GGML_KPERF_QWEN4_MOE_ROWS }, {}, "qwen4exp", "; off: qwen4.moe_rows;", "qwen4exp" },
        { "Qwen4 layout fallback keeps the base kernels", { { "GGML_KPERF_OFF", "qwen4.pp_layout" } }, false,
            { GGML_KPERF_QWEN4_MOE_ROWS, GGML_KPERF_QWEN4_DOWN_Q6, GGML_KPERF_QWEN4_GDN_RING, GGML_KPERF_QWEN4_HC_DOWN_FMA, GGML_KPERF_QWEN4_MTP_EH_Q8 },
            { GGML_KPERF_QWEN4_PP_LAYOUT }, {}, "qwen4exp", "; off: qwen4.pp_layout;", "qwen4exp" },
        { "Qwen4 prefill layouts exclude Qwen35MoE", {}, false,
            { GGML_KPERF_QWEN35MOE_EXPTAIL }, { GGML_KPERF_QWEN4_PP_LAYOUT }, {}, nullptr, nullptr, "qwen35moe" },
        { "Qwen4 row panels need expert tiles", { { "GGML_KPERF_OFF", "qwen35moe.exptail" } }, false,
            {}, { GGML_KPERF_QWEN4_MOE_ROWS, GGML_KPERF_QWEN4_DOWN_Q6 }, {}, nullptr, nullptr, "qwen4exp" },
        { "trace of Qwen4 row panels", { { "GGML_KPERF_TRACE", "qwen4.moe_rows" } }, false,
            { GGML_KPERF_QWEN4_MOE_ROWS }, {}, { GGML_KPERF_QWEN4_MOE_ROWS }, nullptr, nullptr, "qwen4exp" },
        { "qwen4.down_q6 opt-out keeps UPQ8", { { "GGML_KPERF_OFF", "qwen4.down_q6" } }, false,
            { GGML_KPERF_QWEN35MOE_UPQ8, GGML_KPERF_QWEN35MOE_IDSHARE }, { GGML_KPERF_QWEN4_DOWN_Q6 }, {},
            "qwen4exp", "; off: qwen4.down_q6;", "qwen4exp" },
        { "qwen4.down_q6 requires UPQ8", { { "GGML_KPERF_OFF", "qwen35moe.upq8" } }, false,
            { GGML_KPERF_QWEN35MOE_GLUQ8 }, { GGML_KPERF_QWEN35MOE_UPQ8, GGML_KPERF_QWEN4_DOWN_Q6 }, {},
            "qwen4exp", "; off: qwen35moe.upq8 qwen4.down_q6;", "qwen4exp" },
        { "trace of qwen4.down_q6", { { "GGML_KPERF_TRACE", "qwen4.down_q6" } }, false,
            { GGML_KPERF_QWEN4_DOWN_Q6 }, {}, { GGML_KPERF_QWEN4_DOWN_Q6 },
            "qwen4exp", "qwen4.down_q6 qwen4.hc_keep qwen4.hc_keep_few qwen4.hc_cols qwen4.hc_lo qwen4.hc_up_one qwen4.hc_lo_few qwen4.hc_up_few qwen4.router16 qwen4.moe_rows qwen4.pp_layout; off: none;", "qwen4exp" },
        { "no qwen4.down_q6 on qwen35moe", {}, false,
            { GGML_KPERF_QWEN35MOE_UPQ8 }, { GGML_KPERF_QWEN4_DOWN_Q6 }, {}, nullptr, nullptr, "qwen35moe" },
        { "trace of qwen4.gdn_ring", { { "GGML_KPERF_TRACE", "qwen4.gdn_ring" } }, false,
            { GGML_KPERF_QWEN4_GDN_RING }, {}, { GGML_KPERF_QWEN4_GDN_RING },
            "qwen4exp", "qwen4.gdn_ring qwen4.down_q6 qwen4.hc_keep qwen4.hc_keep_few qwen4.hc_cols qwen4.hc_lo qwen4.hc_up_one qwen4.hc_lo_few qwen4.hc_up_few qwen4.router16 qwen4.moe_rows qwen4.pp_layout; off: none;", "qwen4exp" },
        { "gdnpf_lds, gdnpf_lds4, gdnpf_conv and gdn_ring are off on qwen35moe", {}, false,
            { GGML_KPERF_QWEN35MOE_GDNPF_SYNC }, { GGML_KPERF_QWEN35MOE_GDNPF_LDS, GGML_KPERF_QWEN35MOE_GDNPF_LDS4, GGML_KPERF_QWEN35MOE_GDNPF_CONV, GGML_KPERF_QWEN4_GDN_RING }, {},
            nullptr, nullptr,
            "qwen35moe" },
        { "trace dense up with a split tail", { { "GGML_KPERF_TRACE", "qwen35.xs_split,qwen35.upq8" } }, false,
            { GGML_KPERF_QWEN35_XS_SPLIT, GGML_KPERF_QWEN35_UPQ8 }, {}, { GGML_KPERF_QWEN35_XS_SPLIT, GGML_KPERF_QWEN35_UPQ8 },
            nullptr, nullptr, "qwen35" },
        { "split off preserves dense up", { { "GGML_KPERF_OFF", "qwen35.xs_split" } }, false,
            { GGML_KPERF_HIP_MMQ_KQUANT_XS, GGML_KPERF_QWEN35_UPQ8 }, { GGML_KPERF_QWEN35_XS_SPLIT }, {},
            "qwen35", "qwen35.upq8 qwen35.pfslice qwen35.gdnpf_lds4 qwen35.gdnpf_conv qwen35.xs_dm4 qwen35.xs_dm5 qwen35.xs_pack qwen35.xs_roll5 qwen35.xs_vec6 qwen35.gnorm_ds4 qwen35.normq_ffn qwen35.normq_attn qwen35.agate_ds4 qwen35.gdnpf_small qwen35.xs_body qwen35.upq8_tail qwen35.xs_narrow qwen35.xs_edge6 qwen35.xs_wide qwen35.xs_share qwen35.xs_bal144 qwen35.xs_bal160 qwen35.xs_dots qwen35.xs_stripe qwen35.pfplan qwen35.xs_short; off: qwen35.xs_split;", "qwen35" },
        { "no dense split in qwen4exp", {}, false,
            { GGML_KPERF_HIP_MMQ_KQUANT_XS }, { GGML_KPERF_QWEN35_XS_SPLIT }, {}, nullptr, nullptr, "qwen4exp" },
        { "hip.mmq_kquant_xs off disables split and short tiles", { { "GGML_KPERF_OFF", "hip.mmq_kquant_xs" } }, false,
            { GGML_KPERF_HIP_MMQ_DENSE_ORDER, GGML_KPERF_HIP_MMQ_KQUANT_ORDER, GGML_KPERF_HIP_MMQ_DENSE_PIPE },
            { GGML_KPERF_HIP_MMQ_KQUANT_XS, GGML_KPERF_QWEN35_XS_SPLIT, GGML_KPERF_QWEN35_XS_SHORT }, {},
            "qwen35", "on 59: hip.moe_ncols32 hip.mmq_dense_order hip.mmq_kquant_order hip.mmq_dense_pipe hip.mmq_dense_fma hip.mmq_dense_valu qwen35.mvshare qwen35.prep1 qwen35.gdn1 qwen35.post1 qwen35.convpf qwen35.convpf_small qwen35.gdnpf qwen35.gdnpf_order qwen35.gdnpf_sync qwen35.convl2 qwen35.fagqa qwen35.fagqa4 qwen35.pfattn qwen35.pfvalu qwen35.pfqpre qwen35.gluq8 qwen35.qshare qwen35.pfaddnorm host.lazy_clone host.mask_rows host.mask_seqpos host.topk_first host.ckpt_reuse hip.inputs_n host.input_defer host.ckpt_prefill host.ckpt_pinned host.ckpt_pinned_flow host.state_bounce host.pcache_pool host.slot_io_pool host.tok_cache hip.sparse_wmma hip.fasparse_dec hip.mmvq_rdna3 hip.topk_rows hip.fa_rows_f16 host.replan_async host.upload_evict host.graph_cache host.prefetch_batch host.ckpt_staged host.prewarm hip.graph_reinst qwen35.upq8 qwen35.pfslice qwen35.gdnpf_lds4 qwen35.gdnpf_conv qwen35.normq_ffn qwen35.normq_attn qwen35.gdnpf_small qwen35.upq8_tail qwen35.pfplan; off: hip.mmq_kquant_xs qwen35.xs_split qwen35.xs_dm4 qwen35.xs_dm5 qwen35.xs_pack qwen35.xs_roll5 qwen35.xs_vec6 qwen35.gnorm_ds4 qwen35.agate_ds4 qwen35.xs_body qwen35.xs_narrow qwen35.xs_edge6 qwen35.xs_wide qwen35.xs_share qwen35.xs_bal144 qwen35.xs_bal160 qwen35.xs_dots qwen35.xs_stripe qwen35.xs_short;" },
        { "trace XS scale prefetch", { { "GGML_KPERF_TRACE", "qwen35.xs_dm4,qwen35.xs_dm5" } }, false,
            { GGML_KPERF_QWEN35_XS_DM4, GGML_KPERF_QWEN35_XS_DM5 }, {}, { GGML_KPERF_QWEN35_XS_DM4, GGML_KPERF_QWEN35_XS_DM5 },
            "qwen35", "qwen35.xs_dm4 qwen35.xs_dm5 qwen35.xs_pack qwen35.xs_roll5 qwen35.xs_vec6 qwen35.gnorm_ds4 qwen35.normq_ffn qwen35.normq_attn qwen35.agate_ds4 qwen35.gdnpf_small qwen35.xs_body qwen35.upq8_tail qwen35.xs_narrow qwen35.xs_edge6 qwen35.xs_wide qwen35.xs_share qwen35.xs_bal144 qwen35.xs_bal160 qwen35.xs_dots qwen35.xs_stripe qwen35.pfplan qwen35.xs_short; off: none;", "qwen35" },
        { "Q4_K and Q5_K XS scales are independent", { { "GGML_KPERF_OFF", "qwen35.xs_dm5" } }, false,
            { GGML_KPERF_QWEN35_XS_DM4 }, { GGML_KPERF_QWEN35_XS_DM5 }, {}, "qwen35", "qwen35.xs_dm4 qwen35.xs_pack qwen35.xs_vec6 qwen35.gnorm_ds4 qwen35.normq_ffn qwen35.normq_attn qwen35.agate_ds4 qwen35.gdnpf_small qwen35.xs_body qwen35.upq8_tail qwen35.xs_narrow qwen35.xs_edge6 qwen35.xs_wide qwen35.xs_share qwen35.xs_bal144 qwen35.xs_bal160 qwen35.xs_dots qwen35.xs_stripe qwen35.pfplan qwen35.xs_short; off: qwen35.xs_dm5 qwen35.xs_roll5;", "qwen35" },
        { "XS scale prefetch require XS", { { "GGML_KPERF_OFF", "hip.mmq_kquant_xs" } }, false,
            {}, { GGML_KPERF_QWEN35_XS_DM4, GGML_KPERF_QWEN35_XS_DM5 }, {}, "qwen35", "qwen35.xs_split qwen35.xs_dm4 qwen35.xs_dm5 qwen35.xs_pack qwen35.xs_roll5 qwen35.xs_vec6 qwen35.gnorm_ds4 qwen35.agate_ds4 qwen35.xs_body qwen35.xs_narrow qwen35.xs_edge6 qwen35.xs_wide qwen35.xs_share qwen35.xs_bal144 qwen35.xs_bal160 qwen35.xs_dots qwen35.xs_stripe qwen35.xs_short;", "qwen35" },
        { "do not prefetch Qwen4 scales", {}, false,
            { GGML_KPERF_HIP_MMQ_KQUANT_XS }, { GGML_KPERF_QWEN35_XS_DM4, GGML_KPERF_QWEN35_XS_DM5 }, {}, "qwen4exp", "off: none;", "qwen4exp" },
        { "trace dense core extensions", { { "GGML_KPERF_TRACE", "qwen35.xs_dots,qwen35.xs_stripe" } }, false,
            { GGML_KPERF_QWEN35_XS_DOTS, GGML_KPERF_QWEN35_XS_STRIPE }, {}, { GGML_KPERF_QWEN35_XS_DOTS, GGML_KPERF_QWEN35_XS_STRIPE }, nullptr, nullptr, "qwen35" },
        { "core extensions require wide tails", { { "GGML_KPERF_OFF", "qwen35.xs_wide" } }, false,
            { GGML_KPERF_QWEN35_XS_SHARE }, { GGML_KPERF_QWEN35_XS_DOTS, GGML_KPERF_QWEN35_XS_STRIPE }, {}, nullptr, nullptr, "qwen35" },
        { "no dense core extensions in Qwen4", {}, false,
            { GGML_KPERF_HIP_MMQ_KQUANT_XS }, { GGML_KPERF_QWEN35_XS_DOTS, GGML_KPERF_QWEN35_XS_STRIPE }, {}, nullptr, nullptr, "qwen4exp" },
        { "disable dot extensions", { { "GGML_KPERF_OFF", "qwen35.xs_dots" } }, false,
            { GGML_KPERF_QWEN35_XS_WIDE, GGML_KPERF_QWEN35_XS_STRIPE }, { GGML_KPERF_QWEN35_XS_DOTS }, {}, nullptr, nullptr, "qwen35" },
        { "disable stripe extensions", { { "GGML_KPERF_OFF", "qwen35.xs_stripe" } }, false,
            { GGML_KPERF_QWEN35_XS_WIDE, GGML_KPERF_QWEN35_XS_DOTS }, { GGML_KPERF_QWEN35_XS_STRIPE }, {}, nullptr, nullptr, "qwen35" },
        { "trace balanced tiles", { { "GGML_KPERF_TRACE", "qwen35.xs_bal144,qwen35.xs_bal160" } }, false,
            { GGML_KPERF_QWEN35_XS_BAL144, GGML_KPERF_QWEN35_XS_BAL160 }, {}, { GGML_KPERF_QWEN35_XS_BAL144, GGML_KPERF_QWEN35_XS_BAL160 }, nullptr, nullptr, "qwen35" },
        { "balanced tiles need dense MMQ", { { "GGML_KPERF_OFF", "hip.mmq_kquant_xs" } }, false,
            {}, { GGML_KPERF_QWEN35_XS_BAL144, GGML_KPERF_QWEN35_XS_BAL160 }, {}, nullptr, nullptr, "qwen35" },
        { "no balanced dense tails in Qwen4", {}, false,
            { GGML_KPERF_HIP_MMQ_KQUANT_XS }, { GGML_KPERF_QWEN35_XS_BAL144, GGML_KPERF_QWEN35_XS_BAL160 }, {}, nullptr, nullptr, "qwen4exp" },
        { "disable balanced J144 only", { { "GGML_KPERF_OFF", "qwen35.xs_bal144" } }, false,
            { GGML_KPERF_QWEN35_XS_SHARE, GGML_KPERF_QWEN35_XS_BAL160 }, { GGML_KPERF_QWEN35_XS_BAL144 }, {}, nullptr, nullptr, "qwen35" },
        { "disable balanced J160 only", { { "GGML_KPERF_OFF", "qwen35.xs_bal160" } }, false,
            { GGML_KPERF_QWEN35_XS_SHARE, GGML_KPERF_QWEN35_XS_BAL144 }, { GGML_KPERF_QWEN35_XS_BAL160 }, {}, nullptr, nullptr, "qwen35" },
        { "trace dense remainder kernels", { { "GGML_KPERF_TRACE", "qwen35.xs_wide,qwen35.xs_share" } }, false,
            { GGML_KPERF_QWEN35_XS_WIDE, GGML_KPERF_QWEN35_XS_SHARE }, {}, { GGML_KPERF_QWEN35_XS_WIDE, GGML_KPERF_QWEN35_XS_SHARE }, nullptr, nullptr, "qwen35" },
        { "remainder kernels need dense MMQ", { { "GGML_KPERF_OFF", "hip.mmq_kquant_xs" } }, false,
            {}, { GGML_KPERF_QWEN35_XS_WIDE, GGML_KPERF_QWEN35_XS_SHARE }, {}, nullptr, nullptr, "qwen35" },
        { "no dense remainder kernels in Qwen4", {}, false,
            { GGML_KPERF_HIP_MMQ_KQUANT_XS }, { GGML_KPERF_QWEN35_XS_WIDE, GGML_KPERF_QWEN35_XS_SHARE }, {}, nullptr, nullptr, "qwen4exp" },
        { "disable qwen35.xs_wide alone", { { "GGML_KPERF_OFF", "qwen35.xs_wide" } }, false,
            { GGML_KPERF_QWEN35_XS_NARROW, GGML_KPERF_QWEN35_XS_SHARE }, { GGML_KPERF_QWEN35_XS_WIDE }, {}, nullptr, nullptr, "qwen35" },
        { "disable qwen35.xs_share alone", { { "GGML_KPERF_OFF", "qwen35.xs_share" } }, false,
            { GGML_KPERF_QWEN35_XS_NARROW, GGML_KPERF_QWEN35_XS_WIDE }, { GGML_KPERF_QWEN35_XS_SHARE }, {}, nullptr, nullptr, "qwen35" },
        { "trace dense narrow and Q6 tails", { { "GGML_KPERF_TRACE", "qwen35.xs_narrow,qwen35.xs_edge6" } }, false,
            { GGML_KPERF_QWEN35_XS_NARROW, GGML_KPERF_QWEN35_XS_EDGE6 }, {}, { GGML_KPERF_QWEN35_XS_NARROW, GGML_KPERF_QWEN35_XS_EDGE6 }, nullptr, nullptr, "qwen35" },
        { "narrow tails need Q4/Q5 bodies, Q6 does not", { { "GGML_KPERF_OFF", "qwen35.xs_body" } }, false,
            { GGML_KPERF_QWEN35_XS_EDGE6, GGML_KPERF_QWEN35_XS_SHORT }, { GGML_KPERF_QWEN35_XS_NARROW }, {}, nullptr, nullptr, "qwen35" },
        { "turn off Q6 tails independently", { { "GGML_KPERF_OFF", "qwen35.xs_edge6" } }, false,
            { GGML_KPERF_QWEN35_XS_NARROW, GGML_KPERF_QWEN35_XS_VEC6 }, { GGML_KPERF_QWEN35_XS_EDGE6 }, {}, nullptr, nullptr, "qwen35" },
        { "trace short dense XS products", { { "GGML_KPERF_TRACE", "qwen35.xs_short" } }, false,
            { GGML_KPERF_QWEN35_XS_SHORT }, {}, { GGML_KPERF_QWEN35_XS_SHORT }, nullptr, nullptr, "qwen35" },
        { "disable qwen35.xs_short alone", { { "GGML_KPERF_OFF", "qwen35.xs_short" } }, false,
            { GGML_KPERF_HIP_MMQ_KQUANT_XS, GGML_KPERF_QWEN35_XS_SPLIT, GGML_KPERF_QWEN35_XS_BODY, GGML_KPERF_QWEN35_XS_EDGE6, GGML_KPERF_QWEN35_XS_WIDE },
            { GGML_KPERF_QWEN35_XS_SHORT }, {}, "qwen35", "; off: qwen35.xs_short;", "qwen35" },
        { "no dense short tails in Qwen4", {}, false,
            { GGML_KPERF_HIP_MMQ_KQUANT_XS }, { GGML_KPERF_QWEN35_XS_NARROW, GGML_KPERF_QWEN35_XS_EDGE6, GGML_KPERF_QWEN35_XS_SHORT }, {}, nullptr, nullptr, "qwen4exp" },
        { "trace full bodies with partial up tiles", { { "GGML_KPERF_TRACE", "qwen35.xs_body,qwen35.upq8_tail" } }, false,
            { GGML_KPERF_QWEN35_XS_BODY, GGML_KPERF_QWEN35_UPQ8_TAIL }, {}, { GGML_KPERF_QWEN35_XS_BODY, GGML_KPERF_QWEN35_UPQ8_TAIL }, nullptr, nullptr, "qwen35" },
        { "partial up tiles do not require full bodies", { { "GGML_KPERF_OFF", "qwen35.xs_body" } }, false,
            { GGML_KPERF_QWEN35_UPQ8_TAIL, GGML_KPERF_QWEN35_XS_SPLIT }, { GGML_KPERF_QWEN35_XS_BODY }, {}, nullptr, nullptr, "qwen35" },
        { "full bodies do not require partial up tiles", { { "GGML_KPERF_OFF", "qwen35.upq8_tail" } }, false,
            { GGML_KPERF_QWEN35_XS_BODY, GGML_KPERF_QWEN35_UPQ8 }, { GGML_KPERF_QWEN35_UPQ8_TAIL }, {}, nullptr, nullptr, "qwen35" },
        { "no dense bodies or tails in Qwen4", {}, false,
            { GGML_KPERF_HIP_MMQ_KQUANT_XS }, { GGML_KPERF_QWEN35_XS_BODY, GGML_KPERF_QWEN35_UPQ8_TAIL }, {}, nullptr, nullptr, "qwen4exp" },
        { "dense prefill combination off preserves the previous kernels", {
            { "GGML_KPERF_OFF", "qwen35.xs_pack,qwen35.normq_ffn,qwen35.normq_attn,qwen35.agate_ds4,qwen35.gdnpf_small" } }, false,
            { GGML_KPERF_QWEN35_GNORM_DS4, GGML_KPERF_QWEN35_GDNPF_CONV, GGML_KPERF_QWEN35_UPQ8 },
            { GGML_KPERF_QWEN35_NORMQ_FFN, GGML_KPERF_QWEN35_NORMQ_ATTN, GGML_KPERF_QWEN35_AGATE_DS4, GGML_KPERF_QWEN35_GDNPF_SMALL }, {},
            "qwen35", "off: qwen35.xs_pack qwen35.normq_ffn qwen35.normq_attn qwen35.agate_ds4 qwen35.gdnpf_small;", "qwen35" },
        { "trace quantized FFN inputs independently", { { "GGML_KPERF_TRACE", "qwen35.normq_ffn" }, { "GGML_KPERF_OFF", "qwen35.normq_attn" } }, false,
            { GGML_KPERF_QWEN35_NORMQ_FFN, GGML_KPERF_QWEN35_UPQ8 }, { GGML_KPERF_QWEN35_NORMQ_ATTN }, { GGML_KPERF_QWEN35_NORMQ_FFN },
            "qwen35", "qwen35.normq_ffn qwen35.agate_ds4 qwen35.gdnpf_small qwen35.xs_body qwen35.upq8_tail qwen35.xs_narrow qwen35.xs_edge6 qwen35.xs_wide qwen35.xs_share qwen35.xs_bal144 qwen35.xs_bal160 qwen35.xs_dots qwen35.xs_stripe qwen35.pfplan qwen35.xs_short; off: qwen35.normq_attn;", "qwen35" },
        { "trace quantized attention inputs independently", { { "GGML_KPERF_TRACE", "qwen35.normq_attn" }, { "GGML_KPERF_OFF", "qwen35.normq_ffn" } }, false,
            { GGML_KPERF_QWEN35_NORMQ_ATTN }, { GGML_KPERF_QWEN35_NORMQ_FFN }, { GGML_KPERF_QWEN35_NORMQ_ATTN },
            "qwen35", "qwen35.normq_attn qwen35.agate_ds4 qwen35.gdnpf_small qwen35.xs_body qwen35.upq8_tail qwen35.xs_narrow qwen35.xs_edge6 qwen35.xs_wide qwen35.xs_share qwen35.xs_bal144 qwen35.xs_bal160 qwen35.xs_dots qwen35.xs_stripe qwen35.pfplan qwen35.xs_short; off: qwen35.normq_ffn;", "qwen35" },
        { "dense norm producers need the residual norm", { { "GGML_KPERF_OFF", "qwen35.pfaddnorm" } }, false,
            {}, { GGML_KPERF_QWEN35_NORMQ_FFN, GGML_KPERF_QWEN35_NORMQ_ATTN }, {},
            "qwen35", "off: qwen35.pfaddnorm qwen35.normq_ffn qwen35.normq_attn;", "qwen35" },
        { "no dense norm producers in Qwen4", {}, false,
            {}, { GGML_KPERF_QWEN35_NORMQ_FFN, GGML_KPERF_QWEN35_NORMQ_ATTN }, {}, "qwen4exp", "off: none;", "qwen4exp" },
        { "trace the dense attention gate", { { "GGML_KPERF_TRACE", "qwen35.agate_ds4" } }, false,
            { GGML_KPERF_QWEN35_AGATE_DS4 }, {}, { GGML_KPERF_QWEN35_AGATE_DS4 }, "qwen35", "qwen35.agate_ds4 qwen35.gdnpf_small qwen35.xs_body qwen35.upq8_tail qwen35.xs_narrow qwen35.xs_edge6 qwen35.xs_wide qwen35.xs_share qwen35.xs_bal144 qwen35.xs_bal160 qwen35.xs_dots qwen35.xs_stripe qwen35.pfplan qwen35.xs_short; off: none;", "qwen35" },
        { "attention gate needs XS", { { "GGML_KPERF_OFF", "hip.mmq_kquant_xs" } }, false,
            {}, { GGML_KPERF_QWEN35_AGATE_DS4 }, {}, "qwen35", "qwen35.agate_ds4 qwen35.xs_body qwen35.xs_narrow qwen35.xs_edge6 qwen35.xs_wide qwen35.xs_share qwen35.xs_bal144 qwen35.xs_bal160 qwen35.xs_dots qwen35.xs_stripe qwen35.xs_short;", "qwen35" },
        { "attention gate is independent of gated norm", { { "GGML_KPERF_OFF", "qwen35.agate_ds4" } }, false,
            { GGML_KPERF_QWEN35_GNORM_DS4 }, { GGML_KPERF_QWEN35_AGATE_DS4 }, {}, "qwen35", "off: qwen35.agate_ds4;", "qwen35" },
        { "Qwen4 does not dispatch the dense attention gate", {}, false,
            {}, { GGML_KPERF_QWEN35_AGATE_DS4 }, {}, "qwen4exp", "off: none;", "qwen4exp" },
        { "gated norm uses the Q5 activation layout without a weight copy", { { "GGML_KPERF_OFF", "qwen35.xs_pack" }, { "GGML_KPERF_TRACE", "qwen35.gnorm_ds4" } }, false,
            { GGML_KPERF_QWEN35_GNORM_DS4, GGML_KPERF_QWEN35_XS_ROLL5, GGML_KPERF_QWEN35_UPQ8 }, { GGML_KPERF_QWEN35_XS_PACK }, { GGML_KPERF_QWEN35_GNORM_DS4 },
            "qwen35", "qwen35.gnorm_ds4 qwen35.normq_ffn qwen35.normq_attn qwen35.agate_ds4 qwen35.gdnpf_small qwen35.xs_body qwen35.upq8_tail qwen35.xs_narrow qwen35.xs_edge6 qwen35.xs_wide qwen35.xs_share qwen35.xs_bal144 qwen35.xs_bal160 qwen35.xs_dots qwen35.xs_stripe qwen35.pfplan qwen35.xs_short; off: qwen35.xs_pack;", "qwen35" },
        { "disabling gated norm preserves rolling Q5 and UPQ8", { { "GGML_KPERF_OFF", "qwen35.xs_pack,qwen35.gnorm_ds4" } }, false,
            { GGML_KPERF_QWEN35_XS_ROLL5, GGML_KPERF_QWEN35_UPQ8 }, { GGML_KPERF_QWEN35_XS_PACK, GGML_KPERF_QWEN35_GNORM_DS4 }, {},
            "qwen35", "off: qwen35.xs_pack qwen35.gnorm_ds4;", "qwen35" },
        { "trace the three XS variants", { { "GGML_KPERF_TRACE", "qwen35.xs_pack,qwen35.xs_roll5,qwen35.xs_vec6" } }, false,
            { GGML_KPERF_QWEN35_XS_PACK, GGML_KPERF_QWEN35_XS_ROLL5, GGML_KPERF_QWEN35_XS_VEC6 }, {},
            { GGML_KPERF_QWEN35_XS_PACK, GGML_KPERF_QWEN35_XS_ROLL5, GGML_KPERF_QWEN35_XS_VEC6 },
            "qwen35", "qwen35.xs_pack qwen35.xs_roll5 qwen35.xs_vec6 qwen35.gnorm_ds4 qwen35.normq_ffn qwen35.normq_attn qwen35.agate_ds4 qwen35.gdnpf_small qwen35.xs_body qwen35.upq8_tail qwen35.xs_narrow qwen35.xs_edge6 qwen35.xs_wide qwen35.xs_share qwen35.xs_bal144 qwen35.xs_bal160 qwen35.xs_dots qwen35.xs_stripe qwen35.pfplan qwen35.xs_short; off: none;", "qwen35" },
        { "XS packed layout requires Q4_K scale prefetch", { { "GGML_KPERF_OFF", "qwen35.xs_dm4" } }, false,
            { GGML_KPERF_QWEN35_XS_ROLL5, GGML_KPERF_QWEN35_XS_VEC6 }, { GGML_KPERF_QWEN35_XS_PACK }, {},
            "qwen35", "off: qwen35.xs_dm4 qwen35.xs_pack;", "qwen35" },
        { "all XS variants require the original XS path", { { "GGML_KPERF_OFF", "hip.mmq_kquant_xs" } }, false,
            {}, { GGML_KPERF_QWEN35_XS_PACK, GGML_KPERF_QWEN35_XS_ROLL5, GGML_KPERF_QWEN35_XS_VEC6 }, {},
            "qwen35", "qwen35.xs_pack qwen35.xs_roll5 qwen35.xs_vec6 qwen35.gnorm_ds4 qwen35.agate_ds4 qwen35.xs_body qwen35.xs_narrow qwen35.xs_edge6 qwen35.xs_wide qwen35.xs_share qwen35.xs_bal144 qwen35.xs_bal160 qwen35.xs_dots qwen35.xs_stripe qwen35.xs_short;", "qwen35" },
        { "Qwen4 keeps its original XS dispatch", {}, false, { GGML_KPERF_HIP_MMQ_KQUANT_XS },
            { GGML_KPERF_QWEN35_XS_PACK, GGML_KPERF_QWEN35_XS_ROLL5, GGML_KPERF_QWEN35_XS_VEC6 }, {}, "qwen4exp", "off: none;", "qwen4exp" },
        { "trace of mmq_kquant_xs", { { "GGML_KPERF_TRACE", "hip.mmq_kquant_xs" }, { "GGML_QWEN35_Q6K_MMQ", "1" } }, false,
            { GGML_KPERF_HIP_MMQ_KQUANT_XS, GGML_KPERF_QWEN35_Q6K_MMQ }, {}, { GGML_KPERF_HIP_MMQ_KQUANT_XS },
            "qwen35", "on 79: hip.moe_ncols32 hip.mmq_dense_order hip.mmq_kquant_order hip.mmq_dense_pipe hip.mmq_dense_fma hip.mmq_dense_valu hip.mmq_kquant_xs qwen35.mvshare" },
        { "ffnm_q32 can be turned off", { { "GGML_KPERF_OFF", "qwen35moe.ffnm_q32" } }, false,
            { GGML_KPERF_QWEN35MOE_FFNM, GGML_KPERF_QWEN35MOE_FAGQA }, { GGML_KPERF_QWEN35MOE_FFNM_Q32 }, {},
            "qwen35moe", "on 92: hip.moe_ncols32 hip.mmq_dense_order hip.mmq_kquant_order hip.mmq_dense_pipe hip.mmq_dense_fma hip.mmq_dense_valu hip.mmq_kquant_xs qwen35moe.mvshare" },
        { "fagqa can be turned off", { { "GGML_KPERF_OFF", "qwen35moe.fagqa" } }, false,
            { GGML_KPERF_QWEN35MOE_FAGQA4 }, { GGML_KPERF_QWEN35MOE_FAGQA }, {},
            "qwen35moe", "; off: qwen35moe.fagqa;" },
        { "gdnpf_order and gdnpf_sync need gdnpf", { { "GGML_KPERF_OFF", "qwen35moe.gdnpf" } }, false,
            { GGML_KPERF_QWEN35MOE_GDNN }, { GGML_KPERF_QWEN35MOE_GDNPF, GGML_KPERF_QWEN35MOE_GDNPF_ORDER, GGML_KPERF_QWEN35MOE_GDNPF_SYNC }, {},
            "qwen35moe", "; off: qwen35moe.gdnpf qwen35moe.gdnpf_order qwen35moe.gdnpf_sync;" },
        { "gdnpf_sync can be turned off", { { "GGML_KPERF_OFF", "qwen35moe.gdnpf_sync" } }, false,
            { GGML_KPERF_QWEN35MOE_GDNPF, GGML_KPERF_QWEN35MOE_GDNPF_ORDER, GGML_KPERF_QWEN35_GDNPF_ORDER }, { GGML_KPERF_QWEN35MOE_GDNPF_SYNC }, {},
            "qwen35moe", "; off: qwen35moe.gdnpf_sync;" },
        { "gdnpf_sync needs gdnpf_order", { { "GGML_KPERF_OFF", "qwen35moe.gdnpf_order" } }, false,
            { GGML_KPERF_QWEN35MOE_GDNPF, GGML_KPERF_QWEN35_GDNPF_ORDER }, { GGML_KPERF_QWEN35MOE_GDNPF_ORDER, GGML_KPERF_QWEN35MOE_GDNPF_SYNC }, {},
            "qwen35moe", "; off: qwen35moe.gdnpf_order qwen35moe.gdnpf_sync;" },
        { "trace of gdnpf_sync", { { "GGML_KPERF_TRACE", "qwen35moe.gdnpf_sync" } }, false,
            { GGML_KPERF_QWEN35MOE_GDNPF_SYNC }, {}, { GGML_KPERF_QWEN35MOE_GDNPF_SYNC },
            "qwen35moe", "qwen35moe.gdnpf qwen35moe.gdnpf_order qwen35moe.gdnpf_sync qwen35moe.ffn1 " },
        { "dense LDS4 controls convolution but not sync", { { "GGML_KPERF_OFF", "qwen35.gdnpf_lds4" } }, false,
            { GGML_KPERF_QWEN35_GDNPF_SYNC }, { GGML_KPERF_QWEN35_GDNPF_LDS4, GGML_KPERF_QWEN35_GDNPF_CONV }, {},
            "qwen35", "off: qwen35.gdnpf_lds4 qwen35.gdnpf_conv qwen35.gdnpf_small;", "qwen35" },
        { "dense LDS4 without conv", { { "GGML_KPERF_OFF", "qwen35.gdnpf_conv" } }, false,
            { GGML_KPERF_QWEN35_GDNPF_LDS4 }, { GGML_KPERF_QWEN35_GDNPF_CONV, GGML_KPERF_QWEN35_GDNPF_SMALL }, {},
            "qwen35", "qwen35.gdnpf_lds4 qwen35.xs_dm4 qwen35.xs_dm5 qwen35.xs_pack qwen35.xs_roll5 qwen35.xs_vec6 qwen35.gnorm_ds4 qwen35.normq_ffn qwen35.normq_attn qwen35.agate_ds4 qwen35.xs_body qwen35.upq8_tail qwen35.xs_narrow qwen35.xs_edge6 qwen35.xs_wide qwen35.xs_share qwen35.xs_bal144 qwen35.xs_bal160 qwen35.xs_dots qwen35.xs_stripe qwen35.pfplan qwen35.xs_short; off: qwen35.gdnpf_conv qwen35.gdnpf_small;", "qwen35" },
        { "dense small off preserves the large convolution", { { "GGML_KPERF_OFF", "qwen35.gdnpf_small" } }, false,
            { GGML_KPERF_QWEN35_GDNPF_LDS4, GGML_KPERF_QWEN35_GDNPF_CONV, GGML_KPERF_QWEN35MOE_GDNPF_CONV }, { GGML_KPERF_QWEN35_GDNPF_SMALL }, {},
            "qwen35", "off: qwen35.gdnpf_small;" },
        { "dense small does not need the MoE convolution", { { "GGML_KPERF_OFF", "qwen35moe.gdnpf_conv" } }, false,
            { GGML_KPERF_QWEN35_GDNPF_CONV, GGML_KPERF_QWEN35_GDNPF_SMALL }, { GGML_KPERF_QWEN35MOE_GDNPF_CONV }, {},
            "qwen35", "qwen35.gdnpf_small qwen35.xs_body qwen35.upq8_tail qwen35.xs_narrow qwen35.xs_edge6 qwen35.xs_wide qwen35.xs_share qwen35.xs_bal144 qwen35.xs_bal160 qwen35.xs_dots qwen35.xs_stripe qwen35.pfplan qwen35.xs_short; off: none;" },
        { "trace dense GDN only", { { "GGML_KPERF_TRACE", "qwen35.gdnpf_lds4,qwen35.gdnpf_conv" } }, false,
            { GGML_KPERF_QWEN35_GDNPF_LDS4, GGML_KPERF_QWEN35_GDNPF_CONV, GGML_KPERF_QWEN35_GDNPF_SMALL }, { GGML_KPERF_QWEN35MOE_GDNPF_LDS4, GGML_KPERF_QWEN35MOE_GDNPF_CONV },
            { GGML_KPERF_QWEN35_GDNPF_LDS4, GGML_KPERF_QWEN35_GDNPF_CONV }, nullptr, nullptr, "qwen35" },
        { "Qwen4 GDN is not dense GDN", {}, false,
            { GGML_KPERF_QWEN35MOE_GDNPF_LDS4, GGML_KPERF_QWEN35MOE_GDNPF_CONV },
            { GGML_KPERF_QWEN35_GDNPF_LDS4, GGML_KPERF_QWEN35_GDNPF_CONV, GGML_KPERF_QWEN35_GDNPF_SMALL },
            {}, nullptr, nullptr, "qwen4exp" },
        { "qwen35.gdnpf_sync can be turned off", { { "GGML_KPERF_OFF", "qwen35.gdnpf_sync" } }, false,
            { GGML_KPERF_QWEN35_GDNPF, GGML_KPERF_QWEN35_GDNPF_ORDER, GGML_KPERF_QWEN35MOE_GDNPF_SYNC }, { GGML_KPERF_QWEN35_GDNPF_SYNC }, {},
            "qwen35", "; off: qwen35.gdnpf_sync qwen35.gdnpf_lds4 qwen35.gdnpf_conv qwen35.gdnpf_small;" },
        { "trace of qwen35.gdnpf_sync", { { "GGML_KPERF_TRACE", "qwen35.gdnpf_sync" } }, false,
            { GGML_KPERF_QWEN35_GDNPF_SYNC }, {}, { GGML_KPERF_QWEN35_GDNPF_SYNC },
            "qwen35", "qwen35.gdnpf qwen35.gdnpf_order qwen35.gdnpf_sync qwen35.convl2 " },
        { "qwen35.gdnpf_sync needs qwen35.gdnpf_order", { { "GGML_KPERF_OFF", "qwen35.gdnpf_order" } }, false,
            { GGML_KPERF_QWEN35_GDNPF, GGML_KPERF_QWEN35MOE_GDNPF_ORDER, GGML_KPERF_QWEN35MOE_GDNPF_SYNC }, { GGML_KPERF_QWEN35_GDNPF_ORDER, GGML_KPERF_QWEN35_GDNPF_SYNC }, {},
            "qwen35", "; off: qwen35.gdnpf_order qwen35.gdnpf_sync qwen35.gdnpf_lds4 qwen35.gdnpf_conv qwen35.gdnpf_small;" },
        { "qwen35.gdnpf_order and qwen35.gdnpf_sync need qwen35.gdnpf", { { "GGML_KPERF_OFF", "qwen35.gdnpf" } }, false,
            { GGML_KPERF_QWEN35MOE_GDNPF, GGML_KPERF_QWEN35MOE_GDNPF_ORDER, GGML_KPERF_QWEN35MOE_GDNPF_SYNC, GGML_KPERF_QWEN35_CONVPF },
            { GGML_KPERF_QWEN35_GDNPF, GGML_KPERF_QWEN35_GDNPF_ORDER, GGML_KPERF_QWEN35_GDNPF_SYNC }, {},
            "qwen35", "on 72: hip.moe_ncols32 hip.mmq_dense_order hip.mmq_kquant_order hip.mmq_dense_pipe hip.mmq_dense_fma hip.mmq_dense_valu hip.mmq_kquant_xs qwen35.mvshare qwen35.prep1 qwen35.gdn1 qwen35.post1 qwen35.convpf qwen35.convpf_small qwen35.convl2 qwen35.fagqa " },
        { "attnpre can be turned off", { { "GGML_KPERF_OFF", "qwen35moe.attnpre" } }, false,
            { GGML_KPERF_QWEN35MOE_ATTNPOST, GGML_KPERF_QWEN35MOE_PFRES }, { GGML_KPERF_QWEN35MOE_ATTNPRE }, {},
            "qwen35moe", "on 92: hip.moe_ncols32 hip.mmq_dense_order hip.mmq_kquant_order hip.mmq_dense_pipe hip.mmq_dense_fma hip.mmq_dense_valu hip.mmq_kquant_xs qwen35moe.mvshare" },
        { "trace of attnpre", { { "GGML_KPERF_TRACE", "qwen35moe.attnpre" } }, false,
            { GGML_KPERF_QWEN35MOE_ATTNPRE }, {}, { GGML_KPERF_QWEN35MOE_ATTNPRE },
            "qwen35moe", "qwen35moe.decq8 qwen35moe.addnorm qwen35moe.attnpre qwen35moe.attnpost " },
        { "pfmmn_ba can be turned off", { { "GGML_KPERF_OFF", "qwen35moe.pfmmn_ba" } }, false,
            { GGML_KPERF_QWEN35MOE_PFMMN }, { GGML_KPERF_QWEN35MOE_PFMMN_BA }, {},
            "qwen35moe", "on 92: hip.moe_ncols32 hip.mmq_dense_order hip.mmq_kquant_order hip.mmq_dense_pipe hip.mmq_dense_fma hip.mmq_dense_valu hip.mmq_kquant_xs qwen35moe.mvshare" },
        { "mtpstore_reserve can be turned off alone", { { "GGML_KPERF_OFF", "qwen35moe.mtpstore_reserve" } }, false,
            { GGML_KPERF_QWEN35MOE_MTPSTORE }, { GGML_KPERF_QWEN35MOE_MTPSTORE_RESERVE }, {},
            "qwen4exp", "; off: qwen35moe.mtpstore_reserve; lossy on: none" },
        { "mtpstore_reserve needs mtpstore", { { "GGML_KPERF_OFF", "qwen35moe.mtpstore" } }, false,
            { GGML_KPERF_QWEN35MOE_PFMMN }, { GGML_KPERF_QWEN35MOE_MTPSTORE, GGML_KPERF_QWEN35MOE_MTPSTORE_RESERVE }, {},
            "qwen35moe", "; off: qwen35moe.mtpstore qwen35moe.mtpstore_reserve;" },
        { "trace of mtpstore_reserve", { { "GGML_KPERF_TRACE", "qwen35moe.mtpstore_reserve" } }, false,
            { GGML_KPERF_QWEN35MOE_MTPSTORE_RESERVE }, {}, { GGML_KPERF_QWEN35MOE_MTPSTORE_RESERVE },
            "qwen35moe", "qwen35moe.mtpstore qwen35moe.mtpstore_reserve host.lazy_clone" },
        { "mtpstore_reserve is not on for qwen35", {}, false,
            { GGML_KPERF_QWEN35_GDN1 }, { GGML_KPERF_QWEN35MOE_MTPSTORE, GGML_KPERF_QWEN35MOE_MTPSTORE_RESERVE }, {},
            "qwen35", "qwen35.pfaddnorm host.lazy_clone",
            "qwen35" },
        { "pfmmn_ba needs pfmmn", { { "GGML_KPERF_OFF", "qwen35moe.pfmmn" } }, false,
            { GGML_KPERF_QWEN35MOE_MTPSTORE }, { GGML_KPERF_QWEN35MOE_PFMMN, GGML_KPERF_QWEN35MOE_PFMMN_BA }, {},
            "qwen35moe", "; off: qwen35moe.pfmmn qwen35moe.pfmmn_ba;" },
        { "pfattnpost can be turned off", { { "GGML_KPERF_OFF", "qwen35moe.pfattnpost" } }, false,
            { GGML_KPERF_QWEN35MOE_PFQ8, GGML_KPERF_QWEN35MOE_ATTNPOST }, { GGML_KPERF_QWEN35MOE_PFATTNPOST }, {},
            "qwen35moe", "on 92: hip.moe_ncols32 hip.mmq_dense_order hip.mmq_kquant_order hip.mmq_dense_pipe hip.mmq_dense_fma hip.mmq_dense_valu hip.mmq_kquant_xs qwen35moe.mvshare" },
        { "pfattnpost needs pfq8", { { "GGML_KPERF_OFF", "qwen35moe.pfq8" } }, false,
            { GGML_KPERF_QWEN35MOE_QSHARE, GGML_KPERF_QWEN35MOE_ATTNPOST }, { GGML_KPERF_QWEN35MOE_PFQ8, GGML_KPERF_QWEN35MOE_PFATTNPOST }, {},
            "qwen35moe", "; off: qwen35moe.pfq8 " },
        { "trace of pfattnpost", { { "GGML_KPERF_TRACE", "qwen35moe.pfattnpost" } }, false,
            { GGML_KPERF_QWEN35MOE_PFATTNPOST }, {}, { GGML_KPERF_QWEN35MOE_PFATTNPOST },
            nullptr, nullptr },
        { "pfq8_nof32 can be turned off", { { "GGML_KPERF_OFF", "qwen35moe.pfq8_nof32" } }, false,
            { GGML_KPERF_QWEN35MOE_PFQ8, GGML_KPERF_QWEN35MOE_ATTNPOST }, { GGML_KPERF_QWEN35MOE_PFQ8_NOF32 }, {},
            "qwen35moe", "on 92: hip.moe_ncols32 hip.mmq_dense_order hip.mmq_kquant_order hip.mmq_dense_pipe hip.mmq_dense_fma hip.mmq_dense_valu hip.mmq_kquant_xs qwen35moe.mvshare" },
        { "pfq8_nof32 needs pfq8", { { "GGML_KPERF_OFF", "qwen35moe.pfq8" } }, false,
            { GGML_KPERF_QWEN35MOE_QSHARE, GGML_KPERF_QWEN35MOE_ATTNPOST }, { GGML_KPERF_QWEN35MOE_PFQ8, GGML_KPERF_QWEN35MOE_PFQ8_NOF32 }, {},
            "qwen35moe", "; off: qwen35moe.pfq8 " },
        { "trace of pfq8_nof32", { { "GGML_KPERF_TRACE", "qwen35moe.pfq8_nof32" } }, false,
            { GGML_KPERF_QWEN35MOE_PFQ8_NOF32 }, {}, { GGML_KPERF_QWEN35MOE_PFQ8_NOF32 },
            nullptr, nullptr },
        { "upq8 can be turned off", { { "GGML_KPERF_OFF", "qwen35moe.upq8" } }, false,
            { GGML_KPERF_QWEN35MOE_GLUQ8, GGML_KPERF_QWEN35MOE_EXPTAIL, GGML_KPERF_QWEN35MOE_IDSHARE }, { GGML_KPERF_QWEN35MOE_UPQ8 }, {},
            "qwen35moe", "on 92: hip.moe_ncols32 hip.mmq_dense_order hip.mmq_kquant_order hip.mmq_dense_pipe hip.mmq_dense_fma hip.mmq_dense_valu hip.mmq_kquant_xs qwen35moe.mvshare" },
        { "upq8 needs gluq8", { { "GGML_KPERF_OFF", "qwen35moe.gluq8" } }, false,
            { GGML_KPERF_QWEN35MOE_EXPTAIL, GGML_KPERF_QWEN35MOE_MMIDS }, { GGML_KPERF_QWEN35MOE_GLUQ8, GGML_KPERF_QWEN35MOE_UPQ8 }, {},
            "qwen35moe", "; off: qwen35moe.gluq8 qwen35moe.upq8;" },
        { "actq8 can be turned off", { { "GGML_KPERF_OFF", "qwen35moe.actq8" } }, false,
            { GGML_KPERF_QWEN35MOE_PFRES, GGML_KPERF_QWEN35MOE_EXPTAIL, GGML_KPERF_QWEN35MOE_UPQ8, GGML_KPERF_QWEN35MOE_QSHARE }, { GGML_KPERF_QWEN35MOE_ACTQ8 }, {},
            "qwen35moe", "; off: qwen35moe.actq8;" },
        { "actq8 stays on when pfres is off (shared with qwen4.hc_fuse)", { { "GGML_KPERF_OFF", "qwen35moe.pfres" } }, false,
            { GGML_KPERF_QWEN35MOE_PFQ8, GGML_KPERF_QWEN35MOE_EXPTAIL, GGML_KPERF_QWEN35MOE_ACTQ8 }, { GGML_KPERF_QWEN35MOE_PFRES }, {},
            "qwen35moe", "; off: qwen35moe.pfres;" },
        { "trace of actq8", { { "GGML_KPERF_TRACE", "qwen35moe.actq8" } }, false,
            { GGML_KPERF_QWEN35MOE_ACTQ8 }, {}, { GGML_KPERF_QWEN35MOE_ACTQ8 },
            "qwen35moe", "qwen35moe.pfres qwen35moe.actq8 qwen35moe.decq8 " },
        { "trace of upq8", { { "GGML_KPERF_TRACE", "qwen35moe.upq8" } }, false,
            { GGML_KPERF_QWEN35MOE_UPQ8 }, {}, { GGML_KPERF_QWEN35MOE_UPQ8 },
            "qwen35moe", "qwen35moe.mmids qwen35moe.gluq8 qwen35moe.upq8 qwen35moe.qshare " },
        { "the convl2 entries need convpf", { { "GGML_KPERF_OFF", "qwen35.convpf,qwen35moe.convpf" } }, false,
            { GGML_KPERF_QWEN35_GDNPF, GGML_KPERF_QWEN35MOE_GDNPF }, { GGML_KPERF_QWEN35_CONVL2, GGML_KPERF_QWEN35MOE_CONVL2, GGML_KPERF_QWEN35MOE_CONVPFRS }, {},
            "qwen35moe", "; off: qwen35moe.convpf qwen35moe.convpfrs qwen35moe.convl2;" },
        { "the convl2 entries can be turned off", { { "GGML_KPERF_OFF", "qwen35.convl2,qwen35moe.convl2" } }, false,
            { GGML_KPERF_QWEN35_CONVPF, GGML_KPERF_QWEN35MOE_CONVPF, GGML_KPERF_QWEN35MOE_CONVPFRS }, { GGML_KPERF_QWEN35_CONVL2, GGML_KPERF_QWEN35MOE_CONVL2 }, {},
            "qwen35", "on 77: hip.moe_ncols32 hip.mmq_dense_order hip.mmq_kquant_order hip.mmq_dense_pipe hip.mmq_dense_fma hip.mmq_dense_valu hip.mmq_kquant_xs qwen35.mvshare" },
        { "the hip family", { { "GGML_KPERF_OFF", "hip" } }, false,
            { GGML_KPERF_QWEN35MOE_EXPTAIL }, { GGML_KPERF_HIP_MOE_NCOLS32, GGML_KPERF_HIP_MMQ_DENSE_ORDER, GGML_KPERF_HIP_MMQ_KQUANT_ORDER, GGML_KPERF_HIP_MMQ_DENSE_PIPE,
              GGML_KPERF_HIP_MMQ_KQUANT_XS, GGML_KPERF_HIP_INPUTS_N, GGML_KPERF_HIP_SPARSE_WMMA, GGML_KPERF_HIP_FASPARSE_DEC, GGML_KPERF_HIP_MMVQ_RDNA3, GGML_KPERF_HIP_TOPK_ROWS,
              GGML_KPERF_HIP_GRAPH_REINST }, {},
            "qwen35", "host.ckpt_reuse host.input_defer host.ckpt_prefill host.ckpt_pinned host.ckpt_pinned_flow host.state_bounce host.pcache_pool host.slot_io_pool host.tok_cache host.replan_async host.upload_evict host.graph_cache host.prefetch_batch host.ckpt_staged host.prewarm qwen35.upq8 qwen35.pfslice qwen35.gdnpf_lds4 qwen35.gdnpf_conv qwen35.normq_ffn qwen35.normq_attn qwen35.gdnpf_small qwen35.upq8_tail qwen35.pfplan; off: hip.moe_ncols32 hip.mmq_dense_order hip.mmq_kquant_order hip.mmq_dense_pipe hip.mmq_dense_fma hip.mmq_dense_valu hip.mmq_kquant_xs hip.inputs_n hip.sparse_wmma hip.fasparse_dec hip.mmvq_rdna3 hip.topk_rows hip.fa_rows_f16 hip.graph_reinst qwen35.xs_split qwen35.xs_dm4 qwen35.xs_dm5 qwen35.xs_pack qwen35.xs_roll5 qwen35.xs_vec6 qwen35.gnorm_ds4 qwen35.agate_ds4 qwen35.xs_body qwen35.xs_narrow qwen35.xs_edge6 qwen35.xs_wide qwen35.xs_share qwen35.xs_bal144 qwen35.xs_bal160 qwen35.xs_dots qwen35.xs_stripe qwen35.xs_short;" },
        { "the host family", { { "GGML_KPERF_OFF", "host" } }, false,
            { GGML_KPERF_HIP_MOE_NCOLS32, GGML_KPERF_QWEN35MOE_FAGQA }, { GGML_KPERF_HOST_LAZY_CLONE, GGML_KPERF_HOST_MASK_ROWS, GGML_KPERF_HOST_MASK_SEQPOS, GGML_KPERF_HOST_TOPK_FIRST, GGML_KPERF_HOST_CKPT_REUSE, GGML_KPERF_HOST_INPUT_DEFER,
              GGML_KPERF_HOST_CKPT_PREFILL, GGML_KPERF_HOST_CKPT_PINNED, GGML_KPERF_HOST_CKPT_PINNED_FLOW, GGML_KPERF_HOST_STATE_BOUNCE, GGML_KPERF_HOST_PCACHE_POOL,
              GGML_KPERF_HOST_SLOT_IO_POOL, GGML_KPERF_HOST_TOK_CACHE, GGML_KPERF_HOST_REPLAN_ASYNC, GGML_KPERF_HOST_UPLOAD_EVICT,
              GGML_KPERF_HOST_GRAPH_CACHE, GGML_KPERF_QWEN4_FILL_NOLEAF, GGML_KPERF_HOST_PREFETCH_BATCH, GGML_KPERF_HOST_CKPT_STAGED,
              GGML_KPERF_HOST_PREWARM }, {},
            "gpt-oss", "hip.mmq_dense_pipe hip.mmq_dense_fma hip.mmq_dense_valu hip.mmq_kquant_xs hip.inputs_n hip.sparse_wmma hip.fasparse_dec hip.mmvq_rdna3 hip.topk_rows hip.fa_rows_f16 hip.graph_reinst; off: host.lazy_clone host.mask_rows host.mask_seqpos host.topk_first host.ckpt_reuse host.input_defer host.ckpt_prefill host.ckpt_pinned host.ckpt_pinned_flow host.state_bounce host.pcache_pool host.slot_io_pool host.tok_cache host.replan_async host.upload_evict host.graph_cache host.prefetch_batch host.ckpt_staged host.prewarm;" },
        { "host entries are listed for every architecture", {}, false,
            {}, {}, {},
            "gpt-oss", "on 33: hip.moe_ncols32 hip.mmq_dense_order hip.mmq_kquant_order hip.mmq_dense_pipe hip.mmq_dense_fma hip.mmq_dense_valu hip.mmq_kquant_xs host.lazy_clone host.mask_rows host.mask_seqpos host.topk_first host.ckpt_reuse hip.inputs_n host.input_defer host.ckpt_prefill host.ckpt_pinned host.ckpt_pinned_flow host.state_bounce host.pcache_pool host.slot_io_pool host.tok_cache hip.sparse_wmma hip.fasparse_dec hip.mmvq_rdna3 hip.topk_rows hip.fa_rows_f16 host.replan_async host.upload_evict host.graph_cache host.prefetch_batch host.ckpt_staged host.prewarm hip.graph_reinst;" },
        { "mask_seqpos needs mask_rows", { { "GGML_KPERF_OFF", "host.mask_rows" } }, false,
            { GGML_KPERF_HOST_LAZY_CLONE, GGML_KPERF_HOST_TOPK_FIRST }, { GGML_KPERF_HOST_MASK_ROWS, GGML_KPERF_HOST_MASK_SEQPOS }, {},
            "qwen35moe", "; off: host.mask_rows host.mask_seqpos;" },
        { "mask_seqpos and topk_first can be turned off", { { "GGML_KPERF_OFF", "host.mask_seqpos,host.topk_first" } }, false,
            { GGML_KPERF_HIP_MMQ_DENSE_PIPE, GGML_KPERF_HOST_MASK_ROWS }, { GGML_KPERF_HOST_MASK_SEQPOS, GGML_KPERF_HOST_TOPK_FIRST }, {},
            "qwen35moe", "on 91: hip.moe_ncols32 hip.mmq_dense_order hip.mmq_kquant_order hip.mmq_dense_pipe hip.mmq_dense_fma hip.mmq_dense_valu hip.mmq_kquant_xs qwen35moe.mvshare" },
        { "ckpt_reuse can be turned off", { { "GGML_KPERF_OFF", "host.ckpt_reuse" } }, false,
            { GGML_KPERF_HOST_LAZY_CLONE, GGML_KPERF_HOST_MASK_ROWS, GGML_KPERF_HOST_MASK_SEQPOS, GGML_KPERF_HOST_TOPK_FIRST, GGML_KPERF_HOST_STATE_BOUNCE },
            { GGML_KPERF_HOST_CKPT_REUSE, GGML_KPERF_HOST_CKPT_PREFILL, GGML_KPERF_HOST_CKPT_PINNED, GGML_KPERF_HOST_CKPT_PINNED_FLOW }, {},
            "qwen35", "host.lazy_clone host.mask_rows host.mask_seqpos host.topk_first hip.inputs_n host.input_defer host.state_bounce host.pcache_pool host.slot_io_pool host.tok_cache hip.sparse_wmma hip.fasparse_dec hip.mmvq_rdna3 hip.topk_rows hip.fa_rows_f16 host.replan_async host.upload_evict host.graph_cache host.prefetch_batch host.ckpt_staged host.prewarm hip.graph_reinst qwen35.upq8 qwen35.xs_split qwen35.pfslice qwen35.gdnpf_lds4 qwen35.gdnpf_conv qwen35.xs_dm4 qwen35.xs_dm5 qwen35.xs_pack qwen35.xs_roll5 qwen35.xs_vec6 qwen35.gnorm_ds4 qwen35.normq_ffn qwen35.normq_attn qwen35.agate_ds4 qwen35.gdnpf_small qwen35.xs_body qwen35.upq8_tail qwen35.xs_narrow qwen35.xs_edge6 qwen35.xs_wide qwen35.xs_share qwen35.xs_bal144 qwen35.xs_bal160 qwen35.xs_dots qwen35.xs_stripe qwen35.pfplan qwen35.xs_short; off: host.ckpt_reuse host.ckpt_prefill host.ckpt_pinned host.ckpt_pinned_flow;" },
        { "inputs_n and input_defer can be turned off", { { "GGML_KPERF_OFF", "hip.inputs_n,host.input_defer" } }, false,
            { GGML_KPERF_HOST_CKPT_REUSE, GGML_KPERF_HIP_MMQ_DENSE_PIPE }, { GGML_KPERF_HIP_INPUTS_N, GGML_KPERF_HOST_INPUT_DEFER }, {},
            "qwen35moe", "host.topk_first host.ckpt_reuse host.ckpt_prefill host.ckpt_pinned host.ckpt_pinned_flow host.state_bounce host.pcache_pool host.slot_io_pool host.tok_cache hip.sparse_wmma hip.fasparse_dec hip.mmvq_rdna3 hip.topk_rows hip.fa_rows_f16 host.replan_async host.upload_evict host.graph_cache host.prefetch_batch host.ckpt_staged host.prewarm hip.graph_reinst; off: hip.inputs_n host.input_defer;" },
        { "trace of inputs_n and input_defer", { { "GGML_KPERF_TRACE", "hip.inputs_n,host.input_defer" } }, false,
            { GGML_KPERF_HIP_INPUTS_N, GGML_KPERF_HOST_INPUT_DEFER }, {}, { GGML_KPERF_HIP_INPUTS_N, GGML_KPERF_HOST_INPUT_DEFER },
            "qwen35moe", "on 93: hip.moe_ncols32" },
        { "trace of ckpt_reuse", { { "GGML_KPERF_TRACE", "host.ckpt_reuse" } }, false,
            { GGML_KPERF_HOST_CKPT_REUSE }, {}, { GGML_KPERF_HOST_CKPT_REUSE },
            "qwen35moe", "on 93: hip.moe_ncols32" },
        { "the memory entries of the server can be turned off", { { "GGML_KPERF_OFF", "host.ckpt_prefill,host.ckpt_pinned,host.state_bounce,host.pcache_pool,host.slot_io_pool" } }, false,
            { GGML_KPERF_HOST_CKPT_REUSE, GGML_KPERF_HOST_INPUT_DEFER },
            { GGML_KPERF_HOST_CKPT_PREFILL, GGML_KPERF_HOST_CKPT_PINNED, GGML_KPERF_HOST_CKPT_PINNED_FLOW, GGML_KPERF_HOST_STATE_BOUNCE, GGML_KPERF_HOST_PCACHE_POOL,
              GGML_KPERF_HOST_SLOT_IO_POOL }, {},
            "qwen35moe", "on 87: hip.moe_ncols32" },
        { "tok_cache can be turned off alone", { { "GGML_KPERF_OFF", "host.tok_cache" } }, false,
            { GGML_KPERF_HOST_SLOT_IO_POOL, GGML_KPERF_HOST_TOPK_FIRST }, { GGML_KPERF_HOST_TOK_CACHE }, {},
            "qwen35moe", "host.pcache_pool host.slot_io_pool hip.sparse_wmma hip.fasparse_dec hip.mmvq_rdna3 hip.topk_rows hip.fa_rows_f16 host.replan_async host.upload_evict host.graph_cache host.prefetch_batch host.ckpt_staged host.prewarm hip.graph_reinst; off: host.tok_cache;" },
        { "replan_async can be turned off alone", { { "GGML_KPERF_OFF", "host.replan_async" } }, false,
            { GGML_KPERF_HOST_INPUT_DEFER, GGML_KPERF_HOST_UPLOAD_EVICT }, { GGML_KPERF_HOST_REPLAN_ASYNC }, {},
            "qwen35", "hip.topk_rows hip.fa_rows_f16 host.upload_evict host.graph_cache host.prefetch_batch host.ckpt_staged host.prewarm hip.graph_reinst qwen35.upq8 qwen35.xs_split qwen35.pfslice qwen35.gdnpf_lds4 qwen35.gdnpf_conv qwen35.xs_dm4 qwen35.xs_dm5 qwen35.xs_pack qwen35.xs_roll5 qwen35.xs_vec6 qwen35.gnorm_ds4 qwen35.normq_ffn qwen35.normq_attn qwen35.agate_ds4 qwen35.gdnpf_small qwen35.xs_body qwen35.upq8_tail qwen35.xs_narrow qwen35.xs_edge6 qwen35.xs_wide qwen35.xs_share qwen35.xs_bal144 qwen35.xs_bal160 qwen35.xs_dots qwen35.xs_stripe qwen35.pfplan qwen35.xs_short; off: host.replan_async;" },
        { "upload_evict can be turned off alone", { { "GGML_KPERF_OFF", "host.upload_evict" } }, false,
            { GGML_KPERF_HOST_REPLAN_ASYNC, GGML_KPERF_HOST_TOK_CACHE }, { GGML_KPERF_HOST_UPLOAD_EVICT }, {},
            "qwen4exp", "qwen4.qsa_coarse_epi qwen4.qsa_ws_alloc host.replan_async qwen4.mtp_eh_pairs host.graph_cache qwen4.mtp_mirror4 qwen4.fill_noleaf host.prefetch_batch qwen4.qsa_coarse_gmax2 qwen4.qsa_coarse_hloop qwen4.qsa_coarse_pair qwen4.ple_mlock host.ckpt_staged host.prewarm hip.graph_reinst qwen4.mtp_eh_q8 qwen4.prefill_event qwen4.gdn_ring qwen4.down_q6 qwen4.hc_keep qwen4.hc_keep_few qwen4.hc_cols qwen4.hc_lo qwen4.hc_up_one qwen4.hc_lo_few qwen4.hc_up_few qwen4.router16 qwen4.moe_rows qwen4.pp_layout; off: host.upload_evict;" },
        { "trace of replan_async", { { "GGML_KPERF_TRACE", "host.replan_async" } }, false,
            { GGML_KPERF_HOST_REPLAN_ASYNC }, {}, { GGML_KPERF_HOST_REPLAN_ASYNC },
            "qwen4exp", "qwen4.qsa_coarse_epi qwen4.qsa_ws_alloc host.replan_async host.upload_evict qwen4.mtp_eh_pairs host.graph_cache qwen4.mtp_mirror4 qwen4.fill_noleaf host.prefetch_batch qwen4.qsa_coarse_gmax2 qwen4.qsa_coarse_hloop qwen4.qsa_coarse_pair qwen4.ple_mlock host.ckpt_staged host.prewarm hip.graph_reinst qwen4.mtp_eh_q8 qwen4.prefill_event qwen4.gdn_ring qwen4.down_q6 qwen4.hc_keep qwen4.hc_keep_few qwen4.hc_cols qwen4.hc_lo qwen4.hc_up_one qwen4.hc_lo_few qwen4.hc_up_few qwen4.router16 qwen4.moe_rows qwen4.pp_layout; off: none;" },
        { "qwen4.fill_noleaf can be turned off alone", { { "GGML_KPERF_OFF", "qwen4.fill_noleaf" } }, false,
            { GGML_KPERF_HOST_REPLAN_ASYNC, GGML_KPERF_HOST_UPLOAD_EVICT, GGML_KPERF_QWEN4_QSA_COARSE_EPI }, { GGML_KPERF_QWEN4_FILL_NOLEAF }, {},
            "qwen4exp", "qwen4.qsa_coarse_epi qwen4.qsa_ws_alloc host.replan_async host.upload_evict qwen4.mtp_eh_pairs host.graph_cache qwen4.mtp_mirror4 host.prefetch_batch qwen4.qsa_coarse_gmax2 qwen4.qsa_coarse_hloop qwen4.qsa_coarse_pair qwen4.ple_mlock host.ckpt_staged host.prewarm hip.graph_reinst qwen4.mtp_eh_q8 qwen4.prefill_event qwen4.gdn_ring qwen4.down_q6 qwen4.hc_keep qwen4.hc_keep_few qwen4.hc_cols qwen4.hc_lo qwen4.hc_up_one qwen4.hc_lo_few qwen4.hc_up_few qwen4.router16 qwen4.moe_rows qwen4.pp_layout; off: qwen4.fill_noleaf;", "qwen4exp" },
        { "qwen4.fill_noleaf needs host.replan_async", { { "GGML_KPERF_OFF", "host.replan_async" } }, false,
            { GGML_KPERF_HOST_UPLOAD_EVICT, GGML_KPERF_QWEN4_QSA_COARSE_EPI }, { GGML_KPERF_HOST_REPLAN_ASYNC, GGML_KPERF_QWEN4_FILL_NOLEAF }, {},
            "qwen4exp", "qwen4.qsa_coarse_epi qwen4.qsa_ws_alloc host.upload_evict qwen4.mtp_eh_pairs host.graph_cache qwen4.mtp_mirror4 host.prefetch_batch qwen4.qsa_coarse_gmax2 qwen4.qsa_coarse_hloop qwen4.qsa_coarse_pair qwen4.ple_mlock host.ckpt_staged host.prewarm hip.graph_reinst qwen4.mtp_eh_q8 qwen4.prefill_event qwen4.gdn_ring qwen4.down_q6 qwen4.hc_keep qwen4.hc_keep_few qwen4.hc_cols qwen4.hc_lo qwen4.hc_up_one qwen4.hc_lo_few qwen4.hc_up_few qwen4.router16 qwen4.moe_rows qwen4.pp_layout; off: host.replan_async qwen4.fill_noleaf;", "qwen4exp" },
        { "qwen4.fill_noleaf is off on qwen35moe", {}, false,
            { GGML_KPERF_HOST_REPLAN_ASYNC }, { GGML_KPERF_QWEN4_FILL_NOLEAF }, {},
            nullptr, nullptr, "qwen35moe" },
        { "prefetch_batch can be turned off alone", { { "GGML_KPERF_OFF", "host.prefetch_batch" } }, false,
            { GGML_KPERF_HOST_REPLAN_ASYNC, GGML_KPERF_HOST_UPLOAD_EVICT, GGML_KPERF_HOST_TOK_CACHE }, { GGML_KPERF_HOST_PREFETCH_BATCH }, {},
            "qwen4exp", "qwen4.qsa_coarse_epi qwen4.qsa_ws_alloc host.replan_async host.upload_evict qwen4.mtp_eh_pairs host.graph_cache qwen4.mtp_mirror4 qwen4.fill_noleaf qwen4.qsa_coarse_gmax2 qwen4.qsa_coarse_hloop qwen4.qsa_coarse_pair qwen4.ple_mlock host.ckpt_staged host.prewarm hip.graph_reinst qwen4.mtp_eh_q8 qwen4.prefill_event qwen4.gdn_ring qwen4.down_q6 qwen4.hc_keep qwen4.hc_keep_few qwen4.hc_cols qwen4.hc_lo qwen4.hc_up_one qwen4.hc_lo_few qwen4.hc_up_few qwen4.router16 qwen4.moe_rows qwen4.pp_layout; off: host.prefetch_batch;" },
        { "trace of prefetch_batch", { { "GGML_KPERF_TRACE", "host.prefetch_batch" } }, false,
            { GGML_KPERF_HOST_PREFETCH_BATCH }, {}, { GGML_KPERF_HOST_PREFETCH_BATCH },
            "qwen4exp", "host.replan_async host.upload_evict qwen4.mtp_eh_pairs host.graph_cache qwen4.mtp_mirror4 qwen4.fill_noleaf host.prefetch_batch qwen4.qsa_coarse_gmax2 qwen4.qsa_coarse_hloop qwen4.qsa_coarse_pair qwen4.ple_mlock host.ckpt_staged host.prewarm hip.graph_reinst qwen4.mtp_eh_q8 qwen4.prefill_event qwen4.gdn_ring qwen4.down_q6 qwen4.hc_keep qwen4.hc_keep_few qwen4.hc_cols qwen4.hc_lo qwen4.hc_up_one qwen4.hc_lo_few qwen4.hc_up_few qwen4.router16 qwen4.moe_rows qwen4.pp_layout; off: none; lossy on: none" },
        { "host.ckpt_staged is on without a gfx1103 device", {}, false,
            { GGML_KPERF_HOST_CKPT_STAGED, GGML_KPERF_HOST_STATE_BOUNCE }, { GGML_KPERF_HOST_REPLAN_ASYNC }, {},
            "qwen35", "host.graph_cache host.ckpt_staged hip.graph_reinst qwen35.upq8 qwen35.xs_split qwen35.pfslice qwen35.gdnpf_lds4 qwen35.gdnpf_conv qwen35.xs_dm4 qwen35.xs_dm5 qwen35.xs_pack qwen35.xs_roll5 qwen35.xs_vec6 qwen35.gnorm_ds4 qwen35.normq_ffn qwen35.normq_attn qwen35.agate_ds4 qwen35.gdnpf_small qwen35.xs_body qwen35.upq8_tail qwen35.xs_narrow qwen35.xs_edge6 qwen35.xs_wide qwen35.xs_share qwen35.xs_bal144 qwen35.xs_bal160 qwen35.xs_dots qwen35.xs_stripe qwen35.pfplan qwen35.xs_short; off: none;", nullptr, false },
        { "host.ckpt_staged can be turned off alone and traced", { { "GGML_KPERF_OFF", "host.ckpt_staged" }, { "GGML_KPERF_TRACE", "host.ckpt_staged" } }, false,
            { GGML_KPERF_HOST_STATE_BOUNCE, GGML_KPERF_HOST_CKPT_PINNED, GGML_KPERF_HOST_CKPT_REUSE }, { GGML_KPERF_HOST_CKPT_STAGED }, { GGML_KPERF_HOST_CKPT_STAGED },
            "qwen35", "host.prefetch_batch host.prewarm hip.graph_reinst qwen35.upq8 qwen35.xs_split qwen35.pfslice qwen35.gdnpf_lds4 qwen35.gdnpf_conv qwen35.xs_dm4 qwen35.xs_dm5 qwen35.xs_pack qwen35.xs_roll5 qwen35.xs_vec6 qwen35.gnorm_ds4 qwen35.normq_ffn qwen35.normq_attn qwen35.agate_ds4 qwen35.gdnpf_small qwen35.xs_body qwen35.upq8_tail qwen35.xs_narrow qwen35.xs_edge6 qwen35.xs_wide qwen35.xs_share qwen35.xs_bal144 qwen35.xs_bal160 qwen35.xs_dots qwen35.xs_stripe qwen35.pfplan qwen35.xs_short; off: host.ckpt_staged;" },
        { "host.prewarm is on with a gfx1103 device", {}, false,
            { GGML_KPERF_HOST_PREWARM, GGML_KPERF_HOST_CKPT_STAGED }, {}, {},
            "qwen35", "host.ckpt_staged host.prewarm hip.graph_reinst qwen35.upq8 qwen35.xs_split qwen35.pfslice qwen35.gdnpf_lds4 qwen35.gdnpf_conv qwen35.xs_dm4 qwen35.xs_dm5 qwen35.xs_pack qwen35.xs_roll5 qwen35.xs_vec6 qwen35.gnorm_ds4 qwen35.normq_ffn qwen35.normq_attn qwen35.agate_ds4 qwen35.gdnpf_small qwen35.xs_body qwen35.upq8_tail qwen35.xs_narrow qwen35.xs_edge6 qwen35.xs_wide qwen35.xs_share qwen35.xs_bal144 qwen35.xs_bal160 qwen35.xs_dots qwen35.xs_stripe qwen35.pfplan qwen35.xs_short; off: none;" },
        { "without a device host.prewarm is off, GGML_KPERF_ON turns it on", { { "GGML_KPERF_ON", "host.prewarm" } }, false,
            { GGML_KPERF_HOST_PREWARM, GGML_KPERF_HOST_CKPT_STAGED }, { GGML_KPERF_HOST_REPLAN_ASYNC }, {},
            "qwen35", "host.graph_cache host.ckpt_staged host.prewarm hip.graph_reinst qwen35.upq8 qwen35.xs_split qwen35.pfslice qwen35.gdnpf_lds4 qwen35.gdnpf_conv qwen35.xs_dm4 qwen35.xs_dm5 qwen35.xs_pack qwen35.xs_roll5 qwen35.xs_vec6 qwen35.gnorm_ds4 qwen35.normq_ffn qwen35.normq_attn qwen35.agate_ds4 qwen35.gdnpf_small qwen35.xs_body qwen35.upq8_tail qwen35.xs_narrow qwen35.xs_edge6 qwen35.xs_wide qwen35.xs_share qwen35.xs_bal144 qwen35.xs_bal160 qwen35.xs_dots qwen35.xs_stripe qwen35.pfplan qwen35.xs_short; off: none;", nullptr, false },
        { "host.prewarm can be turned off alone", { { "GGML_KPERF_OFF", "host.prewarm" } }, false,
            { GGML_KPERF_HOST_CKPT_STAGED, GGML_KPERF_HOST_REPLAN_ASYNC }, { GGML_KPERF_HOST_PREWARM }, {},
            "qwen35", "host.ckpt_staged hip.graph_reinst qwen35.upq8 qwen35.xs_split qwen35.pfslice qwen35.gdnpf_lds4 qwen35.gdnpf_conv qwen35.xs_dm4 qwen35.xs_dm5 qwen35.xs_pack qwen35.xs_roll5 qwen35.xs_vec6 qwen35.gnorm_ds4 qwen35.normq_ffn qwen35.normq_attn qwen35.agate_ds4 qwen35.gdnpf_small qwen35.xs_body qwen35.upq8_tail qwen35.xs_narrow qwen35.xs_edge6 qwen35.xs_wide qwen35.xs_share qwen35.xs_bal144 qwen35.xs_bal160 qwen35.xs_dots qwen35.xs_stripe qwen35.pfplan qwen35.xs_short; off: host.prewarm;" },
        { "without a gfx1103 device the device-validated entries are off", {}, false,
            { GGML_KPERF_HOST_TOK_CACHE, GGML_KPERF_HOST_INPUT_DEFER, GGML_KPERF_HIP_MOE_NCOLS32, GGML_KPERF_QWEN4_KPOOL_INC },
            { GGML_KPERF_HOST_REPLAN_ASYNC, GGML_KPERF_HOST_UPLOAD_EVICT, GGML_KPERF_HOST_PREFETCH_BATCH, GGML_KPERF_QWEN4_PLE_MLOCK, GGML_KPERF_HOST_PREWARM }, {},
            "qwen4exp", "qwen4.qsa_coarse_epi qwen4.qsa_ws_alloc qwen4.mtp_eh_pairs host.graph_cache qwen4.mtp_mirror4 qwen4.qsa_coarse_gmax2 qwen4.qsa_coarse_hloop qwen4.qsa_coarse_pair host.ckpt_staged hip.graph_reinst qwen4.mtp_eh_q8 qwen4.prefill_event qwen4.gdn_ring qwen4.down_q6 qwen4.hc_keep qwen4.hc_keep_few qwen4.hc_cols qwen4.hc_lo qwen4.hc_up_one qwen4.hc_lo_few qwen4.hc_up_few qwen4.router16 qwen4.moe_rows qwen4.pp_layout; off: none; lossy on: none; off without a gfx1103 device: host.replan_async host.upload_evict qwen4.fill_noleaf host.prefetch_batch qwen4.ple_mlock",
            "qwen4exp", false },
        { "without a device, GGML_KPERF_ON turns the named ones on", { { "GGML_KPERF_ON", "host.replan_async,HOST.PREFETCH_BATCH" } }, false,
            { GGML_KPERF_HOST_REPLAN_ASYNC, GGML_KPERF_HOST_PREFETCH_BATCH, GGML_KPERF_HOST_TOK_CACHE }, { GGML_KPERF_HOST_UPLOAD_EVICT, GGML_KPERF_QWEN4_PLE_MLOCK }, {},
            "qwen4exp", "qwen4.qsa_coarse_epi qwen4.qsa_ws_alloc host.replan_async qwen4.mtp_eh_pairs host.graph_cache qwen4.mtp_mirror4 qwen4.fill_noleaf host.prefetch_batch qwen4.qsa_coarse_gmax2 qwen4.qsa_coarse_hloop qwen4.qsa_coarse_pair host.ckpt_staged hip.graph_reinst qwen4.mtp_eh_q8 qwen4.prefill_event qwen4.gdn_ring qwen4.down_q6 qwen4.hc_keep qwen4.hc_keep_few qwen4.hc_cols qwen4.hc_lo qwen4.hc_up_one qwen4.hc_lo_few qwen4.hc_up_few qwen4.router16 qwen4.moe_rows qwen4.pp_layout; off: none; lossy on: none; off without a gfx1103 device: host.upload_evict qwen4.ple_mlock",
            "qwen4exp", false },
        { "without a device, GGML_KPERF_ON=all turns them on, not the lossy entries", { { "GGML_KPERF_ON", "all" } }, false,
            { GGML_KPERF_HOST_REPLAN_ASYNC, GGML_KPERF_HOST_UPLOAD_EVICT, GGML_KPERF_HOST_PREFETCH_BATCH, GGML_KPERF_QWEN4_PLE_MLOCK },
            { GGML_KPERF_QWEN35_Q6K_MMQ, GGML_KPERF_QWEN4_QSA_INDEXER_WMMA }, {},
            "gpt-oss", "host.tok_cache hip.sparse_wmma hip.fasparse_dec hip.mmvq_rdna3 hip.topk_rows hip.fa_rows_f16 host.replan_async host.upload_evict host.graph_cache host.prefetch_batch host.ckpt_staged host.prewarm hip.graph_reinst; off: none; lossy on: none",
            nullptr, false },
        { "without a device, GGML_KPERF_ON=host turns them on", { { "GGML_KPERF_ON", "host" } }, false,
            { GGML_KPERF_HOST_REPLAN_ASYNC, GGML_KPERF_HOST_UPLOAD_EVICT, GGML_KPERF_HOST_PREFETCH_BATCH }, {}, {},
            nullptr, nullptr, nullptr, false },
        { "GGML_KPERF_OFF wins over GGML_KPERF_ON", { { "GGML_KPERF_ON", "all" }, { "GGML_KPERF_OFF", "host.upload_evict" } }, false,
            { GGML_KPERF_HOST_REPLAN_ASYNC, GGML_KPERF_HOST_PREFETCH_BATCH }, { GGML_KPERF_HOST_UPLOAD_EVICT }, {},
            "qwen4exp", "host.replan_async qwen4.mtp_eh_pairs host.graph_cache qwen4.mtp_mirror4 qwen4.fill_noleaf host.prefetch_batch qwen4.qsa_coarse_gmax2 qwen4.qsa_coarse_hloop qwen4.qsa_coarse_pair qwen4.ple_mlock host.ckpt_staged host.prewarm hip.graph_reinst qwen4.mtp_eh_q8 qwen4.prefill_event qwen4.gdn_ring qwen4.down_q6 qwen4.hc_keep qwen4.hc_keep_few qwen4.hc_cols qwen4.hc_lo qwen4.hc_up_one qwen4.hc_lo_few qwen4.hc_up_few qwen4.router16 qwen4.moe_rows qwen4.pp_layout; off: host.upload_evict; lossy on: none",
            "qwen4exp", false },
        { "GGML_KPERF_ON=none keeps the device rule", { { "GGML_KPERF_ON", "none" } }, false,
            { GGML_KPERF_HOST_TOK_CACHE }, { GGML_KPERF_HOST_REPLAN_ASYNC, GGML_KPERF_HOST_UPLOAD_EVICT, GGML_KPERF_HOST_PREFETCH_BATCH, GGML_KPERF_QWEN4_PLE_MLOCK }, {},
            nullptr, nullptr, nullptr, false },
        { "with the device GGML_KPERF_ON changes nothing", { { "GGML_KPERF_ON", "host.upload_evict" } }, false,
            { GGML_KPERF_HOST_REPLAN_ASYNC, GGML_KPERF_HOST_UPLOAD_EVICT, GGML_KPERF_HOST_PREFETCH_BATCH }, {}, {},
            "qwen4exp", "host.replan_async host.upload_evict qwen4.mtp_eh_pairs host.graph_cache qwen4.mtp_mirror4 qwen4.fill_noleaf host.prefetch_batch qwen4.qsa_coarse_gmax2 qwen4.qsa_coarse_hloop qwen4.qsa_coarse_pair qwen4.ple_mlock host.ckpt_staged host.prewarm hip.graph_reinst qwen4.mtp_eh_q8 qwen4.prefill_event qwen4.gdn_ring qwen4.down_q6 qwen4.hc_keep qwen4.hc_keep_few qwen4.hc_cols qwen4.hc_lo qwen4.hc_up_one qwen4.hc_lo_few qwen4.hc_up_few qwen4.router16 qwen4.moe_rows qwen4.pp_layout; off: none; lossy on: none" },
        { "GGML_KPERF_ON with a device-validated entry gives no warning", { { "GGML_KPERF_ON", "host.replan_async,qwen4.ple_mlock" } }, false,
            { GGML_KPERF_HOST_REPLAN_ASYNC, GGML_KPERF_QWEN4_PLE_MLOCK, GGML_KPERF_QWEN4_FILL_NOLEAF }, { GGML_KPERF_HOST_UPLOAD_EVICT, GGML_KPERF_HOST_PREFETCH_BATCH }, {},
            nullptr, nullptr, "qwen4exp", false, nullptr, "GGML_KPERF_ON" },
        { "GGML_KPERF_ON with a family warns which entries it turns on", { { "GGML_KPERF_ON", "host" } }, false,
            { GGML_KPERF_HOST_REPLAN_ASYNC, GGML_KPERF_HOST_UPLOAD_EVICT, GGML_KPERF_HOST_PREFETCH_BATCH }, { GGML_KPERF_QWEN4_PLE_MLOCK }, {},
            nullptr, nullptr, "qwen4exp", false, "GGML_KPERF_ON: 'host' turns on host.replan_async host.upload_evict host.prefetch_batch host.prewarm\n" },
        { "GGML_KPERF_ON=all warns which entries it turns on", { { "GGML_KPERF_ON", "all" } }, false,
            { GGML_KPERF_HOST_REPLAN_ASYNC, GGML_KPERF_HOST_UPLOAD_EVICT, GGML_KPERF_HOST_PREFETCH_BATCH, GGML_KPERF_QWEN4_PLE_MLOCK }, {}, {},
            nullptr, nullptr, "qwen4exp", false, "GGML_KPERF_ON: 'all' turns on host.replan_async host.upload_evict host.prefetch_batch qwen4.ple_mlock host.prewarm\n" },
        { "GGML_KPERF_ON with an entry that is not device-validated warns that it has no effect", { { "GGML_KPERF_ON", "hip.moe_ncols32" } }, false,
            { GGML_KPERF_HIP_MOE_NCOLS32 }, { GGML_KPERF_HOST_REPLAN_ASYNC, GGML_KPERF_HOST_UPLOAD_EVICT, GGML_KPERF_HOST_PREFETCH_BATCH, GGML_KPERF_QWEN4_PLE_MLOCK }, {},
            nullptr, nullptr, "qwen4exp", false,
            "GGML_KPERF_ON: 'hip.moe_ncols32' has no effect: the variable turns on only the device-validated entries (host.replan_async host.upload_evict host.prefetch_batch qwen4.ple_mlock host.prewarm) and the entries that need them\n" },
        { "GGML_KPERF_ON with a family without device-validated entries warns that it has no effect", { { "GGML_KPERF_ON", "qwen35moe" } }, false,
            { GGML_KPERF_QWEN35MOE_MTPSTORE }, { GGML_KPERF_HOST_REPLAN_ASYNC, GGML_KPERF_HOST_UPLOAD_EVICT, GGML_KPERF_HOST_PREFETCH_BATCH, GGML_KPERF_QWEN4_PLE_MLOCK }, {},
            nullptr, nullptr, "qwen4exp", false, "GGML_KPERF_ON: 'qwen35moe' has no effect" },
        { "GGML_KPERF_ON with an entry that needs a device-validated entry warns that it has no effect alone", { { "GGML_KPERF_ON", "qwen4.fill_noleaf" } }, false,
            {}, { GGML_KPERF_HOST_REPLAN_ASYNC, GGML_KPERF_QWEN4_FILL_NOLEAF }, {},
            nullptr, nullptr, "qwen4exp", false, "GGML_KPERF_ON: 'qwen4.fill_noleaf' has no effect" },
        { "GGML_KPERF_ON with an unknown name aborts", { { "GGML_KPERF_ON", "host.no_such_entry" } }, true, {}, {}, {}, nullptr, nullptr },
        { "GGML_KPERF_ON with a lossy entry aborts", { { "GGML_KPERF_ON", "qwen35.q6k_mmq" } }, true, {}, {}, {}, nullptr, nullptr },
        { "the device rule also holds for the model scope", {}, false,
            { GGML_KPERF_HIP_SPARSE_WMMA }, { GGML_KPERF_HOST_UPLOAD_EVICT }, {},
            nullptr, nullptr, "qwen35moe", false },
        { "without a device, qwen4.fill_noleaf is off through its need host.replan_async", {}, false,
            { GGML_KPERF_QWEN4_QSA_WS_ALLOC, GGML_KPERF_QWEN4_MTP_EH_PAIRS, GGML_KPERF_HOST_GRAPH_CACHE }, { GGML_KPERF_HOST_REPLAN_ASYNC, GGML_KPERF_QWEN4_FILL_NOLEAF }, {},
            "qwen4exp", "host.graph_cache qwen4.mtp_mirror4 qwen4.qsa_coarse_gmax2 qwen4.qsa_coarse_hloop qwen4.qsa_coarse_pair host.ckpt_staged hip.graph_reinst qwen4.mtp_eh_q8 qwen4.prefill_event qwen4.gdn_ring qwen4.down_q6 qwen4.hc_keep qwen4.hc_keep_few qwen4.hc_cols qwen4.hc_lo qwen4.hc_up_one qwen4.hc_lo_few qwen4.hc_up_few qwen4.router16 qwen4.moe_rows qwen4.pp_layout; off: none; lossy on: none; off without a gfx1103 device: host.replan_async host.upload_evict qwen4.fill_noleaf host.prefetch_batch qwen4.ple_mlock",
            "qwen4exp", false },
        { "without a device, GGML_KPERF_ON=host.replan_async also turns qwen4.fill_noleaf on", { { "GGML_KPERF_ON", "host.replan_async" } }, false,
            { GGML_KPERF_HOST_REPLAN_ASYNC, GGML_KPERF_QWEN4_FILL_NOLEAF }, { GGML_KPERF_HOST_UPLOAD_EVICT, GGML_KPERF_HOST_PREFETCH_BATCH }, {},
            "qwen4exp", "host.graph_cache qwen4.mtp_mirror4 qwen4.fill_noleaf qwen4.qsa_coarse_gmax2 qwen4.qsa_coarse_hloop qwen4.qsa_coarse_pair host.ckpt_staged hip.graph_reinst qwen4.mtp_eh_q8 qwen4.prefill_event qwen4.gdn_ring qwen4.down_q6 qwen4.hc_keep qwen4.hc_keep_few qwen4.hc_cols qwen4.hc_lo qwen4.hc_up_one qwen4.hc_lo_few qwen4.hc_up_few qwen4.router16 qwen4.moe_rows qwen4.pp_layout; off: none; lossy on: none; off without a gfx1103 device: host.upload_evict host.prefetch_batch qwen4.ple_mlock",
            "qwen4exp", false },
        { "start-up line with a gfx1103 device", {}, false, {}, {}, {}, nullptr, nullptr, nullptr, true, nullptr, nullptr,
            "ggml_kperf: 203 of 205 entries on, off: none, lossy on: none\n" },
        { "start-up line without a device: the device-validated entries are not counted", {}, false, {}, {}, {}, nullptr, nullptr, nullptr, false, nullptr, nullptr,
            "ggml_kperf: 197 of 205 entries on, off: none, lossy on: none, off without a gfx1103 device: host.replan_async host.upload_evict qwen4.fill_noleaf host.prefetch_batch qwen4.ple_mlock host.prewarm\n" },
        { "start-up line without a device, GGML_KPERF_ON=host.replan_async", { { "GGML_KPERF_ON", "host.replan_async" } }, false, {}, {}, {},
            nullptr, nullptr, nullptr, false, nullptr, nullptr,
            "ggml_kperf: 199 of 205 entries on, off: none, lossy on: none, off without a gfx1103 device: host.upload_evict host.prefetch_batch qwen4.ple_mlock host.prewarm, GGML_KPERF_ON: host.replan_async\n" },
        { "qwen4.ple_mlock can be turned off alone", { { "GGML_KPERF_OFF", "qwen4.ple_mlock" } }, false,
            { GGML_KPERF_HOST_UPLOAD_EVICT, GGML_KPERF_HOST_PREFETCH_BATCH, GGML_KPERF_QWEN4_QSA_COARSE_HLOOP, GGML_KPERF_QWEN4_FILL_NOLEAF }, { GGML_KPERF_QWEN4_PLE_MLOCK }, {},
            "qwen4exp", "host.prefetch_batch qwen4.qsa_coarse_gmax2 qwen4.qsa_coarse_hloop qwen4.qsa_coarse_pair host.ckpt_staged host.prewarm hip.graph_reinst qwen4.mtp_eh_q8 qwen4.prefill_event qwen4.gdn_ring qwen4.down_q6 qwen4.hc_keep qwen4.hc_keep_few qwen4.hc_cols qwen4.hc_lo qwen4.hc_up_one qwen4.hc_lo_few qwen4.hc_up_few qwen4.router16 qwen4.moe_rows qwen4.pp_layout; off: qwen4.ple_mlock; lossy on: none", "qwen4exp" },
        { "the qwen4 family turns qwen4.ple_mlock off", { { "GGML_KPERF_OFF", "qwen4" } }, false,
            { GGML_KPERF_HOST_UPLOAD_EVICT, GGML_KPERF_HOST_PREFETCH_BATCH, GGML_KPERF_QWEN35MOE_MVSHARE }, { GGML_KPERF_QWEN4_PLE_MLOCK, GGML_KPERF_QWEN4_HC_FUSE }, {},
            "qwen4exp", " qwen4.fill_noleaf qwen4.qsa_coarse_gmax2 qwen4.qsa_coarse_hloop qwen4.qsa_coarse_pair qwen4.ple_mlock qwen4.mtp_eh_q8 qwen4.prefill_event qwen4.gdn_ring qwen4.down_q6 qwen4.hc_keep qwen4.hc_keep_few qwen4.hc_cols qwen4.hc_lo qwen4.hc_up_one qwen4.hc_lo_few qwen4.hc_up_few qwen4.router16 qwen4.moe_rows qwen4.pp_layout; lossy on: none", "qwen4exp" },
        { "all turns qwen4.ple_mlock off", { { "GGML_KPERF_OFF", "all" } }, false,
            {}, { GGML_KPERF_QWEN4_PLE_MLOCK, GGML_KPERF_HOST_UPLOAD_EVICT }, {},
            "qwen4exp", " qwen4.qsa_coarse_gmax2 qwen4.qsa_coarse_hloop qwen4.qsa_coarse_pair qwen4.ple_mlock host.ckpt_staged host.prewarm hip.graph_reinst qwen4.mtp_eh_q8 qwen4.prefill_event qwen4.gdn_ring qwen4.down_q6 qwen4.hc_keep qwen4.hc_keep_few qwen4.hc_cols qwen4.hc_lo qwen4.hc_up_one qwen4.hc_lo_few qwen4.hc_up_few qwen4.router16 qwen4.moe_rows qwen4.pp_layout; lossy on: none", "qwen4exp" },
        { "trace of qwen4.ple_mlock", { { "GGML_KPERF_TRACE", "qwen4.ple_mlock" } }, false,
            { GGML_KPERF_QWEN4_PLE_MLOCK }, {}, { GGML_KPERF_QWEN4_PLE_MLOCK },
            "qwen4exp", "qwen4.qsa_coarse_hloop qwen4.qsa_coarse_pair qwen4.ple_mlock host.ckpt_staged host.prewarm hip.graph_reinst qwen4.mtp_eh_q8 qwen4.prefill_event qwen4.gdn_ring qwen4.down_q6 qwen4.hc_keep qwen4.hc_keep_few qwen4.hc_cols qwen4.hc_lo qwen4.hc_up_one qwen4.hc_lo_few qwen4.hc_up_few qwen4.router16 qwen4.moe_rows qwen4.pp_layout; off: none; lossy on: none", "qwen4exp" },
        { "without a device, GGML_KPERF_ON=qwen4.ple_mlock turns it on", { { "GGML_KPERF_ON", "qwen4.ple_mlock" } }, false,
            { GGML_KPERF_QWEN4_PLE_MLOCK, GGML_KPERF_HOST_GRAPH_CACHE },
            { GGML_KPERF_HOST_REPLAN_ASYNC, GGML_KPERF_HOST_UPLOAD_EVICT, GGML_KPERF_HOST_PREFETCH_BATCH, GGML_KPERF_QWEN4_FILL_NOLEAF }, {},
            "qwen4exp", "host.graph_cache qwen4.mtp_mirror4 qwen4.qsa_coarse_gmax2 qwen4.qsa_coarse_hloop qwen4.qsa_coarse_pair qwen4.ple_mlock host.ckpt_staged hip.graph_reinst qwen4.mtp_eh_q8 qwen4.prefill_event qwen4.gdn_ring qwen4.down_q6 qwen4.hc_keep qwen4.hc_keep_few qwen4.hc_cols qwen4.hc_lo qwen4.hc_up_one qwen4.hc_lo_few qwen4.hc_up_few qwen4.router16 qwen4.moe_rows qwen4.pp_layout; off: none; lossy on: none; off without a gfx1103 device: host.replan_async host.upload_evict qwen4.fill_noleaf host.prefetch_batch",
            "qwen4exp", false },
        { "without a device, GGML_KPERF_ON=host leaves qwen4.ple_mlock off", { { "GGML_KPERF_ON", "host" } }, false,
            { GGML_KPERF_HOST_REPLAN_ASYNC, GGML_KPERF_HOST_UPLOAD_EVICT, GGML_KPERF_HOST_PREFETCH_BATCH, GGML_KPERF_QWEN4_FILL_NOLEAF }, { GGML_KPERF_QWEN4_PLE_MLOCK }, {},
            "qwen4exp", "qwen4.qsa_coarse_hloop qwen4.qsa_coarse_pair host.ckpt_staged host.prewarm hip.graph_reinst qwen4.mtp_eh_q8 qwen4.prefill_event qwen4.gdn_ring qwen4.down_q6 qwen4.hc_keep qwen4.hc_keep_few qwen4.hc_cols qwen4.hc_lo qwen4.hc_up_one qwen4.hc_lo_few qwen4.hc_up_few qwen4.router16 qwen4.moe_rows qwen4.pp_layout; off: none; lossy on: none; off without a gfx1103 device: qwen4.ple_mlock",
            "qwen4exp", false },
        { "without a device, GGML_KPERF_OFF wins over GGML_KPERF_ON=qwen4.ple_mlock", { { "GGML_KPERF_ON", "qwen4.ple_mlock" }, { "GGML_KPERF_OFF", "qwen4.ple_mlock" } }, false,
            { GGML_KPERF_HOST_GRAPH_CACHE }, { GGML_KPERF_QWEN4_PLE_MLOCK }, {},
            "qwen4exp", "qwen4.qsa_coarse_hloop qwen4.qsa_coarse_pair host.ckpt_staged hip.graph_reinst qwen4.mtp_eh_q8 qwen4.prefill_event qwen4.gdn_ring qwen4.down_q6 qwen4.hc_keep qwen4.hc_keep_few qwen4.hc_cols qwen4.hc_lo qwen4.hc_up_one qwen4.hc_lo_few qwen4.hc_up_few qwen4.router16 qwen4.moe_rows qwen4.pp_layout; off: qwen4.ple_mlock; lossy on: none; off without a gfx1103 device: host.replan_async host.upload_evict qwen4.fill_noleaf host.prefetch_batch",
            "qwen4exp", false },
        { "qwen4.ple_mlock is off on qwen35moe", {}, false,
            { GGML_KPERF_HOST_UPLOAD_EVICT }, { GGML_KPERF_QWEN4_PLE_MLOCK }, {},
            nullptr, nullptr, "qwen35moe" },
        { "qwen4.ple_mlock is off on qwen35", {}, false,
            { GGML_KPERF_HOST_UPLOAD_EVICT }, { GGML_KPERF_QWEN4_PLE_MLOCK }, {},
            nullptr, nullptr, "qwen35" },
        { "qwen4.ple_mlock is off on gpt-oss", {}, false,
            { GGML_KPERF_HOST_UPLOAD_EVICT }, { GGML_KPERF_QWEN4_PLE_MLOCK }, {},
            nullptr, nullptr, "gpt-oss" },
        { "qwen4.ple_mlock is off on gemma3n (a PLE architecture that is not validated)", {}, false,
            { GGML_KPERF_HOST_UPLOAD_EVICT }, { GGML_KPERF_QWEN4_PLE_MLOCK }, {},
            nullptr, nullptr, "gemma3n" },
        { "trace of tok_cache", { { "GGML_KPERF_TRACE", "host.tok_cache" } }, false,
            { GGML_KPERF_HOST_TOK_CACHE }, {}, { GGML_KPERF_HOST_TOK_CACHE },
            "qwen35", "host.slot_io_pool host.tok_cache hip.sparse_wmma hip.fasparse_dec hip.mmvq_rdna3 hip.topk_rows hip.fa_rows_f16 host.replan_async host.upload_evict host.graph_cache host.prefetch_batch host.ckpt_staged host.prewarm hip.graph_reinst qwen35.upq8 qwen35.xs_split qwen35.pfslice qwen35.gdnpf_lds4 qwen35.gdnpf_conv qwen35.xs_dm4 qwen35.xs_dm5 qwen35.xs_pack qwen35.xs_roll5 qwen35.xs_vec6 qwen35.gnorm_ds4 qwen35.normq_ffn qwen35.normq_attn qwen35.agate_ds4 qwen35.gdnpf_small qwen35.xs_body qwen35.upq8_tail qwen35.xs_narrow qwen35.xs_edge6 qwen35.xs_wide qwen35.xs_share qwen35.xs_bal144 qwen35.xs_bal160 qwen35.xs_dots qwen35.xs_stripe qwen35.pfplan qwen35.xs_short; off: none;" },
        { "ckpt_pinned can be turned off alone", { { "GGML_KPERF_OFF", "host.ckpt_pinned" } }, false,
            { GGML_KPERF_HOST_CKPT_REUSE, GGML_KPERF_HOST_CKPT_PREFILL, GGML_KPERF_HOST_STATE_BOUNCE }, { GGML_KPERF_HOST_CKPT_PINNED, GGML_KPERF_HOST_CKPT_PINNED_FLOW }, {},
            "qwen35", "host.ckpt_reuse hip.inputs_n host.input_defer host.ckpt_prefill host.state_bounce host.pcache_pool host.slot_io_pool host.tok_cache hip.sparse_wmma hip.fasparse_dec hip.mmvq_rdna3 hip.topk_rows hip.fa_rows_f16 host.replan_async host.upload_evict host.graph_cache host.prefetch_batch host.ckpt_staged host.prewarm hip.graph_reinst qwen35.upq8 qwen35.xs_split qwen35.pfslice qwen35.gdnpf_lds4 qwen35.gdnpf_conv qwen35.xs_dm4 qwen35.xs_dm5 qwen35.xs_pack qwen35.xs_roll5 qwen35.xs_vec6 qwen35.gnorm_ds4 qwen35.normq_ffn qwen35.normq_attn qwen35.agate_ds4 qwen35.gdnpf_small qwen35.xs_body qwen35.upq8_tail qwen35.xs_narrow qwen35.xs_edge6 qwen35.xs_wide qwen35.xs_share qwen35.xs_bal144 qwen35.xs_bal160 qwen35.xs_dots qwen35.xs_stripe qwen35.pfplan qwen35.xs_short; off: host.ckpt_pinned host.ckpt_pinned_flow;" },
        { "ckpt_pinned_flow can be turned off alone", { { "GGML_KPERF_OFF", "host.ckpt_pinned_flow" } }, false,
            { GGML_KPERF_HOST_CKPT_REUSE, GGML_KPERF_HOST_CKPT_PREFILL, GGML_KPERF_HOST_CKPT_PINNED, GGML_KPERF_HOST_STATE_BOUNCE }, { GGML_KPERF_HOST_CKPT_PINNED_FLOW }, {},
            "qwen35", "host.ckpt_reuse hip.inputs_n host.input_defer host.ckpt_prefill host.ckpt_pinned host.state_bounce host.pcache_pool host.slot_io_pool host.tok_cache hip.sparse_wmma hip.fasparse_dec hip.mmvq_rdna3 hip.topk_rows hip.fa_rows_f16 host.replan_async host.upload_evict host.graph_cache host.prefetch_batch host.ckpt_staged host.prewarm hip.graph_reinst qwen35.upq8 qwen35.xs_split qwen35.pfslice qwen35.gdnpf_lds4 qwen35.gdnpf_conv qwen35.xs_dm4 qwen35.xs_dm5 qwen35.xs_pack qwen35.xs_roll5 qwen35.xs_vec6 qwen35.gnorm_ds4 qwen35.normq_ffn qwen35.normq_attn qwen35.agate_ds4 qwen35.gdnpf_small qwen35.xs_body qwen35.upq8_tail qwen35.xs_narrow qwen35.xs_edge6 qwen35.xs_wide qwen35.xs_share qwen35.xs_bal144 qwen35.xs_bal160 qwen35.xs_dots qwen35.xs_stripe qwen35.pfplan qwen35.xs_short; off: host.ckpt_pinned_flow;" },
        { "trace of ckpt_pinned_flow", { { "GGML_KPERF_TRACE", "host.ckpt_pinned_flow" } }, false,
            { GGML_KPERF_HOST_CKPT_PINNED, GGML_KPERF_HOST_CKPT_PINNED_FLOW }, {}, { GGML_KPERF_HOST_CKPT_PINNED_FLOW },
            "qwen35", "host.ckpt_pinned host.ckpt_pinned_flow host.state_bounce host.pcache_pool host.slot_io_pool host.tok_cache hip.sparse_wmma hip.fasparse_dec hip.mmvq_rdna3 hip.topk_rows hip.fa_rows_f16 host.replan_async host.upload_evict host.graph_cache host.prefetch_batch host.ckpt_staged host.prewarm hip.graph_reinst qwen35.upq8 qwen35.xs_split qwen35.pfslice qwen35.gdnpf_lds4 qwen35.gdnpf_conv qwen35.xs_dm4 qwen35.xs_dm5 qwen35.xs_pack qwen35.xs_roll5 qwen35.xs_vec6 qwen35.gnorm_ds4 qwen35.normq_ffn qwen35.normq_attn qwen35.agate_ds4 qwen35.gdnpf_small qwen35.xs_body qwen35.upq8_tail qwen35.xs_narrow qwen35.xs_edge6 qwen35.xs_wide qwen35.xs_share qwen35.xs_bal144 qwen35.xs_bal160 qwen35.xs_dots qwen35.xs_stripe qwen35.pfplan qwen35.xs_short; off: none;" },
        { "trace of the memory entries of the server", { { "GGML_KPERF_TRACE", "host.ckpt_prefill,host.ckpt_pinned,host.state_bounce,host.pcache_pool,host.slot_io_pool" } }, false,
            { GGML_KPERF_HOST_CKPT_PREFILL, GGML_KPERF_HOST_SLOT_IO_POOL }, {},
            { GGML_KPERF_HOST_CKPT_PREFILL, GGML_KPERF_HOST_CKPT_PINNED, GGML_KPERF_HOST_STATE_BOUNCE, GGML_KPERF_HOST_PCACHE_POOL, GGML_KPERF_HOST_SLOT_IO_POOL },
            "qwen35moe", "on 93: hip.moe_ncols32" },
        { "gdnn_pre needs gdnn", { { "GGML_KPERF_OFF", "qwen35moe.gdnn" } }, false,
            { GGML_KPERF_QWEN35MOE_PREPN, GGML_KPERF_QWEN35MOE_MVSHAREN, GGML_KPERF_QWEN35MOE_BAN },
            { GGML_KPERF_QWEN35MOE_GDNN, GGML_KPERF_QWEN35MOE_GDNN_PRE, GGML_KPERF_QWEN35MOE_GDN_REPLAY }, {},
            "qwen35moe", "; off: qwen35moe.gdnn qwen35moe.gdnn_pre qwen35moe.gdn_replay;" },
        { "gdn_replay can be turned off", { { "GGML_KPERF_OFF", "qwen35moe.gdn_replay" } }, false,
            { GGML_KPERF_QWEN35MOE_GDNN, GGML_KPERF_QWEN35MOE_GDNN_PRE, GGML_KPERF_QWEN35MOE_PREPN }, { GGML_KPERF_QWEN35MOE_GDN_REPLAY }, {},
            "qwen35moe", "on 92: hip.moe_ncols32 hip.mmq_dense_order hip.mmq_kquant_order hip.mmq_dense_pipe hip.mmq_dense_fma hip.mmq_dense_valu hip.mmq_kquant_xs qwen35moe.mvshare" },
        { "mvsharen, ban and gdnn_pre can be turned off", { { "GGML_KPERF_OFF", "qwen35moe.mvsharen,qwen35moe.ban,qwen35moe.gdnn_pre" } }, false,
            { GGML_KPERF_QWEN35MOE_MVSHARE, GGML_KPERF_QWEN35MOE_BA1, GGML_KPERF_QWEN35MOE_GDNN },
            { GGML_KPERF_QWEN35MOE_MVSHAREN, GGML_KPERF_QWEN35MOE_MV8, GGML_KPERF_QWEN35MOE_BAN, GGML_KPERF_QWEN35MOE_GDNN_PRE,
              GGML_KPERF_QWEN35MOE_GDN_REPLAY }, {},
            "qwen35moe", "on 88: hip.moe_ncols32 hip.mmq_dense_order hip.mmq_kquant_order hip.mmq_dense_pipe hip.mmq_dense_fma hip.mmq_dense_valu hip.mmq_kquant_xs qwen35moe.mvshare qwen35moe.ba1" },
        { "mv8 can be turned off", { { "GGML_KPERF_OFF", "qwen35moe.mv8" } }, false,
            { GGML_KPERF_QWEN35MOE_MVSHAREN, GGML_KPERF_QWEN35MOE_BAN, GGML_KPERF_QWEN35MOE_DECQ8 }, { GGML_KPERF_QWEN35MOE_MV8 }, {},
            "qwen35moe", "on 92: hip.moe_ncols32 hip.mmq_dense_order hip.mmq_kquant_order hip.mmq_dense_pipe hip.mmq_dense_fma hip.mmq_dense_valu hip.mmq_kquant_xs qwen35moe.mvshare qwen35moe.mvsharen qwen35moe.ba1" },
        { "mv8 needs mvsharen", { { "GGML_KPERF_OFF", "qwen35moe.mvsharen" } }, false,
            { GGML_KPERF_QWEN35MOE_MVSHARE, GGML_KPERF_QWEN35MOE_BAN }, { GGML_KPERF_QWEN35MOE_MVSHAREN, GGML_KPERF_QWEN35MOE_MV8 }, {},
            "qwen35moe", "; off: qwen35moe.mvsharen qwen35moe.mv8;" },
        { "trace of mv8", { { "GGML_KPERF_TRACE", "qwen35moe.mv8" } }, false,
            { GGML_KPERF_QWEN35MOE_MV8 }, {}, { GGML_KPERF_QWEN35MOE_MV8 },
            "qwen35moe", "on 93: hip.moe_ncols32" },
        { "pfvalu needs pfattn", { { "GGML_KPERF_OFF", "qwen35moe.pfattn" } }, false,
            { GGML_KPERF_QWEN35MOE_PFOFFSET, GGML_KPERF_QWEN35_PFVALU }, { GGML_KPERF_QWEN35MOE_PFATTN, GGML_KPERF_QWEN35MOE_PFVALU, GGML_KPERF_QWEN35MOE_FA8Q8, GGML_KPERF_QWEN35MOE_PFQPRE, GGML_KPERF_QWEN35MOE_PFKEEP, GGML_KPERF_QWEN35MOE_PFSLICE, GGML_KPERF_QWEN35MOE_PFPLANAR }, {},
            "qwen35moe", "; off: qwen35moe.pfattn qwen35moe.pfvalu qwen35moe.fa8q8 qwen35moe.pfqpre qwen35moe.pfkeep qwen35moe.pfslice qwen35moe.pfplanar;" },
        { "fagqa4_burst can be turned off, fa4pipe needs it", { { "GGML_KPERF_OFF", "qwen35moe.fagqa4_burst" } }, false,
            { GGML_KPERF_QWEN35MOE_FAGQA4, GGML_KPERF_QWEN35MOE_FA4VALU }, { GGML_KPERF_QWEN35MOE_FAGQA4_BURST, GGML_KPERF_QWEN35MOE_FA4PIPE }, {},
            "qwen35moe", "on 91: hip.moe_ncols32 hip.mmq_dense_order hip.mmq_kquant_order hip.mmq_dense_pipe hip.mmq_dense_fma hip.mmq_dense_valu hip.mmq_kquant_xs qwen35moe.mvshare" },
        { "fa4valu can be turned off, fa4pipe does not need it", { { "GGML_KPERF_OFF", "qwen35moe.fa4valu" } }, false,
            { GGML_KPERF_QWEN35MOE_FAGQA4, GGML_KPERF_QWEN35MOE_FAGQA4_BURST, GGML_KPERF_QWEN35MOE_FA4PIPE, GGML_KPERF_QWEN35MOE_PFVALU }, { GGML_KPERF_QWEN35MOE_FA4VALU }, {},
            "qwen35moe", "qwen35moe.fagqa4 qwen35moe.fagqa4_burst qwen35moe.fa4pipe qwen35moe.pfattn qwen35moe.pfvalu " },
        { "fa4valu off: the start-up count", { { "GGML_KPERF_OFF", "qwen35moe.fa4valu" } }, false,
            {}, { GGML_KPERF_QWEN35MOE_FA4VALU }, {},
            "qwen35moe", "on 92: hip.moe_ncols32 hip.mmq_dense_order hip.mmq_kquant_order hip.mmq_dense_pipe hip.mmq_dense_fma hip.mmq_dense_valu hip.mmq_kquant_xs qwen35moe.mvshare" },
        { "trace of fa4valu", { { "GGML_KPERF_TRACE", "qwen35moe.fa4valu" } }, false,
            { GGML_KPERF_QWEN35MOE_FA4VALU }, {}, { GGML_KPERF_QWEN35MOE_FA4VALU },
            nullptr, nullptr },
        { "fa4pipe can be turned off", { { "GGML_KPERF_OFF", "qwen35moe.fa4pipe" } }, false,
            { GGML_KPERF_QWEN35MOE_FAGQA4, GGML_KPERF_QWEN35MOE_FAGQA4_BURST, GGML_KPERF_QWEN35MOE_FA4VALU }, { GGML_KPERF_QWEN35MOE_FA4PIPE }, {},
            "qwen35moe", "on 92: hip.moe_ncols32 hip.mmq_dense_order hip.mmq_kquant_order hip.mmq_dense_pipe hip.mmq_dense_fma hip.mmq_dense_valu hip.mmq_kquant_xs qwen35moe.mvshare" },
        { "fa4pipe off is in the list", { { "GGML_KPERF_OFF", "qwen35moe.fa4pipe" } }, false,
            {}, { GGML_KPERF_QWEN35MOE_FA4PIPE }, {},
            "qwen35moe", "; off: qwen35moe.fa4pipe;" },
        { "fa4pipe needs fagqa4_burst", { { "GGML_KPERF_OFF", "qwen35moe.fagqa4_burst" } }, false,
            { GGML_KPERF_QWEN35MOE_FA4VALU }, { GGML_KPERF_QWEN35MOE_FAGQA4_BURST, GGML_KPERF_QWEN35MOE_FA4PIPE }, {},
            "qwen35moe", "; off: qwen35moe.fagqa4_burst qwen35moe.fa4pipe;" },
        { "trace of fa4pipe", { { "GGML_KPERF_TRACE", "qwen35moe.fa4pipe" } }, false,
            { GGML_KPERF_QWEN35MOE_FA4PIPE }, {}, { GGML_KPERF_QWEN35MOE_FA4PIPE },
            "qwen35moe", "on 93: hip.moe_ncols32" },
        { "fa8q8 can be turned off", { { "GGML_KPERF_OFF", "qwen35moe.fa8q8" } }, false,
            { GGML_KPERF_QWEN35MOE_PFVALU, GGML_KPERF_QWEN35MOE_PFOFFSET, GGML_KPERF_QWEN35MOE_FA4VALU }, { GGML_KPERF_QWEN35MOE_FA8Q8 }, {},
            "qwen35moe", "on 92: hip.moe_ncols32 hip.mmq_dense_order hip.mmq_kquant_order hip.mmq_dense_pipe hip.mmq_dense_fma hip.mmq_dense_valu hip.mmq_kquant_xs qwen35moe.mvshare" },
        { "fa8q8 needs pfvalu", { { "GGML_KPERF_OFF", "qwen35moe.pfvalu" } }, false,
            { GGML_KPERF_QWEN35MOE_PFATTN, GGML_KPERF_QWEN35_PFVALU, GGML_KPERF_QWEN35_PFQPRE }, { GGML_KPERF_QWEN35MOE_PFVALU, GGML_KPERF_QWEN35MOE_FA8Q8, GGML_KPERF_QWEN35MOE_PFQPRE, GGML_KPERF_QWEN35MOE_PFKEEP, GGML_KPERF_QWEN35MOE_PFSLICE, GGML_KPERF_QWEN35MOE_PFPLANAR }, {},
            "qwen35moe", "; off: qwen35moe.pfvalu qwen35moe.fa8q8 qwen35moe.pfqpre qwen35moe.pfkeep qwen35moe.pfslice qwen35moe.pfplanar;" },
        { "trace of fa8q8", { { "GGML_KPERF_TRACE", "qwen35moe.fa8q8" } }, false,
            { GGML_KPERF_QWEN35MOE_FA8Q8 }, {}, { GGML_KPERF_QWEN35MOE_FA8Q8 },
            "qwen35moe", "qwen35moe.pfattn qwen35moe.pfvalu qwen35moe.fa8q8 qwen35moe.pfqpre qwen35moe.pfkeep qwen35moe.pfslice qwen35moe.pfoffset qwen35moe.pfplanar " },
        { "pfqpre can be turned off", { { "GGML_KPERF_OFF", "qwen35.pfqpre,qwen35moe.pfqpre" } }, false,
            { GGML_KPERF_QWEN35_PFVALU, GGML_KPERF_QWEN35MOE_PFVALU, GGML_KPERF_QWEN35MOE_FA8Q8, GGML_KPERF_QWEN35MOE_PFPLANAR }, { GGML_KPERF_QWEN35_PFQPRE, GGML_KPERF_QWEN35MOE_PFQPRE, GGML_KPERF_QWEN35MOE_PFKEEP, GGML_KPERF_QWEN35MOE_PFSLICE }, {},
            "qwen35moe", "qwen35moe.pfvalu qwen35moe.fa8q8 qwen35moe.pfoffset qwen35moe.pfplanar " },
        { "fa8q8 can be turned off without pfqpre", { { "GGML_KPERF_OFF", "qwen35moe.fa8q8" } }, false,
            { GGML_KPERF_QWEN35MOE_PFVALU, GGML_KPERF_QWEN35MOE_PFQPRE }, { GGML_KPERF_QWEN35MOE_FA8Q8 }, {},
            "qwen35moe", "qwen35moe.pfvalu qwen35moe.pfqpre qwen35moe.pfkeep qwen35moe.pfslice qwen35moe.pfoffset " },
        { "qwen35.pfqpre needs qwen35.pfvalu", { { "GGML_KPERF_OFF", "qwen35.pfvalu" } }, false,
            { GGML_KPERF_QWEN35_PFATTN, GGML_KPERF_QWEN35MOE_PFVALU, GGML_KPERF_QWEN35MOE_PFQPRE }, { GGML_KPERF_QWEN35_PFVALU, GGML_KPERF_QWEN35_PFQPRE }, {},
            "qwen35", "; off: qwen35.pfvalu qwen35.pfqpre qwen35.pfslice qwen35.pfplan;" },
        { "qwen35.pfslice needs pfqpre", { { "GGML_KPERF_OFF", "qwen35.pfqpre" } }, false,
            { GGML_KPERF_QWEN35_PFVALU, GGML_KPERF_QWEN35MOE_PFSLICE }, { GGML_KPERF_QWEN35_PFSLICE }, {},
            "qwen35", "off: qwen35.pfqpre qwen35.pfslice qwen35.pfplan;" },
        { "trace paired GQA4 prefill", { { "GGML_KPERF_TRACE", "qwen35.pfslice" } }, false,
            { GGML_KPERF_QWEN35_PFSLICE }, { GGML_KPERF_QWEN35MOE_PFSLICE }, { GGML_KPERF_QWEN35_PFSLICE }, nullptr, nullptr, "qwen35" },
        { "paired GQA4 off leaves pfqpre on", { { "GGML_KPERF_OFF", "qwen35.pfslice" } }, false,
            { GGML_KPERF_QWEN35_PFQPRE }, { GGML_KPERF_QWEN35_PFSLICE, GGML_KPERF_QWEN35_PFPLAN }, {}, "qwen35", "off: qwen35.pfslice qwen35.pfplan;", "qwen35" },
        { "trace the GQA4 prefill plan", { { "GGML_KPERF_TRACE", "qwen35.pfplan" } }, false,
            { GGML_KPERF_QWEN35_PFPLAN }, {}, { GGML_KPERF_QWEN35_PFPLAN }, nullptr, nullptr, "qwen35" },
        { "plan off leaves the original GQA4 pairs on", { { "GGML_KPERF_OFF", "qwen35.pfplan" } }, false,
            { GGML_KPERF_QWEN35_PFQPRE, GGML_KPERF_QWEN35_PFSLICE }, { GGML_KPERF_QWEN35_PFPLAN }, {}, "qwen35", "off: qwen35.pfplan;", "qwen35" },
        { "no GQA4 prefill plan for Qwen4", {}, false,
            { GGML_KPERF_QWEN35MOE_PFSLICE }, { GGML_KPERF_QWEN35_PFPLAN }, {}, nullptr, nullptr, "qwen4exp" },
        { "trace of pfqpre", { { "GGML_KPERF_TRACE", "qwen35.pfqpre,qwen35moe.pfqpre" } }, false,
            { GGML_KPERF_QWEN35_PFQPRE, GGML_KPERF_QWEN35MOE_PFQPRE }, {}, { GGML_KPERF_QWEN35_PFQPRE, GGML_KPERF_QWEN35MOE_PFQPRE },
            "qwen35", "qwen35.pfattn qwen35.pfvalu qwen35.pfqpre qwen35.gluq8 " },
        { "pfkeep can be turned off", { { "GGML_KPERF_OFF", "qwen35moe.pfkeep" } }, false,
            { GGML_KPERF_QWEN35MOE_PFVALU, GGML_KPERF_QWEN35MOE_PFQPRE, GGML_KPERF_QWEN35MOE_FA8Q8, GGML_KPERF_QWEN35_PFQPRE, GGML_KPERF_QWEN35MOE_PFPLANAR }, { GGML_KPERF_QWEN35MOE_PFKEEP, GGML_KPERF_QWEN35MOE_PFSLICE }, {},
            "qwen35moe", "qwen35moe.pfvalu qwen35moe.fa8q8 qwen35moe.pfqpre qwen35moe.pfoffset " },
        { "pfkeep off has the start-up count", { { "GGML_KPERF_OFF", "qwen35moe.pfkeep" } }, false,
            {}, { GGML_KPERF_QWEN35MOE_PFKEEP, GGML_KPERF_QWEN35MOE_PFSLICE }, {},
            "qwen35moe", "on 91: hip.moe_ncols32 hip.mmq_dense_order hip.mmq_kquant_order hip.mmq_dense_pipe hip.mmq_dense_fma hip.mmq_dense_valu hip.mmq_kquant_xs qwen35moe.mvshare" },
        { "pfkeep needs pfqpre", { { "GGML_KPERF_OFF", "qwen35moe.pfqpre" } }, false,
            { GGML_KPERF_QWEN35MOE_PFVALU, GGML_KPERF_QWEN35_PFQPRE }, { GGML_KPERF_QWEN35MOE_PFQPRE, GGML_KPERF_QWEN35MOE_PFKEEP, GGML_KPERF_QWEN35MOE_PFSLICE }, {},
            "qwen35moe", "; off: qwen35moe.pfqpre qwen35moe.pfkeep qwen35moe.pfslice;" },
        { "trace of pfkeep", { { "GGML_KPERF_TRACE", "qwen35moe.pfkeep" } }, false,
            { GGML_KPERF_QWEN35MOE_PFKEEP, GGML_KPERF_QWEN35MOE_PFSLICE }, {}, { GGML_KPERF_QWEN35MOE_PFKEEP },
            "qwen35", "qwen35.pfattn qwen35.pfvalu qwen35.pfqpre qwen35.gluq8 " },
        { "pfslice can be turned off", { { "GGML_KPERF_OFF", "qwen35moe.pfslice" } }, false,
            { GGML_KPERF_QWEN35MOE_PFQPRE, GGML_KPERF_QWEN35MOE_PFKEEP, GGML_KPERF_QWEN35MOE_PFOFFSET, GGML_KPERF_QWEN35MOE_PFPLANAR }, { GGML_KPERF_QWEN35MOE_PFSLICE }, {},
            "qwen35moe", "qwen35moe.pfqpre qwen35moe.pfkeep qwen35moe.pfoffset qwen35moe.pfplanar " },
        { "pfslice off has the start-up count", { { "GGML_KPERF_OFF", "qwen35moe.pfslice" } }, false,
            {}, { GGML_KPERF_QWEN35MOE_PFSLICE }, {},
            "qwen35moe", "on 92: hip.moe_ncols32 hip.mmq_dense_order hip.mmq_kquant_order hip.mmq_dense_pipe hip.mmq_dense_fma hip.mmq_dense_valu hip.mmq_kquant_xs qwen35moe.mvshare" },
        { "pfslice needs pfkeep", { { "GGML_KPERF_OFF", "qwen35moe.pfkeep" } }, false,
            { GGML_KPERF_QWEN35MOE_PFQPRE, GGML_KPERF_QWEN35MOE_PFPLANAR }, { GGML_KPERF_QWEN35MOE_PFKEEP, GGML_KPERF_QWEN35MOE_PFSLICE }, {},
            "qwen35moe", "; off: qwen35moe.pfkeep qwen35moe.pfslice;" },
        { "pfslice stays on without pfplanar", { { "GGML_KPERF_OFF", "qwen35moe.pfplanar" } }, false,
            { GGML_KPERF_QWEN35MOE_PFKEEP, GGML_KPERF_QWEN35MOE_PFSLICE }, { GGML_KPERF_QWEN35MOE_PFPLANAR }, {},
            "qwen35moe", "; off: qwen35moe.pfplanar;" },
        { "trace of pfslice", { { "GGML_KPERF_TRACE", "qwen35moe.pfslice" } }, false,
            { GGML_KPERF_QWEN35MOE_PFSLICE }, {}, { GGML_KPERF_QWEN35MOE_PFSLICE },
            "qwen35moe", "on 93: hip.moe_ncols32" },
        { "pfplanar can be turned off", { { "GGML_KPERF_OFF", "qwen35moe.pfplanar" } }, false,
            { GGML_KPERF_QWEN35MOE_PFVALU, GGML_KPERF_QWEN35MOE_PFQPRE, GGML_KPERF_QWEN35MOE_PFKEEP, GGML_KPERF_QWEN35MOE_PFSLICE, GGML_KPERF_QWEN35MOE_PFOFFSET }, { GGML_KPERF_QWEN35MOE_PFPLANAR }, {},
            "qwen35moe", "qwen35moe.pfqpre qwen35moe.pfkeep qwen35moe.pfslice qwen35moe.pfoffset qwen35moe.exptail " },
        { "pfplanar off has the start-up count", { { "GGML_KPERF_OFF", "qwen35moe.pfplanar" } }, false,
            {}, { GGML_KPERF_QWEN35MOE_PFPLANAR }, {},
            "qwen35moe", "on 92: hip.moe_ncols32 hip.mmq_dense_order hip.mmq_kquant_order hip.mmq_dense_pipe hip.mmq_dense_fma hip.mmq_dense_valu hip.mmq_kquant_xs qwen35moe.mvshare" },
        { "pfplanar stays on without pfqpre and pfoffset", { { "GGML_KPERF_OFF", "qwen35moe.pfqpre,qwen35moe.pfoffset" } }, false,
            { GGML_KPERF_QWEN35MOE_PFVALU, GGML_KPERF_QWEN35MOE_PFPLANAR }, { GGML_KPERF_QWEN35MOE_PFQPRE, GGML_KPERF_QWEN35MOE_PFKEEP, GGML_KPERF_QWEN35MOE_PFSLICE, GGML_KPERF_QWEN35MOE_PFOFFSET }, {},
            "qwen35moe", "; off: qwen35moe.pfqpre qwen35moe.pfkeep qwen35moe.pfslice qwen35moe.pfoffset;" },
        { "trace of pfplanar", { { "GGML_KPERF_TRACE", "qwen35moe.pfplanar" } }, false,
            { GGML_KPERF_QWEN35MOE_PFPLANAR }, {}, { GGML_KPERF_QWEN35MOE_PFPLANAR },
            "qwen35moe", "on 93: hip.moe_ncols32" },
        { "prepn_load can be turned off", { { "GGML_KPERF_OFF", "qwen35moe.prepn_load" } }, false,
            { GGML_KPERF_QWEN35MOE_BAN, GGML_KPERF_QWEN35MOE_PREPN, GGML_KPERF_QWEN35MOE_GDN_REPLAY },
            { GGML_KPERF_QWEN35MOE_PREPN_LOAD }, {},
            "qwen35moe", "on 92: hip.moe_ncols32 hip.mmq_dense_order hip.mmq_kquant_order hip.mmq_dense_pipe hip.mmq_dense_fma hip.mmq_dense_valu hip.mmq_kquant_xs qwen35moe.mvshare" },
        { "ban can be turned off", { { "GGML_KPERF_OFF", "qwen35moe.ban" } }, false,
            { GGML_KPERF_QWEN35MOE_BA1, GGML_KPERF_QWEN35MOE_PREPN_LOAD }, { GGML_KPERF_QWEN35MOE_BAN }, {},
            "qwen35moe", "; off: qwen35moe.ban;" },
        { "prepn_load needs prepn", { { "GGML_KPERF_OFF", "qwen35moe.prepn" } }, false,
            { GGML_KPERF_QWEN35MOE_BAN, GGML_KPERF_QWEN35MOE_GDN_REPLAY }, { GGML_KPERF_QWEN35MOE_PREPN, GGML_KPERF_QWEN35MOE_PREPN_LOAD }, {},
            "qwen35moe", "; off: qwen35moe.prepn qwen35moe.prepn_load;" },
        { "trace of prepn_load", { { "GGML_KPERF_TRACE", "qwen35moe.prepn_load" } }, false,
            { GGML_KPERF_QWEN35MOE_PREPN_LOAD }, {},
            { GGML_KPERF_QWEN35MOE_PREPN_LOAD },
            nullptr, nullptr },
        { "gdn8 can be turned off", { { "GGML_KPERF_OFF", "qwen35moe.gdn8" } }, false,
            { GGML_KPERF_QWEN35MOE_PREPN, GGML_KPERF_QWEN35MOE_GDNN, GGML_KPERF_QWEN35MOE_GDN_REPLAY, GGML_KPERF_QWEN35MOE_POSTN, GGML_KPERF_QWEN35MOE_BAN },
            { GGML_KPERF_QWEN35MOE_GDN8 }, {},
            "qwen35moe", "on 92: hip.moe_ncols32 hip.mmq_dense_order hip.mmq_kquant_order hip.mmq_dense_pipe hip.mmq_dense_fma hip.mmq_dense_valu hip.mmq_kquant_xs qwen35moe.mvshare" },
        { "gdn8 stays on without the ops it extends", { { "GGML_KPERF_OFF", "qwen35moe.gdn_replay,qwen35moe.prepn" } }, false,
            { GGML_KPERF_QWEN35MOE_GDN8, GGML_KPERF_QWEN35MOE_GDNN }, { GGML_KPERF_QWEN35MOE_GDN_REPLAY, GGML_KPERF_QWEN35MOE_PREPN }, {},
            "qwen35moe", "qwen35moe.gdnn qwen35moe.gdnn_pre qwen35moe.postn qwen35moe.gdn8 qwen35moe.convpf" },
        { "trace of gdn8", { { "GGML_KPERF_TRACE", "qwen35moe.gdn8" } }, false,
            { GGML_KPERF_QWEN35MOE_GDN8 }, {}, { GGML_KPERF_QWEN35MOE_GDN8 },
            nullptr, nullptr },
        { "mmids, gluq8 and upq8 need exptail", { { "GGML_KPERF_OFF", "qwen35moe.exptail" } }, false,
            { GGML_KPERF_QWEN35MOE_QSHARE, GGML_KPERF_QWEN35MOE_IDSHARE },
            { GGML_KPERF_QWEN35MOE_EXPTAIL, GGML_KPERF_QWEN35MOE_MMIDS, GGML_KPERF_QWEN35MOE_GLUQ8, GGML_KPERF_QWEN35MOE_UPQ8 }, {},
            "qwen35moe", "; off: qwen35moe.exptail qwen35moe.mmids qwen35moe.gluq8 qwen35moe.upq8;" },
        { "idshare needs qshare", { { "GGML_KPERF_OFF", "qwen35moe.qshare" } }, false,
            { GGML_KPERF_QWEN35MOE_EXPTAIL, GGML_KPERF_QWEN35MOE_GLUQ8 }, { GGML_KPERF_QWEN35MOE_QSHARE, GGML_KPERF_QWEN35MOE_IDSHARE }, {},
            "qwen35moe", "; off: qwen35moe.qshare qwen35moe.idshare;" },
        { "mmids, gluq8 and idshare can be turned off", { { "GGML_KPERF_OFF", "qwen35moe.mmids,qwen35moe.gluq8,qwen35moe.idshare" } }, false,
            { GGML_KPERF_QWEN35MOE_EXPTAIL, GGML_KPERF_QWEN35MOE_QSHARE },
            { GGML_KPERF_QWEN35MOE_MMIDS, GGML_KPERF_QWEN35MOE_GLUQ8, GGML_KPERF_QWEN35MOE_IDSHARE }, {},
            "qwen35moe", "on 89: hip.moe_ncols32 hip.mmq_dense_order hip.mmq_kquant_order hip.mmq_dense_pipe hip.mmq_dense_fma hip.mmq_dense_valu hip.mmq_kquant_xs qwen35moe.mvshare" },
        { "qwen35.fagqa4 can be turned off", { { "GGML_KPERF_OFF", "qwen35.fagqa4" } }, false,
            { GGML_KPERF_QWEN35_FAGQA, GGML_KPERF_QWEN35MOE_FAGQA4 }, { GGML_KPERF_QWEN35_FAGQA4 }, {},
            "qwen35", "on 77: hip.moe_ncols32 hip.mmq_dense_order hip.mmq_kquant_order hip.mmq_dense_pipe hip.mmq_dense_fma hip.mmq_dense_valu hip.mmq_kquant_xs qwen35.mvshare" },
        { "convpf_small needs convpf", { { "GGML_KPERF_OFF", "qwen35.convpf" } }, false,
            { GGML_KPERF_QWEN35_FAGQA, GGML_KPERF_QWEN35MOE_CONVPF }, { GGML_KPERF_QWEN35_CONVPF, GGML_KPERF_QWEN35_CONVPF_SMALL, GGML_KPERF_QWEN35_CONVL2 }, {},
            "qwen35", "; off: qwen35.convpf qwen35.convpf_small qwen35.convl2;" },
        { "lossy entries need their variable", { { "GGML_QWEN35_Q6K_MMQ", "1" } }, false,
            { GGML_KPERF_QWEN35_Q6K_MMQ }, {}, {},
            "qwen35", "lossy on: qwen35.q6k_mmq" },
        { "lossy entry of another family", { { "GGML_QWEN35_Q6K_MMQ", "1" } }, false,
            { GGML_KPERF_QWEN35_Q6K_MMQ }, {}, {},
            "qwen35moe", "; lossy on: qwen35.q6k_mmq" },
        { "long off list", { { "GGML_KPERF_OFF", "qwen35moe" }, { "GGML_QWEN35_Q6K_MMQ", "1" } }, false,
            { GGML_KPERF_QWEN35_Q6K_MMQ }, { GGML_KPERF_QWEN35MOE_MTPSTORE, GGML_KPERF_QWEN35MOE_MTPSTORE_RESERVE }, {},
            "qwen35moe", "qwen35moe.pfmmn qwen35moe.pfmmn_ba qwen35moe.pfattnpost qwen35moe.pfq8_nof32 qwen35moe.mtpstore qwen35moe.mtpstore_reserve; lossy on: qwen35.q6k_mmq" },
        { "all", { { "GGML_KPERF_OFF", "all" }, { "GGML_QWEN35_Q6K_MMQ", "1" } }, false,
            {}, { GGML_KPERF_HIP_MOE_NCOLS32, GGML_KPERF_QWEN35_Q6K_MMQ, GGML_KPERF_QWEN35MOE_PFMMN }, {},
            "qwen35moe", "on 0:" },
        { "none and empty", { { "GGML_KPERF_OFF", " none, " } }, false,
            { GGML_KPERF_HIP_MOE_NCOLS32, GGML_KPERF_QWEN35MOE_FAGQA4 }, {}, {},
            "qwen35moe", "off: none" },
        { "family", { { "GGML_KPERF_OFF", "Qwen35" } }, false,
            { GGML_KPERF_QWEN35MOE_GDN1, GGML_KPERF_HIP_MMQ_KQUANT_ORDER }, { GGML_KPERF_QWEN35_GDN1, GGML_KPERF_QWEN35_GLUQ8, GGML_KPERF_QWEN35_QSHARE, GGML_KPERF_QWEN35_PFADDNORM, GGML_KPERF_QWEN35_PFATTN, GGML_KPERF_QWEN35_PFVALU, GGML_KPERF_QWEN35_PFQPRE }, {},
            "qwen35", "on 33: hip.moe_ncols32 hip.mmq_dense_order hip.mmq_kquant_order hip.mmq_dense_pipe hip.mmq_dense_fma hip.mmq_dense_valu hip.mmq_kquant_xs host.lazy_clone host.mask_rows host.mask_seqpos host.topk_first host.ckpt_reuse hip.inputs_n host.input_defer host.ckpt_prefill host.ckpt_pinned host.ckpt_pinned_flow host.state_bounce host.pcache_pool host.slot_io_pool host.tok_cache hip.sparse_wmma hip.fasparse_dec hip.mmvq_rdna3 hip.topk_rows hip.fa_rows_f16 host.replan_async host.upload_evict host.graph_cache host.prefetch_batch host.ckpt_staged host.prewarm hip.graph_reinst;" },
        { "qwen35.pfvalu needs qwen35.pfattn", { { "GGML_KPERF_OFF", "qwen35.pfattn" } }, false,
            { GGML_KPERF_QWEN35_GDN1, GGML_KPERF_QWEN35MOE_PFATTN, GGML_KPERF_QWEN35MOE_PFVALU },
            { GGML_KPERF_QWEN35_PFATTN, GGML_KPERF_QWEN35_PFVALU, GGML_KPERF_QWEN35_PFQPRE }, {},
            "qwen35", "on 73: hip.moe_ncols32 hip.mmq_dense_order hip.mmq_kquant_order hip.mmq_dense_pipe hip.mmq_dense_fma hip.mmq_dense_valu hip.mmq_kquant_xs qwen35.mvshare qwen35.prep1 qwen35.gdn1 qwen35.post1 qwen35.convpf qwen35.convpf_small qwen35.gdnpf qwen35.gdnpf_order qwen35.gdnpf_sync qwen35.convl2 qwen35.fagqa qwen35.fagqa4 qwen35.gluq8 qwen35.qshare qwen35.pfaddnorm host.lazy_clone host.mask_rows host.mask_seqpos host.topk_first host.ckpt_reuse hip.inputs_n host.input_defer host.ckpt_prefill host.ckpt_pinned host.ckpt_pinned_flow host.state_bounce host.pcache_pool host.slot_io_pool host.tok_cache hip.sparse_wmma hip.fasparse_dec hip.mmvq_rdna3 hip.topk_rows hip.fa_rows_f16 host.replan_async host.upload_evict host.graph_cache host.prefetch_batch host.ckpt_staged host.prewarm hip.graph_reinst qwen35.upq8 qwen35.xs_split qwen35.gdnpf_lds4 qwen35.gdnpf_conv qwen35.xs_dm4 qwen35.xs_dm5 qwen35.xs_pack qwen35.xs_roll5 qwen35.xs_vec6 qwen35.gnorm_ds4 qwen35.normq_ffn qwen35.normq_attn qwen35.agate_ds4 qwen35.gdnpf_small qwen35.xs_body qwen35.upq8_tail qwen35.xs_narrow qwen35.xs_edge6 qwen35.xs_wide qwen35.xs_share qwen35.xs_bal144 qwen35.xs_bal160 qwen35.xs_dots qwen35.xs_stripe qwen35.xs_short; off: qwen35.pfattn qwen35.pfvalu qwen35.pfqpre qwen35.pfslice qwen35.pfplan;" },
        { "two entry names", { { "GGML_KPERF_OFF", "qwen35moe.fagqa4,qwen35moe.FFN1" } }, false,
            { GGML_KPERF_QWEN35MOE_FAGQA, GGML_KPERF_QWEN35MOE_FFNM }, { GGML_KPERF_QWEN35MOE_FAGQA4, GGML_KPERF_QWEN35MOE_FAGQA4_BURST, GGML_KPERF_QWEN35MOE_FA4VALU, GGML_KPERF_QWEN35MOE_FA4PIPE, GGML_KPERF_QWEN35MOE_FFN1 }, {},
            "qwen35moe", "off: qwen35moe.ffn1 qwen35moe.fagqa4 qwen35moe.fagqa4_burst qwen35moe.fa4valu qwen35moe.fa4pipe;" },
        { "needs", { { "GGML_KPERF_OFF", "hip.moe_ncols32 qwen35moe.ffnm qwen35moe.convpf qwen35moe.pfattn" } }, false,
            { GGML_KPERF_QWEN35MOE_FAGQA },
            { GGML_KPERF_QWEN35MOE_FFNM_Q32,
              GGML_KPERF_QWEN35MOE_CONVPFRS, GGML_KPERF_QWEN35MOE_CONVL2, GGML_KPERF_QWEN35MOE_PFVALU, GGML_KPERF_QWEN35MOE_FA8Q8,
              GGML_KPERF_QWEN35MOE_PFQPRE, GGML_KPERF_QWEN35MOE_PFKEEP, GGML_KPERF_QWEN35MOE_PFSLICE, GGML_KPERF_QWEN35MOE_PFPLANAR, GGML_KPERF_QWEN35MOE_SUMNORM }, {},
            "qwen35moe", "off: hip.moe_ncols32 qwen35moe.convpf qwen35moe.convpfrs qwen35moe.convl2 qwen35moe.ffnm qwen35moe.ffnm_q32 qwen35moe.pfattn qwen35moe.pfvalu qwen35moe.fa8q8 qwen35moe.pfqpre qwen35moe.pfkeep qwen35moe.pfslice qwen35moe.pfplanar qwen35moe.sumnorm;" },
        { "trace", { { "GGML_KPERF_TRACE", "hip.moe_ncols32 qwen35moe" } }, false,
            { GGML_KPERF_HIP_MOE_NCOLS32 }, {},
            { GGML_KPERF_HIP_MOE_NCOLS32, GGML_KPERF_QWEN35MOE_MVSHARE, GGML_KPERF_QWEN35MOE_MVSHAREN, GGML_KPERF_QWEN35MOE_MV8, GGML_KPERF_QWEN35MOE_BA1, GGML_KPERF_QWEN35MOE_BAN,
              GGML_KPERF_QWEN35MOE_PREP1, GGML_KPERF_QWEN35MOE_GDN1,
              GGML_KPERF_QWEN35MOE_POST1, GGML_KPERF_QWEN35MOE_RS1, GGML_KPERF_QWEN35MOE_PREPN, GGML_KPERF_QWEN35MOE_PREPN_LOAD, GGML_KPERF_QWEN35MOE_GDNN,
              GGML_KPERF_QWEN35MOE_GDNN_PRE, GGML_KPERF_QWEN35MOE_GDN_REPLAY, GGML_KPERF_QWEN35MOE_POSTN, GGML_KPERF_QWEN35MOE_GDN8,
              GGML_KPERF_QWEN35MOE_CONVPF, GGML_KPERF_QWEN35MOE_CONVPFRS, GGML_KPERF_QWEN35MOE_CONVL2, GGML_KPERF_QWEN35MOE_GDNPF, GGML_KPERF_QWEN35MOE_GDNPF_ORDER, GGML_KPERF_QWEN35MOE_GDNPF_SYNC, GGML_KPERF_QWEN35MOE_GDNPF_LDS,
              GGML_KPERF_QWEN35MOE_GDNPF_LDS4, GGML_KPERF_QWEN35MOE_GDNPF_CONV,
              GGML_KPERF_QWEN35MOE_FFN1, GGML_KPERF_QWEN35MOE_FFNM,
              GGML_KPERF_QWEN35MOE_FFNM_Q32, GGML_KPERF_QWEN35MOE_FAGQA,
              GGML_KPERF_QWEN35MOE_FAGQA4, GGML_KPERF_QWEN35MOE_FAGQA4_BURST, GGML_KPERF_QWEN35MOE_FA4VALU, GGML_KPERF_QWEN35MOE_FA4PIPE, GGML_KPERF_QWEN35MOE_PFATTN,
              GGML_KPERF_QWEN35MOE_PFVALU, GGML_KPERF_QWEN35MOE_FA8Q8, GGML_KPERF_QWEN35MOE_PFQPRE, GGML_KPERF_QWEN35MOE_PFKEEP, GGML_KPERF_QWEN35MOE_PFSLICE, GGML_KPERF_QWEN35MOE_PFOFFSET, GGML_KPERF_QWEN35MOE_PFPLANAR, GGML_KPERF_QWEN35MOE_EXPTAIL,
              GGML_KPERF_QWEN35MOE_MMIDS, GGML_KPERF_QWEN35MOE_GLUQ8, GGML_KPERF_QWEN35MOE_UPQ8, GGML_KPERF_QWEN35MOE_QSHARE, GGML_KPERF_QWEN35MOE_IDSHARE,
              GGML_KPERF_QWEN35MOE_PFQ8, GGML_KPERF_QWEN35MOE_FFNTAIL, GGML_KPERF_QWEN35MOE_SHGLUQ8, GGML_KPERF_QWEN35MOE_PFRES, GGML_KPERF_QWEN35MOE_ACTQ8, GGML_KPERF_QWEN35MOE_DECQ8, GGML_KPERF_QWEN35MOE_ADDNORM, GGML_KPERF_QWEN35MOE_ATTNPRE, GGML_KPERF_QWEN35MOE_ATTNPOST,
              GGML_KPERF_QWEN35MOE_SUMNORM, GGML_KPERF_QWEN35MOE_PFMMN, GGML_KPERF_QWEN35MOE_PFMMN_BA, GGML_KPERF_QWEN35MOE_PFATTNPOST, GGML_KPERF_QWEN35MOE_PFQ8_NOF32,
              GGML_KPERF_QWEN35MOE_MTPSTORE, GGML_KPERF_QWEN35MOE_MTPSTORE_RESERVE },
            nullptr, nullptr },
        { "trace off entry", { { "GGML_KPERF_TRACE", "qwen35moe.ffn1" }, { "GGML_KPERF_OFF", "qwen35moe.ffn1" } }, false,
            {}, { GGML_KPERF_QWEN35MOE_FFN1 }, { GGML_KPERF_QWEN35MOE_FFN1 },
            nullptr, nullptr },
        { "unknown name in OFF aborts", { { "GGML_KPERF_OFF", "qwen35moe.fagqa,qwen35moe.fagqa5" } }, true, {}, {}, {}, nullptr, nullptr },
        { "a variable name aborts", { { "GGML_KPERF_OFF", "GGML_QWEN35_Q6K_MMQ" } }, true, {}, {}, {}, nullptr, nullptr },
        { "unknown entry of a known family aborts", { { "GGML_KPERF_OFF", "qwen35moe.pfmm" } }, true, {}, {}, {}, nullptr, nullptr },
        { "unknown name in TRACE aborts", { { "GGML_KPERF_TRACE", "nosuch.bogus" } }, true, {}, {}, {}, nullptr, nullptr },
        { "model scope: qwen4exp lists verified shared entries only", {}, false,
            { GGML_KPERF_HIP_MMQ_DENSE_PIPE, GGML_KPERF_HOST_TOPK_FIRST,
              GGML_KPERF_QWEN35MOE_MVSHARE, GGML_KPERF_QWEN35MOE_MVSHAREN, GGML_KPERF_QWEN35MOE_MV8,
              GGML_KPERF_QWEN35MOE_PREP1, GGML_KPERF_QWEN35MOE_GDN1, GGML_KPERF_QWEN35MOE_POST1, GGML_KPERF_QWEN35MOE_RS1,
              GGML_KPERF_QWEN35MOE_PREPN, GGML_KPERF_QWEN35MOE_PREPN_LOAD, GGML_KPERF_QWEN35MOE_GDNN, GGML_KPERF_QWEN35MOE_GDNN_PRE,
              GGML_KPERF_QWEN35MOE_GDN_REPLAY, GGML_KPERF_QWEN35MOE_POSTN, GGML_KPERF_QWEN35MOE_GDN8,
              GGML_KPERF_QWEN35MOE_CONVPF, GGML_KPERF_QWEN35MOE_CONVPFRS, GGML_KPERF_QWEN35MOE_CONVL2,
              GGML_KPERF_QWEN35MOE_GDNPF, GGML_KPERF_QWEN35MOE_GDNPF_ORDER, GGML_KPERF_QWEN35MOE_GDNPF_SYNC,
              GGML_KPERF_QWEN35MOE_FFN1, GGML_KPERF_QWEN35MOE_FFNM, GGML_KPERF_QWEN35MOE_FFNM_Q32,
              GGML_KPERF_QWEN35MOE_PFATTN, GGML_KPERF_QWEN35MOE_PFVALU, GGML_KPERF_QWEN35MOE_FA8Q8,
              GGML_KPERF_QWEN35MOE_PFQPRE, GGML_KPERF_QWEN35MOE_PFKEEP, GGML_KPERF_QWEN35MOE_PFSLICE,
              GGML_KPERF_QWEN35MOE_PFOFFSET, GGML_KPERF_QWEN35MOE_PFPLANAR,
              GGML_KPERF_QWEN35MOE_EXPTAIL, GGML_KPERF_QWEN35MOE_MMIDS, GGML_KPERF_QWEN35MOE_GLUQ8, GGML_KPERF_QWEN35MOE_UPQ8,
              GGML_KPERF_QWEN35MOE_QSHARE, GGML_KPERF_QWEN35MOE_IDSHARE,
              GGML_KPERF_QWEN35MOE_PFQ8, GGML_KPERF_QWEN35MOE_FFNTAIL, GGML_KPERF_QWEN35MOE_SHGLUQ8, GGML_KPERF_QWEN35MOE_ACTQ8, GGML_KPERF_QWEN35MOE_DECQ8,
              GGML_KPERF_QWEN35MOE_ATTNPRE, GGML_KPERF_QWEN35MOE_ATTNPOST, GGML_KPERF_QWEN35MOE_PFMMN, GGML_KPERF_QWEN35MOE_PFATTNPOST,
              GGML_KPERF_QWEN35MOE_PFQ8_NOF32, GGML_KPERF_QWEN35MOE_MTPSTORE, GGML_KPERF_QWEN35MOE_MTPSTORE_RESERVE, GGML_KPERF_QWEN4_QSA_PFATTN, GGML_KPERF_QWEN4_QSA_PFATTN_PIPE, GGML_KPERF_QWEN4_QSA_INDEXER,
              GGML_KPERF_QWEN4_QSA_KCOMPACT, GGML_KPERF_QWEN4_QSA_INDEXER_TOPK, GGML_KPERF_QWEN4_QSA_TOPK_STREAM2, GGML_KPERF_QWEN4_QSA_PA32, GGML_KPERF_QWEN4_QSA_POOL_RANGE, GGML_KPERF_QWEN4_QSA_DENSE_SHALLOW, GGML_KPERF_QWEN4_QSA_KV_WINDOW, GGML_KPERF_HIP_SPARSE_WMMA, GGML_KPERF_QWEN4_HC_FUSE, GGML_KPERF_QWEN4_HC_UP_PRE, GGML_KPERF_QWEN4_HC_POST_NOF32, GGML_KPERF_QWEN4_HC_DOWN_Q8, GGML_KPERF_QWEN4_HC_UP_OCC, GGML_KPERF_QWEN4_HC_DOWN_SPLIT, GGML_KPERF_QWEN4_HC_UP_FMA, GGML_KPERF_QWEN4_HC_DOWN_FMA, GGML_KPERF_QWEN4_PLE_TAIL, GGML_KPERF_QWEN4_PLE_QUERY, GGML_KPERF_QWEN4_HC_INIT_NORM, GGML_KPERF_QWEN4_HC_NOF32_ALIAS, GGML_KPERF_QWEN4_PLE_CONV,
              GGML_KPERF_QWEN4_QSA_DEC_DIRECT, GGML_KPERF_QWEN4_KPOOL_INC, GGML_KPERF_QWEN4_KPOOL_PERSIST, GGML_KPERF_QWEN4_QSA_COARSE_V3, GGML_KPERF_QWEN4_QSA_COARSE_EPI, GGML_KPERF_QWEN4_QSA_WS_ALLOC, GGML_KPERF_QWEN4_MTP_EH_PAIRS,
              GGML_KPERF_QWEN4_FILL_NOLEAF,
              GGML_KPERF_QWEN4_QSA_COARSE_GMAX2, GGML_KPERF_QWEN4_QSA_COARSE_HLOOP, GGML_KPERF_QWEN4_QSA_COARSE_PAIR, GGML_KPERF_QWEN4_QSA_PW_PAIR, GGML_KPERF_QWEN4_PLE_MLOCK },
            { GGML_KPERF_QWEN35MOE_FAGQA, GGML_KPERF_QWEN35MOE_PFRES, GGML_KPERF_QWEN35MOE_ADDNORM, GGML_KPERF_QWEN35_GDN1, GGML_KPERF_QWEN4_QSA_INDEXER_WMMA }, {},
            "qwen4exp", "on 147: hip.moe_ncols32 hip.mmq_dense_order hip.mmq_kquant_order hip.mmq_dense_pipe hip.mmq_dense_fma hip.mmq_dense_valu hip.mmq_kquant_xs qwen35moe.mvshare qwen35moe.mvsharen qwen35moe.mv8 qwen35moe.prep1 qwen35moe.gdn1 qwen35moe.post1 qwen35moe.rs1 qwen35moe.prepn qwen35moe.prepn_load qwen35moe.gdnn qwen35moe.gdnn_pre qwen35moe.gdn_replay qwen35moe.postn qwen35moe.gdn8 qwen35moe.convpf qwen35moe.convpfrs qwen35moe.convl2 qwen35moe.gdnpf qwen35moe.gdnpf_order qwen35moe.gdnpf_sync qwen35moe.gdnpf_lds qwen35moe.gdnpf_lds4 qwen35moe.gdnpf_conv qwen35moe.ffn1 qwen35moe.ffnm qwen35moe.ffnm_q32 qwen35moe.pfattn qwen35moe.pfvalu qwen35moe.fa8q8 qwen35moe.pfqpre qwen35moe.pfkeep qwen35moe.pfslice qwen35moe.pfoffset qwen35moe.pfplanar qwen35moe.exptail qwen35moe.mmids qwen35moe.gluq8 qwen35moe.upq8 qwen35moe.qshare qwen35moe.idshare qwen35moe.pfq8 qwen35moe.ffntail qwen35moe.shgluq8 qwen35moe.actq8 qwen35moe.decq8 qwen35moe.attnpre qwen35moe.attnpost qwen35moe.pfmmn qwen35moe.pfattnpost qwen35moe.pfq8_nof32 qwen35moe.mtpstore qwen35moe.mtpstore_reserve host.lazy_clone",
            "qwen4exp" },
        { "hip.fasparse_dec can be turned off alone", { { "GGML_KPERF_OFF", "hip.fasparse_dec" } }, false,
            { GGML_KPERF_HIP_MOE_NCOLS32, GGML_KPERF_QWEN35MOE_MTPSTORE, GGML_KPERF_QWEN4_QSA_PFATTN, GGML_KPERF_QWEN4_QSA_INDEXER, GGML_KPERF_QWEN4_QSA_KCOMPACT, GGML_KPERF_QWEN4_QSA_INDEXER_TOPK, GGML_KPERF_QWEN4_QSA_POOL_RANGE, GGML_KPERF_QWEN4_QSA_DENSE_SHALLOW, GGML_KPERF_QWEN4_HC_FUSE, GGML_KPERF_QWEN4_HC_UP_PRE, GGML_KPERF_QWEN4_HC_POST_NOF32, GGML_KPERF_QWEN4_HC_DOWN_Q8, GGML_KPERF_QWEN4_PLE_CONV }, { GGML_KPERF_HIP_FASPARSE_DEC, GGML_KPERF_QWEN4_QSA_DEC_DIRECT }, {},
            "qwen4exp", "; off: hip.fasparse_dec qwen4.qsa_dec_direct;",
            "qwen4exp" },
        { "hip.mmvq_rdna3 can be turned off alone", { { "GGML_KPERF_OFF", "hip.mmvq_rdna3" } }, false,
            { GGML_KPERF_HIP_MOE_NCOLS32, GGML_KPERF_HIP_FASPARSE_DEC, GGML_KPERF_QWEN4_HC_FUSE }, { GGML_KPERF_HIP_MMVQ_RDNA3 }, {},
            "qwen4exp", "; off: hip.mmvq_rdna3 qwen4.gdn_q8 qwen4.gdn_few qwen4.gdn_stack4;",
            "qwen4exp" },
        { "hip.topk_rows can be turned off alone", { { "GGML_KPERF_OFF", "hip.topk_rows" } }, false,
            { GGML_KPERF_HIP_MMVQ_RDNA3, GGML_KPERF_HIP_FASPARSE_DEC, GGML_KPERF_QWEN4_QSA_INDEXER }, { GGML_KPERF_HIP_TOPK_ROWS }, {},
            "qwen4exp", "; off: hip.topk_rows;",
            "qwen4exp" },
        { "trace of hip.topk_rows", { { "GGML_KPERF_TRACE", "hip.topk_rows" } }, false,
            { GGML_KPERF_HIP_TOPK_ROWS }, {}, { GGML_KPERF_HIP_TOPK_ROWS },
            "qwen35moe", "hip.mmvq_rdna3 hip.topk_rows hip.fa_rows_f16 host.replan_async host.upload_evict host.graph_cache host.prefetch_batch host.ckpt_staged host.prewarm hip.graph_reinst; off: none;" },
        { "hip.fa_rows_f16 can be turned off alone", { { "GGML_KPERF_OFF", "hip.fa_rows_f16" } }, false,
            { GGML_KPERF_HIP_TOPK_ROWS, GGML_KPERF_HIP_SPARSE_WMMA, GGML_KPERF_QWEN35MOE_PFPLANAR, GGML_KPERF_QWEN4_QSA_DENSE_SHALLOW }, { GGML_KPERF_HIP_FA_ROWS_F16 }, {},
            "qwen4exp", "hip.topk_rows qwen4.qsa_pfattn qwen4.qsa_pfattn_pipe qwen4.qsa_indexer qwen4.qsa_kcompact qwen4.qsa_kcompact_f16 qwen4.qsa_kcompact_pages qwen4.qsa_indexer_topk qwen4.qsa_topk_stream2 qwen4.qsa_pa32 qwen4.qsa_pool_range qwen4.qsa_dense_shallow qwen4.qsa_kv_window qwen4.qsa_tok qwen4.qsa_tok_body qwen4.qsa_pw_pair qwen4.qsa_rows_one qwen4.qsa_rows_few qwen4.kpool_mean4 qwen4.moe_down4 qwen4.gdn_q8 qwen4.gdn_few qwen4.gdn_stack4 qwen4.hc_fuse qwen4.hc_up_pre qwen4.hc_post_nof32 qwen4.hc_down_q8 qwen4.hc_up_occ qwen4.hc_down_split qwen4.hc_up_fma qwen4.hc_down_fma qwen4.ple_tail qwen4.ple_query qwen4.hc_init_norm qwen4.hc_nof32_alias qwen4.ple_conv qwen4.qsa_dec_direct qwen4.kpool_inc qwen4.kpool_persist qwen4.qsa_coarse_v3 qwen4.qsa_coarse_epi qwen4.qsa_ws_alloc host.replan_async host.upload_evict qwen4.mtp_eh_pairs host.graph_cache qwen4.mtp_mirror4 qwen4.fill_noleaf host.prefetch_batch qwen4.qsa_coarse_gmax2 qwen4.qsa_coarse_hloop qwen4.qsa_coarse_pair qwen4.ple_mlock host.ckpt_staged host.prewarm hip.graph_reinst qwen4.mtp_eh_q8 qwen4.prefill_event qwen4.gdn_ring qwen4.down_q6 qwen4.hc_keep qwen4.hc_keep_few qwen4.hc_cols qwen4.hc_lo qwen4.hc_up_one qwen4.hc_lo_few qwen4.hc_up_few qwen4.router16 qwen4.moe_rows qwen4.pp_layout; off: hip.fa_rows_f16;",
            "qwen4exp" },
        { "trace of hip.fa_rows_f16", { { "GGML_KPERF_TRACE", "hip.fa_rows_f16" } }, false,
            { GGML_KPERF_HIP_FA_ROWS_F16 }, {}, { GGML_KPERF_HIP_FA_ROWS_F16 },
            "gpt-oss", "hip.topk_rows hip.fa_rows_f16 host.replan_async host.upload_evict host.graph_cache host.prefetch_batch host.ckpt_staged host.prewarm hip.graph_reinst; off: none;" },
        { "trace of hip.fasparse_dec", { { "GGML_KPERF_TRACE", "hip.fasparse_dec" } }, false,
            { GGML_KPERF_HIP_FASPARSE_DEC }, {}, { GGML_KPERF_HIP_FASPARSE_DEC },
            "qwen4exp", "host.tok_cache hip.sparse_wmma hip.fasparse_dec hip.mmvq_rdna3 hip.topk_rows hip.fa_rows_f16 qwen4.qsa_pfattn qwen4.qsa_pfattn_pipe qwen4.qsa_indexer qwen4.qsa_kcompact qwen4.qsa_kcompact_f16 qwen4.qsa_kcompact_pages qwen4.qsa_indexer_topk qwen4.qsa_topk_stream2 qwen4.qsa_pa32 qwen4.qsa_pool_range qwen4.qsa_dense_shallow qwen4.qsa_kv_window qwen4.qsa_tok qwen4.qsa_tok_body qwen4.qsa_pw_pair qwen4.qsa_rows_one qwen4.qsa_rows_few qwen4.kpool_mean4 qwen4.moe_down4 qwen4.gdn_q8 qwen4.gdn_few qwen4.gdn_stack4 qwen4.hc_fuse qwen4.hc_up_pre qwen4.hc_post_nof32 qwen4.hc_down_q8 qwen4.hc_up_occ qwen4.hc_down_split qwen4.hc_up_fma qwen4.hc_down_fma qwen4.ple_tail qwen4.ple_query qwen4.hc_init_norm qwen4.hc_nof32_alias qwen4.ple_conv qwen4.qsa_dec_direct qwen4.kpool_inc qwen4.kpool_persist qwen4.qsa_coarse_v3 qwen4.qsa_coarse_epi qwen4.qsa_ws_alloc host.replan_async host.upload_evict qwen4.mtp_eh_pairs host.graph_cache qwen4.mtp_mirror4 qwen4.fill_noleaf host.prefetch_batch qwen4.qsa_coarse_gmax2 qwen4.qsa_coarse_hloop qwen4.qsa_coarse_pair qwen4.ple_mlock host.ckpt_staged host.prewarm hip.graph_reinst qwen4.mtp_eh_q8 qwen4.prefill_event qwen4.gdn_ring qwen4.down_q6 qwen4.hc_keep qwen4.hc_keep_few qwen4.hc_cols qwen4.hc_lo qwen4.hc_up_one qwen4.hc_lo_few qwen4.hc_up_few qwen4.router16 qwen4.moe_rows qwen4.pp_layout; off: none;",
            "qwen4exp" },
        { "qwen4.qsa_pfattn can be turned off alone", { { "GGML_KPERF_OFF", "qwen4.qsa_pfattn" } }, false,
            { GGML_KPERF_HIP_FASPARSE_DEC, GGML_KPERF_QWEN35MOE_MTPSTORE, GGML_KPERF_QWEN4_QSA_INDEXER, GGML_KPERF_QWEN4_QSA_INDEXER_TOPK, GGML_KPERF_QWEN4_QSA_POOL_RANGE, GGML_KPERF_QWEN4_QSA_DENSE_SHALLOW }, { GGML_KPERF_QWEN4_QSA_PFATTN, GGML_KPERF_QWEN4_QSA_PFATTN_PIPE }, {},
            "qwen4exp", "; off: qwen4.qsa_pfattn qwen4.qsa_pfattn_pipe;",
            "qwen4exp" },
        { "qwen4.qsa_pfattn_pipe can be turned off alone", { { "GGML_KPERF_OFF", "qwen4.qsa_pfattn_pipe" } }, false,
            { GGML_KPERF_HIP_SPARSE_WMMA, GGML_KPERF_QWEN4_QSA_PFATTN, GGML_KPERF_QWEN4_QSA_INDEXER_TOPK }, { GGML_KPERF_QWEN4_QSA_PFATTN_PIPE }, {},
            "qwen4exp", "; off: qwen4.qsa_pfattn_pipe;",
            "qwen4exp" },
        { "trace of qwen4.qsa_pfattn_pipe", { { "GGML_KPERF_TRACE", "qwen4.qsa_pfattn_pipe" } }, false,
            { GGML_KPERF_QWEN4_QSA_PFATTN_PIPE }, {}, { GGML_KPERF_QWEN4_QSA_PFATTN_PIPE },
            "qwen4exp", "qwen4.qsa_pfattn qwen4.qsa_pfattn_pipe qwen4.qsa_indexer",
            "qwen4exp" },
        { "qwen4.qsa_pfattn_pipe is off on qwen35moe", {}, false,
            { GGML_KPERF_HIP_SPARSE_WMMA }, { GGML_KPERF_QWEN4_QSA_PFATTN_PIPE }, {},
            nullptr, nullptr,
            "qwen35moe" },
        { "trace of qwen4.qsa_pfattn", { { "GGML_KPERF_TRACE", "qwen4.qsa_pfattn" } }, false,
            { GGML_KPERF_QWEN4_QSA_PFATTN }, {}, { GGML_KPERF_QWEN4_QSA_PFATTN },
            "qwen4exp", "hip.fasparse_dec hip.mmvq_rdna3 hip.topk_rows hip.fa_rows_f16 qwen4.qsa_pfattn qwen4.qsa_pfattn_pipe qwen4.qsa_indexer qwen4.qsa_kcompact qwen4.qsa_kcompact_f16 qwen4.qsa_kcompact_pages qwen4.qsa_indexer_topk qwen4.qsa_topk_stream2 qwen4.qsa_pa32 qwen4.qsa_pool_range qwen4.qsa_dense_shallow qwen4.qsa_kv_window qwen4.qsa_tok qwen4.qsa_tok_body qwen4.qsa_pw_pair qwen4.qsa_rows_one qwen4.qsa_rows_few qwen4.kpool_mean4 qwen4.moe_down4 qwen4.gdn_q8 qwen4.gdn_few qwen4.gdn_stack4 qwen4.hc_fuse qwen4.hc_up_pre qwen4.hc_post_nof32 qwen4.hc_down_q8 qwen4.hc_up_occ qwen4.hc_down_split qwen4.hc_up_fma qwen4.hc_down_fma qwen4.ple_tail qwen4.ple_query qwen4.hc_init_norm qwen4.hc_nof32_alias qwen4.ple_conv qwen4.qsa_dec_direct qwen4.kpool_inc qwen4.kpool_persist qwen4.qsa_coarse_v3 qwen4.qsa_coarse_epi qwen4.qsa_ws_alloc host.replan_async host.upload_evict qwen4.mtp_eh_pairs host.graph_cache qwen4.mtp_mirror4 qwen4.fill_noleaf host.prefetch_batch qwen4.qsa_coarse_gmax2 qwen4.qsa_coarse_hloop qwen4.qsa_coarse_pair qwen4.ple_mlock host.ckpt_staged host.prewarm hip.graph_reinst qwen4.mtp_eh_q8 qwen4.prefill_event qwen4.gdn_ring qwen4.down_q6 qwen4.hc_keep qwen4.hc_keep_few qwen4.hc_cols qwen4.hc_lo qwen4.hc_up_one qwen4.hc_lo_few qwen4.hc_up_few qwen4.router16 qwen4.moe_rows qwen4.pp_layout; off: none;",
            "qwen4exp" },
        { "qwen4.qsa_dec_direct can be turned off alone", { { "GGML_KPERF_OFF", "qwen4.qsa_dec_direct" } }, false,
            { GGML_KPERF_HIP_FASPARSE_DEC, GGML_KPERF_QWEN4_QSA_PFATTN, GGML_KPERF_QWEN4_QSA_INDEXER, GGML_KPERF_QWEN4_PLE_CONV }, { GGML_KPERF_QWEN4_QSA_DEC_DIRECT }, {},
            "qwen4exp", "qwen4.ple_conv qwen4.kpool_inc qwen4.kpool_persist qwen4.qsa_coarse_v3 qwen4.qsa_coarse_epi qwen4.qsa_ws_alloc host.replan_async host.upload_evict qwen4.mtp_eh_pairs host.graph_cache qwen4.mtp_mirror4 qwen4.fill_noleaf host.prefetch_batch qwen4.qsa_coarse_gmax2 qwen4.qsa_coarse_hloop qwen4.qsa_coarse_pair qwen4.ple_mlock host.ckpt_staged host.prewarm hip.graph_reinst qwen4.mtp_eh_q8 qwen4.prefill_event qwen4.gdn_ring qwen4.down_q6 qwen4.hc_keep qwen4.hc_keep_few qwen4.hc_cols qwen4.hc_lo qwen4.hc_up_one qwen4.hc_lo_few qwen4.hc_up_few qwen4.router16 qwen4.moe_rows qwen4.pp_layout; off: qwen4.qsa_dec_direct;",
            "qwen4exp" },
        { "trace of qwen4.qsa_dec_direct", { { "GGML_KPERF_TRACE", "qwen4.qsa_dec_direct" } }, false,
            { GGML_KPERF_QWEN4_QSA_DEC_DIRECT }, {}, { GGML_KPERF_QWEN4_QSA_DEC_DIRECT },
            "qwen4exp", "qwen4.ple_conv qwen4.qsa_dec_direct qwen4.kpool_inc qwen4.kpool_persist qwen4.qsa_coarse_v3 qwen4.qsa_coarse_epi qwen4.qsa_ws_alloc host.replan_async host.upload_evict qwen4.mtp_eh_pairs host.graph_cache qwen4.mtp_mirror4 qwen4.fill_noleaf host.prefetch_batch qwen4.qsa_coarse_gmax2 qwen4.qsa_coarse_hloop qwen4.qsa_coarse_pair qwen4.ple_mlock host.ckpt_staged host.prewarm hip.graph_reinst qwen4.mtp_eh_q8 qwen4.prefill_event qwen4.gdn_ring qwen4.down_q6 qwen4.hc_keep qwen4.hc_keep_few qwen4.hc_cols qwen4.hc_lo qwen4.hc_up_one qwen4.hc_lo_few qwen4.hc_up_few qwen4.router16 qwen4.moe_rows qwen4.pp_layout; off: none;",
            "qwen4exp" },
        { "qwen4.qsa_dec_direct is off on qwen35moe", {}, false,
            { GGML_KPERF_HIP_FASPARSE_DEC }, { GGML_KPERF_QWEN4_QSA_DEC_DIRECT }, {},
            nullptr, nullptr,
            "qwen35moe" },
        { "qwen4.qsa_indexer can be turned off alone", { { "GGML_KPERF_OFF", "qwen4.qsa_indexer" } }, false,
            { GGML_KPERF_HIP_FASPARSE_DEC, GGML_KPERF_QWEN4_QSA_PFATTN, GGML_KPERF_QWEN4_QSA_INDEXER_TOPK, GGML_KPERF_QWEN4_QSA_PA32, GGML_KPERF_QWEN4_QSA_POOL_RANGE, GGML_KPERF_QWEN4_QSA_DENSE_SHALLOW }, { GGML_KPERF_QWEN4_QSA_INDEXER, GGML_KPERF_QWEN4_QSA_KCOMPACT }, {},
            "qwen4exp", "; off: qwen4.qsa_indexer qwen4.qsa_kcompact qwen4.qsa_kcompact_f16 qwen4.qsa_kcompact_pages qwen4.kpool_mean4;",
            "qwen4exp" },
        { "qwen4.qsa_kcompact off disables F16 and compact page planning", { { "GGML_KPERF_OFF", "qwen4.qsa_kcompact" } }, false,
            { GGML_KPERF_HIP_FASPARSE_DEC, GGML_KPERF_QWEN4_QSA_PFATTN, GGML_KPERF_QWEN4_QSA_INDEXER, GGML_KPERF_QWEN4_QSA_INDEXER_TOPK, GGML_KPERF_QWEN4_QSA_POOL_RANGE, GGML_KPERF_QWEN4_QSA_DENSE_SHALLOW }, { GGML_KPERF_QWEN4_QSA_KCOMPACT }, {},
            "qwen4exp", "; off: qwen4.qsa_kcompact qwen4.qsa_kcompact_f16 qwen4.qsa_kcompact_pages;",
            "qwen4exp" },
        { "draft compact off keeps Q8 and page planning", { { "GGML_KPERF_OFF", "qwen4.qsa_kcompact_f16" } }, false,
            { GGML_KPERF_QWEN4_QSA_KCOMPACT, GGML_KPERF_QWEN4_QSA_KCOMPACT_PAGES }, { GGML_KPERF_QWEN4_QSA_KCOMPACT_F16 }, {},
            "qwen4exp", "; off: qwen4.qsa_kcompact_f16;", "qwen4exp" },
        { "compact pages off keeps both key types", { { "GGML_KPERF_OFF", "qwen4.qsa_kcompact_pages" } }, false,
            { GGML_KPERF_QWEN4_QSA_KCOMPACT, GGML_KPERF_QWEN4_QSA_KCOMPACT_F16 }, { GGML_KPERF_QWEN4_QSA_KCOMPACT_PAGES }, {},
            "qwen4exp", "; off: qwen4.qsa_kcompact_pages;", "qwen4exp" },
        { "trace of qwen4.qsa_kcompact", { { "GGML_KPERF_TRACE", "qwen4.qsa_kcompact" } }, false,
            { GGML_KPERF_QWEN4_QSA_KCOMPACT }, {}, { GGML_KPERF_QWEN4_QSA_KCOMPACT },
            "qwen4exp", "qwen4.qsa_indexer qwen4.qsa_kcompact qwen4.qsa_kcompact_f16 qwen4.qsa_kcompact_pages qwen4.qsa_indexer_topk",
            "qwen4exp" },
        { "qwen4.qsa_indexer_topk off also turns off qwen4.qsa_topk_stream2", { { "GGML_KPERF_OFF", "qwen4.qsa_indexer_topk" } }, false,
            { GGML_KPERF_HIP_FASPARSE_DEC, GGML_KPERF_QWEN4_QSA_PFATTN, GGML_KPERF_QWEN4_QSA_INDEXER, GGML_KPERF_QWEN4_QSA_POOL_RANGE, GGML_KPERF_QWEN4_QSA_DENSE_SHALLOW }, { GGML_KPERF_QWEN4_QSA_INDEXER_TOPK, GGML_KPERF_QWEN4_QSA_TOPK_STREAM2, GGML_KPERF_QWEN4_QSA_COARSE_V3, GGML_KPERF_QWEN4_QSA_COARSE_EPI }, {},
            "qwen4exp", "; off: qwen4.qsa_indexer_topk qwen4.qsa_topk_stream2 qwen4.qsa_pa32 qwen4.qsa_coarse_v3 qwen4.qsa_coarse_epi qwen4.qsa_coarse_gmax2 qwen4.qsa_coarse_hloop qwen4.qsa_coarse_pair;",
            "qwen4exp" },
        { "qwen4.qsa_pa32 needs qwen4.qsa_topk_stream2", { { "GGML_KPERF_OFF", "qwen4.qsa_topk_stream2" } }, false,
            { GGML_KPERF_QWEN4_QSA_PW_PAIR, GGML_KPERF_QWEN4_QSA_COARSE_PAIR },
            { GGML_KPERF_QWEN4_QSA_TOPK_STREAM2, GGML_KPERF_QWEN4_QSA_PA32 }, {},
            "qwen4exp", "; off: qwen4.qsa_topk_stream2 qwen4.qsa_pa32;", "qwen4exp" },
        { "qwen4.qsa_pw_pair needs qwen4.qsa_tok_body", { { "GGML_KPERF_OFF", "qwen4.qsa_tok_body" } }, false,
            { GGML_KPERF_QWEN4_QSA_PA32, GGML_KPERF_QWEN4_QSA_COARSE_PAIR },
            { GGML_KPERF_QWEN4_QSA_TOK_BODY, GGML_KPERF_QWEN4_QSA_PW_PAIR }, {},
            "qwen4exp", "; off: qwen4.qsa_tok_body qwen4.qsa_pw_pair;", "qwen4exp" },
        { "qwen4.qsa_pa32 can be turned off alone", { { "GGML_KPERF_OFF", "qwen4.qsa_pa32" } }, false,
            { GGML_KPERF_QWEN4_QSA_TOPK_STREAM2, GGML_KPERF_QWEN4_QSA_PW_PAIR, GGML_KPERF_QWEN4_QSA_COARSE_PAIR },
            { GGML_KPERF_QWEN4_QSA_PA32 }, {}, "qwen4exp", "; off: qwen4.qsa_pa32;", "qwen4exp" },
        { "qwen4.qsa_pw_pair can be turned off alone", { { "GGML_KPERF_OFF", "qwen4.qsa_pw_pair" } }, false,
            { GGML_KPERF_QWEN4_QSA_TOK_BODY, GGML_KPERF_QWEN4_QSA_PA32, GGML_KPERF_QWEN4_QSA_COARSE_PAIR },
            { GGML_KPERF_QWEN4_QSA_PW_PAIR }, {}, "qwen4exp", "; off: qwen4.qsa_pw_pair;", "qwen4exp" },
        { "qwen4.qsa_coarse_pair can be turned off alone", { { "GGML_KPERF_OFF", "qwen4.qsa_coarse_pair" } }, false,
            { GGML_KPERF_QWEN4_QSA_COARSE_HLOOP, GGML_KPERF_QWEN4_QSA_PA32, GGML_KPERF_QWEN4_QSA_PW_PAIR },
            { GGML_KPERF_QWEN4_QSA_COARSE_PAIR }, {}, "qwen4exp", "; off: qwen4.qsa_coarse_pair;", "qwen4exp" },
        { "trace of qwen4.qsa_pa32", { { "GGML_KPERF_TRACE", "qwen4.qsa_pa32" } }, false,
            { GGML_KPERF_QWEN4_QSA_PA32 }, {}, { GGML_KPERF_QWEN4_QSA_PA32 }, nullptr, nullptr, "qwen4exp" },
        { "trace of qwen4.qsa_pw_pair", { { "GGML_KPERF_TRACE", "qwen4.qsa_pw_pair" } }, false,
            { GGML_KPERF_QWEN4_QSA_PW_PAIR }, {}, { GGML_KPERF_QWEN4_QSA_PW_PAIR }, nullptr, nullptr, "qwen4exp" },
        { "trace of qwen4.qsa_coarse_pair", { { "GGML_KPERF_TRACE", "qwen4.qsa_coarse_pair" } }, false,
            { GGML_KPERF_QWEN4_QSA_COARSE_PAIR }, {}, { GGML_KPERF_QWEN4_QSA_COARSE_PAIR }, nullptr, nullptr, "qwen4exp" },
        { "Qwen4 prefill kernels are off on qwen35moe", {}, false,
            {}, { GGML_KPERF_QWEN4_QSA_PA32, GGML_KPERF_QWEN4_QSA_PW_PAIR, GGML_KPERF_QWEN4_QSA_COARSE_PAIR }, {}, nullptr, nullptr, "qwen35moe" },
        { "qwen4.qsa_coarse_v3 can be turned off alone", { { "GGML_KPERF_OFF", "qwen4.qsa_coarse_v3" } }, false,
            { GGML_KPERF_QWEN4_QSA_INDEXER, GGML_KPERF_QWEN4_QSA_INDEXER_TOPK, GGML_KPERF_QWEN4_QSA_TOPK_STREAM2, GGML_KPERF_QWEN4_QSA_POOL_RANGE }, { GGML_KPERF_QWEN4_QSA_COARSE_V3, GGML_KPERF_QWEN4_QSA_COARSE_EPI, GGML_KPERF_QWEN4_QSA_COARSE_GMAX2, GGML_KPERF_QWEN4_QSA_COARSE_HLOOP }, {},
            "qwen4exp", "; off: qwen4.qsa_coarse_v3 qwen4.qsa_coarse_epi qwen4.qsa_coarse_gmax2 qwen4.qsa_coarse_hloop qwen4.qsa_coarse_pair;",
            "qwen4exp" },
        { "qwen4.qsa_coarse_epi can be turned off, qsa_coarse_gmax2 needs it", { { "GGML_KPERF_OFF", "qwen4.qsa_coarse_epi" } }, false,
            { GGML_KPERF_QWEN4_QSA_INDEXER_TOPK, GGML_KPERF_QWEN4_QSA_TOPK_STREAM2, GGML_KPERF_QWEN4_QSA_COARSE_V3 },
            { GGML_KPERF_QWEN4_QSA_COARSE_EPI, GGML_KPERF_QWEN4_QSA_COARSE_GMAX2, GGML_KPERF_QWEN4_QSA_COARSE_HLOOP }, {},
            "qwen4exp", "; off: qwen4.qsa_coarse_epi qwen4.qsa_coarse_gmax2 qwen4.qsa_coarse_hloop qwen4.qsa_coarse_pair;",
            "qwen4exp" },
        { "qwen4.qsa_coarse_gmax2 can be turned off, qsa_coarse_hloop needs it", { { "GGML_KPERF_OFF", "qwen4.qsa_coarse_gmax2" } }, false,
            { GGML_KPERF_QWEN4_QSA_COARSE_V3, GGML_KPERF_QWEN4_QSA_COARSE_EPI }, { GGML_KPERF_QWEN4_QSA_COARSE_GMAX2, GGML_KPERF_QWEN4_QSA_COARSE_HLOOP }, {},
            "qwen4exp", "; off: qwen4.qsa_coarse_gmax2 qwen4.qsa_coarse_hloop qwen4.qsa_coarse_pair;",
            "qwen4exp" },
        { "qwen4.qsa_coarse_hloop can be turned off alone", { { "GGML_KPERF_OFF", "qwen4.qsa_coarse_hloop" } }, false,
            { GGML_KPERF_QWEN4_QSA_COARSE_V3, GGML_KPERF_QWEN4_QSA_COARSE_EPI, GGML_KPERF_QWEN4_QSA_COARSE_GMAX2, GGML_KPERF_QWEN4_QSA_PA32, GGML_KPERF_QWEN4_QSA_PW_PAIR }, { GGML_KPERF_QWEN4_QSA_COARSE_HLOOP, GGML_KPERF_QWEN4_QSA_COARSE_PAIR }, {},
            "qwen4exp", "; off: qwen4.qsa_coarse_hloop qwen4.qsa_coarse_pair;",
            "qwen4exp" },
        { "qwen4.qsa_ws_alloc can be turned off alone", { { "GGML_KPERF_OFF", "qwen4.qsa_ws_alloc" } }, false,
            { GGML_KPERF_QWEN4_QSA_PFATTN, GGML_KPERF_QWEN4_QSA_INDEXER_TOPK, GGML_KPERF_QWEN4_QSA_TOPK_STREAM2, GGML_KPERF_QWEN4_QSA_COARSE_EPI }, { GGML_KPERF_QWEN4_QSA_WS_ALLOC }, {},
            "qwen4exp", "qwen4.qsa_coarse_epi host.replan_async host.upload_evict qwen4.mtp_eh_pairs host.graph_cache qwen4.mtp_mirror4 qwen4.fill_noleaf host.prefetch_batch qwen4.qsa_coarse_gmax2 qwen4.qsa_coarse_hloop qwen4.qsa_coarse_pair qwen4.ple_mlock host.ckpt_staged host.prewarm hip.graph_reinst qwen4.mtp_eh_q8 qwen4.prefill_event qwen4.gdn_ring qwen4.down_q6 qwen4.hc_keep qwen4.hc_keep_few qwen4.hc_cols qwen4.hc_lo qwen4.hc_up_one qwen4.hc_lo_few qwen4.hc_up_few qwen4.router16 qwen4.moe_rows qwen4.pp_layout; off: qwen4.qsa_ws_alloc;",
            "qwen4exp" },
        { "qwen4.qsa_ws_alloc stays on without the ops it serves", { { "GGML_KPERF_OFF", "qwen4.qsa_indexer_topk,qwen4.qsa_pfattn" } }, false,
            { GGML_KPERF_QWEN4_QSA_WS_ALLOC, GGML_KPERF_QWEN4_QSA_INDEXER }, { GGML_KPERF_QWEN4_QSA_INDEXER_TOPK, GGML_KPERF_QWEN4_QSA_PFATTN }, {},
            "qwen4exp", "; off: qwen4.qsa_pfattn qwen4.qsa_pfattn_pipe qwen4.qsa_indexer_topk qwen4.qsa_topk_stream2 qwen4.qsa_pa32 qwen4.qsa_coarse_v3 qwen4.qsa_coarse_epi qwen4.qsa_coarse_gmax2 qwen4.qsa_coarse_hloop qwen4.qsa_coarse_pair;",
            "qwen4exp" },
        { "trace of qwen4.qsa_ws_alloc", { { "GGML_KPERF_TRACE", "qwen4.qsa_ws_alloc" } }, false,
            { GGML_KPERF_QWEN4_QSA_WS_ALLOC }, {}, { GGML_KPERF_QWEN4_QSA_WS_ALLOC },
            "qwen4exp", "qwen4.qsa_coarse_epi qwen4.qsa_ws_alloc host.replan_async host.upload_evict qwen4.mtp_eh_pairs host.graph_cache qwen4.mtp_mirror4 qwen4.fill_noleaf host.prefetch_batch qwen4.qsa_coarse_gmax2 qwen4.qsa_coarse_hloop qwen4.qsa_coarse_pair qwen4.ple_mlock host.ckpt_staged host.prewarm hip.graph_reinst qwen4.mtp_eh_q8 qwen4.prefill_event qwen4.gdn_ring qwen4.down_q6 qwen4.hc_keep qwen4.hc_keep_few qwen4.hc_cols qwen4.hc_lo qwen4.hc_up_one qwen4.hc_lo_few qwen4.hc_up_few qwen4.router16 qwen4.moe_rows qwen4.pp_layout; off: none;",
            "qwen4exp" },
        { "qwen4.qsa_ws_alloc is off on qwen35moe", {}, false,
            { GGML_KPERF_HIP_SPARSE_WMMA }, { GGML_KPERF_QWEN4_QSA_WS_ALLOC }, {},
            nullptr, nullptr,
            "qwen35moe" },
        { "trace of qwen4.qsa_topk_stream2", { { "GGML_KPERF_TRACE", "qwen4.qsa_topk_stream2" } }, false,
            { GGML_KPERF_QWEN4_QSA_TOPK_STREAM2 }, {}, { GGML_KPERF_QWEN4_QSA_TOPK_STREAM2 },
            "qwen4exp", "qwen4.qsa_indexer_topk qwen4.qsa_topk_stream2 qwen4.qsa_pa32 qwen4.qsa_pool_range",
            "qwen4exp" },
        { "qwen4.qsa_pool_range can be turned off alone", { { "GGML_KPERF_OFF", "qwen4.qsa_pool_range" } }, false,
            { GGML_KPERF_HIP_FASPARSE_DEC, GGML_KPERF_QWEN4_QSA_PFATTN, GGML_KPERF_QWEN4_QSA_INDEXER, GGML_KPERF_QWEN4_QSA_INDEXER_TOPK, GGML_KPERF_QWEN4_QSA_DENSE_SHALLOW }, { GGML_KPERF_QWEN4_QSA_POOL_RANGE }, {},
            "qwen4exp", "; off: qwen4.qsa_pool_range;",
            "qwen4exp" },
        { "qwen4.qsa_dense_shallow can be turned off alone", { { "GGML_KPERF_OFF", "qwen4.qsa_dense_shallow" } }, false,
            { GGML_KPERF_HIP_FASPARSE_DEC, GGML_KPERF_QWEN4_QSA_PFATTN, GGML_KPERF_QWEN4_QSA_INDEXER, GGML_KPERF_QWEN4_QSA_INDEXER_TOPK, GGML_KPERF_QWEN4_QSA_POOL_RANGE }, { GGML_KPERF_QWEN4_QSA_DENSE_SHALLOW }, {},
            "qwen4exp", "; off: qwen4.qsa_dense_shallow;",
            "qwen4exp" },
        { "qwen4.qsa_kv_window can be turned off alone", { { "GGML_KPERF_OFF", "qwen4.qsa_kv_window" } }, false,
            { GGML_KPERF_HIP_FASPARSE_DEC, GGML_KPERF_QWEN4_QSA_PFATTN, GGML_KPERF_QWEN4_QSA_DEC_DIRECT, GGML_KPERF_QWEN4_QSA_DENSE_SHALLOW }, { GGML_KPERF_QWEN4_QSA_KV_WINDOW }, {},
            "qwen4exp", "; off: qwen4.qsa_kv_window;",
            "qwen4exp" },
        { "qwen4.qsa_kv_window is off on qwen35moe", {}, false,
            { GGML_KPERF_HIP_FASPARSE_DEC }, { GGML_KPERF_QWEN4_QSA_KV_WINDOW }, {},
            nullptr, nullptr, "qwen35moe" },
        { "trace of qwen4.qsa_indexer", { { "GGML_KPERF_TRACE", "qwen4.qsa_indexer" } }, false,
            { GGML_KPERF_QWEN4_QSA_INDEXER }, {}, { GGML_KPERF_QWEN4_QSA_INDEXER },
            "qwen4exp", "qwen4.qsa_pfattn qwen4.qsa_pfattn_pipe qwen4.qsa_indexer qwen4.qsa_kcompact qwen4.qsa_kcompact_f16 qwen4.qsa_kcompact_pages qwen4.qsa_indexer_topk qwen4.qsa_topk_stream2 qwen4.qsa_pa32 qwen4.qsa_pool_range qwen4.qsa_dense_shallow qwen4.qsa_kv_window qwen4.qsa_tok qwen4.qsa_tok_body qwen4.qsa_pw_pair qwen4.qsa_rows_one qwen4.qsa_rows_few qwen4.kpool_mean4 qwen4.moe_down4 qwen4.gdn_q8 qwen4.gdn_few qwen4.gdn_stack4 qwen4.hc_fuse qwen4.hc_up_pre qwen4.hc_post_nof32 qwen4.hc_down_q8 qwen4.hc_up_occ qwen4.hc_down_split qwen4.hc_up_fma qwen4.hc_down_fma qwen4.ple_tail qwen4.ple_query qwen4.hc_init_norm qwen4.hc_nof32_alias qwen4.ple_conv qwen4.qsa_dec_direct qwen4.kpool_inc qwen4.kpool_persist qwen4.qsa_coarse_v3 qwen4.qsa_coarse_epi qwen4.qsa_ws_alloc host.replan_async host.upload_evict qwen4.mtp_eh_pairs host.graph_cache qwen4.mtp_mirror4 qwen4.fill_noleaf host.prefetch_batch qwen4.qsa_coarse_gmax2 qwen4.qsa_coarse_hloop qwen4.qsa_coarse_pair qwen4.ple_mlock host.ckpt_staged host.prewarm hip.graph_reinst qwen4.mtp_eh_q8 qwen4.prefill_event qwen4.gdn_ring qwen4.down_q6 qwen4.hc_keep qwen4.hc_keep_few qwen4.hc_cols qwen4.hc_lo qwen4.hc_up_one qwen4.hc_lo_few qwen4.hc_up_few qwen4.router16 qwen4.moe_rows qwen4.pp_layout; off: none;",
            "qwen4exp" },
        { "qwen4.hc_fuse and qwen4.ple_conv can be turned off (hc_up_pre/hc_post_nof32/hc_down_q8 need hc_fuse)", { { "GGML_KPERF_OFF", "qwen4.hc_fuse,qwen4.ple_conv" } }, false,
            { GGML_KPERF_QWEN4_QSA_PFATTN, GGML_KPERF_QWEN4_QSA_INDEXER }, { GGML_KPERF_QWEN4_HC_FUSE, GGML_KPERF_QWEN4_HC_UP_PRE, GGML_KPERF_QWEN4_HC_POST_NOF32, GGML_KPERF_QWEN4_HC_DOWN_Q8, GGML_KPERF_QWEN4_PLE_CONV, GGML_KPERF_QWEN4_HC_UP_OCC, GGML_KPERF_QWEN4_HC_DOWN_SPLIT, GGML_KPERF_QWEN4_HC_UP_FMA, GGML_KPERF_QWEN4_HC_DOWN_FMA, GGML_KPERF_QWEN4_PLE_TAIL, GGML_KPERF_QWEN4_PLE_QUERY, GGML_KPERF_QWEN4_HC_INIT_NORM, GGML_KPERF_QWEN4_HC_NOF32_ALIAS }, {},
            "qwen4exp", "; off: qwen4.hc_fuse qwen4.hc_up_pre qwen4.hc_post_nof32 qwen4.hc_down_q8 qwen4.hc_up_occ qwen4.hc_down_split qwen4.hc_up_fma qwen4.hc_down_fma qwen4.ple_tail qwen4.ple_query qwen4.hc_init_norm qwen4.hc_nof32_alias qwen4.ple_conv qwen4.hc_keep qwen4.hc_keep_few qwen4.hc_cols qwen4.hc_lo qwen4.hc_up_one qwen4.hc_lo_few qwen4.hc_up_few;",
            "qwen4exp" },
        { "qwen4.hc_up_pre off also turns off hc_post_nof32 and hc_down_q8", { { "GGML_KPERF_OFF", "qwen4.hc_up_pre" } }, false,
            { GGML_KPERF_QWEN4_HC_FUSE, GGML_KPERF_QWEN4_PLE_CONV }, { GGML_KPERF_QWEN4_HC_UP_PRE, GGML_KPERF_QWEN4_HC_POST_NOF32, GGML_KPERF_QWEN4_HC_DOWN_Q8, GGML_KPERF_QWEN4_HC_UP_OCC, GGML_KPERF_QWEN4_HC_DOWN_SPLIT, GGML_KPERF_QWEN4_HC_UP_FMA, GGML_KPERF_QWEN4_HC_DOWN_FMA, GGML_KPERF_QWEN4_HC_NOF32_ALIAS }, {},
            "qwen4exp", "; off: qwen4.hc_up_pre qwen4.hc_post_nof32 qwen4.hc_down_q8 qwen4.hc_up_occ qwen4.hc_down_split qwen4.hc_up_fma qwen4.hc_down_fma qwen4.hc_nof32_alias qwen4.hc_lo qwen4.hc_up_one qwen4.hc_lo_few qwen4.hc_up_few;",
            "qwen4exp" },
        { "qwen4.hc_post_nof32 can be turned off alone", { { "GGML_KPERF_OFF", "qwen4.hc_post_nof32" } }, false,
            { GGML_KPERF_QWEN4_HC_FUSE, GGML_KPERF_QWEN4_HC_UP_PRE, GGML_KPERF_QWEN4_HC_DOWN_Q8, GGML_KPERF_QWEN4_PLE_CONV }, { GGML_KPERF_QWEN4_HC_POST_NOF32, GGML_KPERF_QWEN4_HC_NOF32_ALIAS }, {},
            "qwen4exp", "; off: qwen4.hc_post_nof32 qwen4.hc_nof32_alias;",
            "qwen4exp" },
        { "qwen4.hc_down_q8 off also disables the decode HC chain", { { "GGML_KPERF_OFF", "qwen4.hc_down_q8" } }, false,
            { GGML_KPERF_QWEN4_HC_FUSE, GGML_KPERF_QWEN4_HC_UP_PRE, GGML_KPERF_QWEN4_HC_POST_NOF32, GGML_KPERF_QWEN4_PLE_CONV },
            { GGML_KPERF_QWEN4_HC_DOWN_Q8, GGML_KPERF_QWEN4_HC_DOWN_SPLIT, GGML_KPERF_QWEN4_HC_DOWN_FMA, GGML_KPERF_QWEN4_HC_LO, GGML_KPERF_QWEN4_HC_UP_ONE }, {},
            "qwen4exp", "; off: qwen4.hc_down_q8 qwen4.hc_down_split qwen4.hc_down_fma qwen4.hc_lo qwen4.hc_up_one qwen4.hc_lo_few qwen4.hc_up_few;",
            "qwen4exp" },
        { "qwen4.hc_up_occ can be turned off alone", { { "GGML_KPERF_OFF", "qwen4.hc_up_occ" } }, false,
            { GGML_KPERF_QWEN4_HC_FUSE, GGML_KPERF_QWEN4_HC_UP_PRE, GGML_KPERF_QWEN4_HC_POST_NOF32, GGML_KPERF_QWEN4_HC_DOWN_Q8, GGML_KPERF_QWEN4_PLE_CONV }, { GGML_KPERF_QWEN4_HC_UP_OCC, GGML_KPERF_QWEN4_HC_UP_FMA }, {},
            "qwen4exp", "; off: qwen4.hc_up_occ qwen4.hc_up_fma;",
            "qwen4exp" },
        { "qwen4.hc_down_split can be turned off alone", { { "GGML_KPERF_OFF", "qwen4.hc_down_split" } }, false,
            { GGML_KPERF_QWEN4_HC_FUSE, GGML_KPERF_QWEN4_HC_UP_PRE, GGML_KPERF_QWEN4_HC_POST_NOF32, GGML_KPERF_QWEN4_HC_DOWN_Q8, GGML_KPERF_QWEN4_PLE_CONV }, { GGML_KPERF_QWEN4_HC_DOWN_SPLIT, GGML_KPERF_QWEN4_HC_DOWN_FMA }, {},
            "qwen4exp", "; off: qwen4.hc_down_split qwen4.hc_down_fma;",
            "qwen4exp" },
        { "qwen4.hc_up_fma can be turned off alone", { { "GGML_KPERF_OFF", "qwen4.hc_up_fma" } }, false,
            { GGML_KPERF_QWEN4_HC_UP_PRE, GGML_KPERF_QWEN4_HC_UP_OCC, GGML_KPERF_QWEN4_HC_DOWN_SPLIT, GGML_KPERF_QWEN4_HC_DOWN_FMA, GGML_KPERF_QWEN4_HC_POST_NOF32 }, { GGML_KPERF_QWEN4_HC_UP_FMA }, {},
            "qwen4exp", "; off: qwen4.hc_up_fma;",
            "qwen4exp" },
        { "qwen4.hc_down_fma can be turned off alone", { { "GGML_KPERF_OFF", "qwen4.hc_down_fma" } }, false,
            { GGML_KPERF_QWEN4_HC_UP_PRE, GGML_KPERF_QWEN4_HC_UP_OCC, GGML_KPERF_QWEN4_HC_DOWN_SPLIT, GGML_KPERF_QWEN4_HC_UP_FMA, GGML_KPERF_QWEN4_HC_POST_NOF32 }, { GGML_KPERF_QWEN4_HC_DOWN_FMA }, {},
            "qwen4exp", "; off: qwen4.hc_down_fma;",
            "qwen4exp" },
        { "qwen4.ple_tail can be turned off alone", { { "GGML_KPERF_OFF", "qwen4.ple_tail" } }, false,
            { GGML_KPERF_QWEN4_HC_FUSE, GGML_KPERF_QWEN4_HC_UP_PRE, GGML_KPERF_QWEN4_HC_POST_NOF32, GGML_KPERF_QWEN4_PLE_CONV }, { GGML_KPERF_QWEN4_PLE_TAIL }, {},
            "qwen4exp", "; off: qwen4.ple_tail;",
            "qwen4exp" },
        { "qwen4.ple_query can be turned off alone", { { "GGML_KPERF_OFF", "qwen4.ple_query" } }, false,
            { GGML_KPERF_QWEN4_HC_FUSE, GGML_KPERF_QWEN4_PLE_TAIL, GGML_KPERF_QWEN4_PLE_CONV }, { GGML_KPERF_QWEN4_PLE_QUERY }, {},
            "qwen4exp", "; off: qwen4.ple_query;",
            "qwen4exp" },
        { "qwen4.hc_init_norm can be turned off alone", { { "GGML_KPERF_OFF", "qwen4.hc_init_norm" } }, false,
            { GGML_KPERF_QWEN4_HC_FUSE, GGML_KPERF_QWEN4_PLE_TAIL, GGML_KPERF_QWEN4_PLE_QUERY }, { GGML_KPERF_QWEN4_HC_INIT_NORM }, {},
            "qwen4exp", "; off: qwen4.hc_init_norm;",
            "qwen4exp" },
        { "shared GDN weights need the RDNA3 reader", { { "GGML_KPERF_OFF", "hip.mmvq_rdna3" } }, false,
            {}, { GGML_KPERF_QWEN4_GDN_Q8 }, {}, nullptr, nullptr, "qwen4exp" },
        { "GDN weight layout can be turned off alone", { { "GGML_KPERF_OFF", "qwen4.gdn_q8" } }, false,
            { GGML_KPERF_HIP_MMVQ_RDNA3 }, { GGML_KPERF_QWEN4_GDN_Q8, GGML_KPERF_QWEN4_GDN_FEW }, {}, "qwen4exp", "; off: qwen4.gdn_q8 qwen4.gdn_few qwen4.gdn_stack4;", "qwen4exp" },
        { "trace of shared GDN weights", { { "GGML_KPERF_TRACE", "qwen4.gdn_q8" } }, false,
            { GGML_KPERF_QWEN4_GDN_Q8 }, {}, { GGML_KPERF_QWEN4_GDN_Q8 }, nullptr, nullptr, "qwen4exp" },
        { "no shared GDN layout for other architectures", {}, false,
            {}, { GGML_KPERF_QWEN4_GDN_Q8 }, {}, nullptr, nullptr, "qwen35moe" },
        { "Qwen4 router copy needs the one-token FFN", { { "GGML_KPERF_OFF", "qwen35moe.ffn1" } }, false,
            {}, { GGML_KPERF_QWEN4_ROUTER16 }, {}, nullptr, nullptr, "qwen4exp" },
        { "Qwen4 router copy can be disabled alone", { { "GGML_KPERF_OFF", "qwen4.router16" } }, false,
            { GGML_KPERF_QWEN35MOE_FFN1 }, { GGML_KPERF_QWEN4_ROUTER16 }, {}, "qwen4exp", "; off: qwen4.router16;", "qwen4exp" },
        { "trace of Qwen4 router copy", { { "GGML_KPERF_TRACE", "qwen4.router16" } }, false,
            { GGML_KPERF_QWEN4_ROUTER16 }, {}, { GGML_KPERF_QWEN4_ROUTER16 }, nullptr, nullptr, "qwen4exp" },
        { "no Qwen4 router copy on qwen35moe", {}, false,
            { GGML_KPERF_QWEN35MOE_FFN1 }, { GGML_KPERF_QWEN4_ROUTER16 }, {}, nullptr, nullptr, "qwen35moe" },
        { "Qwen4 verify optimizations default on and can be traced", { { "GGML_KPERF_TRACE", "qwen4.kpool_mean4,qwen4.moe_down4,qwen4.mtp_mirror4" } }, false,
            { GGML_KPERF_QWEN4_KPOOL_MEAN4, GGML_KPERF_QWEN4_MOE_DOWN4, GGML_KPERF_QWEN4_MTP_MIRROR4 }, {},
            { GGML_KPERF_QWEN4_KPOOL_MEAN4, GGML_KPERF_QWEN4_MOE_DOWN4, GGML_KPERF_QWEN4_MTP_MIRROR4 }, nullptr, nullptr, "qwen4exp" },
        { "verify optimizations leave their parents enabled", { { "GGML_KPERF_OFF", "qwen4.kpool_mean4,qwen4.moe_down4,qwen4.mtp_mirror4" } }, false,
            { GGML_KPERF_QWEN4_QSA_INDEXER, GGML_KPERF_QWEN35MOE_FFNM, GGML_KPERF_HOST_GRAPH_CACHE },
            { GGML_KPERF_QWEN4_KPOOL_MEAN4, GGML_KPERF_QWEN4_MOE_DOWN4, GGML_KPERF_QWEN4_MTP_MIRROR4 }, {}, nullptr, nullptr, "qwen4exp" },
        { "verify optimizations require their parents", { { "GGML_KPERF_OFF", "qwen4.qsa_indexer,qwen35moe.ffnm,host.graph_cache" } }, false,
            {}, { GGML_KPERF_QWEN4_KPOOL_MEAN4, GGML_KPERF_QWEN4_MOE_DOWN4, GGML_KPERF_QWEN4_MTP_MIRROR4 }, {}, nullptr, nullptr, "qwen4exp" },
        { "no Qwen4 verify optimizations on qwen35moe", {}, false,
            {}, { GGML_KPERF_QWEN4_KPOOL_MEAN4, GGML_KPERF_QWEN4_MOE_DOWN4, GGML_KPERF_QWEN4_MTP_MIRROR4 }, {}, nullptr, nullptr, "qwen35moe" },
        { "few-token paths default on for Qwen4", {}, false,
            { GGML_KPERF_QWEN4_QSA_ROWS_FEW, GGML_KPERF_QWEN4_GDN_FEW, GGML_KPERF_QWEN4_GDN_STACK4, GGML_KPERF_QWEN4_HC_KEEP_FEW }, {}, {}, nullptr, nullptr, "qwen4exp" },
        { "no Qwen4 few-token paths on qwen35moe", {}, false,
            {}, { GGML_KPERF_QWEN4_QSA_ROWS_FEW, GGML_KPERF_QWEN4_GDN_FEW, GGML_KPERF_QWEN4_GDN_STACK4, GGML_KPERF_QWEN4_HC_KEEP_FEW }, {}, nullptr, nullptr, "qwen35moe" },
        { "few-token paths can be disabled without their parents", { { "GGML_KPERF_OFF", "qwen4.qsa_rows_few,qwen4.gdn_few,qwen4.hc_keep_few" } }, false,
            { GGML_KPERF_QWEN4_QSA_ROWS_ONE, GGML_KPERF_QWEN4_GDN_Q8, GGML_KPERF_QWEN4_HC_KEEP },
            { GGML_KPERF_QWEN4_QSA_ROWS_FEW, GGML_KPERF_QWEN4_GDN_FEW, GGML_KPERF_QWEN4_GDN_STACK4, GGML_KPERF_QWEN4_HC_KEEP_FEW }, {}, nullptr, nullptr, "qwen4exp" },
        { "four-column GDN stack can use the generic few-token path", { { "GGML_KPERF_OFF", "qwen4.gdn_stack4" } }, false,
            { GGML_KPERF_QWEN4_GDN_FEW }, { GGML_KPERF_QWEN4_GDN_STACK4 }, {}, "qwen4exp", "; off: qwen4.gdn_stack4;", "qwen4exp" },
        { "trace of four-column GDN stack", { { "GGML_KPERF_TRACE", "qwen4.gdn_stack4" } }, false,
            { GGML_KPERF_QWEN4_GDN_STACK4 }, {}, { GGML_KPERF_QWEN4_GDN_STACK4 }, nullptr, nullptr, "qwen4exp" },
        { "target rows need per-token QSA", { { "GGML_KPERF_OFF", "qwen4.qsa_tok" } }, false,
            { GGML_KPERF_QWEN4_GDN_FEW, GGML_KPERF_QWEN4_HC_KEEP_FEW }, { GGML_KPERF_QWEN4_QSA_ROWS_ONE, GGML_KPERF_QWEN4_QSA_ROWS_FEW }, {}, nullptr, nullptr, "qwen4exp" },
        { "single-token rows can be turned off alone", { { "GGML_KPERF_OFF", "qwen4.qsa_rows_one" } }, false,
            { GGML_KPERF_QWEN4_QSA_TOK, GGML_KPERF_QWEN4_QSA_TOK_BODY }, { GGML_KPERF_QWEN4_QSA_ROWS_ONE }, {},
            "qwen4exp", "; off: qwen4.qsa_rows_one;", "qwen4exp" },
        { "trace of single-token rows", { { "GGML_KPERF_TRACE", "qwen4.qsa_rows_one" } }, false,
            { GGML_KPERF_QWEN4_QSA_ROWS_ONE }, {}, { GGML_KPERF_QWEN4_QSA_ROWS_ONE }, nullptr, nullptr, "qwen4exp" },
        { "no single-token QSA rows on qwen35moe", {}, false,
            {}, { GGML_KPERF_QWEN4_QSA_ROWS_ONE }, {}, nullptr, nullptr, "qwen35moe" },
        { "HC post input lifetimes and pre column split need HC fusion", { { "GGML_KPERF_OFF", "qwen4.hc_fuse" } }, false,
            {}, { GGML_KPERF_QWEN4_HC_KEEP, GGML_KPERF_QWEN4_HC_COLS }, {}, nullptr, nullptr, "qwen4exp" },
        { "HC post input lifetimes can be turned off alone", { { "GGML_KPERF_OFF", "qwen4.hc_keep" } }, false,
            { GGML_KPERF_QWEN4_HC_FUSE, GGML_KPERF_QWEN4_HC_COLS }, { GGML_KPERF_QWEN4_HC_KEEP, GGML_KPERF_QWEN4_HC_KEEP_FEW }, {}, "qwen4exp", "; off: qwen4.hc_keep qwen4.hc_keep_few;", "qwen4exp" },
        { "trace of HC post input lifetimes", { { "GGML_KPERF_TRACE", "qwen4.hc_keep" } }, false,
            { GGML_KPERF_QWEN4_HC_KEEP }, {}, { GGML_KPERF_QWEN4_HC_KEEP }, nullptr, nullptr, "qwen4exp" },
        { "no HC post input lifetimes or pre column split on qwen35moe", {}, false,
            {}, { GGML_KPERF_QWEN4_HC_KEEP, GGML_KPERF_QWEN4_HC_COLS }, {}, nullptr, nullptr, "qwen35moe" },
        { "HC pre column split can be turned off alone", { { "GGML_KPERF_OFF", "qwen4.hc_cols" } }, false,
            { GGML_KPERF_QWEN4_HC_FUSE, GGML_KPERF_QWEN4_HC_KEEP }, { GGML_KPERF_QWEN4_HC_COLS }, {},
            "qwen4exp", "; off: qwen4.hc_cols;", "qwen4exp" },
        { "trace of HC pre column split", { { "GGML_KPERF_TRACE", "qwen4.hc_cols" } }, false,
            { GGML_KPERF_QWEN4_HC_COLS }, {}, { GGML_KPERF_QWEN4_HC_COLS }, nullptr, nullptr, "qwen4exp" },
        { "four-token HC paths default on", {}, false,
            { GGML_KPERF_QWEN4_HC_LO_FEW, GGML_KPERF_QWEN4_HC_UP_FEW }, {}, {}, nullptr, nullptr, "qwen4exp" },
        { "four-token HC copy can be disabled without changing single-token HC", { { "GGML_KPERF_OFF", "qwen4.hc_lo_few" } }, false,
            { GGML_KPERF_QWEN4_HC_LO, GGML_KPERF_QWEN4_HC_UP_ONE }, { GGML_KPERF_QWEN4_HC_LO_FEW }, {},
            "qwen4exp", "; off: qwen4.hc_lo_few;", "qwen4exp" },
        { "four-token HC up can be disabled without losing the copy", { { "GGML_KPERF_OFF", "qwen4.hc_up_few" } }, false,
            { GGML_KPERF_QWEN4_HC_LO_FEW, GGML_KPERF_QWEN4_HC_UP_ONE }, { GGML_KPERF_QWEN4_HC_UP_FEW }, {},
            "qwen4exp", "; off: qwen4.hc_up_few;", "qwen4exp" },
        { "trace four-token HC low and up", { { "GGML_KPERF_TRACE", "qwen4.hc_lo_few,qwen4.hc_up_few" } }, false,
            {}, {}, { GGML_KPERF_QWEN4_HC_LO_FEW, GGML_KPERF_QWEN4_HC_UP_FEW }, nullptr, nullptr, "qwen4exp" },
        { "HC up needs the padded low-rank copy", { { "GGML_KPERF_OFF", "qwen4.hc_lo" } }, false,
            { GGML_KPERF_QWEN4_HC_DOWN_Q8, GGML_KPERF_QWEN35MOE_DECQ8 }, { GGML_KPERF_QWEN4_HC_LO, GGML_KPERF_QWEN4_HC_UP_ONE }, {},
            "qwen4exp", "; off: qwen4.hc_lo qwen4.hc_up_one qwen4.hc_lo_few qwen4.hc_up_few;", "qwen4exp" },
        { "HC up off leaves the padded copies enabled", { { "GGML_KPERF_OFF", "qwen4.hc_up_one" } }, false,
            { GGML_KPERF_QWEN4_HC_LO, GGML_KPERF_QWEN4_HC_LO_FEW, GGML_KPERF_QWEN4_HC_UP_PRE }, { GGML_KPERF_QWEN4_HC_UP_ONE, GGML_KPERF_QWEN4_HC_UP_FEW }, {},
            "qwen4exp", "; off: qwen4.hc_up_one qwen4.hc_up_few;", "qwen4exp" },
        { "trace single-token HC low and up", { { "GGML_KPERF_TRACE", "qwen4.hc_lo,qwen4.hc_up_one" } }, false,
            { GGML_KPERF_QWEN4_HC_LO, GGML_KPERF_QWEN4_HC_UP_ONE }, {}, { GGML_KPERF_QWEN4_HC_LO, GGML_KPERF_QWEN4_HC_UP_ONE }, nullptr, nullptr, "qwen4exp" },
        { "no HC low or up on qwen35moe", {}, false,
            { GGML_KPERF_QWEN35MOE_DECQ8 }, { GGML_KPERF_QWEN4_HC_LO, GGML_KPERF_QWEN4_HC_UP_ONE, GGML_KPERF_QWEN4_HC_LO_FEW, GGML_KPERF_QWEN4_HC_UP_FEW }, {}, nullptr, nullptr, "qwen35moe" },
        { "qwen4.hc_nof32_alias can be turned off alone", { { "GGML_KPERF_OFF", "qwen4.hc_nof32_alias" } }, false,
            { GGML_KPERF_QWEN4_HC_FUSE, GGML_KPERF_QWEN4_HC_UP_PRE, GGML_KPERF_QWEN4_HC_POST_NOF32, GGML_KPERF_QWEN4_HC_INIT_NORM }, { GGML_KPERF_QWEN4_HC_NOF32_ALIAS }, {},
            "qwen4exp", "; off: qwen4.hc_nof32_alias;",
            "qwen4exp" },
        { "qwen4.kpool_inc can be turned off alone", { { "GGML_KPERF_OFF", "qwen4.kpool_inc" } }, false,
            { GGML_KPERF_QWEN4_QSA_INDEXER, GGML_KPERF_QWEN4_QSA_POOL_RANGE, GGML_KPERF_QWEN4_PLE_CONV, GGML_KPERF_HOST_INPUT_DEFER }, { GGML_KPERF_QWEN4_KPOOL_INC }, {},
            "qwen4exp", "qwen4.ple_conv qwen4.qsa_dec_direct qwen4.kpool_persist qwen4.qsa_coarse_v3 qwen4.qsa_coarse_epi qwen4.qsa_ws_alloc host.replan_async host.upload_evict qwen4.mtp_eh_pairs host.graph_cache qwen4.mtp_mirror4 qwen4.fill_noleaf host.prefetch_batch qwen4.qsa_coarse_gmax2 qwen4.qsa_coarse_hloop qwen4.qsa_coarse_pair qwen4.ple_mlock host.ckpt_staged host.prewarm hip.graph_reinst qwen4.mtp_eh_q8 qwen4.prefill_event qwen4.gdn_ring qwen4.down_q6 qwen4.hc_keep qwen4.hc_keep_few qwen4.hc_cols qwen4.hc_lo qwen4.hc_up_one qwen4.hc_lo_few qwen4.hc_up_few qwen4.router16 qwen4.moe_rows qwen4.pp_layout; off: qwen4.kpool_inc;",
            "qwen4exp" },
        { "trace of qwen4.kpool_inc", { { "GGML_KPERF_TRACE", "qwen4.kpool_inc" } }, false,
            { GGML_KPERF_QWEN4_KPOOL_INC }, {}, { GGML_KPERF_QWEN4_KPOOL_INC },
            "qwen4exp", "qwen4.ple_conv qwen4.qsa_dec_direct qwen4.kpool_inc qwen4.kpool_persist qwen4.qsa_coarse_v3 qwen4.qsa_coarse_epi qwen4.qsa_ws_alloc host.replan_async host.upload_evict qwen4.mtp_eh_pairs host.graph_cache qwen4.mtp_mirror4 qwen4.fill_noleaf host.prefetch_batch qwen4.qsa_coarse_gmax2 qwen4.qsa_coarse_hloop qwen4.qsa_coarse_pair qwen4.ple_mlock host.ckpt_staged host.prewarm hip.graph_reinst qwen4.mtp_eh_q8 qwen4.prefill_event qwen4.gdn_ring qwen4.down_q6 qwen4.hc_keep qwen4.hc_keep_few qwen4.hc_cols qwen4.hc_lo qwen4.hc_up_one qwen4.hc_lo_few qwen4.hc_up_few qwen4.router16 qwen4.moe_rows qwen4.pp_layout; off: none;",
            "qwen4exp" },
        { "qwen4.kpool_persist can be turned off alone", { { "GGML_KPERF_OFF", "qwen4.kpool_persist" } }, false,
            { GGML_KPERF_QWEN4_QSA_INDEXER, GGML_KPERF_QWEN4_KPOOL_INC, GGML_KPERF_QWEN4_PLE_CONV, GGML_KPERF_HOST_INPUT_DEFER }, { GGML_KPERF_QWEN4_KPOOL_PERSIST }, {},
            "qwen4exp", "qwen4.ple_conv qwen4.qsa_dec_direct qwen4.kpool_inc qwen4.qsa_coarse_v3 qwen4.qsa_coarse_epi qwen4.qsa_ws_alloc host.replan_async host.upload_evict qwen4.mtp_eh_pairs host.graph_cache qwen4.mtp_mirror4 qwen4.fill_noleaf host.prefetch_batch qwen4.qsa_coarse_gmax2 qwen4.qsa_coarse_hloop qwen4.qsa_coarse_pair qwen4.ple_mlock host.ckpt_staged host.prewarm hip.graph_reinst qwen4.mtp_eh_q8 qwen4.prefill_event qwen4.gdn_ring qwen4.down_q6 qwen4.hc_keep qwen4.hc_keep_few qwen4.hc_cols qwen4.hc_lo qwen4.hc_up_one qwen4.hc_lo_few qwen4.hc_up_few qwen4.router16 qwen4.moe_rows qwen4.pp_layout; off: qwen4.kpool_persist;",
            "qwen4exp" },
        { "trace of qwen4.kpool_persist", { { "GGML_KPERF_TRACE", "qwen4.kpool_persist" } }, false,
            { GGML_KPERF_QWEN4_KPOOL_PERSIST }, {}, { GGML_KPERF_QWEN4_KPOOL_PERSIST },
            "qwen4exp", "qwen4.kpool_inc qwen4.kpool_persist qwen4.qsa_coarse_v3 qwen4.qsa_coarse_epi qwen4.qsa_ws_alloc host.replan_async host.upload_evict qwen4.mtp_eh_pairs host.graph_cache qwen4.mtp_mirror4 qwen4.fill_noleaf host.prefetch_batch qwen4.qsa_coarse_gmax2 qwen4.qsa_coarse_hloop qwen4.qsa_coarse_pair qwen4.ple_mlock host.ckpt_staged host.prewarm hip.graph_reinst qwen4.mtp_eh_q8 qwen4.prefill_event qwen4.gdn_ring qwen4.down_q6 qwen4.hc_keep qwen4.hc_keep_few qwen4.hc_cols qwen4.hc_lo qwen4.hc_up_one qwen4.hc_lo_few qwen4.hc_up_few qwen4.router16 qwen4.moe_rows qwen4.pp_layout; off: none;",
            "qwen4exp" },
        { "qwen4.kpool_persist is off on qwen35moe", {}, false,
            { GGML_KPERF_HIP_FASPARSE_DEC }, { GGML_KPERF_QWEN4_KPOOL_INC, GGML_KPERF_QWEN4_KPOOL_PERSIST }, {},
            nullptr, nullptr,
            "qwen35moe" },
        { "hip.sparse_wmma can be turned off, qsa_pfattn needs it", { { "GGML_KPERF_OFF", "hip.sparse_wmma" } }, false,
            { GGML_KPERF_HIP_FASPARSE_DEC, GGML_KPERF_QWEN4_QSA_INDEXER }, { GGML_KPERF_HIP_SPARSE_WMMA, GGML_KPERF_QWEN4_QSA_PFATTN, GGML_KPERF_QWEN4_QSA_PFATTN_PIPE }, {},
            "qwen4exp", "; off: hip.sparse_wmma qwen4.qsa_pfattn qwen4.qsa_pfattn_pipe;",
            "qwen4exp" },
        { "qwen4.qsa_indexer_wmma is lossy and opt-in", { { "GGML_QWEN4_INDEXER_WMMA", "1" } }, false,
            { GGML_KPERF_QWEN4_QSA_INDEXER, GGML_KPERF_QWEN4_QSA_INDEXER_WMMA }, {}, {},
            "qwen4exp", "; lossy on: qwen4.qsa_indexer_wmma",
            "qwen4exp" },
        { "host.graph_cache off disables the private mirror scheduler", { { "GGML_KPERF_OFF", "host.graph_cache" } }, false,
            { GGML_KPERF_HOST_TOK_CACHE, GGML_KPERF_HOST_UPLOAD_EVICT, GGML_KPERF_QWEN35MOE_MTPSTORE, GGML_KPERF_QWEN4_MTP_EH_PAIRS }, { GGML_KPERF_HOST_GRAPH_CACHE }, {},
            "qwen4exp", "host.upload_evict qwen4.mtp_eh_pairs qwen4.fill_noleaf host.prefetch_batch qwen4.qsa_coarse_gmax2 qwen4.qsa_coarse_hloop qwen4.qsa_coarse_pair qwen4.ple_mlock host.ckpt_staged host.prewarm hip.graph_reinst qwen4.mtp_eh_q8 qwen4.prefill_event qwen4.gdn_ring qwen4.down_q6 qwen4.hc_keep qwen4.hc_keep_few qwen4.hc_cols qwen4.hc_lo qwen4.hc_up_one qwen4.hc_lo_few qwen4.hc_up_few qwen4.router16 qwen4.moe_rows qwen4.pp_layout; off: host.graph_cache qwen4.mtp_mirror4;",
            "qwen4exp" },
        { "trace of host.graph_cache", { { "GGML_KPERF_TRACE", "host.graph_cache" } }, false,
            { GGML_KPERF_HOST_GRAPH_CACHE }, {}, { GGML_KPERF_HOST_GRAPH_CACHE },
            "gpt-oss", "host.upload_evict host.graph_cache host.prefetch_batch host.ckpt_staged host.prewarm hip.graph_reinst; off: none;" },
        { "qwen4.prefill_event can be turned off alone", { { "GGML_KPERF_OFF", "qwen4.prefill_event" } }, false,
            { GGML_KPERF_QWEN4_MTP_EH_Q8 }, { GGML_KPERF_QWEN4_PREFILL_EVENT }, {},
            "qwen4exp", "qwen4.mtp_eh_q8 qwen4.gdn_ring qwen4.down_q6 qwen4.hc_keep qwen4.hc_keep_few qwen4.hc_cols qwen4.hc_lo qwen4.hc_up_one qwen4.hc_lo_few qwen4.hc_up_few qwen4.router16 qwen4.moe_rows qwen4.pp_layout; off: qwen4.prefill_event;", "qwen4exp" },
        { "qwen4.prefill_event is independent of paired projections", { { "GGML_KPERF_OFF", "qwen4.mtp_eh_q8" } }, false,
            { GGML_KPERF_QWEN4_PREFILL_EVENT }, { GGML_KPERF_QWEN4_MTP_EH_Q8 }, {}, nullptr, nullptr, "qwen4exp" },
        { "qwen4.prefill_event is scoped to qwen4exp", {}, false,
            {}, { GGML_KPERF_QWEN4_PREFILL_EVENT }, {}, nullptr, nullptr, "qwen35moe" },
        { "qwen4.mtp_eh_q8 needs paired products", { { "GGML_KPERF_OFF", "qwen4.mtp_eh_pairs" } }, false,
            { GGML_KPERF_HIP_MMVQ_RDNA3 }, { GGML_KPERF_QWEN4_MTP_EH_PAIRS, GGML_KPERF_QWEN4_MTP_EH_Q8 }, {},
            "qwen4exp", "; off: qwen4.mtp_eh_pairs qwen4.mtp_eh_q8;", "qwen4exp" },
        { "qwen4.mtp_eh_q8 can be turned off alone", { { "GGML_KPERF_OFF", "qwen4.mtp_eh_q8" } }, false,
            { GGML_KPERF_QWEN4_MTP_EH_PAIRS }, { GGML_KPERF_QWEN4_MTP_EH_Q8 }, {},
            "qwen4exp", "hip.graph_reinst qwen4.prefill_event qwen4.gdn_ring qwen4.down_q6 qwen4.hc_keep qwen4.hc_keep_few qwen4.hc_cols qwen4.hc_lo qwen4.hc_up_one qwen4.hc_lo_few qwen4.hc_up_few qwen4.router16 qwen4.moe_rows qwen4.pp_layout; off: qwen4.mtp_eh_q8;", "qwen4exp" },
        { "qwen4.mtp_eh_q8 is scoped to qwen4exp", {}, false,
            { GGML_KPERF_HIP_MMVQ_RDNA3 }, { GGML_KPERF_QWEN4_MTP_EH_Q8 }, {}, nullptr, nullptr, "qwen35moe" },
        { "qwen4.mtp_eh_q8 is exact on qwen4exp", {}, false,
            { GGML_KPERF_QWEN4_MTP_EH_Q8 }, {}, {}, "qwen4exp", "hip.graph_reinst qwen4.mtp_eh_q8 qwen4.prefill_event qwen4.gdn_ring qwen4.down_q6 qwen4.hc_keep qwen4.hc_keep_few qwen4.hc_cols qwen4.hc_lo qwen4.hc_up_one qwen4.hc_lo_few qwen4.hc_up_few qwen4.router16 qwen4.moe_rows qwen4.pp_layout; off: none; lossy on: none", "qwen4exp" },
        { "qwen4.mtp_eh_pairs can be turned off alone", { { "GGML_KPERF_OFF", "qwen4.mtp_eh_pairs" } }, false,
            { GGML_KPERF_HOST_UPLOAD_EVICT, GGML_KPERF_QWEN35MOE_MTPSTORE }, { GGML_KPERF_QWEN4_MTP_EH_PAIRS }, {},
            "qwen4exp", "host.replan_async host.upload_evict host.graph_cache qwen4.mtp_mirror4 qwen4.fill_noleaf host.prefetch_batch qwen4.qsa_coarse_gmax2 qwen4.qsa_coarse_hloop qwen4.qsa_coarse_pair qwen4.ple_mlock host.ckpt_staged host.prewarm hip.graph_reinst qwen4.prefill_event qwen4.gdn_ring qwen4.down_q6 qwen4.hc_keep qwen4.hc_keep_few qwen4.hc_cols qwen4.hc_lo qwen4.hc_up_one qwen4.hc_lo_few qwen4.hc_up_few qwen4.router16 qwen4.moe_rows qwen4.pp_layout; off: qwen4.mtp_eh_pairs qwen4.mtp_eh_q8; lossy on: none",
            "qwen4exp" },
        { "qwen4.mtp_eh_pairs is off on qwen35moe", {}, false,
            { GGML_KPERF_QWEN35MOE_MTPSTORE }, { GGML_KPERF_QWEN4_MTP_EH_PAIRS }, {},
            nullptr, nullptr,
            "qwen35moe" },
        { "trace of qwen4.mtp_eh_pairs", { { "GGML_KPERF_TRACE", "qwen4.mtp_eh_pairs" } }, false,
            { GGML_KPERF_QWEN4_MTP_EH_PAIRS }, {}, { GGML_KPERF_QWEN4_MTP_EH_PAIRS },
            "qwen4exp", "host.upload_evict qwen4.mtp_eh_pairs host.graph_cache qwen4.mtp_mirror4 qwen4.fill_noleaf host.prefetch_batch qwen4.qsa_coarse_gmax2 qwen4.qsa_coarse_hloop qwen4.qsa_coarse_pair qwen4.ple_mlock host.ckpt_staged host.prewarm hip.graph_reinst qwen4.mtp_eh_q8 qwen4.prefill_event qwen4.gdn_ring qwen4.down_q6 qwen4.hc_keep qwen4.hc_keep_few qwen4.hc_cols qwen4.hc_lo qwen4.hc_up_one qwen4.hc_lo_few qwen4.hc_up_few qwen4.router16 qwen4.moe_rows qwen4.pp_layout; off: none; lossy on: none",
            "qwen4exp" },
        { "qwen35moe.actq8 turns off cleanly on qwen4exp", { { "GGML_KPERF_OFF", "qwen35moe.actq8" } }, false,
            { GGML_KPERF_QWEN4_HC_FUSE, GGML_KPERF_QWEN35MOE_EXPTAIL }, { GGML_KPERF_QWEN35MOE_ACTQ8 }, {},
            "qwen4exp", "; off: qwen35moe.actq8;",
            "qwen4exp" },
        { "model scope: unknown arch gets universal and explicit lossy entries", { { "GGML_QWEN35_Q6K_MMQ", "1" } }, false,
            { GGML_KPERF_HIP_MOE_NCOLS32, GGML_KPERF_HOST_TOK_CACHE, GGML_KPERF_HIP_SPARSE_WMMA, GGML_KPERF_QWEN35_Q6K_MMQ },
            { GGML_KPERF_QWEN35MOE_PFATTN, GGML_KPERF_QWEN35MOE_EXPTAIL, GGML_KPERF_QWEN35MOE_ACTQ8, GGML_KPERF_QWEN35_GDN1, GGML_KPERF_QWEN4_QSA_PFATTN, GGML_KPERF_QWEN4_QSA_INDEXER, GGML_KPERF_QWEN4_QSA_INDEXER_TOPK, GGML_KPERF_QWEN4_QSA_POOL_RANGE, GGML_KPERF_QWEN4_QSA_DENSE_SHALLOW, GGML_KPERF_QWEN4_QSA_INDEXER_WMMA, GGML_KPERF_QWEN4_HC_FUSE, GGML_KPERF_QWEN4_HC_UP_PRE, GGML_KPERF_QWEN4_HC_POST_NOF32, GGML_KPERF_QWEN4_HC_DOWN_Q8, GGML_KPERF_QWEN4_PLE_CONV, GGML_KPERF_QWEN4_QSA_DEC_DIRECT, GGML_KPERF_QWEN4_KPOOL_INC, GGML_KPERF_QWEN4_KPOOL_PERSIST, GGML_KPERF_QWEN4_QSA_COARSE_V3, GGML_KPERF_QWEN4_QSA_COARSE_EPI }, {},
            "gpt-oss", "on 33: hip.moe_ncols32",
            "gpt-oss" },
        // hip.graph_reinst: no hipGraphExecUpdate in HIP builds (ggml-cuda/graph-exec.h); on for every architecture and device, off only
        // for the diagnostic arm of the update path
        { "hip.graph_reinst is on for every architecture, also without a gfx1103 device", {}, false,
            { GGML_KPERF_HIP_GRAPH_REINST }, { GGML_KPERF_HOST_REPLAN_ASYNC }, {},
            "gpt-oss", "host.ckpt_staged hip.graph_reinst; off: none;", "gpt-oss", false },
        { "hip.graph_reinst can be turned off alone (the update path)", { { "GGML_KPERF_OFF", "hip.graph_reinst" } }, false,
            { GGML_KPERF_HIP_INPUTS_N, GGML_KPERF_HIP_FA_ROWS_F16, GGML_KPERF_HOST_GRAPH_CACHE }, { GGML_KPERF_HIP_GRAPH_REINST }, {},
            "qwen4exp", "host.ckpt_staged host.prewarm qwen4.mtp_eh_q8 qwen4.prefill_event qwen4.gdn_ring qwen4.down_q6 qwen4.hc_keep qwen4.hc_keep_few qwen4.hc_cols qwen4.hc_lo qwen4.hc_up_one qwen4.hc_lo_few qwen4.hc_up_few qwen4.router16 qwen4.moe_rows qwen4.pp_layout; off: hip.graph_reinst; lossy on: none",
            "qwen4exp" },
        { "trace of hip.graph_reinst", { { "GGML_KPERF_TRACE", "hip.graph_reinst" } }, false,
            { GGML_KPERF_HIP_GRAPH_REINST }, {}, { GGML_KPERF_HIP_GRAPH_REINST },
            "qwen35moe", "host.prewarm hip.graph_reinst; off: none;" },
        { "trace of hip.graph_reinst also with it off (both arms log their action)",
            { { "GGML_KPERF_OFF", "hip.graph_reinst" }, { "GGML_KPERF_TRACE", "hip.graph_reinst" } }, false,
            { GGML_KPERF_HOST_PREWARM }, { GGML_KPERF_HIP_GRAPH_REINST }, { GGML_KPERF_HIP_GRAPH_REINST },
            "qwen35", "host.prewarm qwen35.upq8 qwen35.xs_split qwen35.pfslice qwen35.gdnpf_lds4 qwen35.gdnpf_conv qwen35.xs_dm4 qwen35.xs_dm5 qwen35.xs_pack qwen35.xs_roll5 qwen35.xs_vec6 qwen35.gnorm_ds4 qwen35.normq_ffn qwen35.normq_attn qwen35.agate_ds4 qwen35.gdnpf_small qwen35.xs_body qwen35.upq8_tail qwen35.xs_narrow qwen35.xs_edge6 qwen35.xs_wide qwen35.xs_share qwen35.xs_bal144 qwen35.xs_bal160 qwen35.xs_dots qwen35.xs_stripe qwen35.pfplan qwen35.xs_short; off: hip.graph_reinst;" },
        { "start-up line with hip.graph_reinst off", { { "GGML_KPERF_OFF", "hip.graph_reinst" } }, false, {}, { GGML_KPERF_HIP_GRAPH_REINST }, {},
            nullptr, nullptr, nullptr, true, nullptr, nullptr, "ggml_kperf: 202 of 205 entries on, off: hip.graph_reinst, lossy on: none\n" },
    };

    int n_fail = 0;
    for (const test_case & tc : cases) {
        fflush(stdout);
        fflush(stderr);
        const pid_t pid = fork();
        if (pid < 0) {
            perror("fork");
            return 1;
        }
        if (pid == 0) {
            if (tc.aborts) {
                // the abort message goes to stderr, keep the test output short
                if (!freopen("/dev/null", "w", stderr)) {
                    _exit(3);
                }
            }
            _exit(run_case(tc));
        }
        int status = 0;
        waitpid(pid, &status, 0);
        const bool aborted = WIFSIGNALED(status) && WTERMSIG(status) == SIGABRT;
        const bool passed  = tc.aborts ? aborted : WIFEXITED(status) && WEXITSTATUS(status) == 0;
        printf("%s: %s\n", passed ? "OK  " : "FAIL", tc.name);
        n_fail += !passed;
    }
    // Verify multi-arch process-wide intersection + per-thread model scope override/restore.
    {
        fflush(stdout);
        fflush(stderr);
        const pid_t pid = fork();
        if (pid < 0) {
            perror("fork");
            return 1;
        }
        if (pid == 0) {
            unsetenv("GGML_KPERF_OFF");
            unsetenv("GGML_KPERF_TRACE");
            unsetenv("GGML_QWEN4_INDEXER_WMMA");
            ggml_kperf_set_model("qwen35");
            ggml_kperf_set_model("qwen4exp");
            int bad = 0;
            // Process-wide fallback is intersection: universal on, arch-specific off
            bad += !ggml_kperf_on(GGML_KPERF_HIP_MOE_NCOLS32);
            bad += !ggml_kperf_on(GGML_KPERF_HIP_SPARSE_WMMA);
            bad +=  ggml_kperf_on(GGML_KPERF_QWEN35_GDN1);
            bad +=  ggml_kperf_on(GGML_KPERF_QWEN4_HC_FUSE);
            bad +=  ggml_kperf_on(GGML_KPERF_QWEN35MOE_ACTQ8);
            // Thread-local scope for qwen4exp overrides intersection on calling thread
            const char * prev1 = ggml_kperf_set_thread_model("qwen4exp");
            bad += (prev1 != nullptr);
            bad += !ggml_kperf_on(GGML_KPERF_QWEN4_HC_FUSE);
            bad += !ggml_kperf_on(GGML_KPERF_QWEN35MOE_ACTQ8);
            bad +=  ggml_kperf_on(GGML_KPERF_QWEN35_GDN1);
            // Nested thread-local scope for qwen35
            const char * prev2 = ggml_kperf_set_thread_model("qwen35");
            bad += (prev2 == nullptr || std::strcmp(prev2, "qwen4exp") != 0);
            bad += !ggml_kperf_on(GGML_KPERF_QWEN35_GDN1);
            bad +=  ggml_kperf_on(GGML_KPERF_QWEN4_HC_FUSE);
            // Restore back to qwen4exp, then back to process-wide intersection
            ggml_kperf_set_thread_model(prev2);
            bad += !ggml_kperf_on(GGML_KPERF_QWEN4_HC_FUSE);
            bad +=  ggml_kperf_on(GGML_KPERF_QWEN35_GDN1);
            ggml_kperf_set_thread_model(prev1);
            bad +=  ggml_kperf_on(GGML_KPERF_QWEN4_HC_FUSE);
            bad +=  ggml_kperf_on(GGML_KPERF_QWEN35_GDN1);
            bad += !ggml_kperf_on(GGML_KPERF_HIP_MOE_NCOLS32);

            // Concurrent threads with distinct thread-local model scopes (qwen35moe vs qwen4exp)
            // after process-wide intersection must see only their own arch's entries with no cross-thread bleed.
            ggml_kperf_set_model("qwen35moe");
            std::atomic<int> tbad{0};
            std::atomic<int> ready{0};
            auto worker = [&](const char * arch, ggml_kperf want_on, ggml_kperf want_off) {
                const char * p = ggml_kperf_set_thread_model(arch);
                ready.fetch_add(1, std::memory_order_acq_rel);
                while (ready.load(std::memory_order_acquire) < 2) {}
                int lb = 0;
                for (int iter = 0; iter < 1000; ++iter) {
                    lb += !ggml_kperf_on(want_on);
                    lb +=  ggml_kperf_on(want_off);
                }
                ggml_kperf_set_thread_model(p);
                tbad.fetch_add(lb, std::memory_order_relaxed);
            };
            std::thread t1(worker, "qwen35moe", GGML_KPERF_QWEN35MOE_FAGQA, GGML_KPERF_QWEN4_HC_FUSE);
            std::thread t2(worker, "qwen4exp",  GGML_KPERF_QWEN4_HC_FUSE,  GGML_KPERF_QWEN35MOE_FAGQA);
            t1.join();
            t2.join();
            bad += tbad.load();
            _exit(bad == 0 ? 0 : 1);
        }
        int status = 0;
        waitpid(pid, &status, 0);
        const bool passed = WIFEXITED(status) && WEXITSTATUS(status) == 0;
        printf("%s: multi-arch intersection and thread-local scope\n", passed ? "OK  " : "FAIL");
        n_fail += !passed;
    }
    printf("%s\n", n_fail == 0 ? "all cases passed" : "some cases failed");
    return n_fail == 0 ? 0 : 1;
}
