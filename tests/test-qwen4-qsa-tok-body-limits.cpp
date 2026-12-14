// The limits of the body forms of the per-token attention F (ggml-cuda/qwen4-qsa-tok-body-limits.h), on the CPU: the same function as
// the launcher of the HIP kernels uses, without a GPU.
//   - every limit of the two body forms (w2qBm, pwBm) at the limit and just past it: the limits of F that every form has (the ones of
//     the oracle) give the oracle's reason, the body limits (Q8_0 K / V, at most 2^24 tokens) the reason of the body rows;
//   - form ids other than 0 and 1 are refused, also the global ids 5 and 6 of the two forms (the body ids are local: 0 / 1 here,
//     QWEN4_QSA_TOK_FORM_W2 / _PW in qwen4_qsa_tok_f_refusal);
//   - the integer bounds of the launch at the largest n_tok taken: the threads of the grid in x below 2^32, the token index of the
//     last warp in int.
#include "ggml-cuda/qwen4-qsa-tok-body-limits.h"

#include <cstdio>
#include <cstring>
#include <vector>

static int n_fail = 0;
static int n_pass = 0;

static void check(bool ok, const char * what, const char * detail = "") {
    printf("%s %s%s%s\n", ok ? "PASS" : "FAIL", what, detail[0] ? ": " : "", detail);
    (ok ? n_pass : n_fail)++;
}

static const char * name_of(const char * r) {
    return r ? r : "takes";
}

int main() {
    using fs = qwen4_qsa_tok_f_shape;
    // a prompt piece of 1024 tokens at a window of 512k cells, Q8_0 K / V
    const fs q8 = { 1024, 16, 2, 256, true, 272, 544, 524288, 2304 };
    const auto with = [](fs s, void (*edit)(fs &)) { edit(s); return s; };

    struct row {
        const char * name;
        const char * reason; // past the limit; nullptr: the reason of the oracle for the same shape
        fs at, past;
    };
    std::vector<row> rows = {
        { "n_tok < 0",        nullptr, with(q8, [](fs & s) { s.n_tok = 0; }),             with(q8, [](fs & s) { s.n_tok = -1; }) },
        { "n_kv < 0",         nullptr, with(q8, [](fs & s) { s.n_kv = 0; }),              with(q8, [](fs & s) { s.n_kv = -1; }) },
        { "n_pack < 0",       nullptr, with(q8, [](fs & s) { s.n_pack = 0; }),            with(q8, [](fs & s) { s.n_pack = -1; }) },
        { "n_kv int",         nullptr, with(q8, [](fs & s) { s.n_kv = INT_MAX; }),        with(q8, [](fs & s) { s.n_kv = int64_t(INT_MAX) + 1; }) },
        { "cell bytes int",   nullptr, with(q8, [](fs & s) { s.cell_bytes = INT_MAX - 3; }), with(q8, [](fs & s) { s.cell_bytes = int64_t(INT_MAX) + 1; }) },
        { "n_pack steps",     nullptr, with(q8, [](fs & s) { s.n_pack = INT_MAX - 15; }), with(q8, [](fs & s) { s.n_pack = INT_MAX - 14; }) },
        { "head_dim 257",     nullptr, q8,                                                with(q8, [](fs & s) { s.head_dim = 257; }) },
        { "head_dim 255",     nullptr, q8,                                                with(q8, [](fs & s) { s.head_dim = 255; }) },
        { "n_head 17",        nullptr, q8,                                                with(q8, [](fs & s) { s.n_head = 17; }) },
        { "n_head 15",        nullptr, q8,                                                with(q8, [](fs & s) { s.n_head = 15; }) },
        { "n_head_kv 3",      nullptr, q8,                                                with(q8, [](fs & s) { s.n_head_kv = 3; }) },
        { "n_head_kv 1",      nullptr, q8,                                                with(q8, [](fs & s) { s.n_head_kv = 1; }) },
        { "row bytes 273",    nullptr, q8,                                                with(q8, [](fs & s) { s.row_bytes = 273; }) },
        { "row bytes 271",    nullptr, q8,                                                with(q8, [](fs & s) { s.row_bytes = 271; }) },
        { "cell bytes 2 rows", nullptr, q8,                                               with(q8, [](fs & s) { s.cell_bytes = 540; }) },
        { "cell bytes step",  nullptr, with(q8, [](fs & s) { s.cell_bytes = 548; }),      with(q8, [](fs & s) { s.cell_bytes = 546; }) },
        { "K / V type",       "K / V not Q8_0 (the body forms and gf4n read Q8_0 blocks)",
                              q8,                                                         with(q8, [](fs & s) { s.q8 = false; s.row_bytes = 512; s.cell_bytes = 1024; }) },
        { "n_tok cap",        "n_tok > 2^24 (body forms: one grid row, an int token index)",
                              with(q8, [](fs & s) { s.n_tok = QWEN4_QSA_TOK_F_BODY_MAX_TOK; }), with(q8, [](fs & s) { s.n_tok = QWEN4_QSA_TOK_F_BODY_MAX_TOK + 1; }) },
        { "n_tok int",        nullptr, with(q8, [](fs & s) { s.n_tok = QWEN4_QSA_TOK_F_BODY_MAX_TOK; }), with(q8, [](fs & s) { s.n_tok = int64_t(INT_MAX) + 1; }) },
    };

    for (int f : { QWEN4_QSA_TOK_BODY_W2, QWEN4_QSA_TOK_BODY_PW }) {
        const char * fname = f == QWEN4_QSA_TOK_BODY_W2 ? "w2qBm" : "pwBm";
        for (const row & r : rows) {
            const char * at   = qwen4_qsa_tok_body_refusal(r.at, f);
            const char * past = qwen4_qsa_tok_body_refusal(r.past, f);
            // the reason of a limit of every form: the oracle's for the same shape, which must refuse it too
            const char * want = r.reason ? r.reason : qwen4_qsa_tok_f_refusal(r.past, QWEN4_QSA_TOK_FORM_OM);
            char w[128];
            char d[256];
            snprintf(w, sizeof(w), "%s %s: taken at the limit, refused past it", fname, r.name);
            snprintf(d, sizeof(d), "at: %s; past: %s", name_of(at), name_of(past));
            check(at == nullptr && past != nullptr && want != nullptr && strcmp(past, want) == 0, w, d);
        }
        // the F16 shape that the oracle takes is refused for the K / V type alone
        const fs f16 = with(q8, [](fs & s) { s.q8 = false; s.row_bytes = 512; s.cell_bytes = 1024; });
        char w[128];
        snprintf(w, sizeof(w), "%s F16 K / V refused, the oracle takes the shape", fname);
        check(qwen4_qsa_tok_f_refusal(f16, QWEN4_QSA_TOK_FORM_OM) == nullptr && qwen4_qsa_tok_body_refusal(f16, f) != nullptr, w);
        // the launch at the largest n_tok taken: 2 blocks per group of tokens, 32 threads in x per block, token index group * tokens + warp
        const int64_t per_block = f == QWEN4_QSA_TOK_BODY_W2 ? QWEN4_QSA_TOK_BODY_W2_TOK : QWEN4_QSA_TOK_BODY_PW_TOK;
        const int64_t n_blk     = 2*((QWEN4_QSA_TOK_F_BODY_MAX_TOK + per_block - 1)/per_block);
        const int64_t last_tok  = (n_blk/2)*per_block - 1;
        char d[128];
        snprintf(d, sizeof(d), "blocks %lld, threads in x %lld, last token index %lld", (long long) n_blk, (long long) (n_blk*32), (long long) last_tok);
        snprintf(w, sizeof(w), "%s launch at n_tok 2^24 in the int and grid bounds", fname);
        check(n_blk*32 <= int64_t(UINT32_MAX) && last_tok <= INT_MAX && n_blk <= INT_MAX, w, d);
    }
    for (int f : { -1, 2, int(QWEN4_QSA_TOK_FORM_W2), int(QWEN4_QSA_TOK_FORM_PW), INT_MIN, INT_MAX }) {
        char w[64];
        snprintf(w, sizeof(w), "body form id %d refused", f);
        const char * r = qwen4_qsa_tok_body_refusal(q8, f);
        check(r && !strcmp(r, "unknown body form"), w);
    }

    printf("test-qwen4-qsa-tok-body-limits: %s (%d passed, %d failed)\n", n_fail == 0 && n_pass > 0 ? "OK" : "FAIL", n_pass, n_fail);
    return n_fail == 0 && n_pass > 0 ? 0 : 1;
}
