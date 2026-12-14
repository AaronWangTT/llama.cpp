// The workspace plan of one call of the per-token attention qwen4.qsa_tok (ggml-cuda/qwen4-qsa-tok-ws.h), on the CPU:
//   - the one table of form ids: each global form (qwen4_qsa_tok_form) and the local id of its launcher, by name (Y: Yp1 0, Yb2 1, SW4 2;
//     body: w2qBm 0, pwBm 1; gf4n 0; Om and Form S keep their global ids), in both directions; a local id that a launcher does not have
//     and an unknown family give no form; a form id does not come from an int (a raw local id) without a cast (static_assert);
//   - an op param outside [0, QWEN4_QSA_TOK_FORM_N) is no form, and the plan refuses it;
//   - the layout of every form at shapes around its limits (tokens of the Y forms, n_pack steps, F16, the gf4n window cap, body tokens,
//     the 2^50-byte cap of a part at and past it): a shape the form refuses is refused with the layout untouched (the -1 of the form
//     part never becomes a size), a shape it takes gives the offsets and the size of an independent sum of the parts rounded to 256.
// Prints PASS / FAIL per check and the totals; rc 1 on a failed check.
#include "ggml-cuda/qwen4-qsa-tok-ws.h"

#include <algorithm>
#include <climits>
#include <cstdio>
#include <string>
#include <type_traits>
#include <vector>

static int n_fail = 0;
static int n_pass = 0;

static void check(bool ok, const std::string & what, const std::string & detail = "") {
    printf("%s %s%s%s\n", ok ? "PASS" : "FAIL", what.c_str(), detail.empty() ? "" : ": ", detail.c_str());
    (ok ? n_pass : n_fail)++;
}

// a raw local id (an int) cannot be passed where the plan takes a form
static_assert(!std::is_convertible<int, qwen4_qsa_tok_form>::value, "an int converts to a form id");
static_assert(!std::is_invocable<decltype(&qwen4_qsa_tok_ws_plan), const qwen4_qsa_tok_f_shape &, int, qwen4_qsa_tok_ws_layout &>::value,
        "the plan takes an int as a form");
static_assert(std::is_invocable<decltype(&qwen4_qsa_tok_ws_plan), const qwen4_qsa_tok_f_shape &, qwen4_qsa_tok_form, qwen4_qsa_tok_ws_layout &>::value,
        "the plan does not take a form");

static int64_t pad256(int64_t n) {
    return (n + 255) / 256 * 256;
}

int main() {
    const int FS = QWEN4_QSA_TOK_FAMILY_FS, Y = QWEN4_QSA_TOK_FAMILY_Y, BODY = QWEN4_QSA_TOK_FAMILY_BODY, GF = QWEN4_QSA_TOK_FAMILY_GF;
    struct form_row {
        qwen4_qsa_tok_form f;
        int                family;
        int                local;
        const char *       name;
    };
    const std::vector<form_row> forms = {
        { QWEN4_QSA_TOK_FORM_OM,  FS,   QWEN4_QSA_TOK_FORM_OM, "Om" },
        { QWEN4_QSA_TOK_FORM_SM,  FS,   QWEN4_QSA_TOK_FORM_SM, "FormS" },
        { QWEN4_QSA_TOK_FORM_YP1, Y,    0, "Yp1" },
        { QWEN4_QSA_TOK_FORM_YB2, Y,    1, "Yb2" },
        { QWEN4_QSA_TOK_FORM_SW4, Y,    2, "SW4" },
        { QWEN4_QSA_TOK_FORM_W2,  BODY, 0, "w2qBm" },
        { QWEN4_QSA_TOK_FORM_PW,  BODY, 1, "pwBm" },
        { QWEN4_QSA_TOK_FORM_GF,  GF,   0, "gf4n" },
    };
    for (const auto & r : forms) {
        const auto & e = QWEN4_QSA_TOK_FORM_LOCAL[r.f];
        check(e.family == r.family && e.local == r.local, std::string("local of ") + r.name,
                "family " + std::to_string(e.family) + " local " + std::to_string(e.local));
        const qwen4_qsa_tok_form g = qwen4_qsa_tok_form_global(r.family, r.local);
        check(g == r.f, std::string("global of ") + r.name, "form " + std::to_string((int) g));
    }
    const std::vector<std::pair<int, int>> no_form = {
        { FS, 2 }, { FS, -1 }, { Y, 3 }, { Y, -1 }, { BODY, 2 }, { GF, 1 }, { 4, 0 }, { -1, 0 }, { Y, INT_MAX }, { BODY, INT_MIN },
    };
    for (const auto & [fam, local] : no_form) {
        const qwen4_qsa_tok_form g = qwen4_qsa_tok_form_global(fam, local);
        check(g == QWEN4_QSA_TOK_FORM_N, "no form, family " + std::to_string(fam) + " local " + std::to_string(local), "form " + std::to_string((int) g));
    }

    // the shapes: 16 heads of 256, 2 KV heads; Q8_0 rows of 272 bytes (cell 544), F16 rows of 512 (cell 1024)
    auto shape = [](int64_t n_tok, int64_t n_kv, int64_t n_pack, bool q8) {
        return qwen4_qsa_tok_f_shape { n_tok, 16, 2, 256, q8, q8 ? 272 : 512, q8 ? 544 : 1024, n_kv, n_pack };
    };
    const qwen4_qsa_tok_ws_layout untouched = { -7, -7, -7, -7, -7, -7 };
    auto same = [](const qwen4_qsa_tok_ws_layout & a, const qwen4_qsa_tok_ws_layout & b) {
        return a.rows == b.rows && a.n_t == b.n_t && a.fault == b.fault && a.cnt == b.cnt && a.form == b.form && a.size == b.size;
    };

    for (int32_t v = 0; v < QWEN4_QSA_TOK_FORM_N; ++v) {
        check(qwen4_qsa_tok_form_from_param(v) == (qwen4_qsa_tok_form) v, "param " + std::to_string(v));
    }
    for (int32_t v : { -1, 8, INT_MIN, INT_MAX }) {
        const qwen4_qsa_tok_form f = qwen4_qsa_tok_form_from_param(v);
        check(f == QWEN4_QSA_TOK_FORM_N, "param " + std::to_string(v) + " is no form");
        qwen4_qsa_tok_ws_layout ws = untouched;
        const char * r = qwen4_qsa_tok_ws_plan(shape(1, 4096, 2064, true), f, ws);
        check(r != nullptr && same(ws, untouched), "plan of param " + std::to_string(v) + " refused", r ? r : "taken");
    }

    // each case: the shape, and the forms that take it (by name); every other form refuses it
    struct ws_case {
        const char *             name;
        qwen4_qsa_tok_f_shape    s;
        std::vector<std::string> take;
    };
    const std::vector<std::string> all = { "Om", "FormS", "Yp1", "Yb2", "SW4", "w2qBm", "pwBm", "gf4n" };
    const int64_t M24 = int64_t(1) << 24;
    const std::vector<ws_case> cases = {
        { "T1",        shape(1,   4096, 2064, true),  all },
        { "T256",      shape(256, 4096, 2304, true),  all },
        { "T257",      shape(257, 4096, 2304, true),  { "Om", "FormS", "w2qBm", "pwBm", "gf4n" } },
        { "T5-F16",    shape(5,   4096, 2064, false), { "Om", "FormS", "Yp1", "Yb2", "SW4" } },
        { "kv4102",    shape(16,  4102, 2064, true),  all },
        { "kv4103",    shape(16,  4103, 2064, true),  { "Om", "FormS", "Yp1", "Yb2", "SW4", "w2qBm", "pwBm" } },
        { "pack2056",  shape(8,   4096, 2056, true),  { "Om", "FormS", "w2qBm", "pwBm", "gf4n" } },
        { "T2^24",     shape(M24, 4096, 2064, true),  { "Om", "w2qBm", "pwBm", "gf4n" } },
        { "huge",      shape(INT_MAX, 4096, INT_MAX - 15, true), {} },
        { "cap-at",    shape(M24, 4096, M24, true),   { "Om", "w2qBm", "pwBm", "gf4n" } },
        { "cap-past",  shape(M24, 4096, M24 + 1, true), {} },
    };
    for (const auto & c : cases) {
        for (const auto & r : forms) {
            const bool takes = std::find(c.take.begin(), c.take.end(), r.name) != c.take.end();
            qwen4_qsa_tok_ws_layout ws = untouched;
            const char * why = qwen4_qsa_tok_ws_plan(c.s, r.f, ws);
            const std::string tag = std::string("layout ") + c.name + " " + r.name;
            if (!takes) {
                check(why != nullptr && same(ws, untouched), tag, why ? std::string("refused: ") + why : "taken");
                continue;
            }
            // the independent sum: lists, lengths, faults, counters, the form's part
            const bool y = r.family == Y;
            const int64_t form = y ? c.s.n_tok*c.s.n_head_kv*(c.s.n_pack/16)*128*4 : r.f == QWEN4_QSA_TOK_FORM_GF ? (c.s.n_kv + 15)/16*32768 : 0;
            qwen4_qsa_tok_ws_layout want;
            want.rows  = 0;
            want.n_t   = pad256(c.s.n_pack*c.s.n_tok*4);
            want.fault = want.n_t + pad256(c.s.n_tok*4);
            want.cnt   = want.fault + pad256(c.s.n_tok*4);
            want.form  = want.cnt + 256;
            want.size  = want.form + pad256(form);
            check(why == nullptr && same(ws, want), tag, why ? std::string("refused: ") + why :
                    "size " + std::to_string(ws.size) + ", want " + std::to_string(want.size));
        }
    }

    printf("test-qwen4-qsa-tok-ws: %d checks, %d failed\n", n_pass + n_fail, n_fail);
    return n_fail == 0 ? 0 : 1;
}
