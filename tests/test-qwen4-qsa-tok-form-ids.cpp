// One table of the form ids of the per-token attention F, on the CPU: the global id of every form (qwen4_qsa_tok_form of
// ggml-cuda/qwen4-qsa-tok-limits.h) and the local id that the hook / launcher of its family takes. Each family header is checked
// against the table for every local id, valid or not:
//   - the Y forms (qwen4-qsa-tok-fy-limits.h, local 0 / 1 / 2): qwen4_qsa_tok_fy_global, and the id that qwen4_qsa_tok_fy_refusal and
//     qwen4_qsa_tok_fy_sbuf_floats pass to qwen4_qsa_tok_f_refusal / qwen4_qsa_tok_f_ws_bytes;
//   - the body forms (qwen4-qsa-tok-body-limits.h, local 0 / 1): the id that qwen4_qsa_tok_body_refusal and
//     qwen4_qsa_tok_body_wit_words pass to qwen4_qsa_tok_f_refusal;
//   - gf4n (qwen4-qsa-tok-d0.h) has no local id: its launcher passes QWEN4_QSA_TOK_FORM_GF itself (device code, not built here); the
//     plane bytes of qwen4-qsa-tok-d0.h must be the workspace of the table's gf4n id, and the window cap must belong to that id only.
// The passed ids are seen because the two functions of F are wrapped while the family headers are included, so a swapped or missing
// id fails also between forms whose limits are the same (Yp1 / Yb2 / SW4, w2qBm / pwBm).
// The op qwen4.qsa_tok keeps the global id and converts with the table of qwen4-qsa-tok-ws.h (QWEN4_QSA_TOK_FORM_LOCAL,
// qwen4_qsa_tok_form_global, qwen4_qsa_tok_form_from_param): it is checked against the same rows, and every (family, local id) that the
// table has not gives no form.
#include "ggml-cuda/qwen4-qsa-tok-limits.h"

#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

// the ids that the family headers pass to the functions of F, in call order
static std::vector<int> g_seen;

static const char * seen_f_refusal(const qwen4_qsa_tok_f_shape & s, int f) {
    g_seen.push_back(f);
    return qwen4_qsa_tok_f_refusal(s, f);
}

static int64_t seen_f_ws_bytes(const qwen4_qsa_tok_f_shape & s, int f) {
    g_seen.push_back(f);
    return qwen4_qsa_tok_f_ws_bytes(s, f);
}

#define qwen4_qsa_tok_f_refusal  seen_f_refusal
#define qwen4_qsa_tok_f_ws_bytes seen_f_ws_bytes
#include "ggml-cuda/qwen4-qsa-tok-fy-limits.h"
#include "ggml-cuda/qwen4-qsa-tok-body-limits.h"
#undef qwen4_qsa_tok_f_refusal
#undef qwen4_qsa_tok_f_ws_bytes
#include "ggml-cuda/qwen4-qsa-tok-d0.h"
#include "ggml-cuda/qwen4-qsa-tok-ws.h"

enum form_family { FAM_F, FAM_Y, FAM_BODY, FAM_GF };

struct form_row {
    const char * name;
    form_family  fam;
    int          local;  // the id of the form in the hook / launcher of its family
    int          global; // the id of the form in qwen4_qsa_tok_form
};

// the table: Om and Form S take their global ids in ggml_backend_qwen4_qsa_tok_attn; gf4n takes no form id (local 0 = the only form)
static const form_row TABLE[] = {
    { "Om",    FAM_F,    0, 0 },
    { "Sm",    FAM_F,    1, 1 },
    { "Yp1",   FAM_Y,    0, 2 },
    { "Yb2",   FAM_Y,    1, 3 },
    { "SW4",   FAM_Y,    2, 4 },
    { "w2qBm", FAM_BODY, 0, 5 },
    { "pwBm",  FAM_BODY, 1, 6 },
    { "gf4n",  FAM_GF,   0, 7 },
};
static constexpr int N_FORMS = 8;

static int n_pass = 0;
static int n_fail = 0;

static void check(bool ok, const std::string & what, const std::string & detail = "") {
    printf("%s %s%s%s\n", ok ? "PASS" : "FAIL", what.c_str(), ok || detail.empty() ? "" : ": ", ok ? "" : detail.c_str());
    (ok ? n_pass : n_fail)++;
}

// the global id of local id l of family fam in the table, -1 when the table has no such row
static int global_of(form_family fam, int l) {
    for (const form_row & r : TABLE) {
        if (r.fam == fam && r.local == l) {
            return r.global;
        }
    }
    return -1;
}

static const form_row & row_of(const char * name) {
    for (const form_row & r : TABLE) {
        if (strcmp(r.name, name) == 0) {
            return r;
        }
    }
    fprintf(stderr, "no row %s\n", name);
    exit(2);
}

static std::string ids(const std::vector<int> & v) {
    std::string s = "[";
    for (size_t i = 0; i < v.size(); ++i) {
        s += (i ? " " : "") + std::to_string(v[i]);
    }
    return s + "]";
}

// both null, or the same text
static bool same_text(const char * a, const char * b) {
    return a == nullptr ? b == nullptr : b != nullptr && strcmp(a, b) == 0;
}

int main() {
    // a Qwen4 shape that every form takes: 16 heads on 2 KV heads of 256 dims, Q8_0, one token, one step of 16 entries
    qwen4_qsa_tok_f_shape ok = {};
    ok.n_tok      = 1;
    ok.n_head     = 16;
    ok.n_head_kv  = 2;
    ok.head_dim   = 256;
    ok.q8         = true;
    ok.row_bytes  = 272;
    ok.cell_bytes = 544;
    ok.n_kv       = 64;
    ok.n_pack     = 16;

    // the global ids of the limits header are those of the table
    const struct { const char * name; int id; } enum_ids[] = {
        { "Om", QWEN4_QSA_TOK_FORM_OM }, { "Sm", QWEN4_QSA_TOK_FORM_SM }, { "Yp1", QWEN4_QSA_TOK_FORM_YP1 }, { "Yb2", QWEN4_QSA_TOK_FORM_YB2 },
        { "SW4", QWEN4_QSA_TOK_FORM_SW4 }, { "w2qBm", QWEN4_QSA_TOK_FORM_W2 }, { "pwBm", QWEN4_QSA_TOK_FORM_PW }, { "gf4n", QWEN4_QSA_TOK_FORM_GF },
    };
    for (const auto & e : enum_ids) {
        check(e.id == row_of(e.name).global, std::string("global id of ") + e.name, "enum " + std::to_string(e.id) + ", table " + std::to_string(row_of(e.name).global));
    }
    check(QWEN4_QSA_TOK_FORM_N == N_FORMS, "global id count", "QWEN4_QSA_TOK_FORM_N " + std::to_string(QWEN4_QSA_TOK_FORM_N));

    // the local ids of the family headers are those of the table
    const struct { const char * name; int id; } local_ids[] = {
        { "Yp1", QWEN4_QSA_TOK_FY_YP1 }, { "Yb2", QWEN4_QSA_TOK_FY_YB2 }, { "SW4", QWEN4_QSA_TOK_FY_SW4 },
        { "w2qBm", QWEN4_QSA_TOK_BODY_W2 }, { "pwBm", QWEN4_QSA_TOK_BODY_PW },
    };
    for (const auto & e : local_ids) {
        check(e.id == row_of(e.name).local, std::string("local id of ") + e.name, "enum " + std::to_string(e.id) + ", table " + std::to_string(row_of(e.name).local));
    }

    // the table itself: every global id once, every (family, local id) once
    {
        int n_global[N_FORMS] = {};
        bool bad = false;
        for (const form_row & r : TABLE) {
            if (r.global < 0 || r.global >= N_FORMS) {
                bad = true;
            } else {
                n_global[r.global]++;
            }
        }
        for (int g = 0; g < N_FORMS; ++g) {
            bad = bad || n_global[g] != 1;
        }
        check(!bad, "table: every global id once");
        bool dup = false;
        for (const form_row & a : TABLE) {
            for (const form_row & b : TABLE) {
                dup = dup || (&a != &b && a.fam == b.fam && a.local == b.local);
            }
        }
        check(!dup, "table: every local id of a family once");
    }

    // Y forms: every local id, valid or not
    for (const int l : { INT_MIN, -1, 0, 1, 2, 3, 4, INT_MAX }) {
        const int want = global_of(FAM_Y, l);
        const std::string ln = "Y local " + std::to_string(l);
        const int g = qwen4_qsa_tok_fy_global(l);
        check(g == want, ln + " global id", "got " + std::to_string(g) + ", want " + std::to_string(want));
        g_seen.clear();
        const char * r = qwen4_qsa_tok_fy_refusal(ok, l);
        const std::vector<int> seen_r = g_seen;
        if (want >= 0) {
            check(seen_r == std::vector<int>{ want } && same_text(r, qwen4_qsa_tok_f_refusal(ok, want)), ln + " refusal asks its global id",
                  "passed " + ids(seen_r) + ", want [" + std::to_string(want) + "], " + (r ? r : "taken"));
        } else {
            check(seen_r.empty() && same_text(r, "unknown Y form"), ln + " refusal asks its global id", "passed " + ids(seen_r) + ", " + (r ? r : "taken"));
        }
        g_seen.clear();
        const int64_t fl = qwen4_qsa_tok_fy_sbuf_floats(ok, l);
        const std::vector<int> seen_b = g_seen;
        const int64_t want_fl = want >= 0 ? qwen4_qsa_tok_f_ws_bytes(ok, want) / 4 : -1;
        check(seen_b == (want >= 0 ? std::vector<int>{ want } : std::vector<int>{}) && fl == want_fl, ln + " S buffer asks its global id",
              "passed " + ids(seen_b) + ", " + std::to_string(fl) + " floats, want " + std::to_string(want_fl));
    }

    // body forms: every local id, valid or not (also the global ids 5 / 6 given as local ids)
    for (const int l : { INT_MIN, -1, 0, 1, 2, 5, 6, INT_MAX }) {
        const int want = global_of(FAM_BODY, l);
        const std::string ln = "body local " + std::to_string(l);
        g_seen.clear();
        const char * r = qwen4_qsa_tok_body_refusal(ok, l);
        const std::vector<int> seen_r = g_seen;
        if (want >= 0) {
            check(seen_r == std::vector<int>{ want } && same_text(r, qwen4_qsa_tok_f_refusal(ok, want)), ln + " refusal asks its global id",
                  "passed " + ids(seen_r) + ", want [" + std::to_string(want) + "], " + (r ? r : "taken"));
        } else {
            check(seen_r.empty() && same_text(r, "unknown body form"), ln + " refusal asks its global id", "passed " + ids(seen_r) + ", " + (r ? r : "taken"));
        }
        g_seen.clear();
        const int64_t w = qwen4_qsa_tok_body_wit_words(ok, l);
        const std::vector<int> seen_w = g_seen;
        // the size itself is checked by test-qwen4-qsa-tok-body-limits: here a shape that is taken has more words than the header
        check(seen_w == (want >= 0 ? std::vector<int>{ want } : std::vector<int>{}) && (want >= 0 ? w > QWEN4_QSA_TOK_BODY_WIT_HEAD : w == -1),
              ln + " witness words ask its global id", "passed " + ids(seen_w) + ", " + std::to_string(w) + " words");
    }

    // the limits of each Y / body form are those of its global id, on shapes at and past the limits of the forms
    {
        std::vector<qwen4_qsa_tok_f_shape> shapes;
        const auto add = [&](auto edit) {
            qwen4_qsa_tok_f_shape s = ok;
            edit(s);
            shapes.push_back(s);
        };
        add([](qwen4_qsa_tok_f_shape &) {});
        add([](qwen4_qsa_tok_f_shape & s) { s.q8 = false; s.row_bytes = 512; s.cell_bytes = 1024; });
        add([](qwen4_qsa_tok_f_shape & s) { s.n_tok = 256; });
        add([](qwen4_qsa_tok_f_shape & s) { s.n_tok = 257; });
        add([](qwen4_qsa_tok_f_shape & s) { s.n_tok = (int64_t(1) << 24) + 1; });
        add([](qwen4_qsa_tok_f_shape & s) { s.n_tok = 65536; });
        add([](qwen4_qsa_tok_f_shape & s) { s.n_pack = 15; });
        add([](qwen4_qsa_tok_f_shape & s) { s.n_pack = 2320; });
        add([](qwen4_qsa_tok_f_shape & s) { s.n_kv = 0; });
        add([](qwen4_qsa_tok_f_shape & s) { s.n_kv = 4103; });
        for (const char * name : { "Yp1", "Yb2", "SW4", "w2qBm", "pwBm" }) {
            const form_row & row = row_of(name);
            int n_diff = 0;
            for (const qwen4_qsa_tok_f_shape & s : shapes) {
                const char * r = row.fam == FAM_Y ? qwen4_qsa_tok_fy_refusal(s, row.local) : qwen4_qsa_tok_body_refusal(s, row.local);
                n_diff += !same_text(r, qwen4_qsa_tok_f_refusal(s, row.global));
            }
            check(n_diff == 0, std::string("limits of ") + name + " are those of its global id",
                  std::to_string(n_diff) + " of " + std::to_string(shapes.size()) + " shapes differ");
        }
    }

    // gf4n: the plane bytes of qwen4-qsa-tok-d0.h are the workspace of its global id; the window cap is the limit of that id only
    {
        const int gf = row_of("gf4n").global;
        bool same = true;
        std::string d;
        for (const int64_t n_kv : { 1, 15, 16, 17, 4096, 4102 }) {
            qwen4_qsa_tok_f_shape s = ok;
            s.n_kv = n_kv;
            const int64_t planes = qwen4_qsa_tok_gf_blocks(n_kv) * 2 * 2 * 1024 * 2; // K and V, 2 KV heads, 1024 halves per block
            const int64_t ws = qwen4_qsa_tok_f_ws_bytes(s, gf);
            if (planes != ws) {
                same = false;
                d += " n_kv " + std::to_string(n_kv) + ": planes " + std::to_string(planes) + ", ws " + std::to_string(ws);
            }
        }
        check(same, "gf4n plane bytes are the workspace of its global id", d);
        qwen4_qsa_tok_f_shape s = ok;
        s.n_kv = QWEN4_QSA_TOK_F_GF_MAX_KV + 1;
        std::string refused;
        bool only_gf = true;
        for (int g = 0; g < N_FORMS; ++g) {
            const bool r = qwen4_qsa_tok_f_refusal(s, g) != nullptr;
            refused += r ? " " + std::to_string(g) : "";
            only_gf = only_gf && r == (g == gf);
        }
        check(only_gf, "gf4n window cap is the limit of its global id only", "refused at 4103 cells:" + refused);
    }

    // the table of the op (qwen4-qsa-tok-ws.h): the same rows in both directions, no form for a (family, local id) outside the rows and
    // for an op param outside the global ids
    {
        const auto ws_family = [](form_family fam) {
            switch (fam) {
                case FAM_F:    return (int) QWEN4_QSA_TOK_FAMILY_FS;
                case FAM_Y:    return (int) QWEN4_QSA_TOK_FAMILY_Y;
                case FAM_BODY: return (int) QWEN4_QSA_TOK_FAMILY_BODY;
                case FAM_GF:   return (int) QWEN4_QSA_TOK_FAMILY_GF;
            }
            return -1;
        };
        for (const form_row & r : TABLE) {
            const qwen4_qsa_tok_form_local & e = QWEN4_QSA_TOK_FORM_LOCAL[r.global];
            check(e.family == ws_family(r.fam) && e.local == r.local, std::string("ws table row ") + r.name,
                  "family " + std::to_string(e.family) + " local " + std::to_string(e.local));
            const int g = qwen4_qsa_tok_form_global(ws_family(r.fam), r.local);
            check(g == r.global, std::string("ws global of ") + r.name, "got " + std::to_string(g));
        }
        for (const form_family fam : { FAM_F, FAM_Y, FAM_BODY, FAM_GF }) {
            for (const int l : { INT_MIN, -1, 0, 1, 2, 3, 7, 8, INT_MAX }) {
                if (global_of(fam, l) >= 0) {
                    continue;
                }
                const int g = qwen4_qsa_tok_form_global(ws_family(fam), l);
                check(g == QWEN4_QSA_TOK_FORM_N, "ws no form of family " + std::to_string(ws_family(fam)) + " local " + std::to_string(l),
                      "got " + std::to_string(g));
            }
        }
        for (const int fam : { -1, 4, INT_MAX }) {
            const int g = qwen4_qsa_tok_form_global(fam, 0);
            check(g == QWEN4_QSA_TOK_FORM_N, "ws no form of family " + std::to_string(fam) + " local 0", "got " + std::to_string(g));
        }
        for (const int v : { INT_MIN, -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, INT_MAX }) {
            const int g = qwen4_qsa_tok_form_from_param(v);
            const int want = v >= 0 && v < N_FORMS ? v : (int) QWEN4_QSA_TOK_FORM_N;
            check(g == want, "ws param " + std::to_string(v), "got " + std::to_string(g));
        }
    }

    printf("test-qwen4-qsa-tok-form-ids: %d checks, %d failed\n", n_pass + n_fail, n_fail);
    return n_fail == 0 ? 0 : 1;
}
