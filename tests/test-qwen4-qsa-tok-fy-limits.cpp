// The limits of the Y forms of the per-token attention F (ggml-cuda/qwen4-qsa-tok-fy-limits.h), on the CPU: the same function as the
// launcher of the HIP forms uses, without a GPU.
//   - the Q8_0 and F16 layouts of Qwen4 are taken by every Y form at the largest shape (256 tokens, lists of 2304, 2^31 - 1 cells);
//   - the Y form ids 0, 1 and 2 are the form ids YP1, YB2 and SW4 of F; Y form ids other than 0, 1 and 2 are refused, also the form
//     ids of F 3 and 4 given as Y form ids;
//   - the S buffer of every Y form at the largest shape, and -1 (never a size) for a shape or an id the forms refuse;
//   - every limit of qwen4_qsa_tok_fy_refusal at the limit (taken) and just past it (refused for its reason), for every form;
//   - the limits of every form of F (qwen4_qsa_tok_f_refusal) come first: one case of each kind of them is refused with its reason;
//   - the S buffer size of a shape, and the integer bounds of the kernels at the largest shape taken: the S buffer offset, the byte
//     offset of a K / V load, the list index of a step, the grid;
//   - the witness of the test-only witness instances: its size, the records of every key slot cover the words after the header once,
//     the identity words of the kernels differ.
#include "ggml-cuda/qwen4-qsa-tok-fy-limits.h"

#include <cstdio>
#include <cstring>
#include <functional>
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

// r contains the text want (a refusal for that reason), or both are null (taken)
static bool same(const char * r, const char * want) {
    return want == nullptr ? r == nullptr : r != nullptr && strstr(r, want) != nullptr;
}

int main() {
    const int64_t IM = INT_MAX;
    // the largest Qwen4 shape the Y forms take: 16 heads on 2 KV heads of 256 dims, a cell of both KV heads
    qwen4_qsa_tok_f_shape q8 = {};
    q8.n_tok      = 256;
    q8.n_head     = 16;
    q8.n_head_kv  = 2;
    q8.head_dim   = 256;
    q8.q8         = true;
    q8.row_bytes  = 272;
    q8.cell_bytes = 544;
    q8.n_kv       = IM;
    q8.n_pack     = 2304;
    qwen4_qsa_tok_f_shape f16 = q8;
    f16.q8         = false;
    f16.row_bytes  = 512;
    f16.cell_bytes = 1024;
    const int forms[] = { QWEN4_QSA_TOK_FY_YP1, QWEN4_QSA_TOK_FY_YB2, QWEN4_QSA_TOK_FY_SW4 };
    using edit = std::function<void(qwen4_qsa_tok_f_shape &)>;
    const auto with = [](qwen4_qsa_tok_f_shape s, const edit & e) { e(s); return s; };

    // the Y form ids are not the form ids of F: each one is translated, and an id of F is not taken as a Y form id
    {
        const int global[] = { QWEN4_QSA_TOK_FORM_YP1, QWEN4_QSA_TOK_FORM_YB2, QWEN4_QSA_TOK_FORM_SW4 };
        for (int f : forms) {
            char w[128];
            snprintf(w, sizeof(w), "Y form %d is form id %d of F", f, global[f]);
            check(qwen4_qsa_tok_fy_global(f) == global[f], w);
        }
        for (int f : { -1, 3, 4, (int) QWEN4_QSA_TOK_FORM_N, (int) INT_MIN, (int) INT_MAX }) {
            char w[128];
            snprintf(w, sizeof(w), "Y form id %d is no form", f);
            check(qwen4_qsa_tok_fy_global(f) == -1, w);
        }
    }

    for (const auto & base : { q8, f16 }) {
        const char * lay = base.q8 ? "Q8_0" : "F16";
        for (int f : forms) {
            char w[128];
            snprintf(w, sizeof(w), "%s form %d takes the largest shape", lay, f);
            check(qwen4_qsa_tok_fy_refusal(base, f) == nullptr, w, name_of(qwen4_qsa_tok_fy_refusal(base, f)));
        }
        for (int f : { -1, 3, 4, (int) INT_MIN, (int) INT_MAX }) {
            char w[128];
            snprintf(w, sizeof(w), "%s form id %d refused", lay, f);
            check(same(qwen4_qsa_tok_fy_refusal(base, f), "unknown Y form"), w, name_of(qwen4_qsa_tok_fy_refusal(base, f)));
        }
        // the S buffer: 128 f32 per (token, KV head, step) for a shape a form takes, -1 for a shape or an id it refuses
        for (int f : forms) {
            char w[128];
            snprintf(w, sizeof(w), "%s form %d S buffer of the largest shape", lay, f);
            check(qwen4_qsa_tok_fy_sbuf_floats(base, f) == base.n_tok*base.n_head_kv*(base.n_pack/16)*QWEN4_QSA_TOK_FY_SL, w);
            snprintf(w, sizeof(w), "%s form %d no S buffer for n_tok 257", lay, f);
            check(qwen4_qsa_tok_fy_sbuf_floats(with(base, [](qwen4_qsa_tok_f_shape & s) { s.n_tok = 257; }), f) == -1, w);
        }
        check(qwen4_qsa_tok_fy_sbuf_floats(base, 3) == -1, base.q8 ? "Q8_0 no S buffer for form id 3" : "F16 no S buffer for form id 3");

        // every limit of the Y forms: the shape at the limit is taken, just past it refused for the named reason
        struct row {
            const char * name;
            edit at, past;
            const char * reason;
        };
        const std::vector<row> rows = {
            { "n_tok 256 / 257", [](qwen4_qsa_tok_f_shape & s) { s.n_tok = 256; }, [](qwen4_qsa_tok_f_shape & s) { s.n_tok = 257; }, "n_tok > 256" },
            { "n_tok 0 / -1", [](qwen4_qsa_tok_f_shape & s) { s.n_tok = 0; }, [](qwen4_qsa_tok_f_shape & s) { s.n_tok = -1; }, "a negative extent" },
            { "n_pack 16 / 0", [](qwen4_qsa_tok_f_shape & s) { s.n_pack = 16; }, [](qwen4_qsa_tok_f_shape & s) { s.n_pack = 0; }, "positive multiple of 16" },
            { "n_pack 16 / 15", [](qwen4_qsa_tok_f_shape & s) { s.n_pack = 16; }, [](qwen4_qsa_tok_f_shape & s) { s.n_pack = 15; }, "positive multiple of 16" },
            { "n_pack 32 / 17", [](qwen4_qsa_tok_f_shape & s) { s.n_pack = 32; }, [](qwen4_qsa_tok_f_shape & s) { s.n_pack = 17; }, "positive multiple of 16" },
            { "n_pack 2304 / 2320", [](qwen4_qsa_tok_f_shape & s) { s.n_pack = 2304; }, [](qwen4_qsa_tok_f_shape & s) { s.n_pack = 2320; }, "n_pack > 2304" },
            { "n_pack 2304 / 2305", [](qwen4_qsa_tok_f_shape & s) { s.n_pack = 2304; }, [](qwen4_qsa_tok_f_shape & s) { s.n_pack = 2305; }, "positive multiple of 16" },
            { "n_kv 1 / 0", [](qwen4_qsa_tok_f_shape & s) { s.n_kv = 1; }, [](qwen4_qsa_tok_f_shape & s) { s.n_kv = 0; }, "n_kv < 1" },
            { "n_kv INT_MAX / + 1", [](qwen4_qsa_tok_f_shape & s) { s.n_kv = INT_MAX; }, [](qwen4_qsa_tok_f_shape & s) { s.n_kv = int64_t(INT_MAX) + 1; }, "past INT_MAX" },
        };
        for (const auto & r : rows) {
            for (int f : forms) {
                const char * at   = qwen4_qsa_tok_fy_refusal(with(base, r.at), f);
                const char * past = qwen4_qsa_tok_fy_refusal(with(base, r.past), f);
                char w[160];
                char d[256];
                snprintf(w, sizeof(w), "%s form %d %s", lay, f, r.name);
                snprintf(d, sizeof(d), "at: %s; past: %s", name_of(at), name_of(past));
                check(at == nullptr && same(past, r.reason), w, d);
            }
        }

        // the limits of every form of F come first (qwen4_qsa_tok_f_refusal): one case of each kind
        const std::vector<row> fr = {
            { "head_dim 128", nullptr, [](qwen4_qsa_tok_f_shape & s) { s.head_dim = 128; }, "head_dim != 256" },
            { "32 heads", nullptr, [](qwen4_qsa_tok_f_shape & s) { s.n_head = 32; }, "n_head != 16" },
            { "4 KV heads", nullptr, [](qwen4_qsa_tok_f_shape & s) { s.n_head_kv = 4; }, "n_head != 16 or n_head_kv != 2" },
            { "row bytes + 4", nullptr, [](qwen4_qsa_tok_f_shape & s) { s.row_bytes += 4; }, "row bytes of a head" },
            { "cell bytes 2 rows - 16", nullptr, [](qwen4_qsa_tok_f_shape & s) { s.cell_bytes = 2*s.row_bytes - 16; }, "cell bytes < n_head_kv" },
            { "cell bytes past INT_MAX", nullptr, [](qwen4_qsa_tok_f_shape & s) { s.cell_bytes = int64_t(INT_MAX) + 1; }, "past INT_MAX" },
            { "n_head_kv < 0", nullptr, [](qwen4_qsa_tok_f_shape & s) { s.n_head_kv = -1; }, "a negative extent" },
        };
        for (const auto & r : fr) {
            for (int f : forms) {
                const char * past = qwen4_qsa_tok_fy_refusal(with(base, r.past), f);
                char w[160];
                snprintf(w, sizeof(w), "%s form %d %s refused", lay, f, r.name);
                check(same(past, r.reason), w, name_of(past));
            }
        }
        {
            // the cell alignment of the loads: 4 bytes (Q8_0 words), 16 bytes (F16 rows)
            const char * r = qwen4_qsa_tok_fy_refusal(with(base, [](qwen4_qsa_tok_f_shape & s) { s.cell_bytes += s.q8 ? 2 : 8; }), QWEN4_QSA_TOK_FY_YP1);
            check(same(r, "not a multiple of"), base.q8 ? "Q8_0 cell bytes 546 refused" : "F16 cell bytes 1032 refused", name_of(r));
            const char * a = qwen4_qsa_tok_fy_refusal(with(base, [](qwen4_qsa_tok_f_shape & s) { s.cell_bytes += s.q8 ? 4 : 16; }), QWEN4_QSA_TOK_FY_YP1);
            check(a == nullptr, base.q8 ? "Q8_0 cell bytes 548 taken" : "F16 cell bytes 1040 taken", name_of(a));
        }

        // the integer bounds of the kernels at the largest shape taken (every product in uint64: no wrap below 2^64)
        {
            const qwen4_qsa_tok_f_shape s = with(base, [](qwen4_qsa_tok_f_shape & x) { x.cell_bytes = INT_MAX - (x.q8 ? 3 : 15); });
            check(qwen4_qsa_tok_fy_refusal(s, QWEN4_QSA_TOK_FY_SW4) == nullptr, base.q8 ? "Q8_0 largest cell bytes taken" : "F16 largest cell bytes taken",
                name_of(qwen4_qsa_tok_fy_refusal(s, QWEN4_QSA_TOK_FY_SW4)));
            const uint64_t nsp = uint64_t(s.n_pack/16);
            // the S buffer: [n_tok][n_head_kv][n_pack / 16][128] f32; the last float read or written is inside it
            const uint64_t sb_last = ((uint64_t(s.n_tok - 1)*s.n_head_kv + (s.n_head_kv - 1))*nsp + (nsp - 1))*QWEN4_QSA_TOK_FY_SL + 127;
            const int64_t sbf = qwen4_qsa_tok_fy_sbuf_floats(s, QWEN4_QSA_TOK_FY_SW4);
            check(sbf >= 0 && uint64_t(sbf) == uint64_t(s.n_tok)*s.n_head_kv*nsp*128 && sb_last < uint64_t(sbf), "S buffer floats and its last element");
            check(sbf >= 0 && sbf <= INT_MAX, "S buffer of the largest shape has fewer than 2^31 floats");
            // a K / V load: cell r < n_kv, KV head h < n_head_kv, up to row_bytes bytes of the head; its last byte inside n_kv cells
            const uint64_t kv_last = uint64_t(s.n_kv - 1)*uint64_t(s.cell_bytes) + uint64_t(s.n_head_kv - 1)*uint64_t(s.row_bytes) + uint64_t(s.row_bytes) - 1;
            check(kv_last < uint64_t(s.n_kv)*uint64_t(s.cell_bytes) && kv_last < (uint64_t(1) << 62), "last K / V byte read inside n_kv cells");
            // the list index of a step (int): 16 * step + 31 < 2^31 for steps below n_pack / 16, and the clamp n_pack - 1 >= 0
            check(16*(nsp - 1) + 31 < uint64_t(INT_MAX) && s.n_pack - 1 >= 0, "list index of a step fits an int");
            // grid: (n_head_kv, n_tok, chunks of 8 steps) for the S kernel, (n_head_kv, n_tok, <= 4) for the PV kernels
            const uint64_t nch = (nsp + 7)/8;
            check(s.n_tok <= 65535 && nch <= 65535 && s.n_head_kv <= 65535, "grid of the largest shape");
        }
    }

    // the witness (test only): 4 header words, then 2 words per K record (t, h, j, lh) and per V record (t, h, p, j), each word once
    {
        const qwen4_qsa_tok_f_shape s = with(q8, [](qwen4_qsa_tok_f_shape & x) { x.n_tok = 3; x.n_pack = 32; });
        const int64_t nw = qwen4_qsa_tok_fy_wit_words(s);
        check(nw == QWEN4_QSA_TOK_FY_WIT_HDR + 3*2*32*(2*2 + QWEN4_QSA_TOK_FY_N_SLAB*2), "witness words of 3 tokens, n_pack 32");
        std::vector<int> cover(nw > 0 ? nw : 0, 0);
        bool inside = nw > 0;
        const auto mark = [&](int64_t i) {
            inside = inside && i >= QWEN4_QSA_TOK_FY_WIT_HDR && i + 1 < nw;
            if (i >= 0 && i + 1 < nw) {
                cover[i]++;
                cover[i + 1]++;
            }
        };
        for (int t = 0; t < 3; ++t) {
            for (int h = 0; h < 2; ++h) {
                for (int j = 0; j < 32; ++j) {
                    for (int lh = 0; lh < 2; ++lh) {
                        mark(qwen4_qsa_tok_fy_wit_k(2, 32, t, h, j, lh));
                    }
                    for (int p = 0; p < QWEN4_QSA_TOK_FY_N_SLAB; ++p) {
                        mark(qwen4_qsa_tok_fy_wit_v(3, 2, 32, t, h, p, j));
                    }
                }
            }
        }
        int bad = 0;
        for (int64_t i = 0; i < (int64_t) cover.size(); ++i) {
            bad += cover[i] != (i < QWEN4_QSA_TOK_FY_WIT_HDR ? 0 : 1);
        }
        check(inside && bad == 0, "witness records cover each word after the header once");
        const int64_t nl = qwen4_qsa_tok_fy_wit_words(q8);
        check(nl == QWEN4_QSA_TOK_FY_WIT_HDR + int64_t(256)*2*2304*20 && nl <= INT_MAX, "witness words of the largest shape below 2^31");
        const int32_t ids[] = {
            qwen4_qsa_tok_fy_wit_id(QWEN4_QSA_TOK_FY_WIT_S, true), qwen4_qsa_tok_fy_wit_id(QWEN4_QSA_TOK_FORM_YP1, true),
            qwen4_qsa_tok_fy_wit_id(QWEN4_QSA_TOK_FORM_YB2, true), qwen4_qsa_tok_fy_wit_id(QWEN4_QSA_TOK_FORM_SW4, true),
            qwen4_qsa_tok_fy_wit_id(QWEN4_QSA_TOK_FY_WIT_S, false), qwen4_qsa_tok_fy_wit_id(QWEN4_QSA_TOK_FORM_YP1, false),
            qwen4_qsa_tok_fy_wit_id(QWEN4_QSA_TOK_FORM_YB2, false), qwen4_qsa_tok_fy_wit_id(QWEN4_QSA_TOK_FORM_SW4, false),
        };
        int same_ids = 0;
        for (int a = 0; a < 8; ++a) {
            same_ids += ids[a] == 0;
            for (int b = a + 1; b < 8; ++b) {
                same_ids += ids[a] == ids[b];
            }
        }
        check(same_ids == 0, "the 8 identity words of the kernels are distinct and not 0");
    }

    printf("test-qwen4-qsa-tok-fy-limits: %s (%d passed, %d failed)\n", n_fail == 0 && n_pass > 0 ? "OK" : "FAIL", n_pass, n_fail);
    return n_fail == 0 && n_pass > 0 ? 0 : 1;
}
