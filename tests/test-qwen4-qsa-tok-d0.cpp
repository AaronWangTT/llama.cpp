// The limits of the d0 parts of the per-token attention F (ggml-cuda/qwen4-qsa-tok-d0.h), on the CPU: the same functions as the
// launchers of the HIP kernels use, without a GPU.
//   - the dz list: every limit of qwen4_qsa_tok_dz_refusal at the limit (taken) and just past it (refused with its reason); for the
//     taken shapes of a grid around the limits, the indexes the kernel writes and reads stay in the int range and in the row of n_pack;
//     the int64 helpers of its token index and fill start at n_tok and n_w up to INT_MAX;
//   - gf4n (form QWEN4_QSA_TOK_FORM_GF of qwen4_qsa_tok_f_refusal): the window cap of 4102 cells (taken at 4102, refused at 4103),
//     K / V only Q8_0, the address limits of F; the blocks of its f16 planes and that they fill qwen4_qsa_tok_f_ws_bytes exactly (2 KiB
//     per cell, the cells rounded up to 16); its grid and the int64 token of a warp at n_tok up to INT_MAX.
#include "ggml-cuda/qwen4-qsa-tok-d0.h"

#include <cstdint>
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

static bool has(const char * r, const char * part) {
    return r != nullptr && strstr(r, part) != nullptr;
}

int main() {
    const int64_t IM = INT_MAX;
    // the dz list: { n_tok, n_kv, n_pool, kpool, n_tail, n_top, n_pack }
    {
        struct row {
            const char * name;
            const char * reason; // past the limit
            qwen4_qsa_tok_shape at, past;
        };
        const char * neg = "a negative extent";
        const char * big = "past INT_MAX";
        const std::vector<row> rows = {
            { "n_tok < 0",    neg, { 0, 4096, 1024, 4, 3, 512, 2304 }, { -1, 4096, 1024, 4, 3, 512, 2304 } },
            { "n_kv < 0",     neg, { 8, 1, 1024, 4, 3, 512, 2304 }, { 8, -1, 1024, 4, 3, 512, 2304 } },
            { "n_pool < 0",   neg, { 8, 4096, 0, 4, 3, 512, 2304 }, { 8, 4096, -1, 4, 3, 512, 2304 } },
            { "kpool < 0",    neg, { 8, 4096, 1024, 1, 3, 512, 2304 }, { 8, 4096, 1024, -1, 3, 512, 2304 } },
            { "n_tail < 0",   neg, { 8, 4096, 1024, 4, 0, 512, 2304 }, { 8, 4096, 1024, 4, -1, 512, 2304 } },
            { "n_top < 0",    neg, { 8, 4096, 1024, 4, 3, 1, 2304 }, { 8, 4096, 1024, 4, 3, -1, 2304 } },
            { "n_pack < 0",   neg, { 8, 4096, 1024, 1, 0, 1, 1 }, { 8, 4096, 1024, 1, 0, 1, -1 } },
            { "n_tok int",    big, { IM, 4096, 1024, 4, 3, 512, 2304 }, { IM + 1, 4096, 1024, 4, 3, 512, 2304 } },
            { "n_kv int",     big, { 8, IM, 1024, 4, 3, 512, 2304 }, { 8, IM + 1, 1024, 4, 3, 512, 2304 } },
            { "n_pool int",   big, { 8, 4096, IM, 4, 3, 512, 2304 }, { 8, 4096, IM + 1, 4, 3, 512, 2304 } },
            { "n_top int",    big, { 8, 4096, 1024, 1, 0, IM, IM }, { 8, 4096, 1024, 1, 0, IM + 1, IM } },
            { "n_pack int",   big, { 8, 4096, 1024, 4, 3, 512, IM }, { 8, 4096, 1024, 4, 3, 512, IM + 1 } },
            { "kpool 1",      "kpool out of [1, 4]", { 8, 4096, 1024, 1, 3, 512, 2304 }, { 8, 4096, 1024, 0, 3, 512, 2304 } },
            { "kpool 4",      "kpool out of [1, 4]", { 8, 4096, 1024, 4, 3, 512, 2304 }, { 8, 4096, 1024, 5, 3, 512, 2304 } },
            { "kpool int",    "kpool out of [1, 4]", { 8, 4096, 1024, 4, 3, 512, 2304 }, { 8, 4096, 1024, IM + 1, 3, 512, 2304 } },
            { "n_tail 32",    "n_tail > 32", { 8, 4096, 1024, 4, 32, 512, 2304 }, { 8, 4096, 1024, 4, 33, 512, 2304 } },
            { "n_tail int",   "n_tail > 32", { 8, 4096, 1024, 4, 32, 512, 2304 }, { 8, 4096, 1024, 4, IM + 1, 512, 2304 } },
            { "n_top 1",      "n_top < 1", { 8, 4096, 1024, 4, 3, 1, 2304 }, { 8, 4096, 1024, 4, 3, 0, 2304 } },
            { "n_kv 1",       "n_kv < 1", { 8, 1, 1024, 4, 3, 512, 2304 }, { 8, 0, 1024, 4, 3, 512, 2304 } },
            { "capacity",     "list capacity", { 8, 4096, 1024, 4, 3, 512, 2051 }, { 8, 4096, 1024, 4, 3, 512, 2050 } },
            { "capacity int", "list capacity", { 8, 4096, 1024, 4, 32, (IM - 32) / 4, IM }, { 8, 4096, 1024, 4, 32, (IM - 32) / 4 + 1, IM } },
        };
        for (const row & r : rows) {
            const char * at   = qwen4_qsa_tok_dz_refusal(r.at);
            const char * past = qwen4_qsa_tok_dz_refusal(r.past);
            char d[256];
            snprintf(d, sizeof(d), "at: %s; past: %s", name_of(at), name_of(past));
            char w[96];
            snprintf(w, sizeof(w), "dz %s", r.name);
            check(at == nullptr && has(past, r.reason), w, d);
        }
        check(qwen4_qsa_tok_dz_refusal({ 1024, 4096, 1024, 4, 3, 512, 2304 }) == nullptr, "dz production shape (T 1024, kpool 4, n_tail 3, n_top 512, n_pack 2304) taken");

        // the kernel's indexes for every taken shape of a grid around the limits: a list is at most kpool*n_top + n_tail entries, the
        // last pool id it reads is below n_pool <= INT_MAX, a row starts at t*n_pack in int64
        int n_taken = 0, n_bad = 0;
        for (int64_t n_tok : { (int64_t) 0, (int64_t) 1, IM }) {
            for (int64_t n_pool : { (int64_t) 0, (int64_t) 1, IM }) {
                for (int64_t kpool : { 0, 1, 3, 4, 5 }) {
                    for (int64_t n_tail : { 0, 1, 31, 32, 33 }) {
                        for (int64_t n_top : { (int64_t) 0, (int64_t) 1, (int64_t) 512, IM / 4, IM }) {
                            for (int64_t n_pack : { (int64_t) 0, (int64_t) 2051, IM - 1, IM }) {
                                const qwen4_qsa_tok_shape s = { n_tok, 4096, n_pool, kpool, n_tail, n_top, n_pack };
                                if (qwen4_qsa_tok_dz_refusal(s) != nullptr) {
                                    continue;
                                }
                                ++n_taken;
                                const int64_t last_entry = kpool*n_top + n_tail - 1;
                                const int64_t last_row   = (n_tok - 1)*n_pack + n_pack - 1;
                                n_bad += !(last_entry < n_pack && last_entry <= IM && kpool >= 1 && kpool <= 4 && n_tail <= 32 &&
                                           n_pool <= IM && n_top <= IM && n_pack <= IM && n_tok <= IM && last_row < INT64_MAX / 2);
                            }
                        }
                    }
                }
            }
        }
        char d[96];
        snprintf(d, sizeof(d), "%d of %d taken shapes out of bounds", n_bad, n_taken);
        check(n_bad == 0 && n_taken > 0, "dz taken shapes: list inside n_pack, extents in int", d);
    }

    // the index helpers of the dz kernel at their bounds, pure host arithmetic (the same functions as the kernel)
    {
        const int64_t TPB = QWEN4_QSA_TOK_DZ_TPB;
        int n_chk = 0, n_bad = 0, n_wrap = 0;
        for (int64_t n_tok : { (int64_t) 1, (int64_t) 8, (int64_t) 9, IM - 7, IM - 1, IM }) {
            const int64_t n_blk = (n_tok + TPB - 1) / TPB;
            int n_in = 0;
            // the first and the last block (one block: it is both)
            const std::vector<int64_t> blks = n_blk == 1 ? std::vector<int64_t>{ 0 } : std::vector<int64_t>{ 0, n_blk - 1 };
            for (int64_t blk : blks) {
                for (int64_t y = 0; y < TPB; ++y) {
                    const int64_t t = qwen4_qsa_tok_dz_token((unsigned int) blk, (unsigned int) y);
                    ++n_chk;
                    n_bad += t != blk*TPB + y || t < 0;
                    n_in  += blk == n_blk - 1 && t < n_tok;
                    n_bad += t > IM; // the last warp is n_blk*8 - 1 <= INT_MAX for n_tok <= INT_MAX
                }
            }
            // the warps of the last block below n_tok are exactly the tokens left after the full blocks
            n_bad += n_in != n_tok - (n_blk - 1)*TPB;
        }
        char d[128];
        snprintf(d, sizeof(d), "%d of %d warps wrong", n_bad, n_chk);
        check(n_bad == 0 && n_chk > 0, "dz token index: exact, in [0, INT_MAX], the last block covers the rest (n_tok up to INT_MAX)", d);
        n_chk = 0, n_bad = 0;
        for (int64_t n_w : { (int64_t) 0, (int64_t) 1, IM - 31, IM - 1, IM }) {
            for (int lane = 0; lane < 32; ++lane) {
                const int64_t j = qwen4_qsa_tok_dz_fill_start((int) n_w, lane);
                ++n_chk;
                n_bad  += j != n_w + lane;
                n_wrap += (int64_t) (int32_t) ((uint32_t) n_w + (uint32_t) lane) != n_w + lane;
            }
        }
        snprintf(d, sizeof(d), "%d of %d wrong", n_bad, n_chk);
        check(n_bad == 0 && n_chk > 0, "dz fill start in int64: n_w + lane exact up to n_w = INT_MAX", d);
        snprintf(d, sizeof(d), "%d lanes", n_wrap);
        check(n_wrap > 0, "dz fill start: a 32-bit sum would wrap at n_w near INT_MAX (the case the helper covers)", d);
    }

    // gf4n
    {
        using fs = qwen4_qsa_tok_f_shape;
        const auto gf_refusal = [](const fs & s) { return qwen4_qsa_tok_f_refusal(s, QWEN4_QSA_TOK_FORM_GF); };
        const fs q8 = { 1024, 16, 2, 256, true, 272, 544, 4096, 2304 };
        const auto with = [](fs s, auto f) { f(s); return s; };
        check(gf_refusal(q8) == nullptr, "gf4n production shape (Q8_0, T 1024, window 4096) taken");
        check(gf_refusal(with(q8, [](fs & s) { s.n_kv = 4102; })) == nullptr, "gf4n window 4102 taken");
        const char * r = gf_refusal(with(q8, [](fs & s) { s.n_kv = 4103; }));
        check(has(r, "n_kv > 4102"), "gf4n window 4103 refused", name_of(r));
        r = gf_refusal(with(q8, [](fs & s) { s.n_kv = IM; }));
        check(has(r, "n_kv > 4102"), "gf4n window INT_MAX refused", name_of(r));
        check(gf_refusal(with(q8, [](fs & s) { s.n_kv = 0; })) == nullptr, "gf4n window 0 taken (no entry is a cell)");
        r = gf_refusal(with(q8, [](fs & s) { s.q8 = false; s.row_bytes = 512; s.cell_bytes = 1024; }));
        check(has(r, "not Q8_0"), "gf4n F16 K / V refused", name_of(r));
        // the address limits of F come first, with their own reasons
        r = gf_refusal(with(q8, [](fs & s) { s.n_kv = IM + 1; }));
        check(has(r, "past INT_MAX"), "gf4n window past INT_MAX refused by the F limits", name_of(r));
        r = gf_refusal(with(q8, [](fs & s) { s.n_kv = -1; }));
        check(has(r, "a negative extent"), "gf4n negative window refused by the F limits", name_of(r));
        r = gf_refusal(with(q8, [](fs & s) { s.head_dim = 128; }));
        check(has(r, "head_dim != 256"), "gf4n head_dim 128 refused by the F limits", name_of(r));
        r = gf_refusal(with(q8, [](fs & s) { s.cell_bytes = 542; }));
        check(has(r, "cell bytes < n_head_kv * row bytes"), "gf4n cell bytes 542 refused by the F limits", name_of(r));
        r = gf_refusal(with(q8, [](fs & s) { s.cell_bytes = 546; }));
        check(has(r, "not a multiple of 4"), "gf4n cell bytes 546 refused by the F limits", name_of(r));
        // Om's limits, not Form S's: more than 65535 tokens are taken
        check(gf_refusal(with(q8, [](fs & s) { s.n_tok = 65536; })) == nullptr, "gf4n n_tok 65536 taken");

        // the planes: K and V, 2 KV heads, 256 halves per head and cell, the cells rounded up to 16; the blocks the kernels address fill the
        // workspace bytes of the form exactly
        struct ws { int64_t n_kv; int64_t blocks; size_t bytes; };
        const ws w[] = {
            { 0, 0, 0 }, { 1, 4, 32768 }, { 16, 4, 32768 }, { 17, 8, 65536 }, { 4096, 1024, 8388608 }, { 4102, 1028, 8421376 },
        };
        for (const ws & x : w) {
            char d[128];
            const int64_t ws = qwen4_qsa_tok_f_ws_bytes(with(q8, [&](fs & s) { s.n_kv = x.n_kv; }), QWEN4_QSA_TOK_FORM_GF);
            snprintf(d, sizeof(d), "n_kv %lld: blocks %lld bytes %lld", (long long) x.n_kv, (long long) qwen4_qsa_tok_gf_blocks(x.n_kv), (long long) ws);
            check(qwen4_qsa_tok_gf_blocks(x.n_kv) == x.blocks && ws == (int64_t) x.bytes && ws == 2*2*qwen4_qsa_tok_gf_blocks(x.n_kv)*1024*2 &&
                  x.bytes == (size_t) 2048*((x.n_kv + 15) / 16*16), "gf4n planes", d);
        }

        // the grid: 2 blocks (one per KV head) per group of QWEN4_QSA_TOK_GF_TPB tokens; the first and the last two blocks cover every
        // token below n_tok once per KV head, the token of a warp is exact in int64 and at most INT_MAX
        const int64_t TPB = QWEN4_QSA_TOK_GF_TPB;
        int n_chk = 0, n_bad = 0;
        for (int64_t n_tok : { (int64_t) 1, (int64_t) 7, (int64_t) 8, (int64_t) 9, (int64_t) 21, IM - 8, IM - 7, IM - 1, IM }) {
            const int64_t grid = qwen4_qsa_tok_gf_grid(n_tok);
            n_bad += grid != 2*((n_tok + TPB - 1) / TPB) || grid > IM || grid % 2 != 0;
            int64_t n_in[2] = { 0, 0 };
            const std::vector<int64_t> blks = grid == 2 ? std::vector<int64_t>{ 0, 1 } : std::vector<int64_t>{ 0, 1, grid - 2, grid - 1 };
            for (int64_t b : blks) {
                for (int64_t y = 0; y < TPB; ++y) {
                    const int64_t t = qwen4_qsa_tok_gf_token((unsigned int) b, (unsigned int) y);
                    ++n_chk;
                    n_bad += t != b / 2*TPB + y || t < 0 || t > IM;
                    n_in[b % 2] += t < n_tok;
                }
            }
            const int64_t want = grid == 2 ? n_tok : TPB + n_tok - (grid / 2 - 1)*TPB;
            n_bad += n_in[0] != want || n_in[1] != want;
        }
        char d[96];
        snprintf(d, sizeof(d), "%d of %d warps wrong", n_bad, n_chk);
        check(n_bad == 0 && n_chk > 0, "gf4n grid and token of a warp: every token once per KV head, int64 exact, at most INT_MAX", d);
    }

    printf("test-qwen4-qsa-tok-d0: %s (%d passed, %d failed)\n", n_fail == 0 && n_pass > 0 ? "OK" : "FAIL", n_pass, n_fail);
    return n_fail == 0 && n_pass > 0 ? 0 : 1;
}
