// Fixture for qwen35moe.pfkeep (ggml/src/ggml-cuda/qwen35-pfattn.cuh, pfx QWEN35_PFX_KEEP).
// FLASH_ATTN_EXT with K/V row lists in the shapes of the prompt attention of qwen35moe (head size 256, GQA 8) and of qwen35 (GQA 4, which has no pfkeep kernel), F16 and Q8_0 K/V.
// The fixture runs every case on ROCm0 with the entries on and counts the Q35MOE_PFKEEP_HIT lines: one per op with GQA 8, none with GQA 4.
// It also counts none where qwen35moe.fa8q8 takes the op (Q8_0 K/V with 5 to 8 tokens).
// Before its own cases it runs itself with GGML_KPERF_OFF=qwen35moe.pfkeep (the pfqpre kernel) and with every entry of the FLASH_ATTN_EXT code off by name (FA_REF_OFF of hip-fa-ref.h,
// not GGML_KPERF_OFF=all: the stock kernels), and compares the results bit for bit with both. That reference run checks before it loads a backend that each FA entry is off:
// if one is on, the setup is invalid (exit 2) before any check of the fixture. Exit: 0 all checks passed, 1 a check failed, 2 the setup is invalid.
// "ABS_LIBDIR --preflight" runs only that check, in the process itself, without a backend (exit 0 or 2).
// The CPU backend checks that the values are sane on the small cases.
// The first run has qwen35moe.pfslice off, so that the ops of 512 and more tokens take the pfkeep kernel and not the kernel inside it (q35moe-hip-pfslice has that one); it counts no Q35MOE_PFSLICE_HIT line.
// Cases: 5 to 1024 tokens (batches of 9 to 63 tokens, last tiles with fewer queries than the tile), 1 and 2 sequences, 1 and 2 KV heads, Q scaled by 2 and by 16.
// Lists of 4096 to 104960 rows with padding and the cells of a sequence in a shuffled order.
// Few tiles on a long list: the blocks split the list inside a tile, so the copies of the kernel for a part of a tile run, which keep no fragment.
// The two reference runs write 171 MB each to TMPDIR (default /tmp); the files are unlinked as soon as they are open.
//   q35moe-hip-pfkeep ABS_LIBDIR [--preflight]
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-kperf.h"

#include "hip-fa-ref.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <unistd.h>
#include <vector>

constexpr int64_t HS = 256;

static void check(bool ok, const char * what) {
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", what); std::exit(1); }
}

static int g_keep   = 0; // Q35MOE_PFKEEP_HIT lines
static int g_slice  = 0; // Q35MOE_PFSLICE_HIT lines
static int g_qpre   = 0; // *_PFQPRE_HIT lines
static int g_unused = 0; // "is not used" lines (occupancy of a kernel not the one of the stock kernel)

static void log_callback(ggml_log_level level, const char * text, void *) {
    if (std::strstr(text, "_PFKEEP_HIT")) {
        g_keep++;
        return;
    }
    if (std::strstr(text, "_PFQPRE_HIT")) {
        g_qpre++;
        return;
    }
    if (std::strstr(text, "_PFSLICE_HIT")) {
        g_slice++;
        return;
    }
    g_unused += std::strstr(text, "is not used") != nullptr;
    if (level != GGML_LOG_LEVEL_DEBUG && level != GGML_LOG_LEVEL_INFO) {
        std::fputs(text, stderr);
    }
}

struct fa_case {
    int64_t   gqa;    // query heads per KV head
    int64_t   n_kv;   // length of the row list of a sequence
    int64_t   n_used; // cells of the sequence, the rest of the list is padding
    int64_t   n_tok;
    int64_t   nh;     // KV heads
    int64_t   n_seq;
    ggml_type type;   // K and V
    float     q_amp;  // Q values in [-q_amp, q_amp]
};

// qwen35moe.fa8q8 takes Q8_0 K/V with up to 8 tokens
static bool is_fa8q8(const fa_case & fc) {
    return fc.gqa == 8 && fc.type == GGML_TYPE_Q8_0 && fc.n_tok <= 8;
}

static int want_qpre(const fa_case & fc) {
    return is_fa8q8(fc) ? 0 : 1;
}

static int want_keep(const fa_case & fc) {
    return fc.gqa == 8 && !is_fa8q8(fc) ? 1 : 0;
}

// random K/V of a type: F16 values in [-1, 1], or Q8_0 blocks with a scale in [0.005, 0.02] and int8 values in [-128, 127]
static void set_kv(ggml_tensor * t, std::mt19937 & gen) {
    if (t->type == GGML_TYPE_F16) {
        std::uniform_real_distribution<float> dis(-1.0f, 1.0f);
        std::vector<ggml_fp16_t> h(ggml_nelements(t));
        for (ggml_fp16_t & x : h) {
            x = ggml_fp32_to_fp16(dis(gen));
        }
        ggml_backend_tensor_set(t, h.data(), 0, ggml_nbytes(t));
        return;
    }
    check(t->type == GGML_TYPE_Q8_0, "K/V type");
    std::uniform_real_distribution<float> dd(0.005f, 0.02f);
    std::uniform_int_distribution<int>    dq(-128, 127);
    std::vector<uint8_t> b(ggml_nbytes(t));
    for (size_t o = 0; o < b.size(); o += 34) {
        const ggml_fp16_t d = ggml_fp32_to_fp16(dd(gen));
        std::memcpy(b.data() + o, &d, 2);
        for (int j = 0; j < 32; ++j) {
            b[o + 2 + j] = uint8_t(int8_t(dq(gen)));
        }
    }
    ggml_backend_tensor_set(t, b.data(), 0, b.size());
}

// the result of one case on a backend
static std::vector<float> run_case(ggml_backend_t be, const fa_case & fc, const uint32_t seed) {
    const int64_t n_cells = fc.n_kv*fc.n_seq;
    ggml_context * ctx = ggml_init({ ggml_tensor_overhead()*16 + ggml_graph_overhead(), nullptr, true });
    ggml_tensor * k0 = ggml_new_tensor_3d(ctx, fc.type, HS, fc.nh, n_cells);
    ggml_tensor * v0 = ggml_new_tensor_3d(ctx, fc.type, HS, fc.nh, n_cells);
    ggml_tensor * q0 = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, HS, fc.nh*fc.gqa, fc.n_tok, fc.n_seq);
    ggml_tensor * m  = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, fc.n_kv, fc.n_tok, 1, fc.n_seq);
    ggml_tensor * r  = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, fc.n_kv, fc.n_seq);
    ggml_tensor * k  = ggml_permute(ctx, k0, 0, 2, 1, 3);
    ggml_tensor * v  = ggml_permute(ctx, v0, 0, 2, 1, 3);
    ggml_tensor * q  = ggml_permute(ctx, q0, 0, 2, 1, 3);
    ggml_tensor * o  = ggml_flash_attn_ext_rows(ctx, q, k, v, m, r, 1.0f/sqrtf(float(HS)), 0.0f, 0.0f);
    ggml_prec_set_acc(o, GGML_PREC_F32);
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, o);
    ggml_gallocr_t ga = ggml_gallocr_new(ggml_backend_get_default_buffer_type(be));
    check(ggml_gallocr_alloc_graph(ga, gf), "alloc");

    std::mt19937 gen(seed);
    {
        std::uniform_real_distribution<float> dis(-fc.q_amp, fc.q_amp);
        std::vector<float> f(ggml_nelements(q0));
        for (float & x : f) {
            x = dis(gen);
        }
        ggml_backend_tensor_set(q0, f.data(), 0, ggml_nbytes(q0));
    }
    set_kv(k0, gen);
    set_kv(v0, gen);
    {
        const ggml_fp16_t zero = ggml_fp32_to_fp16(0.0f);
        std::vector<int32_t> rows(fc.n_kv*fc.n_seq, -1);
        std::vector<ggml_fp16_t> mask(fc.n_kv*fc.n_tok*fc.n_seq, ggml_fp32_to_fp16(-INFINITY));
        for (int64_t s = 0; s < fc.n_seq; ++s) {
            // list entry i of the sequence is cell s*n_kv + perm[i]: the cells of the batch are the last n_tok cells in position order
            std::vector<int32_t> perm(fc.n_used);
            for (int64_t i = 0; i < fc.n_used; ++i) {
                perm[i] = int32_t(i);
            }
            std::shuffle(perm.begin(), perm.end(), gen);
            for (int64_t i = 0; i < fc.n_used; ++i) {
                rows[s*fc.n_kv + i] = int32_t(s*fc.n_kv + perm[i]);
            }
            // token t sees the cells up to its own one
            for (int64_t t = 0; t < fc.n_tok; ++t) {
                ggml_fp16_t * mt = mask.data() + (s*fc.n_tok + t)*fc.n_kv;
                const int32_t last = int32_t(fc.n_used - fc.n_tok + t);
                for (int64_t i = 0; i < fc.n_used; ++i) {
                    if (perm[i] <= last) {
                        mt[i] = zero;
                    }
                }
            }
        }
        ggml_backend_tensor_set(r, rows.data(), 0, ggml_nbytes(r));
        ggml_backend_tensor_set(m, mask.data(), 0, ggml_nbytes(m));
    }
    check(ggml_backend_graph_compute(be, gf) == GGML_STATUS_SUCCESS, "compute");
    std::vector<float> res(ggml_nelements(o));
    ggml_backend_tensor_get(o, res.data(), 0, ggml_nbytes(o));
    ggml_gallocr_free(ga);
    ggml_free(ctx);
    return res;
}

static std::vector<fa_case> make_cases() {
    std::vector<fa_case> cases;
    for (ggml_type type : { GGML_TYPE_F16, GGML_TYPE_Q8_0 }) {
        // whole output tiles and last tiles with fewer queries, batches of 9 to 63 tokens
        for (int64_t n_tok : { 9, 13, 17, 40, 63, 64, 512, 1024 }) {
            cases.push_back({ 8, 4096, 4000, n_tok, 2, 1, type, 2.0f });
        }
        // two sequences, one KV head, Q values far apart
        cases.push_back({ 8, 4096, 3999, 64, 2, 2, type, 2.0f });
        cases.push_back({ 8, 4096, 3999, 40, 2, 2, type, 2.0f });
        cases.push_back({ 8, 4096, 3999, 512, 1, 2, type, 2.0f });
        cases.push_back({ 8, 8192, 8100, 64, 2, 1, type, 16.0f });
        cases.push_back({ 8, 8192, 8100, 1024, 2, 1, type, 16.0f });
        // few tiles on a long list: the blocks split the list inside a tile
        for (int64_t n_tok : { 8, 9, 24, 40, 56 }) {
            cases.push_back({ 8, 32768, 32700, n_tok, 1, 1, type, 2.0f });
            cases.push_back({ 8, 32768, 32700, n_tok, 2, 1, type, 2.0f });
        }
        cases.push_back({ 8, 65536, 65500, 40, 2, 2, type, 2.0f });
        // the depth of the long prompts
        cases.push_back({ 8, 104960, 104764, type == GGML_TYPE_F16 ? 1024 : 512, 2, 1, type, 2.0f });
        // 5 to 8 tokens: F16 takes pfkeep, Q8_0 takes qwen35moe.fa8q8
        for (int64_t n_tok : { 5, 8 }) {
            cases.push_back({ 8, 4096, 4000, n_tok, 2, 1, type, 2.0f });
        }
        // GQA 4 (qwen35): the pfqpre kernel, no pfkeep
        for (int64_t n_tok : { 20, 64, 512 }) {
            cases.push_back({ 4, 4096, 4000, n_tok, 4, 1, type, 2.0f });
        }
        cases.push_back({ 4, 32768, 32700, 16, 2, 1, type, 2.0f });
    }
    return cases;
}

int main(int argc, char ** argv) {
    // ABS_LIBDIR [--preflight]; "ABS_LIBDIR --ref entry|fa-ref FILE" is a reference run that the fixture starts
    const bool preflight = argc == 3 && std::strcmp(argv[2], "--preflight") == 0;
    const bool ref       = argc == 5 && std::strcmp(argv[2], "--ref") == 0;
    const bool ref_fa    = ref && std::strcmp(argv[3], "fa-ref") == 0;
    if ((argc != 2 && !preflight && !(ref && (ref_fa || std::strcmp(argv[3], "entry") == 0))) || !fa_ref_dir_ok(argv[1])) {
        return fa_ref_usage("q35moe-hip-pfkeep ABS_LIBDIR [--preflight]");
    }
    if (preflight) {
        return fa_ref_setup({}) ? 0 : 2;
    }
    if (!ref) {
        setenv("GGML_KPERF_OFF", "qwen35.pfslice,qwen35moe.pfslice", 1); // the pfkeep kernel, not the kernel inside it
    }
    setenv("GGML_KPERF_TRACE", "qwen35moe.pfkeep,qwen35.pfqpre,qwen35moe.pfqpre,qwen35moe.pfslice", 1);
    if (ref_fa && !fa_ref_setup({})) {
        return 2;
    }
    const bool on = ggml_kperf_on(GGML_KPERF_QWEN35MOE_PFKEEP);
    check(ref ? !on : on, ref ? "the reference runs must have qwen35moe.pfkeep off" : "qwen35moe.pfkeep is off (GGML_KPERF_OFF)");
    check(ref_fa || (ggml_kperf_on(GGML_KPERF_QWEN35_PFQPRE) && ggml_kperf_on(GGML_KPERF_QWEN35MOE_PFQPRE)), "a pfqpre entry is off (GGML_KPERF_OFF)");
    check(ref_fa || ggml_kperf_on(GGML_KPERF_QWEN35MOE_FA8Q8), "qwen35moe.fa8q8 is off (GGML_KPERF_OFF)");

    ggml_log_set(log_callback, nullptr);
    ggml_backend_load_all_from_path(argv[1]);
    ggml_backend_t hip = ggml_backend_init_by_name("ROCm0", nullptr);
    check(hip != nullptr, "backend ROCm0");
    const std::vector<fa_case> cases = make_cases();
    int n_want_keep = 0;
    int n_want_qpre = 0;
    for (const fa_case & fc : cases) {
        n_want_keep += want_keep(fc);
        n_want_qpre += want_qpre(fc);
    }

    if (ref) {
        // the kernels without the entry: all results to the file, then the numbers of hits and of "not used" lines
        FILE * f = std::fopen(argv[4], "wb");
        check(f != nullptr, "reference file");
        for (size_t i = 0; i < cases.size(); ++i) {
            const std::vector<float> res = run_case(hip, cases[i], uint32_t(7000 + i));
            check(std::fwrite(res.data(), sizeof(float), res.size(), f) == res.size(), "write");
        }
        const int counts[3] = { g_keep, g_qpre, g_unused };
        check(std::fwrite(counts, sizeof(counts), 1, f) == 1, "write");
        std::fclose(f);
        // the counts of this run alone are checked here: a failed one stops the fixture at this run (exit 1), so a reference run after it
        // that stops in its preflight (exit 2) cannot hide it
        check(g_keep == 0 && g_qpre == (ref_fa ? 0 : n_want_qpre), ref_fa ? "the run with the FA entries off took pfkeep or pfqpre" :
            "the run with qwen35moe.pfkeep off took pfkeep, or did not take pfqpre for each op");
        check(ref_fa || g_unused == 0, "a prefill kernel is not used (occupancy)");
        ggml_backend_free(hip);
        return 0;
    }

    // the reference runs first (a reference setup that is not valid stops the fixture before any check): the same cases with the entry
    // off, and with the FA entries off
    std::vector<FILE *> refs;
    for (const char * mode : { "entry", "fa-ref" }) {
        if (std::strcmp(mode, "fa-ref") == 0) {
            fa_ref_set_off();
        } else {
            setenv("GGML_KPERF_OFF", "qwen35.pfslice,qwen35moe.pfkeep", 1);
        }
        FILE * f = nullptr;
        const int rc = fa_ref_run("q35moe-hip-pfkeep", argv[1], mode, &f);
        if (rc != 0) {
            return rc; // 1: the reference run failed; 2: invalid setup, the runs before it passed their own checks and no check has run here
        }
        refs.push_back(f);
    }

    ggml_backend_t cpu = ggml_backend_init_by_name("CPU", nullptr);
    check(cpu != nullptr, "backend CPU");
    std::vector<std::vector<float>> got(cases.size());
    std::vector<int> hk(cases.size()), hq(cases.size());
    long n_hit_bad = 0;
    double worst = 0.0;
    for (size_t i = 0; i < cases.size(); ++i) {
        const int k0 = g_keep, q0 = g_qpre;
        got[i] = run_case(hip, cases[i], uint32_t(7000 + i));
        hk[i] = g_keep - k0;
        hq[i] = g_qpre - q0;
        n_hit_bad += hk[i] != want_keep(cases[i]) || hq[i] != want_qpre(cases[i]);
        // CPU only for the small cases, it is slow
        if (cases[i].n_kv <= 4096 && cases[i].n_tok <= 64) {
            const std::vector<float> c = run_case(cpu, cases[i], uint32_t(7000 + i));
            double num = 0.0, den = 0.0;
            for (size_t j = 0; j < c.size(); ++j) {
                num += (got[i][j] - c[j])*(got[i][j] - c[j]);
                den += c[j]*c[j];
            }
            worst = std::max(worst, num/std::max(den, 1e-30));
        }
    }

    long n_diff = 0;
    uint64_t hash = 0xcbf29ce484222325ull;
    for (size_t i = 0; i < cases.size(); ++i) {
        const fa_case & fc = cases[i];
        long diff[2] = { 0, 0 };
        for (size_t r = 0; r < refs.size(); ++r) {
            std::vector<float> want(got[i].size());
            check(std::fread(want.data(), sizeof(float), want.size(), refs[r]) == want.size(), "read");
            for (size_t j = 0; j < want.size(); ++j) {
                diff[r] += std::memcmp(&want[j], &got[i][j], sizeof(float)) != 0;
            }
        }
        long n_nonfinite = 0;
        for (size_t j = 0; j < got[i].size(); ++j) {
            n_nonfinite += !std::isfinite(got[i][j]);
        }
        for (size_t j = 0; j < got[i].size()*sizeof(float); ++j) {
            hash = (hash ^ ((const unsigned char *) got[i].data())[j])*0x100000001b3ull;
        }
        std::printf("gqa %lld %-4s list %6lld (%6lld cells), %4lld tokens, %lld KV heads, %lld sequences, q %4.1f, pfkeep %d (expected %d), pfqpre %d (expected %d): %ld/%zu values differ (entry off), %ld/%zu (FA entries off), %ld not finite\n",
            (long long) fc.gqa, ggml_type_name(fc.type), (long long) fc.n_kv, (long long) fc.n_used, (long long) fc.n_tok, (long long) fc.nh, (long long) fc.n_seq,
            fc.q_amp, hk[i], want_keep(fc), hq[i], want_qpre(fc), diff[0], got[i].size(), diff[1], got[i].size(), n_nonfinite);
        n_diff += diff[0] + diff[1] + n_nonfinite;
    }
    int ref_counts[2][3] = { { -1, -1, -1 }, { -1, -1, -1 } };
    for (size_t r = 0; r < refs.size(); ++r) {
        check(std::fread(ref_counts[r], sizeof(ref_counts[r]), 1, refs[r]) == 1, "read");
        std::fclose(refs[r]);
    }

    std::printf("hash %016llx, pfkeep hits %d of %d ops, pfqpre hits %d of %d (reference runs: pfkeep %d / %d, pfqpre %d / %d), not used lines %d (reference runs %d / %d), worst cpu nmse %.2e\n",
        (unsigned long long) hash, g_keep, n_want_keep, g_qpre, n_want_qpre, ref_counts[0][0], ref_counts[1][0], ref_counts[0][1], ref_counts[1][1],
        g_unused, ref_counts[0][2], ref_counts[1][2], worst);
    check(n_hit_bad == 0, "an op did not take pfkeep or pfqpre as expected");
    check(g_slice == 0, "an op took the pfslice kernel");
    check(g_unused == 0, "a prefill kernel is not used (occupancy)");
    check(n_diff == 0, "pfkeep is not bit-exact");
    check(worst < 5e-4, "cpu reference error above 5e-4");
    std::printf("PASS bit-exact qwen35moe.pfkeep, %zu cases\n", cases.size());
    ggml_backend_free(cpu);
    ggml_backend_free(hip);
    return 0;
}
