// Fixture for qwen35moe.fa8q8 (ggml/src/ggml-cuda/qwen35-pfattn.cuh, pfx QWEN35_PFX_Q8): FLASH_ATTN_EXT with K/V row lists in the shape of the qwen35moe attention
// (head size 256, GQA 8, Q8_0 K/V) for 2 to 8 query tokens per sequence, as the batches that verify 1 to 7 drafts run it.
// The fixture runs every case on ROCm0 with the entry on and logs the Q35MOE_FA8Q8_HIT lines (one per op of 5 to 8 tokens with Q8_0 K/V, none for the others).
// The reference runs log these lines too: they must have none.
// Before its own cases it runs itself with GGML_KPERF_OFF=qwen35moe.fa8q8 (the prefill kernel on the F16 copy of K/V: pfvalu with the entries inside it that are on) and with every entry of the
// FLASH_ATTN_EXT code off by name (FA_REF_OFF of hip-fa-ref.h, not GGML_KPERF_OFF=all: the stock kernels on the F16 copy), and compares the results bit for bit with both. That reference run
// checks before it loads a backend that each FA entry is off: if one is on, the setup is invalid (exit 2) before any check of the fixture.
// Exit: 0 all checks passed, 1 a check failed, 2 the setup is invalid. "ABS_LIBDIR --preflight" runs only that check, in the process itself, without a backend (exit 0 or 2).
// The CPU backend checks that the values are sane. Cases: list lengths 256, 4096, 16640 and 33024
// with padding (-1 rows) after the cells of the sequence, the cells of a sequence in a shuffled order, 1 and 2 sequences (2 x 4 tokens is a verification
// batch of two slots), 1, 2 and 4 KV heads (Stream-K with a uniform fixup, with the general fixup, and without), Q scaled by 2 and by 16 (softmax maxima
// that move a lot), lists of 104960 rows, and F16 K/V with 5 and 8 tokens (no hit).
//   q35moe-hip-fa8q8 ABS_LIBDIR [--preflight]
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

constexpr int64_t HS  = 256;
constexpr int64_t GQA = 8;

static void check(bool ok, const char * what) {
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", what); std::exit(1); }
}

static int g_hits   = 0; // Q35MOE_FA8Q8_HIT lines
static int g_unused = 0; // "qwen35moe.fa8q8 is not used" lines (occupancy of the kernel not the one of the stock kernel)

static void log_callback(ggml_log_level level, const char * text, void *) {
    if (std::strstr(text, "Q35MOE_FA8Q8_HIT")) {
        g_hits++;
        return;
    }
    g_unused += std::strstr(text, "qwen35moe.fa8q8 is not used") != nullptr;
    if (level != GGML_LOG_LEVEL_DEBUG && level != GGML_LOG_LEVEL_INFO) {
        std::fputs(text, stderr);
    }
}

struct fa_case {
    int64_t   n_kv;   // length of the row list of a sequence
    int64_t   n_used; // cells of the sequence, the rest of the list is padding
    int64_t   n_tok;
    int64_t   nh;     // KV heads
    int64_t   n_seq;
    ggml_type type;   // K and V
    float     q_amp;  // Q values in [-q_amp, q_amp]
};

static int want_hits(const fa_case & fc) {
    return fc.type == GGML_TYPE_Q8_0 && fc.n_tok >= 5 && fc.n_tok <= 8 ? 1 : 0;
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
    ggml_tensor * q0 = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, HS, fc.nh*GQA, fc.n_tok, fc.n_seq);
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
                for (int64_t i = 0; i < fc.n_used; ++i) {
                    if (perm[i] <= fc.n_used - fc.n_tok + t) {
                        mask[(s*fc.n_tok + t)*fc.n_kv + i] = ggml_fp32_to_fp16(0.0f);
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
    const int64_t kv[4][2] = { { 256, 200 }, { 4096, 3999 }, { 16640, 16400 }, { 33024, 32828 } };
    const int64_t heads[4][2] = { { 2, 1 }, { 2, 2 }, { 1, 1 }, { 4, 2 } };
    for (const auto & h : heads) {
        for (const auto & l : kv) {
            for (int64_t n_tok = 2; n_tok <= 8; ++n_tok) {
                cases.push_back({ l[0], l[1], n_tok, h[0], h[1], GGML_TYPE_Q8_0, n_tok % 2 ? 16.0f : 2.0f });
            }
        }
    }
    // the depth of the long verification steps, one and two slots
    for (int64_t n_tok = 5; n_tok <= 8; ++n_tok) {
        cases.push_back({ 104960, 104764, n_tok, 2, 1, GGML_TYPE_Q8_0, 2.0f });
    }
    for (int64_t n_tok : { 4, 8 }) {
        cases.push_back({ 104960, 104764, n_tok, 2, 2, GGML_TYPE_Q8_0, 2.0f });
    }
    // F16 K/V keeps the pfvalu kernel
    for (const auto & l : { kv[0], kv[1] }) {
        for (int64_t n_tok : { 5, 8 }) {
            cases.push_back({ l[0], l[1], n_tok, 2, 1, GGML_TYPE_F16, 2.0f });
        }
    }
    return cases;
}

int main(int argc, char ** argv) {
    // ABS_LIBDIR [--preflight]; "ABS_LIBDIR --ref entry|fa-ref FILE" is a reference run that the fixture starts
    const bool preflight = argc == 3 && std::strcmp(argv[2], "--preflight") == 0;
    const bool ref       = argc == 5 && std::strcmp(argv[2], "--ref") == 0;
    const bool ref_fa    = ref && std::strcmp(argv[3], "fa-ref") == 0;
    if ((argc != 2 && !preflight && !(ref && (ref_fa || std::strcmp(argv[3], "entry") == 0))) || !fa_ref_dir_ok(argv[1])) {
        return fa_ref_usage("q35moe-hip-fa8q8 ABS_LIBDIR [--preflight]");
    }
    if (preflight) {
        return fa_ref_setup({}) ? 0 : 2;
    }
    setenv("GGML_KPERF_TRACE", "qwen35moe.fa8q8", 1);
    if (ref_fa && !fa_ref_setup({})) {
        return 2;
    }
    const bool on = ggml_kperf_on(GGML_KPERF_QWEN35MOE_FA8Q8);
    check(ref ? !on : on, ref ? "the reference runs must have qwen35moe.fa8q8 off" : "qwen35moe.fa8q8 is off (GGML_KPERF_OFF)");
    check(ref_fa || ggml_kperf_on(GGML_KPERF_QWEN35MOE_PFVALU), "qwen35moe.pfvalu is off (GGML_KPERF_OFF)");

    ggml_log_set(log_callback, nullptr);
    ggml_backend_load_all_from_path(argv[1]);
    ggml_backend_t hip = ggml_backend_init_by_name("ROCm0", nullptr);
    check(hip != nullptr, "backend ROCm0");
    const std::vector<fa_case> cases = make_cases();

    if (ref) {
        // the kernels without the entry: all results to the file, then the numbers of hits and of "not used" lines
        FILE * f = std::fopen(argv[4], "wb");
        check(f != nullptr, "reference file");
        for (size_t i = 0; i < cases.size(); ++i) {
            const std::vector<float> res = run_case(hip, cases[i], uint32_t(3000 + i));
            check(std::fwrite(res.data(), sizeof(float), res.size(), f) == res.size(), "write");
        }
        const int counts[2] = { g_hits, g_unused };
        check(std::fwrite(counts, sizeof(counts), 1, f) == 1, "write");
        std::fclose(f);
        // the counts of this run alone are checked here: a failed one stops the fixture at this run (exit 1), so a reference run after it
        // that stops in its preflight (exit 2) cannot hide it
        check(g_hits == 0, "a reference run took qwen35moe.fa8q8");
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
            setenv("GGML_KPERF_OFF", "qwen35moe.fa8q8", 1);
        }
        FILE * f = nullptr;
        const int rc = fa_ref_run("q35moe-hip-fa8q8", argv[1], mode, &f);
        if (rc != 0) {
            return rc; // 1: the reference run failed; 2: invalid setup, the runs before it passed their own checks and no check has run here
        }
        refs.push_back(f);
    }

    ggml_backend_t cpu = ggml_backend_init_by_name("CPU", nullptr);
    check(cpu != nullptr, "backend CPU");
    std::vector<std::vector<float>> got(cases.size());
    long n_hit_bad = 0;
    double worst = 0.0;
    for (size_t i = 0; i < cases.size(); ++i) {
        const int hits0 = g_hits;
        got[i] = run_case(hip, cases[i], uint32_t(3000 + i));
        n_hit_bad += g_hits - hits0 != want_hits(cases[i]);
        // CPU only for the shorter lists, it is slow
        if (cases[i].n_kv <= 4096) {
            const std::vector<float> c = run_case(cpu, cases[i], uint32_t(3000 + i));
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
        std::printf("%-4s list %6lld (%6lld cells), %lld tokens, %lld KV heads, %lld sequences, q %4.1f, hit %d: %ld/%zu values differ (entry off), %ld/%zu (FA entries off), %ld not finite\n",
            ggml_type_name(fc.type), (long long) fc.n_kv, (long long) fc.n_used, (long long) fc.n_tok, (long long) fc.nh, (long long) fc.n_seq,
            fc.q_amp, want_hits(fc), diff[0], got[i].size(), diff[1], got[i].size(), n_nonfinite);
        n_diff += diff[0] + diff[1] + n_nonfinite;
    }
    int ref_counts[2][2] = { { -1, -1 }, { -1, -1 } };
    for (size_t r = 0; r < refs.size(); ++r) {
        check(std::fread(ref_counts[r], sizeof(ref_counts[r]), 1, refs[r]) == 1, "read");
        std::fclose(refs[r]);
    }

    int n_want = 0;
    for (const fa_case & fc : cases) {
        n_want += want_hits(fc);
    }
    std::printf("hash %016llx, hits %d of %d ops (reference runs %d / %d), not used lines %d (reference runs %d / %d), worst cpu nmse %.2e\n",
        (unsigned long long) hash, g_hits, n_want, ref_counts[0][0], ref_counts[1][0], g_unused, ref_counts[0][1], ref_counts[1][1], worst);
    check(n_hit_bad == 0, "an op of 5 to 8 tokens with Q8_0 K/V did not take qwen35moe.fa8q8, or another op took it");
    check(g_unused == 0, "qwen35moe.fa8q8 is not used (occupancy)");
    check(n_diff == 0, "qwen35moe.fa8q8 is not bit-exact");
    check(worst < 5e-4, "cpu reference error above 5e-4");
    std::printf("PASS bit-exact qwen35moe.fa8q8, %zu cases\n", cases.size());
    ggml_backend_free(cpu);
    ggml_backend_free(hip);
    return 0;
}
