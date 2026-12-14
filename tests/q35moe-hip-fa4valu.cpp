// Fixture for qwen35moe.fa4valu (ggml/src/ggml-cuda/q35moe-fagqa4.cuh): FLASH_ATTN_EXT with K/V row lists in the shape of the qwen35moe attention
// (head size 256, GQA 8, Q8_0 and F16 K/V) for 2 to 4 query tokens per sequence, as the batches that verify the drafts run it (qwen35moe.fagqa4).
// The fixture runs every case on ROCm0 with the entry on and logs the Q35MOE_FA4VALU_HIT lines (one per op), then runs itself again with
// GGML_KPERF_OFF=qwen35moe.fa4valu (the fagqa4 kernel of before, no hit) and compares the two results bit for bit. The CPU backend checks
// that the values are sane. Both runs have qwen35moe.fa4pipe off: that entry takes the lists of fagqa4_burst with its own kernel and no Q35MOE_FA4VALU_HIT line, with fa4valu on or off,
// and this fixture is for the kernels of fa4valu (tests/q35moe-hip-fa4pipe.cpp has the other kernel and counts the lines of both entries). Cases: list lengths 256, 4096, 16640 (fagqa4_burst from 16384 rows) and 33024 with padding (-1 rows) after the cells
// of the sequence, the cells of a sequence in a shuffled order, 1 and 2 sequences, 1, 2 and 4 KV heads (Stream-K with a uniform fixup, with the
// general fixup, and without), Q scaled by 2 and by 16 (softmax maxima that move a lot), and two lists of 104960 rows with Q8_0 K/V.
//   q35moe-hip-fa4valu ABS_LIBDIR
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-kperf.h"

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

static int g_hits   = 0; // Q35MOE_FA4VALU_HIT lines
static int g_used   = 0; // "qwen35moe.fagqa4 is used" lines (one per kernel configuration and process)
static int g_unused = 0; // "qwen35moe.fagqa4 is not used" lines

static void log_callback(ggml_log_level level, const char * text, void *) {
    if (std::strstr(text, "Q35MOE_FA4VALU_HIT")) {
        g_hits++;
        return;
    }
    g_used   += std::strstr(text, "qwen35moe.fagqa4 is used") != nullptr;
    g_unused += std::strstr(text, "qwen35moe.fagqa4 is not used") != nullptr;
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

// random K/V of a type: F16 values in [-1, 1], or Q8_0 blocks with a scale in [0.005, 0.02] and int8 values in [-127, 127]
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
    std::uniform_int_distribution<int>    dq(-127, 127);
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
    for (const ggml_type type : { GGML_TYPE_Q8_0, GGML_TYPE_F16 }) {
        for (const auto & h : heads) {
            for (const auto & l : kv) {
                for (int64_t n_tok = 2; n_tok <= 4; ++n_tok) {
                    cases.push_back({ l[0], l[1], n_tok, h[0], h[1], type, n_tok == 3 ? 16.0f : 2.0f });
                }
            }
        }
    }
    // the depth of the long verification steps
    for (int64_t n_tok = 3; n_tok <= 4; ++n_tok) {
        cases.push_back({ 104960, 104764, n_tok, 2, 1, GGML_TYPE_Q8_0, 2.0f });
    }
    return cases;
}

int main(int argc, char ** argv) {
    check(argc == 2 || (argc == 4 && std::strcmp(argv[2], "--ref") == 0), "usage: q35moe-hip-fa4valu ABS_LIBDIR");
    const bool ref = argc == 4;
    if (!ref) {
        setenv("GGML_KPERF_TRACE", "qwen35moe.fa4valu", 1);
        // qwen35moe.fa4pipe off; the fixture sets the whole list (a literal), so a list of the caller is refused, not dropped (the
        // reference run sets its own list too)
        const char * off = getenv("GGML_KPERF_OFF");
        check(off == nullptr || off[0] == '\0', "GGML_KPERF_OFF is set: this fixture sets its own (qwen35moe.fa4pipe off)");
        setenv("GGML_KPERF_OFF", "qwen35moe.fa4pipe", 1);
    }
    check(ggml_kperf_on(GGML_KPERF_QWEN35MOE_FAGQA4), "qwen35moe.fagqa4 is off (GGML_KPERF_OFF)");
    check(!ggml_kperf_on(GGML_KPERF_QWEN35MOE_FA4PIPE), "qwen35moe.fa4pipe must be off in both runs");
    const bool on = ggml_kperf_on(GGML_KPERF_QWEN35MOE_FA4VALU);
    check(ref ? !on : on, ref ? "the reference run must have qwen35moe.fa4valu off" : "qwen35moe.fa4valu is off (GGML_KPERF_OFF)");

    ggml_log_set(log_callback, nullptr);
    ggml_backend_load_all_from_path(argv[1]);
    ggml_backend_t hip = ggml_backend_init_by_name("ROCm0", nullptr);
    check(hip != nullptr, "backend ROCm0");
    const std::vector<fa_case> cases = make_cases();

    if (ref) {
        // the kernel without the entry: all results to the file, then the numbers of hits and of fagqa4 log lines
        FILE * f = std::fopen(argv[3], "wb");
        check(f != nullptr, "reference file");
        for (size_t i = 0; i < cases.size(); ++i) {
            const std::vector<float> res = run_case(hip, cases[i], uint32_t(2000 + i));
            check(std::fwrite(res.data(), sizeof(float), res.size(), f) == res.size(), "write");
        }
        const int counts[3] = { g_hits, g_used, g_unused };
        check(std::fwrite(counts, sizeof(counts), 1, f) == 1, "write");
        std::fclose(f);
        ggml_backend_free(hip);
        return 0;
    }

    ggml_backend_t cpu = ggml_backend_init_by_name("CPU", nullptr);
    check(cpu != nullptr, "backend CPU");
    std::vector<std::vector<float>> got(cases.size());
    long n_hit_bad = 0;
    double worst = 0.0;
    for (size_t i = 0; i < cases.size(); ++i) {
        const int hits0 = g_hits;
        got[i] = run_case(hip, cases[i], uint32_t(2000 + i));
        n_hit_bad += g_hits - hits0 != 1;
        // CPU only for the shorter lists, it is slow
        if (cases[i].n_kv <= 4096) {
            const std::vector<float> c = run_case(cpu, cases[i], uint32_t(2000 + i));
            double num = 0.0, den = 0.0;
            for (size_t j = 0; j < c.size(); ++j) {
                num += (got[i][j] - c[j])*(got[i][j] - c[j]);
                den += c[j]*c[j];
            }
            worst = std::max(worst, num/std::max(den, 1e-30));
        }
    }

    // the same cases with the entry off
    // mkstemp in TMPDIR (default /tmp)
    const char * tmpdir = std::getenv("TMPDIR");
    std::string path = std::string(tmpdir && tmpdir[0] ? tmpdir : "/tmp") + "/q35moe-hip-fa4valu-XXXXXX";
    const int fd = mkstemp(path.data());
    check(fd >= 0, "temporary file");
    close(fd);
    char exe[4096];
    const ssize_t n_exe = readlink("/proc/self/exe", exe, sizeof(exe) - 1);
    check(n_exe > 0, "own path");
    exe[n_exe] = '\0';
    setenv("GGML_KPERF_OFF", "qwen35moe.fa4valu,qwen35moe.fa4pipe", 1);
    unsetenv("GGML_KPERF_TRACE");
    const std::string cmd = std::string("'") + exe + "' '" + argv[1] + "' --ref '" + path + "'";
    check(std::system(cmd.c_str()) == 0, "reference run");

    FILE * f = std::fopen(path.c_str(), "rb");
    check(f != nullptr, "reference file");
    long n_diff = 0;
    uint64_t hash = 0xcbf29ce484222325ull;
    for (size_t i = 0; i < cases.size(); ++i) {
        const fa_case & fc = cases[i];
        std::vector<float> want(got[i].size());
        check(std::fread(want.data(), sizeof(float), want.size(), f) == want.size(), "read");
        long diff = 0;
        long n_nonfinite = 0;
        for (size_t j = 0; j < want.size(); ++j) {
            diff += std::memcmp(&want[j], &got[i][j], sizeof(float)) != 0;
            n_nonfinite += !std::isfinite(got[i][j]);
        }
        for (size_t j = 0; j < got[i].size()*sizeof(float); ++j) {
            hash = (hash ^ ((const unsigned char *) got[i].data())[j])*0x100000001b3ull;
        }
        std::printf("%-4s list %6lld (%6lld cells), %lld tokens, %lld KV heads, %lld sequences, q %4.1f: %ld/%zu values differ, %ld not finite\n",
            ggml_type_name(fc.type), (long long) fc.n_kv, (long long) fc.n_used, (long long) fc.n_tok, (long long) fc.nh, (long long) fc.n_seq,
            fc.q_amp, diff, want.size(), n_nonfinite);
        n_diff += diff + n_nonfinite;
    }
    int ref_counts[3] = { -1, -1, -1 };
    check(std::fread(ref_counts, sizeof(ref_counts), 1, f) == 1, "read");
    std::fclose(f);
    std::remove(path.c_str());

    std::printf("hash %016llx, hits %d of %zu ops (reference run %d), fagqa4 used lines %d / %d, not used %d / %d, worst cpu nmse %.2e\n",
        (unsigned long long) hash, g_hits, cases.size(), ref_counts[0], g_used, ref_counts[1], g_unused, ref_counts[2], worst);
    check(n_hit_bad == 0, "an op did not take qwen35moe.fa4valu");
    check(ref_counts[0] == 0, "the reference run took qwen35moe.fa4valu");
    check(g_used > 0 && ref_counts[1] > 0 && g_unused == 0 && ref_counts[2] == 0, "an op did not take qwen35moe.fagqa4");
    check(n_diff == 0, "qwen35moe.fa4valu is not bit-exact");
    check(worst < 5e-4, "cpu reference error above 5e-4");
    std::printf("PASS bit-exact qwen35moe.fa4valu, %zu cases\n", cases.size());
    ggml_backend_free(cpu);
    ggml_backend_free(hip);
    return 0;
}
