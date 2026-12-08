// Fixture for qwen35.fagqa4 (ggml/src/ggml-cuda/qwen35-fagqa4.cuh): FLASH_ATTN_EXT with K/V row lists in the shape of the qwen35 attention
// (head size 256, GQA 4, F16 K/V) for 2 to 8 query tokens per sequence, as the prompt end and the grammar-forced batches run it.
// The fixture runs every case on ROCm0 with the entry on and logs the QWEN35_FAGQA4_HIT lines (one per op), then runs itself again with
// GGML_KPERF_OFF=qwen35.fagqa4 (the stock flash_attn_ext_f16, no hit) and compares the two results bit for bit. The CPU backend checks
// that the values are sane. Cases: list lengths 256, 4096 and 8448 with padding (-1 rows) after the cells of the sequence, the cells of a
// sequence in a shuffled order, 1 and 2 sequences, 4, 5 and 12 KV heads (Stream-K with a uniform fixup, with the general fixup, and without).
//   qwen35-hip-fagqa4 ABS_LIBDIR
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
constexpr int64_t GQA = 4;

static void check(bool ok, const char * what) {
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", what); std::exit(1); }
}

static int g_hits = 0;

static void log_callback(ggml_log_level level, const char * text, void *) {
    if (std::strstr(text, "QWEN35_FAGQA4_HIT")) {
        g_hits++;
        return;
    }
    if (level != GGML_LOG_LEVEL_DEBUG && level != GGML_LOG_LEVEL_INFO) {
        std::fputs(text, stderr);
    }
}

struct fa_case {
    int64_t n_kv;   // length of the row list of a sequence
    int64_t n_used; // cells of the sequence, the rest of the list is padding
    int64_t n_tok;
    int64_t nh;     // KV heads
    int64_t n_seq;
};

// the result of one case on a backend
static std::vector<float> run_case(ggml_backend_t be, const fa_case & fc, const uint32_t seed) {
    const int64_t n_cells = fc.n_kv*fc.n_seq;
    ggml_context * ctx = ggml_init({ ggml_tensor_overhead()*16 + ggml_graph_overhead(), nullptr, true });
    ggml_tensor * k0 = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, HS, fc.nh, n_cells);
    ggml_tensor * v0 = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, HS, fc.nh, n_cells);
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
    std::uniform_real_distribution<float> dis(-1.0f, 1.0f);
    {
        std::vector<float> f(ggml_nelements(q0));
        for (float & x : f) {
            x = 2.0f*dis(gen);
        }
        ggml_backend_tensor_set(q0, f.data(), 0, ggml_nbytes(q0));
    }
    for (ggml_tensor * t : { k0, v0 }) {
        std::vector<ggml_fp16_t> h(ggml_nelements(t));
        for (ggml_fp16_t & x : h) {
            x = ggml_fp32_to_fp16(dis(gen));
        }
        ggml_backend_tensor_set(t, h.data(), 0, ggml_nbytes(t));
    }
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
    const int64_t kv[3][2] = { { 256, 200 }, { 4096, 3999 }, { 8448, 8229 } };
    const int64_t heads[4][2] = { { 4, 1 }, { 4, 2 }, { 5, 1 }, { 12, 2 } };
    for (const auto & h : heads) {
        for (const auto & l : kv) {
            for (int64_t n_tok = 2; n_tok <= 8; ++n_tok) {
                cases.push_back({ l[0], l[1], n_tok, h[0], h[1] });
            }
        }
    }
    return cases;
}

int main(int argc, char ** argv) {
    check(argc == 2 || (argc == 4 && std::strcmp(argv[2], "--ref") == 0), "usage: qwen35-hip-fagqa4 ABS_LIBDIR");
    const bool ref = argc == 4;
    if (!ref) {
        setenv("GGML_KPERF_TRACE", "qwen35.fagqa4", 1);
    }
    const bool on = ggml_kperf_on(GGML_KPERF_QWEN35_FAGQA4);
    check(ref ? !on : on, ref ? "the reference run must have qwen35.fagqa4 off" : "qwen35.fagqa4 is off (GGML_KPERF_OFF)");

    ggml_log_set(log_callback, nullptr);
    ggml_backend_load_all_from_path(argv[1]);
    ggml_backend_t hip = ggml_backend_init_by_name("ROCm0", nullptr);
    check(hip != nullptr, "backend ROCm0");
    const std::vector<fa_case> cases = make_cases();

    if (ref) {
        // the stock kernel: all results to the file, then the number of hits
        FILE * f = std::fopen(argv[3], "wb");
        check(f != nullptr, "reference file");
        for (size_t i = 0; i < cases.size(); ++i) {
            const std::vector<float> res = run_case(hip, cases[i], uint32_t(1000 + i));
            check(std::fwrite(res.data(), sizeof(float), res.size(), f) == res.size(), "write");
        }
        check(std::fwrite(&g_hits, sizeof(g_hits), 1, f) == 1, "write");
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
        got[i] = run_case(hip, cases[i], uint32_t(1000 + i));
        n_hit_bad += g_hits - hits0 != 1;
        // CPU only for the shorter lists, it is slow
        if (cases[i].n_kv <= 4096) {
            const std::vector<float> c = run_case(cpu, cases[i], uint32_t(1000 + i));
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
    std::string path = std::string(tmpdir && tmpdir[0] ? tmpdir : "/tmp") + "/qwen35-hip-fagqa4-XXXXXX";
    const int fd = mkstemp(path.data());
    check(fd >= 0, "temporary file");
    close(fd);
    char exe[4096];
    const ssize_t n_exe = readlink("/proc/self/exe", exe, sizeof(exe) - 1);
    check(n_exe > 0, "own path");
    exe[n_exe] = '\0';
    setenv("GGML_KPERF_OFF", "qwen35.fagqa4", 1);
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
        for (size_t j = 0; j < want.size(); ++j) {
            diff += std::memcmp(&want[j], &got[i][j], sizeof(float)) != 0;
        }
        for (size_t j = 0; j < got[i].size()*sizeof(float); ++j) {
            hash = (hash ^ ((const unsigned char *) got[i].data())[j])*0x100000001b3ull;
        }
        std::printf("list %5lld (%5lld cells), %lld tokens, %2lld KV heads, %lld sequences: %ld/%zu values differ\n", (long long) fc.n_kv,
            (long long) fc.n_used, (long long) fc.n_tok, (long long) fc.nh, (long long) fc.n_seq, diff, want.size());
        n_diff += diff;
    }
    int ref_hits = -1;
    check(std::fread(&ref_hits, sizeof(ref_hits), 1, f) == 1, "read");
    std::fclose(f);
    std::remove(path.c_str());

    std::printf("hash %016llx, hits %d of %zu ops (reference run %d), worst cpu nmse %.2e\n", (unsigned long long) hash, g_hits, cases.size(), ref_hits, worst);
    check(n_hit_bad == 0, "an op did not take qwen35.fagqa4");
    check(ref_hits == 0, "the reference run took qwen35.fagqa4");
    check(n_diff == 0, "qwen35.fagqa4 is not bit-exact");
    check(worst < 5e-4, "cpu reference error above 5e-4");
    std::printf("PASS bit-exact qwen35.fagqa4, %zu cases\n", cases.size());
    ggml_backend_free(cpu);
    ggml_backend_free(hip);
    return 0;
}
