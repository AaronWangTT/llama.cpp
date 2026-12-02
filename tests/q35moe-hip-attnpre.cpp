// Fixture for qwen35moe.attnpre (ggml/src/ggml-cuda/q35moe-attnpre.cuh): the RMS_NORM, MUL, ROPE (multi) and the Hadamard product of 256 of the
// attention q or k of a prompt ubatch in one kernel. The chain as qwen35moe builds it (q: a strided view of the joint q / gate product, k: the
// k product reshaped), with the RMS_NORM marked as the graph code marks it, against the same chain without the mark (the stock kernels): all bits
// of the product output. Also: interleaved and plain M-RoPE, YaRN parameters, token counts that do not fill the last block, deep positions; a chain
// whose rope output is also a graph output and an unmarked chain must not take the kernel. The CPU backend is the reference for the size of the values.
// With GGML_KPERF_TRACE (the fixture sets it) the backend logs each launch; the fixture counts them: each marked chain must launch the kernel once
// with the entry on, and no other chain may launch it. The input stays a graph output, so the allocator does not put the product over the input
// (the kernel refuses an output that overlaps its input). The hash of all outputs is the same with the entry on and off.
//   [GGML_KPERF_OFF=qwen35moe.attnpre] q35moe-hip-attnpre ABS_LIBDIR
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-kperf.h"
#include "ggml-q35moe-ffn.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

constexpr int   N   = 256;  // head size of qwen35moe
constexpr float EPS = 1e-6f;

static int n_hits = 0;

static void check(bool ok, const char * what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        std::exit(1);
    }
}

static void log_callback(ggml_log_level, const char * text, void *) {
    n_hits += std::strstr(text, "Q35MOE_ATTNPRE_HIT") != nullptr;
    if (std::strstr(text, "_HIT") == nullptr) {
        std::fputs(text, stderr);
    }
}

struct tcase {
    const char * name;
    int     n_head;
    int     row;       // floats per token of the input
    int     head;      // floats between the heads of a token
    int     n_t;
    int     pos0;
    int     mode;
    float   freq_scale;
    float   ext_factor;
    bool    mark;
    bool    rope_out;  // the rope output is also a graph output
};

// the output of the Hadamard product (and the rope output when it is a graph output)
static std::vector<float> run(ggml_backend_t be, const tcase & tc, const bool mark, const std::vector<float> & x_d, const std::vector<float> & w_d,
        const std::vector<int32_t> & pos_d, const std::vector<float> & rot_d) {
    ggml_context * c  = ggml_init({32*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true});
    ggml_cgraph *  gf = ggml_new_graph(c);
    ggml_tensor * x_all = ggml_new_tensor_2d(c, GGML_TYPE_F32, tc.row, tc.n_t);    ggml_set_input(x_all);
    // keep the input alive as in the model, where the gate reads Qcur_full after the norm
    ggml_set_output(x_all);
    ggml_tensor * w     = ggml_new_tensor_1d(c, GGML_TYPE_F32, N);                ggml_set_input(w);
    ggml_tensor * pos   = ggml_new_tensor_1d(c, GGML_TYPE_I32, 4*tc.n_t);         ggml_set_input(pos);
    ggml_tensor * rot   = ggml_new_tensor_2d(c, GGML_TYPE_F32, N, N);             ggml_set_input(rot);
    const size_t fs = sizeof(float);
    ggml_tensor * x    = ggml_view_3d(c, x_all, N, tc.n_head, tc.n_t, tc.head*fs, tc.row*fs, 0);
    ggml_tensor * nrm  = ggml_rms_norm(c, x, EPS);
    ggml_tensor * mul  = ggml_mul(c, nrm, w);
    int sections[GGML_MROPE_SECTIONS] = { 11, 11, 10, 0 };
    ggml_tensor * rope = ggml_rope_multi(c, mul, pos, nullptr, 64, sections, tc.mode, 262144, 10000000.0f, tc.freq_scale, tc.ext_factor, 1.0f, 32.0f, 1.0f);
    ggml_tensor * r2   = ggml_reshape_2d(c, rope, N, (int64_t) tc.n_head*tc.n_t);
    ggml_tensor * had  = ggml_mul_mat(c, rot, r2);
    ggml_mul_mat_set_hint(had, GGML_HINT_SRC0_IS_HADAMARD);
    if (mark) {
        ggml_q35moe_fuse_mark_entry(nrm, GGML_KPERF_QWEN35MOE_ATTNPRE);
    }
    ggml_set_output(had);
    ggml_build_forward_expand(gf, had);
    if (tc.rope_out) {
        ggml_set_output(rope);
        ggml_build_forward_expand(gf, rope);
    }

    ggml_gallocr_t ga = ggml_gallocr_new(ggml_backend_get_default_buffer_type(be));
    check(ggml_gallocr_alloc_graph(ga, gf), "alloc");
    ggml_backend_tensor_set(x_all, x_d.data(),   0, ggml_nbytes(x_all));
    ggml_backend_tensor_set(w,     w_d.data(),   0, ggml_nbytes(w));
    ggml_backend_tensor_set(pos,   pos_d.data(), 0, ggml_nbytes(pos));
    ggml_backend_tensor_set(rot,   rot_d.data(), 0, ggml_nbytes(rot));
    check(ggml_backend_graph_compute(be, gf) == GGML_STATUS_SUCCESS, "compute");
    std::vector<float> res(ggml_nelements(had) + (tc.rope_out ? ggml_nelements(rope) : 0));
    ggml_backend_tensor_get(had, res.data(), 0, ggml_nbytes(had));
    if (tc.rope_out) {
        ggml_backend_tensor_get(rope, res.data() + ggml_nelements(had), 0, ggml_nbytes(rope));
    }
    ggml_gallocr_free(ga);
    ggml_free(c);
    return res;
}

int main(int argc, char ** argv) {
    check(argc == 2, "usage: q35moe-hip-attnpre ABS_LIBDIR");
    setenv("GGML_KPERF_TRACE", "qwen35moe.attnpre", 1);
    const bool on = ggml_kperf_on(GGML_KPERF_QWEN35MOE_ATTNPRE);

    ggml_log_set(log_callback, nullptr);
    ggml_backend_load_all_from_path(argv[1]);
    ggml_backend_t hip = ggml_backend_init_by_name("ROCm0", nullptr);
    ggml_backend_t cpu = ggml_backend_init_by_name("CPU", nullptr);
    check(hip && cpu, "backends");

    // q: 16 heads, a view of the joint q / gate product (8192 values per token, q of head h at 512 h); k: 2 heads, contiguous
    const int IM = GGML_ROPE_TYPE_IMROPE, MR = GGML_ROPE_TYPE_MROPE;
    const tcase cases[] = {
        { "q",              16, 8192, 512,   64,      0, IM, 1.0f,  0.0f, true,  false },
        { "q",              16, 8192, 512, 1024,      0, IM, 1.0f,  0.0f, true,  false },
        { "q deep",         16, 8192, 512, 1024, 104791, IM, 1.0f,  0.0f, true,  false },
        { "q",              16, 8192, 512, 1021,  32768, IM, 1.0f,  0.0f, true,  false },
        { "q",              16, 8192, 512,   65,   4000, IM, 1.0f,  0.0f, true,  false },
        { "k",               2,  512, 256,   64,      0, IM, 1.0f,  0.0f, true,  false },
        { "k",               2,  512, 256, 1024, 104791, IM, 1.0f,  0.0f, true,  false },
        { "k",               2,  512, 256,   77,  32768, IM, 1.0f,  0.0f, true,  false },
        { "q mrope",        16, 8192, 512,  128,  20000, MR, 1.0f,  0.0f, true,  false },
        { "q yarn",         16, 8192, 512,  128,  50000, IM, 0.25f, 1.0f, true,  false },
        { "q rope output",  16, 8192, 512,  128,    100, IM, 1.0f,  0.0f, true,  true  },
        { "q not marked",   16, 8192, 512,  128,    100, IM, 1.0f,  0.0f, false, false },
    };

    std::vector<float> rot((size_t) N*N);
    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < N; ++j) {
            rot[(size_t) i*N + j] = (__builtin_popcount(i & j) & 1 ? -1.0f : 1.0f) / 16.0f;
        }
    }

    std::mt19937 rng(256);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    uint64_t hash = 0xcbf29ce484222325ull;
    long n_bad = 0;
    for (const tcase & tc : cases) {
        std::vector<float> x((size_t) tc.row*tc.n_t), w(N);
        std::vector<int32_t> pos((size_t) 4*tc.n_t);
        for (size_t i = 0; i < x.size(); ++i) {
            x[i] = (0.05f + 0.3f*((i/N) % 11))*nd(rng);
        }
        for (auto & v : w) {
            v = 1.0f + 0.2f*nd(rng);
        }
        for (int t = 0; t < tc.n_t; ++t) {
            for (int s = 0; s < 4; ++s) {
                pos[(size_t) s*tc.n_t + t] = tc.pos0 + t + (tc.mode == MR ? 7*s : 0);
            }
        }
        const std::vector<float> ref = run(hip, tc, false, x, w, pos, rot);
        const int hits0 = n_hits;
        const std::vector<float> got = run(hip, tc, tc.mark, x, w, pos, rot);
        const int hits = n_hits - hits0;
        const std::vector<float> host = run(cpu, tc, false, x, w, pos, rot);
        long diff = 0;
        double err = 0.0, norm = 0.0;
        for (size_t i = 0; i < ref.size(); ++i) {
            diff += std::memcmp(&ref[i], &got[i], sizeof(float)) != 0;
            err  += ((double) got[i] - host[i])*((double) got[i] - host[i]);
            norm += (double) host[i]*host[i];
        }
        for (size_t i = 0; i < got.size()*sizeof(float); ++i) {
            hash ^= ((const unsigned char *) got.data())[i];
            hash *= 0x100000001b3ull;
        }
        const int want = on && tc.mark && !tc.rope_out ? 1 : 0;
        std::printf("attnpre %-14s heads %2d tokens %4d pos %6d mode %2d: %ld/%zu differ from the stock kernels, cpu reference error %.2e, launches %d (expected %d)\n",
            tc.name, tc.n_head, tc.n_t, tc.pos0, tc.mode, diff, ref.size(), std::sqrt(err/norm), hits, want);
        n_bad += diff != 0 || hits != want || !(std::sqrt(err/norm) < 1e-3);
    }
    std::printf("hash %016llx (entry %s)\n", (unsigned long long) hash, on ? "on" : "off");
    std::printf("%s\n", n_bad == 0 ? "OK" : "FAIL");
    ggml_backend_free(hip);
    ggml_backend_free(cpu);
    return n_bad == 0 ? 0 : 1;
}
