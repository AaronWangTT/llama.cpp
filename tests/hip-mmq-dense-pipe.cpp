// Standalone gfx1103 GPU 0-ULP bit-exactness fixture for hip.mmq_dense_pipe, hip.mmq_dense_fma and hip.mmq_dense_valu
// (covering both aligned and fallback nrows % 128 != 0 shapes, partial column tiles,
// 1-buf and 2-buf modes, Qwen3.5-4B [2560, 32], Qwen4 [8192, 260] / [2048, 64],
// and negative guard cases K % 256 != 0 and J != 128).
//
// The reference is stock mul_mat_q (GGML_KPERF_OFF=hip.mmq_dense_pipe in a child process). The parent runs with the caller's
// GGML_KPERF_OFF: none (the hip.mmq_dense_valu K loop), hip.mmq_dense_valu (the hip.mmq_dense_fma loop before it) or hip.mmq_dense_fma.
//
// Usage: hip-mmq-dense-pipe /abs/path/to/lib/dir

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-kperf.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

static int g_pipe_hits = 0;
static int g_fma_hits  = 0; // hits whose trace line says fma=1 (hip.mmq_dense_fma on)
static int g_valu_hits = 0; // hits whose trace line says valu=1 (hip.mmq_dense_valu on)

static void pipe_log_cb(ggml_log_level level, const char * text, void * user_data) {
    (void) level;
    (void) user_data;
    if (text && strstr(text, "HIP_MMQ_DENSE_PIPE_HIT ")) {
        g_pipe_hits++;
        g_fma_hits += strstr(text, " fma=1") != nullptr;
        g_valu_hits += strstr(text, " valu=1") != nullptr;
    }
}

static void fill_rand(std::vector<float> & v, uint32_t seed, float scale = 0.5f) {
    uint32_t x = seed;
    for (float & e : v) {
        x = x * 1664525u + 1013904223u;
        e = ((float) (int32_t) (x >> 8) / 8388608.0f - 1.0f) * scale;
    }
}

struct PipeCase {
    int64_t K;
    int64_t N;
    int64_t T;
    bool    expect_hit;
    bool    edge_scales = false; // weight blocks with -d, +-0, subnormal and max-half scales, some with all-zero qs (C = 0)
};

static std::vector<PipeCase> make_cases() {
    std::vector<PipeCase> cases;
    // Fallback and aligned row-count edge sweep (1-buf and 2-buf modes, dead warps, partial rows)
    for (int64_t N : { 1, 3, 4, 15, 16, 17, 31, 32, 48, 63, 64, 65, 127, 128, 129, 255, 256, 260, 300 }) {
        cases.push_back({ 256, N, 128, true });
    }
    // Partial column-tile sweep on fallback N=260 (1-buf > 24 tiles and 2-buf <= 24 tiles, incl. 1-col last tile T=385)
    for (int64_t T : { 97, 100, 127, 128, 193, 255, 256, 289, 300, 385, 512, 1024 }) {
        cases.push_back({ 512, 260, T, true });
    }
    // Model shapes: Qwen3.5-4B [2560, 32], Qwen4 [8192, 260], [8192, 256], [2048, 64], [256, 8192]
    cases.push_back({ 2560, 32,   410,  true });
    cases.push_back({ 2560, 32,   1024, true });
    cases.push_back({ 8192, 260,  1024, true });
    cases.push_back({ 8192, 256,  1024, true });
    cases.push_back({ 2048, 64,   1024, true });
    cases.push_back({ 256,  8192, 512,  true });
    // Edge scales for the hip.mmq_dense_fma epilogue (exact for finite scales): main and fallback instances
    cases.push_back({ 256,  260,  128,  true, true });
    cases.push_back({ 2560, 32,   410,  true, true });
    cases.push_back({ 8192, 256,  1024, true, true });
    // Negative guard cases:
    //   - K=128 (K % 256 != 0): structural kernel guard (always falls back to mul_mat_q).
    //   - T in {64, 96, 129, 130, 257}: depend on mmq_get_J_best() choosing J != 128
    //     (J=64/96 under the current heuristic); update these expected hits if J_best is tuned.
    cases.push_back({ 128,  260,  128,  false });
    cases.push_back({ 256,  260,  64,   false });
    cases.push_back({ 256,  64,   96,   false });
    cases.push_back({ 512,  260,  129,  false });
    cases.push_back({ 512,  260,  130,  false });
    cases.push_back({ 512,  260,  257,  false });
    return cases;
}

static std::vector<float> eval_case(ggml_backend_t rocm, const PipeCase & c) {
    std::vector<float> h_wf(c.K * c.N), h_x(c.K * c.T);
    fill_rand(h_wf, (uint32_t) (c.K * 7 + c.N * 13 + c.T * 31 + 1), 0.3f);
    fill_rand(h_x,  (uint32_t) (c.K * 11 + c.N * 17 + c.T * 37 + 2), 0.7f);

    std::vector<uint8_t> h_wq(ggml_row_size(GGML_TYPE_Q8_0, c.K) * c.N);
    ggml_quantize_chunk(GGML_TYPE_Q8_0, h_wf.data(), h_wq.data(), 0, c.N, c.K, nullptr);
    if (c.edge_scales) {
        // Q8_0 block: fp16 d, then 32 int8
        static const uint16_t edge_d[] = { 0x0000, 0x8000, 0x0001, 0x8001, 0x7bff, 0xfbff, 0x0400, 0x8400 };
        const int64_t nb = c.K / 32;
        for (int64_t r = 0; r < c.N; ++r) {
            for (int64_t b = 0; b < nb; ++b) {
                uint8_t * blk = h_wq.data() + (r * nb + b) * 34;
                const int64_t sel = (r * 7 + b * 3) % 11;
                if (sel < 8) {
                    memcpy(blk, &edge_d[sel], 2);
                } else if (sel == 8) {
                    uint16_t d;
                    memcpy(&d, blk, 2);
                    d ^= 0x8000; // negative scale
                    memcpy(blk, &d, 2);
                }
                if ((r + b) % 5 == 0) {
                    memset(blk + 2, 0, 32); // C = 0 for every column
                }
            }
        }
    }

    ggml_context * ctx = ggml_init({ 32 * ggml_tensor_overhead(), nullptr, true });
    ggml_tensor * tw = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, c.K, c.N);
    ggml_tensor * tx = ggml_new_tensor_2d(ctx, GGML_TYPE_F32,  c.K, c.T);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, rocm);
    ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    ggml_backend_tensor_set(tw, h_wq.data(), 0, ggml_nbytes(tw));
    ggml_backend_tensor_set(tx, h_x.data(),  0, ggml_nbytes(tx));

    ggml_context * gctx = ggml_init({ 4 * 1024 * 1024, nullptr, true });
    ggml_cgraph * gf = ggml_new_graph(gctx);
    ggml_tensor * ty = ggml_mul_mat(gctx, tw, tx);
    ggml_build_forward_expand(gf, ty);

    ggml_gallocr_t ga = ggml_gallocr_new(ggml_backend_get_default_buffer_type(rocm));
    ggml_gallocr_alloc_graph(ga, gf);
    ggml_backend_graph_compute(rocm, gf);
    ggml_backend_synchronize(rocm);

    std::vector<float> out(c.N * c.T);
    ggml_backend_tensor_get(ty, out.data(), 0, ggml_nbytes(ty));

    ggml_gallocr_free(ga);
    ggml_free(gctx);
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return out;
}

static bool write_all(int fd, const void * p, size_t n) {
    const uint8_t * b = (const uint8_t *) p;
    while (n > 0) {
        ssize_t w = write(fd, b, n);
        if (w <= 0) return false;
        b += w;
        n -= (size_t) w;
    }
    return true;
}

static bool read_all(int fd, void * p, size_t n) {
    uint8_t * b = (uint8_t *) p;
    while (n > 0) {
        ssize_t r = read(fd, b, n);
        if (r <= 0) return false;
        b += r;
        n -= (size_t) r;
    }
    return true;
}

int main(int argc, char ** argv) {
    // line-buffered: each line is one write, so it stays whole in a log that also takes stderr
    setvbuf(stdout, nullptr, _IOLBF, 0);
    if (argc < 2) {
        fprintf(stderr, "usage: %s ABS_LIBDIR\n", argv[0]);
        return 2;
    }
    const std::vector<PipeCase> cases = make_cases();
    // the caller's GGML_KPERF_OFF applies to the parent (for example GGML_KPERF_OFF=hip.mmq_dense_fma checks the epilogue
    // without the FMA); the parent needs hip.mmq_dense_pipe itself
    const char *      off_env = getenv("GGML_KPERF_OFF");
    const std::string off_caller = off_env ? off_env : "";
    if (off_caller.find("hip.mmq_dense_pipe") != std::string::npos) {
        fprintf(stderr, "GGML_KPERF_OFF=%s turns off hip.mmq_dense_pipe, which this test checks\n", off_caller.c_str());
        return 2;
    }

    // Fork BEFORE initializing ROCm so the child computes stock mul_mat_q references
    // (GGML_KPERF_OFF=hip.mmq_dense_pipe) in a clean process and streams exact floats to parent.
    int pfd[2];
    if (pipe(pfd) != 0) {
        perror("pipe");
        return 1;
    }
    pid_t pid = fork();
    if (pid < 0) {
        perror("fork");
        return 1;
    }
    if (pid == 0) {
        close(pfd[0]);
        setenv("GGML_KPERF_OFF", "hip.mmq_dense_pipe", 1);
        unsetenv("GGML_KPERF_TRACE");
        ggml_backend_load_all_from_path(argv[1]);
        ggml_backend_t rocm = ggml_backend_init_by_name("ROCm0", nullptr);
        if (!rocm) {
            fprintf(stderr, "child: failed to init ROCm0\n");
            _exit(1);
        }
        for (const auto & c : cases) {
            std::vector<float> ref = eval_case(rocm, c);
            if (!write_all(pfd[1], ref.data(), ref.size() * sizeof(float))) {
                _exit(2);
            }
        }
        ggml_backend_free(rocm);
        close(pfd[1]);
        _exit(0);
    }

    close(pfd[1]);
    std::vector<std::vector<float>> refs(cases.size());
    for (size_t i = 0; i < cases.size(); ++i) {
        refs[i].resize((size_t) cases[i].N * (size_t) cases[i].T);
        if (!read_all(pfd[0], refs[i].data(), refs[i].size() * sizeof(float))) {
            fprintf(stderr, "parent: short read on ref case %zu\n", i);
            return 1;
        }
    }
    close(pfd[0]);
    int status = 0;
    waitpid(pid, &status, 0);
    if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) {
        fprintf(stderr, "child reference process failed (status=%d)\n", status);
        return 1;
    }

    // Parent initializes ROCm with hip.mmq_dense_pipe ON (the caller's GGML_KPERF_OFF, if any: the setenv above was in the child, so the
    // parent still has the caller's value) and trace enabled.
    if (off_caller.empty()) {
        unsetenv("GGML_KPERF_OFF");
    }
    setenv("GGML_KPERF_TRACE", "hip.mmq_dense_pipe", 1);
    ggml_log_set(pipe_log_cb, nullptr);
    ggml_backend_load_all_from_path(argv[1]);
    ggml_backend_t rocm = ggml_backend_init_by_name("ROCm0", nullptr);
    if (!rocm) {
        fprintf(stderr, "parent: failed to init ROCm0\n");
        return 1;
    }

    bool ok = true;
    int  n_hits = 0, n_fma = 0, n_valu = 0;
    for (size_t i = 0; i < cases.size(); ++i) {
        const auto & c = cases[i];
        g_pipe_hits = 0;
        g_fma_hits  = 0;
        g_valu_hits = 0;
        std::vector<float> opt = eval_case(rocm, c);
        n_hits += g_pipe_hits;
        n_fma  += g_fma_hits;
        n_valu += g_valu_hits;
        const std::vector<float> & ref = refs[i];

        size_t ndiff = 0;
        uint32_t max_ulp = 0;
        for (size_t j = 0; j < opt.size(); ++j) {
            uint32_t a, b;
            memcpy(&a, &opt[j], 4);
            memcpy(&b, &ref[j], 4);
            if (a != b) {
                ndiff++;
                uint32_t u = a > b ? a - b : b - a;
                if (u > max_ulp) max_ulp = u;
            }
        }
        const int want_hits = c.expect_hit ? 1 : 0;
        if (ndiff != 0 || g_pipe_hits != want_hits) {
            fprintf(stderr, "FAIL K=%lld N=%lld T=%lld: ndiff=%zu/%zu max_ulp=%u hits=%d (want %d)\n",
                    (long long) c.K, (long long) c.N, (long long) c.T,
                    ndiff, opt.size(), max_ulp, g_pipe_hits, want_hits);
            ok = false;
        }
    }

    ggml_backend_free(rocm);
    // every hit must run the epilogue the kperf state asks for (all with the FMA, or all without it)
    if (n_fma != 0 && n_fma != n_hits) {
        fprintf(stderr, "FAIL: %d of %d dense-pipe hits ran with hip.mmq_dense_fma\n", n_fma, n_hits);
        ok = false;
    }
    // the same for the K loop of hip.mmq_dense_valu, which needs hip.mmq_dense_fma
    if ((n_valu != 0 && n_valu != n_hits) || (n_valu != 0 && n_fma != n_hits)) {
        fprintf(stderr, "FAIL: %d of %d dense-pipe hits ran with hip.mmq_dense_valu (%d with hip.mmq_dense_fma)\n", n_valu, n_hits, n_fma);
        ok = false;
    }
    // with the entries on, every hit runs them (a hit without them is a guard or a dispatch that drops the entry)
    if (ggml_kperf_on(GGML_KPERF_HIP_MMQ_DENSE_FMA) && n_fma != n_hits) {
        fprintf(stderr, "FAIL: hip.mmq_dense_fma is on, %d of %d dense-pipe hits ran with it\n", n_fma, n_hits);
        ok = false;
    }
    if (ggml_kperf_on(GGML_KPERF_HIP_MMQ_DENSE_VALU) && n_valu != n_hits) {
        fprintf(stderr, "FAIL: hip.mmq_dense_valu is on, %d of %d dense-pipe hits ran with it\n", n_valu, n_hits);
        ok = false;
    }
    if (!ok) {
        fprintf(stderr, "FAIL hip-mmq-dense-pipe\n");
        return 1;
    }
    printf("ALL hip-mmq-dense-pipe CASES PASSED (%zu cases, 0-ULP vs mul_mat_q, %d hits, hip.mmq_dense_fma %s, hip.mmq_dense_valu %s)\n",
           cases.size(), n_hits, n_hits == 0 ? "not run" : (n_fma == n_hits ? "on" : "off"), n_hits == 0 ? "not run" : (n_valu == n_hits ? "on" : "off"));
    return 0;
}
