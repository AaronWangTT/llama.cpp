// Compare the marked paired Qwen4 projection to one four-column product per token on the same inputs.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-kperf.h"
#include "ggml-q35moe-ffn.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

static int launches;
static int split_launches;

static void log_cb(ggml_log_level level, const char * text, void *) {
    if (std::strstr(text, "QWEN4_MTP_EH_Q8_HIT ")) {
        ++launches;
    } else if (std::strstr(text, "QWEN4_MTP_EH_SPLIT_HIT ")) {
        ++split_launches;
    } else if (level == GGML_LOG_LEVEL_ERROR) {
        std::fputs(text, stderr);
    }
}

static bool run_case(ggml_backend_t backend, int k, int rows, int tokens, bool eligible,
                     ggml_type type = GGML_TYPE_Q8_0, int mark = GGML_KPERF_QWEN4_MTP_EH_Q8) {
    std::mt19937 rng(20261207);
    std::normal_distribution<float> nd;
    std::vector<float> weights(k*rows), input(k*4*tokens);
    for (float & x : weights) {
        x = 0.05f*nd(rng);
    }
    for (float & x : input) {
        x = nd(rng);
    }
    for (int t = 0; t < tokens; ++t) {
        float * first = input.data() + t*4*k;
        for (int s = 1; s < 4; ++s) {
            std::copy_n(first, k/2, first+s*k);
        }
    }
    std::vector<uint8_t> packed(ggml_row_size(type, k)*rows);
    ggml_quantize_chunk(type, weights.data(), packed.data(), 0, rows, k, nullptr);

    ggml_context * ctx = ggml_init({ 32*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true });
    ggml_tensor * w = ggml_new_tensor_2d(ctx, type, k, rows);
    ggml_tensor * x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, k, 4, tokens);
    ggml_tensor * ref = ggml_mul_mat(ctx, w, x);
    const int pairs = tokens/2;
    ggml_tensor * grp = ggml_view_3d(ctx, x, k, 8, pairs, x->nb[1], 2*x->nb[2], 0);
    ggml_tensor * product = ggml_mul_mat(ctx, w, grp);
    if (mark >= 0) {
        ggml_q35moe_fuse_mark_entry(product, mark);
    }
    ggml_tensor * out = product;
    if (tokens % 2) {
        ggml_tensor * tail = ggml_view_3d(ctx, x, k, 4, 1, x->nb[1], x->nb[2], 2*pairs*x->nb[2]);
        out = ggml_concat(ctx, ggml_reshape_3d(ctx, product, rows, 4, 2*pairs), ggml_mul_mat(ctx, w, tail), 2);
    }
    ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, ref);
    ggml_build_forward_expand(graph, out);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (!buf) {
        ggml_free(ctx);
        return false;
    }
    ggml_backend_tensor_set(w, packed.data(), 0, packed.size());
    const size_t bytes = ggml_nbytes(ref);
    std::vector<float> expected(bytes/sizeof(float)), actual(expected.size()), original;
    launches = 0;
    bool ok = ggml_nbytes(out) == bytes && ref->data != out->data;
    // Replay the same addresses with different inputs. A stale prefix flag must not survive a replay.
    for (int pass = 0; ok && pass < 5; ++pass) {
        std::vector<float> current = input;
        for (int g = 0; g < pairs; ++g) {
            float * mid = current.data() + (8*g + (g%3 == 0 ? 3 : 7))*k + k/2;
            if (pass == 1 && g%3 != 2) {
                mid[-1] = 64.0f;
            } else if (pass == 2) {
                mid[0] = 64.0f;
            } else if (pass == 3 && g%3 != 2) {
                // A power-of-two rescale preserves the codes but changes the packed scale.
                for (int i = -32; i < 0; ++i) {
                    mid[i] *= 2.0f;
                }
            }
        }
        ggml_backend_tensor_set(x, current.data(), 0, ggml_nbytes(x));
        ggml_backend_tensor_memset(ref, 0xff, 0, bytes);
        ggml_backend_tensor_memset(out, 0xff, 0, bytes);
        if (out != product) {
            ggml_backend_tensor_memset(product, 0xff, 0, ggml_nbytes(product));
        }
        ok = ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS;
        if (!ok) {
            break;
        }
        ggml_backend_tensor_get(ref, expected.data(), 0, bytes);
        ggml_backend_tensor_get(out, actual.data(), 0, bytes);
        ok = std::memcmp(expected.data(), actual.data(), bytes) == 0 &&
             std::all_of(actual.begin(), actual.end(), [](float f) { return std::isfinite(f); }) &&
             std::any_of(actual.begin(), actual.end(), [](float f) { return f != 0.0f; });
        if (pass == 0) {
            original = actual;
        } else {
            ok = ok && (std::memcmp(original.data(), actual.data(), bytes) == 0) == (pass == 4);
        }
    }
    // Captured graph replays do not repeat the host-side launch trace.
    ok = ok && (launches > 0) == eligible;
    std::printf("%s K=%d rows=%d tokens=%d mark=%d launches=%d: %s\n", ggml_type_name(type), k, rows, tokens, mark, launches, ok ? "OK" : "FAIL");
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return ok;
}

enum class split_case { normal, extra_reader, offset, no_mark, other_type, distinct_e };

// Use a graph allocator so the projection can reuse an input of the skipped repeat or concat.
static bool run_split(ggml_backend_t backend, int n, split_case mode = split_case::normal) {
    const int d = n == 1024 ? 2048 : 256;
    const int k = 2*d, rows = n == 1024 ? 2048 : 64, pairs = n/2;
    const ggml_type type = mode == split_case::other_type ? GGML_TYPE_Q4_0 : GGML_TYPE_Q8_0;
    const int offset = mode == split_case::offset ? 1 : 0;
    ggml_context * ctx = ggml_init({ 32*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true });
    auto * w = ggml_new_tensor_2d(ctx, type, k, rows);
    auto * e = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, d, mode == split_case::distinct_e ? 4 : 1, n);
    auto * h = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, d, 4, n);
    ggml_set_input(w);
    ggml_set_input(e);
    ggml_set_input(h);
    auto join = [&]() { return ggml_concat(ctx, ggml_repeat_4d(ctx, e, d, 4, n, 1), h, 0); };
    auto * ref = ggml_mul_mat(ctx, w, join());
    auto * cat = join();
    auto * grp = ggml_view_3d(ctx, cat, k, 8, pairs, cat->nb[1], 2*cat->nb[2], offset*cat->nb[2]);
    auto * out = ggml_mul_mat(ctx, w, grp);
    if (mode != split_case::no_mark) {
        ggml_q35moe_fuse_mark_entry(out, GGML_KPERF_QWEN4_MTP_EH_Q8);
    }
    ggml_set_output(ref);
    ggml_set_output(out);
    auto * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, ref);
    ggml_build_forward_expand(graph, out);
    if (mode == split_case::extra_reader) {
        ggml_build_forward_expand(graph, ggml_sum_rows(ctx, cat));
    }
    ggml_gallocr_t alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    bool ok = ggml_gallocr_alloc_graph(alloc, graph);
    std::mt19937 rng(20261230);
    std::vector<float> weights(k*rows), embedding(ggml_nelements(e)), hidden(ggml_nelements(h));
    for (auto * v : { &weights, &embedding, &hidden }) {
        for (float & x : *v) {
            x = (int(rng()%2047) - 1023)/1024.0f;
        }
    }
    std::fill_n(embedding.data(), 32, 0.0f);
    std::fill_n(hidden.data() + 32, 32, 0.0f);
    std::vector<uint8_t> packed(ggml_nbytes(w));
    ggml_quantize_chunk(type, weights.data(), packed.data(), 0, rows, k, nullptr);
    const size_t bytes = ggml_nbytes(out);
    std::vector<float> expected(ggml_nelements(out)), actual(expected.size()), original;
    split_launches = 0;
    for (int pass = 0; ok && pass < 4; ++pass) {
        // Change E and H separately at the same addresses, then restore both inputs.
        embedding[2*d - 1] = pass == 1 ? 8.0f : 0.0f;
        hidden[4*d] = pass == 2 ? 8.0f : 0.0f;
        ggml_backend_tensor_set(w, packed.data(), 0, packed.size());
        ggml_backend_tensor_set(e, embedding.data(), 0, ggml_nbytes(e));
        ggml_backend_tensor_set(h, hidden.data(), 0, ggml_nbytes(h));
        if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS) {
            ok = false;
            break;
        }
        ggml_backend_tensor_get(ref, expected.data(), offset*ref->nb[2], bytes);
        ggml_backend_tensor_get(out, actual.data(), 0, bytes);
        ok = std::memcmp(expected.data(), actual.data(), bytes) == 0;
        if (pass == 0) {
            original = actual;
        } else {
            ok = ok && (std::memcmp(original.data(), actual.data(), bytes) == 0) == (pass == 3);
        }
    }
    const bool eligible = mode == split_case::normal && n >= 16 && n%2 == 0 && ggml_kperf_on(GGML_KPERF_QWEN4_PP_LAYOUT);
    ok = ok && (split_launches > 0) == eligible;
    std::printf("%s EH split tokens=%d case=%d hit=%d\n", ok ? "PASS" : "FAIL", n, int(mode), int(split_launches > 0));
    ggml_gallocr_free(alloc);
    ggml_free(ctx);
    return ok;
}

int main(int argc, char ** argv) {
    if (argc != 2) {
        std::fprintf(stderr, "usage: hip-qwen4-mtp-eh ABS_LIBDIR\n");
        return 2;
    }
    setenv("GGML_KPERF_TRACE", "qwen4.mtp_eh_q8", 1);
    ggml_log_set(log_cb, nullptr);
    ggml_backend_load_all_from_path(argv[1]);
    ggml_backend_t backend = ggml_backend_init_by_name("ROCm0", nullptr);
    if (!backend) {
        return 1;
    }
    bool ok = run_case(backend, 4096, 2048, 1024, true);
    ok &= run_case(backend, 4096, 2048, 1020, true);
    ok &= run_case(backend, 512, 64, 14, false);
    ok &= run_case(backend, 512, 64, 16, true);
    ok &= run_case(backend, 512, 64, 17, true);
    ok &= run_case(backend, 768, 64, 16, false);
    ok &= run_case(backend, 512, 72, 16, false);
    ok &= run_case(backend, 512, 64, 16, false, GGML_TYPE_Q4_0);
    ok &= run_case(backend, 512, 64, 16, false, GGML_TYPE_Q8_0, -1);
    ok &= run_case(backend, 512, 64, 16, false, GGML_TYPE_Q8_0, GGML_KPERF_QWEN4_MTP_EH_PAIRS);
    for (int n : { 14, 16, 17, 1024 }) {
        ok &= run_split(backend, n);
    }
    ok &= run_split(backend, 17, split_case::offset);
    for (auto mode : { split_case::extra_reader, split_case::no_mark, split_case::other_type, split_case::distinct_e }) {
        ok &= run_split(backend, 16, mode);
    }
    ggml_backend_free(backend);
    return ok ? 0 : 1;
}
