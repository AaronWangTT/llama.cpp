// Standalone gfx1103 GPU fixture for qwen4.qsa_dec_direct (ggml/src/ggml-cuda/qwen4-qsa-dec.cu): QSA decode attention of 1 to 4
// tokens per stream with the K/V row list of hip.fasparse_dec built straight from top_k, pool_idxs and tail_idxs.
// Each case runs the reference graph of qwen4exp (fill + top_k_mask + sparse FLASH_ATTN_EXT with n_kv_max = n_sel, taken by
// hip.fasparse_dec) and the qwen4.qsa_dec_direct op on the same inputs: the outputs must have the same bits (0 ULP), and the
// trace lines must show that each graph took its path. Inputs cover pools in cell order and shuffled, padded pools and tail
// cells (n_kv sentinel, -1), tail cells inside picked pools, picks of invisible pools (-inf or NaN score, -1 without score),
// repeated picks, tokens of other sequences, n_kv not a multiple of 32 or 256, no kept cell at all, and n_kv of 2 and 3 bitmap passes.
// Refusals: shapes that hip.fasparse_dec does not take must not be supported, so they keep the reference graph.
//   hip-qsa-dec ABS_LIBDIR [--bench]
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-kperf.h"
#include "ggml-qwen4-qsa.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace {

[[noreturn]] void fail(const char * name, const char * what) {
    std::fprintf(stderr, "FAIL %s: %s\n", name, what);
    std::exit(1);
}

int g_ref_hits = 0;
int g_dec_hits = 0;

void log_cb(ggml_log_level level, const char * text, void *) {
    if (std::strstr(text, "HIP_FASPARSE_DEC_HIT")) {
        g_ref_hits++;
        return;
    }
    if (std::strstr(text, "QWEN4_QSA_DEC_DIRECT_HIT")) {
        g_dec_hits++;
        return;
    }
    if (level != GGML_LOG_LEVEL_DEBUG && level != GGML_LOG_LEVEL_INFO) {
        std::fputs(text, stderr);
    }
}

enum class layout {
    ordered,   // pool p = cells kpool*p .. kpool*p + kpool - 1, the tail after the last full pool
    shuffled,  // pools of random cells in random order
    two_seq,   // two sequences: even pools of one, odd pools of the other, token t belongs to sequence t % 2
};

struct dec_case {
    const char * name;
    int       T;
    int       n_kv;
    int       n_head_kv;
    ggml_type kv_type;
    int       kpool;
    int       n_pool;
    int       n_top;
    int       n_tail;
    layout    lay;
    bool      with_score;  // false: invisible picks are -1 (qwen4.qsa_indexer_topk)
    int       n_visible;   // visible pools per token (< n_top gives a short selection with invisible picks)
    bool      edge;        // repeated picks, NaN score, -1 and sentinel tail cells, tail cells inside picked pools
    bool      empty;       // no kept cell at all
};

struct inputs {
    std::vector<float>   q;
    std::vector<uint8_t> k, v;
    std::vector<int32_t> pool, tail, top_k;
    std::vector<float>   score;
};

void fill_kv(std::mt19937 & rng, ggml_type type, size_t n_rows, std::vector<uint8_t> & out) {
    const size_t row_bytes = ggml_row_size(type, 256);
    out.resize(n_rows*row_bytes);
    std::uniform_int_distribution<int> q8(-127, 127);
    std::uniform_real_distribution<float> f(-0.6f, 0.6f);
    if (type == GGML_TYPE_Q8_0) {
        // block_q8_0: F16 scale, 32 int8 values
        for (size_t b = 0; b < out.size(); b += 34) {
            const ggml_fp16_t d = ggml_fp32_to_fp16(0.004f + 0.002f*std::fabs(f(rng)));
            std::memcpy(out.data() + b, &d, 2);
            for (int j = 0; j < 32; ++j) {
                out[b + 2 + j] = (uint8_t) (int8_t) q8(rng);
            }
        }
    } else {
        ggml_fp16_t * h = (ggml_fp16_t *) out.data();
        for (size_t j = 0; j < out.size()/2; ++j) {
            h[j] = ggml_fp32_to_fp16(f(rng));
        }
    }
}

inputs make_inputs(const dec_case & c, uint32_t seed) {
    std::mt19937 rng(seed);
    inputs in;
    const int n_head   = 8*c.n_head_kv;
    const int n_tokens = c.T;
    std::uniform_real_distribution<float> f(-0.6f, 0.6f);
    in.q.resize(size_t(256)*n_head*n_tokens);
    for (float & x : in.q) {
        x = f(rng);
    }
    fill_kv(rng, c.kv_type, size_t(c.n_kv)*c.n_head_kv, in.k);
    fill_kv(rng, c.kv_type, size_t(c.n_kv)*c.n_head_kv, in.v);

    // pools: n_full of them hold real cells, the rest are padding (n_kv sentinel)
    const int n_full = std::min(c.n_pool, (c.n_kv - c.n_tail) / c.kpool);
    std::vector<int32_t> cells(c.n_kv);
    std::iota(cells.begin(), cells.end(), 0);
    if (c.lay == layout::shuffled) {
        std::shuffle(cells.begin(), cells.end(), rng);
    }
    in.pool.assign(size_t(c.kpool)*c.n_pool, c.n_kv);
    for (int p = 0; p < n_full; ++p) {
        for (int m = 0; m < c.kpool; ++m) {
            in.pool[size_t(p)*c.kpool + m] = cells[size_t(p)*c.kpool + m];
        }
    }
    // a padded pool may also hold a few real cells and a sentinel
    if (c.edge && n_full < c.n_pool && c.kpool > 1) {
        in.pool[size_t(n_full)*c.kpool + 0] = cells[size_t(n_full)*c.kpool];
    }

    in.tail.assign(size_t(c.n_tail)*n_tokens, c.n_kv);
    in.top_k.assign(size_t(c.n_top)*n_tokens, -1);
    in.score.assign(size_t(c.n_pool)*n_tokens, -INFINITY);
    for (int t = 0; t < n_tokens; ++t) {
        const int sq = c.lay == layout::two_seq ? t % 2 : 0;
        // the pools of the sequence of the token
        std::vector<int32_t> own;
        for (int p = 0; p < n_full; ++p) {
            if (c.lay != layout::two_seq || p % 2 == sq) {
                own.push_back(p);
            }
        }
        std::shuffle(own.begin(), own.end(), rng);
        const int n_vis = c.empty ? 0 : std::min<int>(c.n_visible - (c.T > 1 ? t*7 : 0), (int) own.size());
        std::vector<int32_t> picks(own.begin(), own.begin() + std::max(n_vis, 0));
        // short selection: the rest are invisible pools (the padded ones, or pools of the token that it cannot see)
        std::vector<int32_t> invisible;
        for (int p = n_full; p < c.n_pool; ++p) {
            invisible.push_back(p);
        }
        for (size_t j = picks.size(); j < own.size(); ++j) {
            invisible.push_back(own[j]);
        }
        std::shuffle(invisible.begin(), invisible.end(), rng);
        for (int32_t p : picks) {
            in.score[size_t(t)*c.n_pool + p] = std::fabs(f(rng));
        }
        size_t inv = 0;
        while ((int) picks.size() < c.n_top) {
            if (c.with_score && inv < invisible.size()) {
                picks.push_back(invisible[inv++]); // score -inf
            } else if (c.with_score) {
                picks.push_back(picks.empty() ? 0 : picks.front());
            } else {
                picks.push_back(-1);
            }
        }
        if (c.edge && c.n_top >= 4 && n_vis >= 3) {
            picks[1] = picks[0];                                // repeated pick
            in.score[size_t(t)*c.n_pool + picks[2]] = NAN;      // NaN score: top_k_mask drops the pool
            picks[3] = c.n_pool + 5;                            // out of range pick
        }
        std::shuffle(picks.begin(), picks.end(), rng);
        std::copy(picks.begin(), picks.end(), in.top_k.begin() + size_t(t)*c.n_top);

        // tail: the cells after the last full pool, as many as the position of the token allows
        for (int e = 0; e < c.n_tail; ++e) {
            const int64_t idx = int64_t(n_full)*c.kpool + e;
            int32_t cell = idx < c.n_kv && !c.empty && e <= t + 1 ? cells[idx] : c.n_kv;
            if (c.edge && e == 0) {
                cell = n_vis > 0 ? in.pool[size_t(own[0])*c.kpool + 1] : -1; // a cell of a picked pool
            }
            if (c.edge && e == 1) {
                cell = -1;
            }
            in.tail[size_t(t)*c.n_tail + e] = cell;
        }
    }
    return in;
}

struct graph_run {
    std::vector<float> out;
    double ms = 0.0;
};

ggml_tensor * build_op(ggml_context * ctx, const dec_case & c, bool direct, ggml_tensor ** leafs) {
    const int n_head = 8*c.n_head_kv;
    const int n_sel  = c.kpool*c.n_top + c.n_tail;
    const float scale = 1.0f/16.0f;

    // qwen4exp layout: q [256, n_head, T], k/v [256, n_head_kv, n_kv], then the permutes of build_attn_mha
    ggml_tensor * q_in  = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 256, n_head, c.T, 1);
    ggml_tensor * k_in  = ggml_new_tensor_4d(ctx, c.kv_type, 256, c.n_head_kv, c.n_kv, 1);
    ggml_tensor * v_in  = ggml_new_tensor_4d(ctx, c.kv_type, 256, c.n_head_kv, c.n_kv, 1);
    ggml_tensor * pool  = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, c.kpool, c.n_pool);
    ggml_tensor * tail  = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, c.n_tail, c.T);
    ggml_tensor * top_k = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, c.n_top, c.T);
    ggml_tensor * score = c.with_score ? ggml_new_tensor_2d(ctx, GGML_TYPE_F32, c.n_pool, c.T) : nullptr;
    leafs[0] = q_in; leafs[1] = k_in; leafs[2] = v_in; leafs[3] = pool; leafs[4] = tail; leafs[5] = top_k; leafs[6] = score;

    ggml_tensor * q = ggml_permute(ctx, q_in, 0, 2, 1, 3);
    ggml_tensor * k = ggml_permute(ctx, k_in, 0, 2, 1, 3);
    ggml_tensor * v = ggml_permute(ctx, v_in, 0, 2, 1, 3);

    if (direct) {
        return ggml_qwen4_try_qsa_dec(ctx, q, k, v, pool, tail, top_k, score, n_sel, scale);
    }
    ggml_tensor * keep = ggml_fill(ctx, ggml_new_tensor_1d(ctx, GGML_TYPE_F16, c.n_kv), 0.0f);
    ggml_tensor * sel  = ggml_top_k_mask(ctx, keep, top_k, score, pool, tail);
    sel = ggml_reshape_4d(ctx, sel, c.n_kv, c.T, 1, 1);
    ggml_tensor * out = ggml_flash_attn_ext(ctx, q, k, v, sel, scale, 0.0f, 0.0f);
    ggml_flash_attn_ext_set_n_kv_max(out, n_sel);
    ggml_prec_set_acc(out, GGML_PREC_F32);
    return out;
}

graph_run run_graph(ggml_backend_t backend, const dec_case & c, const inputs & in, bool direct, int n_warmup, int n_iters) {
    ggml_init_params ip = { ggml_tensor_overhead()*64 + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * leafs[7] = {};
    ggml_tensor * out = build_op(ctx, c, direct, leafs);
    if (out == nullptr) {
        fail(c.name, "ggml_qwen4_try_qsa_dec returned nullptr");
    }
    if (!ggml_backend_supports_op(backend, out)) {
        fail(c.name, direct ? "the direct op is not supported" : "the reference FA op is not supported");
    }
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);

    ggml_backend_tensor_set(leafs[0], in.q.data(),     0, ggml_nbytes(leafs[0]));
    ggml_backend_tensor_set(leafs[1], in.k.data(),     0, ggml_nbytes(leafs[1]));
    ggml_backend_tensor_set(leafs[2], in.v.data(),     0, ggml_nbytes(leafs[2]));
    ggml_backend_tensor_set(leafs[3], in.pool.data(),  0, ggml_nbytes(leafs[3]));
    if (c.n_tail > 0) {
        ggml_backend_tensor_set(leafs[4], in.tail.data(), 0, ggml_nbytes(leafs[4]));
    }
    ggml_backend_tensor_set(leafs[5], in.top_k.data(), 0, ggml_nbytes(leafs[5]));
    if (leafs[6]) {
        ggml_backend_tensor_set(leafs[6], in.score.data(), 0, ggml_nbytes(leafs[6]));
    }

    for (int i = 0; i < n_warmup; ++i) {
        ggml_backend_graph_compute(backend, gf);
    }
    ggml_backend_synchronize(backend);
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < n_iters; ++i) {
        ggml_backend_graph_compute(backend, gf);
    }
    ggml_backend_synchronize(backend);
    const auto t1 = std::chrono::steady_clock::now();

    graph_run r;
    r.ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / std::max(1, n_iters);
    r.out.resize(ggml_nelements(out));
    ggml_backend_tensor_get(out, r.out.data(), 0, ggml_nbytes(out));
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return r;
}

// the op must exist and the device must refuse it, or (want_op == false) ggml_qwen4_try_qsa_dec must refuse it
void check_refused(ggml_backend_dev_t dev, const char * name, int T, int n_kv, int n_head_kv, int gqa, ggml_type kv_type,
        int n_stream, int kpool, int n_top, int n_tail, bool want_op) {
    ggml_init_params ip = { ggml_tensor_overhead()*32, nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    const int n_pool = std::max(n_top, n_kv / kpool);
    ggml_tensor * q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 256, gqa*n_head_kv, T, n_stream);
    ggml_tensor * k = ggml_new_tensor_4d(ctx, kv_type, 256, n_head_kv, n_kv, n_stream);
    ggml_tensor * v = ggml_new_tensor_4d(ctx, kv_type, 256, n_head_kv, n_kv, n_stream);
    q = ggml_permute(ctx, q, 0, 2, 1, 3);
    k = ggml_permute(ctx, k, 0, 2, 1, 3);
    v = ggml_permute(ctx, v, 0, 2, 1, 3);
    ggml_tensor * pool  = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, kpool, n_pool);
    ggml_tensor * tail  = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_tail, T*n_stream);
    ggml_tensor * top_k = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_top, T*n_stream);
    ggml_tensor * score = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_pool, T*n_stream);
    ggml_tensor * op = ggml_qwen4_try_qsa_dec(ctx, q, k, v, pool, tail, top_k, score, kpool*n_top + n_tail, 1.0f/16.0f);
    if (want_op) {
        if (op == nullptr) {
            fail(name, "ggml_qwen4_try_qsa_dec refused a shape that the device should refuse");
        }
        if (ggml_backend_dev_supports_op(dev, op)) {
            fail(name, "the device supports a shape that hip.fasparse_dec does not take");
        }
    } else if (op != nullptr) {
        fail(name, "ggml_qwen4_try_qsa_dec accepted an unsupported layout");
    }
    std::printf("PASS refuse %-28s\n", name);
    ggml_free(ctx);
}

} // namespace

int main(int argc, char ** argv) {
    // line-buffered: each line is one write, so it stays whole in a log that also takes stderr
    setvbuf(stdout, nullptr, _IOLBF, 0);
    if (argc < 2) {
        std::fprintf(stderr, "usage: hip-qsa-dec ABS_LIBDIR [--bench]\n");
        return 2;
    }
    const bool bench = argc > 2 && std::strcmp(argv[2], "--bench") == 0;
    unsetenv("GGML_KPERF_OFF");
    setenv("GGML_KPERF_TRACE", "hip.fasparse_dec,qwen4.qsa_dec_direct", 1);
    ggml_log_set(log_cb, nullptr);
    ggml_kperf_set_model("qwen4exp");

    ggml_backend_load_all_from_path(argv[1]);
    ggml_backend_dev_t dev = nullptr;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t d = ggml_backend_dev_get(i);
        const auto t = ggml_backend_dev_type(d);
        if (t == GGML_BACKEND_DEVICE_TYPE_GPU || t == GGML_BACKEND_DEVICE_TYPE_IGPU) {
            dev = d;
            break;
        }
    }
    if (dev == nullptr) {
        fail("init", "no GPU backend");
    }
    ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);

    const ggml_type Q8 = GGML_TYPE_Q8_0;
    const ggml_type F16 = GGML_TYPE_F16;
    const std::vector<dec_case> cases = {
        // name                    T  n_kv    nhkv type kp n_pool n_top tail layout             score  vis   edge   empty
        { "t1_q8_4352_ordered",    1, 4352,   2,   Q8,  4, 1088,  512,  3,   layout::ordered,   true,  512,  false, false },
        { "t1_q8_4352_short",      1, 4352,   2,   Q8,  4, 1088,  512,  3,   layout::ordered,   true,  300,  false, false },
        { "t1_q8_5003_edge",       1, 5003,   2,   Q8,  4, 1250,  512,  3,   layout::ordered,   true,  512,  true,  false },
        { "t1_f16_5003_shuffled",  1, 5003,   2,   F16, 4, 1250,  512,  3,   layout::shuffled,  true,  512,  true,  false },
        { "t1_q8_32k_noscore",     1, 32768,  2,   Q8,  4, 8192,  512,  3,   layout::ordered,   false, 400,  true,  false },
        { "t1_q8_32k_nh4",         1, 32768,  4,   Q8,  4, 8192,  512,  3,   layout::shuffled,  true,  512,  false, false },
        { "t1_q8_32k_kpool3",      1, 32771,  2,   Q8,  3, 10922, 512,  2,   layout::shuffled,  true,  512,  true,  false },
        { "t1_q8_32k_kpool9",      1, 32768,  2,   Q8,  9, 3640,  200,  8,   layout::ordered,   true,  200,  true,  false },
        { "t1_q8_32k_empty",       1, 32768,  2,   Q8,  4, 8192,  512,  3,   layout::ordered,   true,  512,  false, true  },
        { "t1_q8_200960",          1, 200960, 2,   Q8,  4, 50240, 512,  3,   layout::ordered,   true,  512,  false, false },
        { "t1_q8_200960_shuffled", 1, 200960, 2,   Q8,  4, 50240, 512,  3,   layout::shuffled,  true,  512,  true,  false },
        { "t1_q8_262144",          1, 262144, 2,   Q8,  4, 65536, 512,  3,   layout::ordered,   true,  512,  false, false },
        { "t1_q8_300003_2pass",    1, 300003, 2,   Q8,  4, 75000, 512,  3,   layout::ordered,   true,  512,  true,  false },
        { "t1_q8_600000_3pass",    1, 600000, 2,   Q8,  4, 149999, 512, 3,   layout::shuffled,  true,  512,  false, false },
        { "t2_q8_4352_two_seq",    2, 4352,   2,   Q8,  4, 1088,  512,  3,   layout::two_seq,   true,  512,  false, false },
        { "t2_f16_32k_edge",       2, 32768,  2,   F16, 4, 8192,  512,  3,   layout::shuffled,  true,  512,  true,  false },
        { "t3_q8_32k_two_seq",     3, 32768,  2,   Q8,  4, 8192,  512,  3,   layout::two_seq,   false, 512,  true,  false },
        { "t4_q8_32k",             4, 32768,  2,   Q8,  4, 8192,  512,  3,   layout::ordered,   true,  512,  false, false },
        { "t4_q8_200960_shuffled", 4, 200960, 2,   Q8,  4, 50240, 512,  3,   layout::shuffled,  true,  512,  true,  false },
        { "t4_q8_200960_two_seq",  4, 200960, 2,   Q8,  4, 50240, 512,  3,   layout::two_seq,   true,  512,  true,  false },
        { "t4_q8_32k_empty",       4, 32768,  2,   Q8,  4, 8192,  512,  3,   layout::two_seq,   false, 512,  false, true  },
        { "t4_q8_300003_2pass",    4, 300003, 2,   Q8,  4, 75000, 512,  3,   layout::two_seq,   true,  512,  true,  false },
        { "t4_q8_32k_ntop1100",    4, 32768,  2,   Q8,  4, 8191,  1100, 3,   layout::shuffled,  true,  1100, true,  false }, // 4412 jobs: some not kept in registers
        // T = 4 through three bitmap passes, and no tail cells
        { "t4_q8_600000_3pass",    4, 600000, 2,   Q8,  4, 149999, 512, 3,   layout::two_seq,   true,  512,  true,  false },
        { "t1_q8_32k_ntail0",      1, 32768,  2,   Q8,  4, 8192,  512,  0,   layout::ordered,   true,  512,  false, false },
        { "t4_q8_32k_ntail0",      4, 32768,  2,   Q8,  4, 8192,  512,  0,   layout::shuffled,  true,  512,  true,  false },
    };

    int n_case = 0;
    for (const dec_case & c : cases) {
        const inputs in = make_inputs(c, 1234u + 17u*n_case++);

        const int ref0 = g_ref_hits, dec0 = g_dec_hits;
        const graph_run ref = run_graph(backend, c, in, false, 0, 1);
        if (g_ref_hits != ref0 + 1 || g_dec_hits != dec0) {
            fail(c.name, "the reference graph did not take hip.fasparse_dec exactly once");
        }
        const graph_run dec = run_graph(backend, c, in, true, 0, 1);
        if (g_dec_hits != dec0 + 1 || g_ref_hits != ref0 + 1) {
            fail(c.name, "the direct op did not take qwen4.qsa_dec_direct exactly once");
        }
        if (ref.out.size() != dec.out.size()) {
            fail(c.name, "output sizes differ");
        }
        size_t n_diff = 0, n_nan = 0;
        for (size_t j = 0; j < ref.out.size(); ++j) {
            uint32_t a, b;
            std::memcpy(&a, &ref.out[j], 4);
            std::memcpy(&b, &dec.out[j], 4);
            n_diff += a != b;
            n_nan  += std::isnan(ref.out[j]);
        }
        std::printf("%s case  %-28s: %zu values, %zu bit differences, %zu NaN in the reference\n",
            n_diff == 0 ? "PASS" : "FAIL", c.name, ref.out.size(), n_diff, n_nan);
        if (n_diff != 0) {
            fail(c.name, "not bit-exact against the reference");
        }
        if (!c.empty && n_nan != 0) {
            fail(c.name, "NaN in a case with kept cells");
        }
    }

    // shapes that hip.fasparse_dec does not take keep the reference graph
    check_refused(dev, "shallow_4096_lt_2n_sel",  1, 4096,   2, 8, Q8, 1, 4, 512, 3, true);
    check_refused(dev, "two_streams",             1, 32768,  2, 8, Q8, 2, 4, 512, 3, true);
    check_refused(dev, "t5",                      5, 32768,  2, 8, Q8, 1, 4, 512, 3, false);
    check_refused(dev, "gqa4",                    1, 32768,  4, 4, Q8, 1, 4, 512, 3, false);
    check_refused(dev, "kv_f32",                  1, 32768,  2, 8, GGML_TYPE_F32, 1, 4, 512, 3, false);

    if (bench) {
        std::printf("\n=== latency: reference (fill + top_k_mask + hip.fasparse_dec) vs qwen4.qsa_dec_direct, one attention op ===\n");
        const std::vector<dec_case> bcases = {
            { "b_t1_32k",   1, 32768,  2, Q8, 4, 8192,  512, 3, layout::ordered, true, 512, false, false },
            { "b_t1_105k",  1, 107520, 2, Q8, 4, 26880, 512, 3, layout::ordered, true, 512, false, false },
            { "b_t1_200960",1, 200960, 2, Q8, 4, 50240, 512, 3, layout::ordered, true, 512, false, false },
            { "b_t4_200960",4, 200960, 2, Q8, 4, 50240, 512, 3, layout::ordered, true, 512, false, false },
        };
        for (const dec_case & c : bcases) {
            const inputs in = make_inputs(c, 99u);
            const graph_run r = run_graph(backend, c, in, false, 20, 200);
            const graph_run d = run_graph(backend, c, in, true, 20, 200);
            std::printf("  %-12s ref %8.1f us  direct %8.1f us  saved %7.1f us\n", c.name, 1e3*r.ms, 1e3*d.ms, 1e3*(r.ms - d.ms));
        }
    }

    ggml_backend_free(backend);
    std::printf("ALL %zu CASES PASSED\n", cases.size());
    return 0;
}
