// Fixture for qwen35moe.upq8 (ggml/src/ggml-cuda/q35moe-exptail.cuh): in a prompt ubatch the up product of the routed experts writes the Q8_1 copy of SwiGLU(gate, up) that the down product reads, not its F32 output, and no SwiGLU kernel runs.
// Every case builds the nodes gate, up, SwiGLU (marked as the graph code of qwen35moe marks it) and down, and a reference graph.
// In the reference the SwiGLU output has a second reader and down reads another ids tensor with the same values, so it runs the stock SwiGLU kernel and quantize_mmq_q8_1.
// The down outputs must have the same bits.
// Cases in which the up product must write its F32 output (then only qwen35moe.gluq8 applies): the up output is read back (and compared), a second node reads it, it is also the gate, the down product reads another ids tensor.
// "a second node reads the up output" is refused by the use count of the up node alone. "the up output is also the gate" is refused by the use count too (the SwiGLU counts as two uses), before the test that the gate is another node: the case pins the result, not that test.
// Weight types: up and gate Q4_K, Q5_K, Q6_K; down Q5_K (Q8_1 blocks with sums) and Q6_K (blocks without sums).
// The entry has no kernel for a Q6_K up product: its cases expect no Q35MOE_UPQ8_HIT line and the same bits.
// Token 3 of every case is all zero: its SwiGLU values are zero, the scale of their Q8_1 groups is not finite in the stock kernel.
// Before a graph runs, the memory of all its nodes is filled with NaN, so a node that reads an output that was not written gives other bits.
// The fixture sets GGML_KPERF_TRACE and counts the Q35MOE_UPQ8_HIT and Q35MOE_GLUQ8_HIT lines: the expected number with the entries on, none in the reference graphs.
// "hash" covers all results; it must be the same with the entries on and off, and with qwen35moe.qshare, idshare or mmids off (the products then make their own column lists).
//   [GGML_KPERF_OFF=qwen35moe.upq8] q35moe-hip-upq8 ABS_LIBDIR [BACKEND [N_TOKENS...]]
// BACKEND (default ROCm0): with CPU the fixture only checks its own graphs against their references (give it small token counts).
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-kperf.h"
#include "ggml-q35moe-ffn.h"
#include "ggml-qwen4-prefill.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <string>
#include <utility>
#include <vector>

constexpr int N      = 2048;
constexpr int N_FF   = 512;
constexpr int N_EXP  = 256;
constexpr int N_USED = 8;

static void check(bool ok, const char * what) {
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", what); std::exit(1); }
}

// counts of the log lines of the backend since the last reset
static int g_up  = 0;
static int g_glu = 0;

static void log_callback(ggml_log_level level, const char * text, void *) {
    if (std::strstr(text, "Q35MOE_UPQ8_HIT")) {
        g_up++;
        return;
    }
    if (std::strstr(text, "Q35MOE_GLUQ8_HIT")) {
        g_glu++;
        return;
    }
    if (level != GGML_LOG_LEVEL_DEBUG) {
        std::fputs(text, stderr);
    }
}

// random blocks of a K-quant type: random bytes with scales of a sane size
static std::vector<char> random_weight(ggml_type type, size_t nbytes, std::mt19937_64 & rng) {
    std::vector<char> buf(nbytes);
    for (size_t i = 0; i + 8 <= nbytes; i += 8) {
        const uint64_t v = rng();
        std::memcpy(buf.data() + i, &v, 8);
    }
    std::uniform_real_distribution<float> ud(0.5f, 1.5f);
    const size_t bs = ggml_type_size(type);
    auto put = [&](size_t offs, float v) {
        const ggml_fp16_t h = ggml_fp32_to_fp16((rng() & 1) ? v : -v);
        std::memcpy(buf.data() + offs, &h, sizeof(h));
    };
    for (size_t b = 0; b + bs <= nbytes; b += bs) {
        switch (type) {
            case GGML_TYPE_Q4_K: put(b, 1.5e-4f*ud(rng)); put(b + 2, 1e-3f*ud(rng)); break;
            case GGML_TYPE_Q5_K: put(b, 1e-4f*ud(rng));   put(b + 2, 1e-3f*ud(rng)); break;
            case GGML_TYPE_Q6_K: put(b + bs - 2, 2e-5f*ud(rng)); break;
            default: check(false, "weight type");
        }
    }
    return buf;
}

// gate, up and down of one type each
struct weights {
    ggml_type     type_up;
    ggml_type     type_down;
    ggml_tensor * up;
    ggml_tensor * gate;
    ggml_tensor * down;
};

struct model {
    ggml_backend_t be;
    ggml_backend_t cpu;
};

// a graph with its inputs and outputs
struct graph {
    ggml_context * c;
    ggml_cgraph *  gf;
    std::vector<std::pair<ggml_tensor *, std::vector<float>>>   in_f32;
    std::vector<std::pair<ggml_tensor *, std::vector<int32_t>>> in_i32;
    std::vector<ggml_tensor *> outputs;

    graph() {
        c  = ggml_init({64*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true});
        gf = ggml_new_graph(c);
    }
    ~graph() { ggml_free(c); }

    // a computed tensor with the values of an input, one activation per token
    ggml_tensor * x3(const std::vector<float> & data, int64_t n) {
        ggml_tensor * t = ggml_new_tensor_2d(c, GGML_TYPE_F32, N, n);
        ggml_set_input(t);
        in_f32.emplace_back(t, data);
        return ggml_reshape_3d(c, ggml_dup(c, t), N, 1, n);
    }
    ggml_tensor * in_ids(const std::vector<int32_t> & data) {
        ggml_tensor * t = ggml_new_tensor_2d(c, GGML_TYPE_I32, N_USED, data.size()/N_USED);
        ggml_set_input(t);
        in_i32.emplace_back(t, data);
        return t;
    }
    void out(ggml_tensor * t) {
        ggml_set_output(t);
        ggml_build_forward_expand(gf, t);
        outputs.push_back(t);
    }
    void step(ggml_tensor * t) {
        ggml_build_forward_expand(gf, t);
    }
};

// runs the graph through the scheduler as llama.cpp does
static std::vector<float> run(const model & m, graph & g) {
    ggml_backend_t backends[2] = { m.be, m.cpu };
    ggml_backend_sched_t sched = ggml_backend_sched_new(backends, nullptr, m.be == m.cpu ? 1 : 2, 512, false, true);
    check(sched && ggml_backend_sched_alloc_graph(sched, g.gf), "alloc");
    // no node may read values that an earlier graph left in the compute buffer, or an output that the fused step does not write
    for (int i = 0; i < ggml_graph_n_nodes(g.gf); ++i) {
        ggml_tensor * t = ggml_graph_node(g.gf, i);
        if (t->view_src == nullptr && t->data != nullptr && t->buffer != nullptr) {
            ggml_backend_tensor_memset(t, 0xff, 0, ggml_nbytes(t));
        }
    }
    for (auto & [t, data] : g.in_f32) {
        ggml_backend_tensor_set(t, data.data(), 0, data.size()*sizeof(float));
    }
    for (auto & [t, data] : g.in_i32) {
        ggml_backend_tensor_set(t, data.data(), 0, data.size()*sizeof(int32_t));
    }
    check(ggml_backend_sched_graph_compute(sched, g.gf) == GGML_STATUS_SUCCESS, "compute");
    std::vector<float> res;
    for (ggml_tensor * t : g.outputs) {
        const size_t n = ggml_nelements(t);
        const size_t o = res.size();
        res.resize(o + n);
        ggml_backend_tensor_get(t, res.data() + o, 0, n*sizeof(float));
    }
    ggml_backend_sched_free(sched);
    return res;
}

// the values of one case
struct data {
    int64_t n; // tokens
    std::vector<float>   x, z; // [N, n]
    std::vector<int32_t> sel;  // [N_USED, n]
};

struct test_case {
    const char * name;
    int          up;  // up products that write the Q8_1 copy in the graph of the case with the entries on
    int          glu; // SwiGLU nodes that run with their down product there
    std::function<void(graph &, const weights &, const data &, bool)> build;
};

// reference: the stock SwiGLU kernel and the stock quantization of the down product
static void reference_tail(graph & g, const weights & w, const data & d, ggml_tensor * glu) {
    g.step(ggml_scale(g.c, glu, 1.0f));
    g.out(ggml_mul_mat_id(g.c, w.down, glu, g.in_ids(d.sel)));
}

static const test_case cases[] = {
    { "gate, up, SwiGLU, down", 1, 1, [](graph & g, const weights & w, const data & d, bool fused) {
        ggml_tensor * x   = g.x3(d.x, d.n);
        ggml_tensor * ids = g.in_ids(d.sel);
        ggml_tensor * up   = ggml_mul_mat_id(g.c, w.up, x, ids);
        ggml_tensor * gate = ggml_mul_mat_id(g.c, w.gate, x, ids);
        ggml_tensor * glu  = ggml_swiglu_split(g.c, gate, up);
        ggml_q35moe_fuse_mark(glu);
        if (fused) {
            g.out(ggml_mul_mat_id(g.c, w.down, glu, ids));
        } else {
            reference_tail(g, w, d, glu);
        }
    } },
    { "gate of another input", 1, 1, [](graph & g, const weights & w, const data & d, bool fused) {
        ggml_tensor * ids = g.in_ids(d.sel);
        ggml_tensor * up   = ggml_mul_mat_id(g.c, w.up, g.x3(d.x, d.n), ids);
        ggml_tensor * gate = ggml_mul_mat_id(g.c, w.gate, g.x3(d.z, d.n), ids);
        ggml_tensor * glu  = ggml_swiglu_split(g.c, gate, up);
        ggml_q35moe_fuse_mark(glu);
        if (fused) {
            g.out(ggml_mul_mat_id(g.c, w.down, glu, ids));
        } else {
            reference_tail(g, w, d, glu);
        }
    } },
    { "the up output is read back", 0, 1, [](graph & g, const weights & w, const data & d, bool fused) {
        ggml_tensor * x   = g.x3(d.x, d.n);
        ggml_tensor * ids = g.in_ids(d.sel);
        ggml_tensor * up   = ggml_mul_mat_id(g.c, w.up, x, ids);
        ggml_tensor * gate = ggml_mul_mat_id(g.c, w.gate, x, ids);
        ggml_tensor * glu  = ggml_swiglu_split(g.c, gate, up);
        ggml_q35moe_fuse_mark(glu);
        if (fused) {
            g.out(ggml_mul_mat_id(g.c, w.down, glu, ids));
        } else {
            reference_tail(g, w, d, glu);
        }
        g.out(up);
    } },
    { "a second node reads the up output", 0, 1, [](graph & g, const weights & w, const data & d, bool fused) {
        ggml_tensor * x   = g.x3(d.x, d.n);
        ggml_tensor * ids = g.in_ids(d.sel);
        ggml_tensor * up   = ggml_mul_mat_id(g.c, w.up, x, ids);
        ggml_tensor * gate = ggml_mul_mat_id(g.c, w.gate, x, ids);
        ggml_tensor * glu  = ggml_swiglu_split(g.c, gate, up);
        ggml_q35moe_fuse_mark(glu);
        if (fused) {
            g.out(ggml_mul_mat_id(g.c, w.down, glu, ids));
        } else {
            reference_tail(g, w, d, glu);
        }
        // the up output is not a graph output, the node that reads it is one
        g.out(ggml_scale(g.c, up, 2.0f));
    } },
    { "the up output is also the gate", 0, 1, [](graph & g, const weights & w, const data & d, bool fused) {
        ggml_tensor * ids = g.in_ids(d.sel);
        ggml_tensor * up  = ggml_mul_mat_id(g.c, w.up, g.x3(d.x, d.n), ids);
        ggml_tensor * glu = ggml_swiglu_split(g.c, up, up);
        ggml_q35moe_fuse_mark(glu);
        if (fused) {
            g.out(ggml_mul_mat_id(g.c, w.down, glu, ids));
        } else {
            reference_tail(g, w, d, glu);
        }
    } },
    { "down reads another ids tensor", 0, 1, [](graph & g, const weights & w, const data & d, bool fused) {
        ggml_tensor * x   = g.x3(d.x, d.n);
        ggml_tensor * ids = g.in_ids(d.sel);
        ggml_tensor * up   = ggml_mul_mat_id(g.c, w.up, x, ids);
        ggml_tensor * gate = ggml_mul_mat_id(g.c, w.gate, x, ids);
        ggml_tensor * glu  = ggml_swiglu_split(g.c, gate, up);
        ggml_q35moe_fuse_mark(glu);
        if (fused) {
            g.out(ggml_mul_mat_id(g.c, w.down, glu, g.in_ids(d.sel)));
        } else {
            reference_tail(g, w, d, glu);
        }
    } },
    { "SwiGLU not marked", 0, 0, [](graph & g, const weights & w, const data & d, bool fused) {
        ggml_tensor * x   = g.x3(d.x, d.n);
        ggml_tensor * ids = g.in_ids(d.sel);
        ggml_tensor * up   = ggml_mul_mat_id(g.c, w.up, x, ids);
        ggml_tensor * gate = ggml_mul_mat_id(g.c, w.gate, x, ids);
        ggml_tensor * glu  = ggml_swiglu_split(g.c, gate, up);
        if (fused) {
            g.out(ggml_mul_mat_id(g.c, w.down, glu, ids));
        } else {
            reference_tail(g, w, d, glu);
        }
    } },
};

// The ordinary GLUQ8 mark alone must not opt other architectures into the Qwen4 kernel.
static void check_down_q6() {
    ggml_tensor w = {}, glu = {}, down = {};
    w.type = GGML_TYPE_Q6_K;
    w.ne[0] = 512;
    w.ne[1] = 2048;
    w.ne[2] = 256;
    w.ne[3] = 1;
    glu.op = GGML_OP_GLU;
    down.op = GGML_OP_MUL_MAT_ID;
    down.src[0] = &w;
    down.src[1] = &glu;
    down.ne[2] = 2048;
    auto allowed = [&]() { return ggml_qwen4_down_q6_site(&down, true, true); };
    check(!allowed(), "unmarked Down");
    ggml_q35moe_fuse_mark(&glu);
    check(!allowed(), "generic GLUQ8");
    ggml_q35moe_fuse_mark_entry(&glu, GGML_KPERF_QWEN4_DOWN_Q6);
    check(allowed(), "Qwen4 Q6 Down");
    for (int n : { 1, 8, 9, 63, 64, 65, 128, 255, 256, 257, 512, 1023, 1024, 1025, 2047, 2048, 2049 }) {
        down.ne[2] = n;
        check(allowed() == (n >= 64 && n <= 2048), "Down token range");
        check(!ggml_qwen4_down_q6_site(&down, false, true), "Down requires UPQ8");
        check(!ggml_qwen4_down_q6_site(&down, true, false), "Down requires shared lists");
    }
    down.ne[2] = 1024;
    w.type = GGML_TYPE_Q5_K;
    check(!allowed(), "Q5 Down");
    w.type = GGML_TYPE_Q6_K;
    for (int i = 0; i < 4; ++i) {
        ++w.ne[i];
        check(!allowed(), "weight shape");
        --w.ne[i];
    }
    down.op = GGML_OP_MUL_MAT;
    check(!allowed(), "dense Down");
    down.op = GGML_OP_MUL_MAT_ID;
    glu.op = GGML_OP_MUL;
    check(!allowed(), "non-GLU");
    puts("Qwen4 Q6 Down guard PASS");
}

int main(int argc, char ** argv) {
    if (argc == 2 && !std::strcmp(argv[1], "--down-q6-guard")) {
        check_down_q6();
        return 0;
    }
    check(argc >= 2, "usage: q35moe-hip-upq8 ABS_LIBDIR [BACKEND [N_TOKENS...]]");
    setenv("GGML_KPERF_TRACE", "qwen35moe.upq8,qwen35moe.gluq8", 1);
    ggml_kperf_set_model("qwen35moe");
    const bool on_cpu = argc >= 3 && std::strcmp(argv[2], "CPU") == 0;
    const bool on_up  = ggml_kperf_on(GGML_KPERF_QWEN35MOE_UPQ8) && !on_cpu;
    const bool on_glu = ggml_kperf_on(GGML_KPERF_QWEN35MOE_GLUQ8) && !on_cpu;

    ggml_log_set(log_callback, nullptr);
    ggml_backend_load_all_from_path(argv[1]);
    model m;
    m.cpu = ggml_backend_init_by_name("CPU", nullptr);
    m.be  = on_cpu ? m.cpu : ggml_backend_init_by_name(argc >= 3 ? argv[2] : "ROCm0", nullptr);
    check(m.be && m.cpu, "backends");

    // the pairs of Qwen3.6-35B-A3B-UD-Q4_K_XL (Q4_K with Q5_K, Q4_K and Q5_K with Q6_K) and a Q6_K up
    static const ggml_type pairs[][2] = {
        { GGML_TYPE_Q4_K, GGML_TYPE_Q5_K }, { GGML_TYPE_Q4_K, GGML_TYPE_Q6_K }, { GGML_TYPE_Q5_K, GGML_TYPE_Q6_K }, { GGML_TYPE_Q6_K, GGML_TYPE_Q5_K },
    };
    std::mt19937_64 rng(512);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<int64_t> sizes = { 9, 100, 1024, 65, 1021, 8 };
    if (argc > 3) {
        sizes.clear();
        for (int i = 3; i < argc; ++i) {
            sizes.push_back(std::atoll(argv[i]));
            check(sizes.back() >= 4, "N_TOKENS must be 4 or more");
        }
    }
    uint64_t hash    = 0xcbf29ce484222325ull;
    long     n_diff  = 0;
    long     n_count = 0;
    for (const auto & pair : pairs) {
        ggml_context * wctx = ggml_init({4*ggml_tensor_overhead(), nullptr, true});
        weights w;
        w.type_up   = pair[0];
        w.type_down = pair[1];
        w.up   = ggml_new_tensor_3d(wctx, w.type_up,   N,    N_FF, N_EXP);
        w.gate = ggml_new_tensor_3d(wctx, w.type_up,   N,    N_FF, N_EXP);
        w.down = ggml_new_tensor_3d(wctx, w.type_down, N_FF, N,    N_EXP);
        ggml_set_name(w.up,   "blk.0.ffn_up_exps.weight");
        ggml_set_name(w.gate, "blk.0.ffn_gate_exps.weight");
        ggml_set_name(w.down, "blk.0.ffn_down_exps.weight");
        ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors(wctx, m.be);
        check(wbuf != nullptr, "allocation");
        ggml_backend_buffer_set_usage(wbuf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        for (ggml_tensor * t : { w.up, w.gate, w.down }) {
            const std::vector<char> bytes = random_weight(t->type, ggml_nbytes(t), rng);
            ggml_backend_tensor_set(t, bytes.data(), 0, bytes.size());
        }

        for (const int64_t n : sizes) {
            data d;
            d.n = n;
            auto fill = [&](std::vector<float> & v) {
                v.resize(N*n);
                for (size_t i = 0; i < v.size(); ++i) {
                    // every token has its own size, token 3 is zero
                    const size_t tok = i/N;
                    v[i] = tok == 3 ? 0.0f : (0.2f + 0.1f*(tok % 7))*nd(rng);
                }
            };
            fill(d.x);
            fill(d.z);
            d.sel.resize(N_USED*n);
            for (int64_t t = 0; t < n; ++t) {
                // N_USED different experts per token; half of them from 12 experts, so that an expert has from a few columns to several tiles
                for (int i = 0; i < N_USED; ++i) {
                    bool again = true;
                    while (again) {
                        d.sel[t*N_USED + i] = (int32_t) (i < N_USED/2 ? 21*(rng() % 12) : rng() % N_EXP);
                        again = false;
                        for (int j = 0; j < i; ++j) { again = again || d.sel[t*N_USED + j] == d.sel[t*N_USED + i]; }
                    }
                }
            }

            for (const test_case & tc : cases) {
                graph ref;
                tc.build(ref, w, d, false);
                g_up = g_glu = 0;
                const std::vector<float> want = run(m, ref);
                const int up_ref = g_up, glu_ref = g_glu;

                graph fused;
                tc.build(fused, w, d, true);
                g_up = g_glu = 0;
                const std::vector<float> got = run(m, fused);
                const int up = g_up, glu = g_glu;

                check(want.size() == got.size() && !got.empty(), "result size");
                long diff = 0, first = -1;
                for (size_t i = 0; i < got.size(); ++i) {
                    check(std::isfinite(got[i]) && std::isfinite(want[i]), "finite");
                    if (std::memcmp(&got[i], &want[i], sizeof(float)) != 0) {
                        first = first < 0 ? (long) i : first;
                        diff++;
                    }
                }
                for (size_t i = 0; i < got.size()*sizeof(float); ++i) {
                    hash = (hash ^ ((const unsigned char *) got.data())[i])*0x100000001b3ull;
                }
                // a ubatch of up to 8 tokens takes the vector kernels
                const bool mmq     = n > 8;
                const int  e_glu   = on_glu && mmq ? tc.glu : 0;
                // no kernel for a Q6_K up product
                const bool up_type = w.type_up == GGML_TYPE_Q4_K || w.type_up == GGML_TYPE_Q5_K;
                const int  e_up    = on_up && on_glu && mmq && up_type ? tc.up : 0;
                // the reference of "SwiGLU not marked" has no mark either; the other references have a second reader of the SwiGLU output
                const bool count_ok = up == e_up && glu == e_glu && up_ref == 0 && glu_ref == 0;
                std::printf("%s up %s down, %4lld tokens, %s: %ld/%zu differ, upq8 %d (expected %d), gluq8 %d (expected %d), in the reference %d and %d%s",
                    ggml_type_name(w.type_up), ggml_type_name(w.type_down), (long long) n, tc.name, diff, got.size(), up, e_up, glu, e_glu, up_ref, glu_ref,
                    count_ok ? "" : " COUNT");
                if (first >= 0) {
                    std::printf(", first at %ld: %a reference, %a fused", first, want[first], got[first]);
                }
                std::printf("\n");
                n_diff  += diff;
                n_count += !count_ok;
            }
        }
        ggml_backend_buffer_free(wbuf);
        ggml_free(wctx);
    }
    std::printf("hash %016llx\n", (unsigned long long) hash);
    check(n_diff == 0, "a graph differs from its reference");
    check(n_count == 0, "unexpected number of up products that wrote the Q8_1 copy");
    std::printf("PASS upq8 %s, gluq8 %s\n", on_up ? "on" : "off", on_glu ? "on" : "off");
    if (m.be != m.cpu) {
        ggml_backend_free(m.be);
    }
    ggml_backend_free(m.cpu);
    return 0;
}
