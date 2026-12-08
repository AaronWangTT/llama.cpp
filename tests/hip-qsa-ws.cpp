// Standalone gfx1103 GPU fixture for qwen4.qsa_ws_alloc: qwen4.qsa_indexer_topk and qwen4.qsa_pfattn with the workspace behind
// their output (the flag that the op gets when it is made, granted by the HIP buffer when it allocates the op) against the same op
// with the workspace from the memory pool (the flag cleared before the allocation):
//   - the top-k rows are equal, or only permute the boundary slots that an LDS atomic orders (as in hip-qsa-indexer);
//     the attention output is equal bit for bit;
//   - the allocation size is the output, the alignment of the workspace and the workspace of the launch (QWEN4_QSA_WS_HIT lines of
//     GGML_KPERF_TRACE=qwen4.qsa_ws_alloc, which this program adds); for the top-k the size is also computed here;
//   - the allocation grants the workspace (flag 2); an op whose flag is set after the allocation (flag 1, not granted) takes the pool
//     although the buffer has room behind it (QWEN4_QSA_WS_MISS);
//   - a source with a zero dimension gives no workspace: the allocation is the output;
//   - a canary tensor right behind the op (larger than the workspace) keeps its contents: no write past the allocation;
//   - the chain top-k -> attention as libllama builds it, allocated by ggml-alloc, both ways;
//   - the workspace behind the output starts with old contents (the buffer filled with 0xFF, then with 0x00): the same results;
//   - HIP graphs (T 8 and 16, the shapes of multi-slot MTP verify batches): the same graph computed four times, the buffer refilled
//     before each; the second compute captures the graph, the third and fourth replay it (no QWEN4_QSA_WS line, the host code does not
//     run), every result equals the pool path;
//   - the other cases in which the launch takes the pool although the flag was granted (QWEN4_QSA_WS_MISS with the reason): the output
//     made a view after the allocation, and an allocation that ends at the end of its buffer and was sized for fewer pools than the
//     launch has (the op allocated with a smaller pool_cells view as its source); the top-k equals the pool path.
//     Not reachable: a launch workspace larger than the one of the allocation size of the same shapes (the allocation always counts the
//     parts of qwen4.qsa_topk_stream2).
//
//   hip-qsa-ws ABS_LIBDIR

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-kperf.h"
#include "ggml-qwen4-qsa.h"
#include "ggml-quants.h"

#include <algorithm>
#include <cinttypes>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

constexpr int64_t D_IDX  = 128;
constexpr int64_t N_IH   = 4;    // indexer heads
constexpr int64_t K_TOP  = 512;  // pools per token
constexpr int64_t KPOOL  = 4;
constexpr int64_t N_TAIL = 3;
constexpr int64_t DKQ    = 256;
constexpr int64_t N_HKV  = 2;
constexpr size_t  WS_ALIGN = 256;

int n_fail = 0;
ggml_backend_dev_t g_dev = nullptr;

void check(bool ok, const std::string & what) {
    printf("%s %s\n", ok ? "PASS" : "FAIL", what.c_str());
    n_fail += !ok;
}

struct ws_line {
    std::string name;
    bool   hit;
    size_t ws;
    size_t alloc;
    size_t nbytes;
    std::string text; // the whole line
};

std::vector<ws_line> g_lines;

void log_cb(ggml_log_level level, const char * text, void * user_data) {
    (void) level;
    (void) user_data;
    for (const char * tag : { "QWEN4_QSA_WS_HIT ", "QWEN4_QSA_WS_MISS " }) {
        const char * p = std::strstr(text, tag);
        if (p == nullptr) {
            continue;
        }
        char name[128] = {};
        ws_line l = {};
        if (std::sscanf(p + std::strlen(tag), "%127s ws=%zu alloc=%zu nbytes=%zu", name, &l.ws, &l.alloc, &l.nbytes) == 4) {
            l.name = name;
            l.hit  = tag[13] == 'H';
            l.text = p;
            g_lines.push_back(l);
        }
    }
    fputs(text, stderr);
}

const ws_line * find_line(const char * name) {
    for (auto it = g_lines.rbegin(); it != g_lines.rend(); ++it) {
        if (it->name == name) {
            return &*it;
        }
    }
    return nullptr;
}

void set_ws_flag(ggml_tensor * op, int slot, int32_t v) {
    op->op_params[slot] = v;
}

// the workspace of the top-k launch, as qwen4-qsa-indexer.cu lays it out (with the parts of qwen4.qsa_topk_stream2 when stream2)
size_t topk_ws(int64_t n_rows, int64_t n_pool, bool stream2) {
    auto pad = [](size_t x) { return (x + 255) / 256 * 256; };
    const size_t s_stride = (n_pool + 7) / 8 * 8;
    const size_t g_stride = stream2 ? (s_stride / 8 + 7) / 8 * 8 : 0;
    const size_t fb       = pad(n_rows * 4);
    return pad(n_rows * s_stride * 2) + pad(n_rows * g_stride * 2) + pad(n_rows * 4 * D_IDX * 2) + pad(n_rows * 16) +
        pad(n_pool * 8) + pad(n_rows * 8) + fb + (stream2 ? fb : 0) + 256;
}

// an upper bound of the attention workspace (qsa_pf_ws_layout with the Stream-K fixup meta of up to 1024 blocks)
size_t attn_ws_bound(int64_t T, int64_t n_kv) {
    auto pad = [](size_t x, size_t a) { return (x + a - 1) / a * a; };
    const size_t n_sel   = KPOOL*K_TOP + N_TAIL;
    const size_t n_tiles = size_t(T + 7) / 8;
    const size_t rows    = pad(std::min<size_t>(size_t(n_kv), 8*n_sel), 64);
    const size_t sort    = 8*n_sel > 7168 ? n_tiles * 2 * pad(8*n_sel, 64) * 4 : 0;
    return pad(n_tiles * rows * 4, 256) + pad(n_tiles * (rows / 64) * 64, 256) + pad(n_tiles * 4, 256) + pad(sort, 256) +
        pad(size_t(1024) * 64 * 130 * 8, 256);
}

ggml_backend_t open_hip(const char * libdir, ggml_backend_dev_t * out_dev) {
    ggml_backend_load_all_from_path(libdir);
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        const auto t = ggml_backend_dev_type(dev);
        if (t == GGML_BACKEND_DEVICE_TYPE_GPU || t == GGML_BACKEND_DEVICE_TYPE_IGPU) {
            *out_dev = dev;
            return ggml_backend_dev_init(dev, nullptr);
        }
    }
    fprintf(stderr, "FAIL: no GPU backend found in %s\n", libdir);
    std::exit(2);
}

std::vector<uint8_t> quant_rows(const std::vector<float> & f, int64_t row) {
    std::vector<uint8_t> out(f.size() / row * ggml_row_size(GGML_TYPE_Q8_0, row));
    for (size_t r = 0; r < f.size() / row; ++r) {
        quantize_row_q8_0_ref(f.data() + r * row, reinterpret_cast<block_q8_0 *>(out.data() + r * ggml_row_size(GGML_TYPE_Q8_0, row)), row);
    }
    return out;
}

// inputs of one case (what: 1 the indexer, 2 the attention): the indexer over n_pool pooled keys (one row each), the attention
// over n_kv = KPOOL*n_pool cells, pool p holds the cells KPOOL*p .. KPOOL*p + KPOOL-1
struct inputs {
    int64_t T;
    int64_t n_pool;
    int64_t n_kv;
    std::vector<float>   q_idx, w_idx;
    std::vector<uint8_t> k_idx;      // Q8_0 [2*D_IDX, n_pool]: the pooled keys are the second half of each row
    std::vector<int32_t> cells;      // [n_pool]
    std::vector<int32_t> range;      // [2, T]
    std::vector<float>   q;          // [DKQ, 8*N_HKV, T]
    std::vector<uint8_t> k, v;       // Q8_0 [DKQ, N_HKV, n_kv]
    std::vector<int32_t> pool_idxs;  // [KPOOL, n_pool]
    std::vector<int32_t> tail;       // [N_TAIL, T]
    std::vector<int32_t> top_k;      // [K_TOP, T]

    inputs(int64_t T, int64_t n_pool, uint32_t seed, int what) : T(T), n_pool(n_pool), n_kv(KPOOL*n_pool) {
        std::mt19937 rng(seed);
        std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
        std::uniform_real_distribution<float> wdist(0.05f, 0.25f);
        auto fill = [&](std::vector<float> & x, size_t n) { x.resize(n); for (float & e : x) e = dist(rng); };

        if (what & 1) {
            fill(q_idx, size_t(D_IDX) * N_IH * T);
            w_idx.resize(size_t(N_IH) * T);
            for (float & e : w_idx) e = wdist(rng);
            std::vector<float> kf;
            fill(kf, size_t(2*D_IDX) * n_pool);
            k_idx = quant_rows(kf, 2*D_IDX);
            cells.resize(n_pool);
            range.resize(2*T);
            for (int64_t p = 0; p < n_pool; ++p) {
                cells[p] = int32_t(p);
            }
            for (int64_t t = 0; t < T; ++t) {
                // the visible pools of token t: a causal end, the first ones hidden for odd tokens
                range[2*t + 0] = int32_t((t & 1) ? n_pool / 7 : 0);
                range[2*t + 1] = int32_t(n_pool - (T - 1 - t) / KPOOL - range[2*t + 0]);
            }
        }

        if (what & 2) {
            fill(q, size_t(DKQ) * 8 * N_HKV * T);
            std::vector<float> kvf;
            fill(kvf, size_t(DKQ) * N_HKV * n_kv);
            k = quant_rows(kvf, DKQ);
            fill(kvf, size_t(DKQ) * N_HKV * n_kv);
            v = quant_rows(kvf, DKQ);
            pool_idxs.resize(size_t(KPOOL) * n_pool);
            for (int64_t i = 0; i < KPOOL*n_pool; ++i) {
                pool_idxs[i] = int32_t(i);
            }
            tail.resize(size_t(N_TAIL) * T);
            top_k.resize(size_t(K_TOP) * T);
            for (int64_t t = 0; t < T; ++t) {
                for (int64_t e = 0; e < N_TAIL; ++e) {
                    tail[t*N_TAIL + e] = int32_t(n_kv - 1 - ((t + e) % 64));
                }
                const int64_t base = (t / 8) * 19 % n_pool;
                for (int64_t i = 0; i < K_TOP; ++i) {
                    const int64_t p = i < K_TOP*3/4 ? (base + i*7) % n_pool : (base + (t % 8)*131 + i*13) % n_pool;
                    top_k[t*K_TOP + i] = (i % 97 == 5) ? -1 : int32_t(p);
                }
            }
        }
    }
};

struct graph_io {
    ggml_context * ctx = nullptr;
    ggml_tensor * q_idx = nullptr, * k_idx = nullptr, * cells = nullptr, * w_idx = nullptr, * range = nullptr;
    ggml_tensor * q_in = nullptr, * k_in = nullptr, * v_in = nullptr, * pool_idxs = nullptr, * tail = nullptr, * top_k_in = nullptr;
    ggml_tensor * topk = nullptr;   // qwen4.qsa_indexer_topk
    ggml_tensor * attn = nullptr;   // qwen4.qsa_pfattn
    ggml_tensor * canary = nullptr; // made last: one buffer for all tensors puts it right behind the last op

    ~graph_io() {
        if (ctx) {
            ggml_free(ctx);
        }
    }
};

// what: 1 top-k alone, 2 attention alone (top_k from the host), 3 top-k -> attention; canary_bytes > 0: a canary tensor of that size
// made after the ops
void build(graph_io & g, const inputs & in, int what, size_t canary_bytes = 0) {
    ggml_init_params p = { ggml_tensor_overhead() * 64 + ggml_graph_overhead(), nullptr, true };
    g.ctx = ggml_init(p);
    ggml_context * ctx = g.ctx;
    const int64_t T = in.T;

    if (what & 1) {
        g.q_idx = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, D_IDX, N_IH, T, 1);
        g.k_idx = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, 2*D_IDX, in.n_pool);
        g.cells = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, in.n_pool);
        g.w_idx = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, N_IH, T, 1, 1);
        g.range = ggml_new_tensor_4d(ctx, GGML_TYPE_I32, 2, T, 1, 1);
        for (ggml_tensor * t : { g.q_idx, g.k_idx, g.cells, g.w_idx, g.range }) {
            ggml_set_input(t);
        }
        ggml_tensor * k_pool = ggml_view_2d(ctx, g.k_idx, D_IDX, in.n_pool, g.k_idx->nb[1], ggml_row_size(GGML_TYPE_Q8_0, D_IDX));
        g.topk = ggml_qwen4_try_qsa_indexer_topk(ctx, g.q_idx, k_pool, g.cells, g.w_idx, g.range, int32_t(K_TOP));
        GGML_ASSERT(g.topk != nullptr);
        ggml_set_name(g.topk, "ws_topk");
    }
    if (what & 2) {
        g.q_in      = ggml_new_tensor_4d(ctx, GGML_TYPE_F32,  DKQ, 8*N_HKV, T, 1);
        g.k_in      = ggml_new_tensor_4d(ctx, GGML_TYPE_Q8_0, DKQ, N_HKV, in.n_kv, 1);
        g.v_in      = ggml_new_tensor_4d(ctx, GGML_TYPE_Q8_0, DKQ, N_HKV, in.n_kv, 1);
        g.pool_idxs = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, KPOOL, in.n_pool);
        g.tail      = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, N_TAIL, T);
        for (ggml_tensor * t : { g.q_in, g.k_in, g.v_in, g.pool_idxs, g.tail }) {
            ggml_set_input(t);
        }
        ggml_tensor * top_k = nullptr;
        if (g.topk) {
            top_k = ggml_reshape_2d(ctx, g.topk, K_TOP, T);
        } else {
            g.top_k_in = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, K_TOP, T);
            ggml_set_input(g.top_k_in);
            top_k = g.top_k_in;
        }
        ggml_tensor * q = ggml_permute(ctx, g.q_in, 0, 2, 1, 3);
        ggml_tensor * k = ggml_permute(ctx, g.k_in, 0, 2, 1, 3);
        ggml_tensor * v = ggml_permute(ctx, g.v_in, 0, 2, 1, 3);
        g.attn = ggml_qwen4_try_qsa_pfattn(ctx, q, k, v, g.pool_idxs, g.tail, top_k, nullptr,
                int32_t(KPOOL*K_TOP + N_TAIL), 1.0f/std::sqrt(float(DKQ)));
        GGML_ASSERT(g.attn != nullptr);
        ggml_set_name(g.attn, "ws_attn");
    }
    if (canary_bytes > 0) {
        g.canary = ggml_new_tensor_1d(ctx, GGML_TYPE_I8, int64_t(canary_bytes));
        ggml_set_name(g.canary, "ws_canary");
    }
}

std::vector<uint8_t> canary_pattern(size_t n) {
    std::vector<uint8_t> v(n);
    for (size_t i = 0; i < n; ++i) {
        v[i] = uint8_t((i * 131 + (i >> 12) * 7 + 0x5A) & 0xFF);
    }
    return v;
}

// a canary larger than any workspace of the op, so that a workspace written behind an allocation without it would stay inside the
// buffer (the end-of-buffer check could not catch it) and land in the canary
size_t canary_size(const inputs & in, int what) {
    size_t ws = 0;
    if (what & 1) {
        ws = std::max(ws, topk_ws(in.T, in.n_pool, true));
    }
    if (what & 2) {
        ws = std::max(ws, attn_ws_bound(in.T, in.n_kv));
    }
    return ws + WS_ALIGN + (size_t(1) << 20);
}

void set_inputs(const graph_io & g, const inputs & in) {
    auto set = [](ggml_tensor * t, const void * d) { if (t) ggml_backend_tensor_set(t, d, 0, ggml_nbytes(t)); };
    set(g.q_idx, in.q_idx.data());
    set(g.k_idx, in.k_idx.data());
    set(g.cells, in.cells.data());
    set(g.w_idx, in.w_idx.data());
    set(g.range, in.range.data());
    set(g.q_in, in.q.data());
    set(g.k_in, in.k.data());
    set(g.v_in, in.v.data());
    set(g.pool_idxs, in.pool_idxs.data());
    set(g.tail, in.tail.data());
    set(g.top_k_in, in.top_k.data());
}

template <typename T>
std::vector<T> get(const ggml_tensor * t) {
    std::vector<T> out(ggml_nbytes(t) / sizeof(T));
    ggml_backend_tensor_get(t, out.data(), 0, ggml_nbytes(t));
    return out;
}

struct run_out {
    std::vector<int32_t> topk;
    std::vector<float>   attn;
};

struct op_slot { ggml_tensor * op; int slot; };

std::vector<op_slot> ops_of(const graph_io & g) {
    std::vector<op_slot> ops;
    if (g.topk) ops.push_back({ g.topk, ggml_qwen4_qsa_indexer_topk_slot_ws });
    if (g.attn) ops.push_back({ g.attn, ggml_qwen4_qsa_pfattn_slot_ws });
    return ops;
}

// the ops are made with the flag and the device takes them; how != 0 clears the flag (before the allocation)
bool prepare_ops(const graph_io & g, int how, const std::string & tag) {
    for (const auto & o : ops_of(g)) {
        ggml_set_output(o.op);
        if (!ggml_backend_dev_supports_op(g_dev, o.op)) {
            check(false, tag + " " + o.op->name + ": the device refuses the op");
            return false;
        }
        if (o.op->op_params[o.slot] != ggml_qwen4_qsa_ws_flag) {
            check(false, tag + ": the op was made without the flag of qwen4.qsa_ws_alloc");
            return false;
        }
        if (how != 0) {
            set_ws_flag(o.op, o.slot, 0);
        }
    }
    return true;
}

// the canary keeps the pattern it got before the compute
void check_canary(const graph_io & g, const std::vector<uint8_t> & pattern, const std::string & tag) {
    if (!g.canary) {
        return;
    }
    std::vector<uint8_t> now = get<uint8_t>(g.canary);
    size_t n_diff = 0, first = SIZE_MAX;
    for (size_t i = 0; i < now.size(); ++i) {
        if (now[i] != pattern[i]) {
            n_diff++;
            first = std::min(first, i);
        }
    }
    check(n_diff == 0, tag + ": the canary behind the op is unchanged (" + std::to_string(now.size()) + " B" +
          (n_diff ? ", " + std::to_string(n_diff) + " B differ from offset " + std::to_string(first) : std::string()) + ")");
}

// how: 0 workspace behind the output, 1 pool (flag cleared before the allocation), 2 flag set after the allocation (not granted);
// galloc: ggml-alloc plans the graph, else one buffer for all tensors of the context with a canary behind the last op, filled with the
// byte fill first (the old contents that the workspace behind the output starts with)
bool run(ggml_backend_t backend, const inputs & in, int what, int how, bool galloc, run_out & out, const std::string & tag, uint8_t fill = 0xFF) {
    graph_io g;
    build(g, in, what, galloc ? 0 : canary_size(in, what));
    ggml_cgraph * gf = ggml_new_graph(g.ctx);
    ggml_build_forward_expand(gf, g.attn ? g.attn : g.topk);
    if (!prepare_ops(g, how, tag)) {
        return false;
    }
    const std::vector<op_slot> ops = ops_of(g);

    ggml_backend_buffer_t buf    = nullptr;
    ggml_gallocr_t        galloc_ = nullptr;
    if (galloc) {
        galloc_ = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
        if (!ggml_gallocr_alloc_graph(galloc_, gf)) {
            check(false, tag + ": ggml_gallocr_alloc_graph");
            ggml_gallocr_free(galloc_);
            return false;
        }
    } else {
        buf = ggml_backend_alloc_ctx_tensors(g.ctx, backend);
        ggml_backend_buffer_clear(buf, fill);
    }

    ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(backend);
    for (const auto & o : ops) {
        const size_t  alloc = ggml_backend_buft_get_alloc_size(buft, o.op);
        const int32_t flag  = o.op->op_params[o.slot];
        if (how == 0) {
            check(flag == ggml_qwen4_qsa_ws_granted, tag + " " + o.op->name + ": the allocation granted the workspace (flag " + std::to_string(flag) + ")");
        } else {
            check(flag == 0 && alloc == ggml_nbytes(o.op), tag + " " + o.op->name + ": without the flag the allocation is the output");
        }
        if (how == 2) {
            set_ws_flag(o.op, o.slot, ggml_qwen4_qsa_ws_flag);
        }
    }
    if (g.canary && how == 2) {
        // the case is only meaningful if the buffer has room for the workspace behind the op
        const ggml_tensor * last = ops.back().op;
        const uintptr_t end_ws  = reinterpret_cast<uintptr_t>(last->data) + ggml_backend_buft_get_alloc_size(buft, last);
        const uintptr_t buf_end = reinterpret_cast<uintptr_t>(ggml_backend_buffer_get_base(buf)) + ggml_backend_buffer_get_size(buf);
        check(end_ws <= buf_end && end_ws > reinterpret_cast<uintptr_t>(g.canary->data),
              tag + ": the workspace that the late flag asks for would fit in the buffer, over the canary");
    }
    set_inputs(g, in);
    std::vector<uint8_t> pattern;
    if (g.canary) {
        pattern = canary_pattern(ggml_nbytes(g.canary));
        ggml_backend_tensor_set(g.canary, pattern.data(), 0, pattern.size());
    }

    g_lines.clear();
    ggml_backend_graph_compute(backend, gf);
    ggml_backend_synchronize(backend);

    for (const auto & o : ops) {
        const ws_line * l = find_line(o.op->name);
        const std::string what_op = tag + " " + o.op->name;
        if (how == 1) {
            check(l == nullptr, what_op + ": the pool path has no workspace line");
            continue;
        }
        if (l == nullptr) {
            check(false, what_op + ": no QWEN4_QSA_WS line (GGML_KPERF_TRACE)");
            continue;
        }
        check(l->hit == (how == 0), what_op + (how == 0 ? ": workspace behind the output" : ": flag set after the allocation (not granted) takes the pool"));
        if (how != 0) {
            continue;
        }
        const size_t alloc = ggml_backend_buft_get_alloc_size(buft, o.op);
        check(l->alloc == alloc && l->nbytes == ggml_nbytes(o.op), what_op + ": the launch sees the allocation size of the buffer type");
        if (o.op == g.topk) {
            const int64_t n_rows  = in.T;
            const size_t  bound   = topk_ws(n_rows, in.n_pool, true);
            const bool    stream2 = ggml_kperf_on(GGML_KPERF_QWEN4_QSA_TOPK_STREAM2);
            check(alloc == ggml_nbytes(o.op) + WS_ALIGN + bound, what_op + ": allocation = output + 256 + workspace (" + std::to_string(bound) + " B)");
            check(l->ws == topk_ws(n_rows, in.n_pool, stream2), what_op + ": the launch takes the workspace of its layout");
        } else {
            check(alloc == ggml_nbytes(o.op) + WS_ALIGN + l->ws, what_op + ": allocation = output + 256 + workspace of the launch (" + std::to_string(l->ws) + " B)");
            check(l->ws <= attn_ws_bound(in.T, in.n_kv), what_op + ": the attention workspace is within the bound of the canary");
        }
    }
    check_canary(g, pattern, tag);
    if (g.topk && g.attn && how == 0) {
        // both live while the attention runs: their allocations must not overlap
        const uintptr_t a0 = reinterpret_cast<uintptr_t>(g.topk->data), a1 = a0 + ggml_backend_buft_get_alloc_size(buft, g.topk);
        const uintptr_t b0 = reinterpret_cast<uintptr_t>(g.attn->data), b1 = b0 + ggml_backend_buft_get_alloc_size(buft, g.attn);
        check(a1 <= b0 || b1 <= a0, tag + ": the allocations of top-k and attention are apart");
    }

    if (g.topk) out.topk = get<int32_t>(g.topk);
    if (g.attn) out.attn = get<float>(g.attn);

    if (galloc_) ggml_gallocr_free(galloc_);
    if (buf) ggml_backend_buffer_free(buf);
    return true;
}

// the rows of a: equal to b, or the same pool ids in another order (boundary slots)
void cmp_topk(const std::vector<int32_t> & a, const std::vector<int32_t> & b, const std::string & tag) {
    if (a.size() != b.size()) {
        check(false, tag + ": top-k sizes differ");
        return;
    }
    size_t same = 0, perm = 0, diff = 0;
    for (size_t r = 0; r < a.size() / K_TOP; ++r) {
        std::vector<int32_t> x(a.begin() + r*K_TOP, a.begin() + (r + 1)*K_TOP);
        std::vector<int32_t> y(b.begin() + r*K_TOP, b.begin() + (r + 1)*K_TOP);
        if (x == y) { ++same; continue; }
        std::sort(x.begin(), x.end());
        std::sort(y.begin(), y.end());
        (x == y ? perm : diff)++;
    }
    check(diff == 0, tag + ": top-k rows identical " + std::to_string(same) + ", boundary permutations " + std::to_string(perm) + ", different " + std::to_string(diff));
}

void cmp_attn(const std::vector<float> & a, const std::vector<float> & b, const std::string & tag) {
    check(a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0, tag + ": attention bit-identical (" + std::to_string(a.size()) + " values)");
}

// HIP graphs: one graph with the workspace behind the output computed four times on the backend (the buffer filled with 0xFF / 0x00
// and the inputs set again before each, galloc: ggml-alloc plans it, no refill); compute 2 captures the graph, 3 and 4 replay it
void run_replay(ggml_backend_t backend, const inputs & in, int what, bool galloc, const run_out & ref, const std::string & tag) {
    graph_io g;
    build(g, in, what, galloc ? 0 : canary_size(in, what));
    ggml_cgraph * gf = ggml_new_graph(g.ctx);
    ggml_build_forward_expand(gf, g.attn ? g.attn : g.topk);
    if (!prepare_ops(g, 0, tag)) {
        return;
    }
    ggml_backend_buffer_t buf     = nullptr;
    ggml_gallocr_t        galloc_ = nullptr;
    if (galloc) {
        galloc_ = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
        if (!ggml_gallocr_alloc_graph(galloc_, gf)) {
            check(false, tag + ": ggml_gallocr_alloc_graph");
            ggml_gallocr_free(galloc_);
            return;
        }
    } else {
        buf = ggml_backend_alloc_ctx_tensors(g.ctx, backend);
    }
    // HIP graphs are on unless one of the variables that turn them off is set (the HIP build of the fixture has GGML_HIP_GRAPHS)
    const bool graphs = std::getenv("GGML_CUDA_DISABLE_GRAPHS") == nullptr && std::getenv("GGML_CUDA_POOL_DEBUG") == nullptr;
    const std::vector<uint8_t> pattern = g.canary ? canary_pattern(ggml_nbytes(g.canary)) : std::vector<uint8_t>();
    for (int i = 0; i < 4; ++i) {
        const std::string t = tag + " compute " + std::to_string(i + 1);
        if (buf) {
            ggml_backend_buffer_clear(buf, (i & 1) ? 0x00 : 0xFF);
        }
        set_inputs(g, in);
        if (g.canary) {
            ggml_backend_tensor_set(g.canary, pattern.data(), 0, pattern.size());
        }
        g_lines.clear();
        ggml_backend_graph_compute(backend, gf);
        ggml_backend_synchronize(backend);

        size_t n_hit = 0, n_miss = 0;
        for (const auto & l : g_lines) {
            (l.hit ? n_hit : n_miss)++;
        }
        check(n_miss == 0, t + ": no QWEN4_QSA_WS_MISS line");
        if (graphs && i >= 2) {
            check(n_hit == 0, t + ": replay of the captured HIP graph (no QWEN4_QSA_WS line)");
        } else {
            check(n_hit == ops_of(g).size(), t + ": the launches ran on the host (" + std::to_string(n_hit) + " QWEN4_QSA_WS_HIT lines)");
        }
        check_canary(g, pattern, t);
        if (g.topk) cmp_topk(get<int32_t>(g.topk), ref.topk, t + " vs pool");
        if (g.attn) cmp_attn(get<float>(g.attn), ref.attn, t + " vs pool");
    }
    if (galloc_) ggml_gallocr_free(galloc_);
    if (buf) ggml_backend_buffer_free(buf);
}

// the top-k with the flag granted at the allocation, and the launch that still takes the pool: how 1 the output is made a view after
// the allocation; how 3 the op is the last tensor of its buffer and was allocated with a pool_cells view of n_pool_alloc pools as
// its source (the allocation size of the launch, with all pools, ends after the buffer)
void run_forced_miss(ggml_backend_t backend, const inputs & in, int how, int64_t n_pool_alloc, const run_out & ref, const std::string & tag) {
    graph_io g;
    build(g, in, 1);
    ggml_cgraph * gf = ggml_new_graph(g.ctx);
    ggml_build_forward_expand(gf, g.topk);
    if (!prepare_ops(g, 0, tag)) {
        return;
    }
    ggml_tensor * cells = g.topk->src[2];
    if (how == 3) {
        g.topk->src[2] = ggml_view_1d(g.ctx, g.cells, n_pool_alloc, 0);
    }
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(g.ctx, backend);
    g.topk->src[2] = cells;
    ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(backend);
    check(g.topk->op_params[ggml_qwen4_qsa_indexer_topk_slot_ws] == ggml_qwen4_qsa_ws_granted, tag + ": the allocation granted the workspace");
    const char * why = "the output is a view or has no buffer";
    if (how == 3) {
        why = "the allocation of the output ends after its buffer";
        const uintptr_t end = reinterpret_cast<uintptr_t>(g.topk->data) + ggml_backend_buft_get_alloc_size(buft, g.topk);
        check(end > reinterpret_cast<uintptr_t>(ggml_backend_buffer_get_base(buf)) + ggml_backend_buffer_get_size(buf),
              tag + ": the allocation size of the launch ends after the buffer");
    } else {
        g.topk->view_src = g.cells;
    }
    set_inputs(g, in);
    g_lines.clear();
    ggml_backend_graph_compute(backend, gf);
    ggml_backend_synchronize(backend);
    g.topk->view_src = nullptr;

    const ws_line * l = find_line(g.topk->name);
    check(l != nullptr && !l->hit && l->text.find(why) != std::string::npos, tag + ": QWEN4_QSA_WS_MISS (" + why + "), the workspace from the pool");
    cmp_topk(get<int32_t>(g.topk), ref.topk, tag + " vs pool");
    ggml_backend_buffer_free(buf);
}

} // namespace

int main(int argc, char ** argv) {
    // line-buffered: each line is one write, so it stays whole in a log that also takes stderr
    setvbuf(stdout, nullptr, _IOLBF, 0);
    if (argc < 2) {
        fprintf(stderr, "usage: %s ABS_LIBDIR\n", argv[0]);
        return 2;
    }
    // the launch reports where its workspace is only with the trace of the entry
    {
        const char * tr = std::getenv("GGML_KPERF_TRACE");
        std::string t = tr ? tr : "";
        if (t.find("qwen4.qsa_ws_alloc") == std::string::npos) {
            t += std::string(t.empty() ? "" : ",") + "qwen4.qsa_ws_alloc";
            setenv("GGML_KPERF_TRACE", t.c_str(), 1);
        }
    }
    ggml_log_set(log_cb, nullptr);
    ggml_kperf_set_model("qwen4exp");

    ggml_backend_t backend = open_hip(argv[1], &g_dev);

    if (!ggml_kperf_on(GGML_KPERF_QWEN4_QSA_WS_ALLOC)) {
        // entry off: the ops are made without the flag and their allocation is the output
        inputs in(64, 4160, 1, 3);
        graph_io g;
        build(g, in, 3);
        ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(backend);
        check(g.topk->op_params[ggml_qwen4_qsa_indexer_topk_slot_ws] == 0 && g.attn->op_params[ggml_qwen4_qsa_pfattn_slot_ws] == 0,
              "qwen4.qsa_ws_alloc off: the ops are made without the flag");
        check(ggml_backend_buft_get_alloc_size(buft, g.topk) == ggml_nbytes(g.topk) &&
              ggml_backend_buft_get_alloc_size(buft, g.attn) == ggml_nbytes(g.attn),
              "qwen4.qsa_ws_alloc off: the allocation of the ops is the output");
        ggml_backend_free(backend);
        printf("%s: %d failed\n", argv[0], n_fail);
        return n_fail == 0 ? 0 : 1;
    }

    // a source with a zero dimension: no workspace (the attention layout would divide by zero), the allocation is the output
    {
        const inputs in(8, 2048, 1, 0);
        graph_io g;
        build(g, in, 3);
        ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(backend);
        check(ggml_backend_buft_get_alloc_size(buft, g.topk) > ggml_nbytes(g.topk) && ggml_backend_buft_get_alloc_size(buft, g.attn) > ggml_nbytes(g.attn),
              "zero dimension: the ops of the reference shape have a workspace");
        struct zero_dim { const char * name; ggml_tensor * op; int src; int dim; };
        const zero_dim cases[] = {
            { "top-k q ne[2]", g.topk, 0, 2 }, { "top-k q ne[3]", g.topk, 0, 3 }, { "top-k pool_cells ne[0]", g.topk, 2, 0 },
            { "attention q ne[3]", g.attn, 0, 3 }, { "attention k ne[1]", g.attn, 1, 1 }, { "attention k ne[2]", g.attn, 1, 2 },
        };
        for (const zero_dim & c : cases) {
            ggml_tensor src = *c.op->src[c.src];
            src.ne[c.dim] = 0;
            ggml_tensor op = *c.op;
            op.src[c.src] = &src;
            check(ggml_backend_buft_get_alloc_size(buft, &op) == ggml_nbytes(&op), std::string("zero dimension: ") + c.name + " = 0 gives no workspace");
        }
    }

    // top-k: T >= 8, n_pool >= 2048; the coarse kernels of 8, 48+ tokens and 4096+ pools, an n_pool that is no multiple of 8; the pools of 262144 and 524288 cells
    const int64_t topk_cases[][2] = { { 8, 2048 }, { 48, 4160 }, { 200, 6001 }, { 1024, 65600 }, { 1024, 131136 } };
    for (const auto & c : topk_cases) {
        const inputs in(c[0], c[1], uint32_t(c[0]*31 + c[1]), 1);
        const std::string tag = "topk T=" + std::to_string(c[0]) + " n_pool=" + std::to_string(c[1]);
        printf("%s: workspace %.2f MiB\n", tag.c_str(), topk_ws(c[0], c[1], true) / 1048576.0);
        run_out ws, ws0, pool, miss;
        if (run(backend, in, 1, 0, false, ws, tag + " ws") && run(backend, in, 1, 0, false, ws0, tag + " ws (zero fill)", 0x00) &&
                run(backend, in, 1, 1, false, pool, tag + " pool") && run(backend, in, 1, 2, false, miss, tag + " late flag")) {
            cmp_topk(ws.topk, pool.topk, tag + " ws vs pool");
            cmp_topk(ws0.topk, pool.topk, tag + " ws (zero fill) vs pool");
            cmp_topk(miss.topk, pool.topk, tag + " late flag vs pool");
        }
    }

    // the flag granted, the launch still takes the pool: the output a view, an allocation sized for 2048 of 4160 pools at the end of its buffer
    {
        const inputs in(48, 4160, 48*31 + 4160 + 7, 1);
        run_out pool;
        if (run(backend, in, 1, 1, false, pool, "forced miss pool")) {
            run_forced_miss(backend, in, 1, 0, pool, "forced miss: the output a view");
            run_forced_miss(backend, in, 3, 2048, pool, "forced miss: the allocation ends after the buffer");
        }
    }

    // attention: T 8 (Stream-K), 64, 1024; n_kv a multiple of 256 from max(4096, 2*n_sel) on, below and above 8*n_sel
    const int64_t attn_cases[][2] = { { 8, 1088 }, { 64, 1088 }, { 64, 4160 }, { 1024, 4096 }, { 1024, 16384 } };
    for (const auto & c : attn_cases) {
        const inputs in(c[0], c[1], uint32_t(c[0]*17 + c[1]), 2);
        const std::string tag = "attn T=" + std::to_string(c[0]) + " n_kv=" + std::to_string(KPOOL*c[1]);
        run_out ws, ws0, pool, miss;
        if (run(backend, in, 2, 0, false, ws, tag + " ws") && run(backend, in, 2, 0, false, ws0, tag + " ws (zero fill)", 0x00) &&
                run(backend, in, 2, 1, false, pool, tag + " pool") && run(backend, in, 2, 2, false, miss, tag + " late flag")) {
            cmp_attn(ws.attn, pool.attn, tag + " ws vs pool");
            cmp_attn(ws0.attn, pool.attn, tag + " ws (zero fill) vs pool");
            cmp_attn(miss.attn, pool.attn, tag + " late flag vs pool");
        }
    }

    // top-k -> attention, planned by ggml-alloc as in a model graph
    const int64_t chain_cases[][2] = { { 64, 4160 }, { 1024, 16448 } };
    for (const auto & c : chain_cases) {
        const inputs in(c[0], c[1], uint32_t(c[0]*7 + c[1]), 3);
        const std::string tag = "chain T=" + std::to_string(c[0]) + " n_pool=" + std::to_string(c[1]);
        run_out ws, pool;
        if (run(backend, in, 3, 0, true, ws, tag + " ws") && run(backend, in, 3, 1, true, pool, tag + " pool")) {
            cmp_topk(ws.topk, pool.topk, tag + " ws vs pool");
            cmp_attn(ws.attn, pool.attn, tag + " ws vs pool");
        }
    }

    // HIP graphs at the shapes of multi-slot MTP verify batches (T 8 and 16 tokens of one stream): top-k, attention, the chain
    const int64_t replay_cases[][3] = { { 1, 8, 2048 }, { 1, 16, 4160 }, { 2, 8, 1088 }, { 2, 16, 1088 }, { 3, 8, 4160 }, { 3, 16, 4160 } };
    for (const auto & c : replay_cases) {
        const int what = int(c[0]);
        const inputs in(c[1], c[2], uint32_t(c[1]*13 + c[2] + what), what);
        const std::string tag = std::string(what == 1 ? "replay topk" : what == 2 ? "replay attn" : "replay chain") + " T=" + std::to_string(c[1]) +
            " n_pool=" + std::to_string(c[2]);
        run_out pool;
        if (run(backend, in, what, 1, what == 3, pool, tag + " pool")) {
            run_replay(backend, in, what, what == 3, pool, tag);
        }
    }

    ggml_backend_free(backend);
    printf("%s: %d failed\n", argv[0], n_fail);
    return n_fail == 0 ? 0 : 1;
}
