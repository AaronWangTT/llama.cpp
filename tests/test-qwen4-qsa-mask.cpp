// The QSA mask of qwen4exp without TOP_K_MASK (llama_model_qwen4exp::build_qsa_mask_scatter) on fixed picks, apart from the indexer
// that makes them: 0 at the member cells of the picks that the pool mask shows (0, not -inf) and at the tail cells that are not the
// n_kv sentinel, -inf elsewhere, bit for bit.
// The picks mix visible pools, hidden pools and padded pools (all members the sentinel); some tokens have no visible pick, some no
// tail cell. TOP_K_MASK on the same picks gives the same mask when the scores of the hidden pools are -inf or NaN (the scores of the
// visible pools are finite): the fused and the unfused form agree, and neither takes a hidden pool by its score.
// usage: test-qwen4-qsa-mask [DEVICE]
//   the CPU alone, then every GPU present (GGML_DISABLE_CUDA=1 leaves none), or only DEVICE (e.g. ROCm0), which must be a GPU
//   that is present; a GPU runs first in a scheduler with the CPU as fallback, and every node that computes must be placed on it
#include "models/models.h"

#include "ggml.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

constexpr int64_t KPOOL  = 4;
constexpr int64_t N_REAL = 36;              // pools with real cells
constexpr int64_t N_POOL = N_REAL + 4;      // padded pools after them
constexpr int64_t N_TAIL = KPOOL - 1;
constexpr int64_t N_KV   = KPOOL * N_REAL + 8;
constexpr int64_t N_TOP  = 12;
constexpr int64_t N_TOK  = 7;
constexpr int64_t N_SEL  = KPOOL * N_TOP + N_TAIL;

struct fixture {
    std::vector<int32_t>  top;    // [N_TOP, N_TOK]
    std::vector<uint16_t> pmask;  // F16 [N_POOL, N_TOK]
    std::vector<int32_t>  pidx;   // [KPOOL, N_POOL]
    std::vector<int32_t>  tail;   // [N_TAIL, N_TOK]
    std::vector<float>    score;  // [N_POOL, N_TOK] for TOP_K_MASK
    std::vector<uint8_t>  want;   // [N_KV, N_TOK]: 1 where the mask is 0
};

fixture make_fixture(bool nan_hidden) {
    fixture f;
    std::mt19937 rng(17);
    f.pidx.resize(KPOOL * N_POOL);
    for (int64_t p = 0; p < N_POOL; ++p) {
        for (int64_t k = 0; k < KPOOL; ++k) {
            f.pidx[p * KPOOL + k] = p < N_REAL ? int32_t(KPOOL * p + k) : int32_t(N_KV); // the sentinel for the padding
        }
    }
    f.pmask.resize(N_POOL * N_TOK);
    f.score.resize(N_POOL * N_TOK);
    f.top.resize(N_TOP * N_TOK);
    f.tail.resize(N_TAIL * N_TOK);
    f.want.assign(N_KV * N_TOK, 0);
    std::uniform_real_distribution<float> sdist(0.0f, 3.0f);
    for (int64_t t = 0; t < N_TOK; ++t) {
        for (int64_t p = 0; p < N_POOL; ++p) {
            // token 2 sees no pool; the others see every third pool from a shift, never the padding
            const bool vis = t != 2 && p < N_REAL && (p + t) % 3 != 0;
            f.pmask[t * N_POOL + p] = ggml_fp32_to_fp16(vis ? 0.0f : -INFINITY);
            f.score[t * N_POOL + p] = vis ? sdist(rng) : (nan_hidden ? NAN : -INFINITY);
        }
        // picks: distinct pools from a shuffled order, so visible, hidden and padded pools mix
        std::vector<int32_t> order(N_POOL);
        for (int64_t p = 0; p < N_POOL; ++p) {
            order[p] = int32_t(p);
        }
        std::shuffle(order.begin(), order.end(), rng);
        for (int64_t j = 0; j < N_TOP; ++j) {
            const int32_t p = order[j];
            f.top[t * N_TOP + j] = p;
            if (ggml_fp16_to_fp32(f.pmask[t * N_POOL + p]) == 0.0f) {
                for (int64_t k = 0; k < KPOOL; ++k) {
                    f.want[t * N_KV + f.pidx[p * KPOOL + k]] = 1;
                }
            }
        }
        // tail: real cells after the pools, the sentinel for the missing ones (token 4 has none)
        for (int64_t k = 0; k < N_TAIL; ++k) {
            const bool real = t != 4 && k <= t % N_TAIL;
            const int32_t c = real ? int32_t(KPOOL * N_REAL + (t + k) % 8) : int32_t(N_KV);
            f.tail[t * N_TAIL + k] = c;
            if (real) {
                f.want[t * N_KV + c] = 1;
            }
        }
    }
    return f;
}

bool op_computes(const ggml_tensor * t) {
    return t->op != GGML_OP_NONE && t->op != GGML_OP_RESHAPE && t->op != GGML_OP_VIEW && t->op != GGML_OP_PERMUTE &&
           t->op != GGML_OP_TRANSPOSE;
}

// the mask of one form on the backends of sched; fused: TOP_K_MASK. gpu: the nodes that compute must be placed on it, the ops of
// those that are not go to off_gpu
bool run(ggml_backend_sched_t sched, ggml_backend_t gpu, const fixture & f, ggml_type type_mask, bool fused, std::vector<float> & out,
         std::string & off_gpu) {
    ggml_init_params ip = { ggml_tensor_overhead() * 64 + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    // a GPU run keeps the inputs in a GPU buffer, as the model keeps the indexer output; graph inputs would go to the CPU, and the
    // scheduler would place their consumers there
    ggml_context * ictx = gpu != nullptr ? ggml_init({ ggml_tensor_overhead() * 8, nullptr, true }) : ctx;
    ggml_tensor * top   = ggml_new_tensor_2d(ictx, GGML_TYPE_I32, N_TOP, N_TOK);
    ggml_tensor * pmask = ggml_new_tensor_2d(ictx, GGML_TYPE_F16, N_POOL, N_TOK);
    ggml_tensor * pidx  = ggml_new_tensor_2d(ictx, GGML_TYPE_I32, KPOOL, N_POOL);
    ggml_tensor * tail  = ggml_new_tensor_2d(ictx, GGML_TYPE_I32, N_TAIL, N_TOK);
    ggml_tensor * score = ggml_new_tensor_2d(ictx, GGML_TYPE_F32, N_POOL, N_TOK);
    ggml_backend_buffer_t ibuf = nullptr;
    if (gpu != nullptr) {
        ibuf = ggml_backend_alloc_ctx_tensors(ictx, gpu);
        if (ibuf == nullptr) {
            ggml_free(ictx);
            ggml_free(ctx);
            return false;
        }
        ggml_backend_buffer_set_usage(ibuf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    } else {
        for (ggml_tensor * t : { top, pmask, pidx, tail, score }) {
            ggml_set_input(t);
        }
    }
    auto free_inputs = [&]() {
        if (ibuf != nullptr) {
            ggml_backend_buffer_free(ibuf);
            ggml_free(ictx);
        }
    };
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_tensor * sel = nullptr;
    if (fused) {
        ggml_tensor * keep = ggml_fill(ctx, ggml_new_tensor_1d(ctx, type_mask, N_KV), 0.0f);
        sel = ggml_top_k_mask(ctx, keep, top, score, pidx, tail);
    } else {
        ggml_tensor * fill_ninf = ggml_fill(ctx, ggml_new_tensor_1d(ctx, type_mask, N_KV + N_SEL), -INFINITY);
        ggml_tensor * fill_zero = ggml_fill(ctx, ggml_new_tensor_1d(ctx, type_mask, N_SEL), 0.0f);
        sel = llama_model_qwen4exp::build_qsa_mask_scatter(ctx, gf, fill_ninf, fill_zero, top, pmask, pidx, tail, N_KV);
    }
    if (sel->type != GGML_TYPE_F32) {
        sel = ggml_cast(ctx, sel, GGML_TYPE_F32);
    }
    ggml_set_output(sel);
    ggml_build_forward_expand(gf, sel);

    ggml_backend_sched_reset(sched);
    if (!ggml_backend_sched_alloc_graph(sched, gf)) {
        free_inputs();
        ggml_free(ctx);
        return false;
    }
    for (int i = 0; i < ggml_graph_n_nodes(gf) && gpu != nullptr; ++i) {
        ggml_tensor * node = ggml_graph_node(gf, i);
        if (op_computes(node) && ggml_backend_sched_get_tensor_backend(sched, node) != gpu) {
            off_gpu += std::string(" ") + ggml_op_desc(node);
        }
    }
    // each form reads only some of the inputs: on the CPU the others are not in the graph and have no buffer
    auto set = [](ggml_tensor * t, const void * data) {
        if (t->buffer != nullptr) {
            ggml_backend_tensor_set(t, data, 0, ggml_nbytes(t));
        }
    };
    set(top,   f.top.data());
    set(pmask, f.pmask.data());
    set(pidx,  f.pidx.data());
    set(tail,  f.tail.data());
    set(score, f.score.data());
    const bool ok = ggml_backend_sched_graph_compute(sched, gf) == GGML_STATUS_SUCCESS;
    out.resize(N_KV * N_TOK);
    if (ok) {
        ggml_backend_tensor_get(sel, out.data(), 0, ggml_nbytes(sel));
    }
    ggml_backend_sched_reset(sched);
    free_inputs();
    ggml_free(ctx);
    return ok;
}

int check(ggml_backend_sched_t sched, ggml_backend_t gpu, const char * dev_name) {
    int n_fail = 0;
    for (const bool nan_hidden : { false, true }) {
        const fixture f = make_fixture(nan_hidden);
        for (const ggml_type type_mask : { GGML_TYPE_F16, GGML_TYPE_F32 }) {
            for (const bool fused : { false, true }) {
                if (!fused && nan_hidden) {
                    continue; // the unfused form reads no score
                }
                std::vector<float> out;
                std::string off_gpu;
                const bool ran = run(sched, gpu, f, type_mask, fused, out, off_gpu);
                size_t bad = 0, n_live = 0;
                for (int64_t i = 0; i < N_KV * N_TOK && ran; ++i) {
                    uint32_t u;
                    std::memcpy(&u, &out[i], 4);
                    bad += u != (f.want[i] ? 0x00000000u : 0xFF800000u); // +0 or -inf, the sign of the zero included
                    n_live += f.want[i];
                }
                const bool ok = ran && bad == 0 && off_gpu.empty();
                n_fail += !ok;
                std::printf("%s %s %s %s%s: %zu of %lld mask values differ from the fixed picks (%zu cells kept)%s%s%s\n", ok ? "PASS" : "FAIL",
                        dev_name, fused ? "TOP_K_MASK" : "unfused", ggml_type_name(type_mask), nan_hidden ? " hidden scores NaN" : "",
                        bad, (long long) (N_KV * N_TOK), n_live, ran ? "" : " (graph did not run)",
                        off_gpu.empty() ? "" : ", nodes not on the GPU:", off_gpu.c_str());
            }
        }
    }
    return n_fail;
}

} // namespace

int main(int argc, char ** argv) {
    ggml_backend_load_all();
    const char * gpu_name = argc > 1 ? argv[1] : nullptr;
    ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    if (cpu_dev == nullptr) {
        std::printf("FAILED: no CPU device\n");
        return 1;
    }
    ggml_backend_t cpu = ggml_backend_dev_init(cpu_dev, nullptr);

    int n_fail = 0;
    {
        ggml_backend_t backends[1] = { cpu };
        ggml_backend_sched_t sched = ggml_backend_sched_new(backends, nullptr, 1, 1024, false, false);
        n_fail += check(sched, nullptr, ggml_backend_dev_name(cpu_dev));
        ggml_backend_sched_free(sched);
    }
    std::vector<ggml_backend_dev_t> gpus;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        const auto type = ggml_backend_dev_type(dev);
        const bool is_gpu = type == GGML_BACKEND_DEVICE_TYPE_GPU || type == GGML_BACKEND_DEVICE_TYPE_IGPU;
        if (is_gpu && (gpu_name == nullptr || std::strcmp(ggml_backend_dev_name(dev), gpu_name) == 0)) {
            gpus.push_back(dev);
        }
    }
    if (gpu_name != nullptr && gpus.empty()) {
        std::printf("FAIL: no GPU device %s\n", gpu_name);
        ++n_fail;
    }
    for (ggml_backend_dev_t dev : gpus) {
        ggml_backend_t gpu = ggml_backend_dev_init(dev, nullptr);
        if (gpu == nullptr) {
            std::printf("FAIL %s: the device does not start\n", ggml_backend_dev_name(dev));
            ++n_fail;
            continue;
        }
        ggml_backend_t backends[2] = { gpu, cpu };
        ggml_backend_sched_t sched = ggml_backend_sched_new(backends, nullptr, 2, 1024, false, false);
        n_fail += check(sched, gpu, ggml_backend_dev_name(dev));
        ggml_backend_sched_free(sched);
        ggml_backend_free(gpu);
    }
    ggml_backend_free(cpu);
    std::printf("%s: %d failed checks\n", n_fail == 0 ? "OK" : "FAILED", n_fail);
    return n_fail == 0 ? 0 : 1;
}
