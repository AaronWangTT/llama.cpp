// ggml_lightning_indexer: a key masked with -inf scores -inf whatever its product, and the scores and top-k picks of a token do
// not depend on the keys that are masked for it.
// Two sequences share one key row: the keys of sequence A (every third key) are masked for the tokens of sequence B (the odd tokens,
// or the only token), whose rows are checked. Every mode except own_craft changes keys of A only:
//   k_craft  every value +Inf, so the product with the head 0 query (all positive) is +Inf: +Inf + -inf would be NaN
//   k_big    finite values above the F16 range (Q8_0 scale 60000, F32 1e5): +Inf in the F16 key staging of the tile / mma kernels
//   k_nan    every value NaN (relu drops a NaN product)
//   k_ninf   every value -Inf
//   own_craft k_craft on one key of B that B sees: the positive control, B's scores and picks must change
// The mask of a visible key is 0, -0, -0.5 or -2: a finite mask value is added to the score.
// Checks per backend and shape (all must pass, the exit code counts them):
//   none: the masked op equals the op with a zero mask plus the join on the host (equal bits on finite data), masked keys -inf
//   foreign modes: B's masked scores are -inf (bits), B's visible scores and B's live top-k set equal those of mode none
// The sign of the NaN a masked score gets without the select join is printed as INFO (gfx1103 generates a negative NaN, which
// TOP_K ranks below -inf; other devices may not). A graph that does not compute is a FAIL.
// usage: test-lightning-indexer-mask [DEVICE]
//   without DEVICE: every CPU and GPU device present (GGML_DISABLE_CUDA=1 leaves the CPU); the CPU must run every shape, another
//   device may refuse one (a SKIP line)
//   with DEVICE (e.g. ROCm0): that device only; it must be present and run every shape
#include "ggml.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {

constexpr int64_t D = 128;

enum fx_mode { M_NONE, M_CRAFT, M_BIG, M_NAN, M_NINF, M_OWN, M_COUNT };
const char * mode_name[M_COUNT] = { "none", "k_craft", "k_big", "k_nan", "k_ninf", "own_craft" };

struct fx_cfg {
    ggml_type k_type;
    int64_t   n_head;
    int64_t   n_tok;
    int64_t   n_kv;
    int64_t   k_top;
};

bool tok_is_b(const fx_cfg & c, int64_t t) {
    return c.n_tok == 1 || (t & 1) == 1;
}

bool key_is_a(int64_t p) {
    return p % 3 == 0;
}

uint32_t bits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, sizeof(u));
    return u;
}

const uint32_t NINF_BITS = 0xFF800000u;

struct fx_data {
    std::vector<float>    q;
    std::vector<float>    w;
    std::vector<uint8_t>  k;     // raw rows of k_type
    std::vector<uint16_t> mask;  // F16 bits [n_kv, n_tok]
    int64_t               own_key = -1;
};

// one key row of k_type with every value v (Q8_0: the scale is v / 127 or, for an infinite or NaN v, v itself with bytes 127)
void set_key(const fx_cfg & c, std::vector<uint8_t> & k, int64_t p, float v) {
    const size_t row = ggml_row_size(c.k_type, D);
    uint8_t * dst = k.data() + size_t(p) * row;
    if (c.k_type == GGML_TYPE_F32) {
        for (int64_t i = 0; i < D; ++i) {
            std::memcpy(dst + 4 * i, &v, 4);
        }
    } else if (c.k_type == GGML_TYPE_F16) {
        const ggml_fp16_t h = ggml_fp32_to_fp16(v);
        for (int64_t i = 0; i < D; ++i) {
            std::memcpy(dst + 2 * i, &h, 2);
        }
    } else {
        GGML_ASSERT(c.k_type == GGML_TYPE_Q8_0);
        const ggml_fp16_t d = ggml_fp32_to_fp16(std::isfinite(v) ? v / 127.0f : v);
        for (int64_t b = 0; b < D / 32; ++b) {
            uint8_t * blk = dst + b * 34;
            std::memcpy(blk, &d, 2);
            std::memset(blk + 2, 127, 32);
        }
    }
}

fx_data make_data(const fx_cfg & c, int mode, uint32_t seed) {
    fx_data f;
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-1.5f, 1.5f);
    std::uniform_real_distribution<float> wdist(0.05f, 0.25f);

    f.q.resize(D * c.n_head * c.n_tok);
    for (int64_t t = 0; t < c.n_tok; ++t) {
        for (int64_t h = 0; h < c.n_head; ++h) {
            for (int64_t i = 0; i < D; ++i) {
                const float x = dist(rng);
                f.q[(t * c.n_head + h) * D + i] = h == 0 ? std::fabs(x) + 0.01f : x;
            }
        }
    }
    f.w.resize(c.n_head * c.n_tok);
    for (float & x : f.w) {
        x = wdist(rng);
    }

    std::vector<float> k32(D * c.n_kv);
    for (float & x : k32) {
        x = dist(rng);
    }
    const size_t row = ggml_row_size(c.k_type, D);
    f.k.resize(row * c.n_kv);
    if (c.k_type == GGML_TYPE_F32) {
        std::memcpy(f.k.data(), k32.data(), f.k.size());
    } else {
        ggml_get_type_traits(c.k_type)->from_float_ref(k32.data(), f.k.data(), k32.size());
    }

    // the key of B with the lowest score of B's first token is the control: it cannot be a pick of mode none
    if (mode == M_OWN) {
        int64_t t0 = 0;
        while (!tok_is_b(c, t0)) {
            ++t0;
        }
        float best = INFINITY;
        std::vector<float> kr(D);
        for (int64_t p = 0; p < c.n_kv; ++p) {
            if (key_is_a(p)) {
                continue;
            }
            if (c.k_type == GGML_TYPE_F32) {
                std::memcpy(kr.data(), f.k.data() + size_t(p) * row, D * sizeof(float));
            } else {
                ggml_get_type_traits(c.k_type)->to_float(f.k.data() + size_t(p) * row, kr.data(), D);
            }
            float s = 0.0f;
            for (int64_t h = 0; h < c.n_head; ++h) {
                float d = 0.0f;
                for (int64_t i = 0; i < D; ++i) {
                    d += f.q[(t0 * c.n_head + h) * D + i] * kr[i];
                }
                s += std::max(d, 0.0f) * f.w[t0 * c.n_head + h];
            }
            if (s < best) {
                best = s;
                f.own_key = p;
            }
        }
        set_key(c, f.k, f.own_key, INFINITY);
    }
    for (int64_t p = 0; p < c.n_kv && mode != M_NONE && mode != M_OWN; ++p) {
        if (!key_is_a(p)) {
            continue;
        }
        const float big = c.k_type == GGML_TYPE_Q8_0 ? 60000.0f * 127.0f : (c.k_type == GGML_TYPE_F32 ? 1.0e5f : 65504.0f);
        set_key(c, f.k, p, mode == M_CRAFT ? INFINITY : mode == M_BIG ? big : mode == M_NAN ? NAN : -INFINITY);
    }

    f.mask.resize(c.n_kv * c.n_tok);
    for (int64_t t = 0; t < c.n_tok; ++t) {
        for (int64_t p = 0; p < c.n_kv; ++p) {
            const bool vis = key_is_a(p) != tok_is_b(c, t);
            const float bias = p % 7 == 1 ? -0.5f : p % 7 == 4 ? -2.0f : p % 5 == 2 ? -0.0f : 0.0f;
            f.mask[t * c.n_kv + p] = ggml_fp32_to_fp16(vis ? bias : -INFINITY);
        }
    }
    return f;
}

struct fx_out {
    std::vector<float>   score; // [n_kv, n_tok]
    std::vector<int32_t> top;   // [k_top, n_tok]
};

enum run_status { RUN_OK, RUN_REFUSED, RUN_FAILED };

// the op (and ggml_top_k of its scores) on one backend; zero_mask: every key visible
run_status run(ggml_backend_t be, ggml_backend_dev_t dev, const fx_cfg & c, const fx_data & f, bool zero_mask, fx_out & out) {
    ggml_init_params ip = { ggml_tensor_overhead() * 16 + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, D, c.n_head, c.n_tok, 1);
    ggml_tensor * k = ggml_new_tensor_4d(ctx, c.k_type, D, 1, c.n_kv, 1);
    ggml_tensor * w = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, c.n_head, c.n_tok, 1, 1);
    ggml_tensor * m = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, c.n_kv, c.n_tok, 1, 1);
    ggml_tensor * s = ggml_lightning_indexer(ctx, q, k, w, m);
    ggml_tensor * tk = ggml_top_k(ctx, s, c.k_top);
    if (!ggml_backend_dev_supports_op(dev, s) || !ggml_backend_dev_supports_op(dev, tk)) {
        ggml_free(ctx);
        return RUN_REFUSED;
    }
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, tk);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
    if (buf == nullptr) {
        ggml_free(ctx);
        return RUN_FAILED;
    }

    std::vector<uint16_t> zero(f.mask.size(), 0);
    ggml_backend_tensor_set(q, f.q.data(), 0, ggml_nbytes(q));
    ggml_backend_tensor_set(k, f.k.data(), 0, ggml_nbytes(k));
    ggml_backend_tensor_set(w, f.w.data(), 0, ggml_nbytes(w));
    ggml_backend_tensor_set(m, zero_mask ? zero.data() : f.mask.data(), 0, ggml_nbytes(m));
    const bool ok = ggml_backend_graph_compute(be, gf) == GGML_STATUS_SUCCESS;

    out.score.resize(c.n_kv * c.n_tok);
    out.top.resize(c.k_top * c.n_tok);
    if (ok) {
        ggml_backend_tensor_get(s, out.score.data(), 0, ggml_nbytes(s));
        ggml_backend_tensor_get(tk, out.top.data(), 0, ggml_nbytes(tk));
    }
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return ok ? RUN_OK : RUN_FAILED;
}

// the live picks of row t (score above -inf), sorted
std::vector<int32_t> live_set(const fx_cfg & c, const fx_out & o, int64_t t) {
    std::vector<int32_t> r;
    for (int64_t j = 0; j < c.k_top; ++j) {
        const int32_t p = o.top[t * c.k_top + j];
        if (p >= 0 && p < c.n_kv && o.score[t * c.n_kv + p] > -INFINITY) {
            r.push_back(p);
        }
    }
    std::sort(r.begin(), r.end());
    return r;
}

// must_run: a shape the device refuses is a FAIL, not a SKIP; n_run counts the shapes that ran
int run_cfg(ggml_backend_t be, ggml_backend_dev_t dev, const char * be_name, const fx_cfg & c, bool must_run, int & n_run) {
    char tag[160];
    std::snprintf(tag, sizeof(tag), "%s %s H=%lld T=%lld n_kv=%lld k=%lld", be_name, ggml_type_name(c.k_type), (long long) c.n_head,
            (long long) c.n_tok, (long long) c.n_kv, (long long) c.k_top);
    const uint32_t seed = 1234;

    fx_out ref, raw;
    const fx_data f0 = make_data(c, M_NONE, seed);
    const run_status st = run(be, dev, c, f0, false, ref);
    if (st == RUN_REFUSED && !must_run) {
        std::printf("SKIP %s: op not supported\n", tag);
        return 0;
    }
    if (st != RUN_OK || run(be, dev, c, f0, true, raw) != RUN_OK) {
        std::printf("FAIL %s: %s\n", tag, st == RUN_REFUSED ? "op not supported" : "graph did not compute");
        return 1;
    }
    ++n_run;

    int n_fail = 0;
    // none: the masked op is the zero-mask op joined with the mask on the host
    {
        size_t bad = 0;
        for (int64_t t = 0; t < c.n_tok; ++t) {
            for (int64_t p = 0; p < c.n_kv; ++p) {
                const size_t i = size_t(t) * c.n_kv + p;
                const float mv = ggml_fp16_to_fp32(f0.mask[i]);
                const float want = mv == -INFINITY ? -INFINITY : raw.score[i] + mv;
                bad += bits(ref.score[i]) != bits(want);
            }
        }
        const bool ok = bad == 0;
        n_fail += !ok;
        std::printf("%s %s none: masked op vs zero-mask op + host join: %zu of %lld values differ\n", ok ? "PASS" : "FAIL", tag, bad,
                (long long) (c.n_kv * c.n_tok));
        // the bits of mode none, to compare builds (finite data: the join of a build must not change them)
        uint64_t h = 1469598103934665603ull;
        for (const float x : ref.score) {
            h = (h ^ bits(x)) * 1099511628211ull;
        }
        std::printf("HASH %s none scores %016llx\n", tag, (unsigned long long) h);
    }

    for (int mode = M_CRAFT; mode < M_COUNT; ++mode) {
        const fx_data f = make_data(c, mode, seed);
        fx_out o;
        if (run(be, dev, c, f, false, o) != RUN_OK) {
            std::printf("FAIL %s %s: graph did not compute\n", tag, mode_name[mode]);
            ++n_fail;
            continue;
        }
        size_t masked_bad = 0, nan_neg = 0, nan_pos = 0, vis_diff = 0, tok_changed = 0, n_masked = 0;
        for (int64_t t = 0; t < c.n_tok; ++t) {
            if (!tok_is_b(c, t)) {
                continue;
            }
            for (int64_t p = 0; p < c.n_kv; ++p) {
                const size_t i = size_t(t) * c.n_kv + p;
                if (key_is_a(p)) {
                    ++n_masked;
                    masked_bad += bits(o.score[i]) != NINF_BITS;
                    if (std::isnan(o.score[i])) {
                        (std::signbit(o.score[i]) ? nan_neg : nan_pos)++;
                    }
                } else {
                    vis_diff += bits(o.score[i]) != bits(ref.score[i]);
                }
            }
            tok_changed += live_set(c, o, t) != live_set(c, ref, t);
        }
        bool ok;
        if (mode == M_OWN) {
            ok = vis_diff > 0 && tok_changed > 0 && masked_bad == 0;
            std::printf("%s %s %s (control, key %lld): visible values changed %zu, tokens with another live set %zu, masked not -inf %zu\n",
                    ok ? "PASS" : "FAIL", tag, mode_name[mode], (long long) f.own_key, vis_diff, tok_changed, masked_bad);
        } else {
            ok = masked_bad == 0 && vis_diff == 0 && tok_changed == 0;
            std::printf("%s %s %s: masked not -inf %zu of %zu, visible values changed %zu, tokens with another live set %zu\n",
                    ok ? "PASS" : "FAIL", tag, mode_name[mode], masked_bad, n_masked, vis_diff, tok_changed);
        }
        if (nan_neg + nan_pos > 0) {
            std::printf("INFO %s %s: masked NaN scores, sign bit set %zu, clear %zu\n", tag, mode_name[mode], nan_neg, nan_pos);
        }
        n_fail += !ok;
    }
    return n_fail;
}

} // namespace

int main(int argc, char ** argv) {
    ggml_backend_load_all();
    const char * dev_name = argc > 1 ? argv[1] : nullptr;

    const fx_cfg cfgs[] = {
        { GGML_TYPE_F16,  4,  1, 1000, 64 },
        { GGML_TYPE_F16,  4,  4, 1000, 64 },
        { GGML_TYPE_F16,  4,  8, 1000, 64 },
        { GGML_TYPE_F16,  4, 16, 1500, 64 },
        { GGML_TYPE_Q8_0, 4,  1, 1500, 64 },
        { GGML_TYPE_Q8_0, 4,  4, 1500, 64 },
        { GGML_TYPE_Q8_0, 4,  8, 1500, 64 },
        { GGML_TYPE_Q8_0, 4, 16, 1000, 64 },
        { GGML_TYPE_F32,  4,  4, 1000, 64 },
        { GGML_TYPE_F32,  4,  8, 1000, 64 },
        { GGML_TYPE_Q8_0, 64, 2, 1000, 64 },
        { GGML_TYPE_Q8_0, 64, 8, 1000, 64 },
        { GGML_TYPE_F32, 64,  2, 1000, 64 },
    };

    std::vector<ggml_backend_dev_t> devs;
    if (dev_name != nullptr) {
        ggml_backend_dev_t dev = ggml_backend_dev_by_name(dev_name);
        if (dev == nullptr) {
            std::printf("FAILED: no backend device %s\n", dev_name);
            return 1;
        }
        devs.push_back(dev);
    } else {
        for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
            ggml_backend_dev_t dev = ggml_backend_dev_get(i);
            const auto type = ggml_backend_dev_type(dev);
            if (type == GGML_BACKEND_DEVICE_TYPE_CPU || type == GGML_BACKEND_DEVICE_TYPE_GPU || type == GGML_BACKEND_DEVICE_TYPE_IGPU) {
                devs.push_back(dev);
            }
        }
    }

    const int n_cfg = int(sizeof(cfgs) / sizeof(cfgs[0]));
    int n_fail = 0;
    int n_dev  = 0;
    for (ggml_backend_dev_t dev : devs) {
        ggml_backend_t be = ggml_backend_dev_init(dev, nullptr);
        if (be == nullptr) {
            if (dev_name != nullptr) {
                std::printf("FAIL %s: the device does not start\n", dev_name);
                ++n_fail;
            }
            continue;
        }
        ++n_dev;
        const bool must_run = dev_name != nullptr || ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU;
        int n_run = 0;
        for (const fx_cfg & c : cfgs) {
            n_fail += run_cfg(be, dev, ggml_backend_dev_name(dev), c, must_run, n_run);
        }
        std::printf("%s: %d of %d shapes ran\n", ggml_backend_dev_name(dev), n_run, n_cfg);
        ggml_backend_free(be);
    }
    std::printf("%s: %d failed checks on %d devices\n", n_fail == 0 && n_dev > 0 ? "OK" : "FAILED", n_fail, n_dev);
    return n_fail == 0 && n_dev > 0 ? 0 : 1;
}
