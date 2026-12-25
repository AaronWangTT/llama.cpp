#include "ggml-qwen35-convpf.h"
#include "ggml-kperf.h"
#include "ggml-impl.h"

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {
constexpr int n_conv = ggml_qwen35_convpf_n_conv;

bool layout(const ggml_tensor * cur, const ggml_tensor * past, const ggml_tensor * weight) {
    if (!cur || !past || !weight || cur->type != GGML_TYPE_F32 || past->type != GGML_TYPE_F32 || weight->type != GGML_TYPE_F32) {
        return false;
    }
    const int64_t n_channels = cur->ne[0];
    const int64_t n_tokens   = cur->ne[1];
    return n_channels > 0 && n_channels % 128 == 0 && n_tokens >= ggml_qwen35_convpf_small_min_n_tokens && cur->ne[2] == 1 && cur->ne[3] == 1 &&
        cur->nb[0] == sizeof(float) && cur->nb[1] >= (size_t) n_channels*sizeof(float) && cur->nb[1] % sizeof(float) == 0 &&
        ggml_is_contiguous(past) && ggml_nelements(past) == (n_conv - 1)*n_channels && past->ne[0] == n_conv - 1 && past->ne[1] == n_channels &&
        ggml_is_contiguous(weight) && ggml_nelements(weight) == n_conv*n_channels && weight->ne[0] == n_conv && weight->ne[1] == n_channels;
}

// reference; same order of operations as SSM_CONV and SILU, then RMS_NORM and SCALE of the first n_norm channels
// (the sum of squares is a float here, the CPU RMS_NORM sums in ggml_float: close to the stock CPU ops, not bit-exact)
void convpf_cpu(ggml_tensor * dst, int ith, int, void *) {
    if (ith != 0) {
        return;
    }
    const ggml_tensor * cur_t = dst->src[0];
    const int64_t n_channels  = dst->ne[0];
    const int64_t n_tokens    = dst->ne[1];
    const size_t  stride      = cur_t->nb[1]/sizeof(float);
    const float * cur    = static_cast<const float *>(cur_t->data);
    const float * past   = static_cast<const float *>(dst->src[1]->data);
    const float * weight = static_cast<const float *>(dst->src[2]->data);
    float *       out    = static_cast<float *>(dst->data);
    for (int64_t c = 0; c < n_channels; ++c) {
        for (int64_t t = 0; t < n_tokens; ++t) {
            float sum = 0.0f;
            for (int j = 0; j < n_conv; ++j) {
                const int64_t tj = t + j - (n_conv - 1);
                const float   x  = tj < 0 ? past[c*(n_conv - 1) + tj + (n_conv - 1)] : cur[tj*stride + c];
                sum += x*weight[c*n_conv + j];
            }
            out[t*n_channels + c] = sum/(1.0f + expf(-sum));
        }
    }
    constexpr int head = 128;
    const int64_t n_norm = ggml_get_op_params_i32(dst, ggml_qwen35_convpf_slot_n_norm);
    const float   eps    = ggml_get_op_params_f32(dst, ggml_qwen35_convpf_slot_eps);
    const float   scale  = ggml_get_op_params_f32(dst, ggml_qwen35_convpf_slot_scale);
    for (int64_t t = 0; t < n_tokens; ++t) {
        for (int64_t h = 0; h < n_norm/head; ++h) {
            float * y = out + t*n_channels + h*head;
            float sum = 0.0f;
            for (int i = 0; i < head; ++i) {
                sum += y[i]*y[i];
            }
            const float norm = 1.0f/sqrtf(sum/head + eps);
            for (int i = 0; i < head; ++i) {
                y[i] = scale*(norm*y[i]);
            }
        }
    }
}

bool convl2_on(const int32_t model) {
    return (model == ggml_qwen35_convl2_model_qwen35 && ggml_qwen35_convl2_enabled()) ||
        (model == ggml_qwen35_convl2_model_qwen35moe && ggml_q35moe_convl2_enabled());
}

constexpr int gdn_head = 128;

// gdnpf_conv: shapes of the op, see ggml_q35moe_try_gdnpf_conv
bool gdnpf_conv_layout(const ggml_tensor * cur, const ggml_tensor * past, const ggml_tensor * weight, const ggml_tensor * g, const ggml_tensor * beta,
        const ggml_tensor * state, const int64_t n_k_heads) {
    if (!layout(cur, past, weight) || !g || !beta || !state || g->type != GGML_TYPE_F32 || beta->type != GGML_TYPE_F32 || state->type != GGML_TYPE_F32) {
        return false;
    }
    const int64_t n_tokens = cur->ne[1];
    const int64_t H        = state->ne[2];
    return n_k_heads > 0 && cur->ne[0] == 2*n_k_heads*gdn_head + H*gdn_head &&
        state->ne[0] == gdn_head && state->ne[1] == gdn_head && state->ne[3] == 1 && ggml_is_contiguous(state) &&
        g->ne[0] == 1 && g->ne[1] == H && g->ne[2] == n_tokens && g->ne[3] == 1 && ggml_is_contiguous(g) &&
        ggml_are_same_shape(g, beta) && ggml_is_contiguous(beta) && H % n_k_heads == 0;
}

// reference: the convl2 op, then the delta net of one slot (gated_delta_net with a scalar gate, value head h reads q/k head h % n_k_heads)
void gdnpf_conv_cpu(ggml_tensor * dst, int ith, int, void *) {
    if (ith != 0) {
        return;
    }
    const ggml_tensor * cur_t = dst->src[0];
    const int64_t n_channels  = cur_t->ne[0];
    const int64_t n_tokens    = cur_t->ne[1];
    const size_t  stride      = cur_t->nb[1]/sizeof(float);
    const int64_t n_k         = ggml_get_op_params_i32(dst, ggml_q35moe_gdnpf_conv_slot_n_k_heads);
    const float   eps         = ggml_get_op_params_f32(dst, ggml_q35moe_gdnpf_conv_slot_eps);
    const float   l2_scale    = ggml_get_op_params_f32(dst, ggml_q35moe_gdnpf_conv_slot_scale);
    const int64_t H           = dst->src[5]->ne[2];
    const int64_t key         = n_k*gdn_head;
    const float * cur    = static_cast<const float *>(cur_t->data);
    const float * past   = static_cast<const float *>(dst->src[1]->data);
    const float * weight = static_cast<const float *>(dst->src[2]->data);
    const float * g      = static_cast<const float *>(dst->src[3]->data);
    const float * beta   = static_cast<const float *>(dst->src[4]->data);
    const float * s0     = static_cast<const float *>(dst->src[5]->data);
    float *       out    = static_cast<float *>(dst->data);

    std::vector<float> y(n_channels*n_tokens);
    for (int64_t c = 0; c < n_channels; ++c) {
        for (int64_t t = 0; t < n_tokens; ++t) {
            float sum = 0.0f;
            for (int j = 0; j < n_conv; ++j) {
                const int64_t tj = t + j - (n_conv - 1);
                const float   x  = tj < 0 ? past[c*(n_conv - 1) + tj + (n_conv - 1)] : cur[tj*stride + c];
                sum += x*weight[c*n_conv + j];
            }
            y[t*n_channels + c] = sum/(1.0f + expf(-sum));
        }
    }
    for (int64_t t = 0; t < n_tokens; ++t) {
        for (int64_t h = 0; h < 2*n_k; ++h) {
            float * r = y.data() + t*n_channels + h*gdn_head;
            float sum = 0.0f;
            for (int i = 0; i < gdn_head; ++i) {
                sum += r[i]*r[i];
            }
            const float norm = 1.0f/sqrtf(sum/gdn_head + eps);
            for (int i = 0; i < gdn_head; ++i) {
                r[i] = l2_scale*(norm*r[i]);
            }
        }
    }
    const float scale = 1.0f/sqrtf((float) gdn_head);
    float * state_out = out + gdn_head*H*n_tokens;
    std::memcpy(state_out, s0, sizeof(float)*gdn_head*gdn_head*H);
    for (int64_t h = 0; h < H; ++h) {
        const int64_t hk = h % n_k;
        float * S = state_out + h*gdn_head*gdn_head; // S[col*128 + i]: row i of value column col
        for (int64_t t = 0; t < n_tokens; ++t) {
            const float * q = y.data() + t*n_channels + hk*gdn_head;
            const float * k = q + key;
            const float * v = y.data() + t*n_channels + 2*key + h*gdn_head;
            const float gv = expf(g[t*H + h]);
            const float bv = beta[t*H + h];
            for (int col = 0; col < gdn_head; ++col) {
                float * Sc = S + col*gdn_head;
                float kv = 0.0f;
                for (int i = 0; i < gdn_head; ++i) {
                    kv += Sc[i]*k[i];
                }
                const float delta = (v[col] - gv*kv)*bv;
                float attn = 0.0f;
                for (int i = 0; i < gdn_head; ++i) {
                    Sc[i] = gv*Sc[i] + k[i]*delta;
                    attn += Sc[i]*q[i];
                }
                out[(t*H + h)*gdn_head + col] = attn*scale;
            }
        }
    }
}
} // namespace

bool ggml_qwen35_convpf_enabled() {
    return ggml_kperf_on(GGML_KPERF_QWEN35_CONVPF);
}

bool ggml_qwen35_convpf_small_enabled() {
    return ggml_kperf_on(GGML_KPERF_QWEN35_CONVPF_SMALL);
}

bool ggml_q35moe_convpf_enabled() {
    return ggml_kperf_on(GGML_KPERF_QWEN35MOE_CONVPF);
}

bool ggml_q35moe_convpfrs_enabled() {
    return ggml_kperf_on(GGML_KPERF_QWEN35MOE_CONVPFRS);
}

bool ggml_qwen35_convl2_enabled() {
    return ggml_kperf_on(GGML_KPERF_QWEN35_CONVL2);
}

bool ggml_q35moe_convl2_enabled() {
    return ggml_kperf_on(GGML_KPERF_QWEN35MOE_CONVL2);
}

ggml_tensor * ggml_qwen35_try_convpf(ggml_context * ctx, ggml_tensor * cur, ggml_tensor * past, ggml_tensor * weight) {
    // each graph checks its own switch before it asks for the op
    if ((!ggml_qwen35_convpf_enabled() && !ggml_q35moe_convpf_enabled()) || !layout(cur, past, weight)) {
        return nullptr;
    }
    ggml_tensor * args[] = { cur, past, weight };
    return ggml_custom_4d(ctx, GGML_TYPE_F32, cur->ne[0], cur->ne[1], 1, 1, args, 3, convpf_cpu, 1, nullptr);
}

ggml_tensor * ggml_qwen35_try_convpf_l2(ggml_context * ctx, ggml_tensor * cur, ggml_tensor * past, ggml_tensor * weight, const int64_t n_norm,
        const float eps, const float scale, const int32_t model) {
    if (!convl2_on(model) || n_norm <= 0 || n_norm % 128 != 0 || !cur || n_norm > cur->ne[0]) {
        return nullptr;
    }
    ggml_tensor * op = ggml_qwen35_try_convpf(ctx, cur, past, weight);
    if (op) {
        ggml_set_op_params_i32(op, ggml_qwen35_convpf_slot_n_norm, (int32_t) n_norm);
        ggml_set_op_params_i32(op, ggml_qwen35_convpf_slot_model,  model);
        ggml_set_op_params_f32(op, ggml_qwen35_convpf_slot_eps,    eps);
        ggml_set_op_params_f32(op, ggml_qwen35_convpf_slot_scale,  scale);
    }
    return op;
}

bool ggml_q35moe_gdnpf_conv_enabled() {
    return ggml_kperf_on(GGML_KPERF_QWEN35MOE_GDNPF_CONV);
}

bool ggml_qwen35_gdnpf_conv_enabled() {
    return ggml_kperf_on(GGML_KPERF_QWEN35_GDNPF_CONV) && ggml_qwen35_convpf_enabled() && ggml_qwen35_convl2_enabled();
}

static bool gdnpf_conv_on(const int32_t model) {
    return (model == ggml_qwen35_convl2_model_qwen35 && ggml_qwen35_gdnpf_conv_enabled()) ||
        (model == ggml_qwen35_convl2_model_qwen35moe && ggml_q35moe_gdnpf_conv_enabled());
}

static ggml_tensor * try_gdnpf_conv(ggml_context * ctx, ggml_tensor * cur, ggml_tensor * past, ggml_tensor * weight, ggml_tensor * g,
        ggml_tensor * beta, ggml_tensor * state, const int64_t n_k_heads, const float eps, const float scale, const int32_t model) {
    if (!gdnpf_conv_on(model) || !gdnpf_conv_layout(cur, past, weight, g, beta, state, n_k_heads)) {
        return nullptr;
    }
    const int64_t H = state->ne[2];
    ggml_tensor * args[] = { cur, past, weight, g, beta, state };
    ggml_tensor * op = ggml_custom_4d(ctx, GGML_TYPE_F32, gdn_head*H, cur->ne[1] + gdn_head, 1, 1, args, 6, gdnpf_conv_cpu, 1, nullptr);
    ggml_set_op_params_i32(op, ggml_q35moe_gdnpf_conv_slot_n_k_heads, (int32_t) n_k_heads);
    ggml_set_op_params_f32(op, ggml_q35moe_gdnpf_conv_slot_eps,       eps);
    ggml_set_op_params_f32(op, ggml_q35moe_gdnpf_conv_slot_scale,     scale);
    ggml_set_op_params_i32(op, ggml_q35moe_gdnpf_conv_slot_model,     model);
    return op;
}

ggml_tensor * ggml_q35moe_try_gdnpf_conv(ggml_context * ctx, ggml_tensor * cur, ggml_tensor * past, ggml_tensor * weight, ggml_tensor * g,
        ggml_tensor * beta, ggml_tensor * state, const int64_t n_k_heads, const float eps, const float scale) {
    return try_gdnpf_conv(ctx, cur, past, weight, g, beta, state, n_k_heads, eps, scale, ggml_qwen35_convl2_model_qwen35moe);
}

ggml_tensor * ggml_qwen35_try_gdnpf_conv(ggml_context * ctx, ggml_tensor * cur, ggml_tensor * past, ggml_tensor * weight, ggml_tensor * g,
        ggml_tensor * beta, ggml_tensor * state, const int64_t n_k_heads, const float eps, const float scale) {
    return try_gdnpf_conv(ctx, cur, past, weight, g, beta, state, n_k_heads, eps, scale, ggml_qwen35_convl2_model_qwen35);
}

bool ggml_q35moe_is_gdnpf_conv(const ggml_tensor * op) {
    if (!op || op->op != GGML_OP_CUSTOM || op->view_src || op->type != GGML_TYPE_F32 || op->ne[2] != 1 || op->ne[3] != 1) {
        return false;
    }
    ggml_custom_op_params p;
    static_assert(sizeof(p) <= ggml_q35moe_gdnpf_conv_slot_n_k_heads*sizeof(int32_t) &&
        (ggml_q35moe_gdnpf_conv_slot_model + 1)*sizeof(int32_t) <= GGML_MAX_OP_PARAMS, "the gdnpf_conv slots must follow the custom op params");
    std::memcpy(&p, op->op_params, sizeof(p));
    if (p.fun != gdnpf_conv_cpu || p.userdata || p.n_tasks != 1 || !gdnpf_conv_on(ggml_get_op_params_i32(op, ggml_q35moe_gdnpf_conv_slot_model))) {
        return false;
    }
    for (int j = 6; j < GGML_MAX_SRC; ++j) {
        if (op->src[j]) {
            return false;
        }
    }
    const int64_t n_k = ggml_get_op_params_i32(op, ggml_q35moe_gdnpf_conv_slot_n_k_heads);
    return gdnpf_conv_layout(op->src[0], op->src[1], op->src[2], op->src[3], op->src[4], op->src[5], n_k) &&
        op->ne[0] == gdn_head*op->src[5]->ne[2] && op->ne[1] == op->src[0]->ne[1] + gdn_head;
}

bool ggml_qwen35_is_convpf(const ggml_tensor * op) {
    if (!op || op->op != GGML_OP_CUSTOM || op->view_src || op->type != GGML_TYPE_F32 || op->ne[2] != 1 || op->ne[3] != 1) {
        return false;
    }
    ggml_custom_op_params p;
    static_assert(sizeof(p) <= GGML_MAX_OP_PARAMS, "custom op params must fit");
    static_assert(sizeof(p) <= ggml_qwen35_convpf_slot_n_norm*sizeof(int32_t) && (ggml_qwen35_convpf_slot_scale + 1)*sizeof(int32_t) <= GGML_MAX_OP_PARAMS,
        "the convl2 slots must follow the custom op params");
    std::memcpy(&p, op->op_params, sizeof(p));
    if (p.fun != convpf_cpu || p.userdata || p.n_tasks != 1) {
        return false;
    }
    for (int j = 3; j < GGML_MAX_SRC; ++j) {
        if (op->src[j]) {
            return false;
        }
    }
    const int32_t n_norm = ggml_get_op_params_i32(op, ggml_qwen35_convpf_slot_n_norm);
    if (n_norm != 0 && (n_norm < 0 || n_norm % 128 != 0 || n_norm > op->ne[0] || !convl2_on(ggml_get_op_params_i32(op, ggml_qwen35_convpf_slot_model)))) {
        return false;
    }
    return layout(op->src[0], op->src[1], op->src[2]) && op->src[0]->ne[0] == op->ne[0] && op->src[0]->ne[1] == op->ne[1];
}
