#include "ggml-qwen4-qsa.h"
#include "ggml-kperf.h"
#include "ggml-impl.h"
#include "ggml-quants.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace {

constexpr int DKQ_REQ = 256;
constexpr int DV_REQ  = 256;
constexpr int GQA_REQ = 8;

bool layout_ok(
        const ggml_tensor * q,
        const ggml_tensor * k,
        const ggml_tensor * v,
        const ggml_tensor * pool_idxs,
        const ggml_tensor * tail_idxs,
        const ggml_tensor * top_k,
        const ggml_tensor * score,
        const int32_t       n_sel) {
    if (!q || !k || !v || !pool_idxs || !tail_idxs || !top_k) {
        return false;
    }
    if (q->type != GGML_TYPE_F32 || k->type != v->type ||
            (k->type != GGML_TYPE_Q8_0 && k->type != GGML_TYPE_F16)) {
        return false;
    }
    if (pool_idxs->type != GGML_TYPE_I32 || tail_idxs->type != GGML_TYPE_I32 || top_k->type != GGML_TYPE_I32) {
        return false;
    }
    if (score && score->type != GGML_TYPE_F32) {
        return false;
    }

    const int64_t n_seq_tokens = q->ne[1];
    const int64_t n_head       = q->ne[2];
    const int64_t n_stream     = q->ne[3];
    const int64_t n_kv         = k->ne[1];
    const int64_t n_head_kv    = k->ne[2];
    const int64_t n_tokens     = n_seq_tokens * n_stream;

    if (q->ne[0] != DKQ_REQ || k->ne[0] != DKQ_REQ || v->ne[0] != DV_REQ) {
        return false;
    }
    if (n_seq_tokens < 1 || n_head_kv < 1 || n_stream < 1 || n_kv < 1 || n_kv >= (int64_t(1) << 24)) {
        return false;
    }
    if (n_head != GQA_REQ * n_head_kv || v->ne[1] != n_kv || v->ne[2] != n_head_kv || k->ne[3] != n_stream || v->ne[3] != n_stream) {
        return false;
    }

    // Non-transposed contiguous dim-0 on Q, K, V and aligned row strides.
    if (q->nb[0] != sizeof(float) || q->nb[1] % 8 != 0 || q->nb[2] % 8 != 0 || q->nb[3] % 8 != 0) {
        return false;
    }
    const size_t kv_align = k->type == GGML_TYPE_F16 ? 16 : 4;
    if (k->nb[0] != ggml_type_size(k->type) || v->nb[0] != ggml_type_size(v->type)) {
        return false;
    }
    if (k->nb[1] % kv_align != 0 || k->nb[2] % kv_align != 0 || k->nb[3] % kv_align != 0 ||
            v->nb[1] % kv_align != 0 || v->nb[2] % kv_align != 0 || v->nb[3] % kv_align != 0) {
        return false;
    }

    const int64_t kpool      = pool_idxs->ne[0];
    const int64_t n_pool     = pool_idxs->ne[1];
    const int64_t n_tail     = tail_idxs->ne[0];
    const int64_t n_top_pool = top_k->ne[0];

    if (kpool < 1 || n_pool < 1 || n_tail < 0 || n_top_pool < 1 || n_top_pool > n_pool) {
        return false;
    }
    if (!ggml_is_contiguous(pool_idxs) || pool_idxs->ne[2] != 1 || pool_idxs->ne[3] != 1) {
        return false;
    }
    if (!ggml_is_contiguous(tail_idxs) || tail_idxs->ne[1] != n_tokens || tail_idxs->ne[2] != 1 || tail_idxs->ne[3] != 1) {
        return false;
    }
    if (!ggml_is_contiguous(top_k) || top_k->ne[1] != n_tokens || top_k->ne[2] != 1 || top_k->ne[3] != 1) {
        return false;
    }
    if (score && (!ggml_is_contiguous(score) || score->ne[0] != n_pool || score->ne[1] != n_tokens || score->ne[2] != 1 || score->ne[3] != 1)) {
        return false;
    }

    const int64_t expected_n_sel = kpool * n_top_pool + n_tail;
    if (n_sel <= 0 || int64_t(n_sel) != expected_n_sel) {
        return false;
    }

    return true;
}

void dequant_row_f32(const ggml_tensor * t, const int64_t row, const int64_t head, const int64_t stream, float * out) {
    const char * ptr = static_cast<const char *>(t->data) + stream * t->nb[3] + head * t->nb[2] + row * t->nb[1];
    if (t->type == GGML_TYPE_F16) {
        const ggml_fp16_t * h = reinterpret_cast<const ggml_fp16_t *>(ptr);
        for (int64_t d = 0; d < t->ne[0]; ++d) {
            out[d] = GGML_FP16_TO_FP32(h[d]);
        }
    } else {
        dequantize_row_q8_0(reinterpret_cast<const block_q8_0 *>(ptr), out, t->ne[0]);
    }
}

// Reference CPU fallback (matches TOP_K_MASK + FLASH_ATTN_EXT semantics).
void qsa_pfattn_cpu(ggml_tensor * dst, int ith, int, void *) {
    if (ith != 0) {
        return;
    }
    const ggml_tensor * q         = dst->src[0];
    const ggml_tensor * k         = dst->src[1];
    const ggml_tensor * v         = dst->src[2];
    const ggml_tensor * pool_idxs = dst->src[3];
    const ggml_tensor * tail_idxs = dst->src[4];
    const ggml_tensor * top_k     = dst->src[5];
    const ggml_tensor * score     = dst->src[6];

    const float   scale        = ggml_get_op_params_f32(dst, ggml_qwen4_qsa_pfattn_slot_scale);
    const int64_t DKQ          = q->ne[0];
    const int64_t DV           = v->ne[0];
    const int64_t n_seq_tokens = q->ne[1];
    const int64_t n_head       = q->ne[2];
    const int64_t n_stream     = q->ne[3];
    const int64_t n_kv         = k->ne[1];
    const int64_t n_head_kv    = k->ne[2];
    const int64_t gqa          = n_head / n_head_kv;
    const int64_t kpool        = pool_idxs->ne[0];
    const int64_t n_pool       = pool_idxs->ne[1];
    const int64_t n_tail       = tail_idxs->ne[0];
    const int64_t n_top_pool   = top_k->ne[0];

    const int32_t * pool_p  = static_cast<const int32_t *>(pool_idxs->data);
    const int32_t * tail_p  = static_cast<const int32_t *>(tail_idxs->data);
    const int32_t * top_p   = static_cast<const int32_t *>(top_k->data);
    const float   * score_p = score ? static_cast<const float *>(score->data) : nullptr;
    float         * out_p   = static_cast<float *>(dst->data);

    std::vector<int32_t> live;
    std::vector<float>   k_row(DKQ), v_row(DV), acc(DV), scores;

    for (int64_t s = 0; s < n_stream; ++s) {
        for (int64_t t = 0; t < n_seq_tokens; ++t) {
            const int64_t tok = s * n_seq_tokens + t;
            live.clear();
            for (int64_t i = 0; i < n_top_pool; ++i) {
                const int32_t p = top_p[tok * n_top_pool + i];
                if (p < 0 || p >= n_pool) {
                    continue;
                }
                if (score_p && !(score_p[tok * n_pool + p] > -INFINITY)) {
                    continue;
                }
                for (int64_t m = 0; m < kpool; ++m) {
                    const int32_t c = pool_p[int64_t(p) * kpool + m];
                    if (c >= 0 && c < n_kv) {
                        live.push_back(c);
                    }
                }
            }
            for (int64_t e = 0; e < n_tail; ++e) {
                const int32_t c = tail_p[tok * n_tail + e];
                if (c >= 0 && c < n_kv) {
                    live.push_back(c);
                }
            }
            std::sort(live.begin(), live.end());
            live.erase(std::unique(live.begin(), live.end()), live.end());

            scores.resize(live.size());
            for (int64_t h = 0; h < n_head; ++h) {
                const int64_t h_kv = h / gqa;
                const float * q_ptr = reinterpret_cast<const float *>(
                        static_cast<const char *>(q->data) + s * q->nb[3] + h * q->nb[2] + t * q->nb[1]);
                float * dst_ptr = out_p + ((s * n_seq_tokens + t) * n_head + h) * DV;

                if (live.empty()) {
                    for (int64_t d = 0; d < DV; ++d) {
                        dst_ptr[d] = NAN;
                    }
                    continue;
                }

                float max_s = -INFINITY;
                for (size_t j = 0; j < live.size(); ++j) {
                    dequant_row_f32(k, live[j], h_kv, s, k_row.data());
                    float dot = 0.0f;
                    for (int64_t d = 0; d < DKQ; ++d) {
                        dot += q_ptr[d] * k_row[d];
                    }
                    const float sc = dot * scale;
                    scores[j] = sc;
                    if (sc > max_s) {
                        max_s = sc;
                    }
                }

                std::fill(acc.begin(), acc.end(), 0.0f);
                float sum_w = 0.0f;
                for (size_t j = 0; j < live.size(); ++j) {
                    const float w = expf(scores[j] - max_s);
                    sum_w += w;
                    dequant_row_f32(v, live[j], h_kv, s, v_row.data());
                    for (int64_t d = 0; d < DV; ++d) {
                        acc[d] += w * v_row[d];
                    }
                }
                for (int64_t d = 0; d < DV; ++d) {
                    dst_ptr[d] = acc[d] / sum_w;
                }
            }
        }
    }
}

} // namespace

bool ggml_qwen4_qsa_pfattn_enabled() {
    return ggml_kperf_on(GGML_KPERF_QWEN4_QSA_PFATTN);
}

ggml_tensor * ggml_qwen4_try_qsa_pfattn(
        ggml_context * ctx,
        ggml_tensor  * q,
        ggml_tensor  * k,
        ggml_tensor  * v,
        ggml_tensor  * pool_idxs,
        ggml_tensor  * tail_idxs,
        ggml_tensor  * top_k,
        ggml_tensor  * score,
        int32_t        n_sel,
        float          scale) {
    if (!ggml_qwen4_qsa_pfattn_enabled() || !layout_ok(q, k, v, pool_idxs, tail_idxs, top_k, score, n_sel)) {
        return nullptr;
    }

    ggml_tensor * args[7] = { q, k, v, pool_idxs, tail_idxs, top_k, score };
    const int n_args = score ? 7 : 6;

    ggml_tensor * dst = ggml_custom_4d(
            ctx, GGML_TYPE_F32, v->ne[0], q->ne[2], q->ne[1], q->ne[3],
            args, n_args, qsa_pfattn_cpu, 1, nullptr);

    static_assert(sizeof(ggml_custom_op_params) <= ggml_qwen4_qsa_pfattn_slot_n_sel * sizeof(int32_t),
                  "op_params collides with ggml_custom_op_params");
    static_assert((ggml_qwen4_qsa_pfattn_slot_scale + 1) * sizeof(int32_t) <= GGML_MAX_OP_PARAMS,
                  "op_params overflows GGML_MAX_OP_PARAMS");

    ggml_set_op_params_i32(dst, ggml_qwen4_qsa_pfattn_slot_n_sel, n_sel);
    ggml_set_op_params_f32(dst, ggml_qwen4_qsa_pfattn_slot_scale, scale);
    return dst;
}

bool ggml_qwen4_is_qsa_pfattn(const ggml_tensor * op) {
    if (!op || op->op != GGML_OP_CUSTOM) {
        return false;
    }
    ggml_custom_op_params p;
    std::memcpy(&p, op->op_params, sizeof(p));
    return p.fun == qsa_pfattn_cpu;
}
