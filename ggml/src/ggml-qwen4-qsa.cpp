#include "ggml-qwen4-qsa.h"
#include "ggml-kperf.h"
#include "ggml-impl.h"
#include "ggml-quants.h"
#include "ggml-cuda/qwen4-qsa-tok-d0.h"
#include "ggml-cuda/qwen4-qsa-tok-limits.h"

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
    if (pool_idxs->type != GGML_TYPE_I32 || tail_idxs->type != GGML_TYPE_I32 || top_k->type != GGML_TYPE_I32 ||
            (score != nullptr && score->type != GGML_TYPE_F32)) {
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
    if (score != nullptr && (!ggml_is_contiguous(score) || score->ne[0] != n_pool || score->ne[1] != n_tokens ||
            score->ne[2] != 1 || score->ne[3] != 1)) {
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

// qwen4.qsa_dec_direct has the same reference; its own function tells the two ops apart
void qsa_dec_cpu(ggml_tensor * dst, int ith, int nth, void * userdata) {
    GGML_ASSERT(dst->src[0]->ne[1] <= 4);
    qsa_pfattn_cpu(dst, ith, nth, userdata);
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
    const int n_args = score != nullptr ? 7 : 6;
    ggml_tensor * dst = ggml_custom_4d(
            ctx, GGML_TYPE_F32, v->ne[0], q->ne[2], q->ne[1], q->ne[3],
            args, n_args, qsa_pfattn_cpu, 1, nullptr);

    static_assert(sizeof(ggml_custom_op_params) <= ggml_qwen4_qsa_pfattn_slot_n_sel * sizeof(int32_t),
                  "op_params collides with ggml_custom_op_params");
    static_assert((ggml_qwen4_qsa_pfattn_slot_ws + 1) * sizeof(int32_t) <= GGML_MAX_OP_PARAMS,
                  "op_params overflows GGML_MAX_OP_PARAMS");

    ggml_set_op_params_i32(dst, ggml_qwen4_qsa_pfattn_slot_n_sel, n_sel);
    ggml_set_op_params_f32(dst, ggml_qwen4_qsa_pfattn_slot_scale, scale);
    ggml_set_op_params_i32(dst, ggml_qwen4_qsa_pfattn_slot_ws, ggml_kperf_on(GGML_KPERF_QWEN4_QSA_WS_ALLOC) ? ggml_qwen4_qsa_ws_flag : 0);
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

bool ggml_qwen4_qsa_dec_enabled() {
    return ggml_kperf_on(GGML_KPERF_QWEN4_QSA_DEC_DIRECT);
}

ggml_tensor * ggml_qwen4_try_qsa_dec(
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
    if (!ggml_qwen4_qsa_dec_enabled() || !layout_ok(q, k, v, pool_idxs, tail_idxs, top_k, score, n_sel) || q->ne[1] > 4) {
        return nullptr;
    }

    ggml_tensor * args[7] = { q, k, v, pool_idxs, tail_idxs, top_k, score };
    const int n_args = score != nullptr ? 7 : 6;
    ggml_tensor * dst = ggml_custom_4d(
            ctx, GGML_TYPE_F32, v->ne[0], q->ne[2], q->ne[1], q->ne[3],
            args, n_args, qsa_dec_cpu, 1, nullptr);

    ggml_set_op_params_i32(dst, ggml_qwen4_qsa_pfattn_slot_n_sel, n_sel);
    ggml_set_op_params_f32(dst, ggml_qwen4_qsa_pfattn_slot_scale, scale);
    return dst;
}

bool ggml_qwen4_is_qsa_dec(const ggml_tensor * op) {
    if (!op || op->op != GGML_OP_CUSTOM) {
        return false;
    }
    ggml_custom_op_params p;
    std::memcpy(&p, op->op_params, sizeof(p));
    return p.fun == qsa_dec_cpu;
}

namespace {

constexpr int IDX_DIM_REQ = 128;

bool indexer_layout_ok(
        const ggml_tensor * q,
        const ggml_tensor * k_table,
        const ggml_tensor * pool_cells,
        const ggml_tensor * weights,
        const ggml_tensor * pool_mask) {
    if (!q || !k_table || !pool_cells || !weights || !pool_mask) {
        return false;
    }
    if (q->type != GGML_TYPE_F32 || pool_cells->type != GGML_TYPE_I32 || weights->type != GGML_TYPE_F32 ||
            (pool_mask->type != GGML_TYPE_F16 && pool_mask->type != GGML_TYPE_I32)) {
        return false;
    }
    if (k_table->type != GGML_TYPE_Q8_0 && k_table->type != GGML_TYPE_F16 &&
            k_table->type != GGML_TYPE_BF16 && k_table->type != GGML_TYPE_F32) {
        return false;
    }

    const int64_t n_embd   = q->ne[0];
    const int64_t n_head   = q->ne[1];
    const int64_t n_batch  = q->ne[2];
    const int64_t n_stream = q->ne[3];
    const int64_t n_cells  = k_table->ne[1];
    const int64_t n_pool   = pool_cells->ne[0];

    if (n_embd != IDX_DIM_REQ || n_head < 1 || n_batch < 1 || n_stream < 1 || n_cells < 1 || n_pool < 1) {
        return false;
    }
    if (k_table->ne[0] != IDX_DIM_REQ || k_table->ne[2] != 1 || k_table->ne[3] != 1) {
        return false;
    }
    if (!ggml_is_contiguous(pool_cells) || pool_cells->ne[1] != 1 || pool_cells->ne[2] != 1 || pool_cells->ne[3] != 1) {
        return false;
    }
    if (weights->ne[0] != n_head || weights->ne[1] != n_batch || weights->ne[2] != 1 || weights->ne[3] != n_stream) {
        return false;
    }
    const bool range_mask = pool_mask->type == GGML_TYPE_I32;
    if ((range_mask ? (pool_mask->ne[0] != 2) : (pool_mask->ne[0] != n_pool)) ||
            pool_mask->ne[1] != n_batch || pool_mask->ne[2] != 1 ||
            pool_mask->ne[3] < 1 || (n_stream % pool_mask->ne[3]) != 0) {
        return false;
    }

    // Alignment and contiguous inner row checks.
    if (q->nb[0] != sizeof(float) || q->nb[1] % 16 != 0 || q->nb[2] % 16 != 0 || q->nb[3] % 16 != 0) {
        return false;
    }
    if (weights->nb[0] != sizeof(float) ||
            pool_mask->nb[0] != (range_mask ? sizeof(int32_t) : sizeof(ggml_fp16_t))) {
        return false;
    }
    if (k_table->nb[0] != ggml_type_size(k_table->type)) {
        return false;
    }
    const size_t k_align = (k_table->type == GGML_TYPE_Q8_0) ? 2 : 16;
    if (k_table->nb[1] < ggml_row_size(k_table->type, IDX_DIM_REQ) || (k_table->nb[1] % k_align) != 0) {
        return false;
    }
    return true;
}

// qwen4.qsa_kcompact: the single-stream indexer with persistent slot tables and per-pool codes.
bool kcmp_layout_ok(
        const ggml_tensor * q,
        const ggml_tensor * k_table,
        const ggml_tensor * pool_cells,
        const ggml_tensor * weights,
        const ggml_tensor * pool_mask,
        const ggml_tensor * cmp_qs,
        const ggml_tensor * cmp_d,
        const ggml_tensor * pool_slot) {
    if (!indexer_layout_ok(q, k_table, pool_cells, weights, pool_mask) || !cmp_qs || !pool_slot) {
        return false;
    }
    if (q->ne[2] >= ggml_qwen4_qsa_vec_max_t || q->ne[3] != 1) {
        return false;
    }
    if (k_table->type == GGML_TYPE_F16) {
        if (q->ne[1] != 4 || q->ne[2] != 1 || pool_mask->type != GGML_TYPE_I32 ||
                cmp_qs->type != GGML_TYPE_F16 || cmp_qs == k_table || cmp_d != nullptr) {
            return false;
        }
    } else if (k_table->type != GGML_TYPE_Q8_0 || cmp_qs->type != GGML_TYPE_I8 || !cmp_d ||
            cmp_d->type != GGML_TYPE_F16 || !ggml_is_contiguous(cmp_d) || cmp_d->ne[0] != k_table->ne[0] / QK8_0 ||
            cmp_d->ne[1] != cmp_qs->ne[1] || cmp_d->ne[2] != 1 || cmp_d->ne[3] != 1) {
        return false;
    }
    if (cmp_qs->ne[0] != k_table->ne[0] || cmp_qs->ne[2] != 1 || cmp_qs->ne[3] != 1 ||
            cmp_qs->nb[1] != ggml_row_size(cmp_qs->type, cmp_qs->ne[0]) || !ggml_is_contiguous(cmp_qs)) {
        return false;
    }
    if (pool_slot->type != GGML_TYPE_I32 || !ggml_is_contiguous(pool_slot) || pool_slot->ne[0] != pool_cells->ne[0] ||
            pool_slot->ne[1] != 1 || pool_slot->ne[2] != 1 || pool_slot->ne[3] != 1) {
        return false;
    }
    // codes -1 and <= -2 must not collide with a slot index; the tables hold whole groups of 4 slots
    return cmp_qs->ne[1] >= 1 && cmp_qs->ne[1] <= INT32_MAX - 2 && cmp_qs->ne[1] % 4 == 0;
}

void dequant_idx_row_f32(const ggml_tensor * k_table, const int32_t cell, float * out) {
    const int64_t n = k_table->ne[0];
    if (cell < 0 || cell >= k_table->ne[1]) {
        std::fill(out, out + n, 0.0f);
        return;
    }
    const char * ptr = static_cast<const char *>(k_table->data) + int64_t(cell) * k_table->nb[1];
    if (k_table->type == GGML_TYPE_F32) {
        std::memcpy(out, ptr, n * sizeof(float));
    } else if (k_table->type == GGML_TYPE_F16) {
        const ggml_fp16_t * h = reinterpret_cast<const ggml_fp16_t *>(ptr);
        for (int64_t d = 0; d < n; ++d) {
            out[d] = GGML_FP16_TO_FP32(h[d]);
        }
    } else if (k_table->type == GGML_TYPE_BF16) {
        const ggml_bf16_t * b = reinterpret_cast<const ggml_bf16_t *>(ptr);
        for (int64_t d = 0; d < n; ++d) {
            out[d] = GGML_BF16_TO_FP32(b[d]);
        }
    } else {
        dequantize_row_q8_0(reinterpret_cast<const block_q8_0 *>(ptr), out, n);
    }
}

// CPU fallback for ggml_get_rows(k_table, pool_cells) + ggml_lightning_indexer (accumulates in full F32;
// stock GPU lightning_indexer_kernel_tile stages K in half2, so this is a functional fallback rather than a
// bit-exact reference for the GPU path).
template <typename F>
void qsa_indexer_score_cpu(ggml_tensor * dst, F && load_k_row) {
    const ggml_tensor * q          = dst->src[0];
    const ggml_tensor * pool_cells = dst->src[2];
    const ggml_tensor * weights    = dst->src[3];
    const ggml_tensor * pool_mask  = dst->src[4];

    const int64_t n_embd   = q->ne[0];
    const int64_t n_head   = q->ne[1];
    const int64_t n_batch  = q->ne[2];
    const int64_t n_stream = q->ne[3];
    const int64_t n_pool   = pool_cells->ne[0];
    const int64_t nem3     = pool_mask->ne[3];

    std::vector<float> k_row(n_embd);

    for (int64_t p = 0; p < n_pool; ++p) {
        load_k_row(p, k_row.data());
        for (int64_t s = 0; s < n_stream; ++s) {
            for (int64_t t = 0; t < n_batch; ++t) {
                const float * w_ptr = reinterpret_cast<const float *>(
                        static_cast<const char *>(weights->data) + t * weights->nb[1] + s * weights->nb[3]);
                const char * m_raw = static_cast<const char *>(pool_mask->data) + t * pool_mask->nb[1] + (s % nem3) * pool_mask->nb[3];
                float m_val = 0.0f;
                if (pool_mask->type == GGML_TYPE_I32) {
                    const int32_t * pr = reinterpret_cast<const int32_t *>(m_raw);
                    m_val = (p >= pr[0] && p < pr[0] + pr[1]) ? 0.0f : -INFINITY;
                } else {
                    m_val = GGML_FP16_TO_FP32(reinterpret_cast<const ggml_fp16_t *>(m_raw)[p]);
                }
                float * dst_ptr = reinterpret_cast<float *>(
                        static_cast<char *>(dst->data) + t * dst->nb[1] + s * dst->nb[3]);

                float sc = 0.0f;
                for (int64_t h = 0; h < n_head; ++h) {
                    const float * q_ptr = reinterpret_cast<const float *>(
                            static_cast<const char *>(q->data) + h * q->nb[1] + t * q->nb[2] + s * q->nb[3]);
                    float dot = 0.0f;
                    for (int64_t d = 0; d < n_embd; ++d) {
                        dot += q_ptr[d] * k_row[d];
                    }
                    if (dot > 0.0f) {
                        sc += dot * w_ptr[h];
                    }
                }
                // Match qsa_mask_join: a masked infinite dot must not turn into a selectable NaN.
                dst_ptr[p] = m_val == -INFINITY ? -INFINITY : sc + m_val;
            }
        }
    }
}

void qsa_indexer_cpu(ggml_tensor * dst, int ith, int, void *) {
    if (ith != 0) {
        return;
    }
    const ggml_tensor * k_table = dst->src[1];
    const int32_t     * cells   = static_cast<const int32_t *>(dst->src[2]->data);
    qsa_indexer_score_cpu(dst, [&](int64_t p, float * k_row) { dequant_idx_row_f32(k_table, cells[p], k_row); });
}

// byte offsets of the qwen4.qsa_kcompact tables (groups of 4 slots, see ggml_qwen4_try_qsa_indexer_kcmp):
// quant byte i of a slot, and the scale of block b of a slot
int64_t kcmp_qs_byte(const int64_t slot, const int64_t i, const int64_t n_embd) {
    return (slot >> 2)*4*n_embd + (i >> 2)*16 + (slot & 3)*4 + (i & 3);
}

int64_t kcmp_d_index(const int64_t slot, const int64_t b, const int64_t n_blk) {
    return (slot >> 2)*4*n_blk + b*4 + (slot & 3);
}

// CPU fallback for qsa_indexer_kcmp: the same codes and byte copies as the GPU kernel, functional only with host tables
void qsa_indexer_kcmp_cpu(ggml_tensor * dst, int ith, int, void *) {
    if (ith != 0) {
        return;
    }
    const ggml_tensor * k_table = dst->src[1];
    const int32_t     * cells   = static_cast<const int32_t *>(dst->src[2]->data);
    if (k_table->type == GGML_TYPE_F16) {
        ggml_tensor   * copy  = dst->src[5];
        const int32_t * slots = static_cast<const int32_t *>(dst->src[6]->data);
        qsa_indexer_score_cpu(dst, [&](int64_t p, float * k_row) {
            const int32_t v = slots[p];
            if (v >= 0) {
                dequant_idx_row_f32(copy, v, k_row);
                return;
            }
            const int32_t cell = cells[p];
            dequant_idx_row_f32(k_table, cell, k_row);
            const int64_t slot = -2 - int64_t(v);
            if (v <= -2 && slot < copy->ne[1]) {
                char * row = static_cast<char *>(copy->data) + slot * copy->nb[1];
                if (cell >= 0 && cell < k_table->ne[1]) {
                    std::memcpy(row, static_cast<const char *>(k_table->data) + cell * k_table->nb[1], copy->nb[1]);
                } else {
                    std::memset(row, 0, copy->nb[1]);
                }
            }
        });
        return;
    }
    int8_t            * cmp_qs  = static_cast<int8_t *>(dst->src[5]->data);
    ggml_fp16_t       * cmp_d   = static_cast<ggml_fp16_t *>(dst->src[6]->data);
    const int32_t     * slots   = static_cast<const int32_t *>(dst->src[7]->data);
    const int64_t       n_embd  = k_table->ne[0];
    const int64_t       n_blk   = n_embd / QK8_0;
    const int64_t       n_cells = k_table->ne[1];

    qsa_indexer_score_cpu(dst, [&](int64_t p, float * k_row) {
        const int32_t v = slots[p];
        if (v >= 0) {
            for (int64_t b = 0; b < n_blk; ++b) {
                const float d = GGML_FP16_TO_FP32(cmp_d[kcmp_d_index(v, b, n_blk)]);
                for (int64_t i = 0; i < QK8_0; ++i) {
                    k_row[b*QK8_0 + i] = d * cmp_qs[kcmp_qs_byte(v, b*QK8_0 + i, n_embd)];
                }
            }
            return;
        }
        dequant_idx_row_f32(k_table, cells[p], k_row);
        if (v <= -2) {
            const int64_t slot = -2 - int64_t(v);
            const bool    ok   = cells[p] >= 0 && cells[p] < n_cells;
            const block_q8_0 * blk = ok ? reinterpret_cast<const block_q8_0 *>(
                    static_cast<const char *>(k_table->data) + int64_t(cells[p]) * k_table->nb[1]) : nullptr;
            for (int64_t b = 0; b < n_blk; ++b) {
                cmp_d[kcmp_d_index(slot, b, n_blk)] = ok ? blk[b].d : GGML_FP32_TO_FP16(0.0f);
                for (int64_t i = 0; i < QK8_0; ++i) {
                    cmp_qs[kcmp_qs_byte(slot, b*QK8_0 + i, n_embd)] = ok ? blk[b].qs[i] : 0;
                }
            }
        }
    });
}

// CPU fallback for qsa_indexer_topk (full F32 dot products + exact top-k, ties broken by smallest pool index;
// invisible picks with !(score > -INFINITY) encoded as -1; functional fallback, not the half2-staged GPU reference).
void qsa_indexer_topk_cpu(ggml_tensor * dst, int ith, int, void *) {
    if (ith != 0) {
        return;
    }
    const ggml_tensor * q          = dst->src[0];
    const ggml_tensor * k_table    = dst->src[1];
    const ggml_tensor * pool_cells = dst->src[2];
    const ggml_tensor * weights    = dst->src[3];
    const ggml_tensor * pool_mask  = dst->src[4];

    const int64_t n_embd   = q->ne[0];
    const int64_t n_head   = q->ne[1];
    const int64_t n_batch  = q->ne[2];
    const int64_t n_stream = q->ne[3];
    const int64_t n_pool   = pool_cells->ne[0];
    const int64_t nem3     = pool_mask->ne[3];
    const int64_t k_top    = dst->ne[0];

    const int32_t * cells = static_cast<const int32_t *>(pool_cells->data);
    std::vector<float> k_all(size_t(n_pool) * n_embd);
    for (int64_t p = 0; p < n_pool; ++p) {
        dequant_idx_row_f32(k_table, cells[p], k_all.data() + size_t(p) * n_embd);
    }

    struct scored_pool {
        uint32_t ord;
        float    val;
        int32_t  idx;
    };
    auto float_to_ordered = [](float v) -> uint32_t {
        uint32_t bits;
        std::memcpy(&bits, &v, sizeof(bits));
        const uint32_t mask = uint32_t(-int32_t(bits >> 31)) | 0x80000000u;
        return bits ^ mask;
    };

    std::vector<scored_pool> row_buf(n_pool);
    for (int64_t s = 0; s < n_stream; ++s) {
        for (int64_t t = 0; t < n_batch; ++t) {
            const float * w_ptr = reinterpret_cast<const float *>(
                    static_cast<const char *>(weights->data) + t * weights->nb[1] + s * weights->nb[3]);
            const char * m_raw = static_cast<const char *>(pool_mask->data) + t * pool_mask->nb[1] + (s % nem3) * pool_mask->nb[3];
            const bool range_mask = pool_mask->type == GGML_TYPE_I32;
            const int32_t * pr = range_mask ? reinterpret_cast<const int32_t *>(m_raw) : nullptr;
            const ggml_fp16_t * m_ptr = range_mask ? nullptr : reinterpret_cast<const ggml_fp16_t *>(m_raw);
            int32_t * dst_ptr = reinterpret_cast<int32_t *>(
                    static_cast<char *>(dst->data) + t * dst->nb[1] + s * dst->nb[3]);

            for (int64_t p = 0; p < n_pool; ++p) {
                const float * k_row = k_all.data() + size_t(p) * n_embd;
                float sc = 0.0f;
                for (int64_t h = 0; h < n_head; ++h) {
                    const float * q_ptr = reinterpret_cast<const float *>(
                            static_cast<const char *>(q->data) + h * q->nb[1] + t * q->nb[2] + s * q->nb[3]);
                    float dot = 0.0f;
                    for (int64_t d = 0; d < n_embd; ++d) {
                        dot += q_ptr[d] * k_row[d];
                    }
                    if (dot > 0.0f) {
                        sc += dot * w_ptr[h];
                    }
                }
                const float m_val = range_mask
                    ? ((p >= pr[0] && p < pr[0] + pr[1]) ? 0.0f : -INFINITY)
                    : GGML_FP16_TO_FP32(m_ptr[p]);
                const float v = sc + m_val;
                row_buf[p] = { float_to_ordered(v), v, int32_t(p) };
            }

            std::partial_sort(row_buf.begin(), row_buf.begin() + k_top, row_buf.end(),
                [](const scored_pool & a, const scored_pool & b) {
                    if (a.ord != b.ord) {
                        return a.ord > b.ord;
                    }
                    return a.idx < b.idx;
                });

            for (int64_t i = 0; i < k_top; ++i) {
                dst_ptr[i] = (row_buf[i].val > -INFINITY) ? row_buf[i].idx : -1;
            }
        }
    }
}

} // namespace

bool ggml_qwen4_qsa_indexer_enabled() {
    return ggml_kperf_on(GGML_KPERF_QWEN4_QSA_INDEXER) || ggml_kperf_on(GGML_KPERF_QWEN4_QSA_INDEXER_WMMA);
}

ggml_tensor * ggml_qwen4_try_qsa_indexer(
        ggml_context * ctx,
        ggml_tensor  * q,
        ggml_tensor  * k_table,
        ggml_tensor  * pool_cells,
        ggml_tensor  * weights,
        ggml_tensor  * pool_mask) {
    if (!ggml_qwen4_qsa_indexer_enabled() || !indexer_layout_ok(q, k_table, pool_cells, weights, pool_mask)) {
        return nullptr;
    }

    ggml_tensor * args[5] = { q, k_table, pool_cells, weights, pool_mask };
    return ggml_custom_4d(
            ctx, GGML_TYPE_F32, pool_cells->ne[0], q->ne[2], 1, q->ne[3],
            args, 5, qsa_indexer_cpu, 1, nullptr);
}

bool ggml_qwen4_is_qsa_indexer(const ggml_tensor * op) {
    if (!op || op->op != GGML_OP_CUSTOM) {
        return false;
    }
    ggml_custom_op_params p;
    std::memcpy(&p, op->op_params, sizeof(p));
    return p.fun == qsa_indexer_cpu;
}

bool ggml_qwen4_qsa_kcmp_enabled(void) {
    return ggml_kperf_on(GGML_KPERF_QWEN4_QSA_KCOMPACT);
}

ggml_tensor * ggml_qwen4_try_qsa_indexer_kcmp(
        ggml_context * ctx,
        ggml_tensor  * q,
        ggml_tensor  * k_table,
        ggml_tensor  * pool_cells,
        ggml_tensor  * weights,
        ggml_tensor  * pool_mask,
        ggml_tensor  * cmp_qs,
        ggml_tensor  * cmp_d,
        ggml_tensor  * pool_slot) {
    if (!ggml_qwen4_qsa_kcmp_enabled() || !kcmp_layout_ok(q, k_table, pool_cells, weights, pool_mask, cmp_qs, cmp_d, pool_slot) ||
            (k_table->type == GGML_TYPE_F16 && !ggml_kperf_on(GGML_KPERF_QWEN4_QSA_KCOMPACT_F16))) {
        return nullptr;
    }

    ggml_tensor * args[8] = { q, k_table, pool_cells, weights, pool_mask, cmp_qs, cmp_d };
    const int n_args = cmp_d ? 8 : 7;
    args[n_args - 1] = pool_slot;
    return ggml_custom_4d(
            ctx, GGML_TYPE_F32, pool_cells->ne[0], q->ne[2], 1, q->ne[3],
            args, n_args, qsa_indexer_kcmp_cpu, 1, nullptr);
}

bool ggml_qwen4_is_qsa_indexer_kcmp(const ggml_tensor * op) {
    if (!op || op->op != GGML_OP_CUSTOM) {
        return false;
    }
    ggml_custom_op_params p;
    std::memcpy(&p, op->op_params, sizeof(p));
    if (p.fun != qsa_indexer_kcmp_cpu || !op->src[1]) {
        return false;
    }
    const bool f16 = op->src[1]->type == GGML_TYPE_F16;
    for (int i = f16 ? 7 : 8; i < GGML_MAX_SRC; ++i) {
        if (op->src[i]) {
            return false;
        }
    }
    return kcmp_layout_ok(op->src[0], op->src[1], op->src[2], op->src[3], op->src[4], op->src[5],
                          f16 ? nullptr : op->src[6], op->src[f16 ? 6 : 7]) &&
           op->type == GGML_TYPE_F32 && op->ne[0] == op->src[2]->ne[0] && op->ne[1] == op->src[0]->ne[2] &&
           op->ne[2] == 1 && op->ne[3] == 1 && ggml_is_contiguous(op);
}

bool ggml_qwen4_qsa_indexer_topk_enabled() {
    return ggml_kperf_on(GGML_KPERF_QWEN4_QSA_INDEXER_TOPK);
}

ggml_tensor * ggml_qwen4_try_qsa_indexer_topk(
        ggml_context * ctx,
        ggml_tensor  * q,
        ggml_tensor  * k_table,
        ggml_tensor  * pool_cells,
        ggml_tensor  * weights,
        ggml_tensor  * pool_mask,
        int32_t        n_top_pool) {
    if (!ggml_qwen4_qsa_indexer_topk_enabled() || !indexer_layout_ok(q, k_table, pool_cells, weights, pool_mask)) {
        return nullptr;
    }
    const int64_t n_pool = pool_cells->ne[0];
    if (n_top_pool < 1 || int64_t(n_top_pool) > n_pool) {
        return nullptr;
    }

    ggml_tensor * args[5] = { q, k_table, pool_cells, weights, pool_mask };
    ggml_tensor * dst = ggml_custom_4d(
            ctx, GGML_TYPE_I32, n_top_pool, q->ne[2], 1, q->ne[3],
            args, 5, qsa_indexer_topk_cpu, 1, nullptr);

    static_assert(sizeof(ggml_custom_op_params) <= ggml_qwen4_qsa_indexer_topk_slot_k * sizeof(int32_t),
                  "op_params collides with ggml_custom_op_params");
    static_assert((ggml_qwen4_qsa_indexer_topk_slot_ws + 1) * sizeof(int32_t) <= GGML_MAX_OP_PARAMS,
                  "op_params overflows GGML_MAX_OP_PARAMS");
    ggml_set_op_params_i32(dst, ggml_qwen4_qsa_indexer_topk_slot_k, n_top_pool);
    ggml_set_op_params_i32(dst, ggml_qwen4_qsa_indexer_topk_slot_ws, ggml_kperf_on(GGML_KPERF_QWEN4_QSA_WS_ALLOC) ? ggml_qwen4_qsa_ws_flag : 0);
    return dst;
}

bool ggml_qwen4_is_qsa_indexer_topk(const ggml_tensor * op) {
    if (!op || op->op != GGML_OP_CUSTOM) {
        return false;
    }
    ggml_custom_op_params p;
    std::memcpy(&p, op->op_params, sizeof(p));
    return p.fun == qsa_indexer_topk_cpu;
}

namespace {

bool ple_conv_layout_ok(
        const ggml_tensor * x_or_padded,
        const ggml_tensor * state,
        const ggml_tensor * w,
        int32_t             dil,
        int64_t           * n_ch_out  = nullptr,
        int64_t           * n_tok_out = nullptr,
        int64_t           * n_seq_out = nullptr) {
    if (!x_or_padded || !w || dil < 1) {
        return false;
    }
    if (x_or_padded->type != GGML_TYPE_F32 ||
            (w->type != GGML_TYPE_F32 && w->type != GGML_TYPE_F16 && w->type != GGML_TYPE_BF16)) {
        return false;
    }
    if (!ggml_is_contiguous(x_or_padded) || !ggml_is_contiguous(w)) {
        return false;
    }
    if (x_or_padded->ne[3] != 1 || w->ne[1] != 1 || w->ne[3] != 1 || w->ne[0] < 1 || w->ne[2] < 1) {
        return false;
    }
    const int64_t kern = w->ne[0];
    const int64_t n_ch = w->ne[2];
    const int64_t hist = (kern - 1) * (int64_t) dil;
    if (state != nullptr) {
        if (state->type != GGML_TYPE_F32 || !ggml_is_contiguous(state) || state->ne[3] != 1) {
            return false;
        }
        if (x_or_padded->ne[0] != n_ch || x_or_padded->ne[1] < 1 || x_or_padded->ne[2] < 1) {
            return false;
        }
        if (state->ne[0] != hist || state->ne[1] != n_ch || state->ne[2] != x_or_padded->ne[2]) {
            return false;
        }
        if (n_ch_out)  *n_ch_out  = n_ch;
        if (n_tok_out) *n_tok_out = x_or_padded->ne[1];
        if (n_seq_out) *n_seq_out = x_or_padded->ne[2];
        return true;
    }
    // Mode B: padded [hist + n_seq_tokens, n_ch, n_seqs]
    if (x_or_padded->ne[0] <= hist || x_or_padded->ne[1] != n_ch || x_or_padded->ne[2] < 1) {
        return false;
    }
    if (n_ch_out)  *n_ch_out  = n_ch;
    if (n_tok_out) *n_tok_out = x_or_padded->ne[0] - hist;
    if (n_seq_out) *n_seq_out = x_or_padded->ne[2];
    return true;
}

void ple_conv_cpu(ggml_tensor * dst, int ith, int, void *) {
    if (ith != 0) {
        return;
    }
    const bool has_state = dst->src[2] != nullptr;
    const ggml_tensor * src0  = dst->src[0];
    const ggml_tensor * state = has_state ? dst->src[1] : nullptr;
    const ggml_tensor * w     = has_state ? dst->src[2] : dst->src[1];
    const int32_t       dil   = ggml_get_op_params_i32(dst, ggml_qwen4_ple_conv_slot_dil);

    const int64_t kern  = w->ne[0];
    const int64_t n_ch  = dst->ne[0];
    const int64_t n_tok = dst->ne[1];
    const int64_t n_seq = dst->ne[2];
    const int64_t hist  = (kern - 1) * (int64_t) dil;

    const float * x_d   = static_cast<const float *>(src0->data);
    const float * st_d  = state ? static_cast<const float *>(state->data) : nullptr;
    float *       out_d = static_cast<float *>(dst->data);

    auto read_w = [&](int64_t idx) -> float {
        if (w->type == GGML_TYPE_F32) {
            return static_cast<const float *>(w->data)[idx];
        } else if (w->type == GGML_TYPE_F16) {
            return GGML_FP16_TO_FP32(static_cast<const ggml_fp16_t *>(w->data)[idx]);
        } else {
            return GGML_BF16_TO_FP32(static_cast<const ggml_bf16_t *>(w->data)[idx]);
        }
    };

    for (int64_t s = 0; s < n_seq; ++s) {
        for (int64_t t = 0; t < n_tok; ++t) {
            float * o_row = out_d + (s * n_tok + t) * n_ch;
            for (int64_t c = 0; c < n_ch; ++c) {
                float sum = 0.0f;
                for (int64_t k = 0; k < kern; ++k) {
                    const int64_t pos = t + k * dil;
                    float v;
                    if (has_state) {
                        if (pos < hist) {
                            v = st_d[(s * n_ch + c) * hist + pos];
                        } else {
                            v = x_d[(s * n_tok + (pos - hist)) * n_ch + c];
                        }
                    } else {
                        v = x_d[(s * n_ch + c) * (hist + n_tok) + pos];
                    }
                    sum += read_w(c * kern + k) * v;
                }
                o_row[c] = sum / (1.0f + expf(-sum));
            }
        }
    }
}

} // namespace

bool ggml_qwen4_ple_conv_enabled() {
    return ggml_kperf_on(GGML_KPERF_QWEN4_PLE_CONV);
}

ggml_tensor * ggml_qwen4_try_ple_conv(
        ggml_context * ctx,
        ggml_tensor  * x_or_padded,
        ggml_tensor  * state,
        ggml_tensor  * w,
        int32_t        dil) {
    int64_t n_ch = 0, n_tok = 0, n_seq = 0;
    if (!ggml_qwen4_ple_conv_enabled() || !ple_conv_layout_ok(x_or_padded, state, w, dil, &n_ch, &n_tok, &n_seq)) {
        return nullptr;
    }
    ggml_tensor * args[3] = { x_or_padded, state ? state : w, state ? w : nullptr };
    const int n_args = state ? 3 : 2;
    ggml_tensor * op = ggml_custom_4d(ctx, GGML_TYPE_F32, n_ch, n_tok, n_seq, 1, args, n_args, ple_conv_cpu, 1, nullptr);
    ggml_set_op_params_i32(op, ggml_qwen4_ple_conv_slot_dil, dil);
    return op;
}

bool ggml_qwen4_is_ple_conv(const ggml_tensor * op) {
    if (!op || op->op != GGML_OP_CUSTOM) {
        return false;
    }
    ggml_custom_op_params p;
    std::memcpy(&p, op->op_params, sizeof(p));
    if (p.fun != ple_conv_cpu) {
        return false;
    }
    const bool has_state = op->src[2] != nullptr;
    const ggml_tensor * state = has_state ? op->src[1] : nullptr;
    const ggml_tensor * w     = has_state ? op->src[2] : op->src[1];
    const int32_t       dil   = ggml_get_op_params_i32(op, ggml_qwen4_ple_conv_slot_dil);
    return ple_conv_layout_ok(op->src[0], state, w, dil);
}

namespace {

bool qsa_tok_i32_2d(const ggml_tensor * t, int64_t ne1) {
    return t->type == GGML_TYPE_I32 && ggml_is_contiguous(t) && t->ne[1] == ne1 && t->ne[2] == 1 && t->ne[3] == 1;
}

bool qsa_tok_layout_ok(
        const ggml_tensor * q,
        const ggml_tensor * k,
        const ggml_tensor * v,
        const ggml_tensor * pool_range,
        const ggml_tensor * pool_idxs,
        const ggml_tensor * tail_idxs,
        const ggml_tensor * top_k,
        int32_t mode, int32_t form, int32_t builder, int32_t n_top, int32_t n_pack, float scale) {
    if (!q || !k || !v || !pool_range || !pool_idxs || !tail_idxs) {
        return false;
    }
    if (mode == GGML_QWEN4_QSA_TOK_SCORED) {
        if (!top_k || builder < 0) {
            return false;
        }
    } else if (mode == GGML_QWEN4_QSA_TOK_ROWS_ONLY) {
        if (top_k || builder != -1) {
            return false;
        }
    } else {
        return false;
    }
    if (form < 0 || n_top < 1 || !std::isfinite(scale)) {
        return false;
    }
    const int64_t n_tok = q->ne[2];
    if (q->type != GGML_TYPE_F32 || !ggml_is_contiguous(q) || q->ne[3] != 1 || n_tok < 1) {
        return false;
    }
    // k and v: rows of D values, one per KV head of a cell, the cells nb[2] apart; the same type, shape and strides
    if ((k->type != GGML_TYPE_Q8_0 && k->type != GGML_TYPE_F16) || k->ne[0] != q->ne[0] || k->ne[1] < 1 || q->ne[1] % k->ne[1] != 0 ||
            k->ne[2] < 1 || k->ne[3] != 1 || k->nb[0] != ggml_type_size(k->type) || k->nb[1] != ggml_row_size(k->type, k->ne[0])) {
        return false;
    }
    if (v->type != k->type || v->ne[0] != k->ne[0] || v->ne[1] != k->ne[1] || v->ne[2] != k->ne[2] || v->ne[3] != 1 ||
            v->nb[0] != k->nb[0] || v->nb[1] != k->nb[1] || v->nb[2] != k->nb[2]) {
        return false;
    }
    if (!qsa_tok_i32_2d(pool_range, n_tok) || pool_range->ne[0] != 2) {
        return false;
    }
    if (pool_idxs->type != GGML_TYPE_I32 || !ggml_is_contiguous(pool_idxs) || pool_idxs->ne[0] < 1 || pool_idxs->ne[1] < 1 ||
            pool_idxs->ne[2] != 1 || pool_idxs->ne[3] != 1) {
        return false;
    }
    if (!qsa_tok_i32_2d(tail_idxs, n_tok)) {
        return false;
    }
    if (top_k && (!qsa_tok_i32_2d(top_k, n_tok) || top_k->ne[0] != n_top)) {
        return false;
    }
    // the own list of a token holds at most kpool members of each of n_top pools and its tails; kpool and n_tail (int64 shapes) are
    // bounded by n_pack (an int32) first, so kpool*n_top + n_tail stays far inside int64
    const int64_t kpool  = pool_idxs->ne[0];
    const int64_t n_tail = tail_idxs->ne[0];
    if (kpool > n_pack || n_tail > n_pack) {
        return false;
    }
    return kpool*int64_t(n_top) + n_tail <= int64_t(n_pack);
}

[[noreturn]] void qsa_tok_cpu(ggml_tensor * dst, int, int, void *) {
    GGML_ABORT("%s: qwen4.qsa_tok has no CPU implementation (a graph builds it only for a device that takes it)", dst->name);
}

} // namespace

bool ggml_qwen4_qsa_tok_enabled(void) {
    return ggml_kperf_on(GGML_KPERF_QWEN4_QSA_TOK);
}

ggml_tensor * ggml_qwen4_try_qsa_tok(
        ggml_context * ctx,
        ggml_tensor  * q,
        ggml_tensor  * k,
        ggml_tensor  * v,
        ggml_tensor  * pool_range,
        ggml_tensor  * pool_idxs,
        ggml_tensor  * tail_idxs,
        ggml_tensor  * top_k,
        int32_t        mode,
        int32_t        form,
        int32_t        builder,
        int32_t        n_top,
        int32_t        n_pack,
        float          scale) {
    // the entry qwen4.qsa_tok is the U25 switch of the graph (test flag only), not read here
    if (!qsa_tok_layout_ok(q, k, v, pool_range, pool_idxs, tail_idxs, top_k, mode, form, builder, n_top, n_pack, scale)) {
        return nullptr;
    }

    ggml_tensor * args[7] = { q, k, v, pool_range, pool_idxs, tail_idxs, top_k };
    const int n_args = top_k != nullptr ? 7 : 6;
    ggml_tensor * dst = ggml_custom_4d(ctx, GGML_TYPE_F32, q->ne[0], q->ne[1], q->ne[2], 1, args, n_args, qsa_tok_cpu, 1, nullptr);

    static_assert(sizeof(ggml_custom_op_params) <= ggml_qwen4_qsa_tok_slot_mode * sizeof(int32_t),
                  "op_params collides with ggml_custom_op_params");
    static_assert((ggml_qwen4_qsa_tok_slot_ws + 1) * sizeof(int32_t) <= GGML_MAX_OP_PARAMS,
                  "op_params overflows GGML_MAX_OP_PARAMS");

    ggml_set_op_params_i32(dst, ggml_qwen4_qsa_tok_slot_mode,    mode);
    ggml_set_op_params_i32(dst, ggml_qwen4_qsa_tok_slot_form,    form);
    ggml_set_op_params_i32(dst, ggml_qwen4_qsa_tok_slot_builder, builder);
    ggml_set_op_params_i32(dst, ggml_qwen4_qsa_tok_slot_n_top,   n_top);
    ggml_set_op_params_i32(dst, ggml_qwen4_qsa_tok_slot_n_pack,  n_pack);
    ggml_set_op_params_f32(dst, ggml_qwen4_qsa_tok_slot_scale,   scale);
    ggml_set_op_params_i32(dst, ggml_qwen4_qsa_tok_slot_ws,      ggml_kperf_on(GGML_KPERF_QWEN4_QSA_WS_ALLOC) ? ggml_qwen4_qsa_ws_flag : 0);
    return dst;
}

bool ggml_qwen4_is_qsa_tok(const ggml_tensor * op) {
    if (!op || op->op != GGML_OP_CUSTOM) {
        return false;
    }
    ggml_custom_op_params p;
    std::memcpy(&p, op->op_params, sizeof(p));
    return p.fun == qsa_tok_cpu;
}

bool ggml_qwen4_qsa_tok_choose(
        int64_t   n_tok,
        int64_t   n_kv,
        int64_t   n_pool,
        int64_t   kpool,
        int64_t   n_tail,
        int64_t   n_top,
        bool      q8,
        int32_t   mode,
        int32_t * form,
        int32_t * builder,
        int32_t * n_pack) {
    if (n_tok < 1 || n_kv < 1 || n_pool < 1 || kpool < 1 || kpool > 4 || n_tail < 0 || n_tail > 32 || n_top < 1 || n_top > 1024 ||
            (mode != GGML_QWEN4_QSA_TOK_SCORED && mode != GGML_QWEN4_QSA_TOK_ROWS_ONLY) || !form || !builder || !n_pack) {
        return false;
    }
    // the own list: at most kpool members of n_top pools and the tails, in steps of 16 (the Y forms read whole steps)
    const int64_t n_list = kpool*n_top + n_tail;
    const int64_t np     = (n_list + 15)/16*16;
    int32_t f;
    if (q8 && n_tok >= 5 && n_kv <= QWEN4_QSA_TOK_F_GF_MAX_KV) {
        f = QWEN4_QSA_TOK_FORM_GF;
    } else if (n_tok == 1) {
        f = q8 && kpool*std::min(n_pool, n_top) + n_tail >= ggml_qwen4_qsa_tok_yb_cells ? QWEN4_QSA_TOK_FORM_YB2 : QWEN4_QSA_TOK_FORM_YP1;
    } else if (n_tok == 2) {
        f = QWEN4_QSA_TOK_FORM_YP1;
    } else if (n_tok == 4) {
        f = QWEN4_QSA_TOK_FORM_SW4;
    } else if (n_tok <= 16) {
        f = QWEN4_QSA_TOK_FORM_SM;
    } else if (!q8) {
        return false;
    } else {
        f = n_tok < ggml_qwen4_qsa_tok_t_w ? QWEN4_QSA_TOK_FORM_W2 : QWEN4_QSA_TOK_FORM_PW;
    }
    int32_t b = -1;
    if (mode == GGML_QWEN4_QSA_TOK_SCORED) {
        const qwen4_qsa_tok_shape s = { n_tok, n_kv, n_pool, kpool, n_tail, n_top, np };
        b = qwen4_qsa_tok_build_choose(s);
    }
    *form    = f;
    *builder = b;
    *n_pack  = (int32_t) np;
    return true;
}

int64_t ggml_qwen4_qsa_tok_gf_max_kv(void) {
    return QWEN4_QSA_TOK_F_GF_MAX_KV;
}

bool ggml_qwen4_qsa_tok_admits(
        int64_t n_tok,
        int64_t n_kv,
        int64_t n_pool,
        int64_t kpool,
        int64_t n_tail,
        int64_t n_top,
        bool    q8,
        int32_t mode) {
    int32_t form    = -1;
    int32_t builder = -1;
    int32_t n_pack  = 0;
    if (!ggml_qwen4_qsa_tok_choose(n_tok, n_kv, n_pool, kpool, n_tail, n_top, q8, mode, &form, &builder, &n_pack)) {
        return false;
    }
    // the list part and the form part of the plan (qwen4_qsa_tok_op_refusal): the builder with its counters, or the dz list, then the
    // form on the extents; the part limits of the workspace (2^50 bytes) cannot bind for a chosen shape (n_tok <= INT_MAX, n_pack <=
    // 4 * 1024 + 32 rounded to 16)
    const qwen4_qsa_tok_shape s = { n_tok, n_kv, n_pool, kpool, n_tail, n_top, n_pack };
    const char * why = mode == GGML_QWEN4_QSA_TOK_SCORED ? qwen4_qsa_tok_build_refusal(s, builder, true, true) : qwen4_qsa_tok_dz_refusal(s);
    return why == nullptr && qwen4_qsa_tok_f_extent_refusal(form, n_tok, n_kv, n_pack, q8) == nullptr;
}
