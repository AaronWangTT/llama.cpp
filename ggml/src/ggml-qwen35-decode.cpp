#include "ggml-qwen35-decode.h"
#include "ggml-kperf.h"
#include "ggml-impl.h"

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {
constexpr int head_dim = ggml_qwen35_head_dim;
constexpr int n_conv   = ggml_qwen35_n_conv;

bool f32_block(const ggml_tensor * x, int64_t n) {
    return x && x->type == GGML_TYPE_F32 && ggml_is_contiguous(x) && ggml_nelements(x) == n;
}

// one I32 row index
bool row_id(const ggml_tensor * ids) {
    return ids && ids->type == GGML_TYPE_I32 && ggml_is_contiguous(ids) && ggml_nelements(ids) == 1;
}

// states: [n, n_cells], cell: one row of n values
bool state_rows(const ggml_tensor * states, const ggml_tensor * cell, int64_t n) {
    return states && states->type == GGML_TYPE_F32 && ggml_is_matrix(states) && ggml_is_contiguous(states) && states->ne[0] == n &&
        states->ne[1] > 0 && f32_block(cell, n);
}

bool custom_op(const ggml_tensor * op, ggml_custom_op_t fun, int n_src) {
    if (!op || op->op != GGML_OP_CUSTOM || op->view_src || op->type != GGML_TYPE_F32) {
        return false;
    }
    ggml_custom_op_params p;
    static_assert(sizeof(p) <= GGML_MAX_OP_PARAMS, "custom op params must fit");
    std::memcpy(&p, op->op_params, sizeof(p));
    if (p.fun != fun || p.userdata || p.n_tasks != 1) {
        return false;
    }
    for (int j = 0; j < GGML_MAX_SRC; ++j) {
        if ((op->src[j] != nullptr) != (j < n_src)) {
            return false;
        }
    }
    return true;
}

// source row of the state; a bad index reads row 0
int64_t state_row(const ggml_tensor * states, const ggml_tensor * ids) {
    const int32_t row = *static_cast<const int32_t *>(ids->data);
    return row >= 0 && row < states->ne[1] ? row : 0;
}

//
// mvshare
//

// the types with a mul_mat_vec_q kernel and a plain block layout
bool mvshare_type(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_IQ4_XS:
            return true;
        default:
            return false;
    }
}

// number of stacked rows, 0 if the op can not take these tensors
int64_t mvshare_layout(const ggml_tensor * x, const ggml_tensor * const * w, int n_w) {
    if (!x || x->type != GGML_TYPE_F32 || !ggml_is_contiguous(x) || x->ne[0] != ggml_nelements(x) || n_w < 2 || n_w > ggml_qwen35_mvshare_max) {
        return 0;
    }
    int64_t n_rows = 0;
    for (int j = 0; j < n_w; ++j) {
        const ggml_tensor * m = w[j];
        if (!m || !mvshare_type(m->type) || m->op != GGML_OP_NONE || m->view_src || !ggml_is_matrix(m) || !ggml_is_contiguous(m) ||
                m->ne[0] != x->ne[0] || m->ne[0] % ggml_blck_size(m->type) != 0 || m->ne[1] > INT32_MAX) {
            return 0;
        }
        n_rows += m->ne[1];
    }
    return n_rows <= INT32_MAX ? n_rows : 0;
}

// reference: float product with the dequantized rows
void mvshare_cpu(ggml_tensor * dst, int ith, int, void *) {
    if (ith != 0) {
        return;
    }
    const ggml_tensor * x_t = dst->src[0];
    const int64_t       n   = x_t->ne[0];
    const float *       x   = static_cast<const float *>(x_t->data);
    float *             out = static_cast<float *>(dst->data);

    std::vector<float> row(n);
    for (int j = 1; j < GGML_MAX_SRC && dst->src[j]; ++j) {
        const ggml_tensor * m = dst->src[j];
        const auto * traits = ggml_get_type_traits(m->type);
        for (int64_t r = 0; r < m->ne[1]; ++r) {
            traits->to_float(static_cast<const char *>(m->data) + r*m->nb[1], row.data(), n);
            float sum = 0.0f;
            for (int64_t i = 0; i < n; ++i) {
                sum += row[i]*x[i];
            }
            *out++ = sum;
        }
    }
}

//
// mvsharen
//

// number of stacked rows, 0 if the op can not take these tensors
int64_t mvsharen_layout(const ggml_tensor * x, const ggml_tensor * const * w, int n_w) {
    if (!x || x->type != GGML_TYPE_F32 || !ggml_is_contiguous(x) || !ggml_is_matrix(x) || x->ne[1] < 2 || x->ne[1] > ggml_q35moe_mvsharen_ncols() ||
            x->ne[0] > INT32_MAX || n_w < 2 || n_w > ggml_q35moe_mvsharen_max) {
        return 0;
    }
    int64_t n_rows = 0;
    for (int j = 0; j < n_w; ++j) {
        const ggml_tensor * m = w[j];
        if (!m || m->type != GGML_TYPE_Q8_0 || m->op != GGML_OP_NONE || m->view_src || !ggml_is_matrix(m) || !ggml_is_contiguous(m) ||
                m->ne[0] != x->ne[0] || m->ne[0] % ggml_blck_size(m->type) != 0 || m->ne[1] > INT32_MAX) {
            return 0;
        }
        n_rows += m->ne[1];
    }
    return n_rows*x->ne[1] <= INT32_MAX ? n_rows : 0;
}

// reference: float product with the dequantized rows, the block of matrix j holds its rows of all tokens
void mvsharen_cpu(ggml_tensor * dst, int ith, int, void *) {
    if (ith != 0) {
        return;
    }
    const ggml_tensor * x_t = dst->src[0];
    const int64_t       n   = x_t->ne[0];
    float *             out = static_cast<float *>(dst->data);

    std::vector<float> row(n);
    for (int j = 1; j < GGML_MAX_SRC && dst->src[j]; ++j) {
        const ggml_tensor * m = dst->src[j];
        const auto * traits = ggml_get_type_traits(m->type);
        for (int64_t t = 0; t < x_t->ne[1]; ++t) {
            const float * x = reinterpret_cast<const float *>(static_cast<const char *>(x_t->data) + t*x_t->nb[1]);
            for (int64_t r = 0; r < m->ne[1]; ++r) {
                traits->to_float(static_cast<const char *>(m->data) + r*m->nb[1], row.data(), n);
                float sum = 0.0f;
                for (int64_t i = 0; i < n; ++i) {
                    sum += row[i]*x[i];
                }
                *out++ = sum;
            }
        }
    }
}

//
// mvfn
//

// number of stacked rows, 0 if the op can not take these tensors
int64_t mvfn_layout(const ggml_tensor * x, const ggml_tensor * const * w, int n_w) {
    if (!x || x->type != GGML_TYPE_F32 || !ggml_is_contiguous(x) || !ggml_is_matrix(x) || x->ne[1] < 2 || x->ne[1] > ggml_q35moe_gdn_few_max() ||
            x->ne[0] % 2 != 0 || x->ne[0] > INT32_MAX || n_w < 2 || n_w > ggml_q35moe_mvf_max) {
        return 0;
    }
    int64_t n_rows = 0;
    for (int j = 0; j < n_w; ++j) {
        const ggml_tensor * m = w[j];
        if (!m || m->type != GGML_TYPE_F32 || m->op != GGML_OP_NONE || m->view_src || !ggml_is_matrix(m) || !ggml_is_contiguous(m) ||
                m->ne[0] != x->ne[0] || m->ne[1] > INT32_MAX) {
            return 0;
        }
        n_rows += m->ne[1];
    }
    return n_rows*x->ne[1] <= INT32_MAX ? n_rows : 0;
}

// reference, the block of matrix j holds its rows of all tokens
void mvfn_cpu(ggml_tensor * dst, int ith, int, void *) {
    if (ith != 0) {
        return;
    }
    const ggml_tensor * x_t = dst->src[0];
    const int64_t       n   = x_t->ne[0];
    float *             out = static_cast<float *>(dst->data);

    for (int j = 1; j < GGML_MAX_SRC && dst->src[j]; ++j) {
        const ggml_tensor * m = dst->src[j];
        for (int64_t t = 0; t < x_t->ne[1]; ++t) {
            const float * x   = reinterpret_cast<const float *>(static_cast<const char *>(x_t->data) + t*x_t->nb[1]);
            const float * row = static_cast<const float *>(m->data);
            for (int64_t r = 0; r < m->ne[1]; ++r, row += n) {
                float sum = 0.0f;
                for (int64_t i = 0; i < n; ++i) {
                    sum += row[i]*x[i];
                }
                *out++ = sum;
            }
        }
    }
}

//
// prep1
//

bool prep1_layout(const ggml_tensor * qkv, const ggml_tensor * beta, const ggml_tensor * alpha, const ggml_tensor * conv_w,
        const ggml_tensor * dt, const ggml_tensor * a, const ggml_tensor * states, const ggml_tensor * ids, const ggml_tensor * cell,
        int64_t n_norm) {
    if (!qkv || !beta) {
        return false;
    }
    const int64_t n   = ggml_nelements(qkv);
    const int64_t n_h = ggml_nelements(beta);
    return n > 0 && n % head_dim == 0 && n <= INT32_MAX/n_conv && n_norm >= 0 && n_norm <= n && n_norm % head_dim == 0 && n_h > 0 && n_h <= n &&
        f32_block(qkv, n) && f32_block(beta, n_h) && f32_block(alpha, n_h) && f32_block(dt, n_h) && f32_block(a, n_h) &&
        f32_block(conv_w, n_conv*n) && conv_w->ne[0] == n_conv && conv_w->ne[1] == n &&
        state_rows(states, cell, (n_conv - 1)*n) && row_id(ids);
}

// reference
void prep1_cpu(ggml_tensor * dst, int ith, int, void *) {
    if (ith != 0) {
        return;
    }
    const ggml_tensor * states = dst->src[6];
    const int64_t n      = ggml_nelements(dst->src[0]);
    const int64_t n_h    = ggml_nelements(dst->src[1]);
    const int64_t n_norm = ggml_get_op_params_i32(dst, ggml_qwen35_prep1_slot_n_norm);
    const float   eps    = ggml_get_op_params_f32(dst, ggml_qwen35_prep1_slot_eps);
    const float   scale  = ggml_get_op_params_f32(dst, ggml_qwen35_prep1_slot_scale);
    const float * qkv    = static_cast<const float *>(dst->src[0]->data);
    const float * beta   = static_cast<const float *>(dst->src[1]->data);
    const float * alpha  = static_cast<const float *>(dst->src[2]->data);
    const float * weight = static_cast<const float *>(dst->src[3]->data);
    const float * dt     = static_cast<const float *>(dst->src[4]->data);
    const float * a      = static_cast<const float *>(dst->src[5]->data);
    const float * past   = static_cast<const float *>(states->data) + state_row(states, dst->src[7])*states->ne[0];
    float *       cell   = static_cast<float *>(dst->src[8]->data);
    float *       out    = static_cast<float *>(dst->data);

    for (int64_t c = 0; c < n; ++c) {
        float x[n_conv];
        for (int j = 0; j < n_conv - 1; ++j) {
            x[j] = past[c*(n_conv - 1) + j];
        }
        x[n_conv - 1] = qkv[c];
        float sum = 0.0f;
        for (int j = 0; j < n_conv; ++j) {
            sum += x[j]*weight[c*n_conv + j];
        }
        out[c] = sum/(1.0f + expf(-sum));
        for (int j = 0; j < n_conv - 1; ++j) {
            cell[c*(n_conv - 1) + j] = x[j + 1];
        }
    }
    for (int64_t h = 0; h < n_norm/head_dim; ++h) {
        float * y = out + h*head_dim;
        float sum = 0.0f;
        for (int i = 0; i < head_dim; ++i) {
            sum += y[i]*y[i];
        }
        const float norm = 1.0f/sqrtf(sum/head_dim + eps);
        for (int i = 0; i < head_dim; ++i) {
            y[i] = scale*(norm*y[i]);
        }
    }
    for (int64_t h = 0; h < n_h; ++h) {
        const float t = alpha[h] + dt[h];
        out[n + h]       = 1.0f/(1.0f + expf(-beta[h]));
        out[n + n_h + h] = (t > 20.0f ? t : log1pf(expf(t)))*a[h];
    }
}

//
// gdn1
//

bool gdn1_layout(const ggml_tensor * q, const ggml_tensor * k, const ggml_tensor * v, const ggml_tensor * g, const ggml_tensor * b,
        const ggml_tensor * states, const ggml_tensor * ids, const ggml_tensor * cell) {
    if (!q || !v) {
        return false;
    }
    const int64_t n_h   = v->ne[1];
    const int64_t n_h_k = q->ne[1];
    return v->ne[0] == head_dim && n_h > 0 && n_h <= INT32_MAX/(head_dim*head_dim) && f32_block(v, head_dim*n_h) &&
        q->ne[0] == head_dim && n_h_k > 0 && n_h % n_h_k == 0 && f32_block(q, head_dim*n_h_k) && f32_block(k, head_dim*n_h_k) &&
        k->ne[0] == head_dim && f32_block(g, n_h) && f32_block(b, n_h) &&
        state_rows(states, cell, head_dim*head_dim*n_h) && row_id(ids);
}

// reference; the state is stored transposed, row col of a head holds S[..][col]
void gdn1_cpu(ggml_tensor * dst, int ith, int, void *) {
    if (ith != 0) {
        return;
    }
    const ggml_tensor * states = dst->src[5];
    const int64_t n_h   = dst->src[2]->ne[1];
    const int64_t n_h_k = dst->src[0]->ne[1];
    const float * q     = static_cast<const float *>(dst->src[0]->data);
    const float * k     = static_cast<const float *>(dst->src[1]->data);
    const float * v     = static_cast<const float *>(dst->src[2]->data);
    const float * g     = static_cast<const float *>(dst->src[3]->data);
    const float * b     = static_cast<const float *>(dst->src[4]->data);
    const float * src   = static_cast<const float *>(states->data) + state_row(states, dst->src[6])*states->ne[0];
    float *       cell  = static_cast<float *>(dst->src[7]->data);
    float *       out   = static_cast<float *>(dst->data);
    const float   scale = 1.0f/sqrtf((float) head_dim);

    for (int64_t h = 0; h < n_h; ++h) {
        const float * q_h   = q + (h % n_h_k)*head_dim;
        const float * k_h   = k + (h % n_h_k)*head_dim;
        const float   decay = expf(g[h]);
        for (int col = 0; col < head_dim; ++col) {
            const float * s_in  = src  + (h*head_dim + col)*head_dim;
            float *       s_out = cell + (h*head_dim + col)*head_dim;
            float kv = 0.0f;
            for (int i = 0; i < head_dim; ++i) {
                kv += s_in[i]*k_h[i];
            }
            const float delta = (v[h*head_dim + col] - decay*kv)*b[h];
            float attn = 0.0f;
            for (int i = 0; i < head_dim; ++i) {
                const float s = decay*s_in[i] + k_h[i]*delta;
                s_out[i] = s;
                attn += s*q_h[i];
            }
            out[h*head_dim + col] = attn*scale;
        }
    }
}

//
// post1
//

// token stride of z in floats (0 if z cannot be taken); contiguous z uses n_heads_tok = n/head_dim, stride = n
bool post1_z_layout(const ggml_tensor * z, int64_t n, int64_t * n_heads_tok_out = nullptr, int64_t * z_stride_tok_out = nullptr) {
    if (!z || z->type != GGML_TYPE_F32 || ggml_nelements(z) != n) {
        return false;
    }
    if (ggml_is_contiguous(z)) {
        if (n_heads_tok_out)  { *n_heads_tok_out  = n / head_dim; }
        if (z_stride_tok_out) { *z_stride_tok_out = n; }
        return true;
    }
    if (z->ne[0] != head_dim || z->ne[1] <= 0 || z->ne[2] <= 0 || z->ne[3] != 1 ||
            z->ne[0]*z->ne[1]*z->ne[2] != n ||
            z->nb[0] != sizeof(float) || z->nb[1] != (size_t) head_dim*sizeof(float) ||
            z->nb[2] < (size_t) (z->ne[1]*head_dim)*sizeof(float) || z->nb[2] % sizeof(float) != 0) {
        return false;
    }
    if (n_heads_tok_out)  { *n_heads_tok_out  = z->ne[1]; }
    if (z_stride_tok_out) { *z_stride_tok_out = (int64_t) (z->nb[2] / sizeof(float)); }
    return true;
}

bool post1_layout(const ggml_tensor * x, const ggml_tensor * w, const ggml_tensor * z) {
    if (!x) {
        return false;
    }
    const int64_t n = ggml_nelements(x);
    return n > 0 && n % head_dim == 0 && n <= INT32_MAX && f32_block(x, n) && post1_z_layout(z, n) && f32_block(w, head_dim);
}

// reference
void post1_cpu(ggml_tensor * dst, int ith, int, void *) {
    if (ith != 0) {
        return;
    }
    const int64_t n       = ggml_nelements(dst->src[0]);
    const float   eps     = ggml_get_op_params_f32(dst, ggml_qwen35_post1_slot_eps);
    const int32_t flags   = ggml_get_op_params_i32(dst, ggml_qwen35_post1_slot_flags);
    const bool    sigmoid = (flags & ggml_qwen35_post1_flag_sigmoid) != 0;
    const float * x       = static_cast<const float *>(dst->src[0]->data);
    const float * w       = static_cast<const float *>(dst->src[1]->data);
    const float * z       = static_cast<const float *>(dst->src[2]->data);
    float *       out     = static_cast<float *>(dst->data);
    int64_t n_heads_tok = 0, z_stride_tok = 0;
    post1_z_layout(dst->src[2], n, &n_heads_tok, &z_stride_tok);

    for (int64_t h = 0; h < n/head_dim; ++h) {
        float sum = 0.0f;
        for (int i = 0; i < head_dim; ++i) {
            sum += x[h*head_dim + i]*x[h*head_dim + i];
        }
        const float norm = 1.0f/sqrtf(sum/head_dim + eps);
        const int64_t tok  = h / n_heads_tok;
        const int64_t hl   = h % n_heads_tok;
        const float * zh   = z + tok*z_stride_tok + hl*head_dim;
        for (int i = 0; i < head_dim; ++i) {
            const float g   = zh[i];
            const float act = sigmoid ? (1.0f/(1.0f + expf(-g))) : (g/(1.0f + expf(-g)));
            out[h*head_dim + i] = act*(norm*x[h*head_dim + i]*w[i]);
        }
    }
}

//
// mvf
//

// number of stacked rows, 0 if the op can not take these tensors
int64_t mvf_layout(const ggml_tensor * x, const ggml_tensor * const * w, int n_w) {
    if (!x || x->type != GGML_TYPE_F32 || !ggml_is_contiguous(x) || x->ne[0] != ggml_nelements(x) || x->ne[0] % 2 != 0 || x->ne[0] > INT32_MAX ||
            n_w < 2 || n_w > ggml_q35moe_mvf_max) {
        return 0;
    }
    int64_t n_rows = 0;
    for (int j = 0; j < n_w; ++j) {
        const ggml_tensor * m = w[j];
        if (!m || m->type != GGML_TYPE_F32 || m->op != GGML_OP_NONE || m->view_src || !ggml_is_matrix(m) || !ggml_is_contiguous(m) ||
                m->ne[0] != x->ne[0] || m->ne[1] > INT32_MAX) {
            return 0;
        }
        n_rows += m->ne[1];
    }
    return n_rows <= INT32_MAX ? n_rows : 0;
}

// reference
void mvf_cpu(ggml_tensor * dst, int ith, int, void *) {
    if (ith != 0) {
        return;
    }
    const ggml_tensor * x_t = dst->src[0];
    const int64_t       n   = x_t->ne[0];
    const float *       x   = static_cast<const float *>(x_t->data);
    float *             out = static_cast<float *>(dst->data);

    for (int j = 1; j < GGML_MAX_SRC && dst->src[j]; ++j) {
        const ggml_tensor * m   = dst->src[j];
        const float *       row = static_cast<const float *>(m->data);
        for (int64_t r = 0; r < m->ne[1]; ++r, row += n) {
            float sum = 0.0f;
            for (int64_t i = 0; i < n; ++i) {
                sum += row[i]*x[i];
            }
            *out++ = sum;
        }
    }
}
//
// prepn, gdnn
//

// tokens of a batch that the ops for a few tokens take
bool few_tokens(int64_t n_t) {
    return n_t >= 2 && n_t <= ggml_q35moe_gdn_few_max();
}

// [n0, n1, n_t] F32 with dense rows, the tokens may have a stride
bool f32_tokens(const ggml_tensor * x, int64_t n0, int64_t n1, int64_t n_t) {
    return x && x->type == GGML_TYPE_F32 && x->ne[0] == n0 && x->ne[1] == n1 && x->ne[2] == n_t && x->ne[3] == 1 &&
        x->nb[0] == sizeof(float) && x->nb[1] == (size_t) n0*sizeof(float) && x->nb[2] >= (size_t) (n0*n1)*sizeof(float) &&
        x->nb[2] % sizeof(float) == 0;
}

// cell is the row of slot 0 in states, the rows of one slot per token exist
bool slot_rows_ok(const ggml_tensor * states, const ggml_tensor * cell, int64_t n_t, int64_t slot_rows) {
    if (states->view_src || cell->view_src != states || cell->view_offs % states->nb[1] != 0) {
        return false;
    }
    const int64_t row = cell->view_offs/states->nb[1];
    return slot_rows >= 1 && slot_rows <= states->ne[1] && row < slot_rows && row + (n_t - 1)*slot_rows < states->ne[1];
}

// token stride in floats for a [n_h, n_t] or [1, n_h, n_t, 1] F32 tensor (contiguous or strided across tokens); 0 if invalid
int64_t prepn_vec_stride(const ggml_tensor * x, int64_t n_h, int64_t n_t) {
    if (!x || x->type != GGML_TYPE_F32 || ggml_nelements(x) != n_h*n_t) {
        return 0;
    }
    if (ggml_is_contiguous(x)) {
        return n_h;
    }
    if (x->nb[0] != sizeof(float)) {
        return 0;
    }
    if (x->ne[0] == n_h && x->ne[1] == n_t && x->ne[2] == 1 && x->ne[3] == 1 &&
            x->nb[1] >= (size_t) n_h*sizeof(float) && x->nb[1] % sizeof(float) == 0) {
        return (int64_t) (x->nb[1]/sizeof(float));
    }
    if (x->ne[0] == 1 && x->ne[1] == n_h && x->ne[2] == n_t && x->ne[3] == 1 &&
            x->nb[1] == sizeof(float) && x->nb[2] >= (size_t) n_h*sizeof(float) && x->nb[2] % sizeof(float) == 0) {
        return (int64_t) (x->nb[2]/sizeof(float));
    }
    return 0;
}

bool prepn_qkv_ok(const ggml_tensor * qkv, int64_t n, int64_t n_t) {
    return qkv && qkv->type == GGML_TYPE_F32 && qkv->ne[0] == n && qkv->ne[1] == n_t && qkv->ne[2] == 1 && qkv->ne[3] == 1 &&
        qkv->nb[0] == sizeof(float) && qkv->nb[1] >= (size_t) n*sizeof(float) && qkv->nb[1] % sizeof(float) == 0;
}

bool prepn_layout(const ggml_tensor * qkv, const ggml_tensor * beta, const ggml_tensor * alpha, const ggml_tensor * conv_w,
        const ggml_tensor * dt, const ggml_tensor * a, const ggml_tensor * states, const ggml_tensor * ids, const ggml_tensor * cell,
        int64_t n_norm, int64_t slot_rows) {
    if (!qkv || !dt) {
        return false;
    }
    const int64_t n   = qkv->ne[0];
    const int64_t n_t = qkv->ne[1];
    const int64_t n_h = ggml_nelements(dt);
    return few_tokens(n_t) && n > 0 && n % head_dim == 0 && n <= INT32_MAX/(n_conv*ggml_q35moe_few_max) && n_norm >= 0 && n_norm <= n &&
        n_norm % head_dim == 0 && n_h > 0 && n_h <= n && prepn_qkv_ok(qkv, n, n_t) &&
        prepn_vec_stride(beta, n_h, n_t) > 0 && prepn_vec_stride(alpha, n_h, n_t) > 0 &&
        f32_block(dt, n_h) && f32_block(a, n_h) && f32_block(conv_w, n_conv*n) && conv_w->ne[0] == n_conv && conv_w->ne[1] == n &&
        state_rows(states, cell, (n_conv - 1)*n) && row_id(ids) && slot_rows_ok(states, cell, n_t, slot_rows);
}

// reference; a channel is read from the state row before its slots are written, the row can be one of the slots
void prepn_cpu(ggml_tensor * dst, int ith, int, void *) {
    if (ith != 0) {
        return;
    }
    const ggml_tensor * states = dst->src[6];
    const int64_t n         = dst->src[0]->ne[0];
    const int64_t n_t       = dst->src[0]->ne[1];
    const int64_t n_h       = ggml_nelements(dst->src[4]);
    const int64_t s_qkv     = (int64_t) (dst->src[0]->nb[1]/sizeof(float));
    const int64_t s_beta    = prepn_vec_stride(dst->src[1], n_h, n_t);
    const int64_t s_alpha   = prepn_vec_stride(dst->src[2], n_h, n_t);
    const int64_t n_norm    = ggml_get_op_params_i32(dst, ggml_qwen35_prep1_slot_n_norm);
    const float   eps       = ggml_get_op_params_f32(dst, ggml_qwen35_prep1_slot_eps);
    const float   scale     = ggml_get_op_params_f32(dst, ggml_qwen35_prep1_slot_scale);
    const int64_t slot_size = ggml_get_op_params_i32(dst, ggml_q35moe_prepn_slot_slot_rows)*states->ne[0];
    const float * qkv    = static_cast<const float *>(dst->src[0]->data);
    const float * beta   = static_cast<const float *>(dst->src[1]->data);
    const float * alpha  = static_cast<const float *>(dst->src[2]->data);
    const float * weight = static_cast<const float *>(dst->src[3]->data);
    const float * dt     = static_cast<const float *>(dst->src[4]->data);
    const float * a      = static_cast<const float *>(dst->src[5]->data);
    const float * past   = static_cast<const float *>(states->data) + state_row(states, dst->src[7])*states->ne[0];
    float *       cell   = static_cast<float *>(dst->src[8]->data);
    float *       out    = static_cast<float *>(dst->data);

    for (int64_t c = 0; c < n; ++c) {
        float x[n_conv - 1 + ggml_q35moe_few_max];
        for (int j = 0; j < n_conv - 1; ++j) {
            x[j] = past[c*(n_conv - 1) + j];
        }
        for (int64_t t = 0; t < n_t; ++t) {
            x[n_conv - 1 + t] = qkv[t*s_qkv + c];
        }
        for (int64_t t = 0; t < n_t; ++t) {
            float sum = 0.0f;
            for (int j = 0; j < n_conv; ++j) {
                sum += x[t + j]*weight[c*n_conv + j];
            }
            out[t*n + c] = sum/(1.0f + expf(-sum));
        }
        for (int64_t s = 0; s < n_t; ++s) {
            for (int j = 0; j < n_conv - 1; ++j) {
                cell[s*slot_size + c*(n_conv - 1) + j] = x[n_t - s + j];
            }
        }
    }
    for (int64_t t = 0; t < n_t; ++t) {
        for (int64_t h = 0; h < n_norm/head_dim; ++h) {
            float * y = out + t*n + h*head_dim;
            float sum = 0.0f;
            for (int i = 0; i < head_dim; ++i) {
                sum += y[i]*y[i];
            }
            const float norm = 1.0f/sqrtf(sum/head_dim + eps);
            for (int i = 0; i < head_dim; ++i) {
                y[i] = scale*(norm*y[i]);
            }
        }
        for (int64_t h = 0; h < n_h; ++h) {
            const float v = alpha[t*s_alpha + h] + dt[h];
            out[n_t*n + t*n_h + h]           = 1.0f/(1.0f + expf(-beta[t*s_beta + h]));
            out[n_t*n + n_t*n_h + t*n_h + h] = (v > 20.0f ? v : log1pf(expf(v)))*a[h];
        }
    }
}

bool gdnn_layout(const ggml_tensor * q, const ggml_tensor * k, const ggml_tensor * v, const ggml_tensor * g, const ggml_tensor * b,
        const ggml_tensor * states, const ggml_tensor * ids, const ggml_tensor * cell, int64_t slot_rows) {
    if (!q || !v) {
        return false;
    }
    const int64_t n_h   = v->ne[1];
    const int64_t n_h_k = q->ne[1];
    const int64_t n_t   = v->ne[2];
    return few_tokens(n_t) && n_h > 0 && n_h <= INT32_MAX/(head_dim*head_dim) && n_h_k > 0 && n_h % n_h_k == 0 &&
        f32_tokens(v, head_dim, n_h, n_t) && f32_tokens(q, head_dim, n_h_k, n_t) && f32_tokens(k, head_dim, n_h_k, n_t) &&
        q->nb[2] == k->nb[2] && f32_block(g, n_h*n_t) && f32_block(b, n_h*n_t) &&
        state_rows(states, cell, head_dim*head_dim*n_h) && row_id(ids) && slot_rows_ok(states, cell, n_t, slot_rows);
}

// reference; a row of the state is read before its slots are written, the state row can be one of the slots
void gdnn_cpu(ggml_tensor * dst, int ith, int, void *) {
    if (ith != 0) {
        return;
    }
    const ggml_tensor * states = dst->src[5];
    const int64_t n_h       = dst->src[2]->ne[1];
    const int64_t n_h_k     = dst->src[0]->ne[1];
    const int64_t n_t       = dst->src[2]->ne[2];
    const int64_t slot_size = ggml_get_op_params_i32(dst, ggml_q35moe_gdnn_slot_slot_rows)*states->ne[0];
    const int64_t s_qk      = dst->src[0]->nb[2]/sizeof(float);
    const int64_t s_v       = dst->src[2]->nb[2]/sizeof(float);
    const float * q     = static_cast<const float *>(dst->src[0]->data);
    const float * k     = static_cast<const float *>(dst->src[1]->data);
    const float * v     = static_cast<const float *>(dst->src[2]->data);
    const float * g     = static_cast<const float *>(dst->src[3]->data);
    const float * b     = static_cast<const float *>(dst->src[4]->data);
    const float * src   = static_cast<const float *>(states->data) + state_row(states, dst->src[6])*states->ne[0];
    float *       cell  = static_cast<float *>(dst->src[7]->data);
    float *       out   = static_cast<float *>(dst->data);
    const float   scale = 1.0f/sqrtf((float) head_dim);

    for (int64_t h = 0; h < n_h; ++h) {
        for (int col = 0; col < head_dim; ++col) {
            float s[head_dim];
            std::memcpy(s, src + (h*head_dim + col)*head_dim, sizeof(s));
            for (int64_t t = 0; t < n_t; ++t) {
                const float * q_h   = q + t*s_qk + (h % n_h_k)*head_dim;
                const float * k_h   = k + t*s_qk + (h % n_h_k)*head_dim;
                const float   decay = expf(g[t*n_h + h]);
                float kv = 0.0f;
                for (int i = 0; i < head_dim; ++i) {
                    kv += s[i]*k_h[i];
                }
                const float delta = (v[t*s_v + h*head_dim + col] - decay*kv)*b[t*n_h + h];
                float attn = 0.0f;
                for (int i = 0; i < head_dim; ++i) {
                    s[i] = decay*s[i] + k_h[i]*delta;
                    attn += s[i]*q_h[i];
                }
                out[(t*n_h + h)*head_dim + col] = attn*scale;
                std::memcpy(cell + (n_t - 1 - t)*slot_size + (h*head_dim + col)*head_dim, s, sizeof(s));
            }
        }
    }
}

// gdn_replay: pend rows, rep pairs and the replay of the kept tokens of a cell

// [ggml_q35moe_gdnr_pend_row(n_h, n_h_k), n] F32, one row per cell
bool pend_rows(const ggml_tensor * pend, int64_t n_h, int64_t n_h_k, int64_t slot_rows) {
    return pend && pend->type == GGML_TYPE_F32 && ggml_is_matrix(pend) && ggml_is_contiguous(pend) && !pend->view_src &&
        pend->ne[0] == ggml_q35moe_gdnr_pend_row(n_h, n_h_k) && pend->ne[1] >= slot_rows;
}

// n I32 pairs
bool rep_pairs(const ggml_tensor * rep, int64_t n) {
    return rep && rep->type == GGML_TYPE_I32 && ggml_is_contiguous(rep) && ggml_nelements(rep) == 2*n;
}

// kept tokens of pair i; a bad pair keeps none
int64_t rep_count(const ggml_tensor * rep, int64_t i) {
    const int32_t n = static_cast<const int32_t *>(rep->data)[2*i];
    const int32_t h = static_cast<const int32_t *>(rep->data)[2*i + 1];
    return n > 0 && n <= ggml_q35moe_few_max && (h == 0 || h == 1) ? n : 0;
}

int64_t rep_half(const ggml_tensor * rep, int64_t i) {
    return static_cast<const int32_t *>(rep->data)[2*i + 1] == 1 ? 1 : 0;
}

// offsets in a half of a pend row
int64_t pend_k(int64_t n_h_k, int64_t t, int64_t j) { return (t*n_h_k + j)*head_dim; }
int64_t pend_v(int64_t n_h, int64_t n_h_k, int64_t t, int64_t h) { return ggml_q35moe_few_max*n_h_k*head_dim + (t*n_h + h)*head_dim; }
int64_t pend_g(int64_t n_h, int64_t n_h_k, int64_t t, int64_t h) { return ggml_q35moe_few_max*(n_h_k + n_h)*head_dim + t*n_h + h; }
int64_t pend_b(int64_t n_h, int64_t n_h_k, int64_t t, int64_t h) { return pend_g(n_h, n_h_k, 0, 0) + ggml_q35moe_few_max*n_h + t*n_h + h; }

// column col of head h of a state: the kept tokens of a pend half, the update of gdnn_cpu without the output
void replay_col(float * s, const float * half, int64_t n_keep, int64_t n_h, int64_t n_h_k, int64_t h, int col) {
    for (int64_t t = 0; t < n_keep; ++t) {
        const float * k_h   = half + pend_k(n_h_k, t, h % n_h_k);
        const float   decay = expf(half[pend_g(n_h, n_h_k, t, h)]);
        float kv = 0.0f;
        for (int i = 0; i < head_dim; ++i) {
            kv += s[i]*k_h[i];
        }
        const float delta = (half[pend_v(n_h, n_h_k, t, h) + col] - decay*kv)*half[pend_b(n_h, n_h_k, t, h)];
        for (int i = 0; i < head_dim; ++i) {
            s[i] = decay*s[i] + k_h[i]*delta;
        }
    }
}

bool gdnr_layout(const ggml_tensor * q, const ggml_tensor * k, const ggml_tensor * v, const ggml_tensor * g, const ggml_tensor * b,
        const ggml_tensor * states, const ggml_tensor * ids, const ggml_tensor * rep, const ggml_tensor * pend, int64_t cell,
        int64_t slot_rows) {
    if (!q || !v) {
        return false;
    }
    const int64_t n_h   = v->ne[1];
    const int64_t n_h_k = q->ne[1];
    const int64_t n_t   = v->ne[2];
    return few_tokens(n_t) && n_h > 0 && n_h <= INT32_MAX/(head_dim*head_dim) && n_h_k > 0 && n_h % n_h_k == 0 &&
        f32_tokens(v, head_dim, n_h, n_t) && f32_tokens(q, head_dim, n_h_k, n_t) && f32_tokens(k, head_dim, n_h_k, n_t) &&
        q->nb[2] == k->nb[2] && f32_block(g, n_h*n_t) && f32_block(b, n_h*n_t) &&
        states && states->type == GGML_TYPE_F32 && ggml_is_matrix(states) && ggml_is_contiguous(states) && !states->view_src &&
        states->ne[0] == head_dim*head_dim*n_h && row_id(ids) && rep_pairs(rep, 1) && slot_rows >= 1 && slot_rows <= states->ne[1] &&
        cell >= 0 && cell < slot_rows && pend_rows(pend, n_h, n_h_k, slot_rows);
}

// reference: the state of the batch is read (and the kept tokens replayed) before cell and the pend row of the cell are written
void gdnr_cpu(ggml_tensor * dst, int ith, int, void *) {
    if (ith != 0) {
        return;
    }
    const ggml_tensor * states = dst->src[5];
    const ggml_tensor * rep    = dst->src[7];
    const ggml_tensor * pend   = dst->src[8];
    const int64_t n_h       = dst->src[2]->ne[1];
    const int64_t n_h_k     = dst->src[0]->ne[1];
    const int64_t n_t       = dst->src[2]->ne[2];
    const int64_t slot_rows = ggml_get_op_params_i32(dst, ggml_q35moe_gdnr_slot_slot_rows);
    const int64_t s_qk      = dst->src[0]->nb[2]/sizeof(float);
    const int64_t s_v       = dst->src[2]->nb[2]/sizeof(float);
    const int64_t n_half    = ggml_q35moe_gdnr_pend_half(n_h, n_h_k);
    const float * q     = static_cast<const float *>(dst->src[0]->data);
    const float * k     = static_cast<const float *>(dst->src[1]->data);
    const float * v     = static_cast<const float *>(dst->src[2]->data);
    const float * g     = static_cast<const float *>(dst->src[3]->data);
    const float * b     = static_cast<const float *>(dst->src[4]->data);
    const int64_t row    = state_row(states, dst->src[6]);
    const int64_t c_src  = row % slot_rows;
    const int64_t n_keep = rep_count(rep, 0);
    const int64_t half   = rep_half(rep, 0);
    const float * src    = static_cast<const float *>(states->data) + (n_keep > 0 ? c_src : row)*states->ne[0];
    const float * p_src  = static_cast<const float *>(pend->data) + c_src*pend->ne[0] + half*n_half;
    const int64_t c_dst  = ggml_get_op_params_i32(dst, ggml_q35moe_gdnr_slot_cell);
    float *       cell   = static_cast<float *>(states->data) + c_dst*states->ne[0];
    float *       p_dst  = static_cast<float *>(pend->data) + c_dst*pend->ne[0] + (1 - half)*n_half;
    float *       out    = static_cast<float *>(dst->data);
    const float   scale  = 1.0f/sqrtf((float) head_dim);

    for (int64_t h = 0; h < n_h; ++h) {
        for (int col = 0; col < head_dim; ++col) {
            float s[head_dim];
            std::memcpy(s, src + (h*head_dim + col)*head_dim, sizeof(s));
            replay_col(s, p_src, n_keep, n_h, n_h_k, h, col);
            std::memcpy(cell + (h*head_dim + col)*head_dim, s, sizeof(s));
            for (int64_t t = 0; t < n_t; ++t) {
                const float * q_h   = q + t*s_qk + (h % n_h_k)*head_dim;
                const float * k_h   = k + t*s_qk + (h % n_h_k)*head_dim;
                const float   decay = expf(g[t*n_h + h]);
                float kv = 0.0f;
                for (int i = 0; i < head_dim; ++i) {
                    kv += s[i]*k_h[i];
                }
                const float delta = (v[t*s_v + h*head_dim + col] - decay*kv)*b[t*n_h + h];
                float attn = 0.0f;
                for (int i = 0; i < head_dim; ++i) {
                    s[i] = decay*s[i] + k_h[i]*delta;
                    attn += s[i]*q_h[i];
                }
                out[(t*n_h + h)*head_dim + col] = attn*scale;
            }
        }
    }
    for (int64_t t = 0; t < n_t; ++t) {
        for (int64_t j = 0; j < n_h_k; ++j) {
            std::memcpy(p_dst + pend_k(n_h_k, t, j), k + t*s_qk + j*head_dim, head_dim*sizeof(float));
        }
        for (int64_t h = 0; h < n_h; ++h) {
            std::memcpy(p_dst + pend_v(n_h, n_h_k, t, h), v + t*s_v + h*head_dim, head_dim*sizeof(float));
            p_dst[pend_g(n_h, n_h_k, t, h)] = g[t*n_h + h];
            p_dst[pend_b(n_h, n_h_k, t, h)] = b[t*n_h + h];
        }
    }
}

bool gdnm_layout(const ggml_tensor * states, const ggml_tensor * pend, const ggml_tensor * ids, const ggml_tensor * rep, int64_t slot_rows) {
    if (!states || !pend || !ids || states->type != GGML_TYPE_F32 || !ggml_is_matrix(states) || !ggml_is_contiguous(states) ||
            states->view_src || states->ne[0] % (head_dim*head_dim) != 0) {
        return false;
    }
    const int64_t n_h  = states->ne[0]/(head_dim*head_dim);
    const int64_t n_s  = ggml_nelements(ids);
    if (n_s < 1 || ids->type != GGML_TYPE_I32 || !ggml_is_contiguous(ids) || slot_rows < 1 || slot_rows > states->ne[1]) {
        return false;
    }
    // the key head count is the one that makes the row size of pend
    for (int64_t n_h_k = 1; n_h_k <= n_h; ++n_h_k) {
        if (n_h % n_h_k == 0 && pend->ne[0] == ggml_q35moe_gdnr_pend_row(n_h, n_h_k)) {
            return rep_pairs(rep, n_s) && pend_rows(pend, n_h, n_h_k, slot_rows);
        }
    }
    return false;
}

int64_t gdnm_n_h_k(const ggml_tensor * op) {
    const int64_t n_h = op->src[0]->ne[0]/(head_dim*head_dim);
    for (int64_t n_h_k = 1; n_h_k <= n_h; ++n_h_k) {
        if (n_h % n_h_k == 0 && op->src[1]->ne[0] == ggml_q35moe_gdnr_pend_row(n_h, n_h_k)) {
            return n_h_k;
        }
    }
    return 0;
}

// reference: every sequence with kept tokens reads the row of slot 0 of its cell and writes the row that ids names
void gdnm_cpu(ggml_tensor * dst, int ith, int, void *) {
    if (ith != 0) {
        return;
    }
    const ggml_tensor * states = dst->src[0];
    const ggml_tensor * pend   = dst->src[1];
    const ggml_tensor * rep    = dst->src[3];
    const int64_t n_h       = states->ne[0]/(head_dim*head_dim);
    const int64_t n_h_k     = gdnm_n_h_k(dst);
    const int64_t slot_rows = ggml_get_op_params_i32(dst, ggml_q35moe_gdnr_slot_slot_rows);
    const int64_t n_half    = ggml_q35moe_gdnr_pend_half(n_h, n_h_k);
    for (int64_t i = 0; i < ggml_nelements(dst->src[2]); ++i) {
        const int64_t n_keep = rep_count(rep, i);
        if (n_keep == 0) {
            continue;
        }
        const int32_t id  = static_cast<const int32_t *>(dst->src[2]->data)[i];
        const int64_t row = id >= 0 && id < states->ne[1] ? id : 0;
        const int64_t c   = row % slot_rows;
        const float * src = static_cast<const float *>(states->data) + c*states->ne[0];
        float *       out = static_cast<float *>(states->data) + row*states->ne[0];
        const float * p   = static_cast<const float *>(pend->data) + c*pend->ne[0] + rep_half(rep, i)*n_half;
        for (int64_t h = 0; h < n_h; ++h) {
            for (int col = 0; col < head_dim; ++col) {
                float s[head_dim];
                std::memcpy(s, src + (h*head_dim + col)*head_dim, sizeof(s));
                replay_col(s, p, n_keep, n_h, n_h_k, h, col);
                std::memcpy(out + (h*head_dim + col)*head_dim, s, sizeof(s));
            }
        }
    }
    static_cast<float *>(dst->data)[0] = 0.0f;
}
} // namespace

bool ggml_qwen35_mvshare_enabled() {
    return ggml_kperf_on(GGML_KPERF_QWEN35_MVSHARE);
}

ggml_tensor * ggml_qwen35_try_mvshare(ggml_context * ctx, ggml_tensor ** w, int n_w, ggml_tensor * x) {
    const int64_t n_rows = ggml_qwen35_mvshare_enabled() || ggml_q35moe_mvshare_enabled() ? mvshare_layout(x, w, n_w) : 0;
    if (n_rows == 0) {
        return nullptr;
    }
    ggml_tensor * args[1 + ggml_qwen35_mvshare_max] = { x };
    for (int j = 0; j < n_w; ++j) {
        args[j + 1] = w[j];
    }
    return ggml_custom_4d(ctx, GGML_TYPE_F32, n_rows, 1, 1, 1, args, n_w + 1, mvshare_cpu, 1, nullptr);
}

bool ggml_qwen35_is_mvshare(const ggml_tensor * op) {
    int n_w = 0;
    for (int j = 1; op && j < GGML_MAX_SRC && op->src[j]; ++j) {
        n_w++;
    }
    if (!custom_op(op, mvshare_cpu, n_w + 1) || op->ne[1] != 1 || op->ne[2] != 1 || op->ne[3] != 1) {
        return false;
    }
    const int64_t n_rows = mvshare_layout(op->src[0], op->src + 1, n_w);
    return n_rows > 0 && n_rows == op->ne[0];
}

bool ggml_qwen35_prep1_enabled() {
    return ggml_kperf_on(GGML_KPERF_QWEN35_PREP1);
}

ggml_tensor * ggml_qwen35_try_prep1(ggml_context * ctx, ggml_tensor * qkv, ggml_tensor * beta, ggml_tensor * alpha,
        ggml_tensor * conv_w, ggml_tensor * dt, ggml_tensor * a, ggml_tensor * states, ggml_tensor * ids, ggml_tensor * cell,
        int64_t n_norm, float eps, float scale) {
    if (!(ggml_qwen35_prep1_enabled() || ggml_q35moe_prep1_enabled()) || !prep1_layout(qkv, beta, alpha, conv_w, dt, a, states, ids, cell, n_norm)) {
        return nullptr;
    }
    ggml_tensor * args[] = { qkv, beta, alpha, conv_w, dt, a, states, ids, cell };
    ggml_tensor * op = ggml_custom_4d(ctx, GGML_TYPE_F32, ggml_nelements(qkv) + 2*ggml_nelements(beta), 1, 1, 1, args, 9, prep1_cpu, 1, nullptr);
    ggml_set_op_params_i32(op, ggml_qwen35_prep1_slot_n_norm, (int32_t) n_norm);
    ggml_set_op_params_f32(op, ggml_qwen35_prep1_slot_eps,    eps);
    ggml_set_op_params_f32(op, ggml_qwen35_prep1_slot_scale,  scale);
    return op;
}

bool ggml_qwen35_is_prep1(const ggml_tensor * op) {
    if (!custom_op(op, prep1_cpu, 9) || op->ne[1] != 1 || op->ne[2] != 1 || op->ne[3] != 1) {
        return false;
    }
    return prep1_layout(op->src[0], op->src[1], op->src[2], op->src[3], op->src[4], op->src[5], op->src[6], op->src[7], op->src[8],
            ggml_get_op_params_i32(op, ggml_qwen35_prep1_slot_n_norm)) &&
        op->ne[0] == ggml_nelements(op->src[0]) + 2*ggml_nelements(op->src[1]);
}

bool ggml_qwen35_gdn1_enabled() {
    return ggml_kperf_on(GGML_KPERF_QWEN35_GDN1);
}

ggml_tensor * ggml_qwen35_try_gdn1(ggml_context * ctx, ggml_tensor * q, ggml_tensor * k, ggml_tensor * v,
        ggml_tensor * g, ggml_tensor * b, ggml_tensor * states, ggml_tensor * ids, ggml_tensor * cell) {
    if (!(ggml_qwen35_gdn1_enabled() || ggml_q35moe_gdn1_enabled()) || !gdn1_layout(q, k, v, g, b, states, ids, cell)) {
        return nullptr;
    }
    ggml_tensor * args[] = { q, k, v, g, b, states, ids, cell };
    return ggml_custom_4d(ctx, GGML_TYPE_F32, head_dim, v->ne[1], 1, 1, args, 8, gdn1_cpu, 1, nullptr);
}

bool ggml_qwen35_is_gdn1(const ggml_tensor * op) {
    return custom_op(op, gdn1_cpu, 8) && op->ne[0] == head_dim && op->ne[2] == 1 && op->ne[3] == 1 &&
        gdn1_layout(op->src[0], op->src[1], op->src[2], op->src[3], op->src[4], op->src[5], op->src[6], op->src[7]) &&
        op->ne[1] == op->src[2]->ne[1];
}

bool ggml_qwen35_post1_enabled() {
    return ggml_kperf_on(GGML_KPERF_QWEN35_POST1);
}

ggml_tensor * ggml_qwen35_try_post1_ex(ggml_context * ctx, ggml_tensor * x, ggml_tensor * w, ggml_tensor * z, float eps, bool use_sigmoid) {
    if (!(ggml_qwen35_post1_enabled() || ggml_q35moe_post1_enabled() || ggml_q35moe_postn_enabled()) || !post1_layout(x, w, z)) {
        return nullptr;
    }
    ggml_tensor * args[] = { x, w, z };
    ggml_tensor * op = ggml_custom_4d(ctx, GGML_TYPE_F32, ggml_nelements(x), 1, 1, 1, args, 3, post1_cpu, 1, nullptr);
    ggml_set_op_params_f32(op, ggml_qwen35_post1_slot_eps, eps);
    ggml_set_op_params_i32(op, ggml_qwen35_post1_slot_flags, use_sigmoid ? ggml_qwen35_post1_flag_sigmoid : 0);
    return op;
}

ggml_tensor * ggml_qwen35_try_post1(ggml_context * ctx, ggml_tensor * x, ggml_tensor * w, ggml_tensor * z, float eps) {
    return ggml_qwen35_try_post1_ex(ctx, x, w, z, eps, false);
}

bool ggml_qwen35_is_post1(const ggml_tensor * op) {
    const int32_t flags = op ? ggml_get_op_params_i32(op, ggml_qwen35_post1_slot_flags) : 0;
    return custom_op(op, post1_cpu, 3) && op->ne[1] == 1 && op->ne[2] == 1 && op->ne[3] == 1 &&
        (flags & ~ggml_qwen35_post1_flag_sigmoid) == 0 &&
        post1_layout(op->src[0], op->src[1], op->src[2]) && op->ne[0] == ggml_nelements(op->src[0]);
}

bool ggml_q35moe_mvshare_enabled() {
    return ggml_kperf_on(GGML_KPERF_QWEN35MOE_MVSHARE);
}

bool ggml_q35moe_prep1_enabled() {
    return ggml_kperf_on(GGML_KPERF_QWEN35MOE_PREP1);
}

bool ggml_q35moe_gdn1_enabled() {
    return ggml_kperf_on(GGML_KPERF_QWEN35MOE_GDN1);
}

bool ggml_q35moe_post1_enabled() {
    return ggml_kperf_on(GGML_KPERF_QWEN35MOE_POST1);
}

bool ggml_q35moe_mvsharen_enabled() {
    return ggml_kperf_on(GGML_KPERF_QWEN35MOE_MVSHAREN);
}

int ggml_q35moe_mvsharen_ncols() {
    return ggml_kperf_on(GGML_KPERF_QWEN35MOE_MV8) ? ggml_q35moe_mvsharen_ncols_max : 5;
}

ggml_tensor * ggml_q35moe_try_mvsharen(ggml_context * ctx, ggml_tensor ** w, int n_w, ggml_tensor * x) {
    const int64_t n_rows = ggml_q35moe_mvsharen_enabled() ? mvsharen_layout(x, w, n_w) : 0;
    if (n_rows == 0) {
        return nullptr;
    }
    ggml_tensor * args[1 + ggml_q35moe_mvsharen_max] = { x };
    for (int j = 0; j < n_w; ++j) {
        args[j + 1] = w[j];
    }
    return ggml_custom_4d(ctx, GGML_TYPE_F32, n_rows*x->ne[1], 1, 1, 1, args, n_w + 1, mvsharen_cpu, 1, nullptr);
}

bool ggml_q35moe_is_mvsharen(const ggml_tensor * op) {
    int n_w = 0;
    for (int j = 1; op && j < GGML_MAX_SRC && op->src[j]; ++j) {
        n_w++;
    }
    if (!custom_op(op, mvsharen_cpu, n_w + 1) || op->ne[1] != 1 || op->ne[2] != 1 || op->ne[3] != 1) {
        return false;
    }
    const int64_t n_rows = mvsharen_layout(op->src[0], op->src + 1, n_w);
    return n_rows > 0 && n_rows*op->src[0]->ne[1] == op->ne[0];
}

bool ggml_q35moe_ba1_enabled() {
    return ggml_kperf_on(GGML_KPERF_QWEN35MOE_BA1);
}

ggml_tensor * ggml_q35moe_try_mvf(ggml_context * ctx, ggml_tensor ** w, int n_w, ggml_tensor * x) {
    const int64_t n_rows = ggml_q35moe_ba1_enabled() ? mvf_layout(x, w, n_w) : 0;
    if (n_rows == 0) {
        return nullptr;
    }
    ggml_tensor * args[1 + ggml_q35moe_mvf_max] = { x };
    for (int j = 0; j < n_w; ++j) {
        args[j + 1] = w[j];
    }
    return ggml_custom_4d(ctx, GGML_TYPE_F32, n_rows, 1, 1, 1, args, n_w + 1, mvf_cpu, 1, nullptr);
}

bool ggml_q35moe_is_mvf(const ggml_tensor * op) {
    int n_w = 0;
    for (int j = 1; op && j < GGML_MAX_SRC && op->src[j]; ++j) {
        n_w++;
    }
    if (!custom_op(op, mvf_cpu, n_w + 1) || op->ne[1] != 1 || op->ne[2] != 1 || op->ne[3] != 1) {
        return false;
    }
    const int64_t n_rows = mvf_layout(op->src[0], op->src + 1, n_w);
    return n_rows > 0 && n_rows == op->ne[0];
}

bool ggml_q35moe_ban_enabled() {
    return ggml_kperf_on(GGML_KPERF_QWEN35MOE_BAN);
}

ggml_tensor * ggml_q35moe_try_mvfn(ggml_context * ctx, ggml_tensor ** w, int n_w, ggml_tensor * x) {
    const int64_t n_rows = ggml_q35moe_ban_enabled() ? mvfn_layout(x, w, n_w) : 0;
    if (n_rows == 0) {
        return nullptr;
    }
    ggml_tensor * args[1 + ggml_q35moe_mvf_max] = { x };
    for (int j = 0; j < n_w; ++j) {
        args[j + 1] = w[j];
    }
    return ggml_custom_4d(ctx, GGML_TYPE_F32, n_rows*x->ne[1], 1, 1, 1, args, n_w + 1, mvfn_cpu, 1, nullptr);
}

bool ggml_q35moe_is_mvfn(const ggml_tensor * op) {
    int n_w = 0;
    for (int j = 1; op && j < GGML_MAX_SRC && op->src[j]; ++j) {
        n_w++;
    }
    if (!custom_op(op, mvfn_cpu, n_w + 1) || op->ne[1] != 1 || op->ne[2] != 1 || op->ne[3] != 1) {
        return false;
    }
    const int64_t n_rows = mvfn_layout(op->src[0], op->src + 1, n_w);
    return n_rows > 0 && n_rows*op->src[0]->ne[1] == op->ne[0];
}

bool ggml_q35moe_rs1_enabled() {
    return ggml_kperf_on(GGML_KPERF_QWEN35MOE_RS1);
}

bool ggml_q35moe_prepn_enabled() {
    return ggml_kperf_on(GGML_KPERF_QWEN35MOE_PREPN);
}

ggml_tensor * ggml_q35moe_try_prepn(ggml_context * ctx, ggml_tensor * qkv, ggml_tensor * beta, ggml_tensor * alpha,
        ggml_tensor * conv_w, ggml_tensor * dt, ggml_tensor * a, ggml_tensor * states, ggml_tensor * ids, ggml_tensor * cell,
        int64_t n_norm, float eps, float scale, int64_t slot_rows) {
    if (!ggml_q35moe_prepn_enabled() || slot_rows > INT32_MAX || !prepn_layout(qkv, beta, alpha, conv_w, dt, a, states, ids, cell, n_norm, slot_rows)) {
        return nullptr;
    }
    ggml_tensor * args[] = { qkv, beta, alpha, conv_w, dt, a, states, ids, cell };
    ggml_tensor * op = ggml_custom_4d(ctx, GGML_TYPE_F32, ggml_nelements(qkv) + 2*ggml_nelements(beta), 1, 1, 1, args, 9, prepn_cpu, 1, nullptr);
    ggml_set_op_params_i32(op, ggml_qwen35_prep1_slot_n_norm,    (int32_t) n_norm);
    ggml_set_op_params_f32(op, ggml_qwen35_prep1_slot_eps,       eps);
    ggml_set_op_params_f32(op, ggml_qwen35_prep1_slot_scale,     scale);
    ggml_set_op_params_i32(op, ggml_q35moe_prepn_slot_slot_rows, (int32_t) slot_rows);
    return op;
}

bool ggml_q35moe_is_prepn(const ggml_tensor * op) {
    if (!custom_op(op, prepn_cpu, 9) || op->ne[1] != 1 || op->ne[2] != 1 || op->ne[3] != 1) {
        return false;
    }
    return prepn_layout(op->src[0], op->src[1], op->src[2], op->src[3], op->src[4], op->src[5], op->src[6], op->src[7], op->src[8],
            ggml_get_op_params_i32(op, ggml_qwen35_prep1_slot_n_norm), ggml_get_op_params_i32(op, ggml_q35moe_prepn_slot_slot_rows)) &&
        op->ne[0] == ggml_nelements(op->src[0]) + 2*ggml_nelements(op->src[1]);
}

bool ggml_q35moe_gdnn_enabled() {
    return ggml_kperf_on(GGML_KPERF_QWEN35MOE_GDNN);
}

ggml_tensor * ggml_q35moe_try_gdnn(ggml_context * ctx, ggml_tensor * q, ggml_tensor * k, ggml_tensor * v,
        ggml_tensor * g, ggml_tensor * b, ggml_tensor * states, ggml_tensor * ids, ggml_tensor * cell, int64_t slot_rows) {
    if (!ggml_q35moe_gdnn_enabled() || slot_rows > INT32_MAX || !gdnn_layout(q, k, v, g, b, states, ids, cell, slot_rows)) {
        return nullptr;
    }
    ggml_tensor * args[] = { q, k, v, g, b, states, ids, cell };
    ggml_tensor * op = ggml_custom_4d(ctx, GGML_TYPE_F32, head_dim, v->ne[1], v->ne[2], 1, args, 8, gdnn_cpu, 1, nullptr);
    ggml_set_op_params_i32(op, ggml_q35moe_gdnn_slot_slot_rows, (int32_t) slot_rows);
    return op;
}

bool ggml_q35moe_is_gdnn(const ggml_tensor * op) {
    return custom_op(op, gdnn_cpu, 8) && op->ne[0] == head_dim && op->ne[3] == 1 &&
        gdnn_layout(op->src[0], op->src[1], op->src[2], op->src[3], op->src[4], op->src[5], op->src[6], op->src[7],
                ggml_get_op_params_i32(op, ggml_q35moe_gdnn_slot_slot_rows)) &&
        op->ne[1] == op->src[2]->ne[1] && op->ne[2] == op->src[2]->ne[2];
}

bool ggml_q35moe_gdn_replay_enabled() {
    return ggml_kperf_on(GGML_KPERF_QWEN35MOE_GDN_REPLAY);
}

ggml_tensor * ggml_q35moe_try_gdnr(ggml_context * ctx, ggml_tensor * q, ggml_tensor * k, ggml_tensor * v,
        ggml_tensor * g, ggml_tensor * b, ggml_tensor * states, ggml_tensor * ids, ggml_tensor * rep, ggml_tensor * pend,
        int64_t cell, int64_t slot_rows) {
    if (!ggml_q35moe_gdn_replay_enabled() || slot_rows > INT32_MAX || !gdnr_layout(q, k, v, g, b, states, ids, rep, pend, cell, slot_rows)) {
        return nullptr;
    }
    // ggml_custom_4d takes fewer than GGML_MAX_SRC sources: the cell of the batch is an op parameter
    ggml_tensor * args[] = { q, k, v, g, b, states, ids, rep, pend };
    ggml_tensor * op = ggml_custom_4d(ctx, GGML_TYPE_F32, head_dim, v->ne[1], v->ne[2], 1, args, 9, gdnr_cpu, 1, nullptr);
    ggml_set_op_params_i32(op, ggml_q35moe_gdnr_slot_slot_rows, (int32_t) slot_rows);
    ggml_set_op_params_i32(op, ggml_q35moe_gdnr_slot_cell,      (int32_t) cell);
    return op;
}

bool ggml_q35moe_is_gdnr(const ggml_tensor * op) {
    return custom_op(op, gdnr_cpu, 9) && op->ne[0] == head_dim && op->ne[3] == 1 &&
        gdnr_layout(op->src[0], op->src[1], op->src[2], op->src[3], op->src[4], op->src[5], op->src[6], op->src[7], op->src[8],
                ggml_get_op_params_i32(op, ggml_q35moe_gdnr_slot_cell), ggml_get_op_params_i32(op, ggml_q35moe_gdnr_slot_slot_rows)) &&
        op->ne[1] == op->src[2]->ne[1] && op->ne[2] == op->src[2]->ne[2];
}

ggml_tensor * ggml_q35moe_try_gdnm(ggml_context * ctx, ggml_tensor * states, ggml_tensor * pend, ggml_tensor * ids, ggml_tensor * rep,
        int64_t slot_rows) {
    if (!ggml_q35moe_gdn_replay_enabled() || slot_rows > INT32_MAX || !gdnm_layout(states, pend, ids, rep, slot_rows)) {
        return nullptr;
    }
    ggml_tensor * args[] = { states, pend, ids, rep };
    ggml_tensor * op = ggml_custom_4d(ctx, GGML_TYPE_F32, 1, 1, 1, 1, args, 4, gdnm_cpu, 1, nullptr);
    ggml_set_op_params_i32(op, ggml_q35moe_gdnr_slot_slot_rows, (int32_t) slot_rows);
    return op;
}

bool ggml_q35moe_is_gdnm(const ggml_tensor * op) {
    return custom_op(op, gdnm_cpu, 4) && ggml_nelements(op) == 1 &&
        gdnm_layout(op->src[0], op->src[1], op->src[2], op->src[3], ggml_get_op_params_i32(op, ggml_q35moe_gdnr_slot_slot_rows));
}

bool ggml_q35moe_postn_enabled() {
    return ggml_kperf_on(GGML_KPERF_QWEN35MOE_POSTN);
}

int ggml_q35moe_gdn_few_max() {
    static_assert(ggml_q35moe_few_max_base < ggml_q35moe_few_max, "qwen35moe.gdn8 raises the limit");
    return ggml_kperf_on(GGML_KPERF_QWEN35MOE_GDN8) ? ggml_q35moe_few_max : ggml_q35moe_few_max_base;
}

bool ggml_q35moe_gdnpf_enabled() {
    return ggml_kperf_on(GGML_KPERF_QWEN35MOE_GDNPF);
}

bool ggml_qwen35_gdnpf_enabled() {
    return ggml_kperf_on(GGML_KPERF_QWEN35_GDNPF);
}

static bool gdnpf_model_on(const int32_t model) {
    return (model == ggml_gdnpf_model_qwen35moe && ggml_q35moe_gdnpf_enabled()) || (model == ggml_gdnpf_model_qwen35 && ggml_qwen35_gdnpf_enabled());
}

// the shape that the kernel replays: one slot, heads of 128, scalar gate, more than one token, no pending tokens
static bool gdnpf_layout(const ggml_tensor * gdn) {
    if (!gdn || gdn->op != GGML_OP_GATED_DELTA_NET || gdn->type != GGML_TYPE_F32 || ggml_get_op_params_i32(gdn, 0) != 1 || gdn->src[6]) {
        return false;
    }
    const ggml_tensor * q = gdn->src[0];
    const ggml_tensor * v = gdn->src[2];
    const ggml_tensor * g = gdn->src[3];
    return q->ne[0] == head_dim && v->ne[0] == head_dim && g->ne[0] == 1 && v->ne[2] > 1;
}

static void gdnpf_mark(ggml_tensor * gdn, const int32_t model) {
    if (gdnpf_model_on(model) && gdnpf_layout(gdn)) {
        ggml_set_op_params_i32(gdn, ggml_q35moe_gdnpf_slot_mark, model);
    }
}

void ggml_q35moe_gdnpf_mark(ggml_tensor * gdn) {
    gdnpf_mark(gdn, ggml_gdnpf_model_qwen35moe);
}

void ggml_qwen35_gdnpf_mark(ggml_tensor * gdn) {
    gdnpf_mark(gdn, ggml_gdnpf_model_qwen35);
}

int32_t ggml_q35moe_gdnpf_model(const ggml_tensor * gdn) {
    if (!gdnpf_layout(gdn)) {
        return 0;
    }
    const int32_t model = ggml_get_op_params_i32(gdn, ggml_q35moe_gdnpf_slot_mark);
    return gdnpf_model_on(model) ? model : 0;
}

bool ggml_q35moe_is_gdnpf(const ggml_tensor * gdn) {
    return ggml_q35moe_gdnpf_model(gdn) != 0;
}
