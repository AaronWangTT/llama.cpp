#include "qwen4-qsa-tok-op.cuh"

#if defined(GGML_USE_HIP) && defined(GGML_HIP_GFX1103_FAST)
#include "ggml-qwen4-qsa.h"
#include "qwen4-qsa-tok.cuh"
#include "qwen4-qsa-tok-body.cuh"
#include "qwen4-qsa-tok-d0.cuh"
#include "qwen4-qsa-tok-fs.cuh"
#include "qwen4-qsa-tok-fy.cuh"
#include "qwen4-qsa-tok-op.h"
#include "qwen4-qsa-ws.cuh"

static_assert(QWEN4_QSA_TOK_WS_N_CNT == QWEN4_QSA_TOK_CNT_N, "the workspace holds every counter of the builders");
static_assert(QWEN4_QSA_TOK_WS_ALIGN == (int64_t) QWEN4_QSA_WS_ALIGN, "the parts of the workspace keep the alignment of the workspace tail");

// the list checks of one call: every list counts as inspected and a token with a non-zero list-fault word as a fault, in
// the score-check kind qsa_tok_list of the context (a fault fails the decode call that computed it); the builder's counters of the call
// (SCORED, cnt not null) go to the information counters. Any grid; all threads of a warp reach ggml_cuda_score_check_add.
static __global__ void qwen4_qsa_tok_list_check(const int32_t * __restrict__ fault, const int64_t n_tok, const int32_t * __restrict__ cnt,
        unsigned long long * __restrict__ kind, unsigned long long * __restrict__ info) {
    int n_seen = 0;
    int n_bad  = 0;
    for (int64_t t = (int64_t) blockIdx.x*blockDim.x + threadIdx.x; t < n_tok; t += (int64_t) gridDim.x*blockDim.x) {
        ++n_seen;
        n_bad += fault[t] != 0;
    }
    ggml_cuda_score_check_add(kind, n_seen, n_bad);
    if (cnt != nullptr && blockIdx.x == 0 && threadIdx.x == 0) {
        // the builder adds counts >= 0 to counters it starts at 0 (int32 per call)
        atomicAdd(&info[GGML_CUDA_QSA_TOK_INFO_CHECKED], (unsigned long long) n_tok);
        atomicAdd(&info[GGML_CUDA_QSA_TOK_INFO_DUP],     (unsigned long long) max(cnt[QWEN4_QSA_TOK_CNT_DUP], 0));
        atomicAdd(&info[GGML_CUDA_QSA_TOK_INFO_OVERLAP], (unsigned long long) max(cnt[QWEN4_QSA_TOK_CNT_OVERLAP], 0));
        atomicAdd(&info[GGML_CUDA_QSA_TOK_INFO_NONRISE], (unsigned long long) max(cnt[QWEN4_QSA_TOK_CNT_NONRISE], 0));
    }
}

bool qwen4_qsa_tok_supported(const int device, const ggml_tensor * dst) {
    // the entry qwen4.qsa_tok is the U25 switch of the graph (test flag only), not read here
    if (!ggml_qwen4_is_qsa_tok(dst)) {
        return false;
    }
    const auto & info = ggml_cuda_info().devices[device];
    if (info.warp_size != 32 || info.cc != GGML_CUDA_CC_OFFSET_AMD + 0x1103) {
        return false;
    }
    qwen4_qsa_tok_op_plan plan;
    return qwen4_qsa_tok_op_refusal(dst, plan) == nullptr;
}

size_t qwen4_qsa_tok_ws_size(const int device, const ggml_tensor * dst) {
    // the launch runs on gfx1103 only (qwen4_qsa_tok_supported): no workspace on other devices
    const auto & info = ggml_cuda_info().devices[device];
    if (info.warp_size != 32 || info.cc != GGML_CUDA_CC_OFFSET_AMD + 0x1103) {
        return 0;
    }
    return (size_t) qwen4_qsa_tok_op_ws_bytes(dst);
}

void qwen4_qsa_tok_launch(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    qwen4_qsa_tok_op_plan p;
    const char * why = qwen4_qsa_tok_op_refusal(dst, p);
    if (why != nullptr) {
        GGML_ABORT("%s: qwen4.qsa_tok refused at the launch: %s", dst->name, why);
    }
    const ggml_tensor * q          = dst->src[0];
    const ggml_tensor * k          = dst->src[1];
    const ggml_tensor * v          = dst->src[2];
    const ggml_tensor * pool_range = dst->src[3];
    const ggml_tensor * pool_idxs  = dst->src[4];
    const ggml_tensor * tail_idxs  = dst->src[5];
    const ggml_tensor * top_k      = dst->src[6];

    // the output may not share a byte with an input (the inputs may share theirs); k and v span the bytes of their n_kv cells
    {
        const ggml_tensor * par[] = { q, k, v, pool_range, pool_idxs, tail_idxs, top_k, dst };
        constexpr int n_par = sizeof(par)/sizeof(par[0]);
        qwen4_qsa_tok_span sp[n_par];
        for (int i = 0; i < n_par; ++i) {
            sp[i] = par[i] ? qwen4_qsa_tok_span{ (uintptr_t) par[i]->data, ggml_nbytes(par[i]) } : qwen4_qsa_tok_span{ 0, 0 };
        }
        if (qwen4_qsa_tok_overlap(sp, n_par, n_par - 1) >= 0) {
            GGML_ABORT("%s: qwen4.qsa_tok: the output overlaps an input", dst->name);
        }
    }

    cudaStream_t stream = ctx.stream();
    // the workspace behind the output (the size of qwen4_qsa_tok_ws_size: the same plan), else from the pool; the parts at the offsets
    // of the plan
    ggml_cuda_pool_alloc<uint8_t> ws_pool(ctx.pool());
    uint8_t * ws = qwen4_qsa_ws_tail(dst, ggml_qwen4_qsa_tok_slot_ws, (size_t) p.ws.size);
    if (ws == nullptr) {
        ws = ws_pool.alloc((size_t) p.ws.size);
    }
    int32_t * rows  = (int32_t *) (ws + p.ws.rows);
    int32_t * n_t   = (int32_t *) (ws + p.ws.n_t);
    int32_t * fault = (int32_t *) (ws + p.ws.fault);
    int32_t * cnt   = (int32_t *) (ws + p.ws.cnt);
    uint8_t * fws   = ws + p.ws.form;
    const int64_t fws_bytes = p.ws.size - p.ws.form;

    if (p.mode == GGML_QWEN4_QSA_TOK_SCORED) {
        // the builder adds to its counters
        CUDA_CHECK(cudaMemsetAsync(cnt, 0, QWEN4_QSA_TOK_WS_N_CNT*sizeof(int32_t), stream));
        why = qwen4_qsa_tok_build(p.builder, p.list, true, (const int32_t *) top_k->data, (const int32_t *) pool_range->data,
            (const int32_t *) pool_idxs->data, (const int32_t *) tail_idxs->data, rows, n_t, fault, nullptr, nullptr, cnt, stream);
    } else {
        why = qwen4_qsa_tok_dz_build(p.list, (const int32_t *) pool_range->data, (const int32_t *) pool_idxs->data,
            (const int32_t *) tail_idxs->data, rows, n_t, fault, stream);
    }
    if (why != nullptr) {
        GGML_ABORT("%s: qwen4.qsa_tok: the own lists were not built: %s", dst->name, why);
    }
    if (p.list.n_tok > 0) {
        // on the stream of the call, before the form: the score checks read the counters after the call's synchronization
        constexpr int block = 256;
        const int grid = (int) std::min<int64_t>((p.list.n_tok + block - 1)/block, GGML_CUDA_SCORE_CHECK_SLOTS);
        qwen4_qsa_tok_list_check<<<grid, block, 0, stream>>>(fault, p.list.n_tok, p.mode == GGML_QWEN4_QSA_TOK_SCORED ? cnt : nullptr,
            ctx.score_check_kind(GGML_CUDA_SCORE_CHECK_QSA_TOK_LIST), ctx.qsa_tok_info);
        CUDA_CHECK(cudaGetLastError());
    }

    const float   * qd = (const float *) q->data;
    const uint8_t * kd = (const uint8_t *) k->data;
    const uint8_t * vd = (const uint8_t *) v->data;
    float         * od = (float *) dst->data;
    // the launcher of the form takes its local id: the one table of qwen4-qsa-tok-ws.h, never a cast
    const qwen4_qsa_tok_form_local fl = QWEN4_QSA_TOK_FORM_LOCAL[p.form];
    switch (fl.family) {
        case QWEN4_QSA_TOK_FAMILY_FS:
            why = qwen4_qsa_tok_fs(p.form, p.f, qd, kd, vd, rows, n_t, od, p.scale, stream);
            break;
        case QWEN4_QSA_TOK_FAMILY_Y:
            why = qwen4_qsa_tok_fy(fl.local, p.f, qd, kd, vd, rows, n_t, (float *) fws, od, p.scale, stream, nullptr);
            break;
        case QWEN4_QSA_TOK_FAMILY_BODY:
            why = qwen4_qsa_tok_body((qwen4_qsa_tok_body_form) fl.local, p.f, qd, kd, vd, rows, n_t, od, p.scale, stream);
            break;
        case QWEN4_QSA_TOK_FAMILY_GF:
            why = qwen4_qsa_tok_gf4n(p.f, qd, kd, vd, rows, n_t, od, fws, (size_t) fws_bytes, p.scale, stream);
            break;
        default:
            why = "a form of no launcher family";
            break;
    }
    if (why != nullptr) {
        GGML_ABORT("%s: qwen4.qsa_tok: form %d was not launched: %s", dst->name, int(p.form), why);
    }
}
#endif // defined(GGML_USE_HIP) && defined(GGML_HIP_GFX1103_FAST)
