#pragma once

// Include after q35moe-fagqa4.cuh: it has the kernel and the launch for 2 or more tokens.
#include "common.cuh"
#include "fattn-common.cuh"

#if defined(GGML_USE_HIP)

// qwen35.fagqa4 takes the attention of qwen35 for 2 to 8 query tokens of each sequence (head size 256, 4 query heads per KV head, K/V rows,
// F16 K and V) on gfx1103: the prompt end and the grammar-forced batches (--grammar-forced-max). One token is qwen35.fagqa, 9 and more qwen35.pfattn.
// mma_f16 says that the op goes to flash_attn_ext_f16 otherwise: <256, 256, 4, 4> for 2 to 4 tokens, <256, 256, 8, 4> for 5 to 8.
// The kernel of qwen35moe.fagqa4 takes its place with 4 query heads per KV head; the result has the same bits.
static bool ggml_cuda_flash_attn_ext_qwen35_fagqa4(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const bool mma_f16) {
    if (!ggml_kperf_on(GGML_KPERF_QWEN35_FAGQA4)) {
        return false;
    }

    constexpr int DKQ    = 256;
    constexpr int DV     = 256;
    constexpr int ncols2 = 4;

    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];
    const ggml_tensor * rows = dst->src[5];

    // An op of this shape is the attention of the model for 2 to 8 tokens: each reason that sends it to the stock kernel goes to the log once.
    const bool   candidate = Q->ne[0] == DKQ && Q->ne[1] >= 2 && Q->ne[1] <= 8 && Q->ne[2] == ncols2*K->ne[2] && !dst->src[4];
    const char * func      = __func__;
    static bool  logged[10] = {false};
    const auto stock = [&](const int reason, const char * why) {
        if (candidate && !logged[reason]) {
            logged[reason] = true;
            GGML_LOG_WARN("%s: qwen35.fagqa4 is not used: %s (tokens = %lld, sequences = %lld, K %s, V %s)\n",
                func, why, (long long) Q->ne[1], (long long) Q->ne[3], ggml_type_name(K->type), ggml_type_name(V->type));
        }
        return false;
    };

    // The op must be one that goes to flash_attn_ext_f16<256, 256, ncols1, 4, false, false, false> with its GQA path.
    const int id = ggml_cuda_get_device();
    const int cc = ggml_cuda_info().devices[id].cc;
    if (cc != GGML_CUDA_CC_OFFSET_AMD + 0x1103) {
        return stock(0, "the device is not gfx1103");
    }
    if (!mask || !rows) {
        return stock(1, "no list of K/V rows (it needs --kv-unified, and LLAMA_KV_ROWS_DISABLE not set)");
    }
    if (!mma_f16 || dst->src[4]) {
        return stock(2, "the op does not go to the WMMA kernel");
    }
    if (Q->type != GGML_TYPE_F32 || mask->type != GGML_TYPE_F16 || K->type != GGML_TYPE_F16 || V->type != GGML_TYPE_F16) {
        return stock(3, "K and V must be F16");
    }
    if (Q->ne[0] != DKQ || K->ne[0] != DKQ || V->ne[0] != DV || Q->ne[1] < 2 || Q->ne[1] > 8 || Q->ne[2] != ncols2*K->ne[2] || V->ne[2] != K->ne[2]) {
        return stock(4, "the shape of K or V");
    }
    if (rows->ne[0] <= 0 || rows->ne[0] % FATTN_KQ_STRIDE != 0 || rows->ne[1] != Q->ne[3] || mask->ne[0] != rows->ne[0] || mask->ne[1] < Q->ne[1] || mask->ne[2] != 1) {
        return stock(5, "the shape of the row list or of the mask");
    }
    if (ggml_get_op_params_f32(dst, 1) != 0.0f || ggml_get_op_params_f32(dst, 2) != 0.0f) {
        return stock(6, "max_bias or logit_softcap is set");
    }
    // The kernel loads 16 bytes at a time; the strides are the ones that keep the GQA path of the stock dispatch.
    if (!ggml_cuda_is_aligned(Q, 16) || !ggml_cuda_is_aligned(K, 16) || !ggml_cuda_is_aligned(V, 16) || !ggml_cuda_is_aligned(mask, 16) ||
            !ggml_cuda_is_aligned(rows, 16)) {
        return stock(7, "a tensor is not aligned to 16 bytes");
    }
    bool strides_ok = K->nb[0] == ggml_type_size(K->type) && V->nb[0] == ggml_type_size(V->type);
    for (const ggml_tensor * t : { Q, K, V, mask }) {
        for (int i = 1; i < GGML_MAX_DIMS; ++i) {
            strides_ok = strides_ok && t->nb[i] % 16 == 0;
        }
    }
    if (!strides_ok) {
        return stock(8, "the strides of Q, K, V or the mask");
    }

    // The config of that kernel that q35moe_fagqa4_wmma_tile is made for.
    const int ncols1    = Q->ne[1] <= 4 ? 4 : 8;
    const int ncols     = ncols1*ncols2;
    const int warp_size = ggml_cuda_info().devices[id].warp_size;
    const int nwarps    = ggml_cuda_fattn_mma_get_nthreads(DKQ, DV, ncols, cc) / warp_size;
    if (warp_size != WARP_SIZE || nwarps != (ncols == 16 ? 2 : 8) || ggml_cuda_fattn_mma_get_nbatch_fa(DKQ, DV, ncols, cc) != 2*ncols ||
            !ggml_cuda_fattn_mma_get_Q_in_reg(DKQ, DV, ncols, cc) || ggml_cuda_fattn_mma_get_nstages(DKQ, DV, ncols1, ncols2, cc) > 1 ||
            ggml_cuda_fattn_mma_get_swizzled(DKQ, DV, ncols, cc)) {
        return stock(9, "the configuration of the WMMA kernel");
    }

    if (ggml_kperf_trace(GGML_KPERF_QWEN35_FAGQA4)) {
        GGML_LOG_INFO("QWEN35_FAGQA4_HIT kv=%lld tokens=%lld sequences=%lld\n", (long long) rows->ne[0], (long long) Q->ne[1], (long long) Q->ne[3]);
    }
    if (ncols1 == 4) {
        ggml_cuda_flash_attn_ext_q35moe_fagqa4_launch<4, ncols2>(ctx, dst, false, "qwen35.fagqa4", false);
    } else {
        ggml_cuda_flash_attn_ext_q35moe_fagqa4_launch<8, ncols2>(ctx, dst, false, "qwen35.fagqa4", false);
    }

    return true;
}

#endif // defined(GGML_USE_HIP)
