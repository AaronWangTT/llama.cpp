#pragma once

// Include from mmq.cu after mmq.cuh and q35moe-exptail.cuh.

// qwen35moe.qshare: MMQ products of qwen35moe that read the same input share one Q8_1 copy of it, and the gate and up products
// of the routed experts share their column lists. In a prompt graph: the joint projection and its gate, q / k / v of an attention
// block, up and gate of the shared expert, up and gate of the routed experts.
// The first product quantizes into buffers of the backend context (ggml_cuda_qshare in common.cuh). The next product of the same
// graph run with the same src1 (tensor, data, shape, strides) and block layout, and for the experts the same ids and tile width,
// skips its quantization (and mm_ids_helper) and reads these buffers. The product kernels and the bytes they read do not change.
// The graph loop drops the kept data when a node may have written into the memory of the kept src1 or ids: any node that is not
// a plain product and has that memory as its output or as a source (ggml_cuda_qshare_written in ggml-cuda.cu).
// qwen35.qshare: the same for the dense products of qwen35 (2560 values per token, Q4_K / Q5_K): the joint projection and its gate,
// q / k / v of an attention block (v when it is Q4_K), up and gate of the feed-forward. Other weights (the Q6_K v, the Q8_0 alpha and
// beta of fallback MMQ) quantize their own input.

static bool q35moe_qshare_enabled() {
    return ggml_kperf_on(GGML_KPERF_QWEN35MOE_QSHARE);
}

// the dense weights that read the input of a block: [2048, n_out] Q8_0 of qwen35moe, [2560, n_out] Q4_K / Q5_K of qwen35
static bool q35moe_qshare_weight(const ggml_tensor * w) {
    static const char * const suffixes_moe[] = {
        ".attn_qkv.weight", ".attn_gate.weight", ".attn_qkv_gate.weight", ".ssm_beta_alpha.weight",
        ".attn_q.weight", ".attn_k.weight", ".attn_v.weight", ".ffn_up_shexp.weight", ".ffn_gate_shexp.weight",
    };
    static const char * const suffixes_qwen35[] = {
        ".attn_qkv.weight", ".attn_gate.weight", ".attn_q.weight", ".attn_k.weight", ".attn_v.weight", ".ffn_up.weight", ".ffn_gate.weight",
    };
    if (w->view_src || !ggml_is_contiguous(w) || w->ne[2] != 1 || w->ne[3] != 1) {
        return false;
    }
    const bool moe    = w->type == GGML_TYPE_Q8_0 && w->ne[0] == 2048 && q35moe_qshare_enabled();
    const bool qwen35 = (w->type == GGML_TYPE_Q4_K || w->type == GGML_TYPE_Q5_K) && w->ne[0] == 2560 && ggml_kperf_on(GGML_KPERF_QWEN35_QSHARE);
    if (!moe && !qwen35) {
        return false;
    }
    const size_t n = strlen(w->name);
    const char * const * suffixes = moe ? suffixes_moe : suffixes_qwen35;
    const size_t n_suffixes = moe ? (sizeof(suffixes_moe) / sizeof(suffixes_moe[0])) : (sizeof(suffixes_qwen35) / sizeof(suffixes_qwen35[0]));
    for (size_t i = 0; i < n_suffixes; ++i) {
        const char * suffix = suffixes[i];
        const size_t m = strlen(suffix);
        if (n >= m && strcmp(w->name + n - m, suffix) == 0) {
            return true;
        }
    }
    return false;
}

// True if the product is the node that the graph loop computes and src1 has the form of a block input.
// A product inside a fused op or on a slice of a tensor is not that node.
static bool q35moe_qshare_node(const ggml_backend_cuda_context & ctx, const ggml_tensor * src1, const ggml_tensor * dst, const int cc) {
    if (!q35moe_qshare_enabled() && !ggml_kperf_on(GGML_KPERF_QWEN35_QSHARE)) {
        return false;
    }
    if (cc != GGML_CUDA_CC_OFFSET_AMD + 0x1103) {
        static bool logged = false;
        if (!logged) {
            logged = true;
            GGML_LOG_WARN("%s: qwen35moe.qshare is not used: the device is not gfx1103\n", __func__);
        }
        return false;
    }
    if (ctx.qshare.node != dst || ctx.curr_stream_no != 0 || dst->src[1] != src1) {
        return false;
    }
    return src1->type == GGML_TYPE_F32 && src1->data != nullptr && ggml_is_contiguous(src1) && (src1->ne[0] == 2048 || src1->ne[0] == 2560) &&
        src1->ne[3] == 1;
}

// the last condition of a product that passed all others
static bool q35moe_qshare_not_captured(const ggml_backend_cuda_context & ctx) {
    if (ctx.qshare.captured) {
        static bool logged = false;
        if (!logged) {
            logged = true;
            GGML_LOG_WARN("%s: qwen35moe.qshare is not used in a graph that runs as a captured graph\n", __func__);
        }
        return false;
    }
    return true;
}

// a dense product of the architecture on the plain MMQ path
// fallback (nrows % 128 != 0, e.g. qwen4exp ssm_beta_alpha [2048, 64]) uses the identical quantize_mmq_q8_1 D4 layout.
static bool q35moe_qshare_dense_wanted(const ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1,
        const ggml_tensor * dst, const int cc, const bool fallback, const ggml_prec prec_src1, const bool has_fusion) {
    GGML_UNUSED(fallback);
    if (!q35moe_qshare_node(ctx, src1, dst, cc) || has_fusion || prec_src1 != GGML_PREC_Q8) {
        return false;
    }
    if (dst->op != GGML_OP_MUL_MAT || dst->src[0] != src0 || !q35moe_qshare_weight(src0) || src1->ne[2] != 1) {
        return false;
    }
    return q35moe_qshare_not_captured(ctx);
}

// gate and up of the routed experts (one activation per token) on the kernel of q35moe-exptail.cuh, which fixes the tile width
static bool q35moe_qshare_experts_wanted(const ggml_backend_cuda_context & ctx, const ggml_tensor * src1, const ggml_tensor * ids,
        const ggml_tensor * dst, const int cc, const bool exptail, const bool dedup_bcast) {
    if (!dedup_bcast || !q35moe_qshare_enabled() || !q35moe_qshare_node(ctx, src1, dst, cc)) {
        return false;
    }
    if (!exptail) {
        static bool logged = false;
        if (!logged && !q35moe_exptail_enabled()) {
            logged = true;
            GGML_LOG_WARN("%s: qwen35moe.qshare is not used for the routed experts: it needs qwen35moe.exptail\n", __func__);
        }
        return false;
    }
    return ids->data != nullptr && q35moe_qshare_not_captured(ctx);
}

// A larger buffer replaces the old one once the kernels that read it are done.
static void q35moe_qshare_reserve(ggml_cuda_qshare::buffer & b, const size_t size, cudaStream_t stream) {
    if (b.size >= size) {
        return;
    }
    if (b.ptr != nullptr) {
        CUDA_CHECK(cudaStreamSynchronize(stream));
        CUDA_CHECK(cudaFree(b.ptr));
        b.ptr  = nullptr;
        b.size = 0;
    }
    // room for the padding of any tile width, so that a product with another padding still fits
    const size_t size_alloc = GGML_PAD(size + 128*sizeof(block_q8_1_mmq), 4096);
    CUDA_CHECK(cudaMalloc(&b.ptr, size_alloc));
    b.size = size_alloc;
}

// True if the kept data was made from the same input: the product reads it. Otherwise the product becomes the one that makes the
// kept data: the buffers get the sizes it needs and the caller fills them. ids, n_experts, tile_width and the list sizes: routed experts only.
static bool q35moe_qshare_take(ggml_backend_cuda_context & ctx, const ggml_tensor * src1, const ggml_tensor * ids,
        const int ds_layout, const int64_t ne10_padded, const int64_t n_experts, const int tile_width,
        const size_t nbytes_q8, const size_t nbytes_ids_src1, const size_t nbytes_ids_dst, const size_t nbytes_tile_spec, cudaStream_t stream) {
    ggml_cuda_qshare & qs = ctx.qshare;

    bool same = qs.valid && qs.src1 == src1 && qs.src1_lo == (const char *) src1->data && qs.ds_layout == ds_layout &&
        qs.ne10_padded == ne10_padded && qs.ids == ids && qs.q8.size >= nbytes_q8;
    for (int i = 0; same && i < GGML_MAX_DIMS; ++i) {
        same = qs.src1_ne[i] == src1->ne[i] && qs.src1_nb[i] == src1->nb[i];
    }
    if (same && ids != nullptr) {
        same = qs.ids_lo == (const char *) ids->data && qs.ids_ne[0] == ids->ne[0] && qs.ids_ne[1] == ids->ne[1] && qs.ids_nb1 == ids->nb[1] &&
            qs.n_experts == n_experts && qs.tile_width == tile_width &&
            qs.ids_src1.size >= nbytes_ids_src1 && qs.ids_dst.size >= nbytes_ids_dst && qs.tile_spec.size >= nbytes_tile_spec;
    }
    if (same) {
        static bool logged = false;
        if (!logged) {
            logged = true;
            GGML_LOG_INFO("%s: qwen35moe.qshare is used: a product takes the Q8_1 input of the product before it\n", __func__);
        }
        qs.n_taken++;
        qs.n_taken_graph++;
        return true;
    }

    qs.valid    = false;
    qs.q8_empty = false;
    q35moe_qshare_reserve(qs.q8, nbytes_q8, stream);
    if (ids != nullptr) {
        q35moe_qshare_reserve(qs.ids_src1,  nbytes_ids_src1,  stream);
        q35moe_qshare_reserve(qs.ids_dst,   nbytes_ids_dst,   stream);
        q35moe_qshare_reserve(qs.tile_spec, nbytes_tile_spec, stream);
    }

    qs.src1    = src1;
    qs.src1_lo = (const char *) src1->data;
    qs.src1_hi = qs.src1_lo + ggml_nbytes(src1);
    for (int i = 0; i < GGML_MAX_DIMS; ++i) {
        qs.src1_ne[i] = src1->ne[i];
        qs.src1_nb[i] = src1->nb[i];
    }
    qs.ds_layout   = ds_layout;
    qs.ne10_padded = ne10_padded;
    qs.ids         = ids;
    if (ids != nullptr) {
        qs.ids_lo     = (const char *) ids->data;
        qs.ids_hi     = qs.ids_lo + ggml_nbytes(ids);
        qs.ids_ne[0]  = ids->ne[0];
        qs.ids_ne[1]  = ids->ne[1];
        qs.ids_nb1    = ids->nb[1];
        qs.n_experts  = n_experts;
        qs.tile_width = tile_width;
    }
    qs.valid = true;
    qs.n_kept++;
    qs.n_kept_graph++;
    return false;
}

// qwen35moe.idshare: the down product of the routed experts (one activation per used expert, no dedup) on exptail takes the column lists
// that gate and up made for the same ids, tile width and expert count, while they are kept (the graph loop drops them when a node may
// have written into the ids). mm_ids_helper of down would make the same ids_dst and tile specs; its ids_src1 is it*sis1 + iex % ne11,
// which is ids_dst = it*n_expert_used + iex when ne11 = sis1 = n_expert_used. The caller then reads ids_dst as ids_src1.
static bool q35moe_idshare_take(ggml_backend_cuda_context & ctx, const ggml_tensor * src1, const ggml_tensor * ids, const ggml_tensor * dst,
        const int cc, const bool exptail, const bool dedup_bcast, const int64_t n_experts, const int tile_width, const int64_t ne11,
        const int64_t sis1, const size_t nbytes_ids_dst, const size_t nbytes_tile_spec) {
    if (!ggml_kperf_on(GGML_KPERF_QWEN35MOE_IDSHARE) || !exptail || dedup_bcast || cc != GGML_CUDA_CC_OFFSET_AMD + 0x1103) {
        return false;
    }
    const ggml_cuda_qshare & qs = ctx.qshare;
    if (!qs.valid || qs.captured || qs.node != dst || ctx.curr_stream_no != 0 || dst->op != GGML_OP_MUL_MAT_ID ||
            dst->src[1] != src1 || dst->src[2] != ids || ids->data == nullptr) {
        return false;
    }
    if (ne11 != ids->ne[0] || sis1 != ids->ne[0]) {
        return false;
    }
    const bool same = qs.ids == ids && qs.ids_lo == (const char *) ids->data && qs.ids_ne[0] == ids->ne[0] && qs.ids_ne[1] == ids->ne[1] &&
        qs.ids_nb1 == ids->nb[1] && qs.n_experts == n_experts && qs.tile_width == tile_width &&
        qs.ids_dst.size >= nbytes_ids_dst && qs.tile_spec.size >= nbytes_tile_spec;
    if (!same) {
        return false;
    }
    static bool logged = false;
    if (!logged) {
        logged = true;
        GGML_LOG_INFO("%s: qwen35moe.idshare is used: the down product takes the column lists of gate and up\n", __func__);
    }
    ctx.qshare.n_lists_taken++;
    ctx.qshare.n_lists_taken_graph++;
    return true;
}

// qwen35moe.pfq8 (q35moe-pfq8.cuh): true if a dense Q8_0 product on the plain MMQ path takes the kept Q8_1 copy: it is the copy of its src1,
// as a producer node writes it for the product after it. node: the node that the graph loop computes.
// fallback (nrows % 128 != 0, e.g. qwen4exp hc_*_down_inject [8192, 260] and ssm_beta_alpha [2048, 64]) uses the identical D4 Q8_1 layout.
static bool q35moe_pfq8_takes(const ggml_backend_cuda_context & ctx, const ggml_tensor * node, const ggml_tensor * src0, const ggml_tensor * src1,
        const ggml_tensor * dst, const int cc, const bool fallback, const ggml_prec prec_src1, const bool has_fusion, const int64_t ne10_padded,
        const size_t nbytes_q8) {
    GGML_UNUSED(fallback);
    const ggml_cuda_qshare & qs = ctx.qshare;
    if (!qs.valid || qs.n_made_graph == 0 || qs.captured || qs.src1 != src1 || !ggml_kperf_on(GGML_KPERF_QWEN35MOE_PFQ8) ||
            cc != GGML_CUDA_CC_OFFSET_AMD + 0x1103 || node != dst || ctx.curr_stream_no != 0 || has_fusion || prec_src1 != GGML_PREC_Q8) {
        return false;
    }
    if (dst->op != GGML_OP_MUL_MAT || dst->src[0] != src0 || dst->src[1] != src1 || src0->type != GGML_TYPE_Q8_0 ||
            mmq_get_q8_1_ds_layout(src0->type) != MMQ_Q8_1_DS_LAYOUT_D4) {
        return false;
    }
    bool same = qs.src1_lo == (const char *) src1->data && qs.ds_layout == MMQ_Q8_1_DS_LAYOUT_D4 && qs.ne10_padded == ne10_padded &&
        qs.ids == nullptr && qs.q8.size >= nbytes_q8;
    for (int i = 0; same && i < GGML_MAX_DIMS; ++i) {
        same = qs.src1_ne[i] == src1->ne[i] && qs.src1_nb[i] == src1->nb[i];
    }
    return same;
}

// The product takes the kept copy and is counted. It keeps nothing.
static bool q35moe_pfq8_take(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst,
        const int cc, const bool fallback, const ggml_prec prec_src1, const bool has_fusion, const int64_t ne10_padded, const size_t nbytes_q8) {
    if (!q35moe_pfq8_takes(ctx, ctx.qshare.node, src0, src1, dst, cc, fallback, prec_src1, has_fusion, ne10_padded, nbytes_q8)) {
        return false;
    }
    ctx.qshare.n_pf_taken++;
    ctx.qshare.n_pf_taken_graph++;
    return true;
}
