#include "common.cuh"
#include "mmq.cuh"
#include "quantize.cuh"
#include "mmid.cuh"

#include <cstdint>

static void ggml_cuda_mul_mat_q_switch_type(ggml_backend_cuda_context & ctx, const mmq_args & args, cudaStream_t stream, const ggml_prec prec_src1) {
    switch (args.type_x) {
        case GGML_TYPE_Q1_0:
            mul_mat_q_case<GGML_TYPE_Q1_0, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_Q2_0:
            mul_mat_q_case<GGML_TYPE_Q2_0, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_Q4_0:
            mul_mat_q_case<GGML_TYPE_Q4_0, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_Q4_1:
            mul_mat_q_case<GGML_TYPE_Q4_1, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_Q5_0:
            mul_mat_q_case<GGML_TYPE_Q5_0, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_Q5_1:
            mul_mat_q_case<GGML_TYPE_Q5_1, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_Q8_0:
            mul_mat_q_case<GGML_TYPE_Q8_0, GGML_PREC_Q8>(ctx, args, stream);
            break;
// -----------------------------------------------------------------------
        case GGML_TYPE_Q2_K:
            mul_mat_q_case<GGML_TYPE_Q2_K, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_Q3_K:
            mul_mat_q_case<GGML_TYPE_Q3_K, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_Q4_K:
            mul_mat_q_case<GGML_TYPE_Q4_K, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_Q5_K:
            mul_mat_q_case<GGML_TYPE_Q5_K, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_Q6_K:
            mul_mat_q_case<GGML_TYPE_Q6_K, GGML_PREC_Q8>(ctx, args, stream);
            break;
// -----------------------------------------------------------------------
        case GGML_TYPE_IQ1_S:
            mul_mat_q_case<GGML_TYPE_IQ1_S, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ2_XXS:
            mul_mat_q_case<GGML_TYPE_IQ2_XXS, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ2_XS:
            mul_mat_q_case<GGML_TYPE_IQ2_XS, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ2_S:
            mul_mat_q_case<GGML_TYPE_IQ2_S, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ3_XXS:
            mul_mat_q_case<GGML_TYPE_IQ3_XXS, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ3_S:
            mul_mat_q_case<GGML_TYPE_IQ3_S, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ4_XS:
            mul_mat_q_case<GGML_TYPE_IQ4_XS, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ4_NL:
            mul_mat_q_case<GGML_TYPE_IQ4_NL, GGML_PREC_Q8>(ctx, args, stream);
            break;
// -----------------------------------------------------------------------
        case GGML_TYPE_MXFP4:
            // src1 at Q4 uses the native FP4 instructions, which are Blackwell-only
            if (prec_src1 == GGML_PREC_Q4) {
                mul_mat_q_case<GGML_TYPE_MXFP4, GGML_PREC_Q4>(ctx, args, stream);
                break;
            }
            mul_mat_q_case<GGML_TYPE_MXFP4, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_NVFP4:
            if (prec_src1 == GGML_PREC_Q4) {
                mul_mat_q_case<GGML_TYPE_NVFP4, GGML_PREC_Q4>(ctx, args, stream);
                break;
            }
            mul_mat_q_case<GGML_TYPE_NVFP4, GGML_PREC_Q8>(ctx, args, stream);
            break;
        default:
            GGML_ABORT("fatal error");
    }
}

// overrides the src1 precision requested by the graph, "auto" keeps the requested one
static ggml_prec ggml_cuda_mmq_get_prec_env() {
    const char * env_c = getenv("GGML_CUDA_MMQ_PREC");
    if (env_c == nullptr) {
        return GGML_PREC_UNDEFINED;
    }
    std::string env_cpp = env_c;
    for (char & c : env_cpp) {
        c = std::tolower(c);
    }
    if (env_cpp == "q4") {
        return GGML_PREC_Q4;
    }
    if (env_cpp == "q8") {
        return GGML_PREC_Q8;
    }
    if (env_cpp != "auto") {
        GGML_LOG_WARN("%s: Unknown value for GGML_CUDA_MMQ_PREC: '%s'. Available: 'q4', 'q8', 'auto'.\n", __func__, env_cpp.c_str());
    }
    return GGML_PREC_UNDEFINED;
}

// src1 is quantized to Q8_1 unless the FP4 types can use 4-bit activations, in which case they
// default to the native W4A4 instructions on Blackwell.
static ggml_prec ggml_cuda_mmq_get_prec_src1(const ggml_type type, const ggml_prec prec_requested, const int cc) {
    static const ggml_prec prec_env = ggml_cuda_mmq_get_prec_env();

    ggml_prec prec = prec_env;
    if (prec == GGML_PREC_UNDEFINED) {
        prec = prec_requested;
    }

    // Q4 only for the FP4 types on Blackwell
    GGML_ASSERT(prec == GGML_PREC_UNDEFINED || prec == GGML_PREC_Q8 || prec == GGML_PREC_Q4);
    const bool can_use_q4 = (type == GGML_TYPE_NVFP4 || type == GGML_TYPE_MXFP4) && blackwell_mma_available(cc);
    if (prec == GGML_PREC_Q8 || !can_use_q4) {
        return GGML_PREC_Q8;
    }
    return GGML_PREC_Q4;
}

// Tile width in ne11 (dense) / ne12 (MoE) direction with the fewest tiles that fits into shared memory, 0 if there is none.
static int ggml_cuda_mmq_get_J_best(
        const ggml_type type, const int64_t ncols, const bool fallback, const int cc, const size_t smpbo, const ggml_prec prec_src1,
        int * nthreads_best = nullptr) {
    int J_best        = 0;
    int ntiles_J_best = INT_MAX;

    for (int J = 8; J <= 128 && ntiles_J_best > 1; J += 8) {
        const ggml_cuda_mmq_config config = ggml_cuda_mmq_get_config(type, J, fallback, cc, prec_src1);
        if (config.type == GGML_TYPE_COUNT) {
            continue;
        }

        if (mmq_get_nbytes_shared(config, cc) > smpbo) {
            continue;
        }

        const int ntiles_x = (ncols + config.J - 1) / config.J;

        if (ntiles_x < ntiles_J_best) {
            J_best = J;
            if (nthreads_best) {
                *nthreads_best = config.nthreads;
            }
            ntiles_J_best = ntiles_x;
        }
    }
    return J_best;
}

// What ggml_cuda_mul_mat_q() does with a product before it takes buffers: the row fallback, the precision and the block layout of the
// copy of src1, the tile width. prec_requested: the src1 precision of the product node, or the one of a fusion.
struct ggml_cuda_mmq_plan {
    bool      fallback;
    ggml_prec prec_src1;
    size_t    y_block_size;
    size_t    y_values_per_block;
    int       J;        // 0: no tile width fits into shared memory
    int       nthreads;
};

static ggml_cuda_mmq_plan ggml_cuda_mmq_get_plan(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids,
        const ggml_prec prec_requested, const int cc, const size_t smpbo) {
    ggml_cuda_mmq_plan plan;
    plan.fallback  = ggml_cuda_mmq_needs_fallback(src0->ne[1]);
    plan.prec_src1 = ggml_cuda_mmq_get_prec_src1(src0->type, prec_requested, cc);

    const bool use_native_fp4 = plan.prec_src1 == GGML_PREC_Q4;
    plan.y_block_size       = use_native_fp4 ? sizeof(block_fp4_mmq) : sizeof(block_q8_1_mmq);
    plan.y_values_per_block = use_native_fp4 ? QK_FP4_MMQ            : QK8_1_MMQ;

    int64_t ncols_opt = src1->ne[1];
    if (ids) {
        const int64_t n_expert_used = ids->ne[0];
        const int64_t ne02          = src0->ne[2];
        const int64_t ne12          = src1->ne[2];

        // Each expert only sees ne12*n_expert_used/ne02 tokens on average.
        ncols_opt = (ne12*n_expert_used + ne02 - 1) / ne02;

#if defined(GGML_USE_HIP)
        // hip.moe_ncols32: on gfx1103 the MoE tile width is chosen for 32 columns. The tiling does not change the K order of a value.
        if (cc == GGML_CUDA_CC_OFFSET_AMD + 0x1103 && ggml_kperf_on(GGML_KPERF_HIP_MOE_NCOLS32)) {
            ncols_opt = 32;
        }
#endif // defined(GGML_USE_HIP)
    }

    plan.nthreads = 0;
    plan.J        = ggml_cuda_mmq_get_J_best(src0->type, ncols_opt, plan.fallback, cc, smpbo, plan.prec_src1, &plan.nthreads);
    return plan;
}

// A tile of size J can read in at most J - 1 extra columns.
// For simplicity, round up the padding of a full tile to a multiple of the number of bytes that nthreads can load in parallel.
static size_t ggml_cuda_mmq_get_src1_padding(const int J, const int nthreads) {
    const size_t src1_load_chunk_size = nthreads * sizeof(int);
    return ((J * sizeof(block_q8_1_mmq) + src1_load_chunk_size - 1) / src1_load_chunk_size) * src1_load_chunk_size;
}

// bytes of the copy of src1 that a dense product reads, with the padding
static size_t ggml_cuda_mmq_get_nbytes_src1_dense(const ggml_cuda_mmq_plan & plan, const ggml_tensor * src1, const size_t src1_padding) {
    const int64_t ne10_padded = GGML_PAD(src1->ne[0], MATRIX_ROW_PADDING);
    return src1->ne[3]*src1->ne[2] * src1->ne[1]*ne10_padded * plan.y_block_size/plan.y_values_per_block + src1_padding;
}

#if defined(GGML_USE_HIP) && defined(GGML_HIP_GFX1103_FAST)
#include "mmvq.cuh"
#include "unary.cuh"
#include "qwen4-q6.cuh"
#include "q35moe-exptail.cuh"
#include "q35moe-qshare.cuh"
#include "ggml-qwen4-prefill.h"

namespace qwen4_q8 {
void unpack(const ggml_tensor * w, void * dst, cudaStream_t stream);

// Dispatch the ordinary tiled product with a resident reader. In particular, do not pad short prompts to J = 128.
template <int J, bool fallback>
static void launch_tile(const mmq_args & a, cudaStream_t stream) {
    constexpr auto cfg = ggml_cuda_mmq_get_config_rdna3(GGML_TYPE_Q8_0, J, fallback);
    static_assert(cfg.type == GGML_TYPE_Q8_0 && !cfg.stream_k && cfg.K_vram == 256, "dense Q8 tile");
    const dim3 grid(a.ntj, (a.nrows_x + cfg.I - 1)/cfg.I);
    const dim3 block(32, cfg.nthreads/32);
    const uint3 one = init_fastdiv_values(1);
    const size_t smem = mmq_get_nbytes_shared(cfg, GGML_CUDA_CC_OFFSET_AMD + 0x1103);
    mul_mat_q<GGML_TYPE_Q8_0, J, fallback, GGML_PREC_Q8, false, true, false, true><<<grid, block, smem, stream>>>(
        a.x, nullptr, a.y, nullptr, nullptr, a.dst, nullptr, nullptr, a.fusion.glu_op, 0.0f, nullptr, nullptr,
        init_fastdiv_values(a.ncols_x/QK8_0), a.nrows_x, a.ncols_dst, a.stride_row_x, a.ncols_y, a.nrows_dst,
        one, one, 0, 0, 0, one, one, 0, 0, 0, init_fastdiv_values(a.ntj));
}

template <bool fallback>
static void launch_tiles(const mmq_args & a, cudaStream_t stream) {
    switch (a.J_best) {
        case  16: return launch_tile< 16, fallback>(a, stream);
        case  32: return launch_tile< 32, fallback>(a, stream);
        case  48: if constexpr (!fallback) { return launch_tile<48, false>(a, stream); } break;
        case  64: return launch_tile< 64, fallback>(a, stream);
        case  96: return launch_tile< 96, fallback>(a, stream);
        case 128: return launch_tile<128, fallback>(a, stream);
    }
    GGML_ABORT("unsupported RDNA3 Q8 tile");
}
} // namespace qwen4_q8

// Gate and Up use token-major Q8 blocks. Down can only take the compact DS4 output of Up.
static bool qwen4_try_q45(const ggml_backend_cuda_context & ctx, const mmq_args & a, cudaStream_t stream,
        const int * ya, bool compact, const float * gate, void * vy, bool d4) {
    const bool q4 = a.type_x == GGML_TYPE_Q4_K;
    if ((!q4 && a.type_x != GGML_TYPE_Q5_K) || a.J_best != 64 || a.nchannels_x != 256 || a.nchannels_y != 1 ||
            a.nsamples_y != 1 || a.stride_channel_x != 4096 || !a.x || (uintptr_t) a.x % 16 || !a.tile_spec || !a.ids_dst) {
        return false;
    }
    const size_t limit = ggml_cuda_info().devices[ctx.device].smpbo;
    if (limit < qwen4_q45_rows_shared) {
        return false;
    }
    constexpr size_t shared = qwen4_q45_rows_shared;
    const dim3 grid(a.nrows_x/128, a.ntj), block(32, 4, 2);
    if (compact) {
        if (ya || vy || gate || q4 || a.ncols_x != 512 || a.nrows_x != 2048 || a.nrows_dst != 2048 ||
                a.stride_row_x != 2 || !a.y || (uintptr_t) a.y % 16 || ctx.q35moe_upq8.ds_layout != MMQ_Q8_1_DS_LAYOUT_DS4 ||
                (const void *) a.y != ctx.q35moe_upq8.q8) {
            return false;
        }
        const auto kernel = qwen4_q45_rows<GGML_TYPE_Q5_K, false, true>;
        kernel<<<grid, block, shared, stream>>>(a.x, a.y, a.ids_dst, a.tile_spec, a.dst, nullptr, nullptr,
                a.stride_row_x, a.stride_channel_x, 4, a.nrows_dst, a.ncols_y, false);
    } else {
        if (!ya || (uintptr_t) ya % 16 || a.ncols_x != 2048 || a.nrows_x != 512 || a.nrows_dst != 512 ||
                a.stride_row_x != 8 || (vy && (!gate || (uintptr_t) vy % 16))) {
            return false;
        }
        const auto kernel = vy ? (q4 ? qwen4_q45_rows<GGML_TYPE_Q4_K, true>  : qwen4_q45_rows<GGML_TYPE_Q5_K, true>) :
                                 (q4 ? qwen4_q45_rows<GGML_TYPE_Q4_K, false> : qwen4_q45_rows<GGML_TYPE_Q5_K, false>);
        kernel<<<grid, block, shared, stream>>>(a.x, ya, a.ids_dst, a.tile_spec, a.dst, gate, vy,
                a.stride_row_x, a.stride_channel_x, 16, a.nrows_dst, a.ncols_y, d4);
    }
    CUDA_CHECK(cudaGetLastError());
    if (ggml_kperf_trace(GGML_KPERF_QWEN4_MOE_ROWS)) {
        GGML_LOG_INFO("QWEN4_MOE_ROWS_HIT role=%d bits=%d cols=%lld\n", compact ? 2 : int(vy != nullptr),
                q4 ? 4 : 5, (long long) a.ncols_y);
    }
    return true;
}

static thread_local bool qwen4_down_q6_reference = false;

bool ggml_cuda_qwen4_down_q6_reference(bool reference) {
    if (!ggml_kperf_trace(GGML_KPERF_QWEN4_DOWN_Q6) || qwen4_down_q6_reference == reference) {
        return false;
    }
    qwen4_down_q6_reference = reference;
    return true;
}
#endif

#include "mmq-dense-pipe.cuh"
#include "mmq-kquant-xs.cuh"

#if defined(GGML_USE_HIP)
// hip.mmq_dense_pipe: the kernel of mmq-dense-pipe.cuh takes a dense Q8_0 product with 128-column tiles on gfx1103.
// K must be a multiple of the K step of mul_mat_q (256 here): with K % 256 == 128 mul_mat_q also adds the (zero) products of 4 blocks
// past the end of the row, the stages of 128 values do not. When nrows % 64 != 0 (e.g. fallback rows), the check_rows variant guards
// row loads, skips dead warps, and bounds row stores.
static bool mmq_dense_pipe_wanted(const ggml_tensor * src0, const ggml_tensor * src1, const int cc, const int J, const bool fallback,
        const ggml_prec prec_src1, const bool fusion) {
    return ggml_kperf_on(GGML_KPERF_HIP_MMQ_DENSE_PIPE) && cc == GGML_CUDA_CC_OFFSET_AMD + 0x1103 && src0->type == GGML_TYPE_Q8_0 &&
        !fusion && prec_src1 == GGML_PREC_Q8 && J == mmq_dense_pipe_J && !ggml_cuda_mmq_get_stream_k(src0->type, J, fallback, cc, prec_src1) &&
        src0->ne[2] == 1 && src0->ne[3] == 1 && src1->ne[2] == 1 && src1->ne[3] == 1 &&
        (src0->ne[1] + 63) / 64 <= 65535 &&
        src0->ne[0] % ggml_cuda_mmq_get_K_vram(src0->type, J, fallback, cc, prec_src1) == 0;
}

template <bool packed = false, int share_cols = 0>
static void mmq_dense_pipe_launch(const mmq_args & args, const int col_group, cudaStream_t stream) {
    constexpr int nwr = 4;
    constexpr int nwc = 2;
    constexpr int I   = 16*nwr;
    const int nti = (args.nrows_x + I - 1) / I;
    const int G   = col_group > 0 ? col_group : args.ntj;
    const dim3 block_nums(G, nti, (args.ntj + G - 1) / G);
    const dim3 block_dims(32, nwr*nwc, 1);
    const size_t nbytes_stage = (I*mmq_dense_pipe_xs + mmq_dense_pipe_J*mmq_dense_pipe_ys) * sizeof(int);
    const bool check_rows = args.nrows_x % I != 0;
    if constexpr (share_cols > 0) {
        static_assert(packed, "shared tail needs resident weights");
        const int extra = args.ncols_dst - mmq_dense_pipe_J;
        GGML_ASSERT(!check_rows && (extra == share_cols || (share_cols == 4 && extra == 3)) && args.ntj == 1 && G == 1);
        mmq_dense_pipe<nwr, nwc, false, 6, false, true, true, true, share_cols><<<block_nums, block_dims,
                nbytes_stage + I*4*sizeof(float2), stream>>>(args.x, args.y, args.dst, args.nrows_x, args.ncols_dst,
                args.stride_row_x, args.ncols_y, args.nrows_dst, args.ncols_x / QK8_0, args.ntj);
        return;
    }
    // Up to 24 tiles (one round of 4 tiles per WGP) the latency of a stage is not hidden by other tiles: two buffers.
    const bool dbuf = nti*args.ntj <= 24;
    const bool fma_c = ggml_kperf_on(GGML_KPERF_HIP_MMQ_DENSE_FMA);
    // hip.mmq_dense_valu (needs hip.mmq_dense_fma): per buffer I*4 float2 of LDS more for the (dA, -1.5*2^23*dA) array
    const bool lean  = fma_c && ggml_kperf_on(GGML_KPERF_HIP_MMQ_DENSE_VALU);
#define MMQ_DENSE_PIPE_LAUNCH(DBUF, MINW, CHECK, FMA, LEAN) \
    mmq_dense_pipe<nwr, nwc, DBUF, MINW, CHECK, FMA, LEAN, packed><<<block_nums, block_dims, \
        (DBUF ? 2 : 1)*(nbytes_stage + (LEAN ? I*4*sizeof(float2) : 0)), stream>>>( \
        args.x, args.y, args.dst, args.nrows_x, args.ncols_dst, args.stride_row_x, args.ncols_y, args.nrows_dst, args.ncols_x / QK8_0, args.ntj)
#define MMQ_DENSE_PIPE_LAUNCH_EPI(DBUF, MINW, CHECK) \
    if constexpr (packed) { MMQ_DENSE_PIPE_LAUNCH(DBUF, MINW, CHECK, true, true); } \
    else if (lean) { MMQ_DENSE_PIPE_LAUNCH(DBUF, MINW, CHECK, true, true); } \
    else if (fma_c) { MMQ_DENSE_PIPE_LAUNCH(DBUF, MINW, CHECK, true, false); } \
    else { MMQ_DENSE_PIPE_LAUNCH(DBUF, MINW, CHECK, false, false); }
    if (dbuf) {
        if (check_rows) {
            MMQ_DENSE_PIPE_LAUNCH_EPI(true, 4, true);
        } else {
            MMQ_DENSE_PIPE_LAUNCH_EPI(true, 4, false);
        }
    } else {
        if (check_rows) {
            MMQ_DENSE_PIPE_LAUNCH_EPI(false, 6, true);
        } else {
            MMQ_DENSE_PIPE_LAUNCH_EPI(false, 6, false);
        }
    }
#undef MMQ_DENSE_PIPE_LAUNCH_EPI
#undef MMQ_DENSE_PIPE_LAUNCH
}
#endif // defined(GGML_USE_HIP)

#if defined(GGML_USE_HIP) && defined(GGML_HIP_GFX1103_FAST)
// Only the direct resident GDN product can share its last full weight tile.
static bool qwen4_gdn_share(const mmq_args & args, int col_group, cudaStream_t stream) {
    const int tail = args.ncols_dst % mmq_dense_pipe_J;
    if (tail < 1 || tail > 4 || args.ntj < 4 || args.ncols_dst > 2048 || args.ncols_dst != args.ncols_y ||
            args.nrows_dst != args.nrows_x || !ggml_kperf_on(GGML_KPERF_QWEN4_GDN_Q8)) {
        return false;
    }
    // Keep the full activation pitch in both launches.
    mmq_args body = args;
    body.ncols_dst -= mmq_dense_pipe_J + tail;
    body.ntj = body.ncols_dst / mmq_dense_pipe_J;
    mmq_dense_pipe_launch<true>(body, col_group, stream);
    CUDA_CHECK(cudaGetLastError());

    mmq_args edge = args;
    edge.y += body.ncols_dst * (sizeof(block_q8_1_mmq)/sizeof(int));
    edge.dst += body.ncols_dst * args.nrows_dst;
    edge.ncols_dst -= body.ncols_dst;
    edge.ntj = 1;
    if (tail == 1) {
        mmq_dense_pipe_launch<true, 1>(edge, 1, stream);
    } else if (tail == 2) {
        mmq_dense_pipe_launch<true, 2>(edge, 1, stream);
    } else {
        mmq_dense_pipe_launch<true, 4>(edge, 1, stream);
    }
    CUDA_CHECK(cudaGetLastError());
    if (ggml_kperf_trace(GGML_KPERF_QWEN4_GDN_Q8)) {
        GGML_LOG_INFO("QWEN4_GDN_SHARE_HIT cols=%lld tail=%d\n", (long long) args.ncols_dst, tail);
    }
    return true;
}

// hip.mmq_kquant_xs: the kernels of mmq-kquant-xs.cuh take a dense Q4_K, Q5_K or Q6_K product of 64 or more columns on gfx1103 (they do
// not use J, col_group or the column order of hip.mmq_kquant_order). Not fallback: rows % 128 == 0. Q4_K/Q5_K not for 65 to 99 columns.
// Q6_K only when qwen35.q6k_mmq sends it to MMQ. x: 16-byte aligned base (Q4_K/Q5_K rows are read in 16-byte units, Q6_K rows in 2-byte units).
static bool mmq_kquant_xs_wanted(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst, const int cc, const int J,
        const bool fallback, const ggml_prec prec_src1, const bool fusion) {
    if (!ggml_kperf_on(GGML_KPERF_HIP_MMQ_KQUANT_XS) || cc != GGML_CUDA_CC_OFFSET_AMD + 0x1103 || fallback || fusion || prec_src1 != GGML_PREC_Q8 ||
            ggml_cuda_mmq_get_stream_k(src0->type, J, fallback, cc, prec_src1)) {
        return false;
    }
    switch (src0->type) {
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
            // 65 to 99 columns: mul_mat_q takes one tile of 72 to 104 columns and is faster than one tile of 128
            if (!ggml_cuda_mmq_xs_q45_width(src1->ne[1])) {
                return false;
            }
            break;
        case GGML_TYPE_Q6_K:
            if (!ggml_kperf_on(GGML_KPERF_QWEN35_Q6K_MMQ)) {
                return false;
            }
            break;
        default:
            return false;
    }
    return src0->ne[2] == 1 && src0->ne[3] == 1 && src1->ne[2] == 1 && src1->ne[3] == 1 &&
        src0->ne[1] % mmq_kquant_xs_I == 0 && src0->ne[1] / mmq_kquant_xs_I <= 65535 && src0->ne[0] % QK_K == 0 && src1->ne[1] >= 64 &&
        (uintptr_t) src0->data % 16 == 0 && ggml_nbytes(src0) <= INT_MAX && ggml_nbytes(dst) <= INT_MAX;
}
#endif // defined(GGML_USE_HIP) && defined(GGML_HIP_GFX1103_FAST)

#if defined(GGML_USE_HIP)
// hip.mmq_dense_order (Q8_0) and hip.mmq_kquant_order (Q4_K, Q5_K, Q6_K): column tiles per group for a dense product on gfx1103,
// 0 for the default order (see launch_mul_mat_q)
static int mmq_dense_col_group(const ggml_tensor * src0, const ggml_tensor * src1, const int cc, const int J, const int64_t ntj,
        const bool fallback, const ggml_prec prec_src1, const bool fusion) {
    const bool kquant = src0->type == GGML_TYPE_Q4_K || src0->type == GGML_TYPE_Q5_K || src0->type == GGML_TYPE_Q6_K;
    if (!ggml_kperf_on(kquant ? GGML_KPERF_HIP_MMQ_KQUANT_ORDER : GGML_KPERF_HIP_MMQ_DENSE_ORDER) || (!kquant && src0->type != GGML_TYPE_Q8_0) ||
            cc != GGML_CUDA_CC_OFFSET_AMD + 0x1103 ||
            fallback || fusion || prec_src1 != GGML_PREC_Q8 || ggml_cuda_mmq_get_stream_k(src0->type, J, fallback, cc, prec_src1) ||
            src0->ne[2] != 1 || src0->ne[3] != 1 || src1->ne[2] != 1 || src1->ne[3] != 1) {
        return 0;
    }
    if (kquant) {
        // Pairs of column tiles at any K, only for the column counts where the Qwen3.5 4B prompt products (K 2560, 4096 and 9216, 1024 to
        // 9216 rows) were faster in sum: 289 to 384 (3 tiles of 128) and 480 to 512 (4 tiles of 128). Slower with 3 tiles of 96 (257 to 288
        // columns), no gain at 385 to 479. The gain comes from K 2560 (and K 4096 from 480 columns); the K 9216 products are slightly slower
        // with pairs. Groups of 1 were not faster; more column tiles keep the default order (not measured).
        const int64_t ncols = src1->ne[1];
        return (ntj == 3 || ntj == 4) && ((ncols > 288 && ncols <= 384) || ncols >= 480) ? 2 : 0;
    }
    // The Q8_1 copy of src1 that a group reads must fit in about half of the 2 MiB L2: 4 column tiles of 128 x 2048 or 2 of 128 x 4096.
    // No groups when the whole copy fits (shared expert down: 1024 x 512) or a group of 2 does not (K > 4096, not measured).
    const int64_t tile_bytes  = J * (GGML_PAD(src0->ne[0], MATRIX_ROW_PADDING) / QK8_1_MMQ) * (int64_t) sizeof(block_q8_1_mmq);
    const int64_t group_bytes = 1152 * 1024;
    if (ntj * tile_bytes <= (1 << 20) || 2 * tile_bytes > group_bytes) {
        return 0;
    }
    const int group = 4 * tile_bytes <= group_bytes ? 4 : 2;
    return ntj > group ? group : 0;
}
#endif // defined(GGML_USE_HIP)

static void ggml_cuda_mul_mat_q_impl(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst,
        const ggml_cuda_mm_fusion_args_host * fusion, const ggml_cuda_pool_alloc<char> ** private_ds4) {
    GGML_UNUSED(private_ds4);
    GGML_ASSERT(        src1->type == GGML_TYPE_F32);
    GGML_ASSERT(        dst->type  == GGML_TYPE_F32);
    GGML_ASSERT(!ids || ids->type  == GGML_TYPE_I32); // Optional, used for batched GGML_MUL_MAT_ID.

    // Fused gate/up/GLU: src0 is the up weight, dst the GLU output.
    // Fused scale (no gate): dst is the MUL that applies the weight scale to the MUL_MAT.
    const ggml_tensor * gate = fusion ? fusion->gate : nullptr;
    ggml_cuda_mm_fusion_args_device fusion_device = {};
    if (fusion) {
        GGML_ASSERT(!fusion->x_bias && !fusion->gate_bias);
        // NVFP4 weight scales (only applied for NVFP4): one value per tensor, or one per expert with ids.
        for (const ggml_tensor * scale : { fusion->x_scale, fusion->gate_scale }) {
            GGML_ASSERT(!scale || (src0->type == GGML_TYPE_NVFP4 && scale->type == GGML_TYPE_F32 && ggml_is_contiguous(scale) &&
                ggml_nelements(scale) == (ids ? src0->ne[2] : 1)));
        }
        if (gate) {
            GGML_ASSERT(!fusion->x_scale == !fusion->gate_scale);
            GGML_ASSERT(gate->type == src0->type && ggml_are_same_shape(gate, src0) && ggml_are_same_stride(gate, src0));
            fusion_device.gate       = gate->data;
            fusion_device.gate_scale = fusion->gate_scale ? fusion->gate_scale->data : nullptr;
            fusion_device.glu_op     = fusion->glu_op;
            fusion_device.glu_limit  = fusion->glu_limit;
        } else {
            GGML_ASSERT(!fusion->gate_scale && fusion->x_scale);
        }
        fusion_device.x_scale = fusion->x_scale ? fusion->x_scale->data : nullptr;
    }

    GGML_TENSOR_BINARY_OP_LOCALS;

    cudaStream_t stream = ctx.stream();

    const int    id    = ggml_cuda_get_device();
    const int    cc    = ggml_cuda_info().devices[id].cc;
    const size_t smpbo = ggml_cuda_info().devices[id].smpbo;

    const size_t ts_src0 = ggml_type_size(src0->type);
    const size_t ts_src1 = ggml_type_size(src1->type);
    const size_t ts_dst  = ggml_type_size(dst->type);

    GGML_ASSERT(        nb00       == ts_src0);
    GGML_ASSERT(        nb10       == ts_src1);
    GGML_ASSERT(        nb0        == ts_dst);
    GGML_ASSERT(!ids || ids->nb[0] == ggml_type_size(ids->type));

    const char  * src0_d = (const char  *) src0->data;
    const float * src1_d = (const float *) src1->data;
    float       *  dst_d = (float       *)  dst->data;

    // If src0 (or the fused gate weight) is a temporary compute buffer, clear any potential padding.
    for (const ggml_tensor * t : { src0, gate }) {
        if (t && ggml_backend_buffer_get_usage(t->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
            const size_t size_data  = ggml_nbytes(t);
            const size_t size_alloc = ggml_backend_buffer_get_alloc_size(t->buffer, t);
            if (size_alloc > size_data) {
                GGML_ASSERT(ggml_is_contiguously_allocated(t));
                GGML_ASSERT(!t->view_src);
                CUDA_CHECK(cudaMemsetAsync((char *) t->data + size_data, 0, size_alloc - size_data, stream));
            }
        }
    }

    const int64_t ne10_padded = GGML_PAD(ne10, MATRIX_ROW_PADDING);

    const int64_t s01 = src0->nb[1] / ts_src0;
    const int64_t s1  =  dst->nb[1] / ts_dst;
    const int64_t s02 = src0->nb[2] / ts_src0;
    const int64_t s2  =  dst->nb[2] / ts_dst;
    const int64_t s03 = src0->nb[3] / ts_src0;
    const int64_t s3  =  dst->nb[3] / ts_dst;

    // With fusion dst is the GLU output or the scale node, not a MUL_MAT; the src1 precision requested by the fused MUL_MATs is in the fusion args.
    const ggml_cuda_mmq_plan plan = ggml_cuda_mmq_get_plan(src0, src1, ids, fusion ? fusion->prec_src1 : ggml_prec_get_src(dst, 1), cc, smpbo);

    const bool      fallback  = plan.fallback;
    const ggml_prec prec_src1 = plan.prec_src1;

    const bool use_native_fp4 = prec_src1 == GGML_PREC_Q4;
    const size_t y_block_size       = plan.y_block_size;
    const size_t y_values_per_block = plan.y_values_per_block;

    int J_best        = plan.J;
    int nthreads_best = plan.nthreads;
    GGML_ASSERT(J_best > 0);

#if defined(GGML_USE_HIP)
    const bool dense_pipe = !ids && mmq_dense_pipe_wanted(src0, src1, cc, J_best, fallback, prec_src1, fusion != nullptr);
#endif
#if defined(GGML_USE_HIP) && defined(GGML_HIP_GFX1103_FAST)
    // Keep src0 itself: PFQ8 checks tensor identity even when the producer did not write F32 values.
    const bool packed = src0->type == GGML_TYPE_Q8_0 && qwen4_q8::packed(src0);
    const bool direct = packed && !ids && !fusion && id == ctx.device && cc == GGML_CUDA_CC_OFFSET_AMD + 0x1103 &&
        ggml_cuda_info().devices[id].warp_size == 32 && prec_src1 == GGML_PREC_Q8 && ggml_is_matrix(src1) &&
        !src0->view_src && ggml_is_contiguous(src0) && qwen4_q8::supported(ne00, ne01) && s01 == ne00/QK8_0 &&
        !ggml_cuda_mmq_get_stream_k(src0->type, J_best, fallback, cc, prec_src1) &&
        (J_best == 16 || J_best == 32 || (J_best == 48 && !fallback) || J_best == 64 || J_best == 96 || J_best == 128) &&
        (!dense_pipe || (ggml_kperf_on(GGML_KPERF_HIP_MMQ_DENSE_FMA) && ggml_kperf_on(GGML_KPERF_HIP_MMQ_DENSE_VALU)));
    ggml_cuda_pool_alloc<char> plain_x, plain_gate;
    if (packed && !direct) {
        src0_d = plain_x.alloc(ctx.pool(), ggml_nbytes(src0));
        qwen4_q8::unpack(src0, plain_x.ptr, stream);
    }
    if (gate && gate->type == GGML_TYPE_Q8_0 && qwen4_q8::packed(gate)) {
        fusion_device.gate = plain_gate.alloc(ctx.pool(), ggml_nbytes(gate));
        qwen4_q8::unpack(gate, plain_gate.ptr, stream);
    }

    // qwen35moe.exptail: the kernel of q35moe-exptail.cuh sets the width of the tile specs
    const bool q35moe_exptail = ids &&
        q35moe_exptail_wanted(src0, src1, ids, dst, cc, ggml_cuda_info().devices[id].warp_size, fallback, prec_src1, fusion != nullptr);
    if (q35moe_exptail) {
        J_best        = q35moe_exptail_width;
        nthreads_best = 128;
    }

    // Only the unfused expert kernels can read Q6 planes. All other MMQ paths need canonical blocks.
    const bool packed_q6 = src0->type == GGML_TYPE_Q6_K && qwen4_q6::packed(src0);
    const bool resident_q6 = packed_q6 && q35moe_exptail && id == ctx.device && qwen4_q6::supported(ne00, ne01, ne02, ne03) &&
        s01 == qwen4_q6::blocks && s02 == ne01*s01 && (uintptr_t) src0_d % 16 == 0;
    if (packed_q6 && !resident_q6) {
        src0_d = plain_x.alloc(ctx.pool(), ggml_nbytes(src0));
        qwen4_q6::unpack(src0, plain_x.ptr, stream);
    }
    if (gate && gate->type == GGML_TYPE_Q6_K && qwen4_q6::packed(gate)) {
        fusion_device.gate = plain_gate.alloc(ctx.pool(), ggml_nbytes(gate));
        qwen4_q6::unpack(gate, plain_gate.ptr, stream);
    }
#endif

    const size_t src1_q8_1_padding = ggml_cuda_mmq_get_src1_padding(J_best, nthreads_best);

    if (!ids) {
        const int ntj = (ne1 + J_best - 1) / J_best;

        const size_t nbytes_src1_q8_1 = ggml_cuda_mmq_get_nbytes_src1_dense(plan, src1, src1_q8_1_padding);
        ggml_cuda_pool_alloc<char> src1_q8_1(ctx.pool());
        char * src1_q8_1_d   = nullptr;
        bool   quantize_src1 = true;
#if defined(GGML_USE_HIP) && defined(GGML_HIP_GFX1103_FAST)
        if (private_ds4) {
            GGML_ASSERT(*private_ds4 && (*private_ds4)->ptr && (*private_ds4)->actual_size >= nbytes_src1_q8_1 &&
                (src0->type == GGML_TYPE_Q4_K || src0->type == GGML_TYPE_Q5_K) && prec_src1 == GGML_PREC_Q8 && ne10 == ne10_padded && !fusion && !ctx.q35moe_upq8.glu);
            src1_q8_1_d = (*private_ds4)->ptr;
            quantize_src1 = false;
        } else
        // qwen35.upq8: consume the private SwiGLU copy, never the qshare input of gate and up.
        if (ctx.q35moe_upq8.made && ctx.q35moe_upq8.glu == src1) {
            GGML_ASSERT(ctx.q35moe_glu == src1 && ctx.q35moe_upq8.size >= nbytes_src1_q8_1 &&
                ctx.q35moe_upq8.ds_layout == mmq_get_q8_1_ds_layout(src0->type));
            src1_q8_1_d = (char *) ctx.q35moe_upq8.q8;
            quantize_src1 = false;
            ctx.q35moe_glu = nullptr;
        } else
        // qwen35moe.pfq8: the node that made src1 also wrote its Q8_1 copy
        if (q35moe_pfq8_take(ctx, src0, src1, dst, cc, fallback, prec_src1, fusion != nullptr, ne10_padded, nbytes_src1_q8_1)) {
            quantize_src1 = false;
            src1_q8_1_d   = (char *) ctx.qshare.q8.ptr;
        } else
        // qwen35moe.qshare: the Q8_1 copy of src1 stays in the context, a product with the same src1 takes it
        if (q35moe_qshare_dense_wanted(ctx, src0, src1, dst, cc, fallback, prec_src1, fusion != nullptr)) {
            quantize_src1 = !q35moe_qshare_take(ctx, src1, nullptr, mmq_get_q8_1_ds_layout(src0->type), ne10_padded, 0, 0,
                nbytes_src1_q8_1, 0, 0, 0, stream);
            src1_q8_1_d = (char *) ctx.qshare.q8.ptr;
        }
#endif
        if (src1_q8_1_d == nullptr) {
            src1_q8_1_d = src1_q8_1.alloc(nbytes_src1_q8_1);
        }
        ggml_cuda_pool_alloc<float> src1_scale(ctx.pool());
        if (src0->type == GGML_TYPE_NVFP4 && use_native_fp4) {
            src1_scale.alloc(ne13*ne12*ne11);
        }

        if (quantize_src1) {
            const int64_t s11 = src1->nb[1] / ts_src1;
            const int64_t s12 = src1->nb[2] / ts_src1;
            const int64_t s13 = src1->nb[3] / ts_src1;
            if (use_native_fp4) {
                static constexpr size_t align_float8 = 32;
                const bool use_aligned_float8 = ggml_cuda_is_aligned(src1, align_float8);
                static_assert(sizeof(block_fp4_mmq) == 4 * sizeof(block_q8_1));
                quantize_mmq_fp4_cuda(src1_d, nullptr, src1_q8_1_d, src1_scale.ptr, src0->type, use_aligned_float8, ne10, s11, s12, s13, ne10_padded,
                                        ne11, ne12, ne13, stream);

#if defined(GGML_USE_HIP) && defined(GGML_HIP_GFX1103_FAST)
            } else if (ctx.q35moe_glu != nullptr && ctx.q35moe_glu == src1) {
                // qwen35.gluq8, qwen35moe.shgluq8 (ggml_cuda_q35moe_gluq8): the SwiGLU values of src1 from its gate and up
                GGML_ASSERT(ne12 == 1 && ne13 == 1);
                q35moe_gluq8_launch(src1, nullptr, src1_q8_1_d, src0->type, ne10, s11, ne10_padded, ne11, stream);
                ctx.q35moe_glu = nullptr;
#endif
            } else {
                quantize_mmq_q8_1_cuda(src1_d, nullptr, src1_q8_1_d, src0->type, ne10, s11, s12, s13, ne10_padded,
                                       ne11, ne12, ne13, stream);
            }
            CUDA_CHECK(cudaGetLastError());
        }

        // Stride depends on quantization format
        const int64_t s12 = use_native_fp4 ?
                                ne11 * ne10_padded * sizeof(block_fp4_mmq) / (QK_FP4_MMQ * sizeof(int)) :
                                ne11 * ne10_padded * sizeof(block_q8_1) / (QK8_1 * sizeof(int));
        const int64_t s13 = ne12*s12;

#if defined(GGML_USE_HIP) && defined(GGML_HIP_GFX1103_FAST)
        if (mmq_kquant_xs_wanted(src0, src1, dst, cc, J_best, fallback, prec_src1, fusion != nullptr)) {
            const bool split = src0->type == GGML_TYPE_Q4_K && s1 >= ne01 && ggml_kperf_on(GGML_KPERF_QWEN35_XS_SPLIT);
            const mmq_kquant_xs_tiling t = mmq_kquant_xs_get_tiling(ne11, split);
            if (ggml_kperf_trace(GGML_KPERF_HIP_MMQ_KQUANT_XS)) {
                GGML_LOG_INFO("HIP_MMQ_KQUANT_XS_HIT %s type=%s rows=%lld k=%lld cols=%lld J=%d group=%d\n", dst->name, ggml_type_name(src0->type),
                    (long long) ne01, (long long) ne00, (long long) ne11, t.J, t.G);
            }
            const char * xs_pack = src0->type == GGML_TYPE_Q4_K && ne11 % 128 == 0 && src0_d == src0->data &&
                    ggml_kperf_on(GGML_KPERF_QWEN35_XS_PACK) ? ggml_cuda_xs_packed_find(id, src0) : nullptr;
            ggml_cuda_upq8 & upq8 = ctx.q35moe_upq8;
            if (upq8.glu && !upq8.made && upq8.glu->src[1] == dst) {
                GGML_ASSERT(upq8.size >= (size_t) ne11*(ne01/QK8_1_MMQ)*sizeof(block_q8_1_mmq));
                ggml_cuda_mmq_kquant_xs(src0->type, src0_d, (const int *) src1_q8_1_d, upq8.q8, ne01, s01, ne11, s1, ne00 / QK_K, t, stream,
                    (const float *) upq8.glu->src[0]->data, upq8.ds_layout == MMQ_Q8_1_DS_LAYOUT_D4, xs_pack);
                upq8.made = true;
                if (ggml_kperf_trace(GGML_KPERF_QWEN35_UPQ8)) {
                    GGML_LOG_INFO("QWEN35_UPQ8_HIT rows=%lld k=%lld cols=%lld J=%d d4=%d\n", (long long) ne01, (long long) ne00,
                        (long long) ne11, t.J, int(upq8.ds_layout == MMQ_Q8_1_DS_LAYOUT_D4));
                }
                if (ne11 % 64 != 0 && ggml_kperf_trace(GGML_KPERF_QWEN35_UPQ8_TAIL)) {
                    GGML_LOG_INFO("QWEN35_UPQ8_TAIL_HIT tokens=%lld\n", (long long) ne11);
                }
            } else {
                ggml_cuda_mmq_kquant_xs(src0->type, src0_d, (const int *) src1_q8_1_d, dst_d, ne01, s01, ne11, s1, ne00 / QK_K, t, stream, nullptr, false, xs_pack);
                if (private_ds4) {
                    GGML_ASSERT(src1_q8_1_d == (*private_ds4)->ptr);
                    *private_ds4 = nullptr;
                }
            }
            CUDA_CHECK(cudaGetLastError());
            return;
        }
#endif // defined(GGML_USE_HIP) && defined(GGML_HIP_GFX1103_FAST)

        int col_group = 0;
#if defined(GGML_USE_HIP)
        col_group = mmq_dense_col_group(src0, src1, cc, J_best, ntj, fallback, prec_src1, fusion != nullptr);
        if (col_group > 0 && src0->type == GGML_TYPE_Q8_0 && ggml_kperf_trace(GGML_KPERF_HIP_MMQ_DENSE_ORDER)) {
            GGML_LOG_INFO("HIP_MMQ_DENSE_ORDER_HIT %s rows=%lld k=%lld cols=%lld J=%d group=%d\n", dst->name,
                (long long) ne01, (long long) ne00, (long long) ne11, J_best, col_group);
        }
        if (col_group > 0 && src0->type != GGML_TYPE_Q8_0 && ggml_kperf_trace(GGML_KPERF_HIP_MMQ_KQUANT_ORDER)) {
            GGML_LOG_INFO("HIP_MMQ_KQUANT_ORDER_HIT %s type=%s rows=%lld k=%lld cols=%lld J=%d group=%d\n", dst->name, ggml_type_name(src0->type),
                (long long) ne01, (long long) ne00, (long long) ne11, J_best, col_group);
        }
#endif // defined(GGML_USE_HIP)

        const mmq_args args = {
            src0_d, src0->type, (const int *) src1_q8_1_d, nullptr, nullptr, dst_d,
            src0->type == GGML_TYPE_NVFP4 && use_native_fp4 ? src1_scale.ptr : nullptr,
            ne00, ne01, ne1, s01, ne11, s1,
            ne02, ne12, s02, s12, s2,
            ne03, ne13, s03, s13, s3,
            ntj, J_best, fusion_device, col_group};
#if defined(GGML_USE_HIP) && defined(GGML_HIP_GFX1103_FAST)
        if (direct && !dense_pipe) {
            if (fallback) {
                qwen4_q8::launch_tiles<true>(args, stream);
            } else {
                qwen4_q8::launch_tiles<false>(args, stream);
            }
            CUDA_CHECK(cudaGetLastError());
            if (ggml_kperf_trace(GGML_KPERF_HIP_MMQ_DENSE_PIPE)) {
                GGML_LOG_INFO("QWEN4_Q8_PP_HIT k=%lld n=%lld cols=%lld tile=%d\n", (long long) ne00, (long long) ne01, (long long) ne11, J_best);
            }
            return;
        }
#endif
#if defined(GGML_USE_HIP)
        if (dense_pipe) {
#if defined(GGML_HIP_GFX1103_FAST)
            if (direct && !fallback && nb1 == ne01*sizeof(float) && qwen4_gdn_share(args, col_group, stream)) {
                return;
            }
#endif
            if (ggml_kperf_trace(GGML_KPERF_HIP_MMQ_DENSE_PIPE)) {
                GGML_LOG_INFO("HIP_MMQ_DENSE_PIPE_HIT %s rows=%lld k=%lld cols=%lld group=%d tiles=%lld fma=%d valu=%d\n", dst->name,
                    (long long) ne01, (long long) ne00, (long long) ne11, col_group, (long long) ((ne01 + 63)/64*ntj),
                    ggml_kperf_on(GGML_KPERF_HIP_MMQ_DENSE_FMA) ? 1 : 0,
                    ggml_kperf_on(GGML_KPERF_HIP_MMQ_DENSE_FMA) && ggml_kperf_on(GGML_KPERF_HIP_MMQ_DENSE_VALU) ? 1 : 0);
            }
#if defined(GGML_HIP_GFX1103_FAST)
            if (direct) {
                mmq_dense_pipe_launch<true>(args, col_group, stream);
                if (ggml_kperf_trace(GGML_KPERF_HIP_MMQ_DENSE_PIPE)) {
                    GGML_LOG_INFO("QWEN4_Q8_PP_HIT k=%lld n=%lld cols=%lld\n", (long long) ne00, (long long) ne01, (long long) ne11);
                }
            } else
#endif
            {
                mmq_dense_pipe_launch(args, col_group, stream);
            }
            CUDA_CHECK(cudaGetLastError());
            return;
        }
#endif // defined(GGML_USE_HIP)
        ggml_cuda_mul_mat_q_switch_type(ctx, args, stream, prec_src1);
        return;
    }

    GGML_ASSERT(ne13 == 1);
    GGML_ASSERT(nb12 % nb11 == 0);
    GGML_ASSERT(nb2  % nb1  == 0);

    const int64_t n_expert_used = ids->ne[0];
    const int64_t ne_get_rows = ne12 * n_expert_used;
    GGML_ASSERT(ne1 == n_expert_used);

    ggml_cuda_pool_alloc<int32_t> ids_src1(ctx.pool());
    ggml_cuda_pool_alloc<int32_t> ids_dst(ctx.pool());

    const int ntj = (ne_get_rows + J_best - 1) / J_best + ne02;
    ggml_cuda_pool_alloc<ggml_cuda_mm_id_tile_spec> tile_spec(ctx.pool());

    // gate/up activations are broadcast across experts (ne11 == 1): quantize each token once and
    // scatter to its slots. ids_src1 then holds the inverse map (token slot -> compact row).
    const bool dedup_bcast = ne11 == 1 && n_expert_used > 1;

    const size_t nbytes_src1_q8_1 = ne12*n_expert_used*ne10_padded * y_block_size/y_values_per_block + src1_q8_1_padding;
    ggml_cuda_pool_alloc<char> src1_q8_1(ctx.pool());

    int32_t *                   ids_src1_d  = nullptr;
    int32_t *                   ids_dst_d   = nullptr;
    ggml_cuda_mm_id_tile_spec * tile_spec_d = nullptr;
    char *                      src1_q8_1_d = nullptr;
    bool                        make_src1   = true; // column lists and Q8_1 copy of src1
    bool                        make_lists  = true; // column lists only
#if defined(GGML_USE_HIP) && defined(GGML_HIP_GFX1103_FAST)
    const bool rows = q35moe_exptail && ne12 >= 256 && ne12 <= 2048 && !ctx.qshare.captured && ctx.curr_stream_no == 0 &&
            ctx.qshare.node == dst && ggml_kperf_on(GGML_KPERF_QWEN4_MOE_ROWS) && q35moe_mmids_enabled() &&
            n_expert_used == q35moe_exptail_n_used && ne_get_rows == 8*ne12 && ntj == 256 + (ne_get_rows + 63)/64 && q35moe_mmids_fits(ne12);
    // qwen35moe.qshare: the column lists and the Q8_1 copy of src1 stay in the context, gate takes the ones of up
    if (q35moe_qshare_experts_wanted(ctx, src1, ids, dst, cc, q35moe_exptail, dedup_bcast)) {
        make_src1 = !q35moe_qshare_take(ctx, src1, ids, mmq_get_q8_1_ds_layout(src0->type), ne10_padded, ne02, J_best,
            nbytes_src1_q8_1, ne_get_rows*sizeof(int32_t), (ne_get_rows + J_best-1)*sizeof(int32_t), ntj*sizeof(ggml_cuda_mm_id_tile_spec), stream);
        make_lists  = make_src1;
        ids_src1_d  = (int32_t *)                   ctx.qshare.ids_src1.ptr;
        ids_dst_d   = (int32_t *)                   ctx.qshare.ids_dst.ptr;
        tile_spec_d = (ggml_cuda_mm_id_tile_spec *) ctx.qshare.tile_spec.ptr;
        src1_q8_1_d = (char *)                      ctx.qshare.q8.ptr;
    }
    // qwen35moe.idshare: down takes ids_dst and the tile specs that gate and up made for the same ids and tile width.
    // Its own mm_ids_helper call would write the same ids_dst and tile specs, and ids_src1 = it*sis1 + iex % ne11 = ids_dst.
    else if (q35moe_idshare_take(ctx, src1, ids, dst, cc, q35moe_exptail, dedup_bcast, ne02, J_best, ne11, nb12 / nb11,
            (ne_get_rows + J_best-1)*sizeof(int32_t), ntj*sizeof(ggml_cuda_mm_id_tile_spec))) {
        make_lists  = false;
        ids_dst_d   = (int32_t *)                   ctx.qshare.ids_dst.ptr;
        ids_src1_d  = ids_dst_d;
        tile_spec_d = (ggml_cuda_mm_id_tile_spec *) ctx.qshare.tile_spec.ptr;
    }
    // qwen35moe.upq8 (ggml_cuda_q35moe_upq8): the up product wrote the Q8_1 copy of src1
    const bool upq8_made = ctx.q35moe_upq8.made && ctx.q35moe_upq8.glu == src1;
    // qwen35moe.actq8: gate and up read the Q8_1 blocks of the tokens that the norm kernel wrote, no scatter quantize.
    // The kept Q8_1 copy of qwen35moe.qshare then stays empty; a product that takes the kept lists but not the blocks of the tokens fills it first.
    const bool actq8 = dedup_bcast && q35moe_exptail && q35moe_actq8_take(ctx, src0, src1, dst);
    if (src1_q8_1_d != nullptr) {
        if (make_src1) {
            ctx.qshare.q8_empty = actq8;
        } else if (!actq8 && ctx.qshare.q8_empty) {
            ctx.qshare.q8_empty = false;
            make_src1           = true;
        }
    }
    if (actq8) {
        make_src1 = false;
    }
#endif
    if (src1_q8_1_d == nullptr) {
        if (make_lists) {
            ids_src1_d  = ids_src1.alloc(ne_get_rows);
            ids_dst_d   = ids_dst.alloc(ne_get_rows + J_best-1); // Needs to be padded for unconditional memory access.
            tile_spec_d = tile_spec.alloc(ntj);
        }
#if defined(GGML_USE_HIP) && defined(GGML_HIP_GFX1103_FAST)
        if (upq8_made) {
            GGML_ASSERT(q35moe_exptail && !dedup_bcast && ctx.q35moe_upq8.size >= nbytes_src1_q8_1 &&
                ctx.q35moe_upq8.ds_layout == mmq_get_q8_1_ds_layout(src0->type));
            src1_q8_1_d = (char *) ctx.q35moe_upq8.q8;
        } else
#endif
        src1_q8_1_d = src1_q8_1.alloc(nbytes_src1_q8_1);
    }

    if (make_lists) {
        GGML_ASSERT(ids->nb[0] == ggml_element_size(ids));
        const int si1  = ids->nb[1] / ggml_element_size(ids);
        const int sis1 = nb12 / nb11;

#if defined(GGML_USE_HIP) && defined(GGML_HIP_GFX1103_FAST)
        // qwen35moe.mmids: the same lists from a kernel with 256 threads per expert, for prompt ubatches
        if (q35moe_exptail && q35moe_mmids_enabled() && n_expert_used == q35moe_exptail_n_used && ne12 >= q35moe_mmids_min_tokens && q35moe_mmids_fits(ne12)) {
            q35moe_mm_ids_launch((const int32_t *) ids->data, ids_src1_d, ids_dst_d, tile_spec_d,
                ne02, ne12, n_expert_used, ne11, J_best, si1, sis1, /*write_inverse =*/ dedup_bcast, stream, rows);
        } else
#endif
        ggml_cuda_launch_mm_ids_helper((const int32_t *) ids->data, ids_src1_d, ids_dst_d, tile_spec_d,
            ne02, ne12, n_expert_used, ne11, J_best, si1, sis1, /*write_inverse =*/ dedup_bcast, stream);
        CUDA_CHECK(cudaGetLastError());
    }

    ggml_cuda_pool_alloc<float> src1_scale(ctx.pool());
    if (src0->type == GGML_TYPE_NVFP4 && use_native_fp4) {
        src1_scale.alloc(ne12*n_expert_used);
    }

    const int64_t ne11_flat = ne12*n_expert_used;
    const int64_t ne12_flat = 1;
    const int64_t ne13_flat = 1;

    if (make_src1) {
        const int64_t s11 = src1->nb[1] / ts_src1;
        const int64_t s12 = src1->nb[2] / ts_src1;
        const int64_t s13 = src1->nb[3] / ts_src1;

        if (use_native_fp4) {
            static constexpr size_t align_float8 = 32;
            const bool use_aligned_float8 = ggml_cuda_is_aligned(src1, align_float8);
            if (dedup_bcast) {
                quantize_scatter_mmq_fp4_cuda(src1_d, ids_src1_d, src1_q8_1_d, src1_scale.ptr, src0->type, use_aligned_float8, ne10,
                                        /*stride_token=*/s12, ne10_padded, ne12, ne11_flat, n_expert_used, stream);
            } else {
                quantize_mmq_fp4_cuda(src1_d, ids_src1_d, src1_q8_1_d, src1_scale.ptr, src0->type, use_aligned_float8, ne10, s11, s12, s13,
                                        ne10_padded, ne11_flat, ne12_flat, ne13_flat, stream);
            }
        } else if (dedup_bcast) {
            quantize_scatter_mmq_q8_1_cuda(src1_d, ids_src1_d, src1_q8_1_d, src0->type, ne10,
                                    /*stride_token=*/s12, ne10_padded, ne12, ne11_flat, n_expert_used, stream);
#if defined(GGML_USE_HIP) && defined(GGML_HIP_GFX1103_FAST)
        } else if (ctx.q35moe_glu != nullptr && ctx.q35moe_glu == src1) {
            // qwen35moe.gluq8 (ggml_cuda_q35moe_gluq8): the SwiGLU values of src1 from its gate and up
            GGML_ASSERT(q35moe_exptail && ne12_flat == 1 && ne13_flat == 1);
            if (!upq8_made) {
                q35moe_gluq8_launch(src1, ids_src1_d, src1_q8_1_d, src0->type, ne10, s11, ne10_padded, ne11_flat, stream);
            }
            ctx.q35moe_glu = nullptr;
#endif
        } else {
            quantize_mmq_q8_1_cuda(src1_d, ids_src1_d, src1_q8_1_d, src0->type, ne10, s11, s12, s13,
                                   ne10_padded, ne11_flat, ne12_flat, ne13_flat, stream);
        }
        CUDA_CHECK(cudaGetLastError());
    }

    static_assert(QK_FP4_MMQ == 8 * QK_MXFP4, "QK_FP4_MMQ needs to be 8 * QK_MXFP4");
    const int64_t s12 = use_native_fp4 ? ne11 * ne10_padded * sizeof(block_fp4_mmq) / (QK_FP4_MMQ * sizeof(int)) :
                                         ne11 * ne10_padded * sizeof(block_q8_1) / (QK8_1 * sizeof(int));
    const int64_t s13 = ne12*s12;

    // Note that ne02 is used instead of ne12 because the number of y channels determines the z dimension of the CUDA grid.
    const mmq_args args = {
        src0_d, src0->type, (const int *) src1_q8_1_d, ids_dst_d, tile_spec_d, dst_d,
        src1_scale.ptr,
        ne00, ne01, ne_get_rows, s01, ne_get_rows, s1,
        ne02,    1, s02, s12, s2,
        ne03, ne13, s03, s13, s3,
        ntj, J_best, fusion_device};

#if defined(GGML_USE_HIP) && defined(GGML_HIP_GFX1103_FAST)
    if (q35moe_exptail) {
        // qwen35moe.upq8 (ggml_cuda_q35moe_upq8): the up product writes the Q8_1 copy of SwiGLU(gate, up), not dst
        if (ctx.q35moe_upq8.glu != nullptr && !ctx.q35moe_upq8.made && ctx.q35moe_upq8.glu->src[1] == dst) {
            GGML_ASSERT(dedup_bcast && ctx.q35moe_upq8.size >= ne_get_rows*(ne01/QK8_1_MMQ)*sizeof(block_q8_1_mmq));
            const float * gate = (const float *) ctx.q35moe_upq8.glu->src[0]->data;
            const bool d4 = ctx.q35moe_upq8.ds_layout == MMQ_Q8_1_DS_LAYOUT_D4;
            const int * ya = actq8 ? (const int *) ctx.q35moe_actq8.ptr : nullptr;
            if (!rows || !actq8 || !qwen4_try_q45(ctx, args, stream, ya, false, gate, ctx.q35moe_upq8.q8, d4)) {
                q35moe_exptail_launch(args, cc, prec_src1, stream, gate, ctx.q35moe_upq8.q8, d4, ya);
            }
            ctx.q35moe_upq8.made = true;
            return;
        }
        // Only IDSHARE can supply the lists for a non-broadcast activation.
        const bool shared_lists = !dedup_bcast && !make_lists;
        const bool compact = upq8_made && shared_lists && args.type_x == GGML_TYPE_Q5_K;
        const int * ya = actq8 ? (const int *) ctx.q35moe_actq8.ptr : nullptr;
        if (rows && (actq8 || compact) && qwen4_try_q45(ctx, args, stream, ya, compact, nullptr, nullptr, false)) {
            return;
        }
        const bool down_q6 = ggml_qwen4_down_q6_site(dst, upq8_made, shared_lists) &&
            ggml_cuda_info().devices[ctx.device].smpbo >= qwen4_down_q6_panel::shared &&
            !ctx.qshare.captured && ctx.curr_stream_no == 0 && ggml_kperf_on(GGML_KPERF_QWEN4_DOWN_Q6) && !qwen4_down_q6_reference;
        q35moe_exptail_launch(args, cc, prec_src1, stream, nullptr, nullptr, false, ya, down_q6, resident_q6);
        if (resident_q6 && ggml_kperf_trace(GGML_KPERF_QWEN4_DOWN_Q6)) {
            GGML_LOG_INFO("QWEN4_Q6_RESIDENT_HIT path=%s tokens=%lld\n", down_q6 ? "scaled" : "exptail", (long long) dst->ne[2]);
        }
        if (down_q6 && ggml_kperf_trace(GGML_KPERF_QWEN4_DOWN_Q6)) {
            GGML_LOG_INFO("QWEN4_DOWN_Q6_HIT tokens=%lld\n", (long long) dst->ne[2]);
        }
        return;
    }
#endif
    ggml_cuda_mul_mat_q_switch_type(ctx, args, stream, prec_src1);
}

void ggml_cuda_mul_mat_q(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst,
        const ggml_cuda_mm_fusion_args_host * fusion) {
    ggml_cuda_mul_mat_q_impl(ctx, src0, src1, ids, dst, fusion, nullptr);
}

#if defined(GGML_USE_HIP) && defined(GGML_HIP_GFX1103_FAST)
size_t ggml_cuda_mmq_private_ds4_size(const ggml_tensor * dst) {
    const auto & dev = ggml_cuda_info().devices[ggml_cuda_get_device()];
    const ggml_tensor * w = dst->src[0];
    const ggml_tensor * x = dst->src[1];
    const auto plan = ggml_cuda_mmq_get_plan(w, x, nullptr, ggml_prec_get_src(dst, 1), dev.cc, dev.smpbo);
    if (!plan.J || !mmq_kquant_xs_wanted(w, x, dst, dev.cc, plan.J, plan.fallback, plan.prec_src1, false) ||
            mmq_get_q8_1_ds_layout(w->type) != MMQ_Q8_1_DS_LAYOUT_DS4 || x->ne[0] % MATRIX_ROW_PADDING != 0) {
        return 0;
    }
    return ggml_cuda_mmq_get_nbytes_src1_dense(plan, x, ggml_cuda_mmq_get_src1_padding(plan.J, plan.nthreads));
}

void ggml_cuda_mmq_private_ds4(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_cuda_pool_alloc<char> & q8) {
    const auto * pending = &q8;
    ggml_cuda_mul_mat_q_impl(ctx, dst->src[0], dst->src[1], nullptr, dst, nullptr, &pending);
    GGML_ASSERT(!pending && "the XS projection did not take its private DS4 copy");
}
#endif

#if defined(GGML_USE_HIP)
// qwen35moe.gluq8: node i is the SwiGLU of the routed experts and node i + 1 the down product that reads it (q35moe_gluq8_site).
// The down product runs as ggml_cuda_mul_mat_id would run it, its Q8_1 copy of src1 is made from gate and up of the SwiGLU.
// qwen35.gluq8, qwen35moe.shgluq8: the same for a dense down product (qwen35_gluq8_site), as ggml_cuda_mul_mat would run it.
bool ggml_cuda_q35moe_gluq8(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, const int i) {
#if defined(GGML_HIP_GFX1103_FAST)
    const int id = ggml_cuda_get_device();
    const int cc = ggml_cuda_info().devices[id].cc;
    if (ctx.curr_stream_no != 0 || ggml_cuda_info().devices[id].warp_size != WARP_SIZE) {
        return false;
    }
    const bool experts = q35moe_gluq8_site(cgraph, i, cc, ggml_cuda_info().devices[id].warp_size);
    const ggml_kperf entry = experts ? GGML_KPERF_QWEN35MOE_GLUQ8 : qwen35_gluq8_site(cgraph, i, cc);
    if (entry == GGML_KPERF_COUNT) {
        return false;
    }
    const ggml_tensor * glu  = cgraph->nodes[i];
    ggml_tensor *       down = cgraph->nodes[i + 1];
    if (ggml_kperf_trace(entry)) {
        const char * hit = entry == GGML_KPERF_QWEN35MOE_GLUQ8 ? "Q35MOE_GLUQ8_HIT" : entry == GGML_KPERF_QWEN35_GLUQ8 ? "QWEN35_GLUQ8_HIT" : "Q35MOE_SHGLUQ8_HIT";
        GGML_LOG_INFO("%s %s -> %s type=%s tokens=%lld\n", hit, glu->name, down->name, ggml_type_name(down->src[0]->type),
            (long long) (experts ? down->ne[2] : down->ne[1]));
    }
    // qwen35moe.qshare / idshare: the product is the node that the graph loop computes
    ctx.qshare.node = down;
    ctx.q35moe_glu  = glu;
    ggml_cuda_mul_mat_q(ctx, down->src[0], glu, experts ? down->src[2] : nullptr, down);
    GGML_ASSERT(ctx.q35moe_glu == nullptr && "the down product did not take the SwiGLU values");
    ctx.qshare.node = nullptr;
    return true;
#else
    GGML_UNUSED(ctx);
    GGML_UNUSED(cgraph);
    GGML_UNUSED(i);
    return false;
#endif
}

#if defined(GGML_HIP_GFX1103_FAST)
// The dense gate has run. Up and down keep their original XS dispatch and share only a pool buffer.
static bool qwen35_upq8_site(const ggml_cgraph * graph, const int i, const int id, const int cc) {
    if (i < 1 || i + 2 >= graph->n_nodes || !ggml_kperf_on(GGML_KPERF_QWEN35_UPQ8) ||
            !ggml_can_fuse(graph, i, { GGML_OP_MUL_MAT, GGML_OP_GLU }) || qwen35_gluq8_site(graph, i + 1, cc) != GGML_KPERF_QWEN35_GLUQ8) {
        return false;
    }
    const ggml_tensor * gate = graph->nodes[i - 1];
    const ggml_tensor * up   = graph->nodes[i];
    const ggml_tensor * glu  = graph->nodes[i + 1];
    const ggml_tensor * down = graph->nodes[i + 2];
    if (gate->op != GGML_OP_MUL_MAT || !(gate->flags & GGML_TENSOR_FLAG_COMPUTE) || gate->view_src ||
            glu->src[0] != gate || glu->src[1] != up || gate->src[1] != up->src[1] || up->src[0]->type != GGML_TYPE_Q4_K ||
            gate->src[0]->type != GGML_TYPE_Q4_K || up->ne[0] % MATRIX_ROW_PADDING != 0 || !ggml_cuda_mmq_xs_upq8_width(up->ne[1])) {
        return false;
    }
    const auto buft = ggml_backend_cuda_buffer_type(id);
    for (const ggml_tensor * t : { gate, up, glu, down, (const ggml_tensor *) up->src[1] }) {
        if (!t->data || !t->buffer || ggml_backend_buffer_get_type(t->buffer) != buft || !ggml_is_matrix(t) || !ggml_is_contiguous(t) || t->type != GGML_TYPE_F32) {
            return false;
        }
    }
    for (const ggml_tensor * node : { up, down }) {
        const ggml_tensor * w = node->src[0];
        const ggml_tensor * x = node->src[1];
        if (!w->data || w->view_src || !w->buffer || ggml_backend_buffer_get_type(w->buffer) != buft || !ggml_is_contiguous(w) ||
                ggml_backend_buffer_get_usage(w->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE || w->ne[0] != x->ne[0] ||
                w->ne[1] != node->ne[0] || x->ne[1] != node->ne[1] || !ggml_cuda_should_use_mmq(w->type, cc, x->ne[1], 0)) {
            return false;
        }
        const auto plan = ggml_cuda_mmq_get_plan(w, x, nullptr, ggml_prec_get_src(node, 1), cc, ggml_cuda_info().devices[id].smpbo);
        if (!plan.J || !mmq_kquant_xs_wanted(w, x, node, cc, plan.J, plan.fallback, plan.prec_src1, false)) {
            return false;
        }
    }
    const auto layout = mmq_get_q8_1_ds_layout(down->src[0]->type);
    return layout == MMQ_Q8_1_DS_LAYOUT_DS4 || layout == MMQ_Q8_1_DS_LAYOUT_D4;
}

// Reserve the same DS4 copy the first MMQ would have made. The caller runs that product before returning to the graph loop.
block_q8_1_mmq * ggml_cuda_mmq_normq_input(ggml_backend_cuda_context & ctx, const ggml_cgraph * graph, int first, bool ffn) {
    const int id = ctx.device;
    const int cc = ggml_cuda_info().devices[id].cc;
    if (ffn && !qwen35_upq8_site(graph, first + 1, id, cc)) {
        return nullptr;
    }
    size_t size = 0;
    for (int j = first; j <= first + int(ffn); ++j) {
        const ggml_tensor * prod = graph->nodes[j];
        const size_t need = ggml_cuda_mmq_private_ds4_size(prod);
        if (!need || !q35moe_qshare_weight(prod->src[0])) {
            return nullptr;
        }
        size = std::max(size, need);
    }
    const ggml_tensor * prod = graph->nodes[first];
    const ggml_tensor * x = prod->src[1];
    ctx.qshare.valid = false;
    const bool reused = q35moe_qshare_take(ctx, x, nullptr, MMQ_Q8_1_DS_LAYOUT_DS4, x->ne[0], 0, 0, size, 0, 0, 0, ctx.stream());
    GGML_ASSERT(!reused);
    ctx.qshare.producer = prod;
    return (block_q8_1_mmq *) ctx.qshare.q8.ptr;
}
#endif

// The up product writes the Q8_1 copy of SwiGLU directly. Its private buffer lives through the down launch on the same stream.
bool ggml_cuda_q35moe_upq8(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, const int i) {
#if defined(GGML_HIP_GFX1103_FAST)
    const int id = ggml_cuda_get_device();
    const int cc = ggml_cuda_info().devices[id].cc;
    const bool experts = cgraph->nodes[i]->op == GGML_OP_MUL_MAT_ID;
    const int warp_size = ggml_cuda_info().devices[id].warp_size;
    if (ctx.curr_stream_no != 0 || ctx.qshare.captured || warp_size != WARP_SIZE ||
            !(experts ? q35moe_upq8_site(cgraph, i, cc, warp_size) : (id == ctx.device && qwen35_upq8_site(cgraph, i, id, cc)))) {
        return false;
    }
    ggml_tensor *       up   = cgraph->nodes[i];
    const ggml_tensor * glu  = cgraph->nodes[i + 1];
    ggml_tensor *       down = cgraph->nodes[i + 2];
    if (experts && ggml_kperf_trace(GGML_KPERF_QWEN35MOE_UPQ8)) {
        GGML_LOG_INFO("Q35MOE_UPQ8_HIT %s -> %s -> %s types=%s,%s tokens=%lld\n", up->name, glu->name, down->name, ggml_type_name(up->src[0]->type),
            ggml_type_name(down->src[0]->type), (long long) down->ne[2]);
    }
    // Count GLUQ8 sites even when the standalone SwiGLU kernel does not run.
    if (ggml_kperf_trace(experts ? GGML_KPERF_QWEN35MOE_GLUQ8 : GGML_KPERF_QWEN35_GLUQ8)) {
        GGML_LOG_INFO("%s %s -> %s type=%s tokens=%lld\n", experts ? "Q35MOE_GLUQ8_HIT" : "QWEN35_GLUQ8_HIT",
            glu->name, down->name, ggml_type_name(down->src[0]->type), (long long) (experts ? down->ne[2] : down->ne[1]));
    }
    // the Q8_1 copy of the SwiGLU values with the padding of any tile width
    const size_t nbytes = (glu->ne[1]*glu->ne[2]*(glu->ne[0]/QK8_1_MMQ) + 128)*sizeof(block_q8_1_mmq);
    ggml_cuda_pool_alloc<char> q8(ctx.pool());
    q8.alloc(nbytes);
    ctx.q35moe_upq8.glu       = glu;
    ctx.q35moe_upq8.q8        = q8.ptr;
    ctx.q35moe_upq8.size      = nbytes;
    ctx.q35moe_upq8.ds_layout = mmq_get_q8_1_ds_layout(down->src[0]->type);
    ctx.q35moe_upq8.made      = false;
    // qwen35moe.qshare / idshare: the product is the node that the graph loop computes
    ctx.qshare.node = up;
    ggml_cuda_mul_mat_q(ctx, up->src[0], up->src[1], experts ? up->src[2] : nullptr, up);
    GGML_ASSERT(ctx.q35moe_upq8.made && "the up product did not write the Q8_1 copy");
    ctx.qshare.node = down;
    ctx.q35moe_glu  = glu;
    ggml_cuda_mul_mat_q(ctx, down->src[0], glu, experts ? down->src[2] : nullptr, down);
    GGML_ASSERT(ctx.q35moe_glu == nullptr && "the down product did not take the SwiGLU values");
    ctx.qshare.node = nullptr;
    ctx.q35moe_upq8 = {};
    return true;
#else
    GGML_UNUSED(ctx);
    GGML_UNUSED(cgraph);
    GGML_UNUSED(i);
    return false;
#endif
}

// qwen35moe.pfq8: true if ggml_cuda_mul_mat_q() takes the kept Q8_1 copy for the dense product dst that the graph loop computes as a node
// of its own, with the plan and the test that it runs itself.
bool ggml_cuda_mmq_takes_pfq8(const ggml_backend_cuda_context & ctx, const ggml_tensor * dst) {
#if defined(GGML_HIP_GFX1103_FAST)
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    if (dst->op != GGML_OP_MUL_MAT || src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    const int    id    = ggml_cuda_get_device();
    const int    cc    = ggml_cuda_info().devices[id].cc;
    const size_t smpbo = ggml_cuda_info().devices[id].smpbo;

    const ggml_cuda_mmq_plan plan = ggml_cuda_mmq_get_plan(src0, src1, nullptr, ggml_prec_get_src(dst, 1), cc, smpbo);
    if (plan.J <= 0) {
        return false;
    }
    const size_t nbytes_src1_q8_1 = ggml_cuda_mmq_get_nbytes_src1_dense(plan, src1, ggml_cuda_mmq_get_src1_padding(plan.J, plan.nthreads));
    return q35moe_pfq8_takes(ctx, dst, src0, src1, dst, cc, plan.fallback, plan.prec_src1, /*has_fusion =*/ false,
        GGML_PAD(src1->ne[0], MATRIX_ROW_PADDING), nbytes_src1_q8_1);
#else
    GGML_UNUSED(ctx);
    GGML_UNUSED(dst);
    return false;
#endif
}
#endif // defined(GGML_USE_HIP)

bool ggml_cuda_should_use_mmq(enum ggml_type type, int cc, int64_t ne11, int64_t n_experts) {
#ifdef GGML_CUDA_FORCE_CUBLAS
    return false;
#endif // GGML_CUDA_FORCE_CUBLAS

    bool mmq_supported;

    switch (type) {
        case GGML_TYPE_Q1_0:
        case GGML_TYPE_Q2_0:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
// -------------------------------------------------
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
// -------------------------------------------------
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ2_S:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_IQ4_NL:
// -------------------------------------------------
        case GGML_TYPE_MXFP4:
        case GGML_TYPE_NVFP4:
            mmq_supported = true;
            break;
        default:
            mmq_supported = false;
            break;
    }

    if (!mmq_supported) {
        return false;
    }

    // MMQ tiles require at least 48 KiB per-block shared memory; fall back to BLAS otherwise.
    {
        const int    id    = ggml_cuda_get_device();
        const size_t smpbo = ggml_cuda_info().devices[id].smpbo;
        if (smpbo < 48 * 1024) {
            return false;
        }
    }

    if (turing_mma_available(cc)) {
        return true;
    }

    if (ggml_cuda_highest_compiled_arch(cc) < GGML_CUDA_CC_DP4A) {
        // for MoE, mmq is faster even without native dp4a
        // TODO: check if cards older than pascal might benefit from this as well
        return cc >= GGML_CUDA_CC_PASCAL && n_experts > 0;
    }

#ifdef GGML_CUDA_FORCE_MMQ
    return true;
#endif //GGML_CUDA_FORCE_MMQ

    if (GGML_CUDA_CC_IS_NVIDIA(cc)) {
        return !fp16_mma_hardware_available(cc) || ne11 < MMQ_DP4A_MAX_BATCH_SIZE || n_experts > 0;
    }

    if (amd_mfma_available(cc)) {
        // As of ROCM 7.0 rocblas/tensile performs very poorly on CDNA3 and hipblaslt (via ROCBLAS_USE_HIPBLASLT)
        // performs better but is currently suffering from a crash on this architecture.
        // TODO: Revisit when hipblaslt is fixed on CDNA3
        if (GGML_CUDA_CC_IS_CDNA3(cc)) {
            return true;
        }
        if (n_experts > 64 || ne11 <= 128) {
            return true;
        }
        if (type == GGML_TYPE_Q4_0 || type == GGML_TYPE_Q4_1 || type == GGML_TYPE_Q5_0 || type == GGML_TYPE_Q5_1) {
            return true;
        }
        if (ne11 <= 256 && (type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K)) {
            return true;
        }
        return false;
    }

    if (amd_wmma_available(cc)) {
        // qwen35.q6k_mmq (lossy, on with GGML_QWEN35_Q6K_MMQ=1): Q6_K takes MMQ at any batch size on gfx1103 (other numbers than dequantization + hipBLAS).
        if (type == GGML_TYPE_Q6_K && cc == GGML_CUDA_CC_OFFSET_AMD + 0x1103) {
            if (ggml_kperf_on(GGML_KPERF_QWEN35_Q6K_MMQ)) {
                return true;
            }
        }
        if (GGML_CUDA_CC_IS_RDNA3(cc) || GGML_CUDA_CC_IS_RDNA4_M(cc)) {
            // High expert counts are almost always better on MMQ due to
            //     the synchronization overhead in the cuBLAS/hipBLAS path:
            // https://github.com/ggml-org/llama.cpp/pull/18202
            if (n_experts >= 64) {
                return true;
            }

            // For some quantization types MMQ can have lower peak TOPS than hipBLAS
            //     so it's only faster for sufficiently small batch sizes:
            switch (type) {
                case GGML_TYPE_Q2_K:
                    return ne11 <= 128;
                case GGML_TYPE_Q6_K:
                    return ne11 <= (GGML_CUDA_CC_IS_RDNA3_0(cc) ? 128 : 256);
                case GGML_TYPE_IQ2_XS:
                case GGML_TYPE_IQ2_S:
                    return GGML_CUDA_CC_IS_RDNA3_5(cc) || GGML_CUDA_CC_IS_RDNA4_M(cc) || ne11 <= 128;
                default:
                    return true;
            }
        }

        // For RDNA4 MMQ is consistently faster than dequantization + hipBLAS:
        // https://github.com/ggml-org/llama.cpp/pull/18537#issuecomment-3706422301
        return true;
    }

    // gfx900 (Vega 10), gfx909, and gfx90c lack native dp4a, losing to dequant + hipBLAS
    // for dense matrices; keep MMQ only for MoE, where the
    // hipBLAS path is much slower.
    if (cc == GGML_CUDA_CC_VEGA || GGML_CUDA_CC_IS_GCN_APU(cc)) {
        return n_experts > 0;
    }

    // MUSA: the MMQ kernels compute wrong values on PH1 (MTT S5000).
    if (cc == GGML_CUDA_CC_PH1) {
        return false;
    }

    return (!GGML_CUDA_CC_IS_CDNA(cc)) || ne11 < MMQ_DP4A_MAX_BATCH_SIZE;
}

bool ggml_cuda_mmq_fusion_is_efficient(
        const ggml_type type, const ggml_prec prec_requested, const int64_t nrows_x, const int64_t ncols, const int64_t nchannels, const int device) {
    const int    cc    = ggml_cuda_info().devices[device].cc;
    const int    nsm   = ggml_cuda_info().devices[device].nsm;
    const size_t smpbo = ggml_cuda_info().devices[device].smpbo;

    // Same tile width as ggml_cuda_mul_mat_q; the fused kernel has no fallback and writes I/2 output rows per tile.
    const bool      fallback  = false;
    const ggml_prec prec_src1 = ggml_cuda_mmq_get_prec_src1(type, prec_requested, cc);
    const int       J_best    = ggml_cuda_mmq_get_J_best(type, ncols, fallback, cc, smpbo, prec_src1);
    if (J_best == 0) {
        return false;
    }
    const int64_t nrows_tile = ggml_cuda_mmq_get_config(type, J_best, fallback, cc, prec_src1).I / 2;
    const int64_t ntiles     = (ncols + J_best - 1)/J_best * ((nrows_x + nrows_tile - 1)/nrows_tile) * nchannels;
    // Same condition as launch_mul_mat_q uses to run the stream-k kernel with one block per tile.
    const int64_t tiles_nwaves             = (ntiles + nsm - 1) / nsm;
    const int64_t tiles_efficiency_percent = 100 * ntiles / (nsm*tiles_nwaves);
    return tiles_efficiency_percent >= 90;
}
