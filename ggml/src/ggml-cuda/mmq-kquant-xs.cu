#include "mmq.cuh"
#include "mmq-kquant-xs.cuh"

#if defined(GGML_USE_HIP) && defined(GGML_HIP_GFX1103_FAST)
#include "qwen35-xs.cuh"
#include "qwen35-xs-wide.cuh"
#include "qwen35-xs-share.cuh"
#include "qwen35-xs-fringe.cuh"

void ggml_cuda_xs_pack_weight(const ggml_tensor * w, void * dst, cudaStream_t stream) {
    const int ns = w->ne[0]/128;
    qwen35_xs::pack<<<dim3(ns, w->ne[1]/64), dim3(32, 4), 0, stream>>>(
        (const char *) w->data, (qwen35_xs::stage *) dst, w->nb[1], ns);
    CUDA_CHECK(cudaGetLastError());
}

// hip.mmq_kquant_xs: the kernels of mmq-kquant-xs.cuh are compiled here, not in mmq.cu (the code of a kernel depends on its translation unit)

template <ggml_type type, int nw, int jw, bool e2, bool sk, bool upq8 = false, bool tail = false, bool prefetch_dm = false>
static void mmq_kquant_xs_launch(const char * x, const int * y, void * dst, const int nrows, const int stride_row_x, const int ncols,
        const int stride_col_dst, const int nkb, const int G, cudaStream_t stream, const float * gate = nullptr, const bool d4 = false, const int tiles = 0) {
    constexpr int J = nw*jw;
    const int ntj = tiles > 0 ? tiles : (ncols + J - 1) / J;
    const int g   = G > 0 ? G : ntj;
    const dim3 block_nums(g, nrows / mmq_kquant_xs_I, (ntj + g - 1) / g);
    const dim3 block_dims(32, nw, 1);
    const size_t nbytes_shared = 2*mmq_kquant_xs_stage_ints<type, e2>()*sizeof(int);
    mmq_kquant_xs<type, nw, jw, e2, sk, upq8, tail, prefetch_dm><<<block_nums, block_dims, nbytes_shared, stream>>>(x, y, dst, stride_row_x, ncols, stride_col_dst, nkb, ntj, gate, d4);
}

void ggml_cuda_mmq_kquant_xs(const ggml_type type, const char * x, const int * y, void * dst, const int64_t nrows, const int64_t stride_row_x,
        const int64_t ncols, const int64_t stride_col_dst, const int64_t nkb, const mmq_kquant_xs_tiling t, cudaStream_t stream, const float * gate, const bool d4,
        const char * packed) {
    const bool full_rows = nrows % 128 == 0 && stride_col_dst == nrows && stride_row_x == nkb;
    const bool full = t.J == 128 && !t.tail && ncols % 128 == 0 && full_rows;
    const int tail = ncols%128;
    using qwen35_xs::edge;
    const auto p = qwen35_xs::select(type, nrows, ncols, full_rows, gate != nullptr, t, ggml_kperf_on);
    const auto trace_share = [&]() {
        const bool bal144 = p.route == edge::bal144;
        if (bal144 || p.route == edge::bal160) {
            if (ggml_kperf_trace(bal144 ? GGML_KPERF_QWEN35_XS_BAL144 : GGML_KPERF_QWEN35_XS_BAL160)) {
                GGML_LOG_INFO("QWEN35_XS_BAL%d_HIT type=%s rows=%lld k=%lld cols=%lld prefix=%lld upq8=%d d4=%d\n",
                        bal144 ? 144 : 160, ggml_type_name(type), (long long) nrows, (long long) (nkb*QK_K), (long long) ncols,
                        (long long) (ncols - tail - 128), int(gate != nullptr), int(d4));
            }
        } else if (ggml_kperf_trace(GGML_KPERF_QWEN35_XS_SHARE)) {
            GGML_LOG_INFO("QWEN35_XS_SHARE_HIT type=%s rows=%lld k=%lld cols=%lld prefix=%lld dot=%d upq8=%d d4=%d\n",
                    ggml_type_name(type), (long long) nrows, (long long) (nkb*QK_K), (long long) ncols,
                    (long long) (ncols - tail - 128), tail, int(gate != nullptr), int(d4));
        }
    };
    const auto trace_extension = [&]() {
        const bool dots = p.route == edge::dots;
        if (ggml_kperf_trace(dots ? GGML_KPERF_QWEN35_XS_DOTS : GGML_KPERF_QWEN35_XS_STRIPE)) {
            GGML_LOG_INFO("QWEN35_XS_%s_HIT type=%s rows=%lld k=%lld cols=%lld core=%d extra=%d upq8=%d d4=%d\n",
                    dots ? "DOTS" : "STRIPE", ggml_type_name(type), (long long) nrows, (long long) (nkb*QK_K),
                    (long long) ncols, tail <= 34 ? 32 : 64, dots ? tail%32 : tail <= 80 ? 16 : 32, int(gate != nullptr), int(d4));
        }
    };
    const auto trace_wide = [&](int width) {
        if (ggml_kperf_trace(GGML_KPERF_QWEN35_XS_WIDE)) {
            GGML_LOG_INFO("QWEN35_XS_WIDE_HIT type=%s rows=%lld k=%lld cols=%lld J=%d upq8=%d\n", ggml_type_name(type),
                    (long long) nrows, (long long) (nkb*QK_K), (long long) ncols, width, int(gate != nullptr));
        }
    };
    const auto trace_narrow = [&]() {
        if (ggml_kperf_trace(GGML_KPERF_QWEN35_XS_NARROW)) {
            GGML_LOG_INFO("QWEN35_XS_NARROW_HIT type=%s rows=%lld k=%lld cols=%lld\n", ggml_type_name(type),
                    (long long) nrows, (long long) (nkb*QK_K), (long long) ncols);
        }
    };
    const auto trace_body = [&]() {
        if (ggml_kperf_trace(GGML_KPERF_QWEN35_XS_BODY)) {
            GGML_LOG_INFO("QWEN35_XS_BODY_HIT type=%s rows=%lld k=%lld cols=%lld body=%d tail=%d\n", ggml_type_name(type),
                (long long) nrows, (long long) (nkb*QK_K), (long long) ncols, int(ncols - tail), tail);
        }
    };
    const auto trace = [&](ggml_kperf entry, const char * name) {
        if (ggml_kperf_trace(entry)) {
            GGML_LOG_INFO("QWEN35_XS_%s_HIT rows=%lld k=%lld cols=%lld upq8=%d\n", name, (long long) nrows,
                    (long long) (nkb*QK_K), (long long) ncols, int(gate != nullptr));
        }
    };
    const auto prefetch_dm = [&](ggml_kperf entry) {
        if (t.J != 128 || t.tail || ncols % 128 != 0 || !ggml_kperf_on(entry)) {
            return false;
        }
        if (ggml_kperf_trace(entry)) {
            GGML_LOG_INFO("QWEN35_XS_DM%d_HIT rows=%lld k=%lld cols=%lld upq8=%d\n", type == GGML_TYPE_Q4_K ? 4 : 5,
                (long long) nrows, (long long) (nkb*QK_K), (long long) ncols, int(gate != nullptr));
        }
        return true;
    };
    const auto launch_edge = [&](auto tag, auto mode, auto partial) {
        constexpr ggml_type quant = decltype(tag)::value;
        constexpr bool up = decltype(mode)::value;
        constexpr bool check_cols = decltype(partial)::value;
        GGML_ASSERT(p.route != edge::regular && p.prefix >= 0 && tail != 0);
        if (p.compact && ggml_kperf_trace(GGML_KPERF_QWEN35_XS_SHORT)) {
            GGML_LOG_INFO("QWEN35_XS_SHORT_HIT type=%s rows=%lld k=%lld cols=%lld prefix=%d tail=%lld upq8=%d d4=%d\n",
                    ggml_type_name(quant), (long long) nrows, (long long) (nkb*QK_K), (long long) ncols,
                    p.prefix*128, (long long) ncols - p.prefix*128, int(up), int(d4));
        }
        // A zero tile count means automatic grid size to the launchers. Never pass it for an empty prefix.
        if (p.prefix != 0) {
            if constexpr (quant == GGML_TYPE_Q4_K) {
                if (p.fast) {
                    mmq_kquant_xs_launch<quant, 4, 32, false, false, up, false, true>(x, y, dst, nrows, stride_row_x, ncols, stride_col_dst, nkb, p.group, stream, gate, d4, p.prefix);
                } else {
                    mmq_kquant_xs_launch<quant, 4, 32, false, false, up>(x, y, dst, nrows, stride_row_x, ncols, stride_col_dst, nkb, p.group, stream, gate, d4, p.prefix);
                }
            } else if constexpr (quant == GGML_TYPE_Q5_K) {
                qwen35_xs::launch<quant>(x, y, dst, nrows, ncols, nkb, p.group, stream, nullptr, false, p.prefix);
            } else {
                // Retain J64 arithmetic on the complete Q6_K tiles too.
                mmq_kquant_xs_launch<quant, 4, 32, false, false>(x, y, dst, nrows, stride_row_x, ncols, stride_col_dst, nkb, p.group, stream, nullptr, false, p.prefix);
            }
            CUDA_CHECK(cudaGetLastError());
            if (quant != GGML_TYPE_Q6_K && p.fast && tail <= 64) {
                trace_body();
            }
        }
        int width = 0;
        switch (p.route) {
            case edge::share:
            case edge::bal144:
            case edge::bal160:
                xs_share::launch<quant, up>(x, y, dst, nrows, ncols, nkb, stream, gate, d4);
                trace_share();
                width = p.route == edge::bal144 ? 144 : p.route == edge::bal160 ? 160 : 128 + tail;
                break;
            case edge::j32:
                mmq_kquant_xs_launch<quant, 2, 16, false, true, up, true>(x, y, dst, nrows, stride_row_x, ncols, stride_col_dst, nkb, 0, stream, gate, d4, 1);
                if constexpr (quant == GGML_TYPE_Q6_K) {
                    if (ggml_kperf_trace(GGML_KPERF_QWEN35_XS_EDGE6)) {
                        GGML_LOG_INFO("QWEN35_XS_EDGE6_HIT rows=%lld k=%lld cols=%lld\n", (long long) nrows, (long long) (nkb*QK_K), (long long) ncols);
                    }
                } else {
                    trace_narrow();
                }
                width = 32;
                break;
            case edge::j48:
                xs_wide::launch<quant, 3, up, quant != GGML_TYPE_Q6_K>(x, y, dst, nrows, ncols, nkb, stream, gate, d4);
                trace_wide(48);
                width = 48;
                break;
            case edge::j64:
                if constexpr (quant == GGML_TYPE_Q6_K) {
                    xs_wide::launch<quant, 4>(x, y, dst, nrows, ncols, nkb, stream);
                    trace_wide(64);
                } else {
                    mmq_kquant_xs_launch<quant, 4, 16, false, !up || check_cols, up, true>(x, y, dst, nrows, stride_row_x, ncols, stride_col_dst, nkb, 0, stream, gate, d4, 1);
                }
                width = 64;
                break;
            case edge::dots:
            case edge::stripe:
                if constexpr (quant != GGML_TYPE_Q6_K) {
                    xs_fringe::launch<quant, up>(x, y, dst, nrows, ncols, nkb, stream, gate, d4);
                    trace_extension();
                    width = tail;
                } else {
                    GGML_ABORT("invalid Q6_K fringe");
                }
                break;
            case edge::j96:
                if constexpr (quant != GGML_TYPE_Q6_K) {
                    if (quant == GGML_TYPE_Q4_K && tail <= 80) {
                        xs_wide::launch<GGML_TYPE_Q4_K, 6, up>(x, y, dst, nrows, ncols, nkb, stream, gate, d4);
                    } else {
                        xs_wide::launch<quant, 6, up, true>(x, y, dst, nrows, ncols, nkb, stream, gate, d4);
                    }
                    trace_wide(96);
                } else {
                    GGML_ABORT("invalid Q6_K split");
                }
                break;
            case edge::whole:
                if constexpr (quant != GGML_TYPE_Q4_K) {
                    xs_wide::launch<quant, 4, false, false, true>(x, y, dst, nrows, ncols, nkb, stream);
                    trace_wide(128);
                } else {
                    GGML_ABORT("invalid Q4_K grid");
                }
                break;
            case edge::regular:
                GGML_ABORT("missing edge");
        }
        if (quant == GGML_TYPE_Q4_K && tail <= 64 && ggml_kperf_trace(GGML_KPERF_QWEN35_XS_SPLIT)) {
            GGML_LOG_INFO("QWEN35_XS_SPLIT_HIT rows=%lld cols=%lld body=%d J=128 group=%d tail=%lld J=%d group=0 upq8=%d\n",
                    (long long) nrows, (long long) ncols, p.prefix*128, p.group, (long long) ncols - p.prefix*128, width, int(up));
        }
    };
    switch (type) {
        case GGML_TYPE_Q4_K: {
            const auto launch = [&](auto mode, auto partial) {
                constexpr bool upq8 = decltype(mode)::value;
                constexpr bool check_cols = decltype(partial)::value;
                if constexpr (upq8) {
                    GGML_ASSERT(stride_col_dst == nrows && nrows % QK8_1_MMQ == 0 && ggml_cuda_mmq_xs_upq8_width(ncols));
                    GGML_ASSERT(t.tail ? t.J == 128 && t.tail == ncols % 128 && t.tail <= 64 : check_cols || ncols % t.J == 0);
                }
                if (p.route != edge::regular) {
                    launch_edge(std::integral_constant<ggml_type, GGML_TYPE_Q4_K>{}, mode, partial);
                } else if (t.J == 64) {
                    mmq_kquant_xs_launch<GGML_TYPE_Q4_K, 4, 16, false, !upq8 || check_cols, upq8>(x, y, dst, nrows, stride_row_x, ncols, stride_col_dst, nkb, t.G, stream, gate, d4);
                } else if (prefetch_dm(GGML_KPERF_QWEN35_XS_DM4)) {
                    if (full && packed) {
                        qwen35_xs::launch<GGML_TYPE_Q4_K, upq8>(packed, y, dst, nrows, ncols, nkb, t.G, stream, gate, d4);
                        trace(GGML_KPERF_QWEN35_XS_PACK, "PACK");
                    } else {
                        mmq_kquant_xs_launch<GGML_TYPE_Q4_K, 4, 32, false, false, upq8, false, true>(x, y, dst, nrows, stride_row_x, ncols, stride_col_dst, nkb, t.G, stream, gate, d4);
                    }
                } else {
                    mmq_kquant_xs_launch<GGML_TYPE_Q4_K, 4, 32, false, check_cols, upq8>(x, y, dst, nrows, stride_row_x, ncols, stride_col_dst, nkb, t.G, stream, gate, d4);
                }
            };
            if (gate && ncols % 64 != 0) {
                launch(std::true_type{}, std::true_type{});
            } else if (gate) {
                launch(std::true_type{}, std::false_type{});
            } else {
                launch(std::false_type{}, std::false_type{});
            }
        } break;
        case GGML_TYPE_Q5_K:
            if (p.route != edge::regular) {
                launch_edge(std::integral_constant<ggml_type, GGML_TYPE_Q5_K>{}, std::false_type{}, std::true_type{});
            } else if (t.J == 64) {
                mmq_kquant_xs_launch<GGML_TYPE_Q5_K, 4, 16, false, true>(x, y, dst, nrows, stride_row_x, ncols, stride_col_dst, nkb, t.G, stream);
            } else if (prefetch_dm(GGML_KPERF_QWEN35_XS_DM5)) {
                if (full && ggml_kperf_on(GGML_KPERF_QWEN35_XS_ROLL5)) {
                    qwen35_xs::launch<GGML_TYPE_Q5_K>(x, y, dst, nrows, ncols, nkb, t.G, stream);
                    trace(GGML_KPERF_QWEN35_XS_ROLL5, "ROLL5");
                } else {
                    mmq_kquant_xs_launch<GGML_TYPE_Q5_K, 8, 16, false, false, false, false, true>(x, y, dst, nrows, stride_row_x, ncols, stride_col_dst, nkb, t.G, stream);
                }
            } else {
                mmq_kquant_xs_launch<GGML_TYPE_Q5_K, 8, 16, false, false>(x, y, dst, nrows, stride_row_x, ncols, stride_col_dst, nkb, t.G, stream);
            }
            break;
        case GGML_TYPE_Q6_K:
            if (p.route != edge::regular) {
                launch_edge(std::integral_constant<ggml_type, GGML_TYPE_Q6_K>{}, std::false_type{}, std::true_type{});
            } else if (t.J == 64) {
                mmq_kquant_xs_launch<GGML_TYPE_Q6_K, 4, 16, false, false>(x, y, dst, nrows, stride_row_x, ncols, stride_col_dst, nkb, t.G, stream);
            } else if (full && ggml_kperf_on(GGML_KPERF_QWEN35_XS_VEC6)) {
                qwen35_xs::launch<GGML_TYPE_Q6_K>(x, y, dst, nrows, ncols, nkb, t.G, stream);
                trace(GGML_KPERF_QWEN35_XS_VEC6, "VEC6");
            } else {
                mmq_kquant_xs_launch<GGML_TYPE_Q6_K, 4, 32, true, false>(x, y, dst, nrows, stride_row_x, ncols, stride_col_dst, nkb, t.G, stream);
            }
            break;
        default:
            GGML_ABORT("fatal error");
    }
}
#endif // defined(GGML_USE_HIP) && defined(GGML_HIP_GFX1103_FAST)
