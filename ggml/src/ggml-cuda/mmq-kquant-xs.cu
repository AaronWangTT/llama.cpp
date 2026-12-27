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
    const bool short_edge = full_rows && ncols/128 >= 3 && tail > 0 && tail <= 64;
    const bool wide = full_rows && ncols/128 >= 3 && tail > 32 && ggml_kperf_on(GGML_KPERF_QWEN35_XS_WIDE);
    // With three full tiles, absorbing one leaves a two-tile prefix that needs enough row blocks.
    const int dot_limit = type == GGML_TYPE_Q6_K ? 4 : 2;
    const bool enough_rows = nrows/mmq_kquant_xs_I >= 32;
    const bool enough_tiles = ncols/128 >= 4;
    const bool bal144 = short_edge && tail > dot_limit && tail <= 16 && (enough_tiles || enough_rows) &&
            ggml_kperf_on(GGML_KPERF_QWEN35_XS_BAL144);
    // J160 needs both kinds of parallelism. Keep fused UPQ8 and mid-width Q4/Q6 tails on J32.
    const bool bal160 = short_edge && tail >= (type == GGML_TYPE_Q5_K ? 17 : 25) && tail <= 32 &&
            enough_tiles && enough_rows && !gate && ggml_kperf_on(GGML_KPERF_QWEN35_XS_BAL160);
    const bool share = bal144 || bal160 || (short_edge && tail <= dot_limit && (enough_tiles || enough_rows) &&
            ggml_kperf_on(GGML_KPERF_QWEN35_XS_SHARE));
    const auto trace_share = [&]() {
        if (bal144 || bal160) {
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
    // Keep very short row grids on their old paths. The extended four-wave tail needs fewer rows than six waves.
    const bool extend = wide && type != GGML_TYPE_Q6_K && nrows/mmq_kquant_xs_I >= 16;
    const bool dots = extend && (tail <= 34 || tail == 65 || tail == 66) && ggml_kperf_on(GGML_KPERF_QWEN35_XS_DOTS);
    const bool stripe = extend && tail >= 67 && tail <= 96 && ggml_kperf_on(GGML_KPERF_QWEN35_XS_STRIPE);
    const auto trace_extension = [&]() {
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
    switch (type) {
        case GGML_TYPE_Q4_K: {
            const auto launch = [&](auto mode, auto partial) {
                constexpr bool upq8 = decltype(mode)::value;
                constexpr bool check_cols = decltype(partial)::value;
                if constexpr (upq8) {
                    GGML_ASSERT(stride_col_dst == nrows && nrows % QK8_1_MMQ == 0 && ggml_cuda_mmq_xs_upq8_width(ncols));
                    GGML_ASSERT(t.tail ? t.J == 128 && t.tail == ncols % 128 && t.tail <= 64 : check_cols || ncols % t.J == 0);
                }
                if (t.tail) {
                    const bool fast = ggml_kperf_on(GGML_KPERF_QWEN35_XS_BODY) && ggml_kperf_on(GGML_KPERF_QWEN35_XS_DM4);
                    const bool narrow = fast && short_edge && tail <= 32 && ggml_kperf_on(GGML_KPERF_QWEN35_XS_NARROW);
                    const bool shared = narrow && share;
                    const int body = ncols - t.tail - (shared ? 128 : 0);
                    const bool tail48 = fast && wide && tail <= 48;
                    if (fast) {
                        mmq_kquant_xs_launch<GGML_TYPE_Q4_K, 4, 32, false, false, upq8, false, true>(x, y, dst, nrows, stride_row_x, ncols, stride_col_dst, nkb, t.G, stream, gate, d4, body/128);
                        trace_body();
                    } else {
                        mmq_kquant_xs_launch<GGML_TYPE_Q4_K, 4, 32, false, false, upq8>(x, y, dst, nrows, stride_row_x, ncols, stride_col_dst, nkb, t.G, stream, gate, d4, body/128);
                    }
                    CUDA_CHECK(cudaGetLastError());
                    if (shared) {
                        xs_share::launch<GGML_TYPE_Q4_K, upq8>(x, y, dst, nrows, ncols, nkb, stream, gate, d4);
                        trace_share();
                    } else if (narrow) {
                        mmq_kquant_xs_launch<GGML_TYPE_Q4_K, 2, 16, false, true, upq8, true>(x, y, dst, nrows, stride_row_x, ncols, stride_col_dst, nkb, 0, stream, gate, d4, 1);
                        trace_narrow();
                    } else if (tail48 && dots) {
                        xs_fringe::launch<GGML_TYPE_Q4_K, upq8>(x, y, dst, nrows, ncols, nkb, stream, gate, d4);
                        trace_extension();
                    } else if (tail48) {
                        xs_wide::launch<GGML_TYPE_Q4_K, 3, upq8, true>(x, y, dst, nrows, ncols, nkb, stream, gate, d4);
                        trace_wide(48);
                    } else {
                        mmq_kquant_xs_launch<GGML_TYPE_Q4_K, 4, 16, false, !upq8 || check_cols, upq8, true>(x, y, dst, nrows, stride_row_x, ncols, stride_col_dst, nkb, 0, stream, gate, d4, 1);
                    }
                    if (ggml_kperf_trace(GGML_KPERF_QWEN35_XS_SPLIT)) {
                        GGML_LOG_INFO("QWEN35_XS_SPLIT_HIT rows=%lld cols=%lld body=%d J=128 group=%d tail=%d J=%d group=0 upq8=%d\n",
                            (long long) nrows, (long long) ncols, body, t.G, int(ncols - body),
                            shared ? (bal144 ? 144 : bal160 ? 160 : 128 + tail) : narrow ? 32 : tail48 ? (dots ? tail : 48) : 64, int(upq8));
                    }
                } else if (t.J == 64) {
                    mmq_kquant_xs_launch<GGML_TYPE_Q4_K, 4, 16, false, !upq8 || check_cols, upq8>(x, y, dst, nrows, stride_row_x, ncols, stride_col_dst, nkb, t.G, stream, gate, d4);
                } else if (wide && tail > 64 && tail <= 96 && (enough_rows || dots || stripe) &&
                           ggml_kperf_on(GGML_KPERF_QWEN35_XS_SPLIT) && ggml_kperf_on(GGML_KPERF_QWEN35_XS_BODY) && ggml_kperf_on(GGML_KPERF_QWEN35_XS_DM4)) {
                    // Below 32 row tiles allow only the extended four-wave path, not the wider six-wave grid.
                    mmq_kquant_xs_launch<GGML_TYPE_Q4_K, 4, 32, false, false, upq8, false, true>(x, y, dst, nrows, stride_row_x, ncols, stride_col_dst, nkb, t.G, stream, gate, d4, ncols/128);
                    CUDA_CHECK(cudaGetLastError());
                    if (dots || stripe) {
                        xs_fringe::launch<GGML_TYPE_Q4_K, upq8>(x, y, dst, nrows, ncols, nkb, stream, gate, d4);
                        trace_extension();
                    } else {
                        if (tail <= 80) {
                            xs_wide::launch<GGML_TYPE_Q4_K, 6, upq8>(x, y, dst, nrows, ncols, nkb, stream, gate, d4);
                        } else {
                            xs_wide::launch<GGML_TYPE_Q4_K, 6, upq8, true>(x, y, dst, nrows, ncols, nkb, stream, gate, d4);
                        }
                        trace_wide(96);
                    }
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
            // as Q4_K, but 128 columns with 8 warps of 16 (4 warps of 32 spill)
            if (t.J == 64 && short_edge &&
                    ggml_kperf_on(GGML_KPERF_QWEN35_XS_BODY) && ggml_kperf_on(GGML_KPERF_QWEN35_XS_ROLL5)) {
                // Keep the original pitch even when the last complete tile moves to the tail launch.
                const bool narrow = tail <= 32 && ggml_kperf_on(GGML_KPERF_QWEN35_XS_NARROW);
                const bool shared = narrow && share;
                qwen35_xs::launch<GGML_TYPE_Q5_K>(x, y, dst, nrows, ncols, nkb, 2, stream, nullptr, false, ncols/128 - int(shared));
                CUDA_CHECK(cudaGetLastError());
                if (shared) {
                    xs_share::launch<GGML_TYPE_Q5_K>(x, y, dst, nrows, ncols, nkb, stream);
                    trace_share();
                } else if (narrow) {
                    mmq_kquant_xs_launch<GGML_TYPE_Q5_K, 2, 16, false, true, false, true>(x, y, dst, nrows, stride_row_x, ncols, stride_col_dst, nkb, 0, stream, nullptr, false, 1);
                    trace_narrow();
                } else if (dots) {
                    xs_fringe::launch<GGML_TYPE_Q5_K>(x, y, dst, nrows, ncols, nkb, stream);
                    trace_extension();
                } else if (wide && tail <= 48) {
                    xs_wide::launch<GGML_TYPE_Q5_K, 3, false, true>(x, y, dst, nrows, ncols, nkb, stream);
                    trace_wide(48);
                } else {
                    mmq_kquant_xs_launch<GGML_TYPE_Q5_K, 4, 16, false, true, false, true>(x, y, dst, nrows, stride_row_x, ncols, stride_col_dst, nkb, 0, stream, nullptr, false, 1);
                }
                trace_body();
            } else if (t.J == 64) {
                mmq_kquant_xs_launch<GGML_TYPE_Q5_K, 4, 16, false, true>(x, y, dst, nrows, stride_row_x, ncols, stride_col_dst, nkb, t.G, stream);
            } else if (wide && tail > 64 && ggml_kperf_on(GGML_KPERF_QWEN35_XS_BODY) && ggml_kperf_on(GGML_KPERF_QWEN35_XS_ROLL5)) {
                if (tail <= 96) {
                    qwen35_xs::launch<GGML_TYPE_Q5_K>(x, y, dst, nrows, ncols, nkb, t.G, stream);
                    CUDA_CHECK(cudaGetLastError());
                    if (dots || stripe) {
                        xs_fringe::launch<GGML_TYPE_Q5_K>(x, y, dst, nrows, ncols, nkb, stream);
                        trace_extension();
                    } else {
                        xs_wide::launch<GGML_TYPE_Q5_K, 6, false, true>(x, y, dst, nrows, ncols, nkb, stream);
                        trace_wide(96);
                    }
                } else {
                    xs_wide::launch<GGML_TYPE_Q5_K, 4, false, false, true>(x, y, dst, nrows, ncols, nkb, stream);
                    trace_wide(128);
                }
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
            // 128 columns: 4 warps of 32 with the biased accumulator; 64 columns: 4 warps of 16 with float(C)*s
            if (t.J == 64 && short_edge && tail <= 32 && ggml_kperf_on(GGML_KPERF_QWEN35_XS_EDGE6)) {
                // Retain the J64 arithmetic on both launches, including the complete 128-column tiles.
                mmq_kquant_xs_launch<GGML_TYPE_Q6_K, 4, 32, false, false>(x, y, dst, nrows, stride_row_x, ncols, stride_col_dst, nkb, 2, stream, nullptr, false, ncols/128 - int(share));
                CUDA_CHECK(cudaGetLastError());
                if (share) {
                    xs_share::launch<GGML_TYPE_Q6_K>(x, y, dst, nrows, ncols, nkb, stream);
                    trace_share();
                    break;
                }
                mmq_kquant_xs_launch<GGML_TYPE_Q6_K, 2, 16, false, true, false, true>(x, y, dst, nrows, stride_row_x, ncols, stride_col_dst, nkb, 0, stream, nullptr, false, 1);
                if (ggml_kperf_trace(GGML_KPERF_QWEN35_XS_EDGE6)) {
                    GGML_LOG_INFO("QWEN35_XS_EDGE6_HIT rows=%lld k=%lld cols=%lld\n", (long long) nrows, (long long) (nkb*QK_K), (long long) ncols);
                }
            } else if (wide && t.J == 64 && tail <= 64 && (nrows/mmq_kquant_xs_I)*(ncols/128) >= 96) {
                // A small grid cannot amortize the extra launch. Count complete body tiles, not just columns.
                mmq_kquant_xs_launch<GGML_TYPE_Q6_K, 4, 32, false, false>(x, y, dst, nrows, stride_row_x, ncols, stride_col_dst, nkb, 2, stream, nullptr, false, ncols/128);
                CUDA_CHECK(cudaGetLastError());
                if (tail <= 48) {
                    xs_wide::launch<GGML_TYPE_Q6_K, 3>(x, y, dst, nrows, ncols, nkb, stream);
                    trace_wide(48);
                } else {
                    xs_wide::launch<GGML_TYPE_Q6_K, 4>(x, y, dst, nrows, ncols, nkb, stream);
                    trace_wide(64);
                }
            } else if (wide && t.J == 128 && tail > 64 && ggml_kperf_on(GGML_KPERF_QWEN35_XS_VEC6)) {
                xs_wide::launch<GGML_TYPE_Q6_K, 4, false, false, true>(x, y, dst, nrows, ncols, nkb, stream);
                trace_wide(128);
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
