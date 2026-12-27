#pragma once

// Include after qwen35-xs.cuh. The last 128 WMMA columns and the extra DOT or WMMA columns read the same X tile.
namespace xs_share {

template<ggml_type type>
static __device__ __forceinline__ void add(float & sum, int scale, int ds, int dot) {
    if constexpr (type == GGML_TYPE_Q6_K) {
        sum += (float(dot)*__int_as_float(scale))*__int_as_float(ds);
    } else {
        half2 dm, y;
        __builtin_memcpy(&dm, &scale, sizeof(dm));
        __builtin_memcpy(&y, &ds, sizeof(y));
        const float2 a = __half22float2(dm);
        const float2 b = __half22float2(y);
        sum += a.x*b.x*dot;
        sum += a.y*b.y;
    }
}

// A complete wave writes 32 consecutive rows. The reduction of quantized bytes is an integer sum.
template<bool up>
static __device__ __forceinline__ void write(float sum, const float * gate, void * dst, int m, int n, int row, int col, bool d4) {
    if constexpr (up) {
        const float v = ggml_cuda_op_silu_single(gate[size_t(col)*m + row])*sum;
        float amax = fabsf(v);
#pragma unroll
        for (int i = 16; i > 0; i >>= 1) {
            amax = fmaxf(amax, __shfl_xor(amax, i, WARP_SIZE));
        }
        const float inv = amax == 0.0f ? 0.0f : 127.0f/amax;
        const int8_t q = roundf(v*inv);
        int total = int(q);
        if (!d4) {
#pragma unroll
            for (int i = 16; i > 0; i >>= 1) {
                total += __shfl_xor(total, i, WARP_SIZE);
            }
        }
        block_q8_1_mmq & b = ((block_q8_1_mmq *) dst)[size_t(row/QK8_1_MMQ)*n + col];
        b.qs[row%QK8_1_MMQ] = q;
        if (row%32 == 0) {
            const float d = amax == 0.0f ? 0.0f : 1.0f/inv;
            if (d4) {
                b.d4[(row%QK8_1_MMQ)/32] = d;
            } else {
                b.ds4[(row%QK8_1_MMQ)/32] = make_half2(d, d*float(total));
            }
        }
    } else {
        ((float *) dst)[size_t(col)*m + row] = sum;
    }
}

template<ggml_type type>
static __device__ __forceinline__ void add_scaled(float & sum, const int * buf, int i, int ds, int dot) {
    const int * scales = buf + 64*mmq_kquant_xs_qs;
    add<type>(sum, scales[i], ds, dot);
}

// The four waves cover disjoint stripes of the same extra columns. A stripe has 16 rows.
template<ggml_type type, int cols, bool short_core = false>
static __device__ __forceinline__ void stripe(const int * buf, const int * y, int n, int start, float * sum) {
    constexpr int words = type == GGML_TYPE_Q6_K ? 4 : 8;
    using tile_a = tile<16, words, int, DATA_LAYOUT_I_MAJOR_MIRRORED>;
    using tile_c = tile<16, 16, int, DATA_LAYOUT_J_MAJOR>;
    const int lane = threadIdx.x%16, h = threadIdx.x/16, rt = threadIdx.y;
    constexpr int units = type == GGML_TYPE_Q6_K ? 1 : (short_core || (type == GGML_TYPE_Q5_K && cols == 2) ? 2 : 4);
#pragma unroll units
    for (int u = 0; u < 32/words; ++u) {
        tile_a b[cols];
        int ds[cols];
#pragma unroll
        for (int c = 0; c < cols; ++c) {
            const int * src = y + min(start + c*16 + lane, n-1)*MMQ_TILE_Y_K;
            __builtin_memcpy(b[c].x, src + 4 + u*words, words*sizeof(int));
            ds[c] = src[u*words/8];
        }
        tile_a a;
        load_ldmatrix(a, buf + rt*16*mmq_kquant_xs_qs + words*u, mmq_kquant_xs_qs);
        alignas(16) int sc[8];
        const int * scale = buf + 64*mmq_kquant_xs_qs + ((u*4+rt)*2+h)*8;
        if constexpr (!short_core) { __builtin_memcpy(sc, scale, sizeof(sc)); }
#pragma unroll
        for (int c = 0; c < cols; ++c) {
            tile_c dot;
            mma(dot, a, b[c]);
#pragma unroll
            for (int l = 0; l < 8; ++l) {
                if constexpr (short_core) {
                    add_scaled<type>(sum[c*8+l], buf, ((u*4+rt)*2+h)*8+l, ds[c], dot.x[l]);
                } else {
                    add<type>(sum[c*8+l], sc[l], ds[c], dot.x[l]);
                }
            }
        }
        __builtin_amdgcn_sched_barrier(0);
    }
}

// For short DOT tails each pair of lanes reduces one row. Larger tails use one or two WMMA stripes per wave.
template<ggml_type type, bool up, int cols>
__launch_bounds__(128) __attribute__((amdgpu_waves_per_eu(4)))
static __global__ void absorb(const char * __restrict__ x, const int * __restrict__ y, const float * __restrict__ gate,
        void * __restrict__ dst, int m, int n, int stride, int ns, bool d4) {
#if defined(AMD_WMMA_AVAILABLE) && defined(RDNA3)
    constexpr int nt = 128, nct = 2, L = nt/64;
    constexpr bool q6 = type == GGML_TYPE_Q6_K;
    constexpr int words = q6 ? 4 : 8;
    constexpr int si = mmq_kquant_xs_stage_ints<type, false>();
    static_assert(!up || type == GGML_TYPE_Q4_K);
    constexpr bool matrix = cols == 16 || cols == 32;
    static_assert(matrix || cols == 1 || cols == 2 || (q6 && cols == 4));
    static_assert(!up || cols <= 16);
    const int t = threadIdx.y*32 + threadIdx.x;
    const int row = blockIdx.x*64, r = t/L;
    const int start = n/128*128;
    const int wave = threadIdx.y, lane = threadIdx.x%16, h = threadIdx.x/16;
    const int col = start - 128 + 32*wave;
    extern __shared__ __align__(16) int ab_lds[];
    float sum[32*nct] = {}, more[matrix ? cols/2 : cols] = {};
    uint32_t offsets[nct];
    mmq_kquant_xs_regs_y<type, nct> b;
    mmq_kquant_xs_raw<type, nt> raw;
    mmq_kquant_xs_load_x<type, nt>(raw, x, row, stride, 0);
#pragma unroll
    for (int c = 0; c < nct; ++c) {
        offsets[c] = uint32_t((col + 16*c + lane)*MMQ_TILE_Y_K*sizeof(int));
#pragma unroll
        for (int u = 0; u < (q6 ? 32/words : 2); ++u) {
            if constexpr (!q6) {
                qwen35_xs::roll_load(b, y, offsets, n, 0, u, c);
            } else {
                mmq_kquant_xs_load_y<type, nct>(b, y, offsets, n, 0, u, c);
            }
        }
    }
    mmq_kquant_xs_store_x<type, nt, false>(raw, ab_lds, 0);
    __syncthreads();
#pragma unroll 1
    for (int s = 0; s < ns; ++s) {
        const int sn = min(s+1, ns-1);
        const int * buf = ab_lds + (s%2)*si;
        // Keep the next address live earlier for WMMA stripes, but not for DOT.
        int * next = matrix ? ab_lds + ((s+1)%2)*si : nullptr;
        mmq_kquant_xs_load_x<type, nt>(raw, x, row, stride, sn);
        if constexpr (!q6) {
            qwen35_xs::roll_compute<type>(buf, b, sum, y, offsets, n, s, sn);
        } else {
            mmq_kquant_xs_compute<type, nct, false, false>(buf, b, sum, y, offsets, n, sn);
        }
        // Keep the WMMA accumulators in place across the extra columns, then release the prefetched X.
#pragma unroll
        for (int i = 0; i < 32*nct; ++i) { asm volatile("" : "+v"(sum[i])); }
        __builtin_amdgcn_sched_barrier(0);
        mmq_kquant_xs_store_x<type, nt, false>(raw, matrix ? next : ab_lds + ((s+1)%2)*si, sn);
        __builtin_amdgcn_sched_barrier(0);
        if constexpr (matrix) {
            stripe<type, cols/16>(buf, y + size_t(s)*n*MMQ_TILE_Y_K, n, start, more);
        } else {
            constexpr int dot_unroll = q6 ? 1 : 4;
#pragma unroll dot_unroll
            for (int u = 0; u < 32/words; ++u) {
                const int scale = buf[64*mmq_kquant_xs_qs + mmq_kquant_xs_sc_index(u, r)];
#pragma unroll
                for (int j = 0; j < cols; ++j) {
                    const int * v = y + (size_t(s)*n + min(start+j, n-1))*MMQ_TILE_Y_K;
                    int a = 0;
#pragma unroll
                    for (int i = 0; i < words/L; ++i) {
                        const int e = u*words + i*L + t%L;
                        a = ggml_cuda_dp4a(buf[r*mmq_kquant_xs_qs+e], v[4+e], a);
                    }
#pragma unroll
                    for (int i = L/2; i > 0; i >>= 1) { a += __shfl_xor(a, i, WARP_SIZE); }
                    add<type>(more[j], scale, v[u*words/8], a);
                }
            }
        }
        __syncthreads();
    }
    if constexpr (up) {
        mmq_kquant_xs_write_up<nct, matrix, true>(sum, (float *) ab_lds, gate, (block_q8_1_mmq *) dst, row, col, m, n, d4, true);
        __syncthreads();
        // Reuse the transpose space only after all full-column outputs have consumed it.
        float * scratch = (float *) ab_lds;
        if constexpr (matrix) {
            // Each scale spans two stripes. Publish all rows before quantizing a complete group of 32.
#pragma unroll
            for (int l = 0; l < 8; ++l) {
                scratch[lane*mmq_kquant_xs_up_stride + wave*16 + 2*l+h] = more[l];
            }
            __syncthreads();
            const int i = (wave%2)*32 + threadIdx.x;
            for (int j = wave/2; j < n-start; j += 2) {
                write<true>(scratch[j*mmq_kquant_xs_up_stride+i], gate, dst, m, n, row+i, start+j, d4);
            }
        } else {
#pragma unroll
            for (int j = 0; j < cols; ++j) {
                if (t%L == 0) { scratch[j*64+r] = more[j]; }
            }
            __syncthreads();
            if (t < 64) {
#pragma unroll
                for (int j = 0; j < cols; ++j) {
                    if (start+j < n) { write<true>(scratch[j*64+t], gate, dst, m, n, row+t, start+j, d4); }
                }
            }
        }
    } else if constexpr (matrix) {
        // Separate store orders preserve the register schedules of both specializations.
#pragma unroll
        for (int rt = 0; rt < 4; ++rt) {
#pragma unroll
            for (int c = 0; c < 2; ++c) {
#pragma unroll
                for (int l = 0; l < 8; ++l) {
                    write<false>(sum[(rt*2+c)*8+l], gate, dst, m, n, row+16*rt+2*l+h, col+16*c+lane, d4);
                }
            }
        }
#pragma unroll
        for (int c = 0; c < cols/16; ++c) {
            const int j = start + c*16 + lane;
            if (j >= n) { continue; }
#pragma unroll
            for (int l = 0; l < 8; ++l) {
                write<false>(more[c*8+l], gate, dst, m, n, row+16*wave+2*l+h, j, d4);
            }
        }
    } else {
#pragma unroll
        for (int c = 0; c < nct; ++c) {
#pragma unroll
            for (int rt = 0; rt < 4; ++rt) {
#pragma unroll
                for (int l = 0; l < 8; ++l) {
                    write<false>(sum[(rt*nct+c)*8+l], gate, dst, m, n, row+rt*16+2*l+threadIdx.x/16, col+c*16+threadIdx.x%16, d4);
                }
            }
        }
        if (t%L == 0) {
#pragma unroll
            for (int j = 0; j < cols; ++j) {
                if (start+j < n) { write<false>(more[j], gate, dst, m, n, row+r, start+j, d4); }
            }
        }
    }
#else
    GGML_UNUSED_VARS(x, y, gate, dst, m, n, stride, ns, d4);
    NO_DEVICE_CODE;
#endif
}

template<ggml_type type, bool up = false>
static void launch(const char * x, const int * y, void * out, int m, int n, int nkb, cudaStream_t stream,
        const float * gate = nullptr, bool d4 = false) {
    constexpr int lds = 2*mmq_kquant_xs_stage_ints<type, false>();
    static_assert(!up || (4*16*mmq_kquant_xs_up_stride <= lds && 2*64 <= lds));
    const int stride = nkb*sizeof(typename mmq_kquant_xs_traits<type>::block);
    const int rem = n%128;
    GGML_ASSERT(n/128 >= 3 && rem >= 1 && rem <= (up ? 16 : 32) && m%128 == 0 && up == bool(gate));
    const auto run = [&](auto width) {
        absorb<type, up, decltype(width)::value><<<m/64, dim3(32, 4), lds*sizeof(int), stream>>>(
                x, y, gate, out, m, n, stride, 2*nkb, d4);
    };
    if constexpr (type == GGML_TYPE_Q6_K) {
        if (rem == 3 || rem == 4) { run(std::integral_constant<int, 4>{}); return; }
    }
    if (rem == 1) {
        run(std::integral_constant<int, 1>{});
    } else if (rem == 2) {
        run(std::integral_constant<int, 2>{});
    } else if (rem <= 16) {
        run(std::integral_constant<int, 16>{});
    } else if constexpr (!up) {
        run(std::integral_constant<int, 32>{});
    }
}

} // namespace xs_share
