#pragma once

// Each wave computes 64x16. Use the same X stage for one or two extra DOT columns or 16-row WMMA stripes.
namespace xs_fringe {

template<ggml_type type, int waves, int cols>
static __device__ __forceinline__ void dots(const int * buf, const int * y, int n, int start, float * more) {
    constexpr int lanes = waves/2;
    const int t = threadIdx.y*32 + threadIdx.x, row = t/lanes;
#pragma unroll
    for (int u = 0; u < 4; ++u) {
#pragma unroll
        for (int j = 0; j < cols; ++j) {
            const int * v = y + min(start+j, n-1)*MMQ_TILE_Y_K;
            int a = 0;
#pragma unroll
            for (int l = 0; l < 8/lanes; ++l) {
                const int k = u*8 + l*lanes + t%lanes;
                a = ggml_cuda_dp4a(buf[row*mmq_kquant_xs_qs + k], v[4+k], a);
            }
            if constexpr (lanes == 2) { a += __shfl_xor(a, 1, WARP_SIZE); }
            xs_share::add_scaled<type>(more[j], buf, mmq_kquant_xs_sc_index(u, row), v[u], a);
        }
    }
}

// Publish the WMMA row stripes before recombining pairs of stripes into 32-row quantization groups.
template<bool up, int waves, int cols>
static __device__ __forceinline__ void write_stripes(const float * more, float * scratch, const float * gate, void * out,
        int m, int n, int row, int start, bool d4) {
    constexpr int rows = 4/waves;
    const int wave = threadIdx.y, lane = threadIdx.x%16, h = threadIdx.x/16;
#pragma unroll
    for (int r = 0; r < rows; ++r) {
#pragma unroll
        for (int c = 0; c < cols; ++c) {
            const int j = 16*c + lane;
#pragma unroll
            for (int l = 0; l < 8; ++l) {
                const int i = (wave*rows+r)*16 + 2*l + h;
                const float val = more[(r*cols+c)*8+l];
                if constexpr (up) { scratch[j*mmq_kquant_xs_up_stride+i] = val; }
                else if (start+j < n) { xs_share::write<false>(val, gate, out, m, n, row+i, start+j, d4); }
            }
        }
    }
    if constexpr (up) {
        __syncthreads();
        const int i = (wave%2)*32 + threadIdx.x;
        for (int j = wave/2; j < min(cols*16, n-start); j += waves/2) {
            xs_share::write<true>(scratch[j*mmq_kquant_xs_up_stride+i], gate, out, m, n, row+i, start+j, d4);
        }
    }
}

template<ggml_type type, bool up, int waves, int extra>
__launch_bounds__(32*waves) __attribute__((amdgpu_waves_per_eu(4)))
static __global__ void fringe(const char * __restrict__ x, const int * __restrict__ y, const float * __restrict__ gate,
        void * __restrict__ out, int m, int n, int stride, int ns, bool d4) {
#if defined(AMD_WMMA_AVAILABLE) && defined(RDNA3)
    constexpr bool matrix = extra >= 16;
    constexpr int nt = 32*waves, lanes = waves/2, si = mmq_kquant_xs_stage_ints<type, false>();
    static_assert(type == GGML_TYPE_Q4_K || (!up && type == GGML_TYPE_Q5_K));
    static_assert((waves == 2 || waves == 4) && (extra == 1 || extra == 2 || (waves == 4 && (extra == 16 || extra == 32))));
    static_assert(2*si >= waves*16*mmq_kquant_xs_up_stride && 2*si >= extra*mmq_kquant_xs_up_stride);
    const int w = threadIdx.y, t = 32*w + threadIdx.x, lane = threadIdx.x%16, h = threadIdx.x/16;
    const int row = blockIdx.y*64, base = n/128*128, col = base + w*16, start = base + waves*16;
    extern __shared__ __align__(16) int fringe_lds[];
    // Keep the loader predicate: dropping it raises live ranges enough to spill on Q5_K.
    const bool load = w < waves;
    mmq_kquant_xs_raw<type, nt> r;
    const auto read = [&](int s) {
        if (!load) { return; }
        mmq_kquant_xs_load_x<type, nt>(r, x, row, stride, s);
    };
    const auto stage = [&](int s, int i) {
        if (!load) { return; }
        mmq_kquant_xs_store_x<type, nt, false>(r, fringe_lds + i*si, s);
    };
    float sum[32] = {}, more[matrix ? extra/2 : extra] = {};
    const uint32_t off[1] = { uint32_t(min(col+lane, n-1)*MMQ_TILE_Y_K*sizeof(int)) };
    mmq_kquant_xs_regs_y<type, 1> b;
    read(0);
#pragma unroll
    for (int u = 0; u < 4; ++u) { mmq_kquant_xs_load_y<type, 1>(b, y, off, n, 0, u, 0); }
    stage(0, 0);
    __syncthreads();
#pragma unroll 1
    for (int s = 0; s < ns; ++s) {
        const int sn = min(s+1, ns-1);
        const int * buf = fringe_lds + (s%2)*si;
        read(sn);
        mmq_kquant_xs_compute<type, 1, false, true>(buf, b, sum, y, off, n, sn);
        stage(sn, (s+1)%2);
        if constexpr (matrix) {
            xs_share::stripe<type, extra/16, true>(buf, y + size_t(s)*n*MMQ_TILE_Y_K, n, start, more);
        } else {
            if (load) { dots<type, waves, extra>(buf, y + size_t(s)*n*MMQ_TILE_Y_K, n, start, more); }
        }
        __syncthreads();
    }
    float * scratch = (float *) fringe_lds;
    if constexpr (up) {
        mmq_kquant_xs_write_up<1, false, true>(sum, scratch, gate, (block_q8_1_mmq *) out, row, col, m, n, d4, true);
        __syncthreads();
    } else if (col+lane < n) {
#pragma unroll
        for (int rt = 0; rt < 4; ++rt) {
#pragma unroll
            for (int l = 0; l < 8; ++l) {
                xs_share::write<false>(sum[rt*8+l], gate, out, m, n, row+rt*16+2*l+h, col+lane, d4);
            }
        }
    }
    if constexpr (matrix) {
        write_stripes<up, waves, extra/16>(more, scratch, gate, out, m, n, row, start, d4);
    } else if constexpr (up) {
#pragma unroll
        for (int j = 0; j < extra; ++j) {
            if (load && t%lanes == 0) { scratch[j*64+t/lanes] = more[j]; }
        }
        __syncthreads();
        if (t < 64) {
#pragma unroll
            for (int j = 0; j < extra; ++j) {
                if (start+j < n) { xs_share::write<true>(scratch[j*64+t], gate, out, m, n, row+t, start+j, d4); }
            }
        }
    } else if (load && t%lanes == 0) {
#pragma unroll
        for (int j = 0; j < extra; ++j) {
            if (start+j < n) { xs_share::write<false>(more[j], gate, out, m, n, row+t/lanes, start+j, d4); }
        }
    }
#else
    GGML_UNUSED_VARS(x, y, gate, out, m, n, stride, ns, d4);
    NO_DEVICE_CODE;
#endif
}

template<ggml_type type, bool up = false>
static void launch(const char * x, const int * y, void * out, int m, int n, int nkb, cudaStream_t stream,
        const float * gate = nullptr, bool d4 = false) {
    const int rem = n%128;
    GGML_ASSERT(n/128 >= 3 && m%128 == 0 && up == bool(gate) && ((rem >= 33 && rem <= 34) || (rem >= 65 && rem <= 96)));
    const int stride = nkb*sizeof(typename mmq_kquant_xs_traits<type>::block);
    constexpr int bytes = 2*mmq_kquant_xs_stage_ints<type, false>()*sizeof(int);
    const auto run = [&](auto tile) {
        constexpr int width = decltype(tile)::value;
        constexpr int waves = width <= 34 ? 2 : 4;
        fringe<type, up, waves, width-waves*16><<<dim3(1, m/64), dim3(32, waves), bytes, stream>>>(
                x, y, gate, out, m, n, stride, 2*nkb, d4);
    };
    if (rem == 33) { run(std::integral_constant<int, 33>{}); }
    else if (rem == 34) { run(std::integral_constant<int, 34>{}); }
    else if (rem == 65) { run(std::integral_constant<int, 65>{}); }
    else if (rem == 66) { run(std::integral_constant<int, 66>{}); }
    else if (rem <= 80) { run(std::integral_constant<int, 80>{}); }
    else { run(std::integral_constant<int, 96>{}); }
}

} // namespace xs_fringe
