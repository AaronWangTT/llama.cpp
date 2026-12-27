#pragma once

// Include after qwen35-xs.cuh. A split tail uses 3, 4 or 6 waves of 16 columns.
// For a nearly full tile the Q5_K rolling and Q6_K vector paths instead guard the last tile of one grid.
namespace xs_wide {

template<ggml_type type, int waves, int nct, bool up, bool e2, bool ahead>
__launch_bounds__(32*waves) __attribute__((amdgpu_waves_per_eu(4)))
static __global__ void wide_edge(const char * __restrict__ x, const int * __restrict__ y, void * __restrict__ out,
        int m, int n, int stride, int ns, int base, int tiles, const float * gate, bool d4) {
#if defined(AMD_WMMA_AVAILABLE) && defined(RDNA3)
    constexpr bool one = nct == 2;
    constexpr bool vec = one && type == GGML_TYPE_Q6_K;
    constexpr bool roll = one && type == GGML_TYPE_Q5_K;
    // A power of two waves covers X. The remaining waves still compute and join both barriers.
    constexpr int loaders = waves == 3 ? 2 : 4;
    static_assert(one ? (waves == 4 && (roll || vec)) : (nct == 1 && (waves == 3 || waves == 4 || waves == 6)));
    static_assert((!e2 || type == GGML_TYPE_Q6_K) && (!up || type == GGML_TYPE_Q4_K));
    static_assert(!ahead || type != GGML_TYPE_Q6_K);
    constexpr int si = mmq_kquant_xs_stage_ints<type, e2 || vec>();
    const int jt = blockIdx.z*gridDim.x + blockIdx.x;
    if (jt >= tiles) { return; }
    const int row = blockIdx.y*64, col = base + jt*128 + threadIdx.y*16*nct;
    const int lane = threadIdx.x%16;
    const bool load = threadIdx.y < loaders;
    extern __shared__ __align__(16) int wide_lds[];
    using raw = typename std::conditional<vec, qwen35_xs::vector_x, mmq_kquant_xs_raw<type, 32*loaders>>::type;
    raw r;
    const auto read = [&](int s) {
        if (!load) { return; }
        if constexpr (vec) {
            r.load(x, stride, ns, s);
        } else {
            mmq_kquant_xs_load_x<type, 32*loaders>(r, x, row, stride, s);
        }
    };
    const auto stage = [&](int s, int i) {
        if (!load) { return; }
        if constexpr (vec) {
            r.store(wide_lds + i*si, s);
        } else {
            mmq_kquant_xs_store_x<type, 32*loaders, e2>(r, wide_lds + i*si, s);
        }
    };
    read(0);
    uint32_t off[nct];
    mmq_kquant_xs_regs_y<type, nct> b;
    float sum[32*nct] = {};
#pragma unroll
    for (int c = 0; c < nct; ++c) {
        off[c] = uint32_t(min(col + c*16 + lane, n - 1)*MMQ_TILE_Y_K*sizeof(int));
#pragma unroll
        for (int u = 0; u < (roll ? 2 : mmq_kquant_xs_traits<type>::nsb); ++u) {
            if constexpr (roll) {
                qwen35_xs::roll_load(b, y, off, n, 0, u, c);
            } else {
                mmq_kquant_xs_load_y<type, nct>(b, y, off, n, 0, u, c);
            }
        }
    }
    stage(0, 0);
    __syncthreads();
#pragma unroll 1
    for (int s = 0; s < ns; ++s) {
        const int sn = min(s + 1, ns - 1);
        read(sn);
        if (col < n) {
            if constexpr (roll) {
                qwen35_xs::roll_compute<type>(wide_lds + s%2*si, b, sum, y, off, n, s, sn);
            } else {
                mmq_kquant_xs_compute<type, nct, e2, ahead>(wide_lds + s%2*si, b, sum, y, off, n, sn);
            }
        }
        stage(sn, (s + 1)%2);
        __syncthreads();
    }
    if constexpr (up) {
        mmq_kquant_xs_write_up<nct, true, true>(sum, (float *) wide_lds, gate, (block_q8_1_mmq *) out, row, col, m, n, d4, col < n);
    } else {
#pragma unroll
        for (int c = 0; c < nct; ++c) {
            const int j = col + c*16 + lane;
            if (j >= n) { continue; }
#pragma unroll
            for (int rt = 0; rt < 4; ++rt) {
#pragma unroll
                for (int l = 0; l < 8; ++l) {
                    ((float *) out)[size_t(j)*m + row + rt*16 + 2*l + threadIdx.x/16] = sum[(rt*nct + c)*8 + l];
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(x, y, out, m, n, stride, ns, base, tiles, gate, d4);
    NO_DEVICE_CODE;
#endif
}

// A nonzero base starts a single tail. Keep the original pitch for both Y and the fused output.
template<ggml_type type, int waves, bool up = false, bool ahead = false, bool one = false>
static void launch(const char * x, const int * y, void * out, int m, int n, int nkb, cudaStream_t stream,
        const float * gate = nullptr, bool d4 = false) {
    constexpr int lds = 2*mmq_kquant_xs_stage_ints<type, one && type == GGML_TYPE_Q6_K>();
    constexpr int writer = up ? waves*16*mmq_kquant_xs_up_stride : 0;
    constexpr int bytes = (writer > lds ? writer : lds)*sizeof(int);
    static_assert(bytes <= 65536);
    const int base = one ? 0 : n/128*128;
    const int tiles = one ? n/128 + 1 : 1, g = one ? 2 : 1;
    const int stride = nkb*sizeof(typename mmq_kquant_xs_traits<type>::block);
    GGML_ASSERT(m%128 == 0 && n/128 >= 1 && n%128 > 32 && (one ? n%128 > 64 : n%128 <= 16*waves) && up == bool(gate));
    // Preserve the J64 (ordinary) vs J128 (biased) Q6_K arithmetic of the reference.
    wide_edge<type, waves, one ? 2 : 1, up, one && type == GGML_TYPE_Q6_K, ahead>
        <<<dim3(g, m/64, (tiles + g - 1)/g), dim3(32, waves), bytes, stream>>>(
            x, y, out, m, n, stride, 2*nkb, base, tiles, gate, d4);
}

} // namespace xs_wide
