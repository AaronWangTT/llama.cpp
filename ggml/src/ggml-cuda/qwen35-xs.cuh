#pragma once

// Full 64 x 128 XS tiles on gfx1103. Keep the MMQ plan and quantized input of the regular XS path.
namespace qwen35_xs {

// One 64-row x 128-value stage. The scale pairs are in the same lane order as in the XS LDS buffer.
struct alignas(16) stage {
    int4 q[256];
    int2 dm[128];
};
static_assert(sizeof(stage) == 5120 && offsetof(stage, dm) == 4096, "stage layout");

static __global__ void pack(const char * x, stage * dst, int stride, int ns) {
    const int s = blockIdx.x, t = threadIdx.y*32 + threadIdx.x;
    stage & out = dst[size_t(blockIdx.y)*ns + s];
    mmq_kquant_xs_raw<GGML_TYPE_Q4_K, 128> r;
    mmq_kquant_xs_load_x<GGML_TYPE_Q4_K, 128>(r, x, blockIdx.y*64, stride, s);
    out.q[t]       = r.q[0];
    out.q[128 + t] = r.q[1];
    // Reuse both half2 multiplications and the original permutation, including rounding and the sign of the minimum.
    __shared__ __align__(16) int tmp[mmq_kquant_xs_stage_ints<GGML_TYPE_Q4_K, false>()];
    mmq_kquant_xs_store_x<GGML_TYPE_Q4_K, 128, false>(r, tmp, s);
    __syncthreads();
    __builtin_memcpy(out.dm + t, tmp + 64*mmq_kquant_xs_qs + 2*t, sizeof(int2));
}

struct packed_x {
    int4 q[2];
    int2 dm;

    __device__ __forceinline__ void load(const char * x, int, int ns, int s) {
        const int t = threadIdx.y*32 + threadIdx.x;
        const stage & src = ((const stage *) x)[size_t(blockIdx.y)*ns + s];
        q[0] = src.q[t];
        q[1] = src.q[128 + t];
        dm = src.dm[t];
    }

    __device__ __forceinline__ void store(int * buf, int) const {
        const int t = threadIdx.y*32 + threadIdx.x;
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int u = 128*p + t;
            const int4 v = q[p];
            const int mask = 0x0f0f0f0f;
            const int4 lo = make_int4(v.x & mask, v.y & mask, v.z & mask, v.w & mask);
            const int4 hi = make_int4((v.x >> 4) & mask, (v.y >> 4) & mask, (v.z >> 4) & mask, (v.w >> 4) & mask);
            int * dst = buf + u/4*mmq_kquant_xs_qs + 16*((u%4)/2) + 4*(u%2);
            __builtin_memcpy(dst,     &lo, sizeof(lo));
            __builtin_memcpy(dst + 8, &hi, sizeof(hi));
        }
        __builtin_memcpy(buf + 64*mmq_kquant_xs_qs + 2*t, &dm, sizeof(dm));
    }
};

// Q6_K blocks have a 210-byte pitch. No aligned vector dereferences on global memory.
struct vector_x {
    uint32_t low[2][4], high[4], sc;
    half d;

    __device__ __forceinline__ void load(const char * x, int stride, int, int s) {
        const int t = threadIdx.y*32 + threadIdx.x, hh = s%2;
        const char * base = x + size_t(blockIdx.y)*64*stride + size_t(s/2)*sizeof(block_q6_K);
        const char * q = base + ((t & 62) + t/64)*stride + 16*(t%2);
        __builtin_memcpy(low[0], q + offsetof(block_q6_K, ql) + 64*hh,      16);
        __builtin_memcpy(low[1], q + offsetof(block_q6_K, ql) + 64*hh + 32, 16);
        __builtin_memcpy(high,   q + offsetof(block_q6_K, qh) + 32*hh,      16);
        const char * h = base + (t%64)*stride;
        __builtin_memcpy(&sc, h + offsetof(block_q6_K, scales) + 8*hh + 4*(t/64), sizeof(sc));
        __builtin_memcpy(&d, h + offsetof(block_q6_K, d), sizeof(d));
    }

    __device__ __forceinline__ void store(int * buf, int) const {
        const int t = threadIdx.y*32 + threadIdx.x;
        int * dst = buf + ((t & 62) + t/64)*mmq_kquant_xs_qs + 4*(t%2);
#pragma unroll
        for (int b = 0; b < 2; ++b) {
            uint32_t lo[4], hi[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t h = high[j] >> (2*b);
                lo[j] = __vsub4((low[b][j] & 0x0f0f0f0fu) | ((h << 4) & 0x30303030u), 0x20202020u);
                hi[j] = __vsub4(((low[b][j] >> 4) & 0x0f0f0f0fu) | (h & 0x30303030u), 0x20202020u);
            }
            __builtin_memcpy(dst + 8*b,      lo, sizeof(lo));
            __builtin_memcpy(dst + 8*b + 16, hi, sizeof(hi));
        }
        float * xsf = (float *) (buf + 64*mmq_kquant_xs_qs);
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const float sv = float(int8_t(sc >> (8*l))) * float(d);
            const int i = mmq_kquant_xs_sc_index(4*(t/64) + l, t%64);
            xsf[i] = sv;
            xsf[8*64 + i] = -mmq_kquant_xs_magic_f*sv;
        }
    }
};

template<ggml_type type>
struct original_x {
    mmq_kquant_xs_raw<type, 128> r;
    __device__ __forceinline__ void load(const char * x, int stride, int, int s) {
        mmq_kquant_xs_load_x<type, 128>(r, x, blockIdx.y*64, stride, s);
    }
    __device__ __forceinline__ void store(int * buf, int s) const {
        mmq_kquant_xs_store_x<type, 128, type == GGML_TYPE_Q6_K>(r, buf, s);
    }
};

// Roll two B units rather than keeping all four live. Both column fragments use all 32 lanes.
template<ggml_type type>
static __device__ __forceinline__ void roll_load(mmq_kquant_xs_regs_y<type, 2> & b, const int * y, const uint32_t (&offsets)[2],
        int n, int s, int u, int ct) {
    mmq_kquant_xs_regs_y<type, 2> tmp;
    mmq_kquant_xs_load_y<type, 2>(tmp, y, offsets, n, s, u, ct);
    b.q[u%2][ct]  = tmp.q[u][ct];
    b.ds[u%2][ct] = tmp.ds[u][ct];
}

template<ggml_type type>
static __device__ __forceinline__ void roll_compute(const int * buf, mmq_kquant_xs_regs_y<type, 2> & b, float * sum,
        const int * y, const uint32_t (&offsets)[2], int n, int s, int sn) {
    using tile_a = tile<16, 8, int, DATA_LAYOUT_I_MAJOR_MIRRORED>;
    using tile_c = tile<16, 16, int, DATA_LAYOUT_J_MAJOR>;
    const int h = threadIdx.x/16;
    const half2 * xdm = (const half2 *) (buf + 64*mmq_kquant_xs_qs);
    const auto read = [&](tile_a & a, half2 * dm, int u, int rt) {
        load_ldmatrix(a, buf + rt*16*mmq_kquant_xs_qs + 8*u, mmq_kquant_xs_qs);
        __builtin_memcpy(dm, xdm + ((u*4 + rt)*2 + h)*8, 8*sizeof(half2));
    };
    tile_a next_a;
    alignas(16) half2 next_dm[8];
    read(next_a, next_dm, 0, 0);
    __builtin_amdgcn_sched_barrier(0);
#pragma unroll
    for (int u = 0; u < 4; ++u) {
#pragma unroll
        for (int rt = 0; rt < 4; ++rt) {
            const tile_a a = next_a;
            half2 dm[8];
            __builtin_memcpy(dm, next_dm, sizeof(dm));
            if (u != 3 || rt != 3) {
                read(next_a, next_dm, u + (rt == 3), (rt + 1)%4);
            }
#pragma unroll
            for (int ct = 0; ct < 2; ++ct) {
                tile_c c;
                mma(c, a, b.q[u%2][ct]);
                half2 ds;
                __builtin_memcpy(&ds, &b.ds[u%2][ct], sizeof(ds));
                const float2 dsB = __half22float2(ds);
#pragma unroll
                for (int l = 0; l < tile_c::ne; ++l) {
                    const float2 dmA = __half22float2(dm[l]);
                    sum[(rt*2 + ct)*tile_c::ne + l] += dmA.x*dsB.x*c.x[l];
                    sum[(rt*2 + ct)*tile_c::ne + l] += dmA.y*dsB.y;
                }
            }
#pragma unroll
            for (int l = 0; l < 2*tile_c::ne; ++l) {
                asm volatile("" : "+v"(sum[rt*2*tile_c::ne + l]));
            }
            __builtin_amdgcn_sched_barrier(0);
        }
#pragma unroll
        for (int ct = 0; ct < 2; ++ct) {
            roll_load(b, y, offsets, n, u < 2 ? s : sn, (u + 2)%4, ct);
        }
    }
}

template<ggml_type type, bool up>
__launch_bounds__(128) __attribute__((amdgpu_waves_per_eu(4)))
static __global__ void full(const char * __restrict__ x, const int * __restrict__ y, void * __restrict__ out,
        int m, int n, int stride, int ns, int ntj, const float * gate, bool d4) {
#if defined(AMD_WMMA_AVAILABLE) && defined(RDNA3)
    constexpr bool rolling = type == GGML_TYPE_Q5_K;
    constexpr bool e2 = type == GGML_TYPE_Q6_K;
    constexpr int si = mmq_kquant_xs_stage_ints<type, e2>();
    static_assert(type == GGML_TYPE_Q4_K || rolling || e2, "XS K-quant type");
    static_assert(!up || type == GGML_TYPE_Q4_K, "UPQ8");
    using loader = typename std::conditional<rolling, original_x<type>,
                   typename std::conditional<e2, vector_x, packed_x>::type>::type;
    const int jt = blockIdx.z*gridDim.x + blockIdx.x;
    if (jt >= ntj) { return; }
    const int row0 = blockIdx.y*64, colw = jt*128 + threadIdx.y*32;
    const int jl = threadIdx.x%16, h = threadIdx.x/16;
    const uint32_t offsets[2] = { uint32_t((colw+jl)*MMQ_TILE_Y_K*sizeof(int)), uint32_t((colw+16+jl)*MMQ_TILE_Y_K*sizeof(int)) };
    extern __shared__ __align__(16) int xs_lds[];
    float sum[64] = {};
    loader r;
    mmq_kquant_xs_regs_y<type, 2> b;
    r.load(x, stride, ns, 0);
#pragma unroll
    for (int u = 0; u < (rolling ? 2 : mmq_kquant_xs_traits<type>::nsb); ++u) {
#pragma unroll
        for (int ct = 0; ct < 2; ++ct) {
            if constexpr (rolling) {
                roll_load(b, y, offsets, n, 0, u, ct);
            } else {
                mmq_kquant_xs_load_y<type, 2>(b, y, offsets, n, 0, u, ct);
            }
        }
    }
    r.store(xs_lds, 0);
    __syncthreads();
#pragma unroll 1
    for (int s = 0; s < ns; ++s) {
        const int sn = min(s+1, ns-1);
        r.load(x, stride, ns, sn);
        if constexpr (rolling) {
            roll_compute(xs_lds + (s%2)*si, b, sum, y, offsets, n, s, sn);
        } else {
            mmq_kquant_xs_compute<type, 2, e2, !e2>(xs_lds + (s%2)*si, b, sum, y, offsets, n, sn);
        }
        r.store(xs_lds + ((s+1)%2)*si, sn);
        __syncthreads();
    }
    if constexpr (up) {
        mmq_kquant_xs_write_up<2>(sum, (float *) xs_lds, gate, (block_q8_1_mmq *) out, row0, colw, m, n, d4);
    } else {
        // mmq_kquant_xs_wanted bounds nbytes(dst) and the caller requires contiguous columns.
        int lane = threadIdx.x;
        asm volatile("" : "+v"(lane));
#pragma unroll
        for (int rt = 0; rt < 4; ++rt) {
#pragma unroll
            for (int ct = 0; ct < 2; ++ct) {
#pragma unroll
                for (int l = 0; l < 8; ++l) {
                    ((float *) out)[(colw + ct*16 + lane%16)*m + row0 + rt*16 + 2*l + lane/16] = sum[(rt*2 + ct)*8 + l];
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(x, y, out, m, n, stride, ns, ntj, gate, d4);
    NO_DEVICE_CODE;
#endif
}

template<ggml_type type, bool up = false>
static void launch(const char * x, const int * y, void * dst, int m, int n, int nkb, int group, cudaStream_t stream,
        const float * gate = nullptr, bool d4 = false, int tiles = 0) {
    const int ntj = tiles > 0 ? tiles : n/128;
    const int g = group > 0 ? group : ntj;
    constexpr int lds = 2*mmq_kquant_xs_stage_ints<type, type == GGML_TYPE_Q6_K>()*sizeof(int);
    const int stride = nkb*sizeof(typename mmq_kquant_xs_traits<type>::block);
    full<type, up><<<dim3(g, m/64, (ntj+g-1)/g), dim3(32,4), lds, stream>>>(x, y, dst, m, n, stride, 2*nkb, ntj, gate, d4);
}

} // namespace qwen35_xs
