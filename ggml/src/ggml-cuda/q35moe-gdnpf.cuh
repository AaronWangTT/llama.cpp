#pragma once

#include "common.cuh"
#include "unary.cuh"
#include "ggml-qwen35-convpf.h"
#include "ggml-qwen35-decode.h"

#if defined(__HIP_DEVICE_COMPILE__) && !defined(__gfx1103__)
#error "Compile this kernel for gfx1103 only"
#endif

// qwen35moe.gdnpf, qwen35.gdnpf: gated delta net of a prompt batch of qwen35moe or qwen35 (heads of 128, scalar gate, one state slot).
// The kernel is gated_delta_net_cuda<128, false, true, false, 4>, statement by statement, so the results have the same bits.
// That instance stores the state in the token loop. It loads the values of a token before it needs them, the instance
// without snapshots waits for two loads in the middle of a token. The lane exchange of the two sums is a DPP move here.

// lane i of a row of 16 lanes gets the value of lane i ^ mask (row_xmask); all lanes of the warp must be active
template <int mask>
static __device__ __forceinline__ float q35moe_gdnpf_xor(const float x) {
    return __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, x), 0x160 + mask, 0xF, 0xF, true));
}

// warp_reduce_sum<8> without ds_bpermute: the same partner lanes in the same order
static __device__ __forceinline__ float q35moe_gdnpf_reduce8(float x) {
    x += q35moe_gdnpf_xor<4>(x);
    x += q35moe_gdnpf_xor<2>(x);
    x += q35moe_gdnpf_xor<1>(x);
    return x;
}

constexpr int q35moe_gdnpf_S_v           = 128;
constexpr int q35moe_gdnpf_cols_per_warp = 4; // gdn_cols_per_warp

// qk_groups (qwen35moe.gdnpf_order): 4 warps per block, H = 2 x the q/k heads, grid (8, sequences, 8 column slices x H/8).
// A group of 64 blocks takes 4 q/k heads and the 2 value heads of each: the 16 blocks that read the same q and k rows run together.
template <bool qk_groups>
__launch_bounds__(ggml_cuda_get_physical_warp_size() * 4, 2)
static __global__ void q35moe_gdnpf(
        const float * q, const float * k, const float * v, const float * g, const float * beta,
        const float * curr_state, float * dst, float * state,
        int64_t H, int64_t n_tokens,
        int64_t sq1, int64_t sq2, int64_t sq3,
        int64_t sv1, int64_t sv2, int64_t sv3,
        int64_t sb1, int64_t sb2, int64_t sb3,
        const uint3 neqk1_magic, const uint3 rq3_magic,
        float scale, int64_t state_slot_stride, int K) {
    uint32_t       h_idx    = blockIdx.x;
    uint32_t       slice    = blockIdx.z;
    const uint32_t sequence = blockIdx.y;
    if constexpr (qk_groups) {
        constexpr uint32_t n_slices = q35moe_gdnpf_S_v / (q35moe_gdnpf_cols_per_warp * 4);
        const uint32_t grp  = blockIdx.z / n_slices;
        const uint32_t half = gridDim.x / 2;
        slice = blockIdx.z % n_slices;
        h_idx = grp * half + blockIdx.x % half + (blockIdx.x / half) * neqk1_magic.z;
    }

    constexpr int S_v           = q35moe_gdnpf_S_v;
    constexpr int cols_per_warp = q35moe_gdnpf_cols_per_warp;
    constexpr int warp_size     = ggml_cuda_get_physical_warp_size();
    static_assert(warp_size == 32, "the lane exchange is written for warps of 32 lanes");
    constexpr int lanes_per_col = warp_size / cols_per_warp;
    constexpr int rows_per_lane = S_v / lanes_per_col;
    static_assert(lanes_per_col == 8, "q35moe_gdnpf_reduce8 takes 8 lanes");

    const int lane        = threadIdx.x;
    const int col_in_warp = lane / lanes_per_col;
    const int lane_in_col = lane - col_in_warp * lanes_per_col;
    const int col = (slice * blockDim.y + threadIdx.y) * cols_per_warp + col_in_warp;

    const uint32_t iq1 = fastmodulo(h_idx, neqk1_magic);
    const uint32_t iq3 = fastdiv(sequence, rq3_magic);

    float *       attn_data        = dst;

    const int64_t state_in_offset      = sequence * H * S_v * S_v + h_idx * S_v * S_v;
    const int64_t state_out_offset     = (sequence * H + h_idx) * S_v * S_v;
    state += state_out_offset;
    curr_state += state_in_offset + col * S_v;
    attn_data += (sequence * n_tokens * H + h_idx) * S_v;

    float         s_shard[rows_per_lane];

#pragma unroll
    for (int r = 0; r < rows_per_lane; r++) {
        const int i = r * lanes_per_col + lane_in_col;
        s_shard[r]  = curr_state[i];
    }

    for (int t = 0; t < n_tokens; t++) {
        const float * q_t = q + iq3 * sq3 + t * sq2 + iq1 * sq1;
        const float * k_t = k + iq3 * sq3 + t * sq2 + iq1 * sq1;
        const float * v_t = v + sequence * sv3 + t * sv2 + h_idx * sv1;

        const int64_t gb_offset = sequence * sb3 + t * sb2 + h_idx * sb1;
        const float * beta_t = beta + gb_offset;
        const float * g_t    = g    + gb_offset;

        const float beta_val = *beta_t;

        float k_reg[rows_per_lane];
        float q_reg[rows_per_lane];
#pragma unroll
        for (int r = 0; r < rows_per_lane; r++) {
            const int i = r * lanes_per_col + lane_in_col;
            k_reg[r] = k_t[i];
            q_reg[r] = q_t[i];
        }

        const float g_val = expf(*g_t);

        float kv_shard = 0.0f;
#pragma unroll
        for (int r = 0; r < rows_per_lane; r++) {
            kv_shard += s_shard[r] * k_reg[r];
        }
        float kv_col = q35moe_gdnpf_reduce8(kv_shard);

        float delta_col = (v_t[col] - g_val * kv_col) * beta_val;

        float attn_partial = 0.0f;
#pragma unroll
        for (int r = 0; r < rows_per_lane; r++) {
            s_shard[r]  = g_val * s_shard[r] + k_reg[r] * delta_col;
            attn_partial += s_shard[r] * q_reg[r];
        }

        float attn_col = q35moe_gdnpf_reduce8(attn_partial);

        if (lane_in_col == 0) {
            attn_data[col] = attn_col * scale;
        }

        attn_data += S_v * H;

        // slot s gets the state of s tokens before the end; the launch passes one slot
        const int target_slot = (int) n_tokens - 1 - t;
        if (target_slot >= 0 && target_slot < K) {
            float * curr_state = state + target_slot * state_slot_stride;
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                const int i = r * lanes_per_col + lane_in_col;
                curr_state[col * S_v + i] = s_shard[r];
            }
        }
    }
}

// qwen35moe.gdnpf_sync, qwen35.gdnpf_sync: the blocks of the order map with 8 warps (32 state columns of a value head) instead of 4, and a barrier every 128 tokens.
// The warps of a block stay within 128 tokens of each other, so the q and k rows that several blocks read come from memory fewer times.
// A warp runs the operations of q35moe_gdnpf on the same words in the same order, so the results have the same bits.
// The fused multiply-adds that the compiler makes in q35moe_gdnpf are written out here, so they do not depend on its choice in this loop. q35moe_gdnpf and the stock kernel still depend on it: the fixture q35moe-hip-gdnpf compares the three and must pass after a change of the compiler.
// The loop takes 2 tokens per turn: the new state of the first token is the old state of the second, the state needs no register moves.
constexpr int q35moe_gdnpf_sync_warps      = 8;
constexpr int q35moe_gdnpf_sync_tokens     = 128;
constexpr int q35moe_gdnpf_sync_min_tokens = 512; // tokens of all sequences; below, q35moe_gdnpf<true> is as fast or faster

__launch_bounds__(ggml_cuda_get_physical_warp_size() * q35moe_gdnpf_sync_warps, 2)
static __global__ void q35moe_gdnpf_sync(
        const float * q, const float * k, const float * v, const float * g, const float * beta,
        const float * curr_state, float * dst, float * state,
        int64_t H, int64_t n_tokens,
        int64_t sq1, int64_t sq2, int64_t sq3,
        int64_t sv1, int64_t sv2, int64_t sv3,
        int64_t sb1, int64_t sb2, int64_t sb3,
        const uint3 neqk1_magic, const uint3 rq3_magic,
        float scale) {
    constexpr int S_v           = q35moe_gdnpf_S_v;
    constexpr int cols_per_warp = q35moe_gdnpf_cols_per_warp;
    constexpr int warp_size     = ggml_cuda_get_physical_warp_size();
    static_assert(warp_size == 32, "the lane exchange is written for warps of 32 lanes");
    constexpr int lanes_per_col = warp_size / cols_per_warp;
    constexpr int rows_per_lane = S_v / lanes_per_col;
    constexpr int n_sync        = q35moe_gdnpf_sync_tokens;
    constexpr uint32_t n_slices = S_v / (cols_per_warp * q35moe_gdnpf_sync_warps);
    static_assert(lanes_per_col == 8, "q35moe_gdnpf_reduce8 takes 8 lanes");

    // the head map of q35moe_gdnpf<true>
    const uint32_t sequence = blockIdx.y;
    const uint32_t grp      = blockIdx.z / n_slices;
    const uint32_t half     = gridDim.x / 2;
    const uint32_t slice    = blockIdx.z % n_slices;
    const uint32_t h_idx    = grp * half + blockIdx.x % half + (blockIdx.x / half) * neqk1_magic.z;

    const int lane        = threadIdx.x;
    const int col_in_warp = lane / lanes_per_col;
    const int lane_in_col = lane - col_in_warp * lanes_per_col;
    const int col = (slice * blockDim.y + threadIdx.y) * cols_per_warp + col_in_warp;

    const uint32_t iq1 = fastmodulo(h_idx, neqk1_magic);
    const uint32_t iq3 = fastdiv(sequence, rq3_magic);

    const float * q_h  = q + iq3 * sq3 + iq1 * sq1;
    const float * k_h  = k + iq3 * sq3 + iq1 * sq1;
    const float * v_h  = v + sequence * sv3 + h_idx * sv1;
    const int64_t gb_h = sequence * sb3 + h_idx * sb1;

    state      += (sequence * H + h_idx) * S_v * S_v + col * S_v;
    curr_state += (sequence * H + h_idx) * S_v * S_v + col * S_v;
    float * attn_data = dst + (sequence * n_tokens * H + h_idx) * S_v;

    float s_shard[rows_per_lane];

#pragma unroll
    for (int r = 0; r < rows_per_lane; r++) {
        const int i = r * lanes_per_col + lane_in_col;
        s_shard[r]  = curr_state[i];
    }

    const auto token = [&](const int t) {
        const float * q_t = q_h + t * sq2;
        const float * k_t = k_h + t * sq2;
        const float * v_t = v_h + t * sv2;

        const int64_t gb_offset = gb_h + t * sb2;

        const float beta_val = beta[gb_offset];

        float k_reg[rows_per_lane];
        float q_reg[rows_per_lane];
#pragma unroll
        for (int r = 0; r < rows_per_lane; r++) {
            const int i = r * lanes_per_col + lane_in_col;
            k_reg[r] = k_t[i];
            q_reg[r] = q_t[i];
        }

        const float g_val = expf(g[gb_offset]);

        float kv_shard = 0.0f;
#pragma unroll
        for (int r = 0; r < rows_per_lane; r++) {
            kv_shard = fmaf(s_shard[r], k_reg[r], kv_shard);
        }
        const float kv_col = q35moe_gdnpf_reduce8(kv_shard);

        const float delta_col = fmaf(-g_val, kv_col, v_t[col]) * beta_val;

        float attn_partial = 0.0f;
#pragma unroll
        for (int r = 0; r < rows_per_lane; r++) {
            s_shard[r]   = fmaf(g_val, s_shard[r], k_reg[r] * delta_col);
            attn_partial = fmaf(s_shard[r], q_reg[r], attn_partial);
        }

        const float attn_col = q35moe_gdnpf_reduce8(attn_partial);

        if (lane_in_col == 0) {
            attn_data[t * S_v * H + col] = attn_col * scale;
        }
    };

    for (int t0 = 0; t0 < n_tokens; t0 += n_sync) {
        const int t1 = min(t0 + n_sync, (int) n_tokens);
        int       t  = t0;
        for (; t + 1 < t1; t += 2) {
            token(t);
            token(t + 1);
        }
        if (t < t1) {
            token(t);
        }
        // every warp of the block runs the same token count: all of them get here
        __builtin_amdgcn_s_barrier();
    }

    // one slot: the state after the last token
#pragma unroll
    for (int r = 0; r < rows_per_lane; r++) {
        const int i = r * lanes_per_col + lane_in_col;
        state[i] = s_shard[r];
    }
}

// qwen35moe.gdnpf_lds: each lane runs the rows of q35moe_gdnpf_sync for two state columns (c and c + 4 of the 8 columns of its warp),
// so the 32 k and q values that a lane reads per token serve twice the products. A block of 8 warps takes 64 columns of a value head
// (2 slices per head instead of 4). The block loads the q, k and v rows, beta and expf(g) of 8 tokens once into shared memory (float4
// loads; the loads of the next 8 tokens run during the products). In shared memory the 16 k (q) values of a lane are one row of 20
// floats: 4 reads of 16 bytes, the 8 rows of a warp in different banks. Each column gets the operations of q35moe_gdnpf_sync on the
// same words in the same order (the same rows per lane, the same lane sums): the same bits.
// qwen35moe.gdnpf_lds4: the same body with four contiguous state columns per lane (4*c .. 4*c + 3 of the 16 columns of its warp): a
// block of 8 warps takes a whole value head (128 columns), the k and q values of a token serve four columns, v is one read and the
// outputs of a lane one store. It runs at 2 blocks per WGP: the kernel issues fewer instructions per product than gdnpf_lds, which is
// close to issue-bound (3 -> 2 blocks per WGP by LDS padding: +9% time), and under the 160 registers of 3 blocks per WGP it spills.
constexpr int q35moe_gdnpf_lds_tokens = 8;
constexpr int q35moe_gdnpf_lds_cols   = 2;                                    // state columns per lane
constexpr int q35moe_gdnpf_lds4_cols  = 4;                                    // state columns per lane of gdnpf_lds4
constexpr int q35moe_gdnpf_lds_row    = 20;                                   // floats per k or q row of a lane: 16 + 4
constexpr int q35moe_gdnpf_lds_kq     = 8 * q35moe_gdnpf_lds_row;              // floats of k (or q) of one token

// columns per block with NC state columns per lane: 64 (NC 2) or 128 (NC 4)
template <int NC>
static constexpr int q35moe_gdnpf_lds_bcols() {
    return NC * q35moe_gdnpf_cols_per_warp * q35moe_gdnpf_sync_warps;
}

// floats per token in shared memory: k, q, v of the block columns, beta, expf(g), 2 pad
template <int NC>
static constexpr int q35moe_gdnpf_lds_tok() {
    return 2 * q35moe_gdnpf_lds_kq + q35moe_gdnpf_lds_bcols<NC>() + 4;
}

// qwen35moe.gdnpf_conv: the conv of the q, k and v channels (k = 4 taps, SiLU) and the L2 norm of q and k run in the staging of the
// delta net kernel. q, k and v point at the rows before the conv; the 3 rows before the batch come from the conv state.
struct q35moe_gdnpf_conv_args {
    const float * past;   // conv state [channels][3]: past[c*3 + i] is the input of channel c, 3 - i tokens before the batch
    const float * weight; // conv weights [channels][4]
    int           key_ch; // q (and k) channels: k starts at key_ch, v at 2*key_ch
    int           ncols;  // the row length of the L2 norm (128)
    float         eps;    // of the RMS_NORM of build_gdn_l2_norm
    float         scale;  // of its SCALE
};

constexpr int q35moe_gdnpf_conv_ring = 16; // conv input rows in shared memory: the 3 before a stage and its 8, slot (t + 3) % 16

// floats of the staging of gdnpf_conv: the staged rows of 8 tokens, then the ring of conv input rows (q, k and the v of the block)
template <int NC>
static constexpr int q35moe_gdnpf_conv_smem() {
    return q35moe_gdnpf_lds_tokens * q35moe_gdnpf_lds_tok<NC>() + q35moe_gdnpf_conv_ring * (2 * q35moe_gdnpf_S_v + q35moe_gdnpf_lds_bcols<NC>());
}

#include "q35moe-pfq8-gnorm.cuh"

// One NC=4 block owns all 128 values of a head and can normalize its output in the conv ring.
struct q35moe_ring_norm {
    const float * z;
    const float * weight;
    block_q8_1_mmq * y;
    int64_t stride;
    float eps;
};

template <int NC, bool CONV = false, bool RING_NORM = false, bool PREFETCH_Z = false>
static __device__ __forceinline__ void q35moe_gdnpf_lds_body(
        float4 * smem4,
        const float * q, const float * k, const float * v, const float * g, const float * beta,
        const float * curr_state, float * dst, float * state,
        int64_t H, int64_t n_tokens,
        int64_t sq1, int64_t sq2, int64_t sq3,
        int64_t sv1, int64_t sv2, int64_t sv3,
        int64_t sb1, int64_t sb2, int64_t sb3,
        const uint3 neqk1_magic, const uint3 rq3_magic,
        float scale, const q35moe_gdnpf_conv_args ca = {}, const q35moe_ring_norm norm = {}) {
    constexpr int S_v           = q35moe_gdnpf_S_v;
    constexpr int cols_per_warp = q35moe_gdnpf_cols_per_warp;
    constexpr int warp_size     = ggml_cuda_get_physical_warp_size();
    static_assert(warp_size == 32, "the lane exchange is written for warps of 32 lanes");
    constexpr int lanes_per_col = warp_size / cols_per_warp;
    constexpr int rows_per_lane = S_v / lanes_per_col;
    constexpr int n_warps       = q35moe_gdnpf_sync_warps;
    constexpr int n_thr         = warp_size * n_warps;
    constexpr int BC            = q35moe_gdnpf_lds_bcols<NC>();
    constexpr uint32_t n_slices = S_v / BC;
    constexpr int NT            = q35moe_gdnpf_lds_tokens;
    constexpr int ROW           = q35moe_gdnpf_lds_row;
    constexpr int KQ            = q35moe_gdnpf_lds_kq;
    constexpr int TOK           = q35moe_gdnpf_lds_tok<NC>();
    constexpr int n_kq4         = NT * 2 * S_v / 4 / n_thr; // float4 loads of q and k per thread and stage
    constexpr int n_v4          = NT * BC / 4;
    static_assert(lanes_per_col == 8 && rows_per_lane == 16, "q35moe_gdnpf_reduce8 takes 8 lanes, a lane row is 16 floats");
    static_assert(n_kq4 * 4 * n_thr == NT * 2 * S_v && n_v4 <= n_thr && NT <= n_thr && S_v % BC == 0, "load map");
    static_assert(TOK % 4 == 0 && ROW % 4 == 0, "16-byte reads");

    float * sm = (float *) smem4;

    // After staging, slots 3..5 or 11..13 contain dead raw rows. The next stage retains the last three rows instead.
    static_assert(!RING_NORM || (CONV && NC == 4 && NT == 8 && BC == 128 && S_v == BC && q35moe_gdnpf_conv_ring == 16));
    const auto ring_row = [&](int t) {
        return sm + NT*TOK + (3 + (t & NT))*(2*S_v + BC) + (t & (NT - 1))*S_v;
    };

    // the head map of q35moe_gdnpf<true>, S_v/BC column slices per head
    const uint32_t sequence = blockIdx.y;
    const uint32_t grp      = blockIdx.z / n_slices;
    const uint32_t half     = gridDim.x / 2;
    const uint32_t slice    = blockIdx.z % n_slices;
    const uint32_t h_idx    = grp * half + blockIdx.x % half + (blockIdx.x / half) * neqk1_magic.z;

    const int lane        = threadIdx.x;
    const int tid         = threadIdx.y * warp_size + lane;
    const int col_in_warp = lane / lanes_per_col;
    const int lane_in_col = lane - col_in_warp * lanes_per_col;
    // column c of the lane: col_blk[c] = 8*warp + col_in_warp + 4*c (NC 2), 16*warp + 4*col_in_warp + c (NC 4: the 4 columns of a
    // lane are contiguous, v is one 16-byte read and the attention output one 16-byte store per token)
    constexpr bool contig = NC == 4;
    int col_blk[NC];
    int col[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        col_blk[c] = contig ? threadIdx.y * (NC * cols_per_warp) + col_in_warp * NC + c
                            : threadIdx.y * (NC * cols_per_warp) + col_in_warp + c * cols_per_warp;
        col[c]     = slice * BC + col_blk[c];
    }

    const uint32_t iq1 = fastmodulo(h_idx, neqk1_magic);
    const uint32_t iq3 = fastdiv(sequence, rq3_magic);

    const float * q_h  = q + iq3 * sq3 + iq1 * sq1;
    const float * k_h  = k + iq3 * sq3 + iq1 * sq1;
    const float * v_h  = v + sequence * sv3 + h_idx * sv1 + slice * BC;
    const int64_t gb_h = sequence * sb3 + h_idx * sb1;

    state      += (sequence * H + h_idx) * S_v * S_v;
    curr_state += (sequence * H + h_idx) * S_v * S_v;
    float * attn_data = dst + (sequence * n_tokens * H + h_idx) * S_v;

    float s_shard[NC][rows_per_lane];
#pragma unroll
    for (int c = 0; c < NC; ++c) {
#pragma unroll
        for (int r = 0; r < rows_per_lane; r++) {
            const int i = r * lanes_per_col + lane_in_col;
            s_shard[c][r] = curr_state[col[c] * S_v + i];
        }
    }

    // stage registers: float4 j of q/k is token f >> 6 of the stage, k for (f >> 5) even, values 4*(f & 31) .. + 3
    float4 kq_r[n_kq4];
    float4 v_r = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float  b_r = 0.0f;
    float  g_r = 0.0f;

    const auto load_stage = [&](const int t0) {
        const int nt = min(NT, (int) n_tokens - t0);
#pragma unroll
        for (int j = 0; j < n_kq4; ++j) {
            const int f  = j * n_thr + tid;
            const int tt = f >> 6;
            if (tt < nt) {
                const float * src = ((f >> 5) & 1) ? q_h : k_h;
                kq_r[j] = *(const float4 *) (src + (t0 + tt) * sq2 + 4 * (f & 31));
            }
        }
        if (tid < n_v4) {
            const int tt = tid / (BC / 4);
            if (tt < nt) {
                v_r = *(const float4 *) (v_h + (t0 + tt) * sv2 + 4 * (tid % (BC / 4)));
            }
        }
        if (tid < nt) {
            const int64_t gb_offset = gb_h + (t0 + tid) * sb2;
            b_r = beta[gb_offset];
            g_r = g[gb_offset];
        }
    };

    const auto store_stage = [&](const int t0) {
        const int nt = min(NT, (int) n_tokens - t0);
#pragma unroll
        for (int j = 0; j < n_kq4; ++j) {
            const int f  = j * n_thr + tid;
            const int tt = f >> 6;
            if (tt < nt) {
                // value e = 4*(f & 31) + c is row r = e / 8 of lane e % 8
                const int e0 = 4 * (f & 31);
                float * dst_row = sm + tt * TOK + ((f >> 5) & 1) * KQ + (e0 & 7) * ROW + (e0 >> 3);
                dst_row[0 * ROW] = kq_r[j].x;
                dst_row[1 * ROW] = kq_r[j].y;
                dst_row[2 * ROW] = kq_r[j].z;
                dst_row[3 * ROW] = kq_r[j].w;
            }
        }
        if (tid < n_v4) {
            const int tt = tid / (BC / 4);
            if (tt < nt) {
                *(float4 *) (sm + tt * TOK + 2 * KQ + 4 * (tid % (BC / 4))) = v_r;
            }
        }
        if (tid < nt) {
            sm[tid * TOK + 2 * KQ + BC]     = b_r;
            sm[tid * TOK + 2 * KQ + BC + 1] = expf(g_r);
        }
    };

    const auto token = [&](const int tt, const int t) {
        if constexpr (!contig) {
            const float * row = sm + tt * TOK;

            const float beta_val = row[2 * KQ + BC];

            float k_reg[rows_per_lane];
            float q_reg[rows_per_lane];
#pragma unroll
            for (int r4 = 0; r4 < rows_per_lane / 4; r4++) {
                const float4 k4 = *(const float4 *) (row + lane_in_col * ROW + 4 * r4);
                const float4 q4 = *(const float4 *) (row + KQ + lane_in_col * ROW + 4 * r4);
                k_reg[4 * r4 + 0] = k4.x; k_reg[4 * r4 + 1] = k4.y; k_reg[4 * r4 + 2] = k4.z; k_reg[4 * r4 + 3] = k4.w;
                q_reg[4 * r4 + 0] = q4.x; q_reg[4 * r4 + 1] = q4.y; q_reg[4 * r4 + 2] = q4.z; q_reg[4 * r4 + 3] = q4.w;
            }

            const float g_val = row[2 * KQ + BC + 1];

            float kv_shard[NC];
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                kv_shard[c] = 0.0f;
            }
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
#pragma unroll
                for (int c = 0; c < NC; ++c) {
                    kv_shard[c] = fmaf(s_shard[c][r], k_reg[r], kv_shard[c]);
                }
            }
            float delta_col[NC];
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                const float kv_col = q35moe_gdnpf_reduce8(kv_shard[c]);
                delta_col[c] = fmaf(-g_val, kv_col, row[2 * KQ + col_blk[c]]) * beta_val;
            }

            float attn_partial[NC];
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                attn_partial[c] = 0.0f;
            }
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
#pragma unroll
                for (int c = 0; c < NC; ++c) {
                    s_shard[c][r]   = fmaf(g_val, s_shard[c][r], k_reg[r] * delta_col[c]);
                    attn_partial[c] = fmaf(s_shard[c][r], q_reg[r], attn_partial[c]);
                }
            }

#pragma unroll
            for (int c = 0; c < NC; ++c) {
                const float attn_col = q35moe_gdnpf_reduce8(attn_partial[c]);
                if (lane_in_col == 0) {
                    attn_data[t * S_v * H + col[c]] = attn_col * scale;
                }
            }
        } else {
            // NC 4: the same statements per column; v of the 4 contiguous columns in one read, q read in float4 chunks in the
            // loop of the attention sums (fewer registers), the 4 outputs of a lane in one store
            const float * row = sm + tt * TOK;

            const float beta_val = row[2 * KQ + BC];
            const float g_val    = row[2 * KQ + BC + 1];

            float k_reg[rows_per_lane];
#pragma unroll
            for (int r4 = 0; r4 < rows_per_lane / 4; r4++) {
                const float4 k4 = *(const float4 *) (row + lane_in_col * ROW + 4 * r4);
                k_reg[4 * r4 + 0] = k4.x; k_reg[4 * r4 + 1] = k4.y; k_reg[4 * r4 + 2] = k4.z; k_reg[4 * r4 + 3] = k4.w;
            }
            const float4 v4 = *(const float4 *) (row + 2 * KQ + col_blk[0]);
            const float v_col[NC] = { v4.x, v4.y, v4.z, v4.w };

            float kv_shard[NC];
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                kv_shard[c] = 0.0f;
            }
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
#pragma unroll
                for (int c = 0; c < NC; ++c) {
                    kv_shard[c] = fmaf(s_shard[c][r], k_reg[r], kv_shard[c]);
                }
            }
            float delta_col[NC];
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                const float kv_col = q35moe_gdnpf_reduce8(kv_shard[c]);
                delta_col[c] = fmaf(-g_val, kv_col, v_col[c]) * beta_val;
            }

            float attn_partial[NC];
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                attn_partial[c] = 0.0f;
            }
#pragma unroll
            for (int r4 = 0; r4 < rows_per_lane / 4; r4++) {
                const float4 q4 = *(const float4 *) (row + KQ + lane_in_col * ROW + 4 * r4);
                const float q_reg[4] = { q4.x, q4.y, q4.z, q4.w };
#pragma unroll
                for (int rr = 0; rr < 4; rr++) {
                    const int r = 4 * r4 + rr;
#pragma unroll
                    for (int c = 0; c < NC; ++c) {
                        s_shard[c][r]   = fmaf(g_val, s_shard[c][r], k_reg[r] * delta_col[c]);
                        attn_partial[c] = fmaf(s_shard[c][r], q_reg[rr], attn_partial[c]);
                    }
                }
            }

            float attn_col[NC];
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                attn_col[c] = q35moe_gdnpf_reduce8(attn_partial[c]);
            }
            if (lane_in_col == 0) {
                if constexpr (RING_NORM) {
                    *(float4 *) (ring_row(t) + col[0]) =
                        make_float4(attn_col[0] * scale, attn_col[1] * scale, attn_col[2] * scale, attn_col[3] * scale);
                } else {
                    *(float4 *) (attn_data + t * S_v * H + col[0]) =
                        make_float4(attn_col[0] * scale, attn_col[1] * scale, attn_col[2] * scale, attn_col[3] * scale);
                }
            }
        }
    };

    const auto tokens = [&](const int t0) {
        if (t0 + NT <= n_tokens) {
#pragma unroll
            for (int tt = 0; tt < NT; ++tt) {
                token(tt, t0 + tt);
            }
        } else {
            for (int tt = 0; tt < (int) n_tokens - t0; ++tt) {
                token(tt, t0 + tt);
            }
        }
    };

    if constexpr (!CONV) {
        load_stage(0);
        for (int t0 = 0; t0 < n_tokens; t0 += NT) {
            if (t0 > 0) {
                __syncthreads();
            }
            store_stage(t0);
            __syncthreads();
            if (t0 + NT < n_tokens) {
                load_stage(t0 + NT);
            }
            tokens(t0);
        }
    } else {
        // gdnpf_conv: warp w makes the q, k and v inputs of token w of a stage, lane l channels 4*l .. 4*l + 3 of each (of v only
        // the BC channels of the block). The statements are the ones of qwen35_convpf<true> (ssm_conv_long_token_f32<true, 128, 4, 32>
        // and rms_norm_f32<float, 32, 1, true, false, false, true>, with the same 4 channels per lane): the same words reach the
        // staged rows as from the convpf op. The conv inputs go to a ring of 16 rows (the 3 tokens before a stage stay in it), so a
        // stage needs 2 barriers: after the inputs are in the ring, and after the staged rows are written.
        constexpr int RAW  = 2 * S_v + BC; // inputs of a token: q, k, the v of the block
        constexpr int RING = q35moe_gdnpf_conv_ring;
        static_assert(NT == n_warps, "warp w makes the inputs of token w of a stage");
        static_assert(4 * warp_size == S_v, "a lane takes 4 channels of q and of k");
        static_assert(RING >= NT + 3 && (RING & (RING - 1)) == 0, "the ring holds the 3 rows before a stage and the stage");
        float * ring = sm + NT * TOK;
        const auto slot = [&](const int t) {
            return ((t + 3) & (RING - 1)) * RAW;
        };
        const int  w     = threadIdx.y;
        const bool has_v = 4 * lane < BC;
        const int  chq   = iq1 * S_v;
        const int  chk   = ca.key_ch + iq1 * S_v;
        const int  chv   = 2 * ca.key_ch + h_idx * S_v + slice * BC;

        // the conv state of the batch: the inputs of tokens -3, -2, -1
        for (int f = tid; f < 3 * RAW; f += n_thr) {
            const int i  = f / RAW;
            const int e  = f - i * RAW;
            const int ch = e < S_v ? chq + e : e < 2 * S_v ? chk + (e - S_v) : chv + (e - 2 * S_v);
            ring[slot(i - 3) + e] = ca.past[ch * 3 + i];
        }

        float4 xq = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 xk = xq;
        float4 xv = xq;
        const auto load_raw = [&](const int t0) {
            const int nt = min(NT, (int) n_tokens - t0);
            if (w < nt) {
                xq = *(const float4 *) (q_h + (t0 + w) * sq2 + 4 * lane);
                xk = *(const float4 *) (k_h + (t0 + w) * sq2 + 4 * lane);
                if (has_v) {
                    xv = *(const float4 *) (v_h + (t0 + w) * sv2 + 4 * lane);
                }
            }
            if (tid < nt) {
                const int64_t gb_offset = gb_h + (t0 + tid) * sb2;
                b_r = beta[gb_offset];
                g_r = g[gb_offset];
            }
        };

        // conv + SiLU of channels ch0 .. ch0 + 3 of token t: x3 is its input, the 3 before come from the ring
        const auto conv4 = [&](const int t, const float4 x3, const int goff, const int ch0) {
            float4 x[4];
#pragma unroll
            for (int j = 0; j < 3; ++j) {
                x[j] = *(const float4 *) (ring + slot(t + j - 3) + goff + 4 * lane);
            }
            x[3] = x3;
            float y[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float4 w4 = *(const float4 *) (ca.weight + (ch0 + i) * ggml_qwen35_convpf_n_conv);
                const float wj[4] = { w4.x, w4.y, w4.z, w4.w };
                const float b = 0.0f;
                float sumf = 0.0f;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float xj = i == 0 ? x[j].x : i == 1 ? x[j].y : i == 2 ? x[j].z : x[j].w;
                    sumf += xj * wj[j];
                }
                sumf += b;
                y[i] = ggml_cuda_op_silu_single(sumf);
            }
            return make_float4(y[0], y[1], y[2], y[3]);
        };

        // the L2 norm of a row of 128 channels, 4 per lane
        const auto l2 = [&](const float4 xs) {
            float tmp = 0.0f;
            tmp += xs.x*xs.x + xs.y*xs.y + xs.z*xs.z + xs.w*xs.w;
            tmp = warp_reduce_sum(tmp);
            const float rscale = rsqrtf(tmp / ca.ncols + ca.eps);

            float4 r = make_float4(rscale*xs.x, rscale*xs.y, rscale*xs.z, rscale*xs.w);
            r.x *= ca.scale;
            r.y *= ca.scale;
            r.z *= ca.scale;
            r.w *= ca.scale;
            return r;
        };

        static_assert(!PREFETCH_Z || RING_NORM, "Z requires the fused norm");
        float4 early_z = {};
        const auto finish_row = [&](int t) {
            const float * z = norm.z + t*norm.stride + h_idx*S_v;
            const float4 o = q35moe_pfq8_gnorm_row<true, PREFETCH_Z>(ring_row(t), z, norm.weight, S_v, lane, norm.eps, early_z);
            q35moe_pfq8_store(o, norm.y, h_idx*n_tokens + t, 4*lane);
        };
        load_raw(0);
        for (int t0 = 0; t0 < n_tokens; t0 += NT) {
            const int nt = min(NT, (int) n_tokens - t0);
            // the ring slots of this stage were last read before the second barrier of the stage before
            if (w < nt) {
                float * r_row = ring + slot(t0 + w);
                *(float4 *) (r_row + 4 * lane)       = xq;
                *(float4 *) (r_row + S_v + 4 * lane) = xk;
                if (has_v) {
                    *(float4 *) (r_row + 2 * S_v + 4 * lane) = xv;
                }
            }
            // the inputs are in the ring, the products of the stage before are done
            __syncthreads();
            if constexpr (RING_NORM) {
                if (t0 > 0) {
                    finish_row(t0 - NT + w);
                }
            }
            if (w < nt) {
                const float4 yq = l2(conv4(t0 + w, xq, 0, chq + 4 * lane));
                const float4 yk = l2(conv4(t0 + w, xk, S_v, chk + 4 * lane));
                // value e of k (q) is row r = e / 8 of lane e % 8, as in store_stage
                const int e0 = 4 * lane;
                float * k_row = sm + w * TOK + (e0 & 7) * ROW + (e0 >> 3);
                float * q_row = k_row + KQ;
                k_row[0 * ROW] = yk.x; k_row[1 * ROW] = yk.y; k_row[2 * ROW] = yk.z; k_row[3 * ROW] = yk.w;
                q_row[0 * ROW] = yq.x; q_row[1 * ROW] = yq.y; q_row[2 * ROW] = yq.z; q_row[3 * ROW] = yq.w;
                if (has_v) {
                    *(float4 *) (sm + w * TOK + 2 * KQ + 4 * lane) = conv4(t0 + w, xv, 2 * S_v, chv + 4 * lane);
                }
            }
            if (tid < nt) {
                sm[tid * TOK + 2 * KQ + BC]     = b_r;
                sm[tid * TOK + 2 * KQ + BC + 1] = expf(g_r);
            }
            __syncthreads();
            if (t0 + NT < n_tokens) {
                load_raw(t0 + NT);
            }
            if constexpr (PREFETCH_Z) {
                // Keep this row until the next stage finishes it, or until the final drain.
                if (w < nt) {
                    early_z = ((const float4 *) (norm.z + (t0 + w)*norm.stride + h_idx*S_v))[lane];
                }
            }
            tokens(t0);
        }
        if constexpr (RING_NORM) {
            __syncthreads();
            const int last = ((int) n_tokens - 1)/NT*NT + w;
            if (last < n_tokens) {
                finish_row(last);
            }
        }
    }

    // one slot: the state after the last token
#pragma unroll
    for (int c = 0; c < NC; ++c) {
#pragma unroll
        for (int r = 0; r < rows_per_lane; r++) {
            const int i = r * lanes_per_col + lane_in_col;
            state[col[c] * S_v + i] = s_shard[c][r];
        }
    }
}

__launch_bounds__(ggml_cuda_get_physical_warp_size() * q35moe_gdnpf_sync_warps, 2)
static __global__ void q35moe_gdnpf_lds(
        const float * q, const float * k, const float * v, const float * g, const float * beta,
        const float * curr_state, float * dst, float * state,
        int64_t H, int64_t n_tokens,
        int64_t sq1, int64_t sq2, int64_t sq3,
        int64_t sv1, int64_t sv2, int64_t sv3,
        int64_t sb1, int64_t sb2, int64_t sb3,
        const uint3 neqk1_magic, const uint3 rq3_magic,
        float scale) {
    constexpr int NC = q35moe_gdnpf_lds_cols;
    __shared__ float4 smem4[q35moe_gdnpf_lds_tokens * q35moe_gdnpf_lds_tok<NC>() / 4];
    q35moe_gdnpf_lds_body<NC>(smem4, q, k, v, g, beta, curr_state, dst, state, H, n_tokens,
        sq1, sq2, sq3, sv1, sv2, sv3, sb1, sb2, sb3, neqk1_magic, rq3_magic, scale);
}

// at least 4 waves per SIMD (256 vector registers or fewer, 2 blocks per WGP): under the 160 of 3 blocks per WGP the 4 columns spill
__launch_bounds__(ggml_cuda_get_physical_warp_size() * q35moe_gdnpf_sync_warps, 4)
static __global__ void q35moe_gdnpf_lds4(
        const float * q, const float * k, const float * v, const float * g, const float * beta,
        const float * curr_state, float * dst, float * state,
        int64_t H, int64_t n_tokens,
        int64_t sq1, int64_t sq2, int64_t sq3,
        int64_t sv1, int64_t sv2, int64_t sv3,
        int64_t sb1, int64_t sb2, int64_t sb3,
        const uint3 neqk1_magic, const uint3 rq3_magic,
        float scale) {
    constexpr int NC = q35moe_gdnpf_lds4_cols;
    __shared__ float4 smem4[q35moe_gdnpf_lds_tokens * q35moe_gdnpf_lds_tok<NC>() / 4];
    q35moe_gdnpf_lds_body<NC>(smem4, q, k, v, g, beta, curr_state, dst, state, H, n_tokens,
        sq1, sq2, sq3, sv1, sv2, sv3, sb1, sb2, sb3, neqk1_magic, rq3_magic, scale);
}

// gdnpf_conv: q, k and v are the rows before the conv (one sequence), ca the conv state, the weights and the L2 norm
template <int NC>
__launch_bounds__(ggml_cuda_get_physical_warp_size() * q35moe_gdnpf_sync_warps, 4)
static __global__ void q35moe_gdnpf_conv(
        const float * q, const float * k, const float * v, const float * g, const float * beta,
        const float * curr_state, float * dst, float * state,
        int64_t H, int64_t n_tokens,
        int64_t sq1, int64_t sq2, int64_t sq3,
        int64_t sv1, int64_t sv2, int64_t sv3,
        int64_t sb1, int64_t sb2, int64_t sb3,
        const uint3 neqk1_magic, const uint3 rq3_magic,
        float scale, const q35moe_gdnpf_conv_args ca) {
    __shared__ float4 smem4[q35moe_gdnpf_conv_smem<NC>() / 4];
    q35moe_gdnpf_lds_body<NC, true>(smem4, q, k, v, g, beta, curr_state, dst, state, H, n_tokens,
        sq1, sq2, sq3, sv1, sv2, sv3, sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, ca);
}

// gdnpf_conv uses the LDS4 head map and float4 rows. Only the dense fused op can run below the standalone sync threshold.
static bool q35moe_gdnpf_conv_supported(const int device, const ggml_tensor * op) {
    const auto & info = ggml_cuda_info().devices[device];
    if (info.cc != GGML_CUDA_CC_OFFSET_AMD + 0x1103 || info.warp_size != 32 || !ggml_q35moe_is_gdnpf_conv(op)) {
        return false;
    }
    const bool dense = ggml_get_op_params_i32(op, ggml_q35moe_gdnpf_conv_slot_model) == ggml_qwen35_convl2_model_qwen35;
    if (!ggml_kperf_on(dense ? GGML_KPERF_QWEN35_GDNPF_LDS4 : GGML_KPERF_QWEN35MOE_GDNPF_LDS4)) {
        return false;
    }
    const ggml_tensor * cur = op->src[0];
    const int64_t n_k = ggml_get_op_params_i32(op, ggml_q35moe_gdnpf_conv_slot_n_k_heads);
    const int64_t H   = op->src[5]->ne[2];
    const int64_t n_z = (q35moe_gdnpf_S_v / q35moe_gdnpf_lds_bcols<q35moe_gdnpf_lds4_cols>()) * (H / 8);
    const bool width_ok = cur->ne[1] >= q35moe_gdnpf_sync_min_tokens ||
        (dense && cur->ne[1] >= 256 && ggml_kperf_on(GGML_KPERF_QWEN35_GDNPF_SMALL));
    return H == 2*n_k && n_k % 4 == 0 && H % 8 == 0 && width_ok && cur->nb[1] % 16 == 0 &&
        cur->view_offs % 16 == 0 && op->src[2]->view_offs % 16 == 0 && n_z <= 65535 && H*q35moe_gdnpf_S_v <= INT32_MAX/4;
}

static void q35moe_gdnpf_conv_launch(ggml_backend_cuda_context & ctx, ggml_tensor * op, float * state_dst) {
    constexpr int S_v = q35moe_gdnpf_S_v;
    constexpr int NC  = q35moe_gdnpf_lds4_cols;
    const ggml_tensor * cur  = op->src[0];
    const ggml_tensor * beta = op->src[4];
    const int64_t n_k      = ggml_get_op_params_i32(op, ggml_q35moe_gdnpf_conv_slot_n_k_heads);
    const int64_t H        = op->src[5]->ne[2];
    const int64_t n_tokens = cur->ne[1];
    const int64_t key      = n_k*S_v;
    const float * x        = (const float *) cur->data;
    GGML_ASSERT(((uintptr_t) x) % 16 == 0);

    q35moe_gdnpf_conv_args ca;
    ca.past   = (const float *) op->src[1]->data;
    ca.weight = (const float *) op->src[2]->data;
    ca.key_ch = (int) key;
    ca.ncols  = S_v;
    ca.eps    = ggml_get_op_params_f32(op, ggml_q35moe_gdnpf_conv_slot_eps);
    ca.scale  = ggml_get_op_params_f32(op, ggml_q35moe_gdnpf_conv_slot_scale);

    // the strides and the scale of ggml_cuda_op_gated_delta_net for q, k and v views of these rows
    const int64_t sx  = cur->nb[1] / sizeof(float);
    const int64_t sb1 = beta->nb[1] / sizeof(float);
    const int64_t sb2 = beta->nb[2] / sizeof(float);
    const int64_t sb3 = beta->nb[3] / sizeof(float);
    const float scale = 1.0f / sqrtf((float) S_v);
    float * dst_d   = (float *) op->data;
    float * state_d = state_dst ? state_dst : dst_d + S_v * H * n_tokens;

    const bool dense = ggml_get_op_params_i32(op, ggml_q35moe_gdnpf_conv_slot_model) == ggml_qwen35_convl2_model_qwen35;
    if (ggml_kperf_trace(dense ? GGML_KPERF_QWEN35_GDNPF_CONV : GGML_KPERF_QWEN35MOE_GDNPF_CONV)) {
        GGML_LOG_INFO("%s_GDNPF_CONV_HIT heads=%lld k_heads=%lld tokens=%lld state=%s\n", dense ? "QWEN35" : "Q35MOE",
            (long long) H, (long long) n_k, (long long) n_tokens, state_dst ? "cache" : "tail");
    }
    const dim3 grid(8, 1, (S_v / q35moe_gdnpf_lds_bcols<NC>()) * (H / 8));
    const dim3 block(32, q35moe_gdnpf_sync_warps, 1);
    q35moe_gdnpf_conv<NC><<<grid, block, 0, ctx.stream()>>>(x, x + key, x + 2*key, (const float *) op->src[3]->data, (const float *) beta->data,
        (const float *) op->src[5]->data, dst_d, state_d, H, n_tokens, S_v, sx, sx*n_tokens, S_v, sx, sx*n_tokens, sb1, sb2, sb3,
        init_fastdiv_values(n_k), init_fastdiv_values(1), scale, ca);
    CUDA_CHECK(cudaGetLastError());
}

// the model of the mark (ggml_gdnpf_model_*) if the node takes the kernel, else 0
static int32_t q35moe_gdnpf_supported(const int device, const ggml_tensor * gdn) {
    const auto & info = ggml_cuda_info().devices[device];
    return info.cc == GGML_CUDA_CC_OFFSET_AMD + 0x1103 && info.warp_size == 32 ? ggml_q35moe_gdnpf_model(gdn) : 0;
}

// the arguments and the block layout of launch_gated_delta_net
static void q35moe_gdnpf_launch(
        const float * q_d, const float * k_d, const float * v_d, const float * g_d, const float * b_d, const float * s_d,
        float * dst_d, float * state_d, const int64_t H, const int64_t n_tokens, const int64_t n_seqs,
        const int64_t sq1, const int64_t sq2, const int64_t sq3, const int64_t sv1, const int64_t sv2, const int64_t sv3,
        const int64_t sb1, const int64_t sb2, const int64_t sb3, const int64_t neqk1, const int64_t rq3, const float scale,
        const int32_t model, cudaStream_t stream) {
    constexpr int S_v           = q35moe_gdnpf_S_v;
    constexpr int cols_per_warp = q35moe_gdnpf_cols_per_warp;
    const int nsm = ggml_cuda_info().devices[ggml_cuda_get_device()].nsm;
    int num_warps = 4;
    while (num_warps > 1 && H*n_seqs*(S_v / (cols_per_warp * num_warps)) < nsm) {
        num_warps /= 2;
    }
    const dim3 grid_dims(H, n_seqs, (S_v + cols_per_warp * num_warps - 1) / (cols_per_warp * num_warps));
    const dim3 block_dims(32, num_warps, 1);

    const bool qwen35 = model == ggml_gdnpf_model_qwen35;
    static bool logged_use[2] = {};
    if (!logged_use[qwen35]) {
        logged_use[qwen35] = true;
        GGML_LOG_INFO("%s: %s.gdnpf is used, heads = %lld, tokens = %lld, sequences = %lld\n", __func__, qwen35 ? "qwen35" : "qwen35moe",
            (long long) H, (long long) n_tokens, (long long) n_seqs);
    }
    if (qwen35 && ggml_kperf_trace(GGML_KPERF_QWEN35_GDNPF)) {
        GGML_LOG_INFO("QWEN35_GDNPF_HIT heads=%lld tokens=%lld sequences=%lld\n", (long long) H, (long long) n_tokens, (long long) n_seqs);
    }

    // gdnpf_order: value heads h and h + neqk1 read the same q and k rows; groups of 8 heads keep them in L2
    const ggml_kperf order = qwen35 ? GGML_KPERF_QWEN35_GDNPF_ORDER : GGML_KPERF_QWEN35MOE_GDNPF_ORDER;
    const bool qk_groups = ggml_kperf_on(order) && num_warps == 4 && H == 2 * neqk1 && neqk1 % 4 == 0;

    // gdnpf_sync: the head groups of gdnpf_order in blocks of 8 warps with a barrier every 128 tokens
    const ggml_kperf sync_entry = qwen35 ? GGML_KPERF_QWEN35_GDNPF_SYNC : GGML_KPERF_QWEN35MOE_GDNPF_SYNC;
    const bool sync = qk_groups && n_tokens * n_seqs >= q35moe_gdnpf_sync_min_tokens && ggml_kperf_on(sync_entry);

    if (qk_groups && ggml_kperf_trace(order)) {
        GGML_LOG_INFO("%s_GDNPF_ORDER_HIT heads=%lld tokens=%lld sequences=%lld\n", qwen35 ? "QWEN35" : "Q35MOE",
            (long long) H, (long long) n_tokens, (long long) n_seqs);
    }

    // one slot: the state after the last token
    if (sync) {
        if (ggml_kperf_trace(sync_entry)) {
            GGML_LOG_INFO("%s_GDNPF_SYNC_HIT heads=%lld tokens=%lld sequences=%lld\n", qwen35 ? "QWEN35" : "Q35MOE",
                (long long) H, (long long) n_tokens, (long long) n_seqs);
        }
        const dim3 grid_sync(8, n_seqs, (S_v / (cols_per_warp * q35moe_gdnpf_sync_warps)) * (H / 8));
        const dim3 block_sync(32, q35moe_gdnpf_sync_warps, 1);
        // gdnpf_lds: float4 loads of q, k and v rows, float4 stores of the output
        const bool a16 = (((uintptr_t) q_d | (uintptr_t) k_d | (uintptr_t) v_d | (uintptr_t) dst_d) % 16) == 0 &&
            (sq1 | sq2 | sq3 | sv1 | sv2 | sv3) % 4 == 0;
        const ggml_kperf lds4_entry = qwen35 ? GGML_KPERF_QWEN35_GDNPF_LDS4 : GGML_KPERF_QWEN35MOE_GDNPF_LDS4;
        if (a16 && (qwen35 ? ggml_kperf_on(lds4_entry) : ggml_kperf_on(GGML_KPERF_QWEN35MOE_GDNPF_LDS))) {
            if (!qwen35 && ggml_kperf_trace(GGML_KPERF_QWEN35MOE_GDNPF_LDS)) {
                GGML_LOG_INFO("Q35MOE_GDNPF_LDS_HIT heads=%lld tokens=%lld sequences=%lld\n", (long long) H, (long long) n_tokens, (long long) n_seqs);
            }
            if (qwen35 || ggml_kperf_on(lds4_entry)) {
                // gdnpf_lds4: 4 state columns per lane, one block per value head
                if (ggml_kperf_trace(lds4_entry)) {
                    GGML_LOG_INFO("%s_GDNPF_LDS4_HIT heads=%lld tokens=%lld sequences=%lld\n", qwen35 ? "QWEN35" : "Q35MOE", (long long) H, (long long) n_tokens, (long long) n_seqs);
                }
                const dim3 grid_lds4(8, n_seqs, (S_v / q35moe_gdnpf_lds_bcols<q35moe_gdnpf_lds4_cols>()) * (H / 8));
                q35moe_gdnpf_lds4<<<grid_lds4, block_sync, 0, stream>>>(q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H, n_tokens,
                    sq1, sq2, sq3, sv1, sv2, sv3, sb1, sb2, sb3, init_fastdiv_values(neqk1), init_fastdiv_values(rq3), scale);
            } else {
                const dim3 grid_lds(8, n_seqs, (S_v / q35moe_gdnpf_lds_bcols<q35moe_gdnpf_lds_cols>()) * (H / 8));
                q35moe_gdnpf_lds<<<grid_lds, block_sync, 0, stream>>>(q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H, n_tokens,
                    sq1, sq2, sq3, sv1, sv2, sv3, sb1, sb2, sb3, init_fastdiv_values(neqk1), init_fastdiv_values(rq3), scale);
            }
        } else {
            q35moe_gdnpf_sync<<<grid_sync, block_sync, 0, stream>>>(q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H, n_tokens,
                sq1, sq2, sq3, sv1, sv2, sv3, sb1, sb2, sb3, init_fastdiv_values(neqk1), init_fastdiv_values(rq3), scale);
        }
    } else if (qk_groups) {
        const dim3 grid_groups(8, n_seqs, grid_dims.z * (H / 8));
        q35moe_gdnpf<true><<<grid_groups, block_dims, 0, stream>>>(q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H, n_tokens,
            sq1, sq2, sq3, sv1, sv2, sv3, sb1, sb2, sb3, init_fastdiv_values(neqk1), init_fastdiv_values(rq3), scale, 0, 1);
    } else {
        q35moe_gdnpf<false><<<grid_dims, block_dims, 0, stream>>>(q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H, n_tokens,
            sq1, sq2, sq3, sv1, sv2, sv3, sb1, sb2, sb3, init_fastdiv_values(neqk1), init_fastdiv_values(rq3), scale, 0, 1);
    }
    CUDA_CHECK(cudaGetLastError());
}
