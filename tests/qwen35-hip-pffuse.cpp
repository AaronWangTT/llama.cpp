// Fixture for the prompt kernels of qwen35 (Qwen3.5 dense, 2560 values per token) on gfx1103:
//   qwen35.normq_ffn and normq_attn write DS4 in the residual norm for the following projections (--normq)
//   qwen35.agate_ds4  attention gate from the Q/gate view directly to a DS4 projection input (--agate)
//   qwen35.gnorm_ds4  the gated delta net norm writes DS4 activations for a Q5_K output product (--gnorm)
//   qwen35.xs_dots, qwen35.xs_stripe   32/64-column core with a shared tail (--edge)
//   qwen35.xs_bal144, qwen35.xs_bal160   balanced WMMA extensions (--edge)
//   qwen35.xs_share, qwen35.xs_wide     shared weights and wide remainders (--edge)
//   qwen35.xs_narrow, qwen35.xs_edge6   two-wave tails after full tiles (--edge)
//   qwen35.xs_short   one or two full tiles before a dense K-quant tail (--short)
//   qwen35.xs_body    full J128 tiles before a short Q4_K / Q5_K tail (--body)
//   qwen35.upq8       a dense Q4_K up product writes the quantized SwiGLU values, also on partial XS tiles with qwen35.upq8_tail (--body)
//   qwen35.gluq8      the SwiGLU of the feed-forward writes the Q8_1 copy that the down product on MMQ reads (q35moe-exptail.cuh, mmq.cu)
//   qwen35.qshare     the Q4_K / Q5_K products of one block input share one Q8_1 copy (q35moe-qshare.cuh)
//   qwen35.pfaddnorm  the residual add and the block norm after it in one kernel (q35moe-pfq8.cuh)
// Every graph runs through the scheduler as llama.cpp runs it. The fixture prints a hash of all results; it must be the same with the
// entries on and off (GGML_KPERF_OFF), and with qwen35.q6k_mmq on and off each. With GGML_KPERF_TRACE (the fixture sets it) the backend
// logs every fused kernel; the fixture checks these counts: the expected number with the entries on, none with them off.
// Nodes are marked for the fused kernels (ggml_q35moe_fuse_mark) as the graph code of qwen35 marks them without an eval callback.
// Cases in which a path must not run: a second reader of the SwiGLU, no mark (eval callback), 8 tokens or fewer (MMVQ), a Q6_K down of
// more than 128 tokens with qwen35.q6k_mmq off (hipBLAS), a norm changed in place between its products (the copy is dropped), a Q6_K v and
// the Q8_0 alpha / beta (they quantize their own input), an add that is not marked, a norm with a second reader, an ADD or ROPE right after
// the norm (fused by the stock graph loop), an add marked without an entry or with the entry of qwen35moe.pfres (rules of 2048 values).
//   [GGML_KPERF_OFF=qwen35.gluq8,qwen35.qshare,qwen35.pfaddnorm] [GGML_QWEN35_Q6K_MMQ=1] qwen35-hip-pffuse ABS_LIBDIR
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-kperf.h"
#include "ggml-q35moe-ffn.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <string>
#include <utility>
#include <vector>

constexpr int N    = 2560;
constexpr int N_FF = 9216;

enum { W_GATE, W_UP, W_DOWN4, W_DOWN6, W_QKV, W_Z, W_BETA, W_ALPHA, W_Q, W_K, W_V4, W_V6, W_NORM,
       W_SSM_NORM, W_SSM_NORM_64, W_SSM_OUT, W_SSM_SMALL, W_SSM_24H, W_SSM_Q4, W_SSM_ROWS, W_SSM_OTHER, W_SSM_30H, W_AGATE, W_AGATE_SMALL, W_AGATE_Q5, W_AGATE_OTHER, N_W };

struct weight_def {
    const char * name;
    ggml_type    type;
    int64_t      ne[2];
};

// names and types of Qwen3.5-4B-Q4_K_M, fewer rows for the block input products
static const weight_def defs[N_W] = {
    { "blk.0.ffn_gate.weight",     GGML_TYPE_Q4_K, { N,    N_FF } },
    { "blk.0.ffn_up.weight",       GGML_TYPE_Q4_K, { N,    N_FF } },
    { "blk.0.ffn_down.weight",     GGML_TYPE_Q4_K, { N_FF, N    } },
    { "blk.1.ffn_down.weight",     GGML_TYPE_Q6_K, { N_FF, N    } },
    { "blk.0.attn_qkv.weight",     GGML_TYPE_Q5_K, { N,    1024 } },
    { "blk.0.attn_gate.weight",    GGML_TYPE_Q4_K, { N,    512  } },
    { "blk.0.ssm_beta.weight",     GGML_TYPE_Q8_0, { N,    32   } },
    { "blk.0.ssm_alpha.weight",    GGML_TYPE_Q8_0, { N,    32   } },
    { "blk.3.attn_q.weight",       GGML_TYPE_Q4_K, { N,    1024 } },
    { "blk.3.attn_k.weight",       GGML_TYPE_Q4_K, { N,    256  } },
    { "blk.3.attn_v.weight",       GGML_TYPE_Q4_K, { N,    256  } },
    { "blk.7.attn_v.weight",       GGML_TYPE_Q6_K, { N,    256  } },
    { "blk.0.attn_norm.weight",    GGML_TYPE_F32,  { N,    1    } },
    // --gnorm only
    { "blk.0.ssm_norm.weight",     GGML_TYPE_F32,  { 128,  1    } },
    { "blk.1.ssm_norm.weight",     GGML_TYPE_F32,  { 64,   1    } },
    { "blk.0.ssm_out.weight",      GGML_TYPE_Q5_K, { 4096, N    } },
    { "blk.1.ssm_out.weight",      GGML_TYPE_Q5_K, { 4096, 512  } },
    { "blk.2.ssm_out.weight",      GGML_TYPE_Q5_K, { 3072, 512  } },
    { "blk.4.ssm_out.weight",      GGML_TYPE_Q4_K, { 4096, 512  } },
    { "blk.5.ssm_out.weight",      GGML_TYPE_Q5_K, { 4096, 480  } },
    { "blk.3.attn_output.weight",  GGML_TYPE_Q5_K, { 4096, 512  } },
    { "blk.6.ssm_out.weight",      GGML_TYPE_Q5_K, { 3840, 512  } },
    // --agate only
    { "blk.3.attn_output.weight", GGML_TYPE_Q4_K, { 4096, N    } },
    { "blk.7.attn_output.weight", GGML_TYPE_Q4_K, { 3072, 512  } },
    { "blk.3.attn_output.weight", GGML_TYPE_Q5_K, { 4096, N    } },
    { "blk.0.ssm_out.weight",     GGML_TYPE_Q4_K, { 4096, N    } },
};

static void check(bool ok, const char * what) {
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", what); std::exit(1); }
}

// counts of the trace lines of the backend since the last reset
struct counts {
    int gluq8   = 0;
    int upq8    = 0;
    int split   = 0; // split products that also write the quantized SwiGLU
    int kept    = 0; // qshare: products that quantized and kept their input
    int shared  = 0; // qshare: products that took the input of the product before
    int addnorm = 0;
    int pfres   = 0; // qwen35moe.pfres kernels: none at 2560 values
    bool operator==(const counts & o) const {
        return gluq8 == o.gluq8 && upq8 == o.upq8 && split == o.split && kept == o.kept && shared == o.shared && addnorm == o.addnorm && pfres == o.pfres;
    }
};
static counts g_got;
static int dm4 = 0, dm5 = 0, dm_up = 0;
static int packed = 0, packed_up = 0, roll5 = 0, vec6 = 0;
static int normq_ffn = 0, normq_attn = 0;
static int agate_hits = 0;
static int gnorm_hits = 0;
static char gnorm_line[96];

struct body_counts {
    int cols = 0;
    int q4 = 0, q5 = 0, tail = 0;
    int split = 0, d4 = 0, xs4 = 0, xs5 = 0;
    int narrow4 = 0, narrow5 = 0, edge6 = 0, split32 = 0;
    int share4 = 0, share5 = 0, share6 = 0, share_up = 0, share_d4 = 0;
    int wide4 = 0, wide5 = 0, wide6 = 0, wide_up = 0;
    int dots = 0, stripe = 0, ext4 = 0, ext5 = 0, ext_up = 0, ext_d4 = 0, split_dot = 0;
    int bal4 = 0, bal5 = 0, bal6 = 0, bal_up = 0, bal_d4 = 0, split_bal = 0;
};
static body_counts g_body;
static std::vector<std::string> short_lines;

static bool xs_short(int n) {
    return ((n >= 129 && n <= 162) || (n >= 193 && n <= 224) || (n >= 257 && n <= 352)) &&
           ggml_kperf_on(GGML_KPERF_QWEN35_XS_SHORT);
}

static bool short_q45(int n) {
    if (n >= 129 && n <= 160 && !ggml_kperf_on(GGML_KPERF_QWEN35_XS_NARROW)) {
        return false;
    }
    if ((n == 161 || n == 162) && (!ggml_kperf_on(GGML_KPERF_QWEN35_XS_WIDE) || !ggml_kperf_on(GGML_KPERF_QWEN35_XS_DOTS))) {
        return false;
    }
    return xs_short(n);
}

static bool split_q4(int n) {
    return n%128 > 0 && n%128 <= 64 && ggml_kperf_on(GGML_KPERF_QWEN35_XS_SPLIT) &&
           (n >= 385 || (short_q45(n) && ggml_kperf_on(GGML_KPERF_QWEN35_XS_BODY) && ggml_kperf_on(GGML_KPERF_QWEN35_XS_DM4)));
}

static bool absorb_q45(int n, int rows) {
    const int r = n%128;
    return rows >= 2048 && r > 0 && r <= 16 && ggml_kperf_on(GGML_KPERF_QWEN35_XS_NARROW) &&
           ggml_kperf_on(r <= 2 ? GGML_KPERF_QWEN35_XS_SHARE : GGML_KPERF_QWEN35_XS_BAL144);
}

static void log_callback(ggml_log_level level, const char * text, void *) {
    int nodes = 0, a = 0, b = 0;
    if (std::strstr(text, "QWEN35_XS_SHORT_HIT")) {
        short_lines.emplace_back(text);
        return;
    }
    if (std::strstr(text, "QWEN35_XS_DOTS_HIT") || std::strstr(text, "QWEN35_XS_STRIPE_HIT")) {
        int rows, k, n, core, extra, up, d4;
        char mode[8], type[8];
        check(std::sscanf(text, "QWEN35_XS_%7[A-Z]_HIT type=%7s rows=%d k=%d cols=%d core=%d extra=%d upq8=%d d4=%d",
                          mode, type, &rows, &k, &n, &core, &extra, &up, &d4) == 9 && n == g_body.cols && (n >= 417 || xs_short(n)) &&
              rows >= 1024 && rows%128 == 0 && (!d4 || up), "tail extension trace");
        const int r = n%128;
        if (!std::strcmp(mode, "DOTS")) {
            check((core == 32 || core == 64) && (extra == 1 || extra == 2) && core+extra == r, "dot extension size");
            ++g_body.dots;
        } else {
            check(core == 64 && r >= 67 && r <= 96 && extra == (r <= 80 ? 16 : 32), "stripe extension size");
            ++g_body.stripe;
        }
        if (!std::strcmp(type, "q4_K")) { ++g_body.ext4; }
        else { check(!std::strcmp(type, "q5_K") && !up, "tail extension type"); ++g_body.ext5; }
        g_body.ext_up += up;
        g_body.ext_d4 += d4;
        return;
    }
    if (std::strstr(text, "QWEN35_XS_BAL")) {
        int width, n, rows, k, prefix, up, d4;
        char type[8];
        check(std::sscanf(text, "QWEN35_XS_BAL%d_HIT type=%7s rows=%d k=%d cols=%d prefix=%d upq8=%d d4=%d",
                          &width, type, &rows, &k, &n, &prefix, &up, &d4) == 8 && n == g_body.cols && rows%128 == 0 &&
              (prefix >= 256 || xs_short(n)) && prefix == n/128*128 - 128 && (!d4 || up), "balanced extent");
        const int r = n%128;
        const bool q6 = !std::strcmp(type, "q6_K"), q5 = !std::strcmp(type, "q5_K");
        if (width == 144) {
            check(r >= (q6 ? 5 : 3) && r <= 16 && (n >= 512 || rows >= 2048), "J144 range");
        } else {
            check(width == 160 && r >= (q5 ? 17 : 25) && r <= 32 && n >= 512 && rows >= 2048 && !up, "J160 range");
        }
        if (q6) { ++g_body.bal6; }
        else if (q5) { ++g_body.bal5; }
        else { check(!std::strcmp(type, "q4_K"), "balanced type"); ++g_body.bal4; }
        check(!up || (!q5 && !q6), "balanced up type");
        g_body.bal_up += up;
        g_body.bal_d4 += d4;
        return;
    }
    if (std::strstr(text, "QWEN35_XS_SHARE_HIT")) {
        int n, rows, k, prefix, dot, up, d4;
        char type[8];
        check(std::sscanf(text, "QWEN35_XS_SHARE_HIT type=%7s rows=%d k=%d cols=%d prefix=%d dot=%d upq8=%d d4=%d",
                          type, &rows, &k, &n, &prefix, &dot, &up, &d4) == 8 && n == g_body.cols && rows%128 == 0 &&
              (prefix >= 256 || xs_short(n)) && prefix%128 == 0 && prefix + 128 + dot == n && dot >= 1 && dot <= 4, "shared tile extent");
        check((!up || !std::strcmp(type, "q4_K")) && (!d4 || up) && (n >= 512 || rows >= 2048), "shared tile layout");
        if (!std::strcmp(type, "q6_K")) {
            ++g_body.share6;
        } else {
            check(dot <= 2, "Q4/Q5 shared columns");
            if (!std::strcmp(type, "q5_K")) { ++g_body.share5; }
            else { check(!std::strcmp(type, "q4_K"), "shared type"); ++g_body.share4; }
        }
        g_body.share_up += up;
        g_body.share_d4 += d4;
        return;
    }
    if (std::strstr(text, "QWEN35_XS_WIDE_HIT")) {
        int n, rows, k, width, up;
        char type[8];
        check(std::sscanf(text, "QWEN35_XS_WIDE_HIT type=%7s rows=%d k=%d cols=%d J=%d upq8=%d",
                          type, &rows, &k, &n, &width, &up) == 6 && n == g_body.cols && rows%128 == 0 &&
              (n >= 417 || (xs_short(n) && rows >= 1024 && std::strcmp(type, "q6_K"))) && n%128 > 32 && width >= n%128, "wide tile extent");
        const int r = n%128;
        if (!std::strcmp(type, "q4_K")) {
            check(width == (r <= 48 ? 48 : 96), "wide Q4 width");
            ++g_body.wide4;
        } else if (!std::strcmp(type, "q5_K")) {
            check(!up && width == (r <= 48 ? 48 : r <= 96 ? 96 : 128), "wide Q5 width");
            ++g_body.wide5;
        } else {
            check(!up && !std::strcmp(type, "q6_K") && width == (r <= 48 ? 48 : r <= 64 ? 64 : 128), "wide Q6 width");
            ++g_body.wide6;
        }
        g_body.wide_up += up;
        return;
    }
    if (std::strstr(text, "QWEN35_XS_NARROW_HIT")) {
        int n, rows, k;
        char type[8];
        check(std::sscanf(text, "QWEN35_XS_NARROW_HIT type=%7s rows=%d k=%d cols=%d", type, &rows, &k, &n) == 4 &&
              n == g_body.cols && (n >= 385 || (xs_short(n) && rows >= 1024)) && n%128 >= 1 && n%128 <= 32, "narrow columns");
        if (!std::strcmp(type, "q4_K")) {
            ++g_body.narrow4;
        } else {
            check(!std::strcmp(type, "q5_K"), "narrow type");
            ++g_body.narrow5;
        }
        return;
    }
    if (std::strstr(text, "QWEN35_XS_EDGE6_HIT")) {
        int n, rows, k;
        check(std::sscanf(text, "QWEN35_XS_EDGE6_HIT rows=%d k=%d cols=%d", &rows, &k, &n) == 3 && n == g_body.cols &&
              (n >= 385 || xs_short(n)) && n%128 >= 1 && n%128 <= 32 && ((k == N && rows == 1024) ||
              (k == N_FF && (rows == N || rows == 1024 || rows == 1920 || rows == 2048))), "Q6 edge shape");
        ++g_body.edge6;
        return;
    }
    if (std::strstr(text, "QWEN35_XS_BODY_HIT")) {
        char type[8];
        int rows, k, cols, body, tail;
        check(std::sscanf(text, "QWEN35_XS_BODY_HIT type=%7s rows=%d k=%d cols=%d body=%d tail=%d", type, &rows, &k, &cols, &body, &tail) == 6 &&
              cols == g_body.cols && body == cols/128*128 && tail == cols%128, "XS body trace shape");
        if (!std::strcmp(type, "q4_K")) {
            check((k == N && (rows == N_FF || rows == defs[W_Z].ne[1] || rows == 1024 || rows == 1920 || rows == 2048)) ||
                  (k == N_FF && rows == N), "Q4_K body shape");
            ++g_body.q4;
        } else {
            check(!std::strcmp(type, "q5_K") && k == N && (rows == defs[W_QKV].ne[1] || rows == 8192 || rows == 1920 || rows == 2048), "Q5_K body shape");
            ++g_body.q5;
        }
        return;
    }
    if (std::strstr(text, "QWEN35_UPQ8_TAIL_HIT")) {
        int n;
        check(std::sscanf(text, "QWEN35_UPQ8_TAIL_HIT tokens=%d", &n) == 1 && n == g_body.cols, "UPQ8 tail trace shape");
        ++g_body.tail;
        return;
    }
    if (std::strstr(text, "HIP_MMQ_KQUANT_XS_HIT")) {
        const int rem = g_body.cols%128;
        if (std::strstr(text, " type=q4_K ")) {
            if (g_body.cols > 128 && g_body.cols < 384 && rem > 0 && rem <= 64) {
                check(std::strstr(text, " J=64 group=0\n"), "Q4_K original XS tiling");
            }
            ++g_body.xs4;
        } else if (std::strstr(text, " type=q5_K ")) {
            check(std::strstr(text, rem > 0 && rem <= 64 ? " J=64 " : " J=128 "), "Q5_K original XS width");
            ++g_body.xs5;
        }
        return;
    }
    if (std::strstr(text, "QWEN35_NORMQ_FFN_HIT")) {
        ++normq_ffn;
        return;
    }
    if (std::strstr(text, "QWEN35_NORMQ_ATTN_HIT")) {
        ++normq_attn;
        return;
    }
    if (std::strstr(text, "QWEN35_AGATE_DS4_HIT")) {
        ++agate_hits;
        return;
    }
    if (std::strstr(text, "QWEN35_GNORM_DS4_HIT")) {
        check(!std::strcmp(text, gnorm_line), "gnorm trace shape");
        ++gnorm_hits;
        return;
    }
    if (std::strstr(text, "QWEN35_XS_PACK_HIT")) {
        packed++;
        packed_up += std::strstr(text, "upq8=1") != nullptr;
        return;
    }
    if (std::strstr(text, "QWEN35_XS_ROLL5_HIT")) {
        roll5++;
        return;
    }
    if (std::strstr(text, "QWEN35_XS_VEC6_HIT")) {
        vec6++;
        return;
    }
    if (std::strstr(text, "QWEN35_XS_DM4_HIT")) {
        dm4++;
        dm_up += std::strstr(text, "upq8=1") != nullptr;
        return;
    }
    if (std::strstr(text, "QWEN35_XS_DM5_HIT")) {
        dm5++;
        return;
    }
    if (std::strstr(text, "QWEN35_XS_SPLIT_HIT")) {
        if (g_body.cols > 0 && g_body.cols < 384) {
            int rows, n, body, group, tail, width, up;
            check(std::sscanf(text, "QWEN35_XS_SPLIT_HIT rows=%d cols=%d body=%d J=128 group=%d tail=%d J=%d group=0 upq8=%d",
                              &rows, &n, &body, &group, &tail, &width, &up) == 7 && n == g_body.cols && split_q4(n) && rows >= 1024 &&
                  (group == 0 || group == 2) && body == (n/128 - int(absorb_q45(n, rows)))*128 && tail == n - body &&
                  width >= tail && width <= 144, "short Q4_K split trace");
        }
        ++g_body.split;
        g_body.split_dot += std::strstr(text, " J=33 ") || std::strstr(text, " J=34 ");
        g_body.split_bal += std::strstr(text, " J=144 ") || std::strstr(text, " J=160 ");
        g_body.split32 += std::strstr(text, " J=32 ") != nullptr;
        g_got.split += std::strstr(text, "upq8=1") != nullptr;
        return;
    }
    if (std::strstr(text, "QWEN35_UPQ8_HIT")) {
        g_body.d4 += std::strstr(text, "d4=1") != nullptr;
        g_got.upq8++;
        return;
    }
    if (std::strstr(text, "QWEN35_GLUQ8_HIT")) {
        g_got.gluq8++;
        return;
    }
    if (std::strstr(text, "QWEN35_PFADDNORM_HIT")) {
        g_got.addnorm++;
        return;
    }
    if (std::strstr(text, "Q35MOE_PFRES_HIT")) {
        g_got.pfres++;
        return;
    }
    const char * p = std::strstr(text, "qwen35.qshare: graph of ");
    if (p && std::sscanf(p, "qwen35.qshare: graph of %d nodes, %d products quantized their input, %d took the Q8_1 input", &nodes, &a, &b) == 3) {
        g_got.kept   += a;
        g_got.shared += b;
        return;
    }
    if (level != GGML_LOG_LEVEL_DEBUG) {
        std::fputs(text, stderr);
    }
}

// random blocks of a quantized type: random bytes with scales of a sane size
static std::vector<char> random_weight(ggml_type type, size_t nbytes, std::mt19937_64 & rng) {
    std::vector<char> buf(nbytes);
    for (size_t i = 0; i + 8 <= nbytes; i += 8) {
        const uint64_t v = rng();
        std::memcpy(buf.data() + i, &v, 8);
    }
    std::uniform_real_distribution<float> ud(0.5f, 1.5f);
    const size_t bs = ggml_type_size(type);
    auto put = [&](size_t offs, float v) {
        const ggml_fp16_t h = ggml_fp32_to_fp16((rng() & 1) ? v : -v);
        std::memcpy(buf.data() + offs, &h, sizeof(h));
    };
    for (size_t b = 0; b + bs <= nbytes; b += bs) {
        switch (type) {
            case GGML_TYPE_Q8_0: put(b, 2e-4f*ud(rng)); break;
            case GGML_TYPE_Q4_K: put(b, 1.5e-4f*ud(rng)); put(b + 2, 1e-3f*ud(rng)); break;
            case GGML_TYPE_Q5_K: put(b, 1e-4f*ud(rng));   put(b + 2, 1e-3f*ud(rng)); break;
            case GGML_TYPE_Q6_K: put(b + bs - 2, 1e-4f*ud(rng)); break;
            case GGML_TYPE_F32:
                for (size_t i = 0; i + sizeof(float) <= bs; i += sizeof(float)) {
                    const float v = 1.0f + 0.2f*(ud(rng) - 1.0f);
                    std::memcpy(buf.data() + b + i, &v, sizeof(v));
                }
                break;
            default: check(false, "weight type");
        }
    }
    return buf;
}

struct model {
    ggml_backend_t be;
    ggml_backend_t cpu;
    ggml_tensor *  w[N_W];
};

// a graph with its inputs and outputs
struct graph {
    ggml_context * c;
    ggml_cgraph *  gf;
    std::vector<std::pair<ggml_tensor *, std::vector<float>>> in_f32;
    std::vector<std::pair<ggml_tensor *, std::vector<int32_t>>> in_i32;
    std::vector<ggml_tensor *> outputs;

    graph() {
        c  = ggml_init({512*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true});
        gf = ggml_new_graph(c);
    }
    ~graph() { ggml_free(c); }

    ggml_tensor * in(const std::vector<float> & data, int64_t ne0, int64_t ne1) {
        check((int64_t) data.size() >= ne0*ne1, "input size");
        ggml_tensor * t = ggml_new_tensor_2d(c, GGML_TYPE_F32, ne0, ne1);
        ggml_set_input(t);
        in_f32.emplace_back(t, std::vector<float>(data.begin(), data.begin() + ne0*ne1));
        return t;
    }
    ggml_tensor * in(const std::vector<int32_t> & data) {
        ggml_tensor * t = ggml_new_tensor_1d(c, GGML_TYPE_I32, data.size());
        ggml_set_input(t);
        in_i32.emplace_back(t, data);
        return t;
    }
    // a node whose value is read back
    void out(ggml_tensor * t) {
        ggml_set_output(t);
        ggml_build_forward_expand(gf, t);
        outputs.push_back(t);
    }
    void step(ggml_tensor * t) {
        ggml_build_forward_expand(gf, t);
    }
};

static std::vector<float> compute(ggml_backend_sched_t sched, graph & g) {
    for (auto & [t, data] : g.in_f32) {
        ggml_backend_tensor_set(t, data.data(), 0, data.size()*sizeof(float));
    }
    for (auto & [t, data] : g.in_i32) {
        ggml_backend_tensor_set(t, data.data(), 0, data.size()*sizeof(int32_t));
    }
    check(ggml_backend_sched_graph_compute(sched, g.gf) == GGML_STATUS_SUCCESS, "compute");
    std::vector<float> res;
    for (ggml_tensor * t : g.outputs) {
        std::vector<float> v(ggml_nelements(t));
        check(ggml_is_contiguous(t), "output layout");
        ggml_backend_tensor_get(t, v.data(), 0, v.size()*sizeof(float));
        res.insert(res.end(), v.begin(), v.end());
    }
    return res;
}

static ggml_backend_sched_t allocate(const model & m, graph & g, ggml_tensor * on_cpu = nullptr) {
    ggml_backend_t backends[2] = { m.be, m.cpu };
    ggml_backend_sched_t sched = ggml_backend_sched_new(backends, nullptr, 2, 1024, false, true);
    check(sched != nullptr, "scheduler");
    if (on_cpu) {
        ggml_backend_sched_set_tensor_backend(sched, on_cpu, m.cpu);
    }
    check(ggml_backend_sched_alloc_graph(sched, g.gf), "alloc");
    return sched;
}

static std::vector<float> run(const model & m, graph & g) {
    ggml_backend_sched_t sched = allocate(m, g);
    auto res = compute(sched, g);
    ggml_backend_sched_free(sched);
    return res;
}

// the values of one case
struct data {
    int64_t n; // tokens
    std::vector<float> x, y; // [N, n]
};

// the entries that are on and the token count
struct expect {
    int64_t n;
    bool on_mmq;  // the products run on MMQ (more than 8 tokens)
    bool q6_mmq;  // a Q6_K product runs on MMQ
    bool gluq8, qshare, pfaddnorm;
    bool up4, up6;
};

// counts of a block input read by products of a list: n_take products that may take a copy (Q4_K / Q5_K), the first one of them first
static counts shared_input(const expect & e, int n_take) {
    counts c;
    if (!e.on_mmq || n_take == 0) {
        return c;
    }
    if (e.qshare) {
        c.kept   = 1;
        c.shared = n_take - 1;
    }
    return c;
}

struct test_case {
    const char * name;
    std::function<void(graph &, const model &, const data &)> build;
    std::function<counts(const expect &)> want;
};

static ggml_tensor * mm(graph & g, const model & m, int w, ggml_tensor * x) {
    return ggml_mul_mat(g.c, m.w[w], x);
}

// a computed tensor with the values of an input, so that the graph input is not the tensor the nodes read
static ggml_tensor * var(graph & g, const std::vector<float> & data, int64_t ne0, int64_t ne1) {
    return ggml_dup(g.c, g.in(data, ne0, ne1));
}

// build_ffn() of qwen35 (LLM_FFN_SILU, LLM_FFN_PAR): up, gate, SwiGLU, down; mark: the mark of the graph code (none with an eval callback)
static ggml_tensor * ffn(graph & g, const model & m, ggml_tensor * cur, int w_down, bool mark, ggml_tensor ** glu_out = nullptr) {
    ggml_tensor * up   = mm(g, m, W_UP, cur);
    ggml_tensor * gate = mm(g, m, W_GATE, cur);
    ggml_tensor * glu  = ggml_swiglu_split(g.c, gate, up);
    if (mark) {
        ggml_q35moe_fuse_mark(glu);
    }
    if (glu_out) {
        *glu_out = glu;
    }
    return mm(g, m, w_down, glu);
}

static ggml_tensor * norm(graph & g, const model & m, ggml_tensor * x) {
    return ggml_mul(g.c, ggml_rms_norm(g.c, x, 1e-6f), m.w[W_NORM]);
}

static const test_case cases[] = {
    { "block norm, joint projection, gate, beta, alpha",
        [](graph & g, const model & m, const data & d) {
            ggml_tensor * x = norm(g, m, var(g, d.x, N, d.n));
            g.out(x);
            g.out(mm(g, m, W_QKV, x));
            g.out(mm(g, m, W_Z, x));
            g.out(mm(g, m, W_BETA, x));
            g.out(mm(g, m, W_ALPHA, x));
        },
        [](const expect & e) { return shared_input(e, 2); } },
    { "block norm of a graph input, q / k / Q6_K v",
        [](graph & g, const model & m, const data & d) {
            ggml_tensor * x = norm(g, m, g.in(d.x, N, d.n));
            g.out(mm(g, m, W_Q, x));
            g.out(mm(g, m, W_K, x));
            g.out(mm(g, m, W_V6, x));
        },
        [](const expect & e) { return shared_input(e, 2); } },
    { "block norm, q / k / Q4_K v",
        [](graph & g, const model & m, const data & d) {
            ggml_tensor * x = norm(g, m, var(g, d.x, N, d.n));
            g.out(mm(g, m, W_Q, x));
            g.out(mm(g, m, W_K, x));
            g.out(mm(g, m, W_V4, x));
        },
        [](const expect & e) { return shared_input(e, 3); } },
    { "block norm and feed-forward",
        [](graph & g, const model & m, const data & d) {
            g.out(ffn(g, m, norm(g, m, var(g, d.x, N, d.n)), W_DOWN6, true));
        },
        [](const expect & e) { counts c = shared_input(e, 2); c.gluq8 = e.gluq8 && e.on_mmq && e.q6_mmq; c.upq8 = e.up6; return c; } },
    { "block norm, a node that is not a product reads it first",
        [](graph & g, const model & m, const data & d) {
            ggml_tensor * x = norm(g, m, var(g, d.x, N, d.n));
            g.out(ggml_sqr(g.c, x));
            g.out(mm(g, m, W_QKV, x));
            g.out(mm(g, m, W_Z, x));
        },
        [](const expect & e) { return shared_input(e, 2); } },
    { "block norm scaled in place between its products",
        [](graph & g, const model & m, const data & d) {
            ggml_tensor * x = norm(g, m, var(g, d.x, N, d.n));
            g.out(mm(g, m, W_QKV, x));
            g.step(ggml_scale_inplace(g.c, x, 0.5f));
            g.out(mm(g, m, W_Z, x));
        },
        [](const expect & e) {
            // the copy is dropped after the scale, the second product keeps its own
            counts c;
            c.kept = 2*(e.on_mmq && e.qshare);
            return c;
        } },
    { "residual add, block norm, feed-forward, residual add, block norm, joint projection and gate",
        [](graph & g, const model & m, const data & d) {
            ggml_tensor * res  = var(g, d.x, N, d.n);
            ggml_tensor * attn = var(g, d.y, N, d.n);
            ggml_tensor * s1 = ggml_add(g.c, attn, res);
            ggml_q35moe_fuse_mark_entry(s1, GGML_KPERF_QWEN35_PFADDNORM);
            ggml_tensor * f  = ffn(g, m, norm(g, m, s1), W_DOWN4, true);
            ggml_tensor * s2 = ggml_add(g.c, f, s1);
            ggml_q35moe_fuse_mark_entry(s2, GGML_KPERF_QWEN35_PFADDNORM);
            ggml_tensor * x2 = norm(g, m, s2);
            g.out(s2);
            g.out(mm(g, m, W_QKV, x2));
            g.out(mm(g, m, W_Z, x2));
        },
        [](const expect & e) {
            counts c = shared_input(e, 2);
            c.kept *= 2; c.shared *= 2;
            c.gluq8   = e.gluq8 && e.on_mmq;
            c.upq8    = e.up4;
            c.addnorm = 2*(e.pfaddnorm && e.on_mmq);
            if (e.qshare && e.pfaddnorm && ggml_kperf_on(GGML_KPERF_HIP_MMQ_KQUANT_XS) && (e.n == 64 || e.n >= 100)) {
                c.shared += int(e.up4 && ggml_kperf_on(GGML_KPERF_QWEN35_NORMQ_FFN));
                c.shared += int(ggml_kperf_on(GGML_KPERF_QWEN35_NORMQ_ATTN));
            }
            return c;
        } },
    { "residual add, block norm, products; the add not marked (eval callback)",
        [](graph & g, const model & m, const data & d) {
            ggml_tensor * s = ggml_add(g.c, var(g, d.y, N, d.n), var(g, d.x, N, d.n));
            ggml_tensor * x = norm(g, m, s);
            g.out(s);
            g.out(mm(g, m, W_Q, x));
            g.out(mm(g, m, W_K, x));
        },
        [](const expect & e) { return shared_input(e, 2); } },
    { "residual add, block norm with a second reader",
        [](graph & g, const model & m, const data & d) {
            ggml_tensor * s  = ggml_add(g.c, var(g, d.y, N, d.n), var(g, d.x, N, d.n));
            ggml_q35moe_fuse_mark_entry(s, GGML_KPERF_QWEN35_PFADDNORM);
            ggml_tensor * rn = ggml_rms_norm(g.c, s, 1e-6f);
            ggml_tensor * x  = ggml_mul(g.c, rn, m.w[W_NORM]);
            g.out(x);
            g.out(mm(g, m, W_Q, x));
            g.out(mm(g, m, W_K, x));
            g.out(ggml_sqr(g.c, rn));
        },
        [](const expect & e) { return shared_input(e, 2); } },
    { "residual add, block norm, an add right after the norm",
        [](graph & g, const model & m, const data & d) {
            ggml_tensor * s = ggml_add(g.c, var(g, d.y, N, d.n), var(g, d.x, N, d.n));
            ggml_q35moe_fuse_mark_entry(s, GGML_KPERF_QWEN35_PFADDNORM);
            g.out(s);
            g.out(ggml_add(g.c, norm(g, m, s), s));
        },
        [](const expect &) { return counts(); } },
    { "residual add, block norm, a rope right after the norm",
        [](graph & g, const model & m, const data & d) {
            ggml_tensor * s = ggml_add(g.c, var(g, d.y, N, d.n), var(g, d.x, N, d.n));
            ggml_q35moe_fuse_mark_entry(s, GGML_KPERF_QWEN35_PFADDNORM);
            g.out(s);
            g.out(ggml_rope(g.c, norm(g, m, s), g.in(std::vector<int32_t>{ 7 }), 128, GGML_ROPE_TYPE_NEOX));
        },
        [](const expect &) { return counts(); } },
    { "residual add marked without an entry, block norm, products",
        [](graph & g, const model & m, const data & d) {
            ggml_tensor * s = ggml_add(g.c, var(g, d.y, N, d.n), var(g, d.x, N, d.n));
            ggml_q35moe_fuse_mark(s);
            ggml_tensor * x = norm(g, m, s);
            g.out(s);
            g.out(mm(g, m, W_Q, x));
            g.out(mm(g, m, W_K, x));
        },
        [](const expect & e) { return shared_input(e, 2); } },
    { "residual add marked with qwen35moe.pfres (2048 values), block norm, products",
        [](graph & g, const model & m, const data & d) {
            ggml_tensor * s = ggml_add(g.c, var(g, d.y, N, d.n), var(g, d.x, N, d.n));
            ggml_q35moe_fuse_mark_entry(s, GGML_KPERF_QWEN35MOE_PFRES);
            ggml_tensor * x = norm(g, m, s);
            g.out(s);
            g.out(mm(g, m, W_Q, x));
            g.out(mm(g, m, W_K, x));
        },
        [](const expect & e) { return shared_input(e, 2); } },
    { "feed-forward, Q4_K down",
        [](graph & g, const model & m, const data & d) {
            g.out(ffn(g, m, var(g, d.x, N, d.n), W_DOWN4, true));
        },
        [](const expect & e) { counts c = shared_input(e, 2); c.gluq8 = e.on_mmq; c.upq8 = e.up4; return c; } },
    { "feed-forward, Q6_K down",
        [](graph & g, const model & m, const data & d) {
            g.out(ffn(g, m, var(g, d.x, N, d.n), W_DOWN6, true));
        },
        [](const expect & e) { counts c = shared_input(e, 2); c.gluq8 = e.on_mmq && e.q6_mmq; c.upq8 = e.up6; return c; } },
    { "two feed-forwards in a row",
        [](graph & g, const model & m, const data & d) {
            ggml_tensor * x = var(g, d.x, N, d.n);
            ggml_tensor * y = ggml_add(g.c, ffn(g, m, x, W_DOWN4, true), x);
            g.out(ffn(g, m, y, W_DOWN6, true));
        },
        [](const expect & e) {
            counts c = shared_input(e, 2);
            c.kept *= 2; c.shared *= 2;
            c.gluq8 = e.on_mmq + (e.on_mmq && e.q6_mmq);
            c.upq8 = e.up4 + e.up6;
            return c;
        } },
    { "feed-forward, not marked (eval callback)",
        [](graph & g, const model & m, const data & d) {
            g.out(ffn(g, m, var(g, d.x, N, d.n), W_DOWN4, false));
        },
        [](const expect & e) { return shared_input(e, 2); } },
    { "feed-forward, a second reader of up",
        [](graph & g, const model & m, const data & d) {
            ggml_tensor * glu = nullptr;
            g.out(ffn(g, m, var(g, d.x, N, d.n), W_DOWN4, true, &glu));
            g.out(ggml_sqr(g.c, glu->src[1]));
        },
        [](const expect & e) { counts c = shared_input(e, 2); c.gluq8 = e.gluq8 && e.on_mmq; return c; } },
    { "feed-forward, a second reader of the SwiGLU",
        [](graph & g, const model & m, const data & d) {
            ggml_tensor * glu = nullptr;
            ggml_tensor * o   = ffn(g, m, var(g, d.x, N, d.n), W_DOWN4, true, &glu);
            g.out(o);
            g.out(ggml_sqr(g.c, glu));
        },
        [](const expect & e) { return shared_input(e, 2); } },
    { "feed-forward, the SwiGLU is an output",
        [](graph & g, const model & m, const data & d) {
            ggml_tensor * glu = nullptr;
            ggml_tensor * o   = ffn(g, m, var(g, d.x, N, d.n), W_DOWN4, true, &glu);
            g.out(glu);
            g.out(o);
        },
        [](const expect & e) { return shared_input(e, 2); } },
};

// Compare the hash with both XS scale entries off, Q4_K only and both on.
static void test_scales(const model & m, std::mt19937_64 & rng) {
    const bool q4 = ggml_kperf_on(GGML_KPERF_QWEN35_XS_DM4);
    const bool q5 = ggml_kperf_on(GGML_KPERF_QWEN35_XS_DM5);
    check(ggml_kperf_on(GGML_KPERF_QWEN35_Q6K_MMQ) && ggml_kperf_on(GGML_KPERF_QWEN35_UPQ8), "need both down layouts");
    std::normal_distribution<float> dist(0.0f, 0.25f);
    uint64_t hash = 0xcbf29ce484222325ull;
    int calls = 0;
    for (int n : { 127, 128, 256, 448, 512, 513, 1024 }) {
        std::vector<float> input(N*n);
        for (int i = 0; i < N*n; ++i) {
            input[i] = (i/32) % 97 ? dist(rng) : 0.0f;
        }
        for (int w : { W_GATE, W_QKV, W_DOWN4, W_DOWN6 }) {
            const bool down = w == W_DOWN4 || w == W_DOWN6;
            graph g;
            ggml_tensor * x = var(g, input, N, n);
            g.out(down ? ffn(g, m, x, w, true) : mm(g, m, w, x));
            const int a = dm4, b = dm5, c = dm_up;
            const auto got = run(m, g);
            const int q4_products = down ? 2 + (w == W_DOWN4) : int(w == W_GATE);
            check(dm4 - a == (q4 && n % 128 == 0 ? q4_products : 0) && dm5 - b == int(q5 && n % 128 == 0 && w == W_QKV) &&
                  dm_up - c == int(q4 && n % 128 == 0 && down), "XS scale dispatch");
            check(got.size() == size_t(n)*(down ? N : defs[w].ne[1]), "XS output size");
            for (float v : got) {
                check(std::isfinite(v), "nonfinite XS product");
            }
            const auto * bytes = (const unsigned char *) got.data();
            for (size_t i = 0; i < got.size()*sizeof(float); ++i) {
                hash = (hash ^ bytes[i])*0x100000001b3ull;
            }
            ++calls;
        }
    }
    std::printf("PASS scales calls=%d dm4=%d dm5=%d fused=%d hash=%016llx\n", calls, dm4, dm5, dm_up, (unsigned long long) hash);
}

// Keep one graph alive across each write. Compare with a separate, never packed copy of the same matrix.
static void check_xs_writes(ggml_backend_t be, ggml_qwen35_xs_prepare_fn prepare, bool on, std::mt19937_64 & rng) {
    enum class method { view, async, rows, set_n, fill, clear, copy_n, copy_async, graph_copy, reset };
    for (auto how : { method::view, method::async, method::rows, method::set_n, method::fill, method::clear,
                      method::copy_n, method::copy_async, method::graph_copy, method::reset }) {
        constexpr int rows = 512, n = 128;
        ggml_context * ctx = ggml_init({ 4*ggml_tensor_overhead(), nullptr, true });
        auto * w = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, N, rows);
        const size_t stride = w->nb[1];
        auto * view = ggml_view_2d(ctx, w, N, rows - 1, stride, stride);
        auto * buf = ggml_backend_alloc_ctx_tensors(ctx, be);
        check(buf != nullptr, "packed buffer");
        ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        auto raw = random_weight(w->type, ggml_nbytes(w), rng);
        ggml_backend_tensor_set(w, raw.data(), 0, raw.size());
        graph g;
        auto * ref = ggml_dup_tensor(g.c, w);
        auto * x = ggml_new_tensor_2d(g.c, GGML_TYPE_F32, N, n);
        auto * t = ggml_mul_mat(g.c, w, x);
        auto * u = ggml_mul_mat(g.c, ref, x);
        g.out(t);
        g.out(u);
        auto * other = ggml_backend_alloc_ctx_tensors(g.c, be);
        check(other != nullptr, "reference buffer");
        ggml_backend_tensor_set(ref, raw.data(), 0, raw.size());
        std::vector<float> input(N*n), first(rows*n), got(rows*n), want(rows*n);
        for (auto & v : input) { v = float(int(rng()%257)-128)/256.0f; }
        ggml_backend_tensor_set(x, input.data(), 0, ggml_nbytes(x));
        const ggml_tensor * list[] = { w };
        const size_t bytes = ggml_qwen35_xs_pack_bytes(w);
        check(bytes && prepare(list, 1, bytes - 1) == 0, "short budget");
        const ggml_tensor * invalid[] = { view, ref };
        check(!prepare(invalid, 1, bytes) && !prepare(invalid + 1, 1, bytes), "reject view and ordinary buffer");
        check(prepare(list, 1, bytes) == (on ? bytes : 0) && !prepare(list, 1, bytes), "single publication");
        auto compute = [&]() {
            check(ggml_backend_graph_compute(be, g.gf) == GGML_STATUS_SUCCESS, "compute same graph");
            ggml_backend_tensor_get(t, got.data(), 0, ggml_nbytes(t));
            ggml_backend_tensor_get(u, want.data(), 0, ggml_nbytes(u));
            check(!std::memcmp(got.data(), want.data(), ggml_nbytes(t)), "packed replay mismatch");
        };
        int before = packed;
        compute();
        check(packed - before == int(on), "pre-write hit");
        first = got;
        compute();
        compute();
        const size_t off = 9*stride;
        const uint16_t scales[] = { 0x3000, 0x3200 };
        if (how == method::clear) {
            std::memset(raw.data(), 0x11, raw.size());
        } else if (how == method::fill) {
            std::memset(raw.data() + off, 0x30, 2);
        } else if (how != method::reset) {
            std::memcpy(raw.data() + off, scales, 2);
            if (how == method::rows) { std::memcpy(raw.data() + off + stride, scales + 1, 2); }
        }
        ggml_backend_tensor_set(ref, raw.data(), 0, raw.size());
        switch (how) {
            case method::view:       ggml_backend_tensor_set(view, scales, off - stride, 2); break;
            case method::async:      ggml_backend_tensor_set_async(be, w, scales, off, 2); break;
            case method::rows:       ggml_backend_tensor_set_2d_async(be, view, scales, off - stride, 2, 2, stride, 2); break;
            case method::set_n: {
                const size_t size = 2, start = 0;
                ggml_backend_tensor_set_n(&w, scales, &off, &size, &start, 1);
            } break;
            case method::fill:       ggml_backend_tensor_memset(w, 0x30, off, 2); break;
            case method::clear:      ggml_backend_buffer_clear(buf, 0x11); break;
            case method::copy_n: {
                const ggml_tensor * src = ref;
                ggml_backend_tensor_copy_n(&src, &w, 1);
            } break;
            case method::copy_async: ggml_backend_tensor_copy_async(be, be, ref, w); break;
            case method::graph_copy: {
                graph copy;
                auto * dst = ggml_cpy(copy.c, ref, w);
                check(ggml_backend_view_init(dst) == GGML_STATUS_SUCCESS, "copy view");
                copy.out(dst);
                check(ggml_backend_graph_compute(be, copy.gf) == GGML_STATUS_SUCCESS, "graph copy");
                ggml_backend_synchronize(be);
            } break;
            case method::reset:      ggml_backend_buffer_reset(buf); break;
        }
        ggml_backend_synchronize(be);
        std::vector<char> copy(raw.size());
        ggml_backend_tensor_get(w, copy.data(), 0, copy.size());
        check(raw == copy, "canonical weight readback");
        before = packed;
        compute();
        compute();
        compute();
        check(before == packed && (how == method::reset || got != first), "stale copy or ineffective write");
        ggml_backend_buffer_free(other);
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    }
}

// Compare digests across the original XS loop, no-copy winners, and no-copy plus packed Q4_K.
static void test_xs(const model & m, std::mt19937_64 & rng) {
    const bool on = ggml_kperf_on(GGML_KPERF_QWEN35_XS_PACK);
    const bool roll = ggml_kperf_on(GGML_KPERF_QWEN35_XS_ROLL5);
    const bool vec = ggml_kperf_on(GGML_KPERF_QWEN35_XS_VEC6);
    check(ggml_kperf_on(GGML_KPERF_QWEN35_Q6K_MMQ) && ggml_kperf_on(GGML_KPERF_QWEN35_UPQ8), "need both layouts");
    auto reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(m.be));
    auto prepare = (ggml_qwen35_xs_prepare_fn) ggml_backend_reg_get_proc_address(reg, "ggml_cuda_xs_prepare_group");
    check(prepare != nullptr, "missing pack hook");
    const ggml_tensor * weights[] = { m.w[W_GATE], m.w[W_UP], m.w[W_DOWN4] };
    size_t total = 0;
    std::vector<std::vector<char>> master;
    for (auto * w : weights) {
        total += ggml_qwen35_xs_pack_bytes(w);
        master.emplace_back(ggml_nbytes(w));
        ggml_backend_tensor_get(w, master.back().data(), 0, master.back().size());
    }
    check(total && !prepare(weights, 3, total - 1), "no partial group");
    check(prepare(weights, 3, total) == (on ? total : 0), "group budget");
    for (int i = 0; i < 3; ++i) {
        std::vector<char> copy(master[i].size());
        ggml_backend_tensor_get(weights[i], copy.data(), 0, copy.size());
        check(master[i] == copy, "prepack changed original");
    }
    std::normal_distribution<float> dist(0.0f, 0.25f);
    uint64_t hash = 0xcbf29ce484222325ull;
    int calls = 0;
    for (int n : { 8, 127, 128, 256, 448, 512, 513, 1024 }) {
        std::vector<float> input(N*n);
        for (int i = 0; i < N*n; ++i) { input[i] = (i/32)%97 ? dist(rng) : 0.0f; }
        for (int w : { W_QKV, W_DOWN4, W_DOWN6 }) {
            graph g;
            auto * x = var(g, input, N, n);
            g.out(w == W_QKV ? mm(g, m, w, x) : ffn(g, m, x, w, true));
            const int a = packed, b = packed_up, c = roll5, d = vec6;
            const auto got = run(m, g);
            const bool full = n%128 == 0;
            check(packed-a == (on && full && w != W_QKV ? 2 + int(w == W_DOWN4) : 0) &&
                  packed_up-b == int(on && full && w != W_QKV) && roll5-c == int(roll && full && w == W_QKV) &&
                  vec6-d == int(vec && full && w == W_DOWN6), "winner dispatch");
            check(got.size() == size_t(n)*(w == W_QKV ? m.w[w]->ne[1] : N), "winner length");
            for (float v : got) { check(std::isfinite(v), "nonfinite product"); }
            const auto * bytes = (const unsigned char *) got.data();
            for (size_t i = 0; i < got.size()*sizeof(float); ++i) { hash = (hash ^ bytes[i])*0x100000001b3ull; }
            ++calls;
        }
    }
    const int hits = packed;
    check_xs_writes(m.be, prepare, on, rng);
    std::printf("PASS xs calls=%d packed=%d fused=%d roll5=%d vec6=%d writes=10 hash=%016llx\n", calls, hits, packed_up, roll5, vec6,
                (unsigned long long) hash);
}

// Run each graph twice with different inputs. Only the candidate gets a mark, even when the entry is off.
static void test_gnorm(const model & m, std::mt19937_64 & rng) {
    enum class site { plain, bare_mark, wrong_entry, sigmoid, two_seq, dim64, inplace, norm_output, gate_output, reshape_output,
                      gate_reader, reshape_reader, cpu_reader };
    const bool on = ggml_kperf_on(GGML_KPERF_QWEN35_GNORM_DS4);
    const bool roll = ggml_kperf_on(GGML_KPERF_QWEN35_XS_ROLL5);
    uint64_t hash = 0xcbf29ce484222325ull;
    int n_cases = 0;
    auto test = [&](int w, int n, site mode = site::plain) {
        const int k = int(m.w[w]->ne[0]);
        const int d = mode == site::dim64 ? 64 : 128;
        const int heads = k/d;
        const int seqs = mode == site::two_seq ? 2 : 1;
        const bool eligible = mode == site::plain && (w == W_SSM_OUT || w == W_SSM_SMALL || w == W_SSM_24H) && (n == 64 || n >= 100);
        const bool full = m.w[w]->type == GGML_TYPE_Q5_K && m.w[w]->ne[1] % 128 == 0 && n % 128 == 0;
        std::snprintf(gnorm_line, sizeof(gnorm_line), "QWEN35_GNORM_DS4_HIT heads=%d tokens=%lld\n", heads, (long long) n);
        ++n_cases;
        const uint64_t seed = rng();
        std::vector<float> ref[2];
        for (bool mark : { false, true }) {
            graph g;
            auto input = [&](int skip) {
                const int stride = k + skip;
                auto * v = var(g, std::vector<float>(stride*n), stride, n);
                g.step(v);
                return ggml_view_4d(g.c, v, d, heads, n/seqs, seqs, d*sizeof(float), v->nb[1], v->nb[1]*(n/seqs), skip*sizeof(float));
            };
            auto * x = input(0);
            auto * z = input(w == W_SSM_24H ? 128 : 0); // strided gate of a joint projection
            auto * rms = ggml_rms_norm(g.c, x, 1e-6f);
            auto * scaled = ggml_mul(g.c, rms, m.w[d == 128 ? W_SSM_NORM : W_SSM_NORM_64]);
            auto * act = mode == site::sigmoid ? ggml_sigmoid(g.c, z) : ggml_silu(g.c, z);
            auto * gate = mode == site::inplace ? ggml_mul_inplace(g.c, scaled, act) : ggml_mul(g.c, scaled, act);
            if (mark) {
                if (mode == site::bare_mark) {
                    ggml_q35moe_fuse_mark(gate);
                } else {
                    ggml_q35moe_fuse_mark_entry(gate, mode == site::wrong_entry ? GGML_KPERF_QWEN35_PFADDNORM : GGML_KPERF_QWEN35_GNORM_DS4);
                }
            }
            // Keep separate storage for the small projection so we can check that no skipped node writes F32.
            ggml_backend_buffer_t separate = nullptr;
            if (w == W_SSM_SMALL && mode == site::plain) {
                separate = ggml_backend_alloc_ctx_tensors(g.c, m.be);
                check(separate != nullptr, "gnorm storage");
            }
            auto * flat = ggml_reshape_2d(g.c, gate, k, n);
            auto * out = mm(g, m, w, flat);
            g.out(out);
            ggml_tensor * cpu = nullptr;
            switch (mode) {
                case site::norm_output:    g.out(scaled); break;
                case site::gate_output:    g.out(gate); break;
                case site::reshape_output: g.out(flat); break;
                case site::gate_reader:    g.out(ggml_sqr(g.c, gate)); break;
                case site::reshape_reader: g.out(ggml_sqr(g.c, flat)); break;
                case site::cpu_reader:     cpu = ggml_sqr(g.c, act); g.out(cpu); break;
                default: break;
            }
            auto * sched = allocate(m, g, cpu);
            std::mt19937_64 inputs(seed);
            for (int pass = 0; pass < 2; ++pass) {
                const uint8_t poison = mark != bool(pass) ? 0xff : 0x00;
                for (int i = 0; i < ggml_graph_n_nodes(g.gf); ++i) {
                    auto * t = ggml_graph_node(g.gf, i);
                    if (!t->view_src && t->data && t->buffer) {
                        ggml_backend_tensor_memset(t, poison, 0, ggml_nbytes(t));
                    }
                }
                for (auto & in : g.in_f32) {
                    for (size_t i = 0; i < in.second.size(); ++i) {
                        const float v = float(int(inputs() % 4097) - 2048)/1024.0f;
                        in.second[i] = (i/32)%97 == 5 || (i/128)%257 == 0 ? 0.0f : v;
                    }
                }
                const int before = gnorm_hits, rolls = roll5;
                const bool hit = on && mark && eligible;
                auto got = compute(sched, g);
                const bool dispatch = gnorm_hits - before == int(hit) && roll5 - rolls == int(roll && full) && packed == 0;
                const bool same = !mark || (got.size() == ref[pass].size() && !std::memcmp(got.data(), ref[pass].data(), got.size()*sizeof(float)));
                if (!dispatch || !same) {
                    std::fprintf(stderr, "gnorm case=%d w=%s n=%d mode=%d mark=%d pass=%d hits=%d/%d roll5=%d/%d same=%d\n",
                            n_cases, m.w[w]->name, n, int(mode), mark, pass, gnorm_hits - before, hit, roll5 - rolls, roll && full, same);
                    check(false, "gnorm dispatch or result");
                }
                if (!mark) {
                    check(got.size() >= size_t(ggml_nelements(out)), "gnorm output length");
                    for (float v : got) { check(std::isfinite(v), "nonfinite gnorm output"); }
                    check(!pass || std::memcmp(ref[0].data(), got.data(), ggml_nbytes(out)), "unchanged gnorm replay");
                    ref[pass] = std::move(got);
                    continue;
                }
                if (hit && separate) {
                    std::vector<uint8_t> bytes(ggml_nbytes(gate));
                    for (auto * t : { rms, scaled, act, gate }) {
                        ggml_backend_tensor_get(t, bytes.data(), 0, bytes.size());
                        check(std::all_of(bytes.begin(), bytes.end(), [=](uint8_t b) { return b == poison; }), "gnorm wrote F32");
                    }
                }
                const auto * bytes = (const unsigned char *) got.data();
                for (size_t i = 0; i < got.size()*sizeof(float); ++i) { hash = (hash ^ bytes[i])*0x100000001b3ull; }
            }
            ggml_backend_sched_free(sched);
            ggml_backend_buffer_free(separate);
        }
    };
    for (int n : { 8, 63, 64, 65, 96, 99, 100, 256, 448, 512, 513, 1024 }) {
        test(W_SSM_OUT, n);
        test(W_SSM_SMALL, n);
    }
    for (int w : { W_SSM_24H, W_SSM_Q4, W_SSM_ROWS, W_SSM_OTHER }) {
        test(w, 128);
    }
    test(W_SSM_30H, 100); // 3840 values need row padding
    for (site mode : { site::bare_mark, site::wrong_entry, site::sigmoid, site::two_seq, site::dim64, site::inplace,
                       site::norm_output, site::gate_output, site::reshape_output, site::gate_reader, site::reshape_reader, site::cpu_reader }) {
        test(W_SSM_SMALL, 256, mode);
    }
    std::printf("PASS gnorm cases=%d hits=%d hash=%016llx\n", n_cases, gnorm_hits, (unsigned long long) hash);
}

static bool up_width(int64_t n) {
    return (n == 64 || n >= 100) && (n%64 == 0 || ggml_kperf_on(GGML_KPERF_QWEN35_UPQ8_TAIL));
}

// Compare all output bytes across processes with only qwen35.xs_short toggled.
static void test_short(const model & m, std::mt19937_64 & rng) {
    check(ggml_kperf_on(GGML_KPERF_QWEN35_Q6K_MMQ) && ggml_kperf_on(GGML_KPERF_QWEN35_UPQ8_TAIL), "short fixture needs both UPQ8 layouts");
    std::vector<float> input(N_FF*385);
    for (size_t i = 0; i < input.size(); ++i) {
        input[i] = (i/32)%97 ? float(int(rng()%2049) - 1024)/1024.0f : 0.0f;
    }
    uint64_t hash = 0xcbf29ce484222325ull;
    int calls = 0, hits = 0, empty = 0, fused = 0;
    auto test = [&](int n, int rows, int trim = 0) {
        const bool ff = rows == 0;
        const int r = n%128;
        const bool active = xs_short(n) && (ff || (rows >= 1024 && rows%128 == 0 && !trim));
        const bool absorb = active && r <= 16 && (ff || rows >= 2048);
        const int prefix = (n/128 - int(absorb))*128;
        std::vector<std::string> want;
        auto product = [&](const ggml_tensor * w, bool up = false, bool d4 = false) {
            if (!active || (w->type == GGML_TYPE_Q6_K && r > 32)) { return; }
            char line[160];
            std::snprintf(line, sizeof(line), "QWEN35_XS_SHORT_HIT type=%s rows=%d k=%d cols=%d prefix=%d tail=%d upq8=%d d4=%d\n",
                    ggml_type_name(w->type), int(w->ne[1]), int(w->ne[0]), n, prefix, n - prefix, int(up), int(d4));
            want.emplace_back(line);
        };
        graph g;
        if (ff) {
            for (int down : { W_DOWN4, W_DOWN6 }) {
                g.out(ffn(g, m, var(g, input, N, n), down, true));
                product(m.w[W_GATE]);
                product(m.w[W_UP], true, down == W_DOWN6);
                product(m.w[down]);
            }
        } else {
            for (int w : { W_GATE, W_QKV, W_DOWN6 }) {
                const int k = int(m.w[w]->ne[0]) - trim;
                auto * sub = ggml_view_2d(g.c, m.w[w], k, rows, m.w[w]->nb[1], 0);
                g.out(ggml_mul_mat(g.c, sub, var(g, input, k, n)));
                product(sub);
            }
        }
        g_body = {};
        g_body.cols = n;
        g_got = {};
        const auto got = run(m, g);
        check(std::is_permutation(want.begin(), want.end(), short_lines.begin(), short_lines.end()), "short product traces");
        hits += int(short_lines.size());
        if (!prefix) { empty += int(short_lines.size()); }
        short_lines.clear();
        const int q4 = ff ? 5 : 1, q5 = int(!ff);
        check(g_got.upq8 == (ff ? 2 : 0) && g_body.d4 == int(ff), "short UPQ8 layouts");
        fused += g_got.upq8;
        if (!trim && rows%128 == 0) {
            check(g_body.xs4 == q4 && g_body.xs5 == q5, "short nominal XS dispatch");
        }
        if (n < 384) {
            const bool split = active && r <= 64;
            const bool narrow = active && !absorb && r <= 32;
            check(g_body.split == (split ? q4 : 0) && g_body.q4 == (split && prefix ? q4 : 0) &&
                  g_body.q5 == (split && prefix ? q5 : 0), "short prefix dispatch");
            check(g_body.narrow4 == (narrow ? q4 : 0) && g_body.narrow5 == (narrow ? q5 : 0) &&
                  g_body.edge6 == int(narrow), "short narrow dispatch");
        }
        check(got.size() == size_t(n)*(ff ? 2*N : 3*rows), "short output length");
        for (float v : got) { check(std::isfinite(v), "nonfinite short result"); }
        const auto * bytes = (const unsigned char *) got.data();
        for (size_t i = 0; i < got.size()*sizeof(float); ++i) { hash = (hash ^ bytes[i])*0x100000001b3ull; }
        ++calls;
    };
    for (int base : { 128, 256 }) {
        for (int r : { 0, 1, 2, 3, 4, 5, 16, 17, 32, 33, 34, 35, 42, 48, 49, 57, 64, 65, 66, 67, 80, 81, 96, 97, 127 }) {
            test(base + r, 2048);
        }
        for (int r : { 1, 5, 16, 32, 34, 35, 48, 64, 65 }) { test(base + r, 1024); }
        for (int r : { 1, 5, 17, 33, 34, 35, 48, 49, 57, 64, 65, 81 }) { test(base + r, 0); }
    }
    for (int rows : { 896, 1920, 1984 }) { test(129, rows); }
    test(129, 2048, 256); // Keep the parent row pitch.
    test(384, 2048);
    test(385, 2048);
    std::printf("PASS short cases=%d hits=%d empty=%d upq8=%d hash=%016llx\n", calls, hits, empty, fused, (unsigned long long) hash);
}

// Exercise both layouts of FFN down and the F32 consumers of the attention input.
static void test_normq(const model & m, std::mt19937_64 & rng, bool body, bool edge) {
    enum class mode { normal, second_reader, expose_norm, unmarked_glu, bare_add };
    const bool on_ffn  = ggml_kperf_on(GGML_KPERF_QWEN35_NORMQ_FFN);
    const bool on_attn = ggml_kperf_on(GGML_KPERF_QWEN35_NORMQ_ATTN);
    check(ggml_kperf_on(GGML_KPERF_QWEN35_Q6K_MMQ) && ggml_kperf_on(GGML_KPERF_QWEN35_UPQ8) &&
          ggml_kperf_on(GGML_KPERF_QWEN35_QSHARE) && ggml_kperf_on(GGML_KPERF_HIP_MMQ_KQUANT_XS), "normq fixture prerequisites");
    int calls = 0;
    uint64_t hash = 0xcbf29ce484222325ull;
    auto test = [&](int w, int n, mode how = mode::normal) {
        const bool ff = w == W_DOWN4 || w == W_DOWN6;
        const bool eligible = how == mode::normal && (n == 64 || n >= 100);
        g_body.cols = n;
        const uint64_t seed = rng();
        ++calls;
        std::vector<float> ref[2];
        for (bool mark : { false, true }) {
            graph g;
            std::vector<float> init(N*n);
            auto * a = var(g, init, N, n);
            auto * b = var(g, init, N, n);
            auto * sum = ggml_add(g.c, a, b);
            if (mark) {
                if (how == mode::bare_add) {
                    ggml_q35moe_fuse_mark(sum);
                } else {
                    ggml_q35moe_fuse_mark_entry(sum, GGML_KPERF_QWEN35_PFADDNORM);
                }
            }
            g.out(sum);
            auto * x = norm(g, m, sum);
            if (ff) {
                g.out(ffn(g, m, x, w, how != mode::unmarked_glu));
                if (how == mode::second_reader) { g.out(ggml_sqr(g.c, x)); }
                if (how == mode::expose_norm) { g.out(x); }
            } else {
                g.out(mm(g, m, w, x));
                g.out(mm(g, m, w == W_Q ? W_K : W_Z, x));
                g.out(mm(g, m, w == W_Q ? W_V6 : W_ALPHA, x));
                g.out(x);
            }
            auto * sched = allocate(m, g);
            std::mt19937_64 gen(seed);
            for (int pass = 0; pass < 2; ++pass) {
                for (auto & input : g.in_f32) {
                    for (size_t i = 0; i < input.second.size(); ++i) {
                        input.second[i] = (i/32)%83 == 0 ? 0.0f : float(int(gen()%2049)-1024)/1024.0f;
                    }
                }
                for (auto * t : g.outputs) {
                    ggml_backend_tensor_memset(t, mark != bool(pass) ? 0xff : 0, 0, ggml_nbytes(t));
                }
                const int before_ffn = normq_ffn, before_attn = normq_attn, before_up = g_got.upq8;
                const body_counts before = g_body;
                const auto got = compute(sched, g);
                const bool use_up = ff && up_width(n) && how != mode::unmarked_glu;
                if (body) {
                    const bool small = xs_short(n);
                    const bool short_tail = (n >= 385 || small) && n%128 > 0 && n%128 <= 64;
                    // The Z projection has only 512 rows. The FFN products all have at least 2048.
                    const bool split = split_q4(n) && (!small || ff);
                    const bool prefix = n >= 256 || !absorb_q45(n, ff ? N : int(m.w[w]->ne[1]));
                    const bool full = ggml_kperf_on(GGML_KPERF_QWEN35_XS_BODY);
                    const int q4 = ff ? 2 + int(w == W_DOWN4) : 1;
                    check(g_body.xs5 - before.xs5 == int(!ff && eligible), "Q5_K dispatch");
                    check(g_body.split - before.split == (split ? q4 : 0), "split Q4_K products");
                    check(g_body.q4 - before.q4 == (prefix && full && split && ggml_kperf_on(GGML_KPERF_QWEN35_XS_DM4) ? q4 : 0), "Q4_K body dispatch");
                    const bool split5 = short_tail && (!small || short_q45(n)) && ggml_kperf_on(GGML_KPERF_QWEN35_XS_ROLL5);
                    check(g_body.q5 - before.q5 == int(prefix && full && split5 && !ff), "Q5_K body dispatch");
                    check(g_body.tail - before.tail == int(use_up && n%64 != 0), "partial up dispatch");
                    check(g_body.d4 - before.d4 == int(use_up && w == W_DOWN6), "down layout");
                    if (edge) {
                        const int r = n%128;
                        const bool narrow = short_tail && r <= 32 && ggml_kperf_on(GGML_KPERF_QWEN35_XS_NARROW);
                        const bool edge6 = short_tail && r <= 32 && w == W_DOWN6 && ggml_kperf_on(GGML_KPERF_QWEN35_XS_EDGE6);
                        const bool body4 = full && (!small || ff) && ggml_kperf_on(GGML_KPERF_QWEN35_XS_SPLIT) && ggml_kperf_on(GGML_KPERF_QWEN35_XS_DM4);
                        const bool body5 = full && !ff && ggml_kperf_on(GGML_KPERF_QWEN35_XS_ROLL5);
                        const bool share = ggml_kperf_on(GGML_KPERF_QWEN35_XS_SHARE) && (ff || n >= 512);
                        const int shared4 = narrow && body4 && share && r <= 2 ? q4 : 0;
                        const int shared5 = int(narrow && body5 && ggml_kperf_on(GGML_KPERF_QWEN35_XS_SHARE) && r <= 2);
                        const int shared6 = int(edge6 && share && r <= 4);
                        check(g_body.share4 - before.share4 == shared4 && g_body.share5 - before.share5 == shared5 &&
                              g_body.share6 - before.share6 == shared6, "shared dispatch");
                        check(g_body.share_up - before.share_up == int(use_up && shared4) &&
                              g_body.share_d4 - before.share_d4 == int(use_up && shared4 && w == W_DOWN6), "shared up layout");
                        const bool tile144 = r >= 3 && r <= 16 && ggml_kperf_on(GGML_KPERF_QWEN35_XS_BAL144);
                        const bool tile160 = n >= 512 && r >= 17 && r <= 32 && ggml_kperf_on(GGML_KPERF_QWEN35_XS_BAL160);
                        // The short Z projection has only eight row blocks, but QKV uses all 8192 rows.
                        const bool stripe4 = narrow && body4 && tile144 && (ff || n >= 512);
                        const int bal4 = stripe4 ? q4 : narrow && body4 && ff && tile160 && r >= 25 ? q4 - int(use_up) : 0;
                        const int bal5 = int(narrow && body5 && (tile144 || tile160));
                        const int bal6 = int(edge6 && ((tile144 && r >= 5) || (tile160 && r >= 25)));
                        check(g_body.bal4 - before.bal4 == bal4 && g_body.split_bal - before.split_bal == bal4 &&
                              g_body.bal5 - before.bal5 == bal5 && g_body.bal6 - before.bal6 == bal6, "balanced dispatch");
                        check(g_body.bal_up - before.bal_up == int(stripe4 && use_up) &&
                              g_body.bal_d4 - before.bal_d4 == int(stripe4 && use_up && w == W_DOWN6), "balanced up layout");
                        const int narrow4 = (narrow && body4 ? q4 : 0) - shared4 - bal4;
                        check(g_body.narrow4 - before.narrow4 == narrow4 && g_body.split32 - before.split32 == narrow4, "narrow Q4 dispatch");
                        check(g_body.narrow5 - before.narrow5 == int(narrow && body5) - shared5 - bal5, "narrow Q5 dispatch");
                        check(g_body.edge6 - before.edge6 == int(edge6) - shared6 - bal6, "narrow down Q6 dispatch");
                        const bool wide = (n >= 417 || small) && r > 32 && ggml_kperf_on(GGML_KPERF_QWEN35_XS_WIDE);
                        const bool wide4 = wide && body4 && (r <= 48 || (ff && r >= 65 && r <= 96));
                        const bool wide5 = wide && body5 && (r <= 48 || r >= 65);
                        const bool wide6 = wide && !small && w == W_DOWN6 && (r <= 64 || ggml_kperf_on(GGML_KPERF_QWEN35_XS_VEC6));
                        const bool dot = (r == 33 || r == 34 || r == 65 || r == 66) && ggml_kperf_on(GGML_KPERF_QWEN35_XS_DOTS);
                        const bool stripe = r >= 67 && r <= 96 && ggml_kperf_on(GGML_KPERF_QWEN35_XS_STRIPE);
                        const int ext4 = wide4 && ff && (dot || stripe) ? q4 : 0;
                        const int ext5 = int(wide5 && (dot || stripe));
                        check(g_body.ext4 - before.ext4 == ext4 && g_body.ext5 - before.ext5 == ext5 &&
                              g_body.dots - before.dots == (dot ? ext4 + ext5 : 0) &&
                              g_body.stripe - before.stripe == (stripe ? ext4 + ext5 : 0), "tail extensions");
                        check(g_body.ext_up - before.ext_up == int(ext4 && use_up) &&
                              g_body.ext_d4 - before.ext_d4 == int(ext4 && use_up && w == W_DOWN6) &&
                              g_body.split_dot - before.split_dot == (r <= 34 ? ext4 : 0), "extension layout");
                        check(g_body.wide4 - before.wide4 == (wide4 ? q4 : 0) - ext4 &&
                              g_body.wide_up - before.wide_up == int(wide4 && !ext4 && use_up) &&
                              g_body.wide5 - before.wide5 == int(wide5) - ext5 && g_body.wide6 - before.wide6 == int(wide6), "wide dispatch");
                    }
                }
                check(normq_ffn - before_ffn == int(mark && eligible && use_up && on_ffn), "normq FFN dispatch");
                check(normq_attn - before_attn == int(mark && eligible && !ff && on_attn), "normq attention dispatch");
                check(g_got.upq8 - before_up == int(use_up), "normq lost UPQ8");
                if (!mark) {
                    for (float v : got) { check(std::isfinite(v), "nonfinite normq reference"); }
                    ref[pass] = got;
                    continue;
                }
                check(got.size() == ref[pass].size() && !std::memcmp(got.data(), ref[pass].data(), got.size()*sizeof(float)), "normq mismatch");
                check(!pass || got != ref[0], "normq replay unchanged");
                const auto * data = (const unsigned char *) got.data();
                for (size_t i = 0; i < got.size()*sizeof(float); ++i) { hash = (hash ^ data[i])*0x100000001b3ull; }
            }
            ggml_backend_sched_free(sched);
        }
    };
    if (edge) {
        // Both sides of the shared, split and single-grid decisions, including a five-tile Q6 body.
        for (int n : { 257, 321, 383, 384, 385, 386, 387, 388, 389, 399, 400, 401, 415, 416, 417, 418, 419, 432, 433, 447, 448,
                       449, 450, 451, 452, 456, 464, 465, 466, 472, 480, 481, 509, 510, 511, 512, 513, 514, 515, 516, 517, 520, 528, 529, 536, 537, 543, 544, 545, 560, 561,
                       575, 576, 577, 578, 579, 592, 593, 608, 609, 673, 801, 897, 900, 912, 961, 976, 977, 992, 1023, 1024 }) {
            for (int w : { W_DOWN4, W_DOWN6, W_QKV }) { test(w, n); }
            std::vector<float> input(N*n);
            for (float & v : input) { v = float(int(rng()%2049)-1024)/1024.0f; }
            graph g;
            g.out(mm(g, m, W_V6, var(g, input, N, n)));
            const body_counts before = g_body;
            const auto got = run(m, g);
            check(got.size() == size_t(1024)*n, "Q6 attention result size");
            const int r = n%128;
            const bool small6 = (n >= 385 || xs_short(n)) && r > 0 && r <= 32 && ggml_kperf_on(GGML_KPERF_QWEN35_XS_EDGE6);
            const bool share6 = small6 && n >= 513 && r <= 4 && ggml_kperf_on(GGML_KPERF_QWEN35_XS_SHARE);
            const bool wide6 = n >= 417 && r > 32 && ggml_kperf_on(GGML_KPERF_QWEN35_XS_WIDE) &&
                    (r <= 64 ? n >= 768 : ggml_kperf_on(GGML_KPERF_QWEN35_XS_VEC6));
            const bool bal6 = small6 && n >= 512 && r >= 5 && r <= 16 && ggml_kperf_on(GGML_KPERF_QWEN35_XS_BAL144);
            check(g_body.edge6 - before.edge6 == int(small6 && !share6 && !bal6) && g_body.bal6 - before.bal6 == int(bal6) &&
                  g_body.share6 - before.share6 == int(share6) &&
                  g_body.wide6 - before.wide6 == int(wide6), "Q6 attention dispatch");
            for (float v : got) { check(std::isfinite(v), "nonfinite Q6 attention result"); }
            const auto * bytes = (const unsigned char *) got.data();
            for (size_t i = 0; i < got.size()*sizeof(float); ++i) { hash = (hash ^ bytes[i])*0x100000001b3ull; }
            ++calls;
        }
        test(W_DOWN4, 513, mode::unmarked_glu);
        test(W_DOWN6, 385, mode::expose_norm);
        // Test both the 16-block extension threshold and the 32-block grid threshold.
        for (int rows : { 896, 1024, 1920, 2048 }) {
            for (int n : { 385, 389, 417, 449, 450, 465, 466, 529, 537 }) {
                const bool test4 = n == 449 || n == 465;
                const bool test5 = n == 450 || n == 466;
                if (rows < 1920 && !test4 && !test5) { continue; }
                g_body.cols = n;
                const int w = test4 ? W_GATE : (n == 529 || test5) ? W_QKV : W_DOWN6;
                const int k = defs[w].ne[0];
                graph g;
                auto * sub = ggml_view_2d(g.c, m.w[w], k, rows, m.w[w]->nb[1], 0);
                std::vector<float> input(k*n);
                for (float & v : input) { v = float(int(rng()%2049)-1024)/1024.0f; }
                g.out(ggml_mul_mat(g.c, sub, var(g, input, k, n)));
                const body_counts before = g_body;
                const auto got = run(m, g);
                const bool narrow = (n == 385 || n == 389 || n == 537) && ggml_kperf_on(GGML_KPERF_QWEN35_XS_EDGE6);
                const bool shared = n == 385 && narrow && rows == 2048 && ggml_kperf_on(GGML_KPERF_QWEN35_XS_SHARE);
                const bool bal160 = rows == 2048 && ggml_kperf_on(GGML_KPERF_QWEN35_XS_BAL160);
                const bool bal6 = narrow && rows == 2048 && ((n == 389 && ggml_kperf_on(GGML_KPERF_QWEN35_XS_BAL144)) ||
                                  (n == 537 && bal160));
                const bool fast5 = ggml_kperf_on(GGML_KPERF_QWEN35_XS_BODY) && ggml_kperf_on(GGML_KPERF_QWEN35_XS_ROLL5);
                const bool narrow5 = n == 529 && fast5 && ggml_kperf_on(GGML_KPERF_QWEN35_XS_NARROW);
                check(g_body.bal5 - before.bal5 == int(narrow5 && bal160) && g_body.narrow5 - before.narrow5 == int(narrow5 && !bal160) &&
                      g_body.bal6 - before.bal6 == int(bal6), "balanced row cutoff");
                const bool wide = rows == 2048 && ggml_kperf_on(GGML_KPERF_QWEN35_XS_WIDE);
                const bool fast4 = w == W_GATE && ggml_kperf_on(GGML_KPERF_QWEN35_XS_BODY) &&
                        ggml_kperf_on(GGML_KPERF_QWEN35_XS_SPLIT) && ggml_kperf_on(GGML_KPERF_QWEN35_XS_DM4);
                const bool extend = rows >= 1024 && ggml_kperf_on(GGML_KPERF_QWEN35_XS_WIDE) &&
                        ggml_kperf_on(n == 449 || n == 450 ? GGML_KPERF_QWEN35_XS_DOTS : GGML_KPERF_QWEN35_XS_STRIPE);
                const bool wide4 = fast4 && wide && !extend;
                const bool wide5 = test5 && fast5 && ggml_kperf_on(GGML_KPERF_QWEN35_XS_WIDE) && !extend;
                check(g_body.ext4 - before.ext4 == int(fast4 && extend) && g_body.ext5 - before.ext5 == int(test5 && fast5 && extend) &&
                      g_body.wide5 - before.wide5 == int(wide5), "extension grid cutoff");
                check(g_body.share6 - before.share6 == int(shared) && g_body.edge6 - before.edge6 == int(narrow && !shared && !bal6) &&
                      g_body.wide6 - before.wide6 == int(wide && n == 417) && g_body.wide4 - before.wide4 == int(wide4), "row grid cutoff");
                check(got.size() == size_t(rows)*n, "row grid result size");
                for (float v : got) { check(std::isfinite(v), "nonfinite row grid result"); }
                const auto * bytes = (const unsigned char *) got.data();
                for (size_t i = 0; i < got.size()*sizeof(float); ++i) { hash = (hash ^ bytes[i])*0x100000001b3ull; }
                ++calls;
            }
        }
        // A shortened K dimension retains the parent row pitch. It cannot use the dense narrow path.
        for (int n : { 513, 517, 537, 545, 577, 593 }) {
            g_body.cols = n;
            for (int w : { W_QKV, W_V6 }) {
                graph g;
                const int k = N - 256;
                auto * sub = ggml_view_2d(g.c, m.w[w], k, w == W_QKV ? 2048 : 128, m.w[w]->nb[1], 0);
                std::vector<float> input(k*g_body.cols);
                for (float & v : input) { v = float(int(rng()%2049)-1024)/1024.0f; }
                auto * x = var(g, input, k, g_body.cols);
                g.out(ggml_mul_mat(g.c, sub, x));
                const body_counts before = g_body;
                const auto got = run(m, g);
                check(!got.empty() && g_body.narrow5 == before.narrow5 && g_body.edge6 == before.edge6 &&
                      g_body.share5 == before.share5 && g_body.share6 == before.share6 && g_body.wide5 == before.wide5 &&
                      g_body.wide6 == before.wide6 && g_body.bal5 == before.bal5 && g_body.bal6 == before.bal6 &&
                      g_body.ext5 == before.ext5, "row pitch fallback");
                for (float v : got) { check(std::isfinite(v), "nonfinite strided result"); }
                const auto * bytes = (const unsigned char *) got.data();
                for (size_t i = 0; i < got.size()*sizeof(float); ++i) { hash = (hash ^ bytes[i])*0x100000001b3ull; }
                ++calls;
            }
        }
        std::printf("PASS edge cases=%d narrow4=%d narrow5=%d edge6=%d share4=%d share5=%d share6=%d wide4=%d wide5=%d wide6=%d bal4=%d bal5=%d bal6=%d dots=%d stripe=%d hash=%016llx\n",
                calls, g_body.narrow4, g_body.narrow5, g_body.edge6, g_body.share4, g_body.share5, g_body.share6,
                g_body.wide4, g_body.wide5, g_body.wide6, g_body.bal4, g_body.bal5, g_body.bal6,
                g_body.dots, g_body.stripe, (unsigned long long) hash);
        return;
    }
    if (body) {
        // Compare the same output hash across all four body/tail combinations.
        for (int n : { 64, 65, 96, 99, 100, 127, 128, 129, 191, 192, 255, 256, 257, 320, 384, 385, 400, 447, 448, 449,
                       511, 512, 513, 575, 576, 577, 820, 900, 960, 1023, 1024 }) {
            for (int w : { W_DOWN4, W_DOWN6, W_QKV }) { test(w, n); }
        }
        test(W_DOWN4, 513, mode::unmarked_glu);
        test(W_DOWN6, 385, mode::expose_norm);
        std::printf("PASS body cases=%d body4=%d body5=%d tail=%d hash=%016llx\n", calls, g_body.q4, g_body.q5, g_body.tail, (unsigned long long) hash);
        return;
    }
    for (int n : { 8, 63, 64, 65, 96, 99, 100, 128, 256, 448, 512, 513, 1024 }) {
        for (int w : { W_DOWN4, W_DOWN6, W_Q, W_QKV }) { test(w, n); }
    }
    for (mode how : { mode::second_reader, mode::expose_norm, mode::unmarked_glu, mode::bare_add }) {
        test(W_DOWN4, 256, how);
    }
    test(W_QKV, 256, mode::bare_add);
    std::printf("PASS normq cases=%d ffn=%d attn=%d hash=%016llx\n", calls, normq_ffn, normq_attn, (unsigned long long) hash);
}

static void test_agate(const model & m, std::mt19937_64 & rng) {
    enum class mode { regular, unmarked, expose_copy, expose_sig, expose_mul, copy_reader, cpu_reader, dim128, silu, reversed };
    const bool on = ggml_kperf_on(GGML_KPERF_QWEN35_AGATE_DS4);
    uint64_t hash = 0xcbf29ce484222325ull;
    int calls = 0;
    auto test = [&](int w, int n, mode how = mode::regular) {
        const bool eligible = how == mode::regular && (n == 64 || n >= 100) && (w == W_AGATE || w == W_AGATE_SMALL);
        const int k = m.w[w]->ne[0];
        const int h = how == mode::dim128 ? 128 : 256;
        const uint64_t seed = rng();
        ++calls;
        std::vector<float> ref[2];
        for (bool mark : { false, true }) {
            graph g;
            auto * qg = var(g, std::vector<float>(2*k*n), 2*k, n);
            auto * a = var(g, std::vector<float>(k*n), k, n);
            g.step(qg);
            g.step(a);
            auto * gate = ggml_view_3d(g.c, qg, h, k/h, n, 2*h*sizeof(float), qg->nb[1], h*sizeof(float));
            auto * copy = ggml_cont_2d(g.c, gate, k, n);
            auto * sig = how == mode::silu ? ggml_silu(g.c, copy) : ggml_sigmoid(g.c, copy);
            auto * mul = how == mode::reversed ? ggml_mul(g.c, sig, a) : ggml_mul(g.c, a, sig);
            if (mark && how != mode::unmarked) { ggml_q35moe_fuse_mark_entry(mul, GGML_KPERF_QWEN35_AGATE_DS4); }
            ggml_backend_buffer_t private_buf = nullptr;
            if (w == W_AGATE_SMALL) {
                private_buf = ggml_backend_alloc_ctx_tensors(g.c, m.be);
                check(private_buf != nullptr, "agate intermediates");
            }
            g.out(mm(g, m, w, mul));
            ggml_tensor * cpu = nullptr;
            switch (how) {
                case mode::expose_copy: g.out(copy); break;
                case mode::expose_sig:  g.out(sig); break;
                case mode::expose_mul:  g.out(mul); break;
                case mode::copy_reader: g.out(ggml_sqr(g.c, copy)); break;
                case mode::cpu_reader:  cpu = ggml_sqr(g.c, sig); g.out(cpu); break;
                default: break;
            }
            auto * sched = allocate(m, g, cpu);
            std::mt19937_64 gen(seed);
            for (int pass = 0; pass < 2; ++pass) {
                const uint8_t poison = mark != bool(pass) ? 0xff : 0;
                for (auto & in : g.in_f32) {
                    for (size_t j = 0; j < in.second.size(); ++j) {
                        in.second[j] = (j/32)%83 ? float(int(gen()%4097)-2048)/256.0f : 0.0f;
                    }
                }
                for (auto * t : { copy, sig, mul, g.outputs.front() }) {
                    ggml_backend_tensor_memset(t, poison, 0, ggml_nbytes(t));
                }
                const int before = agate_hits;
                const bool hit = mark && on && eligible;
                const auto got = compute(sched, g);
                check(agate_hits - before == int(hit) && !packed, "agate dispatch");
                if (!mark) {
                    for (float v : got) { check(std::isfinite(v), "nonfinite agate reference"); }
                    ref[pass] = got;
                    continue;
                }
                check(got.size() == ref[pass].size() && !std::memcmp(got.data(), ref[pass].data(), got.size()*sizeof(float)), "agate mismatch");
                check(!pass || got != ref[0], "agate replay unchanged");
                if (hit && private_buf) {
                    std::vector<uint8_t> bytes(ggml_nbytes(mul));
                    for (auto * t : { copy, sig, mul }) {
                        ggml_backend_tensor_get(t, bytes.data(), 0, bytes.size());
                        check(std::all_of(bytes.begin(), bytes.end(), [=](uint8_t b) { return b == poison; }), "agate wrote F32");
                    }
                }
                const auto * data = (const unsigned char *) got.data();
                for (size_t i = 0; i < got.size()*sizeof(float); ++i) { hash = (hash ^ data[i])*0x100000001b3ull; }
            }
            ggml_backend_sched_free(sched);
            ggml_backend_buffer_free(private_buf);
        }
    };
    for (int n : { 8, 63, 64, 65, 96, 99, 100, 128, 256, 384, 448, 512, 513, 1024 }) { test(W_AGATE, n); }
    for (int w : { W_AGATE_SMALL, W_AGATE_Q5, W_AGATE_OTHER }) { test(w, 256); }
    for (mode how : { mode::unmarked, mode::expose_copy, mode::expose_sig, mode::expose_mul, mode::copy_reader,
                      mode::cpu_reader, mode::dim128, mode::silu, mode::reversed }) {
        test(W_AGATE, 128, how);
    }
    std::printf("PASS agate cases=%d hits=%d hash=%016llx\n", calls, agate_hits, (unsigned long long) hash);
}

int main(int argc, char ** argv) {
    const bool scales = argc == 3 && !std::strcmp(argv[2], "--scales");
    const bool xs = argc == 3 && !std::strcmp(argv[2], "--xs");
    const bool gnorm = argc == 3 && !std::strcmp(argv[2], "--gnorm");
    const bool normq = argc == 3 && !std::strcmp(argv[2], "--normq");
    const bool agate = argc == 3 && !std::strcmp(argv[2], "--agate");
    const bool edge = argc == 3 && !std::strcmp(argv[2], "--edge");
    const bool short_test = argc == 3 && !std::strcmp(argv[2], "--short");
    const bool body = edge || (argc == 3 && !std::strcmp(argv[2], "--body"));
    check(argc == 2 || scales || xs || gnorm || agate || normq || body || short_test, "usage: qwen35-hip-pffuse ABS_LIBDIR [--scales|--xs|--gnorm|--agate|--normq|--body|--edge|--short]");
    setenv("GGML_KPERF_TRACE", short_test ? "qwen35.xs_short,qwen35.xs_narrow,qwen35.xs_edge6,qwen35.upq8,qwen35.xs_body,qwen35.xs_split,hip.mmq_kquant_xs" :
            edge ? "qwen35.xs_dots,qwen35.xs_stripe,qwen35.xs_bal144,qwen35.xs_bal160,qwen35.xs_share,qwen35.xs_wide,qwen35.xs_narrow,qwen35.xs_edge6,qwen35.normq_ffn,qwen35.normq_attn,qwen35.upq8,qwen35.upq8_tail,qwen35.xs_body,qwen35.xs_split,hip.mmq_kquant_xs" :
            body ? "qwen35.normq_ffn,qwen35.normq_attn,qwen35.upq8,qwen35.upq8_tail,qwen35.xs_body,qwen35.xs_split,hip.mmq_kquant_xs" :
            normq ? "qwen35.normq_ffn,qwen35.normq_attn,qwen35.upq8" :
            agate ? "qwen35.agate_ds4,qwen35.xs_pack" :
            gnorm ? "qwen35.gnorm_ds4,qwen35.xs_roll5,qwen35.xs_pack" : xs ? "qwen35.xs_pack,qwen35.xs_roll5,qwen35.xs_vec6" :
            scales ? "qwen35.xs_dm4,qwen35.xs_dm5" : "qwen35.xs_split,qwen35.upq8,qwen35.gluq8,qwen35.qshare,qwen35.pfaddnorm,qwen35moe.pfres", 1);
    const bool gluq8   = ggml_kperf_on(GGML_KPERF_QWEN35_GLUQ8);
    const bool qshare  = ggml_kperf_on(GGML_KPERF_QWEN35_QSHARE);
    const bool addnorm = ggml_kperf_on(GGML_KPERF_QWEN35_PFADDNORM);
    const bool q6kmmq  = ggml_kperf_on(GGML_KPERF_QWEN35_Q6K_MMQ);

    ggml_log_set(log_callback, nullptr);
    ggml_backend_load_all_from_path(argv[1]);
    model m;
    m.cpu = ggml_backend_init_by_name("CPU", nullptr);
    m.be  = ggml_backend_init_by_name("ROCm0", nullptr);
    check(m.be && m.cpu, "backends");

    std::mt19937_64 rng(2560);
    const int first = agate ? W_AGATE : gnorm ? W_SSM_NORM : W_GATE;
    const int end = agate ? N_W : gnorm ? W_AGATE : W_SSM_NORM;
    ggml_context * wctx = ggml_init({(N_W + 1)*ggml_tensor_overhead(), nullptr, true});
    for (int j = first; j < end; ++j) {
        const int64_t rows = short_test && j == W_QKV ? 2048 : (xs || edge) && j == W_QKV ? 8192 : edge && j == W_V6 ? 1024 : defs[j].ne[1];
        m.w[j] = ggml_new_tensor_2d(wctx, defs[j].type, defs[j].ne[0], rows);
        ggml_set_name(m.w[j], defs[j].name);
    }
    ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors(wctx, m.be);
    check(wbuf != nullptr, "allocation");
    ggml_backend_buffer_set_usage(wbuf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    for (int j = first; j < end; ++j) {
        std::vector<char> bytes = random_weight(defs[j].type, ggml_nbytes(m.w[j]), rng);
        ggml_backend_tensor_set(m.w[j], bytes.data(), 0, bytes.size());
    }

    if (scales || xs || gnorm || agate || normq || body || short_test) {
        if (short_test) {
            test_short(m, rng);
        } else if (normq || body) {
            test_normq(m, rng, body, edge);
        } else if (agate) {
            test_agate(m, rng);
        } else if (gnorm) {
            test_gnorm(m, rng);
        } else if (xs) {
            test_xs(m, rng);
        } else {
            test_scales(m, rng);
        }
        ggml_backend_buffer_free(wbuf);
        ggml_free(wctx);
        ggml_backend_free(m.be);
        ggml_backend_free(m.cpu);
        return 0;
    }

    std::normal_distribution<float> nd(0.0f, 1.0f);
    // 8: MMVQ; 100: a partial tile; more than 128: a Q6_K product on hipBLAS with qwen35.q6k_mmq off
    static const int64_t sizes[] = { 512, 9, 16, 64, 100, 128, 192, 385, 448, 576, 8 };
    uint64_t hash    = 0xcbf29ce484222325ull;
    long     n_count = 0;
    for (const int64_t n : sizes) {
        data d;
        d.n = n;
        auto fill = [&](std::vector<float> & v, size_t row) {
            v.resize(row*n);
            for (size_t i = 0; i < v.size(); ++i) {
                // every token has its own size, some values are 0 (a block of 32 zeros quantizes as in the stock kernel)
                const size_t tok = i/row;
                v[i] = (i/32) % 97 == 5 ? 0.0f : (0.2f + 0.1f*(tok % 7))*nd(rng);
            }
        };
        fill(d.x, N);
        fill(d.y, N);
        expect e;
        e.n         = n;
        e.on_mmq    = n > 8;
        e.q6_mmq    = q6kmmq || n <= 128;
        e.gluq8     = gluq8;
        e.up4       = gluq8 && ggml_kperf_on(GGML_KPERF_QWEN35_UPQ8) && ggml_kperf_on(GGML_KPERF_HIP_MMQ_KQUANT_XS) && up_width(n);
        e.up6       = e.up4 && q6kmmq;
        e.qshare    = qshare;
        e.pfaddnorm = addnorm;

        for (const test_case & tc : cases) {
            graph g;
            tc.build(g, m, d);
            g_got = counts();
            const std::vector<float> got = run(m, g);
            uint64_t h = 0xcbf29ce484222325ull;
            for (size_t i = 0; i < got.size()*sizeof(float); ++i) {
                h    = (h    ^ ((const unsigned char *) got.data())[i])*0x100000001b3ull;
                hash = (hash ^ ((const unsigned char *) got.data())[i])*0x100000001b3ull;
            }
            counts want = tc.want(e);
            if (!gluq8) {
                want.gluq8 = 0;
            }
            if (split_q4(int(n))) {
                want.split = want.upq8;
            }
            const bool ok = g_got == want;
            std::printf("%4lld tokens, %s: hash %016llx, gluq8 %d upq8 %d split %d kept %d shared %d addnorm %d pfres %d (expected %d %d %d %d %d %d %d)%s\n",
                (long long) n, tc.name, (unsigned long long) h, g_got.gluq8, g_got.upq8, g_got.split, g_got.kept, g_got.shared, g_got.addnorm, g_got.pfres,
                want.gluq8, want.upq8, want.split, want.kept, want.shared, want.addnorm, want.pfres, ok ? "" : " COUNT");
            n_count += !ok;
        }
    }
    std::printf("hash %016llx\n", (unsigned long long) hash);
    check(n_count == 0, "unexpected number of fused kernels");
    std::printf("PASS gluq8 %s, qshare %s, pfaddnorm %s, q6k_mmq %s\n", gluq8 ? "on" : "off", qshare ? "on" : "off", addnorm ? "on" : "off",
        q6kmmq ? "on" : "off");
    ggml_backend_buffer_free(wbuf);
    ggml_free(wctx);
    ggml_backend_free(m.be);
    ggml_backend_free(m.cpu);
    return 0;
}
