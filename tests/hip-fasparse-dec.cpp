// Standalone GPU fixture for hip.fasparse_dec (ggml/src/ggml-cuda/q35moe-fasparse.cuh):
// sparse FLASH_ATTN_EXT (n_kv_max > 0, no row list, D256, GQA 8) for 1 to 4 tokens per sequence on gfx1103.
//
// For each eligible case, verifies:
//   1. HIP_FASPARSE_DEC_HIT is logged when GGML_KPERF_TRACE=hip.fasparse_dec.
//   2. Result is BIT-EXACT (0 ULP) against stock flash_attn_ext_f16 given the exact same CPU-compacted (rows, mask) tensor pair: the
//      rows_ref child has every entry of the FLASH_ATTN_EXT code off by name (FA_REF_OFF of hip-fa-ref.h, not GGML_KPERF_OFF=all).
//   3. Result agrees closely (max_abs_diff < 2e-3) with the same op (dense mask, n_kv_max set) with only hip.fasparse_dec off.
// Also tests edge cases: non-256-multiple n_kv (300), multi-CU path (>4096 up to 200704), n_seq=2 with both
// broadcast (ne3=1) and per-sequence (ne3=2) masks, non-zero finite mask values, cells at [0..7] and [n_kv-8..n_kv-1],
// and guard refusals (n_kv_max==0, T==5, K->ne[3]==2, DKQ==128).
//
// The rows_ref child checks before it loads a backend that each FA entry is off (hip-fa-ref.h); if one is on, the setup is invalid (exit 2).
// The children write their results to temporary files in TMPDIR (default /tmp) that are unlinked as soon as they are made, before any child
// starts (a file that cannot be unlinked is an invalid setup, named in its line): the fixture writes nothing to the library directory.
// The fast output of a sparse case must be finite (a guard case only compares it with dense_ref, bit for bit). A non-finite value of a
// reference (rows_ref, dense_ref) is no measure of the fast output: the checks use the finite values, and a case that passes them with a
// non-finite reference value is invalid (an "INVALID" line, the next cases run).
// The parent knows the number of values of each result (the size of the op's output, none for rows_ref in a guard case) and checks it
// before it uses a file: a result file with another number, or that cannot be read, is invalid as a whole (no case of it is used).
// A run that cannot be started (fork) or waited for (waitpid), or that exits 2 (the rows_ref preflight stopped, or its result file cannot
// be written), is invalid and not judged. The pairs of the other runs are still compared (fast with rows_ref; fast with dense_ref and the
// guard cases): a failure there gives 1. Without a valid fast run nothing is compared. A run that fails its own check exits 1 at once.
// Exit: 0 all checks passed, 1 a check failed, 2 no check failed but the setup is invalid (a bad argument, a temporary file that cannot be
// made or unlinked, an invalid run or result file, or a case with a non-finite reference value).
// A case prints its "PASS" line after its checks passed; a sparse case that fails them prints its numbers in a "FAIL sparse" line.
// "ABS_LIBDIR --preflight" runs only that check with the setting of rows_ref, in the process itself, without a backend (exit 0 or 2); it
// is not a run of the fixture.
// Build & run:
//   g++ -O2 -std=c++17 -Iggml/include tests/hip-fasparse-dec.cpp -L$B/bin -lggml -lggml-base -Wl,-rpath,$B/bin -o $B/bin/hip-fasparse-dec
//   $B/bin/hip-fasparse-dec $B/bin
//   hip-fasparse-dec ABS_LIBDIR [--preflight]
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-kperf.h"

#include "hip-fa-ref.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

static void check(bool ok, const char * what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        std::exit(1);
    }
}

// a child whose result file cannot be written (call: fdopen, fwrite or fclose): an INVALID line, exit 2 (its checks so far passed: a failed
// check exits 1 at once)
static void check_write(bool ok, const char * call, const char * mode) {
    if (!ok) {
        std::printf("INVALID setup: %s of the result file of the run %s: %s\n", call, mode, std::strerror(errno));
        std::fflush(stdout);
        _exit(2);
    }
}

static int g_hits = 0;

static void log_cb(ggml_log_level level, const char * text, void *) {
    if (std::strstr(text, "HIP_FASPARSE_DEC_HIT")) {
        g_hits++;
        return;
    }
    if (level != GGML_LOG_LEVEL_DEBUG && level != GGML_LOG_LEVEL_INFO) {
        std::fputs(text, stderr);
    }
}

struct sparse_case {
    const char * name;
    int64_t      hs;
    int64_t      gqa;
    int64_t      nh;
    int64_t      n_kv;
    int64_t      n_tok;
    int64_t      n_seq;
    int64_t      mask_ne3;
    int64_t      k_ne3;
    int32_t      n_kv_max;
    int32_t      n_live;
    ggml_type    kv_type;
    bool         nonzero_mask;
    bool         boundary_cells;
    bool         want_hit;
};

static std::vector<uint8_t> make_kv_bytes(ggml_type type, int64_t ne, std::mt19937 & gen) {
    if (type == GGML_TYPE_F16) {
        std::uniform_real_distribution<float> dis(-0.5f, 0.5f);
        std::vector<uint8_t> b(ne * sizeof(ggml_fp16_t));
        auto * h = reinterpret_cast<ggml_fp16_t *>(b.data());
        for (int64_t i = 0; i < ne; ++i) {
            h[i] = ggml_fp32_to_fp16(dis(gen));
        }
        return b;
    }
    check(type == GGML_TYPE_Q8_0, "kv type");
    std::uniform_real_distribution<float> dd(0.004f, 0.015f);
    std::uniform_int_distribution<int>    dq(-127, 127);
    const int64_t nb = ne / 32;
    std::vector<uint8_t> b(nb * 34);
    for (int64_t ib = 0; ib < nb; ++ib) {
        const ggml_fp16_t d = ggml_fp32_to_fp16(dd(gen));
        std::memcpy(b.data() + ib * 34, &d, 2);
        for (int j = 0; j < 32; ++j) {
            b[ib * 34 + 2 + j] = uint8_t(int8_t(dq(gen)));
        }
    }
    return b;
}

static void build_sparse_mask(
        const sparse_case & sc, std::mt19937 & gen,
        std::vector<ggml_fp16_t> & mask_full,
        std::vector<int32_t> & rows_compact,
        std::vector<ggml_fp16_t> & mask_compact,
        int64_t & n_pack_out) {
    const ggml_fp16_t ninf = ggml_fp32_to_fp16(-INFINITY);
    mask_full.assign(sc.n_kv * sc.n_tok * sc.mask_ne3, ninf);

    std::uniform_real_distribution<float> mdis(-0.5f, 0.25f);
    std::uniform_int_distribution<int64_t> cdis(0, sc.n_kv - 1);

    for (int64_t s = 0; s < sc.mask_ne3; ++s) {
        // Shared base set so T=2..4 mimics QSA overlap, plus per-token unique picks.
        std::vector<int64_t> base;
        base.reserve(sc.n_live);
        if (sc.boundary_cells && sc.n_kv >= 16) {
            for (int64_t i = 0; i < 8 && (int64_t) base.size() < sc.n_live; ++i) {
                base.push_back(i);
            }
            for (int64_t i = sc.n_kv - 8; i < sc.n_kv && (int64_t) base.size() < sc.n_live; ++i) {
                base.push_back(i);
            }
        }
        while ((int64_t) base.size() < sc.n_live) {
            base.push_back(cdis(gen));
        }

        for (int64_t t = 0; t < sc.n_tok; ++t) {
            ggml_fp16_t * row = mask_full.data() + (s * sc.n_tok + t) * sc.n_kv;
            const int64_t keep_shared = (sc.n_live * 4) / 5;
            for (int64_t i = 0; i < keep_shared; ++i) {
                const float mv = sc.nonzero_mask ? mdis(gen) : 0.0f;
                row[base[i]] = ggml_fp32_to_fp16(mv);
            }
            for (int64_t i = keep_shared; i < sc.n_live; ++i) {
                const int64_t col = cdis(gen);
                const float mv = sc.nonzero_mask ? mdis(gen) : 0.0f;
                row[col] = ggml_fp32_to_fp16(mv);
            }
        }
    }

    if (!sc.want_hit) {
        n_pack_out = 0;
        return;
    }

    const int64_t n_union = std::min<int64_t>(sc.n_kv, sc.n_tok * int64_t(sc.n_kv_max));
    const int64_t n_pack  = GGML_PAD(n_union, 256);
    n_pack_out = n_pack;

    rows_compact.assign(n_pack * sc.n_seq, -1);
    mask_compact.assign(n_pack * sc.n_tok * sc.n_seq, ninf);

    for (int64_t s = 0; s < sc.n_seq; ++s) {
        const int64_t ms = s % sc.mask_ne3;
        int64_t out_i = 0;
        for (int64_t col = 0; col < sc.n_kv; ++col) {
            bool any = false;
            for (int64_t t = 0; t < sc.n_tok; ++t) {
                const float v = ggml_fp16_to_fp32(mask_full[(ms * sc.n_tok + t) * sc.n_kv + col]);
                if (std::isfinite(v)) {
                    any = true;
                    break;
                }
            }
            if (any && out_i < n_pack) {
                rows_compact[s * n_pack + out_i] = int32_t(col);
                for (int64_t t = 0; t < sc.n_tok; ++t) {
                    mask_compact[(s * sc.n_tok + t) * n_pack + out_i] = mask_full[(ms * sc.n_tok + t) * sc.n_kv + col];
                }
                out_i++;
            }
        }
    }
}

static std::vector<float> run_sparse_op(
        ggml_backend_t be, const sparse_case & sc,
        const std::vector<float> & q_data,
        const std::vector<uint8_t> & k_bytes,
        const std::vector<uint8_t> & v_bytes,
        const std::vector<ggml_fp16_t> & mask_full) {
    ggml_context * ctx = ggml_init({ ggml_tensor_overhead() * 16 + ggml_graph_overhead(), nullptr, true });
    ggml_tensor * k0 = ggml_new_tensor_4d(ctx, sc.kv_type, sc.hs, sc.nh, sc.n_kv, sc.k_ne3);
    ggml_tensor * v0 = ggml_new_tensor_4d(ctx, sc.kv_type, sc.hs, sc.nh, sc.n_kv, sc.k_ne3);
    ggml_tensor * q0 = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, sc.hs, sc.nh * sc.gqa, sc.n_tok, sc.n_seq);
    ggml_tensor * m  = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, sc.n_kv, sc.n_tok, 1, sc.mask_ne3);
    ggml_tensor * k  = ggml_permute(ctx, k0, 0, 2, 1, 3);
    ggml_tensor * v  = ggml_permute(ctx, v0, 0, 2, 1, 3);
    ggml_tensor * q  = ggml_permute(ctx, q0, 0, 2, 1, 3);
    ggml_tensor * o  = ggml_flash_attn_ext(ctx, q, k, v, m, 1.0f / sqrtf(float(sc.hs)), 0.0f, 0.0f);
    ggml_flash_attn_ext_set_n_kv_max(o, sc.n_kv_max);
    ggml_prec_set_acc(o, GGML_PREC_F32);

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, o);
    ggml_gallocr_t ga = ggml_gallocr_new(ggml_backend_get_default_buffer_type(be));
    check(ggml_gallocr_alloc_graph(ga, gf), "alloc sparse");

    ggml_backend_tensor_set(q0, q_data.data(), 0, ggml_nbytes(q0));
    ggml_backend_tensor_set(k0, k_bytes.data(), 0, ggml_nbytes(k0));
    ggml_backend_tensor_set(v0, v_bytes.data(), 0, ggml_nbytes(v0));
    ggml_backend_tensor_set(m, mask_full.data(), 0, ggml_nbytes(m));

    check(ggml_backend_graph_compute(be, gf) == GGML_STATUS_SUCCESS, "compute sparse");
    std::vector<float> out(ggml_nelements(o));
    ggml_backend_tensor_get(o, out.data(), 0, ggml_nbytes(o));

    ggml_gallocr_free(ga);
    ggml_free(ctx);
    return out;
}

static std::vector<float> run_rows_op(
        ggml_backend_t be, const sparse_case & sc, int64_t n_pack,
        const std::vector<float> & q_data,
        const std::vector<uint8_t> & k_bytes,
        const std::vector<uint8_t> & v_bytes,
        const std::vector<int32_t> & rows_compact,
        const std::vector<ggml_fp16_t> & mask_compact) {
    ggml_context * ctx = ggml_init({ ggml_tensor_overhead() * 16 + ggml_graph_overhead(), nullptr, true });
    ggml_tensor * k0 = ggml_new_tensor_4d(ctx, sc.kv_type, sc.hs, sc.nh, sc.n_kv, sc.k_ne3);
    ggml_tensor * v0 = ggml_new_tensor_4d(ctx, sc.kv_type, sc.hs, sc.nh, sc.n_kv, sc.k_ne3);
    ggml_tensor * q0 = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, sc.hs, sc.nh * sc.gqa, sc.n_tok, sc.n_seq);
    ggml_tensor * m  = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, n_pack, sc.n_tok, 1, sc.n_seq);
    ggml_tensor * r  = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_pack, sc.n_seq);
    ggml_tensor * k  = ggml_permute(ctx, k0, 0, 2, 1, 3);
    ggml_tensor * v  = ggml_permute(ctx, v0, 0, 2, 1, 3);
    ggml_tensor * q  = ggml_permute(ctx, q0, 0, 2, 1, 3);
    ggml_tensor * o  = ggml_flash_attn_ext_rows(ctx, q, k, v, m, r, 1.0f / sqrtf(float(sc.hs)), 0.0f, 0.0f);
    ggml_prec_set_acc(o, GGML_PREC_F32);

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, o);
    ggml_gallocr_t ga = ggml_gallocr_new(ggml_backend_get_default_buffer_type(be));
    check(ggml_gallocr_alloc_graph(ga, gf), "alloc rows");

    ggml_backend_tensor_set(q0, q_data.data(), 0, ggml_nbytes(q0));
    ggml_backend_tensor_set(k0, k_bytes.data(), 0, ggml_nbytes(k0));
    ggml_backend_tensor_set(v0, v_bytes.data(), 0, ggml_nbytes(v0));
    ggml_backend_tensor_set(r, rows_compact.data(), 0, ggml_nbytes(r));
    ggml_backend_tensor_set(m, mask_compact.data(), 0, ggml_nbytes(m));

    check(ggml_backend_graph_compute(be, gf) == GGML_STATUS_SUCCESS, "compute rows");
    std::vector<float> out(ggml_nelements(o));
    ggml_backend_tensor_get(o, out.data(), 0, ggml_nbytes(o));

    ggml_gallocr_free(ga);
    ggml_free(ctx);
    return out;
}

static void run_child(const char * libdir, const std::vector<sparse_case> & cases, const char * mode, const int out_fd) {
    if (std::strcmp(mode, "fast") == 0) {
        unsetenv("GGML_KPERF_OFF");
        setenv("GGML_KPERF_TRACE", "hip.fasparse_dec", 1);
    } else if (std::strcmp(mode, "rows_ref") == 0) {
        unsetenv("GGML_KPERF_TRACE");
        if (!fa_ref_setup({})) {
            std::fflush(stdout);
            _exit(2);
        }
    } else {
        setenv("GGML_KPERF_OFF", "hip.fasparse_dec", 1);
        unsetenv("GGML_KPERF_TRACE");
    }

    ggml_log_set(log_cb, nullptr);
    ggml_backend_load_all_from_path(libdir);
    ggml_backend_dev_t dev = ggml_backend_dev_by_name("ROCm0");
    check(dev != nullptr, "ROCm0 device");
    ggml_backend_t be = ggml_backend_dev_init(dev, nullptr);
    check(be != nullptr, "ROCm0 init");

    FILE * f = fdopen(out_fd, "wb");
    check_write(f != nullptr, "fdopen", mode);

    int expected_hits = 0;
    for (size_t ci = 0; ci < cases.size(); ++ci) {
        const sparse_case & sc = cases[ci];
        std::mt19937 gen(1000u + uint32_t(ci) * 17u);

        std::uniform_real_distribution<float> qdis(-1.0f, 1.0f);
        std::vector<float> q_data(sc.hs * sc.nh * sc.gqa * sc.n_tok * sc.n_seq);
        for (float & x : q_data) {
            x = qdis(gen);
        }
        auto k_bytes = make_kv_bytes(sc.kv_type, sc.hs * sc.nh * sc.n_kv * sc.k_ne3, gen);
        auto v_bytes = make_kv_bytes(sc.kv_type, sc.hs * sc.nh * sc.n_kv * sc.k_ne3, gen);

        std::vector<ggml_fp16_t> mask_full, mask_compact;
        std::vector<int32_t> rows_compact;
        int64_t n_pack = 0;
        build_sparse_mask(sc, gen, mask_full, rows_compact, mask_compact, n_pack);

        int hits_before = g_hits;
        std::vector<float> res;
        if (std::strcmp(mode, "rows_ref") == 0) {
            if (sc.want_hit) {
                res = run_rows_op(be, sc, n_pack, q_data, k_bytes, v_bytes, rows_compact, mask_compact);
            }
        } else {
            res = run_sparse_op(be, sc, q_data, k_bytes, v_bytes, mask_full);
        }

        if (std::strcmp(mode, "fast") == 0) {
            const int got = g_hits - hits_before;
            const int want = sc.want_hit ? 1 : 0;
            if (got != want) {
                std::fprintf(stderr, "FAIL case %s: hits=%d want=%d\n", sc.name, got, want);
                std::exit(1);
            }
            expected_hits += want;
        }

        const uint64_t n = res.size();
        check_write(std::fwrite(&n, sizeof(n), 1, f) == 1 && (n == 0 || std::fwrite(res.data(), sizeof(float), n, f) == n), "fwrite", mode);
    }

    // Regression test for masked-tail stale-V invariance:
    // On gfx1103, stock flash_attn_ext_f16 has been observed to change output slightly when masked-out (-inf) KV cells
    // hold stale negative V values (left behind by llama_memory_seq_rm / MTP rollback) compared to zeroed memory.
    // Verify hip.fasparse_dec (fagqa / fagqa4) is strictly 0-ULP invariant to stale negative V in masked cells.
    if (std::strcmp(mode, "fast") == 0) {
        for (int n_tok : { 1, 4 }) {
            for (ggml_type kv_t : { GGML_TYPE_Q8_0, GGML_TYPE_F16 }) {
                sparse_case sc = { "stale_v_tail", 256, 8, 2, 4096, n_tok, 1, 1, 1, 512, 400, kv_t, false, true, true };
                std::mt19937 gen(9000u + uint32_t(n_tok * 31 + int(kv_t)));
                std::uniform_real_distribution<float> qdis(-1.0f, 1.0f);
                std::vector<float> q_data(sc.hs * sc.nh * sc.gqa * sc.n_tok);
                for (float & x : q_data) x = qdis(gen);

                const int64_t n_live = 400;
                const int64_t row_el = sc.hs * sc.nh;
                std::vector<float> kf(row_el * sc.n_kv, 0.0f), vf_zero(row_el * sc.n_kv, 0.0f), vf_neg(row_el * sc.n_kv, -10.0f);
                for (int64_t r = 0; r < n_live; ++r) {
                    for (int64_t j = 0; j < row_el; ++j) {
                        kf[r * row_el + j] = 0.3f * qdis(gen);
                        const float v = 0.3f * qdis(gen);
                        vf_zero[r * row_el + j] = v;
                        vf_neg [r * row_el + j] = v;
                    }
                }
                auto pack_kv = [&](const std::vector<float> & src) {
                    std::vector<uint8_t> out(ggml_row_size(kv_t, src.size()));
                    if (kv_t == GGML_TYPE_F16) {
                        ggml_fp32_to_fp16_row(src.data(), (ggml_fp16_t *) out.data(), src.size());
                    } else {
                        ggml_quantize_chunk(kv_t, src.data(), out.data(), 0, 1, src.size(), nullptr);
                    }
                    return out;
                };
                auto kb = pack_kv(kf);
                auto vb0 = pack_kv(vf_zero);
                auto vbn = pack_kv(vf_neg);

                const ggml_fp16_t ninf = ggml_fp32_to_fp16(-INFINITY);
                const ggml_fp16_t zero = ggml_fp32_to_fp16(0.0f);
                std::vector<ggml_fp16_t> mask_full(sc.n_kv * sc.n_tok, ninf);
                for (int64_t t = 0; t < sc.n_tok; ++t) {
                    for (int64_t r = 0; r < n_live; ++r) {
                        mask_full[t * sc.n_kv + r] = zero;
                    }
                }

                int hb = g_hits;
                auto o0 = run_sparse_op(be, sc, q_data, kb, vb0, mask_full);
                auto on = run_sparse_op(be, sc, q_data, kb, vbn, mask_full);
                check(g_hits - hb == 2, "stale_v_tail must hit hip.fasparse_dec");
                check(o0.size() == on.size() && std::memcmp(o0.data(), on.data(), o0.size() * sizeof(float)) == 0,
                    "stale negative V in masked cells changed hip.fasparse_dec output");
                std::printf("PASS stale_v_tail(T=%d,%s): 0 bit diffs vs zeroed masked tail\n", n_tok, ggml_type_name(kv_t));
                expected_hits += 2;
            }
        }
    }

    // Observational check in the rows_ref child (the FA entries off) on stock ggml_flash_attn_ext
    // (T=87, n_kv=256, F16 KV, causal mask with [87..255] = -inf): records whether setting finite V[87]
    // to +1.0f or -1.0f changes output relative to +0.0f. Asserts finiteness only so future ROCm/compiler/
    // upstream changes that eliminate the stock drift do not fail this test.
    if (std::strcmp(mode, "rows_ref") == 0) {
        const int n_q = 87, n_kv = 256, nh_q = 16, nh_kv = 4, hs = 256;
        const int n_q_pad = GGML_PAD(n_q, 16);
        std::vector<float> q_s(hs * n_q * nh_q);
        std::vector<ggml_fp16_t> k_s(hs * n_kv * nh_kv, ggml_fp32_to_fp16(0.0f));
        std::vector<ggml_fp16_t> v0(hs * n_kv * nh_kv, ggml_fp32_to_fp16(0.0f));
        std::vector<ggml_fp16_t> m_s(n_kv * n_q_pad, ggml_fp32_to_fp16(-INFINITY));
        for (size_t i = 0; i < q_s.size(); ++i) {
            q_s[i] = 0.1f * std::sin(float(i * 13 + 7));
        }
        for (int h = 0; h < nh_kv; ++h) {
            for (int r = 0; r < n_q; ++r) {
                for (int d = 0; d < hs; ++d) {
                    k_s[(h * n_kv + r) * hs + d] = ggml_fp32_to_fp16(0.2f * std::cos(float(h * 997 + r * 31 + d)));
                    v0 [(h * n_kv + r) * hs + d] = ggml_fp32_to_fp16(0.2f * std::sin(float(h * 881 + r * 17 + d)));
                }
            }
        }
        for (int r = 0; r < n_q; ++r) {
            for (int c = 0; c <= r; ++c) {
                m_s[r * n_kv + c] = ggml_fp32_to_fp16(0.0f);
            }
        }
        auto run_stock_fa = [&](const std::vector<ggml_fp16_t> & v_in) {
            ggml_context * ctx = ggml_init({ 32 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true });
            ggml_tensor * Q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, hs, n_q,  nh_q,  1);
            ggml_tensor * K = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, hs, n_kv, nh_kv, 1);
            ggml_tensor * V = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, hs, n_kv, nh_kv, 1);
            ggml_tensor * M = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, n_kv, n_q_pad, 1, 1);
            ggml_tensor * O = ggml_flash_attn_ext(ctx, Q, K, V, M, 1.0f / std::sqrt(float(hs)), 0.0f, 0.0f);
            ggml_cgraph * gf = ggml_new_graph(ctx);
            ggml_build_forward_expand(gf, O);
            ggml_gallocr_t ga = ggml_gallocr_new(ggml_backend_get_default_buffer_type(be));
            check(ggml_gallocr_alloc_graph(ga, gf), "alloc stock_stale_v");
            ggml_backend_tensor_set(Q, q_s.data(),  0, ggml_nbytes(Q));
            ggml_backend_tensor_set(K, k_s.data(),  0, ggml_nbytes(K));
            ggml_backend_tensor_set(V, v_in.data(), 0, ggml_nbytes(V));
            ggml_backend_tensor_set(M, m_s.data(),  0, ggml_nbytes(M));
            check(ggml_backend_graph_compute(be, gf) == GGML_STATUS_SUCCESS, "compute stock_stale_v");
            std::vector<float> out(ggml_nelements(O));
            ggml_backend_tensor_get(O, out.data(), 0, ggml_nbytes(O));
            ggml_gallocr_free(ga);
            ggml_free(ctx);
            return out;
        };
        auto vp = v0, vn = v0;
        for (int h = 0; h < nh_kv; ++h) {
            for (int d = 0; d < hs; ++d) {
                vp[(h * n_kv + 87) * hs + d] = ggml_fp32_to_fp16( 1.0f);
                vn[(h * n_kv + 87) * hs + d] = ggml_fp32_to_fp16(-1.0f);
            }
        }
        auto o0 = run_stock_fa(v0);
        auto op = run_stock_fa(vp);
        auto on = run_stock_fa(vn);
        size_t pos_diffs = 0, neg_diffs = 0;
        float pos_max = 0.0f, neg_max = 0.0f;
        int q_min = n_q, q_max = -1;
        for (size_t i = 0; i < o0.size(); ++i) {
            check(std::isfinite(o0[i]) && std::isfinite(op[i]) && std::isfinite(on[i]), "stock_stale_v finite");
            uint32_t u0, up, un;
            std::memcpy(&u0, &o0[i], 4);
            std::memcpy(&up, &op[i], 4);
            std::memcpy(&un, &on[i], 4);
            if (u0 != up) {
                ++pos_diffs;
                pos_max = std::max(pos_max, std::fabs(o0[i] - op[i]));
            }
            if (u0 != un) {
                ++neg_diffs;
                neg_max = std::max(neg_max, std::fabs(o0[i] - on[i]));
                const int qi = int(i / (nh_q * hs));
                q_min = std::min(q_min, qi);
                q_max = std::max(q_max, qi);
            }
        }
        std::printf("NOTE stock_rdna3_masked_v_obs(fa-ref,r87): +1.0f->%zu diffs (max=%.3e), -1.0f->%zu diffs (max=%.3e, q=[%d..%d], finite)\n",
            pos_diffs, pos_max, neg_diffs, neg_max, q_min, q_max);
    }

    check_write(std::fclose(f) == 0, "fclose", mode);
    ggml_backend_free(be);
    if (std::strcmp(mode, "fast") == 0) {
        std::printf("fast mode OK: %d/%d hits\n", g_hits, expected_hits);
    }
    std::fflush(stdout);
    _exit(0);
}

// the number of values of the result of a case in the run mode: the size of the op's output, none for rows_ref in a guard case (no op)
static uint64_t n_values(const sparse_case & sc, const char * mode) {
    if (!sc.want_hit && std::strcmp(mode, "rows_ref") == 0) {
        return 0;
    }
    return uint64_t(sc.hs * sc.nh * sc.gqa * sc.n_tok * sc.n_seq);
}

// the results of the child mode from the start of its file: a record per case (a length n = want[i], then n floats) and nothing after them.
// A file that cannot be read or has other data: an INVALID line, false
static bool read_outputs(const int fd, const char * mode, const std::vector<uint64_t> & want, std::vector<std::vector<float>> & out) {
    FILE * f = lseek(fd, 0, SEEK_SET) == 0 ? fdopen(fd, "rb") : nullptr;
    if (f == nullptr) {
        std::printf("INVALID setup: the result file of the run %s cannot be read: %s\n", mode, std::strerror(errno));
        return false;
    }
    std::vector<uint8_t> buf;
    uint8_t chunk[65536];
    size_t k = 0;
    while ((k = std::fread(chunk, 1, sizeof(chunk), f)) > 0) {
        buf.insert(buf.end(), chunk, chunk + k);
    }
    const bool read_error = std::ferror(f) != 0;
    const int err = errno;
    std::fclose(f);
    if (read_error) {
        std::printf("INVALID setup: the result file of the run %s cannot be read: %s\n", mode, std::strerror(err));
        return false;
    }
    out.assign(want.size(), {});
    size_t pos = 0;
    for (size_t i = 0; i < want.size(); ++i) {
        uint64_t n = 0;
        if (buf.size() - pos < sizeof(n)) {
            std::printf("INVALID setup: the result file of the run %s ends before the result of the case %zu\n", mode, i);
            return false;
        }
        std::memcpy(&n, buf.data() + pos, sizeof(n));
        pos += sizeof(n);
        if (n != want[i]) {
            std::printf("INVALID setup: the result file of the run %s has %llu values for the case %zu, not %llu\n", mode, (unsigned long long) n, i,
                (unsigned long long) want[i]);
            return false;
        }
        if (n > (buf.size() - pos) / sizeof(float)) {
            std::printf("INVALID setup: the result file of the run %s ends in the result of the case %zu\n", mode, i);
            return false;
        }
        out[i].resize(n);
        if (n > 0) {
            std::memcpy(out[i].data(), buf.data() + pos, n * sizeof(float));
        }
        pos += n * sizeof(float);
    }
    if (pos != buf.size()) {
        std::printf("INVALID setup: the result file of the run %s has %zu bytes after the %zu results\n", mode, buf.size() - pos, want.size());
        return false;
    }
    return true;
}

int main(int argc, char ** argv) {
    // line-buffered: each line is one write, so it stays whole in a log that also takes stderr
    setvbuf(stdout, nullptr, _IOLBF, 0);
    const bool preflight = argc == 3 && std::strcmp(argv[2], "--preflight") == 0;
    if ((argc != 2 && !preflight) || !fa_ref_dir_ok(argv[1])) {
        return fa_ref_usage("hip-fasparse-dec ABS_LIBDIR [--preflight]");
    }
    if (preflight) {
        return fa_ref_setup({}) ? 0 : 2;
    }
    const char * libdir = argv[1];

    const std::vector<sparse_case> cases = {
        // 1-block compaction path (n_kv == 4096 >= max(4096, 2*n_kv_max))
        { "t1_q8_4096_n512", 256, 8, 2,   4096, 1, 1, 1, 1,  512,  400, GGML_TYPE_Q8_0, false, true,  true },
        { "t2_f16_4096",     256, 8, 2,   4096, 2, 1, 1, 1,  512,  400, GGML_TYPE_F16,  true,  true,  true },
        { "t3_q8_4096",      256, 8, 2,   4096, 3, 1, 1, 1,  512,  450, GGML_TYPE_Q8_0, false, true,  true },
        { "t4_q8_4096_n1k",  256, 8, 2,   4096, 4, 1, 1, 1, 1024,  900, GGML_TYPE_Q8_0, false, true,  true },
        // Multi-CU compaction path (n_kv > 4096)
        { "t1_q8_32k",       256, 8, 2,  32768, 1, 1, 1, 1, 2051, 2048, GGML_TYPE_Q8_0, false, true,  true },
        { "t2_q8_32k",       256, 8, 2,  32768, 2, 1, 1, 1, 2051, 1500, GGML_TYPE_Q8_0, true,  true,  true },
        { "t3_f16_32k",      256, 8, 2,  32768, 3, 1, 1, 1, 1024,  900, GGML_TYPE_F16,  true,  true,  true },
        { "t4_q8_32k",       256, 8, 2,  32768, 4, 1, 1, 1, 2051, 2048, GGML_TYPE_Q8_0, false, true,  true },
        { "t1_q8_200k",      256, 8, 2, 200704, 1, 1, 1, 1, 2051, 2051, GGML_TYPE_Q8_0, false, true,  true },
        { "t4_q8_200k",      256, 8, 2, 200704, 4, 1, 1, 1, 2051, 2051, GGML_TYPE_Q8_0, false, true,  true },
        { "t1_q8_32k_nh4",   256, 8, 4,  32768, 1, 1, 1, 1, 1024,  800, GGML_TYPE_Q8_0, false, true,  true },
        // Guard refusals (must NOT hit and must match stock bit-for-bit)
        { "guard_shallow_256",  256, 8, 2,  256, 1, 1, 1, 1,  256,  120, GGML_TYPE_Q8_0, false, false, false },
        { "guard_shallow_2x",   256, 8, 2, 4096, 4, 1, 1, 1, 2051, 1800, GGML_TYPE_Q8_0, false, false, false },
        { "guard_streamk_s12",  256, 8, 2, 8192, 1,12, 1,12,  512,  400, GGML_TYPE_Q8_0, false, false, false },
        { "guard_nkvmax0",      256, 8, 2, 4096, 1, 1, 1, 1,    0,  512, GGML_TYPE_Q8_0, false, false, false },
        { "guard_t5",           256, 8, 2, 8192, 5, 1, 1, 1,  512,  400, GGML_TYPE_Q8_0, false, false, false },
        { "guard_kne3_2",       256, 8, 2, 8192, 2, 2, 2, 2,  512,  400, GGML_TYPE_Q8_0, false, false, false },
        { "guard_dkq128",       128, 8, 2, 8192, 1, 1, 1, 1,  512,  400, GGML_TYPE_Q8_0, false, false, false },
    };

    // a file per child, made before the children and unlinked at once: when the children start no name is left in a directory
    const char * modes[3] = { "fast", "rows_ref", "dense_ref" };
    int fds[3];
    for (int & fd : fds) {
        std::string path;
        fd = fa_ref_mkstemp("hip-fasparse-dec", path);
        if (fd < 0) {
            return 2; // no child has run yet
        }
        if (unlink(path.c_str()) != 0) {
            std::printf("INVALID setup: %s cannot be removed: %s\n", path.c_str(), std::strerror(errno));
            return 2; // no child has run yet
        }
    }

    // the status of each run: an invalid run (not started, not waited for, exit 2) prints its line and is not judged; the other runs still
    // run. A run that exits 1 (or another code, or by a signal) failed a check: FAIL at once. No check failed before any of these returns.
    bool valid[3] = { false, false, false };
    for (int i = 0; i < 3; ++i) {
        const pid_t pid = fork();
        int status = 0;
        if (pid < 0) {
            (void) fa_ref_fork_error("fork", modes[i], errno, 0);
        } else if (pid == 0) {
            run_child(libdir, cases, modes[i], fds[i]);
        } else if (fa_ref_waitpid(pid, &status) != pid) {
            (void) fa_ref_fork_error("waitpid", modes[i], errno, 0);
        } else if (WIFEXITED(status) && WEXITSTATUS(status) == 2) {
            (void) fa_ref_run_invalid(modes[i], std::strcmp(modes[i], "rows_ref") == 0, 0);
        } else {
            check(WIFEXITED(status) && WEXITSTATUS(status) == 0, modes[i]);
            valid[i] = true;
        }
        if (!valid[0]) {
            return 2; // every pair needs the fast run
        }
    }

    // the result files of the valid runs, each with the expected number of values per case
    std::vector<std::vector<float>> res[3];
    for (int m = 0; m < 3; ++m) {
        std::vector<uint64_t> want;
        for (const sparse_case & sc : cases) {
            want.push_back(n_values(sc, modes[m]));
        }
        valid[m] = valid[m] && read_outputs(fds[m], modes[m], want, res[m]);
    }
    if (!valid[0]) {
        return 2; // every pair needs the fast results
    }
    const bool rows_ok = valid[1], dense_ok = valid[2];

    // the cases whose references have a non-finite value and that failed no check
    int n_invalid = 0;
    for (size_t i = 0; i < cases.size(); ++i) {
        const sparse_case & sc = cases[i];
        const auto & a = res[0][i];

        if (!sc.want_hit) {
            if (!dense_ok) {
                continue; // a guard case is compared with dense_ref only
            }
            // bit-exact where the dense reference is finite
            const auto & d = res[2][i];
            size_t n_diff = 0, d_bad = 0;
            for (size_t j = 0; j < a.size(); ++j) {
                if (!std::isfinite(d[j])) {
                    d_bad++;
                } else if (std::memcmp(&a[j], &d[j], sizeof(float)) != 0) {
                    n_diff++;
                }
            }
            check(n_diff == 0, sc.name);
            if (d_bad > 0) {
                std::printf("INVALID guard %-18s: %zu non-finite values in dense_ref\n", sc.name, d_bad);
                n_invalid++;
                continue;
            }
            std::printf("PASS guard  %-18s: bit-exact fallback\n", sc.name);
            continue;
        }

        // the fast output finite; bit-exact where rows_ref is finite, close where dense_ref is finite (each if its file is valid)
        size_t bit_diffs = 0, r_bad = 0, d_bad = 0;
        float max_diff = 0.0f;
        for (size_t j = 0; j < a.size(); ++j) {
            check(std::isfinite(a[j]), sc.name);
            if (rows_ok) {
                const float r = res[1][i][j];
                if (!std::isfinite(r)) {
                    r_bad++;
                } else if (std::memcmp(&a[j], &r, sizeof(float)) != 0) {
                    bit_diffs++;
                }
            }
            if (dense_ok) {
                const float d = res[2][i][j];
                if (!std::isfinite(d)) {
                    d_bad++;
                } else {
                    max_diff = std::max(max_diff, std::fabs(a[j] - d));
                }
            }
        }
        const bool exact = bit_diffs == 0;
        const bool agree = max_diff < 2e-3f;
        if (!exact || !agree) {
            char rb[32] = "n/a", db[32] = "n/a";
            if (rows_ok) {
                std::snprintf(rb, sizeof(rb), "%zu", bit_diffs);
            }
            if (dense_ok) {
                std::snprintf(db, sizeof(db), "%.3e", max_diff);
            }
            std::fprintf(stderr, "FAIL sparse %s: bit_diffs_vs_rows_ref=%s max_abs_vs_dense=%s%s\n", sc.name, rb, db,
                r_bad + d_bad > 0 ? " (non-finite reference values not compared)" : "");
        }
        check(exact, "bit-exact vs compacted rows stock flash_attn_ext_f16");
        check(agree, "numeric agreement vs dense masked stock FA");
        if (!rows_ok || !dense_ok) {
            continue; // not compared with both references: no PASS line
        }
        if (r_bad + d_bad > 0) {
            std::printf("INVALID sparse %-18s: non-finite values in rows_ref %zu, in dense_ref %zu (the finite ones: bit_diffs_vs_rows_ref=%zu "
                "max_abs_vs_dense=%.3e)\n", sc.name, r_bad, d_bad, bit_diffs, max_diff);
            n_invalid++;
            continue;
        }
        std::printf("PASS sparse %-18s: bit_diffs_vs_rows_ref=%zu max_abs_vs_dense=%.3e\n",
            sc.name, bit_diffs, max_diff);
    }

    if (!rows_ok || !dense_ok) {
        std::printf("INVALID: no check failed, but the cases were not compared with %s (its run or its result file is invalid)\n",
            !rows_ok && !dense_ok ? "rows_ref and dense_ref" : !rows_ok ? "rows_ref" : "dense_ref");
    }
    if (n_invalid > 0) {
        std::printf("INVALID: %d of %zu cases have a non-finite reference value, no check failed\n", n_invalid, cases.size());
    }
    if (!rows_ok || !dense_ok || n_invalid > 0) {
        return 2;
    }
    std::printf("ALL %zu CASES PASSED\n", cases.size());
    return 0;
}
