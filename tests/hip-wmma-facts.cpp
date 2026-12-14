// Standalone GPU fixture of the WMMA facts that the per-token attention forms rely on (Sm == Om bit for bit, +0 padding columns):
// v_wmma_f32_16x16x16_f16 and v_wmma_f16_16x16x16_f16 (tied, opsel 0 then opsel 1, the pattern of mma.cuh) as the HIP backend builds
// them (ggml-cuda/wmma-facts.cuh), reached through ggml_backend_wmma_facts. No model, no graph. Run it in every gate and after any
// compiler or ROCm change. D[m][n] = sum over k of A[m][k] B[n][k] + C[m][n] on tiles of 16 x 16; for each path (f32, f16):
//   guards: refusals of the hook (path id, tensor types and shapes, d over c) return a reason and leave d unchanged.
//   f1:     determinism: 8192 tiles (normal values; other rows of A random bits; C random bits; other rows of A +-65504) give the same
//           bits in a second call, in every wave slot of a block (the tiles moved by 1, 2 and 3 places) and in another block with the
//           same slot (moved by 4096 places).
//   f2:     element independence: D[i][j] depends only on A row i, B column j and C[i][j]. Each family changes 2048 tiles (i, j vary):
//           other rows of A / other columns of B random bits (Inf, NaN and subnormals included), C outside (i, j) random bits, all
//           three, other rows of A / other columns of B +-65504, signed zeros in all of them; the values that depend only on unchanged
//           inputs (row i, column j or (i, j)) keep their bits, and the change reaches other values that both calls wrote (control: the
//           comparison sees it; a value still holding a call's sentinel is not counted as a change).
//   halves: f16, the low and the high half of every value agree (the second WMMA takes C from the half the first one kept).
// Before any part: the device premise (hip-fixture-verdict.h): the backend's device, by a property query, is gfx1103 with wave size 32,
// else INVALID. Each part of f1, f2 and halves also has a "calls" check per path: the hook took every call of the part (on the verified
// device an observed refusal of these supported inputs FAILs it, a launch-contract failure; no WMMA comparison takes place for such a
// call).
// Outcomes (hip-fixture-verdict.h): PASS only on compared values with no difference; FAIL on a compared difference (kept also when other
// operands are missing, which a NOTE line lists); INVALID when an operand is missing (a call not taken, a buffer not allocated, no
// device or no hook) and nothing compared differs - never a PASS, never a skip. Exit 0 = every check PASS, 1 = a FAIL, 3 = INVALID
// without a FAIL.
//   hip-wmma-facts ABS_BACKEND_DIR [--part guards|f1|f2|halves]   (one --part at most; else every part). Each part prints its counts;
//   the last line has the totals.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "hip-fixture-verdict.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

typedef const char * (*wmma_facts_fn)(ggml_backend_t, int path, const ggml_tensor * a, const ggml_tensor * b, const ggml_tensor * c,
        ggml_tensor * d);
typedef const char * (*device_arch_fn)(ggml_backend_t, char * arch, size_t n, int * warp_size);

static wmma_facts_fn g_facts = nullptr;
static int g_pass = 0;
static int g_fail = 0;
static int g_invalid = 0;

static void emit(const fixture_verdict & v) {
    for (const std::string & l : v.lines) {
        printf("%s\n", l.c_str());
    }
    (v.outcome == FIXTURE_PASS ? g_pass : v.outcome == FIXTURE_FAIL ? g_fail : g_invalid)++;
}

static constexpr int F32 = 0, F16 = 1; // WMMA_FACTS_F32 / _F16
static const char * pname(int path) { return path == F32 ? "f32" : "f16"; }

// n tiles of 256 values each: a (row m at 16 m), b (column n at 16 n), c (row m at 16 m; f32 bits, or f16 bits in the low half)
struct tiles {
    int n = 0;
    std::vector<uint16_t> a, b;
    std::vector<uint32_t> c;
};

struct result {
    const char * why = nullptr;  // why the call was not taken (nullptr: taken)
    bool hook_refused = false;   // the hook refused it (else: no buffer)
    std::vector<uint32_t> d;
    uint32_t sentinel = 0;
};

static uint16_t f2h(float x) { return ggml_fp32_to_fp16(x); }
static uint32_t f2u(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }

static tiles normal_tiles(int path, int n, std::mt19937 & rng) {
    std::uniform_real_distribution<float> ab(-2.0f, 2.0f), cd(-4.0f, 4.0f);
    tiles x;
    x.n = n;
    x.a.resize((size_t) n * 256);
    x.b.resize((size_t) n * 256);
    x.c.resize((size_t) n * 256);
    for (auto & v : x.a) v = f2h(ab(rng));
    for (auto & v : x.b) v = f2h(ab(rng));
    for (auto & v : x.c) v = path == F32 ? f2u(cd(rng)) : f2h(cd(rng));
    return x;
}

// one call of the hook; d filled before with a sentinel of its own (a NaN pattern with the call number), so two calls agree on a value
// only where both wrote it
static int g_calls = 0;
static result run(ggml_backend_t be, int path, const tiles & x) {
    result res;
    res.sentinel = 0x7fa00000u + (uint32_t) (++g_calls);
    ggml_init_params ip = { ggml_tensor_overhead() * 8, nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * a = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, 16, 16, x.n);
    ggml_tensor * b = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, 16, 16, x.n);
    ggml_tensor * c = ggml_new_tensor_3d(ctx, path == F32 ? GGML_TYPE_F32 : GGML_TYPE_F16, 16, 16, x.n);
    ggml_tensor * d = ggml_new_tensor_3d(ctx, path == F32 ? GGML_TYPE_F32 : GGML_TYPE_I32, 16, 16, x.n);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
    if (!buf) {
        ggml_free(ctx);
        res.why = "allocation failed";
        return res;
    }
    ggml_backend_tensor_set(a, x.a.data(), 0, ggml_nbytes(a));
    ggml_backend_tensor_set(b, x.b.data(), 0, ggml_nbytes(b));
    if (path == F32) {
        ggml_backend_tensor_set(c, x.c.data(), 0, ggml_nbytes(c));
    } else {
        std::vector<uint16_t> c16(x.c.size());
        for (size_t i = 0; i < c16.size(); ++i) c16[i] = (uint16_t) x.c[i];
        ggml_backend_tensor_set(c, c16.data(), 0, ggml_nbytes(c));
    }
    std::vector<uint32_t> init((size_t) x.n * 256, res.sentinel);
    ggml_backend_tensor_set(d, init.data(), 0, ggml_nbytes(d));
    res.why = g_facts(be, path, a, b, c, d);
    res.hook_refused = res.why != nullptr;
    ggml_backend_synchronize(be);
    res.d.resize(init.size());
    ggml_backend_tensor_get(d, res.d.data(), 0, ggml_nbytes(d));
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return res;
}

// the calls of a part: the hook must take each one (these are supported inputs); a refusal FAILs this check, a missing buffer makes it
// INVALID
static void calls_check(const std::string & what, const std::vector<const result *> & calls) {
    std::string refused, missing;
    for (size_t k = 0; k < calls.size(); ++k) {
        if (calls[k]->why == nullptr) continue;
        std::string & to = calls[k]->hook_refused ? refused : missing;
        to += (to.empty() ? "" : "; ") + std::string("call ") + std::to_string(k + 1) + ": " + calls[k]->why;
    }
    const std::string w = what + ": the hook took every call (" + std::to_string(calls.size()) + " calls)";
    if (!refused.empty()) {
        emit(fixture_flag(w, false, "refused, no WMMA comparison for these calls: " + refused + (missing.empty() ? "" : "; not allocated: " + missing)));
    } else if (!missing.empty()) {
        emit(fixture_missing(w, "not allocated: " + missing));
    } else {
        emit(fixture_flag(w, true, ""));
    }
}

static std::string missing_of(const char * name, const result & r) {
    return std::string(name) + " " + (r.hook_refused ? "refused: " : "not allocated: ") + r.why;
}

static void part_guards(ggml_backend_t be) {
    struct gcase {
        const char * name;
        const char * reason;
        int path;
        ggml_type at, ct, dt;
        int64_t ne1_b, n_d;
        bool d_is_c;
    };
    const ggml_type H = GGML_TYPE_F16, S = GGML_TYPE_F32;
    const std::vector<gcase> cases = {
        { "path -1",            "unknown path",                  -1,  H, S, S, 16, 4, false },
        { "path 2",             "unknown path",                  2,   H, S, S, 16, 4, false },
        { "a F32",              "another type, shape or buffer", F32, S, S, S, 16, 4, false },
        { "f16 path with d F32", "another type, shape or buffer", F16, H, H, S, 16, 4, false },
        { "b with 8 columns",   "another type, shape or buffer", F32, H, S, S, 8,  4, false },
        { "d of 3 tiles",       "another type, shape or buffer", F32, H, S, S, 16, 3, false },
        { "d is c",             "overlaps",                      F32, H, S, S, 16, 4, true },
    };
    for (const gcase & g : cases) {
        ggml_init_params ip = { ggml_tensor_overhead() * 8, nullptr, true };
        ggml_context * ctx = ggml_init(ip);
        ggml_tensor * a = ggml_new_tensor_3d(ctx, g.at, 16, 16, 4);
        ggml_tensor * b = ggml_new_tensor_3d(ctx, H, 16, g.ne1_b, 4);
        ggml_tensor * c = ggml_new_tensor_3d(ctx, g.ct, 16, 16, 4);
        ggml_tensor * d = g.d_is_c ? c : ggml_new_tensor_3d(ctx, g.dt, 16, 16, g.n_d);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
        char w[160];
        snprintf(w, sizeof(w), "guard %s refused, d unchanged", g.name);
        if (!buf) {
            emit(fixture_missing(w, "not allocated"));
            ggml_free(ctx);
            continue;
        }
        std::vector<uint8_t> pat(ggml_nbytes(d));
        for (size_t i = 0; i < pat.size(); ++i) pat[i] = (uint8_t) (0x5a + 7 * i);
        ggml_backend_tensor_set(d, pat.data(), 0, pat.size());
        const char * why = g_facts(be, g.path, a, b, c, d);
        ggml_backend_synchronize(be);
        std::vector<uint8_t> after(pat.size());
        ggml_backend_tensor_get(d, after.data(), 0, after.size());
        emit(fixture_flag(w, why != nullptr && strstr(why, g.reason) != nullptr && after == pat, why ? why : "taken"));
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    }
}

// the families of f2: each changes tile t around its target (i, j) = (t % 16, (t / 16) % 16)
enum fam { ROWS_BITS, COLS_BITS, C_BITS, ALL_BITS, ROWS_MAX, COLS_MAX, ZEROS, N_FAM };
static const char * fam_name[N_FAM] = {
    "other rows of A random bits", "other columns of B random bits", "C outside (i, j) random bits", "all three random bits",
    "other rows of A +-65504", "other columns of B +-65504", "signed zeros in all three",
};
// which values of D depend only on unchanged inputs: 0 row i, 1 column j, 2 (i, j)
static const int fam_keep[N_FAM] = { 0, 1, 2, 2, 0, 1, 2 };

static tiles variant(const tiles & base, int path, fam f, std::mt19937 & rng) {
    tiles x = base;
    for (int t = 0; t < x.n; ++t) {
        const int i = t % 16, j = (t / 16) % 16;
        uint16_t * a = x.a.data() + (size_t) t * 256;
        uint16_t * b = x.b.data() + (size_t) t * 256;
        uint32_t * c = x.c.data() + (size_t) t * 256;
        const bool rows = f == ROWS_BITS || f == ALL_BITS || f == ROWS_MAX || f == ZEROS;
        const bool cols = f == COLS_BITS || f == ALL_BITS || f == COLS_MAX || f == ZEROS;
        const bool cs   = f == C_BITS || f == ALL_BITS || f == ZEROS;
        const auto val16 = [&]() -> uint16_t {
            const uint16_t s = (uint16_t) ((rng() & 1u) << 15);
            return f == ROWS_MAX || f == COLS_MAX ? (uint16_t) (s | 0x7bff) : f == ZEROS ? s : (uint16_t) rng();
        };
        for (int m = 0; m < 16; ++m) {
            for (int k = 0; k < 16; ++k) {
                if (rows && m != i) a[16 * m + k] = val16();
                if (cols && m != j) b[16 * m + k] = val16();
            }
        }
        if (cs) {
            for (int e = 0; e < 256; ++e) {
                if (e == 16 * i + j) continue;
                if (f == ZEROS) c[e] = path == F32 ? (rng() & 1u) << 31 : (rng() & 1u) << 15;
                else c[e] = path == F32 ? (uint32_t) rng() : (uint32_t) (uint16_t) rng();
            }
        }
    }
    return x;
}

static void part_f2(ggml_backend_t be) {
    for (const int path : { F32, F16 }) {
        std::mt19937 rng(path == F32 ? 71 : 72);
        const int n = 2048;
        const tiles base = normal_tiles(path, n, rng);
        const result rb = run(be, path, base);
        std::vector<result> rv;
        for (int f = 0; f < N_FAM; ++f) {
            rv.push_back(run(be, path, variant(base, path, (fam) f, rng)));
        }
        std::vector<const result *> calls = { &rb };
        for (const result & r : rv) calls.push_back(&r);
        calls_check(std::string("f2 ") + pname(path) + " calls", calls);
        for (int f = 0; f < N_FAM; ++f) {
            char w[200];
            snprintf(w, sizeof(w), "f2 %s %s: %s keeps its bits, other values change", pname(path), fam_name[f],
                     fam_keep[f] == 0 ? "row i of D" : fam_keep[f] == 1 ? "column j of D" : "D[i][j]");
            if (rb.why || rv[f].why) {
                std::vector<std::string> missing;
                if (rb.why) missing.push_back(missing_of("base", rb));
                if (rv[f].why) missing.push_back(missing_of("variant", rv[f]));
                emit(fixture_compare(w, 0, 0, missing, ""));
                continue;
            }
            size_t n_keep = 0, keep_diff = 0, other_diff = 0, keep_unwritten = 0;
            for (int t = 0; t < n; ++t) {
                const int i = t % 16, j = (t / 16) % 16;
                for (int m = 0; m < 16; ++m) {
                    for (int c = 0; c < 16; ++c) {
                        const size_t e = (size_t) t * 256 + 16 * m + c;
                        const bool keep = fam_keep[f] == 0 ? m == i : fam_keep[f] == 1 ? c == j : (m == i && c == j);
                        const bool diff = rb.d[e] != rv[f].d[e];
                        const bool written = rb.d[e] != rb.sentinel && rv[f].d[e] != rv[f].sentinel;
                        n_keep += keep && written;
                        keep_unwritten += keep && !written;
                        keep_diff += keep && diff && written;
                        other_diff += !keep && diff && written;
                    }
                }
            }
            char d[160];
            snprintf(d, sizeof(d), "%zu of %zu kept values differ, %zu other written values changed", keep_diff, n_keep, other_diff);
            std::vector<std::string> missing;
            if (keep_unwritten > 0) missing.push_back(std::to_string(keep_unwritten) + " kept values not written by both calls");
            if (keep_diff == 0 && other_diff == 0) {
                // the control did not show the change: the comparison is no evidence
                missing.push_back(std::string("the change reached no value that both calls wrote (") + d + ")");
            }
            emit(fixture_compare(w, n_keep, keep_diff, missing, d));
        }
    }
}

// the f1 tiles: 4 x 2048 tiles (normal; other rows of A random bits; C random bits; other rows of A +-65504)
static tiles f1_tiles(int path, std::mt19937 & rng) {
    const tiles base = normal_tiles(path, 2048, rng);
    tiles x = base;
    for (const fam f : { ROWS_BITS, C_BITS, ROWS_MAX }) {
        const tiles v = variant(base, path, f, rng);
        x.a.insert(x.a.end(), v.a.begin(), v.a.end());
        x.b.insert(x.b.end(), v.b.begin(), v.b.end());
        x.c.insert(x.c.end(), v.c.begin(), v.c.end());
        x.n += v.n;
    }
    return x;
}

static void part_f1(ggml_backend_t be) {
    for (const int path : { F32, F16 }) {
        std::mt19937 rng(path == F32 ? 61 : 62);
        const tiles x = f1_tiles(path, rng);
        const int n = x.n;
        // tile t at position (t + s) % n: s = 1, 2, 3 put each tile into the other three wave slots of a block (block (32, 4), slot =
        // position % 4), s = n / 2 into another block with the same slot
        const int moves[4] = { 1, 2, 3, n / 2 };
        const result r1 = run(be, path, x);
        const result r2 = run(be, path, x);
        std::vector<result> rm;
        for (const int s : moves) {
            tiles y = x;
            for (int t = 0; t < n; ++t) {
                const size_t u = (size_t) ((t + s) % n) * 256;
                std::copy_n(x.a.begin() + (size_t) t * 256, 256, y.a.begin() + u);
                std::copy_n(x.b.begin() + (size_t) t * 256, 256, y.b.begin() + u);
                std::copy_n(x.c.begin() + (size_t) t * 256, 256, y.c.begin() + u);
            }
            rm.push_back(run(be, path, y));
        }
        std::vector<const result *> calls = { &r1, &r2 };
        for (const result & r : rm) calls.push_back(&r);
        calls_check(std::string("f1 ") + pname(path) + " calls", calls);
        char w[200];
        // repeat: compares r1 and r2 only
        {
            std::vector<std::string> missing;
            if (r1.why) missing.push_back(missing_of("call 1", r1));
            if (r2.why) missing.push_back(missing_of("call 2", r2));
            size_t n_cmp = 0, d12 = 0, unwritten = 0;
            if (missing.empty()) {
                for (size_t e = 0; e < r1.d.size(); ++e) {
                    if (r1.d[e] == r1.sentinel || r2.d[e] == r2.sentinel) {
                        ++unwritten;
                        continue;
                    }
                    ++n_cmp;
                    d12 += r1.d[e] != r2.d[e];
                }
                if (unwritten > 0) missing.push_back(std::to_string(unwritten) + " values not written by both calls");
            }
            snprintf(w, sizeof(w), "f1 %s repeat: a second call gives the same bits in every value (%d tiles)", pname(path), n);
            emit(fixture_compare(w, n_cmp, d12, missing, std::to_string(d12) + " of " + std::to_string(n_cmp) + " values differ"));
        }
        // moved: r1 against each moved call that was taken; a missing one is listed, a compared difference stays a FAIL
        {
            std::vector<std::string> missing;
            std::string d;
            size_t n_cmp = 0, dm_all = 0;
            if (r1.why) missing.push_back(missing_of("call 1", r1));
            for (size_t k = 0; k < rm.size(); ++k) {
                if (rm[k].why) {
                    missing.push_back(missing_of(("move " + std::to_string(moves[k])).c_str(), rm[k]));
                } else if (!r1.why) {
                    size_t dm = 0, unwritten = 0;
                    for (int t = 0; t < n; ++t) {
                        const size_t u = (size_t) ((t + moves[k]) % n) * 256;
                        for (int e = 0; e < 256; ++e) {
                            const uint32_t x1 = r1.d[(size_t) t * 256 + e], xm = rm[k].d[u + e];
                            if (x1 == r1.sentinel || xm == rm[k].sentinel) {
                                ++unwritten;
                                continue;
                            }
                            ++n_cmp;
                            dm += x1 != xm;
                        }
                    }
                    if (unwritten > 0) missing.push_back("move " + std::to_string(moves[k]) + ": " + std::to_string(unwritten) + " values not written by both calls");
                    dm_all += dm;
                    d += (d.empty() ? "" : "; ") + std::string("move ") + std::to_string(moves[k]) + ": " + std::to_string(dm) + " values differ";
                }
            }
            snprintf(w, sizeof(w), "f1 %s moved: the tiles moved by 1, 2, 3 places (every wave slot of a block) and by %d places (another "
                     "block, the same slot) give the same bits per tile (%d tiles)", pname(path), n / 2, n);
            emit(fixture_compare(w, n_cmp, dm_all, missing, d));
        }
    }
}

static void part_halves(ggml_backend_t be) {
    std::mt19937 rng(81);
    const tiles x = f1_tiles(F16, rng);
    const result r = run(be, F16, x);
    calls_check("halves f16 calls", { &r });
    char w[160];
    snprintf(w, sizeof(w), "halves f16: the low and the high half of every value agree (%d tiles)", x.n);
    if (r.why) {
        emit(fixture_compare(w, 0, 0, { missing_of("call 1", r) }, ""));
        return;
    }
    size_t bad = 0, n_cmp = 0, unwritten = 0;
    for (const uint32_t v : r.d) {
        if (v == r.sentinel) {
            ++unwritten;
            continue;
        }
        ++n_cmp;
        bad += (v & 0xffffu) != (v >> 16);
    }
    std::vector<std::string> missing;
    if (unwritten > 0) missing.push_back(std::to_string(unwritten) + " values not written");
    emit(fixture_compare(w, n_cmp, bad, missing, std::to_string(bad) + " of " + std::to_string(n_cmp) + " values differ"));
}

int main(int argc, char ** argv) {
    setvbuf(stdout, nullptr, _IOLBF, 0);
    // BACKEND_DIR is an absolute path (checked as text before anything is loaded): an empty or option-like argument is refused
    if (argc < 2 || argv[1][0] != '/') {
        fprintf(stderr, "usage: hip-wmma-facts ABS_BACKEND_DIR [--part guards|f1|f2|halves]\n");
        return 2;
    }
    const std::vector<std::pair<std::string, void (*)(ggml_backend_t)>> parts = {
        { "guards", part_guards }, { "f1", part_f1 }, { "f2", part_f2 }, { "halves", part_halves },
    };
    std::string part;
    for (int i = 2; i < argc; ++i) {
        if (std::strcmp(argv[i], "--part") == 0 && i + 1 < argc && part.empty()) {
            part = argv[++i];
            if (std::none_of(parts.begin(), parts.end(), [&](const auto & x) { return x.first == part; })) {
                fprintf(stderr, "unknown part %s\n", part.c_str());
                return 2;
            }
        } else {
            fprintf(stderr, "unknown or repeated argument %s\n", argv[i]);
            return 2;
        }
    }
    ggml_backend_load_all_from_path(argv[1]);
    ggml_backend_dev_t dev = nullptr;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t d = ggml_backend_dev_get(i);
        const auto type = ggml_backend_dev_type(d);
        if (type == GGML_BACKEND_DEVICE_TYPE_GPU || type == GGML_BACKEND_DEVICE_TYPE_IGPU) {
            dev = d;
            break;
        }
    }
    if (!dev) {
        printf("INVALID: no GPU device\n");
        return 3;
    }
    g_facts = (wmma_facts_fn) ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(dev), "ggml_backend_wmma_facts");
    if (!g_facts) {
        printf("INVALID: the backend of %s has no ggml_backend_wmma_facts\n", ggml_backend_dev_name(dev));
        return 3;
    }
    ggml_backend_t be = ggml_backend_dev_init(dev, nullptr);
    if (!be) {
        printf("INVALID: cannot open %s\n", ggml_backend_dev_name(dev));
        return 3;
    }
    printf("device %s\n", ggml_backend_dev_description(dev));
    // the premise: the device of this backend is gfx1103 with wave size 32 (hipGetDeviceProperties through the backend), else INVALID
    {
        const device_arch_fn arch_of = (device_arch_fn) ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(dev), "ggml_backend_device_arch");
        char arch[64] = {};
        int warp = 0;
        const char * why = arch_of ? arch_of(be, arch, sizeof(arch), &warp) : "the backend has no ggml_backend_device_arch";
        const fixture_premise p = fixture_device_premise(why, arch, warp, "hipGetDeviceProperties of the backend's device");
        printf("%s\n", p.line.c_str());
        if (!p.ok) {
            ggml_backend_free(be);
            return 3;
        }
    }
    for (const auto & [name, fn] : parts) {
        if (part.empty() || part == name) {
            const int p0 = g_pass, f0 = g_fail, i0 = g_invalid;
            fn(be);
            printf("part %s: %d passed, %d failed, %d invalid\n", name.c_str(), g_pass - p0, g_fail - f0, g_invalid - i0);
        }
    }
    ggml_backend_free(be);
    const bool ok = g_fail == 0 && g_invalid == 0 && g_pass > 0;
    printf("hip-wmma-facts: %s (%d passed, %d failed, %d invalid)\n", ok ? "OK" : g_fail > 0 ? "FAIL" : "INVALID", g_pass, g_fail, g_invalid);
    return ok ? 0 : g_fail > 0 ? 1 : 3;
}
