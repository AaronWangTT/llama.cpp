// Fixture for qwen35moe.pfplanar (ggml/src/ggml-cuda/fattn-common.cuh, convert.cu).
// FLASH_ATTN_EXT with Q8_0 K/V in the shapes of the prompt attention of qwen35moe (head size 256, GQA 8): launch_fattn writes the F16 copies of K and V with the KV heads apart for the prefill kernels from pfvalu on.
// The fixture runs every case on ROCm0 with the entries on and counts the Q35MOE_PFPLANAR_HIT lines: one per op with 2 or more KV heads that a prefill kernel takes through the F16 copies (GQA 8, Q8_0 K/V, a row list, 9 or more tokens).
// None for the others: one KV head (both layouts are the same bytes, the copies are still compared), 5 to 8 tokens (qwen35moe.fa8q8 reads the Q8_0 rows), F16 K/V (no copy), GQA 4 (the kernels of qwen35 get the row copies) and no row list (the base kernel gets the row copies).
// After each op it reads both copies from the compute buffer, behind the output of the node where ggml_cuda_flash_attn_ext_get_f16_extra_data places them.
// Then it runs itself again with GGML_KPERF_OFF=qwen35moe.pfplanar (the row conversion), with qwen35moe.pfkeep off and with qwen35moe.pfqpre off (the planar copies under the pfqpre and the pfvalu kernel) and with GGML_KPERF_OFF=all (the stock kernels).
// Check 1: the planar copies hold, byte for byte, the values of the row conversion at their new places: head h of row r at (h*n_rows + r)*512 bytes of the copy, in the row copy at (r*n_heads + h)*512.
// Check 2: a pattern written before the op to the 128 bytes before each copy and behind the copy of K is still there, also behind the copy of V where the node has room for it.
// Check 3: the attention output is the same bit for bit in all five runs.
// Cases: 9 to 1024 tokens (batches of 9 to 63 tokens, last tiles with fewer queries), 1 to 4 KV heads, 1 and 2 sequences, lists of 4096 to 104960 rows with padding and shuffled cells.
// K/V with more cells than a list names: cell counts that are not a multiple of the 8 heads of a conversion block.
// Few tiles on a long list (blocks that split the list inside a tile), Q8_0 scales of every class (inf, NaN, subnormal, zero, the largest half), one op without a row list if the backend takes it.
// The reference runs write about 1.1 GB to TMPDIR (default /tmp), most of it the copies of the row conversion; the files are unlinked as soon as they are open.
//   q35moe-hip-pfplanar ABS_LIBDIR
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-kperf.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <unistd.h>
#include <vector>

constexpr int64_t HS = 256;

static void check(bool ok, const char * what) {
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", what); std::exit(1); }
}

static int g_planar = 0; // Q35MOE_PFPLANAR_HIT lines
static int g_unused = 0; // "is not used" lines (occupancy of a kernel not the one of the stock kernel)

static void log_callback(ggml_log_level level, const char * text, void *) {
    if (std::strstr(text, "_PFPLANAR_HIT")) {
        g_planar++;
        return;
    }
    g_unused += std::strstr(text, "is not used") != nullptr;
    if (level != GGML_LOG_LEVEL_DEBUG && level != GGML_LOG_LEVEL_INFO) {
        std::fputs(text, stderr);
    }
}

struct fa_case {
    int64_t   gqa;     // query heads per KV head
    int64_t   n_kv;    // length of the row list of a sequence
    int64_t   n_used;  // cells of the sequence, the rest of the list is padding
    int64_t   n_tok;
    int64_t   nh;      // KV heads
    int64_t   n_seq;
    ggml_type type;    // K and V
    int64_t   n_extra; // cells of K/V behind the cells of the lists
    bool      list;    // with a row list
    bool      special; // Q8_0 scales of every class in cells that no query sees
};

// the F16 copies exist and a prefill kernel from pfvalu on reads them: the copies are read back for the byte comparison
static bool with_copies(const fa_case & fc) {
    return fc.gqa == 8 && fc.type == GGML_TYPE_Q8_0 && fc.list && fc.n_tok > 8;
}

// the copies have the KV heads apart
static bool want_planar(const fa_case & fc) {
    return with_copies(fc) && fc.nh > 1;
}

static int64_t n_cells_of(const fa_case & fc) {
    return fc.n_kv*fc.n_seq + fc.n_extra;
}

// random K/V of a type: F16 values in [-1, 1], or Q8_0 blocks with a scale in [0.005, 0.02] and int8 values in [-128, 127].
// special: the blocks of the cells from n_seen on get scales of every class, no query sees those cells.
static void set_kv(ggml_tensor * t, std::mt19937 & gen, const fa_case & fc, const int64_t n_seen) {
    if (t->type == GGML_TYPE_F16) {
        std::uniform_real_distribution<float> dis(-1.0f, 1.0f);
        std::vector<ggml_fp16_t> h(ggml_nelements(t));
        for (ggml_fp16_t & x : h) {
            x = ggml_fp32_to_fp16(dis(gen));
        }
        ggml_backend_tensor_set(t, h.data(), 0, ggml_nbytes(t));
        return;
    }
    check(t->type == GGML_TYPE_Q8_0, "K/V type");
    static const uint16_t scales[] = { 0x7c00, 0xfc00, 0x7e00, 0xfe01, 0x0001, 0x8003, 0x03ff, 0x0000, 0x8000, 0x7bff, 0xfbff, 0x3c00 };
    std::uniform_real_distribution<float> dd(0.005f, 0.02f);
    std::uniform_int_distribution<int>    dq(-128, 127);
    std::vector<uint8_t> b(ggml_nbytes(t));
    const size_t cell_bytes = size_t(fc.nh)*(HS/32)*34;
    size_t n_special = 0;
    for (size_t o = 0; o < b.size(); o += 34) {
        ggml_fp16_t d = ggml_fp32_to_fp16(dd(gen));
        if (fc.special && int64_t(o/cell_bytes) >= n_seen) {
            d = scales[n_special++ % (sizeof(scales)/sizeof(scales[0]))];
        }
        std::memcpy(b.data() + o, &d, 2);
        for (int j = 0; j < 32; ++j) {
            b[o + 2 + j] = uint8_t(int8_t(dq(gen)));
        }
    }
    ggml_backend_tensor_set(t, b.data(), 0, b.size());
}

constexpr size_t  GUARD      = 128;  // bytes with a pattern before a copy and behind it
constexpr uint8_t GUARD_BYTE = 0xa5;

struct fa_result {
    bool                 supported = true;
    std::vector<float>   out;
    std::vector<uint8_t> kc;             // the F16 copy of K, empty without copies
    std::vector<uint8_t> vc;
    long                 guard_bad = -1; // guard bytes that the op changed
    bool                 v_end     = false; // the guard behind the copy of V was there
};

// a tensor that stands for n bytes of the device memory of the compute buffer of like
static ggml_tensor device_bytes(const ggml_tensor * like, const uintptr_t addr, const size_t n) {
    ggml_tensor probe = *like;
    probe.type     = GGML_TYPE_I8;
    probe.ne[0]    = int64_t(n);
    probe.ne[1]    = probe.ne[2] = probe.ne[3] = 1;
    probe.nb[0]    = 1;
    probe.nb[1]    = probe.nb[2] = probe.nb[3] = n;
    probe.view_src = nullptr;
    probe.data     = (void *) addr;
    return probe;
}

static void read_device(const ggml_tensor * like, const uintptr_t addr, std::vector<uint8_t> & dst) {
    const ggml_tensor probe = device_bytes(like, addr, dst.size());
    ggml_backend_tensor_get(&probe, dst.data(), 0, dst.size());
}

static void write_device(const ggml_tensor * like, const uintptr_t addr, const std::vector<uint8_t> & src) {
    ggml_tensor probe = device_bytes(like, addr, src.size());
    ggml_backend_tensor_set(&probe, src.data(), 0, src.size());
}

// the result of one case on a backend
static fa_result run_case(ggml_backend_t be, const fa_case & fc, const uint32_t seed, const bool copies) {
    const int64_t n_cells = n_cells_of(fc);
    ggml_context * ctx = ggml_init({ ggml_tensor_overhead()*16 + ggml_graph_overhead(), nullptr, true });
    ggml_tensor * k0 = ggml_new_tensor_3d(ctx, fc.type, HS, fc.nh, n_cells);
    ggml_tensor * v0 = ggml_new_tensor_3d(ctx, fc.type, HS, fc.nh, n_cells);
    ggml_tensor * q0 = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, HS, fc.nh*fc.gqa, fc.n_tok, fc.n_seq);
    // without a list the mask has one column per cell
    const int64_t n_cols = fc.list ? fc.n_kv : n_cells;
    ggml_tensor * m  = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, n_cols, fc.n_tok, 1, fc.n_seq);
    ggml_tensor * r  = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, fc.n_kv, fc.n_seq);
    ggml_tensor * k  = ggml_permute(ctx, k0, 0, 2, 1, 3);
    ggml_tensor * v  = ggml_permute(ctx, v0, 0, 2, 1, 3);
    ggml_tensor * q  = ggml_permute(ctx, q0, 0, 2, 1, 3);
    const float scale = 1.0f/sqrtf(float(HS));
    ggml_tensor * o  = fc.list ? ggml_flash_attn_ext_rows(ctx, q, k, v, m, r, scale, 0.0f, 0.0f) : ggml_flash_attn_ext(ctx, q, k, v, m, scale, 0.0f, 0.0f);
    ggml_prec_set_acc(o, GGML_PREC_F32);
    fa_result res;
    if (!ggml_backend_supports_op(be, o)) {
        res.supported = false;
        ggml_free(ctx);
        return res;
    }
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, o);
    ggml_gallocr_t ga = ggml_gallocr_new(ggml_backend_get_default_buffer_type(be));
    check(ggml_gallocr_alloc_graph(ga, gf), "alloc");

    // the places of ggml_cuda_flash_attn_ext_get_f16_extra_data with qwen35moe.pfoffset: each copy 128 bytes past a 256-byte boundary.
    // The guards are inside the node: the padding in front of each copy, and behind the copy of K the padding in front of the copy of V.
    // Behind the copy of V the node has 128 bytes only if the copy starts 128 bytes behind the end of the copy of K.
    const size_t n_copy = size_t(n_cells)*fc.nh*HS*sizeof(ggml_fp16_t);
    uintptr_t end = (uintptr_t) o->data + ggml_nbytes(o);
    end = GGML_PAD(end, 128);
    const uintptr_t kp = GGML_PAD(end, 256) + 128;
    end += 256 + n_copy;
    end = GGML_PAD(end, 128);
    const uintptr_t vp = GGML_PAD(end, 256) + 128;
    end += 256 + n_copy;
    res.v_end = copies && vp + n_copy + GUARD <= end;
    const uintptr_t guards[4] = { kp - GUARD, kp + n_copy, vp - GUARD, vp + n_copy };
    const int n_guards = res.v_end ? 4 : 3;
    if (copies) {
        check(guards[0] >= (uintptr_t) o->data + ggml_nbytes(o) && guards[1] + GUARD <= guards[2], "guard places");
        const std::vector<uint8_t> pattern(GUARD, GUARD_BYTE);
        for (int g = 0; g < n_guards; ++g) {
            write_device(o, guards[g], pattern);
        }
    }

    std::mt19937 gen(seed);
    {
        std::uniform_real_distribution<float> dis(-2.0f, 2.0f);
        std::vector<float> f(ggml_nelements(q0));
        for (float & x : f) {
            x = dis(gen);
        }
        ggml_backend_tensor_set(q0, f.data(), 0, ggml_nbytes(q0));
    }
    // special scales only behind the cells of the lists
    set_kv(k0, gen, fc, fc.n_kv*fc.n_seq);
    set_kv(v0, gen, fc, fc.n_kv*fc.n_seq);
    {
        const ggml_fp16_t zero = ggml_fp32_to_fp16(0.0f);
        std::vector<int32_t> rows(fc.n_kv*fc.n_seq, -1);
        std::vector<ggml_fp16_t> mask(n_cols*fc.n_tok*fc.n_seq, ggml_fp32_to_fp16(-INFINITY));
        for (int64_t s = 0; s < fc.n_seq; ++s) {
            // list entry i of the sequence is cell s*n_kv + perm[i]: the cells of the batch are the last n_tok cells in position order.
            // Without a list the columns are the cells in order.
            std::vector<int32_t> perm(fc.n_used);
            for (int64_t i = 0; i < fc.n_used; ++i) {
                perm[i] = int32_t(i);
            }
            if (fc.list) {
                std::shuffle(perm.begin(), perm.end(), gen);
            }
            for (int64_t i = 0; i < fc.n_used; ++i) {
                rows[s*fc.n_kv + i] = int32_t(s*fc.n_kv + perm[i]);
            }
            // token t sees the cells up to its own one
            for (int64_t t = 0; t < fc.n_tok; ++t) {
                ggml_fp16_t * mt = mask.data() + (s*fc.n_tok + t)*n_cols;
                const int32_t last = int32_t(fc.n_used - fc.n_tok + t);
                for (int64_t i = 0; i < fc.n_used; ++i) {
                    if (perm[i] <= last) {
                        mt[(fc.list ? 0 : s*fc.n_kv) + i] = zero;
                    }
                }
            }
        }
        if (fc.list) {
            ggml_backend_tensor_set(r, rows.data(), 0, ggml_nbytes(r));
        }
        ggml_backend_tensor_set(m, mask.data(), 0, ggml_nbytes(m));
    }
    check(ggml_backend_graph_compute(be, gf) == GGML_STATUS_SUCCESS, "compute");
    res.out.resize(ggml_nelements(o));
    ggml_backend_tensor_get(o, res.out.data(), 0, ggml_nbytes(o));
    if (copies) {
        res.kc.resize(n_copy);
        res.vc.resize(n_copy);
        read_device(o, kp, res.kc);
        read_device(o, vp, res.vc);
        res.guard_bad = 0;
        std::vector<uint8_t> g(GUARD);
        for (int i = 0; i < n_guards; ++i) {
            read_device(o, guards[i], g);
            for (const uint8_t x : g) {
                res.guard_bad += x != GUARD_BYTE;
            }
        }
    }
    ggml_gallocr_free(ga);
    ggml_free(ctx);
    return res;
}

static std::vector<fa_case> make_cases() {
    std::vector<fa_case> cases;
    const ggml_type Q8 = GGML_TYPE_Q8_0;
    // whole output tiles and last tiles with fewer queries, batches of 9 to 63 tokens
    for (int64_t n_tok : { 9, 13, 17, 40, 63, 64, 512, 1024 }) {
        cases.push_back({ 8, 4096, 4000, n_tok, 2, 1, Q8, 0, true, false });
    }
    // 1 to 4 KV heads, cell counts that are not a multiple of the heads of a conversion block, scales of every class
    for (int64_t nh : { 1, 2, 3, 4 }) {
        for (int64_t n_extra : { 1, 3, 6 }) {
            cases.push_back({ 8, 4096, 4001, nh == 3 ? 40 : 64, nh, 1, Q8, n_extra, true, true });
        }
    }
    // two sequences
    cases.push_back({ 8, 4096, 3999, 64, 2, 2, Q8, 0, true, false });
    cases.push_back({ 8, 4096, 3999, 40, 2, 2, Q8, 5, true, true });
    cases.push_back({ 8, 4096, 3999, 512, 1, 2, Q8, 0, true, false });
    // few tiles on a long list: the blocks split the list inside a tile
    for (int64_t n_tok : { 9, 24, 40, 56 }) {
        cases.push_back({ 8, 32768, 32700, n_tok, 1, 1, Q8, 0, true, false });
        cases.push_back({ 8, 32768, 32700, n_tok, 2, 1, Q8, 3, true, false });
    }
    // the depth of the long prompts
    cases.push_back({ 8, 104960, 104764, 512, 2, 1, Q8, 0, true, false });
    cases.push_back({ 8, 104960, 104764, 40, 2, 1, Q8, 7, true, false });
    // no planar copy: 5 to 8 tokens (fa8q8), F16 K/V, GQA 4, no row list
    for (int64_t n_tok : { 5, 8 }) {
        cases.push_back({ 8, 4096, 4000, n_tok, 2, 1, Q8, 0, true, false });
    }
    for (int64_t n_tok : { 13, 64, 512 }) {
        cases.push_back({ 8, 4096, 4000, n_tok, 2, 1, GGML_TYPE_F16, 0, true, false });
        cases.push_back({ 4, 4096, 4000, n_tok, 4, 1, Q8, 0, true, false });
        cases.push_back({ 4, 4096, 4000, n_tok, 2, 1, Q8, 0, true, false });
    }
    cases.push_back({ 8, 4096, 4096, 64, 2, 1, Q8, 0, false, false });
    return cases;
}

static uint64_t fnv(uint64_t h, const void * p, const size_t n) {
    for (size_t j = 0; j < n; ++j) {
        h = (h ^ ((const unsigned char *) p)[j])*0x100000001b3ull;
    }
    return h;
}

int main(int argc, char ** argv) {
    check(argc == 2 || (argc == 5 && std::strcmp(argv[2], "--ref") == 0), "usage: q35moe-hip-pfplanar ABS_LIBDIR");
    const bool ref        = argc == 5;
    const bool ref_all    = ref && std::strcmp(argv[3], "all") == 0;
    const bool ref_planar = ref && std::strcmp(argv[3], "planar") == 0; // only qwen35moe.pfplanar off: the row conversion, the copies go to the file
    setenv("GGML_KPERF_TRACE", "qwen35moe.pfplanar", 1);
    const bool on = ggml_kperf_on(GGML_KPERF_QWEN35MOE_PFPLANAR);
    check(ref ? on == !(ref_all || ref_planar) : on, ref ? "a reference run has the wrong entries off" : "qwen35moe.pfplanar is off (GGML_KPERF_OFF)");
    check(ref_all || (ggml_kperf_on(GGML_KPERF_QWEN35MOE_PFVALU) && ggml_kperf_on(GGML_KPERF_QWEN35MOE_PFOFFSET) && ggml_kperf_on(GGML_KPERF_QWEN35MOE_FA8Q8)),
        "qwen35moe.pfvalu, pfoffset or fa8q8 is off (GGML_KPERF_OFF)");
    check(ref || (ggml_kperf_on(GGML_KPERF_QWEN35MOE_PFQPRE) && ggml_kperf_on(GGML_KPERF_QWEN35MOE_PFKEEP)), "qwen35moe.pfqpre or pfkeep is off (GGML_KPERF_OFF)");

    ggml_log_set(log_callback, nullptr);
    ggml_backend_load_all_from_path(argv[1]);
    ggml_backend_t hip = ggml_backend_init_by_name("ROCm0", nullptr);
    check(hip != nullptr, "backend ROCm0");
    const std::vector<fa_case> cases = make_cases();

    if (ref) {
        // per case: the output, and in the run with only pfplanar off both copies; then the numbers of hits, of "not used" lines and of changed guard bytes
        FILE * f = std::fopen(argv[4], "wb");
        check(f != nullptr, "reference file");
        long guard_bad = 0;
        for (size_t i = 0; i < cases.size(); ++i) {
            const fa_result res = run_case(hip, cases[i], uint32_t(9000 + i), ref_planar && with_copies(cases[i]));
            check(std::fwrite(res.out.data(), sizeof(float), res.out.size(), f) == res.out.size(), "write");
            if (ref_planar && with_copies(cases[i])) {
                check(std::fwrite(res.kc.data(), 1, res.kc.size(), f) == res.kc.size(), "write");
                check(std::fwrite(res.vc.data(), 1, res.vc.size(), f) == res.vc.size(), "write");
                guard_bad += res.guard_bad;
            }
        }
        const int counts[3] = { g_planar, g_unused, int(std::min(guard_bad, 1000000L)) };
        check(std::fwrite(counts, sizeof(counts), 1, f) == 1, "write");
        check(std::fclose(f) == 0, "close");
        ggml_backend_free(hip);
        return 0;
    }

    // the reference runs first: their files are read case by case
    char exe[4096];
    const ssize_t n_exe = readlink("/proc/self/exe", exe, sizeof(exe) - 1);
    check(n_exe > 0, "own path");
    exe[n_exe] = '\0';
    const char * modes[4]    = { "planar", "keep", "qpre", "all" };
    const char * off_list[4] = { "qwen35moe.pfplanar", "qwen35moe.pfkeep", "qwen35moe.pfqpre", "all" };
    std::vector<FILE *> refs;
    const char * tmpdir = std::getenv("TMPDIR");
    for (int r = 0; r < 4; ++r) {
        std::string path = std::string(tmpdir && tmpdir[0] ? tmpdir : "/tmp") + "/q35moe-hip-pfplanar-XXXXXX";
        const int fd = mkstemp(path.data());
        check(fd >= 0, "temporary file");
        close(fd);
        setenv("GGML_KPERF_OFF", off_list[r], 1);
        const std::string cmd = std::string("'") + exe + "' '" + argv[1] + "' --ref " + modes[r] + " '" + path + "'";
        const int rc = std::system(cmd.c_str());
        FILE * f = std::fopen(path.c_str(), "rb");
        std::remove(path.c_str()); // the open file keeps the data, nothing stays behind when a check fails
        check(rc == 0, "reference run");
        check(f != nullptr, "reference file");
        refs.push_back(f);
    }

    long n_diff     = 0;
    long n_hit_bad  = 0;
    long n_copy_ops = 0;
    long n_v_end    = 0; // ops with the guard behind the copy of V
    long n_skipped  = 0;
    uint64_t hash      = 0xcbf29ce484222325ull;
    uint64_t hash_copy = 0xcbf29ce484222325ull;
    for (size_t i = 0; i < cases.size(); ++i) {
        const fa_case & fc = cases[i];
        const int p0 = g_planar;
        const fa_result got = run_case(hip, fc, uint32_t(9000 + i), with_copies(fc));
        const int hits = g_planar - p0;
        n_hit_bad += hits != (want_planar(fc) ? 1 : 0);

        long diff[4] = { 0, 0, 0, 0 };
        long copy_diff = -1; // bytes of the planar copies that are not the bytes of the row conversion at their place
        for (size_t r = 0; r < refs.size(); ++r) {
            std::vector<float> want(got.out.size());
            check(std::fread(want.data(), sizeof(float), want.size(), refs[r]) == want.size(), "read");
            for (size_t j = 0; j < want.size(); ++j) {
                diff[r] += std::memcmp(&want[j], &got.out[j], sizeof(float)) != 0;
            }
            if (r == 0 && with_copies(fc)) {
                const int64_t n_rows = n_cells_of(fc);
                const size_t  hb     = HS*sizeof(ggml_fp16_t); // bytes of a head
                copy_diff = 0;
                std::vector<uint8_t> rowc(got.kc.size());
                check(got.kc.size() == size_t(n_rows)*fc.nh*hb && got.vc.size() == got.kc.size(), "copy size");
                for (const std::vector<uint8_t> * pc : { &got.kc, &got.vc }) {
                    check(std::fread(rowc.data(), 1, rowc.size(), refs[r]) == rowc.size(), "read");
                    for (int64_t row = 0; row < n_rows; ++row) {
                        for (int64_t h = 0; h < fc.nh; ++h) {
                            const uint8_t * a = pc->data() + (h*n_rows + row)*hb;
                            const uint8_t * b = rowc.data() + (row*fc.nh + h)*hb;
                            if (std::memcmp(a, b, hb) != 0) {
                                for (size_t j = 0; j < hb; ++j) {
                                    copy_diff += a[j] != b[j];
                                }
                            }
                        }
                    }
                    hash_copy = fnv(hash_copy, pc->data(), pc->size());
                }
                n_copy_ops++;
            }
        }
        long n_nonfinite = 0;
        for (size_t j = 0; j < got.out.size(); ++j) {
            n_nonfinite += !std::isfinite(got.out[j]);
        }
        hash = fnv(hash, got.out.data(), got.out.size()*sizeof(float));
        std::printf("gqa %lld %-4s %s %6lld (%6lld cells used, %6lld cells), %4lld tokens, %lld KV heads, %lld sequences%s%s, pfplanar %d (expected %d): copies %ld bytes differ from the row conversion, %ld guard bytes changed; values that differ: %ld/%zu (pfplanar off), %ld (pfkeep off), %ld (pfqpre off), %ld (all off), %ld not finite\n",
            (long long) fc.gqa, ggml_type_name(fc.type), fc.list ? "list" : "no list", (long long) fc.n_kv, (long long) fc.n_used, (long long) n_cells_of(fc),
            (long long) fc.n_tok, (long long) fc.nh, (long long) fc.n_seq, fc.special ? ", special scales" : "", got.supported ? "" : ", not supported: skipped",
            hits, want_planar(fc) ? 1 : 0, copy_diff, got.guard_bad, diff[0], got.out.size(), diff[1], diff[2], diff[3], n_nonfinite);
        n_skipped += !got.supported;
        n_v_end   += got.v_end;
        n_diff += diff[0] + diff[1] + diff[2] + diff[3] + n_nonfinite + (copy_diff > 0 ? copy_diff : 0) + (got.guard_bad > 0 ? got.guard_bad : 0);
    }
    int ref_counts[4][3];
    for (size_t r = 0; r < refs.size(); ++r) {
        check(std::fread(ref_counts[r], sizeof(ref_counts[r]), 1, refs[r]) == 1, "read");
        check(std::fgetc(refs[r]) == EOF, "a reference file has more data than the cases");
        std::fclose(refs[r]);
    }

    int n_want = 0;
    for (const fa_case & fc : cases) {
        n_want += want_planar(fc) ? 1 : 0;
    }
    int n_copies = 0;
    for (const fa_case & fc : cases) {
        n_copies += with_copies(fc) ? 1 : 0;
    }
    std::printf("hash %016llx, copies hash %016llx (%ld ops, %ld with the guard behind V), pfplanar hits %d of %d ops (reference runs: pfplanar off %d, pfkeep off %d, pfqpre off %d, all off %d), not used lines %d (reference runs %d / %d / %d), guard bytes changed by the row conversion %d, cases skipped %ld\n",
        (unsigned long long) hash, (unsigned long long) hash_copy, n_copy_ops, n_v_end, g_planar, n_want, ref_counts[0][0], ref_counts[1][0], ref_counts[2][0], ref_counts[3][0],
        g_unused, ref_counts[0][1], ref_counts[1][1], ref_counts[2][1], ref_counts[0][2], n_skipped);
    check(n_hit_bad == 0, "an op did not take the planar copies as expected");
    check(n_copy_ops == n_copies && n_v_end > 0, "the copies were not compared for each op with copies, or no op had the guard behind the copy of V");
    check(ref_counts[0][0] == 0 && ref_counts[3][0] == 0, "a run with qwen35moe.pfplanar off took planar copies");
    check(ref_counts[1][0] == n_want && ref_counts[2][0] == n_want, "a run with pfkeep or pfqpre off did not take the planar copies for each op");
    check(g_unused == 0 && ref_counts[0][1] == 0 && ref_counts[1][1] == 0 && ref_counts[2][1] == 0, "a prefill kernel is not used (occupancy)");
    check(ref_counts[0][2] == 0, "the row conversion changed guard bytes: the fixture reads the wrong places");
    check(n_diff == 0, "pfplanar is not bit-exact");
    std::printf("PASS bit-exact qwen35moe.pfplanar, %zu cases\n", cases.size());
    ggml_backend_free(hip);
    return 0;
}
