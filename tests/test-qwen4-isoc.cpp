// test-qwen4-isoc: contract checks of Qwen4 with its MTP head on the GPU (a model run, not a ctest), covering
// X12 (--crit x12: the draft state of B by position before / after a checkpoint restore and its first consumer) and ISO-ROUTE-1
// (--crit route: p-min requests alone vs together vs permuted). Every target call, MTP mirror call and draft call holds one sequence.
//
//   test-qwen4-isoc -m MODEL --corpus FILE --shortlist FILE [--shortlist-n N] --groups LIST [--crit x12|route] [--step-digest]
//                   [--log FILE] [--rows FILE] [--pmin P] [--temps T,T] [--nmax N] [--ctx N] [--fv] [--batched]
//
// Groups: cut, frag, deep, ckpt (ckpt.depth: B restored, checkpoint, restore variants), cob, spec, a5, pmin. Each check compares the
// logits / h rows, tokens, drafts and the logical state of the target and draft contexts by position (isocrit_cmp.h).
// The HIP graph mode of each call (GMODE lines, information only): from GGML_DISPATCH_WITNESS=1 (exactly "1"; the cuda backend's mode
// per graph compute: D direct, K captured (instantiate or update, not told apart), R replay, ? a lost record), or from the old
// out-of-tree shim when it is preloaded. --crit needs one of them.
// Exit code: 0 PASS, 1 FAIL, 2 ERROR.
#include "common.h"
#include "llama.h"
#include "sampling.h"
#include "speculative.h"
#include "ggml.h"
#include "test-qwen4-isoc-cmp.h"

#include <dlfcn.h>
#include <execinfo.h>
#include <signal.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cinttypes>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <tuple>
#include <vector>

using rowset = std::map<std::string, std::vector<float>>;

struct check_t { std::string name, channel; bool ctl, equal, info; std::string detail; };
static std::vector<check_t> g_checks;
static FILE * g_log = nullptr, * g_rows = nullptr;
static int g_harness_err = 0, g_witness_bad = 0;
static auto g_t0 = std::chrono::steady_clock::now();
static double tnow() { return std::chrono::duration<double>(std::chrono::steady_clock::now() - g_t0).count(); }
static ggml_log_level g_last_level = GGML_LOG_LEVEL_INFO;
// GGML_DISPATCH_WITNESS=1: the mode of each cuda graph compute since the last take (wit_take), joined by ';'; the witness lines are
// counted, not copied to the log
static bool g_wit = false;
static std::string g_wit_modes;
static long g_wit_cuda = 0, g_wit_lost = 0, g_wit_other = 0;
static void wit_line(const char * text) {
    if (strncmp(text, "DISPATCH_WITNESS cuda ", 22) != 0) { g_wit_other++; return; }
    g_wit_cuda++;
    const bool lost = strncmp(text + 22, "lost ", 5) == 0;
    const char * m = strstr(text, " mode=");
    char c = '?';
    if (!lost && m) {
        m += 6;
        if (strncmp(m, "direct ", 7) == 0) c = 'D';
        else if (strncmp(m, "capture ", 8) == 0) c = 'K';
        else if (strncmp(m, "replay ", 7) == 0) c = 'R';
    }
    if (lost) g_wit_lost++;
    if (!g_wit_modes.empty()) g_wit_modes += ';';
    g_wit_modes += c;
    g_wit_modes += lost ? "[witness lost]" : (c == '?' ? "[witness mode unknown]" : "[witness]");
}
static std::string wit_take() { std::string r; r.swap(g_wit_modes); return r; }
static bool g_in_td = false;
static int g_td_warn = 0;
static void log_cb(ggml_log_level level, const char * text, void *) {
    if (g_wit && strncmp(text, "DISPATCH_WITNESS ", 17) == 0) { wit_line(text); return; }
    if (level != GGML_LOG_LEVEL_CONT) g_last_level = level;
    if (g_in_td && (level == GGML_LOG_LEVEL_WARN || level == GGML_LOG_LEVEL_ERROR)) g_td_warn++;
    if (g_last_level == GGML_LOG_LEVEL_DEBUG) return;
    if (g_log) fputs(text, g_log);
    if (level == GGML_LOG_LEVEL_ERROR) fputs(text, stderr);
}
static void log_cb_late(ggml_log_level level, const char * text, void *) {
    if (level != GGML_LOG_LEVEL_CONT) g_last_level = level;
    if (g_last_level == GGML_LOG_LEVEL_WARN || g_last_level == GGML_LOG_LEVEL_ERROR) fputs(text, stderr);
}
static void fatal_sig(int sig) {
    static const char m[] = "\nqwen4-iso8: fatal signal, backtrace (backtrace_symbols_fd):\n";
    if (write(2, m, sizeof(m) - 1) < 0) {}
    void * bt[64];
    const int n = backtrace(bt, 64);
    backtrace_symbols_fd(bt, n, 2);
    signal(sig, SIG_DFL);
    raise(sig);
}
#define OUT(...) do { printf(__VA_ARGS__); fflush(stdout); if (g_log) { fprintf(g_log, __VA_ARGS__); fflush(g_log); } } while (0)
static void harness_error(const std::string & what) { OUT("HARNESS-ERROR %s\n", what.c_str()); g_harness_err++; }

// ---------------------------------------------------------------------------------------------------------------- shim interface
struct shim_t {
    bool present = false, route = false;
    void (*set_seq)(int) = nullptr;
    void (*mark)(const char *) = nullptr;
    void (*variant_reset)() = nullptr;
    void (*counts16)(long *) = nullptr;
    const char * (*classes)() = nullptr;
    const char * (*report)() = nullptr;
    int (*w_count)() = nullptr;
    const char * (*w_get)(int) = nullptr;
    long (*unrouted)() = nullptr;
    const char * (*gm_take)() = nullptr;
    void (*rc_counts)(long *) = nullptr;
} g_sh;
static void shim_load() {
    auto * pres = (int (*)()) dlsym(RTLD_DEFAULT, "isoshim_present");
    if (!pres) return;
    if (pres() != 3) { fprintf(stderr, "qwen4-isoc needs isoshimC (isoshim_present() == 3)\n"); exit(2); }
    g_sh.present = true;
    g_sh.route = ((int (*)()) dlsym(RTLD_DEFAULT, "isoshim_mode_route"))() != 0;
    g_sh.set_seq = (void (*)(int)) dlsym(RTLD_DEFAULT, "isoshim_set_seq");
    g_sh.mark = (void (*)(const char *)) dlsym(RTLD_DEFAULT, "isoshim_mark");
    g_sh.variant_reset = (void (*)()) dlsym(RTLD_DEFAULT, "isoshim_variant_reset");
    g_sh.counts16 = (void (*)(long *)) dlsym(RTLD_DEFAULT, "isoshim_counts16");
    g_sh.classes = (const char * (*)()) dlsym(RTLD_DEFAULT, "isoshim_classes");
    g_sh.report = (const char * (*)()) dlsym(RTLD_DEFAULT, "isoshim_report");
    g_sh.w_count = (int (*)()) dlsym(RTLD_DEFAULT, "isoshim_witness_count");
    g_sh.w_get = (const char * (*)(int)) dlsym(RTLD_DEFAULT, "isoshim_witness_get");
    g_sh.unrouted = (long (*)()) dlsym(RTLD_DEFAULT, "isoshim_unrouted");
    g_sh.gm_take = (const char * (*)()) dlsym(RTLD_DEFAULT, "isoshim_gm_take");
    g_sh.rc_counts = (void (*)(long *)) dlsym(RTLD_DEFAULT, "isoshim_routecrit_counts");
}
static void SEQ(int s) { if (g_sh.set_seq) g_sh.set_seq(s); }
// isoc: the HIP graph modes of the ROCm calls since the last take, printed with what ran (x12: out.txt; route: the --log file)
static std::string g_variant = "-";
static long g_gm_lines = 0;
static void gm_note(const std::string & what);
// isoc --crit route: a mark in the shim log before a call
static void MK(const std::string & m);
static long SC(int i) { long c[16] = {}; if (g_sh.counts16) g_sh.counts16(c); return c[i]; }   // 0 tgt_attn, 1 dft_attn

// ---------------------------------------------------------------------------------------------------------------- environment
struct opts_t {
    std::string model, corpus, log_path, rows_path;
    std::string shortlist;
    int shortlist_n = 32768;
    int n_ctx = 65536, deep_a = 16384, nmax = 3;
    float pmin = 0.0f;
    std::vector<float> temps = { 0.6f, 1.0f };
    std::vector<int> slots = { 3, 4 };
    std::vector<std::string> groups;
    bool fv = false, batched = false, attr = false, step_digest = false;
    std::string only;
    std::string crit;   // "", "x12" or "route"
};
struct env_t {
    llama_model * model = nullptr;
    llama_context * ctx = nullptr, * ctx_dft = nullptr;
    const llama_vocab * vocab = nullptr;
    int n_vocab = 0, n_embd_h = 0;
    common_params params;
    std::vector<llama_token> corpus;
    opts_t o;
};
static env_t E;
static void gm_note(const std::string & what) {
    if (!g_sh.gm_take && !g_wit) return;
    const std::string m = g_sh.gm_take ? g_sh.gm_take() : wit_take();
    if (E.o.crit.empty()) return;
    g_gm_lines++;
    if (E.o.crit == "x12") OUT("GMODE %s %s %s\n", g_variant.c_str(), what.c_str(), m.empty() ? "-" : m.c_str());
    else if (g_log) { fprintf(g_log, "GMODE %s %s %s\n", g_variant.c_str(), what.c_str(), m.empty() ? "-" : m.c_str()); fflush(g_log); }
}
static void MK(const std::string & m) { if (E.o.crit == "route" && g_sh.mark) g_sh.mark(m.c_str()); }

static const size_t OFF_A = 0, OFF_B = 100000, OFF_S = 60000, OFF_X = 230000, OFF_Y = 160000;
static llama_token tok_at(size_t off, int pos) { return E.corpus[(off + size_t(pos)) % E.corpus.size()]; }

struct seqstate { std::vector<uint8_t> tgt, dft, spec; int n = 0; size_t off = 0; };
static std::vector<uint8_t> seq_save(llama_context * ctx, llama_seq_id s) {
    std::vector<uint8_t> buf(llama_state_seq_get_size_ext(ctx, s, LLAMA_STATE_SEQ_FLAGS_NONE));
    buf.resize(llama_state_seq_get_data_ext(ctx, buf.data(), buf.size(), s, LLAMA_STATE_SEQ_FLAGS_NONE));
    return buf;
}
static bool seq_load(llama_context * ctx, llama_seq_id s, const std::vector<uint8_t> & b) {
    return llama_state_seq_set_data_ext(ctx, b.data(), b.size(), s, LLAMA_STATE_SEQ_FLAGS_NONE) != 0;
}
static void mem_clear() {
    llama_memory_clear(llama_get_memory(E.ctx), true);
    if (E.ctx_dft) llama_memory_clear(llama_get_memory(E.ctx_dft), true);
}
static bool mem_rm(llama_seq_id s, int p0) {
    bool ok = llama_memory_seq_rm(llama_get_memory(E.ctx), s, p0, -1);
    if (E.ctx_dft) llama_memory_seq_rm(llama_get_memory(E.ctx_dft), s, p0, -1);
    return ok;
}
static common_speculative * g_spec = nullptr;
static bool load_state(llama_seq_id s, const seqstate & st) {
    if (!seq_load(E.ctx, s, st.tgt)) return false;
    if (E.ctx_dft && !st.dft.empty()) {
        if (!seq_load(E.ctx_dft, s, st.dft)) return false;
        if (g_spec) { common_speculative_reset(g_spec, s); common_speculative_set_state(g_spec, s, st.spec); }
    }
    return true;
}
static seqstate save_state(llama_seq_id s, int n, size_t off) {
    seqstate st;
    st.tgt = seq_save(E.ctx, s);
    if (E.ctx_dft && g_spec) { st.dft = seq_save(E.ctx_dft, s); common_speculative_get_state(g_spec, s, st.spec); }
    st.n = n; st.off = off;
    return st;
}

// ---------------------------------------------------------------------------------------------------------------- logical state digest
static uint64_t hmix(uint64_t h, const uint8_t * p, size_t n) {
    size_t i = 0;
    for (; i + 8 <= n; i += 8) { uint64_t w; memcpy(&w, p + i, 8); h ^= w; h *= 0x9E3779B97F4A7C15ull; h ^= h >> 29; }
    for (; i < n; ++i) { h ^= p[i]; h *= 0x100000001b3ull; }
    return h;
}
static void push_u64(std::vector<float> & v, uint64_t h) { uint32_t a = uint32_t(h), b = uint32_t(h >> 32); float x, y; memcpy(&x, &a, 4); memcpy(&y, &b, 4); v.push_back(x); v.push_back(y); }
static void push_i32(std::vector<float> & v, int32_t i) { float x; memcpy(&x, &i, 4); v.push_back(x); }

struct rd_t {
    const uint8_t * p; size_t n, o; bool ok = true;
    template <typename T> T get() { T v{}; if (o + sizeof(T) > n) { ok = false; return v; } memcpy(&v, p + o, sizeof(T)); o += sizeof(T); return v; }
    bool skip(size_t k) { if (o + k > n) { ok = false; return false; } o += k; return true; }
};
struct kvsec { bool ok = false; std::vector<int32_t> pos; std::vector<std::pair<size_t, size_t>> k, v; std::vector<int32_t> ktype; size_t end = 0; std::string why; };
// llama_kv_cache::state_write (one stream with cells): n_stream, per stream cell_count, metas (pos, n_seq_id, [ext 12 B], seq ids), then
// v_trans, n_layer, n_rot_k, n_rot_v, K layers (type, row size, rows), V layers when v_trans == 0 (all of them when v_all, else while
// bytes remain)
static kvsec parse_kv(rd_t r, int ext, bool v_all) {
    kvsec s;
    const uint32_t n_stream = r.get<uint32_t>();
    if (!r.ok || n_stream < 1 || n_stream > 64) { s.why = "n_stream"; return s; }
    bool seen = false;
    for (uint32_t st = 0; st < n_stream; ++st) {
        const uint32_t cc = r.get<uint32_t>();
        if (!r.ok || cc > (1u << 22)) { s.why = "cell_count"; return s; }
        if (cc == 0) continue;
        if (seen) { s.why = "several streams with cells"; return s; }
        seen = true;
        for (uint32_t i = 0; i < cc; ++i) {
            const int32_t pos = r.get<int32_t>();
            const uint32_t ns = r.get<uint32_t>();
            if (!r.ok || ns > 64) { s.why = "meta"; return s; }
            if (ext) r.skip(ext);
            r.skip(size_t(ns) * 4);
            s.pos.push_back(pos);
        }
        const uint32_t v_trans = r.get<uint32_t>(), n_layer = r.get<uint32_t>();
        r.get<uint32_t>(); r.get<uint32_t>();
        if (!r.ok || v_trans > 1 || n_layer == 0 || n_layer > 256) { s.why = "data header"; return s; }
        if (v_trans) { s.why = "v_trans unsupported"; return s; }
        for (uint32_t l = 0; l < n_layer; ++l) {
            const int32_t kt = r.get<int32_t>(); const uint64_t ks = r.get<uint64_t>();
            if (!r.ok || kt < 0 || kt >= GGML_TYPE_COUNT || ks == 0 || ks > (1u << 24)) { s.why = "k layer header"; return s; }
            s.k.emplace_back(r.o, size_t(ks)); s.ktype.push_back(kt);
            if (!r.skip(size_t(cc) * ks)) { s.why = "k rows"; return s; }
        }
        for (uint32_t l = 0; l < n_layer && (v_all || r.o < r.n); ++l) {
            const int32_t vt = r.get<int32_t>(); const uint64_t vs = r.get<uint64_t>();
            if (!r.ok || vt < 0 || vt >= GGML_TYPE_COUNT || vs == 0 || vs > (1u << 24)) { s.why = "v layer header"; return s; }
            s.v.emplace_back(r.o, size_t(vs));
            if (!r.skip(size_t(cc) * vs)) { s.why = "v rows"; return s; }
        }
    }
    s.end = r.o; s.ok = r.ok;
    return s;
}
// per position (sorted) hashes over every layer of `lay` (part of each row: bytes [b0, b1) of the row, b1 = 0: the whole row)
static std::vector<float> per_pos(const std::vector<uint8_t> & blob, const kvsec & s, const std::vector<std::pair<size_t, size_t>> & lay,
                                  const std::function<bool(int32_t)> & keep, size_t b0, size_t b1_from_end) {
    std::vector<size_t> idx(s.pos.size());
    for (size_t i = 0; i < idx.size(); ++i) idx[i] = i;
    std::stable_sort(idx.begin(), idx.end(), [&](size_t a, size_t b) { return s.pos[a] < s.pos[b]; });
    std::vector<float> out;
    for (size_t i : idx) {
        if (!keep(s.pos[i])) continue;
        uint64_t h = 0xcbf29ce484222325ull;
        for (const auto & [off, row] : lay) {
            const size_t e = row - b1_from_end;
            h = hmix(h, blob.data() + off + i * row + b0, e - b0);
        }
        push_i32(out, s.pos[i]);
        push_u64(out, h);
    }
    return out;
}
// isoc a9: the k-pool record values of every digest prefix (valid position of the sequence, first position, kpool), for XPOS / restore
struct xmeta_t { int32_t vpos = -1, pmin = -1; uint32_t kpool = 0; };
static std::map<std::string, xmeta_t> g_xmeta;
// the digest of the state of seq s in ctx: keys <who>|S.<tag>.<sec>
static void digest_at(llama_context * ctx, llama_seq_id s, const std::string & pre, const std::string & tag, rowset & out, bool with_io) {
    llama_synchronize(ctx);
    const std::vector<uint8_t> blob = seq_save(ctx, s);
    // llama_context::state_seq_get_data: io magic 0xaf143cd8 and the sequence id, then the memory sections
    uint32_t magic = 0;
    if (blob.size() >= 8) memcpy(&magic, blob.data(), 4);
    if (magic != 0xaf143cd8u) { harness_error("state digest " + tag + ": no io magic"); return; }
    rd_t r{ blob.data(), blob.size(), 8 };
    kvsec a = parse_kv(r, 12, true);
    if (!a.ok) a = parse_kv(r, 0, true);
    if (!a.ok) { std::vector<float> v; push_u64(v, hmix(0, blob.data(), blob.size())); out[pre + "rest"] = v; harness_error("state digest " + tag + ": attention section not parsed (" + a.why + ")"); return; }
    {   // duplicate positions would make "by position" ambiguous
        std::vector<int32_t> p = a.pos; std::sort(p.begin(), p.end());
        if (std::adjacent_find(p.begin(), p.end()) != p.end()) harness_error("state digest " + tag + ": duplicate positions");
    }
    const auto all = [](int32_t) { return true; };
    out[pre + "ak"] = per_pos(blob, a, a.k, all, 0, 0);
    out[pre + "av"] = per_pos(blob, a, a.v, all, 0, 0);
    // the k-pool record (magic "QKPP") starts the indexer section; the bytes between are the recurrent section
    const uint32_t MAGIC = 0x50504b51;
    size_t m = std::string::npos;
    kvsec ix;
    uint32_t kpool = 0, head = 0;
    std::map<int32_t, int32_t> valid;
    for (size_t o = a.end; o + 12 <= blob.size(); ++o) {
        uint32_t w; memcpy(&w, blob.data() + o, 4);
        if (w != MAGIC) continue;
        uint32_t ver, sz; memcpy(&ver, blob.data() + o + 4, 4); memcpy(&sz, blob.data() + o + 8, 4);
        if (ver != 1 || sz < 20 || o + 12 + sz > blob.size()) continue;
        rd_t ri{ blob.data(), blob.size(), o + 12 + sz };
        kvsec t = parse_kv(ri, 12, false);
        if (!t.ok || t.end != blob.size()) { t = parse_kv(ri, 0, false); if (!t.ok || t.end != blob.size()) continue; }
        m = o; ix = t;
        uint32_t hdr[5]; memcpy(hdr, blob.data() + o + 12, 20);
        kpool = hdr[0]; head = hdr[1];
        for (uint32_t i = 0; i < hdr[4] && 20 + (2 * i + 2) * 4 <= sz; ++i) {
            int32_t sq, vp; memcpy(&sq, blob.data() + o + 12 + 20 + 8 * i, 4); memcpy(&vp, blob.data() + o + 12 + 20 + 8 * i + 4, 4);
            valid[sq] = vp;
        }
        break;
    }
    if (m == std::string::npos) {
        std::vector<float> v; push_u64(v, hmix(0, blob.data() + a.end, blob.size() - a.end)); out[pre + "rest"] = v;
        return;
    }
    { std::vector<float> v; push_u64(v, hmix(0, blob.data() + a.end, m - a.end)); out[pre + "rc"] = v; }
    {   // the record without its sequence ids (the logical identity is the request, not the slot)
        uint32_t sz; memcpy(&sz, blob.data() + m + 8, 4);
        std::vector<uint8_t> rec(blob.begin() + m, blob.begin() + m + 12 + sz);
        uint32_t n; memcpy(&n, rec.data() + 12 + 16, 4);
        for (uint32_t i = 0; i < n && 12 + 20 + 8 * i + 4 <= rec.size(); ++i) memset(rec.data() + 12 + 20 + 8 * i, 0, 4);
        std::vector<float> v; push_u64(v, hmix(0, rec.data(), rec.size())); out[pre + "kp"] = v;
    }
    if (ix.k.empty() || kpool == 0) { harness_error("state digest " + tag + ": indexer section empty"); return; }
    const int32_t vpos = valid.count(s) ? valid[s] : -1;
    int32_t pmin = ix.pos.empty() ? 0 : *std::min_element(ix.pos.begin(), ix.pos.end());
    g_xmeta[pre] = xmeta_t{ vpos, ix.pos.empty() ? -1 : pmin, kpool };
    const size_t pooled = ggml_row_size((ggml_type) ix.ktype[0], head);
    const auto rep = [&](int32_t p) { return (p - pmin) % int32_t(kpool) == int32_t(kpool) - 1 && p < vpos; };
    const auto nrep = [&](int32_t p) { return !rep(p); };
    out[pre + "ik"] = per_pos(blob, ix, ix.k, all, 0, pooled);
    {
        std::vector<std::pair<size_t, size_t>> lay = ix.k;
        // pooled part = the last `pooled` bytes of every row
        std::vector<float> rv, ov;
        std::vector<size_t> idx(ix.pos.size());
        for (size_t i = 0; i < idx.size(); ++i) idx[i] = i;
        std::stable_sort(idx.begin(), idx.end(), [&](size_t x, size_t y) { return ix.pos[x] < ix.pos[y]; });
        for (size_t i : idx) {
            uint64_t h = 0xcbf29ce484222325ull;
            for (const auto & [off, row] : lay) h = hmix(h, blob.data() + off + i * row + (row - pooled), pooled);
            auto & dst = rep(ix.pos[i]) ? rv : ov;
            push_i32(dst, ix.pos[i]); push_u64(dst, h);
        }
        (void) nrep;
        out[pre + "ip"] = rv;
        if (with_io) out[pre + "io"] = ov;
    }
}
static void digest(llama_context * ctx, llama_seq_id s, const std::string & who, const std::string & tag, rowset & out) {
    digest_at(ctx, s, who + "|S." + tag + ".", tag, out, true);
}

// ---------------------------------------------------------------------------------------------------------------- runs
struct run_t {
    rowset rows;
    std::map<llama_seq_id, int> len;
    std::map<llama_seq_id, size_t> off;
    std::vector<std::string> wit;
    llama_seq_id B = 1;
    std::string who = "B";
    // witnesses of the speculative steps
    long n_draft_calls = 0, n_draft_noattn = 0, n_mirror_calls = 0, n_mirror_attn = 0, n_verify = 0;
    std::vector<std::vector<int>> dlen_tick;   // per tick: draft lengths of the stepping slots (pmin)
    std::map<std::string, std::string> trace;  // per request: draft length / kept per step
};
static uint64_t fnv(const std::vector<float> & v) { return hmix(0xcbf29ce484222325ull, (const uint8_t *) v.data(), v.size() * 4); }
static void dump_rows(const std::string & tag, const rowset & r) {
    if (!g_rows) return;
    for (const auto & [k, v] : r) fprintf(g_rows, "%s\t%s\t%016" PRIx64 "\n", tag.c_str(), k.c_str(), fnv(v));
    fflush(g_rows);
}

// h rows of the last target decode (device buffer), batch indices i0 .. i0 + n - 1
static bool h_rows(int i0, int n, std::vector<float> & out) {
    out.resize(size_t(n) * E.n_embd_h);
    if (!llama_get_embeddings_nextn_rows(E.ctx, i0, n, out.data())) {
        for (int i = 0; i < n; ++i) {
            const float * h = llama_get_embeddings_nextn_ith(E.ctx, i0 + i);
            if (!h) return false;
            memcpy(out.data() + size_t(i) * E.n_embd_h, h, size_t(E.n_embd_h) * 4);
        }
    }
    return true;
}
static void put_logits(run_t & R, const std::string & key, int idx) {
    const float * l = llama_get_logits_ith(E.ctx, idx);
    if (!l) { harness_error("no logits for " + key); return; }
    R.rows[key].assign(l, l + E.n_vocab);
}
static void put_h(run_t & R, const std::string & key, int idx) {
    std::vector<float> h;
    if (!h_rows(idx, 1, h)) { harness_error("no h_nextn row for " + key); return; }
    R.rows[key] = h;
}
static void put_toks(run_t & R, const std::string & key, const llama_tokens & t) { std::vector<float> v; for (auto x : t) push_i32(v, x); R.rows[key] = v; }

// the MTP mirror of a target batch (store-only draft graphs): witness = no draft attention op
static bool mirror(run_t & R, const common_batch & b, int seq, int p0 = -1) {
    if (!g_spec) return true;
    SEQ(seq);
    const long d0 = SC(1);
    MK("mirror seq=" + std::to_string(seq) + " n=" + std::to_string(b.size()));
    const bool ok = common_speculative_process(g_spec, b);
    gm_note("dft-mirror s" + std::to_string(seq) + (p0 >= 0 ? " p0=" + std::to_string(p0) + " n=" + std::to_string(b.size()) : ""));
    R.n_mirror_calls++;
    if (SC(1) != d0) R.n_mirror_attn++;
    if (!ok) harness_error("common_speculative_process failed");
    return ok;
}

// ---------------------------------------------------------------------------------------------------------------- old groups (iso7)
// one llama_process call of seq s (+ the mirror); B's rows: logits + h at pos % 16 == 15, the last position (last_out), every position
// (all_out); co_n tokens of co_s in front: co-batched (x-* only)
static bool call(run_t & R, llama_seq_id s, int n, bool all_out = false, bool last_out = true, int co_n = 0, llama_seq_id co_s = 0) {
    common_batch b(E.ctx);
    std::vector<std::pair<int32_t, std::string>> outs;
    for (int i = 0; i < co_n; ++i) { const int p = R.len[co_s] + i; b.add(tok_at(R.off[co_s], p), p, co_s, false); }
    const int p0 = R.len[s];
    for (int i = 0; i < n; ++i) {
        const int p = p0 + i;
        const bool o = s == R.B && (all_out || p % 16 == 15 || (last_out && i == n - 1));
        const int32_t idx = b.add(tok_at(R.off[s], p), p, s, o);
        if (o) outs.emplace_back(idx, std::to_string(p));
    }
    const int wc0 = g_sh.w_count ? g_sh.w_count() : 0;
    SEQ(co_n ? -1 : s);
    const int rc = llama_process(E.ctx, LLAMA_PROCESS_TYPE_DECODE, b.get());
    llama_synchronize(E.ctx);
    gm_note("tgt s" + std::to_string(s) + " p0=" + std::to_string(p0) + " n=" + std::to_string(n) + (co_n ? " co=" + std::to_string(co_n) : ""));
    if (g_sh.w_count) for (int i = wc0; i < g_sh.w_count(); ++i) R.wit.push_back(std::string("s") + std::to_string(s) + " " + g_sh.w_get(i));
    if (rc != 0) { harness_error("llama_process failed rc=" + std::to_string(rc) + " seq " + std::to_string(s) + " at " + std::to_string(p0)); return false; }
    for (const auto & [i, k] : outs) { put_logits(R, R.who + "|L.p" + k, i); put_h(R, R.who + "|H.p" + k, i); }
    if (!mirror(R, b, co_n ? -1 : s, co_n ? -1 : p0)) return false;
    for (int i = 0; i < co_n; ++i) R.len[co_s]++;
    R.len[s] += n;
    return true;
}
static bool pieces(run_t & R, llama_seq_id s, const std::vector<int> & cuts) {
    for (size_t i = 0; i < cuts.size(); ++i) if (!call(R, s, cuts[i], false, i + 1 == cuts.size())) return false;
    return true;
}
// verify: 4 tokens (all rows), keep k of them (the rest removed from both caches: partial accept), pending_h = row k-1
static bool verify(run_t & R, llama_seq_id s, int keep) {
    const int p0 = R.len[s];
    if (!call(R, s, 4, true)) return false;
    if (g_spec && keep < 4) {
        // pending_h = the h row of the last kept token, as accept(keep - 1) sets it after a real draft (no draft here: set directly)
        std::vector<float> h;
        if (!h_rows(keep - 1, 1, h)) { harness_error("verify: no h row"); return false; }
        std::vector<uint8_t> st(h.size() * 4); memcpy(st.data(), h.data(), st.size());
        common_speculative_set_state(g_spec, s, st);
    }
    if (keep < 4) {
        if (!mem_rm(s, p0 + keep)) { harness_error("seq_rm for partial accept failed"); return false; }
        R.len[s] = p0 + keep;
    }
    return true;
}
static bool decode(run_t & R, llama_seq_id s, int steps) { for (int i = 0; i < steps; ++i) if (!call(R, s, 1, true)) return false; return true; }
static bool restore(run_t & R, llama_seq_id s, const seqstate & st) {
    if (!load_state(s, st)) { harness_error("state restore failed seq " + std::to_string(s)); return false; }
    gm_note("restore s" + std::to_string(s) + " n=" + std::to_string(st.n));
    R.len[s] = st.n; R.off[s] = st.off;
    return true;
}
static bool erase(run_t & R, llama_seq_id s) { mem_rm(s, -1); R.len.erase(s); return true; }
static void fresh(run_t & R, llama_seq_id s, size_t off) { R.len[s] = 0; R.off[s] = off; if (g_spec) common_speculative_reset(g_spec, s); }

// ---------------------------------------------------------------------------------------------------------------- comparison
// a check: the UNION of the keys of a (reference) and b with the given prefix, compared bit for bit (isocrit_cmp.h ic_compare_rows): a
// key one side lacks (or holds empty) is missing / extra, a key no side holds with data is EMPTY (no evidence); keys that contain an
// `excl` substring are not compared (CHKKEYS-EXCL names them). Classes "S.*.io" / "S.*.kp" are information. One CHKKEYS line per class.
static void compare(const std::string & name, const std::string & channel, const rowset & a, const rowset & b, const std::string & who = "",
                    const std::vector<std::string> & excl = {}) {
    const bool info = channel.rfind("x-", 0) == 0;
    const bool ctl = channel == "ctl";
    const ic_rowcmp_t rc = ic_compare_rows(a, b, who, excl);
    long n_argmax = 0;
    double max_abs = 0.0;
    for (const auto & [k, x] : a) {   // L / H magnitude of the differences (information)
        if (!who.empty() && k.rfind(who + "|", 0) != 0) continue;
        const std::string c = ic_kclass(k);
        if (c != "L" && c != "H") continue;
        auto it = b.find(k);
        if (it == b.end() || it->second.size() != x.size() || x.empty() || memcmp(x.data(), it->second.data(), x.size() * 4) == 0) continue;
        const auto & y = it->second;
        for (size_t i = 0; i < x.size(); ++i) { const double d = std::fabs(double(x[i]) - double(y[i])); if (std::isfinite(d)) max_abs = std::max(max_abs, d); }
        if (c == "L" && std::max_element(x.begin(), x.end()) - x.begin() != std::max_element(y.begin(), y.end()) - y.begin()) n_argmax++;
    }
    if (rc.n_keys == 0) { harness_error(name + ": no keys to compare"); return; }
    bool equal = true;
    std::string det, infod;
    for (const auto & [c, e] : rc.cls) {
        // .io: pooled slots of non-representative rows (never read); .kp: the k-pool record (which pooled keys a restore may trust:
        // cache metadata that follows WHICH ubatch re-pooled, not the pooled values, which are compared in .ip)
        const bool cinfo = c.size() > 3 && (c.compare(c.size() - 3, 3, ".io") == 0 || c.compare(c.size() - 3, 3, ".kp") == 0);
        const bool bad = e.bad();
        if (!cinfo && bad) equal = false;
        char bf[320];
        if (bad) snprintf(bf, sizeof(bf), " %s %ld/%ld%s(first %s)", c.c_str(), e.n_diff + e.n_missing + e.n_extra, e.n_union, (e.n_missing || e.n_extra) ? " incl. missing / extra " : "", e.first.c_str());
        else snprintf(bf, sizeof(bf), " %s %ld", c.c_str(), e.n_union);
        (cinfo ? infod : det) += bf;
    }
    if (!equal && (rc.cls.count("L") || rc.cls.count("H"))) { char bf[96]; snprintf(bf, sizeof(bf), " | L/H max_abs %.3e, argmax changed %ld", max_abs, n_argmax); det += bf; }
    check_t ch{ name, channel, ctl, equal, info, (equal ? "EQUAL" : "DIFF") + det };
    OUT("%s %-64s %-14s %s\n", info ? "INFO " : "CHECK", name.c_str(), channel.c_str(), ch.detail.c_str());
    OUT("CHKTSV\t%s\t%s\t%s\t%s\n", info ? "INFO" : "CHECK", name.c_str(), channel.c_str(), equal ? "EQUAL" : "DIFF");
    for (const auto & [c, e] : rc.cls) {
        const bool cinfo = c.size() > 3 && (c.compare(c.size() - 3, 3, ".io") == 0 || c.compare(c.size() - 3, 3, ".kp") == 0);
        OUT("CHKKEYS\t%s\t%s\t%s\t%ld\t%ld\t%ld\t%ld\t%ld\t%ld\t%ld\t%d\n", name.c_str(), channel.c_str(), c.c_str(), e.n_union, e.n_ref, e.n_exp, e.n_diff, e.n_missing,
            e.n_extra, e.n_empty, int(cinfo));
    }
    if (!excl.empty()) {
        std::string ex;
        for (const auto & e : excl) ex += (ex.empty() ? "" : ",") + e;
        OUT("CHKKEYS-EXCL\t%s\t%s\t%ld\t%s\n", name.c_str(), channel.c_str(), rc.n_excluded, ex.c_str());
    }
    if (!infod.empty() && infod.find('/') != std::string::npos) OUT("      info-only (io: pooled slots of non-representative rows; kp: k-pool record):%s\n", infod.c_str());
    g_checks.push_back(ch);
}
static void witness_check(const std::string & name, bool ok, const std::string & detail, bool needs_shim = true) {
    if (needs_shim && !g_sh.present) { OUT("CHECK %-64s %-14s n/a (no shim: no dispatch counters)\n", name.c_str(), "witness"); return; }
    check_t c{ name, "witness", false, ok, false, (ok ? "OK " : "MISSING ") + detail };
    OUT("CHECK %-64s %-14s %s\n", name.c_str(), "witness", c.detail.c_str());
    OUT("CHKTSV\tCHECK\t%s\twitness\t%s\n", name.c_str(), ok ? "OK" : "MISSING");
    if (!ok) g_witness_bad++;
    g_checks.push_back(c);
}
static void sanity_layout(const std::string & name, const run_t & ref, const run_t & v) {
    if (!g_sh.present) return;
    auto own = [&](const run_t & r) { std::vector<std::string> o; for (auto & w : r.wit) if (w.rfind("s" + std::to_string(r.B) + " ", 0) == 0) o.push_back(w); return o; };
    const bool changed = own(ref) != own(v);
    check_t c{ name, "sanity", false, !changed, false, changed ? "layout witness changed" : "layout witness UNCHANGED" };
    OUT("CHECK %-64s %-14s %s\n", name.c_str(), "sanity", c.detail.c_str());
    OUT("CHKTSV\tCHECK\t%s\tsanity\t%s\n", name.c_str(), changed ? "OK" : "UNCHANGED");
    g_checks.push_back(c);
}

static bool want(const std::string & name) { return E.o.only.empty() || name.find(E.o.only) != std::string::npos; }
static bool run_variant(const std::string & tag, const std::function<bool(run_t &)> & fn, run_t & R) {
    if (g_sh.variant_reset) g_sh.variant_reset();
    if (g_sh.mark) g_sh.mark(("variant " + tag).c_str());
    gm_note("before-variant");
    g_variant = tag;
    mem_clear();
    if (g_spec) for (int s = 0; s < 4; ++s) common_speculative_reset(g_spec, s);
    const double t = tnow();
    const bool ok = fn(R);
    llama_synchronize(E.ctx);
    gm_note("end-of-variant");
    g_variant = "-";
    SEQ(-1);
    OUT("  variant %-52s %s %.1f s (%zu keys, %zu calls)\n", tag.c_str(), ok ? "ok" : "FAILED", tnow() - t, R.rows.size(), R.wit.size());
    if (!ok) harness_error("variant " + tag + " failed");
    dump_rows(tag, R.rows);
    return ok;
}

// ---------------------------------------------------------------------------------------------------------------- states
static seqstate S_B8, S_A8, S_A16, S_S3, S_S2;
static bool prefill(llama_seq_id s, size_t off, const std::vector<int> & at, std::map<int, seqstate> & out) {
    if (g_sh.variant_reset) g_sh.variant_reset();
    mem_clear();
    if (g_spec) common_speculative_reset(g_spec, s);
    SEQ(s);
    const double t = tnow();
    int pos = 0;
    for (int cut : at) {
        while (pos < cut) {
            const int n = std::min(1024, cut - pos);
            common_batch b(E.ctx);
            for (int i = 0; i < n; i++) b.add(tok_at(off, pos + i), pos + i, s, pos + i + 1 == cut);
            if (llama_process(E.ctx, LLAMA_PROCESS_TYPE_DECODE, b.get()) != 0) { harness_error("prefill failed"); return false; }
            if (g_spec) { llama_synchronize(E.ctx); if (!common_speculative_process(g_spec, b)) { harness_error("prefill catch-up failed"); return false; } }
            gm_note("prefill s" + std::to_string(s) + " p0=" + std::to_string(pos) + " n=" + std::to_string(n) + " (target + mirror)");
            pos += n;
        }
        out[cut] = save_state(s, cut, off);
    }
    OUT("prefill seq %d offset %zu to %d: %.1f s\n", s, off, at.back(), tnow() - t);
    mem_clear();
    SEQ(-1);
    return true;
}
// the state digests of B at the end of a variant (target and draft)
static void end_digest(run_t & R, llama_seq_id s) {
    digest(E.ctx, s, R.who, "tgt", R.rows);
    if (E.ctx_dft) digest(E.ctx_dft, s, R.who, "dft", R.rows);
    if (g_spec) { std::vector<uint8_t> st; common_speculative_get_state(g_spec, s, st); std::vector<float> v(st.size() / 4); memcpy(v.data(), st.data(), v.size() * 4); R.rows[R.who + "|P.end"] = v; }
}

// ---------------------------------------------------------------------------------------------------------------- cases (old groups)
static const llama_seq_id SA = 0, SB = 1, SX = 2, SY = 3;
using vfn = std::function<bool(run_t &)>;
struct vdef { std::string tag, channel; vfn fn; bool layout = false; };
static void run_case(const std::string & name, const std::string & what, const vfn & ref_fn0, const std::vector<vdef> & vs) {
    if (!want(name)) return;
    OUT("CASE %s (%s)\n", name.c_str(), what.c_str());
    auto wrap = [](const vfn & f) { return [f](run_t & R) { if (!f(R)) return false; end_digest(R, R.B); return true; }; };
    const vfn ref_fn = wrap(ref_fn0);
    run_t ref, ref2;
    if (!run_variant(name + ".ref", ref_fn, ref) || !run_variant(name + ".ref2", ref_fn, ref2)) return;
    compare(name + " ref~ref2", "ctl", ref.rows, ref2.rows);
    for (const auto & v : vs) {
        run_t r;
        if (!run_variant(name + "." + v.tag, wrap(v.fn), r)) continue;
        compare(name + " " + v.tag, v.channel, ref.rows, r.rows);
        if (v.layout) sanity_layout(name + " " + v.tag, ref, r);
    }
}

static const std::vector<int> D0_GRID = { 1024, 1024, 952 };

static void group_cut() {
    run_case("cut.d0", "B from 0, 3000 tokens on the d0 grid [1024][1024][952]",
        [](run_t & R) { fresh(R, SB, OFF_B); return pieces(R, SB, D0_GRID); },
        {
          { "grid-restore", "neutral-d0", [](run_t & R) { fresh(R, SB, OFF_B); if (!pieces(R, SB, { 1024 })) return false; seqstate c = save_state(SB, 1024, OFF_B); mem_clear(); if (!restore(R, SB, c)) return false; return pieces(R, SB, { 1024, 952 }); } },
          { "offgrid-1000x3", "x-d0-offgrid", [](run_t & R) { fresh(R, SB, OFF_B); return pieces(R, SB, { 1000, 1000, 1000 }); } },
          { "offgrid-750x4", "x-d0-offgrid", [](run_t & R) { fresh(R, SB, OFF_B); return pieces(R, SB, { 750, 750, 750, 750 }); } },
        });
    auto tailsteps = [](run_t & R) { return decode(R, SB, 2) && verify(R, SB, 4); };
    auto at8 = [tailsteps](std::vector<int> cuts) { return [cuts, tailsteps](run_t & R) { return restore(R, SB, S_B8) && pieces(R, SB, cuts) && tailsteps(R); }; };
    run_case("cut.depth", "B at 8192, append 1800 [1024][776], 2 decode, verify 4",
        at8({ 1024, 776 }),
        {
          { "900+900", "cut-depth", at8({ 900, 900 }) },
          { "776+1024", "cut-depth", at8({ 776, 1024 }) },
          { "800+1000", "cut-depth", at8({ 800, 1000 }) },
          { "8+1024+768", "x-cut-8", at8({ 8, 1024, 768 }) },
        });
}

static void group_frag() {
    run_case("frag.d0", "B from 0, d0 grid, compact vs non-rising / foreign-inside cells",
        [](run_t & R) { fresh(R, SB, OFF_B); return pieces(R, SB, D0_GRID); },
        {
          { "nonrise", "frag-d0", [](run_t & R) { if (!restore(R, SX, S_S3)) return false; fresh(R, SB, OFF_B); if (!pieces(R, SB, { 1024 })) return false; erase(R, SX); return pieces(R, SB, { 1024, 952 }); }, true },
          { "foreign-inside", "frag-d0", [](run_t & R) { if (!restore(R, SX, S_S2)) return false; fresh(R, SB, OFF_B); if (!pieces(R, SB, { 1024 })) return false;
                                                         if (!restore(R, SY, S_S2)) return false; if (!pieces(R, SB, { 1024 })) return false; erase(R, SX); return pieces(R, SB, { 952 }); }, true },
          { "foreign-below", "neutral-d0", [](run_t & R) { if (!restore(R, SX, S_S3)) return false; fresh(R, SB, OFF_B); return pieces(R, SB, D0_GRID); }, true },
        });
    auto tailsteps = [](run_t & R) { return pieces(R, SB, { 1024, 776 }) && decode(R, SB, 2) && verify(R, SB, 4); };
    run_case("frag.depth", "B at 8192, append 1800 + 2 decode + verify 4: compact vs non-rising / holes / foreign inside",
        [tailsteps](run_t & R) { return restore(R, SB, S_B8) && tailsteps(R); },
        {
          { "nonrise", "frag-depth", [tailsteps](run_t & R) { return restore(R, SX, S_S3) && restore(R, SB, S_B8) && erase(R, SX) && tailsteps(R); }, true },
          { "holes", "frag-depth", [tailsteps](run_t & R) { return restore(R, SX, S_S2) && restore(R, SY, S_S2) && erase(R, SX) && restore(R, SB, S_B8) && erase(R, SY) && tailsteps(R); }, true },
          { "foreign-inside", "frag-depth", [tailsteps](run_t & R) { return restore(R, SX, S_S2) && restore(R, SY, S_S2) && erase(R, SX) && restore(R, SB, S_B8) && tailsteps(R); }, true },
          { "foreign-below", "frag-depth", [tailsteps](run_t & R) { return restore(R, SX, S_S3) && restore(R, SB, S_B8) && tailsteps(R); }, true },
        });
}

static void group_deep() {
    const std::vector<int> cuts = { 1024, 1024, 1024, 1024, 1024, 880 };
    auto b_alone = [cuts](run_t & R) { fresh(R, SB, OFF_B); return pieces(R, SB, cuts) && decode(R, SB, 2) && verify(R, SB, 4); };
    run_case("deep", "B fresh from 0 (6000 tokens, d0 then depth) next to A at deep_a",
        b_alone,
        {
          { "a-idle", "deep", [cuts](run_t & R) { if (!restore(R, SA, S_A16)) return false; fresh(R, SB, OFF_B); return pieces(R, SB, cuts) && decode(R, SB, 2) && verify(R, SB, 4); }, true },
          { "a-busy", "deep", [cuts](run_t & R) {
                if (!restore(R, SA, S_A16)) return false;
                fresh(R, SB, OFF_B);
                int i = 0;
                for (int c : cuts) {
                    if (!call(R, SB, c, false, i + 1 == (int) cuts.size())) return false;
                    if (!((i++ % 2) ? decode(R, SA, 1) : verify(R, SA, 2))) return false;
                }
                for (int k = 0; k < 2; ++k) { if (!decode(R, SB, 1) || !verify(R, SA, 2)) return false; }
                return verify(R, SB, 4);
            }, true },
        });
}

// ---------------------------------------------------------------------------------------------------------------- X12 criterion (isoc)
// the logical state of B by position at point `pt`: the draft context always, the target too when tgt (keys B|S.x<pt>.<ctx>.<sec>)
// XPOS <variant> <point> <ctx> <sec> n=<positions> min= max= shape=dense|every<k>|irregular|empty vpos= pmin= kpool= (the judge binds
// the positions of every point to the case and the .ip rows to the valid position of the k-pool record)
static void xpos_print(const run_t & R, const std::string & pre, const std::string & pt, const std::string & ctx) {
    const xmeta_t m = g_xmeta.count(pre) ? g_xmeta[pre] : xmeta_t{};
    for (const char * sec : { "ak", "av", "ik", "ip" }) {
        auto it = R.rows.find(pre + sec);
        if (it == R.rows.end()) { OUT("XPOS %s %s %s %s n=0 min=-1 max=-1 shape=absent vpos=%d pmin=%d kpool=%u\n", g_variant.c_str(), pt.c_str(), ctx.c_str(), sec, m.vpos, m.pmin, m.kpool); continue; }
        const auto & v = it->second;
        std::vector<int32_t> p;
        for (size_t i = 0; i + 2 < v.size(); i += 3) { int32_t q; memcpy(&q, &v[i], 4); p.push_back(q); }
        std::string shape = p.empty() ? "empty" : "dense";
        int32_t step = -1;
        for (size_t i = 1; i < p.size(); ++i) {
            const int32_t d = p[i] - p[i - 1];
            if (step < 0) step = d;
            if (d != step) { shape = "irregular"; break; }
        }
        if (shape != "irregular" && p.size() > 1 && step != 1) shape = step > 1 ? "every" + std::to_string(step) : "irregular";
        OUT("XPOS %s %s %s %s n=%zu min=%d max=%d shape=%s vpos=%d pmin=%d kpool=%u\n", g_variant.c_str(), pt.c_str(), ctx.c_str(), sec, p.size(), p.empty() ? -1 : p.front(),
            p.empty() ? -1 : p.back(), shape.c_str(), m.vpos, m.pmin, m.kpool);
    }
}
static bool xpoint(run_t & R, const std::string & pt, bool tgt) {
    digest_at(E.ctx_dft, SB, R.who + "|S.x" + pt + ".dft.", "dft", R.rows, false);
    xpos_print(R, R.who + "|S.x" + pt + ".dft.", pt, "dft");
    if (tgt) { digest_at(E.ctx, SB, R.who + "|S.x" + pt + ".tgt.", "tgt", R.rows, false); xpos_print(R, R.who + "|S.x" + pt + ".tgt.", pt, "tgt"); }
    return true;
}
// the next draft of B after the end of the case (tokens and q at T 0.6, seed 7): the first consumer of the draft rows written last
static bool next_draft(run_t & R, llama_seq_id s, size_t off) {
    if (!g_spec) { harness_error("next draft: no speculative state"); return false; }
    const int n = R.len[s];
    llama_tokens toks;
    for (int p = 0; p < n; ++p) toks.push_back(tok_at(off, p));
    common_speculative_begin(g_spec, s, toks);
    llama_tokens draft;
    std::vector<std::vector<llama_token_data>> dq;
    auto & dp = common_speculative_get_draft_params(g_spec, s);
    dp = common_speculative_draft_params{};
    dp.drafting = true;
    dp.n_max = E.o.nmax;
    dp.pos0 = n;
    dp.id_last = tok_at(off, n);
    dp.prompt = &toks;
    dp.result = &draft;
    dp.result_q = &dq;
    dp.temp = 0.6f;
    dp.seed = 7;
    SEQ(s);
    const long d0 = SC(1);
    common_speculative_draft(g_spec);
    gm_note("dft-next-draft s" + std::to_string(s) + " pos0=" + std::to_string(n));
    if (SC(1) == d0) harness_error("next draft: no draft attention op ran");
    if (draft.empty()) harness_error("next draft: empty draft");
    OUT("XND %s pos0=%d tokens=%zu q=%zu nmax=%d\n", g_variant.c_str(), n, draft.size(), dq.size(), E.o.nmax);
    put_toks(R, R.who + "|T.xnd", draft);
    for (size_t j = 0; j < dq.size(); ++j) {
        std::vector<float> v;
        for (const auto & c : dq[j]) { push_i32(v, c.id); v.push_back(c.logit); v.push_back(c.p); }
        R.rows[R.who + "|Q.xnd." + std::to_string(j)] = v;
    }
    llama_memory_seq_rm(llama_get_memory(E.ctx_dft), s, n, -1);
    return true;
}
// restore integrity inside one restore variant: point 1 (live, before the save) == point 2 (right after the restore), by position
static void restore_check(const std::string & name, const run_t & r) {
    rowset a, b;
    for (const auto & [k, v] : r.rows) {
        const size_t q = k.find("|S.x1.");
        if (q != std::string::npos) a[k.substr(0, q) + "|S.xR." + k.substr(q + 6)] = v;
        const size_t q2 = k.find("|S.x2.");
        if (q2 != std::string::npos) b[k.substr(0, q2) + "|S.xR." + k.substr(q2 + 6)] = v;
    }
    if (b.empty()) { harness_error(name + ": no point-2 keys"); return; }
    const std::string who = r.who;
    // .ip holds the pooled keys of the rows below the valid position of the k-pool record (the valid state); a restore may
    // trust fewer rows (they re-pool at the next ubatch), so .ip is compared on the positions present at both points, counts printed
    for (auto & [k, x] : a) {
        if (k.size() < 3 || k.compare(k.size() - 3, 3, ".ip") != 0 || !b.count(k)) continue;
        auto & y = b[k];
        std::map<int32_t, std::array<float, 2>> px, py;
        for (size_t i = 0; i + 2 < x.size(); i += 3) { int32_t q; memcpy(&q, &x[i], 4); px[q] = { x[i + 1], x[i + 2] }; }
        for (size_t i = 0; i + 2 < y.size(); i += 3) { int32_t q; memcpy(&q, &y[i], 4); py[q] = { y[i + 1], y[i + 2] }; }
        std::vector<float> fx, fy;
        for (const auto & [q, h] : px) {
            auto it = py.find(q);
            if (it == py.end()) continue;
            push_i32(fx, q); fx.push_back(h[0]); fx.push_back(h[1]);
            push_i32(fy, q); fy.push_back(it->second[0]); fy.push_back(it->second[1]);
        }
        // the valid positions of the k-pool record at both points (the restore-valid domain of .ip): the judge requires compared ==
        // point2 == the representative positions below vpos2, point1 == those below vpos1, vpos2 <= vpos1
        const std::string ctx = k.find("S.xR.dft.") != std::string::npos ? "dft" : "tgt";
        const xmeta_t m1 = g_xmeta.count(who + "|S.x1." + ctx + ".") ? g_xmeta[who + "|S.x1." + ctx + "."] : xmeta_t{};
        const xmeta_t m2 = g_xmeta.count(who + "|S.x2." + ctx + ".") ? g_xmeta[who + "|S.x2." + ctx + "."] : xmeta_t{};
        OUT("      %s %s: rows point1 %zu point2 %zu compared %zu vpos1 %d vpos2 %d pmin1 %d pmin2 %d kpool %u\n", name.c_str(), k.c_str(), px.size(), py.size(), fx.size() / 3,
            m1.vpos, m2.vpos, m1.pmin, m2.pmin, m1.kpool);
        x = fx; y = fy;
    }
    compare(name, "x12-restore", a, b);
}
static void group_ckpt_x12() {
    const std::string name = "ckpt.depth";
    OUT("CASE %s (X12 criterion: B at 8192 + [1024] then checkpoint; continue live vs restored; points 1 / 2 / 3a-3c / end / next draft)\n", name.c_str());
    auto rest = [](run_t & R) {
        return pieces(R, SB, { 776 }) && xpoint(R, "3a", false) && decode(R, SB, 1) && xpoint(R, "3b", false) && decode(R, SB, 1) && xpoint(R, "3c", false) &&
               verify(R, SB, 4);
    };
    auto ck = [](run_t & R, seqstate & c) {
        if (!restore(R, SB, S_B8) || !pieces(R, SB, { 1024 }) || !xpoint(R, "1", true)) return false;
        c = save_state(SB, R.len[SB], OFF_B);
        mem_clear();
        R.len.clear();
        return true;
    };
    auto wrap = [](const vfn & f) { return [f](run_t & R) {
        if (!f(R)) return false;
        end_digest(R, R.B);
        xpos_print(R, R.who + "|S.dft.", "end", "dft");
        xpos_print(R, R.who + "|S.tgt.", "end", "tgt");
        return next_draft(R, SB, OFF_B); }; };
    const vfn ref_fn = wrap([rest](run_t & R) { return restore(R, SB, S_B8) && pieces(R, SB, { 1024 }) && xpoint(R, "1", true) && rest(R); });
    run_t ref, ref2;
    if (!run_variant(name + ".ref", ref_fn, ref) || !run_variant(name + ".ref2", ref_fn, ref2)) return;
    compare(name + " ref~ref2", "ctl", ref.rows, ref2.rows);
    const std::vector<vdef> vs = {
        { "restore-compact", "neutral-ckpt", [ck, rest](run_t & R) { seqstate c; return ck(R, c) && restore(R, SB, c) && xpoint(R, "2", true) && rest(R); } },
        { "restore-nonrise", "ckpt", [ck, rest](run_t & R) { seqstate c; return ck(R, c) && restore(R, SX, S_S3) && restore(R, SB, c) && xpoint(R, "2", true) && erase(R, SX) && rest(R); }, true },
        { "restore-after-a", "ckpt", [ck, rest](run_t & R) { seqstate c; return ck(R, c) && restore(R, SA, S_A16) && restore(R, SB, c) && xpoint(R, "2", true) && verify(R, SA, 2) && rest(R); }, true },
    };
    for (const auto & v : vs) {
        run_t r;
        if (!run_variant(name + "." + v.tag, wrap(v.fn), r)) continue;
        compare(name + " " + v.tag, v.channel, ref.rows, r.rows, "", { "|S.x2." });
        restore_check(name + " " + v.tag + " point1~point2", r);
        if (v.layout) sanity_layout(name + " " + v.tag, ref, r);
    }
}

static void group_ckpt() {
    if (E.o.crit == "x12") { group_ckpt_x12(); return; }
    auto rest = [](run_t & R) { return pieces(R, SB, { 776 }) && decode(R, SB, 2) && verify(R, SB, 4); };
    auto ck = [](run_t & R, seqstate & c) { if (!restore(R, SB, S_B8) || !pieces(R, SB, { 1024 })) return false; c = save_state(SB, R.len[SB], OFF_B); mem_clear(); R.len.clear(); return true; };
    run_case("ckpt.depth", "B at 8192 + [1024] then checkpoint; continue live vs restored into another layout",
        [rest](run_t & R) { return restore(R, SB, S_B8) && pieces(R, SB, { 1024 }) && rest(R); },
        {
          { "restore-compact", "neutral-ckpt", [ck, rest](run_t & R) { seqstate c; return ck(R, c) && restore(R, SB, c) && rest(R); } },
          { "restore-nonrise", "ckpt", [ck, rest](run_t & R) { seqstate c; return ck(R, c) && restore(R, SX, S_S3) && restore(R, SB, c) && erase(R, SX) && rest(R); }, true },
          { "restore-after-a", "ckpt", [ck, rest](run_t & R) { seqstate c; return ck(R, c) && restore(R, SA, S_A16) && restore(R, SB, c) && verify(R, SA, 2) && rest(R); }, true },
        });
    auto rest0 = [](run_t & R) { return pieces(R, SB, { 1024, 952 }) && decode(R, SB, 2) && verify(R, SB, 4); };
    auto ck0 = [](run_t & R, seqstate & c) { fresh(R, SB, OFF_B); if (!pieces(R, SB, { 1024 })) return false; c = save_state(SB, 1024, OFF_B); mem_clear(); R.len.clear(); return true; };
    run_case("ckpt.d0", "B from 0, grid checkpoint at 1024; continue live vs restored into another layout",
        [rest0](run_t & R) { fresh(R, SB, OFF_B); return pieces(R, SB, { 1024 }) && rest0(R); },
        {
          { "restore-compact", "neutral-ckpt", [ck0, rest0](run_t & R) { seqstate c; return ck0(R, c) && restore(R, SB, c) && rest0(R); } },
          { "restore-nonrise", "ckpt", [ck0, rest0](run_t & R) { seqstate c; return ck0(R, c) && restore(R, SX, S_S3) && restore(R, SB, c) && erase(R, SX) && rest0(R); }, true },
          { "restore-after-a", "ckpt", [ck0, rest0](run_t & R) { seqstate c; return ck0(R, c) && restore(R, SA, S_A16) && restore(R, SB, c) && verify(R, SA, 2) && rest0(R); }, true },
        });
}

static void group_cob() {
    auto base = [](run_t & R) { return restore(R, SA, S_A8) && restore(R, SB, S_B8); };
    auto bsteps = [](run_t & R, const std::function<bool()> & between) {
        if (!call(R, SB, 512)) return false;
        for (int k = 0; k < 2; ++k) { if (!between() || !decode(R, SB, 1)) return false; }
        return between() && verify(R, SB, 4);
    };
    run_case("cob", "A 8192, B 8192 + chunk 512 + 2 decode + verify 4; A's work in separate calls (Plan A)",
        [base, bsteps](run_t & R) { return base(R) && bsteps(R, [] { return true; }); },
        {
          { "A-ver4-first", "cob", [base, bsteps](run_t & R) { return base(R) && verify(R, SA, 4) && bsteps(R, [&] { return decode(R, SA, 1); }); }, true },
          { "A-dec1-first", "cob", [base, bsteps](run_t & R) { return base(R) && decode(R, SA, 1) && bsteps(R, [&] { return verify(R, SA, 2); }); }, true },
          { "A-pro200-first", "cob", [base, bsteps](run_t & R) { return base(R) && call(R, SA, 200) && bsteps(R, [&] { return decode(R, SA, 1); }); }, true },
          { "A-pro512-first", "cob", [base, bsteps](run_t & R) { return base(R) && call(R, SA, 512) && bsteps(R, [&] { return true; }); }, true },
          { "A-ended-before-chunk", "cob", [base, bsteps](run_t & R) { return base(R) && erase(R, SA) && bsteps(R, [] { return true; }); }, true },
          { "A-ended-after-chunk", "cob", [base](run_t & R) {
                if (!base(R) || !call(R, SB, 512) || !erase(R, SA)) return false;
                for (int k = 0; k < 2; ++k) if (!decode(R, SB, 1)) return false;
                return verify(R, SB, 4);
            }, true },
          { "A-co512 (co-batched, not Plan A)", "x-cob-cobatched", [base](run_t & R) {
                if (!base(R)) return false;
                if (!call(R, SB, 512, false, true, 512, SA)) return false;
                for (int k = 0; k < 2; ++k) if (!decode(R, SB, 1)) return false;
                return verify(R, SB, 4);
            } },
        });
    // Run order: [A512] then [B512] vs [B512] alone (A and B at 8192)
    run_case("p5", "A 8192, B 8192: [B512] alone vs [A512] then [B512] (Plan A form of [A512 B512])",
        [base](run_t & R) { return base(R) && call(R, SB, 512); },
        {
          { "A512-then-B512", "cob", [base](run_t & R) { return base(R) && call(R, SA, 512) && call(R, SB, 512); }, true },
          { "A512+B512 co-batched (not Plan A)", "x-p5-cobatched", [base](run_t & R) { return base(R) && call(R, SB, 512, false, true, 512, SA); } },
        });
}

// ---------------------------------------------------------------------------------------------------------------- speculative engine
struct req_t {
    std::string name;
    size_t off = 0;
    const seqstate * base = nullptr;
    std::vector<int> cuts;
    std::vector<llama_token> text;   // non-empty: the token source instead of the corpus (pmin copy prompt)
    int steps = 10;
    float temp = 0.6f;
    uint32_t seed = 1;
    int move_at = -1;                // after this step: own full state saved, cells erased, state restored (a layout move)
};
static llama_token req_tok(const req_t & r, int pos) { return r.text.empty() ? tok_at(r.off, pos) : r.text[size_t(pos) % r.text.size()]; }

struct slot_t {
    const req_t * r = nullptr;
    llama_seq_id s = 0;
    common_sampler * smpl = nullptr;
    llama_tokens toks;
    int n_past = 0;
    size_t piece = 0;
    bool started = false, gen = false, done = false;
    int step = 0;
    llama_token sampled = LLAMA_TOKEN_NULL;
    llama_tokens draft;
    std::vector<std::vector<llama_token_data>> dq;
    std::vector<int> ib;   // batch indices of the verify rows
};
static common_params_sampling sampling_of(const req_t & r) {
    common_params_sampling sp;
    sp.top_k = 20; sp.top_p = 0.95f; sp.min_p = 0.05f; sp.typ_p = 1.0f;
    sp.penalty_repeat = 1.0f; sp.penalty_last_n = 64; sp.penalty_present = 0.0f; sp.penalty_freq = 0.0f;
    sp.dry_multiplier = 0.0f; sp.xtc_probability = 0.0f; sp.top_n_sigma = -1.0f; sp.mirostat = 0;
    sp.temp = r.temp; sp.seed = r.seed;
    sp.samplers = { COMMON_SAMPLER_TYPE_PENALTIES, COMMON_SAMPLER_TYPE_DRY, COMMON_SAMPLER_TYPE_TOP_N_SIGMA, COMMON_SAMPLER_TYPE_TOP_K,
                    COMMON_SAMPLER_TYPE_TYPICAL_P, COMMON_SAMPLER_TYPE_TOP_P, COMMON_SAMPLER_TYPE_MIN_P, COMMON_SAMPLER_TYPE_XTC,
                    COMMON_SAMPLER_TYPE_TEMPERATURE };
    sp.backend_sampling = false;
    return sp;
}
static std::string W(const slot_t & X) { return X.r->name; }

static bool sp_start(slot_t & X) {
    X.started = true;
    common_params_sampling sp = sampling_of(*X.r);
    X.smpl = common_sampler_init(E.model, sp);
    if (!X.smpl) { harness_error("sampler init failed"); return false; }
    if (X.r->base) {
        if (!load_state(X.s, *X.r->base)) { harness_error("base restore failed " + W(X)); return false; }
        X.n_past = X.r->base->n;
    } else {
        if (g_spec) common_speculative_reset(g_spec, X.s);
        X.n_past = 0;
    }
    for (int p = 0; p < X.n_past; ++p) X.toks.push_back(req_tok(*X.r, p));
    if (X.r->cuts.empty()) { harness_error("request without prompt piece"); return false; }
    return true;
}
static bool sp_piece(run_t & R, slot_t & X) {
    const int n = X.r->cuts[X.piece];
    const bool last = X.piece + 1 == X.r->cuts.size();
    common_batch b(E.ctx);
    std::vector<std::pair<int32_t, int>> outs;
    for (int i = 0; i < n; ++i) {
        const int p = X.n_past + i;
        const bool o = i == n - 1;
        const int32_t idx = b.add(req_tok(*X.r, p), p, X.s, o);
        if (o) outs.emplace_back(idx, p);
    }
    SEQ(X.s);
    MK("piece req=" + W(X) + " seq=" + std::to_string(X.s) + " n=" + std::to_string(n) + " pos0=" + std::to_string(X.n_past));
    if (llama_process(E.ctx, LLAMA_PROCESS_TYPE_DECODE, b.get()) != 0) { harness_error("prompt piece failed " + W(X)); return false; }
    llama_synchronize(E.ctx);
    gm_note("tgt-piece " + W(X) + " pos0=" + std::to_string(X.n_past) + " n=" + std::to_string(n));
    for (const auto & [i, p] : outs) { put_logits(R, W(X) + "|L.pp" + std::to_string(p), i); put_h(R, W(X) + "|H.pp" + std::to_string(p), i); }
    if (!mirror(R, b, X.s)) return false;
    for (int i = 0; i < n; ++i) X.toks.push_back(req_tok(*X.r, X.n_past + i));
    X.n_past += n;
    X.piece++;
    if (last) {
        if (g_spec) common_speculative_begin(g_spec, X.s, X.toks);
        const llama_token id = common_sampler_sample(X.smpl, E.ctx, outs.back().first);
        common_sampler_accept(X.smpl, id, true);
        X.sampled = id;
        put_toks(R, W(X) + "|T.F", { id });
        X.gen = true;
    }
    return true;
}
static void sp_set_draft(slot_t & X) {
    auto & dp = common_speculative_get_draft_params(g_spec, X.s);
    X.draft.clear(); X.dq.clear();
    dp = common_speculative_draft_params{};
    dp.drafting = true;
    dp.n_max = E.o.nmax;
    dp.pos0 = X.n_past;
    dp.id_last = X.sampled;
    dp.prompt = &X.toks;
    dp.result = &X.draft;
    dp.result_q = X.r->temp > 0.0f ? &X.dq : nullptr;
    dp.temp = X.r->temp;
    dp.seed = X.r->seed;
}
static void sp_rec_draft(run_t & R, slot_t & X) {
    put_toks(R, W(X) + "|T.D." + std::to_string(X.step), X.draft);
    for (size_t j = 0; j < X.dq.size(); ++j) {
        std::vector<float> v;
        for (const auto & c : X.dq[j]) { push_i32(v, c.id); v.push_back(c.logit); v.push_back(c.p); }
        R.rows[W(X) + "|Q." + std::to_string(X.step) + "." + std::to_string(j)] = v;
    }
    // the draft's tentative cells go (server: seq_rm(ctx_dft, pos_max + 1)); the mirror re-evaluates the verify run
    llama_memory_seq_rm(llama_get_memory(E.ctx_dft), X.s, X.n_past, -1);
}
static void sp_drafts(run_t & R, std::vector<slot_t *> & st, bool batched) {
    if (batched) {
        for (auto * X : st) sp_set_draft(*X);
        SEQ(-1);
        const long d0 = SC(1);
        common_speculative_draft(g_spec);
        R.n_draft_calls++;
        if (SC(1) == d0) R.n_draft_noattn++;
        for (auto * X : st) sp_rec_draft(R, *X);
        return;
    }
    for (auto * X : st) {
        sp_set_draft(*X);
        SEQ(X->s);
        const long d0 = SC(1);
        MK("draft req=" + W(*X) + " seq=" + std::to_string(X->s) + " step=" + std::to_string(X->step) + " pos0=" + std::to_string(X->n_past));
        common_speculative_draft(g_spec);
        gm_note("dft-draft " + W(*X) + " step=" + std::to_string(X->step));
        R.n_draft_calls++;
        if (SC(1) == d0) R.n_draft_noattn++;
        sp_rec_draft(R, *X);
    }
}
static bool sp_accept(run_t & R, slot_t & X) {
    std::vector<llama_token> ids;
    if (X.draft.empty()) {
        const llama_token id = common_sampler_sample(X.smpl, E.ctx, X.ib[0]);
        common_sampler_accept(X.smpl, id, true);
        ids = { id };
    } else if (!X.dq.empty()) {
        ids = common_sampler_sample_and_accept_n_rejection(X.smpl, E.ctx, X.ib, X.draft, X.dq);
    } else {
        ids = common_sampler_sample_and_accept_n(X.smpl, E.ctx, X.ib, X.draft);
    }
    if (ids.empty()) { harness_error("no accepted token " + W(X)); return false; }
    const int n_keep = int(ids.size()) - 1;
    if (!X.draft.empty()) common_speculative_accept(g_spec, X.s, uint16_t(n_keep));
    put_toks(R, W(X) + "|T.A." + std::to_string(X.step), ids);
    {
        std::vector<uint8_t> st; common_speculative_get_state(g_spec, X.s, st);
        std::vector<float> v(st.size() / 4); memcpy(v.data(), st.data(), v.size() * 4);
        R.rows[W(X) + "|P." + std::to_string(X.step)] = v;
    }
    X.toks.push_back(X.sampled);
    for (int j = 0; j < n_keep; ++j) X.toks.push_back(X.draft[j]);
    X.n_past += 1 + n_keep;
    X.sampled = ids.back();
    mem_rm(X.s, X.n_past);
    // the logical state of the target and of the draft after this step (per-step attribution of a divergence)
    if (E.o.step_digest) {
        digest_at(E.ctx, X.s, W(X) + "|U" + std::to_string(X.step) + ".tgt.", "tgt", R.rows, false);
        digest_at(E.ctx_dft, X.s, W(X) + "|U" + std::to_string(X.step) + ".dft.", "dft", R.rows, false);
    }
    R.trace[W(X)] += std::to_string(X.draft.size()) + "/" + std::to_string(n_keep) + " ";
    X.step++;
    return true;
}
static void sp_add_verify(common_batch & b, slot_t & X) {
    X.ib.clear();
    X.ib.push_back(b.add(X.sampled, X.n_past, X.s, true));
    for (size_t j = 0; j < X.draft.size(); ++j) X.ib.push_back(b.add(X.draft[j], X.n_past + 1 + int(j), X.s, true));
}
static void sp_rec_verify(run_t & R, slot_t & X) {
    for (size_t i = 0; i < X.ib.size(); ++i) {
        const std::string k = std::to_string(X.step) + "." + std::to_string(i);
        put_logits(R, W(X) + "|L." + k, X.ib[i]);
        put_h(R, W(X) + "|H." + k, X.ib[i]);
    }
}
static bool sp_verify(run_t & R, std::vector<slot_t *> & st, bool batched) {
    if (batched) {
        common_batch b(E.ctx);
        for (auto * X : st) sp_add_verify(b, *X);
        SEQ(-1);
        if (llama_process(E.ctx, LLAMA_PROCESS_TYPE_DECODE, b.get()) != 0) { harness_error("verify failed (batched)"); return false; }
        llama_synchronize(E.ctx);
        R.n_verify++;
        for (auto * X : st) sp_rec_verify(R, *X);
        if (!mirror(R, b, -1)) return false;
        for (auto * X : st) if (!sp_accept(R, *X)) return false;
        return true;
    }
    for (auto * X : st) {
        common_batch b(E.ctx);
        sp_add_verify(b, *X);
        SEQ(X->s);
        MK("verify req=" + W(*X) + " seq=" + std::to_string(X->s) + " step=" + std::to_string(X->step) + " T=" + std::to_string(X->ib.size()) + " pos0=" + std::to_string(X->n_past));
        if (llama_process(E.ctx, LLAMA_PROCESS_TYPE_DECODE, b.get()) != 0) { harness_error("verify failed " + W(*X)); return false; }
        llama_synchronize(E.ctx);
        gm_note("tgt-verify " + W(*X) + " step=" + std::to_string(X->step) + " T=" + std::to_string(X->ib.size()));
        R.n_verify++;
        sp_rec_verify(R, *X);
        if (!mirror(R, b, X->s)) return false;
        if (!sp_accept(R, *X)) return false;
    }
    return true;
}
static void sp_digest(run_t & R, slot_t & X) {
    digest(E.ctx, X.s, W(X), "tgt", R.rows);
    if (E.ctx_dft) digest(E.ctx_dft, X.s, W(X), "dft", R.rows);
}
static bool sp_move(slot_t & X) {
    seqstate st = save_state(X.s, X.n_past, X.r->off);
    mem_rm(X.s, -1);
    if (!load_state(X.s, st)) { harness_error("move: restore failed " + W(X)); return false; }
    return true;
}

// a plan: requests with their sequence ids, start ticks and the processing order of a tick
struct plan_t {
    std::vector<const req_t *> reqs;
    std::vector<llama_seq_id> seqs;
    std::vector<int> start;
    std::vector<int> order;    // permutation of request indices
    bool batched = false;
};
static bool run_plan(run_t & R, const plan_t & P) {
    const int K = int(P.reqs.size());
    std::vector<slot_t> X(K);
    for (int k = 0; k < K; ++k) { X[k].r = P.reqs[k]; X[k].s = P.seqs[k]; }
    bool ok = true;
    for (int tick = 0; ok && tick < 1000; ++tick) {
        bool all_done = true;
        for (int k : P.order) {
            if (X[k].done) continue;
            all_done = false;
            if (!X[k].started && tick >= P.start[k]) ok = ok && sp_start(X[k]);
        }
        if (all_done) break;
        // generation step of the slots that were generating at the start of the tick
        std::vector<slot_t *> st;
        for (int k : P.order) if (X[k].gen && !X[k].done) st.push_back(&X[k]);
        // prompt pieces: one piece per started slot per tick, each its own call
        std::vector<slot_t *> pp;
        for (int k : P.order) if (X[k].started && !X[k].gen && !X[k].done) pp.push_back(&X[k]);
        for (auto * x : pp) ok = ok && sp_piece(R, *x);
        if (!ok) break;
        if (!st.empty()) {
            sp_drafts(R, st, P.batched);
            std::vector<int> dl;
            for (auto * x : st) dl.push_back(int(x->draft.size()));
            R.dlen_tick.push_back(dl);
            ok = sp_verify(R, st, P.batched);
            for (auto * x : st) {
                if (!ok) break;
                if (x->step - 1 == x->r->move_at) ok = sp_move(*x);
                if (x->step >= x->r->steps) {
                    sp_digest(R, *x);
                    common_sampler_free(x->smpl); x->smpl = nullptr;
                    mem_rm(x->s, -1);   // the request ends: its cells are freed
                    x->done = true;
                }
            }
        }
    }
    for (auto & x : X) if (x.smpl) { common_sampler_free(x.smpl); x.smpl = nullptr; }
    SEQ(-1);
    for (auto & x : X) if (!x.done) { harness_error("request did not finish " + W(x)); ok = false; }
    return ok;
}

// ---------------------------------------------------------------------------------------------------------------- group spec
static std::string ffmt(float x) { char b[16]; snprintf(b, sizeof(b), "%.1f", x); return b; }
static void spec_case(const std::string & name, const std::vector<req_t> & reqs, const std::vector<std::pair<std::string, plan_t>> & vars, const std::string & channel,
                      bool pmin_witness) {
    if (!want(name)) return;
    OUT("CASE %s (%zu requests, %s)\n", name.c_str(), reqs.size(), E.o.batched ? "BATCHED: K0 server form, fail-before of 2-iso" : "2-iso harness emulation");
    const int K = int(reqs.size());
    // references: each request alone on a fresh memory, its canonical sequence id
    std::vector<run_t> ref(K);
    for (int k = 0; k < K; ++k) {
        plan_t P; P.reqs = { &reqs[k] }; P.seqs = { llama_seq_id(k) }; P.start = { 0 }; P.order = { 0 };
        if (!run_variant(name + ".ref." + reqs[k].name, [&](run_t & R) { return run_plan(R, P); }, ref[k])) return;
        witness_check(name + ".ref." + reqs[k].name + " draft attention", ref[k].n_draft_calls > 0 && ref[k].n_draft_noattn == 0 && ref[k].n_mirror_calls > 0 && ref[k].n_mirror_attn == 0,
                      "draft calls " + std::to_string(ref[k].n_draft_calls) + " without attention " + std::to_string(ref[k].n_draft_noattn) + ", mirror calls " +
                      std::to_string(ref[k].n_mirror_calls) + " with attention " + std::to_string(ref[k].n_mirror_attn));
    }
    {   // ctl: request 0 alone twice
        run_t r2;
        plan_t P; P.reqs = { &reqs[0] }; P.seqs = { 0 }; P.start = { 0 }; P.order = { 0 };
        if (run_variant(name + ".ref2." + reqs[0].name, [&](run_t & R) { return run_plan(R, P); }, r2)) compare(name + " ref~ref2 " + reqs[0].name, "ctl", ref[0].rows, r2.rows);
    }
    // the draft lengths of the alone runs by step (pmin witness)
    if (pmin_witness) {
        int strict = 0, any = 0, steps = 0;
        size_t n_steps = 0;
        for (auto & r : ref) n_steps = std::max(n_steps, r.dlen_tick.size());
        for (size_t t = 0; t < n_steps; ++t) {
            int hi = 0, mid = 0, lo0 = 0, n = 0;
            for (auto & r : ref) {
                if (t >= r.dlen_tick.size()) continue;
                const int d = r.dlen_tick[t][0];
                n++;
                if (d == E.o.nmax) hi++; else if (d == 0) lo0++; else mid++;
            }
            if (n < 2) continue;
            steps++;
            if (hi && (mid || lo0)) any++;
            if (hi && mid) strict++;
        }
        witness_check(name + " p-min exits inside the drafting loop", strict > 0,
                      "steps " + std::to_string(steps) + ", with a slot at n-max and a slot that stopped early " + std::to_string(any) +
                      ", of those with a slot stopped after 1.." + std::to_string(E.o.nmax - 1) + " drafted tokens " + std::to_string(strict), false);
    }
    for (const auto & [vt, P0] : vars) {
        plan_t P = P0;
        P.batched = E.o.batched;
        run_t r;
        if (!run_variant(name + "." + vt, [&](run_t & R) { return run_plan(R, P); }, r)) continue;
        for (int k = 0; k < K; ++k) {
            if (std::find(P.reqs.begin(), P.reqs.end(), &reqs[k]) == P.reqs.end()) continue;
            const std::string ch = vt.rfind("attr-", 0) == 0 ? "x-attr" : channel;
            compare(name + " " + vt + " " + reqs[k].name, ch, ref[k].rows, r.rows, reqs[k].name);
            if (ref[k].trace[reqs[k].name] != r.trace[reqs[k].name]) OUT("      trace %s: alone %s| here %s\n", reqs[k].name.c_str(), ref[k].trace[reqs[k].name].c_str(), r.trace[reqs[k].name].c_str());
        }
        witness_check(name + "." + vt + " draft attention", r.n_draft_calls > 0 && r.n_draft_noattn == 0 && r.n_mirror_attn == 0,
                      "draft calls " + std::to_string(r.n_draft_calls) + " without attention " + std::to_string(r.n_draft_noattn) + ", mirror calls with attention " +
                      std::to_string(r.n_mirror_attn));
        if (pmin_witness) {
            int strict = 0;
            for (auto & dl : r.dlen_tick) {
                bool hi = false, mid = false;
                for (int d : dl) { hi = hi || d == E.o.nmax; mid = mid || (d > 0 && d < E.o.nmax); }
                strict += hi && mid && dl.size() >= 2;
            }
            OUT("      %s: ticks with a slot at n-max next to a slot stopped after 1..%d tokens: %d of %zu\n", vt.c_str(), E.o.nmax - 1, strict, r.dlen_tick.size());
        }
    }
}

static void group_spec() {
    for (int K : E.o.slots) for (float T : E.o.temps) {
        std::vector<req_t> q(K);
        q[0] = { "r0", OFF_B, &S_B8, { 300 }, {}, 10, T, 11, 4 };
        q[1] = { "r1", OFF_A, &S_A8, { 200 }, {}, 6, T, 12, -1 };
        q[2] = { "r2", OFF_X, nullptr, { 1024, 476 }, {}, 10, T, 13, -1 };
        if (K == 4) q[3] = { "r3", OFF_Y, nullptr, { 1024, 1024, 552 }, {}, 8, T, 14, -1 };
        const std::string name = "spec.k" + std::to_string(K) + ".T" + ffmt(T);
        std::vector<std::pair<std::string, plan_t>> vars;
        plan_t rr; rr.reqs = {}; for (auto & x : q) rr.reqs.push_back(&x);
        rr.seqs.resize(K); rr.start.assign(K, 0); rr.order.resize(K);
        for (int k = 0; k < K; ++k) { rr.seqs[k] = k; rr.order[k] = k; }
        vars.push_back({ "together", rr });
        plan_t pm = rr;
        if (K == 3) { pm.seqs = { 2, 0, 1 }; pm.start = { 0, 2, 1 }; pm.order = { 2, 1, 0 }; }
        else { pm.seqs = { 3, 1, 0, 2 }; pm.start = { 0, 2, 1, 3 }; pm.order = { 3, 1, 0, 2 }; }
        vars.push_back({ "perm-stagger", pm });
        spec_case(name, q, vars, "spec", false);
    }
}

// ---------------------------------------------------------------------------------------------------------------- group pmin
static void group_pmin() {
    if (E.o.pmin <= 0.0f) { harness_error("group pmin needs --pmin > 0"); return; }
    // hi: a copy prompt (256 corpus tokens repeated 4 times) the MTP head drafts with high confidence; mid / lo: prose
    std::vector<llama_token> copy;
    for (int r = 0; r < 4; ++r) for (int i = 0; i < 256; ++i) copy.push_back(tok_at(200000, i));
    for (float T : E.o.temps) {
        std::vector<req_t> q(3);
        q[0] = { "hi", 0, nullptr, { 1000 }, copy, 16, T, 21, -1 };
        q[1] = { "mid", 120000, nullptr, { 1000 }, {}, 16, T, 22, -1 };
        q[2] = { "lo", 140000, nullptr, { 1000 }, {}, 16, T, 23, -1 };
        std::vector<std::pair<std::string, plan_t>> vars;
        plan_t rr; for (auto & x : q) rr.reqs.push_back(&x);
        rr.seqs = { 0, 1, 2 }; rr.start = { 0, 0, 0 }; rr.order = { 0, 1, 2 };
        vars.push_back({ "together", rr });
        plan_t pm = rr; pm.seqs = { 2, 0, 1 }; pm.order = { 2, 0, 1 };
        vars.push_back({ "permuted", pm });
        if (E.o.attr) {
            // attribution (information): the requests one after the other (no overlap), and lo with one partner
            plan_t sq = rr; sq.start = { 0, 20, 40 };
            vars.push_back({ "attr-sequential", sq });
            plan_t ph; ph.reqs = { &q[0], &q[2] }; ph.seqs = { 0, 2 }; ph.start = { 0, 0 }; ph.order = { 0, 1 };
            vars.push_back({ "attr-hi+lo", ph });
            plan_t pd; pd.reqs = { &q[1], &q[2] }; pd.seqs = { 1, 2 }; pd.start = { 0, 0 }; pd.order = { 0, 1 };
            vars.push_back({ "attr-mid+lo", pd });
        }
        spec_case("pmin.T" + ffmt(T), q, vars, "pmin", true);
    }
}

// ---------------------------------------------------------------------------------------------------------------- group a5 (V7I-14)
// B (8192 restored) and A (8192 restored); fixed target h of B's 17 and A's 5 next tokens (from one target decode each). The mirror of
// those tokens runs straight on the draft context with the fixed h (store-only graphs); only the segmentation changes:
//   [B17] alone (ref) | [A5] then [B17] | [B17] then [A5]  (2-iso emulation; in --batched runs [A5 B17] in ONE call: fail-before)
//   [B8][B9] (B's own segmentation: RM1, information)
// then B's draft state by position, pending_h (= the fixed h of B's last token) and the next draft of B (tokens and q).
static std::vector<float> g_hB, g_hA;
static std::vector<float> g_pB0, g_pA0;
static bool a5_prep() {
    if (!g_hB.empty()) return true;
    auto get = [](llama_seq_id s, const seqstate & st, int n, std::vector<float> & h, std::vector<float> & p0) {
        mem_clear();
        if (!load_state(s, st)) return false;
        p0.resize(st.spec.size() / 4); memcpy(p0.data(), st.spec.data(), p0.size() * 4);
        common_batch b(E.ctx);
        for (int i = 0; i < n; ++i) b.add(tok_at(st.off, st.n + i), st.n + i, s, true);
        SEQ(s);
        if (llama_process(E.ctx, LLAMA_PROCESS_TYPE_DECODE, b.get()) != 0) return false;
        llama_synchronize(E.ctx);
        return h_rows(0, n, h);
    };
    const bool ok = get(SB, S_B8, 17, g_hB, g_pB0) && get(SA, S_A8, 5, g_hA, g_pA0);
    mem_clear();
    SEQ(-1);
    if (!ok) harness_error("a5 prep failed");
    return ok;
}
// a mirror call of runs [(seq, first token index, count)] with the fixed h
static bool a5_mirror(run_t & R, const std::vector<std::tuple<llama_seq_id, int, int>> & runs) {
    common_batch b(E.ctx_dft);
    for (const auto & [s, i0, n] : runs) {
        const seqstate & st = s == SB ? S_B8 : S_A8;
        const std::vector<float> & h = s == SB ? g_hB : g_hA;
        const std::vector<float> & p0 = s == SB ? g_pB0 : g_pA0;
        for (int i = i0; i < i0 + n; ++i) {
            const int32_t idx = b.add(tok_at(st.off, st.n + i), st.n + i, s, false);
            const float * hp = i == 0 ? p0.data() : h.data() + size_t(i - 1) * E.n_embd_h;
            b.set_embd_state(idx, { hp, 1, (size_t) E.n_embd_h });
        }
    }
    SEQ(runs.size() == 1 ? std::get<0>(runs[0]) : -1);
    const long d0 = SC(1);
    const int rc = llama_process(E.ctx_dft, LLAMA_PROCESS_TYPE_DECODE, b.get());
    llama_synchronize(E.ctx_dft);
    R.n_mirror_calls++;
    if (SC(1) != d0) R.n_mirror_attn++;
    if (rc != 0) { harness_error("a5 mirror call failed"); return false; }
    return true;
}
static bool a5_finish(run_t & R, float T) {
    digest(E.ctx_dft, SB, "B", "dft", R.rows);
    std::vector<float> pend(g_hB.begin() + size_t(16) * E.n_embd_h, g_hB.begin() + size_t(17) * E.n_embd_h);
    std::vector<uint8_t> ps(pend.size() * 4); memcpy(ps.data(), pend.data(), ps.size());
    common_speculative_set_state(g_spec, SB, ps);
    req_t rq; rq.name = "B"; rq.temp = T; rq.seed = 31;
    slot_t X; X.r = &rq; X.s = SB; X.n_past = S_B8.n + 17;
    for (int p = 0; p < X.n_past; ++p) X.toks.push_back(tok_at(OFF_B, p));
    X.sampled = tok_at(OFF_B, X.n_past);
    common_speculative_begin(g_spec, SB, X.toks);
    std::vector<slot_t *> st = { &X };
    sp_drafts(R, st, false);
    { std::vector<uint8_t> s2; common_speculative_get_state(g_spec, SB, s2); std::vector<float> v(s2.size() / 4); memcpy(v.data(), s2.data(), v.size() * 4); R.rows["B|P.pre"] = v; }
    return true;
}
static void group_a5() {
    if (!g_spec || !a5_prep()) return;
    for (float T : E.o.temps) {
        const std::string name = "a5.T" + ffmt(T);
        if (!want(name)) continue;
        OUT("CASE %s (V7I-14: fixed target h per position, only the mirror segmentation changes; %s)\n", name.c_str(),
            E.o.batched ? "BATCHED: [A5 B17] in one call" : "2-iso emulation");
        auto setup = [](run_t & R) { (void) R; return load_state(SB, S_B8) && load_state(SA, S_A8); };
        auto mk = [&](std::vector<std::vector<std::tuple<llama_seq_id, int, int>>> calls) {
            return [calls, setup, T](run_t & R) {
                if (!setup(R)) return false;
                for (const auto & c : calls) if (!a5_mirror(R, c)) return false;
                return a5_finish(R, T);
            };
        };
        run_t ref, ref2;
        const auto ref_fn = mk({ { { SB, 0, 17 } } });
        if (!run_variant(name + ".ref", ref_fn, ref) || !run_variant(name + ".ref2", ref_fn, ref2)) continue;
        compare(name + " ref~ref2", "ctl", ref.rows, ref2.rows);
        witness_check(name + ".ref store-only mirror, output-type draft", ref.n_mirror_attn == 0 && ref.n_draft_calls == 1 && ref.n_draft_noattn == 0,
                      "mirror calls with attention " + std::to_string(ref.n_mirror_attn) + ", draft calls " + std::to_string(ref.n_draft_calls) + " without attention " +
                      std::to_string(ref.n_draft_noattn));
        struct av { std::string tag, ch; std::vector<std::vector<std::tuple<llama_seq_id, int, int>>> iso, bat; };
        const std::vector<av> vs = {
            { "A5-then-B17", "a5", { { { SA, 0, 5 } }, { { SB, 0, 17 } } }, { { { SA, 0, 5 }, { SB, 0, 17 } } } },
            { "B17-then-A5", "a5", { { { SB, 0, 17 } }, { { SA, 0, 5 } } }, { { { SB, 0, 17 }, { SA, 0, 5 } } } },
            { "B8-B9 (own segmentation, RM1)", "x-a5-own", { { { SB, 0, 8 } }, { { SB, 8, 9 } } }, { { { SB, 0, 8 } }, { { SB, 8, 9 } } } },
        };
        for (const auto & v : vs) {
            run_t r;
            if (!run_variant(name + "." + v.tag, mk(E.o.batched ? v.bat : v.iso), r)) continue;
            compare(name + " " + v.tag, v.ch, ref.rows, r.rows);
            witness_check(name + "." + v.tag + " store-only mirror, output-type draft", r.n_mirror_attn == 0 && r.n_draft_noattn == 0, "mirror calls with attention " +
                          std::to_string(r.n_mirror_attn) + ", draft calls without attention " + std::to_string(r.n_draft_noattn));
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------- verdict
static int finish() {
    std::map<std::string, std::pair<int, int>> ch, info;
    int n_ctl_bad = 0, n_sanity_bad = 0;
    for (const auto & c : g_checks) {
        if (c.info) { info[c.channel].first++; info[c.channel].second += !c.equal; continue; }
        if (c.channel == "ctl") { n_ctl_bad += !c.equal; continue; }
        if (c.channel == "sanity") { n_sanity_bad += c.equal; continue; }
        if (c.channel == "witness") continue;
        ch[c.channel].first++;
        ch[c.channel].second += !c.equal;
    }
    const long unrouted = g_sh.unrouted ? g_sh.unrouted() : 0;
    OUT("\nSUMMARY (%s)\n", E.o.fv ? "fixture-validity mode: every check printed EQUAL / DIFF, the run itself must be valid" : "contract mode: every counted check must be equal");
    bool pass = true;
    for (const auto & [k, v] : ch) {
        const bool neutral = k.rfind("neutral", 0) == 0;
        const bool ok = E.o.fv ? true : v.second == 0;
        pass = pass && ok;
        OUT("  %-16s checks %3d  differ %3d  %-24s %s\n", k.c_str(), v.first, v.second, E.o.fv ? "reported" : (neutral ? "must be equal (neutral)" : "must be equal"), E.o.fv ? "-" : (ok ? "PASS" : "FAIL"));
    }
    for (const auto & [k, v] : info) OUT("  %-16s checks %3d  differ %3d  %-24s INFO\n", k.c_str(), v.first, v.second, "information only");
    OUT("  ctl              bad %d  %s\n", n_ctl_bad, n_ctl_bad ? "INVALID (run-to-run differences)" : "ok");
    OUT("  sanity           bad %d  %s\n", n_sanity_bad, g_sh.present ? (n_sanity_bad ? "INVALID (a layout variant did not change the layout)" : "ok") : "n/a (no shim)");
    OUT("  witness          bad %d  %s\n", g_witness_bad, g_witness_bad ? "INVALID (a required dispatch / event witness is missing)" : "ok");
    if (g_sh.present) {
        long c[16] = {};
        if (g_sh.counts16) g_sh.counts16(c);
        OUT("  shim             %s tgt_attn %ld dft_attn %ld dz_ops %ld dz_mismatch %ld mut_frow %ld mut_aq %ld xchk_ops %ld xchk_diff %ld unrouted %ld sel_ops %ld sel_changed %ld cert %ld ub %ld plainfa %ld f16_gt16 %ld refused %ld\n",
            g_sh.route ? "route" : "cut", c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7], c[8], c[9], c[10], c[11], c[12], c[13], c[14], c[15]);
        OUT("  shim classes     %s\n", g_sh.classes ? g_sh.classes() : "");
        if (g_sh.route) {
            const bool mut = getenv("ISOSHIM_MUT") && *getenv("ISOSHIM_MUT");
            if (c[3] != 0) { OUT("  DZ LIST MISMATCH %ld tokens (position-built list != picks list)\n", c[3]); g_witness_bad++; }
            if (c[7] != 0) { OUT("  XCHK DIFF %ld values (form != Om)\n", c[7]); g_witness_bad++; }
            if (!mut && c[10] != 0) { OUT("  SEL changed %ld scores\n", c[10]); }
            (void) mut;
        }
    }
    if (!E.o.crit.empty() && g_sh.rc_counts) {
        long c[16] = {};
        g_sh.rc_counts(c);
        OUT("  crit %-6s      gmode_lines %ld routecrit %ld rc_calls %ld att_ops %ld roles %ld unclassified %ld h2u_active %ld h2u_raw %ld u2c_active %ld u2c_raw %ld "
            "padonly %ld own_ops %ld own_fail %ld pscore %ld host_graphs %ld host_dupname %ld gm_calls %ld\n", E.o.crit.c_str(), g_gm_lines, c[13], c[0], c[15], c[1], c[2], c[3],
            c[4], c[5], c[6], c[7], c[8], c[9], c[10], c[11], c[12], c[14]);
    }
    OUT("  harness errors   %d\n", g_harness_err);
    const bool route_bad = g_sh.present && g_sh.route && unrouted > 0;
    if (route_bad) OUT("  ROUTING FAILURES %ld (QSA attention ops not routed / refused)\n", unrouted);
    if (g_harness_err || n_ctl_bad || n_sanity_bad || route_bad || g_witness_bad) { OUT("RESULT ERROR\n"); return 2; }
    if (ch.empty()) { OUT("RESULT ERROR (no checks ran)\n"); return 2; }
    OUT("RESULT %s\n", E.o.fv ? "VALID" : (pass ? "PASS" : "FAIL"));
    return pass ? 0 : 1;
}

static std::vector<std::string> parse_strs(const std::string & s) {
    std::vector<std::string> r; std::stringstream ss(s); std::string x;
    while (std::getline(ss, x, ',')) if (!x.empty()) r.push_back(x);
    return r;
}

int main(int argc, char ** argv) {
    opts_t & o = E.o;
    for (int i = 1; i < argc; i++) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string { if (i + 1 >= argc) { fprintf(stderr, "missing value for %s\n", a.c_str()); exit(2); } return argv[++i]; };
        if (a == "-m") o.model = next();
        else if (a == "--corpus") o.corpus = next();
        else if (a == "--shortlist") o.shortlist = next();
        else if (a == "--shortlist-n") o.shortlist_n = std::stoi(next());
        else if (a == "--log") o.log_path = next();
        else if (a == "--rows") o.rows_path = next();
        else if (a == "--ctx") o.n_ctx = std::stoi(next());
        else if (a == "--groups") o.groups = parse_strs(next());
        else if (a == "--fv") o.fv = true;
        else if (a == "--batched") o.batched = true;
        else if (a == "--attr") o.attr = true;
        else if (a == "--step-digest") o.step_digest = true;
        else if (a == "--pmin") o.pmin = std::stof(next());
        else if (a == "--nmax") o.nmax = std::stoi(next());
        else if (a == "--temps") { o.temps.clear(); for (auto & s : parse_strs(next())) o.temps.push_back(std::stof(s)); }
        else if (a == "--slots") { o.slots.clear(); for (auto & s : parse_strs(next())) o.slots.push_back(std::stoi(s)); }
        else if (a == "--only") o.only = next();
        else if (a == "--crit") { o.crit = next(); if (o.crit != "x12" && o.crit != "route") { fprintf(stderr, "--crit x12|route\n"); return 2; } }
        else { fprintf(stderr, "unknown option %s\n", a.c_str()); return 2; }
    }
    if (o.model.empty() || o.corpus.empty() || o.shortlist.empty() || o.groups.empty()) {
        fprintf(stderr, "usage: test-qwen4-isoc -m MODEL --corpus FILE --shortlist FILE --groups cut,frag,deep,ckpt,cob,spec,a5,pmin [--fv] [--batched] [--pmin P] ...\n");
        return 2;
    }
    { void * prime[1]; backtrace(prime, 1); }
    signal(SIGABRT, fatal_sig);
    signal(SIGSEGV, fatal_sig);
    if (!o.log_path.empty()) g_log = fopen(o.log_path.c_str(), "w");
    if (!o.rows_path.empty()) g_rows = fopen(o.rows_path.c_str(), "w");
    { const char * w = getenv("GGML_DISPATCH_WITNESS"); g_wit = w != nullptr && strcmp(w, "1") == 0; }
    llama_log_set(log_cb, nullptr);
    llama_backend_init();
    shim_load();

    common_params & p = E.params;
    p.model.path = o.model;
    p.n_ctx = o.n_ctx;
    p.n_batch = 2048;
    p.n_ubatch = 1024;
    p.n_parallel = 4;
    p.kv_unified = true;
    p.cache_type_k = GGML_TYPE_Q8_0;
    p.cache_type_v = GGML_TYPE_Q8_0;
    p.n_gpu_layers = 999;
    p.no_host = true;
    p.fit_params = false;
    p.warmup = false;
    p.n_outputs_max = 128;
    p.n_outputs_max_per_seq = 128;
    p.sampling.backend_sampling = false;
    postprocess_cpu_params(p.cpuparams, nullptr);
    postprocess_cpu_params(p.cpuparams_batch, &p.cpuparams);
    postprocess_cpu_params(p.speculative.draft.cpuparams, &p.cpuparams);
    postprocess_cpu_params(p.speculative.draft.cpuparams_batch, &p.cpuparams_batch);
    p.speculative.types = { COMMON_SPECULATIVE_TYPE_DRAFT_MTP };
    p.speculative.draft.n_max = o.nmax;
    p.speculative.draft.p_min = o.pmin;
    p.speculative.draft.probabilistic = true;
    p.speculative.draft.shortlist = o.shortlist;
    p.speculative.draft.shortlist_n = o.shortlist_n;
    OUT("qwen4-iso8: model %s, ctx %d, groups", o.model.c_str(), o.n_ctx);
    for (auto & g : o.groups) OUT(" %s", g.c_str());
    OUT(", mode %s%s, n-max %d, p-min %.2f, shortlist %d, temps", o.fv ? "fixture-validity" : "contract", o.batched ? " BATCHED (K0 server form)" : " (2-iso harness emulation)", o.nmax, o.pmin, o.shortlist_n);
    for (float t : o.temps) OUT(" %.1f", t);
    OUT(", shim %s, GGML_KPERF_OFF=%s, ISOSHIM_MUT=%s, crit %s, ISOSHIM_ROUTECRIT=%s\n", g_sh.present ? (g_sh.route ? "route" : "cut") : "absent",
        getenv("GGML_KPERF_OFF") ? getenv("GGML_KPERF_OFF") : "", getenv("ISOSHIM_MUT") ? getenv("ISOSHIM_MUT") : "", o.crit.empty() ? "-" : o.crit.c_str(),
        getenv("ISOSHIM_ROUTECRIT") ? getenv("ISOSHIM_ROUTECRIT") : "");
    OUT("gmode source %s\n", g_sh.gm_take ? "shim" : (g_wit ? "dispatch-witness" : "none"));
    if (!o.crit.empty() && !g_sh.gm_take && !g_wit) { fprintf(stderr, "--crit needs GGML_DISPATCH_WITNESS=1 (or the old shim preloaded)\n"); return 2; }

    common_speculative_init_result_ptr spec_init;
    auto init = common_init_from_params(p);
    auto teardown = [&](int rc) -> int {
        g_in_td = true;
        OUT("TEARDOWN start (verdict rc %d)\n", rc);
        if (E.ctx_dft) llama_synchronize(E.ctx_dft);
        if (E.ctx) llama_synchronize(E.ctx);
        OUT("TEARDOWN synchronized target%s\n", E.ctx_dft ? " and draft" : "");
        if (g_spec) { common_speculative_free(g_spec); g_spec = nullptr; }
        OUT("TEARDOWN speculative state freed\n");
        p.speculative.draft.ctx_tgt = nullptr;
        p.speculative.draft.ctx_dft = nullptr;
        E.ctx_dft = nullptr;
        spec_init.reset();
        OUT("TEARDOWN draft context freed\n");
        E.ctx = nullptr; E.model = nullptr; E.vocab = nullptr;
        init.reset();
        OUT("TEARDOWN target context and model freed\n");
        llama_backend_free();
        OUT("TEARDOWN backend freed; library WARN/ERROR lines during teardown: %d (text in full.log)\n", g_td_warn);
        if (g_wit) OUT("DISPATCH_WITNESS lines: cuda %ld (lost %ld), other %ld\n", g_wit_cuda, g_wit_lost, g_wit_other);
        if (g_sh.report) fprintf(stderr, "%s\n", g_sh.report());
        llama_log_set(log_cb_late, nullptr);
        if (g_rows) { FILE * f = g_rows; g_rows = nullptr; fclose(f); }
        if (g_log) { FILE * f = g_log; g_log = nullptr; fclose(f); }
        printf("TEARDOWN library log rebound to stderr (WARN/ERROR only), files closed\nEXIT rc=%d\n", rc);
        fflush(stdout);
        return rc;
    };
    E.model = init->model();
    E.ctx = init->context();
    if (!E.model || !E.ctx) { harness_error("model or context failed to load"); return teardown(finish()); }
    E.vocab = llama_model_get_vocab(E.model);
    E.n_vocab = llama_vocab_n_tokens(E.vocab);
    E.n_embd_h = llama_model_n_embd_out(E.model);
    {
        common_params pd = common_base_params_to_speculative(p);
        spec_init = common_speculative_init_from_params(pd, E.model, E.ctx);
        E.ctx_dft = spec_init ? spec_init->context() : nullptr;
        if (!E.ctx_dft) { harness_error("no MTP draft context"); return teardown(finish()); }
        p.speculative.draft.ctx_tgt = E.ctx;
        p.speculative.draft.ctx_dft = E.ctx_dft;
        g_spec = common_speculative_init(p.speculative, 4);
        if (!g_spec) { harness_error("common_speculative_init failed"); return teardown(finish()); }
    }
    OUT("loaded in %.1f s, n_vocab %d, h row %d floats\n", tnow(), E.n_vocab, E.n_embd_h);
    {
        std::ifstream f(o.corpus, std::ios::binary);
        std::string s((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        const int n = -llama_tokenize(E.vocab, s.c_str(), (int32_t) s.size(), nullptr, 0, false, true);
        E.corpus.resize(n);
        llama_tokenize(E.vocab, s.c_str(), (int32_t) s.size(), E.corpus.data(), n, false, true);
        OUT("corpus %s: %zu tokens (real text)\n", o.corpus.c_str(), E.corpus.size());
    }
    std::set<std::string> G(o.groups.begin(), o.groups.end());
    std::map<int, seqstate> m;
    bool ok = true;
    const bool need_b8 = G.count("cut") || G.count("frag") || G.count("ckpt") || G.count("cob") || G.count("spec") || G.count("a5");
    const bool need_a = G.count("deep") || G.count("ckpt") || G.count("cob") || G.count("spec") || G.count("a5");
    const bool need_s = G.count("frag") || G.count("ckpt");
    if (need_b8) { m.clear(); ok = ok && prefill(SB, OFF_B, { 8192 }, m); if (ok) S_B8 = m[8192]; }
    if (need_a) {
        m.clear();
        std::vector<int> at = { 8192 };
        if (o.deep_a > 8192 && (G.count("deep") || G.count("ckpt"))) at.push_back(o.deep_a);
        ok = ok && prefill(SA, OFF_A, at, m);
        if (ok) { S_A8 = m[8192]; S_A16 = m[at.back()]; }
    }
    if (need_s) { m.clear(); ok = ok && prefill(SX, OFF_S, { 2048, 3072 }, m); if (ok) { S_S2 = m[2048]; S_S3 = m[3072]; } }
    if (!ok) return teardown(finish());
    for (const auto & g : o.groups) {
        if (g == "cut") group_cut();
        else if (g == "frag") group_frag();
        else if (g == "deep") group_deep();
        else if (g == "ckpt") group_ckpt();
        else if (g == "cob") group_cob();
        else if (g == "spec") group_spec();
        else if (g == "pmin") group_pmin();
        else if (g == "a5") group_a5();
        else harness_error("unknown group " + g);
    }
    return teardown(finish());
}
