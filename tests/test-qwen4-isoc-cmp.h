// test-qwen4-isoc-cmp.h: the host-only helpers of test-qwen4-isoc (row / state comparison, own lists, HIP graph mode letters).
// Plain C++ (no HIP), so the comparison logic is testable without a GPU.
#pragma once

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <string>
#include <vector>

// one comparison of two int32 tables: entries compared, entries that differ (split by whether one of the two values is a padding /
// sentinel value, i.e. outside [0, n_valid)), and the first two differing entries with both values
struct ic_cmp_t {
    long n = 0, n_diff = 0, n_diff_valid = 0, n_diff_pad = 0;
    long idx[2] = { -1, -1 };
    int32_t a[2] = { 0, 0 }, b[2] = { 0, 0 };
    bool size_mismatch = false;
};

inline ic_cmp_t ic_cmp_i32(const std::vector<int32_t> & a, const std::vector<int32_t> & b, int32_t n_valid) {
    ic_cmp_t c;
    if (a.size() != b.size()) c.size_mismatch = true;
    const size_t n = a.size() < b.size() ? a.size() : b.size();
    c.n = long(n);
    int k = 0;
    for (size_t i = 0; i < n; ++i) {
        if (a[i] == b[i]) continue;
        c.n_diff++;
        const bool pad = a[i] < 0 || a[i] >= n_valid || b[i] < 0 || b[i] >= n_valid;
        if (pad) c.n_diff_pad++; else c.n_diff_valid++;
        if (k < 2) { c.idx[k] = long(i); c.a[k] = a[i]; c.b[k] = b[i]; ++k; }
    }
    return c;
}

inline bool ic_equal(const ic_cmp_t & c) { return !c.size_mismatch && c.n_diff == 0; }

// "n=<entries> diff=<n> (valid <n> pad <n>) first=[i:a/b,i:a/b]" (sizes printed when they differ)
inline std::string ic_fmt(const ic_cmp_t & c) {
    char b[256];
    std::snprintf(b, sizeof(b), "n=%ld diff=%ld(valid %ld pad %ld)%s first=[%ld:%d/%d,%ld:%d/%d]", c.n, c.n_diff, c.n_diff_valid, c.n_diff_pad,
                  c.size_mismatch ? " SIZE-MISMATCH" : "", c.idx[0], c.a[0], c.b[0], c.idx[1], c.a[1], c.b[1]);
    return b;
}

// the host name of a scheduler input copy "<backend>#<name>#<copy>" (ggml_backend_sched tensor_copy), "" when the name has another form
inline std::string ic_host_name(const char * copy_name) {
    const char * a = std::strchr(copy_name, '#');
    if (!a) return "";
    const char * b = std::strrchr(copy_name, '#');
    if (b == a) return "";
    return std::string(a + 1, size_t(b - a - 1));
}

// the own list of ONE sequence in position order from a pool table (kpool members per pool; a pool whose first member is outside
// [0, n_kv) is padding) and the live tails of the last token (tail row of token T-1, n_tail entries, newest first); returns "" when
// the list is a consistent single-sequence layout, else the reason with the two conflicting entries (the first two columns that name
// the same cell)
struct ic_own_t {
    std::vector<int32_t> col;
    int n_pool_real = 0;
    std::string why;
};
inline ic_own_t ic_own_list(const std::vector<int32_t> & pool, int kpool, int n_pool, const std::vector<int32_t> & tail, int n_tail, int T, int n_kv) {
    ic_own_t L;
    for (int ip = 0; ip < n_pool; ++ip) {
        const int32_t c = pool[size_t(ip) * kpool];
        if (c < 0 || c >= n_kv) continue;
        L.n_pool_real++;
    }
    for (int ip = 0; ip < L.n_pool_real; ++ip) for (int m = 0; m < kpool; ++m) {
        const int32_t c = pool[size_t(ip) * kpool + m];
        if (c < 0 || c >= n_kv) { L.why = "pool member outside the window / padded pool inside (pool " + std::to_string(ip) + " member " + std::to_string(m) + ")"; return L; }
        L.col.push_back(c);
    }
    const int tl = T - 1;
    std::vector<int32_t> tc;
    for (int k = 0; k < n_tail; ++k) { const int32_t c = tail[size_t(tl) * n_tail + k]; if (c >= 0 && c < n_kv) tc.push_back(c); }
    for (int k = int(tc.size()) - 1; k >= 0; --k) L.col.push_back(tc[k]);
    std::map<int32_t, int> seen;
    for (int j = 0; j < int(L.col.size()); ++j) {
        auto it = seen.find(L.col[j]);
        if (it != seen.end()) {
            const int j0 = it->second;
            auto where = [&](int j) {
                const int np = L.n_pool_real * kpool;
                return j < np ? "pool " + std::to_string(j / kpool) + " member " + std::to_string(j % kpool) : "tail " + std::to_string(j - np);
            };
            L.why = "duplicate cell " + std::to_string(L.col[j]) + " at column " + std::to_string(j0) + " (" + where(j0) + ") and column " + std::to_string(j) + " (" + where(j) + ")";
            return L;
        }
        seen[L.col[j]] = j;
    }
    return L;
}

// =====================================================================================================================================
// Helpers for comparing rows, recording HIP graph modes and checking operands.
// isocrit-selftest exercises these helpers on the host.
// =====================================================================================================================================
#include <algorithm>
#include <array>

// ---------------------------------------------------------------------------------------------------------- X12 row comparison
// A key "<who>|<rest>" belongs to class <rest> for S.* keys and to the first letter of <rest> otherwise. The comparison walks the
// UNION of both key sets (checking reference keys alone would miss additional keys); an empty vector is
// not a key (a side whose vector is empty does not have the key); a key that no side has with data is counted as EMPTY (no evidence,
// never equal); keys that contain one of the `excl` substrings are not compared here (counted apart, e.g. "|S.x2." = point 2, which
// the restore-integrity channel compares).
using ic_rowset = std::map<std::string, std::vector<float>>;
struct ic_cls_t {
    long n_union = 0, n_ref = 0, n_exp = 0, n_diff = 0, n_missing = 0, n_extra = 0, n_empty = 0;
    std::string first;   // the first problem key of the class (diff / missing / extra), "" when none
    bool bad() const { return n_diff + n_missing + n_extra > 0; }
};
struct ic_rowcmp_t {
    std::map<std::string, ic_cls_t> cls;
    long n_keys = 0, n_excluded = 0;
};
inline std::string ic_kclass(const std::string & k) {
    const size_t b = k.find('|');
    const std::string r = b == std::string::npos ? k : k.substr(b + 1);
    if (r.empty()) return "?";
    if (r[0] == 'S') return r;
    return r.substr(0, 1);
}
// the first differing position of a per-position section (triples pos, h0, h1), "" when not such a section
inline std::string ic_first_pos(const std::vector<float> & x, const std::vector<float> & y) {
    if (x.size() < 3 || x.size() % 3 != 0) return "";
    const size_t m = std::min(x.size(), y.size());
    std::string f;
    for (size_t i = 0; i + 2 < m; i += 3) if (std::memcmp(&x[i], &y[i], 12) != 0) { int32_t p; std::memcpy(&p, &x[i], 4); f = "@pos" + std::to_string(p); break; }
    if (x.size() != y.size()) f += "(cells " + std::to_string(x.size() / 3) + " vs " + std::to_string(y.size() / 3) + ")";
    return f;
}
inline ic_rowcmp_t ic_compare_rows(const ic_rowset & a, const ic_rowset & b, const std::string & who, const std::vector<std::string> & excl) {
    ic_rowcmp_t R;
    std::vector<std::string> keys;
    for (const auto & kv : a) keys.push_back(kv.first);
    for (const auto & kv : b) if (!a.count(kv.first)) keys.push_back(kv.first);
    std::sort(keys.begin(), keys.end());
    for (const std::string & k : keys) {
        if (!who.empty() && k.rfind(who + "|", 0) != 0) continue;
        bool ex = false;
        for (const auto & e : excl) if (!e.empty() && k.find(e) != std::string::npos) { ex = true; break; }
        if (ex) { R.n_excluded++; continue; }
        R.n_keys++;
        ic_cls_t & c = R.cls[ic_kclass(k)];
        c.n_union++;
        const auto ia = a.find(k), ib = b.find(k);
        const bool pa = ia != a.end() && !ia->second.empty(), pb = ib != b.end() && !ib->second.empty();
        c.n_ref += pa; c.n_exp += pb;
        if (!pa && !pb) { c.n_empty++; continue; }
        if (pa && !pb) { c.n_missing++; if (c.first.empty()) c.first = k + "(missing)"; continue; }
        if (!pa && pb) { c.n_extra++; if (c.first.empty()) c.first = k + "(extra)"; continue; }
        const auto & x = ia->second, & y = ib->second;
        if (x.size() != y.size() || std::memcmp(x.data(), y.data(), x.size() * 4) != 0) {
            c.n_diff++;
            if (c.first.empty()) { const std::string cl = ic_kclass(k); c.first = k + ((cl.rfind("S.", 0) == 0 || cl == "U") ? ic_first_pos(x, y) : ""); }
        }
    }
    return R;
}

// ---------------------------------------------------------------------------------------------------------- HIP graph modes (GM)
// One PIECE = one graph-compute call the shim makes into the real library (the shim splits a routed ROCm call into pieces). The shim
// keeps a thread-local piece record while the real call runs; every interposed HIP call made on that thread is recorded on it, counted
// only when the call returned hipSuccess (failures are counted apart). A CHUNK is one capture -> end -> instantiate / update -> launch
// sequence, or one graph launch without a capture (replay). Kernel launches are "captured" between a successful BeginCapture and the
// EndCapture of the piece, else "direct". Letters (no precedence over mixed events, no causality):
//   chunk: C = captured + instantiated (an update that failed before the instantiate is allowed and shown) + launched; U = captured +
//          updated + launched; R = launched without a capture; ? = anything else (a failure, an unterminated chunk, a second launch)
//   piece: N = no observed HIP graph call and no kernel launch; D = direct kernel launches only; C / U / R = every chunk that letter and
//          no direct launch; M = chunks of several letters, or chunks and direct launches; ? = a ? chunk, a failed kernel launch or an
//          orphan event (an instantiate / update / end outside a chunk)
//   call:  the set of piece letters without N: one letter -> that letter, several -> MIXED; any ? -> ?; only N pieces -> N; "+N<k>"
//          names k pieces without an observed call next to another summary.
enum ic_gm_ev { IC_GM_CAP, IC_GM_END, IC_GM_INST, IC_GM_UPD, IC_GM_GLAUNCH, IC_GM_KLAUNCH };
struct ic_gm_chunk { int cap = 0, end = 0, inst = 0, upd_ok = 0, upd_fail = 0, launch = 0, fail = 0; long kc = 0; };
struct ic_gm_piece {
    std::vector<ic_gm_chunk> chunks;
    ic_gm_chunk cur;
    bool has_cur = false, capturing = false, finished = false;
    long k_direct = 0, k_fail = 0, orphan = 0;
};
inline void ic_gm_event(ic_gm_piece & p, ic_gm_ev e, bool ok) {
    switch (e) {
        case IC_GM_CAP:
            if (p.has_cur) { p.cur.fail++; p.chunks.push_back(p.cur); }   // a new capture while a chunk is open: the open one is broken
            p.cur = ic_gm_chunk{}; p.has_cur = true; p.capturing = ok;
            if (ok) p.cur.cap = 1; else p.cur.fail++;
            break;
        case IC_GM_END:
            if (!p.has_cur) { p.orphan++; break; }
            p.capturing = false;
            if (ok) p.cur.end++; else p.cur.fail++;
            break;
        case IC_GM_INST:
            if (!p.has_cur || p.capturing) { p.orphan++; break; }
            if (ok) p.cur.inst++; else p.cur.fail++;
            break;
        case IC_GM_UPD:
            if (!p.has_cur || p.capturing) { p.orphan++; break; }
            if (ok) p.cur.upd_ok++; else p.cur.upd_fail++;
            break;
        case IC_GM_GLAUNCH:
            if (p.has_cur && p.capturing) { p.cur.fail++; break; }      // a graph launch inside a capture
            if (p.has_cur) { if (ok) p.cur.launch++; else p.cur.fail++; p.chunks.push_back(p.cur); p.has_cur = false; break; }
            { ic_gm_chunk r; if (ok) r.launch = 1; else r.fail = 1; p.chunks.push_back(r); }
            break;
        case IC_GM_KLAUNCH:
            if (!ok) { p.k_fail++; break; }
            if (p.has_cur && p.capturing) p.cur.kc++; else p.k_direct++;
            break;
    }
}
inline void ic_gm_finish(ic_gm_piece & p) {
    if (p.finished) return;
    if (p.has_cur) { p.cur.fail++; p.chunks.push_back(p.cur); p.has_cur = false; }
    p.finished = true;
}
inline char ic_gm_chunk_letter(const ic_gm_chunk & c) {
    if (c.fail) return '?';
    const bool cap = c.cap == 1 && c.end == 1;
    if (cap && c.launch == 1 && c.inst == 1 && c.upd_ok == 0 && c.upd_fail <= 1) return 'C';
    if (cap && c.launch == 1 && c.upd_ok == 1 && c.inst == 0 && c.upd_fail == 0) return 'U';
    if (c.cap == 0 && c.end == 0 && c.inst == 0 && c.upd_ok == 0 && c.upd_fail == 0 && c.launch == 1 && c.kc == 0) return 'R';
    return '?';
}
inline char ic_gm_piece_letter(const ic_gm_piece & p0) {
    ic_gm_piece p = p0;
    ic_gm_finish(p);
    if (p.k_fail || p.orphan) return '?';
    if (p.chunks.empty()) return p.k_direct ? 'D' : 'N';
    char l = 0;
    for (const auto & c : p.chunks) {
        const char x = ic_gm_chunk_letter(c);
        if (x == '?') return '?';
        if (!l) l = x; else if (l != x) l = 'M';
    }
    if (p.k_direct) return 'M';
    return l;
}
// "R(ch=R)", "C(ch=C,kc=14)", "D(kd=9)", "N()", "M(ch=CR,kd=2)", "?(ch=?,f=1)": the letter and its non-zero counts
inline std::string ic_gm_piece_str(const ic_gm_piece & p0) {
    ic_gm_piece p = p0;
    ic_gm_finish(p);
    std::string s(1, ic_gm_piece_letter(p));
    std::string in;
    auto add = [&](const std::string & k, long v) { if (v) { if (!in.empty()) in += ","; in += k + "=" + std::to_string(v); } };
    if (!p.chunks.empty()) { in += "ch="; for (const auto & c : p.chunks) in += ic_gm_chunk_letter(c); }
    long kc = 0, uf = 0, f = 0;
    for (const auto & c : p.chunks) { kc += c.kc; uf += c.upd_fail; f += c.fail; }
    add("kc", kc); add("kd", p.k_direct); add("uf", uf); add("f", f); add("kf", p.k_fail); add("orphan", p.orphan);
    return s + "(" + in + ")";
}
inline std::string ic_gm_call_str(const std::vector<ic_gm_piece> & ps) {
    std::string set, list;
    int n_n = 0;
    bool q = false;
    for (const auto & p : ps) {
        const char l = ic_gm_piece_letter(p);
        if (l == 'N') { n_n++; continue; }
        if (l == '?') q = true;
        if (set.find(l) == std::string::npos) set += l;
    }
    std::string sum = q ? "?" : set.empty() ? "N" : (set.size() == 1 && set[0] != 'M') ? set : "MIXED";
    if (n_n && sum != "N") sum += "+N" + std::to_string(n_n);
    // run-length list of the piece strings
    for (size_t i = 0; i < ps.size();) {
        const std::string s = ic_gm_piece_str(ps[i]);
        size_t j = i + 1;
        while (j < ps.size() && ic_gm_piece_str(ps[j]) == s) ++j;
        if (!list.empty()) list += ",";
        list += s + (j - i > 1 ? "x" + std::to_string(j - i) : "");
        i = j;
    }
    return sum + "[" + list + "]";
}

// ---------------------------------------------------------------------------------------------------------- operand helpers
// The region a view reads inside its root: offset = view data - root data, extent = view bytes; refused when the view is not
// contiguous, lies outside the root or is not element aligned.
struct ic_region { long off = -1, ext = -1; std::string why; bool ok() const { return why.empty(); } };
inline ic_region ic_view_region(long off, long ext, long root_bytes, int esz, bool contiguous) {
    ic_region r; r.off = off; r.ext = ext;
    if (!contiguous) r.why = "noncontiguous";
    else if (esz <= 0 || off < 0 || ext <= 0 || off % esz || ext % esz) r.why = "misaligned";
    else if (off + ext > root_bytes) r.why = "outside-root";
    return r;
}
// normalized active tuples of one semantic operand (sorted): padding / sentinel entries are dropped, so two tables with the same
// tuples differ only in padding ("pad-only": never causal evidence)
using ic_tuples = std::vector<std::array<int32_t, 3>>;
inline void ic_tsort(ic_tuples & t) { std::sort(t.begin(), t.end()); }
// pool table [kpool, n_pool]: a pool is real when its first member is in [0, n_kv); every member of a real pool is a tuple (a member
// outside the window is kept as -1, so it stays visible)
inline ic_tuples ic_tuples_pool(const int32_t * v, int kpool, int n_pool, int n_kv) {
    ic_tuples t;
    for (int i = 0; i < n_pool; ++i) {
        const int32_t c0 = v[size_t(i) * kpool];
        if (c0 < 0 || c0 >= n_kv) continue;
        for (int m = 0; m < kpool; ++m) { const int32_t c = v[size_t(i) * kpool + m]; t.push_back({ i, m, (c >= 0 && c < n_kv) ? c : -1 }); }
    }
    ic_tsort(t);
    return t;
}
// tail table [n_tail, T]: (token, slot, cell) for every cell in [0, n_kv)
inline ic_tuples ic_tuples_tail(const int32_t * v, int n_tail, int T, int n_kv) {
    ic_tuples t;
    for (int j = 0; j < T; ++j) for (int k = 0; k < n_tail; ++k) { const int32_t c = v[size_t(j) * n_tail + k]; if (c >= 0 && c < n_kv) t.push_back({ j, k, c }); }
    ic_tsort(t);
    return t;
}
// pool cells [n]: (pool, cell, 0) for cells in [0, n_cells)
inline ic_tuples ic_tuples_cells(const int32_t * v, int n, int n_cells) {
    ic_tuples t;
    for (int i = 0; i < n; ++i) if (v[i] >= 0 && v[i] < n_cells) t.push_back({ i, v[i], 0 });
    ic_tsort(t);
    return t;
}
// compact pool range [2, T]: (token, p0, nv) for every token
inline ic_tuples ic_tuples_range(const int32_t * v, int T) {
    ic_tuples t;
    for (int j = 0; j < T; ++j) t.push_back({ j, v[2 * size_t(j)], v[2 * size_t(j) + 1] });
    ic_tsort(t);
    return t;
}
// F16 pool mask [n_pool, T]: (token, pool, 0) for a visible entry (+0 / -0); a value that is neither 0 nor -inf is kept with its bits
inline ic_tuples ic_tuples_mask_f16(const uint16_t * v, int n_pool, int T) {
    ic_tuples t;
    for (int j = 0; j < T; ++j) for (int i = 0; i < n_pool; ++i) {
        const uint16_t h = v[size_t(j) * n_pool + i];
        if (h == 0x0000 || h == 0x8000) t.push_back({ j, i, 0 });
        else if (h != 0xFC00) t.push_back({ j, i, int32_t(h) | 0x10000 });
    }
    ic_tsort(t);
    return t;
}
// every entry is active (pool_slot codes)
inline ic_tuples ic_tuples_all(const int32_t * v, int n) {
    ic_tuples t;
    for (int i = 0; i < n; ++i) t.push_back({ i, v[i], 0 });
    return t;
}
// raw comparison of two byte regions by element (esz bytes) and of their tuples: "pad-only" = raw differences with equal tuples
struct ic_rcmp {
    long n = 0, d = 0, nt_a = 0, nt_b = 0, first = -1;
    bool size_mismatch = false, act_equal = true;
    bool pad_only() const { return (d > 0 || size_mismatch) && act_equal; }
    bool active() const { return !act_equal; }
};
inline ic_rcmp ic_region_cmp(const std::vector<uint8_t> & a, const std::vector<uint8_t> & b, int esz, const ic_tuples & ta, const ic_tuples & tb) {
    ic_rcmp c;
    c.size_mismatch = a.size() != b.size();
    const size_t n = std::min(a.size(), b.size()) / size_t(esz);
    c.n = long(n);
    for (size_t i = 0; i < n; ++i) if (std::memcmp(a.data() + i * esz, b.data() + i * esz, size_t(esz)) != 0) { if (c.first < 0) c.first = long(i); c.d++; }
    c.nt_a = long(ta.size()); c.nt_b = long(tb.size());
    c.act_equal = ta == tb;
    return c;
}
// FNV-1a 64 over int32 little-endian bytes (the own-list hash; the judge computes the same in Python)
inline uint64_t ic_fnv_i32(const std::vector<int32_t> & v) {
    uint64_t h = 0xcbf29ce484222325ull;
    for (int32_t x : v) { uint32_t u = uint32_t(x); for (int k = 0; k < 4; ++k) { h ^= (u >> (8 * k)) & 0xffu; h *= 0x100000001b3ull; } }
    return h;
}
// standard base64 (RFC 4648, with padding)
inline std::string ic_b64(const uint8_t * p, size_t n) {
    static const char * T = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string s;
    s.reserve((n + 2) / 3 * 4);
    size_t i = 0;
    for (; i + 2 < n; i += 3) { const uint32_t w = (uint32_t(p[i]) << 16) | (uint32_t(p[i + 1]) << 8) | p[i + 2]; s += T[w >> 18]; s += T[(w >> 12) & 63]; s += T[(w >> 6) & 63]; s += T[w & 63]; }
    if (n - i == 1) { const uint32_t w = uint32_t(p[i]) << 16; s += T[w >> 18]; s += T[(w >> 12) & 63]; s += "=="; }
    else if (n - i == 2) { const uint32_t w = (uint32_t(p[i]) << 16) | (uint32_t(p[i + 1]) << 8); s += T[w >> 18]; s += T[(w >> 12) & 63]; s += T[(w >> 6) & 63]; s += '='; }
    return s;
}
// the pair of columns of the first duplicate cell in an own list from ic_own_list's reason ("duplicate cell C at column J0 (...) and
// column J1 (...)"), {-1, -1} when the reason is another one
inline std::array<long, 2> ic_dup_cols(const std::string & why) {
    std::array<long, 2> r = { -1, -1 };
    long c, a, b;
    if (std::sscanf(why.c_str(), "duplicate cell %ld at column %ld", &c, &a) == 2) {
        const size_t q = why.find(") and column ");
        if (q != std::string::npos && std::sscanf(why.c_str() + q + 13, "%ld", &b) == 1) { r[0] = a; r[1] = b; }
    }
    return r;
}
