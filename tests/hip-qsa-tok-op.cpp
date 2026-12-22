// Standalone gfx1103 GPU fixture for the op qwen4.qsa_tok (ggml-qwen4-qsa.h) in a one-op graph: the op made by its constructor,
// asked by supports_op of the HIP device and computed by ggml_backend_graph_compute, against the oracle Om of the hooks of the HIP
// backend on the own lists of the same inputs:
//   op:     per list mode x form x shape: SCORED (the picks of a selector: min(nv, n_top) distinct picks of the token's range in a
//           random order, the other slots fill: -1, pools of another sequence before the range, padded pools; one token with a pick
//           twice and one with a valid pick replaced by -1, both list faults) and ROWS_ONLY (no picks, every visible pool of the
//           range); the forms Form S, Yp1, Yb2, SW4, w2qBm, pwBm, gf4n; T 1, 2, 3, 4, 5, 16, 17, 64, 1024 (not past the owner's cells);
//           windows of 300, 4102 and 9000 cells; Q8_0 and F16 K / V; SCORED with the builder the selector takes for the shape and
//           with the other one. The inputs are made as llama-memory-hybrid-idx makes them: the owner's cells (rising, or a random
//           order of the window) give the ranks, a pool is 4 consecutive ranks, a token of rank r sees nv = (r + 1) / 4 pools from
//           the owner's first pool p0 (after the pools of another sequence: p0 > 0), tail slot k < (r + 1) % 4 holds the cell of rank
//           r - k, the slots after it the n_kv sentinel; the pool table padded as llama_kpool_pad pads it (members n_kv), n_top =
//           min(padded pools, 512), the list stride the chooser gives. ROWS_ONLY sets keep every token at most n_top pools.
//           The reference: the lists of ggml_backend_qwen4_qsa_tok_build_range (SCORED, the builder of the op) or _dz_build
//           (ROWS_ONLY) on the same inputs, then ggml_backend_qwen4_qsa_tok_attn form Om (twice, over two sentinels: equal bits,
//           else the set is INVALID). A call the contract of the form takes (form S: T <= 65535; the Y forms: T <= 256 and a stride
//           that is a multiple of 16 of at most 2304; w2qBm, pwBm: Q8_0; gf4n: Q8_0 and at most 4102 cells; the builders and the dz
//           list take every shape here) must be taken by supports_op and its output, over a sentinel, must be Om in bits; a call the
//           contract refuses must be refused by supports_op (never computed). The fault words of the reference lists and the op's
//           own fault words (the fault part of its workspace behind the output, qwen4.qsa_ws_alloc) equal the crafted ones exactly:
//           DUP | SHORT for token 0 and SHORT for token 1 of a SCORED set, 0 for every other token and in ROWS_ONLY. Both start as
//           a sentinel (the reference words in the inputs, the op's behind its output): a written word that differs is a FAIL, also
//           beside words left at the sentinel; words left at the sentinel and no wrong one are INVALID, as are the words of an op
//           whose workspace is not behind its output (the pool). The reference words are judged as soon as the lists are made,
//           before Om: an Om that refuses or is not stable makes only the forms and their faults INVALID.
//   refuse: ops that the plan of the launch refuses never reach a launch: supports_op false, and the plan's reason the one of the case
//           (form Om, unknown form ids, an unknown builder, an unknown mode, ROWS_ONLY with picks, SCORED without picks, a builder in
//           ROWS_ONLY, a scale that is not finite, a stride below the list capacity in both modes, n_top past 1024 for both builders,
//           kpool 5, 33 tail slots, a Y stride past 2304 and one that is not a multiple of 16, gf4n on 4103 cells); the op params
//           are set after the constructor where it would refuse them itself. The two base ops (one per mode) are taken (controls).
//           Each case and control is allocated on the device first (its own tensors in one buffer of the device's buffer type, the
//           op's inputs in buffers of that type), else INVALID: a refusal is never asked of tensors without memory.
// Lines: "PASS check[: detail]", "FAIL check: why", "INVALID check: why" (no evidence: an allocation, a hook that refused, Om not
// stable, fault words not written). Each part has a locked list of checks (part op: per set the reference faults and the 7 forms,
// per call the contract takes the op's faults, 2043; part refuse: the 2 controls and the 19 cases, 21): its line "part P: p passed,
// f failed, i invalid; n checks expected (locked n): m missing, u unexpected, r repeated -> OK|FAIL|INVALID" is OK only when every
// expected check has exactly one result and it is a PASS; FAIL for a FAIL, a check run twice or a check not in the list; else
// INVALID. The last line
// "hip-qsa-tok-op: OK|FAIL|INVALID (p passed, f failed, i invalid)" of the parts run; exit 0 = OK, 1 = FAIL, 2 = INVALID (or a
// usage error). Before any part: the device premise
// (hip-fixture-verdict.h): the backend's device is gfx1103 with wave size 32, else INVALID (exit 2) and no part runs.
//   hip-qsa-tok-op ABS_BACKEND_DIR [--part op|refuse|pp|pp-off]   (an absolute path; one --part at most, default op and refuse)
//   pp and pp-off: trace qwen4.qsa_pw_pair and compare PW with Om, with the paired loads on and off respectively.
//   hip-qsa-tok-op --grid          every set with the forms its contract takes, no device; the counts locked below
//   hip-qsa-tok-op --self-check    host only, no device: the grid counts, the inputs against their contract, the host plan of the
//                                  launch (qwen4_qsa_tok_op_refusal, the function supports_op calls) against the contract of every
//                                  (set, form), the chooser's form among the taken ones with its stride and builder, the refusal cases,
//                                  the crafted fault words against the fault bits of the builders, the exact fault comparison, the
//                                  judgement of words left at the sentinel, the address of the op's fault words against
//                                  qwen4_qsa_ws_tail_check; on host buffers (the CPU buffer type, no device and no backend registry)
//                                  the allocation check of the refusals and the reference fault words (seeded, judged before Om)
//                                  with host hooks, in a forked child that may open no file (a seccomp trap)

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-qwen4-qsa.h"
#include "ggml-kperf.h"
#include "hip-fixture-verdict.h"
#include "ggml-cuda/qwen4-qsa-tok-op.h"
#include "ggml-cuda/qwen4-qsa-ws-grant.h"

#include <algorithm>
#include <cerrno>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include <dlfcn.h>

// the trap of file opens for the host checks (a seccomp filter in a forked child)
#if defined(__linux__) && (defined(__x86_64__) || defined(__aarch64__))
#define HIP_QSA_TOK_OP_TRAP_OPEN 1
#include <linux/audit.h>
#include <linux/filter.h>
#include <linux/seccomp.h>
#include <signal.h>
#include <sys/prctl.h>
#include <sys/syscall.h>
#include <sys/wait.h>
#include <ucontext.h>
#include <unistd.h>
#endif

typedef const char * (*device_arch_fn)(ggml_backend_t, char * arch, size_t n, int * warp_size);
typedef const char * (*attn_fn)(ggml_backend_t, int form, float scale, const ggml_tensor * q, const ggml_tensor * k, const ggml_tensor * v,
        const ggml_tensor * rows, const ggml_tensor * n_t, ggml_tensor * out, int n_rep, float * ms);
typedef const char * (*build_fn)(ggml_backend_t, int builder, bool check, int64_t n_kv, const ggml_tensor * top_k,
        const ggml_tensor * pool_range, const ggml_tensor * pool_idxs, const ggml_tensor * tail_idxs, ggml_tensor * rows, ggml_tensor * n_t,
        ggml_tensor * fault, ggml_tensor * mask, ggml_tensor * kv_max, ggml_tensor * counters, int n_rep, float * ms, int * builder_used);
typedef const char * (*dz_build_fn)(ggml_backend_t, int64_t n_kv, int64_t n_top, const ggml_tensor * pool_range, const ggml_tensor * pool_idxs,
        const ggml_tensor * tail_idxs, ggml_tensor * rows, ggml_tensor * n_t, ggml_tensor * fault, int n_rep, float * ms);

// the grid, locked with its definition below (--self-check compares)
static constexpr int GRID_SETS = 156, GRID_TAKEN = 795, GRID_REFUSED = 297;
static constexpr int N_REFUSE_CASES = 19;

static constexpr int D = 256, NH = 16, NKV = 2;
static constexpr int KPOOL = 4, N_TAIL = 3, N_TOP_MAX = 512;
static constexpr float SCALE = 0.0625f;
// the fault bits of the builders (QWEN4_QSA_TOK_FAULT_* of qwen4-qsa-tok.cuh, a device header)
static constexpr int32_t FAULT_RANGE = 1, FAULT_SHORT = 2, FAULT_DUP = 4, FAULT_MEMBER = 8, FAULT_TAIL = 16, FAULT_PACK = 32, FAULT_EMPTY = 64,
                         FAULT_ROWS = 128;
// written into the reference fault words before the list hook and into the op's fault part before the launch (a word still equal
// to it was not written): no fault word has bits past FAULT_ROWS
static constexpr int32_t FAULT_SENTINEL = 0x5a5a0000;
// the counters of the builders (QWEN4_QSA_TOK_CNT_N of qwen4-qsa-tok.cuh)
static constexpr int N_CNT = 4;

static const int FORMS[] = { QWEN4_QSA_TOK_FORM_SM, QWEN4_QSA_TOK_FORM_YP1, QWEN4_QSA_TOK_FORM_YB2, QWEN4_QSA_TOK_FORM_SW4,
                             QWEN4_QSA_TOK_FORM_W2, QWEN4_QSA_TOK_FORM_PW, QWEN4_QSA_TOK_FORM_GF };

static const char * form_name(int f) {
    static const char * n[] = { "Om", "Sm", "Yp1", "Yb2", "SW4", "w2qBm", "pwBm", "gf4n" };
    return f >= 0 && f < 8 ? n[f] : "?";
}

// llama_kpool_pad, and the list stride of n_top pools of kpool members and n_tail tails in steps of 16
static int kpool_pad(int n_pool) { return std::max(64, (n_pool + 1 + 63) / 64 * 64); }
static int stride_of(int n_top) { return (KPOOL * n_top + N_TAIL + 15) / 16 * 16; }

enum variant { V_SC_CHOSEN, V_SC_OTHER, V_RO };

struct set_def {
    ggml_type type;
    int n_kv, n_tok;
    variant var;
    std::string key;
};

static std::vector<set_def> grid() {
    std::vector<set_def> g;
    for (ggml_type type : { GGML_TYPE_Q8_0, GGML_TYPE_F16 }) {
        for (int n_kv : { 300, 4102, 9000 }) {
            for (int T : { 1, 2, 3, 4, 5, 16, 17, 64, 1024 }) {
                for (variant v : { V_SC_CHOSEN, V_SC_OTHER, V_RO }) {
                    // the owner holds n_kv - n_kv / 8 cells (ROWS_ONLY: at most 4 * 512 + 3): no set has more tokens than cells
                    if (T > n_kv - n_kv / 8) {
                        continue;
                    }
                    set_def s;
                    s.type = type;
                    s.n_kv = n_kv;
                    s.n_tok = T;
                    s.var = v;
                    s.key = std::string(type == GGML_TYPE_Q8_0 ? "Q8_0" : "F16") + " kv=" + std::to_string(n_kv) + " T=" + std::to_string(T) +
                        (v == V_RO ? " ROWS_ONLY" : v == V_SC_CHOSEN ? " SCORED chosen" : " SCORED other");
                    g.push_back(s);
                }
            }
        }
    }
    return g;
}

// ---------------------------------------------------------------- inputs

struct layout {
    int n_kv = 0, n_tok = 0, n_own = 0, n_foreign = 0;
    int p0 = 0, n_real = 0, np = 0, n_top = 0, n_pack = 0;
    int32_t mode = 0, builder = -1;
    std::vector<int32_t> own_cell;   // rank -> cell
    std::vector<int32_t> pool_idxs;  // [KPOOL, np]
    std::vector<int32_t> pool_range; // [2, n_tok]
    std::vector<int32_t> tail_idxs;  // [N_TAIL, n_tok]
    std::vector<int32_t> top_k;      // [n_top, n_tok], SCORED only
    std::vector<int32_t> want_fault; // per token: the bits that must be set (0: none may be)
};

static layout make_layout(const set_def & d, uint32_t seed, bool pp = false) {
    std::mt19937 rng(seed);
    layout l;
    l.n_kv = d.n_kv;
    l.n_tok = d.n_tok;
    l.mode = d.var == V_RO ? GGML_QWEN4_QSA_TOK_ROWS_ONLY : GGML_QWEN4_QSA_TOK_SCORED;
    l.n_own = pp ? d.n_kv : d.n_kv - d.n_kv / 8;
    if (d.var == V_RO) {
        // every token sees at most n_top pools (n_top is 512 for every table past 512 pools)
        l.n_own = std::min(l.n_own, KPOOL * N_TOP_MAX + N_TAIL);
    }
    l.n_foreign = d.n_kv - l.n_own;
    // the cells of the window: rising (the other sequence first), or a random order (the chosen builder's sets)
    std::vector<int32_t> cells(d.n_kv);
    for (int i = 0; i < d.n_kv; ++i) cells[i] = i;
    if (d.var == V_SC_CHOSEN) {
        std::shuffle(cells.begin(), cells.end(), rng);
    }
    l.own_cell.assign(cells.begin() + l.n_foreign, cells.end());
    const int n_fpools = l.n_foreign / KPOOL, n_opools = l.n_own / KPOOL;
    l.p0 = n_fpools;
    l.n_real = n_fpools + n_opools;
    l.np = kpool_pad(l.n_real);
    l.n_top = std::min(l.np, N_TOP_MAX);
    l.n_pack = stride_of(l.n_top);
    l.pool_idxs.assign((size_t) KPOOL * l.np, d.n_kv);
    for (int j = 0; j < n_fpools; ++j) {
        for (int m = 0; m < KPOOL; ++m) l.pool_idxs[(size_t) j * KPOOL + m] = cells[KPOOL * j + m];
    }
    for (int j = 0; j < n_opools; ++j) {
        for (int m = 0; m < KPOOL; ++m) l.pool_idxs[(size_t) (l.p0 + j) * KPOOL + m] = l.own_cell[KPOOL * j + m];
    }
    l.pool_range.resize(2 * (size_t) d.n_tok);
    l.tail_idxs.assign((size_t) N_TAIL * d.n_tok, d.n_kv);
    l.want_fault.assign(d.n_tok, 0);
    if (l.mode == GGML_QWEN4_QSA_TOK_SCORED) {
        l.top_k.assign((size_t) l.n_top * d.n_tok, -1);
    }
    for (int t = 0; t < d.n_tok; ++t) {
        const int r = l.n_own - d.n_tok + t;
        const int nv = (r + 1) / KPOOL;
        l.pool_range[2 * t + 0] = l.p0;
        l.pool_range[2 * t + 1] = nv;
        for (int k = 0; k < (r + 1) % KPOOL; ++k) {
            l.tail_idxs[(size_t) N_TAIL * t + k] = l.own_cell[r - k];
        }
        if (l.mode != GGML_QWEN4_QSA_TOK_SCORED) {
            continue;
        }
        // min(nv, n_top) distinct picks of the range, the rest fill, in a random order
        const int kv = std::min(nv, l.n_top);
        std::vector<int32_t> range(nv);
        for (int i = 0; i < nv; ++i) range[i] = l.p0 + i;
        for (int i = 0; i < kv; ++i) {
            std::uniform_int_distribution<int> u(i, nv - 1);
            std::swap(range[i], range[u(rng)]);
        }
        int32_t * pk = l.top_k.data() + (size_t) l.n_top * t;
        for (int i = 0; i < kv; ++i) pk[i] = range[i];
        for (int i = kv; i < l.n_top; ++i) {
            const int what = i % 3;
            if (what == 1 && l.p0 > 0) {
                pk[i] = std::uniform_int_distribution<int>(0, l.p0 - 1)(rng);       // a pool of the other sequence
            } else if (what == 2 && l.np > l.n_real) {
                pk[i] = std::uniform_int_distribution<int>(l.n_real, l.np - 1)(rng); // a padded pool
            } else {
                pk[i] = -1;
            }
        }
        // the list faults: token 0 a valid pick twice (the second valid pick replaced by the first), token 1 a valid pick -1
        if (!pp && t == 0 && d.n_tok >= 2 && kv >= 2) {
            pk[1] = pk[0];
            l.want_fault[t] = FAULT_DUP | FAULT_SHORT;
        }
        if (!pp && t == 1 && d.n_tok >= 3 && kv >= 1) {
            pk[0] = -1;
            l.want_fault[t] = FAULT_SHORT;
        }
        std::shuffle(pk, pk + l.n_top, rng);
    }
    if (l.mode == GGML_QWEN4_QSA_TOK_SCORED) {
        const qwen4_qsa_tok_shape s = { d.n_tok, d.n_kv, l.np, KPOOL, N_TAIL, l.n_top, l.n_pack };
        const int chosen = qwen4_qsa_tok_build_choose(s);
        l.builder = d.var == V_SC_CHOSEN ? chosen : chosen == QWEN4_QSA_TOK_BUILDER_BM ? QWEN4_QSA_TOK_BUILDER_V4 : QWEN4_QSA_TOK_BUILDER_BM;
    }
    return l;
}

// the fault word of each token of l by the rules of the builders and the dz list (qwen4-qsa-tok.cuh, restated): RANGE for a bad range
// or a pick that is neither -1 nor a pool of the table (SCORED; the fill made here never is), SHORT / DUP from the picks in [p0, p0 +
// nv) (SCORED), ROWS for more than n_top visible pools (ROWS_ONLY), MEMBER for a listed pool with a member outside [0, n_kv), TAIL for
// a tail slot that is no cell and not the sentinel or a cell after the sentinel, PACK for a list longer than the stride, EMPTY for an
// empty list
static std::vector<int32_t> host_faults(const layout & l) {
    std::vector<int32_t> out(l.n_tok, 0);
    for (int t = 0; t < l.n_tok; ++t) {
        const int p0 = l.pool_range[2 * t], nv = l.pool_range[2 * t + 1];
        int32_t f = p0 < 0 || nv < 0 || p0 + nv > l.np ? FAULT_RANGE : 0;
        std::vector<int32_t> listed;
        if (l.mode == GGML_QWEN4_QSA_TOK_SCORED) {
            const int32_t * pk = l.top_k.data() + (size_t) l.n_top * t;
            for (int i = 0; i < l.n_top; ++i) {
                if (pk[i] >= p0 && pk[i] < p0 + nv) listed.push_back(pk[i]);
                if (pk[i] < -1 || pk[i] >= l.np) f |= FAULT_RANGE;
            }
            const size_t n_val = listed.size();
            std::sort(listed.begin(), listed.end());
            listed.erase(std::unique(listed.begin(), listed.end()), listed.end());
            f |= (int) listed.size() < std::min(std::max(nv, 0), l.n_top) ? FAULT_SHORT : 0;
            f |= n_val != listed.size() ? FAULT_DUP : 0;
        } else {
            for (int j = 0; j < std::min(nv, l.n_top); ++j) listed.push_back(p0 + j);
            f |= nv > l.n_top ? FAULT_ROWS : 0;
        }
        int n_t = 0;
        for (const int32_t j : listed) {
            for (int m = 0; m < KPOOL; ++m) {
                const int32_t c = l.pool_idxs[(size_t) j * KPOOL + m];
                f |= c < 0 || c >= l.n_kv ? FAULT_MEMBER : 0;
            }
            n_t += KPOOL;
        }
        bool sent = false;
        for (int k = 0; k < N_TAIL; ++k) {
            const int32_t c = l.tail_idxs[(size_t) N_TAIL * t + k];
            if (c == l.n_kv) {
                sent = true;
            } else if (c < 0 || c > l.n_kv || sent) {
                f |= FAULT_TAIL;
            } else {
                n_t++;
            }
        }
        f |= n_t > l.n_pack ? FAULT_PACK : 0;
        f |= n_t == 0 ? FAULT_EMPTY : 0;
        out[t] = f;
    }
    return out;
}

// "" when every fault word equals the wanted one, else the first difference: an extra or a missing bit differs (SHORT | DUP is not SHORT)
static std::string fault_mismatch(const std::vector<int32_t> & got, const std::vector<int32_t> & want) {
    if (got.size() != want.size()) {
        return std::to_string(got.size()) + " fault words, want " + std::to_string(want.size());
    }
    for (size_t t = 0; t < got.size(); ++t) {
        if (got[t] != want[t]) {
            return "token " + std::to_string(t) + " fault " + std::to_string(got[t]) + ", want " + std::to_string(want[t]);
        }
    }
    return "";
}

// the judgement of fault words that started as FAULT_SENTINEL: 'F' when a written word differs from the wanted one (also beside words
// left at the sentinel: a wrong word is never hidden by an unwritten one), else 'I' when a word was not written, else 'P'
struct fault_judgement {
    char status;
    std::string detail;
};

static fault_judgement fault_verdict(const std::vector<int32_t> & got, const std::vector<int32_t> & want) {
    // the words left at the sentinel taken as the wanted ones: a difference that remains is in a written word
    std::vector<int32_t> written = got;
    int n_left = 0;
    for (size_t t = 0; t < written.size(); ++t) {
        if (written[t] == FAULT_SENTINEL) {
            n_left++;
            if (t < want.size()) written[t] = want[t];
        }
    }
    const std::string left = std::to_string(n_left) + " of " + std::to_string(got.size()) + " words not written (the sentinel)";
    const std::string bad = fault_mismatch(written, want);
    if (!bad.empty()) {
        return { 'F', n_left ? bad + "; " + left : bad };
    }
    if (n_left) {
        return { 'I', left };
    }
    return { 'P', "" };
}

// the address of the op's fault words: its workspace starts at the end of the output rounded up to QWEN4_QSA_WS_ALIGN (the pointer of
// qwen4_qsa_ws_tail_check), the fault part at the offset of the plan
static uintptr_t op_fault_addr(uintptr_t data, size_t nbytes, const qwen4_qsa_tok_op_plan & p) {
    return (data + nbytes + QWEN4_QSA_WS_ALIGN - 1) / QWEN4_QSA_WS_ALIGN * QWEN4_QSA_WS_ALIGN + (uintptr_t) p.ws.fault;
}

// the contract of form f for a call of the set (ggml-cuda/qwen4-qsa-tok-limits.h, restated): every builder and the dz list take
// every set of the grid (n_top <= 512, kpool 4, n_tail 3, the stride the list capacity), so the form decides
static bool contract_takes(int f, bool q8, int n_tok, int n_kv, int n_pack) {
    switch (f) {
        case QWEN4_QSA_TOK_FORM_SM:
            return n_tok <= 65535;
        case QWEN4_QSA_TOK_FORM_YP1:
        case QWEN4_QSA_TOK_FORM_YB2:
        case QWEN4_QSA_TOK_FORM_SW4:
            return n_tok <= 256 && n_pack >= 16 && n_pack % 16 == 0 && n_pack <= 2304 && n_kv >= 1;
        case QWEN4_QSA_TOK_FORM_W2:
        case QWEN4_QSA_TOK_FORM_PW:
            return q8;
        case QWEN4_QSA_TOK_FORM_GF:
            return q8 && n_kv <= 4102;
        default:
            return false;
    }
}

static uint16_t f2h(float x) { return ggml_fp32_to_fp16(x); }
static uint32_t fbits(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }

static std::vector<uint8_t> make_kv(ggml_type type, int n_kv, std::mt19937 & rng) {
    std::uniform_real_distribution<float> u(-1.0f, 1.0f);
    if (type == GGML_TYPE_F16) {
        std::vector<uint8_t> b((size_t) n_kv * NKV * D * 2);
        for (size_t i = 0; i < b.size() / 2; ++i) {
            const uint16_t h = f2h(u(rng));
            memcpy(&b[2 * i], &h, 2);
        }
        return b;
    }
    std::vector<uint8_t> b((size_t) n_kv * NKV * (D / 32) * 34);
    std::uniform_int_distribution<int> qi(-127, 127);
    for (size_t blk = 0; blk < b.size() / 34; ++blk) {
        const uint16_t dh = f2h(1.0f / 127.0f * (0.75f + 0.25f * u(rng)));
        memcpy(&b[blk * 34], &dh, 2);
        for (int i = 0; i < 32; ++i) {
            b[blk * 34 + 2 + i] = (uint8_t) (int8_t) qi(rng);
        }
    }
    return b;
}

// ---------------------------------------------------------------- device

static ggml_backend_t g_be = nullptr;
static attn_fn     g_attn = nullptr;
static build_fn    g_build = nullptr;
static dz_build_fn g_dz = nullptr;
// one result per check: the part, the identity of the check (what), P / F / I; the gate compares them with the locked checks
struct check_rec {
    std::string part, what;
    char status;
};
static std::vector<check_rec> g_res;
static std::string g_part;
// the host checks of the reference keep their records without printing them
static bool g_quiet = false;

static void record(char status, const std::string & what, const std::string & detail) {
    if (!g_quiet || (g_part == "pp" && status != 'P')) {
        printf("%s %s%s%s\n", status == 'P' ? "PASS" : status == 'F' ? "FAIL" : "INVALID", what.c_str(), detail.empty() ? "" : ": ", detail.c_str());
    }
    g_res.push_back({ g_part, what, status });
}
static void pass(const std::string & what, const std::string & detail = "") { record('P', what, detail); }
static void fail(const std::string & what, const std::string & why) { record('F', what, why); }
static void invalid(const std::string & what, const std::string & why) { record('I', what, why); }

struct ctx_buf {
    ggml_context * ctx = nullptr;
    ggml_backend_buffer_t buf = nullptr;
    ~ctx_buf() {
        if (buf) ggml_backend_buffer_free(buf);
        if (ctx) ggml_free(ctx);
    }
};

struct dev_set {
    ctx_buf in;
    ggml_tensor * q = nullptr, * k = nullptr, * v = nullptr, * pool_range = nullptr, * pool_idxs = nullptr, * tail_idxs = nullptr;
    ggml_tensor * top_k = nullptr, * rows = nullptr, * n_t = nullptr, * fault = nullptr, * cnt = nullptr, * om = nullptr;
};

static void fill_f32(ggml_tensor * t, float x) {
    std::vector<float> o((size_t) ggml_nelements(t), x);
    ggml_backend_tensor_set(t, o.data(), 0, ggml_nbytes(t));
}

// the device's work done before a read (the host checks have no device)
static void dev_sync() {
    if (g_be) {
        ggml_backend_synchronize(g_be);
    }
}

static std::vector<float> read_f32(ggml_tensor * t) {
    std::vector<float> o((size_t) ggml_nelements(t));
    dev_sync();
    ggml_backend_tensor_get(t, o.data(), 0, ggml_nbytes(t));
    return o;
}

static size_t n_bit_diff(const std::vector<float> & a, const std::vector<float> & b, size_t & first) {
    size_t n = 0;
    for (size_t i = 0; i < a.size() && i < b.size(); ++i) {
        if (fbits(a[i]) != fbits(b[i]) && n++ == 0) first = i;
    }
    return n + (a.size() > b.size() ? a.size() - b.size() : b.size() - a.size());
}

// the inputs of a set in one buffer of buft (the device's; host buffers in the host checks)
static bool upload(const set_def & d, const layout & l, uint32_t seed, dev_set & s, ggml_backend_buffer_type_t buft, std::string & why, bool offset = false) {
    ggml_init_params ip = { ggml_tensor_overhead() * 16, nullptr, true };
    s.in.ctx = ggml_init(ip);
    ggml_context * c = s.in.ctx;
    s.q          = ggml_new_tensor_3d(c, GGML_TYPE_F32, D, NH, d.n_tok);
    auto kv = [&]() {
        ggml_tensor * t = ggml_new_tensor_3d(c, d.type, D, NKV, d.n_kv + int(offset));
        // One Q8 pair into the buffer: aligned to 4 bytes but not to 8 or 16.
        return offset ? ggml_view_3d(c, t, D, NKV, d.n_kv, t->nb[1], t->nb[2], 68) : t;
    };
    s.k          = kv();
    s.v          = kv();
    s.pool_range = ggml_new_tensor_2d(c, GGML_TYPE_I32, 2, d.n_tok);
    s.pool_idxs  = ggml_new_tensor_2d(c, GGML_TYPE_I32, KPOOL, l.np);
    s.tail_idxs  = ggml_new_tensor_2d(c, GGML_TYPE_I32, N_TAIL, d.n_tok);
    s.top_k      = l.mode == GGML_QWEN4_QSA_TOK_SCORED ? ggml_new_tensor_2d(c, GGML_TYPE_I32, l.n_top, d.n_tok) : nullptr;
    s.rows       = ggml_new_tensor_2d(c, GGML_TYPE_I32, l.n_pack, d.n_tok);
    s.n_t        = ggml_new_tensor_1d(c, GGML_TYPE_I32, d.n_tok);
    s.fault      = ggml_new_tensor_1d(c, GGML_TYPE_I32, d.n_tok);
    s.cnt        = ggml_new_tensor_1d(c, GGML_TYPE_I32, N_CNT);
    s.om         = ggml_new_tensor_3d(c, GGML_TYPE_F32, D, NH, d.n_tok);
    s.in.buf = ggml_backend_alloc_ctx_tensors_from_buft(c, buft);
    if (!s.in.buf) {
        why = "allocation of the inputs failed";
        return false;
    }
    std::mt19937 rng(seed * 7919u + 17u);
    std::vector<float> q((size_t) ggml_nelements(s.q));
    std::uniform_real_distribution<float> u(-1.0f, 1.0f);
    for (float & x : q) x = u(rng);
    const std::vector<uint8_t> k = make_kv(d.type, d.n_kv, rng);
    const std::vector<uint8_t> v = make_kv(d.type, d.n_kv, rng);
    if (ggml_nbytes(s.k) != k.size()) {
        why = "the device K / V size is not the host one";
        return false;
    }
    ggml_backend_tensor_set(s.q, q.data(), 0, ggml_nbytes(s.q));
    ggml_backend_tensor_set(s.k, k.data(), 0, k.size());
    ggml_backend_tensor_set(s.v, v.data(), 0, v.size());
    ggml_backend_tensor_set(s.pool_range, l.pool_range.data(), 0, ggml_nbytes(s.pool_range));
    ggml_backend_tensor_set(s.pool_idxs, l.pool_idxs.data(), 0, ggml_nbytes(s.pool_idxs));
    ggml_backend_tensor_set(s.tail_idxs, l.tail_idxs.data(), 0, ggml_nbytes(s.tail_idxs));
    if (s.top_k) {
        ggml_backend_tensor_set(s.top_k, l.top_k.data(), 0, ggml_nbytes(s.top_k));
    }
    const std::vector<int32_t> zero(N_CNT, 0);
    ggml_backend_tensor_set(s.cnt, zero.data(), 0, ggml_nbytes(s.cnt));
    // the fault words of the reference lists start as the sentinel: a word the list hook does not write cannot pass for a clean 0
    const std::vector<int32_t> unwritten(d.n_tok, FAULT_SENTINEL);
    ggml_backend_tensor_set(s.fault, unwritten.data(), 0, ggml_nbytes(s.fault));
    return true;
}

// one op of form f on the inputs of the set in a graph of its own, computed only when supports_op takes it and the contract of the
// form takes it (a call the contract refuses is never launched, also when supports_op takes it: that is a FAIL of its own)
struct op_result {
    bool made = false, supported = false, computed = false;
    const char * plan_why = "not asked";
    std::string why;
    std::vector<float> out;
    std::vector<int32_t> fault; // the op's own fault words (read when fault_why is empty; FAULT_SENTINEL: not written)
    std::string fault_why;
};

// a descriptor ft at the op's fault words in buf (behind the output of dst, as the launch places them), the sentinel written there;
// "" or why the op's fault words are not readable
static std::string op_fault_view(ggml_tensor * dst, const qwen4_qsa_tok_op_plan & p, ggml_backend_buffer_t buf, ctx_buf & fv, ggml_tensor *& ft) {
    const int32_t ws = ggml_get_op_params_i32(dst, ggml_qwen4_qsa_tok_slot_ws);
    if (ws != ggml_qwen4_qsa_ws_granted) {
        return "the op's workspace is not behind its output (ws slot " + std::to_string(ws) + "), its fault words are not readable";
    }
    const uintptr_t at = op_fault_addr((uintptr_t) dst->data, ggml_nbytes(dst), p);
    const uintptr_t base = (uintptr_t) ggml_backend_buffer_get_base(buf);
    const size_t n = (size_t) p.list.n_tok * sizeof(int32_t);
    if (at < base || at + n > base + ggml_backend_buffer_get_size(buf)) {
        return "the fault part is not inside the op's buffer";
    }
    ggml_init_params ip = { ggml_tensor_overhead(), nullptr, true };
    fv.ctx = ggml_init(ip);
    ft = ggml_new_tensor_1d(fv.ctx, GGML_TYPE_I32, p.list.n_tok);
    if (ggml_backend_tensor_alloc(buf, ft, (void *) at) != GGML_STATUS_SUCCESS) {
        return "the fault part could not be bound";
    }
    const std::vector<int32_t> sent(p.list.n_tok, FAULT_SENTINEL);
    ggml_backend_tensor_set(ft, sent.data(), 0, n);
    return "";
}

static op_result run_op(dev_set & s, const layout & l, int f, bool takes, float sentinel) {
    op_result r;
    ctx_buf op;
    ggml_init_params ip = { ggml_tensor_overhead() * 8 + ggml_graph_overhead(), nullptr, true };
    op.ctx = ggml_init(ip);
    ggml_tensor * dst = ggml_qwen4_try_qsa_tok(op.ctx, s.q, s.k, s.v, s.pool_range, s.pool_idxs, s.tail_idxs, s.top_k, l.mode, f, l.builder,
        l.n_top, l.n_pack, SCALE);
    if (!dst) {
        r.why = "the constructor made no op";
        return r;
    }
    r.made = true;
    qwen4_qsa_tok_op_plan plan;
    r.plan_why = qwen4_qsa_tok_op_refusal(dst, plan);
    r.supported = ggml_backend_supports_op(g_be, dst);
    if (!r.supported || !takes) {
        return r;
    }
    op.buf = ggml_backend_alloc_ctx_tensors(op.ctx, g_be);
    if (!op.buf) {
        r.why = "allocation of the output failed";
        return r;
    }
    ctx_buf fv;
    ggml_tensor * ft = nullptr;
    r.fault_why = r.plan_why ? std::string("the plan refuses the op: ") + r.plan_why : op_fault_view(dst, plan, op.buf, fv, ft);
    fill_f32(dst, sentinel);
    ggml_cgraph * gf = ggml_new_graph(op.ctx);
    ggml_build_forward_expand(gf, dst);
    const ggml_status st = ggml_backend_graph_compute(g_be, gf);
    if (st != GGML_STATUS_SUCCESS) {
        r.why = std::string("graph compute status ") + ggml_status_to_string(st);
        return r;
    }
    r.out = read_f32(dst);
    r.computed = true;
    if (r.fault_why.empty()) {
        // words left at the sentinel are judged with the others (fault_verdict): a wrong written word beside them stays a FAIL
        r.fault.resize(ggml_nelements(ft));
        ggml_backend_tensor_get(ft, r.fault.data(), 0, ggml_nbytes(ft));
    }
    return r;
}

// the check of form f of a set: refused as the contract refuses it, else taken, computed and == Om in bits
static void check_form(const std::string & what, bool takes, const op_result & r, const std::vector<float> & om) {
    if (!r.made) {
        fail(what, r.why);
        return;
    }
    if (!takes) {
        if (r.supported) {
            fail(what, "supports_op took a call the contract of the form refuses");
        } else if (r.plan_why == nullptr) {
            fail(what, "the plan takes a call the contract of the form refuses");
        } else {
            pass(what, std::string("refused (") + r.plan_why + ")");
        }
        return;
    }
    if (!r.supported) {
        fail(what, std::string("supports_op refused a call the contract takes (plan: ") + (r.plan_why ? r.plan_why : "takes it") + ")");
        return;
    }
    if (!r.computed) {
        if (r.why.rfind("allocation", 0) == 0) invalid(what, r.why); else fail(what, r.why);
        return;
    }
    size_t first = 0;
    const size_t n = n_bit_diff(r.out, om, first);
    if (n == 0 && !r.out.empty()) {
        pass(what, "== Om (" + std::to_string(r.out.size()) + " values)");
    } else {
        fail(what, "!= Om in " + std::to_string(n) + " of " + std::to_string(om.size()) + " values, first at " + std::to_string(first));
    }
}

// the checks of a set, in the order run_set makes them: the reference faults, then per form the form and, when its contract takes the
// call, the op's own faults
static std::vector<std::string> expected_set(const set_def & d, const layout & l) {
    std::vector<std::string> e = { "op " + d.key + " faults" };
    for (int f : FORMS) {
        const std::string what = "op " + d.key + " " + form_name(f);
        e.push_back(what);
        if (contract_takes(f, d.type == GGML_TYPE_Q8_0, d.n_tok, d.n_kv, l.n_pack)) {
            e.push_back(what + " faults");
        }
    }
    return e;
}

// every check of names INVALID (no evidence for any of them)
static void invalid_all(const std::vector<std::string> & names, const std::string & why) {
    for (const std::string & n : names) {
        invalid(n, why);
    }
}

// the reference of a set (its inputs in s): the lists of the hook, their fault words judged at once (the first check of the set: what
// Om does next cannot change its result), then Om over two sentinels into om; false when there is no Om (the other checks INVALID)
static bool run_reference(const set_def & d, const layout & l, dev_set & s, std::vector<float> & om) {
    const std::vector<std::string> e = expected_set(d, l);
    const char * w = l.mode == GGML_QWEN4_QSA_TOK_SCORED
        ? g_build(g_be, l.builder, true, d.n_kv, s.top_k, s.pool_range, s.pool_idxs, s.tail_idxs, s.rows, s.n_t, s.fault, nullptr, nullptr, s.cnt,
                  0, nullptr, nullptr)
        : g_dz(g_be, d.n_kv, l.n_top, s.pool_range, s.pool_idxs, s.tail_idxs, s.rows, s.n_t, s.fault, 0, nullptr);
    if (w) {
        invalid_all(e, std::string("the list hook refused: ") + w);
        return false;
    }
    // the fault words of the reference lists: exactly the crafted ones, each written over the sentinel of upload
    std::vector<int32_t> fault(d.n_tok);
    dev_sync();
    ggml_backend_tensor_get(s.fault, fault.data(), 0, ggml_nbytes(s.fault));
    const fault_judgement fj = fault_verdict(fault, l.want_fault);
    record(fj.status, e[0], fj.detail);
    const std::vector<std::string> rest(e.begin() + 1, e.end());
    std::vector<float> ref[2];
    const float sent[2] = { 1000.5f, -2000.25f };
    for (int i = 0; i < 2; ++i) {
        fill_f32(s.om, sent[i]);
        w = g_attn(g_be, QWEN4_QSA_TOK_FORM_OM, SCALE, s.q, s.k, s.v, s.rows, s.n_t, s.om, 0, nullptr);
        if (w) {
            invalid_all(rest, std::string("Om refused: ") + w);
            return false;
        }
        ref[i] = read_f32(s.om);
    }
    size_t first = 0;
    if (n_bit_diff(ref[0], ref[1], first) != 0) {
        invalid_all(rest, "Om over two sentinels differs at value " + std::to_string(first) + " (an unwritten value or a varying oracle)");
        return false;
    }
    om = std::move(ref[0]);
    return true;
}

static void pp_pw(const set_def & d, uint32_t seed, bool offset) {
    const std::string what = "PP_PW " + d.key;
    const layout l = make_layout(d, seed, true);
    int32_t form = -1, builder = -1, stride = -1;
    if (!ggml_qwen4_qsa_tok_choose(d.n_tok, d.n_kv, l.np, KPOOL, N_TAIL, l.n_top, true, l.mode, &form, &builder, &stride) ||
            form != QWEN4_QSA_TOK_FORM_PW || builder != l.builder || stride != l.n_pack || stride != 2064 || l.n_top != 512) {
        return invalid(what, "not the expected PW plan");
    }
    dev_set s;
    std::string why;
    if (!upload(d, l, seed, s, ggml_backend_get_default_buffer_type(g_be), why, offset)) {
        return invalid(what, why);
    }
    if (uintptr_t(s.k->data) % 16 != (offset ? 4u : 0u) || uintptr_t(s.v->data) % 16 != (offset ? 4u : 0u)) {
        return invalid(what, "unexpected K/V alignment");
    }
    std::vector<float> om;
    if (!run_reference(d, l, s, om) || g_res.back().status != 'P') {
        return;
    }
    if (om.size() != size_t(d.n_tok) * NH * D || !std::all_of(om.begin(), om.end(), [](float x) { return std::isfinite(x); })) {
        return invalid(what, "bad Om reference");
    }
    bool paired = false;
    ggml_log_set([](ggml_log_level, const char * text, void * data) {
        if (std::strstr(text, "QWEN4_QSA_PW_PAIR_HIT ")) {
            *static_cast<bool *>(data) = true;
        }
        std::fputs(text, stderr);
    }, &paired);
    const op_result r = run_op(s, l, form, true, 3006.5f);
    ggml_log_set(nullptr, nullptr);
    if (r.computed && paired != ggml_kperf_on(GGML_KPERF_QWEN4_QSA_PW_PAIR)) {
        return fail(what, "wrong PW dispatch");
    }
    check_form(what, true, r, om);
    if (!r.computed) {
        return;
    }
    if (!r.fault_why.empty()) {
        return invalid(what + " faults", r.fault_why);
    }
    const fault_judgement fj = fault_verdict(r.fault, l.want_fault);
    const bool correct = g_res.back().status == 'P';
    record(fj.status, what + " faults", fj.detail);
    if (fj.status != 'P' || !correct) {
        return;
    }
    printf("PASS PP_PW T=%d kv=%d pools=%d offset=%d bits_eq=%zu faults=0\n", d.n_tok, d.n_kv, l.np, int(offset), om.size());
}

static void run_set(const set_def & d, uint32_t seed) {
    const layout l = make_layout(d, seed);
    dev_set s;
    std::string why;
    if (!upload(d, l, seed, s, ggml_backend_get_default_buffer_type(g_be), why)) {
        invalid_all(expected_set(d, l), why);
        return;
    }
    std::vector<float> om;
    if (!run_reference(d, l, s, om)) {
        return;
    }
    const bool q8 = d.type == GGML_TYPE_Q8_0;
    for (int f : FORMS) {
        const std::string what = "op " + d.key + " " + form_name(f);
        const bool takes = contract_takes(f, q8, d.n_tok, d.n_kv, l.n_pack);
        const op_result r = run_op(s, l, f, takes, 3000.5f + (float) f);
        check_form(what, takes, r, om);
        // the op's own fault words, for every call the contract takes
        if (!takes) {
            continue;
        }
        if (!r.computed) {
            invalid(what + " faults", "the op was not computed");
        } else if (!r.fault_why.empty()) {
            invalid(what + " faults", r.fault_why);
        } else {
            const fault_judgement fj = fault_verdict(r.fault, l.want_fault);
            record(fj.status, what + " faults", fj.detail);
        }
    }
}

// ---------------------------------------------------------------- refusals

struct refuse_case {
    std::string name;
    const char * want    = ""; // a substring of the plan's reason
    bool         base_ro = false; // on the ROWS_ONLY base (else SCORED)
    // the op of the case on the base inputs (nullptr: it makes its own tensors)
    int slot = -1;
    int32_t value = 0;
    bool value_f32 = false;
    float fvalue = 0.0f;
    int form = QWEN4_QSA_TOK_FORM_SM;
    // own tensors: 0 none, 1 n_top 1025, 2 kpool 5, 3 n_tail 33, 4 a window of 4103 cells, 5 a stride of n_pack_own
    int own = 0;
    int builder = -1;
    int n_pack_own = 0;
};

static std::vector<refuse_case> refuse_cases() {
    std::vector<refuse_case> c;
    const auto slot_case = [&](const std::string & n, const char * want, bool ro, int slot, int32_t value) {
        refuse_case r;
        r.name = n; r.want = want; r.base_ro = ro; r.slot = slot; r.value = value;
        c.push_back(r);
    };
    slot_case("form-om",          "Om is the oracle",            false, ggml_qwen4_qsa_tok_slot_form, QWEN4_QSA_TOK_FORM_OM);
    slot_case("form-8",           "unknown form",                false, ggml_qwen4_qsa_tok_slot_form, QWEN4_QSA_TOK_FORM_N);
    slot_case("form-99",          "unknown form",                true,  ggml_qwen4_qsa_tok_slot_form, 99);
    slot_case("builder-2",        "unknown builder",             false, ggml_qwen4_qsa_tok_slot_builder, 2);
    slot_case("mode-3",           "unknown list mode",           false, ggml_qwen4_qsa_tok_slot_mode, 3);
    slot_case("rows-with-picks",  "ROWS_ONLY with picks",        false, ggml_qwen4_qsa_tok_slot_mode, GGML_QWEN4_QSA_TOK_ROWS_ONLY);
    slot_case("scored-no-picks",  "SCORED without picks",        true,  ggml_qwen4_qsa_tok_slot_mode, GGML_QWEN4_QSA_TOK_SCORED);
    slot_case("rows-builder-0",   "ROWS_ONLY takes no builder",  true,  ggml_qwen4_qsa_tok_slot_builder, 0);
    for (const float x : { NAN, INFINITY }) {
        refuse_case r;
        r.name = std::isnan(x) ? "scale-nan" : "scale-inf";
        r.want = "the scale is not finite";
        r.slot = ggml_qwen4_qsa_tok_slot_scale;
        r.value_f32 = true;
        r.fvalue = x;
        c.push_back(r);
    }
    // the list capacity of the base: 4 * n_top + 3 = 4 * 128 + 3 (the stride one below it)
    slot_case("capacity-scored",  "list capacity",               false, ggml_qwen4_qsa_tok_slot_n_pack, 4 * 128 + 2);
    slot_case("capacity-rows",    "list capacity",               true,  ggml_qwen4_qsa_tok_slot_n_pack, 4 * 128 + 2);
    for (int b : { QWEN4_QSA_TOK_BUILDER_V4, QWEN4_QSA_TOK_BUILDER_BM }) {
        refuse_case r;
        r.name = std::string("n-top-1025-") + (b == QWEN4_QSA_TOK_BUILDER_V4 ? "v4" : "bm");
        r.want = "n_top > 1024";
        r.own = 1;
        r.builder = b;
        c.push_back(r);
    }
    {
        refuse_case r;
        r.name = "kpool-5"; r.want = "kpool out of [1, 4]"; r.own = 2; r.builder = QWEN4_QSA_TOK_BUILDER_BM;
        c.push_back(r);
        r = refuse_case();
        r.name = "n-tail-33"; r.want = "n_tail > 32"; r.base_ro = true; r.own = 3;
        c.push_back(r);
        r = refuse_case();
        r.name = "gf4n-4103"; r.want = "n_kv > 4102"; r.own = 4; r.form = QWEN4_QSA_TOK_FORM_GF; r.builder = QWEN4_QSA_TOK_BUILDER_BM;
        c.push_back(r);
        r = refuse_case();
        r.name = "y-pack-2320"; r.want = "n_pack > 2304"; r.own = 5; r.form = QWEN4_QSA_TOK_FORM_SW4; r.n_pack_own = 2320;
        r.builder = QWEN4_QSA_TOK_BUILDER_BM;
        c.push_back(r);
        r = refuse_case();
        r.name = "y-pack-529"; r.want = "n_pack not a positive multiple of 16"; r.own = 5; r.form = QWEN4_QSA_TOK_FORM_YP1; r.n_pack_own = 529;
        r.builder = QWEN4_QSA_TOK_BUILDER_BM;
        c.push_back(r);
    }
    return c;
}

// the base of the refusals: Q8_0, 300 cells, T 5 (SCORED with BM, the builder the selector takes there; ROWS_ONLY)
static set_def refuse_base(bool ro) {
    set_def d;
    d.type = GGML_TYPE_Q8_0;
    d.n_kv = 300;
    d.n_tok = 5;
    d.var = ro ? V_RO : V_SC_CHOSEN;
    d.key = ro ? "base ROWS_ONLY" : "base SCORED";
    return d;
}

// the op of a case (tensors in ctx; the base tensors of the base layout b); nullptr when the constructor made none
static ggml_tensor * make_refuse_op(ggml_context * ctx, const refuse_case & rc, const layout & b, ggml_tensor * q, ggml_tensor * k, ggml_tensor * v,
        ggml_tensor * pr, ggml_tensor * pi, ggml_tensor * ti, ggml_tensor * tk) {
    const int T = b.n_tok;
    const int32_t mode = rc.base_ro ? GGML_QWEN4_QSA_TOK_ROWS_ONLY : GGML_QWEN4_QSA_TOK_SCORED;
    const int32_t builder = rc.base_ro ? -1 : (rc.builder >= 0 ? rc.builder : b.builder);
    ggml_tensor * dst = nullptr;
    switch (rc.own) {
        case 0:
            dst = ggml_qwen4_try_qsa_tok(ctx, q, k, v, pr, pi, ti, rc.base_ro ? nullptr : tk, mode, rc.form, builder, b.n_top, b.n_pack, SCALE);
            break;
        case 1: {
            ggml_tensor * tk1 = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 1025, T);
            dst = ggml_qwen4_try_qsa_tok(ctx, q, k, v, pr, pi, ti, tk1, mode, rc.form, builder, 1025, stride_of(1025), SCALE);
            break;
        }
        case 2: {
            ggml_tensor * pi5 = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 5, b.np);
            dst = ggml_qwen4_try_qsa_tok(ctx, q, k, v, pr, pi5, ti, tk, mode, rc.form, builder, b.n_top, 5 * b.n_top + N_TAIL, SCALE);
            break;
        }
        case 3: {
            ggml_tensor * ti33 = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 33, T);
            dst = ggml_qwen4_try_qsa_tok(ctx, q, k, v, pr, pi, ti33, nullptr, mode, rc.form, -1, b.n_top, KPOOL * b.n_top + 33, SCALE);
            break;
        }
        case 4: {
            ggml_tensor * k4 = ggml_new_tensor_3d(ctx, GGML_TYPE_Q8_0, D, NKV, 4103);
            ggml_tensor * v4 = ggml_new_tensor_3d(ctx, GGML_TYPE_Q8_0, D, NKV, 4103);
            dst = ggml_qwen4_try_qsa_tok(ctx, q, k4, v4, pr, pi, ti, tk, mode, rc.form, builder, b.n_top, b.n_pack, SCALE);
            break;
        }
        case 5:
            dst = ggml_qwen4_try_qsa_tok(ctx, q, k, v, pr, pi, ti, tk, mode, rc.form, builder, b.n_top, rc.n_pack_own, SCALE);
            break;
    }
    if (dst && rc.slot >= 0) {
        if (rc.value_f32) {
            ggml_set_op_params_f32(dst, rc.slot, rc.fvalue);
        } else {
            ggml_set_op_params_i32(dst, rc.slot, rc.value);
        }
    }
    return dst;
}

// "" when the tensors of a refusal case are allocated: buf is a buffer of buft that holds every tensor of ctx (the op and its own
// inputs), and every input of the op lies in a buffer of buft; else what is missing
static std::string alloc_problem(ggml_backend_buffer_t buf, ggml_context * ctx, const ggml_tensor * dst, ggml_backend_buffer_type_t buft) {
    if (buf == nullptr) {
        return "no allocation";
    }
    if (ggml_backend_buffer_get_type(buf) != buft) {
        return "the allocation is not of the device's buffer type";
    }
    int i = 0;
    for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t), ++i) {
        if (t->buffer != buf || t->data == nullptr) {
            return "tensor " + std::to_string(i) + " of the case is not in its allocation";
        }
    }
    for (int j = 0; j < GGML_MAX_SRC; ++j) {
        const ggml_tensor * s = dst->src[j];
        if (s && (s->buffer == nullptr || s->data == nullptr || ggml_backend_buffer_get_type(s->buffer) != buft)) {
            return "input " + std::to_string(j) + " of the op is not in a buffer of the device";
        }
    }
    return "";
}

// the checks of part refuse, in the order run_refuse makes them
static std::vector<std::string> expected_refuse() {
    std::vector<std::string> e = { "refuse control SCORED base taken", "refuse control ROWS_ONLY base taken" };
    for (const refuse_case & rc : refuse_cases()) {
        e.push_back("refuse " + rc.name);
    }
    return e;
}

static void run_refuse() {
    const layout lsc = make_layout(refuse_base(false), 101), lro = make_layout(refuse_base(true), 102);
    dev_set ssc, sro;
    std::string why;
    const ggml_backend_buffer_type_t dev_buft = ggml_backend_get_default_buffer_type(g_be);
    if (!upload(refuse_base(false), lsc, 101, ssc, dev_buft, why) || !upload(refuse_base(true), lro, 102, sro, dev_buft, why)) {
        invalid_all(expected_refuse(), "setup: " + why);
        return;
    }
    // the controls: the base ops, allocated as the cases are, are taken
    for (bool ro : { false, true }) {
        const layout & b = ro ? lro : lsc;
        dev_set & s = ro ? sro : ssc;
        ctx_buf op;
        ggml_init_params ip = { ggml_tensor_overhead() * 4, nullptr, true };
        op.ctx = ggml_init(ip);
        ggml_tensor * dst = ggml_qwen4_try_qsa_tok(op.ctx, s.q, s.k, s.v, s.pool_range, s.pool_idxs, s.tail_idxs, s.top_k, b.mode,
            QWEN4_QSA_TOK_FORM_SM, b.builder, b.n_top, b.n_pack, SCALE);
        const std::string what = std::string("refuse control ") + (ro ? "ROWS_ONLY" : "SCORED") + " base taken";
        if (!dst) {
            fail(what, "no op");
            continue;
        }
        op.buf = ggml_backend_alloc_ctx_tensors(op.ctx, g_be);
        const std::string ap = alloc_problem(op.buf, op.ctx, dst, dev_buft);
        if (!ap.empty()) {
            invalid(what, "the base is not on the device: " + ap);
            continue;
        }
        if (ggml_backend_supports_op(g_be, dst)) pass(what); else fail(what, "supports_op refused the base");
    }
    for (const refuse_case & rc : refuse_cases()) {
        const layout & b = rc.base_ro ? lro : lsc;
        dev_set & s = rc.base_ro ? sro : ssc;
        ctx_buf op;
        ggml_init_params ip = { ggml_tensor_overhead() * 8, nullptr, true };
        op.ctx = ggml_init(ip);
        ggml_tensor * dst = make_refuse_op(op.ctx, rc, b, s.q, s.k, s.v, s.pool_range, s.pool_idxs, s.tail_idxs, s.top_k);
        const std::string what = "refuse " + rc.name;
        if (!dst) {
            fail(what, "the constructor made no op (the case needs an op that only the plan refuses)");
            continue;
        }
        // the case's own tensors live on the device as well (never read: nothing is launched)
        op.buf = ggml_backend_alloc_ctx_tensors(op.ctx, g_be);
        const std::string ap = alloc_problem(op.buf, op.ctx, dst, dev_buft);
        if (!ap.empty()) {
            invalid(what, "the case is not on the device: " + ap);
            continue;
        }
        qwen4_qsa_tok_op_plan plan;
        const char * pw = qwen4_qsa_tok_op_refusal(dst, plan);
        const bool sup = ggml_backend_supports_op(g_be, dst);
        if (sup) {
            fail(what, "supports_op took it");
        } else if (pw == nullptr || strstr(pw, rc.want) == nullptr) {
            fail(what, std::string("the plan's reason is not '") + rc.want + "': " + (pw ? pw : "taken"));
        } else {
            pass(what, std::string("refused (") + pw + ")");
        }
    }
}

// the checks of part op over the grid (the seeds of the run)
static std::vector<std::string> expected_op() {
    std::vector<std::string> e;
    uint32_t seed = 1;
    for (const set_def & d : grid()) {
        const std::vector<std::string> x = expected_set(d, make_layout(d, seed++));
        e.insert(e.end(), x.begin(), x.end());
    }
    return e;
}

// the locked numbers of checks: per set the reference faults and the 7 forms, per taken call the op's faults; the controls and the cases
static constexpr int N_OP_CHECKS = GRID_SETS * 8 + GRID_TAKEN, N_REFUSE_CHECKS = 2 + N_REFUSE_CASES;

// the gate of a part: OK only when the expected checks are the locked number, distinct, and each has exactly one result and it is a
// PASS; FAIL for a FAIL, a check run twice, a check that is not expected or an expected list that is not the locked one; else INVALID
struct gate_result {
    char verdict = 'I'; // 'O' OK, 'F' FAIL, 'I' INVALID
    int n_pass = 0, n_fail = 0, n_invalid = 0, n_missing = 0, n_unexpected = 0, n_repeated = 0;
    std::string first; // the first missing, unexpected or repeated check
};

static gate_result gate(const std::vector<std::string> & expected, int locked, const std::vector<check_rec> & got) {
    gate_result g;
    std::vector<std::string> e = expected;
    std::sort(e.begin(), e.end());
    const bool lock_ok = (int) e.size() == locked && std::adjacent_find(e.begin(), e.end()) == e.end();
    std::vector<std::string> seen;
    for (const check_rec & c : got) {
        (c.status == 'P' ? g.n_pass : c.status == 'F' ? g.n_fail : g.n_invalid)++;
        if (!std::binary_search(e.begin(), e.end(), c.what)) {
            if (g.n_unexpected++ == 0 && g.first.empty()) g.first = "unexpected: " + c.what;
        }
        seen.push_back(c.what);
    }
    std::sort(seen.begin(), seen.end());
    for (size_t i = 1; i < seen.size(); ++i) {
        if (seen[i] == seen[i - 1] && (i < 2 || seen[i - 1] != seen[i - 2])) {
            if (g.n_repeated++ == 0 && g.first.empty()) g.first = "repeated: " + seen[i];
        }
    }
    for (const std::string & x : e) {
        if (!std::binary_search(seen.begin(), seen.end(), x)) {
            if (g.n_missing++ == 0 && g.first.empty()) g.first = "missing: " + x;
        }
    }
    if (!lock_ok && g.first.empty()) g.first = std::to_string(e.size()) + " expected checks, locked " + std::to_string(locked);
    g.verdict = !lock_ok || g.n_fail || g.n_unexpected || g.n_repeated ? 'F' : g.n_invalid || g.n_missing ? 'I' : 'O';
    return g;
}

// ---------------------------------------------------------------- host buffers

// the buffers of the host checks: the CPU buffer type itself (ggml-backend.h), not the CPU device of the backend registry - the start
// of the registry enumerates every backend linked in (in a HIP build the HIP devices, the GPU runtime), and the host checks need none
static ggml_backend_buffer_type_t host_buft() {
    return ggml_backend_cpu_buffer_type();
}

// one check made in the child of run_trapping_opens
struct host_line {
    bool ok;
    std::string what, detail;
};

#ifdef HIP_QSA_TOK_OP_TRAP_OPEN
static volatile sig_atomic_t g_n_open = 0, g_first_open = -1;

// a trapped open: counted, and the call returns EPERM (nothing is opened)
static void on_trapped_open(int, siginfo_t * si, void * ucv) {
    if (g_n_open++ == 0) {
        g_first_open = si->si_syscall;
    }
    ucontext_t * uc = (ucontext_t *) ucv;
#if defined(__x86_64__)
    uc->uc_mcontext.gregs[REG_RAX] = -EPERM;
#else
    uc->uc_mcontext.regs[0] = (unsigned long long) (long long) -EPERM;
#endif
}

// a seccomp filter on this process: open, openat, openat2 and creat trap into on_trapped_open, another syscall ABI kills; nullptr or
// the step that failed
static const char * trap_opens() {
    struct sigaction sa = {};
    sa.sa_sigaction = on_trapped_open;
    sa.sa_flags = SA_SIGINFO;
    sigemptyset(&sa.sa_mask);
    if (sigaction(SIGSYS, &sa, nullptr) != 0) {
        return "sigaction";
    }
#if defined(__x86_64__)
    const uint32_t arch = AUDIT_ARCH_X86_64;
#else
    const uint32_t arch = AUDIT_ARCH_AARCH64;
#endif
    sock_filter f[] = {
        BPF_STMT(BPF_LD | BPF_W | BPF_ABS, offsetof(seccomp_data, arch)),
        BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, arch, 1, 0),
        BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_KILL_PROCESS),
        BPF_STMT(BPF_LD | BPF_W | BPF_ABS, offsetof(seccomp_data, nr)),
#if defined(__x86_64__)
        // the x32 numbers
        BPF_JUMP(BPF_JMP | BPF_JGE | BPF_K, 0x40000000u, 0, 1),
        BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_KILL_PROCESS),
        BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, __NR_open, 0, 1),
        BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_TRAP),
        BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, __NR_creat, 0, 1),
        BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_TRAP),
#endif
        BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, __NR_openat, 0, 1),
        BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_TRAP),
#ifdef __NR_openat2
        BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, __NR_openat2, 0, 1),
        BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_TRAP),
#endif
        BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_ALLOW),
    };
    sock_fprog prog = { (unsigned short) (sizeof(f) / sizeof(f[0])), f };
    if (prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) != 0) {
        return "PR_SET_NO_NEW_PRIVS";
    }
    if (prctl(PR_SET_SECCOMP, SECCOMP_MODE_FILTER, &prog) != 0) {
        return "PR_SET_SECCOMP";
    }
    return nullptr;
}
#endif

// fn in a forked child under trap_opens: its checks into lines, the opens it tried into n_open (the first one's syscall first_open);
// "" when the child installed the trap and ended normally, else why (the lines that came back are kept)
static std::string run_trapping_opens(std::vector<host_line> (*fn)(), std::vector<host_line> & lines, int & n_open, int & first_open) {
#ifndef HIP_QSA_TOK_OP_TRAP_OPEN
    (void) fn; (void) lines; (void) n_open; (void) first_open;
    return "no seccomp trap on this platform";
#else
    int p[2];
    if (pipe(p) != 0) {
        return "pipe failed";
    }
    fflush(stdout);
    fflush(stderr);
    const pid_t pid = fork();
    if (pid < 0) {
        close(p[0]);
        close(p[1]);
        return "fork failed";
    }
    if (pid == 0) {
        // the child: one line per check "P|F <tab> what <tab> detail", then "N <tab> opens <tab> first syscall" (or "E <tab> why")
        close(p[0]);
        std::string out;
        const char * tw = trap_opens();
        if (tw) {
            out = std::string("E\t") + tw + " failed, errno " + std::to_string(errno) + "\n";
        } else {
            for (const host_line & h : fn()) {
                out += std::string(h.ok ? "P" : "F") + "\t" + h.what + "\t" + h.detail + "\n";
            }
            out += "N\t" + std::to_string((int) g_n_open) + "\t" + std::to_string((int) g_first_open) + "\n";
        }
        for (size_t o = 0; o < out.size();) {
            const ssize_t n = write(p[1], out.data() + o, out.size() - o);
            if (n <= 0 && errno != EINTR) {
                _exit(3);
            }
            o += n > 0 ? (size_t) n : 0;
        }
        _exit(0);
    }
    close(p[1]);
    std::string in;
    char buf[4096];
    for (;;) {
        const ssize_t n = read(p[0], buf, sizeof(buf));
        if (n > 0) {
            in.append(buf, (size_t) n);
        } else if (n == 0 || errno != EINTR) {
            break;
        }
    }
    close(p[0]);
    int st = 0;
    while (waitpid(pid, &st, 0) < 0 && errno == EINTR) {
    }
    std::string why, end;
    for (size_t at = 0; at < in.size();) {
        size_t nl = in.find('\n', at);
        if (nl == std::string::npos) nl = in.size();
        const std::string ln = in.substr(at, nl - at);
        at = nl + 1;
        const size_t t1 = ln.find('\t'), t2 = t1 == std::string::npos ? t1 : ln.find('\t', t1 + 1);
        if ((ln[0] == 'P' || ln[0] == 'F') && t2 != std::string::npos) {
            lines.push_back({ ln[0] == 'P', ln.substr(t1 + 1, t2 - t1 - 1), ln.substr(t2 + 1) });
        } else if (ln[0] == 'N' && t2 != std::string::npos) {
            end = ln;
            n_open = atoi(ln.c_str() + t1 + 1);
            first_open = atoi(ln.c_str() + t2 + 1);
        } else if (ln[0] == 'E' && t1 != std::string::npos) {
            why = "the trap: " + ln.substr(t1 + 1);
        } else {
            why = "a line of the child not understood";
        }
    }
    if (!WIFEXITED(st) || WEXITSTATUS(st) != 0) {
        return "the child ended with " +
            (WIFSIGNALED(st) ? "signal " + std::to_string(WTERMSIG(st)) : "status " + std::to_string(WEXITSTATUS(st)));
    }
    if (why.empty() && end.empty()) {
        why = "the child sent no count of opens";
    }
    return why;
#endif
}

// the allocation check of the refusal arm on host buffers
static host_line host_alloc_check() {
    ggml_backend_buffer_type_t bt = host_buft();
    ggml_init_params ip4 = { ggml_tensor_overhead() * 4, nullptr, true };
    ctx_buf in, loose, op1, op2;
    in.ctx = ggml_init(ip4);
    loose.ctx = ggml_init(ip4);
    op1.ctx = ggml_init(ip4);
    op2.ctx = ggml_init(ip4);
    ggml_tensor * a = ggml_new_tensor_1d(in.ctx, GGML_TYPE_F32, 64);
    ggml_tensor * u = ggml_new_tensor_1d(loose.ctx, GGML_TYPE_F32, 64); // never allocated
    ggml_tensor * own = ggml_new_tensor_1d(op1.ctx, GGML_TYPE_F32, 64);
    ggml_tensor * d1 = ggml_add(op1.ctx, a, own);
    ggml_tensor * d2 = ggml_add(op2.ctx, a, u);
    in.buf = ggml_backend_alloc_ctx_tensors_from_buft(in.ctx, bt);
    const bool none = !alloc_problem(nullptr, op1.ctx, d1, bt).empty();
    op1.buf = ggml_backend_alloc_ctx_tensors_from_buft(op1.ctx, bt);
    op2.buf = ggml_backend_alloc_ctx_tensors_from_buft(op2.ctx, bt);
    const bool good = in.buf && op1.buf && op2.buf && alloc_problem(op1.buf, op1.ctx, d1, bt).empty();
    // a buffer type that is not the one of the buffers (compared, never used)
    const bool other = !alloc_problem(op1.buf, op1.ctx, d1, (ggml_backend_buffer_type_t) &bt).empty();
    const bool outside = !alloc_problem(op2.buf, op1.ctx, d1, bt).empty();
    const bool input = !alloc_problem(op2.buf, op2.ctx, d2, bt).empty();
    std::string bad;
    if (!(good && none && other && outside && input)) {
        bad = "allocated " + std::to_string(good) + ", none " + std::to_string(none) + ", other type " + std::to_string(other) +
              ", outside " + std::to_string(outside) + ", input " + std::to_string(input);
    }
    return { bad.empty(), "refuse: the allocation check takes a case in one buffer of the device type with its inputs there, and refuses "
             "no allocation, another buffer type, a tensor of the case outside the buffer and an input not allocated", bad };
}

// the hooks of the host checks of the reference: the list hook writes no fault word (g_host_lists 0), the crafted words (1) or the
// crafted words with a MEMBER bit on token 2 (2, a wrong word); Om writes 0.5 everywhere (g_host_om 0), refuses (1) or writes nothing
// (2: the two sentinels stay, Om is not stable)
static int g_host_lists = 0, g_host_om = 0;
static std::vector<int32_t> g_host_want;

static void host_list_faults(ggml_tensor * fault) {
    if (g_host_lists == 0) {
        return;
    }
    std::vector<int32_t> w = g_host_want;
    if (g_host_lists == 2) {
        w[2] |= FAULT_MEMBER;
    }
    ggml_backend_tensor_set(fault, w.data(), 0, ggml_nbytes(fault));
}

static const char * host_build(ggml_backend_t, int, bool, int64_t, const ggml_tensor *, const ggml_tensor *, const ggml_tensor *, const ggml_tensor *,
        ggml_tensor *, ggml_tensor *, ggml_tensor * fault, ggml_tensor *, ggml_tensor *, ggml_tensor *, int, float *, int *) {
    host_list_faults(fault);
    return nullptr;
}

static const char * host_dz(ggml_backend_t, int64_t, int64_t, const ggml_tensor *, const ggml_tensor *, const ggml_tensor *, ggml_tensor *,
        ggml_tensor *, ggml_tensor * fault, int, float *) {
    host_list_faults(fault);
    return nullptr;
}

static const char * host_attn(ggml_backend_t, int, float, const ggml_tensor *, const ggml_tensor *, const ggml_tensor *, const ggml_tensor *,
        const ggml_tensor *, ggml_tensor * out, int, float *) {
    if (g_host_om == 1) {
        return "refused by the host hook";
    }
    if (g_host_om == 0) {
        fill_f32(out, 0.5f);
    }
    return nullptr;
}

// run_reference on the base of the refusals (refuse_base(ro), its seed) in host buffers with the host hooks: its records (not printed),
// the reference fault words as upload left them into seeded
static std::vector<check_rec> host_reference(bool ro, int lists, int om, std::vector<int32_t> & seeded) {
    const set_def d = refuse_base(ro);
    const uint32_t seed = ro ? 102 : 101;
    const layout l = make_layout(d, seed);
    g_build = host_build;
    g_dz = host_dz;
    g_attn = host_attn;
    g_host_lists = lists;
    g_host_om = om;
    g_host_want = l.want_fault;
    g_res.clear();
    g_part = "host";
    g_quiet = true;
    dev_set s;
    std::string why;
    seeded.clear();
    if (upload(d, l, seed, s, host_buft(), why)) {
        seeded.resize(d.n_tok);
        ggml_backend_tensor_get(s.fault, seeded.data(), 0, ggml_nbytes(s.fault));
        std::vector<float> o;
        run_reference(d, l, s, o);
    } else {
        record('I', "host upload", why);
    }
    g_quiet = false;
    std::vector<check_rec> r = g_res;
    g_res.clear();
    return r;
}

static std::string recs_text(const std::vector<check_rec> & r) {
    std::string s = std::to_string(r.size()) + " records";
    for (size_t i = 0; i < r.size() && i < 2; ++i) s += std::string(i ? ", " : " (") + r[i].status + " " + r[i].what;
    return s + (r.empty() ? "" : ", ...)");
}

// the reference fault words: seeded by upload, and a list hook that writes none of them gives INVALID, not PASS (also ROWS_ONLY, where
// every wanted word is 0); written right they PASS
static host_line host_ref_seeded() {
    std::string bad;
    for (bool ro : { false, true }) {
        const set_def d = refuse_base(ro);
        const std::string faults = "op " + d.key + " faults";
        std::vector<int32_t> seeded;
        const std::vector<check_rec> none = host_reference(ro, 0, 0, seeded);
        const bool all_sent = (int) seeded.size() == d.n_tok &&
            std::all_of(seeded.begin(), seeded.end(), [](int32_t x) { return x == FAULT_SENTINEL; });
        const bool none_ok = none.size() == 1 && none[0].what == faults && none[0].status == 'I';
        const std::vector<check_rec> right = host_reference(ro, 1, 0, seeded);
        const bool right_ok = right.size() == 1 && right[0].what == faults && right[0].status == 'P';
        if (bad.empty() && !all_sent) bad = d.key + ": the fault words after upload are not all the sentinel";
        if (bad.empty() && !none_ok) bad = d.key + ", no word written: " + recs_text(none);
        if (bad.empty() && !right_ok) bad = d.key + ", the crafted words: " + recs_text(right);
    }
    return { bad.empty(), "reference: the fault words start as the sentinel; a list hook that writes none gives INVALID, not PASS (SCORED "
             "and ROWS_ONLY, all 0 there), the crafted words PASS", bad };
}

// the reference fault words are judged before Om: a wrong word stays a FAIL when Om refuses or is not stable, the other checks of the
// set are INVALID; right words PASS beside an Om that refuses
static host_line host_ref_before_om() {
    std::string bad;
    const set_def d = refuse_base(false);
    const std::vector<std::string> e = expected_set(d, make_layout(d, 101));
    const struct { int lists, om; char first; const char * name; } cases[] = {
        { 2, 1, 'F', "a wrong word, Om refuses" },
        { 2, 2, 'F', "a wrong word, Om not stable" },
        { 1, 1, 'P', "the crafted words, Om refuses" },
    };
    for (const auto & c : cases) {
        std::vector<int32_t> seeded;
        const std::vector<check_rec> r = host_reference(false, c.lists, c.om, seeded);
        bool ok = r.size() == e.size() && r[0].what == e[0] && r[0].status == c.first;
        for (size_t i = 1; ok && i < r.size(); ++i) ok = r[i].what == e[i] && r[i].status == 'I';
        if (!ok && bad.empty()) bad = std::string(c.name) + ": " + recs_text(r) + ", want " + std::to_string(e.size());
    }
    return { bad.empty(), "reference: the fault words are judged before Om (a wrong word stays FAIL when Om refuses or is not stable, the "
             "forms and their faults INVALID; right words PASS)", bad };
}

// the checks of the child of run_trapping_opens, in order
static constexpr int N_HOST_CHECKS = 3;

static std::vector<host_line> host_checks() {
    return { host_alloc_check(), host_ref_seeded(), host_ref_before_om() };
}

// ---------------------------------------------------------------- host checks

static int self_check() {
    int np_ = 0, nf_ = 0;
    const auto chk = [&](bool ok, const std::string & what, const std::string & detail = "") {
        (ok ? np_ : nf_)++;
        printf("%s self %s%s%s\n", ok ? "PASS" : "FAIL", what.c_str(), ok || detail.empty() ? "" : ": ", ok ? "" : detail.c_str());
    };
    const std::vector<set_def> g = grid();
    int taken = 0, refused = 0;
    std::vector<std::string> keys;
    for (const set_def & d : g) {
        keys.push_back(d.key);
        const layout l = make_layout(d, 1);
        for (int f : FORMS) (contract_takes(f, d.type == GGML_TYPE_Q8_0, d.n_tok, d.n_kv, l.n_pack) ? taken : refused)++;
    }
    std::sort(keys.begin(), keys.end());
    chk((int) g.size() == GRID_SETS && taken == GRID_TAKEN && refused == GRID_REFUSED && std::adjacent_find(keys.begin(), keys.end()) == keys.end(),
        "grid: " + std::to_string(g.size()) + " sets, " + std::to_string(taken) + " taken, " + std::to_string(refused) + " refused, unique keys",
        "locked " + std::to_string(GRID_SETS) + " / " + std::to_string(GRID_TAKEN) + " / " + std::to_string(GRID_REFUSED));

    // the inputs against their contract, the plan against the contract of every form, the chooser
    std::string bad_in, bad_plan, bad_choose;
    int n_deep = 0, n_crafted = 0;
    ggml_init_params ip = { ggml_tensor_overhead() * 128, nullptr, true };
    uint32_t seed = 1;
    for (const set_def & d : g) {
        const layout l = make_layout(d, seed++);
        const bool sc = l.mode == GGML_QWEN4_QSA_TOK_SCORED;
        // every cell of the window once: the owner's ranks and the other sequence's cells
        std::vector<int> seen(d.n_kv, 0);
        for (int32_t c : l.own_cell) if (c >= 0 && c < d.n_kv) seen[c]++;
        int n_seen = 0;
        for (int x : seen) n_seen += x == 1;
        bool ok = (int) l.own_cell.size() == l.n_own && n_seen == l.n_own && l.n_pack % 16 == 0 && l.n_pack >= KPOOL * l.n_top + N_TAIL &&
                  l.np % 64 == 0 && l.np > l.n_real && l.n_top == std::min(l.np, N_TOP_MAX);
        // the pools: the other sequence's before p0, the owner's 4 consecutive ranks, padded pools n_kv
        for (int j = 0; ok && j < l.np; ++j) {
            for (int m = 0; m < KPOOL; ++m) {
                const int32_t c = l.pool_idxs[(size_t) j * KPOOL + m];
                if (j >= l.n_real) ok = c == d.n_kv;
                else if (j >= l.p0) ok = c == l.own_cell[KPOOL * (j - l.p0) + m];
                else ok = c >= 0 && c < d.n_kv && seen[c] == 0;
                if (!ok) break;
            }
        }
        int nv_max = 0;
        for (int t = 0; ok && t < d.n_tok; ++t) {
            const int r = l.n_own - d.n_tok + t, nv = (r + 1) / KPOOL;
            nv_max = std::max(nv_max, nv);
            ok = l.pool_range[2 * t] == l.p0 && l.pool_range[2 * t + 1] == nv && l.p0 + nv <= l.n_real;
            for (int k = 0; ok && k < N_TAIL; ++k) {
                ok = l.tail_idxs[(size_t) N_TAIL * t + k] == (k < (r + 1) % KPOOL ? l.own_cell[r - k] : d.n_kv);
            }
            if (!ok || !sc) continue;
            // the picks: min(nv, n_top) distinct valid ones, the rest outside the range (-1, the other sequence, padded pools);
            // the crafted tokens one valid pick less, token 0 with one twice
            const int32_t * pk = l.top_k.data() + (size_t) l.n_top * t;
            std::vector<int32_t> valid;
            for (int i = 0; i < l.n_top; ++i) {
                if (pk[i] >= l.p0 && pk[i] < l.p0 + nv) valid.push_back(pk[i]);
                else ok = ok && (pk[i] == -1 || (pk[i] >= 0 && pk[i] < l.p0) || (pk[i] >= l.n_real && pk[i] < l.np));
            }
            std::sort(valid.begin(), valid.end());
            const int n_dist = (int) (std::unique(valid.begin(), valid.end()) - valid.begin());
            const int want = std::min(nv, l.n_top);
            if (l.want_fault[t] == 0) ok = ok && n_dist == want && (int) valid.size() == want;
            else if (l.want_fault[t] & FAULT_DUP) ok = ok && n_dist == want - 1 && (int) valid.size() == want && t == 0;
            else ok = ok && n_dist == want - 1 && (int) valid.size() == want - 1 && t == 1;
            n_crafted += l.want_fault[t] != 0;
        }
        // ROWS_ONLY: no token past n_top pools; SCORED on the deep windows: a real selection (more visible pools than picks)
        ok = ok && (sc || nv_max <= l.n_top);
        n_deep += sc && nv_max > l.n_top;
        if (!ok && bad_in.empty()) bad_in = d.key;

        // the host plan of the launch on an op of the set's shapes (no data) against the contract of each form
        ggml_context * ctx = ggml_init(ip);
        ggml_tensor * q  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, NH, d.n_tok);
        ggml_tensor * k  = ggml_new_tensor_3d(ctx, d.type, D, NKV, d.n_kv);
        ggml_tensor * v  = ggml_new_tensor_3d(ctx, d.type, D, NKV, d.n_kv);
        ggml_tensor * pr = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 2, d.n_tok);
        ggml_tensor * pi = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, KPOOL, l.np);
        ggml_tensor * ti = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, N_TAIL, d.n_tok);
        ggml_tensor * tk = sc ? ggml_new_tensor_2d(ctx, GGML_TYPE_I32, l.n_top, d.n_tok) : nullptr;
        for (int f : FORMS) {
            ggml_tensor * dst = ggml_qwen4_try_qsa_tok(ctx, q, k, v, pr, pi, ti, tk, l.mode, f, l.builder, l.n_top, l.n_pack, SCALE);
            qwen4_qsa_tok_op_plan p;
            const char * pw = dst ? qwen4_qsa_tok_op_refusal(dst, p) : "no op";
            const bool takes = contract_takes(f, d.type == GGML_TYPE_Q8_0, d.n_tok, d.n_kv, l.n_pack);
            if (dst == nullptr || (pw == nullptr) != takes) {
                if (bad_plan.empty()) bad_plan = d.key + " " + form_name(f) + ": plan " + (pw ? pw : "takes") + ", contract " + (takes ? "takes" : "refuses");
            }
        }
        ggml_free(ctx);
        // the chooser: no form for F16 past 16 tokens; else a form the contract takes, our stride, the chosen builder
        int32_t cf = -1, cb = -2, cp = -1;
        const bool chose = ggml_qwen4_qsa_tok_choose(d.n_tok, d.n_kv, l.np, KPOOL, N_TAIL, l.n_top, d.type == GGML_TYPE_Q8_0, l.mode, &cf, &cb, &cp);
        const bool want_choice = d.type == GGML_TYPE_Q8_0 || d.n_tok <= 16;
        bool okc = chose == want_choice;
        if (chose) {
            okc = okc && contract_takes(cf, d.type == GGML_TYPE_Q8_0, d.n_tok, d.n_kv, l.n_pack) && cp == l.n_pack &&
                  (sc ? (d.var == V_SC_CHOSEN ? cb == l.builder : cb != l.builder) : cb == -1);
        }
        if (!okc && bad_choose.empty()) bad_choose = d.key + ": chose " + std::to_string(chose) + " form " + form_name(cf) + " builder " +
            std::to_string(cb) + " n_pack " + std::to_string(cp);
    }
    chk(bad_in.empty(), "inputs: cells, pools, ranges, tails, picks and crafted faults as their contract, ROWS_ONLY within n_top", bad_in);
    // SCORED sets past 512 visible pools: the windows of 4102 and 9000 cells (2 types x 2 windows x 9 T x 2 builders)
    chk(n_deep == 72, "inputs: " + std::to_string(n_deep) + " SCORED sets select among more pools than picks (locked 72)");
    // crafted tokens: 2 per SCORED set from T 3, 1 at T 2 (2 types x (8 + 9 + 9 sets) x 2 builders, T 1 none, T 2 one)
    chk(n_crafted == 2 * 2 * (2 * 6 + 2 * 7 + 2 * 7) + 2 * 2 * 3, "inputs: " + std::to_string(n_crafted) + " crafted fault tokens (locked 172)");
    chk(bad_plan.empty(), "plan: qwen4_qsa_tok_op_refusal takes exactly the calls the contract of the form takes (" +
        std::to_string(GRID_SETS * 7) + " calls)", bad_plan);
    chk(bad_choose.empty(), "chooser: a form the contract takes, the stride and the builder of the grid; none for F16 past 16 tokens", bad_choose);

    // the refusal cases on the host: the constructor makes each op, the plan refuses it with the reason of the case; the bases taken
    {
        const layout lsc = make_layout(refuse_base(false), 101), lro = make_layout(refuse_base(true), 102);
        const std::vector<refuse_case> rcs = refuse_cases();
        ggml_context * ctx = ggml_init(ip);
        ggml_tensor * q  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, NH, 5);
        ggml_tensor * k  = ggml_new_tensor_3d(ctx, GGML_TYPE_Q8_0, D, NKV, 300);
        ggml_tensor * v  = ggml_new_tensor_3d(ctx, GGML_TYPE_Q8_0, D, NKV, 300);
        ggml_tensor * pr = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 2, 5);
        ggml_tensor * pi = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, KPOOL, lsc.np);
        ggml_tensor * ti = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, N_TAIL, 5);
        ggml_tensor * tk = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, lsc.n_top, 5);
        bool okb = lsc.np == lro.np && lsc.n_top == 128 && lro.n_top == 128 && lsc.n_pack == 528 && lsc.builder == QWEN4_QSA_TOK_BUILDER_BM;
        for (bool ro : { false, true }) {
            const layout & b = ro ? lro : lsc;
            ggml_tensor * dst = ggml_qwen4_try_qsa_tok(ctx, q, k, v, pr, pi, ti, ro ? nullptr : tk, b.mode, QWEN4_QSA_TOK_FORM_SM, b.builder,
                b.n_top, b.n_pack, SCALE);
            qwen4_qsa_tok_op_plan p;
            okb = okb && dst && qwen4_qsa_tok_op_refusal(dst, p) == nullptr;
        }
        chk(okb, "refuse: the two bases (Q8_0, 300 cells, T 5, n_top 128, stride 528, BM) are taken by the plan");
        std::string bad;
        for (const refuse_case & rc : rcs) {
            ggml_tensor * dst = make_refuse_op(ctx, rc, rc.base_ro ? lro : lsc, q, k, v, pr, pi, ti, tk);
            qwen4_qsa_tok_op_plan p;
            const char * pw = dst ? qwen4_qsa_tok_op_refusal(dst, p) : "no op";
            if (!dst || pw == nullptr || strstr(pw, rc.want) == nullptr) {
                if (bad.empty()) bad = rc.name + ": " + (pw ? pw : "taken");
            }
        }
        ggml_free(ctx);
        chk((int) rcs.size() == N_REFUSE_CASES && bad.empty(), "refuse: " + std::to_string(rcs.size()) + " cases (locked " +
            std::to_string(N_REFUSE_CASES) + "), each made by the constructor and refused by the plan with its reason", bad);
    }
    chk(kpool_pad(74) == 128 && kpool_pad(1024) == 1088 && kpool_pad(1025) == 1088 && kpool_pad(2249) == 2304 && stride_of(128) == 528 &&
        stride_of(512) == 2064 && stride_of(1025) == 4112, "kpool_pad and the stride");

    // the fault words: the crafted ones are the words the rules of the builders give, the comparison is exact, and the op's fault words
    // are read where the launch writes them
    {
        std::string bad, bad_addr;
        int n_tok = 0, n_addr = 0;
        bool seen_dup = false;
        uint32_t sd = 1;
        for (const set_def & d : g) {
            const layout l = make_layout(d, sd++);
            n_tok += d.n_tok;
            const std::string m = fault_mismatch(host_faults(l), l.want_fault);
            if (!m.empty() && bad.empty()) bad = d.key + ": " + m;
            // the rules see a pick twice on a clean token
            if (!seen_dup && l.mode == GGML_QWEN4_QSA_TOK_SCORED && d.n_tok >= 3) {
                layout x = l;
                int32_t * pk = x.top_k.data() + (size_t) x.n_top * 2;
                const int32_t p0 = x.pool_range[4], nv = x.pool_range[5];
                int32_t * a = std::find_if(pk, pk + x.n_top, [&](int32_t v) { return v >= p0 && v < p0 + nv; });
                int32_t * b = std::find_if(a + 1, pk + x.n_top, [&](int32_t v) { return v >= p0 && v < p0 + nv; });
                if (b != pk + x.n_top) {
                    *b = *a;
                    seen_dup = host_faults(x)[2] == (FAULT_DUP | FAULT_SHORT);
                }
            }
            ggml_context * ctx = ggml_init(ip);
            ggml_tensor * q  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, NH, d.n_tok);
            ggml_tensor * k  = ggml_new_tensor_3d(ctx, d.type, D, NKV, d.n_kv);
            ggml_tensor * v  = ggml_new_tensor_3d(ctx, d.type, D, NKV, d.n_kv);
            ggml_tensor * pr = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 2, d.n_tok);
            ggml_tensor * pi = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, KPOOL, l.np);
            ggml_tensor * ti = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, N_TAIL, d.n_tok);
            ggml_tensor * tk = l.mode == GGML_QWEN4_QSA_TOK_SCORED ? ggml_new_tensor_2d(ctx, GGML_TYPE_I32, l.n_top, d.n_tok) : nullptr;
            for (int f : FORMS) {
                if (!contract_takes(f, d.type == GGML_TYPE_Q8_0, d.n_tok, d.n_kv, l.n_pack)) continue;
                ggml_tensor * dst = ggml_qwen4_try_qsa_tok(ctx, q, k, v, pr, pi, ti, tk, l.mode, f, l.builder, l.n_top, l.n_pack, SCALE);
                qwen4_qsa_tok_op_plan p;
                if (!dst || qwen4_qsa_tok_op_refusal(dst, p) != nullptr) {
                    if (bad_addr.empty()) bad_addr = d.key + " " + form_name(f) + ": no plan";
                    continue;
                }
                const size_t nb = ggml_nbytes(dst), nf = (size_t) d.n_tok * sizeof(int32_t);
                // an output at the alignment of the workspace and one 128 bytes past it (the tail is rounded up)
                for (const uintptr_t data : { (uintptr_t) 0x100000, (uintptr_t) 0x100080 }) {
                    const qwen4_qsa_ws_record rec = { data, nb + qwen4_qsa_ws_alloc_extra((size_t) p.ws.size) };
                    uintptr_t ptr = 0;
                    const char * tw = qwen4_qsa_ws_tail_check(&rec, data, nb, (size_t) p.ws.size, data, rec.alloc, ptr);
                    const uintptr_t at = op_fault_addr(data, nb, p);
                    const bool ok = tw == nullptr && at == ptr + (uintptr_t) p.ws.fault && p.ws.fault + (int64_t) nf <= p.ws.size &&
                                    at + nf <= data + rec.alloc;
                    if (!ok && bad_addr.empty()) bad_addr = d.key + " " + form_name(f) + ": " + (tw ? tw : "the fault part is elsewhere");
                    n_addr++;
                }
            }
            ggml_free(ctx);
        }
        chk(bad.empty() && seen_dup, "faults: the rules of the builders give exactly the crafted fault words of every set (" + std::to_string(n_tok) +
            " tokens), and a pick twice on a clean token", bad.empty() ? "a pick twice on a clean token is not seen" : bad);
        const std::vector<int32_t> want = { FAULT_DUP | FAULT_SHORT, FAULT_SHORT, 0 };
        const bool exact = fault_mismatch(want, want).empty() &&
            !fault_mismatch({ FAULT_DUP | FAULT_SHORT, FAULT_SHORT | FAULT_DUP, 0 }, want).empty() &&
            !fault_mismatch({ FAULT_DUP, FAULT_SHORT, 0 }, want).empty() &&
            !fault_mismatch({ FAULT_DUP | FAULT_SHORT, FAULT_SHORT, FAULT_MEMBER }, want).empty() &&
            !fault_mismatch({ FAULT_DUP | FAULT_SHORT, FAULT_SHORT }, want).empty();
        chk(exact, "faults: the comparison is exact (SHORT | DUP for SHORT, DUP for DUP | SHORT, a bit on a clean token, a word missing: all differ)");
        chk(bad_addr.empty() && n_addr == 2 * GRID_TAKEN, "faults: the op's fault words at qwen4_qsa_ws_tail_check + the fault offset of the plan, "
            "inside its workspace and its grant (" + std::to_string(n_addr) + " cases)", bad_addr);
    }

    // the judgement of fault words that started as the sentinel (the reference's and the op's)
    {
        const int32_t S = FAULT_SENTINEL;
        const std::vector<int32_t> want = { FAULT_DUP | FAULT_SHORT, FAULT_SHORT, 0 };
        const auto v = [&](const std::vector<int32_t> & got) { return fault_verdict(got, want).status; };
        const bool ok =
            v({ FAULT_DUP | FAULT_SHORT, FAULT_SHORT, 0 }) == 'P' &&
            v({ S, S, S }) == 'I' &&                                   // nothing written
            v({ FAULT_DUP | FAULT_SHORT, S, 0 }) == 'I' &&             // right words beside one not written
            v({ FAULT_DUP | FAULT_SHORT, S, FAULT_MEMBER }) == 'F' &&  // a wrong word beside one not written
            v({ FAULT_SHORT, S, S }) == 'F' &&                         // a wrong word beside two not written
            v({ FAULT_DUP | FAULT_SHORT, FAULT_SHORT, FAULT_MEMBER }) == 'F';
        chk(ok, "faults: all words written and right PASS; words left at the sentinel and no wrong one INVALID; a wrong written word "
            "FAIL, also beside words left at the sentinel");
    }

    // the checks on host buffers, in a child that may open no file: the allocation check of the refusal arm, the reference fault words
    {
        std::vector<host_line> lines;
        int n_open = -1, first_open = -1;
        const std::string hw = run_trapping_opens(host_checks, lines, n_open, first_open);
        for (const host_line & h : lines) {
            chk(h.ok, h.what, h.detail);
        }
        std::string bad = hw;
        if (bad.empty() && (int) lines.size() != N_HOST_CHECKS) {
            bad = std::to_string(lines.size()) + " checks came back, locked " + std::to_string(N_HOST_CHECKS);
        }
        if (bad.empty() && n_open != 0) {
            bad = std::to_string(n_open) + " file opens trapped, the first by syscall " + std::to_string(first_open);
        }
        chk(bad.empty(), "host only: the " + std::to_string(N_HOST_CHECKS) + " checks on host buffers ran in a child that opened no file "
            "(a seccomp trap on open, openat, openat2, creat: no backend registry, no device)", bad);
    }

    // the gate: the locked checks of both parts, and its verdicts
    {
        const std::vector<std::string> eo = expected_op(), er = expected_refuse();
        std::vector<std::string> so = eo, sr = er;
        std::sort(so.begin(), so.end());
        std::sort(sr.begin(), sr.end());
        chk((int) eo.size() == N_OP_CHECKS && N_OP_CHECKS == 2043 && std::adjacent_find(so.begin(), so.end()) == so.end() &&
            (int) er.size() == N_REFUSE_CHECKS && N_REFUSE_CHECKS == 21 && std::adjacent_find(sr.begin(), sr.end()) == sr.end(),
            "gate: part op has 2043 distinct checks (156 sets x 8 + 795 taken calls), part refuse 21 (2 controls + 19 cases)",
            std::to_string(eo.size()) + " / " + std::to_string(er.size()));
        const std::vector<std::string> e = { "a", "b", "c" };
        const auto R = [](const char * w, char st) { return check_rec{ "x", w, st }; };
        const auto v = [&](const std::vector<check_rec> & got, int locked) { return gate(e, locked, got).verdict; };
        const bool ok =
            v({ R("a", 'P'), R("b", 'P'), R("c", 'P') }, 3) == 'O' &&
            v({ R("a", 'P') }, 3) == 'I' &&                                         // one PASS and no error
            v({ R("a", 'P'), R("b", 'P') }, 3) == 'I' &&                            // a check missing
            v({ R("a", 'P'), R("b", 'I'), R("c", 'P') }, 3) == 'I' &&
            v({ R("a", 'P'), R("b", 'F'), R("c", 'P') }, 3) == 'F' &&
            v({ R("a", 'P'), R("b", 'P'), R("c", 'P'), R("c", 'P') }, 3) == 'F' && // a check twice
            v({ R("a", 'P'), R("b", 'P'), R("c", 'P'), R("d", 'P') }, 3) == 'F' && // a check not in the list
            v({ R("a", 'P'), R("b", 'P'), R("c2", 'P') }, 3) == 'F' &&             // a renamed check
            v({ R("a", 'P'), R("b", 'P'), R("c", 'P') }, 4) == 'F' &&              // a list off its lock
            gate({ "a", "a", "b" }, 3, { R("a", 'P'), R("b", 'P') }).verdict == 'F';
        chk(ok, "gate: OK only when each locked check has one result and it is a PASS; one PASS alone, a missing check or an INVALID give "
            "INVALID; a FAIL, a check twice, an unexpected or renamed check, a list off its lock give FAIL");
    }
    printf("hip-qsa-tok-op --self-check: %d passed, %d failed\n", np_, nf_);
    return nf_ == 0 ? 0 : 1;
}

int main(int argc, char ** argv) {
    setvbuf(stdout, nullptr, _IOLBF, 0);
    const char * usage = "usage: hip-qsa-tok-op ABS_BACKEND_DIR [--part op|refuse|pp|pp-off] | --grid | --self-check\n";
    if (argc == 2 && strcmp(argv[1], "--self-check") == 0) {
        return self_check();
    }
    if (argc == 2 && strcmp(argv[1], "--grid") == 0) {
        int n = 0;
        for (const set_def & d : grid()) {
            const layout l = make_layout(d, 1);
            printf("GRID %s np=%d n_top=%d n_pack=%d takes", d.key.c_str(), l.np, l.n_top, l.n_pack);
            for (int f : FORMS) if (contract_takes(f, d.type == GGML_TYPE_Q8_0, d.n_tok, d.n_kv, l.n_pack)) printf(" %s", form_name(f));
            printf("\n");
            n++;
        }
        printf("hip-qsa-tok-op --grid: %d sets\n", n);
        return 0;
    }
    std::string part;
    if (argc == 4 && strcmp(argv[2], "--part") == 0) {
        part = argv[3];
    }
    if ((argc != 2 && argc != 4) || argv[1][0] != '/' || (argc == 4 && part != "op" && part != "refuse" && part != "pp" && part != "pp-off")) {
        fprintf(stderr, "%s", usage);
        return 2;
    }
    ggml_backend_load_all_from_path(argv[1]);
    ggml_backend_dev_t dev = nullptr;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t dd = ggml_backend_dev_get(i);
        const auto type = ggml_backend_dev_type(dd);
        if (type == GGML_BACKEND_DEVICE_TYPE_GPU || type == GGML_BACKEND_DEVICE_TYPE_IGPU) {
            dev = dd;
            break;
        }
    }
    if (!dev) {
        printf("INVALID setup: no GPU device\n");
        printf("hip-qsa-tok-op: INVALID (0 passed, 0 failed, 1 invalid)\n");
        return 2;
    }
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
    g_attn  = (attn_fn)     ggml_backend_reg_get_proc_address(reg, "ggml_backend_qwen4_qsa_tok_attn");
    g_build = (build_fn)    ggml_backend_reg_get_proc_address(reg, "ggml_backend_qwen4_qsa_tok_build_range");
    g_dz    = (dz_build_fn) ggml_backend_reg_get_proc_address(reg, "ggml_backend_qwen4_qsa_tok_dz_build");
    if (!g_attn || !g_build || !g_dz) {
        printf("INVALID setup: the backend of %s lacks a qsa_tok hook (attn %d, build_range %d, dz_build %d)\n", ggml_backend_dev_name(dev),
               g_attn != nullptr, g_build != nullptr, g_dz != nullptr);
        printf("hip-qsa-tok-op: INVALID (0 passed, 0 failed, 1 invalid)\n");
        return 2;
    }
    // the hooks are in one file of ABS_BACKEND_DIR
    {
        std::string lib;
        char a[PATH_MAX], b[PATH_MAX];
        bool ok = realpath(argv[1], b) != nullptr;
        for (const void * fn : { (const void *) g_attn, (const void *) g_build, (const void *) g_dz }) {
            Dl_info info;
            ok = ok && dladdr(fn, &info) != 0 && info.dli_fname != nullptr && realpath(info.dli_fname, a) != nullptr;
            if (!ok) break;
            if (lib.empty()) lib = a;
            ok = lib == a;
        }
        const size_t sl = lib.rfind('/');
        if (!ok || sl == std::string::npos || lib.substr(0, sl) != b) {
            printf("INVALID setup: the hooks are not in one file of %s (%s)\n", argv[1], lib.c_str());
            printf("hip-qsa-tok-op: INVALID (0 passed, 0 failed, 1 invalid)\n");
            return 2;
        }
        printf("library %s\n", lib.c_str());
    }
    g_be = ggml_backend_dev_init(dev, nullptr);
    if (!g_be) {
        printf("INVALID setup: cannot open %s\n", ggml_backend_dev_name(dev));
        printf("hip-qsa-tok-op: INVALID (0 passed, 0 failed, 1 invalid)\n");
        return 2;
    }
    printf("device %s\n", ggml_backend_dev_description(dev));
    {
        const device_arch_fn arch_of = (device_arch_fn) ggml_backend_reg_get_proc_address(reg, "ggml_backend_device_arch");
        char arch[64] = {};
        int warp = 0;
        const char * why = arch_of ? arch_of(g_be, arch, sizeof(arch), &warp) : "the backend has no ggml_backend_device_arch";
        const fixture_premise p = fixture_device_premise(why, arch, warp, "hipGetDeviceProperties of the backend's device");
        printf("%s\n", p.line.c_str());
        if (!p.ok) {
            ggml_backend_free(g_be);
            printf("hip-qsa-tok-op: INVALID (0 passed, 0 failed, 1 invalid)\n");
            return 2;
        }
    }
    if (part == "pp" || part == "pp-off") {
        ggml_kperf_set_model("qwen4exp");
        if (!ggml_kperf_on(GGML_KPERF_QWEN4_QSA_TOK_BODY) || !ggml_kperf_trace(GGML_KPERF_QWEN4_QSA_PW_PAIR) ||
                ggml_kperf_on(GGML_KPERF_QWEN4_QSA_PW_PAIR) != (part == "pp")) {
            fprintf(stderr, "INVALID PP_PW: need tok_body, pw_pair trace and matching pw_pair switch\n");
            printf("hip-qsa-tok-op: INVALID (0 passed, 0 failed, 1 invalid)\n");
            ggml_backend_free(g_be);
            return 2;
        }
        g_part = "pp";
        g_quiet = true;
        pp_pw({ GGML_TYPE_Q8_0, 135168, 1024, V_SC_CHOSEN, "mid"  }, 701, false);
        pp_pw({ GGML_TYPE_Q8_0, 524288, 1024, V_SC_CHOSEN, "deep" }, 702, false);
        pp_pw({ GGML_TYPE_Q8_0, 523264, 2048, V_SC_CHOSEN, "paired" }, 704, false);
        pp_pw({ GGML_TYPE_Q8_0,  32768, 1001, V_SC_CHOSEN, "tail" }, 703, true);
        ggml_backend_free(g_be);
        int np = 0, nf = 0, ni = 0;
        for (const check_rec & c : g_res) {
            np += c.status == 'P';
            nf += c.status == 'F';
            ni += c.status == 'I';
        }
        printf("%s PP_PW cases=4\n", nf ? "FAIL" : ni ? "INVALID" : "PASS");
        printf("hip-qsa-tok-op: %s (%d passed, %d failed, %d invalid)\n", nf ? "FAIL" : ni ? "INVALID" : "OK", np, nf, ni);
        return nf ? 1 : ni ? 2 : 0;
    }
    // each part is judged against its locked checks (gate): every expected check exactly once and a PASS
    char verdict = 'O';
    int np = 0, nf = 0, ni = 0;
    const auto run_part = [&](const char * name, const std::vector<std::string> & expected, int locked, void (*fn)()) {
        g_part = name;
        fn();
        std::vector<check_rec> got;
        for (const check_rec & c : g_res) if (c.part == name) got.push_back(c);
        const gate_result g = gate(expected, locked, got);
        printf("part %s: %d passed, %d failed, %d invalid; %zu checks expected (locked %d): %d missing, %d unexpected, %d repeated%s%s -> %s\n",
               name, g.n_pass, g.n_fail, g.n_invalid, expected.size(), locked, g.n_missing, g.n_unexpected, g.n_repeated,
               g.first.empty() ? "" : "; first ", g.first.c_str(), g.verdict == 'O' ? "OK" : g.verdict == 'F' ? "FAIL" : "INVALID");
        verdict = verdict == 'F' || g.verdict == 'F' ? 'F' : verdict == 'I' || g.verdict == 'I' ? 'I' : 'O';
        np += g.n_pass; nf += g.n_fail; ni += g.n_invalid;
    };
    if (part.empty() || part == "op") {
        run_part("op", expected_op(), N_OP_CHECKS, [] {
            uint32_t seed = 1;
            for (const set_def & d : grid()) {
                run_set(d, seed++);
            }
        });
    }
    if (part.empty() || part == "refuse") {
        run_part("refuse", expected_refuse(), N_REFUSE_CHECKS, run_refuse);
    }
    ggml_backend_free(g_be);
    printf("hip-qsa-tok-op: %s (%d passed, %d failed, %d invalid)\n", verdict == 'O' ? "OK" : verdict == 'F' ? "FAIL" : "INVALID", np, nf, ni);
    return verdict == 'O' ? 0 : verdict == 'F' ? 1 : 2;
}
