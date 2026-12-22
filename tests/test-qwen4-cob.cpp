// Co-batching of the rows of a request B with the rows of other requests, on the real Qwen4 model with its MTP head (gfx1103).
//
//   test-qwen4-cob -m MODEL --corpus FILE [--depth N] [--depth-other N] [--ctx N] [--shortlist FILE --shortlist-n N]
//                  [--no-kv-unified] [--no-sched-invariant] [--temp-b T[,T]] [--variants LIST] [--arms LIST]
//                  [--states DIR | --write-states DIR] [--fresh-pair [--dump-dir DIR]] [--dump FILE]
//                  [--scope contract|split] [--expect-diff] [--pmin N[,N]] [--u25-off] [--ref-only [--short-b]]
//   --short-b: a single prompt token at s0 for short-list target checks. Only for a standalone class-F reference dump.
//   test-qwen4-cob [--temp-b T[,T]] [--variants LIST] [--arms LIST] [--refs LIST] [--u25-off] --judge [--arms LIST] FILE... [--arms LIST FILE...]...
//                                       compares the dumps of several processes (no model, no GPU); each dump must hold exactly the arms
//                                       planned for it: these options (defaults as for a run), a --arms in the list for the dumps after it;
//                                       --refs: the reference arms per temperature (default ref,ref2,refnx; ref,ref2 for older dumps);
//                                       --u25-off: the dumps are planned as dumps of the U25 arm (a dump of the other arm is left out,
//                                       and without the option a dump of the U25 arm)
//   test-qwen4-cob --self-test          checks the comparator and the state parser on built records (no model, no GPU)
//   --cpu: runs on the CPU (a generated model) to check the harness itself; never a result for the GPU
//   --plant-fault count|pos: the positive controls of the state check (count: B loses its last draft cell after the restores of the
//   first arm; pos: the state of B's draft context read there gets one position moved, same cell count): PASS (rc 0) iff the planted
//   fault was injected and the state check reports exactly that fault (seq, context, place and kind), nothing else
//   --expect-refusal TEXT: the contexts must be refused at their creation by the sched_invariant check with TEXT among its reasons
//   (qwen4-cob-streams: --no-kv-unified, "n_stream > 1"): PASS (rc 0) only on that refusal, FAIL (rc 1) when the contexts are made
//   --check-states: also checks the cells of a sequence after every removal of rows, and B again after the removals of a step (an
//   observation arm: reading a state resolves a pending recurrent replay early, so the run differs from the default arms, its control)
//   --u25-off: the U25 arm, the fail-before of the per-token attention qwen4.qsa_tok: the U25 switch of the library turns qwen4.qsa_tok
//   (and qwen4.qsa_tok_body, which needs it) off in every qwen4exp context of the process, so every graph is class U; the same contract
//   checks with the same expected results (EQ) as the default arm, so a check that differs under class U is a FAIL of this arm (the
//   fail-before; the CPU harness is class U in every arm). The switch is the environment, read once per process (not an arm of
//   --arms): the arm needs exactly LLAMA_TEST_FLAG=1 GGML_KPERF_OFF=qwen4.qsa_tok and no LLAMA_TEST_KPOOL_FORCE, and every other arm
//   no U25 entry off and no mode force (else the process is another arm: INVALID). Its witness lines must show the switch acting
//   (u25=acts class=U qsa_tok=off qsa_tok_body=off): a switch that does not act is a FAIL at the creation. It reads the states of the
//   producer of the default arm (the same start bytes; the states are produced without the switch: refused with --write-states, and a
//   model run of the arm needs --states: it never prefills), and it is refused with --expect-diff, --expect-refusal, --pmin and
//   --plant-fault (arms of their own). Its runs and dumps carry "u25_off" in their configuration.
// Route lines: the default arm and the U25 arm (contract or split scope) keep the route lines of qwen4.qsa_tok that each
//   context prints when it is freed, free their contexts at the end (also a --ref-only child), print them as "ROUTE <line>" and bind
//   them per role (target, mtp) to the counts of the arm (route_verdict): the default arm on the GPU class F (HIT > 0, MISS 0), the U25
//   arm HIT 0 and MISS of reason u25 only, the CPU harness the scheduler-only fixture (HIT 0, MISS of reason sched_only only); the parent
//   also binds the "ROUTES process" line of each fresh process. A count off the arm is a FAIL, missing or unreadable lines INVALID.
//   The other arms do not bind them (nothing printed).
//
// The contexts are those of the server preset: 4 sequences in a unified q8_0 KV cache (one KV stream per sequence with --no-kv-unified),
// n_batch 2048, n_ubatch 1024, flash attention, the MTP draft context (n-max 3, probabilistic drafts, p-min 0), the output limits of the
// server and --sched-invariant (one sequence per ubatch in both contexts). Without --sched-invariant libllama still splits a qwen4exp
// context on gfx1103 per sequence (forced); the fail-before arm (--expect-diff) turns the split off with LLAMA_TEST_FLAG=1 and
// LLAMA_TEST_ONE_SEQ_OFF=1. The ARM line shows the split of both contexts as the library decided it; a split other than the one the arm
// needs (on by --sched-invariant, on by the forced rule without it, off by the override with --expect-diff) is INVALID. B is seq 1 at --depth, A, C and D are seq 0, 2, 3 at
// --depth-other. The script of B (step: phase): s0 prompt piece of 512 tokens (only its last row is an output), s1 decode, s2 draft, s3
// verify of 4 rows keeping 2, s4 draft, s5 verify of 4 rows keeping 4, s6 decode, then the state of B is taken and s7 drafts B alone once
// more (the next proposal: it reads the draft state that B left). The verify rows are fixed text, so every arm decodes the same tokens.
//
// Arms of one variant: cob = the other sequences work in the same calls as B (and draft in the same draft call); sep = they work in calls
// of their own before each call of B (and draft alone before B); the rows they do not keep are removed after the call of B in both arms,
// so both arms put the same rows in the same cells. ref = B alone, the other sequences idle. Variants (the others' work and who drafts):
//   v1 ver4 of A | v2 ver4 of A, C | v3 ver4 of A, C, D | d3 decode of A, C, D | p200 a prompt piece of 200 tokens of A (no draft) |
//   mix ver4 of A, decode of C, a prompt piece of 64 tokens of D (A and C draft).
// Records of B, keyed by request, step, phase and position: the logits (L) and h_nextn (H) rows of its target calls, the drafts (D: tokens,
// Q: candidates id / logit / p per ordinal), the state of B in the target and in the draft context by LOGICAL position (the cells sorted by
// position; per layer the K and V rows, the raw indexer key, the pooled key only in the rows that hold a valid pool; the recurrent part
// and the k-pool record), and the speculative state (pending MTP row). Every record is required with its length, set before the run; a
// key missing on either side or a duplicated key makes the run INVALID. Rows are compared bit for bit (memcmp: the sign of zero counts);
// state rows by a 128-bit hash per row.
//
// Groups (each check: expected EQ or DIFF from the matrix printed at the start; the exit code covers every printed check):
//   ctl-inproc  ref vs a second ref in this process                                        EQ
//   ctl-fresh   B alone in two fresh processes (--fresh-pair: two child processes)        EQ
//   ctl-proc    ref of this process vs the first fresh one                                 EQ
//   ctl-export  ref vs refnx, B alone without the state read before its next proposal      EQ (records before the state read)
//   split       cob vs sep: target rows and the target state of B (Stage A, same layout)  EQ (DIFF with --expect-diff)
//   dstate      cob vs sep: draft state, speculative state, next proposal of B             EQ
//   dprop       cob vs sep: the proposals of B in the script                               EQ
//   alone       cob vs B alone (the fresh ref with --fresh-pair, else ref)                 EQ
//   spec-row    --pmin, each arm: speculative state vs the last accepted verify row        EQ
// --scope split runs ctl-*, split and dstate only (the Stage A same-layout part). --expect-diff (the fail-before arm: --no-sched-invariant
// or a build without one sequence per ubatch) runs ctl-* (EQ) and split (every check DIFF). Exit code: 0 PASS, 1 FAIL (a check off its
// expected result or a state fault: a restore / removal of a verified start that gives other positions or is refused; it stays a FAIL
// when other parts are missing), 2 INVALID (no FAIL, and a harness error, a missing record, a state that does not read or parse, a missing
// model / corpus / GPU, a child without a result).
// --pmin N[,N] (needs LLAMA_TEST_FLAG=1): instead of the variants, N = 3 or 4 sequences 0 .. N-1 with equal roles, each at
// its own state, per temperature (--temp-b, for the drafts and the target samplers of all of them) and per rotation r = 0 .. N-1 of the
// roles: the sequence s takes the p-min exit of draft-mtp at draft step (s + r) mod N (LLAMA_TEST_DRAFT_PMIN, the exit after the
// step's sample) except the one whose step would be N-1, which drafts to n-max (3): drafts of 0, 1, (2,) 3 tokens. Script: s0.draft
// (one draft call of all, or each alone), s1.verify (the sampled token and the draft of each sequence; ONE target call of all
// sequences = the outer verify call of the server, or one call per sequence; after each call the MTP catch-up, the acceptance of each
// sequence of the call by rejection with the target logits and the draft candidates (common_sampler_sample_and_accept_n_rejection, a
// target sampler per sequence) and its common_speculative_accept before the next target call, as the server accepts every slot of a
// call before its next call: with the h_nextn rows on the device the drafter reads the row of the last accepted token at the accept,
// from the rows of the last target call; the rejected rows removed after all calls of the step), the states of every sequence, the draft
// memory made again from the draft states in sequence order (each must be in position order and read back the same: the removed rows
// left holes that s2.next would fill in the order of each arm's calls, i.e. in another cell order per arm), then
// s2.next (the next draft of all, or each alone). Records per sequence S<s>/...: the draft (length + tokens) and candidates, the logits and
// h_nextn rows of the verify rows by row, the accepted tokens, the target / draft / speculative state, the next draft. Every draft
// must show the locked exits (the proposal length and the draws of draft-mtp per sequence, common_speculative_test_draws: k + 1 for an
// exit at step k, 3 to n-max), else INVALID (the exits did not happen in the loop: never judged). Checks per sequence, cob (all in the
// same calls) vs sep (each in calls of its own): split (verify rows, accepted tokens, target state), dprop (the draft of s0), dstate
// (draft and speculative state, the next draft) EQ; accepted tokens that differ are a DIFF of split and of dstate (the states then have
// other lengths and are not compared). spec-row, in every arm: the speculative state of each sequence is its h_nextn record of the
// last accepted verify row (S<s>/s1.verify/r<m>/H, m accepted draft tokens) EQ; a pending row read after another call wrote over the
// rows is a DIFF. ctl-inproc: cob vs a second cob at r = 0. The summary counts the checks per temperature.
// States: by default B, A, C, D are prefilled in this process. --write-states DIR prefills them, writes them with a producer manifest and
// exits; --states DIR reads them (never prefills: a missing file is INVALID) and checks the producer's configuration against its own.
#include "build-info.h"
#include "common.h"
#include "llama.h"
#include "qwen4-gate-lines.h"
#include "sampling.h"
#include "speculative.h"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cinttypes>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <iterator>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <tuple>
#include <vector>

#ifndef _WIN32
#include <sys/wait.h>
#include <unistd.h>
#endif

using bytes  = std::vector<uint8_t>;
using rowset = std::map<std::string, bytes>;

static int n_harness_err = 0;

// --cpu: every RESULT line says that the run checked the harness only
static const char * g_result_tag = "";

static void harness_error(const std::string & what) {
    printf("HARNESS-ERROR %s\n", what.c_str());
    fflush(stdout);
    n_harness_err++;
}

//
// 128-bit row hash (two 64-bit lanes over 8-byte words)
//

static uint64_t fmix64(uint64_t x) {
    x ^= x >> 33; x *= 0xff51afd7ed558ccdull; x ^= x >> 33; x *= 0xc4ceb9fe1a85ec53ull; x ^= x >> 33;
    return x;
}

static void hash128(const uint8_t * p, size_t n, uint8_t * out) {
    uint64_t h1 = 0x9e3779b97f4a7c15ull ^ n, h2 = 0xc2b2ae3d27d4eb4full + n;
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        uint64_t w;
        memcpy(&w, p + i, 8);
        h1 = fmix64(h1 ^ w) + 0x165667b19e3779f9ull;
        h2 = fmix64(h2 + w*0x27d4eb2f165667c5ull) ^ (h2 << 29 | h2 >> 35);
    }
    uint64_t w = 0;
    memcpy(&w, p + i, n - i);
    h1 = fmix64(h1 ^ w ^ ((uint64_t) (n - i) << 56));
    h2 = fmix64(h2 + w + h1);
    memcpy(out, &h1, 8);
    memcpy(out + 8, &h2, 8);
}

static void put_hash(bytes & dst, const uint8_t * p, size_t n) {
    const size_t o = dst.size();
    dst.resize(o + 16);
    hash128(p, n, dst.data() + o);
}

template <typename T>
static void put(bytes & dst, const T & v) {
    const size_t o = dst.size();
    dst.resize(o + sizeof(T));
    memcpy(dst.data() + o, &v, sizeof(T));
}

//
// the state of one sequence by logical position: llama_state_seq_get_data_ext() of a hybrid memory with an indexer cache writes
//   magic, seq id | attention cache | recurrent part | k-pool record | indexer cache
// a cache section: n_stream, then per stream: n_cells, per cell (pos, n_seq_id, ext, seq ids), v_trans, n_layer, n_rot_k, n_rot_v, per
// layer K (type, row size, rows), per layer V (the indexer cache has none). The rows of a cache are written in the order of its physical
// cells; they are put in the order of their positions here. The size of the cell ext is found from the layout (one size must parse).
//

struct kv_sec {
    std::vector<llama_pos> pos;      // per cell, in the order of the state
    std::vector<size_t> pos_off;     // per cell, the offset of its position in the state
    std::vector<const uint8_t *> ext;
    size_t ext_size = 0;
    uint32_t n_layer = 0;
    std::vector<int32_t>  k_type, v_type;
    std::vector<uint64_t> k_row, v_row;
    std::vector<const uint8_t *> k_data, v_data; // per layer, the first row
};

struct reader {
    const uint8_t * p;
    size_t n, o;
    bool ok = true;

    template <typename T> T get() {
        T v{};
        if (!ok || n - o < sizeof(T)) {
            ok = false;
            return v;
        }
        memcpy(&v, p + o, sizeof(T));
        o += sizeof(T);
        return v;
    }
    const uint8_t * take(uint64_t k) {
        if (!ok || n - o < k) {
            ok = false;
            return nullptr;
        }
        const uint8_t * r = p + o;
        o += k;
        return r;
    }
};

static bool parse_kv(reader & r, size_t ext_size, bool has_v, llama_seq_id seq, kv_sec & out) {
    out = {};
    out.ext_size = ext_size;
    const uint32_t n_stream = r.get<uint32_t>();
    if (!r.ok || n_stream == 0 || n_stream > 64) {
        return false;
    }
    bool seen = false;
    for (uint32_t s = 0; s < n_stream; s++) {
        const uint32_t n_cell = r.get<uint32_t>();
        if (!r.ok) {
            return false;
        }
        if (n_cell == 0) {
            continue;
        }
        if (seen) {
            return false; // the cells of one sequence in several streams
        }
        seen = true;
        for (uint32_t c = 0; c < n_cell; c++) {
            const size_t o_pos = r.o;
            const llama_pos pos = r.get<llama_pos>();
            const uint32_t n_seq_id = r.get<uint32_t>();
            const uint8_t * ext = r.take(ext_size);
            if (!r.ok || n_seq_id != 1) {
                return false;
            }
            const llama_seq_id s_id = r.get<llama_seq_id>();
            if (!r.ok || s_id != seq) {
                return false;
            }
            out.pos.push_back(pos);
            out.pos_off.push_back(o_pos);
            out.ext.push_back(ext);
        }
        const uint32_t v_trans = r.get<uint32_t>();
        out.n_layer = r.get<uint32_t>();
        r.get<uint32_t>();
        r.get<uint32_t>();
        if (!r.ok || v_trans != 0 || out.n_layer == 0 || out.n_layer > 1024) {
            return false;
        }
        for (int kv = 0; kv < (has_v ? 2 : 1); kv++) {
            for (uint32_t l = 0; l < out.n_layer; l++) {
                const int32_t type = r.get<int32_t>();
                const uint64_t row = r.get<uint64_t>();
                if (!r.ok || type < 0 || type >= GGML_TYPE_COUNT || row == 0 || row > (1u << 20)) {
                    return false;
                }
                const uint8_t * d = r.take(row*n_cell);
                if (!r.ok) {
                    return false;
                }
                (kv ? out.v_type : out.k_type).push_back(type);
                (kv ? out.v_row  : out.k_row ).push_back(row);
                (kv ? out.v_data : out.k_data).push_back(d);
            }
        }
    }
    return r.ok && seen;
}

static constexpr uint32_t KPOOL_MAGIC = 0x50504b51; // "QKPP", the k-pool record in front of the indexer section

struct seq_state {
    kv_sec attn, idx;
    const uint8_t * recr = nullptr;
    size_t n_recr = 0;
    const uint8_t * kpool = nullptr;
    size_t n_kpool = 0;
    uint32_t kpool_k = 0, kpool_by_order = 0;
    llama_pos valid_pos = -1;
};

// false with a reason when the state does not parse exactly to its end
static bool parse_state(const bytes & b, llama_seq_id seq, seq_state & st, std::string & err) {
    if (b.size() < 8) {
        err = "state shorter than its header";
        return false;
    }
    llama_seq_id hdr_seq;
    memcpy(&hdr_seq, b.data() + 4, sizeof(hdr_seq));
    if (hdr_seq != seq) {
        err = "state header names seq " + std::to_string(hdr_seq);
        return false;
    }
    int n_ok = 0;
    for (const size_t ext_size : { (size_t) 12, (size_t) 0, (size_t) 8, (size_t) 16, (size_t) 4 }) {
        seq_state cand;
        reader r { b.data(), b.size(), 8 };
        if (!parse_kv(r, ext_size, true, seq, cand.attn)) {
            continue;
        }
        const size_t o_recr = r.o;
        // the k-pool record: the first magic after the attention section from which the record and the indexer section parse to the end
        for (size_t o = o_recr; o + 4 <= b.size(); o++) {
            const uint8_t * m = (const uint8_t *) memchr(b.data() + o, KPOOL_MAGIC & 0xff, b.size() - o);
            if (m == nullptr) {
                break;
            }
            o = (size_t) (m - b.data());
            uint32_t magic;
            if (o + 4 > b.size()) {
                break;
            }
            memcpy(&magic, m, 4);
            if (magic != KPOOL_MAGIC) {
                continue;
            }
            reader q { b.data(), b.size(), o + 4 };
            const uint32_t version = q.get<uint32_t>();
            const uint32_t size    = q.get<uint32_t>();
            const uint8_t * rec    = q.take(size);
            if (!q.ok || version != 1 || size != 5*4 + 2*4) {
                continue;
            }
            uint32_t h[5];
            memcpy(h, rec, sizeof(h));
            llama_seq_id rs;
            llama_pos rp;
            memcpy(&rs, rec + 20, 4);
            memcpy(&rp, rec + 24, 4);
            if (h[4] != 1 || rs != seq || h[0] == 0) {
                continue;
            }
            seq_state c2 = cand;
            if (!parse_kv(q, ext_size, false, seq, c2.idx) || q.o != b.size()) {
                continue;
            }
            c2.recr = b.data() + o_recr;
            c2.n_recr = o - o_recr;
            c2.kpool = m;
            c2.n_kpool = 12 + size;
            c2.kpool_k = h[0];
            c2.kpool_by_order = h[3];
            c2.valid_pos = rp;
            if (n_ok == 0) {
                st = c2;
            }
            n_ok++;
            break;
        }
    }
    if (n_ok != 1) {
        err = n_ok == 0 ? "state does not parse (attention | recurrent | k-pool record | indexer)" : "state parses with several cell ext sizes";
        return false;
    }
    for (uint32_t l = 0; l < st.idx.n_layer; l++) {
        if (st.idx.k_row[l] % 2 != 0) {
            err = "indexer row of odd size (raw | pooled key expected)";
            return false;
        }
    }
    if (st.kpool_by_order != 1) {
        err = "k-pool record: pools by position order expected";
        return false;
    }
    return true;
}

// the result of a position check: P_PARSE = the state is missing or does not parse (no evidence: INVALID); P_COUNT, P_WALK, P_RECR,
// P_IDX = a state that parsed holds other positions (a fault of the state: FAIL)
enum pos_res { P_OK, P_PARSE, P_COUNT, P_WALK, P_RECR, P_IDX };

// the cells of the attention and indexer caches hold the positions 0 .. n_pos - 1 once each (parse_state: the indexer cells are the
// attention cells), and the recurrent part is one cell at n_pos - 1; order gets the cells sorted by position
static pos_res check_positions(const seq_state & st, int n_pos, std::vector<size_t> & order, std::string & err) {
    if (st.idx.pos != st.attn.pos) {
        // both sections parsed, and they disagree: a fault of the state (the indexer cells mirror the attention cells)
        err = "the indexer cells hold other positions than the attention cells";
        return P_IDX;
    }
    const size_t n = st.attn.pos.size();
    order.resize(n);
    for (size_t i = 0; i < n; i++) {
        order[i] = i;
    }
    std::sort(order.begin(), order.end(), [&](size_t a, size_t c) { return st.attn.pos[a] < st.attn.pos[c]; });
    if ((int) n != n_pos) {
        err = "the state holds " + std::to_string(n) + " cells, expected " + std::to_string(n_pos);
        return P_COUNT;
    }
    for (size_t i = 0; i < n; i++) {
        if (st.attn.pos[order[i]] != (llama_pos) i) {
            err = "the state does not hold the positions 0 .. " + std::to_string(n_pos - 1) + " once each (cell of rank " + std::to_string(i) +
                " at " + std::to_string(st.attn.pos[order[i]]) + ")";
            return P_WALK;
        }
    }
    // the recurrent part: the format word ("RS" << 16 | version << 8 | flags; flag 1: the cells carry rs_pend) of a state that names
    // its layout, then the cell count and per cell its position first; an older state starts with its cell count (< 2^16)
    uint32_t n_recr = 0;
    llama_pos p_recr = -1;
    size_t o_recr = 0;
    uint32_t w0 = 0;
    if (st.n_recr >= 4) {
        memcpy(&w0, st.recr, 4);
    }
    if ((w0 & 0xffff0000u) == 0x52530000u) {
        if (((w0 >> 8) & 0xffu) != 1 || (w0 & 0xfeu) != 0) {
            char buf[64];
            snprintf(buf, sizeof(buf), "0x%08x", w0);
            err = std::string("the recurrent part starts with a format word of an unknown version or flags: ") + buf;
            return P_PARSE;
        }
        o_recr = 4;
    }
    // the cell count, then (for a count above 0) the position of the first cell: a part too short for them does not parse (no evidence,
    // as recr_count_at() of test-server-sched); a count of 0 is a state without a recurrent cell (a fault of the state)
    if (st.n_recr < o_recr + 4) {
        err = "the recurrent part is too short for its cell count (" + std::to_string(st.n_recr) + " bytes)";
        return P_PARSE;
    }
    memcpy(&n_recr, st.recr + o_recr, 4);
    if (n_recr != 0) {
        if (st.n_recr < o_recr + 8) {
            err = "the recurrent part holds a cell count of " + std::to_string(n_recr) + " without the position of its first cell";
            return P_PARSE;
        }
        memcpy(&p_recr, st.recr + o_recr + 4, 4);
    }
    if (n_recr != 1 || p_recr != (llama_pos) (n_pos - 1)) {
        err = "the recurrent part holds " + std::to_string(n_recr) + " cells at " + std::to_string(p_recr) + ", expected one at " + std::to_string(n_pos - 1);
        return P_RECR;
    }
    return P_OK;
}

static pos_res positions_of(const bytes & b, llama_seq_id seq, int n_pos, std::string & err) {
    seq_state st;
    std::vector<size_t> order;
    if (!parse_state(b, seq, st, err)) {
        return P_PARSE;
    }
    return check_positions(st, n_pos, order, err);
}

static bool positions_ok(const bytes & b, llama_seq_id seq, int n_pos, std::string & err) {
    return positions_of(b, seq, n_pos, err) == P_OK;
}

// the logical records of a state under prefix pre; positions must be exactly 0 .. n_pos - 1 (res: why not)
static bool state_records(const bytes & b, llama_seq_id seq, int n_pos, const std::string & pre, rowset & out, std::string & err,
        pos_res * res = nullptr, bool raw_rows = false) {
    auto write_row = [raw_rows](bytes & dst, const uint8_t * row, size_t n) {
        if (raw_rows) {
            dst.insert(dst.end(), row, row + n);
        } else {
            put_hash(dst, row, n);
        }
    };
    seq_state st;
    std::vector<size_t> order;
    const pos_res pr = !parse_state(b, seq, st, err) ? P_PARSE : check_positions(st, n_pos, order, err);
    if (res) {
        *res = pr;
    }
    if (pr != P_OK) {
        return false;
    }
    const size_t n = st.attn.pos.size();
    bytes & hdr = out[pre + "hdr"];
    hdr.assign(b.begin(), b.begin() + 8);
    bytes & cells = out[pre + "cells"];
    for (size_t i : order) {
        put(cells, st.attn.pos[i]);
        cells.insert(cells.end(), st.attn.ext[i], st.attn.ext[i] + st.attn.ext_size);
    }
    bytes & lay = out[pre + "layout"];
    for (const kv_sec * s : { &st.attn, &st.idx }) {
        put(lay, s->n_layer);
        for (uint32_t l = 0; l < s->n_layer; l++) {
            put(lay, s->k_type[l]);
            put(lay, s->k_row[l]);
            if (!s->v_type.empty()) {
                put(lay, s->v_type[l]);
                put(lay, s->v_row[l]);
            }
        }
    }
    for (uint32_t l = 0; l < st.attn.n_layer; l++) {
        bytes & k = out[pre + "attn.K.l" + std::to_string(l)];
        bytes & v = out[pre + "attn.V.l" + std::to_string(l)];
        for (size_t i : order) {
            write_row(k, st.attn.k_data[l] + i*st.attn.k_row[l], st.attn.k_row[l]);
            write_row(v, st.attn.v_data[l] + i*st.attn.v_row[l], st.attn.v_row[l]);
        }
    }
    bytes & recr = out[pre + "recr"];
    put(recr, (uint64_t) st.n_recr);
    write_row(recr, st.recr, st.n_recr);
    out[pre + "kpool"].assign(st.kpool, st.kpool + st.n_kpool);
    // an indexer row is raw key | pooled key; the pooled half is valid only in the last member (by rank) of a pool that ends before
    // the valid position of the k-pool record
    const uint32_t k = st.kpool_k;
    for (uint32_t l = 0; l < st.idx.n_layer; l++) {
        const uint64_t row = st.idx.k_row[l];
        bytes & raw = out[pre + "idx.raw.l" + std::to_string(l)];
        bytes & pool = out[pre + "idx.pooled.l" + std::to_string(l)];
        for (size_t r = 0; r < n; r++) {
            const uint8_t * d = st.idx.k_data[l] + order[r]*row;
            write_row(raw, d, row/2);
            const llama_pos p = st.attn.pos[order[r]];
            if (r % k == k - 1 && p < st.valid_pos) {
                put(pool, p);
                write_row(pool, d + row/2, row/2);
            }
        }
    }
    return true;
}

//
// records, groups and the comparator
//

enum grp_t { G_CTL_INPROC, G_CTL_FRESH, G_CTL_PROC, G_CTL_NX, G_SPLIT, G_DSTATE, G_DPROP, G_ALONE, G_REP, G_STATE, G_SPEC_ROW, G_COUNT };
static const char * GRP_NAME[G_COUNT] = { "ctl-inproc", "ctl-fresh", "ctl-proc", "ctl-export", "split", "dstate", "dprop", "alone", "repeat", "state",
                                           "spec-row" };

// the group of a record when two arms of the same request are compared (cob vs sep); every record is in alone / ctl-* / repeat
static grp_t key_group(const std::string & k) {
    if (k.find("/end/dft/") != std::string::npos || k.find("/end/spec") != std::string::npos || k.find(".next/") != std::string::npos) {
        return G_DSTATE;
    }
    if (k.find(".draft/") != std::string::npos) {
        return G_DPROP;
    }
    return G_SPLIT;
}

static rowset select(const rowset & r, const std::set<grp_t> & gs) {
    rowset res;
    for (const auto & [k, v] : r) {
        if (gs.count(key_group(k))) {
            res[k] = v;
        }
    }
    return res;
}

// where two records differ, in words
static std::string diff_detail(const std::string & k, const bytes & a, const bytes & b) {
    char buf[256];
    if (a.size() != b.size()) {
        snprintf(buf, sizeof(buf), "size %zu vs %zu", a.size(), b.size());
        return buf;
    }
    const auto ends = [&](const char * s) { return k.size() >= strlen(s) && k.compare(k.size() - strlen(s), strlen(s), s) == 0; };
    if (ends("/L") || ends("/H")) {
        size_t n_d = 0, first = 0;
        for (size_t i = 0; i + 4 <= a.size(); i += 4) {
            if (memcmp(&a[i], &b[i], 4) != 0) {
                first = n_d == 0 ? i/4 : first;
                n_d++;
            }
        }
        float x, y;
        memcpy(&x, &a[first*4], 4);
        memcpy(&y, &b[first*4], 4);
        snprintf(buf, sizeof(buf), "%zu of %zu floats differ, first [%zu] %.9g vs %.9g", n_d, a.size()/4, first, x, y);
        return buf;
    }
    if (ends("/Q")) {
        const size_t m = sizeof(llama_token_data);
        for (size_t i = 0; i + m <= a.size(); i += m) {
            llama_token_data x, y;
            memcpy(&x, &a[i], m);
            memcpy(&y, &b[i], m);
            if (memcmp(&x, &y, m) != 0) {
                snprintf(buf, sizeof(buf), "candidate %zu: id %d / %d, logit %.9g / %.9g, p %.9g / %.9g", i/m, x.id, y.id, x.logit, y.logit, x.p, y.p);
                return buf;
            }
        }
    }
    if (k.find("/end/") != std::string::npos && (k.find(".l") != std::string::npos) && k.find("pooled") == std::string::npos) {
        // per position hashes: the positions whose rows differ
        size_t n_d = 0, first = 0, last = 0;
        for (size_t i = 0; i + 16 <= a.size(); i += 16) {
            if (memcmp(&a[i], &b[i], 16) != 0) {
                first = n_d == 0 ? i/16 : first;
                last = i/16;
                n_d++;
            }
        }
        snprintf(buf, sizeof(buf), "rows of %zu of %zu positions differ, pos %zu..%zu", n_d, a.size()/16, first, last);
        return buf;
    }
    if (k.find("pooled") != std::string::npos) {
        size_t n_d = 0;
        llama_pos first = -1;
        for (size_t i = 0; i + 20 <= a.size(); i += 20) {
            if (memcmp(&a[i], &b[i], 20) != 0) {
                if (n_d == 0) {
                    memcpy(&first, &a[i], 4);
                }
                n_d++;
            }
        }
        snprintf(buf, sizeof(buf), "pooled keys of %zu of %zu pools differ, first at pos %d", n_d, a.size()/20, first);
        return buf;
    }
    size_t i = 0;
    while (i < a.size() && a[i] == b[i]) {
        i++;
    }
    snprintf(buf, sizeof(buf), "first differing byte %zu of %zu", i, a.size());
    return buf;
}

// the order of B's records in the script: step, then position (the state of B is taken after s6, before the next proposal s7)
static std::tuple<int, long, std::string> key_order(const std::string & k) {
    int step = 13;
    long pos = -1;
    if (k.rfind("B/s", 0) == 0) {
        step = 2*atoi(k.c_str() + 3);
        const size_t p = k.find("/p");
        if (p != std::string::npos) {
            pos = atol(k.c_str() + p + 2);
        }
    }
    return { step, pos, k };
}

struct verdict_t {
    int n_checks[G_COUNT] = {};
    int n_bad[G_COUNT] = {};   // checks that did not give the expected result
    int n_diff[G_COUNT] = {};
};

static verdict_t g_v;

// one check: the records of two arms, compared key by key; a key missing on either side is INVALID, never EQ
static void check(grp_t g, const std::string & name, bool expect_eq, const rowset & a, const rowset & b) {
    std::vector<std::string> missing;
    for (const auto & [k, v] : a) {
        if (!b.count(k)) {
            missing.push_back(k);
        }
    }
    for (const auto & [k, v] : b) {
        if (!a.count(k)) {
            missing.push_back(k);
        }
    }
    if (a.empty() || !missing.empty()) {
        harness_error(std::string(GRP_NAME[g]) + " " + name + ": " + (a.empty() ? "no records" : "record " + missing[0] + " missing on one side"));
        return;
    }
    // the first difference in the order of the script
    int n_d = 0;
    std::string first, detail;
    for (const auto & [k, v] : a) {
        const bytes & w = b.at(k);
        if (v.size() != w.size() || memcmp(v.data(), w.data(), v.size()) != 0) {
            if (n_d == 0 || key_order(k) < key_order(first)) {
                first = k;
                detail = diff_detail(k, v, w);
            }
            n_d++;
        }
    }
    const bool eq = n_d == 0;
    const bool ok = eq == expect_eq;
    g_v.n_checks[g]++;
    g_v.n_bad[g] += !ok;
    g_v.n_diff[g] += !eq;
    printf("CHECK %-10s %-46s expect %-4s got %-4s records %d/%zu%s%s%s\n", GRP_NAME[g], name.c_str(), expect_eq ? "EQ" : "DIFF",
            eq ? "EQ" : "DIFF", n_d, a.size(), eq ? "" : " first ", first.c_str(), eq ? "" : (": " + detail).c_str());
    fflush(stdout);
}

//
// the model run
//

static std::string g_log_offload;

// the error lines of the library (the creation check of sched_invariant)
static std::string g_log_errors;

// the split of each context as the library decided it at its creation ("ubatch_one_seq = <value> (<why>)"), in the order of creation
static std::vector<std::string> g_log_one_seq;
// the witness line of each context (LLAMA_CTX_WITNESS), in the order of creation
static std::vector<std::string> g_log_witness;

// the fields of a witness line, by the keys of the library's format in their order: a value runs to the next key (values hold
// spaces: "ubatch_one_seq=1 (forced: ...)", "cfg_u=an attention layer ...", "check=refused: ..."); a missing key, a key out of order or
// text after the last field does not parse
static const char * WIT_KEYS[] = { "arch", "ctx", "attn_devs", "sched_invariant", "ubatch_one_seq", "override", "flash_attn", "trace",
    "test_flag", "u25", "class", "cfg_u", "qsa_tok", "qsa_tok_body", "mode_force", "test_arm", "check" };
static const size_t N_WIT_KEYS = sizeof(WIT_KEYS) / sizeof(WIT_KEYS[0]);

static bool parse_witness(const std::string & line, std::map<std::string, std::string> & f, std::string & err) {
    const std::string pre = "LLAMA_CTX_WITNESS ";
    f.clear();
    if (line.rfind(pre, 0) != 0) {
        err = "no LLAMA_CTX_WITNESS prefix";
        return false;
    }
    size_t pos = pre.size();
    for (size_t k = 0; k < N_WIT_KEYS; k++) {
        const std::string key = std::string(WIT_KEYS[k]) + "=";
        if (line.compare(pos, key.size(), key) != 0) {
            err = "field " + key + " missing or out of order";
            return false;
        }
        pos += key.size();
        size_t end = line.size();
        if (k + 1 < N_WIT_KEYS) {
            end = line.find(std::string(" ") + WIT_KEYS[k + 1] + "=", pos);
            if (end == std::string::npos) {
                err = "field " + std::string(WIT_KEYS[k + 1]) + "= missing";
                return false;
            }
        }
        f[WIT_KEYS[k]] = line.substr(pos, end - pos);
        pos = end + 1;
    }
    return true;
}

// the fields that echo the environment of the process (trace, the test flag, the test arm): a mismatch means the run is not the locked
// arm (INVALID); every other field is an effective value of the context: a mismatch is a FAIL. override= is the split override as the
// library applied it to this context (its request is the environment, see override_request_why)
static bool witness_env_key(const std::string & k) {
    return k == "trace" || k == "test_flag" || k == "test_arm";
}

// the request of the split override is the environment of the process (LLAMA_TEST_FLAG=1 and LLAMA_TEST_ONE_SEQ_OFF=1, the rule of the
// library); an arm needs it exactly with --expect-diff. "" when the request is the arm's, else the reason (the run is another arm)
static std::string override_request_why(bool requested, bool needed) {
    if (requested == needed) {
        return "";
    }
    return std::string("the environment ") + (requested ? "requests" : "does not request") +
        " the split override (LLAMA_TEST_FLAG=1 LLAMA_TEST_ONE_SEQ_OFF=1), the arm " + (needed ? "needs it" : "does not") + "; ";
}

// the request of the U25 switch is the environment of the process too (the rule of the library, llama_qwen4_u25_of: the kperf entries
// qwen4.qsa_tok and qwen4.qsa_tok_body off in GGML_KPERF_OFF and the mode force LLAMA_TEST_KPOOL_FORCE, each acting only with
// LLAMA_TEST_FLAG=1). The list is read as ggml reads it: names separated by ',' or blanks, any case, an entry also off through its family
// (qwen4) or all. The U25 arm (needed) takes exactly LLAMA_TEST_FLAG=1 GGML_KPERF_OFF=qwen4.qsa_tok and no mode force; another arm none
// of these entries and no mode force, with or without the flag (without it the witness says u25=ignored: also not the arm's
// environment). "" when the request is the arm's, else the reason (the run is another arm)
static std::string u25_request_why(const char * test_flag, const char * kperf_off, const char * force, bool needed) {
    const bool flag1 = test_flag != nullptr && strcmp(test_flag, "1") == 0;
    const bool forced = force != nullptr && *force != '\0';
    std::string list = kperf_off != nullptr ? kperf_off : "";
    for (char & c : list) {
        c = c == ',' ? ' ' : (char) tolower((unsigned char) c);
    }
    std::istringstream in(list);
    bool named = false;
    for (std::string w; in >> w; ) {
        named = named || w == "qwen4.qsa_tok" || w == "qwen4.qsa_tok_body" || w == "qwen4" || w == "all";
    }
    if (needed) {
        if (flag1 && kperf_off != nullptr && strcmp(kperf_off, "qwen4.qsa_tok") == 0 && !forced) {
            return "";
        }
        return "the environment (LLAMA_TEST_FLAG=" + std::string(test_flag ? test_flag : "") + " GGML_KPERF_OFF=" + (kperf_off ? kperf_off : "") +
            (forced ? std::string(" LLAMA_TEST_KPOOL_FORCE=") + force : "") +
            ") is not the U25 switch as the arm needs it (LLAMA_TEST_FLAG=1 GGML_KPERF_OFF=qwen4.qsa_tok, no mode force); ";
    }
    if (!named && !forced) {
        return "";
    }
    return "the environment requests the U25 switch (GGML_KPERF_OFF=" + std::string(kperf_off ? kperf_off : "") +
        (forced ? std::string(" LLAMA_TEST_KPOOL_FORCE=") + force : "") + "), the arm does not (the U25 arm is --u25-off); ";
}

// the options of a model run of the U25 arm (not --judge): it reads the states of the default arm's producer (--states: the common class-F
// start; it never prefills) and is none of the arms of their own. "" when the options are the arm's, else the usage text
static std::string u25_usage_why(bool u25_off, bool states, bool states_out, bool expect_diff, bool expect_refusal, bool pmin, bool planted) {
    if (!u25_off) {
        return "";
    }
    if (states_out || expect_diff || expect_refusal || pmin || planted) {
        return "--u25-off takes none of --write-states, --expect-diff, --expect-refusal, --pmin, --plant-fault";
    }
    if (!states) {
        return "--u25-off needs --states DIR (the states of the default arm's producer: the arm never prefills)";
    }
    return "";
}

// the fields of the witness lock that the U25 switch sets (both roles): the U25 arm the switch acting (qwen4.qsa_tok off, and
// qwen4.qsa_tok_body that needs it): every graph class U; another arm the switch idle, class F where a graph of the context can be F
// (no configuration reason, not the scheduler-only arm: class_f)
static void u25_lock(std::map<std::string, std::string> & w, bool u25_off, bool class_f) {
    w["u25"]          = u25_off ? "acts" : "idle";
    w["class"]        = class_f && !u25_off ? "F" : "U";
    w["qsa_tok"]      = u25_off ? "off" : "on";
    w["qsa_tok_body"] = u25_off ? "off" : "on";
}

// every field of a parsed witness line against its locked value: a missing field adds to invalid, a mismatch to fail (an effective
// value) or to invalid (an environment echo)
static void witness_compare(const std::map<std::string, std::string> & f, const std::map<std::string, std::string> & want,
        const std::string & who, std::string & fail, std::string & invalid) {
    for (const auto & w : want) {
        const auto it = f.find(w.first);
        if (it == f.end()) {
            invalid += who + ": " + w.first + " missing; ";
        } else if (it->second != w.second) {
            (witness_env_key(w.first) ? invalid : fail) += who + ": " + w.first + "=" + it->second + ", expected " + w.second + "; ";
        }
    }
}

// the witness lines of a run judged by ROLE (their ctx field), each against the locked values of its role. The first n_required roles
// must have a line (absence is INVALID); a later role is judged when its line is there (a context that was not made prints none). A line
// that does not parse or an environment echo that differs is INVALID; then the effective values of THAT line are not judged (it was
// made under another environment than the locked arm), the other lines still are. env_process: the process itself is not the locked
// arm (a request in its environment, see override_request_why): INVALID, the effective values of no line are judged. A demonstrated
// wrong effective value, an extra line of a role, a role the arm does not make or a line before the line of an earlier role is a FAIL,
// kept whatever else is missing. Returns 0 (as locked), 1 (FAIL) or 2 (INVALID) and the reasons.
static int witness_verdict(const std::vector<std::string> & lines, const std::vector<std::string> & roles,
        const std::map<std::string, std::map<std::string, std::string>> & want, std::string & why, size_t n_required = SIZE_MAX,
        const std::string & env_process = "") {
    std::string fail, invalid = env_process, not_judged;
    std::vector<int> seen(roles.size(), 0);
    std::vector<size_t> at(roles.size(), 0);
    for (size_t i = 0; i < lines.size(); i++) {
        std::map<std::string, std::string> f;
        std::string perr;
        if (!parse_witness(lines[i], f, perr)) {
            invalid += "line " + std::to_string(i + 1) + ": " + perr + "; ";
            continue;
        }
        const std::string role = f["ctx"];
        const auto r = std::find(roles.begin(), roles.end(), role);
        if (r == roles.end()) {
            fail += "line " + std::to_string(i + 1) + ": ctx=" + role + ", a role this arm does not make; ";
            continue;
        }
        const size_t k = (size_t) (r - roles.begin());
        if (seen[k]++ > 0) {
            fail += "line " + std::to_string(i + 1) + ": a second " + role + " line; ";
            continue;
        }
        at[k] = i;
        std::string f_eff, f_env;
        witness_compare(f, want.at(role), role, f_eff, f_env);
        if (f_env.empty() && env_process.empty()) {
            fail += f_eff;
        } else {
            invalid    += f_env;
            not_judged += f_eff;
        }
    }
    for (size_t k = 0; k < roles.size(); k++) {
        if (seen[k] == 0 && k < n_required) {
            invalid += "no " + roles[k] + " line; ";
        }
        // the creation order, judged only when both lines are there (a missing line is absence, not a wrong order)
        for (size_t j = 0; j < k; j++) {
            if (seen[j] > 0 && seen[k] > 0 && at[j] > at[k]) {
                fail += roles[k] + " line before the " + roles[j] + " line (creation order); ";
            }
        }
    }
    const std::string nj = not_judged.empty() ? "" : "(not judged, other environment: " + not_judged + ")";
    if (!fail.empty()) {
        why = fail + (invalid.empty() ? "" : "(also invalid: " + invalid + ")") + nj;
        return 1;
    }
    why = invalid + nj;
    return invalid.empty() ? 0 : 2;
}

// the verdict of the creation of a model arm, after its witness lines (wv, wwhy of witness_verdict): a demonstrated wrong value is a FAIL
// whatever else is missing; then missing evidence, each named: the target or the MTP draft context not made (creation failed, not a
// missing line), a layer not offloaded (off_why), the creation lines of the split not the locked ones
static int creation_verdict(int wv, const std::string & wwhy, bool tgt_made, bool dft_made, const std::string & off_why, bool split_ok,
        const std::string & split_why, std::string & why) {
    if (wv == 1) {
        why = wwhy;
        return 1;
    }
    why = wwhy;
    if (!tgt_made) {
        why += "the target context was not made; ";
    } else if (!dft_made) {
        why += "the MTP draft context was not made (the model needs an MTP head); ";
    }
    why += off_why;
    if (tgt_made && dft_made && !split_ok) {
        why += split_why;
    }
    return wv == 0 && why.empty() ? 0 : 2;
}

// the verdict of a refusal arm: the target must be refused with the locked reason as ONE of the reasons of its error line (deliberate: a
// refusal with several reasons passes an arm that locks one of them). A context that was made, a refusal without the locked reason (the
// error line shows it, with or without a witness line) or a wrong effective value of the witness is a FAIL; no model, a failure
// without a refusal line or a missing / unparseable witness of a right refusal is INVALID
static int refusal_verdict(bool model_loaded, bool ctx_made, const std::string & reasons, bool has_reason, int wv, const std::string & wwhy,
        std::string & why) {
    why = wwhy;
    if (!model_loaded) {
        why += "the model did not load; ";
        return 2;
    }
    if (wv == 1) {
        return 1;
    }
    if (ctx_made) {
        why += "the context was made, not refused; ";
        return 1;
    }
    if (reasons.empty()) {
        why += "the context failed without a refusal line; ";
        return 2;
    }
    if (!has_reason) {
        why += "refused without the locked reason: " + reasons + "; ";
        return 1;
    }
    return wv == 0 ? 0 : 2;
}

// the cfg_u text this harness expects for its configuration (Q8_0 K / V, flash attention, no eval callback, the default k-pool):
// the CPU harness has the device reason, more than one KV stream its own
static std::string expected_cfg_u(bool cpu, int n_stream) {
    std::string r = cpu ? "an attention layer not on a gfx1103 wave32 device" : "";
    if (n_stream > 1) {
        r += (r.empty() ? "" : ", ") + std::string("more than one KV stream");
    }
    return r.empty() ? "none" : r;
}

// the route lines of qwen4.qsa_tok that each qwen4exp context prints when it is freed (src/llama-qsa-tok-route.h), bound per
// role (target, mtp) to the counts of the arm:
//   f           the default arm on the GPU (class F): HIT = inspected > 0, MISS 0 (all, u25, other, every id), no WARN line
//   u25         the U25 arm on the GPU: HIT 0, MISS all = u25 = inspected > 0, other 0, every id 0, one WARN line of reason u25
//   sched-only  the CPU harness, both arms (the scheduler-only fixture: class U whatever the switch does): HIT 0, MISS all =
//               other = sched_only = inspected > 0, u25 0, every other id 0, one WARN line of reason sched_only
// Each role needs its HIT line, one MISS line per reason, its ATTEMPT line with failed 0, the same inspected on each, no DROP line and
// (mtp) the two STORE_ONLY lines, with 0 attention nodes in the mirror graphs. A missing, repeated or unreadable line, a DROP line,
// failed > 0 or inspected 0 (no evidence) is INVALID; a count off the arm is a FAIL (a ubatch of another class or reason, attention in a
// mirror graph). out: the ROUTES lines; returns 0, 1 (FAIL) or 2 (INVALID)
enum route_arm { ROUTE_NONE, ROUTE_F, ROUTE_U25, ROUTE_SCHED_ONLY };
static const char * ROUTE_ARM_NAME[] = { "none", "f", "u25", "sched-only" };
static const char * VERDICT_NAME[] = { "ok", "FAIL", "INVALID" };

static int verdict_fold(int a, int b) {
    return a == 1 || b == 1 ? 1 : a == 2 || b == 2 ? 2 : 0;
}

static int route_verdict(const std::vector<std::string> & lines, route_arm arm, std::vector<std::string> & out) {
    struct role_t {
        int n_hit = 0, n_att = 0, n_drop = 0, n_so_st = 0, n_so_at = 0;
        std::map<std::string, int> n_miss;
        std::map<std::string, int64_t> miss;
        int64_t hit = -1, failed = -1, so_attn = -1;
        std::set<int64_t> insp;
        std::string bad;
    };
    std::map<std::string, role_t> R = { { "target", {} }, { "mtp", {} } };
    std::vector<std::string> reasons = { "all", "u25", "other" };
    for (int id = 0; id < QWEN4_GATE_N_REASON_IDS; id++) {
        reasons.push_back(QWEN4_GATE_REASON_IDS[id]);
    }
    const std::string warn_pre = "QWEN4_QSA_TOK_WARN ";
    int n_warn = 0;
    std::string warn_reasons, other_bad;
    out.clear();
    for (const auto & l : lines) {
        if (l.rfind(warn_pre, 0) == 0) {
            // QWEN4_QSA_TOK_WARN ctx=<target|mtp> class U: <id>[,<id>...]
            n_warn++;
            const size_t c = l.find(" class U: ");
            const std::string ctx = c == std::string::npos ? "" : l.substr(warn_pre.size(), c - warn_pre.size());
            if (ctx != "ctx=target" && ctx != "ctx=mtp") {
                other_bad += "a WARN line that does not parse; ";
            } else {
                warn_reasons += (warn_reasons.empty() ? "" : "|") + l.substr(c + 10);
            }
            continue;
        }
        const bool is_hit  = l.rfind("QWEN4_QSA_TOK_HIT ", 0) == 0;
        const bool is_miss = l.rfind("QWEN4_QSA_TOK_MISS ", 0) == 0;
        const bool is_att  = l.rfind("QWEN4_QSA_TOK_ATTEMPT ", 0) == 0;
        const bool is_drop = l.rfind("QWEN4_QSA_TOK_DROP ", 0) == 0;
        const bool is_so   = l.rfind("QWEN4_QSA_STORE_ONLY ", 0) == 0;
        if (!is_hit && !is_miss && !is_att && !is_drop && !is_so) {
            continue; // the witness and the other information lines are not route lines
        }
        std::map<std::string, std::string> f;
        if (!qwen4_gate_fields(l, f) || !f.count("ctx") || !R.count(f.at("ctx"))) {
            other_bad += "a route line that does not parse or of another role: " + l + "; ";
            continue;
        }
        role_t & r = R[f.at("ctx")];
        int64_t n = 0, m = 0;
        if (is_drop) {
            r.n_drop++;
        } else if (is_att) {
            r.n_att++;
            if (!qwen4_gate_count(f, "failed", r.failed)) {
                r.bad += "an ATTEMPT line without failed; ";
            }
        } else if (is_so) {
            const std::string what = f.count("what") ? f.at("what") : "";
            if (what == "stores") {
                r.n_so_st++;
            } else if (what == "attention_nodes") {
                r.n_so_at++;
                if (!qwen4_gate_count(f, "count", r.so_attn)) {
                    r.bad += "a STORE_ONLY line without a count; ";
                }
            } else {
                r.bad += "a STORE_ONLY line of what=" + what + "; ";
            }
        } else if (!qwen4_gate_count(f, "count", n) || !qwen4_gate_count(f, "inspected", m) || (is_hit && !f.count("kind")) ||
                (is_miss && !f.count("reason"))) {
            r.bad += "a HIT / MISS line without kind, reason, count or inspected; ";
        } else {
            r.insp.insert(m);
            if (is_hit) {
                r.n_hit++;
                r.hit = n;
            } else {
                r.n_miss[f.at("reason")]++;
                r.miss[f.at("reason")] = n;
            }
        }
    }
    int v_all = other_bad.empty() ? 0 : 2;
    for (auto & [role, r] : R) {
        std::string inv = r.bad, fail;
        if (r.n_hit != 1) {
            inv += std::to_string(r.n_hit) + " HIT lines; ";
        }
        for (const auto & rs : reasons) {
            if (r.n_miss[rs] != 1) {
                inv += std::to_string(r.n_miss[rs]) + " MISS lines of reason " + rs + "; ";
            }
        }
        for (const auto & [rs, n] : r.n_miss) {
            if (std::find(reasons.begin(), reasons.end(), rs) == reasons.end()) {
                inv += "a MISS line of the unknown reason " + rs + "; ";
            }
        }
        if (r.n_att != 1) {
            inv += std::to_string(r.n_att) + " ATTEMPT lines; ";
        }
        if (r.n_drop > 0) {
            inv += std::to_string(r.n_drop) + " DROP lines (a log of the route lines failed); ";
        }
        const int n_so = role == "mtp" ? 1 : 0;
        if (r.n_so_st != n_so || r.n_so_at != n_so) {
            inv += std::to_string(r.n_so_st) + " / " + std::to_string(r.n_so_at) + " STORE_ONLY lines (stores / attention_nodes); ";
        }
        if (r.insp.size() > 1) {
            inv += "inspected not the same on every line; ";
        }
        const int64_t insp = r.insp.size() == 1 ? *r.insp.begin() : -1;
        auto M = [&](const char * k) { return r.miss.count(k) ? r.miss.at(k) : (int64_t) -1; };
        int64_t ids = 0, ids_off = 0;
        std::string ids_s;
        for (int id = 0; id < QWEN4_GATE_N_REASON_IDS; id++) {
            const int64_t c = M(QWEN4_GATE_REASON_IDS[id]);
            if (c > 0) {
                ids += c;
                ids_off += arm == ROUTE_SCHED_ONLY && strcmp(QWEN4_GATE_REASON_IDS[id], "sched_only") == 0 ? 0 : c;
                ids_s += (ids_s.empty() ? "" : ",") + std::string(QWEN4_GATE_REASON_IDS[id]) + ":" + std::to_string(c);
            }
        }
        if (inv.empty()) {
            // the counts are readable: they must add up, show evidence, and be the arm's
            if (r.hit + M("all") != insp || M("u25") + M("other") != M("all")) {
                inv += "the counts do not add up (HIT + MISS all = inspected, u25 + other = all); ";
            }
            if (insp == 0) {
                inv += "no ubatch inspected (no evidence); ";
            }
            if (r.failed > 0) {
                inv += "failed=" + std::to_string(r.failed) + " (a staged ubatch that did not settle: its class is unknown); ";
            }
            if (arm == ROUTE_F && M("all") > 0) {
                fail += "MISS all=" + std::to_string(M("all")) + " (class-U ubatches in the class-F arm); ";
            }
            if (arm != ROUTE_F && r.hit > 0) {
                fail += "HIT=" + std::to_string(r.hit) + " (class-F ubatches: the arm is class U in every ubatch); ";
            }
            if (arm == ROUTE_U25 && (M("other") > 0 || ids > 0)) {
                fail += "MISS other=" + std::to_string(M("other")) + " ids=" + (ids_s.empty() ? "none" : ids_s) + " (a reason other than u25); ";
            }
            if (arm == ROUTE_SCHED_ONLY && (M("u25") > 0 || ids_off > 0 || M("sched_only") != M("all"))) {
                fail += "MISS u25=" + std::to_string(M("u25")) + " ids=" + (ids_s.empty() ? "none" : ids_s) + " (a reason other than sched_only); ";
            }
            if (role == "mtp" && r.so_attn > 0) {
                fail += "attention_nodes=" + std::to_string(r.so_attn) + " in the mirror graphs (expected 0); ";
            }
        }
        const int v = !fail.empty() ? 1 : !inv.empty() ? 2 : 0;
        v_all = verdict_fold(v_all, v);
        std::string why = fail + inv;
        while (!why.empty() && (why.back() == ' ' || why.back() == ';')) {
            why.pop_back();
        }
        char buf[256];
        snprintf(buf, sizeof(buf), " hit=%" PRId64 " miss_all=%" PRId64 " miss_u25=%" PRId64 " miss_other=%" PRId64 " ids=%s inspected=%" PRId64
                " failed=%" PRId64, r.hit, M("all"), M("u25"), M("other"), ids_s.empty() ? "none" : ids_s.c_str(), insp, r.failed);
        out.push_back("ROUTES ctx=" + role + " arm=" + ROUTE_ARM_NAME[arm] + " verdict=" + VERDICT_NAME[v] + buf +
                (role == "mtp" ? " mirror_attn=" + std::to_string(r.so_attn) : std::string()) + (why.empty() ? "" : " why=" + why));
    }
    // one WARN line per process for a class-U arm (its first class-U ubatch), with the arm's reason; none for the class-F arm
    const std::string warn_want = arm == ROUTE_U25 ? "u25" : arm == ROUTE_SCHED_ONLY ? "sched_only" : "";
    int vw = 0;
    std::string ww;
    if (arm == ROUTE_F && n_warn > 0) {
        vw = 1;
        ww = "a WARN line in the class-F arm";
    } else if (arm != ROUTE_F && n_warn != 1) {
        vw = 2;
        ww = std::to_string(n_warn) + " WARN lines (expected 1 per process)";
    } else if (arm != ROUTE_F && warn_reasons != warn_want) {
        vw = 1;
        ww = "reason " + warn_reasons + " (expected " + warn_want + ")";
    }
    v_all = verdict_fold(v_all, vw);
    out.push_back("ROUTES warn arm=" + std::string(ROUTE_ARM_NAME[arm]) + " verdict=" + VERDICT_NAME[vw] + " lines=" + std::to_string(n_warn) +
            " reasons=" + (warn_reasons.empty() ? "none" : warn_reasons) + (ww.empty() ? "" : " why=" + ww));
    while (!other_bad.empty() && (other_bad.back() == ' ' || other_bad.back() == ';')) {
        other_bad.pop_back();
    }
    out.push_back("ROUTES process arm=" + std::string(ROUTE_ARM_NAME[arm]) + " verdict=" + VERDICT_NAME[v_all] +
            (other_bad.empty() ? "" : " why=" + other_bad));
    return v_all;
}

// the route verdict of a fresh process from its log text: its one "ROUTES process arm=<arm> verdict=<v>" line; -1 when it has none (it
// stopped before it bound its lines), INVALID (2) when the line is repeated or of another arm
static int child_route_verdict(const std::string & text, route_arm arm, std::string & why) {
    const std::string pre = "ROUTES process arm=" + std::string(ROUTE_ARM_NAME[arm]) + " verdict=";
    int n = 0, n_any = 0, v = 2;
    std::istringstream in(text);
    for (std::string l; std::getline(in, l); ) {
        n_any += l.rfind("ROUTES process ", 0) == 0;
        if (l.rfind(pre, 0) == 0) {
            n++;
            const std::string w = l.substr(pre.size(), l.find(' ', pre.size()) - pre.size());
            v = w == "ok" ? 0 : w == "FAIL" ? 1 : 2;
        }
    }
    if (n != 1 || n_any != 1) {
        why = std::to_string(n_any) + " ROUTES process lines, " + std::to_string(n) + " of the arm " + ROUTE_ARM_NAME[arm] + " (expected 1)";
        return n_any == 0 ? -1 : 2;
    }
    why = "";
    return v;
}

// the route verdicts of a run (this process, the fresh processes; -1: not bound, the run stopped before) folded with the line of the
// summary: a FAIL first, then missing evidence
static int route_fold(route_arm arm, int self, const std::vector<int> & child, std::string & line) {
    auto name = [](int v) { return v < 0 ? "not bound (the run stopped before)" : VERDICT_NAME[v]; };
    int v = self < 0 ? 2 : self;
    line = "arm " + std::string(ROUTE_ARM_NAME[arm]) + ": this process " + name(self);
    for (size_t i = 0; i < child.size(); i++) {
        v = verdict_fold(v, child[i] < 0 ? 2 : child[i]);
        line += ", fresh " + std::to_string(i + 1) + " " + name(child[i]);
    }
    return v;
}

// the routes of this run: the arm (ROUTE_NONE: not bound), this process and the fresh processes
struct route_res {
    route_arm        arm  = ROUTE_NONE;
    int              self = -1;
    std::vector<int> child;
};
static route_res g_route;

// the witness and route lines of the contexts of this process (INFO lines: kept here, bound by route_verdict)
static qwen4_gate_lines g_gate;

static void log_cb(ggml_log_level level, const char * text, void *) {
    g_gate.add(text);
    if (strncmp(text, "QWEN4_Q8_", sizeof("QWEN4_Q8_") - 1) == 0 ||
            strncmp(text, "MOE_DOWN4_HIT ", sizeof("MOE_DOWN4_HIT ") - 1) == 0 ||
            strncmp(text, "QWEN4_KPOOL_MEAN4_HIT ", sizeof("QWEN4_KPOOL_MEAN4_HIT ") - 1) == 0 ||
            strncmp(text, "QWEN4_MTP_MIRROR_SCHED ", sizeof("QWEN4_MTP_MIRROR_SCHED ") - 1) == 0) {
        fputs(text, stdout);
    }
    if (strncmp(text, "QWEN4_KPOOL_DECODE ", sizeof("QWEN4_KPOOL_DECODE ") - 1) == 0) {
        fputs(text, stdout);
    }
    if (strstr(text, "layers to GPU") != nullptr) {
        g_log_offload = text;
    }
    if (const char * p = strstr(text, "ubatch_one_seq        = ")) {
        std::string v = p + strlen("ubatch_one_seq        = ");
        while (!v.empty() && (v.back() == '\n' || v.back() == '\r')) {
            v.pop_back();
        }
        g_log_one_seq.push_back(v);
    }
    if (level == GGML_LOG_LEVEL_ERROR || level == GGML_LOG_LEVEL_WARN) {
        fputs(text, stderr);
    }
    if (level == GGML_LOG_LEVEL_ERROR) {
        g_log_errors += text;
    }
    if (strncmp(text, "LLAMA_CTX_WITNESS ", 18) == 0) {
        std::string w = text;
        while (!w.empty() && (w.back() == '\n' || w.back() == '\r')) {
            w.pop_back();
        }
        g_log_witness.push_back(w);
    }
}

struct env_t {
    llama_model   * model   = nullptr;
    llama_context * ctx     = nullptr;
    llama_context * ctx_dft = nullptr;
    int             n_vocab = 0;
    int64_t         n_embd_h = 0;
    common_params   params;
    std::vector<llama_token> corpus;
};

static env_t E;

static const size_t OFF[4] = { 0, 100000, 160000, 220000 }; // text offset of seq 0..3 in the corpus

static llama_token tok_at(llama_seq_id s, int pos) {
    return E.corpus[(OFF[s] + (size_t) pos) % E.corpus.size()];
}

// the size is an upper bound: writing the state first resolves a pending recurrent replay, which can make it smaller
static bool state_get(llama_context * ctx, llama_seq_id s, bytes & buf) {
    const size_t n = llama_state_seq_get_size_ext(ctx, s, LLAMA_STATE_SEQ_FLAGS_NONE);
    buf.resize(n);
    const size_t m = n > 0 ? llama_state_seq_get_data_ext(ctx, buf.data(), buf.size(), s, LLAMA_STATE_SEQ_FLAGS_NONE) : 0;
    if (m > n) {
        harness_error("the state writer reports " + std::to_string(m) + " bytes for a state of at most " + std::to_string(n));
        return false;
    }
    buf.resize(m);
    return m > 0;
}

static bool state_set(llama_context * ctx, llama_seq_id s, const bytes & buf) {
    return !buf.empty() && llama_state_seq_set_data_ext(ctx, buf.data(), buf.size(), s, LLAMA_STATE_SEQ_FLAGS_NONE) == buf.size();
}

// the memory positions of seq s in both contexts, for a message
static std::string mem_pos(llama_seq_id s) {
    std::string res;
    for (llama_context * c : { E.ctx, E.ctx_dft }) {
        llama_memory_t m = llama_get_memory(c);
        res += std::string(res.empty() ? "target " : ", draft ") + std::to_string(llama_memory_seq_pos_min(m, s)) + ".." +
            std::to_string(llama_memory_seq_pos_max(m, s));
    }
    return res;
}

// --check-states: the cells are also checked after every removal of rows (an observation arm: reading a state resolves a pending
// recurrent replay, so these reads change the path of the next call; the arms without it are the control)
static bool g_check_states = false;

// a fault of a state that was verified before (producer, --states): the restore or a removal of a verified start gave a wrong layout,
// or refused: a FAIL of the state check, kept as such; a state that cannot be read or parsed is missing evidence instead
// (a harness error: INVALID)
enum fault_kind { F_COUNT, F_WALK, F_RECR, F_RESTORE, F_RM, F_CHILD, F_IDX };
static const char * FAULT_NAME[] = { "cell count", "positions", "recurrent part", "restore refused", "removal refused", "FAIL in a fresh process",
                                     "indexer positions" };

static fault_kind fault_of(pos_res r) {
    return r == P_COUNT ? F_COUNT : r == P_WALK ? F_WALK : r == P_RECR ? F_RECR : F_IDX;
}

struct fault_t {
    std::string  where;
    llama_seq_id seq;
    bool         draft;
    fault_kind   kind;
    bool operator==(const fault_t & o) const { return where == o.where && seq == o.seq && draft == o.draft && kind == o.kind; }
};

static std::vector<fault_t> g_faults;

// the verdict of a planted run (0 PASS, 1 FAIL, 2 INVALID): PASS iff the plant was made and the state check saw exactly that fault and
// nothing else; the expected fault is taken off only when the plant was made (without the injection every fault seen is a real one, a
// FAIL); a fault other than the planted one is a FAIL also when the plant could not be made or parts are missing; no plant and no
// fault, or harness errors without a fault, is INVALID; the plant made but not seen is a FAIL
static int planted_verdict(bool injected, const std::vector<fault_t> & faults, const fault_t & expect, int n_bad, int n_harness) {
    const bool exact = injected && faults.size() == 1 && faults[0] == expect;
    if (exact && n_bad == 1 && n_harness == 0) {
        return 0;
    }
    const bool other = (int) faults.size() != (exact ? 1 : 0) || n_bad > (int) faults.size();
    if (!other && (!injected || n_harness > 0)) {
        return 2;
    }
    return 1;
}

static void fault(const fault_t & f, const std::string & what) {
    g_faults.push_back(f);
    g_v.n_checks[G_STATE]++;
    g_v.n_bad[G_STATE]++;
    g_v.n_diff[G_STATE]++;
    printf("CHECK %-10s %s: seq %d in the %s context: FAULT (%s): %s (memory %s)\n", GRP_NAME[G_STATE], f.where.c_str(), f.seq,
            f.draft ? "draft" : "target", FAULT_NAME[f.kind], what.c_str(), mem_pos(f.seq).c_str());
    fflush(stdout);
}

// --plant-fault count|pos: positive controls of the state check, each bound to the fault it must give (exactly one, at the check after
// the restores of the first arm, B = seq 1 in the draft context):
//   count: B's last position is removed from the draft context after the restores (a real removal; the check sees one cell less)
//   pos:   the state of B's draft context read by that check gets one position moved past the end (synthetic, the cell count stays):
//          only the walk over the positions can see it
enum plant_t { PLANT_NONE, PLANT_COUNT, PLANT_POS };
static plant_t g_plant      = PLANT_NONE;
static bool    g_planted    = false;      // asked for: the matrix expects exactly the planted fault
static bool    g_plant_open = false;      // not injected yet
static bool    g_plant_done = false;      // injected, and the injection did what it should
static fault_t g_plant_expect;

// pos plant: the cell at position n - 2 is moved to n in the attention and the indexer section of the state bytes; only a clean
// layout is planted (both sections parse, hold the same cells and the positions 0 .. n - 1), so no earlier fault is overwritten and no
// offset outside a parsed section is written
static bool plant_pos(bytes & b, llama_seq_id s, int n) {
    seq_state st;
    std::string err;
    std::vector<size_t> order;
    if (!parse_state(b, s, st, err) || check_positions(st, n, order, err) != P_OK ||
            st.idx.pos_off.size() != st.attn.pos_off.size()) {
        return false;
    }
    for (size_t i = 0; i < st.attn.pos.size(); i++) {
        if (st.attn.pos[i] == n - 2) {
            const llama_pos p = n;
            memcpy(b.data() + st.attn.pos_off[i], &p, sizeof(p));
            memcpy(b.data() + st.idx.pos_off[i], &p, sizeof(p));
            return true;
        }
    }
    return false;
}

// seq s holds the positions 0 .. n - 1 once each in the attention and indexer caches of the target (and of the draft context with
// dft), its recurrent part is at n - 1: read from the state of each context (a hybrid memory's min / max cannot show a hole)
static bool seq_is(llama_seq_id s, int n, const std::string & where, bool tgt = true, bool dft = true) {
    for (llama_context * c : { E.ctx, E.ctx_dft }) {
        if ((c == E.ctx && !tgt) || (c == E.ctx_dft && !dft)) {
            continue;
        }
        bytes b;
        std::string err;
        if (!state_get(c, s, b)) {
            harness_error(where + ": the state of seq " + std::to_string(s) + " could not be read");
            return false;
        }
        if (g_plant == PLANT_POS && g_plant_open && s == 1 && c == E.ctx_dft) {
            g_plant_open = false;
            // a state that is not clean is checked as it is (its own fault or INVALID), not planted
            std::string e0;
            if (positions_of(b, s, n, e0) == P_OK) {
                g_plant_done = plant_pos(b, s, n);
                if (!g_plant_done) {
                    harness_error(where + ": the planted position could not be written");
                    return false;
                }
            }
        }
        const pos_res pr = positions_of(b, s, n, err);
        if (pr == P_PARSE) {
            harness_error(where + ": the state of seq " + std::to_string(s) + " does not parse: " + err);
            return false;
        }
        if (pr != P_OK) {
            fault({ where, s, c == E.ctx_dft, fault_of(pr) }, err);
            return false;
        }
        g_v.n_checks[G_STATE]++;
    }
    return true;
}

struct seqstate {
    int n = 0;
    bytes tgt, dft, spec;
};

static seqstate S[4];

static bool file_rw(const std::string & path, bytes & buf, bool write) {
    if (write) {
        std::ofstream f(path, std::ios::binary);
        f.write((const char *) buf.data(), (std::streamsize) buf.size());
        return (bool) f;
    }
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        return false;
    }
    buf.assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
    return !buf.empty();
}

static std::string hex_hash(const bytes & b) {
    uint8_t h[16];
    hash128(b.data(), b.size(), h);
    char s[33];
    for (int i = 0; i < 16; i++) {
        snprintf(s + 2*i, 3, "%02x", h[i]);
    }
    return s;
}

// a state file read with --states is the one of the producer manifest when a line "<path> <size> <hash>" of it has the same file name,
// size and hash (the manifest lies in the same directory, so the directory is not compared), not when its hash is somewhere in the text
static bool manifest_names(const std::string & m, const std::string & path, size_t size, const std::string & h) {
    auto name = [](const std::string & f) {
        const size_t i = f.rfind('/');
        return i == std::string::npos ? f : f.substr(i + 1);
    };
    std::stringstream ss(m);
    std::string line;
    while (std::getline(ss, line)) {
        const size_t p2 = line.rfind(' ');
        const size_t p1 = p2 == std::string::npos || p2 == 0 ? std::string::npos : line.rfind(' ', p2 - 1);
        if (p1 != std::string::npos && name(line.substr(0, p1)) == name(path) && line.substr(p1 + 1, p2 - p1 - 1) == std::to_string(size) &&
                line.substr(p2 + 1) == h) {
            return true;
        }
    }
    return false;
}

// a refused removal of a verified suffix is a fault (FAIL), recorded here: callers only stop
static bool mem_rm(llama_seq_id s, llama_pos p0, const std::string & where) {
    for (llama_context * c : { E.ctx, E.ctx_dft }) {
        if (!llama_memory_seq_rm(llama_get_memory(c), s, p0, -1)) {
            fault({ where + ": removal from " + std::to_string(p0), s, c == E.ctx_dft, F_RM }, "llama_memory_seq_rm returned false");
            return false;
        }
    }
    return !g_check_states || seq_is(s, p0, where + ": after the removal");
}

// prefill seq s to n tokens in calls of one sequence of at most n_ubatch tokens (the server pieces), then keep its state
static bool prefill(common_speculative * spec, llama_seq_id s, int n) {
    llama_memory_clear(llama_get_memory(E.ctx), true);
    llama_memory_clear(llama_get_memory(E.ctx_dft), true);
    common_speculative_reset(spec, s);
    const int n_ub = (int) llama_n_ubatch(E.ctx);
    for (int pos = 0; pos < n; ) {
        const int m = std::min(n_ub, n - pos);
        common_batch b(E.ctx);
        for (int i = 0; i < m; i++) {
            b.add(tok_at(s, pos + i), pos + i, s, pos + i + 1 == n);
        }
        if (llama_process(E.ctx, LLAMA_PROCESS_TYPE_DECODE, b.get()) != 0 || !common_speculative_process(spec, b)) {
            harness_error("prefill of seq " + std::to_string(s) + " failed at " + std::to_string(pos));
            return false;
        }
        pos += m;
    }
    llama_synchronize(E.ctx);
    S[s].n = n;
    std::string err;
    if (!state_get(E.ctx, s, S[s].tgt) || !positions_ok(S[s].tgt, s, n, err)) {
        harness_error("seq " + std::to_string(s) + " after its prefill, target state: " + (err.empty() ? "none" : err));
        return false;
    }
    if (!state_get(E.ctx_dft, s, S[s].dft) || !positions_ok(S[s].dft, s, n, err)) {
        harness_error("seq " + std::to_string(s) + " after its prefill, draft state: " + (err.empty() ? "none" : err));
        return false;
    }
    if (!common_speculative_get_state(spec, s, S[s].spec) || S[s].spec.empty()) {
        harness_error("seq " + std::to_string(s) + " after its prefill: no speculative state");
        return false;
    }
    return true;
}

//
// one arm of one variant
//

struct run_t {
    std::string name;     // the arm, for messages
    common_speculative * spec = nullptr;
    float temp_b = 0.6f;
    int  len[4]     = {};
    bool drafted[4] = {}; // the sequence drafted in this run, so an accepted draft can be reported (common_speculative_accept)
    rowset rows;          // the records of B
};

// the work of one sequence in a call: n tokens from its text at its length; all rows are outputs for a generated run, the last one for a
// prompt piece
struct work_t {
    llama_seq_id s;
    int  n;
    bool gen;
    int  keep; // generated run: rows kept after the call (1 + accepted drafts)
};

static void rec(run_t & R, const std::string & key, const void * data, size_t size) {
    if (R.rows.count(key)) {
        harness_error("record " + key + " written twice");
        return;
    }
    R.rows[key].assign((const uint8_t *) data, (const uint8_t *) data + size);
}

static std::string pkey(const std::string & tag, int pos, const char * what) {
    return "B/" + tag + "/p" + std::to_string(pos) + "/" + what;
}

// one decode call of the target holding the runs of ws in this order, then the MTP catch-up of the draft context with the same batch and
// the acceptance of each generated run; the rows of B are recorded under tag. With rm_later the rows a generated run does not keep are
// removed from the memories later (rm_later gets (seq, first removed position)), so that separate calls leave the cells of a co-batched one.
static bool call(run_t & R, const std::vector<work_t> & ws, const std::string & tag, std::vector<std::pair<llama_seq_id, int>> * rm_later = nullptr) {
    common_batch b(E.ctx);
    std::vector<std::pair<int32_t, int>> outs_b; // (batch index, position) of B's output rows
    std::vector<std::pair<int32_t, int>> rows_b; // (batch index, position) of the h rows of B: all rows of a generated run, every 64th and
                                                 // the last 8 of a prompt piece
    for (const auto & w : ws) {
        for (int i = 0; i < w.n; i++) {
            const int  pos = R.len[w.s] + i;
            const bool out = w.gen || i == w.n - 1;
            const int32_t idx = b.add(tok_at(w.s, pos), pos, w.s, out);
            if (w.s == 1) {
                if (w.gen || i % 64 == 63 || i >= w.n - 8) {
                    rows_b.emplace_back(idx, pos);
                }
                if (out) {
                    outs_b.emplace_back(idx, pos);
                }
            }
        }
    }
    const int rc = llama_process(E.ctx, LLAMA_PROCESS_TYPE_DECODE, b.get());
    if (rc != 0) {
        harness_error(tag + ": llama_process returned " + std::to_string(rc));
        return false;
    }
    llama_synchronize(E.ctx);
    for (const auto & [idx, pos] : outs_b) {
        const float * l = llama_get_logits_ith(E.ctx, idx);
        if (l == nullptr) {
            harness_error(tag + ": no logits row");
            return false;
        }
        rec(R, pkey(tag, pos, "L"), l, (size_t) E.n_vocab*sizeof(float));
    }
    // the h_nextn rows of every row of B: on the device (MTP draft with device rows) or on the host
    std::vector<float> h(E.n_embd_h);
    for (const auto & [idx, pos] : rows_b) {
        const float * hp = nullptr;
        if (llama_get_embeddings_nextn_rows(E.ctx, idx, 1, h.data())) {
            hp = h.data();
        } else {
            hp = llama_get_embeddings_nextn_ith(E.ctx, idx);
        }
        if (hp == nullptr) {
            harness_error(tag + ": no h_nextn row");
            return false;
        }
        rec(R, pkey(tag, pos, "H"), hp, (size_t) E.n_embd_h*sizeof(float));
    }
    if (!common_speculative_process(R.spec, b)) {
        harness_error(tag + ": common_speculative_process failed");
        return false;
    }
    for (const auto & w : ws) {
        R.len[w.s] += w.gen ? w.keep : w.n;
        if (w.gen) {
            if (w.keep < w.n) {
                if (rm_later) {
                    rm_later->emplace_back(w.s, R.len[w.s]);
                } else if (!mem_rm(w.s, R.len[w.s], R.name + ": " + tag)) {
                    return false;
                }
            }
            // the run of another sequence is fixed text, not its draft: without a draft of its own there is nothing to accept, its
            // pending row stays the last row of the run (the same in every variant)
            if (R.drafted[w.s] || w.keep == 1) {
                common_speculative_accept(R.spec, w.s, (uint16_t) (w.keep - 1));
            }
        }
    }
    return true;
}

static const int N_DRAFT = 3;

// one draft call for the sequences in seqs (the token after the current length is the sampled one), the draft rows removed afterwards as
// in the server; B's drafts are recorded under tag
static bool draft(run_t & R, const std::vector<llama_seq_id> & seqs, const std::string & tag) {
    llama_tokens prompt[4], res[4];
    std::vector<std::vector<llama_token_data>> resq[4];
    for (llama_seq_id s : seqs) {
        for (int p = 0; p < R.len[s]; p++) {
            prompt[s].push_back(tok_at(s, p));
        }
        auto & dp = common_speculative_get_draft_params(R.spec, s);
        dp = {};
        dp.drafting = true;
        dp.n_max    = N_DRAFT;
        dp.pos0     = R.len[s];
        dp.id_last  = tok_at(s, R.len[s]);
        dp.prompt   = &prompt[s];
        dp.result   = &res[s];
        dp.result_q = &resq[s];
        dp.temp     = s == 1 ? R.temp_b : 1.0f;
        dp.seed     = 1234 + 1111*(uint32_t) s;
    }
    if (!common_speculative_draft(R.spec)) {
        // a failed draft decode call gives no proposal: this arm has no evidence
        harness_error(R.name + ": " + tag + ": a draft decode call failed");
        return false;
    }
    for (llama_seq_id s : seqs) {
        R.drafted[s] = true;
        if (!llama_memory_seq_rm(llama_get_memory(E.ctx_dft), s, R.len[s], -1)) {
            fault({ R.name + ": " + tag + ": removal of the draft rows", s, true, F_RM }, "llama_memory_seq_rm returned false");
            return false;
        }
        if (g_check_states && !seq_is(s, R.len[s], R.name + ": " + tag + ": after removing the draft rows", false, true)) {
            return false;
        }
        if (res[s].size() != (size_t) N_DRAFT || resq[s].size() != res[s].size()) {
            harness_error(tag + ": seq " + std::to_string(s) + " drafted " + std::to_string(res[s].size()) + " tokens (" +
                    std::to_string(resq[s].size()) + " candidate lists), expected " + std::to_string(N_DRAFT));
            return false;
        }
        if (s != 1) {
            continue;
        }
        rec(R, "B/" + tag + "/D", res[1].data(), res[1].size()*sizeof(llama_token));
        for (size_t k = 0; k < resq[1].size(); k++) {
            if (resq[1][k].empty()) {
                harness_error(tag + ": an empty candidate list");
                return false;
            }
            rec(R, "B/" + tag + "/o" + std::to_string(k) + "/Q", resq[1][k].data(), resq[1][k].size()*sizeof(llama_token_data));
        }
    }
    return true;
}

// the other sequences' work next to one step of B, and which of them draft next to B
struct vdef {
    std::string id, name;
    std::vector<work_t> work;
    std::vector<llama_seq_id> drafting;
};

static const std::vector<vdef> & variants() {
    static const std::vector<vdef> vs = {
        { "v1",   "ver4 x1 (A)",                     { { 0, 4, true, 2 } },                                        { 0 } },
        { "v2",   "ver4 x2 (A, C)",                  { { 0, 4, true, 2 }, { 2, 4, true, 2 } },                     { 0, 2 } },
        { "v3",   "ver4 x3 (A, C, D)",               { { 0, 4, true, 2 }, { 2, 4, true, 2 }, { 3, 4, true, 2 } },  { 0, 2, 3 } },
        { "d3",   "dec1 x3 (A, C, D)",               { { 0, 1, true, 1 }, { 2, 1, true, 1 }, { 3, 1, true, 1 } },  { 0, 2, 3 } },
        { "p200", "prompt 200 (A), no drafts",       { { 0, 200, false, 0 } },                                     { } },
        { "mix",  "ver4 A, dec1 C, p64 D (A, C draft)", { { 0, 4, true, 3 }, { 2, 1, true, 1 }, { 3, 64, false, 0 } }, { 0, 2 } },
    };
    return vs;
}

// the script of B; the records it must give are listed by expected_records()
struct bstep {
    const char * phase;
    int n, keep; // n 0: a draft
};

static bstep SCRIPT[] = {
    { "prompt", 512, 0 }, { "decode", 1, 1 }, { "draft", 0, 0 }, { "verify", 4, 2 }, { "draft", 0, 0 }, { "verify", 4, 4 }, { "decode", 1, 1 },
};

static std::string step_tag(int i, const char * phase) {
    return "s" + std::to_string(i) + "." + phase;
}

// the required records of B (key -> length; 0 = any non-empty length) for B starting at n0; the state records are checked by their parser
static std::map<std::string, size_t> expected_records(int n0) {
    std::map<std::string, size_t> res;
    int len = n0;
    int i = 0;
    for (const auto & st : SCRIPT) {
        const std::string tag = step_tag(i++, st.phase);
        if (st.n == 0) {
            res["B/" + tag + "/D"] = N_DRAFT*sizeof(llama_token);
            for (int k = 0; k < N_DRAFT; k++) {
                res["B/" + tag + "/o" + std::to_string(k) + "/Q"] = 0;
            }
            continue;
        }
        const bool gen = st.keep > 0;
        for (int r = 0; r < st.n; r++) {
            if (gen || r == st.n - 1) {
                res[pkey(tag, len + r, "L")] = (size_t) E.n_vocab*sizeof(float);
            }
            if (gen || r % 64 == 63 || r >= st.n - 8) {
                res[pkey(tag, len + r, "H")] = (size_t) E.n_embd_h*sizeof(float);
            }
        }
        len += gen ? st.keep : st.n;
    }
    const std::string tag = step_tag(i, "next");
    res["B/" + tag + "/D"] = N_DRAFT*sizeof(llama_token);
    for (int k = 0; k < N_DRAFT; k++) {
        res["B/" + tag + "/o" + std::to_string(k) + "/Q"] = 0;
    }
    res["B/end/spec"] = 0;
    return res;
}

static int script_len(int n0) {
    int len = n0;
    for (const auto & st : SCRIPT) {
        len += st.n == 0 ? 0 : st.keep > 0 ? st.keep : st.n;
    }
    return len;
}

enum arm_t { M_REF, M_COB, M_SEP };

// export_end: the state of B is read at the end of the script, before its next proposal (reading a state can resolve a pending
// recurrent replay first); the ctl-export control runs B alone without that read
static bool run_arm(const std::string & name, arm_t mode, const vdef * v, float temp_b, run_t & R, bool export_end = true) {
    llama_memory_clear(llama_get_memory(E.ctx), true);
    llama_memory_clear(llama_get_memory(E.ctx_dft), true);
    R.name = name;
    R.temp_b = temp_b;
    R.spec = common_speculative_init(E.params.speculative, 4);
    if (R.spec == nullptr) {
        harness_error(name + ": common_speculative_init failed");
        return false;
    }
    bool ok = true;
    for (llama_seq_id s = 0; s < 4 && ok; s++) {
        // the states were verified when they were read: a refused restore is a fault
        for (llama_context * c : { E.ctx, E.ctx_dft }) {
            if (ok && !state_set(c, s, c == E.ctx ? S[s].tgt : S[s].dft)) {
                fault({ name + ": restore", s, c == E.ctx_dft, F_RESTORE }, "llama_state_seq_set_data_ext did not read the whole state");
                ok = false;
            }
        }
        common_speculative_reset(R.spec, s);
        common_speculative_set_state(R.spec, s, S[s].spec);
        llama_tokens toks;
        for (int p = 0; p < S[s].n; p++) {
            toks.push_back(tok_at(s, p));
        }
        common_speculative_begin(R.spec, s, toks);
        R.len[s] = S[s].n;
    }
    if (ok && g_plant != PLANT_NONE && g_plant_open) {
        g_plant_expect = { name + ": after the restores", 1, true, g_plant == PLANT_COUNT ? F_COUNT : F_WALK };
        if (g_plant == PLANT_COUNT) {
            g_plant_open = false;
            llama_memory_t m = llama_get_memory(E.ctx_dft);
            g_plant_done = llama_memory_seq_rm(m, 1, S[1].n - 1, -1) && llama_memory_seq_pos_max(m, 1) == S[1].n - 2;
            if (!g_plant_done) {
                harness_error(name + ": the planted removal did not happen (memory " + mem_pos(1) + ")");
                ok = false;
            }
        }
    }
    // all four restored, then checked, before the first call reads them (a later restore could damage an earlier one)
    for (llama_seq_id s = 0; s < 4 && ok; s++) {
        ok = seq_is(s, S[s].n, name + ": after the restores");
    }

    const std::vector<work_t> none;
    const std::vector<work_t> & others = mode == M_REF ? none : v->work;
    const std::vector<llama_seq_id> drafting = mode == M_REF ? std::vector<llama_seq_id>{} : v->drafting;

    int i_step = 0;
    for (const auto & st : SCRIPT) {
        if (!ok) {
            break;
        }
        const std::string tag = step_tag(i_step++, st.phase);
        if (st.n == 0) {
            std::vector<llama_seq_id> seqs = drafting;
            if (mode == M_SEP) {
                for (llama_seq_id s : seqs) {
                    ok = ok && draft(R, { s }, tag + ".other");
                }
                seqs.clear();
            }
            seqs.push_back(1);
            ok = ok && draft(R, seqs, tag);
            continue;
        }
        std::vector<work_t> ws = others;
        // separate: a call for each run; the rows the other runs do not keep are removed after the call of B, as after the co-batched
        // call, so every cell holds the same row in both forms (a removal before the call of B would let B's rows take those cells)
        std::vector<std::pair<llama_seq_id, int>> rm_later;
        if (mode == M_SEP) {
            for (const auto & w : ws) {
                ok = ok && call(R, { w }, tag + ".other", &rm_later);
            }
            ws.clear();
        }
        ws.push_back({ 1, st.n, st.keep > 0, st.keep });
        ok = ok && call(R, ws, tag);
        for (const auto & [s, p0] : rm_later) {
            ok = ok && mem_rm(s, p0, name + ": " + tag);
        }
        // --check-states: a removal after B's own check could still change B: B is checked once more after the removals of the step
        // (in both forms, which remove the same rows)
        bool removed = !rm_later.empty();
        for (const auto & w : ws) {
            removed = removed || (w.gen && w.keep < w.n);
        }
        if (ok && g_check_states && removed) {
            ok = seq_is(1, R.len[1], name + ": " + tag + ": after the removals of the step");
        }
    }
    if (ok && export_end) {
        llama_synchronize(E.ctx);
        bytes st, sd, sp;
        const int n_b = script_len(S[1].n);
        // the target, the draft and the speculative state of B each on their own; every outcome is recorded (a fault stays a FAIL
        // also when another part is missing)
        bool all_ok = true;
        for (int part = 0; part < 2; part++) {
            const bool is_dft = part == 1;
            bytes & b = is_dft ? sd : st;
            const char * pn = is_dft ? "draft" : "target";
            pos_res pr = P_OK;
            std::string e;
            if (!state_get(is_dft ? E.ctx_dft : E.ctx, 1, b)) {
                harness_error(name + ": the " + pn + " state of B could not be read");
                all_ok = false;
            } else if (!state_records(b, 1, n_b, is_dft ? "B/end/dft/" : "B/end/tgt/", R.rows, e, &pr)) {
                if (pr == P_PARSE) {
                    harness_error(name + ": the " + pn + " state of B at the end does not parse: " + e);
                } else {
                    fault({ name + ": end of the script", 1, is_dft, fault_of(pr) }, e);
                }
                all_ok = false;
            }
        }
        if (!common_speculative_get_state(R.spec, 1, sp) || sp.empty()) {
            harness_error(name + ": the speculative state of B could not be read");
            all_ok = false;
        } else {
            rec(R, "B/end/spec", sp.data(), sp.size());
        }
        ok = all_ok;
    }
    // the next proposal: B drafts alone from the state it left
    ok = ok && draft(R, { 1 }, step_tag(i_step, "next"));
    if (ok) {
        // every required record with its length, and no other record but the state records
        auto exp = expected_records(S[1].n);
        if (!export_end) {
            exp.erase("B/end/spec");
        }
        for (const auto & [k, n] : exp) {
            auto it = R.rows.find(k);
            if (it == R.rows.end() || it->second.empty() || (n > 0 && it->second.size() != n) ||
                    (k.size() > 2 && k.compare(k.size() - 2, 2, "/Q") == 0 && it->second.size() % sizeof(llama_token_data) != 0)) {
                harness_error(name + ": record " + k + (it == R.rows.end() ? " missing" : " has the wrong length"));
                ok = false;
                break;
            }
        }
        for (const auto & [k, v] : R.rows) {
            if (!exp.count(k) && (k.rfind("B/end/", 0) != 0 || !export_end)) {
                harness_error(name + ": unexpected record " + k);
                ok = false;
                break;
            }
        }
    }
    common_speculative_free(R.spec);
    R.spec = nullptr;
    printf("  arm %-52s %s (%zu records of B)\n", name.c_str(), ok ? "ok" : "FAILED", R.rows.size());
    fflush(stdout);
    return ok;
}

//
// --pmin (T-A7 r1): sequences with equal roles, forced p-min exits inside the draft loop, one outer verify call
//

static int pm_exit(int n, int rot, llama_seq_id s) {
    const int k = (s + rot) % n;
    return k == n - 1 ? -1 : k; // -1: no exit, it drafts to n-max
}

static int pm_len(int n, int rot, llama_seq_id s) {
    return pm_exit(n, rot, s) < 0 ? N_DRAFT : pm_exit(n, rot, s);
}

static std::string pm_hook(int n, int rot) {
    std::string res;
    for (llama_seq_id s = 0; s < n; s++) {
        if (pm_exit(n, rot, s) >= 0) {
            res += (res.empty() ? "" : ",") + std::to_string(s) + ":" + std::to_string(pm_exit(n, rot, s));
        }
    }
    return res;
}

struct pm_seq {
    llama_token  id_last = 0;
    llama_tokens hist;      // the tokens before id_last
    llama_tokens res;       // the last draft
    std::vector<std::vector<llama_token_data>> resq;
    llama_tokens acc;       // the accepted tokens of the verify (the accepted drafts, then the sampled one)
    std::vector<int32_t> idxs;
    common_sampler * smpl = nullptr;
};

static int g_pm_invalid = 0;

// one draft call of the sequences in seqs; every one must show its locked exit (else INVALID: the run has no evidence)
static bool pm_draft(run_t & R, pm_seq * q, int n, int rot, const std::vector<llama_seq_id> & seqs, const std::string & tag) {
    for (llama_seq_id s = 0; s < 4; s++) {
        common_speculative_get_draft_params(R.spec, s) = {};
    }
    for (llama_seq_id s : seqs) {
        q[s].res.clear();
        q[s].resq.clear();
        auto & dp = common_speculative_get_draft_params(R.spec, s);
        dp.drafting = true;
        dp.n_max    = N_DRAFT;
        dp.pos0     = R.len[s];
        dp.id_last  = q[s].id_last;
        dp.prompt   = &q[s].hist;
        dp.result   = &q[s].res;
        dp.result_q = &q[s].resq;
        dp.temp     = R.temp_b;
        dp.seed     = 1234 + 1111*(uint32_t) s;
    }
    if (!common_speculative_draft(R.spec)) {
        harness_error(R.name + ": " + tag + ": a draft decode call failed");
        return false;
    }
    for (llama_seq_id s : seqs) {
        if (!llama_memory_seq_rm(llama_get_memory(E.ctx_dft), s, R.len[s], -1)) {
            fault({ R.name + ": " + tag + ": removal of the draft rows", s, true, F_RM }, "llama_memory_seq_rm returned false");
            return false;
        }
        const int k      = pm_exit(n, rot, s);
        const int want_n = pm_len(n, rot, s);
        const int want_d = k < 0 ? N_DRAFT : k + 1;
        const int draws  = common_speculative_test_draws(R.spec, s);
        if ((int) q[s].res.size() != want_n || q[s].resq.size() != q[s].res.size() || draws != want_d) {
            printf("INVALID: %s: %s: seq %d: the locked %s did not happen in the draft loop (proposal %zu tokens, %zu candidate lists, draws %d; "
                   "locked %d tokens, draws %d)\n", R.name.c_str(), tag.c_str(), s, k < 0 ? "draft to n-max" : ("p-min exit at step " + std::to_string(k)).c_str(),
                   q[s].res.size(), q[s].resq.size(), draws, want_n, want_d);
            fflush(stdout);
            g_pm_invalid++;
            return false;
        }
        const std::string pre = "S" + std::to_string(s) + "/" + tag + "/";
        llama_tokens d = { (llama_token) q[s].res.size() };
        d.insert(d.end(), q[s].res.begin(), q[s].res.end());
        rec(R, pre + "D", d.data(), d.size()*sizeof(llama_token));
        for (size_t j = 0; j < q[s].resq.size(); j++) {
            if (q[s].resq[j].empty()) {
                harness_error(R.name + ": " + tag + ": an empty candidate list");
                return false;
            }
            rec(R, pre + "o" + std::to_string(j) + "/Q", q[s].resq[j].data(), q[s].resq[j].size()*sizeof(llama_token_data));
        }
    }
    return true;
}

// one target call holding the verify rows (the sampled token and the draft) of the sequences in seqs, the MTP catch-up, the acceptance
static bool pm_verify_call(run_t & R, pm_seq * q, const std::vector<llama_seq_id> & seqs, const std::string & tag) {
    common_batch b(E.ctx);
    for (llama_seq_id s : seqs) {
        q[s].idxs.clear();
        for (int t = 0; t <= (int) q[s].res.size(); t++) {
            const llama_token tok = t == 0 ? q[s].id_last : q[s].res[t - 1];
            q[s].idxs.push_back(b.add(tok, R.len[s] + t, s, true));
        }
    }
    const int rc = llama_process(E.ctx, LLAMA_PROCESS_TYPE_DECODE, b.get());
    if (rc != 0) {
        harness_error(R.name + ": " + tag + ": llama_process returned " + std::to_string(rc));
        return false;
    }
    llama_synchronize(E.ctx);
    std::vector<float> h(E.n_embd_h);
    for (llama_seq_id s : seqs) {
        const std::string pre = "S" + std::to_string(s) + "/" + tag + "/r";
        for (size_t t = 0; t < q[s].idxs.size(); t++) {
            const int32_t idx = q[s].idxs[t];
            const float * l = llama_get_logits_ith(E.ctx, idx);
            const float * hp = llama_get_embeddings_nextn_rows(E.ctx, idx, 1, h.data()) ? h.data() : llama_get_embeddings_nextn_ith(E.ctx, idx);
            if (l == nullptr || hp == nullptr) {
                harness_error(R.name + ": " + tag + ": no logits or h_nextn row");
                return false;
            }
            rec(R, pre + std::to_string(t) + "/L", l, (size_t) E.n_vocab*sizeof(float));
            rec(R, pre + std::to_string(t) + "/H", hp, (size_t) E.n_embd_h*sizeof(float));
        }
    }
    if (!common_speculative_process(R.spec, b)) {
        harness_error(R.name + ": " + tag + ": common_speculative_process failed");
        return false;
    }
    for (llama_seq_id s : seqs) {
        q[s].acc = common_sampler_sample_and_accept_n_rejection(q[s].smpl, E.ctx, q[s].idxs, q[s].res, q[s].resq);
        if (q[s].acc.empty() || q[s].acc.size() > q[s].res.size() + 1) {
            harness_error(R.name + ": " + tag + ": seq " + std::to_string(s) + " accepted " + std::to_string(q[s].acc.size()) + " tokens");
            return false;
        }
        rec(R, "S" + std::to_string(s) + "/" + tag + "/A", q[s].acc.data(), q[s].acc.size()*sizeof(llama_token));
    }
    return true;
}

static bool pm_run(const std::string & name, int n, int rot, bool cob, float temp, run_t & R) {
    llama_memory_clear(llama_get_memory(E.ctx), true);
    llama_memory_clear(llama_get_memory(E.ctx_dft), true);
    R.name   = name;
    R.temp_b = temp;
    const std::string hook = pm_hook(n, rot);
    common_set_env("LLAMA_TEST_DRAFT_PMIN", hook);
    R.spec = common_speculative_init(E.params.speculative, 4);
    common_set_env("LLAMA_TEST_DRAFT_PMIN", "");
    if (R.spec == nullptr) {
        harness_error(name + ": common_speculative_init failed");
        return false;
    }
    pm_seq q[4];
    bool ok = true;
    for (llama_seq_id s = 0; s < n && ok; s++) {
        for (llama_context * c : { E.ctx, E.ctx_dft }) {
            if (ok && !state_set(c, s, c == E.ctx ? S[s].tgt : S[s].dft)) {
                fault({ name + ": restore", s, c == E.ctx_dft, F_RESTORE }, "llama_state_seq_set_data_ext did not read the whole state");
                ok = false;
            }
        }
        common_speculative_reset(R.spec, s);
        common_speculative_set_state(R.spec, s, S[s].spec);
        for (int p = 0; p < S[s].n; p++) {
            q[s].hist.push_back(tok_at(s, p));
        }
        common_speculative_begin(R.spec, s, q[s].hist);
        R.len[s]     = S[s].n;
        q[s].id_last = tok_at(s, S[s].n);
        common_params_sampling sp = E.params.sampling;
        sp.temp = temp;
        sp.seed = 4321 + (uint32_t) s;
        q[s].smpl = common_sampler_init(E.model, sp);
        ok = ok && q[s].smpl != nullptr;
    }
    for (llama_seq_id s = 0; s < n && ok; s++) {
        ok = seq_is(s, S[s].n, name + ": after the restores");
    }
    std::vector<llama_seq_id> all;
    for (llama_seq_id s = 0; s < n; s++) {
        all.push_back(s);
    }

    // s0.draft
    if (ok) {
        if (cob) {
            ok = pm_draft(R, q, n, rot, all, "s0.draft");
        } else {
            for (llama_seq_id s : all) {
                ok = ok && pm_draft(R, q, n, rot, { s }, "s0.draft");
            }
        }
    }
    // s1.verify: the calls, then for each sequence its accepted tokens, the removal of the rejected rows and the acceptance in the drafter.
    // The acceptance of a sequence in the drafter comes before the next target call, as in the server (it accepts every slot of a call
    // before its next call): with the h_nextn rows on the device, common_speculative_accept reads the row of the last accepted token from
    // the rows of the last target call, and the next call writes its rows from row 0 again. So sep accepts each sequence right after its
    // own call; the rejected rows are removed after all calls in both arms (the same cells).
    if (ok) {
        if (cob) {
            ok = pm_verify_call(R, q, all, "s1.verify");
        } else {
            for (llama_seq_id s : all) {
                ok = ok && pm_verify_call(R, q, { s }, "s1.verify");
                if (ok) {
                    common_speculative_accept(R.spec, s, (uint16_t) (q[s].acc.size() - 1));
                }
            }
        }
    }
    for (llama_seq_id s = 0; s < n && ok; s++) {
        const int m = (int) q[s].acc.size() - 1;
        q[s].hist.push_back(q[s].id_last);
        q[s].hist.insert(q[s].hist.end(), q[s].acc.begin(), q[s].acc.begin() + m);
        R.len[s] += 1 + m;
        ok = mem_rm(s, R.len[s], name + ": s1.verify");
        if (cob) {
            common_speculative_accept(R.spec, s, (uint16_t) m);
        }
        q[s].id_last = q[s].acc.back();
    }
    // the states of every sequence, then s2.next
    if (ok) {
        llama_synchronize(E.ctx);
    }
    std::vector<bytes> dft(n);
    for (llama_seq_id s = 0; s < n && ok; s++) {
        const std::string pre = "S" + std::to_string(s) + "/end/";
        for (int part = 0; part < 2 && ok; part++) {
            const bool is_dft = part == 1;
            bytes b;
            pos_res pr = P_OK;
            std::string e;
            if (!state_get(is_dft ? E.ctx_dft : E.ctx, s, b)) {
                harness_error(name + ": the " + (is_dft ? "draft" : "target") + " state of seq " + std::to_string(s) + " could not be read");
                ok = false;
            } else if (!state_records(b, s, R.len[s], pre + (is_dft ? "dft/" : "tgt/"), R.rows, e, &pr)) {
                if (pr == P_PARSE) {
                    harness_error(name + ": the state of seq " + std::to_string(s) + " does not parse: " + e);
                } else {
                    fault({ name + ": after the verify", s, is_dft, fault_of(pr) }, e);
                }
                ok = false;
            } else if (is_dft) {
                dft[s] = b;
            }
        }
        bytes sp;
        if (ok && (!common_speculative_get_state(R.spec, s, sp) || sp.empty())) {
            harness_error(name + ": the speculative state of seq " + std::to_string(s) + " could not be read");
            ok = false;
        }
        if (ok) {
            rec(R, pre + "spec", sp.data(), sp.size());
        }
    }
    // the same draft layout in both arms for s2.next: the attention of a class-U context adds in cell order
    if (ok) {
        llama_memory_clear(llama_get_memory(E.ctx_dft), true);
    }
    for (llama_seq_id s = 0; s < n && ok; s++) {
        seq_state st;
        std::string e;
        bytes b;
        if (!parse_state(dft[s], s, st, e) || !std::is_sorted(st.attn.pos.begin(), st.attn.pos.end())) {
            harness_error(name + ": the draft state of seq " + std::to_string(s) + " is not in position order" + (e.empty() ? "" : ": " + e));
            ok = false;
        } else if (!state_set(E.ctx_dft, s, dft[s]) || !state_get(E.ctx_dft, s, b) || b != dft[s]) {
            fault({ name + ": the draft memory made again for s2.next", s, true, F_RESTORE }, "the draft state does not read back the same");
            ok = false;
        }
    }
    if (ok) {
        if (cob) {
            ok = pm_draft(R, q, n, rot, all, "s2.next");
        } else {
            for (llama_seq_id s : all) {
                ok = ok && pm_draft(R, q, n, rot, { s }, "s2.next");
            }
        }
    }
    for (llama_seq_id s = 0; s < n; s++) {
        if (q[s].smpl) {
            common_sampler_free(q[s].smpl);
        }
    }
    common_speculative_free(R.spec);
    R.spec = nullptr;
    printf("  arm %-52s %s (%zu records; LLAMA_TEST_DRAFT_PMIN=%s; accepted", name.c_str(), ok ? "ok" : "FAILED", R.rows.size(), hook.c_str());
    for (llama_seq_id s = 0; s < n; s++) {
        printf(" %d/%d", (int) q[s].acc.size() - 1, pm_len(n, rot, s));
    }
    printf(")\n");
    fflush(stdout);
    return ok;
}

// one sequence of two pmin arms: its accepted tokens first (other accepted tokens give states of other lengths: a DIFF of split and
// dstate, not compared further), then split / dprop / dstate key by key
static void pm_check(const std::string & name, llama_seq_id s, const rowset & a, const rowset & b) {
    const std::string pre = "S" + std::to_string(s) + "/";
    rowset x, y;
    for (const auto & [k, v] : a) {
        if (k.rfind(pre, 0) == 0) {
            x[k] = v;
        }
    }
    for (const auto & [k, v] : b) {
        if (k.rfind(pre, 0) == 0) {
            y[k] = v;
        }
    }
    const std::string ka = pre + "s1.verify/A";
    if (x.count(ka) && y.count(ka) && x.at(ka) != y.at(ka)) {
        for (grp_t g : { G_SPLIT, G_DSTATE }) {
            g_v.n_checks[g]++;
            g_v.n_bad[g]++;
            g_v.n_diff[g]++;
            printf("CHECK %-10s %-46s expect EQ   got DIFF first %s: the accepted tokens differ (%zu vs %zu tokens)\n", GRP_NAME[g],
                    (name + " S" + std::to_string(s)).c_str(), ka.c_str(), x.at(ka).size()/sizeof(llama_token), y.at(ka).size()/sizeof(llama_token));
        }
        check(G_DPROP, name + " S" + std::to_string(s), true, select(x, { G_DPROP }), select(y, { G_DPROP }));
        return;
    }
    check(G_SPLIT,  name + " S" + std::to_string(s), true, select(x, { G_SPLIT }),  select(y, { G_SPLIT }));
    check(G_DPROP,  name + " S" + std::to_string(s), true, select(x, { G_DPROP }),  select(y, { G_DPROP }));
    check(G_DSTATE, name + " S" + std::to_string(s), true, select(x, { G_DSTATE }), select(y, { G_DSTATE }));
}

// spec-row, one pmin arm: the speculative state of each sequence after the step (the pending MTP row) is the h_nextn row of its last
// accepted verify row as its own target call gave it (S<s>/s1.verify/r<m>/H); a row that a later call wrote over is a DIFF
static void pm_spec_row(const std::string & name, int n, const rowset & r) {
    for (llama_seq_id s = 0; s < n; s++) {
        const std::string pre = "S" + std::to_string(s) + "/";
        const auto a = r.find(pre + "s1.verify/A");
        const int  m = a == r.end() ? -1 : (int) (a->second.size()/sizeof(llama_token)) - 1;
        const std::string ks = pre + "end/spec";
        const std::string kh = pre + "s1.verify/r" + std::to_string(m) + "/H";
        const auto sp = r.find(ks);
        const auto h  = m < 0 ? r.end() : r.find(kh);
        if (sp == r.end() || h == r.end()) {
            harness_error(std::string(GRP_NAME[G_SPEC_ROW]) + " " + name + " S" + std::to_string(s) + ": record " +
                    (sp == r.end() ? ks : m < 0 ? pre + "s1.verify/A" : kh) + " missing");
            continue;
        }
        if (sp->second.size() != h->second.size()) {
            harness_error(std::string(GRP_NAME[G_SPEC_ROW]) + " " + name + " S" + std::to_string(s) + ": the speculative state (" +
                    std::to_string(sp->second.size()) + " bytes) is not one h_nextn row (" + std::to_string(h->second.size()) + " bytes)");
            continue;
        }
        check(G_SPEC_ROW, name + " S" + std::to_string(s) + " vs r" + std::to_string(m) + "/H", true, rowset{ { ks, sp->second } },
                rowset{ { ks, h->second } });
    }
}

//
// dumps: the records of every arm of a process (for --fresh-pair and --judge)
//

static const char DUMP_MAGIC[8] = { 'Q', 'C', 'O', 'B', 'D', 'M', 'P', '2' };

static void w_str(std::ofstream & f, const std::string & s) {
    const uint64_t n = s.size();
    f.write((const char *) &n, 8);
    f.write(s.data(), (std::streamsize) n);
}

static bool r_str(std::ifstream & f, std::string & s) {
    uint64_t n = 0;
    if (!f.read((char *) &n, 8) || n > (1ull << 32)) {
        return false;
    }
    s.resize(n);
    return (bool) f.read(&s[0], (std::streamsize) n);
}

static bool dump_write(const std::string & path, const std::string & config, const std::map<std::string, rowset> & arms) {
    std::ofstream f(path, std::ios::binary);
    f.write(DUMP_MAGIC, 8);
    w_str(f, config);
    const uint64_t n_arms = arms.size();
    f.write((const char *) &n_arms, 8);
    for (const auto & [name, rows] : arms) {
        w_str(f, name);
        const uint64_t n = rows.size();
        f.write((const char *) &n, 8);
        for (const auto & [k, v] : rows) {
            w_str(f, k);
            w_str(f, std::string(v.begin(), v.end()));
        }
    }
    f.write("END.", 4);
    return (bool) f;
}

static bool dump_read(const std::string & path, std::string & config, std::map<std::string, rowset> & arms) {
    std::ifstream f(path, std::ios::binary);
    char m[8];
    if (!f.read(m, 8) || memcmp(m, DUMP_MAGIC, 8) != 0 || !r_str(f, config)) {
        return false;
    }
    uint64_t n_arms = 0;
    if (!f.read((char *) &n_arms, 8)) {
        return false;
    }
    for (uint64_t a = 0; a < n_arms; a++) {
        std::string name;
        uint64_t n = 0;
        if (!r_str(f, name) || !f.read((char *) &n, 8) || arms.count(name)) {
            return false;
        }
        rowset & rows = arms[name];
        for (uint64_t i = 0; i < n; i++) {
            std::string k, v;
            if (!r_str(f, k) || !r_str(f, v) || rows.count(k)) {
                return false;
            }
            rows[k].assign(v.begin(), v.end());
        }
    }
    char end[4];
    return f.read(end, 4) && memcmp(end, "END.", 4) == 0 && f.peek() == EOF;
}

//
// verdict
//

// RESULT: a check that did not give the expected result or a state fault is a FAIL and stays one, also when other parts of the run are
// missing; without such a FAIL, missing evidence (a harness error, a group without checks) is INVALID
static int finish(const std::vector<bool> & judged) {
    printf("\nSUMMARY\n");
    const bool fault_seen = !g_faults.empty();
    for (const auto & f : g_faults) {
        if (f.kind == F_CHILD) {
            printf("  fault      %s: sequence and context unknown here (the child's log names them): %s\n", f.where.c_str(), FAULT_NAME[f.kind]);
        } else {
            printf("  fault      %s: seq %d, %s context: %s\n", f.where.c_str(), f.seq, f.draft ? "draft" : "target", FAULT_NAME[f.kind]);
        }
    }
    int n_bad = 0, n_all = 0;
    for (int g = 0; g < G_COUNT; g++) {
        if (!judged[g] && !(g == G_STATE && g_v.n_checks[g] > 0)) {
            continue;
        }
        printf("  %-10s checks %3d  not as expected %3d  (DIFF %d)\n", GRP_NAME[g], g_v.n_checks[g], g_v.n_bad[g], g_v.n_diff[g]);
        n_bad += g_v.n_bad[g];
        n_all += g_v.n_checks[g];
        if (g_v.n_checks[g] == 0 && !g_planted) {
            // the groups after a fault ran no check: the FAIL stands, they are not counted as missing
            printf("  %-10s ran no check%s\n", GRP_NAME[g], fault_seen ? " (stopped by a state fault)" : "");
            n_harness_err += !fault_seen;
        }
    }
    printf("  harness errors %d\n", n_harness_err);
    // the route lines of this process and of the fresh ones, in a bound arm
    int rv = 0;
    if (g_route.arm != ROUTE_NONE) {
        std::string line;
        rv = route_fold(g_route.arm, g_route.self, g_route.child, line);
        printf("  routes     %s\n", line.c_str());
    }
    if (g_planted) {
        // --plant-fault: PASS iff the planted fault was injected and the state check saw exactly that fault, and nothing else
        const bool injected = g_plant_done;
        const bool exact    = injected && g_faults.size() == 1 && g_faults[0] == g_plant_expect;
        printf("  planted    %s: injected %s; expected the fault \"%s\", seq %d, %s context: %s; faults seen %zu: %s\n",
                g_plant == PLANT_COUNT ? "count" : "pos", injected ? "yes" : "NO", g_plant_expect.where.c_str(), g_plant_expect.seq,
                g_plant_expect.draft ? "draft" : "target", FAULT_NAME[g_plant_expect.kind], g_faults.size(), exact ? "exactly that one" : "NOT that one");
        const int v = planted_verdict(injected, g_faults, g_plant_expect, n_bad, n_harness_err);
        printf("RESULT %s%s\n", v == 0 ? "PASS" : v == 1 ? "FAIL" : "INVALID", g_result_tag);
        return v;
    }
    if (n_bad > 0 || rv == 1) {
        printf("RESULT FAIL%s%s%s\n", g_result_tag, rv == 1 ? " (the route lines are off the arm)" : "",
                n_harness_err > 0 || rv == 2 ? " (the FAIL stands; other parts of the run are missing)" : "");
        return 1;
    }
    if (n_harness_err > 0 || n_all == 0 || rv == 2) {
        printf("RESULT INVALID%s\n", g_result_tag);
        return 2;
    }
    printf("RESULT PASS%s\n", g_result_tag);
    return 0;
}

static std::vector<std::string> split_list(const std::string & s) {
    std::vector<std::string> res;
    std::stringstream ss(s);
    std::string x;
    while (std::getline(ss, x, ',')) {
        if (!x.empty()) {
            res.push_back(x);
        }
    }
    return res;
}

// a number of the command line: the whole text is the number (no blank, no rest), in range and finite
static bool parse_num(const std::string & s, float & v) {
    char * end = nullptr;
    errno = 0;
    v = s.empty() || isspace((unsigned char) s[0]) ? 0.0f : std::strtof(s.c_str(), &end);
    return end == s.c_str() + s.size() && !s.empty() && errno == 0 && std::isfinite(v);
}

static bool parse_num(const std::string & s, int & v) {
    char * end = nullptr;
    errno = 0;
    const long x = s.empty() || isspace((unsigned char) s[0]) ? 0 : std::strtol(s.c_str(), &end, 10);
    v = (int) x;
    return end == s.c_str() + s.size() && !s.empty() && errno == 0 && x >= INT_MIN && x <= INT_MAX;
}

static std::string tname(float t) {
    char b[16];
    snprintf(b, sizeof(b), "T%.1f", t);
    return b;
}

// the matrix of a run or of --judge: every temperature has a label of its own that reads back as the same value (T%.1f: 0.61 would be
// T0.6), every variant exists, the arms are cob and sep once and cob2 at most once; no arm label comes twice
static bool matrix_ok(const std::vector<float> & temps, const std::vector<std::string> & var_ids, const std::vector<std::string> & arms,
        std::string & why) {
    std::set<std::string> seen;
    for (float t : temps) {
        const std::string l = tname(t);
        char b[32];
        snprintf(b, sizeof(b), "%g", t);
        if (std::stof(l.substr(1)) != t) {
            why = std::string("the temperature ") + b + " has the label " + l + " of another value";
            return false;
        }
        if (!seen.insert(l).second) {
            why = "the temperature label " + l + " twice";
            return false;
        }
    }
    for (const auto & id : var_ids) {
        if (std::none_of(variants().begin(), variants().end(), [&](const vdef & v) { return v.id == id; })) {
            why = "no variant " + id;
            return false;
        }
        if (!seen.insert("variant " + id).second) {
            why = "the variant " + id + " twice";
            return false;
        }
    }
    for (const auto & a : arms) {
        if (a != "cob" && a != "sep" && a != "cob2") {
            why = "no arm " + a;
            return false;
        }
        if (!seen.insert("arm " + a).second) {
            why = "the arm " + a + " twice";
            return false;
        }
    }
    if (temps.empty() || !seen.count("arm cob") || !seen.count("arm sep")) {
        why = "a temperature and the arms cob and sep are needed";
        return false;
    }
    return true;
}

// the arms of the dump of a run (not --ref-only), named as the run in main names them: per temperature of B the reference arms (a run
// writes ref, ref2 and refnx; the dumps of a build before refnx hold ref and ref2), then per variant the arms of --arms
static std::set<std::string> arm_roster(const std::vector<float> & temps, const std::vector<const vdef *> & vsel, const std::vector<std::string> & arms,
        const std::vector<std::string> & refs = { "ref", "ref2", "refnx" }) {
    std::set<std::string> res;
    for (float t : temps) {
        const std::string T = tname(t);
        for (const auto & r : refs) {
            res.insert(T + "/" + r);
        }
        for (const vdef * v : vsel) {
            for (const auto & arm : arms) {
                res.insert(T + "/" + v->id + "/" + arm);
            }
        }
    }
    return res;
}

// the arms of a dump are the planned ones: an arm missing or one more is no evidence of the planned matrix
static bool roster_ok(const std::map<std::string, rowset> & dump, const std::set<std::string> & want, std::string & why) {
    for (const auto & a : want) {
        if (!dump.count(a)) {
            why = "no arm " + a;
            return false;
        }
    }
    for (const auto & [a, rows] : dump) {
        if (!want.count(a)) {
            why = "arm " + a + " is not planned";
            return false;
        }
    }
    return true;
}

//
// --judge: the dumps of several processes of the same configuration (one per fresh process), each with exactly the arms planned for it
// (--temp-b, --variants, --arms, --refs; a --arms among the dumps plans the dumps after it; --u25-off plans them as dumps of the U25 arm).
// A dump that does not read, has other arms than planned, is of the U25 arm where the other one is planned or the other way round, or has
// another configuration than the first one that reads as planned is INVALID and left out; the others are still judged (a FAIL among them
// stays a FAIL). The first dump judged is the anchor:
//   ctl-fresh  ref of each dump vs ref of the anchor                         EQ
//   repeat     each other arm that both planned (ref2, refnx, cob, sep, cob2) vs the anchor   EQ
//   split, dstate  cob vs sep in each dump                                   EQ
//   replay     (as repeat) cob vs cob2 in each dump that planned cob2        EQ
//   dprop, alone   printed as OBSERVED: not part of this judgement (pre-registered)
// So a cob2 that the anchor did not plan is judged by the replay of its own dump only.
//

struct judge_unit {
    std::string name;
    std::set<std::string> want; // the planned arms
    bool u25 = false;           // planned as a dump of the U25 arm (--u25-off)
    bool read = false;
    std::string config;
    std::map<std::string, rowset> arms;
};

// a configuration of the U25 arm: the word u25_off after its sched_invariant= field (main puts the flags of the arm there)
static bool config_u25(const std::string & c) {
    const size_t at = c.rfind(" sched_invariant=");
    if (at == std::string::npos) {
        return false;
    }
    std::istringstream in(c.substr(at + 1));
    for (std::string w; in >> w; ) {
        if (w == "u25_off") {
            return true;
        }
    }
    return false;
}

static void judge_units(const std::vector<judge_unit> & units) {
    // the configuration of the run: that of the first dump that reads with its planned arms
    std::vector<std::string> why(units.size());
    const std::string * config0 = nullptr;
    for (size_t i = 0; i < units.size(); i++) {
        const judge_unit & u = units[i];
        if (!u.read) {
            why[i] = "does not read";
        } else if (!roster_ok(u.arms, u.want, why[i])) {
            why[i] = "has not the planned arms: " + why[i];
        } else if (config_u25(u.config) != u.u25) {
            why[i] = u.u25 ? "is not a dump of the U25 arm, planned as one" : "is a dump of the U25 arm, not planned as one";
        } else if (config0 == nullptr) {
            config0 = &u.config;
        }
    }
    printf("configuration: %s\n", config0 ? config0->c_str() : "none (no dump reads with its planned arms)");
    if (config0 && config0->find("cpu-harness-only") != std::string::npos) {
        g_result_tag = " (cpu harness check only, not a GPU result)";
    }
    std::vector<size_t> ok; // the dumps judged, the first one is the anchor
    for (size_t i = 0; i < units.size(); i++) {
        const judge_unit & u = units[i];
        if (why[i].empty() && u.config != *config0) {
            why[i] = "has another configuration";
        }
        printf("dump %zu: %s: %zu arms, %zu planned%s%s\n", i, u.name.c_str(), u.arms.size(), u.want.size(), why[i].empty() ? "" : ", left out: ",
                why[i].c_str());
        if (why[i].empty()) {
            ok.push_back(i);
        } else {
            harness_error("dump " + u.name + " " + why[i]);
        }
    }
    if (ok.empty()) {
        return;
    }
    const judge_unit & a0 = units[ok[0]];
    const std::string p0 = " p" + std::to_string(ok[0]);
    std::map<std::string, std::pair<int, int>> observed; // group -> (comparisons, DIFF)
    for (size_t i : ok) {
        const std::string pi = " p" + std::to_string(i);
        const auto & arms = units[i].arms;
        for (const auto & [arm, rows] : arms) {
            const size_t p = arm.rfind('/');
            const std::string base = arm.substr(0, p), kind = arm.substr(p + 1);
            auto it0 = a0.arms.find(arm);
            if (i != ok[0] && it0 != a0.arms.end()) {
                check(kind == "ref" ? G_CTL_FRESH : G_REP, arm + pi + " vs" + p0, true, it0->second, rows);
            }
            if (kind != "cob") {
                continue;
            }
            auto sep = arms.find(base + "/sep");
            auto cob2 = arms.find(base + "/cob2");
            auto ref = arms.find(base.substr(0, base.find('/')) + "/ref");
            if (sep != arms.end()) {
                check(G_SPLIT,  base + pi, true, select(rows, { G_SPLIT }),  select(sep->second, { G_SPLIT }));
                check(G_DSTATE, base + pi, true, select(rows, { G_DSTATE }), select(sep->second, { G_DSTATE }));
                const rowset a = select(rows, { G_DPROP }), b = select(sep->second, { G_DPROP });
                const bool eq = a == b;
                observed["dprop"].first++;
                observed["dprop"].second += !eq;
                printf("OBSERVED dprop %s%s: %s\n", base.c_str(), pi.c_str(), eq ? "EQ" : "DIFF");
            }
            if (cob2 != arms.end()) {
                check(G_REP, base + " cob vs cob2 (replay)" + pi, true, rows, cob2->second);
            }
            if (ref != arms.end()) {
                const bool eq = ref->second == rows;
                int n_d = 0;
                std::string first;
                for (const auto & [k, v] : rows) {
                    auto jt = ref->second.find(k);
                    if (jt == ref->second.end() || jt->second != v) {
                        first = n_d++ == 0 || key_order(k) < key_order(first) ? k : first;
                    }
                }
                observed["alone"].first++;
                observed["alone"].second += !eq;
                printf("OBSERVED alone %s%s: %s %d/%zu%s%s\n", base.c_str(), pi.c_str(), eq ? "EQ" : "DIFF", n_d, rows.size(), eq ? "" : " first ", first.c_str());
            }
        }
    }
    for (const auto & [g, c] : observed) {
        printf("OBSERVED %s: %d comparisons, %d DIFF (not judged here)\n", g.c_str(), c.first, c.second);
    }
}

static int judge(std::vector<judge_unit> & units) {
    for (auto & u : units) {
        u.read = dump_read(u.name, u.config, u.arms);
    }
    printf("MATRIX ctl-fresh EQ, repeat EQ, split EQ, dstate EQ; dprop and alone OBSERVED (not judged here)\n");
    judge_units(units);
    std::vector<bool> judged(G_COUNT, false);
    judged[G_CTL_FRESH] = units.size() > 1;
    judged[G_REP] = true;
    judged[G_SPLIT] = true;
    judged[G_DSTATE] = true;
    return finish(judged);
}

//
// --self-test: the comparator and the state parser on records built here (no model): each case gives its expected verdict
//

static bytes make_state(llama_seq_id seq, const std::vector<llama_pos> & cell_pos, const std::vector<std::vector<uint8_t>> & idx_rows,
        llama_pos valid_pos, uint8_t kv_byte, uint32_t k_pool, llama_pos recr_pos = -1, const std::vector<llama_pos> & idx_pos = {},
        uint64_t idx_row = 8, uint32_t recr_word = 0, const std::vector<uint32_t> * recr_words = nullptr) {
    bytes b;
    put(b, (uint32_t) 0xaf143cd8);
    put(b, seq);
    const uint32_t n = (uint32_t) cell_pos.size();
    auto section = [&](bool has_v, uint64_t row, const std::function<void(size_t, bytes &)> & fill) {
        put(b, (uint32_t) 1); // n_stream
        put(b, n);
        for (llama_pos p : !has_v && !idx_pos.empty() ? idx_pos : cell_pos) {
            put(b, p);
            put(b, (uint32_t) 1);
            put(b, (int32_t) p); put(b, (int32_t) 0); put(b, (int32_t) -1); // ext (12 bytes)
            put(b, seq);
        }
        put(b, (uint32_t) 0); put(b, (uint32_t) 1); put(b, (uint32_t) 0); put(b, (uint32_t) 0);
        for (int kv = 0; kv < (has_v ? 2 : 1); kv++) {
            put(b, (int32_t) GGML_TYPE_F16);
            put(b, row);
            for (size_t c = 0; c < n; c++) {
                bytes r(row);
                fill(c, r);
                r[0] ^= (uint8_t) kv;
                b.insert(b.end(), r.begin(), r.end());
            }
        }
    };
    section(true, 8, [&](size_t c, bytes & r) { std::fill(r.begin(), r.end(), (uint8_t) (kv_byte + cell_pos[c])); });
    // recurrent part: [the format word,] one cell, no layers - or exactly the words recr_words
    if (recr_words != nullptr) {
        for (uint32_t w : *recr_words) {
            put(b, w);
        }
    } else {
        if (recr_word != 0) {
            put(b, recr_word);
        }
        put(b, (uint32_t) 1); put(b, recr_pos >= 0 ? recr_pos : cell_pos.empty() ? 0 : *std::max_element(cell_pos.begin(), cell_pos.end())); put(b, (uint32_t) 0);
        put(b, (uint32_t) 0); put(b, (uint32_t) 2);
    }
    // k-pool record
    put(b, KPOOL_MAGIC); put(b, (uint32_t) 1); put(b, (uint32_t) 28);
    put(b, k_pool); put(b, (uint32_t) 2); put(b, (uint32_t) 4); put(b, (uint32_t) 1); put(b, (uint32_t) 1);
    put(b, seq); put(b, valid_pos);
    section(false, idx_row, [&](size_t c, bytes & r) { r = idx_rows[c]; r.resize(idx_row); });
    return b;
}

static int self_test() {
    int n_fail = 0, n_case = 0;
    auto expect = [&](bool ok, const char * what) {
        printf("%s: %s\n", ok ? "OK  " : "FAIL", what);
        n_fail += !ok;
        n_case++;
    };
    // comparator: a check counts EQ, DIFF or INVALID (a harness error)
    auto run_check = [&](const rowset & a, const rowset & b) {
        const int e0 = n_harness_err, d0 = g_v.n_diff[G_SPLIT], c0 = g_v.n_checks[G_SPLIT];
        check(G_SPLIT, "self-test", true, a, b);
        const int res = n_harness_err > e0 ? 2 : g_v.n_checks[G_SPLIT] == c0 ? 2 : g_v.n_diff[G_SPLIT] > d0 ? 1 : 0;
        n_harness_err = e0;
        return res; // 0 EQ, 1 DIFF, 2 INVALID
    };
    const float pz = 0.0f, nz = -0.0f;
    rowset a;
    a["B/s1.decode/p10/L"] = bytes(8, 1);
    a["B/s1.decode/p10/H"] = bytes(8, 2);
    rowset b = a;
    expect(run_check(a, b) == 0, "equal records: EQ");
    rowset c = a;
    c.erase("B/s1.decode/p10/H");
    c["B/s1.decode/p11/H"] = bytes(8, 2);
    expect(run_check(a, c) == 2, "one record deleted, another added (same count): INVALID");
    expect(run_check(rowset(), rowset()) == 2, "no records on both sides: INVALID, not EQ");
    rowset d = a;
    memcpy(d["B/s1.decode/p10/L"].data(), &pz, 4);
    rowset e = a;
    memcpy(e["B/s1.decode/p10/L"].data(), &nz, 4);
    expect(run_check(d, e) == 1, "+0.0 vs -0.0: DIFF");
    {
        run_t R;
        rec(R, "k", "x", 1);
        const int e0 = n_harness_err;
        rec(R, "k", "x", 1);
        expect(n_harness_err == e0 + 1, "a record written twice: INVALID");
        n_harness_err = e0;
    }
    // --judge: the arms of each dump against the requested matrix
    {
        std::vector<const vdef *> v1;
        for (const auto & v : variants()) {
            if (v.id == "v1") {
                v1.push_back(&v);
            }
        }
        const std::vector<std::string> arms = { "cob", "sep" };
        const auto want = arm_roster({ 0.6f, 1.0f }, v1, arms);
        std::map<std::string, rowset> d06, d0610;
        for (const auto & n : arm_roster({ 0.6f }, v1, arms)) {
            d06[n] = a;
        }
        for (const auto & n : want) {
            d0610[n] = a;
        }
        std::string why;
        expect(want.size() == 10 && want.count("T1.0/v1/sep") && want.count("T0.6/refnx"), "roster: T 0.6 and 1.0, v1, cob and sep: 10 arms");
        expect(roster_ok(d0610, want, why), "roster: a dump with every requested arm, nothing else: ok");
        expect(!roster_ok(d06, want, why), "roster: a dump of T 0.6 only where T 0.6 and 1.0 are requested: INVALID");
        expect(!roster_ok(d0610, arm_roster({ 0.6f }, v1, arms), why), "roster: a dump with T 1.0 arms where T 0.6 only is requested: INVALID");
        auto d_cob2 = d0610;
        d_cob2["T0.6/v1/cob2"] = a;
        expect(!roster_ok(d_cob2, want, why), "roster: a dump with an arm cob2 that was not requested: INVALID");
        expect(matrix_ok({ 0.6f, 1.0f }, { "v1" }, { "sep", "cob", "cob2" }, why), "matrix: T 0.6 and 1.0, v1, sep cob cob2: ok");
        expect(!matrix_ok({ 0.61f }, {}, arms, why), "matrix: T 0.61 (label T0.6): refused");
        expect(!matrix_ok({ 0.6f, 0.6f }, {}, arms, why), "matrix: the label T0.6 twice: refused");
        expect(!matrix_ok({ 0.6f }, { "v1", "v1" }, arms, why), "matrix: the variant v1 twice: refused");
        expect(!matrix_ok({ 0.6f }, { "v9" }, arms, why), "matrix: an unknown variant: refused");
        expect(!matrix_ok({ 0.6f }, {}, { "cob", "sep", "cob2", "cob2" }, why), "matrix: the arm cob2 twice: refused");
        expect(!matrix_ok({ 0.6f }, {}, { "cob", "sep", "u25" }, why), "matrix: an arm u25 (the U25 arm is --u25-off, a process arm): refused");
    }
    // --judge over dumps built here: the verdict of the checks of judge_units (0 PASS, 1 FAIL, 2 INVALID) and its ctl-fresh checks
    {
        int n_rep = 0;
        auto run_judge = [&](const std::vector<judge_unit> & us, int & n_fresh) {
            const verdict_t v0 = g_v;
            const int e0 = n_harness_err;
            judge_units(us);
            int n_bad = 0;
            for (int g = 0; g < G_COUNT; g++) {
                n_bad += g_v.n_bad[g] - v0.n_bad[g];
            }
            n_fresh = g_v.n_checks[G_CTL_FRESH] - v0.n_checks[G_CTL_FRESH];
            n_rep   = g_v.n_checks[G_REP] - v0.n_checks[G_REP];
            const int res = n_bad > 0 ? 1 : n_harness_err > e0 ? 2 : 0;
            g_v = v0;
            n_harness_err = e0;
            return res;
        };
        std::vector<const vdef *> v3;
        for (const auto & v : variants()) {
            if (v.id == "v3") {
                v3.push_back(&v);
            }
        }
        rowset rows;
        rows["B/s1.decode/p10/L"] = bytes(8, 1);
        rows["B/end/dft/l0/k"]    = bytes(8, 2);
        // a dump as planned (arms), or with other arms (have); refs ref and ref2 as in the dumps of a build before refnx
        const std::vector<std::string> refs = { "ref", "ref2" };
        auto unit = [&](const std::string & name, const std::vector<std::string> & arms, const std::vector<std::string> & have) {
            judge_unit u;
            u.name   = name;
            u.want   = arm_roster({ 0.6f }, v3, arms, refs);
            u.read   = true;
            u.config = "c";
            for (const auto & n : arm_roster({ 0.6f }, v3, have, refs)) {
                u.arms[n] = rows;
            }
            return u;
        };
        const std::vector<std::string> cs = { "cob", "sep" }, cs2 = { "cob", "sep", "cob2" };
        int n_fresh = 0;
        // a FAIL of complete dumps next to a dump with other arms: left out, the FAIL stands, in both orders
        judge_unit bad = unit("full, a bad value", cs, cs), full = unit("full", cs, cs), wrong = unit("other arms", cs, cs2);
        bad.arms["T0.6/v3/cob"]["B/s1.decode/p10/L"][0] ^= 1;
        expect(run_judge({ bad, full, wrong }, n_fresh) == 1, "judge: [bad value, reference, other arms]: FAIL, not INVALID");
        expect(run_judge({ wrong, full, bad }, n_fresh) == 1, "judge: [other arms, reference, bad value]: FAIL, not INVALID");
        expect(run_judge({ wrong, full, full }, n_fresh) == 2 && n_fresh == 1, "judge: [other arms, two equal dumps]: INVALID, the two compared");
        // the configuration of the run comes from a dump with its planned arms, not from a dump left out
        judge_unit wrong_cfg = wrong, split_bad = full;
        wrong_cfg.config = "another";
        split_bad.arms["T0.6/v3/sep"]["B/s1.decode/p10/L"][0] ^= 1;
        expect(run_judge({ wrong_cfg, split_bad, split_bad }, n_fresh) == 1 && n_fresh == 1,
                "judge: [other arms and another configuration, two dumps with a split DIFF]: FAIL, the two judged");
        judge_unit nx = full;
        nx.want = arm_roster({ 0.6f }, v3, cs);
        expect(run_judge({ full, nx }, n_fresh) == 2, "judge: a dump without refnx where refnx is planned: INVALID");
        // 16 dumps, cob2 planned in u7, u8, u15, u16 only: every dump vs u1, cob2 judged where planned
        std::vector<judge_unit> us;
        for (int i = 1; i <= 16; i++) {
            const bool c2 = i == 7 || i == 8 || i == 15 || i == 16;
            us.push_back(unit("u" + std::to_string(i), c2 ? cs2 : cs, c2 ? cs2 : cs));
        }
        expect(run_judge(us, n_fresh) == 0 && n_fresh == 15 && n_rep == 49,
                "judge: 16 dumps, cob2 in 4 as planned: PASS, 15 ctl-fresh and 49 repeat checks (ref2, cob, sep vs u1: 45; 4 replays)");
        auto us_ref = us;
        us_ref[6].arms["T0.6/ref"]["B/s1.decode/p10/L"][0] ^= 1;
        expect(run_judge(us_ref, n_fresh) == 1, "judge: 16 dumps, the ref of u7 (a cob2 dump) differs from u1: FAIL");
        auto us_miss = us;
        us_miss[7].arms.erase("T0.6/v3/cob2");
        expect(run_judge(us_miss, n_fresh) == 2 && n_fresh == 14, "judge: 16 dumps, u8 without its planned cob2: INVALID, u8 left out");
        // the U25 arm: its dumps carry u25_off after sched_invariant= in their configuration; judged only where planned (--u25-off)
        expect(config_u25("model=/m corpus=/c sched_invariant=1 u25_off") && config_u25("model=/m sched_invariant=1 one_seq_off check-states u25_off"),
                "judge: u25_off after sched_invariant=: a configuration of the U25 arm");
        expect(!config_u25("model=/m sched_invariant=1") && !config_u25("model=/x u25_off corpus=/c sched_invariant=1") && !config_u25("c"),
                "judge: no u25_off after sched_invariant= (also one in a path before it): not a configuration of the U25 arm");
        judge_unit fu = full, fu2 = full;
        fu.config = fu2.config = "c sched_invariant=1 u25_off";
        fu.u25 = fu2.u25 = true;
        expect(run_judge({ fu, fu2 }, n_fresh) == 0 && n_fresh == 1, "judge: two dumps of the U25 arm, planned as such: PASS, the two compared");
        judge_unit fu_bad = fu2;
        fu_bad.arms["T0.6/v3/sep"]["B/s1.decode/p10/L"][0] ^= 1;
        expect(run_judge({ fu, fu_bad }, n_fresh) == 1, "judge: two dumps of the U25 arm, a split DIFF in one: FAIL");
        judge_unit fu_unplanned = fu;
        fu_unplanned.u25 = false;
        expect(run_judge({ fu_unplanned, full }, n_fresh) == 2 && n_fresh == 0,
                "judge: a dump of the U25 arm where the default arm is planned: INVALID, left out (the default dump judged alone)");
        judge_unit full_u = full;
        full_u.u25 = true;
        expect(run_judge({ full_u, fu }, n_fresh) == 2 && n_fresh == 0,
                "judge: a dump of the default arm where the U25 arm is planned: INVALID, left out (the U25 dump judged alone)");
    }
    // numbers of the command line
    {
        float f = 0.0f;
        int i = 0;
        expect(parse_num("0.6", f) && f == 0.6f && parse_num("1e0", f) && f == 1.0f, "number: 0.6 and 1e0: ok");
        expect(!parse_num("0.6x", f) && !parse_num(" 0.6", f) && !parse_num("", f), "number: 0.6x, a leading blank, nothing: refused");
        expect(!parse_num("nan", f) && !parse_num("inf", f) && !parse_num("1e99", f), "number: nan, inf, 1e99 (out of range): refused");
        expect(parse_num("8192", i) && i == 8192 && parse_num("-1", i) && i == -1, "number: 8192 and -1: ok");
        expect(!parse_num("81x", i) && !parse_num("1.5", i) && !parse_num("99999999999", i), "number: 81x, 1.5, 99999999999: refused");
    }
    // the producer manifest: a state file is the one of a line with its file name, size and hash
    {
        const std::string m = "build 1 abc\nconfig: x\n/d/s0-64.tgt 10 h0\n/d/s2-64.tgt 12 h2\n";
        expect(manifest_names(m, "/e/s0-64.tgt", 10, "h0"), "manifest: the file name, size and hash of its line: ok (another directory)");
        expect(!manifest_names(m, "/d/s0-64.tgt", 12, "h2"), "manifest: the size and hash of the line of another file: refused");
        expect(!manifest_names(m, "/d/s0-64.tgt", 11, "h0"), "manifest: the hash of its line with another size: refused");
        expect(!manifest_names(m, "/d/s0-64.tgt", 1, "abc"), "manifest: a hash found in the build line: refused");
    }
    // state parser: logical order, pooled keys only in valid pool rows, stale / non-rep pooled halves not compared
    const std::vector<llama_pos> pos_a = { 0, 1, 2, 3, 4, 5, 6, 7 };
    const std::vector<llama_pos> pos_b = { 4, 5, 0, 1, 2, 3, 7, 6 }; // the same positions in other cells
    auto idx_rows = [](const std::vector<llama_pos> & pos, int bump_raw, int bump_pool, int bump_stale) {
        std::vector<std::vector<uint8_t>> rows;
        for (llama_pos p : pos) {
            std::vector<uint8_t> r(8);
            for (int i = 0; i < 4; i++) {
                r[i] = (uint8_t) (10 + p + (p == bump_raw));
                r[4 + i] = (uint8_t) (100 + p + (p == bump_pool) + (p == bump_stale));
            }
            rows.push_back(r);
        }
        return rows;
    };
    auto recs = [&](const bytes & s, int n_pos, rowset & out) {
        std::string err;
        const bool ok = state_records(s, 1, n_pos, "B/end/dft/", out, err);
        if (!ok) {
            printf("      parser: %s\n", err.c_str());
        }
        return ok;
    };
    rowset sa, sb, sc, sd, se, sf;
    const bool pa = recs(make_state(1, pos_a, idx_rows(pos_a, -1, -1, -1), 8, 0, 4), 8, sa);
    const bool pb = recs(make_state(1, pos_b, idx_rows(pos_b, -1, -1, -1), 8, 0, 4), 8, sb);
    expect(pa && pb && run_check(sa, sb) == 0, "the same positions in other cells: EQ");
    {
        rowset a_raw, b_raw, c_raw;
        std::string err;
        auto raw = [&](const std::vector<llama_pos> & pos, int bump, rowset & rows) {
            const auto state = make_state(1, pos, idx_rows(pos, -1, bump, -1), 8, 0, 4);
            return state_records(state, 1, 8, "", rows, err, nullptr, true);
        };
        expect(raw(pos_a, -1, a_raw) && raw(pos_b, -1, b_raw) && raw(pos_b, 3, c_raw) &&
                a_raw == b_raw && a_raw != c_raw && a_raw["idx.raw.l0"].size() == 8*4,
                "raw comparison ignores cell order and detects a changed pooled key");
    }
    const bool pc = recs(make_state(1, pos_b, idx_rows(pos_b, -1, -1, 2), 8, 0, 4), 8, sc);
    expect(pc && run_check(sa, sc) == 0, "a pooled half of a row that holds no pool: not compared, EQ");
    const bool pd = recs(make_state(1, pos_b, idx_rows(pos_b, -1, 3, -1), 8, 0, 4), 8, sd);
    expect(pd && run_check(sa, sd) == 1, "the pooled key of a valid pool: DIFF");
    const bool pe = recs(make_state(1, pos_b, idx_rows(pos_b, 5, -1, -1), 8, 0, 4), 8, se);
    expect(pe && run_check(sa, se) == 1, "a raw indexer key: DIFF");
    const bool pf = recs(make_state(1, pos_b, idx_rows(pos_b, -1, 7, -1), 7, 0, 4), 8, sf);
    rowset sg;
    const bool pg = recs(make_state(1, pos_a, idx_rows(pos_a, -1, -1, -1), 7, 0, 4), 8, sg);
    expect(pf && pg && run_check(sg, sf) == 0, "the pooled key of a pool that ends at the valid position: not compared, EQ");
    rowset sh;
    const bool ph = recs(make_state(1, pos_a, idx_rows(pos_a, -1, -1, -1), 8, 1, 4), 8, sh);
    expect(ph && run_check(sa, sh) == 1, "K / V rows: DIFF");
    rowset si;
    std::vector<llama_pos> pos_dup = { 0, 1, 2, 3, 4, 5, 6, 6 };
    expect(!recs(make_state(1, pos_dup, idx_rows(pos_dup, -1, -1, -1), 8, 0, 4), 8, si), "a repeated position: the parser refuses");
    rowset sk;
    std::vector<llama_pos> pos_hole = { 0, 1, 2, 3, 4, 5, 6, 8 };
    expect(!recs(make_state(1, pos_hole, idx_rows(pos_hole, -1, -1, -1), 8, 0, 4), 8, sk), "a hole in the positions: the parser refuses");
    rowset sl;
    expect(!recs(make_state(1, pos_a, idx_rows(pos_a, -1, -1, -1), 8, 0, 4, 6), 8, sl), "the recurrent part at another position: refused");
    bytes bad = make_state(1, pos_a, idx_rows(pos_a, -1, -1, -1), 8, 0, 4);
    bad.push_back(0);
    rowset sj;
    expect(!recs(bad, 8, sj), "a byte after the end: the parser refuses");
    // the classes of a position check: missing / unparseable evidence (INVALID) apart from a state that holds other positions (FAIL)
    {
        std::string err;
        const std::vector<llama_pos> pos_7 = { 0, 1, 2, 3, 4, 5, 6 };
        expect(positions_of(make_state(1, pos_b, idx_rows(pos_b, -1, -1, -1), 8, 0, 4), 1, 8, err) == P_OK, "positions 0 .. 7 in other cells: ok");
        expect(positions_of(bad, 1, 8, err) == P_PARSE, "a state that does not parse: no evidence (not a state fault)");
        // the recurrent part with its format word: version 1 with and without rs_pend reads as the old form, another version is no evidence
        expect(positions_of(make_state(1, pos_b, idx_rows(pos_b, -1, -1, -1), 8, 0, 4, -1, {}, 8, 0x52530101u), 1, 8, err) == P_OK,
                "a recurrent part with its format word (RS, version 1, rs_pend): ok");
        expect(positions_of(make_state(1, pos_b, idx_rows(pos_b, -1, -1, -1), 8, 0, 4, -1, {}, 8, 0x52530100u), 1, 8, err) == P_OK,
                "a recurrent part with its format word (RS, version 1, no flag): ok");
        expect(positions_of(make_state(1, pos_b, idx_rows(pos_b, -1, -1, -1), 8, 0, 4, 6, {}, 8, 0x52530101u), 1, 8, err) == P_RECR,
                "a recurrent part with its format word and its cell at another position: recurrent part");
        expect(positions_of(make_state(1, pos_b, idx_rows(pos_b, -1, -1, -1), 8, 0, 4, -1, {}, 8, 0x52530201u), 1, 8, err) == P_PARSE,
                "a recurrent format word of an unknown version: no evidence (not a state fault)");
        // a recurrent part cut short (the next section intact): no evidence; a readable count of 0: a state without its recurrent cell
        auto recr_only = [&](const std::vector<uint32_t> & w) { return make_state(1, pos_b, idx_rows(pos_b, -1, -1, -1), 8, 0, 4, -1, {}, 8, 0, &w); };
        expect(positions_of(recr_only({ 0x52530101u, 1 }), 1, 8, err) == P_PARSE,
                "a recurrent part with its format word and a cell count of 1 but no position: no evidence (not a state fault)");
        expect(positions_of(recr_only({ 1 }), 1, 8, err) == P_PARSE,
                "a recurrent part (old form) with a cell count of 1 but no position: no evidence (not a state fault)");
        expect(positions_of(recr_only({ 0x52530101u }), 1, 8, err) == P_PARSE,
                "a recurrent part with its format word and no cell count: no evidence (not a state fault)");
        expect(positions_of(recr_only({ 0x52530101u, 0 }), 1, 8, err) == P_RECR,
                "a recurrent part with its format word and a cell count of 0: recurrent part");
        expect(positions_of(recr_only({ 0 }), 1, 8, err) == P_RECR, "a recurrent part (old form) with a cell count of 0: recurrent part");
        expect(positions_of(bytes(), 1, 8, err) == P_PARSE, "no state: no evidence (not a state fault)");
        expect(positions_of(make_state(1, pos_7, idx_rows(pos_7, -1, -1, -1), 7, 0, 4), 1, 8, err) == P_COUNT, "one cell less: cell count");
        expect(positions_of(make_state(1, pos_hole, idx_rows(pos_hole, -1, -1, -1), 8, 0, 4), 1, 8, err) == P_WALK, "a hole, same cell count: positions");
        expect(positions_of(make_state(1, pos_a, idx_rows(pos_a, -1, -1, -1), 8, 0, 4, 6), 1, 8, err) == P_RECR, "the recurrent part at 6: recurrent part");
        // the pos plant on a state: same cell count, caught by the walk only
        bytes pl = make_state(1, pos_b, idx_rows(pos_b, -1, -1, -1), 8, 0, 4);
        const size_t n0 = pl.size();
        const bool done = plant_pos(pl, 1, 8);
        seq_state st;
        const bool parsed = parse_state(pl, 1, st, err);
        expect(done && pl.size() == n0 && parsed && st.attn.pos.size() == 8 && positions_of(pl, 1, 8, err) == P_WALK,
                "the pos plant: same size and cell count, the walk reports it");
        expect(!plant_pos(pl, 1, 8), "the pos plant without a cell at n - 2: not injected");
        // the attention and the indexer section each parse but hold other positions: a fault of the state (not INVALID)
        expect(positions_of(make_state(1, pos_a, idx_rows(pos_a, -1, -1, -1), 8, 0, 4, -1, pos_b), 1, 8, err) == P_IDX,
                "indexer cells at other positions than the attention cells: indexer positions (a state fault)");
        // an indexer row of odd width cannot hold raw | pooled key: it does not parse (no evidence)
        expect(positions_of(make_state(1, pos_a, idx_rows(pos_a, -1, -1, -1), 8, 0, 4, -1, {}, 7), 1, 8, err) == P_PARSE,
                "an indexer row of odd width: does not parse (not a state fault)");
    }
    {
        const fault_t f = { "T0.6/ref: after the restores", 1, true, F_COUNT };
        expect(f == fault_t{ "T0.6/ref: after the restores", 1, true, F_COUNT } && !(f == fault_t{ "T0.6/ref: after the restores", 1, false, F_COUNT }) &&
                !(f == fault_t{ "T0.6/ref: after the restores", 1, true, F_WALK }) && !(f == fault_t{ "T0.6/ref: after the restores", 0, true, F_COUNT }) &&
                !(f == fault_t{ "T0.6/ref2: after the restores", 1, true, F_COUNT }), "a planted fault matches on place, seq, context and kind only");
        // the verdict of a planted run
        const fault_t g = { "T0.6/ref: after the restores", 2, false, F_WALK };
        expect(planted_verdict(true,  { f },    f, 1, 0) == 0, "planted: made, exactly that fault: PASS");
        expect(planted_verdict(false, { f },    f, 1, 0) == 1, "planted: NOT made, a real fault at the planted place / seq / role / kind: FAIL (not INVALID)");
        expect(planted_verdict(false, {},       f, 0, 0) == 2, "planted: not made, no fault: INVALID");
        expect(planted_verdict(true,  {},       f, 0, 0) == 1, "planted: made, not seen: FAIL");
        expect(planted_verdict(true,  { f, g }, f, 2, 0) == 1, "planted: made, that fault and another one: FAIL");
        expect(planted_verdict(false, { g },    f, 1, 1) == 1, "planted: not made, another fault, parts missing: FAIL");
        expect(planted_verdict(true,  { f },    f, 1, 1) == 2, "planted: made and seen, parts missing, no other fault: INVALID");
    }
    {
        // the verdicts of the witness lines, the creation and the refusal on built lines (one locked value set for both roles)
        std::map<std::string, std::string> lock = {
            { "arch", "qwen4exp" }, { "attn_devs", "CPU" }, { "sched_invariant", "1" }, { "ubatch_one_seq", "1 (sched_invariant)" },
            { "override", "off" }, { "flash_attn", "1" }, { "trace", "none" }, { "test_flag", "1" }, { "u25", "idle" }, { "class", "U" },
            { "cfg_u", "none" }, { "qsa_tok", "on" }, { "qsa_tok_body", "on" }, { "mode_force", "off" }, { "test_arm", "sched-only" },
            { "check", "passed" } };
        auto want_of = [&](const char * role) { auto w = lock; w["ctx"] = role; return w; };
        const std::map<std::string, std::map<std::string, std::string>> want = { { "target", want_of("target") }, { "mtp", want_of("mtp") } };
        auto line = [&](const char * role, const std::map<std::string, std::string> & change) {
            auto f = want_of(role);
            for (const auto & c : change) {
                f[c.first] = c.second;
            }
            std::string l = "LLAMA_CTX_WITNESS";
            for (size_t k = 0; k < N_WIT_KEYS; k++) {
                l += std::string(" ") + WIT_KEYS[k] + "=" + f[WIT_KEYS[k]];
            }
            return l;
        };
        const std::vector<std::string> roles = { "target", "mtp" };
        std::string w;
        const auto t_ok = line("target", {}), m_ok = line("mtp", {});
        const auto t_env = line("target", { { "trace", "x" } }), t_fa0 = line("target", { { "flash_attn", "0" } });
        const auto t_env_fa0 = line("target", { { "trace", "x" }, { "flash_attn", "0" } }), m_fa0 = line("mtp", { { "flash_attn", "0" } });
        expect(witness_verdict({ t_ok, m_ok }, roles, want, w) == 0, "witness: both lines as locked: 0");
        expect(witness_verdict({ t_ok, m_ok, m_ok }, roles, want, w) == 1, "witness: a second mtp line: FAIL");
        expect(witness_verdict({ t_env, m_ok, m_ok }, roles, want, w) == 1, "witness: a second mtp line next to a target env echo mismatch: FAIL (not INVALID)");
        expect(witness_verdict({ t_env, m_ok, line("draft", {}) }, roles, want, w) == 1, "witness: an unknown role next to an env echo mismatch: FAIL");
        expect(witness_verdict({ m_ok, t_env }, roles, want, w) == 1, "witness: the mtp line first next to an env echo mismatch: FAIL (creation order)");
        expect(witness_verdict({ t_env_fa0, m_ok }, roles, want, w) == 2, "witness: an effective mismatch on a line whose env echo differs: not judged, INVALID");
        expect(witness_verdict({ t_env, m_fa0 }, roles, want, w) == 1, "witness: an env echo mismatch on target, an effective mismatch on mtp: FAIL");
        expect(witness_verdict({ t_env, m_ok }, roles, want, w) == 2, "witness: an env echo mismatch alone: INVALID");
        expect(witness_verdict({ t_ok }, roles, want, w) == 2, "witness: no mtp line, the mtp line required: INVALID");
        expect(witness_verdict({ t_ok }, roles, want, w, 1) == 0, "witness: no mtp line, its context not made (not required): 0");
        expect(witness_verdict({ t_fa0 }, roles, want, w, 1) == 1, "witness: a wrong target value, no mtp line: FAIL");
        // override= is the applied state (an effective value), its request the environment of the process
        const auto t_ovr = line("target", { { "override", "on" } }), t_ovr_fa0 = line("target", { { "override", "on" }, { "flash_attn", "0" } });
        expect(witness_verdict({ t_ovr, m_ok }, roles, want, w) == 1, "witness: override=on where off is locked: FAIL (applied, an effective value)");
        expect(witness_verdict({ t_ovr_fa0, m_ok }, roles, want, w) == 1 && w.find("flash_attn=0") != std::string::npos,
                "witness: a wrong override next to another wrong value: FAIL, both named (the override does not hide it)");
        auto want_on = want;
        want_on["target"]["override"] = want_on["mtp"]["override"] = "on";
        expect(override_request_why(true, true).empty() && override_request_why(false, false).empty(), "override request: as the arm needs it: no reason");
        expect(witness_verdict({ t_ok, m_ok }, roles, want_on, w, SIZE_MAX, override_request_why(true, true)) == 1,
                "witness: the override requested and needed, not applied (override=off): FAIL");
        expect(witness_verdict({ t_ok, m_ok }, roles, want_on, w, SIZE_MAX, override_request_why(false, true)) == 2,
                "witness: the override needed, not requested (another arm): INVALID");
        expect(witness_verdict({ t_ovr, line("mtp", { { "override", "on" } }) }, roles, want, w, SIZE_MAX, override_request_why(true, false)) == 2,
                "witness: the override requested, not needed (another arm), applied: INVALID");
        expect(witness_verdict({ t_fa0, m_ok }, roles, want, w, SIZE_MAX, override_request_why(true, false)) == 2,
                "witness: another arm by the environment, a wrong value: not judged, INVALID");
        expect(witness_verdict({ t_ok, m_ok, m_ok }, roles, want, w, SIZE_MAX, override_request_why(true, false)) == 1,
                "witness: another arm by the environment, a second mtp line: FAIL");
        // the creation of a model arm
        std::string why;
        const int wv_fa0 = witness_verdict({ t_fa0 }, roles, want, w, 1);
        expect(creation_verdict(wv_fa0, w, true, false, "", false, "split; ", why) == 1, "creation: the draft context not made, a wrong target value: FAIL");
        const int wv_t = witness_verdict({ t_ok }, roles, want, w, 1);
        expect(creation_verdict(wv_t, w, true, false, "", false, "split; ", why) == 2 && why.find("MTP draft context was not made") != std::string::npos &&
                why.find("no mtp line") == std::string::npos, "creation: the draft context not made: INVALID, named as a failed creation (not a missing line)");
        expect(creation_verdict(wv_fa0, w, false, false, "", false, "split; ", why) == 1, "creation: the target not made, its line shows a wrong value: FAIL");
        expect(creation_verdict(0, "", true, true, "not offloaded; ", true, "split; ", why) == 2, "creation: a layer not offloaded: INVALID");
        expect(creation_verdict(0, "", true, true, "", false, "split; ", why) == 2, "creation: the split lines not the locked ones: INVALID");
        expect(creation_verdict(0, "", true, true, "", true, "split; ", why) == 0, "creation: as locked: 0");
        // a refusal arm (the reasons of the error line; has_reason: the locked reason is one of them)
        expect(refusal_verdict(true, false, "n_stream > 1", true, 0, "", why) == 0, "refusal: refused with the locked reason, witness ok: PASS");
        expect(refusal_verdict(true, false, "n_stream > 1", false, 2, "no target line; ", why) == 1,
                "refusal: refused without the locked reason, no witness line: FAIL (not INVALID)");
        expect(refusal_verdict(true, false, "n_stream > 1", true, 2, "no target line; ", why) == 2, "refusal: the locked reason, no witness line: INVALID");
        expect(refusal_verdict(true, true, "", false, 2, "", why) == 1, "refusal: the context made: FAIL");
        expect(refusal_verdict(true, false, "", false, 0, "", why) == 2, "refusal: failed without a refusal line: INVALID");
        expect(refusal_verdict(true, false, "n_stream > 1", true, 1, "", why) == 1, "refusal: a wrong value in the witness: FAIL");
        expect(refusal_verdict(false, false, "", false, 2, "", why) == 2, "refusal: no model: INVALID");
        // the U25 switch: its request is the environment (exactly the locked form in the U25 arm, none of it in another arm)
        expect(u25_request_why("1", "qwen4.qsa_tok", nullptr, true).empty() && u25_request_why("1", "qwen4.qsa_tok", "", true).empty(),
                "u25 request: LLAMA_TEST_FLAG=1 GGML_KPERF_OFF=qwen4.qsa_tok, no mode force, in the U25 arm: no reason");
        expect(!u25_request_why(nullptr, "qwen4.qsa_tok", nullptr, true).empty() && !u25_request_why("1", nullptr, nullptr, true).empty() &&
                !u25_request_why("1", "qwen4.qsa_tok,qwen4.qsa_ws_alloc", nullptr, true).empty() &&
                !u25_request_why("1", "qwen4", nullptr, true).empty() && !u25_request_why("1", "qwen4.qsa_tok", "scored", true).empty(),
                "u25 request: the U25 arm without the flag, without the entry, with another list or with a mode force: another arm");
        expect(u25_request_why(nullptr, nullptr, nullptr, false).empty() && u25_request_why("1", "qwen4.qsa_ws_alloc", nullptr, false).empty() &&
                u25_request_why("1", "none", nullptr, false).empty(),
                "u25 request: another arm with no U25 entry off (nothing, another entry, none): no reason");
        expect(!u25_request_why("1", "qwen4.qsa_tok", nullptr, false).empty() && !u25_request_why("1", "QWEN4.QSA_TOK", nullptr, false).empty() &&
                !u25_request_why("1", "qwen4.qsa_ws_alloc qwen4.qsa_tok_body", nullptr, false).empty() &&
                !u25_request_why("1", "qwen4", nullptr, false).empty() && !u25_request_why("1", "all", nullptr, false).empty() &&
                !u25_request_why(nullptr, "qwen4.qsa_tok", nullptr, false).empty() && !u25_request_why("1", nullptr, "scored", false).empty(),
                "u25 request: another arm with a U25 entry off (any case, its family, all, without the flag) or a mode force: another arm");
        // the witness of the U25 arm: the switch acting, judged as effective values
        std::map<std::string, std::string> lu = lock, lf = lock, ld = lock;
        u25_lock(lu, true, true);
        u25_lock(lf, false, true);
        u25_lock(ld, false, false);
        expect(lu["u25"] == "acts" && lu["class"] == "U" && lu["qsa_tok"] == "off" && lu["qsa_tok_body"] == "off" && lf["u25"] == "idle" &&
                lf["class"] == "F" && lf["qsa_tok"] == "on" && lf["qsa_tok_body"] == "on" && ld["class"] == "U",
                "u25 lock: the U25 arm acts / U / off / off; another arm idle / on / on, F where a graph can be F, else U");
        auto want_u = want;
        for (auto & r : want_u) {
            u25_lock(r.second, true, true);
        }
        const std::map<std::string, std::string> acts  = { { "u25", "acts" }, { "class", "U" }, { "qsa_tok", "off" }, { "qsa_tok_body", "off" } };
        const std::map<std::string, std::string> idle  = { { "u25", "idle" }, { "class", "F" }, { "qsa_tok", "on" }, { "qsa_tok_body", "on" } };
        const std::map<std::string, std::string> body  = { { "u25", "body" }, { "class", "F" }, { "qsa_tok", "on" }, { "qsa_tok_body", "off" } };
        const std::string env_u = u25_request_why("1", "qwen4.qsa_tok", nullptr, true);
        expect(witness_verdict({ line("target", acts), line("mtp", acts) }, roles, want_u, w, SIZE_MAX, env_u) == 0,
                "witness: the U25 arm, its environment, the switch acting on both roles: 0");
        expect(witness_verdict({ line("target", idle), line("mtp", idle) }, roles, want_u, w, SIZE_MAX, env_u) == 1 &&
                w.find("u25=idle") != std::string::npos, "witness: the U25 arm, its environment, the switch not acting (u25=idle, class F): FAIL");
        expect(witness_verdict({ line("target", acts), line("mtp", body) }, roles, want_u, w, SIZE_MAX, env_u) == 1,
                "witness: the U25 arm, its environment, the switch acting on the target only (mtp u25=body): FAIL");
        expect(witness_verdict({ line("target", idle), line("mtp", idle) }, roles, want_u, w, SIZE_MAX,
                u25_request_why(nullptr, nullptr, nullptr, true)) == 2, "witness: the U25 arm without its environment: INVALID (another arm)");
        auto want_f = want;
        for (auto & r : want_f) {
            u25_lock(r.second, false, true);
        }
        expect(witness_verdict({ line("target", acts), line("mtp", acts) }, roles, want_f, w, SIZE_MAX,
                u25_request_why("1", "qwen4.qsa_tok", nullptr, false)) == 2,
                "witness: the default arm in the environment of the U25 arm, the switch acting: INVALID (another arm, not a FAIL)");
        expect(witness_verdict({ line("target", acts), line("mtp", acts) }, roles, want_f, w, SIZE_MAX,
                u25_request_why("1", nullptr, nullptr, false)) == 1,
                "witness: the default arm, the switch acting without its request: FAIL");
    }
    {
        // the options of a model run of the U25 arm: --states needed (it never prefills), the arms of their own refused
        expect(u25_usage_why(true, true, false, false, false, false, false).empty() && u25_usage_why(false, false, false, false, false, false, false).empty(),
                "u25 usage: --u25-off with --states, or another arm without it: accepted");
        expect(u25_usage_why(true, false, false, false, false, false, false).find("needs --states") != std::string::npos,
                "u25 usage: --u25-off without --states (it would prefill its own start): refused");
        expect(u25_usage_why(true, false, true, false, false, false, false).find("takes none of") != std::string::npos &&
                u25_usage_why(true, true, false, true, false, false, false).find("takes none of") != std::string::npos &&
                u25_usage_why(true, true, false, false, false, true, false).find("takes none of") != std::string::npos,
                "u25 usage: --u25-off with --write-states, --expect-diff or --pmin: refused");

        // the route lines of a role as the library prints them (inspected = HIT + MISS all), the MISS ids given by name
        auto routes = [](const std::string & role, int64_t hit, int64_t u25, int64_t other, const std::map<std::string, int64_t> & ids,
                int64_t failed = 0, int64_t mirror_attn = 0) {
            std::vector<std::string> l;
            const std::string c = " ctx=" + role, insp = " inspected=" + std::to_string(hit + u25 + other);
            l.push_back("QWEN4_QSA_TOK_HIT" + c + " kind=" + (role == "mtp" ? "draft_q8_0" : "target") + " count=" + std::to_string(hit) + insp);
            l.push_back("QWEN4_QSA_TOK_MISS" + c + " reason=all count=" + std::to_string(u25 + other) + insp);
            l.push_back("QWEN4_QSA_TOK_MISS" + c + " reason=u25 count=" + std::to_string(u25) + insp);
            l.push_back("QWEN4_QSA_TOK_MISS" + c + " reason=other count=" + std::to_string(other) + insp);
            for (int id = 0; id < QWEN4_GATE_N_REASON_IDS; id++) {
                const auto it = ids.find(QWEN4_GATE_REASON_IDS[id]);
                l.push_back("QWEN4_QSA_TOK_MISS" + c + " reason=" + QWEN4_GATE_REASON_IDS[id] + " count=" + std::to_string(it == ids.end() ? 0 : it->second) + insp);
            }
            if (role == "mtp") {
                l.push_back("QWEN4_QSA_STORE_ONLY ctx=mtp what=stores count=40 inspected=4");
                l.push_back("QWEN4_QSA_STORE_ONLY ctx=mtp what=attention_nodes count=" + std::to_string(mirror_attn) + " inspected=4");
            }
            l.push_back("QWEN4_QSA_TOK_ATTEMPT" + c + " staged=9 computed=9 failed=" + std::to_string(failed) + " zero_output=0 zero_output_f=0");
            return l;
        };
        auto join = [](std::vector<std::vector<std::string>> parts) {
            std::vector<std::string> res;
            for (auto & p : parts) {
                res.insert(res.end(), p.begin(), p.end());
            }
            return res;
        };
        std::vector<std::string> ro;
        const std::vector<std::string> warn_u25 = { "QWEN4_QSA_TOK_WARN ctx=target class U: u25" };
        const std::vector<std::string> warn_so  = { "QWEN4_QSA_TOK_WARN ctx=target class U: sched_only" };
        const auto f_ok   = join({ routes("target", 120, 0, 0, {}), routes("mtp", 30, 0, 0, {}) });
        const auto u_ok   = join({ routes("target", 0, 120, 0, {}), routes("mtp", 0, 30, 0, {}), warn_u25 });
        const auto so_ok  = join({ routes("target", 0, 0, 120, { { "sched_only", 120 } }), routes("mtp", 0, 0, 30, { { "sched_only", 30 } }), warn_so });
        expect(route_verdict({}, ROUTE_U25, ro) == 2 && route_verdict({}, ROUTE_F, ro) == 2,
                "routes: no route lines (the log callback dropped the INFO lines): INVALID, not as the arm");
        expect(route_verdict(f_ok, ROUTE_F, ro) == 0 && ro.size() == 4 && ro[0].find("ROUTES ctx=mtp arm=f verdict=ok hit=30 miss_all=0") == 0 &&
                ro[3] == "ROUTES process arm=f verdict=ok", "routes: class F, HIT = inspected > 0 on both roles, no WARN: ok (the F control)");
        expect(route_verdict(join({ routes("target", 119, 0, 1, { { "multi_seq", 1 } }), routes("mtp", 30, 0, 0, {}) }), ROUTE_F, ro) == 1,
                "routes: class F arm, one target ubatch class U (multi_seq): FAIL");
        expect(route_verdict(join({ routes("target", 120, 0, 0, {}), routes("mtp", 0, 0, 0, {}) }), ROUTE_F, ro) == 2,
                "routes: class F arm, the mtp role inspected 0: INVALID (0 over 0 is no evidence)");
        expect(route_verdict(join({ f_ok, warn_u25 }), ROUTE_F, ro) == 1, "routes: class F arm with a WARN line: FAIL");
        expect(route_verdict(u_ok, ROUTE_U25, ro) == 0 && ro[1].find("ROUTES ctx=target arm=u25 verdict=ok hit=0 miss_all=120 miss_u25=120 miss_other=0 ids=none") == 0 &&
                ro[2] == "ROUTES warn arm=u25 verdict=ok lines=1 reasons=u25", "routes: U25 arm, HIT 0, MISS all = u25 = inspected > 0 per role, one WARN u25: ok");
        expect(route_verdict(f_ok, ROUTE_U25, ro) == 1, "routes: U25 arm with the lines of class F (the switch did not act at run time): FAIL");
        expect(route_verdict(join({ routes("target", 1, 119, 0, {}), routes("mtp", 0, 30, 0, {}), warn_u25 }), ROUTE_U25, ro) == 1,
                "routes: U25 arm, one target ubatch HIT: FAIL");
        expect(route_verdict(join({ routes("target", 0, 120, 0, {}), routes("mtp", 0, 29, 1, { { "multi_seq", 1 } }), warn_u25 }), ROUTE_U25, ro) == 1,
                "routes: U25 arm, an mtp MISS of reason multi_seq: FAIL (a reason other than u25)");
        expect(route_verdict(join({ routes("target", 0, 120, 0, { { "device", 120 } }), routes("mtp", 0, 30, 0, {}), warn_u25 }), ROUTE_U25, ro) == 1,
                "routes: U25 arm, MISS u25 with a configuration id (device): FAIL");
        expect(route_verdict(join({ routes("target", 0, 120, 0, {}), warn_u25 }), ROUTE_U25, ro) == 2, "routes: U25 arm, no mtp lines: INVALID");
        expect(route_verdict(join({ routes("target", 0, 120, 0, {}), routes("mtp", 0, 30, 0, {}) }), ROUTE_U25, ro) == 2,
                "routes: U25 arm without its WARN line: INVALID");
        expect(route_verdict(join({ routes("target", 0, 120, 0, {}), routes("mtp", 0, 30, 0, {}), warn_so }), ROUTE_U25, ro) == 1,
                "routes: U25 arm, a WARN line of another reason: FAIL");
        expect(route_verdict(join({ u_ok, { "QWEN4_QSA_TOK_DROP ctx=mtp what=lines" } }), ROUTE_U25, ro) == 2, "routes: U25 arm with a DROP line: INVALID");
        expect(route_verdict(join({ u_ok, { "QWEN4_QSA_TOK_MISS ctx=target reason=u25 count=120 inspected=120" } }), ROUTE_U25, ro) == 2,
                "routes: U25 arm, a MISS line repeated: INVALID");
        auto u_insp = u_ok;
        u_insp[0] = "QWEN4_QSA_TOK_HIT ctx=target kind=target count=0 inspected=121";
        expect(route_verdict(u_insp, ROUTE_U25, ro) == 2, "routes: U25 arm, inspected not the same on every line: INVALID");
        expect(route_verdict(join({ routes("target", 0, 120, 0, {}, 1), routes("mtp", 0, 30, 0, {}), warn_u25 }), ROUTE_U25, ro) == 2,
                "routes: U25 arm, ATTEMPT failed=1: INVALID");
        expect(route_verdict(join({ routes("target", 0, 120, 0, {}), routes("mtp", 0, 30, 0, {}, 0, 2), warn_u25 }), ROUTE_U25, ro) == 1,
                "routes: U25 arm, attention nodes in the mirror graphs: FAIL");
        expect(route_verdict(join({ u_ok, { "QWEN4_QSA_TOK_HIT ctx=draft kind=target count=0 inspected=0" } }), ROUTE_U25, ro) == 2,
                "routes: a route line of another role: INVALID");
        expect(route_verdict(so_ok, ROUTE_SCHED_ONLY, ro) == 0 && route_verdict(so_ok, ROUTE_U25, ro) == 1 && route_verdict(u_ok, ROUTE_SCHED_ONLY, ro) == 1,
                "routes: the CPU fixture (MISS sched_only only, WARN sched_only): ok there, FAIL as the U25 arm; the U25 lines FAIL as the fixture");
        // a fresh process: its ROUTES process line, bound by the parent
        std::string rw;
        expect(child_route_verdict("x\nROUTES process arm=u25 verdict=ok\nRESULT PASS\n", ROUTE_U25, rw) == 0 &&
                child_route_verdict("ROUTES process arm=u25 verdict=FAIL\n", ROUTE_U25, rw) == 1 &&
                child_route_verdict("ROUTES process arm=u25 verdict=INVALID why=x\n", ROUTE_U25, rw) == 2,
                "routes, fresh process: its ROUTES process line ok / FAIL / INVALID");
        expect(child_route_verdict("RESULT PASS\n", ROUTE_U25, rw) == -1 && child_route_verdict("ROUTES process arm=f verdict=ok\n", ROUTE_U25, rw) == 2 &&
                child_route_verdict("ROUTES process arm=u25 verdict=ok\nROUTES process arm=u25 verdict=ok\n", ROUTE_U25, rw) == 2,
                "routes, fresh process: no line (not bound), a line of another arm or two lines: not ok");
        std::string rl;
        expect(route_fold(ROUTE_U25, 0, { 0, 0 }, rl) == 0 && rl == "arm u25: this process ok, fresh 1 ok, fresh 2 ok" &&
                route_fold(ROUTE_U25, 0, { 0, 1 }, rl) == 1 && route_fold(ROUTE_U25, 0, { -1, 0 }, rl) == 2 && route_fold(ROUTE_F, -1, {}, rl) == 2 &&
                route_fold(ROUTE_F, 1, { 2, -1 }, rl) == 1, "routes, the run: this process and both fresh ones folded (FAIL first, not bound = INVALID)");
    }
    printf("self-test: %d cases, %d failed\n", n_case, n_fail);
    printf("RESULT %s (host check of the comparator, the state parser and the verdicts, no model)\n", n_fail == 0 ? "PASS" : "FAIL");
    return n_fail == 0 ? 0 : 1;
}

//
// main
//

#ifndef _WIN32
// B alone in a fresh process: this program with --ref-only --dump FILE, its output in FILE.log; returns its exit code (-1: it did not
// exit normally)
static int run_child(const std::vector<std::string> & args, const std::string & dump) {
    std::vector<std::string> a = args;
    a.push_back("--ref-only");
    a.push_back("--dump");
    a.push_back(dump);
    std::vector<char *> argv;
    for (auto & s : a) {
        argv.push_back(&s[0]);
    }
    argv.push_back(nullptr);
    fflush(stdout);
    fflush(stderr);
    const pid_t pid = fork();
    if (pid == 0) {
        FILE * f = freopen((dump + ".log").c_str(), "w", stdout);
        if (f == nullptr || dup2(fileno(stdout), fileno(stderr)) < 0) {
            _exit(2);
        }
        execv("/proc/self/exe", argv.data());
        _exit(2);
    }
    int st = 0;
    if (pid < 0 || waitpid(pid, &st, 0) != pid) {
        return -1;
    }
    const int rc = WIFEXITED(st) ? WEXITSTATUS(st) : -1;
    printf("fresh process %s: exit %d (output %s.log)\n", dump.c_str(), rc, dump.c_str());
    return rc;
}
#endif

#include "qwen4-sched-pieces.h"

int main(int argc, char ** argv) {
    if (argc > 1 && !strcmp(argv[1], "--check-pieces")) {
        return sched_pieces::run(argc, argv);
    }
    std::string model, corpus, states, states_out, shortlist, dump, dump_dir, scope = "contract";
    std::string temps_s = "0.6,1.0", variants_s, arms_s = "cob,sep", refs_s, expect_refusal, pmin_s;
    int depth = 8192, depth_other = 8192, n_ctx = 0, shortlist_n = 0;
    bool expect_diff = false, sched_inv = true, unified = true, fresh_pair = false, ref_only = false, cpu = false;
    bool short_b = false;
    // the U25 arm (--u25-off): the switch acts in this process, every graph class U
    bool u25_off = false;
    // the locked device set of the attention layers of each role, as the witness line prints it (the CPU harness: CPU)
    std::string expect_devs;
    std::vector<std::pair<std::string, std::string>> judge_files; // a dump and the --arms list in force where it was named ("": --arms)
    std::vector<std::string> child_args = { argv[0] };
    for (int i = 1; i < argc; i++) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) {
                fprintf(stderr, "missing value for %s\n", a.c_str());
                exit(2);
            }
            return argv[++i];
        };
        auto next_num = [&](int & v) {
            const std::string x = next();
            if (!parse_num(x, v)) {
                fprintf(stderr, "%s: not a number: '%s'\n", a.c_str(), x.c_str());
                exit(2);
            }
        };
        const int i0 = i;
        if      (a == "--self-test")          { return self_test(); }
        else if (a == "--judge")              {
            std::string arms_u;
            while (i + 1 < argc) {
                const std::string f = argv[++i];
                if (f == "--arms" && i + 1 < argc) {
                    arms_u = argv[++i];
                    continue;
                }
                judge_files.push_back({ f, arms_u });
            }
        }
        else if (a == "-m")                   { model       = next(); }
        else if (a == "--corpus")             { corpus      = next(); }
        else if (a == "--depth")              { next_num(depth); }
        else if (a == "--depth-other")        { next_num(depth_other); }
        else if (a == "--ctx")                { next_num(n_ctx); }
        else if (a == "--states")             { states      = next(); }
        else if (a == "--write-states")       { states_out  = next(); }
        else if (a == "--shortlist")          { shortlist   = next(); }
        else if (a == "--shortlist-n")        { next_num(shortlist_n); }
        else if (a == "--temp-b")             { temps_s     = next(); }
        else if (a == "--variants")           { variants_s  = next(); }
        else if (a == "--pmin")               { pmin_s      = next(); }
        else if (a == "--arms")               { arms_s      = next(); }
        else if (a == "--refs")               { refs_s      = next(); }
        else if (a == "--scope")              { scope       = next(); }
        else if (a == "--dump")               { dump        = next(); continue; }
        else if (a == "--dump-dir")           { dump_dir    = next(); continue; }
        else if (a == "--fresh-pair")         { fresh_pair  = true; continue; }
        else if (a == "--ref-only")           { ref_only    = true; continue; }
        else if (a == "--short-b")            { short_b     = true; continue; }
        else if (a == "--expect-diff")        { expect_diff = true; }
        else if (a == "--expect-refusal")     { expect_refusal = next(); }
        else if (a == "--no-sched-invariant") { sched_inv   = false; }
        else if (a == "--no-kv-unified")      { unified     = false; }
        else if (a == "--cpu")                { cpu         = true; }
        else if (a == "--expect-attn-devs" && i + 1 < argc) { expect_devs = argv[++i]; }
        else if (a == "--check-states")       { g_check_states = true; }
        else if (a == "--u25-off")            { u25_off     = true; }
        else if (a == "--plant-fault")        {
            const std::string k = next();
            g_plant = k == "count" ? PLANT_COUNT : k == "pos" ? PLANT_POS : PLANT_NONE;
            if (g_plant == PLANT_NONE) {
                fprintf(stderr, "--plant-fault takes count or pos\n");
                return 2;
            }
            g_planted = g_plant_open = true;
        }
        else {
            fprintf(stderr, "unknown option %s\n", a.c_str());
            return 2;
        }
        for (int j = i0; j <= i; j++) {
            child_args.push_back(argv[j]);
        }
    }
    if (short_b) {
        if (!ref_only || dump.empty() || !judge_files.empty() || !states.empty() || !states_out.empty() || !pmin_s.empty() ||
                !sched_inv || !unified || expect_diff || !expect_refusal.empty() || cpu || fresh_pair || u25_off || g_check_states || g_planted) {
            fprintf(stderr, "--short-b requires a standalone unified GPU --ref-only --dump run\n");
            return 2;
        }
        SCRIPT[0].n = 1;
    }
    if (cpu) {
        g_result_tag = " (cpu harness check only, not a GPU result)";
    }
    std::vector<float> temps;
    for (const auto & t : split_list(temps_s)) {
        float x = 0.0f;
        if (!parse_num(t, x)) {
            fprintf(stderr, "--temp-b: not a finite number: '%s'\n", t.c_str());
            return 2;
        }
        temps.push_back(x);
    }
    std::vector<const vdef *> vsel;
    for (const auto & v : variants()) {
        const auto want = split_list(variants_s);
        if (want.empty() || std::find(want.begin(), want.end(), v.id) != want.end()) {
            vsel.push_back(&v);
        }
    }
    const std::vector<std::string> arms = split_list(arms_s);
    std::string matrix_why;
    const bool matrix_good = matrix_ok(temps, split_list(variants_s), arms, matrix_why);
    if (!judge_files.empty()) {
        // the planned arms of each dump: the matrix of these options, the arms of the --arms in force where the dump was named
        const std::vector<std::string> refs = refs_s.empty() ? std::vector<std::string>{ "ref", "ref2", "refnx" } : split_list(refs_s);
        const std::set<std::string> refs_u(refs.begin(), refs.end());
        if (refs_u.size() != refs.size() || !refs_u.count("ref") ||
                std::any_of(refs.begin(), refs.end(), [](const std::string & r) { return r != "ref" && r != "ref2" && r != "refnx"; })) {
            fprintf(stderr, "--judge: --refs takes ref and also ref2, refnx, each once\n");
            return 2;
        }
        std::vector<judge_unit> units;
        for (const auto & [f, arms_u] : judge_files) {
            const std::vector<std::string> arms_f = arms_u.empty() ? arms : split_list(arms_u);
            if (!matrix_ok(temps, split_list(variants_s), arms_f, matrix_why)) {
                fprintf(stderr, "--judge: %s (dump %s)\n", matrix_why.c_str(), f.c_str());
                return 2;
            }
            judge_unit u;
            u.name = f;
            u.want = arm_roster(temps, vsel, arms_f, refs);
            u.u25  = u25_off;
            units.push_back(std::move(u));
        }
        return judge(units);
    }
    std::vector<int> pmin_n;
    for (const auto & x : split_list(pmin_s)) {
        pmin_n.push_back(x == "3" ? 3 : x == "4" ? 4 : 0);
    }
    const bool pmin = !pmin_n.empty();
    if (pmin && (std::count(pmin_n.begin(), pmin_n.end(), 0) > 0 || fresh_pair || ref_only || !states_out.empty() || g_planted || expect_diff ||
            !expect_refusal.empty() || g_check_states || scope != "contract" || !variants_s.empty())) {
        fprintf(stderr, "--pmin takes 3 and / or 4, and none of --fresh-pair, --ref-only, --write-states, --plant-fault, --expect-diff, "
                "--expect-refusal, --check-states, --scope, --variants\n");
        return 2;
    }
    if (!matrix_good) {
        fprintf(stderr, "%s\n", matrix_why.c_str());
        return 2;
    }
    // the U25 arm runs the contract (or its split scope) on the states of the default arm's producer; the other modes are arms of their own
    const std::string u25_why = u25_usage_why(u25_off, !states.empty(), !states_out.empty(), expect_diff, !expect_refusal.empty(), pmin, g_planted);
    if (!u25_why.empty()) {
        fprintf(stderr, "%s\n", u25_why.c_str());
        return 2;
    }
    if (model.empty() || corpus.empty() || !refs_s.empty() || (scope != "contract" && scope != "split") ||
            (!states.empty() && !states_out.empty()) || (fresh_pair && (ref_only || !states_out.empty() || g_planted)) ||
            (!expect_refusal.empty() && (fresh_pair || !states.empty() || !states_out.empty() || g_planted || expect_diff))) {
        fprintf(stderr, "usage: %s -m MODEL --corpus FILE [options], see the head of tests/test-qwen4-cob.cpp\n", argv[0]);
        return 2;
    }

    // the matrix of this run: the groups it judges and the expected result of each
    std::vector<bool> judged(G_COUNT, false);
    judged[G_CTL_INPROC] = !ref_only && states_out.empty();
    judged[G_CTL_FRESH] = judged[G_CTL_PROC] = fresh_pair;
    judged[G_CTL_NX] = judged[G_CTL_INPROC];
    judged[G_SPLIT] = judged[G_CTL_INPROC];
    judged[G_DSTATE] = judged[G_CTL_INPROC] && !expect_diff;
    judged[G_DPROP] = judged[G_ALONE] = judged[G_CTL_INPROC] && !expect_diff && scope == "contract";
    judged[G_STATE] = judged[G_CTL_INPROC];
    if (pmin) {
        judged[G_CTL_NX] = judged[G_ALONE] = false;
        judged[G_SPEC_ROW] = judged[G_DSTATE];
    }
    // the route lines are bound in the default arm and the U25 arm of the contract and the split scope (the GPU: class F or the U25
    // switch; the CPU harness: the scheduler-only fixture); the other arms leave them unbound
    const bool route_bound = sched_inv && !expect_diff && !pmin && states_out.empty() && expect_refusal.empty() && !g_check_states && !g_planted;
    g_route.arm = !route_bound ? ROUTE_NONE : cpu ? ROUTE_SCHED_ONLY : u25_off ? ROUTE_U25 : ROUTE_F;
    g_route.child.assign(route_bound && fresh_pair ? 2 : 0, -1);

    // --pmin: the forced exits are a test hook of common (refused there without the flag): no run without it
    if (pmin) {
        const char * f = getenv("LLAMA_TEST_FLAG");
        if (f == nullptr || strcmp(f, "1") != 0) {
            printf("INVALID: --pmin needs LLAMA_TEST_FLAG=1 (the forced p-min exits are a test hook), nothing was run\n");
            return 2;
        }
    }

    // a GPU run compares the devices of each role with a locked set: refused before any context or child process is made
    if (!cpu && expect_devs.empty()) {
        printf("INVALID: a GPU run needs the locked device set of the attention layers (--expect-attn-devs), nothing was run\n");
        return 2;
    }

    // the configuration of the states (a prefill of one sequence per call does not depend on --sched-invariant), and the one that every
    // process of a comparison must share
    const std::string states_config = "model=" + model + " corpus=" + corpus + " depth=" + std::to_string(depth) + " depth_other=" +
        std::to_string(depth_other) + " n_ctx=" + std::to_string(n_ctx) + " kv_unified=" + std::to_string((int) unified) + " shortlist=" +
        shortlist + " shortlist_n=" + std::to_string(shortlist_n) + (cpu ? " cpu-harness-only" : "");
    // the test-only switch of the library that turns the split off (the fail-before arm; honoured only with LLAMA_TEST_FLAG=1): the same
    // rule as the library, the literal value "1" for both (the effective split of each context is read from its creation log below)
    const char * one_seq_off_env = getenv("LLAMA_TEST_ONE_SEQ_OFF");
    const char * test_flag_env   = getenv("LLAMA_TEST_FLAG");
    const bool one_seq_off = one_seq_off_env && strcmp(one_seq_off_env, "1") == 0 && test_flag_env && strcmp(test_flag_env, "1") == 0;
    const std::string config = states_config + " sched_invariant=" + std::to_string((int) sched_inv) + (one_seq_off ? " one_seq_off" : "") +
        (g_check_states ? " check-states" : "") + (u25_off ? " u25_off" : "") + (short_b ? " short-b" : "");

    // B alone twice in fresh processes, before this process uses the GPU
    std::string fresh[2];
    if (fresh_pair) {
#ifdef _WIN32
        printf("INVALID: --fresh-pair needs fork / exec\n");
        return 2;
#else
        if (dump_dir.empty()) {
            char tmpl[] = "/tmp/qwen4-cob-XXXXXX";
            const char * d = mkdtemp(tmpl);
            dump_dir = d ? d : "";
        }
        for (int i = 0; i < 2; i++) {
            fresh[i] = dump_dir + "/fresh" + std::to_string(i + 1) + ".bin";
            const int rc = dump_dir.empty() ? -1 : run_child(child_args, fresh[i]);
            if (g_route.arm != ROUTE_NONE && rc >= 0) {
                // the route lines of the child, bound there: its ROUTES process line
                bytes lb;
                std::string rwhy;
                const int cv = file_rw(fresh[i] + ".log", lb, false) ? child_route_verdict(std::string(lb.begin(), lb.end()), g_route.arm, rwhy) : -1;
                g_route.child[i] = cv;
                printf("ROUTES fresh process %d: %s%s%s\n", i + 1, cv < 0 ? "not bound" : VERDICT_NAME[cv], rwhy.empty() ? "" : " - ", rwhy.c_str());
                if ((rc == 1 && cv == 1) || (rc == 2 && cv == 2)) {
                    // the child bound its route lines and its result is theirs (a route FAIL or INVALID, not a check of its own)
                    return finish(judged);
                }
            }
            if (rc == 1) {
                // the child saw a FAIL (B alone judges only its state checks): it stays a FAIL here, not missing evidence
                g_faults.push_back({ "fresh process " + std::to_string(i + 1) + " (B alone): see " + fresh[i] + ".log", -1, false, F_CHILD });
                g_v.n_checks[G_STATE]++;
                g_v.n_bad[G_STATE]++;
                printf("CHECK %-10s fresh process %d: FAIL in the child (its state check, see %s.log)\n", GRP_NAME[G_STATE], i + 1, fresh[i].c_str());
                return finish(judged);
            }
            if (rc != 0) {
                harness_error("the fresh process " + std::to_string(i + 1) + " did not give a result (exit " + std::to_string(rc) + ")");
                return finish(judged);
            }
        }
#endif
    }

    llama_log_set(log_cb, nullptr);
    llama_backend_init();

    printf("test-qwen4-cob (build %d, %s): %s, scope %s, mode %s, B at T %s, variants %s, arms %s%s%s\n", llama_build_number(), llama_commit(),
            config.c_str(), scope.c_str(), expect_diff ? "fail-before" : "contract", temps_s.c_str(), variants_s.empty() ? "all" : variants_s.c_str(),
            arms_s.c_str(), ref_only ? ", B alone only (fresh process)" : "", states_out.empty() ? "" : ", writes the states");
    if (!expect_refusal.empty()) {
        printf("MATRIX creation refused: %s (no context, every check N/A)\n", expect_refusal.c_str());
    } else {
        printf("MATRIX");
        for (int g = 0; g < G_COUNT; g++) {
            if (judged[g]) {
                printf(" %s=%s", GRP_NAME[g], g == G_SPLIT && expect_diff ? "DIFF" : g == G_STATE && g_planted ?
                        (g_plant == PLANT_COUNT ? "the planted FAULT (cell count, seq 1, draft, after the restores of the first arm)" :
                                                  "the planted FAULT (positions, seq 1, draft, after the restores of the first arm)") : "EQ");
            }
        }
        printf("\n");
    }

    if (!cpu && ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU) == nullptr && ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_IGPU) == nullptr) {
        printf("INVALID: no GPU device (this test is for the GPU)\n");
        return 2;
    }

    common_params & p = E.params;
    p.model.path            = model;
    // one stream per sequence without a unified cache: each stream holds n_ctx / 4 cells
    p.n_ctx                 = n_ctx > 0 ? n_ctx : unified ? depth + 3*depth_other + 4096 : 4*(std::max(depth, depth_other) + 4096);
    p.n_batch               = 2048;
    p.n_ubatch              = 1024;
    p.n_parallel            = 4;
    p.kv_unified            = unified;
    p.cache_type_k          = GGML_TYPE_Q8_0;
    p.cache_type_v          = GGML_TYPE_Q8_0;
    p.flash_attn_type       = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    p.n_gpu_layers          = cpu ? 0 : 999;
    p.no_host               = !cpu;
    if (cpu) {
        p.devices                        = { nullptr };
        p.no_op_offload                  = true;
        p.speculative.draft.devices      = { nullptr };
        p.speculative.draft.n_gpu_layers = 0;
    }
    p.fit_params            = false;
    p.warmup                = false;
    p.sched_invariant       = sched_inv;
    p.speculative.types     = { COMMON_SPECULATIVE_TYPE_DRAFT_MTP };
    p.speculative.draft.n_max         = N_DRAFT;
    p.speculative.draft.p_min         = 0.0f;
    p.speculative.draft.probabilistic = true;
    p.speculative.draft.shortlist     = shortlist;
    p.speculative.draft.shortlist_n   = shortlist_n;
    // the output limits of the server: n_parallel x (1 + n-max) rows per call, 1 + n-max per sequence
    const auto lim = common_speculative_get_output_limits(p.n_batch, p.n_parallel, p.speculative.draft.n_max);
    p.n_outputs_max         = lim.total;
    p.n_outputs_max_per_seq = lim.per_seq;
    postprocess_cpu_params(p.cpuparams, nullptr);
    postprocess_cpu_params(p.cpuparams_batch, &p.cpuparams);
    postprocess_cpu_params(p.speculative.draft.cpuparams, &p.cpuparams);
    postprocess_cpu_params(p.speculative.draft.cpuparams_batch, &p.cpuparams_batch);

    auto init = common_init_from_params(p);
    E.model = init->model();
    E.ctx   = init->context();
    if (!expect_refusal.empty()) {
        // the target context (the first one made) must be refused by the sched_invariant check, with this reason as one of its reasons
        // (the reasons are the text after "): " of the error line, ", " between them; a reason is matched whole)
        const size_t at = g_log_errors.find("sched_invariant check = refused");
        const std::string line = at == std::string::npos ? "" : g_log_errors.substr(at, g_log_errors.find('\n', at) - at);
        const size_t r0 = line.find("): ");
        const std::string reasons = r0 == std::string::npos ? "" : line.substr(r0 + 3);
        bool has_reason = false;
        for (size_t b = 0; !reasons.empty() && b <= reasons.size(); ) {
            const size_t e = std::min(reasons.find(", ", b), reasons.size());
            has_reason = has_reason || reasons.compare(b, e - b, expect_refusal) == 0;
            b = e + 2;
        }
        const bool refused = E.model != nullptr && E.ctx == nullptr && has_reason;
        printf("ARM sched_invariant=%d kv_unified=%d n_stream=%d creation %s%s\n", (int) p.sched_invariant, (int) p.kv_unified,
                p.kv_unified ? 1 : p.n_parallel, E.ctx ? "made" : "refused: ", E.ctx ? "" : line.c_str());
        // the witness line of the refused target: every field against its locked value, the refusal with the reasons of the error line
        const char * tf = getenv("LLAMA_TEST_FLAG");
        const char * ta = getenv("LLAMA_TEST_SCHED_ARM");
        const char * tr = getenv("GGML_KPERF_TRACE");
        const bool flag1 = tf && strcmp(tf, "1") == 0;
        const std::string arm = flag1 && ta && (strcmp(ta, "sched-only") == 0 || strcmp(ta, "observe") == 0) ? ta : "none";
        const int n_stream = p.kv_unified ? 1 : p.n_parallel;
        for (const auto & w : g_log_witness) {
            printf("WITNESS %s\n", w.c_str());
        }
        // one role: the target (the draft is never made when the target is refused)
        std::map<std::string, std::string> wv_target = {
                { "arch", "qwen4exp" }, { "ctx", "target" }, { "attn_devs", cpu ? "CPU" : expect_devs }, { "sched_invariant", "1" },
                { "ubatch_one_seq", "1 (sched_invariant)" }, { "override", "off" }, { "flash_attn", "1" }, { "trace", tr && *tr ? tr : "none" },
                { "test_flag", flag1 ? "1" : "0" }, { "cfg_u", expected_cfg_u(cpu, n_stream) }, { "mode_force", "off" }, { "test_arm", arm },
                { "check", E.ctx ? "passed" : "refused: " + reasons } };
        // never the U25 arm here (--u25-off refuses --expect-refusal): the switch idle, and not requested by the environment
        u25_lock(wv_target, false, expected_cfg_u(cpu, n_stream) == "none" && std::string(arm) != "sched-only");
        std::string wwhy;
        const int wv = witness_verdict(g_log_witness, { "target" }, { { "target", wv_target } }, wwhy, SIZE_MAX,
                u25_request_why(tf, getenv("GGML_KPERF_OFF"), getenv("LLAMA_TEST_KPOOL_FORCE"), false));
        std::string why;
        const int v = refusal_verdict(E.model != nullptr, E.ctx != nullptr, reasons, has_reason, wv, wwhy, why);
        GGML_ASSERT(v != 0 || refused);
        printf("RESULT %s%s%s%s%s\n", v == 0 ? "PASS" : v == 1 ? "FAIL" : "INVALID", g_result_tag, why.empty() ? "" : " (", why.c_str(),
                why.empty() ? "" : ")");
        return v;
    }
    if (E.model == nullptr) {
        printf("INVALID: the model did not load\n");
        return 2;
    }
    // every layer on the GPU: missing evidence, judged after the witness lines
    std::string off_why;
    {
        int n_off = -1, n_all = -2;
        const char * q = strstr(g_log_offload.c_str(), "offloaded ");
        if (!cpu && (q == nullptr || sscanf(q, "offloaded %d/%d", &n_off, &n_all) != 2 || n_off != n_all || n_all <= 0)) {
            off_why = "not every layer runs on the GPU: " + g_log_offload + "; ";
        }
    }
    common_speculative_init_result_ptr spec_init;
    if (E.ctx != nullptr) {
        common_params pd = common_base_params_to_speculative(p);
        spec_init = common_speculative_init_from_params(pd, E.model, E.ctx);
        E.ctx_dft = spec_init ? spec_init->context() : nullptr;
    }
    // the route lines of a bound arm: the draft and the target context freed (each prints its lines then), the lines echoed and bound
    auto bind_routes = [&]() {
        if (g_route.arm == ROUTE_NONE) {
            return;
        }
        p.speculative.draft.ctx_tgt = nullptr;
        p.speculative.draft.ctx_dft = nullptr;
        E.ctx_dft = nullptr;
        spec_init.reset();
        E.ctx   = nullptr;
        E.model = nullptr;
        init.reset();
        for (const auto & l : g_gate.lines) {
            if (l.rfind("QWEN4_QSA_", 0) == 0) {
                printf("ROUTE %s\n", l.c_str());
            }
        }
        std::vector<std::string> out;
        g_route.self = route_verdict(g_gate.lines, g_route.arm, out);
        for (const auto & l : out) {
            printf("%s\n", l.c_str());
        }
    };
    {
        // the configuration of this arm as the library runs it: the switch, the KV streams and the split of the target and the draft
        // context (from their creation lines); the split must be the one the arm needs
        const llama_context_params ct = common_context_params_to_llama(p);
        const std::string one_t = g_log_one_seq.size() > 0 ? g_log_one_seq[0] : "missing";
        const std::string one_d = g_log_one_seq.size() > 1 ? g_log_one_seq[1] : "missing";
        printf("ARM sched_invariant=%d kv_unified=%d n_stream=%d test_one_seq_off=%d check_states=%d ubatch_one_seq target=%s draft=%s\n",
                (int) p.sched_invariant, (int) ct.kv_unified, ct.kv_unified ? 1 : (int) ct.n_seq_max, (int) one_seq_off, (int) g_check_states,
                one_t.c_str(), one_d.c_str());
        // contract / split: the split on (by --sched-invariant, or forced for qwen4exp on gfx1103 without it); fail-before: off by the
        // test override. The LOCKED split and reason of this arm (not copied from the library's own lines)
        const std::string why_locked = expect_diff ? "off: test override LLAMA_TEST_ONE_SEQ_OFF" : sched_inv ? "sched_invariant" :
            "forced: qwen4exp on gfx1103";
        const std::string want = std::string(expect_diff ? "false" : "true") + " (" + why_locked + ")";
        const bool split_ok = g_log_one_seq.size() == 2 && one_t == want && one_d == want;
        // one witness line per context, from the library that runs: the target, then the MTP draft; every field parsed and compared
        // by role with the locked values of this arm (the locked split and reason, the locked device set)
        const char * tf = getenv("LLAMA_TEST_FLAG");
        const char * ta = getenv("LLAMA_TEST_SCHED_ARM");
        const char * tr = getenv("GGML_KPERF_TRACE");
        const bool flag1 = tf && strcmp(tf, "1") == 0;
        const std::string arm = !sched_inv ? "n/a" :
            flag1 && ta && (strcmp(ta, "sched-only") == 0 || strcmp(ta, "observe") == 0) ? ta : "none";
        const int n_stream = ct.kv_unified ? 1 : (int) ct.n_seq_max;
        for (const auto & w : g_log_witness) {
            printf("WITNESS %s\n", w.c_str());
        }
        // the same locked values for both roles (the arms lock one device set: one gfx1103 device, or the CPU harness); the override
        // and the U25 switch requested by the environment exactly where the arm needs them (else another arm: INVALID) and applied by
        // the library (else a FAIL)
        const std::string env_why = override_request_why(one_seq_off, expect_diff) +
            u25_request_why(tf, getenv("GGML_KPERF_OFF"), getenv("LLAMA_TEST_KPOOL_FORCE"), u25_off);
        std::map<std::string, std::string> wv_role = {
            { "arch", "qwen4exp" }, { "attn_devs", cpu ? "CPU" : expect_devs }, { "sched_invariant", sched_inv ? "1" : "0" },
            { "ubatch_one_seq", std::string(expect_diff ? "0" : "1") + " (" + why_locked + ")" },
            { "override", expect_diff ? "on" : "off" }, { "flash_attn", "1" }, { "trace", tr && *tr ? tr : "none" },
            { "test_flag", flag1 ? "1" : "0" }, { "cfg_u", expected_cfg_u(cpu, n_stream) }, { "mode_force", "off" }, { "test_arm", arm },
            { "check", sched_inv ? "passed" : "n/a" } };
        u25_lock(wv_role, u25_off, expected_cfg_u(cpu, n_stream) == "none" && !(sched_inv && std::string(arm) == "sched-only"));
        auto wv_target = wv_role, wv_mtp = wv_role;
        wv_target["ctx"] = "target";
        wv_mtp["ctx"]    = "mtp";
        // the target line is required; the MTP line only when its context was made (a failed creation is named apart)
        std::string wwhy;
        const int wv = witness_verdict(g_log_witness, { "target", "mtp" }, { { "target", wv_target }, { "mtp", wv_mtp } }, wwhy,
                E.ctx_dft != nullptr ? 2 : 1, env_why);
        std::string why;
        const int v = creation_verdict(wv, wwhy, E.ctx != nullptr, E.ctx_dft != nullptr, off_why, split_ok,
                "the creation lines are not \"" + want + "\" (" + std::to_string(g_log_one_seq.size()) + " lines); ", why);
        if (v == 1) {
            // a demonstrated wrong effective value is a FAIL of the run, also when other evidence is missing
            printf("RESULT FAIL%s (the witness lines show another configuration than the locked arm: %s)\n", g_result_tag, why.c_str());
            return 1;
        }
        if (v == 2) {
            printf("INVALID: the contexts do not run the locked configuration of this arm: %s\n", why.c_str());
            return 2;
        }
    }
    p.speculative.draft.ctx_tgt = E.ctx;
    p.speculative.draft.ctx_dft = E.ctx_dft;
    E.n_vocab  = llama_vocab_n_tokens(llama_model_get_vocab(E.model));
    E.n_embd_h = llama_model_n_embd_out(E.model);
    {
        std::ifstream f(corpus, std::ios::binary);
        std::string s((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        const llama_vocab * vocab = llama_model_get_vocab(E.model);
        const int n = -llama_tokenize(vocab, s.c_str(), (int32_t) s.size(), nullptr, 0, false, true);
        E.corpus.resize(std::max(0, n));
        if (n > 0) {
            llama_tokenize(vocab, s.c_str(), (int32_t) s.size(), E.corpus.data(), n, false, true);
        }
        printf("corpus %s: %zu tokens\n", corpus.c_str(), E.corpus.size());
        if (E.corpus.size() < OFF[3] + 4096) {
            printf("INVALID: the corpus has fewer than %zu tokens\n", OFF[3] + 4096);
            return 2;
        }
    }

    // the states: prefilled here, written for later processes (--write-states), or read (--states, never prefilled)
    {
        const std::string dir = !states.empty() ? states : states_out;
        auto base = [&](llama_seq_id s) {
            const int n = s == 1 ? depth : depth_other;
            // a state of a unified cache does not load into a context with one stream per sequence: files of their own
            return dir + "/s" + std::to_string(s) + "-" + std::to_string(n) + (unified ? "" : "-streams");
        };
        if (!states.empty()) {
            bytes man;
            if (!file_rw(states + "/producer" + (unified ? "" : "-streams") + ".txt", man, false)) {
                harness_error("no producer manifest in " + states);
                return finish(judged);
            }
            const std::string m(man.begin(), man.end());
            printf("states from %s, producer: %s", states.c_str(), m.c_str());
            if (m.find("config: " + states_config + "\n") == std::string::npos) {
                harness_error("the states were produced with another configuration");
                return finish(judged);
            }
            for (llama_seq_id s = 0; s < 4; s++) {
                S[s].n = s == 1 ? depth : depth_other;
                for (auto [ext, buf] : { std::pair<const char *, bytes *>{ ".tgt", &S[s].tgt }, { ".dft", &S[s].dft }, { ".spec", &S[s].spec } }) {
                    if (!file_rw(base(s) + ext, *buf, false)) {
                        harness_error("missing state file " + base(s) + ext);
                        return finish(judged);
                    }
                    const std::string h = hex_hash(*buf);
                    const bool named = manifest_names(m, base(s) + ext, buf->size(), h);
                    printf("  state %s%s: %zu bytes, hash %s%s\n", base(s).c_str(), ext, buf->size(), h.c_str(), named ? "" : " NOT IN THE MANIFEST");
                    if (!named) {
                        harness_error("state file " + base(s) + ext + " is not the one of the manifest");
                        return finish(judged);
                    }
                }
                std::string err;
                if (!positions_ok(S[s].tgt, s, S[s].n, err) || !positions_ok(S[s].dft, s, S[s].n, err)) {
                    harness_error("state file " + base(s) + ": " + err);
                    return finish(judged);
                }
            }
        } else {
            common_speculative * spec = common_speculative_init(p.speculative, 4);
            std::string man = "build " + std::to_string(llama_build_number()) + " " + llama_commit() + "\nconfig: " + states_config + "\n";
            for (llama_seq_id s = 0; s < 4; s++) {
                if (!prefill(spec, s, s == 1 ? depth : depth_other)) {
                    common_speculative_free(spec);
                    return finish(judged);
                }
                printf("prefilled seq %d to %d tokens\n", s, S[s].n);
                if (!states_out.empty()) {
                    for (auto [ext, buf] : { std::pair<const char *, bytes *>{ ".tgt", &S[s].tgt }, { ".dft", &S[s].dft }, { ".spec", &S[s].spec } }) {
                        if (!file_rw(base(s) + ext, *buf, true)) {
                            harness_error("could not write " + base(s) + ext);
                        }
                        man += base(s) + ext + " " + std::to_string(buf->size()) + " " + hex_hash(*buf) + "\n";
                    }
                }
            }
            common_speculative_free(spec);
            if (!states_out.empty()) {
                bytes mb(man.begin(), man.end());
                if (!file_rw(states_out + "/producer" + (unified ? "" : "-streams") + ".txt", mb, true)) {
                    harness_error("could not write the producer manifest");
                }
                printf("states written to %s:\n%s", states_out.c_str(), man.c_str());
                printf("RESULT %s%s\n", n_harness_err == 0 ? "PASS" : "INVALID", g_result_tag);
                llama_backend_free();
                return n_harness_err == 0 ? 0 : 2;
            }
        }
        fflush(stdout);
    }

    if (pmin) {
        printf("PMIN sequences %s, rotations 0 .. N-1, T %s: per sequence split / dprop / dstate cob vs sep EQ, spec-row per arm EQ, ctl-inproc cob vs cob2 (r 0) EQ\n",
                pmin_s.c_str(), temps_s.c_str());
        std::map<std::string, rowset> pr;
        int n_checks_t[2][G_COUNT] = {}, n_bad_t[2][G_COUNT] = {};
        bool all_ok = true;
        for (size_t it = 0; it < temps.size() && all_ok; it++) {
            const std::string Tn = tname(temps[it]);
            const verdict_t v0 = g_v;
            for (int n : pmin_n) {
                for (int rot = 0; rot < n && all_ok; rot++) {
                    const std::string k = Tn + "/pmin" + std::to_string(n) + "r" + std::to_string(rot);
                    for (const char * arm : { "cob", "sep", "cob2" }) {
                        if (strcmp(arm, "cob2") == 0 && rot != 0) {
                            continue;
                        }
                        run_t r;
                        if (!pm_run(k + "/" + arm, n, rot, strcmp(arm, "sep") != 0, temps[it], r)) {
                            all_ok = false;
                            break;
                        }
                        pr[k + "/" + arm] = r.rows;
                        pm_spec_row(k + "/" + arm, n, r.rows);
                    }
                    if (!all_ok) {
                        break;
                    }
                    for (llama_seq_id s = 0; s < n; s++) {
                        pm_check(k + " cob vs sep", s, pr[k + "/cob"], pr[k + "/sep"]);
                    }
                    if (pr.count(k + "/cob2")) {
                        check(G_CTL_INPROC, k + " cob vs cob2", true, pr[k + "/cob"], pr[k + "/cob2"]);
                    }
                }
            }
            for (int g = 0; g < G_COUNT && it < 2; g++) {
                n_checks_t[it][g] = g_v.n_checks[g] - v0.n_checks[g];
                n_bad_t[it][g]    = g_v.n_bad[g] - v0.n_bad[g];
            }
        }
        for (size_t it = 0; it < temps.size() && it < 2; it++) {
            printf("PMIN %s:", tname(temps[it]).c_str());
            for (grp_t g : { G_CTL_INPROC, G_SPLIT, G_DPROP, G_DSTATE, G_SPEC_ROW }) {
                printf(" %s %d checks, %d not as expected;", GRP_NAME[g], n_checks_t[it][g], n_bad_t[it][g]);
            }
            printf("\n");
        }
        if (g_pm_invalid > 0) {
            n_harness_err++; // the locked exits did not happen: nothing after it was judged
        }
        const int rc = finish(judged);
        llama_backend_free();
        return rc;
    }

    // the arms: per temperature of B, ref (and ref2), then per variant the arms in the order of --arms
    std::map<std::string, rowset> runs;
    for (float t : temps) {
        const std::string T = tname(t);
        printf("CASE B at %d next to A, C, D at %d, B at T %.1f\n", depth, depth_other, t);
        run_t ref;
        if (!run_arm(T + "/ref (B alone, others idle)", M_REF, nullptr, t, ref)) {
            return finish(judged);
        }
        runs[T + "/ref"] = ref.rows;
        if (ref_only) {
            continue;
        }
        run_t ref2;
        if (!run_arm(T + "/ref2", M_REF, nullptr, t, ref2)) {
            return finish(judged);
        }
        runs[T + "/ref2"] = ref2.rows;
        run_t refnx;
        if (!run_arm(T + "/refnx (B alone, no state read before the next proposal)", M_REF, nullptr, t, refnx, false)) {
            return finish(judged);
        }
        runs[T + "/refnx"] = refnx.rows;
        for (const vdef * v : vsel) {
            for (const auto & arm : arms) {
                if (expect_diff && arm == "cob2") {
                    continue;
                }
                run_t r;
                if (!run_arm(T + "/" + v->id + "/" + arm + " (" + v->name + ")", arm == "sep" ? M_SEP : M_COB, v, t, r)) {
                    return finish(judged);
                }
                runs[T + "/" + v->id + "/" + arm] = r.rows;
            }
        }
    }
    if (!dump.empty() && !dump_write(dump, config, runs)) {
        harness_error("could not write " + dump);
    }
    if (ref_only) {
        // a fresh process: its route lines bound here (the parent reads its ROUTES process line)
        bind_routes();
        const int rv = g_route.arm == ROUTE_NONE ? 0 : g_route.self;
        const int v  = rv == 1 ? 1 : n_harness_err > 0 || rv == 2 ? 2 : 0;
        printf("RESULT %s%s\n", v == 0 ? "PASS" : v == 1 ? "FAIL" : "INVALID", g_result_tag);
        llama_backend_free();
        return v;
    }

    // the fresh pair
    std::map<std::string, rowset> fr[2];
    if (fresh_pair) {
        for (int i = 0; i < 2; i++) {
            std::string c;
            if (!dump_read(fresh[i], c, fr[i]) || c != config) {
                harness_error("the dump of fresh process " + std::to_string(i + 1) + " does not read or has another configuration");
                return finish(judged);
            }
        }
    }

    printf("\nCHECKS (B's records, key by key; groups and expected results from the MATRIX line)\n");
    for (float t : temps) {
        const std::string T = tname(t);
        check(G_CTL_INPROC, T + " ref vs ref2", true, runs[T + "/ref"], runs[T + "/ref2"]);
        {
            // the state read at the end of the script does not change the next proposal (or anything before it)
            rowset a;
            for (const auto & [k, v] : runs[T + "/ref"]) {
                if (k.rfind("B/end/", 0) != 0) {
                    a[k] = v;
                }
            }
            check(G_CTL_NX, T + " ref vs refnx", true, a, runs[T + "/refnx"]);
        }
        if (fresh_pair) {
            check(G_CTL_FRESH, T + " fresh 1 vs fresh 2", true, fr[0][T + "/ref"], fr[1][T + "/ref"]);
            check(G_CTL_PROC, T + " ref vs fresh 1", true, runs[T + "/ref"], fr[0][T + "/ref"]);
        }
        const rowset & alone = fresh_pair ? fr[0][T + "/ref"] : runs[T + "/ref"];
        for (const vdef * v : vsel) {
            const std::string k = T + "/" + v->id;
            const rowset & cob = runs[k + "/cob"];
            const rowset & sep = runs[k + "/sep"];
            check(G_SPLIT, k + " cob vs sep", !expect_diff, select(cob, { G_SPLIT }), select(sep, { G_SPLIT }));
            if (judged[G_DSTATE]) {
                check(G_DSTATE, k + " cob vs sep", true, select(cob, { G_DSTATE }), select(sep, { G_DSTATE }));
            }
            if (judged[G_DPROP]) {
                check(G_DPROP, k + " cob vs sep", true, select(cob, { G_DPROP }), select(sep, { G_DPROP }));
            }
            if (judged[G_ALONE]) {
                check(G_ALONE, k + " cob vs B alone", true, cob, alone);
            }
            if (runs.count(k + "/cob2")) {
                check(G_CTL_INPROC, k + " cob vs cob2 (replay)", true, cob, runs[k + "/cob2"]);
            }
        }
    }

    bind_routes();
    const int rc = finish(judged);
    llama_backend_free();
    return rc;
}
