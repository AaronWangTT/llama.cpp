// The class of a qwen4exp ubatch (llama_qsa_tok_miss of llama-memory-hybrid-idx.h), on the CPU: class F (0) only when no reason holds;
// each reason alone gives exactly its bit (also at the edges of its condition), several reasons give every bit, and the shape probe is
// asked only when no other reason holds. A context that has not computed its configuration reasons (llama_cparams::qwen4_cfg_u
// UINT32_MAX, the default) is class U. The U25 switch (llama_qwen4_u25_of): qwen4.qsa_tok / qwen4.qsa_tok_body off and the mode force
// act only with the test flag, else they are ignored and named for the warning; its effective state for the witness line
// (llama_qwen4_u25_state: acts / ignored / idle) is apart from the test flag.
// Prints PASS / FAIL per check and the totals; rc 1 on a failed check.
#include "llama-cparams.h"
#include "llama-memory-hybrid-idx.h"

#include <cstdio>
#include <string>
#include <vector>

static int n_fail = 0;
static int n_pass = 0;

static void check(bool ok, const std::string & what, const std::string & detail = "") {
    printf("%s %s%s%s\n", ok ? "PASS" : "FAIL", what.c_str(), detail.empty() ? "" : ": ", detail.c_str());
    (ok ? n_pass : n_fail)++;
}

int main() {
    struct facts {
        uint32_t  cfg_u    = 0;
        bool      tok_on   = true;
        bool      body_on  = true;
        bool      kv_f16   = false;
        uint32_t  n_tokens = 7;
        llama_pos pos_max  = 9000;
        bool      one_owner = true;
        bool      shape_ok  = true;
    };
    const uint32_t CFG = LLAMA_QSA_TOK_MISS_CONFIG, OFF = LLAMA_QSA_TOK_MISS_OFF, BODY = LLAMA_QSA_TOK_MISS_BODY_OFF,
                   F16 = LLAMA_QSA_TOK_MISS_F16_RUNS, MULTI = LLAMA_QSA_TOK_MISS_MULTI, SHAPE = LLAMA_QSA_TOK_MISS_SHAPE;
    struct ccase {
        const char * name;
        void (*edit)(facts &);
        uint32_t     want;
    };
    const std::vector<ccase> cases = {
        { "none-F",                 [](facts &) {},                                                        0 },
        { "none-F-T1",              [](facts & f) { f.n_tokens = 1; f.pos_max = 0; },                       0 },
        { "none-F-T1024-body",      [](facts & f) { f.n_tokens = 1024; },                                   0 },
        { "cfg-one-reason",         [](facts & f) { f.cfg_u = 1; },                                         CFG },
        { "cfg-not-computed",       [](facts & f) { f.cfg_u = UINT32_MAX; },                                CFG },
        { "cfg-default-cparams",    [](facts & f) { llama_cparams c{}; f.cfg_u = c.qwen4_cfg_u; },          CFG },
        { "off",                    [](facts & f) { f.tok_on = false; },                                    OFF },
        { "body-off-T17-pos4102",   [](facts & f) { f.body_on = false; f.n_tokens = 17; f.pos_max = 4102; }, BODY },
        { "body-off-T16-pos9000",   [](facts & f) { f.body_on = false; f.n_tokens = 16; },                  0 },
        { "body-off-T17-pos4101",   [](facts & f) { f.body_on = false; f.n_tokens = 17; f.pos_max = 4101; }, 0 },
        { "body-on-T1024",          [](facts & f) { f.n_tokens = 1024; f.pos_max = 9000; },                 0 },
        { "f16-T17",                [](facts & f) { f.kv_f16 = true; f.n_tokens = 17; },                    F16 },
        { "f16-T16",                [](facts & f) { f.kv_f16 = true; f.n_tokens = 16; },                    0 },
        { "f16-T1",                 [](facts & f) { f.kv_f16 = true; f.n_tokens = 1; },                     0 },
        { "multi",                  [](facts & f) { f.one_owner = false; },                                 MULTI },
        { "shape",                  [](facts & f) { f.shape_ok = false; },                                  SHAPE },
        { "cfg-shape-no-probe",     [](facts & f) { f.cfg_u = 1; f.shape_ok = false; },                     CFG },
        { "multi-shape-no-probe",   [](facts & f) { f.one_owner = false; f.shape_ok = false; },             MULTI },
        { "cfg-off-multi",          [](facts & f) { f.cfg_u = 1; f.tok_on = false; f.one_owner = false; },  CFG | OFF | MULTI },
        { "body-and-f16",           [](facts & f) { f.body_on = false; f.kv_f16 = true; f.n_tokens = 64; }, BODY | F16 },
        { "every-reason",           [](facts & f) { f.cfg_u = 3; f.tok_on = false; f.body_on = false; f.kv_f16 = true;
                                                    f.n_tokens = 64; f.one_owner = false; f.shape_ok = false; },
                                                                                                           CFG | OFF | BODY | F16 | MULTI },
    };
    for (const auto & c : cases) {
        facts f;
        c.edit(f);
        const uint32_t got = llama_qsa_tok_miss(f.cfg_u, f.tok_on, f.body_on, f.kv_f16, f.n_tokens, f.pos_max, f.one_owner, f.shape_ok);
        check(got == c.want, std::string("class ") + c.name, "got " + std::to_string(got) + ", want " + std::to_string(c.want));
    }
    // the bits are distinct and every reason has one
    const uint32_t bits[] = { CFG, OFF, BODY, F16, MULTI, SHAPE };
    uint32_t seen = 0;
    bool distinct = true;
    for (const uint32_t b : bits) {
        distinct = distinct && b != 0 && (b & (b - 1)) == 0 && (seen & b) == 0;
        seen |= b;
    }
    check(distinct, "class bits distinct");

    // the U25 switch: {test flag, qwen4.qsa_tok on, qwen4.qsa_tok_body on, LLAMA_TEST_KPOOL_FORCE} -> the states that act, ignored or not
    struct ucase {
        const char * name;
        bool         flag;
        bool         tok_on;
        bool         body_on;
        const char * force;
        bool         tok_off;
        bool         body_off;
        bool         scored;
        bool         ignored;
        const char * state;
    };
    const std::vector<ucase> ucases = {
        { "u25-none",              false, true,  true,  nullptr,   false, false, false, false, "idle"    },
        { "u25-flag-only",         true,  true,  true,  nullptr,   false, false, false, false, "idle"    },
        { "u25-tok-noflag",        false, false, false, nullptr,   false, false, false, true,  "ignored" },
        { "u25-tok-flag",          true,  false, false, nullptr,   true,  true,  false, false, "acts"    },
        { "u25-body-noflag",       false, true,  false, nullptr,   false, false, false, true,  "ignored" },
        { "u25-body-flag",         true,  true,  false, nullptr,   false, true,  false, false, "body"    },
        { "u25-force-noflag",      false, true,  true,  "scored",  false, false, false, true,  "idle"    },
        { "u25-force-flag",        true,  true,  true,  "scored",  false, false, true,  false, "idle"    },
        { "u25-force-other-flag",  true,  true,  true,  "rows",    false, false, false, true,  "idle"    },
        { "u25-force-empty-flag",  true,  true,  true,  "",        false, false, false, false, "idle"    },
    };
    for (const auto & u : ucases) {
        const llama_qwen4_u25 r = llama_qwen4_u25_of(u.flag, u.tok_on, u.body_on, u.force);
        const bool ok = r.qsa_tok_off == u.tok_off && r.qsa_tok_body_off == u.body_off && r.force_scored == u.scored &&
            r.ignored.empty() == !u.ignored;
        check(ok, std::string("switch ") + u.name, "off " + std::to_string(r.qsa_tok_off) + " body_off " + std::to_string(r.qsa_tok_body_off) +
            " scored " + std::to_string(r.force_scored) + " ignored '" + r.ignored + "'");
        // the effective state is not the test flag: with the flag the switch may be idle, without it an entry off is ignored
        check(std::string(llama_qwen4_u25_state(r)) == u.state, std::string("state ") + u.name, llama_qwen4_u25_state(r));
    }

    // the class field of the witness: qwen4.qsa_tok_body off alone keeps F (only a ubatch with a prompt body is U), qwen4.qsa_tok off,
    // a configuration reason or the scheduler-only arm make it U
    {
        const auto body = llama_qwen4_u25_of(true, true, false, nullptr), tok = llama_qwen4_u25_of(true, false, true, nullptr),
                   idle = llama_qwen4_u25_of(true, true, true, nullptr), ign = llama_qwen4_u25_of(false, true, false, nullptr);
        const std::string got = std::string(llama_qwen4_witness_class(0, body, false)) + llama_qwen4_witness_class(0, tok, false) +
            llama_qwen4_witness_class(0, idle, false) + llama_qwen4_witness_class(0, idle, true) + llama_qwen4_witness_class(5, idle, false) +
            llama_qwen4_witness_class(0, ign, false);
        check(got == "FUFUUF", "witness-class", got);
    }

    printf("test-qwen4-qsa-tok-class: %d checks, %d failed\n", n_pass + n_fail, n_fail);
    return n_fail == 0 ? 0 : 1;
}
