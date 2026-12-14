// The verdict of one check of a device fixture (hip-wmma-facts), with three outcomes:
//   PASS    only when values were compared and none differs;
//   FAIL    when a compared value differs - also when other operands of the same check are missing: the FAIL stays, and a separate
//           NOTE line lists what was not compared;
//   INVALID when an operand is missing (a call that was not taken, a buffer that was not allocated) and no compared value differs, or
//           when nothing was compared. A missing operand never makes a PASS and never a FAIL by itself.
// The device premise of a gfx1103 fixture (fixture_device_premise): the selected device, read by a property query, is gfx1103 with
// wave size 32; else the run is INVALID (never PASS or FAIL). On a verified device a refusal of supported inputs is a launch-contract
// FAIL of its own check, not a difference of compared values.
// Header only, no ggml and no device: test-hip-fixture-verdict checks the lines it gives on the host.
#pragma once

#include <string>
#include <vector>

enum fixture_outcome { FIXTURE_PASS = 0, FIXTURE_FAIL = 1, FIXTURE_INVALID = 2 };

struct fixture_verdict {
    fixture_outcome outcome = FIXTURE_INVALID;
    std::vector<std::string> lines; // the output lines, in order: "PASS what", "FAIL what: detail" (+ "NOTE what: ..."), "INVALID what: ..."
};

// a check over compared values: n_cmp compared, n_diff of them differ, missing = the operands that were not there (each with its reason)
static inline fixture_verdict fixture_compare(const std::string & what, size_t n_cmp, size_t n_diff, const std::vector<std::string> & missing,
        const std::string & detail) {
    fixture_verdict v;
    std::string miss;
    for (size_t i = 0; i < missing.size(); ++i) {
        miss += (i ? "; " : "") + missing[i];
    }
    if (n_diff > 0) {
        v.outcome = FIXTURE_FAIL;
        v.lines.push_back("FAIL " + what + (detail.empty() ? "" : ": " + detail));
        if (!missing.empty()) {
            v.lines.push_back("NOTE " + what + ": also not compared: " + miss);
        }
    } else if (!missing.empty()) {
        v.lines.push_back("INVALID " + what + ": not compared: " + miss);
    } else if (n_cmp == 0) {
        v.lines.push_back("INVALID " + what + ": nothing was compared");
    } else {
        v.outcome = FIXTURE_PASS;
        v.lines.push_back("PASS " + what);
    }
    return v;
}

// a check whose operands are all there: ok or not
static inline fixture_verdict fixture_flag(const std::string & what, bool ok, const std::string & detail) {
    fixture_verdict v;
    v.outcome = ok ? FIXTURE_PASS : FIXTURE_FAIL;
    v.lines.push_back(ok ? "PASS " + what : "FAIL " + what + (detail.empty() ? "" : ": " + detail));
    return v;
}

// a check that could not look at its data
static inline fixture_verdict fixture_missing(const std::string & what, const std::string & why) {
    fixture_verdict v;
    v.lines.push_back("INVALID " + what + ": " + why);
    return v;
}

// the device premise: why_not = the property query failed (nullptr: arch and warp_size are its answer). ok only for exactly "gfx1103"
// and 32; the line is "DEVICE gfx1103 wave 32 (<how>)" when ok, else "INVALID: device premise: ..." (the fixture stops there).
// arch is the part of the device's gcnArchName before its first ':', compared whole ("gfx11030" is not "gfx1103"). The target-ID
// features after the ':' (such as sramecc or xnack) are not checked: they select a code-object variant and how page faults are
// handled, not the instruction set or the wave size that these fixtures depend on (the WMMA lane layout, the wave32 lane helpers).
// A code object built for other feature settings does not load on the device, so its launch fails; it cannot give other values.
struct fixture_premise {
    bool ok = false;
    std::string line;
};

static inline fixture_premise fixture_device_premise(const char * why_not, const std::string & arch, int warp_size, const std::string & how) {
    fixture_premise p;
    if (why_not != nullptr) {
        p.line = std::string("INVALID: device premise: the property query failed: ") + why_not;
    } else if (arch != "gfx1103" || warp_size != 32) {
        p.line = "INVALID: device premise: the device is " + arch + " with wave size " + std::to_string(warp_size) +
            ", not gfx1103 with wave size 32";
    } else {
        p.ok = true;
        p.line = "DEVICE gfx1103 wave 32 (" + how + ")";
    }
    return p;
}
