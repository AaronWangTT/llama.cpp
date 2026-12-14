// Host test of hip-fixture-verdict.h, the three outcomes of a device fixture check (hip-wmma-facts): every case gives exactly its
// outcome and its lines. No device, no ggml call.
#include "hip-fixture-verdict.h"

#include <cstdio>
#include <string>
#include <vector>

static int g_bad = 0;
static int g_n = 0;

static void expect(const char * name, const fixture_verdict & v, fixture_outcome outcome, const std::vector<std::string> & lines) {
    ++g_n;
    const bool ok = v.outcome == outcome && v.lines == lines;
    if (!ok) {
        ++g_bad;
    }
    std::printf("%s %s: outcome %d, %zu lines\n", ok ? "PASS" : "FAIL", name, (int) v.outcome, v.lines.size());
    if (!ok) {
        for (const std::string & l : v.lines) {
            std::printf("    got: %s\n", l.c_str());
        }
        for (const std::string & l : lines) {
            std::printf("    want: %s\n", l.c_str());
        }
    }
}

int main() {
    expect("compared, no difference", fixture_compare("x", 10, 0, {}, "0 of 10 values differ"), FIXTURE_PASS, { "PASS x" });
    expect("compared, a difference", fixture_compare("x", 10, 2, {}, "2 of 10 values differ"), FIXTURE_FAIL,
           { "FAIL x: 2 of 10 values differ" });
    expect("missing only", fixture_compare("x", 0, 0, { "call 2 refused: r" }, ""), FIXTURE_INVALID,
           { "INVALID x: not compared: call 2 refused: r" });
    expect("a difference and a missing operand", fixture_compare("x", 10, 1, { "move 2 not allocated: a" }, "move 1: 1 values differ"),
           FIXTURE_FAIL, { "FAIL x: move 1: 1 values differ", "NOTE x: also not compared: move 2 not allocated: a" });
    expect("nothing compared", fixture_compare("x", 0, 0, {}, ""), FIXTURE_INVALID, { "INVALID x: nothing was compared" });
    expect("compared without a difference, one operand missing", fixture_compare("x", 10, 0, { "m1", "m2" }, "d"), FIXTURE_INVALID,
           { "INVALID x: not compared: m1; m2" });
    expect("flag true", fixture_flag("y", true, "d"), FIXTURE_PASS, { "PASS y" });
    expect("flag false", fixture_flag("y", false, "d"), FIXTURE_FAIL, { "FAIL y: d" });
    expect("flag false without detail", fixture_flag("y", false, ""), FIXTURE_FAIL, { "FAIL y" });
    expect("missing", fixture_missing("z", "not allocated"), FIXTURE_INVALID, { "INVALID z: not allocated" });
    const auto premise = [](const char * name, const fixture_premise & p, bool ok, const std::string & line) {
        ++g_n;
        const bool good = p.ok == ok && p.line == line;
        g_bad += !good;
        std::printf("%s %s: ok %d\n", good ? "PASS" : "FAIL", name, (int) p.ok);
        if (!good) {
            std::printf("    got: %s\n    want: %s\n", p.line.c_str(), line.c_str());
        }
    };
    premise("premise gfx1103 wave 32", fixture_device_premise(nullptr, "gfx1103", 32, "q"), true, "DEVICE gfx1103 wave 32 (q)");
    premise("premise another arch", fixture_device_premise(nullptr, "gfx1100", 32, "q"), false,
            "INVALID: device premise: the device is gfx1100 with wave size 32, not gfx1103 with wave size 32");
    premise("premise a longer arch name", fixture_device_premise(nullptr, "gfx11030", 32, "q"), false,
            "INVALID: device premise: the device is gfx11030 with wave size 32, not gfx1103 with wave size 32");
    premise("premise wave 64", fixture_device_premise(nullptr, "gfx1103", 64, "q"), false,
            "INVALID: device premise: the device is gfx1103 with wave size 64, not gfx1103 with wave size 32");
    premise("premise query failed", fixture_device_premise("no device", "", 0, "q"), false,
            "INVALID: device premise: the property query failed: no device");
    std::printf("test-hip-fixture-verdict: %s (%d cases, %d not as expected)\n", g_bad == 0 ? "OK" : "FAIL", g_n, g_bad);
    return g_bad == 0 ? 0 : 1;
}
