// qwen4-iso-judge: the verdict of a fail-before arm of qwen4-iso (a run that must FAIL in exactly the locked way):
//   qwen4-iso-judge --expect FILE -- <qwen4-iso command line>   runs the driver (its output passes through), then judges it
//   qwen4-iso-judge --expect FILE --out FILE --rc N             judges a saved output and its exit code
//   qwen4-iso-judge --self-test                                 the verdicts on built outputs (no driver, no model)
// The expectation FILE (locked from a recorded calibration of the arm on the real code; "#" lines are comments):
//   diff <check name>       one line per counted check that must differ (the exact set; at least one)
// Accepted (exit 0) only if: the driver's exit code is 1 and its QWEN4_ISO RESULT line says rc=1; the pinned "RESULT FAIL" line is
// there; every ctl check (ref~ref2) is EQUAL; "GATE RESULT OK" (the arm's own state, e.g. split-off with mixed ubatches, is bound) and
// "MIXED-CHECK RESULT OK"; and the set of counted DIFF checks equals the locked set. A run off its state (another exit code, a missing
// line, a control that differs, an unbound gate) is INVALID (exit 2); a valid run whose DIFF set is another one is FAIL (exit 1). An
// expectation without a diff line is refused (exit 2): a calibration without a difference is no fail-before arm.
#include <sys/wait.h>
#include <unistd.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <set>
#include <sstream>
#include <string>
#include <vector>

enum { J_OK = 0, J_FAIL = 1, J_INVALID = 2 };

struct judged {
    int         verdict = J_INVALID;
    std::string why;
};

static std::vector<std::string> split_tab(const std::string & l) {
    std::vector<std::string> res;
    std::stringstream ss(l);
    std::string x;
    while (std::getline(ss, x, '\t')) {
        res.push_back(x);
    }
    return res;
}

static judged judge(const std::vector<std::string> & out, int rc, const std::set<std::string> & want_diff) {
    judged j;
    if (want_diff.empty()) {
        j.why = "the expectation has no diff line: not a fail-before arm";
        return j;
    }
    int  iso_rc = -1;
    bool result_fail = false, gate_ok = false, mixed_ok = false;
    std::set<std::string> diff, ctl_bad;
    int n_ctl = 0;
    for (const auto & l : out) {
        if (l.rfind("QWEN4_ISO RESULT rc=", 0) == 0) {
            iso_rc = atoi(l.c_str() + 20);
        } else if (l == "RESULT FAIL") {
            result_fail = true;
        } else if (l.rfind("GATE RESULT ", 0) == 0) {
            gate_ok = l.rfind("GATE RESULT OK", 0) == 0;
        } else if (l.rfind("MIXED-CHECK RESULT ", 0) == 0) {
            mixed_ok = l.rfind("MIXED-CHECK RESULT OK", 0) == 0;
        } else if (l.rfind("CHKTSV\t", 0) == 0) {
            const auto f = split_tab(l);
            if (f.size() != 5 || f[1] != "CHECK") {
                continue; // INFO lines and the witness / sanity forms are not counted checks
            }
            if (f[3] == "ctl") {
                n_ctl++;
                if (f[4] != "EQUAL") {
                    ctl_bad.insert(f[2]);
                }
            } else if (f[3] != "witness" && f[3] != "sanity" && f[4] == "DIFF") {
                diff.insert(f[2]);
            }
        }
    }
    std::string bad;
    if (rc != 1)            bad += " exit code " + std::to_string(rc) + " (expected 1);";
    if (iso_rc != rc)       bad += " QWEN4_ISO RESULT rc=" + std::to_string(iso_rc) + " (expected the exit code);";
    if (!result_fail)       bad += " no RESULT FAIL line;";
    if (n_ctl == 0)         bad += " no ctl check;";
    if (!ctl_bad.empty())   bad += " " + std::to_string(ctl_bad.size()) + " ctl checks differ;";
    if (!gate_ok)           bad += " GATE RESULT not OK;";
    if (!mixed_ok)          bad += " MIXED-CHECK RESULT not OK;";
    if (!bad.empty()) {
        j.why = "INVALID:" + bad;
        return j;
    }
    if (diff != want_diff) {
        std::string d;
        for (const auto & n : diff)      if (!want_diff.count(n)) d += " +" + n;
        for (const auto & n : want_diff) if (!diff.count(n))      d += " -" + n;
        j.verdict = J_FAIL;
        j.why = "FAIL: the DIFF set is not the locked one:" + d;
        return j;
    }
    j.verdict = J_OK;
    j.why = "OK: exit 1 with the " + std::to_string(diff.size()) + " locked differences, " + std::to_string(n_ctl) + " controls equal, gate and MIXED bound";
    return j;
}

static bool read_expect(const char * path, std::set<std::string> & want) {
    std::ifstream f(path);
    if (!f) {
        return false;
    }
    std::string l;
    while (std::getline(f, l)) {
        if (l.empty() || l[0] == '#') {
            continue;
        }
        if (l.rfind("diff ", 0) != 0) {
            fprintf(stderr, "expectation %s: unknown line: %s\n", path, l.c_str());
            return false;
        }
        want.insert(l.substr(5));
    }
    return true;
}

static int self_test() {
    int n = 0, bad = 0;
    const auto base = [](const std::string & diff_name) {
        std::vector<std::string> o = {
            "CHKTSV\tCHECK\tspec.k3.T0.6 ref~ref2 r0\tctl\tEQUAL",
            "CHKTSV\tCHECK\tspec.k3.T0.6 together r0\tspec\tEQUAL",
            "CHKTSV\tINFO\tspec.k3.T0.6 attr-x r0\tx-attr\tDIFF",
            "CHKTSV\tCHECK\tspec.k3.T0.6.together draft attention\twitness\tOK",
            "RESULT FAIL", "GATE RESULT OK (arm split-off, roles target, mtp)", "MIXED-CHECK RESULT OK (0 off)", "QWEN4_ISO RESULT rc=1 (...)",
        };
        if (!diff_name.empty()) {
            o.push_back("CHKTSV\tCHECK\t" + diff_name + "\tspec\tDIFF");
        }
        return o;
    };
    const std::set<std::string> want = { "spec.k3.T0.6 together r1" };
    const auto expect = [&](const char * name, const std::vector<std::string> & o, int rc, const std::set<std::string> & w, int v) {
        const judged j = judge(o, rc, w);
        n++;
        if (j.verdict != v) {
            bad++;
            printf("FAIL %s: %d (%s), expected %d\n", name, j.verdict, j.why.c_str(), v);
        }
    };
    expect("the locked difference", base("spec.k3.T0.6 together r1"), 1, want, J_OK);
    expect("another difference", base("spec.k3.T0.6 together r2"), 1, want, J_FAIL);
    expect("no difference", base(""), 1, want, J_FAIL);
    auto o = base("spec.k3.T0.6 together r1");
    o[0] = "CHKTSV\tCHECK\tspec.k3.T0.6 ref~ref2 r0\tctl\tDIFF";
    expect("a control differs", o, 1, want, J_INVALID);
    o = base("spec.k3.T0.6 together r1");
    o[5] = "GATE RESULT INVALID (arm split-off)";
    expect("the gate not bound", o, 1, want, J_INVALID);
    o = base("spec.k3.T0.6 together r1");
    o[6] = "MIXED-CHECK RESULT INVALID (1 off)";
    expect("an input not mixed", o, 1, want, J_INVALID);
    expect("driver error", base("spec.k3.T0.6 together r1"), 2, want, J_INVALID);
    o = base("spec.k3.T0.6 together r1");
    o.erase(o.begin() + 4);
    expect("no RESULT FAIL", o, 1, want, J_INVALID);
    expect("an empty expectation", base(""), 1, {}, J_INVALID);
    printf("qwen4-iso-judge self-test: %d checks, %d failed\n", n, bad);
    return bad == 0 ? 0 : 1;
}

int main(int argc, char ** argv) {
    if (argc == 2 && strcmp(argv[1], "--self-test") == 0) {
        return self_test();
    }
    const char * expect = nullptr, * out_path = nullptr;
    int rc = -1, i = 1;
    char ** cmd = nullptr;
    for (; i < argc; i++) {
        if (strcmp(argv[i], "--expect") == 0 && i + 1 < argc) {
            expect = argv[++i];
        } else if (strcmp(argv[i], "--out") == 0 && i + 1 < argc) {
            out_path = argv[++i];
        } else if (strcmp(argv[i], "--rc") == 0 && i + 1 < argc) {
            rc = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--") == 0 && i + 1 < argc) {
            cmd = argv + i + 1;
            break;
        } else {
            fprintf(stderr, "usage: qwen4-iso-judge --expect FILE (-- CMD... | --out FILE --rc N) | --self-test\n");
            return 2;
        }
    }
    std::set<std::string> want;
    if (expect == nullptr || !read_expect(expect, want) || (cmd == nullptr) == (out_path == nullptr)) {
        fprintf(stderr, "qwen4-iso-judge: an expectation file and either a command or a saved output with --rc are needed\n");
        return 2;
    }
    std::vector<std::string> out;
    if (cmd != nullptr) {
        int fd[2];
        if (pipe(fd) != 0) {
            return 2;
        }
        const pid_t pid = fork();
        if (pid == 0) {
            dup2(fd[1], STDOUT_FILENO);
            close(fd[0]);
            close(fd[1]);
            execvp(cmd[0], cmd);
            _exit(127);
        }
        close(fd[1]);
        FILE * f = fdopen(fd[0], "r");
        char buf[65536];
        std::string part;
        while (f && fgets(buf, sizeof(buf), f)) {
            fputs(buf, stdout);
            part += buf;
            if (!part.empty() && part.back() == '\n') {
                part.pop_back();
                out.push_back(part);
                part.clear();
            }
        }
        if (f) {
            fclose(f);
        }
        int st = 0;
        waitpid(pid, &st, 0);
        rc = WIFEXITED(st) ? WEXITSTATUS(st) : 128 + (WIFSIGNALED(st) ? WTERMSIG(st) : 0);
    } else {
        std::ifstream f(out_path);
        std::string l;
        while (std::getline(f, l)) {
            out.push_back(l);
        }
    }
    const judged j = judge(out, rc, want);
    printf("QWEN4_ISO_JUDGE %s (expect %s, %zu locked differences)\n", j.why.c_str(), expect, want.size());
    return j.verdict;
}
