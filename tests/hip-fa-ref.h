#pragma once

// The stock reference of the gfx1103 FLASH_ATTN_EXT fixtures (hip-fa-masked-v, hip-fasparse-dec, q35moe-hip-fa8q8, q35moe-hip-pfkeep,
// q35moe-hip-pfslice, q35moe-hip-pfplanar, qwen35-hip-pfqpre): a process with every kperf entry that the FLASH_ATTN_EXT code reads off by
// name (FA_REF_OFF), not GGML_KPERF_OFF=all, which also turns off the hip family. The other entries stay on, but an entry that needs one of
// the list goes off with it (ggml-kperf.h): this is the stock FA op, not a run with all entries off. Before it loads a backend the reference
// process checks that each entry of FA_ENTRIES (the same entries by id, not read from FA_REF_OFF) is off; an entry still on makes the setup invalid.
// Exit codes of the fixtures: 0 all checks passed, 1 a check failed, 2 no check failed but the setup is invalid (a bad argument, a reference
// process or a run that cannot be started or waited for, a result that cannot be written or read, or the reference process stopped in this
// check). A failed check wins over an invalid setup.

#include "ggml-kperf.h"

#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <spawn.h>
#include <string>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

extern char ** environ;

// the entries that the FLASH_ATTN_EXT code reads (fattn.cu, fattn-common.cuh, fattn-mma-f16.cuh, the q35moe / qwen35 FA kernels)
#define FA_REF_OFF "hip.fa_rows_f16,hip.sparse_wmma,hip.fasparse_dec,qwen35moe.pfattn,qwen35moe.pfvalu,qwen35moe.fa8q8,qwen35moe.pfqpre," \
    "qwen35moe.pfkeep,qwen35moe.pfslice,qwen35moe.pfplanar,qwen35moe.pfoffset,qwen35moe.fagqa,qwen35moe.fagqa4,qwen35moe.fagqa4_burst," \
    "qwen35moe.fa4valu,qwen35moe.fa4pipe,qwen35.pfattn,qwen35.pfvalu,qwen35.pfqpre,qwen35.pfslice,qwen35.pfplan,qwen35.fagqa,qwen35.fagqa4"

// the FA entries by id (an inventory of its own, not parsed from FA_REF_OFF): the reference process checks that each one is off
static const ggml_kperf FA_ENTRIES[] = {
    GGML_KPERF_HIP_FA_ROWS_F16, GGML_KPERF_HIP_SPARSE_WMMA, GGML_KPERF_HIP_FASPARSE_DEC,
    GGML_KPERF_QWEN35MOE_PFATTN, GGML_KPERF_QWEN35MOE_PFVALU, GGML_KPERF_QWEN35MOE_FA8Q8, GGML_KPERF_QWEN35MOE_PFQPRE, GGML_KPERF_QWEN35MOE_PFKEEP,
    GGML_KPERF_QWEN35MOE_PFSLICE, GGML_KPERF_QWEN35MOE_PFPLANAR, GGML_KPERF_QWEN35MOE_PFOFFSET, GGML_KPERF_QWEN35MOE_FAGQA,
    GGML_KPERF_QWEN35MOE_FAGQA4, GGML_KPERF_QWEN35MOE_FAGQA4_BURST, GGML_KPERF_QWEN35MOE_FA4VALU, GGML_KPERF_QWEN35MOE_FA4PIPE,
    GGML_KPERF_QWEN35_PFATTN, GGML_KPERF_QWEN35_PFVALU, GGML_KPERF_QWEN35_PFQPRE, GGML_KPERF_QWEN35_PFSLICE, GGML_KPERF_QWEN35_PFPLAN, GGML_KPERF_QWEN35_FAGQA, GGML_KPERF_QWEN35_FAGQA4,
};

// true if each FA entry is off for each model scope of scopes (ggml_kperf_on_for), or, with no scopes, in this process that sets no model
// scope (ggml_kperf_on, the query of the FA code then). Prints a line per entry that is on. Call it before any backend is loaded.
static bool fa_ref_preflight(const std::vector<std::string> & scopes) {
    const size_t n_entries = sizeof(FA_ENTRIES)/sizeof(FA_ENTRIES[0]);
    int n_on = 0;
    for (const ggml_kperf k : FA_ENTRIES) {
        if (scopes.empty()) {
            if (ggml_kperf_on(k)) {
                std::printf("INVALID preflight: %s is on in the reference run (the process sets no model scope)\n", ggml_kperf_name(k));
                n_on++;
            }
            continue;
        }
        for (const std::string & a : scopes) {
            if (ggml_kperf_on_for(k, a.c_str())) {
                std::printf("INVALID preflight: %s is on for the model scope %s in the reference run\n", ggml_kperf_name(k), a.c_str());
                n_on++;
                break;
            }
        }
    }
    if (n_on == 0) {
        if (scopes.empty()) {
            std::printf("preflight: the %zu FA entries are off (the process sets no model scope)\n", n_entries);
        } else {
            std::printf("preflight: the %zu FA entries are off for the %zu model scopes of the cases\n", n_entries, scopes.size());
        }
    }
    return n_on == 0;
}

// GGML_KPERF_OFF=FA_REF_OFF in this process and in the processes that it starts after this call (a fixture sets it before it starts
// its fa-ref run); the value is a literal of this file. False if setenv fails.
static bool fa_ref_set_off() {
    return setenv("GGML_KPERF_OFF", FA_REF_OFF, 1) == 0;
}

// the reference setting of this process: GGML_KPERF_OFF=FA_REF_OFF whatever it inherited, then fa_ref_preflight. The kperf settings are
// read once per process: call it after the other GGML_KPERF_* variables are set and before any other kperf query.
static bool fa_ref_setup(const std::vector<std::string> & scopes) {
    fa_ref_set_off();
    return fa_ref_preflight(scopes);
}

// the library directory argument is an absolute path (checked as text, it need not exist): an empty or option-like argument is refused
static bool fa_ref_dir_ok(const char * dir) {
    return dir[0] == '/';
}

// an invalid command line: prints the usage line, returns 2 (before any child or backend)
static int fa_ref_usage(const char * usage) {
    std::printf("INVALID setup: usage: %s\n", usage);
    return 2;
}

// waitpid that retries after a signal (the fixtures that fork their children)
[[maybe_unused]] static pid_t fa_ref_waitpid(const pid_t pid, int * status) {
    pid_t w;
    while ((w = waitpid(pid, status, 0)) < 0 && errno == EINTR) {
    }
    return w;
}

// a run of a fixture that forks its runs (hip-fa-masked-v, hip-fasparse-dec) exited 2: it printed why (the reference run stopped in its
// preflight, or a run could not write its results). Prints the line and returns the exit code, 1 if a check failed before (that stays a
// failure), else 2. preflight: the run has a preflight.
[[maybe_unused]] static int fa_ref_run_invalid(const char * run, const bool preflight, const int n_fail) {
    std::printf("INVALID setup: the run %s exited 2 (%s)%s\n", run,
        preflight ? "it stopped in its preflight or could not write its results" : "it could not write its results",
        n_fail ? " (after a failed check)" : "");
    return n_fail ? 1 : 2;
}

// a run of a fixture that forks its runs (hip-fa-masked-v, hip-fasparse-dec) that cannot be started (pipe, fork) or waited for (waitpid):
// prints the INVALID line with the error err of the call and returns the exit code, 1 if a check failed before (that stays a failure), else
// 2. A FAIL line that the run printed is not counted here: hip-fa-masked-v counts the FAIL verdicts that the run sent with its results first.
[[maybe_unused]] static int fa_ref_fork_error(const char * call, const char * run, const int err, const int n_fail) {
    std::printf("INVALID setup: %s for the run %s: %s%s\n", call, run, std::strerror(err), n_fail ? " (after a failed check)" : "");
    return n_fail ? 1 : 2;
}

// a new temporary file "<name>-XXXXXX" in TMPDIR (default /tmp), open: its descriptor, and its path in path; -1 after an INVALID line
[[maybe_unused]] static int fa_ref_mkstemp(const char * name, std::string & path) {
    const char * tmpdir = std::getenv("TMPDIR");
    const std::string dir = tmpdir != nullptr && tmpdir[0] != '\0' ? tmpdir : "/tmp";
    path = dir + "/" + name + "-XXXXXX";
    const int fd = mkstemp(path.data());
    if (fd < 0) {
        std::printf("INVALID setup: no temporary file in %s: %s\n", dir.c_str(), std::strerror(errno));
    }
    return fd;
}

// runs the fixture again (/proc/self/exe) with the arguments args, without a shell (each argument as it is) and with the environment of
// this process, and waits for it. Returns 0 if it exits 0; 1 (a FAIL line) if it exits 1 or with a code other than 0 and 2, or a signal
// stops it (a check failed, or the code under test crashed); 2 (an INVALID line) if it cannot be started or waited for, or exits 2 (it
// refused its arguments or stopped in its preflight). name: the name of the run in these lines.
[[maybe_unused]] static int fa_ref_spawn(const std::vector<std::string> & args, const char * name) {
    char exe[4096];
    const ssize_t n_exe = readlink("/proc/self/exe", exe, sizeof(exe) - 1);
    if (n_exe <= 0) {
        std::printf("INVALID setup: no path of the fixture for the reference run %s: %s\n", name, std::strerror(errno));
        return 2;
    }
    exe[n_exe] = '\0';
    std::vector<char *> argv = { exe };
    for (const std::string & a : args) {
        argv.push_back(const_cast<char *>(a.c_str()));
    }
    argv.push_back(nullptr);
    std::fflush(nullptr); // the lines printed before stay before the lines of the child
    pid_t pid = 0;
    const int err = posix_spawn(&pid, exe, nullptr, nullptr, argv.data(), environ);
    if (err != 0) {
        std::printf("INVALID setup: the reference run %s does not start: %s\n", name, std::strerror(err));
        return 2;
    }
    int status = 0;
    if (fa_ref_waitpid(pid, &status) != pid) {
        std::printf("INVALID setup: no exit status of the reference run %s: %s\n", name, std::strerror(errno));
        return 2;
    }
    if (WIFEXITED(status) && WEXITSTATUS(status) == 0) {
        return 0;
    }
    if (WIFEXITED(status) && WEXITSTATUS(status) == 2) {
        std::printf("INVALID setup: the reference run %s exited 2 (it refused its arguments or stopped in its preflight)\n", name);
        return 2;
    }
    if (WIFEXITED(status)) {
        std::fprintf(stderr, "FAIL: reference run %s (exit code %d)\n", name, WEXITSTATUS(status));
    } else {
        std::fprintf(stderr, "FAIL: reference run %s (signal %d)\n", name, WTERMSIG(status));
    }
    return 1;
}

// the reference run "ABS_LIBDIR --ref MODE FILE" of a fixture that runs itself (fa_ref_spawn), FILE a new temporary file of fa_ref_mkstemp.
// The removal of the file is tried on every path after it is made. Returns 0 with *f the file open for reading, else the result of
// fa_ref_spawn, or 2 (an INVALID line) if the file cannot be made, opened or removed (a removal that fails after a failed run keeps the 1).
// A reference run checks what its own run shows (its trace counts) before it exits 0, and the fixture stops at the first reference run that
// does not exit 0: so a 2 comes only after reference runs that passed, before any check of the fixture.
[[maybe_unused]] static int fa_ref_run(const char * fixture, const char * libdir, const char * mode, FILE ** f) {
    *f = nullptr;
    std::string path;
    const int fd = fa_ref_mkstemp(fixture, path);
    if (fd < 0) {
        return 2;
    }
    close(fd);
    int rc = fa_ref_spawn({ libdir, "--ref", mode, path }, mode);
    if (rc == 0) {
        *f = std::fopen(path.c_str(), "rb");
        if (*f == nullptr) {
            std::printf("INVALID setup: the file of the reference run %s: %s\n", mode, std::strerror(errno));
            rc = 2;
        }
    }
    // the open file keeps the data; a file that cannot be removed stays behind and is named
    if (std::remove(path.c_str()) != 0) {
        std::printf("INVALID setup: %s cannot be removed: %s\n", path.c_str(), std::strerror(errno));
        if (*f != nullptr) {
            std::fclose(*f);
            *f = nullptr;
        }
        return rc != 0 ? rc : 2;
    }
    return rc;
}
