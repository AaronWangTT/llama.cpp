// the log callback of llama-server (server_log_callback): at the default verbosity of the server an INFO line of libllama / ggml that
// starts with an evidence prefix (configuration witness, route / check counters) reaches the log, whole also when it comes in parts;
// every other INFO line keeps the TRACE verbosity and is not in the log; WARN lines are unchanged; below the INFO verbosity (-lv 2) an
// evidence line is not in the log either. The real INFO lines of libllama loading a model (vocab only) are the control: not in the log at
// the default verbosity, in it at -lv 4.
//
// test-server-log-evidence -m MODEL. The log goes to a file in TMPDIR; it is read up to a marker line (a WARN line through the same
// common log, whose worker writes in FIFO order). A file that cannot be read to its marker within 30 s ends the run INVALID (exit code
// 2, no count line); a check that failed before keeps the run a FAIL (exit code 1).
#include "common.h"
#include "llama.h"
#include "log.h"

#include "server-common.h"

#include "../ggml/src/ggml-impl.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

#include <unistd.h>

static int n_check = 0;
static int n_fail  = 0;

static void check(bool ok, const std::string & what) {
    printf("%s: %s\n", ok ? "OK  " : "FAIL", what.c_str());
    fflush(stdout);
    n_check++;
    if (!ok) {
        n_fail++;
    }
}

static std::string    g_path;
static std::streamoff g_off      = 0;
static int            g_n_marker = 0;

// the lines written to the log file since the last call, up to a marker line
static std::vector<std::string> log_lines() {
    const std::string marker = "test-server-log-evidence: marker " + std::to_string(getpid()) + "." + std::to_string(++g_n_marker);
    LOG_WRN("%s\n", marker.c_str());
    const char * why = "no marker line within 30 s";
    for (int i = 0; i < 300; ++i) {
        std::ifstream f(g_path, std::ios::binary);
        if (!f || !f.seekg(g_off)) {
            why = "the file cannot be opened at its last read offset";
            break;
        }
        std::vector<std::string> res;
        std::streamoff off = g_off;
        std::string line;
        while (std::getline(f, line)) {
            if (f.eof()) {
                break; // a line without its newline yet: read it again later
            }
            off += (std::streamoff) line.size() + 1;
            if (line.find(marker) != std::string::npos) {
                g_off = off;
                return res;
            }
            res.push_back(line);
        }
        if (f.bad()) {
            why = "a read of the file failed";
            break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    printf("INVALID: the log in %s cannot be read to the marker (%s)%s\n", g_path.c_str(), why,
            n_fail > 0 ? "; a check failed before, so the run is a FAIL" : "");
    fflush(stdout);
    std::exit(n_fail > 0 ? 1 : 2);
}

// the number of lines that contain text
static int count(const std::vector<std::string> & lines, const std::string & text) {
    int n = 0;
    for (const auto & l : lines) {
        n += l.find(text) != std::string::npos;
    }
    return n;
}

// the lines of the log written while libllama loads the vocabulary of the model at verbosity thold
static std::vector<std::string> load_vocab(const std::string & path, int thold) {
    common_log_set_verbosity_thold(thold);
    llama_model_params mp = llama_model_default_params();
    mp.vocab_only = true;
    llama_model * model = llama_model_load_from_file(path.c_str(), mp);
    if (model == nullptr) {
        printf("INVALID: the model %s cannot be loaded%s\n", path.c_str(), n_fail > 0 ? "; a check failed before, so the run is a FAIL" : "");
        fflush(stdout);
        std::exit(n_fail > 0 ? 1 : 2);
    }
    llama_model_free(model);
    auto lines = log_lines();
    common_log_set_verbosity_thold(LOG_LEVEL_INFO);
    return lines;
}

int main(int argc, char ** argv) {
    std::string model;
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::string(argv[i]) == "-m") {
            model = argv[i + 1];
        }
    }
    if (model.empty()) {
        printf("INVALID: no model (-m MODEL)\n");
        return 2;
    }

    const char * tmp = getenv("TMPDIR");
    g_path = std::string(tmp && tmp[0] ? tmp : "/tmp") + "/test-server-log-evidence-" + std::to_string(getpid()) + ".log";

    common_init();
    common_log_set_file(common_log_main(), g_path.c_str());
    common_log_set_verbosity_thold(LOG_LEVEL_INFO);
    llama_log_set(server_log_callback, nullptr);
    llama_backend_init();

    check(common_params().verbosity == LOG_LEVEL_INFO, "the default verbosity of the server is LOG_LEVEL_INFO (3), the one of this test");

    {
        ggml_log_callback cb_llama = nullptr;
        ggml_log_callback cb_ggml  = nullptr;
        void * ud = nullptr;
        llama_log_get(&cb_llama, &ud);
        ggml_log_get(&cb_ggml, &ud);
        check(cb_llama == server_log_callback && cb_ggml == server_log_callback,
                "llama_log_set(server_log_callback) is the callback of the INFO lines of libllama and of ggml");
    }

    const std::vector<std::string> want = { "LLAMA_CTX_WITNESS ", "QWEN4_QSA_TOK_", "QWEN4_QSA_STORE_ONLY", "QWEN4_QSA_SCORE_CHECKS" };
    std::vector<std::string> prefixes;
    for (const char * const * p = server_log_evidence_prefixes(); *p != nullptr; ++p) {
        prefixes.push_back(*p);
    }
    check(prefixes == want, "the evidence prefixes are the four line forms of the gate judges");

    log_lines(); // the lines before this point are not looked at

    for (size_t i = 0; i < prefixes.size(); ++i) {
        const std::string line = prefixes[i] + "test=" + std::to_string(i) + " value=7";
        GGML_LOG_INFO("%s\n", line.c_str());
        const auto lines = log_lines();
        check(count(lines, line) == 1 && lines.size() == 1, "an INFO line that starts with \"" + prefixes[i] + "\" is in the log at the default verbosity");
    }

    {
        GGML_LOG_INFO("llama_context: test line without an evidence prefix\n");
        const auto lines = log_lines();
        check(lines.empty(), "an INFO line without an evidence prefix is not in the log");
    }
    {
        GGML_LOG_INFO("x LLAMA_CTX_WITNESS test=inside\n");
        const auto lines = log_lines();
        check(lines.empty(), "an INFO line that has an evidence prefix inside, not at its start, is not in the log");
    }
    {
        GGML_LOG_INFO("QWEN4_QSA_SCORE_CHECKS test=parts");
        GGML_LOG_CONT(" part=2");
        GGML_LOG_CONT(" part=3\n");
        const auto lines = log_lines();
        check(count(lines, "QWEN4_QSA_SCORE_CHECKS test=parts part=2 part=3") == 1 && lines.size() == 1,
                "an evidence line in parts (INFO, CONT, CONT) is in the log whole");
    }
    {
        GGML_LOG_INFO("llama_context: test line without a prefix, part=1");
        GGML_LOG_CONT(" cont=2\n");
        const auto lines = log_lines();
        check(lines.empty(), "the CONT part of a line without an evidence prefix is not in the log");
    }
    {
        GGML_LOG_WARN("test-server-log-evidence: a WARN line without a prefix\n");
        const auto lines = log_lines();
        check(count(lines, "test-server-log-evidence: a WARN line without a prefix") == 1 && lines.size() == 1,
                "a WARN line without an evidence prefix is in the log as before");
    }
    {
        common_log_set_verbosity_thold(LOG_LEVEL_WARN);
        GGML_LOG_INFO("LLAMA_CTX_WITNESS test=lv2\n");
        const auto lines = log_lines();
        common_log_set_verbosity_thold(LOG_LEVEL_INFO);
        check(lines.empty(), "at -lv 2 (warnings) an evidence line is not in the log (the INFO verbosity of the server's own lines)");
    }

    {
        const std::string loader = "llama_model_loader: loaded meta data with";
        const auto lines3 = load_vocab(model, LOG_LEVEL_INFO);
        check(count(lines3, loader) == 0, "loading the vocabulary of the model at the default verbosity: no \"" + loader + "\" line of libllama in the log");
        const auto lines4 = load_vocab(model, LOG_LEVEL_TRACE);
        check(count(lines4, loader) == 1, "control: the same load at -lv 4 puts that INFO line of libllama in the log once");
    }

    llama_backend_free();
    common_log_set_file(common_log_main(), nullptr);
    if (n_fail == 0) {
        unlink(g_path.c_str());
    }

    printf("test-server-log-evidence: %d checks, %d failed\n", n_check, n_fail);
    printf("%s\n", n_fail == 0 ? "ALL OK" : "FAILED");
    return n_fail == 0 ? 0 : 1;
}
