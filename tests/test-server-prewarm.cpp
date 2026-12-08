// host.prewarm in llama-server: the server allocates the pinned staging buffers of its contexts at load when its state copies go
// through them (the prompt cache with host.state_bounce, context checkpoints with host.ckpt_staged, slot files with host.slot_io_pool).
// Run with GGML_KPERF_ON=host.prewarm (a device-validated entry). On the CPU the contexts have no staging buffer, so the info line of
// the server says "target no": the test checks that the server asks for the buffers, from the line.
// It also checks that the "kperf:" line of the server is the whole ggml_kperf_describe() line (with a qwen4exp model the line is longer
// than 2 KiB).
//   test-server-prewarm -m MODEL
#include "server-context.h"

#include "common.h"
#include "ggml-kperf.h"
#include "llama.h"
#include "log.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include <unistd.h>

// the number of times text is in the file
static int count_in_file(const std::string & path, const std::string & text) {
    common_log_flush(common_log_main());
    std::ifstream f(path);
    const std::string s((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    int n = 0;
    for (size_t p = s.find(text); p != std::string::npos; p = s.find(text, p + text.size())) {
        n++;
    }
    return n;
}

int main(int argc, char ** argv) {
    std::string model;
    for (int i = 1; i + 1 < argc; i++) {
        if (strcmp(argv[i], "-m") == 0) {
            model = argv[i + 1];
        }
    }
    if (model.empty()) {
        fprintf(stderr, "usage: %s -m MODEL\n", argv[0]);
        return 1;
    }
    if (!ggml_kperf_on(GGML_KPERF_HOST_PREWARM)) {
        fprintf(stderr, "host.prewarm is off: run with GGML_KPERF_ON=host.prewarm\n");
        return 1;
    }

    const char * dir = getenv("TMPDIR");
    std::string tmpl = std::string(dir && dir[0] ? dir : "/tmp") + "/test-server-prewarm-XXXXXX";
    std::vector<char> buf(tmpl.begin(), tmpl.end());
    buf.push_back('\0');
    const int fd = mkstemp(buf.data());
    if (fd < 0) {
        fprintf(stderr, "cannot create a temporary file\n");
        return 1;
    }
    close(fd);
    const std::string log_path = buf.data();
    common_log_set_file(common_log_main(), log_path.c_str());

    llama_backend_init();

    struct test_case {
        const char * name;
        int32_t      n_ctx_checkpoints;
        int32_t      cache_ram_mib;
        bool         want; // the server asks for the staging buffers
    };
    const test_case cases[] = {
        { "prompt cache, no context checkpoints",      0, 64, true  },
        { "context checkpoints, no prompt cache",      8,  0, true  },
        { "no prompt cache and no context checkpoints", 0,  0, false },
    };

    const std::string line = "prewarm: pinned staging buffers for state copies";
    bool ok = true;
    for (const test_case & tc : cases) {
        common_params params;
        params.model.path                = model;
        // the CPU only, also in a GPU build: no device for the layers or the ops
        params.devices                   = { nullptr };
        params.n_gpu_layers              = 0;
        params.no_op_offload             = true;
        params.n_ctx                     = 512;
        params.n_parallel                = 1;
        params.fit_params                = false;
        params.cpuparams.n_threads       = 2;
        params.cpuparams_batch.n_threads = 2;
        params.n_ctx_checkpoints         = tc.n_ctx_checkpoints;
        params.cache_ram_mib             = tc.cache_ram_mib;
        params.cache_ram_explicit        = true;

        const int n0 = count_in_file(log_path, line);
        bool loaded = false;
        {
            server_context ctx_server;
            loaded = ctx_server.load_model(params);
        }
        const bool got = count_in_file(log_path, line) > n0;
        const bool this_ok = loaded && got == tc.want;
        printf("%s: loaded %d, staging buffers asked %d, want %d: %s\n", tc.name, (int) loaded, (int) got, (int) tc.want, this_ok ? "OK" : "FAIL");
        ok = ok && this_ok;
    }

    // the kperf line of the last load: the whole line of ggml_kperf_describe for the architecture it names
    {
        common_log_flush(common_log_main());
        std::ifstream f(log_path);
        std::string ln, got;
        while (std::getline(f, ln)) {
            const size_t p = ln.find("kperf: arch ");
            if (p != std::string::npos) {
                got = ln.substr(p + strlen("kperf: "));
            }
        }
        const size_t a0 = strlen("arch ");
        const size_t a1 = got.find(',');
        const std::string arch = got.size() > a0 && a1 != std::string::npos ? got.substr(a0, a1 - a0) : "";
        const size_t n = ggml_kperf_describe(arch.c_str(), nullptr, 0);
        std::string want(n + 1, '\0');
        ggml_kperf_describe(arch.c_str(), want.data(), want.size());
        want.resize(n);
        const bool this_ok = !arch.empty() && got == want;
        printf("kperf line of %s: %zu of %zu characters logged: %s\n", arch.c_str(), got.size(), want.size(), this_ok ? "OK" : "FAIL");
        ok = ok && this_ok;
    }

    llama_backend_free();
    common_log_set_file(common_log_main(), nullptr);
    unlink(log_path.c_str());

    return ok ? 0 : 1;
}
