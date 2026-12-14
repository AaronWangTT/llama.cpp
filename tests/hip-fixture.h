#pragma once

// Shared parts of the gfx1103 device copy fixtures (hip-memcpy-2d, hip-memcpy-1d): the log callback that counts the graph lines of the
// CUDA / HIP backend, the first ROCm device, and the identity check before the first graph.
// Identity: the process maps exactly one libggml-hip.so file (hip-memcpy-2d-module.h: not deleted, the file opened at its path has the
// mapped dev and inode), it is in BACKEND_DIR and the SHA-256 of that opened file is LIB_SHA256; the selected device is ROCm device N
// and the backend init logged exactly one line for device N, which names gfx1103.

#include "ggml.h"
#include "ggml-backend.h"

#include "hip-memcpy-2d-module.h"

#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static int g_warmup = 0; // "CUDA graph warmup complete" lines
static int g_other  = 0; // graph lines that would change the run mode
static std::vector<std::string> g_devices; // "Device N: NAME, ARCH (...)" lines of the backend init

static void hip_fixture_log_cb(ggml_log_level level, const char * text, void * user) {
    (void) user;
    if (std::strstr(text, "CUDA graph warmup complete")) {
        g_warmup++;
        return;
    }
    if (std::strstr(text, "  Device ")) {
        g_devices.push_back(text);
    }
    const bool other = std::strstr(text, "warmup reset") || std::strstr(text, "update failed") || std::strstr(text, "disabling");
    g_other += other;
    if (other || level >= GGML_LOG_LEVEL_WARN) {
        fputs(text, stderr);
    }
}

// the first device of the ROCm backend and its ordinal in that backend
static ggml_backend_t hip_fixture_open_gpu(const char * search_dir, ggml_backend_dev_t * dev_out, int * ordinal) {
    ggml_backend_load_all_from_path(search_dir);
    ggml_backend_reg_t reg = ggml_backend_reg_by_name("ROCm");
    if (!reg) {
        return nullptr;
    }
    for (size_t i = 0; i < ggml_backend_reg_dev_count(reg); ++i) {
        ggml_backend_dev_t dev = ggml_backend_reg_dev_get(reg, i);
        const auto type = ggml_backend_dev_type(dev);
        if (type == GGML_BACKEND_DEVICE_TYPE_GPU || type == GGML_BACKEND_DEVICE_TYPE_IGPU) {
            *dev_out = dev;
            *ordinal = (int) i;
            return ggml_backend_dev_init(dev, nullptr);
        }
    }
    return nullptr;
}

// prints the identity line; 0 = it holds, 1 = a shown value differs (FAIL), 2 = it cannot be shown (INVALID: no or several mapped
// files, a deleted mapping, no device line, several device lines, no valid LIB_SHA256)
static int hip_fixture_identity(ggml_backend_t backend, ggml_backend_dev_t dev, int ordinal, const char * backend_dir, const char * lib_sha256) {
    // the whole maps text or nothing: a read error leaves it empty (a cut prefix could hold one library and look complete)
    std::string maps;
    if (FILE * f = fopen("/proc/self/maps", "r")) {
        char buf[4096];
        size_t n;
        while ((n = fread(buf, 1, sizeof(buf), f)) > 0) {
            maps.append(buf, n);
        }
        if (ferror(f)) {
            maps.clear();
        }
        fclose(f);
    }
    loaded_module mod = find_loaded_module(maps, "libggml-hip.so");
    const std::string sha = mod.ok ? sha256_of_fd(mod.fd) : "";
    // the real path of the opened file itself, so the directory check binds to the same file as the digest
    std::string lib_real;
    const bool lib_ok = mod.ok && fd_path(mod.fd, lib_real);
    if (mod.fd >= 0) {
        close(mod.fd);
    }
    const std::string want = lib_sha256;
    const bool want_ok = want.size() == 64 && want.find_first_not_of("0123456789abcdef") == std::string::npos;
    char dir_real[PATH_MAX];
    const bool dir_ok = realpath(backend_dir, dir_real) != nullptr;
    const std::string lib_dir = lib_ok ? lib_real.substr(0, lib_real.rfind('/')) : "";
    const std::string desc = dev ? ggml_backend_dev_description(dev) : "";
    const std::string prefix = "  Device " + std::to_string(ordinal) + ": ";
    std::vector<std::string> dev_lines;
    for (const std::string & l : g_devices) {
        if (l.compare(0, prefix.size(), prefix) == 0) {
            dev_lines.push_back(l.substr(0, l.find_last_not_of("\n") + 1));
        }
    }
    const std::string arch_line = dev_lines.size() == 1 ? dev_lines[0] : "";
    const bool missing = !backend || !lib_ok || sha.empty() || !want_ok || !dir_ok || dev_lines.size() != 1;
    const bool ok = !missing && lib_dir == dir_real && sha == want && arch_line.find(prefix + desc + ", gfx1103 ") == 0;
    printf("%s identity: backend %s, ROCm device %d '%s', init lines for it %zu ('%s'), loaded libggml-hip.so: %s (%s), sha256 %s "
           "(LIB_SHA256 %s), BACKEND_DIR %s\n", missing ? "INVALID" : ok ? "PASS" : "FAIL", backend ? ggml_backend_name(backend) : "(none)",
        ordinal, desc.c_str(), dev_lines.size(), arch_line.c_str(), mod.ok ? "one file" : mod.why.c_str(), lib_ok ? lib_real.c_str() : "-",
        sha.empty() ? "-" : sha.c_str(), lib_sha256, dir_ok ? dir_real : backend_dir);
    return missing ? 2 : ok ? 0 : 1;
}
