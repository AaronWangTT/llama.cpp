#include "ggml-kperf.h"
#include "ggml-impl.h"

#include <atomic>
#include <cctype>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <sstream>
#include <string>

namespace {

struct entry {
    const char * name;
    bool         exact;
    const char * needs;
    const char * var; // turns a lossy entry on, "" for a bit-exact entry
    const char * models; // "*" or space-separated architectures verified for this entry
    const char * desc;
};

const entry entries[GGML_KPERF_COUNT] = {
#define GGML_KPERF_ENTRY(id, name, exact, needs, var, models, desc) { name, exact, needs, var, models, desc },
    GGML_KPERF_LIST(GGML_KPERF_ENTRY)
#undef GGML_KPERF_ENTRY
};

const char * const families[] = { "hip", "host", "qwen35", "qwen35moe" };

struct state {
    bool        on[GGML_KPERF_COUNT]    = {};
    bool        off[GGML_KPERF_COUNT]   = {}; // turned off by GGML_KPERF_OFF, also through the entry it needs
    bool        trace[GGML_KPERF_COUNT] = {};
    int         needs[GGML_KPERF_COUNT] = {};
    std::string off_list; // the names in GGML_KPERF_OFF, "none" when it names none
};

state             g_state;
std::once_flag    g_once;
std::atomic<bool> g_device_ok { false };
std::mutex        g_model_mu;
std::atomic<bool> g_model_filter_on { false };
std::atomic<bool> g_model_allow[GGML_KPERF_COUNT];

bool arch_in_models(const char * models, const char * arch) {
    if (models[0] == '*' && models[1] == '\0') {
        return true;
    }
    if (!arch || !arch[0]) {
        return false;
    }
    const size_t n = std::strlen(arch);
    const char * p = models;
    while (*p) {
        while (*p == ' ') {
            ++p;
        }
        const char * start = p;
        while (*p && *p != ' ') {
            ++p;
        }
        if ((size_t) (p - start) == n && std::memcmp(start, arch, n) == 0) {
            return true;
        }
    }
    return false;
}

std::string family_of(const char * name) {
    return std::string(name, std::strchr(name, '.') - name);
}

int find_entry(const char * name) {
    for (int k = 0; k < GGML_KPERF_COUNT; ++k) {
        if (std::strcmp(entries[k].name, name) == 0) {
            return k;
        }
    }
    return -1;
}

std::string lower(std::string s) {
    for (char & c : s) {
        c = (char) std::tolower((unsigned char) c);
    }
    return s;
}

bool var_set_to_1(const char * var) {
    const char * p = std::getenv(var);
    return p && std::strcmp(p, "1") == 0;
}

// marks the entries that a list names; aborts at an unknown name. Returns the names of the list in lower case, separated by spaces
std::string parse_list(const char * var, const char * value, bool * mark) {
    std::string names_read;
    std::string list = value ? value : "";
    for (char & c : list) {
        if (c == ',') {
            c = ' ';
        }
    }
    std::istringstream in(list);
    std::string word;
    while (in >> word) {
        const std::string token = lower(word);
        if (token == "none") {
            continue;
        }
        names_read += (names_read.empty() ? "" : " ") + token;
        bool known = false;
        for (int k = 0; k < GGML_KPERF_COUNT; ++k) {
            const entry & e = entries[k];
            if (token == "all" || token == e.name || token == family_of(e.name)) {
                mark[k] = true;
                known   = true;
            }
        }
        if (!known) {
            std::string names;
            for (const char * f : families) {
                names += std::string(" ") + f;
            }
            for (const entry & e : entries) {
                names += std::string(" ") + e.name;
            }
            GGML_ABORT("%s: unknown name '%s'; known: all none%s", var, token.c_str(), names.c_str());
        }
    }
    return names_read;
}

void init() {
    state & s = g_state;
    for (int k = 0; k < GGML_KPERF_COUNT; ++k) {
        s.needs[k] = entries[k].needs[0] ? find_entry(entries[k].needs) : -1;
        GGML_ASSERT(s.needs[k] < k && (entries[k].needs[0] == 0 || s.needs[k] >= 0));
        if (s.needs[k] >= 0) {
            const char * req_models = entries[s.needs[k]].models;
            if (entries[k].models[0] == '*') {
                GGML_ASSERT(req_models[0] == '*' && req_models[1] == '\0');
            } else {
                const char * p = entries[k].models;
                while (*p) {
                    while (*p == ' ') {
                        ++p;
                    }
                    const char * start = p;
                    while (*p && *p != ' ') {
                        ++p;
                    }
                    if (p > start) {
                        const std::string arch(start, (size_t) (p - start));
                        GGML_ASSERT(arch_in_models(req_models, arch.c_str()));
                    }
                }
            }
        }
    }

    const char * off   = std::getenv("GGML_KPERF_OFF");
    const char * trace = std::getenv("GGML_KPERF_TRACE");
    s.off_list = parse_list("GGML_KPERF_OFF", off, s.off);
    parse_list("GGML_KPERF_TRACE", trace, s.trace);
    if (s.off_list.empty()) {
        s.off_list = "none";
    }

    for (int k = 0; k < GGML_KPERF_COUNT; ++k) {
        const entry & e = entries[k];
        if (s.needs[k] >= 0 && s.off[s.needs[k]]) {
            s.off[k] = true;
        }
        const bool wanted = e.exact || var_set_to_1(e.var);
        s.on[k] = wanted && !s.off[k] && (s.needs[k] < 0 || s.on[s.needs[k]]);
    }

    std::string lossy;
    int n_on = 0;
    for (int k = 0; k < GGML_KPERF_COUNT; ++k) {
        n_on += s.on[k];
        if (s.on[k] && !entries[k].exact) {
            lossy += std::string(lossy.empty() ? "" : " ") + entries[k].name;
        }
    }
    GGML_LOG_INFO("ggml_kperf: %d of %d entries on, off: %s, lossy on: %s\n",
        n_on, (int) GGML_KPERF_COUNT, s.off_list.c_str(), lossy.empty() ? "none" : lossy.c_str());
}

const state & get() {
    std::call_once(g_once, init);
    return g_state;
}

void append(std::string & out, const char * fmt, ...) {
    char buf[256];
    va_list args;
    va_start(args, fmt);
    std::vsnprintf(buf, sizeof(buf), fmt, args);
    va_end(args);
    out += buf;
}

} // namespace

bool ggml_kperf_on(enum ggml_kperf k) {
    if (!get().on[k]) {
        return false;
    }
    if (g_model_filter_on.load(std::memory_order_acquire)) {
        return g_model_allow[k].load(std::memory_order_relaxed);
    }
    return true;
}

bool ggml_kperf_on_for(enum ggml_kperf k, const char * arch) {
    if (!get().on[k]) {
        return false;
    }
    return !entries[k].exact || arch_in_models(entries[k].models, arch);
}

bool ggml_kperf_trace(enum ggml_kperf k) {
    return get().trace[k];
}

const char * ggml_kperf_name(enum ggml_kperf k) {
    return entries[k].name;
}

void ggml_kperf_set_device_ok(bool ok) {
    g_device_ok = ok;
}

void ggml_kperf_set_model(const char * arch) {
    std::lock_guard<std::mutex> lock(g_model_mu);
    if (!arch || !arch[0]) {
        g_model_filter_on.store(false, std::memory_order_release);
        for (int k = 0; k < GGML_KPERF_COUNT; ++k) {
            g_model_allow[k].store(false, std::memory_order_relaxed);
        }
        return;
    }
    const bool already = g_model_filter_on.load(std::memory_order_relaxed);
    for (int k = 0; k < GGML_KPERF_COUNT; ++k) {
        const bool allow = !entries[k].exact || arch_in_models(entries[k].models, arch);
        if (!already) {
            g_model_allow[k].store(allow, std::memory_order_relaxed);
        } else if (allow) {
            g_model_allow[k].store(true, std::memory_order_relaxed);
        }
    }
    g_model_filter_on.store(true, std::memory_order_release);
}

size_t ggml_kperf_describe(const char * arch, char * buf, size_t size) {
    const state & s = get();

    std::string on, off, lossy;
    int n_on = 0;
    for (int k = 0; k < GGML_KPERF_COUNT; ++k) {
        const char * name = entries[k].name;
        // a lossy entry acts on any architecture that reaches its path, so it is listed for every family
        if (s.on[k] && !entries[k].exact) {
            lossy += std::string(lossy.empty() ? "" : " ") + name;
        }
        if (!arch_in_models(entries[k].models, arch)) {
            continue;
        }
        if (s.on[k]) {
            n_on++;
            on += std::string(" ") + name;
        } else if (s.off[k]) {
            off += std::string(off.empty() ? "" : " ") + name;
        }
    }

    std::string line;
    append(line, "arch %s, gfx1103 %s, on %d:", arch && arch[0] ? arch : "?", g_device_ok ? "yes" : "no", n_on);
    line += on;
    // the lists can be longer than the buffer of append()
    line += "; off: " + (off.empty() ? std::string("none") : off);
    line += "; lossy on: " + (lossy.empty() ? std::string("none") : lossy);
    return (size_t) std::snprintf(buf, size, "%s", line.c_str());
}
