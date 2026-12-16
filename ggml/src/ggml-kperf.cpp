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

const char * const families[] = { "hip", "host", "qwen35", "qwen35moe", "qwen4" };

// device-validated entries: they depend on the backend or the OS and were validated only with a gfx1103 HIP device,
// on by default only after ggml_kperf_set_device_ok(true), elsewhere with GGML_KPERF_ON
// (qwen4.ple_mlock: the memory limits and the reclaim of the machine decide its effect; another box with a high memlock limit
// would get the table unreclaimable by default; host.prewarm: the first-use allocations of the HIP runtime decide its effect, and a full
// ubatch at each load costs seconds on a CPU backend)
const ggml_kperf device_entries[] = { GGML_KPERF_HOST_REPLAN_ASYNC, GGML_KPERF_HOST_UPLOAD_EVICT, GGML_KPERF_HOST_PREFETCH_BATCH,
                                      GGML_KPERF_QWEN4_PLE_MLOCK, GGML_KPERF_HOST_PREWARM };

struct state {
    bool        on[GGML_KPERF_COUNT]    = {};
    bool        off[GGML_KPERF_COUNT]   = {}; // turned off by GGML_KPERF_OFF, also through the entry it needs
    bool        trace[GGML_KPERF_COUNT] = {};
    bool        force[GGML_KPERF_COUNT] = {}; // named by GGML_KPERF_ON
    bool        need_device[GGML_KPERF_COUNT] = {}; // a device-validated entry (or one that needs it) not named by GGML_KPERF_ON
    int         needs[GGML_KPERF_COUNT] = {};
    std::string off_list; // the names in GGML_KPERF_OFF, "none" when it names none
    std::string on_list;  // the names in GGML_KPERF_ON
};

state             g_state;
std::once_flag    g_once;
std::atomic<bool> g_device_ok { false };
std::mutex        g_model_mu;
std::string       g_loaded_archs;
std::atomic<bool> g_model_filter_on { false };
std::atomic<bool> g_model_allow[GGML_KPERF_COUNT];

thread_local bool        tl_model_active = false;
thread_local const char * tl_model_ptr   = nullptr;
thread_local std::string tl_model_arch;
thread_local bool        tl_model_allow[GGML_KPERF_COUNT] = {};

template <typename Fn>
void for_each_model_token(const char * models, Fn && fn) {
    const char * p = models;
    while (*p) {
        while (*p == ' ') {
            ++p;
        }
        const char * start = p;
        while (*p && *p != ' ') {
            ++p;
        }
        if (p > start) {
            if (!fn(start, (size_t) (p - start))) {
                return;
            }
        }
    }
}

bool arch_in_models(const char * models, const char * arch) {
    if (models[0] == '*' && models[1] == '\0') {
        return true;
    }
    if (!arch || !arch[0]) {
        return false;
    }
    const size_t n = std::strlen(arch);
    bool found = false;
    for_each_model_token(models, [&](const char * tok, size_t len) {
        if (len == n && std::memcmp(tok, arch, n) == 0) {
            found = true;
            return false;
        }
        return true;
    });
    return found;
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

// the entries that GGML_KPERF_OFF turns off, also through the entry they need (the table's rule; aborts at an unknown name). Returns the
// names of the list as parse_list. Reads the environment only: the table's init and ggml_kperf_hip_family_off (which must not set up the
// table) share it
std::string read_off(bool * off) {
    const std::string names = parse_list("GGML_KPERF_OFF", std::getenv("GGML_KPERF_OFF"), off);
    for (int k = 0; k < GGML_KPERF_COUNT; ++k) {
        const int need = entries[k].needs[0] ? find_entry(entries[k].needs) : -1;
        if (need >= 0 && off[need]) {
            off[k] = true;
        }
    }
    return names;
}

// true when the GGML_KPERF_OFF list turns off every hip.* entry; names: the names of the list
bool hip_family_off(std::string & names) {
    bool off[GGML_KPERF_COUNT] = {};
    names = read_off(off);
    int n_hip = 0;
    for (int k = 0; k < GGML_KPERF_COUNT; ++k) {
        if (family_of(entries[k].name) != "hip") {
            continue;
        }
        if (!off[k]) {
            return false;
        }
        n_hip++;
    }
    return n_hip > 0;
}

// a device-validated entry waits for the gfx1103 HIP device (the backend may register it after the first query)
bool on_device(const state & s, int k) {
    return !s.need_device[k] || g_device_ok.load(std::memory_order_relaxed);
}

void init() {
    state & s = g_state;
    for (int k = 0; k < GGML_KPERF_COUNT; ++k) {
        s.needs[k] = entries[k].needs[0] ? find_entry(entries[k].needs) : -1;
        GGML_ASSERT(s.needs[k] < k && (entries[k].needs[0] == 0 || s.needs[k] >= 0));
        if (s.needs[k] >= 0) {
            const char * req_models = entries[s.needs[k]].models;
            if (entries[k].models[0] == '*' && entries[k].models[1] == '\0') {
                GGML_ASSERT(req_models[0] == '*' && req_models[1] == '\0');
            } else {
                for_each_model_token(entries[k].models, [&](const char * tok, size_t len) {
                    const std::string arch(tok, len);
                    GGML_ASSERT(arch_in_models(req_models, arch.c_str()));
                    return true;
                });
            }
        }
    }

    const char * on    = std::getenv("GGML_KPERF_ON");
    const char * trace = std::getenv("GGML_KPERF_TRACE");
    s.off_list = read_off(s.off);
    s.on_list  = parse_list("GGML_KPERF_ON", on, s.force);
    parse_list("GGML_KPERF_TRACE", trace, s.trace);
    if (s.off_list.empty()) {
        s.off_list = "none";
    }
    // GGML_KPERF_ON acts on the device-validated entries only: a lossy entry named in it would silently stay off
    std::string dev_names;
    for (ggml_kperf d : device_entries) {
        dev_names += std::string(dev_names.empty() ? "" : " ") + entries[d].name;
    }
    std::istringstream on_names(s.on_list);
    std::string on_name;
    while (on_names >> on_name) {
        const int k = find_entry(on_name.c_str());
        if (k >= 0 && !entries[k].exact) {
            GGML_ABORT("GGML_KPERF_ON: '%s' is a lossy entry, %s=1 turns it on", on_name.c_str(), entries[k].var);
        }
        // the device-validated entries that the name turns on
        std::string dev;
        for (ggml_kperf d : device_entries) {
            if (on_name == "all" || on_name == entries[d].name || on_name == family_of(entries[d].name)) {
                dev += std::string(dev.empty() ? "" : " ") + entries[d].name;
            }
        }
        if (dev.empty()) {
            GGML_LOG_WARN("GGML_KPERF_ON: '%s' has no effect: the variable turns on only the device-validated entries (%s) and the entries that need them\n",
                on_name.c_str(), dev_names.c_str());
        } else if (k < 0) {
            GGML_LOG_WARN("GGML_KPERF_ON: '%s' turns on %s\n", on_name.c_str(), dev.c_str());
        }
    }
    for (ggml_kperf k : device_entries) {
        s.need_device[k] = !s.force[k];
    }

    for (int k = 0; k < GGML_KPERF_COUNT; ++k) {
        const entry & e = entries[k];
        if (s.needs[k] >= 0 && s.need_device[s.needs[k]]) {
            s.need_device[k] = true;
        }
        const bool wanted = e.exact || var_set_to_1(e.var);
        s.on[k] = wanted && !s.off[k] && (s.needs[k] < 0 || s.on[s.needs[k]]);
    }

    // counted as in ggml_kperf_describe: an entry that waits for the device is not on yet
    std::string lossy, no_device;
    int n_on = 0;
    for (int k = 0; k < GGML_KPERF_COUNT; ++k) {
        if (s.on[k] && !entries[k].exact) {
            lossy += std::string(lossy.empty() ? "" : " ") + entries[k].name;
        }
        if (s.on[k] && !on_device(s, k)) {
            no_device += std::string(" ") + entries[k].name;
        } else {
            n_on += s.on[k];
        }
    }
    GGML_LOG_INFO("ggml_kperf: %d of %d entries on, off: %s, lossy on: %s%s%s%s%s\n",
        n_on, (int) GGML_KPERF_COUNT, s.off_list.c_str(), lossy.empty() ? "none" : lossy.c_str(),
        no_device.empty() ? "" : ", off without a gfx1103 device:", no_device.c_str(),
        s.on_list.empty() ? "" : ", GGML_KPERF_ON: ", s.on_list.c_str());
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
    const state & s = get();
    if (!s.on[k] || !on_device(s, k)) {
        return false;
    }
    if (tl_model_active) {
        return tl_model_allow[k];
    }
    if (g_model_filter_on.load(std::memory_order_acquire)) {
        return g_model_allow[k].load(std::memory_order_relaxed);
    }
    return true;
}

bool ggml_kperf_mtp_eh_q8_on(void) {
    return ggml_kperf_on(GGML_KPERF_QWEN4_MTP_EH_Q8) && ggml_kperf_on(GGML_KPERF_HIP_MMVQ_RDNA3);
}

bool ggml_kperf_on_for(enum ggml_kperf k, const char * arch) {
    const state & s = get();
    if (!s.on[k] || !on_device(s, k)) {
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

bool ggml_kperf_device_ok(void) {
    return g_device_ok.load(std::memory_order_relaxed);
}

void ggml_kperf_set_model(const char * arch) {
    std::lock_guard<std::mutex> lock(g_model_mu);
    if (!arch || !arch[0]) {
        g_model_filter_on.store(false, std::memory_order_release);
        g_loaded_archs.clear();
        for (int k = 0; k < GGML_KPERF_COUNT; ++k) {
            g_model_allow[k].store(false, std::memory_order_relaxed);
        }
        return;
    }
    const bool already = g_model_filter_on.load(std::memory_order_relaxed);
    if (!already) {
        g_loaded_archs = arch;
        for (int k = 0; k < GGML_KPERF_COUNT; ++k) {
            const bool allow = !entries[k].exact || arch_in_models(entries[k].models, arch);
            g_model_allow[k].store(allow, std::memory_order_relaxed);
        }
        g_model_filter_on.store(true, std::memory_order_release);
        return;
    }
    if (arch_in_models(g_loaded_archs.c_str(), arch)) {
        return;
    }
    g_loaded_archs += std::string(" ") + arch;
    int n_allow = 0;
    for (int k = 0; k < GGML_KPERF_COUNT; ++k) {
        const bool allow = (!entries[k].exact || arch_in_models(entries[k].models, arch)) &&
            g_model_allow[k].load(std::memory_order_relaxed);
        g_model_allow[k].store(allow, std::memory_order_relaxed);
        n_allow += (allow && entries[k].exact);
    }
    GGML_LOG_INFO("ggml_kperf: multiple architectures loaded (%s); process-wide fallback narrowed by intersection (%d exact entries; per-thread scope active during decode/encode)\n",
        g_loaded_archs.c_str(), n_allow);
}

const char * ggml_kperf_set_thread_model(const char * arch) {
    const char * prev = tl_model_active ? tl_model_ptr : nullptr;
    if (!arch || !arch[0]) {
        tl_model_active = false;
        tl_model_ptr    = nullptr;
        tl_model_arch.clear();
        return prev;
    }
    if (!tl_model_active || tl_model_arch != arch) {
        tl_model_arch = arch;
        for (int k = 0; k < GGML_KPERF_COUNT; ++k) {
            tl_model_allow[k] = !entries[k].exact || arch_in_models(entries[k].models, arch);
        }
    }
    tl_model_ptr    = arch;
    tl_model_active = true;
    return prev;
}

// both read GGML_KPERF_OFF on their own and do not set up the table: the registry asks before the backend knows the device, and the
// table's start-up line counts the entries that wait for it
bool ggml_kperf_hip_family_off(void) {
    std::string names;
    return hip_family_off(names);
}

void ggml_kperf_refuse_hip_family_off(void) {
    std::string names;
    if (hip_family_off(names)) {
        GGML_ABORT("GGML_KPERF_OFF (%s) turns off every hip.* entry, which this build refuses: an amdgpu sq_intr fault seen with "
            "GGML_KPERF_OFF=hip is not classified; turn off single entries instead", names.c_str());
    }
}

size_t ggml_kperf_describe(const char * arch, char * buf, size_t size) {
    const state & s = get();

    std::string on, off, lossy, no_device;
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
        if (s.on[k] && !on_device(s, k)) {
            no_device += std::string(" ") + name;
        } else if (s.on[k]) {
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
    if (!no_device.empty()) {
        line += "; off without a gfx1103 device:" + no_device;
    }
    return (size_t) std::snprintf(buf, size, "%s", line.c_str());
}
