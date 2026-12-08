#include "testing.h"

#include "llama.h"
#include "../src/llama-mmap.h"
#include "ggml-kperf.h"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#if defined(_WIN32)
#include <malloc.h>
#endif

#if defined(__linux__)
#include <linux/audit.h>
#include <linux/filter.h>
#include <linux/seccomp.h>
#include <sys/mman.h>
#include <sys/prctl.h>
#include <sys/resource.h>
#include <sys/syscall.h>
#include <sys/uio.h>
#include <sys/wait.h>
#include <unistd.h>

#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#endif

static constexpr size_t test_file_size = LLAMA_DIRECT_IO_BUFFER_SIZE + 3*1024*1024 + 1;
static constexpr size_t test_io_size   = 1024*1024;

static uint8_t test_byte(size_t offset) {
    // Mix high offset bits into each byte to detect repeated chunks.
    uint64_t value = offset;
    value = (value ^ (value >> 30)) * 0xbf58476d1ce4e5b9ULL;
    value = (value ^ (value >> 27)) * 0x94d049bb133111ebULL;
    return static_cast<uint8_t>(value ^ (value >> 31));
}

static bool matches(const void * data, size_t offset, size_t size) {
    const auto * bytes = static_cast<const uint8_t *>(data);
    for (size_t i = 0; i < size; ++i) {
        if (bytes[i] != test_byte(offset + i)) {
            return false;
        }
    }
    return true;
}

static void check_test_pattern(testing & t) {
    uint8_t buffer[256];
    for (size_t i = 0; i < sizeof(buffer); ++i) {
        buffer[i] = test_byte(i);
    }
    t.assert_true("reject data repeated after 512 KiB", !matches(buffer, 512 * 1024, sizeof(buffer)));
    t.assert_true("reject data repeated after a direct I/O chunk", !matches(buffer, LLAMA_DIRECT_IO_BUFFER_SIZE, sizeof(buffer)));
}

struct temporary_file {
    std::filesystem::path path;

    temporary_file() {
        const auto now = std::chrono::steady_clock::now().time_since_epoch().count();
        path = std::filesystem::temp_directory_path() / ("test-llama-mmap-" + std::to_string(now) + ".bin");
    }

    ~temporary_file() {
        std::error_code error;
        std::filesystem::remove(path, error);
    }
};

struct aligned_buffer {
    void * data = nullptr;

    aligned_buffer(size_t alignment, size_t size) {
        alignment = std::max(alignment, alignof(std::max_align_t));
#if defined(_WIN32)
        data = _aligned_malloc(size, alignment);
#else
        if (posix_memalign(&data, alignment, size) != 0) {
            data = nullptr;
        }
#endif
    }

    ~aligned_buffer() {
#if defined(_WIN32)
        _aligned_free(data);
#else
        free(data);
#endif
    }

    aligned_buffer(const aligned_buffer &) = delete;
    aligned_buffer & operator=(const aligned_buffer &) = delete;
};

static void write_test_file(const std::filesystem::path & path) {
    std::ofstream file(path, std::ios::binary);
    if (!file) {
        throw std::runtime_error("failed to create test file");
    }

    std::vector<uint8_t> buffer(test_io_size);
    for (size_t offset = 0; offset < test_file_size; offset += buffer.size()) {
        const size_t size = std::min(buffer.size(), test_file_size - offset);
        for (size_t i = 0; i < size; ++i) {
            buffer[i] = test_byte(offset + i);
        }
        file.write(reinterpret_cast<const char *>(buffer.data()), size);
        if (!file) {
            throw std::runtime_error("failed to write test file");
        }
    }
}

static void check_file(testing & t, const std::filesystem::path & path, bool use_direct_io) {
    llama_file file(path.string().c_str(), "rb", use_direct_io);
    if (use_direct_io && !file.has_direct_io()) {
        t.skip("direct I/O is unavailable for the test file");
        return;
    }
    t.assert_equal("requested I/O mode", use_direct_io, file.has_direct_io());
    t.assert_equal(test_file_size, file.size());
    t.assert_true("read alignment is nonzero", file.read_alignment() != 0);

    const size_t alignment = file.read_alignment();
    const std::vector<std::pair<size_t, size_t>> ranges = {
        { 0, 1 },
        { 1, 31 },
        { alignment - 1, alignment + 3 },
        { LLAMA_DIRECT_IO_BUFFER_SIZE - 11, 27 },
        { test_file_size - 31, 31 },
        { 1, LLAMA_DIRECT_IO_BUFFER_SIZE + 31 },
        { 1, test_file_size - 1 },
        {0, test_file_size}
    };
    for (const auto & range : ranges) {
        std::vector<uint8_t> buffer(range.second);
        file.seek(range.first, SEEK_SET);
        file.read_raw(buffer.data(), buffer.size());
        t.assert_equal("I/O mode after read", use_direct_io, file.has_direct_io());
        t.assert_true("read expected bytes", matches(buffer.data(), range.first, buffer.size()));
        t.assert_equal(range.first + range.second, file.tell());
    }

    std::vector<uint8_t> buffer(test_io_size - 1);
    file.seek(0, SEEK_SET);
    for (size_t offset = 0; offset < test_file_size; offset += buffer.size()) {
        const size_t size = std::min(buffer.size(), test_file_size - offset);
        file.read_raw(buffer.data(), size);
        t.assert_equal("I/O mode after sequential read", use_direct_io, file.has_direct_io());
        t.assert_true("sequential read expected bytes", matches(buffer.data(), offset, size));
        t.assert_equal(offset + size, file.tell());
    }

    const size_t unsafe_size = ((LLAMA_DIRECT_IO_BUFFER_SIZE + 3 * alignment - 1) / alignment) * alignment;
    aligned_buffer buffer_aligned(alignment, unsafe_size);
    t.assert_true("allocate aligned buffer", buffer_aligned.data != nullptr);
    if (buffer_aligned.data != nullptr) {
        const size_t offset = 7 * alignment;
        file.seek(offset, SEEK_SET);
        file.read_raw_unsafe(buffer_aligned.data, unsafe_size);
        t.assert_equal("I/O mode after unsafe read", use_direct_io, file.has_direct_io());
        t.assert_true("unsafe read expected bytes", matches(buffer_aligned.data, offset, unsafe_size));
        t.assert_equal(offset + unsafe_size, file.tell());

        const size_t final_offset = (test_file_size - 1) & ~(alignment - 1);
        file.seek(final_offset, SEEK_SET);
        file.read_raw_unsafe(buffer_aligned.data, alignment);
        t.assert_equal("I/O mode after unsafe EOF read", use_direct_io, file.has_direct_io());
        t.assert_true("unsafe EOF read expected bytes", matches(buffer_aligned.data, final_offset, test_file_size - final_offset));
        t.assert_equal(test_file_size, file.tell());
    }
}

static void check_direct_io_fallback(testing & t, const std::filesystem::path & path) {
    llama_file file(path.string().c_str(), "rb", true);
    if (!file.has_direct_io()) {
        t.skip("direct I/O is unavailable for the test file");
        return;
    }
    t.assert_true("direct I/O is enabled before fallback", file.has_direct_io());

    const size_t alignment = file.read_alignment();
    aligned_buffer buffer(alignment, alignment + 1);
    if (!t.assert_true("allocate aligned buffer", buffer.data != nullptr)) {
        return;
    }
    auto * unaligned = static_cast<uint8_t *>(buffer.data) + 1;
    const size_t offset = 7 * alignment;
    file.seek(offset, SEEK_SET);
    file.read_raw_unsafe(unaligned, alignment);

#ifdef _WIN32
    t.assert_true("unaligned read disables direct I/O", !file.has_direct_io());
    t.assert_equal(size_t(1), file.read_alignment());
#endif
    t.assert_true("fallback read expected bytes", matches(unaligned, offset, alignment));
    t.assert_equal(offset + alignment, file.tell());

    file.read_raw(unaligned, alignment);
#ifdef _WIN32
    t.assert_true("subsequent read stays buffered", !file.has_direct_io());
#endif
    t.assert_true("subsequent read expected bytes", matches(unaligned, offset + alignment, alignment));
    t.assert_equal(offset + 2 * alignment, file.tell());
}

static void check_mmap(testing & t, const std::filesystem::path & path) {
    if (!llama_mmap::SUPPORTED) {
        return;
    }

    llama_file file(path.string().c_str(), "rb");
    llama_mmap mapping(&file, 0, false);
    t.assert_equal(test_file_size, mapping.size());
    const auto * data = static_cast<const uint8_t *>(mapping.addr());
    t.assert_true("mapping has an address", data != nullptr);
    if (data != nullptr) {
        t.assert_true("first byte", matches(data, 0, 1));
        t.assert_true("chunk boundary", matches(data + LLAMA_DIRECT_IO_BUFFER_SIZE - 11, LLAMA_DIRECT_IO_BUFFER_SIZE - 11, 27));
        t.assert_true("last bytes", matches(data + test_file_size - 31, test_file_size - 31, 31));
    }
}

#if defined(__linux__)
// llama_mlock_range: VmLck and RLIMIT_MEMLOCK belong to the process, so each case runs in a child process

// VmLck of this process in kB, -1 if it is unknown
static long vmlck_kb() {
    FILE * f = fopen("/proc/self/status", "r");
    if (f == nullptr) {
        return -1;
    }
    char line[256];
    long kb = -1;
    while (fgets(line, sizeof(line), f)) {
        if (strncmp(line, "VmLck:", 6) == 0) {
            kb = strtol(line + 6, nullptr, 10);
            break;
        }
    }
    fclose(f);
    return kb;
}

// root or CAP_IPC_LOCK: RLIMIT_MEMLOCK does not limit mlock
static bool mlock_without_limit() {
    if (geteuid() == 0) {
        return true;
    }
    FILE * f = fopen("/proc/self/status", "r");
    if (f == nullptr) {
        return false;
    }
    char line[256];
    unsigned long long cap = 0;
    while (fgets(line, sizeof(line), f)) {
        if (strncmp(line, "CapEff:", 7) == 0) {
            cap = strtoull(line + 7, nullptr, 16);
            break;
        }
    }
    fclose(f);
    return (cap >> 14) & 1; // CAP_IPC_LOCK
}

// lowering the soft limit needs no privilege; false if it would exceed the hard limit
static bool set_soft_memlock(uint64_t bytes) {
    struct rlimit lim;
    if (getrlimit(RLIMIT_MEMLOCK, &lim) != 0) {
        return false;
    }
    if (lim.rlim_max != RLIM_INFINITY && bytes > (uint64_t) lim.rlim_max) {
        return false;
    }
    lim.rlim_cur = (rlim_t) bytes;
    return setrlimit(RLIMIT_MEMLOCK, &lim) == 0;
}

static uint64_t hard_memlock() {
    struct rlimit lim;
    if (getrlimit(RLIMIT_MEMLOCK, &lim) != 0) {
        return 0;
    }
    return lim.rlim_max == RLIM_INFINITY ? UINT64_MAX : (uint64_t) lim.rlim_max;
}

// what a child reports, one line each: "ok <check>", "fail <check>", "skip <reason>", "info <text>"
struct child_out {
    std::string text;

    bool check(const std::string & name, bool cond, const std::string & detail = "") {
        text += (cond ? "ok " : "fail ") + name + (cond || detail.empty() ? "" : " (" + detail + ")") + "\n";
        return cond;
    }
    void skip(const std::string & reason) { text += "skip " + reason + "\n"; }
    void info(const std::string & msg)    { text += "info " + msg + "\n"; }
};

static void run_in_child(testing & t, const std::function<void(child_out &)> & fn) {
    int fds[2];
    if (!t.assert_true("pipe", pipe(fds) == 0)) {
        return;
    }
    t.out.flush();
    fflush(stdout);
    fflush(stderr);
    const pid_t pid = fork();
    if (pid == 0) {
        close(fds[0]);
        child_out out;
        fn(out);
        size_t off = 0;
        while (off < out.text.size()) {
            const ssize_t n = write(fds[1], out.text.data() + off, out.text.size() - off);
            if (n <= 0) {
                break;
            }
            off += (size_t) n;
        }
        close(fds[1]);
        _exit(0);
    }
    close(fds[1]);
    if (!t.assert_true("fork", pid > 0)) {
        close(fds[0]);
        return;
    }
    std::string res;
    char buf[4096];
    ssize_t n;
    while ((n = read(fds[0], buf, sizeof(buf))) > 0) {
        res.append(buf, (size_t) n);
    }
    close(fds[0]);
    int status = 0;
    waitpid(pid, &status, 0);
    t.assert_true("the child exits normally", WIFEXITED(status) && WEXITSTATUS(status) == 0);

    size_t pos = 0;
    while (pos < res.size()) {
        size_t end = res.find('\n', pos);
        if (end == std::string::npos) {
            end = res.size();
        }
        const std::string line = res.substr(pos, end - pos);
        pos = end + 1;
        if (line.rfind("ok ", 0) == 0) {
            t.assert_true(line.substr(3), true);
        } else if (line.rfind("fail ", 0) == 0) {
            t.assert_true(line.substr(5), false);
        } else if (line.rfind("skip ", 0) == 0) {
            t.skip(line.substr(5));
        } else if (line.rfind("info ", 0) == 0) {
            t.out << t.indent() << "  " << line.substr(5) << "\n";
        }
    }
}

// anonymous private pages, all of them resident
static uint8_t * map_anon(size_t size) {
    void * p = mmap(nullptr, size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED) {
        return nullptr;
    }
    memset(p, 1, size);
    return (uint8_t *) p;
}

static void check_mlock_range_args(child_out & out) {
    const long base = vmlck_kb();
    const size_t page = (size_t) sysconf(_SC_PAGESIZE);
    uint8_t * p = map_anon(page);
    if (!out.check("map a page", p != nullptr)) {
        return;
    }
    llama_mlock_range r;
    int err = 0;
    out.check("null address is refused", !r.lock(nullptr, page, err) && err == EINVAL && r.size() == 0);
    err = 0;
    out.check("empty range is refused", !r.lock(p, 0, err) && err == EINVAL && r.size() == 0);
    err = 0;
    out.check("a range whose end wraps around is refused", !r.lock((const void *) (UINTPTR_MAX - 100), 200, err) && err == EINVAL);
    err = 0;
    out.check("a range whose page ceiling wraps around is refused", !r.lock((const void *) (UINTPTR_MAX - 100), 50, err) && err == EINVAL);
    out.check("nothing locked", vmlck_kb() == base, std::to_string(vmlck_kb()) + " kB, before " + std::to_string(base) + " kB");
    munmap(p, page);
}

static void check_mlock_range_limit(child_out & out) {
    if (mlock_without_limit()) {
        out.skip("root or CAP_IPC_LOCK: RLIMIT_MEMLOCK does not apply");
        return;
    }
    const long base = vmlck_kb();
    const uint64_t MiB = 1024*1024;

    // the format of the limit in the warning: no "0 MiB" for a limit below 1 MiB
    const uint64_t hard = hard_memlock();
    for (const auto & [bytes, want] : std::vector<std::pair<uint64_t, std::string>> {
            { 0, "0 bytes" }, { 64*1024, "64 KiB" }, { 1536*1024, "1.50 MiB" }, { 8*MiB, "8 MiB" } }) {
        if (bytes <= hard && set_soft_memlock(bytes)) {
            out.check("RLIMIT_MEMLOCK " + std::to_string(bytes) + " reads " + want, llama_mlock_limit_str() == want, llama_mlock_limit_str());
        }
    }

    // limit 0 (EPERM, or ENOMEM): nothing is locked
    {
        uint8_t * p = map_anon(MiB);
        if (out.check("map 1 MiB", p != nullptr) && out.check("set the soft limit to 0", set_soft_memlock(0))) {
            llama_mlock_range r;
            int err = 0;
            const bool ok = r.lock(p, MiB, err);
            out.check("limit 0: the lock fails", !ok && (err == EPERM || err == ENOMEM), "err " + std::to_string(err));
            out.check("limit 0: nothing locked", r.size() == 0 && vmlck_kb() == base, std::to_string(vmlck_kb()) + " kB");
        }
        if (p) {
            munmap(p, MiB);
        }
    }

    // the limit of the service before the drop-in (8 MiB), or the hard limit if it is lower: a larger range fails as a whole
    const uint64_t limit = std::min<uint64_t>(8*MiB, hard);
    if (!out.check("set the soft limit to " + std::to_string(limit), set_soft_memlock(limit))) {
        return;
    }
    const size_t size = (size_t) (limit + MiB);
    uint8_t * p = map_anon(size);
    if (out.check("map limit + 1 MiB", p != nullptr)) {
        llama_mlock_range r;
        int err = 0;
        const bool ok = r.lock(p, size, err);
        out.check("over the limit: the lock fails with ENOMEM", !ok && err == ENOMEM, "err " + std::to_string(err));
        out.check("over the limit: nothing locked", r.size() == 0 && vmlck_kb() == base, std::to_string(vmlck_kb()) + " kB");
        munmap(p, size);
    }
}

static void check_mlock_range_lock(child_out & out) {
    const uint64_t MiB = 1024*1024;
    if (!mlock_without_limit() && hard_memlock() < 4*MiB) {
        out.skip("the hard RLIMIT_MEMLOCK is below 4 MiB");
        return;
    }
    if (!mlock_without_limit()) {
        set_soft_memlock(std::min<uint64_t>(8*MiB, hard_memlock()));
    }
    const long   base = vmlck_kb();
    const size_t page = (size_t) sysconf(_SC_PAGESIZE);
    const size_t size = 2*MiB;
    uint8_t * p = map_anon(size);
    if (!out.check("map 2 MiB", p != nullptr)) {
        return;
    }
    {
        llama_mlock_range r;
        int err = 0;
        // an unaligned start and a size that is no page multiple: the range is rounded out to whole pages
        const size_t want = ((16 + MiB + 100 + page - 1)/page)*page;
        out.check("lock 1 MiB + 100 bytes at an offset of 16 bytes", r.lock(p + 16, MiB + 100, err), "err " + std::to_string(err));
        out.check("the locked range starts at the page of the start", r.addr() == p);
        out.check("the locked range is rounded out to pages", r.size() == want, std::to_string(r.size()));
        out.check("VmLck grows by the locked range", vmlck_kb() - base == (long) (want/1024), std::to_string(vmlck_kb() - base) + " kB");
        r.unlock();
        out.check("unlock: back to the baseline", r.size() == 0 && vmlck_kb() == base, std::to_string(vmlck_kb() - base) + " kB");

        out.check("lock again", r.lock(p + 16, MiB, err));
        // a second lock() unlocks the first range
        out.check("lock another range", r.lock(p + 3*page + 5, 10, err) && r.size() == page && r.addr() == p + 3*page);
        out.check("the first range is unlocked", vmlck_kb() - base == (long) (page/1024), std::to_string(vmlck_kb() - base) + " kB");
    }
    out.check("the destructor unlocks", vmlck_kb() == base, std::to_string(vmlck_kb() - base) + " kB");
    munmap(p, size);
}

// a hole in the range: Linux locks the VMAs before the hole and then fails; lock() must undo that
static void check_mlock_range_hole(child_out & out) {
    const long   base = vmlck_kb();
    const size_t page = (size_t) sysconf(_SC_PAGESIZE);
    uint8_t * p = map_anon(3*page);
    if (!out.check("map 3 pages", p != nullptr)) {
        return;
    }
    out.check("unmap the middle page", munmap(p + page, page) == 0);

    // the kernel behaviour that the undo is for (informative: a kernel that locks nothing here needs no undo)
    if (mlock(p, 3*page) != 0) {
        out.info("a raw mlock over the hole fails with errno " + std::to_string(errno) + " and leaves " +
            std::to_string(vmlck_kb() - base) + " kB locked");
        munlock(p, 3*page);
    }
    out.check("the raw lock is cleaned up", vmlck_kb() == base, std::to_string(vmlck_kb() - base) + " kB");

    llama_mlock_range r;
    int err = 0;
    const bool ok = r.lock(p, 3*page, err);
    out.check("lock over a hole fails with ENOMEM", !ok && err == ENOMEM, "err " + std::to_string(err));
    out.check("lock over a hole leaves nothing locked", r.size() == 0 && vmlck_kb() == base, std::to_string(vmlck_kb() - base) + " kB");
    munmap(p, page);
    munmap(p + 2*page, page);
}

static int n_log_warn = 0;

static void count_log_warn(ggml_log_level level, const char *, void *) {
    n_log_warn += level == GGML_LOG_LEVEL_WARN;
}

// llama_mlock (the locks of the load mode mlock): the destructor unlocks, also a range that the loader partly unmapped
static void check_mlock_unlock(child_out & out) {
    const uint64_t MiB = 1024*1024;
    if (!mlock_without_limit() && hard_memlock() < 4*MiB) {
        out.skip("the hard RLIMIT_MEMLOCK is below 4 MiB");
        return;
    }
    if (!mlock_without_limit()) {
        set_soft_memlock(std::min<uint64_t>(8*MiB, hard_memlock()));
    }
    llama_log_set(count_log_warn, nullptr);

    const long   base = vmlck_kb();
    const size_t size = 2*MiB;
    uint8_t * p = map_anon(size);
    if (!out.check("map 2 MiB", p != nullptr)) {
        return;
    }
    {
        llama_mlock lock;
        lock.init(p);
        lock.grow_to(MiB);
        out.check("grow_to locks the range", vmlck_kb() - base == (long) (MiB/1024), std::to_string(vmlck_kb() - base) + " kB");
        lock.grow_to(size);
        out.check("grow_to locks the rest", vmlck_kb() - base == (long) (size/1024), std::to_string(vmlck_kb() - base) + " kB");
    }
    out.check("the destructor unlocks", vmlck_kb() == base, std::to_string(vmlck_kb() - base) + " kB");

    // the loader unmaps the parts of a file mapping that hold no CPU tensor while the lock of the mapping lives
    {
        llama_mlock lock;
        lock.init(p);
        lock.grow_to(size);
        out.check("unmap the first half of the locked range", munmap(p, MiB) == 0);
    }
    out.check("the destructor of a partly unmapped range does not warn", n_log_warn == 0, std::to_string(n_log_warn) + " warnings");
    munmap(p + MiB, MiB);
    out.check("nothing stays locked after the unmap", vmlck_kb() == base, std::to_string(vmlck_kb() - base) + " kB");
    llama_log_set(nullptr, nullptr);
}

// host.prefetch_batch: llama_prefetch gives the merged page ranges of a lazily mapped region to process_madvise(MADV_WILLNEED) in
// calls of up to IOV_MAX ranges. The kperf table reads the environment once and the fallback state is static: one child per case.
#if defined(SYS_process_madvise) && defined(SYS_pidfd_open) && !defined(__ANDROID__)
#define TEST_PREFETCH_BATCH
#endif

#ifdef TEST_PREFETCH_BATCH
static void prefetch_log_cb(ggml_log_level level, const char * text, void * user_data) {
    (void) level;
    if (std::strstr(text, "HOST_PREFETCH_BATCH_") != nullptr) {
        static_cast<std::vector<std::string> *>(user_data)->push_back(text);
    }
}

// the system call nr returns ENOSYS from now on in this process (seccomp; false where the filter cannot be set)
static bool deny_syscall(long nr) {
#if defined(__x86_64__) || defined(__aarch64__)
#if defined(__x86_64__)
    const uint32_t arch = AUDIT_ARCH_X86_64;
#else
    const uint32_t arch = AUDIT_ARCH_AARCH64;
#endif
    struct sock_filter f[] = {
        BPF_STMT(BPF_LD  | BPF_W   | BPF_ABS, offsetof(struct seccomp_data, arch)),
        BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K,   arch, 1, 0),
        BPF_STMT(BPF_RET | BPF_K,             SECCOMP_RET_ALLOW),
        BPF_STMT(BPF_LD  | BPF_W   | BPF_ABS, offsetof(struct seccomp_data, nr)),
        BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K,   (uint32_t) nr, 0, 1),
        BPF_STMT(BPF_RET | BPF_K,             SECCOMP_RET_ERRNO | (ENOSYS & SECCOMP_RET_DATA)),
        BPF_STMT(BPF_RET | BPF_K,             SECCOMP_RET_ALLOW),
    };
    struct sock_fprog prog = { (unsigned short) (sizeof(f) / sizeof(f[0])), f };
    return prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) == 0 && prctl(PR_SET_SECCOMP, SECCOMP_MODE_FILTER, &prog) == 0;
#else
    (void) nr;
    return false;
#endif
}

struct prefetch_case {
    const char * name;
    const char * on;        // GGML_KPERF_ON, nullptr: unset
    const char * off;       // GGML_KPERF_OFF, nullptr: unset
    bool         device;    // ggml_kperf_set_device_ok (the gfx1103 device rule of the entry)
    bool         batch;     // the entry runs (else: no line)
    long         deny;      // a system call that returns ENOSYS, 0: none
    size_t       n_ranges;  // separate page ranges; 1 also adds a range in the same page and one next to it (they merge)
};

// what the kernel does with the calls of the entry, outside of llama_prefetch: 'h' both work, 'm' process_madvise is refused
// (the entry falls back after its first call), 'n' pidfd_open is refused (the entry makes no call)
static char prefetch_kernel_support(const void * addr, size_t page) {
    const int pidfd = (int) syscall(SYS_pidfd_open, getpid(), 0u);
    if (pidfd < 0) {
        return 'n';
    }
    struct iovec iov = { const_cast<void *>(addr), page };
    const ssize_t ret = syscall(SYS_process_madvise, pidfd, &iov, 1, MADV_WILLNEED, 0u);
    close(pidfd);
    return ret == (ssize_t) page ? 'h' : 'm';
}

static void check_prefetch_batch(child_out & out, const std::filesystem::path & path, const prefetch_case & pc) {
    for (const auto & [var, value] : { std::make_pair("GGML_KPERF_ON", pc.on), std::make_pair("GGML_KPERF_OFF", pc.off) }) {
        if (value) {
            setenv(var, value, 1);
        } else {
            unsetenv(var);
        }
    }
    setenv("GGML_KPERF_TRACE", "host.prefetch_batch", 1);
    ggml_kperf_set_device_ok(pc.device);
    if (!out.check(std::string(pc.name) + ": the kperf table reads the environment of this case", ggml_kperf_trace(GGML_KPERF_HOST_PREFETCH_BATCH))) {
        return;
    }
    out.check(std::string(pc.name) + ": host.prefetch_batch is " + (pc.batch ? "on" : "off"), ggml_kperf_on(GGML_KPERF_HOST_PREFETCH_BATCH) == pc.batch);

    std::vector<std::string> lines;
    llama_log_set(prefetch_log_cb, &lines);

    llama_file file(path.string().c_str(), "rb");
    // the whole file is a lazy range: no MAP_POPULATE, no POSIX_MADV_WILLNEED
    llama_mmap mapping(&file, 0, false, { { 0, file.size() } });
    const auto * data = static_cast<const uint8_t *>(mapping.addr());
    const size_t page = (size_t) sysconf(_SC_PAGESIZE);

    char support = prefetch_kernel_support(data, page);
    if (pc.deny != 0) {
        if (!deny_syscall(pc.deny)) {
            out.skip(std::string(pc.name) + ": no seccomp filter in this process");
            return;
        }
        support = pc.deny == SYS_pidfd_open || support == 'n' ? 'n' : 'm';
    }
    out.info(std::string(pc.name) + ": kernel support " + (support == 'h' ? "pidfd_open and process_madvise" :
        support == 'm' ? "pidfd_open, no process_madvise" : "no pidfd_open"));

    // n separate ranges, 2 pages apart (an unaligned start and an end in the next page), and two that the entry skips
    llama_memory_ranges mr;
    std::vector<std::pair<size_t, size_t>> want;
    for (size_t i = 0; i < pc.n_ranges; ++i) {
        const size_t off = (3*i + 1)*page + 123;
        want.emplace_back(off, page);
        mr.push_back({ data + off, page });
    }
    if (pc.n_ranges == 1) {
        mr.push_back({ data + 2*page + 7, 9 });  // the same pages as the first range
        mr.push_back({ data + 3*page, page });   // the page right behind it
    }
    mr.push_back({ nullptr, page });
    mr.push_back({ data, 0 });
    llama_prefetch(mr);

    bool data_ok = true;
    for (const auto & [off, size] : want) {
        data_ok = data_ok && matches(data + off, off, size);
    }
    out.check(std::string(pc.name) + ": the prefetched ranges read the bytes of the file", data_ok);

    // ranges after merging; the ones of a case with more than IOV_MAX ranges take more than one call
    const size_t n = pc.n_ranges;
#ifdef IOV_MAX
    const size_t n_calls = (n + IOV_MAX - 1) / IOV_MAX;
#else
    const size_t n_calls = (n + 1023) / 1024;
#endif
    std::string want_line;
    if (pc.batch && n > 1) {
        if (support == 'h') {
            want_line = "HOST_PREFETCH_BATCH_HIT ranges " + std::to_string(n) + " of " + std::to_string(n) + ", calls " + std::to_string(n_calls) + "\n";
        } else if (support == 'm') {
            want_line = "HOST_PREFETCH_BATCH_MISS process_madvise covered no range, " + std::to_string(n) + " ranges by madvise\n";
        }
    }
    const std::string got = lines.empty() ? "no line" : lines[0];
    out.check(std::string(pc.name) + ": the trace is " + (want_line.empty() ? "no line" : want_line.substr(0, want_line.size() - 1)),
        want_line.empty() ? lines.empty() : (lines.size() == 1 && lines[0] == want_line), got);

    // after a refused process_madvise the process stays with madvise: a second call has no line
    if (support == 'm' && pc.batch && n > 1) {
        lines.clear();
        llama_prefetch(mr);
        out.check(std::string(pc.name) + ": after the fallback a second call stays with madvise (no line)", lines.empty(),
            lines.empty() ? "" : lines[0]);
    }
    llama_log_set(nullptr, nullptr);
}

static const prefetch_case prefetch_cases[] = {
    { "device",       nullptr,               nullptr,               true,  true,  0,                   5    },
    { "kperf-on",     "host.prefetch_batch", nullptr,               false, true,  0,                   5    },
    { "no-device",    nullptr,               nullptr,               false, false, 0,                   5    },
    { "off",          nullptr,               "host.prefetch_batch", true,  false, 0,                   5    },
    { "merged",       nullptr,               nullptr,               true,  true,  0,                   1    },
    { "iov-max",      nullptr,               nullptr,               true,  true,  0,                   1500 },
    { "no-pmadvise",  nullptr,               nullptr,               true,  true,  SYS_process_madvise, 5    },
    { "no-pidfd",     nullptr,               nullptr,               true,  true,  SYS_pidfd_open,      5    },
};
#endif // TEST_PREFETCH_BATCH
#endif

int main() {
    testing t;
    temporary_file test_file;
    t.test("test_pattern", [&] (testing & t) { check_test_pattern(t); });
    t.test("write_test_file", [&] (testing &) { write_test_file(test_file.path); });

    t.test("llama_file.buffered", [&] (testing & t) { check_file(t, test_file.path, false); });
    t.test("llama_file.direct", [&] (testing & t) { check_file(t, test_file.path, true); });
    t.test("llama_file.direct_fallback", [&] (testing & t) { check_direct_io_fallback(t, test_file.path); });
    t.test("llama_mmap", [&] (testing & t) { check_mmap(t, test_file.path); });
#if defined(__linux__)
    t.test("llama_mlock_range.args",  [&] (testing & t) { run_in_child(t, check_mlock_range_args); });
    t.test("llama_mlock_range.limit", [&] (testing & t) { run_in_child(t, check_mlock_range_limit); });
    t.test("llama_mlock_range.lock",  [&] (testing & t) { run_in_child(t, check_mlock_range_lock); });
    t.test("llama_mlock_range.hole",  [&] (testing & t) { run_in_child(t, check_mlock_range_hole); });
    t.test("llama_mlock.unlock",      [&] (testing & t) { run_in_child(t, check_mlock_unlock); });
#ifdef TEST_PREFETCH_BATCH
    for (const prefetch_case & pc : prefetch_cases) {
        t.test(std::string("llama_prefetch.") + pc.name, [&] (testing & t) {
            run_in_child(t, [&] (child_out & out) { check_prefetch_batch(out, test_file.path, pc); });
        });
    }
#endif
#endif
    return t.summary();
}
