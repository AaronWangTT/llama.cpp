#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>
#include <cstdio>

// staging buffer size for direct I/O reads, 64MB works well for NVMe drives
#define LLAMA_DIRECT_IO_BUFFER_SIZE (64 * 1024 * 1024)

struct llama_file;
struct llama_mmap;
struct llama_mlock;

using llama_files  = std::vector<std::unique_ptr<llama_file>>;
using llama_mmaps  = std::vector<std::unique_ptr<llama_mmap>>;
using llama_mlocks = std::vector<std::unique_ptr<llama_mlock>>;

struct llama_file {
    llama_file(const char * fname, const char * mode, bool use_direct_io = false);
    llama_file(FILE * file);
    ~llama_file();

    size_t tell() const;
    size_t size() const;

    int file_id() const; // fileno overload

    void seek(size_t offset, int whence) const;

    void read_raw(void * ptr, size_t len);
    void read_raw_unsafe(void * ptr, size_t len);
    void read_aligned_chunk(void * dest, size_t size);
    uint32_t read_u32();

    void write_raw(const void * ptr, size_t len) const;
    void write_u32(uint32_t val) const;

    size_t read_alignment() const;
    bool has_direct_io() const;
private:
    struct impl;
    std::unique_ptr<impl> pimpl;
};

struct llama_mmap {
    // list of [first, last) byte ranges within a file
    using ranges = std::vector<std::pair<size_t, size_t>>;

    llama_mmap(const llama_mmap &) = delete;
    llama_mmap(struct llama_file * file, size_t prefetch = (size_t) -1, bool numa = false,
               const ranges & lazy_ranges = {});
    ~llama_mmap();

    size_t size() const;
    void * addr() const;

    void unmap_fragment(size_t first, size_t last);

    // the data of [first, last) was copied out: drop it from this mapping and from the page cache of the file (fd), Linux only
    // returns the bytes advised (the whole pages inside the range)
    size_t release_copied(int fd, size_t first, size_t last);

    static const bool SUPPORTED;

private:
    struct impl;
    std::unique_ptr<impl> pimpl;
};

struct llama_mlock {
    llama_mlock();
    ~llama_mlock();

    void init(void * ptr);
    void grow_to(size_t target_size);

    static const bool SUPPORTED;

private:
    struct impl;
    std::unique_ptr<impl> pimpl;
};

// locks [addr, addr + size) in RAM, rounded out to whole pages; all or nothing; unlocked by unlock() or the destructor
// Linux only (elsewhere lock() fails with ENOSYS). The range must not hold pages that another lock owns: munlock does not count locks
struct llama_mlock_range {
    llama_mlock_range() = default;
    ~llama_mlock_range();

    // the destructor unlocks: one owner per locked range
    llama_mlock_range(const llama_mlock_range &) = delete;
    llama_mlock_range & operator=(const llama_mlock_range &) = delete;
    llama_mlock_range(llama_mlock_range &&) = delete;
    llama_mlock_range & operator=(llama_mlock_range &&) = delete;

    // unlocks a range locked before, then locks the new one
    // false: nothing of the range stays locked, err = the errno of the failure (EINVAL for a null, empty or wrapping range)
    bool lock(const void * addr, size_t size, int & err);
    void unlock();

    const void * addr() const { return locked_addr; }
    size_t       size() const { return locked_size; } // locked bytes (whole pages), 0 if none

private:
    void * locked_addr = nullptr;
    size_t locked_size = 0;
};

// the soft RLIMIT_MEMLOCK of the process for messages: "8 MiB", "64 KiB", "unlimited", "unknown" where there is none
std::string llama_mlock_limit_str();

struct llama_memory_range {
    const void * addr;
    size_t size;
};

using llama_memory_ranges = std::vector<llama_memory_range>;

// Prefetch the host pages covering these memory ranges.
void llama_prefetch(llama_memory_ranges mr);
