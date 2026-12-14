#pragma once

// The one loaded copy of a library, from the text of /proc/<pid>/maps (used by the hip-memcpy fixtures through hip-fixture.h, tested on the host by
// test-hip-memcpy-2d-module). Every mapping whose file name is NAME or NAME.<suffix> counts; the segments of one file (same dev and
// inode) are one file. Not unique: no such mapping, a deleted mapping, several files, or a file at the path that cannot be opened or
// is not the mapped one (dev / inode from fstat of the opened fd). The digest is taken from that same fd.

extern "C" {
#include "hash/sha256/sha256.h"
}

#include <climits>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include <fcntl.h>
#include <sys/stat.h>
#include <sys/sysmacros.h>
#include <unistd.h>

struct loaded_module {
    bool        ok = false; // exactly one file, not deleted, opened, and its dev / inode are the mapped ones
    std::string why;        // the reason when not ok
    std::string path;       // path of the mapping
    int         fd = -1;    // the opened file (the caller closes it)
};

static loaded_module find_loaded_module(const std::string & maps, const std::string & name) {
    struct entry {
        unsigned           dev_major, dev_minor;
        unsigned long long inode;
        std::string        path;
    };
    std::vector<entry> files;
    bool deleted = false;
    size_t pos = 0;
    while (pos < maps.size()) {
        size_t end = maps.find('\n', pos);
        if (end == std::string::npos) {
            end = maps.size();
        }
        const std::string line = maps.substr(pos, end - pos);
        pos = end + 1;
        unsigned dev_major = 0, dev_minor = 0;
        unsigned long long inode = 0;
        int n = 0;
        if (sscanf(line.c_str(), "%*s %*s %*s %x:%x %llu %n", &dev_major, &dev_minor, &inode, &n) != 3 || n <= 0 || (size_t) n >= line.size()) {
            continue;
        }
        std::string path = line.substr(n);
        const bool del = path.size() > 10 && path.compare(path.size() - 10, 10, " (deleted)") == 0;
        if (del) {
            path.resize(path.size() - 10);
        }
        const std::string base = path.substr(path.rfind('/') + 1);
        if (base != name && base.compare(0, name.size() + 1, name + ".") != 0) {
            continue;
        }
        deleted |= del;
        bool known = false;
        for (const entry & e : files) {
            known |= e.dev_major == dev_major && e.dev_minor == dev_minor && e.inode == inode;
        }
        if (!known) {
            files.push_back({ dev_major, dev_minor, inode, path });
        }
    }
    loaded_module res;
    if (files.empty()) {
        res.why = "no mapping of " + name;
        return res;
    }
    if (deleted) {
        res.why = "a deleted mapping of " + name;
        return res;
    }
    if (files.size() != 1) {
        res.why = std::to_string(files.size()) + " different files mapped as " + name;
        return res;
    }
    const entry & e = files[0];
    res.path = e.path;
    const int fd = open(e.path.c_str(), O_RDONLY | O_CLOEXEC);
    struct stat st;
    if (fd < 0 || fstat(fd, &st) != 0 || !S_ISREG(st.st_mode)) {
        res.why = "cannot open " + e.path + " as a regular file";
        if (fd >= 0) {
            close(fd);
        }
        return res;
    }
    if (major(st.st_dev) != e.dev_major || minor(st.st_dev) != e.dev_minor || (unsigned long long) st.st_ino != e.inode) {
        res.why = "the file at " + e.path + " is not the mapped one (dev / inode differ)";
        close(fd);
        return res;
    }
    res.ok = true;
    res.fd = fd;
    return res;
}

// the path of an open file (/proc/self/fd); false when readlink fails, the path is not absolute, or it fills the whole buffer of cap
// bytes (it may be cut off)
static bool fd_path(int fd, std::string & out, size_t cap = PATH_MAX) {
    std::vector<char> buf(cap);
    const ssize_t n = readlink(("/proc/self/fd/" + std::to_string(fd)).c_str(), buf.data(), buf.size());
    if (n <= 0 || (size_t) n >= buf.size() || buf[0] != '/') {
        return false;
    }
    out.assign(buf.data(), (size_t) n);
    return true;
}

// SHA-256 of an open file from its start, lowercase hex; empty on a read error
static std::string sha256_of_fd(int fd) {
    sha256_t ctx;
    sha256_init(&ctx);
    std::vector<unsigned char> buf(1 << 20);
    off_t off = 0;
    for (;;) {
        const ssize_t n = pread(fd, buf.data(), buf.size(), off);
        if (n < 0) {
            return "";
        }
        if (n == 0) {
            break;
        }
        sha256_update(&ctx, buf.data(), (size_t) n);
        off += n;
    }
    unsigned char digest[SHA256_DIGEST_SIZE];
    sha256_final(&ctx, digest);
    static const char hex[] = "0123456789abcdef";
    std::string out;
    for (unsigned char c : digest) {
        out += hex[c >> 4];
        out += hex[c & 0xf];
    }
    return out;
}
