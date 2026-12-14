// Host test of find_loaded_module / sha256_of_fd (tests/hip-memcpy-2d-module.h), the check hip-memcpy-2d makes before its first graph,
// on synthetic /proc/<pid>/maps text over real files in a temporary directory: one file in several segments is found and hashed from
// the opened fd; a deleted mapping, two different files, a file at the path that is not the mapped one (replaced), a path that does not
// exist and no mapping at all are not unique. fd_path gives the path of an open file and refuses one that fills its whole buffer.
#include "hip-memcpy-2d-module.h"

#include <cstdio>
#include <cstdlib>
#include <string>

#include <unistd.h>

static int n_checks = 0, n_failed = 0;

static void check(bool ok, const char * what, const std::string & detail = "") {
    n_checks++;
    n_failed += !ok;
    printf("%s %s%s%s\n", ok ? "PASS" : "FAIL", what, detail.empty() ? "" : ": ", detail.c_str());
}

static void write_file(const std::string & path, const std::string & data) {
    FILE * f = fopen(path.c_str(), "wb");
    fwrite(data.data(), 1, data.size(), f);
    fclose(f);
}

static std::string line(const std::string & path, int seg) {
    struct stat st;
    unsigned long long ino = 0;
    unsigned mj = 0, mn = 0;
    if (stat(path.c_str(), &st) == 0) {
        ino = st.st_ino;
        mj  = major(st.st_dev);
        mn  = minor(st.st_dev);
    }
    char buf[512];
    snprintf(buf, sizeof(buf), "7f%02d00000000-7f%02d00001000 r-xp %08x %02x:%02x %llu                       %s\n", seg, seg, seg * 4096, mj, mn, ino,
        path.c_str());
    return buf;
}

static std::string line_ino(const std::string & path, const std::string & ino_of) {
    struct stat st;
    stat(ino_of.c_str(), &st);
    char buf[512];
    snprintf(buf, sizeof(buf), "7f0000000000-7f0000001000 r-xp 00000000 %02x:%02x %llu   %s\n", major(st.st_dev), minor(st.st_dev),
        (unsigned long long) st.st_ino, path.c_str());
    return buf;
}

int main() {
    char tmpl[] = "/tmp/test-hip-memcpy-2d-module-XXXXXX";
    if (!mkdtemp(tmpl)) {
        printf("FAIL: no temporary directory\n");
        return 1;
    }
    const std::string dir = tmpl;
    const std::string a   = dir + "/libggml-hip.so.1.1.1";
    const std::string b   = dir + "/sub dir/libggml-hip.so";
    const std::string o   = dir + "/libggml-base.so";
    const std::string x   = dir + "/libggml-hipx.so";
    const std::string data_a = std::string(3 << 20, 'a') + "end of a";
    write_file(a, data_a);
    mkdir((dir + "/sub dir").c_str(), 0700);
    write_file(b, "another libggml-hip.so");
    write_file(o, "base");
    write_file(x, "not the name");

    sha256_t ctx;
    sha256_init(&ctx);
    sha256_update(&ctx, (const unsigned char *) data_a.data(), data_a.size());
    unsigned char dig[SHA256_DIGEST_SIZE];
    sha256_final(&ctx, dig);
    std::string want;
    for (unsigned char c : dig) {
        static const char hex[] = "0123456789abcdef";
        want += hex[c >> 4];
        want += hex[c & 0xf];
    }

    const std::string base_maps = line(o, 1) + line(x, 2) + "7fff00000000-7fff00021000 rw-p 00000000 00:00 0                          [stack]\n";

    {
        loaded_module m = find_loaded_module(base_maps + line(a, 3) + line(a, 4) + line(a, 5), "libggml-hip.so");
        const std::string sha = m.ok ? sha256_of_fd(m.fd) : "";
        check(m.ok && m.path == a, "one file in three segments is unique", m.why);
        check(sha == want, "the digest comes from the opened fd", sha);
        if (m.fd >= 0) close(m.fd);
    }
    {
        loaded_module m = find_loaded_module(base_maps + line(b, 3), "libggml-hip.so");
        check(m.ok && m.path == b, "a path with a space and the exact name", m.why);
        if (m.fd >= 0) close(m.fd);
    }
    {
        loaded_module m = find_loaded_module(base_maps + line(a, 3) + line(a, 4).substr(0, line(a, 4).size() - 1) + " (deleted)\n", "libggml-hip.so");
        check(!m.ok && m.why.find("deleted") != std::string::npos, "a deleted mapping of the same file", m.why);
    }
    {
        loaded_module m = find_loaded_module(base_maps + line(a, 3) + line(b, 4), "libggml-hip.so");
        check(!m.ok && m.why.find("2 different files") != std::string::npos, "two different files", m.why);
    }
    {
        loaded_module m = find_loaded_module(base_maps + line_ino(a, b), "libggml-hip.so");
        check(!m.ok && m.why.find("not the mapped one") != std::string::npos, "the file at the path is not the mapped one", m.why);
    }
    {
        loaded_module m = find_loaded_module(base_maps + line_ino(dir + "/gone/libggml-hip.so", a), "libggml-hip.so");
        check(!m.ok && m.why.find("cannot open") != std::string::npos, "a path that does not exist", m.why);
    }
    {
        loaded_module m = find_loaded_module(base_maps, "libggml-hip.so");
        check(!m.ok && m.why.find("no mapping") != std::string::npos, "no mapping (a similar name does not count)", m.why);
    }
    {
        char real[PATH_MAX];
        const std::string a_real = realpath(a.c_str(), real) ? real : "";
        const int fd = open(a.c_str(), O_RDONLY | O_CLOEXEC);
        std::string p, q, r;
        check(fd >= 0 && !a_real.empty() && fd_path(fd, p) && p == a_real, "fd_path gives the path of the opened file", p);
        check(fd >= 0 && !a_real.empty() && !fd_path(fd, q, a_real.size()), "fd_path refuses a path that fills the whole buffer (it may be cut off)", q);
        check(fd >= 0 && !a_real.empty() && fd_path(fd, r, a_real.size() + 1) && r == a_real, "one byte more holds the whole path", r);
        if (fd >= 0) close(fd);
    }

    unlink(a.c_str());
    unlink(b.c_str());
    unlink(o.c_str());
    unlink(x.c_str());
    rmdir((dir + "/sub dir").c_str());
    rmdir(dir.c_str());
    printf("test-hip-memcpy-2d-module: %d checks, %d failed\n", n_checks, n_failed);
    return n_failed == 0 ? 0 : 1;
}
