// llama-mtp-graft on small generated GGUF files: the files it writes, the links to the other shards of a split model and the cases it refuses.
// One case has an MTP tensor of 64 MiB + 64 KiB (F32): the copy of a tensor and the float compare of --keep-base then take more than one
// chunk of 64 MiB (about 330 MB of files are written and removed in the work directory).
//
//   test-mtp-graft LLAMA_MTP_GRAFT WORK_DIR
//
// The cases on another filesystem (a symbolic link in auto mode, a hard link refused) run when the temporary directory (TMPDIR) is on
// another filesystem than WORK_DIR.
#include "ggml.h"
#include "gguf.h"

#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <system_error>
#include <vector>

#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

namespace fs = std::filesystem;

static int n_fail = 0;

static bool check(bool ok, const std::string & what) {
    printf("%s: %s\n", ok ? "OK  " : "FAIL", what.c_str());
    n_fail += !ok;
    return ok;
}

struct tensor_spec {
    std::string name;
    int64_t     ne0;
    int64_t     ne1;
    float       seed; // value i is seed + (i % 1021) * 0.25
    float       last = 0.0f; // added to the last value
};

// a GGUF file with F32 tensors; split_no >= 0: shard split_no of split_count
static void write_gguf(const fs::path & path, int64_t n_block, const std::vector<tensor_spec> & tensors, int split_no = -1, int split_count = 0,
        int split_tensors = 0) {
    size_t data_size = 0;
    for (const auto & t : tensors) {
        data_size += ggml_row_size(GGML_TYPE_F32, t.ne0) * t.ne1 + ggml_tensor_overhead();
    }
    ggml_init_params ip = { data_size + ggml_tensor_overhead() * 4, nullptr, false };
    ggml_context * ctx = ggml_init(ip);
    gguf_context * g = gguf_init_empty();
    gguf_set_val_str(g, "general.architecture", "testarch");
    gguf_set_val_u32(g, "testarch.block_count", (uint32_t) n_block);
    gguf_set_val_u32(g, "testarch.nextn_predict_layers", 1);
    if (split_no >= 0) {
        gguf_set_val_u16(g, "split.no", (uint16_t) split_no);
        gguf_set_val_u16(g, "split.count", (uint16_t) split_count);
        gguf_set_val_i32(g, "split.tensors.count", split_tensors);
    }
    for (const auto & t : tensors) {
        ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, t.ne0, t.ne1);
        ggml_set_name(x, t.name.c_str());
        float * d = (float *) x->data;
        for (int64_t i = 0; i < t.ne0 * t.ne1; i++) {
            d[i] = t.seed + (float) (i % 1021) * 0.25f;
        }
        d[t.ne0 * t.ne1 - 1] += t.last;
        gguf_add_tensor(g, x);
    }
    if (!gguf_write_to_file(g, path.string().c_str(), false)) {
        fprintf(stderr, "cannot write %s\n", path.string().c_str());
        exit(2);
    }
    gguf_free(g);
    ggml_free(ctx);
}

// the bytes of a tensor of a GGUF file, empty if the file or the tensor is missing
static std::vector<uint8_t> tensor_bytes(const fs::path & path, const std::string & name) {
    ggml_context * meta = nullptr;
    gguf_context * g = gguf_init_from_file(path.string().c_str(), { true, &meta });
    std::vector<uint8_t> res;
    if (g == nullptr) {
        return res;
    }
    const int64_t id = gguf_find_tensor(g, name.c_str());
    if (id >= 0) {
        res.resize(ggml_nbytes(ggml_get_tensor(meta, name.c_str())));
        FILE * f = fopen(path.string().c_str(), "rb");
        if (f == nullptr || fseeko(f, (off_t) (gguf_get_data_offset(g) + gguf_get_tensor_offset(g, id)), SEEK_SET) != 0 ||
                fread(res.data(), 1, res.size(), f) != res.size()) {
            res.clear();
        }
        if (f) {
            fclose(f);
        }
    }
    gguf_free(g);
    ggml_free(meta);
    return res;
}

// a key of the file as text: "true" / "false" for a bool, the number for an integer, "none" if absent
static std::string key_value(const fs::path & path, const std::string & key) {
    gguf_context * g = gguf_init_from_file(path.string().c_str(), { true, nullptr });
    if (g == nullptr) {
        return "no file";
    }
    std::string res = "none";
    const int64_t id = gguf_find_key(g, key.c_str());
    if (id >= 0) {
        switch (gguf_get_kv_type(g, id)) {
            case GGUF_TYPE_BOOL:   res = gguf_get_val_bool(g, id) ? "true" : "false"; break;
            case GGUF_TYPE_UINT16: res = std::to_string(gguf_get_val_u16(g, id)); break;
            case GGUF_TYPE_UINT32: res = std::to_string(gguf_get_val_u32(g, id)); break;
            case GGUF_TYPE_INT32:  res = std::to_string(gguf_get_val_i32(g, id)); break;
            default:               res = "other type";
        }
    }
    gguf_free(g);
    return res;
}

static std::string tensor_names(const fs::path & path) {
    gguf_context * g = gguf_init_from_file(path.string().c_str(), { true, nullptr });
    std::string res;
    for (int64_t i = 0; g && i < gguf_get_n_tensors(g); i++) {
        res += std::string(res.empty() ? "" : " ") + gguf_get_tensor_name(g, i);
    }
    gguf_free(g);
    return res;
}

static bool same_device(const fs::path & a, const fs::path & b) {
    struct stat sa {};
    struct stat sb {};
    return stat(a.c_str(), &sa) == 0 && stat(b.c_str(), &sb) == 0 && sa.st_dev == sb.st_dev;
}

static std::string g_tool;

// runs the tool with the arguments, its output in log; the exit code
static int graft(const std::vector<std::string> & args, const fs::path & log) {
    std::string cmd = "'" + g_tool + "'";
    for (const auto & a : args) {
        cmd += " '" + a + "'";
    }
    cmd += " > '" + log.string() + "' 2>&1";
    const int rc = std::system(cmd.c_str());
    return WIFEXITED(rc) ? WEXITSTATUS(rc) : -1;
}

static bool log_has(const fs::path & log, const std::string & text) {
    FILE * f = fopen(log.c_str(), "rb");
    if (f == nullptr) {
        return false;
    }
    std::string s;
    char buf[4096];
    size_t n;
    while ((n = fread(buf, 1, sizeof(buf), f)) > 0) {
        s.append(buf, n);
    }
    fclose(f);
    return s.find(text) != std::string::npos;
}

int main(int argc, char ** argv) {
    if (argc != 3) {
        fprintf(stderr, "usage: %s LLAMA_MTP_GRAFT WORK_DIR\n", argv[0]);
        return 2;
    }
    g_tool = argv[1];
    const fs::path work = fs::absolute(fs::path(argv[2]) / "test-mtp-graft");
    std::error_code ec;
    fs::remove_all(work, ec);
    fs::create_directories(work / "in");
    // a new directory, made by mkdtemp so that no other user can create it first
    const std::string other_tmpl = (fs::temp_directory_path() / "test-mtp-graft-XXXXXX").string();
    std::string other_buf = other_tmpl;
    if (mkdtemp(other_buf.data()) == nullptr) {
        fprintf(stderr, "cannot create %s\n", other_tmpl.c_str());
        return 1;
    }
    const fs::path other = other_buf;
    const bool have_other = !same_device(work, other);
    if (!have_other) {
        printf("note: %s is on the filesystem of %s, the cases on another filesystem are skipped\n", other.c_str(), work.c_str());
    }

    // base: block 1 is the MTP block; shard 1 has blk.0 and the MTP tensors, shard 2 the output
    const fs::path in = work / "in";
    const fs::path base1 = in / "base-00001-of-00002.gguf", base2 = in / "base-00002-of-00002.gguf";
    const fs::path donor = in / "donor.gguf", stock = in / "stock.gguf";
    write_gguf(base1, 2, { { "blk.0.attn.weight", 8, 2, 0.0f }, { "blk.1.attn.weight", 8, 1, 1.0f }, { "blk.1.ffn.weight", 4, 3, 5.0f } }, 0, 2, 4);
    write_gguf(base2, 2, { { "output.weight", 8, 1, 0.5f } }, 1, 2, 4);
    // the donor changed blk.1.attn and has blk.1.ffn as the base; the stock file the donor was tuned from
    write_gguf(donor, 2, { { "blk.1.attn.weight", 8, 1, 2.0f }, { "blk.1.ffn.weight", 4, 3, 5.0f } });
    write_gguf(stock, 2, { { "blk.1.attn.weight", 8, 1, 1.5f }, { "blk.1.ffn.weight", 4, 3, 5.0f } });

    const std::string hn = "testarch.nextn_hnorm_per_stream";
    const auto common = [&](const fs::path & out, const std::string & hnorm) {
        return std::vector<std::string> { "--base", base1.string(), "--donor", donor.string(), "--out", out.string(), "--nextn-hnorm-per-stream", hnorm };
    };
    const auto with = [](std::vector<std::string> a, const std::vector<std::string> & more) {
        a.insert(a.end(), more.begin(), more.end());
        return a;
    };
    // the first shard written: blk.0 of the base, blk.1.attn of the donor, the key as given, split.* of the base
    const auto check_shard1 = [&](const std::string & tag, const fs::path & out, const std::string & hnorm, bool attn_from_donor) {
        check(fs::is_regular_file(out) && !fs::is_symlink(out) && !fs::exists(out.string() + ".partial"), tag + ": the first shard is a new file, no .partial left");
        check(tensor_names(out) == "blk.0.attn.weight blk.1.attn.weight blk.1.ffn.weight", tag + ": the tensors and their order of the base");
        check(tensor_bytes(out, "blk.0.attn.weight") == tensor_bytes(base1, "blk.0.attn.weight"), tag + ": blk.0 (not MTP) is the one of the base");
        check(tensor_bytes(out, "blk.1.attn.weight") == tensor_bytes(attn_from_donor ? donor : base1, "blk.1.attn.weight"),
            tag + ": blk.1.attn is the one of the " + (attn_from_donor ? "donor" : "base"));
        check(key_value(out, hn) == hnorm && key_value(out, "split.no") == "0" && key_value(out, "split.count") == "2" &&
              key_value(out, "split.tensors.count") == "4", tag + ": " + hn + " = " + hnorm + ", split.* of the base");
    };
    const auto is_hard_link = [&](const fs::path & p) {
        return fs::exists(p) && !fs::is_symlink(p) && fs::equivalent(p, base2) && fs::hard_link_count(p) >= 2;
    };
    const auto is_sym_link = [&](const fs::path & p) {
        return fs::is_symlink(p) && fs::equivalent(p, base2);
    };
    const fs::path log = work / "graft.log";

    // dry run: nothing is written
    {
        const fs::path out = work / "o1" / "g-00001-of-00002.gguf";
        fs::create_directories(out.parent_path());
        const int rc = graft(with(common(out, "true"), { "--dry-run" }), log);
        check(rc == 0 && log_has(log, "would hard link") && fs::is_empty(out.parent_path()), "dry run, same filesystem: rc 0, a hard link planned, nothing written");
        if (have_other) {
            const fs::path out2 = other / "d" / "g-00001-of-00002.gguf";
            fs::create_directories(out2.parent_path());
            const int rc2 = graft(with(common(out2, "true"), { "--dry-run" }), log);
            check(rc2 == 0 && log_has(log, "would sym link") && fs::is_empty(out2.parent_path()), "dry run, other filesystem: rc 0, a symbolic link planned, nothing written");
        }
    }
    // auto link mode, same filesystem: a hard link
    const fs::path o3 = work / "o3" / "g-00001-of-00002.gguf";
    {
        fs::create_directories(o3.parent_path());
        check(graft(common(o3, "true"), log) == 0, "auto, same filesystem: rc 0");
        check_shard1("auto, same filesystem", o3, "true", true);
        check(is_hard_link(o3.parent_path() / "g-00002-of-00002.gguf"), "auto, same filesystem: the second shard is a hard link of the base shard");
    }
    // A hard link to the symlink itself would resolve its relative target from the output directory.
    {
        const fs::path src = in / "relative-00001-of-00002.gguf";
        fs::create_symlink(base1.filename(), src);
        fs::create_symlink(base2.filename(), in / "relative-00002-of-00002.gguf");
        const fs::path out = work / "relative" / "g-00001-of-00002.gguf";
        fs::create_directories(out.parent_path());
        auto args = common(out, "true");
        args[1] = src.string();
        check(graft(args, log) == 0, "relative input symlink: rc 0");
        check(is_hard_link(out.parent_path() / "g-00002-of-00002.gguf"), "relative input symlink: hard link points to the shard file");
    }
    // auto link mode, other filesystem: a symbolic link; --link hard is refused before anything is written
    if (have_other) {
        const fs::path out = other / "o4" / "g-00001-of-00002.gguf";
        fs::create_directories(out.parent_path());
        check(graft(common(out, "false"), log) == 0, "auto, other filesystem: rc 0");
        check_shard1("auto, other filesystem", out, "false", true);
        check(is_sym_link(out.parent_path() / "g-00002-of-00002.gguf"), "auto, other filesystem: the second shard is a symbolic link to the base shard");

        const fs::path out6 = other / "o6" / "h-00001-of-00002.gguf";
        fs::create_directories(out6.parent_path());
        const int rc = graft(with(common(out6, "true"), { "--link", "hard" }), log);
        check(rc != 0 && log_has(log, "a hard link needs --out on the filesystem of the base") && fs::is_empty(out6.parent_path()),
            "--link hard, other filesystem: refused, nothing written");
    }
    // --link sym on the same filesystem
    {
        const fs::path out = work / "o5" / "g-00001-of-00002.gguf";
        fs::create_directories(out.parent_path());
        check(graft(with(common(out, "true"), { "--link", "sym" }), log) == 0, "--link sym, same filesystem: rc 0");
        check_shard1("--link sym", out, "true", true);
        check(is_sym_link(out.parent_path() / "g-00002-of-00002.gguf"), "--link sym, same filesystem: the second shard is a symbolic link");
    }
    // the output exists: refused; the first shard removed, the link of the second one stays and is kept
    {
        const auto mtime = fs::last_write_time(o3);
        check(graft(common(o3, "true"), log) != 0 && log_has(log, "exists") && fs::last_write_time(o3) == mtime, "the output exists: refused, the file unchanged");
        fs::remove(o3);
        check(graft(common(o3, "true"), log) == 0 && log_has(log, "kept "), "the second shard is already the link: kept, rc 0");
        check_shard1("link kept", o3, "true", true);
        check(is_hard_link(o3.parent_path() / "g-00002-of-00002.gguf"), "link kept: still the hard link");
    }
    // a file of the name of the second shard that is not the base shard: refused before anything is written
    {
        const fs::path out = work / "o9" / "g-00001-of-00002.gguf";
        fs::create_directories(out.parent_path());
        fs::create_symlink(donor, out.parent_path() / "g-00002-of-00002.gguf");
        const int rc = graft(common(out, "true"), log);
        check(rc != 0 && log_has(log, "is not the shard") && !fs::exists(out) && !fs::exists(out.string() + ".partial"),
            "the name of the second shard is another file: refused, nothing written");
    }
    // --keep-base: without --stock only a tensor the donor did not change (blk.1.ffn) is kept
    {
        const fs::path out = work / "k1" / "g-00001-of-00002.gguf";
        fs::create_directories(out.parent_path());
        check(graft(with(common(out, "true"), { "--keep-base", "ffn" }), log) == 0 && log_has(log, "kept: donor == base"), "--keep-base without --stock: kept, rc 0");
        check_shard1("--keep-base without --stock", out, "true", true);
        check(tensor_bytes(out, "blk.1.ffn.weight") == tensor_bytes(base1, "blk.1.ffn.weight"), "--keep-base: blk.1.ffn is the one of the base");
        const fs::path out2 = work / "k2" / "g-00001-of-00002.gguf";
        fs::create_directories(out2.parent_path());
        check(graft(with(common(out2, "true"), { "--keep-base", "attn" }), log) != 0 && log_has(log, "the donor tensor differs from the base tensor") &&
              !fs::exists(out2), "--keep-base of a tensor the donor changed, without --stock: refused");
        check(graft(with(common(out2, "true"), { "--keep-base", "nothing" }), log) != 0 && log_has(log, "matches no MTP tensor"), "--keep-base that matches nothing: refused");
        check(graft(with(common(out2, "true"), { "--stock", donor.string(), "--keep-base", "ffn" }), log) != 0 && log_has(log, "--stock is the donor file"),
            "--stock that is the donor file: refused");
    }
    // a donor and a stock file of more than 64 MiB: --keep-base with --stock compares the floats in chunks of 64 MiB, the kept
    // tensor of the base is copied in chunks of 64 MiB
    {
        const fs::path big = work / "big";
        fs::create_directories(big / "out");
        const int64_t ne0 = 1024, ne1 = 16400; // 64 MiB + 64 KiB
        const fs::path b1 = big / "base-00001-of-00002.gguf", b2 = big / "base-00002-of-00002.gguf";
        write_gguf(b1, 2, { { "blk.0.attn.weight", 8, 2, 0.0f }, { "blk.1.attn.weight", 8, 1, 1.0f }, { "blk.1.ffn.weight", ne0, ne1, 3.0f } }, 0, 2, 4);
        write_gguf(b2, 2, { { "output.weight", 8, 1, 0.5f } }, 1, 2, 4);
        const fs::path d = big / "donor.gguf", s = big / "stock.gguf";
        write_gguf(d, 2, { { "blk.1.attn.weight", 8, 1, 2.0f }, { "blk.1.ffn.weight", ne0, ne1, 3.0f } });
        write_gguf(s, 2, { { "blk.1.attn.weight", 8, 1, 1.5f }, { "blk.1.ffn.weight", ne0, ne1, 3.0f } });
        const fs::path out = big / "out" / "g-00001-of-00002.gguf";
        const int rc = graft({ "--base", b1.string(), "--donor", d.string(), "--stock", s.string(), "--keep-base", "ffn", "--out", out.string(),
                               "--nextn-hnorm-per-stream", "true" }, log);
        check(rc == 0 && log_has(log, "kept: donor == stock") && log_has(log, "taken: donor != stock"), "64 MiB tensor, --keep-base with --stock: rc 0, kept and taken");
        check(tensor_bytes(out, "blk.1.ffn.weight") == tensor_bytes(b1, "blk.1.ffn.weight") && !tensor_bytes(out, "blk.1.ffn.weight").empty(),
            "64 MiB tensor: the kept tensor of the base, copied in 2 chunks");
        check(tensor_bytes(out, "blk.1.attn.weight") == tensor_bytes(d, "blk.1.attn.weight"), "64 MiB tensor: blk.1.attn of the donor");
        // the donor changed the large tensor in its last value only (the second chunk of the compare): it cannot be kept
        write_gguf(d, 2, { { "blk.1.attn.weight", 8, 1, 2.0f }, { "blk.1.ffn.weight", ne0, ne1, 3.0f, 1.0f } });
        const fs::path out2 = big / "out" / "h-00001-of-00002.gguf";
        check(graft({ "--base", b1.string(), "--donor", d.string(), "--stock", s.string(), "--keep-base", "ffn", "--out", out2.string(),
                      "--nextn-hnorm-per-stream", "true" }, log) != 0 && log_has(log, "the donor changed it") && !fs::exists(out2),
            "64 MiB tensor, a donor that differs from the stock in the last value (second chunk): refused");
        // a donor tensor of another shape
        write_gguf(d, 2, { { "blk.1.attn.weight", 8, 1, 2.0f }, { "blk.1.ffn.weight", ne0, 2, 3.0f } });
        check(graft({ "--base", b1.string(), "--donor", d.string(), "--out", out2.string(), "--nextn-hnorm-per-stream", "true" }, log) != 0 &&
              log_has(log, "the donor has no tensor blk.1.ffn.weight of the shape of the base"), "a donor tensor of another shape: refused");
        fs::remove_all(big, ec);
    }

    fs::remove_all(work, ec);
    fs::remove_all(other, ec);
    printf("%s\n", n_fail == 0 ? "ALL OK" : "FAILED");
    return n_fail == 0 ? 0 : 1;
}
