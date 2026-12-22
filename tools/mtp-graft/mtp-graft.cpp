// Put the MTP layer of a donor GGUF file (for example a fine-tuned MTP head) into a model file, so that the model loads the donor
// head as its built-in MTP layer: no second MTP layer in memory, no draft model file.
//
// The MTP tensors are blk.<il>.* for the last <arch>.nextn_predict_layers blocks of <arch>.block_count, and nextn.*.
// Every other tensor, every metadata key (also split.*) and the tensor order stay as in the base file.
// With --keep-base REGEX, matching MTP tensors stay those of the base; the tool keeps one only when it can show that the donor did not change
// it: the donor tensor and the tensor of --stock (the file the donor was tuned from) must dequantize to the same floats, bit for bit.
// Without --stock the donor tensor must dequantize to the same floats as the base tensor.

#include "ggml.h"
#include "gguf.h"

#include <algorithm>
#include <cinttypes>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cwctype>
#include <filesystem>
#include <fstream>
#include <memory>
#include <regex>
#include <stdexcept>
#include <string>
#include <system_error>
#include <vector>

#ifndef _WIN32
#include <sys/stat.h>
#endif

struct graft_params {
    std::string base;
    std::string donor;
    std::string stock;
    std::string out;
    std::string keep_base; // regex, empty: none
    int         hnorm_per_stream = -1; // -1: not given (an error), else the value of <arch>.nextn_hnorm_per_stream in the output
    std::string link = "auto"; // other shards of a split model: hard, sym, auto (hard on the same filesystem, else sym)
    bool        dry_run = false;
};

static void print_usage(const char * exe) {
    printf("\nusage: %s --base FILE --donor FILE --out FILE [options]\n\n", exe);
    printf("Put the MTP layer of DONOR into BASE and write OUT. Only the MTP tensors change.\n\n");
    printf("options:\n");
    printf("  --base FILE              model file with the MTP layer: a single file, or the first shard of a split model\n");
    printf("  --donor FILE             GGUF file with the MTP layer to put in (other tensors of it are not used)\n");
    printf("  --out FILE               the new file; for a split model name it like the base shard (PREFIX-00001-of-0000N.gguf)\n");
    printf("  --stock FILE             the MTP file the donor was tuned from, the proof for --keep-base\n");
    printf("  --keep-base REGEX        MTP tensors with a matching name stay those of the base, if the donor did not change them\n");
    printf("  --nextn-hnorm-per-stream {true,false}\n");
    printf("                           required: the value of the key <arch>.nextn_hnorm_per_stream in the output (the hnorm mode the\n");
    printf("                           donor head was trained with), whatever the base or the donor say\n");
    printf("  --link {hard,sym}        split model: how the other shards appear next to --out (default: hard on the same filesystem, else sym)\n");
    printf("  --dry-run                check and print the table, write nothing\n\n");
}

struct gguf_file {
    std::string     path;
    gguf_context  * gguf = nullptr;
    ggml_context  * meta = nullptr;
    std::ifstream   f;

    explicit gguf_file(const std::string & p) : path(p) {
        gguf_init_params ip = { /*.no_alloc =*/ true, /*.ctx =*/ &meta };
        gguf = gguf_init_from_file(p.c_str(), ip);
        if (gguf == nullptr) {
            throw std::runtime_error("cannot read GGUF file " + p);
        }
        f.open(p, std::ios::binary);
        if (!f.is_open()) {
            throw std::runtime_error("cannot open " + p);
        }
    }
    ~gguf_file() {
        gguf_free(gguf);
        ggml_free(meta);
    }

    std::string str(const std::string & key) const {
        const int64_t id = gguf_find_key(gguf, key.c_str());
        return id < 0 || gguf_get_kv_type(gguf, id) != GGUF_TYPE_STRING ? "" : gguf_get_val_str(gguf, id);
    }
    // an unsigned integer key, -1 if absent
    int64_t uint(const std::string & key) const {
        const int64_t id = gguf_find_key(gguf, key.c_str());
        switch (id < 0 ? GGUF_TYPE_COUNT : gguf_get_kv_type(gguf, id)) {
            case GGUF_TYPE_UINT8:  return gguf_get_val_u8 (gguf, id);
            case GGUF_TYPE_UINT16: return gguf_get_val_u16(gguf, id);
            case GGUF_TYPE_UINT32: return gguf_get_val_u32(gguf, id);
            default:               return -1;
        }
    }
    ggml_tensor * tensor(const std::string & name) const {
        return ggml_get_tensor(meta, name.c_str());
    }
    size_t offset(const std::string & name) const {
        const int64_t id = gguf_find_tensor(gguf, name.c_str());
        return gguf_get_data_offset(gguf) + gguf_get_tensor_offset(gguf, id);
    }
    void read(size_t offs, void * dst, size_t n) {
        f.seekg((std::streamoff) offs);
        f.read((char *) dst, (std::streamsize) n);
        if (!f) {
            throw std::runtime_error("read error in " + path);
        }
    }
};

// --link auto: a hard link needs the file and the directory of the link on one filesystem
static bool same_filesystem(const std::filesystem::path & file, const std::filesystem::path & dir) {
#ifdef _WIN32
    // std::filesystem has no device id: compare the drive or UNC share of the full paths (a volume mounted in a folder is not seen)
    const auto root = [](const std::filesystem::path & p) {
        std::wstring r = std::filesystem::absolute(p).root_name().wstring();
        std::transform(r.begin(), r.end(), r.begin(), [](wchar_t c) { return (wchar_t) std::towlower(c); });
        return r;
    };
    const std::wstring root_file = root(file);
    return !root_file.empty() && root_file == root(dir);
#else
    struct stat st_file {};
    struct stat st_dir {};
    return stat(file.c_str(), &st_file) == 0 && stat(dir.c_str(), &st_dir) == 0 && st_file.st_dev == st_dir.st_dev;
#endif
}

static bool same_shape(const ggml_tensor * a, const ggml_tensor * b) {
    for (int i = 0; i < GGML_MAX_DIMS; i++) {
        if (a->ne[i] != b->ne[i]) {
            return false;
        }
    }
    return true;
}

// a block of rows of a tensor as floats
static void rows_to_float(gguf_file & file, const ggml_tensor * t, int64_t r0, int64_t nr, std::vector<uint8_t> & raw, std::vector<float> & out) {
    const size_t row_size = ggml_row_size(t->type, t->ne[0]);
    raw.resize(row_size * nr);
    out.resize((size_t) t->ne[0] * nr);
    file.read(file.offset(t->name) + row_size * r0, raw.data(), raw.size());
    if (t->type == GGML_TYPE_F32) {
        memcpy(out.data(), raw.data(), raw.size());
        return;
    }
    const auto * tt = ggml_get_type_traits(t->type);
    if (tt->to_float == nullptr) {
        throw std::runtime_error(std::string("no dequantization for type ") + ggml_type_name(t->type));
    }
    tt->to_float(raw.data(), out.data(), (int64_t) out.size());
}

struct cmp_result {
    bool   equal   = true; // the floats are the same, bit for bit
    double rel_rms = 0.0;  // ||a - b|| / ||b||
};

// dequantize two tensors of the same shape and compare the floats
static cmp_result compare(gguf_file & fa, const ggml_tensor * a, gguf_file & fb, const ggml_tensor * b) {
    cmp_result res;
    const int64_t nrows = ggml_nrows(a);
    const int64_t chunk = std::max<int64_t>(1, (64ll << 20) / (int64_t) (sizeof(float) * a->ne[0]));
    std::vector<uint8_t> raw_a, raw_b;
    std::vector<float>   fa_buf, fb_buf;
    double sum_d = 0.0, sum_b = 0.0;
    for (int64_t r0 = 0; r0 < nrows; r0 += chunk) {
        const int64_t nr = std::min(chunk, nrows - r0);
        rows_to_float(fa, a, r0, nr, raw_a, fa_buf);
        rows_to_float(fb, b, r0, nr, raw_b, fb_buf);
        if (memcmp(fa_buf.data(), fb_buf.data(), fa_buf.size() * sizeof(float)) != 0) {
            res.equal = false;
        }
        for (size_t i = 0; i < fa_buf.size(); i++) {
            const double d = (double) fa_buf[i] - (double) fb_buf[i];
            sum_d += d*d;
            sum_b += (double) fb_buf[i] * fb_buf[i];
        }
    }
    res.rel_rms = sum_b > 0.0 ? std::sqrt(sum_d / sum_b) : (sum_d > 0.0 ? INFINITY : 0.0);
    return res;
}

// the largest relative RMS difference between a quantized base tensor and the stock tensor of the same weights: about twice the
// quantization error of the type (F32 must be equal)
static double quant_rel_rms_bound(ggml_type type) {
    switch (type) {
        case GGML_TYPE_F32:    return 0.0;
        case GGML_TYPE_F16:
        case GGML_TYPE_BF16:   return 0.01;
        case GGML_TYPE_Q8_0:   return 0.02;
        case GGML_TYPE_Q6_K:   return 0.04;
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q5_K:   return 0.08;
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_IQ4_XS: return 0.15;
        default:               return 0.3;
    }
}

struct graft_row {
    std::string   name;
    bool          mtp;
    bool          from_donor;
    ggml_tensor * t;
    std::string   reason;
};

static int run(const graft_params & params) {
    gguf_file base(params.base);
    gguf_file donor(params.donor);
    std::unique_ptr<gguf_file> stock;
    if (!params.stock.empty()) {
        std::error_code ec;
        if (std::filesystem::equivalent(params.stock, params.donor, ec)) {
            throw std::runtime_error("--stock is the donor file: it cannot show which tensors the donor did not change");
        }
        stock = std::make_unique<gguf_file>(params.stock);
    }

    const std::string arch = base.str("general.architecture");
    if (arch.empty() || donor.str("general.architecture") != arch || (stock && stock->str("general.architecture") != arch)) {
        throw std::runtime_error("the files must have the same general.architecture");
    }
    const int64_t n_layer = base.uint(arch + ".block_count");
    const int64_t n_nextn = base.uint(arch + ".nextn_predict_layers");
    if (n_layer <= 0 || n_nextn <= 0 || n_nextn > n_layer) {
        throw std::runtime_error("the base has no MTP layer (" + arch + ".nextn_predict_layers)");
    }
    if (donor.uint(arch + ".block_count") != n_layer || donor.uint(arch + ".nextn_predict_layers") != n_nextn) {
        throw std::runtime_error("the donor has another block_count or nextn_predict_layers than the base");
    }
    const int64_t split_no = base.uint("split.no");
    if (split_no > 0) {
        throw std::runtime_error("the base is shard " + std::to_string(split_no + 1) + " of a split model, give the first shard");
    }
    if (!params.dry_run) {
        if (std::filesystem::exists(params.out) || std::filesystem::exists(params.out + ".partial")) {
            throw std::runtime_error(params.out + " or " + params.out + ".partial exists");
        }
    }

    // a split model: the loader finds the other shards by the name of the first one, PREFIX-00001-of-0000N.gguf
    const int64_t n_split = split_no == 0 ? base.uint("split.count") : 1;
    const auto split_name = [&](const std::string & prefix, int64_t idx) {
        char suffix[64];
        snprintf(suffix, sizeof(suffix), "-%05d-of-%05d.gguf", (int) idx + 1, (int) n_split);
        return prefix + suffix;
    };
    const auto split_prefix = [&](const std::string & path) {
        const std::string suffix = split_name("", 0);
        const bool ok = path.size() > suffix.size() && path.compare(path.size() - suffix.size(), suffix.size(), suffix) == 0;
        return ok ? path.substr(0, path.size() - suffix.size()) : std::string();
    };
    if (n_split > 1 && (split_prefix(params.base).empty() || (!params.out.empty() && split_prefix(params.out).empty()))) {
        throw std::runtime_error("for a split model the base and --out must be named PREFIX" + split_name("", 0));
    }

    const auto is_mtp = [&](const std::string & name) {
        if (name.rfind("nextn.", 0) == 0) {
            return true;
        }
        for (int64_t il = n_layer - n_nextn; il < n_layer; il++) {
            if (name.rfind("blk." + std::to_string(il) + ".", 0) == 0) {
                return true;
            }
        }
        return false;
    };

    const bool       has_keep = !params.keep_base.empty();
    const std::regex keep_re(params.keep_base);

    std::vector<graft_row> rows;
    int n_mtp  = 0;
    int n_kept = 0;
    int n_taken_changed = 0; // taken tensors in which the donor differs from the stock
    for (int64_t i = 0; i < gguf_get_n_tensors(base.gguf); i++) {
        const std::string name = gguf_get_tensor_name(base.gguf, i);
        ggml_tensor * tb = base.tensor(name);
        if (!is_mtp(name)) {
            rows.push_back({ name, false, false, tb, "" });
            continue;
        }
        n_mtp++;
        ggml_tensor * td = donor.tensor(name);
        if (td == nullptr || !same_shape(td, tb)) {
            throw std::runtime_error("the donor has no tensor " + name + " of the shape of the base");
        }
        ggml_tensor * ts = stock ? stock->tensor(name) : nullptr;
        if (stock && (ts == nullptr || !same_shape(ts, tb))) {
            throw std::runtime_error("the stock file has no tensor " + name + " of the shape of the base");
        }
        char buf[256];
        if (has_keep && std::regex_search(name, keep_re)) {
            // keep the base tensor only if the donor tensor has the weights the base tensor was quantized from
            if (ts) {
                const cmp_result ds = compare(donor, td, *stock, ts);
                if (!ds.equal) {
                    throw std::runtime_error("cannot keep " + name + " of the base: the donor changed it (dequantized donor != stock)");
                }
                // the base tensor must be a quantization of the same weights as the stock tensor
                const cmp_result bs    = compare(base, tb, *stock, ts);
                const double     bound = quant_rel_rms_bound(tb->type);
                if (tb->type == GGML_TYPE_F32 ? !bs.equal : !(bs.rel_rms <= bound)) {
                    snprintf(buf, sizeof(buf), "base vs stock rel. rms %.4f, bound %.2f for %s%s", bs.rel_rms, bound, ggml_type_name(tb->type),
                            tb->type == GGML_TYPE_F32 ? " (F32 must be equal)" : "");
                    throw std::runtime_error("cannot keep " + name + " of the base: it is not the stock weights (" + buf + ")");
                }
                snprintf(buf, sizeof(buf), "kept: donor == stock (dequantized, bit for bit); base vs stock rel. rms %.4f <= %.2f (%s)",
                        bs.rel_rms, bound, ggml_type_name(tb->type));
            } else {
                const cmp_result db = compare(donor, td, base, tb);
                if (!db.equal) {
                    throw std::runtime_error("cannot keep " + name + " of the base: no --stock, and the donor tensor differs from the base tensor");
                }
                snprintf(buf, sizeof(buf), "kept: donor == base (dequantized, bit for bit)");
            }
            rows.push_back({ name, true, false, tb, buf });
            n_kept++;
        } else {
            if (ts) {
                const cmp_result ds = compare(donor, td, *stock, ts);
                snprintf(buf, sizeof(buf), "taken: donor %s stock (rel. rms %.4f)", ds.equal ? "==" : "!=", ds.rel_rms);
                n_taken_changed += ds.equal ? 0 : 1;
            } else {
                snprintf(buf, sizeof(buf), "taken");
            }
            rows.push_back({ name, true, true, td, buf });
        }
    }
    if (n_mtp == 0) {
        throw std::runtime_error("the base file has no MTP tensors (for a split model they must be in the first shard)");
    }
    if (stock && n_taken_changed == 0) {
        throw std::runtime_error("the donor equals --stock in every MTP tensor it gives: --stock is a copy of the donor, or the donor is not tuned");
    }
    if (has_keep && n_kept == 0) {
        throw std::runtime_error("--keep-base '" + params.keep_base + "' matches no MTP tensor");
    }
    for (int64_t i = 0; i < gguf_get_n_tensors(donor.gguf); i++) {
        const std::string name = gguf_get_tensor_name(donor.gguf, i);
        if (is_mtp(name) && base.tensor(name) == nullptr) {
            throw std::runtime_error("the donor has the MTP tensor " + name + ", the base has not");
        }
    }

    // the output: the metadata of the base, the tensors of the table in the order of the base
    gguf_context * ctx_out = gguf_init_empty();
    gguf_set_kv(ctx_out, base.gguf);
    if (gguf_get_alignment(ctx_out) != gguf_get_alignment(base.gguf)) {
        throw std::runtime_error("the base has a general.alignment other than the default, not supported");
    }
    // the key is always written from the command line: one inherited from the base or the donor could give the wrong mode
    const std::string key_hnorm = arch + ".nextn_hnorm_per_stream";
    const int hnorm = params.hnorm_per_stream;
    gguf_set_val_bool(ctx_out, key_hnorm.c_str(), hnorm != 0);
    for (const auto & r : rows) {
        gguf_add_tensor(ctx_out, r.t);
    }

    size_t mtp_base = 0, mtp_out = 0;
    printf("%-40s %-6s %-6s %12s  %s\n", "tensor", "source", "type", "bytes", "reason");
    for (const auto & r : rows) {
        if (!r.mtp) {
            continue;
        }
        mtp_base += ggml_nbytes(base.tensor(r.name));
        mtp_out  += ggml_nbytes(r.t);
        printf("%-40s %-6s %-6s %12zu  %s\n", r.name.c_str(), r.from_donor ? "donor" : "base", ggml_type_name(r.t->type), ggml_nbytes(r.t), r.reason.c_str());
    }
    printf("\nMTP tensors: %d, %.2f MiB in the base, %.2f MiB in the output\n", n_mtp, mtp_base / 1048576.0, mtp_out / 1048576.0);
    const auto key_of = [&](const gguf_file & file) -> std::string {
        const int64_t id = gguf_find_key(file.gguf, key_hnorm.c_str());
        return id < 0 ? "none" : gguf_get_kv_type(file.gguf, id) != GGUF_TYPE_BOOL ? "not a bool" : gguf_get_val_bool(file.gguf, id) ? "true" : "false";
    };
    printf("%s = %s (base: %s, donor: %s)\n", key_hnorm.c_str(), hnorm ? "true" : "false", key_of(base).c_str(), key_of(donor).c_str());
    if (n_split > 1) {
        printf("split model: %" PRId64 " shards, only the first one changes, the others are linked next to --out\n", n_split);
    }

    // the other shards of a split model do not change: check every link before anything is written, make them before shard 1 is in place
    struct shard_link {
        std::filesystem::path target;
        std::filesystem::path link;
        bool                  done = false; // the link is there already
    };
    std::vector<shard_link> links;
    for (int64_t idx = 1; idx < n_split; idx++) {
        shard_link sl;
        sl.target = std::filesystem::absolute(split_name(split_prefix(params.base), idx));
        sl.link   = params.out.empty() ? std::filesystem::path() : std::filesystem::path(split_name(split_prefix(params.out), idx));
        if (!std::filesystem::is_regular_file(sl.target)) {
            throw std::runtime_error("shard " + sl.target.string() + " not found or not a regular file");
        }
        // A hard link must share the shard's inode, not a relative symlink resolved from a new directory.
        sl.target = std::filesystem::canonical(sl.target);
        if (!sl.link.empty() && (std::filesystem::exists(sl.link) || std::filesystem::is_symlink(sl.link))) {
            std::error_code ec;
            if (!std::filesystem::equivalent(sl.link, sl.target, ec)) {
                throw std::runtime_error(sl.link.string() + " exists and is not the shard " + sl.target.string());
            }
            sl.done = true;
        }
        links.push_back(sl);
    }
    std::string link_mode = params.link;
    if (link_mode == "auto" && !links.empty() && !links[0].link.empty()) {
        link_mode = same_filesystem(links[0].target, std::filesystem::absolute(links[0].link).parent_path()) ? "hard" : "sym";
    }
    if (params.dry_run) {
        for (const auto & sl : links) {
            printf("dry run: %s %s -> %s\n", sl.done ? "keep" : ("would " + link_mode + " link").c_str(), sl.link.string().c_str(), sl.target.string().c_str());
        }
        gguf_free(ctx_out);
        return 0;
    }

    for (auto & sl : links) {
        if (sl.done) {
            printf("kept %s (the shard %s)\n", sl.link.string().c_str(), sl.target.string().c_str());
            continue;
        }
        std::error_code ec;
        if (link_mode == "hard") {
            std::filesystem::create_hard_link(sl.target, sl.link, ec);
        } else {
            std::filesystem::create_symlink(sl.target, sl.link, ec);
        }
        if (ec) {
            throw std::runtime_error("cannot make the " + link_mode + " link " + sl.link.string() + " -> " + sl.target.string() + ": " + ec.message() +
                (link_mode == "hard" ? " (a hard link needs --out on the filesystem of the base; --link sym makes symbolic links)"
                                     : " (on Windows a symbolic link needs Developer Mode or administrator rights; --link hard works with --out on the volume of the base)"));
        }
        if (!std::filesystem::equivalent(sl.link, sl.target, ec)) {
            throw std::runtime_error(sl.link.string() + " does not resolve to shard " + sl.target.string());
        }
        printf("linked %s -> %s (%s link)\n", sl.link.string().c_str(), sl.target.string().c_str(), link_mode.c_str());
    }

    const std::string tmp = params.out + ".partial";
    std::ofstream fout(tmp, std::ios::binary);
    fout.exceptions(std::ofstream::failbit);
    std::vector<uint8_t> meta(gguf_get_meta_size(ctx_out));
    gguf_get_meta_data(ctx_out, meta.data());
    fout.write((const char *) meta.data(), meta.size());

    const size_t align = gguf_get_alignment(ctx_out);
    size_t size_expected = meta.size();
    std::vector<uint8_t> buf(64u << 20);
    const std::vector<char> zeros(align, 0);
    for (const auto & r : rows) {
        gguf_file & src = r.from_donor ? donor : base;
        const size_t n    = ggml_nbytes(r.t);
        const size_t offs = src.offset(r.name);
        for (size_t done = 0; done < n; ) {
            const size_t m = std::min(buf.size(), n - done);
            src.read(offs + done, buf.data(), m);
            fout.write((const char *) buf.data(), m);
            done += m;
        }
        fout.write(zeros.data(), GGML_PAD(n, align) - n);
        size_expected += GGML_PAD(n, align);
    }
    fout.close();

    // read the new file back: its size, and the same tensors at the offsets the metadata gives
    {
        const size_t size_file = std::filesystem::file_size(tmp);
        if (size_file != size_expected) {
            throw std::runtime_error("the new file has " + std::to_string(size_file) + " bytes, expected " + std::to_string(size_expected));
        }
        gguf_file chk(tmp);
        if (gguf_get_n_tensors(chk.gguf) != (int64_t) rows.size() || gguf_get_n_kv(chk.gguf) != gguf_get_n_kv(ctx_out)) {
            throw std::runtime_error("the new file does not read back");
        }
        for (const auto & r : rows) {
            const ggml_tensor * t = chk.tensor(r.name);
            if (t == nullptr || !same_shape(t, r.t) || t->type != r.t->type || chk.offset(r.name) + ggml_nbytes(t) > size_file) {
                throw std::runtime_error("the new file does not read back: tensor " + r.name);
            }
        }
    }
    // std::filesystem::rename replaces a file of that name on Windows too (std::rename fails there)
    std::error_code ec;
    std::filesystem::rename(tmp, params.out, ec);
    if (ec) {
        throw std::runtime_error("cannot rename " + tmp + " to " + params.out + ": " + ec.message());
    }
    gguf_free(ctx_out);
    printf("wrote %s (%zu bytes)\n", params.out.c_str(), size_expected);
    return 0;
}

int main(int argc, char ** argv) {
    graft_params params;
    for (int i = 1; i < argc; i++) {
        const std::string arg = argv[i];
        const auto next = [&]() -> std::string {
            if (++i >= argc) {
                throw std::invalid_argument("missing value for " + arg);
            }
            return argv[i];
        };
        try {
            if (arg == "--base") {
                params.base = next();
            } else if (arg == "--donor") {
                params.donor = next();
            } else if (arg == "--stock") {
                params.stock = next();
            } else if (arg == "--out") {
                params.out = next();
            } else if (arg == "--keep-base") {
                params.keep_base = next();
            } else if (arg == "--nextn-hnorm-per-stream") {
                const std::string v = next();
                if (v != "true" && v != "false") {
                    throw std::invalid_argument("--nextn-hnorm-per-stream must be true or false");
                }
                params.hnorm_per_stream = v == "true";
            } else if (arg == "--link") {
                params.link = next();
                if (params.link != "hard" && params.link != "sym") {
                    throw std::invalid_argument("--link must be hard or sym");
                }
            } else if (arg == "--dry-run") {
                params.dry_run = true;
            } else if (arg == "-h" || arg == "--help") {
                print_usage(argv[0]);
                return 0;
            } else {
                throw std::invalid_argument("unknown argument " + arg);
            }
        } catch (const std::exception & e) {
            fprintf(stderr, "error: %s\n", e.what());
            print_usage(argv[0]);
            return 1;
        }
    }
    if (params.base.empty() || params.donor.empty() || (params.out.empty() && !params.dry_run)) {
        print_usage(argv[0]);
        return 1;
    }
    if (params.hnorm_per_stream < 0) {
        fprintf(stderr, "error: --nextn-hnorm-per-stream true|false is required (the hnorm mode the donor head was trained with)\n");
        return 1;
    }

    try {
        return run(params);
    } catch (const std::exception & e) {
        fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
