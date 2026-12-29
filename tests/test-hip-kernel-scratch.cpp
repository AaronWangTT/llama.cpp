// Check of a built ggml-hip library: the prefill attention kernels of gfx1103 use no scratch memory.
// The kernels of qwen35-pfattn.cuh and qwen35-pfslice.cuh need most of the 256 vector registers of a thread: with ROCm 10.1.0 the 8 x 8 instance for head size 256 has 224 (qwen35moe.pfslice) to 256 (qwen35moe.fa8q8) of them, qwen35moe.pfkeep 249.
// A compiler that needs more registers puts the rest into scratch memory: the results stay the same and the kernel gets slower, so no other test sees it.
// The test sees scratch memory, not the registers: scalar registers that the compiler keeps in free vector registers take no memory and pass.
// The program only reads the file, it needs no GPU and no ROCm tool. It finds the offload bundles (clang-offload-bundler) in the file, in them the code objects for gfx1103 (ELF),
// and in their symbol tables the kernel descriptor (symbol <kernel>.kd, 64 bytes) of every kernel whose mangled name contains one of the patterns.
// A kernel uses scratch memory if its descriptor has private_segment_fixed_size != 0 (bytes per thread: spilled registers and stack objects) or the dynamic stack bit.
// It fails if a pattern has no kernel, if a kernel of a pattern uses scratch memory (a kernel whose full mangled name is in EXEMPT, with its reason, is listed and not counted), or if the file is not what the program expects.
// A pattern with the prefix "cu:" names kernels that must also run in CU mode (__attribute__((target("cumode"))) in a WGP-mode library): their descriptor has the
// WGP_MODE bit (bit 29 of COMPUTE_PGM_RSRC1) clear. The mode does not change the results, only the speed, so no other test sees a lost attribute.
// Only the device code is read. Of the file around it one thing is checked: the section headers of an ELF file (a shared library, an object file) are inside the file, they are at its end. A static archive that is cut behind its last bundle passes.
// The library must have gfx1103 among its device targets and the flash attention kernels (GGML_CUDA_FA): the test is registered for such builds only.
// Without patterns it checks qwen35_pfattn_f16 (all pfx) and qwen35_pfslice_f16 for the 8 x 8 and 16 x 4 instances with head size 256,
// and the 4 instances of mmq_dense_pipe for hip.mmq_dense_valu (mmq_dense_pipe<4, 2, dbuf, min_waves, check_rows, true, true>).
// Compiled with GGML_HIP_GFX1103_FAST (the library has the kperf paths: gfx1103 is its only device target) it also checks the kernels of qwen35moe.upq8 and qwen35moe.actq8 (q35moe-exptail.cuh), which only such a library has: q35moe_exptail_upq8<GGML_TYPE_Q4_K> and <GGML_TYPE_Q5_K>, 232 and 251 vector registers with ROCm 10.1.0, and q35moe_exptail_act<GGML_TYPE_Q4_K or GGML_TYPE_Q5_K, false or true>, 191 to 255.
//   test-hip-kernel-scratch LIBGGML_HIP [[cu:]PATTERN...]
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iterator>
#include <string>
#include <system_error>
#include <vector>

#if defined(__GNUG__)
#include <cxxabi.h>
#endif

// the template arguments are part of the mangled name: I, then L i <value> E per int argument. The attention patterns stop in front of pfx.
static const char * const DEFAULT_PATTERNS[] = {
    "qwen35_pfattn_f16ILi256ELi256ELi8ELi8E",
    "qwen35_pfattn_f16ILi256ELi256ELi16ELi4E",
    "qwen35_pfslice_f16ILi256ELi256ELi8ELi8E",
    "qwen35_pfslice_f16ILi256ELi256ELi16ELi4E",
    // hip.mmq_dense_valu: mmq_dense_pipe<4, 2, dbuf, min_waves, check_rows, fma_c = true, lean = true> (mmq-dense-pipe.cuh), the dense Q8_0
    // prompt products; the instance without dbuf is held at 160 vector registers by 6 waves per SIMD
    "mmq_dense_pipeILi4ELi2ELb0ELi6ELb0ELb1ELb1E",
    "mmq_dense_pipeILi4ELi2ELb0ELi6ELb1ELb1ELb1E",
    "mmq_dense_pipeILi4ELi2ELb1ELi4ELb0ELb1ELb1E",
    "mmq_dense_pipeILi4ELi2ELb1ELi4ELb1ELb1ELb1E",
#if defined(GGML_HIP_GFX1103_FAST)
    // qwen35moe.upq8: the template argument is the enumerator value of the weight type, 12 = GGML_TYPE_Q4_K, 13 = GGML_TYPE_Q5_K
    "q35moe_exptail_upq8IL9ggml_type12E",
    "q35moe_exptail_upq8IL9ggml_type13E",
    // qwen35moe.actq8: the same types, then Lb0E = the stock write-back, Lb1E = the write-back of qwen35moe.upq8; q35moe_exptail_act<GGML_TYPE_Q5_K, true> has 255 of the 256 vector registers with ROCm 10.1.0
    "q35moe_exptail_actIL9ggml_type12ELb0E",
    "q35moe_exptail_actIL9ggml_type12ELb1E",
    "q35moe_exptail_actIL9ggml_type13ELb0E",
    "q35moe_exptail_actIL9ggml_type13ELb1E",
    "q35moe_exptailIL9ggml_type12E",
    "q35moe_exptailIL9ggml_type13E",
    "q35moe_exptailIL9ggml_type14E",
    "qwen4_down_q6",
    "qwen4_q45_rows",
    // hip.fasparse_dec: sparse mask compaction kernels (1-block + 2-pass multi-CU)
    "q35moe_fasparse_pack_1block",
    "q35moe_fasparse_count_chunks",
    "q35moe_fasparse_scatter_chunks",
    // qwen4.qsa_pfattn: tile-sparse index builder + direct prefill attention (F16 and Q8_0 K/V)
    "qwen4_qsa_build_tile_sparse",
    "qwen4_qsa_pfattn_f16ILi256ELi256ELi8ELi8E",
    // qwen4.qsa_dec_direct: row list of hip.fasparse_dec built from the picks (1 to 4 tokens)
    "qwen4_qsa_dec_rows",
    // the body forms w2qBm and pwBm of the per-token QSA attention (qwen4-qsa-tok-body.cu); pwBm runs in CU mode
    "qwen4_qsa_tok_w2q",
    "cu:qwen4_qsa_tok_pw",
    // the own-list builders of a per-token QSA attention (qwen4-qsa-tok.cu) and their counters
    "qwen4_qsa_tok_rows_v4",
    "qwen4_qsa_tok_rows_bm",
    "qwen4_qsa_tok_count",
    // the dz list of a per-token QSA attention (qwen4-qsa-tok-d0.cu)
    "qwen4_qsa_tok_rows_dz",
    // the gf4n form of a per-token QSA attention and its f16 planes (qwen4-qsa-tok-d0.cu)
    "qwen4_qsa_tok_attn_gf4n",
    "qwen4_qsa_tok_gf_prep",
    // Form S of the per-token attention (qwen4-qsa-tok-fs.cu; 247 / 237 vector registers for Q8_0 / F16 with ROCm 10.1.0) and its oracle Om (EXEMPT below)
    "qwen4_qsa_tok_sm",
    "qwen4_qsa_tok_om",
    // the Y forms of the per-token QSA attention (qwen4-qsa-tok-fy.cu): the S kernel and the PV kernels of Yp1 / Yb2 and SW4
    "qwen4_qsa_tok_y1",
    "qwen4_qsa_tok_y2",
    "qwen4_qsa_tok_sw",
    // qwen4.qsa_indexer, qwen4.qsa_kcompact & qwen4.qsa_indexer_topk: direct k-pool lightning indexer (plain and compact table) + certified v2 persistent-K & 1-pass streaming top-k
    "qwen4_qsa_indexer_vec",
    "qwen4_qsa_indexer_kcmp",
    "qwen4_qsa_indexer_wmma",
    "qwen4_qsa_pack_q_f16_bound",
    "qwen4_qsa_indexer_wmma_cert_v2",
    // qwen4.qsa_coarse_v3: the keys of 32 pools per warp stay in 128 vector registers
    "qwen4_qsa_indexer_wmma_cert_v3",
    "qwen4_qsa_stream_topk_refine",
    "qwen4_qsa_exact_fallback_row",
    // Four-token verify: ordered key means and routed down with or without the shared expert.
    "qwen4_kpool_mean4",
    "q35moe_ffnm_exps_down_sh",
    "q35moe_ffnm_exps_down_list",
    // qwen4.gdn_stack4: direct four-column GDN stack
    "gdn_stack4",
    // qwen4.hc_fuse, qwen4.hc_up_pre, qwen4.hc_post_nof32, qwen4.hc_down_q8 & qwen4.ple_conv
    "qwen4_hc_post_norm_q8",
    "qwen4_hc_pre_q8",
    "qwen4_hc_lo",
    "qwen4_hc_up_one",
    "qwen4_hc_up_four",
    "qwen4_hc_up_pre_q8",
    "qwen4_hc_down_q8_kernel",
    "qwen4_ple_conv_f32",
    // qwen4.hc_up_fma (the occ instances 31 / 29 with bit 32) and qwen4.hc_down_fma (split, fma_c)
    "qwen4_hc_up_pre_q8ILb1ELb1ELb1ELb1ELi63E",
    "qwen4_hc_up_pre_q8ILb1ELb1ELb1ELb0ELi61E",
    "qwen4_hc_down_q8_kernelILb1ELb1E",
    // qwen4.ple_tail: the end of the PLE block and the grouped norm of the hc mix
    "qwen4_ple_tail_norm_q8",
    // qwen4.ple_query: the hc_post before a PLE block and the PLE query chain
    "qwen4_ple_query_f32",
    // qwen4.hc_init_norm: the hc copies of the embedding and the grouped norm of the first hc mix
    "qwen4_hc_init_norm_q8",
    // hip.topk_rows: the row of a block in registers (64 values per thread at 65536 columns)
    "top_k_rows_kernel",
    // gfx1103 multi-warp MMVQ and stack (hip.mmvq_rdna3)
    "mul_mat_vec_q_stack",
    "mul_mat_vec_qIL9ggml_type2E",
    "mul_mat_vec_qIL9ggml_type8E",
    "mul_mat_vec_qIL9ggml_type12E",
    "mul_mat_vec_qIL9ggml_type13E",
    "mul_mat_vec_qIL9ggml_type14E",
    // qwen35moe.gdnpf_sync & qwen35moe.gdnpf_lds (147 vector registers with ROCm 10.1.0); the second pattern also takes q35moe_gdnpf_lds4
    "q35moe_gdnpf_sync",
    "q35moe_gdnpf_lds",
    // qwen35moe.gdnpf_conv: q35moe_gdnpf_conv<4> (236 vector registers with ROCm 10.1.0)
    "q35moe_gdnpf_conv",
    "q35moe_gdnpf_ring",
#endif
};

// kernels that may use scratch memory, each by its full mangled name, with the reason: a kernel of a pattern whose name is exactly one of
// these is listed as EXEMPT and not counted; any other name (a sibling such as qwen4_qsa_tok_om_variant, another signature) is checked as
// every kernel. Only kernels that no graph can dispatch belong here.
struct exempt_kernel {
    const char * name;
    const char * reason;
};
#define QWEN4_QSA_TOK_OM_REASON "the oracle Om of the per-token attention: tests only, reached only through the test-only proc ggml_backend_qwen4_qsa_tok_attn; Q of its 8 heads stays in registers"
static const exempt_kernel EXEMPT[] = {
    // void qwen4_qsa_tok_om<true>(float const*, unsigned char const*, unsigned char const*, int const*, int const*, float*, int, int, int, float, int)
    { "_ZL16qwen4_qsa_tok_omILb1EEvPKfPKhS3_PKiS5_Pfiiifi", QWEN4_QSA_TOK_OM_REASON },
    // void qwen4_qsa_tok_om<false>(the same parameters)
    { "_ZL16qwen4_qsa_tok_omILb0EEvPKfPKhS3_PKiS5_Pfiiifi", QWEN4_QSA_TOK_OM_REASON },
};

static const exempt_kernel * exempt_of(const std::string & name) {
    for (const exempt_kernel & e : EXEMPT) {
        if (name == e.name) {
            return &e;
        }
    }
    return nullptr;
}

static const char BUNDLE_MAGIC[] = "__CLANG_OFFLOAD_BUNDLE__";
static const char ARCH[]         = "gfx1103"; // part of the target of a bundle entry, e.g. hipv4-amdgcn-amd-amdhsa--gfx1103

// kernel descriptor (llvm/Support/AMDHSAKernelDescriptor.h)
constexpr size_t   KD_SIZE                  = 64;
constexpr size_t   KD_PRIVATE_SEGMENT_SIZE  = 4;  // uint32_t private_segment_fixed_size
constexpr size_t   KD_COMPUTE_PGM_RSRC1     = 48; // uint32_t compute_pgm_rsrc1
constexpr uint32_t RSRC1_WGP_MODE           = 1u << 29; // gfx10 and later: the waves of a block may run on both CUs of a WGP
constexpr size_t   KD_KERNEL_CODE_PROPS     = 56; // uint16_t kernel_code_properties
constexpr uint32_t KD_USES_DYNAMIC_STACK    = 1u << 11;

[[noreturn]] static void fail(const char * fmt, ...) {
    va_list args;
    va_start(args, fmt);
    std::fflush(stdout);
    std::fputs("FAIL: ", stderr);
    std::vfprintf(stderr, fmt, args);
    std::fputc('\n', stderr);
    va_end(args);
    std::exit(1);
}

// a byte range of the file, every read is checked against its size
struct bytes {
    const uint8_t * p;
    size_t          n;
    const char *    what;

    bytes sub(const uint64_t off, const uint64_t size, const char * sub_what) const {
        if (off > n || size > n - off) {
            fail("%s: %s at %llu with %llu bytes is outside of its %zu bytes", what, sub_what, (unsigned long long) off, (unsigned long long) size, n);
        }
        return { p + off, size_t(size), sub_what };
    }

    // little-endian unsigned integer of nb bytes
    uint64_t u(const uint64_t off, const int nb) const {
        const bytes b = sub(off, nb, "integer");
        uint64_t v = 0;
        for (int i = nb - 1; i >= 0; --i) {
            v = (v << 8) | b.p[i];
        }
        return v;
    }

    std::string str(const uint64_t off) const {
        if (off >= n) {
            fail("%s: a string at %llu is outside of its %zu bytes", what, (unsigned long long) off, n);
        }
        const void * end = std::memchr(p + off, 0, n - off);
        if (end == nullptr) {
            fail("%s: a string at %llu has no end", what, (unsigned long long) off);
        }
        return std::string((const char *) p + off, (const char *) end);
    }
};

struct section {
    uint32_t type;
    uint64_t addr;
    uint64_t offset;
    uint64_t size;
    uint32_t link;
    uint64_t entsize;
};

struct kernel {
    std::string name; // mangled, without .kd
    uint32_t    private_size;
    bool        dynamic_stack;
    bool        wgp_mode;
};

static std::string demangled(const std::string & name) {
#if defined(__GNUG__)
    int status = 0;
    char * d = abi::__cxa_demangle(name.c_str(), nullptr, nullptr, &status);
    if (status == 0 && d != nullptr) {
        std::string res(d);
        std::free(d);
        // without the argument list: the last parenthesis group, found from the end (the name before it can have parentheses
        // of its own, e.g. "(anonymous namespace)::")
        if (!res.empty() && res.back() == ')') {
            int depth = 0;
            for (size_t i = res.size(); i-- > 0;) {
                depth += (res[i] == ')') - (res[i] == '(');
                if (depth == 0) {
                    return res.substr(0, i);
                }
            }
        }
        return res;
    }
#endif
    return name;
}

// the kernels of one code object: every symbol <kernel>.kd of its symbol tables, with the values of the descriptor
static void read_code_object(const bytes & co, std::vector<kernel> & kernels) {
    constexpr uint32_t SHT_SYMTAB = 2, SHT_NOBITS = 8, SHT_DYNSYM = 11;
    if (co.n < 64 || std::memcmp(co.p, "\x7f" "ELF", 4) != 0 || co.p[4] != 2 || co.p[5] != 1) {
        fail("a code object for %s is not a 64-bit little-endian ELF file", ARCH);
    }
    const uint64_t shoff     = co.u(0x28, 8);
    const uint64_t shentsize = co.u(0x3a, 2);
    const uint64_t shnum     = co.u(0x3c, 2);
    if (shentsize != 64 || shnum == 0) {
        fail("a code object for %s has %llu section headers of %llu bytes", ARCH, (unsigned long long) shnum, (unsigned long long) shentsize);
    }
    // the table is one checked range: shoff is a value of the file, no offset is added to it
    const bytes shtab = co.sub(shoff, shnum*shentsize, "section headers");
    std::vector<section> sections(shnum);
    for (uint64_t i = 0; i < shnum; ++i) {
        const bytes sh = shtab.sub(i*shentsize, shentsize, "section header");
        sections[i] = { uint32_t(sh.u(0x04, 4)), sh.u(0x10, 8), sh.u(0x18, 8), sh.u(0x20, 8), uint32_t(sh.u(0x28, 4)), sh.u(0x38, 8) };
    }
    const size_t n_before = kernels.size();
    for (const section & tab : sections) {
        if (tab.type != SHT_SYMTAB && tab.type != SHT_DYNSYM) {
            continue;
        }
        if (tab.entsize != 24 || tab.link >= shnum) {
            fail("a symbol table of a code object for %s has entries of %llu bytes or no string table", ARCH, (unsigned long long) tab.entsize);
        }
        const bytes syms = co.sub(tab.offset, tab.size, "symbol table");
        const bytes strs = co.sub(sections[tab.link].offset, sections[tab.link].size, "string table");
        for (uint64_t o = 0; o + 24 <= syms.n; o += 24) {
            std::string name = strs.str(syms.u(o, 4));
            if (name.size() <= 3 || name.compare(name.size() - 3, 3, ".kd") != 0) {
                continue;
            }
            name.resize(name.size() - 3);
            // the dynamic symbol table and the full one both have the descriptor
            bool seen = false;
            for (size_t i = n_before; i < kernels.size() && !seen; ++i) {
                seen = kernels[i].name == name;
            }
            if (seen) {
                continue;
            }
            const uint64_t shndx = syms.u(o + 6, 2);
            const uint64_t value = syms.u(o + 8, 8);
            const uint64_t size  = syms.u(o + 16, 8);
            if (size != KD_SIZE || shndx == 0 || shndx >= shnum || sections[shndx].type == SHT_NOBITS || value < sections[shndx].addr) {
                fail("the kernel descriptor of %s has %llu bytes (expected %zu) or no data in the file", name.c_str(), (unsigned long long) size, KD_SIZE);
            }
            const bytes kd = co.sub(sections[shndx].offset, sections[shndx].size, "section of a kernel descriptor").sub(value - sections[shndx].addr, KD_SIZE, "kernel descriptor");
            kernels.push_back({ name, uint32_t(kd.u(KD_PRIVATE_SEGMENT_SIZE, 4)), (kd.u(KD_KERNEL_CODE_PROPS, 2) & KD_USES_DYNAMIC_STACK) != 0,
                (kd.u(KD_COMPUTE_PGM_RSRC1, 4) & RSRC1_WGP_MODE) != 0 });
        }
    }
}

int main(int argc, char ** argv) {
    if (argc < 2) {
        fail("usage: test-hip-kernel-scratch LIBGGML_HIP [[cu:]PATTERN...]");
    }
    std::vector<std::string> patterns(argv + 2, argv + argc);
    if (patterns.empty()) {
        patterns.assign(std::begin(DEFAULT_PATTERNS), std::end(DEFAULT_PATTERNS));
    }
    // the exemption takes exactly its names: every EXEMPT name, and none of the names next to them
    {
        const char * not_exempt[] = {
            "_ZL24qwen4_qsa_tok_om_variantILb1EEvPKfPKhS3_PKiS5_Pfiiifi", // a sibling kernel
            "_ZL16qwen4_qsa_tok_omILb1EEvPKfPKhS3_PKiS5_Pfiiifii",        // Om<true> with one more parameter
            "_ZL16qwen4_qsa_tok_omILb1EE",                                // a prefix of an EXEMPT name
            "qwen4_qsa_tok_om",
            "_ZL16qwen4_qsa_tok_omILb1EEvPKfPKhS3_PKiS5_Pfiiifi.kd",
        };
        for (const exempt_kernel & e : EXEMPT) {
            if (exempt_of(e.name) != &e) {
                fail("the exemption does not take its own name %s", e.name);
            }
        }
        for (const char * n : not_exempt) {
            if (exempt_of(n) != nullptr) {
                fail("the exemption takes %s, which is not an EXEMPT name", n);
            }
        }
        std::printf("exemption by exact name: %zu names exempt, %zu names next to them not\n", std::size(EXEMPT), std::size(not_exempt));
    }

    std::vector<uint8_t> data;
    {
        FILE * f = std::fopen(argv[1], "rb");
        if (f == nullptr) {
            fail("cannot open %s", argv[1]);
        }
        // the size only reserves the memory, the loop reads to the end of the file
        std::error_code ec;
        const std::uintmax_t size = std::filesystem::file_size(argv[1], ec);
        if (!ec) {
            data.reserve(size);
        }
        uint8_t buf[1 << 16];
        size_t n;
        while ((n = std::fread(buf, 1, sizeof(buf), f)) > 0) {
            data.insert(data.end(), buf, buf + n);
        }
        const bool bad = std::ferror(f) != 0;
        std::fclose(f);
        if (bad || data.empty()) {
            fail("cannot read %s", argv[1]);
        }
    }
    const bytes file = { data.data(), data.size(), "the file" };
    // the section headers of an ELF file are at its end: a file that is cut behind its last bundle fails here
    if (file.n >= 64 && std::memcmp(file.p, "\x7f" "ELF", 4) == 0 && file.p[4] == 2 && file.p[5] == 1) {
        file.sub(file.u(0x28, 8), file.u(0x3a, 2)*file.u(0x3c, 2), "section headers");
    }

    // a bundle: the magic, the number of entries, per entry the offset from the magic, the size, the length of the target and the target
    // a compressed bundle (magic CCOB, clang --offload-compress) is not read: a library with such bundles has no bundle magic and fails below
    const size_t n_magic = sizeof(BUNDLE_MAGIC) - 1;
    std::vector<kernel> kernels;
    long n_bundles = 0;
    long n_objects = 0;
    for (size_t pos = 0; pos + n_magic <= file.n; ++pos) {
        if (file.p[pos] != BUNDLE_MAGIC[0] || std::memcmp(file.p + pos, BUNDLE_MAGIC, n_magic) != 0) {
            continue;
        }
        n_bundles++;
        // the offset of an entry counts from the magic: a code object is taken from this range, its offset is not added to pos
        const bytes    bundle    = file.sub(pos, file.n - pos, "offload bundle");
        const uint64_t n_entries = file.u(pos + n_magic, 8);
        uint64_t p = pos + n_magic + 8;
        for (uint64_t e = 0; e < n_entries; ++e) {
            const uint64_t off   = file.u(p, 8);
            const uint64_t size  = file.u(p + 8, 8);
            const uint64_t n_tgt = file.u(p + 16, 8);
            const bytes    tgt   = file.sub(p + 24, n_tgt, "target of a bundle entry");
            p += 24 + n_tgt;
            if (size == 0 || std::string((const char *) tgt.p, tgt.n).find(ARCH) == std::string::npos) {
                continue;
            }
            n_objects++;
            read_code_object(bundle.sub(off, size, "code object"), kernels);
        }
        pos += n_magic - 1;
    }
    if (n_bundles == 0) {
        fail("%s has no offload bundle (%s)", argv[1], BUNDLE_MAGIC);
    }
    if (n_objects == 0) {
        fail("%s has %ld offload bundles and no code object for %s", argv[1], n_bundles, ARCH);
    }

    long n_checked = 0;
    long n_scratch = 0;
    long n_exempt  = 0;
    long n_cu      = 0;
    long n_wgp     = 0;
    for (const std::string & arg : patterns) {
        const bool        cu      = arg.compare(0, 3, "cu:") == 0;
        const std::string pattern = cu ? arg.substr(3) : arg;
        if (pattern.empty()) {
            fail("an empty pattern");
        }
        long n_match = 0;
        for (const kernel & k : kernels) {
            if (k.name.find(pattern) == std::string::npos) {
                continue;
            }
            n_match++;
            const bool scratch = k.private_size != 0 || k.dynamic_stack;
            const exempt_kernel * ex = exempt_of(k.name);
            n_scratch += scratch && ex == nullptr;
            n_exempt  += scratch && ex != nullptr;
            std::printf("%s %s: private segment %u bytes per thread, dynamic stack %d%s%s\n", scratch ? (ex ? "EXEMPT " : "SCRATCH") : "ok     ",
                demangled(k.name).c_str(), k.private_size, k.dynamic_stack ? 1 : 0, scratch && ex ? ": " : "", scratch && ex ? ex->reason : "");
            if (cu) {
                n_cu++;
                n_wgp += k.wgp_mode;
                std::printf("%s %s: WGP_MODE %d\n", k.wgp_mode ? "WGP    " : "ok cu  ", demangled(k.name).c_str(), k.wgp_mode ? 1 : 0);
            }
        }
        if (n_match == 0) {
            fail("no kernel of %s for %s has %s in its name (%zu kernels in %ld code objects)", argv[1], ARCH, pattern.c_str(), kernels.size(), n_objects);
        }
        n_checked += n_match;
    }
    long n_cu_all = 0;
    for (const kernel & k : kernels) {
        n_cu_all += !k.wgp_mode;
    }
    // information: a library built in CU mode (-mcumode) has every kernel in CU mode
    std::printf("info: %ld of %zu kernels run in CU mode\n", n_cu_all, kernels.size());
    if (n_scratch != 0 || n_wgp != 0) {
        fail("%ld of %ld kernels use scratch memory (%ld more EXEMPT by name), %ld of %ld kernels of a cu: pattern run in WGP mode", n_scratch, n_checked, n_exempt, n_wgp, n_cu);
    }
    std::printf("PASS no scratch memory in %ld kernels of %zu patterns, %ld more with scratch EXEMPT by name, CU mode in %ld kernels (%s: %zu kernels in %ld code objects for %s)\n", n_checked - n_exempt, patterns.size(), n_exempt, n_cu, argv[1], kernels.size(), n_objects, ARCH);
    return 0;
}
