// Fixture for qwen35moe.pfplanar (ggml/src/ggml-cuda/fattn-common.cuh, convert.cu).
// FLASH_ATTN_EXT with Q8_0 K/V in the shapes of the prompt attention of qwen35moe (head size 256, GQA 8): launch_fattn writes the F16 copies of K and V with the KV heads apart for the prefill kernels from pfvalu on.
// The fixture runs every case on ROCm0 with the entries on and counts the Q35MOE_PFPLANAR_HIT lines: one per op with 2 or more KV heads that a prefill kernel takes through the F16 copies
// (GQA 8, Q8_0 K/V, a row list or, without one, a multiple of 64 cells that pfvalu reads as identity rows, 9 or more tokens).
// None for the others: one KV head (both layouts are the same bytes, the copies are still compared), 5 to 8 tokens (qwen35moe.fa8q8 reads the Q8_0 rows), F16 K/V (no copy), GQA 4 (the kernels of qwen35 get the row copies).
// After each op it reads both copies from the compute buffer, behind the output of the node where ggml_cuda_flash_attn_ext_get_f16_extra_data places them; the allocation of the node must end where the fixture places the end of the copies.
// hip.fa_rows_f16: with a row list that names fewer rows than K/V has cells, the copies hold only the listed rows (copy row i is cell list[i], the lists of all sequences one after the other;
// a padding entry, list[i] < 0, is the cell of the first entry of its list in the copy of K and +0 in the copy of V)
// and the identity list 0 .. n-1 (int32) follows the copy of V. The fixture places, guards and reads these compact copies, and checks the identity list.
// It also runs itself with GGML_KPERF_OFF=qwen35moe.pfplanar,hip.fa_rows_f16 (the row conversion of all cells), with qwen35moe.pfkeep off and with qwen35moe.pfqpre off (the planar copies under the pfqpre and the pfvalu kernel),
// with every entry of the FLASH_ATTN_EXT code off by name (FA_REF_OFF of hip-fa-ref.h, not GGML_KPERF_OFF=all: the stock kernels) and with hip.fa_rows_f16 off (the planar copies of all cells).
// These reference runs come before the cases. The run with the FA entries off checks before it loads a backend that each FA entry is off: if one is on, the setup is invalid
// (exit 2) before any check of the fixture. Exit: 0 all checks passed, 1 a check failed, 2 the setup is invalid. "ABS_LIBDIR --preflight" runs only that check, in the process
// itself, without a backend (exit 0 or 2).
// Check 1: the planar copies hold, byte for byte, the values of the row conversion at their new places: head h of copy row i at (h*n_rows + i)*512 bytes of the copy, in the row copy of all cells at (r*n_heads + h)*512,
// r = i, or the cell of list entry i for compact copies. The planar copies of all cells (hip.fa_rows_f16 off) must have the heads of the row conversion (a 64-bit hash per head): this covers the cells that no list names.
// Check 2: a pattern written before the op to the 128 bytes before each copy and behind the copy of K is still there, also behind the copy of V where the node has room for it.
// The pattern needs the padding of qwen35moe.pfoffset around two copies; an op without it has no pattern and prints -1 guard bytes.
// Check 3: the attention output is the same bit for bit in all runs.
// Cases: 9 to 1024 tokens (batches of 9 to 63 tokens, last tiles with fewer queries), 1 to 4 KV heads, 1 and 2 sequences, lists of 4096 to 104960 rows with padding and shuffled cells.
// K/V with more cells than a list names: cell counts that are not a multiple of the 8 heads of a conversion block.
// Few tiles on a long list (blocks that split the list inside a tile), Q8_0 scales of every class (inf, NaN, subnormal, zero, the largest half), one op without a row list if the backend takes it.
// Guard cases: ops that a prefill kernel from pfvalu on takes, so that launch_fattn is asked for the planar copies, and that conditions of launch_fattn or of ggml_cuda_flash_attn_ext_f16_planar refuse.
// V a view of K, K and V of different types, Q4_0 K/V, Q8_0 K/V whose heads are 544 bytes apart, whose rows have a gap behind their heads or whose data is not 4-byte aligned (K and V, only K, only V), 16 query heads per KV head.
// Per case the fixture counts the trace lines (Q35MOE_PFVALU_HIT without Q35MOE_FA8Q8_HIT: the copies were asked for) and lists every condition that is false for the tensors as they are built; the list must be the one of the case.
// A guard case has no Q35MOE_PFPLANAR_HIT line, its copies have the bytes of the run with qwen35moe.pfplanar off at the same places, and its output is the same in all runs.
// For every case the line Q35MOE_PFPLANAR_HIT must be there if and only if the copies were asked for and no condition is false.
// One condition alone refuses in the cases V a view of K, 16 query heads per KV head and data of only K or only V not 4-byte aligned: without that condition in the library these cases fail.
// The type condition and the three conditions on the strides (heads 272 bytes apart, rows as long as their heads, no gaps) cannot be false alone, so their cases show only that the group refuses.
// A type other than Q8_0 has no rows of 272 bytes for 256 values, and with one slice any two of the stride conditions give the third (ggml_nbytes).
// More than one slice: ggml_flash_attn_ext_rows needs one slice; without a row list pfvalu takes K/V of a slice per sequence (identity rows), and the shape conditions refuse the planar copies (guard cases).
// Not reachable, so no case. A copy of 2 GiB or more: the kernels from pfvalu on need qwen35_pf_offsets_fit for K and V, which is the smaller limit for Q8_0 rows without gaps.
// The shape: head size 256 of K and V is what selects the kernel instance, and an op whose V has other rows or heads than K is not valid for any kernel, there is nothing to compare it with.
// One more run has GGML_KPERF_OFF=qwen35moe.pfoffset: qwen35moe.pfplanar does not need that entry. The copies start 128-byte aligned behind the output, with no padding.
// That run must log no Q35MOE_PFOFFSET_HIT line, take the planar copies for the same ops, and have the same bytes in the copies and in the output.
// The reference runs write about 2.4 GB to TMPDIR (default /tmp), 1.2 GB of it the copies of the row conversion; the files are unlinked as soon as they are open.
//   q35moe-hip-pfplanar ABS_LIBDIR [--preflight]
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-kperf.h"

#include "hip-fa-ref.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <unistd.h>
#include <vector>

constexpr int64_t HS = 256;

static void check(bool ok, const char * what) {
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", what); std::exit(1); }
}

// GGML_KPERF_OFF for the reference run of mode, which it inherits: a literal per mode (FA_REF_OFF through fa_ref_set_off of hip-fa-ref.h),
// false for another mode or if setenv fails
static bool set_ref_off(const char * mode) {
    if (std::strcmp(mode, "planar") == 0) {
        return setenv("GGML_KPERF_OFF", "qwen35moe.pfplanar,hip.fa_rows_f16", 1) == 0;
    }
    if (std::strcmp(mode, "keep") == 0) {
        return setenv("GGML_KPERF_OFF", "qwen35moe.pfkeep", 1) == 0;
    }
    if (std::strcmp(mode, "qpre") == 0) {
        return setenv("GGML_KPERF_OFF", "qwen35moe.pfqpre", 1) == 0;
    }
    if (std::strcmp(mode, "fa-ref") == 0) {
        return fa_ref_set_off();
    }
    if (std::strcmp(mode, "offset") == 0) {
        return setenv("GGML_KPERF_OFF", "qwen35moe.pfoffset", 1) == 0;
    }
    if (std::strcmp(mode, "rows") == 0) {
        return setenv("GGML_KPERF_OFF", "hip.fa_rows_f16", 1) == 0;
    }
    return false;
}

static int g_planar = 0; // Q35MOE_PFPLANAR_HIT lines
static int g_valu   = 0; // Q35MOE_PFVALU_HIT lines: a prefill kernel of the 8 x 8 instance from pfvalu on takes the op
static int g_q8     = 0; // Q35MOE_FA8Q8_HIT lines: of these ops, the ones whose kernel reads the Q8_0 rows and asks for no copy
static int g_offset = 0; // Q35MOE_PFOFFSET_HIT lines
static int g_unused = 0; // "is not used" lines (occupancy of a kernel not the one of the stock kernel)

static void log_callback(ggml_log_level level, const char * text, void *) {
    if (std::strstr(text, "_PFPLANAR_HIT")) {
        g_planar++;
        return;
    }
    if (std::strstr(text, "Q35MOE_PFVALU_HIT") || std::strstr(text, "Q35MOE_FA8Q8_HIT") || std::strstr(text, "_PFOFFSET_HIT")) {
        g_valu   += std::strstr(text, "Q35MOE_PFVALU_HIT") != nullptr;
        g_q8     += std::strstr(text, "Q35MOE_FA8Q8_HIT") != nullptr;
        g_offset += std::strstr(text, "_PFOFFSET_HIT") != nullptr;
        return;
    }
    g_unused += std::strstr(text, "is not used") != nullptr;
    if (level != GGML_LOG_LEVEL_DEBUG && level != GGML_LOG_LEVEL_INFO) {
        std::fputs(text, stderr);
    }
}

// how K and V are made from their tensors
enum kv_form {
    KV_OWN,         // K and V are their own tensors
    KV_V_IS_K,      // V is a second view of the tensor of K
    KV_HEAD_STEP,   // every second head of tensors with twice the heads: the heads of a row are 544 bytes apart
    KV_HEAD_GAP,    // the first heads of tensors with one more head: a row is longer than its heads
    KV_BLOCK_OFF,   // views that start one block (34 bytes) into tensors with one more cell: the data is not 4-byte aligned
    KV_K_BLOCK_OFF, // only K is such a view
    KV_V_BLOCK_OFF, // only V is such a view
    KV_SLICES,      // a slice of n_kv cells per sequence (a KV cache with a stream per sequence), no row list
};

struct fa_case {
    int64_t   gqa;     // query heads per KV head
    int64_t   n_kv;    // length of the row list of a sequence
    int64_t   n_used;  // cells of the sequence, the rest of the list is padding
    int64_t   n_tok;   // 5 or more: the 8 x 8 instance for 8 and for 16 query heads per KV head
    int64_t   nh;      // KV heads
    int64_t   n_seq;
    ggml_type type;    // K, and V if type_v is not set
    int64_t   n_extra; // cells of K/V behind the cells of the lists
    bool      list;    // with a row list
    bool      special; // Q8_0 scales of every class in cells that no query sees
    ggml_type    type_v  = GGML_TYPE_COUNT; // V, GGML_TYPE_COUNT: the type of K
    kv_form      form    = KV_OWN;
    const char * refusal = nullptr;         // a guard case: the conditions that refuse the planar copies (planar_refusal)
};

// the form of K (is_v false) or of V of a case
static kv_form form_of(const fa_case & fc, const bool is_v) {
    switch (fc.form) {
        case KV_K_BLOCK_OFF: return is_v ? KV_OWN : KV_BLOCK_OFF;
        case KV_V_BLOCK_OFF: return is_v ? KV_BLOCK_OFF : KV_OWN;
        default:             return fc.form;
    }
}

static ggml_type type_v_of(const fa_case & fc) {
    return fc.type_v == GGML_TYPE_COUNT ? fc.type : fc.type_v;
}

// launch_fattn makes an F16 copy of K, of V
static bool k_copy(const fa_case & fc) {
    return fc.type != GGML_TYPE_F16;
}

static bool v_copy(const fa_case & fc) {
    return type_v_of(fc) != GGML_TYPE_F16 && fc.form != KV_V_IS_K;
}

static int64_t n_cells_of(const fa_case & fc) {
    return fc.n_kv*fc.n_seq + fc.n_extra;
}

// a prefill kernel of the 8 x 8 instance from pfvalu on takes the op: it reads K/V through the row list, or without a list through identity rows if the cells are a multiple of 64
static bool want_valu(const fa_case & fc) {
    return fc.gqa % 8 == 0 && (fc.list || n_cells_of(fc) % 64 == 0);
}

// qwen35moe.fa8q8 takes the op: up to 8 tokens and Q8_0 K/V, it reads the Q8_0 rows and launch_fattn makes no F16 copy
static bool want_fa8q8(const fa_case & fc) {
    return want_valu(fc) && fc.n_tok <= 8 && fc.type == GGML_TYPE_Q8_0 && type_v_of(fc) == GGML_TYPE_Q8_0;
}

// a prefill kernel from pfvalu on takes the op and reads F16 copies: launch_fattn is asked for the planar copies
static bool want_asked(const fa_case & fc) {
    return want_valu(fc) && !want_fa8q8(fc);
}

// F16 copies exist and a prefill kernel from pfvalu on reads them: the copies are read back for the byte comparison
static bool with_copies(const fa_case & fc) {
    return want_asked(fc) && (k_copy(fc) || v_copy(fc));
}

// the copies have the KV heads apart
static bool want_planar(const fa_case & fc) {
    return with_copies(fc) && fc.nh > 1 && fc.refusal == nullptr;
}

// qwen35moe.pfoffset places the copies of the op: launch_fattn makes a copy, 8 query heads per KV head. Not with qwen35moe.fa8q8, which gets no copy.
static bool want_offset(const fa_case & fc) {
    return fc.gqa == 8 && (k_copy(fc) || v_copy(fc)) && !want_fa8q8(fc);
}

// The conditions that refuse the planar copies of an op that asks for them, in the order of launch_fattn and of ggml_cuda_flash_attn_ext_f16_planar and joined by " + "; empty if none does.
// The library stops at the first one. All are listed, so that a case shows whether its condition is the only one that refuses.
// The entry and the device are not part of it: the fixture needs gfx1103 and has the entry on where it uses the result.
static std::string planar_refusal(const ggml_tensor * q, const ggml_tensor * k, const ggml_tensor * v) {
    std::string res;
    const auto add = [&res](const bool refuses, const std::string & what) {
        if (refuses) {
            res += (res.empty() ? "" : " + ") + what;
        }
    };
    add(v->view_src && (v->view_src == k || (v->view_src == k->view_src && v->view_offs == k->view_offs)), "V is a view of K");
    add(k->ne[2] < 2, "one KV head");
    add(q->ne[2] != 8*k->ne[2], "not 8 query heads per KV head");
    for (const ggml_tensor * t : { k, v }) {
        const std::string name = t == k ? "K" : "V";
        add(t->type != GGML_TYPE_Q8_0, name + " is not Q8_0");
        add(t->ne[0] != HS || t->ne[1] <= 0 || t->ne[2] != k->ne[2] || t->ne[3] != 1, name + " shape");
        add(t->nb[2] != ggml_row_size(GGML_TYPE_Q8_0, HS), name + " heads are not 272 bytes apart");
        add(t->nb[1] != t->ne[2]*t->nb[2], name + " rows are longer than their heads");
        add(!ggml_is_contiguously_allocated(t), name + " has gaps");
        add(uintptr_t(t->data) % sizeof(int) != 0, name + " is not 4-byte aligned");
        add(ggml_nelements(t)*int64_t(sizeof(ggml_fp16_t)) > INT32_MAX, name + " copy is 2 GiB or more");
    }
    return res;
}

// hip.fa_rows_f16 (ggml_cuda_flash_attn_ext_f16_n_rows): the rows of the compact copies, 0 if the copies hold all cells.
// A row list that names fewer rows than K and V have, copies of both K and V of Q8_0 (not with qwen35moe.fa8q8, not V a view of K), rows of whole blocks
// without gaps in the layout of the KV cache (the heads of a row side by side). The device (gfx1103) is not part of it, as in planar_refusal.
static int64_t compact_rows(const fa_case & fc, const ggml_tensor * k, const ggml_tensor * v, const ggml_tensor * rows) {
    if (!fc.list || want_fa8q8(fc) || !ggml_kperf_on(GGML_KPERF_HIP_FA_ROWS_F16)) {
        return 0;
    }
    if (v->view_src && (v->view_src == k || (v->view_src == k->view_src && v->view_offs == k->view_offs))) {
        return 0;
    }
    for (const ggml_tensor * t : { k, v }) {
        if (t->type != GGML_TYPE_Q8_0 || t->ne[0] % 32 != 0 || t->ne[3] != 1 || t->nb[0] != ggml_type_size(t->type) || !ggml_is_contiguously_allocated(t) || t->ne[2] > 65535) {
            return 0;
        }
        if (t->ne[2] > 1 && (t->nb[2] != ggml_row_size(t->type, t->ne[0]) || t->nb[1] != size_t(t->ne[2])*t->nb[2])) {
            return 0;
        }
    }
    const int64_t n = ggml_nelements(rows);
    return n < k->ne[1] && n < v->ne[1] ? n : 0;
}

// random K/V of a type: F16 values in [-1, 1], or Q8_0 / Q4_0 blocks with a scale in [0.005, 0.02] and random bytes behind it (Q8_0: int8 values in [-128, 127]).
// special: the blocks of the cells from n_seen on get scales of every class, no query sees those cells.
static void set_kv(ggml_tensor * t, std::mt19937 & gen, const fa_case & fc, const int64_t n_seen) {
    if (t->type == GGML_TYPE_F16) {
        std::uniform_real_distribution<float> dis(-1.0f, 1.0f);
        std::vector<ggml_fp16_t> h(ggml_nelements(t));
        for (ggml_fp16_t & x : h) {
            x = ggml_fp32_to_fp16(dis(gen));
        }
        ggml_backend_tensor_set(t, h.data(), 0, ggml_nbytes(t));
        return;
    }
    check(t->type == GGML_TYPE_Q8_0 || t->type == GGML_TYPE_Q4_0, "K/V type");
    check(!fc.special || (t->type == GGML_TYPE_Q8_0 && fc.form == KV_OWN), "special scales need Q8_0 tensors that are K and V");
    const size_t bs = ggml_type_size(t->type); // bytes of a block of 32 values: the scale, then the values
    static const uint16_t scales[] = { 0x7c00, 0xfc00, 0x7e00, 0xfe01, 0x0001, 0x8003, 0x03ff, 0x0000, 0x8000, 0x7bff, 0xfbff, 0x3c00 };
    std::uniform_real_distribution<float> dd(0.005f, 0.02f);
    std::uniform_int_distribution<int>    dq(-128, 127);
    std::vector<uint8_t> b(ggml_nbytes(t));
    const size_t cell_bytes = size_t(fc.nh)*(HS/32)*bs;
    size_t n_special = 0;
    for (size_t o = 0; o < b.size(); o += bs) {
        ggml_fp16_t d = ggml_fp32_to_fp16(dd(gen));
        if (fc.special && int64_t(o/cell_bytes) >= n_seen) {
            d = scales[n_special++ % (sizeof(scales)/sizeof(scales[0]))];
        }
        std::memcpy(b.data() + o, &d, 2);
        for (size_t j = 2; j < bs; ++j) {
            b[o + j] = uint8_t(int8_t(dq(gen)));
        }
    }
    ggml_backend_tensor_set(t, b.data(), 0, b.size());
}

constexpr size_t  GUARD      = 128;  // bytes with a pattern before a copy and behind it
constexpr uint8_t GUARD_BYTE = 0xa5;

struct fa_result {
    bool                 supported = true;
    std::vector<float>   out;
    std::vector<uint8_t> kc;             // the F16 copy of K, empty if it is not read or does not exist
    std::vector<uint8_t> vc;
    int64_t              n_rows    = 0;  // rows of a copy: the cells of K/V, or the rows of the lists for the compact copies of hip.fa_rows_f16
    std::vector<int32_t> rows;           // compact copies only: the row lists, copy row i is cell max(rows[i], 0) (V: +0 for rows[i] < 0)
    std::string          refusal;        // planar_refusal of the tensors of the op
    long                 guard_bad = -1; // guard bytes that the op changed, -1 if no pattern was written
    long                 list_bad  = -1; // entries of the identity list of the compact copies that are not their index, -1 if there is no list or it was not read
    bool                 v_end     = false; // the guard behind the copy of V was there
};

// a tensor that stands for n bytes of the device memory of the compute buffer of like
static ggml_tensor device_bytes(const ggml_tensor * like, const uintptr_t addr, const size_t n) {
    ggml_tensor probe = *like;
    probe.type     = GGML_TYPE_I8;
    probe.ne[0]    = int64_t(n);
    probe.ne[1]    = probe.ne[2] = probe.ne[3] = 1;
    probe.nb[0]    = 1;
    probe.nb[1]    = probe.nb[2] = probe.nb[3] = n;
    probe.view_src = nullptr;
    probe.data     = (void *) addr;
    return probe;
}

static void read_device(const ggml_tensor * like, const uintptr_t addr, std::vector<uint8_t> & dst) {
    const ggml_tensor probe = device_bytes(like, addr, dst.size());
    ggml_backend_tensor_get(&probe, dst.data(), 0, dst.size());
}

static void write_device(const ggml_tensor * like, const uintptr_t addr, const std::vector<uint8_t> & src) {
    ggml_tensor probe = device_bytes(like, addr, src.size());
    ggml_backend_tensor_set(&probe, src.data(), 0, src.size());
}

// K or V in a form from its tensor t: the tensor, or a view of a part of it, with the cells in front of the heads
static ggml_tensor * kv_of(ggml_context * ctx, ggml_tensor * t, const kv_form form, const int64_t nh, const int64_t n_cells) {
    const size_t head = t->nb[1];
    switch (form) {
        case KV_HEAD_STEP: t = ggml_view_3d(ctx, t, HS, nh, n_cells, 2*head, t->nb[2], 0);                       break;
        case KV_HEAD_GAP:  t = ggml_view_3d(ctx, t, HS, nh, n_cells, head,   t->nb[2], 0);                       break;
        case KV_BLOCK_OFF: t = ggml_view_3d(ctx, t, HS, nh, n_cells, head,   t->nb[2], ggml_type_size(t->type)); break;
        default: break;
    }
    return ggml_permute(ctx, t, 0, 2, 1, 3);
}

// the tensor of K or of V in a form: more heads or one more cell than K and V where these are views of a part, or a slice of the cells
// of each of the n_seq sequences
static ggml_tensor * kv_tensor(ggml_context * ctx, const ggml_type type, const kv_form form, const int64_t nh, const int64_t n_cells, const int64_t n_seq) {
    if (form == KV_SLICES) {
        return ggml_new_tensor_4d(ctx, type, HS, nh, n_cells/n_seq, n_seq);
    }
    const int64_t nh_t = form == KV_HEAD_STEP ? 2*nh : form == KV_HEAD_GAP ? nh + 1 : nh;
    const int64_t nc_t = form == KV_BLOCK_OFF ? n_cells + 1 : n_cells;
    return ggml_new_tensor_3d(ctx, type, HS, nh_t, nc_t);
}

// the result of one case on a backend
static fa_result run_case(ggml_backend_t be, const fa_case & fc, const uint32_t seed, const bool copies) {
    const int64_t n_cells = n_cells_of(fc);
    ggml_context * ctx = ggml_init({ ggml_tensor_overhead()*16 + ggml_graph_overhead(), nullptr, true });
    ggml_tensor * k0 = kv_tensor(ctx, fc.type, form_of(fc, false), fc.nh, n_cells, fc.n_seq);
    ggml_tensor * v0 = fc.form == KV_V_IS_K ? k0 : kv_tensor(ctx, type_v_of(fc), form_of(fc, true), fc.nh, n_cells, fc.n_seq);
    ggml_tensor * q0 = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, HS, fc.nh*fc.gqa, fc.n_tok, fc.n_seq);
    // without a list the mask has one column per cell (of the slice of the sequence)
    const int64_t n_cols = fc.list || fc.form == KV_SLICES ? fc.n_kv : n_cells;
    ggml_tensor * m  = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, n_cols, fc.n_tok, 1, fc.n_seq);
    ggml_tensor * r  = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, fc.n_kv, fc.n_seq);
    ggml_tensor * k  = kv_of(ctx, k0, form_of(fc, false), fc.nh, n_cells);
    ggml_tensor * v  = kv_of(ctx, v0, form_of(fc, true), fc.nh, n_cells);
    ggml_tensor * q  = ggml_permute(ctx, q0, 0, 2, 1, 3);
    const float scale = 1.0f/sqrtf(float(HS));
    ggml_tensor * o  = fc.list ? ggml_flash_attn_ext_rows(ctx, q, k, v, m, r, scale, 0.0f, 0.0f) : ggml_flash_attn_ext(ctx, q, k, v, m, scale, 0.0f, 0.0f);
    ggml_prec_set_acc(o, GGML_PREC_F32);
    fa_result res;
    if (!ggml_backend_supports_op(be, o)) {
        res.supported = false;
        ggml_free(ctx);
        return res;
    }
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, o);
    ggml_gallocr_t ga = ggml_gallocr_new(ggml_backend_get_default_buffer_type(be));
    check(ggml_gallocr_alloc_graph(ga, gf), "alloc");

    res.refusal = planar_refusal(q, k, v);

    // the places of ggml_cuda_flash_attn_ext_get_f16_extra_data: the copies that exist behind the output, 128-byte aligned.
    // With qwen35moe.pfoffset, for 8 query heads per KV head: each copy 128 bytes past a 256-byte boundary, the node is 256 bytes longer per copy.
    // Then the guards are inside the node: the padding in front of each copy, and behind the copy of K the padding in front of the copy of V.
    // Behind the copy of V the node has 128 bytes only if the copy starts 128 bytes behind the end of the copy of K.
    // Compact copies (hip.fa_rows_f16) have the rows of the lists, and the identity list follows the copy of V, 128-byte aligned: the node ends there.
    const bool    offset = fc.gqa == 8 && ggml_kperf_on(GGML_KPERF_QWEN35MOE_PFOFFSET);
    const int64_t n_list = compact_rows(fc, k, v, r);
    res.n_rows = n_list > 0 ? n_list : n_cells;
    const size_t n_copy = size_t(res.n_rows)*fc.nh*HS*sizeof(ggml_fp16_t);
    uintptr_t end = (uintptr_t) o->data + ggml_nbytes(o);
    uintptr_t kp  = 0;
    uintptr_t vp  = 0;
    for (uintptr_t * place : { &kp, &vp }) {
        if (place == &kp ? !k_copy(fc) : !v_copy(fc)) {
            continue;
        }
        end    = GGML_PAD(end, 128);
        *place = offset ? GGML_PAD(end, 256) + 128 : end;
        end   += (offset ? 256 : 0) + n_copy;
    }
    const uintptr_t end_v = end;
    uintptr_t lp = 0; // the identity list
    if (n_list > 0) {
        end  = GGML_PAD(end, 128);
        lp   = end;
        end += size_t(n_list)*sizeof(int32_t);
    }
    // the guards and the reads must stay inside the node: its allocation must end where the places above end
    check(!copies || end == (uintptr_t) o->data + ggml_backend_buffer_get_alloc_size(o->buffer, o), "the allocation of the op does not end where the fixture places the end of its copies");
    const bool guarded = copies && offset && k_copy(fc) && v_copy(fc);
    res.v_end = guarded && vp + n_copy + GUARD <= end_v;
    const uintptr_t guards[4] = { kp - GUARD, kp + n_copy, vp - GUARD, vp + n_copy };
    const int n_guards = !guarded ? 0 : res.v_end ? 4 : 3;
    if (guarded) {
        check(guards[0] >= (uintptr_t) o->data + ggml_nbytes(o) && guards[1] + GUARD <= guards[2], "guard places");
        const std::vector<uint8_t> pattern(GUARD, GUARD_BYTE);
        for (int g = 0; g < n_guards; ++g) {
            write_device(o, guards[g], pattern);
        }
    }
    if (copies && n_list > 0) {
        // no entry of the list has this pattern: an identity list that an earlier op left at the same place does not count
        write_device(o, lp, std::vector<uint8_t>(size_t(n_list)*sizeof(int32_t), GUARD_BYTE));
    }

    std::mt19937 gen(seed);
    {
        std::uniform_real_distribution<float> dis(-2.0f, 2.0f);
        std::vector<float> f(ggml_nelements(q0));
        for (float & x : f) {
            x = dis(gen);
        }
        ggml_backend_tensor_set(q0, f.data(), 0, ggml_nbytes(q0));
    }
    // special scales only behind the cells of the lists
    set_kv(k0, gen, fc, fc.n_kv*fc.n_seq);
    if (v0 != k0) {
        set_kv(v0, gen, fc, fc.n_kv*fc.n_seq);
    }
    {
        const ggml_fp16_t zero = ggml_fp32_to_fp16(0.0f);
        std::vector<int32_t> rows(fc.n_kv*fc.n_seq, -1);
        std::vector<ggml_fp16_t> mask(n_cols*fc.n_tok*fc.n_seq, ggml_fp32_to_fp16(-INFINITY));
        for (int64_t s = 0; s < fc.n_seq; ++s) {
            // list entry i of the sequence is cell s*n_kv + perm[i]: the cells of the batch are the last n_tok cells in position order.
            // Without a list the columns are the cells in order.
            std::vector<int32_t> perm(fc.n_used);
            for (int64_t i = 0; i < fc.n_used; ++i) {
                perm[i] = int32_t(i);
            }
            if (fc.list) {
                std::shuffle(perm.begin(), perm.end(), gen);
            }
            for (int64_t i = 0; i < fc.n_used; ++i) {
                rows[s*fc.n_kv + i] = int32_t(s*fc.n_kv + perm[i]);
            }
            // token t sees the cells up to its own one
            for (int64_t t = 0; t < fc.n_tok; ++t) {
                ggml_fp16_t * mt = mask.data() + (s*fc.n_tok + t)*n_cols;
                const int32_t last = int32_t(fc.n_used - fc.n_tok + t);
                for (int64_t i = 0; i < fc.n_used; ++i) {
                    if (perm[i] <= last) {
                        mt[(fc.list || fc.form == KV_SLICES ? 0 : s*fc.n_kv) + i] = zero;
                    }
                }
            }
        }
        if (fc.list) {
            ggml_backend_tensor_set(r, rows.data(), 0, ggml_nbytes(r));
        }
        if (n_list > 0) {
            res.rows = rows;
        }
        ggml_backend_tensor_set(m, mask.data(), 0, ggml_nbytes(m));
    }
    check(ggml_backend_graph_compute(be, gf) == GGML_STATUS_SUCCESS, "compute");
    res.out.resize(ggml_nelements(o));
    ggml_backend_tensor_get(o, res.out.data(), 0, ggml_nbytes(o));
    if (copies) {
        if (k_copy(fc)) {
            res.kc.resize(n_copy);
            read_device(o, kp, res.kc);
        }
        if (v_copy(fc)) {
            res.vc.resize(n_copy);
            read_device(o, vp, res.vc);
        }
        std::vector<uint8_t> g(GUARD);
        for (int i = 0; i < n_guards; ++i) {
            read_device(o, guards[i], g);
            res.guard_bad = std::max(res.guard_bad, 0L);
            for (const uint8_t x : g) {
                res.guard_bad += x != GUARD_BYTE;
            }
        }
        if (n_list > 0) {
            std::vector<uint8_t> lb(size_t(n_list)*sizeof(int32_t));
            read_device(o, lp, lb);
            res.list_bad = 0;
            for (int64_t i = 0; i < n_list; ++i) {
                int32_t x;
                std::memcpy(&x, lb.data() + i*sizeof(int32_t), sizeof(x));
                res.list_bad += x != i;
            }
        }
    }
    ggml_gallocr_free(ga);
    ggml_free(ctx);
    return res;
}

static std::vector<fa_case> make_cases() {
    std::vector<fa_case> cases;
    const ggml_type Q8 = GGML_TYPE_Q8_0;
    // whole output tiles and last tiles with fewer queries, batches of 9 to 63 tokens
    for (int64_t n_tok : { 9, 13, 17, 40, 63, 64, 512, 1024 }) {
        cases.push_back({ 8, 4096, 4000, n_tok, 2, 1, Q8, 0, true, false });
    }
    // 1 to 4 KV heads, cell counts that are not a multiple of the heads of a conversion block, scales of every class
    for (int64_t nh : { 1, 2, 3, 4 }) {
        for (int64_t n_extra : { 1, 3, 6 }) {
            cases.push_back({ 8, 4096, 4001, nh == 3 ? 40 : 64, nh, 1, Q8, n_extra, true, true });
        }
    }
    // two sequences
    cases.push_back({ 8, 4096, 3999, 64, 2, 2, Q8, 0, true, false });
    cases.push_back({ 8, 4096, 3999, 40, 2, 2, Q8, 5, true, true });
    cases.push_back({ 8, 4096, 3999, 512, 1, 2, Q8, 0, true, false });
    // few tiles on a long list: the blocks split the list inside a tile
    for (int64_t n_tok : { 9, 24, 40, 56 }) {
        cases.push_back({ 8, 32768, 32700, n_tok, 1, 1, Q8, 0, true, false });
        cases.push_back({ 8, 32768, 32700, n_tok, 2, 1, Q8, 3, true, false });
    }
    // the depth of the long prompts
    cases.push_back({ 8, 104960, 104764, 512, 2, 1, Q8, 0, true, false });
    cases.push_back({ 8, 104960, 104764, 40, 2, 1, Q8, 7, true, false });
    // no planar copy: 5 to 8 tokens (fa8q8), F16 K/V, GQA 4, no row list
    for (int64_t n_tok : { 5, 8 }) {
        cases.push_back({ 8, 4096, 4000, n_tok, 2, 1, Q8, 0, true, false });
    }
    for (int64_t n_tok : { 13, 64, 512 }) {
        cases.push_back({ 8, 4096, 4000, n_tok, 2, 1, GGML_TYPE_F16, 0, true, false });
        cases.push_back({ 4, 4096, 4000, n_tok, 4, 1, Q8, 0, true, false });
        cases.push_back({ 4, 4096, 4000, n_tok, 2, 1, Q8, 0, true, false });
    }
    cases.push_back({ 8, 4096, 4096, 64, 2, 1, Q8, 0, false, false });
    // Guard cases, each with 64 tokens (the case above with 64 tokens takes the planar copies) and with 512 tokens (the pfslice kernel where it takes the op).
    // The Q4_0 cases run only if the backend takes the op. A case names every condition that is false for its K and V, in the order of planar_refusal.
    const ggml_type F16 = GGML_TYPE_F16;
    const ggml_type Q4  = GGML_TYPE_Q4_0;
    const ggml_type ANY = GGML_TYPE_COUNT;
    for (int64_t n_tok : { 64, 512 }) {
        cases.push_back({  8, 4096, 4000, n_tok, 2, 1, Q8,  0, true, false, ANY, KV_V_IS_K,    "V is a view of K" });
        cases.push_back({  8, 4096, 4000, n_tok, 2, 1, Q8,  0, true, false, F16, KV_OWN,       "V is not Q8_0 + V heads are not 272 bytes apart" });
        cases.push_back({  8, 4096, 4000, n_tok, 2, 1, F16, 0, true, false, Q8,  KV_OWN,       "K is not Q8_0 + K heads are not 272 bytes apart" });
        cases.push_back({  8, 4096, 4000, n_tok, 2, 1, Q4,  0, true, false, ANY, KV_OWN,       "K is not Q8_0 + K heads are not 272 bytes apart + V is not Q8_0 + V heads are not 272 bytes apart" });
        cases.push_back({  8, 4096, 4000, n_tok, 2, 1, Q8,  0, true, false, ANY, KV_HEAD_STEP, "K heads are not 272 bytes apart + K has gaps + V heads are not 272 bytes apart + V has gaps" });
        cases.push_back({  8, 4096, 4000, n_tok, 2, 1, Q8,  0, true, false, ANY, KV_HEAD_GAP,  "K rows are longer than their heads + K has gaps + V rows are longer than their heads + V has gaps" });
        cases.push_back({  8, 4096, 4000, n_tok, 2, 1, Q8,  0, true, false, ANY, KV_BLOCK_OFF, "K is not 4-byte aligned + V is not 4-byte aligned" });
        cases.push_back({ 16, 4096, 4000, n_tok, 2, 1, Q8,  0, true, false, ANY, KV_OWN,       "not 8 query heads per KV head" });
    }
    // the alignment condition alone, in the first and in the second pass of the loop over K and V
    for (int64_t n_tok : { 64, 512 }) {
        cases.push_back({  8, 4096, 4000, n_tok, 2, 1, Q8,  0, true, false, ANY, KV_K_BLOCK_OFF, "K is not 4-byte aligned" });
        cases.push_back({  8, 4096, 4000, n_tok, 2, 1, Q8,  0, true, false, ANY, KV_V_BLOCK_OFF, "V is not 4-byte aligned" });
    }
    // no row list and a slice per sequence: pfvalu takes the op (identity rows), the planar copies need one slice
    for (int64_t n_tok : { 64, 512 }) {
        cases.push_back({  8, 4096, 4000, n_tok, 2, 2, Q8,  0, false, false, ANY, KV_SLICES, "K shape + V shape" });
    }
    return cases;
}

static const char * form_name(const kv_form form) {
    switch (form) {
        case KV_V_IS_K:      return ", V a view of K";
        case KV_HEAD_STEP:   return ", every second head of the tensors";
        case KV_HEAD_GAP:    return ", the first heads of the tensors";
        case KV_BLOCK_OFF:   return ", views at 34 bytes";
        case KV_K_BLOCK_OFF: return ", K a view at 34 bytes";
        case KV_V_BLOCK_OFF: return ", V a view at 34 bytes";
        case KV_SLICES:      return ", a slice per sequence";
        default:             return "";
    }
}

constexpr uint64_t FNV_BASIS = 0xcbf29ce484222325ull;

static uint64_t fnv(uint64_t h, const void * p, const size_t n) {
    for (size_t j = 0; j < n; ++j) {
        h = (h ^ ((const unsigned char *) p)[j])*0x100000001b3ull;
    }
    return h;
}

int main(int argc, char ** argv) {
    // ABS_LIBDIR [--preflight]; "ABS_LIBDIR --ref MODE FILE" is a reference run that the fixture starts (MODE: one of modes below)
    const bool preflight  = argc == 3 && std::strcmp(argv[2], "--preflight") == 0;
    const bool ref        = argc == 5 && std::strcmp(argv[2], "--ref") == 0;
    const bool ref_fa     = ref && std::strcmp(argv[3], "fa-ref") == 0;
    const bool ref_planar = ref && std::strcmp(argv[3], "planar") == 0; // qwen35moe.pfplanar and hip.fa_rows_f16 off: the row conversion of all cells, the copies go to the file
    const bool ref_offset = ref && std::strcmp(argv[3], "offset") == 0; // only qwen35moe.pfoffset off: the planar copies at other places, their hashes go to the file
    const bool ref_rows   = ref && std::strcmp(argv[3], "rows")   == 0; // only hip.fa_rows_f16 off: the planar copies of all cells, a hash per head goes to the file
    const bool ref_known  = ref_fa || ref_planar || ref_offset || ref_rows || (ref && (std::strcmp(argv[3], "keep") == 0 || std::strcmp(argv[3], "qpre") == 0));
    if ((argc != 2 && !preflight && !ref_known) || !fa_ref_dir_ok(argv[1])) {
        return fa_ref_usage("q35moe-hip-pfplanar ABS_LIBDIR [--preflight]");
    }
    if (preflight) {
        return fa_ref_setup({}) ? 0 : 2;
    }
    setenv("GGML_KPERF_TRACE", "qwen35moe.pfplanar,qwen35moe.pfvalu,qwen35moe.fa8q8,qwen35moe.pfoffset", 1);
    if (ref_fa && !fa_ref_setup({})) {
        return 2;
    }
    const bool on = ggml_kperf_on(GGML_KPERF_QWEN35MOE_PFPLANAR);
    check(ref ? on == !(ref_fa || ref_planar) : on, ref ? "a reference run has the wrong entries off" : "qwen35moe.pfplanar is off (GGML_KPERF_OFF)");
    check(ref_fa || (ggml_kperf_on(GGML_KPERF_QWEN35MOE_PFVALU) && ggml_kperf_on(GGML_KPERF_QWEN35MOE_FA8Q8)), "qwen35moe.pfvalu or fa8q8 is off (GGML_KPERF_OFF)");
    check(ref_fa || ggml_kperf_on(GGML_KPERF_QWEN35MOE_PFOFFSET) == !ref_offset, "qwen35moe.pfoffset is off (GGML_KPERF_OFF), or on in the run that has it off");
    check(ref || (ggml_kperf_on(GGML_KPERF_QWEN35MOE_PFQPRE) && ggml_kperf_on(GGML_KPERF_QWEN35MOE_PFKEEP)), "qwen35moe.pfqpre or pfkeep is off (GGML_KPERF_OFF)");
    check(ref_fa || ggml_kperf_on(GGML_KPERF_HIP_FA_ROWS_F16) == !(ref_planar || ref_rows), "hip.fa_rows_f16 is off (GGML_KPERF_OFF), or on in a run that has it off");

    ggml_log_set(log_callback, nullptr);
    ggml_backend_load_all_from_path(argv[1]);
    ggml_backend_t hip = ggml_backend_init_by_name("ROCm0", nullptr);
    check(hip != nullptr, "backend ROCm0");
    const std::vector<fa_case> cases = make_cases();
    int n_want   = 0;
    int n_copies = 0;
    for (const fa_case & fc : cases) {
        n_want   += want_planar(fc) ? 1 : 0;
        n_copies += with_copies(fc) && fc.refusal == nullptr ? 1 : 0;
    }

    if (ref) {
        // per case: the output; in the run with pfplanar off the copies, in the run with only pfoffset off their hashes, in the run with only
        // hip.fa_rows_f16 off a hash per head of the copies, head h of cell r at r*n_heads + h.
        // Then the numbers of hits, of "not used" lines, of changed guard bytes, of Q35MOE_PFOFFSET_HIT lines and of bad identity list entries.
        FILE * f = std::fopen(argv[4], "wb");
        check(f != nullptr, "reference file");
        long guard_bad = 0;
        long list_bad  = 0;
        for (size_t i = 0; i < cases.size(); ++i) {
            const fa_case & fc = cases[i];
            const bool copies = (ref_planar || ref_offset || ref_rows) && with_copies(fc);
            const fa_result res = run_case(hip, fc, uint32_t(9000 + i), copies);
            check(std::fwrite(res.out.data(), sizeof(float), res.out.size(), f) == res.out.size(), "write");
            if (ref_planar && copies) {
                check(std::fwrite(res.kc.data(), 1, res.kc.size(), f) == res.kc.size(), "write");
                check(std::fwrite(res.vc.data(), 1, res.vc.size(), f) == res.vc.size(), "write");
            }
            if (ref_offset && copies) {
                const uint64_t h[2] = { fnv(FNV_BASIS, res.kc.data(), res.kc.size()), fnv(FNV_BASIS, res.vc.data(), res.vc.size()) };
                check(std::fwrite(h, sizeof(h), 1, f) == 1, "write");
            }
            if (ref_rows && copies) {
                const size_t hb     = HS*sizeof(ggml_fp16_t);
                const bool   planar = want_planar(fc);
                for (const std::vector<uint8_t> * pc : { &res.kc, &res.vc }) {
                    if (pc->empty()) {
                        continue;
                    }
                    std::vector<uint64_t> h(size_t(res.n_rows)*fc.nh);
                    for (int64_t row = 0; row < res.n_rows; ++row) {
                        for (int64_t hd = 0; hd < fc.nh; ++hd) {
                            h[row*fc.nh + hd] = fnv(FNV_BASIS, pc->data() + (planar ? hd*res.n_rows + row : row*fc.nh + hd)*hb, hb);
                        }
                    }
                    check(std::fwrite(h.data(), sizeof(uint64_t), h.size(), f) == h.size(), "write");
                }
            }
            if (ref_planar || ref_rows) {
                guard_bad += std::max(res.guard_bad, 0L);
            }
            list_bad += std::max(res.list_bad, 0L);
        }
        const int counts[5] = { g_planar, g_unused, int(std::min(guard_bad, 1000000L)), g_offset, int(std::min(list_bad, 1000000L)) };
        check(std::fwrite(counts, sizeof(counts), 1, f) == 1, "write");
        check(std::fclose(f) == 0, "close");
        // the counts of this run alone are checked here: a failed one stops the fixture at this run (exit 1), so a reference run after it
        // that stops in its preflight (exit 2) cannot hide it
        const bool planar_off = ref_planar || ref_fa;
        check(g_planar == (planar_off ? 0 : n_want), planar_off ? "a run with qwen35moe.pfplanar off took planar copies" :
            "a run with pfkeep, pfqpre, pfoffset or fa_rows_f16 off did not take the planar copies for each op");
        check(ref_fa || g_unused == 0, "a prefill kernel is not used (occupancy)");
        check(!ref_planar || guard_bad == 0, "the row conversion changed guard bytes: the fixture reads the wrong places");
        check(!ref_rows || guard_bad == 0, "the planar copies of all cells (hip.fa_rows_f16 off) changed guard bytes");
        check(!ref_offset || g_offset == 0, "qwen35moe.pfoffset placed the copies in the run that has it off");
        check(!(ref_planar || ref_offset || ref_rows) || list_bad == 0, "an identity list of the compact copies is not 0 .. n-1");
        ggml_backend_free(hip);
        return 0;
    }

    // the reference runs first: their files are read case by case
    constexpr int N_REF = 6;
    const char * modes[N_REF] = { "planar", "keep", "qpre", "fa-ref", "offset", "rows" };
    std::vector<FILE *> refs;
    for (int r = 0; r < N_REF; ++r) {
        if (!set_ref_off(modes[r])) {
            std::printf("INVALID setup: GGML_KPERF_OFF of the reference run %s is not set\n", modes[r]);
            return 2;
        }
        FILE * f = nullptr;
        const int rc = fa_ref_run("q35moe-hip-pfplanar", argv[1], modes[r], &f);
        if (rc != 0) {
            return rc; // 1: the reference run failed; 2: invalid setup, the runs before it passed their own checks and no check has run here
        }
        refs.push_back(f);
    }

    long n_diff        = 0;
    long n_hit_bad     = 0;
    long n_ask_bad     = 0; // cases whose trace lines or conditions do not explain the copies that the op took
    long n_copy_ops    = 0;
    long n_compact     = 0; // of these: ops with the compact copies of hip.fa_rows_f16
    long n_v_end       = 0; // ops with the guard behind the copy of V, without the guard cases
    long n_skipped     = 0;
    long n_guard       = 0; // guard cases that ran
    long n_guard_ok    = 0; // of these: asked for the planar copies, took none, refused by the conditions of the case
    long n_guard_alone = 0; // of these: one condition alone refuses
    long n_guard_ops   = 0; // guard cases whose copies were compared
    long n_list_bad    = 0; // entries of the identity lists that are not their index
    int  n_base        = 0; // cases that are not guard cases: they come first, the hashes are theirs
    int  n_want_offset = 0; // ops that ran and must have a Q35MOE_PFOFFSET_HIT line
    uint64_t hash       = FNV_BASIS;
    uint64_t hash_copy  = FNV_BASIS;
    uint64_t hash_guard = FNV_BASIS;
    for (size_t i = 0; i < cases.size(); ++i) {
        const fa_case & fc = cases[i];
        const bool is_guard = fc.refusal != nullptr;
        check(is_guard || size_t(n_base) == i, "a guard case in front of another case");
        n_base += !is_guard;
        const int p0 = g_planar, a0 = g_valu - g_q8;
        const fa_result got = run_case(hip, fc, uint32_t(9000 + i), with_copies(fc));
        const int hits  = g_planar - p0;
        const int asked = g_valu - g_q8 - a0;
        n_hit_bad += hits != (want_planar(fc) ? 1 : 0);
        if (got.supported) {
            n_ask_bad += asked != (want_asked(fc) ? 1 : 0) || hits != (asked == 1 && got.refusal.empty() ? 1 : 0);
        }
        if (is_guard && got.supported) {
            n_guard++;
            const bool ok = asked == 1 && hits == 0 && got.refusal == fc.refusal;
            n_guard_ok    += ok;
            n_guard_alone += ok && got.refusal.find(" + ") == std::string::npos;
        }
        // only the Q4_0 guard cases may be left out
        check(got.supported || !is_guard || fc.type == GGML_TYPE_Q4_0, "the backend does not take a guard case");

        const int64_t n_cells = n_cells_of(fc);
        const size_t  hb      = HS*sizeof(ggml_fp16_t); // bytes of a head
        long diff[N_REF] = {};
        long copy_diff      = -1; // bytes of the copies that are not the bytes of the row conversion: at their planar place, or at the same place if the op takes no planar copies
        long copy_diff_off  = -1; // copies that are not the ones of the run with pfoffset off
        long copy_diff_rows = -1; // heads of the planar copies of all cells (hip.fa_rows_f16 off) that are not the heads of the row conversion
        std::vector<uint64_t> row_hash[2]; // a hash per head of the row conversion of K and of V, head h of cell r at r*n_heads + h
        for (size_t r = 0; r < refs.size(); ++r) {
            std::vector<float> want(got.out.size());
            check(std::fread(want.data(), sizeof(float), want.size(), refs[r]) == want.size(), "read");
            for (size_t j = 0; j < want.size(); ++j) {
                diff[r] += std::memcmp(&want[j], &got.out[j], sizeof(float)) != 0;
            }
            if (r == 0 && with_copies(fc) && got.supported) {
                // the copies of the row conversion hold all cells; copy row i of the op is cell i, or the cell of list entry i for compact copies
                const int64_t n_rows  = got.n_rows;
                const bool    planar  = want_planar(fc);
                const bool    compact = !got.rows.empty();
                copy_diff = 0;
                check(got.kc.size() == (k_copy(fc) ? size_t(n_rows)*fc.nh*hb : 0) && got.vc.size() == (v_copy(fc) ? size_t(n_rows)*fc.nh*hb : 0), "copy size");
                check(compact ? int64_t(got.rows.size()) == n_rows && n_rows < n_cells : n_rows == n_cells, "rows of the copies");
                for (int c = 0; c < 2; ++c) {
                    const std::vector<uint8_t> & pc = c == 0 ? got.kc : got.vc;
                    if (pc.empty()) {
                        continue;
                    }
                    std::vector<uint8_t> rowc(size_t(n_cells)*fc.nh*hb);
                    check(std::fread(rowc.data(), 1, rowc.size(), refs[r]) == rowc.size(), "read");
                    // a padding entry (negative row): the K copy holds the cell of the first entry of its list, the V copy +0, as the kernels
                    // take them (ggml_cuda_fa_row); +0 for both if the first entry is padding too
                    const std::vector<uint8_t> zeros(hb, 0);
                    for (int64_t row = 0; row < n_rows; ++row) {
                        int64_t entry = compact ? got.rows[row] : row;
                        if (entry < 0) {
                            entry = got.rows[(row / fc.n_kv)*fc.n_kv];
                        }
                        const int64_t cell = std::max<int64_t>(entry, 0);
                        const bool    zero = compact && got.rows[row] < 0 && (c == 1 || entry < 0);
                        check(cell < n_cells, "a row list names a cell behind K/V");
                        for (int64_t h = 0; h < fc.nh; ++h) {
                            const uint8_t * a = pc.data() + (planar ? h*n_rows + row : row*fc.nh + h)*hb;
                            const uint8_t * b = zero ? zeros.data() : rowc.data() + (cell*fc.nh + h)*hb;
                            if (std::memcmp(a, b, hb) != 0) {
                                for (size_t j = 0; j < hb; ++j) {
                                    copy_diff += a[j] != b[j];
                                }
                            }
                        }
                    }
                    row_hash[c].resize(size_t(n_cells)*fc.nh);
                    for (size_t j = 0; j < row_hash[c].size(); ++j) {
                        row_hash[c][j] = fnv(FNV_BASIS, rowc.data() + j*hb, hb);
                    }
                    if (!is_guard) {
                        hash_copy = fnv(hash_copy, pc.data(), pc.size());
                    }
                }
                n_copy_ops  += !is_guard;
                n_compact   += !is_guard && compact;
                n_guard_ops += is_guard;
            }
            if (r == 4 && with_copies(fc)) {
                uint64_t h[2];
                check(std::fread(h, sizeof(h), 1, refs[r]) == 1, "read");
                if (got.supported) {
                    copy_diff_off = (h[0] != fnv(FNV_BASIS, got.kc.data(), got.kc.size())) + (h[1] != fnv(FNV_BASIS, got.vc.data(), got.vc.size()));
                }
            }
            if (r == 5 && with_copies(fc) && got.supported) {
                copy_diff_rows = 0;
                for (int c = 0; c < 2; ++c) {
                    if (c == 0 ? !k_copy(fc) : !v_copy(fc)) {
                        continue;
                    }
                    std::vector<uint64_t> h(size_t(n_cells)*fc.nh);
                    check(std::fread(h.data(), sizeof(uint64_t), h.size(), refs[r]) == h.size(), "read");
                    check(row_hash[c].size() == h.size(), "the row conversion for the run with hip.fa_rows_f16 off");
                    for (size_t j = 0; j < h.size(); ++j) {
                        copy_diff_rows += h[j] != row_hash[c][j];
                    }
                }
            }
        }
        long n_nonfinite = 0;
        for (size_t j = 0; j < got.out.size(); ++j) {
            n_nonfinite += !std::isfinite(got.out[j]);
        }
        if (is_guard) {
            hash_guard = fnv(hash_guard, got.out.data(), got.out.size()*sizeof(float));
        } else {
            hash = fnv(hash, got.out.data(), got.out.size()*sizeof(float));
        }
        const std::string types = std::string(ggml_type_name(fc.type)) + (type_v_of(fc) != fc.type ? std::string("/") + ggml_type_name(type_v_of(fc)) : "");
        std::printf("gqa %lld %-4s %s %6lld (%6lld cells used, %6lld cells), %4lld tokens, %lld KV heads, %lld sequences%s%s%s, planar copies asked for %d (expected %d), refused by: %s%s%s, pfplanar %d (expected %d): copies of %lld rows%s, %ld bytes differ from the row conversion, %ld copies differ from the run with pfoffset off, %ld heads of all cells differ (fa_rows_f16 off), %ld guard bytes changed, %ld bad identity list entries; values that differ: %ld/%zu (pfplanar off), %ld (pfkeep off), %ld (pfqpre off), %ld (FA entries off), %ld (pfoffset off), %ld (fa_rows_f16 off), %ld not finite\n",
            (long long) fc.gqa, types.c_str(), fc.list ? "list" : "no list", (long long) fc.n_kv, (long long) fc.n_used, (long long) n_cells,
            (long long) fc.n_tok, (long long) fc.nh, (long long) fc.n_seq, fc.special ? ", special scales" : "", form_name(fc.form), got.supported ? "" : ", not supported: skipped",
            asked, want_asked(fc) ? 1 : 0, got.refusal.empty() ? "nothing" : got.refusal.c_str(), is_guard ? ", expected: " : "", is_guard ? fc.refusal : "",
            hits, want_planar(fc) ? 1 : 0, (long long) got.n_rows, got.rows.empty() ? "" : " (compact)", copy_diff, copy_diff_off, copy_diff_rows, got.guard_bad, got.list_bad,
            diff[0], got.out.size(), diff[1], diff[2], diff[3], diff[4], diff[5], n_nonfinite);
        n_skipped     += !got.supported;
        n_want_offset += got.supported && want_offset(fc);
        n_v_end       += got.v_end && !is_guard;
        n_list_bad    += got.list_bad > 0 ? got.list_bad : 0;
        n_diff += diff[0] + diff[1] + diff[2] + diff[3] + diff[4] + diff[5] + n_nonfinite + (copy_diff > 0 ? copy_diff : 0) + (copy_diff_off > 0 ? copy_diff_off : 0) +
            (copy_diff_rows > 0 ? copy_diff_rows : 0) + (got.guard_bad > 0 ? got.guard_bad : 0);
    }
    int ref_counts[N_REF][5];
    for (size_t r = 0; r < refs.size(); ++r) {
        check(std::fread(ref_counts[r], sizeof(ref_counts[r]), 1, refs[r]) == 1, "read");
        check(std::fgetc(refs[r]) == EOF, "a reference file has more data than the cases");
        std::fclose(refs[r]);
    }

    std::printf("hash %016llx, copies hash %016llx (%ld ops, %ld with compact copies, %ld with the guard behind V), pfplanar hits %d of %d ops (reference runs: pfplanar off %d, pfkeep off %d, pfqpre off %d, FA entries off %d, pfoffset off %d, fa_rows_f16 off %d), not used lines %d (reference runs %d / %d / %d / %d / %d), guard bytes changed by the row conversion %d, by the planar copies of all cells %d, cases skipped %ld\n",
        (unsigned long long) hash, (unsigned long long) hash_copy, n_copy_ops, n_compact, n_v_end, g_planar, n_want, ref_counts[0][0], ref_counts[1][0], ref_counts[2][0], ref_counts[3][0], ref_counts[4][0], ref_counts[5][0],
        g_unused, ref_counts[0][1], ref_counts[1][1], ref_counts[2][1], ref_counts[4][1], ref_counts[5][1], ref_counts[0][2], ref_counts[5][2], n_skipped);
    std::printf("hash of the guard cases %016llx: %ld cases ran, %ld of them asked for the planar copies, took none and were refused by their conditions (%ld by one condition alone), copies compared for %ld; pfoffset lines %d of %d ops (run with pfoffset off: %d); bad identity list entries %ld (run with pfoffset off: %d)\n",
        (unsigned long long) hash_guard, n_guard, n_guard_ok, n_guard_alone, n_guard_ops, g_offset, n_want_offset, ref_counts[4][3], n_list_bad, ref_counts[4][4]);
    check(n_hit_bad == 0, "an op did not take the planar copies as expected");
    check(n_ask_bad == 0, "the trace lines and the conditions of an op do not explain the copies that it took");
    check(n_guard > 0 && n_guard_ok == n_guard && n_guard_ops == n_guard, "a guard case was not refused by its conditions, or its copies were not compared");
    check(n_guard_alone > 0, "no guard case is refused by one condition alone");
    check(n_copy_ops == n_copies && n_v_end > 0, "the copies were not compared for each op with copies, or no op had the guard behind the copy of V");
    check(n_compact > 0, "no op had the compact copies of hip.fa_rows_f16");
    check(g_offset == n_want_offset, "qwen35moe.pfoffset did not place the copies as expected");
    check(g_unused == 0, "a prefill kernel is not used (occupancy)");
    check(n_list_bad == 0, "an identity list of the compact copies is not 0 .. n-1");
    check(n_diff == 0, "pfplanar is not bit-exact");
    std::printf("PASS bit-exact qwen35moe.pfplanar, %zu cases\n", cases.size());
    ggml_backend_free(hip);
    return 0;
}
