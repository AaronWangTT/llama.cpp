// the copy paths of the CUDA / HIP backend (ggml/src/ggml-cuda/cpy-path.h) on tensors and views made by ggml: host code, no device

#include "../ggml/src/ggml-cuda/cpy-path.h"

#include "ggml.h"

#include <cstdio>
#include <initializer_list>

static int n_failed = 0;

// ne0 x nrows elements of type; pad_blocks > 0: a view of the first ne0 elements of each row of a tensor with pad_blocks more blocks per row
static ggml_tensor * rows(ggml_context * ctx, ggml_type type, int64_t ne0, int64_t nrows, int64_t pad_blocks) {
    if (pad_blocks == 0) {
        return ggml_new_tensor_2d(ctx, type, ne0, nrows);
    }
    ggml_tensor * parent = ggml_new_tensor_2d(ctx, type, ne0 + pad_blocks*ggml_blck_size(type), nrows);
    return ggml_view_2d(ctx, parent, ne0, nrows, parent->nb[1], 0);
}

// want_ok false: no 2D copy; else exactly these width / height / pitches
static void check_2d(const char * name, const ggml_tensor * src, const ggml_tensor * dst, bool want_ok,
        size_t want_width = 0, size_t want_height = 0, size_t want_spitch = 0, size_t want_dpitch = 0) {
    size_t width = 0, height = 0, spitch = 0, dpitch = 0;
    const bool ok = ggml_cuda_cpy_as_memcpy_2d(src, dst, width, height, spitch, dpitch);
    const bool pass = ok == want_ok && (!ok || (width == want_width && height == want_height && spitch == want_spitch && dpitch == want_dpitch));
    if (pass) {
        printf("ok   2d %s\n", name);
        return;
    }
    n_failed++;
    printf("FAIL 2d %s: got %d width %zu height %zu spitch %zu dpitch %zu, want %d width %zu height %zu spitch %zu dpitch %zu\n", name,
        ok, width, height, spitch, dpitch, want_ok, want_width, want_height, want_spitch, want_dpitch);
}

static void check_dup(const char * name, const ggml_tensor * op, bool want) {
    const bool got = ggml_cuda_dup_supported(op->src[0], op);
    if (got == want) {
        printf("ok   dup %s\n", name);
        return;
    }
    n_failed++;
    printf("FAIL dup %s: got %d, want %d\n", name, got, want);
}

int main() {
    ggml_init_params params = { 256*ggml_tensor_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(params);

    // types with one element per block: the rows of a padded view are one 2D copy
    check_2d("f32 padded src", rows(ctx, GGML_TYPE_F32, 8, 4, 8), rows(ctx, GGML_TYPE_F32, 8, 4, 0), true, 32, 4, 64, 32);
    check_2d("f32 padded dst", rows(ctx, GGML_TYPE_F32, 8, 4, 0), rows(ctx, GGML_TYPE_F32, 8, 4, 8), true, 32, 4, 32, 64);
    check_2d("f16 padded both", rows(ctx, GGML_TYPE_F16, 8, 4, 2), rows(ctx, GGML_TYPE_F16, 8, 4, 1), true, 16, 4, 20, 18);
    check_2d("bf16 padded src", rows(ctx, GGML_TYPE_BF16, 8, 4, 8), rows(ctx, GGML_TYPE_BF16, 8, 4, 0), true, 16, 4, 32, 16);
    check_2d("i8 padded src", rows(ctx, GGML_TYPE_I8, 8, 4, 8), rows(ctx, GGML_TYPE_I8, 8, 4, 0), true, 8, 4, 16, 8);
    check_2d("i32 padded src", rows(ctx, GGML_TYPE_I32, 8, 4, 8), rows(ctx, GGML_TYPE_I32, 8, 4, 0), true, 32, 4, 64, 32);
    check_2d("f8_e4m3 padded src", rows(ctx, GGML_TYPE_F8_E4M3, 8, 4, 8), rows(ctx, GGML_TYPE_F8_E4M3, 8, 4, 0), true, 8, 4, 16, 8);

    // no 2D copy: fully contiguous (the 1D copy), another type, a transposed source, more than one dim above the rows
    check_2d("f32 contiguous", rows(ctx, GGML_TYPE_F32, 8, 4, 0), rows(ctx, GGML_TYPE_F32, 8, 4, 0), false);
    check_2d("f32 to f16", rows(ctx, GGML_TYPE_F32, 8, 4, 8), rows(ctx, GGML_TYPE_F16, 8, 4, 0), false);
    check_2d("f32 transposed src", ggml_transpose(ctx, rows(ctx, GGML_TYPE_F32, 4, 8, 0)), rows(ctx, GGML_TYPE_F32, 8, 4, 0), false);
    {
        ggml_tensor * parent = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 16, 4, 2);
        ggml_tensor * src    = ggml_view_3d(ctx, parent, 8, 4, 2, parent->nb[1], parent->nb[2], 0);
        check_2d("f32 padded 3d", src, ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 8, 4, 2), false);
    }

    // block types: never a 2D copy; in the padded views the row pitch is larger than block bytes x ne[0], so that width would pass the pitch check
    check_2d("q8_0 padded both", rows(ctx, GGML_TYPE_Q8_0, 64, 4, 65), rows(ctx, GGML_TYPE_Q8_0, 64, 4, 65), false);
    check_2d("q4_0 padded both", rows(ctx, GGML_TYPE_Q4_0, 64, 4, 65), rows(ctx, GGML_TYPE_Q4_0, 64, 4, 65), false);
    check_2d("q4_k padded both", rows(ctx, GGML_TYPE_Q4_K, 256, 4, 256), rows(ctx, GGML_TYPE_Q4_K, 256, 4, 256), false);
    check_2d("q8_0 packed src", rows(ctx, GGML_TYPE_Q8_0, 64, 4, 0), rows(ctx, GGML_TYPE_Q8_0, 64, 4, 65), false);
    check_2d("q8_0 pitch = block size x ne0", rows(ctx, GGML_TYPE_Q8_0, 64, 4, 62), rows(ctx, GGML_TYPE_Q8_0, 64, 4, 62), false);
    check_2d("q8_0 contiguous", rows(ctx, GGML_TYPE_Q8_0, 64, 4, 0), rows(ctx, GGML_TYPE_Q8_0, 64, 4, 0), false);

    // DUP / CONT: supported exactly when ggml_cuda_cpy has a path (1D, 2D or a strided kernel of the type)
    auto permuted = [&](ggml_type type) {
        return ggml_permute(ctx, ggml_new_tensor_3d(ctx, type, 64, 4, 3), 0, 2, 1, 3);
    };
    check_dup("q8_0 cont of a permuted view", ggml_cont(ctx, permuted(GGML_TYPE_Q8_0)), false);
    check_dup("q4_0 dup of a permuted view", ggml_dup(ctx, permuted(GGML_TYPE_Q4_0)), false);
    check_dup("q8_0 dup_inplace of a padded view", ggml_dup_inplace(ctx, rows(ctx, GGML_TYPE_Q8_0, 64, 4, 65)), false);
    check_dup("q8_0 cont of a contiguous tensor", ggml_cont(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, 64, 4)), true);
    check_dup("i8 cont of a transposed view", ggml_cont(ctx, ggml_transpose(ctx, rows(ctx, GGML_TYPE_I8, 8, 4, 0))), false);
    check_dup("i8 cont of a padded view", ggml_cont(ctx, rows(ctx, GGML_TYPE_I8, 8, 4, 8)), true);
    check_dup("i8 dup_inplace of a padded view", ggml_dup_inplace(ctx, rows(ctx, GGML_TYPE_I8, 8, 4, 8)), true);
    for (ggml_type type : { GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16, GGML_TYPE_F8_E4M3, GGML_TYPE_I32, GGML_TYPE_I16 }) {
        char name[64];
        snprintf(name, sizeof(name), "%s cont of a permuted view", ggml_type_name(type));
        check_dup(name, ggml_cont(ctx, permuted(type)), true);
    }
    {
        // not made by ggml_dup / ggml_cont: another destination type
        ggml_tensor * op = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, 64, 3, 4);
        op->op     = GGML_OP_CONT;
        op->src[0] = permuted(GGML_TYPE_F32);
        check_dup("f32 to f16", op, false);
    }

    ggml_free(ctx);

    printf("test-cuda-cpy-path: %d failed\n", n_failed);
    return n_failed == 0 ? 0 : 1;
}
