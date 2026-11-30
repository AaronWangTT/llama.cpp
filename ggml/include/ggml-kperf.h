#pragma once

#include "ggml.h"

#include <stddef.h>

// Fast paths of the native gfx1103 HIP build: one table for all of them.
// A bit-exact entry is on by default. A lossy entry is off by default, its variable set to 1 turns it on.
// Set a lossy variable per model (llama-server presets: the env key of the model section), not for all models: a lossy entry acts on every architecture that reaches its path.
//   env = GGML_QWEN35_Q6K_MMQ=1
// Each path keeps its own guards (device, architecture, shapes); an entry that is on only allows the path.
// The host family is CPU code of libllama and the server: it acts with any backend and for every architecture, as the hip family does for the HIP build.
// Upstream variables that also keep paths off: GGML_CUDA_DISABLE_FUSION, GGML_CUDA_DISABLE_GRAPHS, GGML_CUDA_GRAPH_OPT (here any value but 0, upstream only 1), GGML_CUDA_ENABLE_UNIFIED_MEMORY, GGML_CUDA_CUBLAS_COMPUTE_TYPE, ROCBLAS_USE_HIPBLASLT, ROCBLAS_TENSILE_LIBPATH, ROCBLAS_TENSILE_GEMM_OVERRIDE_PATH, LLAMA_KV_ROWS_DISABLE.
// Changes of this build with no entry are always on, also with GGML_KPERF_OFF=all:
//   mmvq.cu: the RDNA2 parameter table and the gfx11-generic launch width for gfx1103
//   mmq-vec-dot.cuh: the rolled k01 loop of Q8_0 at J 32 on RDNA3 and RDNA3.5
//   fattn.cu: the kernel choice for K/V row lists on WMMA, WMMA from 7 columns for D <= 128 (gpt-oss)
//   GGML_KPERF_OFF=all | none | <list>     turn entries off for A/B runs
//   GGML_KPERF_TRACE=all | <list>          log lines when a path runs (for fixtures)
// <list>: names or families, separated by ',' or spaces, case is ignored. An unknown name aborts.
// Turning off an entry also turns off the entries that need it.
#ifdef __cplusplus
extern "C" {
#endif

// X(id, name, exact, needs, variable, description); an entry that needs another one comes after it; variable: the one that turns a lossy entry on, "" for a bit-exact entry
#define GGML_KPERF_LIST(X) \
    X(HIP_MOE_NCOLS32,       "hip.moe_ncols32",       true,  "",                    "",                             "MUL_MAT_ID on MMQ: tile width chosen for 32 columns per expert") \
    X(HIP_ROPE_FUSE_MROPE,   "hip.rope_fuse_mrope",   false, "",                    "GGML_HIP_ROPE_FUSE_MROPE",     "fused RMS_NORM + MUL + ROPE also for MROPE/IMROPE (upstream #32500), as upstream does; off in this build because it changes the values of the qwen35/qwen35moe attention blocks") \
    X(QWEN35_MVSHARE,        "qwen35.mvshare",        true,  "",                    "",                             "one-token products that share one input") \
    X(QWEN35_PREP1,          "qwen35.prep1",          true,  "",                    "",                             "one-token conv, SiLU, norm, beta and gate in one op") \
    X(QWEN35_GDN1,           "qwen35.gdn1",           true,  "",                    "",                             "one-token delta net in one op") \
    X(QWEN35_POST1,          "qwen35.post1",          true,  "",                    "",                             "one-token gated norm in one op") \
    X(QWEN35_CONVPF,         "qwen35.convpf",         true,  "",                    "",                             "prefill conv without the concat tensor") \
    X(QWEN35_FAGQA,          "qwen35.fagqa",          true,  "",                    "",                             "one-token attention, D256, 4 query heads per KV head") \
    X(QWEN35_PFATTN,         "qwen35.pfattn",         true,  "",                    "",                             "prefill attention, D256, 4 query heads per KV head") \
    X(QWEN35_Q6K_MMQ,        "qwen35.q6k_mmq",        false, "",                    "GGML_QWEN35_Q6K_MMQ",          "Q6_K takes MMQ at any batch size (other rounding than dequantization + hipBLAS)") \
    X(QWEN35MOE_MVSHARE,     "qwen35moe.mvshare",     true,  "",                    "",                             "one-token products that share one input") \
    X(QWEN35MOE_BA1,         "qwen35moe.ba1",         true,  "",                    "",                             "one-token F32 beta/alpha products in one launch") \
    X(QWEN35MOE_PREP1,       "qwen35moe.prep1",       true,  "",                    "",                             "one-token conv, SiLU, norm, beta and gate in one op") \
    X(QWEN35MOE_GDN1,        "qwen35moe.gdn1",        true,  "",                    "",                             "one-token delta net in one op") \
    X(QWEN35MOE_POST1,       "qwen35moe.post1",       true,  "",                    "",                             "one-token gated norm in one op") \
    X(QWEN35MOE_RS1,         "qwen35moe.rs1",         true,  "",                    "",                             "the one-token ops also with rollback snapshots") \
    X(QWEN35MOE_FFN1,        "qwen35moe.ffn1",        true,  "",                    "",                             "one-token MoE feed-forward in one op") \
    X(QWEN35MOE_FAGQA,       "qwen35moe.fagqa",       true,  "",                    "",                             "one-token attention, D256, 8 query heads per KV head") \
    X(HOST_LAZY_CLONE,       "host.lazy_clone",       true,  "",                    "",                             "server: a draft verification clones the sampler only when it can restore the checkpoint") \
    X(HOST_MASK_ROWS,        "host.mask_rows",        true,  "",                    "",                             "KV cache: K/V row lists write full words of 64 cells as runs; the causal KQ mask over the rows of one sequence per slice only compares positions") \
    X(HOST_MASK_SEQPOS,      "host.mask_seqpos",      true,  "host.mask_rows",      "",                             "KV cache: that mask is written as two runs per row and the few cells at or after the first query position are found through the position index of the sequence") \
    X(HOST_TOPK_FIRST,       "host.topk_first",       true,  "",                    "",                             "sampling: a chain whose first sampler that acts is top-k gets the k largest logits of one pass, not the whole vocabulary (the whole one when values tie at or inside the boundary)")

enum ggml_kperf {
#define GGML_KPERF_ENUM(id, name, exact, needs, var, desc) GGML_KPERF_##id,
    GGML_KPERF_LIST(GGML_KPERF_ENUM)
#undef GGML_KPERF_ENUM
    GGML_KPERF_COUNT,
};

// true if the path of the entry may run; the environment is read at the first call
GGML_API bool ggml_kperf_on(enum ggml_kperf k);
// true if GGML_KPERF_TRACE names the entry
GGML_API bool ggml_kperf_trace(enum ggml_kperf k);
GGML_API const char * ggml_kperf_name(enum ggml_kperf k);

// the HIP backend calls this when it has a gfx1103 device with warp size 32 (for the log only)
GGML_API void ggml_kperf_set_device_ok(bool ok);

// one line for a model architecture: the entries of its family that are on, the ones turned off, and the lossy entries of any family that are on
// returns the length as snprintf does
GGML_API size_t ggml_kperf_describe(const char * arch, char * buf, size_t size);

#ifdef __cplusplus
}
#endif
