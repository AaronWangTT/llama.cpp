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
    X(HIP_MMQ_DENSE_ORDER,   "hip.mmq_dense_order",   true,  "",                    "",                             "dense Q8_0 products on MMQ: the row tiles run for groups of 2 or 4 column tiles, the Q8_1 copy of a group stays in L2") \
    X(HIP_MMQ_KQUANT_ORDER,  "hip.mmq_kquant_order",  true,  "hip.mmq_dense_order", "",                             "inside mmq_dense_order: dense Q4_K/Q5_K/Q6_K products of 289 to 384 or 480 to 512 columns on MMQ (3 or 4 column tiles), the row tiles run for one pair of column tiles after the other") \
    X(HIP_MMQ_DENSE_PIPE,    "hip.mmq_dense_pipe",    true,  "",                    "",                             "dense Q8_0 products of 128 or more columns on MMQ: 8 warps per 64 x 128 tile, K in register-pipelined stages of 128 (4 tiles per WGP), int32 to float by subtraction") \
    X(HIP_MMQ_KQUANT_XS,     "hip.mmq_kquant_xs",     true,  "",                    "",                             "dense Q4_K, Q5_K and Q6_K products of 64 or more columns on MMQ (Q4_K/Q5_K not 65 to 99 columns, Q6_K only with qwen35.q6k_mmq): x unpacked once per tile into LDS, y read by each warp into registers one stage ahead, one barrier per stage of 128 values; Q6_K scale float(sc)*d made in the unpack") \
    X(QWEN35_MVSHARE,        "qwen35.mvshare",        true,  "",                    "",                             "one-token products that share one input") \
    X(QWEN35_PREP1,          "qwen35.prep1",          true,  "",                    "",                             "one-token conv, SiLU, norm, beta and gate in one op") \
    X(QWEN35_GDN1,           "qwen35.gdn1",           true,  "",                    "",                             "one-token delta net in one op") \
    X(QWEN35_POST1,          "qwen35.post1",          true,  "",                    "",                             "one-token gated norm in one op") \
    X(QWEN35_CONVPF,         "qwen35.convpf",         true,  "",                    "",                             "prefill conv without the concat tensor") \
    X(QWEN35_CONVPF_SMALL,   "qwen35.convpf_small",   true,  "qwen35.convpf",       "",                             "the same conv op for 3 to 31 tokens of one sequence (from 32 tokens qwen35.convpf), no concat tensor") \
    X(QWEN35_GDNPF,          "qwen35.gdnpf",          true,  "",                    "",                             "delta net prompt kernel (the kernel of qwen35moe.gdnpf)") \
    X(QWEN35_GDNPF_ORDER,    "qwen35.gdnpf_order",    true,  "qwen35.gdnpf",        "",                             "inside gdnpf: the blocks of 4 q/k heads and their 8 value heads run together, the q and k rows stay in L2") \
    X(QWEN35_CONVL2,         "qwen35.convl2",         true,  "qwen35.convpf",       "",                             "the convpf op also runs the L2 norms of q and k, the graph has no norm nodes for them (not with an eval callback)") \
    X(QWEN35_FAGQA,          "qwen35.fagqa",          true,  "",                    "",                             "one-token attention, D256, 4 query heads per KV head") \
    X(QWEN35_FAGQA4,         "qwen35.fagqa4",         true,  "",                    "",                             "attention of 2 to 8 tokens, D256, 4 query heads per KV head, F16 K/V (the kernel of qwen35moe.fagqa4)") \
    X(QWEN35_PFATTN,         "qwen35.pfattn",         true,  "",                    "",                             "prefill attention, D256, 4 query heads per KV head") \
    X(QWEN35_PFVALU,         "qwen35.pfvalu",         true,  "qwen35.pfattn",       "",                             "inside pfattn: the kernel for K/V row lists with fewer loads, waits and instructions per K/V tile for the same values (the row numbers of a warp in one 16-byte load, K in two stages of 128 elements with one Q fragment read for the QK products of both row slices of a warp, barriers that only order shared memory, exp without the overflow test, the mask in 2 loads per lane, KQ to half moved with permlanex16 instead of shared memory, 32-bit row offsets)") \
    X(QWEN35_PFQPRE,         "qwen35.pfqpre",         true,  "qwen35.pfvalu",       "",                             "inside pfvalu: the first Q fragment of each K stage is read from shared memory before the barrier of the stage, not after it") \
    X(QWEN35_GLUQ8,          "qwen35.gluq8",          true,  "",                    "",                             "batches of 9 or more tokens: the SwiGLU of the feed-forward writes the Q8_1 copy that the down product on MMQ reads, with the expressions of the GLU and the quantize kernels, not its F32 output (not with an eval callback)") \
    X(QWEN35_QSHARE,         "qwen35.qshare",         true,  "",                    "",                             "MMQ products of one input share one Q8_1 copy: the Q4_K / Q5_K products of the 2560 values of a block input") \
    X(QWEN35_PFADDNORM,      "qwen35.pfaddnorm",      true,  "",                    "",                             "batches of 9 or more tokens: the residual add and the block norm after it in one kernel that writes the sum and the norm (marked nodes: not with an eval callback)") \
    X(QWEN35_Q6K_MMQ,        "qwen35.q6k_mmq",        false, "",                    "GGML_QWEN35_Q6K_MMQ",          "Q6_K takes MMQ at any batch size (other rounding than dequantization + hipBLAS)") \
    X(QWEN35MOE_MVSHARE,     "qwen35moe.mvshare",     true,  "",                    "",                             "one-token products that share one input") \
    X(QWEN35MOE_MVSHAREN,    "qwen35moe.mvsharen",    true,  "",                    "",                             "Q8_0 products of 2 to 5 tokens that share one input: one Q8_1 copy and one launch for the rows of all matrices (6 to 8: qwen35moe.mv8)") \
    X(QWEN35MOE_MV8,         "qwen35moe.mv8",         true,  "qwen35moe.mvsharen",  "",                             "inside mvsharen: also the products of 6 to 8 tokens (2 sequences of 4 tokens too), each row as the one-warp block of mul_mat_vec_q for that column count") \
    X(QWEN35MOE_BA1,         "qwen35moe.ba1",         true,  "",                    "",                             "one-token F32 beta/alpha products in one launch") \
    X(QWEN35MOE_BAN,         "qwen35moe.ban",         true,  "",                    "",                             "F32 beta/alpha products of 2 to 5 tokens in one launch (6 to 8: qwen35moe.gdn8); the warp sums with DPP moves instead of ds_bpermute, the sums of all columns through shared memory with one barrier") \
    X(QWEN35MOE_PREP1,       "qwen35moe.prep1",       true,  "",                    "",                             "one-token conv, SiLU, norm, beta and gate in one op") \
    X(QWEN35MOE_GDN1,        "qwen35moe.gdn1",        true,  "",                    "",                             "one-token delta net in one op") \
    X(QWEN35MOE_POST1,       "qwen35moe.post1",       true,  "",                    "",                             "one-token gated norm in one op") \
    X(QWEN35MOE_RS1,         "qwen35moe.rs1",         true,  "",                    "",                             "the one-token ops also with rollback snapshots") \
    X(QWEN35MOE_PREPN,       "qwen35moe.prepn",       true,  "",                    "",                             "prep op for 2 to 5 tokens with snapshots (6 to 8: qwen35moe.gdn8)") \
    X(QWEN35MOE_PREPN_LOAD,  "qwen35moe.prepn_load",  true,  "qwen35moe.prepn",     "",                             "inside prepn: the weights, the past conv state and the inputs of all tokens in 16-byte loads before the first sum, the beta and gate inputs loaded at the start, the norm sum with DPP moves") \
    X(QWEN35MOE_GDNN,        "qwen35moe.gdnn",        true,  "",                    "",                             "delta net op for 2 to 5 tokens with snapshots (6 to 8: qwen35moe.gdn8)") \
    X(QWEN35MOE_GDNN_PRE,    "qwen35moe.gdnn_pre",    true,  "qwen35moe.gdnn",      "",                             "inside gdnn: q, k, v, gate and beta of all tokens are loaded before the token loop, the loads of a token do not wait for the snapshot stores of the one before") \
    X(QWEN35MOE_GDN_REPLAY,  "qwen35moe.gdn_replay",  true,  "qwen35moe.gdnn_pre",  "",                             "verification batches keep the delta net state before the batch and the k, v, gate and beta of its tokens instead of one state snapshot per token; the next batch replays the kept tokens with the statements of gdnn_pre; the sums over the lanes of a column with DPP moves instead of ds_bpermute, q loaded after the replay (fewer registers), the kept inputs written before the token loop") \
    X(QWEN35MOE_POSTN,       "qwen35moe.postn",       true,  "",                    "",                             "gated norm op for 2 to 5 tokens (6 to 8: qwen35moe.gdn8)") \
    X(QWEN35MOE_GDN8,        "qwen35moe.gdn8",        true,  "",                    "",                             "the ops of prepn, gdnn, gdn_replay, postn and ban also for verification batches of 6 to 8 tokens (a context with n_rs_seq 5 to 7); with it off these batches take the stock nodes") \
    X(QWEN35MOE_CONVPF,      "qwen35moe.convpf",      true,  "",                    "",                             "prefill conv without the concat tensor") \
    X(QWEN35MOE_CONVPFRS,    "qwen35moe.convpfrs",    true,  "qwen35moe.convpf",    "",                             "prefill conv also with rollback snapshots") \
    X(QWEN35MOE_CONVL2,      "qwen35moe.convl2",      true,  "qwen35moe.convpf",    "",                             "the convpf op also runs the L2 norms of q and k, the graph has no norm nodes for them (not with an eval callback)") \
    X(QWEN35MOE_GDNPF,       "qwen35moe.gdnpf",       true,  "",                    "",                             "delta net prompt kernel") \
    X(QWEN35MOE_GDNPF_ORDER, "qwen35moe.gdnpf_order", true,  "qwen35moe.gdnpf",     "",                             "inside gdnpf: the blocks of 4 q/k heads and their 8 value heads run together, the q and k rows stay in L2") \
    X(QWEN35MOE_FFN1,        "qwen35moe.ffn1",        true,  "",                    "",                             "one-token MoE feed-forward in one op") \
    X(QWEN35MOE_FFNM,        "qwen35moe.ffnm",        true,  "",                    "",                             "MoE feed-forward of 2 to 4 tokens in one op: the rows of an expert are read once per batch, the top-k block runs first with one warp per token, the shared expert gate/up in blocks of 4 warps, the expert products take one warp per block for each expert of the batch from a list of the owners, 4 rows of down per warp") \
    X(QWEN35MOE_FFNM_Q32,    "qwen35moe.ffnm_q32",    true,  "qwen35moe.ffnm",      "",                             "inside ffnm: a block of the expert gate/up makes 32 rows and writes their Q8_1 copy, the shared expert down runs in the launch of the expert down (5 launches instead of 6)") \
    X(QWEN35MOE_FAGQA,       "qwen35moe.fagqa",       true,  "",                    "",                             "one-token attention, D256, 8 query heads per KV head; with F16 K/V the list entries and the mask of the next K/V tile load during the current one, and the loads of a tile go out in fewer bursts") \
    X(QWEN35MOE_FAGQA4,      "qwen35moe.fagqa4",      true,  "",                    "",                             "attention of 2 to 4 tokens, D256, 8 query heads per KV head") \
    X(QWEN35MOE_FAGQA4_BURST, "qwen35moe.fagqa4_burst", true, "qwen35moe.fagqa4",   "",                             "inside fagqa4: 3 and 4 tokens with Q8_0 K/V and 16384 or more rows load 2 parts of the K row per burst, a K/V tile waits 2 times for K instead of 4") \
    X(QWEN35MOE_FA4VALU,     "qwen35moe.fa4valu",     true,  "qwen35moe.fagqa4",    "",                             "inside fagqa4: per kernel the parts of pfvalu that make it faster, same values (exp without the overflow test, KQ to half moved with permlanex16 instead of ds_bpermute, 32-bit row offsets)") \
    X(QWEN35MOE_PFATTN,      "qwen35moe.pfattn",      true,  "",                    "",                             "prefill attention, D256, 8 query heads per KV head") \
    X(QWEN35MOE_PFVALU,      "qwen35moe.pfvalu",      true,  "qwen35moe.pfattn",    "",                             "inside pfattn: the kernel for K/V row lists with fewer loads, waits and instructions per K/V tile for the same values (the row numbers of a warp in one 16-byte load, K in two stages of 128 elements with one Q fragment read for the QK products of both row slices of a warp, barriers that only order shared memory, exp without the overflow test, the mask in 2 loads per lane, KQ to half moved with permlanex16 instead of shared memory, 32-bit row offsets)") \
    X(QWEN35MOE_FA8Q8,       "qwen35moe.fa8q8",       true,  "qwen35moe.pfvalu",    "",                             "inside pfvalu: attention of 5 to 8 tokens per sequence with Q8_0 K/V (verification batches of 4 to 7 drafts), the kernel loads the Q8_0 rows and makes the halves of the F16 copy in registers, no F16 copy of K/V") \
    X(QWEN35MOE_PFQPRE,      "qwen35moe.pfqpre",      true,  "qwen35moe.pfvalu",    "",                             "inside pfvalu: the first Q fragment of each K stage is read from shared memory before the barrier of the stage, not after it (not with fa8q8)") \
    X(QWEN35MOE_PFKEEP,      "qwen35moe.pfkeep",      true,  "qwen35moe.pfqpre",    "",                             "inside pfqpre: a block that runs a whole output tile keeps the Q fragments of the first 2 k steps of each K stage in registers for all K/V tiles and reads the one of the third k step before the barrier of the stage; the lane numbers of the Q stores and of the combine are made where they are used, they hold no register through the K/V loop") \
    X(QWEN35MOE_PFSLICE,     "qwen35moe.pfslice",     true,  "qwen35moe.pfkeep",    "",                             "inside pfkeep, one sequence with 64 or more blocks (497 tokens and more with 2 KV heads) on a row list of 4096 or more rows, where pfkeep runs a block per output tile: a block has two output tiles and one row slice set of each K/V tile (one half of its rows) and runs the K/V tiles twice, once per set; per K/V tile half the K/V stores and their global loads and 4 barriers instead of 8, the softmax between the two barriers of the V stores, the Q fragments of 6 k steps in registers; the accumulators of the first pass wait in pool memory") \
    X(QWEN35MOE_PFOFFSET,    "qwen35moe.pfoffset",    true,  "",                    "",                             "the F16 copies of quantized K/V for head size 256 with 8 query heads per KV head start 128 bytes past a 256-byte boundary (the K stage loads of pfvalu span two memory channels)") \
    X(QWEN35MOE_PFPLANAR,    "qwen35moe.pfplanar",    true,  "qwen35moe.pfvalu",    "",                             "inside pfvalu: the F16 copies of Q8_0 K/V for its kernels that read a copy keep the KV heads apart (head h of row r at h*rows + r), not the heads of a row side by side; the same values of the same size at the same place, the kernels get other strides") \
    X(QWEN35MOE_EXPTAIL,     "qwen35moe.exptail",     true,  "",                    "",                             "expert products on MMQ, 16 to 64 columns per tile, 2 row tiles per block; the weights and activations of the next k step are loaded during the dot products of the current one, the barriers only wait for shared memory; Q4_K / Q5_K weight words in 16-byte pieces (the weights start on 16 bytes)") \
    X(QWEN35MOE_MMIDS,       "qwen35moe.mmids",       true,  "qwen35moe.exptail",   "",                             "the column lists of the exptail products of 80 or more tokens are made by 256 threads per expert with a block scan, the same lists as mm_ids_helper") \
    X(QWEN35MOE_GLUQ8,       "qwen35moe.gluq8",       true,  "qwen35moe.exptail",   "",                             "the SwiGLU of the routed experts writes the Q8_1 copy that the down product on exptail reads, with the expressions of the GLU and the quantize kernels, not its F32 output (not with an eval callback)") \
    X(QWEN35MOE_UPQ8,        "qwen35moe.upq8",        true,  "qwen35moe.gluq8",     "",                             "inside gluq8: the up product of the routed experts reads the gate values of its tile after the last k step and writes the Q8_1 copy that the down product reads, not its F32 output; no SwiGLU kernel (the expressions of the GLU and the quantize kernels; not in a captured graph)") \
    X(QWEN35MOE_QSHARE,      "qwen35moe.qshare",      true,  "",                    "",                             "MMQ products of one input share one Q8_1 copy") \
    X(QWEN35MOE_IDSHARE,     "qwen35moe.idshare",     true,  "qwen35moe.qshare",    "",                             "the down product of the routed experts takes the column lists that gate and up made for the same ids (its row map is their ids_dst)") \
    X(QWEN35MOE_PFQ8,        "qwen35moe.pfq8",        true,  "",                    "",                             "prompt ubatches: the block norms, the gated norm of the delta net blocks and the gate of the attention blocks also write the Q8_1 copy that the next dense Q8_0 product reads, it does not quantize its input") \
    X(QWEN35MOE_FFNTAIL,     "qwen35moe.ffntail",     true,  "",                    "",                             "prompt ubatches: the shared expert runs before the routed experts; the weighted sum of the experts, the gate of the shared expert and both adds in one kernel (not with an eval callback)") \
    X(QWEN35MOE_SHGLUQ8,     "qwen35moe.shgluq8",     true,  "",                    "",                             "prompt ubatches: the SwiGLU of the shared expert writes the Q8_1 copy that its down product reads, with the expressions of the GLU and the quantize kernels, not its F32 output (not with an eval callback)") \
    X(QWEN35MOE_PFRES,       "qwen35moe.pfres",       true,  "",                    "",                             "prompt ubatches: the residual add after the attention and the norm after it in one kernel that writes the sum, the norm and, with qwen35moe.pfq8, the Q8_1 copy of the norm (marked nodes: not with an eval callback)") \
    X(QWEN35MOE_DECQ8,       "qwen35moe.decq8",       true,  "",                    "",                             "decode batches of 1 to 8 tokens: the block norms, the gated norm of the delta net blocks and the gate of the attention blocks also write the Q8_1 copy that the next vector product reads, it does not quantize its input (marked nodes: not with an eval callback)") \
    X(QWEN35MOE_ADDNORM,     "qwen35moe.addnorm",     true,  "",                    "",                             "decode batches of 1 to 8 tokens: the residual add after the attention and the norm after it in one kernel (marked nodes: not with an eval callback)") \
    X(QWEN35MOE_ATTNPRE,     "qwen35moe.attnpre",     true,  "",                    "",                             "prompt ubatches of 64 or more tokens: the norm, the RoPE and the Hadamard product of 256 of the attention q and of k in one kernel each, with the statements of the stock kernels (marked nodes: not with an eval callback)") \
    X(QWEN35MOE_ATTNPOST,    "qwen35moe.attnpost",    true,  "",                    "",                             "decode batches of 1 to 8 tokens: the rotation back of the attention output (Hadamard of 64), the copy of the gate, its sigmoid and the product in one kernel (marked nodes: not with an eval callback)") \
    X(QWEN35MOE_SUMNORM,     "qwen35moe.sumnorm",     true,  "qwen35moe.ffnm",      "",                             "inside ffnm: the sum at the end of the feed-forward and the norm of the next block in one kernel (marked nodes: not with an eval callback)") \
    X(QWEN35MOE_PFMMN,       "qwen35moe.pfmmn",       true,  "",                    "",                             "F32 router/beta/alpha products of 128 to 2048 tokens: 8 rows x 8 tokens per thread (64 threads per block of 32 rows x 128 tokens), the loads of the next 16 k go to registers during the products, two shared buffers and one barrier per step; the fused multiply-add chain per value of rocBLAS SGEMM") \
    X(QWEN35MOE_PFMMN_BA,    "qwen35moe.pfmmn_ba",    true,  "qwen35moe.pfmmn",     "",                             "inside pfmmn: the beta and alpha products of one input in one launch, the graph code builds the alpha product right after the beta product (marked nodes: not with an eval callback)") \
    X(QWEN35MOE_PFATTNPOST,  "qwen35moe.pfattnpost",  true,  "qwen35moe.pfq8",      "",                             "inside pfq8, prompt ubatches of 64 or more tokens: the rotation back of the attention output (Hadamard of 64), the copy of the gate, its sigmoid and the product in the kernel that writes the Q8_1 copy for the output product (marked nodes: not with an eval callback)") \
    X(QWEN35MOE_PFQ8_NOF32,  "qwen35moe.pfq8_nof32",  true,  "qwen35moe.pfq8",      "",                             "inside pfq8, prompt ubatches of 64 or more tokens: the gated norm of the delta net blocks and the gate kernel of pfattnpost do not write their F32 output when the product that takes the Q8_1 copy is its only reader, and run that product in the same step (marked nodes: not with an eval callback)") \
    X(QWEN35MOE_MTPSTORE,    "qwen35moe.mtpstore",    true,  "",                    "",                             "MTP graphs without outputs only store K and V") \
    X(HOST_LAZY_CLONE,       "host.lazy_clone",       true,  "",                    "",                             "server: a draft verification clones the sampler only when it can restore the checkpoint") \
    X(HOST_MASK_ROWS,        "host.mask_rows",        true,  "",                    "",                             "KV cache: K/V row lists write full words of 64 cells as runs; the causal KQ mask over the rows of one sequence per slice only compares positions") \
    X(HOST_MASK_SEQPOS,      "host.mask_seqpos",      true,  "host.mask_rows",      "",                             "KV cache: that mask is written as two runs per row and the few cells at or after the first query position are found through the position index of the sequence") \
    X(HOST_TOPK_FIRST,       "host.topk_first",       true,  "",                    "",                             "sampling: a chain whose first sampler that acts is top-k gets the k largest logits of one pass, not the whole vocabulary (the whole one when values tie at or inside the boundary)") \
    X(HOST_CKPT_REUSE,       "host.ckpt_reuse",       true,  "",                    "",                             "server: a context checkpoint takes the host buffer of a dropped one (up to 8 free buffers per context) instead of new memory, whose pages fault in during the copy") \
    X(HIP_INPUTS_N,          "hip.inputs_n",          true,  "",                    "",                             "the host inputs of a graph split go to the device in one kernel that reads the pinned host memory, not in one copy each") \
    X(HOST_INPUT_DEFER,      "host.input_defer",      true,  "",                    "",                             "libllama: the scheduler does not wait for the input copies of the last split of a graph before it launches the split; libllama waits before it writes the inputs of the next graph") \
    X(HOST_CKPT_PREFILL,     "host.ckpt_prefill",     true,  "host.ckpt_reuse",     "",                             "server: the checkpoint pool of the target context gets its 8 free buffers when the context is created, with the checkpoint size of the warmup state; pageable buffers are written once so that their pages are in place") \
    X(HOST_CKPT_PINNED,      "host.ckpt_pinned",      true,  "host.ckpt_reuse",     "",                             "server: the checkpoint pool of the target context takes its buffers from the host buffer type of the model (up to 2 GiB, then pageable ones) and keeps them; with ROCm only with HSA_USERPTR_FOR_PAGED_MEM=0, where that memory is GTT memory that the kernel does not move") \
    X(HOST_STATE_BOUNCE,     "host.state_bounce",     true,  "",                    "",                             "server: the states of the prompt cache go to and from the device through a pinned staging buffer of 32 MiB per context, the device never maps their pageable memory") \
    X(HOST_PCACHE_POOL,      "host.pcache_pool",      true,  "",                    "",                             "server: the states of the prompt cache are blocks of 8 MiB; the blocks of a state that leaves the cache go to the next one, the free blocks and the states together stay within --cache-ram") \
    X(HOST_SLOT_IO_POOL,     "host.slot_io_pool",     true,  "",                    "",                             "libllama, server: a slot file is read through the pinned staging buffer of the context instead of a temporary buffer per tensor, also its draft state; its context checkpoints take buffers of the checkpoint pool") \
    X(HOST_TOK_CACHE,        "host.tok_cache",        true,  "",                    "",                             "libllama: a BPE tokenizer keeps the tokens of the raw text fragments between special tokens (64 bytes or more, up to 64 MiB), so the earlier messages of a chat prompt are not tokenized again")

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
