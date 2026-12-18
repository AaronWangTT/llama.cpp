# QWen3.6-35B-A3B-Fast

Fast paths for the AMD Radeon 780M (gfx1103) on top of upstream llama.cpp v1.1.0, measured with Qwen3.6-35B-A3B and Qwen3.5-4B.

## 1. Qwen3.6 benchmark configuration

### Scope of these results

This document describes the Qwen3.6 benchmark revision, not the current Qwen4 build. For current switches and restrictions, see the [server guide](tools/server/README.md#fast-paths-of-the-native-gfx1103-hip-build-kperf).

Upstream llama.cpp **v1.1.0** plus 88 commits (listed in section 6) and the commits that only change the documents (subject `docs`):
- **gfx1103 fast paths:** HIP kernels and fused graph ops for the integrated **Radeon 780M (gfx1103, RDNA3)**. They are compiled only into a native gfx1103 HIP build, and each one is an entry of one table, `ggml/include/ggml-kperf.h` (96 entries, 12 of them `host` entries for CPU code that acts in any build).
- **Changes for gfx1103 in general:** MMVQ parameters, WMMA flash attention over K/V row lists and other fixes, which help any model on this GPU (section 4).
- **Speculative decoding and server:** a vocabulary shortlist for the MTP draft head, and server options for long shared prompts on recurrent models.

The bit-exact fast paths are on by default and give the same logits and state as the stock kernels of the same build. The one lossy entry, `qwen35.q6k_mmq`, is off by default (section 2).

### Models and files

| Model | Arch | Shape | Verified file |
|---|---|---|---|
| Qwen3.6-35B-A3B | `qwen35moe` | 40 blocks (30 gated delta net, 10 attention) + 1 MTP block; n_embd 2048; 16 query / 2 KV heads, head dim 256; 256 experts, 8 used, expert FFN 512, shared expert FFN 512; trained context 262144 | unsloth **UD-Q4_K_XL** with the MTP head: `Qwen3.6-35B-A3B-UD-Q4_K_XL-MTP.gguf`, 23,258,413,344 bytes, sha256 `c3c7b777c60af4c9afac1c06d9b4ecd631453c74cf076b987b60b4223ce0ddc2`, 753 tensors (the 733 tensors of UD-Q4_K_XL unchanged + the 20 `blk.40` MTP tensors, 856 MiB, of the unsloth MTP Q8_0 file) |
| Qwen3.5-4B | `qwen35` | 32 blocks (24 gated delta net, 8 attention); n_embd 2560, FFN 9216; 16 query / 4 KV heads, head dim 256 | unsloth **Q4_K_M**: 2,740,937,888 bytes, 426 tensors |

Tensor types of the 35B file, by bytes:

| Type | Share | Tensors |
|---|---|---|
| Q4_K | 50.7% | routed expert gate/up in 39 of 40 layers |
| Q5_K | 30.2% | routed expert down in 36 layers, gate/up in 1 layer |
| Q8_0 | 14.9% | every dense tensor (attention, delta net projections), shared experts, token embedding, output head, the 11 matrices of the MTP block |
| Q6_K | 3.8% | routed expert down in 4 layers |
| F32, BF16 | 0.5% | routers, norms, small delta net tensors; the 2 MTP router tensors in BF16 |

Other quantizations of these two architectures are expected to work but are not verified. Each fast path checks device, shapes and types and falls back to the stock kernel when they do not match. What a different file or setup loses:
- **Device:** every GPU fast path needs a gfx1103 device with warp size 32 in a native gfx1103 HIP build. The `host` entries are CPU code and work with any backend.
- **Context:** the `qwen35moe` graph ops need the whole model on one ROCm device, split mode `none` or `layer`, and no tensor overrides (`-ot`, `--cpu-moe`), LoRA, eval callback (so not under `llama-imatrix`) or training graph.
- **Attention:** head dim 256 with 8 (35B) or 4 (4B) query heads per KV head. Decode attention takes F16 or Q8_0 K/V for the 35B and F16 for the 4B. It works on K/V row lists, which need `--kv-unified`. Prefill attention runs on F16 K/V.
- **MoE:** the shapes of the 35B are compiled in. The fused decode FFN takes Q8_0, Q4_K, Q5_K or Q6_K experts and an F32 router. The prefill expert path takes Q4_K, Q5_K and Q6_K. IQ-type experts use the stock kernels.
- **Dense:** `hip.mmq_dense_pipe`, `qwen35moe.qshare` and `qwen35moe.pfq8` need Q8_0 dense weights. A plain Q4_K_M of the 35B runs correctly, but without these speedups.

### Configuration used for the numbers

    llama-server -m Qwen3.6-35B-A3B-UD-Q4_K_XL-MTP.gguf -c 262144 --parallel 4 --kv-unified \
        --cache-type-k q8_0 --cache-type-v q8_0 --ubatch-size 1024 --cache-ram 8192 --ctx-checkpoints 8 \
        --spec-type draft-mtp --spec-draft-n-max 3 --spec-draft-sampling probabilistic \
        --spec-draft-shortlist <rank file> --spec-draft-shortlist-n 32768

- The rank file holds token ids, most frequent first. `scripts/spec-draft-shortlist.py` writes it from sample text through the `/tokenize` endpoint of a running server. The file used here has 114,902 ids.
- The K/V of the draft context is always F16.
- Memory of this configuration: weights 21655 MiB, K/V 2720 MiB (Q8_0, 262144 cells, 10 attention layers), MTP draft K/V 512 MiB, recurrent state 1005 MiB, compute buffers 824 + 300 MiB.
- Qwen3.5-4B: `-c 49152 --kv-unified`, F16 K/V.

### Hardware

| Item | Value |
|---|---|
| APU | AMD Ryzen 7 8845HS (8 cores / 16 threads, up to 5.1 GHz) in a mini PC |
| GPU | integrated Radeon 780M, gfx1103 (RDNA3): 12 CUs (HIP reports 6 WGPs), wave32, 64 KB LDS, 2 MiB L2, up to 2700 MHz |
| Memory | 2 x 32 GB DDR5-5600 SODIMM, dual channel. One 128-bit bus is shared by CPU and GPU: 89.6 GB/s theoretical, 83.1 GB/s measured sequential GPU read (92.7%). The model and K/V live in GTT (system memory), and the UMA carve-out is 1 GiB. |
| Power | about 65 W package in sustained prefill (package power limit, GPU at 2700 MHz); about 42 W in plain decode and 49-50 W in MTP decode |
| Software | Linux 7.0, ROCm 10.1.0 (HIP); Mesa RADV 26.0.8 for the Vulkan comparison |

Other measured ceilings of the GPU (standalone microbenchmarks): WMMA f16 15.37 TFLOP/s (92.6% of 16.59), WMMA int8 15.4 TOP/s, LDS read 2141 GB/s.

## 2. Quality

### Bit-exact policy

A fast path is **bit-exact** when the logits and the state are equal to the same build with every fast path off (`GGML_KPERF_OFF=all`), which runs the stock kernels. Every entry of the table is bit-exact unless it is marked lossy. Lossy entries are off by default and need their own variable.

"Stock" means the stock path of this build:
- A few changes have no entry and stay on with `OFF=all`: the MMVQ parameters for gfx1103, the rolled Q8_0 MMQ loop at J 32 on RDNA3, and the kernel choice for K/V row lists on WMMA (section 4). They do not change values.
- Upstream v1.1.0 fuses RMS_NORM + MUL + ROPE also for MROPE/IMROPE (#32500). For qwen35 and qwen35moe the fused kernel gives other bits than the separate kernels, so a gfx1103 build keeps the three ops separate for every MROPE/IMROPE model, vision models included.

### What was verified

On upstream v1.1.0, every fast path that is not marked lossy gives the same bits as the stock v1.1.0 kernels it replaces. Each model-level check below ran twice on the same gfx1103 build of this branch, once with the fast paths on and once with them off, and every pair gave the same result: equal hashes of the logits (and of the state in the memory soak and the slot file), or the same server outputs. The changes without a table entry ("Stock" above) are in both runs.

Model level, Qwen3.6-35B-A3B with the verified file, defaults (every bit-exact entry on) against `GGML_KPERF_OFF=all`:
- Q8_0 K/V at depth 32768: MTP verification batches of 2, 3, 4 and 5 tokens with a mixed sequence, with all drafts rejected and with all accepted; 4 and 5 tokens mixed with one-token steps; one-token decode.
- 4-token verification at depth 102400.
- F16 K/V at depth 4096.
- The depth benchmark at depth 32768 and 102400.
- Mixed ubatch 1024/512 prefill of two sequences on K/V row lists, and an 8192-token prompt prefill followed by a 4-token speculative step.
- A 180-step soak of memory operations (sequence removal, copy, state save/restore).
- Server runs, with `GGML_KPERF_OFF=all` set for this model through the preset key `env`: MTP answers at 32k and 104.8k depth (prose and code, T 0.6 and T 1.0) with the same text, tokens, drafts and accepted counts, and a byte-identical saved slot file at 32k.

On the release build of entry 87 (section 6), a gate ran the depth benchmark at 32768 and 102400 with the defaults and with every entry off (same hashes), and the verification batches of 2 to 5 tokens at 32768 and of 4 tokens at 102400, F16 K/V at depth 4096, the memory soak, the server MTP answers at 32k and 104.8k and the 32k slot file, each with its reference value.

Model level, Qwen3.5-4B:
- The depth benchmark at depth 8192: with `GGML_QWEN35_Q6K_MMQ=1`, against the same setting with every bit-exact entry off, so that only `qwen35.q6k_mmq` stays on; and with the defaults against `GGML_KPERF_OFF=all`.
- 20 server requests with a GBNF grammar, with `GGML_QWEN35_Q6K_MMQ=1` and the bit-exact entries on against off: the same answer texts.

Op level:
- **Fixtures in `tests/`:** each fused op is compared with the stock ops it replaces on the device, bit for bit. These include decode ops, delta net replay chains, MoE FFN, shared Q8_1 copies, prefill fusions, F32 products and few-token attention. All 21 ran on the release build of entry 87 (section 6) and passed.
- **`test-backend-ops`:** on the GPU of this build, the cases of GATED_DELTA_NET, SSM_CONV, SWIGLU, RMS_NORM, ADD, MUL_MAT with K-quant weights and FLASH_ATTN_EXT with head size 256 and 2 to 8 tokens pass.

These checks ran on a default build, which has `GGML_HIP_NO_VOPD` on (section 7). The option changes the device code but not the values: on an earlier state of this branch, builds of the same code with and without VOPD gave the same hashes in the verification batches, the depth benchmark, the server MTP answers and the slot file.

### Lossy entries (off by default)

| Entry | Variable | Effect |
|---|---|---|
| `qwen35.q6k_mmq` | `GGML_QWEN35_Q6K_MMQ=1` | Q6_K products take MMQ at any batch size instead of dequantization + hipBLAS. Mean KL 6.3e-4 on the Qwen3.5-4B Q4_K_M file. |

A lossy entry acts on every architecture that reaches its path. Set its variable for one model, for example with the `env` key of a model section in a llama-server preset.

### Lossy choices of the configuration

These choices are not fast paths, and each was measured on its own:
- **Q8_0 K/V cache:** KL 0.0045 against 0.0040 for a one-ulp no-op control, over 6,749 positions from 2.8k to 94k depth. Top-1 agreement was 98.44% for both, and 11 of 11 details placed beyond 80k were recalled. Not tested beyond 94k.
- **ubatch 1024:** not bit-exact against ubatch 512, because the ubatch boundaries move. KL 8e-5 to 8.5e-4, top-1 unchanged. Every fast path gives the stock bits at both sizes.
- **MTP probabilistic drafting with the shortlist:** at T 1.0, a distribution test with 2000 continuations per prompt and arm found no significant shift (p 0.14 and 0.40). The detectable effect size was about 9%.

## 3. Performance

All numbers in this section are for Qwen3.6-35B-A3B with the verified file, in builds with `GGML_HIP_NO_VOPD=ON`.
- **Release of entry 87:** the table "Release of entry 87" below, from the gate of that release build (section 6), which has all 96 entries of the kperf table.
- **By context depth:** measured on the release of entries 1-45 of section 6, with more runs per depth, more depths and plain decode. That release has none of the entries `qwen35moe.pfkeep`, `qwen35moe.pfplanar`, `qwen35moe.pfslice`, `qwen35moe.pfattnpost`, `qwen35moe.pfq8_nof32`, `qwen35moe.upq8`, `qwen35moe.fa4pipe`, `qwen35moe.gdnpf_sync`, `qwen35.gdnpf_sync` and `qwen35moe.actq8`; section 5 gives the gain of each. A check of the device code compared 77 named kernels of the release of entry 87 with those of the release of entry 60, which has none of these ten entries either: the 61 kernels that both have, among them the prefill attention, the few-token attention, the expert products and the delta net prompt kernels, have the same instructions. The other device functions were not compared with that release.
- **Against stock upstream and cost model:** measured with the commits up to and including "tests : test-kperf, server README section on the kperf table" (section 6, entry 21). Against that state, the release of the depth tables is 0.8-3.9% faster in server prefill (depth 0 to 104.8k) and the same in plain decode.
- **Against public results:** the values with F16 K/V are those of the comparison with stock upstream (entry 21), the other values those of the depth tables.

### Release of entry 87

Server with the configuration of section 1 plus `--checkpoint-keep-system --slot-select-reuse --ctx-exceed-fail-one --no-host` and `HSA_USERPTR_FOR_PAGED_MEM=0`, no `GGML_*` variable, one server instance per pass, two passes, one request at a time on slot 0:
- **pp:** prompt t/s of a new 4096-token chunk, two requests per depth and pass: 2 x 4096 tokens / the sum of the two prompt times. Depth 0 starts from an erased slot, 32768 and 104791 from a saved slot of that many tokens.
- **tg:** MTP generation t/s (n_max 3, probabilistic drafting, the 32768-row shortlist), one prose answer at T 0.6 and one code answer at T 1.0, seed 1, 256 tokens each: the tokens of the two answers / the sum of their generation times. At depth 0 the prompt is only the user turn (43 and 67 tokens).
- **Pooled:** both passes, total tokens / total time.

| Depth | pp t/s, pooled (pass 1 / pass 2) | tg t/s, pooled (pass 1 / pass 2) | ms per MTP step, pooled |
|---|---|---|---|
| 0 | **951.0** (944.3 / 957.7) | **50.93** (51.02 / 50.84) | 61.67 |
| 32768 | **632.7** (635.6 / 629.7) | **43.72** (43.71 / 43.73) | 68.49 |
| 104791 | **361.1** (363.6 / 358.6) | **32.49** (32.52 / 32.47) | 83.37 |

Each depth has 2 answers per pass here and 24 in the table "By context depth" below, so the tg values of the two tables do not compare one to one.

### By context depth

Release of entries 1-45 (section 6). Server, configuration of section 1, one request at a time on one slot. Two measurement passes, the second in reverse depth order.

**Prompt processing (t/s):**

| Depth (tokens already in context) | Server, 4096-token chunk: median (mean +/- sd, n 6) | Depth benchmark, 2048-token chunk: median of 6 |
|---|---|---|
| 0 | **899.9** (897.4 +/- 6.0) | - |
| 4096 | **839.1** (837.8 +/- 4.5) | 852 |
| 32768 | **587.6** (587.6 +/- 1.4) | 588 |
| 65536 | **434.6** (434.7 +/- 1.8) | 437 |
| 104791 (depth benchmark: 102400) | **331.1** (331.1 +/- 3.0) | 336 |

`llama-bench` pp4096 at depth 0 with the same settings: 928.4 +/- 5.1 (n 10).

**Token generation (t/s):**

| Depth | Plain decode, no MTP | MTP, T 0.6 (12 answers, mean +/- sd) | MTP, T 1.0 (12 answers, mean +/- sd) | MTP, all 24 answers, pooled | Prose / code, mean | Acceptance, T 0.6 / T 1.0 | Tokens per step, T 0.6 | ms per MTP step |
|---|---|---|---|---|---|---|---|---|
| 0 | **25.97 +/- 0.02** | **49.48 +/- 1.80** | 48.82 +/- 2.21 | 49.27 | 48.66 / 49.64 | 0.673 / 0.664 | 3.02 | 61.05 |
| 4096 | **25.48 +/- 0.00** | **47.47 +/- 2.17** | 46.30 +/- 3.00 | 46.93 | 45.08 / 48.70 | 0.656 / 0.626 | 2.96 | 62.15 |
| 32768 | **22.56 +/- 0.02** | **41.37 +/- 3.62** | 41.41 +/- 4.20 | 40.91 | 38.29 / 44.49 | 0.606 / 0.619 | 2.84 | 69.27 |
| 65536 | **19.80 +/- 0.00** | **36.81 +/- 4.07** | 36.95 +/- 5.57 | 34.08 | 33.13 / 40.62 | 0.558 / 0.552 | 2.68 | 77.69 |
| 104791 (plain: 102400) | **17.37 +/- 0.01** | **31.04 +/- 2.85** | 32.00 +/- 3.74 | 30.29 | 28.64 / 34.39 | 0.549 / 0.569 | 2.69 | 88.09 |

How these were measured:
- **Plain decode:** the depth benchmark, a small program that is not part of this branch. It fills the context to the depth, then times one 2048-token chunk and 128 generated tokens, with Q8_0 K/V, ubatch 1024 and K/V row lists. Values are the mean +/- sd of 6 runs. The depth-0 row is `llama-bench` tg128 with the same settings (10 runs).
- **MTP:** single-slot server requests with n_max 3, probabilistic drafting and the 32768-row shortlist. Each depth has one prose and one code prompt, T 0.6 and T 1.0, seeds 1-3, answers of up to 256 tokens, in both passes.
  - The benchmark uses multi-turn text of 104791 and 10240 tokens and shorter prefixes of those inputs. At depth 0 the prompt is only the user turn of the request (43 and 67 tokens).
  - "Pooled" is total tokens / total time. Acceptance is accepted / drafted tokens; a step yields the tokens per step shown.
  - Several code answers end early at 65k and 104.8k, so the pooled value is the conservative one there.

Against the same build with every fast path off (`GGML_KPERF_OFF=all`), with the same configuration and the depth benchmark at 32768 (state of entry 21):
- prefill of a 2048-token chunk: 215 / 239 -> 577 t/s (2.5x);
- plain decode: 14.6 -> 22.54 t/s (1.54x). With Q8_0 K/V the stock path converts the whole K/V cache to F16 on every call.

### Against stock upstream v1.1.0 on the same machine

`llama-bench -r 3`, without MTP, t/s +/- sd. All builds use the same file (the MTP block is loaded but not used), `-fa 1`, 8 threads and batch 2048. The stock builds are v1.1.0 unchanged, built with the same CMake flags for HIP gfx1103, and for Vulkan with HIP off.

| Test | Settings | This branch | Stock v1.1.0 HIP | Stock v1.1.0 Vulkan | vs HIP | vs Vulkan |
|---|---|---|---|---|---|---|
| pp512 | F16 K/V, ub 512 | 795.20 +/- 7.57 | 564.52 +/- 1.89 | 487.89 +/- 1.66 | 1.41x | 1.63x |
| pp4096 | F16 K/V, ub 512 | 814.07 +/- 5.18 | 550.80 +/- 1.79 | 474.84 +/- 1.32 | 1.48x | 1.71x |
| pp8192 | F16 K/V, ub 512 | 784.95 +/- 2.06 | 524.22 +/- 4.86 | 448.71 +/- 5.92 | 1.50x | 1.75x |
| pp16384 | F16 K/V, ub 512 | 734.00 +/- 0.49 | 482.08 +/- 2.26 | 416.84 +/- 0.83 | 1.52x | 1.76x |
| pp512 @ d32768 | F16 K/V, ub 512 | 500.67 +/- 11.60 | 304.58 +/- 6.13 | 264.96 +/- 2.87 | 1.64x | 1.89x |
| tg128 | F16 K/V, ub 512 | 26.01 +/- 0.06 | 19.72 +/- 0.07 | 23.08 +/- 0.18 | 1.32x | 1.13x |
| tg128 @ d32768 | F16 K/V, ub 512 | 21.46 +/- 0.01 | 16.84 +/- 0.01 | 19.30 +/- 0.06 | 1.27x | 1.11x |
| pp512 | Q8_0 K/V, ub 1024 | 786.02 +/- 4.72 | 564.01 +/- 3.24 | 490.88 +/- 3.07 | 1.39x | 1.60x |
| pp512 @ d32768 | Q8_0 K/V, ub 1024 | 490.21 +/- 9.40 | 305.50 +/- 4.84 | 266.92 +/- 3.89 | 1.60x | 1.84x |
| tg128 | Q8_0 K/V, ub 1024 | 25.96 +/- 0.02 | 19.71 +/- 0.01 | 23.27 +/- 0.01 | 1.32x | 1.12x |
| tg128 @ d32768 | Q8_0 K/V, ub 1024 | **11.98 +/- 0.00** (see below) | 10.50 +/- 0.01 | 19.76 +/- 0.05 | 1.14x | **0.61x** |

This branch at Q8_0 K/V, ub 1024: pp4096 898.69 +/- 8.02, pp8192 866.58 +/- 0.69, pp16384 802.25 +/- 0.29. The stock builds were not run at these settings.

Summary: prefill is 1.39-1.64x stock HIP and 1.60-1.89x stock Vulkan. Plain decode is 1.27-1.32x stock HIP and 1.11-1.13x stock Vulkan. On this machine stock Vulkan decodes faster than stock HIP.

**The `llama-bench` caveat (the bold row).** `llama-bench` creates its contexts without `kv_unified` and has no option for it. The fast Q8_0 decode attention works on K/V row lists, which need `kv_unified`. Without them this branch falls back to the stock path, which converts the whole Q8_0 K/V cache to F16 on every call. With `--kv-unified`, as in the server, the same decode runs at 22.56 t/s at depth 32768 (depth table). Any `llama-bench` decode number with Q8_0 K/V at depth needs this note. To reproduce decode at depth with a tool of this repository, use `llama-batched-bench`, which takes `--kv-unified`:

    llama-batched-bench -m Qwen3.6-35B-A3B-UD-Q4_K_XL-MTP.gguf -ngl 99 -fa on --kv-unified \
        -ctk q8_0 -ctv q8_0 -c 33792 -b 2048 -ub 1024 -npp 32768 -ntg 128 -npl 1

Here `S_TG` is decode from depth 32768. `S_PP` is the prefill of the whole 32768-token prompt from an empty context, so it is not comparable with `pp512 @ d32768`. These `llama-batched-bench` figures are not part of the tables above.

### Against public Radeon 780M results

These are the best public results we found, at the time of writing, for Qwen3.6-35B-A3B and models of the same 35B-A3B shape on a 780M. The public files, prompts and settings differ from ours.

| Metric | This branch | Best public 780M result found | Public conditions |
|---|---|---|---|
| Prefill, short prompt | 795.2 (pp512, F16 K/V) | 440-445 (any engine); 409 +/- 25 (llama.cpp) | inference.rs, Vulkan, IQ4_XS experts, 7840U laptop; llama.cpp Vulkan pp512, MXFP4 |
| Prefill, long prompt | 785.0 / 734.0 (pp8192 / pp16384, F16 K/V) | 287.3 / 263.5 | Q8_0 file, Q8_0 K/V, Vulkan, Ryzen 7 260 |
| Prefill at depth | 500.7 (pp512 @ d32768); 331.1 (server at 104.8k) | 176.09 (pp512 @ d32768); 116.7 at about 57k-69k | ROCm, Q8_0 file; Q8_0 file with MTP. No public number above about 70k. |
| MTP generation at depth | 41.37 (32k), 36.81 (65k), 31.04 (104.8k), T 0.6 | 21.86 at about 57k-69k | Q8_0 file, n-max 6, acceptance 0.94 |
| MTP generation, short context | 49.48 at depth 0, 47.47 at depth 4096, T 0.6, acceptance 0.66-0.67 | 36.0-38.6; 37.5-38.3 | inference.rs, greedy, 216-token turn, acceptance 80-99%; llmfit, 16 GB file, acceptance 0.71-0.73 |
| Plain decode, depth 0 | 25.97 (tg128) | 27.9; 28.2-28.6; 21.4-24.1 for files of our size | 19.7 GB file; 16 GB file, Vulkan; several llama.cpp Vulkan/ROCm runs |
| Plain decode at depth 32768 | 22.56 (`--kv-unified`); 21.46 (`llama-bench`, F16 K/V) | 16.68 (Vulkan), 13.19 (ROCm) | tg128 @ d32768, Q8_0 file |

Public sources: llama.cpp discussions #27519, #32165 and #24222, issue #19894; inference.rs PRs #1006, #1009 and #1010; llmfit PR #6; the neurall/llama.cpp releases; lemonade-sdk/llamacpp-rocm issue #122; a llamaperf report and a Reddit benchmark.

What the data supports:
- **Prefill and long-context generation:** these are the fastest Qwen3.6-35B-A3B results on a Radeon 780M among the public results we found. Prefill is about 1.8x the best public short-prompt number of any engine, about 2.7-2.8x at 8k-16k prompts, and 2.8x at depth 32768 (the public numbers are for Q8_0 files). MTP decode at 32k-104.8k is 1.4-1.9x the only public deep-context number.
- **Part of the lead comes from the machine.** Stock v1.1.0 already reaches pp512 565 t/s (HIP) and 488 t/s (Vulkan) here, above every public 780M prefill number. The stock columns above show the gain of the code alone.
- **Plain decode is not ahead.** Smaller files (16-19.7 GB) and faster memory (LPDDR5X-7500 gives 120 GB/s, against 89.6 GB/s here) decode faster. Per byte read, this branch is not slower (next section). "Fastest Qwen3.6-35B-A3B on a 780M" without these qualifiers is not supported.

### Cost model: how close to the hardware

**Decode is bound by memory bandwidth.** Every decode step reads all the weights it uses, plus the K/V and the recurrent state. So a step has a floor:

    t_step >= (bytes_read + bytes_written) / 83 GB/s

The byte counts come from the GPU counters FETCH_SIZE and WRITE_SIZE.

| Step | Read | Written | Floor | Measured | Share of floor |
|---|---|---|---|---|---|
| plain decode, one token, depth 0 | about 2880 MB (derived) | about 65 MB (estimated) | 35.5 ms (28.2 t/s) | 38.5 ms (25.96 t/s) | about 92% |
| plain decode, one token, depth 32768 | 3237 MB | about 65 MB (estimated) | 39.8 ms (25.1 t/s) | 44.4 ms (22.54 t/s) | about 90% |
| MTP step (3 drafts + 4-token verification), depth 32768 | 4785 MB | 241 MB | 60.6 ms | 70.35 ms | 86% |
| MTP step, depth 104.8k | 6078 MB | 241 MB | 76.1 ms | 88.46 ms | 86% |

- The depth-0 read is derived from the depth-32768 count minus the Q8_0 K/V of 32768 cells (356 MB).
- The MTP counts were taken before `qwen35moe.gdn_replay` removed most of the state snapshot writes, so these two shares are lower bounds.
- The 4-token verification graph alone takes 63.98 ms at depth 32768 and 72.98 ms at depth 102400. Its kernel byte floors are 58.67 and 64.66 ms, so it runs at about 92% and 89% of them.
- Per kernel family at depth 32768:
  - dense products + output head: 76.6 GB/s;
  - MoE experts: 79.5 GB/s;
  - router + shared expert: 67.2 GB/s;
  - delta net: 60.1 GB/s;
  - 2-4 token attention: 58.0 GB/s;
  - small ops: 18.6 GB/s (launch-bound).
- The weight products run at 92-96% of the 83 GB/s roof. The rest of the gap is in attention, the delta net, host time between graphs (about 1.7 ms per step) and launches. A launch inside a HIP graph costs 1.5-2.3 us.

**Consequence: plain decode speed is set by the bytes per token.** At about 90% of the floor, a smaller file is faster per token on this machine almost in proportion to its size, whatever the kernels do. This file keeps every dense tensor in Q8_0, and those tensors are read for every token: the output head alone is about 540 MB. MTP gets past the floor per token, because one verification step reads the weights once for 4 tokens.

**Prefill is bound by the matrix units, LDS and the memory pipeline.** For each kernel family the floor comes from timing-only variants of the same kernel, each keeping one part of the work (only the WMMA instructions, only the memory traffic, or the full arithmetic without stores). The floors are checked against the peaks:

    t_kernel >= max( ops / 15.4 TOP/s,  DRAM bytes / 83 GB/s,  LDS bytes / 2141 GB/s )

Per 1024-token ubatch, Q8_0 K/V:

| Kernel family | Measured | WMMA-only floor | Memory-only floor | Tightest floor | Share |
|---|---|---|---|---|---|
| Prefill attention, one layer call at ~102.4k depth | 193 ms | 118 ms | 136 ms | 165-174 ms (WMMA + LDS + barriers) | 86-90%; WMMA at 61% of peak |
| MoE expert products | 400.6 ms | 134 ms | 352 ms | 341 ms (compute only) | 85% |
| Dense Q8_0 products | 304 ms | 204 ms | 171 ms | 266 ms (exact compute) | 87.5% |
| Fused element-wise tails | - | - | bytes / 80 GB/s | - | 1-7% above the floor |

These kernel rows were measured with VOPD on. With `GGML_HIP_NO_VOPD` the kernels of a 2048-token prefill at depth 32768 take 1.3% longer in all, most of it in the dense products. No roofline of a whole prefill ubatch has been measured.

## 4. Improvements for gfx1103 itself

The work targets Qwen because Qwen models are among the most downloaded open models. On this platform the model has to be an MoE:
- A dense model like Qwen 27B reads all of its weights for every token. A 4-bit file is about 16.6 GB, so at the measured 83 GB/s it can decode about 5 tok/s at most. This is an estimate from bandwidth, not a measurement.
- Qwen3.6-35B-A3B reads about 2.9 GB per token and fits: 26 t/s plain, 40-48 t/s with MTP.

Many changes are not specific to Qwen. They help any model on the 780M:

| Change | Scope | Effect |
|---|---|---|
| MMVQ parameters for gfx1103 | every quantized matrix-vector product (decode) | gfx1103 takes the RDNA2 parameter table with 1 warp per block. The RDNA3 table leaves most lanes idle for rows of 704-2880 values. tg128: Gemma 4 26B-A4B Q4_0 18.7 -> 27.7 t/s, gpt-oss-20b MXFP4 25.9 -> 28.5, Qwen3.6-35B-A3B Q8_0 15.3 -> 20.1. |
| RDNA3 MMQ spill fix (upstream PR #31751) | Q8_0 MMQ at J 32 on RDNA3 | The PR reports the Q8_0 J=32 kernel at 256 VGPRs with 29 spills -> 127 VGPRs with no spills on gfx1100, and pp17/pp32 1.40-1.42x. |
| WMMA flash attention for 8 GQA columns | head sizes up to 128 | gpt-oss-20b tg64 at 8192 tokens of context: 24.5 -> 26.2 t/s |
| WMMA flash attention over K/V row lists | any model with a unified K/V cache and several sequences | Upstream v1.1.0 (#32901) runs flash attention over a K/V row list only on NVIDIA Turing and newer; on AMD these cases fall back to the dense mask. Here they run on the WMMA kernel, which reads K/V through the row list on AMD WMMA as well. test-backend-ops row-list cases: 494/494. gpt-oss-20b, 4 sequences x 8192-token prompts: prefill 397 -> 580 t/s; one sequence decoding next to 3 x 8192 resident: 21.5 -> 26.3 t/s. |
| Mask-scan bounds | flash attention with partial tiles | the mask scans read only the real query rows of the last tile and broadcast the mask slice as the loader does |
| Dense Q8_0 MMQ: column groups and pipelined kernel (`hip.mmq_dense_order`, `hip.mmq_dense_pipe`) | dense Q8_0 products of large batches | The Q8_1 copy of a group stays in L2: memory read 18.2 -> 5.5 GiB per 1024-token ubatch of the 35B, 426 -> 334-341 ms. The pipelined kernel then gives 334 -> 304 ms. |
| K-quant MMQ column order (`hip.mmq_kquant_order`) | Q4_K/Q5_K/Q6_K products of 289-384 or 480-512 columns | -1.8 to -2.9% (289-384 columns) and -1.4 to -2.4% (480-512) on the shapes of Qwen3.5-4B |
| K-quant MMQ kernel with shared x unpack (`hip.mmq_kquant_xs`) | dense Q4_K and Q5_K products of 64 or more columns on MMQ (not 65-99), Q6_K with `qwen35.q6k_mmq` | x unpacked once per tile, y read into registers one stage ahead, the Q6_K scale made in the unpack: Q4_K products -10 to -28%, Q5_K -4 to -25%, Q6_K -19 to -39%; per 512-token ubatch of Qwen3.5-4B 506 -> 424 ms (Q4_K 322 -> 279, Q5_K 100 -> 93, Q6_K 83 -> 52), Qwen3.5-4B prefill at depth 8192 -11%, Qwen3.5-4B request -49 ms warm (-6.5%), -0.54 s cold |
| MoE tile width (`hip.moe_ncols32`) | MUL_MAT_ID on MMQ | tile width chosen for 32 columns per expert |
| `GGML_HIP_NO_VOPD` | every GFX11.0/11.5 HIP build with a compiler that lacks the fix for LLVM #220348, such as ROCm 10.1 | VOPD dual-issue pairs can read a stale operand. On the 780M a probe reproduced the stale read in both the SRC0 and VSRC1 slots after a 16-bit half-register write. With the option the gfx1103 device code has no `v_dual_` instructions (229,478 without it). Cost: prefill 1-2% slower; decode and the MTP step within 0.3%. |
| Host entries (`host.*`) | any backend, any architecture | Row list and KQ mask of a 1-token ubatch at 104791 cells: 207.4 -> 62.3 us. Top-k sampling from one pass: 177.5 -> 23.6 us per call (248320 logits, k 20). Context checkpoint save into a reused buffer: 18.7 -> 3.1 ms (Qwen3.6-35B-A3B), 14.2 -> 3.1 ms (Qwen3.5-4B). Prompt-cache save through a pinned staging buffer into pooled blocks: 130 -> 47 ms at 32k, 338 -> 125 ms at 104.8k (Qwen3.6-35B-A3B). Tokenization of a chat prompt whose earlier messages were seen before (`host.tok_cache`): 55 -> 1.4 ms at 105k tokens. |
| Recurrent memory fix | recurrent models with rollback snapshots and several sequences per batch | the snapshots of a recurrent cell move with the cell. Before, a sequence could lose its rollback and the server aborted. |

The model-specific kernels (head size 256 attention with 4 or 8 query heads per KV head, the gated delta net kernels, the MoE ops) are written for gfx1103 and guarded by shapes. Other models with the same shapes would reach them.

## 5. Key improvements

### Prefill attention on the matrix units

The stock flash-attention kernel already uses WMMA. At long context it was neither DRAM-bound nor WMMA-bound: it used 12% of the read bandwidth and 38% of the WMMA peak. A time model from the measured peaks (LDS 151 + WMMA 116 + other VALU 35 = 302 ms, against 296-307 ms measured) showed that the phases ran one after another.

`qwen35moe.pfattn` and `qwen35.pfattn` are a rewritten WMMA kernel for head size 256: Q stays in LDS, K/V half tiles are loaded one step ahead, and V is stored transposed. One call at depth 102400: 378 -> 150 ms (ubatch 512, F16 K/V). Then nine steps, each bit-exact. The `pfvalu` kernel has the first three and the fifth:

| Step | What it does | One call at ~102.4k depth, ubatch 1024 |
|---|---|---|
| `pfvalu`: row numbers | the 4 row numbers of a warp in one 16-byte load; the second K half tile loaded before the QK products | 299.7 -> 228.0 ms (-24%); server prefill at 105k 228 -> 277 t/s |
| `pfvalu`: K stages | K in two stages of 128; one Q fragment read for both row slices of a warp | 227.9 -> 215.3 ms |
| `pfvalu`: barriers | the barriers of the K/V loop only order LDS, so global loads stay in flight | about 206 ms |
| `pfoffset` | the F16 copies of Q8_0 K/V start 128 bytes past a 256-byte boundary, so a K stage load spans two blocks | slow aligned calls 221 -> 207 ms |
| `pfvalu`: fewer VALU operations | exp without an overflow test that cannot fire (checked for all 3,274,797,592 inputs), the mask in 2 loads, KQ to half with `permlanex16`, 32-bit offsets: 1166 -> 960 instructions per tile | 203 -> 193 ms; server prefill at 105k 311.7 -> 324.2 t/s |
| `pfqpre` | the first Q fragment of each K stage read from LDS before the barrier of the stage, not after it; same operations in the same order | 183.6 -> 181.2 ms at 104.8k (-1.3%), 62.4 -> 61.9 ms at 32k; `qwen35` (16x4) 31.1 -> 30.6 ms at 32k |
| `pfkeep` | a block that runs a whole output tile keeps the Q fragments of the first 2 k steps of each K stage in registers for all K/V tiles (8 of the 162 LDS loads of a tile) and reads the one of the third k step before the barrier; the lane numbers of the Q stores and of the combine are made where they are used, so they hold no register through the K/V loop | kernel trace in the library: 192.7 -> 188.2 ms at 102.4k (-2.3%), 63.3 -> 61.6 ms at 32k, 10.5 -> 10.3 ms at 4k; a 1024-token ubatch at 102.4k 3083.5 -> 3043.9 and 3070.5 -> 3030.8 ms (4 runs per arm in each of two windows) |
| `pfplanar` | the F16 copies of Q8_0 K/V keep the KV heads apart instead of side by side in a row; same values, same size and place, the kernel gets other strides and is unchanged | kernel trace in the library: 192.7 -> 191.1 ms at 102.4k (-0.8%), 63.3 -> 62.5 ms at 32k, no change at 4k and at depth 0; a conversion launch stays at about 2.2 ms (the stock conversion for K/V that is not contiguous writes the same layout and bits, but takes 1.2 to 2.7 times as long); a 1024-token ubatch at 102.4k 11 to 16 ms shorter |
| `pfslice` | a block runs two output tiles on one half of the rows of each K/V tile and goes through the K/V tiles twice, once per half; per K/V tile it stores half as many K/V rows with half the global loads and has 4 barriers instead of 8, the softmax sits between the two barriers of the V stores and the Q fragments of 6 k steps stay in registers (852 instead of 972 instructions per K/V tile and wave, no wait for the transcendental unit); for one sequence with 64 or more blocks (497 tokens and more with 2 KV heads) on a row list of 4096 or more rows | 187.1 -> 179.5 ms at 102.4k (-4.1%), 120.3 -> 116.1 ms at 65.5k, 61.4 -> 59.1 ms at 32k, 10.3 -> 9.6 ms at 4k; a 1024-token ubatch at 102.4k 3015.7 -> 2949.4 and 3016.4 -> 2954.3 ms (4 runs per arm in each of two windows) |

After `pfvalu` the kernel ran at 193 ms against a floor of 165-174 ms, with WMMA at 61% of peak; `pfqpre` takes a little more off (row above). Server prefill at 104.8k depth was 328.6 t/s at that point. With `pfkeep` and `pfplanar` a 1024-token ubatch at 102.4k depth is 55 to 62 ms shorter in the depth benchmark (about 2%; 4 runs per arm in each of two windows) and 23 ms shorter at 32k. At 4k and at depth 0 the attention and conversion kernels of a ubatch take 2.7 and 1.2 ms less (kernel traces of 24 and 32 ubatches per arm from three and four windows); neither entry alone shows a loss there, the upper 95% bounds are below +1 ms per ubatch. In the server every 4096-token chunk at 104.8k depth with both entries on (11.86 to 12.15 s, 9 chunks from 7 server starts) was shorter than every chunk with both off (12.25 to 12.68 s). The same code differs by about 3% between server starts at that depth (12.25 to 12.71 s without the two entries), so the server runs give the sign and the depth benchmark gives the size.

`pfslice` changes the shape of a block, not the tile loop. In the kernels above a block is one output tile: its 8 waves load and store every K/V tile whole, and the two waves of a Q column group each sum one half of the rows. A `pfslice` block is two output tiles: every wave has a column group to itself, all 8 waves work on the same half of the rows of a K/V tile, and the block goes through the K/V tiles twice. Which rows a set of accumulators sums stays the same, so the results are bit-identical; only the grouping of the Q columns changes, and a Q column does not depend on the others. The accumulators of the first pass wait in pool memory (67.6 kB per block). Against `pfkeep` + `pfplanar` a 1024-token ubatch is 62 to 66 ms shorter at 102.4k depth (two windows), 41 ms at 65.5k, 22.5 ms at 32k (8 runs per arm, sd 4 to 7 ms) and 5 to 9 ms at 4k; the three entries together take 126 to 135 ms off the 3081 to 3084 ms of a ubatch at 102.4k (332 -> 347 t/s in the depth benchmark). On a row list of 4096 rows, the shortest one that takes the kernel (the fourth ubatch of a prompt from depth 0), a 1024-token ubatch is 5.7 ms shorter in the kernel trace (8 ubatches per arm) and 3 to 10 ms in wall time (16 per arm in each of two windows). In the server a 4096-token chunk at 104.8k depth took 11.54 to 11.91 s with `pfslice` on, 11.83 to 12.22 s with it off (5 server starts per arm in two windows, the arms in alternating order) and 12.35 to 12.70 s with all three off (4 starts). As above, the server runs give the sign and the depth benchmark gives the size. Generation does not change: the MTP answers at 32k and 104.8k depth take the same time per step with the entry on and off (within 0.2% at 104.8k; two server starts per arm in alternating order). With fewer than 64 blocks and on row lists shorter than 4096 rows the `pfkeep` kernel runs: there the longer blocks and the fixed part of a block (the pool, the combine) cost more than they save (0.3 to 2 ms per ubatch with the guards open). With 63 output tiles per head (497 to 504 tokens) the kernel runs and the gain is small, 3 to 12 ms per ubatch at 32k and 102.4k depth in the kernel trace. Ubatches with two sequences also take the `pfkeep` kernel; that case was not measured well enough to carry it.

### MoE expert kernels

- **Decode, one token (`qwen35moe.ffn1`):** router, top-k, routed experts, shared expert and residual in one op.
- **Decode, 2-4 tokens (`qwen35moe.ffnm`):** the same for a verification batch:
  - Tokens that picked the same expert share a warp and read its rows once.
  - The top-k runs first with one warp per token, and the expert products take one warp per expert of the batch from a list of the owners: the op per 4-token step of 40 layers 31.66 -> 28.79 ms.
  - `ffnm_q32`: the shared expert down runs in the launch of the routed down. A MoE block now takes 5 launches instead of 15.
  - In the verification step the expert products read at 79.5 GB/s, 96% of the measured roof.
- **Prefill (`qwen35moe.exptail`):** the routed expert products of a ubatch (Q4_K, Q5_K, Q6_K) on their own MMQ kernel:
  - The kernel loads the next k step during the dot products of the current one: 472.9 -> 411.4 ms per 1024 tokens.
  - 16-byte weight loads in the kernel, and `mmids`, `idshare` and `gluq8`: id lists with 256 threads per expert, shared id lists for down, and a SwiGLU that writes the Q8_1 input of down directly. Expert path 464.5 -> 422.4 ms, id lists 18.3 -> 2.3 ms.
  - After these steps the expert products take 400.6 ms against a compute-only floor of 341 ms (85%).
  - `upq8` (measured after the line above): the up product with Q4_K or Q5_K weights reads the gate values of its tile after the last k step and writes the Q8_1 input of down itself, with the expressions of the SwiGLU and quantize kernels. A Q6_K up product keeps its kernel and the SwiGLU kernel: its kernel would need all 256 vector registers, and a fixture trace showed no gain for it. No SwiGLU kernel (0.50 ms per layer) and no F32 output of up; the up call is 0.14-0.17 ms longer. The four expert kernels of a layer take 0.32-0.33 ms less for 1024 tokens (median of 78 layer calls in a kernel trace), 13-14 ms per ubatch. A 2048-token prompt: -1.2% at depth 4096, -0.7% at 32768, -0.4% at 102400 (medians of 5 runs per arm). Server prefill does not resolve a difference of this size. Batches of 9, 17, 33 and 63 tokens at 32768 cells, where the kernel bodies of 16 to 48 columns run, on the release build of entry 87 (section 6), 3 pairs of processes: +2.820 ms for the four batches (+0.35 %, standard error 4.864 ms), the entry on is faster in 1 of 3 pairs and the ranges of the two arms overlap, so no difference is shown.
  - `actq8` (measured after `upq8`): the add and norm kernel in front of the feed-forward also writes the Q8_1 blocks with sums of every token (2.4 MB for 1024 tokens, the 16 blocks of a token in a row), and the gate and up products read the blocks of the token of a column. The scatter quantize kernel, which wrote every token to its 8 compact rows (18.9 MB, 0.36 ms per layer), does not run. It acts only with `qwen35moe.exptail` on and for Q4_K / Q5_K weights. The norm kernel is 0.02-0.05 ms longer; gate and up are 0.02-0.04 ms shorter each. That comes with this layout of the blocks (in a test build with the blocks ordered by block number, then token, both were 0.01-0.02 ms longer); the cause is not isolated. The six kernels of a layer from the norm to the down product take 0.35-0.41 ms less for 1024 tokens (medians of 234 layer calls, five pairs of kernel traces at depth 0): 13.7-15.9 ms per ubatch by the medians, 12.8-16.5 ms by the means. A 2048-token prompt: -1.3% at depth 0, -0.9% at 32768, -0.7% at 102400 (medians of 5, 5 and 4 runs per arm in turn, the ranges do not overlap). Server with the benchmark arguments, 4096-token prompts, instances of the two arms in turn, 8 per arm, the first instance of a window not counted (it was the fastest of its window in 2 of 3 windows): 915.9 -> 926.1 t/s at depth 0 (-1.1% time; every request with the entry on is faster than every request with it off) and 592.2 -> 597.3 t/s at 32768 (-0.8%; the medians of the instances do not overlap, single requests do). At 104791 about -0.4% (one instance per arm in each of two windows, 2 requests each). Generation does not change. These numbers are from a tree without `pfkeep`, `pfplanar`, `pfslice`, `pfattnpost` and `pfq8_nof32` and with the first form of the `upq8` kernels. In a tree with them, the 2048-token prompt at 32768, 5 pairs of runs: -0.6% (the entry on is faster in every pair). On the release build of entry 87 (section 6), a 2048-token prompt from an empty context, 4 pairs of processes with the entry on and off in turn: 2187.321 -> 2161.623 ms by the means, -25.698 ms (-1.17 %); the entry on is faster in 4 of 4 pairs and the ranges of the two arms are apart. Two things stay as they were: the 18.9 MB buffer of `qwen35moe.qshare` is still reserved (a product that takes the kept column lists but not the blocks writes it first), and the trace line of `qwen35moe.qshare` still counts the gate product as one that quantized its input.

### Delta net prompt kernel

The 30 delta net blocks run one kernel call each per prompt ubatch (`qwen35moe.gdnpf`; `qwen35.gdnpf` is the same kernel for the 24 blocks of Qwen3.5-4B, whose delta net has the same shapes: 32 value heads, 16 q/k heads, head size 128). A lane keeps 16 state rows of one column in registers for all tokens of the ubatch, and two value heads read the q and k rows of one q/k head.
- **`gdnpf_order`:** the 16 blocks that read the same q and k rows start together: 4.56 -> 3.69 ms per call, 244 -> 135 MiB fetched.
- **`gdnpf_sync`** (ubatches of 512 tokens or more, counted over all sequences): after the start nothing kept those blocks at the same token, so a q/k row still came from memory several times. The kernel has 8 warps per block instead of 4 and a barrier every 128 tokens, takes 2 tokens per loop turn and writes its fused multiply-adds out with `fmaf`. Every lane runs the same operations on the same words in the same order, so the bits are the same. Below 512 tokens `q35moe_gdnpf` runs: for one sequence of 256 tokens or less the new kernel shows no gain (standalone kernel, one run per size), and 384 tokens, timed once, gave 1193.7 -> 1152.4 us per call with the new kernel and stay on `q35moe_gdnpf`.
  - Library, a 2048-token prompt from an empty context, entry on against off in alternating processes: 2184 -> 2136 ms (medians of 7 processes per arm from three windows; on 2120-2149 ms, off 2157-2294 ms), about 24 ms per 1024-token ubatch. In a context with rollback snapshots and 4 sequences, as the server makes it: 2187 -> 2147 ms (3 processes per arm).
  - Server, 4096-token prompts, one instance per pass in the order off / on / off / on: depth 0 4534 -> 4467 ms (903.5 -> 916.9 t/s), depth 4096 4841 -> 4791 ms, depth 32768 6982 -> 6920 ms. The counted difference at depth 0, -66 ms, is about 17 ms per ubatch; an earlier block on / off / on gave 18 ms. At each depth every counted request with the entry on was faster than every request with it off (6 per arm). One request with the entry on at depth 0 is not counted: it ran beside 0.58 cores of other load and took 4537.2 ms, more than three of the six requests with the entry off. The harness repeats a request that ran beside 0.5 cores or more, and the repeat (4463.9 ms) is counted. With the first value the difference at depth 0 is -63 ms instead of -66 ms.
  - Kernel trace, one process per arm, at a lower GPU clock than the plain runs: 3.95 -> 3.23 ms per call at 1024 tokens (240 calls per arm), interquartile range 287 -> 78 us.
  - Two sequences in one ubatch gain more: 512 + 512 tokens 3.78 -> 2.96 ms per call (standalone kernel).
  - `qwen35.gdnpf_sync`: 1586.5 -> 1508.3 us per call at a 512-token Qwen3.5-4B ubatch (kernel trace, 96 calls per arm), about 2 ms per ubatch of 24 calls. On the release build of entry 87 (section 6), Qwen3.5-4B in the depth benchmark at depth 8192 (F16 K/V, ubatch 512), 4 processes per arm in turn: prefill 812.70 -> 817.29 t/s (+0.56 %), decode 24.4198 -> 24.4208 t/s; the ranges of the two arms overlap in both, so no difference is shown.

### MTP verification: fused few-token ops and delta net replay

With MTP the server drafts 3 tokens with the MTP head and verifies them in one 4-token batch of the target model. That batch, not one-token decode, is the hot path, so it got its own ops:
- **Attention (`qwen35moe.fagqa4`):** attention of 2-4 tokens over K/V rows that reads F16 or Q8_0 K/V as it is stored and loads each K/V row once for both query groups. One-token `qwen35moe.fagqa` does the same for decode. With Q8_0 K/V at depth 100k it lifted one-token decode from 8.1 to 15.9 t/s, because the stock path converted the whole cache to F16 on every call.
- **Attention of 3 and 4 tokens with the next tile on the way (`qwen35moe.fa4pipe`):** with Q8_0 K/V and a list of 16384 rows or more, a thread of the 3-4 token kernel holds 128 registers of output accumulators. No load could be on the way during the products, so the kernel waited for each group of loads with no work behind it and read K/V at 61 GB/s. The new kernel does the same WMMA and float operations on the same values with other loads and waits:
  - 7 of the 16 accumulators of a thread are in shared memory between their products (the count is a bound, not a tuned number: as many as the 64 KB of a block hold; 4 to 7 measure within 0.5%). The loads of the next K/V tile go out during the last K products of the current tile and are waited for at fixed places. One copy of the tile loop serves every kind of block; before, three copies had three register layouts and the slowest block set the time.
  - Kernel time per K/V tile of a block: 6.70 -> 5.21 us (76 GB/s). The same load order with one accumulator per group, which is its bound, takes 5.17 us. Per call at 104960 rows: 1825 to 1869 -> 1502 to 1506 us in two processes of one window (-17.8 to -19.4%); 603 -> 521 us at 33024 (-13.5%), 333 -> 307 us at 16640 (-8%). The part of a call outside the tile loop is about 46 us longer (76 against 29 us), so the gain is 25 us at 16384 rows and the kernel is slower below about 8192 rows.
  - 4-token step of the target model (10 calls): 72.4 -> 68.9 ms at depth 102400, 63.4 -> 62.5 ms at 32768. On the release build of entry 87 (section 6), 48 steps per process, 4 pairs of processes at 102400: 72.892 -> 69.078 ms by the means, -3.814 ms (-5.23 %), the entry on is faster in 4 of 4 pairs. MTP step in the server on the same answers (5, 7 and 8 texts of 256 tokens, each in 2 pairs of server instances): 87.5 -> 83.6 ms at depth 104791 (29.5 -> 30.8 t/s), 69.3 -> 68.1 ms at 32768 (40.7 -> 41.3 t/s), 61.1 -> 61.1 ms at depth 0. Lists below 16384 rows, 2 tokens and F16 K/V keep their kernels.
  - The entry has no condition of its own: it takes each op that `qwen35moe.fagqa4_burst` took, so that entry is its only need. It runs with `qwen35moe.fa4valu` on or off (it has the exp of that entry) and does not need the 31-bit offset check of that entry (64-bit row addresses).
  - Empty asm statements keep the loads and waits at their places. They have no instruction and change no value: another compiler gives the same bits, and its code object has to be measured again. Without the wait after the last K products the same kernel takes 1770 us at 104960 rows.
- **Attention of 5-8 tokens (`qwen35moe.fa8q8`):** batches that verify 4 to 7 drafts run the prefill kernel (`pfvalu`); with Q8_0 K/V that kernel now reads the Q8_0 rows and makes the same halves as the F16 copy in registers, so the whole-cache F16 copy is gone for these batches too. 8-token batch at depth 102400: 154.1 -> 105.9 ms (attention 67.6 -> 19.8 ms per batch), at 32768: 114.7 -> 98.8 ms.
- **Recurrent blocks (`prepn`, `gdnn`, `postn`):** conv/SiLU/norm/beta/gate, delta net and gated norm of all tokens in one op each. A 4-token recurrent block takes 13 launches instead of 27.
- **Delta net replay (`qwen35moe.gdn_replay`):** to roll back rejected drafts, the stock path writes one recurrent-state snapshot per token. Instead, a verification batch now keeps the state before the batch and the k, v, gate and beta of its tokens. The next batch first replays the accepted tokens.
  - The replay runs graphs made at context creation, with persistent inputs.
  - Delta net per call: 148.1 -> 81.0 us. 4-token MTP step: 74.5 -> 72.3 ms at depth 32768, 94.2 -> 91.7 ms at 104.8k.
  - With 5 to 7 drafts (`n_rs_seq` 5 to 7), `qwen35moe.gdn8` gives the batches of 6 to 8 tokens the same ops and the replay form. Verification step of 8 tokens at depth 32768: 115.2 -> 103.6 ms (2035 -> 1514 launches), at 102400: 156.0 -> 144.8 ms; 6 tokens at 32768: 104.7 -> 94.7 ms. Same bits.
  - Upstream #31669 rolls back by its own replay at graph level. The fused ops of a gfx1103 build work on snapshot rows, so such a build keeps the snapshots for qwen35/qwen35moe, and `gdn_replay` does the replay inside the fused kernels. A state save/restore after a verification batch works with both.
- **Verification batches of 5-8 tokens (`fa8q8`, `gdn8`, `mv8` together):** batches that verify 4 to 7 drafts now stay on fused paths; MoE experts stay on the stock MMQ path from 5 tokens (`get_mmvq_mmid_max_batch` is 4 for the K-quants on RDNA3, so a fused MMVQ form would change the bits). Same bits as the stock path. Step time of the target batch (Q8_0 K/V, rollback-capable, median of 48 steps), before -> after:

  | Tokens | depth 32768 | depth 102400 |
  |---|---|---|
  | 4 | 62.7 -> 63.0 ms | 71.5 -> 71.6 ms |
  | 5 | 88.1 -> 72.2 ms | 129.9 -> 81.6 ms |
  | 6 | 104.3 -> 78.4 ms | 144.1 -> 85.7 ms |
  | 7 | 110.1 -> 82.5 ms | 149.0 -> 89.7 ms |
  | 8 | 114.8 -> 86.7 ms | 154.4 -> 94.4 ms |
  | 9 | 131.3 -> 131.5 ms | 174.6 -> 174.9 ms |

  An 8-token batch takes 1375 kernels instead of 2035. The benchmark uses 3 drafts (4-token batches), so this only matters for more drafts, two slots verifying at once (`mv8`) and prompt tails of 5-8 tokens (`fa8q8`, `mv8`).

### Launch fusion

The small ops of a decode step are launch-bound: they move 18.6 GB/s, and a launch inside a HIP graph costs 1.5-2.3 us.
- **One token:** `prep1`, `gdn1`, `post1`, `ba1` and `mvshare` fuse the recurrent block and share Q8_1 copies of the inputs. One-token graph at depth 4096: 1503 -> 1143 launches.
- **4-token verification step at depth 32768:**
  - `mvsharen` (the Q8_0 products of one input in one launch over all matrices), `ban` and `gdnn_pre`: 930 -> 800 launches.
  - `decq8` (norms that write the Q8_1 copy of the next product), `addnorm`, `attnpost` and `sumnorm` (residual adds and block ends in the kernel next to them): 800 -> 619 launches, 0.67 ms per step.
- **Prefill:** `qwen35moe.pfq8` cuts quantize launches per 1024 tokens from 161 (23.6 ms) to 42 (2.3 ms), and `ffntail` fuses the MoE tail. Server prefill at depth 0: 808 -> 834 t/s. `attnpre` runs the norm, the RoPE and the Hadamard product of q and of k in one kernel: 0.68 -> 0.20 ms per call. Larger FMA tiles in `pfmmn` and beta and alpha in one launch (`pfmmn_ba`): F32 products 44.3 -> 32.3 ms per 1024-token ubatch. Two more prompt entries: `pfattnpost` runs the rotation back of the attention output, the copy of the gate, its sigmoid and the product as one kernel (2.05 -> 0.72 ms per attention block), and `pfq8_nof32` leaves out the F32 outputs of the gated norm and of that kernel, which only the next product would read through its Q8_1 copy, and runs that product in the same step (0.71 -> 0.48 ms and 0.72 -> 0.58 ms per call). In traced prefills at depth 0 (6 processes per arm, each entry also off alone) their kernels take 42.7 -> 21.1 ms per 1024-token ubatch: -13.2 ms for `pfattnpost` and -8.4 ms for `pfq8_nof32`. The kernels are 99.5 % of the wall time of a ubatch and no other kernel moves with the entries, but the delta net kernel `q35moe_gdnpf` took 3.8 to 5.8 ms per call (30 calls per ubatch) from process to process in every arm. With its time taken out, the wall time of a ubatch falls by 20.2 +- 3.0 ms (1.7 %) with both entries; `pfattnpost` alone is resolved (-14.6 +- 2.5 ms), `pfq8_nof32` alone is not (-5.6 +- 2.5 ms). The per-call times are the same at depth 32768 and 102400.

### Draft vocabulary shortlist

The MTP head ends in a 248320 x 2048 Q8_0 output matrix of about 540 MB, which every draft token reads. `--spec-draft-shortlist FILE --spec-draft-shortlist-n N` makes the head compute only N rows:
- the control and user-defined tokens;
- the tokens the sequence of the draft has seen (each sequence has its own list, so the drafts of one slot do not depend on the other slots);
- the most frequent tokens of the file.

The picked rows get the same products as in the whole head. The backend samplers see the list as candidates, so probabilistic acceptance still compares against the distribution the draft was sampled from. Drafting with 16384 rows at depth 4096: 24.6 -> 5.9 ms per step, and each further 16384 rows cost about 1.3 ms.

`qwen35moe.mtpstore` ends the catch-up graph of the draft context once K and V of its tokens are stored, because nobody reads the rest of that graph. This saves about 5.7 ms per step at depth 102400.

### The four classes of optimization

| Class | Entries | Phase | Representative number |
|---|---|---|---|
| **1. Fuse small ops, cut launches** | one token: `qwen35moe.prep1/gdn1/post1/ba1/mvshare/ffn1`, `qwen35.prep1/gdn1/post1/mvshare`; 2-5 tokens: `qwen35moe.rs1/prepn/gdnn/postn/convpfrs/mvsharen/ban/gdnn_pre/decq8/addnorm/attnpost/sumnorm/ffnm_q32`, 6-8 tokens: `qwen35moe.gdn8/mv8`; prompt ubatch: `qwen35moe.pfattnpost` | decode (`pfattnpost`: prefill) | 4-token verification step: 930 -> 800 -> 619 launches. One-token graph: 1503 -> 1143. MoE FFN: 15 -> 5 launches per block. 4-token recurrent block: 27 -> 13. |
| **2. Read fewer bytes** | decode: `qwen35moe.fagqa/fagqa4/fa8q8/mtpstore/ffnm`; prefill: `hip.mmq_dense_order`, `qwen35moe.gdnpf_order/gdnpf_sync/gluq8/upq8/actq8/pfq8/pfq8_nof32/qshare/idshare/attnpre`; the draft shortlist (a server option) | both | Dense Q8_0 products: 18.2 -> 5.5 GiB read per ubatch. Q8_0 K/V decode at 100k: 8.1 -> 15.9 t/s. Drafting: 24.6 -> 5.9 ms per step. |
| **3. Change the read pattern** | `qwen35moe.pfvalu` (loads, stages, barriers), `qwen35moe.pfoffset/pfplanar/exptail/fagqa/fagqa4_burst/fa4pipe/gdn_replay/ban/prepn_load/pfmmn/pfmmn_ba`, `hip.mmq_dense_pipe`, `qwen35.pfvalu` (loads, stages, barriers) | prefill (bursts, `fa4pipe/gdn_replay/ban/prepn_load`: decode) | Prefill attention at 102.4k: 299.7 -> 228.0 ms per call (-24%). Experts: 473 -> 411 ms per ubatch (-13%). Dense: 334 -> 304 ms (-9%). |
| **4. Use the matrix units (WMMA)** | `qwen35moe.pfattn/pfvalu/pfqpre/pfkeep/pfslice/fa4valu`, `qwen35.pfattn/pfvalu/pfqpre` | prefill (`fa4valu`: decode) | Prefill attention at depth 102400: 378 -> 150 ms per call. WMMA now at 61% of peak in that kernel. |

Each number compares the build with the entry against the build without it, the same graph before and after, at the time the entry was added. The F32 router/beta/alpha products of a prompt (`qwen35moe.pfmmn`) use FP32 FMA tiles that give the bits of rocBLAS SGEMM, not WMMA. The int8 MMQ products already used WMMA in the stock build.

## 6. All changes

One entry per commit, in history order. The commits with the subject `docs : ...` change only documents and have no entry. `<entry>` names are rows of the kperf table as the commit left it; entries 53-59 merge some of them into the entry they extended.

1. **server : allow input messages without the optional type.** Upstream PR #32150 (Mason M), unchanged.
2. **hip : avoid RDNA3 MMQ spills in the J=32 kernel.** Upstream PR #31751 (ravel7524), unchanged.
3. **server : Responses API fixes, pending cancellations before retried work.** Streamed events carry `created_at` and `model`. Unmappable input items are named in the error. Empty reasoning items are skipped. A rejected late system message gives HTTP 400. Pending cancellations go ahead of retried work again, so a retry can reuse the released prefix.
4. **server : context checkpoint placement, slot reuse, per-model env, HTTP keep-alive.** Adds `--checkpoint-offsets`, `--checkpoint-mid-prompt`, `--checkpoint-keep-system`, `--slot-select-reuse`, `--ctx-exceed-fail-one`, the preset key `env` and `--http-keep-alive-timeout`, for several conversations that share a long system prompt on a recurrent or hybrid model. All are off by default.
5. **common, llama, server : --grammar-forced-max, take the tokens that the grammar forces without sampling.** Tokens that every grammar path requires are appended without sampling and decoded in one batch with the next sampled token.
6. **hip : gfx1103 MMVQ parameters, WMMA flash attention for 8 GQA columns and K/V row lists, mask scan bounds.** See section 4.
7. **memory : the rollback snapshots of a recurrent cell move with the cell.** Fixes lost rollbacks (and a server abort) with three or more sequences per context. Test: `test-recurrent-rollback`.
8. **ggml-hip : option GGML_HIP_NO_VOPD, on by default, no VOPD on GFX11.0/11.5.** See sections 4 and 7.
9. **ggml : kperf table for the gfx1103 fast paths, GGML_HIP_GFX1103_FAST.** The table, `GGML_KPERF_OFF` / `GGML_KPERF_TRACE`, the start-up lines, and the first entries `hip.moe_ncols32` and the lossy `hip.rope_fuse_mrope`.
10. **llama, common, server : host entries of the kperf table: lazy sampler clone, KQ mask runs, top-k first.** CPU work between the graphs of a speculative step: sampling and acceptance per MTP step 0.97 -> 0.17 ms at depth 4096.
11. **qwen35 : fused one-token ops, one-token attention and prompt kernels on gfx1103.** `qwen35.mvshare/prep1/gdn1/post1/fagqa/pfattn/convpf`, and the lossy `qwen35.q6k_mmq`.
12. **qwen35moe : fused one-token decode ops on gfx1103.** `qwen35moe.mvshare/prep1/gdn1/post1/ba1/ffn1/fagqa/rs1`. One-token graph 1503 -> 1143 launches. Q8_0 K/V decode at 100k 8.1 -> 15.9 t/s.
13. **qwen35moe : ops for verification batches of 2 to 5 tokens.** `fagqa4`, `fagqa4_burst`, `fagqa_burst`, `prepn/gdnn/postn`, `ffnm/exponce/ffnm_topk/ffnm_list/ffnm_q32`.
14. **qwen35moe : prompt conv op, prefill attention, expert products, shared Q8_1 copies and F32 products on gfx1103.** `pfattn` (378 -> 150 ms per call at 102400), `convpf/convpfrs`, `exptail`, `qshare`, `pfmmn`.
15. **qwen35moe : delta net kernel for prompt batches.** `gdnpf` writes slot 0 only after a ubatch that cannot be rolled back. `gdnpf_order` keeps the q/k rows in L2: 4.56 -> 3.69 ms per call, 244 -> 135 MiB fetched.
16. **speculative : draft-mtp vocabulary shortlist, MTP graphs without outputs only store K and V.** See section 5. Test: `test-speculative-shortlist`.
17. **qwen35, qwen35moe : prefill attention of head size 256: row-number loads, staged QK, local barriers, fewer VALU ops, copy offset.** `pfload`, `pfqk`, `pfbar`, `pfvalu`, `pfoffset` (section 5).
18. **hip : dense Q8_0 products on MMQ in column groups and with a pipelined kernel on gfx1103.** `hip.mmq_dense_order` (18.2 -> 5.5 GiB read per ubatch) and `hip.mmq_dense_pipe` (334 -> 304 ms per ubatch).
19. **qwen35moe : prompt expert products and Q8_1 producers on gfx1103.** `exptail_pipe`, `exptail_ld16`, `mmids`, `idshare`, `gluq8`, `pfq8`, `ffntail`. Server prefill at depth 0: 808 -> 834 t/s.
20. **qwen35moe : verification step with shared few-token products, fused decode norms and delta net replay.** `mvsharen`, `ban`, `gdnn_pre`, `decq8`, `addnorm`, `attnpost`, `sumnorm`, `gdn_replay`. Verification step 930 -> 619 launches.
21. **tests : test-kperf, server README section on the kperf table.** `test-kperf` checks defaults, lists, needs chains, trace and start-up lines in child processes.
22. **qwen35, qwen35moe : delta net prompt kernel for qwen35, q/k L2 norms in the convpf op.** `qwen35.gdnpf/gdnpf_order`, `qwen35.convl2`, `qwen35moe.convl2`.
23. **qwen35, qwen35moe : prompt SwiGLU and add+norm kernels write the Q8_1 copy of the next product.** `qwen35.gluq8/qshare/pfaddnorm`, `qwen35moe.pfres/shgluq8`. For a 512-token Qwen3.5-4B batch, `qwen35.gluq8` saves 12-17 ms.
24. **qwen35 : attention of 2 to 8 tokens on the fagqa4 kernel, convpf from 3 tokens.** `qwen35.fagqa4`: attention per graph at depth 8192 5.2-5.3 -> 3.9-4.0 ms (2-4 tokens). `qwen35.convpf_small`: conv kernels per graph 2.1-3.7 -> 0.14-0.56 ms.
25. **hip : MMQ K-quant products of 289-384 or 480-512 columns in pairs of column tiles on gfx1103.** `hip.mmq_kquant_order` (section 4).
26. **server, common : host.ckpt_reuse, a context checkpoint takes the host buffer of a dropped one.** Up to 8 free buffers per context instead of a new allocation whose pages fault in during the copy. Prompt time per request -12 to -63 ms on Qwen3.6-35B-A3B at 32k and 104.8k, -47 ms median per warm Qwen3.5-4B request.
27. **ggml-cuda : qwen35moe.fa4valu, the verification attention of 2 to 4 tokens takes the parts of pfvalu that make each kernel faster.** The exp without the overflow test for the Q8_0 kernel of 3-4 tokens at 16384 rows or more (the other two parts make that kernel slower), the exp and the KQ conversion for shorter lists, all three for 2 tokens and F16 K/V. Same bits. Attention per verification step at 32k 6.52 -> 6.40 ms, at 104.8k 19.71 -> 19.24 ms. Test: `q35moe-hip-fa4valu`.
28. **ggml-cuda : qwen35moe.gdnr_dpp, ban_dpp, prepn_load, faster kernels for the delta net state, the beta/alpha products and the prep op of a verification batch.** Lane sums with DPP moves instead of `ds_bpermute`, q loaded after the replay (219 -> 160 VGPRs), one barrier for the column sums, all prep inputs loaded at the start. Same bits. The three kernels per verification step: 3.07 -> 2.60 ms at 32k, 3.02 -> 2.57 ms at 104.8k (gdnr 80.1 -> 67.6 us per call).
29. **ggml, ggml-cuda, llama : hip.inputs_n and host.input_defer, the inputs of a graph go to the device in one kernel and the graph does not wait for them.** The host inputs of a split are copied by one kernel that reads the pinned host buffer (one copy call each before), and the scheduler launches the last split without waiting for these copies; libllama waits before it writes the next inputs. Same bytes, same graphs. MTP step of the main model: -0.18 / -0.20 ms per step at 32k / 104.8k (medians), copy kernels 40.6 -> 10 per step.
30. **common, server : draft-mtp, a sequence that starts at position 0 pairs its first token with a zero row, a cleared slot clears its MTP row.** The MTP input of position 0 was the last hidden row of the request that ran in the slot before, so with probabilistic drafting a request with a fixed seed gave another text after another request. Position 0 now gets a zero row in both the device-row and the host path, as on a new server, and `common_speculative_reset()` clears the row when a slot is cleared. The drafts at position 0 (and with probabilistic drafting the text) change to those of a new server; the target and the speed do not change. Upstream PR #28333 has the same zero row for the older code. Test: `test-speculative-mtp` (needs a model with an MTP head).
31. **server : the prompt cache keeps the draft-mtp row of a prompt, a copied slot gets the row of its source.** A prompt cache entry now keeps the MTP row like a context checkpoint, a slot copy (shared prompt prefix, several completions) copies it, and a checkpoint without the row gives a zero row. A prompt loaded from the cache now drafts as if it had stayed in the slot. On Qwen3.6-35B-A3B every request order of the order gate gives the tokens of a new server; ms per MTP step at 32k within 0.2% of the build before.
32. **ggml-cuda : qwen35moe.fa8q8, attention of 5 to 8 tokens per sequence reads the Q8_0 K/V rows, no F16 copy of the cache.** The `pfvalu` kernel of batches with 5 to 8 tokens per sequence loads the int8 and the scale of each element it would load from the F16 copy and makes the same half in registers, so `launch_fattn` makes no F16 copy of K/V. Same bits (all other kernels instruction-identical). Attention per op at 104960 rows 6.93 -> 2.01 ms, at 33024 rows 2.21 -> 0.61 ms. Verification batch of 5 / 8 tokens at 102400: 130.0 -> 81.5 / 154.1 -> 105.9 ms. Test: `q35moe-hip-fa8q8`.
33. **ggml-cuda, llama : qwen35moe.gdn8, the delta net block of a verification batch of 6 to 8 tokens takes the few-token ops and the replay form.** `prepn`, `gdnn`, `gdn_replay`, `postn` and `ban` up to 8 tokens; a new replay kernel loads the inputs in chunks of 4 tokens (170 VGPRs). Same bits. 8-token verification step 115.2 -> 103.6 ms at 32k, 156.0 -> 144.8 ms at 102400.
34. **ggml-cuda, llama : qwen35moe.mv8, the shared-input Q8_0 products of 6 to 8 tokens in one launch.** `mvsharen` (Q8_1 copy once, one launch over all matrices) also for 6-8 columns, also two sequences of 4 tokens. Each row is the one-warp block of `mul_mat_vec_q` for that column count, the kernel the stock product runs on gfx1103. Same bits. 8-token verification step at 32k: -100 launches, -0.6 to -0.7 ms per step.
35. **ggml, llama, common, server : host.ckpt_prefill, ckpt_pinned, state_bounce, pcache_pool, slot_io_pool, the device maps less pageable host memory.** With ROCm a copy of more than 64 KiB from or to pageable memory maps its pages for the device until they are unmapped, and the kernel stops the queues of the process each time it moves such a page. Prompt-cache states go through a pinned staging buffer into pooled 8 MiB blocks, checkpoint buffers come from a pinned pool (with `HSA_USERPTR_FOR_PAGED_MEM=0`) that is filled at load, slot files are read through the staging buffer. Same bytes. Main model with `HSA_USERPTR_FOR_PAGED_MEM=0 --no-host`: pins of pageable memory per test block 2290 -> 20, eviction time 3.0 -> 1.2 s per block; prompt-cache save 130 -> 47 ms at 32k and 338 -> 125 ms at 104.8k, load 40 -> 55 ms and 112 -> 157 ms. Qwen3.5-4B: pins 10032 -> 0, eviction time 2.4 -> 0.3-1.2 s per block.
36. **ggml-cuda : hip.mmq_kquant_xs, dense Q6_K products on MMQ take a kernel that unpacks x once per tile and reads y into registers.** Same bits; Qwen3.5-4B prefill at depth 8192 -4% (section 4).
37. **ggml-cuda : hip.mmq_kquant_xs takes dense Q4_K products.** Same bits; Q4_K products -10 to -28% (section 4).
38. **ggml-cuda : hip.mmq_kquant_xs takes dense Q5_K products.** Same bits; Q5_K products -4 to -25%; with the Q4_K and Q6_K steps, Qwen3.5-4B prefill at depth 8192 -11%, prompt batches of 64 to 512 tokens -10 to -23% (65 tokens -3 to -4%), Qwen3.5-4B request -49 ms warm (-6.5%) and -0.54 s cold (section 4).
39. **tests: test-fusion takes gguf_context_ptr from ggml-cpp.h.** Since entry 35, `common.h` brings in `ggml-cpp.h`, whose `gguf_context_ptr` clashed with the struct of the same name in the test, so `test-fusion` did not compile. The test now uses the one of `ggml-cpp.h`.
40. **common, llama : draft-mtp shortlist per sequence, the drafts of a slot do not depend on the other slots.** The shortlist gave a row to every token that any slot had seen, so with several slots the drafts of one slot (and with probabilistic drafting its text for a fixed seed) depended on the other conversations, also after they had ended. Each sequence now has its own list (`llama_set_logits_rows_seq()`), and the MTP head and the samplers of an output use the list of its sequence. With one busy slot the list is the same as before: on Qwen3.6-35B-A3B the 32k / 104.8k cells give the same tokens and drafts, ms per step within 0.3%. The order gate (a d0 request after another slot ran another conversation) now gives the tokens of a fresh server. Four busy slots with two shared prompts: acceptance 0.678 -> 0.660, 64.5 -> 64.0 t/s. Test: `test-speculative-shortlist`.
41. **common, server : preset profiles, one key turns a group of router preset options on or off.** A preset key `<profile>.<key> = value` is an option of the named profile and acts only while `profile = <profile>` is set, in `[*]` for all models or in a model section (`profile = none` turns it off for one model). The router logs each option a profile changes and each profile that is off, and its own command line still wins. A preset without profile options gives the same child arguments and env as before. Meant for the optional settings of Qwen3.6-35B-A3B for coding agents, default off. Test: `test-preset-profile`.
42. **ggml-cuda, llama : qwen35moe.attnpre, the norm, the RoPE and the Hadamard product of q and k of a prompt ubatch in one kernel.** In ubatches of 64 or more tokens, RMS_NORM with the weight, the M-RoPE and the Hadamard product of 256 of q and of k run in one kernel that reads the input once, with the statements of `rms_norm_f32`, `rope_multi` and `fwht_cuda` in their order. Same bits. 0.68 -> 0.20 ms per call, about -9.7 ms per 1024-token ubatch; 4096-token prompts -1.1% (d0), -0.45% (32k), -0.24% (104.8k). Test: `q35moe-hip-attnpre`.
43. **ggml-cuda : qwen35.pfqpre, qwen35moe.pfqpre, the prefill attention reads the first Q fragment of a K stage before the barrier.** `tile_Q` does not change in the K/V loop, so the `pfvalu` kernel can issue that LDS read before the stores of the K stage and its barrier. Same operations in the same order, same bits; the other kernels of the 8x8 and 16x4 instances are instruction-identical. One call at 104.8k 183.6 -> 181.2 ms, at 32k 62.4 -> 61.9 ms (same-process A/B); expected about -0.8% of the prompt time at 104.8k, within the pass-to-pass spread of the server runs. Not with `fa8q8`. Test: `qwen35-hip-pfqpre`.
44. **ggml-cuda, llama : qwen35moe.pfmmn_tile and qwen35moe.pfmmn_ba, larger tiles for the F32 router products and one launch for beta and alpha.** `pfmmn_tile`: 8 rows x 8 tokens per thread instead of 4 x 4, the loads of the next 16 k in registers during the products, two shared buffers and one barrier per step. `pfmmn_ba`: in a prompt ubatch the graph code builds the alpha product right after the beta product of the same input and marks it, and the backend runs both in one launch (beta and alpha had 8 blocks each for 12 compute units). Each value keeps its fma chain and k order, so the bits of SGEMM stay. The 99 F32 products of a 1024-token ubatch: 44.3 -> 32.3 ms; 4096-token prompts -1.0% (d0), -0.6% (32k), within the noise at 104.8k (medians of 6 and 4 interleaved server runs). Test: `q35moe-hip-pfmmn`.
45. **tests : q35moe-hip-pfmmn, a call of the base kernel is not counted as a call of the beta and alpha launch.** The trace line `kernel=base` also contains `kernel=ba`; the fixture now tests for `base` first.
46. **ggml-cuda : remove the lossy entry hip.rope_fuse_mrope.** The gfx1103 build keeps RMS_NORM, MUL and ROPE separate for every MROPE/IMROPE model; the other rope modes keep the upstream fusion.
47. **llama : qwen35moe, name the fixture of the few-token delta net check instead of a local script.** Comment only.
48. **ggml-cuda : the qshare, pfq8 and decq8 totals of a context are logged only with the trace of the entry.** They were printed at every context destruction.
49. **ggml-cuda : q35moe_disjoint in q35moe-common.cuh, pfmmn_ba uses it instead of its own lambda.** One overlap test for the fused ops; host code only, the device code does not change.
50. **server : host.ckpt_pinned, the comment names the models instead of one machine setup.** Comment only.
51. **server : README, a neutral example for preset profiles.** A profile that turns on a longer context with a Q8_0 K/V cache.
52. **ggml-cuda : prefill attention of head size 256, one list of candidate kernels and one occupancy check.** The same kernels in the same cases: each candidate has its entry, its base kernel, its guard and its trace line, and one helper checks once per kernel and device that it splits the work like the generic kernel. Host code only.
53. **ggml-cuda : qwen35.pfvalu and qwen35moe.pfvalu take in pfload, pfqk and pfbar.** Each of those entries only extended the kernel of the one before, and with the defaults the pfvalu kernel ran unless its 31-bit offset check failed (from about 2M K/V cells). The pfattn kernel now has two forms, the base kernel and the pfvalu kernel; pfvalu checks the row list alignment that pfload checked, and when it cannot run the base kernel runs. Six entries less; the kernels that run with the defaults are instruction-identical.
54. **ggml-cuda : qwen35moe.exptail takes in exptail_pipe and exptail_ld16.** The weights of the architecture have 512 or 2048 rows, so the base kernel only ran with exptail_pipe off. exptail now runs the pipelined kernel with 2 row tiles per block and the 16-byte loads of the Q4_K and Q5_K words; it checks the row count and the 16-byte alignment of Q4_K/Q5_K weights when it picks a product, and such products that do not match stay on the stock MMQ path. The trace line is `Q35MOE_EXPTAIL_HIT`. Two entries less; the three kernels that run are instruction-identical.
55. **ggml-cuda : qwen35moe.pfmmn takes in pfmmn_tile.** The 4x4 kernel only ran with pfmmn_tile off; pfmmn now runs the 8x8 kernel, which gives each value the same fused multiply-add chain. The trace lines say `kernel=tile` or `kernel=ba`, and the fixture `q35moe-hip-pfmmn` counts these two kinds. One entry less; the kernel that runs is instruction-identical.
56. **ggml-cuda : qwen35moe.gdn_replay takes in gdnr_dpp.** The replay kernel of 2 to 5 tokens without DPP moves and the 6 to 8 token form without them only ran with gdnr_dpp off. gdn_replay now runs the DPP kernels (lane sums with DPP moves, q loaded after the replay, the kept inputs written before the token loop). The replay kernel without a batch (`gdnm`) is unchanged. One entry less; the kernels that run are instruction-identical.
57. **ggml-cuda : qwen35moe.ban takes in ban_dpp.** The beta/alpha kernel with `ds_bpermute` warp sums and two barriers per column only ran with ban_dpp off. ban now runs the kernel with DPP warp sums and one barrier for all columns, with the same sums in the same order. One entry less; the kernels that run are instruction-identical.
58. **ggml-cuda, llama : qwen35moe.ffnm takes in exponce, ffnm_topk and ffnm_list.** The kernels of ffnm without shared expert rows, with the top-k in the last block and with 4 warps per block of which only the owners work only ran with these entries off. ffnm now always shares the rows of an expert between the tokens that picked it, runs the top-k first and takes the list kernels; those stay the path of a shared expert down that is not Q8_0, and `ffnm_q32` stays its own entry. The trace line is `Q35MOE_FFNM_HIT`, `ggml_q35moe_exponce_enabled()` is gone. Three entries less. The kernels of a Q8_0 shared expert down (the verified file) are instruction-identical; the list kernel of the expert gate/up, which runs for other types of the shared expert down, has the same statements, but the compiler now makes other instructions for the slot numbers, because it no longer shares a helper with the removed kernel (`q35moe-hip-ffn` checks its bits).
59. **ggml-cuda : qwen35moe.fagqa takes in fagqa_burst.** The F16 form of the one-token attention without the burst loads only ran with fagqa_burst off. fagqa now loads F16 K/V in bursts (the list entries and the mask of the next tile during the current one); the Q8_0 form is unchanged. One entry less; the kernels that run are instruction-identical.
60. **ggml-cuda : exptail alignment assert, occupancy warning name, pfattn indentation.** `q35moe_exptail_launch` asserts the 16-byte start of Q4_K/Q5_K weights that `q35moe_exptail_wanted` checks; the occupancy warning of the prefill attention names `ggml_cuda_flash_attn_ext_mma_f16_case` again. Host code and whitespace only; the gfx1103 code objects are byte-identical.
61. **server : slot reuse defers a parent task before it changes slot states, sleep drops the checkpoints and cached prompts.** With `--slot-select-reuse` the idle slots for a parent task (n > 1 completions) and its children are counted before a slot is chosen, so a deferred task changes no slot. `destroy()` clears the checkpoints of the slots and the states of the prompt cache before it clears the pools, so a sleeping server keeps no pinned checkpoint buffers.
62. **ggml-cuda : qwen35moe.pfq8 gated norm match stays inside the node array, qwen35moe.mmids falls back when its store does not fit.** `q35moe_pfq8_gnorm_try` returns before it reads past the last node of the graph. A ubatch above about 16k tokens, whose token words do not fit in the shared memory of `q35moe_mm_ids`, takes `mm_ids_helper`; the assert of the launch counts the static arrays too. Host code only.
63. **llama : host.tok_cache, a BPE tokenizer keeps the tokens of the raw text fragments between special tokens.** The vocab keeps the tokens of the raw fragments of 64 bytes or more (plain BPE session only, 64 MiB in all), so a chat request that renders the whole conversation again tokenizes only the new text (section 4). Same tokens: with `LLAMA_TOK_CACHE_CHECK=1` every hit is tokenized again and compared. Test: `test-tok-cache`.
64. **ggml-cuda : qwen35moe.pfkeep, the prefill attention keeps the Q fragments of the first two k steps of a K stage in registers.** A block that runs a whole output tile reads the Q fragments of k steps 0 and 1 of both K stages once (8 of the 162 shared memory loads of a tile); 249 VGPRs, no spill, 8 x 8 instance only. Same bits. One call at 102.4k 192.7 -> 188.2 ms (section 5). Test: `q35moe-hip-pfkeep`.
65. **ggml-cuda : qwen35moe.pfplanar, the F16 copies of Q8_0 K/V for the prefill attention keep the KV heads apart.** Head h of row r is at (h*rows + r)*512 bytes of the copy: same size, place and values, and the attention kernels are unchanged. Only the prefill kernels from `pfvalu` on in the 8 x 8 instance ask for these copies. With `pfkeep` a 1024-token ubatch at 102.4k is 55 to 62 ms shorter (section 5). Test: `q35moe-hip-pfplanar`.
66. **ggml-cuda : qwen35moe.pfslice, the prefill attention runs two output tiles per block on one half of the rows of a K/V tile, in two passes.** New file `qwen35-pfslice.cuh`: 224 VGPRs, no scratch memory, the accumulators of the first pass in pool memory. For one sequence with 64 or more blocks on a row list of 4096 or more rows; everything else runs the `pfkeep` kernel. Same bits. A 1024-token ubatch at 102.4k 3015.7 -> 2949.4 and 3016.4 -> 2954.3 ms (section 5). Test: `q35moe-hip-pfslice`.
67. **ggml-cuda : qwen35moe.pfslice, the lane swaps of the combine run in all lanes, in front of the test of the lane number.** The four `v_permlanex16_b32` of the combine run under the EXEC of the whole wave, in front of the branch on the lane number, so no cross-lane instruction of the kernel is under a narrowed EXEC. Same bits; the kernel has 5531 instead of 5525 instructions, all of the difference in the combine, and the other kernels keep their instruction text. The timing shows no difference beyond the scatter of the runs.
68. **tests : q35moe-hip-pfplanar runs the guards of the planar copies, test-hip-kernel-scratch checks the prefill attention kernels for scratch memory.** `q35moe-hip-pfplanar` has 20 guard cases (65 in all). The new ctest `test-hip-kernel-scratch` reads the built library without a GPU and fails if a prefill attention kernel of the 8 x 8 instance uses scratch memory. No library code.
69. **tests : test-hip-kernel-scratch, registered only with GGML_CUDA_FA, the test target builds the library, the section headers of a code object and the code objects of a bundle are checked ranges.** With `-DGGML_CUDA_FA=OFF` the checked kernels have no device code and would always fail. No library code.
70. **ggml-cuda, llama : qwen35moe.pfattnpost, the rotation back of the attention output, the gate copy, its sigmoid and the product of a prompt ubatch in one kernel.** In ubatches of 64 or more tokens `q35moe_pfq8_attnpost` reads the attention output and the gate once and writes the product and its Q8_1 copy, with the statements of the stock kernels in their order. Same bits. 2.05 -> 0.72 ms per attention block (section 5).
71. **ggml-cuda : qwen35moe.pfq8_nof32, the gated norm and the attention gate of a prompt ubatch do not write an F32 output that only the next product would read.** When the next dense product takes the Q8_1 copy, these two kernels do not store their F32 output and the producer runs that product in its own step; if one condition fails the F32 output is written. Same bits. 0.71 -> 0.48 ms (gated norm) and 0.72 -> 0.58 ms (gate kernel) per call.
72. **tests : fixture q35moe-hip-pffuse2 for qwen35moe.pfattnpost and qwen35moe.pfq8_nof32.** The end of an attention block and the gated norm with `ssm_out`, with and without the marks of the graph code, 16 to 1024 tokens, the memory of all nodes filled with NaN before a graph runs; it also counts the trace lines.
73. **ggml-cuda : qwen35moe.upq8, the up product of the routed experts writes the Q8_1 copy that the down product reads.** `q35moe_exptail_upq8` ends a row tile with silu(gate) * up and the statements of the quantize kernel; no SwiGLU kernel runs and the up product writes no F32 output. Same bits. Gate + up + SwiGLU + down -13.9 ms per ubatch at depth 32768 (kernel trace). Test: `q35moe-hip-upq8`.
74. **tests : test-speculative-mtp, generation steps of two sequences as the server runs them, a draft context with a dist chain on the backend.** Drafts, one target batch of both sequences, catch-up, acceptance and rollback in one hash, and decodes of the draft context with `[temp, dist]` on the backend. Needs a model with an MTP head.
75. **ggml-cuda : qwen35moe.fa4pipe, the attention of 3 and 4 tokens with Q8_0 K/V has the loads of the next K/V tile on the way during the products of the current one.** New file `q35moe-fa4pipe.cuh`, `q35moe_fa4pipe_wmma<4, 8, 14>`: 7 of the 16 accumulators of a thread in shared memory, one copy of the tile loop, for 3 and 4 tokens with Q8_0 K/V on lists of 16384 rows or more. Same bits. 4-token step at 102400 72.4 -> 68.9 ms (section 5). Test: `q35moe-hip-fa4pipe`.
76. **ggml-cuda : qwen35moe.fa4pipe, the kernel is chosen before the qwen35moe.fa4valu block and an op that it takes prints no Q35MOE_FA4VALU_HIT.** Host dispatch only; the kernel that runs is the same for every input and no instruction of a device function changes. Four kernels of `fattn.cu` stand in another order in the code object.
77. **ggml-cuda : qwen35moe.gdnpf_sync, the delta net prompt kernel in blocks of 8 warps with a barrier every 128 tokens.** `q35moe_gdnpf_sync` for n_tokens * n_seqs >= 512, with the fused multiply-adds written out with `fmaf`. Same bits in a build where the compiler makes the same fused multiply-adds in `q35moe_gdnpf` and in the stock kernel; `q35moe-hip-gdnpf` checks it (section 7). 2048-token prompt 2184.4 -> 2136.0 ms (section 5).
78. **ggml-cuda : qwen35.gdnpf_sync, the kernel of qwen35moe.gdnpf_sync for the qwen35 graph.** The delta net of Qwen3.5-4B has the same shapes. Same bits. 1586.5 -> 1508.3 us per call at 512 tokens.
79. **ggml-cuda : qwen35moe.attnpost, static_assert for what the Q8_1 copy of q35moe_lf_attnpost relies on.** `WARP_SIZE == QK8_1` and rows of a multiple of `QK8_1` values. Checked at compile time, no statement added.
80. **tests : test-hip-kernel-scratch checks the kernels of qwen35moe.upq8 for scratch memory.** `q35moe_exptail_upq8<GGML_TYPE_Q4_K>` and `<GGML_TYPE_Q5_K>` (232 and 251 vector registers), compiled into the test only with `GGML_HIP_GFX1103_FAST`, which `tests/CMakeLists.txt` takes from the property of `ggml-hip`.
81. **ggml-cuda : qwen35moe.attnpost, qwen35moe.pfattnpost, the matcher of the attention end counts the readers of the whole graph and takes only a CONT as the gate copy.** A node of the chain that is also read in another split of the scheduler keeps the stock nodes, and a CPY is not taken as the gate copy; `q35moe_attnpre_try` has the same reader tests. The qwen35moe graphs keep their path and the kernels do not change. Four new cases in `q35moe-hip-pffuse2`.
82. **ggml-cuda : qwen35moe.pfq8_nof32, the guard asks the functions that ggml_cuda_mul_mat() and ggml_cuda_mul_mat_q() decide with.** `ggml_cuda_mul_mat_get_kind()` and `ggml_cuda_mmq_get_plan()` make the decisions for the product and for the guard, and `ggml_cuda_try_fuse()` starts no fusion at a product that takes the copy of its producer. Host code only; all 8667 device functions keep their instruction text.
83. **tests : q35moe-hip-pffuse2, cases with values that qwen35moe.pfattnpost and qwen35moe.pfq8 do not take.** Gate heads of 96 values, rows that are no multiple of 512 values, Q4_K and Q6_K output weights, a gated output whose memory overlaps the gate or a later row of the attention output: the stock nodes must run.
84. **ggml-cuda : qwen35moe.upq8, Q4_K and Q5_K up weights only, the quantize step does not run for a column past the last one.** A Q6_K up product keeps the path of `qwen35moe.gluq8`, and the launch aborts on a type without a case. Every other device function keeps its instruction text.
85. **ggml-cuda : qwen35moe.actq8, the add and norm kernel writes the Q8_1 blocks of the tokens that the gate and up products of the routed experts read.** `q35moe_actq8_norm` also writes the blocks of every token, `q35moe_exptail_act` reads them for Q4_K and Q5_K experts, and the scatter quantize kernel does not run; from 64 tokens, with `qwen35moe.exptail`. Same bits. Numbers in section 5. Test: `q35moe-hip-actq8`.
86. **ggml-cuda : qwen35moe.actq8, the token of a column comes from one constant for the experts per token, a new qshare entry clears q8_empty.** `q35moe_exptail_n_used` and its log2 with a `static_assert` in place of the literal shift; `ggml_cuda_qshare::q8_empty` is cleared at reset and in a new entry. No device instruction changes.
87. **tests : test-hip-kernel-scratch checks the kernels of qwen35moe.actq8 for scratch memory.** The four instances of `q35moe_exptail_act` (191, 237, 209 and 255 vector registers).
88. **ggml-cuda, tests : comments name q35moe_exptail_n_used and the actq8 kernels of test-hip-kernel-scratch.** Comment only.

## 7. Build and switches

### Build

    cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON -DGGML_HIP=ON \
        -DGPU_TARGETS=gfx1103 -DCMAKE_HIP_ARCHITECTURES=gfx1103 -DGGML_NATIVE=ON
    cmake --build build -j

- **`GGML_HIP_GFX1103_FAST`:** not a user option. CMake sets this define when `CMAKE_HIP_ARCHITECTURES` is exactly `gfx1103` and the C++ compiler is not hipcc, and only on the sources that hold the fast paths (`mmq.cu`, `mmq-kquant-xs.cu`, `ggml-cuda.cu`, `gated_delta_net.cu`, `mmvq.cu`). The other template instances stay unchanged. libllama gets it through a property of ggml-hip. Other targets build the plain v1.1.0 kernels, plus the general changes of section 4.
- **`GGML_HIP_NO_VOPD`:** default `ON`. When a HIP target is GFX11.0/11.5 (gfx110x, gfx115x, gfx11-generic), it adds `-mllvm -amdgpu-enable-vopd=0` to the ggml-hip kernels (LLVM #220348). `-DGGML_HIP_NO_VOPD=OFF` keeps VOPD.

### Runtime switches in the Qwen3.6 benchmark build

The current gfx1103 HIP build refuses `GGML_KPERF_OFF=all` and `GGML_KPERF_OFF=hip`. Disable individual entries for comparisons.

All fast paths are entries of `ggml/include/ggml-kperf.h` in four families: `hip`, `host`, `qwen35` and `qwen35moe`.

- **Defaults:** bit-exact entries are on. The lossy entry `qwen35.q6k_mmq` is off; `GGML_QWEN35_Q6K_MMQ=1` turns it on.
- **`GGML_KPERF_OFF=all | none | <list>`:** turns entries off, for A/B runs.
  - A list item is an entry name or a family, separated by `,` or spaces. Case is ignored.
  - An entry that needs a turned-off entry is off too. For example, `qwen35moe.pfattn` off also turns off `pfvalu`, `fa8q8`, `pfqpre`, `pfkeep`, `pfslice` and `pfplanar`.
  - An unknown name aborts.
- **`GGML_KPERF_TRACE=all | <list>`:** logs a line when a path runs. The fixtures in `tests/` use it. The prefill attention logs one line per kernel of its candidate chain, so an op that the `pfslice` kernel runs has the `Q35MOE_PFKEEP_HIT` line too: `Q35MOE_PFSLICE_HIT` says that the `pfslice` kernel ran, and the `pfkeep` kernel ran for the `PFKEEP` lines without one. A replayed graph logs nothing.
- **Start-up line:** the server logs one line per model, `kperf: arch <arch>, gfx1103 yes|no, on N: ...; off: ...; lossy on: ...`. With the configuration of section 1, qwen35moe shows `on 77`, and qwen35 shows `on 37` with `GGML_QWEN35_Q6K_MMQ=1`.
- **Upstream variables that also keep paths off:** `GGML_CUDA_DISABLE_FUSION`, `GGML_CUDA_DISABLE_GRAPHS`, `GGML_CUDA_GRAPH_OPT`, `LLAMA_KV_ROWS_DISABLE` and the others listed in the header.

### Tests

- **CPU:** `test-kperf`, `test-tok-cache`, `test-kv-cache`, `test-recurrent-rollback`, `test-speculative-shortlist`, `test-grammar-integration`, `test-preset-profile` and `test-backend-staged` run in any build.
- **gfx1103 builds, no GPU:** `test-hip-kernel-scratch` reads the built `ggml-hip` library and fails if a prefill attention kernel of the 8 x 8 instance for gfx1103 (`qwen35_pfattn_f16`, `qwen35_pfslice_f16`) or a kernel of `qwen35moe.upq8` (`q35moe_exptail_upq8`) or of `qwen35moe.actq8` (`q35moe_exptail_act`) has scratch memory (registers that the compiler spilled to memory, or stack objects). It is registered when gfx1103 is among the device targets of the build and `GGML_CUDA_FA` is on; the `upq8` and `actq8` kernels are checked when the build has `GGML_HIP_GFX1103_FAST`, because only such a library has them.
- **By hand:** `test-speculative-mtp -m MODEL` needs a model with an MTP head.
- **GPU fixtures (gfx1103):** standalone sources in `tests/`, built against the libraries of a gfx1103 build and run with the library directory as argument (see the header comment of each file). `qwen35-hip-decode`, `q35moe-hip-ffn`, `q35moe-hip-qshare`, `q35moe-hip-upq8`, `q35moe-hip-actq8`, `q35moe-hip-pfmmn`, `q35moe-hip-gdnpf`, `q35moe-hip-pffuse`, `q35moe-hip-pffuse2`, `q35moe-hip-lfuse`, `q35moe-hip-memops`, `qwen35-hip-pffuse`, `qwen35-hip-fagqa4`, `q35moe-hip-fa4valu`, `q35moe-hip-fa4pipe`, `q35moe-hip-fa8q8`, `q35moe-hip-attnpre`, `qwen35-hip-pfqpre`, `q35moe-hip-pfkeep`, `q35moe-hip-pfslice` and `q35moe-hip-pfplanar` compare the fast paths with the stock ops. `test-backend-ops` has the new attention, MUL_MAT and fused-op cases.
  - `q35moe-hip-gdnpf` is also the check that the compiler fuses the multiply-adds of the three delta net prompt kernels in the same way: `q35moe_gdnpf_sync` writes them out, `q35moe_gdnpf` and the stock kernel leave them to the compiler. Run it for every release build and after a change of the toolchain: with the entries on, with both off, and with each one off alone (the other model must keep its launches). `test-backend-ops` does not reach these kernels (no case marks the node as the model graphs do).
