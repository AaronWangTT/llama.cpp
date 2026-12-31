# Qwen4-35B-A3B on the Radeon 780M

This fork runs Qwen4-35B-A3B (`qwen4exp`) on gfx1103. With the MTP draft loaded and forward checkpoint cuts enabled, `llama-server` processed **944.09 tokens/s at 2048 tokens** and **914.72 tokens/s at 4096 tokens** on real text. The aligned PP4096 depth sweep went from **911.39 tokens/s** with no prefix to **733.45 tokens/s** after 518144 cached tokens, a **19.52%** drop.

## Build and model

The measurements used a Radeon 780M, Linux 7.0, ROCm 10.1.0 and a Release build with HIP graphs. The specialized kernels require a single gfx1103 target. See [building with HIP](docs/build.md) for prerequisites.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON \
    -DGGML_HIP=ON -DGGML_NATIVE=ON -DGPU_TARGETS=gfx1103 -DCMAKE_HIP_ARCHITECTURES=gfx1103 \
    -DGGML_HIP_GRAPHS=ON -DGGML_HIP_NO_VMM=ON -DGGML_HIP_NO_VOPD=ON
cmake --build build --config Release --target llama-bench llama-server
```

The tests used the two-shard UD-Q4_K_XL model with the [ChainTuned v5 MTP head](https://huggingface.co/zjj1993/Qwen4-35B-A3B-MTP-ChainTuned) (Apache-2.0). The [graft example](tools/mtp-graft/README.md#example) shows how to keep the base expert weights and set the per-stream normalization required by this head. Set `MODEL` to the first shard of the resulting model. The benchmark does not draft tokens just because the file contains an MTP head.

## Server configuration

Results below use `301070c1`, a 16 GiB locked-memory limit and one active slot out of four sharing 524288 context cells. The [draft shortlist](scripts/shortlists/mtp-shortlist-rank-new.txt) has a budget of 32768 rows. Changing the ranking can affect acceptance. See [paired prefill](tools/server/README.md#paired-prompt-prefill) for the scheduling constraints.

```sh
HSA_USERPTR_FOR_PAGED_MEM=0 HSA_USE_SVM=0 GPU_PINNED_MIN_XFER_SIZE=4194304 build/bin/llama-server \
    -m "$MODEL" -ngl 999 --jinja -c 524288 --parallel 4 --kv-unified \
    -ctk q8_0 -ctv q8_0 -fa on --fit off --no-host -b 2048 -ub 2048 \
    --sched-invariant --sched-piece 1024 --ctx-exceed-fail-one --slot-select-reuse \
    --cache-ram 4096 --ctx-checkpoints 8 --checkpoint-stride 2048:256 --checkpoint-keep-system --checkpoint-system-end \
    --checkpoint-pinned-mib 1536 --checkpoint-pinned-prefill --ready-settle 30 \
    --spec-type draft-mtp --spec-draft-n-ubatch 1024 --spec-draft-n-max 3 \
    --spec-draft-sampling probabilistic --spec-draft-shortlist scripts/shortlists/mtp-shortlist-rank-new.txt \
    --spec-draft-shortlist-n 32768
```

The colon in `2048:256` matters. Complete 2048-token intervals stay intact. The last partial interval takes steps of 1024, 512 and 256 in order when they fit. Smaller remainders run without another save. A 4095-token text input uses 2048 + 1024 + 512 + 256 + 255. The last save is at 3840. A 4096-token input uses two full intervals. The explicit system and first-user boundaries can add cuts to a chat request. An endpoint checkpoint supports appending, but does not contain logits for an exact repeat.

## Single-model benchmarks

### Prefill at depth zero

A and B use the **same executable**. A sets `GGML_KPERF_OFF=qwen4.pp_layout`; B uses the defaults. The switch controls HC injection, GDN gate prefetch, draft projection input packing and the resident Q6_K expert layout. Both arms use the same checkpoint policy and the same Q4_K/Q5_K row kernels. This is not a comparison with an earlier release.

| Prompt tokens | Server calls (tokens) | A (tokens/s) | B (tokens/s) | B vs A | Time saved (ms) |
|---:|:---|---:|---:|---:|---:|
| 512 | 512 | 800.79 | 805.91 | +0.64% | +4.06 |
| 513 | 512 + 1 | 753.97 | 758.53 | +0.60% | +4.09 |
| 1024 | 1024 | 900.80 | 908.15 | +0.82% | +9.20 |
| 1279 | 1024 + 255 | 812.22 | 816.50 | +0.53% | +8.25 |
| 1280 | 1024 + 256 | 815.84 | 820.99 | +0.63% | +9.85 |
| 1536 | 1024 + 512 | 845.55 | 851.60 | +0.72% | +12.91 |
| 1793 | 1024 + 512 + 256 + 1 | 780.31 | 786.11 | +0.74% | +16.96 |
| 2047 | 1024 + 512 + 256 + 255 | 765.99 | 770.47 | +0.58% | +15.51 |
| 2048 | 2048 | 935.91 | 944.09 | +0.87% | +18.97 |
| 4096 | 2048 + 2048 | 908.90 | 914.72 | +0.64% | +28.64 |

Eight fresh server processes ran in order ABBA then BAAB. Each warmed up with 4096 prompt and 32 output tokens, then ran one conditioning pass and two measured passes. Each length uses `1000 * prompt_n / mean(prompt_ms)` over eight requests per arm. The inputs were prefixes of the same text, with `cache_prompt=false`, temperature 0.6, a fixed seed and one output token. The median gap between measured requests was 0.66 ms. The server used `-lv 4`; two separate processes traced dispatch. Input and single-token output digests matched across arms for each length.

The last incomplete interval matters. With B, 2047 tokens took **488 ms more** than 2048 tokens (four calls instead of one). These measurements include both the extra calls and the checkpoint work. They do not isolate the cost of copying a checkpoint.

GTT use peaked at 35.33 GiB. Minimum available RAM was 12.07 GiB. There were no KFD evictions. System swap activity was 537660 pages in and 417394 pages out (4 KiB pages). Peak process swap was 130.80 MiB. Excluding the pair with the largest difference in system paging after readiness, B ran at 944.51 tokens/s at 2048 tokens (+0.78% vs A).

### Generation with MTP

| Temperature | A TG128 (tokens/s) | B TG128 (tokens/s) | B accepted / proposed |
|---:|---:|---:|---:|
| 0.6 | 35.73 | 35.81 | 304 / 600 |
| 1.0 | 31.03 | 31.06 | 272 / 692 |

Each request used 4096 prompt and 128 output tokens. TG excludes the first token from prompt logits. Rates use 127 measured intervals divided by mean generation time over four requests per arm and temperature. Output digests, proposal counts, acceptance counts and verification steps matched in each pair.

### Prefill and generation at aligned depths

Depth counts cached tokens before the new text. At every depth, the same 4096-token suffix spans two complete 2048-token checkpoint intervals. The largest such prefix that fits the suffix, 256 output tokens and 128 reserved positions in 524288 cells is 518144. The grid describes server boundaries, not a trace of the physical GPU kernels.

| Cached tokens | Prompt time (ms) | PP4096 (tokens/s) | Drop vs depth zero | TG256 (tokens/s) | Accepted / proposed | Cumulative fill (tokens/s) |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 4494.21 | 911.39 | - | 36.20 | 153 / 302 | - |
| 8192 | 4789.76 | 855.16 | 6.17% | 43.46 | 171 / 249 | 866.55 |
| 16384 | 4810.51 | 851.47 | 6.58% | 36.13 | 154 / 300 | 858.32 |
| 32768 | 4838.07 | 846.62 | 7.11% | 37.46 | 160 / 283 | 853.32 |
| 65536 | 4920.05 | 832.51 | 8.66% | 33.25 | 147 / 324 | 841.88 |
| 104448 | 4976.61 | 823.05 | 9.69% | 49.80 | 187 / 204 | 837.19 |
| 131072 | 5026.37 | 814.90 | 10.59% | 37.01 | 160 / 283 | 833.61 |
| 204800 | 5151.78 | 795.07 | 12.76% | 35.41 | 157 / 293 | 824.32 |
| 262144 | 5251.89 | 779.91 | 14.43% | 35.17 | 158 / 287 | 817.69 |
| 393216 | 5422.51 | 755.37 | 17.12% | 31.91 | 151 / 310 | 804.34 |
| 518144 | 5584.59 | 733.45 | 19.52% | 34.39 | 162 / 277 | 793.28 |

**Alignment matters.** The 19.52% drop applies to the aligned prefix of 518144 tokens. Unaligned prefixes can require additional prefill calls. In separate tests with unaligned prefixes, the drop exceeded 20% relative to each run's own zero-prefix rate.

All 11 rows come from one server process and one sweep. Each row is one live request after warmup or prefix fill, with `cache_n` equal to the listed depth and `prompt_n = 4096`. The drop column uses **this sweep's** zero-prefix request (4494.21 ms, 911.39 tokens/s), not the eight-request mean in the short benchmark or the PP2048 result.

Each probe generated 256 tokens at temperature 0.6. TG measures 255 intervals after the first token and depends on draft acceptance. Cumulative fill excludes all probes and generation. Thirteen fills took 653.16 seconds of prompt time. All nine restores resumed at the requested boundaries and no fill tokens were recomputed.

Peak GTT use was 35.29 GiB. Minimum available RAM was 9.90 GiB. There were no KFD evictions. System swap activity was 745 pages in and 126 pages out (4 KiB pages). Peak process swap was 0.00 MiB.

## Two models resident

Two independent server processes shared the GPU. Qwen3.5-4B Q4_K_M used F16 K/V, 20480 context cells, two slots, a 1024-token ubatch, 12 checkpoints per slot, a 302 MiB pinned budget and `--checkpoint-stride 1024:256`. The 4B process enabled the opt-in lossy Q6_K MMQ path and used one hardware queue. Both load orders were tested. Requests alternated between models; they did not generate concurrently. The 35B prompts used text. The 4B throughput test used fixed synthetic inputs and greedy decoding without a draft or grammar.

| Model | Cache | Processed | Output | Temperature | PP (tokens/s) | TG (tokens/s) |
|---|---:|---:|---:|---:|---:|---:|
| 35B | 0 | 2048 | 1 | 0.6 | 917.16 | - |
| 35B | 0 | 4096 | 128 | 0.6 | 899.05 | 35.99 |
| 35B | 0 | 4096 | 128 | 1.0 | 900.33 | 30.99 |
| 35B | 0 | 4095 | 1 | 0.6 | 801.13 | - |
| 35B | 3840 | 255 | 1 | 0.6 | 488.69 | - |
| 4B | 0 | 513 | 1 | 0.0 | 875.43 | - |
| 4B | 0 | 1024 | 128 | 0.0 | 998.16 | 25.69 |
| 4B | 8192 | 513 | 128 | 0.0 | 793.56 | 23.86 |

Peak joint GTT use was 39.41 GiB. Minimum available RAM was 6.87 GiB. No KFD evictions were observed. This is a shallow co-residency check, not a full-depth two-model run. The 4095-token repeat reused 3840 tokens, so the repeat rate counts only 255 processed tokens.

The minimum free space under the 40 GiB GTT limit was **604 MiB**. The system swapped in 40565 pages and swapped out 40825 pages. No server process used swap. The 35B generation rates use one request per load order and temperature; the other rows use two requests per load order. PP counts only processed prompt tokens, not cache hits.

## What changes on gfx1103

- **Sparse attention.** The indexer scores pooled keys and selects attention rows per query. The HIP attention path handles row lists directly. Masked values and padding must not contribute stale values from other cache cells. On RDNA3 even the sign of a zero product can affect a WMMA sum.
- **Paired prompt processing.** With `--sched-invariant --sched-piece 1024`, the target can pair a full piece with another full piece or a tail of 256 to 1023 tokens. Short pairs require unscored attention, an exclusive aligned prefix and no recurrent replay. The scheduler never joins requests or crosses a checkpoint. Per-layer embeddings and indexer projections keep their logical piece order. Incompatible routes use separate pieces. Multi-slot pairing is experimental.
- **Gated DeltaNet and hyper-connections.** The convolution ring can prefetch Z and normalize heads for 512 to 2048 rows. A resident Q8_0 GDN projection can share its last full tile with 1 to 4 trailing columns. For four HC streams, compatible down projections reuse scale pairs and group adjacent injection blocks.
- **Routed experts.** With shared column lists and fused Q8 activations, Q6_K down projections can pre-scale weights for 64 to 2048 rows. For 256 to 2048 rows, Q4_K/Q5_K gate and up projections and Q5_K down projections can share a 64-column panel with 1 to 16 trailing columns of the same expert. The row kernels distribute quantized words across LDS banks and permute activation scales for gate and up. Eligible Q6_K down weights use separate planes in the same allocation, without changing the model file. `GGML_KPERF_OFF=qwen4.moe_rows` disables the row panels and adjacent expert tiles without disabling Q6_K down.
- **Draft and restore.** The draft projection can pack embedding and hidden rows directly without materializing their concatenation. MTP tracks pending rows by sequence. Restore checks the target and draft endpoints before accepting a saved state. Physical cache cell order can change across slots; the relevant comparison is the state at each layer and logical position.

### Operator paths by workload

The [Qwen4 graph](src/models/qwen4exp.cpp) selects paths by ubatch shape, context settings and backend capabilities. A short prompt tail can take the same path as verification. The table describes possible routes on gfx1103, not guaranteed kernel hits.

| Operator family | Prompt prefill | Single-token decode | Target verification | MTP draft and mirror |
| --- | --- | --- | --- | --- |
| QSA | Per-token when eligible; otherwise dense when all pools fit, direct prefill above the sparse floor, or masked attention | Per-token when eligible; otherwise direct decode or fallback | Per-token when eligible; otherwise direct decode for 1-4 rows per stream or the masked fallback | Scored selection for draft; store-only mirror skips attention |
| Gated DeltaNet | Prompt kernel with optional fused convolution for a single sequence | One-row builder | Few-row builder with rollback or replay | No recurrent layer in the MTP head |
| Feed-forward | Shared expert may run before routing | Fused one-row or standard FFN | Fused 2-4 token ubatch or standard FFN | Same FFN builder; store-only mirror skips it |
| Per-layer embeddings | N-gram lookup, convolution and history store | Same lookup, short convolution and new history tail | Same lookup and convolution, with history slots for rollback | No PLE lookup in the MTP head |

## Checks and limits

The GPU checks covered resident Q6_K weights and their fallback, GDN, HC, draft projection packing, and a real-model turn with checkpoint replay. The turn compared target and draft state and endpoint logits with the GDN ring enabled and suppressed. Synthetic CPU scheduler tests checked separate slot boundaries, appending, repeating and editing prompts. These checks do not imply that different checkpoint cuts or speculative and one-token decoding give identical logits.

The optimized paths were tested on gfx1103 only. The [server fast-path guide](tools/server/README.md#fast-paths-of-the-native-gfx1103-hip-build-kperf) describes the fallback conditions, opt-in lossy paths and effects on other builds. To compare a kernel with its reference, disable that entry alone. The native gfx1103 HIP build refuses to disable the entire HIP family because of an unclassified GPU fault.
