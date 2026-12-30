# Qwen4-35B-A3B on the Radeon 780M

This fork adds HIP fast paths for Qwen4-35B-A3B (`qwen4exp`) on gfx1103. On real text at depth zero, `llama-server` with the multi-token prediction (MTP) draft loaded reached **938.30 tokens/s at 2048 tokens** and **907.48 tokens/s at 4096 tokens** with checkpoint cuts disabled. The largest gain was at 1280 tokens: **+14.83%**, or 208 ms less prompt time. With default checkpoints, PP4096 went from **860.34 tokens/s** at depth zero to **703.60 tokens/s** after 519168 cached tokens.

## Build and model

The measurements used a Radeon 780M, Linux 7.0, ROCm 10.1.0 and a Release build with HIP graphs. The specialized kernels require a single gfx1103 target. See [building with HIP](docs/build.md) for prerequisites.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON \
    -DGGML_HIP=ON -DGGML_NATIVE=ON -DGPU_TARGETS=gfx1103 -DCMAKE_HIP_ARCHITECTURES=gfx1103 \
    -DGGML_HIP_GRAPHS=ON -DGGML_HIP_NO_VMM=ON -DGGML_HIP_NO_VOPD=ON
cmake --build build --config Release --target llama-bench llama-server
```

The tests used the two-shard UD-Q4_K_XL model with the [ChainTuned v5 MTP head](https://huggingface.co/zjj1993/Qwen4-35B-A3B-MTP-ChainTuned) (Apache-2.0). The [graft example](tools/mtp-graft/README.md#example) shows how to keep the base expert weights and set the per-stream normalization required by this head. Set `MODEL` to the first shard of the resulting model. The benchmark does not draft tokens just because the file contains an MTP head.

## Single-model benchmarks

### Server prefill at depth zero

The table compares `3af9cd53` (A) with `731f5947` (B) on prefixes of the same text. At 1279 tokens the target still processes 1024 and 255 tokens separately. At 1280 the second piece is large enough to pair with the first. The four tested lengths from 1280 to 2047 gained 10.28% to 14.83%. Both builds could already pair two full pieces at 2048.

| Prompt tokens | A (tokens/s) | B (tokens/s) | Throughput gain | Prompt time saved (ms) |
|---:|---:|---:|---:|---:|
| 512 | 776.70 | 802.47 | +3.32% | 21.16 |
| 513 | 723.99 | 759.41 | +4.89% | 33.04 |
| 1024 | 871.08 | 898.12 | +3.10% | 35.39 |
| 1279 | 791.60 | 812.47 | +2.64% | 41.49 |
| 1280 | 794.30 | 912.09 | +14.83% | 208.10 |
| 1536 | 821.59 | 923.61 | +12.42% | 206.51 |
| 1793 | 819.67 | 913.97 | +11.50% | 225.69 |
| 2047 | 846.87 | 933.94 | +10.28% | 225.34 |
| 2048 | 908.51 | 938.30 | +3.28% | 71.57 |
| 4096 | 879.75 | 907.48 | +3.15% | 142.28 |

- **Workload.** One active slot out of four, 524288 shared context cells, Q8_0 K/V, Flash Attention, target batch and ubatch 2048, `--sched-invariant --sched-piece 1024`, MTP draft ubatch 1024 and shortlist budget 32768. For this comparison, change `--ctx-checkpoints 8` in the depth test below to `--ctx-checkpoints 0`. Remove `--checkpoint-keep-system`, `--checkpoint-system-end` and `--checkpoint-pinned-prefill`. Keep `--checkpoint-pinned-mib 1536` and add `-lv 4` to check the server batch sizes. Requests used `cache_prompt=false`, temperature 0.6, a fixed seed and one output token. The first token comes from the prompt logits, so the timed requests did not draft tokens or measure generation speed.
- **Timing.** After one uncounted server process, eight fresh processes ran in order ABBA then BAAB. Each warmed up with 4096 prompt and 32 output tokens, then ran one untimed and two timed passes over the lengths. Each pair used the same length order, reversed for alternate pairs. The median gap between timed requests was 0.80 ms. No kernel traces were enabled.
- **Calculation.** Each cell uses `1000 * prompt_n / mean(prompt_ms)` from the server, with eight timed requests per length per build (160 total). Time saved is A's mean minus B's mean. B was faster in all 40 paired comparisons of process means. Each length had matching input and single-token output digests across builds.
- **Memory.** GTT use peaked at 33.83 GiB, available RAM stayed above 13.79 GiB and there were no KFD evictions. The system swapped in 370290 pages and swapped out 375993 pages (4 KiB each). Five processes had nonzero swap usage, peaking at 152.5 MiB. Omitting the pair with the largest difference in system paging after readiness left gains of 3.05% at 2048 and 3.03% at 4096. These were not paging-free runs.

### Earlier plain generation and prefill (llama-bench)

```sh
build/bin/llama-bench -m "$MODEL" -ngl 999 -fa 1 -ctk q8_0 -ctv q8_0 \
    -b 2048 -ub 1024 -p 4096 -n 128 -r 5 -d 0
```

| Test | Median tokens/s | Range, 5 runs |
|---|---:|---:|
| PP4096 | 885.98 | 873.95-888.61 |
| TG128 | 22.00 | 21.94-22.00 |

Each test starts at depth zero. TG128 does not follow the 4096-token prompt. The locked-memory limit was 8 MiB. Random benchmark inputs can differ between processes and need not exercise the same experts as text prompts.

### Server prefill as the context grows

With default checkpoints, `731f5947` processed 4096 new tokens at **860.34 tokens/s** with an empty prefix and **703.60 tokens/s** after 519168 cached tokens. The drop was below 10% through 131072 cached tokens and reached 18.22% at the deepest point. Each depth has one observation, not an average over prompts.

| Cached tokens | Prompt time (ms) | PP4096 (tokens/s) | Drop vs depth zero | Cumulative prefix fill (tokens/s) |
|---:|---:|---:|---:|---:|
| 0 | 4760.88 | 860.34 | - | - |
| 8192 | 5035.63 | 813.40 | 5.46% | 856.18 |
| 16384 | 5062.55 | 809.08 | 5.96% | 840.91 |
| 32768 | 5095.08 | 803.91 | 6.56% | 838.08 |
| 65536 | 5156.77 | 794.30 | 7.68% | 834.99 |
| 104960 | 5221.99 | 784.38 | 8.83% | 829.11 |
| 131072 | 5271.25 | 777.04 | 9.68% | 818.14 |
| 204800 | 5400.18 | 758.49 | 11.84% | 808.30 |
| 262144 | 5503.02 | 744.32 | 13.49% | 804.16 |
| 393216 | 5669.10 | 722.51 | 16.02% | 792.00 |
| 519168 | 5821.46 | 703.60 | 18.22% | 781.35 |

**PP4096** measures the same text suffix at each depth. After warmup, one server process grew the prefix in steps of at most 65536 new tokens. Each probe generated 256 tokens at temperature 0.6. All 11 probes reported `cache_n` equal to the listed prefix and `prompt_n = 4096`, with no replay. PP is `4096000 / prompt_ms`, including the default checkpoint cuts but excluding generation.

**Why two depth-zero rates?** The same build and text took 4513.59 ms (907.48 tokens/s) without checkpoint cuts and 4760.88 ms (860.34 tokens/s) in the depth test. The first run used two 2048-token server batches. For a plain 4096-token prompt, the [default cuts](tools/server/server-slot-sched.h) at 1028 and 4 remaining tokens give batches of 2048, 1020, 1024 and 4. This changes both batch sizes and checkpoint work. The runs also differed in warmup, pacing and output length, so the 247 ms difference does not isolate the cost of saving checkpoints.

For a comparison with the same checkpoint settings, `3af9cd53` processed the same depth-zero input at 829.29 tokens/s (two requests without an intentional delay, using their mean prompt time, 256 output tokens at temperature 0.6). The 860.34 tokens/s observation is 3.74% higher. These runs were not interleaved, unlike the checkpoint-free comparison.

**Cumulative prefix fill** measures useful prefix tokens divided by the sum of prompt times for fill requests only. It excludes the probes and all generation. The 13 fills took 664.45 seconds of prompt time for 519168 useful tokens. Checkpoint restores added 4132 recomputed tokens (five times 4 and four times 1028), for 523300 processed tokens. This is an incremental fill, not a single cold request.

GTT use peaked at 35.31 GiB and available RAM fell to 10.40 GiB. The server had no swap usage and there were no KFD evictions. The system swapped in 4627 pages and swapped out 3061 pages (4 KiB each).

### Server configuration for depth tests

The test ran one active request in four slots sharing 524288 context cells. It used the default checkpoint offsets and a locked-memory limit of 16 GiB. The [draft shortlist ranking](scripts/shortlists/mtp-shortlist-rank-new.txt) is a separate file, not a model shard. It contains 114,902 token IDs in priority order. The command sets a budget of 32,768 rows. Changing the ranking can affect draft acceptance. See [paired prefill](tools/server/README.md#paired-prompt-prefill) and [draft options](tools/server/README.md) for the configuration constraints.

```sh
HSA_USERPTR_FOR_PAGED_MEM=0 HSA_USE_SVM=0 GPU_PINNED_MIN_XFER_SIZE=4194304 build/bin/llama-server \
    -m "$MODEL" -ngl 999 --jinja -c 524288 --parallel 4 --kv-unified \
    -ctk q8_0 -ctv q8_0 -fa on --fit off --no-host -b 2048 -ub 2048 \
    --sched-invariant --sched-piece 1024 --ctx-exceed-fail-one --slot-select-reuse \
    --cache-ram 4096 --ctx-checkpoints 8 --checkpoint-keep-system --checkpoint-system-end \
    --checkpoint-pinned-mib 1536 --checkpoint-pinned-prefill --ready-settle 30 \
    --spec-type draft-mtp --spec-draft-n-ubatch 1024 --spec-draft-n-max 3 \
    --spec-draft-sampling probabilistic --spec-draft-shortlist scripts/shortlists/mtp-shortlist-rank-new.txt \
    --spec-draft-shortlist-n 32768
```

### Earlier server depth and generation measurements

These earlier results include repeated requests and are not a paired comparison with `731f5947`. Each row uses the same 4096-token suffix and generates 256 tokens per request. The prefix column excludes the suffix. At temperature 0.6 the suffix was processed from scratch or appended to a cached prefix. At 1.0 the same prompt was replayed, with only four prompt tokens recomputed. The temperature columns are **not** a controlled comparison of sampling temperatures.

| Prefix tokens | New PP (t/s) | TG at 0.6 (t/s) | Accepted / proposed | Replay TG at 1.0 (t/s) | Accepted / proposed |
|---:|---:|---:|---:|---:|---:|
| 0 | 836.42 | 41.91 | 171 / 251 | 32.47 | 146 / 326 |
| 32768 | 780.42 | 28.64 | 133 / 365 | 37.90 | 163 / 275 |
| 104960 | 763.53 | 30.30 | 144 / 332 | 38.15 | 168 / 258 |
| 204800 | 740.19 | 36.55 | 166 / 267 | 26.29 | 129 / 374 |
| 519168 | 687.05 | 26.63 | 147 / 323 | 29.44 | 160 / 280 |

The table reports 256 output tokens divided by `predicted_ms / 1000`. The server's `predicted_per_second` excludes the first token, which comes from the prompt logits, and any grammar-forced tokens. With no forced tokens, multiply the table's TG by 255/256 to compare with that field.

Prefill throughput fell 17.86% from the first row to the last. Generation speed depends on the draft acceptance rate as well as context depth. These are single observations, not a measure of the depth penalty without MTP. The single-model server run peaked at about 35.2 GiB of GTT use. This is not a memory budget for multiple concurrent models or four independent 512K contexts.

## What changes on gfx1103

- **Sparse attention.** The indexer scores pooled keys and selects attention rows per query. The HIP attention path handles row lists directly. Masked values and padding must not contribute stale values from other cache cells. On RDNA3 even the sign of a zero product can affect a WMMA sum.
- **Paired prompt processing.** With `--sched-invariant --sched-piece 1024`, the target can pair a full piece with another full piece or a tail of 256 to 1023 tokens. Short pairs require unscored attention, an exclusive aligned prefix and no recurrent replay. The scheduler never joins requests or crosses a checkpoint. Per-layer embeddings and indexer projections keep their logical piece order. Incompatible routes use separate pieces. Multi-slot pairing is experimental.
- **Gated DeltaNet and hyper-connections.** The convolution ring can normalize heads for 512 to 2048 rows. A resident Q8_0 GDN projection can share its last full tile with 1 to 4 trailing columns. For four HC streams, compatible down projections reuse scale pairs and limit the inject calculation to the four active rows.
- **Routed experts.** With shared column lists and fused Q8 activations, Q6_K down projections can pre-scale weights for 64 to 2048 rows. For 256 to 2048 rows, Q4_K/Q5_K gate and up projections and Q5_K down projections can share a 64-column panel with 1 to 16 trailing columns of the same expert. `GGML_KPERF_OFF=qwen4.moe_rows` disables the row panels and adjacent expert tiles without disabling Q6_K down.
- **Draft and restore.** MTP tracks pending rows by sequence. Restore checks the target and draft endpoints before accepting a saved state. Physical cache cell order can change across slots; the relevant comparison is the state at each layer and logical position.

### Operator paths by workload

The [Qwen4 graph](src/models/qwen4exp.cpp) selects paths by ubatch shape, context settings and backend capabilities. A short prompt tail can take the same path as verification. The table describes possible routes on gfx1103, not guaranteed kernel hits.

| Operator family | Prompt prefill | Single-token decode | Target verification | MTP draft and mirror |
| --- | --- | --- | --- | --- |
| QSA | Per-token when eligible; otherwise dense when all pools fit, direct prefill above the sparse floor, or masked attention | Per-token when eligible; otherwise direct decode or fallback | Per-token when eligible; otherwise direct decode for 1-4 rows per stream or the masked fallback | Scored selection for draft; store-only mirror skips attention |
| Gated DeltaNet | Prompt kernel with optional fused convolution for a single sequence | One-row builder | Few-row builder with rollback or replay | No recurrent layer in the MTP head |
| Feed-forward | Shared expert may run before routing | Fused one-row or standard FFN | Fused 2-4 token ubatch or standard FFN | Same FFN builder; store-only mirror skips it |
| Per-layer embeddings | N-gram lookup, convolution and history store | Same lookup, short convolution and new history tail | Same lookup and convolution, with history slots for rollback | No PLE lookup in the MTP head |

## Checks and limits

The `731f5947` GPU tests produced 116 matching real-model state comparisons, including 36 checkpoint replays. They covered short pairs, Q6_K down at both target widths, and prompts with two or four slots. The row-panel on/off comparison used synthetic expert graphs with the Qwen3.5 residual normalization kernel as the activation producer. It did not isolate row panels on real Qwen4 HC activations.

The test suite covers prompt splitting, mixed owners, checkpoint replay, cross-slot restore, drafted continuation and failed restores. The cross-slot GPU test exercised 22 checks, including a 16-token continuation. In a separate comparison across two builds, 27 paired server requests matched in input and output text digests, cache counts and draft counts. This does not imply that speculative verification and one-token decoding have identical logits.

The optimized paths were tested on gfx1103 only. The [server fast-path guide](tools/server/README.md#fast-paths-of-the-native-gfx1103-hip-build-kperf) describes the fallback conditions, opt-in lossy paths and effects on other builds. To compare a kernel with its reference, disable that entry alone. The native gfx1103 HIP build refuses to disable the entire HIP family because of an unclassified GPU fault.
