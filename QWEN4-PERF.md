# Qwen4-35B-A3B on the Radeon 780M

This fork adds HIP fast paths for Qwen4-35B-A3B (`qwen4exp`) on gfx1103. The model reached **885.98 tokens/s for prompt processing** and **22.00 tokens/s for generation** in separate `llama-bench` tests without speculative decoding. The server results below use multi-token prediction (MTP) and a different workload.

## Build and model

The measurements used a Radeon 780M, Linux 7.0, ROCm 10.1.0 and a Release build with HIP graphs. The specialized kernels require a single gfx1103 target. See [building with HIP](docs/build.md) for prerequisites.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON \
    -DGGML_HIP=ON -DGGML_NATIVE=ON -DGPU_TARGETS=gfx1103 -DCMAKE_HIP_ARCHITECTURES=gfx1103 \
    -DGGML_HIP_GRAPHS=ON -DGGML_HIP_NO_VMM=ON -DGGML_HIP_NO_VOPD=ON
cmake --build build --config Release --target llama-bench llama-server
```

Both tests used the two-shard UD-Q4_K_XL model with the [ChainTuned v5 MTP head](https://huggingface.co/zjj1993/Qwen4-35B-A3B-MTP-ChainTuned) (Apache-2.0). The [graft example](tools/mtp-graft/README.md#example) shows how to keep the base expert weights and set the per-stream normalization required by this head. Set `MODEL` to the first shard of the resulting model. The benchmark does not draft tokens just because the file contains an MTP head.

## Single-model benchmarks

### Plain generation and prefill

```sh
build/bin/llama-bench -m "$MODEL" -ngl 999 -fa 1 -ctk q8_0 -ctv q8_0 \
    -b 2048 -ub 1024 -p 4096 -n 128 -r 5 -d 0
```

| Test | Median tokens/s | Range, 5 runs |
|---|---:|---:|
| PP4096 | 885.98 | 873.95-888.61 |
| TG128 | 22.00 | 21.94-22.00 |

Each test starts at depth zero. TG128 does not follow the 4096-token prompt. The locked-memory limit was 8 MiB. Random benchmark inputs can differ between processes and need not exercise the same experts as text prompts.

### Server with MTP

The test ran one active request in four slots sharing 524288 context cells. It used the default checkpoint offsets and a locked-memory limit of 16 GiB. The [draft shortlist ranking](scripts/shortlists/mtp-shortlist-rank-new.txt) is a separate file, not a model shard. It contains 114,902 token IDs in priority order. The command sets a budget of 32,768 rows. Changing the ranking can affect draft acceptance. See [paired prefill](tools/server/README.md#paired-prompt-prefill) and [draft options](tools/server/README.md) for the configuration constraints.

```sh
HSA_USE_SVM=0 GPU_PINNED_MIN_XFER_SIZE=4194304 build/bin/llama-server \
    -m "$MODEL" -ngl 999 --jinja -c 524288 --parallel 4 --kv-unified \
    -ctk q8_0 -ctv q8_0 -fa on --fit off --no-host -b 2048 -ub 2048 \
    --sched-invariant --sched-piece 1024 --ctx-exceed-fail-one --slot-select-reuse \
    --cache-ram 4096 --ctx-checkpoints 8 --checkpoint-keep-system --checkpoint-system-end \
    --checkpoint-pinned-mib 1536 --checkpoint-pinned-prefill --ready-settle 30 \
    --spec-type draft-mtp --spec-draft-n-ubatch 1024 --spec-draft-n-max 3 \
    --spec-draft-sampling probabilistic --spec-draft-shortlist scripts/shortlists/mtp-shortlist-rank-new.txt \
    --spec-draft-shortlist-n 32768
```

Each row uses the same 4096-token suffix and generates 256 tokens per request. The prefix column excludes the suffix. At temperature 0.6 the suffix was processed from scratch or appended to a cached prefix. At 1.0 the same prompt was replayed, with only four prompt tokens recomputed. The temperature columns are **not** a controlled comparison of sampling temperatures.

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
- **Paired prompt processing.** With `--sched-invariant --sched-piece 1024`, the target can process two adjacent pieces of the same request together. It cannot pair across a checkpoint or join different requests. The per-layer embedding and indexer query projections keep the logical piece width. Incompatible routes fall back to separate pieces. Multi-slot pairing is experimental.
- **Prefill kernels.** The gated delta network can normalize heads in its convolution ring for 512 to 2048 rows. The expert down projection can use wider loads for Q6_K weights with shared expert lists and 1024 to 2048 rows. Both paths check the layout and work independently of pairing.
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

The test suite covers prompt splitting, mixed owners, checkpoint replay, cross-slot restore, drafted continuation and failed restores. The cross-slot GPU test exercised 22 checks, including a 16-token continuation. In a separate comparison across two builds, 27 paired server requests matched in input and output text digests, cache counts and draft counts. This does not imply that speculative verification and one-token decoding have identical logits.

The optimized paths were tested on gfx1103 only. The [server fast-path guide](tools/server/README.md#fast-paths-of-the-native-gfx1103-hip-build-kperf) describes the fallback conditions, opt-in lossy paths and effects on other builds. To compare a kernel with its reference, disable that entry alone. The native gfx1103 HIP build refuses to disable the entire HIP family because of an unclassified GPU fault.
