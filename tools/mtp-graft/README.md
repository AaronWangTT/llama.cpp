# llama-mtp-graft

Puts the MTP layer of another GGUF file (for example a fine-tuned MTP head) into a model file. The model then runs the new head as
its built-in MTP layer (`--spec-type draft-mtp` without `--spec-draft-model`), so only one MTP layer is in memory.

- The MTP tensors are `blk.<il>.*` of the last `<arch>.nextn_predict_layers` blocks, and `nextn.*`. Only these change.
- Every other tensor, every metadata key (also `split.*`) and the tensor order stay as in the base file.
- For a split model give the first shard. All MTP tensors must be in the first shard of each input. The tool does not check later shards for MTP tensors.
  Use regular files for the base shards. Hard-linking a relative symlink into a different directory can leave a broken link.
  Only the first shard is written, the other shards are linked next to the output (`--link hard|sym`,
  default: a hard link on the same filesystem, else a symbolic link). The links are checked before anything is written and made before
  the new first shard is renamed into place; an existing file of that name must be the shard of the base.
  On Windows "the same filesystem" is the same drive or share, and a symbolic link needs Developer Mode or administrator rights.
  Name the output like the base shard (`PREFIX-00001-of-0000N.gguf`): the loader finds the other shards by that name.
- `--nextn-hnorm-per-stream true|false` (required) writes `<arch>.nextn_hnorm_per_stream` (qwen4exp), whatever the base or the donor say. Heads trained with one RMS norm per
  hyper-connection stream need `true`. The MTP context reads the key; `--spec-mtp-hnorm` on the command line wins over it.

## Keep tensors of the base

`--keep-base REGEX` keeps the matching MTP tensors of the base, for example frozen experts in the quantization of the base.
The tool keeps a tensor only when it can show that the donor did not change it:

- with `--stock FILE` (the file the donor was tuned from): the donor tensor and the stock tensor must dequantize to the same floats, bit for bit,
  and the base tensor must be the same weights as the stock tensor: an F32 base tensor equal to it, a quantized one within a relative RMS
  bound of its type (for example 0.08 for Q5_K, 0.04 for Q6_K, 0.02 for Q8_0). `--stock` must not be the donor file, and the donor must differ
  from it in at least one MTP tensor it gives;
- without `--stock`: the donor tensor and the base tensor must dequantize to the same floats, bit for bit.

Otherwise the tool stops. The table gives, for each MTP tensor, the source, type, size and the reason.

## Example

```bash
llama-mtp-graft \
    --base  Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
    --donor mtp-Qwen4-35B-A3B-chaintuned-v5-Q8_0.gguf \
    --stock mtp-Qwen4-35B-A3B-Q8_0.gguf \
    --keep-base '\.ffn_(gate|up|down)_exps\.weight$' \
    --nextn-hnorm-per-stream true \
    --out grafted/Qwen4-35B-A3B-UD-Q4_K_XL-grafted-00001-of-00002.gguf
```

`--dry-run` checks the files and prints the table without writing.

## Reproduce the Qwen4-35B-A3B z5 graft

The [Bash wrapper](graft-qwen4-z5.sh) uses the policy above with the [ChainTuned v5 Q8_0 head](https://huggingface.co/zjj1993/Qwen4-35B-A3B-MTP-ChainTuned).
Use both Unsloth UD-Q4_K_XL shards and the stock `MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf` from the same Qwen4-35B-A3B GGUF release. Download the donor separately from the link above. The script pins the input revisions by SHA-256.
From the repository root, set `models` to the directory containing the two shards, the donor file and the `MTP` subdirectory:

```bash
cmake --build build --target llama-mtp-graft
export LLAMA_MTP_GRAFT="$PWD/build/bin/llama-mtp-graft"
inputs=("$models/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"
        "$models/mtp-Qwen4-35B-A3B-chaintuned-v5-Q8_0.gguf"
        "$models/MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf")
tools/mtp-graft/graft-qwen4-z5.sh dry   "${inputs[@]}" "$models/grafted-z5"
tools/mtp-graft/graft-qwen4-z5.sh write "${inputs[@]}" "$models/grafted-z5"
```

Both modes read all four input files to check their SHA-256 with `sha256sum` or `shasum`. `dry` then runs the graft checks without writing. `write` verifies the new first shard against its reference SHA-256 and checks that the second shard links to the verified PLE input. A failed verification returns a nonzero status and leaves any output for inspection. For other model revisions use the generic tool above.

For the [server example](../../QWEN4-PERF.md#server-with-mtp), use `grafted-z5/Qwen4-35B-A3B-UD-Q4_K_XL-z5mtp-00001-of-00002.gguf` as `MODEL`. The [shortlist ranking](../../scripts/shortlists/mtp-shortlist-rank-new.txt) is used at inference time, not by the graft tool.
