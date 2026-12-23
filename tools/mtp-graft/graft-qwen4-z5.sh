#!/usr/bin/env bash
# Reproduce the two-shard UD-Q4_K_XL model with the ChainTuned v5 MTP head.
set -euo pipefail

usage() {
    printf 'Usage: %s dry|write BASE_SHARD_1 DONOR_Q8_0 STOCK_Q8_0 OUTPUT_DIR\n' "$0" >&2
    exit 2
}

[[ $# == 5 ]] || usage
mode=$1
base=$2
donor=$3
stock=$4
out_dir=$5
[[ $mode == dry || $mode == write ]] || usage
[[ $base == *-00001-of-00002.gguf && -n $out_dir ]] || usage

base_2=${base%-00001-of-00002.gguf}-00002-of-00002.gguf
prefix=$out_dir/Qwen4-35B-A3B-UD-Q4_K_XL-z5mtp
out=${prefix}-00001-of-00002.gguf
out_2=${prefix}-00002-of-00002.gguf
tool=${LLAMA_MTP_GRAFT:-llama-mtp-graft}
for input in "$base" "$base_2" "$donor" "$stock"; do
    if [[ ! -f $input || ! -r $input ]]; then
        printf 'Missing or unreadable input: %s\n' "$input" >&2
        exit 1
    fi
done

for file in "$out" "$out.partial"; do
    if [[ -e $file || -L $file ]]; then
        printf 'Refusing to overwrite %s\n' "$file" >&2
        exit 1
    fi
done

if [[ ( -e $out_2 || -L $out_2 ) && ! $out_2 -ef $base_2 ]]; then
    printf 'Conflicting second shard: %s\n' "$out_2" >&2
    exit 1
fi

# Keep the base quantization of the frozen experts, verified against the stock head.
args=(--base "$base" --donor "$donor" --stock "$stock" --out "$out"
      --keep-base '\.ffn_(gate|up|down)_exps\.weight$' --nextn-hnorm-per-stream true)

if command -v sha256sum >/dev/null; then
    checksum=(sha256sum)
elif command -v shasum >/dev/null; then
    checksum=(shasum -a 256)
else
    printf 'Install sha256sum or shasum to verify the output.\n' >&2
    exit 1
fi

verify() {
    local actual
    actual=$("${checksum[@]}" < "$1")
    if [[ ${actual%% *} != "$2" ]]; then
        printf 'Unexpected SHA256 for %s: %s\n' "$1" "${actual%% *}" >&2
        exit 1
    fi
}

# Check the reference inputs before writing a new first shard. The second shard is only linked.
verify "$base"   c70ce391c1a6bb464837e52c5c5648292cb48b7ab38fb01b2238ed0676b97cb8
verify "$base_2" 419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4
verify "$donor"  90ccdb72f973c44612f52883baca38b4fe1447cbaaed384e7539ae4a5f6c6e23
verify "$stock"  397b01d27efe1fc0f3f53bafb33f9d4f065cb1c22d7e4b5d042823e03b571f89
if [[ $mode == dry ]]; then
    exec "$tool" --dry-run "${args[@]}"
fi

mkdir -p -- "$out_dir"
"$tool" "${args[@]}"
if [[ ! $out_2 -ef $base_2 ]]; then
    printf 'The second shard does not point to the base PLE shard.\n' >&2
    exit 1
fi
verify "$out"   ac5b3be778aa925465162cd8f5f6396143287439bd5a2c3deb20ae6c0558db1b
printf 'Verified: %s\n' "$out" "$out_2"
