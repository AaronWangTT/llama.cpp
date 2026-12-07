#!/usr/bin/env bash
# Runs q35moe-hip-memops with the entries on and with GGML_KPERF_OFF=qwen35moe.gdn_replay (the snapshot form):
# the hashes of all scenarios must be the same. Exit 77 (skipped) without the model or the corpus.

if [ $# -lt 2 ]; then
    printf "Usage: %s <q35moe-hip-memops> <libdir> [<model> <corpus>]\n" "$0"
    exit 1
fi

exe=$1
libdir=$2
model=${3:-}
corpus=${4:-}

if [ -z "$model" ] || [ -z "$corpus" ] || [ ! -f "$model" ] || [ ! -f "$corpus" ]; then
    echo "SKIP: no model or corpus (LLAMA_CTEST_HIP_QWEN35MOE_MODEL, LLAMA_CTEST_HIP_CORPUS)"
    exit 77
fi

if ! on=$(env -u GGML_KPERF_OFF "$exe" "$libdir" "$model" "$corpus"); then
    echo "FAIL: the run with the entries on"
    exit 1
fi
if ! off=$(env GGML_KPERF_OFF=qwen35moe.gdn_replay "$exe" "$libdir" "$model" "$corpus"); then
    echo "FAIL: the run with qwen35moe.gdn_replay off"
    exit 1
fi

on_hashes=$(printf '%s\n' "$on" | grep -E '^(scen |hash_all )')
off_hashes=$(printf '%s\n' "$off" | grep -E '^(scen |hash_all )')
printf '%s\n' "$on_hashes"

if [ -z "$on_hashes" ] || [ "$on_hashes" != "$off_hashes" ]; then
    echo "FAIL: the hashes differ with qwen35moe.gdn_replay off:"
    printf '%s\n' "$off_hashes"
    exit 1
fi
echo "PASS: the same hashes with qwen35moe.gdn_replay on and off"
