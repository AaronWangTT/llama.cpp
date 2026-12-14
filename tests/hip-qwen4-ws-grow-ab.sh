#!/usr/bin/env bash
# Runs hip-qwen4-ws-grow with the trace of qwen4.qsa_ws_alloc and with GGML_KPERF_OFF=qwen4.qsa_ws_alloc: both runs must pass (the
# per-sequence split of the product context within the reserve; with the entry on the QSA ops take the workspace behind their output,
# and in the joint case, the test override of the split, the buffer grows), and the hashes of the logits of each case (by its name,
# arm and numbers) must be the same in both runs. Exit 77 (skipped) without the model (argument 2 or LLAMA_KCMP_MODEL).

if [ $# -lt 1 ]; then
    printf "Usage: %s <hip-qwen4-ws-grow> [<model>]\n" "$0"
    exit 1
fi

exe=$1
model=${2:-${LLAMA_KCMP_MODEL:-}}

if [ -z "$model" ] || [ ! -f "$model" ]; then
    echo "SKIP: no model (argument 2 or LLAMA_KCMP_MODEL)"
    exit 77
fi

on=$(env -u GGML_KPERF_OFF GGML_KPERF_TRACE=qwen4.qsa_ws_alloc "$exe" "$model")
rc=$?
printf '%s\n' "$on"
if [ $rc -eq 77 ]; then
    exit 77
fi
if [ $rc -ne 0 ]; then
    echo "FAIL: the run with qwen4.qsa_ws_alloc on"
    exit 1
fi
if ! off=$(env -u GGML_KPERF_TRACE GGML_KPERF_OFF=qwen4.qsa_ws_alloc "$exe" "$model"); then
    printf '%s\n' "$off"
    echo "FAIL: the run with qwen4.qsa_ws_alloc off"
    exit 1
fi

on_hashes=$(printf '%s\n' "$on" | grep -E '^case (joint|split) [0-9:]+ hash ')
off_hashes=$(printf '%s\n' "$off" | grep -E '^case (joint|split) [0-9:]+ hash ')

if [ -z "$on_hashes" ] || [ "$on_hashes" != "$off_hashes" ]; then
    echo "FAIL: the hashes differ with qwen4.qsa_ws_alloc off:"
    printf '%s\n' "$off_hashes"
    exit 1
fi
echo "PASS: the same hashes with qwen4.qsa_ws_alloc on and off"
