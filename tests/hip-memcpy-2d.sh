#!/usr/bin/env bash
# Runs a device copy fixture (hip-memcpy-2d, hip-memcpy-1d) with the directory and the SHA-256 of the libggml-hip.so it must load (the
# fixture checks both before its first graph). Here the digest is the one of the build's own target file: build-tree consistency, not
# a locked release digest.
#   hip-memcpy-2d.sh FIXTURE LIBGGML_HIP
set -eu
lib=$(readlink -f "$2")
sha=$(sha256sum < "$lib" | cut -c1-64)
exec "$1" "$(dirname "$lib")" "$sha"
