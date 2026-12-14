#!/usr/bin/env bash
# The device premise of the gfx1103 fixtures on the host (no device): each fixture runs against hip-fixture-premise-backend (one GPU
# device without device code, loaded by GGML_BACKEND_PATH) with GGML_DISABLE_CUDA=1, so the HIP backend is not registered and no run
# opens the GPU. The backend's ggml_backend_device_arch answers as HIP_FIXTURE_PREMISE says; every hook ends the process with exit 70.
# The backend set is pinned BEFORE any run, so the premise backend's device is the only GPU device a fixture can see:
#   - the ggml libraries a fixture loads (the dynamic loader's --list, which runs no program) must be exactly libggml, libggml-base,
#     libggml-cpu and libggml-hip: the registry of libggml registers only the backends it is linked with, HIP is off by GGML_DISABLE_CUDA
#     (GGML_DISABLE_VULKAN=1 is set too) and the CPU backend has no GPU device;
#   - the backend directory of a run (argv[1], searched for libggml-<backend> libraries) is a new directory that holds only a copy of the
#     premise backend, and GGML_BACKEND_PATH names that copy.
# The setup (every fixture, the backend, the pin) is checked before the first run, so a missing file never hides a FAIL.
#   wrong arch, wave 64, a longer arch name, a failed query, no query proc: exactly one "INVALID: device premise: ..." line, the
#   fixture's INVALID exit code, no DEVICE line, no part, no hook;
#   gfx1103 with wave 32 (control): exactly one DEVICE line, then a hook is called (exit 70): the premise lets the parts run.
# Lines "PASS <fixture> <arm>" / "FAIL <fixture> <arm>: <why>"; the last line "hip-fixture-premise: N checks, F failed".
# Exit 0 = all PASS, 1 = a FAIL, 2 = setup missing or not pinned (nothing ran).
#   hip-fixture-premise.sh FIXTURE_DIR PREMISE_BACKEND_LIB
set -u
dir=${1-}
lib=${2-}
if [[ ! -d $dir || ! -f $lib ]]; then
    echo "INVALID: usage: hip-fixture-premise.sh FIXTURE_DIR PREMISE_BACKEND_LIB"
    exit 2
fi
lib=$(cd "$(dirname "$lib")" && pwd)/$(basename "$lib")

# fixture and its INVALID exit code
fixtures=("hip-wmma-facts 3" "hip-qsa-tok-f 3" "hip-qsa-tok-fy 3" "hip-qsa-tok-body 2" "hip-qsa-tok-d0 2")
named="libggml libggml-base libggml-cpu libggml-hip"

# the ggml libraries that FILE loads, sorted (no program runs: the dynamic loader lists them); "?" when they cannot be listed
ggml_libs() {
    local out
    out=$("$ldso" --list "$1" 2>&1) || { echo "?"; return; }
    if grep -q 'not found' <<< "$out"; then echo "?"; return; fi
    awk '{print $1}' <<< "$out" | sed -n 's/^\(libggml[-a-z0-9]*\)\.so.*$/\1/p' | sort -u | tr '\n' ' ' | sed 's/ $//'
}

# setup before any run
for f in "${fixtures[@]}"; do
    if [[ ! -x $dir/${f% *} ]]; then
        echo "INVALID: no fixture $dir/${f% *} (nothing ran)"
        exit 2
    fi
done
ldso=$(readelf -l "$dir/${fixtures[0]% *}" 2>/dev/null | sed -n 's/.*Requesting program interpreter: \(.*\)]$/\1/p')
if [[ ! -x $ldso ]]; then
    echo "INVALID: no dynamic loader for $dir/${fixtures[0]% *} (nothing ran)"
    exit 2
fi
for f in "${fixtures[@]}"; do
    exe=$dir/${f% *}
    got=$(ggml_libs "$exe")
    if [[ $got != "$named" ]]; then
        echo "INVALID: $exe loads the ggml libraries '$got', not exactly '$named' (nothing ran)"
        exit 2
    fi
done
got=$(ggml_libs "$lib")
if [[ $got != "libggml-base" ]]; then
    echo "INVALID: $lib loads the ggml libraries '$got', not exactly 'libggml-base' (nothing ran)"
    exit 2
fi
bdir=$(mktemp -d) || { echo "INVALID: no backend directory (nothing ran)"; exit 2; }
trap 'rm -rf "$bdir"' EXIT
cp "$lib" "$bdir/" || { echo "INVALID: cannot copy $lib (nothing ran)"; exit 2; }
blib=$bdir/$(basename "$lib")
device_line="DEVICE gfx1103 wave 32 (hipGetDeviceProperties of the backend's device)"
hook_line="premise-backend: a hook was called"
arms=(
    "wrong-arch|gfx1100:32|INVALID: device premise: the device is gfx1100 with wave size 32, not gfx1103 with wave size 32"
    "wave64|gfx1103:64|INVALID: device premise: the device is gfx1103 with wave size 64, not gfx1103 with wave size 32"
    "longer-arch|gfx11030:32|INVALID: device premise: the device is gfx11030 with wave size 32, not gfx1103 with wave size 32"
    "query-fails|fail|INVALID: device premise: the property query failed: the premise backend gives no answer"
    "no-proc|none|INVALID: device premise: the property query failed: the backend has no ggml_backend_device_arch"
    "control|gfx1103:32|"
)

n=0
bad=0
for f in "${fixtures[@]}"; do
    exe=$dir/${f% *}
    inv=${f#* }
    for a in "${arms[@]}"; do
        IFS='|' read -r arm want line <<< "$a"
        out=$(env -i PATH="$PATH" GGML_DISABLE_CUDA=1 GGML_DISABLE_VULKAN=1 GGML_BACKEND_PATH="$blib" HIP_FIXTURE_PREMISE="$want" timeout 120 "$exe" "$bdir" 2>/dev/null)
        rc=$?
        count() { grep -cxF -- "$1" <<< "$out"; }
        why=()
        [[ $(count "device premise test device (no device code)") == 1 ]] || why+=("the premise backend's device was not taken")
        if [[ $arm == control ]]; then
            [[ $rc == 70 ]] || why+=("rc $rc, want 70")
            [[ $(count "$device_line") == 1 ]] || why+=("not exactly one DEVICE line")
            [[ $(count "$hook_line") == 1 ]] || why+=("no hook was called")
            [[ $(grep -c '^INVALID: device premise' <<< "$out") == 0 ]] || why+=("a premise INVALID line")
        else
            [[ $rc == "$inv" ]] || why+=("rc $rc, want $inv")
            [[ $(count "$line") == 1 ]] || why+=("not exactly one line: $line")
            [[ $(grep -c '^INVALID: device premise' <<< "$out") == 1 ]] || why+=("not exactly one premise line")
            [[ $(grep -c '^DEVICE ' <<< "$out") == 0 ]] || why+=("a DEVICE line")
            [[ $(grep -c '^part ' <<< "$out") == 0 ]] || why+=("a part ran")
            [[ $(count "$hook_line") == 0 ]] || why+=("a hook was called")
        fi
        n=$((n + 1))
        if (( ${#why[@]} == 0 )); then
            echo "PASS ${f% *} $arm"
        else
            bad=$((bad + 1))
            echo "FAIL ${f% *} $arm: $(IFS=';'; echo "${why[*]}")"
        fi
    done
done
echo "hip-fixture-premise: $n checks, $bad failed"
(( bad == 0 )) || exit 1
exit 0
