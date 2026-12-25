#!/bin/bash
# episode.sh PACKAGE TASK SEED OUT [--split target] [--public] [--profile]
# One start, one attempt, one receipt (OUT/receipt.json). PACKAGE is a sealed package folder directly inside rt/ws/AirDive_20261217.
# Exit 0: receipt written, win or loss. 3: refused before the start was opened. Other: host failure, look at OUT/log.
[[ $# -ge 4 ]] || { sed -n 2,4p "$0"; exit 3; }
pkg="$(realpath -e "$1")" || exit 3; mkdir -p "$4" || exit 3; out="$(realpath -e "$4")"
source "$(dirname "$(realpath "${BASH_SOURCE[0]}")")/boot.sh"
[[ ! -e "$out/start.json" ]] || { echo "already opened: $out"; exit 3; }
t="$(mktemp -d "${LANE_TMP:-/tmp}/casa-ep.XXXXXX")"; trap 'rm -rf "$t"' EXIT
mkdir -p "$t"/{home,cache,tmp}; export HOME="$t/home" TMPDIR="$t/tmp" XDG_CACHE_HOME="$t/cache" MPLCONFIGDIR="$t/cache/mpl" TORCH_HOME="$t/cache/torch" HF_HOME="$t/cache/hf"
export NUMBA_CACHE_DIR="${NUMBA_CACHE:-$RT/numba}"; cd "$pkg"
"$RT/py.sh" -Bu "$RT/run.py" "$pkg" "$2" "$3" "$out" "${@:5}" >>"$out/log" 2>&1 </dev/null
