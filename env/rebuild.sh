#!/usr/bin/env bash
# Bootstrap only the chosen local profiles. All simulation outputs are fresh.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
action="$1"
case "$action" in
    physics|cpu|prepare-gpu) ;;
    *) echo 'Use bash env/rebuild.sh physics|cpu|prepare-gpu [cache]' >&2; exit 2 ;;
esac
cache=$(realpath -m "${2:-runtime/transfer}")
mkdir -p "$cache"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
unset PYTHONPATH PYTHONHOME
command -v uv >/dev/null || { echo 'Install uv first. See docs/transfer.md.' >&2; exit 1; }
build_env() {
    local profile="$1" target="$cache/$1" lock="env/linux312-$1.lock"
    local digest
    digest=$(sha256sum "$lock" | cut -d' ' -f1)
    if [[ ! -e "$target" ]]; then
        uv venv --no-project --python 3.12 "$target"
        echo "$digest" > "$target/.airdive-lock"
    fi
    [[ -f "$target/.airdive-lock" && $(cat "$target/.airdive-lock") == "$digest" ]] || {
        echo "Use a fresh cache for $profile. Existing environment left unchanged." >&2
        exit 1
    }
    uv pip install --python "$target/bin/python" --require-hashes --no-deps -r "$lock"
    uv pip check --python "$target/bin/python"
}
build_env sim
sim="$cache/sim/bin/python"
"$sim" -IBS scripts/prepare_libero.py --root "$cache/lib" --download
if [[ "$action" != physics ]]; then
    "$sim" -B -m scripts.fetch_models ranker --output "$cache/weights" --download
fi
if [[ "$action" == prepare-gpu ]]; then
    echo 'Simulator and ranker files ready. Install and preflight the separate GPU worker next.'
    exit 0
fi
if [[ "$action" == cpu ]]; then
    build_env cpu
    args=(--model-python "$cache/cpu/bin/python" --weights "$cache/weights/Qwen3.5-4B")
else
    args=(--physics-only)
fi
run=$(mktemp -d "$cache/$action.XXXXXXXX")
echo "Diagnostic directory: $run"
"$sim" -B -m scripts.live_cpu --assets "$cache/lib" --output "$run/records" "${args[@]}"
if [[ "$action" == cpu ]]; then
    "$sim" -B -m scripts.public_trace "$run/records" "$run/comparison"
fi
