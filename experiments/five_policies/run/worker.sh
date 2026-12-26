#!/bin/bash
# worker.sh TMP CARD ARGS... : episode.py in the environment of the simulator. The process keeps its number (exec), so the launcher knows it.
R="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"; t=$1; c=$2; shift 2; mkdir -p "$t"; source "$R/env/env.sh" "$t" "$c"
export PYTHONPATH="$R/run:$PYTHONPATH:$R/policy"; cd "$t"; exec "$PY" -W ignore -u "$R/run/episode.py" --card "$c" "$@"
