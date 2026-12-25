#!/bin/bash
# judge.sh NAMES.PY SOCKET THREADS LOG : one shared judge, started again if it dies. Run it in the background; stop it with: kill PID (the PID of this script). Ready when SOCKET exists.
s="$(realpath "$1")"; source "$(dirname "$(realpath "$0")")/boot.sh"; cd "$RT"; k=""; trap 'kill $k 2>/dev/null; rm -f "$2"; exit 0' TERM INT
for n in 1 2 3 4 5 6; do rm -f "$2" "$2.new"
  "$RT/py.sh" -Bu judge_server.py "$s" ws/robotwin_20261216/checkpoints/Qwen2.5-VL-3B-Instruct "$2" "$3" >>"$4" 2>&1 </dev/null & k=$!
  wait $k && e=0 || e=$?; echo "$(date +%T) judge ended with $e, start $n" >>"$4"; sleep 2; done
