#!/bin/bash
# serve.sh NAME CARD SOCKET : start one policy server detached and return when it answers (0) or has failed (1). run/launch.py calls it.
# NAME: pi05 | oft-r | oft-s | xvla | smolvla. With SOCKET = .../T.sock the pids are in $FIVE_HOME/pids/server-T.pid and the log in $FIVE_HOME/logs/server-T.log. End it: touch SOCKET.stop
# The card may show at most CARD_MIB (default 500) MiB and no foreign compute process. A foreign process that shows up later ends the server.
set -euo pipefail; name=$1; card=$2; mkdir -p "$(dirname "$3")"; sock="$(cd "$(dirname "$3")" && pwd -P)/$(basename "$3")"; D="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"; H="${FIVE_HOME:?set FIVE_HOME, see install.md}"; tag="$(basename "$sock" .sock)"; log="$H/logs/server-$tag.log"; pid="$H/pids/server-$tag.pid"
foreign(){ for p in $(nvidia-smi -i "$card" --query-compute-apps=pid --format=csv,noheader,nounits); do grep -qswr -- "$p" "$H/pids" || echo "$p"; done; }
if [[ ${4:-} == inner ]]; then
  export L="$(mktemp -d "$H/tmp_policy/$name.XXXXXX")"; P=
  trap '[[ -n $P ]] && kill "$P" 2>/dev/null; rm -rf "$L"; rm -f "$pid" "$sock" "$sock.key" "$sock.stop"; echo "$(date -Is) END"' EXIT; trap 'exit 143' TERM INT
  set +u; source "$D/env_policy.sh" "$name" "$card"; case $name in pi05|oft-r) srv=server_rlinf.py;; oft-s) srv=server_oft.py;; *) srv=server_lerobot.py;; esac
  cd "$D"; "$PY" -u "$srv" --name "$name" --sock "$sock" & P=$!; echo "$$ $P" >"$pid"
  # OWNER (a pid, set by run/launch.py): if the owner is gone, the server ends after 5 minutes.
  gone=0; while kill -0 "$P" 2>/dev/null; do sleep 2; [[ -e $sock.stop ]] && { echo stopped; exit 0; }
    if [[ -n ${OWNER:-} && ! -d /proc/$OWNER ]] && (( ++gone > 150 )); then echo "$(date -Is) the owner is gone"; exit 0; fi
    f=$(foreign || true); if [[ -n $f ]]; then echo "$(date -Is) foreign process $f on card $card: the server ends"; exit 9; fi; done
  wait "$P"; exit $?
fi
[[ -e $pid ]] && kill -0 $(cut -d' ' -f1 "$pid") 2>/dev/null && { echo "already running: $(cat "$pid")"; exit 1; }
mem=$(nvidia-smi -i "$card" --query-gpu=memory.used --format=csv,noheader,nounits)
[[ -n $(foreign) || $mem -gt ${CARD_MIB:-500} ]] && { echo "card $card is not free: $mem MiB, foreign: $(foreign)"; exit 1; }
mkdir -p "$H/pids" "$H/logs" "$H/tmp_policy"; rm -f "$sock.stop"; : >"$log"
setsid nohup bash "$D/serve.sh" "$name" "$card" "$sock" inner >>"$log" 2>&1 </dev/null &
for ((i=0;i<450;i++)); do sleep 2; grep -m1 ^READY "$log" && exit 0; grep -q ' END$' "$log" && { tail -20 "$log"; exit 1; }; done; echo 'not ready after 15 minutes'; touch "$sock.stop"; exit 1
