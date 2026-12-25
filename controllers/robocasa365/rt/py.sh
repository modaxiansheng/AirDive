#!/bin/bash
# The Python of this folder: shipped loader and libraries, packages of ../env. Also used for child processes (sys.executable). Needs boot.sh in the environment.
py=("$RT/lib/ld-linux-x86-64.so.2" --library-path "$RT_LIBS" "$CASA/env/bin/python")
if [[ -n "${JUDGE_SOCK:-}" && "${2:-}" == */names.py ]]; then "${py[@]}" -SBu "$RT/judge_client.py" "$2"; e=$?; [[ $e == 9 ]] || exit $e; fi   # -Bu names.py WEIGHTS
exec "${py[@]}" "$@"
