#!/bin/bash
set -euo pipefail
umask 077
cd "$(dirname "$0")"
export TMPDIR="$PWD"
gcc -O3 -std=c11 -fPIC -fno-fast-math -ffp-contract=off -Wall -Wextra -Werror -shared -o _sight_cpu.so sight_cpu.c -lm
