#!/usr/bin/env bash
# Recompute the paper's empirical tables on CPU, without installing packages.
set -euo pipefail
root="$(CDPATH='' cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
exec "${PYTHON:-python3}" -IBS "$root/scripts/reproduce_paper.py" "$@"
