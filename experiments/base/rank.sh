#!/bin/bash
# The simulator uses CPU Torch, while the ranker uses a separate CUDA installation.
set -euo pipefail
export PYTHONPATH="$AIRDIVE_BASE_ROOT"
export LD_LIBRARY_PATH="${AIRDIVE_MODEL_LD_LIBRARY_PATH:-}"
torch_lib=$("$AIRDIVE_MODEL_PYTHON" -B -c 'from importlib.util import find_spec
from pathlib import Path
print(Path(find_spec("torch").origin).parent / "lib")')
export LD_LIBRARY_PATH="$torch_lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
exec "$AIRDIVE_MODEL_PYTHON" -B "$@"
