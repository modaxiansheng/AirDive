"""Run RoboDojo with AirDive motion timing and a local Qwen3.5-4B visual worker."""
import argparse
from contextlib import contextmanager
import os
from pathlib import Path
import shlex
import shutil
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from scripts import motion_eval


ROOT = Path(__file__).resolve().parents[1]


@contextmanager
def model_launcher(python, weights):
    """Adapt only the command issued by FrozenQwen. Keep virtualenv symlinks."""
    binary = shutil.which(os.path.expanduser(python))
    if not binary:
        raise ValueError("Provide an executable Python interpreter with --model-python")
    interpreter = shlex.quote(str(Path(binary).absolute()))
    checkpoint = Path(weights).resolve()
    if not checkpoint.is_dir():
        raise ValueError("Provide a local checkpoint directory with --weights")
    with TemporaryDirectory(prefix="airdive-dojo-") as directory:
        shim = Path(directory) / "worker"
        shim.write_text(f"""#!/bin/sh
set -eu
if [ "$#" -ne 4 ] || [ "$1" != "-u" ] || [ "$2" != "-m" ] ||
   [ "$3" != "airdive.qwen" ] || [ "$4" != {shlex.quote(str(checkpoint))} ]; then
    echo 'Unexpected visual worker arguments' >&2
    exit 2
fi
export PYTHONPATH={shlex.quote(str(ROOT))}
exec {interpreter} -B -u -m scripts.dojo_vlm "$4"
""")
        shim.chmod(0o700)
        yield str(shim)


class Parser(argparse.ArgumentParser):
    """Keep the evaluator's options and update the two worker descriptions."""
    def __init__(self, **options):
        options["description"] = __doc__
        super().__init__(**options)

    def add_argument(self, *names, **options):
        if "--weights" in names:
            options["help"] = "Local Qwen3.5-4B checkpoint directory"
        elif "--model-python" in names:
            options["help"] = "Worker Python interpreter (default current Python)"
        return super().add_argument(*names, **options)


def main(argv=None):
    run = motion_eval.run
    frozen = run.FrozenQwen

    def planner(weights, python, size):
        # FrozenQwen waits for the readiness message before returning. The
        # launched process no longer needs the temporary file at that point.
        with model_launcher(python, weights) as launcher:
            return frozen(weights, launcher, size)

    args = sys.argv[1:] if argv is None else argv
    with patch.object(sys, "argv", [sys.argv[0], *args]), patch.multiple(
            run, rollout=motion_eval.rollout, FrozenQwen=planner,
            argparse=SimpleNamespace(ArgumentParser=Parser)):
        return run.main()


if __name__ == "__main__":
    main()
