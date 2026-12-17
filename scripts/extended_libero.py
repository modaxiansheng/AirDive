"""Run AirDive's frozen transfer policy on the base LIBERO-90 benchmark.

The 520-step cap is an AirDive evaluation setting. The v3 evaluator retains
its 1 mm observed end-effector threshold and optional 20 Hz pacing.
"""
import argparse
from contextlib import contextmanager
from functools import lru_cache
from hashlib import sha256
from importlib import import_module
import json
from pathlib import Path

from airdive.adapters import libero
from airdive_transfer import evaluate as transfer
from airdive_v3 import evaluate


SUITE = "libero_90"
COUNT = 90
STEP_CAP = 520


def fingerprint():
    return sha256(bytes.fromhex(transfer.fingerprint()) +
                  b"scripts/extended_libero.py\0" + Path(__file__).read_bytes()).hexdigest()


def _base_suite(suite, variant):
    if (suite, variant) != (SUITE, "base"):
        raise ValueError("This launcher accepts only base libero_90 jobs")
    return suite


def _benchmark(variant, name):
    _base_suite(name, variant)
    benchmark = import_module("libero.libero.benchmark").get_benchmark(name)()
    if benchmark.get_num_tasks() != COUNT:
        raise RuntimeError(f"Expected {COUNT} tasks in {name}")
    return benchmark, import_module("libero.libero.envs").OffScreenRenderEnv


@contextmanager
def extended_libero():
    """Scope the extra suite and its lazy benchmark cache to one evaluation."""
    previous = libero.HORIZONS, libero._base_suite, libero._benchmark
    with transfer.transfer_skills():
        try:
            libero.HORIZONS = {SUITE: STEP_CAP}
            libero._base_suite = _base_suite
            libero._benchmark = lru_cache(maxsize=1)(_benchmark)
            evaluate.fingerprint = fingerprint
            yield
        finally:
            libero.HORIZONS, libero._base_suite, libero._benchmark = previous


def main():
    # Reject a bad roster before the shared evaluator starts its model process.
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--jobs", type=Path)
    args, _ = parser.parse_known_args()
    if args.jobs:
        for line in args.jobs.read_text().splitlines():
            if not line.strip():
                continue
            job = json.loads(line)
            _base_suite(job.get("suite"), job.get("variant"))
            if type(job.get("task")) is not int or not 0 <= job["task"] < COUNT:
                parser.error("LIBERO-90 task index must be an integer from 0 to 89")
    with extended_libero():
        evaluate.main()


if __name__ == "__main__":
    main()
