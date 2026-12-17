"""Generate AirDive's full single-initial-state LIBERO inventories offline."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


FAMILIES = ("libero_object", "libero_spatial", "libero_goal", "libero_10")
CHANGES = ("lan", "object", "swap", "task")


def jobs(variant):
    if variant not in ("base", "pro"):
        raise ValueError("Unknown LIBERO variant")
    for family in FAMILIES:
        for suffix in (CHANGES if variant == "pro" else ("",)):
            suite = f"{family}_{suffix}" if suffix else family
            for task in range(10):
                yield dict(suite=suite, variant=variant, task=task, episode=0, seed=2026)


def validate(rows, variant, *, size=None):
    """A historical batch can have its own order, but must cover distinct valid jobs."""
    allowed = {json.dumps(job, sort_keys=True) for job in jobs(variant)}
    actual = {json.dumps(job, sort_keys=True) for job in rows}
    expected = len(allowed) if size is None else size
    if len(actual) != expected or len(rows) != expected or not actual <= allowed:
        raise ValueError(f"Expected {expected} distinct valid {variant} jobs")


def jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant", choices=("base", "pro"))
    parser.add_argument("--episodes", type=int, nargs="+", default=[0],
                        help="One or more distinct zero-based initial state indices")
    args = parser.parse_args()
    if len(set(args.episodes)) != len(args.episodes) or not all(0 <= i < 50 for i in args.episodes):
        parser.error("Use distinct initial states in the range 0–49")
    for index in args.episodes:
        for job in jobs(args.variant):
            print(json.dumps(dict(job, episode=index), separators=(",", ":")))


if __name__ == "__main__":
    main()
