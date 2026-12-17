"""Generate AirDive jobs from the local official RoboDojo inventory, offline."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

import yaml


def jobs(root, seed, full=False, tasks=(), dimension=None):
    if seed < 0:
        raise ValueError("Seed must be non-negative")
    root = Path(root).resolve()
    # Use RoboDojo's inventory to distinguish runnable variants from helper files.
    cmd = [sys.executable, "-B", "scripts/internal/task_inventory.py",
           "--format", "json", "--check"]
    if dimension:
        cmd += ["--dimension", dimension]
    inventory = json.loads(subprocess.check_output(cmd, cwd=root))
    config = yaml.safe_load((root / "task/RoboDojo/config/_task.yml").read_text())
    names = [record["name"] for record in inventory["tasks"] if record["runnable"]]
    unknown = set(tasks).difference(names)
    if unknown:
        raise ValueError(f"Unavailable RoboDojo tasks: {sorted(unknown)}")
    for name in names:
        if tasks and name not in tasks:
            continue
        metadata = config["tasks"].get(name, {})
        count = int(metadata.get("eval_nums", config["common"]["eval_nums"])) if full else 1
        for episode in range(count):
            yield dict(suite="robodojo", task=name, seed=seed, episode=episode)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=os.getenv("ROBODOJO_ROOT"), type=Path)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--full", action="store_true", help="Schedule all native layouts")
    parser.add_argument("--task", action="append", default=[], dest="tasks")
    parser.add_argument("--dimension", help="RoboDojo dimension, e.g. generalization or memory")
    args = parser.parse_args()
    if not args.root:
        parser.error("Provide --root or set ROBODOJO_ROOT")
    for job in jobs(**vars(args)):
        print(json.dumps(job, separators=(",", ":")))
