"""Emit a deterministic RoboTwin 2.0 job list from an existing checkout."""
import argparse
import json
import os
from pathlib import Path

import yaml


CONFIGS = ("demo_clean", "demo_randomized")


def jobs(root, seed=100000, count=1, tasks=(), all_tasks=False, config=None,
         expert_check=False):
    cfg = Path(root) / "env_cfg"
    inventory = yaml.safe_load((cfg / "eval/all_tasks.yml").read_text())["tasks"]
    if count <= 0 or seed < 0 or seed + count > 2**32:
        raise ValueError("Invalid seed range")
    if all_tasks and tasks:
        raise ValueError("Use --task or --all-tasks")
    if config is not None and config not in CONFIGS:
        raise ValueError(f"Unknown RoboTwin config {config!r}")
    selected = set(inventory if all_tasks else (tasks or ["click_bell"]))
    unknown = selected.difference(inventory)
    if unknown:
        raise ValueError(f"Unknown RoboTwin tasks: {sorted(unknown)}")
    for variant in ((config,) if config else CONFIGS):
        for name in inventory:
            if name in selected:
                for episode in range(count):
                    yield dict(suite="robotwin", config=variant, task=name,
                               seed=seed + episode, episode=episode, expert_check=expert_check)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=os.getenv("ROBOTWIN_ROOT"))
    parser.add_argument("--seed", type=int, default=100000, help="First actual simulator seed")
    parser.add_argument("--count", type=int, default=1, help="Candidate seeds per task/config")
    parser.add_argument("--config", choices=CONFIGS, help="Default: both clean and randomized")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--task", action="append", dest="tasks", help="Repeat to select tasks")
    group.add_argument("--all-tasks", action="store_true")
    parser.add_argument("--expert-check", action="store_true",
                        help="Use official solvability check and seed-conditioned language")
    args = parser.parse_args()
    if not args.root:
        parser.error("Set ROBOTWIN_ROOT or use --root")
    for row in jobs(**vars(args)):
        print(json.dumps(row, separators=(",", ":")))
