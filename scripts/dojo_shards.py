r"""Prepare fixed RoboDojo job lists without importing a simulator or model.

python -m scripts.dojo_shards --root "$ROBODOJO_ROOT" --shards 8 --output dojo8
python -m scripts.dojo_shards --shards 2 --output small --task stack_blocks \
    --task align_blocks --seed 0 --seed 1 --per-task 1

The inventory describes scheduled episodes. Layout availability is checked
separately by the simulator adapter. Each shard can be passed to --jobs.
"""
from __future__ import annotations

import argparse
import ast
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import subprocess

from scripts.robodojo_jobs import jobs


DEFAULT_SEEDS = (0, 1, 2)


def uid(job):
    """Match airdive.run.digest without importing vision dependencies."""
    return sha256(json.dumps(job, sort_keys=True).encode()).hexdigest()[:16]


def step_limit(root, name):
    """Read the published action budget without executing the task module."""
    path = root / "task/RoboDojo/tasks" / f"{name}.py"
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=path.name)
    limits = {node.value.value for node in ast.walk(tree)
              if isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant)
              and any(isinstance(t, ast.Attribute) and t.attr == "step_lim" for t in node.targets)}
    if len(limits) != 1 or any(type(v) is not int or v <= 0 for v in limits):
        raise ValueError(f"Expected one positive integer step_lim for {name}")
    return limits.pop()


def inventory(root, tasks, seeds, per_task):
    """Read native task counts once, then expand the requested seed directories."""
    if not seeds or any(type(s) is not int or s < 0 for s in seeds):
        raise ValueError("Supply at least one nonnegative seed")
    if len(set(seeds)) != len(seeds) or len(set(tasks)) != len(tasks):
        raise ValueError("Duplicate seed or task")
    if per_task is not None and (type(per_task) is not int or per_task < 1):
        raise ValueError("Expected a positive --per-task limit")
    counts = Counter()
    for row in jobs(root, seed=min(seeds), full=True, tasks=tasks):
        name = row["task"]
        if not re.fullmatch("[A-Za-z][A-Za-z0-9_]*", name) or row["episode"] != counts[name]:
            raise ValueError(f"Invalid task or noncontiguous episodes for {name}")
        counts[name] += 1
    if not counts or (tasks and set(tasks) != set(counts)):
        raise ValueError("Incomplete or empty RoboDojo inventory")
    if not tasks and Counter(counts.values()) != {25: 24, 50: 30}:
        raise ValueError("Unexpected RoboDojo inventory, expected 54 configurations and 2100 trials per seed")
    if per_task is not None:
        counts = {name: min(count, per_task) for name, count in counts.items()}
    limits = {name: step_limit(root, name) for name in counts}
    rows = [dict(suite="robodojo", task=name, seed=seed, episode=episode)
            for name in sorted(counts) for seed in sorted(seeds) for episode in range(counts[name])]
    return rows, limits


def partition(rows, limits, shards):
    """Round-robin each configuration and seed, favoring underfilled shards."""
    if type(shards) is not int or not 1 <= shards <= len(rows):
        raise ValueError("Expected between one shard and one shard per job")
    groups = {}
    for row in rows:
        groups.setdefault((row["task"], row["seed"]), []).append(row)
    batches = [[] for _ in range(shards)]
    budgets = [0] * shards
    by_seed = [Counter() for _ in batches]
    by_task = [Counter() for _ in batches]
    names = sorted(limits, key=lambda name: (-limits[name], name))
    seeds = sorted({r["seed"] for r in rows})
    for rank, name in enumerate(names):
        for offset, seed in enumerate(seeds):
            # A whole cycle contributes equally to all shards. Assign the
            # remainder to the least populated shards, rotating exact ties.
            order = sorted(range(shards), key=lambda i: (
                len(batches[i]), by_task[i][name], by_seed[i][seed],
                budgets[i], (i - rank - offset) % shards))
            group = sorted(groups[name, seed], key=lambda r: r["episode"])
            for position, row in enumerate(group):
                i = order[position % shards]
                batches[i].append(row)
                by_task[i][name] += 1
                by_seed[i][seed] += 1
                budgets[i] += limits[name]

    # Alternate long and short configurations and rotate seeds each round.
    interleaved = [names[i // 2] if i % 2 == 0 else names[-1 - i // 2] for i in range(len(names))]
    priority = {name: i for i, name in enumerate(interleaved)}
    seed_rank = {seed: i for i, seed in enumerate(seeds)}

    def execution_order(row):
        rank = priority[row["task"]]
        cycle = (seed_rank[row["seed"]] - rank) % len(seeds)
        return row["episode"], cycle, rank

    for batch in batches:
        batch.sort(key=execution_order)
    return batches


def generate(root, output, shards, *, tasks=(), seeds=DEFAULT_SEEDS, per_task=None):
    root, output = Path(root).expanduser(), Path(output).expanduser()
    rows, limits = inventory(root, tasks, seeds, per_task)
    batches = partition(rows, limits, shards)
    expected = Counter(map(uid, rows))
    assigned = Counter(uid(row) for batch in batches for row in batch)
    if len(expected) != len(rows) or assigned != expected:
        raise ValueError("Duplicate, missing or unexpected trial UID")

    manifest = dict(suite="robodojo", seeds=sorted(seeds), per_task=per_task,
                    total=len(rows), shard_count=shards, step_limits=limits,
                    uid_set_sha256=sha256("\n".join(sorted(expected)).encode()).hexdigest(),
                    shards=[])
    # Reserve a new directory exclusively. A manifest marks a complete set.
    output.mkdir(parents=True, exist_ok=False)
    for index, batch in enumerate(batches):
        filename = f"shard-{index:03d}.jsonl"
        data = "".join(json.dumps(r, separators=(",", ":")) + "\n" for r in batch).encode()
        with (output / filename).open("xb") as handle:
            handle.write(data)
        manifest["shards"].append(dict(
            index=index, file=filename, count=len(batch),
            step_budget=sum(limits[r["task"]] for r in batch),
            sha256=sha256(data).hexdigest(), uids=list(map(uid, batch))))
    with (output / "manifest.json").open("x", encoding="utf-8", newline="\n") as handle:
        json.dump(manifest, handle, indent=2, sort_keys=True)
        handle.write("\n")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=os.getenv("ROBODOJO_ROOT"))
    parser.add_argument("--output", type=Path, required=True, help="New output directory")
    parser.add_argument("--shards", type=int, required=True, help="Number of nonempty worker files")
    parser.add_argument("--seed", action="append", type=int, help="Repeat to select seeds (default 0, 1, 2)")
    parser.add_argument("--task", action="append", default=[], help="Repeat to select configurations")
    parser.add_argument("--per-task", type=int, help="Cap layouts for each task and seed, starting at 0")
    args = parser.parse_args()
    if not args.root:
        parser.error("Set ROBODOJO_ROOT or pass --root")
    try:
        result = generate(args.root, args.output, args.shards, tasks=args.task,
                          seeds=args.seed or DEFAULT_SEEDS, per_task=args.per_task)
    except (ValueError, OSError, SyntaxError, subprocess.CalledProcessError) as exc:
        parser.error(str(exc))
    print(f"Prepared {result['total']} jobs in {result['shard_count']} shards.")


if __name__ == "__main__":
    main()
