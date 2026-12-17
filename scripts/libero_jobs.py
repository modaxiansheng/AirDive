"""Print one offline LIBERO job per JSON line. No simulator, model or network."""
import argparse
import csv
import json
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from airdive.adapters.libero import HORIZONS, PLUS_COUNTS


# First zero-based task per category in LIBERO-plus 4976dc3's
# benchmark/task_classification.json, verified against libero_suite_task_map.
# Background, robot, camera, language, noise, layout, light.
PLUS_SMOKE = {
    "libero_spatial": (0, 258, 608, 984, 1374, 1725, 2110),
    "libero_object": (0, 248, 646, 1042, 1396, 1818, 2221),
    "libero_goal": (0, 281, 690, 1098, 1508, 1887, 2312),
    "libero_10": (0, 289, 682, 1101, 1484, 1933, 2245),
}


def jobs(variant="base", full=False):
    if variant == "pro":
        # Reproduce the reference inventory order, including smoke task 9, init 49.
        for name in ("libero_goal", "libero_spatial", "libero_10", "libero_object"):
            for suffix in ("object", "swap", "lan", "task"):
                for task in (range(10) if full else (9,)):
                    for episode in (range(50) if full else (49,)):
                        yield dict(variant=variant, suite=f"{name}_{suffix}", task=task,
                                   episode=episode, seed=episode)
    elif variant == "plus":
        for name, count in PLUS_COUNTS.items():
            for task in (range(count) if full else PLUS_SMOKE[name]):
                yield dict(variant=variant, suite=name, task=task, episode=0, seed=0)
    elif variant == "base":
        for name in HORIZONS:
            for task in (range(10) if full else (0,)):
                for episode in (range(50) if full else (0,)):
                    yield dict(variant=variant, suite=name, task=task,
                               episode=episode, seed=episode)
    else:
        raise ValueError(f"Unknown LIBERO variant {variant}")


def check_pro_reference(rows, path):
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        expected = list(csv.DictReader(f))
    if len(rows) != len(expected):
        raise ValueError(f"Reference has {len(expected)} rows, generated {len(rows)}")
    for i, (job, ref) in enumerate(zip(rows, expected), start=2):
        name = job["suite"].rsplit("_", 1)[0]
        actual = (job["suite"], job["task"], job["episode"], job["seed"], HORIZONS[name])
        target = (ref["suite"], int(ref["task"]), int(ref["init_state"]),
                  int(ref["env_seed"]), int(ref["max_steps"]))
        if actual != target:
            raise ValueError(f"Reference CSV mismatch on line {i}: {actual} vs {target}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=("base", "plus", "pro"), default="base")
    parser.add_argument("--full", action="store_true",
                        help="All evaluation rows in the selected inventory. Default is smoke.")
    parser.add_argument("--reference-csv", type=Path,
                        help="Check PRO against existing jobs_smoke.csv or jobs_full.csv")
    args = parser.parse_args()
    rows = list(jobs(args.variant, args.full))
    if args.reference_csv:
        if args.variant != "pro":
            parser.error("--reference-csv only applies to --variant pro")
        check_pro_reference(rows, args.reference_csv)
    for row in rows:
        print(json.dumps(row, separators=(",", ":")))
