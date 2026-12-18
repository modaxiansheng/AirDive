"""Audit the two six-arm panels and report warm paired medians (live minus control).

Motion and task progress are feedback events timed from policy entry. Full
seconds include environment construction and reset. The table contains no
command timestamps or per-step positions, so this checks the published rows
and aggregation only.
"""
import argparse
import json
import math
import re
from pathlib import Path
from statistics import median

TABLE = Path(__file__).resolve().parents[1] / "results" / "paired-controls.json"
ARMS = ("live", "barrier", "fixed", "rule", "no_prefix", "pose")
OFFSETS = (0, 1, -1, 2, -2, 3)
METRICS = ("first_motion_ms", "task_progress_ms", "full_s")
IDENTITY = ("suite", "task", "episode", "seed", "input_sha256")
FLAGS = ("cold", "success", "model_ran", "ranked", "no_progress")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def check_row(row, panel, index, ordinal, arm):
    label = f"{panel}/{index}/{ordinal}"
    require(isinstance(row, dict) and all(k in row for k in IDENTITY + FLAGS + METRICS),
            f"{label}: missing field")
    require(all(type(row.get(k)) is int and row[k] >= 0
                for k in ("index", "ordinal", "task", "seed", "episode", "n_steps"))
            and isinstance(row["suite"], str) and row["suite"].strip()
            and re.fullmatch("[0-9a-f]{64}", str(row["input_sha256"])), f"{label}: identity")
    require((row.get("panel"), row["index"], row["ordinal"], row.get("arm"))
            == (panel, index, ordinal, arm), f"{label}: execution order")
    require(all(type(row[k]) is bool for k in FLAGS)
            and row["cold"] == (index == ordinal == 0)
            and row["model_ran"] == (arm != "rule")
            and (not row["ranked"] or arm not in ("fixed", "rule")), f"{label}: flags")
    require(row["no_progress"] == (row["task_progress_ms"] is None), f"{label}: progress")
    full = row["full_s"]
    require(type(full) in (int, float) and math.isfinite(full) and full > 0, f"{label}: full_s")
    for metric in METRICS[:2]:
        t = row[metric]
        require(t is None or (type(t) in (int, float) and math.isfinite(t)
                              and 0 <= t <= full * 1000 and row["n_steps"] > 0),
                f"{label}: {metric}")


def verify(rows):
    require(isinstance(rows, list) and len(rows) == 72, "expected 72 trials")
    jobs, inputs, result = set(), set(), {}
    for p, panel in enumerate(("base", "pro")):
        groups = []
        for i in range(6):
            start = p * 36 + i * 6
            block = rows[start:start + 6]
            for j, row in enumerate(block):
                check_row(row, panel, i, j, ARMS[(p + i + OFFSETS[j]) % 6])
            identities = {tuple(r[k] for k in IDENTITY) for r in block}
            require(len(identities) == 1, f"{panel}/{i}: unmatched input")
            *case, digest = identities.pop()
            job = (panel, *case)
            require(job not in jobs and digest not in inputs, f"{panel}/{i}: repeated input")
            jobs.add(job)
            inputs.add(digest)
            groups.append({r["arm"]: r for r in block})

        warm = [g for g in groups if not any(r["cold"] for r in g.values())]
        scores = {arm: sum(g[arm]["success"] for g in groups) for arm in ARMS}
        comparisons = {}
        for arm in ARMS[1:]:
            comparisons[arm] = {}
            for key in METRICS:
                values = [g["live"][key] - g[arm][key] for g in warm
                          if g["live"][key] is not None and g[arm][key] is not None]
                comparisons[arm][key] = {
                    "pairs": len(values),
                    "median": round(median(values), 7) if values else None,
                }
        result[panel] = {"trials_per_arm": len(groups), "successes": scores,
                         "warm_groups": len(warm), "warm_live_minus_control": comparisons}
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("table", type=Path, nargs="?", default=TABLE)
    args = parser.parse_args()
    print(json.dumps(verify(json.loads(args.table.read_text(encoding="utf-8"))), indent=2))
