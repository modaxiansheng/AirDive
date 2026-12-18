"""Rebuild the small LIBERO timing panel from the published per-episode export."""
import argparse
import csv
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "results/paced-reuse.csv"
OUTPUT = ROOT / "docs/paced-records.js"
PIN = "21f4d12073e569a15f9651463425743b88e93925f9887e124291cd657589af52"
GROUPS = ("lower_drawer", "upper_drawer", "ranking_control")
FLAGS = "cold native used_reuse motion_while_holding ranked strict".split()
COUNTS = "steps calls holds episode".split()


def require(value, reason):
    if not value:
        raise ValueError(reason)


def read_rows(path=SOURCE):
    require(sha256(path.read_bytes()).hexdigest() == PIN, "CSV digest mismatch")
    with path.open(newline="", encoding="ascii") as source:
        rows = list(csv.DictReader(source))
    require(len(rows) == 30 and len({r["digest"] for r in rows}) == 30, "expected 30 distinct receipts")
    for i, row in enumerate(rows):
        for name in FLAGS + COUNTS:
            row[name] = int(row[name])
        require(all(row[k] in (0, 1) for k in FLAGS), "unexpected flag")
        for name in row:
            if name.endswith(("_ms", "_s")):
                x = float(row[name])
                require(math.isfinite(x) and x >= 0, name)
                row[name] = x
        pair = i // 2
        arm = ("AB" if pair % 2 == 0 else "BA")[i % 2]
        require(row["slot"] == f"{pair + 1:02d}-{arm}" and row["arm"] == arm, "execution order")
        require(row["episode"] == 8 + pair // 3 and row["group"] == GROUPS[pair % 3], "initial state")
        require(row["cold"] == (i == 0) and row["calls"] == 1, "planner lifecycle")
        require(row["ranked"] == (pair % 3 == 2), "rank selection")
        require(row["used_reuse"] == (pair % 3 != 2 and arm == "B"), "unexpected reuse")
        require(0 <= row["holds"] < row["steps"] and row["task_command_ms"] <= row["progress_ms"], "timing order")
        require(row["progress_ms"] <= row["control_ms"] <= 1000 * row["elapsed_s"], "episode clock")
        if i % 2:
            require(row["strict"] == rows[i - 1]["strict"], "trace comparison")
    return rows


def p95(values):
    ordered = sorted(values)
    i, t = divmod((len(ordered) - 1) * 95, 100)
    return ordered[i] + (ordered[min(i + 1, len(ordered) - 1)] - ordered[i]) * t / 100


def summary(rows):
    return dict(n=len(rows), solved=sum(r["native"] for r in rows),
                motion_median=median(r["first_motion_ms"] for r in rows),
                motion_p95=p95([r["first_motion_ms"] for r in rows]),
                motion_max=max(r["first_motion_ms"] for r in rows),
                progress_p95=p95([r["progress_ms"] for r in rows]),
                timely_solved=sum(r["native"] and r["first_motion_ms"] <= 100 for r in rows),
                progress_solved=sum(r["native"] and r["progress_ms"] <= 100 for r in rows),
                seconds_median=median(r["elapsed_s"] for r in rows))


def payload():
    rows = read_rows()
    groups = {}
    for group in ("all", "warm", *GROUPS):
        subset = [r for r in rows if group == "all" or r["group"] == group or
                  (group == "warm" and not r["slot"].startswith("01-"))]
        groups[group] = {arm: summary([r for r in subset if r["arm"] == arm]) for arm in "AB"}
    return {"rows": rows, "summary": groups}


def render(data):
    return "window.airDivePaced = " + json.dumps(data, separators=(",", ":"), allow_nan=False) + ";\n"


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--write", action="store_true", help="update the project page data")
    data = payload()
    if cli.parse_args().write:
        OUTPUT.write_text(render(data), encoding="ascii")
    require(OUTPUT.read_text(encoding="ascii") == render(data), "stale project page")
    print(json.dumps(data["summary"], indent=2))
