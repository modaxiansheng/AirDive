"""Recompute the published metrics from the compact trial ledger."""
import argparse
from collections import Counter
import csv
from io import StringIO
from math import floor, isfinite
from pathlib import Path
import re


ROOT = Path(__file__).resolve().parents[1]
SIZES = {
    "LIBERO-Base": {
        "base40": 40
    },
    "LIBERO-PRO": {
        "pro80": 80
    },
    "LIBERO-Plus": {
        "plus56": 56
    },
    "RoboTwin 2.0": {
        "table32": 32
    }
}


def number(value):
    x = float(value)
    if not isfinite(x) or x < 0:
        raise ValueError("Expected a finite nonnegative measurement")
    return x


def quantile(values, percentile):
    if not values:
        return ""
    values = sorted(values)
    position = (len(values)-1) * percentile
    index = floor(position)
    if position == index:
        return round(values[index], 4)
    return round(values[index] + (values[index+1]-values[index])*(position-index), 4)


def mean(values):
    return round(sum(values) / len(values), 5) if values else ""


def summarize(name, selection, rows):
    binary = name != "dm_control"
    motion = [number(r["first_motion_ms"]) for r in rows if r["first_motion_ms"]]
    successes = [r for r in rows if r["success"] == "1"]
    row = dict(benchmark=name, selection=selection, episodes=len(rows),
               successes=len(successes) if binary else "",
               success_pct=round(100*len(successes)/len(rows), 3) if binary else "",
               with_motion=len(motion), no_motion=len(rows)-len(motion),
               first_motion_p50_ms=quantile(motion, .50), first_motion_p95_ms=quantile(motion, .95),
               successful_completion_mean_s=mean([number(r["policy_s"]) for r in successes]),
               episode_mean_s=mean([number(r["policy_s"]) for r in rows]),
               with_setup_mean_s=mean([number(r["with_setup_s"]) for r in rows]))
    for ms in (100, 300, 500):
        row[f"success_with_motion_{ms}ms_n"] = sum(
            bool(r["first_motion_ms"]) and number(r["first_motion_ms"]) <= ms
            for r in successes) if binary else ""
    return row


def compute(rows):
    expected = Counter({(name, group): n for name, groups in SIZES.items() for group, n in groups.items()})
    actual = Counter((r["benchmark"], r["group"]) for r in rows)
    if actual != expected:
        raise ValueError("Missing or extra trial records")
    seen = set()
    for row in rows:
        uid = row["benchmark"], row["uid"]
        if uid in seen or not re.fullmatch("[0-9a-f]{16}", row["uid"]):
            raise ValueError("Duplicate or invalid trial ID")
        seen.add(uid)
        if row["benchmark"] == "dm_control":
            if row["success"] or number(row["mean_reward"]) > 1:
                raise ValueError("Expected continuous reward")
        elif row["success"] not in ("0", "1") or row["mean_reward"]:
            raise ValueError("Invalid success flag")
        elapsed = number(row["policy_s"])
        if elapsed > number(row["with_setup_s"]) + 1e-6:
            raise ValueError("Invalid episode timing")
        if row["first_motion_ms"] and number(row["first_motion_ms"]) > elapsed * 1000 + .01:
            raise ValueError("Motion outside episode")
    for name, groups in SIZES.items():
        trials = [r for r in rows if r["benchmark"] == name]
        yield summarize(name, "all", trials)
        if len(groups) > 1:
            for group in groups:
                yield summarize(name, group, [r for r in trials if r["group"] == group])


def render(rows):
    table = list(compute(rows))
    stream = StringIO()
    writer = csv.DictWriter(stream, fieldnames=table[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(table)
    return stream.getvalue()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    with (ROOT / "results/episodes.csv").open(newline="") as stream:
        text = render(list(csv.DictReader(stream)))
    if args.check:
        if text != (ROOT / "results/AirDive-results.csv").read_text():
            raise SystemExit("Trial ledger and summary differ")
        print("All trial counts and summary statistics match.")
    else:
        print(text, end="")


if __name__ == "__main__":
    main()
