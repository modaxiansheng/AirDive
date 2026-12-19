"""Verify and summarize the four-suite development comparison with the standard library."""
import argparse
import csv
import hashlib
import json
import math
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "results/base-motion.csv"
VIEW = ROOT / "docs/motion-data.js"
SUITES = ("libero_goal", "libero_spatial", "libero_object", "libero_10")
INTS = ("task", "episode", "index", "cold", "success", "holds", "ranked", "n_steps")
TIMES = ("first_motion_ms", "task_command_ms", "task_progress_ms", "request_ms", "full_s")


def require(ok, description):
    if not ok:
        raise ValueError(description)


def read_pairs(path=SOURCE):
    with path.open(newline="", encoding="utf-8") as handle:
        trials = list(csv.DictReader(handle))
    require(len(trials) == 400, "Expected 200 pairs")
    seen = set()
    orders = Counter()
    pairs = []
    for i in range(0, len(trials), 2):
        first, second = trials[i:i + 2]
        for row in (first, second):
            for field in INTS:
                row[field] = int(row[field])
            for field in TIMES:
                value = float(row[field])
                require(math.isfinite(value) and value > 0, field)
                row[field] = value
            for key in ("input_sha", "command_record_sha"):
                require(re.fullmatch(r"[a-f0-9]{64}", row[key]), "Invalid digest")
            require(all(row[k] in (0, 1) for k in ("success", "cold", "ranked")), "Flags")
            require(0 <= row["holds"] <= row["n_steps"] and row["n_steps"] > 0, "Steps")
            require(row["cold"] == (row is first and i % 80 == 0), "Cold request")
            require(row["task_command_ms"] <= row["task_progress_ms"], "Event order")
            require(row["task_progress_ms"] < 1000 * row["full_s"], "Episode timing")
        for k in ("suite", "task", "episode", "index", "order", "input_sha"):
            require(first[k] == second[k], "Unmatched " + k)
        order = first["order"]
        require(order in ("AB", "BA") and first["arm"] + second["arm"] == order, "Arm order")
        suite, task, episode = first["suite"], first["task"], first["episode"]
        require(suite in SUITES and 0 <= task < 10, "Task")
        require((episode, first["index"]) == (13 + i // 80, i // 2 % 40), "Run order")
        key = (suite, task, episode)
        require(key not in seen, "Duplicate start")
        seen.add(key)
        orders[suite, episode, order] += 1
        pair = dict(suite=suite, task=task, episode=episode, order=order,
                    initial=first["index"] == 0,
                    same=first["command_record_sha"] == second["command_record_sha"])
        for row in (first, second):
            pair[row["arm"]] = {k: row[k] for k in (*TIMES, *INTS[3:])}
        pairs.append(pair)
    require(len(orders) == 40 and set(orders.values()) == {5}, "Order balance")
    return pairs


def p95(numbers):
    values = sorted(numbers)
    pos = (len(values) - 1) * 0.95
    lo = math.floor(pos)
    return values[lo] + (pos - lo) * (values[math.ceil(pos)] - values[lo])


def summarize(pairs, arm, deadline=100):
    rows = [pair[arm] for pair in pairs]
    result = {k: sum(row[k] for row in rows) for k in ("success", "ranked", "cold")}
    result["n"] = len(rows)
    for field in ("first_motion_ms", "task_progress_ms", "full_s"):
        result[field] = p95(row[field] for row in rows)
        if field.endswith("_ms"):
            result[field + "_on_time_success"] = sum(
                row["success"] and row[field] <= deadline for row in rows
            )
    return result


def javascript(pairs):
    data = dict(source=hashlib.sha256(SOURCE.read_bytes()).hexdigest(), pairs=pairs)
    return "window.AIRDIVE_MOTION = " + json.dumps(data, separators=(",", ":"), allow_nan=False) + ";\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", action="store_true", help="Regenerate the browser data")
    args = parser.parse_args()
    pairs = read_pairs()
    payload = javascript(pairs)
    if args.build:
        VIEW.write_text(payload, encoding="utf-8")
    require(payload == VIEW.read_text(encoding="utf-8"), "Viewer data differ from the CSV")
    for name, selection in (("all", pairs), ("warm", [p for p in pairs if not p["initial"]])):
        print(name, json.dumps({a: summarize(selection, a) for a in "AB"}, indent=2))


if __name__ == "__main__":
    main()
