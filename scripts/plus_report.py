"""Audit the stratified Plus sample and build the project's interactive chart.

This command uses the standard library. The data include measured failures.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import json
import math
from pathlib import Path
import re

from scripts.base_report import BUDGET, NAMES, SUITES, check, percentile

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "results/plus-280.csv"
ROSTER = ROOT / "configs/smoke/plus280.jsonl"
CHART = ROOT / "docs/plus-run.js"
EXPECTED = "5d8f84c6e03ab9678e07a45173a17fbb79f28318b96baee19d7777641965a711"
JOBS = "589a6643949facb69113cfebda30715cb099700d6b0ef0c77f9627136307b058"
CHANGES = ("language", "layout", "noise", "light", "camera", "robot", "background")
LABELS = ("Language", "Layout", "Sensor noise", "Lighting", "Viewpoint", "Robot pose", "Background")
OUTCOMES = ("success", "no_match", "stalled", "unmet")
SKILLS = ("groceries", "fixtures", "bowls", "compound")
MOTION = ("first_motion_ms", "first_segment_ms", "first_nonclearing_ms")


def parse(raw, job):
    r = dict(raw)
    for k in ("task", "episode", "seed", "base_task", "success", "steps", "budget",
              "holds", "cleared_view"):
        r[k] = int(r[k])
    check(all(r[k] == job[k] for k in ("task", "suite", "episode", "seed")) and
          job["variant"] == "plus" and r["episode"] == r["seed"] == 0, "Wrong job")
    uid = hashlib.sha256(json.dumps(job, sort_keys=True).encode()).hexdigest()[:16]
    check(uid == r["id"], "ID mismatch")
    for key in ("instruction_sha256", "state_sha256", "record_sha256"):
        check(re.fullmatch("[0-9a-f]{64}", r[key]), f"Invalid {key}")
    check(r["suite"] in SUITES and r["change"] in CHANGES and 0 <= r["base_task"] < 10,
          "Unexpected stratum")
    check(r["outcome"] in OUTCOMES and r["success"] == int(r["outcome"] == "success"),
          "Conflicting outcome")
    check(r["ranked_first"] in SKILLS and r["selected"] in ("", *SKILLS) and
          (r["selected"] == "") == (r["outcome"] == "no_match"), "Inconsistent skill")
    check(0 <= r["holds"] <= r["steps"] <= r["budget"] == BUDGET[r["suite"]],
          "Incorrect step budget")
    for k in (*MOTION, "request_ms", "model_ready_ms", "policy_s", "episode_s"):
        if k in MOTION and r[k] == "":
            r[k] = None
        else:
            r[k] = float(r[k])
            check(math.isfinite(r[k]) and r[k] >= 0, f"Invalid {k}")
    check(0 < r["request_ms"] <= r["model_ready_ms"] <= r["policy_s"] * 1000 + .05 and
          r["policy_s"] <= r["episode_s"], "Invalid time range")
    for k in MOTION:
        check(r[k] is None or r[k] <= 1000 * r["policy_s"] + .05, f"Late {k}")
    cmd, target = r["first_segment_ms"], r["first_nonclearing_ms"]
    check((cmd is None) == (r["steps"] == r["holds"]), "Missing command")
    check(target is None or (cmd is not None and cmd <= target), "Invalid segment order")
    check(r["cleared_view"] in (0, 1) and
          (cmd is not None if r["cleared_view"] else cmd == target), "Invalid view flag")
    return r


def validate(raw, jobs):
    check(len(raw) == len(jobs) == 280, "Incomplete roster")
    rows = [parse(r, j) for r, j in zip(raw, jobs)]
    check(len({r["id"] for r in rows}) == 280, "Repeated trial")
    cells = {(r["suite"], r["base_task"], r["change"]) for r in rows}
    check(len(cells) == 280, "Repeated grid cell")
    return rows


def load():
    check(hashlib.sha256(DATA.read_bytes()).hexdigest() == EXPECTED, "Trial table changed")
    check(hashlib.sha256(ROSTER.read_bytes()).hexdigest() == JOBS, "Job list changed")
    with DATA.open(encoding="utf8", newline="") as f:
        return validate(list(csv.DictReader(f)), [json.loads(line) for line in ROSTER.read_text().splitlines()])


def metrics(rows):
    times = [r["first_motion_ms"] for r in rows]
    return dict(n=len(rows), outcomes=dict(Counter(r["outcome"] for r in rows)),
                no_segment=sum(r["first_segment_ms"] is None for r in rows),
                no_motion=times.count(None),
                hold_only_motion=sum(r["first_segment_ms"] is None and r["first_motion_ms"] is not None
                                     for r in rows),
                fast_success=sum(r["success"] for r in rows
                                 if r["first_motion_ms"] is not None and r["first_motion_ms"] <= 100),
                motion_p95_ms=percentile(times, .95),
                episode_median_s=percentile([r["episode_s"] for r in rows], .5))


def payload(rows):
    def compact(t):
        return None if t is None else round(t, 3)

    def point(r):
        return [r["task"], OUTCOMES.index(r["outcome"]), r["steps"], r["holds"],
                compact(r["first_motion_ms"]), compact(r["first_segment_ms"]),
                compact(r["request_ms"]), compact(r["episode_s"]), r["id"]]

    lookup = {(r["change"], r["suite"], r["base_task"]): point(r) for r in rows}
    array = [[lookup[c, suite, task] for suite in SUITES for task in range(10)] for c in CHANGES]
    data = dict(suites=NAMES, changes=LABELS, rows=array)
    return "window.AIRDIVE_PLUS=" + json.dumps(data, separators=(",", ":")) + ";\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", action="store_true", help="Rebuild the offline chart data")
    rows = load()
    chart = payload(rows)
    if parser.parse_args().build:
        CHART.write_text(chart, encoding="utf8")
    check(CHART.read_text(encoding="utf8") == chart, "Chart data differ")
    print(json.dumps(dict(total=metrics(rows), by_change={
        c: metrics([r for r in rows if r["change"] == c]) for c in CHANGES
    }), indent=2))


if __name__ == "__main__":
    main()
