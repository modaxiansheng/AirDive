"""Verify the two LIBERO Base tables and reproduce the full-run explorer.

Run python -m scripts.base_report with Python 3.10 or later.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")
NAMES = ("Spatial", "Object", "Goal", "Long")
BUDGET = dict(zip(SUITES, (220, 280, 300, 520)))
SHA256 = {
    "base-2000.csv": "15bdf14f2b8d28dbe6ab029f74667c50db9c2a0d19f15b1eee3ae89480eb5d68",
    "base-wait-200.csv": "c5ebede2419342a94c02e4e748af214549cee2211b25781c71146a6f277666f3",
}
OPTIONAL = ("first_motion_ms", "first_segment_ms", "first_nonclearing_ms")


def check(ok, message):
    if not ok:
        raise ValueError(message)


def job(row, variant="base"):
    return dict(suite=row["suite"], task=row["task"], episode=row["episode"],
                seed=row["seed"], variant=variant)


def parse(row, *, axis=None):
    r = dict(row)
    for k in ("task", "episode", "seed", "success", "model_selected", "steps",
              "budget", "holds", "cleared_view"):
        r[k] = int(r[k])
    for k in ("success", "model_selected", "cleared_view"):
        check(r[k] in (0, 1), f"Expected binary {k}")
    for k in ("state_sha256", "instruction_sha256", "record_sha256"):
        check(re.fullmatch("[0-9a-f]{64}", r[k]), f"Invalid {k}")
    for k in (*OPTIONAL, "model_ready_ms", "control_end_ms", "policy_s", "episode_s"):
        if k in OPTIONAL and r[k] == "":
            r[k] = None
            continue
        r[k] = float(r[k])
        check(math.isfinite(r[k]) and r[k] >= 0, f"Invalid {k}")
    family = r["suite"]
    if axis is not None:
        family, _, suffix = family.rpartition("_")
        check(axis in ("lan", "object", "swap", "task") and suffix == axis, "Wrong axis")
    check(r["seed"] == 2026 and family in SUITES, "Wrong input")
    check(0 <= r["holds"] <= r["steps"] <= r["budget"] == BUDGET[family],
          "Wrong step budget")
    check(0 <= r["task"] < 10 and 0 <= r["episode"] < 50, "Task or state outside roster")
    payload = job(r, "base" if axis is None else "pro")
    key = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:16]
    check(r["id"] == key, "Job digest mismatch")
    check(r["policy_s"] <= r["episode_s"] and
          max(r["model_ready_ms"], r["control_end_ms"]) <= 1000*r["policy_s"] + .05,
          "Inconsistent clocks")
    for k in OPTIONAL:
        check(r[k] is None or r[k] <= r["control_end_ms"] + .05, f"Late {k}")
    if r["first_nonclearing_ms"] is not None:
        check(r["first_segment_ms"] is not None and
              r["first_segment_ms"] <= r["first_nonclearing_ms"], "Segment order")
    check(r["steps"] or r["first_motion_ms"] is None, "Motion without steps")
    return r


def read(name):
    raw = (ROOT / "results" / name).read_bytes().replace(b"\r\n", b"\n")
    check(hashlib.sha256(raw).hexdigest() == SHA256[name], f"Table changed: {name}")
    return [parse(x) for x in csv.DictReader(io.StringIO(raw.decode("utf-8")))]


def matched(main, wait):
    for rows, episodes in ((main, range(50)), (wait, range(8, 13))):
        expected = [(s, t, e) for s in SUITES for t in range(10) for e in episodes]
        check([(x["suite"], x["task"], x["episode"]) for x in rows] == expected,
              "Missing, duplicated or unordered job")
    overlap = [x for x in main if 8 <= x["episode"] <= 12]
    for a, b in zip(overlap, wait):
        check(all(a[k] == b[k] for k in ("id", "state_sha256", "instruction_sha256", "budget")),
              "Mismatched control pair")
    return overlap


def percentile(values, fraction):
    v = sorted(t for t in values if t is not None)
    if not v:
        return None
    z = fraction * (len(v) - 1)
    i = math.floor(z)
    return v[i] + (z-i)*(v[math.ceil(z)]-v[i])


def stats(rows):
    motion = [r["first_motion_ms"] for r in rows]
    return dict(trials=len(rows), successes=sum(x["success"] for x in rows),
                no_motion=motion.count(None), late=sum(t is not None and t > 100 for t in motion),
                fast_success=sum(x["success"] for x in rows
                                 if x["first_motion_ms"] is not None and x["first_motion_ms"] <= 100),
                model_selected=sum(x["model_selected"] for x in rows),
                motion_p50_ms=percentile(motion, .5), motion_p95_ms=percentile(motion, .95),
                segment_p95_ms=percentile((r["first_nonclearing_ms"] for r in rows), .95),
                episode_p95_s=percentile((r["episode_s"] for r in rows), .95))


def javascript(rows):
    def compact(x):
        return None if x is None else round(x, 6)
    data = [[SUITES.index(r["suite"]), r["task"], r["episode"], r["success"],
             compact(r["first_motion_ms"]), r["model_selected"],
             compact(r["first_nonclearing_ms"]), compact(r["episode_s"]),
             int(not r["success"] and r["steps"] == r["budget"])] for r in rows]
    return "window.AIRDIVE_BASE = " + json.dumps(dict(suites=NAMES, rows=data),
                                                separators=(",", ":")) + ";\n"


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--write-site", action="store_true", help="Regenerate docs/base-run.js")
    cli.add_argument("--jobs", action="store_true", help="Print Base job JSONL in suite order")
    args = cli.parse_args()
    rows, wait = map(read, SHA256)
    paired = matched(rows, wait)
    if args.jobs:
        for row in rows:
            print(json.dumps(job(row), separators=(",", ":")))
        return
    site = ROOT / "docs" / "base-run.js"
    expected = javascript(rows)
    if args.write_site:
        site.write_text(expected, encoding="utf-8")
    check(site.read_text(encoding="utf-8") == expected, "Explorer differs from CSV")
    report = {n: stats([r for r in rows if r["suite"] == s]) for n, s in zip(NAMES, SUITES)}
    report.update(full=stats(rows), paired_overlap=stats(paired), paired_wait=stats(wait),
                  gains=sum(a["success"] > b["success"] for a, b in zip(paired, wait)),
                  losses=sum(a["success"] < b["success"] for a, b in zip(paired, wait)))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
