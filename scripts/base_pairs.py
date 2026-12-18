"""Validate and summarize the matched LIBERO Base table using the standard library.

The position threshold includes clearing moves. Progress excludes waits and
clearing moves and requires 1 mm towards a task waypoint. It was not measured
for the original controller. Startup is charged once per process, on its first
episode. The pilot is included in the full table.
"""
import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path

BUDGET = {"libero_spatial": 220, "libero_object": 280, "libero_goal": 300, "libero_10": 520}
VERSIONS = ("original", "pose", "joint")
PAIRS = (("original", "pose"), ("original", "joint"), ("pose", "joint"))
BASE = ["suite", "task", "episode", "seed", "stage", "cold", "budget", "pose_joint_same_commands"]
COMMON = ["success", "steps", "holds", "ranked", "model_ms", "motion_ms", "no_motion",
          "no_command", "control_end_ms", "full_s", "startup_s"]
EXTRA = ["task_command_ms", "progress_ms", "no_progress", "success_end_ms"]
FIELDS = BASE + [v + "_" + k for v in VERSIONS for k in COMMON + ([] if v == "original" else EXTRA)]


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def optional_number(v):
    if v is None or v == "":
        return None
    require(type(v) in (float, int, str), "invalid numeric type")
    x = float(v)
    require(math.isfinite(x) and x >= 0, "invalid duration")
    return x


def integer(x):
    require(type(x) is int or (isinstance(x, str) and x.isascii() and x.isdecimal()
                               and str(int(x)) == x), "invalid integer")
    return int(x)


def bit(x):
    x = integer(x)
    require(x in (0, 1), "invalid binary value")
    return x


def validate(row):
    require(set(row) == set(FIELDS), "unexpected columns")
    r = {}
    for k, x in row.items():
        if k in ("suite", "stage"):
            r[k] = x
        elif k in ("task", "episode", "seed", "budget") or k.endswith(("_steps", "_holds")):
            r[k] = integer(x)
        elif k.endswith(("_ms", "_s")):
            r[k] = optional_number(x)
        else:
            r[k] = bit(x)
    require(r["suite"] in BUDGET and r["budget"] == BUDGET[r["suite"]], "wrong budget")
    require(0 <= r["task"] < 10 and 0 <= r["episode"] < 50 and r["seed"] == 2026, "wrong input")
    require(r["stage"] == ("pilot" if 8 <= r["episode"] <= 12 else "extension"), "wrong stage")
    for v in VERSIONS:
        def get(k):
            return r[v + "_" + k]
        n, holds, ok = get("steps"), get("holds"), get("success")
        end, full, start = get("control_end_ms"), get("full_s"), get("startup_s")
        require(0 <= holds <= n <= r["budget"] and (not ok or n > 0), "invalid step count")
        require(get("no_command") == (n == holds), "wrong command flag")
        require(None not in (end, full, start, get("model_ms")), "missing clock")
        require(0 < end <= 1000 * full + 1 and 0 < get("model_ms") <= 1000 * full + 1,
                "invalid wall time")
        require((start > 0) == bool(r["cold"]), "invalid startup")
        m = get("motion_ms")
        require(get("no_motion") == (m is None), "wrong motion flag")
        require(m is None or (n and m <= end), "invalid motion time")
        if v != "original":
            t, p, s = get("task_command_ms"), get("progress_ms"), get("success_end_ms")
            require(t is None or (n > holds and t <= end), "invalid task command")
            require(get("no_progress") == (p is None), "wrong progress flag")
            require(p is None or (t is not None and t <= p <= end), "invalid progress time")
            require(bool(ok) == (s is not None) and (s is None or 0 < s <= end), "invalid success clock")
            if ok:
                require(all(x is None or x <= s for x in (m, t, p)), "event after success")
    if r["pose_joint_same_commands"]:
        require(r["pose_steps"] == r["joint_steps"], "different command counts")
    return r


def check_table(rows, *, complete=True):
    rows = [validate(r) for r in rows]
    ids = {(r["suite"], r["task"], r["episode"]) for r in rows}
    require(len(ids) == len(rows), "duplicate input")
    if complete:
        require(len(ids) == 2000, "incomplete table")
        counts = Counter(r["stage"] for r in rows if r["cold"])
        require(counts == {"pilot": 7, "extension": 7}, "invalid process counts")
    return rows


def quantile(xs, p=.95, *, include_missing=False):
    values = sorted(x for x in xs if x is not None)
    n = len(xs) if include_missing else len(values)
    if not n:
        return None
    # Linear interpolation with missing events ordered after all finite times.
    i = (n - 1) * p
    if math.ceil(i) >= len(values):
        return None
    a, b = values[int(i)], values[math.ceil(i)]
    return round(a + (b - a) * (i % 1), 5)


def stats(rows, version):
    def values(k):
        return [r[version + "_" + k] for r in rows]
    ok = values("success")
    full = values("full_s")
    total = [a + b for a, b in zip(full, values("startup_s"))]
    out = dict(n=len(rows), successes=sum(ok), cold=sum(r["cold"] for r in rows),
               no_command=sum(values("no_command")), ranked=sum(values("ranked")),
               model_p95_ms=quantile(values("model_ms")), full_p50_s=quantile(full, .5),
               full_p95_s=quantile(full), charged_p50_s=quantile(total, .5),
               charged_p95_s=quantile(total), startup_total_s=round(sum(values("startup_s")), 5))
    for name, xs in (("full", full), ("charged", total)):
        out[name + "_20s_success"] = sum(w and x <= 20 for w, x in zip(ok, xs))
    for name in (("motion",) if version == "original" else ("motion", "progress")):
        xs = values(name + "_ms")
        out["no_" + name] = xs.count(None)
        out[name + "_p95_ms"] = quantile(xs)
        out[name + "_all_p95_ms"] = quantile(xs, include_missing=True)
        for ms in (100, 500):
            timely = [x is not None and x <= ms for x in xs]
            k = name + "_" + str(ms) + "ms"
            out[k] = sum(timely)
            out[k + "_success"] = sum(t and w for t, w in zip(timely, ok))
    if version != "original":
        out["feedback_20s_success"] = sum(t is not None and t <= 20000 for t in values("success_end_ms"))
        out["no_task_command"] = values("task_command_ms").count(None)
        out["motion_without_progress"] = sum(x is not None and y is None for x, y in
                                             zip(values("motion_ms"), values("progress_ms")))
    return out


def changes(rows, a, b):
    tasks = Counter()
    gains = losses = 0
    for r in rows:
        diff = r[b + "_success"] - r[a + "_success"]
        tasks[(r["suite"], r["task"])] += diff
        gains += diff == 1
        losses += diff == -1
    return dict(n=len(rows), gains=gains, losses=losses, net=gains - losses, tasks=len(tasks),
                tasks_up=sum(x > 0 for x in tasks.values()), tasks_down=sum(x < 0 for x in tasks.values()),
                tasks_tied=sum(x == 0 for x in tasks.values()),
                net_without_top_task=gains - losses - max([0] + list(tasks.values())))


def summarize(rows):
    return {"versions": {v: stats(rows, v) for v in VERSIONS},
            "pairs": {a + "_to_" + b: changes(rows, a, b) for a, b in PAIRS},
            "same_commands": sum(r["pose_joint_same_commands"] for r in rows)}


def report(rows):
    groups = {"all": rows}
    for stage in ("pilot", "extension"):
        group = [r for r in rows if r["stage"] == stage]
        groups[stage] = group
        for c in (0, 1):
            groups[stage + ("_cold" if c else "_warm")] = [r for r in group if r["cold"] == c]
    groups.update({s: [r for r in rows if r["suite"] == s] for s in BUDGET})
    return {k: summarize(g) for k, g in groups.items() if g}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    args = parser.parse_args()
    with args.csv.open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        require(reader.fieldnames == FIELDS, "unexpected header")
        print(json.dumps(report(check_table(reader)), indent=2, allow_nan=False))
