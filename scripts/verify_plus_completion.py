"""Verify the completed LIBERO-Plus development sample and its earlier checkpoint."""
from __future__ import annotations

import csv
import hashlib
import io
import json
import math
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COMPLETION = "results/plus-completion.csv"
JOINT = "results/checkpoint/plus-joint.csv"
PANELS = "results/checkpoint/plus-panels.csv"
ROSTER = "configs/smoke/plus280.jsonl"
PINS = {
    COMPLETION: "ef331fff2c67339fe90f6acc2cfa10325d4187bdb1894d918fe703c3c789b1ac",
    JOINT: "58256b760322036f02ff5b20eb95f34955bd082891d750a8e10636c1f3ab127e",
    PANELS: "895f42b613a9cc199f891bb522f546fca40f211f33e7c03748aa8eb0acda40a1",
    ROSTER: "589a6643949facb69113cfebda30715cb099700d6b0ef0c77f9627136307b058",
}
COLUMNS = tuple(("position suite task episode seed change segment checkpoint_status cold "
                 "service_start_s reference_success success called used no_command first_step "
                 "first_phase motion_ms progress_ms policy_s full_s").split())
FLAGS = ("cold", "reference_success", "success", "called", "used", "no_command")
CHANGES = ("background", "camera", "language", "layout", "light", "noise", "robot")
BUDGETS = {"libero_spatial": 220, "libero_object": 280, "libero_goal": 300, "libero_10": 520}
PHASES = {"hold", "uncover", "approach", "elevated reach", "above bottle", "above packet",
          "align wrist", "knob approach", "flank plate"}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def checked(root, name):
    data = (root / name).read_bytes().replace(b"\r\n", b"\n")
    require(hashlib.sha256(data).hexdigest() == PINS[name], "Checksum mismatch in " + name)
    return data.decode("ascii")


def table(root, name):
    reader = csv.DictReader(io.StringIO(checked(root, name)))
    if name == COMPLETION:
        require(tuple(reader.fieldnames or ()) == COLUMNS, "Unexpected completion columns")
    rows = list(reader)
    require(rows and all(None not in r and None not in r.values() for r in rows), "Malformed table")
    return rows


def parse(raw):
    require(set(raw) == set(COLUMNS), "Invalid row shape")
    r = dict(raw)
    for k in FLAGS:
        require(r[k] in ("0", "1"), "Invalid " + k)
        r[k] = int(r[k])
    for k in ("position", "task", "episode", "seed", "first_step"):
        if k == "first_step" and not r[k]:
            r[k] = None
        else:
            require(r[k].isdecimal() and str(int(r[k])) == r[k], "Invalid " + k)
            r[k] = int(r[k])
    for k in ("motion_ms", "progress_ms", "policy_s", "full_s", "service_start_s"):
        if k in ("motion_ms", "progress_ms") and not r[k]:
            r[k] = None
        else:
            r[k] = float(r[k])
            require(math.isfinite(r[k]) and r[k] >= 0, "Invalid " + k)
    require(r["suite"] in BUDGETS and r["change"] in CHANGES, "Unknown stratum")
    require(r["episode"] == r["seed"] == 0, "Different initial episode")
    require(r["called"] == 1 and r["used"] <= r["called"], "Invalid ranking flags")
    require(r["cold"] == int(r["service_start_s"] > 0), "Cold marker disagrees with startup")
    require(0 < r["policy_s"] <= r["full_s"], "Policy outside episode clock")
    t, p, phase, step = r["motion_ms"], r["progress_ms"], r["first_phase"], r["first_step"]
    if t is None:
        require(step is None and phase == "" and r["no_command"], "Unexplained missing motion")
    else:
        require(0 < t <= 1000 * r["policy_s"] and phase in PHASES, "Invalid first motion")
        require(step is not None and 1 <= step <= BUDGETS[r["suite"]], "Invalid motion step")
    if p is not None:
        require(t is not None and t <= p <= 1000 * r["policy_s"] and not r["no_command"],
                "Progress without a valid preceding motion and command")
    else:
        require(not r["success"] and (r["no_command"] or phase == "uncover"),
                "Unexpected absence of progress in this release")
    if r["no_command"]:
        require(t is None or phase == "hold", "Unexplained motion without a command")
    return r


def percentile(values, fraction):
    """Linear interpolation between observed values. Missing events are never timed at zero."""
    values = sorted(v for v in values if v is not None)
    if not values:
        return None
    point = (len(values) - 1) * fraction
    lo = math.floor(point)
    return round(values[lo] + (point-lo) * (values[math.ceil(point)]-values[lo]), 2)


def summary(rows, *, timing=False):
    def timed(k, limit):
        return sum(r["success"] for r in rows if r[k] is not None and r[k] <= limit)

    counts = {k: sum(r[k] for r in rows) for k in FLAGS}
    counts.update(
        n=len(rows),
        gains=sum(r["success"] > r["reference_success"] for r in rows),
        losses=sum(r["success"] < r["reference_success"] for r in rows),
        no_motion=sum(r["motion_ms"] is None for r in rows),
        no_progress=sum(r["progress_ms"] is None for r in rows),
        hold_only_motion=sum(r["no_command"] and r["motion_ms"] is not None for r in rows),
        view_only=sum(not r["no_command"] and r["progress_ms"] is None for r in rows),
        motion_100ms_success=timed("motion_ms", 100),
        progress_100ms_success=timed("progress_ms", 100),
        full_20s_success=timed("full_s", 20),
    )
    if timing:
        counts.update(motion_p95_ms=percentile((x["motion_ms"] for x in rows), .95),
                      progress_p95_ms=percentile((x["progress_ms"] for x in rows), .95),
                      full_median_s=percentile((x["full_s"] for x in rows), .5))
    return counts


def validate(raw, jobs, reference, checkpoint):
    """Join ordered jobs to the development panel and to the untouched earlier attempt log."""
    require(len(raw) == len(jobs) == len(reference) == 280 and len(checkpoint) == 263,
            "Incomplete or duplicated roster")
    rows = []
    seen = set()
    for i, (source, job, ref) in enumerate(zip(raw, jobs, reference), 1):
        r = parse(source)
        require(r["position"] == i and job == dict(variant="plus", **{
            k: r[k] for k in ("suite", "task", "episode", "seed")}), "Wrong job or order")
        uid = hashlib.sha256(json.dumps(job, sort_keys=True).encode()).hexdigest()[:16]
        require(uid not in seen and ref["uid"] == uid and ref["group"] == "dev", "Reference mismatch")
        seen.add(uid)
        require(all(str(r[k]) == ref[k] for k in ("suite", "task", "episode", "seed", "change"))
                and str(r["reference_success"]) == ref["success"], "Wrong reference outcome or stratum")
        require(r["segment"] == ("initial" if i <= 262 else "continuation"), "Wrong segment")
        if i in (1, 263):
            require(r["cold"] == 1, "Missing segment startup")
        if i <= 263:
            before = checkpoint[i-1]
            require(before["uid"] == uid and all(before[k] == r[k] for k in ("suite", "change")),
                    "Checkpoint job mismatch")
            require(before["status"] == r["checkpoint_status"] ==
                    ("scored" if i <= 262 else "technical_error"), "Checkpoint status mismatch")
            if i <= 262:
                require(before["success"] == str(r["success"]), "Prior verdict changed")
                for k in ("motion_ms", "progress_ms"):
                    require((before[k] == "") if r[k] is None else
                            (before[k] != "" and float(before[k]) == round(r[k], 5)),
                            "Prior clock changed")
            else:
                require(all(before[k] == "" for k in ("success", "motion_ms", "progress_ms")),
                        "The interrupted attempt must remain unscored")
        else:
            require(r["checkpoint_status"] == "not_in_checkpoint", "Invented earlier attempt")
        rows.append(r)
    require(Counter((r["change"], r["suite"]) for r in rows) ==
            Counter({(k, suite): 10 for k in CHANGES for suite in BUDGETS}), "Unbalanced coverage")
    return rows


def verify(root: Path):
    """Return counts over unique jobs and latency distributions within each device segment."""
    root = Path(root)
    jobs = [json.loads(line) for line in checked(root, ROSTER).splitlines()]
    dev = [r for r in table(root, PANELS) if r["group"] == "dev"]
    history = table(root, JOINT)
    rows = validate(table(root, COMPLETION), jobs, dev, history)
    total = summary(rows)
    require(tuple(total[k] for k in ("n", "success", "reference_success", "gains", "losses",
                                      "no_motion", "no_command", "no_progress", "hold_only_motion",
                                      "view_only", "motion_100ms_success", "progress_100ms_success",
                                      "full_20s_success", "called", "used")) ==
            (280, 164, 227, 2, 65, 39, 45, 65, 6, 20, 68, 30, 112, 280, 76), "Total mismatch")
    segments = {}
    for name, target in (("initial", (262, 151, 2, 36, 444.88, 1759.68)),
                         ("continuation", (18, 13, 8, 3, 592.20, 1129.34))):
        part = [r for r in rows if r["segment"] == name]
        m = summary(part, timing=True)
        require(tuple(m[k] for k in ("n", "success", "cold", "no_motion", "motion_p95_ms",
                                      "progress_p95_ms")) == target, "Segment mismatch")
        m["by_start"] = {label: summary([r for r in part if r["cold"] == cold], timing=True)
                         for label, cold in (("cold", 1), ("warm", 0))}
        segments[name] = m
    return dict(total=total, segments=segments,
                checkpoint=dict(Counter(row["status"] for row in history)),
                by_change={k: summary([r for r in rows if r["change"] == k]) for k in CHANGES})


if __name__ == "__main__":
    print(json.dumps(verify(ROOT), indent=2, allow_nan=False))
