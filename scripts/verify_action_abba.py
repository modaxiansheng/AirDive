"""Check the exported LIBERO Goal 5 development trials and recompute ABBA summaries.

A waits for the ranking reply. B checks readiness once and uses a fixed order
when pending. Both issue one live request. Event times start at policy entry.
The full_s duration includes environment creation and reset. Motion is the first
1 mm displacement from the initial pose. Progress uses feedback showing a 1 mm gain
towards an active task waypoint. The CSV supports aggregate checks only.
"""
import csv
import hashlib
import json
import math
import re
from pathlib import Path
from statistics import median

SOURCE = Path(__file__).resolve().parents[1] / "results" / "first-action-abba.csv"
PIN = "9c0ab5d8fa8bf9a32e083c896a8333fe82a4ad6fad44f07c66c83c4be2e6baf0"
EPISODES = (0, 8, 9, 10, 11, 12)
FLAGS = ("cold", "native", "ranked", "motion_while_holding")
COUNTS = ("block", "ordinal", "task", "episode", "seed", "steps", "calls", "holds")
TIMES = ("task_command_ms", "first_motion_ms", "task_progress_ms",
         "model_ms", "request_ms", "policy_s", "full_s")
HASHES = ("record_sha256", "input_sha256", "score_sha256", "first_target_sha256",
          "first_task_command_sha256", "nonhold_sha256")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_rows(path=SOURCE):
    data = path.read_bytes()
    require(hashlib.sha256(data).hexdigest() == PIN, "unexpected ABBA export")
    rows = list(csv.DictReader(data.decode("ascii").splitlines()))
    for row in rows:
        for key in FLAGS + COUNTS:
            row[key] = int(row[key])
        for key in TIMES + ("ready_ms", "decision_ms", "checked_ms"):
            row[key] = None if row[key] == "" else float(row[key])
    return rows


def validate(rows):
    require(len(rows) == 24, "expected six blocks of four trials")
    require(len({r["record_sha256"] for r in rows}) == 24, "duplicate trial")
    for index, r in enumerate(rows):
        block, ordinal = divmod(index, 4)
        arm = "ABBA"[ordinal]
        require(all(type(r[k]) is int for k in FLAGS + COUNTS)
                and all(r[k] in (0, 1) for k in FLAGS), "flags and counts")
        require((r["block"], r["ordinal"], r["arm"]) == (block, ordinal, arm), "order")
        require((r["suite"], r["task"], r["seed"], r["episode"]) ==
                ("libero_goal", 5, 2026, EPISODES[block]), "start")
        require(all(re.fullmatch("[0-9a-f]{64}", r[k]) for k in HASHES), "digest")
        require(r["calls"] == 1 and r["cold"] == (index == 0)
                and 0 <= r["holds"] < r["steps"] <= 300, "budget or request")
        require(all(math.isfinite(r[k]) and r[k] > 0
                    for k in TIMES + ("ready_ms", "decision_ms")), "time")
        require(r["model_ms"] <= r["request_ms"] <= r["ready_ms"] <= 1000 * r["policy_s"]
                and r["policy_s"] <= r["full_s"], "model or policy clock")
        require(r["decision_ms"] <= r["task_command_ms"] <= r["task_progress_ms"]
                <= 1000 * r["policy_s"] and r["task_command_ms"] <= r["first_motion_ms"]
                <= 1000 * r["policy_s"] and not r["motion_while_holding"], "action clock")
        if arm == "A":
            require(r["decision"] == "ranked" and r["ranked"] and r["checked_ms"] is None
                    and r["decision_ms"] >= r["ready_ms"], "wait branch")
        else:
            require(r["decision"] == "fixed_pending" and not r["ranked"] and not r["holds"]
                    and r["checked_ms"] is not None and 0 <= r["checked_ms"] <= r["decision_ms"]
                    and r["dispatch_order"] == "groceries>bowls>fixtures>compound", "pending branch")
        require(r["selected"] in r["dispatch_order"].split(">"), "selected skill")
    blocks = [rows[k:k + 4] for k in range(0, len(rows), 4)]
    require(len({r["input_sha256"] for r in rows}) == len(blocks) and
            all(len({r["input_sha256"] for r in b}) == 1 for b in blocks), "input mismatch")
    return blocks


def summarize(blocks):
    out = {"starts": len(blocks), "trials": 4 * len(blocks)}
    for arm in "AB":
        rows = [r for b in blocks for r in b if r["arm"] == arm]
        counts = {k: sum(r[k] for r in rows) for k in ("native", "holds", "ranked", "calls")}
        for name, key in (("motion", "first_motion_ms"), ("progress", "task_progress_ms")):
            counts[name + "_success_by_100ms"] = sum(r["native"] and r[key] <= 100 for r in rows)
        out[arm] = dict(counts, trials=len(rows))
    out["matching_blocks"] = {
        k: sum(len({r[k] for r in b}) == 1 for b in blocks)
        for k in HASHES[1:] + ("dispatch_order", "selected", "native")
    }
    paired = {}
    for k in TIMES:
        a = [(g[0][k] + g[3][k]) / 2 for g in blocks]
        b = [(g[1][k] + g[2][k]) / 2 for g in blocks]
        changes = [right - left for left, right in zip(a, b)]
        paired[k] = dict(A=median(a), B=median(b), B_minus_A=median(changes),
                         faster_B=sum(v < 0 for v in changes))
    out["medians_of_block_means"] = paired
    return out


def report(path=SOURCE):
    blocks = validate(read_rows(path))
    return {"all": summarize(blocks), "warm": summarize(blocks[1:])}


if __name__ == "__main__":
    print(json.dumps(report(), indent=2, allow_nan=False))
