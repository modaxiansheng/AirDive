"""Audit the published Goal 5 timing pilot. This command needs no simulator."""
import csv
import json
import math
from hashlib import sha256
from pathlib import Path
from statistics import median

from scripts.joint_libero import paired_roster
from scripts.paced_reuse import require

SOURCE = Path(__file__).resolve().parents[1] / "results" / "hold-recheck.csv"
PIN = "766e9f86658346391a4df9b6ff35b8be5d16bf23d5c78724c5b1b979d253eaee"
FLAGS = "cold native ranked motion_while_holding".split()
COUNTS = "episode steps calls holds repolls changed late missed".split()


def read_rows(path=SOURCE):
    require(sha256(path.read_bytes()).hexdigest() == PIN, "unexpected timing export")
    with path.open(encoding="ascii", newline="") as handle:
        rows = list(csv.DictReader(handle))
    require(len(rows) == len({r["record_sha"] for r in rows}) == 10, "expected ten distinct records")
    schedule = map(json.loads, paired_roster(hold=True).splitlines())
    for i, (row, entry) in enumerate(zip(rows, schedule, strict=True)):
        for name in FLAGS + COUNTS:
            row[name] = int(row[name])
        require(all(row[k] in (0, 1) for k in FLAGS), "invalid flag")
        for k in row:
            if k.endswith(("_ms", "_s")):
                if not row[k] and k in ("task_command_ms", "progress_ms"):
                    row[k] = None
                else:
                    row[k] = float(row[k])
                    require(math.isfinite(row[k]) and row[k] >= 0, "invalid time")
        arm = ("AB" if (i // 2) % 2 == 0 else "BA")[i % 2]
        require(row["arm"] == arm == entry["arm"] and row["slot"] == f"{i//2+1:02d}-{arm}", "order")
        expected = dict(episode=8 + i // 2, seed=2026, suite="libero_goal", variant="base", task=5)
        require(entry["job"] == expected and row["episode"] == expected["episode"], "start")
        require(entry["mode"] == "joint" and row["cold"] == (i == 0) and row["calls"] == 1, "worker")
        require(0 <= row["holds"] <= row["steps"] <= 300, "budget")
        require(0 <= row["changed"] <= row["repolls"] and (arm == "B" or row["repolls"] == 0), "polls")
        require(max(row["ready_ms"], row["first_motion_ms"]) <= 1000 * row["elapsed_s"], "wall time")
        if row["progress_ms"] is None:
            require(row["task_command_ms"] is None and row["holds"] == row["steps"] == 300, "exhaustion")
        else:
            require(row["task_command_ms"] <= row["progress_ms"] <= 1000 * row["elapsed_s"], "progress")
    return rows


def summarize(rows):
    out = dict(episodes=len(rows), solved=sum(r["native"] for r in rows),
               holds=sum(r["holds"] for r in rows), changed=sum(r["changed"] for r in rows),
               seconds_median=median(r["elapsed_s"] for r in rows))
    for k in ("first_motion_ms", "task_command_ms", "progress_ms"):
        available = [r for r in rows if r[k] is not None]
        out[k] = dict(observed=len(available), missing=len(rows) - len(available),
                      median=median(r[k] for r in available) if available else None,
                      solved_within_100ms=sum(r["native"] and r[k] <= 100 for r in available))
    return out


def report():
    rows = read_rows()
    groups = {"all": rows, "cold_first_pair": rows[:2], "both_warm": rows[2:]}
    answer = {key: {arm: summarize([r for r in group if r["arm"] == arm]) for arm in "AB"}
              for key, group in groups.items()}
    deltas = []
    for i in range(2, len(rows), 2):
        pair = {r["arm"]: r["progress_ms"] for r in rows[i:i+2]}
        if None not in pair.values():
            deltas.append(pair["B"] - pair["A"])
    answer["paired_progress_warm"] = dict(n=len(deltas), median_b_minus_a_ms=median(deltas))
    return answer


if __name__ == "__main__":
    print(json.dumps(report(), indent=2, allow_nan=False))
