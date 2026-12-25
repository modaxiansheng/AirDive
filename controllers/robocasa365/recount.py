"""Recompute the RoboCasa365 score from outcomes.csv. Python standard library only: python3 -I recount.py"""
import csv
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent


def wilson(wins, n, z=1.959964):
    p, d = wins / n, 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return 100 * (centre - half), 100 * (centre + half)


starts = json.loads((HERE / "rt/target250.json").read_text())
with open(HERE / "outcomes.csv", newline="") as f:
    rows = list(csv.DictReader(f))

# Every listed start has exactly one row, in the same order.
assert len(starts) == len(rows) == len({r["uid"] for r in rows}) == 250
for i, (q, r) in enumerate(zip(starts, rows)):
    job = q["job"]
    uid = hashlib.sha256(json.dumps(job, sort_keys=True).encode()).hexdigest()[:16]
    assert r["index"] == str(i) and r["uid"] == q["uid"] == uid
    assert (r["task"], r["seed"]) == (job["task"], str(job["seed"])) and r["success"] in "01"

want = {"atomic": (18, 62, 90), "composite": (32, 20, 160)}
for kind, (tasks, wins, n) in want.items():
    part = [r for r in rows if r["kind"] == kind]
    per_task = Counter(r["task"] for r in part)
    got = sum(int(r["success"]) for r in part)
    lo, hi = wilson(got, len(part))
    print(f"{kind}: {got}/{len(part)} = {100 * got / len(part):.2f}% (Wilson 95% {lo:.2f}-{hi:.2f}), "
          f"{len(per_task)} tasks, {sum(r['part'] == '(refused)' for r in part)} starts without a skill")
    assert (len(per_task), got, len(part)) == (tasks, wins, n) and set(per_task.values()) == {5}
print("matches the reported 62/90 and 20/160")
