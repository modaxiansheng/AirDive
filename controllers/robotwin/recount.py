"""Recompute the RoboTwin score from results/*.csv. Standard library only: python3 -IBS recount.py"""
import csv
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
NEW = {"strike", "fan", "mug", "sign", "scan", "drawer", "bins", "canpot", "shoes"}


def read(name):
    with open(HERE / "results" / name, newline="", encoding="utf8") as f:
        return list(csv.DictReader(f))


rows = read("episodes.csv")
jobs = json.loads((HERE / "rt764merge/rows250.json").read_text(encoding="utf8"))
assert len(rows) == 250 and {r["slot"] for r in rows} == set(jobs)
for r in rows:
    j = jobs[r["slot"]]["job"]
    assert (r["task"], int(r["seed"]), int(r["episode"])) == (j["task"], j["seed"], j["episode"])
    assert r["status"] == "native" or r["success"] == "0"

n, k = len(rows), sum(r["success"] == "1" for r in rows)
old = sum(r["success_rt763merge"] == "1" for r in rows)
z, p = 1.959964, k / n
mid, half = p + z * z / (2 * n), z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
low, high = ((mid + s * half) / (1 + z * z / n) for s in (-1, 1))
print(f"rt764merge: {k}/{n} = {100 * k / n:.2f}%, 95% Wilson interval {100 * low:.1f} to {100 * high:.1f}%")

gained = sum(r["success"] > r["success_rt763merge"] for r in rows)
lost = sum(r["success"] < r["success_rt763merge"] for r in rows)
print(f"rt763merge before it: {old}/{n}; {gained} gained, {lost} lost")

by_task = {}
for r in rows:
    by_task.setdefault(r["task"], []).append(int(r["success"]))
assert len(by_task) == 50 and all(len(v) == 5 for v in by_task.values())
native = sum(r["status"] == "native" for r in rows)
print(f"50 tasks with 5 starts each; {native} judged by the simulator, {n - native} interrupted and counted as losses")

skill = sum(r["success"] == "1" and bool(NEW & set(r["parts_acted"].split())) for r in rows)
won = {r["slot"] for r in rows if r["success"] == "1"}
probed = [r["slot"] for r in read("probing.csv") if r["slot"] in ("P005", "P006", "P206", "P209")]
assert set(probed) <= won
print(f"without the {skill} wins of the nine new skills: {k - skill}; without {len(probed)} wins found by probing: {k - len(probed)}")

ms = sorted(float(r["first_motion_ms"]) for r in rows if r["first_motion_ms"])
print(f"first motion over the {len(ms)} starts that moved: P50 {ms[len(ms) // 2]:.0f} ms, "
      f"P95 {ms[math.ceil(.95 * len(ms)) - 1]:.0f} ms, maximum {ms[-1]:.0f} ms; {native - len(ms)} judged starts never moved")

for group in ("diagnosed", "guard", "fresh"):
    g = [r for r in read("trial.csv") if r["group"] == group]
    print(f"paired trial, {group}: {sum(r['success'] == '1' for r in g)} of {len(g)}, "
          f"rt763merge {sum(r['success_rt763merge'] == '1' for r in g)}")
assert (k, old, gained, lost) == (188, 151, 39, 2)
