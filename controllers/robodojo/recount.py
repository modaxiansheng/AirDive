#!/usr/bin/env python3
"""Recompute the RoboDojo score from outcomes.csv. Standard library only."""
import csv
from collections import Counter
from pathlib import Path

here = Path(__file__).resolve().parent
with (here / "outcomes.csv").open(newline="") as f:
    rows = list(csv.DictReader(f))
with (here / "inputs/roster6300.csv").open(newline="") as f:
    roster = {r["uid"]: (r["task"], r["seed"], r["episode"], r["dimension"], r["weight"])
              for r in csv.DictReader(f)}

assert len(rows) == len(roster) == 6300
for r in rows:
    assert roster.pop(r["uid"]) == (r["task"], r["seed"], r["layout"], r["capability"], r["weight"])
    assert (r["status"], r["success"]) in {("scored", "0"), ("scored", "1"), ("unresolved", "")}


def score(rows, unresolved_wins=False):
    starts = Counter(r["capability"] for r in rows)
    wins = Counter(r["capability"] for r in rows
                   if r["success"] == "1" or (unresolved_wins and r["status"] == "unresolved"))
    assert len(starts) == 5
    return 100 * sum(wins[c] / starts[c] for c in starts) / 5


print(f"{'capability':16}{'starts':>7}{'wins':>6}{'losses':>8}{'unresolved':>12}{'%':>8}")
for cap in sorted({r["capability"] for r in rows}):
    part = [r for r in rows if r["capability"] == cap]
    n = Counter(r["success"] for r in part)
    print(f"{cap:16}{len(part):7}{n['1']:6}{n['0']:8}{n['']:12}{100 * n['1'] / len(part):8.2f}")
n = Counter(r["success"] for r in rows)
print(f"{'all starts':16}{len(rows):7}{n['1']:6}{n['0']:8}{n['']:12}{100 * n['1'] / len(rows):8.2f}")
print(f"\nMean of the five capabilities, unresolved starts as failures: {score(rows):.2f}%")
print(f"Same, unresolved starts as successes (upper bound):           {score(rows, True):.2f}%")
print("By seed: " + ", ".join(
    f"{s}: {score([r for r in rows if r['seed'] == s]):.2f}%" for s in "012"))
print("Starts scored on a reserve layout: "
      f"{sum(r['status'] == 'scored' and r['scored_layout'] != r['layout'] for r in rows)}")
assert (n["1"], n["0"], n[""]) == (3844, 2338, 118) and f"{score(rows):.2f}" == "62.29"
