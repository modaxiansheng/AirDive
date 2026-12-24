"""Recompute every published score in this folder from its counts."""
import csv
from pathlib import Path

HERE = Path(__file__).resolve().parent


def read(name):
    with open(HERE / name, newline="", encoding="utf8") as f:
        return list(csv.DictReader(f))


def total(rows, key):
    return sum(int(r[key]) for r in rows)


scores = {r["benchmark"]: r for r in read("scores.csv")}
for name, row in scores.items():
    if name != "RoboDojo":
        assert f"{100 * int(row['successes']) / int(row['starts']):.2f}" == row["score"], name

plus = read("libero-plus.csv")
assert [total(plus, k) for k in ("successes", "variants")] == [9446, 10030]

twin = read("robotwin.csv")
assert len(twin) == 50 and total(twin, "wins") == 188 and total(twin, "wins_before") == 151

dojo = read("robodojo.csv")
for r in dojo:
    assert int(r["starts"]) == sum(int(r[k]) for k in ("successes", "failures", "unresolved"))
assert total(dojo, "starts") == 6300 and total(dojo, "unresolved") == 118
mean = sum(int(r["successes"]) / int(r["starts"]) for r in dojo) / len(dojo)
assert f"{100 * mean:.2f}" == scores["RoboDojo"]["score"]

updates = read("updates.csv")
for r in updates:
    assert int(r["before"]) + int(r["gained"]) - int(r["lost"]) == int(r["after"])
print("All scores match their counts.")
print(f"Updates: {total(updates, 'gained')} gained, {total(updates, 'lost')} lost on {total(updates, 'matched_starts')} matched starts.")
