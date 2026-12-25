"""Recompute the LIBERO-Plus score from the per-episode table. Standard library only: python3 recount.py"""
import csv, hashlib, json, math
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent


def read(name):
    with open(HERE/"data"/name, newline="", encoding="utf8") as f:
        return list(csv.DictReader(f))


episodes, outcomes = read("episodes.csv"), {r["uid"]: r for r in read("outcomes.csv")}
assert len(episodes) == len(outcomes) == 10030 and {e["uid"] for e in episodes} == set(outcomes)
wins = defaultdict(lambda: [0, 0])
for i, e in enumerate(episodes):
    job = dict(episode=int(e["episode"]), seed=int(e["seed"]), suite=e["suite"], task=int(e["task"]), variant="plus")
    # The uid is a hash of the job, so it cannot be attached to another task.
    assert hashlib.sha256(json.dumps(job, sort_keys=True).encode()).hexdigest()[:16] == e["uid"] and int(e["order"]) == i
    o = outcomes[e["uid"]]
    assert o["success"] in "01" and 0 <= int(o["steps"]) <= int(e["step_limit"]) and o["attempt"] == "1"
    for key in ("total", "suite "+e["suite"], "perturbation "+e["perturbation"], "task "+e["suite"]+"/"+e["base_task"]):
        wins[key][0] += int(o["success"])
        wins[key][1] += 1
tasks = [v for k, v in wins.items() if k.startswith("task ")]
assert len(tasks) == 40
for key in sorted(k for k in wins if not k.startswith(("task ", "total"))):
    print(f"{key:28}{wins[key][0]:6}/{wins[key][1]:<6}{100*wins[key][0]/wins[key][1]:7.2f}%")
w, n = wins["total"]
p, z = w/n, 1.959964
mid, half = (p+z*z/2/n)/(1+z*z/n), z*math.sqrt(p*(1-p)/n+z*z/4/n/n)/(1+z*z/n)
print(f"{'mean over 40 base tasks':41}{100*sum(a/b for a, b in tasks)/40:7.2f}%")
print(f"total {w}/{n} = {100*p:.2f}%, 95% Wilson interval {100*(mid-half):.2f} to {100*(mid+half):.2f} (episodes treated as independent)")
assert (w, n) == (9446, 10030)
