"""Recount all evaluated starts in the historical coverage table using Python 3.10+."""
import argparse
import csv
from collections import Counter, defaultdict
from fractions import Fraction
from itertools import product
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SUITES = ("libero_10", "libero_goal", "libero_object", "libero_spatial")
BENCH = "results/final/"


def require(test, reason):
    if not test:
        raise ValueError(reason)


def read(name):
    with (ROOT / name).open(newline="", encoding="utf8") as stream:
        rows = list(csv.DictReader(stream))
    require(rows and all(None not in r and None not in r.values() for r in rows), name)
    return rows


def index(name, *cols):
    rows = read(name)
    by_id = {tuple(r[k] for k in cols): r for r in rows}
    require(len(by_id) == len(rows) and all(all(k) for k in by_id), f"missing or repeated key in {name}")
    return by_id


def groups(rows, *keys):
    by = defaultdict(list)
    for row in rows:
        by[tuple(row[k] for k in keys)].append(row)
    return by


def wins(rows, field="success"):
    values = [r[field] for r in rows]
    require(set(values) <= {"0", "1"}, f"invalid flag in {field}")
    return values.count("1")


def grid(*axes):
    return set(product(*(map(str, range(c)) if isinstance(c, int) else c for c in axes)))


def recount():
    computed = {}

    def add(name, count, total, *, score=None, gaps=0, note=""):
        raw = Fraction(count * 100, total)
        official = score if score is not None else raw
        computed[name] = dict(benchmark=name, successes=count, starts=total,
                              score=f"{float(official):.2f}", pooled=f"{float(raw):.2f}",
                              unresolved_or_interrupted=gaps, note=note)

    base = index("results/base-paired.csv", "suite", "task", "episode")
    require(base.keys() == grid(SUITES, 10, 50), "LIBERO grid")
    add("LIBERO", wins(base.values(), "joint_success"), len(base), note="joint column")
    axes = ("lan", "task", "swap", "object")
    pro = index("results/checkpoint/pro-joint.csv", "family", "axis", "task", "episode")
    require(pro.keys() == grid(SUITES, axes, 10, 50), "PRO grid")
    add("LIBERO-PRO", wins(pro.values()), len(pro), note="four change types")
    ninety = index("experiments/coverage/libero90.csv", "task", "start")
    require(ninety.keys() == grid(90, 50), "LIBERO-90 grid")
    add("LIBERO-90", wins(ninety.values()), len(ninety), note="final program")

    plan = index("controllers/libero_plus/data/episodes.csv", "uid")
    outcome = index("controllers/libero_plus/data/outcomes.csv", "uid")
    require(plan.keys() == outcome.keys() and len(plan) == 10030, "Plus plan/outcome mismatch")
    require(len(groups(plan.values(), "suite", "task")) == len(plan), "repeated Plus variant")
    require(len(groups(plan.values(), "suite", "base_task")) == 40, "Plus tasks")
    splits = groups(plan.values(), "suite", "perturbation")
    ref = index(BENCH + "libero-plus.csv", "suite", "perturbation")
    require(splits.keys() == ref.keys() and len(splits) == 28, "Plus suite by change")
    for key, batch in splits.items():
        n = wins(outcome[r["uid"],] for r in batch)
        require((len(batch), n) == (int(ref[key]["variants"]), int(ref[key]["successes"])), str(key))
    add("LIBERO-Plus", wins(outcome.values()), len(outcome), note="one run per variant")

    twin = index("controllers/robotwin/results/episodes.csv", "task", "episode")
    interrupted = {r["slot"] for r in twin.values() if r["status"] == "interrupted"}
    require({r["slot"] for r in twin.values()} == {f"P{i:03d}" for i in range(250)}
            and interrupted == {"P074", "P225"}, "RoboTwin slots")
    by_task = groups(twin.values(), "task")
    ref = index(BENCH + "robotwin.csv", "task")
    require(len(by_task) == len(ref) == 50, "RoboTwin task count")
    for (task,), batch in by_task.items():
        row = ref[task.replace("_", " "),]
        require(all(r["status"] == "native" or (r["status"], r["success"]) == ("interrupted", "0")
                    for r in batch), task)
        require((len(batch), wins(batch), wins(batch, "success_rt763merge"))
                == (5, int(row["wins"]), int(row["wins_before"])), task)
    add("RoboTwin 2.0", wins(twin.values()), len(twin), gaps=len(interrupted),
        note="public randomized starts, interruptions score zero")

    casa = index("controllers/robocasa365/outcomes.csv", "task", "seed")
    require(len(casa) == 250, "RoboCasa Target50")
    for (task,), batch in groups(casa.values(), "task").items():
        seeds = {"1", "2", "3", "5", "6" if task == "CoffeeSetupMug" else "4"}
        require({r["seed"] for r in batch} == seeds and len({r["kind"] for r in batch}) == 1, task)
    for kind, n in (("atomic", 90), ("composite", 160)):
        batch = [r for r in casa.values() if r["kind"] == kind]
        require(len(batch) == n, kind)
        add(f"RoboCasa365 {kind}", wins(batch), len(batch), note="Target50")

    roster = index("controllers/robodojo/inputs/roster6300.csv", "uid")
    dojo = index("controllers/robodojo/outcomes.csv", "uid")
    require(dojo.keys() == roster.keys() and len(dojo) == 6300, "RoboDojo slots")
    require(len(groups(roster.values(), "merged")) == 42 and
            len(groups(roster.values(), "task")) == 54, "RoboDojo tasks and configurations")
    for uid, r in dojo.items():
        a = roster[uid]
        require((r["task"], r["seed"], r["layout"], r["capability"], r["weight"])
                == (a["task"], a["seed"], a["episode"], a["dimension"], a["weight"]), str(uid))
        require((r["status"], r["success"]) in {("scored", "0"), ("scored", "1"), ("unresolved", "")},
                str(uid))
    caps = groups(dojo.values(), "capability")
    ref = index(BENCH + "robodojo.csv", "capability")
    require(caps.keys() == ref.keys() and len(caps) == 5, "RoboDojo capabilities")
    ratios = []
    for key, batch in caps.items():
        n = Counter(r["success"] for r in batch)
        require((len(batch), n["1"], n["0"], n[""]) ==
                tuple(int(ref[key][k]) for k in ("starts", "successes", "failures", "unresolved")), str(key))
        ratios.append(Fraction(n["1"], len(batch)))
    total = Counter(r["success"] for r in dojo.values())
    add("RoboDojo", total["1"], len(dojo), gaps=total[""], score=100 * sum(ratios) / len(ratios),
        note="equal mean of five rates, unresolved slots score zero")

    # Only now compare the computed totals with the historical table.
    table = index(BENCH + "scores.csv", "benchmark")
    require(set(computed) == {name for name, in table}, "coverage table rows")
    for name, row in computed.items():
        for col in ("successes", "starts", "score"):
            require(str(row[col]) == table[name,][col], f"{name} {col} differs")
    return list(computed.values())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tsv", type=Path)
    args = parser.parse_args()
    rows = recount()
    print("Seven historical benchmarks, RoboCasa365 split by task type")
    for r in rows:
        print(f"  {r['benchmark']:24} {r['successes']:5}/{r['starts']:<5}  "
              f"{r['score']:>5}%   {r['note']}")
    if args.tsv:
        with args.tsv.open("x", encoding="utf8", newline="") as f:
            writer = csv.DictWriter(f, rows[0].keys(), delimiter="\t", lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
