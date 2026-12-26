"""python3 recount.py [episodes.csv.gz] : recomputes the published numbers of the learned-policy study from the outcome of every episode.
Standard library, a few seconds. It shares no code with run/analysis.py, which fixed the analysis before the first counted episode.
Units: successes per 100 requests. Intervals resample the 27 tasks with the schedules held fixed. They use the 10,000 draws of the published analysis:
../five_policies/rng.py gives NumPy's random numbers in plain Python. The post hoc Task/Position and first/overhead intervals
use multinomial draws on sorted tasks from the separate review analysis."""
import argparse, csv, gzip, random, runpy, sys
from fractions import Fraction as F
from itertools import permutations
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "five_policies"))
from rng import Generator

POLICIES = ("Geometry", "Pi0.5", "OpenVLA-OFT")
LEARNED = POLICIES[1:]
SLOTS = 7                       # tasks that receive the step, about a quarter of the 27
if not __debug__:
    raise RuntimeError("Verification requires Python assertions. Run without -O.")
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("episodes", type=Path, nargs="?", default=Path(__file__).with_name("episodes.csv.gz"))
parser.add_argument("--tsv", type=Path, help="save counts and estimates")
args = parser.parse_args()
path = args.episodes
results = []


def record(metric, unit, estimate, lower="", upper=""):
    results.append((metric, unit, estimate, lower, upper))


with gzip.open(path, "rt", newline="", encoding="utf8") as f:
    rows = list(csv.DictReader(f))
assert len(rows) == len({r["eid"] for r in rows}) == 7440
# Regenerate the frozen plan, including paired policy seeds and the repeat and split subsets.
plan = runpy.run_path(str(Path(__file__).parent / "run" / "make_list.py"))
scheduled = plan["build"]()
plan["check"](scheduled)
expected = {r["eid"]: r for r in scheduled}
for r in rows:
    fields = expected[r["eid"]]
    assert all(r[k] == str(v) for k, v in fields.items() if k != "variant"), r["eid"]
    assert r["success"] in ("0", "1") and 0 < int(r["steps"]) <= int(r["limit"]), r["eid"]
for purpose, n in plan["PARTS"].items():
    count = sum(r["purpose"] == purpose for r in rows)
    assert count == n
    record("episodes: " + purpose, "episodes", count)

y, first, again, starts = {}, {}, {}, {}
for r in rows:
    p, t, s, b = r["policy"], (r["suite"], int(r["task"])), int(r["start"]), r["branch"]
    if r["purpose"] in ("main", "control"):
        y[p, t, s, b] = int(r["success"])
        starts.setdefault((r["half"], t), set()).add(s)
    elif r["purpose"] == "split":
        first[p, t, s] = int(r["success"])
    else:
        again.setdefault((p, b, t, s), []).append(int(r["success"]))
tasks = sorted({t for _, t in starts})
cal, held = ({t: sorted(starts[h, t]) for t in tasks} for h in ("calibration", "heldout"))
assert len(tasks) == 27 and all(len(cal[t]) == 12 and len(held[t]) == 18 and not set(cal[t]) & set(held[t]) for t in tasks)


def net(p, t, S):
    """Rescued minus broken successes of the step on these starts."""
    return sum(y[p, t, s, "look"] - y[p, t, s, "initial"] for s in S)


def schedule(p):
    """The SLOTS tasks with the highest positive calibration count. Ties across the last place would share it equally."""
    count, out, left = {t: net(p, t, cal[t]) for t in tasks}, dict.fromkeys(tasks, F(0)), F(SLOTS)
    for v in sorted({c for c in count.values() if c > 0}, reverse=True):
        group = [t for t in tasks if count[t] == v]
        share = min(F(1), left / len(group))
        out.update(dict.fromkeys(group, share))
        left -= share * len(group)
        if not left: break
    return out


S = {p: schedule(p) for p in POLICIES + ("GeometryFB",)}
gain = {p: {t: F(net(p, t, held[t]), 18) for t in tasks} for p in S}
value = lambda p: {t: gain[p][t] * (S[p][t] - F(SLOTS, 27)) for t in tasks}
loss = lambda a, b, g=gain: {t: g[b][t] * (S[b][t] - S[a][t]) for t in tasks}
mean = lambda maps: {t: sum(m[t] for m in maps) / len(maps) for t in tasks}


# the published analysis numbers the tasks in this order
ORDER = [(f"libero_{s}", t) for s, n in (("spatial_swap", range(10)), ("spatial_task", range(10)), ("object_swap", (0, 1, 7)), ("object_task", (0, 1, 2, 7))) for t in n]
assert sorted(ORDER) == tasks
DRAWS = {}


def draws(k, method):
    """10,000 vectors of task multiplicities. Each analysis uses its archived stream."""
    if (k, method) not in DRAWS:
        if method == "review":
            rng = Generator(7 if k == 27 else 5)
            out = [rng.task_counts(k) for _ in range(10_000)]
        else:
            rng = random.Random(1) if method == "scene" else Generator(20261227)
            out = []
            for _ in range(10_000):
                c = [0] * k
                for i in rng.choices(range(k), k=k) if method == "scene" else rng.integers(k, k):
                    c[i] += 1
                out.append(c)
        DRAWS[k, method] = out
    return DRAWS[k, method]


def percentile(x, q):
    k = (len(x) - 1) * q / 100
    i = int(k)
    return x[i] + (k - i) * (x[min(i + 1, len(x) - 1)] - x[i])


def show(label, x, groups=None, expect=None, part=None, method="main"):
    # The review resampled *within* each Task or Position subset.
    order = part if part is not None else (ORDER if method == "main" else tasks)
    units = groups or [[t] for t in order]
    size, total = [len(g) for g in units], [float(sum(x[t] for t in g)) for g in units]
    out = []
    for c in draws(len(units), method):
        n = sum(a * b for a, b in zip(c, size))
        out.append(100 * sum(a * b for a, b in zip(c, total)) / n)
    out.sort()
    point, low, high = 100 * sum(total) / sum(size), percentile(out, 2.5), percentile(out, 97.5)
    got = f"{point:.2f} [{low:.1f}, {high:.1f}]".replace("-0.0", "0.0")
    print(f"  {label:<44}{got:>22}")
    assert got == expect, (label, got, expect)
    record(label, "per 100 requests", f"{point:.5f}", f"{low:.5f}", f"{high:.5f}")


print("7,440 episodes verified against the generated plan: 4,860 main, 1,620 controls, 240 split, 720 repeats.")
print("Held-out starts, 486 per policy: never, always, rescued, broken, tasks chosen")
for p, want in (("Geometry", (332, 371, 47, 8, 5)), ("Pi0.5", (281, 347, 121, 55, 7)), ("OpenVLA-OFT", (98, 176, 112, 34, 7))):
    pair = [(y[p, t, s, "initial"], y[p, t, s, "look"]) for t in tasks for s in held[t]]
    got = (sum(a for a, _ in pair), sum(b for _, b in pair), sum(b > a for a, b in pair), sum(b < a for a, b in pair), int(sum(S[p].values())))
    print(f"  {p:<14}", *got); assert got == want

    for name, value_count in zip(("never", "always", "rescued", "broken", "chosen"), got):
        record(p + ": " + name, "tasks" if name == "chosen" else "held-out starts", value_count)

print("Value of the own schedule over an even spread, per 100 requests")
show("all three policies", mean([value(p) for p in POLICIES]), expect="11.90 [6.9, 17.4]")
for p, e in zip(POLICIES, ("5.53 [-0.3, 13.8]", "16.85 [7.6, 27.3]", "13.33 [4.9, 23.0]")): show(p, value(p), expect=e)

print("Loss from a borrowed schedule")
pairs = list(permutations(POLICIES, 2)); both = list(permutations(LEARNED, 2))
between = mean([loss(*k) for k in both])
show("all six exchanges", mean([loss(*k) for k in pairs]), expect="12.69 [7.6, 17.8]")
show("between the two learned policies", between, expect="13.89 [6.8, 21.4]")
for (a, b), e in zip(pairs, ("22.63 [10.5, 36.4]", "14.20 [3.3, 27.2]", "3.91 [-0.6, 11.9]", "10.70 [0.8, 22.6]", "7.61 [-0.2, 18.7]", "17.08 [6.0, 29.4]")): show(f"{a} -> {b}", loss(a, b), expect=e)
show("borrowed schedule minus an even spread", mean([{t: gain[b][t] * (S[a][t] - F(SLOTS, 27)) for t in tasks} for a, b in pairs]), expect="-0.78 [-3.0, 1.6]", method="scene")
scenes = {}
for t in tasks: scenes.setdefault((t[0].rsplit("_", 1)[0], t[1]), []).append(t)
assert len(scenes) == 14
show("learned policies, resampling the 14 scenes", between, list(scenes.values()), "13.89 [7.5, 21.1]", method="scene")
print("  leaving out any one task leaves at least", f"{min(float(100 * (sum(between.values()) - between[t]) / 26) for t in tasks):.1f}")
for word, name in (("task", "Task variants (14)"), ("swap", "Position variants (13)")):
    part = [t for t in tasks if t[0].endswith(word)]
    show("learned policies, " + name, between, None, {"task": "24.60 [13.5, 35.5]", "swap": "2.35 [0.0, 7.1]"}[word], part, method="review")
    print(f"    points of the 13.9: {float(100 * sum(between[t] for t in part) / 27):.1f}")

print("The step without a new image, 120 held-out starts per learned policy: none, first image, overhead image")
total = [0, 0, 0]
for p, want in (("Pi0.5", (68, 81, 81)), ("OpenVLA-OFT", (23, 43, 48))):
    k = [(t, s) for q, t, s in first if q == p]; assert len(k) == 120
    got = (sum(y[p, t, s, "initial"] for t, s in k), sum(first[p, t, s] for t, s in k), sum(y[p, t, s, "look"] for t, s in k))
    print(f"  {p:<14}", *got); assert got == want
    total = [a + b for a, b in zip(total, got)]
    for name, n in zip(("no step", "first image", "overhead"), got):
        record(p + " split: " + name, "successes / 120", n)
print("  both          ", *total)
for name, n in zip(("no step", "first image", "overhead"), total):
    record("both split: " + name, "successes / 240", n)
for name, new, e in (("loss, target from the first image", lambda p, t, s: first[p, t, s], "13.80 [6.1, 22.5]"), ("loss, target from the overhead image", lambda p, t, s: y[p, t, s, "look"], "15.19 [7.3, 24.0]")):
    g = {}
    for p in LEARNED:
        g[p] = {}
        for t in tasks:
            k = [s for q, u, s in first if (q, u) == (p, t)]
            g[p][t] = F(sum(new(p, t, s) - y[p, t, s, "initial"] for s in k), len(k))
    show(name, mean([loss(a, b, g) for a, b in both]), expect=e, method="review")

print("Outcomes that change between repeats of the same 60 starts (%): without and with the step")
for p, want in zip(POLICIES, ("0.0 0.0", "5.6 21.1", "5.6 14.4")):
    out = []
    for b in ("initial", "look"):
        z = [(y[p, t, s, b], *v) for (q, c, t, s), v in again.items() if (q, c) == (p, b)]; assert len(z) == 60
        out.append(100 * sum((a != c) + (a != d) + (c != d) for a, c, d in z) / 180)
    print(f"  {p:<14}{out[0]:.1f} {out[1]:.1f}"); assert f"{out[0]:.1f} {out[1]:.1f}" == want
    for name, val in zip(("no step", "step"), out):
        record(p + " repeat changes: " + name, "percent", f"{val:.5f}")
if args.tsv:
    with args.tsv.open("x", newline="", encoding="utf8") as f:
        w = csv.writer(f, delimiter="\t", lineterminator="\n")
        w.writerow(("metric", "unit", "estimate", "lower95", "upper95"))
        w.writerows(results)
print("Verified the reported counts, estimates and intervals above.")
