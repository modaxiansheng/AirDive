"""python3 recount.py [episodes.csv.gz] : recomputes the published numbers of the learned-policy study from the outcome of every episode.
Standard library, a few seconds. It shares no code with run/analysis.py, which fixed the analysis before the first counted episode.
Units: successes per 100 requests. Intervals resample the 27 tasks (10,000 draws, schedules held fixed), so their ends can differ from the paper by a few tenths."""
import csv, gzip, random, sys
from fractions import Fraction as F
from itertools import permutations
from pathlib import Path

POLICIES = ("Geometry", "Pi0.5", "OpenVLA-OFT")
LEARNED = POLICIES[1:]
SLOTS = 7                       # tasks that receive the step, about a quarter of the 27
path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).with_name("episodes.csv.gz")
with gzip.open(path, "rt", newline="", encoding="utf8") as f:
    rows = list(csv.DictReader(f))
assert len(rows) == len({r["eid"] for r in rows}) == 7440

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


def show(label, x, groups=None, expect=None):
    groups = groups or [[t] for t in tasks]
    rng, draws = random.Random(1), []
    size, total = [len(g) for g in groups], [float(sum(x[t] for t in g)) for g in groups]
    for _ in range(10_000):
        pick = rng.choices(range(len(groups)), k=len(groups))
        draws.append(100 * sum(total[i] for i in pick) / sum(size[i] for i in pick))
    draws.sort()
    est = float(100 * sum(sum(x[t] for t in g) for g in groups) / sum(size))
    print(f"  {label:<44}{est:7.2f}  [{draws[249]:.1f}, {draws[9749]:.1f}]")
    if expect is not None: assert f"{est:.2f}" == expect, (label, est)


print("Held-out starts, 486 per policy: never, always, rescued, broken, tasks chosen")
for p, want in (("Geometry", (332, 371, 47, 8, 5)), ("Pi0.5", (281, 347, 121, 55, 7)), ("OpenVLA-OFT", (98, 176, 112, 34, 7))):
    pair = [(y[p, t, s, "initial"], y[p, t, s, "look"]) for t in tasks for s in held[t]]
    got = (sum(a for a, _ in pair), sum(b for _, b in pair), sum(b > a for a, b in pair), sum(b < a for a, b in pair), int(sum(S[p].values())))
    print(f"  {p:<14}", *got); assert got == want

print("Value of the own schedule over an even spread, per 100 requests")
show("all three policies", mean([value(p) for p in POLICIES]), expect="11.90")
for p, e in zip(POLICIES, ("5.53", "16.85", "13.33")): show(p, value(p), expect=e)

print("Loss from a borrowed schedule")
pairs = list(permutations(POLICIES, 2)); both = list(permutations(LEARNED, 2))
between = mean([loss(*k) for k in both])
show("all six exchanges", mean([loss(*k) for k in pairs]), expect="12.69")
show("between the two learned policies", between, expect="13.89")
for (a, b), e in zip(pairs, ("22.63", "14.20", "3.91", "10.70", "7.61", "17.08")): show(f"{a} -> {b}", loss(a, b), expect=e)
show("borrowed schedule minus an even spread", mean([{t: gain[b][t] * (S[a][t] - F(SLOTS, 27)) for t in tasks} for a, b in pairs]), expect="-0.78")
scenes = {}
for t in tasks: scenes.setdefault((t[0].rsplit("_", 1)[0], t[1]), []).append(t)
assert len(scenes) == 14
show("learned policies, resampling the 14 scenes", between, list(scenes.values()))
print("  leaving out any one task leaves at least", f"{min(float(100 * (sum(between.values()) - between[t]) / 26) for t in tasks):.1f}")
for word, name in (("task", "Task variants (14)"), ("swap", "Position variants (13)")):
    part = [t for t in tasks if t[0].endswith(word)]
    show("learned policies, " + name, between, [[t] for t in part], {"task": "24.60", "swap": "2.35"}[word])
    print(f"    points of the 13.9: {float(100 * sum(between[t] for t in part) / 27):.1f}")

print("The step without a new image, 120 held-out starts per learned policy: none, first image, overhead image")
total = [0, 0, 0]
for p, want in (("Pi0.5", (68, 81, 81)), ("OpenVLA-OFT", (23, 43, 48))):
    k = [(t, s) for q, t, s in first if q == p]; assert len(k) == 120
    got = (sum(y[p, t, s, "initial"] for t, s in k), sum(first[p, t, s] for t, s in k), sum(y[p, t, s, "look"] for t, s in k))
    print(f"  {p:<14}", *got); assert got == want
    total = [a + b for a, b in zip(total, got)]
print("  both          ", *total)
for name, new, e in (("loss, target from the first image", lambda p, t, s: first[p, t, s], "13.80"), ("loss, target from the overhead image", lambda p, t, s: y[p, t, s, "look"], "15.19")):
    g = {}
    for p in LEARNED:
        g[p] = {}
        for t in tasks:
            k = [s for q, u, s in first if (q, u) == (p, t)]
            g[p][t] = F(sum(new(p, t, s) - y[p, t, s, "initial"] for s in k), len(k))
    show(name, mean([loss(a, b, g) for a, b in both]), expect=e)

print("Outcomes that change between repeats of the same 60 starts (%): without and with the step")
for p, want in zip(POLICIES, ("0.0 0.0", "5.6 21.1", "5.6 14.4")):
    out = []
    for b in ("initial", "look"):
        z = [(y[p, t, s, b], *v) for (q, c, t, s), v in again.items() if (q, c) == (p, b)]; assert len(z) == 60
        out.append(100 * sum((a != c) + (a != d) + (c != d) for a, c, d in z) / 180)
    print(f"  {p:<14}{out[0]:.1f} {out[1]:.1f}"); assert f"{out[0]:.1f} {out[1]:.1f}" == want
print("All published counts and estimates agree.")
