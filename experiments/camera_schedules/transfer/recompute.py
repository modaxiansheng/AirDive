"""Independent recomputation of the camera-transfer experiment from the per-episode CSV.

Written on 2026-12-24 before any result existed. Definitions follow EXPERIMENT-camera-transfer.md, section 4.
usage: recompute.py episodes.csv [cap]
"""
import csv, gzip, itertools, sys
from collections import defaultdict
import numpy as np

CTRL = ("Geometry", "Vision", "Local")
REPS = 10_000


def flag(v):
    v = str(v).strip().lower()
    if v in ("1", "true"): return 1
    if v in ("0", "false"): return 0
    raise ValueError(f"bad success value {v!r}")


def load(path):
    """start -> {bench, task, block, split, order, y[c], z[c], key[c]}; repeats are skipped."""
    S = {}
    with (gzip.open(path, "rt", newline="", encoding="utf8") if str(path).endswith(".gz") else open(path, newline="", encoding="utf8")) as f:
        for n, r in enumerate(csv.DictReader(f)):
            if r.get("repeat", "0").strip().lower() not in ("", "0", "false"): continue
            k = (r["benchmark"], r["start_id"])
            s = S.setdefault(k, dict(bench=r["benchmark"], task=(r["benchmark"], r["suite"], r["task"]),
                                     block=(r["benchmark"], r["block"]), split=r["split"],
                                     order=int(r.get("order") or n), y={}, z={}, key={}))
            c, b = r["controller"], r["branch"]
            assert c in CTRL and b in ("initial", "overhead"), (c, b)
            side = s["y"] if b == "initial" else s["z"]
            assert c not in side, ("duplicate episode", k, c, b)
            side[c] = flag(r["success"])
            if b == "initial":  # higher tier first, then lowest confidence, then sealed input order
                s["key"][c] = (-int(r["tier"]), float(r["score"]), s["order"])
    for k, s in S.items():
        assert len(s["y"]) == len(s["z"]) == 3, ("incomplete start", k)
    B = defaultdict(list)
    for s in S.values(): B[s["block"]].append(s)
    for b, rows in B.items():
        assert len(rows) == 4 and len({s["task"] for s in rows}) >= 2, ("bad block", b)
        assert len({s["split"] for s in rows}) == 1, ("block crosses the split", b)
    halves = defaultdict(set)
    for s in S.values(): halves[s["task"]].add(s["split"])
    assert all(len(v) == 1 for v in halves.values()), "a task is on both sides of the split"
    return B


def schedule(rows, c, cap):
    return {id(s) for s in sorted(rows, key=lambda s: s["key"][c])[:cap]}


def contributions(blocks, cap):
    """Per request: V for each controller, L for each ordered pair (source, target). Units: successes."""
    out = []
    for rows in blocks:
        S = {c: schedule(rows, c, cap) for c in CTRL}
        for s in rows:
            g = {c: s["z"][c] - s["y"][c] for c in CTRL}
            V = [((id(s) in S[c]) - cap / 4) * g[c] for c in CTRL]
            L = [((id(s) in S[t]) - (id(s) in S[a])) * g[t] for a, t in itertools.permutations(CTRL, 2)]
            out.append((s["bench"], s["task"], V, L))
    return out


def interval(rows, value, rng):
    """Resample whole tasks within each benchmark. Returns estimate and 95% limits per 100 requests."""
    T = defaultdict(lambda: [0.0, 0])
    for r in rows:
        T[r[0], r[1]][0] += value(r); T[r[0], r[1]][1] += 1
    num = np.zeros(REPS); den = np.zeros(REPS)
    for b in sorted({k[0] for k in T}):
        a = np.array([v for k, v in sorted(T.items()) if k[0] == b])
        pick = rng.integers(len(a), size=(REPS, len(a)))
        num += a[pick, 0].sum(1); den += a[pick, 1].sum(1)
    est = sum(v[0] for v in T.values()) / sum(v[1] for v in T.values())
    lo, hi = np.percentile(num / den, [2.5, 97.5])
    return 100 * est, 100 * lo, 100 * hi


def worst_loss(blocks, a, t, cap):
    """Largest loss of target t over all source-optimal schedules, summed over blocks (at most cap views)."""
    total = 0
    for rows in blocks:
        ga = [s["z"][a] - s["y"][a] for s in rows]; gt = [s["z"][t] - s["y"][t] for s in rows]
        sets = [q for k in range(cap + 1) for q in itertools.combinations(range(4), k)]
        best = max(sum(ga[i] for i in q) for q in sets)
        total += max(sum(gt[i] for i in q) for q in sets) - min(
            sum(gt[i] for i in q) for q in sets if sum(ga[i] for i in q) == best)
    return total


def verdict(v, l):
    if v[1] <= 0: return "rule has no shown value; transfer is not tested"
    if l[1] > 0: return "supported: a deployable schedule loses successes on another controller"
    if l[2] < 2: return "refuted: schedules transfer in practice (loss below 2 points)"
    return "inconclusive"


def ranks(x):
    x = np.asarray(x, float)
    return np.array([(x < v).sum() + ((x == v).sum() - 1) / 2 for v in x])


def analyse(B, cap=1, seed=20261224):
    rng = np.random.default_rng(seed)
    held = [r for r in B.values() if r[0]["split"] == "heldout"]
    cal = [r for r in B.values() if r[0]["split"] == "calibration"]
    rows = contributions(held, cap); pairs = list(itertools.permutations(CTRL, 2))
    res = dict(starts=len(rows), tasks=len({r[1] for r in rows}))
    res["V"] = interval(rows, lambda r: np.mean(r[2]), rng)
    res["L"] = interval(rows, lambda r: np.mean(r[3]), rng)
    res["verdict"] = verdict(res["V"], res["L"])
    for i, c in enumerate(CTRL): res["V " + c] = interval(rows, lambda r: r[2][i], rng)
    for i, (a, t) in enumerate(pairs): res[f"L {a}->{t}"] = interval(rows, lambda r: r[3][i], rng)
    for b in sorted({r[0] for r in rows}):
        sub = [r for r in rows if r[0] == b]
        res["V " + b] = interval(sub, lambda r: np.mean(r[2]), rng)
        res["L " + b] = interval(sub, lambda r: np.mean(r[3]), rng)
    D = [worst_loss(cal, a, t, cap) for a, t in pairs]; L = [res[f"L {a}->{t}"][0] for a, t in pairs]
    x, y = ranks(D), ranks(L)
    res["exploratory rank correlation"] = float(np.corrcoef(x, y)[0, 1]) if x.std() and y.std() else None
    res["calibration worst losses"] = dict(zip((f"{a}->{t}" for a, t in pairs), D))
    return res


if __name__ == "__main__":
    cap = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    for k, v in analyse(load(sys.argv[1]), cap).items():
        print(f"{k}: " + ("%.2f [%.2f, %.2f]" % v if isinstance(v, tuple) else str(v)))
