"""Recompute the camera rule and the skill-decline control from the public outcomes."""
import argparse
import csv
import gzip
import sys
from collections import Counter, defaultdict
from itertools import permutations
from math import comb
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "five_policies"))
import schedules
from rng import Generator

CTRL = ("Geometry", "Vision", "Local")
PAIRS = list(permutations(CTRL, 2))


def quantiles(samples):
    values = sorted(samples)
    def at(q):
        x = q * (len(values) - 1)
        i = int(x)
        return values[i] + (x - i) * (values[i+1] - values[i])
    return at(.025), at(.975)


def episode_rows(name):
    with gzip.open(HERE / name / "episodes.csv.gz", "rt", encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def blocks():
    records, split = {}, {}
    rows = episode_rows("transfer")
    assert len(rows) == 7560
    for r in rows:
        key = r["start_id"], r["repeat"]
        pair = r["controller"], r["branch"]
        assert r["repeat"] in ("0", "1") and pair[0] in CTRL and pair[1] in ("initial", "overhead")
        assert r["success"] in ("0", "1") and r["sustained50"] in ("0", "1")
        group = records.setdefault(key, {})
        assert pair not in group
        group[pair] = r

    held = defaultdict(list)
    for (start, repeat), by in records.items():
        assert len(by) == 6 and (start, "0") in records
        if repeat == "1":
            continue
        base = by[CTRL[0], "initial"]
        fields = ("split", "benchmark", "suite", "task", "order", "block", "state_sha256", "image_sha256")
        assert all(r[k] == base[k] for r in by.values() for k in fields)
        t = base["benchmark"], base["suite"], base["task"]
        assert split.setdefault(t, base["split"]) == base["split"]
        if base["split"] == "heldout":
            held[base["block"]].append((t, by))
    assert Counter(rep for _, rep in records) == {"0": 1200, "1": 60}
    assert len(held) == 150 and all(len(v) == 4 and len({t for t, _ in v}) >= 2 for v in held.values())
    return held


def task_totals(held, cap, outcome):
    """Numerators use 12ths for own-minus-uniform and sixths for directed transfer."""
    totals = defaultdict(lambda: [0, 0, 0])
    for block in held.values():
        def priority(i, c):
            row = block[i][1][c, "initial"]
            return -int(row["tier"]), float(row["score"]), int(row["order"])

        selected = {c: sorted(range(4), key=lambda i: priority(i, c))[:cap] for c in CTRL}
        for i, (t, by) in enumerate(block):
            g = {c: int(by[c, "overhead"][outcome]) - int(by[c, "initial"][outcome]) for c in CTRL}
            totals[t][0] += sum((4 * (i in selected[c]) - cap) * g[c] for c in CTRL)
            totals[t][1] += sum(((i in selected[c]) - (i in selected[a])) * g[c] for a, c in PAIRS)
            totals[t][2] += 1
    return totals


def camera():
    held = blocks()
    setups = {
        "one view": (1, "success", ("0.46 [-0.80, 1.71]", "0.42 [-0.36, 1.21]")),
        "two views": (2, "success", ("1.14 [-0.63, 2.84]", "0.94 [-0.45, 2.45]")),
        "one view, held 50 steps": (1, "sustained50", ("0.46 [-0.97, 1.90]", "0.81 [-0.25, 1.90]")),
    }
    totals = {k: task_totals(held, cap, endpoint) for k, (cap, endpoint, _) in setups.items()}
    tasks = sorted(totals["one view"])
    assert len(tasks) == 21
    targets = {"LIBERO": ("0.61 [-1.63, 2.64]", "0.78 [-0.72, 2.31]"),
               "LIBERO-PRO": ("0.31 [-0.71, 1.82]", "0.06 [-0.33, 0.45]")}
    for bench in (None, *targets):
        # The sealed analysis uses the same task multiplicities for all endpoints.
        gen = Generator(5432024)
        names = [t for t in tasks if bench is None or t[0] == bench]
        draws = [[] for _ in range(10_000)]
        for b in sorted({t[0] for t in names}):
            n = sum(t[0] == b for t in names)
            for row in draws:
                row.extend(gen.task_counts(n))
        denominator = [totals["one view"][t][2] for t in names]
        size = sum(denominator)
        assert size == (300 if bench else 600)
        counts = [sum(c*d for c, d in zip(row, denominator)) for row in draws]
        for setting in (("one view",) if bench else setups):
            want = targets[bench] if bench else setups[setting][2]
            for j, (measurement, unit) in enumerate((("value", 12), ("descriptive transfer loss", 6))):
                values = [totals[setting][t][j] for t in names]
                center = 100 * sum(values) / (size * unit)
                lo, hi = quantiles(100 * sum(v*c for v, c in zip(values, row)) / (d * unit)
                                   for row, d in zip(draws, counts))
                # The sealed camera analysis exports four decimal places before typesetting.
                center, lo, hi = (round(v, 4) for v in (center, lo, hi))
                got = f"{center:.2f} [{lo:.2f}, {hi:.2f}]"
                assert got == want[j], (bench, setting, measurement, got, want[j])
                yield (bench or "both"), setting, measurement, size, center, lo, hi


def ablation():
    # The two arms compared here both ran on every start. Do not impute the three sparse controls.
    rows = episode_rows("declining")
    assert len(rows) == 16026
    expected = {"A": 3612, "B": 3612, "E": 3612, "F": 3612, "f": 518, "D": 557, "d": 503}
    assert Counter(r["arm"] for r in rows) == expected
    by, tasks = defaultdict(dict), {}
    for r in rows:
        k = r["variant_id"]
        assert r["success"] in ("0", "1") and r["arm"] not in by[k]
        by[k][r["arm"]] = int(r["success"])
        assert tasks.setdefault(k, r["base_task"]) == r["base_task"]
    assert len(by) == 3612 and all(set("ABEF") <= arms.keys() for arms in by.values())
    seen = [k for k in by if by[k]["A"]]
    assert len(seen) == 2927
    left = {k for k in seen if not by[k]["F"]}
    right = {k for k in seen if not by[k]["E"]}
    p, q = len(left - right), len(right - left)
    assert (len(left), len(right), p, q) == (99, 66, 35, 2)
    pvalue = min(1, 2 * sum(comb(p+q, i) for i in range(min(p, q)+1)) / 2**(p+q))
    print(f"  Skills: {len(left)} vs {len(right)} losses among {len(seen)} prior successes, "
          f"{p} vs {q} discordant, two-sided McNemar p={pvalue:.3g}")
    numer, denom = Counter(), Counter()
    for k in seen:
        numer[tasks[k]] += (k in left) - (k in right)
        denom[tasks[k]] += 1
    names = sorted(set(tasks.values()))
    assert len(names) == 40
    gen = Generator(61)
    a, b = [numer[t] for t in names], [denom[t] for t in names]
    samples = []
    for _ in range(20_000):
        pick = gen.integers(40, 40)
        samples.append(100 * sum(a[i] for i in pick) / sum(b[i] for i in pick))
    lo, hi = quantiles(samples)
    val = 100 * (p - q) / len(seen)
    assert f"{val:.2f} [{lo:.2f}, {hi:.2f}]" == "1.13 [0.48, 1.88]"
    yield "LIBERO-Plus", "must act vs may decline", "excess losses per 100 prior successes", len(seen), val, lo, hi


def tied_optima():
    with (HERE / "outcomes.csv").open(newline="", encoding="utf8") as f:
        inputs = list(csv.DictReader(f))
    increments = {(r["policy"], r["block"]): schedules.increments(
        tuple(map(int, r["first"])), tuple(map(int, r["overhead"]))) for r in inputs}
    ids = sorted({b for _, b in increments})
    assert len(ids) == 12 and len(inputs) == len(increments) == 84
    for source, target, expected in (("Vision", "Geometry", [3, 4, 6, 6]),
                                     ("Geometry", "Vision", [2, 2, 0, 0])):
        got = [sum(schedules.transfer_loss(increments[source, b], increments[target, b], cap)
                   for b in ids) for cap in range(1, 5)]
        assert got == expected
        print(f"  {source} to {target}, worst losses over 12 blocks at budgets 1 to 4: {got}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tsv", type=Path)
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Verification requires assertions. Run without -O.")
    print("Camera schedules: 7,200 episodes and 360 repeats, primary analysis on 600 held-out starts")
    rows = list(camera())
    for name, setting, metric, _, value, lo, hi in rows[:2]:
        print(f"  {setting}, {metric}: {value:.2f} [{lo:.2f}, {hi:.2f}] per 100")
    print("  Value interval includes zero. The transfer test did not proceed.")
    rows.extend(ablation())
    tied_optima()
    if args.tsv:
        with args.tsv.open("x", encoding="utf8", newline="") as f:
            write = csv.writer(f, delimiter="\t", lineterminator="\n").writerow
            write(("scope", "setting", "metric", "starts", "estimate", "lower95", "upper95"))
            for *label, val, lo, hi in rows:
                write((*label, f"{val:.5f}", f"{lo:.5f}", f"{hi:.5f}"))


if __name__ == "__main__":
    main()
