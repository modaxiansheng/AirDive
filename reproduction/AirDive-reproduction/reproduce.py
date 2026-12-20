"""Rebuild the numerical development analysis with Python 3.9+ and the standard library."""
import argparse
import csv
import hashlib
import json
import math
import statistics
import sys
from collections import Counter, namedtuple
from pathlib import Path

DIGEST = "0b02d403514b505c247145c3e963af7510ed09073118a5d32818ce0dd6c4e66e"
COLUMNS = "dimension,subset,success,signal,feedback_step,dispatch_s,change_s,feedback_s,reset_s,control_s"
DIMS = {"Generalization": 24, "Precision": 8, "Long-Horizon": 8, "Memory": 6, "Open": 8}
Row = namedtuple("Row", "dimension subset success signal step D C F reset control")
mean = statistics.mean


def check(ok, label):
    if not ok:
        raise ValueError(label)


def load():
    raw = Path(__file__).with_name("episodes.csv").read_bytes().replace(b"\r\n", b"\n")
    check(hashlib.sha256(raw).hexdigest() == DIGEST, "episodes.csv has changed")
    data = csv.reader(raw.decode("ascii").splitlines())
    check(next(data) == COLUMNS.split(","), "schema")
    rows = []
    for dim, subset, success, signal, step, d, c, f, reset, control in data:
        check(success in {"0", "1"}, "outcome")
        check(signal in {"arm", "gripper", "none"}, "signal class")
        check((signal == "none") == (not step) == (not f) == (not c), "missing event")
        r = Row(dim, subset, int(success), signal, int(step) if step else None,
                float(d), float(c or "inf"), float(f or "inf"), float(reset), float(control))
        check(0 < r.D <= r.C <= r.F and math.isfinite(r.D), "event order")
        check(r.step is None or (r.step > 0 and r.F < r.control), "feedback step")
        check(0 < r.reset < math.inf and 0 < r.control < math.inf, "elapsed time")
        rows.append(r)
    check(Counter(r.dimension for r in rows) == DIMS, "dimension sizes")
    check(Counter(r.subset for r in rows) == {"initial": 40, "additional": 14}, "subsets")
    check(len(set(rows)) == 54, "panel size")
    return rows


def event(values):
    x = sorted(t for t in values if math.isfinite(t))
    k = .95 * (len(x) - 1)
    i = int(k)
    p95 = x[i] + (k - i) * (x[math.ceil(k)] - x[i])
    return dict(observed=len(x), missing=len(values)-len(x), median_s=round(statistics.median(x), 3),
                p95_s=round(p95, 3), under5=sum(t < 5 for t in x))


def counts(rows, h):
    return [sum(r.D < h for r in rows), sum(r.C < h for r in rows),
            sum(r.F < h for r in rows), sum(r.success and r.F < h for r in rows)]


def group(rows):
    return [len(rows), sum(r.F < 5 for r in rows), sum(r.success for r in rows),
            sum(r.success and r.F < 5 for r in rows)]


def rates(rows):
    n, timely, success, both = group(rows)
    return [100*x/n for x in (success, timely, both)]


def gaps(rows):
    # Missing events end the interval at the horizon. Use the same episode for each difference.
    d, c, f = zip(*[(min(t, 5) for t in (r.D, r.C, r.F)) for r in rows])
    dc = mean(y-x for x, y in zip(d, c))
    cf = mean(z-y for y, z in zip(c, f))
    df = mean(z-x for x, z in zip(d, f))
    check(math.isclose(dc+cf, df), "time partition")
    return dc, cf, df


def share(rows):
    dc, _, df = gaps(rows)
    return 100*dc/df


def extrema(values):
    return [round(min(values), 1), round(max(values), 1)]


def time_analysis(rows, groups):
    fast = [r for r in rows if r.F < 5]
    misses = [r for r in rows if r.F >= 5]
    dc, cf, df = gaps(rows)
    parts = [gaps(rows_in_dim) for rows_in_dim in groups.values()]
    # Independently integrate the empirical coverage difference between adjacent event times.
    knots = sorted({0., 5.} | {t for r in rows for t in (r.D, r.C, r.F) if t < 5})
    for a, b, expected in [(0, 1, dc), (1, 2, cf), (0, 2, df)]:
        area = 0
        for left, right in zip(knots, knots[1:]):
            y = counts(rows, right)
            area += (right-left)*(y[a]-y[b])/len(rows)
        check(math.isclose(area, expected, abs_tol=1e-10), "coverage integral")
    return dict(DC_CF_DF_seconds=[round(x, 3) for x in (dc, cf, df)],
                DC_percent_of_DF=round(share(rows), 1),
                macro_DC_percent_of_DF=round(100*sum(p[0] for p in parts)/sum(p[2] for p in parts), 1),
                misses_percent_of_DC=round(100*len(misses)*gaps(misses)[0]/(len(rows)*dc), 1),
                timely_DC_CF_seconds=[round(x, 3) for x in gaps(fast)[:2]],
                timely_DC_percent_of_DF=round(share(fast), 1),
                omit_one_episode_percent=extrema([share(rows[:i]+rows[i+1:]) for i in range(len(rows))]),
                omit_one_dimension_percent=extrema([share([r for r in rows if r.dimension != dim]) for dim in groups]))


def curves(rows):
    # Each step has both its left and right limit at the jump time.
    for curve, data in [("dispatch", [r.D for r in rows]),
                        ("feedback", [r.F for r in rows]),
                        ("feedback_and_success", [r.F for r in rows if r.success])]:
        times = sorted(t for t in data if math.isfinite(t))
        check(.25 < min(times) <= max(times) < 64, "plot range")
        yield curve, .25, 0
        for i, t in enumerate(times):
            yield curve, t, i
            yield curve, t, i+1
        yield curve, 64, len(times)


def analyze(rows):
    dims = {d: [r for r in rows if r.dimension == d] for d in DIMS}
    events = {k: event([getattr(r, k) for r in rows]) for k in "DCF"}
    deadline = {t: counts(rows, t) for t in [1, 2, 3, 5, 10, 60]}
    groups = {**dims, "Pooled": rows}
    frequency = {d: group(g) for d, g in groups.items()}
    percentages = {d: [round(v, 2) for v in rates(g)] for d, g in groups.items()}
    percentages["Macro"] = [round(mean(v), 2) for v in zip(*(rates(g) for g in dims.values()))]
    signals = {s: group([r for r in rows if r.signal == s]) for s in ("arm", "gripper", "none")}
    nested = {}
    for name in ["initial", "additional", "all"]:
        g = [r for r in rows if name == "all" or r.subset == name]
        nested[name] = dict(counts=group(g), feedback=event([r.F for r in g]))
    times = time_analysis(rows, dims)
    runtime = {k: round(statistics.median(getattr(r, k) for r in rows), 2) for k in ("reset", "control")}
    misses = [[round(r.D, 3), round(r.C, 3) if r.step else None, round(r.F, 3) if r.step else None,
               r.step, r.success] for r in rows if r.F >= 5]
    timing = {k: event([r.F for r in v]) for k, v in dims.items()}
    check([(v["observed"], v["median_s"], v["p95_s"]) for v in timing.values()] ==
          [(24,1.680,5.712), (8,.958,1.598), (8,1.711,23.113), (6,1.793,40.462), (7,1.777,3.388)],
          "dimension quantiles")
    check([(n["counts"], n["feedback"]["median_s"]) for n in nested.values()] ==
          [([40,34,23,20],1.653), ([14,14,8,8],1.525), ([54,48,31,28],1.617)], "nested samples")
    check(len(misses) == 6 and sum(x[-1] for x in misses) == 3, "missed deadlines")
    # Independent checks against the displayed paper values.
    check([list(events[k].values()) for k in "DCF"] ==
          [[54, 0, .730, 2.326, 54], [53, 1, 1.373, 5.606, 48], [53, 1, 1.617, 5.893, 48]], "event times")
    check(list(frequency.values()) == [[24,21,11,10], [8,8,4,4], [8,7,7,6], [6,5,5,4], [8,7,4,4], [54,48,31,28]], "capability counts")
    check(list(deadline.values()) == [[36,22,17,7], [50,41,38,20], [53,46,46,26],
                                      [54,48,48,28], [54,51,51,29], [54,53,53,31]], "deadline sensitivity")
    check(list(times.values()) == [[.669,.246,.915], 73.1, 72.7, 65.5, [.260,.277], 48.4,
                                   [70.3,73.7], [71.3,75.3]], "time decomposition")
    check(list(runtime.values()) == [30.93, 156.20], "runtime")
    check(percentages["Macro"] == [63.33, 89.17, 56.67], "macro")
    check(list(signals.values()) == [[43,39,26,24], [10,9,5,4], [1,0,0,0]], "signal classes")
    check([n["feedback"]["p95_s"] for n in nested.values()] == [8.868, 3.266, 5.893], "nested quantiles")
    return dict(scope="54 development episodes only", events=events, runtime_medians_s=runtime,
                counts_N_early_success_both=frequency, percentages_success_early_both=percentages,
                feedback_by_dimension=timing,
                sensitivity_D_C_F_both=deadline, misses_D_C_F_step_success=misses,
                time_decomposition_5s=times, nested_samples=nested, signals_N_early_success_both=signals,
                arm_early_bounds=[signals["arm"][1], frequency["Pooled"][1]],
                arm_early_success_bounds=[signals["arm"][3], frequency["Pooled"][3]])


HASHES = {
    "aperture.csv": "ebd528ce43efc5d268d217737cb1e85adc3254ee539e9f9e2f3a9b2ca347dc5e",
    "closure.csv": "2895100e4357bb6eb4824d7796e70919187eabd85f510c80f9deacd66c8cf095",
    "inspection.csv": "ab5803a8315076aa537a657da09f1c8a976c1d30a383e238b14986c00ec3d1a4",
    "mallet.csv": "cb716156d353f5cd12ae67a112a73cb7670f6a99f46978701d61e940d7b40af9",
    "motion_difference.csv": "5530416c4fc2996cd3f99c5664c5dfdb250fc69cbec9cae128480a36e6798b0c",
    "perception.csv": "e535f5dfbdf12fadcad598dca6cd24965cdacae0fd46329f3496b6c607111ac9",
    "revisions.csv": "3783eead7f109f0bbc8397a671a0270735d4b243e5198d6104f1e45a63bb9ddd",
    "sides.csv": "f96a9a95ce52443bdedb8ac3678860220014ee99f691a6b9e7edb5aea20c3522",
}


def read_table(name):
    raw = Path(__file__).with_name(name).read_bytes().replace(b"\r\n", b"\n")
    check(hashlib.sha256(raw).hexdigest() == HASHES[name], name + " has changed")
    return list(csv.DictReader(raw.decode("ascii").splitlines()))


def perception():
    rows = read_table("perception.csv")
    check(len(rows) == 54, "perception rows")
    sums = {k: sum(int(row[k]) for row in rows) for k in rows[0]}
    check(list(sums.values()) == [3861, 346, 3515, 812, 365, 235, 1], "perception totals")
    return sums


def bars(panel):
    for label, (n, early, _, both) in panel["counts_N_early_success_both"].items():
        yield label, both, early - both, n - early, n


def followup(rows):
    configs = {}
    for r in read_table("revisions.csv"):
        tag, stage = r["configuration"], r["condition"]
        d, c, f = [float(r[x+"_s"] or "inf") for x in ("dispatch","change","feedback")]
        step = int(r["feedback_step"]) if r["feedback_step"] else None
        success = int(r["success"])
        check(0 < d <= c <= f and bool(step) == math.isfinite(f), "follow-up events")
        if stage == "original":
            hits = [x for x in rows if (x.D, x.C, x.F, x.step, x.success) == (d, c, f, step, success)]
            check(len(hits) == 1 and not success, "matched failure in panel")
        sides = configs.setdefault(tag, {})
        check(stage not in sides, "duplicate trial")
        sides[stage] = dict(dispatch_s=d, change_s=c if step else None, feedback_s=f if step else None,
                            feedback_step=step, steps=int(r["steps"]), score=float(r["score"]),
                            success=bool(success), early=f < 5, early_and_success=bool(success and f < 5))
    check(len(configs) == 6 and all(set(v) == {"original","revised","additional"} for v in configs.values()),
          "six matched and six unpaired inputs")
    mug = configs["Mugs randomized"]["revised"]
    check(mug["change_s"] < 5 < mug["feedback_s"] and not mug["success"], "mug counterexample")
    diff = {}
    for tag in ("Mugs standard", "Mugs randomized"):
        a = configs[tag]
        diff[tag] = round(a["original"]["feedback_s"] - a["revised"]["feedback_s"], 2)
    check(list(diff.values()) == [0.65, 0.54], "mug differences")
    return dict(trials=configs, earlier_feedback_s=diff,
                mug_timeline_D_C_deadline_F_s=[mug["dispatch_s"], mug["change_s"], 5, mug["feedback_s"]])


def sorting(configs):
    signals = read_table("sides.csv")
    for tag in ("Sort standard", "Sort randomized"):
        before, after = [x for x in signals if x["configuration"] == tag]
        check(all(before[k] == after[k] for k in before if k.startswith("joint_")), "left arm")
        check(all(configs[tag][cond]["feedback_step"] == 1 for cond in ("original","revised")), "step one")
    data = read_table("aperture.csv")
    runs = configs["Sort randomized"]
    for program in ("original", "revised"):
        seq = [int(x["step"]) for x in data if x[program+"_measured"]]
        check(seq == list(range(runs[program]["steps"]+1)), "complete aperture trace")
    common = [r for r in data if r["revised_measured"]]

    def divergence(suffix):
        return next(int(x["step"]) for x in common if x["original"+suffix] != x["revised"+suffix])

    left, right = divergence("_target"), divergence("_right_target")
    check((left, right) == (47, 75), "first different gripper targets")
    query = read_table("inspection.csv")
    check(all(int(r["after_step"]) == left-1 for r in query), "wrist inspection")
    masks = {}
    for program in ("original","revised"):
        q = [r for r in query if r["program"] == program]
        masks[program] = dict(queries=len(q), detections=sum(int(r["found"]) for r in q),
                              first_confidence=float(q[0]["confidence"]))
    check([r["queries"] for r in masks.values()] == [8,1], "prompt counts")
    check(masks["original"]["first_confidence"] == masks["revised"]["first_confidence"], "confidence")
    delta = read_table("motion_difference.csv")
    earliest = next(r for r in delta if float(r["distance_mm"]) > 0)
    return dict(first_recorded_joint_deltas_match=True, left_target_first_difference_step=left,
                right_target_first_difference_step=right, inspection=masks,
                first_different_pose_request=int(earliest["request"]),
                pose_difference_mm=float(earliest["distance_mm"]))


def mallet():
    columns = read_table("mallet.csv")
    widths = read_table("closure.csv")
    off = next(int(r["key"]) for r in columns if int(r["projected_column"]) >= 640)
    check(all(0 <= int(r["measured_column"]) < 640 for r in columns), "observed ball")
    check([int(r["step"]) for r in widths] == list(range(len(widths))), "mallet steps")
    closed = next(int(r["step"]) for r in widths if float(r["measured"]) == 0)
    check(all(float(r["measured"]) == 0 for r in widths[closed:]), "remains closed")
    strikes = [int(r["downward_end_step"]) for r in columns]
    sixth = strikes[5]
    check(off == 4 and sixth == 108 and sixth < closed == 113 < strikes[6], "mallet timeline")
    return dict(first_projection_outside=off, sixth_downward_step=sixth,
                measured_after_sixth=float(widths[sixth]["measured"]), closed_from_step=closed,
                measured_columns=[int(r["measured_column"]) for r in columns],
                projected_columns=[int(r["projected_column"]) for r in columns])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", choices=("curves", "bars", "timeline"),
                        help="emit plotting data instead of the analysis summary")
    option = parser.parse_args().csv
    rows = load()
    panel = analyze(rows)
    observed = [r for r in rows if math.isfinite(r.F)]
    matched = {event_name: event([getattr(r, event_name) for r in observed]) for event_name in "DF"}
    check([v["p95_s"] for v in matched.values()] == [2.333, 5.893], "same episodes")
    panel["same_53_observed"] = matched
    panel["perception"] = perception()
    repairs = followup(rows)
    result = dict(panel=panel, targeted_diagnostics=repairs,
                  sorting=sorting(repairs["trials"]), mallet=mallet())
    if not option:
        print(json.dumps(result, indent=2, allow_nan=False))
    else:
        out = csv.writer(sys.stdout, lineterminator="\n")
        if option == "curves":
            out.writerow(["series", "elapsed_s", "episodes"])
            out.writerows(curves(rows))
        elif option == "bars":
            out.writerow(["dimension", "early_success", "early_failure", "late_or_absent", "total"])
            out.writerows(bars(panel))
        else:
            out.writerow(["event", "elapsed_s"])
            out.writerows(zip(("dispatch","target change","deadline","feedback"), repairs["mug_timeline_D_C_deadline_F_s"]))
