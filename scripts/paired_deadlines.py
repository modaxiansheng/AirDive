"""Recompute paired success and timing counts offline. See reproduction/PAIRS.md."""
import csv
import hashlib
import io
import itertools
import json
import math
import operator
import statistics
from collections import Counter
from pathlib import Path
from typing import NamedTuple

ROOT = Path(__file__).resolve().parents[1]
DIGESTS = {
    "reproduction/comparison/matched.csv": "c7d044682bb082ff58f26aba2e26f23d45ce6268ab02cd3a3c5b8aaa891e3af7",
    "reproduction/parallel/results.csv": "a55cb097425c185819442d0ec409a0b4b2569abe9d883481078f606969857723",
    "results/base-replay.csv": "bcefd4dc92737f2a8f34c0d7765a0f0b8c62f347520ae8c8ce8a62f5370157fb",
}


class Trial(NamedTuple):
    time: float  # integer us for RoboDojo, float ms for LIBERO, +inf for missing
    passed: bool


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def records(path):
    data = (ROOT / path).read_bytes().replace(b"\r\n", b"\n")
    require(hashlib.sha256(data).hexdigest() == DIGESTS[path], f"Changed file {path}")
    return list(csv.DictReader(io.StringIO(data.decode("utf-8"))))


def verdict(value):
    require(value in ("0", "1"), "Expected a binary native verdict")
    return value == "1"


def decompose(first, second, cutoff, compare):
    """Split the change in timely successes into four disjoint contributions."""
    require(len(first) == len(second) > 0, "Incomplete pairs")
    counts = Counter()
    for a, b in zip(first, second):
        ta, tb = compare(a.time, cutoff), compare(b.time, cutoff)
        counts["first_timely"] += ta
        counts["second_timely"] += tb
        counts["first_joint"] += ta and a.passed
        counts["second_joint"] += tb and b.passed
        counts["both_timely"] += ta and tb
        counts["shared_gain"] += ta and tb and not a.passed and b.passed
        counts["shared_loss"] += ta and tb and a.passed and not b.passed
        counts["entry_pass"] += tb and not ta and b.passed
        counts["exit_pass"] += ta and not tb and a.passed
    counts["delta"] = counts["second_joint"] - counts["first_joint"]
    require(counts["delta"] == counts["shared_gain"] - counts["shared_loss"]
            + counts["entry_pass"] - counts["exit_pass"], "Inconsistent paired counts")
    return dict(counts)


def integral(first, second, horizon_us):
    """Equation 5. Sum integer microseconds before converting to ms per input."""
    require(len(first) == len(second) > 0, "Incomplete pairs")
    require(type(horizon_us) is int and horizon_us > 0, "Expected a positive integer horizon")
    shared_gain = shared_loss = entry = exit_ = direct = 0
    for a, b in zip(first, second):
        require(all(t == math.inf or (type(t) is int and t >= 0) for t in (a.time, b.time)),
                "Expected integer microseconds or positive infinity")
        # Clipping first gives an integer zero width even for missing feedback.
        x, y = (horizon_us - min(horizon_us, event.time) for event in (a, b))
        common = min(x, y)
        shared_gain += common * (b.passed and not a.passed)
        shared_loss += common * (a.passed and not b.passed)
        entry += (y - common) * b.passed
        exit_ += (x - common) * a.passed
        direct += y * b.passed - x * a.passed
    shared = shared_gain - shared_loss
    require(direct == shared + entry - exit_, "Invalid integrated decomposition")
    totals = dict(shared=shared, entries=entry, exits=exit_, net=direct)
    return {
        "endpoint_delta": decompose(first, second, horizon_us, operator.lt)["delta"],
        "shared_gain_us": shared_gain,
        "shared_loss_us": shared_loss,
        "totals_us": totals,
        "ms_per_input": {k: v / (1000 * len(first)) for k, v in totals.items()},
    }


def sweep(b, p):
    """Every observed feedback time splits the threshold axis, including failed trials."""
    limit = 5_000_000
    edges = sorted({0, limit} | {r.time for r in b + p if 0 < r.time < limit})
    durations = {"B": 0, "P": 0, "tie": 0}
    # With strict cutoffs, the response counts on (left, right] equal those at right.
    for left, right in zip(edges, edges[1:]):
        n, m = (sum(r.passed and r.time < right for r in rows) for rows in (b, p))
        durations["B" if n > m else "P" if m > n else "tie"] += right - left
    require(sum(durations.values()) == limit, "Incomplete sweep")
    return {"intervals": len(edges) - 1,
            "leading_duration_s": {k: v / 1_000_000 for k, v in durations.items()}}


def dojo_trial(row, prefix):
    times = []
    for event in ("dispatch", "change", "feedback"):
        value = row[prefix + event + "_us"]
        times.append(int(value) if value else math.inf)
    require(math.isfinite(times[0]) and 0 <= times[0] <= times[1] <= times[2],
            "Invalid RoboDojo event sequence")
    return Trial(times[2], verdict(row[prefix + "success"]))


def robodojo():
    ab = records("reproduction/comparison/matched.csv")
    p = records("reproduction/parallel/results.csv")
    require(len(ab) == len(p) == 54, "Incomplete development panel")
    require(Counter(r["dimension"] for r in ab) ==
            {"Generalization": 24, "Precision": 8, "Long-Horizon": 8, "Memory": 6, "Open": 8},
            "Incorrect dimension counts")
    runs = {"A": [], "B": [], "P": []}
    for i, (old, new) in enumerate(zip(ab, p)):
        require(new["row"] == str(i), f"Panel crosswalk at {i}")
        runs["A"].append(dojo_trial(old, "original_"))
        runs["B"].append(dojo_trial(old, "revision_"))
        runs["P"].append(dojo_trial(new, ""))
    areas = {
        str(t): {a + "_to_" + b: integral(runs[a], runs[b], t * 1_000_000)
                 for a, b in (("A", "B"), ("B", "P"))}
        for t in (2, 3, 4, 5)
    }
    for t, endpoint, net in [("4", 4, -1.25), ("5", 3, 49.45)]:
        result = areas[t]["B_to_P"]
        require(result["endpoint_delta"] == endpoint
                and round(result["ms_per_input"]["net"], 2) == net,
                f"Unexpected B to P counts or area at {t} s")
    return {
        "integral_by_horizon_s": areas,
        "matched_inputs": len(ab),
        "cutoff": "feedback < deadline",
        "joint_by_deadline_s": {
            str(t): {a + "_to_" + b: decompose(runs[a], runs[b], t * 1_000_000, operator.lt)
                     for a, b in itertools.combinations(runs, 2)}
            for t in (2, 5)
        },
        "B_vs_P_0_to_5_s": sweep(runs["B"], runs["P"]),
    }


def p95(rows):
    """Interpolate at 0.95(n-1) over every start. Only blanks become infinity."""
    times = sorted(r.time for r in rows)
    index, weight = divmod(95 * (len(times) - 1), 100)
    high = index + int(weight > 0)
    if not math.isfinite(times[high]):
        return None
    return (times[index] * (100 - weight) + times[high] * weight) / 100


def base_times(row):
    end = 1000 * float(row["full_s"])
    motion = float(row["motion_ms"])
    require(0 < motion <= end < math.inf, "Invalid LIBERO motion time")
    passed = verdict(row["success"])
    if row["progress_ms"]:
        progress = float(row["progress_ms"])
        require(0 < float(row["command_ms"]) <= progress <= end, "Invalid LIBERO progress")
    else:
        require(not row["command_ms"] and not passed, "Inconsistent missing progress")
        progress = math.inf
    return Trial(motion, passed), Trial(progress, passed)


def summarize(first, replay):
    diffs = [b.time - a.time for a, b in zip(first, replay)
             if math.isfinite(a.time) and math.isfinite(b.time)]
    return {
        "p95_ms": {"Joint": p95(first), "Replay": p95(replay)},
        "missing": {"Joint": sum(math.isinf(r.time) for r in first),
                    "Replay": sum(math.isinf(r.time) for r in replay)},
        "observed_pairs": len(diffs),
        "replay_earlier": sum(d < 0 for d in diffs),
        "replay_later": sum(d > 0 for d in diffs),
        "equal": sum(d == 0 for d in diffs),
        "median_replay_minus_joint_ms": statistics.median(diffs),
        "joint_by_100_ms": decompose(first, replay, 100, operator.le),
    }


def libero():
    rows = records("results/base-replay.csv")
    require(len(rows) == 4000, "Expected 2000 Base pairs")
    suites = ("libero_goal", "libero_object", "libero_spatial", "libero_10")
    roster = set(itertools.product(suites, range(10), range(50)))
    seen_ids, seen_inputs = set(), set()
    joint, replay = [], []
    for i, (a, b) in enumerate(zip(rows[::2], rows[1::2])):
        require((a["condition"], b["condition"]) == ("joint", "reuse-ready"), f"Pair order {i}")
        for k in ("uid", "suite", "task", "episode", "seed", "input_sha"):
            require(a[k] == b[k] and a[k], f"Unmatched {k} at {i}")
        key = a["suite"], int(a["task"]), int(a["episode"])
        require(a["seed"] == "2026" and key in roster and a["uid"] not in seen_ids
                and a["input_sha"] not in seen_inputs, f"Repeated or invalid input {i}")
        seen_ids.add(a["uid"])
        seen_inputs.add(a["input_sha"])
        roster.remove(key)
        joint.append(base_times(a))
        replay.append(base_times(b))
    require(not roster, "Incomplete Base roster")
    # Compare two endpoints *within Replay*, independent of the Joint/Replay contrast.
    motion_pass = {i for i, (m, _) in enumerate(replay) if m.time <= 100 and m.passed}
    progress_pass = {i for i, (_, p) in enumerate(replay) if p.time <= 100 and p.passed}
    missed = motion_pass - progress_pass
    clearance = Counter(int(rows[2*i + 1]["clear_steps"]) for i in missed)
    cleared = sum(n for k, n in clearance.items() if k > 0)
    require(progress_pass <= motion_pass and len(missed) == 641 and cleared == 635
            and clearance == {0: 6, 6: 496, 20: 139}, "Unexpected Replay clearance counts")
    return {
        "matched_inputs": len(joint),
        "replay_100_ms": {
            "motion_and_success": len(motion_pass),
            "progress_and_success": len(progress_pass),
            "motion_and_success_without_timely_progress": len(missed),
            "of_these_with_view_clearing": cleared,
            "by_clear_steps": dict(sorted(clearance.items())),
        },
        "cutoff": "event <= deadline",
        "native_passes": {"Joint": sum(a[0].passed for a in joint),
                          "Replay": sum(b[0].passed for b in replay)},
        "motion": summarize([a[0] for a in joint], [b[0] for b in replay]),
        "progress": summarize([a[1] for a in joint], [b[1] for b in replay]),
    }


if __name__ == "__main__":
    print(json.dumps({"robodojo_development": robodojo(), "libero_base": libero()},
                     indent=2, allow_nan=False))
