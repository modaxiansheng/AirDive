"""Recompute the published AirDive scores from released records, entirely offline."""
import argparse
from collections import Counter
import csv
from decimal import Decimal, ROUND_HALF_UP
from hashlib import sha256
import io
import json
import math
from pathlib import Path
from zipfile import ZipFile


# Content digests after normalizing Git's CRLF checkout conversion.
HASHES = {
    "base-paired.csv": "40766ec6e83729098348d32a5899250b6bad51ac317cc632cd8686b10878ff51",
    "base-replay.csv": "bcefd4dc92737f2a8f34c0d7765a0f0b8c62f347520ae8c8ce8a62f5370157fb",
    "checkpoint/pro-joint.csv": "3b52b80eb3dfaa2386174b7445faa7d0e0e5b966262a1097fbcfc742d86be349",
    "plus-completion.csv": "ef331fff2c67339fe90f6acc2cfa10325d4187bdb1894d918fe703c3c789b1ac",
    "checkpoint/plus-panels.csv": "895f42b613a9cc199f891bb522f546fca40f211f33e7c03748aa8eb0acda40a1",
    "checkpoint/libero-90.csv": "292b747085149ad49c31c99efc1bd4c7271f18189a33e29458d097820672671e",
    "checkpoint/robotwin-random.csv": "67cee7d25e1f00844e50ce120ef0f33130948c4d1de1521eb4b5ba0c56adb01b",
    "checkpoint/robocasa-target50.csv": "17a8908acad211ca5be01eb77c536338551d580642d6c23700acfa197c8d81b9",
    "episodes.csv": "9739fbf60eb0ef2d9c967a07934ea1cf20b0024fcf45bc1ed8a6068c31a87863",
}


def require(ok, cause):
    if not ok:
        raise ValueError("Score audit failed: " + cause)


def unpack(data):
    return list(csv.DictReader(io.StringIO(data.decode("utf-8-sig"), newline="")))


def keys(rows, fields, n):
    ids = [tuple(row[k] for k in fields.split()) for row in rows]
    require(len(rows) == len(set(ids)) == n, fields + " coverage")
    return dict(zip(ids, rows))


def count(rows, field="success"):
    require(all(r[field] in ("0", "1") for r in rows), field)
    return sum(int(r[field]) for r in rows)


def score(wins, starts):
    require(0 <= wins <= starts and starts > 0, "score domain")
    pct = (Decimal(wins * 100) / starts).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    return {"wins": wins, "starts": starts, "percent": float(pct)}


def paired(rows, ref, joint, t, expected):
    a, b = count(rows, ref), count(rows, joint)
    n = len(rows)
    gains = sum(r[ref] == "0" and r[joint] == "1" for r in rows)
    losses = sum(r[ref] == "1" and r[joint] == "0" for r in rows)
    require(all(not r[t] or 0 <= float(r[t]) < math.inf for r in rows), t)
    early = sum(r[joint] == "1" and bool(r[t]) and float(r[t]) <= 100 for r in rows)
    require((a, b, gains, losses, early) == expected and b-a == gains-losses, "paired outcomes")
    return {"reference": score(a, n), "joint": score(b, n), "gains": gains, "losses": losses,
            "joint_success_and_motion_by_100ms": early,
            "joint_motion_missing": sum(not r[t] for r in rows)}


def panels(rows, field, result):
    return {k: score(count(g, result), len(g)) for k in sorted({r[field] for r in rows})
            for g in [[r for r in rows if r[field] == k]]}


def report_scores(path, summaries, long_wins):
    with ZipFile(path) as z:
        entries = z.namelist()
        require(len(set(entries)) == len(entries), "duplicate source archive entries")
        manifest = z.read("SHA256SUMS").decode().splitlines()
        require(len(manifest) == len(entries) - 1, "report manifest count")
        remaining = set(entries) - {"SHA256SUMS"}
        for line in manifest:
            digest, name = line.split("  ", 1)
            require(name in remaining and sha256(z.read(name)).hexdigest() == digest, name)
            remaining.remove(name)
        require(not remaining, "report manifest coverage")
        coverage = unpack(z.read("coverage/groups.csv"))
        actions = unpack(z.read("heldout/trials.csv"))
        pilots = unpack(z.read("data/robot.csv"))
        cross = unpack(z.read("cross/indices.csv"))
        comparison = unpack(z.read("models/long.csv"))
    keys(coverage, "benchmark arm group", len(coverage))
    w, n = Counter(), Counter()
    for r in coverage:
        key = r["benchmark"] + " / " + r["arm"]
        wins, trials = int(r["successes"]), int(r["starts"])
        require(0 <= wins <= trials, "coverage counts")
        w[key] += wins
        n[key] += trials
    totals = {k: score(w[k], n[k]) for k in n}
    totals_clean = totals.pop("RoboTwin 2.0 / clean single seed")
    require(totals_clean == score(11, 49), "clean subset")
    require(totals == summaries, "report and per-episode totals disagree")

    keys(pilots, "run id", 162)
    dojo = {}
    for name, expected in [("A", 31), ("B", 32), ("P", 35)]:
        g = [r for r in pilots if r["run"] == name]
        groups = panels(g, "dimension", "success")
        require(len(g) == 54 and count(g) == expected and len(groups) == 5, "RoboDojo pilot")
        macro = sum(x["wins"]/x["starts"] for x in groups.values()) * 20
        dojo[name] = {"raw": score(count(g), len(g)), "capability_mean_pct": round(macro, 2)}
    keys(cross, "suite task axis", 160)
    split = {k: sum(int(r[k]) for r in cross) for k in ("both", "airdive_only", "k9d_only", "neither")}
    require(all(sum(int(r[k]) for k in split) == int(r["starts"]) == 50 for r in cross),
            "index partitions")
    require(split == dict(both=6313, airdive_only=170, k9d_only=1198, neither=319), "index counts")
    keys(actions, "layout condition mode", 113)
    arms = {}
    for mode in ("A", "V460"):
        table = keys([r for r in actions if r["mode"] == mode], "layout condition", 48)
        masked = [[table[str(i), c] for c in ("band", "off")] for i in range(1, 17)]
        views = sum(count(pair, "views") for pair in masked)
        stable = sum(count(pair, "stable") == 2 for pair in masked)
        native = sum(count(pair) == 2 for pair in masked)
        natural = [table[str(i), "natural"] for i in range(1, 17)]
        require(count(natural, "views") == 0 and count(natural, "stable") == 13, "unmasked")
        require((views, native, stable) == ((2, 11, 10) if mode == "A" else (2, 10, 9)), mode)
        arms[mode] = {"both_masks_stable": score(stable, 16), "both_masks_success": score(native, 16),
                      "extra_views_across_32_inputs": views}
    keys(comparison, "model effort", 19)
    long_table = {}
    for row in comparison:
        values = [int(row["t" + str(i)]) for i in range(10)]
        require(sum(values) == int(row["total"]) and all(0 <= x <= 10 for x in values), "Long")
        if row["model"] == "AirDive":
            require(values == long_wins, "Long task order")
        elif row["effort"] == "high":
            long_table[row["model"]] = sum(values)
    require(len(long_table) == 6, "external comparisons")
    return {"RoboTwin_clean_single_seed_aggregate": totals_clean, "RoboDojo_development": dojo,
            "PRO_index_comparison_with_K9D_v2": split, "paired_view_diagnostic": arms,
            "Long_published_high_effort_wins_out_of_100": long_table}


def reproduce(root, report=None):
    root = Path(root)
    results = root / "results" if (root / "results").is_dir() else root

    def read(name):
        data = (results / name).read_bytes().replace(b"\r\n", b"\n")
        require(sha256(data).hexdigest() == HASHES[name], name)
        return unpack(data)

    base = read("base-paired.csv")
    replay = read("base-replay.csv")
    pro = read("checkpoint/pro-joint.csv")
    plus = read("plus-completion.csv")
    q4 = read("checkpoint/plus-panels.csv")
    ext = read("checkpoint/libero-90.csv")
    twin = read("checkpoint/robotwin-random.csv")
    casa = read("checkpoint/robocasa-target50.csv")
    small = read("episodes.csv")
    base_key = "suite task episode seed"
    original = keys(base, base_key, 2000)
    keys(replay, base_key + " condition", 4000)
    for r in replay:
        if r["condition"] == "joint":
            require(original[tuple(r[k] for k in base_key.split())]["joint_success"] == r["success"],
                    "Base replay join")
    ready = [r for r in replay if r["condition"] == "reuse-ready"]
    require(len(ready) == 2000 and count(ready) == 1906, "reuse-ready")
    keys(pro, "family axis task episode seed", 8000)
    keys(ext, "task episode seed", 4500)
    keys(casa, "task seed", 250)
    require(set(Counter(r["task"] for r in casa).values()) == {5}, "Target50 seeds")
    plus_key = "suite task change episode seed"
    joint = keys(plus, plus_key, 280)
    refs = keys([r for r in q4 if r["group"] == "dev"], plus_key, 280)
    second = [r for r in q4 if r["group"] == "new"]
    keys(second, plus_key, 280)
    require(joint.keys() == refs.keys() and all(joint[k]["reference_success"] == refs[k]["success"]
            for k in joint), "Plus development reference")
    require(count(list(refs.values()), "called") == 25 and count(plus, "called") == 280, "Plus calls")
    base_pair = paired(base, "original_success", "joint_success", "joint_motion_ms", (1843,1905,65,3,1805))
    pro_pair = paired(pro, "old_success", "success", "motion_ms", (6082,6483,404,3,5592))
    plus_pair = paired(plus, "reference_success", "success", "motion_ms", (227,164,2,65,68))
    long = [r for r in base if r["suite"] == "libero_10"]
    long_wins = [count([r for r in long if int(r["task"]) == i and int(r["episode"]) < 10],
                       "joint_success") for i in range(10)]
    require(len(long) == 500 and sum(long_wins) == 85 and count(long, "joint_success") == 438
            and count(long, "joint_ranked") == 3 and not any(
                r["joint_ranked"] == r["joint_success"] == "1" for r in long), "Long dispatch")
    six = [r for r in pro if r["axis"] in ("swap", "task") and r["family"] != "libero_10"]
    require(len(six) == 3000 and count(six) == 2583, "PRO shared conditions")
    require(sum(r["outcome"] == "nonview_interrupted" for r in ext) == 262 and count(ext) == 1341,
            "LIBERO-90 interrupted records")
    keys(twin, "uid", 329)
    outcomes = Counter(r["outcome"] for r in twin)
    require(outcomes["success"] == 39 and outcomes["failed"] == 186
            and outcomes["expert_rejected"] == 50, "RoboTwin exclusions")
    keys(small, "benchmark group uid", 492)
    summary = {
        "LIBERO Base / Joint": base_pair["joint"], "LIBERO Base / Replay": score(count(ready), len(ready)),
        "LIBERO-PRO / Joint": pro_pair["joint"], "LIBERO-90 / historical": score(count(ext), len(ext)),
        "LIBERO-Plus / Joint": plus_pair["joint"], "LIBERO-Plus / Q4 first": plus_pair["reference"],
        "LIBERO-Plus / Q4 second": score(count(second), len(second)),
        "RoboCasa365 / Target50": score(count(casa), len(casa)),
        "RoboTwin 2.0 / randomized": score(outcomes["success"], outcomes["success"] + outcomes["failed"]),
    }
    for name, arm in [("Gym ALOHA", "pilot"), ("robosuite", "pilot"),
                      ("RoboCasa365", "feedback"), ("RoboCasa365", "extra")]:
        src = name if arm == "pilot" else name + " " + arm
        rows = [r for r in small if r["benchmark"] == src]
        summary[name + " / " + arm] = score(count(rows), len(rows))
    rewards = [float(r["mean_reward"]) for r in small if r["benchmark"] == "dm_control"]
    require(len(rewards) == 3 and round(sum(rewards)/3, 2) == 0.28, "dm_control")
    snapshot = {
        "episode_scores": summary,
        "paired_comparisons": {"Base_Original_to_Joint": base_pair, "PRO_Original_to_Joint": pro_pair,
                               "Plus_Q4_to_Joint": plus_pair},
        "joint_base_by_suite": panels(base, "suite", "joint_success"),
        "joint_pro_by_axis": panels(pro, "axis", "success"),
        "joint_pro_six_conditions": score(count(six), len(six)),
        "joint_plus_by_change": panels(plus, "change", "success"),
        "joint_long_first_ten_by_task": long_wins,
        "randomized_twin_outcomes": dict(outcomes),
        "dm_control_pilot": {"episodes": 3, "mean_reward": sum(rewards)/3},
    }
    archive = Path(report) if report else root / "docs/paper/AirDive-TR-sources.zip"
    if report is not None or archive.is_file():
        snapshot["report"] = report_scores(archive, summary, long_wins)
    return snapshot


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    ap.add_argument("--report", type=Path, help="Override path to AirDive-TR-sources.zip")
    ap.add_argument("--json", action="store_true", help="Print a machine-readable report")
    args = ap.parse_args()
    scores = reproduce(args.root, args.report)
    if args.json:
        print(json.dumps(scores, indent=2, sort_keys=True, allow_nan=False))
        return
    for name, s in scores["episode_scores"].items():
        print(f"{name:34} {s['wins']:5}/{s['starts']:<5}  {s['percent']:6.2f}%")
    print("dm_control mean reward: %.4f" % scores["dm_control_pilot"]["mean_reward"])
    print("TR archive cross-check:", "passed" if "report" in scores else "not supplied")
    print("Use --json for paired changes, task breakdowns and diagnostics.")


if __name__ == "__main__":
    main()
