"""Validate all matched LIBERO Base trials and regenerate the offline explorer."""
import argparse
import csv
from hashlib import sha256
import json
import math
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "results/base-replay.csv"
VIEW = ROOT / "docs/replay-data.js"
DIGEST = "bcefd4dc92737f2a8f34c0d7765a0f0b8c62f347520ae8c8ce8a62f5370157fb"
SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")
EVENTS = ("motion_ms", "command_ms", "progress_ms")
COLUMNS = ("cold", "success", *EVENTS, "full_s", "request_ms", "holds", "ranked",
           "steps", "decision", "skill", "clear_steps", "session", "position")
MODES = ("joint", "reuse-ready")


def require(test, reason):
    if not test:
        raise ValueError(reason)


def p95(values):
    """Linear order statistic over the original denominator. Missing events sort last."""
    require(len(values) > 0, "empty group")
    ordered = sorted(v for v in values if v is not None)
    pos = .95 * (len(values) - 1)
    lo, hi = math.floor(pos), math.ceil(pos)
    if hi >= len(ordered):
        return None
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (pos - lo)


def read_pairs(path=SOURCE):
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    require(len(rows) == 4000, "expected 2,000 complete pairs")
    seen = set()
    pairs = []
    for index in range(2000):
        left, right = rows[2 * index:2 * index + 2]
        for key in ("uid", "suite", "task", "episode", "seed", "input_sha"):
            require(left[key] == right[key], f"unmatched {key}")
        for mode, row in zip(MODES, (left, right)):
            require(row["condition"] == mode, "pair order")
            for field in ("task", "episode", "seed", "cold", "success", "steps", "holds", "ranked"):
                row[field] = int(row[field])
            for field in ("session", "position", "clear_steps"):
                row[field] = int(row[field]) if row[field] else None
            for field in (*EVENTS, "full_s", "request_ms"):
                value = float(row[field]) if row[field] else None
                optional = field in ("command_ms", "progress_ms")
                require((optional and value is None) or (value is not None and
                        math.isfinite(value) and value > 0), field)
                row[field] = value
            for field in ("input_sha", "native_sha"):
                require(re.fullmatch("[0-9a-f]{64}", row[field]), field)
            require(row["suite"] in SUITES and row["seed"] == 2026 and
                    0 <= row["episode"] < 50 and 0 <= row["task"] < 10, "identity")
            job = {k: row[k] for k in ("task", "episode", "seed", "suite")}
            uid = sha256(json.dumps(dict(job, variant="base"), sort_keys=True).encode()).hexdigest()[:16]
            require(uid == row["uid"], "UID")
            require(all(row[k] in (0, 1) for k in ("success", "ranked", "cold")), "flags")
            require(0 <= row["holds"] < row["steps"], "hold count")
            require(row["decision"] in ("unique_rgbd_rule", "fixed_pending", "ranked")
                    and row["ranked"] == (row["decision"] == "ranked"), "dispatch")
            require(row["motion_ms"] <= 1000 * row["full_s"], "motion outside episode")
            if row["progress_ms"] is None:
                require(not row["success"] and row["command_ms"] is None and not row["skill"],
                        "unobserved progress")
            else:
                require(row["command_ms"] is not None and
                        row["command_ms"] <= row["progress_ms"] <= 1000 * row["full_s"],
                        "event sequence")
        require(left["uid"] not in seen, "duplicate input")
        seen.add(left["uid"])
        require((right["session"], right["position"]) == divmod(index, 200)
                and right["cold"] == (index % 200 == 0), "replay schedule")
        require(right["holds"] == 0 and all(left[k] is None
                for k in ("session", "position", "clear_steps")), "condition metadata")
        require(right["clear_steps"] in (0, 6, 20, None)
                and (right["clear_steps"] is None) == (right["command_ms"] is None),
                "view clearing")
        pairs.append((left, right))
    return pairs


def summarize(rows):
    result = dict(n=len(rows), wins=sum(r["success"] for r in rows),
                  ranking_used=sum(r["ranked"] for r in rows), cold=sum(r["cold"] for r in rows))
    for field in EVENTS:
        times = [r[field] for r in rows]
        measured = [v for v in times if v is not None]
        result[field] = dict(missing=len(rows) - len(measured), p95=p95(times),
                             measured_p95=p95(measured) if measured else None,
                             timely_wins=sum(bool(r["success"] and r[field] is not None
                                                  and r[field] <= 100) for r in rows))
    result["full_p95_s"] = p95([r["full_s"] for r in rows])
    return result


def view(pairs):
    data = dict(columns=COLUMNS, suites=SUITES, rows=[
        [a["uid"], SUITES.index(a["suite"]), a["task"], a["episode"],
         *[[r[k] for k in COLUMNS] for r in (a, b)]] for a, b in pairs])
    return "window.AirDiveReplay=" + json.dumps(data, allow_nan=False, separators=(",", ":")) + ";\n"


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--build", action="store_true", help="Regenerate the site data")
    args = cli.parse_args()
    pairs = read_pairs()
    require(sha256(SOURCE.read_bytes()).hexdigest() == DIGEST, "source checksum")
    js = view(pairs)
    if args.build:
        VIEW.write_text(js, encoding="utf-8")
    require(VIEW.read_bytes() == js.encode(), "site data changed")
    for i, mode in enumerate(MODES):
        rows = [p[i] for p in pairs]
        for label, group in (("all", rows), ("cold", [r for r in rows if r["cold"]]),
                             ("warm", [r for r in rows if not r["cold"]])):
            print(mode, label, json.dumps(summarize(group), sort_keys=True))


if __name__ == "__main__":
    main()
