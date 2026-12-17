"""Summarize from the original schedules. Missing and errored rows remain visible."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import median

from .run import digest


def read(directory):
    root = Path(directory)
    cfg = json.loads((root / "schedule.json").read_text())
    rows = {}
    for job in cfg["jobs"]:
        uid = digest(job)
        if uid in rows:
            raise ValueError("duplicate trial")
        path = root / (uid + ".json")
        row = json.loads(path.read_text()) if path.exists() else {"job": job, "missing": True}
        if row["job"] != job or row.get("mode", cfg["mode"]) != cfg["mode"]:
            raise ValueError(f"{uid} does not match the schedule")
        rows[uid] = row
    return cfg, rows


def distribution(values):
    vals = sorted(v for v in values if v is not None)
    if not vals:
        return None
    return {"n": len(vals), "median": round(median(vals), 3),
            "p95": round(vals[(95 * len(vals) - 1)//100], 3)}


def stats(rows):
    rows = list(rows)
    valid = [r for r in rows if "result" in r and "error" not in r]
    wins = sum(r["result"]["success"] for r in valid)
    plans = [p for r in valid for p in r["plans"]]
    elapsed = sum(r["seconds"] for r in valid)
    return dict(scheduled=len(rows), complete=len(valid), success=wins,
                success_rate=wins/len(valid) if valid else None,
                errors=sum("error" in r for r in rows), missing=sum("missing" in r for r in rows),
                no_motion=sum(r["steps"] == 0 for r in valid),
                rejected_plans=sum("rejected" in p for p in plans),
                first_move_ms=distribution(r["first_move_ms"] for r in valid),
                plan_ms=distribution(p["total_ms"] for p in plans),
                policy_s=distribution(r["seconds"] for r in valid),
                episode_s=distribution(r["end_to_end_s"] for r in valid),
                steps_per_s=round(sum(r["steps"] for r in valid)/elapsed, 3) if elapsed else None,
                score=distribution(r["result"].get("score") for r in valid))


def paired(stream, serial):
    a, left = read(stream)
    b, right = read(serial)
    if a["mode"] != "stream" or b["mode"] != "serial" or any(
        a.get(k) != b.get(k) for k in ("weights", "device", "size", "code", "max_plans", "jobs")
    ):
        raise ValueError("need identical ordered jobs, device, code, weights and settings")
    pairs = [(l, right[k]) for k, l in left.items()
             if "result" in l and "result" in right[k]]
    movers = [(l, r) for l, r in pairs if l["first_move_ms"] is not None and r["first_move_ms"] is not None]
    def ratio(group, key):
        return round(sum(r[key] for l, r in group) / sum(l[key] for l, r in group), 3) if group else None
    return dict(pairs=len(pairs), moved_pairs=len(movers),
                same_outcome=sum(l["result"]["success"]==r["result"]["success"] for l,r in pairs),
                same_steps=sum(l["steps"]==r["steps"] for l,r in pairs),
                first_move_speedup=ratio(movers, "first_move_ms"),
                policy_speedup=ratio(pairs, "seconds"), episode_speedup=ratio(pairs,"end_to_end_s"))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("run")
    ap.add_argument("--serial")
    args = ap.parse_args()
    cfg, records = read(args.run)
    groups = {}
    for row in records.values():
        job = row["job"]
        key = job.get("config", job["suite"])
        groups.setdefault(key, []).append(row)
    report = dict(mode=cfg["mode"], total=stats(records.values()),
                  groups={k:stats(v) for k,v in groups.items()})
    if args.serial:
        report["paired"] = paired(args.run, args.serial)
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
